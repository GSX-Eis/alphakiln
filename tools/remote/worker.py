"""Remote and local-equivalent worker runner with atomic leases and result bundles."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import hmac
import importlib.metadata
import json
import os
from pathlib import Path
import platform
try:
    import resource
except ImportError:  # pragma: no cover - Windows has no POSIX resource module
    resource = None  # type: ignore[assignment]
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, NoReturn, Sequence
import uuid

from tools.remote.backend import ensure_remote_enabled
from tools.remote.contracts import (
    BundleVerificationError, JobSpec, RemoteExecutionError, ResultBundle, SCHEMA_VERSION,
    SecurityAuditError, SnapshotFileEntry, SnapshotManifest, validate_relative_path,
)
from tools.remote.manifest import (
    FORBIDDEN_FILENAME_MARKERS, FORBIDDEN_SECURITY_DIRS, FORBIDDEN_SENSITIVE_EXTENSIONS, _check_symlink_chain,
    atomic_write_bytes, atomic_write_json, compute_bundle_sha256, read_result_bundle, read_snapshot_manifest,
    sha256_file, write_result_bundle,
)
from tools.remote.path_mapper import DEFAULT_PATH_FLAGS, RemotePathMapper

LEASE_FILE, COMPLETE_MARKER, FAILED_MARKER, CANCELLED_MARKER = "lease.json", "COMPLETE", "FAILED", "CANCELLED"
STAGING_DB_RELPATH, DEFAULT_CLAIM_LOCK_TTL_SEC, EMPTY_LOCK_GRACE_SEC = "staging/captured_outputs.duckdb", 30.0, 0.5
_HARNESS_COMMANDS: frozenset[str] = frozenset({
    "single-factor-analysis", "time-series-analysis", "factor-synthesis", "parent-factor-screen",
})
_SAFE_HOST_ENV_KEYS: frozenset[str] = frozenset({
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "USER", "LOGNAME",
    "VIRTUAL_ENV", "CONDA_PREFIX", "SYSTEMROOT", "COMSPEC", "PATHEXT", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
})


@dataclass(frozen=True)
class ClaimHandle:
    """Immutable lease identity returned when claiming a pending or expired job."""

    job_dir: Path
    job_id: str
    worker_id: str
    claim_token: str
    attempt: int
    lease_ttl_sec: float
    lease_path: Path


class _SubprocessFailedError(RemoteExecutionError):
    def __init__(self, message: str, *, returncode: int, stderr_tail: str) -> None:
        super().__init__(message)
        self.returncode, self.stderr_tail = returncode, stderr_tail


class _FencingError(RemoteExecutionError):
    """Raised when lease ownership, expiry, cancellation, or COMPLETE fence blocks committing."""


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _is_lease_expired(lease: dict[str, Any] | None, current_time: datetime) -> bool:
    exp = _parse_iso_utc(lease.get("lease_expires_at") or lease.get("expires_at")) if lease else None
    return exp is None or exp <= current_time


def _extract_lease_owner(lease: dict[str, Any] | None) -> tuple[str | None, str | None, int | None, float]:
    if not lease:
        return None, None, None, 1800.0
    return (
        str(lease["worker_id"]) if lease.get("worker_id") else None,
        str(lease["claim_token"]) if lease.get("claim_token") else None,
        int(lease["attempt"]) if lease.get("attempt") is not None else None,
        float(lease.get("lease_ttl_sec") or 1800),
    )


def _lease_matches(lease: dict[str, Any] | None, worker_id: str | None, claim_token: str | None, attempt: int | None) -> bool:
    if lease is None or lease.get("worker_id") != worker_id:
        return False
    if claim_token is not None and lease.get("claim_token") != claim_token:
        return False
    if attempt is not None and lease.get("attempt") != attempt:
        return False
    return True


def _is_terminal_or_cancelled(job_dir: Path, results_dir: Path, job_id: str) -> bool:
    res = results_dir / job_id
    return any(p.exists() for p in (res / COMPLETE_MARKER, res / FAILED_MARKER, res / CANCELLED_MARKER, job_dir / CANCELLED_MARKER))


def _is_claim_lock_stale(lock_path: Path, current_time: datetime) -> bool:
    payload = _read_json_dict(lock_path)
    if payload is not None and (exp := _parse_iso_utc(payload.get("lock_expires_at"))) is not None:
        return exp <= current_time
    try:
        return (lock_path.lstat().st_mtime + EMPTY_LOCK_GRACE_SEC) <= time.time()
    except OSError:
        return False


@contextmanager
def _acquire_job_lock(
    locks_dir: Path, job_id: str, *, owner: str = "worker", lock_ttl_sec: float = DEFAULT_CLAIM_LOCK_TTL_SEC,
    timeout_sec: float = 0.0, now: datetime | None = None,
) -> Iterator[Callable[[], None] | None]:
    """Acquire an exclusive per-job lock file yielding an assert_lock_owned callback or None."""
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path, deadline, acquired, lock_token = locks_dir / f"{job_id}.claim.lock", time.monotonic() + max(0.0, float(timeout_sec)), False, uuid.uuid4().hex
    while True:
        cur_dt = _utc_now(now)
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, json.dumps({
                    "job_id": job_id, "owner": owner, "lock_token": lock_token, "pid": os.getpid(),
                    "created_at": cur_dt.isoformat(),
                    "lock_expires_at": (cur_dt + timedelta(seconds=float(lock_ttl_sec))).isoformat(),
                }).encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            if _is_claim_lock_stale(lock_path, cur_dt):
                stale = locks_dir / f".{job_id}.stale-{uuid.uuid4().hex[:8]}"
                try:
                    os.rename(lock_path, stale)
                    stale.unlink(missing_ok=True)
                    continue
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                break
            time.sleep(min(0.02, max(0.001, deadline - time.monotonic())))

    def _assert_lock_owned() -> None:
        holder = _read_json_dict(lock_path)
        exp = _parse_iso_utc(holder.get("lock_expires_at")) if holder else None
        if not holder or holder.get("lock_token") != lock_token or exp is None or exp <= _utc_now(now):
            raise _FencingError(f"Claim lock ownership lost for job {job_id!r}")

    try:
        yield _assert_lock_owned if acquired else None
    finally:
        if acquired:
            holder = _read_json_dict(lock_path)
            if holder is not None and holder.get("lock_token") == lock_token:
                lock_path.unlink(missing_ok=True)


def claim_pending_job_with_handle(
    remote_dir: Path | str, worker_id: str, *, lease_ttl_sec: float = 1800,
    now: datetime | None = None, lock_ttl_sec: float = DEFAULT_CLAIM_LOCK_TTL_SEC,
) -> ClaimHandle | None:
    """Atomically claim one pending or lease-expired job and return its immutable ClaimHandle."""
    ensure_remote_enabled()
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id must be a non-empty string")
    if isinstance(lease_ttl_sec, bool) or lease_ttl_sec < 0:
        raise ValueError("lease_ttl_sec must be non-negative")

    jobs_dir = Path(remote_dir) / "jobs"
    pending_dir, running_dir, results_dir, locks_dir = jobs_dir / "pending", jobs_dir / "running", jobs_dir / "results", jobs_dir / ".locks"
    current_time = _utc_now(now)
    candidates = [
        (bucket, entry)
        for bucket, parent in (("pending", pending_dir), ("running", running_dir))
        if parent.is_dir()
        for entry in sorted(parent.iterdir(), key=lambda p: p.name)
        if entry.is_dir() and (entry / "job.json").is_file()
    ]
    for bucket, job_dir in candidates:
        job_id = job_dir.name
        if _is_terminal_or_cancelled(job_dir, results_dir, job_id):
            continue
        with _acquire_job_lock(locks_dir, job_id, owner=worker_id, lock_ttl_sec=lock_ttl_sec, timeout_sec=0.0, now=now) as assert_lock_owned:
            if assert_lock_owned is None or not job_dir.is_dir() or not (job_dir / "job.json").is_file() or _is_terminal_or_cancelled(job_dir, results_dir, job_id):
                continue
            lease_path = job_dir / LEASE_FILE
            existing_lease = _read_json_dict(lease_path) or _read_json_dict(jobs_dir / "leases" / f"{job_id}.json")
            if (bucket == "running" and existing_lease is None) or (existing_lease is not None and not _is_lease_expired(existing_lease, current_time)):
                continue
            dest_dir = running_dir / job_id
            if bucket == "pending":
                running_dir.mkdir(parents=True, exist_ok=True)
                if dest_dir.exists():
                    continue
            attempt = (int(existing_lease.get("attempt", 0)) if existing_lease else 0) + 1
            claim_token = uuid.uuid4().hex
            had_local_lease = lease_path.is_file()
            prev_local_lease_bytes = lease_path.read_bytes() if had_local_lease else None
            wrote_lease = False
            try:
                assert_lock_owned()
                atomic_write_json(lease_path, {
                    "job_id": job_id, "worker_id": worker_id, "claim_token": claim_token, "attempt": attempt,
                    "claimed_at": current_time.isoformat(), "heartbeat_at": current_time.isoformat(),
                    "lease_ttl_sec": float(lease_ttl_sec), "lease_expires_at": (current_time + timedelta(seconds=float(lease_ttl_sec))).isoformat(),
                })
                wrote_lease = True
                target_dir = job_dir
                if bucket == "pending":
                    assert_lock_owned()
                    os.replace(job_dir, dest_dir)
                    target_dir = dest_dir
            except (_FencingError, OSError):
                if wrote_lease and bucket == "pending" and job_dir.is_dir():
                    cur = _read_json_dict(lease_path)
                    if cur is not None and cur.get("claim_token") == claim_token:
                        try:
                            if prev_local_lease_bytes is not None:
                                atomic_write_bytes(lease_path, prev_local_lease_bytes)
                            else:
                                lease_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                continue
            return ClaimHandle(
                job_dir=target_dir, job_id=job_id, worker_id=worker_id, claim_token=claim_token,
                attempt=attempt, lease_ttl_sec=float(lease_ttl_sec), lease_path=target_dir / LEASE_FILE,
            )
    return None


def claim_pending_job(
    remote_dir: Path | str, worker_id: str, *, lease_ttl_sec: float = 1800,
    now: datetime | None = None, lock_ttl_sec: float = DEFAULT_CLAIM_LOCK_TTL_SEC,
) -> Path | None:
    """Backward-compatible wrapper returning claimed job directory Path or None."""
    handle = claim_pending_job_with_handle(remote_dir, worker_id, lease_ttl_sec=lease_ttl_sec, now=now, lock_ttl_sec=lock_ttl_sec)
    return handle.job_dir if handle is not None else None


def _safe_extract_source_tar(archive_path: Path, workspace_dir: Path) -> None:
    """Safely extract source.tar.gz while rejecting traversal, links, and forbidden names."""
    ws_resolved = workspace_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.issym() or member.islnk() or not (member.isdir() or member.isfile()):
                raise SecurityAuditError(f"Unsupported or link tar member rejected: {member.name!r}")
            norm = validate_relative_path(member.name, error_cls=SecurityAuditError)
            parts = [p.lower() for p in norm.split("/")]
            fname = parts[-1]
            if (
                any(p in FORBIDDEN_SECURITY_DIRS for p in parts) or fname == ".env" or fname.startswith(".env.")
                or any(fname.endswith(ext) for ext in FORBIDDEN_SENSITIVE_EXTENSIONS)
                or any(m in fname for m in FORBIDDEN_FILENAME_MARKERS)
            ):
                raise SecurityAuditError(f"Forbidden sensitive path in archive: {norm}")
            target = (workspace_dir / norm).resolve(strict=False)
            if not target.is_relative_to(ws_resolved):
                raise SecurityAuditError(f"Tar member escapes workspace: {norm}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if (extracted := tar.extractfile(member)) is None:
                raise SecurityAuditError(f"Failed to read tar member payload: {norm}")
            with extracted, target.open("wb") as out_fh:
                shutil.copyfileobj(extracted, out_fh)
            os.chmod(target, 0o755 if (member.mode & 0o111) else 0o644)


def _iter_verified_regular_files(root_dir: Path) -> list[str]:
    """Walk root_dir without following symlinks and return sorted verified relative paths."""
    root_resolved, rel_files = root_dir.resolve(), []
    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root_dir).as_posix()
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        for dname in sorted(dirnames):
            if (Path(dirpath) / dname).is_symlink():
                raise SecurityAuditError(f"Symlink directory rejected: {prefix}{dname}")
        for fname in sorted(filenames):
            rel, fpath = f"{prefix}{fname}", Path(dirpath) / fname
            if fpath.is_symlink() or not stat.S_ISREG(fpath.lstat().st_mode) or not fpath.resolve(strict=False).is_relative_to(root_resolved):
                raise SecurityAuditError(f"Symlink or non-regular file rejected: {rel}")
            rel_files.append(validate_relative_path(rel, error_cls=SecurityAuditError))
    return sorted(rel_files)


def _copy_verified_regular_file(src_root: Path, relpath: str, dst_root: Path) -> None:
    norm = validate_relative_path(relpath, error_cls=BundleVerificationError)
    if (sym_reason := _check_symlink_chain(src_root, norm)) is not None:
        raise BundleVerificationError(f"Symlink rejected during staging ({sym_reason}): {norm}")
    src_file = src_root / norm
    try:
        st = src_file.lstat()
    except OSError as exc:
        raise BundleVerificationError(f"Missing staged file {norm}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode) or not src_file.resolve(strict=False).is_relative_to(src_root.resolve()):
        raise BundleVerificationError(f"Staged path must be a regular file inside root: {norm}")
    dst_file = dst_root / norm
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_file, dst_file)


def _stage_snapshot(job_dir: Path, spec: JobSpec, snapshot_stage: Path) -> SnapshotManifest | None:
    snap_src = job_dir / "snapshot"
    if not snap_src.exists():
        if spec.snapshot_id is not None:
            raise BundleVerificationError(f"Missing snapshot directory for snapshot_id={spec.snapshot_id!r}")
        return None
    if snap_src.is_symlink() or not snap_src.is_dir():
        raise BundleVerificationError("Snapshot root must be a real directory (symlinks rejected)")
    manifest_src = snap_src / "manifest.json"
    if not manifest_src.is_file():
        raise BundleVerificationError("Snapshot directory missing manifest.json")
    manifest = read_snapshot_manifest(manifest_src, verify_hash=True, root_dir=snap_src)
    if spec.snapshot_id is not None and manifest.snapshot_id != spec.snapshot_id:
        raise BundleVerificationError(f"snapshot_id mismatch: {manifest.snapshot_id!r} != {spec.snapshot_id!r}")
    if spec.binding_hash is not None and manifest.binding_hash != spec.binding_hash:
        raise BundleVerificationError("Snapshot binding_hash missing or mismatch against JobSpec")
    if spec.profile_hash is not None and manifest.market_db_profile_hash != spec.profile_hash:
        raise BundleVerificationError("Snapshot market_db_profile_hash missing or mismatch against JobSpec")
    if manifest.date_window["start"] > spec.date_window["start"] or manifest.date_window["feature_end"] > spec.date_window["feature_end"] or manifest.date_window["label_end"] > spec.date_window["label_end"]:
        raise BundleVerificationError("Snapshot date_window does not match JobSpec coverage boundary")

    snapshot_stage.mkdir(parents=True, exist_ok=True)
    _copy_verified_regular_file(snap_src, "manifest.json", snapshot_stage)
    for entry in manifest.files:
        _copy_verified_regular_file(snap_src, entry.relpath, snapshot_stage)
    read_snapshot_manifest(snapshot_stage / "manifest.json", verify_hash=True, root_dir=snapshot_stage)
    return manifest


def _build_target_command(command: str, rewritten_argv: Sequence[str], workspace_dir: Path) -> list[str]:
    if command in {"python", "python3"} or command == sys.executable:
        return [sys.executable, *rewritten_argv]
    if command.startswith("python -m "):
        return [sys.executable, "-m", command[len("python -m ") :].strip(), *rewritten_argv]
    if command in _HARNESS_COMMANDS:
        mod = "tools.demo_cli" if (not (workspace_dir / "tools/agent_harness/cli.py").is_file() and (workspace_dir / "tools/demo_cli.py").is_file()) else "tools.agent_harness.cli"
        return [sys.executable, "-m", mod, command, *rewritten_argv]
    if command.endswith(".py"):
        return [sys.executable, str(workspace_dir / validate_relative_path(command, error_cls=RemoteExecutionError)), *rewritten_argv]
    if all(part.isidentifier() for part in command.split(".")):
        return [sys.executable, "-m", command, *rewritten_argv]
    raise RemoteExecutionError(f"Unsupported or unsafe remote command: {command!r}")


def _build_job_env(
    spec: JobSpec, *, workspace_dir: Path, snapshot_stage: Path | None, output_dir: Path, snap_manifest: SnapshotManifest | None,
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _SAFE_HOST_ENV_KEYS}
    env["PYTHONPATH"], env["QUANT_REMOTE_STRICT"] = str(workspace_dir), "1"
    staging_db = output_dir / STAGING_DB_RELPATH
    staging_db.parent.mkdir(parents=True, exist_ok=True)
    env["QUANT_OUTPUT_CAPTURE"], env["QUANT_REMOTE_OUTPUT_DIR"] = str(staging_db), str(output_dir)
    if isinstance(raw_qctx := spec.output_context.get("quant_output_context"), dict):
        env["QUANT_OUTPUT_CONTEXT"] = json.dumps(raw_qctx, sort_keys=True)
    if isinstance(code_ver := spec.output_context.get("quantation_code_version"), str) and code_ver.strip():
        env["QUANTATION_CODE_VERSION"] = code_ver.strip()
    if snapshot_stage is not None:
        raw_bindings = spec.output_context.get("data_bindings")
        bindings = dict(raw_bindings) if isinstance(raw_bindings, dict) else {}
        bindings.update({"input_backend": "parquet_snapshot", "snapshot_root": str(snapshot_stage)})
        if snap_manifest is not None:
            bindings.setdefault("snapshot_id", snap_manifest.snapshot_id)
            bindings.setdefault("date_window", dict(snap_manifest.date_window))
            if snap_manifest.binding_hash:
                bindings.setdefault("binding_hash", snap_manifest.binding_hash)
            if snap_manifest.market_db_profile_hash:
                bindings.setdefault("market_db_profile_hash", snap_manifest.market_db_profile_hash)
        env["QUANT_DATA_BINDINGS"] = json.dumps(bindings, sort_keys=True)
    return env


def _jobs_subdir(job_dir: Path, sub: str, fallback: Path) -> Path:
    return (job_dir.parent.parent / sub) if (job_dir.parent.name in {"pending", "running"} and job_dir.parent.parent.name == "jobs") else fallback


def _collect_bundle_entries(bundle_dir: Path) -> tuple[SnapshotFileEntry, ...]:
    entries = []
    for rel in _iter_verified_regular_files(bundle_dir):
        fpath = bundle_dir / rel
        role = "staging_db" if rel == STAGING_DB_RELPATH else ("log" if rel.startswith("logs/") else "artifact")
        entries.append(SnapshotFileEntry(relpath=rel, sha256=sha256_file(fpath), size_bytes=fpath.stat().st_size, role=role))
    return tuple(entries)


def _check_commit_fence(
    *, final_result_dir: Path, cancel_paths: Sequence[Path], auth_lease_path: Path | None,
    expected_worker: str | None, expected_token: str | None, expected_attempt: int | None,
) -> None:
    if (final_result_dir / COMPLETE_MARKER).exists():
        raise _FencingError(f"Result directory already marked COMPLETE: {final_result_dir}")
    if any(p.exists() for p in cancel_paths):
        raise _FencingError("Job cancelled before commit")
    if auth_lease_path is not None:
        cur = _read_json_dict(auth_lease_path)
        if not _lease_matches(cur, expected_worker, expected_token, expected_attempt):
            raise _FencingError("Lease ownership lost before commit")
        if _is_lease_expired(cur, _utc_now()):
            raise _FencingError("Lease expired before commit")


def _write_fenced_failed(
    *, locks_dir: Path, job_id: str, final_result_dir: Path, cancel_paths: Sequence[Path],
    auth_lease_path: Path | None, expected_worker: str | None, expected_token: str | None,
    expected_attempt: int | None, exc: Exception, local_mode: bool,
) -> None:
    with _acquire_job_lock(locks_dir, job_id, owner=expected_worker or "worker", timeout_sec=5.0) as assert_lock_owned:
        if assert_lock_owned is None:
            return
        try:
            _check_commit_fence(
                final_result_dir=final_result_dir, cancel_paths=cancel_paths, auth_lease_path=auth_lease_path,
                expected_worker=expected_worker, expected_token=expected_token, expected_attempt=expected_attempt,
            )
            assert_lock_owned()
            final_result_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(final_result_dir / FAILED_MARKER, {
                "job_id": job_id, "error": str(exc),
                "returncode": exc.returncode if isinstance(exc, _SubprocessFailedError) else None,
                "stderr_tail": exc.stderr_tail if isinstance(exc, _SubprocessFailedError) else "",
                "failed_at": _utc_now().isoformat(), "local_mode": bool(local_mode),
            })
        except _FencingError:
            return


def _converge_failed_execution(
    exc: Exception, *, watch: _LeaseWatchState | None, locks_dir: Path, job_id: str,
    final_result_dir: Path, cancel_paths: Sequence[Path], auth_lease_path: Path | None,
    expected_worker: str | None, expected_token: str | None, expected_attempt: int | None,
    local_mode: bool, error_prefix: str = "",
) -> NoReturn:
    """Stop lease guard before error convergence, prioritize guard/fencing aborts, and emit at most one fenced FAILED."""
    if watch is not None:
        watch.stop(raise_on_abort=False)
        with watch._lock:
            abort_reason, abort_exc = watch.abort_reason, watch.abort_exc
        if abort_reason is not None:
            raise _FencingError(f"{abort_reason} (during: {exc})") from (abort_exc if abort_exc is not None else exc)
    if not isinstance(exc, _FencingError):
        _write_fenced_failed(
            locks_dir=locks_dir, job_id=job_id, final_result_dir=final_result_dir, cancel_paths=cancel_paths,
            auth_lease_path=auth_lease_path, expected_worker=expected_worker, expected_token=expected_token,
            expected_attempt=expected_attempt, exc=exc, local_mode=local_mode,
        )
    if isinstance(exc, RemoteExecutionError):
        raise exc
    raise RemoteExecutionError(f"{error_prefix}{exc}") from exc


@dataclass
class _LeaseWatchState:
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _stop_event: threading.Event = field(default_factory=threading.Event)
    _watcher: threading.Thread | None = None
    active_proc: subprocess.Popen[str] | None = None
    abort_reason: str | None = None
    abort_exc: BaseException | None = None
    heartbeat_count: int = 0
    _stopped: bool = False

    def set_proc(self, proc: subprocess.Popen[str] | None) -> None:
        with self._lock:
            self.active_proc = proc
            if proc is not None and self.abort_reason is not None and proc.poll() is None:
                proc.terminate()

    def record_abort(self, reason: str, exc: BaseException | None = None) -> None:
        with self._lock:
            if self.abort_reason is None:
                self.abort_reason, self.abort_exc = reason, exc
            if self.active_proc is not None and self.active_proc.poll() is None:
                self.active_proc.terminate()

    def check_aborted(self) -> None:
        with self._lock:
            if self.abort_reason is not None:
                raise _FencingError(self.abort_reason) from self.abort_exc

    def stop(self, *, raise_on_abort: bool = True) -> None:
        with self._lock:
            if self._stopped:
                watcher = None
            else:
                self._stopped = True
                self._stop_event.set()
                if self.active_proc is not None and self.active_proc.poll() is None:
                    self.active_proc.terminate()
                watcher = self._watcher
        if watcher is not None and watcher.is_alive() and threading.current_thread() is not watcher:
            watcher.join(timeout=5.0)
            if watcher.is_alive():
                self.record_abort("Lease heartbeat thread failed to stop within timeout")
        if raise_on_abort:
            self.check_aborted()


@contextmanager
def _lease_heartbeat_guard(
    *, job_id: str, locks_dir: Path, auth_lease_path: Path | None, cancel_paths: Sequence[Path],
    expected_worker: str | None, expected_token: str | None, expected_attempt: int | None, lease_ttl: float,
) -> Iterator[_LeaseWatchState]:
    """Maintain lease heartbeat, lock ownership, and cancellation/expiry watch across the full job lifecycle."""
    state = _LeaseWatchState()

    def _heartbeat() -> None:
        interval = max(0.015, min(max(lease_ttl, 0.045) / 3.0, 30.0))
        try:
            while not state._stop_event.wait(interval):
                with _acquire_job_lock(locks_dir, job_id, owner=expected_worker or "worker", timeout_sec=1.0) as assert_lock_owned:
                    if assert_lock_owned is None:
                        continue
                    if any(p.exists() for p in cancel_paths):
                        state.record_abort("Job cancelled during execution")
                        return
                    if auth_lease_path is not None:
                        cur = _read_json_dict(auth_lease_path)
                        if not _lease_matches(cur, expected_worker, expected_token, expected_attempt):
                            state.record_abort("Lease ownership lost during execution")
                            return
                        if _is_lease_expired(cur, _utc_now()):
                            state.record_abort("Lease expired during execution")
                            return
                        assert_lock_owned()
                        now_dt = _utc_now()
                        atomic_write_json(auth_lease_path, {
                            **dict(cur or {}), "heartbeat_at": now_dt.isoformat(),
                            "lease_expires_at": (now_dt + timedelta(seconds=lease_ttl)).isoformat(),
                        })
                    with state._lock:
                        state.heartbeat_count += 1
        except Exception as exc:
            state.record_abort(f"Lease heartbeat failure: {exc}", exc)

    if auth_lease_path is not None or cancel_paths:
        watcher = threading.Thread(target=_heartbeat, name=f"lease-hb-{job_id}", daemon=True)
        state._watcher = watcher
        watcher.start()
    try:
        yield state
    finally:
        state.stop(raise_on_abort=False)


def _resolve_lease_context(
    job_dir_or_handle: ClaimHandle | Path | str, *, lease_path: Path | None,
    expected_worker: str | None, expected_token: str | None, expected_attempt: int | None, lease_ttl_sec: float | None,
) -> tuple[Path, str, Path | None, str | None, str | None, int | None, float]:
    if isinstance(job_dir_or_handle, ClaimHandle):
        h = job_dir_or_handle
        return (
            h.job_dir, h.job_id, Path(lease_path) if lease_path is not None else h.lease_path,
            h.worker_id, h.claim_token, h.attempt, float(lease_ttl_sec if lease_ttl_sec is not None else h.lease_ttl_sec),
        )
    src_dir = Path(job_dir_or_handle)
    auth_lp = Path(lease_path) if lease_path is not None else ((src_dir / LEASE_FILE) if (src_dir / LEASE_FILE).is_file() else None)
    if expected_worker is not None or expected_token is not None or expected_attempt is not None:
        return src_dir, src_dir.name, auth_lp, expected_worker, expected_token, expected_attempt, float(lease_ttl_sec or 1800.0)
    w, t, a, ttl = _extract_lease_owner(_read_json_dict(auth_lp) if auth_lp else None)
    return src_dir, src_dir.name, auth_lp, w, t, a, float(lease_ttl_sec if lease_ttl_sec is not None else ttl)


def run_remote_job(
    job_dir: ClaimHandle | Path | str, *, local_mode: bool = False, work_root: Path | None = None,
    result_dir: Path | None = None, path_flags: Sequence[str] | None = None,
    lease_path: Path | None = None, locks_dir: Path | None = None, cancel_paths: Sequence[Path] | None = None,
    expected_worker: str | None = None, expected_token: str | None = None,
    expected_attempt: int | None = None, lease_ttl_sec: float | None = None,
    _watch: _LeaseWatchState | None = None,
) -> dict[str, Any]:
    """Verify inputs, stage to isolated local dir, execute with continuous lease fencing, and write COMPLETE or FAILED."""
    ensure_remote_enabled()
    src_job_dir, job_id, auth_lease_path, exp_worker, exp_token, exp_attempt, lease_ttl = _resolve_lease_context(
        job_dir, lease_path=lease_path, expected_worker=expected_worker, expected_token=expected_token,
        expected_attempt=expected_attempt, lease_ttl_sec=lease_ttl_sec,
    )
    final_result_dir = Path(result_dir) if result_dir is not None else _jobs_subdir(src_job_dir, f"results/{job_id}", src_job_dir / "result")
    stage_base: Path | None = None
    tmp_bundle_dir: Path | None = None
    auth_locks_dir = Path(locks_dir) if locks_dir is not None else _jobs_subdir(src_job_dir, ".locks", src_job_dir.parent / ".locks")
    all_cancel_paths = tuple(dict.fromkeys([
        src_job_dir / CANCELLED_MARKER, final_result_dir / CANCELLED_MARKER,
        *(([auth_lease_path.parent / CANCELLED_MARKER] if auth_lease_path is not None else [])), *(cancel_paths or ()),
    ]))

    owns_watch = _watch is None
    active_watch: _LeaseWatchState | None = _watch
    try:
        guard_cm = (
            nullcontext(_watch)
            if _watch is not None
            else _lease_heartbeat_guard(
                job_id=job_id, locks_dir=auth_locks_dir, auth_lease_path=auth_lease_path, cancel_paths=all_cancel_paths,
                expected_worker=exp_worker, expected_token=exp_token, expected_attempt=exp_attempt, lease_ttl=lease_ttl,
            )
        )
        with guard_cm as watch:
            active_watch = watch
            if work_root is not None:
                Path(work_root).mkdir(parents=True, exist_ok=True)
                stage_base = Path(tempfile.mkdtemp(prefix=f"{job_id}-", dir=str(work_root)))
            else:
                stage_base = Path(tempfile.mkdtemp(prefix=f"quant-work-{job_id}-"))
            workspace_dir, snapshot_stage, output_dir = stage_base / "workspace", stage_base / "snapshot", stage_base / "output"
            workspace_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)

            with _acquire_job_lock(auth_locks_dir, job_id, owner=exp_worker or "worker", timeout_sec=5.0) as assert_lock_owned:
                if assert_lock_owned is None:
                    raise _FencingError(f"Failed to acquire job lock for {job_id!r}")
                _check_commit_fence(
                    final_result_dir=final_result_dir, cancel_paths=all_cancel_paths, auth_lease_path=auth_lease_path,
                    expected_worker=exp_worker, expected_token=exp_token, expected_attempt=exp_attempt,
                )
                assert_lock_owned()

            if (raw_spec := _read_json_dict(src_job_dir / "job.json")) is None:
                raise BundleVerificationError(f"Missing or invalid job.json in {src_job_dir}")
            spec = JobSpec.from_dict(raw_spec)
            job_id = spec.job_id
            if result_dir is None:
                final_result_dir = _jobs_subdir(src_job_dir, f"results/{job_id}", src_job_dir / "result")
                all_cancel_paths = tuple(dict.fromkeys([*all_cancel_paths, final_result_dir / CANCELLED_MARKER]))

            source_tar = src_job_dir / "source.tar.gz"
            if not source_tar.is_file():
                raise BundleVerificationError(f"Missing source.tar.gz in {src_job_dir}")
            if not hmac.compare_digest(actual_sha := sha256_file(source_tar), spec.source_hash):
                raise BundleVerificationError(f"source.tar.gz SHA-256 mismatch: expected {spec.source_hash}, got {actual_sha}")

            snap_manifest = _stage_snapshot(src_job_dir, spec, snapshot_stage)
            _safe_extract_source_tar(source_tar, workspace_dir)
            watch.check_aborted()

            mapper = RemotePathMapper(workspace_root=workspace_dir, snapshot_root=snapshot_stage if snap_manifest else None, output_root=output_dir)
            rewritten_argv = mapper.rewrite_argv(spec.argv, direction="to_local", path_flags=DEFAULT_PATH_FLAGS if path_flags is None else path_flags)
            cmd = _build_target_command(spec.command, rewritten_argv, workspace_dir)
            env = _build_job_env(spec, workspace_dir=workspace_dir, snapshot_stage=snapshot_stage if snap_manifest else None, output_dir=output_dir, snap_manifest=snap_manifest)

            watch.check_aborted()
            started = time.monotonic()
            proc = subprocess.Popen(cmd, cwd=workspace_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            watch.set_proc(proc)
            stdout, stderr = proc.communicate()
            watch.set_proc(None)
            watch.check_aborted()
            elapsed_sec = time.monotonic() - started
            if resource is not None:
                ru = resource.getrusage(resource.RUSAGE_CHILDREN)
                peak_rss_bytes = int(ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024)
            else:  # pragma: no cover - Windows
                peak_rss_bytes = 0
            if proc.returncode != 0:
                raise _SubprocessFailedError(f"Remote command {spec.command!r} failed with exit code {proc.returncode}", returncode=proc.returncode, stderr_tail=(stderr or stdout)[-4000:])

            final_result_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_bundle_dir = final_result_dir.parent / f".{final_result_dir.name}.tmp-{uuid.uuid4().hex[:8]}"
            tmp_bundle_dir.mkdir(parents=True, exist_ok=True)
            for rel in _iter_verified_regular_files(output_dir):
                if rel.startswith("staging/") and rel.endswith((".write.lock", ".wal", ".tmp")):
                    continue
                _copy_verified_regular_file(output_dir, rel, tmp_bundle_dir)
            (tmp_bundle_dir / "logs").mkdir(parents=True, exist_ok=True)
            (tmp_bundle_dir / "logs" / "stdout.log").write_text(stdout, encoding="utf-8")
            (tmp_bundle_dir / "logs" / "stderr.log").write_text(stderr, encoding="utf-8")

            entries = _collect_bundle_entries(tmp_bundle_dir)
            staging_rel = STAGING_DB_RELPATH if (tmp_bundle_dir / STAGING_DB_RELPATH).is_file() else None
            pip_freeze = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata and d.metadata.get("Name")})
            draft = ResultBundle(
                bundle_id=f"bundle-{spec.job_id}", job_id=spec.job_id, bundle_sha256="0" * 64,
                source_hash=spec.source_hash, binding_hash=spec.binding_hash, profile_hash=spec.profile_hash,
                output_context=spec.output_context, date_window=spec.date_window, staging_db_relpath=staging_rel, artifacts=entries,
                runtime_metadata={
                    "local_mode": bool(local_mode), "python_version": platform.python_version(), "platform": platform.platform(),
                    "machine": platform.machine(), "cpu_count": os.cpu_count() or 1, "elapsed_sec": round(elapsed_sec, 6),
                    "peak_rss_bytes": peak_rss_bytes, "pip_freeze": pip_freeze,
                },
                schema_version=SCHEMA_VERSION, created_at=_utc_now().isoformat(),
            )
            bundle = replace(draft, bundle_sha256=compute_bundle_sha256(draft))
            write_result_bundle(tmp_bundle_dir / "bundle.json", bundle)
            read_result_bundle(tmp_bundle_dir / "bundle.json", verify_hash=True, root_dir=tmp_bundle_dir)
            watch.stop(raise_on_abort=True)

        with _acquire_job_lock(auth_locks_dir, job_id, owner=exp_worker or "worker", timeout_sec=5.0) as assert_lock_owned:
            if assert_lock_owned is None:
                raise _FencingError(f"Failed to acquire commit lock for {job_id!r}")
            _check_commit_fence(
                final_result_dir=final_result_dir, cancel_paths=all_cancel_paths, auth_lease_path=auth_lease_path,
                expected_worker=exp_worker, expected_token=exp_token, expected_attempt=exp_attempt,
            )
            if final_result_dir.exists():
                assert_lock_owned()
                shutil.rmtree(final_result_dir)
            assert_lock_owned()
            os.replace(tmp_bundle_dir, final_result_dir)
            tmp_bundle_dir = None
            assert_lock_owned()
            atomic_write_json(final_result_dir / COMPLETE_MARKER, {
                "job_id": spec.job_id, "bundle_id": bundle.bundle_id, "bundle_sha256": bundle.bundle_sha256,
                "completed_at": _utc_now().isoformat(), "local_mode": bool(local_mode),
            })
        return {"ok": True, "job_id": spec.job_id, "result_dir": str(final_result_dir), "bundle": bundle.to_dict(), "stdout": stdout, "stderr": stderr}
    except Exception as exc:
        if tmp_bundle_dir is not None and tmp_bundle_dir.exists():
            shutil.rmtree(tmp_bundle_dir, ignore_errors=True)
        if not owns_watch:
            raise
        _converge_failed_execution(
            exc, watch=active_watch, locks_dir=auth_locks_dir, job_id=job_id, final_result_dir=final_result_dir,
            cancel_paths=all_cancel_paths, auth_lease_path=auth_lease_path, expected_worker=exp_worker,
            expected_token=exp_token, expected_attempt=exp_attempt, local_mode=local_mode,
        )
    finally:
        if stage_base is not None:
            shutil.rmtree(stage_base, ignore_errors=True)


def run_claimed_job(
    claimed: ClaimHandle | Path | str, *, local_work_root: Path | str = Path("/content/remote_work"),
    remote_dir: Path | str | None = None, local_mode: bool = False,
) -> dict[str, Any]:
    """Copy manifest-verified job/snapshot payload to local_work_root and execute under one continuous lease guard."""
    ensure_remote_enabled()
    src_dir, job_id, lease_path, exp_worker, exp_token, exp_attempt, lease_ttl = _resolve_lease_context(
        claimed, lease_path=None, expected_worker=None, expected_token=None, expected_attempt=None, lease_ttl_sec=None,
    )
    base_remote = Path(remote_dir) if remote_dir is not None else (src_dir.parents[2] if src_dir.parent.name in {"pending", "running"} and src_dir.parent.parent.name == "jobs" else src_dir.parent)
    results_dir, locks_dir = base_remote / "jobs" / "results" / job_id, base_remote / "jobs" / ".locks"
    cancel_paths = (src_dir / CANCELLED_MARKER, results_dir / CANCELLED_MARKER)
    run_stage: Path | None = None

    active_watch: _LeaseWatchState | None = None
    try:
        with _lease_heartbeat_guard(
            job_id=job_id, locks_dir=locks_dir, auth_lease_path=lease_path, cancel_paths=cancel_paths,
            expected_worker=exp_worker, expected_token=exp_token, expected_attempt=exp_attempt, lease_ttl=lease_ttl,
        ) as watch:
            active_watch = watch
            local_root = Path(local_work_root)
            local_root.mkdir(parents=True, exist_ok=True)
            run_stage = Path(tempfile.mkdtemp(prefix=f"{job_id}-", dir=str(local_root)))
            local_job_dir, local_work_dir = run_stage / "input", run_stage / "work"
            local_job_dir.mkdir(parents=True, exist_ok=True)

            with _acquire_job_lock(locks_dir, job_id, owner=exp_worker or "worker", timeout_sec=5.0) as assert_lock_owned:
                if assert_lock_owned is None:
                    raise _FencingError(f"Failed to acquire job lock for {job_id!r}")
                _check_commit_fence(
                    final_result_dir=results_dir, cancel_paths=cancel_paths, auth_lease_path=lease_path,
                    expected_worker=exp_worker, expected_token=exp_token, expected_attempt=exp_attempt,
                )
                assert_lock_owned()

            _copy_verified_regular_file(src_dir, "job.json", local_job_dir)
            if (raw_spec := _read_json_dict(local_job_dir / "job.json")) is None:
                raise BundleVerificationError(f"Invalid job.json in {src_dir}")
            spec = JobSpec.from_dict(raw_spec)
            _copy_verified_regular_file(src_dir, "source.tar.gz", local_job_dir)
            if not hmac.compare_digest(actual_sha := sha256_file(local_job_dir / "source.tar.gz"), spec.source_hash):
                raise BundleVerificationError(f"source.tar.gz SHA-256 mismatch: expected {spec.source_hash}, got {actual_sha}")
            if (src_dir / "snapshot").exists() or spec.snapshot_id is not None:
                _stage_snapshot(src_dir, spec, local_job_dir / "snapshot")
            watch.check_aborted()

            return run_remote_job(
                local_job_dir, local_mode=local_mode, work_root=local_work_dir, result_dir=results_dir,
                lease_path=lease_path, locks_dir=locks_dir, cancel_paths=cancel_paths,
                expected_worker=exp_worker, expected_token=exp_token, expected_attempt=exp_attempt,
                lease_ttl_sec=lease_ttl, _watch=watch,
            )
    except Exception as exc:
        _converge_failed_execution(
            exc, watch=active_watch, locks_dir=locks_dir, job_id=job_id, final_result_dir=results_dir,
            cancel_paths=cancel_paths, auth_lease_path=lease_path, expected_worker=exp_worker,
            expected_token=exp_token, expected_attempt=exp_attempt, local_mode=local_mode,
            error_prefix=f"Failed staging claimed job {job_id!r}: ",
        )
    finally:
        if run_stage is not None:
            shutil.rmtree(run_stage, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remote Colab/local worker CLI.")
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--work-root", type=Path, default=None)
    parser.add_argument("--result-dir", type=Path, default=None)
    parser.add_argument("--claim-remote-dir", type=Path, default=None)
    parser.add_argument("--worker-id", default="worker-local")
    parser.add_argument("--lease-ttl-sec", type=float, default=1800)
    args = parser.parse_args(list(argv) if argv is not None else None)
    ensure_remote_enabled()
    target: ClaimHandle | Path | None = claim_pending_job_with_handle(args.claim_remote_dir, args.worker_id, lease_ttl_sec=args.lease_ttl_sec) if args.claim_remote_dir is not None else args.job_dir
    if args.claim_remote_dir is not None and target is None:
        print(json.dumps({"ok": True, "claimed": None}))
        return 0
    if target is None:
        parser.error("--job-dir or --claim-remote-dir is required")
    res = run_remote_job(target, local_mode=args.local, work_root=args.work_root, result_dir=args.result_dir)
    print(json.dumps({"ok": res["ok"], "job_id": res["job_id"], "result_dir": res["result_dir"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
