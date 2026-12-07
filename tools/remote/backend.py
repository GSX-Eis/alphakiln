"""ExecutionBackend implementations: zero-overhead LocalBackend and Google Drive ColabDriveBackend."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile
import threading
import time
import tomllib
from typing import Any, Callable, Iterator, Mapping
import uuid

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from tools.remote.contracts import (
    BackendSubmission, BundleImporter, BundleVerificationError, ExecutionBackend,
    ExecutionResult, JobPacker, JobSpec, LedgerTransitionError, RemoteDisabledError, RemoteExecutionError,
    RemoteJobStatus, ResultBundle, SnapshotExporter, SnapshotManifest, validate_relative_path,
)
from tools.remote.ledger import RemoteJobLedger, RemoteJobState
from tools.remote.manifest import (
    atomic_write_bytes, atomic_write_json, read_result_bundle, read_snapshot_manifest, write_snapshot_manifest,
)

REMOTE_DIR_ENV_VARS: tuple[str, str] = ("ALPHAKILN_REMOTE_DIR", "QUANT_REMOTE_DIR")
REMOTE_DISABLE_ENV_VAR = "ALPHAKILN_DISABLE_REMOTE"
ALPHAKILN_CONFIG_ENV_VAR = "ALPHAKILN_CONFIG"
_REMOTE_DISABLE_TRUE: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_REMOTE_DISABLE_FALSE: frozenset[str] = frozenset({"", "0", "false", "no", "off"})
EMPTY_LOCK_GRACE_SEC = 0.5
_READY_OR_TERMINAL: frozenset[str] = frozenset({
    RemoteJobState.COLLECTED.value, RemoteJobState.IMPORTED.value,
    RemoteJobState.FAILED.value, RemoteJobState.EXPIRED.value, RemoteJobState.CANCELLED.value,
})
_TERMINAL_STATES: frozenset[RemoteJobState] = frozenset({
    RemoteJobState.IMPORTED, RemoteJobState.FAILED, RemoteJobState.CANCELLED,
})
_JOB_THREAD_LOCKS_GUARD = threading.Lock()
_JOB_THREAD_LOCKS: dict[tuple[str, str], threading.RLock] = {}


def _get_thread_lock(jobs_dir: Path, job_id: str) -> threading.RLock:
    key = (str(jobs_dir.resolve()), job_id)
    with _JOB_THREAD_LOCKS_GUARD:
        if (lock := _JOB_THREAD_LOCKS.get(key)) is None:
            lock = _JOB_THREAD_LOCKS[key] = threading.RLock()
        return lock


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _read_json_mapping(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_error_marker(path: Path) -> str:
    data = _read_json_mapping(path)
    for key in ("error", "message", "reason"):
        if isinstance(val := data.get(key), str) and val.strip():
            return val.strip()[:500]
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()[:500] or "Remote worker reported failure"
    except OSError:
        return "Remote worker reported failure"


def _copy_verified_regular_file(src_root: Path, relpath: str, dst_root: Path) -> None:
    """Copy a single manifest-declared regular file from src_root to dst_root, rejecting symlinks/escapes."""
    norm = validate_relative_path(relpath, error_cls=BundleVerificationError)
    src_resolved = src_root.resolve()
    cur = src_root
    for part in norm.split("/"):
        cur = cur / part
        if cur.is_symlink():
            raise BundleVerificationError(f"Symlink rejected in snapshot source: {norm}")
    try:
        st = cur.lstat()
    except OSError as exc:
        raise BundleVerificationError(f"Missing snapshot file: {norm}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise BundleVerificationError(f"Non-regular file rejected in snapshot: {norm}")
    if not cur.resolve(strict=False).is_relative_to(src_resolved):
        raise BundleVerificationError(f"Snapshot file escapes root: {norm}")
    atomic_write_bytes(dst_root / norm, cur.read_bytes())


def _verify_staged_snapshot_tree(snap_dir: Path, manifest: SnapshotManifest) -> None:
    """Verify staged snapshot/ manifest digests and exact regular-file set (0 symlinks, 0 extra files)."""
    read_snapshot_manifest(snap_dir / "manifest.json", verify_hash=True, root_dir=snap_dir)
    snap_resolved = snap_dir.resolve()
    actual_files: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(snap_dir, topdown=True, followlinks=False):
        rel_dir = Path(dirpath).relative_to(snap_dir).as_posix()
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        for dname in sorted(dirnames):
            if (Path(dirpath) / dname).is_symlink():
                raise BundleVerificationError(f"Symlink directory rejected in staged snapshot: {prefix}{dname}")
        for fname in sorted(filenames):
            rel = f"{prefix}{fname}"
            fpath = Path(dirpath) / fname
            if fpath.is_symlink() or not stat.S_ISREG(fpath.lstat().st_mode) or not fpath.resolve(strict=False).is_relative_to(snap_resolved):
                raise BundleVerificationError(f"Invalid or symlink file in staged snapshot: {rel}")
            actual_files.add(rel)
    expected_files = {"manifest.json", *(e.relpath for e in manifest.files)}
    if actual_files != expected_files:
        raise BundleVerificationError(f"Staged snapshot file set mismatch: {sorted(actual_files ^ expected_files)}")


def _parse_remote_config_file(path: Path, *, source_label: str) -> Mapping[str, Any]:
    if not path.is_file():
        raise RemoteExecutionError(f"Remote config file missing or not a regular file ({source_label}): {path}")
    suffix = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RemoteExecutionError(f"Unable to read {source_label} ({path}): {exc}") from exc
    if suffix == ".toml":
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise RemoteExecutionError(f"Malformed TOML in {source_label} ({path}): {exc}") from exc
    elif suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RemoteExecutionError(f"Malformed JSON in {source_label} ({path}): {exc}") from exc
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise RemoteExecutionError(f"YAML support unavailable to parse {source_label} ({path})") from exc
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise RemoteExecutionError(f"Malformed YAML in {source_label} ({path}): {exc}") from exc
        data = {} if (loaded is None and not text.strip()) else loaded
    else:
        raise RemoteExecutionError(f"Unsupported config extension {suffix!r} for {source_label} ({path})")
    if not isinstance(data, Mapping):
        raise RemoteExecutionError(f"Expected object/table at root of {source_label} ({path}), got {type(data).__name__}")
    return data


def _extract_remote_disable_reason(data: Mapping[str, Any], *, source: str) -> str | None:
    if "disable_remote" in data:
        val = data["disable_remote"]
        if not isinstance(val, bool):
            raise RemoteExecutionError(f"Invalid 'disable_remote' boolean in {source}: {val!r}")
        if val:
            return f"Remote execution disabled by {source} (disable_remote=true)"
    if "remote" in data:
        remote_blk = data["remote"]
        if not isinstance(remote_blk, Mapping):
            raise RemoteExecutionError(f"Invalid 'remote' section in {source}: expected mapping")
        if "disabled" in remote_blk:
            disabled = remote_blk["disabled"]
            if not isinstance(disabled, bool):
                raise RemoteExecutionError(f"Invalid 'remote.disabled' boolean in {source}: {disabled!r}")
            if disabled:
                return f"Remote execution disabled by {source} (remote.disabled=true)"
    return None


def remote_disable_reason(
    *,
    config: Mapping[str, Any] | Path | str | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> str | None:
    """Return a human-readable disable reason if remote execution is disabled, else None (fail-closed on bad config)."""
    env = os.environ if environ is None else environ
    if (raw_env := env.get(REMOTE_DISABLE_ENV_VAR)) is not None:
        if "\x00" in raw_env:
            raise RemoteExecutionError(f"{REMOTE_DISABLE_ENV_VAR} contains NUL byte")
        norm = raw_env.strip().lower()
        if norm in _REMOTE_DISABLE_TRUE:
            return f"Remote execution disabled by {REMOTE_DISABLE_ENV_VAR}={raw_env.strip()!r}"
        if norm not in _REMOTE_DISABLE_FALSE:
            raise RemoteExecutionError(
                f"Invalid {REMOTE_DISABLE_ENV_VAR} value {raw_env!r}; expected 1/0, true/false, yes/no, or on/off"
            )

    if config is not None:
        if isinstance(config, Mapping):
            if reason := _extract_remote_disable_reason(config, source="run config"):
                return reason
        elif isinstance(config, (Path, str)):
            cfg_text = str(config)
            if "\x00" in cfg_text or not cfg_text.strip():
                raise RemoteExecutionError(f"Invalid explicit remote config path: {config!r}")
            cfg_path = Path(cfg_text.strip()).expanduser()
            parsed = _parse_remote_config_file(cfg_path, source_label="run config")
            if reason := _extract_remote_disable_reason(parsed, source=f"run config ({cfg_path})"):
                return reason
        else:
            raise RemoteExecutionError(f"config must be a mapping, Path, str, or None, got {type(config).__name__}")

    if (raw_cfg_env := env.get(ALPHAKILN_CONFIG_ENV_VAR)) is not None:
        if "\x00" in raw_cfg_env or not raw_cfg_env.strip():
            raise RemoteExecutionError(f"Invalid {ALPHAKILN_CONFIG_ENV_VAR} path: {raw_cfg_env!r}")
        env_cfg_path = Path(raw_cfg_env.strip()).expanduser()
        parsed = _parse_remote_config_file(env_cfg_path, source_label=ALPHAKILN_CONFIG_ENV_VAR)
        return _extract_remote_disable_reason(parsed, source=f"{ALPHAKILN_CONFIG_ENV_VAR} ({env_cfg_path})")

    base_cwd = Path(cwd) if cwd is not None else Path.cwd()
    home_raw = env.get("HOME", "")
    home_dir = Path(home_raw.strip()).expanduser() if isinstance(home_raw, str) and home_raw.strip() else Path.home()
    candidates = (
        base_cwd / "alphakiln.toml",
        base_cwd / "alphakiln.json",
        home_dir / ".config" / "alphakiln" / "config.toml",
        home_dir / ".config" / "alphakiln" / "config.json",
    )
    for cand in candidates:
        if cand.exists() or cand.is_symlink():
            parsed = _parse_remote_config_file(cand, source_label="config file")
            if reason := _extract_remote_disable_reason(parsed, source=f"config file ({cand})"):
                return reason
    return None


def ensure_remote_enabled(
    *,
    config: Mapping[str, Any] | Path | str | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> None:
    """Raise RemoteDisabledError when remote execution is disabled (or RemoteExecutionError on invalid guard config)."""
    if (reason := remote_disable_reason(config=config, environ=environ, cwd=cwd)) is not None:
        raise RemoteDisabledError(reason)


def stage_verified_snapshot_dir(snapshot_dir: Path, snap_out: Path, *, dry_run: bool = False) -> SnapshotManifest:
    """Verify a raw snapshot directory (rejecting symlinks/escapes/digests) and stage regular files."""
    ensure_remote_enabled()
    src_snap = Path(snapshot_dir)
    if src_snap.is_symlink() or not src_snap.is_dir():
        raise BundleVerificationError(f"snapshot_dir must be a real non-symlink directory: {src_snap}")
    m_file = src_snap / "manifest.json"
    if m_file.is_symlink() or not m_file.is_file() or not stat.S_ISREG(m_file.lstat().st_mode):
        raise BundleVerificationError(f"Snapshot directory missing regular manifest.json: {src_snap}")
    manifest = read_snapshot_manifest(m_file, verify_hash=True, root_dir=src_snap)
    if not dry_run:
        snap_out.mkdir(parents=True, exist_ok=True)
        _copy_verified_regular_file(src_snap, "manifest.json", snap_out)
        for entry in manifest.files:
            _copy_verified_regular_file(src_snap, entry.relpath, snap_out)
        _verify_staged_snapshot_tree(snap_out, manifest)
    return manifest


def resolve_remote_dir(explicit: str | Path | None = None) -> Path:
    """Resolve Google Drive sync directory from explicit argument or environment fallbacks."""
    ensure_remote_enabled()
    if explicit is not None:
        if not isinstance(explicit, (str, Path)):
            raise ValueError(f"remote_dir must be str or Path, got {type(explicit).__name__}")
        raw = str(explicit)
        if "\x00" in raw or not raw.strip():
            raise ValueError("Invalid empty or NUL remote_dir; pass --remote-dir or set ALPHAKILN_REMOTE_DIR / QUANT_REMOTE_DIR")
        return Path(raw).expanduser()
    for env_name in REMOTE_DIR_ENV_VARS:
        if (raw_env := os.environ.get(env_name, "")).strip():
            if "\x00" in raw_env:
                raise ValueError(f"{env_name} contains NUL byte")
            return Path(raw_env.strip()).expanduser()
    raise ValueError("Remote directory is not configured. Pass --remote-dir / explicit remote_dir or set ALPHAKILN_REMOTE_DIR or QUANT_REMOTE_DIR.")


def _invoke_local_callable(fn: Callable[..., Any], spec: JobSpec) -> Any:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return fn()
    positional = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return fn(spec) if sum(1 for p in positional if p.default is inspect.Parameter.empty) == 1 else fn()


class LocalBackend:
    """Zero-overhead synchronous passthrough backend for --executor local."""

    def __init__(self) -> None:
        self._results: dict[str, ExecutionResult] = {}
        self._imported: set[str] = set()

    def submit(self, spec: JobSpec, *, dry_run: bool = False, **kwargs: Any) -> BackendSubmission:
        del kwargs
        return BackendSubmission(
            job_id=spec.job_id, executor="local", state="packed" if dry_run else "submitted", remote_job_dir=None,
            dry_run=dry_run, created_at=_utc_now_iso(), audit_summary={"executor": "local", "passthrough": True, "command": spec.command},
        )

    def poll(self, job_id: str, *, wait_sec: float = 0.0, poll_interval_sec: float = 1.0) -> RemoteJobStatus:
        del wait_sec, poll_interval_sec
        return self.status(job_id)

    def status(self, job_id: str) -> RemoteJobStatus:
        if (res := self._results.get(job_id)) is None:
            raise RemoteExecutionError(f"Unknown local job_id: {job_id!r}")
        return RemoteJobStatus(job_id=job_id, state=res.state, executor="local", updated_at=_utc_now_iso(), error=res.error)

    def collect(self, job_id: str, target_dir: Path, **kwargs: Any) -> ExecutionResult:
        del target_dir, kwargs
        if (res := self._results.get(job_id)) is None:
            raise RemoteExecutionError(f"Unknown local job_id: {job_id!r}")
        if job_id in self._imported:
            return ExecutionResult(ok=res.ok, job_id=res.job_id, executor=res.executor, state=res.state, payload=dict(res.payload), artifacts=res.artifacts, bundle=res.bundle, already_imported=True, error=res.error)
        self._imported.add(job_id)
        return res

    def cancel(self, job_id: str) -> RemoteJobStatus:
        return self.status(job_id) if job_id in self._results else RemoteJobStatus(job_id=job_id, state=RemoteJobState.CANCELLED.value, executor="local", updated_at=_utc_now_iso())

    def run(self, spec: JobSpec, *, target_dir: Path | None = None, wait_sec: float | None = None, dry_run: bool = False, **kwargs: Any) -> ExecutionResult:
        del target_dir, wait_sec
        fn = kwargs.pop("fn", None) or kwargs.pop("callable_fn", None) or kwargs.pop("local_fn", None)
        if dry_run:
            return ExecutionResult(ok=True, job_id=spec.job_id, executor="local", state="packed", payload={"dry_run": True, "command": spec.command, "argv": list(spec.argv)})
        if fn is None or not callable(fn):
            raise ValueError("LocalBackend.run requires a callable via fn=...")
        raw = _invoke_local_callable(fn, spec)
        if isinstance(raw, ExecutionResult):
            res = raw
        elif isinstance(raw, Mapping):
            ok = raw["ok"] if isinstance(raw.get("ok"), bool) else True
            err = raw.get("error") if isinstance(raw.get("error"), str) and raw.get("error").strip() else None
            arts = tuple(str(a) for a in raw.get("artifacts", ())) if isinstance(raw.get("artifacts"), (list, tuple)) else ()
            res = ExecutionResult(ok=ok, job_id=spec.job_id, executor="local", state="imported" if ok else "failed", payload=dict(raw), artifacts=arts, error=err)
        else:
            res = ExecutionResult(ok=True, job_id=spec.job_id, executor="local", state="imported", payload={"result": raw})
        self._results[spec.job_id] = res
        if res.state == RemoteJobState.IMPORTED.value:
            self._imported.add(spec.job_id)
        return res


class ColabDriveBackend:
    """Asynchronous Google Drive sync-directory backend implementing ExecutionBackend."""

    def __init__(
        self, remote_dir: str | Path | None = None, *, workspace_root: Path | None = None,
        ledger_path: Path | None = None, packer: JobPacker | None = None,
        exporter: SnapshotExporter | None = None, importer: BundleImporter | None = None,
        default_lease_ttl_sec: float = 1800.0,
    ) -> None:
        ensure_remote_enabled()
        self.remote_dir = resolve_remote_dir(remote_dir)
        self.workspace_root = Path(workspace_root) if workspace_root is not None else Path.cwd()
        self.jobs_dir = self.remote_dir / "jobs"
        self.pending_root, self.running_root, self.results_root = self.jobs_dir / "pending", self.jobs_dir / "running", self.jobs_dir / "results"
        self.locks_root = self.jobs_dir / ".locks"
        self.ledger = RemoteJobLedger(ledger_path or (self.jobs_dir / "ledger.json"))
        self._packer, self._exporter, self._importer = packer, exporter, importer
        self.default_lease_ttl_sec = self._validate_ttl(default_lease_ttl_sec, "default_lease_ttl_sec")

    @staticmethod
    def _validate_ttl(raw: Any, name: str) -> float:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) < 0:
            raise ValueError(f"{name} must be a finite number >= 0, got {raw!r}")
        return float(raw)

    def _get_packer(self) -> Any:
        if self._packer is not None:
            return self._packer
        import tools.remote.pack as mod
        return mod

    def _get_exporter(self) -> Any:
        if self._exporter is not None:
            return self._exporter
        import tools.remote.snapshot_export as mod
        return mod

    def _get_importer(self) -> Any:
        if self._importer is not None:
            return self._importer
        import tools.remote.bundle_import as mod
        return mod

    def _job_dirs(self, job_id: str) -> tuple[Path, Path, Path]:
        if not isinstance(job_id, str) or not job_id.strip() or any(ch in job_id for ch in ("/", "\\", "\x00")) or job_id in (".", ".."):
            raise RemoteExecutionError(f"Unsafe job_id: {job_id!r}")
        return self.pending_root / job_id, self.running_root / job_id, self.results_root / job_id

    @contextmanager
    def _job_lock(self, job_id: str) -> Iterator[None]:
        self._job_dirs(job_id)
        with _get_thread_lock(self.jobs_dir, job_id):
            if fcntl is None:
                yield
                return
            self.locks_root.mkdir(parents=True, exist_ok=True)
            with (self.locks_root / f"{job_id}.backend.lock").open("a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _try_job_lock(self, job_id: str) -> Iterator[bool]:
        self._job_dirs(job_id)
        t_lock = _get_thread_lock(self.jobs_dir, job_id)
        if not t_lock.acquire(blocking=False):
            yield False
            return
        try:
            if fcntl is None:
                yield True
                return
            self.locks_root.mkdir(parents=True, exist_ok=True)
            with (self.locks_root / f"{job_id}.backend.lock").open("a+", encoding="utf-8") as lock_fh:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    yield False
                    return
                try:
                    yield True
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            t_lock.release()

    @contextmanager
    def _claim_lock(
        self, job_id: str, *, timeout_sec: float = 5.0, lock_ttl_sec: float = 30.0,
    ) -> Iterator[Callable[[], None]]:
        """Acquire worker-compatible jobs/.locks/<job_id>.claim.lock with lock_token ownership fencing."""
        self.locks_root.mkdir(parents=True, exist_ok=True)
        lock_path = self.locks_root / f"{job_id}.claim.lock"
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        lock_token = uuid.uuid4().hex
        acquired = False
        while True:
            now = _utc_now()
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                try:
                    os.write(fd, json.dumps({
                        "job_id": job_id, "owner": "backend", "lock_token": lock_token, "pid": os.getpid(),
                        "created_at": now.isoformat(), "lock_expires_at": (now + timedelta(seconds=float(lock_ttl_sec))).isoformat(),
                    }).encode("utf-8"))
                finally:
                    os.close(fd)
                acquired = True
                break
            except FileExistsError:
                raw = _read_json_mapping(lock_path)
                if raw and (exp := _parse_iso_utc(raw.get("lock_expires_at"))) is not None:
                    is_stale = exp <= now
                else:
                    try:
                        is_stale = (lock_path.lstat().st_mtime + EMPTY_LOCK_GRACE_SEC) <= time.time()
                    except OSError:
                        is_stale = True
                if is_stale:
                    stale = self.locks_root / f".{job_id}.stale-{uuid.uuid4().hex[:8]}"
                    try:
                        os.rename(lock_path, stale)
                        stale.unlink(missing_ok=True)
                        continue
                    except OSError:
                        pass
                if time.monotonic() >= deadline:
                    raise RemoteExecutionError(f"Timed out waiting for claim lock on job {job_id!r}")
                time.sleep(min(0.02, max(0.001, deadline - time.monotonic())))

        def _assert_lock_owned() -> None:
            holder = _read_json_mapping(lock_path)
            exp = _parse_iso_utc(holder.get("lock_expires_at")) if holder else None
            if not holder or holder.get("lock_token") != lock_token or exp is None or exp <= _utc_now():
                raise RemoteExecutionError(f"Claim lock ownership lost for job {job_id!r}")

        try:
            yield _assert_lock_owned
        finally:
            if acquired:
                holder = _read_json_mapping(lock_path)
                if holder and holder.get("lock_token") == lock_token:
                    lock_path.unlink(missing_ok=True)

    def _load_job_spec(self, job_id: str) -> JobSpec | None:
        for base in self._job_dirs(job_id):
            if (cand := base / "job.json").is_file() and (data := _read_json_mapping(cand)):
                return JobSpec.from_dict(data)
        return None

    def _read_running_lease(self, job_id: str) -> tuple[bool, str | None, str | None]:
        _, running_dir, _ = self._job_dirs(job_id)
        alt_lease, worker_lease = self.running_root / f"{job_id}.lease.json", self.jobs_dir / "leases" / f"{job_id}.json"
        has_running = running_dir.exists() or alt_lease.exists()
        for candidate in (running_dir / "lease.json", worker_lease, alt_lease):
            if candidate.is_file():
                data = _read_json_mapping(candidate)
                worker, expires = data.get("worker_id"), data.get("lease_expires_at") or data.get("expires_at")
                return True, (worker if isinstance(worker, str) and worker.strip() else None), (expires if isinstance(expires, str) and expires.strip() else None)
        return has_running, None, None

    def _stage_snapshot(
        self, spec: JobSpec, stage_dir: Path, *, dry_run: bool, snapshot_manifest: SnapshotManifest | None,
        snapshot_dir: Path | None, export_flag: bool, export_kwargs: Mapping[str, Any],
    ) -> SnapshotManifest | None:
        snap_out = stage_dir / "snapshot"
        if snapshot_dir is not None:
            manifest = stage_verified_snapshot_dir(Path(snapshot_dir), snap_out, dry_run=dry_run)
        elif self._exporter is not None or export_flag or export_kwargs or spec.snapshot_id is not None:
            if snapshot_manifest is not None and self._exporter is None and not export_flag and not export_kwargs:
                raise BundleVerificationError("Cannot stage snapshot_manifest without snapshot_dir or exporter")
            snap_out.mkdir(parents=True, exist_ok=True)
            manifest = self._get_exporter().export_snapshot(snap_out, date_window=spec.date_window, **dict(export_kwargs))
            if not dry_run and not (snap_out / "manifest.json").exists():
                write_snapshot_manifest(snap_out / "manifest.json", manifest)
            if not dry_run:
                _verify_staged_snapshot_tree(snap_out, manifest)
        else:
            return None

        if snapshot_manifest is not None and snapshot_manifest != manifest:
            raise BundleVerificationError("Snapshot manifest disagrees with provided snapshot_manifest")
        if spec.snapshot_id is not None and manifest.snapshot_id != spec.snapshot_id:
            raise BundleVerificationError(f"snapshot_id mismatch: {manifest.snapshot_id!r} != {spec.snapshot_id!r}")
        return manifest

    def _stage_job_payload(
        self, spec: JobSpec, stage_dir: Path, *, dry_run: bool, source_root: Path,
        snapshot_manifest: SnapshotManifest | None, snapshot_dir: Path | None, kwargs: Mapping[str, Any],
    ) -> tuple[JobSpec, SnapshotManifest | None, dict[str, Any]]:
        snap = self._stage_snapshot(spec, stage_dir, dry_run=dry_run, snapshot_manifest=snapshot_manifest, snapshot_dir=snapshot_dir, export_flag=bool(kwargs.get("export_snapshot", False)), export_kwargs=dict(kwargs.get("export_kwargs") or {}))
        spec_for_pack = replace(
            spec, snapshot_id=snap.snapshot_id,
            binding_hash=spec.binding_hash or snap.binding_hash,
            profile_hash=spec.profile_hash or snap.market_db_profile_hash,
        ) if snap is not None else spec
        pack_res = self._get_packer().pack_job(spec_for_pack, source_root, stage_dir, dry_run=dry_run, **dict(kwargs.get("pack_kwargs") or {}))
        audit = dict(pack_res) if isinstance(pack_res, Mapping) else {"packed": True}
        if isinstance(raw_eff := audit.get("job_spec"), Mapping):
            eff_spec = JobSpec.from_dict(raw_eff)
        elif not dry_run and (jf := stage_dir / "job.json").is_file() and (jd := _read_json_mapping(jf)):
            eff_spec = JobSpec.from_dict(jd)
        elif isinstance(ph := audit.get("source_hash"), str) and ph.strip():
            eff_spec = replace(spec_for_pack, source_hash=ph)
        else:
            eff_spec = spec_for_pack
        if snap is not None:
            eff_spec = replace(
                eff_spec, snapshot_id=snap.snapshot_id,
                binding_hash=eff_spec.binding_hash or snap.binding_hash,
                profile_hash=eff_spec.profile_hash or snap.market_db_profile_hash,
            )
        if not dry_run and (not (stage_dir / "job.json").is_file() or _read_json_mapping(stage_dir / "job.json") != eff_spec.to_dict()):
            atomic_write_json(stage_dir / "job.json", eff_spec.to_dict())
        return eff_spec, snap, audit

    def _validate_submit_args(self, spec: JobSpec, kwargs: Mapping[str, Any]) -> tuple[Path, SnapshotManifest | None, Path | None, float, str | None]:
        self._job_dirs(spec.job_id)
        if not (src_root := Path(kwargs.get("source_root") or self.workspace_root)).is_dir():
            raise ValueError(f"source_root is not an existing directory: {src_root}")
        snap_in = kwargs.get("snapshot_manifest")
        if snap_in is not None and not isinstance(snap_in, SnapshotManifest):
            snap_in = SnapshotManifest.from_dict(snap_in)
        snap_dir = Path(raw_sd) if (raw_sd := kwargs.get("snapshot_dir")) is not None else None
        lease_ttl = self._validate_ttl(kwargs.get("lease_ttl_sec", self.default_lease_ttl_sec), "lease_ttl_sec")
        lease_exp = kwargs.get("lease_expires_at")
        if lease_exp is not None and _parse_iso_utc(lease_exp) is None:
            raise ValueError(f"lease_expires_at must be a valid ISO-8601 timestamp, got {lease_exp!r}")
        return src_root, snap_in, snap_dir, lease_ttl, lease_exp

    def submit(self, spec: JobSpec, *, dry_run: bool = False, **kwargs: Any) -> BackendSubmission:
        ensure_remote_enabled()
        src_root, snap_in, snap_dir, lease_ttl, lease_exp = self._validate_submit_args(spec, kwargs)
        if dry_run:
            with tempfile.TemporaryDirectory(prefix="remote-dry-run-") as tmp_str:
                eff_spec, snap, audit = self._stage_job_payload(spec, Path(tmp_str), dry_run=True, source_root=src_root, snapshot_manifest=snap_in, snapshot_dir=snap_dir, kwargs=kwargs)
            if snap is not None and "snapshot_id" not in audit:
                audit["snapshot_id"] = snap.snapshot_id
            return BackendSubmission(job_id=eff_spec.job_id, executor="colab", state=RemoteJobState.PACKED.value, remote_job_dir=None, dry_run=True, audit_summary=audit, snapshot_manifest=snap, created_at=_utc_now_iso())
        with self._job_lock(spec.job_id):
            return self._submit_unlocked(spec, src_root, snap_in, snap_dir, lease_ttl, lease_exp, kwargs)

    def _submit_unlocked(
        self, spec: JobSpec, src_root: Path, snap_in: SnapshotManifest | None, snap_dir: Path | None,
        lease_ttl: float, lease_exp: str | None, kwargs: Mapping[str, Any],
    ) -> BackendSubmission:
        if self.ledger.get(spec.job_id) is not None:
            self._status_unlocked(spec.job_id)
        existing = self.ledger.get(spec.job_id)
        if existing is not None and existing.state is not RemoteJobState.EXPIRED:
            raise LedgerTransitionError(f"Job {spec.job_id!r} already registered in state {existing.state.value!r}")

        staging_parent = self.jobs_dir / ".staging"
        staging_parent.mkdir(parents=True, exist_ok=True)
        self.pending_root.mkdir(parents=True, exist_ok=True)
        pending_dir, running_dir, _ = self._job_dirs(spec.job_id)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{spec.job_id}.", dir=str(staging_parent)))
        try:
            eff_spec, snap, audit = self._stage_job_payload(spec, stage_dir, dry_run=False, source_root=src_root, snapshot_manifest=snap_in, snapshot_dir=snap_dir, kwargs=kwargs)
            with self._claim_lock(eff_spec.job_id) as assert_lock_owned:
                if self.ledger.get(eff_spec.job_id) is not None:
                    self._status_unlocked(eff_spec.job_id)
                existing = self.ledger.get(eff_spec.job_id)
                if existing is not None and existing.state is not RemoteJobState.EXPIRED:
                    raise LedgerTransitionError(f"Job {eff_spec.job_id!r} transitioned to {existing.state.value!r} while staging")
                if existing is not None and ((existing.source_hash and existing.source_hash != eff_spec.source_hash) or existing.snapshot_id != eff_spec.snapshot_id):
                    raise LedgerTransitionError("Cannot change job identity (source_hash/snapshot_id) when requeuing expired job")
                assert_lock_owned()
                if existing is not None:
                    if running_dir.exists():
                        shutil.rmtree(running_dir)
                    (self.running_root / f"{eff_spec.job_id}.lease.json").unlink(missing_ok=True)
                    (self.jobs_dir / "leases" / f"{eff_spec.job_id}.json").unlink(missing_ok=True)
                if pending_dir.exists():
                    shutil.rmtree(pending_dir)
                meta = {"pending_dir": str(pending_dir), "lease_ttl_sec": lease_ttl, "audit_summary": audit, "job_spec": eff_spec.to_dict()}
                assert_lock_owned()
                if existing is None:
                    self.ledger.register(eff_spec.job_id, executor="colab", command=eff_spec.command, source_hash=eff_spec.source_hash, snapshot_id=eff_spec.snapshot_id, lease_expires_at=lease_exp, metadata=meta, initial_state=RemoteJobState.PACKED)
                    entry = self.ledger.transition(eff_spec.job_id, RemoteJobState.SUBMITTED)
                else:
                    meta["resubmitted_at"] = _utc_now_iso()
                    entry = self.ledger.transition(eff_spec.job_id, RemoteJobState.SUBMITTED, lease_expires_at=lease_exp, metadata_updates=meta)
                try:
                    os.replace(stage_dir, pending_dir)
                except BaseException as exc:
                    self.ledger.transition(eff_spec.job_id, RemoteJobState.FAILED, error=f"Failed to publish pending job: {exc}")
                    raise
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        return BackendSubmission(job_id=eff_spec.job_id, executor="colab", state=entry.state.value, remote_job_dir=str(pending_dir), dry_run=False, audit_summary=audit, snapshot_manifest=snap, created_at=entry.created_at)

    def _status_unlocked(self, job_id: str) -> RemoteJobStatus:
        if (entry := self.ledger.get(job_id)) is None:
            raise LedgerTransitionError(f"Unknown job_id in ledger: {job_id!r}")
        if entry.state in _TERMINAL_STATES:
            return entry.to_status()

        _, _, result_dir = self._job_dirs(job_id)
        now = _utc_now()
        if entry.state in {RemoteJobState.SUBMITTED, RemoteJobState.RUNNING, RemoteJobState.EXPIRED}:
            if (result_dir / "CANCELLED").exists():
                return self.ledger.transition(job_id, RemoteJobState.CANCELLED, error="Job cancelled").to_status()
            if (failed_marker := result_dir / "FAILED").exists():
                return self.ledger.transition(job_id, RemoteJobState.FAILED, error=_read_error_marker(failed_marker)).to_status()
            if (result_dir / "COMPLETE").exists():
                if entry.state is RemoteJobState.EXPIRED:
                    self.ledger.transition(job_id, RemoteJobState.SUBMITTED, metadata_updates={"reclaimed_complete": True})
                return self.ledger.transition(job_id, RemoteJobState.COLLECTED).to_status()

            has_running, worker_id, disk_exp = self._read_running_lease(job_id)
            if entry.state is RemoteJobState.EXPIRED:
                if has_running and disk_exp is not None and (exp_dt := _parse_iso_utc(disk_exp)) is not None and exp_dt > now:
                    self.ledger.transition(job_id, RemoteJobState.SUBMITTED, metadata_updates={"reclaimed_running": True})
                    return self.ledger.transition(job_id, RemoteJobState.RUNNING, worker_id=worker_id, lease_expires_at=disk_exp).to_status()
                return entry.to_status()

            if has_running and entry.state is RemoteJobState.SUBMITTED:
                entry = self.ledger.transition(job_id, RemoteJobState.RUNNING, worker_id=worker_id, lease_expires_at=disk_exp)
            effective_exp = disk_exp or entry.lease_expires_at
            if effective_exp is not None and (exp_dt := _parse_iso_utc(effective_exp)) is not None and exp_dt <= now:
                hint = f"Lease expired at {effective_exp}; call requeue_expired({job_id!r}) or resubmit."
                entry = self.ledger.transition(job_id, RemoteJobState.EXPIRED, worker_id=worker_id, lease_expires_at=effective_exp, error=hint, metadata_updates={"recovery_hint": hint})
        return entry.to_status()

    def status(self, job_id: str) -> RemoteJobStatus:
        ensure_remote_enabled()
        with self._try_job_lock(job_id) as acquired:
            if acquired:
                return self._status_unlocked(job_id)
        if (entry := self.ledger.get(job_id)) is None:
            raise LedgerTransitionError(f"Unknown job_id in ledger: {job_id!r}")
        return entry.to_status()

    def poll(self, job_id: str, *, wait_sec: float = 0.0, poll_interval_sec: float = 1.0) -> RemoteJobStatus:
        if wait_sec < 0 or poll_interval_sec <= 0:
            raise ValueError(f"poll requires wait_sec >= 0 and poll_interval_sec > 0; got ({wait_sec}, {poll_interval_sec})")
        deadline = time.monotonic() + wait_sec
        current = self.status(job_id)
        if wait_sec == 0 or current.state in _READY_OR_TERMINAL:
            return current
        while (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(poll_interval_sec, remaining))
            current = self.status(job_id)
            if current.state in _READY_OR_TERMINAL:
                return current
        return current

    def collect(self, job_id: str, target_dir: Path, **kwargs: Any) -> ExecutionResult:
        ensure_remote_enabled()
        with self._job_lock(job_id):
            self._status_unlocked(job_id)
            if (entry := self.ledger.get(job_id)) is None:
                raise LedgerTransitionError(f"Unknown job_id in ledger: {job_id!r}")
            _, _, result_dir = self._job_dirs(job_id)
            req_target = Path(target_dir).expanduser().resolve()
            if entry.state is RemoteJobState.IMPORTED:
                rec_raw = entry.metadata.get("target_dir") if isinstance(entry.metadata, Mapping) else None
                if isinstance(rec_raw, str) and rec_raw.strip():
                    rec_target = Path(rec_raw).expanduser().resolve()
                    if req_target != rec_target:
                        raise ValueError(
                            f"Job {job_id!r} already imported at {rec_target}; cannot re-collect to {req_target}"
                        )
                raw_b = entry.metadata.get("imported_bundle")
                cached_b = ResultBundle.from_dict(raw_b) if isinstance(raw_b, Mapping) else self._try_read_bundle(result_dir)
                cached_payload = dict(entry.metadata.get("import_payload", {}))
                if isinstance(rec_raw, str) and rec_raw.strip():
                    cached_payload.setdefault("target_dir", str(Path(rec_raw).expanduser().resolve()))
                return ExecutionResult(ok=True, job_id=job_id, executor="colab", state=RemoteJobState.IMPORTED.value, payload=cached_payload, artifacts=tuple(entry.metadata.get("imported_artifacts", ())), bundle=cached_b, already_imported=True)
            if entry.state is not RemoteJobState.COLLECTED:
                return ExecutionResult(ok=False, job_id=job_id, executor="colab", state=entry.state.value, error=entry.error or f"Job {job_id!r} is not complete (current state: {entry.state.value})")
            if not (result_dir / "COMPLETE").exists():
                self.ledger.transition(job_id, RemoteJobState.FAILED, error="Missing COMPLETE marker")
                raise BundleVerificationError(f"Result directory missing COMPLETE marker for {job_id!r}")

            if (expected_job := kwargs.get("expected_job")) is None:
                raw_spec = entry.metadata.get("job_spec")
                expected_job = JobSpec.from_dict(raw_spec) if isinstance(raw_spec, Mapping) else self._load_job_spec(job_id)
            policy_keys = ("non_temporal_artifacts", "artifact_schemas", "staging_inspector")
            trust_keys = ("expected_job", "expected_source_hash", "expected_binding_hash", "expected_profile_hash", "expected_output_context", "max_feature_end")
            raw_import_kw = dict(kwargs.get("import_kwargs") or {})
            verify_kwargs = {
                "expected_job": expected_job,
                **{f"expected_{k}": kwargs.get(f"expected_{k}") or (getattr(expected_job, k) if expected_job else None) for k in ("source_hash", "binding_hash", "profile_hash", "output_context")},
                "max_feature_end": kwargs.get("max_feature_end") or (expected_job.date_window["feature_end"] if expected_job else None),
                **{k: v for k in policy_keys if (v := (kwargs.get(k) if kwargs.get(k) is not None else raw_import_kw.get(k))) is not None},
            }
            import_only_kw = {k: v for k, v in raw_import_kw.items() if k not in policy_keys and k not in trust_keys}
            importer = self._get_importer()
            try:
                verify_res = importer.verify_bundle(result_dir, **verify_kwargs)
                if not verify_res.ok:
                    raise BundleVerificationError("; ".join(verify_res.errors) or f"Bundle verification failed for {job_id!r}")
            except BaseException as exc:
                self.ledger.transition(job_id, RemoteJobState.FAILED, error=str(exc))
                raise

            import_out = importer.import_bundle(result_dir, req_target, **import_only_kw, **verify_kwargs)

            bundle = self._try_read_bundle(result_dir)
            payload = dict(import_out) if isinstance(import_out, Mapping) else {}
            payload.setdefault("target_dir", str(req_target))
            raw_arts = payload.get("artifacts")
            artifacts = tuple(str(a) for a in raw_arts) if isinstance(raw_arts, (list, tuple)) else (tuple(a.relpath for a in bundle.artifacts) if bundle is not None else ())
            meta_updates: dict[str, Any] = {"imported_artifacts": list(artifacts), "import_payload": payload, "target_dir": str(req_target)}
            if bundle is not None:
                meta_updates["imported_bundle"] = bundle.to_dict()
            self.ledger.transition(job_id, RemoteJobState.IMPORTED, bundle_id=verify_res.bundle_id, metadata_updates=meta_updates)
            return ExecutionResult(ok=True, job_id=job_id, executor="colab", state=RemoteJobState.IMPORTED.value, payload=payload, artifacts=artifacts, bundle=bundle, already_imported=False)

    def _try_read_bundle(self, result_dir: Path) -> ResultBundle | None:
        for name in ("bundle.json", "result_bundle.json"):
            if (cand := result_dir / name).is_file():
                return read_result_bundle(cand, verify_hash=False)
        return None

    def cancel(self, job_id: str) -> RemoteJobStatus:
        ensure_remote_enabled()
        with self._job_lock(job_id):
            with self._claim_lock(job_id) as assert_lock_owned:
                self._status_unlocked(job_id)
                if (entry := self.ledger.get(job_id)) is None:
                    raise LedgerTransitionError(f"Unknown job_id in ledger: {job_id!r}")
                if entry.state in _TERMINAL_STATES:
                    return entry.to_status()
                assert_lock_owned()
                pending_dir, running_dir, result_dir = self._job_dirs(job_id)
                cancel_payload = {"job_id": job_id, "cancelled_at": _utc_now_iso()}
                atomic_write_json(result_dir / "CANCELLED", cancel_payload)
                for q_dir in (pending_dir, running_dir):
                    if q_dir.is_dir():
                        with suppress(OSError):
                            atomic_write_json(q_dir / "CANCELLED", cancel_payload)
                assert_lock_owned()
                shutil.rmtree(pending_dir, ignore_errors=True)
                assert_lock_owned()
                return self.ledger.transition(job_id, RemoteJobState.CANCELLED, error="Cancelled by user").to_status()

    def requeue_expired(self, job_id: str, spec: JobSpec | None = None, **kwargs: Any) -> BackendSubmission:
        """Re-submit an expired job back into jobs/pending/ using EXPIRED -> SUBMITTED transition."""
        ensure_remote_enabled()
        with self._job_lock(job_id):
            if (current := self._status_unlocked(job_id)).state != RemoteJobState.EXPIRED.value:
                raise LedgerTransitionError(f"Only expired jobs can be requeued; job {job_id!r} is in state {current.state!r}")
            resolved_spec = spec
            if resolved_spec is None:
                entry = self.ledger.get(job_id)
                raw_spec = entry.metadata.get("job_spec") if entry is not None else None
                resolved_spec = JobSpec.from_dict(raw_spec) if isinstance(raw_spec, Mapping) else self._load_job_spec(job_id)
            if resolved_spec is None:
                raise RemoteExecutionError(f"Cannot requeue expired job {job_id!r}: JobSpec not found on disk or ledger; pass spec=...")
            src_root, snap_in, snap_dir, lease_ttl, lease_exp = self._validate_submit_args(resolved_spec, kwargs)
            return self._submit_unlocked(resolved_spec, src_root, snap_in, snap_dir, lease_ttl, lease_exp, kwargs)

    def run(self, spec: JobSpec, *, target_dir: Path | None = None, wait_sec: float | None = None, dry_run: bool = False, **kwargs: Any) -> ExecutionResult:
        submission = self.submit(spec, dry_run=dry_run, **kwargs)
        if dry_run:
            return ExecutionResult(ok=True, job_id=spec.job_id, executor="colab", state=submission.state, payload={"dry_run": True, "audit_summary": submission.audit_summary, "snapshot_manifest": submission.snapshot_manifest.to_dict() if submission.snapshot_manifest else None})
        current = self.poll(spec.job_id, wait_sec=0.0 if wait_sec is None else float(wait_sec), poll_interval_sec=float(kwargs.get("poll_interval_sec", 1.0)))
        if current.state == RemoteJobState.COLLECTED.value:
            return self.collect(spec.job_id, Path(target_dir) if target_dir is not None else self.workspace_root, **kwargs)
        if current.state in {RemoteJobState.FAILED.value, RemoteJobState.EXPIRED.value, RemoteJobState.CANCELLED.value}:
            return ExecutionResult(ok=False, job_id=spec.job_id, executor="colab", state=current.state, error=current.error or f"Job {spec.job_id!r} ended in state {current.state}")
        return ExecutionResult(ok=True, job_id=spec.job_id, executor="colab", state=current.state, payload={"job_id": spec.job_id, "status": current.state, "remote_job_dir": submission.remote_job_dir})


def get_backend(executor: str, *, remote_dir: str | Path | None = None, **kwargs: Any) -> ExecutionBackend:
    """Thin factory dispatching 'local' -> LocalBackend and 'colab' -> ColabDriveBackend."""
    if not isinstance(executor, str):
        raise ValueError(f"executor must be a string, got {type(executor).__name__}")
    norm = executor.strip().lower()
    if norm == "local":
        return LocalBackend()
    if norm == "colab":
        return ColabDriveBackend(remote_dir=remote_dir, **kwargs)
    raise ValueError(f"Unknown executor {executor!r}; expected 'local' or 'colab'")


__all__ = [
    "ALPHAKILN_CONFIG_ENV_VAR", "ColabDriveBackend", "LocalBackend", "REMOTE_DIR_ENV_VARS",
    "REMOTE_DISABLE_ENV_VAR", "ensure_remote_enabled", "get_backend", "remote_disable_reason", "resolve_remote_dir",
]