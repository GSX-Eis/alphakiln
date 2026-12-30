"""Single-kernel windowed JoinQuant Research batch orchestrator with verify-before-delete and zero-residual audit."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from data_pipeline.extractors.jq_transport import (
    EgressCheckFn, EgressCheckResult, RemoteTransport, SubprocessJqTransport, TransportError, make_clash_direct_egress_check,
)

RATE_LIMIT_KEYWORDS: tuple[str, ...] = ("rate limit", "ratelimit", "too many requests", "quota", "频繁", "上限", "限流", "超限")
_CLEANUP_FAILURE_TOKENS: tuple[str, ...] = (
    "kernel_still_alive",
    "kernel_shutdown",
    "kernel_delete_failed",
    "kernel_inventory_failed",
    "invalid_kernel_inventory",
    "session_inventory_failed",
    "invalid_session_inventory",
    "notebook_cleanup",
)
_HTTP_429_RE = re.compile(
    r"(?:\b(?:http(?:/\d(?:\.\d)?)?(?:[_\s]?status)?|status(?:[_\s]?code)?)[\"']?\s*[:=\s]\s*429\b"
    r"|\b429\s+(?:too many requests|client error)\b"
    r"|\btoo many requests\b[^\n]{0,40}\b429\b)",
    re.IGNORECASE,
)
DEFAULT_MAX_REMOTE_FILES = 4
DEFAULT_MAX_CONSECUTIVE_FAILURES = 2
_SAFE_TOKEN_RE, _HEX64_RE = re.compile(r"^[A-Za-z0-9._-]+$"), re.compile(r"^[0-9a-f]{64}$")
_OP_ERRORS = (TransportError, OSError, RuntimeError, ValueError, TypeError, KeyError, LookupError, json.JSONDecodeError, subprocess.SubprocessError, pa.ArrowException)


class ChunkValidationError(ValueError):
    """Raised when downloaded chunk artifacts fail integrity or schema checks."""


@dataclass(frozen=True)
class ChunkSpec:
    chunk_id: str
    config: dict[str, Any]
    expected_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.chunk_id or ".." in self.chunk_id or not _SAFE_TOKEN_RE.match(self.chunk_id):
            raise ValueError(f"Invalid chunk_id: {self.chunk_id!r}")

    def canonical_config_bytes(self) -> bytes: return json.dumps(self.config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    def config_sha256(self) -> str: return hashlib.sha256(self.canonical_config_bytes()).hexdigest()


@dataclass(frozen=True)
class WindowConfig:
    dataset: str
    task_prefix: str
    remote_extractor: str
    work_dir: Path
    chunks: tuple[ChunkSpec, ...]
    rolling_notebook: str | None = None
    protected_remote_names: frozenset[str] = frozenset()
    unexpected_prefixes: tuple[str, ...] = ()
    expected_columns: tuple[str, ...] = ()
    max_remote_files: int = DEFAULT_MAX_REMOTE_FILES
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES
    audit_log_path: Path | None = None

    def __post_init__(self) -> None:
        if not self.dataset or ".." in self.dataset or not _SAFE_TOKEN_RE.match(self.dataset):
            raise ValueError(f"Invalid dataset name: {self.dataset!r}")
        if not self.task_prefix or not self.remote_extractor or not (1 <= self.max_remote_files <= DEFAULT_MAX_REMOTE_FILES) or self.max_consecutive_failures < 1 or len({c.chunk_id for c in self.chunks}) != len(self.chunks):
            raise ValueError("Invalid window config bounds, duplicate chunk_id, or empty identifiers")

    @property
    def dataset_dir(self) -> Path: return Path(self.work_dir) / "_downloaded" / self.dataset
    @property
    def resolved_audit_log(self) -> Path: return Path(self.audit_log_path) if self.audit_log_path is not None else Path(self.work_dir) / f"{self.dataset}.audit.jsonl"
    def remote_names_for(self, chunk_id: str) -> tuple[str, str, str]: return f"{self.task_prefix}{chunk_id}.parquet", f"{self.task_prefix}{chunk_id}.result.json", f"{self.task_prefix}{chunk_id}.config.json"
    def local_chunk_dir(self, chunk_id: str) -> Path: return self.dataset_dir / chunk_id
    def local_paths_for(self, chunk_id: str) -> tuple[Path, Path]: return self.local_chunk_dir(chunk_id) / f"{chunk_id}.parquet", self.local_chunk_dir(chunk_id) / f"{chunk_id}.result.json"
    def staging_chunk_dir(self, chunk_id: str) -> Path: return Path(self.work_dir) / "_staging" / self.dataset / chunk_id


@dataclass
class WindowResult:
    ok: bool
    dataset: str
    dry_run: bool = False
    stop_reason: str | None = None
    planned_chunks: list[str] = field(default_factory=list)
    completed_chunks: list[str] = field(default_factory=list)
    skipped_chunks: list[str] = field(default_factory=list)
    resume_cleaned_chunks: list[str] = field(default_factory=list)
    failed_chunks: list[str] = field(default_factory=list)
    remote_residuals: list[str] = field(default_factory=list)
    audit_log_path: str = ""


def _utc_now() -> str: return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def is_rate_limited(http_status: int | None, output: str | None, error: str | None = None) -> bool:
    combined = f"{output or ''}\n{error or ''}"
    return http_status == 429 or bool(_HTTP_429_RE.search(combined)) or any(k in combined.lower() for k in RATE_LIMIT_KEYWORDS)


def _cleanup_failure_reason(cleanup_ok: bool, cleanup_error: str | None, error: str | None = None) -> str | None:
    detail = f"{cleanup_error or ''}\n{error or ''}".lower()
    if "kernel_still_alive" in detail:
        return "kernel_still_alive"
    if not cleanup_ok or bool((cleanup_error or "").strip()) or any(tok in detail for tok in _CLEANUP_FAILURE_TOKENS):
        return "kernel_cleanup_failed"
    return None

def verify_local_chunk(parquet_path: Path, result_path: Path, chunk: ChunkSpec, *, default_expected_columns: tuple[str, ...] = ()) -> tuple[dict[str, Any], int]:
    """Validate local Parquet and ``.result.json`` integrity before atomic commit or remote delete."""
    if not parquet_path.is_file() or not result_path.is_file():
        raise ChunkValidationError("missing_artifact")
    try:
        sidecar = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ChunkValidationError(f"invalid_result_json:{exc}") from exc
    if not isinstance(sidecar, dict) or sidecar.get("chunk_id") != chunk.chunk_id:
        raise ChunkValidationError("chunk_id_mismatch" if isinstance(sidecar, dict) else "result_json_not_object")
    if str(sidecar.get("config_sha256") or "").lower() != chunk.config_sha256():
        raise ChunkValidationError("config_sha256_mismatch")
    declared_sha = str(sidecar.get("sha256") or "").lower()
    if not _HEX64_RE.match(declared_sha) or _sha256_file(parquet_path) != declared_sha:
        raise ChunkValidationError("parquet_sha256_mismatch")
    declared_rows = sidecar.get("rows")
    if isinstance(declared_rows, bool) or not isinstance(declared_rows, int):
        raise ChunkValidationError("invalid_declared_rows")
    try:
        table = pq.read_table(parquet_path)
    except (OSError, pa.ArrowException, ValueError) as exc:
        raise ChunkValidationError(f"unreadable_parquet:{exc}") from exc
    if int(table.num_rows) != declared_rows or table.num_rows <= 0:
        raise ChunkValidationError("row_count_mismatch" if int(table.num_rows) != declared_rows else "empty_parquet")
    missing = [c for c in (chunk.expected_columns or default_expected_columns) if c not in set(table.column_names)]
    if missing:
        raise ChunkValidationError(f"missing_columns:{','.join(missing)}")
    return sidecar, int(table.num_rows)


def _log_event(path: Path, event: str, dataset: str, started_at: str, t0: float, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "dataset": dataset, "started_at_utc": started_at, "finished_at_utc": _utc_now(), "duration_s": round(time.monotonic() - t0, 4), **fields}, ensure_ascii=False, sort_keys=True) + "\n")

def _extract_cost(sidecar: dict[str, Any] | None) -> tuple[int | str, int | str]:
    if not isinstance(sidecar, dict):
        return "unknown", "unknown"
    return tuple(v if isinstance(v, int) and not isinstance(v, bool) else "unknown" for v in (sidecar.get("api_calls"), sidecar.get("api_raw_rows")))  # type: ignore[return-value]

def _read_sidecar(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        return parsed if isinstance(parsed, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

def _try_verify_sha(pq_path: Path, res_path: Path, chunk: ChunkSpec, cols: tuple[str, ...]) -> str | None:
    try:
        return str(verify_local_chunk(pq_path, res_path, chunk, default_expected_columns=cols)[0]["sha256"]).lower()
    except ChunkValidationError:
        return None


def _publish_verified_dir(src_dir: Path, target_dir: Path) -> None:
    """Atomically publish a verified chunk directory via a single ``os.replace`` commit point."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if target_dir.exists() or target_dir.is_symlink():
        shutil.rmtree(target_dir) if target_dir.is_dir() and not target_dir.is_symlink() else target_dir.unlink()
    os.replace(src_dir, target_dir)

def _verify_remote_matches_local(config: WindowConfig, transport: RemoteTransport, chunk: ChunkSpec, local_sha: str, leftovers: Sequence[str]) -> str | None:
    pq_remote, res_remote, cfg_remote = config.remote_names_for(chunk.chunk_id)
    check_dir = Path(config.work_dir) / "_staging" / config.dataset / f"{chunk.chunk_id}.resume_verify"
    shutil.rmtree(check_dir, ignore_errors=True)
    try:
        check_dir.mkdir(parents=True, exist_ok=True)
        for name in leftovers:
            dest = check_dir / Path(name).name
            transport.download_file(name, dest)
            if name == pq_remote and _sha256_file(dest) != local_sha:
                return f"remote parquet sha256 mismatch for {chunk.chunk_id}"
            if name == res_remote:
                sc = _read_sidecar(dest)
                if not sc or sc.get("chunk_id") != chunk.chunk_id or str(sc.get("config_sha256") or "").lower() != chunk.config_sha256() or str(sc.get("sha256") or "").lower() != local_sha:
                    return f"remote sidecar identity mismatch for {chunk.chunk_id}"
            if name == cfg_remote and _sha256_file(dest) != chunk.config_sha256():
                return f"remote config sha256 mismatch for {chunk.chunk_id}"
        return None
    except _OP_ERRORS as exc:
        return f"remote identity verification error: {exc}"
    finally:
        shutil.rmtree(check_dir, ignore_errors=True)


def _check_remote_gate(config: WindowConfig, transport: RemoteTransport, allowed: set[str]) -> tuple[list[str], str | None, str | None]:
    try:
        remote_files = transport.list_remote()
    except _OP_ERRORS as exc:
        return [], "remote_list_failed", str(exc)
    task_owned = {f for f in remote_files if f.startswith(config.task_prefix)}
    if len(task_owned) > config.max_remote_files:
        return remote_files, "remote_file_limit_exceeded", f"task files {len(task_owned)} > {config.max_remote_files}"
    unexpected = sorted(f for f in remote_files if f not in config.protected_remote_names and ((f.startswith(config.task_prefix) and f not in allowed) or any(f.startswith(p) for p in config.unexpected_prefixes)))
    return (remote_files, "unexpected_remote_residuals", f"unexpected remote files: {unexpected}") if unexpected else (remote_files, None, None)

def _delete_remote_files(config: WindowConfig, transport: RemoteTransport, targets: Sequence[str]) -> tuple[str | None, list[str], str | None]:
    deletable = [name for name in targets if name not in config.protected_remote_names]
    for idx, name in enumerate(deletable):
        try:
            transport.delete_remote(name)
        except _OP_ERRORS as exc:
            return f"remote_delete_failed:{name}", deletable[idx:], str(exc)
    return None, [], None


def run_window(config: WindowConfig, transport: RemoteTransport, *, dry_run: bool = False, egress_check: EgressCheckFn | None = None) -> WindowResult:
    """Execute one single-kernel windowed extraction batch with verify-before-delete and zero-residual audit."""
    audit_path = config.resolved_audit_log
    result = WindowResult(ok=False, dataset=config.dataset, dry_run=dry_run, audit_log_path=str(audit_path))
    verified_shas: dict[str, str] = {}
    recoverable: dict[str, tuple[Path, str]] = {}
    for chunk in config.chunks:
        if (sha := _try_verify_sha(*config.local_paths_for(chunk.chunk_id), chunk, config.expected_columns)) is not None:
            verified_shas[chunk.chunk_id] = sha
            result.skipped_chunks.append(chunk.chunk_id)
        else:
            sdir = config.staging_chunk_dir(chunk.chunk_id)
            if (ssha := _try_verify_sha(sdir / f"{chunk.chunk_id}.parquet", sdir / f"{chunk.chunk_id}.result.json", chunk, config.expected_columns)) is not None:
                recoverable[chunk.chunk_id] = (sdir, ssha)
                result.skipped_chunks.append(chunk.chunk_id)
            else:
                result.planned_chunks.append(chunk.chunk_id)
    if dry_run:
        result.ok = True
        return result

    window_start, window_t0 = _utc_now(), time.monotonic()
    if egress_check is not None:
        try:
            raw = egress_check()
            egress = raw if isinstance(raw, EgressCheckResult) else EgressCheckResult(ok=bool(raw))
        except _OP_ERRORS as exc:
            egress = EgressCheckResult(ok=False, detail=str(exc))
        if not egress.ok:
            result.stop_reason = "egress_check_failed"
            _log_event(audit_path, "window_aborted", config.dataset, window_start, window_t0, ok=False, stop_reason=result.stop_reason, egress_detail=egress.detail, egress_rule=egress.rule, remote_residuals=[])
            return result

    result.skipped_chunks.clear()
    stop_reason, completed_normally, consecutive_failures = None, False, 0
    persistent = {config.remote_extractor} | ({config.rolling_notebook} if config.rolling_notebook else set())

    def _set_stop(reason: str) -> None:
        nonlocal stop_reason
        if stop_reason is None:
            stop_reason = reason

    def _abort(event: str, reason: str, started_at: str, t0: float, *, chunk_id: str | None, **fields: Any) -> WindowResult:
        if chunk_id is not None:
            result.failed_chunks.append(chunk_id)
        _set_stop(reason)
        _log_event(audit_path, event, config.dataset, started_at, t0, chunk_id=chunk_id, **fields)
        return result

    def _finalize() -> None:
        finalize_error: str | None = None
        if not completed_normally and stop_reason is None:
            _set_stop("window_interrupted")
        try:
            remote_after = transport.list_remote()
            if stop_reason is None:
                own_work = sorted(f for f in remote_after if f in persistent and f.startswith(config.task_prefix) and f not in config.protected_remote_names)
                if own_work:
                    del_err, _, del_detail = _delete_remote_files(config, transport, own_work)
                    if del_err is not None:
                        _set_stop(del_err)
                        finalize_error = del_detail
                    remote_after = transport.list_remote()
            residuals = sorted(f for f in remote_after if f.startswith(config.task_prefix) and f not in config.protected_remote_names)
        except _OP_ERRORS as exc:
            residuals, finalize_error = [], str(exc)
            _set_stop("finalize_remote_list_failed")
        if residuals:
            _set_stop("remote_residuals_remaining")
        result.remote_residuals, result.stop_reason = residuals, stop_reason
        result.ok = completed_normally and stop_reason is None and not residuals
        _log_event(audit_path, "window_complete" if result.ok else "window_aborted", config.dataset, window_start, window_t0, ok=result.ok, stop_reason=stop_reason, finalize_error=finalize_error, completed_chunks=list(result.completed_chunks), skipped_chunks=list(result.skipped_chunks), resume_cleaned_chunks=list(result.resume_cleaned_chunks), failed_chunks=list(result.failed_chunks), remote_residuals=residuals)

    try:
        for cid, (sdir, ssha) in recoverable.items():
            try:
                _publish_verified_dir(sdir, config.local_chunk_dir(cid))
                verified_shas[cid] = ssha
            except OSError as exc:
                return _abort("chunk_failed", f"local_publish_failed:{exc}", window_start, window_t0, chunk_id=cid, status="publish_failed", error=str(exc), api_calls="unknown", api_raw_rows="unknown")

        verified_remote = {n for c in config.chunks if c.chunk_id in verified_shas for n in config.remote_names_for(c.chunk_id)}
        first_pending = next((c for c in config.chunks if c.chunk_id not in verified_shas), None)
        init_allowed = persistent | verified_remote | (set(config.remote_names_for(first_pending.chunk_id)) if first_pending else set())
        initial_remote, gate_err, gate_detail = _check_remote_gate(config, transport, init_allowed)
        if gate_err is not None:
            return _abort("gate_failed", gate_err, window_start, window_t0, chunk_id=None, status=gate_err, error=gate_detail, api_calls="unknown", api_raw_rows="unknown")
        initial_set = set(initial_remote)

        for chunk in (c for c in config.chunks if c.chunk_id in verified_shas):
            c_start, c_t0 = _utc_now(), time.monotonic()
            leftovers = [n for n in config.remote_names_for(chunk.chunk_id) if n in initial_set and n not in config.protected_remote_names]
            if not leftovers:
                result.skipped_chunks.append(chunk.chunk_id)
                _log_event(audit_path, "chunk_skipped", config.dataset, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=0, status="skipped", api_calls=0, api_raw_rows=0)
                continue
            mismatch = _verify_remote_matches_local(config, transport, chunk, verified_shas[chunk.chunk_id], leftovers)
            if mismatch is not None:
                return _abort("chunk_failed", "resume_remote_mismatch", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=0, status="resume_remote_mismatch", error=mismatch, remaining_remote_files=leftovers, api_calls=0, api_raw_rows=0)
            del_err, remaining, del_detail = _delete_remote_files(config, transport, leftovers)
            if del_err is not None:
                return _abort("chunk_delete_failed", del_err, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=0, status="delete_failed", error=del_detail, remaining_remote_files=remaining, api_calls=0, api_raw_rows=0)
            initial_set.difference_update(leftovers)
            verified_remote.difference_update(leftovers)
            result.resume_cleaned_chunks.append(chunk.chunk_id)
            _log_event(audit_path, "chunk_resume_cleanup", config.dataset, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=0, status="resume_cleaned", cleaned_remote_files=leftovers, api_calls=0, api_raw_rows=0)

        for chunk in (c for c in config.chunks if c.chunk_id not in verified_shas):
            pq_remote, res_remote, cfg_remote = config.remote_names_for(chunk.chunk_id)
            chunk_remote, attempt = (pq_remote, res_remote, cfg_remote), 0
            while True:
                attempt += 1
                c_start, c_t0 = _utc_now(), time.monotonic()
                remote_files, gate_err, gate_detail = _check_remote_gate(config, transport, persistent | verified_remote | set(chunk_remote))
                if gate_err is not None:
                    return _abort("gate_failed", gate_err, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status=gate_err, error=gate_detail, api_calls="unknown", api_raw_rows="unknown")
                remote_set = set(remote_files)
                has_pq, has_res = pq_remote in remote_set, res_remote in remote_set
                existing_remote = [n for n in chunk_remote if n in remote_set]
                if has_pq != has_res:
                    return _abort("chunk_failed", "resume_partial_remote_artifacts", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="resume_partial_remote_artifacts", error=f"partial remote artifacts for {chunk.chunk_id}: {existing_remote}", remaining_remote_files=existing_remote, api_calls="unknown", api_raw_rows="unknown")
                resuming_remote = has_pq and has_res
                if not resuming_remote:
                    task_owned = {f for f in remote_files if f.startswith(config.task_prefix)}
                    peak = task_owned | {f for f in chunk_remote if f.startswith(config.task_prefix)}
                    if len(peak) > config.max_remote_files:
                        return _abort("gate_failed", "remote_file_limit_exceeded", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="remote_file_limit_exceeded", error=f"task files {len(task_owned)} (peak {len(peak)}) > {config.max_remote_files}", api_calls="unknown", api_raw_rows="unknown")
                staging_dir = config.staging_chunk_dir(chunk.chunk_id)
                try:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    staging_dir.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    return _abort("chunk_failed", f"local_staging_failed:{exc}", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="staging_failed", error=str(exc), api_calls="unknown", api_raw_rows="unknown")
                staged_pq, staged_res = staging_dir / f"{chunk.chunk_id}.parquet", staging_dir / f"{chunk.chunk_id}.result.json"
                try:
                    if not resuming_remote:
                        transport.upload_bytes(cfg_remote, chunk.canonical_config_bytes())
                        run_res = transport.run_extractor(config.remote_extractor, cfg_remote, notebook_name=config.rolling_notebook)
                        if not run_res.ok or run_res.http_status == 429 or not run_res.cleanup_ok or run_res.cleanup_error:
                            raise TransportError(
                                run_res.error or run_res.cleanup_error or run_res.output or "remote extractor failed",
                                http_status=run_res.http_status,
                                output=run_res.output,
                                cleanup_ok=run_res.cleanup_ok,
                                cleanup_error=run_res.cleanup_error,
                            )
                    transport.download_file(pq_remote, staged_pq)
                    transport.download_file(res_remote, staged_res)
                    sidecar, row_count = verify_local_chunk(staged_pq, staged_res, chunk, default_expected_columns=config.expected_columns)
                except ChunkValidationError as exc:
                    api_calls, api_raw_rows = _extract_cost(_read_sidecar(staged_res))
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    if resuming_remote:
                        return _abort("chunk_failed", f"resume_validation_failed:{exc}", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="resume_validation_failed", error=str(exc), remaining_remote_files=existing_remote, api_calls=api_calls, api_raw_rows=api_raw_rows)
                    return _abort("chunk_failed", f"validation_failed:{exc}", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="validation_failed", error=str(exc), api_calls=api_calls, api_raw_rows=api_raw_rows)
                except _OP_ERRORS as exc:
                    http_status, output_txt = (exc.http_status, exc.output) if isinstance(exc, TransportError) else (None, "")
                    cleanup_ok = exc.cleanup_ok if isinstance(exc, TransportError) else True
                    cleanup_error = exc.cleanup_error if isinstance(exc, TransportError) else None
                    cleanup_reason = _cleanup_failure_reason(cleanup_ok, cleanup_error, str(exc))
                    if cleanup_reason is not None:
                        shutil.rmtree(staging_dir, ignore_errors=True)
                        return _abort(
                            "chunk_failed",
                            cleanup_reason,
                            c_start,
                            c_t0,
                            chunk_id=chunk.chunk_id,
                            attempt=attempt,
                            status=cleanup_reason,
                            http_status=http_status,
                            error=str(exc),
                            cleanup_ok=False,
                            cleanup_error=cleanup_error or str(exc),
                            api_calls="unknown",
                            api_raw_rows="unknown",
                        )
                    if is_rate_limited(http_status, output_txt, str(exc)):
                        shutil.rmtree(staging_dir, ignore_errors=True)
                        return _abort("chunk_failed", "rate_limited", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="rate_limited", http_status=http_status, error=str(exc), api_calls="unknown", api_raw_rows="unknown")
                    consecutive_failures += 1
                    api_calls, api_raw_rows = _extract_cost(_read_sidecar(staged_res))
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    _log_event(audit_path, "chunk_failed", config.dataset, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="resume_download_failed" if resuming_remote else "run_failed", http_status=http_status, error=str(exc), consecutive_failures=consecutive_failures, api_calls=api_calls, api_raw_rows=api_raw_rows)
                    if consecutive_failures >= config.max_consecutive_failures:
                        result.failed_chunks.append(chunk.chunk_id)
                        _set_stop("max_consecutive_failures_reached")
                        return result
                    continue

                api_calls, api_raw_rows = _extract_cost(sidecar)
                try:
                    _publish_verified_dir(staging_dir, config.local_chunk_dir(chunk.chunk_id))
                except OSError as exc:
                    return _abort("chunk_failed", f"local_publish_failed:{exc}", c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="publish_failed", rows=row_count, error=str(exc), api_calls=api_calls, api_raw_rows=api_raw_rows)

                delete_targets = [n for n in existing_remote if n not in config.protected_remote_names] if resuming_remote else chunk_remote
                del_err, remaining, del_detail = _delete_remote_files(config, transport, delete_targets)
                if del_err is not None:
                    return _abort("chunk_delete_failed", del_err, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="delete_failed", rows=row_count, error=del_detail, remaining_remote_files=remaining, api_calls=api_calls, api_raw_rows=api_raw_rows)
                consecutive_failures = 0
                verified_shas[chunk.chunk_id] = str(sidecar["sha256"]).lower()
                result.completed_chunks.append(chunk.chunk_id)
                if resuming_remote:
                    _log_event(audit_path, "chunk_resume_recovered", config.dataset, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="resume_recovered", rows=row_count, api_calls=api_calls, api_raw_rows=api_raw_rows, cleaned_remote_files=delete_targets)
                else:
                    _log_event(audit_path, "chunk_complete", config.dataset, c_start, c_t0, chunk_id=chunk.chunk_id, attempt=attempt, status="ok", rows=row_count, api_calls=api_calls, api_raw_rows=api_raw_rows)
                break
        completed_normally = True
        return result
    finally:
        _finalize()


def load_window_manifest(manifest_path: Path, *, work_dir: Path | None = None, audit_log: Path | None = None) -> WindowConfig:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved_work = (work_dir or (Path(doc["work_dir"]) if doc.get("work_dir") else None)) if isinstance(doc, dict) else None
    if not isinstance(doc, dict) or resolved_work is None:
        raise ValueError("Window manifest must be a JSON object with work_dir")
    chunks_list = []
    for item in doc.get("chunks") or ():
        if item.get("allow_empty"):
            raise ValueError("allow_empty is not permitted")
        chunks_list.append(ChunkSpec(chunk_id=str(item["chunk_id"]), config=dict(item["config"]), expected_columns=tuple(item.get("expected_columns") or ())))
    return WindowConfig(
        dataset=str(doc["dataset"]), task_prefix=str(doc["task_prefix"]), remote_extractor=str(doc["remote_extractor"]), work_dir=resolved_work, chunks=tuple(chunks_list),
        rolling_notebook=doc.get("rolling_notebook"), protected_remote_names=frozenset(doc.get("protected_remote_names") or ()), unexpected_prefixes=tuple(doc.get("unexpected_prefixes") or ()),
        expected_columns=tuple(doc.get("expected_columns") or ()), max_remote_files=int(doc.get("max_remote_files", DEFAULT_MAX_REMOTE_FILES)),
        max_consecutive_failures=int(doc.get("max_consecutive_failures", DEFAULT_MAX_CONSECUTIVE_FAILURES)), audit_log_path=audit_log or (Path(doc["audit_log_path"]) if doc.get("audit_log_path") else None),
    )


def main(argv: Sequence[str] | None = None, *, transport: RemoteTransport | None = None, egress_check: EgressCheckFn | None = None) -> int:
    parser = argparse.ArgumentParser(description="JoinQuant Research single-kernel windowed batch orchestrator.")
    rw = parser.add_subparsers(dest="command", required=True).add_parser("run-window", help="Run a single-kernel windowed extraction batch.")
    for flag, kw in (("--manifest", {"type": Path, "required": True}), ("--work-dir", {"type": Path}), ("--audit-log", {"type": Path}), ("--runner-script", {"type": Path}), ("--session", {}), ("--cdp-port", {}), ("--clash-controller-url", {}), ("--clash-secret", {}), ("--check-clash-direct", {"action": "store_true"}), ("--dry-run", {"action": "store_true"})):
        rw.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    try:
        cfg = load_window_manifest(args.manifest, work_dir=args.work_dir, audit_log=args.audit_log)
    except (OSError, UnicodeDecodeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "error": f"invalid_manifest:{exc}"}, ensure_ascii=False))
        return 2
    res = run_window(cfg, transport or SubprocessJqTransport(args.runner_script, session=args.session, cdp_port=args.cdp_port), dry_run=args.dry_run, egress_check=egress_check or (make_clash_direct_egress_check(args.clash_controller_url, secret=args.clash_secret) if args.check_clash_direct else None))
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
