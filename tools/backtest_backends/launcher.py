"""Parent-child job/ protocol, whitelisted env, process-group timeout, and run-key reuse."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import hashlib, json, os, stat, subprocess
from pathlib import Path
from typing import Any

from tools.backtest_backends.env import lease_env
from tools.backtest_backends.registry import (
    BacktestBackendAdapter, BacktestBackendError, InProcessBackendAdapter, SubprocessBackendAdapter,
    compute_runner_source_sha256, get_backend,
)
from utils.contracts.execution_record import (
    RECORD_METADATA_FILENAME, TABLE_SCHEMAS, BackendId, ExecutionRecordError, ExecutionRecordMetadata, validate_execution_record,
)
from utils.file_lock import subprocess_lease_kwargs
from utils.local_outputs import json_compatible, reserve_output_directory
from utils.process_control import SAFE_HOST_ENV_KEYS, kill_process_group
from utils.protected_paths import (
    assert_lstat_id, cleanup_owned_tree_at, cleanup_owned_tree_path, ensure_dir_identity_path,
    open_anchored_dir, pin_directory_path, read_file_at, read_regular_file_path,
    supports_anchored_dir_fd, verify_owned_tree_at, verify_owned_tree_path, write_bytes_anchored,
)

EXIT_SUCCESS, EXIT_CONFIG_ERROR, EXIT_RUNTIME_ERROR = 0, 2, 3
JOB_DIRNAME, RUN_SPEC_FILENAME = "job", "run_spec.json"
RECORD_DIRNAME, RUN_META_FILENAME = "execution_record", "run_meta.json"
_OWNED_RECORD_FILENAMES: frozenset[str] = frozenset({RECORD_METADATA_FILENAME, *(f"{name}.parquet" for name in TABLE_SCHEMAS)})
_OWNED_META_KEYS: frozenset[str] = frozenset({"backend_id", "run_key", "record_dir", "calendar_id", "periods_per_year"})
_SUBPROCESS_ENV_ALLOWLIST: frozenset[str] = SAFE_HOST_ENV_KEYS - frozenset({"VIRTUAL_ENV", "CONDA_PREFIX"})


class FailureReason(str, Enum):
    BACKEND_ENV_MISSING = "backend_env_missing"
    BACKEND_ENV_MISMATCH = "backend_env_mismatch"
    BACKEND_TIMEOUT = "backend_timeout"
    BACKEND_FAILED = "backend_failed"
    RECORD_REJECTED = "record_rejected"


@dataclass(frozen=True)
class LaunchResult:
    ok: bool
    backend_id: BackendId
    exit_code: int
    run_key: str | None = None
    reused: bool = False
    record_dir: Path | None = None
    metadata: ExecutionRecordMetadata | None = None
    failure_reason: FailureReason | None = None
    repair_command: str | None = None
    error: str | None = None
    stdout: str = ""
    stderr: str = ""


def _sha256_canonical_json(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_run_key(
    *, bundle_hash: str, snapshot_manifest_sha256: str, run_spec: Mapping[str, Any],
    lockfile_sha256: str, runner_source_sha256: str,
) -> str:
    """Compute deterministic sha256 run key over all inputs, lockfile, and runner source."""
    return _sha256_canonical_json({
        "bundle_hash": bundle_hash, "snapshot_manifest_sha256": snapshot_manifest_sha256,
        "run_spec_sha256": _sha256_canonical_json(run_spec),
        "lockfile_sha256": lockfile_sha256, "runner_source_sha256": runner_source_sha256,
    })


def compute_adapter_run_key(
    adapter: Any,
    *,
    bundle_hash: str,
    snapshot_manifest_sha256: str,
    run_spec: Mapping[str, Any],
    lockfile_sha256: str,
) -> str:
    """Single source of truth for cache-dir and ``run_key`` hashing across all backends."""
    return compute_run_key(
        bundle_hash=bundle_hash,
        snapshot_manifest_sha256=snapshot_manifest_sha256,
        run_spec=run_spec,
        lockfile_sha256=lockfile_sha256,
        runner_source_sha256=compute_runner_source_sha256(adapter),
    )


def build_subprocess_env(env_dir: Path, *, host_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build strict allowlisted subprocess environment (no DB paths, bindings, or credentials)."""
    source = os.environ if host_env is None else host_env
    env = {k: v for k, v in source.items() if k in _SUBPROCESS_ENV_ALLOWLIST}
    env["VIRTUAL_ENV"], env["PYTHONNOUSERSITE"] = str(env_dir), "1"
    return env


def _validate_record_binding(
    record_dir: Path, exec_dir: Path, *, backend_id: BackendId, bundle_hash: str, snapshot_manifest_sha256: str,
    backend_config_sha256: str,
    strategy_source_sha256: str | None = None, strategy_params_sha256: str | None = None,
) -> ExecutionRecordMetadata:
    if record_dir.is_symlink() or not record_dir.is_dir() or not record_dir.resolve().is_relative_to(exec_dir):
        raise ExecutionRecordError(f"record_dir: missing, symlink, or escapes execution dir ({record_dir})")
    meta = validate_execution_record(record_dir)
    for field, actual, expected in (
        ("backend_id", meta.backend_id, backend_id),
        ("bundle_hash", meta.bundle_hash, bundle_hash),
        ("snapshot_manifest_sha256", meta.snapshot_manifest_sha256, snapshot_manifest_sha256),
        ("backend_config_sha256", meta.backend_config_sha256, backend_config_sha256),
        ("strategy_source_sha256", meta.strategy_source_sha256, strategy_source_sha256),
        ("strategy_params_sha256", meta.strategy_params_sha256, strategy_params_sha256),
    ):
        if actual != expected:
            raise ExecutionRecordError(f"{field}: mismatch (expected {expected!r}, got {actual!r})")
    return meta


def _try_reuse(
    exec_dir: Path, *, backend_id: BackendId, run_key: str, bundle_hash: str, snapshot_manifest_sha256: str,
    backend_config_sha256: str,
    strategy_source_sha256: str | None = None, strategy_params_sha256: str | None = None,
) -> tuple[Path, ExecutionRecordMetadata] | None:
    meta_path, record_dir = exec_dir / RUN_META_FILENAME, exec_dir / RECORD_DIRNAME
    if meta_path.is_symlink() or record_dir.is_symlink() or not meta_path.is_file() or not record_dir.is_dir():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("run_key") != run_key or meta.get("backend_id") != backend_id.value:
            return None
        return record_dir, _validate_record_binding(
            record_dir, exec_dir, backend_id=backend_id, bundle_hash=bundle_hash,
            snapshot_manifest_sha256=snapshot_manifest_sha256,
            backend_config_sha256=backend_config_sha256,
            strategy_source_sha256=strategy_source_sha256, strategy_params_sha256=strategy_params_sha256,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ExecutionRecordError):
        return None


def _validate_run_meta_bytes(raw: bytes) -> None:
    meta = json.loads(raw.decode("utf-8"))
    if (
        not isinstance(meta, dict) or not set(meta).issubset(_OWNED_META_KEYS)
        or not isinstance(meta.get("backend_id"), str) or not isinstance(meta.get("run_key"), str)
        or not meta["run_key"].strip() or meta.get("record_dir") != RECORD_DIRNAME
    ):
        raise ValueError(f"{RUN_META_FILENAME} does not match launcher cache contract")
    BackendId(meta["backend_id"])


def _cleanup_cached_artifacts(exec_dir: Path, *, protected: Sequence[Path]) -> tuple[int, int]:
    """Verify full cache ownership before removing any cached artifact (``dir_fd`` on POSIX, identity-checked fallback otherwise)."""
    try:
        if not supports_anchored_dir_fd():
            exec_res, exec_id = ensure_dir_identity_path(exec_dir, protected=protected, label="execution_dir", create=False)
            meta_path, rec_path, meta_id = exec_res / RUN_META_FILENAME, exec_res / RECORD_DIRNAME, None
            with pin_directory_path(exec_res, exec_id, label="execution_dir") as (_, verify_exec):
                try: meta_id = assert_lstat_id(meta_path, is_dir=False, label=RUN_META_FILENAME)
                except FileNotFoundError: pass
                if meta_id is not None:
                    _validate_run_meta_bytes(read_regular_file_path(meta_path, protected=protected, label=RUN_META_FILENAME))
                try: rec_id: tuple[int, int] | None = assert_lstat_id(rec_path, is_dir=True, label=RECORD_DIRNAME)
                except FileNotFoundError: rec_id = None
                if rec_id is not None:
                    verify_owned_tree_path(rec_path, allowed_relpaths=_OWNED_RECORD_FILENAMES, protected=protected, label="record_dir", expected_id=rec_id, expected_parent_id=exec_id)
                    cleanup_owned_tree_path(rec_path, allowed_relpaths=_OWNED_RECORD_FILENAMES, protected=protected, label="record_dir", expected_id=rec_id, expected_parent_id=exec_id)
                if meta_id is not None:
                    verify_exec()
                    assert_lstat_id(meta_path, meta_id, is_dir=False, label=RUN_META_FILENAME)
                    os.unlink(meta_path)
            return exec_id
        with open_anchored_dir(exec_dir, protected=protected, label="execution_dir", create=False) as (exec_fd, _, exec_id):
            meta_id = None
            try:
                mst = os.stat(RUN_META_FILENAME, dir_fd=exec_fd, follow_symlinks=False)
                meta_id = (mst.st_dev, mst.st_ino)
            except FileNotFoundError:
                pass
            if meta_id is not None:
                _validate_run_meta_bytes(read_file_at(exec_fd, RUN_META_FILENAME, protected=protected, label=RUN_META_FILENAME))
            rec_fd, rec_id = None, None
            try:
                try:
                    rec_fd = os.open(RECORD_DIRNAME, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=exec_fd)
                except FileNotFoundError:
                    rec_fd = None
                if rec_fd is not None:
                    rst = os.fstat(rec_fd)
                    rec_id = (rst.st_dev, rst.st_ino)
                    verify_owned_tree_at(exec_fd, RECORD_DIRNAME, allowed_relpaths=_OWNED_RECORD_FILENAMES, protected=protected, label="record_dir", child_fd=rec_fd, expected_id=rec_id)
                    cleanup_owned_tree_at(exec_fd, RECORD_DIRNAME, allowed_relpaths=_OWNED_RECORD_FILENAMES, protected=protected, label="record_dir", child_fd=rec_fd, expected_id=rec_id)
            finally:
                if rec_fd is not None:
                    os.close(rec_fd)
            if meta_id is not None:
                est = os.stat(RUN_META_FILENAME, dir_fd=exec_fd, follow_symlinks=False)
                if not stat.S_ISREG(est.st_mode) or (est.st_dev, est.st_ino) != meta_id:
                    raise ValueError(f"{RUN_META_FILENAME} drifted before unlink")
                os.unlink(RUN_META_FILENAME, dir_fd=exec_fd)
            return exec_id
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        raise ExecutionRecordError(f"Refusing unsafe cache cleanup under {exec_dir}: {exc}") from exc


def launch_backend(
    backend: BackendId | str | BacktestBackendAdapter,
    *, execution_dir: str | Path, bundle_hash: str, snapshot_manifest_sha256: str,
    run_spec: Mapping[str, Any], inputs: Mapping[str, Any] | None = None,
    timeout_sec: float = 600.0, env_root: str | Path | None = None, task_root: str | Path | None = None,
    protected: Sequence[Path] = (),
) -> LaunchResult:
    """Validate isolated env, reuse cached record if key matches, else run child in job/ protocol."""
    adapter = get_backend(backend) if isinstance(backend, (BackendId, str)) else backend
    if not getattr(adapter, "implemented", True):
        get_backend(adapter.backend_id, registry={adapter.backend_id: adapter})
    if isinstance(adapter, InProcessBackendAdapter) or getattr(adapter, "in_process", False):
        raise BacktestBackendError(
            f"Backtest backend {adapter.backend_id.value!r} is in-process and cannot be launched as a subprocess"
        )

    with lease_env(adapter, env_root=env_root, task_root=task_root) as (env_check, lease_fd):
        if env_check.status != "ok":
            return LaunchResult(False, adapter.backend_id, EXIT_CONFIG_ERROR,
                                failure_reason=FailureReason(env_check.status),
                                repair_command=env_check.repair_command, error=env_check.detail)
        config_sha = _sha256_canonical_json(run_spec)
        run_key = compute_adapter_run_key(
            adapter,
            bundle_hash=bundle_hash, snapshot_manifest_sha256=snapshot_manifest_sha256,
            run_spec=run_spec, lockfile_sha256=env_check.lockfile_sha256,
        )
        raw_exec = Path(execution_dir)
        if raw_exec.is_symlink():
            raise ExecutionRecordError(f"Refusing to use symlinked execution dir: {raw_exec}")
        exec_dir = raw_exec.resolve()
        with reserve_output_directory(exec_dir, overwrite=True):
            record_dir, job_dir, meta_path = exec_dir / RECORD_DIRNAME, exec_dir / JOB_DIRNAME, exec_dir / RUN_META_FILENAME
            if record_dir.is_symlink() or job_dir.is_symlink() or meta_path.is_symlink():
                raise ExecutionRecordError(f"Refusing to touch symlinked execution path under {exec_dir}")
            exp_src_sha = run_spec.get("strategy_source_sha256") if isinstance(run_spec.get("strategy_source_sha256"), str) else None
            exp_params_sha = run_spec.get("strategy_params_sha256") if isinstance(run_spec.get("strategy_params_sha256"), str) else None
            if (reused := _try_reuse(exec_dir, backend_id=adapter.backend_id, run_key=run_key,
                                     bundle_hash=bundle_hash, snapshot_manifest_sha256=snapshot_manifest_sha256,
                                     backend_config_sha256=config_sha,
                                     strategy_source_sha256=exp_src_sha, strategy_params_sha256=exp_params_sha)) is not None:
                return LaunchResult(True, adapter.backend_id, EXIT_SUCCESS, run_key, True, reused[0], reused[1])

            exec_id = _cleanup_cached_artifacts(exec_dir, protected=protected)
            try:
                if supports_anchored_dir_fd():
                    with open_anchored_dir(
                        job_dir, protected=protected, label=JOB_DIRNAME,
                        must_be_under=exec_dir, expected_under_id=exec_id, create=True,
                    ) as (_, _, job_id):
                        pass
                else:
                    _, job_id = ensure_dir_identity_path(
                        job_dir, protected=protected, label=JOB_DIRNAME,
                        must_be_under=exec_dir, expected_under_id=exec_id, create=True,
                    )
            except ValueError as exc:
                raise ExecutionRecordError(f"Unsafe {JOB_DIRNAME} directory under {exec_dir}: {exc}") from exc
            job_payload = {
                "backend_id": adapter.backend_id.value, "run_key": run_key, "bundle_hash": bundle_hash,
                "snapshot_manifest_sha256": snapshot_manifest_sha256, "output_record_dir": str(record_dir),
                "run_spec": dict(run_spec),
            }
            encoded_spec = (json.dumps(json_compatible(job_payload), ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")
            write_bytes_anchored(
                job_dir / RUN_SPEC_FILENAME, encoded_spec, protected=protected,
                label=RUN_SPEC_FILENAME, must_be_under=job_dir, expected_under_id=job_id,
            )
            prepare_inputs = dict(inputs or {})
            caller_prot = tuple(Path(p) for p in (prepare_inputs.get("protected_paths") or ()))
            merged_prot = tuple(dict.fromkeys((*(Path(p) for p in protected), *caller_prot)))
            if merged_prot:
                prepare_inputs["protected_paths"] = merged_prot
            prepare_inputs["expected_job_dir_id"] = job_id
            if not isinstance(adapter, SubprocessBackendAdapter):
                raise BacktestBackendError(
                    f"Backtest backend {adapter.backend_id.value!r} does not implement SubprocessBackendAdapter"
                )
            adapter.prepare_job(job_dir, job_payload, prepare_inputs)
            try:
                if supports_anchored_dir_fd():
                    with open_anchored_dir(
                        job_dir, protected=protected, label=JOB_DIRNAME,
                        must_be_under=exec_dir, expected_under_id=exec_id, create=False,
                    ) as (job_fd, _, post_job_id):
                        if post_job_id != job_id:
                            raise ValueError("job directory identity drifted during prepare_job")
                        read_file_at(job_fd, RUN_SPEC_FILENAME, protected=protected, label=RUN_SPEC_FILENAME)
                else:
                    job_res, post_job_id = ensure_dir_identity_path(
                        job_dir, protected=protected, label=JOB_DIRNAME,
                        must_be_under=exec_dir, expected_under_id=exec_id, create=False,
                    )
                    if post_job_id != job_id:
                        raise ValueError("job directory identity drifted during prepare_job")
                    with pin_directory_path(job_res, job_id, label=JOB_DIRNAME) as (_, verify_job):
                        read_regular_file_path(job_res / RUN_SPEC_FILENAME, protected=protected, label=RUN_SPEC_FILENAME)
                        verify_job()
            except (OSError, ValueError) as exc:
                raise ExecutionRecordError(f"Unsafe {RUN_SPEC_FILENAME} after prepare_job under {exec_dir}: {exc}") from exc

            lease_kwargs = subprocess_lease_kwargs((lease_fd,)) if lease_fd is not None else {}
            try:
                proc = subprocess.Popen(
                    list(adapter.build_command(env_check.env_dir, job_dir)), cwd=str(exec_dir),
                    env=build_subprocess_env(env_check.env_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, start_new_session=True, **lease_kwargs,
                )
            except OSError as exc:
                return LaunchResult(False, adapter.backend_id, EXIT_CONFIG_ERROR, run_key,
                                    failure_reason=FailureReason.BACKEND_FAILED, error=f"failed to start subprocess: {exc}")
            try:
                stdout, stderr = proc.communicate(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                kill_process_group(proc.pid)
                try:
                    stdout, stderr = proc.communicate(timeout=5.0)
                except subprocess.TimeoutExpired:
                    stdout, stderr = "", ""
                return LaunchResult(False, adapter.backend_id, EXIT_RUNTIME_ERROR, run_key,
                                    failure_reason=FailureReason.BACKEND_TIMEOUT,
                                    error=f"backend subprocess timed out after {timeout_sec}s", stdout=stdout or "", stderr=stderr or "")
            if proc.returncode != EXIT_SUCCESS:
                code = EXIT_CONFIG_ERROR if proc.returncode == EXIT_CONFIG_ERROR else EXIT_RUNTIME_ERROR
                return LaunchResult(False, adapter.backend_id, code, run_key, failure_reason=FailureReason.BACKEND_FAILED,
                                    error=f"backend subprocess exited with code {proc.returncode}", stdout=stdout or "", stderr=stderr or "")
            try:
                validated = _validate_record_binding(record_dir, exec_dir, backend_id=adapter.backend_id,
                                                     bundle_hash=bundle_hash, snapshot_manifest_sha256=snapshot_manifest_sha256,
                                                     backend_config_sha256=config_sha,
                                                     strategy_source_sha256=exp_src_sha, strategy_params_sha256=exp_params_sha)
            except ExecutionRecordError as exc:
                return LaunchResult(False, adapter.backend_id, EXIT_RUNTIME_ERROR, run_key,
                                    failure_reason=FailureReason.RECORD_REJECTED, error=str(exc), stdout=stdout or "", stderr=stderr or "")
            meta_payload: dict[str, Any] = {
                "backend_id": adapter.backend_id.value,
                "run_key": run_key,
                "record_dir": RECORD_DIRNAME,
            }
            if validated.calendar_id is not None:
                meta_payload["calendar_id"] = validated.calendar_id
            if validated.periods_per_year is not None:
                meta_payload["periods_per_year"] = validated.periods_per_year
            encoded_meta = (json.dumps(json_compatible(meta_payload), ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")
            write_bytes_anchored(
                meta_path, encoded_meta, protected=protected, label=RUN_META_FILENAME,
                must_be_under=exec_dir, expected_under_id=exec_id,
            )
            return LaunchResult(True, adapter.backend_id, EXIT_SUCCESS, run_key, False, record_dir, validated,
                                stdout=stdout or "", stderr=stderr or "")
