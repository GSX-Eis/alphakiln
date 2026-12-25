"""Lockfile-hashed isolated environment check, cache lease, and explicit uv sync."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
from typing import Literal

from tools.backtest_backends.registry import (
    BacktestBackendAdapter, BackendEnvironmentError, InProcessBackendAdapter, SubprocessBackendAdapter, get_backend,
)
from utils.contracts.execution_record import BackendId
from utils.file_lock import subprocess_lease_kwargs
from utils.local_outputs import managed_output, output_directory, output_root, write_json

ENV_ROOT_ENV_VAR, ENV_META_FILENAME = "QUANT_BACKEND_ENV_ROOT", "env_meta.json"
EnvStatus = Literal["ok", "backend_env_missing", "backend_env_mismatch"]


@dataclass(frozen=True)
class EnvCheckResult:
    status: EnvStatus
    backend_id: BackendId
    env_dir: Path
    lockfile_sha256: str
    recorded_sha256: str | None = None
    repair_command: str | None = None
    detail: str | None = None


def sha256_file(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def repair_command_for(backend_id: BackendId | str) -> str:
    return f"python -m tools.agent_harness.cli backend-env sync {backend_id.value if isinstance(backend_id, BackendId) else backend_id}"
def _env_identity(backend_id: BackendId, lockfile_sha256: str) -> str:
    return f"backtest-env-{backend_id.value}-{lockfile_sha256[:16]}"
def _env_python_path(env_dir: Path) -> Path:
    p = env_dir / "bin" / "python"
    return p if (p.exists() or os.name != "nt") else (env_dir / "Scripts" / "python.exe")


def _resolve_env_base(*, env_root: str | Path | None = None, task_root: str | Path | None = None) -> tuple[Path, bool]:
    explicit = env_root if env_root is not None else os.environ.get(ENV_ROOT_ENV_VAR)
    if explicit and str(explicit).strip():
        raw = Path(explicit).expanduser()
        if raw.is_symlink() or (raw.exists() and not raw.is_dir()):
            raise BackendEnvironmentError(f"Environment root must be a real directory: {raw}")
        return raw.resolve(), False
    return output_directory(output_root(task_root), "cache", create=False), True


def _check_env_target_path(target: Path) -> None:
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise BackendEnvironmentError(f"Environment directory cannot be a symlink or non-directory: {target}")

def _lock_info(
    backend: BackendId | str | BacktestBackendAdapter,
    *, env_root: str | Path | None = None, task_root: str | Path | None = None,
) -> tuple[SubprocessBackendAdapter, Path, str, str, Path, bool]:
    adapter = get_backend(backend) if isinstance(backend, (BackendId, str)) else backend
    if not getattr(adapter, "implemented", True):
        get_backend(adapter.backend_id, registry={adapter.backend_id: adapter})
    if (
        isinstance(adapter, InProcessBackendAdapter)
        or getattr(adapter, "in_process", False)
        or not isinstance(adapter, SubprocessBackendAdapter)
    ):
        raise BackendEnvironmentError(
            f"Backtest backend {adapter.backend_id.value!r} runs in-process and does not use an isolated subprocess environment"
        )
    lock_path = Path(adapter.lockfile_path())
    if not lock_path.is_file():
        raise BackendEnvironmentError(f"Lockfile missing for {adapter.backend_id.value}: {lock_path}")
    sha = sha256_file(lock_path)
    identity = _env_identity(adapter.backend_id, sha)
    base, use_managed = _resolve_env_base(env_root=env_root, task_root=task_root)
    return adapter, lock_path, sha, identity, base / identity, use_managed

def env_dir_for(backend_id: BackendId, lockfile_sha256: str, *, env_root: str | Path | None = None, task_root: str | Path | None = None) -> Path:
    return _resolve_env_base(env_root=env_root, task_root=task_root)[0] / _env_identity(backend_id, lockfile_sha256)


def _read_recorded_sha(env_dir: Path) -> str | None:
    meta_path = env_dir / ENV_META_FILENAME
    if not meta_path.is_file() or meta_path.is_symlink():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    sha = payload.get("lockfile_sha256") if isinstance(payload, dict) else None
    return sha if isinstance(sha, str) and sha.strip() else None


def _check_target(adapter: BacktestBackendAdapter, expected_sha: str, target: Path) -> EnvCheckResult:
    repair = repair_command_for(adapter.backend_id)
    _check_env_target_path(target)
    if target.is_dir():
        recorded = _read_recorded_sha(target)
        if recorded is None or recorded != expected_sha:
            return EnvCheckResult("backend_env_mismatch", adapter.backend_id, target, expected_sha, recorded, repair,
                                  f"lockfile sha256 mismatch (recorded={recorded!r}, expected={expected_sha!r})")
        py_path = _env_python_path(target)
        if not py_path.is_file() or not os.access(py_path, os.X_OK):
            return EnvCheckResult("backend_env_missing", adapter.backend_id, target, expected_sha, recorded, repair,
                                  f"python executable missing or not executable in {target}")
        return EnvCheckResult("ok", adapter.backend_id, target, expected_sha, recorded)
    prefix = f"backtest-env-{adapter.backend_id.value}-"
    if target.parent.is_dir():
        existing = sorted(p for p in target.parent.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith(prefix))
        if existing:
            return EnvCheckResult("backend_env_mismatch", adapter.backend_id, target, expected_sha,
                                  _read_recorded_sha(existing[-1]), repair,
                                  f"existing env for {adapter.backend_id.value} has different lockfile hash")
    return EnvCheckResult("backend_env_missing", adapter.backend_id, target, expected_sha, None, repair,
                          f"environment directory not found: {target}")


def check_env(
    backend: BackendId | str | BacktestBackendAdapter,
    *, env_root: str | Path | None = None, task_root: str | Path | None = None,
) -> EnvCheckResult:
    """Verify isolated backend env exists, is executable, and matches lockfile sha256; never installs."""
    adapter, _, expected_sha, _, target, _ = _lock_info(backend, env_root=env_root, task_root=task_root)
    return _check_target(adapter, expected_sha, target)


@contextmanager
def lease_env(
    backend: BackendId | str | BacktestBackendAdapter,
    *, env_root: str | Path | None = None, task_root: str | Path | None = None,
) -> Iterator[tuple[EnvCheckResult, int | None]]:
    """Hold a managed cache lease bound to a single lockfile parse while checking/running an env."""
    adapter, _, expected_sha, identity, target, use_managed = _lock_info(
        backend, env_root=env_root, task_root=task_root
    )
    _check_env_target_path(target)
    if use_managed and target.is_dir():
        cm = managed_output(task_root, identity, kind="cache")
        try:
            managed_dir, lease_fd = cm.__enter__()
        except ValueError as exc:
            yield EnvCheckResult("backend_env_missing", adapter.backend_id, target, expected_sha, None,
                                 repair_command_for(adapter.backend_id), str(exc)), None
            return
        try:
            yield _check_target(adapter, expected_sha, managed_dir), lease_fd
        finally:
            cm.__exit__(*sys.exc_info())
        return
    result = _check_target(adapter, expected_sha, target)
    if use_managed and result.status == "ok":
        result = EnvCheckResult("backend_env_missing", adapter.backend_id, target, expected_sha,
                                result.recorded_sha256, repair_command_for(adapter.backend_id),
                                "environment appeared without a cache lease; retry")
    yield result, None


def sync_env(
    backend: BackendId | str | BacktestBackendAdapter,
    *, env_root: str | Path | None = None, task_root: str | Path | None = None,
) -> EnvCheckResult:
    """Explicitly sync an isolated backend env via ``uv sync --frozen`` (sole install path)."""
    adapter, lock_path, expected_sha, identity, target, use_managed = _lock_info(
        backend, env_root=env_root, task_root=task_root
    )
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise BackendEnvironmentError("uv executable not found on PATH; install uv manually (auto-install forbidden)")
    _check_env_target_path(target)

    def _run_sync(target_dir: Path, lease_fd: int | None) -> None:
        _check_env_target_path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        lease_kwargs = subprocess_lease_kwargs((lease_fd,)) if lease_fd is not None else {}
        run_kw = {"cwd": str(lock_path.parent), "env": {**os.environ, "UV_PROJECT_ENVIRONMENT": str(target_dir)},
                  "capture_output": True, "text": True, "check": False, **lease_kwargs}
        sync_cmd = [uv_bin, "sync", "--frozen", "--no-dev"]
        proc = subprocess.run(sync_cmd, **run_kw)
        if proc.returncode != 0 and "not a valid Python environment" in (proc.stderr or ""):
            if subprocess.run([uv_bin, "venv", "--allow-existing", str(target_dir)], **run_kw).returncode == 0:
                proc = subprocess.run(sync_cmd, **run_kw)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip()[-1000:]
            raise BackendEnvironmentError(f"uv sync --frozen failed for {adapter.backend_id.value} (rc={proc.returncode}): {tail}")
        write_json(target_dir / ENV_META_FILENAME, {
            "backend_id": adapter.backend_id.value, "lockfile_sha256": expected_sha, "lockfile_path": str(lock_path),
        })

    if use_managed:
        with managed_output(task_root, identity, kind="cache") as (managed_dir, lease_fd):
            _run_sync(managed_dir, lease_fd)
            return _check_target(adapter, expected_sha, managed_dir)
    _run_sync(target, None)
    return _check_target(adapter, expected_sha, target)
