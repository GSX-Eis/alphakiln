"""Static registry and minimal adapter protocol for external backtest backends."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from utils.contracts.execution_record import BackendId


class BacktestBackendError(RuntimeError):
    """Base domain error for external backtest backend operations."""

class BackendNotRegisteredError(BacktestBackendError):
    """Raised when a requested backend identifier is unknown or unregistered."""

class BackendNotImplementedError(BacktestBackendError):
    """Raised fail-closed when a reserved backend placeholder is invoked."""

class BackendEnvironmentError(BacktestBackendError):
    """Raised when an isolated backend environment cannot be checked or synced."""


@runtime_checkable
class BacktestBackendAdapter(Protocol):
    """Base protocol shared by all registered backtest backend adapters."""
    backend_id: BackendId
    implemented: bool
    def runner_source_path(self) -> Path: ...


@runtime_checkable
class SubprocessBackendAdapter(BacktestBackendAdapter, Protocol):
    """Protocol for isolated-subprocess backends launched via ``launcher.py``."""
    def lockfile_path(self) -> Path: ...
    def prepare_job(self, job_dir: Path, run_spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> None: ...
    def build_command(self, env_dir: Path, job_dir: Path) -> Sequence[str]: ...


@runtime_checkable
class InProcessBackendAdapter(BacktestBackendAdapter, Protocol):
    """Protocol for deterministic in-process backtest backends."""
    in_process: bool
    def runner_source_paths(self) -> Sequence[Path]: ...


def compute_runner_source_sha256(adapter: Any) -> str:
    """Compute deterministic sha256 over all runner source paths declared by ``adapter``."""
    raw_paths = (
        tuple(Path(p) for p in adapter.runner_source_paths())
        if hasattr(adapter, "runner_source_paths")
        else (Path(adapter.runner_source_path()),)
    )
    if len(raw_paths) == 1:
        return hashlib.sha256(raw_paths[0].read_bytes()).hexdigest()
    h = hashlib.sha256()
    for p in raw_paths:
        h.update(f"{p.name}\0".encode("utf-8"))
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


from tools.backtest_backends.crypto_perp_native import CryptoPerpNativeBackendAdapter  # noqa: E402
from tools.backtest_backends.nautilus.adapter import NautilusBackendAdapter  # noqa: E402
from tools.backtest_backends.vnpy import VnpyBackendStub  # noqa: E402

BACKEND_REGISTRY: dict[BackendId, BacktestBackendAdapter] = {
    BackendId.NAUTILUS: NautilusBackendAdapter(),
    BackendId.VNPY: VnpyBackendStub(),
    BackendId.CRYPTO_PERP_NATIVE: CryptoPerpNativeBackendAdapter(),
}


def get_backend(
    backend: BackendId | str, *, registry: Mapping[BackendId, BacktestBackendAdapter] | None = None,
) -> BacktestBackendAdapter:
    """Resolve ``backend`` fail-closed without ever falling back to another backend."""
    try:
        backend_id = backend if isinstance(backend, BackendId) else BackendId(backend)
    except ValueError as exc:
        raise BackendNotRegisteredError(f"Unknown backtest backend: {backend!r}") from exc
    adapter = (BACKEND_REGISTRY if registry is None else registry).get(backend_id)
    if adapter is None:
        raise BackendNotRegisteredError(f"Backtest backend is not registered: {backend_id.value!r}")
    if not getattr(adapter, "implemented", True):
        raise BackendNotImplementedError(f"Backtest backend {backend_id.value!r} is not implemented; refusing fallback")
    return adapter
