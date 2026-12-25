"""In-process deterministic USDT-margined linear perpetual backtest backend."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
from typing import Any
from tools.backtest_backends.strategy_loader import ResolvedStrategy, resolve_strategy
from utils.contracts.execution_record import BackendId

_CRYPTO_PERP_DIR = Path(__file__).resolve().parent
STRATEGIES_DIR = _CRYPTO_PERP_DIR / "strategies"
_STRATEGIES_PKG_PREFIX = "tools.backtest_backends.crypto_perp_native.strategies."


def resolve_crypto_perp_strategy(
    strategy_ref: Any,
    strategy_params: Any = None,
    *,
    strategies_dir: Path | None = None,
    allowed_strategy_roots: Any = None,
    allow_external: bool = True,
) -> ResolvedStrategy:
    """Resolve and hash a built-in or whitelisted external crypto_perp_native strategy."""
    return resolve_strategy(
        strategy_ref,
        strategy_params,
        builtin_dir=STRATEGIES_DIR if strategies_dir is None else strategies_dir,
        builtin_pkg_prefix=_STRATEGIES_PKG_PREFIX,
        allowed_strategy_roots=allowed_strategy_roots,
        allow_external=allow_external,
    )


class CryptoPerpNativeBackendAdapter:
    """In-process adapter registered under ``BackendId.CRYPTO_PERP_NATIVE``."""
    backend_id, implemented, in_process = BackendId.CRYPTO_PERP_NATIVE, True, True
    def lockfile_path(self) -> Path: return _CRYPTO_PERP_DIR.parents[2] / "pyproject.toml"
    def runner_source_path(self) -> Path: return _CRYPTO_PERP_DIR / "engine.py"
    def runner_source_paths(self) -> tuple[Path, ...]: return (_CRYPTO_PERP_DIR / "engine.py", _CRYPTO_PERP_DIR / "strategy.py")
    def runner_source_sha256(self) -> str:
        h = hashlib.sha256()
        for p in self.runner_source_paths():
            h.update(f"{p.name}\0".encode("utf-8"))
            h.update(p.read_bytes())
            h.update(b"\0")
        return h.hexdigest()
    def prepare_job(self, job_dir: Path, run_spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> None: del job_dir, run_spec, inputs
    def build_command(self, env_dir: Path, job_dir: Path) -> Sequence[str]:
        from tools.backtest_backends.registry import BacktestBackendError
        raise BacktestBackendError("crypto_perp_native runs in-process and does not use an isolated subprocess")


from tools.backtest_backends.crypto_perp_native.engine import (  # noqa: E402
    CryptoPerpConfig, CryptoPerpRunResult, ENGINE_VERSION, run_crypto_perp_backtest,
)
from tools.backtest_backends.crypto_perp_native.strategy import (  # noqa: E402
    CryptoPerpStrategy, InstrumentView, LiquidationEvent, OrderResult, PerpContext, PitEvent, PositionView,
)
__all__ = [
    "CryptoPerpConfig", "CryptoPerpNativeBackendAdapter", "CryptoPerpRunResult", "CryptoPerpStrategy",
    "ENGINE_VERSION", "InstrumentView", "LiquidationEvent", "OrderResult", "PerpContext", "PitEvent",
    "PositionView", "STRATEGIES_DIR", "resolve_crypto_perp_strategy", "run_crypto_perp_backtest",
]
