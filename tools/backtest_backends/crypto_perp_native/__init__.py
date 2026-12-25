"""In-process deterministic USDT-margined linear perpetual backtest backend."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from tools.backtest_backends.registry import compute_runner_source_sha256
from tools.backtest_backends.strategy_loader import ResolvedStrategy, resolve_strategy
from utils.contracts.execution_record import BackendId

_CRYPTO_PERP_DIR = Path(__file__).resolve().parent
_BACKENDS_DIR = _CRYPTO_PERP_DIR.parent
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
    def runner_source_path(self) -> Path: return _CRYPTO_PERP_DIR / "engine.py"
    def runner_source_paths(self) -> tuple[Path, ...]:
        return (
            _CRYPTO_PERP_DIR / "engine.py",
            _CRYPTO_PERP_DIR / "strategy.py",
            _BACKENDS_DIR / "_l2_stream.py",
            _BACKENDS_DIR / "_slippage.py",
        )
    def runner_source_sha256(self) -> str: return compute_runner_source_sha256(self)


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
