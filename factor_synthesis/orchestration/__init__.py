"""Orchestration subpackage extracted from ``run_factor_synthesis.py``."""

from .backtest_bridge import run_vectorbt_backtest
from .bundle_emitter import emit_strategy_bundle
from .rolling_runner import run_rolling_window_synthesis
from .synthesizer import FactorSynthesizer

__all__ = [
    "FactorSynthesizer",
    "emit_strategy_bundle",
    "run_rolling_window_synthesis",
    "run_vectorbt_backtest",
]
