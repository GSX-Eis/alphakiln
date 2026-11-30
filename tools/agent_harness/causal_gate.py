"""Compatibility re-exports for `backtest_and_analysis.evaluation.causal_gate`."""
from __future__ import annotations

import sys as _sys

from backtest_and_analysis.evaluation import causal_gate as _causal_gate
from backtest_and_analysis.evaluation.causal_gate import (
    CAUSAL_GATE_SCHEMA_VERSION,
    CausalFastPathGateError,
    CausalGateResult,
    causal_gate_semantic_summary,
    validate_causal_gate_evidence,
    verify_factor_causality,
)

__all__ = [
    "CAUSAL_GATE_SCHEMA_VERSION",
    "CausalFastPathGateError",
    "CausalGateResult",
    "causal_gate_semantic_summary",
    "validate_causal_gate_evidence",
    "verify_factor_causality",
]

_sys.modules[__name__] = _causal_gate
