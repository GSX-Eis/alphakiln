"""Supplementary evaluation gates for AlphaKiln."""

from __future__ import annotations

from .magnitude import CHECK_REGISTRY, CheckFn, evaluate_gate, evaluate_is_mean_ic, evaluate_window_mean_ic
from .schema import (
    AUTO_DIRECTION,
    GATE_REQUEST_SCHEMA_VERSION,
    GATE_VERDICT_SCHEMA_VERSION,
    KNOWN_GATE_CHECKS,
    SUPPORTED_INPUT_KINDS,
    SUPPORTED_PROTOCOLS,
    DailyICEvidence,
    DailyICRef,
    GateCheckResult,
    GateRequest,
    GateValidationError,
    GateVerdict,
    GateWindow,
    load_daily_ic_evidence,
    validate_gate_request,
)
from .significance import evaluate_ic_significance
from .trial_family import (
    TRIAL_FAMILY_SCHEMA_VERSION,
    TRIAL_LEDGER_ADJUSTMENT_SCHEMA_VERSION,
    TrialFamilyValidationError,
    evaluate_trial_family,
    validate_trial_family,
)

__all__ = [
    "AUTO_DIRECTION", "CHECK_REGISTRY", "CheckFn", "DailyICEvidence", "DailyICRef",
    "GATE_REQUEST_SCHEMA_VERSION", "GATE_VERDICT_SCHEMA_VERSION",
    "GateCheckResult", "GateRequest", "GateValidationError", "GateVerdict",
    "GateWindow", "KNOWN_GATE_CHECKS", "SUPPORTED_INPUT_KINDS", "SUPPORTED_PROTOCOLS",
    "TRIAL_FAMILY_SCHEMA_VERSION", "TRIAL_LEDGER_ADJUSTMENT_SCHEMA_VERSION", "TrialFamilyValidationError",
    "evaluate_gate", "evaluate_ic_significance", "evaluate_is_mean_ic", "evaluate_trial_family",
    "evaluate_window_mean_ic", "load_daily_ic_evidence", "validate_gate_request", "validate_trial_family",
]
