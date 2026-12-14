"""Supplementary evaluation gates for AlphaKiln."""

from __future__ import annotations

from .correlation import (
    CorrelationRefV2,
    PoolCorrelationResult,
    evaluate_pool_correlation,
)
from .generic import (
    GATE_REQUEST_V2_SCHEMA_VERSION,
    GATE_VERDICT_V2_SCHEMA_VERSION,
    GateCheckV2Result,
    GateInputRefV2,
    GateRequestV2,
    GateVerdictV2,
    evaluate_gate_v2,
    validate_gate_request_v2,
)
from .magnitude import CHECK_REGISTRY, CheckFn, evaluate_gate, evaluate_is_mean_ic, evaluate_window_mean_ic
from .profiles import (
    ALLOWED_V2_METRICS,
    GATE_PROFILE_SCHEMA_VERSION,
    NERE_2436_CONVENTIONS,
    PORTFOLIO_V2_METRICS,
    GateProfile,
    GateProfileCheck,
    load_gate_profile,
)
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
    "ALLOWED_V2_METRICS",
    "GATE_PROFILE_SCHEMA_VERSION",
    "GATE_REQUEST_V2_SCHEMA_VERSION",
    "GATE_VERDICT_V2_SCHEMA_VERSION",
    "GateCheckV2Result",
    "GateInputRefV2",
    "GateProfile",
    "GateProfileCheck",
    "GateRequestV2",
    "GateVerdictV2",
    "NERE_2436_CONVENTIONS",
    "PORTFOLIO_V2_METRICS",
    "evaluate_gate_v2",
    "load_gate_profile",
    "validate_gate_request_v2",
    "CorrelationRefV2",
    "PoolCorrelationResult",
    "evaluate_pool_correlation",
]
