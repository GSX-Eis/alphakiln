"""Supplementary evaluation gates for AlphaKiln."""

from __future__ import annotations

from .magnitude import CHECK_REGISTRY, CheckFn, evaluate_gate
from .schema import (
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

__all__ = [
    "CHECK_REGISTRY", "CheckFn", "DailyICEvidence", "DailyICRef",
    "GATE_REQUEST_SCHEMA_VERSION", "GATE_VERDICT_SCHEMA_VERSION",
    "GateCheckResult", "GateRequest", "GateValidationError", "GateVerdict",
    "GateWindow", "KNOWN_GATE_CHECKS", "SUPPORTED_INPUT_KINDS", "SUPPORTED_PROTOCOLS",
    "evaluate_gate", "load_daily_ic_evidence", "validate_gate_request",
]
