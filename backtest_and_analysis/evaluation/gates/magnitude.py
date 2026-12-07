"""IS mean IC magnitude floor check and static gate registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
import math
from pathlib import Path
from typing import Any

import numpy as np

from backtest_and_analysis.evaluation.cross_section import _ic_summary

from .schema import (
    GATE_VERDICT_SCHEMA_VERSION,
    DailyICEvidence,
    GateCheckResult,
    GateRequest,
    GateVerdict,
    load_daily_ic_evidence,
    validate_gate_request,
)

CheckFn = Callable[[GateRequest, DailyICEvidence], GateCheckResult]


def _finite_or_none(value: float) -> float | None:
    val = float(value)
    return val if math.isfinite(val) else None


def evaluate_is_mean_ic(request: GateRequest, evidence: DailyICEvidence) -> GateCheckResult:
    """Evaluate signed IS mean IC against an explicit magnitude floor (> min_is_mean_ic)."""
    threshold = float(request.thresholds["min_is_mean_ic"])
    conventions = {
        "mean_estimator": "backtest_and_analysis.evaluation.cross_section._ic_summary",
        "missing_ic_policy": "exclude_non_finite_from_denominator",
        "direction": request.direction, "comparison": "signed_mean_ic > min_is_mean_ic",
        "window_purge": "none_applied_by_gate", "min_cross_section_filter": "upstream_evaluator",
        "is_significance_test": False, "calibration_domain_touched": False,
    }
    base_details: dict[str, Any] = {
        "n_total": evidence.n_total, "n_missing": evidence.n_missing,
        "window": {"start": request.window.start, "end": request.window.end, "period": request.window.period},
        "input_kind": request.daily_ic_ref.kind, "evidence_sha256": evidence.source_sha256,
    }
    observed = evidence.values[np.isfinite(evidence.values)]
    if observed.size == 0:
        return GateCheckResult(
            False, "evidence_blocked", None, threshold, ">", "no_valid_cross_sections",
            conventions, {"raw_mean_ic": None, "signed_mean_ic": None, "n_valid": 0, **base_details},
        )
    raw_summary, signed_summary = _ic_summary(observed), _ic_summary(float(request.direction) * observed)
    signed_mean = _finite_or_none(signed_summary.mean)
    passed = signed_mean is not None and signed_mean > threshold
    return GateCheckResult(
        passed, "passed" if passed else "rejected", signed_mean, threshold, ">",
        "is_mean_ic_passed" if passed else "is_mean_ic_below_minimum", conventions,
        {"raw_mean_ic": _finite_or_none(raw_summary.mean), "signed_mean_ic": signed_mean,
         "n_valid": int(signed_summary.n_valid), "median_ic": _finite_or_none(signed_summary.median),
         "sample_std": _finite_or_none(signed_summary.sample_std), "icir": _finite_or_none(signed_summary.icir),
         "positive_fraction": _finite_or_none(signed_summary.positive_fraction), **base_details},
    )


CHECK_REGISTRY: dict[str, CheckFn] = {"is_mean_ic": evaluate_is_mean_ic}


def evaluate_gate(
    request: GateRequest | Mapping[str, Any], *, request_sha256: str | None = None, base_dir: str | Path | None = None,
) -> GateVerdict:
    """Validate request, load read-only daily IC evidence, and run registered gate checks."""
    if isinstance(request, GateRequest):
        req = replace(request, request_sha256=request_sha256 if request_sha256 is not None else request.request_sha256)
        unknown = [name for name in req.checks if name not in CHECK_REGISTRY]
        if unknown:
            raise ValueError(f"unknown gate checks: {unknown}")
    else:
        req = validate_gate_request(request, known_checks=CHECK_REGISTRY.keys(), request_sha256=request_sha256)
    evidence = load_daily_ic_evidence(req.daily_ic_ref, req.window, base_dir=base_dir)
    if evidence.blocked_reason is not None:
        blocked_checks = {
            name: GateCheckResult(
                False, "evidence_blocked", None, float(req.thresholds["min_is_mean_ic"]), ">", evidence.blocked_reason,
                {"direction": req.direction, "is_significance_test": False},
                {"detail": evidence.blocked_detail, "evidence_sha256": evidence.source_sha256},
            )
            for name in req.checks
        }
        return GateVerdict(
            req.gate, req.protocol_version, "evidence_blocked", evidence.blocked_reason, blocked_checks,
            {"n_valid": 0, "n_total": 0, "n_missing": 0, "direction": req.direction,
             "input_kind": req.daily_ic_ref.kind, "evidence_sha256": evidence.source_sha256, "detail": evidence.blocked_detail},
            dict(req.thresholds), GATE_VERDICT_SCHEMA_VERSION, "not_applicable", False, req.request_sha256,
        )

    results = {name: CHECK_REGISTRY[name](req, evidence) for name in req.checks}
    blocked = [r for r in results.values() if r.status == "evidence_blocked"]
    rejected = [r for r in results.values() if r.status == "rejected"]
    status, reason = (
        ("evidence_blocked", blocked[0].reason) if blocked
        else ("rejected", rejected[0].reason) if rejected
        else ("passed", results[req.checks[0]].reason if len(req.checks) == 1 else "all_checks_passed")
    )
    primary = results[req.checks[0]]
    statistics = {"is_mean_ic": primary.details.get("signed_mean_ic"), "direction": req.direction, **{k: v for k, v in primary.details.items() if k != "window"}}
    return GateVerdict(
        req.gate, req.protocol_version, status, reason, results, statistics,
        dict(req.thresholds), GATE_VERDICT_SCHEMA_VERSION, "not_applicable", False, req.request_sha256,
    )
