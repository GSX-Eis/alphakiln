"""Mean IC magnitude floor checks and static gate registry."""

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


_CHECK_THRESHOLD_KEYS: dict[str, str] = {
    "is_mean_ic": "min_is_mean_ic",
    "window_mean_ic": "min_window_mean_ic",
    "ic_significance": "alpha",
}


def _evaluate_mean_ic(
    request: GateRequest,
    evidence: DailyICEvidence,
    *,
    check_name: str,
    threshold_key: str,
) -> GateCheckResult:
    """Evaluate signed mean IC against an explicit magnitude floor and minimum valid cross-sections."""
    from .significance import resolve_gate_direction

    threshold = float(request.thresholds[threshold_key])
    min_valid = int(request.thresholds["min_valid_cross_sections"])
    observed = evidence.values[np.isfinite(evidence.values)]
    resolved_direction, direction_source = resolve_gate_direction(request, observed)
    conventions = {
        "mean_estimator": "backtest_and_analysis.evaluation.cross_section._ic_summary",
        "missing_ic_policy": "exclude_non_finite_from_denominator",
        "direction": resolved_direction,
        "resolved_direction": resolved_direction,
        "direction_source": direction_source,
        "comparison": f"signed_mean_ic > {threshold_key}",
        "window_purge": "none_applied_by_gate",
        "min_cross_section_filter": "upstream_evaluator",
        "is_significance_test": False,
        "calibration_domain_touched": False,
    }
    base_details: dict[str, Any] = {
        "n_total": evidence.n_total,
        "n_missing": evidence.n_missing,
        "min_valid_cross_sections": min_valid,
        "resolved_direction": resolved_direction,
        "direction_source": direction_source,
        "window": {"start": request.window.start, "end": request.window.end, "period": request.window.period},
        "input_kind": request.daily_ic_ref.kind,
        "evidence_sha256": evidence.source_sha256,
    }
    if observed.size == 0:
        return GateCheckResult(
            False, "evidence_blocked", None, threshold, ">", "no_valid_cross_sections",
            conventions, {"raw_mean_ic": None, "signed_mean_ic": None, "n_valid": 0, **base_details},
        )
    if observed.size < min_valid:
        return GateCheckResult(
            False, "evidence_blocked", None, threshold, ">", "insufficient_valid_cross_sections",
            conventions, {"raw_mean_ic": None, "signed_mean_ic": None, "n_valid": int(observed.size), **base_details},
        )
    raw_summary = _ic_summary(observed)
    raw_mean = _finite_or_none(raw_summary.mean)
    if resolved_direction is None:
        return GateCheckResult(
            False, "rejected", None, threshold, ">", "zero_mean_ic_direction_undefined",
            conventions, {"raw_mean_ic": raw_mean, "signed_mean_ic": None, "n_valid": int(raw_summary.n_valid), **base_details},
        )
    signed_summary = _ic_summary(float(resolved_direction) * observed)
    signed_mean = _finite_or_none(signed_summary.mean)
    passed = signed_mean is not None and signed_mean > threshold
    return GateCheckResult(
        passed, "passed" if passed else "rejected", signed_mean, threshold, ">",
        f"{check_name}_passed" if passed else f"{check_name}_below_minimum", conventions,
        {"raw_mean_ic": raw_mean, "signed_mean_ic": signed_mean,
         "n_valid": int(signed_summary.n_valid), "median_ic": _finite_or_none(signed_summary.median),
         "sample_std": _finite_or_none(signed_summary.sample_std), "icir": _finite_or_none(signed_summary.icir),
         "positive_fraction": _finite_or_none(signed_summary.positive_fraction), **base_details},
    )


def evaluate_is_mean_ic(request: GateRequest, evidence: DailyICEvidence) -> GateCheckResult:
    """Evaluate signed IS mean IC against an explicit magnitude floor (> min_is_mean_ic)."""
    return _evaluate_mean_ic(request, evidence, check_name="is_mean_ic", threshold_key="min_is_mean_ic")


def evaluate_window_mean_ic(request: GateRequest, evidence: DailyICEvidence) -> GateCheckResult:
    """Evaluate signed governance/refresh-window mean IC against an explicit floor (> min_window_mean_ic)."""
    return _evaluate_mean_ic(request, evidence, check_name="window_mean_ic", threshold_key="min_window_mean_ic")


from .significance import blocked_ic_significance_result, evaluate_ic_significance

CHECK_REGISTRY: dict[str, CheckFn] = {
    "is_mean_ic": evaluate_is_mean_ic,
    "window_mean_ic": evaluate_window_mean_ic,
    "ic_significance": evaluate_ic_significance,
}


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
    is_sig_test = "ic_significance" in req.checks
    if evidence.blocked_reason is not None:
        min_v = int(req.thresholds["min_valid_cross_sections"])
        dir_src = "is_mean_ic_sign" if req.direction == "auto_from_is_mean_ic" else "explicit"
        res_dir = None if dir_src == "is_mean_ic_sign" else int(req.direction)
        blocked_checks = {
            name: blocked_ic_significance_result(req, evidence) if name == "ic_significance" else GateCheckResult(
                False, "evidence_blocked", None, float(req.thresholds[_CHECK_THRESHOLD_KEYS[name]]), ">", evidence.blocked_reason,
                {"direction": res_dir, "resolved_direction": res_dir, "direction_source": dir_src, "is_significance_test": False},
                {"detail": evidence.blocked_detail, "evidence_sha256": evidence.source_sha256, "n_valid": 0,
                 "min_valid_cross_sections": min_v, "resolved_direction": res_dir, "direction_source": dir_src},
            )
            for name in req.checks
        }
        sig_res = blocked_checks.get("ic_significance")
        merged = {**blocked_checks[req.checks[0]].details, **(sig_res.details if sig_res is not None else {})}
        stats = {
            "n_valid": 0, "min_valid_cross_sections": min_v, "n_total": 0, "n_missing": 0, "direction": res_dir,
            "resolved_direction": res_dir, "direction_source": dir_src, "input_kind": req.daily_ic_ref.kind,
            "evidence_sha256": evidence.source_sha256, "detail": evidence.blocked_detail, **{k: v for k, v in merged.items() if k != "window"},
        }
        return GateVerdict(
            req.gate, req.protocol_version, "evidence_blocked", evidence.blocked_reason, blocked_checks, stats,
            dict(req.thresholds), GATE_VERDICT_SCHEMA_VERSION, "uncalibrated" if is_sig_test else "not_applicable", is_sig_test, req.request_sha256,
        )

    results = {name: CHECK_REGISTRY[name](req, evidence) for name in req.checks}
    blocked = [r for r in results.values() if r.status == "evidence_blocked"]
    rejected = [r for r in results.values() if r.status == "rejected"]
    uncalibrated = [r for r in results.values() if r.status == "uncalibrated"]
    status, reason = (
        ("evidence_blocked", blocked[0].reason) if blocked
        else ("rejected", rejected[0].reason) if rejected
        else ("uncalibrated", uncalibrated[0].reason) if uncalibrated
        else ("passed", results[req.checks[0]].reason if len(req.checks) == 1 else "all_checks_passed")
    )
    primary = results[req.checks[0]]
    sig_res = results.get("ic_significance")
    merged_details = {**primary.details, **(sig_res.details if sig_res is not None else {})}
    statistics = {
        **{name: res.details.get("raw_p_value" if name == "ic_significance" else "signed_mean_ic") for name, res in results.items()},
        "direction": primary.details.get("resolved_direction"),
        **{k: v for k, v in merged_details.items() if k != "window"},
    }
    cal_status = sig_res.details["calibration_status"] if sig_res is not None else "not_applicable"
    return GateVerdict(
        req.gate, req.protocol_version, status, reason, results, statistics,
        dict(req.thresholds), GATE_VERDICT_SCHEMA_VERSION, cal_status, is_sig_test, req.request_sha256,
    )
