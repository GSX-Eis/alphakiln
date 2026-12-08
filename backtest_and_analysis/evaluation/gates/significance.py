"""Calibrated adaptive HAC two-sided significance check for gate_request.v1."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np

from backtest_and_analysis.evaluation.calibration import evaluate_interval_usability
from backtest_and_analysis.evaluation.cross_section import _ic_summary, bartlett_hac, hac_p_value
from backtest_and_analysis.evaluation.types import interval_usability_payload

from .schema import AUTO_DIRECTION, DailyICEvidence, GateCheckResult, GateRequest


def json_safe(value: Any) -> Any:
    """Convert NumPy scalars and non-finite floats into strict JSON-safe primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def resolve_gate_direction(request: GateRequest, observed: np.ndarray) -> tuple[int | None, str]:
    """Resolve effective factor direction (+1/-1/None) and its declared source."""
    if request.direction == AUTO_DIRECTION:
        if observed.size == 0:
            return None, "is_mean_ic_sign"
        raw_mean = float(_ic_summary(observed).mean)
        return (None if (not math.isfinite(raw_mean) or raw_mean == 0.0) else (1 if raw_mean > 0.0 else -1)), "is_mean_ic_sign"
    return int(request.direction), "explicit"


def resolved_gate_horizon(request: GateRequest) -> int | None:
    """Resolve positive integer horizon from window.period or input ref metadata."""
    if request.window.period is not None:
        return int(request.window.period)
    if request.daily_ic_ref.kind == "bar_evaluation_summary":
        return request.daily_ic_ref.horizon_bars
    if request.daily_ic_ref.kind == "duckdb_factor_analysis":
        return request.daily_ic_ref.period
    return None


def _sig_result(
    request: GateRequest, evidence: DailyICEvidence, *, passed: bool, status: str, reason: str, statistic: float | None,
    alpha: float, horizon: int | None, n_valid: int, grid_size: int, resolved_dir: int | None, dir_src: str,
    payload: dict[str, Any],
) -> GateCheckResult:
    conventions = {
        "mean_estimator": "backtest_and_analysis.evaluation.cross_section._ic_summary",
        "hac_estimator": "backtest_and_analysis.evaluation.cross_section.bartlett_hac",
        "p_value_estimator": "backtest_and_analysis.evaluation.cross_section.hac_p_value",
        "calibration_resolver": "backtest_and_analysis.evaluation.calibration.evaluate_interval_usability",
        "missing_ic_policy": "preserve_grid_slots_in_hac_and_exclude_non_finite_from_mean",
        "sidedness": "two_sided", "direction": resolved_dir, "resolved_direction": resolved_dir,
        "direction_source": dir_src, "comparison": "two_sided_raw_p_value < alpha and interval_excludes_zero and calibrated_pass",
        "is_significance_test": True, "calibration_domain_touched": False,
    }
    base = {
        "n_valid": n_valid, "n_total": grid_size, "grid_size": grid_size, "n_missing": grid_size - n_valid,
        "min_valid_cross_sections": int(request.thresholds["min_valid_cross_sections"]), "horizon": horizon,
        "alpha": alpha, "sidedness": "two_sided", "resolved_direction": resolved_dir, "direction_source": dir_src,
        "window": {"start": request.window.start, "end": request.window.end, "period": request.window.period},
        "input_kind": request.daily_ic_ref.kind, "evidence_sha256": evidence.source_sha256,
    }
    return GateCheckResult(passed, status, statistic, alpha, "<", reason, conventions, {**base, **payload})


def _unusable_sig(
    request: GateRequest, evidence: DailyICEvidence, *, status: str, reason: str, mismatch: str, alpha: float,
    horizon: int | None, n_valid: int, grid_size: int, resolved_dir: int | None, dir_src: str,
    raw_mean: float | None = None, signed_mean: float | None = None, detail: str | None = None,
) -> GateCheckResult:
    payload: dict[str, Any] = {
        "raw_mean_ic": raw_mean, "signed_mean_ic": signed_mean, "raw_p_value": None, "p_value_method": None,
        "interval": None, "hac_reason": mismatch, "calibration_status": "uncalibrated",
        "calibration_mismatch_reasons": [mismatch], "significance_interpretation_usable": False,
        "adaptive_observation": None, "calibration_evidence": None, "interval_usability": None,
        **({"detail": detail} if detail is not None else {}),
    }
    return _sig_result(
        request, evidence, passed=False, status=status, reason=reason, statistic=None, alpha=alpha,
        horizon=horizon, n_valid=n_valid, grid_size=grid_size, resolved_dir=resolved_dir, dir_src=dir_src, payload=payload,
    )


def blocked_ic_significance_result(request: GateRequest, evidence: DailyICEvidence) -> GateCheckResult:
    """Build full significance-contract payload when evidence loading itself is blocked."""
    dir_src = "is_mean_ic_sign" if request.direction == AUTO_DIRECTION else "explicit"
    res_dir = None if dir_src == "is_mean_ic_sign" else int(request.direction)
    reason = evidence.blocked_reason or "evidence_read_error"
    return _unusable_sig(
        request, evidence, status="evidence_blocked", reason=reason, mismatch=reason,
        alpha=float(request.thresholds.get("alpha", 0.05)), horizon=resolved_gate_horizon(request),
        n_valid=0, grid_size=0, resolved_dir=res_dir, dir_src=dir_src, detail=evidence.blocked_detail,
    )


def evaluate_ic_significance(request: GateRequest, evidence: DailyICEvidence) -> GateCheckResult:
    """Evaluate two-sided adaptive HAC significance gated by registered calibration domains."""
    alpha, min_valid = float(request.thresholds.get("alpha", 0.05)), int(request.thresholds["min_valid_cross_sections"])
    has_verified_grid = evidence.daily_grid_issue is None and evidence.daily_grid_values is not None
    active_values = evidence.daily_grid_values if has_verified_grid else evidence.values
    horizon, observed = resolved_gate_horizon(request), active_values[np.isfinite(active_values)]
    resolved_dir, dir_src = resolve_gate_direction(request, observed)
    verified_grid_size = int(evidence.daily_grid_values.size) if has_verified_grid else evidence.n_total
    if observed.size == 0 or observed.size < min_valid:
        reason = "no_valid_cross_sections" if observed.size == 0 else "insufficient_valid_cross_sections"
        return _unusable_sig(
            request, evidence, status="evidence_blocked", reason=reason, mismatch=reason, alpha=alpha, horizon=horizon,
            n_valid=int(observed.size), grid_size=verified_grid_size, resolved_dir=resolved_dir, dir_src=dir_src,
        )

    raw_summary = _ic_summary(observed)
    raw_mean = float(raw_summary.mean) if math.isfinite(float(raw_summary.mean)) else None
    signed_mean = float(resolved_dir) * raw_mean if (resolved_dir is not None and raw_mean is not None) else None
    if evidence.daily_grid_issue is not None:
        grid_issue, sig_values, sig_sizes = evidence.daily_grid_issue, evidence.values, evidence.cross_section_sizes
    elif evidence.daily_grid_values is not None:
        grid_issue, sig_values, sig_sizes = None, evidence.daily_grid_values, evidence.daily_grid_sizes
    else:
        grid_issue = f"calendar_grid_unverifiable: {request.daily_ic_ref.kind} lacks verifiable calendar_identity for ic_significance"
        sig_values, sig_sizes = evidence.values, evidence.cross_section_sizes
    grid_size, n_valid = int(sig_values.size), int(observed.size)
    if grid_issue is not None:
        return _unusable_sig(
            request, evidence, status="rejected" if resolved_dir is None else "uncalibrated",
            reason="zero_mean_ic_direction_undefined" if resolved_dir is None else "uncalibrated",
            mismatch=grid_issue, alpha=alpha, horizon=horizon, n_valid=n_valid, grid_size=grid_size,
            resolved_dir=resolved_dir, dir_src=dir_src, raw_mean=raw_mean, signed_mean=signed_mean,
        )

    hac = bartlett_hac(sig_values, lag="auto", min_lag=max(horizon - 1, 0) if horizon is not None else 0, alpha=alpha)
    sizes = None if (sig_sizes is None or evidence.width_issue is not None) else np.where(np.isfinite(sig_values), sig_sizes, 0)
    usability = evaluate_interval_usability(
        hac, point_estimate=raw_summary.mean, point_reason=None if math.isfinite(float(raw_summary.mean)) else raw_summary.reason,
        horizon=horizon, cross_section_sizes=sizes, ic_method="spearman",
    )
    mismatch = list(usability.calibration_mismatch_reasons or ())
    if evidence.width_issue and evidence.width_issue not in mismatch:
        mismatch = [evidence.width_issue, *mismatch]
        usability = replace(usability, calibration_mismatch_reasons=tuple(mismatch))
    raw_p, p_method = hac_p_value(hac, raw_summary.mean)
    raw_p_clean = float(raw_p) if (raw_p is not None and math.isfinite(float(raw_p))) else None
    interval_pair = [float(hac.lower), float(hac.upper)] if (hac.reason is None and math.isfinite(hac.lower) and math.isfinite(hac.upper)) else None
    usability_dict = json_safe(interval_usability_payload(usability))
    if resolved_dir is None:
        passed, status, reason = False, "rejected", "zero_mean_ic_direction_undefined"
    elif usability.calibration_status == "uncalibrated":
        passed, status, reason = False, "uncalibrated", "uncalibrated"
    elif usability.calibration_status != "calibrated_pass" or not usability.significance_interpretation_usable or hac.reason is not None:
        passed, status = False, "rejected"
        reason = "calibrated_domain_failed" if usability.calibration_status == "calibrated_fail" else (hac.reason or "significance_interpretation_unusable")
    else:
        sig_ok = (raw_p_clean is not None) and (raw_p_clean < alpha) and ((hac.lower > 0.0) or (hac.upper < 0.0))
        passed, status, reason = bool(sig_ok), ("passed" if sig_ok else "rejected"), ("ic_significance_passed" if sig_ok else "ic_significance_not_significant")

    return _sig_result(
        request, evidence, passed=passed, status=status, reason=reason, statistic=raw_p_clean, alpha=alpha,
        horizon=horizon, n_valid=n_valid, grid_size=grid_size, resolved_dir=resolved_dir, dir_src=dir_src,
        payload={
            "raw_mean_ic": raw_mean, "signed_mean_ic": signed_mean, "raw_p_value": raw_p_clean,
            "p_value_method": p_method, "interval": interval_pair, "hac_reason": hac.reason,
            "calibration_status": usability.calibration_status, "calibration_mismatch_reasons": mismatch or None,
            "significance_interpretation_usable": bool(usability.significance_interpretation_usable),
            "adaptive_observation": usability_dict["adaptive_observation"],
            "calibration_evidence": usability_dict["calibration_evidence"], "interval_usability": usability_dict,
        },
    )
