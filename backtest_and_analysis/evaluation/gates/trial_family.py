"""Persisted trial_family.v1 schema validation and TrialLedger runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from typing import Any, Literal

from backtest_and_analysis.evaluation.calibration import Correction, Trial, TrialKey, TrialLedger, trial_significance_explanation
from backtest_and_analysis.evaluation.types import AdaptiveCalibrationObservation, CalibrationEvidence, IntervalUsability

from .schema import GateValidationError

TRIAL_FAMILY_SCHEMA_VERSION = "trial_family.v1"
TRIAL_LEDGER_ADJUSTMENT_SCHEMA_VERSION = "trial_ledger_adjustment.v1"
SUPPORTED_CORRECTION_METHODS: tuple[Correction, ...] = ("holm", "bh")
VALID_MEMBER_STATUSES: tuple[str, ...] = ("completed", "pending", "failed", "terminal_uninferable")
VALID_CALIBRATION_STATUSES: tuple[str, ...] = ("uncalibrated", "calibrated_pass", "calibrated_fail")

_CE_ALL_FIELDS = frozenset(f.name for f in fields(CalibrationEvidence))
_CE_REQ_FIELDS = frozenset({"scenario", "method", "window", "sample_size", "nominal_coverage", "observed_coverage", "tolerance", "passes", "report_ref"})
_OBS_ALL_FIELDS = frozenset(f.name for f in fields(AdaptiveCalibrationObservation))
_OBS_REQ_FIELDS = _OBS_ALL_FIELDS - {"fisher_z_standard_error"}
_OBS_OPT_INTS = ("cross_section_width_min", "cross_section_width_max", "n_boot", "min_valid_replicates", "valid_replicates", "min_pairs_per_replicate")
_OBS_OPT_FLOATS = ("effective_df", "hac_variance", "effective_blocks", "fisher_z_standard_error")
_USABILITY_REQ = frozenset({"reason", "calibration_status", "descriptive_stats_usable", "significance_interpretation_usable"})
_USABILITY_ALL = _USABILITY_REQ | {"calibration_evidence", "adaptive_observation", "verified_horizon", "calibration_mismatch_reasons"}


class TrialFamilyValidationError(GateValidationError):
    """Raised when a trial_family.v1 payload fails fail-closed schema validation."""


@dataclass(frozen=True)
class TrialFamilyMember:
    factor_id: str
    horizon: int
    status: Literal["completed", "pending", "failed", "terminal_uninferable"]
    statistic: float | None
    n_effective: int | None
    raw_p_value: float | None
    p_value_method: str | None
    interval: tuple[float, float] | None
    calibration_status: str | None
    interval_usability: IntervalUsability | None
    reason: str | None = None


@dataclass(frozen=True)
class ValidatedTrialFamily:
    family_id: str
    pool_id: str | None
    method: Correction
    alpha: float
    members: tuple[TrialFamilyMember, ...]


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise TrialFamilyValidationError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _req_str(value: Any, name: str) -> str:
    _check(isinstance(value, str) and bool(value.strip()) and "\x00" not in value, f"{name} must be a non-empty string")
    return value.strip()


def _opt_str(value: Any, name: str) -> str | None:
    return None if value is None else _req_str(value, name)


def _validate_method(value: Any, name: str) -> Correction:
    _check(isinstance(value, str) and value in SUPPORTED_CORRECTION_METHODS, f"{name} must be 'holm' or 'bh'")
    return value  # type: ignore[return-value]


def _validate_alpha(value: Any, name: str) -> float:
    _check(_is_finite_real(value) and 0.0 < float(value) < 1.0, f"{name} must be a finite number in (0, 1)")
    return float(value)


def _aliased(raw: Mapping[str, Any], primary: str, alias: str, label: str) -> Any:
    if primary in raw and alias in raw:
        a, b = raw[primary], raw[alias]
        _check(isinstance(a, bool) == isinstance(b, bool) and a == b, f"{label}.{primary} disagrees with {label}.{alias}")
    return raw[primary] if primary in raw else raw.get(alias)


def _parse_interval(value: Any, label: str) -> tuple[float, float] | None:
    if value is None:
        return None
    _check(isinstance(value, (list, tuple)) and len(value) == 2, f"{label}.interval must be a 2-element array or null")
    _check(_is_finite_real(value[0]) and _is_finite_real(value[1]), f"{label}.interval bounds must be finite numbers")
    lo, hi = float(value[0]), float(value[1])
    _check(lo <= hi, f"{label}.interval lower bound must be <= upper bound")
    return (lo, hi)


def _reconstruct_calibration_evidence(raw: Any) -> CalibrationEvidence | None:
    if not isinstance(raw, Mapping):
        return None
    keys = set(raw.keys())
    if (
        not _CE_REQ_FIELDS <= keys or not keys <= _CE_ALL_FIELDS
        or any(not isinstance(raw[k], str) or not raw[k].strip() for k in ("scenario", "method", "report_ref"))
        or any(not _is_int(raw[k]) or raw[k] < 0 for k in ("window", "sample_size"))
        or any(not _is_finite_real(raw[k]) for k in ("nominal_coverage", "observed_coverage", "tolerance"))
        or not isinstance(raw["passes"], bool)
        or (raw.get("bootstrap_replicates") is not None and (not _is_int(raw["bootstrap_replicates"]) or raw["bootstrap_replicates"] < 0))
        or any(raw.get(k) is not None and not isinstance(raw.get(k), str) for k in ("method_version", "domain_id", "report_sha256"))
    ):
        return None
    return CalibrationEvidence(**{k: (float(raw[k]) if k in ("nominal_coverage", "observed_coverage", "tolerance") else raw[k]) for k in keys})


def _reconstruct_adaptive_observation(raw: Any) -> AdaptiveCalibrationObservation | None:
    if not isinstance(raw, Mapping):
        return None
    keys = set(raw.keys())
    if (
        not _OBS_REQ_FIELDS <= keys or not keys <= _OBS_ALL_FIELDS
        or any(not isinstance(raw[k], str) or not raw[k].strip() for k in ("method_version", "scenario", "missing_pattern"))
        or any(not _is_int(raw[k]) or abs(raw[k]) >= 10**18 for k in ("grid_size", "n_valid", "horizon", "window", "structural_minimum"))
        or not _is_finite_real(raw["alpha"])
        or any(raw[k] is not None and (not _is_int(raw[k]) or abs(raw[k]) >= 10**18) for k in _OBS_OPT_INTS)
        or any(raw.get(k) is not None and not _is_finite_real(raw.get(k)) for k in _OBS_OPT_FLOATS)
    ):
        return None
    return AdaptiveCalibrationObservation(**{k: (float(raw[k]) if k in ("alpha", *_OBS_OPT_FLOATS) and raw[k] is not None else raw[k]) for k in keys})


def _reconstruct_interval_usability(raw_usability: Any, *, declared_cal_status: str | None, label: str) -> IntervalUsability | None:
    if raw_usability is None:
        return None
    _check(isinstance(raw_usability, Mapping), f"{label}.interval_usability must be a JSON object or null")
    keys = set(raw_usability.keys())
    u_status, reason = raw_usability.get("calibration_status"), raw_usability.get("reason")
    desc, sig_ok = raw_usability.get("descriptive_stats_usable"), raw_usability.get("significance_interpretation_usable")
    ver_h, raw_mm = raw_usability.get("verified_horizon"), raw_usability.get("calibration_mismatch_reasons")
    raw_ce, raw_obs = raw_usability.get("calibration_evidence"), raw_usability.get("adaptive_observation")
    ce = _reconstruct_calibration_evidence(raw_ce) if raw_ce is not None else None
    obs = _reconstruct_adaptive_observation(raw_obs) if raw_obs is not None else None
    valid = (
        _USABILITY_REQ <= keys and keys <= _USABILITY_ALL
        and (reason is None or (isinstance(reason, str) and "\x00" not in reason))
        and u_status in VALID_CALIBRATION_STATUSES
        and (declared_cal_status is None or declared_cal_status == u_status)
        and isinstance(desc, bool) and isinstance(sig_ok, bool)
        and (ver_h is None or (_is_int(ver_h) and ver_h > 0))
        and (raw_mm is None or (isinstance(raw_mm, (list, tuple)) and all(isinstance(x, str) and bool(x.strip()) for x in raw_mm)))
        and (raw_ce is None or ce is not None) and (raw_obs is None or obs is not None)
    )
    mm = tuple(x.strip() for x in raw_mm) if isinstance(raw_mm, (list, tuple)) and all(isinstance(x, str) and x.strip() for x in raw_mm) else None
    if not valid:
        return IntervalUsability(reason=None, calibration_status="uncalibrated", calibration_evidence=None, descriptive_stats_usable=False, significance_interpretation_usable=False, calibration_mismatch_reasons=mm or ("invalid_interval_usability_payload",))
    return IntervalUsability(reason=reason, calibration_status=u_status, calibration_evidence=ce, descriptive_stats_usable=desc, significance_interpretation_usable=sig_ok, verified_horizon=ver_h, adaptive_observation=obs, calibration_mismatch_reasons=mm)


def validate_trial_family(payload: Any, *, method_override: str | None = None, alpha_override: float | None = None) -> ValidatedTrialFamily:
    """Validate a trial_family.v1 mapping with fail-closed rules."""
    _check(isinstance(payload, Mapping), "trial family must be a JSON object")
    _check(payload.get("schema_version") == TRIAL_FAMILY_SCHEMA_VERSION, f"schema_version must be {TRIAL_FAMILY_SCHEMA_VERSION!r}")
    family_id, pool_id = _req_str(payload.get("family_id"), "family_id"), _opt_str(payload.get("pool_id"), "pool_id")
    method = _validate_method(payload["method"] if "method" in payload else "holm", "method")
    if method_override is not None:
        method = _validate_method(method_override, "--method")
    alpha = _validate_alpha(payload["alpha"] if "alpha" in payload else 0.05, "alpha")
    if alpha_override is not None:
        alpha = _validate_alpha(alpha_override, "--alpha")

    raw_members = payload.get("members")
    _check(isinstance(raw_members, list) and len(raw_members) > 0, "members must be a non-empty list")
    members: list[TrialFamilyMember] = []
    seen: set[TrialKey] = set()
    for idx, item in enumerate(raw_members):
        label = f"members[{idx}]"
        _check(isinstance(item, Mapping), f"{label} must be a JSON object")
        factor_id, horizon = _req_str(item.get("factor_id"), f"{label}.factor_id"), item.get("horizon")
        _check(_is_int(horizon) and horizon >= 1, f"{label}.horizon must be a positive integer")
        key: TrialKey = (factor_id, int(horizon))
        _check(key not in seen, f"duplicate member key {key!r}")
        seen.add(key)
        status = item["status"] if "status" in item else "completed"
        _check(isinstance(status, str) and status in VALID_MEMBER_STATUSES, f"{label}.status must be one of {VALID_MEMBER_STATUSES}")
        stat = _aliased(item, "statistic", "raw_mean_ic", label)
        _check(stat is None or _is_finite_real(stat), f"{label}.statistic must be a finite number or null")
        n_eff = _aliased(item, "n_effective", "n_valid", label)
        _check(n_eff is None or (_is_int(n_eff) and n_eff >= 0), f"{label}.n_effective must be a non-negative integer or null")
        raw_p = _aliased(item, "raw_p_value", "p_value", label)
        _check(raw_p is None or (_is_finite_real(raw_p) and 0.0 <= float(raw_p) <= 1.0), f"{label}.raw_p_value must be in [0, 1] or null")
        cal_status = item.get("calibration_status")
        _check(cal_status is None or (isinstance(cal_status, str) and cal_status in VALID_CALIBRATION_STATUSES), f"{label}.calibration_status is invalid")
        members.append(TrialFamilyMember(
            factor_id=factor_id, horizon=key[1], status=status, statistic=float(stat) if stat is not None else None,  # type: ignore[arg-type]
            n_effective=int(n_eff) if n_eff is not None else None, raw_p_value=float(raw_p) if raw_p is not None else None,
            p_value_method=_opt_str(item.get("p_value_method"), f"{label}.p_value_method"), interval=_parse_interval(item.get("interval"), label),
            calibration_status=cal_status, interval_usability=_reconstruct_interval_usability(item.get("interval_usability"), declared_cal_status=cal_status, label=label),
            reason=_opt_str(item.get("reason"), f"{label}.reason"),
        ))
    return ValidatedTrialFamily(family_id=family_id, pool_id=pool_id, method=method, alpha=alpha, members=tuple(members))


def is_terminal_uninferable(member: TrialFamilyMember) -> bool:
    """Return True when a member finished evaluation in a terminal uninferable state with evidence."""
    return (
        member.status == "terminal_uninferable"
        and member.statistic is not None and member.n_effective is not None and member.n_effective > 0
        and member.reason is not None and member.calibration_status != "calibrated_pass"
        and (member.interval_usability is None or (member.interval_usability.calibration_status != "calibrated_pass" and not member.interval_usability.significance_interpretation_usable))
    )


def classify_member_state(member: TrialFamilyMember) -> Literal["pending", "terminal_uninferable", "missing", "completed"]:
    """Classify a validated member so dry-run counting and evaluation share one rule."""
    if member.status == "pending":
        return "pending"
    if is_terminal_uninferable(member):
        return "terminal_uninferable"
    if (
        member.status in ("failed", "terminal_uninferable")
        or member.raw_p_value is None
        or member.statistic is None
        or member.n_effective is None
        or member.n_effective <= 0
    ):
        return "missing"
    return "completed"


def evaluate_trial_family(family: ValidatedTrialFamily, *, family_sha256: str | None = None) -> dict[str, Any]:
    """Run native TrialLedger adjustment when all members have results; block selection otherwise."""
    ledger = TrialLedger((m.factor_id, m.horizon) for m in family.members)
    raw_trials: dict[TrialKey, Trial | None] = {}
    reasons_by_key: dict[TrialKey, str | None] = {}
    pending_keys: list[TrialKey] = []
    missing_keys: list[TrialKey] = []
    terminal_keys: set[TrialKey] = set()

    for m in family.members:
        key: TrialKey = (m.factor_id, m.horizon)
        state = classify_member_state(m)
        if state == "pending":
            pending_keys.append(key)
            raw_trials[key], reasons_by_key[key] = None, m.reason or "pending"
        elif state == "terminal_uninferable":
            terminal_keys.add(key)
            assert m.n_effective is not None
            usability = m.interval_usability or IntervalUsability(reason=m.reason, calibration_status=m.calibration_status or "uncalibrated", calibration_evidence=None, descriptive_stats_usable=True, significance_interpretation_usable=False)
            raw_trial = Trial(m.statistic, m.raw_p_value, m.n_effective, m.interval, usability, p_value_method=m.p_value_method)
            ledger_trial = raw_trial if m.raw_p_value is not None else Trial(m.statistic, 1.0, m.n_effective, None, usability, p_value_method=None)
            ledger.record(key, ledger_trial)
            raw_trials[key], reasons_by_key[key] = raw_trial, m.reason
        elif state == "missing":
            missing_keys.append(key)
            trial = Trial(m.statistic, None, m.n_effective or 0, None, m.interval_usability, p_value_method=m.p_value_method)
            ledger.record(key, trial)
            raw_trials[key] = trial
            reasons_by_key[key] = m.reason or ("evaluation_failed" if m.status == "failed" else "missing_required_result_fields")
        else:
            trial = Trial(m.statistic, m.raw_p_value, m.n_effective, m.interval, m.interval_usability, p_value_method=m.p_value_method)
            ledger.record(key, trial)
            raw_trials[key], reasons_by_key[key] = trial, m.reason

    selection = None if (pending_keys or missing_keys) else ledger.select_best(method=family.method, alpha=family.alpha)
    adjusted = {row.key: row for row in selection.trials} if selection is not None else {}
    inf_adj = selection.inference_adjusted_p_values if selection is not None else {}

    member_outputs: list[dict[str, Any]] = []
    for m in family.members:
        key = (m.factor_id, m.horizon)
        trial, row = raw_trials[key], adjusted.get(key)
        p_adj, truncated, alphas, sig_reason, sig_detail = trial_significance_explanation(
            trial, key=key, selection=selection, method=family.method, alpha=family.alpha,
            reason=reasons_by_key[key], pending_count=len(pending_keys), missing_count=len(missing_keys),
        )
        eligible = bool(key in inf_adj) if selection is not None else False
        member_outputs.append({
            "factor_id": m.factor_id, "horizon": m.horizon, "status": m.status, "statistic": m.statistic, "n_effective": m.n_effective,
            "raw_p_value": m.raw_p_value, "p_value_method": m.p_value_method, "interval": list(m.interval) if m.interval is not None else None,
            "calibration_status": trial.interval_usability.calibration_status if (trial is not None and trial.interval_usability is not None) else "uncalibrated",
            "audit_adjusted_p_value": row.adjusted_p_value if (row is not None and m.raw_p_value is not None) else None,
            "inference_adjusted_p_value": inf_adj.get(key), "inference_eligible": eligible, "participated_as_p_one": bool(selection is not None and not eligible),
            "terminal_uninferable": key in terminal_keys, "significant": bool(row.significant) if row is not None else False,
            "p_value_for_adjustment": p_adj, "p_value_truncated_to_certified_alpha": truncated,
            "certified_p_value_alphas": alphas, "significance_reason": sig_reason, "significance_detail": sig_detail,
        })

    ready = selection is not None
    reason = None if ready else ("pending_candidates" if pending_keys and not missing_keys else "missing_member_results")
    return {
        "schema_version": TRIAL_LEDGER_ADJUSTMENT_SCHEMA_VERSION,
        "family_id": family.family_id, "pool_id": family.pool_id, "family_sha256": family_sha256,
        "method": family.method, "alpha": family.alpha, "attempt_count": len(family.members),
        "eligible_count": sum(1 for item in member_outputs if item["inference_eligible"]),
        "significant_count": sum(1 for item in member_outputs if item["significant"]),
        "terminal_uninferable_count": len(terminal_keys),
        "selection_ready": ready, "status": "completed" if ready else "incomplete", "reason": reason,
        "pending_candidates": [{"factor_id": k[0], "horizon": k[1]} for k in pending_keys],
        "missing_result_candidates": [{"factor_id": k[0], "horizon": k[1]} for k in missing_keys],
        "best": {"factor_id": selection.best[0], "horizon": selection.best[1]} if (selection is not None and selection.best is not None) else None,
        "members": member_outputs,
    }
