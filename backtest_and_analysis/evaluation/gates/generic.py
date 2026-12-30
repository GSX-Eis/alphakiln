"""Generic configurable gate protocol (gate_request.v2 / gate_verdict.v2)."""

from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from backtest_and_analysis.evaluation.cross_section import _ic_summary
from backtest_and_analysis.bar_evaluation import query_bar_evaluation_detail
from utils.duckdb_results_writer import connect_read_only_with_retry

from .correlation import (
    CorrelationRefV2,
    PoolCorrelationResult,
    build_reference_pool_identity,
    evaluate_pool_correlation,
    parse_correlation_ref_v2,
)
from .profiles import (
    NERE_2436_CONVENTIONS, PORTFOLIO_V2_METRICS, GateProfile,
    GateProfileCheck, load_gate_profile, validate_profile_name,
)
from .schema import (
    AUTO_DIRECTION, DailyICEvidence, DailyICRef, GateRequest, GateValidationError, GateWindow,
    _MISSING_FIELD, _SHA256_RE, _SQL_IDENT_RE, _WIDTH_KEYS_BAR, _blocked, _extract_row_width, _file_sha256,
    _find_nonempty_wal, _is_daily_session_freq, _load_bar_evidence, _load_tabular_rows, _opt_sha256,
    _parse_ic, _parse_row_date, _req_int, _req_mapping, _req_str, load_daily_ic_evidence,
)
from .significance import evaluate_ic_significance, json_safe

GATE_REQUEST_V2_SCHEMA_VERSION = "gate_request.v2"
GATE_VERDICT_V2_SCHEMA_VERSION = "gate_verdict.v2"
GATE_V2_NAME = "configurable_gate"
GATE_V2_PROTOCOL_VERSION = "configurable_gate.v2"
SUPPORTED_V2_INPUT_KINDS = frozenset({
    "duckdb_factor_analysis", "duckdb_bar_evaluation",
    "bar_evaluation_summary", "daily_ic_csv", "daily_ic_json",
})
_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FORBIDDEN_OVERRIDE_KEYS = frozenset({"thresholds", "threshold_overrides", "overrides", "checks"})
_ALLOWED_REQUEST_KEYS = frozenset({
    "schema_version", "gate", "protocol_version", "profile", "direction",
    "window", "inputs", "allow_oos", "oos_exposure_ref", "oos_exposure_sha256", "request_sha256",
})
_ALLOWED_INPUT_REF_KEYS = frozenset({
    "kind", "path", "sha256", "identity_hash", "factor_name",
    "period", "table", "horizon_bars", "frequency", "instrument_id",
})
_LSC_COUNT_KEYS = (
    ("long_count_mean", "long_mean"), ("long_count_median", "long_median"), ("long_count_min", "long_min"),
    ("short_count_mean", "short_mean"), ("short_count_median", "short_median"), ("short_count_min", "short_min"),
    ("n_periods", "n_periods"),
)
_LSC_STAT_KEYS = {k1: k2 for k1, k2 in _LSC_COUNT_KEYS if k1 != "n_periods" and "mean" not in k1}


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise GateValidationError(msg)


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


@dataclass(frozen=True)
class GateInputRefV2:
    kind: str
    path: str
    sha256: str | None = None
    identity_hash: str | None = None
    factor_name: str | None = None
    period: int | None = None
    table: str = "factor_analysis_results"
    horizon_bars: int | None = None
    frequency: str | None = None
    instrument_id: str | None = None

    def __post_init__(self) -> None:
        kind = _req_str(self.kind, "inputs.kind")
        _check(kind in SUPPORTED_V2_INPUT_KINDS, f"unsupported input kind: {kind!r}")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "path", _req_str(self.path, "inputs.path"))
        object.__setattr__(self, "sha256", _opt_sha256(self.sha256, "inputs.sha256"))
        if kind == "duckdb_bar_evaluation" or self.identity_hash is not None:
            object.__setattr__(self, "identity_hash", _req_str(self.identity_hash, "inputs.identity_hash"))
        if kind == "duckdb_factor_analysis":
            tbl = _req_str(self.table, "inputs.table")
            _check(bool(_SQL_IDENT_RE.fullmatch(tbl)), f"unsafe DuckDB table identifier: {tbl!r}")
            object.__setattr__(self, "table", tbl)
            object.__setattr__(self, "factor_name", _req_str(self.factor_name, "inputs.factor_name"))
        for attr in ("period", "horizon_bars"):
            if (val := getattr(self, attr)) is not None:
                object.__setattr__(self, attr, _req_int(val, f"inputs.{attr}", minimum=1))
        for attr in ("frequency", "instrument_id"):
            if (val := getattr(self, attr)) is not None:
                object.__setattr__(self, attr, _req_str(val, f"inputs.{attr}"))


@dataclass(frozen=True)
class GateRequestV2:
    schema_version: str
    gate: str
    protocol_version: str
    profile: str
    direction: int | str
    window: GateWindow
    input_ref: GateInputRefV2
    allow_oos: bool = False
    oos_exposure_ref: str | None = None
    request_sha256: str | None = None
    correlation_ref: CorrelationRefV2 | None = None
    oos_exposure_sha256: str | None = None
    _loaded_profile: GateProfile | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _check(
            self.schema_version == GATE_REQUEST_V2_SCHEMA_VERSION,
            f"schema_version must be {GATE_REQUEST_V2_SCHEMA_VERSION!r}",
        )
        _check(
            self.gate == GATE_V2_NAME and self.protocol_version == GATE_V2_PROTOCOL_VERSION,
            "invalid gate/protocol_version",
        )
        object.__setattr__(self, "profile", validate_profile_name(self.profile))
        if isinstance(self.direction, str):
            _check(self.direction == AUTO_DIRECTION, f"direction must be 1, -1, or {AUTO_DIRECTION!r}")
        else:
            d = _req_int(self.direction, "direction")
            _check(d in (-1, 1), f"direction must be 1, -1, or {AUTO_DIRECTION!r}")
            object.__setattr__(self, "direction", d)
        _check(
            isinstance(self.window, GateWindow) and isinstance(self.input_ref, GateInputRefV2),
            "invalid window or input_ref",
        )
        if self.window.period is not None:
            _check(
                self.input_ref.period in (None, self.window.period)
                and self.input_ref.horizon_bars in (None, self.window.period),
                "input period disagrees with window.period",
            )
        _check(isinstance(self.allow_oos, bool), "allow_oos must be a boolean")
        if self.oos_exposure_ref is not None:
            object.__setattr__(self, "oos_exposure_ref", _req_str(self.oos_exposure_ref, "oos_exposure_ref"))
        object.__setattr__(
            self, "oos_exposure_sha256", _opt_sha256(self.oos_exposure_sha256, "oos_exposure_sha256"),
        )
        object.__setattr__(self, "request_sha256", _opt_sha256(self.request_sha256, "request_sha256"))
        _check(
            self.correlation_ref is None or isinstance(self.correlation_ref, CorrelationRefV2),
            "invalid correlation_ref",
        )


@dataclass(frozen=True)
class GateCheckV2Result:
    id: str
    metric: str
    mode: str
    operator: str
    threshold: float | list[float]
    provenance: dict[str, Any]
    segment: str
    horizon: int
    passed: bool
    status: str
    statistic: float | None
    reason: str
    conventions: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GateVerdictV2:
    gate: str
    protocol_version: str
    status: str
    reason: str
    profile_name: str
    profile_sha256: str
    checks: dict[str, GateCheckV2Result]
    advisory_findings: list[dict[str, Any]]
    statistics: dict[str, Any]
    thresholds_applied: dict[str, dict[str, Any]]
    schema_version: str = GATE_VERDICT_V2_SCHEMA_VERSION
    calibration_status: str = "not_applicable"
    is_significance_test: bool = False
    request_sha256: str | None = None
    allow_oos: bool = False
    oos_accessed: bool = False
    oos_exposure_ref: str | None = None
    oos_exposure_sha256: str | None = None
    _bound_summary_dep: tuple[str, str] | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("_bound_summary_dep", None)
        return json_safe(data)


def _validate_oos_guard(req: GateRequestV2, profile: GateProfile) -> None:
    if any(c.segment == "oos" or c.metric == "oos_retention" for c in profile.checks):
        _check(
            req.allow_oos is True and req.oos_exposure_ref is not None,
            "OOS checks require allow_oos=True and non-empty oos_exposure_ref",
        )


def _validate_profile_request_compat(req: GateRequestV2, profile: GateProfile) -> None:
    _validate_oos_guard(req, profile)
    if req.input_ref.period is not None and req.input_ref.horizon_bars is not None:
        _check(req.input_ref.period == req.input_ref.horizon_bars, "inputs.period and horizon_bars disagree")
    fixed_h = (
        req.input_ref.period if req.input_ref.period is not None
        else (req.input_ref.horizon_bars if req.input_ref.horizon_bars is not None else req.window.period)
    )
    if fixed_h is not None:
        bad = [c.id for c in profile.checks if c.horizon != fixed_h]
        _check(not bad, f"profile check(s) {bad} horizon disagrees with fixed input/window horizon={fixed_h}")
    if req.input_ref.kind in ("daily_ic_csv", "daily_ic_json"):
        non_corr_horizons = {c.horizon for c in profile.checks if c.metric != "max_pool_correlation"}
        _check(
            len(non_corr_horizons) <= 1,
            f"single-column {req.input_ref.kind} cannot bind multiple horizons {sorted(non_corr_horizons)}; "
            "use bar_evaluation_summary, duckdb_bar_evaluation, or duckdb_factor_analysis",
        )


def validate_gate_request_v2(
    payload: Mapping[str, Any], *, profiles_dir: Path | None = None, request_sha256: str | None = None,
) -> GateRequestV2:
    """Validate a gate_request.v2 mapping and its referenced gate profile fail-closed."""
    req_map = _req_mapping(payload, "gate request")
    _check(req_map.get("schema_version") == GATE_REQUEST_V2_SCHEMA_VERSION, "invalid schema_version")
    _check(not (_FORBIDDEN_OVERRIDE_KEYS & set(req_map)), "inline threshold overrides are forbidden in gate_request.v2")
    _check(not (extra := sorted(set(req_map) - _ALLOWED_REQUEST_KEYS)), f"unknown gate_request.v2 fields: {extra}")
    _check("direction" in req_map, "direction is required in gate_request.v2")

    raw_win = _req_mapping(req_map.get("window"), "window")
    window = GateWindow(start=raw_win.get("start"), end=raw_win.get("end"), period=raw_win.get("period"))
    inputs = _req_mapping(req_map.get("inputs"), "inputs")
    _check(not (_FORBIDDEN_OVERRIDE_KEYS & set(inputs)), "threshold overrides are forbidden in inputs")
    raw_corr = inputs.get("correlation_ref")
    if "kind" in inputs:
        raw_ref = inputs
    else:
        keys = [k for k in ("daily_ic_ref", "evaluation_ref", "source") if k in inputs]
        non_corr = {k for k in inputs if k != "correlation_ref"}
        _check(len(keys) == 1 and len(non_corr) == 1, "inputs must supply one source reference")
        raw_ref = _req_mapping(inputs[keys[0]], f"inputs.{keys[0]}")
    raw_ref_keys = (set(raw_ref) - {"correlation_ref"}) if raw_ref is inputs else set(raw_ref)
    _check(not (_FORBIDDEN_OVERRIDE_KEYS & raw_ref_keys), "threshold overrides are forbidden in inputs reference")
    _check(
        not (extra_ref := sorted(raw_ref_keys - _ALLOWED_INPUT_REF_KEYS)),
        f"unknown input_ref fields: {extra_ref}",
    )
    correlation_ref = None
    if raw_corr is not None:
        corr_map = _req_mapping(raw_corr, "inputs.correlation_ref")
        _check(
            not (_FORBIDDEN_OVERRIDE_KEYS & set(corr_map)),
            "threshold overrides are forbidden in inputs.correlation_ref",
        )
        correlation_ref = parse_correlation_ref_v2(corr_map)

    kind = _req_str(raw_ref.get("kind"), "inputs.kind")
    fa_p = raw_ref["period"] if raw_ref.get("period") is not None else (
        window.period if kind == "duckdb_factor_analysis" else None
    )
    bar_h = raw_ref["horizon_bars"] if raw_ref.get("horizon_bars") is not None else (
        window.period if kind in ("bar_evaluation_summary", "duckdb_bar_evaluation") else None
    )
    input_ref = GateInputRefV2(
        kind=kind, path=raw_ref.get("path"), sha256=raw_ref.get("sha256"),
        identity_hash=raw_ref.get("identity_hash"), factor_name=raw_ref.get("factor_name"),
        period=fa_p, table=raw_ref["table"] if raw_ref.get("table") is not None else "factor_analysis_results",
        horizon_bars=bar_h, frequency=raw_ref.get("frequency"), instrument_id=raw_ref.get("instrument_id"),
    )
    profile = load_gate_profile(validate_profile_name(req_map.get("profile")), profiles_dir=profiles_dir)
    req = GateRequestV2(
        GATE_REQUEST_V2_SCHEMA_VERSION, req_map.get("gate", GATE_V2_NAME),
        req_map.get("protocol_version", GATE_V2_PROTOCOL_VERSION), profile.profile_name,
        req_map["direction"], window, input_ref, req_map.get("allow_oos", False),
        req_map.get("oos_exposure_ref"),
        request_sha256 if request_sha256 is not None else req_map.get("request_sha256"),
        correlation_ref=correlation_ref,
        oos_exposure_sha256=req_map.get("oos_exposure_sha256"),
        _loaded_profile=profile,
    )
    _validate_profile_request_compat(req, profile)
    return req


@dataclass(frozen=True)
class _SplitBound:
    kind: str  # "date" or "utc"
    date_val: str
    dt_val: datetime | None
    ns_val: int | None = None


def _parse_split_bound(raw: Any) -> _SplitBound | None:
    if isinstance(raw, (bool, np.bool_)):
        return None
    if isinstance(raw, datetime):
        if raw.tzinfo is not None:
            ts_u = pd.Timestamp(raw).tz_convert("UTC")
            return _SplitBound("utc", ts_u.strftime("%Y-%m-%d"), ts_u.to_pydatetime(), int(ts_u.as_unit("ns").value))
        return _SplitBound("date", raw.date().isoformat(), None) if raw.time() == time(0, 0) else None
    if isinstance(raw, date):
        return _SplitBound("date", raw.isoformat(), None)
    if not isinstance(raw, str) or not (s := raw.strip()):
        return None
    if _ISO_DATE_ONLY_RE.fullmatch(s):
        try:
            return _SplitBound("date", date.fromisoformat(s).isoformat(), None)
        except ValueError:
            return None
    if not re.match(r"^\d{4}-\d{2}-\d{2}[T ]", s):
        return None
    try:
        ts = pd.Timestamp(s)
    except (ValueError, OverflowError):
        return None
    if ts.tzinfo is not None:
        ts_u = ts.tz_convert("UTC")
        dt_u = ts_u.floor("us").to_pydatetime()
        return _SplitBound("utc", ts_u.strftime("%Y-%m-%d"), dt_u, int(ts_u.as_unit("ns").value))
    return _SplitBound("date", ts.strftime("%Y-%m-%d"), None) if ts.to_pydatetime().time() == time(0, 0) else None


def _bounds_ordered(te: _SplitBound, os_: _SplitBound) -> bool:
    if te.kind != os_.kind:
        return False
    if te.kind == "utc":
        if te.ns_val is not None and os_.ns_val is not None:
            return te.ns_val < os_.ns_val
        return bool(te.dt_val < os_.dt_val)  # type: ignore[operator]
    return te.date_val < os_.date_val


def _dt_to_utc_ns(dt: datetime) -> int:
    u = dt.astimezone(timezone.utc)
    days = (u.date() - date(1970, 1, 1)).days
    return ((days * 86_400 + u.hour * 3_600 + u.minute * 60 + u.second) * 1_000_000 + u.microsecond) * 1_000


def _bound_ns(b: _SplitBound) -> int | None:
    if b.ns_val is not None:
        return b.ns_val
    return _dt_to_utc_ns(b.dt_val) if b.dt_val is not None else None


def _parse_row_ts_utc(raw: Any) -> int | None:
    b = _parse_split_bound(raw)
    return _bound_ns(b) if (b is not None and b.kind == "utc") else None


def _nonneg_strict_int(val: Any) -> int | None:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        return None
    return int(val) if int(val) >= 0 else None


def _unique_parsed_bound(raws: list[Any]) -> tuple[bool, _SplitBound | None]:
    parsed: list[_SplitBound] = []
    for raw in raws:
        if (b := _parse_split_bound(raw)) is None:
            return False, None
        parsed.append(b)
    if len(set(parsed)) > 1:
        return False, None
    return True, (parsed[0] if parsed else None)


def _check_split_purge(sp_name: str, sp: Mapping[str, Any], horizons: list[Any] | None) -> str | None:
    spc = sp.get("split_purged_count")
    if spc is not None:
        if not isinstance(spc, Mapping) or any(
            not isinstance(k, str) or not k.isdigit() or k.startswith("0") or _nonneg_strict_int(v) is None
            for k, v in spc.items()
        ):
            return "invalid_split_bounds"
        if sp_name == "oos" and any(int(v) != 0 for v in spc.values()):
            return "invalid_split_bounds"
    if horizons is None:
        return None
    row_purge: dict[str, int] = {}
    for hr in horizons:
        if (rp := hr.get("split_purged_count")) is not None:
            if (pv := _nonneg_strict_int(rp)) is None or (sp_name == "oos" and pv != 0):
                return "invalid_split_bounds"
            if (hv := _nonneg_strict_int(hr.get("horizon_bars"))) is None or hv < 1:
                return "invalid_split_bounds"
            row_purge[str(hv)] = row_purge.get(str(hv), 0) + pv
    if isinstance(spc, Mapping):
        for hk, hsum in row_purge.items():
            if hk not in spc or int(spc[hk]) != hsum:
                return "invalid_split_bounds"
    return None


def _summary_split_clocks(
    summary: Mapping[str, Any] | None, *, has_split_hint: bool = False,
) -> tuple[_SplitBound | None, _SplitBound | None, str | None]:
    if summary is None or summary.get("splits") is None:
        return None, None, None
    splits = summary["splits"]
    if not isinstance(splits, Mapping):
        return None, None, "invalid_bar_evaluation_summary"
    has_oos = "oos" in splits or has_split_hint
    if has_oos and "train" not in splits and "is" not in splits:
        return None, None, "invalid_split_bounds"
    te_vals, os_vals = [], []
    for sp_name, sp in splits.items():
        if not isinstance(sp, Mapping):
            return None, None, "invalid_split_bounds"
        if sp_name in ("train", "is", "oos"):
            for field_name, bucket in (("train_end", te_vals), ("oos_start", os_vals)):
                if sp.get(field_name) is not None:
                    bucket.append(sp[field_name])
                elif sp_name in ("train", "oos") and has_oos:
                    return None, None, "invalid_split_bounds"
        horizons = sp.get("horizons")
        if horizons is not None:
            if not isinstance(horizons, list) or any(not isinstance(hr, Mapping) for hr in horizons):
                return None, None, "invalid_bar_evaluation_summary"
            for hr in horizons:
                for gk in ("grid_start_utc", "grid_end_utc"):
                    if hr.get(gk) is not None and _parse_split_bound(hr[gk]) is None:
                        return None, None, "invalid_date_value"
        if (p_err := _check_split_purge(str(sp_name), sp, horizons)) is not None:
            return None, None, p_err
    ok_te, te_b = _unique_parsed_bound(te_vals)
    ok_os, os_b = _unique_parsed_bound(os_vals)
    if not ok_te or not ok_os or (has_oos and (te_b is None or os_b is None)):
        return None, None, "invalid_split_bounds"
    if te_b is not None and os_b is not None and not _bounds_ordered(te_b, os_b):
        return None, None, "invalid_split_bounds"
    return te_b, os_b, None


def _cmp_split_bound(b: _SplitBound, row_date: str, row_ts: int | datetime | None, op: str) -> bool:
    if b.kind == "utc":
        if row_ts is None:
            return False
        row_ns = row_ts if isinstance(row_ts, int) else _dt_to_utc_ns(row_ts)
        b_ns = _bound_ns(b)
        assert b_ns is not None
        return {"<=": row_ns <= b_ns, "<": row_ns < b_ns, ">=": row_ns >= b_ns, ">": row_ns > b_ns}[op]
    return {"<=": row_date <= b.date_val, "<": row_date < b.date_val,
            ">=": row_date >= b.date_val, ">": row_date > b.date_val}[op]


def _row_matches_split(
    row_date: str, row_ts: int | datetime | None, seg: str, te: _SplitBound | None, os_: _SplitBound | None,
) -> bool:
    if seg in ("is", "train"):
        return (te is None or _cmp_split_bound(te, row_date, row_ts, "<=")) and (
            os_ is None or _cmp_split_bound(os_, row_date, row_ts, "<")
        )
    if seg == "oos":
        return (os_ is None or _cmp_split_bound(os_, row_date, row_ts, ">=")) and (
            te is None or _cmp_split_bound(te, row_date, row_ts, ">")
        )
    return True


def _bound_upper_for_train(b: _SplitBound, is_oos: bool) -> str:
    if not is_oos:
        return b.date_val
    b_ns = _bound_ns(b)
    if b.kind == "date" or (b_ns is not None and b_ns % 86_400_000_000_000 == 0):
        return (date.fromisoformat(b.date_val) - timedelta(days=1)).isoformat()
    return b.date_val


def _bound_lower_for_oos(b: _SplitBound, is_train: bool) -> str:
    if not is_train:
        return b.date_val
    if b.kind == "date":
        return (date.fromisoformat(b.date_val) + timedelta(days=1)).isoformat()
    return b.date_val


@dataclass
class _EvidenceStore:
    ref: GateInputRefV2
    window: GateWindow
    source_sha256: str | None
    base_dir: str | Path | None = None
    blocked_reason: str | None = None
    blocked_detail: str | None = None
    summary: dict[str, Any] | None = None
    frozen_bytes: bytes | None = None
    te_bound: _SplitBound | None = None
    os_bound: _SplitBound | None = None
    has_split_hint: bool = False
    bound_summary_dep: tuple[str, str] | None = None
    ic_cache: dict[tuple[int, str, str], DailyICEvidence] = field(default_factory=dict)
    verified_train_ic_cache: dict[tuple[int, str, str], DailyICEvidence | None] = field(default_factory=dict)
    corr_cache: dict[tuple[str, str, str], PoolCorrelationResult] = field(default_factory=dict)

    def _seg_window(self, segment: str) -> GateWindow | None:
        if self.summary is None or segment in ("full", "window"):
            return self.window
        start, end = self.window.start, self.window.end
        if segment in ("is", "train"):
            if self.te_bound is not None:
                end = min(end, _bound_upper_for_train(self.te_bound, False))
            if self.os_bound is not None:
                end = min(end, _bound_upper_for_train(self.os_bound, True))
        elif segment == "oos":
            if self.os_bound is not None:
                start = max(start, _bound_lower_for_oos(self.os_bound, False))
            if self.te_bound is not None:
                start = max(start, _bound_lower_for_oos(self.te_bound, True))
        return GateWindow(start, end, self.window.period) if start <= end else None

    def _summary_for_segment(self, segment: str) -> dict[str, Any]:
        assert self.summary is not None
        if segment not in ("is", "train", "oos") or (self.te_bound is None and self.os_bound is None):
            return self.summary
        filtered: list[Any] = []
        for row in self.summary.get("cross_sections") or ():
            if not isinstance(row, Mapping):
                filtered.append(row)
                continue
            r_date = _parse_row_date(row.get("signal_timestamp"))
            r_ts = _parse_row_ts_utc(row.get("signal_timestamp"))
            if r_date is None or _row_matches_split(r_date, r_ts, segment, self.te_bound, self.os_bound):
                filtered.append(row)
        return {**self.summary, "cross_sections": filtered}

    def _load_frozen_tabular(self, win: GateWindow) -> DailyICEvidence:
        sha = self.source_sha256 or ""
        try:
            text = (self.frozen_bytes or b"").decode("utf-8")
            if self.ref.kind == "daily_ic_csv":
                reader = csv.DictReader(io.StringIO(text, newline=""), restval=_MISSING_FIELD)
                if not reader.fieldnames or not {"date", "ic"}.issubset(reader.fieldnames):
                    return _blocked("missing_required_columns", "CSV requires 'date' and 'ic' columns",
                                    source_sha256=sha)
                return _load_tabular_rows(reader, date_key="date", ic_key="ic", window=win, source_sha256=sha)
            payload = json.loads(text)
            records = payload.get("rows", payload.get("daily_ic")) if isinstance(payload, Mapping) else payload
            if not isinstance(records, list):
                return _blocked("invalid_daily_ic_json", "expected a list of {date, ic} records", source_sha256=sha)
            return _load_tabular_rows(records, date_key="date", ic_key="ic", window=win, source_sha256=sha)
        except (UnicodeDecodeError, csv.Error, json.JSONDecodeError, ValueError, OverflowError, TypeError) as exc:
            return _blocked("evidence_read_error", f"{type(exc).__name__}: {exc}", source_sha256=sha)

    def get_ic(self, horizon: int, *, segment: str = "is") -> DailyICEvidence:
        win = self._seg_window(segment)
        if win is None:
            return DailyICEvidence((), np.empty(0, dtype=np.float64), 0, 0, 0, self.source_sha256)
        scoped = self.ref.kind in ("bar_evaluation_summary", "duckdb_bar_evaluation", "duckdb_factor_analysis")
        eff_h = horizon if scoped else 0
        seg_key = segment if (self.te_bound is not None or self.os_bound is not None) else ""
        key = (eff_h, f"{win.start}..{win.end}", seg_key)
        if key not in self.ic_cache:
            if self.blocked_reason is not None:
                ev = _blocked(self.blocked_reason, self.blocked_detail, source_sha256=self.source_sha256)
            elif self.summary is not None:
                ref = DailyICRef("bar_evaluation_summary", self.ref.path, self.ref.sha256,
                                 horizon_bars=horizon, frequency=self.ref.frequency)
                ev = _load_bar_evidence(self._summary_for_segment(segment), ref, win, self.source_sha256 or "")
            elif self.frozen_bytes is not None:
                ev = self._load_frozen_tabular(win)
            else:
                expected_sha = self.ref.sha256 or self.source_sha256
                fa_kw = ({"factor_name": self.ref.factor_name, "period": horizon,
                          "table": self.ref.table} if self.ref.kind == "duckdb_factor_analysis" else {})
                ref = DailyICRef(kind=self.ref.kind, path=self.ref.path, sha256=expected_sha, **fa_kw)
                ev = load_daily_ic_evidence(ref, win, base_dir=self.base_dir)
            self.ic_cache[key] = ev
        return self.ic_cache[key]

    def get_verified_train_ic(
        self, horizon: int, eff_win: GateWindow | None,
    ) -> DailyICEvidence | None:
        if eff_win is None or self.summary is None or not self.summary.get("cross_sections"):
            return None
        key = (horizon, eff_win.start, eff_win.end)
        if key not in self.verified_train_ic_cache:
            if self.blocked_reason is not None:
                self.verified_train_ic_cache[key] = _blocked(
                    self.blocked_reason, self.blocked_detail, source_sha256=self.source_sha256,
                )
            else:
                self.verified_train_ic_cache[key] = _load_verified_train_ic(self, horizon, eff_win)
        return self.verified_train_ic_cache[key]

    def get_verified_narrow_train_ic(
        self, horizon: int, eff_win: GateWindow | None, cov_err: str | None,
    ) -> DailyICEvidence | None:
        if cov_err != "split_extends_beyond_window":
            return None
        return self.get_verified_train_ic(horizon, eff_win)


def _blk_store(
    ref: GateInputRefV2, win: GateWindow, sha: str | None, base: str | Path | None, reason: str, detail: str,
    *, bound_summary_dep: tuple[str, str] | None = None,
) -> _EvidenceStore:
    return _EvidenceStore(ref, win, sha, base, reason, detail, bound_summary_dep=bound_summary_dep)


def _init_summary_store(
    ref: GateInputRefV2, window: GateWindow, sha: str, base_dir: str | Path | None,
    summary: dict[str, Any], *, has_split_hint: bool = False,
    bound_summary_dep: tuple[str, str] | None = None,
) -> _EvidenceStore:
    te_b, os_b, err = _summary_split_clocks(summary, has_split_hint=has_split_hint)
    if err is not None:
        return _blk_store(
            ref, window, sha, base_dir, err, "malformed or missing split boundaries",
            bound_summary_dep=bound_summary_dep,
        )
    return _EvidenceStore(
        ref, window, sha, base_dir, summary=summary, te_bound=te_b, os_bound=os_b,
        has_split_hint=has_split_hint, bound_summary_dep=bound_summary_dep,
    )


def resolve_bound_duckdb_summary_paths(
    raw_sum_path: Any, db_resolved: Path, base_dir: str | Path | None = None,
) -> list[Path]:
    if not isinstance(raw_sum_path, str):
        return []
    if "\x00" in raw_sum_path:
        raise ValueError("bound summary_path must not contain NUL bytes")
    if not (sp_text := raw_sum_path.strip()):
        return []
    sp = Path(sp_text).expanduser()
    cands = [sp] if sp.is_absolute() else [db_resolved.parent / sp]
    if not sp.is_absolute() and base_dir is not None:
        cands.append(Path(base_dir) / sp)
    out: list[Path] = []
    for c in cands:
        res = c.resolve()
        if res not in out:
            out.append(res)
    return out


def discover_duckdb_bar_bound_summary_paths(
    db_resolved: Path, db_joined: Path, identity_hash: Any, base_dir: str | Path | None = None,
) -> list[Path]:
    if not db_resolved.exists():
        return []
    if not db_resolved.is_file():
        raise ValueError(f"DuckDB path is not a regular file: {db_resolved}")
    if not isinstance(identity_hash, str) or not identity_hash.strip() or "\x00" in identity_hash:
        raise ValueError("DuckDB identity_hash must be a non-empty string without NUL bytes")
    if (wal := _find_nonempty_wal(db_joined, db_resolved)) is not None:
        raise ValueError(f"cannot confirm DuckDB bound summary while WAL is present: {wal}")
    conn = None
    try:
        conn = connect_read_only_with_retry(db_resolved, allow_labels=True)
        row = conn.execute(
            "SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash = ?",
            [identity_hash.strip()],
        ).fetchone()
    except (duckdb.Error, OSError, RuntimeError) as exc:
        raise RuntimeError(f"cannot confirm DuckDB bound summary: {type(exc).__name__}: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()
    return resolve_bound_duckdb_summary_paths(row[0], db_resolved, base_dir) if row else []


def _load_bound_duckdb_summary_config(
    raw_sum_path: Any, raw_sum_sha: Any, db_resolved: Path, base_dir: str | Path | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None, str | None, str | None, str | None]:
    if not isinstance(raw_sum_sha, str) or not _SHA256_RE.fullmatch(raw_sum_sha):
        return None, None, None, None, "missing_bound_summary", "bound summary_sha256 is missing or invalid"
    try:
        candidates = resolve_bound_duckdb_summary_paths(raw_sum_path, db_resolved, base_dir)
    except ValueError as exc:
        return None, None, None, None, "invalid_bar_evaluation_summary", str(exc)
    if not candidates:
        return None, None, None, None, "missing_bound_summary", "bound summary_path is missing or invalid"
    target = next((c for c in candidates if c.is_file()), None)
    if target is None:
        return None, None, None, None, "missing_bound_summary", f"bound summary.json not found: {raw_sum_path}"
    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        return None, None, None, None, "missing_bound_summary", f"{type(exc).__name__}: {exc}"
    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    if got_sha != raw_sum_sha:
        return None, None, str(target), got_sha, "evidence_sha256_mismatch", f"bound summary.json expected {raw_sum_sha}, got {got_sha}"
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, None, str(target), got_sha, "invalid_bar_evaluation_summary", f"{type(exc).__name__}: {exc}"
    if not isinstance(parsed, Mapping):
        return None, None, str(target), got_sha, "invalid_bar_evaluation_summary", "bound summary.json must be an object"
    cfg = parsed.get("config")
    if cfg is not None and not isinstance(cfg, Mapping):
        return None, None, str(target), got_sha, "invalid_bar_evaluation_summary", "bound summary.json config must be an object"
    cal = parsed.get("calendar_identity")
    bound_cal = dict(cal) if isinstance(cal, Mapping) else None
    return (dict(cfg) if isinstance(cfg, Mapping) else {}), bound_cal, str(target), got_sha, None, None


def _load_duckdb_bar_summary(
    resolved: Path, joined: Path, ref: GateInputRefV2, window: GateWindow, sha: str, base_dir: str | Path | None,
) -> _EvidenceStore:
    if (wal := _find_nonempty_wal(joined, resolved)) is not None:
        return _blk_store(ref, window, sha, base_dir, "evidence_wal_present", f"non-empty DuckDB WAL: {wal}")
    try:
        detail = query_bar_evaluation_detail(resolved, ref.identity_hash or "")
    except LookupError as exc:
        return _blk_store(ref, window, sha, base_dir, "evidence_identity_not_found", str(exc))
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, OverflowError, duckdb.Error) as exc:
        return _blk_store(ref, window, sha, base_dir, "evidence_read_error", f"{type(exc).__name__}: {exc}")
    if _file_sha256(resolved) != sha or _find_nonempty_wal(joined, resolved) is not None:
        return _blk_store(ref, window, sha, base_dir, "evidence_modified_during_read",
                          "DuckDB evidence changed or WAL appeared during read")
    run = detail["run"]
    raw_sc = run.get("split_config_json")
    if isinstance(raw_sc, str):
        try:
            raw_sc = json.loads(raw_sc)
        except (ValueError, TypeError):
            return _blk_store(ref, window, sha, base_dir, "invalid_split_bounds", "invalid split_config_json")
    splits: dict[str, dict[str, Any]] = {}
    if isinstance(raw_sc, Mapping):
        for sp_name, meta in raw_sc.items():
            if not isinstance(meta, Mapping):
                return _blk_store(ref, window, sha, base_dir, "invalid_split_bounds", "invalid split_config_json")
            splits[str(sp_name)] = {**dict(meta), "horizons": []}
    for sp in detail["split_metrics"]:
        if isinstance(sp.get("metrics_json"), Mapping):
            sp_entry = splits.setdefault(sp["split"], {"horizons": []})
            hrow = dict(sp["metrics_json"])
            if "horizon_bars" not in hrow and sp.get("horizon_bars") is not None:
                hrow["horizon_bars"] = sp["horizon_bars"]
            if "split_purged_count" not in hrow and sp.get("split_purged_count") is not None:
                hrow["split_purged_count"] = sp["split_purged_count"]
            sp_entry.setdefault("horizons", []).append(hrow)
    pms = [
        {**pm, "yearly": pm.get("yearly_json") or [],
         "long_short_count": {k2: pm.get(k1) for k1, k2 in _LSC_COUNT_KEYS}}
        for pm in detail["portfolio_metrics"]
    ]
    bound_cfg, bound_cal, bound_path, bound_sha, cfg_err, cfg_det = _load_bound_duckdb_summary_config(
        run.get("summary_path"), run.get("summary_sha256"), resolved, base_dir,
    )
    dep = (bound_path, bound_sha) if (bound_path is not None and bound_sha is not None) else None
    if cfg_err is not None and cfg_err != "missing_bound_summary":
        return _blk_store(ref, window, sha, base_dir, cfg_err, cfg_det or cfg_err, bound_summary_dep=dep)
    freqs = run.get("frequencies") or []
    cal_keys = ("calendar_id", "calendar_hash", "view", "boundary_policy", "bucket_strategy")
    cal_identity = {k: run.get(k) for k in cal_keys}
    if bound_cal is not None:
        cal_identity = {**bound_cal, **{k: v for k, v in cal_identity.items() if v is not None}}
    summary: dict[str, Any] = {
        "result_schema_version": run.get("result_schema_version") or "bar_evaluation.v2",
        "analysis_mode": run.get("analysis_mode"), "frequency": freqs[0] if len(freqs) == 1 else "bar",
        "calendar_identity": cal_identity,
        "data_identity": run.get("data_identity") or {}, "cross_sections": detail["cross_sections"],
        "ic_by_horizon": detail["ic_by_horizon"], "quantile_stats": detail["quantile_stats"],
        "splits": splits, "portfolio_metrics": pms,
    }
    if bound_cfg is not None:
        summary["config"] = bound_cfg
    elif cfg_err == "missing_bound_summary":
        summary["_config_unavailable"] = True
    return _init_summary_store(
        ref, window, sha, base_dir, summary, has_split_hint=bool(run.get("has_split")), bound_summary_dep=dep,
    )


def _load_evidence_store(req: GateRequestV2, base_dir: str | Path | None) -> _EvidenceStore:
    ref = req.input_ref
    try:
        raw_path = Path(ref.path).expanduser()
        joined = (Path(base_dir) / raw_path) if (not raw_path.is_absolute() and base_dir is not None) else raw_path
        resolved = joined.resolve(strict=True)
        if not resolved.is_file():
            return _blk_store(ref, req.window, None, base_dir, "evidence_file_not_found", str(resolved))
        if ref.kind in ("duckdb_bar_evaluation", "duckdb_factor_analysis"):
            if (wal := _find_nonempty_wal(joined, resolved)) is not None:
                return _blk_store(ref, req.window, None, base_dir, "evidence_wal_present",
                                  f"non-empty DuckDB WAL: {wal}")
            sha = _file_sha256(resolved)
        else:
            raw_bytes = resolved.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
    except FileNotFoundError:
        return _blk_store(ref, req.window, None, base_dir, "evidence_file_not_found", str(joined.resolve()))
    except (OSError, RuntimeError, ValueError) as exc:
        return _blk_store(ref, req.window, None, base_dir, "evidence_read_error", f"{type(exc).__name__}: {exc}")

    if ref.sha256 is not None and sha != ref.sha256:
        return _blk_store(ref, req.window, sha, base_dir, "evidence_sha256_mismatch",
                          f"expected {ref.sha256}, got {sha}")
    if ref.kind == "duckdb_factor_analysis":
        return _EvidenceStore(ref, req.window, sha, base_dir)
    if ref.kind in ("daily_ic_csv", "daily_ic_json"):
        store = _EvidenceStore(ref, req.window, sha, base_dir, frozen_bytes=raw_bytes)
        ev = store.get_ic(req.window.period or 1)
        if ev.blocked_reason is not None:
            store.blocked_reason, store.blocked_detail = ev.blocked_reason, ev.blocked_detail
        return store
    if ref.kind == "duckdb_bar_evaluation":
        return _load_duckdb_bar_summary(resolved, joined, ref, req.window, sha, base_dir)
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return _blk_store(ref, req.window, sha, base_dir, "evidence_read_error", f"{type(exc).__name__}: {exc}")
    if not (isinstance(payload, Mapping) and payload.get("result_schema_version") == "bar_evaluation.v2"
            and isinstance(payload.get("cross_sections"), list)):
        return _blk_store(ref, req.window, sha, base_dir, "invalid_bar_evaluation_summary",
                          "expected bar_evaluation.v2 summary.json with cross_sections list")
    return _init_summary_store(ref, req.window, sha, base_dir, dict(payload))


def _resolve_split_name(summary: Mapping[str, Any], seg: str) -> str | None:
    if seg == "window":
        return None
    splits = summary.get("splits") if isinstance(summary.get("splits"), Mapping) else {}
    if seg in ("train", "oos"):
        return seg if seg in splits else None
    if seg == "full":
        return "full" if ("full" in splits or not splits) else None
    for cand in ("is", "train"):
        if cand in splits:
            return cand
    return "full" if ("full" in splits or not splits) and "oos" not in splits else None


def _match_rows(rows: list[Any], *, horizon: int | None, ref: GateInputRefV2) -> list[Mapping[str, Any]]:
    return [
        r for r in rows
        if isinstance(r, Mapping)
        and (horizon is None or r.get("horizon_bars") == horizon)
        and (ref.frequency is None or r.get("frequency") == ref.frequency)
        and (ref.instrument_id is None or r.get("instrument_id") == ref.instrument_id)
    ]


def _select_split_horizon(
    summary: Mapping[str, Any], split_name: str | None, horizon: int, ref: GateInputRefV2,
) -> Mapping[str, Any] | None:
    splits = summary.get("splits")
    if split_name is None or not isinstance(splits, Mapping) or split_name not in splits:
        return None
    rows = _match_rows((splits[split_name] or {}).get("horizons") or [], horizon=horizon, ref=ref)
    return rows[0] if len(rows) == 1 else None


def _check_cs_split_ts(
    d: str, ts_utc: int | datetime | None, gran: Any, split_name: str,
    te_b: _SplitBound | None, os_b: _SplitBound | None,
) -> str | None:
    if (te_b is not None and te_b.kind == "utc") or (os_b is not None and os_b.kind == "utc"):
        if gran == "daily_mean" or ts_utc is None:
            if split_name in ("train", "is") and (
                (te_b is not None and d > te_b.date_val) or (os_b is not None and d > os_b.date_val)
            ):
                return "split_extends_beyond_window"
            if split_name == "oos" and (
                (os_b is not None and d < os_b.date_val) or (te_b is not None and d < te_b.date_val)
            ):
                return "split_extends_beyond_window"
            if (te_b is not None and d == te_b.date_val) or (os_b is not None and d == os_b.date_val):
                return "split_coverage_unverified"
            return None
    return None if _row_matches_split(d, ts_utc, split_name, te_b, os_b) else "split_extends_beyond_window"


def _verify_pm_coverage(
    pm_row: Mapping[str, Any] | None, eff_win: GateWindow, *, split_name: str | None = None,
    te_bound: _SplitBound | None = None, os_bound: _SplitBound | None = None,
) -> tuple[bool, str | None, bool]:
    if pm_row is None:
        return True, None, False
    has_cs_series = False
    cs_raw = pm_row.get("count_series")
    if cs_raw is None:
        cs_raw = pm_row.get("count_series_json")
    if isinstance(cs_raw, str):
        try:
            cs_raw = json.loads(cs_raw)
        except (ValueError, TypeError):
            return False, "__blocked__:invalid_portfolio_metrics", False
    if cs_raw is not None:
        if not isinstance(cs_raw, Mapping) or not isinstance((ts_list := cs_raw.get("timestamps")), list):
            return False, "__blocked__:invalid_portfolio_metrics", False
        if (gran := cs_raw.get("granularity")) is not None and gran not in ("period", "daily_mean"):
            return False, "__blocked__:invalid_portfolio_metrics", False
        if not ts_list:
            return False, "split_coverage_unverified", False
        check_sp = split_name in ("train", "is", "oos") and (te_bound is not None or os_bound is not None)
        for ts in ts_list:
            if (d := _parse_row_date(ts)) is None:
                return False, "__blocked__:invalid_portfolio_metrics", False
            if not (eff_win.start <= d <= eff_win.end):
                return False, "split_extends_beyond_window", False
            if check_sp:
                assert split_name is not None
                if (sp_err := _check_cs_split_ts(d, _parse_row_ts_utc(ts), gran, split_name, te_bound, os_bound)):
                    return False, sp_err, False
        has_cs_series = True
    yearly = pm_row.get("yearly")
    if yearly is not None:
        if not isinstance(yearly, list):
            return False, "__blocked__:invalid_portfolio_metrics", False
        y0, y1 = int(eff_win.start[:4]), int(eff_win.end[:4])
        for y in yearly:
            if not isinstance(y, Mapping) or "year" not in y:
                return False, "__blocked__:invalid_portfolio_metrics", False
            yr = y["year"]
            if isinstance(yr, (bool, np.bool_)) or not isinstance(yr, (int, np.integer)) or int(yr) < 1:
                return False, "__blocked__:invalid_portfolio_metrics", False
            if not (y0 <= int(yr) <= y1):
                return False, "split_extends_beyond_window", False
    return True, None, has_cs_series


def _verify_split_coverage(
    summary: Mapping[str, Any] | None, split_name: str | None, eff_win: GateWindow | None,
    horizon: int, ref: GateInputRefV2, *, pm_row: Mapping[str, Any] | None = None,
    te_bound: _SplitBound | None = None, os_bound: _SplitBound | None = None,
) -> tuple[bool, str | None]:
    if eff_win is None:
        return False, "empty_segment_window"
    if summary is None or split_name is None:
        return False, "split_coverage_unverified"
    splits = summary.get("splits") if isinstance(summary.get("splits"), Mapping) else {}
    if split_name == "full" and not splits:
        cfg = summary.get("config")
        cs_d, ce_d = None, None
        if cfg is not None:
            if not isinstance(cfg, Mapping):
                return False, "__blocked__:invalid_bar_evaluation_summary"
            if (raw_s := cfg.get("start_date")) is not None:
                if (cs_d := _parse_row_date(raw_s)) is None:
                    return False, "__blocked__:invalid_date_value"
                if not (eff_win.start <= cs_d <= eff_win.end):
                    return False, "split_extends_beyond_window"
            if (raw_e := cfg.get("end_date")) is not None:
                if (ce_d := _parse_row_date(raw_e)) is None:
                    return False, "__blocked__:invalid_date_value"
                if not (eff_win.start <= ce_d <= eff_win.end):
                    return False, "split_extends_beyond_window"
            if (cs_d is None) != (ce_d is None):
                return False, "split_coverage_unverified"
            if cs_d is not None and ce_d is not None and cs_d > ce_d:
                return False, "split_extends_beyond_window"
        cs_rows = _match_rows(list(summary.get("cross_sections") or ()), horizon=horizon, ref=ref)
        if not cs_rows:
            return False, "split_coverage_unverified"
        for r in cs_rows:
            if (d := _parse_row_date(r.get("signal_timestamp"))) is None:
                return False, "__blocked__:invalid_date_value"
            if not (eff_win.start <= d <= eff_win.end):
                return False, "split_extends_beyond_window"
        ok_pm, err_pm, has_cs_series = _verify_pm_coverage(pm_row, eff_win, split_name="full")
        if not ok_pm:
            return False, err_pm
        if not ((cs_d is not None and ce_d is not None) or has_cs_series):
            return False, "split_coverage_unverified"
        return True, None

    sp_obj = splits.get(split_name)
    if not isinstance(sp_obj, Mapping):
        return False, "split_coverage_unverified"
    te_b, os_b, err_s = _summary_split_clocks(summary)
    if err_s is not None:
        return False, f"__blocked__:{err_s}"
    te_b = te_b or te_bound
    os_b = os_b or os_bound
    ok_pm, err_pm, _ = _verify_pm_coverage(pm_row, eff_win, split_name=split_name, te_bound=te_b, os_bound=os_b)
    if err_pm is not None and err_pm.startswith("__blocked__:"):
        return False, err_pm
    if split_name in ("train", "is") and (te_b is None or _bound_upper_for_train(te_b, False) > eff_win.end):
        return False, ("split_extends_beyond_window" if te_b else "split_coverage_unverified")
    if split_name == "oos" and (os_b is None or not (eff_win.start <= os_b.date_val <= eff_win.end)):
        return False, ("split_extends_beyond_window" if os_b else "split_coverage_unverified")
    hrow = _select_split_horizon(summary, split_name, horizon, ref)
    if hrow is None:
        return False, "split_coverage_unverified"
    raw_gs, raw_ge = hrow.get("grid_start_utc"), hrow.get("grid_end_utc")
    gs_b = _parse_split_bound(raw_gs) if raw_gs is not None else None
    ge_b = _parse_split_bound(raw_ge) if raw_ge is not None else None
    if (raw_gs is not None and gs_b is None) or (raw_ge is not None and ge_b is None):
        return False, "__blocked__:invalid_date_value"
    if gs_b is None or ge_b is None:
        return False, "split_coverage_unverified"
    if (
        gs_b.date_val < eff_win.start or ge_b.date_val > eff_win.end or gs_b.date_val > ge_b.date_val
        or (gs_b.kind == "utc" and ge_b.kind == "utc" and (_bound_ns(gs_b) or 0) > (_bound_ns(ge_b) or 0))
        or (split_name in ("train", "is") and not _row_matches_split(
            ge_b.date_val, _bound_ns(ge_b), "train", te_b, os_b,
        ))
        or (split_name == "oos" and not _row_matches_split(gs_b.date_val, _bound_ns(gs_b), "oos", te_b, os_b))
    ):
        return False, "split_extends_beyond_window"
    for r in _match_rows(list(summary.get("cross_sections") or ()), horizon=horizon, ref=ref):
        d, ts = _parse_row_date(r.get("signal_timestamp")), _parse_row_ts_utc(r.get("signal_timestamp"))
        if d is None:
            return False, "__blocked__:invalid_date_value"
        if _row_matches_split(d, ts, split_name, te_b, os_b) and not (eff_win.start <= d <= eff_win.end):
            return False, "split_extends_beyond_window"
    return (True, None) if ok_pm else (False, err_pm)


def _cov(
    store: _EvidenceStore, sp: str | None, eff_win: GateWindow | None, horizon: int, ref: GateInputRefV2,
    pm_row: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    return _verify_split_coverage(
        store.summary, sp, eff_win, horizon, ref, pm_row=pm_row, te_bound=store.te_bound, os_bound=store.os_bound,
    )


def _purge_reason(p_count: int | None, cov_err: str | None) -> str:
    return (
        "purged_train_series_unavailable" if (p_count is not None and p_count > 0)
        else (cov_err or "split_coverage_unverified")
    )


def _verified_calendar_context(
    summary: Mapping[str, Any],
) -> tuple[list[Any], str, str | None] | None:
    cal_id = summary.get("calendar_identity")
    if not isinstance(cal_id, Mapping) or (view := cal_id.get("view")) not in ("ETH", "RTH"):
        return None
    from backtest_and_analysis.bar_evaluation.grid_validation import BarEvaluationIntegrityError, matching_calendars

    try:
        calendars = matching_calendars({
            **summary,
            "data_identity": summary["data_identity"] if isinstance(summary.get("data_identity"), Mapping) else {},
        })
    except (BarEvaluationIntegrityError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if not calendars:
        return None
    cals = list({id(cal): cal for cal in calendars.values()}.values())
    cfg = summary.get("config") if isinstance(summary.get("config"), Mapping) else {}
    cont = cfg.get("continuous_futures") if isinstance(cfg.get("continuous_futures"), Mapping) else {}
    strategy = cal_id.get("bucket_strategy")
    if strategy is None:
        strategy = cfg.get("bucket_strategy", cont.get("bucket_strategy"))
    return cals, view, strategy


def _verified_bar_schedule_map(
    summary: Mapping[str, Any], rows: list[Mapping[str, Any]],
    *, _ctx: tuple[list[Any], str, str | None] | None = None,
) -> tuple[dict[tuple[str, int], int], dict[tuple[str, int], str]] | None:
    """Reconstruct verified (frequency, signal_timestamp_ns) -> available_at_ns and daily session_date."""
    ctx = _ctx if _ctx is not None else _verified_calendar_context(summary)
    if ctx is None:
        return None
    cals, view, strategy = ctx
    from backtest_and_analysis.time_series.labels import scheduled_bar_grid
    from utils.time_axis import BarSchedule, Frequency

    by_freq: dict[str, list[int]] = {}
    for row in rows:
        freq, ts_ns = row.get("frequency"), _parse_row_ts_utc(row.get("signal_timestamp"))
        if not isinstance(freq, str) or not freq.strip() or ts_ns is None:
            return None
        by_freq.setdefault(freq.strip(), []).append(ts_ns)

    avail_map: dict[tuple[str, int], int] = {}
    session_map: dict[tuple[str, int], str] = {}
    for freq, ts_list in by_freq.items():
        try:
            parsed = Frequency.parse(freq)
        except ValueError:
            return None
        uniq_ns = sorted(set(ts_list))
        starts = pd.to_datetime(uniq_ns, unit="ns", utc=True)
        resolved_ends: np.ndarray | None = None
        resolved_days: list[str] | None = None
        for cal in cals:
            try:
                if parsed.kind not in ("session", "week"):
                    if cal.is_domestic_futures and strategy is None:
                        return None
                    grid, ends, _ = scheduled_bar_grid(cal, freq, starts[0], starts[-1], view, strategy)
                    pos = grid.get_indexer(starts)
                    if (pos < 0).any():
                        return None
                    cal_ends = ends.take(pos).as_unit("ns").asi8
                    cal_days: list[str] | None = None
                else:
                    sched = BarSchedule(
                        cal, parsed, view=view,
                        bucket_strategy=strategy or ("session" if parsed.kind == "session" else None),
                    )
                    first_d = starts[0].tz_convert(cal.timezone).tz_localize(None).normalize()
                    last_d = starts[-1].tz_convert(cal.timezone).tz_localize(None).normalize()
                    pad = pd.Timedelta(days=7 if parsed.kind == "week" else 1)
                    dates = cal.sessions(max(first_d - pad, cal.start), min(last_d + pad, cal.end))
                    opening, sessions, availability = [], [], []
                    for day in dates:
                        sess = cal.session_on(day.strftime("%Y-%m-%d"), view)
                        slots = sched.for_session(sess) if sess is not None else None
                        if slots is not None and not slots.empty:
                            opening.append(slots.start_utc.iloc[0])
                            sessions.append(sess)
                            availability.append(slots.end_utc.iloc[0])
                    sched_ends = pd.DatetimeIndex(availability, tz="UTC")
                    anchors = pd.DatetimeIndex([cal._session_anchor(s) for s in sessions], tz="UTC")
                    cal_ends = None
                    cal_days = None
                    for cand in (pd.DatetimeIndex(opening, tz="UTC"), sched_ends, anchors):
                        pos = cand.get_indexer(starts)
                        if (pos >= 0).all():
                            cal_ends = sched_ends.take(pos).as_unit("ns").asi8
                            if parsed.kind == "session":
                                cal_days = [sessions[int(idx)].session_date for idx in pos]
                            break
                    if cal_ends is None:
                        return None
            except (ValueError, RuntimeError, KeyError, TypeError):
                return None
            if resolved_ends is None:
                resolved_ends = cal_ends
                resolved_days = cal_days
            elif not np.array_equal(resolved_ends, cal_ends) or resolved_days != cal_days:
                return None
        if resolved_ends is None:
            return None
        for idx, (ts_ns, end_ns) in enumerate(zip(uniq_ns, resolved_ends.tolist(), strict=True)):
            avail_map[(freq, ts_ns)] = int(end_ns)
            if resolved_days is not None:
                session_map[(freq, ts_ns)] = resolved_days[idx]
    return avail_map, session_map


def _verified_bar_availability_map(
    summary: Mapping[str, Any], rows: list[Mapping[str, Any]],
    *, _ctx: tuple[list[Any], str, str | None] | None = None,
) -> dict[tuple[str, int], int] | None:
    """Reconstruct verified (frequency, signal_timestamp_ns) -> available_at_ns from calendar_identity."""
    sched = _verified_bar_schedule_map(summary, rows, _ctx=_ctx)
    return sched[0] if sched is not None else None


def _build_verified_daily_train_evidence(
    store: _EvidenceStore, horizon: int, eff_win: GateWindow,
    cals: list[Any], view: str, strategy: str | None,
    kept_rows: list[Mapping[str, Any]], session_map: dict[tuple[str, int], str],
) -> DailyICEvidence:
    """Build daily train DailyICEvidence using verified bar session ownership and split grid bounds."""
    from utils.time_axis import BarSchedule, Frequency

    assert store.summary is not None
    sha = store.source_sha256 or ""
    base = _load_tabular_rows(
        kept_rows, date_key="signal_timestamp", ic_key="spearman_ic", window=eff_win,
        source_sha256=sha, unique_by="bar_timestamp", width_keys=_WIDTH_KEYS_BAR, filter_window=False,
    )
    if base.blocked_reason is not None or not kept_rows:
        return base
    top_freq = store.summary.get("frequency")
    if isinstance(top_freq, str) and top_freq.strip() not in ("", "bar") and not _is_daily_session_freq(top_freq.strip()):
        return replace(
            base,
            daily_grid_issue=f"frequency: bar_evaluation_summary frequency {top_freq.strip()!r} is not daily ('1d'/'daily')",
        )
    obs: dict[str, tuple[float, int | None]] = {}
    for row in kept_rows:
        freq = str(row["frequency"]).strip()
        ts_ns = _parse_row_ts_utc(row["signal_timestamp"])
        assert ts_ns is not None
        sday = session_map[(freq, ts_ns)]
        if sday in obs:
            return replace(base, daily_grid_issue=f"frequency: multiple bar observations map to trading session {sday}")
        obs[sday] = (_parse_ic(row["spearman_ic"])[1], _extract_row_width(row, _WIDTH_KEYS_BAR)[2])

    cfg = store.summary.get("config") if isinstance(store.summary.get("config"), Mapping) else {}
    cfg_s = _parse_row_date(cfg["start_date"]) if cfg.get("start_date") is not None else None
    cfg_e = _parse_row_date(cfg["end_date"]) if cfg.get("end_date") is not None else None
    if (cfg.get("start_date") is not None and cfg_s is None) or (cfg.get("end_date") is not None and cfg_e is None):
        return replace(base, daily_grid_issue="calendar_grid_unverifiable: invalid config start_date/end_date")
    cal_s, cal_e = min(c.start for c in cals).strftime("%Y-%m-%d"), max(c.end for c in cals).strftime("%Y-%m-%d")
    start_ts = pd.Timestamp(max(eff_win.start, cfg_s or cal_s))
    end_ts = pd.Timestamp(min(eff_win.end, cfg_e or cal_e))
    if start_ts > end_ts:
        return replace(base, daily_grid_issue="calendar_grid_mismatch: empty configured daily calendar grid in window")
    if (cfg_s is not None and all(start_ts < c.start for c in cals)) or (cfg_e is not None and all(end_ts > c.end for c in cals)):
        return replace(base, daily_grid_issue="calendar_grid_unverifiable: configured range extends outside calendar coverage")

    split_name = _resolve_split_name(store.summary, "is")
    hrow = _select_split_horizon(store.summary, split_name, horizon, store.ref)
    gs_b = (
        _parse_split_bound(hrow.get("grid_start_utc"))
        if isinstance(hrow, Mapping) and hrow.get("grid_start_utc") is not None else None
    )
    ge_b = (
        _parse_split_bound(hrow.get("grid_end_utc"))
        if isinstance(hrow, Mapping) and hrow.get("grid_end_utc") is not None else None
    )
    is_ts_mode = store.summary.get("analysis_mode") == "time_series"
    parsed = Frequency.parse("1d")
    expected_set: set[str] = set()
    for cal in cals:
        s0, s1 = max(start_ts, cal.start), min(end_ts, cal.end)
        if s0 > s1:
            continue
        sched = BarSchedule(cal, parsed, view=view, bucket_strategy=strategy or "session")
        for day in cal.sessions(s0, s1):
            day_str = day.strftime("%Y-%m-%d")
            sess = cal.session_on(day_str, view)
            slots = sched.for_session(sess) if sess is not None else None
            if slots is None or slots.empty:
                continue
            avail_ts = pd.Timestamp(slots.end_utc.iloc[0]).tz_convert("UTC")
            avail_ns = int(avail_ts.as_unit("ns").value)
            if not _row_matches_split(avail_ts.strftime("%Y-%m-%d"), avail_ns, "train", store.te_bound, store.os_bound):
                continue
            axis_ts = pd.Timestamp(slots.start_utc.iloc[0]).tz_convert("UTC") if is_ts_mode else avail_ts
            axis_ns = int(axis_ts.as_unit("ns").value)
            if gs_b is not None and not _cmp_split_bound(gs_b, day_str, axis_ns, ">="):
                continue
            if ge_b is not None and not _cmp_split_bound(ge_b, day_str, axis_ns, "<="):
                continue
            expected_set.add(day_str)
    expected = sorted(expected_set)
    if not expected or any(d not in expected_set for d in obs):
        return replace(
            base,
            daily_grid_issue="calendar_grid_mismatch: bar observations disagree with reconstructed trading calendar grid",
        )
    grid_vals = np.full(len(expected), np.nan, dtype=np.float64)
    grid_sizes = (
        np.zeros(len(expected), dtype=np.intp)
        if (base.cross_section_sizes is not None and base.width_issue is None) else None
    )
    for idx, day in enumerate(expected):
        if day in obs:
            grid_vals[idx], w = obs[day]
            if grid_sizes is not None and math.isfinite(grid_vals[idx]) and w is not None:
                grid_sizes[idx] = w
    return replace(base, daily_grid_values=grid_vals, daily_grid_sizes=grid_sizes, daily_grid_issue=None)


def _load_verified_train_ic(
    store: _EvidenceStore, horizon: int, eff_win: GateWindow,
) -> DailyICEvidence | None:
    assert store.summary is not None
    matched = _match_rows(list(store.summary.get("cross_sections") or ()), horizon=horizon, ref=store.ref)
    if not matched:
        return None
    ctx = _verified_calendar_context(store.summary)
    if ctx is None:
        return None
    sched_maps = _verified_bar_schedule_map(store.summary, matched, _ctx=ctx)
    if sched_maps is None:
        return None
    avail_map, session_map = sched_maps
    filtered: list[Mapping[str, Any]] = []
    freqs: set[str] = set()
    for row in matched:
        freq = row.get("frequency")
        ts_ns = _parse_row_ts_utc(row.get("signal_timestamp"))
        if not isinstance(freq, str) or ts_ns is None or (freq.strip(), ts_ns) not in avail_map:
            return None
        f_clean = freq.strip()
        freqs.add(f_clean)
        avail_ns = avail_map[(f_clean, ts_ns)]
        avail_ts = pd.Timestamp(avail_ns, unit="ns", tz="UTC")
        avail_date = avail_ts.strftime("%Y-%m-%d")
        if _row_matches_split(avail_date, avail_ns, "train", store.te_bound, store.os_bound):
            filtered.append(row)
    if len(freqs) == 1 and _is_daily_session_freq(next(iter(freqs))):
        kept_daily = [
            row for row in filtered
            if (ts_ns := _parse_row_ts_utc(row.get("signal_timestamp"))) is not None
            and (sday := session_map.get((str(row["frequency"]).strip(), ts_ns))) is not None
            and eff_win.start <= sday <= eff_win.end
        ]
        cals, view, strategy = ctx
        return _build_verified_daily_train_evidence(
            store, horizon, eff_win, cals, view, strategy, kept_daily, session_map,
        )
    ref = DailyICRef("bar_evaluation_summary", store.ref.path, store.ref.sha256,
                     horizon_bars=horizon, frequency=store.ref.frequency)
    return _load_bar_evidence({**store.summary, "cross_sections": filtered}, ref, eff_win, store.source_sha256 or "")


def _train_purge_status(
    summary: Mapping[str, Any] | None, split_name: str | None, horizon: int, ref: GateInputRefV2,
    *, segment: str | None = None,
) -> tuple[bool, int | None]:
    if summary is None:
        return False, None
    splits = summary.get("splits") if isinstance(summary.get("splits"), Mapping) else {}
    if "oos" not in splits or (split_name not in ("is", "train") and segment not in ("is", "train")):
        return False, None
    if split_name not in ("is", "train"):
        return True, None
    hrow = _select_split_horizon(summary, split_name, horizon, ref)
    if hrow is not None and hrow.get("split_purged_count") is not None:
        return True, _nonneg_strict_int(hrow["split_purged_count"])
    sp_obj = splits.get(split_name) or {}
    spc = sp_obj.get("split_purged_count") if isinstance(sp_obj, Mapping) else None
    if isinstance(spc, Mapping) and str(horizon) in spc and spc[str(horizon)] is not None:
        return True, _nonneg_strict_int(spc[str(horizon)])
    return True, None


def _validate_oos_exposure_with_summary(req: GateRequestV2, profile: GateProfile, store: _EvidenceStore) -> bool:
    oos_accessed = any(c.segment == "oos" or c.metric == "oos_retention" for c in profile.checks)
    if store.summary is None or store.blocked_reason is not None:
        return oos_accessed
    summary = store.summary
    splits = summary.get("splits") if isinstance(summary.get("splits"), Mapping) else {}
    w_d = req.window.end
    w_end_ns = ((date.fromisoformat(w_d) - date(1970, 1, 1)).days + 1) * 86_400_000_000_000 - 1
    te_ns = _bound_ns(store.te_bound) if store.te_bound is not None else None
    os_ns = _bound_ns(store.os_bound) if store.os_bound is not None else None
    over_te = store.te_bound is not None and (
        (w_end_ns > te_ns) if store.te_bound.kind == "utc" and te_ns is not None else (w_d > store.te_bound.date_val)
    )
    over_os = store.os_bound is not None and (
        (w_end_ns >= os_ns) if store.os_bound.kind == "utc" and os_ns is not None else (w_d >= store.os_bound.date_val)
    )
    over_win = over_te or over_os
    for c in profile.checks:
        if c.segment == "full":
            cs_rows = _match_rows(list(summary.get("cross_sections") or ()), horizon=c.horizon, ref=req.input_ref)
            row_past = any(
                (d := _parse_row_date(r.get("signal_timestamp"))) is not None
                and _row_matches_split(d, _parse_row_ts_utc(r.get("signal_timestamp")), "oos",
                                       store.te_bound, store.os_bound)
                for r in cs_rows
            ) and (store.te_bound is not None or store.os_bound is not None)
            if "oos" in splits or over_win or row_past:
                oos_accessed = True
                _check(
                    req.allow_oos is True and req.oos_exposure_ref is not None,
                    "segment='full' accesses out-of-sample data and requires allow_oos=True with oos_exposure_ref",
                )
        elif c.segment == "window":
            if over_win or ("oos" in splits and store.te_bound is None and store.os_bound is None):
                oos_accessed = True
                _check(
                    req.allow_oos is True and req.oos_exposure_ref is not None,
                    "segment='window' extends into out-of-sample period; set allow_oos=True with oos_exposure_ref",
                )
    return oos_accessed


def _resolve_direction_v2(
    req: GateRequestV2, store: _EvidenceStore, horizon: int,
) -> tuple[int | None, str, str | None]:
    if isinstance(req.direction, int):
        return int(req.direction), "explicit", None
    if store.summary is not None:
        split_name = _resolve_split_name(store.summary, "is")
        eff_win = store._seg_window("is")
        needs_purge, p_count = _train_purge_status(store.summary, split_name, horizon, req.input_ref, segment="is")
        if needs_purge or split_name in ("is", "train"):
            ok_cov, cov_err = _cov(store, split_name, eff_win, horizon, req.input_ref)
            if cov_err and cov_err.startswith("__blocked__:"):
                return None, "is_mean_ic_sign", cov_err
            if ok_cov and (row := _select_split_horizon(store.summary, split_name, horizon, req.input_ref)) is not None:
                ic_obj = row.get("ic") or {}
                raw_mean = _finite(ic_obj.get("mean") if "mean" in ic_obj else ic_obj.get("spearman_ic"))
                if raw_mean is not None:
                    return (None if raw_mean == 0.0 else (1 if raw_mean > 0.0 else -1)), "is_mean_ic_sign", None
                if not needs_purge or p_count == 0:
                    return None, "is_mean_ic_sign", "no_valid_cross_sections"
            if needs_purge:
                if p_count != 0:
                    return None, "is_mean_ic_sign", _purge_reason(p_count, cov_err)
                ev_narrow = store.get_verified_narrow_train_ic(horizon, eff_win, cov_err)
                if ev_narrow is None:
                    return None, "is_mean_ic_sign", _purge_reason(p_count, cov_err)
                if ev_narrow.blocked_reason is not None:
                    return None, "is_mean_ic_sign", f"__blocked__:{ev_narrow.blocked_reason}"
                obs_n = ev_narrow.values[np.isfinite(ev_narrow.values)]
                if obs_n.size:
                    raw_mean = _finite(_ic_summary(obs_n).mean)
                    if raw_mean is not None:
                        return (None if raw_mean == 0.0 else (1 if raw_mean > 0.0 else -1)), "is_mean_ic_sign", None
                return None, "is_mean_ic_sign", "no_valid_cross_sections"
    ev = store.get_ic(horizon, segment="is")
    if ev.blocked_reason is not None:
        return None, "is_mean_ic_sign", f"__blocked__:{ev.blocked_reason}"
    if ev.values.size:
        obs = ev.values[np.isfinite(ev.values)]
        if obs.size:
            raw_mean = _finite(_ic_summary(obs).mean)
            if raw_mean is None:
                return None, "is_mean_ic_sign", "no_valid_cross_sections"
            return (None if raw_mean == 0.0 else (1 if raw_mean > 0.0 else -1)), "is_mean_ic_sign", None
    if store.summary is not None and not store.summary.get("cross_sections"):
        split_name = _resolve_split_name(store.summary, "is")
        ok_cov, cov_err = _cov(store, split_name, store._seg_window("is"), horizon, req.input_ref)
        if cov_err and cov_err.startswith("__blocked__:"):
            return None, "is_mean_ic_sign", cov_err
        if ok_cov and (row := _select_split_horizon(store.summary, split_name, horizon, req.input_ref)) is not None:
            ic_obj = row.get("ic") or {}
            raw_mean = _finite(ic_obj.get("mean") if "mean" in ic_obj else ic_obj.get("spearman_ic"))
            if raw_mean is not None:
                return (None if raw_mean == 0.0 else (1 if raw_mean > 0.0 else -1)), "is_mean_ic_sign", None
    return None, "is_mean_ic_sign", "no_valid_cross_sections"


def _extract_portfolio_stat(pm: Mapping[str, Any], metric: str) -> float | None:
    if metric in ("sharpe", "drawdown", "turnover", "margin_bps"):
        return _finite(pm.get(metric))
    lsc = pm.get("long_short_count") if isinstance(pm.get("long_short_count"), Mapping) else {}
    if metric in _LSC_STAT_KEYS:
        return _finite(lsc.get(_LSC_STAT_KEYS[metric]) if lsc else pm.get(metric))
    yearly = [y for y in (pm.get("yearly") or ()) if isinstance(y, Mapping)]
    if metric == "worst_year_sharpe":
        vals = [v for y in yearly if (v := _finite(y.get("sharpe"))) is not None]
        return min(vals) if vals else None
    rets = [v for y in yearly if (v := _finite(y.get("returns"))) is not None]
    return float(sum(1 for r in rets if r > 0.0) / len(rets)) if rets else None


def _parse_bucket_index(raw: Any) -> int | None:
    if isinstance(raw, (bool, np.bool_)):
        return None
    if isinstance(raw, (int, np.integer)):
        return int(raw) if int(raw) >= 1 else None
    if isinstance(raw, str) and (s := raw.strip()).isdigit() and not s.startswith("0"):
        return int(s)
    return None


def _parse_eval_direction(
    summary: Mapping[str, Any] | None, pm_row: Mapping[str, Any] | None = None,
) -> tuple[int | None, Any, bool]:
    if isinstance(summary, Mapping) and summary.get("_config_unavailable"):
        return None, "unverified_bound_summary", True
    candidates: list[Any] = []
    if isinstance(pm_row, Mapping):
        candidates.extend((pm_row.get("evaluation_direction"), pm_row.get("direction")))
    if isinstance(summary, Mapping):
        if isinstance(cfg := summary.get("config"), Mapping):
            candidates.extend((cfg.get("evaluation_direction"), cfg.get("direction")))
        if isinstance(di := summary.get("data_identity"), Mapping):
            candidates.extend((di.get("evaluation_direction"), di.get("direction")))
    valid_dirs: set[int] = set()
    for raw in candidates:
        if raw is None:
            continue
        if not isinstance(raw, (bool, np.bool_)) and isinstance(raw, (int, np.integer)) and int(raw) in (-1, 1):
            valid_dirs.add(int(raw))
        else:
            return None, raw, True
    if len(valid_dirs) > 1:
        return None, sorted(valid_dirs), True
    if len(valid_dirs) == 1:
        d = next(iter(valid_dirs))
        return d, d, False
    return None, None, False


def _collect_declared_quantiles(
    summary: Mapping[str, Any], row: Mapping[str, Any] | None, horizon: int, ref: GateInputRefV2,
) -> tuple[int | None, bool]:
    raw_candidates: list[Any] = []
    if isinstance(cfg := summary.get("config"), Mapping) and cfg.get("n_quantiles") is not None:
        raw_candidates.append(cfg.get("n_quantiles"))
    if isinstance(row, Mapping) and row.get("requested_quantiles") is not None:
        raw_candidates.append(row.get("requested_quantiles"))
    for key in ("quantile_stats", "ic_by_horizon", "cross_sections"):
        for item in _match_rows(list(summary.get(key) or ()), horizon=horizon, ref=ref):
            if item.get("requested_quantiles") is not None:
                raw_candidates.append(item.get("requested_quantiles"))
    parsed: set[int] = set()
    for raw in raw_candidates:
        val = _nonneg_strict_int(raw)
        if val is None or val < 2:
            return None, True
        parsed.add(val)
    if len(parsed) > 1:
        return None, True
    if not parsed:
        return None, bool(summary.get("_config_unavailable"))
    return next(iter(parsed)), False


def _extract_quantile_metric(
    metric: str, summary: Mapping[str, Any] | None, split_name: str | None,
    horizon: int, ref: GateInputRefV2, resolved_dir: int | None, eff_win: GateWindow | None,
    store: _EvidenceStore,
) -> tuple[float | None, str | None, dict[str, Any]]:
    if summary is None:
        return None, f"{metric}_missing", {}
    ok_cov, cov_reason = _cov(store, split_name, eff_win, horizon, ref)
    if not ok_cov:
        return None, cov_reason or "split_coverage_unverified", {}
    row = _select_split_horizon(summary, split_name, horizon, ref)
    if metric == "long_short_spread":
        sp = _finite(((row or {}).get("spread") or {}).get("mean"))
        if sp is None:
            return None, "long_short_spread_missing", {}
        if resolved_dir is None:
            return None, "zero_mean_ic_direction_undefined", {}
        return float(resolved_dir) * sp, None, {"raw_spread": sp}

    expected_k, k_invalid = _collect_declared_quantiles(summary, row, horizon, ref)
    if k_invalid:
        return None, "quantile_monotonicity_missing", {}
    by_q: dict[int, float] = {}
    if row and isinstance(row.get("buckets"), Mapping):
        for k, b in row["buckets"].items():
            q_idx = _parse_bucket_index(k)
            if q_idx is None or not isinstance(b, Mapping) or q_idx in by_q:
                return None, "quantile_monotonicity_missing", {}
            val = b["mean"] if "mean" in b else (b.get("return_distribution") or {}).get("mean")
            if (m := _finite(val)) is None:
                return None, "quantile_monotonicity_missing", {}
            by_q[q_idx] = m
    elif split_name == "full":
        for q in _match_rows(list(summary.get("quantile_stats") or ()), horizon=horizon, ref=ref):
            q_idx = _parse_bucket_index(q.get("quantile"))
            if q_idx is None or q_idx in by_q or (m := _finite(q.get("mean_return_pct"))) is None:
                return None, "quantile_monotonicity_missing", {}
            by_q[q_idx] = m
    k_count = len(by_q)
    if k_count < 2 or (expected_k is not None and k_count < expected_k) or sorted(by_q) != list(range(1, k_count + 1)):
        return None, "quantile_monotonicity_missing", {}
    bvals = sorted(by_q.items(), key=lambda x: x[0])
    if len({v for _, v in bvals}) < 2:
        return None, "quantile_monotonicity_undefined", {}
    corr = _finite(spearmanr([x[0] for x in bvals], [x[1] for x in bvals]).statistic)
    if corr is None:
        return None, "quantile_monotonicity_undefined", {}
    if resolved_dir is None:
        return None, "zero_mean_ic_direction_undefined", {}
    return float(resolved_dir) * corr, None, {"n_quantiles": len(bvals)}


def _extract_split_ic_metric(
    metric: str, row: Mapping[str, Any], resolved_dir: int | None,
) -> tuple[bool, float | None, str | None, dict[str, Any]]:
    ic_o, hac_o = row.get("ic") or {}, row.get("hac") or {}
    nv = ic_o.get("n_valid") if "n_valid" in ic_o else ic_o.get("sample_count")
    if metric == "valid_cross_sections":
        gs = _finite(hac_o.get("grid_size"))
        extra = {"n_total": int(gs)} if (nv is not None and gs is not None and gs >= 0) else {}
        return True, (_finite(nv) if nv is not None else None), (
            None if nv is not None else "valid_cross_sections_missing"
        ), extra
    if metric == "coverage":
        gs = _finite(hac_o.get("grid_size"))
        if not gs or nv is None:
            return True, None, "coverage_missing", {}
        return True, float(nv) / gs, None, {"n_valid": nv, "n_total": int(gs)}
    if resolved_dir is None:
        return True, None, "zero_mean_ic_direction_undefined", {}
    if metric in ("mean_ic", "is_mean_ic", "window_mean_ic", "icir"):
        raw_v = ic_o.get("mean") if "mean" in ic_o else ic_o.get("spearman_ic")
        v = _finite(ic_o.get("icir") if metric == "icir" else raw_v)
        return True, (float(resolved_dir) * v if v is not None else None), (
            None if v is not None else f"{metric}_missing"
        ), {}
    if metric == "positive_ic_ratio" and resolved_dir in (1, -1):
        field = "positive_fraction" if resolved_dir == 1 else "negative_fraction"
        if (p := _finite(ic_o.get(field))) is not None and 0.0 <= p <= 1.0:
            return True, p, None, {}
        if resolved_dir == 1:
            return True, None, "positive_ic_ratio_missing", {}
        return False, None, None, {}
    return False, None, None, {}


def _corr_ident_for_check(req: GateRequestV2, win: GateWindow | None) -> dict[str, Any]:
    return build_reference_pool_identity(req.correlation_ref, win, source_sha256=None)


def _extract_metric(
    check: GateProfileCheck, req: GateRequestV2, store: _EvidenceStore,
    resolved_dir: int | None, dir_err: str | None,
) -> tuple[float | None, str | None, dict[str, Any]]:
    metric, seg, horizon, summary = check.metric, check.segment, check.horizon, store.summary
    eff_win = store._seg_window(seg)
    if metric == "max_pool_correlation":
        if eff_win is None:
            return None, "empty_segment_window", {"reference_pool_identity": _corr_ident_for_check(req, None)}
        ck = (eff_win.start, eff_win.end, seg)
        if ck not in store.corr_cache:
            store.corr_cache[ck] = evaluate_pool_correlation(
                req.correlation_ref, eff_win, base_dir=store.base_dir,
                te_bound=store.te_bound, os_bound=store.os_bound, segment=seg,
            )
        cres = store.corr_cache[ck]
        if cres.blocked_reason is not None:
            return None, f"__blocked__:{cres.blocked_reason}", cres.to_details()
        if cres.observed_max_abs_corr is not None and not _compare(
            cres.observed_max_abs_corr, check.operator, check.threshold  # type: ignore[arg-type]
        ):
            return cres.observed_max_abs_corr, None, cres.to_details()
        if cres.unestimable_factors:
            return None, "reference_factor_unestimable", cres.to_details()
        if cres.indeterminate_reason is not None:
            return None, cres.indeterminate_reason, cres.to_details()
        return cres.max_abs_corr, None, cres.to_details()
    if eff_win is None:
        return None, "empty_segment_window", {}
    split_name = _resolve_split_name(summary, seg) if summary is not None else None
    if metric in PORTFOLIO_V2_METRICS:
        if dir_err is not None:
            return None, dir_err, {}
        if resolved_dir is None:
            return None, "zero_mean_ic_direction_undefined", {}
        pm_rows = [
            r for r in _match_rows(list((summary or {}).get("portfolio_metrics") or ()), horizon=1, ref=req.input_ref)
            if split_name and r.get("split") == split_name
        ]
        if req.input_ref.instrument_id is None:
            srows = [r for r in pm_rows if r.get("scope") in ("cross_sectional", "multi_instrument_summary")]
            if srows:
                pm_rows = srows
        pm_row = pm_rows[0] if len(pm_rows) == 1 else None
        eval_dir, raw_eval_dir, bad_eval_dir = _parse_eval_direction(summary, pm_row)
        conv_extra = {"_evaluation_direction": eval_dir}
        if pm_row is None:
            return None, f"{metric}_missing", conv_extra
        ok_cov, cov_reason = _cov(store, split_name, eff_win, horizon, req.input_ref, pm_row)
        if not ok_cov:
            return None, cov_reason or "split_coverage_unverified", conv_extra
        if bad_eval_dir or (eval_dir is not None and eval_dir != resolved_dir) or (eval_dir is None and resolved_dir != 1):
            return None, "portfolio_direction_mismatch", {
                **conv_extra,
                "evaluation_direction": raw_eval_dir if bad_eval_dir else eval_dir,
                "resolved_direction": resolved_dir,
            }
        val = _extract_portfolio_stat(pm_row, metric)
        return val, (None if val is not None else f"{metric}_unavailable"), {**conv_extra, "split": split_name}

    if metric == "oos_retention":
        ok_tr, r_tr = _cov(store, "train", store._seg_window("train"), horizon, req.input_ref)
        if not ok_tr:
            return None, r_tr or "split_coverage_unverified", {}
        ok_oos, r_oos = _cov(store, "oos", store._seg_window("oos"), horizon, req.input_ref)
        if not ok_oos:
            return None, r_oos or "split_coverage_unverified", {}
        tr_row = _select_split_horizon(summary, "train", horizon, req.input_ref) if summary else None
        oos_row = _select_split_horizon(summary, "oos", horizon, req.input_ref) if summary else None
        tr_ic_o = (tr_row or {}).get("ic") or {}
        oos_ic_o = (oos_row or {}).get("ic") or {}
        tr_ic = _finite(tr_ic_o.get("mean") if "mean" in tr_ic_o else tr_ic_o.get("spearman_ic"))
        oos_ic = _finite(oos_ic_o.get("mean") if "mean" in oos_ic_o else oos_ic_o.get("spearman_ic"))
        if tr_ic is None or oos_ic is None or abs(tr_ic) <= 1e-12:
            return None, "oos_retention_unavailable", {}
        ratio = _finite(oos_ic / tr_ic)
        if ratio is None:
            return None, "oos_retention_unavailable", {}
        return ratio, None, {"train_ic": tr_ic, "oos_ic": oos_ic}

    if metric == "quantile_turnover":
        ok_cov, cov_reason = _cov(store, split_name, eff_win, horizon, req.input_ref)
        if not ok_cov:
            return None, cov_reason or "split_coverage_unverified", {}
        to_map = (((summary or {}).get("splits") or {}).get(split_name) or {}).get("turnover") if split_name else None
        fk = None
        if isinstance(to_map, Mapping):
            if req.input_ref.frequency in to_map:
                fk = req.input_ref.frequency
            elif len(to_map) == 1:
                fk = next(iter(to_map))
        fin = np.asarray((to_map[fk] or {}).get("values", []), dtype=np.float64) if fk else np.empty(0)
        fin = fin[np.isfinite(fin)]
        return (float(np.mean(fin)), None, {"frequency": fk}) if fin.size else (None, "quantile_turnover_missing", {})

    if metric == "rank_autocorrelation":
        ok_cov, cov_reason = _cov(store, split_name, eff_win, horizon, req.input_ref)
        if not ok_cov:
            return None, cov_reason or "split_coverage_unverified", {}
        sp_map = ((summary or {}).get("splits") or {}).get(split_name) or {} if split_name else {}
        raw_ac = sp_map.get("rank_autocorrelation")
        fin = np.asarray([] if raw_ac is None else raw_ac, dtype=np.float64).ravel()
        fin = fin[np.isfinite(fin)]
        return (float(np.mean(fin)), None, {}) if fin.size else (None, "rank_autocorrelation_missing", {})

    if metric in ("long_short_spread", "quantile_monotonicity"):
        if dir_err is not None:
            return None, dir_err, {}
        return _extract_quantile_metric(
            metric, summary, split_name, horizon, req.input_ref, resolved_dir, eff_win, store,
        )

    ev_override: DailyICEvidence | None = None
    needs_purge, p_count = _train_purge_status(summary, split_name, horizon, req.input_ref, segment=seg)
    if needs_purge or (summary is not None and split_name in ("is", "train")):
        ok_cov, cov_err = _cov(store, split_name, eff_win, horizon, req.input_ref)
        if cov_err is not None and cov_err.startswith("__blocked__:"):
            return None, cov_err, {}
        if ok_cov and (row := _select_split_horizon(summary, split_name, horizon, req.input_ref)) is not None:
            if dir_err is not None and metric not in ("valid_cross_sections", "coverage"):
                return None, dir_err, {}
            handled, val, rsn, ex = _extract_split_ic_metric(metric, row, resolved_dir)
            if handled and (val is not None or rsn not in (None, f"{metric}_missing") or not needs_purge or p_count == 0):
                return val, rsn, ex
            if not handled and needs_purge and p_count == 0 and metric == "positive_ic_ratio":
                return None, "positive_ic_ratio_missing", {}
        if needs_purge:
            if p_count != 0:
                return None, _purge_reason(p_count, cov_err), {}
            ev_override = store.get_verified_narrow_train_ic(horizon, eff_win, cov_err)
            if ev_override is None:
                return None, _purge_reason(p_count, cov_err), {}

    if dir_err is not None and metric not in ("valid_cross_sections", "coverage"):
        return None, dir_err, {}
    if ev_override is not None or summary is None or bool(summary.get("cross_sections")):
        ev = ev_override if ev_override is not None else store.get_ic(horizon, segment=seg)
        if ev.blocked_reason is not None:
            return None, f"__blocked__:{ev.blocked_reason}", {"detail": ev.blocked_detail}
        obs = ev.values[np.isfinite(ev.values)]
        if metric == "valid_cross_sections":
            if req.input_ref.kind in ("daily_ic_csv", "daily_ic_json", "duckdb_factor_analysis") and ev.n_valid == 0:
                return None, "__blocked__:no_valid_cross_sections", {}
            return float(ev.n_valid), None, {"n_total": ev.n_total}
        if metric == "coverage":
            if ev.n_total <= 0:
                return None, "empty_window", {}
            return float(ev.n_valid / ev.n_total), None, {"n_valid": ev.n_valid, "n_total": ev.n_total}
        if obs.size == 0 or resolved_dir is None:
            return None, ("no_valid_cross_sections" if obs.size == 0 else "zero_mean_ic_direction_undefined"), {}
        ic_sum = _ic_summary(float(resolved_dir) * obs)
        if metric in ("mean_ic", "is_mean_ic", "window_mean_ic"):
            raw_val = ic_sum.mean
        else:
            raw_val = ic_sum.icir if metric == "icir" else ic_sum.positive_fraction
        val = _finite(raw_val)
        return val, (None if val is not None else (ic_sum.reason or f"{metric}_unavailable")), {}

    ok_cov, cov_reason = _cov(store, split_name, eff_win, horizon, req.input_ref)
    if not ok_cov:
        return None, cov_reason or "split_coverage_unverified", {}
    if (row := _select_split_horizon(summary, split_name, horizon, req.input_ref)) is not None:
        _, val, rsn, ex = _extract_split_ic_metric(metric, row, resolved_dir)
        return val, (None if val is not None else (rsn or f"{metric}_missing")), ex
    return None, f"{metric}_missing", {}


def _compare(stat: float, op: str, thr: float | tuple[float, float]) -> bool:
    if op == "between":
        return float(thr[0]) <= stat <= float(thr[1])  # type: ignore[index]
    t = float(thr)  # type: ignore[arg-type]
    return {">": stat > t, ">=": stat >= t, "<": stat < t}.get(op, stat <= t)


def _threshold_payload(thr: float | tuple[float, float] | None) -> float | list[float]:
    return list(thr) if isinstance(thr, tuple) else float(thr)  # type: ignore[arg-type]


def _blocked_check(c: GateProfileCheck, status: str, reason: str, details: dict[str, Any]) -> GateCheckV2Result:
    conv = (
        dict(NERE_2436_CONVENTIONS) | {"evaluation_direction": None}
        if c.metric in PORTFOLIO_V2_METRICS else {"segment": c.segment, "horizon": c.horizon}
    )
    return GateCheckV2Result(
        c.id, c.metric, c.mode, c.operator, _threshold_payload(c.threshold), dict(c.provenance or {}),
        c.segment, c.horizon, False, status, None, reason, conv, details,
    )


def _run_ic_sig_check(
    c: GateProfileCheck, req: GateRequestV2, store: _EvidenceStore, req_sha: str | None,
    resolved_dir: int | None, dir_src: str, dir_err: str | None,
) -> tuple[GateCheckV2Result, str]:
    eff_win = store._seg_window(c.segment)
    if eff_win is None:
        return _blocked_check(c, "indeterminate", "empty_segment_window", {}), "uncalibrated"
    split_name = _resolve_split_name(store.summary, c.segment) if store.summary is not None else None
    needs_purge, p_count = _train_purge_status(store.summary, split_name, c.horizon, req.input_ref, segment=c.segment)
    ev: DailyICEvidence | None = None
    if needs_purge:
        ok_cov, cov_err = _cov(store, split_name, eff_win, c.horizon, req.input_ref)
        if cov_err is not None and cov_err.startswith("__blocked__:"):
            return _blocked_check(c, "evidence_blocked", cov_err.removeprefix("__blocked__:"), {}), "uncalibrated"
        if p_count != 0:
            return _blocked_check(c, "indeterminate", _purge_reason(p_count, cov_err), {}), "uncalibrated"
        if dir_err is not None and dir_err.startswith("__blocked__:"):
            return _blocked_check(c, "evidence_blocked", dir_err.removeprefix("__blocked__:"), {}), "uncalibrated"
        if not ok_cov and cov_err != "split_extends_beyond_window":
            return _blocked_check(c, "indeterminate", cov_err or "split_coverage_unverified", {}), "uncalibrated"
        ev = store.get_verified_train_ic(c.horizon, eff_win)
        if ev is None:
            return _blocked_check(c, "indeterminate", _purge_reason(p_count, cov_err), {}), "uncalibrated"
    if dir_err is not None:
        if dir_err.startswith("__blocked__:"):
            return _blocked_check(c, "evidence_blocked", dir_err.removeprefix("__blocked__:"), {}), "uncalibrated"
        return _blocked_check(c, "indeterminate", dir_err, {}), "uncalibrated"
    if ev is None:
        ev = store.get_ic(c.horizon, segment=c.segment)
    if ev.blocked_reason is not None:
        return _blocked_check(c, "evidence_blocked", ev.blocked_reason, {"detail": ev.blocked_detail}), "uncalibrated"
    if resolved_dir is None:
        return _blocked_check(c, "rejected", "zero_mean_ic_direction_undefined", {}), "uncalibrated"
    kind = "bar_evaluation_summary" if req.input_ref.kind == "duckdb_bar_evaluation" else req.input_ref.kind
    rkw: dict[str, Any] = {"kind": kind, "path": req.input_ref.path, "sha256": req.input_ref.sha256}
    if kind == "duckdb_factor_analysis":
        rkw.update(factor_name=req.input_ref.factor_name, period=c.horizon, table=req.input_ref.table)
    elif kind == "bar_evaluation_summary":
        rkw.update(horizon_bars=c.horizon, frequency=req.input_ref.frequency)
    v1_req = GateRequest(
        "gate_request.v1", "supplementary_magnitude", "supplementary_magnitude.v1",
        ("ic_significance",), resolved_dir,
        {"min_valid_cross_sections": 1, "alpha": float(c.threshold)},  # type: ignore[arg-type]
        GateWindow(eff_win.start, eff_win.end, c.horizon), DailyICRef(**rkw), req_sha,
    )
    res = evaluate_ic_significance(v1_req, ev)
    if (
        req.input_ref.kind in ("bar_evaluation_summary", "duckdb_bar_evaluation")
        and res.status == "evidence_blocked"
        and res.reason == "no_valid_cross_sections"
    ):
        status, cal = "indeterminate", "uncalibrated"
    else:
        status = "indeterminate" if res.status == "uncalibrated" else res.status
        cal = str(res.details.get("calibration_status", "uncalibrated"))
    conv = {
        **res.conventions, "direction": resolved_dir, "resolved_direction": resolved_dir,
        "direction_source": dir_src, "segment": c.segment, "horizon": c.horizon,
    }
    det = {**dict(res.details), "resolved_direction": resolved_dir, "direction_source": dir_src}
    check_res = GateCheckV2Result(
        c.id, c.metric, c.mode, c.operator, float(c.threshold),  # type: ignore[arg-type]
        dict(c.provenance or {}), c.segment, c.horizon, bool(res.passed),
        status,
        res.statistic, res.reason, conv, det,
    )
    return check_res, cal


def _summary_sample_counts(
    req: GateRequestV2, store: _EvidenceStore, horizon: int,
) -> tuple[int | None, int | None, int | None]:
    """Resolve top-level n_valid/n_total/n_missing from the same train evidence as gate checks."""
    if store.summary is not None:
        split_name = _resolve_split_name(store.summary, "is")
        eff_win = store._seg_window("is")
        needs_purge, p_count = _train_purge_status(store.summary, split_name, horizon, req.input_ref, segment="is")
        if needs_purge or split_name in ("is", "train"):
            ok_cov, cov_err = _cov(store, split_name, eff_win, horizon, req.input_ref)
            if ok_cov and (row := _select_split_horizon(store.summary, split_name, horizon, req.input_ref)) is not None:
                ic_o, hac_o = row.get("ic") or {}, row.get("hac") or {}
                nv = _nonneg_strict_int(ic_o.get("n_valid") if "n_valid" in ic_o else ic_o.get("sample_count"))
                if nv is not None:
                    gs = _nonneg_strict_int(hac_o.get("grid_size"))
                    n_total = gs if gs is not None else nv
                    return nv, n_total, max(0, n_total - nv)
            if needs_purge:
                if p_count == 0 and (ev_narrow := store.get_verified_narrow_train_ic(horizon, eff_win, cov_err)) is not None:
                    return ev_narrow.n_valid, ev_narrow.n_total, ev_narrow.n_missing
                return None, None, None
    ev0 = store.get_ic(horizon)
    return ev0.n_valid, ev0.n_total, ev0.n_missing


def _infer_calibration_status(
    store: _EvidenceStore, horizon: int, ref: GateInputRefV2, sig_cals: list[str],
) -> str:
    if sig_cals:
        return sig_cals[0]
    if store.summary is not None:
        sp = _resolve_split_name(store.summary, "is")
        ok_cov, _ = _cov(store, sp, store._seg_window("is"), horizon, ref)
        if ok_cov and (hrow := _select_split_horizon(store.summary, sp, horizon, ref)) is not None:
            cal = (hrow.get("interval_usability") or {}).get("calibration_status")
            if isinstance(cal, str):
                return cal
        if sp == "full" and ok_cov:
            for item in _match_rows(list(store.summary.get("interval_usability") or ()), horizon=horizon, ref=ref):
                if isinstance(item.get("calibration_status"), str):
                    return item["calibration_status"]
    return "not_applicable"


def _blocked_verdict(
    req: GateRequestV2, profile: GateProfile, thresholds_applied: dict[str, dict[str, Any]],
    reason: str, detail: str | None, sha: str | None, is_sig: bool, req_sha: str | None,
    *, oos_accessed: bool = False, bound_summary_dep: tuple[str, str] | None = None,
) -> GateVerdictV2:
    has_corr_chk = any(c.metric == "max_pool_correlation" for c in profile.checks)
    blk_corr = _corr_ident_for_check(req, req.window) if (has_corr_chk or req.correlation_ref is not None) else None
    blocked = {
        c.id: _blocked_check(
            c, "evidence_blocked", reason,
            {
                "detail": detail, "evidence_sha256": sha,
                **({"reference_pool_identity": blk_corr}
                   if c.metric == "max_pool_correlation" and blk_corr is not None else {}),
            },
        )
        for c in profile.checks
    }
    stats_blk: dict[str, Any] = {"input_kind": req.input_ref.kind, "evidence_sha256": sha, "detail": detail}
    if blk_corr is not None:
        stats_blk["reference_pool_identity"] = blk_corr
        if (by_chk := {c.id: blk_corr for c in profile.checks if c.metric == "max_pool_correlation"}):
            stats_blk["reference_pool_identities_by_check"] = by_chk
    return GateVerdictV2(
        req.gate, req.protocol_version, "evidence_blocked", reason,
        profile.profile_name, profile.profile_sha256, blocked, [],
        stats_blk,
        thresholds_applied, GATE_VERDICT_V2_SCHEMA_VERSION,
        "uncalibrated" if is_sig else "not_applicable", is_sig, req_sha,
        req.allow_oos, oos_accessed, req.oos_exposure_ref, req.oos_exposure_sha256,
        _bound_summary_dep=bound_summary_dep,
    )


def evaluate_gate_v2(
    request: GateRequestV2 | Mapping[str, Any], *,
    request_sha256: str | None = None, base_dir: str | Path | None = None, profiles_dir: Path | None = None,
) -> GateVerdictV2:
    """Validate a gate_request.v2, load profile & read-only evidence, and run checks."""
    if isinstance(request, GateRequestV2):
        req = request
        profile = req._loaded_profile or load_gate_profile(req.profile, profiles_dir=profiles_dir)
        _validate_profile_request_compat(req, profile)
    else:
        req = validate_gate_request_v2(request, profiles_dir=profiles_dir, request_sha256=request_sha256)
        profile = req._loaded_profile  # type: ignore[assignment]

    store = _load_evidence_store(req, base_dir)
    thresholds_applied = {
        c.id: {
            "metric": c.metric, "operator": c.operator, "threshold": _threshold_payload(c.threshold),
            "mode": c.mode, "segment": c.segment, "horizon": c.horizon, "provenance": dict(c.provenance or {}),
        } for c in profile.checks
    }
    is_sig = any(c.metric == "ic_significance" for c in profile.checks)
    req_sha = request_sha256 if request_sha256 is not None else req.request_sha256

    if store.blocked_reason is not None:
        return _blocked_verdict(
            req, profile, thresholds_applied, store.blocked_reason,
            store.blocked_detail, store.source_sha256, is_sig, req_sha,
            oos_accessed=any(c.segment == "oos" or c.metric == "oos_retention" for c in profile.checks),
            bound_summary_dep=store.bound_summary_dep,
        )
    oos_accessed = _validate_oos_exposure_with_summary(req, profile, store)

    primary_h = profile.checks[0].horizon
    consumed_pairs = list(dict.fromkeys([
        *((c.horizon, s) for c in profile.checks for s in (
            ("train", "oos") if c.metric == "oos_retention" else (c.segment,)
        )),
        *((c.horizon, "is") for c in profile.checks
          if req.direction == AUTO_DIRECTION or c.metric == "ic_significance"),
        (primary_h, "is"),
    ]))

    daily_kind = req.input_ref.kind in ("daily_ic_csv", "daily_ic_json", "duckdb_factor_analysis")
    for h, seg in consumed_pairs:
        ev = store.get_ic(h, segment=seg)
        if ev.blocked_reason is not None:
            return _blocked_verdict(
                req, profile, thresholds_applied, ev.blocked_reason,
                ev.blocked_detail, ev.source_sha256 or store.source_sha256, is_sig, req_sha,
                oos_accessed=oos_accessed, bound_summary_dep=store.bound_summary_dep,
            )
        if daily_kind and store._seg_window(seg) is not None and ev.n_valid == 0:
            return _blocked_verdict(
                req, profile, thresholds_applied, "no_valid_cross_sections",
                "daily IC evidence has zero valid observations in window",
                ev.source_sha256 or store.source_sha256, is_sig, req_sha,
                oos_accessed=oos_accessed, bound_summary_dep=store.bound_summary_dep,
            )

    dir_cache: dict[int, tuple[int | None, str, str | None]] = {}
    results: dict[str, GateCheckV2Result] = {}
    sig_cals: list[str] = []
    for c in profile.checks:
        if c.horizon not in dir_cache:
            dir_cache[c.horizon] = _resolve_direction_v2(req, store, c.horizon)
        resolved_dir, dir_src, dir_err = dir_cache[c.horizon]
        if c.metric == "ic_significance":
            results[c.id], cal = _run_ic_sig_check(c, req, store, req_sha, resolved_dir, dir_src, dir_err)
            sig_cals.append(cal)
            continue
        stat, miss, extra = _extract_metric(c, req, store, resolved_dir, dir_err)
        eval_dir_conv = (
            extra.pop("_evaluation_direction", _parse_eval_direction(store.summary)[0])
            if c.metric in PORTFOLIO_V2_METRICS else None
        )
        conv = (
            (dict(NERE_2436_CONVENTIONS) | {"evaluation_direction": eval_dir_conv})
            if c.metric in PORTFOLIO_V2_METRICS else {}
        ) | {
            "segment": c.segment, "horizon": c.horizon, "resolved_direction": resolved_dir, "direction_source": dir_src,
        }
        if miss is not None and miss.startswith("__blocked__:"):
            st, ok, rsn = "evidence_blocked", False, miss.removeprefix("__blocked__:")
        elif miss == "no_valid_cross_sections" and daily_kind:
            st, ok, rsn = "evidence_blocked", False, miss
        elif miss == "zero_mean_ic_direction_undefined":
            st, ok, rsn = "rejected", False, miss
        elif stat is None or miss is not None:
            st, ok, rsn = "indeterminate", False, miss or f"{c.metric}_unavailable"
        else:
            ok = _compare(stat, c.operator, c.threshold)  # type: ignore[arg-type]
            st, rsn = ("passed" if ok else "rejected"), (f"{c.id}_passed" if ok else f"{c.id}_failed")
        results[c.id] = GateCheckV2Result(
            c.id, c.metric, c.mode, c.operator, _threshold_payload(c.threshold), dict(c.provenance or {}),
            c.segment, c.horizon, ok, st, stat, rsn, conv,
            {"evidence_sha256": store.source_sha256, "input_kind": req.input_ref.kind, **extra},
        )

    if (blk_any := next((r for r in results.values() if r.status == "evidence_blocked"), None)) is not None:
        status, reason = "evidence_blocked", blk_any.reason
    else:
        block_res = [r for r in results.values() if r.mode == "block"]
        status, reason = "passed", "all_checks_passed"
        for target in ("rejected", "indeterminate"):
            if (hit := next((r for r in block_res if r.status == target), None)) is not None:
                status, reason = target, hit.reason
                break

    advisory_findings = [
        {"id": r.id, "metric": r.metric, "status": r.status, "passed": r.passed,
         "statistic": r.statistic, "threshold": r.threshold, "operator": r.operator, "reason": r.reason}
        for r in results.values() if r.mode == "advisory" and not r.passed
    ]
    resolved_dir0, dir_src0, _ = dir_cache.get(primary_h) or _resolve_direction_v2(req, store, primary_h)
    n_valid0, n_total0, n_missing0 = _summary_sample_counts(req, store, primary_h)
    stats: dict[str, Any] = {
        **{cid: r.statistic for cid, r in results.items()}, "direction": resolved_dir0,
        "resolved_direction": resolved_dir0, "direction_source": dir_src0, "n_valid": n_valid0,
        "n_total": n_total0, "n_missing": n_missing0, "input_kind": req.input_ref.kind,
        "evidence_sha256": store.source_sha256,
    }
    corr_res = [
        r for r in results.values() if r.metric == "max_pool_correlation" and "reference_pool_identity" in r.details
    ]
    if corr_res:
        stats["reference_pool_identity"] = corr_res[0].details["reference_pool_identity"]
        stats["reference_pool_identities_by_check"] = {
            r.id: r.details["reference_pool_identity"] for r in corr_res
        }
        mc = {
            r.id: r.details["most_correlated_factor"]
            for r in corr_res if r.details.get("most_correlated_factor") is not None
        }
        if mc:
            stats["most_correlated_factors_by_check"] = mc
            stats["most_correlated_factor"] = corr_res[0].details.get("most_correlated_factor")
    return GateVerdictV2(
        req.gate, req.protocol_version, status, reason, profile.profile_name, profile.profile_sha256,
        results, advisory_findings, stats, thresholds_applied, GATE_VERDICT_V2_SCHEMA_VERSION,
        _infer_calibration_status(store, primary_h, req.input_ref, sig_cals), is_sig, req_sha,
        req.allow_oos, oos_accessed, req.oos_exposure_ref, req.oos_exposure_sha256,
        _bound_summary_dep=store.bound_summary_dep,
    )
