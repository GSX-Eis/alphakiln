"""Automatic causal verification gate for Slot and FactorBase fast paths."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
import math
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from backtest_and_analysis.evaluation.batch_causal_gate import (
    BatchCausalGateResult,
    BatchSharedCausalGateContext,
    _bool_mask_digest,
    _panel_input_key,
    _rebind_identical_ro_columns,
    _scale_map_digest,
    _str_set_digest,
    _timestamp_seq_digest,
    _ts_key,
    _without_batch_gate_context,
    batch_verify_factor_causality,
    get_active_batch_causal_gate_context,
)
from backtest_and_analysis.evaluation.causal_gate_cache import (
    _WINDOW_FIELDS,
    _valid_comparisons,
    build_causal_gate_cache_key,
    extract_rebalance_pool_spec,
    load_causal_gate_cache,
    save_causal_gate_cache,
)

from utils import pit_replay
from utils.contracts.factor_contract import effective_factor_contract, effective_pit_window, explicit_pit_window
from utils.data_store import (
    SideChannelDbReadError,
    _restore_factor_conn_attrs,
    _wrap_factor_conn_attrs,
    forbidden_factor_db_read,
    side_channel_db_guard,
)
from utils.factor_base import FactorBase
from utils.factor_core import bar_bridge, execution, intraday_streaming, slot_execution_mode, slot_fast_path, slot_replay
from utils.pit import ADJUSTABLE_PRICE_FIELDS
from utils.session_calendar import CalendarCoverageError, pin_overrides_cache
from utils.slots.batch_bar_context import _SafeFrozenFrame, _normalize_as_of_key
from utils.slots.frame_helpers import _clone_slot_attrs

_TRACKED_PROBES: frozenset[str] = frozenset({
    "future_factor_probe",
    "dynamic_pool_out_of_pool_isolation",
    "dynamic_pool_union_truncation",
    "dynamic_pool_reentry",
})

CAUSAL_GATE_SCHEMA_VERSION = "causal_fast_path_gate.v2"
_SEMANTIC_GATE_FIELDS: tuple[str, ...] = (
    "schema_version",
    "ok",
    "causal_passed",
    "status",
    "factor_name",
    "fast_path_requested",
    "fast_path_allowed",
    "requested_mode",
    "candidate_mode",
    "resolved_mode",
    "resolved_reason",
    "historical_revision",
    "historical_revision_reason",
    "failure_reason",
    "price_scale_invariant",
)
_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_AVAILABLE = "signal_available_at"
_KEY_OR_META_COLS = {
    "timestamp_utc",
    "instrument_id",
    "session_id",
    "observed",
    "frequency",
    "signal_available_at",
    "date",
    "code",
    "stock_code",
}
_SNAPSHOT_ATTRS = (
    "start_date",
    "end_date",
    "stock_pools_by_period",
    "_slot_input_window",
    "_bypass_warmup_fetch",
    "cache_dir",
    "use_duckdb_cache",
    "_batch_shared_data",
    "last_raw_data",
    "last_slot_execution_mode",
    "last_performance_metrics",
    "market_bars",
    "market_bar_grid",
    "instrument_metadata",
    "market_calendars",
    "calendar_hash",
    "rth_reference_calendar",
)


class CausalFastPathGateError(RuntimeError):
    """Raised when a factor fails the automatic causal verification gate."""

    code = "causal_fast_path_gate_failed"
    exit_code = 4

    def __init__(self, message: str, *, gate_result: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.gate_result = dict(gate_result)
        self.details = {"causal_gate": self.gate_result}


@dataclass(frozen=True)
class CausalGateResult:
    """Structured outcome and diagnostic evidence from the causal verification gate."""

    schema_version: str
    ok: bool
    causal_passed: bool | None
    status: str
    factor_name: str
    factor_class: str
    fast_path_requested: bool
    fast_path_allowed: bool
    requested_mode: str
    candidate_mode: str
    resolved_mode: str
    resolved_reason: str
    historical_revision: bool
    historical_revision_reason: str
    checks_performed: tuple[str, ...]
    seed: int
    truncation_cutoffs: tuple[str, ...]
    pit_sample_cutoffs: tuple[str, ...]
    max_abs_diff: float | None
    nan_mismatch_count: int
    failure_reason: str | None
    mismatched_samples: tuple[dict[str, Any], ...]
    elapsed_sec: float
    price_scale_invariant: bool | None = None
    use_cache: bool = True
    cache_hit: bool = False
    resolved_cache_dir: str | None = None
    effective_cache_paths: tuple[dict[str, Any], ...] = ()
    effective_truncation_comparisons: tuple[dict[str, Any], ...] = ()
    effective_pit_comparisons: tuple[dict[str, Any], ...] = ()
    adjustment_policy: str | None = None
    probe_comparisons: dict[str, dict[str, Any]] = field(default_factory=dict)
    gate_window_years: float | str | None = None
    effective_gate_window_years: float | str | None = None
    effective_gate_start_date: str | None = None
    effective_gate_end_date: str | None = None
    gate_window_expanded: bool = False
    gate_window_expansion_reason: str | None = None
    gate_warmup_sessions: int = 0
    gate_calendar: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["checks_performed"] = list(self.checks_performed)
        payload["truncation_cutoffs"] = list(self.truncation_cutoffs)
        payload["pit_sample_cutoffs"] = list(self.pit_sample_cutoffs)
        for name in ("mismatched_samples", "effective_cache_paths", "effective_truncation_comparisons",
                     "effective_pit_comparisons"):
            payload[name] = list(payload[name])
        payload["probe_comparisons"] = copy.deepcopy(self.probe_comparisons)
        return payload

    def semantic_summary(self) -> dict[str, Any]:
        """Return deterministic semantic gate metadata free of runtime diagnostics."""
        return causal_gate_semantic_summary(self)


def causal_gate_semantic_summary(gate_result: CausalGateResult | Mapping[str, Any]) -> dict[str, Any]:
    """Extract deterministic semantic fields from a gate result, stripping runtime diagnostics."""
    source = gate_result.to_dict() if isinstance(gate_result, CausalGateResult) else dict(gate_result)
    return {field: source[field] for field in _SEMANTIC_GATE_FIELDS if field in source}


DEFAULT_CAUSAL_GATE_WINDOW_YEARS: float = 2.0
MIN_CAUSAL_GATE_TARGET_SESSIONS: int = 122
_EXPANSION_STEPS = (3.0, 5.0, "full")


def _normalize_gate_years(value: Any) -> float | Literal["full"]:
    if value is None:
        return DEFAULT_CAUSAL_GATE_WINDOW_YEARS
    if isinstance(value, str) and value == "full":
        return "full"
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            years = float(value)
            if math.isfinite(years) and years > 0:
                return years
        except OverflowError:
            pass
    raise ValueError("causal_gate_window_years must be a finite positive number or 'full'")


@dataclass(frozen=True)
class _GateWindow:
    years: float | str
    start: str
    end: str
    target: str | None = None
    warmup: int = 0
    reason: str | None = None
    short_history: bool = False

    def evidence(self, requested: float | str) -> dict[str, Any]:
        return dict(gate_window_years=requested, effective_gate_window_years=self.years,
                    gate_warmup_sessions=self.warmup,
                    effective_gate_start_date=self.start, effective_gate_end_date=self.end,
                    gate_window_expanded=self.years != requested,
                    gate_window_expansion_reason=self.reason if self.years != requested else None)


@contextmanager
def _optional_history_resolution(factor: Any):
    """Let callers fall back on missing calendar/warmup metadata, never on a guard violation."""
    saved = _snapshot_factor_state(factor)
    _isolate_gate_pools(factor)
    try:
        yield
    except (SideChannelDbReadError, _InputAttrsTamperedError):
        raise
    except Exception:
        # User-supplied history resolvers can raise their own exception types.
        return
    finally:
        _restore_factor_state(factor, saved)


def _gate_windows(factor: Any, years: float | Literal["full"]) -> list[_GateWindow]:
    """Plan every retry against the same original session calendar, before touching the factor."""
    start = pd.Timestamp(factor.start_date).date().isoformat()
    end = pd.Timestamp(factor.end_date).date().isoformat()
    if start > end:
        raise ValueError("start_date must not follow end_date")
    span = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    full = _GateWindow("full", start, end)
    sessions = None
    with _optional_history_resolution(factor):
        warmup = pit_replay.resolve_warmup_sessions(factor)
        if intraday_streaming.is_intraday_to_daily_bar_slot(factor) and intraday_streaming.factor_supports_two_stage_intraday(factor):
            warmup = max(warmup, intraday_streaming.resolve_overlap_sessions(factor) or 0)
        full = replace(full, warmup=warmup)
        # Use the declared range, never the number of observations in a sparse feed.
        if span < MIN_CAUSAL_GATE_TARGET_SESSIONS:
            return [replace(full, years=years, short_history=True)]
        if span >= 200 and (years == "full" or years >= span / 252):
            return [replace(full, years=years)]
        resolver = getattr(factor, "_resolve_trading_calendar", None)
        calendar = resolver() if callable(resolver) else None
        if calendar is None:
            calendar = getattr(factor, "session_calendar", None) or factor.slot.calendar
        days = pd.DatetimeIndex(calendar.sessions(start, end)).tz_localize(None).normalize()
        if not days.hasnans and days.is_monotonic_increasing and days.is_unique:
            sessions = days[(days >= start) & (days <= end)]
    if sessions is None or sessions.empty:
        return [replace(full, reason="unresolved_calendar_or_warmup")]

    if span < 200 and len(sessions) < MIN_CAUSAL_GATE_TARGET_SESSIONS:
        return [replace(full, years=years, short_history=True)]
    return _plan_gate_windows(full, years, sessions)


def _plan_gate_windows(full: _GateWindow, years: float | Literal["full"],
                       sessions: pd.DatetimeIndex) -> list[_GateWindow]:
    """Plan retries on declared sessions, independently of observed factor rows."""
    # Check coverage before multiplying a potentially huge finite request by 252.
    if years != "full" and years >= len(sessions) / 252:
        return [replace(full, years=years)]
    warmup = full.warmup
    windows = []
    for step in (years, *_EXPANSION_STEPS):
        if step == "full":
            windows.append(full)
            break
        if windows and step <= years:
            continue
        count = max(round(step * 252), MIN_CAUSAL_GATE_TARGET_SESSIONS)
        if count >= len(sessions) or (windows and count + warmup >= len(sessions)):
            windows.append(full if windows else replace(full, years=years))
            break
        # Clip a partial prefix without counting it toward the requested comparison budget.
        start = full.start if count + warmup >= len(sessions) else sessions[-count - warmup].date().isoformat()
        windows.append(_GateWindow(step, start, full.end, sessions[-count].date().isoformat(), warmup))
    return windows


def _isolate_gate_pools(factor: Any) -> None:
    if getattr(factor, "stock_pools_by_period", None) is not None:
        factor.stock_pools_by_period = copy.deepcopy(factor.stock_pools_by_period)


def _apply_gate_window(factor: Any, window: _GateWindow) -> None:
    if window.target is not None or window.years == "full":
        factor.__dict__.pop("_slot_input_window", None)
    _isolate_gate_pools(factor)
    if window.target is not None or window.reason == "unresolved_calendar_or_warmup":
        factor.start_date = window.start
        # The gate has already included the prefix or fallen back to all available history.
        factor._bypass_warmup_fetch = True


def _snapshot_factor_state(factor: Any) -> dict[str, Any]:
    sentinel = object()
    return {name: getattr(factor, name, sentinel) for name in _SNAPSHOT_ATTRS}, sentinel


def _restore_factor_state(factor: Any, saved: tuple[dict[str, Any], object]) -> None:
    attrs, sentinel = saved
    for name, value in attrs.items():
        if value is sentinel:
            if hasattr(factor, name):
                delattr(factor, name)
        else:
            setattr(factor, name, value)


def _format_ts(ts: Any) -> str:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is not None:
        return stamp.tz_convert("UTC").isoformat()
    return stamp.isoformat()


def _ts_match_tz(ts: pd.Timestamp, tz: Any) -> pd.Timestamp:
    if tz is not None and ts.tzinfo is None:
        return ts.tz_localize(tz)
    if tz is None and ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    return ts


def _ts_like_series(ts: pd.Timestamp, series: pd.Series) -> pd.Timestamp:
    return _ts_match_tz(ts, getattr(series.dt, "tz", None))


def _ts_like_index(ts: pd.Timestamp, index: pd.Index) -> pd.Timestamp:
    return _ts_match_tz(ts, getattr(index, "tz", None))


def _compare_value_arrays(
    exp_vals: np.ndarray, act_vals: np.ndarray, *, rtol: float, atol: float,
) -> tuple[bool, float | None, int, np.ndarray]:
    exp_na, act_na = np.isnan(exp_vals), np.isnan(act_vals)
    nan_mismatch = exp_na != act_na
    nan_mismatch_count = int(nan_mismatch.sum())
    both_valid = (~exp_na) & (~act_na)
    bad_mask = nan_mismatch.copy()
    max_abs_diff: float | None = None

    if both_valid.any():
        exp_v, act_v = exp_vals[both_valid], act_vals[both_valid]
        exp_fin, act_fin = np.isfinite(exp_v), np.isfinite(act_v)
        valid_idx = np.flatnonzero(both_valid)
        bad_mask[valid_idx[exp_fin != act_fin]] = True
        both_fin = exp_fin & act_fin
        if both_fin.any():
            diffs = np.abs(act_v[both_fin] - exp_v[both_fin])
            max_abs_diff = float(np.max(diffs))
            bad_mask[valid_idx[both_fin][diffs > (atol + rtol * np.abs(exp_v[both_fin]))]] = True
        # Non-finite values with matching inf sign are allowed; opposite signs fail.
        both_inf = (~exp_fin) & (~act_fin)
        if both_inf.any():
            bad_mask[valid_idx[both_inf][exp_v[both_inf] != act_v[both_inf]]] = True
    return not bool(bad_mask.any()), max_abs_diff, nan_mismatch_count, bad_mask


def _mismatch_sample(
    check_type: str, cutoff_label: str, inst: Any, act_val: float, exp_val: float, ts_key: str, ts_val: Any,
) -> dict[str, Any]:
    return {
        "check_type": check_type, "cutoff": cutoff_label, "instrument_id": str(inst),
        "fast_value": float(act_val) if np.isfinite(act_val) else None,
        "reference_value": float(exp_val) if np.isfinite(exp_val) else None,
        ts_key: _format_ts(ts_val),
    }


_NAT_I64 = np.iinfo(np.int64).min


def _series_to_float_array(series: pd.Series) -> np.ndarray:
    if isinstance(series.dtype, np.dtype) and series.dtype.kind == "f":
        return series.to_numpy(dtype=float, copy=False)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _extract_datetime_i8(series: pd.Series) -> np.ndarray | None:
    if not isinstance(series.dtype, pd.DatetimeTZDtype) and not (
        isinstance(series.dtype, np.dtype) and series.dtype.kind == "M"
    ):
        return None
    return pd.Index(series).asi8


def _keys_equal_aligned(
    a_df: pd.DataFrame, b_df: pd.DataFrame, keys: list[str],
) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
    """Return (True, k0_i8, k1_arr) iff a_df and b_df share identical non-NA 2-key columns row-for-row."""
    if len(a_df) != len(b_df) or len(keys) != 2 or a_df.empty:
        return False, None, None
    k0, k1 = keys[0], keys[1]
    if k0 not in a_df.columns or k0 not in b_df.columns or k1 not in a_df.columns or k1 not in b_df.columns:
        return False, None, None
    a0, b0 = a_df[k0], b_df[k0]
    a1, b1 = a_df[k1], b_df[k1]
    if a0.dtype != b0.dtype or a1.dtype != b1.dtype or isinstance(a1.dtype, pd.CategoricalDtype):
        return False, None, None
    a0_i8, b0_i8 = _extract_datetime_i8(a0), _extract_datetime_i8(b0)
    if a0_i8 is None or b0_i8 is None or bool((a0_i8 == _NAT_I64).any()) or not bool(np.array_equal(a0_i8, b0_i8)):
        return False, None, None
    if isinstance(a1.dtype, pd.StringDtype):
        a1_arr = a1.to_numpy(dtype=object, na_value=None)
        b1_arr = b1.to_numpy(dtype=object, na_value=None)
    else:
        a1_arr = a1.to_numpy(copy=False)
        b1_arr = b1.to_numpy(copy=False)
    if a1_arr.dtype == object or a1_arr.dtype.kind in ("f", "c", "m", "M"):
        if bool(pd.isna(b1_arr).any()) or bool(pd.isna(a1_arr).any()):
            return False, None, None
    if not bool(np.array_equal(a1_arr, b1_arr)):
        return False, None, None
    return True, b0_i8, b1_arr


def _pair_keys_unique(k0_i8: np.ndarray, k1_arr: np.ndarray) -> bool:
    """Prove 2-key uniqueness in O(N) without MultiIndex when rows are grouped by either key."""
    if len(k0_i8) <= 1:
        return True
    same_k1 = k1_arr[1:] == k1_arr[:-1]
    if bool((k0_i8[1:][same_k1] > k0_i8[:-1][same_k1]).all()):
        change_pos = np.flatnonzero(~same_k1)
        if len(change_pos) == 0:
            return True
        try:
            run_heads = k1_arr[np.concatenate(([0], change_pos + 1))].tolist()
            if len(set(run_heads)) == len(run_heads):
                return True
        except TypeError:
            pass
    same_k0 = k0_i8[1:] == k0_i8[:-1]
    try:
        k1_inc = bool((k1_arr[1:][same_k0] > k1_arr[:-1][same_k0]).all())
    except TypeError:
        k1_inc = False
    if k1_inc:
        change_pos = np.flatnonzero(~same_k0)
        if len(change_pos) == 0:
            return True
        run_heads_0 = k0_i8[np.concatenate(([0], change_pos + 1))]
        if len(np.unique(run_heads_0)) == len(run_heads_0):
            return True
    return False


def _compare_long_values(
    actual_df: pd.DataFrame, expected_df: pd.DataFrame, *, keys: list[str],
    sampled_targets: pd.DataFrame | None = None, target_keys: pd.MultiIndex | None = None,
    cutoff_label: str, check_type: str, rtol: float, atol: float, max_samples: int = 5,
    counts: dict[str, int] | None = None,
) -> tuple[bool, float | None, int, list[dict[str, Any]]]:
    if actual_df.empty and expected_df.empty:
        return True, 0.0, 0, []
    aligned, k0_i8, k1_arr = _keys_equal_aligned(actual_df, expected_df, keys)
    if (
        aligned
        and k0_i8 is not None
        and k1_arr is not None
        and "factor_value" in actual_df.columns
        and "factor_value" in expected_df.columns
        and _pair_keys_unique(k0_i8, k1_arr)
    ):
        exp_vals = _series_to_float_array(expected_df["factor_value"])
        act_vals = _series_to_float_array(actual_df["factor_value"])
        if counts is not None:
            finite = np.isfinite(exp_vals) & np.isfinite(act_vals)
            if target_keys is not None:
                finite &= pd.MultiIndex.from_frame(expected_df[keys]).isin(target_keys)
            if sampled_targets is None:
                counts[cutoff_label] = int(finite.sum())
            else:
                st_aligned, _, _ = _keys_equal_aligned(expected_df, sampled_targets, keys)
                if st_aligned:
                    avail_matched = sampled_targets[_AVAILABLE].iloc[np.flatnonzero(finite)]
                    for ts, count in avail_matched.value_counts(sort=False).items():
                        counts[_format_ts(ts)] = int(count)
                else:
                    fin_keys = expected_df.iloc[np.flatnonzero(finite)][keys].copy(deep=False)
                    fin_keys.attrs = {}
                    st_plain = sampled_targets[[*keys, _AVAILABLE]].copy(deep=False)
                    st_plain.attrs = {}
                    matched = fin_keys.merge(st_plain, on=keys)
                    for ts, count in matched.groupby(_AVAILABLE).size().items():
                        counts[_format_ts(ts)] = int(count)
        passed, max_abs_diff, nan_mismatch_count, any_mismatch = _compare_value_arrays(
            exp_vals, act_vals, rtol=rtol, atol=atol,
        )
        if passed or max_samples <= 0:
            samples: list[dict[str, Any]] = []
        else:
            # Match outer-merge lexicographic key order on mismatch samples without merging on pass.
            bad_idx = np.flatnonzero(any_mismatch)
            bad_keys = expected_df.iloc[bad_idx][keys].copy(deep=False)
            bad_keys.attrs = {}
            bad_keys["_pos"] = bad_idx
            ordered_bad = bad_keys.sort_values(keys, kind="mergesort").head(max_samples)
            samples = [
                _mismatch_sample(check_type, cutoff_label, inst_v, act_vals[pos], exp_vals[pos], keys[0], ts_v)
                for pos, ts_v, inst_v in zip(
                    ordered_bad["_pos"].tolist(), ordered_bad[keys[0]].tolist(), ordered_bad[keys[1]].tolist(),
                )
            ]
        return passed, max_abs_diff, nan_mismatch_count, samples

    actual = actual_df[[*keys, "factor_value"]].rename(columns={"factor_value": "_actual"})
    expected = expected_df[[*keys, "factor_value"]].rename(columns={"factor_value": "_expected"})
    # Clear transient attrs (e.g. ndarray instrument_metadata) before merge to avoid pandas __finalize__ equality errors.
    actual.attrs, expected.attrs = {}, {}
    if actual.empty:
        actual = expected.iloc[:0].rename(columns={"_expected": "_actual"})
    elif expected.empty:
        expected = actual.iloc[:0].rename(columns={"_actual": "_expected"})
    merged = expected.merge(actual, on=keys, how="outer", validate="one_to_one")
    if merged.empty:
        return True, 0.0, 0, []

    exp_vals = _series_to_float_array(merged["_expected"])
    act_vals = _series_to_float_array(merged["_actual"])
    if counts is not None:
        finite = np.isfinite(exp_vals) & np.isfinite(act_vals)
        if target_keys is not None:
            finite &= pd.MultiIndex.from_frame(merged[keys]).isin(target_keys)
        if sampled_targets is None:
            counts[cutoff_label] = int(finite.sum())
        else:
            # Replay is batched. Attribute matched keys to their actual availability time.
            matched = merged.loc[finite, keys].merge(sampled_targets[[*keys, _AVAILABLE]], on=keys)
            for ts, count in matched.groupby(_AVAILABLE).size().items():
                counts[_format_ts(ts)] = int(count)
    passed, max_abs_diff, nan_mismatch_count, any_mismatch = _compare_value_arrays(exp_vals, act_vals, rtol=rtol, atol=atol)
    samples = [
        _mismatch_sample(check_type, cutoff_label, row[keys[1]], act_vals[idx], exp_vals[idx], keys[0], row[keys[0]])
        for idx in ([] if passed else np.flatnonzero(any_mismatch)[:max_samples])
        for row in (merged.iloc[idx],)
    ]
    return passed, max_abs_diff, nan_mismatch_count, samples


def _panel_to_float_array(panel: pd.DataFrame) -> np.ndarray:
    if panel.empty:
        return np.empty(panel.shape, dtype=float)
    try:
        return panel.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError):
        return panel.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _compare_wide_panels(
    actual_panel: pd.DataFrame, expected_panel: pd.DataFrame, *,
    cutoff_label: str, check_type: str, rtol: float, atol: float, max_samples: int = 5,
    counts: dict[str, int] | None = None, target: str | None = None,
) -> tuple[bool, float | None, int, list[dict[str, Any]]]:
    if actual_panel.empty and expected_panel.empty:
        return True, 0.0, 0, []
    if actual_panel.index.equals(expected_panel.index) and actual_panel.columns.equals(expected_panel.columns):
        dates, cols, act_a, exp_a = actual_panel.index, actual_panel.columns, actual_panel, expected_panel
    else:
        dates, cols = expected_panel.index.union(actual_panel.index), expected_panel.columns.union(actual_panel.columns)
        act_a, exp_a = actual_panel.reindex(index=dates, columns=cols), expected_panel.reindex(index=dates, columns=cols)
    if act_a.empty and exp_a.empty:
        return True, 0.0, 0, []
    exp_flat, act_flat = _panel_to_float_array(exp_a).ravel(), _panel_to_float_array(act_a).ravel()
    if counts is not None:
        finite = np.isfinite(exp_flat) & np.isfinite(act_flat)
        if target:
            finite = finite.reshape(act_a.shape)[dates >= _ts_like_index(pd.Timestamp(target), dates)]
        counts[cutoff_label] = int(finite.sum())
    passed, max_abs_diff, nan_cnt, any_mismatch = _compare_value_arrays(exp_flat, act_flat, rtol=rtol, atol=atol)
    samples = [
        _mismatch_sample(check_type, cutoff_label, cols[c], act_flat[flat_idx], exp_flat[flat_idx], "date", dates[r])
        for flat_idx in ([] if passed or not len(cols) else np.flatnonzero(any_mismatch)[:max_samples])
        for r, c in (divmod(int(flat_idx), len(cols)),)
    ]
    return passed, max_abs_diff, nan_cnt, samples


def _wide_panel_to_long(panel: pd.DataFrame, *, key_name: str = "date") -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame({key_name: pd.Series(dtype="datetime64[ns]"), "instrument_id": pd.Series(dtype=object), "factor_value": pd.Series(dtype=float)})
    dates, cols = pd.to_datetime(panel.index), panel.columns.to_numpy()
    try:
        vals = panel.to_numpy(dtype=float, na_value=np.nan).ravel(order="F")
    except (TypeError, ValueError):
        melted = panel.rename_axis(index=key_name, columns="instrument_id").reset_index().melt(id_vars=key_name, var_name="instrument_id", value_name="factor_value")
        melted[key_name] = pd.to_datetime(melted[key_name])
        melted["factor_value"] = pd.to_numeric(melted["factor_value"], errors="coerce")
        return melted
    date_col = pd.Series(dates).take(np.tile(np.arange(len(dates)), len(cols))).reset_index(drop=True)
    return pd.DataFrame({key_name: date_col, "instrument_id": np.repeat(cols, len(dates)), "factor_value": vals})


def _active_interior(
    df: pd.DataFrame, col: str | None, interior: list[pd.Timestamp],
) -> list[pd.Timestamp]:
    """Find interior cutoffs holding >= 1 finite factor value (wide or long)."""
    if not interior or df.empty:
        return []
    if col is not None and col in df.columns and "factor_value" in df.columns:
        vals = pd.to_numeric(df["factor_value"], errors="coerce")
        valid = vals.notna() & np.isfinite(vals)
        if not valid.any():
            return []
        col_series = pd.to_datetime(df.loc[valid, col])
        valid_ts = set(col_series.tolist())
        return [ts for ts in interior if _ts_like_series(ts, col_series) in valid_ts]
    if col is not None and not isinstance(df.index, pd.DatetimeIndex):
        return []
    arr = _panel_to_float_array(df)
    finite_rows = np.isfinite(arr).any(axis=1)
    if not finite_rows.any():
        return []
    idx = pd.to_datetime(df.index)
    valid_ts = set(idx[finite_rows].tolist())
    return [ts for ts in interior if _ts_like_index(ts, idx) in valid_ts]


def _active_probe_tau(
    df: pd.DataFrame, col: str | None, interior: list[pd.Timestamp],
) -> pd.Timestamp | None:
    active = _active_interior(df, col, interior)
    return active[len(active) // 2] if active else None


def _numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.columns
        if col not in _KEY_OR_META_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]


_MIN_OBSERVED_CUTOFFS = 2


def _insufficient_observed_rejection() -> tuple[
    bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None
]:
    return False, ["insufficient_observed_cutoffs"], [], [], None, 0, "insufficient_observed_cutoffs", [], None


def _intersect_observed_cutoffs(
    row_sessions: pd.Series,
    all_cutoffs: list[pd.Timestamp],
    obs_mask: pd.Series,
) -> list[pd.Timestamp]:
    """Keep only calendar-aligned cutoffs that contain >=1 observed row."""
    obs_sessions = set(pd.DatetimeIndex(row_sessions.loc[obs_mask].dropna().drop_duplicates()))
    return [ts for ts in all_cutoffs if ts in obs_sessions]


def _observed_row_mask(df: pd.DataFrame, *, pit_factor_col: str) -> pd.Series:
    """Return boolean mask of rows with actual observed non-boolean market/feature values."""
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    mask = df["observed"].astype(bool) if "observed" in df.columns else pd.Series(True, index=df.index, dtype=bool)
    feat_cols = [
        col for col in _nan_probe_columns(df, pit_factor_col)
        if not pd.api.types.is_bool_dtype(df[col].dtype)
    ]
    if feat_cols:
        mask = mask & pd.Series(np.isfinite(_panel_to_float_array(df[feat_cols])).any(axis=1), index=df.index)
    return mask


def _is_dynamic_pool_active(factor: Any) -> bool:
    return bool(getattr(factor, "use_dynamic_pool", False)) and bool(getattr(factor, "stock_pools_by_period", None))


def _gate_pool_mask(factor: Any, frame: pd.DataFrame) -> np.ndarray:
    gate_ctx = get_active_batch_causal_gate_context()
    if gate_ctx is not None:
        return gate_ctx.get_or_build_pool_mask(factor, frame, lambda: bar_bridge._pool_mask(factor, frame))
    return bar_bridge._pool_mask(factor, frame)


def _gate_find_split_interior_dates(
    raw: pd.DataFrame, row_times: pd.Series, interior: list[pd.Timestamp], pit_factor_col: str,
    *, bar_cache_key: str | None = None, use_slot_clock: bool = True,
) -> list[pd.Timestamp]:
    gate_ctx = get_active_batch_causal_gate_context()
    if gate_ctx is not None and bar_cache_key is not None and interior:
        key = ("split_interior_v1", bar_cache_key, pit_factor_col, bool(use_slot_clock), _timestamp_seq_digest(interior))
        return list(gate_ctx.get_or_build_meta(
            key, lambda: tuple(_find_split_interior_dates(raw, row_times, interior, pit_factor_col)),
        ))
    return _find_split_interior_dates(raw, row_times, interior, pit_factor_col)


def _gate_find_boundary_cutoffs(
    grid: pd.DataFrame, clock: pd.DataFrame, interior: list[pd.Timestamp], *, bar_cache_key: str | None = None,
) -> list[pd.Timestamp]:
    gate_ctx = get_active_batch_causal_gate_context()
    if gate_ctx is not None and bar_cache_key is not None and interior:
        key = ("boundary_cutoffs_v1", bar_cache_key, _timestamp_seq_digest(interior))
        return list(gate_ctx.get_or_build_meta(
            key, lambda: tuple(_find_boundary_cutoffs(grid, clock, interior)),
        ))
    return _find_boundary_cutoffs(grid, clock, interior)


def _gate_find_dynamic_pool_boundary_cutoffs(
    factor: Any, frame: pd.DataFrame | None, times: pd.Series | None,
    cutoffs: list[pd.Timestamp], interior: list[pd.Timestamp],
    *, bar_cache_key: str | None = None, use_slot_clock: bool = True,
) -> list[pd.Timestamp]:
    gate_ctx = get_active_batch_causal_gate_context()
    if (
        gate_ctx is not None
        and bar_cache_key is not None
        and (pool_sig := gate_ctx.pool_signature(factor)) is not None
        and interior
        and len(cutoffs) >= 2
    ):
        key = ("dyn_pool_boundary_v1", bar_cache_key, pool_sig, bool(use_slot_clock), _timestamp_seq_digest(cutoffs), _timestamp_seq_digest(interior))
        return list(gate_ctx.get_or_build_meta(
            key, lambda: tuple(_find_dynamic_pool_boundary_cutoffs(factor, frame, times, cutoffs, interior)),
        ))
    return _find_dynamic_pool_boundary_cutoffs(factor, frame, times, cutoffs, interior)


def _max_session_ts(frame: pd.DataFrame | None, mask: pd.Series | None = None) -> pd.Timestamp | None:
    if frame is None or frame.empty or "session_id" not in frame.columns:
        return None
    col = frame["session_id"] if mask is None else frame.loc[mask, "session_id"]
    sessions = col.dropna().astype(str)
    return None if sessions.empty else pd.Timestamp(sessions.max()).normalize()


def _probe_bar_key(bar_ctx: Mapping[str, Any]) -> str | None:
    return bar_ctx.get("bar_cache_key") if (bar_ctx.get("clock_cacheable", True) or not bar_ctx["use_slot_clock"]) else None


def _probe_pool_sig(factor: Any, gate_ctx: BatchSharedCausalGateContext | None) -> tuple[Any, ...] | str | None:
    if gate_ctx is None: return None
    return gate_ctx.pool_signature(factor) if _is_dynamic_pool_active(factor) else "static"


def _prepare_bar_window_pair(factor: Any, bars: pd.DataFrame | None, window_raw: pd.DataFrame, calendars: Any, **kw: Any) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    win_in = _prepare_bar_window_input(factor, bars, window_raw, calendars, readonly_output=True, **kw)
    return getattr(factor, "market_bars", None), win_in


def _pristine_bar_pair(
    gate_ctx: BatchSharedCausalGateContext | None, bar_key: str | None,
    fallback_bars: pd.DataFrame | None, fallback_raw: pd.DataFrame, *, strip_cov: bool = True,
) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    if gate_ctx is not None and bar_key is not None and (pair := gate_ctx.checkout_bar(bar_key)) is not None:
        b, g = pair
        if strip_cov and any(k in g.attrs for k in _RAW_COVERAGE_KEYS):
            g.attrs = _strip_coverage_attrs(g.attrs)
        return b, g
    return fallback_bars, fallback_raw


def _eval_cached_bar_pit_int(
    factor: Any, bar_ctx: Mapping[str, Any], src_fn: Any, d: pd.Timestamp, scale_tag: str,
    *, pit_factor_col: str, eval_bar_win: Any, bar_factor_frame: Any, return_unfiltered: bool = False,
    mut_src_fn: Any = None, is_mut_branch: bool = False,
) -> Any:
    gate_ctx, pkey = get_active_batch_causal_gate_context(), _probe_bar_key(bar_ctx)
    pool_sig = _probe_pool_sig(factor, gate_ctx)
    pit_win, raw_times = bar_ctx["pit_win"], bar_ctx["raw_times"]
    if gate_ctx is not None and pkey is not None and pool_sig is not None:
        d_key = _ts_key(d)
        pit_key = (pkey, "pit_int", d_key, pit_win, pit_factor_col, scale_tag, d_key, pool_sig, bool(bar_ctx["use_slot_clock"]))
        if mut_src_fn is not None:
            def _build_pit_quad() -> tuple[pd.DataFrame | None, pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
                p_bars, p_raw = _pristine_bar_pair(gate_ctx, pkey, bar_ctx["bars"], bar_ctx["raw_work"])
                rb, rg = _prepare_bar_window_pair(factor, p_bars, _slice_bar_pit_window(p_raw, raw_times, d, pit_win), bar_ctx["calendars"], pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=d)
                mb, mg = _prepare_bar_window_pair(factor, p_bars, _slice_bar_pit_window(mut_src_fn(), raw_times, d, pit_win), bar_ctx["calendars"], pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=d)
                return rb, rg, mb, mg
            pair = gate_ctx.get_or_build_probe_frames(
                pit_key, _build_pit_quad, kinds=("bars", "grid", "bars", "grid"),
                checkout_idx=((2, 3) if is_mut_branch else (0, 1)),
            )
        else:
            def _build_pit_int() -> tuple[pd.DataFrame | None, pd.DataFrame]:
                p_bars, p_raw = _pristine_bar_pair(gate_ctx, pkey, bar_ctx["bars"], bar_ctx["raw_work"])
                src_df = p_raw if scale_tag == "raw" else src_fn()
                return _prepare_bar_window_pair(factor, p_bars, _slice_bar_pit_window(src_df, raw_times, d, pit_win), bar_ctx["calendars"], pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=d)
            pair = gate_ctx.get_or_build_probe_pair(pit_key, _build_pit_int)
        assert pair is not None and pair[1] is not None
        _bind_bar_context(factor, pair[0], pair[1], bar_ctx["calendars"])
        return _eval_bar_grid_factor_frame(factor, pair[1], bar_factor_frame=bar_factor_frame, return_unfiltered=return_unfiltered)
    return eval_bar_win(_slice_bar_pit_window((mut_src_fn() if is_mut_branch and mut_src_fn is not None else src_fn()), raw_times, d, pit_win), d, return_unfiltered=return_unfiltered)


def _eval_cached_bar_trunc(
    factor: Any, bar_ctx: Mapping[str, Any], fixed_full_in: pd.DataFrame | None, fixed_full_bars: pd.DataFrame | None,
    fixed_times: pd.Series | None, scoped_mask: pd.Series, tau: pd.Timestamp, allowed_stocks: set[str] | None,
    *, pit_enabled: bool, pit_factor_col: str, eval_bar_win: Any, bar_factor_frame: Any, use_probe_cache: bool = True,
) -> pd.DataFrame:
    gate_ctx, pkey = (get_active_batch_causal_gate_context(), _probe_bar_key(bar_ctx)) if use_probe_cache else (None, None)
    allowed_sig = _str_set_digest(allowed_stocks) if (gate_ctx is not None and pkey is not None) else None
    raw_work, bars, calendars = bar_ctx["raw_work"], bar_ctx["bars"], bar_ctx["calendars"]
    def _pre_adj(src_in: pd.DataFrame | None) -> pd.DataFrame | None:
        if not pit_enabled: return None
        assert src_in is not None and fixed_times is not None
        pm = fixed_times.le(tau) & src_in["instrument_id"].isin(allowed_stocks) if allowed_stocks is not None else fixed_times.le(tau)
        return src_in.loc[pm]
    if gate_ctx is not None and pkey is not None and allowed_sig is not None:
        max_k = _ts_key(bar_ctx["terminal_cutoff"] if bar_ctx["use_slot_clock"] else None)
        t_key = (pkey, "1d_trunc", _ts_key(tau), allowed_sig, bool(pit_enabled), pit_factor_col, max_k, bool(bar_ctx["use_slot_clock"]))
        def _build_trunc() -> tuple[pd.DataFrame | None, pd.DataFrame]:
            p_bars, p_raw = _pristine_bar_pair(gate_ctx, pkey, bars, raw_work)
            bl_key = bar_ctx.get("baseline_key")
            bl_pair = gate_ctx.checkout_baseline(bl_key) if (pit_enabled and bl_key is not None) else None
            src_bl_bars, src_bl_in = bl_pair if bl_pair is not None else (fixed_full_bars, fixed_full_in)
            return _prepare_bar_window_pair(
                factor, p_bars, p_raw.loc[scoped_mask].copy(), calendars,
                pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, pit_as_of=(tau if pit_enabled else None),
                pre_adjusted=_pre_adj(src_bl_in), pre_adjusted_bars=(src_bl_bars if pit_enabled else None),
            )
        pair = gate_ctx.get_or_build_probe_pair(t_key, _build_trunc)
        assert pair is not None
        _bind_bar_context(factor, pair[0], pair[1], calendars)
        return _eval_bar_grid_factor_frame(factor, pair[1], bar_factor_frame=bar_factor_frame)
    return eval_bar_win(raw_work.loc[scoped_mask].copy(), tau if pit_enabled else None, pre_adj=_pre_adj(fixed_full_in), pre_bars=(fixed_full_bars if pit_enabled else None))


def _gate_i7_scale_rounds(gate_ctx: BatchSharedCausalGateContext | None, meta_key: tuple[Any, ...] | None, *scale_frames: pd.DataFrame | None) -> tuple[list[dict[Any, float]], bool]:
    if gate_ctx is not None and meta_key is not None:
        def _build() -> tuple[tuple[tuple[tuple[Any, float], ...], ...], bool]:
            rounds, covered = _build_i7_scale_rounds(*scale_frames)
            return tuple(tuple(r.items()) for r in rounds), covered
        stored, covered = gate_ctx.get_or_build_meta(meta_key, _build)
        return [dict(r) for r in stored], covered
    return _build_i7_scale_rounds(*scale_frames)


def _gate_shock_bar_rows(gate_ctx: BatchSharedCausalGateContext | None, src_key: Any, shock_kind: str, sess_id: Any, df: pd.DataFrame, mask: pd.Series, *, pit_factor_col: str | None = None) -> pd.DataFrame:
    if gate_ctx is not None and src_key is not None:
        if (cached := gate_ctx.get_or_build_probe_frame((src_key, "shock", shock_kind, sess_id, _bool_mask_digest(mask), pit_factor_col), lambda: _shock_bar_rows(df, mask, pit_factor_col=pit_factor_col))) is not None:
            return cached
    return _shock_bar_rows(df, mask, pit_factor_col=pit_factor_col)


def _prefix_dynamic_pool_parts(
    pools: Mapping[str, list[str]], max_session_date: pd.Timestamp,
) -> tuple[dict[str, list[str]], list[str]]:
    prefix_pools: dict[str, list[str]] = {}
    for key, stocks in pools.items():
        (start_ts, _, _), = FactorBase._parse_stock_pool_intervals({key: stocks})
        if start_ts <= max_session_date:
            prefix_pools[key] = list(stocks)
    return prefix_pools, sorted({s for ids in prefix_pools.values() for s in ids})


@contextmanager
def _scoped_dynamic_pool_prefix(factor: Any, max_session_date: pd.Timestamp | None, *, require_active: bool = True):
    """Temporarily restrict dynamic-pool factor periods/stocks to those active on or before max_session_date."""
    orig_pools = getattr(factor, "stock_pools_by_period", None)
    if (require_active and not _is_dynamic_pool_active(factor)) or not orig_pools or max_session_date is None:
        yield None
        return
    orig_stocks = factor.all_stocks
    prefix_pools, prefix_stocks = _prefix_dynamic_pool_parts(orig_pools, max_session_date)
    factor.stock_pools_by_period = prefix_pools
    factor.all_stocks = prefix_stocks
    try:
        yield set(prefix_stocks)
    finally:
        factor.stock_pools_by_period = orig_pools
        factor.all_stocks = orig_stocks


def _eval_bar_grid_factor_frame(
    factor: Any, win_in: pd.DataFrame, *, bar_factor_frame: Any, return_unfiltered: bool = False,
) -> Any:
    """Evaluate a bar-grid factor with shared calendar-preserving pool masking for raw/both modes."""
    if not _is_dynamic_pool_active(factor) or win_in.empty or "session_id" not in win_in.columns:
        out = bar_factor_frame(factor.calculate_factor(win_in))
        return (out, out) if return_unfiltered else out
    pool_mask = _gate_pool_mask(factor, win_in)
    mode = getattr(factor, "dynamic_pool_mode", "factor")
    mask_input = mode != "factor"
    calc_in = bar_bridge.mask_bar_grid_out_of_pool(win_in, pool_mask) if mask_input else win_in
    if mask_input and get_active_batch_causal_gate_context() is not None and calc_in.columns.is_unique:
        calc_in = _SafeFrozenFrame.from_dataframe(calc_in).checkout()
    expected = win_in[_BAR_KEYS].reset_index(drop=True)
    expected.attrs = {}
    if mask_input and not pool_mask.any():
        empty = expected.assign(factor_value=np.nan)
        return (empty, empty) if return_unfiltered else empty
    raw_out = bar_factor_frame(factor.calculate_factor(calc_in))
    raw_out.attrs = {}
    aligned, k0_i8, k1_arr = _keys_equal_aligned(expected, raw_out, _BAR_KEYS)
    if aligned and k0_i8 is not None and k1_arr is not None and _pair_keys_unique(k0_i8, k1_arr):
        values = raw_out[[*_BAR_KEYS, "factor_value"]].reset_index(drop=True).copy()
        values.attrs = {}
    else:
        values = expected.merge(raw_out, on=_BAR_KEYS, how="left", validate="one_to_one")
    if return_unfiltered:
        unfiltered = values.copy()
        if "observed" in win_in.columns:
            unobs = ~win_in["observed"].to_numpy(dtype=bool)
            if unobs.any():
                unfiltered.loc[unobs, "factor_value"] = np.nan
        values.loc[~pool_mask, "factor_value"] = np.nan
        return values, unfiltered
    values.loc[~pool_mask, "factor_value"] = np.nan
    return values


def _select_out_of_pool_isolation_sessions(
    factor: Any,
    grid: pd.DataFrame | None,
    times: pd.Series | None,
    priority_cutoffs: list[pd.Timestamp],
    *,
    max_sessions: int = 2,
    panel_mask: np.ndarray | None = None,
) -> list[str]:
    """Select priority isolation sessions (up to max_sessions), appending 1 lag-capable session if needed."""
    if max_sessions <= 0 or grid is None or grid.empty or "session_id" not in grid.columns:
        return []
    pool_mask = panel_mask if panel_mask is not None else _gate_pool_mask(factor, grid)
    obs = grid["observed"].astype(bool).to_numpy() if "observed" in grid.columns else np.ones(len(grid), dtype=bool)
    sessions_col = grid["session_id"].astype(str)
    in_sessions = set(sessions_col.loc[obs & pool_mask].unique())
    out_sessions = set(sessions_col.loc[obs & ~pool_mask].unique())
    eligible = sorted(in_sessions & out_sessions)
    if not eligible:
        return []
    ordered_prio: list[str] = []
    if times is not None and priority_cutoffs:
        ts_to_sess = (
            pd.DataFrame({"_ts": times, "session_id": sessions_col})
            .dropna()
            .drop_duplicates(subset=["_ts"], keep="last")
            .set_index("_ts")["session_id"]
            .to_dict()
        )
        all_sessions = sorted(sessions_col.unique())
        sess_idx = {s: i for i, s in enumerate(all_sessions)}
        for ts in priority_cutoffs:
            s = ts_to_sess.get(ts)
            if s is not None:
                ordered_prio.append(s)
                if sess_idx[s] + 1 < len(all_sessions):
                    ordered_prio.append(all_sessions[sess_idx[s] + 1])
    eligible_set = set(eligible)
    ordered_candidates = list(dict.fromkeys([*(s for s in ordered_prio if s in eligible_set), *eligible]))
    # Keep priority boundary sessions for same-day isolation, while ensuring at least one chosen
    # session is non-terminal with subsequent observed unmasked in-pool rows when available.
    sess_inst = pd.DataFrame({"inst": grid["instrument_id"], "sess": sessions_col})
    last_in_sess = sess_inst.loc[obs & pool_mask].groupby("inst", sort=False, observed=True)["sess"].max().to_dict()
    masked_by_sess = sess_inst.loc[~pool_mask].groupby("sess", sort=False, observed=True)["inst"].agg(set).to_dict()

    def _is_lag_capable(sess: str) -> bool:
        masked = masked_by_sess.get(sess, set())
        return any(last_s > sess and inst not in masked for inst, last_s in last_in_sess.items())

    def _is_reentry_lag_capable(sess: str) -> bool:
        masked = masked_by_sess.get(sess, set())
        return len(masked) >= 2 and any(last_s > sess and inst in masked for inst, last_s in last_in_sess.items())

    chosen = ordered_candidates[:max_sessions]
    lag_in_chosen = [s for s in chosen if _is_lag_capable(s)]
    if lag_in_chosen:
        return [*lag_in_chosen, *(s for s in chosen if s not in lag_in_chosen)]
    for s in ordered_candidates[max_sessions:]:
        if _is_lag_capable(s):
            return [*chosen, s]
    if not any(_is_reentry_lag_capable(s) for s in chosen):
        for s in ordered_candidates[max_sessions:]:
            if _is_reentry_lag_capable(s):
                return [*chosen, s]
    return chosen


@contextmanager
def _without_future_pool_members(
    factor: Any,
    sess_series: pd.Series,
    iso_sess: str,
    excluded_ids: set[Any],
    *,
    extra_future_ids: tuple[str, ...] = (),
):
    """Temporarily exclude masked instruments from dynamic pools strictly after iso_sess.

    Preserves YYYY-MM month keys (local timezone and missing-month expiration) and effective-date
    intervals on or before iso_sess, including pre-window dates queried via get_stock_pool_for_date.
    """
    orig_pools = getattr(factor, "stock_pools_by_period", None)
    if not _is_dynamic_pool_active(factor) or not orig_pools or not excluded_ids:
        yield False
        return
    if sess_series is None or sess_series.empty:
        yield False
        return
    intervals = FactorBase._parse_stock_pool_intervals(orig_pools)
    cf_pools: dict[str, list[str]] = {}

    def _future_members(members: list[str]) -> list[str]:
        kept = [s for s in members if s not in excluded_ids]
        if kept and extra_future_ids:
            kept = [*kept, *(r for r in extra_future_ids if r not in kept)]
        return kept

    if all(isinstance(k, str) and len(k) == 7 for k in orig_pools):
        iso_month = pd.Timestamp(iso_sess).strftime("%Y-%m")
        for period_key, raw_stocks in orig_pools.items():
            members = list(raw_stocks)
            cf_pools[period_key] = members if period_key <= iso_month else _future_members(members)
    else:
        after_ts = pd.Timestamp(iso_sess).normalize() + pd.Timedelta(days=1)
        for idx, (start_ts, end_ts, raw_stocks) in enumerate(intervals):
            members = list(raw_stocks)
            if start_ts < after_ts:
                cf_pools[start_ts.strftime("%Y-%m-%d")] = members
            if end_ts is None or end_ts > after_ts:
                fut_start = max(start_ts, after_ts)
                cf_pools[fut_start.strftime("%Y-%m-%d")] = _future_members(members)
            if end_ts is not None:
                next_start = intervals[idx + 1][0] if idx + 1 < len(intervals) else None
                if next_start is None or end_ts < next_start:
                    cf_pools[end_ts.strftime("%Y-%m-%d")] = []
    factor.stock_pools_by_period = cf_pools
    try:
        yield True
    finally:
        factor.stock_pools_by_period = orig_pools


def _clone_instrument_metadata_attrs(
    attrs: Mapping[str, Any] | None,
    source_id: Any,
    clone_ids: Sequence[Any],
) -> dict[str, Any]:
    """Copy attrs and append cloned instrument_metadata records for synthetic probe instruments."""
    if not attrs:
        return {}
    out = dict(attrs)
    meta = out.get("instrument_metadata")
    if not clone_ids or not isinstance(meta, (list, tuple)):
        return out
    entries = list(meta)
    known = {e.get("instrument_id") for e in entries if isinstance(e, Mapping)}
    base = next(
        (e for e in entries if isinstance(e, Mapping) and str(e.get("instrument_id")) == str(source_id)),
        next((e for e in entries if isinstance(e, Mapping)), None),
    )
    if base is None:
        return out
    for cid in clone_ids:
        if cid not in known:
            entries.append({**base, "instrument_id": cid})
            known.add(cid)
    out["instrument_metadata"] = entries
    return out


def _sync_probe_bar_context(
    bars: pd.DataFrame | None,
    grid: pd.DataFrame,
    calendars: Any,
) -> tuple[pd.DataFrame | None, Any]:
    """Align bars.attrs['instrument_metadata'] and calendars with synthetic probe instruments in grid."""
    if grid.empty or "instrument_id" not in grid.columns:
        return bars, calendars
    grid_ids = list(dict.fromkeys(grid["instrument_id"].tolist()))
    cals_out = calendars
    if isinstance(calendars, Mapping) and calendars:
        missing_cals = [cid for cid in grid_ids if cid not in calendars]
        if missing_cals:
            cals_out = dict(calendars)
            fallback_cal = next(iter(calendars.values()))
            unique_cals = {id(c) for c in calendars.values()}
            if len(unique_cals) == 1 or "timestamp_utc" not in grid.columns:
                for cid in missing_cals:
                    cals_out[cid] = fallback_cal
            else:
                by_inst_ts = {
                    inst: tuple(grp["timestamp_utc"].tolist())
                    for inst, grp in grid.loc[grid["instrument_id"].isin(calendars)].groupby("instrument_id", sort=False)
                }
                for cid in missing_cals:
                    cid_ts = tuple(grid.loc[grid["instrument_id"].eq(cid), "timestamp_utc"].tolist())
                    matched = next((inst for inst, ts in by_inst_ts.items() if ts == cid_ts), None)
                    cals_out[cid] = calendars[matched] if matched is not None else fallback_cal

    bars_out = bars
    if isinstance(bars, pd.DataFrame) and isinstance(bars.attrs.get("instrument_metadata"), (list, tuple)):
        entries = list(bars.attrs["instrument_metadata"])
        known = {e.get("instrument_id") for e in entries if isinstance(e, Mapping)}
        missing_meta = [cid for cid in grid_ids if cid not in known]
        if missing_meta:
            grid_meta = grid.attrs.get("instrument_metadata")
            grid_by_id = (
                {e.get("instrument_id"): e for e in grid_meta if isinstance(e, Mapping)}
                if isinstance(grid_meta, (list, tuple))
                else {}
            )
            fallback_meta = next((e for e in entries if isinstance(e, Mapping)), None)
            for cid in missing_meta:
                if cid in grid_by_id:
                    entries.append(dict(grid_by_id[cid]))
                elif fallback_meta is not None:
                    entries.append({**fallback_meta, "instrument_id": cid})
            bars_out = bars.copy(deep=False)
            bars_out.attrs = {**dict(bars.attrs), "instrument_metadata": entries}
    return bars_out, cals_out


def _augment_counterfactual_refs(
    grid: pd.DataFrame,
    future_keys: pd.DataFrame,
    future_sess: np.ndarray,
    pool_mask: np.ndarray,
    inst_masked: np.ndarray,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Add synthetic unmasked reference rows when counterfactual future pools would collapse below 3 members."""
    if future_keys.empty:
        return grid, ()
    future_unmasked = grid.loc[future_sess & pool_mask & ~inst_masked]
    min_members = int(future_unmasked.groupby("session_id", sort=False)["instrument_id"].nunique().min())
    need = max(0, 3 - min_members)
    if need == 0:
        return grid, ()
    base_inst = str(future_keys["instrument_id"].iloc[0])
    base_rows = grid.loc[grid["instrument_id"].eq(base_inst)].copy()
    if base_rows.empty:
        return grid, ()
    # Strip attrs from temporary inputs before concat: pandas dict equality fails on ndarray values.
    base_rows.attrs = {}
    num_cols = [
        col for col in _numeric_feature_columns(base_rows)
        if not pd.api.types.is_bool_dtype(base_rows[col].dtype)
    ]
    existing = set(grid["instrument_id"].astype(str).unique())
    idx = np.arange(len(base_rows), dtype=float)
    curves = (
        1.0 + 0.07 * np.sin(0.9 * idx + 0.5),
        1.0 + 0.13 * np.cos(0.7 * idx + 0.3),
    )
    grid_clean = grid.copy(deep=False)
    grid_clean.attrs = {}
    parts = [grid_clean]
    ref_ids: list[str] = []
    for k in range(need):
        ref_id = f"__causal_probe_ref_{k}_{base_inst}"
        while ref_id in existing:
            ref_id = f"_{ref_id}"
        existing.add(ref_id)
        ref = base_rows.copy()
        ref.attrs = {}
        ref["instrument_id"] = pd.Series(ref_id, index=ref.index, dtype=object)
        mult = curves[k]
        for col in num_cols:
            if not pd.api.types.is_float_dtype(ref[col].dtype):
                ref[col] = ref[col].astype(float)
            ref[col] = ref[col].to_numpy(dtype=float) * mult
        parts.append(ref)
        ref_ids.append(ref_id)
    aug = pd.concat(parts, ignore_index=True)
    if grid.attrs:
        aug.attrs = _clone_instrument_metadata_attrs(grid.attrs, base_inst, ref_ids)
    return aug, tuple(ref_ids)


def _run_dynamic_pool_union_truncation(
    factor: Any,
    full_frame: pd.DataFrame,
    times: pd.Series,
    cutoffs: list[pd.Timestamp],
    *,
    eval_full_fn: Any,
    eval_trunc_fn: Any,
    state: dict[str, Any],
    rtol: float,
    atol: float,
    eval_trunc_mask_fn: Any = None,
    already_unfiltered: bool = False,
) -> None:
    """Verify unfiltered union values persisted for T-1 reentry, scoped to prefix pool members <= tau."""
    # A raw Panel calculation already precedes the output mask. Keep explicit
    # in-factor membership filters intact for legitimate section statistics.
    with nullcontext() if already_unfiltered else _unfiltered_pool_state(factor):
        union_full_df = eval_full_fn()
        for tau in cutoffs:
            if state["reason"] is not None:
                break
            mask_tau = times.le(tau)
            with _scoped_dynamic_pool_prefix(factor, _max_session_ts(full_frame, mask_tau), require_active=False) as allowed_stocks:
                if not allowed_stocks:
                    continue
                scoped_mask = mask_tau & full_frame["instrument_id"].isin(allowed_stocks)
                if not scoped_mask.any():
                    continue
                if eval_trunc_mask_fn is not None:
                    union_trunc_df = eval_trunc_mask_fn(scoped_mask, tau, allowed_stocks)
                    scoped_keys = full_frame.loc[scoped_mask, _BAR_KEYS]
                else:
                    scoped = full_frame.loc[scoped_mask].copy()
                    union_trunc_df = eval_trunc_fn(scoped, tau, allowed_stocks)
                    scoped_keys = scoped[_BAR_KEYS]
            union_full_slice = scoped_keys.merge(union_full_df, on=_BAR_KEYS, how="left", validate="one_to_one")
            _record_compare(
                state, union_full_slice, union_trunc_df, keys=_BAR_KEYS, cutoff=tau,
                check_type="dynamic_pool_union_truncation", reason="lookahead_truncation_mismatch",
                rtol=rtol, atol=atol,
            )
            del scoped_keys, union_trunc_df, union_full_slice
        del union_full_df


def _append_ghost_out_of_pool_instrument(grid: pd.DataFrame) -> pd.DataFrame:
    """Append one never-in-pool ghost instrument cloning a full calendar grid with all rows masked."""
    if grid.empty or "instrument_id" not in grid.columns:
        return grid
    base_inst = grid.groupby("instrument_id", sort=True, observed=True).size().idxmax()
    base_rows = grid.loc[grid["instrument_id"].eq(base_inst)].copy()
    if base_rows.empty:
        return grid
    existing = set(grid["instrument_id"].astype(str).unique())
    ghost_id = "__causal_probe_oop_0"
    while ghost_id in existing:
        ghost_id = f"_{ghost_id}"
    base_rows.attrs = {}
    inst_dtype = grid["instrument_id"].dtype
    ghost_dtype = object if isinstance(inst_dtype, pd.CategoricalDtype) else inst_dtype
    base_rows["instrument_id"] = pd.Series(ghost_id, index=base_rows.index, dtype=ghost_dtype)
    ghost = bar_bridge.mask_bar_grid_out_of_pool(base_rows, np.zeros(len(base_rows), dtype=bool))
    ghost.attrs = {}
    grid_clean = grid.copy(deep=False)
    grid_clean.attrs = {}
    for col in grid_clean.columns:
        if grid_clean[col].dtype != ghost[col].dtype:
            grid_clean[col] = grid_clean[col].astype(ghost[col].dtype)
    aug = pd.concat([grid_clean, ghost], ignore_index=True)
    if grid.attrs:
        aug.attrs = _clone_instrument_metadata_attrs(grid.attrs, base_inst, (ghost_id,))
    return aug


def _run_dynamic_pool_isolation_probe(
    factor: Any,
    grid: pd.DataFrame,
    times: pd.Series | None,
    priority_cutoffs: list[pd.Timestamp],
    full_df: pd.DataFrame,
    *,
    eval_masked_fn: Any,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
    panel_mask: np.ndarray | None = None,
) -> None:
    """Reject dynamic-pool factors leaking out-of-pool values, row counts, or lagged reentry sections."""
    if grid.empty or "session_id" not in grid.columns:
        return
    pool_mask = panel_mask if panel_mask is not None else _gate_pool_mask(factor, grid)
    mode = getattr(factor, "dynamic_pool_mode", "factor")
    iso_sessions = (
        _select_out_of_pool_isolation_sessions(factor, grid, times, priority_cutoffs, panel_mask=panel_mask)
        if mode == "factor" else []
    )
    # Even a sparse Panel with no mixed session must be invariant to a ghost.
    if mode != "factor" or (panel_mask is not None and not iso_sessions):
        if not pool_mask.any():
            return
        checks.append("dynamic_pool_out_of_pool_isolation")
        ghost_grid = _append_ghost_out_of_pool_instrument(grid)
        ghost_df = eval_masked_fn(ghost_grid)
        in_keys = grid.loc[pool_mask, _BAR_KEYS]
        in_keys.attrs = {}
        cutoff_sess = str(grid.loc[pool_mask, "session_id"].iloc[0])
        _record_compare(
            state,
            in_keys.merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one"),
            in_keys.merge(ghost_df, on=_BAR_KEYS, how="left", validate="one_to_one"),
            keys=_BAR_KEYS, cutoff=pd.Timestamp(cutoff_sess),
            check_type="dynamic_pool_out_of_pool_isolation", reason="out_of_pool_section_contamination",
            rtol=rtol, atol=atol,
        )
        del ghost_grid, ghost_df
        return

    if panel_mask is not None and len(iso_sessions) > 2:
        iso_sessions = [iso_sessions[0], iso_sessions[-1]]
    if not iso_sessions:
        return
    checks.append("dynamic_pool_out_of_pool_isolation")
    sess_series = grid["session_id"].astype(str)

    def masked_input(source: pd.DataFrame, keep: np.ndarray) -> pd.DataFrame:
        # Daily float panels need only replace feature columns. Retain the
        # bridge's dtype-specific NA handling for mixed schemas and Bar.
        if panel_mask is not None and "is_complete" not in source:
            from utils.contracts.factor_bridge import _POOL_MASK_META_COLS
            cols = [c for c in source if c not in _POOL_MASK_META_COLS]
            if all(source[c].dtype == np.float64 for c in cols):
                masked = source.copy(deep=False)
                for c in cols:
                    masked[c] = np.where(keep, source[c], np.nan)
                if "observed" in source:
                    masked["observed"] = source["observed"].where(keep, False)
                return masked
        return bar_bridge.mask_bar_grid_out_of_pool(source, keep)

    def _check_lagged_isolation_subset(
        iso_sess: str,
        sess_hit: np.ndarray,
        future_sess: np.ndarray,
        mask_ids: set[Any],
        target_mask: np.ndarray,
        *,
        precomputed_iso_df: pd.DataFrame | None = None,
    ) -> None:
        if state["reason"] is not None or not mask_ids or not target_mask.any():
            return
        future_keys = grid.loc[target_mask, _BAR_KEYS]
        future_keys.attrs = {}
        inst_masked = grid["instrument_id"].isin(mask_ids).to_numpy()
        local_iso_df = precomputed_iso_df
        if local_iso_df is None:
            sub_grid = masked_input(grid, ~(sess_hit & inst_masked))
            local_iso_df = eval_masked_fn(sub_grid)
            del sub_grid
        future_full = future_keys.merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one")
        future_iso = future_keys.merge(local_iso_df, on=_BAR_KEYS, how="left", validate="one_to_one")
        iso_counts: dict[str, int] = {}
        passed, diff, nan_cnt, samples = _compare_long_values(
            future_full, future_iso, keys=_BAR_KEYS,
            cutoff_label=_format_ts(pd.Timestamp(iso_sess)),
            check_type="dynamic_pool_out_of_pool_isolation", rtol=rtol, atol=atol,
            counts=iso_counts,
        )
        if passed:
            _record_probe_outcome(
                state, "dynamic_pool_out_of_pool_isolation",
                passed=True, diff=diff, nan_cnt=nan_cnt,
                valid_finite_count=int(sum(iso_counts.values())), reason="out_of_pool_section_contamination",
            )
            state["diff"] = _merge_max_diff(state["diff"], diff)
            state["nan"] += nan_cnt
            return
        # If masked instruments reenter strictly after iso_sess, confirm via counterfactual pool
        # excluding mask_ids on session_id > iso_sess so compliant I4 reentry + in-pool
        # cross-section normalization is distinguished from true lagged out-of-pool leaks.
        if (future_sess & pool_mask & inst_masked).any():
            aug_grid, ref_ids = _augment_counterfactual_refs(
                grid, future_keys, future_sess, pool_mask, inst_masked,
            )
            with _without_future_pool_members(
                factor, sess_series, iso_sess, mask_ids, extra_future_ids=ref_ids,
            ) as applied:
                if applied:
                    aug_mask = (
                        aug_grid["session_id"].astype(str).eq(iso_sess).to_numpy()
                        & aug_grid["instrument_id"].isin(mask_ids).to_numpy()
                    )
                    cf_full_df = eval_masked_fn(aug_grid.copy())
                    cf_iso_df = eval_masked_fn(
                        masked_input(aug_grid, ~aug_mask)
                    )
                    _record_compare(
                        state,
                        future_keys.merge(cf_full_df, on=_BAR_KEYS, how="left", validate="one_to_one"),
                        future_keys.merge(cf_iso_df, on=_BAR_KEYS, how="left", validate="one_to_one"),
                        keys=_BAR_KEYS, cutoff=pd.Timestamp(iso_sess),
                        check_type="dynamic_pool_out_of_pool_isolation",
                        reason="out_of_pool_section_contamination",
                        rtol=rtol, atol=atol,
                    )
                    del cf_full_df, cf_iso_df, aug_grid
                    return
        _record_probe_outcome(
            state, "dynamic_pool_out_of_pool_isolation",
            passed=False, diff=diff, nan_cnt=nan_cnt,
            valid_finite_count=int(sum(iso_counts.values())), reason="out_of_pool_section_contamination",
        )
        state["diff"] = _merge_max_diff(state["diff"], diff)
        state["nan"] += nan_cnt
        if state["reason"] is None:
            state["reason"] = "out_of_pool_section_contamination"
        state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])

    for idx, iso_sess in enumerate(iso_sessions):
        if state["reason"] is not None:
            break
        sess_hit = sess_series.eq(iso_sess).to_numpy()
        masked_grid = masked_input(grid, ~(sess_hit & ~pool_mask))
        if idx == 0:
            masked_grid = _append_ghost_out_of_pool_instrument(masked_grid)
        iso_df = eval_masked_fn(masked_grid)
        in_keys = grid.loc[sess_hit & pool_mask, _BAR_KEYS]
        in_keys.attrs = {}
        _record_compare(
            state,
            in_keys.merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one"),
            in_keys.merge(iso_df, on=_BAR_KEYS, how="left", validate="one_to_one"),
            keys=_BAR_KEYS, cutoff=pd.Timestamp(iso_sess),
            check_type="dynamic_pool_out_of_pool_isolation", reason="out_of_pool_section_contamination",
            rtol=rtol, atol=atol,
        )
        if state["reason"] is not None:
            del masked_grid, iso_df
            break
        masked_ids = set(grid.loc[sess_hit & ~pool_mask, "instrument_id"])
        future_sess = sess_series.gt(iso_sess).to_numpy()
        inst_masked = grid["instrument_id"].isin(masked_ids).to_numpy()
        _check_lagged_isolation_subset(
            iso_sess, sess_hit, future_sess, masked_ids, future_sess & pool_mask & ~inst_masked,
            precomputed_iso_df=iso_df,
        )
        del masked_grid, iso_df
        if state["reason"] is not None:
            break
        if len(masked_ids) >= 2:
            reentering = sorted(
                set(grid.loc[future_sess & pool_mask & inst_masked, "instrument_id"]),
                key=str,
            )
            if reentering:
                non_reentering = masked_ids - set(reentering)
                future_pool = future_sess & pool_mask
                if len(reentering) == 1:
                    _check_lagged_isolation_subset(
                        iso_sess, sess_hit, future_sess,
                        non_reentering,
                        future_pool & grid["instrument_id"].isin(reentering).to_numpy(),
                    )
                else:
                    n_bits = (len(reentering) - 1).bit_length()
                    for bit in range(n_bits):
                        g0 = [r for i, r in enumerate(reentering) if not ((i >> bit) & 1)]
                        g1 = [r for i, r in enumerate(reentering) if ((i >> bit) & 1)]
                        _check_lagged_isolation_subset(
                            iso_sess, sess_hit, future_sess,
                            set(g0) | non_reentering,
                            future_pool & grid["instrument_id"].isin(g1).to_numpy(),
                        )
                        if state["reason"] is not None:
                            break
                        _check_lagged_isolation_subset(
                            iso_sess, sess_hit, future_sess,
                            set(g1) | non_reentering,
                            future_pool & grid["instrument_id"].isin(g0).to_numpy(),
                        )
                        if state["reason"] is not None:
                            break


def _find_dynamic_pool_boundary_cutoffs(
    factor: Any,
    frame: pd.DataFrame | None,
    times: pd.Series | None,
    cutoffs: list[pd.Timestamp],
    interior: list[pd.Timestamp],
) -> list[pd.Timestamp]:
    """Return interior cutoffs immediately preceding a dynamic pool membership change."""
    if (
        not _is_dynamic_pool_active(factor)
        or frame is None
        or frame.empty
        or times is None
        or "session_id" not in frame.columns
        or len(cutoffs) < 2
    ):
        return []
    ts_to_sess = (
        pd.DataFrame({"_ts": times, "session_id": frame["session_id"].astype(str)})
        .dropna()
        .drop_duplicates(subset=["_ts"], keep="last")
        .set_index("_ts")["session_id"]
        .to_dict()
    )
    interior_set = set(interior)
    gate_ctx = get_active_batch_causal_gate_context()
    cached_members = (
        gate_ctx.get_pool_members_for_sessions(factor, list(dict.fromkeys(ts_to_sess.values())))
        if gate_ctx is not None
        else None
    )
    found: list[pd.Timestamp] = []
    for idx, ts in enumerate(cutoffs[:-1]):
        if ts not in interior_set:
            continue
        cur_sess, nxt_sess = ts_to_sess.get(ts), ts_to_sess.get(cutoffs[idx + 1])
        if cur_sess is None or nxt_sess is None or cur_sess == nxt_sess:
            continue
        cur_pool = cached_members[cur_sess] if cached_members is not None else set(factor.get_stock_pool_for_date(cur_sess))
        nxt_pool = cached_members[nxt_sess] if cached_members is not None else set(factor.get_stock_pool_for_date(nxt_sess))
        if cur_pool != nxt_pool:
            found.append(ts)
    return found


def _observed_cutoffs_from_frame(
    frame: pd.DataFrame | None,
    clock: pd.DataFrame,
    *,
    factor: Any,
    pit_factor_col: str,
) -> list[pd.Timestamp]:
    """Extract sorted unique clock availability timestamps that have >=1 observed row."""
    if frame is None or frame.empty or clock.empty:
        return []
    obs = frame.loc[_observed_row_mask(frame, pit_factor_col=pit_factor_col)]
    if obs.empty:
        return []
    if set(_BAR_KEYS) <= set(obs.columns):
        if _is_dynamic_pool_active(factor) and "session_id" in obs.columns:
            obs = obs.loc[_gate_pool_mask(factor, obs)]
            if obs.empty:
                return []
        avail = _map_bar_available_at(obs, _clock_avail_map(clock)).dropna()
        return list(pd.DatetimeIndex(avail.drop_duplicates().sort_values()))
    date_col = "date" if "date" in obs.columns else ("timestamp_utc" if "timestamp_utc" in obs.columns else None)
    code_col = next((c for c in ("instrument_id", "code", "stock_code") if c in obs.columns), None)
    if date_col is None:
        return []
    clk_dates = pd.to_datetime(bar_bridge._panel_dates(factor, clock))
    obs_dates = pd.to_datetime(obs[date_col])
    if getattr(clk_dates.dt, "tz", None) is not None and getattr(obs_dates.dt, "tz", None) is None:
        obs_dates = obs_dates.dt.tz_localize(clk_dates.dt.tz)
    elif getattr(clk_dates.dt, "tz", None) is None and getattr(obs_dates.dt, "tz", None) is not None:
        obs_dates = obs_dates.dt.tz_convert("UTC").dt.tz_localize(None)
    clk_dates = clk_dates.dt.as_unit("ns")
    obs_dates = obs_dates.dt.as_unit("ns")
    if code_col is not None:
        clk_keys = pd.MultiIndex.from_arrays([clk_dates, clock["instrument_id"].astype(str)])
        obs_keys = pd.MultiIndex.from_arrays([obs_dates, obs[code_col].astype(str)])
        matched = clock.loc[clk_keys.isin(obs_keys), _AVAILABLE]
    else:
        matched = clock.loc[clk_dates.isin(set(obs_dates)), _AVAILABLE]
    if matched.empty:
        return []
    return list(pd.DatetimeIndex(matched.dropna().drop_duplicates().sort_values()))


def _find_boundary_cutoffs(
    grid: pd.DataFrame,
    clock: pd.DataFrame,
    interior: list[pd.Timestamp],
) -> list[pd.Timestamp]:
    if grid is None or grid.empty or not interior:
        return []
    interior_set = set(interior)
    num_cols = _numeric_feature_columns(grid)
    keyed = grid.merge(clock[[*_BAR_KEYS, _AVAILABLE]], on=_BAR_KEYS, how="inner")
    if keyed.empty:
        return []
    keyed = keyed.sort_values(["instrument_id", "timestamp_utc"])
    is_gap = ~keyed["observed"].astype(bool) if "observed" in keyed else pd.Series(False, index=keyed.index)
    if num_cols:
        is_nan = keyed[num_cols].isna().any(axis=1)
        is_missing = is_gap | is_nan
    else:
        is_missing = is_gap
    found: list[pd.Timestamp] = []
    for _, inst_df in keyed.groupby("instrument_id", sort=False):
        miss_flags = is_missing.loc[inst_df.index].to_numpy(dtype=bool)
        avail_vals = inst_df[_AVAILABLE].tolist()
        for pos, flag in enumerate(miss_flags[:-1]):
            if flag != miss_flags[pos + 1]:
                ts = pd.Timestamp(avail_vals[pos])
                if ts in interior_set and ts not in found:
                    found.append(ts)
    return found


def _find_period_boundary_cutoffs(
    interior: list[pd.Timestamp],
    cutoffs: list[pd.Timestamp] | None = None,
) -> list[pd.Timestamp]:
    """Prioritize trading year ends, then quarter ends, then other month ends."""
    if not interior:
        return []
    interior_set = set(interior)
    seq = cutoffs if cutoffs is not None else interior
    month_ends: list[pd.Timestamp] = []
    for idx, ts in enumerate(seq[:-1]):
        nxt = seq[idx + 1]
        if (ts.year, ts.month) != (nxt.year, nxt.month) and ts in interior_set:
            month_ends.append(ts)
    if cutoffs is None and interior[-1].is_month_end and interior[-1] not in month_ends:
        month_ends.append(interior[-1])
    cal_month_ends = [ts for ts in month_ends if ts.is_month_end]
    trading_only = [ts for ts in month_ends if not ts.is_month_end]
    ordered_cal = list(reversed(cal_month_ends)) if len(cal_month_ends) <= 1 else [
        cal_month_ends[len(cal_month_ends) // 2],
        *reversed(cal_month_ends[: len(cal_month_ends) // 2]),
        *reversed(cal_month_ends[len(cal_month_ends) // 2 + 1 :]),
    ]
    return sorted([*ordered_cal, *reversed(trading_only)],
                  key=lambda ts: (ts.month != 12, ts.month % 3 != 0))


def _norm_day_series(values: pd.Series) -> pd.Series:
    dt = pd.to_datetime(values, errors="coerce")
    if dt.dt.tz is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize()


def _calendar_session_days(cal: Any, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    if cal is None or not hasattr(cal, "sessions") or pd.isna(start) or pd.isna(end):
        return pd.DatetimeIndex([])
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    lo = (lo.tz_localize(None) if lo.tzinfo is not None else lo).normalize()
    hi = (hi.tz_localize(None) if hi.tzinfo is not None else hi).normalize()
    cal_start, cal_end = getattr(cal, "start", None), getattr(cal, "end", None)
    if cal_start is not None:
        cs = pd.Timestamp(cal_start)
        lo = max(lo, (cs.tz_localize(None) if cs.tzinfo is not None else cs).normalize())
    if cal_end is not None:
        ce = pd.Timestamp(cal_end)
        hi = min(hi, (ce.tz_localize(None) if ce.tzinfo is not None else ce).normalize())
    if lo > hi:
        return pd.DatetimeIndex([])
    try:
        raw_sessions = cal.sessions(lo, hi)
    except CalendarCoverageError:
        return pd.DatetimeIndex([])
    cal_sessions = pd.DatetimeIndex(pd.to_datetime(raw_sessions, errors="coerce")).normalize()
    if cal_sessions.tz is not None:
        cal_sessions = cal_sessions.tz_localize(None)
    return cal_sessions.dropna().unique().sort_values()


def _sparse_events(
    raw: pd.DataFrame, times: pd.Series, interior: list[pd.Timestamp],
    factor_col: str, pools: list[pd.Timestamp], periods: list[pd.Timestamp],
    active: list[pd.Timestamp], splits: Sequence[pd.Timestamp] = (),
    *, preferred: Sequence[pd.Timestamp] = (), calendar: Any = None,
) -> dict[str, pd.Timestamp]:
    """Map daily events to their observable cutoff, including intraday bar closes."""
    eligible = {ts for ts in interior if not active or ts >= active[0]}
    pref = {ts for ts in preferred if ts in eligible}
    events = {}
    for name, candidates in (("pool", pools), ("period", periods), ("ex", splits)):
        point = next((ts for ts in candidates if ts in pref), None)
        if point is None:
            point = next((ts for ts in candidates if ts in eligible), None)
        if point is not None:
            events[name] = point

    symbol = next((c for c in ("instrument_id", "code", "stock_code") if c in raw), None)
    price = next((c for c in ("close", "price", "last", "open") if c in raw), None)
    adj_cols = tuple(dict.fromkeys(c for c in (factor_col, "adj_factor") if c))
    adj = next((c for c in adj_cols if c in raw), None)
    if not (price or adj) or not eligible:
        return events
    data = pd.DataFrame({"time": times.array, "symbol": raw[symbol].array if symbol else 0})
    for col in (price, adj):
        if col:
            data[col] = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    data["day"] = raw["session_id"].to_numpy() if "session_id" in raw else data.time.dt.normalize()
    data["day_norm"] = _norm_day_series(data["day"])
    # Build the session axis before filtering observed=False and enrich with the declared calendar.
    valid_days = data.dropna(subset=["time", "day", "day_norm"])
    raw_days = pd.DatetimeIndex(valid_days["day_norm"].unique()).sort_values()
    if calendar is not None and not raw_days.empty:
        cal_days = _calendar_session_days(calendar, raw_days[0], raw_days[-1])
        session_axis = cal_days.union(raw_days).sort_values()
    else:
        session_axis = raw_days
    if "observed" in raw:
        data = data.loc[raw["observed"].fillna(False).to_numpy(dtype=bool)]
    data = data.dropna(subset=["time", "day", "day_norm"]).sort_values("time", kind="stable")
    if data.empty:
        return events
    closes = data.drop_duplicates("day", keep="last").set_index("day").time
    daily = data.drop_duplicates(["symbol", "day"], keep="last")
    previous = daily.groupby("symbol", sort=False)
    if adj and "ex" not in events:
        prior = previous[adj].shift()
        changed = np.isfinite(prior) & np.isfinite(daily[adj]) & daily[adj].ne(prior)
        ex = closes.loc[closes.index.isin(daily.loc[changed, "day"]) & closes.isin(eligible)]
        if not ex.empty:
            ex_pref = ex.loc[ex.isin(pref)] if pref else ex.iloc[0:0]
            events["ex"] = ex_pref.iloc[0] if not ex_pref.empty else ex.iloc[0]
    if price:
        # A previous observation can precede a suspension or full-market gap by several sessions.
        session = pd.Series(session_axis.get_indexer(daily["day_norm"]), index=daily.index)
        adjacent = session.ge(0) & session.groupby(daily.symbol, sort=False).diff().eq(1)
        prior = previous[price].shift()
        ret = daily[price].div(prior.where(adjacent & np.isfinite(prior))).sub(1).abs()
        scores = ret.where(np.isfinite(ret)).groupby(daily.day, sort=False).median()
        scores = scores.loc[(scores > 0) & closes.reindex(scores.index).isin(eligible)]
        if not scores.empty:
            pref_scores = scores.loc[closes.reindex(scores.index).isin(pref)] if pref else scores.iloc[0:0]
            target_scores = pref_scores if not pref_scores.empty else scores
            events["shock"] = closes.loc[target_scores.idxmax()]
    return events


def _bar_period_cutoffs(
    frame: pd.DataFrame, times: pd.Series, cutoffs: list[pd.Timestamp],
) -> list[pd.Timestamp]:
    # A session's last available bar can be stamped at midnight on the next day.
    if "session_id" not in frame:
        return _find_period_boundary_cutoffs(cutoffs[:-1], cutoffs)
    sessions = pd.DataFrame({"day": frame["session_id"].array, "time": times.array})
    ends = sessions.loc[sessions.time.isin(cutoffs)].groupby("day").time.max()
    ends.index = pd.to_datetime(ends.index, errors="coerce")
    ends = ends.loc[ends.index.notna()].sort_values()
    days = ends.index.tolist()
    return [ends.loc[d] for d in _find_period_boundary_cutoffs(days[:-1], days)]


def _initial_truncations(
    interior: list[pd.Timestamp], count: int, rng: np.random.Generator, priority: list[pd.Timestamp],
    *, state: dict[str, Any] | None = None,
) -> list[pd.Timestamp]:
    # Leave one random draw even when several structural boundaries coexist.
    if count == 3 and interior:
        priority = [interior[-1], *[ts for ts in priority if ts != interior[-1]][:1]]
    selected = _select_cutoffs(interior, count, rng, priority=priority)
    if state is not None and count == 3:
        # Capture the draw before active rebalancing can change the tail or anchor.
        state["truncation_draw"] = next((ts for ts in selected if ts not in priority), None)
    return selected


def _build_truncation_priority(
    candidates: Sequence[pd.Timestamp],
    *,
    primary: Sequence[pd.Timestamp] = (),
    secondary: Sequence[pd.Timestamp] = (),
    period: Sequence[pd.Timestamp] = (),
    tail_override: pd.Timestamp | None = None,
) -> list[pd.Timestamp]:
    """Assemble deduplicated truncation priority, reserving a slot for the tail cutoff."""
    tail = tail_override if tail_override is not None else (candidates[-1] if candidates else None)
    ordered: list[pd.Timestamp] = [
        *primary[:1],
        *secondary[:1],
        *([tail] if tail is not None else ()),
        *period[:1],
        *primary[1:],
        *secondary[1:],
    ]
    return list(dict.fromkeys(ordered))


def _select_cutoffs(
    candidates: list[pd.Timestamp],
    count: int,
    rng: np.random.Generator,
    *,
    priority: list[pd.Timestamp] | None = None,
) -> list[pd.Timestamp]:
    if not candidates or count <= 0:
        return []
    chosen: list[pd.Timestamp] = []
    candidate_set = set(candidates)
    for ts in priority or []:
        if ts in candidate_set and ts not in chosen:
            chosen.append(ts)
            if len(chosen) >= count:
                return sorted(chosen)
    remaining = [ts for ts in candidates if ts not in chosen]
    need = min(count - len(chosen), len(remaining))
    if need > 0:
        indices = rng.choice(len(remaining), size=need, replace=False)
        for idx in indices:
            chosen.append(remaining[int(idx)])
    return sorted(chosen)


def _merge_max_diff(current: float | None, candidate: float | None) -> float | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    return max(current, candidate)


def _run_bar_bfill_nan_probe(
    factor: Any,
    full_grid: pd.DataFrame,
    clock: pd.DataFrame,
    probe_tau: pd.Timestamp,
    *,
    rtol: float,
    atol: float,
) -> tuple[bool, bool, float | None, int, list[dict[str, Any]], str | None]:
    """Mask an interior bar row with NaNs to catch bfill() even on dense inputs."""
    from utils.contracts.factor_bridge import bar_factor_frame

    num_cols = _numeric_feature_columns(full_grid)
    if not num_cols or full_grid.empty:
        return True, False, None, 0, [], None
    with_avail = full_grid.merge(clock[[*_BAR_KEYS, _AVAILABLE]], on=_BAR_KEYS, how="inner")
    target_mask = with_avail[_AVAILABLE].eq(probe_tau)
    if not target_mask.any():
        return True, False, None, 0, [], None

    probe_full = with_avail.copy()
    for col in num_cols:
        probe_full[col] = probe_full[col].astype(float)
        probe_full.loc[target_mask, col] = np.nan
    probe_trunc = probe_full.loc[probe_full[_AVAILABLE].le(probe_tau)].copy()
    grid_cols = list(full_grid.columns)

    try:
        full_raw = _eval_bar_grid_factor_frame(factor, probe_full[grid_cols], bar_factor_frame=bar_factor_frame)
        with _scoped_dynamic_pool_prefix(factor, _max_session_ts(probe_trunc)) as allowed_stocks:
            scoped_trunc = (
                probe_trunc.loc[probe_trunc["instrument_id"].isin(allowed_stocks)]
                if allowed_stocks is not None
                else probe_trunc
            )
            trunc_raw = _eval_bar_grid_factor_frame(factor, scoped_trunc[grid_cols], bar_factor_frame=bar_factor_frame)
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return True, False, None, 0, [], f"bfill_nan_probe_skipped:{type(exc).__name__}"

    trunc_keys = probe_trunc[_BAR_KEYS]
    del probe_full, with_avail
    full_slice = trunc_keys.merge(full_raw, on=_BAR_KEYS, how="left", validate="one_to_one")
    trunc_slice = trunc_keys.merge(trunc_raw, on=_BAR_KEYS, how="left", validate="one_to_one")
    del full_raw, trunc_raw, probe_trunc
    passed, diff, nan_cnt, samples = _compare_long_values(
        full_slice,
        trunc_slice,
        keys=_BAR_KEYS,
        cutoff_label=_format_ts(probe_tau),
        check_type="bfill_nan_probe",
        rtol=rtol,
        atol=atol,
    )
    return passed, True, diff, nan_cnt, samples, None


_PROBE_HIGH = 1e5
_PROBE_SPREAD_EXP = 1.5
_PROBE_PHI = 0.6180339887498949
_PROBE_PLASTIC = 0.7548776662466927


def _probe_multiplier(idx: int, n_syms: int, mode: str, *, bit: int = 0) -> float:
    if mode in ("bit_pos", "bit_neg"):
        u = ((idx * _PROBE_PHI) + (bit * _PROBE_PLASTIC)) % 1.0
        is_high = bool((idx >> bit) & 1)
    elif mode in ("parity_pos", "parity_neg"):
        u = (idx * _PROBE_PHI) % 1.0
        is_high = bool(idx & 1)
    elif mode in ("half_pos", "half_neg"):
        u = (idx * _PROBE_PLASTIC) % 1.0
        is_high = idx >= (n_syms // 2)
    else:
        raise ValueError(f"Unsupported future factor probe mode: {mode!r}")
    pos = mode.endswith("_pos")
    exp = u if pos else (1.0 - u)
    high = is_high if pos else (not is_high)
    return 2.0 * (10.0 ** (_PROBE_SPREAD_EXP * exp)) * (_PROBE_HIGH if high else 1.0)


_ORTHOGONAL_PROBE_MODES = ("parity_pos", "parity_neg", "half_pos", "half_neg")


def _perturb_future_factor(
    frame: pd.DataFrame,
    future_mask: pd.Series,
    factor_col: str,
    *,
    mode: str = "parity_pos",
    uniform_scale: float | None = None,
    scale_map: Mapping[Any, float] | None = None,
    prepared: tuple[np.ndarray, np.ndarray, np.ndarray, list[Any]] | None = None,
) -> bool:
    if factor_col not in frame.columns or not future_mask.any():
        return False
    if prepared is not None and scale_map is not None:
        base, positions, codes, labels = prepared
        scales = np.asarray([scale_map.get(label, 2.) for label in labels] + [2.])
        values = base.copy()
        values[positions] *= scales[codes]
        frame[factor_col] = values
        return True
    numeric = pd.to_numeric(frame[factor_col], errors="coerce")
    valid = future_mask & numeric.notna() & np.isfinite(numeric) & numeric.gt(0)
    if not valid.any():
        return False
    frame[factor_col] = numeric.astype(float)
    if uniform_scale is not None:
        frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * float(uniform_scale)
        return True
    sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in frame.columns), None)
    if scale_map is not None:
        if not scale_map or sym_col is None:
            frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * 2.0
            return True
        resolved_map = scale_map
    else:
        unique_syms = (
            sorted(frame.loc[valid, sym_col].dropna().unique().tolist(), key=str)
            if sym_col is not None
            else []
        )
        n_syms = len(unique_syms)
        if n_syms <= 1 or sym_col is None:
            frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * 2.0
            return True
        resolved_map = {sym: _probe_multiplier(idx, n_syms, mode) for idx, sym in enumerate(unique_syms)}
    row_scales = frame.loc[valid, sym_col].astype(object).map(resolved_map).fillna(2.0).astype(float)
    frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * row_scales
    return True


def _ordered_active_future_syms(
    base_slice: pd.DataFrame,
    valid_raw_syms: list[Any],
    *,
    time_col: str,
) -> list[Any]:
    if base_slice.empty or not valid_raw_syms or "instrument_id" not in base_slice.columns:
        return []
    fv = pd.to_numeric(base_slice["factor_value"], errors="coerce")
    finite_mask = fv.notna() & np.isfinite(fv) & base_slice["instrument_id"].notna()
    if not finite_mask.any():
        return []
    valid_by_key = {str(sym): sym for sym in valid_raw_syms}
    cols = ["instrument_id", time_col] if time_col in base_slice.columns else ["instrument_id"]
    active_df = base_slice.loc[finite_mask, cols].copy()
    active_df["_fv"] = fv.loc[finite_mask].astype(float)
    active_df["_sym_key"] = active_df["instrument_id"].astype(str)
    active_df = active_df.loc[active_df["_sym_key"].isin(valid_by_key)]
    if active_df.empty:
        return []
    rep_by_key = active_df.groupby("_sym_key", sort=False)["_fv"].median().to_dict()
    first_cs_map: dict[str, float] = {}
    if time_col in active_df.columns:
        cs_counts = active_df.groupby(time_col, sort=True)["_sym_key"].nunique()
        multi_times = cs_counts.index[cs_counts >= 2]
        if len(multi_times) > 0:
            first_cs_map = (
                active_df.loc[active_df[time_col] == multi_times[0]]
                .groupby("_sym_key", sort=False)["_fv"]
                .median()
                .to_dict()
            )
    ordered_keys = sorted(
        rep_by_key,
        key=lambda k: (float(rep_by_key[k]), float(first_cs_map.get(k, rep_by_key[k])), k),
    )
    return [valid_by_key[k] for k in ordered_keys]


def _run_future_factor_probe(
    raw: pd.DataFrame,
    future_mask: pd.Series,
    pit_factor_col: str,
    probe_tau: pd.Timestamp,
    *,
    keys: list[str],
    eval_probe_fn: Any,
    base_slice_fn: Any,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> None:
    if pit_factor_col not in raw.columns or not future_mask.any():
        return
    numeric = pd.to_numeric(raw[pit_factor_col], errors="coerce")
    valid = future_mask & numeric.notna() & np.isfinite(numeric) & numeric.gt(0)
    if not valid.any():
        return
    checks.append("future_factor_probe")
    base_slice = base_slice_fn()

    sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in raw.columns), None)
    valid_syms = raw.loc[valid, sym_col].dropna().unique().tolist() if sym_col is not None else []
    all_syms = sorted(valid_syms, key=str)
    n_valid = len(all_syms)
    ordered_active = _ordered_active_future_syms(base_slice, valid_syms, time_col=keys[0])
    m = len(ordered_active)
    active_keys = {str(sym) for sym in ordered_active}
    inactive_syms = [sym for sym in all_syms if str(sym) not in active_keys]
    k = len(inactive_syms)

    # Reuse only the input row mapping. Every round still evaluates its own scale map.
    prepared = None
    if keys == ["date", "instrument_id"] and sym_col and n_valid > 1 and numeric.dtype == np.float64:
        positions = np.flatnonzero(valid.to_numpy(dtype=bool))
        codes, labels = pd.factorize(raw[sym_col].iloc[positions], sort=False)
        prepared = numeric.to_numpy(), positions, codes, labels.tolist()

    def _run_round(
        *,
        mode: str = "parity_pos",
        uniform_scale: float | None = None,
        scale_map: Mapping[Any, float] | None = None,
    ) -> bool:
        mutated = raw.copy(deep=keys != ["date", "instrument_id"])
        _perturb_future_factor(
            mutated,
            future_mask,
            pit_factor_col,
            mode=mode,
            uniform_scale=uniform_scale,
            scale_map=scale_map, prepared=prepared,
        )
        _record_compare(
            state,
            eval_probe_fn(mutated),
            base_slice,
            keys=keys,
            cutoff=probe_tau,
            check_type="future_factor_probe",
            reason="lookahead_future_factor_probe_mismatch",
            rtol=rtol,
            atol=atol,
        )
        del mutated
        return state["reason"] is not None

    def _split_scale_map(
        active_mode: str, *, bit: int = 0, inactive_mode: str | None = None
    ) -> dict[Any, float]:
        # Merge inactive orthogonal scales first so ordered_active takes precedence.
        scales: dict[Any, float] = {}
        if inactive_syms and inactive_mode is not None:
            n_inact = max(k, 2)
            scales.update(
                {sym: _probe_multiplier(j, n_inact, inactive_mode) for j, sym in enumerate(inactive_syms)}
            )
        scales.update(
            {sym: _probe_multiplier(idx, m, active_mode, bit=bit) for idx, sym in enumerate(ordered_active)}
        )
        return scales

    def _run_all_syms_orthogonal() -> bool:
        modes = _ORTHOGONAL_PROBE_MODES[:2] if n_valid == 2 else _ORTHOGONAL_PROBE_MODES
        for mode in modes:
            scale_map = {sym: _probe_multiplier(idx, n_valid, mode) for idx, sym in enumerate(all_syms)}
            if _run_round(mode=mode, scale_map=scale_map):
                return True
        return False

    # 1. True single valid input: uniform x2.0 is complete (no cross-symbol dependence).
    if n_valid <= 1 or sym_col is None:
        _run_round(uniform_scale=2.0)
        return

    # 2. Multi-symbol valid input with <=1 active output: run bounded full-pool orthogonal probes
    #    so rank-then-mask / hidden cross-symbol leaks cannot hide behind uniform x2.0.
    if m <= 1:
        _run_all_syms_orthogonal()
        return

    # 3. 2 <= m <= 64: deterministic log2(m)-bit binary separation on ordered_active (with cycling
    #    orthogonal perturbation on any inactive_syms), plus full-pool fallback only when k > 0.
    if m <= 64:
        n_bits = (m - 1).bit_length()
        round_idx = 0
        for bit in range(n_bits):
            for mode in ("bit_pos", "bit_neg"):
                inact_mode = _ORTHOGONAL_PROBE_MODES[round_idx % 4] if k > 0 else None
                round_idx += 1
                if _run_round(
                    mode=mode,
                    scale_map=_split_scale_map(mode, bit=bit, inactive_mode=inact_mode),
                ):
                    return
        if k > 0:
            _run_all_syms_orthogonal()
        return

    # 4. m > 64: O(1) bounded 4-round orthogonal separation along output-sorted ordered_active,
    #    perturbing any inactive_syms within the same 4 rounds (never leaving them at 1.0).
    for mode in _ORTHOGONAL_PROBE_MODES:
        if _run_round(
            mode=mode,
            scale_map=_split_scale_map(mode, inactive_mode=mode if k > 0 else None),
        ):
            return


_POWER_OF_TWO_EXPONENTS_LT1 = (-4, -3, -2, -1)
_POWER_OF_TWO_EXPONENTS_GT1 = (1, 2, 3, 4)


def _draw_global_factor_scale_spec(
    raw: pd.DataFrame | Callable[[], pd.DataFrame], pit_factor_col: str, rng: np.random.Generator,
    *, gate_ctx: BatchSharedCausalGateContext | None = None, meta_key: tuple[Any, ...] | None = None,
) -> tuple[dict[Any, float] | float | None, str | None, bool]:
    """Draw exact power-of-2 global scale spec from rng without mutating raw."""
    def _scan_meta() -> tuple[bool, str | None, tuple[Any, ...]]:
        df = raw() if callable(raw) else raw
        if pit_factor_col not in df.columns or df.empty: return False, None, ()
        numeric = pd.to_numeric(df[pit_factor_col], errors="coerce")
        valid = numeric.notna() & np.isfinite(numeric) & numeric.gt(0)
        if not valid.any(): return False, None, ()
        if (scol := next((c for c in ("instrument_id", "code", "stock_code") if c in df.columns), None)) is None: return True, None, ()
        return True, scol, tuple(sorted(df.loc[valid, scol].dropna().unique().tolist(), key=str))
    has_valid, sym_col, valid_syms = gate_ctx.get_or_build_meta(meta_key, _scan_meta) if (gate_ctx is not None and meta_key is not None) else _scan_meta()
    if not has_valid: return None, None, False
    if sym_col is None: return float(np.ldexp(1.0, int(rng.choice(_POWER_OF_TWO_EXPONENTS_GT1)))), None, True
    return {sym: float(np.ldexp(1.0, int(rng.choice(_POWER_OF_TWO_EXPONENTS_LT1 if idx % 2 == 0 else _POWER_OF_TWO_EXPONENTS_GT1)))) for idx, sym in enumerate(valid_syms)}, sym_col, True


def _apply_global_factor_scale_spec(raw: pd.DataFrame, pit_factor_col: str, sym_col: str | None, scale_spec: dict[Any, float] | float) -> pd.DataFrame:
    numeric = pd.to_numeric(raw[pit_factor_col], errors="coerce")
    valid = numeric.notna() & np.isfinite(numeric) & numeric.gt(0)
    mutated = raw.copy(deep="date" not in raw)
    _perturb_future_factor(mutated, valid, pit_factor_col, **({"uniform_scale": float(scale_spec)} if sym_col is None else {"scale_map": scale_spec}))
    return mutated


def _mutate_global_factor_scale(raw: pd.DataFrame, pit_factor_col: str, rng: np.random.Generator) -> tuple[pd.DataFrame | None, bool]:
    """Scale the entire factor column by exact powers of 2 per stock (eliminating 1-ULP rank flips)."""
    scale_spec, sym_col, ok = _draw_global_factor_scale_spec(raw, pit_factor_col, rng)
    return (_apply_global_factor_scale_spec(raw, pit_factor_col, sym_col, scale_spec), True) if (ok and scale_spec is not None) else (None, False)


def _run_global_factor_scale_probe(
    raw: pd.DataFrame, pit_factor_col: str, base_full: pd.DataFrame, *,
    keys: list[str] | None, cutoff: pd.Timestamp, eval_probe_fn: Any, rng: np.random.Generator,
    state: dict[str, Any], checks: list[str], rtol: float, atol: float,
    mutated_override: tuple[pd.DataFrame | None, bool] | None = None,
) -> pd.DataFrame | None:
    """Verify PIT outputs are invariant to per-stock exact power-of-2 scaling of the factor column."""
    mutated, ok = mutated_override if mutated_override is not None else _mutate_global_factor_scale(raw, pit_factor_col, rng)
    if not ok or mutated is None:
        return None
    checks.append("global_factor_scale_probe")
    _record_compare(
        state, base_full, eval_probe_fn(mutated), keys=keys, cutoff=cutoff,
        check_type="global_factor_scale_probe", reason="lookahead_global_factor_scale_mismatch", rtol=rtol, atol=atol,
    )
    return mutated


def _split_segment_signatures(
    raw: pd.DataFrame, row_times: pd.Series, target_ts: set[pd.Timestamp], pit_factor_col: str,
) -> dict[pd.Timestamp, tuple[float, tuple[float, ...]]]:
    if not target_ts or raw.empty or pit_factor_col not in raw.columns:
        return {}
    sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in raw.columns), None)
    f_num = pd.to_numeric(raw[pit_factor_col], errors="coerce")
    valid = f_num.notna() & np.isfinite(f_num) & f_num.gt(0)
    if not valid.any() or sym_col is None:
        return {}
    order_col = "date" if "date" in raw.columns else ("timestamp_utc" if "timestamp_utc" in raw.columns else None)
    valid_pos = np.flatnonzero(valid.to_numpy(dtype=bool))
    sub = raw.iloc[valid_pos][[sym_col, *([order_col] if order_col else [])]].reset_index(drop=True).copy()
    sub["_f_num"] = f_num.to_numpy(dtype=float)[valid_pos]
    sub["_row_t"] = pd.DatetimeIndex(row_times)[valid_pos]
    sub = sub.sort_values([sym_col, *([order_col] if order_col else ["_row_t"])], kind="mergesort")
    sub["_last_f"] = sub.groupby(sym_col, sort=False)["_f_num"].transform("last")
    diff = sub.loc[(sub["_f_num"] != sub["_last_f"]) & sub["_row_t"].isin(target_ts)].copy()
    if diff.empty:
        return {}
    log_ratio = np.log(diff["_f_num"] / diff["_last_f"])
    diff["_abs_log_ratio"] = np.abs(log_ratio)
    diff["_ratio_bucket"] = np.round(log_ratio, 9)
    return {
        pd.Timestamp(ts): (float(grp["_abs_log_ratio"].max()), tuple(sorted(grp["_ratio_bucket"].unique().tolist())))
        for ts, grp in diff.groupby("_row_t", sort=False)
    }


def _find_split_interior_dates(
    raw: pd.DataFrame, row_times: pd.Series, interior: list[pd.Timestamp], pit_factor_col: str,
) -> list[pd.Timestamp]:
    """Return interior timestamps differing from terminal factor, prioritizing distinct |log(f_t/f_T)| segments."""
    if not interior:
        return []
    ts_stats = _split_segment_signatures(raw, row_times, set(interior), pit_factor_col)
    if not ts_stats:
        return []
    seg_buckets: dict[tuple[float, ...], tuple[float, list[pd.Timestamp]]] = {}
    for ts_p in interior:
        if ts_p not in ts_stats:
            continue
        score, sig = ts_stats[ts_p]
        if sig not in seg_buckets:
            seg_buckets[sig] = (score, [])
        seg_buckets[sig][1].append(ts_p)
    by_score_desc = sorted(seg_buckets.keys(), key=lambda s: (-seg_buckets[s][0], s))
    ordered_sigs = (
        [by_score_desc[0], by_score_desc[-1], *by_score_desc[1:-1]]
        if len(by_score_desc) >= 2 and by_score_desc[-1] != by_score_desc[0]
        else list(by_score_desc)
    )
    seg_queues: list[list[pd.Timestamp]] = []
    for sig in ordered_sigs:
        ts_list = seg_buckets[sig][1]
        mid = len(ts_list) // 2
        seg_queues.append([ts_list[mid], *ts_list[mid + 1 :], *reversed(ts_list[:mid])])
    out: list[pd.Timestamp] = []
    depth = max(len(q) for q in seg_queues)
    for pos in range(depth):
        for q in seg_queues:
            if pos < len(q):
                out.append(q[pos])
    return out


def _distinct_split_sample_cutoffs(
    raw: pd.DataFrame, row_times: pd.Series, pit_cutoffs: list[pd.Timestamp],
    pit_candidates: list[pd.Timestamp], split_set: set[pd.Timestamp], pit_factor_col: str, limit: int,
) -> list[pd.Timestamp]:
    base = [d for d in pit_cutoffs if d in split_set]
    extra_cands = [d for d in pit_candidates if d in split_set and d not in base]
    if not extra_cands or len(base) >= limit:
        return base[:limit]
    sigs = _split_segment_signatures(raw, row_times, set(base) | set(extra_cands), pit_factor_col)
    seen_sigs = {sigs[d][1] for d in base if d in sigs}
    for d in extra_cands:
        sig = sigs.get(d, (0.0, ()))[1]
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            base.append(d)
            if len(base) >= limit:
                break
    return base[:limit]


_I7_DYADIC_EXPONENTS: tuple[int, ...] = tuple(e for k in range(1, 13) for e in (-k, k))
_I7_EXTREME_EXPONENTS: tuple[int, ...] = tuple(e for k in range(12, 0, -1) for e in (-k, k))
_I7_SCALE_BASE = len(_I7_DYADIC_EXPONENTS)
_I7_MAX_SYMBOLS = _I7_SCALE_BASE ** 3
_I7_NEG_DESC: tuple[int, ...] = tuple(-k for k in range(12, 0, -1))
_I7_POS_DESC: tuple[int, ...] = tuple(k for k in range(12, 0, -1))
_I7_NEG_ASC: tuple[int, ...] = tuple(-k for k in range(1, 13))
_I7_POS_ASC: tuple[int, ...] = tuple(k for k in range(1, 13))


def _build_i7_scale_rounds(*dfs: pd.DataFrame | None) -> tuple[list[dict[Any, float]], bool]:
    """Build <=3 exact power-of-2 rounds covering <=13,824 symbols uniquely with bidirectional scaling."""
    syms_set: set[Any] = set()
    for df in dfs:
        if df is None or df.empty:
            continue
        sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in df.columns), None)
        if sym_col is not None:
            syms_set.update(df[sym_col].dropna().unique().tolist())
    n = len(syms_set)
    if n == 0:
        return [{}], True
    if n > _I7_MAX_SYMBOLS:
        return [], False
    syms = sorted(syms_set, key=str)
    if n <= _I7_SCALE_BASE:
        return [
            {sym: float(np.ldexp(1.0, _I7_EXTREME_EXPONENTS[idx])) for idx, sym in enumerate(syms)},
            {sym: float(np.ldexp(1.0, -_I7_EXTREME_EXPONENTS[idx])) for idx, sym in enumerate(syms)},
        ], True
    if n <= 2 * 12 * 12:
        pairs: list[tuple[int, int]] = []
        for pair_idx in range(0, 12, 2):
            for e1 in (_I7_NEG_ASC[pair_idx], _I7_NEG_ASC[pair_idx + 1]):
                for e0 in _I7_POS_DESC:
                    pairs.append((e0, e1))
            for e1 in (_I7_POS_ASC[pair_idx], _I7_POS_ASC[pair_idx + 1]):
                for e0 in _I7_NEG_DESC:
                    pairs.append((e0, e1))
        return [
            {sym: float(np.ldexp(1.0, pairs[idx][0])) for idx, sym in enumerate(syms)},
            {sym: float(np.ldexp(1.0, pairs[idx][1])) for idx, sym in enumerate(syms)},
        ], True
    pool = _I7_EXTREME_EXPONENTS if n <= 6 * (12 ** 3) else (*_I7_EXTREME_EXPONENTS, -13, 13, -14, 14)
    triples: list[tuple[int, int, int]] = []
    for e2 in pool:
        for e1 in pool:
            for e0 in pool:
                if (e0 > 0 and e1 > 0 and e2 > 0) or (e0 < 0 and e1 < 0 and e2 < 0):
                    continue
                triples.append((e0, e1, e2))
                if len(triples) >= n:
                    break
            if len(triples) >= n:
                break
        if len(triples) >= n:
            break
    rounds = [
        {sym: float(np.ldexp(1.0, triples[idx][r])) for idx, sym in enumerate(syms)}
        for r in range(3)
    ]
    return rounds, True


def _has_finite_obs(frame: pd.DataFrame | None, *, wide: bool) -> bool:
    if frame is None or frame.empty:
        return False
    if wide:
        return bool(np.isfinite(_panel_to_float_array(frame)).any())
    if "factor_value" not in frame.columns:
        return False
    return bool(np.isfinite(pd.to_numeric(frame["factor_value"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)).any())


def _has_price_or_volume_columns(*dfs: pd.DataFrame | None) -> bool:
    pv_cols = (*ADJUSTABLE_PRICE_FIELDS, "volume")
    return any(df is not None and any(col in df.columns for col in pv_cols) for df in dfs)


def _apply_i7_price_volume_scale(
    df: pd.DataFrame, scale_map: Mapping[Any, float] | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Scale OHLC/price columns by exact 2^m k_i and volume by 1/k_i, requiring >=1 changed finite value."""
    price_cols = [col for col in ADJUSTABLE_PRICE_FIELDS if col in df.columns]
    has_vol = "volume" in df.columns
    if not price_cols and not has_vol:
        return df, False
    sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in df.columns), None)
    scaled = df.copy(deep="date" not in df)
    default_scale = float(np.ldexp(1.0, _I7_DYADIC_EXPONENTS[0]))
    if sym_col is None or not scale_map:
        scales = pd.Series(default_scale, index=scaled.index, dtype=float)
    else:
        scales = scaled[sym_col].astype(object).map(scale_map).fillna(default_scale).astype(float)
    perturbed = False
    for col in price_cols:
        num = pd.to_numeric(scaled[col], errors="coerce")
        old_arr = num.to_numpy(dtype=float, na_value=np.nan)
        new_arr = (num * scales).to_numpy(dtype=float, na_value=np.nan)
        perturbed = perturbed or bool((np.isfinite(old_arr) & np.isfinite(new_arr) & (new_arr != old_arr)).any())
        scaled[col] = new_arr
    if has_vol:
        vol = pd.to_numeric(scaled["volume"], errors="coerce")
        old_arr = vol.to_numpy(dtype=float, na_value=np.nan)
        new_arr = (vol / scales).to_numpy(dtype=float, na_value=np.nan)
        perturbed = perturbed or bool((np.isfinite(old_arr) & np.isfinite(new_arr) & (new_arr != old_arr)).any())
        scaled["volume"] = new_arr
    if not perturbed:
        return df, False
    return scaled, True


def _declared_price_scale_invariant(factor: Any) -> bool | None:
    try:
        return effective_factor_contract(factor).price_scale_invariant
    except (TypeError, ValueError):
        return None


def _measure_price_scale_invariant(
    factor: Any, *, pit_cutoffs: list[pd.Timestamp], scale_frames: tuple[pd.DataFrame | None, ...],
    eval_pit_pair_fn: Any, eval_full_scaled_fn: Any, full_out: pd.DataFrame,
    state: dict[str, Any], checks: list[str], cutoff_label: str, rtol: float, atol: float, wide: bool = False,
    scale_rounds_override: tuple[list[dict[Any, float]], bool] | None = None,
) -> bool | None:
    """Measure I7 price-scale invariance via sampled PIT anchors + base-24 dyadic (P*k_i, V/k_i) rounds."""
    checks.append("price_scale_invariant_probe")
    cmp_fn = _compare_wide_panels if wide else (lambda a, e, **kw: _compare_long_values(a, e, keys=_BAR_KEYS, **kw))
    declared_psi = _declared_price_scale_invariant(factor)

    def _record_i7_fail(diff_v: float | None, nan_v: int, samples_v: list[dict[str, Any]]) -> bool:
        if declared_psi is True:
            state["diff"], state["nan"] = _merge_max_diff(state["diff"], diff_v), state["nan"] + nan_v
            state["samples"].extend(samples_v[: max(0, 5 - len(state["samples"]))])
            state["reason"] = "lookahead_price_scale_invariant_contract_mismatch"
        return False

    for d in pit_cutoffs:
        pair = eval_pit_pair_fn(d)
        if pair is None:
            continue
        ok_d, diff_d, nan_d, samples_d = cmp_fn(pair[0], pair[1], cutoff_label=_format_ts(d), check_type="price_scale_invariant_probe", rtol=rtol, atol=atol)
        if not ok_d:
            return _record_i7_fail(diff_d, nan_d, samples_d)

    if not _has_finite_obs(full_out, wide=wide):
        return None
    scale_rounds, covered = scale_rounds_override if scale_rounds_override is not None else _build_i7_scale_rounds(*scale_frames)
    if not covered or not scale_rounds:
        return None
    if not _has_price_or_volume_columns(*scale_frames):
        return True
    has_obs = False
    for s_map in scale_rounds:
        scaled_out = eval_full_scaled_fn(s_map)
        if scaled_out is None:
            return None
        ok_s, diff_s, nan_s, samples_s = cmp_fn(scaled_out, full_out, cutoff_label=cutoff_label, check_type="price_scale_invariant_probe", rtol=rtol, atol=atol)
        if not ok_s:
            return _record_i7_fail(diff_s, nan_s, samples_s)
        has_obs = has_obs or _has_finite_obs(full_out, wide=wide) or _has_finite_obs(scaled_out, wide=wide)
    return True if has_obs else None


def _sync_bars_factor_col(
    bars: pd.DataFrame | None, source_grid: pd.DataFrame, pit_factor_col: str,
) -> pd.DataFrame | None:
    if bars is None:
        return None
    mut_bars = bars.copy(deep=False)
    mut_bars.attrs = dict(getattr(bars, "attrs", {}) or {})
    if pit_factor_col in mut_bars.columns and pit_factor_col in source_grid.columns and not mut_bars.empty:
        aligned, k0_i8, k1_arr = _keys_equal_aligned(mut_bars, source_grid, _BAR_KEYS)
        if aligned and k0_i8 is not None and k1_arr is not None and _pair_keys_unique(k0_i8, k1_arr):
            mut_bars[pit_factor_col] = source_grid[pit_factor_col].to_numpy(copy=True)
            return mut_bars
        if "observed" in source_grid.columns:
            obs_src = source_grid.loc[source_grid["observed"]]
            obs_aligned, ok0, ok1 = _keys_equal_aligned(mut_bars, obs_src, _BAR_KEYS)
            if obs_aligned and ok0 is not None and ok1 is not None and _pair_keys_unique(ok0, ok1):
                mut_bars[pit_factor_col] = obs_src[pit_factor_col].to_numpy(copy=True)
                return mut_bars
        src = source_grid[[*_BAR_KEYS, pit_factor_col]].copy(deep=False)
        src.attrs = {}
        bkeys = mut_bars[_BAR_KEYS].copy(deep=False)
        bkeys.attrs = {}
        mut_bars[pit_factor_col] = bkeys.merge(
            src, on=_BAR_KEYS, how="left", validate="many_to_one",
        )[pit_factor_col].to_numpy()
    return mut_bars


def _bind_bar_context(factor: Any, window_bars: pd.DataFrame | None, window_input: pd.DataFrame, calendars: Any) -> None:
    if window_bars is not None and calendars is not None:
        bar_bridge._remember_market_bars(factor, window_bars, window_input, calendars)
    else:
        if window_bars is not None:
            factor.market_bars = window_bars
        factor.market_bar_grid = window_input
    factor.last_raw_data = window_input


def _build_interior_pit_pts(
    pit_candidates: list[pd.Timestamp],
    period_cutoffs: list[pd.Timestamp],
    active_tau: pd.Timestamp | None,
    trunc_cutoffs: list[pd.Timestamp],
    *,
    n_pit_samples: int = 3,
    active: list[pd.Timestamp] | None = None,
) -> list[pd.Timestamp]:
    """Prefer active split, month-end and midpoint probes. Honor the requested PIT sample budget."""
    limit = max(3, n_pit_samples)
    splits, periods = pit_candidates, period_cutoffs
    fallback = []
    if active is not None:
        valid = set(active)
        splits = [ts for ts in pit_candidates if ts in valid]
        periods = [ts for ts in period_cutoffs if ts in valid]
        fallback = [ts for ts in trunc_cutoffs if ts in valid] + active[:limit]
    # PIT scale probes must still catch branches on pit_as_of.is_month_end
    # when the trading year/quarter ends before the calendar month does.
    if active and any(ts.is_month_start for ts in periods) and not any(ts.is_month_end for ts in periods):
        # Session close may be stamped after midnight on the first of the month.
        periods = [*[ts for ts in _find_period_boundary_cutoffs(active) if ts.is_month_end], *periods]
    periods = sorted(periods, key=lambda ts: not ts.is_month_end)
    midpoint = [active_tau] if active_tau is not None else []
    # Keep sparse probes for mismatch detection even if they have no finite pairs.
    return list(dict.fromkeys([
        *splits[:1], *periods[:1], *midpoint, *splits[1:limit], *fallback,
        *pit_candidates[:limit], *period_cutoffs[:1], *trunc_cutoffs,
    ]))[:limit]


def _run_interior_global_scale_checks(
    pts: list[pd.Timestamp], *, keys: list[str] | None, eval_raw_fn: Any, eval_mut_fn: Any,
    state: dict[str, Any], rtol: float, atol: float, on_cutoff_compared: Any = None,
) -> list[pd.Timestamp]:
    """Verify the selected interior PIT points against global factor scaling and return executed cutoffs.

    Threat-model boundary (/ Option A): maintains O(1) calls while catching
    the 8 leak families, unconditional/per-row/split-interval pseudo-PIT, and generalized conditional
    pit_as_of cheats (including natural month-end boundaries); deliberately sparse single-cutoff
    logic bombs (triggering at 1 hidden cutoff out of T) are explicitly excluded.
    """
    executed: list[pd.Timestamp] = []
    for d in pts:
        executed.append(d)
        raw_out = eval_raw_fn(d)
        mut_out = eval_mut_fn(d)
        _record_compare(
            state, raw_out, mut_out, keys=keys, cutoff=d, interior_pit=True,
            check_type="global_factor_scale_probe", reason="lookahead_global_factor_scale_mismatch", rtol=rtol, atol=atol,
        )
        if on_cutoff_compared is not None:
            on_cutoff_compared(d, raw_out)
        del raw_out, mut_out
        if state["reason"] is not None:
            break
    return executed


def _make_single_anchor_panel_reader(
    factor: Any, full_clock: pd.DataFrame, bars_df: pd.DataFrame, grid_df: pd.DataFrame,
    raw_cals: Any, freq_canon: str, *, pit_as_of: pd.Timestamp | None = None,
):
    """Wrap a dynamic_pit=False prefetched reader so panel reads preserve cutoff pit_as_of attrs."""
    base_reader = slot_replay.make_prefetched_bar_reader(
        full_clock, bars_df, grid_df, raw_cals, freq_canon, slot=getattr(factor, "slot", None),
        metadata_for_fn=bar_bridge._metadata_for, fallback_reader=bar_bridge._read_slot_bars_uncached,
        raw_coverage_attrs_fn=bar_bridge._raw_coverage_attrs, dynamic_pit=False,
    )

    def _reader(self: Any, *, execution: bool = False, expected: Any = None, as_of: Any = None):
        wb, wg, cals = base_reader(self, execution=execution, expected=expected, as_of=as_of)
        if not execution:
            active = getattr(self, "_slot_input_window", None)
            resolved_as_of = as_of if as_of is not None else (active[1] if active is not None else pit_as_of)
            if resolved_as_of is not None:
                ts = pd.Timestamp(resolved_as_of)
                wb.attrs["pit_as_of"] = ts
                wg.attrs["pit_as_of"] = ts
        return wb, wg, cals

    return _reader


def _slice_last_sessions_raw(
    raw_df: pd.DataFrame, session_series: pd.Series, pit_window: int | None,
) -> pd.DataFrame:
    """Keep only the last ``pit_window`` sessions already present in ``raw_df``."""
    if pit_window is None or raw_df.empty:
        return raw_df
    if len(session_series) == len(raw_df):
        sess = pd.Series(pd.DatetimeIndex(session_series), index=range(len(raw_df)))
    else:
        sess = session_series.loc[raw_df.index].reset_index(drop=True)
    unique_sessions = sorted(sess.unique())
    if len(unique_sessions) <= pit_window:
        return raw_df
    keep_from = unique_sessions[-pit_window]
    sliced = raw_df.iloc[np.flatnonzero(sess.ge(keep_from).to_numpy(dtype=bool))].copy()
    if getattr(raw_df, "attrs", None):
        sliced.attrs = dict(raw_df.attrs)
    return sliced


def _nan_probe_columns(df: pd.DataFrame, pit_factor_col: str) -> list[str]:
    cols = _numeric_feature_columns(df)
    non_factor = [col for col in cols if col != pit_factor_col]
    return non_factor if non_factor else cols


def _set_panel_raw_data(factor: Any, window_raw: pd.DataFrame) -> None:
    try:
        factor.last_raw_data = window_raw
    except Exception:
        pass


def _is_target_only_omission(
    full_all: pd.DataFrame,
    full_slice: pd.DataFrame,
    trunc_df: pd.DataFrame,
    time_col: str,
    tau: pd.Timestamp,
    key_avail: pd.DataFrame | None = None,
) -> bool:
    if not full_slice.empty or full_all.empty or trunc_df.empty:
        return False
    if key_avail is not None and _AVAILABLE not in full_all.columns and set(_BAR_KEYS) <= set(full_all.columns) and set(_BAR_KEYS) <= set(trunc_df.columns):
        full_all = full_all.merge(key_avail, on=_BAR_KEYS, how="left", validate="many_to_one")
        trunc_df = trunc_df.merge(key_avail, on=_BAR_KEYS, how="left", validate="many_to_one")
        time_col = _AVAILABLE
    return bool((pd.to_datetime(trunc_df[time_col]) == tau).all() and (pd.to_datetime(full_all[time_col]) > tau).all())


def _effective_pit_enabled(factor: Any) -> bool:
    return bool(getattr(factor, "pit_enabled", False)) or (
        getattr(getattr(factor, "slot", None), "adjustment_policy", None) == "dynamic_pit"
    )


def _gate_pit_factor_column(factor: Any) -> str:
    if getattr(factor, "slot", None) is not None:
        return str(bar_bridge._slot_factor_column(factor))
    return str(getattr(factor, "pit_factor_column", "factor"))


def _clock_avail_map(clock: pd.DataFrame) -> pd.DataFrame:
    return clock[[*_BAR_KEYS, _AVAILABLE]].drop_duplicates(subset=_BAR_KEYS)


def _map_bar_available_at(frame: pd.DataFrame, key_avail: pd.DataFrame) -> pd.Series:
    aligned, k0_i8, k1_arr = _keys_equal_aligned(frame, key_avail, _BAR_KEYS)
    if aligned and k0_i8 is not None and k1_arr is not None and _pair_keys_unique(k0_i8, k1_arr):
        return pd.to_datetime(key_avail[_AVAILABLE]).reset_index(drop=True)
    fkeys = frame[_BAR_KEYS].copy(deep=False)
    fkeys.attrs = {}
    ka = key_avail.copy(deep=False)
    ka.attrs = {}
    return pd.to_datetime(fkeys.merge(ka, on=_BAR_KEYS, how="left", validate="one_to_one")[_AVAILABLE])


_RAW_COVERAGE_KEYS = ("raw_coverage_start_utc", "raw_coverage_end_utc", "raw_coverage_by_instrument", "raw_coverage_by_key")
_CONTRACT_ATTR_KEYS = (*_RAW_COVERAGE_KEYS, "pit_as_of", "price_scale", "price_adjusted", "price_adjustment_mode", "calendar_hash", "instrument_metadata", "session_view")


class _InputAttrsTamperedError(RuntimeError):
    """Raised when calculate_factor mutates input causal/coverage attrs in place."""


def _object_series_or_index_eq(a: pd.Series | pd.Index, b: pd.Series | pd.Index) -> bool:
    return len(a) == len(b) and all(_contract_attr_eq(x, y) for x, y in zip(a.tolist(), b.tolist()))


def _contract_attr_eq(a: object, b: object) -> bool:
    if a is b: return True
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return len(a) == len(b) and all(k in b and _contract_attr_eq(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(_contract_attr_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.names is not None:
            return all(_contract_attr_eq(a[name], b[name]) for name in a.dtype.names)
        if a.dtype.hasobject:
            return all(_contract_attr_eq(x, y) for x, y in zip(a.flat, b.flat))
        if a.dtype.kind in ("f", "c", "m", "M"):
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    if isinstance(a, pd.Index) and isinstance(b, pd.Index):
        if type(a) is not type(b) or a.dtype != b.dtype or a.names != b.names:
            return False
        if isinstance(a, pd.MultiIndex):
            return (
                all(_contract_attr_eq(a.get_level_values(i), b.get_level_values(i)) for i in range(a.nlevels))
                if any(a.get_level_values(i).dtype == object for i in range(a.nlevels))
                else a.equals(b)
            )
        return _object_series_or_index_eq(a, b) if a.dtype == object else a.equals(b)
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        if (
            a.dtype != b.dtype
            or not _contract_attr_eq(a.name, b.name)
            or not _contract_attr_eq(a.index, b.index)
            or not _contract_attr_eq(getattr(a, "attrs", {}), getattr(b, "attrs", {}))
        ):
            return False
        return _object_series_or_index_eq(a, b) if a.dtype == object else a.equals(b)
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
        if (
            not _contract_attr_eq(a.columns, b.columns)
            or not _contract_attr_eq(a.index, b.index)
            or not _contract_attr_eq(getattr(a, "attrs", {}), getattr(b, "attrs", {}))
        ):
            return False
        if list(a.dtypes) != list(b.dtypes):
            return False
        if any(dt == object for dt in a.dtypes):
            return all(_contract_attr_eq(a.iloc[:, i], b.iloc[:, i]) for i in range(a.shape[1]))
        return a.equals(b)
    if isinstance(a, pd.Timestamp) and isinstance(b, pd.Timestamp):
        return (pd.isna(a) and pd.isna(b)) or a == b
    try:
        if pd.isna(a) and pd.isna(b): return True
    except (TypeError, ValueError):
        pass
    return pit_replay._attrs_equal(a, b)


def _clone_object_1d(seq: list[Any]) -> np.ndarray:
    arr = np.empty(len(seq), dtype=object)
    for i, x in enumerate(seq):
        arr[i] = _clone_attr_value(x)
    return arr


def _clone_attr_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {k: _clone_attr_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_attr_value(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_clone_attr_value(x) for x in val)
    if isinstance(val, np.ndarray):
        if val.dtype.names is not None:
            out = val.copy()
            for name in val.dtype.names:
                if val[name].dtype.hasobject:
                    out[name] = _clone_attr_value(val[name])
            return out
        if val.dtype.hasobject:
            out = np.empty(val.shape, dtype=object)
            out_flat = out.flat
            for i, x in enumerate(val.flat):
                out_flat[i] = _clone_attr_value(x)
            return out
        return val.copy()
    if isinstance(val, pd.MultiIndex):
        return pd.MultiIndex.from_arrays(
            [_clone_attr_value(val.get_level_values(i)) for i in range(val.nlevels)],
            names=val.names,
        )
    if isinstance(val, pd.Index):
        if val.dtype == object:
            return pd.Index(_clone_object_1d(val.tolist()), dtype=object, tupleize_cols=False, name=val.name)
        return val.copy(deep=True)
    if isinstance(val, pd.Series):
        if val.dtype == object:
            out = pd.Series(
                _clone_object_1d(val.tolist()),
                index=_clone_attr_value(val.index),
                dtype=object,
                name=val.name,
            )
        else:
            out = val.copy(deep=True)
            if val.index.dtype == object or isinstance(val.index, pd.MultiIndex):
                out.index = _clone_attr_value(val.index)
        if getattr(val, "attrs", None):
            out.attrs = _clone_attr_value(dict(val.attrs))
        return out
    if isinstance(val, pd.DataFrame):
        out = val.copy(deep=True)
        for idx, dt in enumerate(val.dtypes):
            if dt == object:
                out.isetitem(idx, pd.Series(_clone_object_1d(val.iloc[:, idx].tolist()), index=out.index, dtype=object))
        if val.index.dtype == object or isinstance(val.index, pd.MultiIndex):
            out.index = _clone_attr_value(val.index)
        if val.columns.dtype == object or isinstance(val.columns, pd.MultiIndex):
            out.columns = _clone_attr_value(val.columns)
        if getattr(val, "attrs", None):
            out.attrs = _clone_attr_value(dict(val.attrs))
        return out
    return copy.deepcopy(val)


def _snapshot_contract_attrs(attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    return {k: _clone_attr_value(attrs[k]) for k in _CONTRACT_ATTR_KEYS if attrs and k in attrs}


def _verify_and_restore_attrs(before: dict[str, Any], attrs: dict[str, Any] | None) -> bool:
    cur = {k: attrs[k] for k in _CONTRACT_ATTR_KEYS if attrs and k in attrs}
    changed = len(before) != len(cur) or any(k not in cur or not _contract_attr_eq(v, cur[k]) for k, v in before.items())
    if changed and isinstance(attrs, dict):
        for k in _CONTRACT_ATTR_KEYS:
            if k in before: attrs[k] = _clone_attr_value(before[k])
            else: attrs.pop(k, None)
    return changed


@contextmanager
def _guard_contract_attrs(factor: Any):
    """Reject and revert in-place mutations to causal/coverage attrs during factor calls."""
    if not isinstance(factor, FactorBase) or type(factor).calculate_factor is FactorBase.calculate_factor:
        yield
        return
    inst_dict = getattr(factor, "__dict__", {})
    had_own, orig_attr, orig_calc = "calculate_factor" in inst_dict, inst_dict.get("calculate_factor"), factor.calculate_factor

    def _guarded(data: pd.DataFrame) -> pd.DataFrame:
        bars = getattr(factor, "market_bars", None)
        snap_d = _snapshot_contract_attrs(getattr(data, "attrs", None))
        snap_b = _snapshot_contract_attrs(getattr(bars, "attrs", None)) if isinstance(bars, pd.DataFrame) else None
        pools = getattr(factor, "stock_pools_by_period", None)
        out = orig_calc(data)
        if getattr(factor, "stock_pools_by_period", None) is not pools:
            raise ValueError("Factor changed stock_pools_by_period during verification")
        d_bad = _verify_and_restore_attrs(snap_d, getattr(data, "attrs", None))
        cur_bars = getattr(factor, "market_bars", None)
        b_bad = snap_b is not None and (cur_bars is not bars or _verify_and_restore_attrs(snap_b, getattr(cur_bars, "attrs", None)))
        if d_bad or b_bad:
            if b_bad and cur_bars is not bars and isinstance(bars, pd.DataFrame):
                factor.market_bars = bars
                _verify_and_restore_attrs(snap_b, getattr(bars, "attrs", None))
            raise _InputAttrsTamperedError("lookahead_input_attrs_tampered")
        return out

    factor.calculate_factor = _guarded
    try: yield
    finally:
        if had_own: factor.calculate_factor = orig_attr
        else: getattr(factor, "__dict__", {}).pop("calculate_factor", None)


_FORBIDDEN_FACTOR_DB_METHODS = frozenset({
    "calculate_factor",
    "reduce_intraday_session",
    "calculate_daily_from_reduced",
    "init_incremental_state",
    "step_incremental",
    "_get_cache_inputs",
    "_get_prepared_stock_chunk_spec",
    "_get_rebalance_pool_spec",
})
_GUARDED_FACTOR_DB_METHODS = (
    *_FORBIDDEN_FACTOR_DB_METHODS,
    "_get_raw_data_for_factor",
    "_fetch_market_bars",
)


@contextmanager
def _guard_side_channel_db_reads(factor: Any, guard_state: Any | None):
    """Wrap factor hooks so computation DB reads fail closed and swallowed trips re-raise."""
    inst_dict = getattr(factor, "__dict__", None)
    if guard_state is None or not isinstance(inst_dict, dict):
        yield
        return
    saved_methods: list[tuple[str, bool, Any]] = []
    for name in _GUARDED_FACTOR_DB_METHODS:
        orig_fn = getattr(factor, name, None)
        if not callable(orig_fn):
            continue
        had_own = name in inst_dict
        saved_methods.append((name, had_own, inst_dict.get(name)))
        is_forbidden = name in _FORBIDDEN_FACTOR_DB_METHODS

        def _make_wrapper(fn=orig_fn, forbid=is_forbidden):
            def _guarded(*args: Any, **kwargs: Any) -> Any:
                if forbid:
                    with forbidden_factor_db_read(factor):
                        return fn(*args, **kwargs)
                try:
                    return fn(*args, **kwargs)
                finally:
                    if guard_state.tripped:
                        raise SideChannelDbReadError("unverifiable_side_channel_db_read")

            return _guarded

        setattr(factor, name, _make_wrapper())
    swapped_extra_conns = _wrap_factor_conn_attrs(factor)
    try:
        yield
    finally:
        _restore_factor_conn_attrs(swapped_extra_conns)
        for name, had_own, orig_attr in reversed(saved_methods):
            if had_own:
                setattr(factor, name, orig_attr)
            else:
                inst_dict.pop(name, None)


def _strip_coverage_attrs(attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (attrs or {}).items() if k not in _RAW_COVERAGE_KEYS}


def _rebuild_raw_coverage(frame: pd.DataFrame) -> dict[str, Any]:
    from utils.contracts.csv_reader import _record_raw_coverage

    cov = frame.copy(deep=False)
    cov.attrs = {}
    _record_raw_coverage(cov)
    return {k: cov.attrs[k] for k in _RAW_COVERAGE_KEYS if k in cov.attrs}


def _prefilter_bar_time_range(frame: pd.DataFrame, ts_min: int, ts_max: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    ts_i8 = _extract_datetime_i8(frame["timestamp_utc"])
    if ts_i8 is None:
        return frame
    mask = (ts_i8 >= ts_min) & (ts_i8 <= ts_max)
    return frame if bool(mask.all()) else frame.loc[mask]


def _filter_by_bar_keys(frame: pd.DataFrame, key_frame: pd.DataFrame) -> pd.DataFrame:
    """Filter frame to rows whose _BAR_KEYS appear in key_frame without constructing MultiIndex."""
    if frame.empty or key_frame.empty:
        return frame.iloc[:0].copy()
    orig_attrs = getattr(frame, "attrs", None)
    f_plain = frame.copy(deep=False)
    f_plain.attrs = {}
    k_plain = key_frame[_BAR_KEYS].copy(deep=False)
    k_plain.attrs = {}
    k_i8 = _extract_datetime_i8(k_plain["timestamp_utc"])
    if k_i8 is not None and not bool((k_i8 == _NAT_I64).any()) and f_plain["timestamp_utc"].dtype == k_plain["timestamp_utc"].dtype:
        cand = _prefilter_bar_time_range(f_plain, int(k_i8.min()), int(k_i8.max()))
    else:
        cand = f_plain
    if cand.empty:
        out = frame.iloc[:0].copy()
    else:
        aligned, _, _ = _keys_equal_aligned(cand, k_plain, _BAR_KEYS)
        if aligned:
            out = cand.copy()
        else:
            dedup_keys = k_plain.drop_duplicates()
            joined = cand[_BAR_KEYS].merge(dedup_keys.assign(_keep=True), on=_BAR_KEYS, how="left", validate="many_to_one")
            out = cand.loc[joined["_keep"].notna().to_numpy(dtype=bool)].copy()
    if orig_attrs:
        out.attrs = dict(orig_attrs)
    return out


def _slice_window_bars(
    bars: pd.DataFrame | None, window_raw: pd.DataFrame, *, sync_from_raw: bool = True,
) -> pd.DataFrame | None:
    if bars is None:
        return None
    orig_attrs = getattr(bars, "attrs", None)
    bars_plain = bars.copy(deep=False)
    bars_plain.attrs = {}
    raw_plain = window_raw.copy(deep=False)
    raw_plain.attrs = {}
    obs_raw = raw_plain.loc[raw_plain["observed"]] if "observed" in raw_plain.columns else raw_plain
    if obs_raw.empty or bars_plain.empty:
        window_bars = bars_plain.iloc[:0].copy()
    else:
        sync_cols = [col for col in bars_plain.columns if col not in _BAR_KEYS and col in raw_plain.columns] if sync_from_raw else []
        k_i8 = _extract_datetime_i8(obs_raw["timestamp_utc"])
        if k_i8 is not None and not bool((k_i8 == _NAT_I64).any()) and bars_plain["timestamp_utc"].dtype == obs_raw["timestamp_utc"].dtype:
            cand = _prefilter_bar_time_range(bars_plain, int(k_i8.min()), int(k_i8.max()))
        else:
            cand = bars_plain
        aligned, k0_i8, k1_arr = _keys_equal_aligned(cand, obs_raw, _BAR_KEYS)
        if aligned and (not sync_cols or (k0_i8 is not None and k1_arr is not None and _pair_keys_unique(k0_i8, k1_arr))):
            window_bars = cand.copy()
            for col in sync_cols:
                window_bars[col] = obs_raw[col].to_numpy(copy=True)
        elif cand.empty:
            window_bars = bars_plain.iloc[:0].copy()
        elif sync_cols:
            right = obs_raw[[*_BAR_KEYS, *sync_cols]].copy(deep=False)
            right.attrs = {}
            joined = cand[_BAR_KEYS].merge(
                right[_BAR_KEYS].assign(_rpos=np.arange(len(right), dtype=np.int64)),
                on=_BAR_KEYS, how="left", validate="many_to_one",
            )
            rpos = joined["_rpos"].to_numpy()
            hit_mask = ~np.isnan(rpos)
            window_bars = cand.loc[hit_mask].copy()
            matched_rpos = rpos[hit_mask].astype(np.intp)
            for col in sync_cols:
                window_bars[col] = right[col].take(matched_rpos).to_numpy()
        else:
            dedup_keys = obs_raw[_BAR_KEYS].drop_duplicates().copy(deep=False)
            dedup_keys.attrs = {}
            joined = cand[_BAR_KEYS].merge(
                dedup_keys.assign(_keep=True), on=_BAR_KEYS, how="left", validate="many_to_one",
            )
            window_bars = cand.loc[joined["_keep"].notna().to_numpy(dtype=bool)].copy()
    if orig_attrs is not None:
        window_bars.attrs = _strip_coverage_attrs(orig_attrs)
        if any(k in orig_attrs for k in _RAW_COVERAGE_KEYS):
            window_bars.attrs.update(_rebuild_raw_coverage(window_bars))
    return window_bars


def _prepare_bar_window_input(
    factor: Any, bars: pd.DataFrame | None, window_raw: pd.DataFrame, calendars: Any,
    *, pit_enabled: bool, pit_factor_col: str, pit_as_of: Any = None,
    pre_adjusted: pd.DataFrame | None = None, pre_adjusted_bars: pd.DataFrame | None = None,
    readonly_output: bool = False,
) -> pd.DataFrame:
    from utils.pit import ADJUSTABLE_PRICE_FIELDS
    from utils.price_adjustment import adjust_signal_grid_prices

    window_bars = (
        _slice_window_bars(pre_adjusted_bars, window_raw, sync_from_raw=False)
        if pre_adjusted_bars is not None
        else _slice_window_bars(bars, window_raw)
    )
    slot = getattr(factor, "slot", None)
    adjust_bars = getattr(getattr(slot, "bar_feed", None), "adjust_signal_bars", None)
    resolved_as_of = pit_as_of if pit_as_of is not None else (
        pd.to_datetime(window_raw["timestamp_utc"]).max() if not window_raw.empty and "timestamp_utc" in window_raw.columns else None
    )
    if pre_adjusted is not None:
        window_input = pre_adjusted.copy()
        if pre_adjusted_bars is None and pit_enabled and callable(adjust_bars) and window_bars is not None:
            expected_insts = list(window_raw["instrument_id"].unique()) if "instrument_id" in window_raw.columns and not window_raw.empty else []
            window_insts = list(window_bars["instrument_id"].unique()) if "instrument_id" in window_bars.columns and not window_bars.empty else []
            window_bars = adjust_bars(window_bars, as_of_utc=resolved_as_of, instruments=expected_insts or window_insts)
        elif window_bars is not None and resolved_as_of is not None and "pit_as_of" in getattr(window_bars, "attrs", {}):
            window_bars.attrs = {**dict(window_bars.attrs), "pit_as_of": resolved_as_of}
        if resolved_as_of is not None and hasattr(window_input, "attrs"):
            window_input.attrs = {**dict(getattr(window_input, "attrs", {}) or {}), "pit_as_of": resolved_as_of}
    elif pit_enabled and callable(adjust_bars) and window_bars is not None:
        expected_insts = set(window_raw["instrument_id"].unique()) if "instrument_id" in window_raw.columns and not window_raw.empty else set()
        window_insts = set(window_bars["instrument_id"].unique()) if "instrument_id" in window_bars.columns and not window_bars.empty else set()
        if readonly_output and window_raw.columns.is_unique and not window_raw.empty and set(_BAR_KEYS) <= set(window_raw.columns):
            adj_cols = [c for c in (*ADJUSTABLE_PRICE_FIELDS, "volume", "factor", "money") if c in window_bars.columns and c in window_raw.columns and c not in _BAR_KEYS]
            raw_sub = pd.DataFrame({c: window_raw[c]._values for c in (*_BAR_KEYS, *adj_cols)}, index=window_raw.index, copy=False)
            raw_sub.attrs = dict(getattr(window_raw, "attrs", {}) or {})
            orig_bars = window_bars
            window_bars, adj_part = slot_replay._apply_dynamic_pit_slice(
                factor, slot, orig_bars, raw_sub, resolved_as_of, expected_insts, window_insts,
            )
            if len(adj_part) == len(window_raw) and adj_part.index.equals(window_raw.index):
                adj_set = set(adj_cols)
                cols_map = {c: (adj_part[c]._values if c in adj_set and c in adj_part.columns else window_raw[c]._values) for c in window_raw.columns}
                for c in adj_part.columns:
                    if c not in cols_map:
                        cols_map[c] = adj_part[c]._values
                window_input = pd.DataFrame(cols_map, index=window_raw.index, copy=False)
                window_input.attrs = dict(getattr(adj_part, "attrs", {}) or {})
            else:
                window_bars, window_input = slot_replay._apply_dynamic_pit_slice(
                    factor, slot, orig_bars, window_raw.copy(deep=False), resolved_as_of, expected_insts, window_insts,
                )
        else:
            window_bars, window_input = slot_replay._apply_dynamic_pit_slice(
                factor, slot, window_bars, window_raw.copy(deep=False), resolved_as_of, expected_insts, window_insts,
            )
    elif pit_enabled:
        window_input = adjust_signal_grid_prices(window_raw, factor_column=pit_factor_col, pit_as_of=resolved_as_of)
    else:
        raw_plain = window_raw.copy(deep=False)
        raw_plain.attrs = _strip_coverage_attrs(getattr(window_raw, "attrs", None))
        window_input = raw_plain if readonly_output else raw_plain.copy()
    if hasattr(window_input, "attrs"):
        window_input.attrs = _strip_coverage_attrs(window_input.attrs)
        if window_bars is not None:
            window_input.attrs.update({k: window_bars.attrs[k] for k in _RAW_COVERAGE_KEYS if k in window_bars.attrs})
        elif any(k in getattr(window_raw, "attrs", {}) for k in _RAW_COVERAGE_KEYS):
            obs = window_raw.loc[window_raw["observed"]] if "observed" in window_raw.columns else window_raw
            window_input.attrs.update(_rebuild_raw_coverage(obs))
    _bind_bar_context(factor, window_bars, window_input, calendars)
    return window_input


def _is_target_only_omission_wide(
    full_panel: pd.DataFrame,
    full_slice: pd.DataFrame,
    trunc_panel: pd.DataFrame,
    tau: pd.Timestamp,
) -> bool:
    if not full_slice.empty or full_panel.empty or trunc_panel.empty:
        return False
    tau_full = _ts_like_index(tau, full_panel.index)
    tau_trunc = _ts_like_index(tau, trunc_panel.index)
    return bool((pd.to_datetime(trunc_panel.index) == tau_trunc).all() and (pd.to_datetime(full_panel.index) > tau_full).all())


def _run_panel_bfill_nan_probe(
    factor: Any,
    raw_data: pd.DataFrame,
    date_col: str,
    probe_tau: pd.Timestamp,
    *,
    rtol: float,
    atol: float,
    apply_pit: bool = False,
    mask_dates: pd.Series | None = None,
) -> tuple[bool, bool, float | None, int, list[dict[str, Any]], str | None]:
    pit_factor_col = _gate_pit_factor_column(factor)
    num_cols = _nan_probe_columns(raw_data, pit_factor_col)
    if not num_cols or raw_data.empty:
        return True, False, None, 0, [], None
    dates = mask_dates if mask_dates is not None else pd.to_datetime(raw_data[date_col])
    target_mask = dates.eq(probe_tau)
    if not target_mask.any():
        return True, False, None, 0, [], None

    probe_full = raw_data.copy(deep=False)
    for col in num_cols:
        probe_full[col] = probe_full[col].astype(float)
        probe_full.loc[target_mask, col] = np.nan

    try:
        if apply_pit:
            probe_full = probe_full.copy()
            _set_panel_raw_data(factor, probe_full)
            full_in = pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, probe_full, None)
        else:
            full_in = probe_full
        full_panel = _eval_panel_wide_raw(factor, full_in)
        if apply_pit:
            # Slice the single-anchor frame so legitimate non-I7 factors stay on one scale while bfill() still leaks.
            full_ts = pd.to_datetime(full_in[date_col])
            adj_dates = (
                full_ts.map(dict(zip(pd.to_datetime(probe_full[date_col]), dates)))
                if mask_dates is not None
                else full_ts
            )
            trunc_in = full_in.loc[adj_dates.le(probe_tau)].copy()
            trunc_in.attrs = pit_replay._clip_coverage_attrs(
                {**dict(getattr(full_in, "attrs", {}) or {}), "pit_as_of": probe_tau},
                trunc_in,
                probe_tau,
            )
            _set_panel_raw_data(factor, trunc_in)
        else:
            trunc_in = probe_full.loc[dates.le(probe_tau)].copy()
            _set_panel_raw_data(factor, trunc_in)
        trunc_panel = factor._normalize_factor_dataframe(factor.calculate_factor(trunc_in), trunc_in)
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return True, False, None, 0, [], f"bfill_nan_probe_skipped:{type(exc).__name__}"

    tau_idx = _ts_like_index(probe_tau, full_panel.index) if not full_panel.empty else probe_tau
    full_slice = full_panel.loc[full_panel.index <= tau_idx] if not full_panel.empty else full_panel
    min_rows = int(getattr(type(factor), "MIN_REQUIRED_ROWS", 0) or 0)
    if apply_pit and trunc_panel.empty and min_rows > 0 and len(trunc_in) < min_rows <= len(full_in):
        return True, False, None, 0, [], "bfill_nan_probe_skipped:min_required_rows"
    if _is_target_only_omission_wide(full_panel, full_slice, trunc_panel, probe_tau):
        return True, True, 0.0, 0, [], None
    passed, diff, nan_cnt, samples = _compare_wide_panels(
        full_slice,
        trunc_panel,
        cutoff_label=_format_ts(probe_tau),
        check_type="bfill_nan_probe",
        rtol=rtol,
        atol=atol,
    )
    return passed, True, diff, nan_cnt, samples, None


def _run_panel_bfill_min_rows_fallback(
    factor: Any, raw_data: pd.DataFrame, full_panel: pd.DataFrame, ctx: dict[str, Any],
    tried: set[pd.Timestamp], *, mask_dates: pd.Series | None, rtol: float, atol: float,
) -> tuple[bool, bool, float | None, int, list[dict[str, Any]], str | None]:
    min_rows = ctx["min_rows"]
    len_src = ctx["adj_dates"] if ctx["adj_dates"] is not None else ctx["row_sessions"]
    all_act: list[pd.Timestamp] = []
    if not full_panel.empty:
        fin_idx = pd.to_datetime(full_panel.index)[np.isfinite(_panel_to_float_array(full_panel)).any(axis=1)]
        fin_set = set(fin_idx.tolist())
        all_act = [ts for ts in ctx["interior"] if _ts_like_index(ts, fin_idx) in fin_set]
    for pool in (ctx.get("output_active_interior") or [], all_act):
        elig = [
            ts for ts in pool
            if ts not in tried and int(len_src.le(_ts_like_series(ts, len_src)).sum()) >= min_rows
        ]
        if elig:
            return _run_panel_bfill_nan_probe(
                factor, raw_data, "date", elig[len(elig) // 2],
                rtol=rtol, atol=atol, apply_pit=True, mask_dates=mask_dates,
            )
    return False, False, None, 0, [], "bfill_nan_probe_unverifiable:min_required_rows"


def _read_gate_slot_bars(
    factor: Any, *, execution: bool = False, expected: Any = None, as_of: Any = None, adjust_signal: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    gate_ctx = get_active_batch_causal_gate_context()
    if gate_ctx is not None:
        return gate_ctx.read_or_load(
            factor, loader=bar_bridge._read_slot_bars_uncached, execution=execution,
            expected=expected, as_of=as_of, adjust_signal=adjust_signal,
        )
    return bar_bridge._read_slot_bars(
        factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal,
    )


def _prepare_slot_prefetch(
    factor: Any,
    full_clock: pd.DataFrame,
    max_cutoff: pd.Timestamp,
    *,
    bar_grid: bool,
    has_rev: bool,
    uses_adj_pricing: bool,
) -> dict[str, Any]:
    read_slot_bars = bar_bridge._read_slot_bars_uncached
    pit_read_slot_bars = None
    pristine_full_grid = None
    raw_bars = raw_unadjusted_grid = raw_cals = None
    adj_bars = adj_grid = None
    single_anchor_reader = None
    captured_uncached: list[tuple[pd.DataFrame, pd.DataFrame, dict]] = []
    gate_ctx = get_active_batch_causal_gate_context()

    def _capturing_read(f: Any, **kw: Any):
        res = (
            _read_gate_slot_bars(f, **kw)
            if gate_ctx is not None
            else bar_bridge._read_slot_bars_uncached(f, **kw)
        )
        if not kw.get("execution", False):
            captured_uncached.append(res)
        return res

    prefetch_mode = slot_replay.resolve_replay_prefetch_mode(factor, has_revision=has_rev)
    if prefetch_mode is not slot_replay.ReplayPrefetchMode.PER_CUTOFF_QUERY:
        prefetched, cached_grid = slot_replay.build_prefetched_bar_reader(
            factor,
            full_clock,
            max_cutoff,
            read_uncached_fn=_capturing_read,
            metadata_for_fn=bar_bridge._metadata_for,
            raw_coverage_attrs_fn=bar_bridge._raw_coverage_attrs,
            eager=bool(bar_grid or (uses_adj_pricing and has_rev)),
            prefetch_mode=prefetch_mode,
        )
        pit_read_slot_bars = prefetched
        if prefetched is not None and bar_grid:
            read_slot_bars = prefetched
            if getattr(factor, "use_dynamic_pool", False) and getattr(factor, "dynamic_pool_mode", "both") != "factor":
                pristine_full_grid = bar_bridge.mask_bar_grid_out_of_pool(
                    cached_grid.copy(deep=True), _gate_pool_mask(factor, cached_grid),
                )
            elif gate_ctx is not None:
                pristine_full_grid = cached_grid.copy(deep=False)
                pristine_full_grid.attrs = _clone_slot_attrs(dict(cached_grid.attrs))
            else:
                pristine_full_grid = cached_grid.copy(deep=True)
        elif (
            prefetched is not None
            and not bar_grid
            and uses_adj_pricing
            and has_rev
            and prefetch_mode is slot_replay.ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT
            and captured_uncached
        ):
            raw_bars, raw_unadjusted_grid, raw_cals = captured_uncached[0]
            slot = getattr(factor, "slot", None)
            adj_bars, adj_grid = slot_replay._apply_dynamic_pit_slice(
                factor, slot, raw_bars.copy(deep=True), raw_unadjusted_grid.copy(deep=True), max_cutoff,
                set(full_clock["instrument_id"].unique()),
                set(raw_unadjusted_grid["instrument_id"].unique()) if not raw_unadjusted_grid.empty else set(),
            )
            single_anchor_reader = _make_single_anchor_panel_reader(
                factor, full_clock, adj_bars, adj_grid, raw_cals,
                factor._frequency_route.frequency.canonical, pit_as_of=max_cutoff,
            )
            read_slot_bars = single_anchor_reader

    return {
        "read_slot_bars": read_slot_bars,
        "pit_read_slot_bars": pit_read_slot_bars,
        "pristine_full_grid": pristine_full_grid,
        "raw_bars": raw_bars,
        "raw_unadjusted_grid": raw_unadjusted_grid,
        "raw_cals": raw_cals,
        "adj_bars": adj_bars,
        "adj_grid": adj_grid,
        "single_anchor_reader": single_anchor_reader,
    }


def _build_slot_runner(
    factor: Any,
    *,
    candidate_mode: str,
    bar_grid: bool,
    read_slot_bars: Any,
    pit_read_slot_bars: Any,
    single_anchor_reader: Any,
) -> Any:
    if bar_grid:
        return (
            (lambda c, t: slot_fast_path.run_vectorized_bar_slot(
                factor, c, t,
                read_slot_bars=read_slot_bars,
                remember_market_bars=bar_bridge._remember_market_bars,
                pool_mask_fn=_gate_pool_mask,
                remember=False,
            ))
            if candidate_mode == "vectorized"
            else (lambda c, t: slot_fast_path.run_incremental_bar_slot(
                factor, c, t,
                read_slot_bars=read_slot_bars,
                remember_market_bars=bar_bridge._remember_market_bars,
                pool_mask_fn=_gate_pool_mask,
                get_incremental_spec_fn=slot_execution_mode.get_incremental_spec,
                remember=False,
            ))
        )
    panel_reader = single_anchor_reader if single_anchor_reader is not None else pit_read_slot_bars

    def _panel_runner(c: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
        with bar_bridge._using_prefetched_bars(factor, panel_reader):
            return slot_fast_path.run_vectorized_panel_slot(
                factor, c, t, panel_dates_fn=bar_bridge._panel_dates,
            )

    return _panel_runner


def _pin_comparable_prefix(first: pd.Timestamp | None, active: list[pd.Timestamp]) -> tuple[pd.Timestamp, ...]:
    # A prefix before the first finite row cannot supply evidence. Leave its slot for supplementation.
    return (first,) if first is not None and active and first >= active[0] else ()


def _including_pre_eval(
    cutoffs: list[pd.Timestamp], first: pd.Timestamp | None, *, replay: bool,
) -> list[pd.Timestamp]:
    # Always compare the independent prefix, even if supplemented. Slot PIT also replays
    # the selected cutoffs after full evaluation to catch cache drift at fixed cost.
    return [first, *cutoffs] if first is not None and (replay or first not in cutoffs) else cutoffs


def _bar_pre_eval(selected: list[pd.Timestamp], gaps: list[pd.Timestamp]) -> pd.Timestamp | None:
    # Pin the draw before rebalancing. A separate gap may not fit alongside four events.
    if len(selected) == 3 and gaps and gaps[0] in selected[:-1]:
        draw, = set(selected) - {gaps[0], selected[-1]}
        return draw
    return selected[0] if selected else None


def _cover_events(
    state: dict[str, Any], cutoffs: list[pd.Timestamp], events: dict[str, pd.Timestamp],
    active: list[pd.Timestamp], *,
    pinned: pd.Timestamp | None = None, gaps: Sequence[pd.Timestamp] = (),
) -> list[pd.Timestamp]:
    """Finish after active rebalancing so it cannot evict the event slots."""
    state["event_cutoffs"] = events
    if not events or not active or len(cutoffs) < 3:
        return cutoffs
    tail = active[-1]
    draw = state.get("truncation_draw")
    if draw is None or draw not in active:
        structural = [*gaps[:1], events.get("pool"), events.get("period")]
        anchor = next((ts for ts in structural if ts in cutoffs and ts != tail), None)
        draw = next((ts for ts in cutoffs if ts != tail and ts != anchor and (ts in active or ts == pinned)), None)
    required = list(dict.fromkeys([tail, *events.values()]))
    if draw is not None and draw not in required:
        required.append(draw)
    for ts in (*_pin_comparable_prefix(pinned, active), *gaps[:1]):
        if ts in cutoffs and ts not in required and len(required) < 6:
            required.append(ts)
    budget = max(len(cutoffs), len(required))
    return sorted(list(dict.fromkeys([*required, *cutoffs]))[:budget])


def _supplement_active_cutoffs(
    cutoffs: list[pd.Timestamp],
    active_interior: list[pd.Timestamp],
    output_active: list[pd.Timestamp],
    period_cutoffs: list[pd.Timestamp],
    n_truncations: int,
    rng: np.random.Generator,
    *,
    preserve_priority: Sequence[pd.Timestamp] = (),
    pinned_cutoffs: Sequence[pd.Timestamp] = (),
) -> list[pd.Timestamp]:
    """Rebalance cutoffs toward active output-window cutoffs within the n_truncations budget."""
    target_pool = output_active or active_interior
    if not target_pool or n_truncations <= 0:
        return cutoffs
    budget = max(n_truncations, len(cutoffs))
    target_set = set(target_pool)
    active_set = set(active_interior) if active_interior else target_set
    active_tail = target_pool[-1]
    pinned = list(dict.fromkeys(pinned_cutoffs))[:budget]
    pinned_set = set(pinned)
    in_target = [ts for ts in cutoffs if ts in target_set]
    structural_set = set(preserve_priority) if preserve_priority else set(period_cutoffs[:1])
    if (
        len(cutoffs) <= budget
        and pinned_set <= set(cutoffs)
        and len(in_target) >= min(budget, len(target_pool))
        and (active_tail in in_target or (structural_set and all(ts in structural_set for ts in in_target)))
    ):
        return cutoffs

    first_active = min(active_interior) if active_interior else min(target_pool)
    pinned_outside = [ts for ts in pinned if ts not in target_set]
    pinned_in_target = [ts for ts in pinned if ts in target_set]
    required_in_target = list(dict.fromkeys([*pinned_in_target, active_tail]))
    outside_budget = max(0, budget - len(required_in_target))
    kept_outside = list(dict.fromkeys([
        *pinned_outside,
        *[
            ts for ts in cutoffs
            if ts not in target_set and ts not in pinned_set and ts >= first_active and ts in structural_set
        ][: max(0, outside_budget - len(pinned_outside))],
    ]))[:budget]

    target_budget = budget - len(kept_outside)
    kept_target_structural = [ts for ts in in_target if ts in structural_set and ts not in pinned_set]
    reserved_in_target = list(dict.fromkeys([*pinned_in_target, active_tail]))[:target_budget]
    rem_slots_for_struct = max(0, target_budget - len(reserved_in_target))
    kept_target: list[pd.Timestamp] = list(dict.fromkeys([
        *reserved_in_target,
        *kept_target_structural[:rem_slots_for_struct],
        *[ts for ts in in_target if ts not in pinned_set and ts not in structural_set],
    ]))[:target_budget]

    need_n = min(target_budget, len(target_pool)) - len(kept_target)
    if need_n > 0:
        kept_set = set(kept_target)
        rem = [ts for ts in target_pool if ts not in kept_set]
        rem_set = set(rem)
        extra = _select_cutoffs(
            rem, need_n, rng, priority=[p for p in period_cutoffs if p in rem_set][:1],
        )
        kept_target = [*kept_target, *extra]

    selected = list(dict.fromkeys([*kept_outside, *kept_target]))
    if len(selected) < budget:
        selected_set = set(selected)
        selected.extend(
            [ts for ts in cutoffs if ts in active_set and ts not in selected_set][: budget - len(selected)]
        )
    return sorted(selected)


def _eval_slot_trunc_clock(
    factor: Any, runner_fn: Any, sub_clock: pd.DataFrame,
) -> pd.DataFrame:
    if not _is_dynamic_pool_active(factor) or sub_clock.empty:
        return runner_fn(sub_clock, sub_clock)
    with _scoped_dynamic_pool_prefix(factor, _max_session_ts(sub_clock)) as allowed_stocks:
        if allowed_stocks is None:
            return runner_fn(sub_clock, sub_clock)
        scoped_clock = sub_clock.loc[sub_clock["instrument_id"].isin(allowed_stocks)].copy()
        if scoped_clock.empty:
            return sub_clock[_BAR_KEYS].assign(factor_value=np.nan)
        out = runner_fn(scoped_clock, scoped_clock)
    return sub_clock[_BAR_KEYS].merge(out, on=_BAR_KEYS, how="left", validate="one_to_one")


def _run_slot_truncation_checks(
    factor: Any,
    clock: pd.DataFrame,
    runner_fn: Any,
    full_df: pd.DataFrame,
    trunc_cutoffs: list[pd.Timestamp],
    trunc_0_df: pd.DataFrame | None,
    *,
    pre_tau_0: pd.Timestamp | None = None,
    state: dict[str, Any],
    rtol: float,
    atol: float,
) -> None:
    for tau in trunc_cutoffs:
        sub_clock = clock.loc[clock[_AVAILABLE].le(tau)].copy()
        if tau == pre_tau_0 and trunc_0_df is not None:
            trunc_df, trunc_0_df = trunc_0_df, None
        else:
            trunc_df = _eval_slot_trunc_clock(factor, runner_fn, sub_clock)
        full_slice = sub_clock[_BAR_KEYS].merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one")
        _record_compare(
            state,
            full_slice,
            trunc_df,
            keys=_BAR_KEYS,
            cutoff=tau,
            check_type="random_time_truncation",
            reason="lookahead_truncation_mismatch",
            rtol=rtol,
            atol=atol,
        )


def _make_dyn_panel_evaluators(
    factor: Any,
    full_clock: pd.DataFrame,
    clock: pd.DataFrame,
    raw_cals: Any,
) -> tuple[Any, Any]:
    slot = getattr(factor, "slot", None)
    freq_canon = factor._frequency_route.frequency.canonical

    def _eval_dyn_panel_single(
        bars_df: pd.DataFrame, grid_df: pd.DataFrame, eval_clk: pd.DataFrame, target_clk: pd.DataFrame,
    ) -> pd.DataFrame:
        mut_reader = _make_single_anchor_panel_reader(factor, full_clock, bars_df, grid_df, raw_cals, freq_canon)
        with bar_bridge._using_prefetched_bars(factor, mut_reader):
            return slot_fast_path.run_vectorized_panel_slot(
                factor, eval_clk, target_clk, panel_dates_fn=bar_bridge._panel_dates,
            )

    def _eval_dyn_pit_point(src_bars: pd.DataFrame, src_grid: pd.DataFrame, d: pd.Timestamp) -> pd.DataFrame:
        sub_clk, target_clk = clock.loc[clock[_AVAILABLE].le(d)].copy(), clock.loc[clock[_AVAILABLE].eq(d)].copy()
        win_clk = slot_replay.slice_clock_pit_window(factor, sub_clk)
        sub_grid = _filter_by_bar_keys(src_grid, win_clk)
        sub_bars = _filter_by_bar_keys(src_bars, win_clk) if not src_bars.empty else src_bars.iloc[:0].copy()
        adj_b, adj_g = slot_replay._apply_dynamic_pit_slice(
            factor, slot, sub_bars, sub_grid, d, set(win_clk["instrument_id"].unique()),
            set(sub_grid["instrument_id"].unique()) if not sub_grid.empty else set(),
        )
        return _eval_dyn_panel_single(adj_b, adj_g, win_clk, target_clk)

    return _eval_dyn_panel_single, _eval_dyn_pit_point


def _run_slot_pit_replay_check(
    factor: Any,
    clock: pd.DataFrame,
    full_df: pd.DataFrame,
    pit_cutoffs: list[pd.Timestamp],
    pit_read_slot_bars: Any,
    *,
    candidate_mode: str,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> None:
    sampled_targets = clock.loc[clock[_AVAILABLE].isin(pit_cutoffs)].copy()
    try:
        pit_df = bar_bridge._pit_replay_slot_values(
            factor,
            clock,
            sampled_targets,
            force_recalculate=True,
            remember=False,
            calculate=True,
            read_slot_bars=pit_read_slot_bars,
        )
        state["pit"].update({_format_ts(ts): 0 for ts in pit_cutoffs})
        checks.append("pit_replay_sample_comparison")
        full_slice = sampled_targets[_BAR_KEYS].merge(
            full_df, on=_BAR_KEYS, how="left", validate="one_to_one",
        )
        passed, diff, nan_cnt, samples = _compare_long_values(
            full_slice,
            pit_df,
            keys=_BAR_KEYS,
            cutoff_label=",".join(_format_ts(ts) for ts in pit_cutoffs[:3]),
            check_type="pit_replay_sample_comparison",
            sampled_targets=sampled_targets, counts=state["pit"], target_keys=state.get("target_keys"),
            rtol=rtol,
            atol=atol,
        )
        state["diff"] = _merge_max_diff(state["diff"], diff)
        state["nan"] += nan_cnt
        if not passed:
            if state["reason"] is None:
                state["reason"] = "pit_replay_mismatch"
            state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])
    except NotImplementedError:
        if candidate_mode != "incremental":
            raise
        state["pit"].update({_format_ts(ts): "incremental_only" for ts in pit_cutoffs})
        checks.append("pit_replay_skipped_incremental_only")


def _run_slot_dynamic_pit_probes(
    factor: Any,
    clock: pd.DataFrame,
    full_clock: pd.DataFrame,
    full_df: pd.DataFrame,
    runner_fn: Any,
    prefetch: dict[str, Any],
    eval_dyn_panel_single: Any,
    eval_dyn_pit_point: Any,
    *,
    cutoffs: list[pd.Timestamp],
    interior: list[pd.Timestamp],
    period_cutoffs: list[pd.Timestamp],
    trunc_cutoffs: list[pd.Timestamp],
    max_cutoff: pd.Timestamp,
    pit_enabled: bool,
    pit_factor_col: str,
    n_pit_samples: int,
    rng: np.random.Generator,
    pit_slot_cache: dict[pd.Timestamp, pd.DataFrame],
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
    extra_probe_tau: pd.Timestamp | None = None,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp], pd.Series]:
    raw_unadjusted_grid = prefetch["raw_unadjusted_grid"]
    raw_bars = prefetch["raw_bars"]
    adj_grid = prefetch["adj_grid"]
    adj_bars = prefetch["adj_bars"]
    assert raw_unadjusted_grid is not None and raw_bars is not None and adj_grid is not None and adj_bars is not None
    slot = getattr(factor, "slot", None)
    clock_avail_map = _clock_avail_map(clock)

    active_tau: pd.Timestamp | None = None
    if state["reason"] is None and len(cutoffs) >= 2:
        active_tau = _active_probe_tau(
            full_df.merge(clock_avail_map, on=_BAR_KEYS, how="left", validate="many_to_one"),
            _AVAILABLE,
            interior,
        )
        if active_tau is None:
            checks.append("future_factor_probe_skipped:no_active_interior")
        else:
            probe_taus = [active_tau]
            if extra_probe_tau is not None and extra_probe_tau != active_tau:
                probe_taus.append(extra_probe_tau)
            adj_avail = _map_bar_available_at(adj_grid, clock_avail_map)
            for probe_tau in probe_taus:
                if state["reason"] is not None:
                    break
                p_clk = clock.loc[clock[_AVAILABLE].le(probe_tau)].copy()
                _run_future_factor_probe(
                    adj_grid, adj_avail.gt(probe_tau), pit_factor_col, probe_tau, keys=_BAR_KEYS,
                    eval_probe_fn=lambda mut, pc=p_clk: pc[_BAR_KEYS].merge(
                        eval_dyn_panel_single(_sync_bars_factor_col(adj_bars, mut, pit_factor_col), mut, clock, clock),
                        on=_BAR_KEYS, how="left", validate="one_to_one",
                    ),
                    base_slice_fn=lambda pc=p_clk: pc[_BAR_KEYS].merge(
                        runner_fn(pc, pc), on=_BAR_KEYS, how="left", validate="one_to_one",
                    ),
                    state=state, checks=(checks if "future_factor_probe" not in checks else []), rtol=rtol, atol=atol,
                )

    raw_avail = _map_bar_available_at(raw_unadjusted_grid, clock_avail_map)
    pit_split_cutoffs = _find_split_interior_dates(raw_unadjusted_grid, raw_avail, interior, pit_factor_col)
    pit_candidates = _select_cutoffs(interior, n_pit_samples, rng, priority=pit_split_cutoffs) if pit_split_cutoffs else []
    pit_cutoffs: list[pd.Timestamp] = []

    if pit_enabled and state["reason"] is None and cutoffs:
        def _eval_scaled_full(mut_raw_grid: pd.DataFrame) -> pd.DataFrame:
            mut_raw_bars = _sync_bars_factor_col(raw_bars, mut_raw_grid, pit_factor_col)
            adj_mut_bars, adj_mut_grid = slot_replay._apply_dynamic_pit_slice(
                factor, slot, mut_raw_bars, mut_raw_grid.copy(deep=True), max_cutoff,
                set(full_clock["instrument_id"].unique()),
                set(mut_raw_grid["instrument_id"].unique()) if not mut_raw_grid.empty else set(),
            )
            return eval_dyn_panel_single(adj_mut_bars, adj_mut_grid, clock, clock)

        mutated_raw = _run_global_factor_scale_probe(
            raw_unadjusted_grid, pit_factor_col, full_df, keys=_BAR_KEYS, cutoff=cutoffs[-1],
            eval_probe_fn=_eval_scaled_full, rng=rng, state=state, checks=checks, rtol=rtol, atol=atol,
        )
        if mutated_raw is not None and state["reason"] is None and len(cutoffs) >= 2:
            mutated_bars = _sync_bars_factor_col(raw_bars, mutated_raw, pit_factor_col)
            pts = _build_interior_pit_pts(pit_candidates, period_cutoffs, active_tau, trunc_cutoffs)
            pit_cutoffs = _run_interior_global_scale_checks(
                pts, keys=_BAR_KEYS,
                eval_raw_fn=lambda d: pit_slot_cache.setdefault(d, eval_dyn_pit_point(raw_bars, raw_unadjusted_grid, d)),
                eval_mut_fn=lambda d: eval_dyn_pit_point(mutated_bars, mutated_raw, d),
                state=state, rtol=rtol, atol=atol,
            )
    return pit_cutoffs, pit_candidates, pit_split_cutoffs, raw_avail


def _run_slot_bfill_nan_probe(
    factor: Any,
    full_grid: Any,
    clock: pd.DataFrame,
    *,
    candidate_mode: str,
    single_anchor_reader: Any,
    bar_grid: bool,
    pit_enabled: bool,
    pit_factor_col: str,
    uses_adj_pricing: bool,
    cutoffs: list[pd.Timestamp],
    interior: list[pd.Timestamp],
    boundary_cutoffs: list[pd.Timestamp],
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
    extra_probe_tau: pd.Timestamp | None = None,
) -> None:
    if not (
        state["reason"] is None
        and (candidate_mode == "vectorized" or single_anchor_reader is not None)
        and len(cutoffs) >= 2
        and isinstance(full_grid, pd.DataFrame)
        and not full_grid.empty
    ):
        return
    extra_taus = [extra_probe_tau] if extra_probe_tau is not None else []
    probe_taus = list(dict.fromkeys([*boundary_cutoffs[:1], interior[len(interior) // 2], *extra_taus]))
    ran_any = False
    last_skip: str | None = None
    for probe_tau in probe_taus:
        if bar_grid:
            passed, ran, diff, nan_cnt, samples, skip_reason = _run_bar_bfill_nan_probe(
                factor, full_grid, clock, probe_tau, rtol=rtol, atol=atol
            )
        else:
            raw_date_col = "date" if "date" in full_grid.columns else "timestamp_utc"
            probe_date = (
                pd.Timestamp(bar_bridge._panel_dates(factor, clock.loc[clock[_AVAILABLE].eq(probe_tau)]).iloc[0])
                if raw_date_col == "date"
                else probe_tau
            )
            passed, ran, diff, nan_cnt, samples, skip_reason = _run_panel_bfill_nan_probe(
                factor, full_grid, raw_date_col, probe_date, rtol=rtol, atol=atol,
                apply_pit=bool(pit_enabled and (single_anchor_reader is not None or uses_adj_pricing)),
            )
        if ran:
            ran_any = True
            state["diff"] = _merge_max_diff(state["diff"], diff)
            state["nan"] += nan_cnt
            if not passed:
                state["reason"] = "lookahead_bfill_nan_probe_mismatch"
                state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])
                break
        elif skip_reason and last_skip is None:
            last_skip = skip_reason
    if ran_any:
        checks.append("bfill_nan_probe")
    elif last_skip:
        checks.append(last_skip)


def _run_slot_i7_probe(
    factor: Any,
    clock: pd.DataFrame,
    full_df: pd.DataFrame,
    prefetch: dict[str, Any],
    eval_dyn_panel_single: Any,
    eval_dyn_pit_point: Any,
    *,
    raw_avail: pd.Series,
    pit_cutoffs: list[pd.Timestamp],
    pit_candidates: list[pd.Timestamp],
    pit_split_cutoffs: list[pd.Timestamp],
    pit_factor_col: str,
    n_pit_samples: int,
    cutoffs: list[pd.Timestamp],
    pit_slot_cache: dict[pd.Timestamp, pd.DataFrame],
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> bool | None:
    raw_unadjusted_grid = prefetch["raw_unadjusted_grid"]
    raw_bars = prefetch["raw_bars"]
    adj_grid = prefetch["adj_grid"]
    adj_bars = prefetch["adj_bars"]
    assert raw_unadjusted_grid is not None and raw_bars is not None and adj_grid is not None and adj_bars is not None
    i7_slot_pts = _distinct_split_sample_cutoffs(
        raw_unadjusted_grid, raw_avail, pit_cutoffs, pit_candidates, set(pit_split_cutoffs), pit_factor_col, n_pit_samples,
    )

    def _dyn_pit_pair(d: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
        sub_target = clock.loc[clock[_AVAILABLE].eq(d)].copy()
        pit_d = pit_slot_cache.get(d)
        if pit_d is None:
            pit_d = eval_dyn_pit_point(raw_bars, raw_unadjusted_grid, d)
        return pit_d, sub_target[_BAR_KEYS].merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one")

    def _dyn_scaled_full(s_map: Mapping[Any, float]) -> pd.DataFrame | None:
        scaled_grid, did_grid = _apply_i7_price_volume_scale(adj_grid, s_map)
        scaled_bars, did_bars = _apply_i7_price_volume_scale(adj_bars, s_map)
        if not (did_grid or did_bars):
            return None
        return eval_dyn_panel_single(scaled_bars, scaled_grid, clock, clock)

    return _measure_price_scale_invariant(
        factor, pit_cutoffs=i7_slot_pts, scale_frames=(adj_grid, adj_bars),
        eval_pit_pair_fn=_dyn_pit_pair, eval_full_scaled_fn=_dyn_scaled_full,
        full_out=full_df, state=state, checks=checks,
        cutoff_label=_format_ts(cutoffs[-1]), rtol=rtol, atol=atol,
    )


def _run_raw_bar_future_probe(
    factor: Any, clock: pd.DataFrame, full_df: pd.DataFrame, interior: list[pd.Timestamp],
    *, candidate_mode: str, read_slot_bars: Any, state: dict[str, Any], checks: list[str],
    rtol: float, atol: float,
) -> None:
    key_avail = _clock_avail_map(clock)
    values = full_df.merge(key_avail, on=_BAR_KEYS, how="left", validate="one_to_one")
    tau = _active_probe_tau(values, _AVAILABLE, interior)
    if tau is None:
        checks.append("future_factor_probe_skipped:no_active_interior")
        return

    # Use the same availability boundary and shocks for the feed and the
    # aligned grid. Leave the calendar, missing rows and adjustment factors intact.
    bars, grid, calendars = read_slot_bars(
        factor, expected=clock.sort_values(["instrument_id", "timestamp_utc"]), as_of=clock[_AVAILABLE].max(),
    )
    future = key_avail.loc[key_avail[_AVAILABLE].gt(tau), _BAR_KEYS].merge(
        grid.loc[grid.observed, _BAR_KEYS], on=_BAR_KEYS, validate="one_to_one",
    )
    future["scale"] = 16.0 + np.arange(len(future)) % 17

    def perturb(frame: pd.DataFrame) -> pd.DataFrame:
        scale = frame[_BAR_KEYS].merge(future, on=_BAR_KEYS, how="left", validate="one_to_one")["scale"]
        changed = frame.copy()
        multiplier = scale.fillna(1.0).to_numpy()
        for col in (*ADJUSTABLE_PRICE_FIELDS, "volume", "money"):
            if col in frame:
                changed[col] = frame[col] * (multiplier ** 2 if col == "money" else multiplier)
        return changed

    changed_grid = perturb(grid)
    if not (grid.observed & np.isfinite(changed_grid.close) & changed_grid.close.ne(grid.close)).any():
        checks.append("future_factor_probe_skipped:no_future_observation")
        return
    probe = _build_slot_runner(
        factor, candidate_mode=candidate_mode, bar_grid=True,
        read_slot_bars=lambda *args, **kwargs: (perturb(bars), changed_grid, calendars),
        pit_read_slot_bars=None, single_anchor_reader=None,
    )
    replay = probe(clock, clock)
    prefix = values.loc[values[_AVAILABLE].le(tau)]
    _record_compare(
        state, prefix[_BAR_KEYS].merge(replay, on=_BAR_KEYS, how="left", validate="one_to_one"), prefix,
        keys=_BAR_KEYS, cutoff=tau, check_type="future_factor_probe",
        reason="lookahead_future_factor_probe_mismatch", rtol=rtol, atol=atol,
    )
    checks.append("future_factor_probe")


def _verify_slot_factor(
    factor: Any,
    *,
    state: dict[str, Any],
    candidate_mode: str,
    bar_grid: bool,
    n_truncations: int,
    n_pit_samples: int,
    seed: int,
    rtol: float,
    atol: float,
) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None]:
    rebal_ok, rebal_spec = _extract_rebalance_pool_spec(factor)
    if not rebal_ok or rebal_spec is not None:
        return (
            False,
            ["unverifiable_invalid_rebalance_pool_spec"],
            [],
            [],
            None,
            0,
            "unverifiable_invalid_rebalance_pool_spec",
            [],
            None,
        )
    rng = np.random.default_rng(seed)
    if bar_grid and intraday_streaming.is_intraday_to_daily_bar_slot(factor) and intraday_streaming.factor_supports_two_stage_intraday(factor):
        from utils.contracts.factor_bridge import bar_factor_frame
        from utils.price_adjustment import PRICE_ADJUSTED_ATTR
        return _verify_two_stage_intraday_bar_factor(factor, state=state, n_truncations=n_truncations, n_pit_samples=n_pit_samples, rng=rng, pit_enabled=False, pit_factor_col=_gate_pit_factor_column(factor), rtol=rtol, atol=atol, bar_factor_frame=bar_factor_frame, price_adjusted_attr=PRICE_ADJUSTED_ATTR)
    target_clock = factor._slot_clock()
    if target_clock is None or target_clock.empty:
        return _insufficient_observed_rejection()
    window = state["window"]
    warmup_sessions = window.warmup
    clock = target_clock if (bar_grid or window.target or warmup_sessions <= 0) else pit_replay.build_slot_history_clock(factor, target_clock)

    has_rev, _ = slot_execution_mode.slot_has_historical_revision(factor)
    uses_adj_pricing = slot_execution_mode.uses_factor_adjusted_pricing(factor)
    pit_enabled = _effective_pit_enabled(factor)
    pit_factor_col = _gate_pit_factor_column(factor)
    _set_target_times(state, clock)
    max_cutoff = clock[_AVAILABLE].max()
    full_clock = clock.sort_values(["instrument_id", "timestamp_utc"])
    prefetch = _prepare_slot_prefetch(
        factor, full_clock, max_cutoff, bar_grid=bar_grid, has_rev=has_rev, uses_adj_pricing=uses_adj_pricing,
    )
    single_anchor_reader = prefetch["single_anchor_reader"]
    pristine_full_grid = prefetch["pristine_full_grid"]
    runner_fn = _build_slot_runner(
        factor,
        candidate_mode=candidate_mode,
        bar_grid=bar_grid,
        read_slot_bars=prefetch["read_slot_bars"],
        pit_read_slot_bars=prefetch["pit_read_slot_bars"],
        single_anchor_reader=single_anchor_reader,
    )

    def _resolve_slot_cutoffs(
        grid: pd.DataFrame | None,
    ) -> tuple[list[pd.Timestamp], ...] | None:
        obs_cutoffs = _observed_cutoffs_from_frame(grid, clock, factor=factor, pit_factor_col=pit_factor_col)
        if window.target:
            target_times = set(clock.loc[clock["session_id"].astype(str) >= window.target, _AVAILABLE])
            obs_cutoffs = [ts for ts in obs_cutoffs if ts in target_times]
        if len(obs_cutoffs) < _MIN_OBSERVED_CUTOFFS:
            return None
        obs_interior = obs_cutoffs[:-1]
        b_cutoffs = _find_boundary_cutoffs(grid, clock, obs_interior) if bar_grid else []
        pool_b_cutoffs = _find_dynamic_pool_boundary_cutoffs(factor, clock, clock[_AVAILABLE], obs_cutoffs, obs_interior)
        p_cutoffs = _bar_period_cutoffs(clock, clock[_AVAILABLE], obs_cutoffs)
        priority = _build_truncation_priority(
            obs_interior, primary=pool_b_cutoffs, secondary=b_cutoffs, period=p_cutoffs,
        )
        selected = _initial_truncations(
            obs_interior, n_truncations, rng, [*b_cutoffs[:1], *priority], state=state,
        )
        return obs_cutoffs, obs_interior, b_cutoffs, pool_b_cutoffs, p_cutoffs, selected

    pre_grid = pristine_full_grid if bar_grid else prefetch["raw_unadjusted_grid"]
    cutoffs: list[pd.Timestamp] = []
    interior: list[pd.Timestamp] = []
    boundary_cutoffs: list[pd.Timestamp] = []
    pool_boundary_cutoffs: list[pd.Timestamp] = []
    period_cutoffs: list[pd.Timestamp] = []
    pre_trunc_cutoffs: list[pd.Timestamp] | None = None
    pre_tau_0: pd.Timestamp | None = None
    trunc_0_df: pd.DataFrame | None = None
    target_avail_ts = set(pd.to_datetime(target_clock[_AVAILABLE]).tolist()) if warmup_sessions > 0 else None

    if pre_grid is not None:
        resolved = _resolve_slot_cutoffs(pre_grid)
        if resolved is None:
            return _insufficient_observed_rejection()
        cutoffs, interior, boundary_cutoffs, pool_boundary_cutoffs, period_cutoffs, pre_trunc_cutoffs = resolved
        pre_tau_0 = _bar_pre_eval(pre_trunc_cutoffs, boundary_cutoffs)
        if pre_tau_0 is not None:
            sub_clock_0 = clock.loc[clock[_AVAILABLE].le(pre_tau_0)].copy()
            trunc_0_df = _eval_slot_trunc_clock(factor, runner_fn, sub_clock_0)

    full_df = runner_fn(clock, clock)
    state["finite"] = _has_finite_obs(full_df, wide=False)
    full_grid = pristine_full_grid if pristine_full_grid is not None else getattr(factor, "last_raw_data", None)

    if pre_trunc_cutoffs is None:
        resolved = _resolve_slot_cutoffs(full_grid)
        if resolved is None:
            return _insufficient_observed_rejection()
        cutoffs, interior, boundary_cutoffs, pool_boundary_cutoffs, period_cutoffs, trunc_cutoffs = resolved
    else:
        trunc_cutoffs = pre_trunc_cutoffs
    extra_probe_tau: pd.Timestamp | None = None
    if not full_df.empty and interior:
        fv_num = pd.to_numeric(full_df["factor_value"], errors="coerce")
        finite_df = full_df.loc[fv_num.notna() & np.isfinite(fv_num), _BAR_KEYS]
        if not finite_df.empty:
            active_ts = set(pd.to_datetime(finite_df.merge(clock[[*_BAR_KEYS, _AVAILABLE]], on=_BAR_KEYS, how="left")[_AVAILABLE]).tolist())
            active_interior = [ts for ts in interior if ts in active_ts]
            state["active_interior_count"] = len(active_interior)
            output_active: list[pd.Timestamp] = []
            if warmup_sessions > 0:
                target_ts = target_avail_ts if target_avail_ts is not None else set(pd.to_datetime(target_clock[_AVAILABLE]).tolist())
                output_active = [ts for ts in active_interior if ts in target_ts]
            trunc_cutoffs = _supplement_active_cutoffs(
                trunc_cutoffs, active_interior, output_active,
                period_cutoffs, n_truncations, rng,
                preserve_priority=[*pool_boundary_cutoffs[:1], *boundary_cutoffs[:1], *period_cutoffs[:1]],
                pinned_cutoffs=_pin_comparable_prefix(pre_tau_0, active_interior),
            )
            grid = pre_grid if pre_grid is not None else full_grid
            if grid is not None:
                if set(_BAR_KEYS) <= set(grid):
                    times = _map_bar_available_at(grid, _clock_avail_map(clock))
                else:
                    # Slot panels expose local dates instead of the bar availability keys.
                    dates = bar_bridge._panel_dates(factor, clock)
                    by_date = clock.groupby(dates)[_AVAILABLE].max()
                    date_col = "date" if "date" in grid else "timestamp_utc"
                    times = pd.to_datetime(grid[date_col]).map(by_date)
                    grid = grid.assign(session_id=times.map(clock.set_index(_AVAILABLE).session_id.to_dict()))
                events = _sparse_events(grid, times, interior, pit_factor_col, pool_boundary_cutoffs,
                                        period_cutoffs, active_interior,
                                        preferred=output_active,
                                        calendar=_panel_declared_calendar(factor))
                trunc_cutoffs = _cover_events(state, trunc_cutoffs, events, output_active or active_interior,
                                              pinned=pre_tau_0, gaps=boundary_cutoffs)
            if warmup_sessions > 0:
                if output_active:
                    extra_probe_tau = output_active[len(output_active) // 2]
                elif active_interior:
                    extra_probe_tau = active_interior[len(active_interior) // 2]
    pit_periods = _find_period_boundary_cutoffs(interior, cutoffs)
    pit_priority = _build_truncation_priority(
        interior, primary=pool_boundary_cutoffs, secondary=boundary_cutoffs, period=pit_periods,
    )
    pit_cutoffs = _select_cutoffs(cutoffs, n_pit_samples, rng, priority=pit_priority)

    checks: list[str] = ["random_time_truncation"]
    _run_slot_truncation_checks(
        factor, clock, runner_fn, full_df, _including_pre_eval(trunc_cutoffs, pre_tau_0, replay=pit_enabled), trunc_0_df,
        pre_tau_0=pre_tau_0, state=state, rtol=rtol, atol=atol,
    )
    if state["reason"] is None and bar_grid and _is_dynamic_pool_active(factor):
        _run_dynamic_pool_union_truncation(
            factor, clock, clock[_AVAILABLE], sorted(dict.fromkeys([*trunc_cutoffs, *pool_boundary_cutoffs])),
            eval_full_fn=lambda: runner_fn(clock, clock),
            eval_trunc_fn=lambda sc, _tau, _allowed: runner_fn(sc, sc),
            state=state, rtol=rtol, atol=atol,
        )
    if (
        state["reason"] is None
        and bar_grid
        and _is_dynamic_pool_active(factor)
        and isinstance(full_grid, pd.DataFrame)
        and not full_grid.empty
    ):
        bars_iso, grid_iso, cals_iso = prefetch["read_slot_bars"](factor, expected=full_clock, as_of=max_cutoff)

        def _eval_iso_slot(mg: pd.DataFrame) -> pd.DataFrame:
            eval_clk = clock
            if len(mg) > len(grid_iso):
                known = set(clock["instrument_id"])
                extra = mg.loc[~mg["instrument_id"].isin(known), _BAR_KEYS]
                if not extra.empty:
                    extra.attrs = {}
                    ts_meta = full_clock.drop_duplicates(subset=["timestamp_utc"]).drop(columns=["instrument_id"])
                    ts_meta.attrs = {}
                    extra_clk = extra.merge(ts_meta, on="timestamp_utc", how="left", validate="many_to_one")[clock.columns]
                    extra_clk.attrs = {}
                    clk_clean = clock.copy(deep=False)
                    clk_clean.attrs = {}
                    eval_clk = pd.concat([clk_clean, extra_clk], ignore_index=True)
                    if clock.attrs:
                        eval_clk.attrs = dict(clock.attrs)
            iso_bars, iso_cals = _sync_probe_bar_context(bars_iso, mg, cals_iso)
            return _build_slot_runner(
                factor, candidate_mode=candidate_mode, bar_grid=True,
                read_slot_bars=lambda *a, _b=iso_bars, _g=mg, _c=iso_cals, **kw: (_b, _g, _c),
                pit_read_slot_bars=None, single_anchor_reader=None,
            )(eval_clk, clock)

        _run_dynamic_pool_isolation_probe(
            factor, grid_iso, _map_bar_available_at(grid_iso, _clock_avail_map(clock)),
            pool_boundary_cutoffs, full_df,
            eval_masked_fn=_eval_iso_slot,
            state=state, checks=checks, rtol=rtol, atol=atol,
        )
    if (
        state["reason"] is None and bar_grid
        and getattr(factor.slot, "provider_kind", None) == "cn_equity_bars"
        and factor.slot.adjustment_policy == "none"
    ):
        _run_raw_bar_future_probe(
            factor, clock, full_df, interior, candidate_mode=candidate_mode, read_slot_bars=prefetch["read_slot_bars"],
            state=state, checks=checks, rtol=rtol, atol=atol,
        )

    has_dyn_panel = bool(
        not bar_grid and single_anchor_reader is not None
        and prefetch["raw_unadjusted_grid"] is not None
        and prefetch["adj_grid"] is not None
        and prefetch["adj_bars"] is not None
    )
    price_scale_invariant: bool | None = None
    pit_slot_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    pit_candidates: list[pd.Timestamp] = []
    pit_split_cutoffs: list[pd.Timestamp] = []
    raw_avail: pd.Series | None = None
    eval_dyn_panel_single = eval_dyn_pit_point = None
    if has_dyn_panel:
        eval_dyn_panel_single, eval_dyn_pit_point = _make_dyn_panel_evaluators(
            factor, full_clock, clock, prefetch["raw_cals"],
        )

    if pit_cutoffs and single_anchor_reader is None:
        _run_slot_pit_replay_check(
            factor, clock, full_df, pit_cutoffs, prefetch["pit_read_slot_bars"],
            candidate_mode=candidate_mode, state=state, checks=checks, rtol=rtol, atol=atol,
        )
    elif has_dyn_panel:
        pit_cutoffs, pit_candidates, pit_split_cutoffs, raw_avail = _run_slot_dynamic_pit_probes(
            factor, clock, full_clock, full_df, runner_fn, prefetch, eval_dyn_panel_single, eval_dyn_pit_point,
            cutoffs=cutoffs, interior=interior, period_cutoffs=pit_periods, trunc_cutoffs=trunc_cutoffs,
            max_cutoff=max_cutoff, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
            n_pit_samples=n_pit_samples, rng=rng, pit_slot_cache=pit_slot_cache,
            state=state, checks=checks, rtol=rtol, atol=atol, extra_probe_tau=extra_probe_tau,
        )

    _run_slot_bfill_nan_probe(
        factor, full_grid, clock,
        candidate_mode=candidate_mode, single_anchor_reader=single_anchor_reader, bar_grid=bar_grid,
        pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, uses_adj_pricing=uses_adj_pricing,
        cutoffs=cutoffs, interior=interior, boundary_cutoffs=boundary_cutoffs,
        state=state, checks=checks, rtol=rtol, atol=atol, extra_probe_tau=extra_probe_tau,
    )

    if state["reason"] is None and has_dyn_panel and pit_enabled:
        assert raw_avail is not None
        price_scale_invariant = _run_slot_i7_probe(
            factor, clock, full_df, prefetch, eval_dyn_panel_single, eval_dyn_pit_point,
            raw_avail=raw_avail, pit_cutoffs=pit_cutoffs, pit_candidates=pit_candidates,
            pit_split_cutoffs=pit_split_cutoffs, pit_factor_col=pit_factor_col,
            n_pit_samples=n_pit_samples, cutoffs=cutoffs, pit_slot_cache=pit_slot_cache,
            state=state, checks=checks, rtol=rtol, atol=atol,
        )

    if state["reason"] is None and bar_grid and isinstance(full_grid, pd.DataFrame):
        from utils.contracts.factor_bridge import bar_factor_frame
        _verify_overlap_window_invariance(
            factor, full_grid=full_grid, full_df=full_df, clock=clock,
            state=state, checks=checks, rtol=rtol, atol=atol, bar_factor_frame=bar_factor_frame,
        )

    return (
        state["reason"] is None,
        checks,
        [_format_ts(ts) for ts in trunc_cutoffs],
        [_format_ts(ts) for ts in pit_cutoffs],
        state["diff"],
        state["nan"],
        state["reason"],
        state["samples"],
        price_scale_invariant,
    )


def _comparison_rows(cutoffs: list[str], counts: dict[str, int | str]) -> tuple[dict[str, Any], ...]:
    rows = []
    for cutoff in cutoffs:
        value = counts.get(cutoff, "not_compared")
        count = value if isinstance(value, int) else 0
        rows.append({
            "cutoff": cutoff, "completed": count > 0, "valid_finite_count": count,
            "skipped_reason": value if isinstance(value, str) else (None if count else "no_finite_pairs"),
        })
    return tuple(rows)


def _record_probe_outcome(
    state: dict[str, Any], check_type: str, *, passed: bool, diff: float | None, nan_cnt: int, valid_finite_count: int, reason: str,
) -> None:
    if check_type not in _TRACKED_PROBES:
        return
    entry = state.setdefault("probes", {}).setdefault(check_type, {
        "passed": True, "comparisons": 0, "valid_finite_count": 0,
        "nan_mismatch_count": 0, "max_abs_diff": None, "failure_reason": None,
    })
    entry["comparisons"] += 1
    entry["valid_finite_count"] += int(valid_finite_count)
    entry["nan_mismatch_count"] += int(nan_cnt)
    entry["max_abs_diff"] = _merge_max_diff(entry["max_abs_diff"], diff)
    if not passed:
        entry["passed"] = False
        entry["failure_reason"] = entry["failure_reason"] or reason


def _set_target_times(state: dict[str, Any], grid: pd.DataFrame) -> None:
    # Simultaneous bars can belong to different sessions on different exchanges.
    if target := state["window"].target:
        state["target_keys"] = pd.MultiIndex.from_frame(grid.loc[grid["session_id"].astype(str) >= target, _BAR_KEYS])


def _record_compare(
    state: dict[str, Any], full_df: pd.DataFrame, trunc_df: pd.DataFrame, *,
    keys: list[str] | None, cutoff: pd.Timestamp, check_type: str, reason: str, rtol: float, atol: float,
    interior_pit: bool = False,
) -> None:
    kw: dict[str, Any] = {"cutoff_label": _format_ts(cutoff), "check_type": check_type, "rtol": rtol, "atol": atol}
    probe_counts: dict[str, int] | None = None
    if check_type == "random_time_truncation" or interior_pit:
        counts = state["pit" if interior_pit else "truncation"]
        counts[kw["cutoff_label"]] = 0
        kw["counts"] = counts
        # Limit evidence only. Any mismatch in the warmup prefix must still fail.
        if keys is None:
            kw["target"] = state["window"].target
        else:
            kw["target_keys"] = state.get("target_keys")
    elif check_type in _TRACKED_PROBES:
        probe_counts = {}
        kw["counts"] = probe_counts
    passed, diff, nan_cnt, samples = (
        _compare_wide_panels(full_df, trunc_df, **kw) if keys is None else _compare_long_values(full_df, trunc_df, keys=keys, **kw)
    )
    if probe_counts is not None:
        _record_probe_outcome(
            state, check_type, passed=passed, diff=diff, nan_cnt=nan_cnt,
            valid_finite_count=int(sum(probe_counts.values())), reason=reason,
        )
    state["diff"] = _merge_max_diff(state["diff"], diff)
    state["nan"] += nan_cnt
    if not passed:
        if state["reason"] is None:
            state["reason"] = reason
        state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])


_BLOCKED_PANEL_EXEC_METHODS: tuple[str, ...] = (
    "get_factor_values",
    "get_factor_values_unfiltered",
    "get_factor_values_unfiltered_chunked",
    "_get_factor_values_from_prepared_stock_chunks",
    "_get_factor_values_by_rebalance_pool",
    "_get_market_factor_values",
    "get_bar_factor_frame",
    "_apply_pit_adjustment",
)
_BLOCKED_ASHARE_EXEC_METHODS = _BLOCKED_PANEL_EXEC_METHODS


def _panel_or_dynamic_bar_precheck(factor: Any, *, bar_grid: bool) -> str | None:
    """Fast fail-closed check for missing required hooks or overridden execution paths."""
    if not isinstance(factor, FactorBase):
        return None
    has_two_stage = (
        bar_grid
        and intraday_streaming.is_intraday_to_daily_bar_slot(factor)
        and intraday_streaming.factor_supports_two_stage_intraday(factor)
    )
    if (
        (type(factor).calculate_factor is FactorBase.calculate_factor and not has_two_stage)
        or (not bar_grid and type(factor)._get_raw_data_for_factor is FactorBase._get_raw_data_for_factor)
    ):
        return "unverifiable_missing_raw_data_hook"
    inst_dict = getattr(factor, "__dict__", {})
    if any(
        name in inst_dict or getattr(type(factor), name) is not getattr(FactorBase, name)
        for name in _BLOCKED_PANEL_EXEC_METHODS
    ):
        return "unverifiable_overridden_execution_path"
    return None


def _extract_prepared_stock_chunk_spec(factor: Any) -> tuple[bool, tuple[Any, Any, str, int] | None]:
    has_attr = hasattr(factor, "_get_prepared_stock_chunk_spec")
    if not isinstance(factor, FactorBase) and not has_attr:
        return True, None
    get_spec = getattr(factor, "_get_prepared_stock_chunk_spec", None)
    if not callable(get_spec):
        return False, None
    try:
        spec = get_spec()
    except Exception:
        return False, None
    if spec is None:
        return True, None
    if not isinstance(spec, tuple) or len(spec) != 4:
        return False, None
    prepare_chunk, calculate_prepared, mode, min_total_rows = spec
    if not callable(prepare_chunk) or not callable(calculate_prepared) or not isinstance(mode, str) or not mode.strip():
        return False, None
    if isinstance(min_total_rows, (bool, np.bool_)) or not isinstance(min_total_rows, (int, np.integer)) or int(min_total_rows) < 0:
        return False, None
    return True, (prepare_chunk, calculate_prepared, mode, int(min_total_rows))


def _extract_rebalance_pool_spec(factor: Any) -> tuple[bool, dict[str, Any] | None]:
    try:
        return True, extract_rebalance_pool_spec(factor)
    except SideChannelDbReadError:
        raise
    except (TypeError, ValueError):
        return False, None


def _panel_declared_calendar(factor: Any) -> Any:
    cal = None
    resolver = getattr(factor, "_resolve_trading_calendar", None)
    if callable(resolver):
        with _optional_history_resolution(factor):
            cal = resolver()
    if cal is None:
        cal = getattr(factor, "session_calendar", None)
    if cal is None:
        slot_cal = getattr(getattr(factor, "slot", None), "calendar", None)
        if slot_cal is not None and (not hasattr(slot_cal, "load_profile") or getattr(slot_cal, "override", None) is not None):
            cal = slot_cal
    return cal


def _panel_session_days(factor: Any, raw_dates: pd.Series) -> tuple[Any, pd.Series]:
    """Assign exchange dates before clipping or checking calendar coverage."""
    cal = _panel_declared_calendar(factor)

    if raw_dates.dt.tz is not None:
        row_sessions = raw_dates.dt.tz_convert(getattr(cal, "timezone", None) or "Asia/Shanghai").dt.normalize().dt.tz_localize(None)
    else:
        row_sessions = raw_dates.dt.normalize()
    return cal, row_sessions


def _align_panel_session_dates(
    factor: Any,
    raw_dates: pd.Series,
    *,
    obs_mask: pd.Series | None = None,
) -> tuple[pd.Series, list[pd.Timestamp]]:
    cal, row_sessions = _panel_session_days(factor, raw_dates)
    checked_sessions = (
        row_sessions
        if obs_mask is None
        else row_sessions.loc[obs_mask.reindex(row_sessions.index, fill_value=False).astype(bool)]
    )
    unique_sessions = pd.DatetimeIndex(checked_sessions.dropna().drop_duplicates().sort_values())
    if cal is not None and hasattr(cal, "sessions") and not unique_sessions.empty:
        cal_sessions = pd.DatetimeIndex(pd.to_datetime(cal.sessions(unique_sessions.min(), unique_sessions.max()), errors="coerce")).normalize()
        if cal_sessions.tz is not None:
            cal_sessions = cal_sessions.tz_localize(None)
        valid_set = set(cal_sessions.dropna())
        cutoffs = [ts for ts in unique_sessions if ts in valid_set]
    else:
        cutoffs = list(unique_sessions)
    return row_sessions, cutoffs


def _resolve_panel_session_dates(
    factor: Any,
    raw_dates: pd.Series,
    *,
    obs_mask: pd.Series | None = None,
) -> tuple[bool, pd.Series, list[pd.Timestamp]]:
    from utils.time_axis.frequency import Frequency

    out_decl = getattr(factor, "OUTPUT_FREQUENCY", None) or getattr(factor, "output_frequency", None)
    parsed_out = Frequency.parse(str(out_decl)) if out_decl is not None else None
    if parsed_out is None or not parsed_out.is_valid or parsed_out.kind != "session":
        return False, raw_dates, list(pd.DatetimeIndex(raw_dates.drop_duplicates().sort_values()))
    row_sessions, cutoffs = _align_panel_session_dates(factor, raw_dates, obs_mask=obs_mask)
    return True, row_sessions, cutoffs


def _prepared_chunk_universe(factor: Any, raw: pd.DataFrame) -> tuple[str | None, list[Any]]:
    sym_col = "code" if "code" in raw.columns else ("stock_code" if "stock_code" in raw.columns else None)
    configured = sorted(set(getattr(factor, "all_stocks", None) or []), key=str)
    if configured:
        return sym_col, configured
    if sym_col is None or raw.empty:
        return sym_col, []
    return sym_col, sorted(raw[sym_col].dropna().unique().tolist(), key=str)


def _prepared_chunk_steps(factor: Any, raw: pd.DataFrame, *, requested_chunk_size: int | None) -> list[int]:
    _, stocks = _prepared_chunk_universe(factor, raw)
    n_stocks = len(stocks)
    if n_stocks <= 1:
        return [1]
    steps = {1}
    if n_stocks >= 3:
        steps.add(max(2, (n_stocks + 1) // 2))
    if requested_chunk_size is not None and 0 < requested_chunk_size < n_stocks:
        steps.add(int(requested_chunk_size))
    return sorted(steps)


@contextmanager
def _unfiltered_pool_state(factor: Any):
    has_dyn, has_mode = hasattr(factor, "use_dynamic_pool"), hasattr(factor, "dynamic_pool_mode")
    orig_dyn, orig_mode = getattr(factor, "use_dynamic_pool", False), getattr(factor, "dynamic_pool_mode", "factor")
    try:
        if has_dyn:
            factor.use_dynamic_pool = False
        if has_mode:
            factor.dynamic_pool_mode = "factor"
        yield
    finally:
        if has_dyn:
            factor.use_dynamic_pool = orig_dyn
        if has_mode:
            factor.dynamic_pool_mode = orig_mode


def _eval_prepared_chunk_panel(
    factor: Any, win_raw: pd.DataFrame, chunk_spec: tuple[Any, Any, str, int],
    *, step: int = 1, apply_pit: bool = False, initial_last_raw_data: Any = None,
    single_anchor_as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    prepare_chunk, calculate_prepared, _mode, min_total_rows = chunk_spec
    if win_raw.empty:
        return pd.DataFrame()
    sym_col, stocks = _prepared_chunk_universe(factor, win_raw)
    if not stocks or sym_col is None:
        chunk_stock_lists, grouped = [None], {0: win_raw.copy()}
    else:
        eff_step = len(stocks) if step <= 0 else step
        chunk_stock_lists = [stocks[offset : offset + eff_step] for offset in range(0, len(stocks), eff_step)]
        stock_to_cid = {s: idx // eff_step for idx, s in enumerate(stocks)}
        grouped = {int(cid): grp_df for cid, grp_df in win_raw.groupby(win_raw[sym_col].map(stock_to_cid), sort=True)}

    orig_stocks, has_all_stocks = getattr(factor, "all_stocks", None), hasattr(factor, "all_stocks")
    prev_last_raw = getattr(factor, "last_raw_data", None)
    raw_attrs = {k: v for k, v in (getattr(win_raw, "attrs", None) or {}).items() if k != "_sorted_by_code_date"}

    def _eval_once(entries, as_of: pd.Timestamp | None) -> pd.DataFrame | None:
        raw_cnt, parts_t, source_attrs_t = 0, [], []
        try:
            for grp, df in entries:
                if df.empty:
                    continue
                raw_cnt += len(df)
                if grp is not None and has_all_stocks:
                    factor.all_stocks = grp
                cin = pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, df, as_of) if apply_pit else df
                cin_attrs = dict(getattr(cin, "attrs", None) or {})
                if apply_pit:
                    _set_panel_raw_data(factor, cin)
                with forbidden_factor_db_read(factor):
                    part = prepare_chunk(cin)
                if not isinstance(part, pd.DataFrame):
                    raise TypeError(f"prepare_chunk must return DataFrame, got {type(part).__name__}")
                if not part.empty:
                    parts_t.append(part)
                    source_attrs_t.append(cin_attrs)
        finally:
            if has_all_stocks:
                factor.all_stocks = orig_stocks
        if raw_cnt < min_total_rows or not parts_t:
            return None
        if apply_pit:
            prep_t = pit_replay.concat_prepared_parts(
                parts_t, source_attrs_list=source_attrs_t, as_of=as_of,
            )
            _set_panel_raw_data(factor, prep_t)
        else:
            prep_t = pd.concat(parts_t, ignore_index=True)
        with forbidden_factor_db_read(factor):
            calc_out = calculate_prepared(prep_t)
        return factor._normalize_factor_dataframe(calc_out, prep_t)

    def _slice_df(src: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
        out = src.loc[mask].copy(deep=True)
        out.attrs = dict(raw_attrs)
        return out

    with _unfiltered_pool_state(factor):
        _set_panel_raw_data(factor, initial_last_raw_data)
        try:
            if apply_pit and "date" in win_raw.columns:
                effective_pit_window(factor)
                as_of_resolved = (
                    single_anchor_as_of
                    if single_anchor_as_of is not None
                    else pd.to_datetime(win_raw["date"], errors="raise").dt.normalize().max()
                )
            else:
                as_of_resolved = None
            ents = [
                (grp, _slice_df(src, slice(None)))
                for cid, grp in enumerate(chunk_stock_lists)
                if (src := grouped.get(cid)) is not None and not src.empty
            ]
            if (norm_out := _eval_once(ents, as_of_resolved)) is None:
                return pd.DataFrame()
        finally:
            _set_panel_raw_data(factor, prev_last_raw)
    return norm_out


def _check_prepared_chunk_parity(
    factor: Any, win_raw: pd.DataFrame, expected_panel: pd.DataFrame, chunk_spec: tuple[Any, Any, str, int],
    *, steps: list[int], apply_pit: bool, state: dict[str, Any], cutoff: pd.Timestamp,
    check_type: str, rtol: float, atol: float, initial_last_raw_data: Any = None,
    single_anchor_as_of: pd.Timestamp | None = None,
) -> None:
    for step in steps:
        try:
            prep_panel = _eval_prepared_chunk_panel(
                factor, win_raw, chunk_spec, step=step, apply_pit=apply_pit,
                initial_last_raw_data=initial_last_raw_data,
                single_anchor_as_of=single_anchor_as_of,
            )
        except Exception:
            state["reason"] = state["reason"] or "unverifiable_prepared_chunk_spec"
            return
        if prep_panel.empty != expected_panel.empty and state["reason"] is None:
            state["reason"] = "lookahead_prepared_chunk_spec_mismatch"
        _record_compare(
            state, prep_panel, expected_panel, keys=None, cutoff=cutoff,
            check_type=check_type, reason="lookahead_prepared_chunk_spec_mismatch", rtol=rtol, atol=atol,
        )
        if state["reason"] is not None:
            return


def _slice_bar_pit_window(
    src_raw: pd.DataFrame, raw_times: pd.Series, d: pd.Timestamp, pit_win: int | None,
) -> pd.DataFrame:
    sub = src_raw.loc[raw_times.le(d)].copy()
    if pit_win is not None and not sub.empty and "session_id" in sub.columns:
        sess = sorted(sub.sort_values("timestamp_utc")["session_id"].astype(str).unique())
        if len(sess) > pit_win:
            sub = sub.loc[sub["session_id"].astype(str).isin(set(sess[-pit_win:]))].copy()
    return sub


def _load_dynamic_bar_grid_inputs(
    factor: Any, *, target: str | None, pit_enabled: bool, pit_factor_col: str, price_adjusted_attr: str,
) -> tuple[dict[str, Any] | None, tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None] | None]:
    custom_fetch = type(factor)._fetch_market_bars is not FactorBase._fetch_market_bars
    bar_cache_key: str | None = None
    if custom_fetch:
        raw = factor._fetch_market_bars()
        bars_pre = getattr(factor, "market_bars", None)
        if pit_enabled or getattr(raw, "attrs", {}).get(price_adjusted_attr) or getattr(bars_pre, "attrs", {}).get(price_adjusted_attr):
            return None, (False, ["unverifiable_custom_fetch_market_bars"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", [], None)
        bars, calendars = (bars_pre.copy() if bars_pre is not None else None), getattr(factor, "market_calendars", None)
    else:
        gate_ctx = get_active_batch_causal_gate_context()
        bars, raw, calendars = _read_gate_slot_bars(factor, execution=False, adjust_signal=False)
        bar_cache_key = gate_ctx.last_bar_cache_key if gate_ctx is not None else None
        if getattr(bars, "attrs", {}).get(price_adjusted_attr) or getattr(raw, "attrs", {}).get(price_adjusted_attr):
            return None, (False, ["unverifiable_adjusted_raw"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", [], None)
    if raw is None or raw.empty:
        return None, _insufficient_observed_rejection()

    raw_work = raw
    if bars is not None and hasattr(raw, "attrs") and any(k in raw.attrs for k in _RAW_COVERAGE_KEYS):
        raw_work = raw.copy(deep=False)
        raw_work.attrs = _strip_coverage_attrs(raw.attrs)

    clock_cacheable = (
        not custom_fetch
        and isinstance(factor, FactorBase)
        and type(factor)._slot_clock is FactorBase._slot_clock
        and "_slot_clock" not in getattr(factor, "__dict__", ())
    )
    gate_ctx_2a = get_active_batch_causal_gate_context()
    if clock_cacheable and gate_ctx_2a is not None and bar_cache_key is not None:
        def _build_2a_bundle() -> tuple[_SafeFrozenFrame | None, _SafeFrozenFrame | None, bool, Any, np.ndarray]:
            clk = factor._slot_clock()
            ka = _clock_avail_map(clk) if clk is not None and not clk.empty else None
            ra = _map_bar_available_at(raw_work, ka) if ka is not None else None
            usc = ra is not None and not ra.isna().any()
            rt = ra if usc else pd.to_datetime(raw_work["timestamp_utc"])
            om = _observed_row_mask(raw_work, pit_factor_col=pit_factor_col).to_numpy(dtype=bool, copy=True)
            om.setflags(write=False)
            verified_ro, _, grid_by_col = gate_ctx_2a._collect_live_bar_ro()
            f_clk = _SafeFrozenFrame.from_dataframe(_rebind_identical_ro_columns(clk, grid_by_col), verified_ro=verified_ro) if (clk is not None and clk.columns.is_unique) else None
            f_ka = None
            if ka is not None and ka.columns.is_unique:
                if f_clk is not None:
                    for cname, cdata, has_mut in f_clk.columns:
                        if not has_mut:
                            verified_ro[id(cdata)] = (cdata, False)
                            if isinstance(inner := getattr(cdata, "_ndarray", None), np.ndarray): verified_ro[id(inner)] = (cdata, False)
                            grid_by_col.setdefault(cname, []).append(cdata)
                f_ka = _SafeFrozenFrame.from_dataframe(_rebind_identical_ro_columns(ka, grid_by_col), verified_ro=verified_ro)
            rt_arr = rt.array.copy()
            if isinstance(inner_rt := getattr(rt_arr, "_ndarray", rt_arr), np.ndarray): inner_rt.setflags(write=False)
            return f_clk, f_ka, usc, rt_arr, om
        f_clk, f_ka, use_slot_clock, rt_arr, om_arr = gate_ctx_2a.get_or_build_meta(
            ("bar_grid_2a_bundle_v1", bar_cache_key, pit_factor_col), _build_2a_bundle, size_bytes=len(raw_work) * 17 + 1024,
        )
        clock = f_clk.checkout() if isinstance(f_clk, _SafeFrozenFrame) else (factor._slot_clock() if f_clk is None else f_clk)
        key_avail = f_ka.checkout() if isinstance(f_ka, _SafeFrozenFrame) else (_clock_avail_map(clock) if (f_ka is None and clock is not None and not clock.empty) else f_ka)
        raw_times = pd.Series(rt_arr, index=raw_work.index, copy=False)
        obs_mask = pd.Series(om_arr, index=raw_work.index, copy=False)
    else:
        clock = None if custom_fetch else factor._slot_clock()
        key_avail = _clock_avail_map(clock) if clock is not None and not clock.empty else None
        raw_avail = _map_bar_available_at(raw_work, key_avail) if key_avail is not None else None
        use_slot_clock = raw_avail is not None and not raw_avail.isna().any()
        raw_times = raw_avail if use_slot_clock else pd.to_datetime(raw_work["timestamp_utc"])
        obs_mask = _observed_row_mask(raw_work, pit_factor_col=pit_factor_col)
    if _is_dynamic_pool_active(factor) and "session_id" in raw_work.columns:
        obs_mask = obs_mask & pd.Series(_gate_pool_mask(factor, raw_work), index=raw_work.index)
    if target:
        obs_mask = obs_mask & raw_work["session_id"].astype(str).ge(target)
    cutoffs = list(pd.DatetimeIndex(raw_times.loc[obs_mask].dropna().drop_duplicates().sort_values()))
    if len(cutoffs) < _MIN_OBSERVED_CUTOFFS:
        return None, _insufficient_observed_rejection()
    terminal_cutoff = (
        pd.Timestamp(clock[_AVAILABLE].max())
        if use_slot_clock and clock is not None and not clock.empty
        else cutoffs[-1]
    )
    return {
        "bars": bars,
        "calendars": calendars,
        "clock": clock,
        "raw_work": raw_work,
        "key_avail": key_avail,
        "use_slot_clock": use_slot_clock,
        "raw_times": raw_times,
        "cutoffs": cutoffs,
        "interior": cutoffs[:-1],
        "terminal_cutoff": terminal_cutoff,
        "bar_cache_key": bar_cache_key,
        "clock_cacheable": clock_cacheable,
    }, None


def _run_dynamic_bar_truncation_checks(
    factor: Any,
    bar_ctx: dict[str, Any],
    *,
    pit_enabled: bool,
    pit_factor_col: str,
    trunc_cutoffs: list[pd.Timestamp],
    period_bar_cutoffs: list[pd.Timestamp],
    rng: np.random.Generator,
    eval_bar_win: Any,
    bar_factor_frame: Any,
    state: dict[str, Any],
    rtol: float,
    atol: float,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.Series | None, Any]:
    raw_work = bar_ctx["raw_work"]
    bars = bar_ctx["bars"]
    calendars = bar_ctx["calendars"]
    key_avail = bar_ctx["key_avail"]
    use_slot_clock = bar_ctx["use_slot_clock"]
    raw_times = bar_ctx["raw_times"]
    cutoffs = bar_ctx["cutoffs"]
    max_cutoff = bar_ctx["terminal_cutoff"] if use_slot_clock else None

    gate_ctx, bar_cache_key = get_active_batch_causal_gate_context(), bar_ctx.get("bar_cache_key")
    baseline_key: str | None = None
    if pit_enabled and gate_ctx is not None and bar_cache_key is not None:
        baseline_key = f"{bar_cache_key}|pit_baseline_v1|{pit_factor_col}|{_normalize_as_of_key(max_cutoff)}"
        def _build_pit_baseline() -> tuple[pd.DataFrame | None, pd.DataFrame]:
            adj_in = _prepare_bar_window_input(factor, bars, raw_work, calendars, pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=max_cutoff, readonly_output=True)
            return getattr(factor, "market_bars", None), adj_in
        fixed_full_bars, fixed_full_in = gate_ctx.get_or_build_baseline(baseline_key, _build_pit_baseline)
        bar_ctx["baseline_key"] = baseline_key
        _bind_bar_context(factor, fixed_full_bars, fixed_full_in, calendars)
    elif pit_enabled:
        fixed_full_in = _prepare_bar_window_input(factor, bars, raw_work.copy(), calendars, pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=max_cutoff)
        fixed_full_bars = getattr(factor, "market_bars", None)
    else:
        fixed_full_in, fixed_full_bars = None, None
    fixed_times = (
        (_map_bar_available_at(fixed_full_in, key_avail) if use_slot_clock and key_avail is not None else pd.to_datetime(fixed_full_in["timestamp_utc"]))
        if pit_enabled
        else None
    )

    def _eval_bar_trunc(tau: pd.Timestamp, *, use_probe_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        mask_tau = raw_times.le(tau)
        with _scoped_dynamic_pool_prefix(factor, _max_session_ts(raw_work, mask_tau)) as allowed_stocks:
            scoped_mask = mask_tau & raw_work["instrument_id"].isin(allowed_stocks) if allowed_stocks is not None else mask_tau
            sub_out = _eval_cached_bar_trunc(
                factor, bar_ctx, fixed_full_in, fixed_full_bars, fixed_times, scoped_mask, tau, allowed_stocks,
                pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, eval_bar_win=eval_bar_win,
                bar_factor_frame=bar_factor_frame, use_probe_cache=use_probe_cache,
            )
        sub_raw = raw_work.loc[mask_tau, _BAR_KEYS]
        if _is_dynamic_pool_active(factor):
            sub_out = sub_raw.merge(sub_out, on=_BAR_KEYS, how="left", validate="one_to_one")
        return sub_raw, sub_out

    first_tau = _bar_pre_eval(trunc_cutoffs, bar_ctx["gap_cutoffs"])
    sub_pair_0 = _eval_bar_trunc(first_tau) if first_tau is not None else None
    if pit_enabled:
        assert fixed_full_in is not None
        if gate_ctx is not None and baseline_key is not None and (iso_bl := gate_ctx.checkout_baseline(baseline_key)) is not None:
            full_eval_bars, full_eval_in = iso_bl
        elif gate_ctx is not None and bar_cache_key is not None:
            full_eval_bars, full_eval_in = fixed_full_bars, fixed_full_in.copy(deep=False)
            full_eval_in.attrs = _clone_slot_attrs(dict(fixed_full_in.attrs))
        else:
            full_eval_bars, full_eval_in = fixed_full_bars, fixed_full_in.copy()
        _bind_bar_context(factor, full_eval_bars, full_eval_in, calendars)
        if _is_dynamic_pool_active(factor) and getattr(factor, "dynamic_pool_mode", "factor") == "factor":
            full_df, bar_ctx["full_union_df"] = _eval_bar_grid_factor_frame(
                factor, full_eval_in, bar_factor_frame=bar_factor_frame, return_unfiltered=True,
            )
        else:
            full_df = _eval_bar_grid_factor_frame(factor, full_eval_in, bar_factor_frame=bar_factor_frame)
    elif gate_ctx is not None and bar_cache_key is not None:
        raw_ro = raw_work.copy(deep=False)
        ro_attrs = _clone_slot_attrs(dict(raw_work.attrs))
        if bars is not None:
            ro_attrs.update({k: _clone_slot_attrs({k: bars.attrs[k]})[k] for k in _RAW_COVERAGE_KEYS if k in bars.attrs})
        raw_ro.attrs = ro_attrs
        _bind_bar_context(factor, bars, raw_ro, calendars)
        full_df = _eval_bar_grid_factor_frame(factor, raw_ro, bar_factor_frame=bar_factor_frame)
    else:
        full_df = eval_bar_win(raw_work.copy(), None)

    if use_slot_clock and key_avail is not None:
        active = _active_interior(
            full_df.merge(key_avail, on=_BAR_KEYS, how="left", validate="many_to_one"), _AVAILABLE, bar_ctx["interior"],
        )
    else:
        active = _active_interior(full_df, "timestamp_utc", bar_ctx["interior"])
    bar_ctx["active_interior"] = active
    state["active_interior_count"] = len(active)
    if active:
        trunc_cutoffs[:] = _supplement_active_cutoffs(
            trunc_cutoffs, active, [], period_bar_cutoffs, len(trunc_cutoffs), rng,
            preserve_priority=bar_ctx.get("trunc_preserve_priority", ()),
            pinned_cutoffs=_pin_comparable_prefix(first_tau, active),
        )
        events = _sparse_events(raw_work, raw_times, bar_ctx["interior"], pit_factor_col,
                                bar_ctx["pool_cutoffs"], period_bar_cutoffs, active,
                                calendar=_panel_declared_calendar(factor))
        trunc_cutoffs[:] = _cover_events(state, trunc_cutoffs, events, active, pinned=first_tau,
                                         gaps=bar_ctx["gap_cutoffs"])
    for tau in _including_pre_eval(trunc_cutoffs, first_tau, replay=pit_enabled):
        if tau == first_tau and sub_pair_0 is not None:
            sub_raw, sub_df = sub_pair_0
            sub_pair_0 = None
        else:
            sub_raw, sub_df = _eval_bar_trunc(tau)
        full_inner = sub_raw[_BAR_KEYS].merge(full_df, on=_BAR_KEYS, how="inner")
        if pit_enabled and _is_target_only_omission(full_df, full_inner, sub_df, "timestamp_utc", tau, key_avail=key_avail if use_slot_clock else None):
            state["truncation"][_format_ts(tau)] = "missing_target"
            del sub_raw, sub_df, full_inner
            continue
        full_slice = sub_raw[_BAR_KEYS].merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one")
        _record_compare(
            state, full_slice, sub_df, keys=_BAR_KEYS, cutoff=tau,
            check_type="random_time_truncation", reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol,
        )
        del sub_raw, sub_df, full_inner, full_slice
    state["finite"] = _has_finite_obs(full_df, wide=False)
    return full_df, fixed_full_in, fixed_full_bars, fixed_times, _eval_bar_trunc


def _trim_bar_pit_cache_entry(
    raw_work: pd.DataFrame, raw_times: pd.Series, d: pd.Timestamp, pit_df: pd.DataFrame,
) -> pd.DataFrame:
    """Retain only cutoff-d rows needed by I7 after full-prefix scale checks finish."""
    dkeys = raw_work.loc[raw_times.eq(d), _BAR_KEYS].reset_index(drop=True)
    dkeys.attrs = {}
    if dkeys.empty or pit_df.empty:
        return dkeys.assign(factor_value=np.nan)
    pit_plain = pit_df[[*_BAR_KEYS, "factor_value"]].copy(deep=False)
    pit_plain.attrs = {}
    return dkeys.merge(pit_plain, on=_BAR_KEYS, how="left", validate="one_to_one")


def _run_dynamic_bar_future_and_scale_probes(
    factor: Any,
    bar_ctx: dict[str, Any],
    full_df: pd.DataFrame,
    fixed_full_in: pd.DataFrame | None,
    fixed_full_bars: pd.DataFrame | None,
    fixed_times: pd.Series | None,
    eval_bar_win: Any,
    eval_bar_trunc: Any,
    bar_factor_frame: Any,
    *,
    pit_enabled: bool,
    pit_factor_col: str,
    period_bar_cutoffs: list[pd.Timestamp],
    trunc_cutoffs: list[pd.Timestamp],
    n_pit_samples: int,
    rng: np.random.Generator,
    bar_pit_cache: dict[pd.Timestamp, pd.DataFrame],
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> tuple[pd.Timestamp | None, list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp]]:
    raw_work = bar_ctx["raw_work"]
    calendars = bar_ctx["calendars"]
    use_slot_clock = bar_ctx["use_slot_clock"]
    raw_times = bar_ctx["raw_times"]
    cutoffs = bar_ctx["cutoffs"]
    interior = bar_ctx["interior"]
    max_cutoff = bar_ctx["terminal_cutoff"] if use_slot_clock else None
    pit_win = bar_ctx["pit_win"]

    active = bar_ctx["active_interior"]
    active_bar_probe_tau = active[len(active) // 2] if active else None

    if state["reason"] is None and len(cutoffs) >= 2 and active_bar_probe_tau is None:
        checks.append("future_factor_probe_skipped:no_active_interior")
    elif state["reason"] is None and len(cutoffs) >= 2:
        probe_tau = active_bar_probe_tau
        probe_src = fixed_full_in if pit_enabled else raw_work
        probe_times = fixed_times if pit_enabled else raw_times
        assert probe_src is not None and probe_times is not None
        pkeys = probe_src.loc[probe_times.le(probe_tau), _BAR_KEYS]

        def _eval_mut_bar(mut: pd.DataFrame) -> pd.DataFrame:
            if pit_enabled:
                _bind_bar_context(factor, _sync_bars_factor_col(fixed_full_bars, mut, pit_factor_col), mut, calendars)
                out_m = _eval_bar_grid_factor_frame(factor, mut, bar_factor_frame=bar_factor_frame)
            else:
                out_m = eval_bar_win(mut, None)
            return pkeys.merge(out_m, on=_BAR_KEYS, how="left", validate="one_to_one")

        _run_future_factor_probe(
            probe_src, probe_times.gt(probe_tau), pit_factor_col, probe_tau, keys=_BAR_KEYS,
            eval_probe_fn=_eval_mut_bar,
            base_slice_fn=lambda: pkeys.merge(eval_bar_trunc(probe_tau, use_probe_cache=False)[1], on=_BAR_KEYS, how="left", validate="one_to_one"),
            state=state, checks=checks, rtol=rtol, atol=atol,
        )

    split_bar_cutoffs = (
        _gate_find_split_interior_dates(
            raw_work, raw_times, interior, pit_factor_col,
            bar_cache_key=(bar_ctx.get("bar_cache_key") if bar_ctx.get("clock_cacheable", True) or not use_slot_clock else None),
            use_slot_clock=use_slot_clock,
        )
        if pit_enabled else []
    )
    pit_candidates = _select_cutoffs(interior, n_pit_samples, rng, priority=split_bar_cutoffs) if split_bar_cutoffs else []
    pit_cutoffs: list[pd.Timestamp] = []

    if pit_enabled and state["reason"] is None and cutoffs:
        gate_ctx, probe_bar_key, bars = get_active_batch_causal_gate_context(), _probe_bar_key(bar_ctx), bar_ctx["bars"]
        full_union_df = bar_ctx.get("full_union_df")
        union_pit_ok = True if full_union_df is not None else None
        bar_pit_union_cache: dict[pd.Timestamp, pd.DataFrame] = {}

        gfs_scale_digest: str | None = None
        mut_override: tuple[pd.DataFrame | None, bool] | None = None
        mutated_raw_box: list[pd.DataFrame | None] = [None]
        gfs_sym_col: str | None = None
        gfs_scale_spec: dict[Any, float] | float | None = None
        if gate_ctx is not None and probe_bar_key is not None:
            gfs_scale_spec, gfs_sym_col, gfs_ok = _draw_global_factor_scale_spec(
                raw_work, pit_factor_col, rng, gate_ctx=gate_ctx, meta_key=("gfs_valid_syms_1d_v1", probe_bar_key, pit_factor_col),
            )
            gfs_scale_digest = _scale_map_digest(gfs_scale_spec) if (gfs_ok and gfs_scale_spec is not None) else None
            mut_override = (raw_work, True) if gfs_scale_digest is not None else (None, False)

        def _get_mutated_raw(fallback: pd.DataFrame) -> pd.DataFrame:
            if gfs_scale_spec is None: return fallback
            if mutated_raw_box[0] is None:
                _, p_raw = _pristine_bar_pair(gate_ctx, probe_bar_key, bars, raw_work)
                mutated_raw_box[0] = _apply_global_factor_scale_spec(p_raw, pit_factor_col, gfs_sym_col, gfs_scale_spec)
            return mutated_raw_box[0]

        def _eval_global_mut(mut: pd.DataFrame) -> pd.DataFrame:
            nonlocal union_pit_ok
            if gate_ctx is not None and probe_bar_key is not None and gfs_scale_digest is not None:
                def _build_gfs() -> tuple[pd.DataFrame | None, pd.DataFrame]:
                    p_bars, _ = _pristine_bar_pair(gate_ctx, probe_bar_key, bars, raw_work)
                    return _prepare_bar_window_pair(factor, p_bars, _get_mutated_raw(mut), calendars, pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=max_cutoff)
                pair = gate_ctx.get_or_build_probe_pair(
                    (probe_bar_key, "1d_gfs_prep", pit_factor_col, gfs_scale_digest, _ts_key(max_cutoff)),
                    _build_gfs,
                )
                assert pair is not None
                _bind_bar_context(factor, pair[0], pair[1], calendars)
                res = _eval_bar_grid_factor_frame(factor, pair[1], bar_factor_frame=bar_factor_frame, return_unfiltered=(full_union_df is not None))
            else:
                res = eval_bar_win(mut, max_cutoff, return_unfiltered=(full_union_df is not None))
            if full_union_df is None: return res
            masked_m, unfilt_m = res
            if not _compare_long_values(full_union_df, unfilt_m, keys=_BAR_KEYS, cutoff_label=_format_ts(cutoffs[-1]), check_type="global_factor_scale_probe", rtol=rtol, atol=atol)[0]:
                union_pit_ok = False
            del unfilt_m
            return masked_m

        mutated_bar_raw = _run_global_factor_scale_probe(
            raw_work, pit_factor_col, full_df, keys=_BAR_KEYS, cutoff=cutoffs[-1],
            eval_probe_fn=_eval_global_mut, rng=rng, state=state, checks=checks, rtol=rtol, atol=atol,
            mutated_override=mut_override,
        )
        if mutated_bar_raw is not None and state["reason"] is None and len(cutoffs) >= 2:
            if bar_ctx["sample_active"]:
                pts = _build_interior_pit_pts(split_bar_cutoffs, period_bar_cutoffs, active_bar_probe_tau, trunc_cutoffs, n_pit_samples=n_pit_samples, active=active)
            else:
                pts = _build_interior_pit_pts(pit_candidates, period_bar_cutoffs, active_bar_probe_tau, trunc_cutoffs)
            pending_union_raw: dict[pd.Timestamp, pd.DataFrame] = {}

            def _store_trimmed_bar_pit(d: pd.Timestamp, raw_out: pd.DataFrame) -> None:
                bar_pit_cache[d] = _trim_bar_pit_cache_entry(raw_work, raw_times, d, raw_out)

            pit_pair_tag = gfs_scale_digest if gfs_scale_digest is not None else "mut"
            mut_raw_fn = lambda: _get_mutated_raw(mutated_bar_raw)

            def _eval_int_raw(d: pd.Timestamp) -> pd.DataFrame:
                res = _eval_cached_bar_pit_int(
                    factor, bar_ctx, lambda: raw_work, d, pit_pair_tag, pit_factor_col=pit_factor_col,
                    eval_bar_win=eval_bar_win, bar_factor_frame=bar_factor_frame, return_unfiltered=(full_union_df is not None),
                    mut_src_fn=mut_raw_fn, is_mut_branch=False,
                )
                if full_union_df is None: return res
                pending_union_raw[d] = res[1]
                return res[0]

            def _eval_int_mut(d: pd.Timestamp) -> pd.DataFrame:
                nonlocal union_pit_ok
                res = _eval_cached_bar_pit_int(
                    factor, bar_ctx, mut_raw_fn, d, pit_pair_tag, pit_factor_col=pit_factor_col,
                    eval_bar_win=eval_bar_win, bar_factor_frame=bar_factor_frame, return_unfiltered=(full_union_df is not None),
                    mut_src_fn=mut_raw_fn, is_mut_branch=True,
                )
                if full_union_df is None: return res
                masked_m, unfilt_m = res
                if (raw_u := pending_union_raw.pop(d, None)) is not None:
                    if not _compare_long_values(raw_u, unfilt_m, keys=_BAR_KEYS, cutoff_label=_format_ts(d), check_type="global_factor_scale_probe", rtol=rtol, atol=atol)[0]:
                        union_pit_ok = False
                    bar_pit_union_cache[d] = _trim_bar_pit_cache_entry(raw_work, raw_times, d, raw_u)
                    del raw_u
                del unfilt_m
                return masked_m

            pit_cutoffs = _run_interior_global_scale_checks(
                pts, keys=_BAR_KEYS, eval_raw_fn=_eval_int_raw, eval_mut_fn=_eval_int_mut,
                state=state, rtol=rtol, atol=atol, on_cutoff_compared=_store_trimmed_bar_pit,
            )
            pending_union_raw.clear()
        bar_ctx["union_pit_ok"] = union_pit_ok
        bar_ctx["bar_pit_union_cache"] = bar_pit_union_cache
        mutated_raw_box.clear()
        del mutated_bar_raw

    return active_bar_probe_tau, pit_cutoffs, pit_candidates, split_bar_cutoffs


def _run_dynamic_bar_bfill_nan_probe(
    factor: Any,
    bar_ctx: dict[str, Any],
    active_bar_probe_tau: pd.Timestamp | None,
    eval_bar_win: Any,
    bar_factor_frame: Any,
    *,
    pit_enabled: bool,
    pit_factor_col: str,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> None:
    raw_work = bar_ctx["raw_work"]
    bars = bar_ctx["bars"]
    calendars = bar_ctx["calendars"]
    key_avail = bar_ctx["key_avail"]
    use_slot_clock = bar_ctx["use_slot_clock"]
    raw_times = bar_ctx["raw_times"]
    cutoffs = bar_ctx["cutoffs"]

    if state["reason"] is None and len(cutoffs) >= 2 and active_bar_probe_tau is None:
        checks.append("bfill_nan_probe_skipped:no_active_interior")
        return
    if not (state["reason"] is None and len(cutoffs) >= 2):
        return
    probe_tau = active_bar_probe_tau
    assert probe_tau is not None
    num_cols, target_mask = _nan_probe_columns(raw_work, pit_factor_col), raw_times.eq(probe_tau)
    if not (num_cols and target_mask.any()):
        return
    probe_full = raw_work.copy()
    for col in num_cols:
        probe_full[col] = probe_full[col].astype(float)
        probe_full.loc[target_mask, col] = np.nan
    probe_trunc = probe_full.loc[raw_times.le(probe_tau)].copy()
    try:
        full_in = _prepare_bar_window_input(
            factor, bars, probe_full, calendars, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
            pit_as_of=(bar_ctx["terminal_cutoff"] if pit_enabled and use_slot_clock else None),
        )
        full_probe_bars = getattr(factor, "market_bars", None) if pit_enabled else None
        full_probe = _eval_bar_grid_factor_frame(factor, full_in, bar_factor_frame=bar_factor_frame)
        full_in_times = (
            _map_bar_available_at(full_in, key_avail)
            if pit_enabled and use_slot_clock and key_avail is not None
            else pd.to_datetime(full_in["timestamp_utc"])
        )
        with _scoped_dynamic_pool_prefix(factor, _max_session_ts(probe_trunc)) as allowed_stocks:
            scoped_trunc = (
                probe_trunc.loc[probe_trunc["instrument_id"].isin(allowed_stocks)].copy()
                if allowed_stocks is not None
                else probe_trunc
            )
            pre_adj_trunc = full_in.loc[full_in_times.le(probe_tau)] if pit_enabled else None
            if pre_adj_trunc is not None and allowed_stocks is not None:
                pre_adj_trunc = pre_adj_trunc.loc[pre_adj_trunc["instrument_id"].isin(allowed_stocks)]
            trunc_probe = eval_bar_win(
                scoped_trunc, probe_tau,
                pre_adj=pre_adj_trunc,
                pre_bars=full_probe_bars,
            )
        del full_in, full_probe_bars, full_in_times, probe_full
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        checks.append(f"bfill_nan_probe_skipped:{type(exc).__name__}")
    else:
        checks.append("bfill_nan_probe")
        pkeys = probe_trunc[_BAR_KEYS]
        if not (pit_enabled and _is_target_only_omission(full_probe, pkeys.merge(full_probe, on=_BAR_KEYS, how="inner"), pkeys.merge(trunc_probe, on=_BAR_KEYS, how="inner"), "timestamp_utc", probe_tau, key_avail=key_avail if use_slot_clock else None)):
            _record_compare(
                state, pkeys.merge(full_probe, on=_BAR_KEYS, how="left", validate="one_to_one"),
                pkeys.merge(trunc_probe, on=_BAR_KEYS, how="left", validate="one_to_one"),
                keys=_BAR_KEYS, cutoff=probe_tau, check_type="bfill_nan_probe",
                reason="lookahead_bfill_nan_probe_mismatch", rtol=rtol, atol=atol,
            )
        del full_probe, trunc_probe
    del probe_trunc


def _run_dynamic_bar_i7_probe(
    factor: Any,
    bar_ctx: dict[str, Any],
    full_df: pd.DataFrame,
    fixed_full_in: pd.DataFrame | None,
    fixed_full_bars: pd.DataFrame | None,
    eval_bar_win: Any,
    bar_factor_frame: Any,
    *,
    pit_cutoffs: list[pd.Timestamp],
    pit_candidates: list[pd.Timestamp],
    split_bar_cutoffs: list[pd.Timestamp],
    pit_factor_col: str,
    n_pit_samples: int,
    bar_pit_cache: dict[pd.Timestamp, pd.DataFrame],
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> bool | None:
    raw_work, calendars, raw_times, cutoffs = bar_ctx["raw_work"], bar_ctx["calendars"], bar_ctx["raw_times"], bar_ctx["cutoffs"]
    max_cutoff_key = _ts_key(bar_ctx["terminal_cutoff"] if bar_ctx["use_slot_clock"] else None)
    gate_ctx, probe_bar_key = get_active_batch_causal_gate_context(), _probe_bar_key(bar_ctx)

    i7_bar_pts = _distinct_split_sample_cutoffs(
        raw_work, raw_times, pit_cutoffs, pit_candidates, set(split_bar_cutoffs), pit_factor_col, n_pit_samples,
    )

    full_union_df = bar_ctx.get("full_union_df")
    bar_pit_union_cache: dict[pd.Timestamp, pd.DataFrame] = bar_ctx.get("bar_pit_union_cache") or {}
    union_i7 = {"ok": True, "rounds": 0, "has_obs": False}

    def _bar_pit_pair(d: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
        dkeys = raw_work.loc[raw_times.eq(d), _BAR_KEYS].reset_index(drop=True)
        dkeys.attrs = {}
        pit_d = bar_pit_cache.get(d)
        pit_union_d = bar_pit_union_cache.get(d) if full_union_df is not None else None
        if pit_d is None:
            res = _eval_cached_bar_pit_int(factor, bar_ctx, lambda: raw_work, d, "raw", pit_factor_col=pit_factor_col, eval_bar_win=eval_bar_win, bar_factor_frame=bar_factor_frame, return_unfiltered=(full_union_df is not None))
            if full_union_df is not None:
                pit_d = _trim_bar_pit_cache_entry(raw_work, raw_times, d, res[0])
                pit_union_d = _trim_bar_pit_cache_entry(raw_work, raw_times, d, res[1])
            else:
                pit_d = _trim_bar_pit_cache_entry(raw_work, raw_times, d, res)
        else:
            aligned_pit, _, _ = _keys_equal_aligned(dkeys, pit_d, _BAR_KEYS)
            if not aligned_pit:
                pit_plain = pit_d[[*_BAR_KEYS, "factor_value"]].copy(deep=False)
                pit_plain.attrs = {}
                pit_d = dkeys.merge(pit_plain, on=_BAR_KEYS, how="left", validate="one_to_one")
        if full_union_df is not None and union_i7["ok"]:
            if pit_union_d is None:
                union_i7["ok"] = False
            else:
                fu_plain = full_union_df[[*_BAR_KEYS, "factor_value"]].copy(deep=False)
                fu_plain.attrs = {}
                ok_u, _, _, _ = _compare_long_values(
                    pit_union_d, dkeys.merge(fu_plain, on=_BAR_KEYS, how="left", validate="one_to_one"),
                    keys=_BAR_KEYS, cutoff_label=_format_ts(d),
                    check_type="price_scale_invariant_probe", rtol=rtol, atol=atol,
                )
                if not ok_u:
                    union_i7["ok"] = False
        full_plain = full_df[[*_BAR_KEYS, "factor_value"]].copy(deep=False)
        full_plain.attrs = {}
        return pit_d, dkeys.merge(full_plain, on=_BAR_KEYS, how="left", validate="one_to_one")

    i7_round_idx = 0

    def _bar_scaled_full(s_map: Mapping[Any, float]) -> pd.DataFrame | None:
        nonlocal i7_round_idx
        r_idx = i7_round_idx; i7_round_idx += 1
        assert fixed_full_in is not None
        def _build_i7() -> tuple[pd.DataFrame | None, pd.DataFrame] | None:
            bl_pair = gate_ctx.checkout_baseline(bl_k) if (gate_ctx is not None and (bl_k := bar_ctx.get("baseline_key")) is not None) else None
            src_bars, src_in = bl_pair if bl_pair is not None else (fixed_full_bars, fixed_full_in)
            s_in, dg = _apply_i7_price_volume_scale(src_in, s_map)
            s_bars, db = _apply_i7_price_volume_scale(src_bars, s_map) if src_bars is not None else (None, False)
            return (s_bars, s_in) if (dg or db) else None
        pair = (
            gate_ctx.get_or_build_probe_pair((probe_bar_key, "1d_i7", r_idx, _scale_map_digest(s_map), pit_factor_col, max_cutoff_key), _build_i7)
            if (gate_ctx is not None and probe_bar_key is not None) else _build_i7()
        )
        if pair is None: return None
        scaled_bars, scaled_in = pair
        _bind_bar_context(factor, scaled_bars, scaled_in, calendars)
        if full_union_df is not None:
            out, unfilt_s = _eval_bar_grid_factor_frame(
                factor, scaled_in, bar_factor_frame=bar_factor_frame, return_unfiltered=True,
            )
            if union_i7["ok"]:
                ok_u, _, _, _ = _compare_long_values(
                    unfilt_s, full_union_df, keys=_BAR_KEYS,
                    cutoff_label=_format_ts(cutoffs[-1]) if cutoffs else "",
                    check_type="price_scale_invariant_probe", rtol=rtol, atol=atol,
                )
                if not ok_u:
                    union_i7["ok"] = False
                union_i7["rounds"] += 1
                union_i7["has_obs"] = (
                    union_i7["has_obs"]
                    or _has_finite_obs(full_union_df, wide=False)
                    or _has_finite_obs(unfilt_s, wide=False)
                )
            del unfilt_s
        else:
            out = _eval_bar_grid_factor_frame(factor, scaled_in, bar_factor_frame=bar_factor_frame)
        del scaled_in, scaled_bars
        return out

    i7_rounds_override = (
        _gate_i7_scale_rounds(gate_ctx, ("i7_rounds_v1", probe_bar_key, "1d_i7", pit_factor_col, max_cutoff_key), fixed_full_in, fixed_full_bars)
        if (gate_ctx is not None and probe_bar_key is not None)
        else None
    )
    psi = _measure_price_scale_invariant(
        factor, pit_cutoffs=i7_bar_pts, scale_frames=(fixed_full_in, fixed_full_bars),
        eval_pit_pair_fn=_bar_pit_pair, eval_full_scaled_fn=_bar_scaled_full,
        full_out=full_df, state=state, checks=checks,
        cutoff_label=_format_ts(cutoffs[-1]) if cutoffs else "", rtol=rtol, atol=atol,
        scale_rounds_override=i7_rounds_override,
    )
    if full_union_df is not None:
        needs_scale_rounds = _has_price_or_volume_columns(fixed_full_in, fixed_full_bars)
        state["unfiltered_union_verified"] = bool(
            state["reason"] is None
            and psi is True
            and bar_ctx.get("union_pit_ok") is True
            and union_i7["ok"] is True
            and _has_finite_obs(full_union_df, wide=False)
            and (not needs_scale_rounds or (union_i7["rounds"] > 0 and union_i7["has_obs"]))
        )
    return psi


def _shock_bar_rows(df: pd.DataFrame, mask: pd.Series, *, pit_factor_col: str | None = None) -> pd.DataFrame:
    out = df.copy()
    if mask.any():
        for col in (*ADJUSTABLE_PRICE_FIELDS, "money"):
            if col in out.columns: out.loc[mask, col] = pd.to_numeric(out.loc[mask, col], errors="coerce").fillna(1.0) * 1e6 + 1e3
        if "volume" in out.columns: out.loc[mask, "volume"] = 0.0
        if pit_factor_col and pit_factor_col in out.columns: out.loc[mask, pit_factor_col] = pd.to_numeric(out.loc[mask, pit_factor_col], errors="coerce").fillna(1.0) * 4.0
    return out


def _compare_stage1_frames(actual: pd.DataFrame, expected: pd.DataFrame, *, feature_cols: list[str], cutoff_label: str, check_type: str, rtol: float, atol: float) -> tuple[bool, float | None, int, list[dict[str, Any]], int]:
    keys = ["session_id", "instrument_id"]
    a_sub, e_sub = (df[[*keys, *feature_cols]].sort_values(keys, kind="mergesort").reset_index(drop=True) for df in (actual, expected))
    if len(a_sub) != len(e_sub) or not a_sub[keys].equals(e_sub[keys]):
        return False, None, 1, [{"check_type": check_type, "cutoff": cutoff_label, "reason": "key_mismatch"}], 0
    max_diff, nan_cnt, samples, finite_total, ok_all = None, 0, [], 0, True
    for col in feature_cols:
        exp_v, act_v = _series_to_float_array(e_sub[col]), _series_to_float_array(a_sub[col])
        finite_total += int(np.count_nonzero(np.isfinite(exp_v) & np.isfinite(act_v)))
        ok_c, diff_c, nan_c, bad_c = _compare_value_arrays(exp_v, act_v, rtol=rtol, atol=atol)
        max_diff, nan_cnt = _merge_max_diff(max_diff, diff_c), nan_cnt + nan_c
        if not ok_c:
            ok_all = False
            samples.extend(_mismatch_sample(check_type, cutoff_label, e_sub.at[i, "instrument_id"], act_v[i], exp_v[i], "date", pd.Timestamp(e_sub.at[i, "session_id"])) for i in np.flatnonzero(bad_c)[: max(0, 5 - len(samples))])
    return ok_all, max_diff, nan_cnt, samples, finite_total


def _eval_stage2_frame(factor: Any, daily_in: pd.DataFrame, *, return_unfiltered: bool = False) -> Any:
    return intraday_streaming.eval_stage2_daily_panel(factor, daily_in, pool_mask_fn=(_gate_pool_mask if _is_dynamic_pool_active(factor) else None), return_unfiltered=return_unfiltered)


def _verify_overlap_window_invariance(factor: Any, *, full_grid: pd.DataFrame, full_df: pd.DataFrame, clock: pd.DataFrame | None, state: dict[str, Any], checks: list[str], rtol: float, atol: float, bar_factor_frame: Any) -> None:
    if state["reason"] is not None or not intraday_streaming.is_intraday_to_daily_bar_slot(factor) or intraday_streaming.factor_supports_two_stage_intraday(factor): return
    if (overlap := intraday_streaming.resolve_overlap_sessions(factor)) is None or full_grid.empty or "session_id" not in full_grid.columns: return
    chunk_sessions, sessions, eff_lb = intraday_streaming.resolve_intraday_chunk_sessions(factor), sorted(full_grid["session_id"].astype(str).unique()), effective_pit_window(factor)
    src_clk = clock if (clock is not None and not clock.empty) else full_grid
    daily_targets = intraday_streaming.daily_keys_from_bar_grid(src_clk if "observed" in src_clk.columns else src_clk.assign(observed=True))
    grid_sess, ok = full_grid["session_id"].astype(str), True
    for t_sessions, c_clk in intraday_streaming.iter_session_chunks(src_clk, chunk_sessions, overlap_sessions=overlap):
        read_set = set(c_clk["session_id"].astype(str).unique())
        if sessions[0] in read_set: continue
        sub_out = _eval_bar_grid_factor_frame(factor, full_grid.loc[grid_sess.isin(read_set)].copy(), bar_factor_frame=bar_factor_frame)
        tk = daily_targets.loc[daily_targets["session_id"].isin(set(t_sessions)), _BAR_KEYS].reset_index(drop=True); tk.attrs = {}
        ok = _compare_long_values(tk.merge(sub_out, on=_BAR_KEYS, how="left", validate="one_to_one"), tk.merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one"), keys=_BAR_KEYS, cutoff_label=_format_ts(pd.Timestamp(t_sessions[-1])), check_type="intraday_overlap_window_invariance", rtol=rtol, atol=atol)[0]
        if not ok: break
    if ok and eff_lb is not None and len(sessions) > eff_lb:
        lb_out = _eval_bar_grid_factor_frame(factor, full_grid.loc[grid_sess.isin(set(sessions[-eff_lb:]))].copy(), bar_factor_frame=bar_factor_frame)
        lk = daily_targets.loc[daily_targets["session_id"].eq(sessions[-1]), _BAR_KEYS].reset_index(drop=True); lk.attrs = {}
        ok = _compare_long_values(lk.merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one"), lk.merge(lb_out, on=_BAR_KEYS, how="left", validate="one_to_one"), keys=_BAR_KEYS, cutoff_label=_format_ts(pd.Timestamp(sessions[-1])), check_type="intraday_overlap_window_invariance", rtol=rtol, atol=atol)[0]
    if ok: state["intraday_streaming_verified"] = intraday_streaming.build_intraday_streaming_proof(factor, "overlap_window"); checks.append("intraday_overlap_window_invariance")
    else: checks.append("intraday_overlap_window_invariance_rejected")


def _concat_chunk_frames(parts: list[pd.DataFrame], last_attrs: Mapping[str, Any]) -> pd.DataFrame:
    out = parts[0].copy(deep=False) if len(parts) == 1 else pd.concat(parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    out.attrs = dict(last_attrs)
    return out


def _run_stage1_dynamic_pool_isolation_probe(
    factor: Any, c_in: pd.DataFrame, ref_red: pd.DataFrame, f_cols: list[str],
    c_sessions: list[str], c_pools: list[str], sess_avail: Mapping[str, Any], pit_factor_col: str,
    run_s1: Callable[..., pd.DataFrame], rec_s1: Callable[..., bool],
    state: dict[str, Any], checks: list[str], budget: dict[str, int],
    *, gate_ctx: BatchSharedCausalGateContext | None = None, chunk_bl_key: str | None = None,
) -> None:
    """Probe Stage-1 reduce_intraday_session against out-of-pool, ghost, and future-member contamination."""
    if not f_cols or state["reason"] is not None or c_in.empty:
        return
    dyn_mode = getattr(factor, "dynamic_pool_mode", "factor")
    prio_sessions = list(dict.fromkeys([*c_pools, *c_sessions]))
    in_sess, ref_sess = c_in["session_id"].astype(str), ref_red["session_id"].astype(str)

    def _cmp_subset(probe_in: pd.DataFrame, s_ref: pd.DataFrame, keep_ids: set[Any], s: str, ctype: str) -> None:
        if "dynamic_pool_out_of_pool_isolation" not in checks:
            checks.append("dynamic_pool_out_of_pool_isolation")
        got = run_s1(probe_in, True)
        rec_s1(
            got.loc[got["instrument_id"].isin(keep_ids)].reset_index(drop=True),
            s_ref.loc[s_ref["instrument_id"].isin(keep_ids)].reset_index(drop=True),
            f_cols, _format_ts(sess_avail[s]), ctype, "out_of_pool_section_contamination",
        )

    c_pool_set = set(c_pools)
    if dyn_mode != "factor":
        for s in prio_sessions:
            is_pb = s in c_pool_set
            key, cap = ("raw_pool", 2) if is_pb else ("raw", 1)
            if state["reason"] is not None or budget[key] >= cap or pd.isna(sess_avail.get(s)):
                continue
            s_ref = ref_red.loc[ref_sess.eq(s)].reset_index(drop=True)
            pm_ref = _gate_pool_mask(factor, s_ref) if not s_ref.empty else np.zeros(0, dtype=bool)
            if not pm_ref.any():
                continue
            s_in = c_in.loc[in_sess.eq(s)].copy()
            if not (s_in["observed"].astype(bool).to_numpy() & _gate_pool_mask(factor, s_in)).any():
                continue
            _cmp_subset(_append_ghost_out_of_pool_instrument(s_in), s_ref, set(s_ref.loc[pm_ref, "instrument_id"]), s, "stage1_dynamic_pool_out_of_pool_isolation")
            budget[key] += 1
            if not is_pb:
                break
        return

    for s in prio_sessions:
        is_pb = s in c_pool_set
        key, cap = ("future_pool", 2) if is_pb else ("future", 1)
        if state["reason"] is not None or budget[key] >= cap or pd.isna(sess_avail.get(s)):
            continue
        s_in = c_in.loc[in_sess.eq(s)]
        s_insts = set(s_in["instrument_id"].unique())
        with _scoped_dynamic_pool_prefix(factor, pd.Timestamp(s).normalize()) as allowed_prefix:
            if not allowed_prefix or not (s_insts - allowed_prefix):
                continue
            s_ref = ref_red.loc[ref_sess.eq(s)].reset_index(drop=True)
            if s_ref.empty or not _gate_pool_mask(factor, s_ref).any():
                continue
            s_prefix = s_in.loc[s_in["instrument_id"].isin(allowed_prefix)].copy()
            if not s_prefix["observed"].astype(bool).any():
                continue
            _cmp_subset(s_prefix, s_ref, allowed_prefix, s, "stage1_dynamic_pool_future_member_isolation")
        budget[key] += 1
        if not is_pb:
            break

    for s in prio_sessions:
        is_pb = s in c_pool_set
        if state["reason"] is not None or pd.isna(sess_avail.get(s)):
            continue
        s_in = c_in.loc[in_sess.eq(s)].copy()
        pm_s, obs_s = _gate_pool_mask(factor, s_in), s_in["observed"].astype(bool).to_numpy()
        if not (obs_s & pm_s).any():
            continue
        has_oop = bool((obs_s & ~pm_s).any())
        key, cap = (("oop_pool", 2) if is_pb else ("oop", 1)) if has_oop else ("ghost_only", 1)
        if budget[key] >= cap:
            continue
        s_ref = ref_red.loc[ref_sess.eq(s)].reset_index(drop=True)
        pm_ref = _gate_pool_mask(factor, s_ref)
        if not pm_ref.any():
            continue
        in_ids = set(s_ref.loc[pm_ref, "instrument_id"])
        s_mg = _append_ghost_out_of_pool_instrument(bar_bridge.mask_bar_grid_out_of_pool(s_in, pm_s) if has_oop else s_in)
        _cmp_subset(s_mg, s_ref, in_ids, s, "stage1_dynamic_pool_out_of_pool_isolation")
        if state["reason"] is None and has_oop:
            _cmp_subset(
                _gate_shock_bar_rows(gate_ctx, chunk_bl_key, "s1_dyn_pool_oop", s, s_in, pd.Series(~pm_s, index=s_in.index), pit_factor_col=pit_factor_col),
                s_ref, in_ids, s, "stage1_dynamic_pool_out_of_pool_isolation",
            )
        budget[key] += 1
        if not is_pb:
            break


def _verify_two_stage_intraday_bar_factor(factor: Any, *, state: dict[str, Any], n_truncations: int, n_pit_samples: int, rng: np.random.Generator, pit_enabled: bool, pit_factor_col: str, rtol: float, atol: float, bar_factor_frame: Any, price_adjusted_attr: str) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None]:
    gen = _verify_two_stage_intraday_bar_factor_gen(
        factor, state=state, n_truncations=n_truncations, n_pit_samples=n_pit_samples, rng=rng,
        pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, rtol=rtol, atol=atol,
        bar_factor_frame=bar_factor_frame, price_adjusted_attr=price_adjusted_attr, _chunk_barrier=False,
    )
    try:
        next(gen)
    except StopIteration as done:
        return done.value
    raise RuntimeError("two-stage causal gate generator yielded without _chunk_barrier")


def _verify_two_stage_intraday_bar_factor_gen(factor: Any, *, state: dict[str, Any], n_truncations: int, n_pit_samples: int, rng: np.random.Generator, pit_enabled: bool, pit_factor_col: str, rtol: float, atol: float, bar_factor_frame: Any, price_adjusted_attr: str, _chunk_barrier: bool = False):
    """Scope-Bound two-stage causal gate: hoisted single-day Stage-1 isolation/I7/parity + full-history Stage-2 matrix gate."""
    from dataclasses import replace
    from utils.slots import intraday_tensor_stage1 as tensor_stage1
    from utils.slots.frame_helpers import _clone_slot_attrs
    from utils.slots.intraday_clock import build_intraday_session_schedule

    if type(factor)._fetch_market_bars is not FactorBase._fetch_market_bars:
        return False, ["unverifiable_custom_fetch_market_bars"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", [], None
    chunk_sessions = intraday_streaming.resolve_intraday_chunk_sessions(factor)
    schedule = build_intraday_session_schedule(factor, bar_bridge._bucket_strategy)
    all_sessions = [s for s in schedule.sessions if pd.notna(schedule.session_min_available_at.get(s))]
    if len(all_sessions) < _MIN_OBSERVED_CUTOFFS: return _insufficient_observed_rejection()
    chunk_schedule = schedule if len(all_sessions) == len(schedule.sessions) else replace(schedule, sessions=tuple(all_sessions))
    dyn_active, daily_parts, chunk_daily_parts, split_sessions, pool_sessions = _is_dynamic_pool_active(factor), [], [], [], []
    pfn, declared_psi = (_gate_pool_mask if dyn_active else None), _declared_price_scale_invariant(factor)
    sess_avail = schedule.session_available_at
    checks = ["stage1_single_day_isolation", "random_time_truncation"]
    cur_tensor_scope: tuple[BatchSharedCausalGateContext, str, pd.DataFrame] | None = None

    def _run_s1(win_in: pd.DataFrame, per_session: bool = True, *, allow_tensor: bool = True) -> pd.DataFrame:
        supports_tensor = tensor_stage1.factor_supports_tensor_stage1(factor)
        if not allow_tensor and supports_tensor:
            return intraday_streaming.reduce_stage1_bar_grid(
                factor, win_in, pool_mask_fn=pfn, per_session=per_session, allow_tensor=False,
            )
        cached_base = None
        if (
            allow_tensor
            and not per_session
            and cur_tensor_scope is not None
            and win_in is cur_tensor_scope[2]
            and not win_in.empty
            and supports_tensor
        ):
            t_ctx, t_bl_key, _ = cur_tensor_scope
            t_fields = tensor_stage1.resolve_stage1_tensor_fields(factor)
            cached_base = t_ctx.get_or_build_tensor_base(
                t_bl_key,
                t_fields,
                lambda: tensor_stage1._build_tensor_base(win_in, pool_mask=None, fields=t_fields, attrs=None),
            )
        if cached_base is not None:
            return intraday_streaming.reduce_stage1_bar_grid(
                factor, win_in, pool_mask_fn=pfn, per_session=per_session, cached_tensor_base=cached_base,
            )
        return intraday_streaming.reduce_stage1_bar_grid(
            factor, win_in, pool_mask_fn=pfn, per_session=per_session,
        )

    def _rec_s1(act: pd.DataFrame, exp: pd.DataFrame, f_cols: list[str], label: str, ctype: str, reason: str) -> bool:
        ok_v, diff_v, nan_v, smps, _ = _compare_stage1_frames(act, exp, feature_cols=f_cols, cutoff_label=label, check_type=ctype, rtol=rtol, atol=atol)
        state["diff"], state["nan"] = _merge_max_diff(state["diff"], diff_v), state["nan"] + nan_v
        if not ok_v: state["reason"] = state["reason"] or reason; state["samples"].extend(smps[: max(0, 5 - len(state["samples"]))])
        return bool(ok_v and nan_v == 0 and (diff_v is None or diff_v == 0.0))

    def _cmp_keys(keys_df: pd.DataFrame, lhs: pd.DataFrame, rhs: pd.DataFrame, cutoff: pd.Timestamp, ctype: str, reason: str) -> None:
        k = keys_df[_BAR_KEYS].reset_index(drop=True); k.attrs = {}
        _record_compare(state, k.merge(lhs, on=_BAR_KEYS, how="left", validate="one_to_one"), k.merge(rhs, on=_BAR_KEYS, how="left", validate="one_to_one"), keys=_BAR_KEYS, cutoff=cutoff, check_type=ctype, reason=reason, rtol=rtol, atol=atol)

    n_chunks, iso_cap = (len(all_sessions) + chunk_sessions - 1) // chunk_sessions, max(12, n_truncations + 2)
    if n_chunks <= iso_cap:
        iso_chunks = set(range(n_chunks))
    else:
        iso_chunks = {0, n_chunks // 2, n_chunks - 1}
        rem = [i for i in range(n_chunks) if i not in iso_chunks]
        if (need := iso_cap - len(iso_chunks)) > 0 and rem:
            iso_chunks.update(int(i) for i in rng.choice(rem, size=min(need, len(rem)), replace=False))
    checked_split_iso, checked_pool_iso, checked_rev, stage1_exact_parity = False, False, False, True

    # CB-5: PIT / I7 sampling budget strictly driven by n_pit_samples across all available sessions.
    pit_budget = max(0, int(n_pit_samples))
    target = state["window"].target
    avail_pit_sessions = [s for s in all_sessions if (not target or s >= target) and pd.notna(sess_avail.get(s))]
    avail_pit_set = set(avail_pit_sessions)
    pit_target = min(len(avail_pit_sessions), pit_budget) if pit_enabled else 0
    daily_prices: list[pd.DataFrame] = []
    pool_change_sessions: list[str] = []
    if dyn_active:
        gate_ctx_5m = get_active_batch_causal_gate_context()
        cached_5m_members = gate_ctx_5m.get_pool_members_for_sessions(factor, all_sessions) if gate_ctx_5m is not None else None
        _pp_pre: set[str] | frozenset[str] | None = None
        for _sid in all_sessions:
            _cp_pre = cached_5m_members[_sid] if cached_5m_members is not None else set(factor.get_stock_pool_for_date(_sid))
            if _pp_pre is not None and _cp_pre != _pp_pre:
                pool_change_sessions.append(_sid)
            _pp_pre = _cp_pre
    pool_change_set = set(pool_change_sessions)
    planned_pit_prio = [s for s in pool_change_sessions if s in avail_pit_set][:pit_target] if pit_target > 0 else []
    rem_pit = [s for s in avail_pit_sessions if s not in set(planned_pit_prio)]
    planned_pit_extra = ([rem_pit[i] for i in sorted(int(j) for j in rng.choice(len(rem_pit), size=min(pit_target - len(planned_pit_prio), len(rem_pit)), replace=False))]
                         if pit_target > len(planned_pit_prio) and rem_pit else [])
    planned_pit_set, seen_sessions, probed_s, pit_skip_reasons, pit_shortfall = (set(planned_pit_prio) | set(planned_pit_extra)), set(), set(), set(), 0

    # CB-2: bounded cross-chunk warmup window for calculate_factor parity & future-bar probe.
    has_calc = type(factor).calculate_factor is not FactorBase.calculate_factor
    par_done = par_verified_finite = par_future_bar_done = par_future_bar_verified_finite = not has_calc
    par_min_chunks = 2 if n_chunks >= 2 else 1
    declared_wb = state["window"].warmup
    par_max_sessions = min(len(all_sessions), min(260, max(85, 2 * chunk_sessions, declared_wb + chunk_sessions + 2)))
    par_raw_parts, par_bars_parts, par_red_parts, par_cals, par_bar_keys = [], [], [], {}, []
    par_last_raw_attrs, par_last_bars_attrs, par_sessions_count, par_has_split = {}, {}, 0, False

    s1_dyn_budget = {"raw": 0, "raw_pool": 0, "future": 0, "future_pool": 0, "oop": 0, "oop_pool": 0, "ghost_only": 0}
    checked_unobs, checked_shock = False, False
    stage1_psi, stage1_scale_obs, stage1_pit_cutoffs, stage1_pit_prios, prev_fac, prev_c_in, prev_bl_key = None, False, [], [], {}, None, None

    def _probe_one_pit_session(
        s: str, src_bars: pd.DataFrame, src_raw: pd.DataFrame, src_in: pd.DataFrame, src_cals: Any, src_red: pd.DataFrame, f_cols_s: list[str],
        *, prio: int = 0, p_gate_ctx: BatchSharedCausalGateContext | None = None, chunk_bar_key: str | None = None, chunk_bl_key: str | None = None, chunk_cc: Any = None,
    ) -> None:
        nonlocal stage1_psi, stage1_scale_obs, pit_shortfall
        probed_s.add(s)
        single_in = src_in.loc[src_in["session_id"].astype(str).eq(s)].copy()
        if not single_in["observed"].any():
            pit_skip_reasons.add("no_observed_rows")
            if s in planned_pit_set: pit_shortfall += 1
            return
        s_label = _format_ts(sess_avail[s])
        s_as_of_key = _ts_key(sess_avail[s])
        single_red = src_red.loc[src_red["session_id"].astype(str).eq(s)].reset_index(drop=True)
        s_cache: list[tuple[pd.DataFrame, pd.DataFrame] | None] = [None]

        def _get_s_raw_bars() -> tuple[pd.DataFrame, pd.DataFrame]:
            if s_cache[0] is None:
                sr = src_raw.loc[src_raw["session_id"].astype(str).eq(s)].copy()
                if "session_id" in src_bars.columns:
                    saved_a = src_bars.attrs; src_bars.attrs = {}
                    try: sb = src_bars.loc[src_bars["session_id"].astype(str).eq(s)].copy(deep=False)
                    finally: src_bars.attrs = saved_a
                    if saved_a: sb.attrs = _clone_slot_attrs(saved_a)
                else: sb = src_bars
                s_cache[0] = (sr, sb)
            return s_cache[0]

        use_p = p_gate_ctx is not None and chunk_bar_key is not None
        scale_spec, sym_col, f_ok = _draw_global_factor_scale_spec(
            lambda: _get_s_raw_bars()[0], pit_factor_col, rng,
            gate_ctx=(p_gate_ctx if use_p else None), meta_key=(("gfs_valid_syms_5m_v1", chunk_bar_key, s, pit_factor_col) if use_p else None),
        )
        def _prep_s_pair(mut: bool) -> tuple[pd.DataFrame | None, pd.DataFrame]:
            sr, sb = _get_s_raw_bars()
            raw_use = _apply_global_factor_scale_spec(sr, pit_factor_col, sym_col, scale_spec) if mut else sr  # type: ignore[arg-type]
            return _prepare_bar_window_pair(factor, sb, raw_use, src_cals, pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=sess_avail[s])
        own_pair = p_gate_ctx.get_or_build_probe_pair((chunk_bar_key, "5m_pit_sess", s, "raw", pit_factor_col, s_as_of_key), lambda: _prep_s_pair(False)) if use_p else _prep_s_pair(False)  # type: ignore[union-attr]
        assert own_pair is not None
        _bind_bar_context(factor, own_pair[0], own_pair[1], src_cals)
        s_own_red = _run_s1(own_pair[1], True)
        if f_ok and scale_spec is not None:
            mut_pair = p_gate_ctx.get_or_build_probe_pair((chunk_bar_key, "5m_pit_sess", s, _scale_map_digest(scale_spec), pit_factor_col, s_as_of_key), lambda: _prep_s_pair(True)) if use_p else _prep_s_pair(True)  # type: ignore[union-attr]
            assert mut_pair is not None
            _bind_bar_context(factor, mut_pair[0], mut_pair[1], src_cals)
            _rec_s1(_run_s1(mut_pair[1], True), s_own_red, f_cols_s, s_label, "global_factor_scale_probe", "lookahead_global_factor_scale_mismatch")
        if state["reason"] is None and stage1_psi is not False:
            cc_key = _ts_key(chunk_cc)
            scale_rounds, covered = _gate_i7_scale_rounds(p_gate_ctx, (("i7_rounds_v1", chunk_bar_key, ("5m_i7", s), pit_factor_col, cc_key) if use_p else None), single_in)
            if covered and scale_rounds:
                fin_s = 0
                for r_idx, s_map in enumerate(scale_rounds):
                    def _mk_i7(sm: Mapping[Any, float] = s_map) -> pd.DataFrame | None:
                        base_i7 = (iso[1].loc[iso[1]["session_id"].astype(str).eq(s)] if (use_p and chunk_bl_key is not None and (iso := p_gate_ctx.checkout_baseline(chunk_bl_key)) is not None) else single_in)  # type: ignore[union-attr]
                        res = _apply_i7_price_volume_scale(base_i7, sm)
                        return res[0] if res[1] else None
                    sc_in = p_gate_ctx.get_or_build_probe_frame((chunk_bar_key, ("5m_i7", s), r_idx, _scale_map_digest(s_map), pit_factor_col, cc_key), _mk_i7) if use_p else _mk_i7()  # type: ignore[union-attr]
                    if sc_in is None: continue
                    ok_i7, d_i7, n_i7, smp_i7, f_cnt = _compare_stage1_frames(_run_s1(sc_in, True), single_red, feature_cols=f_cols_s, cutoff_label=s_label, check_type="price_scale_invariant_probe", rtol=rtol, atol=atol)
                    fin_s = max(fin_s, f_cnt)
                    if not ok_i7:
                        stage1_psi = False
                        if declared_psi is True:
                            state["diff"], state["nan"], state["reason"] = _merge_max_diff(state["diff"], d_i7), state["nan"] + n_i7, "lookahead_price_scale_invariant_contract_mismatch"
                            state["samples"].extend(smp_i7[: max(0, 5 - len(state["samples"]))])
                        break
                if stage1_psi is not False and fin_s > 0:
                    stage1_scale_obs = True
                    if len(stage1_pit_cutoffs) < pit_budget:
                        stage1_pit_cutoffs.append(sess_avail[s]); stage1_pit_prios.append(prio); state["pit"][s_label] = fin_s
                        if s not in planned_pit_set and pit_shortfall > 0: pit_shortfall -= 1
                    elif stage1_pit_prios and (min_p := min(stage1_pit_prios)) < prio:
                        evict_i = max(i for i, p in enumerate(stage1_pit_prios) if p == min_p)
                        evict_ts = stage1_pit_cutoffs.pop(evict_i); stage1_pit_prios.pop(evict_i)
                        state["pit"].pop(_format_ts(evict_ts), None)
                        stage1_pit_cutoffs.append(sess_avail[s]); stage1_pit_prios.append(prio); state["pit"][s_label] = fin_s
                    _rec_s1(single_red, s_own_red, f_cols_s, s_label, "stage1_chunk_anchor_parity", "lookahead_stage1_cross_day_leak")
                elif stage1_psi is not False:
                    pit_skip_reasons.add("no_finite_values")
                    if s in planned_pit_set: pit_shortfall += 1
            else:
                pit_skip_reasons.add("no_price_or_volume_columns")
                if s in planned_pit_set: pit_shortfall += 1

    def _iter_gate_chunks():
        if not _chunk_barrier:
            for c_idx_s, (c_sess_s, c_clk_s) in enumerate(intraday_streaming.iter_session_chunks(chunk_schedule, chunk_sessions)):
                if schedule.has_nat_available_at:
                    c_clk_s = c_clk_s.loc[c_clk_s[_AVAILABLE].notna()]
                yield c_idx_s, c_sess_s, c_clk_s
            return
        for c_idx_b, start in enumerate(range(0, len(chunk_schedule.sessions), chunk_sessions)):
            yield c_idx_b, list(chunk_schedule.sessions[start : start + chunk_sessions]), None

    for c_idx, c_sessions, chunk_clock in _iter_gate_chunks():
        if _chunk_barrier:
            yield ("chunk", c_idx)
            gate_ctx = get_active_batch_causal_gate_context()
            def _build_chunk_clock() -> pd.DataFrame:
                part = next(intraday_streaming.iter_session_chunks(replace(chunk_schedule, sessions=tuple(c_sessions)), len(c_sessions)), None)
                clk = part[1] if part is not None else pd.DataFrame()
                return clk.loc[clk[_AVAILABLE].notna()] if (schedule.has_nat_available_at and not clk.empty) else clk
            chunk_clock = (
                gate_ctx.get_or_build_chunk_clock((chunk_schedule.signature, c_idx, tuple(c_sessions)), _build_chunk_clock)
                if gate_ctx is not None
                else _build_chunk_clock()
            )
        else:
            gate_ctx = get_active_batch_causal_gate_context()
        if chunk_clock.empty:
            seen_sessions.update(c_sessions)
            continue
        cc = chunk_clock[_AVAILABLE].max()
        c_bars, c_raw, c_cals = _read_gate_slot_bars(factor, execution=False, expected=chunk_clock, as_of=cc, adjust_signal=False)
        if getattr(c_bars, "attrs", {}).get(price_adjusted_attr) or getattr(c_raw, "attrs", {}).get(price_adjusted_attr):
            return False, ["unverifiable_adjusted_raw"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", [], None
        bar_key = gate_ctx.last_bar_cache_key if gate_ctx is not None else None
        bl_key: str | None = None
        if gate_ctx is not None and bar_key is not None:
            bl_key = f"{bar_key}|s1_chunk_v1|{pit_enabled}|{pit_factor_col}|{_normalize_as_of_key(cc)}"
            def _build_chunk_in() -> tuple[pd.DataFrame | None, pd.DataFrame]:
                ci = _prepare_bar_window_input(factor, c_bars, c_raw, c_cals, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, pit_as_of=cc, readonly_output=True)
                return getattr(factor, "market_bars", None), ci
            c_adj_bars, c_in = gate_ctx.get_or_build_baseline(bl_key, _build_chunk_in)
            _bind_bar_context(factor, c_adj_bars, c_in, c_cals)
            cur_tensor_scope = (gate_ctx, bl_key, c_in)
        else:
            c_in = _prepare_bar_window_input(factor, c_bars, c_raw, c_cals, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, pit_as_of=cc)
            cur_tensor_scope = None
        # Stage 1 may discard prices. Retain only observed daily closes across chunks.
        if "close" in c_raw:
            prices = c_raw.loc[c_raw["observed"], ["session_id", "instrument_id", "close"]]
            prices = prices.drop_duplicates(["session_id", "instrument_id"], keep="last")
            prices.attrs = {}
            daily_prices.append(prices)
        c_splits = []
        if pit_factor_col in c_raw.columns and not c_raw.empty:
            obs_f = c_raw.loc[c_raw["observed"], ["session_id", "instrument_id", pit_factor_col]].drop_duplicates(subset=["session_id", "instrument_id"], keep="last").sort_values(["session_id", "instrument_id"])
            for sid, inst, fval in obs_f.itertuples(index=False, name=None):
                if inst in prev_fac and pd.notna(fval) and fval != prev_fac[inst]: c_splits.append(str(sid))
                if pd.notna(fval): prev_fac[inst] = fval
            c_splits = list(dict.fromkeys(c_splits)); split_sessions.extend(c_splits)
        c_pools = [s for s in c_sessions if s in pool_change_set] if dyn_active else []
        pool_sessions.extend(c_pools)

        need_split_iso, need_pool_iso = (bool(c_splits) and not checked_split_iso), (bool(c_pools) and not checked_pool_iso)
        run_iso = (c_idx in iso_chunks) or need_split_iso or need_pool_iso
        if need_split_iso: checked_split_iso = True
        if need_pool_iso: checked_pool_iso = True

        # CB-4 / CB-1: always build reference daily_parts via Pandas per_session=True (allow_tensor=False)
        # so single-session chunks and tail chunks strictly cross-check reduce_intraday_tensor vs reduce_intraday_session.
        ref_red = _run_s1(c_in, True, allow_tensor=False)
        f_cols = [c for c in ref_red.columns if c not in ("timestamp_utc", "instrument_id", "session_id", "observed")]
        c_red: pd.DataFrame | None = None
        if run_iso:
            c_red = _run_s1(c_in, False, allow_tensor=True)
            c_f_cols = [c for c in c_red.columns if c not in ("timestamp_utc", "instrument_id", "session_id", "observed")]
            if f_cols or c_f_cols:
                if set(f_cols) != set(c_f_cols):
                    state["reason"] = "lookahead_stage1_cross_day_leak"
                elif not _rec_s1(c_red, ref_red, f_cols, _format_ts(cc), "stage1_single_day_isolation", "lookahead_stage1_cross_day_leak"):
                    stage1_exact_parity = False
            if state["reason"] is None and not checked_rev and len(c_sessions) >= 2 and f_cols:
                saved_rev = c_in.attrs; c_in.attrs = {}
                try: c_in_rev = pd.concat([c_in.loc[c_in["session_id"].astype(str).eq(s)] for s in reversed(c_sessions)], ignore_index=True)
                finally: c_in.attrs = saved_rev
                if saved_rev: c_in_rev.attrs = _clone_slot_attrs(saved_rev)
                _rec_s1(_run_s1(c_in_rev, True), ref_red, f_cols, _format_ts(cc), "stage1_reverse_session_isolation", "lookahead_stage1_cross_day_leak")
                del c_in_rev; checked_rev = True
        daily_parts.append(ref_red)
        chunk_daily_parts.append(c_red if c_red is not None else ref_red)
        if state["reason"] is not None:
            return False, checks, [], [], state["diff"], state["nan"], state["reason"], state["samples"], None
        if gate_ctx is not None and bl_key is not None:
            if (iso_c := gate_ctx.checkout_baseline(bl_key)) is not None: c_in = iso_c[1]
            iso_c = None

        if dyn_active and f_cols and state["reason"] is None:
            _run_stage1_dynamic_pool_isolation_probe(
                factor, c_in, ref_red, f_cols, c_sessions, c_pools, sess_avail, pit_factor_col,
                _run_s1, _rec_s1, state, checks, s1_dyn_budget, gate_ctx=gate_ctx, chunk_bl_key=bl_key,
            )

        if f_cols and state["reason"] is None and not checked_unobs and (~c_in["observed"]).any():
            u_s = str(c_in.loc[~c_in["observed"], "session_id"].iloc[0])
            u_in = c_in.loc[c_in["session_id"].astype(str).eq(u_s)].copy()
            u_shock = _gate_shock_bar_rows(gate_ctx, bl_key, "s1_unobs", u_s, u_in, ~u_in["observed"].astype(bool))
            _rec_s1(_run_s1(u_shock, True), ref_red.loc[ref_red["session_id"].astype(str).eq(u_s)].reset_index(drop=True), f_cols, _format_ts(sess_avail[u_s]), "stage1_unobserved_isolation", "lookahead_stage1_unobserved_leak")
            del u_in, u_shock; checked_unobs = True
        if f_cols and state["reason"] is None and not checked_shock:
            w_pair = c_in if len(c_sessions) >= 2 else (pd.concat([prev_c_in, c_in], ignore_index=True) if prev_c_in is not None else None)
            if w_pair is not None:
                t_s = c_sessions[0]; t_mask = w_pair["session_id"].astype(str).eq(t_s)
                if (~t_mask).any():
                    shock_src_key = bl_key if len(c_sessions) >= 2 else ((prev_bl_key, bl_key) if (prev_bl_key is not None and bl_key is not None) else None)
                    w_shock = _gate_shock_bar_rows(gate_ctx, shock_src_key, "s1_cross_day", t_s, w_pair, ~t_mask, pit_factor_col=pit_factor_col)
                    cand_s = _run_s1(w_shock, False)
                    _rec_s1(cand_s.loc[cand_s["session_id"].astype(str).eq(t_s)].reset_index(drop=True), ref_red.loc[ref_red["session_id"].astype(str).eq(t_s)].reset_index(drop=True), f_cols, _format_ts(sess_avail[t_s]), "stage1_single_day_isolation", "lookahead_stage1_cross_day_leak")
                    del w_shock, cand_s; checked_shock = True
            w_pair = None

        if f_cols and state["reason"] is None and pit_enabled and pit_budget > 0:
            c_splits_set = set(c_splits)
            if len(stage1_pit_cutoffs) < pit_budget:
                for sp in c_splits:
                    if sp not in planned_pit_set and sp not in probed_s and sp in avail_pit_set:
                        if (drop_s := next((x for x in reversed(planned_pit_extra) if x not in probed_s and x not in seen_sessions and x not in c_splits_set), None)) is not None:
                            planned_pit_extra.remove(drop_s); planned_pit_set.discard(drop_s); planned_pit_set.add(sp)
                chunk_planned = list(dict.fromkeys([
                    *[s for s in c_splits if s in planned_pit_set and s not in probed_s],
                    *[s for s in c_sessions if s in planned_pit_set and s not in probed_s],
                ]))
                chunk_planned_set = set(chunk_planned)
                chunk_backfill = list(dict.fromkeys([
                    *[s for s in c_splits if s not in probed_s and s in avail_pit_set and s not in chunk_planned_set],
                    *[s for s in c_pools if s not in probed_s and s in avail_pit_set and s not in chunk_planned_set],
                    *[s for s in c_sessions if s not in probed_s and s in avail_pit_set and s not in chunk_planned_set],
                ]))
                cands = [*chunk_planned, *chunk_backfill]
                planned_rem = len(chunk_planned)
                for s in cands:
                    if state["reason"] is not None or len(stage1_pit_cutoffs) >= pit_budget: break
                    in_plan = s in planned_pit_set
                    if not in_plan and pit_shortfall <= 0:
                        if planned_rem <= 0: break
                        continue
                    if s in probed_s or pd.isna(sess_avail.get(s)): continue
                    if in_plan: planned_rem -= 1
                    s_prio = 2 if s in c_splits_set else (1 if s in pool_change_set else 0)
                    _probe_one_pit_session(s, c_bars, c_raw, c_in, c_cals, ref_red, f_cols, prio=s_prio, p_gate_ctx=gate_ctx, chunk_bar_key=bar_key, chunk_bl_key=bl_key, chunk_cc=cc)
            if state["reason"] is None and stage1_psi is not False:
                for s_cand, p_cand in [*((sp, 2) for sp in c_splits), *((pp, 1) for pp in c_pools)]:
                    if state["reason"] is not None or stage1_psi is False: break
                    if s_cand in probed_s or s_cand not in avail_pit_set: continue
                    if len(stage1_pit_cutoffs) < pit_budget:
                        if p_cand < 2: continue
                    elif not stage1_pit_prios or min(stage1_pit_prios) >= p_cand:
                        break
                    _probe_one_pit_session(s_cand, c_bars, c_raw, c_in, c_cals, ref_red, f_cols, prio=p_cand, p_gate_ctx=gate_ctx, chunk_bar_key=bar_key, chunk_bl_key=bl_key, chunk_cc=cc)
        seen_sessions.update(c_sessions)

        if state["reason"] is None and not par_done:
            raw_na, bars_na = c_raw.copy(deep=False), c_bars.copy(deep=False)
            raw_na.attrs = {}; bars_na.attrs = {}
            par_raw_parts.append(raw_na); par_bars_parts.append(bars_na); par_red_parts.append(ref_red); par_bar_keys.append(bar_key)
            par_cals.update(c_cals); par_last_raw_attrs = dict(c_raw.attrs); par_last_bars_attrs = dict(c_bars.attrs)
            par_sessions_count += len(c_sessions); par_has_split = par_has_split or bool(c_splits)
            is_last_par = (c_idx == n_chunks - 1) or (par_sessions_count >= par_max_sessions)
            if len(par_red_parts) >= par_min_chunks or is_last_par:
                par_red = _concat_chunk_frames(par_red_parts, {})
                s2_probe = _eval_stage2_frame(factor, par_red)
                if _has_finite_obs(s2_probe, wide=False) or is_last_par:
                    par_key = (tuple(par_bar_keys), "5m_par_in", bool(pit_enabled), pit_factor_col, _ts_key(cc)) if (gate_ctx is not None and all(k is not None for k in par_bar_keys)) else None
                    def _build_par_in() -> tuple[pd.DataFrame | None, pd.DataFrame]:
                        return _prepare_bar_window_pair(factor, _concat_chunk_frames(par_bars_parts, par_last_bars_attrs), _concat_chunk_frames(par_raw_parts, par_last_raw_attrs), par_cals, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, pit_as_of=cc)
                    par_pair = gate_ctx.get_or_build_probe_pair(par_key, _build_par_in) if (gate_ctx is not None and par_key is not None) else _build_par_in()
                    assert par_pair is not None
                    par_bars, par_in = par_pair
                    del par_pair
                    par_eval_pair = gate_ctx.checkout_probe_pair(par_key) if (gate_ctx is not None and par_key is not None) else None
                    if par_eval_pair is None:
                        par_eval_pair = ((par_bars.copy() if par_bars is not None else None), par_in.copy())
                    _bind_bar_context(factor, par_eval_pair[0], par_eval_pair[1], par_cals)
                    par_eval_in = par_eval_pair[1]
                    if pit_enabled and par_has_split and len(par_red_parts) >= 2:
                        par_red_eval = _run_s1(par_in, True); s2_probe = _eval_stage2_frame(factor, par_red_eval)
                    else:
                        par_red_eval = par_red
                    if "stage1_calculate_factor_parity" not in checks: checks.append("stage1_calculate_factor_parity")
                    ref_out = _eval_bar_grid_factor_frame(factor, par_eval_in, bar_factor_frame=bar_factor_frame)
                    obs_red = par_red_eval.loc[par_red_eval["observed"].astype(bool)]
                    k_obs = obs_red[_BAR_KEYS].reset_index(drop=True); k_obs.attrs = {}
                    lhs_p, rhs_p = k_obs.merge(ref_out, on=_BAR_KEYS, how="left", validate="one_to_one"), k_obs.merge(s2_probe, on=_BAR_KEYS, how="left", validate="one_to_one")
                    par_counts: dict[str, int] = {}
                    ok_p, diff_p, nan_p, smp_p = _compare_long_values(lhs_p, rhs_p, keys=_BAR_KEYS, cutoff_label=_format_ts(cc), check_type="stage1_calculate_factor_parity", rtol=rtol, atol=atol, counts=par_counts)
                    state["diff"], state["nan"] = _merge_max_diff(state["diff"], diff_p), state["nan"] + nan_p
                    if not ok_p:
                        state["reason"] = state["reason"] or "lookahead_two_stage_calculate_factor_parity_mismatch"
                        state["samples"].extend(smp_p[: max(0, 5 - len(state["samples"]))])
                    if state["reason"] is None and int(par_counts.get(_format_ts(cc), 0)) > 0:
                        par_verified_finite = True
                    if state["reason"] is None and not par_future_bar_done:
                        fin_ts = sorted(lhs_p.loc[np.isfinite(_series_to_float_array(lhs_p["factor_value"])), "timestamp_utc"].dropna().unique())
                        earlier_fin = [t for t in fin_ts if par_in["timestamp_utc"].gt(t).any()]
                        probe_tau_fb, probe_keys_fb = None, None
                        if earlier_fin:
                            probe_tau_fb = pd.Timestamp(earlier_fin[len(earlier_fin) // 2])
                            probe_keys_fb = obs_red.loc[obs_red["timestamp_utc"].le(probe_tau_fb)]
                        elif is_last_par:
                            obs_ts = sorted(par_in.loc[par_in["observed"], "timestamp_utc"].dropna().unique())
                            if len(obs_ts) >= 2 and par_in["timestamp_utc"].gt(cand_tau := pd.Timestamp(obs_ts[len(obs_ts) // 2])).any():
                                probe_tau_fb = cand_tau
                                probe_keys_fb = par_in.loc[par_in["timestamp_utc"].le(probe_tau_fb) & par_in["observed"].astype(bool)]
                            else:
                                par_future_bar_done = True
                        if probe_tau_fb is not None and probe_keys_fb is not None:
                            checks.append("stage1_intraday_future_bar_probe")
                            fb_k = probe_keys_fb[_BAR_KEYS].reset_index(drop=True); fb_k.attrs = {}
                            fb_shock_in = _gate_shock_bar_rows(gate_ctx, par_key, "s1_par_future_bar", _ts_key(probe_tau_fb), par_in, par_in["timestamp_utc"].gt(probe_tau_fb))
                            _bind_bar_context(factor, par_bars, fb_shock_in, par_cals)
                            fb_shock = _eval_bar_grid_factor_frame(factor, fb_shock_in, bar_factor_frame=bar_factor_frame)
                            fb_counts: dict[str, int] = {}
                            fb_lbl = _format_ts(probe_tau_fb)
                            ok_fb, diff_fb, nan_fb, smp_fb = _compare_long_values(fb_k.merge(ref_out, on=_BAR_KEYS, how="left", validate="one_to_one"), fb_k.merge(fb_shock, on=_BAR_KEYS, how="left", validate="one_to_one"), keys=_BAR_KEYS, cutoff_label=fb_lbl, check_type="stage1_intraday_future_bar_probe", rtol=rtol, atol=atol, counts=fb_counts)
                            del fb_shock_in, fb_shock
                            state["diff"], state["nan"] = _merge_max_diff(state["diff"], diff_fb), state["nan"] + nan_fb
                            if not ok_fb:
                                state["reason"] = state["reason"] or "lookahead_intraday_future_bar_leak"
                                state["samples"].extend(smp_fb[: max(0, 5 - len(state["samples"]))])
                            elif int(fb_counts.get(fb_lbl, 0)) > 0:
                                par_future_bar_verified_finite = True
                            par_future_bar_done = True
                    del par_bars, par_in, par_eval_pair, par_eval_in, ref_out, lhs_p, rhs_p
                    factor.market_bars = factor.market_bar_grid = factor.last_raw_data = None
                    if (par_verified_finite and par_future_bar_verified_finite) or is_last_par:
                        par_done = True
                        par_raw_parts.clear(); par_bars_parts.clear(); par_red_parts.clear(); par_cals.clear(); par_bar_keys.clear()
                del par_red, s2_probe
        cur_tensor_scope = None
        prev_c_in = c_in if len(c_sessions) == 1 else None
        prev_bl_key = bl_key if len(c_sessions) == 1 else None
        factor.market_bars = factor.market_bar_grid = factor.last_raw_data = None
        del c_bars, c_raw, c_in, c_red, ref_red, chunk_clock
        if state["reason"] is not None:
            par_raw_parts.clear(); par_bars_parts.clear(); par_red_parts.clear(); par_cals.clear(); par_bar_keys.clear()
            return False, checks, [], [], state["diff"], state["nan"], state["reason"], state["samples"], None

    if pit_enabled and pit_budget > 0 and state["reason"] is None and stage1_psi is not False and len(stage1_pit_cutoffs) < pit_target:
        rem_unprobed = [s for s in avail_pit_sessions if s not in probed_s]
        rem_set = set(rem_unprobed)
        rem_prio = list(dict.fromkeys([*[s for s in split_sessions if s in rem_set], *[s for s in pool_change_sessions if s in rem_set]]))
        rem_rest = [s for s in rem_unprobed if s not in set(rem_prio)]
        if rem_rest:
            rem_rest = [rem_rest[int(i)] for i in rng.permutation(len(rem_rest))]
        split_set = set(split_sessions)
        for s in [*rem_prio, *rem_rest]:
            if state["reason"] is not None or stage1_psi is False or len(stage1_pit_cutoffs) >= pit_target:
                break
            for _, s_clk in intraday_streaming.iter_session_chunks(replace(chunk_schedule, sessions=(s,)), 1):
                if schedule.has_nat_available_at:
                    s_clk = s_clk.loc[s_clk[_AVAILABLE].notna()]
                if s_clk.empty:
                    probed_s.add(s); pit_skip_reasons.add("no_observed_rows"); continue
                if _chunk_barrier:
                    yield ("pit", s)
                s_cc = s_clk[_AVAILABLE].max()
                gate_ctx = get_active_batch_causal_gate_context()
                sb, sr, sc = _read_gate_slot_bars(factor, execution=False, expected=s_clk, as_of=s_cc, adjust_signal=False)
                bar_key = gate_ctx.last_bar_cache_key if gate_ctx is not None else None
                if gate_ctx is not None and bar_key is not None:
                    bl_key = f"{bar_key}|s1_chunk_v1|True|{pit_factor_col}|{_normalize_as_of_key(s_cc)}"
                    def _build_bf_in() -> tuple[pd.DataFrame | None, pd.DataFrame]:
                        ci = _prepare_bar_window_input(factor, sb, sr, sc, pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=s_cc, readonly_output=True)
                        return getattr(factor, "market_bars", None), ci
                    s_adj_bars, si = gate_ctx.get_or_build_baseline(bl_key, _build_bf_in)
                    _bind_bar_context(factor, s_adj_bars, si, sc)
                else:
                    si = _prepare_bar_window_input(factor, sb, sr, sc, pit_enabled=True, pit_factor_col=pit_factor_col, pit_as_of=s_cc)
                s_red_bf = _run_s1(si, True, allow_tensor=False)
                bf_cols = [c for c in s_red_bf.columns if c not in ("timestamp_utc", "instrument_id", "session_id", "observed")]
                if bf_cols:
                    bf_prio = 2 if s in split_set else (1 if s in pool_change_set else 0)
                    _probe_one_pit_session(s, sb, sr, si, sc, s_red_bf, bf_cols, prio=bf_prio, p_gate_ctx=gate_ctx, chunk_bar_key=bar_key, chunk_cc=s_cc)
                del sb, sr, si, s_red_bf, s_clk
        if state["reason"] is not None:
            return False, checks, [], [], state["diff"], state["nan"], state["reason"], state["samples"], None
    if _chunk_barrier:
        yield ("stage2", 0)
    stage1_pit_cutoffs.sort()

    if pit_enabled:
        if stage1_psi is None and stage1_scale_obs: stage1_psi = True
        checks.extend(["global_factor_scale_probe", "price_scale_invariant_probe"])
        if pit_budget == 0: checks.append("stage1_pit_probe_skipped:zero_budget")
        elif not stage1_pit_cutoffs and pit_skip_reasons: checks.append(f"stage1_pit_probe_skipped:{','.join(sorted(pit_skip_reasons))}")
        elif len(stage1_pit_cutoffs) < pit_target and pit_skip_reasons: checks.append(f"stage1_pit_probe_partial:{','.join(sorted(pit_skip_reasons))}")

    full_daily = pd.concat(daily_parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True); full_daily.attrs = {}
    feature_cols = [c for c in full_daily.columns if c not in ("timestamp_utc", "instrument_id", "session_id", "observed")]
    obs_mask = full_daily["observed"].astype(bool) & (pd.Series(_gate_pool_mask(factor, full_daily), index=full_daily.index) if dyn_active else True)
    if target:
        obs_mask &= full_daily["session_id"].astype(str).ge(target)
    obs_sessions = sorted(full_daily.loc[obs_mask, "session_id"].astype(str).unique())
    if not feature_cols or len(obs_sessions) < _MIN_OBSERVED_CUTOFFS: return _insufficient_observed_rejection()

    _set_target_times(state, full_daily)
    daily_times = full_daily["session_id"].astype(str).map(sess_avail)
    obs_cutoffs = sorted(pd.DatetimeIndex(daily_times.loc[obs_mask].dropna().drop_duplicates()))
    interior, trunc_cutoffs, price_scale_invariant = obs_cutoffs[:-1], [], (False if stage1_psi is False else None)
    if state["reason"] is None:
        interior_set = set(interior)
        split_cutoffs = [ts for s in split_sessions if pd.notna(ts := sess_avail.get(s)) and ts in interior_set]
        pool_cutoffs = [ts for s in pool_sessions if pd.notna(ts := sess_avail.get(s)) and ts in interior_set]
        period_cutoffs = _bar_period_cutoffs(full_daily, daily_times, obs_cutoffs)
        trunc_cutoffs = _initial_truncations(
            interior,
            n_truncations,
            rng,
            priority=_build_truncation_priority(
                interior, primary=pool_cutoffs, secondary=split_cutoffs[:2], period=period_cutoffs,
            ),
        )
        full_out, full_union_out = (_eval_stage2_frame(factor, full_daily, return_unfiltered=True) if (dyn_active and getattr(factor, "dynamic_pool_mode", "factor") == "factor") else (_eval_stage2_frame(factor, full_daily), None))
        state["finite"] = _has_finite_obs(full_out, wide=False)
        if state["reason"] is None and not stage1_exact_parity:
            full_daily_chunk = pd.concat(chunk_daily_parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
            full_daily_chunk.attrs = {}
            if full_union_out is not None:
                chunk_out, chunk_union_out = _eval_stage2_frame(factor, full_daily_chunk, return_unfiltered=True)
                _cmp_keys(full_daily, full_union_out, chunk_union_out, obs_cutoffs[-1], "stage1_whole_chunk_stage2_parity", "lookahead_stage1_cross_day_leak")
            else:
                chunk_out = _eval_stage2_frame(factor, full_daily_chunk)
            if state["reason"] is None:
                _cmp_keys(full_daily, full_out, chunk_out, obs_cutoffs[-1], "stage1_whole_chunk_stage2_parity", "lookahead_stage1_cross_day_leak")
        active = _active_interior(full_out.assign(_av=daily_times.to_numpy()), "_av", interior)
        state["active_interior_count"] = len(active)
        trunc_cutoffs = _supplement_active_cutoffs(
            trunc_cutoffs, active, [], period_cutoffs, len(trunc_cutoffs), rng,
            preserve_priority=[*pool_cutoffs[:1], *split_cutoffs[:1], *period_cutoffs[:1]],
        )
        before_changes = [sess_avail[s] for s, nxt in zip(obs_sessions, obs_sessions[1:])
                          if nxt in pool_change_set and s in sess_avail]
        prices = pd.concat(daily_prices, ignore_index=True) if daily_prices else full_daily
        price_times = prices["session_id"].astype(str).map(sess_avail)
        events = _sparse_events(prices, price_times, interior, pit_factor_col, before_changes,
                                period_cutoffs, active, split_cutoffs,
                                calendar=_panel_declared_calendar(factor))
        trunc_cutoffs = _cover_events(state, trunc_cutoffs, events, active)
        def _eval_prefix(df: pd.DataFrame) -> pd.DataFrame:
            with _scoped_dynamic_pool_prefix(factor, _max_session_ts(df)) as allowed:
                return _eval_stage2_frame(factor, df.loc[df["instrument_id"].isin(allowed)].copy() if allowed is not None else df)
        for tau in trunc_cutoffs:
            if state["reason"] is not None: break
            sub_d = full_daily.loc[daily_times.le(tau)].copy()
            _cmp_keys(sub_d, full_out, _eval_prefix(sub_d), tau, "random_time_truncation", "lookahead_truncation_mismatch")
        if state["reason"] is None and dyn_active:
            _run_dynamic_pool_union_truncation(factor, full_daily, daily_times, sorted(dict.fromkeys([*trunc_cutoffs, *pool_cutoffs])), eval_full_fn=lambda: _eval_stage2_frame(factor, full_daily), eval_trunc_fn=lambda sc, _t, _a: _eval_stage2_frame(factor, sc), state=state, rtol=rtol, atol=atol)
        if state["reason"] is None and dyn_active:
            _run_dynamic_pool_isolation_probe(factor, full_daily, daily_times, pool_cutoffs, full_out, eval_masked_fn=lambda mg: _eval_stage2_frame(factor, mg), state=state, checks=checks, rtol=rtol, atol=atol)
        probe_tau, num_feats = (active[len(active) // 2] if active else (interior[len(interior) // 2] if interior else None)), [c for c in feature_cols if pd.api.types.is_numeric_dtype(full_daily[c])]
        if state["reason"] is None and probe_tau is not None and num_feats:
            def _mut_feats(mask: pd.Series, fn: Callable[[pd.Series], Any]) -> pd.DataFrame:
                df = full_daily.copy()
                for c in num_feats: df[c] = pd.to_numeric(df[c], errors="coerce").astype(float); df.loc[mask, c] = fn(df.loc[mask, c])
                return df
            if (fut_m := daily_times.gt(probe_tau)).any():
                checks.append("stage2_future_perturbation_probe")
                _cmp_keys(full_daily.loc[~fut_m], full_out, _eval_stage2_frame(factor, _mut_feats(fut_m, lambda s: s * 100.0 + 1e5)), probe_tau, "future_factor_probe", "lookahead_future_factor_probe_mismatch")
            if state["reason"] is None and (t_m := daily_times.eq(probe_tau)).any():
                checks.append("bfill_nan_probe"); bf_full = _mut_feats(t_m, lambda _s: np.nan)
                bf_trunc = bf_full.loc[daily_times.le(probe_tau)].copy()
                _cmp_keys(bf_trunc, _eval_stage2_frame(factor, bf_full), _eval_prefix(bf_trunc), probe_tau, "bfill_nan_probe", "lookahead_bfill_nan_probe_mismatch")
        has_fin, stage2_needs_scale, union_i7 = _has_finite_obs(full_out, wide=False), _has_price_or_volume_columns(full_daily), {"ok": True, "rounds": 0, "has_obs": False}
        if pit_enabled and state["reason"] is None:
            def _eval_s2_scaled(sm: Mapping[Any, float]) -> pd.DataFrame:
                sc_daily = _apply_i7_price_volume_scale(full_daily, sm)[0]
                if full_union_out is None:
                    return _eval_stage2_frame(factor, sc_daily)
                out_s, unfilt_s = _eval_stage2_frame(factor, sc_daily, return_unfiltered=True)
                if union_i7["ok"]:
                    if not _compare_long_values(unfilt_s, full_union_out, keys=_BAR_KEYS, cutoff_label=_format_ts(obs_cutoffs[-1]), check_type="price_scale_invariant_probe", rtol=rtol, atol=atol)[0]:
                        union_i7["ok"] = False
                    union_i7["rounds"] += 1
                    union_i7["has_obs"] = union_i7["has_obs"] or _has_finite_obs(full_union_out, wide=False) or _has_finite_obs(unfilt_s, wide=False)
                return out_s
            stage2_psi = (_measure_price_scale_invariant(factor, pit_cutoffs=[], scale_frames=(full_daily,), eval_pit_pair_fn=lambda _d: None, eval_full_scaled_fn=_eval_s2_scaled, full_out=full_out, state=state, checks=checks, cutoff_label=_format_ts(obs_cutoffs[-1]), rtol=rtol, atol=atol)
                          if stage2_needs_scale else True)
            price_scale_invariant = False if (stage1_psi is False or stage2_psi is False) else (True if (stage1_psi is True and stage2_psi is True and has_fin) else None)
        if full_union_out is not None:
            state["unfiltered_union_verified"] = bool(state["reason"] is None and (not pit_enabled or (price_scale_invariant is True and union_i7["ok"] and (not stage2_needs_scale or (union_i7["rounds"] > 0 and union_i7["has_obs"])))) and _has_finite_obs(full_union_out, wide=False))
        if state["reason"] is None and has_calc and not par_verified_finite:
            checks.append("stage1_calculate_factor_parity_insufficient_finite")
            state["reason"] = "unverifiable_two_stage_calculate_factor_parity_insufficient_finite"
        if state["reason"] is None and has_calc and not par_future_bar_verified_finite:
            checks.append("stage1_intraday_future_bar_probe_insufficient_finite")
            state["reason"] = "unverifiable_two_stage_future_bar_probe_insufficient_finite"
        lb_ok = True
        if state["reason"] is None and (eff_lb := effective_pit_window(factor)) is not None and len(all_sessions) > eff_lb:
            lb_out = _eval_stage2_frame(factor, full_daily.loc[full_daily["session_id"].astype(str).isin(set(all_sessions[-eff_lb:]))].copy())
            lk = full_daily.loc[full_daily["session_id"].astype(str).eq(all_sessions[-1]), _BAR_KEYS].reset_index(drop=True); lk.attrs = {}
            lb_ok = _compare_long_values(lk.merge(full_out, on=_BAR_KEYS, how="left", validate="one_to_one"), lk.merge(lb_out, on=_BAR_KEYS, how="left", validate="one_to_one"), keys=_BAR_KEYS, cutoff_label=_format_ts(obs_cutoffs[-1]), check_type="stage2_lookback_parity", rtol=rtol, atol=atol)[0]
        if state["reason"] is None and lb_ok and has_fin and par_verified_finite and par_future_bar_verified_finite and explicit_pit_window(factor) is None:
            state["intraday_streaming_verified"] = intraday_streaming.build_intraday_streaming_proof(factor, "two_stage")
    return (state["reason"] is None, checks, [_format_ts(ts) for ts in trunc_cutoffs], [_format_ts(ts) for ts in stage1_pit_cutoffs], state["diff"], state["nan"], state["reason"], state["samples"], price_scale_invariant)


def _verify_dynamic_bar_grid_factor(
    factor: Any,
    *,
    state: dict[str, Any],
    n_truncations: int,
    n_pit_samples: int,
    rng: np.random.Generator,
    pit_enabled: bool,
    pit_factor_col: str,
    rtol: float,
    atol: float,
    bar_factor_frame: Any,
    price_adjusted_attr: str,
) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None]:
    if intraday_streaming.is_intraday_to_daily_bar_slot(factor) and intraday_streaming.factor_supports_two_stage_intraday(factor):
        return _verify_two_stage_intraday_bar_factor(factor, state=state, n_truncations=n_truncations, n_pit_samples=n_pit_samples, rng=rng, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, rtol=rtol, atol=atol, bar_factor_frame=bar_factor_frame, price_adjusted_attr=price_adjusted_attr)
    bar_ctx, early = _load_dynamic_bar_grid_inputs(
        factor, target=state["window"].target, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, price_adjusted_attr=price_adjusted_attr,
    )
    if early is not None:
        return early
    assert bar_ctx is not None
    _set_target_times(state, bar_ctx["raw_work"])
    bars, calendars = bar_ctx["bars"], bar_ctx["calendars"]
    cutoffs, interior = bar_ctx["cutoffs"], bar_ctx["interior"]
    meta_bar_key = bar_ctx.get("bar_cache_key") if bar_ctx.get("clock_cacheable", True) else None
    boundary_bar_cutoffs = (
        _gate_find_boundary_cutoffs(bar_ctx["raw_work"], bar_ctx["clock"], interior, bar_cache_key=meta_bar_key)
        if (bar_ctx["use_slot_clock"] and bar_ctx["clock"] is not None)
        else []
    )
    pool_bar_cutoffs = _gate_find_dynamic_pool_boundary_cutoffs(
        factor, bar_ctx["raw_work"], bar_ctx["raw_times"], cutoffs, interior,
        bar_cache_key=(meta_bar_key if bar_ctx["use_slot_clock"] else bar_ctx.get("bar_cache_key")),
        use_slot_clock=bar_ctx["use_slot_clock"],
    )
    period_bar_cutoffs = _bar_period_cutoffs(bar_ctx["raw_work"], bar_ctx["raw_times"], cutoffs)
    trunc_priority = _build_truncation_priority(
        interior, primary=pool_bar_cutoffs, secondary=boundary_bar_cutoffs, period=period_bar_cutoffs,
    )
    bar_ctx["pool_cutoffs"], bar_ctx["gap_cutoffs"] = pool_bar_cutoffs, boundary_bar_cutoffs
    bar_ctx["trunc_preserve_priority"] = [*pool_bar_cutoffs[:1], *boundary_bar_cutoffs[:1], *period_bar_cutoffs[:1]]
    trunc_cutoffs = _initial_truncations(
        interior, n_truncations, rng, [*boundary_bar_cutoffs[:1], *trunc_priority], state=state,
    )
    bar_ctx["pit_win"] = effective_pit_window(factor)
    # Native equity acceptance needs actual finite observations. Preserve the
    # fixed probe budget for legacy grids without a declared warmup.
    bar_ctx["sample_active"] = (
        state["window"].warmup > 0
        or getattr(factor.slot, "provider_kind", None) == "cn_equity_bars"
    )
    checks = ["random_time_truncation"]

    def _eval_bar_win(
        win_raw: pd.DataFrame, as_of: pd.Timestamp | None,
        *, pre_adj: pd.DataFrame | None = None, pre_bars: pd.DataFrame | None = None,
        return_unfiltered: bool = False,
    ) -> Any:
        win_in = _prepare_bar_window_input(
            factor, bars, win_raw, calendars, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
            pit_as_of=as_of, pre_adjusted=pre_adj, pre_adjusted_bars=pre_bars,
        )
        return _eval_bar_grid_factor_frame(
            factor, win_in, bar_factor_frame=bar_factor_frame, return_unfiltered=return_unfiltered,
        )

    full_df, fixed_full_in, fixed_full_bars, fixed_times, eval_bar_trunc = _run_dynamic_bar_truncation_checks(
        factor, bar_ctx, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
        trunc_cutoffs=trunc_cutoffs, period_bar_cutoffs=period_bar_cutoffs, rng=rng,
        eval_bar_win=_eval_bar_win, bar_factor_frame=bar_factor_frame,
        state=state, rtol=rtol, atol=atol,
    )
    if state["reason"] is None and _is_dynamic_pool_active(factor):
        def _eval_union_full() -> pd.DataFrame:
            if pit_enabled:
                assert fixed_full_in is not None
                _bind_bar_context(factor, fixed_full_bars, fixed_full_in, calendars)
                return bar_factor_frame(factor.calculate_factor(fixed_full_in.copy()))
            return _eval_bar_win(bar_ctx["raw_work"].copy(), None)

        def _eval_union_trunc(scoped: pd.DataFrame, tau: pd.Timestamp, allowed: set[str]) -> pd.DataFrame:
            if pit_enabled:
                assert fixed_full_in is not None and fixed_times is not None
                pre_adj = fixed_full_in.loc[fixed_times.le(tau) & fixed_full_in["instrument_id"].isin(allowed)]
                return _eval_bar_win(scoped, tau, pre_adj=pre_adj, pre_bars=fixed_full_bars)
            return _eval_bar_win(scoped, None)

        _run_dynamic_pool_union_truncation(
            factor, bar_ctx["raw_work"], bar_ctx["raw_times"],
            sorted(dict.fromkeys([*trunc_cutoffs, *pool_bar_cutoffs])),
            eval_full_fn=_eval_union_full, eval_trunc_fn=_eval_union_trunc,
            eval_trunc_mask_fn=lambda sm, tau, alw: _eval_cached_bar_trunc(
                factor, bar_ctx, fixed_full_in, fixed_full_bars, fixed_times, sm, tau, alw,
                pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, eval_bar_win=_eval_bar_win, bar_factor_frame=bar_factor_frame,
            ),
            state=state, rtol=rtol, atol=atol,
        )
    if (
        state["reason"] is None
        and _is_dynamic_pool_active(factor)
    ):
        iso_src = fixed_full_in if pit_enabled else bar_ctx["raw_work"]
        iso_times = fixed_times if pit_enabled else bar_ctx["raw_times"]
        assert iso_src is not None

        def _eval_iso_masked(masked_src: pd.DataFrame) -> pd.DataFrame:
            if pit_enabled:
                iso_bars, iso_cals = _sync_probe_bar_context(fixed_full_bars, masked_src, calendars)
                _bind_bar_context(factor, iso_bars, masked_src, iso_cals)
                return _eval_bar_grid_factor_frame(factor, masked_src, bar_factor_frame=bar_factor_frame)
            iso_bars, iso_cals = _sync_probe_bar_context(bars, masked_src, calendars)
            win_in = _prepare_bar_window_input(
                factor, iso_bars, masked_src, iso_cals, pit_enabled=False, pit_factor_col=pit_factor_col,
                pit_as_of=None,
            )
            return _eval_bar_grid_factor_frame(factor, win_in, bar_factor_frame=bar_factor_frame)

        _run_dynamic_pool_isolation_probe(
            factor, iso_src, iso_times, pool_bar_cutoffs, full_df,
            eval_masked_fn=_eval_iso_masked, state=state, checks=checks, rtol=rtol, atol=atol,
        )
    bar_pit_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    active_bar_probe_tau, pit_cutoffs, pit_candidates, split_bar_cutoffs = _run_dynamic_bar_future_and_scale_probes(
        factor, bar_ctx, full_df, fixed_full_in, fixed_full_bars, fixed_times,
        _eval_bar_win, eval_bar_trunc, bar_factor_frame,
        pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
        period_bar_cutoffs=_find_period_boundary_cutoffs(interior, cutoffs), trunc_cutoffs=trunc_cutoffs,
        n_pit_samples=n_pit_samples, rng=rng, bar_pit_cache=bar_pit_cache,
        state=state, checks=checks, rtol=rtol, atol=atol,
    )
    del fixed_times, eval_bar_trunc
    _run_dynamic_bar_bfill_nan_probe(
        factor, bar_ctx, active_bar_probe_tau, _eval_bar_win, bar_factor_frame,
        pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
        state=state, checks=checks, rtol=rtol, atol=atol,
    )
    price_scale_invariant: bool | None = None
    if pit_enabled and state["reason"] is None:
        price_scale_invariant = _run_dynamic_bar_i7_probe(
            factor, bar_ctx, full_df, fixed_full_in, fixed_full_bars, _eval_bar_win, bar_factor_frame,
            pit_cutoffs=pit_cutoffs, pit_candidates=pit_candidates, split_bar_cutoffs=split_bar_cutoffs,
            pit_factor_col=pit_factor_col, n_pit_samples=n_pit_samples, bar_pit_cache=bar_pit_cache,
            state=state, checks=checks, rtol=rtol, atol=atol,
        )
    if state["reason"] is None and (not pit_enabled or price_scale_invariant is True):
        _verify_overlap_window_invariance(factor, full_grid=(fixed_full_in if (pit_enabled and fixed_full_in is not None) else bar_ctx["raw_work"]), full_df=full_df, clock=bar_ctx["clock"], state=state, checks=checks, rtol=rtol, atol=atol, bar_factor_frame=bar_factor_frame)
    bar_pit_cache.clear()
    bar_ctx.pop("full_union_df", None)
    bar_ctx.pop("bar_pit_union_cache", None)
    del fixed_full_in, fixed_full_bars, full_df
    return (
        state["reason"] is None, checks, [_format_ts(ts) for ts in trunc_cutoffs],
        [_format_ts(ts) for ts in pit_cutoffs],
        state["diff"], state["nan"], state["reason"], state["samples"], price_scale_invariant,
    )


def _panel_code_column(frame: pd.DataFrame) -> str:
    return next(c for c in ("code", "stock_code", "instrument_id") if c in frame)


def _panel_members(factor: Any, dates: pd.DatetimeIndex) -> list[frozenset[str]]:
    days = dates.tz_localize(None).normalize()
    members = [frozenset()] * len(days)
    for start, end, stocks in FactorBase._parse_stock_pool_intervals(factor.stock_pools_by_period):
        lo = days.searchsorted(start)
        hi = days.searchsorted(end) if end is not None else len(days)
        members[lo:hi] = [frozenset(stocks)] * (hi - lo)
    return members


def _panel_pool_mask(factor: Any, frame: pd.DataFrame) -> np.ndarray:
    dates = pd.DatetimeIndex(frame["date"])
    days = dates.unique().sort_values()
    members = _panel_members(factor, days)
    return np.fromiter((code in members[i] for i, code in zip(days.get_indexer(dates), frame[_panel_code_column(frame)])),
                       dtype=bool, count=len(frame))


def _find_panel_dynamic_pool_boundary_cutoffs(factor: Any, cutoffs: list[pd.Timestamp]) -> list[pd.Timestamp]:
    if not _is_dynamic_pool_active(factor) or not cutoffs:
        return []
    cut_idx = pd.DatetimeIndex(cutoffs)
    cal = _panel_declared_calendar(factor)
    if cal is not None and len(cut_idx) >= 2:
        cal_days = _calendar_session_days(cal, cut_idx[0], cut_idx[-1])
        if not cal_days.empty:
            norm_cuts = cut_idx.tz_localize(None).normalize() if cut_idx.tz is not None else cut_idx.normalize()
            grid = cal_days.union(norm_cuts).sort_values()
            members = _panel_members(factor, grid)
            first = next((i for i, pool in enumerate(members) if pool), len(members))
            mapped: list[pd.Timestamp] = []
            for i in range(first, len(members) - 1):
                if members[i] != members[i + 1]:
                    pos = int(norm_cuts.searchsorted(grid[i], side="right")) - 1
                    if pos >= 0:
                        mapped.append(cutoffs[pos])
            return list(dict.fromkeys(mapped))
    members = _panel_members(factor, cut_idx)
    # A leading warmup before the first pool has no prefix universe to compare.
    first = next((i for i, pool in enumerate(members) if pool), len(members))
    return [cutoffs[i] for i in range(first, len(members) - 1) if members[i] != members[i + 1]]


def _panel_meta(ctx: dict[str, Any], kind: str, builder: Any, *extra: Any) -> Any:
    key = ctx.get("panel_key")
    batch = get_active_batch_causal_gate_context()
    if key is None or batch is None:
        return builder()
    value = batch.get_or_build_meta(("panel", kind, key, *extra), builder)
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    return value


def _panel_adjust(factor: Any, frame: pd.DataFrame, anchor: pd.Timestamp | None, *,
                  baseline: bool = False, input_key: Any = None) -> pd.DataFrame:
    def build() -> pd.DataFrame:
        return pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, frame.copy() if baseline else frame, anchor)

    batch = get_active_batch_causal_gate_context()
    if batch is None:
        return build()
    key = input_key if baseline else _panel_input_key(factor, frame)
    if key is None:
        return build()
    return batch.panel_adjustment((key, _ts_key(anchor)), build, baseline=baseline,
                                  input_bytes=len(frame) * len(frame.columns) * 8)


def _eval_panel_prefix(factor: Any, frame: pd.DataFrame, tau: pd.Timestamp, *, adjust: bool = False) -> pd.DataFrame:
    with _scoped_dynamic_pool_prefix(factor, tau.tz_localize(None)) as allowed:
        if allowed is not None:
            frame = frame.loc[frame[_panel_code_column(frame)].isin(allowed)].copy()
            if frame.empty:
                return pd.DataFrame()
        if adjust:
            frame = _panel_adjust(factor, frame, tau)
        return _eval_panel_wide_raw(factor, frame)


def _panel_prefix_columns(factor: Any, panel: pd.DataFrame, tau: pd.Timestamp) -> pd.DataFrame:
    _, allowed = _prefix_dynamic_pool_parts(factor.stock_pools_by_period, tau.tz_localize(None))
    return panel.loc[:, panel.columns.isin(allowed)]


def _panel_output_sessions(panel: pd.DataFrame, sessions: pd.Series) -> pd.DataFrame:
    """Map native timestamps to exchange dates, leaving local daily labels intact."""
    if panel.empty or panel.index.tz is None:
        return panel
    return panel.set_axis(pd.DatetimeIndex(sessions.reindex(panel.index).array), axis=0)


@contextmanager
def _with_filled_gap_pools(
    factor: Any,
    gap_spans: list[tuple[pd.Timestamp, pd.Timestamp, str]],
    *,
    exclude_spans: list[tuple[pd.Timestamp, pd.Timestamp, str]] = (),
):
    """Temporarily include or exclude reentering stocks in dynamic pools over gap spans."""
    orig_pools = getattr(factor, "stock_pools_by_period", None)
    if not _is_dynamic_pool_active(factor) or not orig_pools or (not gap_spans and not exclude_spans):
        yield False
        return
    if not exclude_spans and all(isinstance(k, str) and len(k) == 7 for k in orig_pools):
        cf_pools: dict[str, list[str]] = {k: list(v) for k, v in orig_pools.items()}
        for start_day, end_day, stock in gap_spans:
            for period in pd.period_range(start_day, end_day, freq="M"):
                key = period.strftime("%Y-%m")
                members = cf_pools.setdefault(key, [])
                if stock not in members:
                    members.append(stock)
    else:
        intervals = FactorBase._parse_stock_pool_intervals(orig_pools)
        add_spans = [(s.normalize(), e.normalize() + pd.Timedelta(days=1), st) for s, e, st in gap_spans]
        rem_spans = [(s.normalize(), e.normalize() + pd.Timedelta(days=1), st) for s, e, st in exclude_spans]
        bounds: set[pd.Timestamp] = set()
        for s_ts, e_ts, _ in intervals:
            bounds.add(s_ts.normalize())
            if e_ts is not None:
                bounds.add(e_ts.normalize())
        for s_ts, e_next, _ in (*add_spans, *rem_spans):
            bounds.add(s_ts)
            bounds.add(e_next)
        cf_pools = {}
        for day in sorted(bounds):
            base: list[str] = []
            for s_ts, e_ts, members in intervals:
                if day >= s_ts and (e_ts is None or day < e_ts):
                    base = list(members)
                    break
            removed = {st for s_ts, e_next, st in rem_spans if s_ts <= day < e_next}
            kept = [st for st in base if st not in removed]
            extra = [st for s_ts, e_next, st in add_spans if s_ts <= day < e_next and st not in kept and st not in removed]
            cf_pools[day.strftime("%Y-%m-%d")] = [*kept, *sorted(set(extra))]
    factor.stock_pools_by_period = cf_pools
    try:
        yield True
    finally:
        factor.stock_pools_by_period = orig_pools


def _perturb_panel_keys(
    frame: pd.DataFrame,
    code_col: str,
    keys: set[tuple[pd.Timestamp, Any]],
    feat_cols: list[str],
) -> pd.DataFrame:
    probe = frame.copy(deep=False)
    row_keys = pd.MultiIndex.from_arrays([pd.to_datetime(frame["date"]), frame[code_col]])
    mask = row_keys.isin(keys)
    if not mask.any():
        return probe
    for idx, col in enumerate(feat_cols):
        vals = _series_to_float_array(frame[col]).copy()
        hit = mask & np.isfinite(vals)
        if hit.any():
            vals[hit] = vals[hit] + (0.37 + 0.11 * idx) * np.maximum(np.abs(vals[hit]), 1.0)
            probe[col] = vals
    return probe


def _check_panel_reentry(
    factor: Any, frame: pd.DataFrame, panel: pd.DataFrame, sessions: pd.Series, *,
    state: dict[str, Any], checks: list[str], rtol: float, atol: float,
) -> None:
    """Detect cross-gap compression via pre-exit perturbation with counterfactual gap fill."""
    code = _panel_code_column(frame)
    pit_factor_col = _gate_pit_factor_column(factor)
    native_dates = pd.to_datetime(frame["date"])
    native_tz = native_dates.dt.tz
    obs_days = pd.DatetimeIndex(sessions.array).unique().sort_values()
    cal = _panel_declared_calendar(factor)
    if cal is not None and len(obs_days) >= 2:
        cal_days = _calendar_session_days(cal, obs_days[0], obs_days[-1])
        full_days = cal_days.union(obs_days).sort_values()
    else:
        full_days = obs_days
    session_to_native = dict(zip(sessions.array, sessions.index))
    day_keys = [
        session_to_native[day]
        if day in session_to_native
        else (day.tz_localize(native_tz) if native_tz is not None else day)
        for day in full_days
    ]
    full_sessions = pd.Series(full_days.to_numpy(), index=pd.DatetimeIndex(day_keys))
    members = _panel_members(factor, full_days)
    observed = _observed_row_mask(frame, pit_factor_col=pit_factor_col)
    raw_keys = pd.MultiIndex.from_arrays([native_dates, frame[code]])
    available = set(raw_keys[observed.to_numpy()].tolist())
    last: dict[str, int] = {}
    events: list[tuple[pd.Timestamp, list[pd.Timestamp], pd.Timestamp, pd.Timestamp, str]] = []
    event_bounds: list[tuple[int, int]] = []
    for i, pool in enumerate(members):
        prev = members[i - 1] if i else frozenset()
        if pool is prev:
            continue
        for stock in prev - pool:
            last[stock] = i
        for stock in sorted((pool - prev) & last.keys()):
            start = last.pop(stock)
            k = start - 1
            while k >= 0 and (day_keys[k], stock) not in available:
                k -= 1
            if k < 0:
                continue
            j = i
            while j < len(full_days) and stock in members[j] and (day_keys[j], stock) not in available:
                j += 1
            if j == len(full_days) or stock not in members[j]:
                continue
            events.append((day_keys[k], day_keys[k + 1 : j], full_days[j], day_keys[j], stock))
            event_bounds.append((k, j))
    if not events:
        return
    feat_cols = [
        c for c in _nan_probe_columns(frame, pit_factor_col)
        if not pd.api.types.is_bool_dtype(frame[c].dtype)
    ]
    if not feat_cols:
        return
    checks.append("dynamic_pool_reentry")
    targets = [(target_day, stock) for _, _, target_day, _, stock in events]
    target = pd.Series(True, index=pd.MultiIndex.from_tuples(targets)).unstack(fill_value=False)
    rows = target.index.get_indexer([day for day, _ in targets])
    cols = target.columns.get_indexer([stock for _, stock in targets])

    def evaluate(df: pd.DataFrame) -> pd.DataFrame:
        return _panel_output_sessions(_eval_panel_wide_raw(factor, df), full_sessions)

    def extract(values: pd.DataFrame) -> np.ndarray:
        return _panel_to_float_array(values.reindex_like(target))[rows, cols]

    def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        both_nan = np.isnan(a) & np.isnan(b)
        both_close = np.isfinite(a) & np.isfinite(b) & np.isclose(a, b, rtol=rtol, atol=atol)
        return ~(both_nan | both_close)

    orig_base = extract(panel)
    exit_keys = {(exit_day, stock) for exit_day, _, _, _, stock in events}
    exit_panel = evaluate(_perturb_panel_keys(frame, code, exit_keys, feat_cols))
    orig_exit = extract(exit_panel)
    sensitive_orig = changed(orig_base, orig_exit)
    if not sensitive_orig.any():
        aligned = panel.reindex_like(target).where(target)
        _record_compare(
            state, aligned, aligned, keys=None, cutoff=targets[0][0],
            check_type="dynamic_pool_reentry", reason="dynamic_pool_reentry_mismatch",
            rtol=rtol, atol=atol,
        )
        return

    # Only check targets that depend on the pre-exit bar: filling the gap extinguishes
    # or plateaus pre-exit sensitivity for cross-gap compressed ops (including mixed
    # stale + calendar-lag factors), while compliant calendar-aligned ops keep their
    # sensitivity unchanged or vary continuously across the final gap slot.
    active_idx = np.flatnonzero(sensitive_orig)
    row_lookup = {key: pos for pos, key in enumerate(raw_keys.tolist())}
    is_dt_date = pd.api.types.is_datetime64_any_dtype(frame["date"])

    def naive_day(ts: pd.Timestamp) -> pd.Timestamp:
        return ts.tz_localize(None) if ts.tzinfo is not None else ts

    def apply_gap_mask(
        df: pd.DataFrame, omit_keys: set[tuple[pd.Timestamp, Any]], nan_keys: set[tuple[pd.Timestamp, Any]],
    ) -> pd.DataFrame:
        if not omit_keys and not nan_keys:
            return df
        df_keys = pd.MultiIndex.from_arrays([pd.to_datetime(df["date"]), df[code]])
        out = df.loc[~df_keys.isin(omit_keys)].reset_index(drop=True) if omit_keys else df
        if nan_keys:
            out_keys = pd.MultiIndex.from_arrays([pd.to_datetime(out["date"]), out[code]])
            mask = out_keys.isin(nan_keys)
            if mask.any():
                out = out.copy()
                for col in feat_cols:
                    out.loc[mask, col] = np.nan
                if "observed" in out.columns:
                    out.loc[mask, "observed"] = False
        if df.attrs and out is not df:
            out.attrs = dict(df.attrs)
        return out

    def eval_items_gap_fill(
        items: list[tuple[pd.Timestamp, list[pd.Timestamp], pd.Timestamp, pd.Timestamp, str, bool]],
        *, trim_last: bool = False, exclude_last: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        filled_frame: pd.DataFrame | None = None
        new_rows: list[dict[str, Any]] = []
        seen_gaps: set[tuple[pd.Timestamp, str]] = set()
        gap_spans: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
        excl_spans: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
        omit_keys: set[tuple[pd.Timestamp, Any]] = set()
        nan_keys: set[tuple[pd.Timestamp, Any]] = set()
        sub_exit_keys: set[tuple[pd.Timestamp, Any]] = set()
        item_targets: list[tuple[pd.Timestamp, str]] = []
        for exit_day, gap_days, target_day, entry_day, stock, gap_raw_missing in items:
            sub_exit_keys.add((exit_day, stock))
            item_targets.append((target_day, stock))
            use_gaps = gap_days[:-1] if trim_last else gap_days
            if trim_last and exclude_last and gap_days:
                last_g = gap_days[-1]
                excl_spans.append((naive_day(last_g), naive_day(last_g), stock))
                if gap_raw_missing:
                    (nan_keys if (gap_days[0], stock) in row_lookup else omit_keys).add((last_g, stock))
            if not use_gaps:
                continue
            gap_spans.append((naive_day(use_gaps[0]), naive_day(use_gaps[-1]), stock))
            template_pos = row_lookup.get((entry_day, stock))
            if template_pos is None:
                continue
            template = frame.iloc[template_pos]
            for g_day in use_gaps:
                if (g_day, stock) in available or (g_day, stock) in seen_gaps:
                    continue
                seen_gaps.add((g_day, stock))
                existing_pos = row_lookup.get((g_day, stock))
                if existing_pos is not None:
                    if filled_frame is None:
                        filled_frame = frame.copy()
                    for col in feat_cols:
                        filled_frame.iat[existing_pos, filled_frame.columns.get_loc(col)] = template[col]
                    if "observed" in filled_frame.columns:
                        filled_frame.iat[existing_pos, filled_frame.columns.get_loc("observed")] = True
                else:
                    row_dict = template.to_dict()
                    sample_date = template["date"]
                    if is_dt_date or isinstance(sample_date, pd.Timestamp):
                        row_dict["date"] = g_day
                    elif isinstance(sample_date, datetime):
                        row_dict["date"] = g_day.to_pydatetime()
                    elif isinstance(sample_date, date):
                        row_dict["date"] = g_day.date()
                    else:
                        row_dict["date"] = str(g_day.date())
                    if "observed" in frame.columns:
                        row_dict["observed"] = True
                    new_rows.append(row_dict)
        base_filled = frame if filled_frame is None else filled_frame
        if new_rows:
            added = pd.DataFrame(new_rows, columns=frame.columns)
            for col in frame.columns:
                if added[col].dtype != frame[col].dtype:
                    added[col] = added[col].astype(frame[col].dtype)
            base_filled = pd.concat([base_filled, added], ignore_index=True)
            base_filled = base_filled.sort_values(["date", code], kind="mergesort").reset_index(drop=True)
            if frame.attrs:
                base_filled.attrs = dict(frame.attrs)
        base_filled = apply_gap_mask(base_filled, omit_keys, nan_keys)
        pert_filled = _perturb_panel_keys(base_filled, code, sub_exit_keys, feat_cols)
        with _with_filled_gap_pools(factor, gap_spans, exclude_spans=excl_spans):
            fb = evaluate(base_filled)
            fp = evaluate(pert_filled)
        grid_t = pd.Series(True, index=pd.MultiIndex.from_tuples(item_targets)).unstack(fill_value=False)
        r = grid_t.index.get_indexer([d for d, _ in item_targets])
        c = grid_t.columns.get_indexer([s for _, s in item_targets])
        return (
            _panel_to_float_array(fb.reindex_like(grid_t))[r, c],
            _panel_to_float_array(fp.reindex_like(grid_t))[r, c],
        )

    def plateau_violated(
        b0: np.ndarray, bp: np.ndarray, b1: np.ndarray,
        d0: np.ndarray, dp: np.ndarray, d1: np.ndarray,
    ) -> np.ndarray:
        plateau = changed(d0, dp) & ~changed(dp, d1)
        nonzero = (
            np.isfinite(b0) & np.isfinite(bp) & np.isfinite(b1)
            & (np.abs(b0) > atol) & (np.abs(bp) > atol) & (np.abs(b1) > atol)
        )
        scale_invariant = np.zeros(len(b0), dtype=bool)
        rel_plateau = np.zeros(len(b0), dtype=bool)
        if nonzero.any():
            r0, rp, r1 = d0[nonzero] / b0[nonzero], dp[nonzero] / bp[nonzero], d1[nonzero] / b1[nonzero]
            scale_invariant[nonzero] = ~changed(r0, rp) & ~changed(r0, r1)
            rel_plateau[nonzero] = changed(r0, rp) & ~changed(rp, r1)
        return (plateau & ~scale_invariant) | rel_plateau

    def to_items(sub_idx: np.ndarray) -> list[tuple[pd.Timestamp, list[pd.Timestamp], pd.Timestamp, pd.Timestamp, str, bool]]:
        return [(*events[int(i)], (events[int(i)][1][0], events[int(i)][4]) not in available) for i in sub_idx]

    filled_base, filled_pert = eval_items_gap_fill(to_items(active_idx))
    sensitive_filled = changed(filled_base, filled_pert)
    violated_mask = ~sensitive_filled
    delta_orig = orig_exit[active_idx] - orig_base[active_idx]
    delta_filled = filled_pert - filled_base
    has_multi_gap = np.array([len(events[i][1]) >= 2 for i in active_idx], dtype=bool)
    ambiguous_pos = np.flatnonzero(sensitive_filled & changed(delta_orig, delta_filled) & has_multi_gap)
    if len(ambiguous_pos) > 0:
        amb_idx = active_idx[ambiguous_pos]
        partial_base, partial_pert = eval_items_gap_fill(to_items(amb_idx), trim_last=True)
        violated_mask[ambiguous_pos] |= plateau_violated(
            orig_base[amb_idx], partial_base, filled_base[ambiguous_pos],
            delta_orig[ambiguous_pos], partial_pert - partial_base, delta_filled[ambiguous_pos],
        )

    # For short gaps where exit_day remains inside a compressed rolling(w >= 3) window,
    # extend the gap forward to the latest post-reentry in-pool session: calendar-aligned
    # fixed lags/fallbacks lose dependence on exit_day, while compressed rolling(w) carries
    # exit_day across the extended gap and gets evicted or plateaus on gap fill.
    pending = list(np.flatnonzero(sensitive_filled & ~violated_mask))
    end_pending: list[int] = []
    while pending:
        wave: list[tuple[int, tuple[pd.Timestamp, list[pd.Timestamp], pd.Timestamp, pd.Timestamp, str, bool], list[pd.Timestamp]]] = []
        seen_stocks: set[str] = set()
        next_pending: list[int] = []
        for pos in pending:
            idx = int(active_idx[pos])
            exit_day, gap_days, _, _, stock = events[idx]
            if stock in seen_stocks:
                next_pending.append(pos)
                continue
            exit_k, entry_j = event_bounds[idx]
            j_ext = next(
                (m for m in range(len(full_days) - 1, entry_j, -1)
                 if stock in members[m] and (day_keys[m], stock) in available),
                None,
            )
            if j_ext is None:
                end_pending.append(int(pos))
                continue
            seen_stocks.add(stock)
            ext_item = (exit_day, day_keys[exit_k + 1 : j_ext], full_days[j_ext], day_keys[j_ext], stock, (gap_days[0], stock) not in available)
            wave.append((int(pos), ext_item, day_keys[entry_j : j_ext]))
        pending = next_pending
        if not wave:
            break
        ext_excl_spans = [(naive_day(ex[0]), naive_day(ex[-1]), item[4]) for _, item, ex in wave]
        omit_k: set[tuple[pd.Timestamp, Any]] = set()
        nan_k: set[tuple[pd.Timestamp, Any]] = set()
        for _, item, ex in wave:
            if item[5]:
                target_set = nan_k if (item[1][0], item[4]) in row_lookup else omit_k
                target_set.update((d, item[4]) for d in ex)
        ext_frame = apply_gap_mask(frame, omit_k, nan_k)
        ext_exit_keys = {(item[0], item[4]) for _, item, _ in wave}
        ext_targets = [(item[2], item[4]) for _, item, _ in wave]
        ext_grid = pd.Series(True, index=pd.MultiIndex.from_tuples(ext_targets)).unstack(fill_value=False)
        er, ec = ext_grid.index.get_indexer([d for d, _ in ext_targets]), ext_grid.columns.get_indexer([s for _, s in ext_targets])
        with _with_filled_gap_pools(factor, [], exclude_spans=ext_excl_spans):
            ext_base = _panel_to_float_array(evaluate(ext_frame).reindex_like(ext_grid))[er, ec]
            ext_exit = _panel_to_float_array(
                evaluate(_perturb_panel_keys(ext_frame, code, ext_exit_keys, feat_cols)).reindex_like(ext_grid)
            )[er, ec]
        sens_ext = changed(ext_base, ext_exit)
        if not sens_ext.any():
            continue
        act_w = np.flatnonzero(sens_ext)
        act_items = [wave[int(u)][1] for u in act_w]
        ext_fb, ext_fp = eval_items_gap_fill(act_items)
        sens_ext_f = changed(ext_fb, ext_fp)
        wave_viol = ~sens_ext_f
        d_ext0, d_ext1 = ext_exit[act_w] - ext_base[act_w], ext_fp - ext_fb
        ext_amb = np.flatnonzero(sens_ext_f & changed(d_ext0, d_ext1))
        if len(ext_amb) > 0:
            ext_pb, ext_pp = eval_items_gap_fill([act_items[int(a)] for a in ext_amb], trim_last=True, exclude_last=True)
            wave_viol[ext_amb] |= plateau_violated(
                ext_base[act_w[ext_amb]], ext_pb, ext_fb[ext_amb],
                d_ext0[ext_amb], ext_pp - ext_pb, d_ext1[ext_amb],
            )
        if wave_viol.any():
            for u in act_w[wave_viol]:
                violated_mask[wave[int(u)][0]] = True
            break

    if not violated_mask.any() and end_pending:
        # Reentry sits on the last available in-pool session (no forward extension possible):
        # masking exit_day out-of-pool pulls strictly older (< oldest sensitive) pre-exit bars
        # into compressed rolling(w >= 3), whereas fixed calendar lags/windows never shift earlier.
        for pos in end_pending:
            idx = int(active_idx[pos])
            exit_day, gap_days, _, _, stock = events[idx]
            exit_k = event_bounds[idx][0]
            pre_days = [day_keys[m] for m in range(exit_k) if (day_keys[m], stock) in available]
            if len(pre_days) < 2:
                continue
            pre_val = extract(evaluate(_perturb_panel_keys(frame, code, {(d, stock) for d in pre_days}, feat_cols)))[idx : idx + 1]
            if not changed(orig_base[idx : idx + 1], pre_val)[0]:
                continue
            lo, hi = 0, len(pre_days) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                step_val = extract(evaluate(_perturb_panel_keys(frame, code, {(d, stock) for d in pre_days[: mid + 1]}, feat_cols)))[idx : idx + 1]
                if changed(orig_base[idx : idx + 1], step_val)[0]:
                    hi = mid
                else:
                    lo = mid + 1
            if lo == 0:
                continue
            older_keys = {(d, stock) for d in pre_days[:lo]}
            gap_raw_missing = (gap_days[0], stock) not in available
            omit_e = {(exit_day, stock)} if gap_raw_missing and (gap_days[0], stock) not in row_lookup else set()
            nan_e = {(exit_day, stock)} if gap_raw_missing and (gap_days[0], stock) in row_lookup else set()
            m1_frame = apply_gap_mask(frame, omit_e, nan_e)
            with _with_filled_gap_pools(factor, [], exclude_spans=[(naive_day(exit_day), naive_day(exit_day), stock)]):
                m1_base = extract(evaluate(m1_frame))[idx : idx + 1]
                m1_older = extract(evaluate(_perturb_panel_keys(m1_frame, code, older_keys, feat_cols)))[idx : idx + 1]
            if changed(m1_base, m1_older)[0]:
                violated_mask[pos] = True
                break

    violated_idx = active_idx[violated_mask]
    if len(violated_idx) == 0:
        aligned = panel.reindex_like(target).where(target)
        _record_compare(
            state, aligned, aligned, keys=None, cutoff=targets[0][0],
            check_type="dynamic_pool_reentry", reason="dynamic_pool_reentry_mismatch",
            rtol=rtol, atol=atol,
        )
        return
    viol_mask = np.zeros(target.shape, dtype=bool)
    viol_mask[rows[violated_idx], cols[violated_idx]] = True
    actual_viol = panel.reindex_like(target).where(viol_mask)
    # Use NaN reference for finite violated cells (calendar gap has no prior value),
    # falling back to exit_panel only if actual itself was NaN so mismatch is always recorded.
    ref_viol = exit_panel.reindex_like(target).where(viol_mask & actual_viol.isna())
    _record_compare(
        state,
        actual_viol,
        ref_viol,
        keys=None, cutoff=targets[violated_idx[0]][0],
        check_type="dynamic_pool_reentry", reason="dynamic_pool_reentry_mismatch",
        rtol=rtol, atol=atol,
    )


def _run_panel_pool_probes(
    factor: Any, frame: pd.DataFrame, panel: pd.DataFrame, ctx: dict[str, Any], *,
    state: dict[str, Any], checks: list[str], rtol: float, atol: float,
) -> None:
    # Adapt daily keys only at the probe boundary. Factor code sees its native schema.
    code = _panel_code_column(frame)
    native_dates = pd.to_datetime(frame["date"])
    times = ctx["adj_dates"] if ctx["adj_full"] is not None else ctx["row_sessions"]
    sessions = pd.Series(times.to_numpy(), index=native_dates)
    sessions = sessions[~sessions.index.duplicated()].sort_index()
    grid = frame.rename(columns={code: "instrument_id"}, copy=False)
    grid["session_id"] = times.dt.strftime("%Y-%m-%d")
    grid["timestamp_utc"] = times
    panel = _panel_output_sessions(panel, sessions)
    full = _wide_panel_to_long(panel, key_name="timestamp_utc")

    def evaluate(sub: pd.DataFrame) -> pd.DataFrame:
        native = sub.rename(columns={"instrument_id": code}, copy=False)
        out = _eval_panel_wide_raw(factor, native[frame.columns])
        return _wide_panel_to_long(_panel_output_sessions(out, sessions), key_name="timestamp_utc")

    boundaries = ctx["pool_cutoffs"]
    _run_dynamic_pool_isolation_probe(
        factor, grid, times, boundaries, full,
        eval_masked_fn=evaluate, state=state, checks=checks, rtol=rtol, atol=atol,
        panel_mask=_panel_meta(ctx, "mask", lambda: _panel_pool_mask(
            factor, pd.DataFrame({"date": times, code: frame[code]}),
        )),
    )
    if state["reason"] is None:
        _check_panel_reentry(factor, frame, panel, sessions, state=state, checks=checks, rtol=rtol, atol=atol)
    if state["reason"] is None and factor.dynamic_pool_mode == "factor":
        checks.append("dynamic_pool_union_truncation")
        _run_dynamic_pool_union_truncation(
            factor, grid, times, sorted(set(ctx["trunc_cutoffs"] + boundaries)),
            already_unfiltered=True, eval_full_fn=lambda: full,
            eval_trunc_fn=lambda sub, tau, allowed: evaluate(sub),
            state=state, rtol=rtol, atol=atol,
        )


def _eval_panel_wide_raw(factor: Any, win_in: pd.DataFrame) -> pd.DataFrame:
    # Both factor-visible frames must be independent of shallow probe columns.
    context = win_in.copy()
    _set_panel_raw_data(factor, context)
    return factor._normalize_factor_dataframe(factor.calculate_factor(win_in.copy()), context)


def _clip_adj_sub(
    adj_df: pd.DataFrame, sess_s: pd.Series, tau: pd.Timestamp, *, as_of_override: pd.Timestamp | None = None,
) -> pd.DataFrame:
    sub = adj_df.loc[sess_s.le(_ts_like_series(tau, sess_s))].copy()
    as_of_val = as_of_override if as_of_override is not None else tau
    if hasattr(sub, "attrs"):
        sub.attrs = pit_replay._clip_coverage_attrs(
            {**(getattr(adj_df, "attrs", {}) or {}), "pit_as_of": as_of_val}, sub, as_of_val,
        )
    return sub


def _run_chunk_steps(chunk_steps: list[int], fn: Any, state: dict[str, Any]) -> None:
    for step in chunk_steps:
        try:
            fn(step)
        except Exception:
            state["reason"] = state["reason"] or "unverifiable_prepared_chunk_spec"
        if state["reason"] is not None:
            break


def _prepare_panel_verification_context(
    factor: Any,
    raw: pd.DataFrame,
    *,
    target: str | None = None,
    declarative_rebalance: bool = False,
    n_truncations: int,
    rng: np.random.Generator,
    pit_enabled: bool,
    pit_factor_col: str,
) -> dict[str, Any]:
    raw_dates = pd.to_datetime(raw["date"])
    obs_mask = _observed_row_mask(raw, pit_factor_col=pit_factor_col)
    is_daily_output, row_sessions, all_cutoffs = _resolve_panel_session_dates(
        factor, raw_dates, obs_mask=obs_mask
    )
    if target:
        obs_mask = obs_mask & row_sessions.ge(_ts_like_series(pd.Timestamp(target), row_sessions))
    cutoffs = _intersect_observed_cutoffs(row_sessions, all_cutoffs, obs_mask)
    if len(cutoffs) < _MIN_OBSERVED_CUTOFFS:
        return {"cutoffs": cutoffs}
    has_intraday_raw = (raw_dates.dt.tz is not None) or not raw_dates.equals(raw_dates.dt.normalize())
    pending_inferred_daily = (
        not is_daily_output and has_intraday_raw and getattr(factor, "OUTPUT_FREQUENCY", None) is None
    )
    if pending_inferred_daily:
        sess_rows, all_sess_cutoffs = _align_panel_session_dates(factor, raw_dates, obs_mask=obs_mask)
        obs_sess_cutoffs = _intersect_observed_cutoffs(sess_rows, all_sess_cutoffs, obs_mask)
    else:
        sess_rows, all_sess_cutoffs, obs_sess_cutoffs = row_sessions, all_cutoffs, cutoffs
    multi_session_pending = pending_inferred_daily and len(obs_sess_cutoffs) >= _MIN_OBSERVED_CUTOFFS
    interior = cutoffs[:-1]
    direct_pool = not declarative_rebalance and _is_dynamic_pool_active(factor)
    shared = {}
    if not has_intraday_raw and get_active_batch_causal_gate_context() is not None:
        key = _panel_input_key(factor, raw)
        if key is not None:
            declared_cal = _panel_declared_calendar(factor)
            cal_days = _calendar_session_days(declared_cal, cutoffs[0], cutoffs[-1]) if declared_cal is not None else pd.DatetimeIndex([])
            cal_key = _timestamp_seq_digest(cal_days) if not cal_days.empty else None
            shared["panel_key"] = (key, _timestamp_seq_digest(row_sessions), _timestamp_seq_digest(cutoffs),
                                   direct_pool, pit_enabled, pit_factor_col, cal_key)
    period_cutoffs, pool_cutoffs = _panel_meta(shared, "boundaries", lambda: (
        _find_period_boundary_cutoffs(interior, cutoffs),
        _find_panel_dynamic_pool_boundary_cutoffs(factor, cutoffs) if direct_pool else [],
    ))
    trunc_cutoffs = _initial_truncations(
        interior, n_truncations, rng, priority=_build_truncation_priority(interior, primary=pool_cutoffs, period=period_cutoffs),
    )
    initial_last_raw_data = getattr(factor, "last_raw_data", None)
    min_rows = int(getattr(type(factor), "MIN_REQUIRED_ROWS", 0) or 0)
    pit_win = effective_pit_window(factor)
    full_anchor = (
        (all_sess_cutoffs[-1] if all_sess_cutoffs else None)
        if pending_inferred_daily
        else (all_cutoffs[-1] if all_cutoffs else None)
    )
    adj_full = (
        _panel_adjust(factor, raw, full_anchor, baseline=True, input_key=shared.get("panel_key"))
        if pit_enabled
        else None
    )
    adj_raw_dates = pd.to_datetime(adj_full["date"]) if adj_full is not None else None
    adj_dates = (
        (adj_raw_dates.map(dict(zip(raw_dates, row_sessions))) if is_daily_output else adj_raw_dates)
        if adj_raw_dates is not None
        else None
    )
    adj_sess_dates = (
        (adj_raw_dates.map(dict(zip(raw_dates, sess_rows))) if pending_inferred_daily else adj_dates)
        if adj_raw_dates is not None
        else None
    )
    return {
        **shared,
        "raw_dates": raw_dates,
        "pool_cutoffs": pool_cutoffs,
        "direct_pool": direct_pool,
        "is_daily_output": is_daily_output,
        "row_sessions": row_sessions,
        "cutoffs": cutoffs,
        "pending_inferred_daily": pending_inferred_daily,
        "sess_rows": sess_rows,
        "obs_sess_cutoffs": obs_sess_cutoffs,
        "multi_session_pending": multi_session_pending,
        "interior": interior,
        "period_cutoffs": period_cutoffs,
        "trunc_cutoffs": trunc_cutoffs,
        "initial_last_raw_data": initial_last_raw_data,
        "min_rows": min_rows,
        "pit_win": pit_win,
        "full_anchor": full_anchor,
        "adj_full": adj_full,
        "adj_dates": adj_dates,
        "adj_sess_dates": adj_sess_dates,
    }


def _eval_panel_trunc_at(
    factor: Any,
    raw: pd.DataFrame,
    ctx: dict[str, Any],
    tau: pd.Timestamp,
    *,
    pit_enabled: bool,
    sess_override: pd.Series | None = None,
    adj_sess_override: pd.Series | None = None,
    as_of_override: pd.Timestamp | None = None,
) -> tuple[int, pd.DataFrame]:
    if pit_enabled:
        adj_full = ctx["adj_full"]
        assert adj_full is not None
        s_adj = adj_sess_override if adj_sess_override is not None else ctx["adj_dates"]
        assert s_adj is not None
        sub = _clip_adj_sub(adj_full, s_adj, tau, as_of_override=as_of_override)
    else:
        s_raw = sess_override if sess_override is not None else ctx["row_sessions"]
        sub = raw.loc[s_raw.le(_ts_like_series(tau, s_raw))].copy()
    return len(sub), _eval_panel_prefix(factor, sub, tau) if ctx["direct_pool"] else _eval_panel_wide_raw(factor, sub)


def _run_panel_truncation_checks(
    factor: Any,
    raw: pd.DataFrame,
    ctx: dict[str, Any],
    *,
    pit_enabled: bool,
    n_truncations: int,
    rng: np.random.Generator,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> tuple[pd.DataFrame, tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None] | None]:
    # Evaluate a truncation before full_panel so monotonic state latches (CE-2) are caught;
    # for undeclared intraday inputs, keep normalized pit_as_of before inferring output freq (B2/B3/P-04).
    multi_session_pending = ctx["multi_session_pending"]
    pending_inferred_daily = ctx["pending_inferred_daily"]
    obs_sess_cutoffs = ctx["obs_sess_cutoffs"]
    sess_rows = ctx["sess_rows"]
    adj_sess_dates = ctx["adj_sess_dates"]
    full_anchor = ctx["full_anchor"]
    adj_full = ctx["adj_full"]
    min_rows = ctx["min_rows"]

    warmup_sessions = state["window"].warmup
    out_start, out_end = getattr(factor, "start_date", None), getattr(factor, "end_date", None)
    # Evaluate the earliest selected prefix before any longer input can populate a factor cache.
    candidates = obs_sess_cutoffs if multi_session_pending else ctx["trunc_cutoffs"]
    pre_tau = candidates[0] if candidates else None
    trunc_0 = (
        _eval_panel_trunc_at(
            factor, raw, ctx, pre_tau, pit_enabled=pit_enabled,
            sess_override=(sess_rows if multi_session_pending else None),
            adj_sess_override=(adj_sess_dates if multi_session_pending else None),
            as_of_override=(full_anchor if (pending_inferred_daily and not multi_session_pending) else None),
        )
        if pre_tau is not None
        else None
    )
    full_panel = _eval_panel_wide_raw(factor, adj_full if adj_full is not None else raw)

    inferred_daily_realigned = False
    if not full_panel.empty:
        out_dates = pd.to_datetime(full_panel.index)
        if ctx["is_daily_output"]:
            if not out_dates.equals(out_dates.normalize()):
                return full_panel, (
                    False, checks, [_format_ts(ts) for ts in ctx["trunc_cutoffs"]], [], None, 0,
                    "lookahead_truncation_mismatch", [], None,
                )
        elif pending_inferred_daily and out_dates.equals(out_dates.normalize()):
            if len(obs_sess_cutoffs) < _MIN_OBSERVED_CUTOFFS:
                return full_panel, _insufficient_observed_rejection()
            ctx["is_daily_output"] = True
            inferred_daily_realigned = True
            ctx["row_sessions"], ctx["cutoffs"] = sess_rows, obs_sess_cutoffs
            if adj_full is not None:
                ctx["adj_dates"] = adj_sess_dates
            ctx["interior"] = obs_sess_cutoffs[:-1]
            ctx["period_cutoffs"] = _find_period_boundary_cutoffs(ctx["interior"], ctx["cutoffs"])
            if ctx["direct_pool"]:
                ctx["pool_cutoffs"] = _find_panel_dynamic_pool_boundary_cutoffs(factor, obs_sess_cutoffs)
            ctx["trunc_cutoffs"] = _initial_truncations(
                ctx["interior"],
                n_truncations,
                rng,
                priority=_build_truncation_priority(ctx["interior"], primary=ctx["pool_cutoffs"], period=ctx["period_cutoffs"]),
            )

    if not full_panel.empty and ctx["interior"]:
        arr = _panel_to_float_array(full_panel)
        finite_rows = np.isfinite(arr).any(axis=1)
        if finite_rows.any():
            idx = pd.to_datetime(full_panel.index)
            valid_ts = set(idx[finite_rows].tolist())
            active_interior = [ts for ts in ctx["interior"] if _ts_like_index(ts, idx) in valid_ts]
            if pit_enabled and 0 < min_rows <= len(adj_full):
                earliest = ctx["adj_dates"].nsmallest(min_rows).max()
                active_interior = [ts for ts in active_interior if ts >= earliest]
            state["active_interior_count"] = len(active_interior)
            ctx["active_interior"] = active_interior
            output_active: list[pd.Timestamp] = []
            if warmup_sessions > 0 and active_interior and out_start is not None and out_end is not None:
                ts_tz = getattr(active_interior[0], "tzinfo", None)
                lo = pit_replay._tz_like(pd.Timestamp(out_start).normalize(), ts_tz)
                hi = pit_replay._tz_like(pd.Timestamp(out_end).normalize(), ts_tz)
                output_active = [ts for ts in active_interior if lo <= pd.Timestamp(ts).normalize() <= hi]
            ctx["trunc_cutoffs"] = _supplement_active_cutoffs(
                ctx["trunc_cutoffs"], active_interior, output_active, ctx["period_cutoffs"], n_truncations, rng,
                preserve_priority=ctx["pool_cutoffs"],
                pinned_cutoffs=() if multi_session_pending else _pin_comparable_prefix(pre_tau, active_interior),
            )
            out_key = tuple(_ts_key(ts) for ts in output_active) if output_active else None
            events = _panel_meta(ctx, "events", lambda: _sparse_events(
                raw, ctx["row_sessions"], ctx["interior"], _gate_pit_factor_column(factor),
                ctx["pool_cutoffs"], ctx["period_cutoffs"], active_interior,
                preferred=output_active,
                calendar=_panel_declared_calendar(factor),
            ), _ts_key(active_interior[0]) if active_interior else None, out_key)
            ctx["trunc_cutoffs"] = _cover_events(
                state, ctx["trunc_cutoffs"], events, output_active or active_interior,
                pinned=None if multi_session_pending else pre_tau,
            )
            if warmup_sessions > 0 and output_active:
                ctx["output_active_interior"] = output_active

    if ctx["direct_pool"] and not full_panel.empty:
        _run_panel_pool_probes(factor, adj_full if adj_full is not None else raw, full_panel, ctx,
                               state=state, checks=checks, rtol=rtol, atol=atol)

    if multi_session_pending and pre_tau is not None and trunc_0 is not None:
        raw_dates = ctx["raw_dates"]
        bound_ts = pre_tau if ctx["is_daily_output"] else raw_dates.loc[sess_rows.le(_ts_like_series(pre_tau, sess_rows))].max()
        tau_idx_0 = _ts_like_index(bound_ts, full_panel.index) if not full_panel.empty else bound_ts
        full_slice_0 = full_panel.loc[full_panel.index <= tau_idx_0] if not full_panel.empty else full_panel
        if not (
            (pit_enabled and trunc_0[1].empty and min_rows > 0 and adj_full is not None and trunc_0[0] < min_rows and len(adj_full) >= min_rows)
            or (pit_enabled and _is_target_only_omission_wide(full_panel, full_slice_0, trunc_0[1], bound_ts))
        ):
            _record_compare(
                state, _panel_prefix_columns(factor, full_slice_0, pre_tau) if ctx["direct_pool"] else full_slice_0, trunc_0[1],
                keys=None, cutoff=pre_tau, check_type="random_time_truncation",
                reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol,
            )
        else:
            state["truncation"][_format_ts(pre_tau)] = "insufficient_warmup" if trunc_0[1].empty else "missing_target"

    first = None if multi_session_pending else pre_tau
    for tau in _including_pre_eval(ctx["trunc_cutoffs"], first, replay=False):
        if multi_session_pending and inferred_daily_realigned and pre_tau is not None and tau == pre_tau:
            continue
        if tau == first and trunc_0 is not None:
            sub_len, sub_out = trunc_0
        else:
            sub_len, sub_out = _eval_panel_trunc_at(factor, raw, ctx, tau, pit_enabled=pit_enabled)
        if pit_enabled and sub_out.empty and min_rows > 0 and adj_full is not None and sub_len < min_rows and len(adj_full) >= min_rows:
            state["truncation"][_format_ts(tau)] = "insufficient_warmup"
            continue
        tau_idx = _ts_like_index(tau, full_panel.index) if not full_panel.empty else tau
        full_slice = full_panel.loc[full_panel.index <= tau_idx] if not full_panel.empty else full_panel
        if ctx["direct_pool"]:
            full_slice = _panel_prefix_columns(factor, full_slice, tau)
        if pit_enabled and _is_target_only_omission_wide(full_panel, full_slice, sub_out, tau):
            state["truncation"][_format_ts(tau)] = "missing_target"
            continue
        _record_compare(
            state, full_slice, sub_out,
            keys=None, cutoff=tau, check_type="random_time_truncation",
            reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol,
        )
    return full_panel, None


def _run_panel_prepared_chunk_parity(
    factor: Any,
    raw: pd.DataFrame,
    full_panel: pd.DataFrame,
    ctx: dict[str, Any],
    chunk_spec: tuple[Any, Any, str, int] | None,
    *,
    requested_chunk_size: int | None,
    pit_enabled: bool,
    pit_factor_col: str,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    unfiltered_raw, unfiltered_dates = raw, ctx["row_sessions"]
    has_dyn_pool = bool(getattr(factor, "use_dynamic_pool", False))
    need_refetch = (
        chunk_spec is not None
        and has_dyn_pool
        and getattr(factor, "dynamic_pool_mode", "factor") in ("raw", "both")
    )
    chunk_ctx: dict[str, Any] = {
        "chunk_steps": [],
        "unfiltered_raw": unfiltered_raw,
        "unfiltered_dates": unfiltered_dates,
        "has_dyn_pool": has_dyn_pool,
        "unf_full_panel": full_panel,
        "adj_unf_full": None,
        "adj_unf_dates": None,
    }
    if chunk_spec is None:
        return chunk_ctx

    is_daily_output = ctx["is_daily_output"]
    cutoffs = ctx["cutoffs"]
    full_anchor = ctx["full_anchor"] if ctx["full_anchor"] is not None else (cutoffs[-1] if cutoffs else None)
    initial_last_raw_data = ctx["initial_last_raw_data"]
    pit_win = ctx["pit_win"]

    checks.append("prepared_chunk_spec")
    if need_refetch:
        with _unfiltered_pool_state(factor):
            unfiltered_raw = _clip_gate_panel(factor, factor._get_raw_data_for_factor(), state["window"])
        unf_raw_dates = pd.to_datetime(unfiltered_raw["date"])
        unf_obs_mask = _observed_row_mask(unfiltered_raw, pit_factor_col=pit_factor_col)
        unfiltered_dates = (
            _align_panel_session_dates(factor, unf_raw_dates, obs_mask=unf_obs_mask)[0]
            if is_daily_output
            else unf_raw_dates
        )
    chunk_steps = _prepared_chunk_steps(factor, unfiltered_raw, requested_chunk_size=requested_chunk_size)
    chunk_ctx["chunk_steps"] = chunk_steps
    chunk_ctx["unfiltered_raw"] = unfiltered_raw
    chunk_ctx["unfiltered_dates"] = unfiltered_dates

    with _unfiltered_pool_state(factor):
        if has_dyn_pool:
            if pit_enabled:
                adj_unf_full = pit_replay.apply_pit_with_as_of(
                    factor._apply_pit_adjustment, unfiltered_raw.copy(), full_anchor,
                )
                adj_unf_raw_d = pd.to_datetime(adj_unf_full["date"])
                adj_unf_dates = (
                    adj_unf_raw_d.map(dict(zip(pd.to_datetime(unfiltered_raw["date"]), unfiltered_dates)))
                    if is_daily_output
                    else adj_unf_raw_d
                )
                unf_full_panel = _eval_panel_wide_raw(factor, adj_unf_full)
            else:
                adj_unf_full, adj_unf_dates = None, None
                unf_full_panel = _eval_panel_wide_raw(factor, unfiltered_raw.copy())
        else:
            adj_unf_full, adj_unf_dates = ctx["adj_full"], ctx["adj_dates"]
            unf_full_panel = full_panel

        chunk_ctx["unf_full_panel"] = unf_full_panel
        chunk_ctx["adj_unf_full"] = adj_unf_full
        chunk_ctx["adj_unf_dates"] = adj_unf_dates

        if state["reason"] is None:
            _check_prepared_chunk_parity(
                factor, unfiltered_raw.copy(), unf_full_panel, chunk_spec, steps=chunk_steps,
                apply_pit=pit_enabled, state=state,
                cutoff=full_anchor if full_anchor is not None else pd.Timestamp.utcnow(),
                check_type="prepared_chunk_spec", rtol=rtol, atol=atol,
                initial_last_raw_data=initial_last_raw_data,
                single_anchor_as_of=full_anchor,
            )
        if state["reason"] is None:
            for tau in ctx["trunc_cutoffs"]:
                unf_sub_raw = unfiltered_raw.loc[unfiltered_dates.le(_ts_like_series(tau, unfiltered_dates))].copy()
                if pit_enabled:
                    unf_expected = _eval_panel_wide_raw(
                        factor, pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, unf_sub_raw, tau),
                    )
                elif has_dyn_pool:
                    unf_expected = _eval_panel_wide_raw(factor, unf_sub_raw)
                else:
                    tau_idx = _ts_like_index(tau, full_panel.index) if not full_panel.empty else tau
                    unf_expected = full_panel.loc[full_panel.index <= tau_idx] if not full_panel.empty else full_panel
                _check_prepared_chunk_parity(
                    factor, unf_sub_raw, unf_expected, chunk_spec, steps=chunk_steps,
                    apply_pit=pit_enabled, state=state, cutoff=tau,
                    check_type="prepared_chunk_spec_truncation", rtol=rtol, atol=atol,
                    initial_last_raw_data=initial_last_raw_data,
                    single_anchor_as_of=tau,
                )
                if state["reason"] is not None:
                    break
        if state["reason"] is None and pit_enabled and pit_win is not None and full_anchor is not None:
            win_term = _slice_last_sessions_raw(unfiltered_raw, unfiltered_dates, pit_win)
            if len(win_term) < len(unfiltered_raw):
                term_expected = _eval_panel_wide_raw(
                    factor, pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, win_term.copy(), full_anchor),
                )
                _check_prepared_chunk_parity(
                    factor, win_term, term_expected, chunk_spec, steps=chunk_steps,
                    apply_pit=True, state=state, cutoff=full_anchor,
                    check_type="prepared_chunk_spec", rtol=rtol, atol=atol,
                    initial_last_raw_data=initial_last_raw_data,
                    single_anchor_as_of=full_anchor,
                )
    return chunk_ctx


def _run_panel_future_probe(
    factor: Any,
    raw: pd.DataFrame,
    full_panel: pd.DataFrame,
    ctx: dict[str, Any],
    chunk_ctx: dict[str, Any],
    chunk_spec: tuple[Any, Any, str, int] | None,
    *,
    pit_enabled: bool,
    pit_factor_col: str,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> pd.Timestamp | None:
    cutoffs = ctx["cutoffs"]
    interior, min_rows = ctx["interior"], ctx["min_rows"]
    active_probe_tau = _active_probe_tau(full_panel, None, interior) if len(cutoffs) >= 2 else None
    if state["reason"] is None and len(cutoffs) >= 2 and active_probe_tau is None:
        checks.append("future_factor_probe_skipped:no_active_interior")
        return active_probe_tau
    if not (state["reason"] is None and len(cutoffs) >= 2):
        return active_probe_tau

    probe_taus = [active_probe_tau]
    if state["reason"] is None and (out_active := ctx.get("output_active_interior")):
        out_tau = out_active[len(out_active) // 2]
        if out_tau != active_probe_tau:
            probe_taus.append(out_tau)
            ctx["extra_output_probe_tau"] = out_tau
    probe_src_p, probe_sess_p = (ctx["adj_full"], ctx["adj_dates"]) if pit_enabled else (raw, ctx["row_sessions"])
    assert probe_src_p is not None and probe_sess_p is not None

    def _future_base_slice(pt: pd.Timestamp) -> pd.DataFrame:
        sub_len, sub_out = _eval_panel_trunc_at(factor, raw, ctx, pt, pit_enabled=pit_enabled)
        adj_full = ctx["adj_full"]
        if (
            pit_enabled and sub_out.empty and min_rows > 0
            and adj_full is not None and sub_len < min_rows and len(adj_full) >= min_rows and not full_panel.empty
        ):
            sub_out = full_panel.loc[full_panel.index <= _ts_like_index(pt, full_panel.index)]
            if ctx["direct_pool"]:
                sub_out = _panel_prefix_columns(factor, sub_out, pt)
        return _wide_panel_to_long(sub_out, key_name="date")

    def _future_panel(mut: pd.DataFrame, pt: pd.Timestamp) -> pd.DataFrame:
        out = _eval_panel_prefix(factor, mut, pt) if ctx["direct_pool"] else _eval_panel_wide_raw(factor, mut)
        if not out.empty:
            dates = pd.to_datetime(out.index)
            out = out.loc[dates <= _ts_like_index(pt, dates)]
        return _wide_panel_to_long(out, key_name="date")

    for idx_pt, probe_tau in enumerate(probe_taus):
        if state["reason"] is not None:
            break
        assert probe_tau is not None
        _run_future_factor_probe(
            probe_src_p, probe_sess_p.gt(_ts_like_series(probe_tau, probe_sess_p)), pit_factor_col, probe_tau,
            keys=["date", "instrument_id"],
            eval_probe_fn=lambda mut, pt=probe_tau: _future_panel(mut, pt),
            base_slice_fn=lambda pt=probe_tau: _future_base_slice(pt),
            state=state, checks=(checks if idx_pt == 0 else []), rtol=rtol, atol=atol,
        )
    probe_tau = active_probe_tau

    if state["reason"] is None and chunk_spec is not None:
        src_chunk_in = (
            chunk_ctx["adj_unf_full"]
            if (pit_enabled and chunk_ctx["adj_unf_full"] is not None)
            else chunk_ctx["unfiltered_raw"]
        )
        src_chunk_dates = (
            chunk_ctx["adj_unf_dates"]
            if (pit_enabled and chunk_ctx["adj_unf_dates"] is not None)
            else chunk_ctx["unfiltered_dates"]
        )
        initial_last_raw_data = ctx["initial_last_raw_data"]
        full_anchor = ctx["full_anchor"] if ctx["full_anchor"] is not None else (cutoffs[-1] if cutoffs else None)

        def _chunk_future_step(step: int) -> None:
            def _eval_prep_mut(mut_raw: pd.DataFrame) -> pd.DataFrame:
                p = _eval_prepared_chunk_panel(
                    factor, mut_raw, chunk_spec, step=step, apply_pit=pit_enabled,
                    initial_last_raw_data=initial_last_raw_data,
                    single_anchor_as_of=full_anchor,
                )
                m = _wide_panel_to_long(p, key_name="date")
                return m.loc[m["date"].le(_ts_like_series(probe_tau, m["date"]))] if not m.empty else m

            base_chunk_in = (
                _clip_adj_sub(src_chunk_in, src_chunk_dates, probe_tau)
                if pit_enabled
                else src_chunk_in.loc[src_chunk_dates.le(_ts_like_series(probe_tau, src_chunk_dates))].copy()
            )
            _run_future_factor_probe(
                src_chunk_in, src_chunk_dates.gt(_ts_like_series(probe_tau, src_chunk_dates)), pit_factor_col, probe_tau,
                keys=["date", "instrument_id"],
                eval_probe_fn=_eval_prep_mut,
                base_slice_fn=lambda: _wide_panel_to_long(
                    _eval_prepared_chunk_panel(
                        factor, base_chunk_in, chunk_spec, step=step, apply_pit=pit_enabled,
                        initial_last_raw_data=initial_last_raw_data,
                        single_anchor_as_of=(probe_tau if pit_enabled else None),
                    ),
                    key_name="date",
                ),
                state=state, checks=[], rtol=rtol, atol=atol,
            )

        _run_chunk_steps(chunk_ctx["chunk_steps"], _chunk_future_step, state)
    return active_probe_tau


def _eval_pit_panel_point(
    factor: Any,
    raw: pd.DataFrame,
    src_df: pd.DataFrame,
    sess_series: pd.Series,
    d: pd.Timestamp,
    *,
    pit_win: int | None,
    direct_pit_cache: dict[pd.Timestamp, pd.DataFrame],
    direct_pool: bool = True,
) -> pd.DataFrame:
    mask = sess_series.le(_ts_like_series(d, sess_series)).to_numpy(dtype=bool)
    pos = np.flatnonzero(mask)
    sub = src_df.iloc[pos]
    if pit_win is not None:
        sub = _slice_last_sessions_raw(sub, sess_series.iloc[pos], pit_win)
    out = (
        _eval_panel_prefix(factor, sub, d, adjust=True)
        if direct_pool
        else _eval_panel_wide_raw(factor, _panel_adjust(factor, sub, d))
    )
    if src_df is raw:
        direct_pit_cache[d] = out
    return out


def _run_panel_scale_probes(
    factor: Any,
    raw: pd.DataFrame,
    full_panel: pd.DataFrame,
    ctx: dict[str, Any],
    chunk_ctx: dict[str, Any],
    chunk_spec: tuple[Any, Any, str, int] | None,
    *,
    active_probe_tau: pd.Timestamp | None,
    pit_enabled: bool,
    pit_factor_col: str,
    n_pit_samples: int,
    rng: np.random.Generator,
    direct_pit_cache: dict[pd.Timestamp, pd.DataFrame],
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp]]:
    row_sessions = ctx["row_sessions"]
    cutoffs = ctx["cutoffs"]
    interior = ctx["interior"]
    pit_win = ctx["pit_win"]
    initial_last_raw_data = ctx["initial_last_raw_data"]

    split_cutoffs = _panel_meta(ctx, "splits", lambda: _find_split_interior_dates(
        raw, row_sessions, interior, pit_factor_col,
    )) if pit_enabled else []
    if split_cutoffs and not full_panel.empty:
        active_set = set(pd.to_datetime(full_panel.index[np.isfinite(_panel_to_float_array(full_panel)).any(axis=1)]).tolist())
        active_splits = [d for d in split_cutoffs if _ts_like_index(d, full_panel.index) in active_set]
    else:
        active_splits = []
    pit_candidates = _select_cutoffs(interior, n_pit_samples, rng, priority=active_splits or split_cutoffs) if split_cutoffs else []
    pit_cutoffs: list[pd.Timestamp] = []

    if not (pit_enabled and state["reason"] is None and cutoffs):
        return pit_cutoffs, pit_candidates, split_cutoffs

    full_anchor = ctx["full_anchor"] if ctx["full_anchor"] is not None else cutoffs[-1]
    mutated_raw = _run_global_factor_scale_probe(
        raw, pit_factor_col, full_panel, keys=None, cutoff=full_anchor,
        eval_probe_fn=lambda mut: _eval_panel_wide_raw(
            factor, pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, mut.copy(), full_anchor),
        ),
        rng=rng, state=state, checks=checks, rtol=rtol, atol=atol,
    )
    pts = _build_interior_pit_pts(
        pit_candidates, ctx["period_cutoffs"], active_probe_tau, ctx["trunc_cutoffs"],
        n_pit_samples=n_pit_samples, active=ctx.get("active_interior", []),
    )
    if len(pts) < n_pit_samples:
        pts = list(dict.fromkeys([*pts, *interior[:n_pit_samples]]))[:n_pit_samples]
    if mutated_raw is not None and state["reason"] is None and len(cutoffs) >= 2:
        pit_cutoffs = _run_interior_global_scale_checks(
            pts, keys=None,
            eval_raw_fn=lambda d: _eval_pit_panel_point(
                factor, raw, raw, row_sessions, d, pit_win=pit_win,
                direct_pit_cache=direct_pit_cache, direct_pool=ctx["direct_pool"],
            ),
            eval_mut_fn=lambda d: _eval_pit_panel_point(
                factor, raw, mutated_raw, row_sessions, d, pit_win=pit_win,
                direct_pit_cache=direct_pit_cache, direct_pool=ctx["direct_pool"],
            ),
            state=state, rtol=rtol, atol=atol,
        )

    if state["reason"] is None and chunk_spec is not None:
        unfiltered_raw = chunk_ctx["unfiltered_raw"]
        unfiltered_dates = chunk_ctx["unfiltered_dates"]
        unf_full_panel = chunk_ctx["unf_full_panel"]
        with _unfiltered_pool_state(factor):
            unf_direct_cache: dict[pd.Timestamp, pd.DataFrame] = {} if chunk_ctx["has_dyn_pool"] else direct_pit_cache

            def _chunk_scale_step(step: int) -> None:
                mut_unf = _run_global_factor_scale_probe(
                    unfiltered_raw, pit_factor_col, unf_full_panel, keys=None, cutoff=full_anchor,
                    eval_probe_fn=lambda mut: _eval_prepared_chunk_panel(
                        factor, mut, chunk_spec, step=step, apply_pit=True,
                        initial_last_raw_data=initial_last_raw_data, single_anchor_as_of=full_anchor,
                    ),
                    rng=rng, state=state, checks=[], rtol=rtol, atol=atol,
                )
                if state["reason"] is None and len(cutoffs) >= 2:
                    def _eval_chunk_d(src: pd.DataFrame, d: pd.Timestamp) -> pd.DataFrame:
                        mask_u = unfiltered_dates.le(_ts_like_series(d, unfiltered_dates)).to_numpy(dtype=bool)
                        pos_u = np.flatnonzero(mask_u)
                        sub_u = _slice_last_sessions_raw(
                            src.iloc[pos_u].copy(), unfiltered_dates.iloc[pos_u], pit_win,
                        )
                        return _eval_prepared_chunk_panel(
                            factor, sub_u, chunk_spec, step=step, apply_pit=True,
                            initial_last_raw_data=initial_last_raw_data, single_anchor_as_of=d,
                        )

                    def _eval_chunk_raw_with_parity(d: pd.Timestamp) -> pd.DataFrame:
                        chunk_d = _eval_chunk_d(unfiltered_raw, d)
                        if d not in unf_direct_cache:
                            unf_direct_cache[d] = _eval_pit_panel_point(
                                factor, raw, unfiltered_raw, unfiltered_dates, d, pit_win=pit_win,
                                direct_pit_cache=direct_pit_cache, direct_pool=False,
                            )
                        _record_compare(
                            state, chunk_d, unf_direct_cache[d], keys=None, cutoff=d,
                            check_type="prepared_chunk_spec", reason="lookahead_prepared_chunk_spec_mismatch",
                            rtol=rtol, atol=atol,
                        )
                        return chunk_d

                    if mut_unf is not None:
                        _run_interior_global_scale_checks(
                            pts, keys=None,
                            eval_raw_fn=_eval_chunk_raw_with_parity,
                            eval_mut_fn=lambda d: _eval_chunk_d(mut_unf, d),
                            state=state, rtol=rtol, atol=atol,
                        )
                    elif pit_win is not None:
                        for d in pts[:2]:
                            _eval_chunk_raw_with_parity(d)
                            if state["reason"] is not None:
                                break

            _run_chunk_steps(chunk_ctx["chunk_steps"], _chunk_scale_step, state)

    return pit_cutoffs, pit_candidates, split_cutoffs


def _run_panel_bfill_nan_probe_step(
    factor: Any,
    raw: pd.DataFrame,
    full_panel: pd.DataFrame,
    ctx: dict[str, Any],
    chunk_ctx: dict[str, Any],
    chunk_spec: tuple[Any, Any, str, int] | None,
    *,
    active_probe_tau: pd.Timestamp | None,
    pit_enabled: bool,
    pit_factor_col: str,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> None:
    cutoffs = ctx["cutoffs"]
    is_daily_output = ctx["is_daily_output"]
    row_sessions = ctx["row_sessions"]
    initial_last_raw_data = ctx["initial_last_raw_data"]

    if state["reason"] is None and len(cutoffs) >= 2 and active_probe_tau is None:
        checks.append("bfill_nan_probe_skipped:no_active_interior")
        return
    if not (state["reason"] is None and len(cutoffs) >= 2):
        return

    probe_tau = active_probe_tau
    assert probe_tau is not None
    mask_arg = row_sessions if is_daily_output else None
    nan_taus = [probe_tau]
    if (extra_nan_tau := ctx.get("extra_output_probe_tau")) is not None and extra_nan_tau != probe_tau:
        nan_taus.append(extra_nan_tau)
    ran_any, last_skip, effective_nan_tau = False, None, None
    for nan_tau in nan_taus:
        passed, ran, diff, nan_cnt, samples, skip_reason = _run_panel_bfill_nan_probe(
            factor, raw, "date", nan_tau, rtol=rtol, atol=atol, apply_pit=pit_enabled, mask_dates=mask_arg,
        )
        if ran:
            ran_any = True
            if effective_nan_tau is None:
                effective_nan_tau = nan_tau
            state["diff"] = _merge_max_diff(state["diff"], diff)
            state["nan"] += nan_cnt
            if not passed:
                state["reason"] = "lookahead_bfill_nan_probe_mismatch"
                state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])
                break
        elif skip_reason and last_skip is None:
            last_skip = skip_reason
    if pit_enabled and not ran_any and last_skip == "bfill_nan_probe_skipped:min_required_rows" and state["reason"] is None:
        passed, ran_any, diff, nan_cnt, samples, skip_reason = _run_panel_bfill_min_rows_fallback(
            factor, raw, full_panel, ctx, set(nan_taus), mask_dates=mask_arg, rtol=rtol, atol=atol,
        )
        if ran_any:
            state["diff"] = _merge_max_diff(state["diff"], diff)
            state["nan"] += nan_cnt
            if not passed:
                state["reason"] = "lookahead_bfill_nan_probe_mismatch"
                state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])
        elif skip_reason:
            last_skip = skip_reason
    if ran_any:
        checks.append("bfill_nan_probe")
    elif last_skip:
        checks.append(last_skip)
        if last_skip in ("bfill_nan_probe_unverifiable:min_required_rows", "bfill_nan_probe_skipped:min_required_rows"):
            state["reason"] = "insufficient_observed_cutoffs"

    if state["reason"] is None and chunk_spec is not None:
        chunk_tau = effective_nan_tau if effective_nan_tau is not None else probe_tau
        unfiltered_raw = chunk_ctx["unfiltered_raw"]
        unfiltered_dates = chunk_ctx["unfiltered_dates"]
        num_cols = _nan_probe_columns(unfiltered_raw, pit_factor_col)
        target_mask = unfiltered_dates.eq(_ts_like_series(chunk_tau, unfiltered_dates))
        if num_cols and target_mask.any():
            probe_full = unfiltered_raw.copy(deep=False)
            for col in num_cols:
                probe_full[col] = probe_full[col].astype(float)
                probe_full.loc[target_mask, col] = np.nan
            full_anchor = ctx["full_anchor"] if ctx["full_anchor"] is not None else cutoffs[-1]
            if pit_enabled:
                probe_full_in = pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, probe_full.copy(), full_anchor)
                p_full_dates = pd.to_datetime(probe_full_in["date"])
                p_sess = (
                    p_full_dates.map(dict(zip(pd.to_datetime(unfiltered_raw["date"]), unfiltered_dates)))
                    if is_daily_output
                    else p_full_dates
                )
                probe_trunc_in = _clip_adj_sub(probe_full_in, p_sess, chunk_tau)
            else:
                probe_full_in = probe_full
                probe_trunc_in = probe_full.loc[unfiltered_dates.le(_ts_like_series(chunk_tau, unfiltered_dates))].copy()

            def _chunk_nan_step(step: int) -> None:
                p_full = _eval_prepared_chunk_panel(
                    factor, probe_full_in, chunk_spec, step=step, apply_pit=pit_enabled,
                    initial_last_raw_data=initial_last_raw_data,
                    single_anchor_as_of=(full_anchor if pit_enabled else None),
                )
                if not p_full.empty:
                    p_full = p_full.loc[p_full.index <= _ts_like_index(chunk_tau, p_full.index)]
                p_trunc = _eval_prepared_chunk_panel(
                    factor, probe_trunc_in, chunk_spec, step=step, apply_pit=pit_enabled,
                    initial_last_raw_data=initial_last_raw_data,
                    single_anchor_as_of=(chunk_tau if pit_enabled else None),
                )
                _record_compare(
                    state, p_full, p_trunc, keys=None, cutoff=chunk_tau,
                    check_type="bfill_nan_probe", reason="lookahead_prepared_chunk_spec_mismatch",
                    rtol=rtol, atol=atol,
                )

            _run_chunk_steps(chunk_ctx["chunk_steps"], _chunk_nan_step, state)
        if state["reason"] is None and not ran_any and last_skip is not None:
            state["reason"] = "unverifiable_prepared_chunk_spec"


def _run_panel_i7_probe(
    factor: Any,
    raw: pd.DataFrame,
    full_panel: pd.DataFrame,
    ctx: dict[str, Any],
    *,
    pit_cutoffs: list[pd.Timestamp],
    pit_candidates: list[pd.Timestamp],
    split_cutoffs: list[pd.Timestamp],
    pit_factor_col: str,
    n_pit_samples: int,
    direct_pit_cache: dict[pd.Timestamp, pd.DataFrame],
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> bool | None:
    row_sessions = ctx["row_sessions"]
    cutoffs = ctx["cutoffs"]
    pit_win = ctx["pit_win"]
    adj_full = ctx["adj_full"]
    adj_dates = ctx["adj_dates"]
    full_anchor = ctx["full_anchor"]
    min_rows = ctx["min_rows"]

    i7_panel_pts = _distinct_split_sample_cutoffs(
        raw, row_sessions, pit_cutoffs, pit_candidates, set(split_cutoffs), pit_factor_col, n_pit_samples,
    )
    full_win_cache: dict[pd.Timestamp, pd.DataFrame] = {}

    def _eval_full_anchor_window_point(d: pd.Timestamp) -> pd.DataFrame:
        if d in full_win_cache:
            return full_win_cache[d]
        assert adj_full is not None and adj_dates is not None and pit_win is not None
        d_pos = cutoffs.index(d) if d in cutoffs else sum(1 for ts in cutoffs if ts <= d) - 1
        if d_pos < pit_win:
            d_idx = _ts_like_index(d, full_panel.index) if not full_panel.empty else d
            out = full_panel.loc[full_panel.index <= d_idx] if not full_panel.empty else full_panel
        else:
            sub_le = _clip_adj_sub(adj_full, adj_dates, d, as_of_override=full_anchor)
            adj_mask = adj_dates.le(_ts_like_series(d, adj_dates)).to_numpy(dtype=bool)
            win_sub = _slice_last_sessions_raw(sub_le, adj_dates.iloc[np.flatnonzero(adj_mask)], pit_win)
            if hasattr(win_sub, "attrs"):
                win_sub.attrs = pit_replay._clip_coverage_attrs(
                    dict(getattr(win_sub, "attrs", {}) or {}), win_sub, full_anchor,
                )
            out = (
                _eval_panel_prefix(factor, win_sub, d)
                if ctx["direct_pool"]
                else _eval_panel_wide_raw(factor, win_sub)
            )
        full_win_cache[d] = out
        return out

    def _panel_pit_pair(d: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        out_d = direct_pit_cache.get(d)
        if out_d is None:
            out_d = _eval_pit_panel_point(
                factor, raw, raw, row_sessions, d, pit_win=pit_win,
                direct_pit_cache=direct_pit_cache, direct_pool=ctx["direct_pool"],
            )
        ref_panel = _eval_full_anchor_window_point(d) if pit_win is not None else full_panel
        d_out = _ts_like_index(d, out_d.index) if not out_d.empty else d
        d_ref = _ts_like_index(d, ref_panel.index) if not ref_panel.empty else d
        out_d_day = out_d.loc[out_d.index == d_out] if not out_d.empty else out_d
        ref_d_day = ref_panel.loc[ref_panel.index == d_ref] if not ref_panel.empty else ref_panel
        if out_d_day.empty and min_rows > 0 and len(raw.loc[row_sessions.le(_ts_like_series(d, row_sessions))]) < min_rows:
            return None
        if ctx["direct_pool"]:
            ref_d_day = _panel_prefix_columns(factor, ref_d_day, d)
        return out_d_day, ref_d_day

    def _panel_scaled_full(s_map: Mapping[Any, float]) -> pd.DataFrame | None:
        assert adj_full is not None
        scaled_adj, did_scale = _apply_i7_price_volume_scale(adj_full, s_map)
        return _eval_panel_wide_raw(factor, scaled_adj) if did_scale else None

    return _measure_price_scale_invariant(
        factor, pit_cutoffs=i7_panel_pts, scale_frames=(adj_full,),
        eval_pit_pair_fn=_panel_pit_pair, eval_full_scaled_fn=_panel_scaled_full,
        full_out=full_panel, state=state, checks=checks,
        cutoff_label=_format_ts(cutoffs[-1]) if cutoffs else "", rtol=rtol, atol=atol, wide=True,
    )


def _run_panel_rebalance_pool_probe(
    factor: Any,
    rebal_spec: dict[str, Any],
    *,
    pit_factor_col: str,
    n_truncations: int,
    rng: np.random.Generator,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> None:
    """Verify causality of the actual declarative rebalance-pool replay path."""
    inst_dict = getattr(factor, "__dict__", {})
    had_own_raw = "_get_raw_data_for_factor" in inst_dict
    orig_own_raw = inst_dict.get("_get_raw_data_for_factor")
    orig_raw_fn = factor._get_raw_data_for_factor
    orig_end_date = factor.end_date
    has_factor_end = hasattr(factor, "_factor_end_date")
    orig_factor_end = getattr(factor, "_factor_end_date", None)
    try:
        full_rebal = execution._get_factor_values_by_rebalance_pool(factor, FactorBase, **rebal_spec)
        if full_rebal.empty:
            checks.append("rebalance_pool_replay_insufficient_cutoffs")
            state["reason"] = "insufficient_observed_cutoffs"
            return
        rebalance_only = bool(rebal_spec.get("rebalance_only", True))
        rebal_dates = pd.DatetimeIndex(sorted(pd.to_datetime(full_rebal.index).normalize().unique()))
        result_start = pd.to_datetime(getattr(factor, "_factor_start_date", factor.start_date)).normalize()
        result_end = pd.to_datetime(getattr(factor, "_factor_end_date", orig_end_date)).normalize()
        pools = getattr(factor, "stock_pools_by_period", None) or {}
        def _slice_rebal(df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> pd.DataFrame:
            if df.empty:
                return df
            idx_ts = _ts_like_index(cutoff_ts, df.index)
            return df.loc[df.index < idx_ts] if rebalance_only else df.loc[df.index <= idx_ts]

        if rebalance_only:
            pool_key_end = pd.to_datetime(orig_end_date).normalize()
            by_date: dict[pd.Timestamp, set[str]] = {}
            for rk in sorted(pools):
                rts = pd.to_datetime(rk, errors="coerce")
                pool_stocks = [code for code in (pools.get(rk) or []) if code]
                if pd.notna(rts) and pool_stocks:
                    rts = rts.normalize()
                    if result_start < rts <= pool_key_end:
                        by_date[rts] = set(pool_stocks)
            decision_dates = sorted(by_date)
            raw_probe = orig_raw_fn()
            raw_dates = (
                pd.DatetimeIndex(sorted(pd.to_datetime(raw_probe["date"], errors="coerce").dropna().dt.normalize().unique()))
                if raw_probe is not None and not raw_probe.empty and "date" in raw_probe.columns
                else rebal_dates
            )
            # Collapse decisions sharing the same T-1 bar so prefix slices match full_rebal deduplication.
            effective_decisions: list[pd.Timestamp] = []
            last_prior_bar: pd.Timestamp | None = None
            for d in decision_dates:
                pos = int(raw_dates.searchsorted(d, side="left"))
                prior_bar = raw_dates[pos - 1] if pos > 0 else None
                if effective_decisions and prior_bar == last_prior_bar:
                    effective_decisions[-1] = d
                else:
                    effective_decisions.append(d)
                    last_prior_bar = prior_bar
            if len(effective_decisions) >= 2:
                prior_change = [
                    effective_decisions[i - 1] for i in range(1, len(effective_decisions))
                    if by_date[effective_decisions[i]] != by_date[effective_decisions[i - 1]]
                ]
                candidate_cutoffs = effective_decisions[:-1]
            else:
                prior_change = []
                candidate_cutoffs = effective_decisions
            observed_set = {c for c in candidate_cutoffs if not _slice_rebal(full_rebal, c).empty}
            first_observed = next(
                (p for p in prior_change if p in observed_set),
                next((c for c in candidate_cutoffs if c in observed_set), None),
            )
            priority_cutoffs = _build_truncation_priority(
                candidate_cutoffs,
                primary=([first_observed] if first_observed is not None else ()),
                secondary=prior_change,
            )
            cutoffs = _select_cutoffs(
                candidate_cutoffs,
                n_truncations,
                rng,
                priority=priority_cutoffs,
            )
        else:
            priority: list[pd.Timestamp] = []
            for rk in sorted(pools):
                rts = pd.to_datetime(rk, errors="coerce")
                if pd.notna(rts):
                    rts = rts.normalize()
                    if result_start < rts <= result_end:
                        pre = max((d for d in rebal_dates if d < rts), default=None)
                        if pre is not None and pre not in priority:
                            priority.append(pre)
            if len(rebal_dates) >= 2:
                rebal_interior = list(rebal_dates[:-1])
                rebal_priority = [p for p in priority if p < rebal_dates[-1]]
                cutoffs = _select_cutoffs(
                    rebal_interior,
                    n_truncations,
                    rng,
                    priority=_build_truncation_priority(
                        rebal_interior, primary=rebal_priority[:1], secondary=rebal_priority[1:],
                    ),
                )
            else:
                cutoffs = [p for p in priority if p < result_end][:1]
        if not cutoffs:
            checks.append("rebalance_pool_replay_insufficient_cutoffs")
            state["reason"] = "insufficient_observed_cutoffs"
            return

        replay_comparisons = 0
        for tau in cutoffs:
            tau_str = tau.strftime("%Y-%m-%d")
            factor.end_date = tau_str
            if has_factor_end:
                factor._factor_end_date = tau_str

            def _clipped_raw(orig=orig_raw_fn, cutoff_ts=tau):
                df = orig()
                if df is None or df.empty or "date" not in df.columns:
                    return df
                dates_s = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
                bound = _ts_like_series(cutoff_ts, dates_s)
                return df.loc[dates_s.lt(bound) if rebalance_only else dates_s.le(bound)].copy()

            factor._get_raw_data_for_factor = _clipped_raw
            trunc_rebal = execution._get_factor_values_by_rebalance_pool(factor, FactorBase, **rebal_spec)
            exp_slice = _slice_rebal(full_rebal, tau)
            _record_compare(
                state, exp_slice, trunc_rebal,
                keys=None, cutoff=tau, check_type="rebalance_pool_truncation",
                reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol,
            )
            if not (exp_slice.empty and trunc_rebal.empty):
                replay_comparisons += 1
            if state["reason"] is not None:
                if replay_comparisons > 0:
                    checks.extend(["rebalance_pool_replay", f"rebalance_pool_replay_comparisons:{replay_comparisons}"])
                return

        factor.end_date = orig_end_date
        if has_factor_end:
            factor._factor_end_date = orig_factor_end
        probe_cutoffs = [c for c in cutoffs if not _slice_rebal(full_rebal, c).empty] or cutoffs
        probe_tau = probe_cutoffs[len(probe_cutoffs) // 2]

        def _mutated_raw(orig=orig_raw_fn, cutoff_ts=probe_tau, pf_col=pit_factor_col):
            df = orig()
            if df is None or df.empty or "date" not in df.columns:
                return df
            out = df.copy()
            dates_s = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
            bound = _ts_like_series(cutoff_ts, dates_s)
            fut_mask = dates_s.ge(bound) if rebalance_only else dates_s.gt(bound)
            if fut_mask.any():
                for col in _nan_probe_columns(out, pf_col):
                    out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
                    out.loc[fut_mask, col] = 1e6
            return out

        factor._get_raw_data_for_factor = _mutated_raw
        mut_rebal = execution._get_factor_values_by_rebalance_pool(factor, FactorBase, **rebal_spec)
        exp_fut = _slice_rebal(full_rebal, probe_tau)
        act_fut = _slice_rebal(mut_rebal, probe_tau)
        _record_compare(
            state, exp_fut, act_fut,
            keys=None, cutoff=probe_tau, check_type="rebalance_pool_future_probe",
            reason="lookahead_future_factor_probe_mismatch", rtol=rtol, atol=atol,
        )
        if not (exp_fut.empty and act_fut.empty):
            replay_comparisons += 1
        if replay_comparisons <= 0:
            if state["reason"] is None:
                checks.append("rebalance_pool_replay_insufficient_cutoffs")
                state["reason"] = "insufficient_observed_cutoffs"
            return
        checks.extend(["rebalance_pool_replay", f"rebalance_pool_replay_comparisons:{replay_comparisons}"])
    finally:
        factor.end_date = orig_end_date
        if has_factor_end:
            factor._factor_end_date = orig_factor_end
        if had_own_raw:
            factor._get_raw_data_for_factor = orig_own_raw
        elif isinstance(inst_dict, dict):
            inst_dict.pop("_get_raw_data_for_factor", None)


def _clip_gate_panel(factor: Any, raw: pd.DataFrame, window: _GateWindow) -> pd.DataFrame:
    # Custom readers can return a superset even with start_date set.
    if not window.target:
        return raw
    _, days = _panel_session_days(factor, pd.to_datetime(raw["date"]))
    keep = days.between(window.start, window.end)
    if keep.all():
        return raw
    clipped = raw.loc[keep].copy()
    clipped.attrs = pit_replay._clip_coverage_attrs(dict(raw.attrs), clipped, pd.Timestamp(window.end))
    return clipped


def _verify_panel_route_factor(
    factor: Any,
    chunk_spec: tuple[Any, Any, str, int] | None,
    *,
    state: dict[str, Any],
    rebal_spec: dict[str, Any] | None = None,
    n_truncations: int,
    n_pit_samples: int,
    rng: np.random.Generator,
    pit_enabled: bool,
    pit_factor_col: str,
    rtol: float,
    atol: float,
    requested_chunk_size: int | None,
    prepared_chunk_state_out: dict[str, Any] | None,
    price_adjusted_attr: str,
) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None]:
    raw = factor._get_raw_data_for_factor()
    if (getattr(raw, "attrs", None) or {}).get(price_adjusted_attr):
        return False, ["unverifiable_adjusted_raw"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", [], None
    if raw is None or raw.empty:
        return _insufficient_observed_rejection()

    window = state["window"]
    raw = _clip_gate_panel(factor, raw, window)
    if raw.empty:
        return _insufficient_observed_rejection()
    state["panel_has_pit_column"] = pit_factor_col in raw.columns
    # Declarative rebalance executes on separate period inputs. Its own replay
    # below checks the actual sections and must retain its original RNG sequence.
    ctx = _prepare_panel_verification_context(
        factor, raw, declarative_rebalance=rebal_spec is not None,
        target=window.target, n_truncations=n_truncations, rng=rng, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
    )
    if len(ctx["cutoffs"]) < _MIN_OBSERVED_CUTOFFS:
        return _insufficient_observed_rejection()
    checks = ["random_time_truncation"]

    full_panel, early = _run_panel_truncation_checks(
        factor, raw, ctx, pit_enabled=pit_enabled, n_truncations=n_truncations,
        rng=rng, state=state, checks=checks, rtol=rtol, atol=atol,
    )
    if early is not None:
        return early

    state["finite"] = _has_finite_obs(full_panel, wide=True)
    chunk_ctx = _run_panel_prepared_chunk_parity(
        factor, raw, full_panel, ctx, chunk_spec,
        requested_chunk_size=requested_chunk_size, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
        state=state, checks=checks, rtol=rtol, atol=atol,
    )
    active_probe_tau = _run_panel_future_probe(
        factor, raw, full_panel, ctx, chunk_ctx, chunk_spec,
        pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
        state=state, checks=checks, rtol=rtol, atol=atol,
    )
    direct_pit_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    pit_cutoffs, pit_candidates, split_cutoffs = _run_panel_scale_probes(
        factor, raw, full_panel, ctx, chunk_ctx, chunk_spec,
        active_probe_tau=active_probe_tau, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
        n_pit_samples=n_pit_samples, rng=rng, direct_pit_cache=direct_pit_cache,
        state=state, checks=checks, rtol=rtol, atol=atol,
    )
    _run_panel_bfill_nan_probe_step(
        factor, raw, full_panel, ctx, chunk_ctx, chunk_spec,
        active_probe_tau=active_probe_tau, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
        state=state, checks=checks, rtol=rtol, atol=atol,
    )
    price_scale_invariant: bool | None = None
    if pit_enabled and state["reason"] is None:
        price_scale_invariant = _run_panel_i7_probe(
            factor, raw, full_panel, ctx,
            pit_cutoffs=pit_cutoffs, pit_candidates=pit_candidates, split_cutoffs=split_cutoffs,
            pit_factor_col=pit_factor_col, n_pit_samples=n_pit_samples,
            direct_pit_cache=direct_pit_cache, state=state, checks=checks, rtol=rtol, atol=atol,
        )

    if rebal_spec is not None:
        checks.append("rebalance_pool_spec")
        if (
            state["reason"] is None
            and getattr(factor, "use_dynamic_pool", False)
            and getattr(factor, "stock_pools_by_period", None)
        ):
            _run_panel_rebalance_pool_probe(
                factor, rebal_spec, pit_factor_col=pit_factor_col,
                n_truncations=n_truncations, rng=rng, state=state, checks=checks, rtol=rtol, atol=atol,
            )
    if state["reason"] is None and chunk_spec is not None and prepared_chunk_state_out is not None:
        prepared_chunk_state_out["sizes"].update(chunk_ctx["chunk_steps"])

    return (
        state["reason"] is None,
        checks,
        [_format_ts(ts) for ts in ctx["trunc_cutoffs"]],
        [_format_ts(ts) for ts in pit_cutoffs],
        state["diff"],
        state["nan"],
        state["reason"],
        state["samples"],
        price_scale_invariant,
    )


def _verify_panel_or_dynamic_bar_factor(
    factor: Any, *, state: dict[str, Any], bar_grid: bool, n_truncations: int, n_pit_samples: int = 5, seed: int, rtol: float, atol: float,
    requested_chunk_size: int | None = None,
    prepared_chunk_state_out: dict[str, Any] | None = None,
) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None]:
    """Random time-truncation consistency check for panel routes and dynamic-PIT Bar grids."""
    from utils.contracts.factor_bridge import bar_factor_frame
    from utils.price_adjustment import PRICE_ADJUSTED_ATTR

    if (precheck_err := _panel_or_dynamic_bar_precheck(factor, bar_grid=bar_grid)) is not None:
        return False, [precheck_err], [], [], None, 0, precheck_err, [], None

    spec_ok, chunk_spec = _extract_prepared_stock_chunk_spec(factor)
    if not spec_ok or (bar_grid and chunk_spec is not None):
        return False, ["unverifiable_prepared_chunk_spec"], [], [], None, 0, "unverifiable_prepared_chunk_spec", [], None
    rebal_ok, rebal_spec = _extract_rebalance_pool_spec(factor)
    if not rebal_ok or (bar_grid and rebal_spec is not None):
        return (
            False,
            ["unverifiable_invalid_rebalance_pool_spec"],
            [],
            [],
            None,
            0,
            "unverifiable_invalid_rebalance_pool_spec",
            [],
            None,
        )
    if chunk_spec is not None and prepared_chunk_state_out is not None:
        prepared_chunk_state_out["present"] = True

    rng = np.random.default_rng(seed)
    pit_enabled = _effective_pit_enabled(factor)
    pit_factor_col = _gate_pit_factor_column(factor)

    if bar_grid:
        return _verify_dynamic_bar_grid_factor(
            factor, state=state, n_truncations=n_truncations, n_pit_samples=n_pit_samples, rng=rng,
            pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, rtol=rtol, atol=atol,
            bar_factor_frame=bar_factor_frame, price_adjusted_attr=PRICE_ADJUSTED_ATTR,
        )
    return _verify_panel_route_factor(
        factor, chunk_spec, state=state, rebal_spec=rebal_spec, n_truncations=n_truncations, n_pit_samples=n_pit_samples, rng=rng,
        pit_enabled=pit_enabled, pit_factor_col=pit_factor_col, rtol=rtol, atol=atol,
        requested_chunk_size=requested_chunk_size, prepared_chunk_state_out=prepared_chunk_state_out,
        price_adjusted_attr=PRICE_ADJUSTED_ATTR,
    )


def _validate_causal_gate_args(
    *, on_failure: str, n_truncations: int, n_pit_samples: int, rtol: float, atol: float,
) -> None:
    if on_failure not in ("reject", "fallback"):
        raise ValueError(f"on_failure must be 'reject' or 'fallback', got {on_failure!r}")
    if n_truncations < 1 or n_pit_samples < 1:
        raise ValueError("n_truncations and n_pit_samples must be >= 1")
    if not math.isfinite(rtol) or rtol < 0 or not math.isfinite(atol) or atol < 0:
        raise ValueError("rtol and atol must be finite and >= 0")


def _apply_causal_gate_to_factor(
    factor: Any,
    result: CausalGateResult,
    *,
    gate_passed: bool | None,
    apply_to_factor: bool,
    on_failure: str,
    has_pit_fallback: bool,
    gate_scope: Mapping[str, Any] | None = None,
    unfiltered_union_verified: bool | None = None,
    intraday_streaming_verified: Mapping[str, Any] | None = None,
) -> CausalGateResult:
    if apply_to_factor:
        if gate_passed is None:
            for attr in (
                "_causal_gate_passed",
                "_causal_gate_price_scale_invariant",
                "_causal_gate_scope",
                "_causal_gate_unfiltered_union_verified",
                "_causal_gate_intraday_streaming",
                "_verified_prepared_chunk_sizes",
            ):
                getattr(factor, "__dict__", {}).pop(attr, None)
                if getattr(factor, attr, None) is not None:
                    setattr(factor, attr, None)
        else:
            factor._causal_gate_passed = gate_passed
            factor._causal_gate_price_scale_invariant = result.price_scale_invariant
            if gate_passed is True:
                scope = dict(gate_scope) if gate_scope is not None else slot_execution_mode.build_causal_gate_scope(factor)
                if scope is not None:
                    factor._causal_gate_scope = scope
                else:
                    getattr(factor, "__dict__", {}).pop("_causal_gate_scope", None)
                if unfiltered_union_verified is not None:
                    factor._causal_gate_unfiltered_union_verified = bool(unfiltered_union_verified)
                else:
                    getattr(factor, "__dict__", {}).pop("_causal_gate_unfiltered_union_verified", None)
                if (valid_proof := intraday_streaming.validate_intraday_streaming_proof(intraday_streaming_verified)) is not None:
                    factor._causal_gate_intraday_streaming = valid_proof
                else:
                    getattr(factor, "__dict__", {}).pop("_causal_gate_intraday_streaming", None)
                    if getattr(factor, "_causal_gate_intraday_streaming", None) is not None:
                        setattr(factor, "_causal_gate_intraday_streaming", None)
            else:
                for attr in ("_causal_gate_scope", "_causal_gate_unfiltered_union_verified", "_causal_gate_intraday_streaming"):
                    getattr(factor, "__dict__", {}).pop(attr, None)
                    if getattr(factor, attr, None) is not None:
                        setattr(factor, attr, None)
        factor._causal_gate_report = result.to_dict()
        if gate_passed is False and on_failure == "fallback" and has_pit_fallback and result.resolved_mode != "rejected":
            factor.slot_execution_mode = "pit_replay"
    return result


def _cache_evidence(factor: Any, directory: str | Path | None, use_cache: bool, *,
                    enabled: bool = False, hit: bool = False) -> dict[str, Any]:
    gate_dir = str(Path(directory).resolve()) if directory else None
    factor_dir = getattr(factor, "cache_dir", None)
    paths = (
        {"name": "causal_gate", "path": gate_dir, "cache_enabled": enabled, "cache_hit": hit},
        {"name": "factor", "path": str(Path(factor_dir).resolve()) if factor_dir else None,
         "cache_enabled": False, "cache_hit": False},
    )
    return dict(use_cache=use_cache, cache_hit=hit, resolved_cache_dir=gate_dir, effective_cache_paths=paths)


def _build_short_circuit_gate_result(
    *,
    diagnostics: dict[str, Any],
    factor_name: str,
    factor_class: str,
    requested_mode: str,
    candidate_mode: str,
    seed: int,
    started: float,
    ok: bool,
    causal_passed: bool | None,
    status: str,
    fast_path_requested: bool,
    resolved_mode: str,
    resolved_reason: str,
    historical_revision: bool,
    historical_revision_reason: str,
    checks_performed: tuple[str, ...] = (),
    failure_reason: str | None = None,
) -> CausalGateResult:
    return CausalGateResult(
        **diagnostics,
        schema_version=CAUSAL_GATE_SCHEMA_VERSION,
        ok=ok,
        causal_passed=causal_passed,
        status=status,
        factor_name=factor_name,
        factor_class=factor_class,
        fast_path_requested=fast_path_requested,
        fast_path_allowed=False,
        requested_mode=requested_mode,
        candidate_mode=candidate_mode,
        resolved_mode=resolved_mode,
        resolved_reason=resolved_reason,
        historical_revision=historical_revision,
        historical_revision_reason=historical_revision_reason,
        checks_performed=checks_performed,
        seed=seed,
        truncation_cutoffs=(),
        pit_sample_cutoffs=(),
        max_abs_diff=None,
        nan_mismatch_count=0,
        failure_reason=failure_reason,
        mismatched_samples=(),
        elapsed_sec=time.perf_counter() - started,
    )


def _resolve_causal_gate_short_circuit(
    factor: Any,
    *,
    diagnostics: dict[str, Any],
    factor_name: str,
    factor_class: str,
    requested: str,
    candidate_mode: str,
    fp_requested: bool,
    req_reason: str,
    has_pit_fallback: bool,
    uses_adj_pricing: bool,
    has_rev: bool,
    rev_reason: str,
    seed: int,
    started: float,
    apply_to_factor: bool,
    on_failure: str,
) -> tuple[CausalGateResult | None, str]:
    common = {
        "diagnostics": diagnostics,
        "factor_name": factor_name,
        "factor_class": factor_class,
        "requested_mode": requested,
        "historical_revision_reason": rev_reason,
        "seed": seed,
        "started": started,
    }
    if not has_pit_fallback:
        if requested == "pit_replay":
            res = _build_short_circuit_gate_result(
                **common, candidate_mode="pit_replay", ok=False, causal_passed=False,
                status="failed_rejected", fast_path_requested=False, resolved_mode="rejected",
                resolved_reason="rejected_no_pit_replay:pit_replay_unsupported_on_panel",
                historical_revision=False, failure_reason="pit_replay_unsupported_on_panel",
            )
            return _apply_causal_gate_to_factor(
                factor, res, gate_passed=False, apply_to_factor=apply_to_factor,
                on_failure=on_failure, has_pit_fallback=has_pit_fallback,
            ), candidate_mode
        if getattr(factor, "CAUSAL_VECTORIZED", None) is False:
            res = _build_short_circuit_gate_result(
                **common, candidate_mode="vectorized", ok=False, causal_passed=False,
                status="failed_rejected", fast_path_requested=False, resolved_mode="rejected",
                resolved_reason="rejected_no_pit_replay:non_causal_factor",
                historical_revision=False, failure_reason="non_causal_factor",
            )
            return _apply_causal_gate_to_factor(
                factor, res, gate_passed=False, apply_to_factor=apply_to_factor,
                on_failure=on_failure, has_pit_fallback=has_pit_fallback,
            ), candidate_mode
        # Panel routes without clock-driven pit_replay fallback must verify vectorized execution.
        return None, "vectorized"
    if requested == "pit_replay":
        res = _build_short_circuit_gate_result(
            **common, candidate_mode="pit_replay", ok=True, causal_passed=None,
            status="skipped_pit_replay", fast_path_requested=False, resolved_mode="pit_replay",
            resolved_reason="explicit_pit_replay", historical_revision=has_rev,
        )
        return _apply_causal_gate_to_factor(
            factor, res, gate_passed=None, apply_to_factor=apply_to_factor,
            on_failure=on_failure, has_pit_fallback=has_pit_fallback,
        ), candidate_mode
    if has_rev and not uses_adj_pricing:
        res = _build_short_circuit_gate_result(
            **common, candidate_mode=candidate_mode, ok=True, causal_passed=None,
            status="blocked_historical_revision", fast_path_requested=fp_requested,
            resolved_mode="pit_replay", resolved_reason=f"fallback_pit_replay:{rev_reason}",
            historical_revision=True, checks_performed=("slot_historical_revision_check",),
        )
        return _apply_causal_gate_to_factor(
            factor, res, gate_passed=None, apply_to_factor=apply_to_factor,
            on_failure=on_failure, has_pit_fallback=has_pit_fallback,
        ), candidate_mode
    if not fp_requested and (not uses_adj_pricing or getattr(factor, "CAUSAL_VECTORIZED", None) is False):
        res = _build_short_circuit_gate_result(
            **common, candidate_mode="pit_replay", ok=True, causal_passed=None,
            status="skipped_not_requested", fast_path_requested=False, resolved_mode="pit_replay",
            resolved_reason=req_reason, historical_revision=has_rev,
        )
        return _apply_causal_gate_to_factor(
            factor, res, gate_passed=None, apply_to_factor=apply_to_factor,
            on_failure=on_failure, has_pit_fallback=has_pit_fallback,
        ), candidate_mode
    return None, candidate_mode


def _try_load_cached_causal_gate(
    factor: Any,
    *,
    resolved_cache_dir: Any,
    gate_cache_key: str | None,
    windows: Sequence[_GateWindow],
    requested_years: float | str,
    bar_grid: bool,
    started: float,
    apply_to_factor: bool,
    on_failure: str,
    has_pit_fallback: bool,
    guard_state: Any | None = None,
) -> CausalGateResult | None:
    if gate_cache_key is None:
        return None
    prep_fn = getattr(factor, "_get_prepared_stock_chunk_spec", None)
    has_prep_spec = False
    if not bar_grid and callable(prep_fn):
        with forbidden_factor_db_read(factor):
            has_prep_spec = prep_fn() is not None
    if guard_state is not None and guard_state.tripped:
        raise SideChannelDbReadError("unverifiable_side_channel_db_read")
    expected_scope = slot_execution_mode.build_causal_gate_scope(factor)
    if guard_state is not None and guard_state.tripped:
        raise SideChannelDbReadError("unverifiable_side_channel_db_read")
    hit = load_causal_gate_cache(
        resolved_cache_dir, gate_cache_key, validate_evidence_fn=validate_causal_gate_evidence,
        result_cls=CausalGateResult, started=started, require_prepared_chunks=has_prep_spec,
        expected_scope=expected_scope,
    )
    if guard_state is not None and guard_state.tripped:
        raise SideChannelDbReadError("unverifiable_side_channel_db_read")
    if hit is None:
        return None
    cached_result, cached_chunk_sizes, cached_scope, cached_unfiltered_union, cached_intraday_streaming = hit
    if cached_result.gate_window_years != requested_years or not any(
        (w.years, w.start, w.end, w.warmup) == (
            cached_result.effective_gate_window_years, cached_result.effective_gate_start_date,
            cached_result.effective_gate_end_date, cached_result.gate_warmup_sessions)
        for w in windows
    ):
        return None
    if cached_result.causal_passed is True and cached_scope is not None:
        scope_ok, _ = slot_execution_mode.causal_gate_scope_matches(factor, stored_scope=cached_scope)
        if not scope_ok:
            return None
    cached_result = replace(cached_result, **_cache_evidence(factor, resolved_cache_dir, True, enabled=True, hit=True))
    if apply_to_factor:
        if cached_result.causal_passed and cached_chunk_sizes is not None:
            factor._verified_prepared_chunk_sizes = frozenset(cached_chunk_sizes)
        else:
            getattr(factor, "__dict__", {}).pop("_verified_prepared_chunk_sizes", None)
    return _apply_causal_gate_to_factor(
        factor, cached_result, gate_passed=cached_result.causal_passed,
        apply_to_factor=apply_to_factor, on_failure=on_failure, has_pit_fallback=has_pit_fallback,
        gate_scope=cached_scope, unfiltered_union_verified=cached_unfiltered_union,
        intraday_streaming_verified=cached_intraday_streaming,
    )


def _execute_causal_gate_verification(
    factor: Any,
    *,
    state: dict[str, Any],
    use_cache: bool,
    precheck_err: str | None,
    is_panel_or_dyn_bar: bool,
    bar_grid: bool,
    candidate_mode: str,
    n_truncations: int,
    n_pit_samples: int,
    seed: int,
    rtol: float,
    atol: float,
    chunk_size: int | None,
    prepared_chunk_state: dict[str, Any],
    guard_state: Any | None = None,
) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None]:
    if precheck_err is not None:
        return False, [precheck_err], [], [], None, 0, precheck_err, [], None
    saved = _snapshot_factor_state(factor)
    adapter = getattr(factor, "_duckdb_adapter", None)
    if adapter is None:
        adapter = getattr(getattr(getattr(factor, "slot", None), "bar_feed", None), "adapter", None)
    adapter_cache = getattr(adapter, "use_cache", None)
    try:
        _apply_gate_window(factor, state["window"])
        # Only the gate evidence may be reused. Probes must recompute factor values.
        factor.cache_dir = None
        if not use_cache:
            factor.use_duckdb_cache = False
            factor._batch_shared_data = None
            if adapter_cache is not None:
                adapter.use_cache = False
        with (
            slot_execution_mode._causal_probe_context(factor),
            _guard_side_channel_db_reads(factor, guard_state),
            _guard_contract_attrs(factor),
        ):
            if is_panel_or_dyn_bar:
                res = _verify_panel_or_dynamic_bar_factor(
                    factor, state=state,
                    bar_grid=bar_grid,
                    n_truncations=n_truncations,
                    n_pit_samples=n_pit_samples,
                    seed=seed,
                    rtol=rtol,
                    atol=atol,
                    requested_chunk_size=chunk_size,
                    prepared_chunk_state_out=prepared_chunk_state,
                )
            else:
                res = _verify_slot_factor(
                    factor, state=state,
                    candidate_mode=candidate_mode,
                    bar_grid=bar_grid,
                    n_truncations=n_truncations,
                    n_pit_samples=n_pit_samples,
                    seed=seed,
                    rtol=rtol,
                    atol=atol,
                )
            if guard_state is not None and guard_state.tripped:
                raise SideChannelDbReadError("unverifiable_side_channel_db_read")
            return res
    except SideChannelDbReadError:
        return False, ["side_channel_db_read_guard"], [], [], None, 0, "unverifiable_side_channel_db_read", [], None
    except _InputAttrsTamperedError:
        if guard_state is not None and guard_state.tripped:
            return False, ["side_channel_db_read_guard"], [], [], None, 0, "unverifiable_side_channel_db_read", [], None
        return False, ["input_contract_attrs_guard"], [], [], None, 0, "lookahead_input_attrs_tampered", [], None
    finally:
        if not use_cache and adapter_cache is not None:
            adapter.use_cache = adapter_cache
        _restore_factor_state(factor, saved)


def _resolve_causal_gate_outcome(
    factor: Any,
    *,
    causal_passed: bool,
    has_pit_fallback: bool,
    requested: str,
    candidate_mode: str,
    bar_grid: bool,
    on_failure: str,
    failure_reason: str | None,
    price_scale_invariant: bool | None = None,
    causal_scope: Mapping[str, Any] | None = None,
    intraday_streaming_verified: Mapping[str, Any] | None = None,
) -> tuple[bool, str, str, str, bool]:
    if causal_passed:
        if has_pit_fallback:
            resolved_mode, resolved_reason = slot_execution_mode.resolve_slot_execution_mode(
                factor,
                FactorBase,
                requested_mode=requested,
                bar_grid=bar_grid,
                causal_verified=True,
                require_causal_verification=True,
                price_scale_invariant=price_scale_invariant,
                causal_scope=causal_scope,
                intraday_streaming_verified=intraday_streaming_verified,
            )
            fast_allowed = resolved_mode in ("vectorized", "incremental")
        else:
            resolved_mode = candidate_mode
            resolved_reason = "causal_gate_passed"
            fast_allowed = True
        return True, "passed", resolved_mode, resolved_reason, fast_allowed
    if not has_pit_fallback or failure_reason in (
        "insufficient_observed_cutoffs",
        "insufficient_gate_evidence",
        "unverifiable_side_channel_db_read",
        "unverifiable_invalid_rebalance_pool_spec",
    ):
        reason_prefix = "rejected_no_pit_replay" if not has_pit_fallback else "rejected"
        return (
            False,
            "failed_rejected",
            "rejected",
            f"{reason_prefix}:{failure_reason or 'causal_gate_failed'}",
            False,
        )
    return (
        on_failure == "fallback",
        "failed_fallback" if on_failure == "fallback" else "failed_rejected",
        "pit_replay",
        f"fallback_pit_replay:{failure_reason or 'causal_gate_failed'}",
        False,
    )


def _prepare_causal_gate_run(
    factor: Any, *, started: float, guard_state: Any, requested_mode: str | None,
    seed: int, on_failure: str, apply_to_factor: bool, cache_dir: str | Path | None, use_cache: bool,
) -> tuple[dict[str, Any], CausalGateResult | None]:
    """Resolve metadata and short-circuits inside the caller's active side_channel_db_guard."""
    with slot_execution_mode._causal_probe_context(factor), _guard_side_channel_db_reads(factor, guard_state), _guard_contract_attrs(factor):
        factor_name = str(getattr(factor, "factor_name", type(factor).__name__))
        factor_class = f"{type(factor).__module__}.{type(factor).__qualname__}"
        requested = slot_execution_mode.validate_slot_execution_mode(
            requested_mode if requested_mode is not None else getattr(factor, "slot_execution_mode", "auto")
        )
        bar_grid = bool(getattr(getattr(factor, "_frequency_route", None), "bar_grid", False))
        has_pit_fallback = slot_execution_mode.supports_pit_replay_fallback(factor)
        uses_adj_pricing = slot_execution_mode.uses_factor_adjusted_pricing(factor)
        fp_requested, candidate_mode, req_reason = slot_execution_mode.fast_path_request_status(
            factor, FactorBase, requested_mode=requested, bar_grid=bar_grid
        )

        has_rev = False
        rev_reason = "not_applicable"
        if has_pit_fallback:
            has_rev, rev_reason = slot_execution_mode.slot_has_historical_revision(factor)

        resolved_cache_dir = cache_dir if cache_dir is not None else getattr(factor, "cache_dir", None)
        policy = getattr(getattr(factor, "slot", None), "adjustment_policy", None)
        if policy is None and getattr(factor, "_uses_legacy_panel_adapter", False):
            policy = "dynamic_pit" if _effective_pit_enabled(factor) else "none"
        if guard_state.tripped:
            raise SideChannelDbReadError("unverifiable_side_channel_db_read")
        diagnostics = dict(adjustment_policy=policy, **_cache_evidence(factor, resolved_cache_dir, use_cache))
        short_circuit, candidate_mode = _resolve_causal_gate_short_circuit(
            factor, diagnostics=diagnostics,
            factor_name=factor_name, factor_class=factor_class, requested=requested,
            candidate_mode=candidate_mode, fp_requested=fp_requested, req_reason=req_reason,
            has_pit_fallback=has_pit_fallback, uses_adj_pricing=uses_adj_pricing,
            has_rev=has_rev, rev_reason=rev_reason, seed=seed, started=started,
            apply_to_factor=apply_to_factor, on_failure=on_failure,
        )
        if guard_state.tripped:
            raise SideChannelDbReadError("unverifiable_side_channel_db_read")
        if short_circuit is not None:
            if not short_circuit.ok:
                return {}, short_circuit
            try:
                rebal_ok, rebal_spec = _extract_rebalance_pool_spec(factor)
                if guard_state.tripped:
                    raise SideChannelDbReadError("unverifiable_side_channel_db_read")
            except SideChannelDbReadError:
                res = _build_short_circuit_gate_result(
                    diagnostics=diagnostics, factor_name=factor_name, factor_class=factor_class, requested_mode=requested,
                    candidate_mode=candidate_mode, seed=seed, started=started,
                    ok=False, causal_passed=False, status="failed_rejected", fast_path_requested=bool(fp_requested),
                    resolved_mode="rejected", resolved_reason="rejected:unverifiable_side_channel_db_read",
                    historical_revision=has_rev, historical_revision_reason=rev_reason,
                    checks_performed=("side_channel_db_read_guard",), failure_reason="unverifiable_side_channel_db_read",
                )
                return {}, _apply_causal_gate_to_factor(
                    factor, res, gate_passed=False, apply_to_factor=apply_to_factor,
                    on_failure=on_failure, has_pit_fallback=has_pit_fallback,
                )
            if not rebal_ok or rebal_spec is not None:
                res = _build_short_circuit_gate_result(
                    diagnostics=diagnostics, factor_name=factor_name, factor_class=factor_class, requested_mode=requested,
                    candidate_mode=candidate_mode, seed=seed, started=started,
                    ok=False, causal_passed=False, status="failed_rejected", fast_path_requested=bool(fp_requested),
                    resolved_mode="rejected", resolved_reason="rejected:unverifiable_invalid_rebalance_pool_spec",
                    historical_revision=has_rev, historical_revision_reason=rev_reason,
                    checks_performed=("unverifiable_invalid_rebalance_pool_spec",),
                    failure_reason="unverifiable_invalid_rebalance_pool_spec",
                )
                return {}, _apply_causal_gate_to_factor(
                    factor, res, gate_passed=False, apply_to_factor=apply_to_factor,
                    on_failure=on_failure, has_pit_fallback=has_pit_fallback,
                )
            return {}, short_circuit

    is_panel_or_dyn_bar = not has_pit_fallback or (bar_grid and uses_adj_pricing)
    meta = dict(
        started=started, factor_name=factor_name, factor_class=factor_class, requested=requested,
        bar_grid=bar_grid, has_pit_fallback=has_pit_fallback, uses_adj_pricing=uses_adj_pricing,
        fp_requested=fp_requested, candidate_mode=candidate_mode, has_rev=has_rev, rev_reason=rev_reason,
        resolved_cache_dir=resolved_cache_dir, policy=policy, is_panel_or_dyn_bar=is_panel_or_dyn_bar,
        precheck_err=None,
    )
    return meta, None


def _finalize_causal_gate_run(
    factor: Any, meta: Mapping[str, Any], *,
    outcome: tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]], bool | None],
    state: Mapping[str, Any], prepared_chunk_state: Mapping[str, Any], gate_cache_key: str | None,
    post_key: str | None, cache_guard_tripped: bool, apply_to_factor: bool, on_failure: str, use_cache: bool, seed: int,
) -> CausalGateResult:
    causal_passed, checks, trunc_strs, pit_strs, max_diff, nan_cnt, failure_reason, samples, price_scale_invariant = outcome
    factor_name, factor_class, requested, bar_grid = meta["factor_name"], meta["factor_class"], meta["requested"], meta["bar_grid"]
    has_pit_fallback, uses_adj_pricing, fp_requested = meta["has_pit_fallback"], meta["uses_adj_pricing"], meta["fp_requested"]
    candidate_mode, has_rev, rev_reason = meta["candidate_mode"], meta["has_rev"], meta["rev_reason"]
    resolved_cache_dir, policy, started = meta["resolved_cache_dir"], meta["policy"], meta["started"]

    if apply_to_factor:
        if causal_passed and prepared_chunk_state["present"]:
            factor._verified_prepared_chunk_sizes = frozenset(prepared_chunk_state["sizes"])
        else:
            getattr(factor, "__dict__", {}).pop("_verified_prepared_chunk_sizes", None)

    gate_scope = slot_execution_mode.build_causal_gate_scope(factor) if causal_passed else None
    unfiltered_union_verified: bool | None = (
        bool(state["unfiltered_union_verified"])
        if (causal_passed and "unfiltered_union_verified" in state)
        else None
    )
    intraday_streaming_verified: dict[str, Any] | None = (
        intraday_streaming.validate_intraday_streaming_proof(state.get("intraday_streaming_verified"))
        if causal_passed
        else None
    )
    ok, status, resolved_mode, resolved_reason, fast_allowed = _resolve_causal_gate_outcome(
        factor, causal_passed=causal_passed, has_pit_fallback=has_pit_fallback, requested=requested,
        candidate_mode=candidate_mode, bar_grid=bar_grid, on_failure=on_failure, failure_reason=failure_reason,
        price_scale_invariant=price_scale_invariant, causal_scope=gate_scope,
        intraday_streaming_verified=intraday_streaming_verified,
    )

    # Raw slots still run the generic replay check, but it supplies no adjustment evidence.
    if policy == "none":
        pit_strs = []

    comparisons = _comparison_rows(trunc_strs, state["truncation"])
    completed = {row["cutoff"] for row in comparisons if row["completed"]}
    for kind, ts in state.get("event_cutoffs", {}).items():
        label = _format_ts(ts)
        status_label = "completed" if label in completed else "missed"
        checks.append(f"event_cutoff:{kind}:{label}:{status_label}")

    result = _apply_causal_gate_to_factor(
        factor,
        CausalGateResult(
            schema_version=CAUSAL_GATE_SCHEMA_VERSION,
            ok=ok,
            causal_passed=causal_passed,
            status=status,
            factor_name=factor_name,
            factor_class=factor_class,
            fast_path_requested=bool(fp_requested or not has_pit_fallback or uses_adj_pricing),
            fast_path_allowed=fast_allowed,
            requested_mode=requested,
            candidate_mode=candidate_mode,
            resolved_mode=resolved_mode,
            resolved_reason=resolved_reason,
            historical_revision=has_rev if has_pit_fallback else False,
            historical_revision_reason=rev_reason,
            checks_performed=tuple(checks),
            seed=seed,
            adjustment_policy=policy,
            **_cache_evidence(factor, resolved_cache_dir, use_cache, enabled=gate_cache_key is not None),
            **(state["window"].evidence(meta["years"]) if "window" in state else {}),
            gate_calendar=meta.get("gate_calendar"),
            effective_truncation_comparisons=comparisons,
            effective_pit_comparisons=_comparison_rows(pit_strs, state["pit"]),
            probe_comparisons=copy.deepcopy(state["probes"]),
            truncation_cutoffs=tuple(trunc_strs),
            pit_sample_cutoffs=tuple(pit_strs),
            max_abs_diff=max_diff,
            nan_mismatch_count=nan_cnt,
            failure_reason=failure_reason,
            mismatched_samples=tuple(samples),
            elapsed_sec=time.perf_counter() - started,
            price_scale_invariant=price_scale_invariant,
        ),
        gate_passed=causal_passed,
        apply_to_factor=apply_to_factor,
        on_failure=on_failure,
        has_pit_fallback=has_pit_fallback,
        gate_scope=gate_scope,
        unfiltered_union_verified=unfiltered_union_verified,
        intraday_streaming_verified=intraday_streaming_verified,
    )
    if (
        not cache_guard_tripped
        and failure_reason != "unverifiable_side_channel_db_read"
        and gate_cache_key is not None
        and resolved_cache_dir
        and post_key == gate_cache_key
    ):
        save_causal_gate_cache(
            resolved_cache_dir,
            gate_cache_key,
            result,
            verified_prepared_chunk_sizes=(
                sorted(prepared_chunk_state["sizes"])
                if (causal_passed and prepared_chunk_state["present"])
                else None
            ),
            causal_gate_scope=gate_scope,
            unfiltered_union_verified=unfiltered_union_verified,
            intraday_streaming_verified=intraday_streaming_verified,
        )
    return result


_SIDE_CHANNEL_OUTCOME = (False, ["side_channel_db_read_guard"], [], [], None, 0, "unverifiable_side_channel_db_read", [], None)
_TAMPERED_OUTCOME = (False, ["input_contract_attrs_guard"], [], [], None, 0, "lookahead_input_attrs_tampered", [], None)


def _meta_cache_key(factor: Any, meta: Mapping[str, Any], kw: Mapping[str, Any]) -> str | None:
    return build_causal_gate_cache_key(
        factor, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode=meta["requested"],
        candidate_mode=meta["candidate_mode"], has_pit_fallback=meta["has_pit_fallback"],
        has_rev=meta["has_rev"], rev_reason=meta["rev_reason"], **kw,
        causal_gate_window_years=meta["years"], gate_start_date=meta["windows"][0].start,
        gate_end_date=meta["windows"][0].end,
    )


def _resolve_factor_adapter(factor: Any) -> Any:
    adp = getattr(factor, "_duckdb_adapter", None)
    return adp if adp is not None else getattr(getattr(getattr(factor, "slot", None), "bar_feed", None), "adapter", None)


def _probe_gate_cache_guarded(
    factor: Any, meta: Mapping[str, Any], *, key_kw: Mapping[str, Any],
    apply_to_factor: bool, on_failure: str, use_cache: bool, guard_state: Any,
) -> tuple[str | None, CausalGateResult | None]:
    if meta["windows"][0].reason or not (meta["precheck_err"] is None and use_cache and meta["resolved_cache_dir"]):
        return None, None
    key = _meta_cache_key(factor, meta, key_kw)
    if guard_state.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
    hit = _try_load_cached_causal_gate(
        factor, resolved_cache_dir=meta["resolved_cache_dir"], gate_cache_key=key,
        windows=meta["windows"], requested_years=meta["years"],
        bar_grid=meta["bar_grid"], started=meta["started"], apply_to_factor=apply_to_factor,
        on_failure=on_failure, has_pit_fallback=meta["has_pit_fallback"], guard_state=guard_state,
    )
    if guard_state.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
    return key, hit


def _two_stage_lockstep_key(factor: Any, meta: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """Compute lockstep subgroup key inside an active causal DB/attrs guard."""
    if (
        not meta["bar_grid"]
        or not intraday_streaming.is_intraday_to_daily_bar_slot(factor)
        or not intraday_streaming.factor_supports_two_stage_intraday(factor)
        or getattr(factor, "CAUSAL_VECTORIZED", None) is False
        or (isinstance(factor, FactorBase) and type(factor)._fetch_market_bars is not FactorBase._fetch_market_bars)
        or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
        or meta["requested"] not in ("auto", "vectorized")
    ):
        return None
    try:
        chunk_sessions = intraday_streaming.resolve_intraday_chunk_sessions(factor)
    except (ValueError, TypeError):
        return None
    return (meta["windows"][0], chunk_sessions, id(getattr(getattr(factor, "slot", None), "calendar", None)), meta["requested"], bool(getattr(factor, "pit_enabled", False)))


def _new_gate_state() -> dict[str, Any]:
    return {"diff": None, "nan": 0, "reason": None, "samples": [], "truncation": {}, "pit": {}, "probes": {}}


def _admit_causal_gate_factor(
    factor: Any, *, requested_mode: str | None, n_truncations: int, n_pit_samples: int, seed: int,
    rtol: float, atol: float, on_failure: str, apply_to_factor: bool, chunk_size: int | None,
    cache_dir: str | Path | None, use_cache: bool, probe_two_stage: bool, causal_gate_window_years: Any,
) -> tuple[CausalGateResult | None, dict[str, Any] | None]:
    """Single guarded admission shared by solo verify_factor_causality and batch lockstep waves."""
    years = _normalize_gate_years(causal_gate_window_years)
    _validate_causal_gate_args(
        on_failure=on_failure, n_truncations=n_truncations, n_pit_samples=n_pit_samples, rtol=rtol, atol=atol,
    )
    started = time.perf_counter()
    req_fallback = requested_mode if isinstance(requested_mode, str) else "auto"
    fallback_meta: dict[str, Any] = dict(
        started=started, factor_name=type(factor).__name__,
        factor_class=f"{type(factor).__module__}.{type(factor).__qualname__}",
        requested=req_fallback, bar_grid=False, has_pit_fallback=True, uses_adj_pricing=False,
        fp_requested=False, candidate_mode="vectorized", has_rev=False, rev_reason="not_applicable",
        resolved_cache_dir=cache_dir, policy=None, is_panel_or_dyn_bar=False, precheck_err=None,
    )
    key_kw = dict(n_truncations=n_truncations, n_pit_samples=n_pit_samples, seed=seed, rtol=rtol, atol=atol, on_failure=on_failure, chunk_size=chunk_size)
    fin_kw = dict(apply_to_factor=apply_to_factor, on_failure=on_failure, use_cache=use_cache, seed=seed)
    state = _new_gate_state()
    prep_state: dict[str, Any] = {"present": False, "sizes": set()}
    meta: dict[str, Any] = {}
    short_res, gate_cache_key, post_key, cached_hit, early_out, lockstep_key = None, None, None, None, None, None

    with side_channel_db_guard() as gs:
        swapped_conns = _wrap_factor_conn_attrs(factor)
        try:
            meta, short_res = _prepare_causal_gate_run(
                factor, started=started, guard_state=gs, requested_mode=requested_mode,
                seed=seed, on_failure=on_failure, apply_to_factor=apply_to_factor,
                cache_dir=cache_dir, use_cache=use_cache,
            )
            if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
            if short_res is None:
                with slot_execution_mode._causal_probe_context(factor), _guard_side_channel_db_reads(factor, gs), _guard_contract_attrs(factor):
                    meta["years"] = years
                    meta["windows"] = _gate_windows(factor, years)
                    # Native acceptance rebuilds this schedule against the materialized calendar hash.
                    slot = getattr(factor, "slot", None)
                    if getattr(slot, "provider_kind", None) == "cn_equity_bars":
                        calendar = slot.calendar
                        meta["gate_calendar"] = dict(
                            start=calendar.start.date().isoformat(), end=calendar.end.date().isoformat(),
                            sessions=calendar.sessions().strftime("%Y-%m-%d").tolist(),
                        )
                    state["window"] = meta["windows"][0]
                    meta["pit_required"] = _effective_pit_enabled(factor) and meta["policy"] != "none"
                    precheck_err = _panel_or_dynamic_bar_precheck(factor, bar_grid=meta["bar_grid"]) if meta["is_panel_or_dyn_bar"] else None
                    if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                meta["precheck_err"] = precheck_err
                if precheck_err is not None:
                    early_out = (False, [precheck_err], [], [], None, 0, precheck_err, [], None)
                else:
                    # Keep factor.__dict__ unpatched while hashing keys; gs + swapped_conns + internal forbidden_factor_db_read guard all hooks.
                    gate_cache_key, cached_hit = _probe_gate_cache_guarded(
                        factor, meta, key_kw=key_kw, apply_to_factor=apply_to_factor, on_failure=on_failure, use_cache=use_cache, guard_state=gs,
                    )
                    if cached_hit is None and probe_two_stage:
                        saved, adp = _snapshot_factor_state(factor), _resolve_factor_adapter(factor)
                        adp_cache = getattr(adp, "use_cache", None)
                        try:
                            factor.cache_dir = None
                            if not use_cache:
                                factor.use_duckdb_cache = False; factor._batch_shared_data = None
                                if adp_cache is not None: adp.use_cache = False
                            with slot_execution_mode._causal_probe_context(factor), _guard_side_channel_db_reads(factor, gs), _guard_contract_attrs(factor):
                                lockstep_key = _two_stage_lockstep_key(factor, meta)
                                if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                                if lockstep_key is not None:
                                    if meta["is_panel_or_dyn_bar"]:
                                        spec_ok, chunk_spec = _extract_prepared_stock_chunk_spec(factor)
                                        if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                                        if not spec_ok or (meta["bar_grid"] and chunk_spec is not None):
                                            early_out = (False, ["unverifiable_prepared_chunk_spec"], [], [], None, 0, "unverifiable_prepared_chunk_spec", [], None)
                                    if early_out is None:
                                        rebal_ok, rebal_spec = _extract_rebalance_pool_spec(factor)
                                        if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                                        if not rebal_ok or rebal_spec is not None:
                                            early_out = (False, ["unverifiable_invalid_rebalance_pool_spec"], [], [], None, 0, "unverifiable_invalid_rebalance_pool_spec", [], None)
                        finally:
                            if not use_cache and adp is not None and adp_cache is not None: adp.use_cache = adp_cache
                            _restore_factor_state(factor, saved)
                        if early_out is not None and gate_cache_key is not None and meta["resolved_cache_dir"]:
                            post_key = _meta_cache_key(factor, meta, key_kw)
                            if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
            if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
        except SideChannelDbReadError:
            short_res, cached_hit, gate_cache_key, post_key, early_out = None, None, None, None, _SIDE_CHANNEL_OUTCOME
        except _InputAttrsTamperedError:
            short_res, cached_hit = None, None
            if gs.tripped:
                gate_cache_key, post_key, early_out = None, None, _SIDE_CHANNEL_OUTCOME
            else:
                early_out = _TAMPERED_OUTCOME
                if gate_cache_key is not None and meta.get("resolved_cache_dir"):
                    try:
                        post_key = _meta_cache_key(factor, meta, key_kw)
                        if gs.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                    except SideChannelDbReadError:
                        gate_cache_key, post_key, early_out = None, None, _SIDE_CHANNEL_OUTCOME
        finally:
            _restore_factor_conn_attrs(swapped_conns)
        admit_tripped = gs.tripped

    eff_meta = meta if meta else fallback_meta
    if admit_tripped:
        return _finalize_causal_gate_run(
            factor, eff_meta, outcome=_SIDE_CHANNEL_OUTCOME, state=state, prepared_chunk_state=prep_state,
            gate_cache_key=None, post_key=None, cache_guard_tripped=True, **fin_kw,
        ), None
    if short_res is not None:
        short_res = replace(short_res, gate_window_years=years)
        if apply_to_factor:
            factor._causal_gate_report = short_res.to_dict()
        return short_res, None
    if cached_hit is not None:
        return cached_hit, None
    if early_out is not None:
        return _finalize_causal_gate_run(
            factor, eff_meta, outcome=early_out, state=state, prepared_chunk_state=prep_state,
            gate_cache_key=gate_cache_key, post_key=post_key, cache_guard_tripped=False, **fin_kw,
        ), None
    return None, dict(
        factor=factor, meta=meta, state=state, prep_state=prep_state,
        gate_cache_key=gate_cache_key, lockstep_key=lockstep_key,
    )


def _finalize_with_post_key(
    factor: Any, meta: Mapping[str, Any], *, outcome: Any, state: Mapping[str, Any], prep_state: Mapping[str, Any],
    gate_cache_key: str | None, tripped: bool, tampered: bool, key_kw: Mapping[str, Any], fin_kw: Mapping[str, Any],
) -> CausalGateResult:
    post_key, cache_guard_tripped = None, False
    if tripped:
        final_out, gate_cache_key, cache_guard_tripped = _SIDE_CHANNEL_OUTCOME, None, True
    else:
        final_out = _TAMPERED_OUTCOME if tampered else outcome
        if final_out[6] != "unverifiable_side_channel_db_read" and gate_cache_key is not None and meta["resolved_cache_dir"]:
            with side_channel_db_guard() as pg:
                swapped = _wrap_factor_conn_attrs(factor)
                try:
                    post_key = _meta_cache_key(factor, meta, key_kw)
                    if pg.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                except SideChannelDbReadError:
                    final_out, gate_cache_key, post_key = _SIDE_CHANNEL_OUTCOME, None, None
                finally:
                    _restore_factor_conn_attrs(swapped)
                cache_guard_tripped = pg.tripped
    return _finalize_causal_gate_run(
        factor, meta, outcome=final_out, state=state, prepared_chunk_state=prep_state,
        gate_cache_key=gate_cache_key, post_key=post_key, cache_guard_tripped=cache_guard_tripped, **fin_kw,
    )


def _window_shortfall(outcome: tuple, state: Mapping[str, Any], meta: Mapping[str, Any],
                      n_truncations: int, n_pit_samples: int) -> str | None:
    window = state["window"]
    if not state.get("finite"):
        return "insufficient_gate_evidence"
    avail = max(1, state.get("active_interior_count", 0)) if window.short_history else 3
    trunc = sum(row["completed"] for row in _comparison_rows(outcome[2], state["truncation"]))
    pit = sum(row["completed"] for row in _comparison_rows(outcome[3], state["pit"]))
    if not trunc and not pit:
        return "insufficient_gate_evidence"
    pit_required = meta["pit_required"] and state.get("panel_has_pit_column", True)
    pit_short = pit_required and pit < min(n_pit_samples, 2, avail)
    # Target-only PIT panels are evaluated by per-date replay at execution time.
    target_only = (
        pit_required and not meta["bar_grid"] and not pit_short and bool(outcome[2])
        and all(state["truncation"].get(c) == "missing_target" for c in outcome[2])
    )
    for check in outcome[1]:
        if check.startswith(("future_factor_probe_skipped:", "bfill_nan_probe_skipped:")):
            if not (target_only and check.endswith(":no_active_interior")):
                return check
    if target_only:
        return None
    if trunc < min(n_truncations, 3, avail):
        return "insufficient_truncation_comparisons" if window.target else "insufficient_gate_evidence"
    # Negative I7 stops PIT sampling for nominal bars. Replay still needs the other checks above.
    nominal_replay = (
        outcome[8] is False and meta["bar_grid"] and meta["has_pit_fallback"] and meta["policy"] == "dynamic_pit"
    )
    if pit_short and not nominal_replay:
        return "insufficient_pit_comparisons" if window.target else "insufficient_gate_evidence"
    return None


def _execute_admitted_solo(
    admitted: Mapping[str, Any], *, key_kw: Mapping[str, Any], fin_kw: Mapping[str, Any],
) -> CausalGateResult:
    """Consume an optional completed wave attempt, then retry only evidence shortfalls in isolation."""
    factor, meta, state, prep_state = admitted["factor"], admitted["meta"], admitted["state"], admitted["prep_state"]
    tripped, tampered = admitted.get("tripped", False), admitted.get("tampered", False)
    outcome = admitted.get("outcome")
    reason = None
    for index, window in enumerate(meta["windows"]):
        if index:
            state, prep_state = _new_gate_state(), {"present": False, "sizes": set()}
            state["window"] = replace(window, reason=reason)
        if not tripped and not tampered and (index or outcome is None):
            with (_without_batch_gate_context() if index else nullcontext()), side_channel_db_guard() as gs:
                swapped = _wrap_factor_conn_attrs(factor)
                try:
                    outcome = _execute_causal_gate_verification(
                        factor, state=state, use_cache=fin_kw["use_cache"], precheck_err=meta["precheck_err"],
                        is_panel_or_dyn_bar=meta["is_panel_or_dyn_bar"], bar_grid=meta["bar_grid"],
                        candidate_mode=meta["candidate_mode"], prepared_chunk_state=prep_state, guard_state=gs,
                        **{k: v for k, v in key_kw.items() if k != "on_failure"},
                    )
                except SideChannelDbReadError:
                    tripped = True
                finally:
                    _restore_factor_conn_attrs(swapped)
                tripped = tripped or gs.tripped
        if tripped or tampered:
            break
        if not outcome[0]:
            # An empty or single-observation slice has no causal verdict yet.
            if (window.target and outcome[6] == "insufficient_observed_cutoffs"
                    and state["reason"] in (None, "insufficient_observed_cutoffs")):
                reason = outcome[6]
                continue
            break
        reason = _window_shortfall(outcome, state, meta, key_kw["n_truncations"], key_kw["n_pit_samples"])
        if reason is None:
            break
        if not window.target:
            outcome = (False, *outcome[1:6], reason, *outcome[7:])
            break
    return _finalize_with_post_key(
        factor, meta, outcome=outcome, state=state, prep_state=prep_state, gate_cache_key=admitted["gate_cache_key"],
        tripped=tripped, tampered=tampered, key_kw=key_kw, fin_kw=fin_kw,
    )


@pin_overrides_cache()
def verify_factor_causality(
    factor: Any, *, requested_mode: str | None = None, n_truncations: int = 3, n_pit_samples: int = 5,
    seed: int = 42, rtol: float = 1e-10, atol: float = 1e-12, on_failure: str = "reject",
    apply_to_factor: bool = True, chunk_size: int | None = None, cache_dir: str | Path | None = None,
    use_cache: bool = True, causal_gate_window_years: float | Literal["full"] | None = None,
) -> CausalGateResult:
    """Verify causality via random time truncation and sampled PIT replay before enabling fast paths."""
    done_res, admitted = _admit_causal_gate_factor(
        factor, requested_mode=requested_mode, n_truncations=n_truncations, n_pit_samples=n_pit_samples,
        seed=seed, rtol=rtol, atol=atol, on_failure=on_failure, apply_to_factor=apply_to_factor,
        chunk_size=chunk_size, cache_dir=cache_dir, use_cache=use_cache, probe_two_stage=False, causal_gate_window_years=causal_gate_window_years,
    )
    if done_res is not None:
        return done_res
    assert admitted is not None
    key_kw = dict(n_truncations=n_truncations, n_pit_samples=n_pit_samples, seed=seed, rtol=rtol, atol=atol, on_failure=on_failure, chunk_size=chunk_size)
    fin_kw = dict(apply_to_factor=apply_to_factor, on_failure=on_failure, use_cache=use_cache, seed=seed)
    return _execute_admitted_solo(admitted, key_kw=key_kw, fin_kw=fin_kw)


@pin_overrides_cache()
def _run_two_stage_lockstep_wave(
    ctx: BatchSharedCausalGateContext, wave_members: list[tuple[int, Any]], results: list[Any], *, isolate: Any,
    requested_mode: str | None = None, n_truncations: int = 3, n_pit_samples: int = 5, seed: int = 42,
    rtol: float = 1e-10, atol: float = 1e-12, on_failure: str = "reject", apply_to_factor: bool = True,
    chunk_size: int | None = None, cache_dir: str | Path | None = None, use_cache: bool = True,
    causal_gate_window_years: float | Literal["full"] | None = None,
) -> list[tuple[int, Any]]:
    """Single guarded admission + O(1)-chunk/PIT lockstep verification for distinct factors."""
    from utils.contracts.factor_bridge import bar_factor_frame
    from utils.price_adjustment import PRICE_ADJUSTED_ATTR

    key_kw = dict(n_truncations=n_truncations, n_pit_samples=n_pit_samples, seed=seed, rtol=rtol, atol=atol, on_failure=on_failure, chunk_size=chunk_size)
    fin_kw = dict(apply_to_factor=apply_to_factor, on_failure=on_failure, use_cache=use_cache, seed=seed)
    ts_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    solo_admitted: list[tuple[int, dict[str, Any]]] = []
    fallback: list[tuple[int, Any]] = []
    seen_ids: set[int] = set()

    for orig_idx, factor in wave_members:
        if id(factor) in seen_ids:
            fallback.append((orig_idx, factor)); continue
        seen_ids.add(id(factor))
        with isolate(orig_idx):
            done_res, admitted = _admit_causal_gate_factor(
                factor, requested_mode=requested_mode, n_truncations=n_truncations, n_pit_samples=n_pit_samples,
                seed=seed, rtol=rtol, atol=atol, on_failure=on_failure, apply_to_factor=apply_to_factor,
                chunk_size=chunk_size, cache_dir=cache_dir, use_cache=use_cache, probe_two_stage=True, causal_gate_window_years=causal_gate_window_years,
            )
            if done_res is not None:
                results[orig_idx] = done_res
            elif admitted is not None:
                if (lkey := admitted["lockstep_key"]) is not None:
                    ts_groups.setdefault(lkey, []).append({**admitted, "orig_idx": orig_idx, "tripped": False, "tampered": False, "outcome": None, "token": None, "saved": None, "gen": None})
                else:
                    solo_admitted.append((orig_idx, admitted))

    _DONE = object()

    def _step(task: dict[str, Any]) -> None:
        # A failed generator must leave the barrier before its peers advance.
        task["token"] = _DONE
        with isolate(task["orig_idx"], shared=True):
            _advance(task)

    def _advance(task: dict[str, Any]) -> None:
        f, sg = task["factor"], None
        try:
            with side_channel_db_guard() as sg, slot_execution_mode._causal_probe_context(f), _guard_side_channel_db_reads(f, sg), _guard_contract_attrs(f):
                try:
                    task["token"] = next(task["gen"])
                    if sg.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                except StopIteration as done:
                    if sg.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                    task["outcome"], task["token"] = done.value, _DONE
        except SideChannelDbReadError:
            task["tripped"], task["token"] = True, _DONE
            if task["gen"] is not None: task["gen"].close()
        except _InputAttrsTamperedError:
            task["tripped" if (sg is not None and sg.tripped) else "tampered"], task["token"] = True, _DONE
            if task["gen"] is not None: task["gen"].close()

    for sub_tasks in ts_groups.values():
        use_barrier = len(sub_tasks) >= 2
        saved_adapters: dict[int, tuple[Any, Any]] = {}
        try:
            for t in sub_tasks:
                t["token"] = _DONE
                with isolate(t["orig_idx"]):
                    f = t["factor"]
                    t["saved"] = _snapshot_factor_state(f)
                    _apply_gate_window(f, t["state"]["window"])
                    adp = _resolve_factor_adapter(f)
                    f.cache_dir = None
                    if not use_cache:
                        f.use_duckdb_cache = False; f._batch_shared_data = None
                        if adp is not None and id(adp) not in saved_adapters and (adp_c := getattr(adp, "use_cache", None)) is not None:
                            saved_adapters[id(adp)] = (adp, adp_c); adp.use_cache = False
                    pit_en = _effective_pit_enabled(f) if t["meta"]["is_panel_or_dyn_bar"] else False
                    t["gen"] = _verify_two_stage_intraday_bar_factor_gen(
                        f, state=t["state"], n_truncations=n_truncations, n_pit_samples=n_pit_samples,
                        rng=np.random.default_rng(seed), pit_enabled=pit_en, pit_factor_col=_gate_pit_factor_column(f),
                        rtol=rtol, atol=atol, bar_factor_frame=bar_factor_frame, price_adjusted_attr=PRICE_ADJUSTED_ATTR, _chunk_barrier=use_barrier,
                    )
                    _step(t)
            if use_barrier:
                while any(isinstance(t["token"], tuple) and t["token"][0] == "chunk" for t in sub_tasks):
                    cur = min(t["token"][1] for t in sub_tasks if isinstance(t["token"], tuple) and t["token"][0] == "chunk")
                    for t in sub_tasks:
                        if t["token"] == ("chunk", cur): _step(t)
                    ctx.clear()
                while any(isinstance(t["token"], tuple) and t["token"][0] == "pit" for t in sub_tasks):
                    pit_s = [t["token"][1] for t in sub_tasks if isinstance(t["token"], tuple) and t["token"][0] == "pit"]
                    target_s = max(dict.fromkeys(pit_s), key=pit_s.count)
                    for t in sub_tasks:
                        if t["token"] == ("pit", target_s): _step(t)
                    ctx.clear()
                for t in sub_tasks:
                    if t["token"] is not _DONE: _step(t)
        finally:
            try:
                for t in reversed(sub_tasks):
                    if t["gen"] is not None: t["gen"].close()
            finally:
                try:
                    for t in reversed(sub_tasks):
                        if t["saved"] is not None: _restore_factor_state(t["factor"], t["saved"])
                finally:
                    for adp, orig_c in reversed(list(saved_adapters.values())): adp.use_cache = orig_c

        for t in sub_tasks:
            if results[t["orig_idx"]] is not None:
                continue
            with isolate(t["orig_idx"]):
                results[t["orig_idx"]] = _execute_admitted_solo(t, key_kw=key_kw, fin_kw=fin_kw)

    for orig_idx, admitted in solo_admitted:
        with isolate(orig_idx, shared=True):
            results[orig_idx] = _execute_admitted_solo(admitted, key_kw=key_kw, fin_kw=fin_kw)
    return fallback


def validate_causal_gate_evidence(evidence: Mapping[str, Any]) -> None:
    """Validate structured causal gate evidence embedded in Harness/run_result metadata."""
    if not isinstance(evidence, Mapping):
        raise ValueError("causal_gate evidence must be a mapping")
    required = {
        "schema_version",
        "ok",
        "causal_passed",
        "status",
        "fast_path_requested",
        "fast_path_allowed",
        "resolved_mode",
        "truncation_cutoffs",
        "pit_sample_cutoffs",
        "max_abs_diff",
        "nan_mismatch_count",
        "failure_reason",
    }
    missing = sorted(required - set(evidence.keys()))
    if missing:
        raise ValueError(f"causal_gate evidence missing required fields: {missing}")
    if evidence.get("schema_version") != CAUSAL_GATE_SCHEMA_VERSION:
        raise ValueError("causal_gate schema_version mismatch")
    if not isinstance(evidence.get("ok"), bool):
        raise ValueError("causal_gate ok must be a boolean")
    causal_passed_val = evidence.get("causal_passed")
    if causal_passed_val is not None and not isinstance(causal_passed_val, bool):
        raise ValueError("causal_gate causal_passed must be a boolean or None")
    if evidence.get("status") in ("passed", "failed_rejected", "failed_fallback") and not isinstance(
        causal_passed_val, bool
    ):
        raise ValueError("causal_gate causal_passed must be a boolean when verification ran")
    for list_key in ("truncation_cutoffs", "pit_sample_cutoffs"):
        if not isinstance(evidence.get(list_key), list):
            raise ValueError(f"causal_gate {list_key} must be a list")
    if "price_scale_invariant" in evidence:
        psi = evidence.get("price_scale_invariant")
        if psi is not None and not isinstance(psi, bool):
            raise ValueError("causal_gate price_scale_invariant must be a boolean or None")
    if type(evidence.get("nan_mismatch_count")) is not int or evidence["nan_mismatch_count"] < 0:
        raise ValueError("causal_gate nan_mismatch_count must be a non-negative integer")

    approved = causal_passed_val is True or evidence["fast_path_allowed"] is True
    _validate_gate_window_evidence(evidence, required=approved)
    if approved:
        completed = False
        for kind, cutoffs in (("truncation", "truncation_cutoffs"), ("pit", "pit_sample_cutoffs")):
            rows = evidence.get(f"effective_{kind}_comparisons", [])
            if not _valid_comparisons(rows, evidence[cutoffs]):
                raise ValueError(f"Invalid causal_gate {kind} comparisons")
            completed |= any(row["completed"] for row in rows)
        if not completed:
            raise ValueError("causal_gate has no effective comparisons")


def _validate_gate_window_evidence(evidence: Mapping[str, Any], *, required: bool) -> None:
    if _WINDOW_FIELDS.intersection(evidence) or required:
        if not _WINDOW_FIELDS.issubset(evidence):
            raise ValueError("causal_gate evidence missing window fields")
        requested, effective = evidence["gate_window_years"], evidence["effective_gate_window_years"]
        start, end = evidence["effective_gate_start_date"], evidence["effective_gate_end_date"]
        expanded, reason = evidence["gate_window_expanded"], evidence["gate_window_expansion_reason"]
        for value in (requested, effective):
            if value is not None:
                _normalize_gate_years(value)
        if type(expanded) is not bool or (not expanded and reason is not None):
            raise ValueError("invalid causal_gate expansion")
        if effective is None and start is None and end is None and not expanded and not required:
            return
        if requested is None or effective is None or expanded != (effective != requested):
            raise ValueError("inconsistent causal_gate window")
        if expanded and (requested == "full" or effective not in _EXPANSION_STEPS
                         or (effective != "full" and effective <= requested)
                         or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("invalid causal_gate expansion evidence")
        for day in (start, end):
            if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
                raise ValueError("invalid causal_gate date")
        if start > end:
            raise ValueError("inverted causal_gate window")
