"""Local point-in-time replay helpers for FactorBase panels and Bar grids."""

from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from pathlib import Path
import time
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from utils.contracts.factor_contract import (
    effective_factor_contract,
    effective_pit_window,
    explicit_pit_window,
    validate_positive_sessions,
)
from utils.pit import ADJUSTABLE_PRICE_FIELDS, _coerce_positive_factors, _observed_mask
from utils.price_adjustment import (
    PRICE_ADJUSTED_ATTR,
    PRICE_ADJUSTMENT_MODE_ATTR,
    PRICE_SCALE_ATTR,
    collect_adjustment_attrs,
    resolve_price_scale,
)

_COV_KEYS = ("raw_coverage_by_instrument", "raw_coverage_by_key", "raw_coverage_start_utc", "raw_coverage_end_utc")
_SCALE_ATTRS = (PRICE_SCALE_ATTR, PRICE_ADJUSTED_ATTR, PRICE_ADJUSTMENT_MODE_ATTR)
_MANAGED_PREPARED_ATTRS = frozenset((*_SCALE_ATTRS, *_COV_KEYS, "pit_as_of", "_sorted_by_code_date"))


def _tz_like(ts: pd.Timestamp, tz) -> pd.Timestamp:
    return ts.tz_localize(tz) if (tz is not None and ts.tzinfo is None) else (ts.tz_localize(None) if (tz is None and ts.tzinfo is not None) else ts)


def validate_pit_window(pit_window: object) -> Optional[int]:
    """Validate optional PIT lookback window in trading sessions."""
    return validate_positive_sessions(pit_window, field_name="pit_window")


def resolve_warmup_sessions(factor_obj) -> int:
    """Read and validate declared warmup trading sessions from a factor or stub."""
    getter = getattr(factor_obj, "get_warmup_sessions", None)
    value = getter() if callable(getter) else getattr(factor_obj, "WARMUP_SESSIONS", 0)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"WARMUP_SESSIONS must be a non-negative integer, got {value!r}")
    return int(value)


def clip_frame_to_window(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    """Clip a wide factor DataFrame index to [start_date, end_date] inclusive."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df
    tz = getattr(df.index, "tz", None)
    lo = _tz_like(pd.Timestamp(start_date).normalize(), tz)
    hi = _tz_like(pd.Timestamp(end_date).normalize(), tz)
    days = df.index.normalize()
    clipped = df.loc[(days >= lo) & (days <= hi)]
    if hasattr(df, "attrs") and df.attrs:
        clipped.attrs = dict(df.attrs)
    return clipped


def resolve_warmup_start_date(factor_obj) -> str:
    """Resolve the calendar-aligned raw fetch start date when warmup_sessions > 0."""
    warmup = resolve_warmup_sessions(factor_obj)
    cal = getattr(getattr(factor_obj, "slot", None), "calendar", None)
    if warmup <= 0 or cal is None:
        return factor_obj.start_date
    from collections.abc import Mapping
    from utils.data_store import trusted_framework_db_read
    from utils.factor_core.slot_binding import AShareFactorCalendar, LEGACY_CALENDAR_ID, _ashare_calendar
    from utils.market_db.validation import calendar_key, market_db_calendar_bounds, validate_market_db_provider
    from utils.session_calendar import CalendarCoverageError, SessionCalendar

    start_ts = pd.Timestamp(factor_obj.start_date).normalize()

    def _from_cal(target_cal) -> Optional[str]:
        if hasattr(target_cal, "previous_sessions"):
            try:
                prev = target_cal.previous_sessions(start_ts, warmup)
                if len(prev) > 0:
                    return pd.Timestamp(prev[0]).strftime("%Y-%m-%d")
            except (CalendarCoverageError, ValueError):
                pass
        if hasattr(target_cal, "sessions"):
            try:
                all_sess = target_cal.sessions()
            except (CalendarCoverageError, ValueError, TypeError):
                all_sess = pd.DatetimeIndex([])
            if len(all_sess) > 0:
                norm_sess = pd.DatetimeIndex(all_sess).tz_localize(None).normalize()
                lt = norm_sess[norm_sess < start_ts]
                if len(lt) >= warmup:
                    return pd.Timestamp(lt[-warmup]).strftime("%Y-%m-%d")
                le = norm_sess[norm_sess <= start_ts]
                if len(le) > 0:
                    return pd.Timestamp(le[0]).strftime("%Y-%m-%d")
        return None

    instruments = list(
        dict.fromkeys(getattr(factor_obj, "all_stocks", None) or getattr(factor_obj, "stock_pool", None) or ())
    )

    def _earliest_from_calendars(cals) -> Optional[str]:
        resolved_dates = [r for target in cals if (r := _from_cal(target)) is not None]
        return min(resolved_dates) if resolved_dates else None

    with trusted_framework_db_read():
        if isinstance(cal, AShareFactorCalendar):
            if isinstance(cal.override, SessionCalendar):
                return _from_cal(cal.override) or factor_obj.start_date
            if isinstance(cal.override, Mapping):
                if instruments:
                    target_cals = []
                    for inst in instruments:
                        inst_cal = cal.override.get(inst)
                        if inst_cal is None:
                            raise ValueError("session_calendar must supply a calendar for every instrument")
                        target_cals.append(inst_cal)
                else:
                    target_cals = list(cal.override.values())
                return _earliest_from_calendars(target_cals) or factor_obj.start_date
            if cal.override is None:
                profile = cal.load_profile()
                lookback_days, end_ts = max(warmup * 3 + 90, 365), pd.Timestamp(cal.end).normalize()
                if profile is not None:
                    validate_market_db_provider(profile, "jq_ashare_local", domain="cn_equity")
                    prof_first, prof_last = market_db_calendar_bounds(profile, None, None)
                    cal_id = calendar_key(profile.calendar_id, market_domain="cn_equity")
                    left, right = min(max(prof_first, start_ts - pd.Timedelta(days=lookback_days)), start_ts), max(min(end_ts, prof_last), start_ts)
                else:
                    cal_id, left, right = LEGACY_CALENDAR_ID, start_ts - pd.Timedelta(days=lookback_days), max(end_ts, start_ts)
                return _from_cal(_ashare_calendar(cal_id, left, right)) or factor_obj.start_date
        base_cal = getattr(cal, "default", cal)

        def _default_start() -> Optional[str]:
            res = _from_cal(base_cal)
            if res is None and base_cal is not cal:
                res = _from_cal(cal)
            return res

        if hasattr(cal, "for_instrument") and instruments:
            universe = getattr(getattr(factor_obj, "slot", None), "universe", None)
            provider_metadata = getattr(universe, "instrument_metadata", None)
            meta_df = provider_metadata(instruments) if callable(provider_metadata) else None
            records = (
                (
                    meta_df.set_index("instrument_id", drop=False).to_dict("index")
                    if "instrument_id" in meta_df.columns
                    else meta_df.to_dict("index")
                )
                if meta_df is not None and not meta_df.empty
                else {}
            )
            if records:
                fallback = None if all(inst in records for inst in instruments) else _default_start()
                resolved_dates = [
                    r
                    for inst in instruments
                    if (r := (_from_cal(cal.for_instrument(records[inst])) if inst in records else fallback)) is not None
                ]
                if resolved_dates:
                    return min(resolved_dates)
        return _default_start() or factor_obj.start_date


def build_slot_history_clock(factor_obj, target_clock: pd.DataFrame) -> pd.DataFrame:
    """Return slot clock over [fetch_start_date, end_date] when warmup_sessions > 0."""
    if resolve_warmup_sessions(factor_obj) <= 0:
        return target_clock
    fetch_start = resolve_warmup_start_date(factor_obj)
    orig_start = factor_obj.start_date
    if pd.Timestamp(fetch_start).normalize() >= pd.Timestamp(orig_start).normalize():
        return target_clock
    factor_obj.start_date = fetch_start
    try:
        return factor_obj._slot_clock()
    finally:
        factor_obj.start_date = orig_start


def extract_day_slice(normalized: pd.DataFrame, target_day: pd.Timestamp) -> pd.DataFrame:
    if normalized.empty:
        return normalized
    return normalized.loc[normalized.index.normalize() == _tz_like(target_day, getattr(normalized.index, "tz", None))]


def _set_ctx_raw(factor_obj, frame: object) -> None:
    try: factor_obj.last_raw_data = frame
    except Exception: pass


@contextmanager
def _preserved_ctx_raw(factor_obj):
    sentinel = object()
    orig = getattr(factor_obj, "__dict__", {}).get("last_raw_data", sentinel)
    try:
        yield
    finally:
        if orig is not sentinel:
            _set_ctx_raw(factor_obj, orig)
        elif hasattr(factor_obj, "__dict__"):
            factor_obj.__dict__.pop("last_raw_data", None)


def _timed(acc: list[float], idx: int, fn: Callable, *args):
    t0 = time.perf_counter()
    try: return fn(*args)
    finally: acc[idx] += time.perf_counter() - t0


def _align_pair(orig_pair, lo: pd.Timestamp, hi: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    tz0 = pd.Timestamp(orig_pair[0]).tzinfo if (orig_pair and pd.notna(orig_pair[0])) else None
    tz1 = pd.Timestamp(orig_pair[1]).tzinfo if (orig_pair and len(orig_pair) > 1 and pd.notna(orig_pair[1])) else tz0
    return (_tz_like(lo, tz0), _tz_like(hi, tz1))


def _clip_coverage_attrs(attrs: dict, slice_df: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """Rebuild raw_coverage_* metadata strictly from actual observed rows in slice_df."""
    del as_of
    if not any(k in attrs for k in _COV_KEYS):
        return attrs
    out = {k: v for k, v in attrs.items() if k not in _COV_KEYS}
    t_col = next((c for c in ("date", "timestamp_utc") if c in slice_df.columns), None)
    if slice_df.empty or t_col is None:
        return out
    d_vals = pd.to_datetime(slice_df[t_col])
    for k, bnd in (("raw_coverage_start_utc", d_vals.min()), ("raw_coverage_end_utc", d_vals.max())):
        if k in attrs and pd.notna(attrs[k]) and pd.notna(bnd):
            out[k] = _tz_like(pd.Timestamp(bnd), pd.Timestamp(attrs[k]).tzinfo)
    col = next((c for c in ("code", "stock_code", "instrument_id") if c in slice_df.columns), None)
    if col is None:
        return out
    inst_bounds = {k: (pd.Timestamp(lo), pd.Timestamp(hi)) for k, lo, hi in d_vals.groupby(slice_df[col], sort=False).agg(["min", "max"]).itertuples(name=None)}
    orig_inst, orig_key = attrs.get("raw_coverage_by_instrument"), attrs.get("raw_coverage_by_key")
    if isinstance(orig_inst, dict):
        out["raw_coverage_by_instrument"] = {inst: _align_pair(orig_inst.get(inst), lo, hi) for inst, (lo, hi) in inst_bounds.items()}
    if isinstance(orig_key, dict):
        if "frequency" in slice_df.columns:
            out["raw_coverage_by_key"] = {key: _align_pair(orig_key.get(key) or (orig_inst or {}).get(key[0]), pd.Timestamp(lo), pd.Timestamp(hi)) for key, lo, hi in d_vals.groupby([slice_df[col], slice_df["frequency"]], sort=False).agg(["min", "max"]).itertuples(name=None)}
        else:
            out["raw_coverage_by_key"] = {k: _align_pair(orig_key.get(k), *inst_bounds[k[0] if isinstance(k, tuple) else k]) for k in orig_key if (k[0] if isinstance(k, tuple) else k) in inst_bounds}
    return out


def iter_pit_slices(raw_data: pd.DataFrame, raw_days: pd.Series, target_days: list[pd.Timestamp], pit_window: Optional[int], *, shared_days: Optional[list[pd.Timestamp]] = None):
    """Yield (target_day, isolated_slice_df) using optional shared trading-day axis."""
    ordered = shared_days if shared_days is not None else target_days
    pos = {d: i for i, d in enumerate(ordered)} if pit_window is not None else {}
    raw_attrs = {k: v for k, v in (getattr(raw_data, "attrs", {}) or {}).items() if k != "_sorted_by_code_date"}
    for idx, target_day in enumerate(target_days):
        mask = ((raw_days >= ordered[max(0, pos.get(target_day, idx) - pit_window + 1)]) & (raw_days <= target_day)) if pit_window is not None else (raw_days <= target_day)
        slice_df = raw_data.loc[mask].copy(deep=True)
        slice_df.attrs = dict(raw_attrs)
        yield target_day, slice_df


def apply_pit_with_as_of(apply_pit_fn: Callable[[pd.DataFrame], pd.DataFrame], slice_df: pd.DataFrame, as_of: Optional[pd.Timestamp]) -> pd.DataFrame:
    adjusted = apply_pit_fn(slice_df)
    if as_of is not None and hasattr(adjusted, "attrs"):
        adjusted.attrs = _clip_coverage_attrs({**(getattr(adjusted, "attrs", {}) or {}), "pit_as_of": as_of}, adjusted, as_of)
    return adjusted


def apply_pit_window_at(factor_obj, window_data: pd.DataFrame, as_of: pd.Timestamp, pit_window: Optional[int]) -> pd.DataFrame:
    if pit_window is not None and "date" in window_data.columns:
        win_days = pd.to_datetime(window_data["date"], errors="raise").dt.normalize()
        unique_days = sorted(win_days.unique())
        if len(unique_days) > pit_window:
            window_data = window_data.loc[win_days >= unique_days[-pit_window]].copy()
    return apply_pit_with_as_of(factor_obj._apply_pit_adjustment, window_data, as_of)


def replay_pit_panel(factor_obj, factor_base_cls: type, raw_data: pd.DataFrame, *, metrics: Optional[dict] = None, shared_days: Optional[list[pd.Timestamp]] = None) -> pd.DataFrame:
    """Evaluate a panel factor under Gate-verified windowed, one_pass, same-anchor, or day-by-day PIT."""
    mode, effective_window, _ = resolve_panel_pit_execution_plan(factor_obj, factor_base_cls)
    _set_mode_metrics(metrics, mode, effective_window)
    if raw_data.empty:
        return pd.DataFrame()
    acc = [0.0, 0.0, 0]
    with _preserved_ctx_raw(factor_obj):
        if "date" not in raw_data.columns:
            return _eval_panel_slice(factor_obj, factor_base_cls, raw_data.copy(deep=True), None, acc, metrics)
        raw_dates = pd.to_datetime(raw_data["date"], errors="raise")
        raw_days = raw_dates.dt.normalize()
        all_days = list(pd.DatetimeIndex(sorted(raw_days.unique())))
        warmup_sessions = resolve_warmup_sessions(factor_obj)
        if warmup_sessions > 0:
            tz = getattr(all_days[0], "tzinfo", None)
            out_start = _tz_like(pd.Timestamp(factor_obj.start_date).normalize(), tz)
            out_end = _tz_like(pd.Timestamp(factor_obj.end_date).normalize(), tz)
            target_days = [d for d in all_days if out_start <= d <= out_end]
            if not target_days:
                return pd.DataFrame()
        else:
            target_days = all_days
        raw_attrs = {k: v for k, v in (getattr(raw_data, "attrs", {}) or {}).items() if k != "_sorted_by_code_date"}
        day_positions = _build_day_positions(raw_days)
        min_rows = int(getattr(factor_obj, "MIN_REQUIRED_ROWS", 0) or 0)
        lt_min_days = _lt_min_rows_days(
            raw_days, all_days, min_rows, target_set=(set(target_days) if warmup_sessions > 0 else None),
        )
        if mode == "one_pass":
            # Option A: one_pass has no explicit pit_window, so runtime fallbacks keep full prefix.
            effective_window = None
            if len(target_days) > 1 and lt_min_days:
                mode = "same_anchor_pit_replay" if _uses_default_pit_adjustment(factor_obj, factor_base_cls) else "pit_replay"
                _set_mode_metrics(metrics, mode, None)
            else:
                res = _run_panel_one_pass(
                    factor_obj, factor_base_cls, raw_data, day_positions, all_days, target_days, raw_attrs, acc, metrics,
                )
                if res is not None:
                    if acc[2] != 1:
                        _set_mode_metrics(metrics, "pit_replay", None)
                    return res
                mode = "pit_replay"
                _set_mode_metrics(metrics, mode, None)
        return _run_panel_segments(
            factor_obj, factor_base_cls, raw_data, raw_dates, raw_days, day_positions, all_days, target_days, raw_attrs,
            mode=mode, effective_window=effective_window, shared_days=shared_days,
            lt_min_days=lt_min_days, acc=acc, metrics=metrics,
        )


def _uses_default_pit_adjustment(factor_obj, factor_base_cls: type) -> bool:
    return (
        getattr(type(factor_obj), "_apply_pit_adjustment", None) is getattr(factor_base_cls, "_apply_pit_adjustment", None)
        and "_apply_pit_adjustment" not in getattr(factor_obj, "__dict__", {})
    )


def _set_mode_metrics(metrics: Optional[dict], mode: str, effective_window: Optional[int]) -> None:
    if metrics is None:
        return
    metrics["pit_execution_mode"] = mode
    if mode == "windowed_pit_replay" and effective_window is not None:
        metrics["effective_pit_window"] = effective_window
    else:
        metrics.pop("effective_pit_window", None)


def _resolve_panel_pit_plan(factor_obj) -> tuple[Optional[int], Optional[int], object, bool]:
    contract = effective_factor_contract(factor_obj)
    strict_window = explicit_pit_window(factor_obj)
    one_pass_ok = (
        contract.price_scale_invariant is not False
        and getattr(factor_obj, "_causal_gate_passed", None) is True
        and getattr(factor_obj, "_causal_gate_price_scale_invariant", None) is True
    )
    return contract.lookback_sessions, strict_window, contract, one_pass_ok


def resolve_panel_pit_execution_plan(factor_obj, factor_base_cls: type) -> tuple[str, Optional[int], object]:
    """Resolve panel PIT execution mode, effective lookback window, and validated FactorContract."""
    effective_window, strict_window, contract, one_pass_ok = _resolve_panel_pit_plan(factor_obj)
    if not getattr(factor_obj, "pit_enabled", False):
        return "unadjusted", effective_window, contract
    gate_passed = getattr(factor_obj, "_causal_gate_passed", None) is True
    if strict_window is not None:
        return "windowed_pit_replay", strict_window, contract
    if one_pass_ok:
        return "one_pass", effective_window, contract
    if effective_window is not None:
        return "windowed_pit_replay", effective_window, contract
    if gate_passed and _uses_default_pit_adjustment(factor_obj, factor_base_cls):
        return "same_anchor_pit_replay", None, contract
    return "pit_replay", None, contract


def enrich_panel_provenance(
    factor_obj, factor_base_cls: type, provenance: dict, metrics: Optional[dict] = None,
) -> tuple[str, Optional[int], object]:
    """Attach validated FactorContract and resolved PIT mode to provenance and metrics."""
    mode, effective_window, contract = resolve_panel_pit_execution_plan(factor_obj, factor_base_cls)
    provenance["factor_contract"] = contract.as_cache_dict()
    if (warmup := resolve_warmup_sessions(factor_obj)) > 0:
        provenance["warmup_sessions"] = warmup
    if getattr(factor_obj, "pit_enabled", False):
        _set_mode_metrics(provenance, mode, effective_window)
        if isinstance(metrics, dict):
            _set_mode_metrics(metrics, mode, effective_window)
    return mode, effective_window, contract


def sync_panel_provenance(provenance: dict, metrics: Optional[dict]) -> None:
    """Synchronize provenance with the actual executed PIT mode after any fallback."""
    if not isinstance(metrics, dict) or "pit_execution_mode" not in metrics:
        return
    _set_mode_metrics(provenance, metrics["pit_execution_mode"], metrics.get("effective_pit_window"))


def _eval_panel_slice(
    factor_obj, factor_base_cls: type, slice_df: pd.DataFrame, as_of: Optional[pd.Timestamp],
    acc: list[float], metrics: Optional[dict],
) -> pd.DataFrame:
    try:
        adj = _timed(acc, 0, apply_pit_with_as_of, factor_obj._apply_pit_adjustment, slice_df, as_of)
    finally:
        if metrics is not None:
            metrics["pit_seconds"] = acc[0]
    _set_ctx_raw(factor_obj, adj)
    try:
        acc[2] += 1
        out = _timed(acc, 1, factor_obj.calculate_factor, adj)
    finally:
        if metrics is not None:
            metrics["calculate_seconds"] = acc[1]
    return factor_base_cls._normalize_factor_dataframe(out, adj)


def _build_day_positions(raw_days: pd.Series) -> dict[pd.Timestamp, np.ndarray]:
    if raw_days.empty:
        return {}
    day_codes, uniques = pd.factorize(raw_days, sort=False)
    order = np.argsort(day_codes, kind="mergesort")
    sorted_codes = day_codes[order]
    splits = np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1
    starts = np.concatenate(([0], splits))
    groups = np.split(order, splits)
    return {uniques[sorted_codes[s]]: g for s, g in zip(starts, groups)}


def _slice_days_frame(
    raw_data: pd.DataFrame, day_positions: dict[pd.Timestamp, np.ndarray],
    target_days: list[pd.Timestamp], win_start: Optional[pd.Timestamp],
    end_day: pd.Timestamp, raw_attrs: dict,
) -> pd.DataFrame:
    tz = getattr(target_days[0], "tzinfo", None) if target_days else None
    lo = 0 if win_start is None else bisect_left(target_days, _tz_like(win_start, tz))
    hi = bisect_right(target_days, _tz_like(end_day, tz))
    chunks = [day_positions[d] for d in target_days[lo:hi] if d in day_positions]
    if not chunks:
        slc = raw_data.iloc[:0].copy(deep=True)
    else:
        idx = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        if len(chunks) > 1 and len(idx) > 1 and not bool((idx[1:] >= idx[:-1]).all()):
            idx = np.sort(idx)
        slc = raw_data.iloc[idx].copy(deep=True)
    slc.attrs = dict(raw_attrs)
    return slc


def _lt_min_rows_days(
    raw_days: pd.Series, all_days: list[pd.Timestamp], min_rows: int, *, target_set: Optional[set[pd.Timestamp]] = None,
) -> list[pd.Timestamp]:
    if min_rows <= 0:
        return []
    counts = raw_days.value_counts().to_dict()
    cum = 0
    lt_days: list[pd.Timestamp] = []
    for d in all_days:
        cum += int(counts.get(d, 0))
        if cum < min_rows and (target_set is None or d in target_set):
            lt_days.append(d)
    return lt_days


def _is_target_only_omission(
    factor_obj, factor_base_cls: type, raw_data: pd.DataFrame, day_positions: dict[pd.Timestamp, np.ndarray],
    axis_days: list[pd.Timestamp], seg_days: list[pd.Timestamp], norm: pd.DataFrame, raw_attrs: dict,
    win_start: Optional[pd.Timestamp], acc: list[float], metrics: Optional[dict],
) -> bool:
    if len(seg_days) <= 1 or norm.empty:
        return False
    tz = getattr(norm.index, "tz", None)
    norm_days = norm.index.normalize()
    if not set(norm_days).issubset({_tz_like(seg_days[-1], tz)}):
        return False
    probe_day = seg_days[-2]
    probe_slc = _slice_days_frame(raw_data, day_positions, axis_days, win_start, probe_day, raw_attrs)
    probe_norm = _eval_panel_slice(factor_obj, factor_base_cls, probe_slc, probe_day, acc, metrics)
    return not extract_day_slice(probe_norm, probe_day).empty


def _run_panel_one_pass(
    factor_obj, factor_base_cls: type, raw_data: pd.DataFrame, day_positions: dict[pd.Timestamp, np.ndarray],
    all_days: list[pd.Timestamp], target_days: list[pd.Timestamp], raw_attrs: dict, acc: list[float], metrics: Optional[dict],
) -> Optional[pd.DataFrame]:
    full_copy = raw_data.copy(deep=True)
    full_copy.attrs = dict(raw_attrs)
    norm = _eval_panel_slice(factor_obj, factor_base_cls, full_copy, target_days[-1], acc, metrics)
    if norm.empty:
        return pd.DataFrame()
    if _is_target_only_omission(factor_obj, factor_base_cls, raw_data, day_positions, all_days, target_days, norm, raw_attrs, None, acc, metrics):
        return None
    tz = getattr(norm.index, "tz", None)
    allowed_tz = pd.DatetimeIndex([_tz_like(d, tz) for d in target_days])
    out = norm.loc[norm.index.normalize().isin(allowed_tz)]
    if out.empty:
        return pd.DataFrame()
    res = out.sort_index()
    res.index = res.index.rename("date")
    return res


def _factor_change_break_days(
    raw_data: pd.DataFrame, raw_days: pd.Series, raw_dates: pd.Series, factor_obj,
) -> tuple[set[pd.Timestamp], bool]:
    slot = getattr(factor_obj, "slot", None)
    feed = slot.bar_feed if slot is not None else None
    if getattr(feed, "uses_factor_adjusted_pricing", None) is False:
        return set(), True
    factor_col = getattr(factor_obj, "pit_factor_column", "factor")
    stock_col = "code" if "code" in raw_data.columns else ("stock_code" if "stock_code" in raw_data.columns else None)
    if stock_col is None:
        return set(), False
    if factor_col not in raw_data.columns:
        has_adj = any(f in raw_data.columns for f in (*ADJUSTABLE_PRICE_FIELDS, "volume"))
        return set(), (not has_adj)
    numeric_f, invalid_f = _coerce_positive_factors(raw_data[factor_col])
    observed, _ = _observed_mask(raw_data)
    if (invalid_f & observed).any():
        return set(), False
    valid_mask = ~(invalid_f | ~observed)
    if not valid_mask.any():
        return set(), True
    f_df = pd.DataFrame({
        "_day": raw_days.loc[valid_mask],
        "_date": raw_dates.loc[valid_mask],
        "_code": raw_data.loc[valid_mask, stock_col],
        "_f": numeric_f.loc[valid_mask],
    }).sort_values(["_code", "_date"], kind="mergesort")
    prev_f = f_df.groupby("_code", sort=False, observed=True, dropna=False)["_f"].shift(1)
    changed = prev_f.notna() & (f_df["_f"] != prev_f)
    return set(f_df.loc[changed, "_day"].tolist()), True


def _run_panel_segments(
    factor_obj, factor_base_cls: type, raw_data: pd.DataFrame, raw_dates: pd.Series,
    raw_days: pd.Series, day_positions: dict[pd.Timestamp, np.ndarray],
    all_days: list[pd.Timestamp], target_days: list[pd.Timestamp], raw_attrs: dict, *,
    mode: str, effective_window: Optional[int], shared_days: Optional[list[pd.Timestamp]],
    lt_min_days: list[pd.Timestamp], acc: list[float], metrics: Optional[dict],
) -> pd.DataFrame:
    if effective_window is not None:
        ordered = shared_days if shared_days is not None else all_days
        pos = {d: i for i, d in enumerate(ordered)}
        win_starts: list[Optional[pd.Timestamp]] = [
            ordered[max(0, pos.get(d, i) - effective_window + 1)] for i, d in enumerate(target_days)
        ]
    else:
        win_starts = [None] * len(target_days)

    allow_collapse = (
        mode in ("windowed_pit_replay", "same_anchor_pit_replay")
        and getattr(factor_obj, "_causal_gate_passed", None) is True
        and _uses_default_pit_adjustment(factor_obj, factor_base_cls)
    )
    break_days: set[pd.Timestamp] = set()
    if allow_collapse:
        break_days, ok_collapse = _factor_change_break_days(raw_data, raw_days, raw_dates, factor_obj)
        allow_collapse = ok_collapse

    lt_min_set = set(lt_min_days)
    segments: list[tuple[Optional[pd.Timestamp], list[pd.Timestamp]]] = []
    prev_lt_min = False
    for ws, d in zip(win_starts, target_days):
        is_lt_min = d in lt_min_set
        if not allow_collapse or not segments or ws != segments[-1][0] or d in break_days or is_lt_min or prev_lt_min:
            segments.append((ws, [d]))
        else:
            segments[-1][1].append(d)
        prev_lt_min = is_lt_min

    day_outputs: list[pd.DataFrame] = []
    collapsed_multi = False
    fell_back_target_only = False
    for ws, seg_days in segments:
        d_b = seg_days[-1]
        slc = _slice_days_frame(raw_data, day_positions, all_days, ws, d_b, raw_attrs)
        norm = _eval_panel_slice(factor_obj, factor_base_cls, slc, d_b, acc, metrics)
        if norm.empty:
            continue
        if len(seg_days) == 1:
            if not (s := extract_day_slice(norm, d_b)).empty:
                day_outputs.append(s)
            continue
        if _is_target_only_omission(factor_obj, factor_base_cls, raw_data, day_positions, all_days, seg_days, norm, raw_attrs, ws, acc, metrics):
            fell_back_target_only = True
            for d in seg_days[:-1]:
                s_d = _slice_days_frame(raw_data, day_positions, all_days, ws, d, raw_attrs)
                if not (day_s := extract_day_slice(_eval_panel_slice(factor_obj, factor_base_cls, s_d, d, acc, metrics), d)).empty:
                    day_outputs.append(day_s)
            if not (day_b := extract_day_slice(norm, d_b)).empty:
                day_outputs.append(day_b)
            continue
        collapsed_multi = True
        tz = getattr(norm.index, "tz", None)
        seg_tz = pd.DatetimeIndex([_tz_like(d, tz) for d in seg_days])
        seg_out = norm.loc[norm.index.normalize().isin(seg_tz)]
        if not seg_out.empty:
            day_outputs.append(seg_out)

    if mode == "same_anchor_pit_replay" and not collapsed_multi and len(target_days) > 1:
        _set_mode_metrics(metrics, "pit_replay", None)

    if not day_outputs:
        return pd.DataFrame()
    res = pd.concat(day_outputs, axis=0).sort_index()
    res.index = res.index.rename("date")
    return res


replay_ashare_pit_panel = replay_pit_panel


def _attrs_equal(a: object, b: object) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    try:
        eq = a == b
        return bool(eq) if isinstance(eq, (bool, np.bool_)) else False
    except Exception:
        return False


def _merge_cov_pair(prev: tuple, cur: tuple) -> tuple:
    lo = min((v for v in (prev[0], cur[0]) if pd.notna(v)), default=pd.NaT)
    hi = max((v for v in (prev[1], cur[1]) if pd.notna(v)), default=pd.NaT)
    return (lo, hi)


def concat_prepared_parts(
    parts: list[pd.DataFrame],
    *,
    source_attrs_list: Optional[list[dict]] = None,
    as_of: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Concatenate prepared stock chunks while preserving scale, pit_as_of, and merged coverage."""
    if not parts:
        return pd.DataFrame()
    if source_attrs_list is not None and len(source_attrs_list) != len(parts):
        raise ValueError("source_attrs_list length must match parts")

    src_list = [dict(s or {}) for s in source_attrs_list] if source_attrs_list is not None else [{} for _ in parts]
    part_attrs_list = [dict(getattr(p, "attrs", None) or {}) for p in parts]

    scale_probes = []
    for part, p_attrs, s_attrs in zip(parts, part_attrs_list, src_list):
        if part.empty:
            continue
        if any(k in p_attrs and p_attrs[k] is not None for k in _SCALE_ATTRS):
            p_probe = pd.DataFrame({"_": [0]})
            p_probe.attrs = {k: p_attrs[k] for k in _SCALE_ATTRS if k in p_attrs}
            resolve_price_scale(p_probe)
        eff_scale = {
            k: p_attrs[k] if (k in p_attrs and p_attrs[k] is not None) else s_attrs[k]
            for k in _SCALE_ATTRS
            if (k in p_attrs and p_attrs[k] is not None) or (k in s_attrs and s_attrs[k] is not None)
        }
        probe = pd.DataFrame({"_": [0]})
        probe.attrs = eff_scale
        scale_probes.append(probe)
    merged_attrs: dict = collect_adjustment_attrs(scale_probes) if scale_probes else {}

    cov_by_inst: dict = {}
    cov_by_key: dict = {}
    has_inst = has_key = has_start = has_end = False
    starts, ends = [], []
    for p_attrs, s_attrs in zip(part_attrs_list, src_list):
        inst_src = p_attrs.get("raw_coverage_by_instrument")
        if not isinstance(inst_src, dict):
            inst_src = s_attrs.get("raw_coverage_by_instrument")
        if isinstance(inst_src, dict):
            has_inst = True
            for inst, pair in inst_src.items():
                cov_by_inst[inst] = _merge_cov_pair(cov_by_inst[inst], pair) if inst in cov_by_inst else pair

        key_src = p_attrs.get("raw_coverage_by_key")
        if not isinstance(key_src, dict):
            key_src = s_attrs.get("raw_coverage_by_key")
        if isinstance(key_src, dict):
            has_key = True
            for key, pair in key_src.items():
                cov_by_key[key] = _merge_cov_pair(cov_by_key[key], pair) if key in cov_by_key else pair

        if "raw_coverage_start_utc" in p_attrs or "raw_coverage_start_utc" in s_attrs:
            has_start = True
            start_val = p_attrs.get("raw_coverage_start_utc")
            if pd.isna(start_val):
                start_val = s_attrs.get("raw_coverage_start_utc")
            if pd.notna(start_val):
                starts.append(start_val)

        if "raw_coverage_end_utc" in p_attrs or "raw_coverage_end_utc" in s_attrs:
            has_end = True
            end_val = p_attrs.get("raw_coverage_end_utc")
            if pd.isna(end_val):
                end_val = s_attrs.get("raw_coverage_end_utc")
            if pd.notna(end_val):
                ends.append(end_val)
    if has_inst:
        merged_attrs["raw_coverage_by_instrument"] = cov_by_inst
    if has_key:
        merged_attrs["raw_coverage_by_key"] = cov_by_key
    if has_start:
        merged_attrs["raw_coverage_start_utc"] = min(starts) if starts else pd.NaT
    if has_end:
        merged_attrs["raw_coverage_end_utc"] = max(ends) if ends else pd.NaT

    if as_of is not None:
        merged_attrs["pit_as_of"] = as_of
    else:
        anchors = []
        for p_attrs, s_attrs in zip(part_attrs_list, src_list):
            val = p_attrs["pit_as_of"] if "pit_as_of" in p_attrs else s_attrs.get("pit_as_of")
            if val is not None:
                anchors.append(val)
        if anchors and all(_attrs_equal(anchors[0], a) for a in anchors[1:]):
            merged_attrs["pit_as_of"] = anchors[0]

    custom_values: dict[str, list] = {}
    for p_attrs, s_attrs in zip(part_attrs_list, src_list):
        merged_chunk_custom = {
            **{k: v for k, v in s_attrs.items() if k not in _MANAGED_PREPARED_ATTRS},
            **{k: v for k, v in p_attrs.items() if k not in _MANAGED_PREPARED_ATTRS},
        }
        for k, v in merged_chunk_custom.items():
            custom_values.setdefault(k, []).append(v)
    for k, vals in custom_values.items():
        if all(_attrs_equal(vals[0], v) for v in vals[1:]):
            merged_attrs[k] = vals[0]

    clean_parts = []
    for part in parts:
        shallow = part.copy(deep=False)
        if hasattr(shallow, "attrs"):
            shallow.attrs = {}
        clean_parts.append(shallow)
    merged = pd.concat(clean_parts, ignore_index=True)
    merged.attrs = merged_attrs
    return merged


def run_prepared_pit_stock_chunks(
    factor_obj, stocks: list[str], chunk_size: int,
    prepare_chunk: Callable[[pd.DataFrame], pd.DataFrame], calculate_prepared: Callable[[pd.DataFrame], pd.DataFrame],
    normalize_fn: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame], capture_inputs_fn: Callable, frame_digest_fn: Callable,
    managed_output_fn: Callable,
    *, mode: str, min_total_rows: int,
) -> pd.DataFrame:
    """Two-stage PIT-safe chunked execution with single DB read, O(S*D) managed raw staging, and day-by-day release."""
    orig_stocks, orig_dyn, orig_mode = factor_obj.all_stocks, factor_obj.use_dynamic_pool, factor_obj.dynamic_pool_mode
    acc, raw_rows, prepared_rows, peak_mb, started = [0.0, 0.0, 0.0, 0.0], 0, 0, 0.0, time.perf_counter()
    chunk_day_counts, input_hashes, all_days_set, prepared_parts, prepared_source_attrs, chunk_specs = [], [], set(), [], [], []
    single_day_preps: dict[tuple[int, pd.Timestamp], tuple[dict, pd.DataFrame]] = {}
    factor_obj.last_performance_metrics = {}
    def _prep_step(raw_slice, t_day):
        adj = _timed(acc, 1, apply_pit_with_as_of, factor_obj._apply_pit_adjustment, raw_slice, t_day)
        adj_attrs = dict(getattr(adj, "attrs", None) or {})
        _set_ctx_raw(factor_obj, adj)
        return adj_attrs, _timed(acc, 2, prepare_chunk, adj)
    with _preserved_ctx_raw(factor_obj):
        try:
            effective_window, strict_window, _, one_pass_ok = _resolve_panel_pit_plan(factor_obj)
            pit_window = strict_window if strict_window is not None else (None if one_pass_ok else effective_window)
            factor_obj.use_dynamic_pool, factor_obj.dynamic_pool_mode = False, "factor"
            with managed_output_fn(None, "pit-prepared-chunks", kind="temporary") as (scratch_dir, _lease_fd):
                for c_idx, offset in enumerate(range(0, len(stocks), chunk_size)):
                    c_stocks = stocks[offset:offset + chunk_size]
                    factor_obj.all_stocks = c_stocks
                    raw_data = _timed(acc, 0, factor_obj._get_raw_data_for_factor)
                    if raw_data.empty: continue
                    input_hashes.append(frame_digest_fn(raw_data)); raw_rows += len(raw_data)
                    peak_mb = max(peak_mb, float(raw_data.memory_usage(deep=True).sum() / 1024**2))
                    if "date" not in raw_data.columns:
                        adj_attrs, prep = _prep_step(raw_data, None)
                        if not prep.empty:
                            prepared_rows += len(prep)
                            prepared_parts.append(prep)
                            prepared_source_attrs.append(adj_attrs)
                        continue
                    raw_days = pd.to_datetime(raw_data["date"], errors="raise").dt.normalize()
                    counts = raw_days.value_counts().to_dict(); chunk_day_counts.append(counts); all_days_set.update(counts.keys())
                    if len(counts) == 1:
                        only_day = next(iter(counts.keys()))
                        adj_attrs_0, prep_0 = _prep_step(raw_data, only_day)
                        if not prep_0.empty:
                            prepared_rows += len(prep_0)
                        single_day_preps[(c_idx, only_day)] = (adj_attrs_0, prep_0)
                        del prep_0
                    rp = Path(scratch_dir) / f"raw_c{c_idx}.pkl"; raw_data.to_pickle(rp)
                    chunk_specs.append((c_idx, c_stocks, rp))
                    del raw_data, raw_days
                if raw_rows < min_total_rows: return pd.DataFrame()
                factor_obj.all_stocks = orig_stocks
                provenance = {"factor_input_sha256_by_chunk": input_hashes, "declared_params": capture_inputs_fn(factor_obj)}
                warmup_sessions = resolve_warmup_sessions(factor_obj)
                if not chunk_specs:
                    if not prepared_parts: return pd.DataFrame()
                    prep_all = concat_prepared_parts(prepared_parts, source_attrs_list=prepared_source_attrs, as_of=None)
                    _set_ctx_raw(factor_obj, prep_all)
                    values = _timed(acc, 3, calculate_prepared, prep_all)
                    if warmup_sessions > 0:
                        values = clip_frame_to_window(values, factor_obj.start_date, factor_obj.end_date)
                    values.attrs["factor_input_fingerprint"] = provenance; return values
                all_days = list(pd.DatetimeIndex(sorted(all_days_set)))
                out_start = out_end = None
                if warmup_sessions > 0 and all_days:
                    tz = getattr(all_days[0], "tzinfo", None)
                    out_start = _tz_like(pd.Timestamp(factor_obj.start_date).normalize(), tz)
                    out_end = _tz_like(pd.Timestamp(factor_obj.end_date).normalize(), tz)
                day_outputs = []
                for idx, target_day in enumerate(all_days):
                    if out_start is not None and (target_day < out_start or target_day > out_end): continue
                    win_start = all_days[max(0, idx - pit_window + 1)] if pit_window is not None else None
                    win_raw = sum(c for cnts in chunk_day_counts for d, c in cnts.items() if d <= target_day and (win_start is None or d >= win_start))
                    if win_raw < min_total_rows: continue
                    parts_t, source_attrs_t = [], []
                    for c_idx, c_stocks, rp in chunk_specs:
                        cached_single = single_day_preps.pop((c_idx, target_day), None)
                        if cached_single is not None:
                            adj_attrs, prep_c = cached_single
                            if not prep_c.empty:
                                parts_t.append(prep_c)
                                source_attrs_t.append(adj_attrs)
                            continue
                        r_df = pd.read_pickle(rp)
                        r_days = pd.to_datetime(r_df["date"], errors="raise").dt.normalize()
                        mask = (r_days <= target_day) if win_start is None else ((r_days >= win_start) & (r_days <= target_day))
                        if mask.any():
                            r_slice = r_df.loc[mask].copy(deep=True)
                            if hasattr(r_df, "attrs") and r_df.attrs:
                                r_slice.attrs = {k: v for k, v in r_df.attrs.items() if k != "_sorted_by_code_date"}
                            del r_df, r_days
                            factor_obj.all_stocks = c_stocks
                            adj_attrs, prep_c = _prep_step(r_slice, target_day)
                            if not prep_c.empty:
                                parts_t.append(prep_c)
                                source_attrs_t.append(adj_attrs)
                        else:
                            del r_df, r_days
                    factor_obj.all_stocks = orig_stocks
                    if not parts_t: continue
                    prep_t = concat_prepared_parts(parts_t, source_attrs_list=source_attrs_t, as_of=target_day)
                    prepared_rows = max(prepared_rows, len(prep_t))
                    _set_ctx_raw(factor_obj, prep_t)
                    out_t = _timed(acc, 3, calculate_prepared, prep_t)
                    if out_t is not None and not out_t.empty:
                        if not (day_slc := extract_day_slice(out_t if isinstance(out_t.index, pd.DatetimeIndex) else normalize_fn(out_t, prep_t), target_day)).empty:
                            day_outputs.append(day_slc)
                if not day_outputs: return pd.DataFrame()
                values = pd.concat(day_outputs, axis=0).sort_index(); values.index = values.index.rename("date")
                values.attrs["factor_input_fingerprint"] = provenance; return values
        finally:
            factor_obj.all_stocks, factor_obj.use_dynamic_pool, factor_obj.dynamic_pool_mode = orig_stocks, orig_dyn, orig_mode
            factor_obj.last_performance_metrics = {
                "stock_chunk_mode": mode, "stock_chunk_size": chunk_size, "raw_rows": raw_rows, "prepared_rows": prepared_rows,
                "peak_chunk_raw_memory_mb": peak_mb, "raw_fetch_seconds": acc[0], "pit_seconds": acc[1],
                "prepare_seconds": acc[2], "calculate_seconds": acc[3], "total_seconds": time.perf_counter() - started,
            }


def eval_pit_rebalance_once(factor_obj, factor_base_cls: type, window_data: pd.DataFrame, factor_date: pd.Timestamp, pit_window: Optional[int]) -> pd.DataFrame:
    with _preserved_ctx_raw(factor_obj):
        adj = apply_pit_window_at(factor_obj, window_data, factor_date, pit_window)
        _set_ctx_raw(factor_obj, adj)
        return factor_base_cls._normalize_factor_dataframe(factor_obj.calculate_factor(adj), adj)


def eval_pit_rebalance_last_available(
    factor_obj,
    factor_base_cls: type,
    window_data: pd.DataFrame,
    factor_date: pd.Timestamp,
    pit_window: Optional[int],
    pool_stocks: list[str],
):
    """Fallback for rebalance_only PIT: re-anchor strictly at each candidate day < factor_date."""
    if window_data.empty or "date" not in window_data.columns:
        return None
    win_days = pd.to_datetime(window_data["date"], errors="raise").dt.normalize()
    cutoff = _tz_like(factor_date, getattr(win_days.dt, "tz", None))
    cand_days = sorted((d for d in win_days.unique() if d < cutoff), reverse=True)
    raw_attrs = {k: v for k, v in (getattr(window_data, "attrs", None) or {}).items() if k != "_sorted_by_code_date"}
    for cand_day in cand_days:
        slice_le_cand = window_data.loc[win_days <= cand_day].copy(deep=True)
        slice_le_cand.attrs = dict(raw_attrs)
        cand_window = eval_pit_rebalance_once(factor_obj, factor_base_cls, slice_le_cand, cand_day, pit_window)
        if cand_window.empty:
            continue
        cand_dates = cand_window.index.normalize()
        if not cand_dates.is_unique:
            raise ValueError("因子输出按日期归一化后必须唯一：同一天不能有多行")
        cand_window = cand_window.set_axis(cand_dates, axis=0)
        cand_key = _tz_like(cand_day, getattr(cand_window.index, "tz", None))
        if cand_key in cand_window.index:
            return cand_key, cand_window.loc[cand_key].reindex(pool_stocks)
    return None


def append_pit_rebalance_daily(factor_obj, factor_base_cls: type, window_data: pd.DataFrame, pool_stocks: list[str], pit_window: Optional[int], period_start: pd.Timestamp, period_end: pd.Timestamp, result_end: pd.Timestamp, output_rows: list) -> None:
    with _preserved_ctx_raw(factor_obj):
        win_days = window_data["date"].dt.normalize()
        for target_day, slice_df in iter_pit_slices(window_data, win_days, list(pd.DatetimeIndex(sorted(win_days.unique()))), pit_window):
            if target_day < period_start or target_day >= period_end or target_day > result_end: continue
            adj = apply_pit_with_as_of(factor_obj._apply_pit_adjustment, slice_df, target_day); _set_ctx_raw(factor_obj, adj)
            fw = factor_base_cls._normalize_factor_dataframe(factor_obj.calculate_factor(adj), adj)
            if fw.empty: continue
            od = fw.index.normalize()
            if not od.is_unique: raise ValueError("因子输出按日期归一化后必须唯一：同一天不能有多行")
            day_out = fw.set_axis(od, axis=0).loc[od == target_day, fw.columns.intersection(pool_stocks)]
            if not day_out.empty: output_rows.append(day_out.reindex(columns=pool_stocks))


def append_pit_rebalance_only(
    factor_obj,
    factor_base_cls: type,
    window_data: pd.DataFrame,
    factor_date: pd.Timestamp,
    pit_window: Optional[int],
    pool_stocks: list[str],
    use_last_available: bool,
    output_rows: list,
) -> None:
    """Evaluate a rebalance_only PIT window at factor_date (or fallback) and append its row."""
    factor_window = eval_pit_rebalance_once(factor_obj, factor_base_cls, window_data, factor_date, pit_window)
    if not factor_window.empty:
        output_dates = factor_window.index.normalize()
        if not output_dates.is_unique:
            raise ValueError("因子输出按日期归一化后必须唯一：同一天不能有多行")
        factor_window = factor_window.set_axis(output_dates, axis=0)
    if not factor_window.empty and factor_date in factor_window.index:
        output_date = factor_date
        row = factor_window.loc[output_date].reindex(pool_stocks)
    elif not use_last_available:
        return
    else:
        hit = eval_pit_rebalance_last_available(
            factor_obj, factor_base_cls, window_data, factor_date, pit_window, pool_stocks,
        )
        if hit is None:
            return
        output_date, row = hit
    row.name = output_date
    output_rows.append(row)


def _utc_ns(series: pd.Series) -> np.ndarray:
    s = pd.to_datetime(series)
    return (s.dt.tz_convert("UTC").dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s).astype("datetime64[ns]").to_numpy(dtype=np.int64)


def _fast_bar_coverage(win_bars: pd.DataFrame, freq_canon: str, orig_attrs: dict, raw_coverage_attrs_fn: Callable) -> dict:
    coverage = {"raw_coverage_by_instrument": {}, "raw_coverage_by_key": {}}
    if not win_bars.empty:
        insts, times = win_bars["instrument_id"].to_numpy(), win_bars["timestamp_utc"]
        splits = np.flatnonzero(insts[1:] != insts[:-1])
        for s_idx, e_idx in zip(np.concatenate(([0], splits + 1)), np.concatenate((splits, [len(insts) - 1]))):
            inst = insts[s_idx]
            coverage["raw_coverage_by_instrument"][inst] = coverage["raw_coverage_by_key"][(inst, freq_canon)] = (times.iloc[s_idx], times.iloc[e_idx])
    return {**orig_attrs, **raw_coverage_attrs_fn(coverage)}


def replay_pit_bar_grid(factor_obj, full_bars: pd.DataFrame, full_raw_grid: pd.DataFrame, calendars: dict, *, bar_keys: Tuple[str, ...], adjust_grid_fn: Callable, raw_coverage_attrs_fn: Callable, remember_fn: Callable, bar_factor_frame_fn: Callable) -> pd.DataFrame:
    """Replay a Bar grid cutoff-by-cutoff under true backward PIT (RAW kept for price_adjustment='none')."""
    pit_window, key_cols = effective_pit_window(factor_obj), list(bar_keys)
    if full_raw_grid.empty: return full_raw_grid.iloc[:0][key_cols].assign(factor_value=pd.Series(dtype=float))
    cutoffs = list(pd.DatetimeIndex(pd.to_datetime(full_raw_grid["timestamp_utc"]).drop_duplicates().sort_values()))
    use_sess = pit_window is not None and "session_id" in full_raw_grid.columns
    sess_map = {s: i for i, s in enumerate(dict.fromkeys(full_raw_grid.sort_values("timestamp_utc")["session_id"].astype(str)))} if use_sess else {}
    row_sess = full_raw_grid["session_id"].astype(str).map(sess_map).to_numpy() if use_sess else None
    fb_s = full_bars.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort") if not full_bars.empty else full_bars
    bars_ns = _utc_ns(fb_s["timestamp_utc"]) if not fb_s.empty else np.empty(0, dtype=np.int64)
    bars_sess = fb_s["session_id"].astype(str).map(sess_map).to_numpy() if (use_sess and not fb_s.empty and "session_id" in fb_s.columns) else None
    orig_bar_attrs = {k: v for k, v in (getattr(full_bars, "attrs", {}) or {}).items() if k not in _COV_KEYS}
    freq_canon = factor_obj._frequency_route.frequency.canonical
    times_ns, insts_np, obs_np = _utc_ns(full_raw_grid["timestamp_utc"]), full_raw_grid["instrument_id"].to_numpy(), full_raw_grid["observed"].to_numpy()
    out_vals, row_lookup = np.full(len(full_raw_grid), np.nan, dtype=float), {(insts_np[i], int(times_ns[i])): i for i in range(len(full_raw_grid))}
    for cutoff in cutoffs:
        c_ns = int(cutoff.tz_convert("UTC").value if cutoff.tzinfo is not None else cutoff.tz_localize("UTC").value)
        g_mask = times_ns <= c_ns
        min_sess = max(0, int(row_sess[g_mask].max()) - pit_window + 1) if use_sess else 0
        if use_sess: g_mask = g_mask & (row_sess >= min_sess)
        b_mask = (bars_ns <= c_ns) & (bars_sess >= min_sess if (use_sess and bars_sess is not None) else True) if len(bars_ns) else np.empty(0, dtype=bool)
        slice_bars = fb_s.loc[b_mask].copy(deep=False) if len(bars_ns) else fb_s.iloc[:0].copy()
        slice_bars.attrs = _fast_bar_coverage(slice_bars, freq_canon, orig_bar_attrs, raw_coverage_attrs_fn)
        slice_grid = adjust_grid_fn(full_raw_grid.loc[g_mask].copy(deep=True), factor_column=factor_obj.pit_factor_column, pit_as_of=cutoff)
        if hasattr(slice_grid, "attrs"): slice_grid.attrs.update({k: slice_bars.attrs[k] for k in _COV_KEYS if k in slice_bars.attrs})
        remember_fn(factor_obj, slice_bars, slice_grid, calendars); factor_obj.last_raw_data = slice_grid
        step_values = bar_factor_frame_fn(factor_obj.calculate_factor(slice_grid))
        sv_ns = _utc_ns(step_values["timestamp_utc"]) if not step_values.empty else np.empty(0, dtype=np.int64)
        sv_i, sv_v, sg_ns, sg_i = step_values["instrument_id"].to_numpy(), step_values["factor_value"].to_numpy(dtype=float, copy=False), times_ns[g_mask], insts_np[g_mask]
        if not (len(sv_ns) == len(sg_ns) and np.array_equal(sv_ns, sg_ns) and np.array_equal(sv_i, sg_i)):
            valid_keys = set(zip(sg_i, sg_ns.tolist()))
            if any(pd.notna(k_v) and (k_i, k_t) not in valid_keys for k_i, k_t, k_v in zip(sv_i, sv_ns.tolist(), sv_v)):
                raise ValueError("factor output contains keys outside the Session grid")
        for pos in np.flatnonzero(sv_ns == c_ns):
            if (idx := row_lookup.get((sv_i[pos], int(sv_ns[pos])))) is not None and obs_np[idx]: out_vals[idx] = sv_v[pos]
    return full_raw_grid[key_cols].assign(factor_value=out_vals)


replay_ashare_pit_bar_grid = replay_pit_bar_grid
