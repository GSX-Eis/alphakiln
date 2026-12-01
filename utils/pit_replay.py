"""Local point-in-time replay helpers for FactorBase and A-share Bar grids."""

from contextlib import contextmanager
from pathlib import Path
import time
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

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
    if pit_window is None:
        return None
    if isinstance(pit_window, (bool, np.bool_)) or not isinstance(pit_window, (int, np.integer)) or int(pit_window) <= 0:
        raise ValueError(f"pit_window must be a positive integer, got {pit_window!r}")
    return int(pit_window)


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


def replay_ashare_pit_panel(factor_obj, factor_base_cls: type, raw_data: pd.DataFrame, *, metrics: Optional[dict] = None, shared_days: Optional[list[pd.Timestamp]] = None) -> pd.DataFrame:
    """Evaluate an A-share panel factor day-by-day under true backward PIT semantics."""
    pit_window = validate_pit_window(getattr(factor_obj, "pit_window", None))
    if raw_data.empty:
        return pd.DataFrame()
    acc = [0.0, 0.0]
    def _eval(frame: pd.DataFrame, t_day: Optional[pd.Timestamp]) -> pd.DataFrame:
        try: adj = _timed(acc, 0, apply_pit_with_as_of, factor_obj._apply_pit_adjustment, frame, t_day)
        finally:
            if metrics is not None: metrics["pit_seconds"] = acc[0]
        _set_ctx_raw(factor_obj, adj)
        try: out = _timed(acc, 1, factor_obj.calculate_factor, adj)
        finally:
            if metrics is not None: metrics["calculate_seconds"] = acc[1]
        return factor_base_cls._normalize_factor_dataframe(out, adj)
    with _preserved_ctx_raw(factor_obj):
        if "date" not in raw_data.columns:
            return _eval(raw_data.copy(deep=True), None)
        raw_days = pd.to_datetime(raw_data["date"], errors="raise").dt.normalize()
        day_outputs = [s for t_day, slc in iter_pit_slices(raw_data, raw_days, list(pd.DatetimeIndex(sorted(raw_days.unique()))), pit_window, shared_days=shared_days)
                       if not (s := extract_day_slice(_eval(slc, t_day), t_day)).empty]
        if not day_outputs:
            return pd.DataFrame()
        res = pd.concat(day_outputs, axis=0).sort_index()
        res.index = res.index.rename("date")
        return res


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
            pit_window = validate_pit_window(getattr(factor_obj, "pit_window", None))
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
                if not chunk_specs:
                    if not prepared_parts: return pd.DataFrame()
                    prep_all = concat_prepared_parts(prepared_parts, source_attrs_list=prepared_source_attrs, as_of=None)
                    _set_ctx_raw(factor_obj, prep_all)
                    values = _timed(acc, 3, calculate_prepared, prep_all); values.attrs["factor_input_fingerprint"] = provenance; return values
                all_days = list(pd.DatetimeIndex(sorted(all_days_set)))
                day_outputs = []
                for idx, target_day in enumerate(all_days):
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


def replay_ashare_pit_bar_grid(factor_obj, full_bars: pd.DataFrame, full_raw_grid: pd.DataFrame, calendars: dict, *, bar_keys: Tuple[str, ...], adjust_grid_fn: Callable, raw_coverage_attrs_fn: Callable, remember_fn: Callable, bar_factor_frame_fn: Callable) -> pd.DataFrame:
    """Replay A-share Bar grid cutoff-by-cutoff under true backward PIT (RAW kept for price_adjustment='none')."""
    pit_window, key_cols = validate_pit_window(getattr(factor_obj, "pit_window", None)), list(bar_keys)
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


def _is_non_ashare_compat_grid(full_bars: pd.DataFrame, full_raw_grid: pd.DataFrame) -> bool:
    for frame in (full_bars, full_raw_grid):
        meta = getattr(frame, "attrs", {}).get("instrument_metadata")
        recs = meta.to_dict("records") if isinstance(meta, pd.DataFrame) else meta
        if isinstance(recs, (list, tuple)) and recs and all(isinstance(r, dict) and r.get("asset_class") not in (None, "equity") for r in recs):
            return True
    return False


def run_ashare_pit_bar_values(factor_obj, force_recalculate: bool, *, bar_keys: Tuple[str, ...], env: dict) -> pd.DataFrame:
    """Execute cached A-share Bar grid computation under true backward PIT replay."""
    full_bars, full_raw_grid, calendars = env["read_slot_bars"](factor_obj, execution=False, adjust_signal=False)
    env["remember"](factor_obj, full_bars, full_raw_grid, calendars); factor_obj.last_raw_data = full_raw_grid
    key_cols = list(bar_keys)
    digest = env["frame_digest"](full_raw_grid) if factor_obj.slot.slot_data_fingerprint in (None, env["slot_identity"](factor_obj.slot)) else None
    if _is_non_ashare_compat_grid(full_bars, full_raw_grid):
        values = env["bar_window_values"](factor_obj, full_raw_grid, force_recalculate)
        if digest is not None: values.attrs["factor_input_fingerprint"]["factor_input_sha256"] = digest
        return values
    declared = env["capture_inputs"](factor_obj); key = env["window_cache_key"](factor_obj, full_raw_grid, None, declared)
    cached = factor_obj._load_from_cache(key) if key and not force_recalculate else None
    if cached is not None:
        values = full_raw_grid[key_cols].merge(env["bar_factor_frame"](cached), on=key_cols, how="left", validate="one_to_one")
    else:
        values = replay_ashare_pit_bar_grid(factor_obj, full_bars, full_raw_grid, calendars, bar_keys=bar_keys, adjust_grid_fn=env["adjust_grid"], raw_coverage_attrs_fn=env["raw_coverage_attrs"], remember_fn=env["remember"], bar_factor_frame_fn=env["bar_factor_frame"])
        env["remember"](factor_obj, full_bars, full_raw_grid, calendars)
        if key and not full_raw_grid.empty: factor_obj._save_to_cache(env["wide_bar_values"](values), key)
    values = env["carry_inputs"](values, declared)
    if digest is not None: values.attrs["factor_input_fingerprint"]["factor_input_sha256"] = digest
    return values
