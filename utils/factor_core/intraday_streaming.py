"""Chunked 5min->1d intraday streaming executors (two-stage, overlap-window, and protocol PIT replay)."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
import hashlib
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from utils.contracts.bar_contracts import _mask_unavailable_factor_values
from utils.contracts.factor_bridge import bar_factor_frame, mask_bar_grid_out_of_pool
from utils.contracts.factor_contract import effective_factor_contract, explicit_pit_window, validate_positive_sessions
from utils.data_revision import capture_factor_inputs, frame_digest
from utils.data_store import forbidden_factor_db_read
from utils.market_db.identity import slot_market_db_identity
from utils.pit_replay import resolve_warmup_sessions
from utils.slots.batch_bar_context import _SafeFrozenFrame
from utils.slots.causal_scope import _ACTIVE_CAUSAL_PROBE_IDS
from utils.slots.frame_helpers import _clone_slot_attrs
from utils.slots.intraday_clock import IntradaySessionSchedule, iter_lazy_intraday_session_chunks
from utils.slots.intraday_protocol import (
    DEFAULT_INTRADAY_CHUNK_SESSIONS, INTRADAY_STREAMING_MODES, _PROOF_KEYS,
    build_intraday_streaming_proof, factor_supports_two_stage_intraday,
    intraday_streaming_proof_matches, is_intraday_to_daily_bar_slot,
    is_protocol_only_two_stage_intraday, resolve_intraday_chunk_sessions,
    resolve_overlap_sessions, validate_intraday_streaming_proof,
)
from utils.slots.intraday_tensor_stage1 import (
    IntradayStage1TensorView, TensorStage1IntradayFactor, _CachedTensorBase,
    build_intraday_stage1_tensor_view, factor_supports_tensor_stage1,
    resolve_stage1_tensor_fields, tensor_stage1_output_to_frame,
)

_BAR_KEYS, _SESSION_KEYS, _AVAILABLE = ["timestamp_utc", "instrument_id"], ["session_id", "instrument_id"], "signal_available_at"
_COMPACT_GRID_COLS = ("timestamp_utc", "instrument_id", "session_id", "observed", "frequency", "is_complete")
_STAGE1_META_COLS = frozenset({"session_id", "instrument_id", "timestamp_utc", "observed"})


@runtime_checkable
class TwoStageIntradayFactor(Protocol):
    def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame: ...
    def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame: ...


def daily_keys_from_bar_grid(chunk_grid: pd.DataFrame) -> pd.DataFrame:
    if chunk_grid.empty:
        return pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([], tz="UTC"), "instrument_id": pd.Series(dtype=object), "session_id": pd.Series(dtype=object), "observed": pd.Series(dtype=bool)})
    saved = chunk_grid.attrs
    chunk_grid.attrs = {}
    try:
        daily = chunk_grid[["timestamp_utc", "instrument_id", "session_id", "observed"]].sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").groupby(["instrument_id", "session_id"], sort=False, as_index=False).last().sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    finally:
        chunk_grid.attrs = saved
    daily["observed"], daily.attrs = daily["observed"].astype(bool), {}
    return daily

def normalize_stage1_reduced_frame(reduced: Any, chunk_grid: pd.DataFrame, *, daily_pool_mask: np.ndarray | None = None, daily_keys: pd.DataFrame | None = None) -> pd.DataFrame:
    if not isinstance(reduced, pd.DataFrame): raise TypeError(f"reduce_intraday_session must return a DataFrame, got {type(reduced).__name__}")
    daily_keys = daily_keys_from_bar_grid(chunk_grid) if daily_keys is None else daily_keys
    if daily_keys.empty: return daily_keys
    if not set(_SESSION_KEYS).issubset(reduced.columns): raise ValueError("reduce_intraday_session output must contain 'session_id' and 'instrument_id' columns")
    work = reduced.copy(deep=False); work.attrs = {}; work["session_id"] = work["session_id"].astype(str)
    if work.duplicated(_SESSION_KEYS).any(): raise ValueError("reduce_intraday_session output contains duplicate (session_id, instrument_id) keys")
    feature_cols = [c for c in work.columns if c not in _STAGE1_META_COLS]
    if not feature_cols: raise ValueError("reduce_intraday_session output must contain at least one feature column")
    checked = work[[*_SESSION_KEYS, *feature_cols]].merge(daily_keys[_SESSION_KEYS], on=_SESSION_KEYS, how="left", indicator=True)
    if (checked["_merge"].eq("left_only") & checked[feature_cols].notna().any(axis=1)).any(): raise ValueError("reduce_intraday_session emitted keys outside the Session grid")
    merged = daily_keys.merge(work[[*_SESSION_KEYS, *feature_cols]], on=_SESSION_KEYS, how="left", validate="one_to_one")
    if daily_pool_mask is not None and (oop := ~np.asarray(daily_pool_mask, dtype=bool)).any():
        merged.loc[oop, "observed"] = False
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(merged[col].dtype) and not pd.api.types.is_float_dtype(merged[col].dtype): merged[col] = merged[col].astype(float)
            merged.loc[oop, col] = np.nan
    merged.attrs = {}
    return merged

def _align_bar_values(values: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    values.attrs = {}
    chk = values.merge(expected, on=_BAR_KEYS, how="left", indicator=True)
    if (chk["_merge"].eq("left_only") & chk["factor_value"].notna()).any(): raise ValueError("factor output contains keys outside the Session grid")
    aligned = expected.merge(values, on=_BAR_KEYS, how="left", validate="one_to_one"); aligned.attrs = {}
    return aligned

def normalize_stage2_daily_output(raw_out: Any, daily_keys: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(raw_out, pd.DataFrame): raise TypeError(f"calculate_daily_from_reduced must return a DataFrame, got {type(raw_out).__name__}")
    expected = daily_keys[_BAR_KEYS].reset_index(drop=True); expected.attrs = {}
    if raw_out.empty: return expected.assign(factor_value=np.nan)
    key_map = daily_keys[["session_id", "instrument_id", "timestamp_utc"]].copy(deep=False); key_map.attrs = {}
    def _from_session_long(df: pd.DataFrame) -> pd.DataFrame:
        mapped = df.merge(key_map, on=_SESSION_KEYS, how="left", validate="one_to_one")
        if (mapped["timestamp_utc"].isna() & mapped["factor_value"].notna()).any(): raise ValueError("factor output contains keys outside the Session grid")
        return bar_factor_frame(mapped.dropna(subset=["timestamp_utc"])[["timestamp_utc", "instrument_id", "factor_value"]])
    if {"timestamp_utc", "instrument_id", "factor_value"}.issubset(raw_out.columns): values = bar_factor_frame(raw_out)
    elif {"session_id", "instrument_id", "factor_value"}.issubset(raw_out.columns):
        work = raw_out[["session_id", "instrument_id", "factor_value"]].copy(deep=False); work.attrs = {}; work["session_id"] = work["session_id"].astype(str)
        if work.duplicated(_SESSION_KEYS).any(): raise ValueError("calculate_daily_from_reduced output contains duplicate (session_id, instrument_id) keys")
        values = _from_session_long(work)
    elif isinstance(raw_out.index, pd.DatetimeIndex) and raw_out.columns.is_unique:
        if raw_out.index.tz is not None and str(raw_out.index.tz) in ("UTC", "Etc/UTC"): values = bar_factor_frame(raw_out)
        else:
            if raw_out.index.hasnans or not raw_out.index.is_unique: raise ValueError("daily wide factor output requires a unique non-null DatetimeIndex")
            values = _from_session_long(raw_out.set_axis(raw_out.index.strftime("%Y-%m-%d"), axis=0).rename_axis(index="session_id", columns="instrument_id").reset_index().melt(id_vars="session_id", var_name="instrument_id", value_name="factor_value"))
    else: raise ValueError("calculate_daily_from_reduced must return bar long, session long, or wide DatetimeIndex DataFrame")
    return _align_bar_values(values, expected)

def iter_session_chunks(effective_clock: pd.DataFrame | IntradaySessionSchedule, chunk_sessions: int, *, overlap_sessions: int = 0) -> Iterator[tuple[list[str], pd.DataFrame]]:
    if isinstance(effective_clock, IntradaySessionSchedule):
        yield from iter_lazy_intraday_session_chunks(None, effective_clock, chunk_sessions, overlap_sessions=overlap_sessions)
        return
    if effective_clock.empty: return
    sess_series = effective_clock["session_id"].astype(str)
    pos_by_sess = effective_clock.groupby(sess_series, sort=False).indices
    sessions = sorted(pos_by_sess)
    for start in range(0, len(sessions), chunk_sessions):
        end = min(len(sessions), start + chunk_sessions)
        read_list = sessions[max(0, start - overlap_sessions) if overlap_sessions > 0 else start : end]
        idx = np.concatenate([pos_by_sess[s] for s in read_list])
        yield sessions[start:end], effective_clock.iloc[idx].sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")

def _validate_stage1_session_part(part: Any, sid: str) -> pd.DataFrame:
    if not isinstance(part, pd.DataFrame):
        raise TypeError(f"reduce_intraday_session must return a DataFrame, got {type(part).__name__}")
    if not part.empty and "session_id" in part.columns:
        foreign = part["session_id"].astype(str).ne(sid)
        if foreign.any():
            f_cols = [c for c in part.columns if c not in _STAGE1_META_COLS]
            if not f_cols or part.loc[foreign, f_cols].notna().any().any():
                raise ValueError("reduce_intraday_session emitted keys outside the Session grid")
            part = part.loc[~foreign]
    return part


def _invoke_stage1_tensor_reducer(factor: Any, tensor_view: IntradayStage1TensorView) -> pd.DataFrame:
    if id(factor) in _ACTIVE_CAUSAL_PROBE_IDS.get():
        with forbidden_factor_db_read(factor):
            raw_out = factor.reduce_intraday_tensor(tensor_view)
    else:
        raw_out = factor.reduce_intraday_tensor(tensor_view)
    return tensor_stage1_output_to_frame(raw_out, tensor_view)


def reduce_stage1_bar_grid(
    factor: Any,
    bar_grid: pd.DataFrame,
    *,
    pool_mask_fn: Callable | None = None,
    per_session: bool = True,
    prepare_slice: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    read_only: bool = False,
    cached_tensor_base: _CachedTensorBase | None = None,
    allow_tensor: bool = True,
) -> pd.DataFrame:
    if bar_grid.empty:
        return daily_keys_from_bar_grid(bar_grid)
    mask_in = pool_mask_fn is not None and getattr(factor, "dynamic_pool_mode", "factor") != "factor"
    pm = pool_mask_fn(factor, bar_grid) if mask_in else None
    dk = daily_keys_from_bar_grid(bar_grid)
    dp = pool_mask_fn(factor, dk) if (mask_in and not dk.empty) else None
    if mask_in and pm is not None and not pm.any():
        if dp is not None and not dk.empty:
            dk = dk.copy()
            dk.loc[~np.asarray(dp, dtype=bool), "observed"] = False
        return dk
    saved_attrs = bar_grid.attrs
    in_causal_probe = id(factor) in _ACTIVE_CAUSAL_PROBE_IDS.get()
    # Keep multi-session per_session=True during causal probes on the independent per-day Pandas reference
    # so whole-chunk tensor candidates (per_session=False) are cross-checked before issuing streaming proofs.
    keep_per_session_ref = (
        in_causal_probe
        and per_session
        and len(bar_grid) > 1
        and not bar_grid["session_id"].eq(bar_grid["session_id"].iloc[0]).all()
    )
    if allow_tensor and prepare_slice is None and not keep_per_session_ref and factor_supports_tensor_stage1(factor):
        tv = (
            cached_tensor_base.for_factor(pool_mask=(pm if mask_in else None), attrs=saved_attrs)
            if cached_tensor_base is not None
            else build_intraday_stage1_tensor_view(
                bar_grid,
                pool_mask=(pm if mask_in else None),
                fields=resolve_stage1_tensor_fields(factor),
                attrs=saved_attrs,
            )
        )
        if tv is not None:
            reduced_t = _invoke_stage1_tensor_reducer(factor, tv)
            return normalize_stage1_reduced_frame(reduced_t, bar_grid, daily_pool_mask=dp, daily_keys=dk)
    calc = mask_bar_grid_out_of_pool(bar_grid, pm) if (mask_in and pm is not None) else bar_grid
    if not per_session:
        sub = _SafeFrozenFrame.from_dataframe(calc).checkout() if (read_only and calc.columns.is_unique) else calc.copy(deep=False)
        if saved_attrs:
            sub.attrs = _clone_slot_attrs(saved_attrs)
        if prepare_slice is not None:
            sub = prepare_slice(sub)
        return normalize_stage1_reduced_frame(factor.reduce_intraday_session(sub), bar_grid, daily_pool_mask=dp, daily_keys=dk)
    calc_saved_attrs = calc.attrs
    calc.attrs = {}
    try:
        pos_map = calc.groupby("session_id", sort=False).indices
        single_sess = len(pos_map) == 1
        parts: list[pd.DataFrame] = []
        if read_only and prepare_slice is None and calc.columns.is_unique:
            active_slices = [(sid, pos) for sid, pos in pos_map.items() if not (mask_in and pm is not None and not pm[pos].any())]
            if active_slices:
                order = np.concatenate([pos for _, pos in active_slices])
                chunk_src = calc if (len(order) == len(calc) and np.array_equal(order, np.arange(len(calc)))) else calc.iloc[order]
                frozen_chunk = _SafeFrozenFrame.from_dataframe(chunk_src)
                offset = 0
                for sid, pos in active_slices:
                    stop = offset + len(pos)
                    parts.append(_validate_stage1_session_part(factor.reduce_intraday_session(frozen_chunk.slice_checkout(offset, stop, attrs=saved_attrs)), str(sid)))
                    offset = stop
        else:
            for sid, pos in pos_map.items():
                if mask_in and pm is not None and not pm[pos].any():
                    continue
                sub = calc.copy(deep=False) if single_sess else calc.iloc[pos]
                if saved_attrs:
                    sub.attrs = _clone_slot_attrs(saved_attrs)
                if prepare_slice is not None:
                    sub = prepare_slice(sub)
                parts.append(_validate_stage1_session_part(factor.reduce_intraday_session(sub), str(sid)))
    finally:
        calc.attrs = calc_saved_attrs
        bar_grid.attrs = saved_attrs
    non_empty = [p for p in parts if not p.empty]
    reduced = non_empty[0] if len(non_empty) == 1 else (pd.concat(non_empty, ignore_index=True) if non_empty else parts[0])
    return normalize_stage1_reduced_frame(reduced, bar_grid, daily_pool_mask=dp, daily_keys=dk)

def eval_stage2_daily_panel(factor: Any, daily_in: pd.DataFrame, *, pool_mask_fn: Callable | None = None, return_unfiltered: bool = False) -> Any:
    if daily_in.empty:
        empty = daily_in.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
        return (empty, empty) if return_unfiltered else empty
    pm = pool_mask_fn(factor, daily_in) if (pool_mask_fn is not None and "session_id" in daily_in.columns) else None
    mask_in = pm is not None and getattr(factor, "dynamic_pool_mode", "factor") != "factor"
    if mask_in and pm is not None and not pm.any():
        empty = daily_in[_BAR_KEYS].reset_index(drop=True).assign(factor_value=np.nan)
        return (empty, empty) if return_unfiltered else empty
    values = normalize_stage2_daily_output(factor.calculate_daily_from_reduced(mask_bar_grid_out_of_pool(daily_in, pm) if mask_in else daily_in), daily_in)
    obs = daily_in["observed"].to_numpy(dtype=bool) if "observed" in daily_in.columns else np.ones(len(daily_in), dtype=bool)
    unavail = (~obs) | (~pm if pm is not None else False)
    if return_unfiltered:
        unfilt = values.copy(); unfilt["factor_value"] = _mask_unavailable_factor_values(unfilt["factor_value"], ~obs)
        values["factor_value"] = _mask_unavailable_factor_values(values["factor_value"], unavail)
        return values, unfilt
    values["factor_value"] = _mask_unavailable_factor_values(values["factor_value"], unavail)
    return values

def _build_remembered_compact_frames(compact_parts: list[pd.DataFrame], coverage: dict[str, dict], last_attrs: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = (pd.concat(compact_parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
            if compact_parts else pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([], tz="UTC"), "instrument_id": pd.Series(dtype=object), "session_id": pd.Series(dtype=object), "observed": pd.Series(dtype=bool), "frequency": pd.Series(dtype=object)}))
    if "is_complete" in grid.columns: grid["is_complete"] = grid["is_complete"].eq(True).to_numpy(dtype=bool, na_value=False)
    bars = grid.loc[grid["observed"]].drop(columns="observed").reset_index(drop=True)
    bounds = [pair for axis in coverage.values() for pair in axis.values()]
    merged = {**dict(last_attrs), **coverage, "raw_coverage_start_utc": min((a for a, _ in bounds if pd.notna(a)), default=pd.NaT), "raw_coverage_end_utc": max((b for _, b in bounds if pd.notna(b)), default=pd.NaT)}
    bars.attrs, grid.attrs = dict(merged), dict(merged)
    return bars, grid

def _run_window_stream(self, windows: Iterable[tuple[pd.DataFrame, pd.Timestamp, pd.DataFrame, set[str] | None]], *, read_slot_bars: Callable, remember_market_bars: Callable, remember: bool, on_window: Callable, replay_digest: bool = False) -> tuple[pd.DataFrame, str | None, int]:
    input_hash = hashlib.sha256() if getattr(self.slot, "slot_data_fingerprint", None) in (None, slot_market_db_identity(self.slot)) else None
    compact_parts, coverage, merged_cals, last_attrs, count = [], {"raw_coverage_by_instrument": {}, "raw_coverage_by_key": {}}, {}, {"instrument_metadata": [], "calendar_hash": {}}, 0
    for win_clock, as_of, win_targets, hash_sessions in windows:
        count += 1
        c_bars, c_grid, c_cals = read_slot_bars(self, expected=win_clock, as_of=as_of)
        if input_hash is not None:
            if replay_digest: input_hash.update(bytes.fromhex(self._slot_execution_bindings()[5].replay_input_digest(c_grid)))
            else:
                own = c_grid.loc[c_grid["session_id"].astype(str).isin(hash_sessions)] if hash_sessions is not None else c_grid
                saved = own.attrs; own.attrs = {}
                try: input_hash.update(bytes.fromhex(frame_digest(own)))
                finally: own.attrs = saved
                del own
        for name in ("raw_coverage_by_instrument", "raw_coverage_by_key"):
            for k, (s_ts, e_ts) in (c_bars.attrs.get(name) or {}).items():
                ps, pe = coverage[name].get(k, (pd.NaT, pd.NaT))
                coverage[name][k] = (min((a for a in (ps, s_ts) if pd.notna(a)), default=pd.NaT), max((b for b in (pe, e_ts) if pd.notna(b)), default=pd.NaT))
        if not win_targets.empty and not c_grid.empty:
            tk = win_targets[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}
            gs = c_grid[[c for c in _COMPACT_GRID_COLS if c in c_grid.columns]].copy(deep=False); gs.attrs = {}
            cr = tk.merge(gs, on=_BAR_KEYS, how="inner", validate="one_to_one"); cr.attrs = {}; compact_parts.append(cr)
        merged_cals.update(c_cals); last_attrs = dict(c_bars.attrs)
        on_window(c_grid, win_targets)
        del c_bars, c_grid
    c_bars_all, c_grid_all = _build_remembered_compact_frames(compact_parts, coverage, last_attrs)
    if remember: remember_market_bars(self, c_bars_all, c_grid_all, merged_cals)
    return c_grid_all, (input_hash.hexdigest() if input_hash is not None else None), count

def _slice_chunk_targets(targets: pd.DataFrame, t_pos_by_sess: Mapping[str, np.ndarray] | None, t_sessions: list[str], c_clk: pd.DataFrame) -> pd.DataFrame:
    if t_pos_by_sess is not None:
        idx_parts = [t_pos_by_sess[s] for s in t_sessions if s in t_pos_by_sess]
        if not idx_parts:
            return targets.iloc[:0]
        idx = idx_parts[0] if len(idx_parts) == 1 else np.sort(np.concatenate(idx_parts))
        return targets.iloc[idx]
    t_set = set(t_sessions)
    return targets.merge(c_clk.loc[c_clk["session_id"].astype(str).isin(t_set), _BAR_KEYS], on=_BAR_KEYS, how="inner")


def _chunk_windows(clock: pd.DataFrame | IntradaySessionSchedule, targets: pd.DataFrame, chunk_sessions: int, overlap_sessions: int) -> Iterator[tuple[pd.DataFrame, pd.Timestamp, pd.DataFrame, set[str] | None]]:
    if targets.empty:
        return
    max_cutoff = pd.Timestamp(targets[_AVAILABLE].max())
    t_pos_by_sess = targets.groupby(targets["session_id"].astype(str), sort=False).indices if "session_id" in targets.columns else None
    if isinstance(clock, IntradaySessionSchedule):
        if not clock.sessions or pd.isna(max_cutoff):
            return
        eff_sessions = [
            s for s in clock.sessions
            if (m_av := clock.session_min_available_at.get(s)) is not None and pd.notna(m_av) and m_av <= max_cutoff
        ]
        if not eff_sessions:
            return
        needs_row_filter = clock.has_nat_available_at or any(
            (av := clock.session_available_at.get(s)) is None or pd.isna(av) or av > max_cutoff
            for s in eff_sessions
        )
        chunk_src = clock if len(eff_sessions) == len(clock.sessions) else replace(clock, sessions=tuple(eff_sessions))
        for t_sessions, c_clk in iter_session_chunks(chunk_src, chunk_sessions, overlap_sessions=overlap_sessions):
            if needs_row_filter:
                c_clk = c_clk.loc[c_clk[_AVAILABLE].le(max_cutoff)]
            if c_clk.empty:
                continue
            c_targets = _slice_chunk_targets(targets, t_pos_by_sess, t_sessions, c_clk)
            yield c_clk, c_clk[_AVAILABLE].max(), c_targets, (set(t_sessions) if overlap_sessions > 0 else None)
        return
    eff = clock.loc[clock[_AVAILABLE].le(max_cutoff)].sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
    for t_sessions, c_clk in iter_session_chunks(eff, chunk_sessions, overlap_sessions=overlap_sessions):
        c_targets = _slice_chunk_targets(targets, t_pos_by_sess, t_sessions, c_clk)
        yield c_clk, c_clk[_AVAILABLE].max(), c_targets, (set(t_sessions) if overlap_sessions > 0 else None)

def _finalize_stream(self, targets: pd.DataFrame, values: pd.DataFrame | None, *, declared: Any, meta: dict[str, Any], input_sha256: str | None = None, remember: bool = False, remember_market_bars: Callable | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    if values is None:
        if remember and remember_market_bars is not None: remember_market_bars(self, *_build_remembered_compact_frames([], {}, {"instrument_metadata": [], "calendar_hash": {}}), {})
        res, meta = targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float)), {**meta, **({"chunk_count": 0} if "intraday_streaming_mode" in meta else {})}
    else:
        tk = targets[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}; values.attrs = {}
        res = tk.merge(values, on=_BAR_KEYS, how="left", validate="one_to_one")
    res.attrs["factor_input_fingerprint"] = {"declared_params": declared, **meta, **({"factor_input_sha256": input_sha256} if input_sha256 is not None else {})}
    return res, meta

def run_intraday_two_stage_bar_slot(self, clock: pd.DataFrame | IntradaySessionSchedule, targets: pd.DataFrame, *, read_slot_bars: Callable, remember_market_bars: Callable, pool_mask_fn: Callable, remember: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    chunk_sessions, declared, pfn = resolve_intraday_chunk_sessions(self), capture_factor_inputs(self), (pool_mask_fn if self.use_dynamic_pool else None)
    base_meta = {"intraday_streaming_mode": "two_stage", "chunk_sessions": chunk_sessions}
    if targets.empty: return _finalize_stream(self, targets, None, declared=declared, meta=base_meta, remember=remember, remember_market_bars=remember_market_bars)
    daily_parts: list[pd.DataFrame] = []
    _, sha, n_chunks = _run_window_stream(self, _chunk_windows(clock, targets, chunk_sessions, 0), read_slot_bars=read_slot_bars, remember_market_bars=remember_market_bars, remember=remember, on_window=lambda cg, _ct: daily_parts.append(reduce_stage1_bar_grid(self, cg, pool_mask_fn=pfn, per_session=True)))
    daily_panel = pd.concat(daily_parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True) if daily_parts else daily_keys_from_bar_grid(pd.DataFrame())
    daily_panel.attrs = {}; self.last_raw_data = daily_panel
    return _finalize_stream(self, targets, eval_stage2_daily_panel(self, daily_panel, pool_mask_fn=pfn), declared=declared, meta={**base_meta, "chunk_count": n_chunks}, input_sha256=sha)

def run_intraday_overlap_bar_slot(self, clock: pd.DataFrame | IntradaySessionSchedule, targets: pd.DataFrame, *, read_slot_bars: Callable, remember_market_bars: Callable, pool_mask_fn: Callable, remember: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    chunk_sessions, overlap_sessions, declared = resolve_intraday_chunk_sessions(self), resolve_overlap_sessions(self), capture_factor_inputs(self)
    if overlap_sessions is None: raise ValueError("overlap_window streaming requires declared finite warmup_sessions or lookback_sessions")
    base_meta = {"intraday_streaming_mode": "overlap_window", "chunk_sessions": chunk_sessions, "overlap_sessions": overlap_sessions}
    if targets.empty: return _finalize_stream(self, targets, None, declared=declared, meta=base_meta, remember=remember, remember_market_bars=remember_market_bars)
    mask_in, chunk_outputs = bool(self.use_dynamic_pool) and getattr(self, "dynamic_pool_mode", "factor") != "factor", []
    def _eval(cg: pd.DataFrame, ct: pd.DataFrame) -> None:
        pm = pool_mask_fn(self, cg) if self.use_dynamic_pool else None
        calc, exp = (mask_bar_grid_out_of_pool(cg, pm) if (mask_in and pm is not None) else cg), cg[_BAR_KEYS].reset_index(drop=True); exp.attrs = {}
        values = exp.assign(factor_value=np.nan) if (calc.empty or (mask_in and pm is not None and not pm.any())) else _align_bar_values(bar_factor_frame(self.calculate_factor(calc)), exp)
        values["factor_value"] = _mask_unavailable_factor_values(values["factor_value"], ~cg["observed"].to_numpy(dtype=bool) | (~pm if pm is not None else False))
        tk = ct[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}; values.attrs = {}
        chunk_outputs.append(tk.merge(values, on=_BAR_KEYS, how="left", validate="one_to_one"))
    compact_grid, sha, n_chunks = _run_window_stream(self, _chunk_windows(clock, targets, chunk_sessions, overlap_sessions), read_slot_bars=read_slot_bars, remember_market_bars=remember_market_bars, remember=remember, on_window=_eval)
    self.last_raw_data = compact_grid
    return _finalize_stream(self, targets, pd.concat(chunk_outputs, ignore_index=True) if chunk_outputs else targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float)), declared=declared, meta={**base_meta, "chunk_count": n_chunks}, input_sha256=sha)

def run_intraday_two_stage_pit_replay_bar_slot(self, clock: pd.DataFrame, targets: pd.DataFrame, *, read_slot_bars: Callable, remember_market_bars: Callable, pool_mask_fn: Callable, remember: bool) -> pd.DataFrame:
    """Clock-driven cutoff-by-cutoff PIT replay for protocol-only two-stage 5min->1d factors."""
    declared, pfn = capture_factor_inputs(self), (pool_mask_fn if self.use_dynamic_pool else None)
    if targets.empty: return _finalize_stream(self, targets, None, declared=declared, meta={}, remember=remember, remember_market_bars=remember_market_bars)[0]
    replay_mod, out_parts, last_panel = self._slot_replay_module(), [], [None]
    clock_avail_ns = replay_mod.utc_ns(clock[_AVAILABLE]) if not clock.empty else np.empty(0, dtype=np.int64)
    def _pit_windows():
        for cutoff, target in targets.groupby(_AVAILABLE, sort=True):
            c_ns = int((cutoff.tz_convert("UTC") if cutoff.tzinfo is not None else cutoff.tz_localize("UTC")).value)
            yield replay_mod.slice_clock_pit_window(self, clock.iloc[np.flatnonzero(clock_avail_ns <= c_ns)]), cutoff, target, None
    def _eval_pit(raw: pd.DataFrame, target: pd.DataFrame) -> None:
        panel = reduce_stage1_bar_grid(self, raw, pool_mask_fn=pfn, per_session=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
        panel.attrs = {}; last_panel[0] = panel
        vals = eval_stage2_daily_panel(self, panel, pool_mask_fn=pfn)
        tk = target[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}; vals.attrs = {}
        out_parts.append(tk.merge(vals, on=_BAR_KEYS, how="left", validate="one_to_one"))
    _, sha, _ = _run_window_stream(self, _pit_windows(), read_slot_bars=read_slot_bars, remember_market_bars=remember_market_bars, remember=remember, on_window=_eval_pit, replay_digest=True)
    if last_panel[0] is not None: self.last_raw_data = last_panel[0]
    combined = pd.concat(out_parts, ignore_index=True) if out_parts else targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
    return _finalize_stream(self, targets, combined, declared=declared, meta={}, input_sha256=sha)[0]
