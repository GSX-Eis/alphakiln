"""Chunked 5min->1d intraday streaming executors (two-stage and overlap-window)."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import hashlib
from numbers import Integral
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from utils.contracts.bar_contracts import _mask_unavailable_factor_values
from utils.contracts.factor_bridge import bar_factor_frame, mask_bar_grid_out_of_pool
from utils.contracts.factor_contract import effective_factor_contract, explicit_pit_window, validate_positive_sessions
from utils.data_revision import capture_factor_inputs, frame_digest
from utils.market_db.identity import slot_market_db_identity
from utils.pit_replay import resolve_warmup_sessions

DEFAULT_INTRADAY_CHUNK_SESSIONS = 20
INTRADAY_STREAMING_MODES: tuple[str, ...] = ("two_stage", "overlap_window")
_BAR_KEYS, _SESSION_KEYS, _AVAILABLE = ["timestamp_utc", "instrument_id"], ["session_id", "instrument_id"], "signal_available_at"
_COMPACT_GRID_COLS = ("timestamp_utc", "instrument_id", "session_id", "observed", "frequency", "is_complete")
_STAGE1_META_COLS = frozenset({"session_id", "instrument_id", "timestamp_utc", "observed"})


@runtime_checkable
class TwoStageIntradayFactor(Protocol):
    def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame: ...
    def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame: ...


def is_intraday_to_daily_bar_slot(factor: Any) -> bool:
    route = getattr(factor, "_frequency_route", None)
    return bool(route is not None and route.bar_grid and getattr(route.frequency, "kind", None) == "intraday" and getattr(factor, "output_frequency", None) in ("1d", "daily"))

def factor_supports_two_stage_intraday(factor: Any) -> bool:
    return callable(getattr(factor, "reduce_intraday_session", None)) and callable(getattr(factor, "calculate_daily_from_reduced", None))

def resolve_intraday_chunk_sessions(factor: Any) -> int:
    raw = next((v for a in ("intraday_chunk_sessions", "chunk_sessions", "CHUNK_SESSIONS") if (v := getattr(factor, a, None)) is not None), None)
    if raw is None: return DEFAULT_INTRADAY_CHUNK_SESSIONS
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Integral) or int(raw) <= 0:
        raise ValueError(f"chunk_sessions must be an integer >= 1, got {raw!r}")
    return int(raw)

def resolve_overlap_sessions(factor: Any) -> int | None:
    if explicit_pit_window(factor) is not None: return None
    cands = [w] if (w := resolve_warmup_sessions(factor)) > 0 else []
    if (lb := effective_factor_contract(factor).lookback_sessions) is not None: cands.append(lb)
    for attr in ("lookback_sessions", "LOOKBACK_SESSIONS"):
        if (val := getattr(factor, attr, None)) is not None and (p := validate_positive_sessions(val, field_name=attr)) is not None: cands.append(p)
    return max(cands) if cands else None

def _daily_keys(chunk_grid: pd.DataFrame) -> pd.DataFrame:
    if chunk_grid.empty:
        return pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([], tz="UTC"), "instrument_id": pd.Series(dtype=object), "session_id": pd.Series(dtype=object), "observed": pd.Series(dtype=bool)})
    daily = chunk_grid[["timestamp_utc", "instrument_id", "session_id", "observed"]].sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").groupby(["instrument_id", "session_id"], sort=False, as_index=False).last().sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    daily["observed"], daily.attrs = daily["observed"].astype(bool), {}
    return daily

daily_keys_from_bar_grid = _daily_keys


def normalize_stage1_reduced_frame(reduced: Any, chunk_grid: pd.DataFrame, *, daily_pool_mask: np.ndarray | None = None) -> pd.DataFrame:
    if not isinstance(reduced, pd.DataFrame): raise TypeError(f"reduce_intraday_session must return a DataFrame, got {type(reduced).__name__}")
    daily_keys = daily_keys_from_bar_grid(chunk_grid)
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
    if raw_out.empty: return expected.iloc[:0].assign(factor_value=pd.Series(dtype=float))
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

def iter_session_chunks(effective_clock: pd.DataFrame, chunk_sessions: int, *, overlap_sessions: int = 0) -> Iterator[tuple[list[str], pd.DataFrame]]:
    if effective_clock.empty: return
    sessions, sess_series = sorted(effective_clock["session_id"].astype(str).unique()), effective_clock["session_id"].astype(str)
    for start in range(0, len(sessions), chunk_sessions):
        end = min(len(sessions), start + chunk_sessions)
        read_set = set(sessions[max(0, start - overlap_sessions) if overlap_sessions > 0 else start : end])
        yield sessions[start:end], effective_clock.loc[sess_series.isin(read_set)].sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")

def _build_remembered_compact_frames(compact_parts: list[pd.DataFrame], coverage: dict[str, dict], last_attrs: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = (pd.concat(compact_parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
            if compact_parts else pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([], tz="UTC"), "instrument_id": pd.Series(dtype=object), "session_id": pd.Series(dtype=object), "observed": pd.Series(dtype=bool), "frequency": pd.Series(dtype=object)}))
    if "is_complete" in grid.columns: grid["is_complete"] = grid["is_complete"].eq(True).to_numpy(dtype=bool, na_value=False)
    bars = grid.loc[grid["observed"]].drop(columns="observed").reset_index(drop=True)
    bounds = [pair for axis in coverage.values() for pair in axis.values()]
    merged = {**dict(last_attrs), **coverage, "raw_coverage_start_utc": min((a for a, _ in bounds if pd.notna(a)), default=pd.NaT), "raw_coverage_end_utc": max((b for _, b in bounds if pd.notna(b)), default=pd.NaT)}
    bars.attrs, grid.attrs = dict(merged), dict(merged)
    return bars, grid


def _stream_intraday_chunks(self, clock: pd.DataFrame, targets: pd.DataFrame, *, chunk_sessions: int, overlap_sessions: int, read_slot_bars: Callable, remember_market_bars: Callable, pool_mask_fn: Callable, remember: bool, on_chunk: Callable) -> tuple[pd.DataFrame, pd.DataFrame, str | None, int]:
    effective_clock = clock.loc[clock[_AVAILABLE].le(targets[_AVAILABLE].max())].sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
    input_hash = hashlib.sha256() if getattr(self.slot, "slot_data_fingerprint", None) in (None, slot_market_db_identity(self.slot)) else None
    mask_in = bool(self.use_dynamic_pool) and getattr(self, "dynamic_pool_mode", "factor") != "factor"
    t_sess = targets["session_id"].astype(str) if "session_id" in targets.columns else None
    compact_parts, coverage, merged_cals, last_attrs, chunk_count = [], {"raw_coverage_by_instrument": {}, "raw_coverage_by_key": {}}, {}, {"instrument_metadata": [], "calendar_hash": {}}, 0
    for target_sessions, chunk_clock in iter_session_chunks(effective_clock, chunk_sessions, overlap_sessions=overlap_sessions):
        chunk_count += 1; t_set = set(target_sessions)
        c_bars, c_grid, c_cals = read_slot_bars(self, expected=chunk_clock, as_of=chunk_clock[_AVAILABLE].max())
        if input_hash is not None:
            own = c_grid.loc[c_grid["session_id"].astype(str).isin(t_set)] if overlap_sessions > 0 else c_grid
            saved = own.attrs; own.attrs = {}
            try: input_hash.update(bytes.fromhex(frame_digest(own)))
            finally: own.attrs = saved
            del own
        for name in ("raw_coverage_by_instrument", "raw_coverage_by_key"):
            for k, (s_ts, e_ts) in (c_bars.attrs.get(name) or {}).items():
                ps, pe = coverage[name].get(k, (pd.NaT, pd.NaT))
                coverage[name][k] = (min((a for a in (ps, s_ts) if pd.notna(a)), default=pd.NaT), max((b for b in (pe, e_ts) if pd.notna(b)), default=pd.NaT))
        merged_cals.update(c_cals); last_attrs = dict(c_bars.attrs)
        c_targets = targets.loc[t_sess.isin(t_set)] if t_sess is not None else targets.merge(chunk_clock.loc[chunk_clock["session_id"].astype(str).isin(t_set), _BAR_KEYS], on=_BAR_KEYS, how="inner")
        if not c_targets.empty and not c_grid.empty:
            tk = c_targets[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}
            gs = c_grid[[c for c in _COMPACT_GRID_COLS if c in c_grid.columns]].copy(deep=False); gs.attrs = {}
            cr = tk.merge(gs, on=_BAR_KEYS, how="inner", validate="one_to_one"); cr.attrs = {}; compact_parts.append(cr)
        pm = pool_mask_fn(self, c_grid) if self.use_dynamic_pool else None
        calc_grid = mask_bar_grid_out_of_pool(c_grid, pm) if (mask_in and pm is not None) else c_grid
        on_chunk(c_grid, calc_grid, pm, c_targets)
        del c_bars, c_grid, calc_grid, pm
    c_bars_all, c_grid_all = _build_remembered_compact_frames(compact_parts, coverage, last_attrs)
    if remember: remember_market_bars(self, c_bars_all, c_grid_all, merged_cals)
    return effective_clock, c_grid_all, (input_hash.hexdigest() if input_hash is not None else None), chunk_count


def _finalize_stream(self, targets: pd.DataFrame, values: pd.DataFrame | None, *, declared: Any, meta: dict[str, Any], input_sha256: str | None = None, remember: bool = False, remember_market_bars: Callable | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    if values is None:
        if remember and remember_market_bars is not None: remember_market_bars(self, *_build_remembered_compact_frames([], {}, {"instrument_metadata": [], "calendar_hash": {}}), {})
        res, meta = targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float)), {**meta, "chunk_count": 0}
    else:
        tk = targets[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}; values.attrs = {}
        res = tk.merge(values, on=_BAR_KEYS, how="left", validate="one_to_one")
    res.attrs["factor_input_fingerprint"] = {"declared_params": declared, **meta, **({"factor_input_sha256": input_sha256} if input_sha256 is not None else {})}
    return res, meta


def run_intraday_two_stage_bar_slot(self, clock: pd.DataFrame, targets: pd.DataFrame, *, read_slot_bars: Callable, remember_market_bars: Callable, pool_mask_fn: Callable, remember: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    chunk_sessions, declared = resolve_intraday_chunk_sessions(self), capture_factor_inputs(self)
    base_meta = {"intraday_streaming_mode": "two_stage", "chunk_sessions": chunk_sessions}
    if targets.empty: return _finalize_stream(self, targets, None, declared=declared, meta=base_meta, remember=remember, remember_market_bars=remember_market_bars)
    mask_in, daily_parts = bool(self.use_dynamic_pool) and getattr(self, "dynamic_pool_mode", "factor") != "factor", []

    def _reduce(cg: pd.DataFrame, calc: pd.DataFrame, pm: np.ndarray | None, _ct: pd.DataFrame) -> None:
        dk = daily_keys_from_bar_grid(cg)
        dp = pool_mask_fn(self, dk) if (mask_in and not dk.empty) else None
        if calc.empty or (mask_in and pm is not None and not pm.any()):
            if dp is not None and not dk.empty: dk = dk.copy(); dk.loc[~np.asarray(dp, dtype=bool), "observed"] = False
            daily_parts.append(dk)
        else: daily_parts.append(normalize_stage1_reduced_frame(self.reduce_intraday_session(calc), cg, daily_pool_mask=dp))

    eff_clk, _, sha, n_chunks = _stream_intraday_chunks(self, clock, targets, chunk_sessions=chunk_sessions, overlap_sessions=0, read_slot_bars=read_slot_bars, remember_market_bars=remember_market_bars, pool_mask_fn=pool_mask_fn, remember=remember, on_chunk=_reduce)
    daily_panel = pd.concat(daily_parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True) if daily_parts else daily_keys_from_bar_grid(eff_clk.iloc[:0].assign(observed=pd.Series(dtype=bool)))
    daily_panel.attrs = {}; self.last_raw_data = daily_panel
    dp_all = pool_mask_fn(self, daily_panel) if self.use_dynamic_pool else None
    values = daily_panel[_BAR_KEYS].assign(factor_value=np.nan) if (daily_panel.empty or (mask_in and dp_all is not None and not dp_all.any())) else normalize_stage2_daily_output(self.calculate_daily_from_reduced(daily_panel), daily_panel)
    values["factor_value"] = _mask_unavailable_factor_values(values["factor_value"], ~daily_panel["observed"].to_numpy(dtype=bool) | (~dp_all if dp_all is not None else False))
    return _finalize_stream(self, targets, values, declared=declared, meta={**base_meta, "chunk_count": n_chunks}, input_sha256=sha)


def run_intraday_overlap_bar_slot(self, clock: pd.DataFrame, targets: pd.DataFrame, *, read_slot_bars: Callable, remember_market_bars: Callable, pool_mask_fn: Callable, remember: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    chunk_sessions, overlap_sessions, declared = resolve_intraday_chunk_sessions(self), resolve_overlap_sessions(self), capture_factor_inputs(self)
    if overlap_sessions is None: raise ValueError("overlap_window streaming requires declared finite warmup_sessions or lookback_sessions")
    base_meta = {"intraday_streaming_mode": "overlap_window", "chunk_sessions": chunk_sessions, "overlap_sessions": overlap_sessions}
    if targets.empty: return _finalize_stream(self, targets, None, declared=declared, meta=base_meta, remember=remember, remember_market_bars=remember_market_bars)
    mask_in, chunk_outputs = bool(self.use_dynamic_pool) and getattr(self, "dynamic_pool_mode", "factor") != "factor", []

    def _eval(cg: pd.DataFrame, calc: pd.DataFrame, pm: np.ndarray | None, ct: pd.DataFrame) -> None:
        exp = cg[_BAR_KEYS].reset_index(drop=True); exp.attrs = {}
        values = exp.assign(factor_value=np.nan) if (calc.empty or (mask_in and pm is not None and not pm.any())) else _align_bar_values(bar_factor_frame(self.calculate_factor(calc)), exp)
        values["factor_value"] = _mask_unavailable_factor_values(values["factor_value"], ~cg["observed"].to_numpy(dtype=bool) | (~pm if pm is not None else False))
        tk = ct[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}; values.attrs = {}
        chunk_outputs.append(tk.merge(values, on=_BAR_KEYS, how="left", validate="one_to_one"))

    _, compact_grid, sha, n_chunks = _stream_intraday_chunks(self, clock, targets, chunk_sessions=chunk_sessions, overlap_sessions=overlap_sessions, read_slot_bars=read_slot_bars, remember_market_bars=remember_market_bars, pool_mask_fn=pool_mask_fn, remember=remember, on_chunk=_eval)
    self.last_raw_data = compact_grid
    combined = pd.concat(chunk_outputs, ignore_index=True) if chunk_outputs else targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
    return _finalize_stream(self, targets, combined, declared=declared, meta={**base_meta, "chunk_count": n_chunks}, input_sha256=sha)
