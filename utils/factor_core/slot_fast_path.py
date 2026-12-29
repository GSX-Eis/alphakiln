"""Single-read vectorized and sequential incremental Slot fast paths."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from utils import pit_replay
from utils.contracts.bar_contracts import ContractValidationError, _mask_unavailable_factor_values, _validate_aligned_factor_frame
from utils.data_revision import capture_factor_inputs, factor_input_fingerprint, frame_digest
from utils.market_db.identity import slot_market_db_identity
from utils.slots.frame_helpers import (
    _align_validated_bar_values_body, _bar_factor_change_break_cutoffs, _replay_value_hash,
    _resolve_bound_module, align_validated_bar_values, replay_input_digest, run_same_anchor_bar_slot,
    utc_ns as _utc_ns,
)
from utils.slots.intraday_clock import IntradaySessionSchedule
from utils.slots.intraday_protocol import (
    is_protocol_only_two_stage_intraday, resolve_intraday_chunk_sessions, resolve_overlap_sessions,
)


_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_AVAILABLE = "signal_available_at"


def _normalize_step_output(step_output: Any, bar_slice: pd.DataFrame) -> pd.DataFrame:
    from utils.contracts.factor_bridge import bar_factor_frame

    if isinstance(step_output, pd.DataFrame):
        return bar_factor_frame(step_output)
    if isinstance(step_output, pd.Series):
        aligned = step_output.reindex(bar_slice.index).to_numpy(dtype=float)
        return pd.DataFrame(
            {
                "timestamp_utc": bar_slice["timestamp_utc"].to_numpy(),
                "instrument_id": bar_slice["instrument_id"].to_numpy(),
                "factor_value": aligned,
            }
        )
    if isinstance(step_output, Mapping):
        if len(bar_slice["timestamp_utc"].unique()) != 1:
            raise ValueError("Mapping step output requires a single timestamp per step")
        ts = bar_slice["timestamp_utc"].iloc[0]
        return pd.DataFrame(
            {
                "timestamp_utc": [ts] * len(bar_slice),
                "instrument_id": bar_slice["instrument_id"].to_numpy(),
                "factor_value": [float(step_output.get(inst, np.nan)) for inst in bar_slice["instrument_id"]],
            }
        )
    raise TypeError(f"Unsupported incremental step output type: {type(step_output).__name__}")


def run_vectorized_bar_slot(
    self, clock: pd.DataFrame, targets: pd.DataFrame, *, read_slot_bars: Callable,
    remember_market_bars: Callable, pool_mask_fn: Callable, remember: bool,
) -> pd.DataFrame:
    """Single-read causal vectorized fast path for immutable Bar slots."""
    from utils.contracts.factor_bridge import bar_factor_frame, mask_bar_grid_out_of_pool

    if targets.empty:
        if remember:
            remember_market_bars(self, *read_slot_bars(self, expected=clock))
        empty = targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
        empty.attrs["factor_input_fingerprint"] = {"declared_params": capture_factor_inputs(self)}
        return empty

    max_cutoff = targets[_AVAILABLE].max()
    effective_clock = clock.loc[clock[_AVAILABLE].le(max_cutoff)].sort_values(["instrument_id", "timestamp_utc"])
    full_bars, full_grid, calendars = read_slot_bars(self, expected=effective_clock, as_of=max_cutoff)
    input_sha256 = frame_digest(full_grid) if getattr(self.slot, "slot_data_fingerprint", None) in (None, slot_market_db_identity(self.slot)) else None
    remember_market_bars(self, full_bars, full_grid, calendars)

    pool_mask = pool_mask_fn(self, full_grid) if self.use_dynamic_pool else None
    mask_input = pool_mask is not None and self.dynamic_pool_mode != "factor"
    calculation_grid = mask_bar_grid_out_of_pool(full_grid, pool_mask) if mask_input else full_grid
    self.last_raw_data = calculation_grid
    declared = capture_factor_inputs(self)
    expected = full_grid[_BAR_KEYS].reset_index(drop=True)
    expected.attrs = {}
    raw_values = (
        expected.iloc[:0].assign(factor_value=pd.Series(dtype=float))
        if (calculation_grid.empty or (mask_input and not pool_mask.any()))
        else bar_factor_frame(self.calculate_factor(calculation_grid))
    )
    raw_values.attrs = {}
    checked = raw_values.merge(expected, on=_BAR_KEYS, how="left", indicator=True)
    if (checked._merge.eq("left_only") & checked.factor_value.notna()).any():
        raise ValueError("factor output contains keys outside the Session grid")
    values = expected.merge(raw_values, on=_BAR_KEYS, how="left", validate="one_to_one")
    unavail = ~full_grid.observed.to_numpy() | (~pool_mask if pool_mask is not None else False)
    values["factor_value"] = _mask_unavailable_factor_values(values["factor_value"], unavail)

    if remember and len(effective_clock) < len(clock):
        remember_market_bars(self, *read_slot_bars(self, expected=clock))

    target_keys = targets[_BAR_KEYS].reset_index(drop=True)
    target_keys.attrs = {}
    values.attrs = {}
    result = target_keys.merge(values, on=_BAR_KEYS, how="left", validate="one_to_one")
    provenance: dict[str, Any] = {"declared_params": declared}
    if input_sha256 is not None:
        provenance["factor_input_sha256"] = input_sha256
    result.attrs["factor_input_fingerprint"] = provenance
    return result


def run_incremental_bar_slot(
    self, clock: pd.DataFrame, targets: pd.DataFrame, *, read_slot_bars: Callable,
    remember_market_bars: Callable, pool_mask_fn: Callable, get_incremental_spec_fn: Callable, remember: bool,
) -> pd.DataFrame:
    """Single-read sequential incremental fast path for stateful causal Bar factors."""
    if targets.empty:
        if remember:
            remember_market_bars(self, *read_slot_bars(self, expected=clock))
        empty = targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
        empty.attrs["factor_input_fingerprint"] = {"declared_params": capture_factor_inputs(self)}
        return empty

    max_cutoff = targets[_AVAILABLE].max()
    effective_clock = clock.loc[clock[_AVAILABLE].le(max_cutoff)].sort_values(["instrument_id", "timestamp_utc"])
    full_bars, full_grid, calendars = read_slot_bars(self, expected=effective_clock, as_of=max_cutoff)
    input_sha256 = frame_digest(full_grid) if getattr(self.slot, "slot_data_fingerprint", None) in (None, slot_market_db_identity(self.slot)) else None
    remember_market_bars(self, full_bars, full_grid, calendars)

    from utils.contracts.factor_bridge import mask_bar_grid_out_of_pool

    pool_mask = pool_mask_fn(self, full_grid) if self.use_dynamic_pool else None
    mask_input = pool_mask is not None and self.dynamic_pool_mode != "factor"
    calculation_grid = mask_bar_grid_out_of_pool(full_grid, pool_mask) if mask_input else full_grid
    self.last_raw_data = calculation_grid
    declared = capture_factor_inputs(self)
    expected = full_grid[_BAR_KEYS]

    spec = get_incremental_spec_fn(self)
    use_builtin = spec is not None
    if use_builtin:
        engine = spec.create_engine() if hasattr(spec, "create_engine") else spec
        state = None
        step_fn = lambda _s, sl: (None, engine.step(sl))
    else:
        state = self.init_incremental_state()
        step_fn = self.step_incremental

    if calculation_grid.empty or (mask_input and not pool_mask.any()):
        values = expected.assign(factor_value=np.nan)
    else:
        with_avail = calculation_grid.merge(
            effective_clock[[*_BAR_KEYS, _AVAILABLE]],
            on=_BAR_KEYS,
            how="left",
            validate="one_to_one",
        )
        grid_cols = list(full_grid.columns)
        step_frames: list[pd.DataFrame] = []
        for _, group in with_avail.groupby(_AVAILABLE, sort=True):
            bar_slice = group[grid_cols]
            if use_builtin:
                _, step_df = step_fn(state, bar_slice)
                step_frames.append(step_df)
            else:
                state, raw_out = step_fn(state, bar_slice)
                step_df = _normalize_step_output(raw_out, bar_slice)
                slice_keys = pd.MultiIndex.from_frame(bar_slice[_BAR_KEYS])
                out_keys = pd.MultiIndex.from_frame(step_df[_BAR_KEYS])
                if not out_keys.isin(slice_keys).all():
                    raise ValueError("incremental step emitted keys outside current bar_slice")
                step_frames.append(step_df)

        combined = (
            pd.concat(step_frames, ignore_index=True)
            if step_frames
            else expected.iloc[:0].assign(factor_value=pd.Series(dtype=float))
        )
        values = expected.merge(combined, on=_BAR_KEYS, how="left", validate="one_to_one")

    unavail = ~full_grid.observed.to_numpy() | (~pool_mask if pool_mask is not None else False)
    values["factor_value"] = _mask_unavailable_factor_values(values["factor_value"], unavail)

    if remember and len(effective_clock) < len(clock):
        remember_market_bars(self, *read_slot_bars(self, expected=clock))

    result = targets[_BAR_KEYS].merge(values, on=_BAR_KEYS, how="left", validate="one_to_one")
    provenance: dict[str, Any] = {"declared_params": declared}
    if input_sha256 is not None:
        provenance["factor_input_sha256"] = input_sha256
    result.attrs["factor_input_fingerprint"] = provenance
    return result


def run_vectorized_panel_slot(
    self,
    clock: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    panel_dates_fn: Callable,
) -> pd.DataFrame:
    """Single-read causal vectorized fast path for non-bar-grid panel Slot factors."""
    result = targets[_BAR_KEYS].copy()
    empty = result.iloc[:0].assign(factor_value=pd.Series(dtype=float))
    if targets.empty:
        empty.attrs["factor_input_fingerprint"] = {"declared_params": capture_factor_inputs(self)}
        return empty

    max_cutoff = targets[_AVAILABLE].max()
    effective_clock = clock.loc[clock[_AVAILABLE].le(max_cutoff)].sort_values(["instrument_id", "timestamp_utc"])
    self._slot_input_window = (effective_clock, max_cutoff)
    try:
        raw = self._get_raw_data_for_factor()
    finally:
        del self._slot_input_window

    input_sha256 = (
        frame_digest(raw)
        if getattr(self.slot, "slot_data_fingerprint", None) in (None, slot_market_db_identity(self.slot))
        else None
    )
    self.last_raw_data = raw
    declared = capture_factor_inputs(self)
    if raw.empty:
        empty.attrs["factor_input_fingerprint"] = {"declared_params": declared, **({"factor_input_sha256": input_sha256} if input_sha256 is not None else {})}
        return empty

    if self.pit_enabled:
        raw = self._apply_pit_adjustment(raw)
    values = self._normalize_factor_dataframe(self.calculate_factor(raw), raw)
    if values.empty:
        empty.attrs["factor_input_fingerprint"] = {
            "declared_params": declared,
            **({"factor_input_sha256": input_sha256} if input_sha256 is not None else {}),
        }
        return empty

    from utils.contracts.factor_bridge import _lookup_panel_values

    target_dates = panel_dates_fn(self, targets)
    panel = values.reindex(index=pd.DatetimeIndex(target_dates.unique()))
    result["factor_value"] = _lookup_panel_values(panel, target_dates, targets.instrument_id)
    provenance: dict[str, Any] = {"declared_params": declared}
    if input_sha256 is not None:
        provenance["factor_input_sha256"] = input_sha256
    result.attrs["factor_input_fingerprint"] = provenance
    return result


@dataclass
class PrefetchedPanelContext:
    """Single-read panel snapshot with provenance and optional disk-cache key."""

    raw_data: pd.DataFrame
    provenance: dict[str, Any]
    cache_key: str | None = None


def run_prefetched_panel_slot(
    self, factor_base_cls: type, *, force_recalculate: bool = False, use_cache: bool = True, metrics: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Single-read panel execution with in-memory PIT slicing and factor-v5 cache support."""
    started, target_metrics = time.perf_counter(), metrics if metrics is not None else getattr(self, "last_performance_metrics", None)
    if not isinstance(target_metrics, dict):
        target_metrics = {}
        try: self.last_performance_metrics = target_metrics
        except Exception: target_metrics = None
    try:
        fetch_started = time.perf_counter()
        try: raw_data = self._get_raw_data_for_factor()
        finally:
            if isinstance(target_metrics, dict): target_metrics["raw_fetch_seconds"] = time.perf_counter() - fetch_started
        try: self.last_raw_data = raw_data
        except Exception: pass
        if isinstance(target_metrics, dict):
            target_metrics.update({"raw_rows": len(raw_data), "raw_fields": list(raw_data.columns), "raw_memory_mb": float(raw_data.memory_usage(deep=True).sum() / 1024**2)})
        provenance = factor_input_fingerprint(self, raw_data)
        planned_mode, _, _ = pit_replay.enrich_panel_provenance(self, factor_base_cls, provenance, target_metrics if isinstance(target_metrics, dict) else None)
        cache_dir = getattr(self, "cache_dir", None)
        cache_key = self._get_cache_key(raw_data, captured_inputs=provenance) if (use_cache and cache_dir) else None
        ctx = PrefetchedPanelContext(raw_data=raw_data, provenance=provenance, cache_key=cache_key)
        if use_cache and not force_recalculate and ctx.cache_key:
            cached = self._load_from_cache(ctx.cache_key)
            if cached is not None:
                self.logger.info(f"从缓存加载因子 {self.factor_name}")
                cached.attrs["factor_input_fingerprint"] = ctx.provenance
                if isinstance(target_metrics, dict):
                    target_metrics.setdefault("pit_seconds", 0.0); target_metrics.setdefault("calculate_seconds", 0.0); target_metrics["slot_cache_hit"] = True
                return cached
        if ctx.raw_data.empty:
            self.logger.warning("原始数据为空，返回空DataFrame")
            return pd.DataFrame()
        run_metrics: dict[str, Any] | None = None
        if getattr(self, "pit_enabled", False):
            run_metrics = target_metrics if isinstance(target_metrics, dict) else {}
            factor_values = pit_replay.replay_pit_panel(self, factor_base_cls, ctx.raw_data, metrics=run_metrics)
            pit_replay.sync_panel_provenance(ctx.provenance, run_metrics)
        else:
            if isinstance(target_metrics, dict): target_metrics.setdefault("pit_seconds", 0.0)
            calc_started = time.perf_counter()
            try: raw_values = self.calculate_factor(ctx.raw_data)
            finally:
                if isinstance(target_metrics, dict): target_metrics["calculate_seconds"] = time.perf_counter() - calc_started
            factor_values = factor_base_cls._normalize_factor_dataframe(raw_values, ctx.raw_data)
        if pit_replay.resolve_warmup_sessions(self) > 0: factor_values = pit_replay.clip_frame_to_window(factor_values, self.start_date, self.end_date)
        if factor_values.empty: self.logger.warning("因子计算返回空DataFrame"); return pd.DataFrame()
        if getattr(self, "use_dynamic_pool", False) and getattr(self, "stock_pools_by_period", None) and getattr(self, "dynamic_pool_mode", "factor") in ("factor", "both"): factor_values = self._apply_dynamic_pool_to_factor_df(factor_values)
        factor_values.attrs["factor_input_fingerprint"] = ctx.provenance
        if use_cache and cache_dir and ctx.cache_key and (run_metrics is None or run_metrics.get("pit_execution_mode") == planned_mode):
            try: self._save_to_cache(factor_values, ctx.cache_key)
            except Exception as exc: self.logger.warning(f"保存缓存失败: {exc}")
        return factor_values
    finally:
        if isinstance(target_metrics, dict): target_metrics["total_seconds"] = time.perf_counter() - started


def dispatch_causal_slot_values(
    self,
    clock: pd.DataFrame | IntradaySessionSchedule | None,
    targets: pd.DataFrame | None = None,
    *,
    bindings: tuple,
    read_slot_bars: Callable,
    remember_market_bars: Callable,
    pool_mask_fn: Callable,
    panel_dates_fn: Callable,
    pit_replay_fn: Callable,
    force_recalculate: bool = False,
    remember: bool = False,
    calculate: bool = True,
    execution_mode: str | None = None,
) -> pd.DataFrame:
    """Resolve mode, check pre-read cache, and run vectorized/incremental/PIT-replay path."""
    factor_base_cls, stock_filter_cls, apply_pit_adjustment, cache_mod, mode_mod, _ = bindings
    route = getattr(self, "_frequency_route", None)
    bar = bool(route.bar_grid) if route is not None else False

    if not bar and clock is None:
        mode = "pit_replay" if getattr(self, "pit_enabled", False) else "vectorized"
        reason = "prefetched_panel_pit_replay" if mode == "pit_replay" else "prefetched_panel_vectorized"
        self.last_slot_execution_mode = mode
        metrics = getattr(self, "last_performance_metrics", None)
        if not isinstance(metrics, dict):
            metrics = {}
            self.last_performance_metrics = metrics
        metrics.update({"slot_execution_mode": mode, "slot_execution_reason": reason, "slot_cache_hit": False})
        use_cache = not getattr(self, "_panel_cache_disabled", False)
        return run_prefetched_panel_slot(
            self, factor_base_cls, force_recalculate=force_recalculate, use_cache=use_cache, metrics=metrics
        )

    assert clock is not None
    is_lazy_schedule = isinstance(clock, IntradaySessionSchedule)
    targets = (clock.daily_targets if is_lazy_schedule else clock) if targets is None else targets

    if not calculate:
        if is_lazy_schedule:
            clock = self._slot_clock()
            is_lazy_schedule = False
        has_revision, _ = mode_mod.slot_has_historical_revision(self)
        if bar and not has_revision:
            as_of = clock[_AVAILABLE].max() if not clock.empty else None
            bars, grid, calendars = read_slot_bars(self, expected=clock, as_of=as_of)
            remember_market_bars(self, bars, grid.reset_index(drop=True), calendars)
            empty = targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
            empty.attrs["factor_input_fingerprint"] = {}
            return empty
        return pit_replay_fn(
            self, clock, targets, force_recalculate=force_recalculate, remember=remember, calculate=False
        )

    mode, reason = mode_mod.resolve_slot_execution_mode(self, factor_base_cls, requested_mode=execution_mode, bar_grid=bar)
    self.last_slot_execution_mode = mode
    metrics = {**(getattr(self, "last_performance_metrics", {}) or {}), "slot_execution_mode": mode, "slot_execution_reason": reason, "slot_cache_hit": False}
    streaming_mode = ("two_stage" if (bar and reason in ("dynamic_pit_intraday_two_stage", "intraday_two_stage"))
                      else "overlap_window" if (bar and reason in ("dynamic_pit_intraday_overlap", "intraday_overlap")) else None)
    if is_lazy_schedule and not (mode == "vectorized" and streaming_mode is not None):
        clock = self._slot_clock()
        is_lazy_schedule = False
    exp_cs = resolve_intraday_chunk_sessions(self) if streaming_mode is not None else None
    exp_ov = resolve_overlap_sessions(self) if streaming_mode == "overlap_window" else None
    streaming_cfg = (
        {"mode": streaming_mode, "chunk_sessions": exp_cs, "overlap_sessions": exp_ov}
        if streaming_mode is not None
        else None
    )
    is_dyn_bar = bar and mode_mod.uses_factor_adjusted_pricing(self)
    proto_only = bar and is_protocol_only_two_stage_intraday(self, factor_base_cls)
    planned_pit_mode = ("one_pass" if (is_dyn_bar and reason in ("dynamic_pit_one_pass", "dynamic_pit_intraday_two_stage", "dynamic_pit_intraday_overlap"))
                        else "same_anchor_pit_replay" if (is_dyn_bar and reason == "dynamic_pit_same_anchor_pit_replay" and not proto_only)
                        else ("pit_replay" if is_dyn_bar else None))

    inc_spec = mode_mod.get_incremental_spec(self)
    skip_panel_cache = not bar and getattr(self, "_panel_cache_disabled", False)
    pre_key = None if skip_panel_cache else cache_mod.build_slot_pre_read_cache_key(
        self, factor_base_cls, stock_filter_cls, apply_pit_adjustment, clock, targets, mode,
        remember=remember, incremental_spec=inc_spec, pit_execution_mode=planned_pit_mode,
        intraday_streaming_config=streaming_cfg,
    )
    if not force_recalculate and pre_key is not None:
        cached = cache_mod.load_slot_pre_read_cache(self, pre_key, targets, remember=remember)
        cached_fp = cached.attrs.get("factor_input_fingerprint") if cached is not None else None
        if cached is not None:
            c_pit, c_sm, c_cs, c_ov = (cached_fp.get(k) if isinstance(cached_fp, dict) else None for k in ("pit_execution_mode", "intraday_streaming_mode", "chunk_sessions", "overlap_sessions"))
            if (planned_pit_mode is not None and c_pit != planned_pit_mode) or (streaming_mode is not None and (c_sm != streaming_mode or c_cs != exp_cs or (streaming_mode == "overlap_window" and c_ov != exp_ov))) or (streaming_mode is None and c_sm is not None):
                cached = None
        if cached is not None:
            metrics["slot_cache_hit"] = True
            if planned_pit_mode is not None: metrics["pit_execution_mode"] = planned_pit_mode
            if streaming_mode is not None and isinstance(cached_fp, dict):
                metrics.update({k: cached_fp[k] for k in ("intraday_streaming_mode", "chunk_sessions", "chunk_count", "overlap_sessions") if k in cached_fp})
            self.last_performance_metrics = metrics
            return cached

    actual_pit_mode = planned_pit_mode
    if mode == "vectorized":
        if bar and streaming_mode is not None:
            stream_mod = _resolve_bound_module(self, "_intraday_streaming_module", factor_base_cls)
            stream_fn = stream_mod.run_intraday_two_stage_bar_slot if streaming_mode == "two_stage" else stream_mod.run_intraday_overlap_bar_slot
            result, stream_metrics = stream_fn(self, clock, targets, read_slot_bars=read_slot_bars, remember_market_bars=remember_market_bars, pool_mask_fn=pool_mask_fn, remember=remember)
            metrics.update(stream_metrics)
        elif bar:
            result = run_vectorized_bar_slot(self, clock, targets, read_slot_bars=read_slot_bars, remember_market_bars=remember_market_bars, pool_mask_fn=pool_mask_fn, remember=remember)
        else:
            result = run_vectorized_panel_slot(self, clock, targets, panel_dates_fn=panel_dates_fn)
    elif mode == "incremental":
        result = run_incremental_bar_slot(
            self, clock, targets, read_slot_bars=read_slot_bars,
            remember_market_bars=remember_market_bars, pool_mask_fn=pool_mask_fn,
            get_incremental_spec_fn=mode_mod.get_incremental_spec, remember=remember,
        )
    elif bar and proto_only:
        stream_mod = _resolve_bound_module(self, "_intraday_streaming_module", factor_base_cls)
        result = stream_mod.run_intraday_two_stage_pit_replay_bar_slot(
            self, clock, targets, read_slot_bars=read_slot_bars,
            remember_market_bars=remember_market_bars, pool_mask_fn=pool_mask_fn, remember=remember,
        )
    elif bar and reason == "dynamic_pit_same_anchor_pit_replay":
        actual_pit_mode, result = run_same_anchor_bar_slot(
            self, clock, targets, remember_market_bars=remember_market_bars,
            pit_replay_fn=pit_replay_fn, force_recalculate=force_recalculate, remember=remember,
            bar_bridge_mod=_resolve_bound_module(self, "_bar_bridge_module", factor_base_cls),
        )
    else:
        result = pit_replay_fn(
            self, clock, targets, force_recalculate=force_recalculate, remember=remember, calculate=True,
        )

    if actual_pit_mode is not None:
        metrics["pit_execution_mode"] = actual_pit_mode
        if isinstance(result.attrs.get("factor_input_fingerprint"), dict):
            result.attrs["factor_input_fingerprint"]["pit_execution_mode"] = actual_pit_mode
    self.last_performance_metrics = metrics
    if pre_key is not None and (planned_pit_mode is None or actual_pit_mode == planned_pit_mode):
        cache_mod.save_slot_pre_read_cache(self, pre_key, result, remember=remember)
    return result
