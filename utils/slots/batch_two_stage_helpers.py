"""Low-level state containers and pure helpers for batch shared two-stage bar materialization."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pandas as pd

_TWO_STAGE_REASONS = frozenset({"dynamic_pit_intraday_two_stage", "intraday_two_stage"})


@dataclass
class _SharedTwoStageMember:
    orig_idx: int
    factor: Any
    bindings: tuple[Any, ...]
    reason: str
    chunk_sessions: int
    planned_pit_mode: str | None = None
    pre_key: str | None = None
    declared: Any = None


@dataclass
class _TwoStageFactorState:
    member: _SharedTwoStageMember
    input_hash: Any
    compact_parts: list[pd.DataFrame]
    coverage: dict[str, dict[Any, tuple[Any, Any]]]
    merged_cals: dict[str, Any]
    last_attrs: dict[str, Any]
    daily_parts: list[pd.DataFrame]
    pool_mask_fn: Callable[..., Any] | None
    n_chunks: int = 0


def _finalize_two_stage_panel(factor: Any, values: pd.DataFrame) -> pd.DataFrame:
    from utils.contracts.factor_bridge import incomplete_bar_keys, mask_incomplete_bars, session_daily_frame

    panel = session_daily_frame(mask_incomplete_bars(values, incomplete_bar_keys(factor.market_bar_grid)), factor.market_bar_grid)
    panel.attrs.update(values.attrs)
    return panel


def _apply_two_stage_metrics(
    member: _SharedTwoStageMember, values: pd.DataFrame, *, cache_hit: bool, extra_metrics: dict[str, Any],
) -> None:
    factor = member.factor
    factor.last_slot_execution_mode = "vectorized"
    metrics = {
        **(getattr(factor, "last_performance_metrics", {}) or {}),
        "slot_execution_mode": "vectorized",
        "slot_execution_reason": member.reason,
        "slot_cache_hit": cache_hit,
        **extra_metrics,
    }
    if member.planned_pit_mode is not None:
        metrics["pit_execution_mode"] = member.planned_pit_mode
        if not cache_hit and isinstance(values.attrs.get("factor_input_fingerprint"), dict):
            values.attrs["factor_input_fingerprint"]["pit_execution_mode"] = member.planned_pit_mode
    factor.last_performance_metrics = metrics


@dataclass
class _DeferredCacheHit:
    member: _SharedTwoStageMember
    cached: pd.DataFrame
    extra_metrics: dict[str, Any]
    panel: pd.DataFrame
    instrument_metadata: Any
    market_calendars: Any
    calendar_hash: Any
    rth_reference_calendar: Any


def _probe_two_stage_pre_cache(
    member: _SharedTwoStageMember, schedule: Any, targets: pd.DataFrame, *, force_recalculate: bool,
) -> _DeferredCacheHit | None:
    """Check pre-read cache via an isolated proxy so factor state stays untouched until commit."""
    factor = member.factor
    factor_base_cls, stock_filter_cls, apply_pit_adjustment, cache_mod, mode_mod, _ = member.bindings
    is_dyn_bar = mode_mod.uses_factor_adjusted_pricing(factor)
    member.planned_pit_mode = (
        "one_pass" if (is_dyn_bar and member.reason == "dynamic_pit_intraday_two_stage")
        else ("pit_replay" if is_dyn_bar else None)
    )
    streaming_cfg = {"mode": "two_stage", "chunk_sessions": member.chunk_sessions, "overlap_sessions": None}
    member.pre_key = cache_mod.build_slot_pre_read_cache_key(
        factor, factor_base_cls, stock_filter_cls, apply_pit_adjustment,
        schedule, targets, "vectorized", remember=True,
        incremental_spec=mode_mod.get_incremental_spec(factor),
        pit_execution_mode=member.planned_pit_mode, intraday_streaming_config=streaming_cfg,
    )
    if force_recalculate or member.pre_key is None:
        return None
    probe = SimpleNamespace(
        cache_dir=factor.cache_dir, slot=factor.slot,
        _load_from_cache=factor._load_from_cache, logger=factor.logger,
    )
    cached = cache_mod.load_slot_pre_read_cache(probe, member.pre_key, targets, remember=True)
    if cached is None:
        return None
    fp = cached.attrs.get("factor_input_fingerprint")
    c_pit, c_sm, c_cs = (fp.get(k) if isinstance(fp, dict) else None for k in ("pit_execution_mode", "intraday_streaming_mode", "chunk_sessions"))
    if (member.planned_pit_mode is not None and c_pit != member.planned_pit_mode) or c_sm != "two_stage" or c_cs != member.chunk_sessions:
        return None
    extra = (
        {mk: fp[mk] for mk in ("intraday_streaming_mode", "chunk_sessions", "chunk_count", "overlap_sessions") if mk in fp}
        if isinstance(fp, dict) else {}
    )
    panel = _finalize_two_stage_panel(probe, cached)
    return _DeferredCacheHit(
        member=member, cached=cached, extra_metrics=extra, panel=panel,
        instrument_metadata=probe.instrument_metadata, market_calendars=probe.market_calendars,
        calendar_hash=probe.calendar_hash, rth_reference_calendar=probe.rth_reference_calendar,
    )


def _commit_deferred_cache_hits(deferred_hits: Sequence[_DeferredCacheHit], results: list[Any]) -> None:
    for hit in deferred_hits:
        factor = hit.member.factor
        factor.instrument_metadata = hit.instrument_metadata
        factor.market_calendars = hit.market_calendars
        factor.calendar_hash = hit.calendar_hash
        factor.rth_reference_calendar = hit.rth_reference_calendar
        _apply_two_stage_metrics(hit.member, hit.cached, cache_hit=True, extra_metrics=hit.extra_metrics)
        results[hit.member.orig_idx] = hit.panel
