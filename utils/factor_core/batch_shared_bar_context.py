"""Read-only shared Bar panel context and K-factor batch materialization scheduler."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from utils.data_revision import frame_digest
from utils.market_db.identity import slot_market_db_identity
from utils.slots.batch_bar_context import (
    BatchMaterializationResult, BatchSharedBarContext, DEFAULT_BATCH_SIZE, DEFAULT_MAX_ENTRIES,
    _ACTIVE_BATCH_SHARED_BAR_SCOPE, _BAR_KEYS, _BATCH_RELEASE_ATTRS, _ContextScope, _FrozenBarEntry,
    _FrozenFrame, _GRID_KEY_COLUMNS, _INVALID, _SafeFrozenFrame, _batch_group_key, _build_shared_bar_key,
    _frame_digest_no_attrs, _freeze_column, _hash_expected_grid, _is_utc_tz, _normalize_as_of_key,
    _opt_str, _release_factor_batch_frames, _resolve_bar_feed_revision, _snapshot_factor_batch_frames,
    _validate_non_bool_int, get_active_batch_shared_bar_context,
)
from utils.slots.causal_scope import (_ACTIVE_CAUSAL_PROBE_IDS, _canonical_json_sha256, _normalize_scope_date, _resolve_scope_calendar_hash, resolve_reliable_data_revision)
from utils.slots.frame_helpers import _clone_slot_attrs, utc_ns
from utils.slots.intraday_tensor_stage1 import (
    _CachedTensorBase, _build_tensor_base, factor_supports_tensor_stage1, resolve_stage1_tensor_fields,
)

_TWO_STAGE_REASONS = frozenset({"dynamic_pit_intraday_two_stage", "intraday_two_stage"})
_AUX_RELEASE_ATTRS: tuple[str, ...] = ("market_bars", "last_raw_data")


def _release_factor_aux_frames(snapshot: tuple[Any, dict[str, tuple[bool, Any]]]) -> None:
    """Release newly written non-staging batch frames while preserving market_bar_grid and pre-existing state."""
    factor, saved = snapshot
    fdict = getattr(factor, "__dict__", None)
    if not isinstance(fdict, dict):
        return
    for attr in _AUX_RELEASE_ATTRS:
        current = fdict.get(attr)
        if current is None:
            continue
        prev = saved.get(attr)
        if prev is not None:
            is_weak, ref = prev
            if (ref() if is_weak else ref) is current:
                continue
        fdict[attr] = None


def _should_isolate_solo_chunk(factor: Any) -> bool:
    """Return True when a factor resolves to pit_replay and should stage in its own 1-factor chunk."""
    if getattr(factor, "slot_execution_mode", "auto") == "pit_replay":
        return True
    get_bindings = getattr(factor, "_slot_execution_bindings", None)
    route = getattr(factor, "_frequency_route", None)
    if not callable(get_bindings) or not getattr(route, "bar_grid", False):
        return False
    try:
        factor_base_cls, _, _, _, mode_mod, _ = get_bindings()
        mode, _ = mode_mod.resolve_slot_execution_mode(factor, factor_base_cls, bar_grid=True)
        return mode == "pit_replay"
    except (RuntimeError, ValueError, TypeError):
        return True


def _grid_backing_array(grid: Any) -> np.ndarray | None:
    """Return a representative non-object backing ndarray for a non-empty bar grid."""
    if not isinstance(grid, pd.DataFrame) or grid.empty:
        return None
    ordered = [c for c in ("close", "open", "volume", "observed") if c in grid.columns]
    ordered.extend(c for c in grid.columns if c not in ordered)
    for col in ordered:
        series = grid[col]
        arr = getattr(series.array, "_ndarray", None) if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) else series.to_numpy(copy=False)
        if isinstance(arr, np.ndarray) and arr.size > 0 and arr.dtype != object and not arr.dtype.hasobject:
            return arr
    return None


def _grid_shares_ctx_cache(arr: np.ndarray, ctx: BatchSharedBarContext) -> bool:
    """Return True iff arr is read-only and shares backing memory with an active ctx cache grid."""
    if arr.flags.writeable:
        return False
    for entry in ctx._cache.values():
        for _, col_data, _ in entry.grid.columns:
            backing = col_data if isinstance(col_data, np.ndarray) else getattr(col_data, "_ndarray", None)
            if isinstance(backing, np.ndarray) and np.shares_memory(arr, backing):
                return True
    return False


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


def _classify_two_stage_member(
    orig_idx: int, factor: Any, bar_bridge: Any, intraday_streaming: Any,
) -> tuple[tuple[Any, ...], _SharedTwoStageMember] | None:
    """Return (subgroup_key, member) iff factor is fail-closed eligible for chunk-outer two-stage sharing."""
    get_bindings = getattr(factor, "_slot_execution_bindings", None)
    if not callable(get_bindings):
        return None
    bindings = get_bindings()
    factor_base_cls, _, _, _, mode_mod, _ = bindings
    if not isinstance(factor, factor_base_cls):
        return None
    fdict = getattr(factor, "__dict__", {})
    for method_name in ("get_factor_values", "_get_market_factor_values", "_fetch_market_bars"):
        if getattr(type(factor), method_name, None) is not getattr(factor_base_cls, method_name, None) or method_name in fdict:
            return None
    route = getattr(factor, "_frequency_route", None)
    freq = getattr(route, "frequency", None)
    if (
        not getattr(route, "bar_grid", False)
        or getattr(freq, "canonical", None) != "5min"
        or not bar_bridge._session_rollup(factor)
    ):
        return None
    if (
        id(factor) in _ACTIVE_CAUSAL_PROBE_IDS.get()
        or getattr(factor, "_prefetched_slot_bar_reader", None) is not None
        or getattr(factor, "_slot_slice_probe", None) is not None
        or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
        or getattr(factor, "_causal_gate_passed", None) is not True
        or getattr(factor, "_causal_gate_intraday_streaming", None) is None
        or getattr(factor, "slot_execution_mode", "auto") in ("pit_replay", "incremental")
    ):
        return None
    try:
        mode_mod.require_causal_fast_path_gate(factor)
        mode, reason = mode_mod.resolve_slot_execution_mode(factor, factor_base_cls, bar_grid=True)
        chunk_sessions = intraday_streaming.resolve_intraday_chunk_sessions(factor)
    except (RuntimeError, ValueError, TypeError):
        return None
    if mode != "vectorized" or reason not in _TWO_STAGE_REASONS or not intraday_streaming.factor_supports_two_stage_intraday(factor):
        return None
    slot = factor.slot
    bar_feed = getattr(slot, "bar_feed", None)
    has_read_factor_panel = callable(getattr(bar_feed, "read_factor_panel", None))
    sub_key = (
        chunk_sessions,
        id(getattr(slot, "calendar", None)),
        bool(getattr(slot, "uses_factor_adjusted_pricing", False)),
        getattr(slot, "provider_kind", None),
        str(getattr(factor, "start_date", "")),
        str(getattr(factor, "end_date", "")),
        getattr(factor, "source_revision", None),
        (bool(getattr(factor, "pit_enabled", False)), str(getattr(factor, "pit_factor_column", "factor"))) if has_read_factor_panel else None,
    )
    return sub_key, _SharedTwoStageMember(orig_idx=orig_idx, factor=factor, bindings=bindings, reason=reason, chunk_sessions=chunk_sessions)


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


def _reduce_frozen_chunk(
    factor: Any,
    chunk_grid: pd.DataFrame,
    pool_mask_fn: Callable[..., Any] | None,
    intraday_streaming: Any,
    *,
    chunk_tensors: dict[tuple[str, tuple[str, ...] | None], _CachedTensorBase | None] | None = None,
    cache_key: str | None = None,
) -> pd.DataFrame:
    """Run structurally per-session Stage-1 reducer on a read-only chunk with chunk-level O(1) freezing."""
    if chunk_tensors is not None and cache_key is not None and factor_supports_tensor_stage1(factor) and not chunk_grid.empty:
        fields = resolve_stage1_tensor_fields(factor)
        t_key = (cache_key, fields)
        if t_key not in chunk_tensors:
            chunk_tensors[t_key] = _build_tensor_base(chunk_grid, pool_mask=None, fields=fields, attrs=None)
        if (cached_base := chunk_tensors[t_key]) is not None:
            return intraday_streaming.reduce_stage1_bar_grid(
                factor,
                chunk_grid,
                pool_mask_fn=pool_mask_fn,
                per_session=True,
                read_only=True,
                cached_tensor_base=cached_base,
            )
    return intraday_streaming.reduce_stage1_bar_grid(
        factor,
        chunk_grid,
        pool_mask_fn=pool_mask_fn,
        per_session=True,
        read_only=True,
    )


def _process_shared_two_stage_chunk(
    ctx: BatchSharedBarContext,
    states: Sequence[_TwoStageFactorState],
    win_clock: pd.DataFrame,
    as_of: Any,
    win_targets: pd.DataFrame,
    *,
    bar_bridge: Any,
    intraday_streaming: Any,
    compact_cols: Sequence[str],
) -> None:
    """Process one 5min chunk across all active two-stage factors and release all 5min buffers on return."""
    chunk_tensors: dict[tuple[str, tuple[str, ...] | None], _CachedTensorBase | None] = {}
    try:
        for st in states:
            st.n_chunks += 1
            ctx._last_read_meta = None
            c_bars, c_grid, c_cals = bar_bridge._read_slot_bars(st.member.factor, expected=win_clock, as_of=as_of)
            read_meta = ctx._last_read_meta
            try:
                if st.input_hash is not None:
                    digest = read_meta[1] if (read_meta is not None and read_meta[1] is not None) else _frame_digest_no_attrs(c_grid)
                    st.input_hash.update(bytes.fromhex(digest))
                for name in ("raw_coverage_by_instrument", "raw_coverage_by_key"):
                    for key, (s_ts, e_ts) in (c_bars.attrs.get(name) or {}).items():
                        ps, pe = st.coverage[name].get(key, (pd.NaT, pd.NaT))
                        st.coverage[name][key] = (
                            min((a for a in (ps, s_ts) if pd.notna(a)), default=pd.NaT),
                            max((b for b in (pe, e_ts) if pd.notna(b)), default=pd.NaT),
                        )
                if not win_targets.empty and not c_grid.empty:
                    tk = win_targets[_BAR_KEYS].reset_index(drop=True); tk.attrs = {}
                    gs = c_grid[[c for c in compact_cols if c in c_grid.columns]].copy(deep=False); gs.attrs = {}
                    cr = tk.merge(gs, on=_BAR_KEYS, how="inner", validate="one_to_one"); cr.attrs = {}
                    st.compact_parts.append(cr)
                st.merged_cals.update(c_cals)
                st.last_attrs = dict(c_bars.attrs)
                if read_meta is None and not c_grid.empty:
                    c_grid = _SafeFrozenFrame.from_dataframe(c_grid).checkout()
                st.daily_parts.append(_reduce_frozen_chunk(
                    st.member.factor,
                    c_grid,
                    st.pool_mask_fn,
                    intraday_streaming,
                    chunk_tensors=chunk_tensors,
                    cache_key=(read_meta[0] if read_meta is not None else None),
                ))
            finally:
                del c_bars, c_grid
    finally:
        chunk_tensors.clear()
        ctx.clear()


def _run_shared_two_stage_group(
    ctx: BatchSharedBarContext,
    members: list[_SharedTwoStageMember],
    results: list[Any],
    deferred_hits: list[_DeferredCacheHit],
    *,
    force_recalculate: bool,
    bar_bridge: Any,
    intraday_streaming: Any,
    snap_by_idx: Mapping[int, tuple[Any, dict[str, tuple[bool, Any]]]] | None = None,
) -> list[tuple[int, Any]]:
    """Run chunk-outer, factor-inner shared two-stage execution; return any single fallback item."""
    from utils.data_revision import capture_factor_inputs
    from utils.slots.intraday_clock import build_intraday_session_schedule

    chunk_sessions = members[0].chunk_sessions
    schedule = build_intraday_session_schedule(members[0].factor, bar_bridge._bucket_strategy)
    targets = schedule.daily_targets

    active: list[_SharedTwoStageMember] = []
    for member in members:
        if (hit := _probe_two_stage_pre_cache(member, schedule, targets, force_recalculate=force_recalculate)) is not None:
            deferred_hits.append(hit)
            continue
        member.declared = capture_factor_inputs(member.factor)
        active.append(member)

    if len(active) < 2:
        return [(m.orig_idx, m.factor) for m in active]

    base_meta = {"intraday_streaming_mode": "two_stage", "chunk_sessions": chunk_sessions}
    if targets.empty:
        for member in active:
            values, stream_metrics = intraday_streaming._finalize_stream(
                member.factor, targets, None, declared=member.declared, meta=base_meta,
                remember=True, remember_market_bars=bar_bridge._remember_market_bars,
            )
            _apply_two_stage_metrics(member, values, cache_hit=False, extra_metrics=stream_metrics)
            results[member.orig_idx] = _finalize_two_stage_panel(member.factor, values)
            if snap_by_idx is not None:
                _release_factor_batch_frames((snap_by_idx[member.orig_idx],))
            del values
        return []

    states: list[_TwoStageFactorState] = []
    for member in active:
        factor = member.factor
        factor.last_slot_execution_mode = "vectorized"
        needs_hash = getattr(factor.slot, "slot_data_fingerprint", None) in (None, slot_market_db_identity(factor.slot))
        states.append(_TwoStageFactorState(
            member=member,
            input_hash=hashlib.sha256() if needs_hash else None,
            compact_parts=[],
            coverage={"raw_coverage_by_instrument": {}, "raw_coverage_by_key": {}},
            merged_cals={},
            last_attrs={"instrument_metadata": [], "calendar_hash": {}},
            daily_parts=[],
            pool_mask_fn=(bar_bridge._pool_mask if factor.use_dynamic_pool else None),
        ))

    compact_cols = intraday_streaming._COMPACT_GRID_COLS
    prev_capture = ctx._capture_grid_digest
    ctx._capture_grid_digest = any(st.input_hash is not None for st in states)
    try:
        for win_clock, as_of, win_targets, _ in intraday_streaming._chunk_windows(schedule, targets, chunk_sessions, 0):
            _process_shared_two_stage_chunk(
                ctx, states, win_clock, as_of, win_targets,
                bar_bridge=bar_bridge, intraday_streaming=intraday_streaming, compact_cols=compact_cols,
            )
            del win_clock, win_targets
    finally:
        ctx._capture_grid_digest = prev_capture
        ctx._last_read_meta = None

    for st in states:
        member = st.member
        factor = member.factor
        c_bars_all, c_grid_all = intraday_streaming._build_remembered_compact_frames(st.compact_parts, st.coverage, st.last_attrs)
        st.compact_parts.clear()
        bar_bridge._remember_market_bars(factor, c_bars_all, c_grid_all, st.merged_cals)
        daily_panel = (
            pd.concat(st.daily_parts, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
            if st.daily_parts else intraday_streaming.daily_keys_from_bar_grid(pd.DataFrame())
        )
        st.daily_parts.clear()
        daily_panel.attrs = {}
        factor.last_raw_data = daily_panel
        sha = st.input_hash.hexdigest() if st.input_hash is not None else None
        values, stream_metrics = intraday_streaming._finalize_stream(
            factor, targets,
            intraday_streaming.eval_stage2_daily_panel(factor, daily_panel, pool_mask_fn=st.pool_mask_fn),
            declared=member.declared, meta={**base_meta, "chunk_count": st.n_chunks}, input_sha256=sha,
        )
        _apply_two_stage_metrics(member, values, cache_hit=False, extra_metrics=stream_metrics)
        if member.pre_key is not None:
            member.bindings[3].save_slot_pre_read_cache(factor, member.pre_key, values, remember=True)
        results[member.orig_idx] = _finalize_two_stage_panel(factor, values)
        if snap_by_idx is not None:
            _release_factor_batch_frames((snap_by_idx[member.orig_idx],))
        del c_bars_all, c_grid_all, daily_panel, values
    return []


def batch_materialize_bar_factors(
    factors: Sequence[Any], *, batch_size: int = DEFAULT_BATCH_SIZE, max_entries: int = DEFAULT_MAX_ENTRIES,
    materialize_fn: Callable[[Any], Any] | None = None, force_recalculate: bool = False,
    on_factor_materialized: Callable[[int, Any, Any], None] | None = None,
) -> BatchMaterializationResult:
    """Materialize Bar factors in bounded same-frequency/same-pool batches (default K=10)."""
    k = _validate_non_bool_int("batch_size", batch_size, 1)
    cap = _validate_non_bool_int("max_entries", max_entries, 1)
    if materialize_fn is not None and not callable(materialize_fn):
        raise TypeError("materialize_fn must be callable or None")
    if on_factor_materialized is not None and not callable(on_factor_materialized):
        raise TypeError("on_factor_materialized must be callable or None")
    factor_list = list(factors)
    if not factor_list:
        empty_stats = {"hits": 0, "misses": 0, "bypasses": 0, "evictions": 0, "entries": 0, "batches": 0, "factors": 0}
        return BatchMaterializationResult(results=[], by_name={}, stats=empty_stats, batches=0)

    runner: Callable[[Any], Any] = (
        materialize_fn if materialize_fn is not None else (lambda f: f.get_factor_values(force_recalculate=force_recalculate))
    )
    groups: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
    isolate_replay = on_factor_materialized is not None and materialize_fn is None
    for idx, factor in enumerate(factor_list):
        gkey = ("pit_replay_solo", idx) if (isolate_replay and _should_isolate_solo_chunk(factor)) else _batch_group_key(factor, idx)
        groups.setdefault(gkey, []).append((idx, factor))

    results: list[Any] = [None] * len(factor_list)
    totals = {"hits": 0, "misses": 0, "bypasses": 0, "evictions": 0, "entries": 0, "batches": 0}

    for bucket in groups.values():
        for offset in range(0, len(bucket), k):
            chunk = bucket[offset : offset + k]
            snapshots = _snapshot_factor_batch_frames([factor for _, factor in chunk])
            snap_by_idx = {orig_idx: snap for (orig_idx, _), snap in zip(chunk, snapshots, strict=True)}
            two_stage_groups: dict[tuple[Any, ...], tuple[Any, Any, list[_SharedTwoStageMember]]] = {}
            solo_items: list[tuple[int, Any]] = []
            if materialize_fn is None and len(chunk) >= 2:
                for orig_idx, factor in chunk:
                    get_bb, get_is = getattr(factor, "_bar_bridge_module", None), getattr(factor, "_intraday_streaming_module", None)
                    if not callable(get_bb) or not callable(get_is):
                        solo_items.append((orig_idx, factor))
                        continue
                    f_bb, f_is = get_bb(), get_is()
                    classified = _classify_two_stage_member(orig_idx, factor, f_bb, f_is)
                    if classified is None:
                        solo_items.append((orig_idx, factor))
                    else:
                        g_key = (classified[0], id(f_bb), id(f_is))
                        two_stage_groups.setdefault(g_key, (f_bb, f_is, []))[2].append(classified[1])
            has_shared_two_stage = any(len(members) >= 2 for _, _, members in two_stage_groups.values())

            try:
                if isolate_replay and not has_shared_two_stage:
                    pending = list(zip(chunk, snapshots, strict=True))
                    while pending:
                        batch_done: list[tuple[int, Any, tuple[Any, dict[str, tuple[bool, Any]]]]] = []
                        shared_anchor: np.ndarray | None = None
                        with BatchSharedBarContext(batch_size=k, max_entries=cap) as ctx:
                            for (orig_idx, factor), snap in pending:
                                results[orig_idx] = runner(factor)
                                _release_factor_aux_frames(snap)
                                batch_done.append((orig_idx, factor, snap))
                                arr = _grid_backing_array(getattr(factor, "market_bar_grid", None))
                                if arr is not None:
                                    if _grid_shares_ctx_cache(arr, ctx) and (
                                        shared_anchor is None or np.shares_memory(shared_anchor, arr)
                                    ):
                                        if shared_anchor is None:
                                            shared_anchor = arr
                                    else:
                                        break
                        for orig_idx, factor, snap in batch_done:
                            try:
                                on_factor_materialized(orig_idx, factor, results[orig_idx])  # type: ignore[misc]
                            finally:
                                _release_factor_batch_frames((snap,))
                        for stat_key, stat_val in ctx.stats().items():
                            totals[stat_key] += stat_val
                        totals["batches"] += 1
                        pending = pending[len(batch_done):]
                else:
                    with BatchSharedBarContext(batch_size=k, max_entries=cap) as ctx:
                        if has_shared_two_stage:
                            deferred_hits: list[_DeferredCacheHit] = []
                            for g_bb, g_is, members in two_stage_groups.values():
                                if len(members) >= 2:
                                    solo_items.extend(_run_shared_two_stage_group(
                                        ctx, members, results, deferred_hits,
                                        force_recalculate=force_recalculate,
                                        bar_bridge=g_bb, intraday_streaming=g_is,
                                        snap_by_idx=snap_by_idx,
                                    ))
                                else:
                                    solo_items.append((members[0].orig_idx, members[0].factor))
                            for orig_idx, factor in solo_items:
                                results[orig_idx] = runner(factor)
                                _release_factor_aux_frames(snap_by_idx[orig_idx])
                            _commit_deferred_cache_hits(deferred_hits, results)
                        else:
                            for orig_idx, factor in chunk:
                                results[orig_idx] = runner(factor)
                                if materialize_fn is None:
                                    _release_factor_aux_frames(snap_by_idx[orig_idx])
                    if on_factor_materialized is not None:
                        for (orig_idx, factor), snapshot in zip(chunk, snapshots, strict=True):
                            try:
                                on_factor_materialized(orig_idx, factor, results[orig_idx])
                            finally:
                                _release_factor_batch_frames((snapshot,))
                    for stat_key, stat_val in ctx.stats().items():
                        totals[stat_key] += stat_val
                    totals["batches"] += 1
            finally:
                _release_factor_batch_frames(snapshots)

    by_name = {str(getattr(factor, "factor_name", f"factor_{idx}")): results[idx] for idx, factor in enumerate(factor_list)}
    return BatchMaterializationResult(
        results=results, by_name=by_name, stats={**totals, "factors": len(factor_list)}, batches=totals["batches"],
    )


__all__ = [
    "BatchMaterializationResult", "BatchSharedBarContext", "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_ENTRIES", "_SafeFrozenFrame", "batch_materialize_bar_factors",
    "get_active_batch_shared_bar_context",
]
