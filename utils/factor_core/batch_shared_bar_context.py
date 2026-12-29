"""Read-only shared Bar panel context and K-factor batch materialization scheduler."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import struct
from types import SimpleNamespace
from typing import Any
import weakref

import numpy as np
import pandas as pd

from utils.data_revision import frame_digest
from utils.factor_core.slot_execution_mode import (
    _ACTIVE_CAUSAL_PROBE_IDS,
    _canonical_json_sha256,
    _normalize_scope_date,
    _resolve_scope_calendar_hash,
    _validate_non_bool_int,
    resolve_reliable_data_revision,
)
from utils.factor_core.slot_replay import _clone_slot_attrs, utc_ns
from utils.market_db.identity import slot_market_db_identity

DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_ENTRIES = 2
_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_GRID_KEY_COLUMNS = ("instrument_id", "timestamp_utc", "session_id")
_TWO_STAGE_REASONS = frozenset({"dynamic_pit_intraday_two_stage", "intraday_two_stage"})
_BATCH_RELEASE_ATTRS = ("market_bars", "market_bar_grid", "last_raw_data")
_INVALID = object()


def _frame_digest_no_attrs(frame: pd.DataFrame) -> str:
    """Hash frame body without attrs, matching intraday_streaming._run_window_stream."""
    saved = frame.attrs
    frame.attrs = {}
    try:
        return frame_digest(frame)
    finally:
        frame.attrs = saved


class _ContextScope:
    __slots__ = ("ctx", "parent", "active")

    def __init__(self, ctx: BatchSharedBarContext, parent: _ContextScope | None) -> None:
        self.ctx = ctx
        self.parent = parent
        self.active = True


_ACTIVE_BATCH_SHARED_BAR_SCOPE: ContextVar[_ContextScope | None] = ContextVar(
    "_active_batch_shared_bar_scope", default=None,
)


def get_active_batch_shared_bar_context() -> BatchSharedBarContext | None:
    """Return the innermost still-active BatchSharedBarContext for this execution context."""
    scope = _ACTIVE_BATCH_SHARED_BAR_SCOPE.get()
    while scope is not None and not scope.active:
        scope = scope.parent
    return scope.ctx if scope is not None else None


def _freeze_column(series: pd.Series) -> Any:
    """Copy a column into private storage and freeze all underlying NumPy buffers."""
    if not isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
        raw = series.to_numpy(copy=True)
        raw.setflags(write=False)
        return raw
    arr = series.array.copy()
    for attr in ("_ndarray", "_data", "_mask", "_codes"):
        if isinstance(buf := getattr(arr, attr, None), np.ndarray):
            buf.setflags(write=False)
    return arr


@dataclass(frozen=True)
class _FrozenFrame:
    """Immutable column backing arrays + isolated attrs for shallow-shell checkout."""

    columns: tuple[tuple[str, Any], ...]
    index: pd.Index
    attrs: dict[str, Any]

    @classmethod
    def from_dataframe(cls, frame: pd.DataFrame) -> _FrozenFrame:
        cols = tuple((col, _freeze_column(frame.iloc[:, idx])) for idx, col in enumerate(frame.columns))
        idx = frame.index.copy()
        if isinstance(idx_values := getattr(idx, "_values", None), np.ndarray):
            idx_values.setflags(write=False)
        return cls(columns=cols, index=idx, attrs=_clone_slot_attrs(dict(frame.attrs)))

    def checkout(self) -> pd.DataFrame:
        idx = self.index.copy(deep=False)
        shell = pd.DataFrame(dict(self.columns), index=idx, copy=False) if self.columns else pd.DataFrame(index=idx)
        shell.attrs = _clone_slot_attrs(self.attrs)
        return shell


@dataclass(frozen=True)
class _FrozenBarEntry:
    """Cached frozen (bars, grid, calendars) tuple with optional pinned source references."""

    bars: _FrozenFrame
    grid: _FrozenFrame
    calendars: dict[str, Any]
    pinned_refs: tuple[Any, ...]
    grid_digest_no_attrs: str | None = None

    def checkout(self) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        return self.bars.checkout(), self.grid.checkout(), dict(self.calendars)


def _is_utc_tz(tz: Any) -> bool:
    return tz is not None and (tz == timezone.utc or str(tz) in ("UTC", "Etc/UTC"))


def _normalize_as_of_key(as_of: Any) -> Any:
    if as_of is None:
        return None
    if not isinstance(as_of, (pd.Timestamp, datetime)):
        return _INVALID
    try:
        ts = pd.Timestamp(as_of)
    except (TypeError, ValueError, OverflowError):
        return _INVALID
    if pd.isna(ts) or not _is_utc_tz(ts.tzinfo):
        return _INVALID
    return int(ts.as_unit("ns").value)


def _hash_expected_grid(expected: pd.DataFrame) -> tuple[str, tuple[str, ...]] | None:
    if not isinstance(expected, pd.DataFrame) or not expected.columns.is_unique or not set(_GRID_KEY_COLUMNS) <= set(expected.columns):
        return None
    ts_col = expected["timestamp_utc"]
    if not isinstance(ts_col.dtype, pd.DatetimeTZDtype) or not _is_utc_tz(ts_col.dtype.tz):
        return None
    try:
        ts_ns = utc_ns(ts_col)
    except (TypeError, ValueError, OverflowError):
        return None
    if (ts_ns == int(pd.NaT.value)).any():
        return None
    hasher = hashlib.sha256(b"expected_grid_v1" + struct.pack("!Q", len(expected)))
    hasher.update(np.ascontiguousarray(ts_ns, dtype=np.int64).tobytes())
    for col in ("instrument_id", "session_id"):
        series = expected[col]
        if series.isna().any():
            return None
        codes, uniques = pd.factorize(series, sort=False, use_na_sentinel=True)
        hasher.update(struct.pack("!Q", len(uniques)))
        for item in uniques:
            if not isinstance(item, str):
                return None
            raw = item.encode("utf-8")
            hasher.update(struct.pack("!Q", len(raw)) + raw)
        hasher.update(np.ascontiguousarray(codes, dtype=np.int64).tobytes())
    return hasher.hexdigest(), tuple(str(x) for x in pd.unique(expected["instrument_id"]))


def _opt_str(value: Any) -> Any:
    return None if value is None else (value if isinstance(value, str) else _INVALID)


def _resolve_bar_feed_revision(factor: Any, slot: Any) -> tuple[Any, Any, Any] | None:
    """Resolve reliable revision for the actual BarFeed source, ignoring unrelated factor DB handles."""
    return resolve_reliable_data_revision(SimpleNamespace(source_revision=getattr(factor, "source_revision", None)), slot)


def _build_shared_bar_key(factor: Any, *, expected: Any, as_of: Any, adjust_signal: bool) -> tuple[str, tuple[Any, ...]] | None:
    """Construct a fail-closed cache key for _read_slot_bars; return None if unverifiable."""
    active_window = getattr(factor, "_slot_input_window", None)
    if expected is None and active_window is not None:
        if not isinstance(active_window, tuple) or len(active_window) != 2:
            return None
        eff_expected, eff_as_of = active_window
    else:
        eff_expected, eff_as_of = expected, as_of

    slot = getattr(factor, "slot", None)
    bar_feed, slot_id = getattr(slot, "bar_feed", None), getattr(slot, "slot_id", None)
    if slot is None or bar_feed is None or not isinstance(slot_id, str) or not slot_id.strip():
        return None

    opt_strs = {
        "slot_config_hash": _opt_str(getattr(slot, "slot_config_hash", None)),
        "adjustment_policy": _opt_str(getattr(slot, "adjustment_policy", None)),
        "provider_kind": _opt_str(getattr(slot, "provider_kind", None)),
        "data_version": _opt_str(getattr(factor, "data_version", None)),
        "feed_adjustment": _opt_str(getattr(bar_feed, "adjustment", None)),
        "bucket_strategy": _opt_str(getattr(bar_feed, "bucket_strategy", None)),
        "feed_root": _opt_str(getattr(bar_feed, "root", None)),
    }
    freq_canonical = getattr(getattr(getattr(factor, "_frequency_route", None), "frequency", None), "canonical", None)
    session_view = getattr(factor, "session_view", None)
    calendar_hash = _resolve_scope_calendar_hash(factor, slot)
    rev_parts = _resolve_bar_feed_revision(factor, slot)
    as_of_key = _normalize_as_of_key(eff_as_of)
    if (
        _INVALID in opt_strs.values() or not isinstance(freq_canonical, str) or not freq_canonical.strip()
        or session_view not in ("ETH", "RTH") or not isinstance(calendar_hash, str) or not calendar_hash.strip()
        or rev_parts is None or as_of_key is _INVALID
    ):
        return None

    universe, all_stocks = getattr(slot, "universe", None), getattr(factor, "all_stocks", None)
    meta_scope: list[str] | None = None
    if eff_expected is not None:
        if (grid_info := _hash_expected_grid(eff_expected)) is None:
            return None
        grid_digest, expected_insts = grid_info
        if getattr(universe, "instrument_metadata", None) is not None:
            if all_stocks is None:
                meta_scope = []
            elif isinstance(all_stocks, (list, tuple, set, frozenset)):
                meta_scope = sorted(i for i in expected_insts if i in set(all_stocks))
            else:
                return None
    else:
        start_date = _normalize_scope_date(getattr(factor, "start_date", None))
        end_date = _normalize_scope_date(getattr(factor, "end_date", None))
        if start_date is None or end_date is None or not isinstance(all_stocks, (list, tuple)):
            return None
        ordered_stocks = list(dict.fromkeys(all_stocks))
        if any(not isinstance(s, str) or not s for s in ordered_stocks):
            return None
        grid_digest = _canonical_json_sha256(["implicit_grid_v1", start_date, end_date, ordered_stocks])

    feed_meta = getattr(bar_feed, "metadata", None)
    if feed_meta is not None and not isinstance(feed_meta, pd.DataFrame):
        return None
    has_read_factor_panel = callable(getattr(bar_feed, "read_factor_panel", None))
    pinned_refs: tuple[Any, ...] = (bar_feed, universe)
    try:
        feed_meta_digest = frame_digest(feed_meta) if isinstance(feed_meta, pd.DataFrame) else None
        payload = {
            **opt_strs, "v": 1, "slot_id": slot_id,
            "feed_type": f"{type(bar_feed).__module__}.{type(bar_feed).__qualname__}",
            "uses_factor_adjusted_pricing": bool(getattr(slot, "uses_factor_adjusted_pricing", False)),
            "has_read_factor_panel": has_read_factor_panel,
            "universe_type": f"{type(universe).__module__}.{type(universe).__qualname__}" if universe is not None else None,
            "feed_instance_id": id(bar_feed),
            "universe_instance_id": id(universe) if universe is not None else None,
            "feed_metadata_digest": feed_meta_digest, "market_db_identity": slot_market_db_identity(slot),
            "data_revision": _canonical_json_sha256(list(rev_parts)), "calendar_hash": calendar_hash,
            "frequency": freq_canonical, "session_view": session_view, "adjust_signal": bool(adjust_signal),
            "pit_enabled": bool(getattr(factor, "pit_enabled", False)) if has_read_factor_panel else None,
            "pit_factor_column": str(getattr(factor, "pit_factor_column", "factor")) if has_read_factor_panel else None,
            "as_of_utc_ns": as_of_key, "grid_digest": grid_digest, "metadata_scope": meta_scope,
        }
        return _canonical_json_sha256(payload), pinned_refs
    except (TypeError, ValueError):
        return None


class BatchSharedBarContext:
    """Context manager sharing frozen read-only Bar panels across K same-frequency factors."""

    def __init__(self, *, batch_size: int = DEFAULT_BATCH_SIZE, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self._batch_size = _validate_non_bool_int("batch_size", batch_size, 1)
        self._max_entries = _validate_non_bool_int("max_entries", max_entries, 1)
        self._cache: OrderedDict[str, _FrozenBarEntry] = OrderedDict()
        self._frames: list[tuple[_ContextScope, Token[_ContextScope | None]]] = []
        self._hits = self._misses = self._bypasses = self._evictions = 0
        self._capture_grid_digest: bool = False
        self._last_read_meta: tuple[str, str | None] | None = None

    @property
    def batch_size(self) -> int: return self._batch_size
    @property
    def max_entries(self) -> int: return self._max_entries
    @property
    def hits(self) -> int: return self._hits
    @property
    def misses(self) -> int: return self._misses
    @property
    def bypasses(self) -> int: return self._bypasses
    @property
    def evictions(self) -> int: return self._evictions
    @property
    def entries(self) -> int: return len(self._cache)

    def stats(self) -> dict[str, int]:
        return {"hits": self._hits, "misses": self._misses, "bypasses": self._bypasses, "evictions": self._evictions, "entries": len(self._cache)}

    def clear(self) -> None: self._cache.clear()
    def record_bypass(self) -> None: self._bypasses += 1

    def __enter__(self) -> BatchSharedBarContext:
        scope = _ContextScope(self, _ACTIVE_BATCH_SHARED_BAR_SCOPE.get())
        self._frames.append((scope, _ACTIVE_BATCH_SHARED_BAR_SCOPE.set(scope)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._frames:
                scope, token = self._frames.pop()
                scope.active = False
                _ACTIVE_BATCH_SHARED_BAR_SCOPE.reset(token)
        finally:
            if not self._frames:
                self.clear()

    def _should_bypass(self, factor: Any, *, execution: bool) -> bool:
        return bool(
            not self._frames or execution or id(factor) in _ACTIVE_CAUSAL_PROBE_IDS.get()
            or getattr(factor, "_prefetched_slot_bar_reader", None) is not None
            or getattr(factor, "_slot_slice_probe", None) is not None
            or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
        )

    def read_or_load(
        self, factor: Any, *, loader: Callable[..., tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]],
        execution: bool = False, expected: Any = None, as_of: Any = None, adjust_signal: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Return an isolated shallow-shell (bars, grid, calendars) or bypass fail-closed."""
        self._last_read_meta = None
        if self._should_bypass(factor, execution=execution) or (
            key_info := _build_shared_bar_key(factor, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        ) is None:
            self._bypasses += 1
            return loader(factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        cache_key, pinned_refs = key_info
        if (entry := self._cache.get(cache_key)) is not None:
            self._cache.move_to_end(cache_key)
            self._hits += 1
            self._last_read_meta = (cache_key, entry.grid_digest_no_attrs)
            return entry.checkout()

        bars, grid, calendars = loader(factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        if not bars.columns.is_unique or not grid.columns.is_unique:
            self._bypasses += 1
            return bars, grid, calendars
        self._misses += 1
        grid_digest = _frame_digest_no_attrs(grid) if self._capture_grid_digest else None
        frozen = _FrozenBarEntry(
            bars=_FrozenFrame.from_dataframe(bars), grid=_FrozenFrame.from_dataframe(grid),
            calendars=dict(calendars), pinned_refs=pinned_refs,
            grid_digest_no_attrs=grid_digest,
        )
        self._cache[cache_key] = frozen
        self._cache.move_to_end(cache_key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
            self._evictions += 1
        self._last_read_meta = (cache_key, grid_digest)
        return frozen.checkout()


@dataclass(frozen=True)
class BatchMaterializationResult:
    """Ordered outputs and aggregated read-sharing statistics from batch materialization."""

    results: list[Any]
    by_name: dict[str, Any]
    stats: dict[str, int]
    batches: int


def _batch_group_key(factor: Any, index: int) -> tuple[Any, ...]:
    """Group factors that share the same underlying Slot bar read."""
    slot, route = getattr(factor, "slot", None), getattr(factor, "_frequency_route", None)
    freq, all_stocks = getattr(route, "frequency", None), getattr(factor, "all_stocks", None)
    if (
        slot is None or route is None or not getattr(route, "bar_grid", False)
        or freq is None or not isinstance(all_stocks, (list, tuple)) or any(not isinstance(s, str) for s in all_stocks)
        or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
    ):
        return ("ungrouped", index)

    start_date = _normalize_scope_date(getattr(factor, "start_date", None))
    end_date = _normalize_scope_date(getattr(factor, "end_date", None))
    calendar_hash = _resolve_scope_calendar_hash(factor, slot)
    if start_date is None or end_date is None or calendar_hash is None:
        return ("ungrouped", index)

    source_token = ("feed", id(getattr(slot, "bar_feed", None)), id(getattr(slot, "universe", None)))

    return (
        "bar_group", getattr(slot, "slot_id", None), getattr(slot, "slot_config_hash", None),
        getattr(slot, "adjustment_policy", None), source_token, freq.canonical,
        getattr(factor, "session_view", None), getattr(factor, "data_version", None),
        start_date, end_date, calendar_hash, tuple(sorted(set(all_stocks))),
    )


def _snapshot_factor_batch_frames(factors: Sequence[Any]) -> list[tuple[Any, dict[str, tuple[bool, Any]]]]:
    """Capture pre-batch frame identities (via weakref when supported) without pinning replaced objects."""
    snapshots: list[tuple[Any, dict[str, tuple[bool, Any]]]] = []
    for factor in factors:
        fdict = getattr(factor, "__dict__", None)
        saved: dict[str, tuple[bool, Any]] = {}
        if isinstance(fdict, dict):
            for attr in _BATCH_RELEASE_ATTRS:
                val = fdict.get(attr)
                if val is not None:
                    try:
                        saved[attr] = (True, weakref.ref(val))
                    except TypeError:
                        saved[attr] = (False, val)
        snapshots.append((factor, saved))
    return snapshots


def _release_factor_batch_frames(snapshots: Sequence[tuple[Any, dict[str, tuple[bool, Any]]]]) -> None:
    """Release only panel references newly written during this batch, preserving pre-existing state."""
    for factor, saved in snapshots:
        fdict = getattr(factor, "__dict__", None)
        if not isinstance(fdict, dict):
            continue
        for attr in _BATCH_RELEASE_ATTRS:
            current = fdict.get(attr)
            if current is None:
                continue
            prev = saved.get(attr)
            if prev is not None:
                is_weak, ref = prev
                if (ref() if is_weak else ref) is current:
                    continue
            fdict[attr] = None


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


def _reduce_frozen_session(
    factor: Any, sess: _FrozenFrame, pool_mask_fn: Callable[..., Any] | None, intraday_streaming: Any,
) -> pd.DataFrame:
    """Run Stage-1 reducer on a read-only session frame, preserving writeable=False after pool masking."""
    sub = sess.checkout()
    mask_in = pool_mask_fn is not None and getattr(factor, "dynamic_pool_mode", "factor") != "factor"
    if not mask_in:
        return intraday_streaming.reduce_stage1_bar_grid(factor, sub, pool_mask_fn=pool_mask_fn, per_session=False)
    from utils.contracts.factor_bridge import mask_bar_grid_out_of_pool

    pm = pool_mask_fn(factor, sub)
    dk = intraday_streaming.daily_keys_from_bar_grid(sub)
    dp = pool_mask_fn(factor, dk) if (pm is not None and not dk.empty) else None
    if sub.empty or (pm is not None and not pm.any()):
        if dp is not None and not dk.empty:
            dk = dk.copy()
            dk.loc[~np.asarray(dp, dtype=bool), "observed"] = False
        return dk
    if pm is not None:
        masked = mask_bar_grid_out_of_pool(sub, pm)
        calc = _FrozenFrame.from_dataframe(masked).checkout() if masked is not sub else sub
    else:
        calc = sub
    return intraday_streaming.normalize_stage1_reduced_frame(factor.reduce_intraday_session(calc), sub, daily_pool_mask=dp)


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
    chunk_session_slices: dict[str, tuple[_FrozenFrame, ...]] = {}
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

                if c_grid.empty:
                    st.daily_parts.append(intraday_streaming.daily_keys_from_bar_grid(c_grid))
                else:
                    cache_key = read_meta[0] if read_meta is not None else None
                    sess_frames = chunk_session_slices.get(cache_key) if cache_key is not None else None
                    if sess_frames is None:
                        sess_frames = tuple(
                            _FrozenFrame.from_dataframe(c_grid.iloc[pos])
                            for _, pos in c_grid.groupby("session_id", sort=False).indices.items()
                        )
                        if cache_key is not None:
                            chunk_session_slices[cache_key] = sess_frames
                    reduced_parts = [
                        _reduce_frozen_session(st.member.factor, sess, st.pool_mask_fn, intraday_streaming)
                        for sess in sess_frames
                    ]
                    st.daily_parts.append(pd.concat(reduced_parts, ignore_index=True))
            finally:
                del c_bars, c_grid
    finally:
        chunk_session_slices.clear()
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
    return []


def batch_materialize_bar_factors(
    factors: Sequence[Any], *, batch_size: int = DEFAULT_BATCH_SIZE, max_entries: int = DEFAULT_MAX_ENTRIES,
    materialize_fn: Callable[[Any], Any] | None = None, force_recalculate: bool = False,
) -> BatchMaterializationResult:
    """Materialize Bar factors in bounded same-frequency/same-pool batches (default K=10)."""
    k = _validate_non_bool_int("batch_size", batch_size, 1)
    cap = _validate_non_bool_int("max_entries", max_entries, 1)
    if materialize_fn is not None and not callable(materialize_fn):
        raise TypeError("materialize_fn must be callable or None")
    factor_list = list(factors)
    if not factor_list:
        empty_stats = {"hits": 0, "misses": 0, "bypasses": 0, "evictions": 0, "entries": 0, "batches": 0, "factors": 0}
        return BatchMaterializationResult(results=[], by_name={}, stats=empty_stats, batches=0)

    runner: Callable[[Any], Any] = (
        materialize_fn if materialize_fn is not None else (lambda f: f.get_factor_values(force_recalculate=force_recalculate))
    )
    groups: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
    for idx, factor in enumerate(factor_list):
        groups.setdefault(_batch_group_key(factor, idx), []).append((idx, factor))

    results: list[Any] = [None] * len(factor_list)
    totals = {"hits": 0, "misses": 0, "bypasses": 0, "evictions": 0, "entries": 0, "batches": 0}
    bar_bridge = intraday_streaming = None
    if materialize_fn is None:
        from utils.factor_core import bar_bridge as _bar_bridge, intraday_streaming as _intraday_streaming

        bar_bridge, intraday_streaming = _bar_bridge, _intraday_streaming

    for bucket in groups.values():
        for offset in range(0, len(bucket), k):
            chunk = bucket[offset : offset + k]
            snapshots = _snapshot_factor_batch_frames([factor for _, factor in chunk])
            try:
                with BatchSharedBarContext(batch_size=k, max_entries=cap) as ctx:
                    if materialize_fn is None and len(chunk) >= 2:
                        two_stage_groups: dict[tuple[Any, ...], list[_SharedTwoStageMember]] = {}
                        solo_items: list[tuple[int, Any]] = []
                        deferred_hits: list[_DeferredCacheHit] = []
                        for orig_idx, factor in chunk:
                            classified = _classify_two_stage_member(orig_idx, factor, bar_bridge, intraday_streaming)
                            if classified is None:
                                solo_items.append((orig_idx, factor))
                            else:
                                two_stage_groups.setdefault(classified[0], []).append(classified[1])
                        for members in two_stage_groups.values():
                            if len(members) >= 2:
                                solo_items.extend(_run_shared_two_stage_group(
                                    ctx, members, results, deferred_hits,
                                    force_recalculate=force_recalculate,
                                    bar_bridge=bar_bridge, intraday_streaming=intraday_streaming,
                                ))
                            else:
                                solo_items.append((members[0].orig_idx, members[0].factor))
                        for orig_idx, factor in solo_items:
                            results[orig_idx] = runner(factor)
                        _commit_deferred_cache_hits(deferred_hits, results)
                    else:
                        for orig_idx, factor in chunk:
                            results[orig_idx] = runner(factor)
            finally:
                _release_factor_batch_frames(snapshots)
            for stat_key, stat_val in ctx.stats().items():
                totals[stat_key] += stat_val
            totals["batches"] += 1

    by_name = {str(getattr(factor, "factor_name", f"factor_{idx}")): results[idx] for idx, factor in enumerate(factor_list)}
    return BatchMaterializationResult(
        results=results, by_name=by_name, stats={**totals, "factors": len(factor_list)}, batches=totals["batches"],
    )


__all__ = [
    "BatchMaterializationResult", "BatchSharedBarContext", "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_ENTRIES", "batch_materialize_bar_factors", "get_active_batch_shared_bar_context",
]
