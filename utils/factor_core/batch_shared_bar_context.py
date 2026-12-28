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
_GRID_KEY_COLUMNS = ("instrument_id", "timestamp_utc", "session_id")
_BATCH_RELEASE_ATTRS = ("market_bars", "market_bar_grid", "last_raw_data")
_INVALID = object()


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
        if self._should_bypass(factor, execution=execution) or (
            key_info := _build_shared_bar_key(factor, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        ) is None:
            self._bypasses += 1
            return loader(factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        cache_key, pinned_refs = key_info
        if (entry := self._cache.get(cache_key)) is not None:
            self._cache.move_to_end(cache_key)
            self._hits += 1
            return entry.checkout()

        bars, grid, calendars = loader(factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        if not bars.columns.is_unique or not grid.columns.is_unique:
            self._bypasses += 1
            return bars, grid, calendars
        self._misses += 1
        frozen = _FrozenBarEntry(
            bars=_FrozenFrame.from_dataframe(bars), grid=_FrozenFrame.from_dataframe(grid),
            calendars=dict(calendars), pinned_refs=pinned_refs,
        )
        self._cache[cache_key] = frozen
        self._cache.move_to_end(cache_key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
            self._evictions += 1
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
    for bucket in groups.values():
        for offset in range(0, len(bucket), k):
            chunk = bucket[offset : offset + k]
            snapshots = _snapshot_factor_batch_frames([factor for _, factor in chunk])
            try:
                with BatchSharedBarContext(batch_size=k, max_entries=cap) as ctx:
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
