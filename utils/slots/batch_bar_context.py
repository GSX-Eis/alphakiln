"""Low-level read-only frozen Bar panel context shared across same-frequency factors."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar, Token
import copy
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
from numbers import Integral
import struct
from types import SimpleNamespace
from typing import Any
import weakref

import numpy as np
import pandas as pd

from utils.data_revision import frame_digest
from utils.market_db.identity import slot_market_db_identity
from utils.slots.causal_scope import (
    _ACTIVE_CAUSAL_PROBE_IDS,
    _canonical_json_sha256,
    _normalize_scope_date,
    _resolve_scope_calendar_hash,
    resolve_reliable_data_revision,
)
from utils.slots.frame_helpers import _clone_slot_attrs, utc_ns


def _validate_non_bool_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)

DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_ENTRIES = 2
_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_GRID_KEY_COLUMNS = ("instrument_id", "timestamp_utc", "session_id")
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


_EXACT_IMMUTABLE_TYPES: frozenset[type] = frozenset({
    type(None), str, bytes, int, float, bool, complex, Decimal,
    date, datetime, timedelta, pd.Timestamp, pd.Timedelta, type(pd.NaT), type(pd.NA),
})


def _is_immutable_val(v: Any) -> bool:
    t = type(v)
    if t in _EXACT_IMMUTABLE_TYPES:
        return True
    if isinstance(v, np.generic):
        return not isinstance(v, np.void) and not getattr(v.dtype, "hasobject", False)
    return t in (tuple, frozenset) and all(_is_immutable_val(x) for x in v)


def _has_mutable_objects(arr: np.ndarray) -> bool:
    if (arr.dtype != object and not arr.dtype.hasobject) or arr.size == 0:
        return False
    if arr.dtype == object and {type(v) for v in arr.flat} <= _EXACT_IMMUTABLE_TYPES:
        return False
    return any(not _is_immutable_val(v) for v in arr.flat)


def _freeze_buffer(buf: Any) -> None:
    if isinstance(buf, np.ndarray):
        buf.setflags(write=False)
    elif buf is not None:
        for attr in ("_ndarray", "_data", "_mask", "_codes"):
            if isinstance(inner := getattr(buf, attr, None), np.ndarray):
                inner.setflags(write=False)


def _copy_range_index(idx: pd.RangeIndex) -> pd.RangeIndex:
    # RangeIndex.copy shares its lazy array cache, including the mutable shape.
    return pd.RangeIndex(idx.start, idx.stop, idx.step, name=idx.name)


def _snapshot_arrow(data: Any) -> Any:
    # Arrow .copy() only replaces the wrapper. Its source buffers can be writable.
    import pyarrow as pa

    raw = data._pa_array
    if not (pa.types.is_string(raw.type) or pa.types.is_large_string(raw.type)):
        # take() may retain dictionary buffers owned by the producer.
        return type(data)(copy.deepcopy(raw))
    chunks = [
        pa.Array.from_buffers(
            chunk.type, len(chunk),
            [None if buf is None else pa.py_buffer(bytes(buf)) for buf in chunk.buffers()],
            offset=chunk.offset,
        )
        for chunk in raw.chunks
    ]
    return type(data)(pa.chunked_array(chunks, type=raw.type))


def _isolated_array(data: Any, *, snapshot: bool) -> Any:
    """Own buffers at freeze time and give each reader independent array metadata."""
    if isinstance(data, pd.Categorical):
        categories = _copy_frame_index(data.categories, snapshot=snapshot)
        dtype = pd.CategoricalDtype(categories=categories, ordered=data.ordered)
        codes = data._codes.copy() if snapshot else data._codes.view()
        out = pd.Categorical._simple_new(codes, dtype=dtype)
    elif isinstance(data, pd.arrays.ArrowExtensionArray):
        if isinstance(data, pd.arrays.ArrowStringArray) and not snapshot:
            return data.copy()
        return _snapshot_arrow(data)
    elif isinstance(data, pd.arrays.SparseArray):
        # SparseArray.copy() shares its mutable position index, including block offsets.
        return pd.arrays.SparseArray(
            copy.deepcopy(data.sp_values), sparse_index=copy.deepcopy(data.sp_index), dtype=data.dtype,
        )
    elif isinstance(data, pd.arrays.StringArray):
        # StringArray.__init__ normalizes missing values in place, even with copy=False.
        values = data._ndarray.copy() if snapshot else data._ndarray.view()
        out = type(data)._simple_new(values, dtype=data.dtype)
    elif isinstance(data, (np.ndarray, pd.core.arrays.BaseMaskedArray, pd.arrays.DatetimeArray,
                           pd.arrays.TimedeltaArray, pd.arrays.PeriodArray)):
        out = data.copy() if snapshot else data[:]
    else:
        out = data.copy()
    _freeze_buffer(out)
    return out


def _copy_frame_index(idx: pd.Index, *, snapshot: bool) -> pd.Index:
    if isinstance(idx, pd.RangeIndex):
        return _copy_range_index(idx)
    if isinstance(idx, pd.MultiIndex):
        return pd.MultiIndex(
            levels=[_copy_frame_index(level, snapshot=snapshot) for level in idx.levels],
            codes=[_isolated_array(code, snapshot=snapshot) for code in idx.codes],
            names=idx.names, sortorder=idx.sortorder, verify_integrity=False,
        )
    raw = idx._data
    if isinstance(raw, np.ndarray) and _has_mutable_objects(raw):
        data = copy.deepcopy(raw)
        _freeze_buffer(data)
    else:
        data = _isolated_array(raw, snapshot=snapshot)
    return type(idx)._simple_new(data, name=idx.name)


def _is_ro_buffer_chain(arr: Any, *, require_bytes: bool = False) -> bool:
    """Return True iff ndarray and every object along its .base/memoryview chain are strictly read-only."""
    if not isinstance(arr, np.ndarray):
        return False
    cur: Any = arr
    while cur is not None:
        if isinstance(cur, np.ndarray):
            if cur.flags.writeable:
                return False
            cur = cur.base
        elif isinstance(cur, memoryview):
            if not cur.readonly:
                return False
            cur = cur.obj
        elif isinstance(cur, bytes):
            return True
        else:
            return False
    return not require_bytes


def _same_ndarray_extent(a: np.ndarray, b: np.ndarray) -> bool:
    return a is b or (a.size > 0 and a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides and a.ctypes.data == b.ctypes.data)


def _unwrap_ro_view(arr: np.ndarray) -> np.ndarray:
    while isinstance(arr.base, np.ndarray) and not arr.base.flags.writeable and _same_ndarray_extent(arr, arr.base):
        arr = arr.base
    return arr


def _is_ro_extension_array(arr: Any) -> bool:
    found = False
    for attr in ("_ndarray", "_data", "_mask", "_codes"):
        if isinstance(buf := getattr(arr, attr, None), np.ndarray):
            if not _is_ro_buffer_chain(buf):
                return False
            found = True
    return found


def _lookup_verified_ro_ndarray(raw: np.ndarray, verified_ro: Mapping[int, tuple[Any, bool]]) -> np.ndarray | None:
    if raw.flags.writeable:
        return None
    cur: Any = raw
    while isinstance(cur, np.ndarray):
        if cur.flags.writeable:
            return None
        if (entry := verified_ro.get(id(cur))) is not None:
            pinned, has_mut = entry
            if pinned is cur and not has_mut and raw.dtype == cur.dtype and _is_ro_buffer_chain(cur):
                return cur if _same_ndarray_extent(raw, cur) else raw
        cur = cur.base
    return None


def _lookup_verified_ro_extension(src: Any, verified_ro: Mapping[int, tuple[Any, bool]]) -> Any | None:
    if (entry := verified_ro.get(id(src))) is not None:
        pinned, has_mut = entry
        if pinned is src and not has_mut and _is_ro_extension_array(src):
            return pinned
    if type(src) not in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray):
        return None
    inner = getattr(src, "_ndarray", None)
    if not isinstance(inner, np.ndarray) or inner.flags.writeable:
        return None
    cur: Any = inner
    while isinstance(cur, np.ndarray) and not cur.flags.writeable:
        if (entry := verified_ro.get(id(cur))) is not None:
            pinned, has_mut = entry
            if not has_mut and _is_ro_buffer_chain(cur):
                if type(pinned) is type(src) and pinned.dtype == src.dtype and getattr(pinned, "_ndarray", None) is cur:
                    return pinned if _same_ndarray_extent(inner, cur) else src
                if pinned is cur and inner.dtype == cur.dtype:
                    reused = cur if _same_ndarray_extent(inner, cur) else inner
                    return type(src)._simple_new(reused, dtype=src.dtype)
        cur = cur.base
    return None


def _freeze_column(
    series: pd.Series,
    *,
    verified_ro: Mapping[int, tuple[Any, bool]] | None = None,
) -> tuple[Any, bool]:
    """Copy a column into private read-only storage; reuse strictly read-only/verified columns zero-copy."""
    if not isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
        vals = series._values
        if isinstance(vals, np.ndarray) and not vals.flags.writeable:
            if verified_ro is not None and (hit := _lookup_verified_ro_ndarray(vals, verified_ro)) is not None:
                return hit, False
            if vals.dtype != object and not vals.dtype.hasobject and _is_ro_buffer_chain(vals, require_bytes=True):
                return _unwrap_ro_view(vals), False
        raw = series.to_numpy(copy=True)
        has_mut = _has_mutable_objects(raw)
        if has_mut:
            raw = copy.deepcopy(raw)
        raw.setflags(write=False)
        return raw, has_mut
    src = series.array
    if verified_ro is not None and (hit_ext := _lookup_verified_ro_extension(src, verified_ro)) is not None:
        return hit_ext, False
    if type(src) in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray):
        inner = getattr(src, "_ndarray", None)
        if isinstance(inner, np.ndarray) and not inner.flags.writeable and _is_ro_buffer_chain(inner, require_bytes=True):
            unwrapped = _unwrap_ro_view(inner)
            return (src if unwrapped is inner else type(src)._simple_new(unwrapped, dtype=src.dtype)), False
    arr = _isolated_array(src, snapshot=True)
    inner = getattr(arr, "_ndarray", None)
    has_mut = isinstance(inner, np.ndarray) and (inner.dtype == object or inner.dtype.hasobject) and _has_mutable_objects(inner)
    if has_mut:
        arr = copy.deepcopy(arr)
        _freeze_buffer(arr)
    return arr, has_mut


@dataclass(frozen=True)
class _SafeFrozenFrame:
    """Immutable column backing arrays + mutable-object isolation + isolated attrs."""

    columns: tuple[tuple[str, Any, bool], ...]
    index: pd.Index
    column_index: pd.Index
    attrs: dict[str, Any]

    @classmethod
    def from_dataframe(
        cls,
        frame: pd.DataFrame,
        verified_ro: Mapping[int, tuple[Any, bool]] | None = None,
    ) -> _SafeFrozenFrame:
        cols = tuple((col, *_freeze_column(frame.iloc[:, i], verified_ro=verified_ro)) for i, col in enumerate(frame.columns))
        return cls(
            columns=cols, index=_copy_frame_index(frame.index, snapshot=True),
            column_index=_copy_frame_index(frame.columns, snapshot=True),
            attrs=_clone_slot_attrs(dict(frame.attrs)),
        )

    def _build_shell(self, start: int | None = None, stop: int | None = None, *, attrs: Mapping[str, Any] | None = None) -> pd.DataFrame:
        idx = _copy_frame_index(self.index[start:stop] if start is not None else self.index, snapshot=False)
        col_map: dict[int, Any] = {}
        for i, (_, data, has_mut) in enumerate(self.columns):
            part = data[start:stop] if start is not None else data
            if has_mut:
                part = copy.deepcopy(part)
                _freeze_buffer(part)
            else:
                part = _isolated_array(part, snapshot=False)
            col_map[i] = part
        shell = pd.DataFrame(col_map, index=idx, copy=False)
        shell.columns = _copy_frame_index(self.column_index, snapshot=False)
        src = self.attrs if attrs is None else attrs
        shell.attrs = _clone_slot_attrs(dict(src)) if src else {}
        return shell

    def checkout(self) -> pd.DataFrame:
        return self._build_shell()

    def slice_checkout(self, start: int, stop: int, *, attrs: Mapping[str, Any] | None = None) -> pd.DataFrame:
        return self._build_shell(start, stop, attrs=attrs)


_FrozenFrame = _SafeFrozenFrame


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


def _ro_expected_grid_buffers(expected: Any) -> tuple[tuple[Any, Any], ...] | None:
    if not isinstance(expected, pd.DataFrame) or not expected.columns.is_unique or not set(_GRID_KEY_COLUMNS) <= set(expected.columns):
        return None
    sigs: list[tuple[Any, Any]] = []
    for col in _GRID_KEY_COLUMNS:
        series = expected[col]
        vals = series._values
        buf = getattr(vals, "_ndarray", vals) if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) else vals
        if not _is_ro_buffer_chain(buf):
            return None
        sigs.append((_unwrap_ro_view(buf), series.dtype))
    return tuple(sigs)


def _hash_expected_grid_cached(
    expected: Any,
    cache: Mapping[int, tuple[pd.DataFrame, tuple[tuple[Any, Any], ...], tuple[str, tuple[str, ...]]]] | None,
) -> tuple[str, tuple[str, ...]] | None:
    """Lookup precomputed digest for context-owned frozen chunk clocks; always hash external grids fresh."""
    if cache is not None and isinstance(expected, pd.DataFrame):
        entry = cache.get(id(expected))
        if (
            entry is not None
            and entry[0] is expected
            and (sigs := _ro_expected_grid_buffers(expected)) is not None
            and all(a[0] is b[0] and a[1] == b[1] for a, b in zip(sigs, entry[1]))
        ):
            return entry[2]
    return _hash_expected_grid(expected)


def _opt_str(value: Any) -> Any:
    return None if value is None else (value if isinstance(value, str) else _INVALID)


def _resolve_bar_feed_revision(factor: Any, slot: Any) -> tuple[Any, Any, Any] | None:
    """Resolve reliable revision for the actual BarFeed source, ignoring unrelated factor DB handles."""
    return resolve_reliable_data_revision(SimpleNamespace(source_revision=getattr(factor, "source_revision", None)), slot)


def _build_shared_bar_key(
    factor: Any,
    *,
    expected: Any,
    as_of: Any,
    adjust_signal: bool,
    expected_hash_cache: Mapping[int, tuple[pd.DataFrame, tuple[tuple[Any, Any], ...], tuple[str, tuple[str, ...]]]] | None = None,
) -> tuple[str, tuple[Any, ...]] | None:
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
        if (grid_info := _hash_expected_grid_cached(eff_expected, expected_hash_cache)) is None:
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
        grid_digest = _frame_digest_no_attrs(grid) if self._capture_grid_digest else None
        try:
            frozen = _FrozenBarEntry(
                bars=_SafeFrozenFrame.from_dataframe(bars), grid=_SafeFrozenFrame.from_dataframe(grid),
                calendars=dict(calendars), pinned_refs=pinned_refs,
                grid_digest_no_attrs=grid_digest,
            )
        except (TypeError, ValueError):
            self._bypasses += 1
            return bars, grid, calendars
        self._misses += 1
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
