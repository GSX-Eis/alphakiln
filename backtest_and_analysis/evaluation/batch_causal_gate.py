"""Read-only shared cold causal gate context and batch verification entry point."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
import hashlib
import struct
import sys
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from utils.factor_base import FactorBase
from utils.slots import batch_bar_context as _bbc_mod
from utils.slots.batch_bar_context import (
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_ENTRIES, _FrozenBarEntry, _SafeFrozenFrame,
    _batch_group_key, _build_shared_bar_key,
    _is_ro_buffer_chain, _lookup_verified_ro_ndarray, _ro_expected_grid_buffers,
    _same_ndarray_extent, _unwrap_ro_view, _validate_non_bool_int,
)
from utils.slots.causal_scope import _resolve_scope_calendar_hash
from utils.slots.frame_helpers import _clone_slot_attrs
from utils.slots.intraday_tensor_stage1 import _CachedTensorBase

DEFAULT_MAX_META_ENTRIES = 16
DEFAULT_MAX_META_CACHE_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_PROBE_ENTRIES = 16
DEFAULT_MAX_PROBE_CACHE_BYTES = 128 * 1024 * 1024
_POOL_MASK_LUT_MAX_CELLS = 4_000_000


def _ro_1d_view(arr: np.ndarray) -> np.ndarray:
    """Return an independent read-only view sharing the immutable backing buffer (isolates .shape)."""
    view = arr.view()
    view.setflags(write=False)
    return view


def _ts_key(ts: Any) -> tuple[int, str] | None:
    if ts is None: return None
    t = pd.Timestamp(ts)
    return (int(t.as_unit("ns").value), str(t.tz))


def _scale_map_digest(scale_map: Mapping[Any, float] | float | None) -> str:
    """Exact binary64 SHA-256 digest for per-symbol scale_map or uniform scale."""
    if scale_map is None: return "raw"
    if isinstance(scale_map, (int, float)): return hashlib.sha256(b"scale_uniform_v1" + struct.pack("!d", float(scale_map))).hexdigest()
    hasher = hashlib.sha256(b"scale_map_v1" + struct.pack("!Q", len(scale_map)))
    for sym, val in sorted(scale_map.items(), key=lambda kv: (type(kv[0]).__qualname__, str(kv[0]))):
        tk = f"{type(sym).__qualname__}:{sym}".encode("utf-8")
        hasher.update(struct.pack("!Q", len(tk)) + tk + struct.pack("!d", float(val)))
    return hasher.hexdigest()


def _str_set_digest(items: Any) -> str | None:
    if items is None: return "all"
    return None if (raw := _canonical_str_set_bytes(items)) is None else hashlib.sha256(b"str_set_v1" + raw).hexdigest()


def _bool_mask_digest(mask: pd.Series | np.ndarray) -> str:
    arr = np.ascontiguousarray(mask.to_numpy(dtype=bool, na_value=False) if isinstance(mask, pd.Series) else np.asarray(mask, dtype=bool))
    return hashlib.sha256(b"bool_mask_v1" + struct.pack("!Q", len(arr)) + np.packbits(arr).tobytes()).hexdigest()


def _root_ndarray_backing(arr: np.ndarray) -> tuple[np.ndarray, Any, int]:
    """Follow alternating ndarray and memoryview links to the retained allocation."""
    root = arr
    owner: Any = arr
    while isinstance(owner, (np.ndarray, memoryview)):
        if isinstance(owner, memoryview):
            owner = owner.obj
        else:
            root = owner
            if root.base is None and root.flags.owndata:
                return root, root, int(root.nbytes)
            owner = root.base
    if isinstance(owner, (bytes, bytearray)):
        return root, owner, len(owner)
    raise ValueError("Unknown probe buffer owner")


def _retained_object_bytes(value: Any, seen_ids: set[int]) -> int:
    """Charge immutable container members once, including shared index labels."""
    if value is None or id(value) in seen_ids:
        return 0
    seen_ids.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, (tuple, frozenset)):
        size += sum(_retained_object_bytes(item, seen_ids) for item in value)
    return size


def _column_backing_bytes(data: Any, has_mut: bool, seen_ids: set[int]) -> int:
    if isinstance(data, np.ndarray):
        root_arr, root_obj, root_nbytes = _root_ndarray_backing(data)
        if (bid := id(root_obj)) in seen_ids: return 0
        seen_ids.add(bid)
        total = root_nbytes
        if root_arr.dtype == object:
            if has_mut:
                total += sum(_estimate_meta_bytes(x) for x in root_arr.flat)
            else:
                total += sum(_retained_object_bytes(x, seen_ids) for x in root_arr.flat)
        return total
    if isinstance(data, pd.Categorical):
        return _column_backing_bytes(data._codes, False, seen_ids) + _index_backing_bytes(data.categories, {}, seen_ids)
    if isinstance(data, pd.core.arrays.BaseMaskedArray):
        return _column_backing_bytes(data._data, False, seen_ids) + _column_backing_bytes(data._mask, False, seen_ids)
    if isinstance(inner := getattr(data, "_ndarray", None), np.ndarray):
        return _column_backing_bytes(inner, has_mut, seen_ids)
    if isinstance(data, pd.arrays.ArrowExtensionArray):
        return data._pa_array.get_total_buffer_size()
    raise TypeError("Unknown probe extension storage")


def _index_backing_bytes(idx: pd.Index, shared_ro: Mapping[int, tuple[Any, bool]], seen_ids: set[int]) -> int:
    if isinstance(idx, pd.RangeIndex): return int(idx.memory_usage(deep=False))
    if isinstance(idx, pd.MultiIndex):
        return sum(_index_backing_bytes(lvl, shared_ro, seen_ids) for lvl in idx.levels) + sum(_column_backing_bytes(c, False, seen_ids) for c in idx.codes)
    if isinstance(idx, pd.CategoricalIndex): return _column_backing_bytes(idx._data, False, seen_ids)
    if (iid := id(idx)) in seen_ids: return 0
    seen_ids.add(iid)
    # Pandas deep object accounting requests a writable buffer. Count objects below.
    base_mem = int(idx.memory_usage(deep=False))
    if (raw := getattr(idx, "_data", None)) is None: return base_mem
    inner = getattr(raw, "_ndarray", raw)
    if shared_ro and (id(raw) in shared_ro or id(inner) in shared_ro or (isinstance(inner, np.ndarray) and _lookup_verified_ro_ndarray(inner, shared_ro) is not None)):
        return base_mem
    return max(base_mem, _column_backing_bytes(raw, False, seen_ids))


def _frozen_incremental_bytes(frozen: _SafeFrozenFrame, shared_ro: Mapping[int, tuple[Any, bool]], seen_ids: set[int]) -> int:
    """Count only newly allocated non-shared root backing storage, index, and attrs for probe byte budgeting."""
    total = 128 + _index_backing_bytes(frozen.index, shared_ro, seen_ids) + (_estimate_meta_bytes(frozen.attrs) if frozen.attrs else 0)
    total += _index_backing_bytes(frozen.column_index, {}, seen_ids)
    for _, data, has_mut in frozen.columns:
        inner = getattr(data, "_ndarray", data)
        if not has_mut and (id(data) in shared_ro or id(inner) in shared_ro or (isinstance(inner, np.ndarray) and _lookup_verified_ro_ndarray(inner, shared_ro) is not None)):
            continue
        total += _column_backing_bytes(data, has_mut, seen_ids)
    return total


def _timestamp_seq_digest(seq: Sequence[pd.Timestamp]) -> str:
    """Fixed-length exact SHA-256 digest for an ordered Timestamp sequence (avoids retaining huge keys)."""
    idx = pd.DatetimeIndex(seq)
    tz_bytes = str(idx.tz).encode("utf-8")
    hasher = hashlib.sha256(b"ts_seq_v1" + struct.pack("!QQ", len(idx), len(tz_bytes)) + tz_bytes)
    hasher.update(np.ascontiguousarray(idx.as_unit("ns").asi8, dtype=np.int64).tobytes())
    return hasher.hexdigest()


def _estimate_meta_bytes(obj: Any) -> int:
    """Fast shallow byte estimate for bounded metadata cache accounting."""
    if obj is None: return 16
    if isinstance(obj, np.ndarray): return int(obj.nbytes)
    if isinstance(obj, _SafeFrozenFrame):
        return 64 + sum(int(arr.nbytes) if isinstance(arr := getattr(d, "_ndarray", d), np.ndarray) else 64 for _, d, _ in obj.columns)
    if isinstance(obj, pd.DataFrame): return int(obj.memory_usage(index=True, deep=False).sum())
    if isinstance(obj, pd.Series): return int(obj.memory_usage(index=True, deep=False))
    if isinstance(obj, (str, bytes)): return len(obj) + 48
    if isinstance(obj, (frozenset, set)): return 216 + 32 * len(obj)
    if isinstance(obj, (tuple, list)): return 64 + sum(_estimate_meta_bytes(x) for x in obj)
    if isinstance(obj, Mapping): return 240 + sum(64 + _estimate_meta_bytes(k) + _estimate_meta_bytes(v) for k, v in obj.items())
    return 64


def _canonical_str_set_bytes(items: Any) -> bytes | None:
    if isinstance(items, (str, bytes)) or not isinstance(items, (Sequence, set, frozenset)) or any(not isinstance(s, str) for s in items):
        return None
    return "".join(f"{len(s)}:{s}" for s in sorted(set(items))).encode("utf-8")


def _build_pool_signature(factor: Any) -> tuple[Any, ...] | None:
    """Build fail-closed content signature for FactorBase dynamic pool membership; None to bypass."""
    fdict = getattr(factor, "__dict__", ())
    if (
        not isinstance(factor, FactorBase) or not bool(getattr(factor, "use_dynamic_pool", False))
        or type(factor).get_stock_pool_for_date is not FactorBase.get_stock_pool_for_date or "get_stock_pool_for_date" in fdict
        or type(factor)._get_stock_pool_intervals is not FactorBase._get_stock_pool_intervals or "_get_stock_pool_intervals" in fdict
        or type(factor)._parse_stock_pool_intervals is not FactorBase._parse_stock_pool_intervals
    ):
        return None
    pools = getattr(factor, "stock_pools_by_period", None)
    if not isinstance(pools, Mapping) or not pools:
        return None
    hasher = hashlib.sha256(b"pool_sig_v1")
    for period_key in sorted(pools.keys()):
        if not isinstance(period_key, str) or not period_key or (vb := _canonical_str_set_bytes(pools[period_key])) is None:
            return None
        kb = period_key.encode("utf-8")
        hasher.update(struct.pack("!QQ", len(kb), len(vb)) + kb + vb)
    stock_pool = getattr(factor, "stock_pool", None)
    sp_digest: str | None = None
    if stock_pool is not None:
        if (sp_raw := _canonical_str_set_bytes(stock_pool)) is None:
            return None
        sp_digest = hashlib.sha256(sp_raw).hexdigest()
    slot = getattr(factor, "slot", None)
    cal_hash = _resolve_scope_calendar_hash(factor, slot) if slot is not None else None
    freq_canonical = getattr(getattr(getattr(factor, "_frequency_route", None), "frequency", None), "canonical", None)
    return (hasher.hexdigest(), sp_digest, cal_hash, getattr(factor, "session_view", None), freq_canonical)


def _factorize_str_col(series: pd.Series) -> tuple[np.ndarray, list[str]] | None:
    if series.isna().any():
        return None
    codes, uniques = pd.factorize(series, sort=False, use_na_sentinel=True)
    uniq_list = uniques.tolist()
    return None if any(not isinstance(u, str) for u in uniq_list) else (np.ascontiguousarray(codes, dtype=np.int64), uniq_list)


def _digest_factorized_keys(n_rows: int, ic: np.ndarray, iu: list[str], sc: np.ndarray, su: list[str]) -> str:
    hasher = hashlib.sha256(b"pool_mask_keys_v1" + struct.pack("!Q", n_rows))
    for uniques, codes in ((iu, ic), (su, sc)):
        hasher.update(struct.pack("!Q", len(uniques)))
        for item in uniques:
            raw = item.encode("utf-8")
            hasher.update(struct.pack("!Q", len(raw)) + raw)
        hasher.update(codes.tobytes())
    return hasher.hexdigest()


def _panel_input_key(factor: Any, raw: pd.DataFrame) -> tuple[Any, ...] | None:
    """Fingerprint the actual reader output. Never skip a custom read or adjustment."""
    from utils.factor_core.slot_binding import AShareFactorFeed

    slot = getattr(factor, "slot", None)
    feed = getattr(slot, "bar_feed", None)
    if (not isinstance(factor, FactorBase)
            or getattr(factor._apply_pit_adjustment, "__func__", None) is not FactorBase._apply_pit_adjustment
            or (slot is not None and (type(feed) is not AShareFactorFeed
                                      or "adjust_factor_panel" in vars(feed) or not feed.uses_factor_adjusted_pricing))
            or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
            or type(raw.index) not in (pd.RangeIndex, pd.Index) or raw.index.dtype != np.dtype("int64")
            or not raw.columns.is_unique or raw.columns.name is not None or raw.index.name is not None
            or any(type(c) is not str for c in raw.columns)
            or any(type(k) is not str or type(v) not in (str, int, bool, type(None)) for k, v in raw.attrs.items())):
        return None
    pool = _build_pool_signature(factor)
    if factor.use_dynamic_pool and pool is None:
        return None
    digest = hashlib.sha256()
    digest.update(raw.index.to_numpy().tobytes())
    for _, col in raw.items():
        if col.dtype == object:
            if pd.api.types.infer_dtype(col, skipna=False) != "string":
                return None
            codes, labels = pd.factorize(col, sort=False)
            digest.update(struct.pack("!Q", len(labels)))
            digest.update(codes.tobytes())
            for label in labels:
                value = label.encode()
                digest.update(struct.pack("!Q", len(value)))
                digest.update(value)
        elif isinstance(col.dtype, np.dtype) and col.dtype.kind in "biufM":
            digest.update(col.to_numpy().tobytes())
        else:
            return None
    return (digest.digest(), tuple(raw.columns), tuple(map(str, raw.dtypes)), len(raw), type(raw.index).__name__,
            repr(raw.attrs), factor.start_date, factor.end_date, factor.pit_enabled, factor.pit_factor_column,
            pool, factor.dynamic_pool_mode, getattr(slot, "slot_id", None), getattr(factor, "source_revision", None))


def _build_bool_pool_mask(ic: np.ndarray, iu: list[str], sc: np.ndarray, su: list[str], members: Mapping[str, frozenset[str]]) -> np.ndarray:
    n_sess, n_inst = len(su), len(iu)
    if n_sess == 0 or n_inst == 0:
        mask = np.zeros(len(ic), dtype=bool)
    elif n_sess * n_inst <= _POOL_MASK_LUT_MAX_CELLS:
        lut = np.zeros((n_sess, n_inst), dtype=bool)
        idx_map = {inst: idx for idx, inst in enumerate(iu)}
        for s_idx, day in enumerate(su):
            if cols := [idx_map[m] for m in members[day] if m in idx_map]:
                lut[s_idx, cols] = True
        mask = lut[sc, ic]
    else:
        day_sets = [members[day] for day in su]
        mask = np.fromiter((iu[i] in day_sets[s] for i, s in zip(ic.tolist(), sc.tolist())), dtype=bool, count=len(ic))
    mask.setflags(write=False)
    return mask


def _is_identical_column_data(cand: Any, pinned: Any) -> bool:
    """Return True iff cand is bit-exact (numeric/bool/dt) or PyObject*-identical (object) to pinned."""
    if type(cand) is not type(pinned):
        return False
    if isinstance(cand, np.ndarray):
        if cand.dtype != pinned.dtype or cand.shape != pinned.shape or cand.ndim != 1 or cand.size == 0:
            return False
        if not (cand.flags.c_contiguous and pinned.flags.c_contiguous):
            return False
        if cand.dtype == object:
            return bool(np.array_equal(
                np.frombuffer(memoryview(cand).cast("B"), dtype=np.uintp),
                np.frombuffer(memoryview(pinned).cast("B"), dtype=np.uintp),
            ))
        if cand.dtype.hasobject:
            return False
        return bool(np.array_equal(cand.view(np.uint8), pinned.view(np.uint8)))
    if type(cand) in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray) and cand.dtype == pinned.dtype:
        return _is_identical_column_data(getattr(cand, "_ndarray", None), getattr(pinned, "_ndarray", None))
    return False


def _freeze_frame_fast(frame: pd.DataFrame, verified_ro: Mapping[int, tuple[Any, bool]] | None = None) -> _SafeFrozenFrame:
    """Freeze frame without pandas Series.__finalize__ deepcopying frame.attrs per column."""
    saved_attrs = frame.attrs
    if saved_attrs: frame.attrs = {}
    try: frozen = _SafeFrozenFrame.from_dataframe(frame, verified_ro=verified_ro)
    finally:
        if saved_attrs: frame.attrs = saved_attrs
    return replace(frozen, attrs=_clone_slot_attrs(dict(saved_attrs))) if saved_attrs else frozen


def _rebind_identical_ro_columns(
    frame: pd.DataFrame,
    by_col: Mapping[str, list[Any]],
) -> pd.DataFrame:
    """Replace writable columns whose bytes/PyObject* match live frozen buffers with those pinned RO buffers."""
    if frame.empty or not by_col:
        return frame
    cols: dict[str, Any] = {}
    rebound = False
    saved_attrs = frame.attrs
    if saved_attrs: frame.attrs = {}
    try:
        for i, col in enumerate(frame.columns):
            series = frame.iloc[:, i]
            vals = series._values
            buf = getattr(vals, "_ndarray", vals) if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) else vals
            if isinstance(buf, np.ndarray) and not buf.flags.writeable and _is_ro_buffer_chain(buf):
                cols[col] = vals; continue
            matched = next((p for p in by_col.get(col, ()) if _is_identical_column_data(vals, p)), None)
            if matched is not None: cols[col], rebound = matched, True
            else: cols[col] = vals
    finally:
        if saved_attrs: frame.attrs = saved_attrs
    if not rebound:
        return frame
    out = pd.DataFrame(cols, index=frame.index, copy=False)
    out.columns = frame.columns
    if saved_attrs: out.attrs = dict(saved_attrs)
    return out


class _GateScope:
    __slots__ = ("ctx", "parent", "active")

    def __init__(self, ctx: BatchSharedCausalGateContext, parent: _GateScope | None) -> None:
        self.ctx, self.parent, self.active = ctx, parent, True


_ACTIVE_GATE_SCOPE: ContextVar[_GateScope | None] = ContextVar("_active_batch_causal_gate_scope", default=None)


def get_active_batch_causal_gate_context() -> BatchSharedCausalGateContext | None:
    scope = _ACTIVE_GATE_SCOPE.get()
    while scope is not None and not scope.active:
        scope = scope.parent
    return scope.ctx if scope is not None else None


@contextmanager
def _without_batch_gate_context():
    token = _ACTIVE_GATE_SCOPE.set(None)
    try:
        yield
    finally:
        _ACTIVE_GATE_SCOPE.reset(token)


class BatchSharedCausalGateContext:
    """Share read-only _SafeFrozenFrame Bar loads and baselines across K factors in cold causal gates."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_meta_entries: int = DEFAULT_MAX_META_ENTRIES,
        max_meta_cache_bytes: int = DEFAULT_MAX_META_CACHE_BYTES,
        max_probe_entries: int = DEFAULT_MAX_PROBE_ENTRIES,
        max_probe_cache_bytes: int = DEFAULT_MAX_PROBE_CACHE_BYTES,
    ) -> None:
        self._max_entries = _validate_non_bool_int("max_entries", max_entries, 1)
        self._max_meta_entries = _validate_non_bool_int("max_meta_entries", max_meta_entries, 1)
        self._max_meta_cache_bytes = _validate_non_bool_int("max_meta_cache_bytes", max_meta_cache_bytes, 1)
        self._max_probe_entries = _validate_non_bool_int("max_probe_entries", max_probe_entries, 1)
        self._max_probe_cache_bytes = _validate_non_bool_int("max_probe_cache_bytes", max_probe_cache_bytes, 1)
        self._bar_cache: OrderedDict[str, _FrozenBarEntry] = OrderedDict()
        self._baseline_cache: OrderedDict[str, tuple[_SafeFrozenFrame | None, _SafeFrozenFrame]] = OrderedDict()
        self._tensor_base_cache: OrderedDict[tuple[str, tuple[str, ...] | None], _CachedTensorBase | None] = OrderedDict()
        self._chunk_clock_cache: OrderedDict[tuple[Any, ...], tuple[_SafeFrozenFrame, int | None]] = OrderedDict()
        self._expected_grid_cache: dict[int, tuple[pd.DataFrame, tuple[tuple[Any, Any], ...], tuple[str, tuple[str, ...]]]] = {}
        self._meta_cache: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._probe_cache: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._ro_col_tokens: dict[int, tuple[Any, int]] = {}
        self._ro_token_seq: int = 0
        self._meta_bytes: int = 0
        self._probe_bytes: int = 0
        self._frames: list[tuple[_GateScope, Token[_GateScope | None]]] = []
        self.hits = self.misses = self.bypasses = self.evictions = self.baseline_hits = self.baseline_misses = 0
        self.meta_hits = self.meta_misses = self.meta_bypasses = self.meta_evictions = 0
        self.probe_hits = self.probe_misses = self.probe_bypasses = self.probe_evictions = 0
        self.last_bar_cache_key: str | None = None

    @property
    def max_entries(self) -> int: return self._max_entries
    @property
    def entries(self) -> int: return len(self._bar_cache)
    @property
    def max_meta_entries(self) -> int: return self._max_meta_entries
    @property
    def max_meta_cache_bytes(self) -> int: return self._max_meta_cache_bytes
    @property
    def meta_entries(self) -> int: return len(self._meta_cache)
    @property
    def meta_bytes(self) -> int: return self._meta_bytes
    @property
    def max_probe_entries(self) -> int: return self._max_probe_entries
    @property
    def max_probe_cache_bytes(self) -> int: return self._max_probe_cache_bytes
    @property
    def probe_entries(self) -> int: return len(self._probe_cache)
    @property
    def probe_bytes(self) -> int: return self._probe_bytes

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits, "misses": self.misses, "bypasses": self.bypasses, "evictions": self.evictions,
            "entries": len(self._bar_cache), "baseline_hits": self.baseline_hits, "baseline_misses": self.baseline_misses,
            "meta_hits": self.meta_hits, "meta_misses": self.meta_misses,
            "meta_bypasses": self.meta_bypasses, "meta_evictions": self.meta_evictions,
            "probe_hits": self.probe_hits, "probe_misses": self.probe_misses,
            "probe_bypasses": self.probe_bypasses, "probe_evictions": self.probe_evictions,
            "probe_bytes": self._probe_bytes,
        }

    def clear(self) -> None:
        self._bar_cache.clear()
        self._baseline_cache.clear()
        self._tensor_base_cache.clear()
        self._chunk_clock_cache.clear()
        self._expected_grid_cache.clear()
        self._meta_cache.clear()
        self._probe_cache.clear()
        self._ro_col_tokens.clear()
        self._meta_bytes = 0
        self._probe_bytes = 0
        self.last_bar_cache_key = None

    def _store_meta_entry(self, key: Any, value: Any, nbytes: int) -> None:
        if (prev := self._meta_cache.pop(key, None)) is not None:
            self._meta_bytes = max(0, self._meta_bytes - prev[1])
        while self._meta_cache and (len(self._meta_cache) >= self._max_meta_entries or self._meta_bytes + nbytes > self._max_meta_cache_bytes):
            _, (_, ev_bytes) = self._meta_cache.popitem(last=False)
            self._meta_bytes = max(0, self._meta_bytes - ev_bytes)
            self.meta_evictions += 1
        self._meta_cache[key] = (value, nbytes)
        self._meta_cache.move_to_end(key)
        self._meta_bytes += nbytes

    def get_or_build_meta(self, meta_key: Any, builder: Callable[[], Any], *, size_bytes: int | None = None) -> Any:
        """Bounded LRU cache for read-only factor-independent gate metadata."""
        if not self._frames:
            self.meta_bypasses += 1
            return builder()
        storage_key = ("meta", meta_key)
        if (hit := self._meta_cache.get(storage_key)) is not None:
            self._meta_cache.move_to_end(storage_key); self.meta_hits += 1
            return hit[0]
        built = builder()
        val_bytes = _estimate_meta_bytes(built) if size_bytes is None else _validate_non_bool_int("size_bytes", size_bytes, 0)
        nbytes = _estimate_meta_bytes(storage_key) + val_bytes
        if nbytes > self._max_meta_cache_bytes:
            self.meta_bypasses += 1
            return built
        self.meta_misses += 1
        self._store_meta_entry(storage_key, built, nbytes)
        return built

    def pool_signature(self, factor: Any) -> tuple[Any, ...] | None:
        return _build_pool_signature(factor) if self._frames else None

    def _pinned_ro_token(self, arr: np.ndarray) -> int:
        if (cur := self._ro_col_tokens.get(id(arr))) is not None and cur[0] is arr:
            return cur[1]
        self._ro_token_seq += 1
        self._ro_col_tokens[id(arr)] = (arr, self._ro_token_seq)
        return self._ro_token_seq

    def _match_pinned_ro_pair(self, inst_s: pd.Series, sess_s: pd.Series) -> tuple[int, int] | None:
        iv, sv = inst_s._values, sess_s._values
        if not self._bar_cache or not (isinstance(iv, np.ndarray) and isinstance(sv, np.ndarray)):
            return None
        live: dict[str, list[np.ndarray]] = {"instrument_id": [], "session_id": []}
        for entry in self._bar_cache.values():
            for name, data, has_mut in entry.grid.columns:
                if not has_mut and isinstance(data, np.ndarray) and name in live:
                    live[name].append(data)
        if not live["instrument_id"] or not live["session_id"]:
            return None

        def _match_one(cand: np.ndarray, pinned_list: list[np.ndarray]) -> int | None:
            if not cand.flags.writeable and _is_ro_buffer_chain(cand):
                unwrapped = _unwrap_ro_view(cand)
                for p in pinned_list:
                    if unwrapped is p and _same_ndarray_extent(cand, p):
                        return self._pinned_ro_token(p)
            return next((self._pinned_ro_token(p) for p in pinned_list if _is_identical_column_data(cand, p)), None)

        ti, ts = _match_one(iv, live["instrument_id"]), _match_one(sv, live["session_id"])
        return (ti, ts) if (ti is not None and ts is not None) else None

    def get_pool_members_for_sessions(
        self, factor: Any, sessions: Sequence[str], *, pool_sig: tuple[Any, ...] | None = None,
    ) -> Mapping[str, frozenset[str]] | None:
        """Return cached session -> frozenset[str] pool membership for canonical dynamic-pool factors."""
        if not self._frames or (sig := (pool_sig if pool_sig is not None else _build_pool_signature(factor))) is None:
            return None
        storage_key = ("pool_members", sig)
        hit = self._meta_cache.get(storage_key)
        members, old_bytes = hit if hit is not None else ({}, 0)
        missing = [s for s in dict.fromkeys(sessions) if s not in members]
        if hit is not None and not missing:
            self._meta_cache.move_to_end(storage_key)
            return MappingProxyType(members)
        intern: dict[frozenset[str], frozenset[str]] = {}
        for day in missing:
            fset = frozenset(factor.get_stock_pool_for_date(day))
            members[day] = intern.setdefault(fset, fset)
        val_bytes = 240 + 96 * len(members) + sum(216 + 32 * len(fs) for fs in {id(v): v for v in members.values()}.values())
        nbytes = _estimate_meta_bytes(storage_key) + val_bytes
        if nbytes <= self._max_meta_cache_bytes:
            self._store_meta_entry(storage_key, members, nbytes)
        elif hit is not None:
            self._meta_cache.pop(storage_key, None)
            self._meta_bytes = max(0, self._meta_bytes - old_bytes)
        return MappingProxyType(members)

    def get_or_build_pool_mask(self, factor: Any, frame: pd.DataFrame, builder: Callable[[], np.ndarray]) -> np.ndarray:
        """Share read-only bool pool masks keyed by exact (row_key_sig, pool_sig); fail-closed bypass."""
        if (
            not self._frames or (pool_sig := _build_pool_signature(factor)) is None
            or not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique
            or "instrument_id" not in frame.columns or "session_id" not in frame.columns
        ):
            self.meta_bypasses += 1
            return builder()
        if frame.empty:
            empty = np.zeros(0, dtype=bool); empty.setflags(write=False)
            return _ro_1d_view(empty)
        inst_s, sess_s = frame["instrument_id"], frame["session_id"]
        pinned_pair = self._match_pinned_ro_pair(inst_s, sess_s)
        fact_inst = fact_sess = None
        if pinned_pair is not None:
            mask_key: tuple[Any, ...] = ("pool_mask", "pinned", pinned_pair, pool_sig)
        else:
            if (fact_inst := _factorize_str_col(inst_s)) is None or (fact_sess := _factorize_str_col(sess_s)) is None:
                self.meta_bypasses += 1
                return builder()
            mask_key = ("pool_mask", "digest", _digest_factorized_keys(len(frame), fact_inst[0], fact_inst[1], fact_sess[0], fact_sess[1]), pool_sig)
        if (hit := self._meta_cache.get(mask_key)) is not None:
            self._meta_cache.move_to_end(mask_key); self.meta_hits += 1
            return _ro_1d_view(hit[0])
        if fact_inst is None or fact_sess is None:
            if (fact_inst := _factorize_str_col(inst_s)) is None or (fact_sess := _factorize_str_col(sess_s)) is None:
                self.meta_bypasses += 1
                return builder()
        if (members := self.get_pool_members_for_sessions(factor, fact_sess[1], pool_sig=pool_sig)) is None:
            self.meta_bypasses += 1
            return builder()
        mask = _build_bool_pool_mask(fact_inst[0], fact_inst[1], fact_sess[0], fact_sess[1], members)
        nbytes = _estimate_meta_bytes(mask_key) + int(mask.nbytes)
        if nbytes > self._max_meta_cache_bytes:
            self.meta_bypasses += 1
            return _ro_1d_view(mask)
        self.meta_misses += 1
        self._store_meta_entry(mask_key, mask, nbytes)
        return _ro_1d_view(mask)

    def get_or_build_chunk_clock(self, clock_key: tuple[Any, ...], builder: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        entry = self._chunk_clock_cache.pop(clock_key, None)
        if entry is None:
            built = builder()
            if built.empty or not built.columns.is_unique:
                return built
            try:
                frozen = _freeze_frame_fast(built)
            except (TypeError, ValueError):
                return built
            previous = None
        else:
            frozen, shell_id = entry
            previous = self._expected_grid_cache.pop(shell_id, None) if shell_id is not None else None

        shell = frozen.checkout()
        shell_id = None
        if (sigs := _ro_expected_grid_buffers(shell)) is not None:
            info = previous[2] if previous is not None else _bbc_mod._hash_expected_grid(shell)
            if info is not None:
                shell_id = id(shell)
                self._expected_grid_cache[shell_id] = (shell, sigs, info)
        self._chunk_clock_cache[clock_key] = (frozen, shell_id)
        while len(self._chunk_clock_cache) > self._max_entries:
            _, (_, evicted_id) = self._chunk_clock_cache.popitem(last=False)
            if evicted_id is not None:
                self._expected_grid_cache.pop(evicted_id, None)
        return shell

    def get_or_build_tensor_base(
        self, cache_key: str, fields: tuple[str, ...] | None, builder: Callable[[], _CachedTensorBase | None],
    ) -> _CachedTensorBase | None:
        t_key = (cache_key, fields)
        if t_key in self._tensor_base_cache:
            self._tensor_base_cache.move_to_end(t_key)
            return self._tensor_base_cache[t_key]
        built = builder()
        self._tensor_base_cache[t_key] = built
        self._tensor_base_cache.move_to_end(t_key)
        while len(self._tensor_base_cache) > self._max_entries:
            self._tensor_base_cache.popitem(last=False)
        return built

    def _collect_live_bar_ro(
        self, *, include_baselines: bool = False,
    ) -> tuple[dict[int, tuple[Any, bool]], dict[str, list[Any]], dict[str, list[Any]]]:
        verified_ro: dict[int, tuple[Any, bool]] = {}
        bars_by_col: dict[str, list[Any]] = {}
        grid_by_col: dict[str, list[Any]] = {}
        seen: tuple[set[tuple[str, int]], set[tuple[str, int]]] = (set(), set())
        pairs: list[tuple[_SafeFrozenFrame | None, _SafeFrozenFrame]] = [(e.bars, e.grid) for e in self._bar_cache.values()]
        if include_baselines: pairs.extend(self._baseline_cache.values())
        for b_f, g_f in pairs:
            for frame, bucket, sb in ((b_f, bars_by_col, seen[0]), (g_f, grid_by_col, seen[1])):
                if frame is None: continue
                for name, data, has_mut in frame.columns:
                    if has_mut: continue
                    verified_ro[id(data)] = (data, False)
                    if isinstance(inner := getattr(data, "_ndarray", None), np.ndarray): verified_ro[id(inner)] = (data, False)
                    if (sig := (name, id(data))) not in sb: sb.add(sig); bucket.setdefault(name, []).append(data)
        return verified_ro, bars_by_col, grid_by_col

    def _store_probe_entry(self, key: Any, payload: Any, nbytes: int) -> None:
        if (prev := self._probe_cache.pop(key, None)) is not None: self._probe_bytes = max(0, self._probe_bytes - prev[1])
        while self._probe_cache and (len(self._probe_cache) >= self._max_probe_entries or self._probe_bytes + nbytes > self._max_probe_cache_bytes):
            _, (_, ev_bytes) = self._probe_cache.popitem(last=False)
            self._probe_bytes = max(0, self._probe_bytes - ev_bytes); self.probe_evictions += 1
        self._probe_cache[key] = (payload, nbytes); self._probe_cache.move_to_end(key); self._probe_bytes += nbytes

    def _reconcile_probe_cache(self) -> None:
        if not self._probe_cache: return
        live_ro = self._collect_live_bar_ro(include_baselines=True)[0]
        total = 0
        for key in list(self._probe_cache.keys()):
            payload, _ = self._probe_cache[key]
            seen_ids: set[int] = set()
            try:
                nbytes = _estimate_meta_bytes(key) + sum(_frozen_incremental_bytes(f, live_ro, seen_ids) for f in payload if f is not None)
            except (TypeError, ValueError):
                # An upstream pin may have masked an unmeasurable external owner.
                nbytes = self._max_probe_cache_bytes + 1
            if nbytes > self._max_probe_cache_bytes:
                self._probe_cache.pop(key, None); self.probe_evictions += 1
            else:
                self._probe_cache[key] = (payload, nbytes); total += nbytes
        self._probe_bytes = total
        while self._probe_cache and self._probe_bytes > self._max_probe_cache_bytes:
            _, (_, ev_bytes) = self._probe_cache.popitem(last=False)
            self._probe_bytes = max(0, self._probe_bytes - ev_bytes); self.probe_evictions += 1

    def _checkout_probe_payload(
        self, payload: tuple[_SafeFrozenFrame | None, ...], *, unwrap_single: bool = False, checkout_idx: tuple[int, ...] | None = None,
    ) -> Any:
        if unwrap_single:
            assert payload[0] is not None
            return payload[0].checkout()
        indices = range(len(payload)) if checkout_idx is None else checkout_idx
        return tuple(payload[i].checkout() if payload[i] is not None else None for i in indices)

    def checkout_probe_pair(self, probe_key: Any) -> tuple[pd.DataFrame | None, pd.DataFrame] | None:
        """Return a fresh isolated checkout of an already-cached probe pair without altering stats."""
        if (hit := self._probe_cache.get(probe_key)) is None: return None
        return self._checkout_probe_payload(hit[0])

    def _get_or_build_probe(
        self, probe_key: Any, builder: Callable[[], Any], *,
        kinds: tuple[str, ...], unwrap_single: bool = False, checkout_idx: tuple[int, ...] | None = None,
    ) -> Any:
        def _slice(seq: tuple[Any, ...]) -> Any:
            return seq[0] if unwrap_single else (seq if checkout_idx is None else tuple(seq[i] for i in checkout_idx))
        if not self._frames:
            self.probe_bypasses += 1
            return None if (built_nc := builder()) is None else _slice(built_nc)
        if (hit := self._probe_cache.get(probe_key)) is not None:
            self._probe_cache.move_to_end(probe_key); self.probe_hits += 1
            return self._checkout_probe_payload(hit[0], unwrap_single=unwrap_single, checkout_idx=checkout_idx)
        if (built := builder()) is None: return None
        if len(built) != len(kinds) or any(f is not None and (not isinstance(f, pd.DataFrame) or not f.columns.is_unique) for f in built) or all(f is None for f in built):
            self.probe_bypasses += 1; return _slice(built)
        base_ro, base_bars_cols, base_grid_cols = self._collect_live_bar_ro(include_baselines=True)
        local_ro = dict(base_ro)
        local_cols = {"bars": {k: list(v) for k, v in base_bars_cols.items()}, "grid": {k: list(v) for k, v in base_grid_cols.items()}}
        frozen_list: list[_SafeFrozenFrame | None] = []
        seen_ids: set[int] = set()
        val_bytes = 0
        try:
            for df, kind in zip(built, kinds):
                if df is None: frozen_list.append(None); continue
                # Reject unknown or oversized external index owners before copying a short view.
                if _index_backing_bytes(df.index, {}, set()) > self._max_probe_cache_bytes:
                    self.probe_bypasses += 1
                    return _slice(built)
                f_frozen = _freeze_frame_fast(_rebind_identical_ro_columns(df, local_cols["bars" if kind == "bars" else "grid"]), verified_ro=local_ro)
                frozen_list.append(f_frozen); val_bytes += _frozen_incremental_bytes(f_frozen, base_ro, seen_ids)
                for cname, cdata, has_mut in f_frozen.columns:
                    if not has_mut:
                        local_ro[id(cdata)] = (cdata, False)
                        if isinstance(inner := getattr(cdata, "_ndarray", None), np.ndarray): local_ro[id(inner)] = (cdata, False)
                        local_cols["bars"].setdefault(cname, []).append(cdata); local_cols["grid"].setdefault(cname, []).append(cdata)
        except (TypeError, ValueError):
            self.probe_bypasses += 1; return _slice(built)
        frozen_payload = tuple(frozen_list)
        if (nbytes := _estimate_meta_bytes(probe_key) + val_bytes) > self._max_probe_cache_bytes:
            self.probe_bypasses += 1; return _slice(built)
        self.probe_misses += 1; self._store_probe_entry(probe_key, frozen_payload, nbytes)
        return self._checkout_probe_payload(frozen_payload, unwrap_single=unwrap_single, checkout_idx=checkout_idx)

    def panel_adjustment(
        self, key: Any, builder: Callable[[], pd.DataFrame], *, baseline: bool, input_bytes: int,
    ) -> pd.DataFrame:
        # Charge both full and interior anchors to the existing probe LRU.
        cache_key = ("panel_baseline" if baseline else "panel_pit", key)
        if cache_key not in self._probe_cache:
            baselines = [k for k in self._probe_cache if isinstance(k, tuple) and k and k[0] == "panel_baseline"]
            if baseline and len(baselines) >= self.max_entries:
                self._probe_bytes -= self._probe_cache.pop(baselines[0])[1]
                self.probe_evictions += 1
            elif not baseline:
                # Avoid a panel per anchor. Estimate prefix capacity from live baselines.
                # The probe LRU still charges the actual retained bytes.
                budget = 2 * sum(self._probe_cache[k][1] for k in baselines)
                if self._probe_bytes + input_bytes > budget:
                    self.probe_bypasses += 1
                    return builder()
        hits, misses = self.probe_hits, self.probe_misses
        result = self.get_or_build_probe_frame(cache_key, builder)
        if baseline:
            self.baseline_hits += self.probe_hits - hits
            self.baseline_misses += self.probe_misses - misses
        assert result is not None
        # FactorBase exposes last_raw_data as well as the calculate_factor argument.
        return result.copy() if cache_key in self._probe_cache else result

    def get_or_build_probe_frame(self, probe_key: Any, builder: Callable[[], pd.DataFrame | None], *, rebind_kind: str = "grid") -> pd.DataFrame | None:
        """Dual-budget (bytes + entries) LRU cache for a single read-only probe input DataFrame."""
        return self._get_or_build_probe(probe_key, lambda: None if (f := builder()) is None else (f,), kinds=(rebind_kind,), unwrap_single=True)

    def get_or_build_probe_pair(self, probe_key: Any, builder: Callable[[], tuple[pd.DataFrame | None, pd.DataFrame] | None]) -> tuple[pd.DataFrame | None, pd.DataFrame] | None:
        """Dual-budget (bytes + entries) LRU cache for a read-only (bars, grid) probe input pair."""
        return self._get_or_build_probe(probe_key, builder, kinds=("bars", "grid"))

    def get_or_build_probe_frames(
        self, probe_key: Any, builder: Callable[[], tuple[pd.DataFrame | None, ...] | None],
        *, kinds: tuple[str, ...], checkout_idx: tuple[int, ...] | None = None,
    ) -> tuple[pd.DataFrame | None, ...] | None:
        """Dual-budget LRU cache for a correlated tuple of read-only probe frames with intra-tuple column rebinding."""
        return self._get_or_build_probe(probe_key, builder, kinds=kinds, checkout_idx=checkout_idx)

    def __enter__(self) -> BatchSharedCausalGateContext:
        scope = _GateScope(self, _ACTIVE_GATE_SCOPE.get())
        self._frames.append((scope, _ACTIVE_GATE_SCOPE.set(scope)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._frames:
                scope, token = self._frames.pop()
                scope.active = False
                _ACTIVE_GATE_SCOPE.reset(token)
        finally:
            if not self._frames:
                self.clear()

    def _should_bypass(self, factor: Any, *, execution: bool) -> bool:
        return bool(
            not self._frames or execution or getattr(factor, "_prefetched_slot_bar_reader", None) is not None
            or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
            or (isinstance(factor, FactorBase) and type(factor)._fetch_market_bars is not FactorBase._fetch_market_bars)
        )

    def read_or_load(
        self, factor: Any, *, loader: Callable[..., tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]],
        execution: bool = False, expected: Any = None, as_of: Any = None, adjust_signal: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        self.last_bar_cache_key = None
        if self._should_bypass(factor, execution=execution) or (
            key_info := _build_shared_bar_key(
                factor, expected=expected, as_of=as_of, adjust_signal=adjust_signal,
                expected_hash_cache=self._expected_grid_cache,
            )
        ) is None:
            self.bypasses += 1
            return loader(factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        cache_key, pinned_refs = key_info
        if (entry := self._bar_cache.get(cache_key)) is not None:
            self._bar_cache.move_to_end(cache_key); self.hits += 1; self.last_bar_cache_key = cache_key
            return entry.checkout()
        bars, grid, calendars = loader(factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
        probe = getattr(factor, "_slot_slice_probe", None)
        if not bars.columns.is_unique or not grid.columns.is_unique or (isinstance(probe, dict) and probe.get("non_reconstructible_coverage")):
            self.bypasses += 1
            return bars, grid, calendars
        try:
            frozen = _FrozenBarEntry(bars=_freeze_frame_fast(bars), grid=_freeze_frame_fast(grid), calendars=dict(calendars), pinned_refs=pinned_refs)
        except (TypeError, ValueError):
            self.bypasses += 1
            return bars, grid, calendars
        self.misses += 1
        self._bar_cache[cache_key] = frozen
        self._bar_cache.move_to_end(cache_key)
        bar_evicted = False
        while len(self._bar_cache) > self._max_entries:
            _, evicted_bar = self._bar_cache.popitem(last=False)
            for _, data, _ in evicted_bar.grid.columns:
                self._ro_col_tokens.pop(id(data), None)
            self.evictions += 1; bar_evicted = True
        if bar_evicted: self._reconcile_probe_cache()
        self.last_bar_cache_key = cache_key
        return frozen.checkout()

    def checkout_bar(self, cache_key: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Return a fresh isolated read-only (bars, grid) checkout from _bar_cache without altering stats."""
        if (entry := self._bar_cache.get(cache_key)) is None: return None
        return entry.bars.checkout(), entry.grid.checkout()

    def checkout_baseline(self, cache_key: str) -> tuple[pd.DataFrame | None, pd.DataFrame] | None:
        """Return a fresh isolated read-only checkout of an already-cached baseline without altering stats."""
        if (pair := self._baseline_cache.get(cache_key)) is None: return None
        return (pair[0].checkout() if pair[0] is not None else None), pair[1].checkout()

    def get_or_build_baseline(
        self, cache_key: str, builder: Callable[[], tuple[pd.DataFrame | None, pd.DataFrame]],
    ) -> tuple[pd.DataFrame | None, pd.DataFrame]:
        if (pair := self._baseline_cache.get(cache_key)) is not None:
            self._baseline_cache.move_to_end(cache_key); self.baseline_hits += 1
            return (pair[0].checkout() if pair[0] is not None else None), pair[1].checkout()
        bars_out, grid_out = builder()
        if not grid_out.columns.is_unique or (bars_out is not None and not bars_out.columns.is_unique):
            return bars_out, grid_out
        verified_ro, bars_by_col, grid_by_col = self._collect_live_bar_ro()
        try:
            bars_src = _rebind_identical_ro_columns(bars_out, bars_by_col) if bars_out is not None else None
            grid_src = _rebind_identical_ro_columns(grid_out, grid_by_col)
            pair = (
                _freeze_frame_fast(bars_src, verified_ro=verified_ro) if bars_src is not None else None,
                _freeze_frame_fast(grid_src, verified_ro=verified_ro),
            )
        except (TypeError, ValueError):
            return bars_out, grid_out
        self.baseline_misses += 1
        self._baseline_cache[cache_key] = pair
        self._baseline_cache.move_to_end(cache_key)
        bl_evicted = False
        while len(self._baseline_cache) > self._max_entries:
            self._baseline_cache.popitem(last=False); bl_evicted = True
        if bl_evicted: self._reconcile_probe_cache()
        return (pair[0].checkout() if pair[0] is not None else None), pair[1].checkout()


@dataclass(frozen=True)
class _FactorGateFailure:
    failure_reason: str
    ok: bool = False


@dataclass(frozen=True)
class BatchCausalGateResult:
    results: list[Any]
    by_name: dict[str, Any]
    stats: dict[str, int]
    batches: int


def _partition_distinct_waves(members: Sequence[tuple[int, Any]]) -> list[list[tuple[int, Any]]]:
    """Ensure identical factor instances (same id) never interleave in the same lockstep wave."""
    waves: list[list[tuple[int, Any]]] = []
    for item in members:
        fid = id(item[1])
        placed = False
        for wave in waves:
            if all(id(existing) != fid for _, existing in wave):
                wave.append(item)
                placed = True
                break
        if not placed:
            waves.append([item])
    return waves


def batch_verify_factor_causality(
    factors: Sequence[Any],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_entries: int = DEFAULT_MAX_ENTRIES,
    max_meta_entries: int = DEFAULT_MAX_META_ENTRIES,
    max_meta_cache_bytes: int = DEFAULT_MAX_META_CACHE_BYTES,
    max_probe_entries: int = DEFAULT_MAX_PROBE_ENTRIES,
    max_probe_cache_bytes: int = DEFAULT_MAX_PROBE_CACHE_BYTES,
    _isolate_errors: tuple[type[Exception], ...] = (),
    **verify_kwargs: Any,
) -> BatchCausalGateResult:
    """Run verify_factor_causality across same-slot/same-pool batches with shared read-only loads."""
    from backtest_and_analysis.evaluation.causal_gate import _normalize_gate_years, _run_two_stage_lockstep_wave, verify_factor_causality

    _normalize_gate_years(verify_kwargs.get("causal_gate_window_years"))

    k = _validate_non_bool_int("batch_size", batch_size, 1)
    cap = _validate_non_bool_int("max_entries", max_entries, 1)
    meta_cap = _validate_non_bool_int("max_meta_entries", max_meta_entries, 1)
    meta_bytes_cap = _validate_non_bool_int("max_meta_cache_bytes", max_meta_cache_bytes, 1)
    probe_cap = _validate_non_bool_int("max_probe_entries", max_probe_entries, 1)
    probe_bytes_cap = _validate_non_bool_int("max_probe_cache_bytes", max_probe_cache_bytes, 1)
    factor_list = list(factors)
    totals = {
        "hits": 0, "misses": 0, "bypasses": 0, "evictions": 0, "entries": 0,
        "baseline_hits": 0, "baseline_misses": 0,
        "meta_hits": 0, "meta_misses": 0, "meta_bypasses": 0, "meta_evictions": 0,
        "probe_hits": 0, "probe_misses": 0, "probe_bypasses": 0, "probe_evictions": 0, "probe_bytes": 0,
        "batches": 0,
    }
    if not factor_list:
        return BatchCausalGateResult(results=[], by_name={}, stats={**totals, "factors": 0}, batches=0)
    results: list[Any] = [None] * len(factor_list)
    retries: list[int] = []

    @contextmanager
    def isolate(idx: int, *, shared: bool = False):
        # Only the default worker opts in. Never retain tracebacks pinning shared frames.
        try:
            yield
        except _isolate_errors as exc:
            if shared and isinstance(exc, ValueError) and "read-only" in str(exc):
                retries.append(idx)
            results[idx] = _FactorGateFailure(str(exc) or type(exc).__name__)

    groups: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
    for idx, factor in enumerate(factor_list):
        with isolate(idx):
            key = _batch_group_key(factor, idx)
            if (isinstance(factor, FactorBase) and not getattr(getattr(factor, "_frequency_route", None), "bar_grid", False)
                    and not getattr(factor, "AUX_FEATURES", None) and not getattr(factor, "PIT_FINANCIAL_TABLES", None)):
                key = ("panel", factor.start_date, factor.end_date, factor.pit_enabled, factor.pit_factor_column)
            groups.setdefault(key, []).append((idx, factor))
    for group, bucket in groups.items():
        for offset in range(0, len(bucket), k):
            chunk = bucket[offset : offset + k]
            with BatchSharedCausalGateContext(
                max_entries=cap,
                max_meta_entries=meta_cap,
                max_meta_cache_bytes=meta_bytes_cap,
                max_probe_entries=probe_cap,
                max_probe_cache_bytes=probe_bytes_cap,
            ) as ctx:
                solo: list[tuple[int, Any]] = []
                if group[0] == "panel":
                    solo.extend(chunk)
                elif len(chunk) >= 2:
                    for wave in _partition_distinct_waves(chunk):
                        if len(wave) >= 2:
                            solo.extend(_run_two_stage_lockstep_wave(ctx, wave, results, isolate=isolate, **verify_kwargs))
                        else:
                            solo.extend(wave)
                else:
                    solo.extend(chunk)
                for orig_idx, factor in solo:
                    with isolate(orig_idx, shared=True):
                        results[orig_idx] = verify_factor_causality(factor, **verify_kwargs)
            # All generators, factor state and shared buffers are released before retry.
            for idx in retries:
                with isolate(idx):
                    results[idx] = verify_factor_causality(factor_list[idx], **verify_kwargs)
            retries.clear()
            for sk, sv in ctx.stats().items():
                totals[sk] += sv
            totals["batches"] += 1
    by_name = {}
    for idx, factor in enumerate(factor_list):
        with isolate(idx):
            by_name[str(getattr(factor, "factor_name", f"factor_{idx}"))] = results[idx]
    return BatchCausalGateResult(results=results, by_name=by_name, stats={**totals, "factors": len(factor_list)}, batches=totals["batches"])


__all__ = ["BatchCausalGateResult", "BatchSharedCausalGateContext", "batch_verify_factor_causality", "get_active_batch_causal_gate_context"]
