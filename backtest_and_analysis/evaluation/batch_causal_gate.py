"""Read-only shared cold causal gate context and batch verification entry point."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
import hashlib
import struct
from typing import Any

import numpy as np
import pandas as pd

from utils.factor_base import FactorBase
from utils.slots import batch_bar_context as _bbc_mod
from utils.slots.batch_bar_context import (
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_ENTRIES, _FrozenBarEntry, _SafeFrozenFrame,
    _batch_group_key, _build_shared_bar_key, _is_ro_buffer_chain, _ro_expected_grid_buffers,
    _same_ndarray_extent, _unwrap_ro_view, _validate_non_bool_int,
)
from utils.slots.causal_scope import _resolve_scope_calendar_hash
from utils.slots.intraday_tensor_stage1 import _CachedTensorBase

DEFAULT_MAX_META_ENTRIES = 16
DEFAULT_MAX_META_CACHE_BYTES = 32 * 1024 * 1024
_POOL_MASK_LUT_MAX_CELLS = 4_000_000


def _ro_1d_view(arr: np.ndarray) -> np.ndarray:
    """Return an independent read-only view sharing the immutable backing buffer (isolates .shape)."""
    view = arr.view()
    view.setflags(write=False)
    return view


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


def _rebind_identical_ro_columns(
    frame: pd.DataFrame,
    by_col: Mapping[str, list[Any]],
) -> pd.DataFrame:
    """Replace writable columns whose bytes/PyObject* match live frozen buffers with those pinned RO buffers."""
    if frame.empty or not by_col:
        return frame
    cols: dict[str, Any] = {}
    rebound = False
    for i, col in enumerate(frame.columns):
        vals = frame.iloc[:, i]._values
        buf = getattr(vals, "_ndarray", vals) if isinstance(frame.iloc[:, i].dtype, pd.api.extensions.ExtensionDtype) else vals
        if isinstance(buf, np.ndarray) and not buf.flags.writeable and _is_ro_buffer_chain(buf):
            cols[col] = vals
            continue
        matched = None
        if (cands := by_col.get(col)) is not None:
            for pinned in cands:
                if _is_identical_column_data(vals, pinned):
                    matched = pinned
                    break
        if matched is not None:
            cols[col] = matched
            rebound = True
        else:
            cols[col] = vals
    if not rebound:
        return frame
    out = pd.DataFrame(cols, index=frame.index, copy=False)
    if frame.attrs:
        out.attrs = dict(frame.attrs)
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


class BatchSharedCausalGateContext:
    """Share read-only _SafeFrozenFrame Bar loads and baselines across K factors in cold causal gates."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_meta_entries: int = DEFAULT_MAX_META_ENTRIES,
        max_meta_cache_bytes: int = DEFAULT_MAX_META_CACHE_BYTES,
    ) -> None:
        self._max_entries = _validate_non_bool_int("max_entries", max_entries, 1)
        self._max_meta_entries = _validate_non_bool_int("max_meta_entries", max_meta_entries, 1)
        self._max_meta_cache_bytes = _validate_non_bool_int("max_meta_cache_bytes", max_meta_cache_bytes, 1)
        self._bar_cache: OrderedDict[str, _FrozenBarEntry] = OrderedDict()
        self._baseline_cache: OrderedDict[str, tuple[_SafeFrozenFrame | None, _SafeFrozenFrame]] = OrderedDict()
        self._tensor_base_cache: OrderedDict[tuple[str, tuple[str, ...] | None], _CachedTensorBase | None] = OrderedDict()
        self._chunk_clock_cache: OrderedDict[tuple[Any, ...], pd.DataFrame] = OrderedDict()
        self._expected_grid_cache: dict[int, tuple[pd.DataFrame, tuple[tuple[Any, Any], ...], tuple[str, tuple[str, ...]]]] = {}
        self._meta_cache: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._ro_col_tokens: dict[int, tuple[Any, int]] = {}
        self._ro_token_seq: int = 0
        self._meta_bytes: int = 0
        self._frames: list[tuple[_GateScope, Token[_GateScope | None]]] = []
        self.hits = self.misses = self.bypasses = self.evictions = self.baseline_hits = self.baseline_misses = 0
        self.meta_hits = self.meta_misses = self.meta_bypasses = self.meta_evictions = 0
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

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits, "misses": self.misses, "bypasses": self.bypasses, "evictions": self.evictions,
            "entries": len(self._bar_cache), "baseline_hits": self.baseline_hits, "baseline_misses": self.baseline_misses,
            "meta_hits": self.meta_hits, "meta_misses": self.meta_misses,
            "meta_bypasses": self.meta_bypasses, "meta_evictions": self.meta_evictions,
        }

    def clear(self) -> None:
        self._bar_cache.clear()
        self._baseline_cache.clear()
        self._tensor_base_cache.clear()
        self._chunk_clock_cache.clear()
        self._expected_grid_cache.clear()
        self._meta_cache.clear()
        self._ro_col_tokens.clear()
        self._meta_bytes = 0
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
    ) -> dict[str, frozenset[str]] | None:
        """Return cached session -> frozenset[str] pool membership for canonical dynamic-pool factors."""
        if not self._frames or (sig := (pool_sig if pool_sig is not None else _build_pool_signature(factor))) is None:
            return None
        storage_key = ("pool_members", sig)
        hit = self._meta_cache.get(storage_key)
        members, old_bytes = hit if hit is not None else ({}, 0)
        missing = [s for s in dict.fromkeys(sessions) if s not in members]
        if hit is not None and not missing:
            self._meta_cache.move_to_end(storage_key)
            return members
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
        return members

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
        if (clk := self._chunk_clock_cache.get(clock_key)) is not None:
            self._chunk_clock_cache.move_to_end(clock_key)
            return clk
        built = builder()
        if built.empty or not built.columns.is_unique:
            return built
        frozen = _SafeFrozenFrame.from_dataframe(built).checkout()
        self._chunk_clock_cache[clock_key] = frozen
        self._chunk_clock_cache.move_to_end(clock_key)
        if (sigs := _ro_expected_grid_buffers(frozen)) is not None and (info := _bbc_mod._hash_expected_grid(frozen)) is not None:
            self._expected_grid_cache[id(frozen)] = (frozen, sigs, info)
        while len(self._chunk_clock_cache) > self._max_entries:
            _, evicted = self._chunk_clock_cache.popitem(last=False)
            self._expected_grid_cache.pop(id(evicted), None)
        return frozen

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

    def _collect_live_bar_ro(self) -> tuple[dict[int, tuple[Any, bool]], dict[str, list[Any]], dict[str, list[Any]]]:
        verified_ro: dict[int, tuple[Any, bool]] = {}
        bars_by_col: dict[str, list[Any]] = {}
        grid_by_col: dict[str, list[Any]] = {}
        for entry in self._bar_cache.values():
            for frame, bucket in ((entry.bars, bars_by_col), (entry.grid, grid_by_col)):
                for name, data, has_mut in frame.columns:
                    if has_mut:
                        continue
                    verified_ro[id(data)] = (data, False)
                    if isinstance(inner := getattr(data, "_ndarray", None), np.ndarray):
                        verified_ro[id(inner)] = (data, False)
                    bucket.setdefault(name, []).append(data)
        return verified_ro, bars_by_col, grid_by_col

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
            frozen = _FrozenBarEntry(bars=_SafeFrozenFrame.from_dataframe(bars), grid=_SafeFrozenFrame.from_dataframe(grid), calendars=dict(calendars), pinned_refs=pinned_refs)
        except (TypeError, ValueError):
            self.bypasses += 1
            return bars, grid, calendars
        self.misses += 1
        self._bar_cache[cache_key] = frozen
        self._bar_cache.move_to_end(cache_key)
        while len(self._bar_cache) > self._max_entries:
            _, evicted_bar = self._bar_cache.popitem(last=False)
            for _, data, _ in evicted_bar.grid.columns:
                self._ro_col_tokens.pop(id(data), None)
            self.evictions += 1
        self.last_bar_cache_key = cache_key
        return frozen.checkout()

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
                _SafeFrozenFrame.from_dataframe(bars_src, verified_ro=verified_ro) if bars_src is not None else None,
                _SafeFrozenFrame.from_dataframe(grid_src, verified_ro=verified_ro),
            )
        except (TypeError, ValueError):
            return bars_out, grid_out
        self.baseline_misses += 1
        self._baseline_cache[cache_key] = pair
        self._baseline_cache.move_to_end(cache_key)
        while len(self._baseline_cache) > self._max_entries:
            self._baseline_cache.popitem(last=False)
        return (pair[0].checkout() if pair[0] is not None else None), pair[1].checkout()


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
    **verify_kwargs: Any,
) -> BatchCausalGateResult:
    """Run verify_factor_causality across same-slot/same-pool batches with shared read-only loads."""
    from backtest_and_analysis.evaluation.causal_gate import _run_two_stage_lockstep_wave, verify_factor_causality

    k = _validate_non_bool_int("batch_size", batch_size, 1)
    cap = _validate_non_bool_int("max_entries", max_entries, 1)
    meta_cap = _validate_non_bool_int("max_meta_entries", max_meta_entries, 1)
    meta_bytes_cap = _validate_non_bool_int("max_meta_cache_bytes", max_meta_cache_bytes, 1)
    factor_list = list(factors)
    totals = {
        "hits": 0, "misses": 0, "bypasses": 0, "evictions": 0, "entries": 0,
        "baseline_hits": 0, "baseline_misses": 0,
        "meta_hits": 0, "meta_misses": 0, "meta_bypasses": 0, "meta_evictions": 0,
        "batches": 0,
    }
    if not factor_list:
        return BatchCausalGateResult(results=[], by_name={}, stats={**totals, "factors": 0}, batches=0)
    groups: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
    for idx, factor in enumerate(factor_list):
        groups.setdefault(_batch_group_key(factor, idx), []).append((idx, factor))
    results: list[Any] = [None] * len(factor_list)
    for bucket in groups.values():
        for offset in range(0, len(bucket), k):
            chunk = bucket[offset : offset + k]
            with BatchSharedCausalGateContext(
                max_entries=cap, max_meta_entries=meta_cap, max_meta_cache_bytes=meta_bytes_cap,
            ) as ctx:
                solo: list[tuple[int, Any]] = []
                if len(chunk) >= 2:
                    for wave in _partition_distinct_waves(chunk):
                        if len(wave) >= 2:
                            solo.extend(_run_two_stage_lockstep_wave(ctx, wave, results, **verify_kwargs))
                        else:
                            solo.extend(wave)
                else:
                    solo.extend(chunk)
                for orig_idx, factor in solo:
                    results[orig_idx] = verify_factor_causality(factor, **verify_kwargs)
            for sk, sv in ctx.stats().items():
                totals[sk] += sv
            totals["batches"] += 1
    by_name = {str(getattr(f, "factor_name", f"factor_{i}")): results[i] for i, f in enumerate(factor_list)}
    return BatchCausalGateResult(results=results, by_name=by_name, stats={**totals, "factors": len(factor_list)}, batches=totals["batches"])


__all__ = ["BatchCausalGateResult", "BatchSharedCausalGateContext", "batch_verify_factor_causality", "get_active_batch_causal_gate_context"]
