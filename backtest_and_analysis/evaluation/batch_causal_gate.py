"""Read-only shared cold causal gate context and batch verification entry point."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from utils.factor_base import FactorBase
from utils.slots import batch_bar_context as _bbc_mod
from utils.slots.batch_bar_context import (
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_ENTRIES, _FrozenBarEntry, _SafeFrozenFrame,
    _batch_group_key, _build_shared_bar_key, _is_ro_buffer_chain, _ro_expected_grid_buffers, _validate_non_bool_int,
)
from utils.slots.intraday_tensor_stage1 import _CachedTensorBase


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

    def __init__(self, *, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self._max_entries = _validate_non_bool_int("max_entries", max_entries, 1)
        self._bar_cache: OrderedDict[str, _FrozenBarEntry] = OrderedDict()
        self._baseline_cache: OrderedDict[str, tuple[_SafeFrozenFrame | None, _SafeFrozenFrame]] = OrderedDict()
        self._tensor_base_cache: OrderedDict[tuple[str, tuple[str, ...] | None], _CachedTensorBase | None] = OrderedDict()
        self._chunk_clock_cache: OrderedDict[tuple[Any, ...], pd.DataFrame] = OrderedDict()
        self._expected_grid_cache: dict[int, tuple[pd.DataFrame, tuple[tuple[Any, Any], ...], tuple[str, tuple[str, ...]]]] = {}
        self._frames: list[tuple[_GateScope, Token[_GateScope | None]]] = []
        self.hits = self.misses = self.bypasses = self.evictions = self.baseline_hits = self.baseline_misses = 0
        self.last_bar_cache_key: str | None = None

    @property
    def max_entries(self) -> int: return self._max_entries
    @property
    def entries(self) -> int: return len(self._bar_cache)

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits, "misses": self.misses, "bypasses": self.bypasses, "evictions": self.evictions,
            "entries": len(self._bar_cache), "baseline_hits": self.baseline_hits, "baseline_misses": self.baseline_misses,
        }

    def clear(self) -> None:
        self._bar_cache.clear()
        self._baseline_cache.clear()
        self._tensor_base_cache.clear()
        self._chunk_clock_cache.clear()
        self._expected_grid_cache.clear()
        self.last_bar_cache_key = None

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
            self._bar_cache.popitem(last=False); self.evictions += 1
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
    factors: Sequence[Any], *, batch_size: int = DEFAULT_BATCH_SIZE, max_entries: int = DEFAULT_MAX_ENTRIES, **verify_kwargs: Any,
) -> BatchCausalGateResult:
    """Run verify_factor_causality across same-slot/same-pool batches with shared read-only loads."""
    from backtest_and_analysis.evaluation.causal_gate import _run_two_stage_lockstep_wave, verify_factor_causality

    k, cap, factor_list = _validate_non_bool_int("batch_size", batch_size, 1), _validate_non_bool_int("max_entries", max_entries, 1), list(factors)
    totals = {"hits": 0, "misses": 0, "bypasses": 0, "evictions": 0, "entries": 0, "baseline_hits": 0, "baseline_misses": 0, "batches": 0}
    if not factor_list:
        return BatchCausalGateResult(results=[], by_name={}, stats={**totals, "factors": 0}, batches=0)
    groups: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
    for idx, factor in enumerate(factor_list):
        groups.setdefault(_batch_group_key(factor, idx), []).append((idx, factor))
    results: list[Any] = [None] * len(factor_list)
    for bucket in groups.values():
        for offset in range(0, len(bucket), k):
            chunk = bucket[offset : offset + k]
            with BatchSharedCausalGateContext(max_entries=cap) as ctx:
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
