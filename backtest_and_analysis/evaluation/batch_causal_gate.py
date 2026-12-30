"""Read-only shared cold causal gate context and batch verification entry point."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any

import pandas as pd

from utils.factor_base import FactorBase
from utils.factor_core import intraday_streaming
from utils.slots.batch_bar_context import (
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_ENTRIES, _FrozenBarEntry, _SafeFrozenFrame,
    _batch_group_key, _build_shared_bar_key, _validate_non_bool_int,
)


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
        self._bar_cache.clear(); self._baseline_cache.clear(); self.last_bar_cache_key = None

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
            key_info := _build_shared_bar_key(factor, expected=expected, as_of=as_of, adjust_signal=adjust_signal)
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
        try:
            pair = (_SafeFrozenFrame.from_dataframe(bars_out) if bars_out is not None else None, _SafeFrozenFrame.from_dataframe(grid_out))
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


def _two_stage_subgroup_key(factor: Any, verify_kwargs: dict[str, Any]) -> tuple[Any, ...] | None:
    """Group structurally compatible two-stage 5min->1d factors without invoking factor hooks."""
    if (
        not getattr(getattr(factor, "_frequency_route", None), "bar_grid", False)
        or not intraday_streaming.is_intraday_to_daily_bar_slot(factor)
        or not intraday_streaming.factor_supports_two_stage_intraday(factor)
        or getattr(factor, "CAUSAL_VECTORIZED", None) is False
        or (isinstance(factor, FactorBase) and type(factor)._fetch_market_bars is not FactorBase._fetch_market_bars)
        or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
    ):
        return None
    req_raw = verify_kwargs.get("requested_mode")
    req = str(req_raw if req_raw is not None else getattr(factor, "slot_execution_mode", "auto"))
    if req not in ("auto", "vectorized"):
        return None
    try:
        chunk_sessions = intraday_streaming.resolve_intraday_chunk_sessions(factor)
    except (ValueError, TypeError):
        return None
    return (chunk_sessions, id(getattr(getattr(factor, "slot", None), "calendar", None)), req, bool(getattr(factor, "pit_enabled", False)))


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
                ts_groups: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
                solo: list[tuple[int, Any]] = []
                for orig_idx, factor in chunk:
                    if len(chunk) >= 2 and (sk := _two_stage_subgroup_key(factor, verify_kwargs)) is not None:
                        ts_groups.setdefault(sk, []).append((orig_idx, factor))
                    else:
                        solo.append((orig_idx, factor))
                for members in ts_groups.values():
                    for wave in _partition_distinct_waves(members):
                        if len(wave) >= 2:
                            solo.extend(_run_two_stage_lockstep_wave(ctx, wave, results, **verify_kwargs))
                        else:
                            solo.extend(wave)
                for orig_idx, factor in solo:
                    results[orig_idx] = verify_factor_causality(factor, **verify_kwargs)
            for sk, sv in ctx.stats().items():
                totals[sk] += sv
            totals["batches"] += 1
    by_name = {str(getattr(f, "factor_name", f"factor_{i}")): results[i] for i, f in enumerate(factor_list)}
    return BatchCausalGateResult(results=results, by_name=by_name, stats={**totals, "factors": len(factor_list)}, batches=totals["batches"])


__all__ = ["BatchCausalGateResult", "BatchSharedCausalGateContext", "batch_verify_factor_causality", "get_active_batch_causal_gate_context"]
