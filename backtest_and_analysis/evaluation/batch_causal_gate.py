"""Read-only shared cold causal gate context and batch verification entry point."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from utils.data_store import SideChannelDbReadError, side_channel_db_guard
from utils.factor_base import FactorBase
from utils.factor_core import intraday_streaming, slot_execution_mode
from utils.session_calendar import pin_overrides_cache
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
    if (
        not getattr(getattr(factor, "_frequency_route", None), "bar_grid", False)
        or not intraday_streaming.is_intraday_to_daily_bar_slot(factor)
        or not intraday_streaming.factor_supports_two_stage_intraday(factor)
        or getattr(factor, "CAUSAL_VECTORIZED", None) is False
        or (isinstance(factor, FactorBase) and type(factor)._fetch_market_bars is not FactorBase._fetch_market_bars)
        or getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None)
    ):
        return None
    req = str(verify_kwargs.get("requested_mode") or getattr(factor, "slot_execution_mode", "auto"))
    if req not in ("auto", "vectorized"):
        return None
    try:
        chunk_sessions = intraday_streaming.resolve_intraday_chunk_sessions(factor)
    except (ValueError, TypeError):
        return None
    return (chunk_sessions, id(getattr(getattr(factor, "slot", None), "calendar", None)), req, bool(getattr(factor, "pit_enabled", False)))


@pin_overrides_cache()
def _run_two_stage_chunk_outer(
    ctx: BatchSharedCausalGateContext, members: Sequence[tuple[int, Any]], results: list[Any], verify_kwargs: dict[str, Any],
) -> list[tuple[int, Any]]:
    """Drive >=2 two-stage 5min->1d cold gates lockstep chunk-by-chunk with O(1) chunk memory."""
    from backtest_and_analysis.evaluation import causal_gate as cg
    from utils.contracts.factor_bridge import bar_factor_frame
    from utils.price_adjustment import PRICE_ADJUSTED_ATTR

    n_trunc, n_pit = int(verify_kwargs.get("n_truncations", 3)), int(verify_kwargs.get("n_pit_samples", 5))
    seed, rtol, atol = int(verify_kwargs.get("seed", 42)), float(verify_kwargs.get("rtol", 1e-10)), float(verify_kwargs.get("atol", 1e-12))
    use_cache, cache_dir_kw = bool(verify_kwargs.get("use_cache", True)), verify_kwargs.get("cache_dir")
    cg._validate_causal_gate_args(on_failure=str(verify_kwargs.get("on_failure", "reject")), n_truncations=n_trunc, n_pit_samples=n_pit, rtol=rtol, atol=atol)

    tasks: list[dict[str, Any]] = []
    fallback: list[tuple[int, Any]] = []
    for orig_idx, f in members:
        has_pit_fb, uses_adj = slot_execution_mode.supports_pit_replay_fallback(f), slot_execution_mode.uses_factor_adjusted_pricing(f)
        is_dyn = not has_pit_fb or uses_adj
        spec_ok, chunk_spec = cg._extract_prepared_stock_chunk_spec(f) if is_dyn else (True, None)
        rebal_ok, rebal_spec = cg._extract_rebalance_pool_spec(f)
        if (is_dyn and cg._panel_or_dynamic_bar_precheck(f, bar_grid=True) is not None) or not spec_ok or chunk_spec is not None or not rebal_ok or rebal_spec is not None:
            fallback.append((orig_idx, f)); continue
        if use_cache and (cache_dir_kw if cache_dir_kw is not None else getattr(f, "cache_dir", None)) is not None:
            tok = cg._TWO_STAGE_OUTCOME_OVERRIDE.set(cg._CACHE_PROBE_ONLY)
            try:
                results[orig_idx] = cg.verify_factor_causality(f, **verify_kwargs)
                continue
            except cg._CacheProbeMiss:
                pass
            finally:
                cg._TWO_STAGE_OUTCOME_OVERRIDE.reset(tok)
        tasks.append(dict(
            orig_idx=orig_idx, factor=f, is_dyn=is_dyn,
            state={"diff": None, "nan": 0, "reason": None, "samples": [], "truncation": {}, "pit": {}, "probes": {}},
            tripped=False, tampered=False, outcome=None, token=None, saved=None, adapter=None, adapter_cache=None, gen=None,
        ))
    if len(tasks) < 2:
        return [*fallback, *((t["orig_idx"], t["factor"]) for t in tasks)]

    _DONE = object()

    def _step(task: dict[str, Any]) -> None:
        f = task["factor"]
        try:
            with side_channel_db_guard() as sg, slot_execution_mode._causal_probe_context(f), cg._guard_side_channel_db_reads(f, sg), cg._guard_contract_attrs(f):
                try:
                    task["token"] = next(task["gen"])
                    if sg.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                except StopIteration as done:
                    if sg.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")
                    task["outcome"], task["token"] = done.value, _DONE
        except SideChannelDbReadError:
            task["tripped"], task["token"] = True, _DONE
        except cg._InputAttrsTamperedError:
            task["tampered"], task["token"] = True, _DONE

    try:
        for t in tasks:
            f = t["factor"]
            t["saved"] = cg._snapshot_factor_state(f)
            adp = getattr(f, "_duckdb_adapter", None) or getattr(getattr(getattr(f, "slot", None), "bar_feed", None), "adapter", None)
            t["adapter"], t["adapter_cache"] = adp, getattr(adp, "use_cache", None)
            f.cache_dir = None
            if not use_cache:
                f.use_duckdb_cache = False; f._batch_shared_data = None
                if t["adapter_cache"] is not None: adp.use_cache = False
            pit_en = cg._effective_pit_enabled(f) if t["is_dyn"] else False
            t["gen"] = cg._verify_two_stage_intraday_bar_factor_gen(
                f, state=t["state"], n_truncations=n_trunc, n_pit_samples=n_pit, rng=np.random.default_rng(seed),
                pit_enabled=pit_en, pit_factor_col=cg._gate_pit_factor_column(f), rtol=rtol, atol=atol,
                bar_factor_frame=bar_factor_frame, price_adjusted_attr=PRICE_ADJUSTED_ATTR, _chunk_barrier=True,
            )
            _step(t)
        while any(isinstance(t["token"], int) for t in tasks):
            cur = min(t["token"] for t in tasks if isinstance(t["token"], int))
            for t in tasks:
                if t["token"] == cur: _step(t)
            ctx.clear()
        for t in tasks:
            if t["token"] is not _DONE: _step(t)
    finally:
        for t in tasks:
            if t["gen"] is not None: t["gen"].close()
            if not use_cache and t["adapter"] is not None and t["adapter_cache"] is not None:
                t["adapter"].use_cache = t["adapter_cache"]
            if t["saved"] is not None:
                cg._restore_factor_state(t["factor"], t["saved"])

    for t in tasks:
        tok = cg._TWO_STAGE_OUTCOME_OVERRIDE.set((t["outcome"], t["state"], t["tripped"], t["tampered"]))
        try:
            results[t["orig_idx"]] = cg.verify_factor_causality(t["factor"], **verify_kwargs)
        finally:
            cg._TWO_STAGE_OUTCOME_OVERRIDE.reset(tok)
    return fallback


def batch_verify_factor_causality(
    factors: Sequence[Any], *, batch_size: int = DEFAULT_BATCH_SIZE, max_entries: int = DEFAULT_MAX_ENTRIES, **verify_kwargs: Any,
) -> BatchCausalGateResult:
    """Run verify_factor_causality across same-slot/same-pool batches with shared read-only loads."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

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
                    if len(members) >= 2:
                        solo.extend(_run_two_stage_chunk_outer(ctx, members, results, verify_kwargs))
                    else:
                        solo.extend(members)
                for orig_idx, factor in solo:
                    results[orig_idx] = verify_factor_causality(factor, **verify_kwargs)
            for sk, sv in ctx.stats().items():
                totals[sk] += sv
            totals["batches"] += 1
    by_name = {str(getattr(f, "factor_name", f"factor_{i}")): results[i] for i, f in enumerate(factor_list)}
    return BatchCausalGateResult(results=results, by_name=by_name, stats={**totals, "factors": len(factor_list)}, batches=totals["batches"])


__all__ = ["BatchCausalGateResult", "BatchSharedCausalGateContext", "batch_verify_factor_causality", "get_active_batch_causal_gate_context"]
