"""Controlled local multiprocessing batch executor with attempts/ isolation."""
from __future__ import annotations

import concurrent.futures, concurrent.futures.process, math, multiprocessing as mp, os
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from backtest_and_analysis._local_mp_worker import (
    MIN_WORKER_MEMORY_LIMIT_MB, REQUIRED_THREAD_ENV_VARS, WORKER_THREAD_ENV_VARS,
    _PROCESS_RESOURCE_GUARD_LOCK, _TASK_RUNTIME_ERRORS,
    FactorBatchTask, ShardExecutionReport, _apply_worker_env, _execute_shard_job, _format_runtime_error,
    _worker_thread_limits, configure_worker_duckdb_connection, open_worker_readonly_duckdb,
    validate_positive_duration, validate_worker_memory_limit_mb,
)
from utils.market_factor.attempt_publisher import AttemptPublishResult, AttemptPublisher, cleanup_run_attempt_temps
from utils.market_factor.schema import validate_factor_id
from utils.market_factor.store import MarketFactorValueStore
from utils.slots import CalendarSlot

DEFAULT_LOCAL_MAX_WORKERS, DEFAULT_WORKER_MEMORY_LIMIT_MB = 2, 3072
_POOL_CRASH_ERRORS = (concurrent.futures.process.BrokenProcessPool, EOFError, OSError)
_IMBALANCE_PEAK_RATIO = 1.25
_MIN_PEAK_REDUCTION_RATIO = 0.15


def validate_max_workers(max_workers: Any) -> int:
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1: raise ValueError(f"max_workers must be a positive integer (>= 1), got {max_workers!r}")
    return max_workers


@dataclass(frozen=True)
class LocalMpBatchConfig:
    max_workers: int = DEFAULT_LOCAL_MAX_WORKERS; worker_memory_limit_mb: int = DEFAULT_WORKER_MEMORY_LIMIT_MB
    batch_size: int = 10; verify_causality: bool = True; causal_gate_kwargs: Mapping[str, Any] = field(default_factory=dict)
    force_recalculate: bool = False; retry_on_crash: bool = True; write_owner: str | None = None
    causal_gate_window_years: float | Literal["full"] | None = None

    def __post_init__(self) -> None:
        validate_max_workers(self.max_workers); validate_worker_memory_limit_mb(self.worker_memory_limit_mb)
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1: raise ValueError(f"batch_size must be a positive integer, got {self.batch_size!r}")
        for flag in ("verify_causality", "force_recalculate", "retry_on_crash"):
            if not isinstance(getattr(self, flag), bool): raise ValueError(f"{flag} must be a bool")
        if self.write_owner is not None and (not isinstance(self.write_owner, str) or not self.write_owner.strip()): raise ValueError("write_owner must be a non-empty string or None")
        key = "causal_gate_window_years"
        direct, nested = self.causal_gate_window_years, self.causal_gate_kwargs.get(key)
        if direct is not None or nested is not None:
            from backtest_and_analysis.evaluation.causal_gate import _normalize_gate_years

            years = _normalize_gate_years(direct if direct is not None else nested)
            if nested is not None and _normalize_gate_years(nested) != years:
                raise ValueError("Conflicting causal_gate_window_years in causal_gate_kwargs")
            object.__setattr__(self, key, years)
            object.__setattr__(self, "causal_gate_kwargs", {**self.causal_gate_kwargs, key: years})

    @property
    def duckdb_memory_limit(self) -> str: return f"{self.worker_memory_limit_mb}MB"
@dataclass(frozen=True)
class LocalMpBatchResult:
    run_id: str; max_workers: int; worker_memory_limit_mb: int; write_owner: str; attempts_root: Path
    shards_executed: int; retried_shards: tuple[int, ...]; worker_reports: tuple[ShardExecutionReport, ...]
    publish_result: AttemptPublishResult | None; errors: tuple[dict[str, Any], ...]
    @property
    def ok(self) -> bool: return not self.errors and self.publish_result is not None
@contextmanager
def _worker_thread_env(memory_limit_mb: int):
    keys = WORKER_THREAD_ENV_VARS + ("QUANT_DATA_STORE_MEMORY_LIMIT",)
    with _PROCESS_RESOURCE_GUARD_LOCK:
        prev = {k: os.environ.get(k) for k in keys}; _apply_worker_env(memory_limit_mb)
        try:
            with _worker_thread_limits():
                yield
        finally:
            for k, old in prev.items(): os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old)


def _resolve_task_weights(
    tasks: Sequence[FactorBatchTask],
    duration_hints: Mapping[str, float] | None,
) -> dict[str, float]:
    validated_hints: dict[str, float] = {}
    if duration_hints is not None:
        if not isinstance(duration_hints, Mapping):
            raise TypeError(f"duration_hints must be a Mapping or None, got {type(duration_hints).__name__}")
        for fid, raw_w in duration_hints.items():
            validated_hints[fid] = validate_positive_duration(raw_w, f"duration_hints[{fid!r}]")
    weights: dict[str, float] = {}
    for task in tasks:
        if task.factor_id in validated_hints:
            weights[task.factor_id] = validated_hints[task.factor_id]
        elif task.estimated_duration_s is not None:
            weights[task.factor_id] = validate_positive_duration(
                task.estimated_duration_s, f"estimated_duration_s[{task.factor_id!r}]",
            )
        else:
            weights[task.factor_id] = 1.0
    return weights


def _pack_group_lpt(
    bucket: Sequence[tuple[int, FactorBatchTask]],
    weights: Mapping[str, float],
    shard_count: int,
    batch_size: int,
) -> list[tuple[float, list[tuple[int, FactorBatchTask]]]]:
    if shard_count == 1:
        items = list(bucket)
        return [(math.fsum(weights[t.factor_id] for _, t in items), items)]
    bins: list[list[tuple[int, FactorBatchTask]]] = [[] for _ in range(shard_count)]
    loads: list[float] = [0.0] * shard_count
    for item in sorted(bucket, key=lambda entry: (-weights[entry[1].factor_id], entry[0])):
        best_idx = min(
            (i for i in range(shard_count) if len(bins[i]) < batch_size),
            key=lambda i: (loads[i], len(bins[i]), i),
        )
        bins[best_idx].append(item)
        loads[best_idx] = math.fsum(weights[t.factor_id] for _, t in bins[best_idx])
    packed: list[tuple[float, list[tuple[int, FactorBatchTask]]]] = []
    for items in bins:
        items.sort(key=lambda entry: entry[0])
        packed.append((math.fsum(weights[t.factor_id] for _, t in items), items))
    return packed


def _lpt_makespan(shard_weights: Sequence[float], workers: int) -> float:
    if not shard_weights:
        return 0.0
    worker_loads = [0.0] * min(workers, len(shard_weights))
    for w in sorted(shard_weights, reverse=True):
        idx = min(range(len(worker_loads)), key=worker_loads.__getitem__)
        worker_loads[idx] += w
    return max(worker_loads)


def route_factor_shards(
    tasks: Sequence[FactorBatchTask],
    *,
    max_workers: int,
    batch_size: int,
    duration_hints: Mapping[str, float] | None = None,
) -> list[list[tuple[int, FactorBatchTask]]]:
    """Group tasks by homogeneous source key and split with anti-shattering bounded LPT packing."""
    workers = validate_max_workers(max_workers)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    seen: set[str] = set()
    groups: dict[tuple[str, str, str, str], list[tuple[int, FactorBatchTask]]] = {}
    for order_idx, task in enumerate(tasks, start=1):
        if not isinstance(task, FactorBatchTask):
            raise TypeError(f"Expected FactorBatchTask, got {type(task).__name__}")
        if task.factor_id in seen:
            raise ValueError(f"Duplicate factor_id in batch tasks: {task.factor_id!r}")
        seen.add(task.factor_id)
        key = (task.frequency, task.pool_key, task.data_revision or "", task.adjustment_key or "")
        groups.setdefault(key, []).append((order_idx, task))
    weights = _resolve_task_weights(tasks, duration_hints)
    if not groups:
        return []

    sorted_keys = sorted(groups)
    shard_counts = {key: math.ceil(len(groups[key]) / batch_size) for key in sorted_keys}
    packed_by_key = {key: _pack_group_lpt(groups[key], weights, shard_counts[key], batch_size) for key in sorted_keys}

    # Ensure parallelism floor min(workers, len(tasks)) without splitting every group blindly.
    min_total_shards = min(workers, len(tasks))
    total_shards = sum(shard_counts.values())
    while total_shards < min_total_shards:
        best: tuple[tuple[float, float, int], tuple[str, str, str, str], list[tuple[float, list[tuple[int, FactorBatchTask]]]]] | None = None
        for key_idx, key in enumerate(sorted_keys):
            if shard_counts[key] >= len(groups[key]):
                continue
            cur_peak = max(w for w, _ in packed_by_key[key])
            trial = _pack_group_lpt(groups[key], weights, shard_counts[key] + 1, batch_size)
            rank = (cur_peak, cur_peak - max(w for w, _ in trial), -key_idx)
            if best is None or rank > best[0]:
                best = (rank, key, trial)
        if best is None:
            break
        shard_counts[best[1]] += 1
        packed_by_key[best[1]] = best[2]
        total_shards += 1

    # Split overweight homogeneous groups only when doing so meaningfully lowers global LPT makespan.
    if workers > 1:
        total_weight = math.fsum(weights.values())
        peak_threshold = (total_weight / workers) * _IMBALANCE_PEAK_RATIO
        best_makespan = _lpt_makespan([w for p in packed_by_key.values() for w, _ in p], workers)
        best_packed = dict(packed_by_key)
        while True:
            cand: tuple[tuple[float, float, int], tuple[str, str, str, str], list[tuple[float, list[tuple[int, FactorBatchTask]]]]] | None = None
            for key_idx, key in enumerate(sorted_keys):
                if shard_counts[key] >= len(groups[key]):
                    continue
                cur_peak = max(w for w, _ in packed_by_key[key])
                if cur_peak <= peak_threshold:
                    continue
                trial = _pack_group_lpt(groups[key], weights, shard_counts[key] + 1, batch_size)
                peak_drop = cur_peak - max(w for w, _ in trial)
                if peak_drop < cur_peak * _MIN_PEAK_REDUCTION_RATIO:
                    continue
                rank = (cur_peak, peak_drop, -key_idx)
                if cand is None or rank > cand[0]:
                    cand = (rank, key, trial)
            if cand is None:
                break
            shard_counts[cand[1]] += 1
            packed_by_key[cand[1]] = cand[2]
            new_makespan = _lpt_makespan([w for p in packed_by_key.values() for w, _ in p], workers)
            if new_makespan <= best_makespan * (1.0 - _MIN_PEAK_REDUCTION_RATIO):
                best_makespan = new_makespan
                best_packed = dict(packed_by_key)
        packed_by_key = best_packed

    dispatched: list[tuple[float, tuple[str, str, str, str], int, list[tuple[int, FactorBatchTask]]]] = []
    for key in sorted_keys:
        for shard_weight, shard_items in packed_by_key[key]:
            dispatched.append((shard_weight, key, shard_items[0][0], shard_items))
    dispatched.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    return [entry[3] for entry in dispatched]


def run_local_mp_batch(
    tasks: Sequence[FactorBatchTask], *, store: MarketFactorValueStore, run_id: str,
    factor_factory: Callable[[FactorBatchTask, Any], Any], config: LocalMpBatchConfig | None = None,
    attempts_root: str | Path | None = None, duckdb_path: str | Path | None = None,
    verify_batch_fn: Callable[..., Any] | None = None, calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
    calendars_by_factor: Mapping[str, CalendarSlot | Mapping[str, CalendarSlot]] | None = None,
    duration_hints: Mapping[str, float] | None = None,
) -> LocalMpBatchResult:
    """Execute factor shards locally (1w serial or spawn N-w) and commit via single publisher."""
    cfg = config if config is not None else LocalMpBatchConfig()
    if not isinstance(cfg, LocalMpBatchConfig) or not isinstance(store, MarketFactorValueStore): raise TypeError("config must be LocalMpBatchConfig and store must be MarketFactorValueStore")
    if not callable(factor_factory) or (verify_batch_fn is not None and not callable(verify_batch_fn)): raise TypeError("factor_factory must be callable and verify_batch_fn callable or None")
    if not isinstance(run_id, str) or not run_id.strip(): raise ValueError("run_id must be a non-empty string")
    validate_factor_id(run_id)
    owner = cfg.write_owner or store.write_owner or f"local-mp-{run_id}"
    resolved_attempts = Path(attempts_root).expanduser().resolve() if attempts_root is not None else store.attempts_root
    shards = route_factor_shards(tasks, max_workers=cfg.max_workers, batch_size=cfg.batch_size, duration_hints=duration_hints)
    if not shards: return LocalMpBatchResult(run_id, cfg.max_workers, cfg.worker_memory_limit_mb, owner, resolved_attempts, 0, (), (), None, ())
    explicit_cals: dict[str, Any] = dict(calendars_by_factor) if calendars_by_factor is not None else {}
    base_job = {
        "factor_factory": factor_factory, "verify_batch_fn": verify_batch_fn, "verify_causality": cfg.verify_causality,
        "causal_gate_kwargs": dict(cfg.causal_gate_kwargs), "batch_size": cfg.batch_size, "force_recalculate": cfg.force_recalculate,
        "worker_memory_limit_mb": cfg.worker_memory_limit_mb, "store_root": str(store.root), "attempts_root": str(resolved_attempts),
        "run_id": run_id, "duckdb_path": (str(Path(duckdb_path).expanduser().resolve()) if duckdb_path is not None else None),
        "capture_calendars": (calendar is None), "skip_cal_fids": frozenset(explicit_cals),
    }
    _job = lambda i, retry=False: {**base_job, "shard_idx": i, "shard_items": shards[i], "worker_id": f"{'retry_' if retry else ''}w{i:02d}", "seq_offset": len(tasks) if retry else 0, "retried": retry}
    _err = lambda sidx, stage, msg: [{"factor_id": t.factor_id, "shard_idx": sidx, "stage": stage, "error": msg} for _, t in shards[sidx]]
    reports_by_idx: dict[int, ShardExecutionReport] = {}; errors: list[dict[str, Any]] = []; crashed_indices, retried_indices = [], []
    with _worker_thread_env(cfg.worker_memory_limit_mb):
        if cfg.max_workers == 1:
            for sidx in range(len(shards)):
                try: reports_by_idx[sidx] = _execute_shard_job(_job(sidx))
                except _TASK_RUNTIME_ERRORS as exc: errors.extend(_err(sidx, "worker", _format_runtime_error(exc)))
        else:
            mp_ctx = mp.get_context("spawn"); futures: dict[concurrent.futures.Future[ShardExecutionReport], int] = {}
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(cfg.max_workers, len(shards)), mp_context=mp_ctx, initializer=_apply_worker_env, initargs=(cfg.worker_memory_limit_mb,)) as ex:
                for sidx in range(len(shards)):
                    try: futures[ex.submit(_execute_shard_job, _job(sidx))] = sidx
                    except _POOL_CRASH_ERRORS: crashed_indices.extend(range(sidx, len(shards))); break
                for fut in concurrent.futures.as_completed(futures):
                    sidx = futures[fut]
                    try: reports_by_idx[sidx] = fut.result()
                    except _POOL_CRASH_ERRORS: crashed_indices.append(sidx)
                    except _TASK_RUNTIME_ERRORS as exc: errors.extend(_err(sidx, "worker", _format_runtime_error(exc)))
            if crashed := sorted(set(crashed_indices) - set(reports_by_idx)):
                store.recover_uncommitted(write_owner=owner); cleanup_run_attempt_temps(resolved_attempts, run_id)
                for sidx in crashed:
                    if not cfg.retry_on_crash: errors.extend(_err(sidx, "worker_crash", "worker process terminated unexpectedly")); continue
                    retried_indices.append(sidx)
                    try:
                        with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx, initializer=_apply_worker_env, initargs=(cfg.worker_memory_limit_mb,)) as iso:
                            reports_by_idx[sidx] = iso.submit(_execute_shard_job, _job(sidx, retry=True)).result()
                    except (_POOL_CRASH_ERRORS + _TASK_RUNTIME_ERRORS) as exc:
                        store.recover_uncommitted(write_owner=owner); cleanup_run_attempt_temps(resolved_attempts, run_id)
                        errors.extend(_err(sidx, "isolated_retry", f"worker crashed on isolated retry: {exc}"))
    ordered_reports = tuple(reports_by_idx[i] for i in sorted(reports_by_idx))
    staged_fids: list[str] = []; merged_cals: dict[str, Any] = dict(explicit_cals)
    for rep in ordered_reports:
        staged_fids.extend(sorted(rep.staged_attempts)); errors.extend(rep.failed_factors)
        for fid, cal in rep.captured_calendars.items(): merged_cals.setdefault(fid, cal)
    if staged_fids and calendar is None and (missing_cals := [fid for fid in staged_fids if merged_cals.get(fid) is None]):
        raise ValueError(f"Missing calendar for staged factor(s): {missing_cals}")
    publish_result = (
        AttemptPublisher(store, attempts_root=resolved_attempts, write_owner=owner).publish_run(run_id, calendar=calendar, calendars_by_factor=(merged_cals or None), expected_factor_ids=staged_fids)
        if staged_fids else (store.recover_uncommitted(write_owner=owner), None)[1]
    )
    return LocalMpBatchResult(run_id, cfg.max_workers, cfg.worker_memory_limit_mb, owner, resolved_attempts, len(shards), tuple(retried_indices), ordered_reports, publish_result, tuple(errors))


__all__ = [
    "DEFAULT_LOCAL_MAX_WORKERS", "DEFAULT_WORKER_MEMORY_LIMIT_MB", "FactorBatchTask", "LocalMpBatchConfig", "LocalMpBatchResult",
    "MIN_WORKER_MEMORY_LIMIT_MB", "REQUIRED_THREAD_ENV_VARS", "ShardExecutionReport", "WORKER_THREAD_ENV_VARS",
    "configure_worker_duckdb_connection", "open_worker_readonly_duckdb", "route_factor_shards", "run_local_mp_batch",
    "validate_max_workers", "validate_worker_memory_limit_mb",
]
