"""Controlled local multiprocessing batch executor with attempts/ isolation."""
from __future__ import annotations

import concurrent.futures, concurrent.futures.process, math, multiprocessing as mp, os, pickle
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
from utils.data_store import connect_read_only
from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors
from utils.market_factor.attempt_publisher import AttemptPublishResult, AttemptPublisher, stage_factor_values_attempt
from utils.market_factor.schema import validate_factor_id
from utils.market_factor.store import MarketFactorValueStore
from utils.slots import CalendarSlot

DEFAULT_LOCAL_MAX_WORKERS, DEFAULT_WORKER_MEMORY_LIMIT_MB, MIN_WORKER_MEMORY_LIMIT_MB = 2, 3072, 64
REQUIRED_THREAD_ENV_VARS: tuple[str, ...] = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
WORKER_THREAD_ENV_VARS: tuple[str, ...] = REQUIRED_THREAD_ENV_VARS + ("VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS", "QUANT_DATA_STORE_THREADS")
_POOL_CRASH_ERRORS = (concurrent.futures.process.BrokenProcessPool, EOFError, OSError)
_TASK_RUNTIME_ERRORS = (ValueError, TypeError, KeyError, RuntimeError, OSError, LookupError, ArithmeticError, duckdb.Error)


def validate_max_workers(max_workers: Any) -> int:
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError(f"max_workers must be a positive integer (>= 1), got {max_workers!r}")
    return max_workers


def validate_worker_memory_limit_mb(worker_memory_limit_mb: Any) -> int:
    if isinstance(worker_memory_limit_mb, bool) or not isinstance(worker_memory_limit_mb, int) or worker_memory_limit_mb < MIN_WORKER_MEMORY_LIMIT_MB:
        raise ValueError(f"worker_memory_limit_mb must be an integer >= {MIN_WORKER_MEMORY_LIMIT_MB}, got {worker_memory_limit_mb!r}")
    return worker_memory_limit_mb


@dataclass(frozen=True)
class LocalMpBatchConfig:
    max_workers: int = DEFAULT_LOCAL_MAX_WORKERS; worker_memory_limit_mb: int = DEFAULT_WORKER_MEMORY_LIMIT_MB
    batch_size: int = 10; verify_causality: bool = True; causal_gate_kwargs: Mapping[str, Any] = field(default_factory=dict)
    force_recalculate: bool = False; retry_on_crash: bool = True; write_owner: str | None = None
    def __post_init__(self) -> None:
        validate_max_workers(self.max_workers); validate_worker_memory_limit_mb(self.worker_memory_limit_mb)
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size!r}")
        for flag in ("verify_causality", "force_recalculate", "retry_on_crash"):
            if not isinstance(getattr(self, flag), bool): raise ValueError(f"{flag} must be a bool")
        if self.write_owner is not None and (not isinstance(self.write_owner, str) or not self.write_owner.strip()):
            raise ValueError("write_owner must be a non-empty string or None")
    @property
    def duckdb_memory_limit(self) -> str: return f"{self.worker_memory_limit_mb}MB"


@dataclass(frozen=True)
class FactorBatchTask:
    factor_id: str; frequency: str; pool_key: str; payload: Any = None; revision_id: str | None = None
    def __post_init__(self) -> None:
        validate_factor_id(self.factor_id)
        if not isinstance(self.frequency, str) or not self.frequency.strip() or not isinstance(self.pool_key, str) or not self.pool_key.strip():
            raise ValueError("frequency and pool_key must be non-empty strings")


@dataclass(frozen=True)
class ShardExecutionReport:
    shard_idx: int; worker_pid: int; worker_env: dict[str, str | None]; staged_attempts: dict[str, str]
    failed_factors: tuple[dict[str, Any], ...]; retried: bool = False; captured_calendars: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LocalMpBatchResult:
    run_id: str; max_workers: int; worker_memory_limit_mb: int; write_owner: str; attempts_root: Path
    shards_executed: int; retried_shards: tuple[int, ...]; worker_reports: tuple[ShardExecutionReport, ...]
    publish_result: AttemptPublishResult | None; errors: tuple[dict[str, Any], ...]
    @property
    def ok(self) -> bool: return not self.errors and self.publish_result is not None


def _apply_worker_env(memory_limit_mb: int) -> None:
    for var in WORKER_THREAD_ENV_VARS: os.environ[var] = "1"
    os.environ["QUANT_DATA_STORE_MEMORY_LIMIT"] = f"{memory_limit_mb}MB"


@contextmanager
def _worker_thread_env(memory_limit_mb: int):
    keys = WORKER_THREAD_ENV_VARS + ("QUANT_DATA_STORE_MEMORY_LIMIT",)
    prev = {k: os.environ.get(k) for k in keys}; _apply_worker_env(memory_limit_mb)
    try: yield
    finally:
        for k, old in prev.items(): os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old)


def configure_worker_duckdb_connection(conn: duckdb.DuckDBPyConnection, *, memory_limit_mb: int) -> None:
    limit_mb = validate_worker_memory_limit_mb(memory_limit_mb)
    conn.execute("SET threads=1"); conn.execute("SET memory_limit=?", [f"{limit_mb}MB"])


def open_worker_readonly_duckdb(duckdb_path: str | Path, *, memory_limit_mb: int) -> duckdb.DuckDBPyConnection:
    limit_mb = validate_worker_memory_limit_mb(memory_limit_mb)
    conn = connect_read_only(duckdb_path)
    try: configure_worker_duckdb_connection(conn, memory_limit_mb=limit_mb)
    except (duckdb.Error, ValueError, RuntimeError):
        with suppress(duckdb.Error, OSError): conn.close()
        raise
    return conn


def route_factor_shards(tasks: Sequence[FactorBatchTask], *, max_workers: int, batch_size: int) -> list[list[tuple[int, FactorBatchTask]]]:
    """Group tasks by (frequency, pool_key) and split into bounded deterministic shards."""
    workers = validate_max_workers(max_workers)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    seen: set[str] = set(); groups: dict[tuple[str, str], list[tuple[int, FactorBatchTask]]] = {}
    for order_idx, task in enumerate(tasks, start=1):
        if not isinstance(task, FactorBatchTask): raise TypeError(f"Expected FactorBatchTask, got {type(task).__name__}")
        if task.factor_id in seen: raise ValueError(f"Duplicate factor_id in batch tasks: {task.factor_id!r}")
        seen.add(task.factor_id); groups.setdefault((task.frequency, task.pool_key), []).append((order_idx, task))
    shards: list[list[tuple[int, FactorBatchTask]]] = []
    for key in sorted(groups):
        bucket = groups[key]; step = min(batch_size, max(1, math.ceil(len(bucket) / workers)))
        shards.extend(bucket[i : i + step] for i in range(0, len(bucket), step))
    return shards


def _picklable_calendar(cal: Any) -> Any | None:
    if cal is None: return None
    cand: Any = {k: getattr(v, "default", v) for k, v in cal.items()} if isinstance(cal, Mapping) else getattr(cal, "default", cal)
    try: pickle.dumps(cand); return cand
    except (pickle.PicklingError, TypeError, AttributeError): return None


def _execute_shard_job(job: dict[str, Any]) -> ShardExecutionReport:
    mem_mb: int = job["worker_memory_limit_mb"]; _apply_worker_env(mem_mb)
    worker_env = {k: os.environ.get(k) for k in REQUIRED_THREAD_ENV_VARS}
    live_store = MarketFactorValueStore(job["store_root"])
    db_conn = open_worker_readonly_duckdb(job["duckdb_path"], memory_limit_mb=mem_mb) if job["duckdb_path"] else None
    factors, built, staged, failed, cals = [], [], {}, [], {}
    try:
        for task_order, task in job["shard_items"]:
            try: fac = job["factor_factory"](task, db_conn); factors.append(fac); built.append((task_order, task, fac))
            except _TASK_RUNTIME_ERRORS as exc: failed.append({"factor_id": task.factor_id, "stage": "init", "error": str(exc)})
        passed: list[tuple[int, FactorBatchTask, Any]] = []
        if built and job["verify_causality"]:
            vfn, gkw = job["verify_batch_fn"], dict(job["causal_gate_kwargs"])
            if vfn is not None:
                raw_gate = vfn([f for _, _, f in built], **gkw)
                gate_res = list(raw_gate.results) if hasattr(raw_gate, "results") else list(raw_gate)
                if len(gate_res) != len(built): raise ValueError(f"verify_batch_fn returned {len(gate_res)} results for {len(built)} factors")
            else: gate_res = [verify_factor_causality(f, **gkw) for _, _, f in built]
            for item, gres in zip(built, gate_res):
                if getattr(gres, "ok", False) is True and getattr(gres, "causal_passed", True) is not False: passed.append(item)
                else: failed.append({"factor_id": item[1].factor_id, "stage": "causal_gate", "error": str(getattr(gres, "failure_reason", None) or "causal_gate_rejected")})
        else: passed = built
        if passed:
            mat = batch_materialize_bar_factors([f for _, _, f in passed], batch_size=job["batch_size"], force_recalculate=job["force_recalculate"])
            for (task_order, task, fac), panel in zip(passed, mat.results):
                try:
                    art, cal = stage_factor_values_attempt(fac, live_store, attempts_root=Path(job["attempts_root"]), run_id=job["run_id"], attempt_seq=job["seq_offset"] + task_order, worker_id=job["worker_id"], factor_values=panel, factor_id=task.factor_id, revision_id=task.revision_id)
                    staged[task.factor_id] = art.attempt_id
                    if job["capture_calendars"] and (pcal := _picklable_calendar(cal)) is not None: cals[task.factor_id] = pcal
                except _TASK_RUNTIME_ERRORS as exc: failed.append({"factor_id": task.factor_id, "stage": "stage", "error": str(exc)})
    finally:
        for obj in (*factors, *([db_conn] if db_conn is not None else ())):
            if callable(close_fn := getattr(obj, "close", None)):
                with suppress(OSError, RuntimeError, ValueError, duckdb.Error): close_fn()
    return ShardExecutionReport(job["shard_idx"], os.getpid(), worker_env, staged, tuple(failed), job["retried"], cals)


def run_local_mp_batch(
    tasks: Sequence[FactorBatchTask], *, store: MarketFactorValueStore, run_id: str,
    factor_factory: Callable[[FactorBatchTask, Any], Any], config: LocalMpBatchConfig | None = None,
    attempts_root: str | Path | None = None, duckdb_path: str | Path | None = None,
    verify_batch_fn: Callable[..., Any] | None = None, calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
    calendars_by_factor: Mapping[str, CalendarSlot | Mapping[str, CalendarSlot]] | None = None,
) -> LocalMpBatchResult:
    """Execute factor shards locally (1w serial or spawn N-w) and commit via single publisher."""
    cfg = config if config is not None else LocalMpBatchConfig()
    if not isinstance(cfg, LocalMpBatchConfig) or not isinstance(store, MarketFactorValueStore):
        raise TypeError("config must be LocalMpBatchConfig and store must be MarketFactorValueStore")
    if not callable(factor_factory) or (verify_batch_fn is not None and not callable(verify_batch_fn)):
        raise TypeError("factor_factory must be callable and verify_batch_fn callable or None")
    if not isinstance(run_id, str) or not run_id.strip(): raise ValueError("run_id must be a non-empty string")
    validate_factor_id(run_id)
    owner = cfg.write_owner or store.write_owner or f"local-mp-{run_id}"
    resolved_attempts = Path(attempts_root).expanduser().resolve() if attempts_root is not None else store.attempts_root
    shards = route_factor_shards(tasks, max_workers=cfg.max_workers, batch_size=cfg.batch_size)
    if not shards:
        return LocalMpBatchResult(run_id, cfg.max_workers, cfg.worker_memory_limit_mb, owner, resolved_attempts, 0, (), (), None, ())
    base_job = {
        "factor_factory": factor_factory, "verify_batch_fn": verify_batch_fn, "verify_causality": cfg.verify_causality,
        "causal_gate_kwargs": dict(cfg.causal_gate_kwargs), "batch_size": cfg.batch_size, "force_recalculate": cfg.force_recalculate,
        "worker_memory_limit_mb": cfg.worker_memory_limit_mb, "store_root": str(store.root), "attempts_root": str(resolved_attempts),
        "run_id": run_id, "duckdb_path": (str(Path(duckdb_path).expanduser().resolve()) if duckdb_path is not None else None),
        "capture_calendars": (calendar is None and calendars_by_factor is None),
    }
    _job = lambda i, retry=False: {**base_job, "shard_idx": i, "shard_items": shards[i], "worker_id": f"{'retry_' if retry else ''}w{i:02d}", "seq_offset": len(tasks) if retry else 0, "retried": retry}
    _err = lambda sidx, stage, msg: [{"factor_id": t.factor_id, "shard_idx": sidx, "stage": stage, "error": msg} for _, t in shards[sidx]]
    reports_by_idx: dict[int, ShardExecutionReport] = {}; errors: list[dict[str, Any]] = []; crashed_indices, retried_indices = [], []
    with _worker_thread_env(cfg.worker_memory_limit_mb):
        if cfg.max_workers == 1:
            for sidx in range(len(shards)): reports_by_idx[sidx] = _execute_shard_job(_job(sidx))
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
                    except _TASK_RUNTIME_ERRORS as exc: errors.extend(_err(sidx, "worker", str(exc)))
            if crashed := sorted(set(crashed_indices) - set(reports_by_idx)):
                store.recover_uncommitted(write_owner=owner)
                for sidx in crashed:
                    if not cfg.retry_on_crash: errors.extend(_err(sidx, "worker_crash", "worker process terminated unexpectedly")); continue
                    retried_indices.append(sidx)
                    try:
                        with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx, initializer=_apply_worker_env, initargs=(cfg.worker_memory_limit_mb,)) as iso:
                            reports_by_idx[sidx] = iso.submit(_execute_shard_job, _job(sidx, retry=True)).result()
                    except (_POOL_CRASH_ERRORS + _TASK_RUNTIME_ERRORS) as exc:
                        store.recover_uncommitted(write_owner=owner); errors.extend(_err(sidx, "isolated_retry", f"worker crashed on isolated retry: {exc}"))
    ordered_reports = tuple(reports_by_idx[i] for i in sorted(reports_by_idx))
    staged_fids: list[str] = []; merged_cals: dict[str, Any] = dict(calendars_by_factor) if calendars_by_factor is not None else {}
    for rep in ordered_reports:
        staged_fids.extend(sorted(rep.staged_attempts)); errors.extend(rep.failed_factors)
        for fid, cal in rep.captured_calendars.items(): merged_cals.setdefault(fid, cal)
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
