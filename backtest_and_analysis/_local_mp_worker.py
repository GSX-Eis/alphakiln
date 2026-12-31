"""Lightweight spawn-worker runtime for local_mp_batch (avoids analysis_runner/__init__ eager imports)."""
from __future__ import annotations

import ctypes, math, os, pickle, shutil, sys, threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from numbers import Real
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
from threadpoolctl import threadpool_limits as _threadpool_limits
try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]
from utils.data_store import connect_read_only
from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors
from utils.market_factor.attempt_publisher import stage_factor_values_attempt
from utils.market_factor.schema import validate_factor_id
from utils.market_factor.store import MarketFactorValueStore

MIN_WORKER_MEMORY_LIMIT_MB = 64
REQUIRED_THREAD_ENV_VARS: tuple[str, ...] = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
WORKER_THREAD_ENV_VARS: tuple[str, ...] = REQUIRED_THREAD_ENV_VARS + ("VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS", "QUANT_DATA_STORE_THREADS")
_TASK_RUNTIME_ERRORS = (ValueError, TypeError, KeyError, RuntimeError, OSError, LookupError, ArithmeticError, MemoryError, duckdb.Error)
_PROCESS_RESOURCE_GUARD_LOCK = threading.RLock()


class _DarwinMallocStats(ctypes.Structure):
    _fields_ = [
        ("blocks_in_use", ctypes.c_uint32), ("size_in_use", ctypes.c_size_t),
        ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t),
    ]


_DARWIN_MALLOC_STATS_FN: Any = None


def _read_darwin_malloc_in_use_bytes() -> int | None:
    global _DARWIN_MALLOC_STATS_FN
    if sys.platform != "darwin":
        return None
    try:
        if _DARWIN_MALLOC_STATS_FN is None:
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            fn = libc.malloc_zone_statistics
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DarwinMallocStats)]
            fn.restype = None
            _DARWIN_MALLOC_STATS_FN = fn
        stats = _DarwinMallocStats()
        _DARWIN_MALLOC_STATS_FN(None, ctypes.byref(stats))
        return int(stats.size_in_use)
    except (OSError, AttributeError, ValueError):
        return None


def validate_worker_memory_limit_mb(worker_memory_limit_mb: Any) -> int:
    if isinstance(worker_memory_limit_mb, bool) or not isinstance(worker_memory_limit_mb, int) or worker_memory_limit_mb < MIN_WORKER_MEMORY_LIMIT_MB:
        raise ValueError(f"worker_memory_limit_mb must be an integer >= {MIN_WORKER_MEMORY_LIMIT_MB}, got {worker_memory_limit_mb!r}")
    return worker_memory_limit_mb


def validate_positive_duration(value: Any, name: str = "duration") -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return out


@dataclass(frozen=True)
class FactorBatchTask:
    factor_id: str
    frequency: str
    pool_key: str
    payload: Any = None
    revision_id: str | None = None
    data_revision: str | None = None
    adjustment_key: str | None = None
    estimated_duration_s: float | None = None

    def __post_init__(self) -> None:
        validate_factor_id(self.factor_id)
        if not isinstance(self.frequency, str) or not self.frequency.strip() or not isinstance(self.pool_key, str) or not self.pool_key.strip():
            raise ValueError("frequency and pool_key must be non-empty strings")
        for opt_name in ("data_revision", "adjustment_key"):
            val = getattr(self, opt_name)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(f"{opt_name} must be a non-empty string or None")
        if self.estimated_duration_s is not None:
            validate_positive_duration(self.estimated_duration_s, "estimated_duration_s")


@dataclass(frozen=True)
class ShardExecutionReport:
    shard_idx: int; worker_pid: int; worker_env: dict[str, str | None]; staged_attempts: dict[str, str]
    failed_factors: tuple[dict[str, Any], ...]; retried: bool = False; captured_calendars: dict[str, Any] = field(default_factory=dict)


def _apply_worker_env(memory_limit_mb: int) -> None:
    for var in WORKER_THREAD_ENV_VARS: os.environ[var] = "1"
    os.environ["QUANT_DATA_STORE_MEMORY_LIMIT"] = f"{memory_limit_mb}MB"


@contextmanager
def _worker_thread_limits() -> Iterator[None]:
    """Clamp already-loaded BLAS/OpenMP and PyArrow thread pools to 1 thread, restoring on exit."""
    with _PROCESS_RESOURCE_GUARD_LOCK:
        prev_pa_cpu, prev_pa_io = pa.cpu_count(), pa.io_thread_count()
        with ExitStack() as stack:
            stack.enter_context(_threadpool_limits(limits=1))
            with suppress(OSError, ValueError, RuntimeError):
                pa.set_cpu_count(1)
                pa.set_io_thread_count(1)
            try:
                yield
            finally:
                with suppress(OSError, ValueError, RuntimeError):
                    pa.set_cpu_count(prev_pa_cpu)
                    pa.set_io_thread_count(prev_pa_io)


def _read_linux_vm_size_bytes() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmSize:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        unit = parts[2].lower() if len(parts) >= 3 else "kb"
                        mult = 1024 if unit == "kb" else (1024 * 1024 if unit == "mb" else 1)
                        return int(parts[1]) * mult
    except (OSError, ValueError):
        return None
    return None


@contextmanager
def _worker_memory_limit(memory_limit_mb: int) -> Iterator[Callable[[], None]]:
    """Enforce incremental Linux RLIMIT_AS or macOS malloc-delta memory budget under process mutex, restoring on exit."""
    limit_bytes = validate_worker_memory_limit_mb(memory_limit_mb) * 1024 * 1024
    noop: Callable[[], None] = lambda: None
    with _PROCESS_RESOURCE_GUARD_LOCK:
        if sys.platform.startswith("linux") and resource is not None and hasattr(resource, "RLIMIT_AS"):
            # Pre-warm PyArrow's allocator virtual arena before snapshotting VmSize so fresh spawn workers do not trip RLIMIT_AS on first tiny Parquet write.
            with suppress(MemoryError, OSError, RuntimeError):
                _warm = pa.allocate_buffer(64)
                del _warm
            vm_bytes = _read_linux_vm_size_bytes()
            if vm_bytes is None:
                yield noop
                return
            orig_soft, orig_hard = resource.getrlimit(resource.RLIMIT_AS)
            target_soft = vm_bytes + limit_bytes
            if orig_hard != resource.RLIM_INFINITY:
                target_soft = min(target_soft, orig_hard)
            if orig_soft != resource.RLIM_INFINITY:
                target_soft = min(target_soft, orig_soft)
            applied = False
            if target_soft != orig_soft:
                try:
                    resource.setrlimit(resource.RLIMIT_AS, (target_soft, orig_hard))
                    applied = True
                except (ValueError, OSError):
                    applied = False
            try:
                yield noop
            finally:
                if applied:
                    with suppress(ValueError, OSError):
                        resource.setrlimit(resource.RLIMIT_AS, (orig_soft, orig_hard))
            return
        if sys.platform == "darwin":
            baseline = _read_darwin_malloc_in_use_bytes()

            def _check_darwin_budget() -> None:
                cur = _read_darwin_malloc_in_use_bytes()
                if baseline is not None and cur is not None and (cur - baseline) > limit_bytes:
                    raise MemoryError(
                        f"Worker process memory delta {(cur - baseline) / (1024 * 1024):.1f} MiB "
                        f"exceeded worker_memory_limit_mb={memory_limit_mb} MB"
                    )

            yield _check_darwin_budget
            return
        yield noop


def _format_runtime_error(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def configure_worker_duckdb_connection(conn: duckdb.DuckDBPyConnection, *, memory_limit_mb: int) -> None:
    limit_mb = validate_worker_memory_limit_mb(memory_limit_mb); conn.execute("SET threads=1"); conn.execute("SET memory_limit=?", [f"{limit_mb}MB"])
def open_worker_readonly_duckdb(duckdb_path: str | Path, *, memory_limit_mb: int) -> duckdb.DuckDBPyConnection:
    limit_mb = validate_worker_memory_limit_mb(memory_limit_mb); conn = connect_read_only(duckdb_path)
    try: configure_worker_duckdb_connection(conn, memory_limit_mb=limit_mb)
    except (duckdb.Error, ValueError, RuntimeError):
        with suppress(duckdb.Error, OSError): conn.close()
        raise
    return conn
def _picklable_calendar(cal: Any) -> Any | None:
    if cal is None: return None
    cand: Any = {k: getattr(v, "default", v) for k, v in cal.items()} if isinstance(cal, Mapping) else getattr(cal, "default", cal)
    try: pickle.dumps(cand); return cand
    except (pickle.PicklingError, TypeError, AttributeError): return None


def _freeze_slot_key_val(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    if isinstance(value, Mapping):
        return tuple((str(k), _freeze_slot_key_val(v)) for k, v in sorted(value.items(), key=lambda kv: str(kv[0])))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_slot_key_val(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_slot_key_val(v) for v in value)
    raise TypeError(f"Unsupported slot equivalence key value: {type(value).__name__}")


def _native_slot_source_key(slot: Any, task: FactorBatchTask) -> tuple[Any, ...] | None:
    """Build a fail-closed equivalence key for verified native DuckDB MarketSlots within one worker."""
    from utils.slots.contracts import MarketSlot

    if type(slot) is not MarketSlot:
        return None
    feed, univ = slot.bar_feed, slot.universe
    feed_cls = (type(feed).__module__, type(feed).__qualname__)
    univ_cls = (type(univ).__module__, type(univ).__qualname__)
    if feed_cls == ("slots.cn_equity_bars.feed", "CnEquityBarFeed") and univ_cls == ("slots.cn_equity_bars.universe", "CnEquityUniverse"):
        if not (set(feed.__dict__) <= {"connection", "calendar", "adjustment", "frequency"}):
            return None
        if not (set(univ.__dict__) <= {"connection", "calendar", "universes", "_policy_path", "_spec_cache"}):
            return None
        feed_extra: tuple[Any, ...] = (feed.adjustment, getattr(feed.frequency, "canonical", None))
        univ_extra: tuple[Any, ...] = (str(Path(univ._policy_path).resolve()),)
    elif feed_cls == ("slots.jq_ashare_local.feed", "AShareBarFeed") and univ_cls == ("utils.jq_ashare_local.universe", "AShareUniverse"):
        if not (set(feed.__dict__) <= {"connection", "calendar"}):
            return None
        if not (set(univ.__dict__) <= {"connection", "calendar", "universes", "manager"}):
            return None
        feed_extra, univ_extra = (), ()
    else:
        return None

    conn = getattr(feed, "connection", None)
    if conn is None or getattr(univ, "connection", None) is not conn:
        return None
    f_cal_hash = getattr(getattr(feed, "calendar", None), "calendar_hash", None)
    u_cal_hash = getattr(getattr(univ, "calendar", None), "calendar_hash", None)
    if not isinstance(f_cal_hash, str) or not f_cal_hash or not isinstance(u_cal_hash, str) or not u_cal_hash:
        return None
    try:
        univ_defs = tuple(sorted(univ.universes.items()))
        hash(univ_defs)
        fp_key = _freeze_slot_key_val(slot.slot_data_fingerprint)
        profile = slot.market_db_profile
        prof_key = (profile.db_id, profile.profile_hash, profile.market_domain) if profile is not None else None
    except (TypeError, ValueError, AttributeError):
        return None
    return (
        feed_cls, univ_cls, id(conn), slot.slot_id, slot.slot_config_hash, slot.adjustment_policy,
        fp_key, prof_key, f_cal_hash, u_cal_hash, feed_extra, univ_extra, univ_defs,
        task.data_revision or "", task.adjustment_key or "",
    )


def _canonicalize_native_slot_source(
    fac: Any, task: FactorBatchTask, cache: dict[tuple[Any, ...], tuple[Any, Any]],
) -> None:
    """Reuse verified-equivalent native bar_feed/universe within a worker so batch gates share raw loads."""
    fdict = getattr(fac, "__dict__", None)
    if not isinstance(fdict, dict) or "slot" not in fdict or getattr(fac, "_uses_legacy_panel_adapter", False):
        return
    slot = fdict["slot"]
    key = _native_slot_source_key(slot, task)
    if key is None:
        return
    cached = cache.get(key)
    if cached is None:
        cache[key] = (slot.bar_feed, slot.universe)
        return
    canon_feed, canon_univ = cached
    if slot.bar_feed is not canon_feed or slot.universe is not canon_univ:
        fdict["slot"] = replace(slot, bar_feed=canon_feed, universe=canon_univ)


def _execute_shard_job(job: dict[str, Any]) -> ShardExecutionReport:
    mem_mb: int = job["worker_memory_limit_mb"]; _apply_worker_env(mem_mb)
    worker_env = {k: os.environ.get(k) for k in REQUIRED_THREAD_ENV_VARS}
    live_store = MarketFactorValueStore(job["store_root"])
    db_conn = open_worker_readonly_duckdb(job["duckdb_path"], memory_limit_mb=mem_mb) if job["duckdb_path"] else None
    factors, built, staged, failed, cals = [], [], {}, [], {}
    canonical_native_sources: dict[tuple[Any, ...], tuple[Any, Any]] = {}
    try:
        with _worker_thread_limits(), _worker_memory_limit(mem_mb) as check_memory_budget:
            for task_order, task in job["shard_items"]:
                fac = None
                try:
                    fac = job["factor_factory"](task, db_conn)
                    _canonicalize_native_slot_source(fac, task, canonical_native_sources)
                    check_memory_budget()
                    factors.append(fac)
                    built.append((task_order, task, fac))
                except _TASK_RUNTIME_ERRORS as exc:
                    if fac is not None and callable(close_fn := getattr(fac, "close", None)):
                        with suppress(OSError, RuntimeError, ValueError, duckdb.Error): close_fn()
                    fac = None
                    failed.append({"factor_id": task.factor_id, "stage": "init", "error": _format_runtime_error(exc)})
            passed: list[tuple[int, FactorBatchTask, Any]] = []
            if built and job["verify_causality"]:
                vfn, gkw = job["verify_batch_fn"], dict(job["causal_gate_kwargs"])
                if vfn is not None:
                    raw_gate = vfn([f for _, _, f in built], **gkw)
                else:
                    from backtest_and_analysis.evaluation.batch_causal_gate import batch_verify_factor_causality
                    gate_batch_size = gkw.pop("batch_size", job["batch_size"])
                    raw_gate = batch_verify_factor_causality(
                        [f for _, _, f in built], batch_size=gate_batch_size, **gkw,
                    )
                gate_res = list(raw_gate.results) if hasattr(raw_gate, "results") else list(raw_gate)
                if len(gate_res) != len(built):
                    caller = "verify_batch_fn" if vfn is not None else "batch_verify_factor_causality"
                    raise ValueError(f"{caller} returned {len(gate_res)} results for {len(built)} factors")
                check_memory_budget()
                for item, gres in zip(built, gate_res):
                    if getattr(gres, "ok", False) is True and getattr(gres, "causal_passed", True) is not False: passed.append(item)
                    else: failed.append({"factor_id": item[1].factor_id, "stage": "causal_gate", "error": str(getattr(gres, "failure_reason", None) or "causal_gate_rejected")})
            else: passed = built
            if passed:
                attempts_root = Path(job["attempts_root"])
                stage_failed: list[tuple[int, dict[str, Any]]] = []

                def _stage_materialized(idx: int, fac: Any, panel: Any) -> None:
                    task_order, task, _ = passed[idx]
                    art: Any = None
                    try:
                        check_memory_budget()
                        art, cal = stage_factor_values_attempt(
                            fac, live_store, attempts_root=attempts_root, run_id=job["run_id"],
                            attempt_seq=job["seq_offset"] + task_order, worker_id=job["worker_id"],
                            factor_values=panel, factor_id=task.factor_id, revision_id=task.revision_id,
                        )
                        check_memory_budget()
                        staged[task.factor_id] = art.attempt_id
                        if job["capture_calendars"] and task.factor_id not in job["skip_cal_fids"] and (pcal := _picklable_calendar(cal)) is not None:
                            cals[task.factor_id] = pcal
                    except _TASK_RUNTIME_ERRORS as exc:
                        if art is not None:
                            with suppress(OSError):
                                art.manifest_path.unlink(missing_ok=True)
                            shutil.rmtree(art.attempt_dir, ignore_errors=True)
                        stage_failed.append((idx, {"factor_id": task.factor_id, "stage": "stage", "error": _format_runtime_error(exc)}))

                batch_materialize_bar_factors(
                    [f for _, _, f in passed],
                    batch_size=job["batch_size"],
                    force_recalculate=job["force_recalculate"],
                    on_factor_materialized=_stage_materialized,
                )
                check_memory_budget()
                failed.extend(err for _, err in sorted(stage_failed, key=lambda item: item[0]))
    finally:
        for obj in (*factors, *([db_conn] if db_conn is not None else ())):
            if callable(close_fn := getattr(obj, "close", None)):
                with suppress(OSError, RuntimeError, ValueError, duckdb.Error): close_fn()
    return ShardExecutionReport(job["shard_idx"], os.getpid(), worker_env, staged, tuple(failed), job["retried"], cals)
