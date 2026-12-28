"""Dynamic pool config, worker concurrency, preload, and batch execution."""
from __future__ import annotations

import atexit
import concurrent.futures
import concurrent.futures.process
import multiprocessing as mp
import os
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import numpy as np
import pandas as pd

from backtest_and_analysis.factor_loader import FactorLoader
from backtest_and_analysis.price_fetcher import PriceFetcher
from backtest_and_analysis.result_writer import ResultWriter
from utils.batch_shared_data import BatchSharedDataContext
from utils.config import load_pit_config
from utils.config.analysis import _normalize_universe_id
from utils.data_store import connect_read_only

try:
    from utils.dynamic_stock_pool import DynamicStockPoolManager
except ImportError:
    DynamicStockPoolManager = None  # type: ignore[assignment]

from . import active_logger, facade_attr
from .cache_and_persistence import (
    _close_factor_duckdb_handles,
    _factor_data_start_date,
    _load_pool_snapshot,
    _persist_duckdb_metrics,
    _pool_snapshot_fingerprint,
    _save_pool_snapshot,
)
from .daily_evaluation import (
    _fetch_batch_pricing,
    _fetcher_kwargs,
    _required_future_sessions,
    _resolve_batch_forward_returns,
    _resolve_eval_params,
    _should_skip_batch_return_precompute,
)
from .factor_execution import _extract_pool_stock_filters, analyze_factor_dynamic, analyze_factor_static


def parse_dynamic_pool_config(config: Dict) -> List[Dict]:
    """解析动态股票池配置"""
    pool_configs = []

    dynamic_pools = config.get('dynamic_pools', {})
    for pool_name, pool_settings in dynamic_pools.items():
        if pool_settings.get('enabled', True):
            universe_id = _normalize_universe_id(
                pool_settings.get('universe_id'),
                field_label=f"dynamic_pools.{pool_name}.universe_id",
            )
            pool_config = {
                'name': pool_name,
                'description': pool_settings.get('description', pool_name),
                'universe_id': universe_id,
                'filters': pool_settings.get('filters', []),
                'max_stocks': pool_settings.get('max_stocks'),
                'sort_by': pool_settings.get('sort_by'),
                'ascending': pool_settings.get('ascending', False),
                'rebalance_period_months': pool_settings.get('rebalance_period_months', 1),
                'rebalance_schedule': pool_settings.get('rebalance_schedule', 'quarterly')
            }
            pool_configs.append(pool_config)

    return pool_configs


def _validate_materialize_pool_contract(
    raw_config: Dict[str, Any],
    parsed_pools: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    dynamic_pools = raw_config.get('dynamic_pools') if isinstance(raw_config, dict) else None
    if not isinstance(dynamic_pools, dict) or any(
        not isinstance(settings, dict) for settings in dynamic_pools.values()
    ):
        raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")

    enabled = [
        (name, settings)
        for name, settings in dynamic_pools.items()
        if isinstance(settings, dict) and settings.get('enabled', True)
    ]
    if len(enabled) != 1:
        raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")

    pool_name, settings = enabled[0]
    filters = settings.get('filters', [])
    if not isinstance(filters, list) or any(
        not isinstance(filter_config, dict)
        or not {'field', 'operator', 'value'}.issubset(filter_config)
        for filter_config in filters
    ):
        raise RuntimeError(
            "materialize-only pool filters must each define field/operator/value"
        )

    if parsed_pools is not None:
        parsed_filters = parsed_pools.get(pool_name, {}).get('filters', [])
        if set(parsed_pools) != {pool_name} or len(parsed_filters) != len(filters):
            raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool: parsed filter count mismatch")


def _memory_info_mb() -> tuple[float, float]:
    """Return (total_ram_mb, available_ram_mb) without assuming psutil is installed."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / (1024.0 * 1024.0), vm.available / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        page_sz = os.sysconf("SC_PAGE_SIZE")
        total, avail = os.sysconf("SC_PHYS_PAGES") * page_sz / 1048576.0, os.sysconf("SC_AVPHYS_PAGES") * page_sz / 1048576.0
        if total > 0 and avail > 0:
            return float(total), float(avail)
    except Exception:
        pass
    return 16384.0, 8192.0


def resolve_max_workers(config: Mapping[str, Any], *, default: Any = "auto") -> int:
    """Resolve process worker count from explicit int override or CPU/RAM adaptive budget."""
    raw = config.get("max_workers", default)
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == "auto"):
        os_mod = facade_attr("os", os)
        logical = max(1, int(os_mod.cpu_count() or 1))
        try:
            import psutil
            physical = int(psutil.cpu_count(logical=False) or logical)
        except Exception:
            physical = logical
        total_mb, avail_mb = facade_attr("_memory_info_mb", _memory_info_mb)()
        cpu_cap = min(max(1, min(physical, max(1, logical - 1))), 4 if total_mb <= 16.5 * 1024.0 else 8)
        freq_5m = str(config.get("data_frequency", "daily")).strip().lower() in ("5m", "5min")
        per_worker_mb = float(config.get("worker_memory_budget_mb") or (2048.0 if freq_5m else 1536.0))
        headroom_mb = float(config.get("worker_ram_headroom_mb") or min(2048.0, total_mb * 0.25))
        ram_cap = max(1, int(max(0.0, avail_mb - headroom_mb) // max(256.0, per_worker_mb)))
        return max(1, min(cpu_cap, ram_cap))
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)) or int(raw) <= 0:
        raise ValueError("max_workers must be a positive integer or 'auto'")
    return int(raw)


_WORKER_THREAD_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "QUANT_DATA_STORE_THREADS",
    "NUMBA_NUM_THREADS",
)
_MAX_PRELOAD_WARMUP_DAYS = 1095


@contextmanager
def _worker_thread_env():
    """Temporarily set single-thread BLAS/OMP/DuckDB limits so spawned workers inherit them."""
    os_mod = facade_attr("os", os)
    prev = {k: os_mod.environ.get(k) for k in _WORKER_THREAD_VARS}
    for k in _WORKER_THREAD_VARS:
        os_mod.environ[k] = "1"
    try:
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os_mod.environ.pop(k, None)
            else:
                os_mod.environ[k] = old


class _SchemeBOnlyWriter:
    """Lightweight worker-side writer for Scheme B only (never opens results DuckDB)."""
    using_duckdb = True

    def __init__(self, store_root: str | Path, *, write_owner: str | None = None) -> None:
        from utils.market_factor import MarketFactorValueStore
        self.factor_values_store = MarketFactorValueStore(store_root, write_owner=write_owner)

    def write_market_factor_values(self, factor: Any, factor_df: pd.DataFrame, factor_name: str):
        from utils.market_factor import save_factor_values
        return save_factor_values(factor, self.factor_values_store, factor_values=factor_df, factor_id=factor_name)


_WORKER_STATE: Dict[str, Any] = {}


def _cleanup_worker() -> None:
    for key in ("shared_context", "price_fetcher", "engine"):
        if (obj := _WORKER_STATE.pop(key, None)) is not None:
            with suppress(Exception):
                obj.close()
    _WORKER_STATE.clear()


def _init_worker(payload: Dict[str, Any]) -> None:
    os_mod = facade_attr("os", os)
    for k in _WORKER_THREAD_VARS:
        os_mod.environ[k] = "1"
    facade_attr("_cleanup_worker", _cleanup_worker)()
    cfg = dict(payload["config"])
    engine = facade_attr("connect_read_only", connect_read_only)(str(cfg["duckdb_path"]))
    with suppress(Exception):
        engine.execute("SET threads=1")
    kw = facade_attr("_fetcher_kwargs", _fetcher_kwargs)(cfg)
    batch_cls = facade_attr("BatchSharedDataContext", BatchSharedDataContext)
    pf_cls = facade_attr("PriceFetcher", PriceFetcher)
    shared_ctx = (
        batch_cls.from_ipc(payload["ipc_manifest"], price_fetcher_factory=lambda: pf_cls(**kw))
        if payload.get("ipc_manifest") is not None
        else (batch_cls.from_config(cfg, price_fetcher_factory=lambda: pf_cls(**kw)) if payload.get("batch_shared_data", True) is not False else None)
    )
    fwd = None
    if (fwd_ipc := payload.get("forward_returns_ipc")) is not None:
        from utils.batch_shared_data import _arrow_ipc_read, _clone_attr
        fwd = _arrow_ipc_read(Path(fwd_ipc[0]))
        fwd.attrs = _clone_attr(fwd_ipc[1])
    elif payload.get("forward_returns") is not None:
        fwd = payload["forward_returns"]
    writer_cls = facade_attr("_SchemeBOnlyWriter", _SchemeBOnlyWriter)
    _WORKER_STATE.update(
        mode=payload["mode"], config=cfg, pools=payload.get("pools") or {}, pool_configs=payload.get("pool_configs") or {},
        forward_returns=fwd, engine=engine, shared_context=shared_ctx,
        writer=writer_cls(payload["store_root"], write_owner=payload.get("write_owner")),
    )
    atexit.register(_cleanup_worker)


def _run_worker_task(task: Tuple[int, str, str, Optional[str]]) -> Dict[str, Any]:
    task_idx, factor_file, class_name, pool_name = task
    task_cfg = {k: v for k, v in _WORKER_STATE["config"].items() if k not in ("_causal_gate_reports", "_causal_gate_failure")}
    worker_evidence, result_out, shared_ctx, engine, writer = {}, {}, _WORKER_STATE.get("shared_context"), _WORKER_STATE["engine"], _WORKER_STATE["writer"]
    loader_cls = facade_attr("FactorLoader", FactorLoader)
    try:
        if _WORKER_STATE["mode"] == "dynamic":
            factor_cls = loader_cls.load_factor_class_from_file(factor_file, class_name)[0]
            ok = facade_attr("analyze_factor_dynamic", analyze_factor_dynamic)(
                factor_cls, _WORKER_STATE["pool_configs"][pool_name], task_cfg, engine, writer, None, _WORKER_STATE["pools"].get(pool_name),
                evidence=worker_evidence, shared_context=shared_ctx, persist_duckdb=False, result_out=result_out,
            )
            factor_name = f"{factor_cls.__name__}_{pool_name}"
        else:
            data_opts = {k: task_cfg[k] for k in ("duckdb_path", "parquet_dir", "data_config_path", "source_policy", "use_duckdb_cache", "duckdb_cache_size_mb") if task_cfg.get(k) is not None}
            factor = loader_cls.load_factor_from_file(factor_file, engine, task_cfg["start_date"], task_cfg["end_date"], task_cfg["code_list"], task_cfg.get("cache_dir"), class_name=class_name, **data_opts)[0]
            ok = facade_attr("analyze_factor_static", analyze_factor_static)(
                factor, None, None, writer, None, task_cfg, _WORKER_STATE.get("forward_returns"),
                evidence=worker_evidence, shared_context=shared_ctx, persist_duckdb=False, result_out=result_out,
            )
            factor_name = class_name
    except Exception as exc:
        active_logger().error("Worker task %s (%s) failed: %s", task_idx, class_name, exc, exc_info=True)
        return {"task_idx": task_idx, "ok": False, "factor_name": class_name, "evidence": worker_evidence, "error": str(exc),
                "causal_gate_reports": task_cfg.get("_causal_gate_reports"), "causal_gate_failure": task_cfg.get("_causal_gate_failure")}
    return {"task_idx": task_idx, "ok": bool(ok), "factor_name": factor_name, "evidence": worker_evidence, "error": result_out.get("error"),
            **({"combined_results": result_out["combined_results"]} if "combined_results" in result_out else {}),
            **({"factor_values_binding": result_out["factor_values_binding"]} if "factor_values_binding" in result_out else {}),
            **({"factor_binding_source": result_out["factor_binding_source"]} if "factor_binding_source" in result_out else {}),
            "persist_monthly": bool(result_out.get("persist_monthly", not bool(task_cfg.get("mining_only")))),
            "causal_gate_reports": task_cfg.get("_causal_gate_reports"), "causal_gate_failure": task_cfg.get("_causal_gate_failure")}


def _safe_preload_start_dates(
    candidate_starts: List[Any],
    *,
    anchor_start: Any,
    end_date: Any,
    n_stocks: int,
    shared_context: BatchSharedDataContext,
    table_name: str,
    is_bar_feed: bool,
    planned_cols_override: Optional[List[str]] = None,
) -> List[str]:
    """Return sorted preload start dates bounded by max warmup span and shared memory budget."""
    budget_bytes = shared_context._panel_budget_bytes()
    if budget_bytes <= 0 or not end_date:
        return []
    try:
        end_ts = pd.Timestamp(end_date).normalize()
    except Exception:
        return []
    valid_ts: List[pd.Timestamp] = []
    for raw_start in candidate_starts:
        if not raw_start:
            continue
        try:
            ts = pd.Timestamp(raw_start).normalize()
        except Exception:
            continue
        if ts <= end_ts:
            valid_ts.append(ts)
    if not valid_ts:
        return []
    valid_ts = sorted(set(valid_ts))
    try:
        anchor_ts = pd.Timestamp(anchor_start).normalize() if anchor_start else valid_ts[-1]
    except Exception:
        anchor_ts = valid_ts[-1]
    if anchor_ts > end_ts:
        anchor_ts = valid_ts[-1]
    span_floor = anchor_ts - pd.Timedelta(days=_MAX_PRELOAD_WARMUP_DAYS)
    in_span = [ts for ts in valid_ts if ts >= span_floor]
    if not in_span:
        return []
    from utils.batch_shared_data import COMMON_DAILY_PRICE_FIELDS, _estimate_panel_bytes
    planned = planned_cols_override if planned_cols_override is not None else shared_context._planned_fields_for(table_name, is_bar_feed=is_bar_feed)
    if is_bar_feed:
        use_common = shared_context.preload_common_daily and shared_context.planned_factor_count > 1 and shared_context.max_panel_memory_mb >= 64.0
        est_cols = len(set(planned) | (set(COMMON_DAILY_PRICE_FIELDS) if use_common else {"close", "factor"}))
    else:
        est_cols = max(1, len(planned))
    return [ts.strftime("%Y-%m-%d") for ts in in_span if _estimate_panel_bytes(ts, end_ts, n_stocks, est_cols) <= budget_bytes]


def _resolve_dynamic_factor_start(
    cls: type,
    config: Dict[str, Any],
    engine: Any,
    sample_stocks: List[str],
    pit_cfg: Dict[str, Any],
    table: str,
) -> tuple[str, str]:
    """Instantiate a dynamic factor class lightly to observe post-__init__ start_date and frequency."""
    try:
        base_start = facade_attr("_factor_data_start_date", _factor_data_start_date)(cls, config)
    except Exception:
        base_start = str(config.get("start_date", ""))
    default_freq = str(config.get("data_frequency", "daily")).lower()
    inst = None
    try:
        inst = cls(
            db_connection=engine,
            factor_name=f"_preload_probe_{cls.__name__}",
            start_date=base_start,
            end_date=config["end_date"],
            stock_pool=sample_stocks,
            use_dynamic_pool=False,
            fundamental_table=config.get("fundamental_table", "factor_data"),
            price_table=table,
            duckdb_path=(None if engine is not None else config.get("duckdb_path")),
            parquet_dir=(None if engine is not None else config.get("parquet_dir")),
            data_config_path=config.get("data_config_path"),
            source_policy=config.get("source_policy"),
            use_duckdb_cache=config.get("use_duckdb_cache", True),
            duckdb_cache_size_mb=config.get("duckdb_cache_size_mb", 2000),
            pit_enabled=pit_cfg.get("enabled", True),
            pit_factor_column=pit_cfg.get("factor_column", "factor"),
        )
        resolved_start = str(getattr(inst, "start_date", base_start) or base_start)
        resolved_freq = str(getattr(inst, "data_frequency", default_freq) or default_freq).lower()
        return resolved_start, resolved_freq
    except Exception:
        return base_start, default_freq
    finally:
        if inst is not None:
            facade_attr("_close_factor_duckdb_handles", _close_factor_duckdb_handles)(inst, cls.__name__)


def _preload_probe_panels(
    probe: Any,
    shared_context: BatchSharedDataContext,
    *,
    price_table: str,
    mode: str,
    preload_price: bool = True,
    price_start_candidates: Optional[List[str]] = None,
    aux_candidate_starts: Optional[List[Any]] = None,
    anchor_start: Any = None,
    end_date: Any = None,
    n_stocks: Optional[int] = None,
) -> None:
    orig_start = getattr(probe, "start_date", None)
    eff_end = end_date or getattr(probe, "end_date", None)
    eff_stocks = n_stocks if n_stocks is not None else len(getattr(probe, "all_stocks", None) or ())
    eff_aux_starts = aux_candidate_starts if aux_candidate_starts is not None else ([orig_start] if orig_start else [])
    safe_dates_fn = facade_attr("_safe_preload_start_dates", _safe_preload_start_dates)
    try:
        if preload_price:
            candidates = price_start_candidates or ([str(orig_start)] if orig_start else [])
            if len(candidates) > 3:
                candidates = [candidates[0], candidates[len(candidates) // 2], candidates[-1]]
            for idx, cand_start in enumerate(candidates):
                if not shared_context.preflight_preload_budget(
                    probe, price_table, start_date=cand_start, end_date=eff_end, cols=("close",), is_bar_feed=True,
                ):
                    continue
                probe.start_date = cand_start
                skips_before = shared_context.stats().get("panel_oversized_skips", 0)
                try:
                    probe._fetch_raw_data(["close"], table_name=price_table)
                except Exception as exc:
                    active_logger().warning("Preload %s daily panel skipped: %s", mode, exc)
                    break
                if shared_context.stats().get("panel_oversized_skips", 0) <= skips_before or idx == len(candidates) - 1:
                    break
        for aux_table in shared_context.planned_aux_tables(price_table=price_table):
            aux_cols = shared_context.available_aux_fields(probe, aux_table)
            if not aux_cols:
                continue
            safe_tbl = safe_dates_fn(
                eff_aux_starts, anchor_start=anchor_start, end_date=eff_end, n_stocks=eff_stocks,
                shared_context=shared_context, table_name=aux_table, is_bar_feed=False, planned_cols_override=aux_cols,
            )
            if not safe_tbl:
                shared_context.mark_aux_oversized(probe, aux_table)
                continue
            aux_candidates = [safe_tbl[0], safe_tbl[len(safe_tbl) // 2], safe_tbl[-1]] if len(safe_tbl) > 3 else safe_tbl
            chosen_start = None
            for cand_start in dict.fromkeys(aux_candidates):
                if shared_context.preflight_preload_budget(
                    probe, aux_table, start_date=cand_start, end_date=eff_end, cols=aux_cols, is_bar_feed=False,
                ):
                    chosen_start = cand_start
                    break
            if chosen_start is None:
                shared_context.mark_aux_oversized(probe, aux_table)
                continue
            probe.start_date = chosen_start
            try:
                probe._fetch_raw_data(aux_cols, table_name=aux_table)
            except Exception as exc:
                active_logger().warning("Preload %s aux panel (%s) skipped: %s", mode, aux_table, exc)
    finally:
        if orig_start is not None:
            probe.start_date = orig_start


def _preload_shared_context_for_batch(
    mode: str, config: Dict[str, Any], engine: Any, price_fetcher: Any, shared_context: Optional[BatchSharedDataContext], *,
    factors: Optional[List[Any]] = None, factor_classes: Optional[List[type]] = None,
    pool_configs: Optional[List[Dict[str, Any]]] = None, precalculated_pools: Optional[Dict[str, Dict[str, List[str]]]] = None, runner: Any = None,
) -> None:
    """Populate shared panels (and dynamic pricing/returns) once in parent before spawning workers."""
    if shared_context is None:
        return
    table = config.get("price_table", "price_data")
    safe_dates_fn = facade_attr("_safe_preload_start_dates", _safe_preload_start_dates)
    preload_probe_fn = facade_attr("_preload_probe_panels", _preload_probe_panels)
    close_handles_fn = facade_attr("_close_factor_duckdb_handles", _close_factor_duckdb_handles)
    if mode == "static" and factors:
        daily_factors = [f for f in factors if str(getattr(f, "data_frequency", "daily")).lower() in ("daily", "1d")]
        aux_tables = shared_context.planned_aux_tables(price_table=table)
        if daily_factors or aux_tables:
            ref = daily_factors[0] if daily_factors else factors[0]
            n_stocks = len(getattr(ref, "all_stocks", None) or config.get("code_list") or ())
            end_d = config.get("end_date") or getattr(ref, "end_date", None)
            safe_daily = safe_dates_fn(
                [getattr(f, "start_date", None) for f in daily_factors],
                anchor_start=config.get("start_date"), end_date=end_d, n_stocks=n_stocks,
                shared_context=shared_context, table_name=table, is_bar_feed=True,
            ) if daily_factors else []
            if safe_daily or aux_tables:
                target_start = safe_daily[0] if safe_daily else str(getattr(ref, "start_date", config.get("start_date", "")))
                matching = [f for f in (daily_factors or factors) if str(getattr(f, "start_date", "")) == target_start]
                probe = max(matching, key=lambda f: bool(getattr(f, "pit_enabled", False))) if matching else ref
                probe._batch_shared_data = shared_context
                preload_probe_fn(
                    probe, shared_context, price_table=table, mode="static",
                    preload_price=bool(safe_daily), price_start_candidates=safe_daily,
                    aux_candidate_starts=[getattr(f, "start_date", None) for f in factors],
                    anchor_start=config.get("start_date"), end_date=end_d, n_stocks=n_stocks,
                )
        for f in factors:
            close_handles_fn(f, type(f).__name__)
    elif mode == "dynamic" and factor_classes and precalculated_pools:
        all_pool_stocks = sorted({c for pool in precalculated_pools.values() if pool for codes in pool.values() for c in codes})
        if not all_pool_stocks:
            return
        is_daily = str(config.get("data_frequency", "daily")).lower() in ("daily", "1d")
        aux_tables = shared_context.planned_aux_tables(price_table=table)
        if is_daily or aux_tables:
            from utils.factor_base import FactorBase
            pit_cfg = facade_attr("load_pit_config", load_pit_config)(config)
            resolve_start_fn = facade_attr("_resolve_dynamic_factor_start", _resolve_dynamic_factor_start)
            resolved_info = [resolve_start_fn(cls, config, engine, all_pool_stocks[:1], pit_cfg, table) for cls in factor_classes]
            daily_starts = [s for s, freq in resolved_info if freq in ("daily", "1d")]
            all_starts = [s for s, _ in resolved_info]
            safe_daily = safe_dates_fn(
                daily_starts, anchor_start=config.get("start_date"), end_date=config.get("end_date"),
                n_stocks=len(all_pool_stocks), shared_context=shared_context, table_name=table, is_bar_feed=True,
            ) if (is_daily and daily_starts) else []
            if safe_daily or aux_tables:
                try:
                    probe = FactorBase(
                        db_connection=engine, factor_name="_batch_preload",
                        start_date=(safe_daily[0] if safe_daily else str(config["start_date"])),
                        end_date=config["end_date"], stock_pool=all_pool_stocks, use_dynamic_pool=False,
                        fundamental_table=config.get("fundamental_table", "factor_data"), price_table=table,
                        duckdb_path=config.get("duckdb_path"), parquet_dir=config.get("parquet_dir"),
                        data_config_path=config.get("data_config_path"), source_policy=config.get("source_policy"),
                        use_duckdb_cache=config.get("use_duckdb_cache", True), duckdb_cache_size_mb=config.get("duckdb_cache_size_mb", 2000),
                        pit_enabled=pit_cfg.get("enabled", True), pit_factor_column=pit_cfg.get("factor_column", "factor"),
                    )
                    probe._batch_shared_data = shared_context
                    try:
                        preload_probe_fn(
                            probe, shared_context, price_table=table, mode="dynamic",
                            preload_price=bool(safe_daily), price_start_candidates=safe_daily,
                            aux_candidate_starts=all_starts, anchor_start=config.get("start_date"),
                            end_date=config.get("end_date"), n_stocks=len(all_pool_stocks),
                        )
                    finally:
                        close_handles_fn(probe, "_batch_preload")
                except Exception as exc:
                    active_logger().warning("Preload dynamic panel setup skipped: %s", exc)
        if (
            not config.get("materialize_only")
            and not config.get("mining_only")
            and not facade_attr("_should_skip_batch_return_precompute", _should_skip_batch_return_precompute)(config, runner)
        ):
            try:
                eval_periods, _, eval_lag = facade_attr("_resolve_eval_params", _resolve_eval_params)(config, runner)
                future_sess = facade_attr("_required_future_sessions", _required_future_sessions)(eval_periods, eval_lag)
                _, pricing = facade_attr("_fetch_batch_pricing", _fetch_batch_pricing)(
                    config, all_pool_stocks, config["start_date"], config["end_date"], future_sess,
                    price_fetcher=price_fetcher, shared_context=shared_context,
                )
                if shared_context.use_batch_shared_returns and pool_configs:
                    active_pools = [p_cfg for p_cfg in pool_configs if precalculated_pools.get(p_cfg["name"]) is not None]
                    if active_pools:
                        source_sig = facade_attr("_pool_snapshot_fingerprint", _pool_snapshot_fingerprint)(config, active_pools)
                        facade_attr("_resolve_batch_forward_returns", _resolve_batch_forward_returns)(
                            config, pricing, all_pool_stocks, config["start_date"], config["end_date"],
                            eval_periods, eval_lag, pool_name="__batch_union__",
                            source_signature=source_sig,
                            shared_context=shared_context,
                        )
            except Exception as exc:
                active_logger().warning("Preload dynamic pricing/returns skipped: %s", exc)


def _preload_shared_exposures_for_batch(
    mode: str,
    config: Mapping[str, Any],
    engine: Any,
    shared_context: Optional[BatchSharedDataContext],
    *,
    factors: Optional[List[Any]] = None,
    precalculated_pools: Optional[Dict[str, Any]] = None,
) -> None:
    """Preload union neutralization exposures once per batch before in-process or IPC execution."""
    if (
        shared_context is None
        or engine is None
        or config.get("materialize_only")
        or config.get("mining_only")
        or config.get("_bar_evaluation_directory") is None
        or not config.get("start_date")
        or not config.get("end_date")
    ):
        return
    if mode == "dynamic" and precalculated_pools:
        union_stocks = sorted({c for pool in precalculated_pools.values() if pool for codes in pool.values() for c in codes})
    else:
        union_stocks = sorted({c for f in (factors or ()) for c in (getattr(f, "all_stocks", None) or ())} or set(config.get("code_list") or ()))
    if not union_stocks:
        return
    import duckdb
    try:
        shared_context.get_or_load_neutralization_exposures(
            engine,
            start_date=str(config["start_date"]),
            end_date=str(config["end_date"]),
            stocks=union_stocks,
            db_path=config.get("duckdb_path"),
            fundamental_table=str(config.get("fundamental_table") or "factor_data"),
            price_table=str(config.get("price_table") or "price_data"),
            industry_table=str(config.get("industry_table") or "industry_membership"),
            data_config_path=config.get("data_config_path"),
        )
    except (duckdb.Error, ValueError, RuntimeError, OSError, KeyError) as exc:
        active_logger().warning("Preload neutralization exposures skipped: %s", exc)


def _execute_batch_tasks(
    *, mode: str, tasks: List[Dict[str, Any]], config: Dict[str, Any], resolved_workers: int,
    shared_context: Optional[BatchSharedDataContext], engine: Any, price_fetcher: Any, writer: ResultWriter,
    monthly_writer: Optional[Any], execution: Dict[str, Any], factor_classes: Optional[List[type]] = None,
    factors: Optional[List[Any]] = None, pool_configs: Optional[List[Dict[str, Any]]] = None,
    precalculated_pools: Optional[Dict[str, Any]] = None, forward_returns: Optional[pd.DataFrame] = None, runner: Any = None,
) -> int:
    """Execute batch tasks in-process (workers=1) or via spawn ProcessPoolExecutor with single-writer DuckDB."""
    success_count = 0
    if resolved_workers <= 1 or len(tasks) <= 1:
        _preload_shared_exposures_for_batch(
            mode, config, engine, shared_context, factors=factors, precalculated_pools=precalculated_pools,
        )
        for task in tasks:
            try:
                if task["in_process"]():
                    task["succeeded"]()
                    success_count += 1
                else:
                    execution["errors"].append({"item": task["label"], "error": "analysis returned False; see worker log"})
            except Exception as exc:
                from utils.time_axis.frequency import SlotFrequencyMismatchError

                if isinstance(exc, SlotFrequencyMismatchError):
                    raise
                active_logger().error("组合/因子 %s 分析失败: %s", task["label"], exc, exc_info=True)
                execution["errors"].append({"item": task["label"], "error": str(exc)})
        return success_count

    facade_attr("_preload_shared_context_for_batch", _preload_shared_context_for_batch)(
        mode, config, engine, price_fetcher, shared_context, factors=factors,
        factor_classes=factor_classes, pool_configs=pool_configs, precalculated_pools=precalculated_pools, runner=runner,
    )
    _preload_shared_exposures_for_batch(
        mode, config, engine, shared_context, factors=factors, precalculated_pools=precalculated_pools,
    )
    worker_cfg = {k: v for k, v in config.items() if k not in ("_causal_gate_reports", "_causal_gate_failure", "_factor_values_bindings", "_factor_binding_sources")}
    if mode == "dynamic" and factor_classes and config.get("factor_history_start_date"):
        resolved_starts = {}
        start_fn = facade_attr("_factor_data_start_date", _factor_data_start_date)
        for cls in factor_classes:
            try:
                resolved_starts[cls.__name__] = start_fn(cls, config)
            except Exception:
                pass
        if resolved_starts:
            worker_cfg["_resolved_factor_start_dates"] = resolved_starts
    if runner is not None:
        worker_cfg.update(use_legacy_alphalens=True, ic_periods=list(runner.periods), n_quantiles=int(runner.n_quantiles), execution_lag=int(runner.execution_lag))
    task_by_idx = {t["idx"]: t for t in tasks}
    persist_fn = facade_attr("_persist_duckdb_metrics", _persist_duckdb_metrics)

    def _consume(task: Dict[str, Any], res: Dict[str, Any]) -> None:
        nonlocal success_count
        if res.get("causal_gate_reports"):
            config.setdefault("_causal_gate_reports", []).extend(res["causal_gate_reports"])
        if res.get("causal_gate_failure") is not None:
            config.setdefault("_causal_gate_failure", res["causal_gate_failure"])
        if res.get("evidence") and task["item"]:
            task["item"]["evidence"].update(res["evidence"])
        if not res.get("ok"):
            execution["errors"].append({"item": task["label"], "error": res.get("error") or "analysis returned False; see worker log"})
            return
        if "combined_results" in res:
            persist_monthly = bool(res.get("persist_monthly", True)) and not bool(config.get("mining_only"))
            try:
                persist_fn(factor_name=res["factor_name"], combined_results=res["combined_results"], writer=writer, monthly_writer=(monthly_writer if persist_monthly else None))
            except Exception as exc:
                active_logger().error("DuckDB write failed for %s: %s", task["label"], exc, exc_info=True)
                execution["errors"].append({"item": task["label"], "error": str(exc)})
                return
        if res.get("factor_values_binding") is not None:
            fb = res["factor_values_binding"]
            config.setdefault("_factor_values_bindings", []).append(fb)
            if res.get("factor_binding_source"):
                config.setdefault("_factor_binding_sources", {})[fb["factor_id"]] = res["factor_binding_source"]
        task["succeeded"]()
        success_count += 1

    mp_ctx = mp.get_context("spawn")
    thread_env_fn = facade_attr("_worker_thread_env", _worker_thread_env)
    cf_mod = facade_attr("concurrent", concurrent).futures
    init_fn = facade_attr("_init_worker", _init_worker)
    task_fn = facade_attr("_run_worker_task", _run_worker_task)
    with tempfile.TemporaryDirectory(prefix="nere_batch_ipc_") as ipc_dir, thread_env_fn():
        from utils.batch_shared_data import _arrow_ipc_write, _clone_attr
        need_fwd_ipc = forward_returns is not None and not (shared_context is not None and shared_context.use_batch_shared_returns and shared_context._forward_returns_cache)
        fwd_ipc_meta = None
        if need_fwd_ipc:
            fwd_ipc_path = Path(ipc_dir) / "precomputed_fwd.arrow"
            _arrow_ipc_write(forward_returns, fwd_ipc_path, preserve_index=True)
            fwd_ipc_meta = (str(fwd_ipc_path), _clone_attr(dict(getattr(forward_returns, "attrs", {}) or {})))
        batch_write_owner = f"batch-{uuid4().hex}"
        init_payload = {
            "mode": mode, "config": worker_cfg, "pools": precalculated_pools,
            "pool_configs": {pc["name"]: pc for pc in (pool_configs or ())},
            "ipc_manifest": (shared_context.export_to_ipc(ipc_dir) if shared_context is not None else None),
            "store_root": str(writer.factor_values_store.root),
            "write_owner": batch_write_owner,
            "forward_returns": None,
            "forward_returns_ipc": fwd_ipc_meta,
            "batch_shared_data": config.get("batch_shared_data", True),
        }
        broken_tasks: List[Dict[str, Any]] = []
        pending_tasks: List[Dict[str, Any]] = []
        futures: Dict[Any, Dict[str, Any]] = {}
        with cf_mod.ProcessPoolExecutor(max_workers=min(resolved_workers, len(tasks)), mp_context=mp_ctx, initializer=init_fn, initargs=(init_payload,)) as executor:
            for pos, t in enumerate(tasks):
                try:
                    fut = executor.submit(task_fn, (t["idx"], t["factor_file"], t["class_name"], t["pool_name"]))
                    futures[fut] = t
                except (concurrent.futures.process.BrokenProcessPool, EOFError, OSError) as exc:
                    active_logger().error("Worker pool interrupted during dispatch on %s: %s", t["label"], exc)
                    pending_tasks.extend(tasks[pos:])
                    break
            for future in cf_mod.as_completed(futures):
                task = futures[future]
                try:
                    res = future.result()
                    _consume(task_by_idx[res["task_idx"]], res)
                except (concurrent.futures.process.BrokenProcessPool, EOFError, OSError) as exc:
                    active_logger().error("Worker pool interrupted on %s: %s", task["label"], exc)
                    broken_tasks.append(task)
                except Exception as exc:
                    active_logger().error("Task %s failed: %s", task["label"], exc, exc_info=True)
                    execution["errors"].append({"item": task["label"], "error": str(exc)})
        retry_tasks = list({t["idx"]: t for t in (*broken_tasks, *pending_tasks)}.values())
        recover_store = getattr(getattr(writer, "factor_values_store", None), "recover_uncommitted", None)
        if retry_tasks and callable(recover_store):
            recover_store(write_owner=batch_write_owner)
        if retry_tasks:
            for t in retry_tasks:
                try:
                    with cf_mod.ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx, initializer=init_fn, initargs=(init_payload,)) as iso_exec:
                        _consume(t, iso_exec.submit(task_fn, (t["idx"], t["factor_file"], t["class_name"], t["pool_name"])).result())
                except Exception as exc:
                    active_logger().error("Isolated retry failed for %s: %s", t["label"], exc)
                    execution["errors"].append({"item": t["label"], "error": f"worker process terminated unexpectedly: {exc}"})
            if callable(recover_store):
                recover_store(write_owner=batch_write_owner)
    return success_count


def _precalculate_dynamic_pools(
    config: Dict[str, Any],
    pool_configs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    from utils.factor_core.slot_binding import uses_legacy_panel_adapter

    native_slot = config.get("_slot")
    if native_slot is not None and not uses_legacy_panel_adapter(native_slot):
        return {
            pool_config['name']: native_slot.universe.resolve_period_pools(
                config['start_date'], config['end_date'],
                universe_id=pool_config.get('universe_id') or pool_config['name'],
                filters=pool_config.get('filters') or None,
                max_stocks=pool_config.get('max_stocks'),
                sort_by=pool_config.get('sort_by'),
                ascending=bool(pool_config.get('ascending', False)),
                rebalance_schedule=pool_config.get('rebalance_schedule', 'quarterly'),
                rebalance_period_months=pool_config.get('rebalance_period_months', 1),
            )
            for pool_config in pool_configs
        }

    active_logger().info("开始预计算动态股票池...")
    precalculated_pools = facade_attr("_load_pool_snapshot", _load_pool_snapshot)(config, pool_configs) or {}

    dsp_manager = None
    if any(pool['name'] not in precalculated_pools for pool in pool_configs):
        dsp_cls = facade_attr("DynamicStockPoolManager", DynamicStockPoolManager)
        dsp_manager = dsp_cls(
            None,
            fundamental_table=config.get('fundamental_table', 'factor_data'),
            price_table=config.get('price_table', 'price_data'),
            db_backend=config.get('db_backend', 'auto'),
            duckdb_path=config.get('duckdb_path'),
            parquet_dir=config.get('parquet_dir'),
            data_config_path=config.get('data_config_path'),
            source_policy=config.get('source_policy'),
            use_duckdb_cache=config.get('use_duckdb_cache', True),
            duckdb_cache_size_mb=config.get('duckdb_cache_size_mb', 2000),
        )

    extract_filters_fn = facade_attr("_extract_pool_stock_filters", _extract_pool_stock_filters)
    for pool_config in pool_configs:
        pool_name = pool_config['name']
        active_logger().info(f"正在计算股票池: {pool_name}")
        if pool_name in precalculated_pools:
            active_logger().info("股票池 %s 已从快照加载", pool_name)
            continue

        try:
            filters = extract_filters_fn(pool_config)
            monthly_stock_pools = dsp_manager.get_stock_pools_for_period(
                config['start_date'],
                config['end_date'],
                filters,
                pool_config.get('max_stocks'),
                pool_config.get('sort_by'),
                pool_config.get('ascending', False),
                rebalance_period_months=pool_config.get('rebalance_period_months', 1),
                rebalance_schedule=pool_config.get('rebalance_schedule', 'quarterly'),
            )
            precalculated_pools[pool_name] = monthly_stock_pools

            total_periods = len(monthly_stock_pools)
            stock_counts = [len(stocks) for stocks in monthly_stock_pools.values()]
            avg_stocks = sum(stock_counts) / len(stock_counts) if stock_counts else 0
            active_logger().info(f"股票池 {pool_name} 计算完成: {total_periods} 个期间, 平均 {avg_stocks:.1f} 只股票")

            sorted_dates = sorted(monthly_stock_pools.keys())
            active_logger().info("详细选中日期及股票数量:")
            for date_str in sorted_dates:
                count = len(monthly_stock_pools[date_str])
                active_logger().info(f"  日期: {date_str}, 股票数: {count}")

        except Exception as e:
            active_logger().error(f"计算股票池 {pool_name} 失败: {e}", exc_info=True)
            precalculated_pools[pool_name] = None

    facade_attr("_close_factor_duckdb_handles", _close_factor_duckdb_handles)(dsp_manager, "precomputed pools")
    facade_attr("_save_pool_snapshot", _save_pool_snapshot)(config, pool_configs, precalculated_pools)
    return precalculated_pools
