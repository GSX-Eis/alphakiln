import argparse
import concurrent.futures
import concurrent.futures.process
import inspect
import json
import logging
import os
import sys
from collections.abc import Mapping
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4
import time
import numpy as np
import pandas as pd
from backtest_and_analysis.factor_loader import FactorLoader
from backtest_and_analysis.price_fetcher import PriceFetcher
from backtest_and_analysis.alphalens_runner import AlphalensRunner, InsufficientCrossSectionAssets, MaxLossExceededError
from backtest_and_analysis.evaluation import EvaluationEngine
from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler, resolve_daily_calendar, validate_daily_horizons
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from backtest_and_analysis.result_writer import ResultWriter
from backtest_and_analysis.analysis_runner import (
    DUCKDB_AVAILABLE, FACTOR_VALUES_BINDING_SCHEMA_VERSION, POOL_SNAPSHOT_CONTRACT,
    _DEFAULT_ALPHALENS_RUNNER, _ISO_DATE_RE, _MAX_PRELOAD_WARMUP_DAYS, _SchemeBOnlyWriter,
    _WORKER_STATE, _WORKER_THREAD_VARS, _align_daily_factor_and_pricing,
    _attach_trading_calendar_attr, _build_daily_evaluation_panel, _cleanup_worker,
    _close_factor_duckdb_handles, _compact_combined_results, _compute_and_filter_dynamic_factor,
    _compute_mining_only_ic, _default_daily_execution_profile,
    _evaluate_and_persist_dynamic_factor, _evaluate_daily_with_engine, _execute_batch_tasks,
    _extract_factor_values_binding_record, _extract_pool_stock_filters, _factor_data_start_date,
    _fetch_and_validate_dynamic_pricing, _fetch_batch_pricing, _fetcher_kwargs,
    _format_cross_section_results, _init_batch_context, _init_worker, _instantiate_dynamic_factor,
    _jsonable, _label_daily_returns_with_labeler, _load_factor_value_cache, _load_pool_snapshot,
    _memory_info_mb, _merge_evaluation_results, _minimal_evaluation_results, _normalize_dt_frame,
    _normalize_forward_returns_df, _normalize_iso_date, _parse_dynamic_factor_setup,
    _persist_analysis_outputs, _persist_duckdb_metrics, _persist_materialized_factor_values,
    _pool_snapshot_fingerprint, _precalculate_dynamic_pools, _preload_probe_panels,
    _preload_shared_context_for_batch, _prepare_daily_clean_factor, _pricing_series_to_wide,
    _record_analysis_statistics, _required_future_sessions, _resolve_batch_forward_returns,
    _resolve_dynamic_factor_start, _resolve_eval_params, _resolve_factor_source_sha256,
    _run_causal_gate_for_factor, _run_dynamic_mining_only_branch, _run_worker_task,
    _safe_preload_start_dates, _save_pool_snapshot, _sha256_file, _should_skip_batch_return_precompute, _summarize_numeric_frame,
    _use_legacy_alphalens_adapter, _validate_dynamic_factor_coverage,
    _validate_factor_values_bindings, _validate_materialize_pool_contract, _worker_thread_env,
    _write_factor_values_bindings, analyze_factor_dynamic, analyze_factor_static,
    log_pool_statistics, parse_dynamic_pool_config, resolve_max_workers,
    wait_for_db_connection, wait_for_result_db_write_slot,
)
from utils.batch_shared_data import BatchSharedDataContext, fetcher_lock
from utils.config import load_and_parse_config, load_pit_config
from utils.contracts.factor_contract import resolve_factor_contract
from utils.data_store import connect_read_only

try:
    from backtest_and_analysis.monthly_pool_result_writer import MonthlyPoolResultWriter
    MONTHLY_WRITER_AVAILABLE = True
except ImportError:
    MONTHLY_WRITER_AVAILABLE = False
    print("Warning: Monthly pool result writer not available")

try:
    from utils.dynamic_stock_pool import DynamicStockPoolManager, StockFilter
    DYNAMIC_POOL_AVAILABLE = True
except ImportError:
    DYNAMIC_POOL_AVAILABLE = False
    print("Warning: Dynamic stock pool utilities not available. Only static pool analysis will work.")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _make_analysis_reporters(metrics: Optional[Dict[str, Any]], mode: str):
    if metrics is not None:
        metrics["analysis_items"] = []

    def report_item(cls: type, pool: str | None) -> dict:
        if metrics is None:
            return {}
        item = {
            "factor_name": cls.__name__,
            "factor_source": str(Path(inspect.getfile(cls)).resolve()),
            "pool": pool,
            "mode": mode,
            "status": "failed",
        }
        metrics["analysis_items"].append(item)
        return {"evidence": item}

    def succeeded(item: dict) -> None:
        if item:
            item["evidence"]["status"] = "succeeded"

    return report_item, succeeded


class _NativeSlotPreconditionError(ValueError):
    """Fail-closed precondition error for native cross-sectional Slot execution."""


def _validate_main_run_config(
    config: Dict[str, Any],
    *,
    materialize_only: bool,
    mining_only: bool,
) -> None:
    from utils.factor_core.slot_binding import uses_legacy_panel_adapter

    native_slot = config.get("_slot")
    if native_slot is not None and not uses_legacy_panel_adapter(native_slot) and not materialize_only:
        raise _NativeSlotPreconditionError(
            "Native cross-sectional Slot analysis requires --materialize-only; "
            "legacy PriceFetcher evaluation is unsupported for native slots"
        )
    if mining_only:
        if str(pd.Timestamp(config['end_date']).date()) > '2023-12-31':
            raise RuntimeError("mining-only cannot access post-2023 data")
        config['results_export_parquet'] = False
        if not config.get('factor_file'):
            raise RuntimeError("mining-only requires an existing factor_file")
        enabled_pools = [
            settings
            for settings in (config.get('dynamic_pools') or {}).values()
            if isinstance(settings, dict) and settings.get('enabled', True)
        ]
        if len(enabled_pools) != 1:
            raise RuntimeError("mining-only requires exactly one enabled dynamic pool")
    if materialize_only:
        factor_file = config.get('factor_file')
        if not factor_file or not os.path.isfile(factor_file):
            raise RuntimeError("materialize-only requires an existing factor_file")
        dynamic_pools = config.get('dynamic_pools')
        if not isinstance(dynamic_pools, dict) or any(
            not isinstance(settings, dict) for settings in dynamic_pools.values()
        ):
            raise RuntimeError("materialize-only requires exactly one enabled dynamic pool")
        enabled_pools = [
            settings
            for settings in dynamic_pools.values()
            if settings.get('enabled', True)
        ]
        if len(enabled_pools) != 1:
            raise RuntimeError("materialize-only requires exactly one enabled dynamic pool")

    backend = str(config.get('db_backend', 'auto') or 'auto').lower()
    if backend == 'sqlite':
        raise ValueError("SQLite backend is no longer supported; configure duckdb_path")
    if backend not in {'auto', 'duckdb'}:
        raise ValueError("db_backend must be 'duckdb' or 'auto'")
    if not config.get('duckdb_path'):
        raise ValueError("duckdb_path is required for factor analysis")
    config['db_backend'] = 'duckdb'
    results_backend = str(config.get('results_db_backend', 'auto') or 'auto').lower()
    if results_backend == 'sqlite':
        raise ValueError("SQLite results backend is no longer supported; configure results_duckdb_path")
    if results_backend not in {'auto', 'duckdb'}:
        raise ValueError("results_db_backend must be 'duckdb' or 'auto'")
    if not config.get('results_duckdb_path'):
        raise ValueError("results_duckdb_path is required for analysis results")
    config['results_db_backend'] = 'duckdb'
    if 'neutralization_modes' in config and config['neutralization_modes'] is not None:
        from factor_synthesis.core.single_factor_neutralization import validate_neutralization_modes
        config['neutralization_modes'] = list(validate_neutralization_modes(config['neutralization_modes']))


def _open_native_cross_sectional_slot(config: Dict[str, Any], metrics: Optional[Dict[str, Any]], _resources: Optional[Dict[str, Any]]) -> None:
    """Open and bind a validated MarketSlot for explicit cross-sectional native execution."""
    slot_arg, slot_id, market_db = config.get("slot_config") or config.get("slot"), config.get("slot_id"), config.get("market_db")
    if config.get("analysis_mode") != "cross_sectional" or (slot_arg is None and slot_id is None and market_db is None):
        return
    from slots import build_slot_from_config, is_native_slot_provider
    from slots.research import open_research_slot, resolve_research_slot
    from utils.duckdb_results_writer import connect_read_only_with_retry

    with ExitStack() as stack:
        base_dir, explicit_slot_db = Path(str(config.get("_config_dir") or ".")).expanduser().resolve(), config.get("slot_db")
        frozen, resolved_base = resolve_research_slot(slot_arg if isinstance(slot_arg, str) else None, slot_id, base_dir)
        if market_db is not None:
            slot, resolved_db = stack.enter_context(open_research_slot(market_db, frozen, resolved_base, declared_db=explicit_slot_db))
            config["duckdb_path"] = str(resolved_db)
        else:
            slot_db, conn = explicit_slot_db or config.get("duckdb_path"), None
            if is_native_slot_provider(frozen.bar_feed.provider):
                if not isinstance(slot_db, str) or not slot_db.strip():
                    raise ValueError("Native Slot cross-sectional analysis requires --market-db or --slot-db/duckdb_path")
                conn = connect_read_only_with_retry(Path(slot_db).expanduser().resolve())
                stack.callback(conn.close)
            slot = build_slot_from_config(frozen, connection=conn, base_dir=resolved_base)
            if slot_db:
                config["duckdb_path"] = str(Path(slot_db).expanduser().resolve())
        owned = stack.pop_all()
    if _resources is not None:
        _resources["_slot_stack"] = owned
    profile = getattr(slot, "market_db_profile", None)
    slot_meta = {
        "provider": getattr(slot, "provider_kind", None), "slot_id": slot.slot_id,
        "db_id": getattr(profile, "db_id", None) if profile is not None else None,
        "profile_hash": getattr(profile, "profile_hash", None) if profile is not None else None,
        "slot_config_hash": getattr(slot, "slot_config_hash", None),
        "calendar_id": getattr(slot.calendar, "calendar_id", None), "calendar_hash": getattr(slot.calendar, "calendar_hash", None),
    }
    config.update(_slot=slot, _slot_bar_frequency=frozen.bar_feed.options.get("frequency"), _slot_identity=slot_meta, _slot_metrics=metrics)
    if metrics is not None:
        metrics.update(slot_identity=slot_meta, **slot_meta)


def _initialize_main_resources(
    config: Dict[str, Any],
    *,
    materialize_only: bool,
    mining_only: bool,
    _resources: Optional[Dict[str, Any]],
) -> tuple[Any, Any, Any, ResultWriter, Optional[Any]]:
    # 等待数据库可用（其他进程占用时自动重试）
    wait_for_db_connection(
        duckdb_path=config.get('duckdb_path'),
    )
    from utils.data_store import _authorize_store_access, _capture_staging_path, _is_remote_strict, binding_contract, output_context

    results_lock_path = (
        binding_contract().get('output_db', config.get('results_duckdb_path'))
        if output_context()
        else config.get('results_duckdb_path')
    )
    if (staging := _capture_staging_path()) is not None:
        if _is_remote_strict() and results_lock_path:
            _authorize_store_access(results_lock_path, allow_staging=True, role_hint="output")
        results_lock_path = str(staging)
    if results_lock_path:
        wait_for_result_db_write_slot(results_lock_path)

    from utils.factor_core.slot_binding import uses_legacy_panel_adapter

    native_slot = config.get("_slot")
    if native_slot is not None and not uses_legacy_panel_adapter(native_slot):
        engine = getattr(native_slot.bar_feed, "connection", None)
    else:
        engine = connect_read_only(str(config['duckdb_path']))
        if _resources is not None:
            _resources['engine'] = engine

    # PIT 动态复权已移至 FactorBase 中统一处理，PriceFetcher 读取并应用 factor 复权价格 (close * factor)
    price_fetcher = None
    runner = None
    periods, _, execution_lag = _resolve_eval_params(config)
    if not materialize_only:
        price_fetcher = PriceFetcher(
            duckdb_path=config['duckdb_path'],
            price_table=config['price_table'],
            parquet_dir=config.get('parquet_dir'),
            data_config_path=config.get('data_config_path'),
        )
        if _resources is not None:
            _resources['price_fetcher'] = price_fetcher
        if _use_legacy_alphalens_adapter(config):
            runner = AlphalensRunner(
                n_quantiles=config['n_quantiles'],
                periods=periods,
                execution_lag=execution_lag,
            )
    writer = ResultWriter(
        str(config['results_duckdb_path']),
        config.get('results_output_table', config.get('output_table', 'factor_analysis_results')),
        db_backend='duckdb',
        duckdb_path=config.get('results_duckdb_path'),
        parquet_dir=config.get('results_parquet_dir'),
        export_parquet=config.get('results_export_parquet', True),
        factor_values_store=config.get('factor_values_store'),
    )
    monthly_writer = None
    if materialize_only and not writer.using_duckdb:
        raise RuntimeError("materialize-only requires an active DuckDB results backend")
    if MONTHLY_WRITER_AVAILABLE and not materialize_only and not mining_only:
        monthly_writer = MonthlyPoolResultWriter(
            str(config['results_duckdb_path']),
            config.get('results_monthly_output_table', config.get('monthly_output_table', 'monthly_pool_results')),
            db_backend='duckdb',
            duckdb_path=config.get('results_duckdb_path'),
            parquet_dir=config.get('results_parquet_dir'),
        )
        if writer.using_duckdb != monthly_writer.using_duckdb:
            raise RuntimeError(
                "Result writer and monthly writer initialized with different backends; "
                "shared result persistence requires a single backend."
            )
    return engine, price_fetcher, runner, writer, monthly_writer


def _resolve_daily_min_cross_section_size(config: Mapping[str, Any]) -> int:
    from backtest_and_analysis.time_series.evaluator import _integer

    resolved = [
        _integer(config[key], key)
        for key in ('min_cross_section_size', 'min_stocks')
        if key in config
    ]
    return max(resolved) if resolved else 3


def _publish_daily_bar_evaluation(config: Dict, **kwargs: Any) -> Optional[Dict[str, pd.DataFrame]]:
    if config.get('_bar_evaluation_directory') is None:
        return None
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    return publish_daily_bar_evaluation(
        config, min_cross_section_size=_resolve_daily_min_cross_section_size(config), **kwargs,
    )


def _build_dynamic_batch_tasks(
    factor_classes: List[type],
    pool_configs: List[Dict[str, Any]],
    precalculated_pools: Dict[str, Any],
    config: Dict[str, Any],
    engine: Any,
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    shared_context: Optional[BatchSharedDataContext],
    execution: Dict[str, Any],
    report_item: Any,
    succeeded: Any,
) -> tuple[List[type], int, List[Dict[str, Any]]]:
    def _factor_sort_key(f_cls: type) -> tuple[str, int]:
        try: start_s = _factor_data_start_date(f_cls, config)
        except Exception: start_s = str(config.get('start_date', ''))
        try: field_count = len(resolve_factor_contract(f_cls).required_fields or ())
        except Exception: field_count = 0
        return (start_s, -field_count)

    ordered_factor_classes = sorted(factor_classes, key=_factor_sort_key)
    resolved_workers = resolve_max_workers(config)
    dyn_tasks: List[Dict[str, Any]] = []
    for factor_class in ordered_factor_classes:
        f_file = str(Path(inspect.getfile(factor_class)).resolve())
        for pool_config in pool_configs:
            pool_name = pool_config['name']
            monthly_stock_pools = precalculated_pools.get(pool_name)
            item = report_item(factor_class, pool_name)
            if monthly_stock_pools is None:
                logger.warning(f"跳过组合 {factor_class.__name__}_{pool_name} 因为股票池计算失败")
                execution['errors'].append({'item': f'{factor_class.__name__}_{pool_name}', 'error': 'stock pool calculation failed'})
                continue
            dyn_tasks.append({
                "idx": len(dyn_tasks),
                "label": f"{factor_class.__name__}_{pool_name}",
                "item": item,
                "succeeded": (lambda it=item: succeeded(it)),
                "factor_file": f_file,
                "class_name": factor_class.__name__,
                "pool_name": pool_name,
                "in_process": (
                    lambda fc=factor_class, pc=pool_config, msp=monthly_stock_pools, it=item: analyze_factor_dynamic(
                        fc, pc, config, engine, writer, monthly_writer, msp, shared_context=shared_context, **it,
                    )
                ),
            })
    return ordered_factor_classes, resolved_workers, dyn_tasks


def _run_dynamic_pool_mode(
    config: Dict[str, Any],
    engine: Any,
    price_fetcher: Any,
    runner: Any,
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    materialize_only: bool,
    execution: Dict[str, Any],
    report_item: Any,
    succeeded: Any,
    _resources: Optional[Dict[str, Any]],
) -> None:
    logger.info("使用动态股票池模式")
    pool_configs = parse_dynamic_pool_config(config)
    if not pool_configs:
        if materialize_only:
            raise RuntimeError("materialize-only requires at least one enabled dynamic pool")
        raise RuntimeError("no enabled dynamic pools")
    logger.info(f"找到 {len(pool_configs)} 个动态股票池配置")

    if config.get('factor_file'):
        factor_classes = FactorLoader.load_factor_class_from_file(config['factor_file'], config.get('factor_class'))
    else:
        factor_classes = FactorLoader.load_factor_classes(config['factor_dir'])
    if materialize_only and len(factor_classes) != 1:
        raise RuntimeError("materialize-only requires exactly one factor class")
    logger.info(f"加载了 {len(factor_classes)} 个因子类")
    if not factor_classes:
        raise RuntimeError("no factor classes loaded")

    from utils.factor_core.slot_binding import uses_legacy_panel_adapter

    native_slot = config.get("_slot")
    is_native_slot = native_slot is not None and not uses_legacy_panel_adapter(native_slot)
    if is_native_slot:
        from utils.time_axis.frequency import resolve_slot_factor_frequencies

        resolved_freqs: list[tuple[str, str]] = []
        for cls in factor_classes:
            try:
                resolved_freqs.append(
                    resolve_slot_factor_frequencies(
                        native_slot,
                        cls,
                        slot_declared_frequency=config.get("_slot_bar_frequency"),
                        configured_frequency=config.get("data_frequency"),
                        configured_output_frequency=config.get("output_frequency"),
                        analysis_mode=config.get("analysis_mode") or "cross_sectional",
                    )
                )
            except ValueError as exc:
                raise _NativeSlotPreconditionError(str(exc)) from exc
        if len(set(resolved_freqs)) == 1:
            data_freq, out_freq = resolved_freqs[0]
            if (slot_meta := config.get("_slot_identity")) is not None:
                slot_meta.update(frequency=data_freq, output_frequency=out_freq)
            if (run_metrics := config.get("_slot_metrics")) is not None:
                run_metrics.update(frequency=data_freq, output_frequency=out_freq)
    shared_context = None if is_native_slot else _init_batch_context(config, factor_classes, price_fetcher, _resources)
    total_combinations = len(factor_classes) * len(pool_configs)
    execution['expected'] = total_combinations

    precalculated_pools = _precalculate_dynamic_pools(config, pool_configs)
    ordered_factor_classes, resolved_workers, dyn_tasks = _build_dynamic_batch_tasks(
        factor_classes, pool_configs, precalculated_pools, config, engine,
        writer, monthly_writer, shared_context, execution, report_item, succeeded,
    )
    if is_native_slot:
        resolved_workers = 1
    success_count = _execute_batch_tasks(
        mode="dynamic", tasks=dyn_tasks, config=config, resolved_workers=resolved_workers,
        shared_context=shared_context, engine=engine, price_fetcher=price_fetcher,
        writer=writer, monthly_writer=monthly_writer, execution=execution,
        factor_classes=ordered_factor_classes, pool_configs=pool_configs,
        precalculated_pools=precalculated_pools, runner=runner,
    )

    logger.info(f"动态股票池分析完成。{success_count} / {total_combinations} 个组合成功分析")
    execution.update(completed=success_count, failed=total_combinations - success_count)
    if success_count != total_combinations:
        raise RuntimeError(
            f"analysis failed for {total_combinations - success_count} combination(s)"
        )


def _load_static_factors(
    config: Dict[str, Any],
    engine: Any,
    execution: Dict[str, Any],
    report_item: Any,
) -> tuple[List[type], List[Any], Dict[int, dict]]:
    from utils.factor_core.slot_binding import uses_legacy_panel_adapter

    native_slot = config.get('_slot')
    is_native_slot = native_slot is not None and not uses_legacy_panel_adapter(native_slot)
    data_options = {key: config[key] for key in (
        'duckdb_path', 'parquet_dir', 'data_config_path', 'source_policy',
        'use_duckdb_cache', 'duckdb_cache_size_mb',
    ) if config.get(key) is not None} if not is_native_slot else {}

    def _native_opts(cls: type) -> Dict[str, Any]:
        from utils.time_axis.frequency import resolve_slot_factor_frequencies

        analysis_mode = config.get('analysis_mode') or 'cross_sectional'
        try:
            data_freq, out_freq = resolve_slot_factor_frequencies(
                native_slot,
                cls,
                slot_declared_frequency=config.get('_slot_bar_frequency'),
                configured_frequency=config.get('data_frequency'),
                configured_output_frequency=config.get('output_frequency'),
                analysis_mode=analysis_mode,
            )
        except ValueError as exc:
            raise _NativeSlotPreconditionError(str(exc)) from exc
        return {
            'slot': native_slot, 'slot_config_hash': getattr(native_slot, 'slot_config_hash', None),
            'analysis_mode': analysis_mode,
            'data_frequency': data_freq,
            'output_frequency': out_freq,
        }

    def _load_one_native(cls: type) -> Any:
        from utils.time_axis.frequency import validate_slot_factor_instance_frequencies

        opts = _native_opts(cls)
        factor_obj = FactorLoader.load_factor_from_file(
            config.get('factor_file') or inspect.getfile(cls), None, config['start_date'], config['end_date'],
            config['code_list'], config.get('cache_dir'), class_name=cls.__name__, **opts,
        )[0]
        try:
            validate_slot_factor_instance_frequencies(
                native_slot, factor_obj,
                expected_input_frequency=opts['data_frequency'],
                expected_output_frequency=opts['output_frequency'],
                slot_declared_frequency=config.get('_slot_bar_frequency'),
            )
        except ValueError as exc:
            raise _NativeSlotPreconditionError(str(exc)) from exc
        return factor_obj

    if config.get('factor_file'):
        static_classes = FactorLoader.load_factor_class_from_file(config['factor_file'], config.get('factor_class'))
        legacy_load = lambda: FactorLoader.load_factor_from_file(
            config['factor_file'], engine, config['start_date'], config['end_date'], config['code_list'],
            config.get('cache_dir'), config.get('factor_class'), **data_options,
        )
    else:
        static_classes = FactorLoader.load_factor_classes(config['factor_dir'])
        legacy_load = lambda: FactorLoader.load_all_factors(
            config['factor_dir'], engine, config['start_date'], config['end_date'], config['code_list'],
            config.get('cache_dir'), **data_options,
        )
    batch_load = (lambda: [_load_one_native(cls) for cls in static_classes]) if is_native_slot else legacy_load
    if not static_classes:
        raise RuntimeError("no factors loaded")
    execution['expected'] = len(static_classes)
    factors, factor_items = [], {}
    try:
        factors = batch_load()
        for factor_obj in factors:
            factor_items[id(factor_obj)] = report_item(type(factor_obj), None)
    except RuntimeError:
        for cls in static_classes:
            item = report_item(cls, None)
            try:
                opts = _native_opts(cls) if is_native_slot else data_options
                factor_obj = FactorLoader.load_factor_from_file(
                    inspect.getfile(cls), None if is_native_slot else engine, config['start_date'], config['end_date'], config['code_list'],
                    config.get('cache_dir'), class_name=cls.__name__, **opts,
                )[0]
                factors.append(factor_obj); factor_items[id(factor_obj)] = item
            except Exception as exc:
                logger.error("Failed to instantiate factor %s: %s", cls.__name__, exc, exc_info=True)
                execution['errors'].append({'item': cls.__name__, 'error': str(exc)})
    logger.info(f"Loaded {len(factors)} / {len(static_classes)} factors")
    return static_classes, factors, factor_items


def _precompute_static_forward_returns(
    config: Dict[str, Any],
    factors: List[Any],
    price_fetcher: Any,
    runner: Any,
    shared_context: Optional[BatchSharedDataContext],
) -> Optional[pd.DataFrame]:
    # use_precomputed_returns 仅控制磁盘缓存，批内内存共享默认启用
    forward_returns = None
    if _should_skip_batch_return_precompute(config, runner):
        return None
    if factors and (config.get('use_precomputed_returns', True) or (shared_context is not None and shared_context.use_batch_shared_returns)):
        logger.info("🚀 性能优化：开始预计算前瞻收益率...")
        try:
            start_date, end_date, code_list = config['start_date'], config['end_date'], config['code_list']
            eval_periods, _, eval_lag = _resolve_eval_params(config, runner)
            _, pricing = _fetch_batch_pricing(
                config, code_list, start_date, end_date, _required_future_sessions(eval_periods, eval_lag),
                price_fetcher=price_fetcher, shared_context=shared_context,
            )
            logger.info("Price data fetched for forward returns calculation")
            forward_returns = _resolve_batch_forward_returns(
                config, pricing, code_list, start_date, end_date, eval_periods, eval_lag,
                default_cache_dir='./cache', shared_context=shared_context,
            )
            logger.info(f"✅ 前瞻收益率预计算完成！形状: {forward_returns.shape}")
            logger.info(f"包含期间: {list(forward_returns.columns)}")
        except Exception as e:
            logger.warning(f"前瞻收益率预计算失败，将使用传统方式: {e}")
            forward_returns = None
    return forward_returns


def _run_static_pool_mode(
    config: Dict[str, Any],
    engine: Any,
    price_fetcher: Any,
    runner: Any,
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    execution: Dict[str, Any],
    report_item: Any,
    succeeded: Any,
    _resources: Optional[Dict[str, Any]],
) -> None:
    logger.info("使用静态股票池模式")
    static_classes, factors, factor_items = _load_static_factors(config, engine, execution, report_item)

    from utils.factor_core.slot_binding import uses_legacy_panel_adapter

    is_native_slot = config.get('_slot') is not None and not uses_legacy_panel_adapter(config.get('_slot'))
    shared_context = None if is_native_slot else _init_batch_context(config, factors, price_fetcher, _resources)
    if shared_context is not None:
        for factor in factors:
            factor._batch_shared_data = shared_context

    forward_returns = _precompute_static_forward_returns(config, factors, price_fetcher, runner, shared_context)

    resolved_workers = 1 if is_native_slot else resolve_max_workers(config)
    static_tasks: List[Dict[str, Any]] = []
    for idx, factor in enumerate(factors):
        cls = type(factor)
        item = factor_items[id(factor)]
        static_tasks.append({
            "idx": idx,
            "label": cls.__name__,
            "item": item,
            "succeeded": (lambda it=item: succeeded(it)),
            "factor_file": str(Path(inspect.getfile(cls)).resolve()),
            "class_name": cls.__name__,
            "pool_name": None,
            "in_process": (
                lambda f=factor, it=item: analyze_factor_static(
                    f, price_fetcher, runner, writer, monthly_writer,
                    config, forward_returns, shared_context=shared_context, **it,
                )
            ),
        })
    success_count = _execute_batch_tasks(
        mode="static", tasks=static_tasks, config=config, resolved_workers=resolved_workers,
        shared_context=shared_context, engine=engine, price_fetcher=price_fetcher,
        writer=writer, monthly_writer=monthly_writer, execution=execution,
        factors=factors, forward_returns=forward_returns, runner=runner,
    ) if static_tasks else 0

    logger.info(f"静态股票池分析完成。{success_count} / {len(static_classes)} 个因子成功分析")
    execution.update(completed=success_count, failed=len(static_classes) - success_count)
    if success_count != len(static_classes):
        raise RuntimeError(f"analysis failed for {len(static_classes) - success_count} factor(s)")
    if forward_returns is not None:
        logger.info("🎯 性能优化生效：使用了预计算的前瞻收益率")


def _main_impl(config: Dict, *, execution=None, metrics=None, _resources: Optional[Dict[str, Any]] = None):
    """
    主程序入口，支持静态和动态股票池分析

    Args:
        config: 配置字典
    """
    logger.info("Starting factor analysis program...")
    if execution is None:
        execution = {}
    execution.update(expected=0, completed=0, failed=0, errors=[])
    if config.get('factor_class') is not None and not config.get('factor_file'):
        raise ValueError("factor_class requires an explicit factor_file")
    materialize_only = bool(config.get('materialize_only'))
    mining_only = bool(config.get('mining_only'))
    mode = "materialize_only" if materialize_only else "mining_only" if mining_only else "evaluation"
    report_item, succeeded = _make_analysis_reporters(metrics, mode)

    _open_native_cross_sectional_slot(config, metrics, _resources)
    _validate_main_run_config(config, materialize_only=materialize_only, mining_only=mining_only)
    engine, price_fetcher, runner, writer, monthly_writer = _initialize_main_resources(
        config, materialize_only=materialize_only, mining_only=mining_only, _resources=_resources,
    )

    use_dynamic_pools = config.get('use_dynamic_pools', False) and DYNAMIC_POOL_AVAILABLE
    if config.get('use_dynamic_pools') and not DYNAMIC_POOL_AVAILABLE:
        raise RuntimeError("dynamic stock pool support is unavailable")
    if materialize_only and not use_dynamic_pools:
        raise RuntimeError("materialize-only requires dynamic stock pools")

    if use_dynamic_pools:
        _run_dynamic_pool_mode(
            config, engine, price_fetcher, runner, writer, monthly_writer,
            materialize_only, execution, report_item, succeeded, _resources,
        )
    else:
        _run_static_pool_mode(
            config, engine, price_fetcher, runner, writer, monthly_writer,
            execution, report_item, succeeded, _resources,
        )

def main(config: Dict, *, execution=None, metrics=None):
    """主程序入口，支持静态和动态股票池分析，并在结束时释放批内共享上下文。"""
    resources: Dict[str, Any] = {}
    try:
        return _main_impl(config, execution=execution, metrics=metrics, _resources=resources)
    finally:
        if (shared_ctx := resources.get("shared_context")) is not None:
            logger.info("Batch shared data stats: %s", shared_ctx.stats())
            shared_ctx.close()
        for key in ("price_fetcher", "engine", "_slot_stack"):
            if (handle := resources.get(key)) is not None and hasattr(handle, "close"):
                with suppress(Exception): handle.close()

def cli_main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Enhanced Factor Analysis Program with Dynamic Stock Pool Support')
    parser.add_argument('--config', type=str, help='Path to config file (JSON format for dynamic pools)')
    parser.add_argument('--factor', type=str, default=None,
                        help='Path to a specific factor .py file to analyze (skips full directory scan)')
    parser.add_argument('--use-dynamic', action='store_true', help='Force use dynamic stock pools')
    parser.add_argument(
        '--materialize-only',
        action='store_true',
        help='Append dynamic-pool factor values to Scheme B for the configured date range only',
    )
    parser.add_argument(
        '--mining-only',
        action='store_true',
        help='Persist factor values and daily IC required by the IS mining gate only',
    )
    parser.add_argument(
        '--use-legacy-alphalens',
        action='store_true',
        help='Opt into the legacy AlphalensRunner compatibility adapter instead of direct EvaluationEngine',
    )
    parser.add_argument('--pools', type=str, nargs='+', help='Specific pool names to analyze (for dynamic mode)')

    parser.add_argument("--market-db", help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
    parser.add_argument("--slot", "--slot-config", dest="slot_config", help="SlotConfig YAML/JSON path or jq_ashare_local")
    parser.add_argument("--slot-id", default=None, help="Configured MarketSlot identity")
    parser.add_argument("--slot-db", default=None, help="Read-only DuckDB path for native slots")
    parser.add_argument("--analysis-mode", choices=("cross_sectional", "time_series"), default=None)
    parser.add_argument("--dry-run", action="store_true", help="Plan a --market-db Slot evaluation")
    parser.add_argument("--bar-results-db", type=Path)
    parser.add_argument("--causal-gate-window-years", help="Positive number of years (default 2) or 'full'")
    parser.add_argument(
        "--causal-gate-policy",
        choices=("reject", "fallback"),
        default="reject",
        help="Policy when CAUSAL_VECTORIZED fast-path verification fails",
    )
    parser.add_argument(
        "--neutralization-modes",
        default=None,
        help="Comma-separated neutralization modes (raw,industry,market_cap,both)",
    )
    parser.add_argument("--result-out", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--execution-id", default="")
    args = parser.parse_args(argv)
    if args.market_db is not None and args.analysis_mode != "cross_sectional":
        from tools.agent_harness.cli import main as harness_main

        if not args.config:
            parser.error("--market-db requires a Slot evaluation --config")
        if args.materialize_only or args.mining_only or args.use_dynamic or args.pools or args.factor or args.use_legacy_alphalens:
            parser.error("--market-db evaluates committed factors from the Slot evaluation config")
        command = ["single-factor-analysis", "--config", args.config, "--market-db", args.market_db]
        if args.causal_gate_window_years is not None:
            command.extend(["--causal-gate-window-years", args.causal_gate_window_years])
        if args.slot_config is not None:
            command.extend(["--slot-config", args.slot_config])
        if args.bar_results_db is not None:
            command.extend(["--results-db", str(args.bar_results_db)])
        if args.run_id:
            command.extend(["--run-id", args.run_id])
        if args.result_out:
            command.extend(["--json-out", args.result_out])
        if args.dry_run:
            command.append("--dry-run")
        raise SystemExit(harness_main(command))
    if args.dry_run:
        parser.error("--dry-run requires --market-db without --analysis-mode cross_sectional")
    if args.slot_config is not None and args.analysis_mode != "cross_sectional":
        parser.error("--slot-config and --dry-run require --market-db")
    from utils.output_paths import execution_directory, process_output_environment
    directory = Path(args.result_out).resolve().parent if args.result_out else execution_directory()
    if not args.result_out:
        args.result_out = str(directory / "result.json")
    if not args.execution_id:
        args.execution_id = directory.name
    if not args.run_id:
        args.run_id = args.execution_id
    with process_output_environment(directory):
        if args.materialize_only and not args.factor:
            parser.error('--materialize-only requires --factor')
        if args.mining_only and not args.factor:
            parser.error('--mining-only requires --factor')
        config_error: Optional[str] = None
        config: dict[str, Any] = {}
        from utils.output_paths import execution_directory
        attempt = execution_directory()
        cache = Path(os.environ.get("QUANT_CACHE_DIR", Path(__file__).resolve().parent / "cache"))

        from tools.agent_harness.result_content import resolve_effective_analysis_config
        from utils.contracts import execution_result as er_contract

        default_eval_paths, pinned_config_sha256, default_eval_config = None, None, None
        try:
            raw_file_config = None
            if args.config:
                from backtest_and_analysis.config import CONFIG

                config = CONFIG.copy()
                cfg_file = Path(args.config)
                if cfg_file.suffix.lower() in {".yaml", ".yml"}:
                    from utils.config.schemas.synthesis import SynthesisPipelineConfig, load_synthesis_config_dict
                    resolved_cfg_file = cfg_file.resolve()
                    repo_cfg_root = (Path(__file__).resolve().parent / "config").resolve()
                    cfg_root = repo_cfg_root if resolved_cfg_file.is_relative_to(repo_cfg_root) else None
                    raw_file_config = load_synthesis_config_dict(resolved_cfg_file, config_root=cfg_root, schema=SynthesisPipelineConfig)
                else:
                    with open(args.config, 'r', encoding='utf-8') as f:
                        raw_file_config = json.load(f)
                if args.materialize_only:
                    _validate_materialize_pool_contract(raw_file_config)
            else:
                if args.materialize_only:
                    raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")
                default_eval_paths = er_contract.default_evaluation_config_paths(Path(__file__).resolve().parent)
                pinned_config_sha256, default_yaml_payload = er_contract.snapshot_config_sha256(default_eval_paths)
                if default_yaml_payload is None:
                    raise RuntimeError("default evaluation YAML config missing or invalid")
                from backtest_and_analysis import config as evaluation_config_mod
                default_eval_config = evaluation_config_mod._load_evaluation_defaults(default_eval_paths[1], _raw_payload=default_yaml_payload)
                config = dict(default_eval_config)
            parsed_neu_modes = (
                [item.strip() for item in args.neutralization_modes.split(",") if item.strip()]
                if args.neutralization_modes is not None else None
            )
            effective_raw_file_config = raw_file_config
            if (args.analysis_mode == "cross_sectional"
                    and isinstance(raw_file_config, dict)
                    and any(v is not None for v in (args.slot_config, args.slot_id, args.market_db))):
                effective_raw_file_config = {
                    **raw_file_config,
                    "analysis_mode": "cross_sectional",
                    **({"slot_config": args.slot_config} if args.slot_config is not None else {}),
                    **({"slot_id": args.slot_id} if args.slot_id is not None else {}),
                    **({"market_db": args.market_db} if args.market_db is not None else {}),
                }
            config = resolve_effective_analysis_config(
                effective_raw_file_config, config_path=args.config or None, default_config=default_eval_config,
                factor=args.factor, pools=args.pools or (), use_dynamic=args.use_dynamic,
                materialize_only=args.materialize_only, mining_only=args.mining_only,
                causal_gate_policy=getattr(args, 'causal_gate_policy', None),
                causal_gate_window_years=args.causal_gate_window_years,
                neutralization_modes=parsed_neu_modes, filter_pools=True,
                dynamic_pool_available=DYNAMIC_POOL_AVAILABLE, parse_pool_filters=True,
            )
            if args.materialize_only or config.get('materialize_only'):
                if not config.get('use_dynamic_pools') or len(config.get('dynamic_pools') or {}) != 1:
                    raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")
                if raw_file_config is not None:
                    _validate_materialize_pool_contract(raw_file_config, config.get('dynamic_pools'))
        except (OSError, json.JSONDecodeError, ValueError, TypeError, RuntimeError) as e:
            config_error = str(e)

        if config_error is None:
            config.update(
                cache_dir=str(cache / "factor_values"),
                forward_returns_cache_dir=str(cache / "forward_returns"),
                results_parquet_dir=str(attempt / "analysis_results_parquet"),
            )
            for attr, key in (('analysis_mode', 'analysis_mode'), ('slot_config', 'slot_config'),
                              ('slot_id', 'slot_id'), ('slot_db', 'slot_db'), ('market_db', 'market_db')):
                if (val := getattr(args, attr, None)) is not None:
                    config[key] = val
            if args.config:
                config['_config_dir'] = str(Path(args.config).expanduser().resolve().parent)
            if args.use_legacy_alphalens:
                config['use_legacy_alphalens'] = True
            if args.factor:
                logger.info(f"指定分析单个因子文件: {args.factor}")
            if args.pools and config.get('dynamic_pools'):
                logger.info(f"仅分析指定的股票池: {args.pools}")

            evaluation_db = args.bar_results_db
            config['_bar_evaluation_directory'] = directory / "bar-evaluations" if evaluation_db is not None else None
            config['_collect_factor_values_binding'] = True
            if evaluation_db is not None:
                source = Path(config['duckdb_path']).expanduser().resolve()
                if source == evaluation_db or (source.is_file() and evaluation_db.is_file()
                                               and source.samefile(evaluation_db)):
                    parser.error('--bar-results-db must differ from the input database')

            # 确保必要的目录存在
            if config.get('cache_dir'):
                os.makedirs(config['cache_dir'], exist_ok=True)
        else:
            evaluation_db = None

        class _ConfigValidationError(ValueError):
            pass

        result_config_path = (
            args.config if (args.config and os.path.isfile(args.config)) else (
                None if args.config else (default_eval_paths or er_contract.default_evaluation_config_paths(Path(__file__).resolve().parent))
            )
        )
        causal_gate_rejected = False
        try:
            with er_contract.execution_result(
                args.result_out, command="single-factor-analysis", run_id=args.run_id,
                execution_id=args.execution_id, config_path=result_config_path,
                pinned_config_sha256=pinned_config_sha256,
            ) as result:
                if config_error is not None:
                    result["metrics"]["failure_reason"] = "invalid_config"
                    result["metrics"]["error"] = config_error
                    raise _ConfigValidationError(config_error)
                from utils.time_axis.frequency import SlotFrequencyMismatchError

                try:
                    main(config, execution=result["execution"], metrics=result["metrics"])
                except (_NativeSlotPreconditionError, SlotFrequencyMismatchError) as exc:
                    result["metrics"]["failure_reason"] = "precondition_failed"
                    result["metrics"]["error"] = str(exc)
                    raise _NativeSlotPreconditionError(str(exc)) from exc
                finally:
                    gate_reports = config.get("_causal_gate_reports") or []
                    if gate_reports:
                        result["metrics"]["causal_gates"] = gate_reports
                        failed_gate = config.get("_causal_gate_failure")
                        result["metrics"]["causal_gate"] = failed_gate or gate_reports[0]
                    if config.get("_causal_gate_failure") is not None:
                        result["metrics"]["failure_reason"] = "causal_fast_path_gate_failed"
                        causal_gate_rejected = True
                raw_bindings = config.get("_factor_values_bindings") or []
                if evaluation_db is not None and not raw_bindings:
                    raise RuntimeError("single-factor-analysis with --bar-results-db produced no factor_values_binding")
                validated_bindings = _validate_factor_values_bindings(raw_bindings) if raw_bindings else []
                source_map = config.get("_factor_binding_sources") or {}
                for item in validated_bindings:
                    src = source_map.get(item["factor_id"])
                    if src is not None and _sha256_file(Path(src)) != item["source_sha256"]:
                        raise ValueError(f"Factor source file modified before binding publication: {src}")
                manifest = None
                manifest_path = None
                if evaluation_db is not None:
                    from tools.agent_harness.time_series_analysis import (
                        BarEvaluationStoreFailure, ingest_legacy_daily_evaluations,
                        resolve_daily_neutralization_modes,
                    )
                    from utils.contracts.execution_result import config_sha256

                    expected_modes = resolve_daily_neutralization_modes(config)
                    try:
                        manifest = ingest_legacy_daily_evaluations(
                            config['_bar_evaluation_directory'], evaluation_db,
                            expected_count=result["execution"]["completed"] * len(expected_modes),
                            run_id=args.run_id,
                        )
                    except BarEvaluationStoreFailure as exc:
                        result["metrics"]["_bar_store_failure"] = dict(
                            code=exc.code, exit_code=exc.exit_code, details=exc.details, cleanup=exc.cleanup,
                        )
                        raise
                    manifest_path = directory / "bar_evaluations.json"
                binding_artifacts = _write_factor_values_bindings(directory, validated_bindings)
                if binding_artifacts:
                    result["artifacts"].extend(binding_artifacts)
                if manifest is not None and manifest_path is not None:
                    if binding_artifacts:
                        manifest["artifacts"].extend(binding_artifacts)
                    manifest_path.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
                    result["artifacts"].append(dict(
                        artifact_type="bar_evaluation_manifest", path=str(manifest_path),
                        sha256=config_sha256(manifest_path),
                    ))
        except _ConfigValidationError:
            logger.error(f"加载配置文件失败: {config_error}")
            raise SystemExit(2)
        except _NativeSlotPreconditionError as exc:
            logger.error("原生 Slot 预检失败: %s", exc)
            raise SystemExit(2)
        except Exception:
            if causal_gate_rejected:
                raise SystemExit(4)
            raise


if __name__ == "__main__":
    cli_main()
