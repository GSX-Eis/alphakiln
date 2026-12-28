"""Static and dynamic single-factor execution pipelines."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd

from backtest_and_analysis.alphalens_runner import AlphalensRunner
from utils.batch_shared_data import BatchSharedDataContext
from utils.config import load_pit_config
from utils.config.analysis import resolve_optional_db_snapshot_mode, resolve_optional_factor_id

try:
    from utils.dynamic_stock_pool import StockFilter
except ImportError:
    StockFilter = None  # type: ignore[assignment]

from . import active_logger, facade_attr
from .cache_and_persistence import (
    _factor_data_start_date,
    _load_factor_value_cache,
    _persist_analysis_outputs,
    _persist_materialized_factor_values,
    _pool_snapshot_fingerprint,
    log_pool_statistics,
    materialization_cache_paths,
)
from .daily_evaluation import (
    _compute_mining_only_ic,
    _evaluate_daily_with_engine,
    _fetch_batch_pricing,
    _merge_evaluation_results,
    _record_analysis_statistics,
    _required_future_sessions,
    _resolve_batch_forward_returns,
    _resolve_eval_params,
    _run_causal_gate_for_factor,
    _use_legacy_alphalens_adapter,
)


def _publish_bar_evaluation(config: Dict[str, Any], **kwargs: Any) -> Optional[Dict[str, pd.DataFrame]]:
    publish_fn = facade_attr("_publish_daily_bar_evaluation", None)
    if publish_fn is None:
        if config.get("_bar_evaluation_directory") is None:
            return None
        import run_analysis_main
        publish_fn = run_analysis_main._publish_daily_bar_evaluation
    return publish_fn(config, **kwargs)


def analyze_factor_static(
    factor, price_fetcher, runner, writer, monthly_writer, config, forward_returns=None, *,
    evidence: dict | None = None,
    shared_context: Optional[BatchSharedDataContext] = None,
    persist_duckdb: bool = True,
    result_out: Optional[Dict[str, Any]] = None,
):
    """
    对单个因子进行静态股票池分析（主路径直接调用 EvaluationEngine + UnifiedReturnLabeler）

    Args:
        factor: 因子实例
        price_fetcher: 价格数据获取器实例
        runner: 可选旧格式 AlphalensRunner 适配器实例（仅显式请求旧格式兼容时传入）
        writer: 结果写入器实例
        config: 配置字典
        forward_returns: 预计算的前瞻收益率DataFrame，可选
    """
    factor_name = factor.__class__.__name__
    active_logger().info(f"Analyzing factor: {factor_name}")

    try:
        if shared_context is not None:
            factor._batch_shared_data = shared_context
        causal_gate_report = facade_attr("_run_causal_gate_for_factor", _run_causal_gate_for_factor)(factor, config)
        # 获取因子值
        factor_df = factor.get_factor_values()
        active_logger().info(f"Factor values shape: {factor_df.shape}")

        if factor_df.empty:
            active_logger().warning(f"Factor {factor_name} has no data, skipping")
            return False

        factor_df_unfiltered = factor_df

        # 获取因子覆盖的股票代码
        code_list = factor_df.columns.tolist()

        # 获取价格数据
        start_date = factor_df.index.min().strftime('%Y-%m-%d')
        end_date = factor_df.index.max().strftime('%Y-%m-%d')
        periods, n_quantiles, execution_lag = facade_attr("_resolve_eval_params", _resolve_eval_params)(config, runner)
        future_sessions = facade_attr("_required_future_sessions", _required_future_sessions)(periods, execution_lag)

        # 获取价格数据
        price_fetcher, pricing = facade_attr("_fetch_batch_pricing", _fetch_batch_pricing)(
            config, code_list, start_date, end_date, future_sessions,
            price_fetcher=price_fetcher, shared_context=shared_context,
        )
        use_legacy_adapter = facade_attr("_use_legacy_alphalens_adapter", _use_legacy_alphalens_adapter)(config, runner)
        publish_bar_eval = config.get("_bar_evaluation_directory") is not None and not use_legacy_adapter
        if not publish_bar_eval and forward_returns is None and shared_context is not None and shared_context.use_batch_shared_returns:
            forward_returns = facade_attr("_resolve_batch_forward_returns", _resolve_batch_forward_returns)(
                config, pricing, code_list, start_date, end_date, periods, execution_lag,
                shared_context=shared_context,
            )
        active_logger().info(f"Price data fetched for {len(code_list)} stocks from {start_date} to {end_date}")

        # 打印详细信息进行比对
        active_logger().debug(f"Factor stock codes: {code_list}")

        # 检查哪些股票成功获取了价格
        if isinstance(pricing.index, pd.MultiIndex):
            price_stocks = pricing.index.get_level_values(0).unique()
        else:
            price_stocks = pricing.columns
        active_logger().debug(f"Price data available for: {list(price_stocks)}")

        # 找出缺失的股票
        missing_stocks = set(code_list) - set(price_stocks)
        if missing_stocks:
            active_logger().warning(f"Missing price data for: {missing_stocks}")

        if publish_bar_eval:
            eval_results = _publish_bar_evaluation(
                config, factor_name=factor_name, pool_name='static', factors=factor_df,
                pricing=pricing, price_fetcher=price_fetcher, runner=runner,
                periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
                shared_context=shared_context, engine=getattr(factor, 'db_connection', None),
            )
            if eval_results is None and config.get("neutralization_modes") is not None and "raw" not in config["neutralization_modes"]:
                if forward_returns is None and shared_context is not None and shared_context.use_batch_shared_returns:
                    forward_returns = facade_attr("_resolve_batch_forward_returns", _resolve_batch_forward_returns)(
                        config, pricing, code_list, start_date, end_date, periods, execution_lag,
                        shared_context=shared_context,
                    )
                eval_results = facade_attr("_evaluate_daily_with_engine", _evaluate_daily_with_engine)(
                    factor_df, pricing, forward_returns, periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
                )
        elif use_legacy_adapter:
            runner_cls = facade_attr("AlphalensRunner", AlphalensRunner)
            active_runner = runner if runner is not None else runner_cls(
                n_quantiles=n_quantiles, periods=periods, execution_lag=execution_lag,
            )
            eval_results = active_runner.run(factor_df, pricing, forward_returns)
        else:
            eval_results = facade_attr("_evaluate_daily_with_engine", _evaluate_daily_with_engine)(
                factor_df, pricing, forward_returns, periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
            )
        if forward_returns is not None:
            active_logger().info(f"Evaluation complete for {factor_name} using pre-calculated forward returns")
        else:
            active_logger().info(f"Evaluation complete for {factor_name} (includes IC/IR analysis)")

        # 组合结果 - Fix the data structure to prevent KeyError 'ic'
        combined_results = {
            'factor_name': factor_name,
            'pool_type': 'static',
            'factor_statistics': {
                'factor_shape': factor_df.shape,
                'start_date': start_date,
                'end_date': end_date,
                'stock_count': len(code_list)
            }
        }
        if causal_gate_report is not None:
            combined_results['causal_gate'] = causal_gate_report

        facade_attr("_merge_evaluation_results", _merge_evaluation_results)(combined_results, eval_results, factor_name)

        facade_attr("_record_analysis_statistics", _record_analysis_statistics)(evidence, combined_results)
        if not publish_bar_eval:
            _publish_bar_evaluation(
                config, factor_name=factor_name, pool_name='static', factors=factor_df,
                pricing=pricing, price_fetcher=price_fetcher, runner=runner,
                periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
                shared_context=shared_context, engine=getattr(factor, 'db_connection', None),
                return_legacy_results=False,
            )
        is_mining = bool(config.get("mining_only"))
        if result_out is not None:
            result_out["persist_monthly"] = not is_mining
        facade_attr("_persist_analysis_outputs", _persist_analysis_outputs)(
            factor=factor,
            factor_name=factor_name,
            factor_df_unfiltered=factor_df_unfiltered,
            combined_results=combined_results,
            writer=writer,
            monthly_writer=(None if is_mining else monthly_writer),
            persist_duckdb=persist_duckdb,
            result_out=result_out,
            config=config,
        )
        return True
    except Exception as e:
        from utils.time_axis.frequency import SlotFrequencyMismatchError

        if isinstance(e, SlotFrequencyMismatchError):
            raise
        active_logger().error(f"Error analyzing factor {factor_name}: {e}", exc_info=True)
        if result_out is not None:
            result_out["error"] = str(e)
        return False


def _extract_pool_stock_filters(pool_config: Dict[str, Any]) -> List[Any]:
    filters = []
    stock_filter_cls = facade_attr("StockFilter", StockFilter)
    if 'filters' in pool_config:
        for filter_config in pool_config['filters']:
            # Check if filter_config is already a StockFilter object
            if stock_filter_cls is not None and isinstance(filter_config, stock_filter_cls):
                filters.append(filter_config)
            else:
                # If it's still a dictionary, convert it to StockFilter
                filters.append(stock_filter_cls(
                    field=filter_config['field'],
                    operator=filter_config['operator'],
                    value=filter_config['value'],
                    description=filter_config.get('description', '')
                ))
    return filters


def _parse_dynamic_factor_setup(
    factor_class: type,
    pool_config: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    pool_name = pool_config.get('name', 'dynamic_pool')
    pool_description = pool_config.get('description', 'Dynamic stock pool')
    filters = facade_attr("_extract_pool_stock_filters", _extract_pool_stock_filters)(pool_config)
    max_stocks = pool_config.get('max_stocks', None)
    sort_by = pool_config.get('sort_by', None)
    ascending = pool_config.get('ascending', False)
    factor_name = f"{factor_class.__name__}_{pool_name}"
    configured_factor_id = resolve_optional_factor_id(config)
    db_snapshot_mode = resolve_optional_db_snapshot_mode(config)
    analysis_started = facade_attr("time", time).perf_counter()
    active_logger().info(f"开始分析因子: {factor_name}")
    # PIT 动态复权配置：因子计算时启用动态复权，IC/IR 分析时由 PriceFetcher 应用 factor 复权价格
    pit_config = facade_attr("load_pit_config", load_pit_config)(config)
    return {
        'pool_name': pool_name,
        'pool_description': pool_description,
        'filters': filters,
        'max_stocks': max_stocks,
        'sort_by': sort_by,
        'ascending': ascending,
        'factor_name': factor_name,
        'factor_id': configured_factor_id,
        'db_snapshot_mode': db_snapshot_mode,
        'analysis_started': analysis_started,
        'pit_enabled': pit_config.get('enabled', True),
        'pit_factor_column': pit_config.get('factor_column', 'factor'),
    }


def _instantiate_dynamic_factor(
    factor_class: type,
    pool_config: Dict[str, Any],
    config: Dict[str, Any],
    engine: Any,
    monthly_stock_pools: Any,
    shared_context: Optional[BatchSharedDataContext],
    setup: Dict[str, Any],
) -> tuple[Any, Optional[Dict[str, Any]]]:
    from utils.factor_core.slot_binding import uses_legacy_panel_adapter

    start_date = (config.get("_resolved_factor_start_dates") or {}).get(
        factor_class.__name__
    ) or facade_attr("_factor_data_start_date", _factor_data_start_date)(factor_class, config)
    native_slot = config.get("_slot")
    if native_slot is not None and not uses_legacy_panel_adapter(native_slot):
        from utils.time_axis.frequency import resolve_slot_factor_frequencies, validate_slot_factor_instance_frequencies

        analysis_mode = config.get('analysis_mode') or 'cross_sectional'
        data_freq, out_freq = resolve_slot_factor_frequencies(
            native_slot,
            factor_class,
            slot_declared_frequency=config.get("_slot_bar_frequency"),
            configured_frequency=config.get("data_frequency"),
            configured_output_frequency=config.get("output_frequency"),
            analysis_mode=analysis_mode,
        )
        factor = factor_class(
            db_connection=None, factor_name=setup['factor_name'], start_date=start_date, end_date=config['end_date'],
            use_dynamic_pool=True, monthly_stock_pools=monthly_stock_pools,
            cache_dir=None if config.get("materialize_only") else config.get("cache_dir"),
            rebalance_period_months=pool_config.get('rebalance_period_months', 1),
            rebalance_schedule=pool_config.get('rebalance_schedule', 'quarterly'),
            data_frequency=data_freq, output_frequency=out_freq, analysis_mode=analysis_mode,
            slot=native_slot, slot_config_hash=getattr(native_slot, 'slot_config_hash', None),
            universe_id=pool_config.get('universe_id') or pool_config.get('name'),
            pit_enabled=setup['pit_enabled'], pit_factor_column=setup['pit_factor_column'],
        )
        validate_slot_factor_instance_frequencies(
            native_slot,
            factor,
            expected_input_frequency=data_freq,
            expected_output_frequency=out_freq,
            slot_declared_frequency=config.get("_slot_bar_frequency"),
        )
        if config.get("materialize_only"):
            if factor.cache_dir or getattr(factor, "_batch_shared_data", None) is not None:
                raise ValueError("Unexpected native materialization cache")
        elif shared_context is not None:
            factor._batch_shared_data = shared_context
        return factor, facade_attr("_run_causal_gate_for_factor", _run_causal_gate_for_factor)(factor, config)
    factor = factor_class(
        db_connection=engine,
        factor_name=setup['factor_name'],
        start_date=start_date,
        end_date=config['end_date'],
        use_dynamic_pool=True,
        stock_filters=setup['filters'],
        max_stocks_per_month=setup['max_stocks'],
        sort_by=setup['sort_by'],
        ascending=setup['ascending'],
        cache_dir=config.get('cache_dir'),
        rebalance_period_months=pool_config.get('rebalance_period_months', 1),
        rebalance_schedule=pool_config.get('rebalance_schedule', 'quarterly'),
        monthly_stock_pools=monthly_stock_pools,  # 传递预计算的股票池
        fundamental_table=config.get('fundamental_table', 'factor_data'),
        price_table=config.get('price_table', 'price_data'),
        # DuckDB 高性能后端配置
        db_backend=config.get('db_backend', 'auto'),
        duckdb_path=config.get('duckdb_path'),
        parquet_dir=config.get('parquet_dir'),
        data_config_path=config.get('data_config_path'),
        source_policy=config.get('source_policy'),
        use_duckdb_cache=config.get('use_duckdb_cache', True),
        duckdb_cache_size_mb=config.get('duckdb_cache_size_mb', 2000),
        # PIT 动态复权配置 - 因子计算时启用
        pit_enabled=setup['pit_enabled'],
        pit_factor_column=setup['pit_factor_column'],
    )
    if shared_context is not None:
        factor._batch_shared_data = shared_context
    causal_gate_report = facade_attr("_run_causal_gate_for_factor", _run_causal_gate_for_factor)(factor, config)
    return factor, causal_gate_report


def _local_naive_index_dates(index: pd.Index, factor: Any) -> pd.DatetimeIndex:
    dts = pd.to_datetime(index)
    if getattr(dts, "tz", None) is not None:
        from utils.session_calendar import calendar_timezone

        slot = getattr(factor, "slot", None)
        tz = calendar_timezone(slot.calendar) if slot is not None else "UTC"
        dts = dts.tz_convert(tz).tz_localize(None)
    return pd.DatetimeIndex(dts).normalize()


def _compute_and_filter_dynamic_factor(
    factor_class: type,
    factor: Any,
    factor_name: str,
    config: Dict[str, Any],
    performance: Dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, Optional[tuple[str, str]]]:
    # 先获取未过滤的因子值（包含所有股票），然后在内存中过滤，避免重复查询 23M+ 行
    time_mod = facade_attr("time", time)
    try:
        factor_started = time_mod.perf_counter()
        chunk_size = int(config.get('five_minute_stock_chunk_size', 0) or 0)
        factor_df_unfiltered = facade_attr("_load_factor_value_cache", _load_factor_value_cache)(factor_class, config)
        cache_hit = factor_df_unfiltered is not None
        if not cache_hit:
            factor_df_unfiltered = factor.get_factor_values_unfiltered_chunked(chunk_size)
        analysis_start = pd.Timestamp(config['start_date']).normalize()
        factor_df_unfiltered = factor_df_unfiltered.loc[
            _local_naive_index_dates(factor_df_unfiltered.index, factor) >= analysis_start
        ]
        performance['factor_seconds'] = time_mod.perf_counter() - factor_started
        performance.update(getattr(factor, 'last_performance_metrics', {}))
        performance['factor_value_cache_hit'] = cache_hit
        active_logger().info(f"因子 {factor_name} 值形状 (未过滤): {factor_df_unfiltered.shape}")

        # 在内存中应用动态股票池过滤 - 避免第二次数据库查询
        if hasattr(factor, 'monthly_stock_pools') and factor.monthly_stock_pools and not config.get('materialize_only'):
            from utils.dynamic_stock_pool import apply_date_level_pool_filter_to_wide_df

            if getattr(pd.DatetimeIndex(factor_df_unfiltered.index), "tz", None) is not None:
                orig_idx = factor_df_unfiltered.index
                tmp = factor_df_unfiltered.set_axis(_local_naive_index_dates(orig_idx, factor), axis=0)
                factor_df = apply_date_level_pool_filter_to_wide_df(tmp, factor.monthly_stock_pools).set_axis(orig_idx, axis=0)
            else:
                factor_df = apply_date_level_pool_filter_to_wide_df(
                    factor_df_unfiltered,
                    factor.monthly_stock_pools
                )
            active_logger().info(f"因子 {factor_name} 值形状 (已过滤): {factor_df.shape} (日期级别动态股票池过滤)")
        else:
            factor_df = factor_df_unfiltered.copy()
            active_logger().info(f"因子 {factor_name} 值形状 (已过滤): {factor_df.shape}")

    except Exception as e:
        if config.get('materialize_only') or (
            getattr(factor, 'use_dynamic_pool', False)
            and (
                getattr(factor, 'monthly_stock_pools', None)
                or getattr(factor, 'stock_pools_by_period', None)
            )
        ):
            raise  # Never publish a silently pool-masked fallback panel.
        active_logger().warning(f"获取未过滤因子值失败，回退到传统方式: {e}")
        performance['factor_value_cache_hit'] = False
        factor_df = factor.get_factor_values()
        active_logger().info(f"因子 {factor_name} 值形状 (已过滤): {factor_df.shape}")
        factor_df_unfiltered = factor_df

    materialize_range = None
    if config.get('materialize_only'):
        # Store the computed pool-union panel, not the analysis membership
        # mask. A T-day entrant needs its already-known T-1 value. Training
        # and evaluation apply their own dated pool filters downstream.
        factor_df = factor_df_unfiltered
        start_date = pd.Timestamp(config['start_date']).normalize()
        end_date = pd.Timestamp(config['end_date']).normalize()
        factor_dates = _local_naive_index_dates(factor_df.index, factor)
        factor_df = factor_df.loc[
            (factor_dates >= start_date) & (factor_dates <= end_date)
        ]
        materialize_range = (
            start_date.strftime('%Y-%m-%d'),
            end_date.strftime('%Y-%m-%d'),
        )
    return factor_df, factor_df_unfiltered, materialize_range


def _validate_dynamic_factor_coverage(
    factor_df: pd.DataFrame,
    factor_name: str,
    *,
    min_stocks: int = 5,
) -> Optional[tuple[float, List[Any]]]:
    if factor_df.empty:
        active_logger().warning(f"因子 {factor_name} 没有数据，跳过分析")
        return None
    non_null_count = factor_df.count().sum()
    total_count = factor_df.size
    data_coverage = non_null_count / total_count if total_count > 0 else 0
    active_logger().info(f"因子 {factor_name} 数据覆盖率: {data_coverage:.2%} ({non_null_count}/{total_count})")
    if data_coverage < 0.01:
        active_logger().warning(f"因子 {factor_name} 数据覆盖率过低 ({data_coverage:.2%})，跳过分析")
        return None
    valid_stocks = factor_df.columns[factor_df.count() > 0].tolist()
    if len(valid_stocks) < min_stocks:
        active_logger().warning(f"因子 {factor_name} 有效股票数量过少 ({len(valid_stocks)})，跳过分析")
        return None
    return data_coverage, valid_stocks


def _fetch_and_validate_dynamic_pricing(
    config: Dict[str, Any],
    factor_df: pd.DataFrame,
    factor_name: str,
    performance: Dict[str, Any],
    shared_context: Optional[BatchSharedDataContext],
    runner: Any,
) -> Optional[Dict[str, Any]]:
    all_stocks = list(set(factor_df.columns))
    start_date = factor_df.index.min().strftime('%Y-%m-%d')
    end_date = factor_df.index.max().strftime('%Y-%m-%d')
    periods, n_quantiles, execution_lag = facade_attr("_resolve_eval_params", _resolve_eval_params)(config, runner)
    future_periods = facade_attr("_required_future_sessions", _required_future_sessions)(
        periods, execution_lag, mining_only=bool(config.get('mining_only')),
    )
    time_mod = facade_attr("time", time)
    try:
        price_started = time_mod.perf_counter()
        price_fetcher, pricing = facade_attr("_fetch_batch_pricing", _fetch_batch_pricing)(
            config, all_stocks, start_date, end_date, future_periods, shared_context=shared_context,
        )
        active_logger().info(f"获取了 {len(all_stocks)} 只股票从 {start_date} 到 {end_date} 的价格数据")
        performance['price_fetch_seconds'] = time_mod.perf_counter() - price_started
    except Exception as e:
        active_logger().error(f"获取价格数据失败: {e}")
        return None

    if isinstance(pricing.index, pd.MultiIndex):
        price_stocks = pricing.index.get_level_values(0).unique()
    else:
        price_stocks = pricing.columns if hasattr(pricing, 'columns') else []
    common_stocks = set(all_stocks) & set(price_stocks)
    if len(common_stocks) < 3:
        active_logger().warning(f"因子 {factor_name} 与价格数据的股票交集过少 ({len(common_stocks)})，跳过分析")
        return None
    return {
        'all_stocks': all_stocks,
        'start_date': start_date,
        'end_date': end_date,
        'periods': periods,
        'n_quantiles': n_quantiles,
        'execution_lag': execution_lag,
        'price_fetcher': price_fetcher,
        'pricing': pricing,
        'common_stocks': common_stocks,
    }


def _run_dynamic_mining_only_branch(
    *,
    factor: Any,
    factor_name: str,
    pool_name: str,
    factor_df: pd.DataFrame,
    factor_df_unfiltered: pd.DataFrame,
    data_coverage: float,
    price_bundle: Dict[str, Any],
    performance: Dict[str, Any],
    writer: Any,
    persist_duckdb: bool,
    evidence: dict | None,
    result_out: Optional[Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
) -> bool:
    ic = facade_attr("_compute_mining_only_ic", _compute_mining_only_ic)(
        factor_df, price_bundle['pricing'], price_bundle['periods']
    )
    combined_results = {
        'factor_name': factor_name,
        'pool_type': pool_name,
        'factor_statistics': {
            'factor_shape': factor_df.shape,
            'start_date': price_bundle['start_date'],
            'end_date': price_bundle['end_date'],
            'stock_count': len(price_bundle['all_stocks']),
            'data_coverage': data_coverage,
        },
        'ic': ic,
        'quantile_returns': pd.DataFrame(),
        'performance_metrics': {**performance, 'mining_only': True},
    }
    facade_attr("_record_analysis_statistics", _record_analysis_statistics)(evidence, combined_results)
    if result_out is not None:
        result_out["persist_monthly"] = False
    persisted = facade_attr("_persist_analysis_outputs", _persist_analysis_outputs)(
        factor=factor,
        factor_name=factor_name,
        factor_df_unfiltered=factor_df_unfiltered,
        combined_results=combined_results,
        writer=writer,
        monthly_writer=None,
        persist_duckdb=persist_duckdb,
        result_out=result_out,
        config=config,
    )
    if persisted:
        active_logger().info("PERF_METRICS %s", json.dumps(combined_results['performance_metrics'], ensure_ascii=False, sort_keys=True))
    return persisted


def _evaluate_and_persist_dynamic_factor(
    *,
    factor: Any,
    factor_name: str,
    pool_config: Dict[str, Any],
    pool_name: str,
    pool_description: str,
    config: Dict[str, Any],
    factor_df: pd.DataFrame,
    factor_df_unfiltered: pd.DataFrame,
    data_coverage: float,
    valid_stocks: List[Any],
    price_bundle: Dict[str, Any],
    performance: Dict[str, Any],
    analysis_started: float,
    causal_gate_report: Optional[Dict[str, Any]],
    writer: Any,
    monthly_writer: Any,
    runner: Any,
    shared_context: Optional[BatchSharedDataContext],
    persist_duckdb: bool,
    evidence: dict | None,
    result_out: Optional[Dict[str, Any]],
) -> bool:
    periods = price_bundle['periods']
    n_quantiles = price_bundle['n_quantiles']
    execution_lag = price_bundle['execution_lag']
    pricing = price_bundle['pricing']
    price_fetcher = price_bundle['price_fetcher']
    all_stocks = price_bundle['all_stocks']
    start_date = price_bundle['start_date']
    end_date = price_bundle['end_date']
    common_stocks = price_bundle['common_stocks']

    use_legacy_adapter = facade_attr("_use_legacy_alphalens_adapter", _use_legacy_alphalens_adapter)(config, runner)
    publish_bar_eval = config.get("_bar_evaluation_directory") is not None and not use_legacy_adapter
    runner_cls = facade_attr("AlphalensRunner", AlphalensRunner)
    active_runner = (
        runner if runner is not None
        else runner_cls(n_quantiles=n_quantiles, periods=periods, execution_lag=execution_lag)
        if use_legacy_adapter else None
    )

    time_mod = facade_attr("time", time)
    try:
        eval_started = time_mod.perf_counter()
        if publish_bar_eval:
            eval_results = _publish_bar_evaluation(
                config, factor_name=factor_name, pool_name=pool_name, factors=factor_df,
                pricing=pricing, price_fetcher=price_fetcher, runner=active_runner,
                periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
                shared_context=shared_context, engine=getattr(factor, 'db_connection', None),
                pool_mask=factor_df.notna(),
            )
            if eval_results is None and config.get("neutralization_modes") is not None and "raw" not in config["neutralization_modes"]:
                source_sig = facade_attr("_pool_snapshot_fingerprint", _pool_snapshot_fingerprint)(config, [pool_config])
                forward_returns = facade_attr("_resolve_batch_forward_returns", _resolve_batch_forward_returns)(
                    config, pricing, all_stocks, start_date, end_date, periods, execution_lag,
                    pool_name=pool_name, source_signature=source_sig, shared_context=shared_context,
                )
                eval_results = facade_attr("_evaluate_daily_with_engine", _evaluate_daily_with_engine)(
                    factor_df, pricing, forward_returns, periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
                )
        else:
            source_sig = facade_attr("_pool_snapshot_fingerprint", _pool_snapshot_fingerprint)(config, [pool_config])
            forward_returns = facade_attr("_resolve_batch_forward_returns", _resolve_batch_forward_returns)(
                config, pricing, all_stocks, start_date, end_date, periods, execution_lag,
                pool_name=pool_name, source_signature=source_sig,
                shared_context=shared_context,
            )
            if active_runner is not None:
                eval_results = active_runner.run(factor_df, pricing, forward_returns)
            else:
                eval_results = facade_attr("_evaluate_daily_with_engine", _evaluate_daily_with_engine)(
                    factor_df, pricing, forward_returns, periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
                )
        elapsed = time_mod.perf_counter() - eval_started
        performance['evaluation_seconds'] = elapsed
        performance['alphalens_seconds'] = elapsed
        active_logger().info(f"完成 {factor_name} 的因子评测分析（包含IC/IR分析）")
    except Exception as e:
        active_logger().error(f"因子评测分析失败: {e}", exc_info=True)
        return False

    # 组合结果 - Fix the data structure to prevent KeyError 'ic'
    combined_results = {
        'factor_name': factor_name,
        'pool_type': pool_name,
        'pool_description': pool_description,
        'factor_statistics': {
            'factor_shape': factor_df.shape,
            'start_date': start_date,
            'end_date': end_date,
            'stock_count': len(all_stocks),
            'data_coverage': data_coverage,
            'valid_stocks': len(valid_stocks),
            'common_stocks': len(common_stocks),
        },
    }
    facade_attr("_merge_evaluation_results", _merge_evaluation_results)(combined_results, eval_results, factor_name)
    performance['analysis_before_persist_seconds'] = time_mod.perf_counter() - analysis_started
    combined_results['performance_metrics'] = performance.copy()
    if causal_gate_report is not None:
        combined_results['causal_gate'] = causal_gate_report
    persist_started = time_mod.perf_counter()
    facade_attr("_record_analysis_statistics", _record_analysis_statistics)(evidence, combined_results)
    if not publish_bar_eval:
        _publish_bar_evaluation(
            config, factor_name=factor_name, pool_name=pool_name, factors=factor_df,
            pricing=pricing, price_fetcher=price_fetcher, runner=active_runner,
            periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
            shared_context=shared_context, engine=getattr(factor, 'db_connection', None),
            pool_mask=factor_df.notna(), return_legacy_results=False,
        )
    if result_out is not None:
        result_out["persist_monthly"] = True
    facade_attr("_persist_analysis_outputs", _persist_analysis_outputs)(
        factor=factor,
        factor_name=factor_name,
        factor_df_unfiltered=factor_df_unfiltered,
        combined_results=combined_results,
        writer=writer,
        monthly_writer=monthly_writer,
        persist_duckdb=persist_duckdb,
        result_out=result_out,
        config=config,
    )
    performance['persist_seconds'] = time_mod.perf_counter() - persist_started
    performance['total_seconds'] = time_mod.perf_counter() - analysis_started
    active_logger().info("PERF_METRICS %s", json.dumps(performance, ensure_ascii=False, sort_keys=True))
    facade_attr("log_pool_statistics", log_pool_statistics)(factor, pool_name, pool_description)
    return True


def analyze_factor_dynamic(
    factor_class,
    pool_config,
    config,
    engine,
    writer,
    monthly_writer,
    monthly_stock_pools=None,
    *,
    evidence: dict | None = None,
    runner: Any = None,
    shared_context: Optional[BatchSharedDataContext] = None,
    persist_duckdb: bool = True,
    result_out: Optional[Dict[str, Any]] = None,
):
    """
    使用动态股票池分析单个因子

    Args:
        factor_class: 因子类
        pool_config: 股票池配置字典，包含name, description, filters等
        config: 全局配置
        engine: 数据库引擎
        monthly_stock_pools: 预计算的动态股票池（可选）
    """
    setup = facade_attr("_parse_dynamic_factor_setup", _parse_dynamic_factor_setup)(factor_class, pool_config, config)
    factor_name = setup['factor_name']
    performance = {'factor_name': factor_name}
    analysis_started = setup['analysis_started']

    try:
        snapshot = None
        snapshot_mode = setup.get('db_snapshot_mode') or resolve_optional_db_snapshot_mode(config)
        slot = config.get("_slot")
        if (config.get("materialize_only") and evidence is not None
                and getattr(slot, "provider_kind", None) == "cn_equity_bars"):
            from backtest_and_analysis.evaluation.acceptance_binding import database_snapshot, try_database_snapshot

            snapshot = try_database_snapshot(slot.bar_feed.connection, snapshot_mode=snapshot_mode)
        factor, causal_gate_report = facade_attr("_instantiate_dynamic_factor", _instantiate_dynamic_factor)(
            factor_class, pool_config, config, engine, monthly_stock_pools, shared_context, setup,
        )
        factor_df, factor_df_unfiltered, materialize_range = facade_attr(
            "_compute_and_filter_dynamic_factor", _compute_and_filter_dynamic_factor
        )(
            factor_class, factor, factor_name, config, performance,
        )
        min_stocks = int(config.get(
            "min_cross_section_size",
            config.get("min_stocks", 1 if (config.get("materialize_only") and config.get("_slot") is not None) else 5),
        ))
        coverage_info = facade_attr("_validate_dynamic_factor_coverage", _validate_dynamic_factor_coverage)(
            factor_df, factor_name, min_stocks=min_stocks,
        )
        if coverage_info is None:
            return False
        data_coverage, valid_stocks = coverage_info

        if materialize_range is not None:
            if (evidence is not None and config.get("_slot") is not None
                    and not getattr(factor, "_uses_legacy_panel_adapter", False)):
                if snapshot is not None:
                    if factor.slot.bar_feed.connection is not slot.bar_feed.connection or (
                        database_snapshot(factor.slot.bar_feed.connection, snapshot_mode=snapshot_mode) != snapshot
                    ):
                        raise ValueError("Materialization snapshot changed")
                    evidence.update(snapshot)
                evidence["period_pools_map_mat"] = getattr(factor, "monthly_stock_pools", None)
                evidence["effective_cache_paths"] = materialization_cache_paths(
                    factor_class, config, performance["factor_value_cache_hit"],
                )
            persist_factor_id = setup.get('factor_id')
            return facade_attr("_persist_materialized_factor_values", _persist_materialized_factor_values)(
                factor=factor,
                factor_name=factor_name,
                factor_df=factor_df,
                writer=writer,
                start_date=materialize_range[0],
                end_date=materialize_range[1],
                **({"factor_id": persist_factor_id} if persist_factor_id is not None else {}),
                **({"evidence": evidence} if evidence is not None else {}),
            )

        price_bundle = facade_attr("_fetch_and_validate_dynamic_pricing", _fetch_and_validate_dynamic_pricing)(
            config, factor_df, factor_name, performance, shared_context, runner,
        )
        if price_bundle is None:
            return False

        if config.get('mining_only'):
            return facade_attr("_run_dynamic_mining_only_branch", _run_dynamic_mining_only_branch)(
                factor=factor,
                factor_name=factor_name,
                pool_name=setup['pool_name'],
                factor_df=factor_df,
                factor_df_unfiltered=factor_df_unfiltered,
                data_coverage=data_coverage,
                price_bundle=price_bundle,
                performance=performance,
                writer=writer,
                persist_duckdb=persist_duckdb,
                evidence=evidence,
                result_out=result_out,
                config=config,
            )

        return facade_attr("_evaluate_and_persist_dynamic_factor", _evaluate_and_persist_dynamic_factor)(
            factor=factor,
            factor_name=factor_name,
            pool_config=pool_config,
            pool_name=setup['pool_name'],
            pool_description=setup['pool_description'],
            config=config,
            factor_df=factor_df,
            factor_df_unfiltered=factor_df_unfiltered,
            data_coverage=data_coverage,
            valid_stocks=valid_stocks,
            price_bundle=price_bundle,
            performance=performance,
            analysis_started=analysis_started,
            causal_gate_report=causal_gate_report,
            writer=writer,
            monthly_writer=monthly_writer,
            runner=runner,
            shared_context=shared_context,
            persist_duckdb=persist_duckdb,
            evidence=evidence,
            result_out=result_out,
        )
    except Exception as e:
        from utils.time_axis.frequency import SlotFrequencyMismatchError

        if isinstance(e, SlotFrequencyMismatchError):
            raise
        active_logger().error(f"分析因子 {factor_name} 时出错: {e}", exc_info=True)
        if result_out is not None:
            result_out["error"] = str(e)
        return False
