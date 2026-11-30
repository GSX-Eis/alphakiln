"""VectorBT backtest bridge, benchmark suite, and trial-outcome validation helpers."""

from __future__ import annotations

import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factor_synthesis.core import (
    get_complete_price_data as core_get_complete_price_data,
    get_factor_ratio_data as core_get_factor_ratio_data,
)
from factor_synthesis.core.factor_data_loader import PITValidationError
from factor_synthesis.vectorbt_adapter import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.benchmark_suite import (
    fixed_benchmark_cache_path,
    is_equal_rank_average_config,
    run_benchmark_suite,
    winsorized_zscore_panel,
)
from utils.market_db.identity import market_db_identity


def safe_float(value: Any) -> Optional[float]:
    """Return *value* as a finite float, or ``None`` if empty/non-finite."""
    try:
        if value is None or value == "":
            return None
        numeric = float(value)
        if np.isnan(numeric) or np.isinf(numeric):
            return None
        return numeric
    except (TypeError, ValueError):
        return None


def build_backtest_signature(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact rounded signature dictionary from a VectorBT summary."""
    annual_returns = summary.get("annual_returns", {})
    yearly: Dict[str, float] = {}
    if isinstance(annual_returns, dict):
        for year, value in annual_returns.items():
            numeric = safe_float(value)
            if numeric is not None:
                yearly[str(year)] = round(numeric, 6)
    fields = {
        "annual_return": summary.get("annual_return"),
        "total_return": summary.get("total_return"),
        "max_drawdown": summary.get("max_drawdown"),
        "sharpe_ratio": summary.get("sharpe_ratio"),
        "sortino_ratio": summary.get("sortino_ratio"),
        "top_pct": summary.get("top_pct"),
    }
    signature: Dict[str, Any] = {
        key: (
            round(numeric, 6) if (numeric := safe_float(value)) is not None else None
        )
        for key, value in fields.items()
    }
    signature["yearly_returns"] = yearly
    return signature


def pure_blend_fallback_factor(bundle_path: str | None) -> str | None:
    """Return the sole 100% blend factor when every bundle model is blend-only."""
    if not bundle_path:
        return None
    try:
        with open(bundle_path, encoding="utf-8") as handle:
            models = json.load(handle).get("index", {}).get("models", [])
    except (OSError, ValueError, AttributeError):
        return None
    factor_name = None
    for model in models:
        weights = model.get("blend_weights", {})
        if (
            not model.get("blend_only")
            or model.get("weights")
            or not np.isclose(float(model.get("blend_with_original_ratio", 0.0)), 1.0)
            or len(weights) != 1
        ):
            return None
        current_name, current_weight = next(iter(weights.items()))
        if not np.isclose(float(current_weight), 1.0):
            return None
        if factor_name not in (None, current_name):
            return None
        factor_name = current_name
    return factor_name if models else None


def merge_replay_scores_into_parent_cache(
    cache_path: str | Path, snapshot_path: str | Path
) -> Path:
    """Merge exact VectorBT replay scores into the daily parent cache."""
    cache_path = Path(cache_path)
    snapshot_path = Path(snapshot_path)
    cache_frame = pd.read_parquet(cache_path)
    if "composite_value" not in cache_frame or not isinstance(
        cache_frame.index, pd.MultiIndex
    ):
        raise ValueError(f"invalid parent composite cache: {cache_path}")

    if snapshot_path.suffix == ".parquet":
        snapshot = pd.read_parquet(snapshot_path)
    else:
        snapshot = pd.read_csv(snapshot_path)
    required = {"factor_date", "stock_code", "composite_score"}
    if not required.issubset(snapshot.columns):
        raise ValueError(f"invalid replay score snapshot: {snapshot_path}")

    replay = snapshot.loc[:, sorted(required)].rename(
        columns={"factor_date": "date", "composite_score": "composite_value"}
    )
    replay["date"] = pd.to_datetime(replay["date"])
    replay["composite_value"] = pd.to_numeric(
        replay["composite_value"], errors="coerce"
    )
    replay = replay.set_index(["date", "stock_code"])["composite_value"]
    if replay.index.duplicated().any() or replay.isna().any():
        raise ValueError(f"invalid replay score values: {snapshot_path}")

    baseline = pd.to_numeric(cache_frame["composite_value"], errors="coerce")
    if baseline.index.duplicated().any() or baseline.isna().any():
        raise ValueError(f"invalid parent composite values: {cache_path}")
    merged = pd.concat([baseline, replay])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    temporary = cache_path.with_name(f".{cache_path.name}.tmp")
    try:
        merged.rename("composite_value").to_frame().to_parquet(temporary)
        os.replace(temporary, cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    return cache_path


def wide_factor_panel(frame: pd.DataFrame, factor_name: str) -> pd.DataFrame:
    """Convert one loaded long factor column into the VectorBT score matrix."""
    if factor_name not in frame.columns:
        return pd.DataFrame()
    series = frame[factor_name]
    if not isinstance(series.index, pd.MultiIndex):
        return pd.DataFrame(series)
    return series.unstack(level="stock_code").sort_index()


def extract_portfolio_returns(portfolio: Any) -> Optional[pd.Series]:
    """Extract a clean datetime-indexed net return series from a VectorBT portfolio."""
    if portfolio is None:
        return None
    try:
        returns = portfolio.returns()
        if isinstance(returns, pd.DataFrame):
            if returns.empty:
                return None
            series = returns.iloc[:, 0] if returns.shape[1] == 1 else returns.mean(axis=1)
        else:
            series = pd.Series(returns)
        series.index = pd.to_datetime(series.index)
        series = pd.to_numeric(series, errors="coerce").dropna()
        return series if not series.empty else None
    except Exception:
        return None


def get_complete_price_data_for_vectorbt(
    synth: Any, stocks: list, start_date: str, end_date: str
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Fetch complete close prices and corporate-action factor ratios for VectorBT."""
    slot_arg = synth._get_slot() if synth._use_slot_feeds() else None
    freq_arg = getattr(synth, "frequency", "1d")
    price_df = core_get_complete_price_data(
        price_conn=synth._get_price_conn(),
        price_table=synth.price_table,
        stocks=stocks,
        start_date=start_date,
        end_date=end_date,
        custom_logger=synth.logger,
        pit_enabled=synth._effective_pit_enabled(),
        slot=slot_arg,
        frequency=freq_arg,
    )

    factor_ratio_df = core_get_factor_ratio_data(
        price_conn=synth._get_price_conn(),
        price_table=synth.price_table,
        stocks=stocks,
        start_date=start_date,
        end_date=end_date,
        custom_logger=synth.logger,
        slot=slot_arg,
        frequency=freq_arg,
    )

    return price_df, factor_ratio_df


def write_p2_benchmark_report(synth: Any, report: Dict[str, Any]) -> Optional[str]:
    """Record benchmark report in execution metrics and persist JSON if configured."""
    if hasattr(synth, "_execution_metrics"):
        synth._execution_metrics["benchmark_reports"].append(report)
    output_dir = synth.config.get("output_settings", {}).get(
        "diagnostics_output_dir"
    )
    if not output_dir:
        return None
    path = Path(output_dir).expanduser() / "benchmark_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return str(path)


def run_p2_benchmark_suite(
    synth: Any,
    *,
    base_config: Dict[str, Any],
    price_wide: pd.DataFrame,
    open_wide: Optional[pd.DataFrame],
    factor_ratio_df: Optional[pd.DataFrame],
    dynamic_pools: Dict[str, list[str]],
    candidate_result: Dict[str, Any],
    candidate_gross_result: Optional[Dict[str, Any]],
    factor1_name: str,
    rank_average_factors: List[str],
    quality_filter_factors: List[str],
    random_seeds: int,
    factor1_panel_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Run the P2 benchmark suite against Factor1/rank-average/quality baselines."""
    start_date = synth.config["analysis_period"]["start_date"]
    end_date = synth.config["analysis_period"]["end_date"]
    stock_filter = set(price_wide.columns)
    requested = [factor1_name, *rank_average_factors, *quality_filter_factors]
    requested = list(dict.fromkeys(name for name in requested if name))
    raw = synth.load_factor_data(
        requested, start_date, end_date, stock_filter=stock_filter
    )
    factor1_panel = factor1_panel_override
    if factor1_panel is None:
        factor1_panel = synth._wide_factor_panel(raw, factor1_name)
        if not factor1_panel.empty:
            factor1_panel = winsorized_zscore_panel(factor1_panel)

    rank_average_score = None
    if rank_average_factors:
        panels = [
            synth._wide_factor_panel(raw, name) for name in rank_average_factors
        ]
        panels = [panel for panel in panels if not panel.empty]
        if panels:
            ranked = [panel.rank(axis=1, pct=True) for panel in panels]
            rank_average_score = sum(ranked) / len(ranked)

    quality_score = None
    if quality_filter_factors:
        panels = [
            synth._wide_factor_panel(raw, name) for name in quality_filter_factors
        ]
        panels = [panel for panel in panels if not panel.empty]
        if panels:
            # Keep only names above the cross-sectional median quality score;
            # all-equal weighting then creates a genuine quality-filtered EW.
            mean_rank = sum(panel.rank(axis=1, pct=True) for panel in panels) / len(
                panels
            )
            quality_score = mean_rank.where(mean_rank >= 0.5)

    methods = synth.config.get("synthesis_methods", {})
    method_config = next(iter(methods.values()), {}) if len(methods) == 1 else {}
    factor_group = method_config.get("factor_group")
    candidate_factors = (
        synth.config.get("factor_groups", {})
        .get(factor_group, {})
        .get("factors", [])
        if factor_group
        else []
    )
    candidate_is_rank_average = is_equal_rank_average_config(
        method_config, list(candidate_factors), rank_average_factors
    )

    cache_path = None
    benchmark_config = (
        synth.config.get("performance_evaluation", {})
        .get("benchmark_suite", {})
    )
    parent_benchmark = str(
        benchmark_config.get("parent_benchmark", "factor1_top")
    )
    selection_rows = (
        candidate_result.get("selection_diagnostics", {}).get("rows", [])
        if isinstance(candidate_result, dict)
        else []
    )
    candidate_rebalance_dates = [
        pd.Timestamp(row["date"]).normalize()
        for row in selection_rows
        if isinstance(row, dict) and row.get("date")
    ]
    if benchmark_config.get("cache_fixed_benchmarks", True):
        cache_dir = benchmark_config.get(
            "fixed_cache_dir", "outputs/synthesis/benchmark_cache"
        )
        cache_path = fixed_benchmark_cache_path(
            cache_dir=cache_dir,
            base_config=base_config,
            price_df=price_wide,
            open_df=open_wide,
            factor_ratio_df=factor_ratio_df,
            dynamic_pools=dynamic_pools,
            factor1_panel=factor1_panel,
            rank_average_score=rank_average_score,
            quality_score=quality_score,
            candidate_is_rank_average=candidate_is_rank_average,
            random_seeds=random_seeds,
            rebalance_dates=candidate_rebalance_dates,
        )

    report = run_benchmark_suite(
        base_config=base_config,
        price_df=price_wide,
        open_df=open_wide,
        factor_ratio_df=factor_ratio_df,
        dynamic_pools=dynamic_pools,
        factor1_panel=factor1_panel,
        rank_average_score=rank_average_score,
        quality_score=quality_score,
        candidate_result=candidate_result,
        candidate_gross_result=candidate_gross_result,
        candidate_is_rank_average=candidate_is_rank_average,
        random_seeds=random_seeds,
        fixed_cache_path=cache_path,
        parent_benchmark=parent_benchmark,
    )
    report["assumptions"]["pit"] = dict(getattr(synth, "pit_config", {}) or {})
    report["assumptions"]["tradability"] = {
        "enable_tday_filter": bool(
            base_config.get("top_k_strategy", {}).get("enable_tday_filter", True)
        ),
        "pool_filters": list(synth.config.get("stock_pool", {}).get("filters", [])),
    }
    report["assumptions"]["cost_and_slippage"] = {
        "cost_rate": base_config.get("top_k_strategy", {}).get("cost_rate", 0.003),
        "slippage": base_config.get("top_k_strategy", {}).get("slippage", 0.0),
    }
    return report


def run_vectorbt_backtest(
    synth: Any,
    factor_df: pd.DataFrame,
    factor_name: str,
    pricing: pd.Series,
    *,
    synthesis_name: Optional[str] = None,
    runner_cls: Any = VectorBTBacktestRunner,
) -> None:
    """Run VectorBT Top-K strategy backtest(s) for a synthesized factor."""
    try:
        pe_config = synth.config.get("performance_evaluation", {})
        top_k_cfg = pe_config.get("top_k_strategy", {})
        cal_cfg = synth.config.get("calendar_filters", {})
        cal_cfg_for_backtest = dict(cal_cfg) if isinstance(cal_cfg, dict) else {}
        if not getattr(synth, "skip_months_backtest", True):
            cal_cfg_for_backtest["skip_months"] = []

        # [CLOUD-ALIGNED] 使用 bundle_path 加载模型 (与云端对齐)
        bundle_path = None
        factor_db_path = None

        synthesis_methods = synth.config.get("synthesis_methods", {})
        method_name = synth._resolve_active_synthesis_name(
            factor_name, synthesis_name=synthesis_name
        )
        synthesis_method = None
        if method_name is not None:
            method_cfg = synthesis_methods[method_name]
            synthesis_method = method_cfg.get("method", "lasso")

            if synthesis_method == "lasso":
                output_dir = synth.config.get("output_settings", {}).get(
                    "weights_output_dir", "./results"
                )
                bundle_path = os.path.join(
                    output_dir, f"lasso_model_bundle_{method_name}.json"
                )

                if os.path.exists(bundle_path):
                    synth.logger.info(
                        f"[VectorBT] 使用云端对齐管线 (Lasso): {bundle_path}"
                    )
                else:
                    synth.logger.warning(
                        f"[VectorBT] Bundle 文件未找到: {bundle_path}，跳过回测"
                    )
                    return

                db_cfg = synth.config.get("database", {}).get("factor_db", {})
                factor_db_path = db_cfg.get("duckdb_path")
            elif synthesis_method == "lightgbm":
                output_dir = synth.config.get("output_settings", {}).get(
                    "model_output_dir", "./results/lightgbm_models"
                )
                bundle_path = os.path.join(
                    output_dir, f"lgb_model_bundle_{method_name}.json"
                )

                if os.path.exists(bundle_path):
                    synth.logger.info(
                        f"[VectorBT] 使用云端对齐管线 (LightGBM): {bundle_path}"
                    )
                else:
                    synth.logger.warning(
                        f"[VectorBT] Bundle 文件未找到: {bundle_path}，跳过回测"
                    )
                    return

                db_cfg = synth.config.get("database", {}).get("factor_db", {})
                factor_db_path = db_cfg.get("duckdb_path")
            elif synthesis_method == "weighted_sum":
                output_dir = synth.config.get("output_settings", {}).get(
                    "weights_output_dir", "./results"
                )
                bundle_path = os.path.join(
                    output_dir, f"weighted_sum_bundle_{method_name}.json"
                )

                if os.path.exists(bundle_path):
                    synth.logger.info(
                        f"[VectorBT] 使用云端对齐管线 (weighted_sum): {bundle_path}"
                    )
                else:
                    synth.logger.warning(
                        f"[VectorBT] Bundle 文件未找到: {bundle_path}，跳过回测"
                    )
                    return

                db_cfg = synth.config.get("database", {}).get("factor_db", {})
                factor_db_path = db_cfg.get("duckdb_path")
            elif synthesis_method == "size_conditional_elasticnet":
                bundle_path = None
                factor_db_path = None
            else:
                synth.logger.warning(
                    f"[VectorBT] 不支持的合成方法 ({synthesis_method})，跳过回测"
                )
                return

        if factor_db_path:
            factor_db_path = str(Path(factor_db_path).expanduser().resolve())
        else:
            factor_db_path = synth.factor_duckdb_path

        price_db_path = synth.price_duckdb_path
        price_conn = synth._get_price_conn()

        output_cfg = synth.config.get("output_settings", {})
        save_alignment_data = output_cfg.get("save_alignment_data", False)
        alignment_output_format = output_cfg.get(
            "alignment_output_format", "parquet"
        )

        experiment_name = (
            method_name
            if method_name is not None
            else output_cfg.get("composite_factor_prefix", "unnamed_experiment")
        )

        start_date = synth.config["analysis_period"]["start_date"]
        end_date = synth.config["analysis_period"]["end_date"]

        try:
            all_stocks = pricing.index.get_level_values("asset").unique().tolist()
        except Exception:
            all_stocks = (
                list(factor_df.columns) if hasattr(factor_df, "columns") else []
            )

        price_wide, factor_ratio_df = synth._get_complete_price_data_for_vectorbt(
            all_stocks, start_date, end_date
        )

        if price_wide is None or price_wide.empty:
            synth.logger.warning(
                "[VectorBT] 无法获取完整价格数据，回退到已过滤的价格数据"
            )
            try:
                price_wide = pricing.unstack(level="asset")
            except Exception:
                price_reset = pricing.reset_index()
                price_reset.columns = ["asset", "date", "close"]
                price_wide = price_wide.pivot(
                    index="date", columns="asset", values="close"
                )
            price_wide.index = pd.to_datetime(price_wide.index)
            price_wide = price_wide.sort_index()
            factor_ratio_df = None

        slot_arg = synth._get_slot() if synth._use_slot_feeds() else None

        explicit_close_slot = (
            slot_arg is not None
            and slot_arg.slot_id != "jq_ashare_local"
            and slot_arg.microstructure.execution_profile.entry_price_field == "close"
        )
        if explicit_close_slot:
            open_wide = None
            synth.logger.info(
                "[VectorBT] 显式插槽 %s 配置 entry_price_field='close'，跳过开盘价读取",
                slot_arg.slot_id,
            )
        else:
            open_wide = synth._get_open_price_data(
                list(price_wide.columns),
                start_date,
                end_date,
            )
            if open_wide is None:
                synth.logger.warning("[VectorBT] 无法获取开盘价，将使用收盘价执行订单")

        if isinstance(factor_df.index, pd.MultiIndex):
            factor_wide = factor_df.unstack(level="stock_code")
            if isinstance(factor_wide.columns, pd.MultiIndex):
                factor_wide.columns = factor_wide.columns.get_level_values(-1)
        else:
            factor_wide = factor_df

        factor_wide.index = pd.to_datetime(factor_wide.index)
        factor_wide = factor_wide.sort_index()
        pure_blend_parent_panel = None
        extra_market_factor_inputs: Optional[Dict[str, Any]] = None
        pure_blend_factor = pure_blend_fallback_factor(bundle_path)
        if pure_blend_factor:
            raw_parent = synth.load_factor_data(
                [pure_blend_factor],
                start_date,
                end_date,
                stock_filter=set(price_wide.columns),
            )
            raw_parent_inputs = raw_parent.attrs.get("market_factor_inputs")
            if isinstance(raw_parent_inputs, Mapping):
                extra_market_factor_inputs = dict(raw_parent_inputs)
            pure_blend_parent_panel = winsorized_zscore_panel(
                synth._wide_factor_panel(raw_parent, pure_blend_factor)
            )
            if pure_blend_parent_panel.empty:
                synth.logger.warning(
                    "[VectorBT] 纯基准回退缺少 %s 数据，停止回测",
                    pure_blend_factor,
                )
                return
            factor_wide = pure_blend_parent_panel

        pool_start_date = synth.config["analysis_period"]["start_date"]
        pool_end_date = synth.config["analysis_period"]["end_date"]
        dynamic_pools = synth._compute_dynamic_pools_for_topk(
            pool_start_date, pool_end_date
        )

        from utils.contracts.execution_result import resolve_backtest_candidates

        selection_candidates = resolve_backtest_candidates(top_k_cfg)

        benchmark_cfg = pe_config.get("benchmark_suite", {})
        reuse_scores = len(selection_candidates) > 1 or benchmark_cfg.get(
            "enabled", False
        )
        factor_load_cache: dict | None = {} if reuse_scores else None
        synthesis_score_cache: dict | None = {} if reuse_scores else None

        rebalance_freq = str(top_k_cfg.get("rebalance_freq") or "weekly")
        freq_arg = getattr(synth, "frequency", "1d")
        store_arg = getattr(synth, "factor_values_store", None)
        identities_arg = getattr(synth, "factor_identities", None)
        fp_instruments = sorted(
            set(map(str, price_wide.columns))
            | {
                str(s)
                for pool_vals in (dynamic_pools or {}).values()
                for s in (pool_vals or ())
            }
        )
        execution_bars_fp = synth._compute_execution_bars_fingerprint(
            price_wide=price_wide,
            open_wide=open_wide,
            factor_ratio_df=factor_ratio_df,
            slot=slot_arg,
            price_conn=price_conn,
            frequency=freq_arg,
            instruments=fp_instruments,
            start_date=start_date,
            end_date=end_date,
            top_k_cfg=top_k_cfg,
            price_table=getattr(synth, "price_table", "price_data_daily"),
        )

        for selection_mode, resolved_pct, top_k_value in selection_candidates:
            iter_top_k_cfg = dict(top_k_cfg)
            if (
                synthesis_method == "size_conditional_elasticnet"
                or pure_blend_parent_panel is not None
            ):
                iter_top_k_cfg["score_source"] = "input_factor"
            iter_top_k_cfg["top_pct"] = resolved_pct
            iter_top_k_cfg["top_k"] = top_k_value
            iter_runner_config = {
                "top_k_strategy": iter_top_k_cfg,
                "calendar_filters": cal_cfg_for_backtest,
            }
            trial_id = synth._build_backtest_trial_id(
                factor_name=factor_name,
                selection_mode=selection_mode,
                top_pct=resolved_pct,
                top_k=top_k_value,
                synthesis_name=method_name,
            )
            pct_label = (
                f"top_pct={resolved_pct}"
                if resolved_pct is not None
                else f"top_k={top_k_value}"
            )
            synth.logger.info(f"[VectorBT] 运行回测: {pct_label}")

            runner = None
            effective_allow_short = False
            effective_benchmark = None
            effective_exec_profile = None
            effective_universe_filter = None
            try:
                try:
                    runner = runner_cls(
                        iter_runner_config,
                        logger=synth.logger,
                        bundle_path=bundle_path,
                        factor_db_path=factor_db_path,
                        factor_db_conn=None,
                        price_db_path=price_db_path,
                        price_db_conn=price_conn,
                        save_alignment_data=save_alignment_data,
                        alignment_output_dir=output_cfg.get(
                            "alignment_output_dir", "outputs/synthesis/alignment"
                        ),
                        experiment_name=experiment_name,
                        alignment_output_format=alignment_output_format,
                        return_series_output_dir=synth.return_series_output_dir,
                        return_series_trial_id=trial_id
                        if synth.return_series_output_dir
                        else None,
                        return_series_metadata={
                            "run_id": synth.run_id,
                            "selected_config_path": str(
                                Path(synth.config_path).expanduser().resolve()
                            ),
                        },
                        diagnostics_output_dir=synth.config.get(
                            "output_settings", {}
                        ).get("diagnostics_output_dir"),
                        factor_load_cache=factor_load_cache,
                        synthesis_score_cache=synthesis_score_cache,
                        slot=slot_arg,
                        frequency=freq_arg,
                        factor_values_store=store_arg,
                        factor_identities=identities_arg,
                    )

                    results = runner.run_backtest(
                        factor_df=factor_wide,
                        price_df=price_wide,
                        open_df=open_wide,
                        factor_ratio_df=factor_ratio_df,
                        dynamic_pools=dynamic_pools,
                        rebalance_freq=rebalance_freq,
                    )
                    effective_allow_short = bool(runner.allow_short)
                    effective_benchmark = runner.benchmark_instrument
                    effective_exec_profile = synth._resolve_effective_execution_profile(
                        runner=runner,
                        slot=slot_arg,
                    )
                    effective_universe_filter = synth._resolve_universe_filter_snapshot(
                        iter_top_k_cfg, runner=runner, slot=slot_arg
                    )
                finally:
                    if runner is not None:
                        with suppress(Exception):
                            runner.close()
            except PITValidationError:
                raise
            except Exception as cand_exc:
                synth._vectorbt_result_summaries.append(
                    {
                        "synthesis_name": method_name,
                        "factor_name": factor_name,
                        "trial_id": trial_id,
                        "selection_mode": selection_mode,
                        "top_k": top_k_value,
                        "top_pct": resolved_pct,
                        "error": str(cand_exc),
                    }
                )
                synth.logger.error(f"[VectorBT] 回测异常 ({pct_label}, trial_id={trial_id}): {cand_exc}")
                continue

            if (
                "error" not in results
                and save_alignment_data
                and synthesis_method == "lasso"
            ):
                snapshot_suffix = (
                    "parquet" if alignment_output_format == "parquet" else "csv"
                )
                snapshot_path = (
                    Path(
                        output_cfg.get(
                            "alignment_output_dir", "outputs/synthesis/alignment"
                        )
                    )
                    / experiment_name
                    / f"factor_values_snapshot.{snapshot_suffix}"
                )
                merge_replay_scores_into_parent_cache(
                    synth._composite_cache_path(method_name), snapshot_path
                )

            candidate_gross_result = None
            if (
                "error" not in results
                and benchmark_cfg.get("enabled", False)
                and not getattr(synth, "_p2_benchmark_done", False)
            ):
                gross_top_k_cfg = dict(iter_top_k_cfg)
                gross_top_k_cfg["cost_rate"] = 0.0
                gross_top_k_cfg["slippage"] = 0.0
                gross_runner = runner_cls(
                    {
                        "top_k_strategy": gross_top_k_cfg,
                        "calendar_filters": cal_cfg_for_backtest,
                    },
                    logger=synth.logger,
                    bundle_path=bundle_path,
                    factor_db_path=factor_db_path,
                    price_db_path=price_db_path,
                    price_db_conn=price_conn,
                    return_series_metadata={
                        "run_id": synth.run_id,
                        "selected_config_path": str(
                            Path(synth.config_path).expanduser().resolve()
                        ),
                    },
                    factor_load_cache=factor_load_cache,
                    synthesis_score_cache=synthesis_score_cache,
                    slot=slot_arg,
                    frequency=freq_arg,
                    factor_values_store=store_arg,
                    factor_identities=identities_arg,
                )
                try:
                    candidate_gross_result = gross_runner.run_backtest(
                        factor_df=factor_wide,
                        price_df=price_wide,
                        open_df=open_wide,
                        factor_ratio_df=factor_ratio_df,
                        dynamic_pools=dynamic_pools,
                        rebalance_freq=rebalance_freq,
                    )
                finally:
                    gross_runner.close()

            if "error" not in results:
                summary = {
                    "synthesis_name": method_name,
                    "factor_name": factor_name,
                    "trial_id": trial_id,
                    "selection_mode": selection_mode,
                    "top_k": top_k_value,
                    "top_pct": resolved_pct,
                    "annual_return": results.get("annual_return"),
                    "sharpe_ratio": results.get("sharpe_ratio"),
                    "calmar_ratio": results.get("calmar_ratio"),
                    "sortino_ratio": results.get("sortino_ratio"),
                    "total_return": results.get("total_return"),
                    "max_drawdown": results.get("max_drawdown"),
                    "trade_count": results.get("trade_count"),
                    "annual_returns": results.get("annual_returns", {}),
                    "return_series_artifact": results.get("return_series_artifact"),
                    "annual_turnover": results.get("annual_turnover"),
                    "cost_rate": iter_top_k_cfg.get("cost_rate", 0.003),
                    "slippage": iter_top_k_cfg.get("slippage", 0.0),
                    "avg_holding_count": results.get("avg_holding_count"),
                    "max_holding_count": results.get("max_holding_count"),
                    "holding_count_violation_days": results.get(
                        "holding_count_violation_days"
                    ),
                    "max_excess_holding_notional": results.get(
                        "max_excess_holding_notional"
                    ),
                    "holding_count_violation_dates": results.get(
                        "holding_count_violation_dates"
                    ),
                    "avg_exposure": results.get("avg_exposure"),
                    "overlay": results.get("overlay"),
                }
                summary.update(market_db_identity(results))
                synth._vectorbt_result_summaries.append(summary)
                returns_series = synth._extract_portfolio_returns(results.get("portfolio"))
                candidate_entry = {
                    "synthesis_name": method_name,
                    "trial_id": trial_id,
                    "summary": dict(summary),
                    "returns_series": returns_series,
                    "return_series_artifact": results.get("return_series_artifact"),
                    "rebalance_config": {
                        "rebalance_freq": rebalance_freq,
                        "rebalance_schedule": synth.config.get("stock_pool", {}).get(
                            "rebalance_schedule", "weekly"
                        ),
                        "holding_period": int(iter_top_k_cfg.get("holding_period", 5)),
                        "nth_trading_day": int(iter_top_k_cfg.get("nth_trading_day", 3)),
                        "selection_mode": selection_mode,
                        "top_k": top_k_value,
                        "top_pct": resolved_pct,
                        "skip_months": list(
                            synth.config.get("calendar_filters", {}).get("skip_months", [])
                        ),
                    },
                    "allow_short": effective_allow_short,
                    "benchmark_instrument": effective_benchmark,
                    "execution_profile": effective_exec_profile,
                    "universe_filter": effective_universe_filter,
                    "execution_bars_fingerprint": execution_bars_fp,
                    "pure_blend_factor": pure_blend_factor,
                    "extra_market_factor_inputs": extra_market_factor_inputs,
                }
                synth._last_bundle_backtest = candidate_entry
                if not hasattr(synth, "_bundle_backtests") or synth._bundle_backtests is None:
                    synth._bundle_backtests = []
                synth._bundle_backtests.append(candidate_entry)
                if benchmark_cfg.get("enabled", False) and not getattr(
                    synth, "_p2_benchmark_done", False
                ):
                    benchmark_report = synth._run_p2_benchmark_suite(
                        base_config=iter_runner_config,
                        price_wide=price_wide,
                        open_wide=open_wide,
                        factor_ratio_df=factor_ratio_df,
                        dynamic_pools=dynamic_pools,
                        candidate_result=results,
                        candidate_gross_result=candidate_gross_result,
                        factor1_name=benchmark_cfg.get(
                            "factor1", "Factor1_wind_micro"
                        ),
                        rank_average_factors=benchmark_cfg.get(
                            "rank_average_factors", []
                        ),
                        quality_filter_factors=benchmark_cfg.get(
                            "quality_filter_factors", []
                        ),
                        random_seeds=int(benchmark_cfg.get("random_seeds", 100)),
                        factor1_panel_override=pure_blend_parent_panel,
                    )
                    benchmark_path = synth._write_p2_benchmark_report(
                        benchmark_report
                    )
                    summary["benchmark_report_path"] = benchmark_path
                    summary["benchmark_cache_hit"] = benchmark_report.get(
                        "fixed_benchmark_cache", {}
                    ).get("hit")
                    synth._p2_benchmark_done = True
                    synth.logger.info(
                        "ALGORITHM_BENCHMARK_REPORT_PATH: %s",
                        benchmark_path,
                    )
                result_str = runner.format_results(results)
                synth.logger.info(result_str)
            else:
                synth._vectorbt_result_summaries.append(
                    {
                        "synthesis_name": method_name,
                        "factor_name": factor_name,
                        "trial_id": trial_id,
                        "selection_mode": selection_mode,
                        "top_k": top_k_value,
                        "top_pct": resolved_pct,
                        "error": results.get("error"),
                    }
                )
                synth.logger.warning(
                    f"[VectorBT] 回测失败 ({pct_label}, trial_id={trial_id}): {results.get('error')}"
                )

    except PITValidationError:
        raise
    except Exception as e:
        synth.logger.error(f"[VectorBT] Top-K回测异常: {e}")
        import traceback

        traceback.print_exc()


def expected_backtest_trials_for_synthesizer(
    synth: Any, synthesis_name: str, synthesis_config: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    """Resolve expected backtest trial descriptors for a synthesis method."""
    from utils.contracts.execution_result import expected_backtest_trials

    cfg = (
        dict(synth.config)
        if isinstance(getattr(synth, "config", None), Mapping)
        else {}
    )
    cfg["synthesis_methods"] = {synthesis_name: dict(synthesis_config or {})}
    return expected_backtest_trials(
        cfg,
        config_path=getattr(synth, "config_path", None),
        metrics=getattr(synth, "_execution_metrics", None),
    )


def validate_synthesis_backtest_outcomes(
    synth: Any,
    synthesis_name: str,
    synthesis_config: Mapping[str, Any],
    summaries: Sequence[Mapping[str, Any]],
    *,
    bundle_backtests: Optional[Sequence[Mapping[str, Any]]] = None,
) -> None:
    """Fail closed when enabled backtests omit metrics or fail any candidate."""
    top_k_enabled = (
        synth.config.get("performance_evaluation", {})
        .get("top_k_strategy", {})
        .get("enabled", False)
    )
    if not top_k_enabled:
        return
    expected_trials = synth._expected_backtest_trials(synthesis_name, synthesis_config)
    if not expected_trials:
        raise RuntimeError(
            f"backtest_metrics_missing: no backtest candidates configured for {synthesis_name!r}"
        )

    valid_by_trial: Dict[str, Mapping[str, Any]] = {}
    failed_by_trial: Dict[str, str] = {}
    extra_failures: List[str] = []
    for item in summaries:
        if not isinstance(item, Mapping):
            extra_failures.append("invalid_summary_entry")
            continue
        tid = str(item.get("trial_id") or "").strip()
        has_error = "error" in item and item.get("error") is not None
        missing_metrics = [
            key
            for key in ("annual_return", "sharpe_ratio", "max_drawdown")
            if item.get(key) is None
            or not isinstance(item.get(key), (int, float))
            or not np.isfinite(float(item.get(key)))
        ]
        if has_error or missing_metrics or "error" in item:
            reason = (
                str(item.get("error"))
                if item.get("error") is not None
                else f"missing/non-finite metrics {missing_metrics}"
            )
            if tid:
                failed_by_trial[tid] = reason
            else:
                extra_failures.append(f"unknown_trial ({reason})")
        elif tid:
            if tid in valid_by_trial:
                extra_failures.append(f"{tid} (duplicate)")
            else:
                valid_by_trial[tid] = item
        else:
            extra_failures.append("missing_trial_id")

    problems: List[str] = []
    expected_ids = {exp["trial_id"] for exp in expected_trials}
    for exp in expected_trials:
        tid = exp["trial_id"]
        if tid in failed_by_trial:
            problems.append(f"{tid} (failed: {failed_by_trial[tid]})")
        elif tid not in valid_by_trial:
            problems.append(f"{tid} (missing)")

    for tid, reason in failed_by_trial.items():
        if tid not in expected_ids:
            problems.append(f"{tid} (failed: {reason})")
    problems.extend(extra_failures)

    if bundle_backtests is not None:
        bundle_ids = {
            str(b.get("trial_id") or "").strip()
            for b in bundle_backtests
            if isinstance(b, Mapping) and b.get("synthesis_name") == synthesis_name
        }
        for exp in expected_trials:
            tid = exp["trial_id"]
            if tid in valid_by_trial and tid not in bundle_ids:
                problems.append(f"{tid} (missing bundle candidate)")

    if problems:
        if not valid_by_trial and not any(
            isinstance(item, Mapping)
            and "error" not in item
            and all(
                item.get(key) is not None
                for key in ("annual_return", "sharpe_ratio", "max_drawdown")
            )
            for item in summaries
        ):
            raise RuntimeError(f"backtest_metrics_missing: {'; '.join(problems)}")
        raise RuntimeError(f"backtest_candidate_failed: {'; '.join(problems)}")
