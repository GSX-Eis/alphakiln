"""VectorBT backtest bridge, benchmark suite, and trial-outcome validation helpers."""

from __future__ import annotations

import inspect
import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factor_synthesis.core import (
    LABEL_MODE_NEXT_REBALANCE_CLOSE,
    LABEL_MODE_NEXT_REBALANCE_OPEN,
    get_complete_price_data as core_get_complete_price_data,
    get_factor_ratio_data as core_get_factor_ratio_data,
    resolve_label_definition,
)
from factor_synthesis.core.factor_data_loader import PITValidationError
from factor_synthesis.vectorbt_adapter import VectorBTBacktestRunner
from factor_synthesis.qlib_adapter.cv_metrics import resolve_label_annualization
from factor_synthesis.vectorbt_adapter.benchmark_suite import (
    fixed_benchmark_cache_path,
    is_equal_rank_average_config,
    run_benchmark_suite,
    winsorized_zscore_panel,
)
from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
from factor_synthesis.vectorbt_adapter.utils import (
    compute_rebalance_dates, parse_output_format, parse_rebalance_freq,
    parse_score_source, parse_weighting_scheme,
)
from utils.contracts.execution_result import backtest_metric_errors, comparable_ratio
from utils.market_db.identity import market_db_identity
from utils.time_axis import Frequency

from .rebalance_plan import UnifiedRebalancePlanError, compare_rebalance_schedules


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
        "sharpe_ratio": comparable_ratio(summary, "sharpe_ratio"),
        "sortino_ratio": comparable_ratio(summary, "sortino_ratio"),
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


def pure_blend_fallback_factor(
    bundle_path: str | None, *, plan_identity: Mapping[str, Any] | None = None,
) -> str | None:
    """Return the sole 100% blend factor when every bundle model is blend-only."""
    if not bundle_path:
        return None
    try:
        with open(bundle_path, encoding="utf-8") as handle:
            bundle = json.load(handle)
            models = bundle.get("index", {}).get("models", [])
    except (OSError, ValueError, AttributeError):
        if plan_identity is not None:
            raise UnifiedRebalancePlanError("Unified rebalance plan requires a readable model bundle")
        return None
    if plan_identity is not None and bundle.get("rebalance_plan") != plan_identity:
        raise UnifiedRebalancePlanError("Model bundle was not produced with this unified rebalance plan")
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
    synthesis_name: Optional[str] = None,
    factor1_panel_override: Optional[pd.DataFrame] = None,
    rebalance_dates: Optional[list[pd.Timestamp]] = None,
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
    method_config = methods.get(synthesis_name, next(iter(methods.values())) if len(methods) == 1 else {})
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
    candidate_rebalance_dates = rebalance_dates if rebalance_dates is not None else [
        pd.Timestamp(row["date"]).normalize()
        for row in selection_rows
        if isinstance(row, dict) and row.get("date")
    ]
    top_k = base_config.get("top_k_strategy", {})
    costs = {"cost_rate": top_k.get("cost_rate", 0.003), "slippage": top_k.get("slippage", 0.0)}
    frequency = getattr(synth, "frequency", "1d")
    slot = synth._get_slot() if synth._use_slot_feeds() else None
    label_config = dict(method_config)
    if method_config.get("method") in ("lightgbm", "lasso"):
        label_config.setdefault("target_period", 5)
    annualization = resolve_label_annualization(
        synth.config, label_config, slot, frequency, getattr(synth, "trading_calendar", None),
    )
    execution_config = {"frequency": frequency}
    plan_kwargs = {}
    if slot is not None or rebalance_dates is not None:
        provider = SlotDataProvider(slot=slot, frequency=frequency)
        buy_fee, sell_fee = provider.resolve_cost_rates(top_k)
        costs = {"cost_rate": buy_fee, "sell_cost_rate": sell_fee, "slippage": provider.resolve_slippage(top_k)}
        profile = provider.execution_profile
        execution_config = {
            "frequency": frequency,
            "slot_id": getattr(slot, "slot_id", None),
            "slot_config_hash": getattr(slot, "slot_config_hash", None),
            "calendar_hash": getattr(getattr(slot, "calendar", None), "calendar_hash", None),
            "profile": vars(profile) if profile is not None else None,
            **costs,
        }
        plan_kwargs = dict(rebalance_dates=rebalance_dates, price_db_conn=synth._get_price_conn())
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
            execution_config=execution_config,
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
        slot=slot, frequency=frequency, periods_per_year=annualization["periods_per_year"],
        target_period=annualization["target_period"],
        **plan_kwargs,
    )
    report["assumptions"]["pit"] = dict(getattr(synth, "pit_config", {}) or {})
    report["assumptions"]["tradability"] = {
        "enable_tday_filter": bool(
            base_config.get("top_k_strategy", {}).get("enable_tday_filter", True)
        ),
        "pool_filters": list(synth.config.get("stock_pool", {}).get("filters", [])),
    }
    report["assumptions"]["cost_and_slippage"] = costs
    return report


def _weights_match(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    return left.keys() == right.keys() and all(
        np.isclose(left[k], right[k], rtol=0.0, atol=1e-12) for k in left
    )


def _unshift_composite_scores_to_signal_dates(
    factor_wide: pd.DataFrame,
    price_wide: pd.DataFrame,
    *,
    slot: Any,
    price_conn: Any,
    frequency: str,
) -> Optional[Tuple[pd.DataFrame, pd.DatetimeIndex, bool]]:
    """Map composite score index from execution date T to signal date T-1."""
    if factor_wide.empty:
        return None
    cal = getattr(slot, "calendar", None) if slot is not None else None
    if cal is None and price_conn is not None:
        with suppress(Exception):
            from utils.trading_calendar import load_trading_calendar

            cal = load_trading_calendar(price_conn)

    idx = pd.DatetimeIndex(factor_wide.index)
    if frequency == "1d" and idx.tz is None:
        all_axis = pd.DatetimeIndex(
            cal.sessions(cal.start, cal.end) if cal is not None and hasattr(cal, "sessions") else price_wide.index
        ).normalize()
        pos = all_axis.get_indexer(idx.normalize())
    else:
        if cal is not None and hasattr(cal, "bar_grid"):
            from factor_synthesis.core.pool_manager import call_bar_grid

            all_axis = pd.DatetimeIndex(call_bar_grid(cal, frequency, cal.start, cal.end, slot=slot)["timestamp_utc"])
        else:
            all_axis = pd.DatetimeIndex(price_wide.index)
        cmp_idx = idx.tz_convert("UTC") if idx.tz is not None else idx.tz_localize("UTC")
        pos = all_axis.get_indexer(cmp_idx)

    if len(pos) == 0 or bool((pos < 0).any()) or not bool((pos > 0).any()):
        return None
    valid = pos > 0
    valid_pos = pos[valid]
    shifted = factor_wide.iloc[valid].copy()
    exec_dates = idx[valid]
    shifted.index = all_axis[valid_pos - 1]
    keep_mask = ~shifted.index.duplicated(keep="last")
    shifted = shifted.loc[keep_mask]
    exec_dates = exec_dates[keep_mask]
    order = np.argsort(shifted.index.asi8 if shifted.index.tz is None else shifted.index.tz_convert("UTC").asi8)
    shifted = shifted.iloc[order]
    exec_dates = exec_dates[order]
    has_axis_gap = int(valid_pos.max() - valid_pos.min() + 1) != len(set(valid_pos.tolist()))
    return shifted, pd.DatetimeIndex(exec_dates), has_axis_gap


def _bound_pair(ts: pd.Timestamp, val: Any) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    if not val:
        return None
    b = pd.Timestamp(str(val))
    if ts.tz is not None and b.tz is not None:
        return ts.tz_convert("UTC"), b.tz_convert("UTC")
    return (ts.tz_localize(None) if ts.tz is not None else ts), (b.tz_localize(None) if b.tz is not None else b)


def _date_key(ts: pd.Timestamp, frequency: str) -> str:
    if frequency == "1d" and ts.tz is None:
        return ts.normalize().strftime("%Y-%m-%d")
    return (ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")).isoformat()


def _validate_oos_bundle_contracts(
    *, synthesis_method: str, method_name: Optional[str], method_cfg: Mapping[str, Any], bundle_path: str,
    training_factors: set[str], small_universe: bool, frequency: str,
    signal_dates: pd.DatetimeIndex, exec_dates: pd.DatetimeIndex, price_signal_dates: pd.DatetimeIndex,
    has_axis_gap: bool, has_any_nonfinite_score: bool,
    first_bar_check: Any = None,
) -> Optional[str]:
    """Return None when bundle models and windows match synthesis contracts, else rejection reason."""
    from factor_synthesis.pipeline.preprocessing import resolve_ts_preprocess_config
    from utils.strategy_kernel import TIME_SERIES_METHODS, model_for_date, resolve_preprocess_method

    try:
        with open(bundle_path, encoding="utf-8") as handle:
            bundle_data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return "bundle_unreadable"
    idx_blk = bundle_data.get("index") if isinstance(bundle_data, Mapping) else None
    models = idx_blk.get("models") if isinstance(idx_blk, Mapping) else None
    if not isinstance(models, list) or not models:
        return "bundle_models_empty"
    if idx_blk.get("requires_parent_baseline", False):
        return "requires_parent_baseline"
    if idx_blk.get("synthesis_name") and method_name and idx_blk["synthesis_name"] != method_name:
        return "bundle_synthesis_name_mismatch"
    if idx_blk.get("factor_group") and method_cfg.get("factor_group") and idx_blk["factor_group"] != method_cfg["factor_group"]:
        return "bundle_factor_group_mismatch"
    if idx_blk.get("expected_model_count") is not None and len(models) != int(idx_blk["expected_model_count"]):
        return "bundle_model_count_mismatch"

    cfg_std = True if method_cfg.get("standardize") is None else bool(method_cfg["standardize"])
    expected_post = bool(method_cfg.get("postprocess_cs_standardize", False))
    default_model_post = synthesis_method in ("lasso", "weighted_sum")
    raw_prep = method_cfg.get("preprocess", method_cfg.get("preprocessing"))
    if raw_prep is not None and not isinstance(raw_prep, Mapping):
        return "preprocess_contract_mismatch"
    cfg_prep = dict(raw_prep or {})
    if bool((method_cfg.get("distribution_normalization") or {}).get("enabled", False)):
        return "distribution_normalization_enabled"
    cfg_weights = {str(k): float(v) for k, v in (method_cfg.get("weights") or {}).items() if float(v) != 0.0}
    default_mode = "rank_zscore" if synthesis_method == "lightgbm" else "zscore"

    lasso_csv_df: Optional[pd.DataFrame] = None
    if synthesis_method == "lasso" and method_name:
        csv_path = Path(bundle_path).parent / f"lasso_weights_{method_name}.csv"
        if csv_path.is_file():
            try:
                lasso_csv_df = pd.read_csv(csv_path, index_col=0)
                lasso_csv_df.index = lasso_csv_df.index.astype(str)
            except Exception:
                return "weights_csv_unreadable"

    for model in models:
        if not isinstance(model, Mapping):
            return "invalid_bundle_model_entry"
        if bool(model.get("blend_only", False)):
            return "bundle_model_blend_only"
        if float(model.get("blend_with_original_ratio", 0.0) or 0.0) > 0.0:
            return "bundle_model_blend_ratio_positive"
        if model.get("parent_baseline"):
            return "bundle_model_parent_baseline_present"
        model_std = True if model.get("standardize") is None else bool(model["standardize"])
        if model_std != cfg_std:
            return "standardize_contract_mismatch"
        if bool(model.get("postprocess_cs_standardize", default_model_post)) != expected_post:
            return "postprocess_cs_standardize_mismatch"
        if synthesis_method == "weighted_sum":
            raw_intercept = model.get("intercept", 0.0)
            if isinstance(raw_intercept, bool):
                return "weighted_sum_nonzero_intercept"
            try:
                intercept_val = float(0.0 if raw_intercept is None else raw_intercept)
            except (TypeError, ValueError):
                return "weighted_sum_nonzero_intercept"
            if not np.isfinite(intercept_val) or intercept_val != 0.0:
                return "weighted_sum_nonzero_intercept"
        model_prep = model.get("standardization_method") or {}
        if not isinstance(model_prep, Mapping):
            return "preprocess_contract_mismatch"
        features = [str(fn) for fn in (model.get("feature_names") or ())]
        if synthesis_method == "lightgbm" and cfg_std and "ALL" not in model_prep and any(fn not in model_prep for fn in features):
            return "lightgbm_implicit_preprocess_mismatch"
        if resolve_ts_preprocess_config(cfg_prep, outer_cfg=method_cfg, feature_names=features, standardize=cfg_std)[1]:
            return "ts_preprocess_unproven"
        cfg_meta = {"_winsorize_percentile": 0.025, **{k: v for k, v in cfg_prep.items() if str(k).startswith("_")}}
        mdl_meta = {"_winsorize_percentile": 0.025, **{k: v for k, v in model_prep.items() if str(k).startswith("_")}}
        if cfg_meta != mdl_meta:
            return "preprocess_params_mismatch"
        all_keys = set(features) | {str(k) for k in (*cfg_prep, *model_prep) if str(k) != "ALL" and not str(k).startswith("_")}
        for fn in all_keys:
            c_mode = resolve_preprocess_method(cfg_prep, fn, default=default_mode) if cfg_std else "none"
            m_mode = resolve_preprocess_method(model_prep, fn, default=default_mode) if model_std else "none"
            if c_mode != m_mode or c_mode in TIME_SERIES_METHODS:
                return "preprocess_contract_mismatch"
        if small_universe and cfg_std and any(resolve_preprocess_method(model_prep, fn, default=default_mode) in ("zscore", "winsorize_zscore", "binning") for fn in features):
            return "small_universe_preprocess_mismatch"
        model_weights = {str(k): float(v) for k, v in (model.get("weights") or {}).items() if float(v) != 0.0}
        if synthesis_method == "weighted_sum" and not _weights_match(cfg_weights, model_weights):
            return "weights_contract_mismatch"
        if synthesis_method == "lasso":
            if training_factors and not set(model_weights).issubset(training_factors):
                return "weights_contract_mismatch"
            if lasso_csv_df is not None:
                te_key = str(model.get("train_end", ""))
                if te_key not in lasso_csv_df.index or not _weights_match(
                    {str(c): float(v) for c, v in lasso_csv_df.loc[te_key].items() if pd.notna(v) and float(v) != 0.0},
                    model_weights,
                ):
                    return "weights_contract_mismatch"

    if has_any_nonfinite_score:
        return "partial_missing_scores_unproven"
    if has_axis_gap:
        return "model_window_gap"
    sig_key_set = {_date_key(ts, frequency) for ts in signal_dates}
    for p_ts in price_signal_dates:
        p_key = _date_key(p_ts, frequency)
        if p_key not in sig_key_set and model_for_date(models, p_key) is not None:
            return "signal_date_coverage_mismatch"
    for exec_ts, sig_ts in zip(exec_dates, signal_dates):
        sig_key = _date_key(sig_ts, frequency)
        sig_model = model_for_date(models, sig_key)
        if sig_model is None:
            return "model_window_mismatch"
        if synthesis_method in ("lasso", "lightgbm"):
            ex_key = _date_key(exec_ts, frequency)
            if model_for_date(models, ex_key) is not sig_model:
                return "model_window_mismatch"
            if (p := _bound_pair(exec_ts, sig_model.get("predict_start") or sig_model.get("validation_start"))) and p[0] < p[1]:
                return "model_window_mismatch"
            if (p := _bound_pair(exec_ts, sig_model.get("predict_end"))) and p[0] > p[1]:
                return "model_window_mismatch"
    if first_bar_check is not None:
        return first_bar_check(models)
    return None


def _resolve_strategy_plugin_rebalance_dates(top_k_cfg: Mapping[str, Any]) -> Optional[set[pd.Timestamp]]:
    """Mirror ``VectorBTBacktestRunner._load_strategy_rebalance_dates``; return None if unconfigured."""
    plugin_cfg = top_k_cfg.get("strategy_plugin") or {}
    if not isinstance(plugin_cfg, Mapping):
        raise ValueError("strategy_plugin must be a mapping")
    source = plugin_cfg.get("rebalance_dates_source") or {}
    if not source:
        return None
    if not isinstance(source, Mapping):
        raise ValueError("rebalance_dates_source must be a mapping")
    import hashlib

    path = Path(str(source.get("path", ""))).expanduser().resolve()
    expected_hash = str(source.get("sha256", ""))
    if not path.is_file() or not expected_hash:
        raise ValueError("strategy rebalance-date source is missing")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("strategy rebalance-date source hash mismatch")
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    for key in str(source.get("field", "assumptions.rebalance_dates")).split("."):
        if not isinstance(payload, Mapping) or key not in payload:
            raise ValueError("strategy rebalance-date field is missing")
        payload = payload[key]
    dates = pd.DatetimeIndex(pd.to_datetime(payload, errors="coerce")).normalize()
    if dates.hasnans or dates.empty or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("strategy rebalance dates must be unique and increasing")
    return set(dates)


def _check_first_bar_prewindow_signal(
    models: Sequence[Mapping[str, Any]],
    *,
    price_wide: pd.DataFrame,
    dynamic_pools: Mapping[str, Any],
    top_k_cfg: Mapping[str, Any],
    slot: Any,
    price_conn: Any,
    price_db_path: Optional[str],
    frequency: str,
    rebalance_dates: Optional[list[pd.Timestamp]] = None,
) -> Optional[str]:
    """Reject A5 when bundle replay can read a pre-window signal on a first-bar rebalance."""
    if frequency != "1d" or price_wide.empty:
        return None
    from utils.strategy_kernel import model_for_date

    rebalance_freq = parse_rebalance_freq(top_k_cfg.get("rebalance_freq"))
    price_idx = pd.DatetimeIndex(price_wide.index)
    provider = SlotDataProvider(slot=slot, frequency=frequency)
    try:
        if not provider.is_daily_naive_index(price_idx):
            return None
        if rebalance_dates is not None and price_idx[0] not in rebalance_dates:
            return None
        try:
            cal = provider.resolve_calendar(price_conn, price_db_path)
        except Exception:
            if slot is None and price_conn is None and not price_db_path:
                return None
            return "first_bar_prewindow_signal_mismatch"
        if cal is None:
            return None
        first_ts = pd.Timestamp(price_idx[0]).normalize()
        first_str = first_ts.strftime("%Y-%m-%d")
        try:
            sessions = cal.sessions()
            if len(sessions) > 0 and first_str == sessions[0].strftime("%Y-%m-%d"):
                return None
            prev_day = cal.previous_sessions(first_str, 1)[0].strftime("%Y-%m-%d")
        except Exception:
            return "first_bar_prewindow_signal_mismatch"
        if not prev_day or model_for_date(models, prev_day) is None:
            return None

        try:
            plugin_dates = (
                _resolve_strategy_plugin_rebalance_dates(top_k_cfg) if rebalance_dates is None else None
            )
            if rebalance_dates is not None:
                rebalance_set = set(rebalance_dates)
            elif plugin_dates is not None:
                rebalance_set = plugin_dates
            elif dynamic_pools:
                pool_dates = provider.resolve_pool_rebalance_dates(
                    price_idx, dynamic_pools.keys(), price_conn, price_db_path
                )
                raw_hp = top_k_cfg.get("holding_period", 5)
                if isinstance(raw_hp, bool) or not isinstance(raw_hp, (int, np.integer)) or int(raw_hp) <= 0:
                    return "first_bar_prewindow_signal_mismatch"
                holding_period = int(raw_hp)
                if holding_period > 1:
                    pool_dates = [d for i, d in enumerate(pool_dates) if i % holding_period == 0]
                rebalance_set = {pd.Timestamp(d).normalize() for d in pool_dates}
            else:
                raw_nth = top_k_cfg.get("nth_trading_day", 3)
                if isinstance(raw_nth, bool) or not isinstance(raw_nth, (int, np.integer)):
                    return "first_bar_prewindow_signal_mismatch"
                nth_trading_day = int(raw_nth)
                if nth_trading_day <= 0:
                    return "first_bar_prewindow_signal_mismatch"
                aligned_cal = cal.align(price_wide).index
                rebalance_dates = compute_rebalance_dates(
                    cal,
                    start_date=aligned_cal.min(),
                    end_date=aligned_cal.max(),
                    rebalance_freq=rebalance_freq,
                    nth_trading_day=nth_trading_day,
                )
                rebalance_set = {pd.Timestamp(d).normalize() for d in rebalance_dates}
        except Exception:
            return "first_bar_prewindow_signal_mismatch"
        return "first_bar_prewindow_signal_mismatch" if first_ts in rebalance_set else None
    finally:
        provider.close()


def _resolve_oos_score_reuse_gate(
    synth: Any,
    *,
    synthesis_method: Optional[str],
    method_name: Optional[str],
    method_cfg: Mapping[str, Any],
    bundle_path: Optional[str],
    factor_wide: pd.DataFrame,
    price_wide: pd.DataFrame,
    open_wide: Optional[pd.DataFrame],
    dynamic_pools: Mapping[str, Any],
    top_k_cfg: Mapping[str, Any],
    pe_config: Mapping[str, Any],
    save_alignment_data: bool,
    verbose_alignment: bool,
    slot: Any,
    price_conn: Any,
    frequency: str,
    rebalance_dates: Optional[list[pd.Timestamp]] = None,
) -> Tuple[bool, str, Optional[pd.DataFrame]]:
    """Verify every A5 safety precondition before reusing stitched OOS composite scores."""
    slot_ep = getattr(getattr(slot, "microstructure", None), "execution_profile", None)
    synth_cfg = synth.config if isinstance(getattr(synth, "config", None), Mapping) else {}
    skip_eval_mismatch = getattr(synth, "skip_months_evaluation", False) and getattr(synth, "skip_months", None) and not getattr(synth, "skip_months_backtest", True)
    score_dir = top_k_cfg.get("score_direction", 1.0)
    checks = (
        (synthesis_method not in ("lasso", "lightgbm", "weighted_sum"), f"unsupported_method:{synthesis_method}"),
        (not bundle_path or not os.path.exists(bundle_path), "bundle_missing"),
        (save_alignment_data, "save_alignment_data_enabled"),
        (verbose_alignment, "verbose_alignment_enabled"),
        (float(1.0 if score_dir is None else score_dir) != 1.0, "score_direction_not_one"),
        (str(synth_cfg.get("missing_data_strategy", "drop") or "drop") != "drop", "missing_data_strategy_not_drop"),
        (bool((top_k_cfg.get("score_decay") or {}).get("enabled", False)), "score_decay_enabled"),
        (bool((top_k_cfg.get("quality_filter") or {}).get("enabled", False)), "quality_filter_enabled"),
        (bool(pe_config.get("ffill_within_membership", False)) or not bool(pe_config.get("use_dynamic_pool_nan_metrics", True)), "composite_ffill_enabled"),
        (bool(skip_eval_mismatch), "skip_months_evaluation_mismatch"),
        (bool((method_cfg.get("neutralization") or {}).get("enabled", False)), "neutralization_enabled"),
        (top_k_cfg.get("entry_offset_bars") not in (None, 1) or (slot_ep is not None and int(slot_ep.min_entry_offset_bars) > 1), "entry_offset_not_one"),
        (bool(method_cfg.get("parent_baseline")), "parent_baseline_configured"),
        (float(method_cfg.get("blend_with_original_ratio", 0.0) or 0.0) > 0.0, "blend_with_original_ratio_positive"),
        (bool((method_cfg.get("dynamic_blend") or {}).get("enabled", False)), "dynamic_blend_enabled"),
    )
    for failed, reason in checks:
        if failed:
            return False, reason, None
    factor_stocks, price_stocks = {str(c) for c in factor_wide.columns}, {str(c) for c in price_wide.columns}
    if not factor_stocks or factor_stocks != price_stocks:
        return False, "backtest_universe_differs_from_synthesis", None
    if open_wide is not None and not price_stocks.issubset({str(c) for c in open_wide.columns}):
        return False, "open_universe_subset_of_synthesis", None
    stock_pool_cfg = synth_cfg.get("stock_pool", {}) if isinstance(synth_cfg, Mapping) else {}
    if dynamic_pools:
        if not bool(stock_pool_cfg.get("use_dynamic_pools", False)):
            return False, "dynamic_pools_enabled", None
        if any({str(s) for s in (pool or ())} != factor_stocks for pool in dynamic_pools.values()):
            return False, "dynamic_pools_cross_section_mismatch", None
    unshift_res = _unshift_composite_scores_to_signal_dates(factor_wide, price_wide, slot=slot, price_conn=price_conn, frequency=frequency)
    if unshift_res is None or unshift_res[0].empty:
        return False, "signal_date_unshift_failed", None
    unshifted, exec_dates, has_axis_gap = unshift_res
    fg = method_cfg.get("factor_group")
    training_factors = {str(f) for f in (synth_cfg.get("factor_groups", {}).get(fg, {}).get("factors", []) if fg else ())}
    price_db_path = getattr(synth, "price_duckdb_path", None)
    err = _validate_oos_bundle_contracts(
        synthesis_method=str(synthesis_method), method_name=method_name, method_cfg=method_cfg, bundle_path=str(bundle_path),
        training_factors=training_factors, small_universe=len(factor_stocks) < 10, frequency=frequency,
        signal_dates=pd.DatetimeIndex(unshifted.index), exec_dates=exec_dates,
        price_signal_dates=pd.DatetimeIndex(price_wide.index[:-1]) if len(price_wide.index) > 1 else pd.DatetimeIndex([]),
        has_axis_gap=has_axis_gap,
        has_any_nonfinite_score=bool((~np.isfinite(unshifted.to_numpy(dtype=float, copy=False))).any()),
        first_bar_check=lambda models: _check_first_bar_prewindow_signal(
            models,
            price_wide=price_wide,
            dynamic_pools=dynamic_pools,
            top_k_cfg=top_k_cfg,
            slot=slot,
            price_conn=price_conn,
            price_db_path=price_db_path,
            frequency=frequency,
            rebalance_dates=rebalance_dates,
        ),
    )
    return (False, err, None) if err is not None else (True, "ok", unshifted)


def rebalance_plan_diagnostic_enabled(
    synth: Any, top_k_cfg: Mapping[str, Any], frequency: str
) -> bool:
    if (
        not hasattr(synth, "_execution_metrics")
        or not top_k_cfg.get("enabled", False)
        or top_k_cfg.get("rebalance_plan") == "unified"
        or not (synth.config.get("stock_pool") or {}).get("use_dynamic_pools", False)
        or frequency != "1d"
        or top_k_cfg.get("strategy_plugin")
        or top_k_cfg.get("rebalance_dates") is not None
    ):
        return False
    quality_filter = top_k_cfg.get("quality_filter") or {}
    if not isinstance(quality_filter, Mapping):
        synth.logger.debug("Skipping rebalance plan diagnostic: quality_filter must be a mapping")
        return False
    if quality_filter.get("enabled", False):
        return False
    overlay = top_k_cfg.get("risk_overlay")
    external_regime = overlay.get("external_regime") if isinstance(overlay, dict) else None
    return not (isinstance(external_regime, dict) and external_regime.get("enabled", False))


def _rebalance_plan_diagnostic(
    synth: Any,
    top_k_cfg: Mapping[str, Any],
    dynamic_pools: Mapping[str, Any],
    price_wide: pd.DataFrame,
    factor_wide: pd.DataFrame,
    frequency: str,
) -> dict[str, Any] | None:
    if not dynamic_pools or not rebalance_plan_diagnostic_enabled(synth, top_k_cfg, frequency):
        return None

    provider = SlotDataProvider(frequency=frequency)
    simulation_days = pd.DatetimeIndex(price_wide.index)
    if (
        simulation_days.empty
        or not provider.is_daily_naive_index(simulation_days)
        or not provider.is_daily_naive_index(pd.DatetimeIndex(factor_wide.index))
        or resolve_label_definition(synth.config.get("label_definition"))["mode"] not in (
            LABEL_MODE_NEXT_REBALANCE_OPEN, LABEL_MODE_NEXT_REBALANCE_CLOSE,
        )
    ):
        return None

    # The daily-naive provider resolves these keys without querying a calendar.
    candidates = pd.DatetimeIndex(provider.resolve_pool_rebalance_dates(simulation_days, dynamic_pools))
    return compare_rebalance_schedules(
        getattr(synth, "_label_rebalance_observation", None),
        simulation_days,
        candidates,
        top_k_cfg,
    )


def validate_backtest_options(config: Mapping[str, Any], frequency: str) -> str:
    """Check runtime options before score reuse or a missing bundle can mask them."""
    top = config.get("performance_evaluation", {}).get("top_k_strategy", {})
    parse_score_source(top.get("score_source", "bundle"))
    weighting = top.get("weighting")
    if isinstance(weighting, Mapping):
        parse_weighting_scheme(weighting.get("scheme", "equal"))
    parse_output_format(config.get("output_settings", {}).get("alignment_output_format", "parquet"))
    return parse_rebalance_freq(
        top.get("rebalance_freq"), intraday=Frequency.parse(frequency).kind == "intraday",
    )


def run_vectorbt_backtest(
    synth: Any,
    factor_df: pd.DataFrame,
    factor_name: str,
    pricing: pd.Series,
    *,
    synthesis_name: Optional[str] = None,
    runner_cls: Any = VectorBTBacktestRunner,
    pit_replay_panel: Optional[pd.DataFrame] = None,
) -> None:
    """Run VectorBT Top-K strategy backtest(s) for a synthesized factor."""
    try:
        freq_arg = getattr(synth, "frequency", "1d")
        rebalance_freq = validate_backtest_options(synth.config, freq_arg)
        pe_config = synth.config.get("performance_evaluation", {})
        top_k_cfg = pe_config.get("top_k_strategy", {})
        plan = getattr(synth, "_active_rebalance_plan", None)
        if "rebalance_plan" in top_k_cfg and plan is None:
            raise UnifiedRebalancePlanError("Unified rebalance plan requires a prepared rolling synthesis")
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
            except (KeyError, ValueError, TypeError):
                price_reset = pricing.reset_index()
                if price_reset.shape[1] != 3:
                    raise ValueError(
                        f"pricing fallback requires 2-level index + value column, got {price_reset.shape[1]} columns"
                    )
                c0, c1 = str(price_reset.columns[0]), str(price_reset.columns[1])
                date_first = c0 in {"date", "datetime", "timestamp"} or (
                    c1 not in {"date", "datetime", "timestamp"}
                    and pd.api.types.is_datetime64_any_dtype(price_reset.iloc[:, 0])
                    and not pd.api.types.is_datetime64_any_dtype(price_reset.iloc[:, 1])
                )
                price_reset.columns = (
                    ["date", "asset", "close"] if date_first else ["asset", "date", "close"]
                )
                price_wide = price_reset.pivot(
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
        plan_kwargs: Dict[str, Any] = {}
        plan_metadata: Dict[str, Any] = {}
        if plan is not None:
            for dates in (pd.DatetimeIndex(price_wide.index), factor_wide.index):
                if dates.tz is not None or not dates.equals(dates.normalize()):
                    raise UnifiedRebalancePlanError("Unified rebalance plan requires timezone-naive daily bars")
            planned_dates = plan.between(price_wide.index.min(), price_wide.index.max())
            plan_kwargs["rebalance_dates"] = planned_dates
            plan_metadata = {
                **plan.identity(),
                "planned_rebalance_dates": [date.date().isoformat() for date in planned_dates],
            }
        pure_blend_parent_panel = None
        extra_market_factor_inputs: Optional[Dict[str, Any]] = None
        pure_blend_factor = pure_blend_fallback_factor(
            bundle_path, plan_identity=plan.identity() if plan is not None else None,
        )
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

        if plan is None:
            dynamic_pools = synth._compute_dynamic_pools_for_topk(start_date, end_date)
        else:
            pools = synth._active_rebalance_pools
            pool_keys = sorted(pools, key=pd.Timestamp)
            pool_days = pd.DatetimeIndex(pool_keys)
            left = max(0, pool_days.searchsorted(price_wide.index.min(), side="right") - 1)
            right = pool_days.searchsorted(price_wide.index.max(), side="right")
            dynamic_pools = {day: pools[day] for day in pool_keys[left:right]}

        from utils.contracts.execution_result import resolve_backtest_candidates

        selection_candidates = resolve_backtest_candidates(top_k_cfg)

        benchmark_cfg = pe_config.get("benchmark_suite", {})
        reuse_scores = len(selection_candidates) > 1 or benchmark_cfg.get(
            "enabled", False
        )
        factor_load_cache: dict | None = {} if reuse_scores else None
        synthesis_score_cache: dict | None = {} if reuse_scores else None
        tradeability_cache: dict = {}
        preloaded_factor_cache = getattr(synth, "_run_factor_panel_cache", None)
        runner_extra_kwargs: Dict[str, Any] = {}
        if pit_replay_panel is not None:
            runner_extra_kwargs["pit_replay_panel"] = pit_replay_panel
        if preloaded_factor_cache is not None:
            with suppress(TypeError, ValueError):
                params = inspect.signature(runner_cls).parameters
                if "preloaded_factor_cache" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    runner_extra_kwargs["preloaded_factor_cache"] = preloaded_factor_cache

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

        raw_allow_reuse = top_k_cfg.get("allow_oos_score_reuse", False)
        if not isinstance(raw_allow_reuse, bool):
            raise ValueError("top_k_strategy.allow_oos_score_reuse must be a boolean")
        oos_reuse_active, factor_wide_for_runner = False, factor_wide
        gate_reason = None
        if raw_allow_reuse and top_k_cfg.get("score_source", "bundle") != "input_factor" and synthesis_method != "size_conditional_elasticnet" and pure_blend_parent_panel is None:
            verbose_alignment = bool(synth.config.get("logging", {}).get("verbose_alignment", False))
            method_cfg = synthesis_methods.get(method_name, {}) if method_name is not None else {}
            gate_ok, gate_reason, unshifted_factor_wide = _resolve_oos_score_reuse_gate(
                synth, synthesis_method=synthesis_method, method_name=method_name, method_cfg=method_cfg,
                bundle_path=bundle_path, factor_wide=factor_wide, price_wide=price_wide, open_wide=open_wide,
                dynamic_pools=dynamic_pools or {}, top_k_cfg=top_k_cfg, pe_config=pe_config,
                save_alignment_data=bool(save_alignment_data), verbose_alignment=verbose_alignment,
                slot=slot_arg, price_conn=price_conn, frequency=freq_arg,
                **plan_kwargs,
            )
            if gate_ok and unshifted_factor_wide is not None:
                oos_reuse_active, factor_wide_for_runner = True, unshifted_factor_wide
                synth.logger.info("[VectorBT][A5] 满足全部安全门控，复用合成阶段 OOS composite_score (score_source='input_factor')")
            else:
                synth.logger.info(f"[VectorBT][A5] 安全门控未通过 ({gate_reason})，回退 bundle replay")

        plan_diagnostic = None
        if synthesis_method != "weighted_sum":
            try:
                plan_diagnostic = _rebalance_plan_diagnostic(
                    synth, top_k_cfg, dynamic_pools, price_wide, factor_wide, freq_arg
                )
            except (OverflowError, TypeError, ValueError):
                synth.logger.debug("Unable to compare rebalance plans", exc_info=True)

        for selection_mode, resolved_pct, top_k_value in selection_candidates:
            iter_top_k_cfg = dict(top_k_cfg)
            if (
                synthesis_method == "size_conditional_elasticnet"
                or pure_blend_parent_panel is not None
                or oos_reuse_active
            ):
                iter_top_k_cfg["score_source"] = "input_factor"
            iter_top_k_cfg["top_pct"] = resolved_pct
            iter_top_k_cfg["top_k"] = top_k_value
            iter_runner_config = {
                "top_k_strategy": iter_top_k_cfg,
                "calendar_filters": cal_cfg_for_backtest,
            }
            if plan is not None:
                iter_runner_config["rebalance_plan"] = plan_metadata
            trial_id = synth._build_backtest_trial_id(
                factor_name=factor_name,
                selection_mode=selection_mode,
                top_pct=resolved_pct,
                top_k=top_k_value,
                synthesis_name=method_name,
            )
            if plan_diagnostic is not None:
                synth._execution_metrics.setdefault("synthesis_diagnostics", []).append({
                    **plan_diagnostic,
                    "synthesis_name": method_name,
                    "factor_name": factor_name,
                    "trial_id": trial_id,
                    "oos_score_reuse_requested": raw_allow_reuse,
                    "oos_score_reuse_gate_result": gate_reason,
                })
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
                            **({"rebalance_plan": plan_metadata} if plan is not None else {}),
                        },
                        diagnostics_output_dir=synth.config.get(
                            "output_settings", {}
                        ).get("diagnostics_output_dir"),
                        factor_load_cache=factor_load_cache,
                        synthesis_score_cache=synthesis_score_cache,
                        tradeability_cache=tradeability_cache,
                        slot=slot_arg,
                        frequency=freq_arg,
                        factor_values_store=store_arg,
                        factor_identities=identities_arg,
                        emit_target_positions=bool(
                            getattr(synth, "emit_target_positions", False)
                        ),
                        **runner_extra_kwargs,
                    )

                    results = runner.run_backtest(
                        factor_df=factor_wide_for_runner,
                        price_df=price_wide,
                        open_df=open_wide,
                        factor_ratio_df=factor_ratio_df,
                        dynamic_pools=dynamic_pools,
                        rebalance_freq=rebalance_freq,
                        **plan_kwargs,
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
                snapshot_path = (
                    Path(
                        output_cfg.get(
                            "alignment_output_dir", "outputs/synthesis/alignment"
                        )
                    )
                    / experiment_name
                    / f"factor_values_snapshot.{alignment_output_format}"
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
                    dict(iter_runner_config, top_k_strategy=gross_top_k_cfg),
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
                    tradeability_cache=tradeability_cache,
                    slot=slot_arg,
                    frequency=freq_arg,
                    factor_values_store=store_arg,
                    factor_identities=identities_arg,
                    **runner_extra_kwargs,
                )
                try:
                    candidate_gross_result = gross_runner.run_backtest(
                        factor_df=factor_wide_for_runner,
                        price_df=price_wide,
                        open_df=open_wide,
                        factor_ratio_df=factor_ratio_df,
                        dynamic_pools=dynamic_pools,
                        rebalance_freq=rebalance_freq,
                        **plan_kwargs,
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
                if results.get("execution_record_path") is not None:
                    summary["execution_record_path"] = results["execution_record_path"]
                if results.get("target_positions_path") is not None:
                    summary["target_positions_path"] = results["target_positions_path"]
                if results.get("target_positions_error") is not None:
                    summary["target_positions_error"] = results["target_positions_error"]
                if results.get("record_metrics") is not None:
                    summary["record_metrics"] = results["record_metrics"]
                if "metric_status" in results:
                    summary["metric_status"] = results["metric_status"]
                if plan is not None:
                    summary["rebalance_plan"] = plan_metadata
                    summary["actual_fill_dates"] = results["actual_fill_dates"]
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
                if plan is not None:
                    candidate_entry["rebalance_config"]["rebalance_plan"] = plan_metadata
                synth._last_bundle_backtest = candidate_entry
                if not hasattr(synth, "_bundle_backtests") or synth._bundle_backtests is None:
                    synth._bundle_backtests = []
                synth._bundle_backtests.append(candidate_entry)
                if benchmark_cfg.get("enabled", False) and not getattr(
                    synth, "_p2_benchmark_done", False
                ):
                    benchmark_report = synth._run_p2_benchmark_suite(
                        synthesis_name=method_name,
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
                        **plan_kwargs,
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
                        **{key: results[key] for key in (
                            "sharpe_ratio", "calmar_ratio", "sortino_ratio", "metric_status",
                        ) if key in results},
                    }
                )
                synth.logger.warning(
                    f"[VectorBT] 回测失败 ({pct_label}, trial_id={trial_id}): {results.get('error')}"
                )

    except (PITValidationError, UnifiedRebalancePlanError):
        raise
    except Exception as e:
        synth.logger.error(f"[VectorBT] Top-K回测异常: {e}")
        raise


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
        missing_metrics = backtest_metric_errors(item)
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
