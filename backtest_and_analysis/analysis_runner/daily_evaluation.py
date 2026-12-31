"""Daily return alignment, panel evaluation, causal gate, and batch context helpers."""
from __future__ import annotations

from dataclasses import asdict
from numbers import Real
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backtest_and_analysis.alphalens_runner import (
    AlphalensRunner,
    InsufficientCrossSectionAssets,
    MaxLossExceededError,
    _demean_float32_by_date,
)
from backtest_and_analysis.evaluation import EvaluationEngine, evaluate_interval_usability
from backtest_and_analysis.evaluation.cross_section import (
    _adaptive_usability_inputs,
    _resolved_usability_horizon,
)
from backtest_and_analysis.evaluation.labels import (
    ExecutionConvention,
    UnifiedReturnLabeler,
    resolve_daily_calendar,
    validate_daily_horizons,
)
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from backtest_and_analysis.price_fetcher import PriceFetcher
from utils.batch_shared_data import BatchSharedDataContext, fetcher_lock
from utils.market_db.guards import require_single_market_db
from utils.slots.contracts import ExecutionProfile

from . import active_logger, facade_attr

_DEFAULT_ALPHALENS_RUNNER = AlphalensRunner


def _use_legacy_alphalens_adapter(
    config: Optional[Dict[str, Any]],
    runner: Any = None,
) -> bool:
    """Use AlphalensRunner only when explicitly requested or monkeypatched by legacy callers."""
    if runner is not None:
        return True
    if config and bool(config.get("use_legacy_alphalens")):
        return True
    # Preserve compatibility with legacy tests that monkeypatch run_analysis_main.AlphalensRunner.
    return facade_attr("AlphalensRunner", AlphalensRunner) is not _DEFAULT_ALPHALENS_RUNNER


def _should_skip_batch_return_precompute(
    config: Optional[Mapping[str, Any]],
    runner: Any = None,
) -> bool:
    """Skip batch forward-return precompute when bar publishing handles raw evaluation in one pass."""
    if not config or config.get("_bar_evaluation_directory") is None:
        return False
    if facade_attr("_use_legacy_alphalens_adapter", _use_legacy_alphalens_adapter)(config, runner):
        return False
    modes = config.get("neutralization_modes")
    return modes is None or "raw" in modes


def _pricing_series_to_wide(pricing: pd.Series) -> pd.DataFrame:
    """Convert a two-level (asset, date) or (date, asset) pricing Series to a wide DataFrame."""
    if not isinstance(pricing, pd.Series):
        raise TypeError("pricing must be a Series")
    if pricing.empty:
        return pd.DataFrame()
    if not isinstance(pricing.index, pd.MultiIndex) or pricing.index.nlevels != 2:
        raise ValueError("pricing must have a two-level asset/date index")
    names = list(pricing.index.names)
    if "date" in names:
        date_level = names.index("date")
    elif "asset" in names:
        date_level = 1 - names.index("asset")
    else:
        try:
            pd.to_datetime(pricing.index.get_level_values(0)[:1], errors="raise")
            date_level = 0
        except Exception:
            date_level = 1
    asset_level = 1 - date_level
    dates = pd.to_datetime(pricing.index.get_level_values(date_level), errors="raise")
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)
    canonical = pd.Series(
        pricing.to_numpy(),
        index=pd.MultiIndex.from_arrays([dates, pricing.index.get_level_values(asset_level)], names=["date", "asset"]),
        name=pricing.name,
    )
    if canonical.index.has_duplicates:
        dup = canonical.index[canonical.index.duplicated()].unique()[:3].tolist()
        raise ValueError(f"Duplicate daily close keys in pricing: {dup}")
    return canonical.unstack(level="asset").sort_index()


def _normalize_dt_frame(frame: pd.DataFrame) -> pd.DataFrame:
    idx = pd.to_datetime(frame.index, errors="raise")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = frame.copy()
    out.index = idx
    return out[~out.index.duplicated(keep="last")].sort_index()


def _align_daily_factor_and_pricing(factor_df: pd.DataFrame, prices_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align wide factor and price frames to overlapping timezone-naive session dates."""
    if isinstance(factor_df.index, pd.MultiIndex):
        raise ValueError("factor_df must have a one-dimensional date index")
    normalize_fn = facade_attr("_normalize_dt_frame", _normalize_dt_frame)
    factor_aligned, prices_aligned = normalize_fn(factor_df), normalize_fn(prices_df)
    common_dates = factor_aligned.index.intersection(prices_aligned.index)
    if len(common_dates) == 0:
        raise ValueError("No overlapping dates after business day alignment")
    return factor_aligned.loc[common_dates].dropna(how="all"), prices_aligned.loc[prices_aligned.index >= common_dates.min()]


def _normalize_forward_returns_df(forward_returns: pd.DataFrame, pricing: pd.Series) -> pd.DataFrame:
    """Normalize forward returns to decimal, tz-naive (date, asset) MultiIndex format."""
    if not isinstance(forward_returns, pd.DataFrame):
        raise TypeError("forward_returns must be a DataFrame")
    if not forward_returns.empty and (not isinstance(forward_returns.index, pd.MultiIndex) or forward_returns.index.nlevels != 2):
        raise ValueError("forward_returns must have a two-level date/asset index")
    normalized = forward_returns.copy()
    if not normalized.empty:
        dates = pd.to_datetime(normalized.index.get_level_values(0), errors="raise")
        if getattr(dates, "tz", None) is not None:
            dates = dates.tz_localize(None)
        normalized.index = pd.MultiIndex.from_arrays([dates, normalized.index.get_level_values(1)], names=["date", "asset"])
        if normalized.index.has_duplicates:
            dup = normalized.index[normalized.index.duplicated()].unique()[:3].tolist()
            raise ValueError(f"Duplicate daily return keys in forward_returns: {dup}")
    rename_cols = {
        col: f"{int(col)}D" for col in normalized.columns
        if isinstance(col, (int, np.integer)) and not isinstance(col, (bool, np.bool_)) and f"{int(col)}D" not in normalized.columns
    }
    if rename_cols:
        normalized = normalized.rename(columns=rename_cols)
    unit = normalized.attrs.get("return_unit")
    if unit is None and isinstance(pricing, (pd.Series, pd.DataFrame)):
        profile = pricing.attrs.get("execution_profile")
        unit = getattr(profile, "return_unit", None) or getattr(profile, "unit", None)
    if unit == "percent":
        num_cols = [c for c in normalized.columns if pd.api.types.is_numeric_dtype(normalized[c])]
        if num_cols:
            normalized[num_cols] = normalized[num_cols] / 100.0
        normalized.attrs = {**normalized.attrs, "return_unit": "decimal"}
    return normalized


def _default_daily_execution_profile() -> ExecutionProfile:
    rules = ExecutionConvention.CLOSE_TO_CLOSE.value
    return ExecutionProfile(
        rules.entry_price_field, rules.exit_price_field, rules.min_entry_offset,
        rules.exit_adjustment, rules.unit, rules.gap_rule, "cross_session",
    )


def _label_daily_returns_with_labeler(
    pricing: pd.Series, prices_fixed: pd.DataFrame, calendar: Any, *, periods: tuple[int, ...], execution_lag: int,
) -> pd.DataFrame:
    """Compute daily forward-return labels directly via UnifiedReturnLabeler."""
    pricing_series = prices_fixed.stack().dropna()
    pricing_series.index.names = ["date", "asset"]
    pricing_series.attrs = pricing.attrs.copy()
    profile = pricing.attrs.get("execution_profile") if isinstance(pricing, pd.Series) else None
    if profile is None:
        profile = facade_attr("_default_daily_execution_profile", _default_daily_execution_profile)()
    return UnifiedReturnLabeler(profile)._label_daily(pricing_series, calendar, execution_lag, periods).returns


def _build_daily_evaluation_panel(
    factor_df: pd.DataFrame, forward_returns: pd.DataFrame, *, periods: tuple[int, ...],
) -> Optional[tuple[EvaluationPanel, list[str]]]:
    """Build an EvaluationPanel preserving full signal-time cross-sections for quantile bins."""
    requested_cols = [col for col in dict.fromkeys(f"{int(p)}D" for p in periods) if col in forward_returns.columns]
    if not requested_cols or factor_df.empty:
        return None
    factor_stack = factor_df.stack()
    factor_valid = factor_stack.loc[np.isfinite(factor_stack.to_numpy(dtype=float, na_value=np.nan))].astype(float)
    factor_valid.index.names = ["date", "asset"]
    if factor_valid.empty:
        return None
    aligned_returns = forward_returns[requested_cols].reindex(factor_valid.index)
    has_valid_return = np.isfinite(aligned_returns.to_numpy(dtype=float, na_value=np.nan)).any(axis=1)
    if not has_valid_return.any():
        return None
    # Keep only dates with non-constant factor cross-sections and >= 1 valid return so trailing NaNs do not extend monthly HAC grids.
    nonconstant_dates = factor_valid.groupby(level=0).nunique()
    evaluable_dates = nonconstant_dates[nonconstant_dates > 1].index.intersection(
        factor_valid.index[has_valid_return].get_level_values(0).unique()
    )
    if evaluable_dates.empty:
        return None
    eval_factor = factor_valid.loc[factor_valid.index.get_level_values(0).isin(evaluable_dates)]
    eval_returns = aligned_returns.loc[eval_factor.index]
    long_df = pd.DataFrame({"factor": eval_factor, **{col: eval_returns[col].to_numpy(dtype=float, na_value=np.nan) for col in requested_cols}})
    return EvaluationPanel.from_long(long_df.astype(float)), requested_cols


def _attach_trading_calendar_attr(ic_df: pd.DataFrame, trading_calendar: Any) -> None:
    if trading_calendar is None:
        return
    from utils.session_calendar import SessionCalendar, TradingCalendar

    if not isinstance(trading_calendar, TradingCalendar) and isinstance(trading_calendar, SessionCalendar):
        trading_calendar = TradingCalendar.from_calendar(trading_calendar)
    ic_df.attrs["trading_calendar"] = trading_calendar


def _minimal_evaluation_results(periods: tuple[int, ...], *, trading_calendar: Any = None) -> Dict[str, pd.DataFrame]:
    period_labels = [f"{int(p)}D" for p in dict.fromkeys(periods)]
    ic_df = pd.DataFrame({period: [np.nan] for period in period_labels})
    facade_attr("_attach_trading_calendar_attr", _attach_trading_calendar_attr)(ic_df, trading_calendar)
    ir_df = pd.DataFrame({"ir": [np.nan] * len(period_labels)}, index=period_labels)
    ir_df.index.name = "period"
    return {"ic": ic_df, "ir": ir_df, "quantile_returns": pd.DataFrame(), "std_err": pd.DataFrame()}


def _resolve_eval_params(config: Dict, runner: Optional[AlphalensRunner] = None) -> tuple[tuple[int, ...], int, int]:
    """Resolve (periods, n_quantiles, execution_lag) before fetching prices."""
    periods = tuple(getattr(runner, "periods", None) or config.get("ic_periods") or (1, 5, 10))
    n_quantiles = int(getattr(runner, "n_quantiles", None) or config.get("n_quantiles", 5))
    execution_lag = int(getattr(runner, "execution_lag", config.get("execution_lag", 1)))
    return periods, n_quantiles, execution_lag


def _required_future_sessions(periods: tuple[int, ...], execution_lag: int, *, mining_only: bool = False) -> int:
    """Return post-end_date sessions required by UnifiedReturnLabeler for close-to-close horizons."""
    if mining_only or not periods:
        return 0
    sched = UnifiedReturnLabeler(facade_attr("_default_daily_execution_profile", _default_daily_execution_profile)()).scheduler(int(execution_lag))
    return max(sched.trade_bar_indices(0, int(p))[1] for p in periods)


def _prepare_daily_clean_factor(
    factor_series: pd.Series, forward_returns: pd.DataFrame, columns: list[str], n_quantiles: int,
) -> Optional[pd.DataFrame]:
    """Bin signal-time finite factor values before aligning with precomputed or labeled returns."""
    valid_factor = factor_series.loc[np.isfinite(factor_series.to_numpy(dtype=float, na_value=np.nan))]
    common_index = valid_factor.index.intersection(forward_returns.index)
    if len(common_index) == 0:
        return None
    signal_quantiles = valid_factor.groupby(level=0).transform(
        lambda values: pd.qcut(values, q=n_quantiles, labels=False, duplicates="drop") + 1 if values.nunique() > 1 else np.nan
    )
    result_data = {"factor": valid_factor.loc[common_index], **{col: forward_returns.loc[common_index, col] for col in columns}}
    result_data["factor_quantile"] = signal_quantiles.loc[common_index]
    clean = pd.DataFrame(result_data).dropna(subset=["factor", "factor_quantile"])
    if clean.empty:
        return None
    clean["factor_quantile"] = clean["factor_quantile"].astype(int)
    return clean.dropna(subset=columns, how="all")


def _format_cross_section_results(
    statistics: Any, panel: EvaluationPanel, clean_factor: pd.DataFrame, buckets: np.ndarray,
    columns: list[str], *, raw_quantiles: bool, trading_calendar: Any = None,
) -> Dict[str, pd.DataFrame]:
    ic_data = pd.DataFrame({col: statistics.horizons[col].ic.values for col in columns}, index=panel.datetimes)
    hac_inference = {}
    for col in columns:
        result = statistics.horizons[col]
        hac, sizes = _adaptive_usability_inputs(
            result, col, "daily", datetimes=panel.datetimes, trading_calendar=trading_calendar,
        )
        hac_inference[col] = asdict(evaluate_interval_usability(
            hac,
            point_estimate=result.ic_summary.mean,
            point_reason=None if np.isfinite(result.ic_summary.mean) else result.ic_summary.reason,
            horizon=_resolved_usability_horizon(col, "daily"),
            cross_section_sizes=sizes,
            ic_method="spearman",
        ))
    ic_data.attrs["hac_inference"] = hac_inference
    facade_attr("_attach_trading_calendar_attr", _attach_trading_calendar_attr)(ic_data, trading_calendar)
    ir_by_period = {}
    for col, values in ic_data.items():
        observed = values.dropna()
        deviation = observed.std()
        ir_by_period[col] = observed.mean() if len(observed) == 1 else observed.mean() / deviation if deviation > 0 else np.nan
    ir_df = pd.Series(ir_by_period, name="ir").rename_axis("period").to_frame()
    if raw_quantiles:
        occupied = sorted(clean_factor["factor_quantile"].unique())
        q_df = pd.concat({col: pd.DataFrame(statistics.horizons[col].bucket_returns[:, np.asarray(occupied) - 1], index=panel.datetimes, columns=occupied) for col in columns}, axis=1)
        q_df.columns.names = ["period", "quantile"]
        return {"ic": ic_data, "ir": ir_df, "quantile_returns": q_df, "std_err": pd.DataFrame()}
    present = np.zeros((len(panel.datetimes), statistics.turnover.shape[1] + 1), dtype=bool)
    rows, cols = np.nonzero(buckets)
    present[rows, buckets[rows, cols]] = True
    bucket, date_idx = np.nonzero(present.T)
    q_index = pd.MultiIndex.from_arrays([bucket, panel.datetimes.take(date_idx)], names=["factor_quantile", "date"])
    q_df = pd.DataFrame({col: statistics.horizons[col].bucket_returns[date_idx, bucket - 1] for col in columns}, index=q_index)
    std_df = pd.DataFrame({col: statistics.horizons[col].bucket_standard_errors[date_idx, bucket - 1] for col in columns}, index=q_index)
    for col in columns:
        if clean_factor[col].dtype == np.dtype("float32"):
            excess = _demean_float32_by_date(clean_factor[col])
            moments = excess.groupby([clean_factor["factor_quantile"], excess.index.get_level_values(0)]).agg(["mean", "std", "count"])
            q_df[col] = moments["mean"].astype(float)
            std_df[col] = moments["std"].astype(float) / np.sqrt(moments["count"])
    return {"ic": ic_data, "ir": ir_df, "quantile_returns": q_df, "std_err": std_df}


def _evaluate_daily_with_engine(
    factor_df: pd.DataFrame, pricing: pd.Series, forward_returns: Optional[pd.DataFrame] = None,
    *, periods: tuple[int, ...] = (1, 5, 10), n_quantiles: int = 5, execution_lag: int = 1, max_loss: float = 0.35,
) -> Dict[str, pd.DataFrame]:
    """Evaluate daily factor cross-sections directly with UnifiedReturnLabeler + EvaluationEngine."""
    unique_periods = tuple(dict.fromkeys(validate_daily_horizons(periods, execution_lag)))
    if isinstance(max_loss, (bool, np.bool_)) or not isinstance(max_loss, Real) or not np.isfinite(max_loss) or not 0 <= max_loss <= 1:
        raise ValueError("max_loss must be a finite number in [0, 1]")
    if isinstance(n_quantiles, (bool, np.bool_)) or not isinstance(n_quantiles, (int, np.integer)) or n_quantiles <= 0:
        raise ValueError("n_quantiles must be a positive integer")
    if not isinstance(factor_df, pd.DataFrame):
        raise TypeError("factor_df must be a DataFrame")
    if not isinstance(pricing, pd.Series):
        raise TypeError("pricing must be a Series")
    if forward_returns is not None and not isinstance(forward_returns, pd.DataFrame):
        raise TypeError("forward_returns must be a DataFrame")
    require_single_market_db(factor_df, pricing, forward_returns)
    if not factor_df.empty:
        if isinstance(factor_df.index, pd.MultiIndex):
            raise ValueError("factor_df must have a one-dimensional date index")
        pd.to_datetime(factor_df.index, errors="raise")
        factor_df.to_numpy(dtype=float, na_value=np.nan)
    if not pricing.empty and (not isinstance(pricing.index, pd.MultiIndex) or pricing.index.nlevels != 2):
        raise ValueError("pricing must have a two-level asset/date index")
    if forward_returns is not None and not forward_returns.empty:
        if not isinstance(forward_returns.index, pd.MultiIndex) or forward_returns.index.nlevels != 2:
            raise ValueError("forward_returns must have a two-level date/asset index")
        forward_returns.to_numpy(dtype=float, na_value=np.nan)
    resolved_calendar = pricing.attrs.get("trading_calendar")
    if forward_returns is None and not pricing.empty:
        resolved_calendar = resolve_daily_calendar(pricing, None)
        date_level = "date" if "date" in pricing.index.names else -1
        dates = pd.to_datetime(pricing.index.get_level_values(date_level))
        resolved_calendar.validate_coverage(dates.min(), dates.max())
    if not factor_df.empty and len(factor_df.columns.unique()) < 2:
        raise InsufficientCrossSectionAssets()
    input_count = int(np.isfinite(factor_df.to_numpy(dtype=float, na_value=np.nan)).sum()) if not factor_df.empty else 0
    retained_count = 0

    def minimal() -> Dict[str, pd.DataFrame]:
        loss = (input_count - retained_count) / input_count if input_count else 0.0
        if loss > max_loss:
            raise MaxLossExceededError(f"max_loss exceeded: loss={loss:.6g}, max_loss={max_loss:.6g}, retained={retained_count}/{input_count}")
        return facade_attr("_minimal_evaluation_results", _minimal_evaluation_results)(unique_periods, trading_calendar=resolved_calendar)

    data_coverage = (factor_df.count().sum() / factor_df.size) if factor_df.size > 0 else 0.0
    if factor_df.empty or data_coverage < 0.05 or (prices_df := facade_attr("_pricing_series_to_wide", _pricing_series_to_wide)(pricing)).empty:
        return minimal()
    factor_fixed, prices_fixed = facade_attr("_align_daily_factor_and_pricing", _align_daily_factor_and_pricing)(factor_df, prices_df)
    factor_series = factor_fixed.stack().dropna()
    factor_series.index.names = ["date", "asset"]
    if len(factor_series) < 50:
        return minimal()
    if forward_returns is None:
        forward_returns = facade_attr("_label_daily_returns_with_labeler", _label_daily_returns_with_labeler)(pricing, prices_fixed, resolved_calendar, periods=unique_periods, execution_lag=int(execution_lag))
    normalized_returns = facade_attr("_normalize_forward_returns_df", _normalize_forward_returns_df)(forward_returns, pricing)
    columns = [f"{int(p)}D" for p in unique_periods if f"{int(p)}D" in normalized_returns.columns]
    clean_factor = facade_attr("_prepare_daily_clean_factor", _prepare_daily_clean_factor)(factor_series, normalized_returns, columns, int(n_quantiles)) if columns else None
    if clean_factor is None or clean_factor.empty:
        return minimal()
    retained_count = int((
        np.isfinite(clean_factor["factor"].to_numpy(dtype=float, na_value=np.nan))
        & np.isfinite(clean_factor["factor_quantile"].to_numpy(dtype=float, na_value=np.nan))
        & np.isfinite(clean_factor[columns].to_numpy(dtype=float, na_value=np.nan)).any(axis=1)
    ).sum())
    if ((input_count - retained_count) / input_count if input_count else 0.0) > max_loss:
        return minimal()
    values = clean_factor[["factor", *columns]]
    panel = EvaluationPanel.from_long(pd.DataFrame(values.to_numpy(dtype=float, na_value=np.nan), index=values.index, columns=values.columns))
    buckets = clean_factor["factor_quantile"].unstack().reindex(index=panel.datetimes, columns=panel.assets).fillna(0).to_numpy(dtype=np.intp)
    raw_quantiles = any(isinstance(clean_factor[col].dtype, pd.Float32Dtype) for col in columns)
    statistics = EvaluationEngine("cross_sectional").evaluate(
        panel, n_quantiles=max(2, int(n_quantiles), int(buckets.max(initial=0))), bucket_labels=buckets,
        _legacy_ic_rounding=True, return_mode="raw" if raw_quantiles else "cross_section_excess", bucket_standard_errors=not raw_quantiles,
    ).splits["full"].statistics
    return facade_attr("_format_cross_section_results", _format_cross_section_results)(statistics, panel, clean_factor, buckets, columns, raw_quantiles=raw_quantiles, trading_calendar=resolved_calendar)


def _compute_mining_only_ic(
    factor_df: pd.DataFrame,
    pricing: pd.Series,
    periods: tuple[int, ...],
) -> pd.DataFrame:
    """Compute only the daily RankIC required by the mining admission gate."""
    if not isinstance(pricing.index, pd.MultiIndex) or pricing.index.names[0] != "asset":
        raise ValueError("mining-only pricing must use an (asset, date) MultiIndex")
    unique_periods = tuple(dict.fromkeys(validate_daily_horizons(periods, 1)))
    prices_df = facade_attr("_pricing_series_to_wide", _pricing_series_to_wide)(pricing)
    factor_fixed, prices_fixed = facade_attr("_align_daily_factor_and_pricing", _align_daily_factor_and_pricing)(factor_df, prices_df)
    calendar = resolve_daily_calendar(pricing, None)
    forward_returns = facade_attr("_label_daily_returns_with_labeler", _label_daily_returns_with_labeler)(
        pricing, prices_fixed, calendar, periods=unique_periods, execution_lag=1,
    )
    built = facade_attr("_build_daily_evaluation_panel", _build_daily_evaluation_panel)(factor_fixed, forward_returns, periods=unique_periods)
    if built is None:
        return pd.DataFrame(columns=[f"{p}D" for p in unique_periods])
    panel, columns = built
    statistics = EvaluationEngine("cross_sectional").evaluate(
        panel,
        n_quantiles=5,
        _legacy_ic_rounding=True,
        signal_diagnostics=False,
        return_diagnostics=False,
    ).splits["full"].statistics
    return pd.DataFrame(
        {column: statistics.horizons[column].ic.values for column in columns},
        index=panel.datetimes,
    )


def _run_causal_gate_for_factor(factor: Any, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Run the automatic causal verification gate when required or fast-path execution is requested."""
    from utils.causal_gate_window import parse_gate_window
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import fast_path_request_status, supports_pit_replay_fallback

    years = parse_gate_window(config.get("causal_gate_window_years"))
    if not isinstance(factor, FactorBase):
        return None
    if not supports_pit_replay_fallback(factor):
        factor._require_causal_verification = True
    else:
        bar_grid = bool(getattr(getattr(factor, "_frequency_route", None), "bar_grid", False))
        requested, _, _ = fast_path_request_status(factor, FactorBase, bar_grid=bar_grid)
        if not requested:
            return None

    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError, verify_factor_causality

    policy = config.get("causal_gate_policy") or "reject"
    raw_chunk = int(config.get("five_minute_stock_chunk_size", 0) or 0)
    gate = verify_factor_causality(
        factor, on_failure=policy, apply_to_factor=True, causal_gate_window_years=years,
        chunk_size=raw_chunk if raw_chunk > 0 else None,
    )
    report = gate.to_dict()
    config.setdefault("_causal_gate_reports", []).append(report)
    if not gate.ok:
        config["_causal_gate_failure"] = report
        raise CausalFastPathGateError(
            f"Causal fast-path gate rejected {gate.factor_name}: {gate.failure_reason}",
            gate_result=report,
        )
    if gate.status == "failed_fallback":
        active_logger().warning(
            "Causal fast-path gate fell back to pit_replay for %s: %s",
            gate.factor_name,
            gate.failure_reason,
        )
    return report


def _summarize_numeric_frame(table: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    numeric = table.select_dtypes(include="number")
    for col in numeric.columns:
        arr = numeric[col].to_numpy(dtype=float, na_value=np.nan)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            summary[str(col)] = {
                "sample_count": int(finite.size),
                "mean": float(finite.mean()),
            }
    return summary


def _record_analysis_statistics(evidence: dict | None, results: Dict[str, Any]) -> None:
    if evidence is None:
        return
    stat_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    count = 0
    summarize_fn = facade_attr("_summarize_numeric_frame", _summarize_numeric_frame)
    for key in ("ic", "ir", "quantile_returns", "alphalens_data"):
        table = results.get(key)
        if isinstance(table, pd.DataFrame) and not table.empty:
            table_summary = summarize_fn(table)
            if table_summary:
                stat_summary[key] = table_summary
                count += sum(entry["sample_count"] for entry in table_summary.values())
    if not stat_summary or not count:
        raise RuntimeError(f"No finite analysis statistics for {results['factor_name']}")
    evidence["stat_summary"] = stat_summary
    evidence["finite_stat_count"] = count


def _merge_evaluation_results(
    combined_results: Dict[str, Any],
    eval_results: Any,
    factor_name: str,
) -> None:
    if eval_results is None:
        return
    if isinstance(eval_results, dict):
        if eval_results:
            combined_results.update(eval_results)
    elif isinstance(eval_results, pd.DataFrame):
        if not eval_results.empty:
            combined_results['alphalens_data'] = eval_results
            active_logger().warning(f"alphalens_results is DataFrame instead of dict for factor {factor_name}")
    else:
        active_logger().warning(f"Unexpected alphalens_results type: {type(eval_results)} for factor {factor_name}")


def _fetcher_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    return {k: config.get(k) for k in ("duckdb_path", "price_table", "parquet_dir", "data_config_path")}


def _init_batch_context(config: Dict[str, Any], items: List[Any], price_fetcher: Any, resources: Optional[Dict[str, Any]]) -> Optional[BatchSharedDataContext]:
    kw = facade_attr("_fetcher_kwargs", _fetcher_kwargs)(config)
    batch_cls = facade_attr("BatchSharedDataContext", BatchSharedDataContext)
    pf_cls = facade_attr("PriceFetcher", PriceFetcher)
    ctx = batch_cls.from_config(config, factors_or_classes=items, price_fetcher=price_fetcher, price_fetcher_factory=lambda: pf_cls(**kw))
    if resources is not None and ctx is not None:
        resources['shared_context'] = ctx
    return ctx


def _fetch_batch_pricing(config: Dict[str, Any], code_list: List[str], start_date: str, end_date: str, future_periods: int, *, price_fetcher: Any = None, shared_context: Optional[BatchSharedDataContext] = None) -> tuple[Any, pd.Series]:
    kw = facade_attr("_fetcher_kwargs", _fetcher_kwargs)(config)
    pf_cls = facade_attr("PriceFetcher", PriceFetcher)
    if shared_context is not None:
        if price_fetcher is None and shared_context._price_fetcher is None and shared_context._price_fetcher_factory is None:
            shared_context._price_fetcher_factory = lambda: pf_cls(**kw)
        fetcher = shared_context.get_price_fetcher(price_fetcher=price_fetcher, **kw)
        return fetcher, shared_context.get_or_fetch_pricing(code_list, start_date, end_date, future_periods=future_periods, price_fetcher=fetcher, **kw)
    fetcher = price_fetcher if price_fetcher is not None else pf_cls(**kw)
    with facade_attr("fetcher_lock", fetcher_lock)(fetcher):
        return fetcher, fetcher.fetch(code_list, start_date, end_date, future_periods=future_periods)


def _resolve_batch_forward_returns(config: Dict[str, Any], pricing: pd.Series, code_list: List[str], start_date: str, end_date: str, periods: tuple[int, ...], execution_lag: int, *, pool_name: str = "static", source_signature: str = "", default_cache_dir: Optional[str] = None, shared_context: Optional[BatchSharedDataContext] = None) -> Optional[pd.DataFrame]:
    use_disk = config.get('use_precomputed_returns', True)
    disk_dir = (config.get('forward_returns_cache_dir') or default_cache_dir or config.get('cache_dir')) if use_disk else None
    calc_cls = facade_attr("ForwardReturnsCalculator", ForwardReturnsCalculator)
    if shared_context is not None and shared_context.use_batch_shared_returns:
        return shared_context.get_or_compute_forward_returns(pricing, code_list, start_date, end_date, periods, execution_lag=execution_lag, pool_name=pool_name, source_signature=source_signature, cache_dir=disk_dir, calculator_factory=calc_cls)
    if not use_disk:
        return None
    return calc_cls(cache_dir=disk_dir).calculate_or_load_forward_returns(pricing, code_list, start_date, end_date, periods, execution_lag=execution_lag, source_signature=source_signature)
