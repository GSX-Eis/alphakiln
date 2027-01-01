# -*- coding: utf-8 -*-
"""
Cross-Validation Metric Evaluator

Provides custom metrics for hyperparameter search in cross-validation,
supporting IC, Top-K Return, Sharpe, and other quantitative metrics.
"""

from numbers import Integral, Real
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd
import logging
from scipy.stats import skew, kurtosis, norm

from utils.config.schemas.synthesis import resolve_cv_options
from utils.session_calendar import calendar_annual_periods, calendar_annual_sessions
from utils.time_axis import Frequency


ANNUALIZED_METRICS = {"sharpe", "topk_sharpe", "gt_score"}
RETURN_METRICS = ANNUALIZED_METRICS | {"top_k", "topk_return", "deflated_sharpe", "net_topk_dsr"}


def _fixed_label(config, root=None):
    from factor_synthesis.core.factor_ops import LABEL_MODE_CLOSE_TO_CLOSE, resolve_label_definition

    label = config.get("_effective_label_definition") or config.get("label_definition")
    if not label and root is not None:
        label = root.get("label_definition")
    return resolve_label_definition(label)["mode"] == LABEL_MODE_CLOSE_TO_CLOSE


def label_annualization(config):
    """Return the rate and horizon in the same unit, independent of sample dates."""
    periods = config.get("periods_per_year")
    if "periods_per_year" not in config and config.get("frequency") in ("1d", "daily"):
        periods = calendar_annual_sessions(None)
    if not _fixed_label(config) and "_annualization_horizon" not in config:
        raise ValueError("Scheduled labels require a resolved annualization horizon")
    horizon = config.get("_annualization_horizon", config.get("_label_effective_period"))
    if horizon is None:
        horizon = config.get("target_period", 1)
    if isinstance(periods, bool) or not isinstance(periods, Real) or not np.isfinite(periods) or periods <= 0:
        raise ValueError("periods_per_year must be finite and positive or declare frequency='1d'")
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("target_period must be a positive integer")
    effective = float(periods) / int(horizon)
    if not np.isfinite(effective) or effective <= 0:
        raise ValueError("Effective periods_per_year must be positive")
    return dict(periods_per_year=float(periods), target_period=int(horizon), effective_periods_per_year=effective)


def calendar_periods(slot, frequency, calendar=None):
    if not Frequency.parse(frequency).is_valid:
        raise ValueError("An explicit frequency is required for calendar annualization")
    if slot is not None:
        from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

        calendar = getattr(slot, "calendar", None)
        if calendar is not None:
            provider = SlotDataProvider(slot=slot, frequency=frequency)
            return provider.annualization_spec(calendar=calendar)[2]
    if calendar is None and frequency not in ("1d", "daily"):
        raise ValueError("A bound calendar or explicit periods_per_year is required")
    return calendar_annual_periods(calendar, frequency, series_unit="period")


def _scheduled_event_fraction(calendar, schedule):
    """Count scheduled events over complete declared periods, including full closures."""
    from utils.stock_pool_schedule import generate_rebalance_dates

    start, end = getattr(calendar, "start", None), getattr(calendar, "end", None)
    if start is None or end is None or not callable(getattr(calendar, "validate_coverage", None)):
        raise ValueError("A complete declared calendar is required for short-period schedules")
    freq = "W-SUN" if schedule["unit"] == "week" else "M"
    periods = pd.period_range(start, end, freq=freq)
    if schedule["short_period"] == "last_session":
        # A partial edge cannot prove a full closure. Only count fully covered periods.
        periods = periods[(periods.start_time >= start) & (periods.end_time.normalize() <= end)]
    elif not len(periods) or start != periods[0].start_time or end != periods[-1].end_time.normalize():
        raise ValueError("The declared calendar must cover complete rebalance periods")

    # Compare only periods eligible under the same anchor and month filters.
    if schedule["interval"] > 1:
        anchor = pd.Period(schedule["anchor"], freq=freq)
        periods = periods[(periods.asi8 - anchor.ordinal) % schedule["interval"] == 0]
    if "months" in schedule:
        periods = periods[periods.month.isin(schedule["months"])]
    if schedule["short_period"] == "last_session":
        if not len(periods):
            return 1.0
        start, end = periods[0].start_time, periods[-1].end_time.normalize()
    dates = generate_rebalance_dates(calendar, start, end, schedule, allow_missing_previous=True)
    if dates.empty:
        raise ValueError("No eligible rebalance dates in the declared calendar")
    return len(dates) / len(periods)


def resolve_label_annualization(root, config, slot, frequency, calendar=None):
    """Bind P and h to the label producer, never to observed/surviving rows."""
    periods = config.get("periods_per_year")
    if "periods_per_year" in config:
        label_annualization({"periods_per_year": periods})
    if slot is not None or calendar is not None or periods is None:
        periods = calendar_periods(slot, frequency, calendar)
    if _fixed_label(config, root):
        return label_annualization(dict(config, periods_per_year=periods))

    from factor_synthesis.core.calendar_skip import parse_skip_rules
    from factor_synthesis.core.pool_manager import PoolQuerySpec
    from factor_synthesis.vectorbt_adapter.utils import parse_rebalance_freq
    from utils.stock_pool_schedule import load_pool_policy, resolve_schedule

    filters = root.get("calendar_filters", {})
    if not isinstance(filters, dict):
        filters = {}
    if filters.get("apply_to_backtest", True) and parse_skip_rules(filters.get("skip_months")):
        # Skipped entries and forced exits depend on the execution price calendar.
        raise ValueError("Cannot determine annualization for rebalance labels with active skip windows")
    top = root.get("performance_evaluation", {}).get("top_k_strategy", {})
    plugin = top.get("strategy_plugin") or {}
    if plugin.get("rebalance_dates_source") or top.get("rebalance_dates") is not None:
        raise ValueError("Cannot determine annualization for irregular rebalance dates")
    pool = PoolQuerySpec.from_config(root)
    kind = Frequency.parse(frequency).kind
    cadence = parse_rebalance_freq(top.get("rebalance_freq"), intraday=kind == "intraday")
    if pool.use_dynamic_pools:
        schedule = resolve_schedule(load_pool_policy(), pool.schedule, legacy=pool.rebalance_schedule,
                                    months=pool.rebalance_period_months)
        periods = 52 if schedule["unit"] == "week" else 12
        if "months" in schedule:
            if schedule["interval"] != 1:
                raise ValueError("Cannot determine annualization for filtered multi-month labels")
            periods = len(schedule["months"])
        periods /= schedule["interval"]
        cal = getattr(slot, "calendar", None)
        if cal is None:
            cal = calendar
        if cal is not None or schedule["short_period"] != "last_session":
            periods *= _scheduled_event_fraction(cal, schedule)
        horizon = top.get("holding_period", 5 if kind == "intraday" else 1)
    elif cadence == "bar":
        horizon = top.get("holding_period", 5)
    else:
        # The label producer takes every scheduled event on this path.
        if kind == "week" and cadence != "monthly":
            periods = 52
        elif cadence == "daily":
            cal = getattr(slot, "calendar", calendar)
            if cal is None and kind != "session":
                raise ValueError("Daily rebalance labels require a session calendar")
            periods = periods if kind == "session" else calendar_annual_sessions(cal)
        else:
            periods = 52 if cadence == "weekly" else 12
        horizon = 1
    return label_annualization(dict(periods_per_year=periods, target_period=horizon))


def aligned_returns(raw_returns: Optional[pd.Series], index: pd.MultiIndex) -> np.ndarray:
    """Keep panel positions intact until the evaluator filters the scoring universe."""
    if raw_returns is None:
        raise ValueError("Return-based selection requires keyed raw_returns")
    values = raw_returns.reindex(index).to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(values), values, np.nan)


class CVMetricEvaluator:
    """
    Cross-validation metric evaluator for parameter search
    
    Supports metrics:
    - top_k: Mean return of top-K stocks per day
    - ic: Cross-sectional Spearman/Pearson IC
    - sharpe: Long-Short Sharpe ratio
    - topk_return: Alias for top_k
    - topk_sharpe: Sharpe ratio of top-K returns
    - mse: Negative mean squared error
    - r2: R-squared (sklearn default)
    
    Supports optional bottom-truncation for long-only evaluation:
    - eval_truncate_bottom_pct: float in [0, 1), removes the bottom N% of
      predictions per date before metric computation. Useful in markets
      without short selling (e.g. A-share) where bottom quantile groups
      are irrelevant to portfolio returns.
    """
    
    SUPPORTED_METRICS = RETURN_METRICS | {"ic", "r2", "mse", "rmse"}
    
    def __init__(
        self,
        metric: str,
        config: dict,
        logger: Optional[logging.Logger] = None,
        n_trials: int = 1,
    ):
        """
        Initialize evaluator
        
        Args:
            metric: Metric name ("top_k", "ic", "sharpe", "topk_sharpe", "r2")
            config: Configuration dict containing:
                - top_k_size: int, number of top stocks to select (default: 10)
                - cv_weight_mode: str, "fixed_k" or "score_weighted"
                - cv_top_pct: float, top percentage for score weighting
                - periods_per_year: annual bar count (required for Sharpe unless frequency="1d")
                - target_period: int, holding period for annualization
                - eval_truncate_bottom_pct: float, fraction of bottom predictions
                  to discard per date before evaluation (default: 0.0 = no truncation)
            logger: Optional logger
            n_trials: int, number of parameter trials for multiple-testing correction
        """
        if metric not in self.SUPPORTED_METRICS:
            raise ValueError(
                f"Unknown metric: {metric}. "
                f"Supported: {self.SUPPORTED_METRICS}"
            )
        
        self.metric = metric
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.n_trials = max(1, int(n_trials))
        
        # Extract config values
        self.top_k, self.weight_mode = resolve_cv_options(config)
        self.top_pct = config.get("cv_top_pct", 0.2)
        self.target_period = config.get("target_period", 1)
        if metric in ANNUALIZED_METRICS:
            self.annualization_factor = np.sqrt(label_annualization(config)["effective_periods_per_year"])
        
        # Long-only truncation: discard bottom N% of predictions per date
        # before computing any metric. Aligns evaluation with A-share long-only
        # portfolio construction where bottom stocks are not actionable.
        raw_truncate = config.get("eval_truncate_bottom_pct", 0.0)
        if raw_truncate is None:
            raw_truncate = 0.0
        if isinstance(raw_truncate, bool) or not isinstance(raw_truncate, Real) or not np.isfinite(raw_truncate):
            raise ValueError(
                f"eval_truncate_bottom_pct must be in [0, 1), got {raw_truncate!r}"
            )
        self.truncate_bottom_pct = float(raw_truncate)
        if not 0.0 <= self.truncate_bottom_pct < 1.0:
            raise ValueError(
                f"eval_truncate_bottom_pct must be in [0, 1), "
                f"got {self.truncate_bottom_pct}"
            )
    
    def _truncate_bottom(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove bottom N% of predictions per date for long-only evaluation.
        
        In markets without short selling (e.g. A-share), the bottom quantile
        groups are irrelevant to portfolio returns. Discarding them before
        metric computation focuses parameter selection on the actionable
        part of the cross-section.
        
        Theoretical support:
        - Clarke, de Silva & Thorley (2002): long-only constraints reduce
          the transfer coefficient; evaluation should reflect constraints.
        - Haitong Securities Research: A-share factors often have 70-78% of
          long-short return from the short side, which is not executable.
        
        Args:
            df: DataFrame with columns ["y_pred", "y_true", "date"]
            
        Returns:
            pd.DataFrame: Filtered DataFrame with bottom predictions removed
        """
        if self.truncate_bottom_pct <= 0:
            return df
        
        keep_threshold = df.groupby("date")["y_pred"].transform(
            lambda x: x.quantile(self.truncate_bottom_pct)
        )
        truncated = df[df["y_pred"] >= keep_threshold]
        
        if truncated.empty:
            return df  # fallback: keep all if truncation removes everything
        
        return truncated
    
    def evaluate(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        dates: Union[np.ndarray, pd.Index],
        instruments: Optional[Union[np.ndarray, pd.Index]] = None,
    ) -> float:
        """
        Calculate metric score
        
        Args:
            y_pred: Model predictions
            y_true: Actual returns/values
            dates: Date array for cross-sectional grouping
            instruments: Nonempty asset IDs, unique per date, required for net_topk_dsr.
            
        Returns:
            float: Metric score (higher is better for all metrics)
        """
        vectors = (y_pred, y_true, dates)
        if instruments is not None:
            vectors += (instruments,)
        if any(np.ndim(values) != 1 for values in vectors):
            raise ValueError("predictions, labels, dates and instruments must be one-dimensional")
        if any(len(values) != len(y_pred) for values in vectors[1:]):
            raise ValueError("predictions, labels, dates and instruments must have equal length")
        if self.metric == "net_topk_dsr" and (instruments is None or len(instruments) == 0):
            raise ValueError("net_topk_dsr requires explicit instruments")
        if len(y_pred) == 0:
            return float("-inf")
        
        # Create DataFrame for vectorized operations
        df = pd.DataFrame({
            "y_pred": y_pred,
            "y_true": y_true,
            "date": dates,
        })
        if instruments is not None:
            df["instrument"] = pd.Index(instruments)
        if self.metric == "net_topk_dsr":
            # A filtered row must not hide an ambiguous position or turnover cost.
            ids = df["instrument"]
            if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
                raise ValueError("net_topk_dsr requires nonempty instrument IDs")
            if df.duplicated(["date", "instrument"]).any():
                raise ValueError("net_topk_dsr requires unique (date, instrument) pairs")
        
        # Drop NaN values
        df = df.dropna()
        
        if df.empty:
            return float("-inf")
        
        # Apply long-only truncation: discard bottom N% of predictions per date
        df = self._truncate_bottom(df)
        
        if self.metric in ("top_k", "topk_return"):
            return self._compute_top_k_return(df)
        elif self.metric == "ic":
            return self._compute_ic(df)
        elif self.metric == "sharpe":
            return self._compute_sharpe(df)
        elif self.metric == "topk_sharpe":
            return self._compute_topk_sharpe(df)
        elif self.metric == "deflated_sharpe":
            return self._compute_deflated_sharpe(df)
        elif self.metric == "net_topk_dsr":
            return self._compute_net_topk_dsr(df)
        elif self.metric == "gt_score":
            return self._compute_gt_score(df)
        elif self.metric in ("mse", "rmse"):
            residual = df["y_pred"].to_numpy(dtype=float) - df["y_true"].to_numpy(dtype=float)
            mse = float(np.mean(residual ** 2))
            return -float(np.sqrt(mse)) if self.metric == "rmse" else -mse
        elif self.metric == "r2":
            return regression_r2(df["y_true"].to_numpy(dtype=float), df["y_pred"].to_numpy(dtype=float))
        else:
            raise ValueError(f"Metric not implemented: {self.metric}")
    
    def _compute_top_k_return(self, df: pd.DataFrame) -> float:
        """
        Compute mean return of top-K stocks per day
        
        Args:
            df: DataFrame with columns ["y_pred", "y_true", "date"]
            
        Returns:
            float: Mean daily top-K return, or -inf when no valid trading days exist
        """
        if self.weight_mode == "score_weighted":
            # Score weighting: weight proportional to excess score over threshold
            threshold = df.groupby("date", observed=True)["y_pred"].transform(
                lambda x: x.quantile(1 - self.top_pct)
            )
            excess = (df["y_pred"] - threshold).clip(lower=0)
            total_excess = excess.groupby(df["date"], observed=True).transform("sum")
            valid_mask = total_excess > 1e-8

            if not bool(valid_mask.any()):
                return float("-inf")

            valid_df = df[valid_mask]
            weights = excess[valid_mask] / total_excess[valid_mask]

            # Weighted return per valid day (skip constant/zero-weight prediction days)
            daily_means = (
                (valid_df["y_true"] * weights)
                .groupby(valid_df["date"], observed=True)
                .sum()
            )
        else:
            # Fixed top-K (equal weight)
            rank_mask = df.groupby("date")["y_pred"].rank(
                method="first", ascending=False
            ) <= self.top_k
            
            top_k_df = df[rank_mask]
            daily_means = top_k_df.groupby("date")["y_true"].mean()
        
        if daily_means.empty:
            return float("-inf")
        
        return float(daily_means.mean())
    
    def _compute_ic(self, df: pd.DataFrame) -> float:
        """
        Compute cross-sectional Spearman IC
        
        Args:
            df: DataFrame with columns ["y_pred", "y_true", "date"]
            
        Returns:
            float: Mean daily IC
        """
        def calc_spearman_ic(group):
            if len(group) < 3:
                return np.nan
            rank_true = group["y_true"].rank()
            rank_pred = group["y_pred"].rank()
            if rank_true.std() < 1e-8 or rank_pred.std() < 1e-8:
                return np.nan
            return rank_true.corr(rank_pred)
        
        daily_ics = df.groupby("date")[["y_true", "y_pred"]].apply(calc_spearman_ic)
        daily_ics = daily_ics.dropna()
        
        if daily_ics.empty:
            return float("-inf")
        
        return float(daily_ics.mean())
    
    def _compute_long_short_daily_diff(self, df: pd.DataFrame) -> Optional[pd.Series]:
        """
        Compute daily long-short returns based on top-K and bottom-K ranking.

        When a trading day has fewer than ``2 * top_k`` valid assets, shrinks
        the effective leg width to ``min(top_k, n // 2)`` so long and short legs
        never overlap. Days with fewer than 2 valid assets are skipped.
        """
        pred_ranks = df.groupby("date", observed=True)["y_pred"].rank(
            method="first", ascending=False
        )
        counts = df.groupby("date", observed=True)["y_pred"].transform("count")
        k_eff = np.minimum(self.top_k, counts // 2)
        valid_day = k_eff >= 1

        long_mask = valid_day & (pred_ranks <= k_eff)
        short_mask = valid_day & (pred_ranks > (counts - k_eff))

        long_rets = df[long_mask].groupby("date", observed=True)["y_true"].mean()
        short_rets = df[short_mask].groupby("date", observed=True)["y_true"].mean()

        combined = pd.concat([long_rets, short_rets], axis=1, keys=["long", "short"])
        combined = combined.dropna()
        if combined.empty:
            return None

        return combined["long"] - combined["short"]
    
    def _compute_sharpe(self, df: pd.DataFrame) -> float:
        """
        Compute long-short Sharpe ratio
        
        Long: Top-K stocks
        Short: Bottom-K stocks
        
        Args:
            df: DataFrame with columns ["y_pred", "y_true", "date"]
            
        Returns:
            float: Annualized Sharpe ratio
        """
        daily_diff = self._compute_long_short_daily_diff(df)
        if daily_diff is None or len(daily_diff) < 2:
            return float("-inf")
        
        ret_mean = daily_diff.mean()
        ret_std = daily_diff.std()
        
        if ret_std < 1e-8:
            return 0.0
        
        # Annualize with adjustment for target period
        ann_factor = self.annualization_factor
        sharpe = (ret_mean / ret_std) * ann_factor
        
        return float(sharpe)
    
    def _compute_topk_sharpe(self, df: pd.DataFrame) -> float:
        """
        Compute Sharpe ratio of top-K portfolio (long only)
        
        Args:
            df: DataFrame with columns ["y_pred", "y_true", "date"]
            
        Returns:
            float: Annualized Sharpe ratio of top-K returns
        """
        # Get top-K stocks per day
        rank_mask = df.groupby("date")["y_pred"].rank(
            method="first", ascending=False
        ) <= self.top_k
        
        top_k_df = df[rank_mask]
        daily_returns = top_k_df.groupby("date")["y_true"].mean()
        
        if len(daily_returns) < 2:
            return float("-inf")
        
        ret_mean = daily_returns.mean()
        ret_std = daily_returns.std()
        
        if ret_std < 1e-8:
            return 0.0
        
        # Annualize
        ann_factor = self.annualization_factor
        sharpe = (ret_mean / ret_std) * ann_factor
        
        return float(sharpe)

    def effective_period_count(self, dates: Union[np.ndarray, pd.Index]) -> int:
        """Count non-overlapping portfolio observations used by this metric."""
        unique_dates = pd.Index(dates).drop_duplicates().sort_values()
        if self.metric != "net_topk_dsr":
            return int(len(unique_dates))
        stride = max(1, int(self.config.get("cv_rebalance_stride", self.target_period)))
        return int(len(unique_dates[::stride]))

    def _compute_net_topk_dsr(self, df: pd.DataFrame) -> float:
        """Deflated Sharpe of non-overlapping Top-K returns after turnover costs."""
        stride = max(1, int(self.config.get("cv_rebalance_stride", self.target_period)))
        cost_rate = max(0.0, float(self.config.get("cv_cost_rate", 0.0)))
        dates = pd.Index(df["date"].drop_duplicates()).sort_values()[::stride]
        previous: dict[object, float] = {}
        net_returns: list[float] = []
        for day in dates:
            group = df[df["date"] == day].nlargest(self.top_k, "y_pred")
            if group.empty:
                continue
            weight = 1.0 / len(group)
            current = {instrument: weight for instrument in group["instrument"]}
            turnover = sum(
                abs(current.get(index, 0.0) - previous.get(index, 0.0))
                for index in set(current) | set(previous)
            )
            net_returns.append(float(group["y_true"].mean()) - cost_rate * turnover)
            previous = current
        return self._deflated_sharpe_from_returns(pd.Series(net_returns, dtype=float))
    
    def _compute_deflated_sharpe(self, df: pd.DataFrame) -> float:
        """
        Compute the existing approximate DSR ranking score.

        Finite scores lie in [0, 1]; they are not calibrated confidence
        probabilities. See _deflated_sharpe_from_returns for the approximation
        and its small-sample fallbacks.
        """
        daily_diff = self._compute_long_short_daily_diff(df)
        if daily_diff is None or len(daily_diff) < 2:
            return float("-inf")
        
        return self._deflated_sharpe_from_returns(daily_diff)

    def _deflated_sharpe_from_returns(self, returns: pd.Series) -> float:
        """Return the existing approximate DSR ranking score, not a calibrated probability.

        For N=n_trials and T=n_obs, the reference threshold is zero for N<=1,
        otherwise norm.ppf(1 - 1/N) / sqrt(T). Thus N=2 also has zero threshold
        and no additional penalty over one trial. With s=mean/std (unannualized),
        the variance approximation is (1 + 0.5*s**2 - skew*s +
        (kurtosis - 3)*s**2/4) / T: the denominator is n_obs, not n_obs-1.
        Nonfinite variance or variance below 1e-8 is set to 1e-8, so short
        samples may saturate at 1; that is not 100% statistical confidence.

        Existing fallbacks remain: fewer than two returns or a nonfinite final
        score yields -inf; standard deviation below 1e-8 yields zero. This
        approximation and configuration are retained for compatibility. A
        paper-based redesign requires a separate versioned proposal; historical
        results are not recomputed or rewritten.
        """
        eps = 1e-8
        if len(returns) < 2:
            return float("-inf")
        ret_mean = returns.mean()
        ret_std = returns.std()
        if ret_std < eps:
            return 0.0
        
        # DSR's sampling-variance formula uses the per-observation Sharpe.
        # Annualising it here can make the variance negative on short,
        # skewed validation folds.
        sharpe_observed = ret_mean / ret_std
        
        n_obs = int(len(returns))
        if n_obs < 2:
            return float("-inf")
        
        skewness = float(skew(returns, bias=False)) if n_obs > 2 else 0.0
        kurt = float(kurtosis(returns, fisher=False, bias=False)) if n_obs > 3 else 3.0
        
        if self.n_trials <= 1:
            e_max_sharpe = 0.0
        else:
            e_max_sharpe = norm.ppf(1 - 1 / self.n_trials) * np.sqrt(1.0 / n_obs)
        
        var_sharpe = (
            1
            + 0.5 * sharpe_observed ** 2
            - skewness * sharpe_observed
            + (kurt - 3) / 4 * sharpe_observed ** 2
        ) / n_obs
        
        if not np.isfinite(var_sharpe) or var_sharpe < eps:
            var_sharpe = eps
        
        dsr = norm.cdf((sharpe_observed - e_max_sharpe) / np.sqrt(var_sharpe))
        return float(dsr) if np.isfinite(dsr) else float("-inf")
    
    def _compute_gt_score(self, df: pd.DataFrame) -> float:
        """
        Compute GT-Score composite metric.
        """
        daily_diff = self._compute_long_short_daily_diff(df)
        if daily_diff is None or len(daily_diff) < 2:
            return float("-inf")
        
        eps = 1e-8
        ret_mean = daily_diff.mean()
        ret_std = daily_diff.std()
        n_obs = int(len(daily_diff))
        
        ann_factor = self.annualization_factor
        sharpe = (ret_mean / (ret_std + eps)) * ann_factor
        
        t_stat = ret_mean / (ret_std / np.sqrt(n_obs) + eps)
        t_component = min(t_stat / 2.0, 1.0)
        
        consistency = float((daily_diff > 0).mean())
        downside = daily_diff[daily_diff < 0]
        if len(downside) > 1:
            downside_std = downside.std()
            if downside_std < eps:
                sortino = sharpe
            else:
                sortino = (ret_mean / downside_std) * ann_factor
        else:
            sortino = sharpe
        
        gt_score = 0.3 * sharpe + 0.3 * t_component + 0.2 * consistency + 0.2 * sortino
        return float(gt_score)


def regression_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    """Skip singleton folds. Constant targets score one only for a perfect fit."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim != 1 or y_pred.ndim != 1 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length")
    if len(y_true) < 2 or not np.isfinite(y_pred).all() or not np.isfinite(y_true).all():
        return float("nan")

    if sample_weight is None:
        if np.all(y_true == y_true[0]):
            return float(np.array_equal(y_true, y_pred))
        # Scale before squaring so very small, varying targets retain their variance.
        scale = np.max(np.abs(y_true))
        truth = y_true / scale
        residual = truth - y_pred / scale
        return float(1 - np.sum(residual ** 2) / np.sum((truth - truth.mean()) ** 2))

    w = np.asarray(sample_weight)
    if (
        w.ndim != 1
        or len(w) != len(y_true)
        or w.dtype.kind not in "biuf"
        or not np.isfinite(w).all()
        or (w < 0).any()
    ):
        raise ValueError("sample_weight must be a finite nonnegative 1D array matching y_true")
    w = w.astype(np.float64, copy=False)
    pos = w > 0
    if not pos.any():
        return float("nan")
    y_true_pos = y_true[pos]
    y_pred_pos = y_pred[pos]
    if np.all(y_true_pos == y_true_pos[0]):
        return float(np.array_equal(y_true_pos, y_pred_pos))

    scale = np.max(np.abs(y_true_pos))
    truth = y_true_pos / scale
    residual = truth - y_pred_pos / scale
    w_norm = w[pos] / np.sum(w[pos])
    mean = float(np.sum(w_norm * truth))
    ss_tot = float(np.sum(w_norm * (truth - mean) ** 2))
    if ss_tot == 0.0:
        return float(np.sum(w_norm * residual ** 2) == 0.0)
    return float(1.0 - np.sum(w_norm * residual ** 2) / ss_tot)
