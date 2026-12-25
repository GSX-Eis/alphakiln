from dataclasses import asdict

import pandas as pd
import numpy as np
import re
from typing import Dict
import logging
from numbers import Real
from backtest_and_analysis.evaluation import EvaluationEngine, evaluate_interval_usability
from backtest_and_analysis.evaluation.cross_section import (
    _adaptive_usability_inputs,
    _resolved_usability_horizon,
)
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from utils.market_db.guards import require_single_market_db


def _demean_float32_by_date(source: pd.Series) -> pd.Series:
    """Match the legacy float32 reduction in the original order and day width."""
    codes = source.index.codes[0]
    order = np.argsort(codes, kind="stable")
    _, widths = np.unique(codes[order], return_counts=True)
    starts = np.cumsum(widths) - widths
    values = source.to_numpy()
    excess = np.empty_like(values)
    for width in np.unique(widths):
        positions = order[starts[widths == width, None] + np.arange(width)]
        day = values[positions]
        missing = np.isnan(day)
        # Zero-fill as pandas nanmean does, retaining NumPy's width-dependent summation.
        sums = np.where(missing, np.float32(0), day).sum(axis=1)
        with np.errstate(invalid="ignore"):
            centers = sums / (~missing).sum(axis=1, dtype=np.float32)
            excess[positions] = day - centers[:, None]
    return pd.Series(excess, index=source.index)


class InsufficientCrossSectionAssets(ValueError):
    code = "insufficient_cross_section_assets"

    def __init__(self) -> None:
        super().__init__(
            "Daily cross-sectional analysis requires at least 2 assets. "
            "Provide prices for multiple assets, or supply Bar data to "
            "alphakiln time-series-analysis --analysis-mode time_series for one instrument."
        )


class MaxLossExceededError(ValueError):
    """Too few input observations survived alignment, labels and quantiles."""


class _EmptyAlignmentError(ValueError):
    """No overlapping observations survived date or return alignment."""


class AlphalensRunner:
    """Optional legacy adapter shaping daily evaluation into the historical Alphalens-style dictionary."""

    IS_LEGACY_FORMAT_ADAPTER: bool = True
    
    def __init__(
        self,
        n_quantiles: int = 5,
        periods: tuple = (1, 5, 10),
        execution_lag: int = 1,
        *,
        _force_raw_quantiles: bool = False,
        slot=None,
    ):
        """Initialize the daily Alphalens-compatible evaluation adapter.

        Args:
            n_quantiles: Number of quantile buckets.
            periods: Forward return horizons in trading sessions, default (1, 5, 10).
            execution_lag: Execution lag in trading sessions, default 1.
            slot: Optional MarketSlot used to compute roll-safe forward returns.
        """
        self.n_quantiles = n_quantiles
        self.periods = periods
        self.execution_lag = execution_lag
        self._force_raw_quantiles = _force_raw_quantiles
        self.slot = slot
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def run(self, factor_df: pd.DataFrame, pricing: pd.Series, forward_returns: pd.DataFrame = None, max_loss: float = 0.35) -> Dict[str, pd.DataFrame]:
        """Run daily cross-sectional Alphalens-style evaluation.

        Args:
            factor_df: Wide factor DataFrame (date index, asset columns).
            pricing: Price Series with MultiIndex (asset, date) or (date, asset).
            forward_returns: Optional precomputed forward returns DataFrame.
            max_loss: Maximum tolerated fraction of finite input observations lost
                during alignment, labeling, or quantiling (0.0-1.0, default 0.35).

        Returns:
            Dictionary containing ``ic``, ``ir``, ``quantile_returns``, and ``std_err``.

        Raises:
            MaxLossExceededError: Retained fraction falls below ``1 - max_loss``.
        """
        if (isinstance(max_loss, bool) or not isinstance(max_loss, Real)
                or not np.isfinite(max_loss) or not 0 <= max_loss <= 1):
            raise ValueError('max_loss must be a finite number between 0 and 1')

        # Invalid inputs must not be turned into successful empty analysis.
        from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
        ForwardReturnsCalculator._validate_horizons(self.periods, self.execution_lag)
        if (isinstance(self.n_quantiles, (bool, np.bool_))
                or not isinstance(self.n_quantiles, (int, np.integer)) or self.n_quantiles <= 0):
            raise ValueError('n_quantiles must be a positive integer')
        if not isinstance(factor_df, pd.DataFrame):
            raise TypeError('factor_df must be a DataFrame')
        if not isinstance(pricing, pd.Series):
            raise TypeError('pricing must be a Series')
        if forward_returns is not None and not isinstance(forward_returns, pd.DataFrame):
            raise TypeError('forward_returns must be a DataFrame')
        require_single_market_db(factor_df, pricing, forward_returns)
        if not factor_df.empty:
            if isinstance(factor_df.index, pd.MultiIndex):
                raise ValueError('factor_df must have a one-dimensional date index')
            pd.to_datetime(factor_df.index, errors='raise')
            factor_df.to_numpy(dtype=float, na_value=np.nan)
        if not pricing.empty and (not isinstance(pricing.index, pd.MultiIndex)
                                  or pricing.index.nlevels != 2):
            raise ValueError('pricing must have a two-level asset/date index')
        if forward_returns is not None and not forward_returns.empty:
            if (not isinstance(forward_returns.index, pd.MultiIndex)
                    or forward_returns.index.nlevels != 2):
                raise ValueError('forward_returns must have a two-level date/asset index')
            forward_returns.to_numpy(dtype=float, na_value=np.nan)

        input_count = retained_count = 0

        def check_loss():
            loss = (input_count - retained_count) / input_count if input_count else 0.0
            if loss > max_loss:
                raise MaxLossExceededError(
                    f'max_loss exceeded: loss={loss:.6g}, max_loss={max_loss:.6g}, '
                    f'retained={retained_count}/{input_count}'
                )

        def minimal_results():
            check_loss()
            return self._create_minimal_results()

        # Resolve the calendar before the analysis fallback handlers. A missing
        # calendar must not be disguised as a successful empty analysis.
        if forward_returns is None and not pricing.empty:
            from utils.trading_calendar import load_trading_calendar
            calendar = pricing.attrs.get('trading_calendar')
            if calendar is None and self.slot is not None:
                calendar = getattr(self.slot, 'calendar', None)
            if calendar is None:
                calendar = load_trading_calendar()
            pricing = pricing.copy()
            pricing.attrs['trading_calendar'] = calendar
            date_level = 'date' if 'date' in pricing.index.names else -1
            dates = pd.to_datetime(pricing.index.get_level_values(date_level))
            calendar.validate_coverage(dates.min(), dates.max())
        if not factor_df.empty and len(factor_df.columns.unique()) < 2:
            raise InsufficientCrossSectionAssets()

        input_count = int(np.isfinite(factor_df.to_numpy(dtype=float, na_value=np.nan)).sum())
        if factor_df.empty:
            self.logger.warning("Factor data is empty; returning minimal results")
            return minimal_results()

        self.logger.info("Original factor_df shape: %s", factor_df.shape)
        non_null_count = factor_df.count().sum()
        total_count = factor_df.size
        data_coverage = non_null_count / total_count if total_count > 0 else 0
        self.logger.info("Factor data coverage: %.2f%% (%d/%d)", data_coverage * 100, non_null_count, total_count)

        if data_coverage < 0.05:
            self.logger.warning(
                "Factor data coverage too low (%.2f%%); returning minimal results",
                data_coverage * 100,
            )
            return minimal_results()

        if pricing.empty:
            self.logger.warning("Pricing data is empty; returning minimal results")
            return minimal_results()

        if not isinstance(factor_df.index, pd.DatetimeIndex):
            factor_df = factor_df.copy()
            factor_df.index = pd.to_datetime(factor_df.index)
            self.logger.info("Converted factor index to DatetimeIndex")

        if not isinstance(pricing.index, pd.MultiIndex):
            raise ValueError("pricing must have a two-level asset/date index")

        level_0_sample = pricing.index.get_level_values(0)[0]
        level_1_sample = pricing.index.get_level_values(1)[0]

        level_0_is_date = False
        level_1_is_date = False
        if level_0_sample is not None:
            try:
                pd.to_datetime(level_0_sample)
                level_0_is_date = True
            except (TypeError, ValueError):
                pass
        if level_1_sample is not None:
            try:
                pd.to_datetime(level_1_sample)
                level_1_is_date = True
            except (TypeError, ValueError):
                pass

        self.logger.info(
            "MultiIndex analysis: level_0_is_date=%s, level_1_is_date=%s",
            level_0_is_date,
            level_1_is_date,
        )
        self.logger.info("Level 0 sample: %s, Level 1 sample: %s", level_0_sample, level_1_sample)

        if level_0_is_date and not level_1_is_date:
            self.logger.info("Detected (date, asset) MultiIndex format")
            prices_df = pricing.unstack(level=1)
        elif not level_0_is_date and level_1_is_date:
            self.logger.info("Detected (asset, date) MultiIndex format")
            assets = pricing.index.get_level_values(0).unique()
            price_dict = {}
            for asset in assets:
                asset_prices = pricing.loc[asset].copy()
                if not isinstance(asset_prices.index, pd.DatetimeIndex):
                    try:
                        asset_prices.index = pd.to_datetime(asset_prices.index)
                        self.logger.debug("Converted %s price index to DatetimeIndex", asset)
                    except (TypeError, ValueError) as exc:
                        self.logger.warning("Could not convert %s price index to datetime: %s", asset, exc)
                        continue
                price_dict[asset] = asset_prices
            if not price_dict:
                self.logger.error("No valid price data could be processed")
                return minimal_results()
            prices_df = pd.DataFrame(price_dict)
        else:
            self.logger.warning("Ambiguous MultiIndex structure; falling back to (asset, date) layout")
            assets = pricing.index.get_level_values(0).unique()
            price_dict = {asset: pricing.loc[asset] for asset in assets}
            if not price_dict:
                raise ValueError("Unable to reshape pricing MultiIndex into wide price DataFrame")
            prices_df = pd.DataFrame(price_dict)

        self.logger.info("Converted pricing to DataFrame with shape: %s", prices_df.shape)
        self._validate_data(factor_df, prices_df)

        try:
            factor_df_fixed, prices_df_fixed = self._fix_business_day_alignment(factor_df, prices_df)
        except _EmptyAlignmentError as exc:
            self.logger.warning("Business day alignment produced no overlap: %s", exc)
            return minimal_results()

        factor_series = factor_df_fixed.stack().dropna()
        factor_series.index.names = ['date', 'asset']
        self.logger.info("Factor data after cleaning: %d points", len(factor_series))

        if len(factor_series) < 50:
            self.logger.warning("Insufficient data points (%d) for proper analysis", len(factor_series))
            return minimal_results()

        self.logger.info("Preparing daily factor and forward returns...")
        if hasattr(factor_series.index.get_level_values(0), 'tz') and factor_series.index.get_level_values(0).tz is not None:
            factor_series.index = factor_series.index.set_levels(
                factor_series.index.levels[0].tz_localize(None), level=0
            )
            self.logger.info("Removed timezone from factor series")

        if hasattr(prices_df_fixed.index, 'tz') and prices_df_fixed.index.tz is not None:
            prices_df_fixed.index = prices_df_fixed.index.tz_localize(None)
            self.logger.info("Removed timezone from price DataFrame")

        resolved_calendar = pricing.attrs.get('trading_calendar')
        if resolved_calendar is None and self.slot is not None:
            resolved_calendar = getattr(self.slot, 'calendar', None)

        if forward_returns is None:
            from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator

            pricing_series = prices_df_fixed.stack().dropna()
            pricing_series.index.names = ['date', 'asset']
            pricing_series.attrs = pricing.attrs.copy()
            forward_returns = ForwardReturnsCalculator(
                trading_calendar=resolved_calendar,
                slot=self.slot,
            ).calculate_forward_returns(
                pricing_series,
                periods=self.periods,
                execution_lag=self.execution_lag,
            )

        # Normalize percent-denominated labels (e.g. futures OPEN_TO_CLOSE) to decimals once.
        forward_returns = self._normalize_forward_returns_unit(forward_returns, pricing)

        self.logger.info("Aligning factor observations with precomputed forward returns...")
        try:
            clean_factor = self._prepare_factor_data_with_precomputed_returns(
                factor_series, forward_returns
            )
        except _EmptyAlignmentError as exc:
            self.logger.warning("Forward return alignment produced no overlap: %s", exc)
            return minimal_results()

        requested = [
            col for col in clean_factor.columns
            if col in self.periods or col in {f'{p}D' for p in self.periods}
        ]
        retained_count = int((
            np.isfinite(clean_factor['factor'].to_numpy(dtype=float, na_value=np.nan))
            & np.isfinite(clean_factor['factor_quantile'].to_numpy(dtype=float, na_value=np.nan))
            & np.isfinite(clean_factor[requested].to_numpy(dtype=float, na_value=np.nan)).any(axis=1)
        ).sum())
        check_loss()
        if clean_factor.empty:
            self.logger.warning("No nonconstant cross-sections with valid forward returns")
            return minimal_results()
        return self._process_alphalens_results(
            clean_factor, trading_calendar=resolved_calendar
        )
    
    def _normalize_forward_returns_unit(self, forward_returns, pricing):
        """Normalize declared return units at the daily Alphalens boundary (percent -> decimal once)."""
        unit = forward_returns.attrs.get("return_unit")
        if unit is None:
            profile = (
                getattr(getattr(self.slot, "microstructure", None), "execution_profile", None)
                if self.slot is not None
                else (pricing.attrs.get("execution_profile") if isinstance(pricing, (pd.Series, pd.DataFrame)) else None)
            )
            unit = getattr(profile, "return_unit", None) or getattr(profile, "unit", None)
        if unit != "percent":
            return forward_returns
        scaled = forward_returns.copy()
        num_cols = [c for c in scaled.columns if pd.api.types.is_numeric_dtype(scaled[c])]
        if num_cols:
            scaled[num_cols] = scaled[num_cols] / 100.0
        scaled.attrs = {**forward_returns.attrs, "return_unit": "decimal"}
        return scaled

    def _create_minimal_results(self):
        """Create a minimal NaN result structure covering all requested periods."""
        period_labels = [f'{p}D' for p in self.periods]
        ic_df = pd.DataFrame({period: [np.nan] for period in period_labels})
        ir_df = pd.DataFrame({'ir': [np.nan] * len(period_labels)}, index=period_labels)
        ir_df.index.name = 'period'
        
        return {
            'ic': ic_df,
            'ir': ir_df,
            'quantile_returns': pd.DataFrame(),
            'std_err': pd.DataFrame(),
        }
    
    def _break_factor_ties(self, factor_series: pd.Series, tie_threshold: float = 0.25) -> pd.Series:
        """Preserve raw values: jitter would manufacture ranks and change IC.

        Kept for callers of the former helper; quantiles now handle ties per date.
        """
        return factor_series

    def _fix_business_day_alignment(self, factor_df, pricing_df):
        """
        Align factor observations to real price dates without inventing sessions.
        
        Args:
            factor_df: Factor DataFrame with dates as index, stocks as columns
            pricing_df: Pricing DataFrame with dates as index, stocks as columns
            
        Returns:
            tuple: (fixed_factor_df, fixed_pricing_df) with proper business day frequency
        """
        self.logger.info("Fixing business day alignment for alphalens compatibility...")
        
        # Get the date ranges - FIXED: ensure proper datetime handling
        factor_dates = factor_df.index
        price_dates = pricing_df.index
        
        # Ensure all dates are datetime objects
        if not isinstance(factor_dates, pd.DatetimeIndex):
            try:
                factor_dates = pd.to_datetime(factor_dates)
            except (TypeError, ValueError) as exc:
                self.logger.error("Cannot convert factor dates to datetime: %s", exc)
                raise ValueError("Factor dates must be convertible to datetime") from exc
        
        if not isinstance(price_dates, pd.DatetimeIndex):
            try:
                price_dates = pd.to_datetime(price_dates)
            except (TypeError, ValueError) as exc:
                self.logger.error("Cannot convert price dates to datetime: %s", exc)
                raise ValueError("Price dates must be convertible to datetime") from exc
        
        factor_df = factor_df.copy()
        pricing_df = pricing_df.copy()
        factor_df.index = factor_dates
        pricing_df.index = price_dates
        factor_df = factor_df[~factor_df.index.duplicated(keep='last')].sort_index()
        pricing_df = pricing_df[~pricing_df.index.duplicated(keep='last')].sort_index()

        common_dates = factor_df.index.intersection(pricing_df.index)
        if len(common_dates) == 0:
            raise _EmptyAlignmentError("No overlapping dates after business day alignment")

        factor_final = factor_df.loc[common_dates].dropna(how='all')
        pricing_final = pricing_df.loc[pricing_df.index >= common_dates.min()]
        
        self.logger.info(f"Final factor data shape: {factor_final.shape}")
        self.logger.info(f"Final pricing data shape: {pricing_final.shape}")
        
        return factor_final, pricing_final

    def _validate_data(self, factor_df, prices_df):
        """
        Validate factor and pricing data
        
        Args:
            factor_df: Factor DataFrame
            prices_df: Pricing DataFrame
        """
        # Prepare factor data for validation
        factor_series = factor_df.stack()
        factor_dates = sorted(factor_series.index.get_level_values(0).unique())
        factor_stocks = sorted(factor_series.index.get_level_values(1).unique())
        price_dates = sorted(prices_df.index.unique())
        price_stocks = sorted(prices_df.columns)
        
        # Calculate overlap ratios
        common_dates = sorted(set(factor_dates) & set(price_dates))
        common_stocks = sorted(set(factor_stocks) & set(price_stocks))
        
        date_overlap_pct = len(common_dates)/len(factor_dates)*100
        stock_overlap_pct = len(common_stocks)/len(factor_stocks)*100
        
        self.logger.info(f"Date coverage: {date_overlap_pct:.1f}% ({len(common_dates)}/{len(factor_dates)})")
        self.logger.info(f"Stock coverage: {stock_overlap_pct:.1f}% ({len(common_stocks)}/{len(factor_stocks)})")
        
        # Check future data sufficiency - FIXED: ensure both dates are datetime objects
        max_forward_period = 10
        
        # Convert all dates to datetime objects for comparison
        try:
            factor_dates_dt = [pd.to_datetime(d) for d in factor_dates if not pd.isna(d)]
            last_factor_date = max(factor_dates_dt) if factor_dates_dt else None
        except (TypeError, ValueError) as exc:
            self.logger.warning("Error converting factor dates: %s", exc)
            last_factor_date = None
        
        price_dates_dt = []
        for d in price_dates:
            if pd.isna(d):
                continue
            try:
                price_dates_dt.append(pd.to_datetime(d))
            except (TypeError, ValueError) as exc:
                self.logger.debug("Could not convert price date %s: %s", d, exc)
                continue
        
        # Calculate future dates only if we have valid dates
        if last_factor_date is not None and price_dates_dt:
            future_dates = [d for d in price_dates_dt if d > last_factor_date]
        else:
            future_dates = []
        future_sufficient = len(future_dates) >= max_forward_period
        
        self.logger.info(f"Future data: {len(future_dates)} days available (sufficient: {future_sufficient})")
        
        # Check data completeness across the overlapping price panel.
        prices = prices_df.loc[common_dates, common_stocks]
        total_points = prices.size
        if total_points:
            missing_data_count = (prices.isna() | prices.eq(0)).to_numpy().sum()
            missing_pct = missing_data_count / total_points * 100
            self.logger.info(f"Price data missing rate: {missing_pct:.1f}% ({missing_data_count}/{total_points})")

        # Log data info
        self.logger.info(f"Factor index type: {type(factor_series.index)}")
        self.logger.info(f"Price index type: {type(prices_df.index)}")
        self.logger.info(f"Factor date range: {factor_series.index.get_level_values(0).min()} to {factor_series.index.get_level_values(0).max()}")
        self.logger.info(f"Price date range: {prices_df.index.min()} to {prices_df.index.max()}")

    def _process_alphalens_results(self, factor_data, *, trading_calendar=None):
        """Process aligned factor data and compute Alphalens-compatible metrics.

        Args:
            factor_data: Aligned factor, quantile, and forward-return DataFrame.
            trading_calendar: Verified snapshot used by downstream monthly HAC tests.

        Returns:
            Dictionary of analysis DataFrames.
        """
        is_real_alphalens = (
            isinstance(factor_data, pd.DataFrame) and
            'factor' in factor_data.columns and
            'factor_quantile' in factor_data.columns and
            any(str(col).endswith('D') or isinstance(col, int) for col in factor_data.columns if col not in ['factor', 'factor_quantile'])
        )

        if not is_real_alphalens:
            self.logger.warning("Unknown factor_data format; returning minimal results")
            return self._create_minimal_results()

        self.logger.info("Processing full Alphalens results")
        values = factor_data.drop(columns="factor_quantile")
        panel = EvaluationPanel.from_long(pd.DataFrame(
            values.to_numpy(dtype=float, na_value=np.nan),
            index=values.index, columns=values.columns,
        ))
        buckets = factor_data["factor_quantile"].unstack().reindex(
            index=panel.datetimes, columns=panel.assets,
        ).fillna(0).to_numpy(dtype=np.intp)
        names = {h: f"{h}D" if isinstance(h, int) else str(h) for h in panel.returns}
        periods = [h for h in panel.returns
                   if re.fullmatch(r"(?:\d+(?:[Dhms]|ms|us|ns]))+", names[h], re.IGNORECASE)]
        # Legacy pandas produced object standard-deviation arrays for
        # nullable Float32, selecting the raw quantile table.
        raw_quantiles = self._force_raw_quantiles or any(
            isinstance(factor_data[h].dtype, pd.Float32Dtype) for h in periods
        )
        statistics = EvaluationEngine("cross_sectional").evaluate(
            panel, n_quantiles=max(2, self.n_quantiles, buckets.max(initial=0)),
            bucket_labels=buckets, _legacy_ic_rounding=True,
            return_mode="raw" if raw_quantiles else "cross_section_excess",
            bucket_standard_errors=not raw_quantiles,
        ).splits["full"].statistics
        ic_data = pd.DataFrame(
            {names[h]: result.ic.values for h, result in statistics.horizons.items()},
            index=panel.datetimes,
        )
        hac_inference = {}
        for h, result in statistics.horizons.items():
            hac, sizes = _adaptive_usability_inputs(
                result, h, "daily", datetimes=panel.datetimes, trading_calendar=trading_calendar,
            )
            hac_inference[names[h]] = asdict(evaluate_interval_usability(
                hac,
                point_estimate=result.ic_summary.mean,
                point_reason=None if np.isfinite(result.ic_summary.mean) else result.ic_summary.reason,
                horizon=_resolved_usability_horizon(h, "daily"),
                cross_section_sizes=sizes,
                ic_method="spearman",
            ))
        ic_data.attrs["hac_inference"] = hac_inference
        # Use the historical pandas variance and single-IC convention for the dictionary.
        ir_by_period = {}
        for name, series_values in ic_data.items():
            observed = series_values.dropna()
            deviation = observed.std()
            ir_by_period[name] = (observed.mean() if len(observed) == 1 else
                                  observed.mean() / deviation if deviation > 0 else np.nan)
        ir_df = pd.Series(ir_by_period, name="ir").rename_axis("period").to_frame()

        if raw_quantiles:
            # Keep occupied buckets even when a particular horizon lacks labels.
            occupied = sorted(factor_data["factor_quantile"].unique())
            periods = [h for h in panel.returns if str(h).endswith("D") or isinstance(h, int)]
            mean_return_by_q = pd.concat({
                names[h]: pd.DataFrame(
                    statistics.horizons[h].bucket_returns[:, np.asarray(occupied) - 1],
                    index=panel.datetimes, columns=occupied,
                ) for h in periods
            }, axis=1)
            mean_return_by_q.columns.names = ["period", "quantile"]
            std_err = pd.DataFrame()
        else:
            # Match the (bucket, date) layout, including buckets where
            # every label for a given horizon is missing.
            present = np.zeros((len(panel.datetimes), statistics.turnover.shape[1] + 1), dtype=bool)
            rows, cols = np.nonzero(buckets)
            present[rows, buckets[rows, cols]] = True
            bucket, date = np.nonzero(present.T)
            index = pd.MultiIndex.from_arrays(
                [bucket, panel.datetimes.take(date)], names=["factor_quantile", "date"],
            )
            mean_return_by_q = pd.DataFrame({
                names[h]: statistics.horizons[h].bucket_returns[date, bucket - 1]
                for h in periods
            }, index=index)
            std_err = pd.DataFrame({
                names[h]: statistics.horizons[h].bucket_standard_errors[date, bucket - 1]
                for h in periods
            }, index=index)

            # The legacy adapter rounded demeaning, bucket means, and bucket
            # standard deviations in the input's single precision.
            for h in periods:
                if factor_data[h].dtype != np.dtype("float32"):
                    continue
                source = factor_data[h]
                excess = _demean_float32_by_date(source)
                moments = excess.groupby([factor_data["factor_quantile"],
                                          source.index.get_level_values(0)]).agg(["mean", "std", "count"])
                mean_return_by_q[names[h]] = moments["mean"].astype(float)
                std_err[names[h]] = moments["std"].astype(float) / np.sqrt(moments["count"])

        if trading_calendar is not None:
            from utils.session_calendar import SessionCalendar, TradingCalendar

            if not isinstance(trading_calendar, TradingCalendar) and isinstance(trading_calendar, SessionCalendar):
                trading_calendar = TradingCalendar(
                    trading_calendar.sessions(),
                    trading_calendar.start,
                    trading_calendar.end,
                    calendar_id=trading_calendar.calendar_id,
                )
            ic_data.attrs['trading_calendar'] = trading_calendar
        return {
            'ic': ic_data,
            'ir': ir_df,
            'quantile_returns': mean_return_by_q,
            'std_err': std_err,
        }

    def _prepare_factor_data_with_precomputed_returns(self, factor_series: pd.Series, forward_returns: pd.DataFrame) -> pd.DataFrame:
        """Align factor observations with precomputed forward returns and assign per-date quantiles.

        Args:
            factor_series: Factor Series with MultiIndex (date, asset).
            forward_returns: Forward return DataFrame with MultiIndex (date, asset).

        Returns:
            Merged DataFrame containing factor values, forward returns, and ``factor_quantile``.
        """
        self.logger.info("Preparing factor data with precomputed forward returns...")

        if not isinstance(factor_series.index, pd.MultiIndex):
            raise ValueError("factor_series must have a MultiIndex (date, asset)")

        if not isinstance(forward_returns.index, pd.MultiIndex):
            raise ValueError("forward_returns must have a MultiIndex (date, asset)")

        factor_numeric = factor_series.to_numpy(dtype=float, na_value=np.nan)
        valid_factor = factor_series.loc[np.isfinite(factor_numeric)]

        common_index = valid_factor.index.intersection(forward_returns.index)
        self.logger.info(
            "Factor points: %d, forward return points: %d, aligned overlap: %d",
            len(factor_series),
            len(forward_returns),
            len(common_index),
        )

        if len(common_index) == 0:
            raise _EmptyAlignmentError("No overlapping date-asset points between factor and forward returns")

        # Fix per-date quantiles on the full signal-time cross-section before
        # aligning with forward returns so future return availability never alters bins.
        # Equal values stay together. Collapsed edges produce fewer bins;
        # constant cross-sections have no quantile or valid IC and are skipped.
        # Never pool dates: future observations must not change historical bins.
        signal_quantiles = valid_factor.groupby(level=0).transform(
            lambda values: (
                pd.qcut(values, q=self.n_quantiles, labels=False, duplicates='drop') + 1
                if values.nunique() > 1
                else np.nan
            )
        )

        aligned_factor = valid_factor.loc[common_index]
        aligned_quantiles = signal_quantiles.loc[common_index]
        aligned_returns = forward_returns.loc[common_index]

        result_data = {'factor': aligned_factor}
        for col in aligned_returns.columns:
            result_data[col] = aligned_returns[col]
        result_data['factor_quantile'] = aligned_quantiles

        clean_factor = pd.DataFrame(result_data)

        # Keep rows valid for any requested horizon; each IC column is
        # evaluated pairwise, so a missing 60D return must not erase 20D.
        return_columns = list(aligned_returns.columns)
        clean_factor = clean_factor.dropna(subset=['factor', 'factor_quantile'])
        clean_factor['factor_quantile'] = clean_factor['factor_quantile'].astype(int)
        clean_factor = clean_factor.dropna(subset=return_columns, how='all')

        self.logger.info("Prepared factor data shape: %s", clean_factor.shape)
        self.logger.info(
            "Forward return periods: %s",
            [col for col in clean_factor.columns if str(col).endswith('D')],
        )

        return clean_factor
