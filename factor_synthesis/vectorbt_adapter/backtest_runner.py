"""
VectorBT Backtest Runner

Core class for running portfolio backtests using VectorBT's from_orders method
with targetpercent for Top-K equal-weight rebalancing.
"""

import json
import logging
import os
import hashlib
from utils.output_paths import open_diagnostic
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from utils.execution_schedule import (
    ExecutionScheduler,
    resolve_runner_execution,
    resolve_slot_backtest_profile,
)
from utils.market_factor import MarketFactorValueStore
from utils.slots.contracts import ExecutionProfile, MarketSlot
from utils.time_axis import Frequency

from ..portfolio_plugins import get_position_plugin, get_strategy_plugin
from ..core.pool_manager import market_bar_grid

from .utils import (
    compute_rebalance_dates,
    format_rebalance_date,
    parse_output_format,
    parse_rebalance_freq,
    parse_score_source,
    weekly_bar_rebalance_dates,
)
from ..core.calendar_skip import (
    SkipRules,
    describe_skip_rules,
    parse_skip_rules,
    skip_mask,
)
from .factor_loader import (
    FactorLoader,
)
from utils.strategy_kernel import selection_count
from .alignment_data_writer import AlignmentDataWriter
from .futures_execution import (
    FuturesExecutionConfig, FuturesExecutionError, execute_portfolio_simulation, parse_futures_execution_config, validate_nominal_execution_mode,
)
from .portfolio_policy import SharedPortfolioPolicy
from .quality_filter import QualityFilterError, apply_pit_quality_filter
from .equity_runner.artifacts import (
    _resolve_orders_frame,
    compute_turnover_metrics,
    extract_results,
    format_results as format_backtest_results,
    write_futures_target_positions_artifact,
    write_portfolio_audit_artifacts,
    write_return_series_artifact_body,
)
from .equity_runner.optimizer import (
    mvo_exposure_constraints,
    mvo_weights,
    parse_mvo_config,
    shrunk_covariance,
)
from .equity_runner.risk_overlay import (
    compute_exposure_by_date,
    crisis_guard_vote_series,
    load_external_regime_signal,
    overlay_active,
    overlay_summary,
    parse_crisis_guard_config,
    parse_overlay_config,
    risk_overlay_active,
    trailing_volatility,
)
from utils.strategy_kernel import DEFAULT_TS_MAX_STALENESS
from .equity_runner.target_weights import (
    apply_max_weight_cap,
    apply_score_decay,
    blend_partial_rebalance,
    compute_lgb_prediction,
    compute_overlay_weights,
    compute_synthesis_score,
    compute_target_weights,
    get_model_for_date,
    get_synthesis_score,
    is_lightgbm_bundle,
    load_bundle,
    load_lgb_booster_for_date,
    load_ts_history_panel,
    log_rebalance_debug,
    panels_to_ts_history_frame,
    parent_baseline_scores_for_model,
    preprocess_lgb_series,
    required_ts_window,
    resolve_ts_earliest_start,
    resolve_ts_lookback_start,
    select_with_overlays,
)
from .slot_provider import (
    SlotDataProvider,
    apply_magnitude_caps,
    has_finite_positive_prices,
    sanitize_execution_prices,
)
from .universe_filter import UniverseFilterPlugin


class VectorBTBacktestRunner:
    """
    VectorBT 回测运行器 - Top-K 等权重组合回测

    Uses Portfolio.from_orders() with size_type='targetpercent' for
    high-performance vectorized backtesting.

    Key Features:
    - Dynamic stock pool filtering per rebalance date
    - Top-K stock selection based on factor values
    - Equal-weight allocation (1/K per stock)
    - Skip months logic (zero weights = clear positions)
    - Transaction cost modeling
    """

    def __init__(
        self,
        config: dict,
        logger: Optional[logging.Logger] = None,
        bundle_path: Optional[str] = None,
        factor_db_path: Optional[str] = None,
        factor_db_conn: Optional[Any] = None,
        price_db_path: Optional[str] = None,
        price_db_conn: Optional[Any] = None,
        save_alignment_data: bool = False,
        alignment_output_dir: Optional[str] = None,
        experiment_name: Optional[str] = None,
        alignment_output_format: str = "parquet",
        return_series_output_dir: Optional[str] = None,
        return_series_trial_id: Optional[str] = None,
        return_series_metadata: Optional[Dict[str, Any]] = None,
        diagnostics_output_dir: Optional[str] = None,
        portfolio_audit_enabled: Optional[bool] = None,
        factor_load_cache: Optional[Dict[tuple, pd.DataFrame]] = None,
        synthesis_score_cache: Optional[
            Dict[
                tuple, Tuple[pd.Series, Optional[pd.DataFrame], Optional[pd.DataFrame]]
            ]
        ] = None,
        tradeability_cache: Optional[
            Dict[tuple[str, tuple[str, ...]], List[str]]
        ] = None,
        slot: Optional[MarketSlot] = None,
        frequency: str = "1d",
        factor_values_store: Optional[Union[str, Path, MarketFactorValueStore]] = None,
        factor_identities: Optional[Mapping[str, str]] = None,
        universe_filter_plugin: Optional[UniverseFilterPlugin] = None,
        preloaded_factor_cache: Optional[Any] = None,
        emit_target_positions: bool = False,
        pit_replay_panel: Optional[pd.DataFrame] = None,
    ):
        """
        Initialize backtest runner.

        Args:
            config: Configuration dict with keys:
                - top_k_strategy: {top_k, cost_rate, slippage, holding_period,
                  strict_max_actual_holdings}
                - calendar_filters: {skip_months}
            logger: Optional logger instance
            bundle_path: Path to Lasso model bundle JSON file (cloud-aligned pipeline)
            factor_db_path: Path to DuckDB factor database
            factor_db_conn: Existing DuckDB connection (preferred over path to avoid conflicts)
            price_db_path: Path to DuckDB price database (for T-1 trading day lookup)
            price_db_conn: Existing price database connection
            factor_load_cache: Optional dict shared across a multi-trial sweep to
                memoise raw factor DB reads. The per-date composite score depends
                only on (date, stock pool, bundle) and is identical across trials
                that differ solely in selection parameters (e.g. top_pct), so the
                underlying ``FactorLoader.load_factors`` reads can be reused. When
                None (default) caching is disabled and behaviour is unchanged.
            synthesis_score_cache: Optional dict shared by net/gross or top_pct
                trials to reuse exact per-date bundle scores and diagnostics.
        """
        self.config = config
        self._pit_replay_panel = pit_replay_panel
        self.logger = logger or logging.getLogger(__name__)
        plan = config.get("rebalance_plan")
        if plan is not None:
            identity = (plan["version"], plan["input_digest"])
            if factor_load_cache is not None:
                factor_load_cache = factor_load_cache.setdefault(identity, {})
            if synthesis_score_cache is not None:
                synthesis_score_cache = synthesis_score_cache.setdefault(identity, {})
        # Shared (cross-trial) raw-factor read cache; passed to FactorLoader.
        self._factor_load_cache = factor_load_cache
        self._synthesis_score_cache = synthesis_score_cache
        self._tradeability_cache = tradeability_cache
        self._preloaded_factor_cache = preloaded_factor_cache
        parsed_freq = Frequency.parse(frequency)
        if not parsed_freq.is_valid or parsed_freq.canonical is None:
            raise ValueError(f"Invalid frequency: {frequency!r}")
        self.slot = slot
        self.frequency = parsed_freq.canonical
        self.factor_values_store = factor_values_store
        self.factor_identities = dict(factor_identities or {})
        self.universe_filter_plugin = universe_filter_plugin
        self._slot_provider = SlotDataProvider(
            slot=slot,
            frequency=self.frequency,
            logger=logger or logging.getLogger(__name__),
            tradeability_cache=tradeability_cache,
            factor_values_store=factor_values_store,
            factor_identities=self.factor_identities,
        )

        # Top-K strategy config; priority: top_k > top_pct > default(DEFAULT_TOP_K).
        top_k_cfg = config.get("top_k_strategy", {})
        from utils.contracts.execution_result import resolve_candidate_selection

        _, self.top_pct, self.top_k = resolve_candidate_selection(
            top_pct=top_k_cfg.get("top_pct"), top_k=top_k_cfg.get("top_k")
        )

        self.buy_cost_rate, self.sell_cost_rate = self._slot_provider.resolve_cost_rates(top_k_cfg)
        self.cost_rate = self.buy_cost_rate
        self.slippage = self._slot_provider.resolve_slippage(top_k_cfg)
        self.all_equal_weight = bool(top_k_cfg.get("all_equal_weight", False))
        self.allow_short = (
            False
            if self.all_equal_weight
            else self._slot_provider.resolve_allow_short(top_k_cfg)
        )
        self.benchmark_instrument = self._slot_provider.resolve_benchmark_instrument(top_k_cfg)
        self._last_order_fees: Optional[pd.DataFrame] = None
        self._last_call_seq: Optional[np.ndarray] = None
        self._within_run_nominal_validated: bool = False
        self._within_run_call_seq_target_id: Optional[int] = None
        self.holding_period = top_k_cfg.get("holding_period", 5)
        self.entry_offset_bars = top_k_cfg.get("entry_offset_bars")
        self.nth_trading_day = top_k_cfg.get(
            "nth_trading_day", 3
        )  # Default: 3rd trading day
        self.enable_tday_filter = top_k_cfg.get(
            "enable_tday_filter", True
        )  # T-day limit filter
        self.pretrade_fixed_targets = bool(
            top_k_cfg.get("pretrade_fixed_targets", False)
        )
        self.score_source = parse_score_source(top_k_cfg.get("score_source", "bundle"))
        strategy_cfg = top_k_cfg.get("strategy_plugin") or {}
        if not isinstance(strategy_cfg, dict):
            raise ValueError("top_k_strategy.strategy_plugin must be an object")
        self.strategy_plugin_config = dict(strategy_cfg)
        self.strategy_plugin_id = str(strategy_cfg.get("plugin_id", "") or "")
        self._strategy_plugin = (
            get_strategy_plugin(self.strategy_plugin_id)
            if self.strategy_plugin_id
            else None
        )
        # When enabled, blocked exits continue to occupy selection slots.  New
        # entries may use only the slots left after executable sells complete,
        # so active positions can never be increased above effective_top_k.
        # Default False preserves the legacy target-top-k execution semantics.
        self.strict_max_actual_holdings = bool(
            top_k_cfg.get("strict_max_actual_holdings", False)
        )
        self.score_direction = float(top_k_cfg.get("score_direction", 1.0))
        score_decay = top_k_cfg.get("score_decay") or {}
        if not isinstance(score_decay, dict):
            raise ValueError("top_k_strategy.score_decay must be an object")
        enabled = score_decay.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("score_decay.enabled must be a boolean")
        self.score_decay_enabled = enabled
        self.score_decay_half_life_days = 7.0
        if self.score_decay_enabled:
            try:
                self.score_decay_half_life_days = float(
                    score_decay.get("half_life_days", 7.0)
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "score_decay.half_life_days must be finite and positive"
                ) from exc
            if (
                not np.isfinite(self.score_decay_half_life_days)
                or self.score_decay_half_life_days <= 0
            ):
                raise ValueError(
                    "score_decay.half_life_days must be finite and positive"
                )
        self._score_decay_state = pd.Series(dtype=float)
        self._score_decay_date: Optional[pd.Timestamp] = None
        self.init_cash = top_k_cfg.get(
            "init_cash", 100_000
        )  # [V4] Initial capital for simulation
        self.return_series_output_dir = (
            Path(return_series_output_dir).expanduser().resolve()
            if return_series_output_dir
            else None
        )
        self.return_series_trial_id = return_series_trial_id
        self.return_series_metadata = dict(return_series_metadata or {})
        self.diagnostics_output_dir = (
            Path(diagnostics_output_dir).expanduser().resolve()
            if diagnostics_output_dir
            else None
        )
        raw_cfg_audit = top_k_cfg.get("enable_portfolio_audit")
        audit_flag = (
            portfolio_audit_enabled
            if portfolio_audit_enabled is not None
            else (False if raw_cfg_audit is None else raw_cfg_audit)
        )
        if not isinstance(audit_flag, bool):
            raise ValueError("top_k_strategy.enable_portfolio_audit must be a boolean")
        self._portfolio_audit_requested = audit_flag
        self.portfolio_audit_enabled = False
        self.emit_target_positions = bool(emit_target_positions)
        self._cached_orders_frame: Optional[Tuple[Any, pd.DataFrame]] = None
        # Selection data quality is intentionally evaluated on every rebalance
        # before an order is simulated.  Defaults are observational so legacy
        # configs retain their behaviour; wind_micro enables the fail-closed
        # thresholds explicitly in its experiment template.
        selection_quality_cfg = top_k_cfg.get("selection_quality", {})
        self.selection_quality = (
            dict(selection_quality_cfg)
            if isinstance(selection_quality_cfg, dict)
            else {}
        )
        self.quality_filter = (
            dict(top_k_cfg.get("quality_filter", {}))
            if isinstance(top_k_cfg.get("quality_filter", {}), dict)
            else {}
        )
        self._quality_filter_diagnostics: Dict[str, Any] = {}
        self._selection_diagnostics: List[Dict[str, Any]] = []
        self._execution_diagnostics: Dict[str, Any] = {}
        self._futures_diagnostics: Dict[str, Any] = {}
        self._mvo_diagnostics: List[Dict[str, Any]] = []
        self.effective_entry_price_field: str = "close"
        self.effective_execution_profile: Optional[ExecutionProfile] = None
        self._execution_scheduler: Optional[ExecutionScheduler] = None
        self.futures_execution_config: FuturesExecutionConfig = parse_futures_execution_config(config)
        self.execution_mode: str = self.futures_execution_config.execution_mode

        # Calendar filters: whole months (1-12) and/or "MM-DD:MM-DD" windows
        cal_cfg = config.get("calendar_filters", {})
        self.skip_months: SkipRules = parse_skip_rules(cal_cfg.get("skip_months", []))

        # [PORTFOLIO OVERLAY] Turnover control / risk-aware weighting / endogenous tail-risk overlay.
        # All overlay features are OFF by default so the validated baseline path is untouched.
        self.overlay: Dict[str, Any] = self._parse_overlay_config(top_k_cfg)
        self.overlay["strategy_plugin_id"] = self.strategy_plugin_id or None
        external_regime = self.overlay["risk_overlay"]["external_regime"]
        if external_regime["enabled"]:
            get_position_plugin(external_regime["position_plugin_id"])
            if (
                not external_regime["signal_path"]
                or not external_regime["signal_sha256"]
            ):
                raise ValueError(
                    "external_regime requires signal_path and signal_sha256"
                )
            if not 0 <= external_regime["missing_exposure"] <= 1:
                raise ValueError("external_regime.missing_exposure must be in [0, 1]")
        self.overlay_active: bool = self._overlay_active(self.overlay)
        if self.overlay_active:
            self.logger.info(
                f"[Overlay] Portfolio overlay active: {self._overlay_summary(self.overlay)}"
            )

        # Bundle-based synthesis (cloud-aligned pipeline)
        self.bundle_path = bundle_path
        self._bundle_data: Optional[dict] = None
        self._bundle_models: Optional[List[dict]] = None
        self._parent_baseline_cache: Dict[Tuple[str, str], pd.Series] = {}

        # Factor database for loading raw factors
        self.factor_db_path = factor_db_path
        self.factor_db_conn = factor_db_conn
        self._factor_loader: Optional[FactorLoader] = None

        # Price database config (for T-1 trading day lookup)
        self.price_db_path = price_db_path
        self.price_db_conn = price_db_conn
        self._price_conn_owned = False  # Track if we created the connection

        if bundle_path and os.path.exists(bundle_path):
            self.logger.info(
                f"[VectorBT] Bundle-based synthesis enabled: {bundle_path}"
            )

        # Alignment data collection
        self.save_alignment_data = save_alignment_data
        self.alignment_output_dir = (
            alignment_output_dir or "outputs/synthesis/alignment"
        )
        self.experiment_name = experiment_name or "unnamed_experiment"
        self.alignment_output_format = parse_output_format(alignment_output_format)
        self._alignment_writer: Optional[AlignmentDataWriter] = None

        # Verbose alignment logging (default: OFF to reduce log noise)
        # Enable via config["logging"]["verbose_alignment"] = true
        logging_cfg = config.get("logging", {})
        self.verbose_alignment = logging_cfg.get("verbose_alignment", False)
        if self.diagnostics_output_dir is None and self.verbose_alignment:
            from utils.output_paths import execution_directory
            self.diagnostics_output_dir = execution_directory() / "diagnostics"
        self.portfolio_audit_enabled = bool(
            self._portfolio_audit_requested
            and self.diagnostics_output_dir
            and self.return_series_trial_id
        )


        if self.save_alignment_data:
            self._alignment_writer = AlignmentDataWriter(
                output_dir=self.alignment_output_dir,
                experiment_name=self.experiment_name,
                output_format=self.alignment_output_format,
                logger=self.logger,
            )
            self.logger.info(
                f"[VectorBT] Alignment data collection enabled -> {self.alignment_output_dir}/{self.experiment_name}"
            )

    def run_backtest(
        self,
        factor_df: pd.DataFrame,
        price_df: pd.DataFrame,
        open_df: Optional[pd.DataFrame] = None,
        factor_ratio_df: Optional[pd.DataFrame] = None,
        dynamic_pools: Optional[Dict[str, List[str]]] = None,
        rebalance_dates: Optional[List[datetime]] = None,
        rebalance_freq: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run vectorized portfolio backtest.

        JoinQuant Alignment:
        - Orders execute at OPEN price (next day after signal)
        - Portfolio valuation uses CLOSE price

        Args:
            factor_df: Wide DataFrame (Index=date, Columns=stocks) with factor values
            price_df: Wide DataFrame (Index=date, Columns=stocks) with close prices
            open_df: Wide DataFrame (Index=date, Columns=stocks) with open prices
                     If None, will use close prices for execution (less accurate)
            factor_ratio_df: Retained for compatibility and evidence hashing. Prices
                     are already PIT adjusted, so ratios must not alter shares again.
            dynamic_pools: Optional dict mapping date strings to stock lists
            rebalance_dates: Optional pre-computed rebalance dates
            rebalance_freq: Rebalancing frequency if dates not provided

        Returns:
            Dict with backtest metrics:
                - annual_return: Annualized return
                - sharpe_ratio: Sharpe ratio
                - max_drawdown: Maximum drawdown
                - total_return: Total return
                - trade_count: Number of trades
                - portfolio: VectorBT Portfolio object (for advanced analysis)
        """
        top = self.config.get("top_k_strategy", {})
        intraday = Frequency.parse(self.frequency).kind == "intraday"
        rebalance_freq = parse_rebalance_freq(
            top.get("rebalance_freq") if rebalance_freq is None else rebalance_freq,
            intraday=intraday,
        )
        unified_plan = top.get("rebalance_plan") == "unified"
        if unified_plan and rebalance_dates is None:
            raise ValueError("Unified rebalance plan requires explicit rebalance_dates from rolling synthesis")
        # Keep the runner importable without the extra and preserve backend import failures.
        try:
            import vectorbt  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name == "vectorbt":
                exc.add_note("Install VectorBT with python3 -m pip install 'alphakiln[backtest]'.")
            raise

        # Validate inputs
        if factor_df.empty or price_df.empty:
            self.logger.warning("Empty factor or price data")
            return {"error": "Empty input data"}

        # [JQ-ALIGNED V5] Align data using PRICE dates as master calendar
        # This ensures skip month dates are included for liquidation
        # Factor data may be missing for skip months (which is fine - we liquidate anyway)

        common_stocks = factor_df.columns.intersection(price_df.columns)
        if len(common_stocks) == 0:
            self.logger.warning("No common stocks between factor and price data")
            return {"error": "No stock overlap"}

        # Missing whole-market rows cannot become shorter holding periods.
        market_calendar = self._trading_calendar()
        view = getattr(getattr(self.slot, "bar_feed", None), "view", "ETH") or "ETH"
        if self.frequency == "1w" and rebalance_freq == "monthly" and view == "RTH":
            # Validate prices against the same weekly closes used for labels.
            grid = market_bar_grid(self.slot, self.frequency, price_df.index[0], price_df.index[-1])
            expected = pd.DatetimeIndex(grid.timestamp_utc).as_unit("ns")
        else:
            expected = self._slot_provider.align_price_index(price_df, market_calendar)
        if not pd.DatetimeIndex(price_df.index).as_unit("ns").equals(expected.as_unit("ns")):
            raise ValueError('Backtest prices must cover every market session in order; import missing dates')
        # DuckDB dates may be microseconds; VectorBT requires identical index metadata.
        price_df = price_df.set_axis(expected, axis=0)
        all_price_dates = expected
        factor_dates = pd.DatetimeIndex(factor_df.index)
        if factor_dates.hasnans or factor_dates.has_duplicates:
            raise ValueError("Backtest factor_df index must contain unique non-null timestamps")
        if expected.tz is not None:
            if factor_dates.tz is None:
                raise ValueError(
                    "Backtest factor_df index must be timezone-aware UTC when price_df uses UTC timestamps"
                )
            factor_df = factor_df.set_axis(factor_dates.tz_convert("UTC").as_unit("ns"), axis=0)
            factor_dates = pd.DatetimeIndex(factor_df.index)
        else:
            if factor_dates.tz is not None:
                raise ValueError(
                    "Backtest factor_df index must be timezone-naive when price_df uses session dates"
                )
            factor_df = factor_df.set_axis(factor_dates.as_unit("ns"), axis=0)
            factor_dates = pd.DatetimeIndex(factor_df.index)

        # Log date coverage
        skip_month_dates_in_price = list(
            all_price_dates[skip_mask(all_price_dates, self.skip_months)]
        )
        skip_month_dates_in_factor = list(
            factor_dates[skip_mask(factor_dates, self.skip_months)]
        )

        # Align price data to common stocks only
        price_aligned = price_df[list(common_stocks)]

        # Reindex factor data to price dates (missing dates become NaN)
        factor_aligned = factor_df.reindex(
            index=all_price_dates, columns=list(common_stocks)
        )

        # Align open prices if provided, or read from Slot execution bars if configured
        profile = resolve_slot_backtest_profile(self.slot)
        explicit_close_slot = bool(
            self.slot is not None
            and not self._slot_provider._is_legacy_jq_ashare_slot(self.slot)
            and profile is not None
            and profile.entry_price_field == "close"
        )
        explicit_open_slot = bool(profile is not None and profile.entry_price_field == "open")
        open_aligned = None
        if explicit_close_slot:
            if open_df is not None:
                self.logger.info("[VectorBT] Slot 显式配置 entry_price_field='close'，忽略开盘价并使用收盘价执行订单")
        elif open_df is not None:
            open_dates = pd.DatetimeIndex(open_df.index)
            if expected.tz is not None:
                if open_dates.tz is None:
                    raise ValueError(
                        "Backtest open_df index must be timezone-aware UTC when price_df uses UTC timestamps"
                    )
                open_df = open_df.set_axis(open_dates.tz_convert("UTC").as_unit("ns"), axis=0)
            else:
                if open_dates.tz is not None:
                    raise ValueError(
                        "Backtest open_df index must be timezone-naive when price_df uses session dates"
                    )
                open_df = open_df.set_axis(open_dates.as_unit("ns"), axis=0)
            open_common_stocks = common_stocks.intersection(open_df.columns)
            if (
                len(open_common_stocks) > 0
                and not open_df.index.intersection(all_price_dates).empty
            ):
                candidate_stocks = sorted(list(set(common_stocks) & set(open_common_stocks)))
                candidate_open = sanitize_execution_prices(
                    open_df.reindex(index=all_price_dates, columns=candidate_stocks)
                )
                if not explicit_open_slot or has_finite_positive_prices(candidate_open):
                    common_stocks = candidate_stocks
                    price_aligned = price_df[common_stocks]
                    factor_aligned = factor_df.reindex(index=all_price_dates, columns=common_stocks)
                    open_aligned = candidate_open
                    self.logger.info(f"[VectorBT] 使用开盘价执行订单 (JoinQuant对齐模式)")
        if open_aligned is None and not explicit_close_slot and self.slot is not None:
            open_aligned = self._slot_provider.read_execution_price_frame(
                all_price_dates, list(common_stocks)
            )
            if open_aligned is not None:
                self.logger.info(
                    f"[VectorBT] 使用 Slot 执行字段 {self.slot.microstructure.execution_profile.entry_price_field!r} 执行订单"
                )
        if open_aligned is None and explicit_open_slot:
            raise ValueError(
                "Slot requires entry_price_field='open', but execution price frame could not be resolved"
            )
        if open_aligned is None and not explicit_close_slot and open_df is not None:
            self.logger.warning(
                "[VectorBT] Open price data alignment failed, falling back to close prices"
            )
        self.effective_entry_price_field = "open" if open_aligned is not None else "close"
        self._execution_scheduler, self.effective_execution_profile = resolve_runner_execution(self, self.effective_entry_price_field)

        # Use price dates as common_dates for subsequent logic
        common_dates = all_price_dates
        self._futures_diagnostics = {}
        validate_nominal_execution_mode(
            execution_mode=self.execution_mode, slot=self.slot,
            instruments=[str(s) for s in common_stocks], index=common_dates, frequency=self.frequency,
        )

        self.logger.info(
            f"[VectorBT] Aligned data: {len(common_dates)} dates, {len(common_stocks)} stocks"
        )

        # [HIGH PRIORITY 1] Use dynamic_pools keys directly as rebalance dates (align with JQ Local)
        if self.quality_filter.get("enabled", False):
            if self.slot is not None or self.universe_filter_plugin is not None:
                dynamic_pools, self._quality_filter_diagnostics = apply_pit_quality_filter(
                    dynamic_pools or {},
                    slot=self.slot,
                    plugin=self.universe_filter_plugin,
                    config=self.quality_filter,
                )
            else:
                quality_db_path = self.price_db_path or self.factor_db_path
                if not quality_db_path:
                    raise QualityFilterError("quality filter requires price_db_path")
                dynamic_pools, self._quality_filter_diagnostics = apply_pit_quality_filter(
                    dynamic_pools or {}, db_path=quality_db_path, config=self.quality_filter
                )
            self.logger.info(
                "[QUALITY_FILTER] PIT dividend quality applied: %s",
                self._quality_filter_diagnostics,
            )
        if rebalance_dates is None:
            rebalance_dates = self._load_strategy_rebalance_dates()
            if intraday and rebalance_dates:
                if rebalance_dates[0].tzinfo is not None:
                    rebalance_dates = common_dates.intersection(rebalance_dates).tolist()
                else:
                    rebalance_dates = self._slot_provider.session_open_bars(
                        market_calendar, common_dates, rebalance_dates,
                    )
        no_planned_rebalances = rebalance_dates is not None and len(rebalance_dates) == 0
        if rebalance_dates is None:
            if dynamic_pools:
                # Get all pool dates sorted and aligned to backtest bar index
                all_pool_dates = self._slot_provider.resolve_pool_rebalance_dates(
                    common_dates,
                    dynamic_pools.keys(),
                    self.price_db_conn,
                    self.price_db_path,
                )

                # Apply holding_period: select every Nth date from pool dates
                if self.holding_period > 1:
                    rebalance_dates = [
                        d
                        for i, d in enumerate(all_pool_dates)
                        if i % self.holding_period == 0
                    ]
                    self.logger.info(
                        f"[VectorBT] Applied holding_period={self.holding_period}: "
                        f"{len(all_pool_dates)} pool dates -> {len(rebalance_dates)} rebalance dates"
                    )
                else:
                    rebalance_dates = all_pool_dates
                no_planned_rebalances = intraday and not rebalance_dates
            elif rebalance_freq == "bar":
                step = max(1, int(self.holding_period or 1))
                rebalance_dates = [d.to_pydatetime() for d in common_dates[::step]]
            elif self.frequency == "1w":
                rebalance_dates = weekly_bar_rebalance_dates(
                    common_dates, rebalance_freq, self.nth_trading_day, market_calendar, view=view,
                )
                no_planned_rebalances = not rebalance_dates
            elif intraday or common_dates.tz is not None:
                rebalance_dates = self._slot_provider.intraday_rebalance_dates(
                    market_calendar, common_dates, rebalance_freq, self.nth_trading_day,
                )
                no_planned_rebalances = not rebalance_dates
            else:
                rebalance_dates = compute_rebalance_dates(
                    market_calendar,
                    start_date=common_dates.min(),
                    end_date=common_dates.max(),
                    rebalance_freq=rebalance_freq,
                    nth_trading_day=self.nth_trading_day,
                )
                no_planned_rebalances = not rebalance_dates

        # self.logger.info(f"[VectorBT] Rebalance dates: {len(rebalance_dates)} (nth_day={self.nth_trading_day})")

        # [ALIGNMENT] Initialize pool log file
        try:
            from datetime import datetime as dt

            with open_diagnostic("local_pools.txt", "w", directory=self.diagnostics_output_dir, enabled=self.verbose_alignment or bool(self.diagnostics_output_dir)) as f:
                f.write(
                    f"# Local Stock Pools - Generated at {dt.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                )
                f.write(f"# Rebalance dates: {len(rebalance_dates)}\n")
                f.write(f"# Skip months: {describe_skip_rules(self.skip_months)}\n")
                f.write(f"# Top-K: {self.top_k}\n")
                f.write("#\n")
            # Initialize factor values log file
            with open_diagnostic("local_factor_values.txt", "w", directory=self.diagnostics_output_dir, enabled=self.verbose_alignment or bool(self.diagnostics_output_dir)) as f:
                f.write(
                    f"# Local Factor Values - Generated at {dt.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                )
                f.write(f"# Top-K: {self.top_k}\n")
                f.write(f"# Format: FACTOR_ALIGNMENT|DATE|TOP10_FACTOR_VALUES\n")
                f.write("#\n")
        except Exception:
            pass

        use_open = open_aligned is not None
        self.effective_entry_price_field = "open" if use_open else "close"
        self._execution_scheduler, eff_profile = resolve_runner_execution(self, self.effective_entry_price_field)
        self.effective_execution_profile = eff_profile

        def _populate_effective_execution_diagnostics() -> None:
            self._execution_diagnostics.update({
                "effective_entry_price_field": self.effective_entry_price_field,
                "effective_exit_price_field": eff_profile.exit_price_field,
                "effective_use_open": bool(use_open), "effective_execution_mode": self.execution_mode,
                "effective_min_entry_offset_bars": eff_profile.min_entry_offset_bars,
                "effective_exit_adjustment": eff_profile.exit_adjustment, "effective_boundary_policy": eff_profile.boundary_policy,
                "effective_execution_profile": asdict(eff_profile),
                "effective_quality_filter": dict(self.quality_filter), "effective_enable_tday_filter": bool(self.enable_tday_filter),
                "effective_allow_short": bool(self.allow_short), "effective_benchmark_instrument": self.benchmark_instrument,
                "effective_buy_cost_rate": float(self.buy_cost_rate), "effective_sell_cost_rate": float(self.sell_cost_rate),
                "effective_slippage": float(self.slippage),
            })

        try:
            self._cached_orders_frame = None
            exposure_by_date: Optional[Dict[Any, float]] = None
            last_active_contract: Optional[Mapping[Tuple[int, str], str]] = None
            if self.execution_mode == "futures_contract":
                # Build causal same-contract continuous returns for futures risk estimation
                # while keeping raw concrete price_aligned/open_aligned for execution & accounting.
                risk_returns_df = (
                    self._slot_provider.build_futures_continuous_returns(price_aligned)
                    if self.overlay_active and self.slot is not None
                    else None
                )
                risk_price_df = price_aligned
                if risk_returns_df is not None:
                    risk_price_df = price_aligned.copy(deep=False)
                    risk_price_df.attrs = dict(price_aligned.attrs)
                    risk_price_df.attrs["continuous_returns"] = risk_returns_df

                # Single-account closed-loop futures path: no nominal equity pre-simulation.
                def _run_futures_pass(
                    exp_map: Optional[Dict[Any, float]] = None,
                ) -> Tuple[Any, pd.DataFrame, Optional[Mapping[Tuple[int, str], str]]]:
                    self._selection_diagnostics = []
                    self._futures_diagnostics = {}
                    policy = SharedPortfolioPolicy(self)
                    policy_ctx = policy.prepare(
                        factor_df=factor_aligned,
                        price_df=price_aligned,
                        dynamic_pools=dynamic_pools or {},
                        rebalance_dates=rebalance_dates,
                        open_df=open_aligned,
                        risk_price_df=risk_price_df,
                    )
                    vbt_freq, year_freq = self._vbt_freq_and_year_freq(
                        pd.DatetimeIndex(price_aligned.index)
                    )
                    pf, fut_diag = execute_portfolio_simulation(
                        execution_mode=self.execution_mode,
                        futures_config=self.futures_execution_config,
                        target_weights=None,
                        price_aligned=price_aligned,
                        open_aligned=open_aligned,
                        use_open=use_open,
                        slot=self.slot,
                        frequency=self.frequency,
                        init_cash=float(self.init_cash),
                        buy_cost_rate=float(self.buy_cost_rate),
                        sell_cost_rate=float(self.sell_cost_rate),
                        slippage=float(self.slippage),
                        allow_short=bool(self.allow_short),
                        vbt_freq=vbt_freq,
                        year_freq=year_freq,
                        last_order_fees=None,
                        portfolio_audit_enabled=self.portfolio_audit_enabled,
                        sanitize_prices_fn=sanitize_execution_prices,
                        logger=self.logger,
                        policy=policy,
                        policy_ctx=policy_ctx,
                        exposure_by_date=exp_map,
                        skip_nominal_validation=True,
                    )
                    tw_out = fut_diag.pop(
                        "target_weights",
                        pd.DataFrame(np.nan, index=price_aligned.index, columns=price_aligned.columns),
                    )
                    policy_exec_diag = fut_diag.pop("policy_execution_diagnostics", {})
                    active_contract = fut_diag.pop("active_contract", None)
                    self._futures_diagnostics = fut_diag
                    self._execution_diagnostics = dict(policy_exec_diag)
                    _populate_effective_execution_diagnostics()
                    return pf, tw_out, active_contract

                self.logger.info(
                    f"[VectorBT] Running futures single-account simulation with top_k={self.top_k}, "
                    f"cost={self.cost_rate}, use_open={use_open}"
                )
                portfolio, target_weights, last_active_contract = _run_futures_pass(None)
                selection_summary = self._selection_diagnostics_summary()
                selection_artifact = self._write_selection_diagnostics_artifact(selection_summary)
                selection_failure = self._selection_quality_failure(selection_summary)
                if selection_failure:
                    self.close()
                    return {
                        "error": "selection_quality_gate_failed",
                        "selection_quality_failure": selection_failure,
                        "selection_diagnostics": selection_summary,
                        "selection_diagnostics_artifact": selection_artifact,
                    }
                if target_weights.isna().all().all():
                    self.logger.warning("All target weights are NaN")
                    self.close()
                    return {"error": "All weights NaN"}

                if self.overlay_active and self._risk_overlay_active(self.overlay):
                    try:
                        pass1_returns = portfolio.returns()
                        if isinstance(pass1_returns, pd.DataFrame):
                            pass1_returns = (
                                pass1_returns.mean(axis=1)
                                if pass1_returns.shape[1] > 1
                                else pass1_returns.iloc[:, 0]
                            )
                        exposure_by_date = self._compute_exposure_by_date(
                            pass1_returns,
                            rebalance_dates,
                            risk_price_df,
                            list(price_aligned.columns),
                        )
                        portfolio, target_weights, last_active_contract = _run_futures_pass(exposure_by_date)
                    except FuturesExecutionError:
                        raise
                    except Exception as e:
                        self.logger.warning(
                            f"[Overlay] Risk-overlay pass-2 failed, using pass-1 result: {e}"
                        )
                        exposure_by_date = None
            else:
                # Nominal equity path: pre-compute target values matrix then simulate in VectorBT.
                self._last_call_seq = None
                target_weights = self._compute_target_weights(
                    factor_aligned,
                    price_aligned,
                    dynamic_pools or {},
                    rebalance_dates,
                    open_df=open_aligned,
                    factor_ratio_df=factor_ratio_df,
                )

                selection_summary = self._selection_diagnostics_summary()
                selection_artifact = self._write_selection_diagnostics_artifact(
                    selection_summary
                )
                selection_failure = self._selection_quality_failure(selection_summary)
                if selection_failure and not no_planned_rebalances:
                    return {
                        "error": "selection_quality_gate_failed",
                        "selection_quality_failure": selection_failure,
                        "selection_diagnostics": selection_summary,
                        "selection_diagnostics_artifact": selection_artifact,
                    }

                if target_weights.isna().all().all() and not no_planned_rebalances:
                    self.logger.warning("All target weights are NaN")
                    return {"error": "All weights NaN"}

                _populate_effective_execution_diagnostics()
                self.logger.info(
                    f"[VectorBT] Running simulation with top_k={self.top_k}, cost={self.cost_rate}, use_open={use_open}"
                )
                portfolio = self._simulate_in_validated_run(
                    target_weights, price_aligned, open_aligned, use_open
                )

                # [OVERLAY] Endogenous tail-risk overlay is a two-pass procedure: pass 1
                # produces the unscaled equity curve, then exposure is derived from
                # information up to the prior day and applied in pass 2 (no look-ahead).
                if self.overlay_active and self._risk_overlay_active(self.overlay):
                    try:
                        pass1_returns = portfolio.returns()
                        if isinstance(pass1_returns, pd.DataFrame):
                            pass1_returns = (
                                pass1_returns.mean(axis=1)
                                if pass1_returns.shape[1] > 1
                                else pass1_returns.iloc[:, 0]
                            )
                        exposure_by_date = self._compute_exposure_by_date(
                            pass1_returns,
                            rebalance_dates,
                            price_aligned,
                            list(price_aligned.columns),
                        )
                        self._last_call_seq = None
                        target_weights = self._compute_target_weights(
                            factor_aligned,
                            price_aligned,
                            dynamic_pools or {},
                            rebalance_dates,
                            open_df=open_aligned,
                            factor_ratio_df=factor_ratio_df,
                            exposure_by_date=exposure_by_date,
                        )
                        _populate_effective_execution_diagnostics()
                        portfolio = self._simulate_in_validated_run(
                            target_weights, price_aligned, open_aligned, use_open
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"[Overlay] Risk-overlay pass-2 failed, using pass-1 result: {e}"
                        )
                        exposure_by_date = None
            self._last_exposure_by_date = exposure_by_date
            self._last_target_weights = target_weights
            self._last_price_snapshot_frames = (price_aligned, open_aligned)

            # Both passes have finished reading. Factor inputs and published
            # results share output_db; release owned readers before any writes.
            self.close()

            # [DEBUG] 订单分析
            if self.logger.isEnabledFor(logging.INFO):
                try:
                    orders = _resolve_orders_frame(self, portfolio)
                    buy_orders = len(orders[orders["Side"] == "Buy"])
                    sell_orders = len(orders[orders["Side"] == "Sell"])
                    self.logger.info(
                        f"[VectorBT DEBUG] 订单: 买入={buy_orders}, 卖出={sell_orders}, 总计={len(orders)}"
                    )
                except Exception as e:
                    self.logger.debug(f"[VectorBT] Failed to analyze orders: {e}")

            # [ALIGNMENT DATA] Save collected alignment data
            if (
                self._alignment_writer is not None
                and len(self._alignment_writer.snapshots) > 0
            ):
                try:
                    # Set metadata before saving - get factors list from bundle
                    bundle = self._load_bundle()
                    models = bundle.get("index", {}).get("models", [])
                    factors_list = models[0].get("feature_names", []) if models else []

                    self._alignment_writer.set_metadata(
                        config_path="",  # Will be set by caller
                        analysis_period={
                            "start_date": str(factor_df.index.min().date())
                            if not factor_df.empty
                            else "",
                            "end_date": str(factor_df.index.max().date())
                            if not factor_df.empty
                            else "",
                        },
                        factors_list=factors_list,
                    )
                    alignment_files = self._alignment_writer.save()
                    self.logger.info(
                        f"[VectorBT] Alignment data saved: {len(self._alignment_writer.snapshots)} snapshots"
                    )
                except Exception as e:
                    self.logger.warning(
                        f"[VectorBT] Failed to save alignment data: {e}"
                    )

            results = self._extract_results(
                portfolio,
                exposure_by_date=getattr(self, "_last_exposure_by_date", None),
            )
            if unified_plan:
                fills = pd.DatetimeIndex(_resolve_orders_frame(self, portfolio)["Timestamp"])
                results["actual_fill_dates"] = fills.normalize().unique().sort_values().strftime("%Y-%m-%d").tolist()
            if self.emit_target_positions:
                tp_path, tp_error = write_futures_target_positions_artifact(
                    self,
                    target_values=target_weights,
                    active_contract=last_active_contract,
                )
                if tp_path is not None:
                    results["target_positions_path"] = tp_path
                elif tp_error is not None:
                    results["target_positions_error"] = tp_error
            results["portfolio_audit_artifacts"] = (
                self._write_portfolio_audit_artifacts(
                    portfolio=portfolio,
                    target_values=target_weights,
                )
            )
            if self._mvo_diagnostics:
                results["mvo_diagnostics"] = list(self._mvo_diagnostics)
            results["rebalance_dates"] = list(rebalance_dates)
            results["rebalance_freq"] = rebalance_freq
            results["selection_diagnostics"] = selection_summary
            results["selection_diagnostics_artifact"] = selection_artifact
            if self._quality_filter_diagnostics:
                results["quality_filter"] = self._quality_filter_diagnostics
            if self._futures_diagnostics:
                results["futures_execution"] = self._execution_diagnostics["futures_execution"] = dict(self._futures_diagnostics)
            results["execution_diagnostics"] = dict(self._execution_diagnostics)
            return results

        except FuturesExecutionError:
            raise
        except Exception as e:
            if isinstance(e, ValueError) and self._slot_provider._is_native_cn_equity_slot(self.slot):
                raise
            self.logger.error(f"[VectorBT] Simulation failed: {e}")
            import traceback

            traceback.print_exc()
            return {"error": str(e)}
        finally:
            self._cached_orders_frame = None
            self._last_price_snapshot_frames = None

    def _record_selection_diagnostic(
        self,
        *,
        date: pd.Timestamp,
        pool_count: int,
        valid_score_count: int,
        tradeable_count: int,
        ranked: pd.Series,
        selected: List[str],
        previous_holdings: Set[str],
    ) -> None:
        """Persist the selection-state inputs needed to detect degenerate ranks.

        The metrics use the post-tradability ranked universe because that is the
        population from which the strategy can actually buy.  ``max_tie_group``
        is reported both as a count and a ratio, avoiding the misleading
        impression that a high raw unique-count alone implies usable ordering.
        """
        if ranked.empty:
            return
        value_counts = ranked.value_counts(dropna=False)
        max_tie_count = int(value_counts.max()) if not value_counts.empty else 0
        unique_count = int(ranked.nunique(dropna=True))
        selected_set = set(selected)
        union = selected_set | previous_holdings
        intersection = selected_set & previous_holdings
        self._selection_diagnostics.append(
            {
                "date": format_rebalance_date(date),
                "pool_count": int(pool_count),
                "valid_score_count": int(valid_score_count),
                "tradeable_count": int(tradeable_count),
                "unique_score_count": unique_count,
                "unique_score_ratio": unique_count / len(ranked),
                "max_tie_group": max_tie_count,
                "max_tie_group_ratio": max_tie_count / len(ranked),
                "selected_count": len(selected),
                # Keep the actual book, not only aggregate overlap counts: the
                # governed wind_micro audit compares candidate entrants with
                # baseline exits using the exact executable selections.
                "selected_stocks": sorted(selected_set),
                "previous_holding_count": len(previous_holdings),
                "previous_holdings": sorted(previous_holdings),
                "selected_overlap_count": len(intersection),
                "selected_overlap_ratio": (
                    len(intersection) / len(previous_holdings)
                    if previous_holdings
                    else None
                ),
                "selected_jaccard": len(intersection) / len(union) if union else None,
                "new_buy_count": len(selected_set - previous_holdings),
                "sell_count": len(previous_holdings - selected_set),
            }
        )

    def _selection_diagnostics_summary(self) -> Dict[str, Any]:
        """Aggregate selection diagnostics into a JSON-safe bundle payload."""
        rows = self._selection_diagnostics
        if not rows:
            return {"rebalance_count": 0, "rows": []}

        frame = pd.DataFrame(rows)
        overlap = frame["selected_overlap_ratio"].dropna()
        return {
            "rebalance_count": int(len(frame)),
            "avg_pool_count": float(frame["pool_count"].mean()),
            "avg_valid_score_count": float(frame["valid_score_count"].mean()),
            "avg_tradeable_count": float(frame["tradeable_count"].mean()),
            "avg_unique_score_ratio": float(frame["unique_score_ratio"].mean()),
            "min_unique_score_ratio": float(frame["unique_score_ratio"].min()),
            "avg_max_tie_group_ratio": float(frame["max_tie_group_ratio"].mean()),
            "max_max_tie_group_ratio": float(frame["max_tie_group_ratio"].max()),
            "avg_adjacent_overlap": float(overlap.mean())
            if not overlap.empty
            else None,
            "min_adjacent_overlap": float(overlap.min()) if not overlap.empty else None,
            "rows": rows,
        }

    def _selection_quality_failure(self, summary: Dict[str, Any]) -> Optional[str]:
        """Return the first configured data-quality breach, otherwise ``None``."""
        if not self.selection_quality.get("enabled", False):
            return None
        if not summary.get("rebalance_count"):
            return "no_rebalance_selection_diagnostics"

        checks = (
            ("min_avg_unique_score_ratio", "avg_unique_score_ratio", "<"),
            ("min_unique_score_ratio", "min_unique_score_ratio", "<"),
            ("max_avg_tie_group_ratio", "avg_max_tie_group_ratio", ">"),
            ("max_tie_group_ratio", "max_max_tie_group_ratio", ">"),
        )
        for config_key, metric_key, direction in checks:
            threshold = self.selection_quality.get(config_key)
            metric = summary.get(metric_key)
            if threshold is None or metric is None:
                continue
            if direction == "<" and float(metric) < float(threshold):
                return (
                    f"{metric_key}={metric:.6f} < {config_key}={float(threshold):.6f}"
                )
            if direction == ">" and float(metric) > float(threshold):
                return (
                    f"{metric_key}={metric:.6f} > {config_key}={float(threshold):.6f}"
                )
        return None

    def _write_selection_diagnostics_artifact(
        self, summary: Dict[str, Any]
    ) -> Optional[Dict[str, str]]:
        if not self.diagnostics_output_dir:
            return None
        try:
            self.diagnostics_output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = self.diagnostics_output_dir / "selection_diagnostics.csv"
            json_path = self.diagnostics_output_dir / "selection_diagnostics.json"
            pd.DataFrame(summary.get("rows", [])).to_csv(csv_path, index=False)
            json_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return {"csv_path": str(csv_path), "summary_path": str(json_path)}
        except Exception as exc:
            self.logger.warning(
                "[VectorBT] selection diagnostics export failed: %s", exc
            )
            return None

    def _get_effective_top_k(self, n_valid_stocks: int) -> int:
        """
        Calculate effective top_k based on config.

        Supports both fixed count (top_k) and percentage-based (top_pct) selection.

        Priority:
        1. top_k (fixed count) if set
        2. top_pct (percentage of pool) if set
        3. Default to 5

        Args:
            n_valid_stocks: Number of valid stocks in the current pool

        Returns:
            Number of stocks to select (at least 1, at most n_valid_stocks)
        """
        return selection_count(n_valid_stocks, self.top_k, self.top_pct)

    # =====================================================================
    # [PORTFOLIO OVERLAY] Turnover control / weighting / endogenous tail risk
    # =====================================================================
    @staticmethod
    def _parse_overlay_config(top_k_cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Parse the optional portfolio-overlay block from top_k_strategy config."""
        return parse_overlay_config(top_k_cfg)

    @staticmethod
    def _parse_crisis_guard_config(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Parse the composite crisis-warning block under ``risk_overlay.crisis_guard``."""
        return parse_crisis_guard_config(raw)

    @staticmethod
    def _parse_mvo_config(raw: Any) -> Dict[str, Any]:
        """Parse the optional mean-variance-optimizer block under ``weighting.mvo``."""
        return parse_mvo_config(raw)

    @staticmethod
    def _overlay_active(overlay: Dict[str, Any]) -> bool:
        """Return True if any overlay feature deviates from the baseline."""
        return overlay_active(overlay)

    @staticmethod
    def _risk_overlay_active(overlay: Dict[str, Any]) -> bool:
        return risk_overlay_active(overlay)

    @staticmethod
    def _overlay_summary(overlay: Dict[str, Any]) -> Dict[str, Any]:
        return overlay_summary(overlay)

    def _select_with_overlays(
        self,
        ranked: pd.Series,
        effective_top_k: int,
        held: Set[str],
    ) -> List[str]:
        """Apply banding (hysteresis) and tranche turnover throttle to selection."""
        return select_with_overlays(ranked, effective_top_k, held, self.overlay)

    def _compute_overlay_weights(
        self,
        selected: List[str],
        score_series: pd.Series,
        price_df: pd.DataFrame,
        as_of_date: Any,
        prev_weights: Optional[Dict[str, float]] = None,
        *,
        returns_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, float]:
        """Compute normalized intra-portfolio weights for the selected names."""
        return compute_overlay_weights(
            self,
            selected,
            score_series,
            price_df,
            as_of_date,
            prev_weights,
            returns_df=returns_df,
        )

    @staticmethod
    def _apply_max_weight_cap(
        weights: Dict[str, float], max_weight: float
    ) -> Dict[str, float]:
        """Cap each weight at max_weight, redistributing excess to uncapped names."""
        return apply_max_weight_cap(weights, max_weight)

    def _blend_partial_rebalance(
        self,
        target_map: Dict[str, float],
        prev_weight_map: Dict[str, float],
        *,
        allow_zero_prev: bool = False,
    ) -> Dict[str, float]:
        """Garleanu-Pedersen style partial adjustment toward the target book."""
        return blend_partial_rebalance(
            target_map,
            prev_weight_map,
            self.overlay["partial_rebalance"],
            allow_zero_prev=allow_zero_prev,
        )

    def _liquidity_weight_caps(
        self,
        stocks: Iterable[str],
        as_of_date_str: str,
        deployed_capital: float,
    ) -> Dict[str, float]:
        """Compute per-name absolute weight caps implied by ADV/ABV participation limits."""
        liq = self.overlay["liquidity_cap"]
        capital_base = liq.get("capital_base")
        capital = float(capital_base) if capital_base else float(deployed_capital)
        return self._liquidity_caps(stocks, as_of_date_str, capital)

    def _liquidity_caps(
        self, stocks: Iterable[str], as_of_date_str: str, capital: float
    ) -> Dict[str, float]:
        """Return absolute caps in notional units when capital is one."""
        liq = self.overlay["liquidity_cap"]
        raw_liq = (self.config.get("top_k_strategy") or {}).get("liquidity_cap") or self.config.get("liquidity_cap")
        stock_list = sorted(set(stocks))
        if not stock_list or capital <= 0:
            return {}
        return self._slot_provider.liquidity_weight_caps(
            stock_list, as_of_date_str, liq_config=liq, raw_liq_config=raw_liq,
            holding_period=max(1, int(self.holding_period or 1)), capital=capital,
            price_db_conn=self.price_db_conn, price_db_path=self.price_db_path,
            adv_fetcher=self._average_daily_value,
        )

    def _apply_liquidity_cap(
        self,
        weights: Dict[str, float],
        as_of_date_str: str,
        deployed_capital: float,
    ) -> Dict[str, float]:
        """Cap each weight at its ADV participation limit (liquidity-aware weighting)."""
        liq = self.overlay["liquidity_cap"]
        if not weights:
            return weights
        caps = self._liquidity_weight_caps(weights.keys(), as_of_date_str, deployed_capital)
        if not caps:
            return weights
        result = apply_magnitude_caps(weights, caps)
        capped_names = [
            s
            for s in result
            if s in caps
            and abs(result[s]) <= caps[s] + 1e-9
            and abs(weights[s]) > abs(result[s]) + 1e-12
        ]
        if capped_names:
            capital_base = liq.get("capital_base")
            capital = float(capital_base) if capital_base else float(deployed_capital)
            self.logger.debug(
                f"[Overlay] liquidity_cap clipped {len(capped_names)} names at {as_of_date_str} "
                f"(capital={capital:,.0f}, participation={float(liq['max_participation'])})"
            )
        return result

    def _average_daily_value(
        self,
        stocks: List[str],
        as_of_date_str: str,
        lookback_days: int,
    ) -> Dict[str, float]:
        """Trailing average daily traded value per instrument up to as_of_date (inclusive)."""
        return self._slot_provider.average_daily_value(
            stocks,
            as_of_date_str,
            lookback_days,
            self.price_db_conn,
            self.price_db_path,
        )

    # =====================================================================
    # [PORTFOLIO OVERLAY] Mean-variance optimizer (weighting.scheme == "mvo")
    # =====================================================================
    def _mvo_weights(
        self,
        selected: List[str],
        score_series: pd.Series,
        price_df: pd.DataFrame,
        as_of_date: Any,
        prev_weights: Dict[str, float],
        *,
        returns_df: Optional[pd.DataFrame] = None,
        bars_per_year: Optional[float] = None,
    ) -> Optional[Dict[str, float]]:
        """Solve max w'alpha - lambda*w'Sigma*w - c*sum|w - w_prev| over the basket."""
        resolved_cov_fn = (
            self._shrunk_covariance
            if bars_per_year is None
            else lambda sel, px, as_of, mvo_cfg, **kw: self._shrunk_covariance(
                sel, px, as_of, mvo_cfg, bars_per_year=bars_per_year, **kw
            )
        )
        return mvo_weights(
            selected,
            score_series,
            price_df,
            as_of_date,
            prev_weights,
            self.overlay["weighting"]["mvo"],
            max_weight=self.overlay["weighting"]["max_weight"],
            returns_df=returns_df,
            bars_per_year=float(bars_per_year) if bars_per_year is not None else 252.0,
            shrunk_covariance_fn=resolved_cov_fn,
            exposure_constraints_fn=self._mvo_exposure_constraints,
            logger=self.logger,
        )

    def _shrunk_covariance(
        self,
        selected: List[str],
        price_df: pd.DataFrame,
        as_of_date: Any,
        cfg: Dict[str, Any],
        *,
        returns_df: Optional[pd.DataFrame] = None,
        bars_per_year: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Annualized Ledoit-Wolf (identity-target) shrunk covariance of the basket."""
        if bars_per_year is None:
            _, _, resolved_bars = self._slot_provider.annualization_spec(
                self.price_db_conn, self.price_db_path
            )
        else:
            resolved_bars = float(bars_per_year)
        return shrunk_covariance(
            selected,
            price_df,
            as_of_date,
            cfg,
            returns_df=returns_df,
            bars_per_year=float(resolved_bars),
            logger=self.logger,
        )

    def _mvo_exposure_constraints(
        self,
        selected: List[str],
        as_of_date: Any,
        w_eq: np.ndarray,
        cfg: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Style/industry deviation constraints vs the equal-weight basket."""
        return mvo_exposure_constraints(
            selected,
            as_of_date,
            w_eq,
            cfg,
            style_exposures_fn=self._style_exposures_for,
            industry_groups_fn=self._industry_groups_for,
        )

    def _style_exposures_for(
        self, stocks: List[str], as_of_date_str: str
    ) -> Optional[pd.DataFrame]:
        """Latest style exposures (<= as_of_date) per stock; NaN filled with 0."""
        return self._slot_provider.style_exposures_for(
            stocks, as_of_date_str, self.price_db_conn, self.price_db_path
        )

    def _industry_groups_for(
        self, stocks: List[str], as_of_date_str: str
    ) -> Dict[str, str]:
        """Latest SW level-1 industry membership (<= as_of_date) per stock."""
        return self._slot_provider.industry_groups_for(
            stocks, as_of_date_str, self.price_db_conn, self.price_db_path
        )

    def _trailing_volatility(
        self,
        stocks: List[str],
        price_df: pd.DataFrame,
        as_of_date: Any,
        *,
        returns_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Optional[float]]:
        """Trailing daily-return volatility per stock using closes up to as_of_date."""
        return trailing_volatility(
            stocks,
            price_df,
            as_of_date,
            int(self.overlay["weighting"]["vol_lookback_days"]),
            returns_df=returns_df,
            logger=self.logger,
        )

    def _compute_exposure_by_date(
        self,
        returns: pd.Series,
        rebalance_dates: List[Any],
        price_df: pd.DataFrame,
        pool_stocks: List[str],
        *,
        returns_df: Optional[pd.DataFrame] = None,
    ) -> Dict[Any, float]:
        """Compute a per-rebalance-date exposure multiplier from endogenous signals."""
        return compute_exposure_by_date(
            returns,
            rebalance_dates,
            price_df,
            pool_stocks,
            self.overlay["risk_overlay"],
            returns_df=returns_df,
            slot_provider=self._slot_provider,
            price_db_conn=self.price_db_conn,
            price_db_path=self.price_db_path,
            trading_calendar_fn=self._trading_calendar,
            load_external_signal_fn=self._load_external_regime_signal,
            regime_spread_fn=self._regime_spread_zscore,
            crisis_votes_fn=self._crisis_guard_vote_series,
        )

    def _load_external_regime_signal(self, config: Dict[str, Any]) -> pd.DataFrame:
        """Load and validate one hash-bound PIT regime signal artifact."""
        cached = getattr(self, "_external_regime_signal_cache", None)
        cache_key = (
            config["signal_path"], config["signal_sha256"], config["date_column"],
            config["observed_through_column"], config["score_column"],
            config.get("require_valid_until", False),
        )
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        frame = load_external_regime_signal(config)
        self._external_regime_signal_cache = (cache_key, frame)
        return frame

    def _load_strategy_rebalance_dates(self) -> Optional[List[datetime]]:
        """Load an optional hash-bound schedule owned by the strategy plugin."""
        source = self.strategy_plugin_config.get("rebalance_dates_source") or {}
        if not source:
            return None
        if not isinstance(source, dict):
            raise ValueError("strategy_plugin.rebalance_dates_source must be an object")
        path = Path(str(source.get("path", ""))).expanduser().resolve()
        expected_hash = str(source.get("sha256", ""))
        if not path.is_file() or not expected_hash:
            raise ValueError("strategy rebalance-date source is missing")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError("strategy rebalance-date source hash mismatch")
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
        for key in str(source.get("field", "assumptions.rebalance_dates")).split("."):
            if not isinstance(payload, dict) or key not in payload:
                raise ValueError("strategy rebalance-date field is missing")
            payload = payload[key]
        dates = pd.DatetimeIndex(pd.to_datetime(payload, errors="coerce"))
        if dates.hasnans or dates.duplicated().any() or not dates.is_monotonic_increasing:
            raise ValueError("strategy rebalance dates must be unique and increasing")
        return [date.to_pydatetime() for date in dates]

    def _regime_spread_zscore(self, rf: Dict[str, Any]) -> Optional[pd.Series]:
        """Z-score of the micro-cap minus benchmark rolling return spread via AuxFeatureSlot."""
        return self._slot_provider.regime_spread_zscore(
            rf,
            self.price_db_conn,
            self.price_db_path,
            benchmark_instrument=self.benchmark_instrument,
        )

    def _crisis_guard_vote_series(
        self,
        cg: Dict[str, Any],
        pool_stocks: List[str],
        price_df: pd.DataFrame,
        *,
        returns_df: Optional[pd.DataFrame] = None,
    ) -> List[pd.Series]:
        """Build the daily boolean vote series for each enabled crisis signal."""
        return crisis_guard_vote_series(
            cg,
            pool_stocks,
            price_df,
            returns_df=returns_df,
            slot_provider=self._slot_provider,
            price_db_conn=self.price_db_conn,
            price_db_path=self.price_db_path,
            regime_spread_fn=self._regime_spread_zscore,
            logger=self.logger,
        )

    def _pool_limit_down_fraction(self, pool_stocks: List[str]) -> Optional[pd.Series]:
        """Daily fraction of pool names that closed at the limit-down price."""
        return self._slot_provider.pool_limit_down_fraction(
            pool_stocks, self.price_db_conn, self.price_db_path
        )

    def _pool_turnover_ratio(
        self, pool_stocks: List[str], short_window: int, long_window: int
    ) -> Optional[pd.Series]:
        """Short-MA / long-MA ratio of pool aggregate traded value."""
        return self._slot_provider.pool_turnover_ratio(
            pool_stocks,
            short_window,
            long_window,
            self.price_db_conn,
            self.price_db_path,
        )

    def _load_bundle(self) -> dict:
        """Load and cache Lasso/LightGBM model bundle."""
        return load_bundle(self)

    def _get_model_for_date(self, current_date_str: str) -> Optional[dict]:
        """Get latest bundle model with ``train_end < current_date_str``."""
        return get_model_for_date(self, current_date_str)

    def _parent_baseline_scores_for_model(
        self, model_info: dict, date_str: str, stock_list: List[str]
    ) -> Optional[pd.Series]:
        """Load the frozen parent composite used by a leaf model."""
        return parent_baseline_scores_for_model(self, model_info, date_str, stock_list)

    def _is_lightgbm_bundle(self) -> bool:
        """Return True if the loaded bundle uses LightGBM models."""
        return is_lightgbm_bundle(self)

    def _load_lgb_booster_for_date(self, date_str: str) -> Optional[Any]:
        """Load LightGBM booster for a given date from bundle."""
        return load_lgb_booster_for_date(self, date_str)

    def _compute_lgb_prediction(
        self, date_str: str, stock_list: List[str], return_raw_factors: bool = False
    ) -> Tuple[pd.Series, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Compute LightGBM predictions for a given date."""
        return compute_lgb_prediction(self, date_str, stock_list, return_raw_factors)

    def _apply_score_decay(
        self, scores: pd.Series, score_date: Any
    ) -> pd.Series:
        """Smooth final composite scores without changing Top-K execution."""
        return apply_score_decay(self, scores, score_date)

    def _compute_target_weights(
        self,
        factor_df: pd.DataFrame,
        price_df: pd.DataFrame,
        dynamic_pools: Dict[str, List[str]],
        rebalance_dates: List[datetime],
        open_df: Optional[pd.DataFrame] = None,
        factor_ratio_df: Optional[pd.DataFrame] = None,
        exposure_by_date: Optional[Dict[Any, float]] = None,
    ) -> pd.DataFrame:
        """Compute target VALUE matrix (dates x stocks) for ``size_type='targetvalue'``."""
        return compute_target_weights(
            self,
            factor_df,
            price_df,
            dynamic_pools,
            rebalance_dates,
            open_df=open_df,
            factor_ratio_df=factor_ratio_df,
            exposure_by_date=exposure_by_date,
        )

    def _get_synthesis_score(
        self, date_str: str, stock_list: List[str]
    ) -> Tuple[pd.Series, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        return get_synthesis_score(self, date_str, stock_list)

    def _compute_synthesis_score(
        self, date_str: str, stock_list: List[str], return_raw_factors: bool = False
    ) -> Tuple[pd.Series, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Compute composite factor score by loading raw factors and applying preprocessing."""
        return compute_synthesis_score(self, date_str, stock_list, return_raw_factors)

    def _required_ts_window(
        self, model_info: Mapping[str, Any], needed: Set[str]
    ) -> Optional[int]:
        """Return validated time-series lookback window when any active factor uses TS preprocessing."""
        return required_ts_window(model_info, needed)

    def _resolve_ts_lookback_start(self, date_str: str, window: int) -> str:
        """Resolve a strictly causal warmup start key covering ``window`` prior bars."""
        return resolve_ts_lookback_start(self, date_str, window)

    def _resolve_ts_earliest_start(self, date_str: str) -> Optional[str]:
        """Resolve earliest available calendar key strictly <= ``date_str``."""
        return resolve_ts_earliest_start(self, date_str)

    @staticmethod
    def _panels_to_ts_history_frame(
        panels: Mapping[str, pd.DataFrame],
        ordered_stocks: List[str],
        factors_sorted: List[str],
        date_str: str,
    ) -> pd.DataFrame:
        """Stack wide factor panels into sparse MultiIndex (date, stock_code) <= date_str."""
        return panels_to_ts_history_frame(
            panels, ordered_stocks, factors_sorted, date_str
        )

    def _load_ts_history_panel(
        self,
        date_str: str,
        stock_list: List[str],
        needed: Set[str],
        ts_window: int,
        *,
        current_raw: Optional[pd.DataFrame] = None,
        max_staleness: Any = DEFAULT_TS_MAX_STALENESS,
    ) -> Optional[pd.DataFrame]:
        """Load strictly causal ``<= date_str`` MultiIndex factor history for TS standardization."""
        return load_ts_history_panel(
            self,
            date_str,
            stock_list,
            needed,
            ts_window,
            current_raw=current_raw,
            max_staleness=max_staleness,
        )

    def _preprocess_lgb_series(
        self,
        raw_series: pd.Series,
        fname: str,
        mode: Any,
        preprocess_cfg: Mapping[str, Any],
        *,
        date_str: str,
        history_panel: Optional[pd.DataFrame],
        context_tag: str,
        trading_dates: Any = None,
    ) -> pd.Series:
        """Apply unified cross-sectional, time-series, or no-op preprocessing for LGB."""
        return preprocess_lgb_series(
            raw_series,
            fname,
            mode,
            preprocess_cfg,
            date_str=date_str,
            history_panel=history_panel,
            context_tag=context_tag,
            logger=self.logger,
            trading_dates=trading_dates,
        )

    def _trading_calendar(self):
        return self._slot_provider.resolve_calendar(
            self.price_db_conn, self.price_db_path
        )

    def _get_previous_trading_day(self, current_date_str: str) -> Optional[str]:
        return self._slot_provider.previous_trading_day(
            current_date_str, self.price_db_conn, self.price_db_path
        )

    def _filter_tradeable_stocks(
        self,
        date_str: str,
        stock_list: List[str],
        *,
        side: str = "both",
        require_non_st: bool = True,
        entry_session_ids: Optional[Mapping[str, str]] = None,
    ) -> List[str]:
        """Filter stocks by T-day directional tradeability via ``MicrostructureSlot``."""
        def _on_conn_opened(conn: Any) -> None:
            self._price_conn_owned = True
            self.price_db_conn = conn

        return self._slot_provider.filter_tradeable_stocks(
            date_str,
            stock_list,
            side=side,
            require_non_st=require_non_st,
            price_db_conn=self.price_db_conn,
            price_db_path=self.price_db_path,
            exec_price_df=getattr(self, "_active_exec_price_df", None),
            entry_session_ids=entry_session_ids,
            on_conn_opened=_on_conn_opened,
        )

    def _log_rebalance_debug(
        self,
        date_str: str,
        prev_date_str: str,
        ranked: pd.Series,
        raw_factors_df: Optional[pd.DataFrame],
        score_series: pd.Series,
    ) -> None:
        """Write alignment diagnostic logs for rebalance dates when ``verbose_alignment`` is enabled."""
        log_rebalance_debug(
            self, date_str, prev_date_str, ranked, raw_factors_df, score_series
        )

    def close(self):
        """Close any open connections."""
        if self._factor_loader is not None:
            self._factor_loader.close()
            self._factor_loader = None

        owned_by_provider = self._slot_provider.close()
        if owned_by_provider is not None and self.price_db_conn is owned_by_provider:
            self.price_db_conn = None
            self._price_conn_owned = False

        # Close price connection if we own it
        if self._price_conn_owned and self.price_db_conn is not None:
            try:
                self.price_db_conn.close()
            except Exception:
                pass
            self.price_db_conn = None
            self._price_conn_owned = False

    def _vbt_freq_and_year_freq(
        self, index: pd.DatetimeIndex
    ) -> Tuple[str, Union[str, pd.Timedelta]]:
        """Resolve VectorBT bar frequency and annualization convention from slot/frequency."""
        del index
        vbt_freq, year_freq, _ = self._slot_provider.annualization_spec(
            self.price_db_conn, self.price_db_path
        )
        return vbt_freq, year_freq

    def _simulate_in_validated_run(
        self,
        target_weights: pd.DataFrame,
        price_aligned: pd.DataFrame,
        open_aligned: Optional[pd.DataFrame],
        use_open: bool,
    ):
        """Run ``_simulate_portfolio`` scoped to the active validated ``run_backtest`` pass."""
        self._within_run_nominal_validated = True
        self._within_run_call_seq_target_id = id(target_weights)
        try:
            return self._simulate_portfolio(
                target_weights, price_aligned, open_aligned, use_open
            )
        finally:
            self._within_run_nominal_validated = False
            self._within_run_call_seq_target_id = None

    def _simulate_portfolio(
        self,
        target_weights: pd.DataFrame,
        price_aligned: pd.DataFrame,
        open_aligned: Optional[pd.DataFrame],
        use_open: bool,
    ):
        """Run VectorBT target-value simulation or contract-level futures simulation."""
        vbt_freq, year_freq = self._vbt_freq_and_year_freq(pd.DatetimeIndex(price_aligned.index))
        in_run_target = (
            getattr(self, "_within_run_nominal_validated", False)
            and getattr(self, "_within_run_call_seq_target_id", None) == id(target_weights)
        )
        portfolio, self._futures_diagnostics = execute_portfolio_simulation(
            execution_mode=self.execution_mode, futures_config=self.futures_execution_config,
            target_weights=target_weights, price_aligned=price_aligned, open_aligned=open_aligned,
            use_open=use_open, slot=self.slot, frequency=self.frequency, init_cash=float(self.init_cash),
            buy_cost_rate=float(self.buy_cost_rate), sell_cost_rate=float(self.sell_cost_rate),
            slippage=float(self.slippage), allow_short=bool(self.allow_short), vbt_freq=vbt_freq,
            year_freq=year_freq, last_order_fees=self._last_order_fees,
            portfolio_audit_enabled=self.portfolio_audit_enabled,
            sanitize_prices_fn=sanitize_execution_prices, logger=self.logger,
            call_seq=getattr(self, "_last_call_seq", None) if in_run_target else None,
            skip_nominal_validation=in_run_target,
        )
        return portfolio

    def _compute_turnover_metrics(
        self,
        portfolio,
        exposure_by_date: Optional[Dict[Any, float]],
        *,
        orders_frame: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Best-effort annualized one-way turnover + average exposure diagnostics."""
        return compute_turnover_metrics(
            self, portfolio, exposure_by_date, orders_frame=orders_frame
        )

    def _extract_results(
        self,
        portfolio,
        exposure_by_date: Optional[Dict[Any, float]] = None,
        *,
        orders_frame: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Extract performance metrics from a VectorBT portfolio."""
        return extract_results(
            self, portfolio, exposure_by_date, orders_frame=orders_frame
        )

    def _write_return_series_artifact(self, portfolio) -> Optional[Dict[str, Any]]:
        """Write per-period portfolio returns as CSV plus metadata."""
        if not self.return_series_output_dir or not self.return_series_trial_id:
            return None
        return self._write_return_series_artifact_body(portfolio)

    def _write_portfolio_audit_artifacts(
        self,
        *,
        portfolio,
        target_values: pd.DataFrame,
        orders_frame: Optional[pd.DataFrame] = None,
    ) -> Optional[Dict[str, Any]]:
        """Export the order instructions, fills, and realized daily book."""
        return write_portfolio_audit_artifacts(
            self,
            portfolio=portfolio,
            target_values=target_values,
            orders_frame=orders_frame,
        )

    def _write_return_series_artifact_body(
        self, portfolio
    ) -> Optional[Dict[str, Any]]:
        return write_return_series_artifact_body(self, portfolio)

    def format_results(self, results: Dict[str, Any]) -> str:
        """Format results for logging. Includes all key metrics and yearly breakdown."""
        return format_backtest_results(results)
