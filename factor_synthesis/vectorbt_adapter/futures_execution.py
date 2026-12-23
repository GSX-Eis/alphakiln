"""Contract-level futures execution engine and nominal-mode roll guard.

Separates nominal-weight research simulation from contract-level futures
execution so continuous futures roots cannot silently accrue roll-gap PnL under
``execution_mode="nominal_weight"``, while ``execution_mode="futures_contract"``
models contract multipliers, integer lot rounding, margin/leverage constraints,
and close-old/open-new contract rolls on ``adjust='none'`` concrete prices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from utils.slots.contracts import InstrumentSpec, MarketSlot
from utils.time_axis import Frequency

from .portfolio_policy import is_sanitized_execution_prices
from .slot_provider import sanitize_execution_prices

from .futures import (
    FuturesAccountLedger,
    OpenPosition,
    RollSizer,
    compute_roll_carry_lots,
    round_contract_lots,
    scale_maintenance_margin_rate,
    simulate_futures_contract_portfolio as _simulate_futures_contract_portfolio,
)
from .futures.bar_prefetch import (
    resolve_bar_utc_index as _resolve_bar_utc_index,
    resolver_accepts_session_date as _resolver_accepts_session_date,
    try_resolve_active as _try_resolve_active,
    valid_positive as _valid_positive,
)
from .futures.types import (
    EXECUTION_MODES,
    INSUFFICIENT_MARGIN_POLICIES,
    LIQUIDATION_POLICIES,
    LOT_ROUNDING_MODES,
    MISSING_EXECUTION_BAR_POLICIES,
    ROLL_CLOSE_FALLBACK_POLICIES,
    ROLL_SIZING_MODES,
    TARGET_WEIGHT_BASES,
    ContinuousFuturesNominalModeError,
    FuturesExecutionConfig,
    FuturesExecutionError,
    FuturesMarginError,
    FuturesPortfolio,
    _FuturesAccountView,
    _FuturesLogsAccessor,
    _FuturesOrdersAccessor,
    _FuturesOrderValidator,
    _FuturesTradesAccessor,
    _FuturesWrapper,
    _normalize_utc_index,
    _normalize_utc_timestamp,
    _require_positive_finite,
)

try:
    import vectorbt as vbt

    _VBT_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback when vectorbt is absent
    _VBT_AVAILABLE = False
    vbt = None


def parse_futures_execution_config(config: Mapping[str, Any] | None) -> FuturesExecutionConfig:
    """Parse ``FuturesExecutionConfig`` from runner config dicts."""
    cfg = config or {}
    top_k_cfg = cfg.get("top_k_strategy") or {}
    if not isinstance(top_k_cfg, Mapping):
        raise ValueError("top_k_strategy must be a mapping")
    top_fut = cfg.get("futures_execution") or {}
    if not isinstance(top_fut, Mapping):
        raise ValueError("futures_execution must be a mapping")
    sub_fut = top_k_cfg.get("futures_execution") or {}
    if not isinstance(sub_fut, Mapping):
        raise ValueError("top_k_strategy.futures_execution must be a mapping")

    merged: Dict[str, Any] = {}
    keys = (
        "execution_mode",
        "margin_rate",
        "margin_rates",
        "maintenance_margin_rate",
        "lot_rounding",
        "leverage",
        "target_weight_basis",
        "insufficient_margin_policy",
        "liquidation_policy",
        "roll_sizing",
        "missing_execution_bar_policy",
        "roll_close_fallback_policy",
    )
    for source in (top_fut, top_k_cfg, sub_fut):
        for key in keys:
            if key in source and source[key] is not None:
                merged[key] = source[key]
    # Explicit None for maintenance_margin_rate disables it even if inherited.
    for source in (top_fut, top_k_cfg, sub_fut):
        if "maintenance_margin_rate" in source and source["maintenance_margin_rate"] is None:
            merged["maintenance_margin_rate"] = None
    return FuturesExecutionConfig(**merged)


@dataclass(frozen=True)
class ContinuousFuturesDetectionResult:
    """Result of checking whether instruments undergo continuous futures rolls."""

    rolling_instruments: Dict[str, Tuple[str, ...]]
    bar_utc_index: pd.DatetimeIndex
    execution_bars: Optional[pd.DataFrame] = None


def detect_continuous_futures_rolls(
    *,
    slot: Optional[MarketSlot],
    instruments: Sequence[str],
    index: pd.DatetimeIndex,
    frequency: str | Frequency,
) -> ContinuousFuturesDetectionResult:
    """Detect instruments that resolve to multiple concrete contracts across ``index``."""
    idx = pd.DatetimeIndex(index)
    if slot is None or not instruments or idx.empty:
        utc_empty = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        return ContinuousFuturesDetectionResult({}, utc_empty, None)

    freq_obj = frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
    bar_utc_index, _ = _resolve_bar_utc_index(slot, idx, freq_obj)

    sample_positions = sorted({0, len(bar_utc_index) // 4, len(bar_utc_index) // 2, (3 * len(bar_utc_index)) // 4, len(bar_utc_index) - 1})
    sample_times = [bar_utc_index[pos].to_pydatetime() for pos in sample_positions]

    prof = getattr(slot, "market_db_profile", None)
    needs_bar_inspection = (
        getattr(slot.bar_feed, "provider_kind", None) == "futures"
        or hasattr(slot.bar_feed, "root")
        or "futures" in tuple(getattr(prof, "asset_classes", ()) or ())
        or "futures" in str(getattr(slot, "slot_id", "")).lower()
    )
    resolved_differs: Dict[str, List[str]] = {}
    for inst in instruments:
        seen: List[str] = []
        for ts in sample_times:
            c = _try_resolve_active(slot, inst, ts)
            if c is not None:
                if c != inst:
                    needs_bar_inspection = True
                if c not in seen:
                    seen.append(c)
        if seen:
            resolved_differs[inst] = seen

    if not needs_bar_inspection:
        # Avoid extra DuckDB/CSV bar reads for standard equity/spot slots.
        return ContinuousFuturesDetectionResult({}, bar_utc_index, None)

    exec_bars: Optional[pd.DataFrame] = None
    rolling: Dict[str, Tuple[str, ...]] = {}
    try:
        exec_bars = slot.bar_feed.read_execution_bars(
            list(instruments),
            freq_obj,
            start_utc=bar_utc_index.min().to_pydatetime(),
            end_utc=bar_utc_index.max().to_pydatetime(),
        )
    except Exception:
        exec_bars = None

    if (
        exec_bars is not None
        and not exec_bars.empty
        and "concrete_instrument_id" in exec_bars.columns
    ):
        ordered = exec_bars.sort_values(["timestamp_utc", "instrument_id"])
        for inst, grp in ordered.groupby("instrument_id", sort=False):
            contracts = tuple(dict.fromkeys(str(v) for v in grp["concrete_instrument_id"].dropna()))
            if len(contracts) > 1:
                rolling[str(inst)] = contracts

    # Fallback / supplement via resolve_active_contract across all bar timestamps
    for inst in instruments:
        if inst in rolling:
            continue
        sample_contracts = resolved_differs.get(inst, [])
        if any(c != inst for c in sample_contracts):
            contracts_all: List[str] = []
            for ts in bar_utc_index:
                c = _try_resolve_active(slot, inst, ts.to_pydatetime())
                if c is not None and c not in contracts_all:
                    contracts_all.append(c)
            if len(contracts_all) > 1:
                rolling[str(inst)] = tuple(contracts_all)

    return ContinuousFuturesDetectionResult(rolling, bar_utc_index, exec_bars)


def validate_nominal_execution_mode(
    *,
    execution_mode: str,
    slot: Optional[MarketSlot],
    instruments: Sequence[str],
    index: pd.DatetimeIndex,
    frequency: str | Frequency,
) -> None:
    """Fail fast when ``nominal_weight`` mode is used on rolling continuous futures."""
    if execution_mode != "nominal_weight":
        return
    detection = detect_continuous_futures_rolls(
        slot=slot,
        instruments=instruments,
        index=index,
        frequency=frequency,
    )
    if detection.rolling_instruments:
        detail = "; ".join(
            f"{inst} -> {list(contracts)}"
            for inst, contracts in sorted(detection.rolling_instruments.items())
        )
        raise ContinuousFuturesNominalModeError(
            "execution_mode='nominal_weight' cannot backtest rolling continuous futures "
            f"across contract rolls because spliced price jumps distort PnL ({detail}). "
            "Use execution_mode='futures_contract' for contract-level futures simulation "
            "or pass concrete non-rolling contracts."
        )


_OpenPosition = OpenPosition
_compute_roll_carry_lots = compute_roll_carry_lots


def simulate_futures_contract_portfolio(
    *,
    target_weights: Optional[pd.DataFrame] = None,
    price_aligned: pd.DataFrame,
    open_aligned: Optional[pd.DataFrame],
    use_open: bool,
    slot: Optional[MarketSlot],
    frequency: str,
    init_cash: float,
    buy_cost_rate: float,
    sell_cost_rate: float,
    slippage: float,
    config: FuturesExecutionConfig,
    allow_short: bool = True,
    target_value_mode: Literal["target_weight", "target_notional"] = "target_weight",
    instrument_specs: Optional[Mapping[str, InstrumentSpec]] = None,
    vbt_freq: str = "1D",
    year_freq: Union[str, pd.Timedelta] = "252D",
    logger: Optional[logging.Logger] = None,
    policy: Optional[Any] = None,
    policy_ctx: Optional[Any] = None,
    exposure_by_date: Optional[Dict[Any, float]] = None,
) -> Tuple[FuturesPortfolio, Dict[str, Any]]:
    """Delegate contract-level futures simulation to ``futures.simulator``."""
    return _simulate_futures_contract_portfolio(
        target_weights=target_weights,
        price_aligned=price_aligned,
        open_aligned=open_aligned,
        use_open=use_open,
        slot=slot,
        frequency=frequency,
        init_cash=init_cash,
        buy_cost_rate=buy_cost_rate,
        sell_cost_rate=sell_cost_rate,
        slippage=slippage,
        config=config,
        allow_short=allow_short,
        target_value_mode=target_value_mode,
        instrument_specs=instrument_specs,
        vbt_freq=vbt_freq,
        year_freq=year_freq,
        logger=logger,
        policy=policy,
        policy_ctx=policy_ctx,
        exposure_by_date=exposure_by_date,
    )


def execute_portfolio_simulation(
    *,
    execution_mode: str,
    futures_config: FuturesExecutionConfig,
    target_weights: Optional[pd.DataFrame],
    price_aligned: pd.DataFrame,
    open_aligned: Optional[pd.DataFrame],
    use_open: bool,
    slot: Optional[MarketSlot],
    frequency: str,
    init_cash: float,
    buy_cost_rate: float,
    sell_cost_rate: float,
    slippage: float,
    allow_short: bool,
    vbt_freq: str,
    year_freq: Union[str, pd.Timedelta],
    last_order_fees: Optional[pd.DataFrame],
    portfolio_audit_enabled: bool,
    sanitize_prices_fn: Any,
    logger: Optional[logging.Logger] = None,
    policy: Optional[Any] = None,
    policy_ctx: Optional[Any] = None,
    exposure_by_date: Optional[Dict[Any, float]] = None,
    call_seq: Optional[np.ndarray] = None,
    skip_nominal_validation: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Dispatch simulation between VectorBT nominal target-value and futures contract mode."""
    if not skip_nominal_validation:
        validate_nominal_execution_mode(
            execution_mode=execution_mode,
            slot=slot,
            instruments=[str(c) for c in price_aligned.columns],
            index=pd.DatetimeIndex(price_aligned.index),
            frequency=frequency,
        )
    if execution_mode == "futures_contract":
        return simulate_futures_contract_portfolio(
            target_weights=target_weights,
            price_aligned=price_aligned,
            open_aligned=open_aligned,
            use_open=use_open,
            slot=slot,
            frequency=frequency,
            init_cash=float(init_cash),
            buy_cost_rate=float(buy_cost_rate),
            sell_cost_rate=float(sell_cost_rate),
            slippage=float(slippage),
            config=futures_config,
            allow_short=bool(allow_short),
            vbt_freq=vbt_freq,
            year_freq=year_freq,
            logger=logger,
            policy=policy,
            policy_ctx=policy_ctx,
            exposure_by_date=exposure_by_date,
        )

    if target_weights is None:
        raise ValueError("target_weights is required for nominal_weight execution")

    fees_arg: Any = buy_cost_rate
    if (
        buy_cost_rate != sell_cost_rate
        and last_order_fees is not None
        and last_order_fees.shape == target_weights.shape
        and last_order_fees.index.equals(target_weights.index)
        and last_order_fees.columns.equals(target_weights.columns)
    ):
        fees_arg = last_order_fees
    call_seq_arg: Any = "auto"
    fees_mismatch = buy_cost_rate != sell_cost_rate and fees_arg is buy_cost_rate
    if call_seq is not None and not fees_mismatch:
        call_seq_arr = np.asarray(call_seq)
        if (
            call_seq_arr.ndim == 2
            and call_seq_arr.shape == target_weights.shape
            and call_seq_arr.shape == price_aligned.shape
            and np.issubdtype(call_seq_arr.dtype, np.integer)
            and not np.issubdtype(call_seq_arr.dtype, np.bool_)
        ):
            call_seq_arg = np.require(
                call_seq_arr, dtype=np.int64, requirements=["A", "O", "W", "F"]
            )
    kwargs: Dict[str, Any] = {
        "close": price_aligned,
        "size": target_weights,
        "size_type": "targetvalue",
        "fees": fees_arg,
        "slippage": slippage,
        "cash_sharing": True,
        "call_seq": call_seq_arg,
        "freq": vbt_freq,
        "init_cash": init_cash,
        "log": portfolio_audit_enabled,
    }
    if use_open:
        if (
            open_aligned is not None
            and sanitize_prices_fn is sanitize_execution_prices
            and is_sanitized_execution_prices(open_aligned)
        ):
            kwargs["price"] = open_aligned
        else:
            kwargs["price"] = sanitize_prices_fn(open_aligned)
    if allow_short:
        kwargs["direction"] = "both"
    return vbt.Portfolio.from_orders(**kwargs), {}
