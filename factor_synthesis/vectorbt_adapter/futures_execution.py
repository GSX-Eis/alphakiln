"""Contract-level futures execution engine and nominal-mode roll guard.

Separates nominal-weight research simulation from contract-level futures
execution so continuous futures roots cannot silently accrue roll-gap PnL under
``execution_mode="nominal_weight"``, while ``execution_mode="futures_contract"``
models contract multipliers, integer lot rounding, margin/leverage constraints,
and close-old/open-new contract rolls on ``adjust='none'`` concrete prices.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import logging
import math
from numbers import Real
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from utils.session_calendar import SessionCalendar
from utils.slots.contracts import InstrumentSpec, MarketSlot
from utils.time_axis import BarSchedule, Frequency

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

try:
    import vectorbt as vbt

    _VBT_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback when vectorbt is absent
    _VBT_AVAILABLE = False
    vbt = None


EXECUTION_MODES: tuple[str, ...] = ("nominal_weight", "futures_contract")
LOT_ROUNDING_MODES: tuple[str, ...] = ("floor", "nearest")
INSUFFICIENT_MARGIN_POLICIES: tuple[str, ...] = ("clip", "raise")
LIQUIDATION_POLICIES: tuple[str, ...] = ("liquidate", "record", "raise")
ROLL_SIZING_MODES: tuple[str, ...] = ("same_lots", "match_notional")
TARGET_WEIGHT_BASES: tuple[str, ...] = ("notional", "margin")
MISSING_EXECUTION_BAR_POLICIES: tuple[str, ...] = ("raise", "hold")
ROLL_CLOSE_FALLBACK_POLICIES: tuple[str, ...] = ("raise", "last_close")


class FuturesExecutionError(ValueError):
    """Base error for futures contract execution and nominal-mode guards."""


class ContinuousFuturesNominalModeError(FuturesExecutionError):
    """Raised when continuous rolling futures run under nominal_weight mode."""


class FuturesMarginError(FuturesExecutionError):
    """Raised when margin requirements or maintenance thresholds fail."""


def _require_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return out


@dataclass(frozen=True)
class FuturesExecutionConfig:
    """Configuration for futures execution mode and margin/lot semantics."""

    execution_mode: Literal["nominal_weight", "futures_contract"] = "nominal_weight"
    margin_rate: float = 1.0
    margin_rates: Mapping[str, float] = field(default_factory=dict)
    maintenance_margin_rate: float | None = None
    lot_rounding: Literal["floor", "nearest"] = "floor"
    leverage: float = 1.0
    target_weight_basis: Literal["notional", "margin"] = "notional"
    insufficient_margin_policy: Literal["clip", "raise"] = "clip"
    liquidation_policy: Literal["liquidate", "record", "raise"] = "liquidate"
    roll_sizing: Literal["same_lots", "match_notional"] = "same_lots"
    missing_execution_bar_policy: Literal["raise", "hold"] = "raise"
    roll_close_fallback_policy: Literal["raise", "last_close"] = "raise"

    def __post_init__(self) -> None:
        if self.execution_mode not in EXECUTION_MODES:
            raise ValueError(
                f"execution_mode must be one of {EXECUTION_MODES}, got {self.execution_mode!r}"
            )
        margin_rate = _require_positive_finite(self.margin_rate, "margin_rate")
        object.__setattr__(self, "margin_rate", margin_rate)

        if not isinstance(self.margin_rates, Mapping):
            raise ValueError("margin_rates must be a mapping")
        clean_rates: Dict[str, float] = {}
        for key, val in self.margin_rates.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("margin_rates keys must be non-empty strings")
            clean_rates[key] = _require_positive_finite(val, f"margin_rates[{key!r}]")
        object.__setattr__(self, "margin_rates", clean_rates)

        if self.maintenance_margin_rate is not None:
            maint = _require_positive_finite(
                self.maintenance_margin_rate, "maintenance_margin_rate"
            )
            if maint > margin_rate:
                raise ValueError(
                    f"maintenance_margin_rate ({maint}) must not exceed initial margin_rate ({margin_rate})"
                )
            object.__setattr__(self, "maintenance_margin_rate", maint)

        if self.lot_rounding not in LOT_ROUNDING_MODES:
            raise ValueError(
                f"lot_rounding must be one of {LOT_ROUNDING_MODES}, got {self.lot_rounding!r}"
            )
        object.__setattr__(
            self, "leverage", _require_positive_finite(self.leverage, "leverage")
        )
        if self.target_weight_basis not in TARGET_WEIGHT_BASES:
            raise ValueError(
                f"target_weight_basis must be one of {TARGET_WEIGHT_BASES}, got {self.target_weight_basis!r}"
            )
        if self.insufficient_margin_policy not in INSUFFICIENT_MARGIN_POLICIES:
            raise ValueError(
                f"insufficient_margin_policy must be one of {INSUFFICIENT_MARGIN_POLICIES}, "
                f"got {self.insufficient_margin_policy!r}"
            )
        if self.liquidation_policy not in LIQUIDATION_POLICIES:
            raise ValueError(
                f"liquidation_policy must be one of {LIQUIDATION_POLICIES}, "
                f"got {self.liquidation_policy!r}"
            )
        if self.roll_sizing not in ROLL_SIZING_MODES:
            raise ValueError(
                f"roll_sizing must be one of {ROLL_SIZING_MODES}, got {self.roll_sizing!r}"
            )
        if self.missing_execution_bar_policy not in MISSING_EXECUTION_BAR_POLICIES:
            raise ValueError(
                f"missing_execution_bar_policy must be one of {MISSING_EXECUTION_BAR_POLICIES}, "
                f"got {self.missing_execution_bar_policy!r}"
            )
        if self.roll_close_fallback_policy not in ROLL_CLOSE_FALLBACK_POLICIES:
            raise ValueError(
                f"roll_close_fallback_policy must be one of {ROLL_CLOSE_FALLBACK_POLICIES}, "
                f"got {self.roll_close_fallback_policy!r}"
            )

    def margin_rate_for(self, instrument_id: str, concrete_contract: str | None = None) -> float:
        if concrete_contract is not None and concrete_contract in self.margin_rates:
            return float(self.margin_rates[concrete_contract])
        if instrument_id in self.margin_rates:
            return float(self.margin_rates[instrument_id])
        return float(self.margin_rate)

    def maintenance_margin_rate_for(
        self, instrument_id: str, concrete_contract: str | None = None
    ) -> float | None:
        if self.maintenance_margin_rate is None:
            return None
        if not self.margin_rates:
            return float(self.maintenance_margin_rate)
        return scale_maintenance_margin_rate(
            initial_margin_rate=self.margin_rate_for(instrument_id, concrete_contract),
            base_margin_rate=self.margin_rate,
            maintenance_margin_rate=self.maintenance_margin_rate,
        )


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

    needs_bar_inspection = slot.slot_id in ("cn_futures", "global_futures") or hasattr(
        slot.bar_feed, "root"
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


class _FuturesOrdersAccessor:
    def __init__(self, records: pd.DataFrame) -> None:
        self.records_readable = records


class _FuturesTradesAccessor:
    def __init__(self, records: pd.DataFrame, total_count: int, win_rate: float) -> None:
        self.records_readable = records
        self._total_count = int(total_count)
        self._win_rate = float(win_rate)

    def count(self) -> int:
        return self._total_count

    def win_rate(self) -> float:
        return self._win_rate


class _FuturesLogsAccessor:
    def __init__(self, records: pd.DataFrame) -> None:
        self.records_readable = records


class _FuturesWrapper:
    def __init__(self, index: pd.DatetimeIndex, columns: pd.Index) -> None:
        self.index = index
        self.columns = columns


class FuturesPortfolio:
    """VectorBT-compatible Portfolio facade returned by contract-level futures simulation."""

    def __init__(
        self,
        *,
        equity: pd.Series,
        returns: pd.Series,
        asset_values: pd.DataFrame,
        orders: pd.DataFrame,
        trades: pd.DataFrame,
        trade_count: int,
        win_rate: float,
        logs: pd.DataFrame,
        init_cash: float,
        vbt_freq: str,
        year_freq: Union[str, pd.Timedelta],
        lots_history: pd.DataFrame,
        margin_used: pd.Series,
        margin_utilization: pd.Series,
        roll_events: List[Dict[str, Any]],
        liquidation_events: List[Dict[str, Any]],
        diagnostics: Dict[str, Any],
    ) -> None:
        self._equity = equity
        self._returns = returns
        self._asset_values = asset_values
        self._init_cash = float(init_cash)
        self._vbt_freq = vbt_freq
        self._default_year_freq = year_freq
        self.wrapper = _FuturesWrapper(
            pd.DatetimeIndex(equity.index), pd.Index(asset_values.columns)
        )
        self.orders = _FuturesOrdersAccessor(orders)
        self.trades = _FuturesTradesAccessor(trades, trade_count, win_rate)
        self.logs = _FuturesLogsAccessor(logs)
        self.lots_history = lots_history
        self.margin_used = margin_used
        self.margin_utilization = margin_utilization
        self.roll_events = roll_events
        self.liquidation_events = liquidation_events
        self.diagnostics = diagnostics

    def value(self) -> pd.Series:
        return self._equity.copy()

    def returns(self) -> pd.Series:
        return self._returns.copy()

    def asset_value(self, group_by: bool = False) -> Union[pd.DataFrame, pd.Series]:
        if group_by:
            return self._asset_values.sum(axis=1)
        return self._asset_values.copy()

    def _accessor(self, year_freq: Any = None) -> Any:
        if not _VBT_AVAILABLE:
            return None
        yf = self._default_year_freq if year_freq is None else year_freq
        return self._returns.vbt.returns(freq=self._vbt_freq, year_freq=yf)

    def _ann_factor(self, year_freq: Any = None) -> float:
        yf = self._default_year_freq if year_freq is None else year_freq
        if isinstance(yf, pd.Timedelta):
            bar_td = pd.to_timedelta(self._vbt_freq) if self._vbt_freq != "1M" else pd.Timedelta(days=30)
            return float(yf / bar_td) if bar_td.total_seconds() > 0 else 252.0
        if isinstance(yf, str) and yf.endswith("D"):
            return float(yf[:-1])
        if isinstance(yf, str) and yf.endswith("W"):
            return float(yf[:-1])
        return 252.0

    def total_return(self) -> float:
        if self._equity.empty or self._init_cash <= 0.0:
            return 0.0
        return float(self._equity.iloc[-1] / self._init_cash - 1.0)

    def annualized_return(self, year_freq: Any = None) -> float:
        acc = self._accessor(year_freq)
        if acc is not None:
            try:
                return float(acc.annualized())
            except Exception:
                pass
        n = max(len(self._returns), 1)
        ann = self._ann_factor(year_freq)
        tot = self.total_return()
        if 1.0 + tot <= 0.0:
            return -1.0
        return float((1.0 + tot) ** (ann / n) - 1.0)

    def sharpe_ratio(self, year_freq: Any = None) -> float:
        acc = self._accessor(year_freq)
        if acc is not None:
            try:
                return float(acc.sharpe_ratio())
            except Exception:
                pass
        std = float(self._returns.std(ddof=1)) if len(self._returns) > 1 else 0.0
        if std <= 0.0 or not math.isfinite(std):
            return float("nan")
        return float(self._returns.mean() / std * math.sqrt(self._ann_factor(year_freq)))

    def max_drawdown(self) -> float:
        acc = self._accessor()
        if acc is not None:
            try:
                return float(acc.max_drawdown())
            except Exception:
                pass
        if self._equity.empty:
            return 0.0
        peak = self._equity.cummax()
        dd = self._equity / peak.where(peak > 0, np.nan) - 1.0
        val = float(dd.min())
        return val if math.isfinite(val) else 0.0

    def calmar_ratio(self, year_freq: Any = None) -> float:
        acc = self._accessor(year_freq)
        if acc is not None:
            try:
                return float(acc.calmar_ratio())
            except Exception:
                pass
        mdd = abs(self.max_drawdown())
        if mdd <= 0.0:
            return float("nan")
        return float(self.annualized_return(year_freq) / mdd)

    def sortino_ratio(self, year_freq: Any = None) -> float:
        acc = self._accessor(year_freq)
        if acc is not None:
            try:
                return float(acc.sortino_ratio())
            except Exception:
                pass
        downside = np.minimum(self._returns.to_numpy(dtype=float), 0.0)
        dd_dev = float(np.sqrt(np.mean(downside ** 2)))
        if dd_dev <= 0.0:
            return float("nan")
        return float(self._returns.mean() / dd_dev * math.sqrt(self._ann_factor(year_freq)))

    def annual_returns(self) -> pd.Series:
        acc = self._accessor()
        if acc is not None:
            try:
                res = acc.annual()
                if isinstance(res, pd.Series) and not res.empty:
                    return res
            except Exception:
                pass
        if self._returns.empty:
            return pd.Series(dtype=float)
        years = pd.DatetimeIndex(self._returns.index).year
        grouped = (1.0 + self._returns).groupby(years).prod() - 1.0
        return grouped


def _normalize_utc_timestamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Expected non-null timestamp, got {value!r}")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC").as_unit("ns")
    return ts.tz_convert("UTC").as_unit("ns")


def _normalize_utc_index(values: Any) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(values)
    if idx.tz is None:
        return idx.tz_localize("UTC").as_unit("ns")
    return idx.tz_convert("UTC").as_unit("ns")


class _FuturesOrderValidator:
    """Unified order tradability verification layer backed by ``MicrostructureSlot``."""

    def __init__(
        self,
        *,
        slot: Optional[MarketSlot],
        bar_utc_index: pd.DatetimeIndex,
        session_ids: Mapping[Tuple[int, str], str],
        frequency: Optional[Union[str, Frequency]] = None,
        default_execution_price_field: Literal["open", "close"] = "close",
    ) -> None:
        if default_execution_price_field not in ("open", "close"):
            raise ValueError(
                f"Unsupported default_execution_price_field: {default_execution_price_field!r}"
            )
        freq_obj = (
            Frequency.parse("1d")
            if frequency is None
            else (frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency))
        )
        if not freq_obj.is_valid:
            raise ValueError(f"Invalid frequency: {frequency!r}")
        self._slot = slot
        self._bar_utc_index = bar_utc_index
        self._session_ids = session_ids
        self._freq_obj = freq_obj
        self._default_execution_price_field: Literal["open", "close"] = (
            default_execution_price_field
        )
        self._view = getattr(slot.bar_feed, "view", "ETH") if slot is not None else "ETH"
        self._bucket_strategy_cache: Dict[str, Optional[str]] = {}
        self._schedule_cache: Dict[Optional[str], BarSchedule] = {}
        self._session_slots_cache: Dict[Tuple[Optional[str], str], pd.DataFrame] = {}
        self._weekly_first_in_week: Optional[pd.Series] = None
        self._intraday_grid_cache: Dict[
            Tuple[Optional[str], str], Tuple[pd.DatetimeIndex, pd.DatetimeIndex]
        ] = {}
        self._exec_context_cache: Dict[Tuple[int, str, str], Tuple[pd.Timestamp, str]] = {}
        self._mask_cache: Dict[Tuple[int, str, str, str, str, bool], bool] = {}

    @property
    def default_execution_price_field(self) -> Literal["open", "close"]:
        return self._default_execution_price_field

    def _normalize_price_field(
        self, execution_price_field: Optional[str]
    ) -> Literal["open", "close"]:
        field = (
            self._default_execution_price_field
            if execution_price_field is None
            else execution_price_field
        )
        if field not in ("open", "close"):
            raise ValueError(f"Unsupported execution_price_field: {field!r}")
        return field  # type: ignore[return-value]

    def _resolve_bucket_strategy(self, inst: str) -> Optional[str]:
        if inst in self._bucket_strategy_cache:
            return self._bucket_strategy_cache[inst]
        assert self._slot is not None
        feed = self._slot.bar_feed
        cal = self._slot.calendar
        strategy = getattr(feed, "bucket_strategy", None)
        if strategy is None:
            if self._freq_obj.kind == "session":
                strategy = "session"
            elif getattr(cal, "is_domestic_futures", False) and self._freq_obj.kind != "week":
                from utils.factor_core.bar_bridge import _bucket_strategy

                try:
                    strategy = _bucket_strategy(feed, self._freq_obj, inst)
                except Exception:
                    strategy = None
        self._bucket_strategy_cache[inst] = strategy
        return strategy

    def _call_session_at(
        self,
        cal: Any,
        ts: pd.Timestamp,
        frequency: Optional[Union[str, Frequency]] = None,
    ) -> Any:
        py_dt = ts.to_pydatetime()
        try:
            return cal.session_at(py_dt, self._view, frequency=frequency)
        except TypeError:
            try:
                return cal.session_at(py_dt, self._view)
            except TypeError:
                try:
                    return cal.session_at(py_dt)
                except Exception:
                    return None
        except Exception:
            return None

    def _call_bar_grid(
        self,
        cal: Any,
        frequency: Union[str, Frequency],
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        strategy: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        base: Dict[str, Any] = {}
        if start is not None:
            base["start"] = start
        if end is not None:
            base["end"] = end
        kwargs_list: List[Dict[str, Any]] = []
        if strategy is not None:
            kwargs_list.append({**base, "view": self._view, "bucket_strategy": strategy})
        kwargs_list.append({**base, "view": self._view})
        kwargs_list.append(dict(base))
        for kwargs in kwargs_list:
            try:
                return cal.bar_grid(frequency, **kwargs)
            except TypeError:
                continue
            except Exception:
                return None
        return None

    def _resolve_from_session_calendar(
        self,
        *,
        cal: SessionCalendar,
        bar_ts: pd.Timestamp,
        session_id: str,
        inst: str,
        execution_price_field: str,
    ) -> Optional[Tuple[pd.Timestamp, str]]:
        strategy = self._resolve_bucket_strategy(inst)
        schedule = self._schedule_cache.get(strategy)
        if schedule is None:
            try:
                schedule = BarSchedule(
                    cal, self._freq_obj, view=self._view, bucket_strategy=strategy
                )
            except Exception:
                return None
            self._schedule_cache[strategy] = schedule

        slot_key = (strategy, session_id)
        slots = self._session_slots_cache.get(slot_key)
        if slots is None:
            try:
                slots = schedule.for_session(session_id)
            except Exception:
                return None
            self._session_slots_cache[slot_key] = slots

        if slots.empty:
            if self._freq_obj.kind == "week":
                try:
                    week = cal._week_on(session_id, self._view)
                except Exception:
                    week = []
                if week:
                    target_session = week[0] if execution_price_field == "open" else week[-1]
                    target_ts = (
                        target_session.segments[0][0]
                        if execution_price_field == "open"
                        else target_session.segments[-1][1]
                    )
                    return _normalize_utc_timestamp(target_ts), str(target_session.session_date)
            return None

        if self._freq_obj.kind == "intraday":
            starts = _normalize_utc_index(slots["start_utc"])
            ends = _normalize_utc_index(slots["end_utc"])
            matches = np.flatnonzero(starts == bar_ts)
            if len(matches) == 0:
                matches = np.flatnonzero(ends == bar_ts)
            if len(matches) == 0:
                return None
            row_idx = int(matches[0])
            exec_ts = starts[row_idx] if execution_price_field == "open" else ends[row_idx]
            slot_sid = str(slots["session_id"].iloc[row_idx])
            if execution_price_field == "open":
                sess = self._call_session_at(cal, exec_ts)
                if sess is not None and getattr(sess, "session_date", None):
                    return exec_ts, str(sess.session_date)
            return exec_ts, slot_sid

        col = "start_utc" if execution_price_field == "open" else "end_utc"
        exec_ts = _normalize_utc_timestamp(slots[col].iloc[0])
        slot_sid = str(slots["session_id"].iloc[0])
        if self._freq_obj.kind == "week":
            try:
                week = cal._week_on(session_id, self._view)
            except Exception:
                week = []
            if week:
                target_session = week[0] if execution_price_field == "open" else week[-1]
                return exec_ts, str(target_session.session_date)
        if execution_price_field == "open":
            sess = self._call_session_at(cal, exec_ts)
            if sess is not None and getattr(sess, "session_date", None):
                return exec_ts, str(sess.session_date)
        return exec_ts, slot_sid

    def _resolve_from_calendar_protocol(
        self,
        *,
        cal: Any,
        bar_ts: pd.Timestamp,
        session_id: str,
        inst: str,
        execution_price_field: str,
    ) -> Optional[Tuple[pd.Timestamp, str]]:
        session = self._call_session_at(cal, bar_ts, frequency=self._freq_obj)
        if session is None and self._freq_obj.kind in ("session", "week"):
            anchor_grid = self._call_bar_grid(
                cal, self._freq_obj.canonical or "1d", start=session_id, end=session_id
            )
            if anchor_grid is not None and not anchor_grid.empty and "session_id" in anchor_grid.columns:
                matched = anchor_grid.loc[anchor_grid["session_id"].astype(str) == str(session_id)]
                if not matched.empty:
                    anchor_ts = _normalize_utc_timestamp(matched["timestamp_utc"].iloc[0])
                    session = self._call_session_at(cal, anchor_ts, frequency=self._freq_obj)
        if session is None or not getattr(session, "segments", None):
            return None
        resolved_sid = str(getattr(session, "session_date", session_id))
        if resolved_sid != str(session_id):
            return None

        if self._freq_obj.kind == "intraday":
            strategy = self._resolve_bucket_strategy(inst)
            cache_key = (strategy, session_id)
            cached_grid = self._intraday_grid_cache.get(cache_key)
            if cached_grid is None:
                grid = self._call_bar_grid(
                    cal,
                    self._freq_obj,
                    start=session_id,
                    end=session_id,
                    strategy=strategy,
                )
                if grid is None or grid.empty or "session_id" not in grid.columns:
                    return None
                rows = grid.loc[grid["session_id"].astype(str) == str(session_id)]
                if rows.empty:
                    return None
                opens = _normalize_utc_index(rows["timestamp_utc"])
                close_end = _normalize_utc_timestamp(session.segments[-1][1])
                break_opens = [
                    _normalize_utc_timestamp(opening) for opening, _ in session.segments[1:]
                ]
                break_closes = [
                    _normalize_utc_timestamp(closing) for _, closing in session.segments[:-1]
                ]
                closes = opens[1:].append(pd.DatetimeIndex([close_end]))
                if break_opens:
                    breaks = pd.Series(break_closes, index=break_opens)
                    closes = _normalize_utc_index(
                        breaks.reindex(closes).fillna(closes.to_series(index=closes))
                    )
                cached_grid = (opens, closes)
                self._intraday_grid_cache[cache_key] = cached_grid
            opens, closes = cached_grid
            matches = np.flatnonzero(opens == bar_ts)
            if len(matches) == 0:
                matches = np.flatnonzero(closes == bar_ts)
            if len(matches) == 0:
                return None
            row_idx = int(matches[0])
            exec_ts = opens[row_idx] if execution_price_field == "open" else closes[row_idx]
            return exec_ts, resolved_sid

        if self._freq_obj.kind == "week":
            if execution_price_field == "close":
                return _normalize_utc_timestamp(session.segments[-1][1]), resolved_sid
            if self._weekly_first_in_week is None:
                daily = self._call_bar_grid(cal, "1d")
                if daily is None or daily.empty:
                    return None
                weeks = pd.to_datetime(daily["session_id"]).dt.to_period("W-SUN")
                self._weekly_first_in_week = daily.groupby(weeks)["timestamp_utc"].first()
            week_period = pd.Period(session_id, freq="W-SUN")
            if week_period not in self._weekly_first_in_week.index:
                return None
            day_key = _normalize_utc_timestamp(self._weekly_first_in_week.loc[week_period])
            opening_session = self._call_session_at(cal, day_key, frequency="1d")
            if opening_session is None or not getattr(opening_session, "segments", None):
                return None
            exec_ts = _normalize_utc_timestamp(opening_session.segments[0][0])
            open_sid = getattr(opening_session, "session_date", None)
            if open_sid:
                return exec_ts, str(open_sid)
            fallback_sess = self._call_session_at(cal, exec_ts)
            if fallback_sess is not None and getattr(fallback_sess, "session_date", None):
                return exec_ts, str(fallback_sess.session_date)
            return exec_ts, resolved_sid

        target = (
            session.segments[0][0]
            if execution_price_field == "open"
            else session.segments[-1][1]
        )
        return _normalize_utc_timestamp(target), resolved_sid

    def _resolve_execution_context(
        self,
        *,
        bar_idx: int,
        inst: str,
        execution_price_field: str,
    ) -> Tuple[pd.Timestamp, str]:
        """Resolve authoritative ``(exec_ts_utc, exec_session_id)`` for an order."""
        cache_key = (bar_idx, inst, execution_price_field)
        cached = self._exec_context_cache.get(cache_key)
        if cached is not None:
            return cached

        bar_ts = _normalize_utc_timestamp(self._bar_utc_index[bar_idx])
        bar_session_id = str(self._session_ids.get((bar_idx, inst), bar_ts.strftime("%Y-%m-%d")))
        if self._slot is None:
            out = (bar_ts, bar_session_id)
            self._exec_context_cache[cache_key] = out
            return out

        cal = self._slot.calendar
        if isinstance(cal, SessionCalendar) and hasattr(cal, "_intervals"):
            resolved = self._resolve_from_session_calendar(
                cal=cal,
                bar_ts=bar_ts,
                session_id=bar_session_id,
                inst=inst,
                execution_price_field=execution_price_field,
            )
        else:
            resolved = self._resolve_from_calendar_protocol(
                cal=cal,
                bar_ts=bar_ts,
                session_id=bar_session_id,
                inst=inst,
                execution_price_field=execution_price_field,
            )

        if resolved is not None:
            out = resolved
        else:
            fallback_sess = (
                self._call_session_at(cal, bar_ts, frequency=self._freq_obj)
                or self._call_session_at(cal, bar_ts)
            )
            if fallback_sess is not None and getattr(fallback_sess, "session_date", None):
                out = (bar_ts, str(fallback_sess.session_date))
            else:
                out = (bar_ts, bar_session_id)
        self._exec_context_cache[cache_key] = out
        return out

    def _resolve_execution_timestamp(
        self,
        *,
        bar_idx: int,
        inst: str,
        execution_price_field: str,
    ) -> pd.Timestamp:
        exec_ts, _ = self._resolve_execution_context(
            bar_idx=bar_idx,
            inst=inst,
            execution_price_field=execution_price_field,
        )
        return exec_ts

    def is_mask_tradable(
        self,
        *,
        bar_idx: int,
        inst: str,
        contract: str,
        side: str,
        price: Optional[float] = None,
        execution_price_field: Optional[str] = None,
        reduce_only: bool = False,
    ) -> bool:
        """Query ``slot.microstructure.tradability_mask`` uniformly across all order types."""
        if self._slot is None:
            return True
        if side not in ("buy", "sell", "hold", "both"):
            raise ValueError(f"Unsupported futures order side: {side!r}")
        price_field = self._normalize_price_field(execution_price_field)
        reduce_only_flag = bool(reduce_only)
        if side == "both":
            return self.is_mask_tradable(
                bar_idx=bar_idx,
                inst=inst,
                contract=contract,
                side="buy",
                price=price,
                execution_price_field=price_field,
                reduce_only=reduce_only_flag,
            ) and self.is_mask_tradable(
                bar_idx=bar_idx,
                inst=inst,
                contract=contract,
                side="sell",
                price=price,
                execution_price_field=price_field,
                reduce_only=reduce_only_flag,
            )

        cache_key = (bar_idx, inst, contract, side, price_field, reduce_only_flag)
        if cache_key in self._mask_cache:
            return self._mask_cache[cache_key]

        exec_ts, session_id = self._resolve_execution_context(
            bar_idx=bar_idx, inst=inst, execution_price_field=price_field
        )

        grid_data: Dict[str, Any] = {
            "instrument_id": [contract],
            "timestamp_utc": pd.DatetimeIndex([exec_ts], tz="UTC"),
            "session_id": [session_id],
            "execution_price_field": [price_field],
        }
        if side in ("buy", "sell"):
            grid_data["side"] = [side]
        if reduce_only_flag:
            grid_data["reduce_only"] = [True]
        if price is not None and math.isfinite(price) and price > 0.0:
            grid_data["close"] = [float(price)]
        grid = pd.DataFrame(grid_data)

        mask = self._slot.microstructure.tradability_mask(grid, instrument_id=contract)
        if mask is None or mask.empty:
            allowed = False
        else:
            val = mask.iloc[0]
            allowed = False if pd.isna(val) else bool(val)
        self._mask_cache[cache_key] = allowed
        return allowed

    def validate_order(
        self,
        *,
        bar_idx: int,
        inst: str,
        contract: str,
        side: str,
        price: Optional[float],
        execution_price_field: Optional[str] = None,
        reduce_only: bool = False,
    ) -> Tuple[bool, str]:
        """Validate both tradability mask and physical execution price availability."""
        if not self.is_mask_tradable(
            bar_idx=bar_idx,
            inst=inst,
            contract=contract,
            side=side,
            price=price,
            execution_price_field=execution_price_field,
            reduce_only=reduce_only,
        ):
            return False, "tradability_mask_blocked"
        if price is None or not math.isfinite(price) or price <= 0.0:
            return False, "missing_execution_price"
        return True, "ok"


_compute_roll_carry_lots = compute_roll_carry_lots


class _FuturesAccountView:
    """Live single-account state adapter exposing real futures state to ``SharedPortfolioPolicy``."""

    def __init__(
        self,
        *,
        bar_idx: int,
        equity: float,
        positions: Dict[str, _OpenPosition],
        pending_rolls: Dict[str, Dict[str, Any]],
        pending_liquidations: Set[str],
        active_contract: Mapping[Tuple[int, str], str],
        missing_bar_insts: Set[str],
        exec_price_fn: Callable[[int, str], Optional[float]],
        last_contract_close: Mapping[str, float],
        validator: _FuturesOrderValidator,
        config: FuturesExecutionConfig,
        get_spec_fn: Callable[[str], InstrumentSpec],
        buy_cost_rate: float,
        sell_cost_rate: float,
        slippage: float,
        roll_exit_prices: Optional[Mapping[str, Tuple[Optional[float], bool]]] = None,
        rolled_from: Optional[Mapping[str, Mapping[str, Any]]] = None,
        roll_sizer: Optional[RollSizer] = None,
    ) -> None:
        self._bar_idx = bar_idx
        self._equity = float(equity)
        self._positions = positions
        self._pending_rolls = pending_rolls
        self._pending_liquidations = pending_liquidations
        self._active_contract = active_contract
        self._missing_bar_insts = missing_bar_insts
        self._exec_price_fn = exec_price_fn
        self._last_contract_close = last_contract_close
        self._validator = validator
        self._config = config
        self._get_spec_fn = get_spec_fn
        self._buy_cost_rate = float(buy_cost_rate)
        self._sell_cost_rate = float(sell_cost_rate)
        self._slippage = float(slippage)
        self._roll_exit_prices = roll_exit_prices or {}
        self._rolled_from = rolled_from or {}
        self._roll_sizer = roll_sizer or RollSizer(
            roll_sizing=config.roll_sizing,
            lot_rounding=config.lot_rounding,
            target_weight_basis=config.target_weight_basis,
            leverage=config.leverage,
            margin_rate_for=config.margin_rate_for,
            get_spec=get_spec_fn,
        )

    def _raw_execution_price(self, instrument: str) -> Optional[float]:
        if instrument in self._missing_bar_insts:
            return None
        return self._exec_price_fn(self._bar_idx, instrument)

    def _rolled_notional(self, instrument: str, roll_rec: Mapping[str, Any]) -> float:
        mult = roll_rec.get("multiplier")
        if mult is None:
            mult = self._get_spec_fn(str(roll_rec["from_contract"])).contract_multiplier
        return float(roll_rec["closed_lots"]) * float(roll_rec["close_price"]) * float(mult)

    def _rolled_margin_rate(self, instrument: str, roll_rec: Mapping[str, Any]) -> float:
        mr = roll_rec.get("margin_rate")
        if mr is not None:
            return float(mr)
        return self._config.margin_rate_for(instrument, str(roll_rec["from_contract"]))

    def _held_position_price(self, instrument: str, pos: _OpenPosition) -> Optional[float]:
        """Resolve mark/valuation price using the actual held concrete contract."""
        c_cur = self._active_contract.get((self._bar_idx, instrument), instrument)
        if pos.concrete_instrument_id == c_cur:
            px = self._raw_execution_price(instrument)
            if px is not None:
                return px
            return pos.last_mark_price
        # Position is still on an old contract (e.g., deferred roll / pending liquidation):
        # never value it with the new active contract's execution price.
        if instrument in self._roll_exit_prices:
            roll_px, _used_fallback = self._roll_exit_prices[instrument]
            if roll_px is not None:
                return float(roll_px)
        if pos.last_mark_price is not None and math.isfinite(pos.last_mark_price):
            return float(pos.last_mark_price)
        return self._last_contract_close.get(pos.concrete_instrument_id)

    def held_instruments(self) -> Set[str]:
        return set(self._positions.keys()) | set(self._rolled_from.keys())

    def held_notional(self, instrument: str) -> float:
        pos = self._positions.get(instrument)
        if pos is not None:
            px = self._held_position_price(instrument, pos)
            if px is None:
                px = pos.last_mark_price
            return float(pos.lots) * float(px) * float(pos.multiplier)
        roll_rec = self._rolled_from.get(instrument)
        if roll_rec is not None:
            return self._rolled_notional(instrument, roll_rec)
        return 0.0

    def held_budget_value(self, instrument: str) -> float:
        notional = self.held_notional(instrument)
        if notional == 0.0:
            return 0.0
        pos = self._positions.get(instrument)
        if pos is not None:
            return notional * pos.margin_rate if self._config.target_weight_basis == "margin" else notional
        roll_rec = self._rolled_from.get(instrument)
        if roll_rec is not None and self._config.target_weight_basis == "margin":
            return notional * self._rolled_margin_rate(instrument, roll_rec)
        return notional

    def target_margin_rate(self, instrument: str) -> float:
        """Resolve the current contract's conversion from notional to sizing budget."""
        if self._config.target_weight_basis != "margin":
            return 1.0
        contract = self._active_contract.get((self._bar_idx, instrument), instrument)
        return self._config.margin_rate_for(instrument, contract)

    def nav(self) -> float:
        return float(self._equity)

    def prev_weight_map(self) -> Dict[str, float]:
        if self._equity <= 0.0:
            return {}
        denom = self._equity * self._config.leverage
        if denom <= 0.0:
            return {}
        return {
            inst: self.held_budget_value(inst) / denom
            for inst in sorted(self.held_instruments())
        }

    def execution_price(self, instrument: str) -> Optional[float]:
        px = self._raw_execution_price(instrument)
        if px is not None:
            return px
        roll_rec = self._rolled_from.get(instrument)
        if roll_rec is not None:
            # C_old already closed in Step 4.2; keep policy exit checks from treating a missing
            # C_new bar as a blocked exit. C_new open/hold validation uses _raw_execution_price.
            return float(roll_rec["close_price"])
        return None

    def mark_price(self, instrument: str) -> Optional[float]:
        pos = self._positions.get(instrument)
        if pos is not None:
            return self._held_position_price(instrument, pos)
        roll_rec = self._rolled_from.get(instrument)
        if roll_rec is not None:
            return float(roll_rec["close_price"])
        px = self._raw_execution_price(instrument)
        if px is not None:
            return px
        c_cur = self._active_contract.get((self._bar_idx, instrument), instrument)
        return self._last_contract_close.get(c_cur)

    def filter_tradeable(
        self,
        date_str: str,
        instruments: Sequence[str],
        *,
        side: str,
        require_non_st: bool,
    ) -> List[str]:
        del date_str
        allowed: List[str] = []
        for inst in instruments:
            if inst in self._pending_liquidations:
                continue
            if inst in self._pending_rolls:
                # Holding an already-open contract while its roll is deferred requires no trade;
                # excluding it for side="hold" would manufacture a false rebalance exit intent.
                if side == "hold" and inst in self._positions:
                    allowed.append(inst)
                continue
            pos = self._positions.get(inst)
            roll_rec = self._rolled_from.get(inst) if pos is None else None
            if roll_rec is not None and side == "hold":
                # C_old closed in Step 4.2; keep logical holding in `ranked` so untradable
                # C_new is rejected/recorded by Step 4.5 instead of fabricating an exit.
                allowed.append(inst)
                continue
            if roll_rec is not None and not require_non_st:
                closed_lots = int(roll_rec["closed_lots"])
                if (closed_lots > 0 and side == "sell") or (closed_lots < 0 and side == "buy"):
                    # C_old was already closed in Step 4.2; logical exit needs no C_new fill.
                    allowed.append(inst)
                    continue
            is_closing_held = bool(
                pos is not None
                and (
                    (pos.lots > 0 and side == "sell")
                    or (pos.lots < 0 and side == "buy")
                )
            )
            c_cur = self._active_contract.get((self._bar_idx, inst), inst)
            contract = (
                pos.concrete_instrument_id
                if (pos is not None and (is_closing_held or side == "hold"))
                else self._active_contract[(self._bar_idx, inst)]
            )
            if roll_rec is not None:
                px = self._raw_execution_price(inst)
            elif side == "hold":
                px = self.mark_price(inst)
            elif is_closing_held and pos is not None and pos.concrete_instrument_id != c_cur:
                px = self._roll_exit_prices.get(inst, (None, False))[0]
            else:
                px = self._raw_execution_price(inst)
            if side == "hold":
                ok = self._validator.is_mask_tradable(
                    bar_idx=self._bar_idx,
                    inst=inst,
                    contract=contract,
                    side="hold",
                    price=px,
                    execution_price_field=self._validator.default_execution_price_field,
                )
            else:
                ok, _ = self._validator.validate_order(
                    bar_idx=self._bar_idx,
                    inst=inst,
                    contract=contract,
                    side=side,
                    price=px,
                    execution_price_field=self._validator.default_execution_price_field,
                    reduce_only=is_closing_held,
                )
            if ok:
                allowed.append(inst)
        return allowed

    def deployed_capital_for_liquidity(self, exposure: float) -> float:
        return self.base_capital(exposure)

    def base_capital(self, exposure: float) -> float:
        return max(0.0, self._equity) * float(exposure) * self._config.leverage

    def _rolled_carry_budget(self, instrument: str) -> float:
        """Reserve post-roll C_new budget (notional or margin) for a kept rolled instrument."""
        roll_rec = self._rolled_from[instrument]
        px_new = self._raw_execution_price(instrument)
        c_new = self._active_contract.get(
            (self._bar_idx, instrument), str(roll_rec.get("to_contract", instrument))
        )
        return self._roll_sizer.carry_budget(
            instrument,
            roll_rec,
            to_contract=c_new,
            exec_price_new=px_new,
        )

    def branch3_buy_target_value(
        self,
        *,
        executed_sells: Set[str],
        remaining_held: Set[str],
        effective_top_k: int,
        buy_count: int,
        exposure: float,
    ) -> float:
        if buy_count <= 0:
            return 0.0
        if not self._positions and not self._rolled_from:
            if effective_top_k <= 0:
                return 0.0
            # Under target_weight_basis == "margin", return the per-slot margin budget
            # so the execution layer divides by each contract's margin_rate_for(inst, c_cur).
            base = max(0.0, self._equity) * float(exposure) * self._config.leverage
            return base / float(effective_top_k)

        close_costs = 0.0
        for s in executed_sells:
            # Rolled instruments already deducted ROLL_CLOSE fees from self._equity in Step 4.2.
            pos_obj = self._positions.get(s)
            if pos_obj is None:
                continue
            px = self._held_position_price(s, pos_obj)
            if px is not None:
                fee_r = (
                    max(self._sell_cost_rate, 0.0)
                    if pos_obj.lots > 0
                    else max(self._buy_cost_rate, 0.0)
                ) + max(self._slippage, 0.0)
                close_costs += abs(pos_obj.lots) * px * pos_obj.multiplier * fee_r
        post_sell_equity = max(0.0, self._equity - close_costs)

        if self._config.target_weight_basis == "margin":
            used_margin = sum(
                abs(self.held_budget_value(s))
                if s in self._positions
                else self._rolled_carry_budget(s)
                for s in remaining_held
                if s in self._positions or s in self._rolled_from
            )
            free_margin = max(
                0.0,
                post_sell_equity * float(exposure) * self._config.leverage - used_margin,
            )
            return free_margin / float(buy_count)

        used_notional = sum(
            abs(self.held_notional(s))
            if s in self._positions
            else self._rolled_carry_budget(s)
            for s in remaining_held
            if s in self._positions or s in self._rolled_from
        )
        free_notional = max(
            0.0,
            post_sell_equity * float(exposure) * self._config.leverage - used_notional,
        )
        return free_notional / float(buy_count)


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
) -> Tuple[Any, Dict[str, Any]]:
    """Dispatch simulation between VectorBT nominal target-value and futures contract mode."""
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
    kwargs: Dict[str, Any] = {
        "close": price_aligned,
        "size": target_weights,
        "size_type": "targetvalue",
        "fees": fees_arg,
        "slippage": slippage,
        "cash_sharing": True,
        "call_seq": "auto",
        "freq": vbt_freq,
        "init_cash": init_cash,
        "log": portfolio_audit_enabled,
    }
    if use_open:
        kwargs["price"] = sanitize_prices_fn(open_aligned)
    if allow_short:
        kwargs["direction"] = "both"
    return vbt.Portfolio.from_orders(**kwargs), {}
