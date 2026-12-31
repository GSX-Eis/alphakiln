"""Shared futures execution configuration, exceptions, portfolio facade, and account/order types."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
import math
from numbers import Real
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from slots.futures.slot import _FuturesData, _is_unexpired_on
from utils.bars.source import MissingBarDataError
from utils.session_calendar import SessionCalendar, resolve_calendar_identity
from utils.slots.contracts import InstrumentSpec, MarketSlot
from utils.time_axis import BarSchedule, Frequency

from .ledger import OpenPosition, scale_maintenance_margin_rate
from .roll_engine import RollSizer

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
        session_dates: Optional[pd.DatetimeIndex] = None,
    ) -> None:
        self._session_dates = session_dates if session_dates is not None else pd.DatetimeIndex(returns.index)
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

    @property
    def has_nonpositive_nav(self) -> bool:
        return bool((self._equity <= 0).any())

    def annualized_return(self, year_freq: Any = None) -> float:
        # A recovery cannot restore a compound growth rate across non-positive NAV.
        if self.has_nonpositive_nav:
            return float("nan")
        acc = self._accessor(year_freq)
        if acc is not None:
            try:
                return float(acc.annualized())
            except Exception:
                pass
        n = max(len(self._returns), 1)
        ann = self._ann_factor(year_freq)
        return float((1.0 + self.total_return()) ** (ann / n) - 1.0)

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
        if self._equity.empty:
            return 0.0
        peak = self._equity.cummax().clip(lower=self._init_cash)
        dd = self._equity / peak.where(peak > 0, np.nan) - 1.0
        val = float(dd.min())
        return val if math.isfinite(val) else 0.0

    def calmar_ratio(self, year_freq: Any = None) -> float:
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
        # Accessor annual() uses elapsed durations and cannot see overnight sessions.
        if self._returns.empty:
            return pd.Series(dtype=float)
        years = self._session_dates.year
        yearly = (1.0 + self._returns).groupby(years).prod() - 1.0
        # The simulator records zero bar returns after non-positive equity.
        # Reconcile only affected years. A percentage needs positive opening NAV.
        nonpositive = self._equity.shift(fill_value=self._init_cash) <= 0
        if nonpositive.any():
            closing = self._equity.groupby(years).last()
            opening = closing.shift(fill_value=self._init_cash)
            yearly = yearly.mask(nonpositive.groupby(years).any(), closing / opening.where(opening > 0) - 1.0)
        return yearly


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
        self._schedule_cache: Dict[Tuple[Any, Optional[str]], BarSchedule] = {}
        self._session_slots_cache: Dict[Tuple[Any, Optional[str], str], pd.DataFrame] = {}
        self._weekly_first_in_week: Dict[Any, pd.Series] = {}
        self._intraday_grid_cache: Dict[
            Tuple[Any, Optional[str], str], Tuple[pd.DatetimeIndex, pd.DatetimeIndex]
        ] = {}
        self._exec_context_cache: Dict[Tuple[Any, ...], Tuple[pd.Timestamp, str]] = {}
        self._mask_cache: Dict[Tuple[int, str, str, str, str, bool], bool] = {}
        self._bar_utc_list: List[pd.Timestamp] = [_normalize_utc_timestamp(ts) for ts in bar_utc_index]
        self._bar_default_sids: List[str] = [ts.strftime("%Y-%m-%d") for ts in self._bar_utc_list]
        self._cal_id_cache: Dict[int, Tuple[object, object, object]] = {}
        self._ts_index_cache: Dict[pd.Timestamp, pd.DatetimeIndex] = {}
        self._futures_roll_plans_cache: Dict[int, Optional[Dict[str, Dict[str, Any]]]] = {}
        self._futures_session_cache: Dict[Tuple[int, str, str], Any] = {}
        self._session_day_cache: Dict[str, date] = {}
        self._futures_active_contract_cache: Dict[Tuple[int, str], Optional[str]] = {}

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

    def _resolve_bucket_strategy(self, inst: str, cal: Any = None) -> Optional[str]:
        if inst in self._bucket_strategy_cache:
            return self._bucket_strategy_cache[inst]
        assert self._slot is not None
        feed = self._slot.bar_feed
        active_cal = self._slot.calendar if cal is None else cal
        strategy = getattr(feed, "bucket_strategy", None)
        if strategy is None:
            if self._freq_obj.kind == "session":
                strategy = "session"
            elif getattr(getattr(active_cal, "default", active_cal), "is_domestic_futures", False) and self._freq_obj.kind != "week":
                from factor_synthesis.core.pool_manager import resolve_bar_bucket_strategy

                strategy = resolve_bar_bucket_strategy(
                    active_cal, self._freq_obj, slot=self._slot, instrument=inst
                )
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
        cal_key: Any,
        bar_ts: pd.Timestamp,
        session_id: str,
        inst: str,
        execution_price_field: str,
    ) -> Optional[Tuple[pd.Timestamp, str]]:
        strategy = self._resolve_bucket_strategy(inst, cal=cal)
        sched_key = (cal_key, strategy)
        schedule = self._schedule_cache.get(sched_key)
        if schedule is None:
            try:
                schedule = BarSchedule(
                    cal, self._freq_obj, view=self._view, bucket_strategy=strategy
                )
            except Exception:
                return None
            self._schedule_cache[sched_key] = schedule

        if self._freq_obj.kind == "session":
            try:
                found = cal.session_on(session_id, self._view)
            except Exception:
                return None
            if found is None or not found.segments:
                return None
            exec_ts = _normalize_utc_timestamp(
                found.segments[0][0] if execution_price_field == "open" else found.segments[-1][1]
            )
            if execution_price_field == "open":
                sess = self._call_session_at(cal, exec_ts)
                if sess is not None and getattr(sess, "session_date", None):
                    return exec_ts, str(sess.session_date)
            return exec_ts, str(found.session_date)

        slot_key = (cal_key, strategy, session_id)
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
        cal_key: Any,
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
            strategy = self._resolve_bucket_strategy(inst, cal=cal)
            cache_key = (cal_key, strategy, session_id)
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
            weekly_first = self._weekly_first_in_week.get(cal_key)
            if weekly_first is None:
                daily = self._call_bar_grid(cal, "1d")
                if daily is None or daily.empty:
                    return None
                weeks = pd.to_datetime(daily["session_id"]).dt.to_period("W-SUN")
                weekly_first = daily.groupby(weeks)["timestamp_utc"].first()
                self._weekly_first_in_week[cal_key] = weekly_first
            week_period = pd.Period(session_id, freq="W-SUN")
            if week_period not in weekly_first.index:
                return None
            day_key = _normalize_utc_timestamp(weekly_first.loc[week_period])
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
        bar_ts = self._bar_utc_list[bar_idx]
        raw_sid = self._session_ids.get((bar_idx, inst))
        bar_session_id = str(raw_sid) if raw_sid is not None else self._bar_default_sids[bar_idx]
        if self._slot is None:
            return (bar_ts, bar_session_id)

        cal = self._slot.calendar
        active_cal = (
            cal.override.get(inst, cal)
            if isinstance(getattr(cal, "override", None), Mapping)
            else cal
        )
        _, cal_key, _ = resolve_calendar_identity(active_cal, self._cal_id_cache)
        strategy = self._resolve_bucket_strategy(inst, cal=active_cal)
        cache_key = (bar_idx, cal_key, self._view, strategy, bar_session_id, execution_price_field)
        cached = self._exec_context_cache.get(cache_key)
        if cached is not None:
            return cached

        if isinstance(active_cal, SessionCalendar) and hasattr(active_cal, "_intervals"):
            resolved = self._resolve_from_session_calendar(
                cal=active_cal,
                cal_key=cal_key,
                bar_ts=bar_ts,
                session_id=bar_session_id,
                inst=inst,
                execution_price_field=execution_price_field,
            )
        else:
            resolved = self._resolve_from_calendar_protocol(
                cal=active_cal,
                cal_key=cal_key,
                bar_ts=bar_ts,
                session_id=bar_session_id,
                inst=inst,
                execution_price_field=execution_price_field,
            )

        if resolved is not None:
            out = resolved
        else:
            fallback_sess = (
                self._call_session_at(active_cal, bar_ts, frequency=self._freq_obj)
                or self._call_session_at(active_cal, bar_ts)
            )
            if fallback_sess is not None and getattr(fallback_sess, "session_date", None):
                out = (bar_ts, str(fallback_sess.session_date))
            else:
                out = (bar_ts, bar_session_id)
        self._exec_context_cache[cache_key] = out
        return out

    def _is_futures_data_tradable(
        self,
        micro: _FuturesData,
        *,
        exec_ts: pd.Timestamp,
        session_id: str,
        contract: str,
        price_field: str,
        reduce_only: bool,
    ) -> Optional[bool]:
        """Evaluate ``_FuturesData.tradability_mask`` in memory using prefetched roll plans."""
        cal = micro.calendar
        sess_key = (id(cal), session_id, micro.view)
        if sess_key in self._futures_session_cache:
            session = self._futures_session_cache[sess_key]
        else:
            session = cal.session_on(session_id, micro.view)
            self._futures_session_cache[sess_key] = session
        if session is None or not session.segments:
            return False
        if price_field == "close":
            in_session = any(
                left <= exec_ts < right or exec_ts == right
                for left, right in session.segments
            )
        elif price_field == "open":
            in_session = any(left <= exec_ts < right for left, right in session.segments)
        else:
            in_session = (
                any(left <= exec_ts < right for left, right in session.segments)
                or exec_ts == session.segments[-1][1]
            )
        if not in_session:
            return False

        sess_date_str = session.session_date
        day = self._session_day_cache.get(sess_date_str)
        if day is None:
            day = pd.Timestamp(sess_date_str).date()
            self._session_day_cache[sess_date_str] = day

        if reduce_only and contract != micro.root:
            expiry = micro.instrument_spec(contract).expiry_date
            return expiry is None or day <= expiry

        if contract == micro.root:
            if not hasattr(micro, "_session_positions") or not hasattr(micro, "opens"):
                return None
            micro_id = id(micro)
            if micro_id not in self._futures_roll_plans_cache:
                self._futures_roll_plans_cache[micro_id] = micro.prefetch_roll_schedule()
            plans = self._futures_roll_plans_cache[micro_id]
            if plans is None:
                return False
            position = micro._session_positions.get(sess_date_str, -1)
            if position < 0 or exec_ts < micro.opens[position]:
                return False
            effective = micro.sessions[position].session_date
            bind_key = (micro_id, effective)
            if bind_key in self._futures_active_contract_cache:
                resolved = self._futures_active_contract_cache[bind_key]
            else:
                try:
                    resolved = micro._binding(effective, micro.opens[position], plans)["to_contract"]
                except MissingBarDataError:
                    resolved = None
                self._futures_active_contract_cache[bind_key] = resolved
            if resolved is None:
                return False
        else:
            resolved = contract

        expiry = micro.instrument_spec(resolved).expiry_date
        delivery_month = micro.metadata[resolved]["contract_month"]
        return _is_unexpired_on(expiry, day) and (
            not micro.exclude_delivery_month or sess_date_str[:7] != delivery_month
        )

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

        micro = self._slot.microstructure
        if type(micro) is _FuturesData and "tradability_mask" not in getattr(micro, "__dict__", {}):
            fast_allowed = self._is_futures_data_tradable(
                micro,
                exec_ts=exec_ts,
                session_id=session_id,
                contract=contract,
                price_field=price_field,
                reduce_only=reduce_only_flag,
            )
            if fast_allowed is not None:
                self._mask_cache[cache_key] = fast_allowed
                return fast_allowed

        ts_idx = self._ts_index_cache.get(exec_ts)
        if ts_idx is None:
            ts_idx = pd.DatetimeIndex([exec_ts])
            self._ts_index_cache[exec_ts] = ts_idx

        grid_data: Dict[str, Any] = {
            "instrument_id": [contract],
            "timestamp_utc": ts_idx,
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

        mask = micro.tradability_mask(grid, instrument_id=contract)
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
                closed_lots = float(roll_rec["closed_lots"])
                if (closed_lots > 0.0 and side == "sell") or (closed_lots < 0.0 and side == "buy"):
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
