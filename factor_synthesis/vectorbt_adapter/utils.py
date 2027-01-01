"""
VectorBT Adapter Utility Functions

Helper functions for rebalance date computation and trading calendar management.
"""

from datetime import datetime, timedelta
from typing import List, Set

import pandas as pd
import numpy as np

from utils.session_calendar import CALENDAR_EDGE_PADDING, VERIFIED_XSHG, SessionCalendar, TradingCalendar
from utils.slots.contracts import CalendarSlot


def _choice(name: str, value: object, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def format_rebalance_date(value: datetime) -> str:
    ts = pd.Timestamp(value)
    if ts.tz is None and ts == ts.normalize():
        return ts.date().isoformat()
    return ts.isoformat()


def parse_rebalance_freq(value: object, *, intraday: bool = False) -> str:
    allowed = ("daily", "weekly", "monthly")
    if intraday:
        allowed += ("bar",)
    return _choice("rebalance_freq", "weekly" if value is None else value, allowed)


def parse_score_source(value: object) -> str:
    return _choice("score_source", value, ("bundle", "input_factor"))


def parse_weighting_scheme(value: object) -> str:
    return _choice("weighting.scheme", value, ("equal", "signal", "raw_score", "inverse_vol", "mvo"))


def parse_output_format(value: object) -> str:
    return _choice("output_format", value, ("parquet", "csv"))


def build_trading_calendar(price_df: pd.DataFrame, *, calendar=None, slot=None) -> pd.DatetimeIndex:
    """Validate observations against the independent calendar and expose sessions."""
    if calendar is None and slot is not None:
        calendar = slot.calendar
    if calendar is None:
        from utils.trading_calendar import load_trading_calendar
        calendar = load_trading_calendar()
    return calendar.align(price_df).index


def intraday_rebalance_sessions(calendar, frequency: str, nth: int) -> pd.DatetimeIndex:
    """Select on the declared calendar before intersecting with available bars."""
    return _rebalance_sessions(calendar, parse_rebalance_freq(frequency), nth)


def _calendar_gap_closed(calendar, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """Require evidence that every date in the inclusive gap was closed."""
    if end - start >= CALENDAR_EDGE_PADDING:
        return False
    padded = getattr(calendar, "_padded_sessions", None)
    if padded is not None:
        days = pd.date_range(start, end)
        return not any(getattr(padded["ETH"].get(day), "segments", ()) for day in days.strftime("%Y-%m-%d"))

    if not isinstance(calendar, TradingCalendar) or getattr(calendar, "_is_synthetic_fixture", False):
        return False
    closed = getattr(calendar, "_closed_edge_dates", None)
    if closed is not None:
        return all(day in closed for day in pd.date_range(start, end))
    # Older snapshots lack edge evidence. A market name cannot recover their overrides.
    if hasattr(calendar, "_hash_context") or hasattr(calendar, "_source_calendar_hash"):
        return False
    market = calendar.calendar_id
    if not market or market == "explicit":
        return False
    try:
        return SessionCalendar("XSHG" if market == VERIFIED_XSHG else market, start, end).sessions().empty
    except (KeyError, ValueError, RuntimeError):
        return False


def _rebalance_sessions(
    calendar: CalendarSlot | pd.DatetimeIndex, frequency: str, nth: int,
) -> pd.DatetimeIndex:
    """Number sessions before clipping to the label or execution window."""
    sessions = calendar if isinstance(calendar, pd.DatetimeIndex) else calendar.sessions()
    if frequency == "daily":
        return sessions
    if nth < 1:
        raise ValueError("nth_trading_day must be positive")
    if sessions.empty:
        return sessions
    periods = sessions.to_period({"weekly": "W-SUN", "monthly": "M"}[frequency])
    position = sessions.to_series().groupby(periods).cumcount().to_numpy() + 1
    # Only a fully covered period proves that the nth session will never come.
    bounds = getattr(calendar, "default", calendar)
    start = getattr(bounds, "start", sessions.min())
    end = getattr(bounds, "end", sessions.max())
    first, last_end = periods[0].start_time, periods[-1].end_time.normalize()
    if first < start and _calendar_gap_closed(bounds, first, start - timedelta(days=1)):
        start = first
    if position[-1] < nth and end < last_end and _calendar_gap_closed(bounds, end + timedelta(days=1), last_end):
        end = last_end
    known_start = periods.start_time >= start
    known_end = periods.end_time.normalize() <= end
    last = ~periods.duplicated(keep="last")
    return sessions[known_start & ((position == nth) | (known_end & last & (position < nth)))]


def weekly_bar_rebalance_dates(
    bars: pd.DatetimeIndex, frequency: str, nth: int, calendar: CalendarSlot | None = None,
    view: str = "ETH",
) -> list[pd.Timestamp]:
    """Number completed weekly bars before clipping to the available window."""
    if nth < 1:
        raise ValueError("nth_trading_day must be positive")
    if parse_rebalance_freq(frequency) != "monthly" or bars.empty:
        return bars.tolist()
    grid = bars
    if calendar is not None:
        if view is None:
            view = "ETH"
        grid = pd.DatetimeIndex(calendar.bar_grid("1w", view=view).timestamp_utc)
        if bars.tz is None:
            grid = grid.tz_localize(None)
    months = grid.tz_localize(None).to_period("M")
    position = grid.to_series().groupby(months).cumcount().to_numpy() + 1
    selected = position == nth
    # A local session in the next month can still close in this UTC month.
    if calendar is not None and len(months):
        clock = getattr(calendar, "default", calendar)
        covered = months < months[-1]
        if position[-1] < nth and isinstance(clock, SessionCalendar):
            stop = clock.weekly_grid_stop_utc(view)
            if stop is not None:
                covered |= months.end_time.tz_localize("UTC") < stop
        selected |= covered & ~months.duplicated(keep="last") & (position < nth)
    return grid[selected & grid.isin(bars)].tolist()


def compute_rebalance_dates(
    trading_calendar: CalendarSlot | pd.DatetimeIndex,
    start_date: datetime,
    end_date: datetime,
    rebalance_freq: str | None = 'weekly',  # 'daily', 'weekly', 'monthly'
    weekday: int = 4,  # Friday = 4 (legacy, use nth_trading_day instead)
    nth_trading_day: int = 1,  # 1 = first trading day, 2 = second, etc.
    holding_period: int = 1,  # For weekly: rebalance every N weeks
) -> List[datetime]:
    """
    Compute rebalance dates based on trading calendar.
    
    Args:
        trading_calendar: Declared calendar or standalone session index
        start_date: Backtest start date
        end_date: Backtest end date
        rebalance_freq: Rebalancing frequency ('daily', 'weekly', 'monthly')
        weekday: (Legacy) Target weekday for weekly rebalancing (0=Mon, 4=Fri)
        nth_trading_day: For weekly/monthly, select nth trading day (1=first, 2=second, etc.)
        holding_period: For weekly mode, rebalance every N weeks (default=1, every week)
        
    Returns:
        List of rebalance dates (as datetime objects)
    """
    rebalance_freq = parse_rebalance_freq(rebalance_freq)
    anchors = _rebalance_sessions(trading_calendar, rebalance_freq, nth_trading_day)
    anchors = anchors[(anchors >= start_date) & (anchors <= end_date)]
    if rebalance_freq == "weekly":
        anchors = anchors[::holding_period]
    return list(anchors.to_pydatetime())


def filter_stocks_by_pool(
    stocks: List[str],
    date: datetime,
    dynamic_pools: dict,
) -> Set[str]:
    """
    Get valid stocks for a given date based on dynamic pool configuration.
    
    Args:
        stocks: Full list of stocks
        date: Target date
        dynamic_pools: Dict mapping date strings to stock lists
        
    Returns:
        Set of valid stock codes for the date
    """
    if not dynamic_pools:
        return set(stocks)
    
    date_str = date.strftime('%Y-%m-%d')
    
    # Find the most recent pool date <= target date
    pool_dates = sorted([pd.to_datetime(d) for d in dynamic_pools.keys()])
    
    applicable_date = None
    for pd_date in pool_dates:
        if pd_date <= pd.to_datetime(date):
            applicable_date = pd_date
    
    if applicable_date is None:
        return set()
    
    pool_date_str = applicable_date.strftime('%Y-%m-%d')
    pool_stocks = dynamic_pools.get(pool_date_str, [])
    
    return set(pool_stocks) & set(stocks)
