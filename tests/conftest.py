"""Shared lightweight pytest fixtures for the tests/ suite."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import cache
import json
from typing import Any

import pytest

WARM_MARKET_CALENDAR_NAMES = frozenset({
    "XSHG",
    "XNYS",
    "NYSE",
    "CME Globex Equity",
    "CMEGlobex_CL",
    "CMEGlobex_Gold",
    "SHFE_CU",
    "SHFE_RB",
    "SHFE_Day",
    "INE_SC",
    "INE_Day",
    "DCE_M",
    "DCE_Day",
    "CZCE_SR",
    "CZCE_Day",
    "CFFEX_IF",
    "GFEX_SI",
    "GFEX",
})


@cache
def _calendar_cache_state():
    import pandas as pd
    import pandas_market_calendars as pmc

    from utils import session_calendar

    base_get_calendar = pmc.get_calendar
    base_build_schedule = session_calendar._schedule

    @cache
    def holiday_data(name: str):
        offset = base_get_calendar(name).holidays()
        return offset.weekmask, offset.holidays, offset.calendar

    @cache
    def schedule_data(name: str, start: Any, end: Any, overrides_json: str):
        sessions, timezone = base_build_schedule(name, start, end, json.loads(overrides_json))
        return tuple(sessions.items()), timezone

    return pd, pmc, session_calendar, base_get_calendar, base_build_schedule, holiday_data, schedule_data


@pytest.fixture(scope="module")
def warm_market_calendars() -> Iterator[None]:
    """Cache immutable holiday offsets and schedules while returning fresh mutable instances."""
    (
        pd,
        pmc,
        session_calendar,
        base_get_calendar,
        base_build_schedule,
        holiday_data,
        schedule_data,
    ) = _calendar_cache_state()

    def fresh_calendar(name: str, *args: Any, **kwargs: Any):
        calendar = base_get_calendar(name, *args, **kwargs)
        if name in WARM_MARKET_CALENDAR_NAMES and not (args or kwargs):
            weekmask, holidays, business_days = holiday_data(name)
            calendar._holidays = pd.offsets.CustomBusinessDay(
                weekmask=weekmask,
                holidays=holidays,
                calendar=business_days,
            )
        return calendar

    def fresh_schedule(name: str, start: Any, end: Any, overrides: dict[str, Any]):
        if name not in WARM_MARKET_CALENDAR_NAMES:
            return base_build_schedule(name, start, end, overrides)
        sessions, timezone = schedule_data(name, start, end, json.dumps(overrides, sort_keys=True))
        return dict(sessions), timezone

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pmc, "get_calendar", fresh_calendar)
        mp.setattr(session_calendar, "_schedule", fresh_schedule)
        yield


@pytest.fixture(scope="module")
def nq_calendar():
    """Return a shared NQ SessionCalendar covering Nov-Dec 2026."""
    from utils.session_calendar import SessionCalendar

    return SessionCalendar("NQ", "2026-11-01", "2026-12-31")


@pytest.fixture(scope="module")
def ashare_calendar():
    """Return a shared XSHG SessionCalendar covering late Sep 2026."""
    from utils.session_calendar import SessionCalendar

    return SessionCalendar("XSHG", "2026-09-25", "2026-09-30")


@pytest.fixture(scope="session")
def native_slot_config() -> Callable[..., dict[str, Any]]:
    """Return a builder for standard single-provider MarketSlot config mappings."""

    def build(provider: str, start: str, end: str, profile: dict[str, Any], **bar_options: Any) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "slot_id": provider,
            "execution_profile": profile,
            "calendar": {"provider": provider, "options": {"start": start, "end": end}},
            "bar_feed": {"provider": provider, "options": bar_options},
            **{field: {"provider": provider} for field in ("universe", "aux_features", "microstructure")},
        }

    return build
