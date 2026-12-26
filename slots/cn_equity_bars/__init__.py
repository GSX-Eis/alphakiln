"""Read-only native A-share bar MarketSlot (``cn_equity_bars``)."""
from __future__ import annotations

from collections.abc import Mapping

import duckdb

from utils.market_db.validation import (
    market_db_calendar_bounds, require_market_db_profile, validate_market_db_calendar,
    validate_market_db_execution_rules, validate_market_db_frequencies, validate_market_db_provider,
)
from utils.session_calendar import SessionCalendar
from utils.slots import ExecutionProfile, MarketSlot, ProviderConfig, SlotConfig, SlotProviderRuntime, register_slot_runtime

from .aux_features import CnEquityAuxFeatures
from .calendar import load_cn_equity_calendar
from .feed import CnEquityBarFeed
from .microstructure import CnEquityMicrostructure
from .native_schema import (
    ADJ_REF_DATE_NOT_UNIQUE, CALENDAR_ID, MARKET_DOMAIN, MissingNativeFieldError, NativeSchemaError,
    PROVIDER_KIND, TIMEZONE, assert_single_ref_date, assert_unique_join_keys, require_native_table,
)
from .panel import CnEquityPanelReader
from .universe import CnEquityUniverse, UniverseDefinition, UniverseFilter

# market_domain=None prevents hijacking _DOMAIN_PROVIDERS['cn_equity'] from jq_ashare_local.
register_slot_runtime(SlotProviderRuntime(provider_kind=PROVIDER_KIND, market_domain=None, panel_reader_cls=CnEquityPanelReader, aux_cls=CnEquityAuxFeatures, universe_cls=CnEquityUniverse, microstructure_cls=CnEquityMicrostructure))


def daily_slot_config(*, start: str | None = None, end: str | None = None, slot_id: str = PROVIDER_KIND) -> SlotConfig:
    comp = ProviderConfig(PROVIDER_KIND)
    cal_opts = {'calendar_id': CALENDAR_ID, 'timezone': TIMEZONE, **{k: v for k, v in (('start', start), ('end', end)) if v is not None}}
    return SlotConfig(1, slot_id, ProviderConfig(PROVIDER_KIND, cal_opts), ProviderConfig(PROVIDER_KIND, {'frequency': '1d', 'adjustment': 'dynamic_pit'}), comp, comp, comp, ExecutionProfile('close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session'), market_domain=MARKET_DOMAIN)


def build_cn_equity_bars(connection: duckdb.DuckDBPyConnection, *, start: str | None = None, end: str | None = None, calendar_id: str = CALENDAR_ID, timezone: str = TIMEZONE, frequency: str | None = None, adjustment: str = 'dynamic_pit', universes: Mapping[str, UniverseDefinition] | None = None, commission_bps: float | None = None, sell_tax_bps: float | None = None, slippage_bps: float = 0.0, benchmark_instrument: str | None = None, calendar: SessionCalendar | None = None) -> MarketSlot:
    """Build a read-only ``cn_equity_bars`` MarketSlot borrowing a caller-owned connection."""
    profile = require_market_db_profile(connection)
    validate_market_db_provider(profile, PROVIDER_KIND, domain=MARKET_DOMAIN)
    validate_market_db_execution_rules(profile, PROVIDER_KIND, st_filter=True, price_limit=True, t_plus=1)
    validate_market_db_calendar(profile, CALENDAR_ID, TIMEZONE)
    validate_market_db_calendar(profile, calendar_id, timezone)
    if frequency is not None:
        validate_market_db_frequencies(profile, (frequency,))
    if adjustment not in ('dynamic_pit', 'none'):
        raise ValueError(f'Unsupported adjustment policy for {PROVIDER_KIND}: {adjustment!r}')
    left, right = market_db_calendar_bounds(profile, start, end)
    assert_single_ref_date(connection)
    if calendar is not None:
        validate_market_db_calendar(profile, calendar.calendar_id, calendar.timezone)
        market_db_calendar_bounds(profile, calendar.start, calendar.end)
        calendar.validate_coverage(left, right)
        resolved_cal = calendar
    else:
        resolved_cal = load_cn_equity_calendar(connection, start=left, end=right, calendar_id=calendar_id)
    return MarketSlot(PROVIDER_KIND, resolved_cal, CnEquityBarFeed(connection, resolved_cal, adjustment=adjustment, frequency=frequency), CnEquityUniverse(connection, resolved_cal, universes), CnEquityAuxFeatures(connection, resolved_cal), CnEquityMicrostructure(connection, resolved_cal, commission_bps=commission_bps, sell_tax_bps=sell_tax_bps, slippage_bps=slippage_bps, benchmark_instrument=benchmark_instrument), adjustment_policy=adjustment, market_db_profile=profile)


NATIVE_SLOT_PROVIDER = (PROVIDER_KIND, MARKET_DOMAIN, 'equity', 'CNY', 'build_cn_equity_bars')
__all__ = ['ADJ_REF_DATE_NOT_UNIQUE', 'CnEquityAuxFeatures', 'CnEquityBarFeed', 'CnEquityMicrostructure', 'CnEquityPanelReader', 'CnEquityUniverse', 'MissingNativeFieldError', 'NATIVE_SLOT_PROVIDER', 'NativeSchemaError', 'UniverseDefinition', 'UniverseFilter', 'assert_single_ref_date', 'assert_unique_join_keys', 'build_cn_equity_bars', 'daily_slot_config', 'load_cn_equity_calendar']
