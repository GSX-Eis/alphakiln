"""Core local A-share DuckDB panel reader, aux features, universe, and microstructure."""
from __future__ import annotations

from utils.slots.registry import SlotProviderRuntime

from .aux_features import AShareAuxFeatures
from .dividend_history import DividendHistoryResult, read_dividend_events_asof
from .microstructure import AShareMicrostructure
from .panel import (
    ASharePanelReader,
    BAR_KEYS,
    LEGACY_CALENDAR_ID,
    PRICE_TABLES,
    TIMEZONE,
    local_day,
    require_ashare_panel_profile,
    resolve_ashare_slot_profile,
    table_columns,
)
from .universe import AShareUniverse, UniverseDefinition


def builtin_jq_ashare_runtime() -> SlotProviderRuntime:
    """Build the default jq_ashare_local SlotProviderRuntime without importing slots."""
    return SlotProviderRuntime(
        provider_kind='jq_ashare_local',
        market_domain='cn_equity',
        panel_reader_cls=ASharePanelReader,
        aux_cls=AShareAuxFeatures,
        universe_cls=AShareUniverse,
        microstructure_cls=AShareMicrostructure,
        require_panel_profile=require_ashare_panel_profile,
        resolve_slot_profile=resolve_ashare_slot_profile,
        legacy_calendar_id=LEGACY_CALENDAR_ID,
    )


__all__ = [
    'AShareAuxFeatures',
    'AShareMicrostructure',
    'ASharePanelReader',
    'AShareUniverse',
    'BAR_KEYS',
    'DividendHistoryResult',
    'LEGACY_CALENDAR_ID',
    'PRICE_TABLES',
    'TIMEZONE',
    'UniverseDefinition',
    'builtin_jq_ashare_runtime',
    'local_day',
    'read_dividend_events_asof',
    'require_ashare_panel_profile',
    'resolve_ashare_slot_profile',
    'table_columns',
]
