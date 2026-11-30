"""Deprecated compatibility shim for ``utils.bars.builder``; import from ``utils.bars.builder`` or ``utils.bars``."""
from .bars.builder import (
    audit_bars as _audit_bars,
    build_bars,
    code_version,
    instrument_calendar,
    slot_mapping,
)

__all__ = [
    "audit_bars",
    "build_bars",
    "code_version",
    "instrument_calendar",
    "slot_mapping",
]


def audit_bars(connection, *, reader=None, **kwargs) -> dict:
    from utils.slots.registry import resolve_panel_reader

    resolved_reader = resolve_panel_reader(connection, market_domain='cn_equity') if reader is None else reader
    return _audit_bars(connection, reader=resolved_reader, **kwargs)
