"""Deprecated compatibility shim for ``utils.bars.futures_roll``; import from ``utils.bars.futures_roll`` or ``utils.bars``."""
from .bars.futures_roll import (
    MissingSessionCloseError,
    build_roll_schedule,
    product_metadata,
    session_close,
)

__all__ = [
    "MissingSessionCloseError",
    "build_roll_schedule",
    "product_metadata",
    "session_close",
]
