"""Deprecated compatibility shim for ``utils.bars.continuous``; import from ``utils.bars.continuous`` or ``utils.bars``."""
from .bars.continuous import (
    ADJUSTMENTS,
    ContinuousBarSource,
    apply_roll_adjustments,
)

__all__ = [
    "ADJUSTMENTS",
    "ContinuousBarSource",
    "apply_roll_adjustments",
]
