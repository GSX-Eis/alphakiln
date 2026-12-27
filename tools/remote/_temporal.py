"""Timezone-aware temporal date parsing shared by tools.remote."""
from __future__ import annotations

from datetime import date, datetime
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd


def parse_temporal_date(
    raw: Any, *, timezone_name: str | None = None, allow_epoch_ns: bool = False,
) -> date:
    """Resolve a temporal scalar to a calendar date without truncating explicit timezone offsets.

    - Pure ``datetime.date`` (non-``datetime``) and 10-char ``YYYY-MM-DD`` ISO strings return
      their calendar date unchanged so pure date / session identifiers are never shifted.
    - Timezone-aware timestamps (``datetime`` / ``pd.Timestamp`` or strings with ``Z`` / ``±HH:MM``)
      convert to ``timezone_name or "UTC"`` before taking ``.date()``.
    - Naive ``datetime`` / ``pd.Timestamp`` / ``np.datetime64`` values keep their local calendar date.
    - When ``allow_epoch_ns=True``, non-bool integers resolve as epoch nanoseconds via ``pd.Timestamp``.
    """
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("Empty temporal date string")
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            return date.fromisoformat(text)
        ts = pd.Timestamp(text)
    elif isinstance(raw, (datetime, pd.Timestamp, np.datetime64)):
        ts = pd.Timestamp(raw)
    elif allow_epoch_ns and isinstance(raw, Integral) and not isinstance(raw, bool):
        ts = pd.Timestamp(int(raw), tz="UTC")
    else:
        raise ValueError(f"Unsupported temporal date value: {raw!r}")
    if pd.isna(ts):
        raise ValueError(f"Null temporal date value: {raw!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert(timezone_name or "UTC")
    return ts.date()
