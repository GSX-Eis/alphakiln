"""Read-only wide-panel convenience reader built on ``CnEquityBarFeed``."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import duckdb
import pandas as pd

from utils.price_adjustment import PriceScale, tag_price_scale
from utils.session_calendar import SessionCalendar
from utils.time_axis import Frequency

from .feed import CnEquityBarFeed


class CnEquityPanelReader:
    """Pivot PIT-adjusted or raw native bars into a ``(timestamp_utc x instrument_id)`` panel."""

    def __init__(self, connection: duckdb.DuckDBPyConnection, calendar: SessionCalendar) -> None:
        self.connection, self.calendar, self.feed = connection, calendar, CnEquityBarFeed(connection, calendar)

    def read_wide_panel(self, instruments: Sequence[str], *, frequency: str | Frequency = '1d', start_utc: datetime, end_utc: datetime, as_of_utc: datetime | None = None, field: str = 'close', adjusted: bool = True) -> pd.DataFrame:
        bars = self.feed.read_signal_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=end_utc if as_of_utc is None else as_of_utc) if adjusted else self.feed.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc)
        if field not in bars.columns:
            raise ValueError(f'Unknown bar panel field: {field!r}')
        wide = pd.DataFrame(index=pd.DatetimeIndex([], tz='UTC', name='timestamp_utc')) if bars.empty else bars.pivot(index='timestamp_utc', columns='instrument_id', values=field).sort_index()
        wide.index.name = 'timestamp_utc'
        wide.attrs.update(calendar_id=self.calendar.calendar_id, calendar_hash=self.calendar.calendar_hash)
        tag_price_scale(wide, PriceScale.BACKWARD_PIT if adjusted else PriceScale.RAW)
        return wide
