"""Native A-share BarFeed joining ``market_bars_*`` with adjustment and limit/halt tables."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import duckdb
import pandas as pd

from utils.bars.catalog import identifier
from utils.bars.source import _bounds, _instrument_ids
from utils.pit import apply_pit_adjustment
from utils.price_adjustment import ExecutionView, PriceScale, SignalView, tag_price_scale
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule, Frequency

from .native_schema import (
    BAR_KEYS, BAR_TABLES, PROVIDER_KIND, assert_single_ref_date, assert_unique_join_keys,
    require_native_table, trade_date_sql_expr, utc_to_local_trade_date, validate_observed_factors,
)

_OUTPUT_FIELDS: tuple[str, ...] = ('open', 'high', 'low', 'close', 'volume', 'money', 'factor', 'pre_close', 'high_limit', 'low_limit', 'paused')


def _empty_bars(cal: SessionCalendar) -> pd.DataFrame:
    df = pd.DataFrame({'instrument_id': pd.Series(dtype=object), 'timestamp_utc': pd.DatetimeIndex([], tz='UTC'), 'session_id': pd.Series(dtype=object), **{f: pd.Series(dtype=float) for f in _OUTPUT_FIELDS}})
    df.attrs.update(calendar_id=cal.calendar_id, calendar_hash=cal.calendar_hash)
    return df


class CnEquityBarFeed:
    """Read native ``market_bars_{1d,5min,15min,30min,60min,1w}`` without legacy tables."""

    provider_kind, supports_historical_revision, uses_factor_adjusted_pricing = PROVIDER_KIND, True, True
    supports_panel_fast_path, supports_prefix_pit_slice = False, False

    def __init__(self, connection: duckdb.DuckDBPyConnection, calendar: SessionCalendar) -> None:
        self.connection, self.calendar = connection, calendar

    @staticmethod
    def _parse_frequency(frequency: str | Frequency) -> Frequency:
        parsed = frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
        if parsed.canonical not in BAR_TABLES:
            raise ValueError(f'{PROVIDER_KIND} supports frequencies {sorted(BAR_TABLES)}, got {frequency!r}')
        return parsed

    def _query(self, ids: list[str], frequency: Frequency, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        if start > end or not ids:
            return _empty_bars(self.calendar)
        assert_single_ref_date(self.connection)
        table = BAR_TABLES[frequency.canonical]
        bar_cols = require_native_table(self.connection, table, required_columns=('instrument_id', 'timestamp_utc', 'open', 'high', 'low', 'close', 'volume'))
        halt_cols = require_native_table(self.connection, 'equity_daily_limits_and_halt', required_columns=('instrument_id', 'trade_date', 'paused'))
        day_start, day_end = pd.Timestamp(utc_to_local_trade_date(start)), pd.Timestamp(utc_to_local_trade_date(end))
        grid = self.calendar.bar_grid(frequency, day_start, day_end)
        if grid.empty:
            return _empty_bars(self.calendar)
        td_expr = trade_date_sql_expr('b.timestamp_utc', bar_cols['timestamp_utc'])
        money_sql = 'CAST(b.money AS DOUBLE)' if 'money' in bar_cols else 'CAST(NULL AS DOUBLE)'
        coarse, ts_map = frequency.kind in ('session', 'week'), {}
        if coarse:
            sched = BarSchedule(self.calendar, frequency)
            for sid, anchor in zip(grid['session_id'], grid['timestamp_utc']):
                ts_map[sched.for_session(sid)['start_utc'].iloc[0]] = ts_map[anchor] = (sid, anchor)
            where_b, params = (f'{td_expr} BETWEEN ? AND ?', [ids, day_start.date(), day_end.date()]) if frequency.kind == 'session' else ('b.timestamp_utc BETWEEN ? AND ?', [ids, min(ts_map).to_pydatetime(), max(ts_map).to_pydatetime()])
        else:
            where_b, params = 'b.timestamp_utc BETWEEN ? AND ?', [ids, start.to_pydatetime(), end.to_pydatetime()]
        # Never read b.factor (100% NULL in 20y DB); join equity_adjustment_factors_1d below.
        raw = self.connection.execute(f'SELECT b.instrument_id, b.timestamp_utc, CAST(b.open AS DOUBLE) AS open, CAST(b.high AS DOUBLE) AS high, CAST(b.low AS DOUBLE) AS low, CAST(b.close AS DOUBLE) AS close, CAST(b.volume AS DOUBLE) AS volume, {money_sql} AS money FROM main.{identifier(table)} b WHERE b.instrument_id IN (SELECT unnest(?)) AND {where_b} ORDER BY b.instrument_id, b.timestamp_utc', params).fetchdf()
        if raw.empty:
            return _empty_bars(self.calendar)
        raw['timestamp_utc'] = pd.to_datetime(raw['timestamp_utc'], utc=True)
        if coarse:
            mapped = raw['timestamp_utc'].map(ts_map)
            if mapped.isna().any():
                raise ValueError(f'{table} contains off-grid or non-calendar {frequency.canonical} timestamps')
            raw['session_id'], raw['timestamp_utc'] = [m[0] for m in mapped], pd.DatetimeIndex([m[1] for m in mapped], tz='UTC')
        else:
            raw = raw.merge(grid, how='left', on='timestamp_utc', validate='many_to_one')
            if raw['session_id'].isna().any():
                raise ValueError(f'{table} contains off-grid intraday timestamps')
        if raw[list(BAR_KEYS)].isna().any().any() or raw.duplicated(list(BAR_KEYS)).any():
            raise ValueError(f'{table} contains off-grid or duplicate price rows')
        raw = raw.loc[raw['timestamp_utc'].between(start, end)].reset_index(drop=True)
        if raw.empty:
            return _empty_bars(self.calendar)
        raw['_jd'] = pd.to_datetime(raw['session_id']).dt.date
        join_lo, join_hi = raw['_jd'].min(), raw['_jd'].max()
        for tbl in ('equity_adjustment_factors_1d', 'equity_daily_limits_and_halt'):
            assert_unique_join_keys(self.connection, tbl, instruments=ids, start_date=join_lo, end_date=join_hi)
        opt = lambda c: f'CAST(l.{c} AS DOUBLE) AS {c}' if c in halt_cols else f'CAST(NULL AS DOUBLE) AS {c}'
        adj = self.connection.execute('SELECT instrument_id, CAST(trade_date AS DATE) AS _jd, CAST(factor AS DOUBLE) AS factor FROM main.equity_adjustment_factors_1d WHERE instrument_id IN (SELECT unnest(?)) AND CAST(trade_date AS DATE) BETWEEN ? AND ?', [ids, join_lo, join_hi]).fetchdf()
        halt = self.connection.execute(f'SELECT l.instrument_id, CAST(l.trade_date AS DATE) AS _jd, {opt("pre_close")}, {opt("high_limit")}, {opt("low_limit")}, CAST(l.paused AS DOUBLE) AS paused FROM main.equity_daily_limits_and_halt l WHERE l.instrument_id IN (SELECT unnest(?)) AND CAST(l.trade_date AS DATE) BETWEEN ? AND ?', [ids, join_lo, join_hi]).fetchdf()
        adj['_jd'], halt['_jd'] = pd.to_datetime(adj['_jd']).dt.date, pd.to_datetime(halt['_jd']).dt.date
        result = raw.merge(adj, on=['instrument_id', '_jd'], how='left', validate='many_to_one').merge(halt, on=['instrument_id', '_jd'], how='left', validate='many_to_one')[[*BAR_KEYS, *_OUTPUT_FIELDS]].reset_index(drop=True)
        validate_observed_factors(result)
        result.attrs.update(sources=[table, 'equity_adjustment_factors_1d', 'equity_daily_limits_and_halt'], calendar_id=self.calendar.calendar_id, calendar_hash=self.calendar.calendar_hash)
        return result

    def read_execution_bars(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
        ids, (start, end) = _instrument_ids(instruments), _bounds(start_utc, end_utc)
        if start is None or end is None:
            raise ValueError('start_utc and end_utc are required')
        bars = self._query(ids, self._parse_frequency(frequency), start, end)
        tag_price_scale(bars, PriceScale.RAW)
        return bars

    def read_execution_view(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime) -> ExecutionView:
        return ExecutionView(self.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc), PriceScale.RAW)

    def read_signal_bars(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime, as_of_utc: datetime) -> pd.DataFrame:
        ids, (start, end), (as_of, _) = _instrument_ids(instruments), _bounds(start_utc, end_utc), _bounds(as_of_utc, None)
        if start is None or end is None or as_of is None:
            raise ValueError('start_utc, end_utc and as_of_utc are required')
        parsed = self._parse_frequency(frequency)
        raw = self._query(ids, parsed, start, as_of if parsed.kind in ('session', 'week') else as_of - parsed.duration)
        if raw.empty:
            tag_price_scale(raw, PriceScale.BACKWARD_PIT)
            return raw
        result = apply_pit_adjustment(raw.rename(columns={'instrument_id': 'code', 'timestamp_utc': 'date'})).rename(columns={'code': 'instrument_id', 'date': 'timestamp_utc'})
        result = result.loc[result['timestamp_utc'].le(end)].reset_index(drop=True)
        result.attrs.update(sources=raw.attrs.get('sources', []), calendar_id=self.calendar.calendar_id, calendar_hash=self.calendar.calendar_hash)
        tag_price_scale(result, PriceScale.BACKWARD_PIT)
        return result

    def read_signal_view(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime, as_of_utc: datetime) -> SignalView:
        return SignalView(self.read_signal_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc), PriceScale.BACKWARD_PIT)
