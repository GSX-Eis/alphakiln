"""Native trading calendar loader reading ``main.ref_trading_calendar``."""
from __future__ import annotations

from datetime import date, timedelta

import duckdb
import pandas as pd

from utils.session_calendar import SessionCalendar

from .native_schema import CALENDAR_ID, MissingNativeFieldError, NativeSchemaError, require_native_table, table_date_coverage


def load_cn_equity_calendar(conn: duckdb.DuckDBPyConnection, *, start: str | pd.Timestamp | date, end: str | pd.Timestamp | date, calendar_id: str = CALENDAR_ID) -> SessionCalendar:
    """Build a ``SessionCalendar`` directly from ``main.ref_trading_calendar(trade_date, is_open)``."""
    cols = require_native_table(conn, 'ref_trading_calendar', required_columns=('trade_date', 'is_open'), field='trade_date')
    start_day, end_day = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if pd.isna(start_day) or pd.isna(end_day) or start_day > end_day:
        raise ValueError('Calendar start must not follow end')
    cal_filter = 'calendar_id = ?' if 'calendar_id' in cols else ''
    cal_params: list[object] = [calendar_id] if cal_filter else []
    lo, hi = table_date_coverage(conn, 'ref_trading_calendar', field='trade_date', where_sql=cal_filter, params=cal_params)
    if start_day.date() < lo or end_day.date() > hi:
        raise MissingNativeFieldError('trade_date', table='ref_trading_calendar', reason=f'out_of_coverage:{start_day.date()}..{end_day.date()}_not_in_{lo}..{hi}')
    where = 'CAST(trade_date AS DATE) BETWEEN ? AND ?' + (f' AND {cal_filter}' if cal_filter else '')
    rows = conn.execute(f'SELECT CAST(trade_date AS DATE) AS td, CAST(is_open AS BOOLEAN) FROM main.ref_trading_calendar WHERE {where} ORDER BY td', [start_day.date(), end_day.date(), *cal_params]).fetchall()
    seen: set[date] = set()
    open_days: list[pd.Timestamp] = []
    for td, is_open in rows:
        if td is None or is_open is None or td in seen:
            raise NativeSchemaError('CALENDAR_INVALID', f'ref_trading_calendar invalid/duplicate row on {td}')
        seen.add(td)
        if is_open:
            open_days.append(pd.Timestamp(td))
    start_d, end_d = start_day.date(), end_day.date()
    expected_days = (end_d - start_d).days + 1
    if len(seen) != expected_days:
        missing = next(start_d + timedelta(days=i) for i in range(expected_days) if (start_d + timedelta(days=i)) not in seen)
        raise NativeSchemaError('CALENDAR_INVALID', f'ref_trading_calendar missing calendar date(s) in {start_d}..{end_d}, first missing {missing}')
    if not open_days:
        raise MissingNativeFieldError('is_open', table='ref_trading_calendar', reason='no_open_sessions_in_range')
    return SessionCalendar.from_verified_sessions(open_days, start_day, end_day, calendar_id=calendar_id, template_calendar=CALENDAR_ID)
