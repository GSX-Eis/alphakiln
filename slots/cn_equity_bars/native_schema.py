"""Canonical schema definitions and fail-closed validators for ``cn_equity_bars``."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from types import MappingProxyType

import duckdb
import numpy as np
import pandas as pd

from utils.bars.catalog import identifier

PROVIDER_KIND, MARKET_DOMAIN, TIMEZONE, CALENDAR_ID = 'cn_equity_bars', 'cn_equity', 'Asia/Shanghai', 'XSHG'
BAR_KEYS: tuple[str, ...] = ('instrument_id', 'timestamp_utc', 'session_id')
BAR_TABLES: MappingProxyType[str, str] = MappingProxyType({'1d': 'market_bars_1d', '5min': 'market_bars_5min', '15min': 'market_bars_15min', '30min': 'market_bars_30min', '60min': 'market_bars_60min', '1w': 'market_bars_1w'})
CORE_TABLES: tuple[str, ...] = (*BAR_TABLES.values(), 'equity_adjustment_factors_1d', 'equity_daily_limits_and_halt', 'equity_valuation_1d', 'fundamental_balance_events', 'fundamental_income_events', 'fundamental_cashflow_events', 'fundamental_indicator_events', 'index_bars_1d', 'index_constituents_daily')
TIER1_TABLES: tuple[str, ...] = ('ref_security_master', 'ref_trading_calendar', 'equity_st_status_1d', 'equity_industry_membership_1d')
OPEN_VISIBLE_FIELDS: frozenset[str] = frozenset({'list_date', 'list_days', 'is_new_stock', 'exchange', 'board', 'security_type', 'is_st', 'paused', 'high_limit', 'low_limit', 'pre_close', 'index_code', 'sw_l1_code', 'sw_l1_name', 'sw_l2_code', 'sw_l2_name', 'zjw_code', 'zjw_name'})
EOD_SNAPSHOT_FIELDS: frozenset[str] = frozenset({'capitalization', 'circulating_cap', 'market_cap', 'circulating_market_cap', 'turnover_ratio', 'pe_ratio', 'pb_ratio', 'ps_ratio', 'pcf_ratio', 'close'})
ADJ_REF_DATE_NOT_UNIQUE, NATIVE_JOIN_KEY_DUPLICATE = 'ADJ_REF_DATE_NOT_UNIQUE', 'NATIVE_JOIN_KEY_DUPLICATE'
NATIVE_FACTOR_INVALID, MISSING_NATIVE_FIELD = 'NATIVE_FACTOR_INVALID', 'MISSING_NATIVE_FIELD'


class NativeSchemaError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f'{code}: {message}')


class MissingNativeFieldError(NativeSchemaError):
    def __init__(self, field: str, *, table: str, reason: str) -> None:
        self.field, self.table, self.reason = field, table, reason
        super().__init__(MISSING_NATIVE_FIELD, f'{table}.{field} unavailable ({reason})')


def _to_date(val: object) -> date:
    return val if isinstance(val, date) and not isinstance(val, datetime) else pd.Timestamp(val).date()


def require_native_table(conn: duckdb.DuckDBPyConnection, table: str, *, required_columns: Sequence[str] = (), field: str | None = None) -> dict[str, str]:
    cols = dict(conn.execute("SELECT column_name, data_type FROM information_schema.columns WHERE table_schema='main' AND table_name=? ORDER BY ordinal_position", [table]).fetchall())
    if not cols:
        raise MissingNativeFieldError(field or '*', table=table, reason='table_missing')
    if missing := [c for c in required_columns if c not in cols]:
        raise MissingNativeFieldError(missing[0], table=table, reason=f'columns_missing:{",".join(missing)}')
    return cols


def trade_date_sql_expr(column: str = 'b.timestamp_utc', col_type: str = 'TIMESTAMPTZ') -> str:
    tz_expr = column if ('WITH TIME ZONE' in col_type.upper() or 'TIMESTAMPTZ' in col_type.upper()) else f"({column} AT TIME ZONE 'UTC')"
    return f"CAST(timezone('{TIMEZONE}', {tz_expr}) AS DATE)"


def utc_to_local_trade_date(timestamp: pd.Timestamp | datetime) -> date:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        raise ValueError('timestamp_utc must be timezone-aware UTC')
    return ts.tz_convert(TIMEZONE).date()


def assert_single_ref_date(conn: duckdb.DuckDBPyConnection) -> date:
    require_native_table(conn, 'equity_adjustment_factors_1d', required_columns=('instrument_id', 'trade_date', 'factor', 'ref_date'), field='ref_date')
    distinct_cnt, null_cnt, ref_val = conn.execute('SELECT count(DISTINCT ref_date), count(*) FILTER (WHERE ref_date IS NULL), min(ref_date) FROM main.equity_adjustment_factors_1d').fetchone()
    if int(null_cnt) > 0 or int(distinct_cnt) != 1 or ref_val is None:
        raise NativeSchemaError(ADJ_REF_DATE_NOT_UNIQUE, f'distinct={distinct_cnt}, nulls={null_cnt}')
    return _to_date(ref_val)


def assert_unique_join_keys(conn: duckdb.DuckDBPyConnection, table: str, *, instruments: Sequence[str] | None = None, start_date: date | None = None, end_date: date | None = None) -> None:
    require_native_table(conn, table, required_columns=('instrument_id', 'trade_date'))
    clauses = [*(['instrument_id IN (SELECT unnest(?))'] if instruments is not None else []), *(['CAST(trade_date AS DATE) BETWEEN ? AND ?'] if start_date is not None and end_date is not None else [])]
    params: list[object] = [*([list(instruments)] if instruments is not None else []), *([start_date, end_date] if start_date is not None and end_date is not None else [])]
    where_clause = f" WHERE {' AND '.join(clauses)}" if clauses else ''
    bad = conn.execute(f'SELECT instrument_id, CAST(trade_date AS DATE) AS td, count(*) FROM main.{identifier(table)}{where_clause} GROUP BY 1, 2 HAVING instrument_id IS NULL OR td IS NULL OR count(*) > 1 LIMIT 1', params).fetchone()
    if bad is not None:
        raise NativeSchemaError(NATIVE_JOIN_KEY_DUPLICATE, f'{table} invalid/duplicate key ({bad[0]!r}, {bad[1]}, n={bad[2]})')


_CORE_BAR_COLS: tuple[str, ...] = ('open', 'high', 'low', 'close', 'volume')


def invalid_factor_mask(series: pd.Series) -> pd.Series:
    """Return True where adjustment factors are missing, boolean, non-finite, or non-positive."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return pd.Series(True, index=series.index, dtype=bool)
    if pd.api.types.is_numeric_dtype(series.dtype):
        vals = series.to_numpy(dtype=float, na_value=np.nan)
        return pd.Series(~np.isfinite(vals) | (vals <= 0.0), index=series.index, dtype=bool)
    valid_type = series.map(lambda v: not isinstance(v, (bool, np.bool_)))
    vals = pd.to_numeric(series.where(valid_type), errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(~valid_type.to_numpy(dtype=bool) | ~np.isfinite(vals) | (vals <= 0.0), index=series.index, dtype=bool)


def _core_observed_mask(frame: pd.DataFrame) -> pd.Series:
    bar_cols = [c for c in _CORE_BAR_COLS if c in frame.columns]
    observed = frame[bar_cols].notna().any(axis=1) if bar_cols else pd.Series(False, index=frame.index, dtype=bool)
    if 'money' in frame.columns:
        money_raw = frame['money']
        money_num = pd.to_numeric(money_raw, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
        observed = observed | (money_raw.notna() & pd.Series(~np.isfinite(money_num) | (money_num != 0.0), index=frame.index, dtype=bool))
    return observed


def halted_placeholder_mask(frame: pd.DataFrame) -> pd.Series:
    """Return True for explicitly paused rows with NULL OHLCV and NULL/zero money."""
    if frame.empty or 'paused' not in frame.columns or not any(c in frame.columns for c in _CORE_BAR_COLS):
        return pd.Series(False, index=frame.index, dtype=bool)
    paused = pd.to_numeric(frame['paused'], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    is_halted = pd.Series(np.isfinite(paused) & (paused != 0.0), index=frame.index, dtype=bool)
    return is_halted & ~_core_observed_mask(frame)


def validate_observed_factors(frame: pd.DataFrame, *, allow_halted_placeholders: bool = False) -> None:
    if frame.empty:
        return
    if 'factor' not in frame.columns:
        raise NativeSchemaError(NATIVE_FACTOR_INVALID, 'factor column missing from joined bars')
    has_obs_cols = any(c in frame.columns for c in (*_CORE_BAR_COLS, 'pre_close', 'money'))
    if not has_obs_cols:
        observed = pd.Series(True, index=frame.index, dtype=bool)
    else:
        observed = _core_observed_mask(frame)
        if 'pre_close' in frame.columns:
            pre_close_obs = frame['pre_close'].notna()
            if allow_halted_placeholders:
                pre_close_obs = pre_close_obs & ~halted_placeholder_mask(frame)
            observed = observed | pre_close_obs
    if observed.any() and invalid_factor_mask(frame.loc[observed, 'factor']).any():
        raise NativeSchemaError(NATIVE_FACTOR_INVALID, 'Observed bars contain NULL/non-finite/non-positive factor')


def table_date_coverage(conn: duckdb.DuckDBPyConnection, table: str, *, date_column: str = 'trade_date', field: str | None = None, where_sql: str = '', params: Sequence[object] = ()) -> tuple[date, date]:
    require_native_table(conn, table, required_columns=(date_column,), field=field)
    where_clause = f' WHERE {where_sql}' if where_sql else ''
    lo, hi = conn.execute(f'SELECT min(CAST({identifier(date_column)} AS DATE)), max(CAST({identifier(date_column)} AS DATE)) FROM main.{identifier(table)}{where_clause}', list(params)).fetchone()
    if lo is None or hi is None:
        raise MissingNativeFieldError(field or date_column, table=table, reason='empty_table')
    return _to_date(lo), _to_date(hi)


def probe_boolean_field_status(conn: duckdb.DuckDBPyConnection, table: str, field: str, trade_date: date, instruments: Sequence[str]) -> dict[str, str]:
    require_native_table(conn, table, required_columns=('instrument_id', 'trade_date', field), field=field)
    lo, hi = table_date_coverage(conn, table, field=field)
    if trade_date < lo or trade_date > hi:
        raise MissingNativeFieldError(field, table=table, reason=f'out_of_coverage:{trade_date}_not_in_{lo}..{hi}')
    if not instruments:
        return {}
    assert_unique_join_keys(conn, table, instruments=instruments, start_date=trade_date, end_date=trade_date)
    by_id = dict(conn.execute(f'SELECT instrument_id, CAST({identifier(field)} AS BOOLEAN) FROM main.{identifier(table)} WHERE CAST(trade_date AS DATE)=? AND instrument_id IN (SELECT unnest(?))', [trade_date, list(instruments)]).fetchall())
    return {i: ('missing_row' if i not in by_id else ('null' if by_id[i] is None else ('true' if by_id[i] else 'false'))) for i in instruments}
