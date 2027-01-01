"""Canonical schema definitions and fail-closed validators for ``cn_equity_bars``."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import count
import os
from pathlib import Path
import stat
import threading
from types import MappingProxyType
from typing import Any
import weakref

import duckdb
import numpy as np
import pandas as pd

from utils.bars.catalog import identifier
from utils.data_store import unwrap_guarded_connection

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


_JOIN_KEY_CACHE_LOCK, _JOIN_KEY_CONN_SEQ, _MAX_VERIFIED_RANGES = threading.RLock(), count(1), 64


@dataclass
class _ConnJoinKeyState:
    token: int
    catalog_gens: dict[tuple[str, str, tuple[int, int, int, int, int]], str | None] = field(default_factory=dict)
    verified: dict[tuple[Any, ...], list[tuple[frozenset[str] | None, date | None, date | None]]] = field(default_factory=dict)


_JOIN_KEY_CONN_STATES: weakref.WeakKeyDictionary[Any, _ConnJoinKeyState] = weakref.WeakKeyDictionary()


def _file_stat_sig(resolved: Path, orig: Path) -> tuple[int, int, int, int, int] | None:
    try:
        if orig.resolve(strict=True) != resolved or os.path.lexists(f'{resolved}.wal') or os.path.lexists(f'{orig}.wal'):
            return None
        st = resolved.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) if (stat.S_ISREG(st.st_mode) and st.st_size > 0) else None
    except OSError:
        return None


def _resolve_ro_table_rev(conn: Any, state: _ConnJoinKeyState, table: str) -> tuple[Any, ...] | None:
    """Resolve current catalog/schema/file revision for ``main.<table>``; return None fail-closed."""
    try:
        rows = conn.execute(
            "SELECT current_database(), database_name, path, readonly, "
            "(EXISTS (SELECT 1 FROM duckdb_tables() WHERE database_name = 'temp' AND schema_name = 'main' AND lower(table_name) = lower(?)) "
            "OR EXISTS (SELECT 1 FROM duckdb_views() WHERE database_name = 'temp' AND schema_name = 'main' AND lower(view_name) = lower(?))) "
            "FROM duckdb_databases() WHERE NOT internal AND (database_name = current_database() OR database_name = 'main')",
            [table, table],
        ).fetchall()
    except (duckdb.Error, TypeError, ValueError, RuntimeError, AttributeError):
        return None
    cur_row = None
    for row in rows:
        if len(row) != 5:
            return None
        cur_db, db_name, raw_path, readonly, temp_shadowed = row
        if temp_shadowed is not False:
            return None
        if db_name == 'main' and db_name != cur_db:
            return None
        if db_name == cur_db:
            cur_row = (db_name, raw_path, readonly)
    if cur_row is None or cur_row[2] is not True or not isinstance(cur_row[1], str) or cur_row[1].strip() in ('', ':memory:'):
        return None
    db_name, raw_path, _ = cur_row
    orig = Path(raw_path.strip())
    try:
        resolved = orig.resolve(strict=True)
    except OSError:
        return None
    sig = _file_stat_sig(resolved, orig)
    if sig is None:
        return None
    cat_key = (db_name, str(resolved), sig)
    with _JOIN_KEY_CACHE_LOCK:
        has_gen = cat_key in state.catalog_gens
        gen = state.catalog_gens.get(cat_key)
    if not has_gen:
        gen = None
        try:
            if conn.execute(
                "SELECT 1 FROM duckdb_tables() WHERE database_name = ? AND schema_name = 'meta' AND table_name = 'cache_revision' LIMIT 1",
                [db_name],
            ).fetchone():
                rev_rows = conn.execute(f'SELECT generation FROM {identifier(db_name)}.meta.cache_revision').fetchall()
                if len(rev_rows) != 1 or not isinstance(rev_rows[0][0], str) or not rev_rows[0][0].strip():
                    return None
                gen = rev_rows[0][0]
        except (duckdb.Error, TypeError, ValueError, RuntimeError, AttributeError):
            return None
        with _JOIN_KEY_CACHE_LOCK:
            state.catalog_gens[cat_key] = gen
    return (state.token, db_name, 'main', table, str(resolved), sig, gen)


def _range_covers(verified: tuple[frozenset[str] | None, date | None, date | None], req_ids: frozenset[str] | None, req_start: date | None, req_end: date | None) -> bool:
    v_ids, v_start, v_end = verified
    if v_ids is not None and (req_ids is None or not (req_ids <= v_ids)):
        return False
    return (v_start is None and v_end is None) or (None not in (req_start, req_end, v_start, v_end) and v_start <= req_start and req_end <= v_end)


def _record_verified_range(ranges: list[tuple[frozenset[str] | None, date | None, date | None]], req_ids: frozenset[str] | None, req_start: date | None, req_end: date | None) -> None:
    new_start, new_end, kept = req_start, req_end, []
    for entry in ranges:
        v_ids, v_start, v_end = entry
        if v_ids == req_ids and None not in (new_start, new_end, v_start, v_end) and (v_start - new_end).days <= 1 and (new_start - v_end).days <= 1:
            new_start, new_end = min(new_start, v_start), max(new_end, v_end)
        elif not _range_covers((req_ids, new_start, new_end), v_ids, v_start, v_end):
            kept.append(entry)
    kept.append((req_ids, new_start, new_end))
    ranges[:] = kept[-_MAX_VERIFIED_RANGES:]


def assert_unique_join_keys(conn: duckdb.DuckDBPyConnection, table: str, *, instruments: Iterable[str] | None = None, start_date: date | None = None, end_date: date | None = None) -> None:
    has_dates = start_date is not None and end_date is not None
    req_start, req_end = (_to_date(start_date), _to_date(end_date)) if has_dates else (None, None)
    req_ids = frozenset(instruments) if instruments is not None else None
    state: _ConnJoinKeyState | None = None
    rev_key: tuple[Any, ...] | None = None
    if (req_ids is None or bool(req_ids)) and (not has_dates or (req_start is not None and req_end is not None and req_start <= req_end)):
        raw_conn = unwrap_guarded_connection(conn)
        with _JOIN_KEY_CACHE_LOCK:
            if (state := _JOIN_KEY_CONN_STATES.get(raw_conn)) is None:
                try:
                    state = _ConnJoinKeyState(token=next(_JOIN_KEY_CONN_SEQ))
                    _JOIN_KEY_CONN_STATES[raw_conn] = state
                except TypeError:
                    state = None
        if state is not None and (rev_key := _resolve_ro_table_rev(conn, state, table)) is not None:
            with _JOIN_KEY_CACHE_LOCK:
                if any(_range_covers(r, req_ids, req_start, req_end) for r in state.verified.get(rev_key, ())):
                    return
    require_native_table(conn, table, required_columns=('instrument_id', 'trade_date'))
    clauses = [*(['instrument_id IN (SELECT unnest(?))'] if req_ids is not None else []), *(['CAST(trade_date AS DATE) BETWEEN ? AND ?'] if has_dates else [])]
    params: list[object] = [*([list(req_ids)] if req_ids is not None else []), *([req_start, req_end] if has_dates else [])]
    where_clause = f" WHERE {' AND '.join(clauses)}" if clauses else ''
    bad = conn.execute(f'SELECT instrument_id, CAST(trade_date AS DATE) AS td, count(*) FROM main.{identifier(table)}{where_clause} GROUP BY 1, 2 HAVING instrument_id IS NULL OR td IS NULL OR count(*) > 1 LIMIT 1', params).fetchone()
    if bad is not None:
        raise NativeSchemaError(NATIVE_JOIN_KEY_DUPLICATE, f'{table} invalid/duplicate key ({bad[0]!r}, {bad[1]}, n={bad[2]})')
    if state is not None and rev_key is not None:
        with _JOIN_KEY_CACHE_LOCK:
            _record_verified_range(state.verified.setdefault(rev_key, []), req_ids, req_start, req_end)


_CORE_BAR_COLS: tuple[str, ...] = ('open', 'high', 'low', 'close', 'volume')
_OHLC_COLS: tuple[str, ...] = ('open', 'high', 'low', 'close')
AUX_PRICE_COLS: tuple[str, ...] = ('pre_close', 'high_limit', 'low_limit')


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


def finite_ohlc_mask(frame: pd.DataFrame) -> pd.Series:
    """Return True where all four OHLC columns are present and finite."""
    if frame.empty or any(c not in frame.columns for c in _OHLC_COLS):
        return pd.Series(False, index=frame.index, dtype=bool)
    vals = frame[list(_OHLC_COLS)].to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(np.isfinite(vals).all(axis=1), index=frame.index, dtype=bool)


def _core_observed_mask(frame: pd.DataFrame, *, allow_zero_volume: bool = False) -> pd.Series:
    price_cols = [c for c in _OHLC_COLS if c in frame.columns]
    observed = frame[price_cols].notna().any(axis=1) if price_cols else pd.Series(False, index=frame.index, dtype=bool)
    if 'volume' in frame.columns:
        vol_raw = frame['volume']
        if allow_zero_volume:
            vol_num = pd.to_numeric(vol_raw, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
            observed = observed | (vol_raw.notna() & pd.Series(~np.isfinite(vol_num) | (vol_num != 0.0), index=frame.index, dtype=bool))
        else:
            observed = observed | vol_raw.notna()
    if 'money' in frame.columns:
        money_raw = frame['money']
        money_num = pd.to_numeric(money_raw, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
        observed = observed | (money_raw.notna() & pd.Series(~np.isfinite(money_num) | (money_num != 0.0), index=frame.index, dtype=bool))
    return observed


def halted_placeholder_mask(frame: pd.DataFrame, *, allow_zero_volume: bool = False) -> pd.Series:
    """Return True for explicitly paused rows with NULL OHLCV (or zero volume when allowed) and NULL/zero money."""
    if frame.empty or 'paused' not in frame.columns or not any(c in frame.columns for c in _CORE_BAR_COLS):
        return pd.Series(False, index=frame.index, dtype=bool)
    paused = pd.to_numeric(frame['paused'], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    is_halted = pd.Series(np.isfinite(paused) & (paused != 0.0), index=frame.index, dtype=bool)
    return is_halted & ~_core_observed_mask(frame, allow_zero_volume=allow_zero_volume)


def validate_observed_factors(
    frame: pd.DataFrame,
    *,
    allow_halted_placeholders: bool = False,
    halted_placeholder_rows: pd.Series | None = None,
) -> None:
    if frame.empty:
        return
    if 'factor' not in frame.columns:
        raise NativeSchemaError(NATIVE_FACTOR_INVALID, 'factor column missing from joined bars')
    has_obs_cols = any(c in frame.columns for c in (*_CORE_BAR_COLS, *AUX_PRICE_COLS, 'money'))
    if allow_halted_placeholders and halted_placeholder_rows is not None:
        # Every weekly coordinate needs a factor unless the entire week is
        # confirmed halted and the original bar has no trade observations.
        exempt = halted_placeholder_rows.reindex(frame.index, fill_value=False).astype(bool)
        observed = ~(exempt & halted_placeholder_mask(frame, allow_zero_volume=True))
    elif not has_obs_cols:
        observed = pd.Series(True, index=frame.index, dtype=bool)
    else:
        observed = _core_observed_mask(frame)
        aux_cols = [c for c in AUX_PRICE_COLS if c in frame.columns]
        if aux_cols:
            observed = observed | frame[aux_cols].notna().any(axis=1)
        if allow_halted_placeholders:
            observed = observed & ~halted_placeholder_mask(frame)
    if observed.any() and invalid_factor_mask(frame.loc[observed, 'factor']).any():
        raise NativeSchemaError(NATIVE_FACTOR_INVALID, 'Observed bars contain NULL/non-finite/non-positive factor')


def table_date_coverage(conn: duckdb.DuckDBPyConnection, table: str, *, date_column: str = 'trade_date', field: str | None = None, where_sql: str = '', params: Sequence[object] = ()) -> tuple[date, date]:
    require_native_table(conn, table, required_columns=(date_column,), field=field)
    where_clause = f' WHERE {where_sql}' if where_sql else ''
    lo, hi = conn.execute(f'SELECT min(CAST({identifier(date_column)} AS DATE)), max(CAST({identifier(date_column)} AS DATE)) FROM main.{identifier(table)}{where_clause}', list(params)).fetchone()
    if lo is None or hi is None:
        raise MissingNativeFieldError(field or date_column, table=table, reason='empty_table')
    return _to_date(lo), _to_date(hi)


def probe_boolean_field_status(conn: duckdb.DuckDBPyConnection, table: str, field: str, trade_date: date, instruments: Iterable[str]) -> dict[str, str]:
    require_native_table(conn, table, required_columns=('instrument_id', 'trade_date', field), field=field)
    lo, hi = table_date_coverage(conn, table, field=field)
    if trade_date < lo or trade_date > hi:
        raise MissingNativeFieldError(field, table=table, reason=f'out_of_coverage:{trade_date}_not_in_{lo}..{hi}')
    inst_list = list(instruments)
    if not inst_list:
        return {}
    assert_unique_join_keys(conn, table, instruments=inst_list, start_date=trade_date, end_date=trade_date)
    by_id = dict(conn.execute(f'SELECT instrument_id, CAST({identifier(field)} AS BOOLEAN) FROM main.{identifier(table)} WHERE CAST(trade_date AS DATE)=? AND instrument_id IN (SELECT unnest(?))', [trade_date, inst_list]).fetchall())
    return {i: ('missing_row' if i not in by_id else ('null' if by_id[i] is None else ('true' if by_id[i] else 'false'))) for i in inst_list}
