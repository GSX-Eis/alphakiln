"""Native A-share Universe querying canonical Tier-1 and core tables without TEMP VIEWs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from utils.bars.catalog import identifier
from utils.contracts.bar_contracts import _utc
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import InstrumentSpec
from utils.stock_pool_schedule import generate_rebalance_dates, load_pool_policy, resolve_schedule

from .native_schema import (
    EOD_SNAPSHOT_FIELDS, MissingNativeFieldError, OPEN_VISIBLE_FIELDS, PROVIDER_KIND,
    assert_unique_join_keys, probe_boolean_field_status, require_native_table,
    table_date_coverage, trade_date_sql_expr, utc_to_local_trade_date,
)

DEFAULT_UNIVERSES_YAML = Path(__file__).resolve().parents[2] / 'config' / 'markets' / 'cn_equity_bars_v1' / 'universes.yaml'
_INDUSTRY_FIELDS = frozenset({'sw_l1_code', 'sw_l1_name', 'sw_l2_code', 'sw_l2_name', 'zjw_code', 'zjw_name'})
_HALT_FIELDS = frozenset({'paused', 'high_limit', 'low_limit', 'pre_close'})
_VALUATION_FIELDS = EOD_SNAPSHOT_FIELDS - {'close'}
_MASTER_OPT_FIELDS = frozenset({'exchange', 'board', 'security_type'})
_CN_VENUE_SUFFIXES: tuple[tuple[str, str], ...] = (
    ('.XSHG', 'XSHG'),
    ('.XSHE', 'XSHE'),
    ('.XBEJ', 'XBEJ'),
    ('.BJSE', 'XBEJ'),
)


def _infer_cn_venue(instrument_id: str) -> str | None:
    if not isinstance(instrument_id, str):
        return None
    upper = instrument_id.strip().upper()
    for suffix, venue in _CN_VENUE_SUFFIXES:
        if upper.endswith(suffix):
            return venue
    return None


@dataclass(frozen=True)
class UniverseFilter:
    field: str
    operator: str
    value: Any


@dataclass(frozen=True)
class UniverseDefinition:
    filters: tuple[Any, ...]
    max_stocks: int | None = None
    sort_by: str | None = None
    ascending: bool = False
    min_listing_days: int = 60


_BUILTIN_UNIVERSES: dict[str, UniverseDefinition] = {
    'all_a': UniverseDefinition((UniverseFilter('paused', '==', 0), UniverseFilter('is_st', '==', 0), UniverseFilter('is_new_stock', '==', 0))),
    'csi300': UniverseDefinition((UniverseFilter('paused', '==', 0), UniverseFilter('is_st', '==', 0), UniverseFilter('index_code', '==', '000300.XSHG'))),
    'csi500': UniverseDefinition((UniverseFilter('paused', '==', 0), UniverseFilter('is_st', '==', 0), UniverseFilter('index_code', '==', '000905.XSHG'))),
    'wind_micro': UniverseDefinition((UniverseFilter('paused', '==', 0), UniverseFilter('is_st', '==', 0), UniverseFilter('index_code', '==', '8841431.WI'), UniverseFilter('is_new_stock', '==', 0), UniverseFilter('market_cap', 'percentile_between', (20, 80))), max_stocks=500),
}


def _apply_filter(frame: pd.DataFrame, flt: Any) -> pd.DataFrame:
    field, op, val, s = flt.field, flt.operator, flt.value, frame[flt.field]
    if field in ('is_st', 'paused', 'is_new_stock'):
        if op not in ('==', '!=') or val not in (0, 1, False, True, '0', '1', 'false', 'true', 'False', 'True'):
            raise ValueError(f'Boolean filter on {field!r} requires ==/!= and bool/0/1')
        return frame.loc[s.notna() & s.eq((val in (1, True, '1', 'true', 'True')) == (op == '=='))]
    if op in ('percentile_bottom', 'percentile_top', 'percentile_between'):
        valid = frame.loc[s.notna()]
        if valid.empty:
            return valid
        vals = pd.to_numeric(valid[field], errors='raise').to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f'Non-finite percentile values for {field!r}')
        if op == 'percentile_bottom':
            return valid.loc[vals <= float(np.percentile(vals, float(val)))]
        if op == 'percentile_top':
            return valid.loc[vals >= float(np.percentile(vals, 100.0 - float(val)))]
        lo_t, hi_t = np.percentile(vals, [float(val[0]), float(val[1])])
        return valid.loc[(vals >= float(lo_t)) & (vals <= float(hi_t))]
    ops = {'==': s.eq, '!=': s.ne, '>': s.gt, '>=': s.ge, '<': s.lt, '<=': s.le, 'between': lambda v: s.between(v[0], v[1]), 'in': s.isin, 'not_in': lambda v: ~s.isin(v)}
    if op not in ops:
        raise ValueError(f'Unsupported universe filter operator: {op!r}')
    return frame.loc[s.notna() & ops[op](val)]


def _merge_daily(conn: duckdb.DuckDBPyConnection, df: pd.DataFrame, table: str, td: date, ids: list[str], cols: list[str], *, check_cov: bool = False, bool_cols: frozenset[str] = frozenset(), str_cols: frozenset[str] = frozenset()) -> pd.DataFrame:
    require_native_table(conn, table, required_columns=('instrument_id', 'trade_date', *cols), field=cols[0])
    if check_cov and not (lo := table_date_coverage(conn, table, field=cols[0]))[0] <= td <= lo[1]:
        raise MissingNativeFieldError(cols[0], table=table, reason=f'out_of_coverage:{td}_not_in_{lo[0]}..{lo[1]}')
    assert_unique_join_keys(conn, table, instruments=ids, start_date=td, end_date=td)
    sel = ', '.join(f'CAST({identifier(c)} AS BOOLEAN) AS {identifier(c)}' if c in bool_cols else (identifier(c) if c in str_cols else f'CAST({identifier(c)} AS DOUBLE) AS {identifier(c)}') for c in cols)
    sub = conn.execute(f'SELECT instrument_id, {sel} FROM main.{identifier(table)} WHERE CAST(trade_date AS DATE)=? AND instrument_id IN (SELECT unnest(?))', [td, ids]).fetchdf()
    return df.merge(sub, on='instrument_id', how='left', validate='one_to_one')


class CnEquityUniverse:
    """Native PIT stock pool selector reading canonical ``instrument_id`` / ``trade_date`` tables."""

    provider_kind, supports_historical_revision = PROVIDER_KIND, False

    def __init__(self, connection: duckdb.DuckDBPyConnection, calendar: SessionCalendar, universes: Mapping[str, UniverseDefinition] | None = None, *, policy_path: str | Path | None = None) -> None:
        self.connection, self.calendar, self.universes = connection, calendar, {**_BUILTIN_UNIVERSES, **(universes or {})}
        self._policy_path = Path(policy_path) if policy_path is not None else DEFAULT_UNIVERSES_YAML
        self._spec_cache: dict[str, InstrumentSpec] = {}

    def rebalance_dates(self, start: str | pd.Timestamp, end: str | pd.Timestamp, *, schedule: dict[str, Any] | None = None, legacy: str = 'monthly', months: int = 1, allow_missing_previous: bool = False) -> pd.DatetimeIndex:
        return generate_rebalance_dates(self.calendar, start, end, resolve_schedule(load_pool_policy(self._policy_path), schedule=schedule, legacy=legacy, months=months), allow_missing_previous=allow_missing_previous)

    def _visibility_dates(self, as_of_utc: datetime) -> tuple[date | None, date | None]:
        _utc(as_of_utc, 'as_of_utc')
        anchor = pd.Timestamp(as_of_utc)
        day = pd.Timestamp(utc_to_local_trade_date(anchor))
        self.calendar.validate_coverage(day, day)
        session, prior = self.calendar.session_on(day), self.calendar.sessions(end=day)
        prev_day = prior[prior < day][-1].date() if (prior < day).any() else None
        return (prev_day, prev_day) if (session is None or anchor < session.segments[0][0]) else ((day.date(), prev_day) if anchor < session.segments[-1][1] else (day.date(), day.date()))

    def _index_members(self, index_code: str, td: date) -> list[str]:
        require_native_table(self.connection, 'index_constituents_daily', required_columns=('index_code', 'instrument_id', 'trade_date'), field='index_code')
        return [r[0] for r in self.connection.execute('SELECT DISTINCT instrument_id FROM main.index_constituents_daily WHERE index_code=? AND CAST(trade_date AS DATE)=? ORDER BY instrument_id', [index_code, td]).fetchall()]

    def resolve_universe(self, universe_id: str, *, as_of_utc: datetime) -> list[str]:
        open_date, eod_date = self._visibility_dates(as_of_utc)
        if open_date is None:
            return []
        definition = self.universes.get(universe_id)
        if definition is None:
            return self._index_members(universe_id, open_date)
        if definition.sort_by == 'index_code':
            raise MissingNativeFieldError('index_code', table='universe', reason='sort_by_unsupported')
        req = {f.field for f in definition.filters} | ({definition.sort_by} if definition.sort_by else set())
        if 'delist_date' in req:
            raise MissingNativeFieldError('delist_date', table='ref_security_master', reason='future_lookahead_unsupported')
        if unknown := (req - OPEN_VISIBLE_FIELDS - EOD_SNAPSHOT_FIELDS):
            raise MissingNativeFieldError(sorted(unknown)[0], table='universe', reason='unknown_field')
        req_master = sorted(req & _MASTER_OPT_FIELDS)
        cols = require_native_table(self.connection, 'ref_security_master', required_columns=('instrument_id', 'list_date', *req_master), field=req_master[0] if req_master else 'list_date')
        opt = [c for c in ('delist_date', 'exchange', 'board', 'security_type') if c in cols]
        select_cols = ', '.join(['instrument_id', 'CAST(list_date AS DATE) AS list_date', *(f'CAST({c} AS DATE) AS {c}' if c == 'delist_date' else c for c in opt)])
        df = self.connection.execute(f'SELECT {select_cols} FROM main.ref_security_master ORDER BY instrument_id').fetchdf()
        if df['instrument_id'].duplicated().any():
            raise ValueError('Duplicate instrument_id in ref_security_master')
        open_ts, list_ts = pd.Timestamp(open_date), pd.to_datetime(df['list_date'])
        delist_ts = pd.to_datetime(df['delist_date']) if 'delist_date' in df else pd.Series(pd.NaT, index=df.index)
        df = df.loc[list_ts.notna() & (list_ts <= open_ts) & (delist_ts.isna() | (delist_ts > open_ts))].copy()
        if 'delist_date' in df.columns:
            df = df.drop(columns=['delist_date'])
        if df.empty:
            return []
        df['list_days'] = (open_ts - pd.to_datetime(df['list_date'])).dt.days
        df['is_new_stock'] = df['list_days'] < definition.min_listing_days
        for flt in definition.filters:
            if flt.field == 'index_code':
                codes = [str(flt.value)] if flt.operator == '==' else ([str(c) for c in flt.value] if flt.operator == 'in' else None)
                if codes is None:
                    raise ValueError(f'Unsupported index_code operator: {flt.operator!r}')
                df = df.loc[df['instrument_id'].isin(set().union(*(self._index_members(c, open_date) for c in codes)))]
        if df.empty:
            return []
        ids = df['instrument_id'].tolist()
        if 'is_st' in req:
            st = probe_boolean_field_status(self.connection, 'equity_st_status_1d', 'is_st', open_date, ids)
            df['is_st'] = df['instrument_id'].map(lambda i: True if st[i] == 'true' else (False if st[i] == 'false' else None))
        for table, fields, cov, bcols, scols in (('equity_daily_limits_and_halt', sorted(req & _HALT_FIELDS), False, frozenset({'paused'}), frozenset()), ('equity_industry_membership_1d', sorted(req & _INDUSTRY_FIELDS), True, frozenset(), _INDUSTRY_FIELDS)):
            if fields:
                df = _merge_daily(self.connection, df, table, open_date, ids, fields, check_cov=cov, bool_cols=bcols, str_cols=scols)
        if req & EOD_SNAPSHOT_FIELDS:
            if eod_date is None:
                return []
            if val_cols := sorted(req & _VALUATION_FIELDS):
                df = _merge_daily(self.connection, df, 'equity_valuation_1d', eod_date, ids, val_cols)
            if 'close' in req:
                bcols = require_native_table(self.connection, 'market_bars_1d', required_columns=('instrument_id', 'timestamp_utc', 'close'), field='close')
                df = df.merge(self.connection.execute(f'SELECT instrument_id, CAST(close AS DOUBLE) AS close FROM main.market_bars_1d WHERE {trade_date_sql_expr("timestamp_utc", bcols["timestamp_utc"])}=? AND instrument_id IN (SELECT unnest(?))', [eod_date, ids]).fetchdf(), on='instrument_id', how='left', validate='one_to_one')
        for flt in definition.filters:
            if flt.field != 'index_code':
                df = _apply_filter(df, flt)
                if df.empty:
                    return []
        df = df.loc[df[definition.sort_by].notna()].sort_values([definition.sort_by, 'instrument_id'], ascending=[definition.ascending, True], kind='mergesort') if definition.sort_by else df.sort_values('instrument_id', kind='mergesort')
        return (df.head(definition.max_stocks) if definition.max_stocks is not None else df)['instrument_id'].tolist()

    def instrument_spec(self, instrument_id: str) -> InstrumentSpec:
        if instrument_id in self._spec_cache:
            return self._spec_cache[instrument_id]
        defaults: dict[str, Any] = dict(asset_class='equity', currency='CNY', lot_size=100, contract_multiplier=1.0)
        try:
            cols = require_native_table(self.connection, 'ref_security_master', required_columns=('instrument_id',))
        except MissingNativeFieldError as exc:
            if exc.reason != 'table_missing':
                raise
            defaults['venue'] = _infer_cn_venue(instrument_id)
        else:
            rows = self.connection.execute('SELECT * FROM main.ref_security_master WHERE instrument_id=?', [instrument_id]).fetchdf()
            if len(rows) > 1:
                raise ValueError(f'Duplicate ref_security_master rows for {instrument_id!r}')
            if not rows.empty:
                row = rows.iloc[0]
                for src, dst in (('list_date', 'listing_date'), ('delist_date', 'delisting_date')):
                    if src in cols and pd.notna(row[src]):
                        defaults[dst] = pd.Timestamp(row[src]).date()
                if 'exchange' in cols and pd.notna(row['exchange']) and str(row['exchange']).strip():
                    defaults['venue'] = str(row['exchange']).strip()
        spec = InstrumentSpec(instrument_id=instrument_id, **defaults)
        self._spec_cache[instrument_id] = spec
        return spec

    def resolve_period_pools(self, start_date: str | pd.Timestamp, end_date: str | pd.Timestamp, *, universe_id: str | None = None, definition: UniverseDefinition | None = None, filters: Any = None, max_stocks: int | None = None, sort_by: str | None = None, ascending: bool = False, rebalance_schedule: str = 'quarterly', rebalance_period_months: int = 1, schedule: dict[str, Any] | None = None) -> dict[str, list[str]]:
        """Resolve PIT open-visible stock pools across rebalance dates without legacy tables."""
        dates = self.rebalance_dates(start_date, end_date, schedule=schedule, legacy=rebalance_schedule, months=rebalance_period_months)
        if definition is None and (filters or max_stocks is not None or sort_by is not None):
            u_filters = tuple(UniverseFilter(f['field'], f['operator'], f['value']) if isinstance(f, Mapping) else UniverseFilter(f.field, f.operator, f.value) for f in (filters or ()))
            definition = UniverseDefinition(u_filters, max_stocks=max_stocks, sort_by=sort_by, ascending=bool(ascending))
        resolver, target_id = (CnEquityUniverse(self.connection, self.calendar, {'_custom': definition}, policy_path=self._policy_path), '_custom') if definition is not None else (self, universe_id or 'all_a')
        return {day.strftime('%Y-%m-%d'): resolver.resolve_universe(target_id, as_of_utc=self.calendar.session_on(day).segments[0][0]) for day in dates}

    def resolve_active_contract(self, instrument_id: str, *, as_of_utc: datetime) -> str:
        _utc(as_of_utc, 'as_of_utc')
        return instrument_id
