"""Declarative PIT auxiliary feature reader for ``cn_equity_bars`` (zero legacy fallback)."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from math import isfinite
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from utils.data_store import trusted_framework_db_read
from utils.session_calendar import CalendarCoverageError, SessionCalendar
from utils.slots.datasets import DatasetClock, DatasetManifest, resolve_slot_dataset_manifest
from utils.slots.pit_manifest import (
    align_pit_events_to_grid, compute_pit_available_at_utc, deduplicate_pit_revisions, restore_pit_report_history,
    validate_manifest_aux_schema, validate_qualified_table, validate_sql_identifier,
)

from .calendar import load_cn_equity_calendar
from .native_schema import BAR_KEYS, MissingNativeFieldError, PROVIDER_KIND, TIMEZONE, table_date_coverage

_RESERVED = frozenset({*BAR_KEYS, 'available_at_utc'})
_INDEX_RESERVED = frozenset({*_RESERVED, 'index_id'})
_INDEX_NUMERIC_FIELDS: frozenset[str] = frozenset({'open', 'high', 'low', 'close', 'volume', 'money'})
_TZ_AWARE_TIMESTAMP_TYPES: frozenset[str] = frozenset({'TIMESTAMPTZ', 'TIMESTAMP WITH TIME ZONE'})
_REPORT_DATE_FALLBACK_TABLES: dict[tuple[str, str], str] = {
    ('main', 'fundamental_indicator_events'): 'stat_date',
}
_STATEMENT_FILTER_TABLES: frozenset[tuple[str, str]] = frozenset({
    ('main', 'fundamental_income_events'),
    ('main', 'fundamental_balance_events'),
    ('main', 'fundamental_cashflow_events'),
})
_PIT_FINANCIAL_REPORT_TABLES: frozenset[tuple[str, str]] = frozenset({
    *_STATEMENT_FILTER_TABLES,
    ('main', 'fundamental_indicator_events'),
})
_DEFAULT_STATEMENT_SCOPE = 'consolidated'
_DEFAULT_REPORT_TYPE = 0


def _validate_statement_filters(statement_scope: str | None, report_type: int | None) -> None:
    if statement_scope is not None:
        if (
            not isinstance(statement_scope, str)
            or not statement_scope
            or statement_scope != statement_scope.strip()
            or '\x00' in statement_scope
        ):
            raise ValueError(f'Invalid statement_scope: {statement_scope!r}')
    if report_type is not None:
        if isinstance(report_type, bool) or not isinstance(report_type, int):
            raise ValueError(f'Invalid report_type: {report_type!r}')


def _resolve_report_date_col(schema: str, rel: str, cols: dict[str, str]) -> str | None:
    if 'report_date' in cols:
        return 'report_date'
    fallback = _REPORT_DATE_FALLBACK_TABLES.get((schema, rel))
    if fallback is not None and fallback in cols:
        return fallback
    return None


def _apply_report_period_visibility(events: pd.DataFrame, *, cutoff_utc: pd.Timestamp) -> pd.DataFrame:
    """Enforce ``report_date <= bar_local_day`` alongside disclosure visibility on every Bar."""
    if events.empty or '_rev_report_date' not in events.columns:
        return events
    rep_days = pd.to_datetime(events['_rev_report_date'], errors='coerce').dt.normalize()
    rep_utc = rep_days.dt.tz_localize(TIMEZONE, nonexistent='shift_forward', ambiguous=False).dt.tz_convert('UTC').astype('datetime64[ns, UTC]')
    valid = rep_utc.notna()
    out = events.loc[valid].copy()
    if out.empty:
        return out
    out['_rev_report_date'] = rep_days.loc[valid]
    out['_rev_disclosed_at_utc'] = out['available_at_utc']
    rep_valid = rep_utc.loc[valid]
    out['available_at_utc'] = out['available_at_utc'].where(out['available_at_utc'] >= rep_valid, rep_valid).astype('datetime64[ns, UTC]')
    return out.loc[out['available_at_utc'].le(cutoff_utc)].reset_index(drop=True)


def _parse_utc_timestamps(series: pd.Series) -> pd.Series:
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        if series.isna().any():
            raise ValueError('grid timestamp_utc contains missing values')
        return series.dt.tz_convert('UTC').astype('datetime64[ns, UTC]')
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ValueError('grid timestamp_utc must be timezone-aware UTC')
    parsed: list[pd.Timestamp] = []
    for val in series:
        if pd.isna(val):
            raise ValueError('grid timestamp_utc contains missing values')
        ts = pd.Timestamp(val)
        if pd.isna(ts) or ts.tzinfo is None:
            raise ValueError('grid timestamp_utc must be timezone-aware UTC')
        parsed.append(ts.tz_convert('UTC'))
    return pd.Series(parsed, index=series.index, dtype='datetime64[ns, UTC]')


def _is_finite_real_scalar(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, (float, np.floating)):
        return isfinite(value)
    return False


def _has_null_or_non_finite(series: pd.Series, *, require_numeric: bool = False) -> bool:
    if series.isna().any():
        return True
    if pd.api.types.is_bool_dtype(series.dtype):
        return require_numeric
    if pd.api.types.is_integer_dtype(series.dtype):
        return False
    if pd.api.types.is_float_dtype(series.dtype):
        return not bool(np.isfinite(series.to_numpy(dtype=float)).all())
    if require_numeric:
        return series.dtype != object or any(not _is_finite_real_scalar(v) for v in series)
    if series.dtype == object:
        return any(isinstance(v, (float, np.floating, Decimal)) and not _is_finite_real_scalar(v) for v in series)
    return False


def _parse_feature(feature: str) -> tuple[str, str]:
    if not isinstance(feature, str) or not feature.strip() or feature in _RESERVED:
        raise ValueError(f'Invalid aux feature name: {feature!r}')
    parts = feature.split('.')
    if len(parts) not in (2, 3):
        raise MissingNativeFieldError(feature, table='datasets.yaml', reason='unqualified_feature_rejected')
    table, field = (parts[0], parts[1]) if len(parts) == 2 else (f'{parts[0]}.{parts[1]}', parts[2])
    validate_qualified_table(table)
    validate_sql_identifier(field, field_name='feature field')
    return table, field


class CnEquityAuxFeatures:
    """Manifest-driven PIT aux and multi-period financial event reader for ``cn_equity_bars``."""

    provider_kind, supports_historical_revision = PROVIDER_KIND, False

    def __init__(self, connection: duckdb.DuckDBPyConnection, calendar: SessionCalendar, *, manifest: DatasetManifest | None = None, repo_root: Path | None = None) -> None:
        self.connection, self.calendar = connection, calendar
        self.manifest = manifest or resolve_slot_dataset_manifest(PROVIDER_KIND, repo_root=repo_root)
        self._aux_specs = validate_manifest_aux_schema(self.manifest, expected_slot_id=PROVIDER_KIND)
        self._wide_calendar: SessionCalendar | None = None

    def _ensure_wide_calendar(self) -> SessionCalendar:
        if self._wide_calendar is None:
            c_lo, c_hi = table_date_coverage(self.connection, 'ref_trading_calendar', field='trade_date')
            self._wide_calendar = load_cn_equity_calendar(self.connection, start=c_lo, end=c_hi, calendar_id=self.calendar.calendar_id)
        return self._wide_calendar

    def _session_close_map(self, obs_days: pd.Series) -> dict[str, pd.Timestamp]:
        lo, hi = obs_days.min(), obs_days.max()
        if pd.isna(lo) or pd.isna(hi):
            return {}
        cal = self._ensure_wide_calendar() if (lo < self.calendar.start or hi > self.calendar.end) else self.calendar
        lo_c, hi_c = max(lo, cal.start), min(hi, cal.end)
        if lo_c > hi_c:
            return {}
        closes = cal.bar_grid('1d', lo_c, hi_c)
        return dict(zip(closes['session_id'], pd.to_datetime(closes['timestamp_utc'], utc=True)))

    @property
    def manifest_hash(self) -> str:
        return self.manifest.manifest_hash

    def _resolve_clock(self, table: str, field: str) -> DatasetClock:
        try:
            clock = self.manifest.resolve_clock(table, field)
        except ValueError as exc:
            raise MissingNativeFieldError(field, table=table, reason='unregistered_aux_table') from exc
        if table in self._aux_specs or any(table.startswith(p) for p in self.manifest.prefix_rules):
            return clock
        raise MissingNativeFieldError(field, table=table, reason='table_not_aux_readable')

    def _read_events(
        self,
        table: str,
        clock: DatasetClock,
        instruments: Sequence[str],
        fields: dict[str, str],
        *,
        cutoff_utc: pd.Timestamp,
        extra_cols: Sequence[str] = (),
        statement_scope: str | None = _DEFAULT_STATEMENT_SCOPE,
        report_type: int | None = _DEFAULT_REPORT_TYPE,
    ) -> tuple[pd.DataFrame, list[str]]:
        _validate_statement_filters(statement_scope, report_type)
        schema, rel = validate_qualified_table(table)
        cols = dict(self.connection.execute('SELECT column_name, data_type FROM information_schema.columns WHERE table_schema=? AND table_name=? ORDER BY ordinal_position', [schema, rel]).fetchall())
        if not cols:
            raise MissingNativeFieldError(next(iter(fields.values())), table=table, reason='table_missing')
        is_statement_table = (schema, rel) in _STATEMENT_FILTER_TABLES
        if is_statement_table and 'report_date' not in cols and 'stat_date' in cols:
            raise MissingNativeFieldError('report_date', table=table, reason='columns_missing')
        key_col, clock_col = next((c for c in clock.instrument if c in cols), None), clock.columns[0]
        report_date_col = _resolve_report_date_col(schema, rel, cols)
        missing = [c for c in fields.values() if c not in cols]
        extra_pairs: list[tuple[str, str]] = []
        for c in dict.fromkeys(extra_cols):
            phys = report_date_col if c == 'report_date' else (c if c in cols else None)
            if phys is None:
                missing.append(c)
            elif c not in fields:
                extra_pairs.append((phys, c))
        if key_col is None or clock_col not in cols or missing:
            miss = missing[0] if missing else (clock_col if clock_col not in cols else (clock.instrument[0] if clock.instrument else 'instrument_id'))
            raise MissingNativeFieldError(miss, table=table, reason='columns_missing')

        where_clauses = [f'{validate_sql_identifier(key_col)} IN (SELECT unnest(?))']
        params: list[object] = [sorted(set(instruments))]
        for col_name, val, default_val in (
            ('statement_scope', statement_scope, _DEFAULT_STATEMENT_SCOPE),
            ('report_type', report_type, _DEFAULT_REPORT_TYPE),
        ):
            if val is None:
                continue
            if is_statement_table and col_name in cols:
                where_clauses.append(f'{validate_sql_identifier(col_name)} = ?')
                params.append(val)
            elif val != default_val:
                raise MissingNativeFieldError(col_name, table=table, reason='columns_missing')

        local_day = cutoff_utc.tz_convert(TIMEZONE).date()
        if (
            (schema, rel) in _PIT_FINANCIAL_REPORT_TABLES
            and report_date_col is not None
            and cols[report_date_col].strip().upper() == 'DATE'
        ):
            where_clauses.append(f'{validate_sql_identifier(report_date_col)} <= ?')
            params.append(local_day)

        if clock.kind == 'published' and cols[clock_col].strip().upper() == 'DATE':
            max_pub_date = local_day - timedelta(days=1)
            clock_ident = validate_sql_identifier(clock_col)
            if 'announced_at_utc' not in cols:
                where_clauses.append(f'{clock_ident} <= ?')
                params.append(max_pub_date)
            elif cols['announced_at_utc'].strip().upper() in _TZ_AWARE_TIMESTAMP_TYPES:
                ann_ident = validate_sql_identifier('announced_at_utc')
                where_clauses.append(
                    f'(({ann_ident} IS NOT NULL AND {ann_ident} <= ?) OR ({ann_ident} IS NULL AND {clock_ident} <= ?))'
                )
                params.extend([cutoff_utc.to_pydatetime(), max_pub_date])

        rev_pairs: list[tuple[str, str]] = []
        if report_date_col is not None:
            rev_pairs.append((report_date_col, '_rev_report_date'))
        for c in ('pub_date', 'announced_at_utc', 'data_version', 'source'):
            if c in cols:
                rev_pairs.append((c, f'_rev_{c}'))
        rev_aliases = [alias for _, alias in rev_pairs]
        sel = [
            f'{validate_sql_identifier(key_col)} AS instrument_id',
            f'{validate_sql_identifier(clock_col)} AS _clock_val',
            *(f'{validate_sql_identifier(phys)} AS {validate_sql_identifier(alias)}' for phys, alias in extra_pairs),
            *(f'{validate_sql_identifier(phys)} AS {validate_sql_identifier(alias)}' for phys, alias in rev_pairs),
            *(f'{validate_sql_identifier(s)} AS {validate_sql_identifier(a)}' for a, s in fields.items()),
        ]
        rows = self.connection.execute(
            f'SELECT {", ".join(sel)} FROM {validate_sql_identifier(schema)}.{validate_sql_identifier(rel)} WHERE {" AND ".join(where_clauses)}',
            params,
        ).fetchdf()
        if rows.empty:
            rows['available_at_utc'] = pd.DatetimeIndex([], tz='UTC')
            return rows, rev_aliases
        if clock.kind == 'session_close':
            obs_days = pd.to_datetime(rows['_clock_val']).dt.normalize()
            rows['available_at_utc'] = pd.to_datetime(obs_days.dt.strftime('%Y-%m-%d').map(self._session_close_map(obs_days)), utc=True).astype('datetime64[ns, UTC]')
        else:
            rows['available_at_utc'] = compute_pit_available_at_utc(rows['_clock_val'], clock_kind=clock.kind, timezone=TIMEZONE, precise_utc=rows['_rev_announced_at_utc'] if '_rev_announced_at_utc' in rows.columns else None, column_type=cols[clock_col])
        return rows.loc[rows['available_at_utc'].notna() & rows['available_at_utc'].le(cutoff_utc)].reset_index(drop=True), rev_aliases

    @trusted_framework_db_read()
    def read_aux_features(self, grid: pd.DataFrame, *, features: Sequence[str]) -> pd.DataFrame:
        """Align manifest-declared PIT auxiliary features onto ``grid`` (``available_at_utc <= timestamp_utc``)."""
        if isinstance(features, (str, bytes)):
            raise ValueError('features must be a sequence of qualified feature names')
        req = list(dict.fromkeys(features))
        base = grid.loc[:, list(BAR_KEYS)].assign(timestamp_utc=pd.to_datetime(grid['timestamp_utc'], utc=True).astype('datetime64[ns, UTC]'))
        if not req:
            return base.assign(available_at_utc=base['timestamp_utc'])
        groups: dict[str, tuple[DatasetClock, dict[str, str]]] = {}
        for feat in req:
            table, field = _parse_feature(feat)
            clock = self._resolve_clock(table, field)
            key = f'{table}\x00{clock.kind}\x00{",".join(clock.columns)}\x00{",".join(clock.instrument)}'
            groups.setdefault(key, (clock, {}))[1][feat] = field
        if base.empty:
            return pd.DataFrame({'instrument_id': pd.Series(dtype=object), 'timestamp_utc': pd.DatetimeIndex([], tz='UTC'), 'session_id': pd.Series(dtype=object), 'available_at_utc': pd.DatetimeIndex([], tz='UTC'), **{f: pd.Series(dtype=float) for f in req}})
        insts, cutoff, parts = sorted(base['instrument_id'].astype(str).unique().tolist()), base['timestamp_utc'].max(), []
        for key, (clock, fmap) in groups.items():
            table = key.split('\x00', 1)[0]
            aliases = {f'_f{i}': src for i, src in enumerate(fmap.values())}
            events, rev_cols = self._read_events(table, clock, insts, aliases, cutoff_utc=cutoff)
            if clock.kind == 'effective':
                grid_days = pd.to_datetime(base['session_id']).dt.date
                lo_c, hi_c = table_date_coverage(self.connection, table, date_column=clock.columns[0], field=next(iter(fmap.values())))
                if grid_days.min() < lo_c or grid_days.max() > hi_c:
                    raise MissingNativeFieldError(next(iter(fmap.values())), table=table, reason=f'out_of_coverage:{grid_days.min()}..{grid_days.max()}_not_in_{lo_c}..{hi_c}')
                ev = events.assign(_eff_day=pd.to_datetime(events['_clock_val']).dt.strftime('%Y-%m-%d')) if not events.empty else events.assign(_eff_day=pd.Series(dtype=object))
                ev = deduplicate_pit_revisions(ev, key_columns=('instrument_id', '_eff_day'), revision_columns=rev_cols)
                merged = base.merge(ev[['instrument_id', '_eff_day', 'available_at_utc', *aliases]], left_on=['instrument_id', 'session_id'], right_on=['instrument_id', '_eff_day'], how='left', validate='many_to_one')
                part = merged.loc[merged['available_at_utc'].notna(), [*BAR_KEYS, 'available_at_utc', *aliases]].rename(columns={f'_f{i}': out for i, out in enumerate(fmap)})
            else:
                if validate_qualified_table(table) in _PIT_FINANCIAL_REPORT_TABLES:
                    events = _apply_report_period_visibility(events, cutoff_utc=cutoff)
                    if '_rev_disclosed_at_utc' in events.columns and '_rev_report_date' in rev_cols:
                        idx = rev_cols.index('_rev_report_date') + 1
                        rev_cols = [*rev_cols[:idx], '_rev_disclosed_at_utc', *rev_cols[idx:]]
                part = align_pit_events_to_grid(base, events, value_columns=list(aliases), revision_columns=rev_cols).rename(columns={f'_f{i}': out for i, out in enumerate(fmap)})
            parts.append(part)
        if len(parts) == 1:
            return parts[0].reindex(columns=[*BAR_KEYS, 'available_at_utc', *req])
        combined = parts[0].rename(columns={'available_at_utc': '_a0'})
        for i, frame in enumerate(parts[1:], 1):
            combined = combined.merge(frame.rename(columns={'available_at_utc': f'_a{i}'}), on=list(BAR_KEYS), how='outer', validate='one_to_one')
        acols = [f'_a{i}' for i in range(len(parts))]
        combined['available_at_utc'] = combined[acols].max(axis=1)
        return combined.loc[combined['available_at_utc'].notna()].drop(columns=acols).sort_values(['instrument_id', 'timestamp_utc'], kind='mergesort', ignore_index=True).reindex(columns=[*BAR_KEYS, 'available_at_utc', *req])

    @trusted_framework_db_read()
    def read_pit_financial_events(
        self,
        table: str,
        instruments: Sequence[str],
        fields: Sequence[str],
        *,
        as_of_utc: datetime | pd.Timestamp,
        report_date_start: date | None = None,
        report_date_end: date | None = None,
        deduplicate: bool = True,
        statement_scope: str | None = _DEFAULT_STATEMENT_SCOPE,
        report_type: int | None = _DEFAULT_REPORT_TYPE,
    ) -> pd.DataFrame:
        """Read PIT financial events up to ``as_of_utc`` (deduplicated snapshot or full revision history)."""
        if isinstance(fields, (str, bytes)):
            raise ValueError('fields must be a sequence of field names')
        req = list(dict.fromkeys(fields))
        if not req:
            raise ValueError('fields must be non-empty')
        _validate_statement_filters(statement_scope, report_type)
        clock, cutoff = self._resolve_clock(table, req[0]), pd.Timestamp(as_of_utc)
        if cutoff.tzinfo is None:
            raise ValueError('as_of_utc must be timezone-aware UTC')
        cutoff_utc, out_cols = cutoff.tz_convert('UTC'), ['instrument_id', 'report_date', 'available_at_utc', *req]
        if not instruments:
            return pd.DataFrame(columns=out_cols)
        events, rev_cols = self._read_events(
            table,
            clock,
            instruments,
            {f: f for f in req},
            cutoff_utc=cutoff_utc,
            extra_cols=('report_date',),
            statement_scope=statement_scope,
            report_type=report_type,
        )
        pit_rev_cols = [c for c in rev_cols if c != '_rev_report_date']
        events = events.drop(columns=['_clock_val', '_rev_report_date'], errors='ignore')
        if deduplicate:
            res, keep = restore_pit_report_history(events, as_of_utc=cutoff_utc, revision_columns=pit_rev_cols, timezone=TIMEZONE), out_cols
        elif events.empty:
            return pd.DataFrame(columns=out_cols)
        else:
            local_day = pd.Timestamp(cutoff_utc.tz_convert(TIMEZONE).date())
            avail, rep = pd.to_datetime(events['available_at_utc'], utc=True, errors='coerce'), pd.to_datetime(events['report_date'], errors='coerce').dt.normalize()
            res = events.loc[avail.notna() & (avail <= cutoff_utc) & rep.notna() & (rep <= local_day)].copy()
            res['available_at_utc'], res['report_date'] = avail.loc[res.index].astype('datetime64[ns, UTC]'), rep.loc[res.index]
            res = deduplicate_pit_revisions(
                res,
                key_columns=('instrument_id', 'report_date', 'available_at_utc', *pit_rev_cols),
                available_col='available_at_utc',
                revision_columns=pit_rev_cols,
            )
            for rc in pit_rev_cols:
                pub_name = rc.removeprefix('_rev_')
                if pub_name not in res.columns and rc in res.columns:
                    res[pub_name] = res[rc]
            keep = [*out_cols, *(c.removeprefix('_rev_') for c in pit_rev_cols if c.removeprefix('_rev_') not in out_cols and c.removeprefix('_rev_') in res.columns)]
        if res.empty:
            return pd.DataFrame(columns=out_cols)
        if report_date_start is not None:
            res = res.loc[res['report_date'] >= pd.Timestamp(report_date_start)]
        if report_date_end is not None:
            res = res.loc[res['report_date'] <= pd.Timestamp(report_date_end)]
        sort_rev = [c.removeprefix('_rev_') for c in pit_rev_cols if c.removeprefix('_rev_') in keep]
        return res[keep].sort_values(['instrument_id', 'report_date', 'available_at_utc', *sort_rev], kind='mergesort', ignore_index=True)

    @trusted_framework_db_read()
    def read_index_bars(self, grid: pd.DataFrame, *, index_id: str, fields: Sequence[str] = ('close',)) -> pd.DataFrame:
        """Read ``index_bars_1d`` for an explicit ``index_id`` and align by ``session_close`` onto ``grid``."""
        if not isinstance(index_id, str) or not index_id or index_id != index_id.strip() or '\x00' in index_id:
            raise ValueError(f'Invalid index_id: {index_id!r}')
        if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
            raise ValueError('fields must be a non-empty sequence of SQL identifiers')
        req: list[str] = []
        for field in fields:
            validate_sql_identifier(field, field_name='index bar field')
            if field in _INDEX_RESERVED:
                raise ValueError(f'Reserved index bar field: {field!r}')
            if field not in req:
                req.append(field)
        if not req:
            raise ValueError('fields must be a non-empty sequence of SQL identifiers')
        if not isinstance(grid, pd.DataFrame) or not {'timestamp_utc', 'session_id'}.issubset(grid.columns):
            raise ValueError('grid must be a DataFrame containing timestamp_utc and session_id')

        clock: DatasetClock | None = None
        for field in req:
            try:
                resolved = self.manifest.resolve_clock('index_bars_1d', field)
            except ValueError as exc:
                raise MissingNativeFieldError(field, table='index_bars_1d', reason='unregistered_index_table') from exc
            if resolved.kind != 'session_close':
                raise ValueError(f"index_bars_1d.{field} requires session_close clock, got {resolved.kind!r}")
            if clock is not None and (resolved.columns != clock.columns or resolved.instrument != clock.instrument):
                raise ValueError(f'Inconsistent clock specification for index_bars_1d.{field}')
            clock = resolved
        assert clock is not None

        cols = dict(self.connection.execute(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema='main' AND table_name='index_bars_1d' ORDER BY ordinal_position"
        ).fetchall())
        if not cols:
            raise MissingNativeFieldError(req[0], table='index_bars_1d', reason='table_missing')
        key_col, clock_col = next((c for c in clock.instrument if c in cols), None), clock.columns[0]
        missing = [c for c in req if c not in cols]
        if key_col is None or clock_col not in cols or missing:
            miss = missing[0] if missing else (clock_col if clock_col not in cols else (clock.instrument[0] if clock.instrument else 'index_id'))
            raise MissingNativeFieldError(miss, table='index_bars_1d', reason='columns_missing')
        key_ident = validate_sql_identifier(key_col, field_name='index key column')
        clock_ident = validate_sql_identifier(clock_col, field_name='index clock column')

        if grid.empty:
            return pd.DataFrame({
                'index_id': pd.Series(dtype=object), 'timestamp_utc': pd.DatetimeIndex([], tz='UTC'),
                'session_id': pd.Series(dtype=object), 'available_at_utc': pd.DatetimeIndex([], tz='UTC'),
                **{f: pd.Series(dtype=float) for f in req},
            })

        ts_utc = _parse_utc_timestamps(grid['timestamp_utc'])
        if grid['session_id'].isna().any():
            raise ValueError('grid session_id contains missing values')
        sess_days = pd.to_datetime(grid['session_id'], format='%Y-%m-%d', errors='raise').dt.normalize()
        base = pd.DataFrame({'timestamp_utc': ts_utc, 'session_id': sess_days.dt.strftime('%Y-%m-%d')}).drop_duplicates(
            subset=['timestamp_utc', 'session_id'],
        ).sort_values(['timestamp_utc', 'session_id'], kind='mergesort', ignore_index=True)

        base_days = pd.to_datetime(base['session_id'], format='%Y-%m-%d')
        min_day, max_day = base_days.min(), base_days.max()
        cal = self._ensure_wide_calendar() if (min_day < self.calendar.start or max_day > self.calendar.end) else self.calendar
        sess_close_utc = pd.to_datetime(base['session_id'].map(self._session_close_map(base_days)), utc=True).astype('datetime64[ns, UTC]')
        if sess_close_utc.isna().any():
            raise MissingNativeFieldError(req[0], table='index_bars_1d', reason=f"non_trading_session:{base.loc[sess_close_utc.isna(), 'session_id'].iloc[0]}")

        is_intraday = base['timestamp_utc'].lt(sess_close_utc)
        expected_sids, expected_avail = base['session_id'].copy(), sess_close_utc.copy()
        if is_intraday.any():
            prev_sid_map: dict[str, str] = {}
            for sid in sorted(base.loc[is_intraday, 'session_id'].unique().tolist()):
                try:
                    prev_day = cal.previous_sessions(sid, 1)[0]
                except CalendarCoverageError as exc:
                    if cal is not self.calendar:
                        raise MissingNativeFieldError(req[0], table='index_bars_1d', reason=f'missing_prior_session:{sid}') from exc
                    cal = self._ensure_wide_calendar()
                    try:
                        prev_day = cal.previous_sessions(sid, 1)[0]
                    except CalendarCoverageError as wide_exc:
                        raise MissingNativeFieldError(req[0], table='index_bars_1d', reason=f'missing_prior_session:{sid}') from wide_exc
                prev_sid_map[sid] = prev_day.strftime('%Y-%m-%d')
            prev_close_map = self._session_close_map(pd.Series([pd.Timestamp(s) for s in prev_sid_map.values()]))
            mapped_prev = base.loc[is_intraday, 'session_id'].map(prev_sid_map)
            expected_sids.loc[is_intraday] = mapped_prev
            expected_avail.loc[is_intraday] = pd.to_datetime(mapped_prev.map(prev_close_map), utc=True).astype('datetime64[ns, UTC]')
            if expected_avail.isna().any():
                raise MissingNativeFieldError(req[0], table='index_bars_1d', reason=f'missing_prior_session:{expected_sids.loc[expected_avail.isna()].iloc[0]}')

        cutoff_utc = base['timestamp_utc'].max()
        expected_dates = sorted({pd.Timestamp(s).date() for s in expected_sids})
        aliases = {f'_f{i}': f for i, f in enumerate(req)}
        sel = [f'CAST({clock_ident} AS DATE) AS _clock_val', *(f'{validate_sql_identifier(src, field_name="index bar field")} AS {a}' for a, src in aliases.items())]
        rows = self.connection.execute(
            f'SELECT {", ".join(sel)} FROM main.index_bars_1d WHERE {key_ident} = ? AND CAST({clock_ident} AS DATE) IN (SELECT unnest(?))',
            [index_id, expected_dates],
        ).fetchdf()
        if rows.empty:
            raise MissingNativeFieldError(req[0], table='index_bars_1d', reason=f'missing_index_coverage:{index_id}')

        obs_days = pd.to_datetime(rows['_clock_val']).dt.normalize()
        rows['available_at_utc'] = pd.to_datetime(obs_days.dt.strftime('%Y-%m-%d').map(self._session_close_map(obs_days)), utc=True).astype('datetime64[ns, UTC]')
        rows = rows.loc[rows['available_at_utc'].notna() & rows['available_at_utc'].le(cutoff_utc)].reset_index(drop=True)
        if rows.empty:
            raise MissingNativeFieldError(req[0], table='index_bars_1d', reason=f'missing_index_coverage:{index_id}')

        deduped = deduplicate_pit_revisions(
            rows[['available_at_utc', *aliases]].assign(index_id=index_id),
            key_columns=('index_id', 'available_at_utc'),
            available_col='available_at_utc',
        )
        aligned = pd.merge_asof(
            base.assign(index_id=index_id),
            deduped[['available_at_utc', *aliases]].sort_values('available_at_utc', kind='mergesort'),
            left_on='timestamp_utc', right_on='available_at_utc', direction='backward', allow_exact_matches=True,
        )
        mismatch = aligned['available_at_utc'].isna() | aligned['available_at_utc'].ne(expected_avail)
        if mismatch.any():
            raise MissingNativeFieldError(req[0], table='index_bars_1d', reason=f'missing_index_observation:{index_id}:{expected_sids.loc[mismatch].iloc[0]}')
        for alias, field in aliases.items():
            if _has_null_or_non_finite(aligned[alias], require_numeric=field in _INDEX_NUMERIC_FIELDS):
                raise MissingNativeFieldError(field, table='index_bars_1d', reason=f'non_finite_or_null:{index_id}')
        return aligned.rename(columns=aliases)[['index_id', 'timestamp_utc', 'session_id', 'available_at_utc', *req]]


__all__ = ['CnEquityAuxFeatures']
