"""Declarative PIT auxiliary feature reader for ``cn_equity_bars`` (zero legacy fallback)."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd

from utils.data_store import trusted_framework_db_read
from utils.session_calendar import SessionCalendar
from utils.slots.datasets import DatasetClock, DatasetManifest, resolve_slot_dataset_manifest
from utils.slots.pit_manifest import (
    align_pit_events_to_grid, compute_pit_available_at_utc, deduplicate_pit_revisions, restore_pit_report_history,
    validate_manifest_aux_schema, validate_qualified_table, validate_sql_identifier,
)

from .calendar import load_cn_equity_calendar
from .native_schema import BAR_KEYS, MissingNativeFieldError, PROVIDER_KIND, TIMEZONE, table_date_coverage

_RESERVED = frozenset({*BAR_KEYS, 'available_at_utc'})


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

    def _session_close_map(self, obs_days: pd.Series) -> dict[str, pd.Timestamp]:
        lo, hi = obs_days.min(), obs_days.max()
        if pd.isna(lo) or pd.isna(hi):
            return {}
        cal = self.calendar
        if lo < cal.start or hi > cal.end:
            if self._wide_calendar is None:
                c_lo, c_hi = table_date_coverage(self.connection, 'ref_trading_calendar', field='trade_date')
                self._wide_calendar = load_cn_equity_calendar(self.connection, start=c_lo, end=c_hi, calendar_id=cal.calendar_id)
            cal = self._wide_calendar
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

    def _read_events(self, table: str, clock: DatasetClock, instruments: Sequence[str], fields: dict[str, str], *, cutoff_utc: pd.Timestamp, extra_cols: Sequence[str] = ()) -> tuple[pd.DataFrame, list[str]]:
        schema, rel = validate_qualified_table(table)
        cols = dict(self.connection.execute('SELECT column_name, data_type FROM information_schema.columns WHERE table_schema=? AND table_name=? ORDER BY ordinal_position', [schema, rel]).fetchall())
        if not cols:
            raise MissingNativeFieldError(next(iter(fields.values())), table=table, reason='table_missing')
        key_col, clock_col = next((c for c in clock.instrument if c in cols), None), clock.columns[0]
        missing = [c for c in (*fields.values(), *extra_cols) if c not in cols]
        if key_col is None or clock_col not in cols or missing:
            raise MissingNativeFieldError(missing[0] if missing else clock_col, table=table, reason='columns_missing')
        rev_cols = [c for c in ('report_date', 'pub_date', 'announced_at_utc', 'data_version', 'source') if c in cols]
        rev_aliases = [f'_rev_{c}' for c in rev_cols]
        extras = [c for c in dict.fromkeys(extra_cols) if c not in fields]
        sel = [
            f'{validate_sql_identifier(key_col)} AS instrument_id',
            f'{validate_sql_identifier(clock_col)} AS _clock_val',
            *(f'{validate_sql_identifier(c)} AS {validate_sql_identifier(c)}' for c in extras),
            *(f'{validate_sql_identifier(c)} AS {validate_sql_identifier(a)}' for c, a in zip(rev_cols, rev_aliases)),
            *(f'{validate_sql_identifier(s)} AS {validate_sql_identifier(a)}' for a, s in fields.items()),
        ]
        rows = self.connection.execute(f'SELECT {", ".join(sel)} FROM {validate_sql_identifier(schema)}.{validate_sql_identifier(rel)} WHERE {validate_sql_identifier(key_col)} IN (SELECT unnest(?))', [sorted(set(instruments))]).fetchdf()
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
    def read_pit_financial_events(self, table: str, instruments: Sequence[str], fields: Sequence[str], *, as_of_utc: datetime | pd.Timestamp, report_date_start: date | None = None, report_date_end: date | None = None, deduplicate: bool = True) -> pd.DataFrame:
        """Read PIT financial events up to ``as_of_utc`` (deduplicated snapshot or full revision history)."""
        req = list(dict.fromkeys(fields))
        if not req:
            raise ValueError('fields must be non-empty')
        clock, cutoff = self._resolve_clock(table, req[0]), pd.Timestamp(as_of_utc)
        if cutoff.tzinfo is None:
            raise ValueError('as_of_utc must be timezone-aware UTC')
        cutoff_utc, out_cols = cutoff.tz_convert('UTC'), ['instrument_id', 'report_date', 'available_at_utc', *req]
        if not instruments:
            return pd.DataFrame(columns=out_cols)
        events, rev_cols = self._read_events(table, clock, instruments, {f: f for f in req}, cutoff_utc=cutoff_utc, extra_cols=('report_date',))
        if deduplicate:
            res, keep = restore_pit_report_history(events, as_of_utc=cutoff_utc, revision_columns=rev_cols, timezone=TIMEZONE), out_cols
        elif events.empty:
            return pd.DataFrame(columns=out_cols)
        else:
            local_day = pd.Timestamp(cutoff_utc.tz_convert(TIMEZONE).date())
            avail, rep = pd.to_datetime(events['available_at_utc'], utc=True, errors='coerce'), pd.to_datetime(events['report_date'], errors='coerce').dt.normalize()
            res = events.loc[avail.notna() & (avail <= cutoff_utc) & rep.notna() & (rep <= local_day)].copy()
            res['available_at_utc'], res['report_date'] = avail.loc[res.index].astype('datetime64[ns, UTC]'), rep.loc[res.index]
            for rc in rev_cols:
                pub_name = rc.removeprefix('_rev_')
                if pub_name not in res.columns and rc in res.columns:
                    res[pub_name] = res[rc]
            keep = [*out_cols, *(c.removeprefix('_rev_') for c in rev_cols if c.removeprefix('_rev_') not in out_cols and c.removeprefix('_rev_') in res.columns)]
        if res.empty:
            return pd.DataFrame(columns=out_cols)
        if report_date_start is not None:
            res = res.loc[res['report_date'] >= pd.Timestamp(report_date_start)]
        if report_date_end is not None:
            res = res.loc[res['report_date'] <= pd.Timestamp(report_date_end)]
        sort_rev = [c.removeprefix('_rev_') for c in rev_cols if c.removeprefix('_rev_') in keep]
        return res[keep].sort_values(['instrument_id', 'report_date', 'available_at_utc', *sort_rev], kind='mergesort', ignore_index=True)


__all__ = ['CnEquityAuxFeatures']
