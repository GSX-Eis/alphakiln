"""Minimal pure PIT visibility, revision ordering, and grid alignment primitives."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
import re
from typing import TYPE_CHECKING

import pandas as pd

from utils.bars.catalog import identifier

if TYPE_CHECKING:
    from utils.slots.datasets import DatasetManifest, DatasetSpec

_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_GRID_KEYS: tuple[str, ...] = ('instrument_id', 'timestamp_utc', 'session_id')


def validate_sql_identifier(name: str, *, field_name: str = 'identifier') -> str:
    """Validate and quote a single SQL identifier (no schema dots or quotes)."""
    if not isinstance(name, str) or not _IDENT_RE.fullmatch(name):
        raise ValueError(f'Invalid SQL {field_name}: {name!r}')
    return identifier(name)


def validate_qualified_table(table: str, *, default_schema: str = 'main') -> tuple[str, str]:
    """Parse and validate ``table`` or ``schema.table`` into safe ``(schema, table)`` names."""
    if not isinstance(table, str) or not table or len(parts := table.split('.')) not in (1, 2):
        raise ValueError(f'Invalid qualified table name: {table!r}')
    schema, rel = (default_schema, parts[0]) if len(parts) == 1 else (parts[0], parts[1])
    validate_sql_identifier(schema, field_name='schema')
    validate_sql_identifier(rel, field_name='table')
    return schema, rel


def validate_manifest_aux_schema(manifest: DatasetManifest, *, expected_slot_id: str | None = None) -> dict[str, DatasetSpec]:
    """Validate an aux-read DatasetManifest and return ``table -> DatasetSpec`` mapping."""
    from utils.slots.datasets import DatasetManifest

    if not isinstance(manifest, DatasetManifest) or manifest.schema_version != 1:
        raise ValueError('DatasetManifest with schema_version=1 is required')
    if expected_slot_id is not None and manifest.slot_id != expected_slot_id:
        raise ValueError(f'Manifest slot_id {manifest.slot_id!r} != expected {expected_slot_id!r}')
    specs: dict[str, DatasetSpec] = {}
    for spec in manifest.datasets:
        if not spec.aux_read:
            continue
        if spec.clock is None:
            raise ValueError(f'Aux dataset {spec.dataset_id!r} missing clock')
        validate_qualified_table(spec.table)
        for col in (*spec.clock.columns, *spec.clock.instrument):
            validate_sql_identifier(col, field_name='clock column')
        specs[spec.table] = spec
    return specs


_AWARE_OFFSET_RE = re.compile(r'(?:[Zz]|UTC|GMT|[+-]\d{2}:?\d{2}|:\d{2}(?:[.,]\d+)?[+-]\d{2})$')


def _apply_publish_delay(ts: pd.Series, delay_mode: str) -> pd.Series:
    if delay_mode == 'always':
        return ts.dt.normalize() + pd.Timedelta(days=1)
    if delay_mode == 'date_only':
        date_only = ts.eq(ts.dt.normalize())
        return ts.where(~date_only, ts + pd.Timedelta(days=1))
    return ts


def _coerce_mixed_pit_timestamps(values: pd.Series, *, zone: str, delay_mode: str) -> pd.Series:
    out: list[pd.Timestamp] = []
    for val in values:
        if pd.isna(val):
            out.append(pd.NaT)
            continue
        if isinstance(val, str):
            text = val.strip()
            if _AWARE_OFFSET_RE.search(text):
                out.append(pd.to_datetime(text, utc=True, errors='coerce'))
                continue
            ts = pd.to_datetime(text, errors='coerce')
        else:
            ts = pd.to_datetime(val, errors='coerce')
        if pd.isna(ts):
            out.append(pd.NaT)
        elif ts.tzinfo is not None:
            out.append(ts.tz_convert('UTC'))
        else:
            if delay_mode == 'always':
                ts = ts.normalize() + pd.Timedelta(days=1)
            elif delay_mode == 'date_only' and ts == ts.normalize():
                ts = ts + pd.Timedelta(days=1)
            out.append(ts.tz_localize(zone).tz_convert('UTC'))
    return pd.Series(out, index=values.index, dtype='datetime64[ns, UTC]')


def compute_pit_available_at_utc(values: pd.Series, *, clock_kind: str, timezone: str = 'Asia/Shanghai', precise_utc: pd.Series | None = None, column_type: str | None = None) -> pd.Series:
    """Compute conservative UTC visibility lower-bound (date-precision published -> next-day 00:00 local)."""
    if clock_kind not in ('published', 'utc', 'effective', 'local'):
        raise ValueError(f'Unsupported PIT clock_kind: {clock_kind!r}')
    col_upper = (column_type or '').strip().upper()
    is_text_col = any(tok in col_upper for tok in ('VARCHAR', 'TEXT', 'STRING'))
    explicit_date_col = bool(col_upper) and 'TIMESTAMP' not in col_upper and not is_text_col
    delay_mode = 'none'
    if clock_kind == 'published' and 'TIMESTAMP' not in col_upper:
        delay_mode = 'always' if explicit_date_col else 'date_only'
    zone = 'UTC' if clock_kind == 'utc' else timezone
    inferred = pd.api.types.infer_dtype(values, skipna=True)
    if inferred == 'string':
        # Parse offsets separately so naive clocks stay local even in mixed columns.
        text = values.astype('string').str.strip()
        aware = text.str.contains(_AWARE_OFFSET_RE.pattern, na=False)
        local = _apply_publish_delay(pd.to_datetime(text.mask(aware), format='mixed', errors='coerce'), delay_mode)
        avail = local.dt.tz_localize(zone).dt.tz_convert('UTC')
        if aware.any():
            offsets = pd.to_datetime(text.where(aware), format='mixed', utc=True, errors='coerce')
            avail = avail.mask(aware, offsets)
    elif pd.api.types.is_datetime64_any_dtype(values.dtype):
        if values.dt.tz is None:
            avail = _apply_publish_delay(values, delay_mode).dt.tz_localize(zone).dt.tz_convert('UTC')
        else:
            avail = values.dt.tz_convert('UTC')
    elif inferred in ('date', 'empty') or (
        inferred == 'datetime' and not any(getattr(v, 'tzinfo', None) is not None for v in values)
    ):
        raw = pd.to_datetime(values, errors='coerce')
        avail = _apply_publish_delay(raw, delay_mode).dt.tz_localize(zone).dt.tz_convert('UTC')
    else:
        avail = _coerce_mixed_pit_timestamps(values, zone=zone, delay_mode=delay_mode)
    avail = avail.astype('datetime64[ns, UTC]')
    if precise_utc is not None:
        exact = pd.to_datetime(precise_utc, format='mixed', utc=True, errors='coerce').astype('datetime64[ns, UTC]')
        avail = exact.where(exact.notna(), avail)
    return avail


def deduplicate_pit_revisions(events: pd.DataFrame, *, key_columns: Sequence[str], available_col: str = 'available_at_utc', revision_columns: Sequence[str] = ()) -> pd.DataFrame:
    """Deterministically order same-instant revisions and keep the latest record per key."""
    if events.empty:
        return events.copy()
    full_key = list(dict.fromkeys([*key_columns, available_col, *(c for c in revision_columns if c in events.columns)]))
    ordered = events.sort_values(full_key, kind='mergesort', na_position='first')
    if ordered.duplicated(subset=full_key, keep=False).any():
        val_cols = [c for c in ordered.columns if c not in full_key]
        if val_cols:
            for _, grp in ordered.loc[ordered.duplicated(subset=full_key, keep=False)].groupby(full_key, dropna=False):
                if grp[val_cols].drop_duplicates().shape[0] > 1:
                    raise ValueError(f'Ambiguous PIT revision: conflicting records share identical revision key {full_key}')
    return ordered.drop_duplicates(subset=list(key_columns), keep='last').reset_index(drop=True)


def restore_pit_report_history(events: pd.DataFrame, *, as_of_utc: datetime | pd.Timestamp, key_col: str = 'instrument_id', report_col: str = 'report_date', available_col: str = 'available_at_utc', revision_columns: Sequence[str] = (), timezone: str = 'Asia/Shanghai') -> pd.DataFrame:
    """Restore each ``(instrument_id, report_date)`` to its latest revision visible at ``as_of_utc``."""
    cutoff = pd.Timestamp(as_of_utc)
    if cutoff.tzinfo is None:
        raise ValueError('as_of_utc must be timezone-aware UTC')
    cutoff_utc, local_day = cutoff.tz_convert('UTC'), pd.Timestamp(cutoff.tz_convert(timezone).date())
    if events.empty:
        return events.copy()
    avail = pd.to_datetime(events[available_col], utc=True, errors='coerce')
    report = pd.to_datetime(events[report_col], errors='coerce').dt.normalize()
    vis = events.loc[avail.notna() & (avail <= cutoff_utc) & report.notna() & (report <= local_day)].copy()
    if vis.empty:
        return vis
    vis[available_col], vis[report_col] = avail.loc[vis.index].astype('datetime64[ns, UTC]'), report.loc[vis.index]
    return deduplicate_pit_revisions(vis, key_columns=(key_col, report_col), available_col=available_col, revision_columns=revision_columns)


def align_pit_events_to_grid(grid: pd.DataFrame, events: pd.DataFrame, *, value_columns: Sequence[str], key_col: str = 'instrument_id', grid_ts_col: str = 'timestamp_utc', available_col: str = 'available_at_utc', revision_columns: Sequence[str] = ()) -> pd.DataFrame:
    """Backward as-of align PIT events onto ``(instrument_id, timestamp_utc, session_id)`` grid."""
    out_cols = [*_GRID_KEYS, available_col, *value_columns]
    empty = lambda: pd.DataFrame({'instrument_id': pd.Series(dtype=object), 'timestamp_utc': pd.DatetimeIndex([], tz='UTC'), 'session_id': pd.Series(dtype=object), available_col: pd.DatetimeIndex([], tz='UTC'), **{c: pd.Series(dtype=float) for c in value_columns}})
    if grid.empty or events.empty:
        return empty()
    left = grid.loc[:, list(_GRID_KEYS)].assign(**{key_col: grid[key_col].astype(object), grid_ts_col: pd.to_datetime(grid[grid_ts_col], utc=True).astype('datetime64[ns, UTC]')})
    right = events.assign(**{key_col: events[key_col].astype(object), available_col: pd.to_datetime(events[available_col], utc=True, errors='coerce').astype('datetime64[ns, UTC]')})
    right = right.loc[right[available_col].notna() & right[available_col].le(left[grid_ts_col].max())]
    if right.empty:
        return empty()
    deduped = deduplicate_pit_revisions(right, key_columns=(key_col, available_col), available_col=available_col, revision_columns=revision_columns)
    merged = pd.merge_asof(left.sort_values([grid_ts_col, key_col], kind='mergesort'), deduped[[key_col, available_col, *value_columns]].sort_values([available_col, key_col], kind='mergesort'), by=key_col, left_on=grid_ts_col, right_on=available_col, direction='backward', allow_exact_matches=True)
    return merged.loc[merged[available_col].notna(), out_cols].sort_values([key_col, grid_ts_col], kind='mergesort', ignore_index=True)


def attach_slot_aux_and_pit_events(
    factor, slot, aligned: pd.DataFrame, bars_attrs: dict, instruments: Sequence[str], as_of: pd.Timestamp | None,
) -> pd.DataFrame:
    """Attach declared AUX_FEATURES and PIT_FINANCIAL_TABLES onto an aligned slot signal grid."""
    if not aligned.empty and (aux_features := getattr(factor, 'AUX_FEATURES', None)):
        aux_df = slot.read_aux_features(aligned[list(_GRID_KEYS)], features=aux_features)
        aux_cols = [c for c in aux_features if c in aux_df.columns and c not in aligned.columns]
        if aux_cols:
            aligned = aligned.merge(aux_df[[*_GRID_KEYS, *aux_cols]], on=list(_GRID_KEYS), how='left', validate='one_to_one')
            aligned.attrs = bars_attrs.copy()
    if pit_tables := getattr(factor, 'PIT_FINANCIAL_TABLES', None):
        reader = getattr(slot.aux_features, 'read_pit_financial_events', None)
        if callable(reader):
            pit_cutoff = as_of if as_of is not None else (aligned['timestamp_utc'].max() if not aligned.empty else None)
            factor._slot_pit_financial_events = {
                tbl: (pd.DataFrame(columns=['instrument_id', 'report_date', 'available_at_utc', *fields])
                      if aligned.empty or pit_cutoff is None
                      else reader(tbl, instruments, fields, as_of_utc=pit_cutoff, deduplicate=False))
                for tbl, fields in pit_tables
            }
    return aligned


def slice_pit_financial_events(
    pit_events: dict[str, pd.DataFrame], window_instruments: set[str], cutoff: pd.Timestamp | None, *, timezone: str = 'UTC',
) -> dict[str, pd.DataFrame]:
    """Slice prefetched PIT financial events to the active instruments and causal cutoff."""
    c_utc = (cutoff.tz_convert('UTC') if cutoff.tzinfo is not None else cutoff.tz_localize('UTC')) if cutoff is not None else None
    local_day = pd.Timestamp(c_utc.tz_convert(timezone).date()) if c_utc is not None else None
    out: dict[str, pd.DataFrame] = {}
    for tbl, ev in pit_events.items():
        if ev.empty:
            out[tbl] = ev.copy()
            continue
        m = ev['instrument_id'].isin(window_instruments)
        if c_utc is not None:
            m &= pd.to_datetime(ev['available_at_utc'], utc=True) <= c_utc
            if 'report_date' in ev.columns:
                m &= pd.to_datetime(ev['report_date']).dt.normalize() <= local_day
        out[tbl] = ev.loc[m].reset_index(drop=True)
    return out


__all__ = ['align_pit_events_to_grid', 'attach_slot_aux_and_pit_events', 'compute_pit_available_at_utc', 'deduplicate_pit_revisions', 'restore_pit_report_history', 'slice_pit_financial_events', 'validate_manifest_aux_schema', 'validate_qualified_table', 'validate_sql_identifier']
