"""Explicit external minute-Bar normalization into canonical UTC bar frames."""
from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from utils.bars.metadata import calendars_for_bars, validate_instrument_metadata
from utils.contracts.bar_contracts import (
    BAR_COLUMNS, ContractValidationError, _duration, _numeric_column, _text, validate_bar_frame,
)
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule

CONVERSION_MARKER = 'external_bar_conversion'


def _validate_factors(bars: pd.DataFrame, metadata: pd.DataFrame) -> None:
    missing = set(bars.instrument_id) - set(metadata.instrument_id)
    if missing:
        raise ContractValidationError(f'Missing instrument metadata: {sorted(missing)}')
    for name in ('money', 'factor', 'open_interest'):
        if name in bars and not bars[name].isna().all():
            values = _numeric_column(bars[name])
            if np.isinf(values).any():
                raise ContractValidationError(f'{name} must be finite or null')
            if name == 'open_interest' and (values < 0).any():
                raise ContractValidationError('open_interest must be nonnegative or null')
    if 'factor' in bars:
        futures = set(metadata.loc[metadata.asset_class == 'futures', 'instrument_id'])
        factors = bars.loc[bars.instrument_id.isin(futures), 'factor'].dropna()
        if (factors != 1.0).any():
            raise ContractValidationError('futures factor must be null or 1.0; adjustment unsupported')


@dataclass(frozen=True)
class ExternalBarSourceSpec:
    """No implicit timestamp, timezone, volume or mapping semantics."""

    timestamp_anchor: str | None = None
    source_timezone: str | None = None
    volume_mode: str | None = None
    column_mapping: Mapping[str, str] | None = None
    conversion_applied: bool = False

    def __post_init__(self) -> None:
        if self.timestamp_anchor not in ('bar_start', 'bar_end'):
            raise ContractValidationError('timestamp_anchor must explicitly be bar_start or bar_end')
        if not isinstance(self.source_timezone, str) or not self.source_timezone:
            raise ContractValidationError('source_timezone is required')
        try:
            ZoneInfo(self.source_timezone)
        except (KeyError, ValueError) as exc:
            raise ContractValidationError('source_timezone must be an IANA timezone') from exc
        if self.volume_mode not in ('interval', 'cumulative', 'cumulative_session'):
            raise ContractValidationError('volume_mode must explicitly be interval or cumulative')
        if (not isinstance(self.column_mapping, Mapping) or not self.column_mapping
                or any(not isinstance(k, str) or not isinstance(v, str)
                       for k, v in self.column_mapping.items())):
            raise ContractValidationError('column_mapping is required and must map column names')
        if self.conversion_applied:
            raise ContractValidationError('external bars already converted')


def _external_timestamps(values: pd.Series, timezone: str) -> pd.DatetimeIndex:
    converted = []
    zone = ZoneInfo(timezone)
    for value in values:
        try:
            if not isinstance(value, (str, datetime)):
                raise ValueError('timestamp must be a datetime or timestamp string')
            ts = pd.Timestamp(value)
            if pd.isna(ts):
                raise ValueError('timestamp must not be missing')
            if ts.tzinfo is None:
                if timezone in ('UTC', 'Etc/UTC'):
                    raise ValueError('UTC source requires explicitly aware UTC timestamps')
                ts = ts.tz_localize(timezone, ambiguous='raise', nonexistent='raise')
            elif ts.utcoffset() != ts.tz_convert(zone).utcoffset():
                raise ValueError('timestamp offset conflicts with source_timezone')
            converted.append(ts.tz_convert('UTC'))
        except Exception as exc:
            raise ContractValidationError(f'Invalid timestamp for source_timezone {timezone}: {exc}') from exc
    return pd.DatetimeIndex(converted, tz='UTC').astype('datetime64[ns, UTC]')


def adapt_external_bars(data: pd.DataFrame | str | Path, spec: ExternalBarSourceSpec, *,
                        metadata: pd.DataFrame, frequency: str, source: str,
                        data_version: str, instrument_id: str | None = None,
                        calendar: SessionCalendar | Mapping[str, SessionCalendar] | None = None,
                        bucket_strategy: str | None = None,
                        schedule: BarSchedule | None = None,
                        through_utc: datetime | None = None,
                        ) -> pd.DataFrame:
    """Normalize mapped source data, optionally against the declared Bar schedule."""
    if not isinstance(spec, ExternalBarSourceSpec):
        raise ContractValidationError('spec must be an ExternalBarSourceSpec')
    # Recheck mutable mapping contents at the consumption boundary.
    spec.__post_init__()
    duration = _duration(frequency)
    if through_utc is not None and schedule is None:
        raise ContractValidationError('A Bar schedule is required to truncate signal inputs')
    metadata = validate_instrument_metadata(metadata)
    if not isinstance(data, pd.DataFrame):
        with Path(data).open(encoding='utf-8-sig', newline='') as handle:
            header = next(csv.reader(handle), [])
        if len(header) != len(set(header)):
            raise ContractValidationError('source column names must be unique')
        text_columns = {name: 'string' for name, target in spec.column_mapping.items()
                        if target in ('instrument_id', 'timestamp')}
        data = pd.read_csv(data, dtype=text_columns)
    if data.attrs.get(CONVERSION_MARKER) or set(BAR_COLUMNS).issubset(data.columns):
        raise ContractValidationError('external bars already converted')
    if not data.columns.is_unique or set(spec.column_mapping) - set(data):
        raise ContractValidationError('column_mapping references missing or duplicate source columns')
    frame = data.rename(columns=dict(spec.column_mapping)).copy()
    required = {'timestamp', 'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(spec.column_mapping.values()) or not frame.columns.is_unique:
        raise ContractValidationError('column_mapping must cover required columns without duplicates')
    if instrument_id is not None:
        _text(instrument_id, 'instrument_id')
        if 'instrument_id' in frame and not frame.instrument_id.eq(instrument_id).all():
            raise ContractValidationError('instrument_id conflicts with mapped source instrument')
        frame['instrument_id'] = instrument_id
    elif 'instrument_id' not in spec.column_mapping.values():
        raise ContractValidationError('instrument_id must be supplied or explicitly mapped')
    frame['timestamp_utc'] = _external_timestamps(frame.pop('timestamp'), spec.source_timezone)
    if spec.timestamp_anchor == 'bar_end':
        if schedule is not None:
            if through_utc is not None:
                frame = frame.loc[frame.timestamp_utc.le(through_utc)].copy()
            starts_by_end = {}
            for ts in frame.timestamp_utc.unique():
                if ts in starts_by_end:
                    continue
                session = schedule.calendar.session_at(ts - pd.Timedelta(nanoseconds=1), schedule.view)
                if session is None:
                    raise ContractValidationError('bar_end must belong to an open Session')
                slots = schedule.for_session(session)
                starts_by_end.update(zip(slots.end_utc, slots.start_utc))
                if ts not in starts_by_end:
                    raise ContractValidationError('bar_end is off the Bar schedule grid')
            frame['timestamp_utc'] = pd.DatetimeIndex(
                frame.timestamp_utc.map(starts_by_end), tz='UTC').astype('datetime64[ns, UTC]')
        else:
            frame['timestamp_utc'] -= duration
    elif schedule is not None:
        if through_utc is not None:
            frame = frame.loc[frame.timestamp_utc.lt(through_utc)]
        ends = {ts: schedule.end_at(ts) for ts in frame.timestamp_utc.unique()}
        if through_utc is not None:
            frame = frame.loc[frame.timestamp_utc.isin(ts for ts, end in ends.items() if end <= through_utc)]
    frame = frame.assign(frequency=frequency, source=source, data_version=data_version)
    # Validate cumulative values and unique keys before differencing can hide errors.
    frame = validate_bar_frame(frame).reset_index(drop=True)
    _validate_factors(frame, metadata)
    if spec.volume_mode != 'interval':
        view = schedule.view if schedule is not None else 'ETH'
        calendars = calendar or calendars_for_bars(metadata, frame)
        sessions = []
        for row in frame.itertuples():
            cal = calendars.get(row.instrument_id) if isinstance(calendars, Mapping) else calendars
            if not isinstance(cal, SessionCalendar):
                raise ContractValidationError(f'Missing calendar for {row.instrument_id}')
            session = cal.session_at(row.timestamp_utc, view)
            if session is None:
                raise ContractValidationError('cumulative_session volume requires an open session')
            sessions.append(session.session_date)
        groups = frame.groupby([frame.instrument_id, pd.Series(sessions, index=frame.index)])
        for (instrument, day), group in groups:
            cal = calendars.get(instrument) if isinstance(calendars, Mapping) else calendars
            grid = cal.expected_bar_opens(day, frequency, view=view, bucket_strategy=bucket_strategy)
            positions = grid.get_indexer(group.timestamp_utc)
            if ((positions < 0).any() or (np.diff(positions) != 1).any()
                    or (spec.volume_mode == 'cumulative' and positions[0] != 0)):
                raise ContractValidationError('cumulative_session volume has off-grid or missing bars')
        difference = groups.volume.diff().fillna(frame.volume)
        if (difference < -1e-9).any():
            raise ContractValidationError('cumulative_session volume decreased within session')
        frame['volume'] = difference.clip(lower=0)
    frame = validate_bar_frame(frame).reset_index(drop=True)
    frame.attrs.update({CONVERSION_MARKER: True, 'timestamp_anchor': 'bar_start',
                        'source_timezone': 'UTC', 'volume_mode': 'interval'})
    return frame
