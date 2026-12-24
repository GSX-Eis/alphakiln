"""Pure instrument metadata validation, calendar resolution, and persistence helpers."""
from __future__ import annotations

from collections.abc import Mapping
import json
from numbers import Real
import re
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pandas_market_calendars as pmc

from utils.contracts.bar_contracts import ContractValidationError, _text
from utils.session_calendar import BUILTIN_CALENDAR_IDS, SessionCalendar, VERIFIED_XSHG
from utils.time_axis.futures import futures_calendar

METADATA_COLUMNS = ('instrument_id', 'asset_class', 'exchange', 'timezone',
                    'contract_expiry', 'price_adjustment', 'point_value',
                    'rth_reference_calendar')
OPTIONAL_METADATA_COLUMNS = ('calendar_id', 'product_root', 'contract_month', 'custom_sessions')
ALL_METADATA_COLUMNS = (*METADATA_COLUMNS, *OPTIONAL_METADATA_COLUMNS)
_DATED_FUTURES_ASSET_CLASSES = frozenset({'futures', 'dated_futures', 'crypto_futures', 'crypto_dated_futures'})
_CONTINUOUS_CONTRACT_RE = re.compile(r'^[A-Z]+[_-]?(?:888+|000+)$')


def calendar_name(metadata: Mapping) -> str:
    """Resolve supported exchange aliases; other exchanges use their PMC name."""
    explicit = metadata.get('calendar_id')
    if isinstance(explicit, str) and explicit:
        return 'XSHG' if explicit == VERIFIED_XSHG else explicit
    if metadata.get('asset_class') == 'futures':
        root = metadata.get('product_root')
        if metadata['exchange'] in ('SHFE', 'INE', 'DCE', 'CZCE', 'CFFEX', 'GFEX'):
            return futures_calendar(root, exchange=metadata['exchange'])['calendar_id']
        if isinstance(root, str):
            raise ValueError(f'Explicit calendar_id is required for futures product_root={root}')
    return {'CME': 'CME Globex Equity', 'XSHE': 'XSHG', 'SSE': 'XSHG', 'SZSE': 'XSHG'}.get(
        metadata['exchange'], metadata['exchange'])


def instrument_calendar(metadata: Mapping, start: str, end: str) -> SessionCalendar:
    template = metadata.get('custom_sessions')
    return SessionCalendar(calendar_name(metadata), start, end,
                           rth_reference_calendar=metadata['rth_reference_calendar'],
                           custom_sessions=json.loads(template) if template is not None else None)


def _calendar_key(metadata: Mapping, start: str, end: str) -> tuple:
    return (calendar_name(metadata), metadata['rth_reference_calendar'],
            metadata.get('custom_sessions'), start, end)


def validate_instrument_metadata(metadata: pd.DataFrame) -> pd.DataFrame:
    """Validate concrete instruments before any database changes."""
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ContractValidationError('metadata must be a DataFrame with unique columns')
    frame = metadata.copy()
    for name in OPTIONAL_METADATA_COLUMNS:
        if name not in frame:
            frame[name] = None
        frame[name] = frame[name].astype(object).where(frame[name].notna(), None)
    if 'asset_class' not in frame:
        raise ContractValidationError('missing metadata columns: asset_class')
    if 'contract_expiry' not in frame:
        frame['contract_expiry'] = None
    frame['contract_expiry'] = frame['contract_expiry'].astype(object).where(frame['contract_expiry'].notna(), None)
    if 'point_value' not in frame:
        frame['point_value'] = [1.0 if kind == 'equity' else None
                                for kind in frame.get('asset_class', [])]
    missing = set(METADATA_COLUMNS) - set(frame)
    if missing:
        raise ContractValidationError(f'missing metadata columns: {sorted(missing)}')
    if frame.instrument_id.duplicated().any():
        raise ContractValidationError('duplicate instrument_metadata keys')
    for row in frame.to_dict('records'):
        for name in OPTIONAL_METADATA_COLUMNS:
            if row[name] is not None:
                _text(row[name], name)
        if row['contract_month'] is not None:
            if re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', row['contract_month']) is None:
                raise ContractValidationError('contract_month must be YYYY-MM or null')
        for name in ('instrument_id', 'asset_class', 'exchange', 'timezone',
                     'price_adjustment', 'rth_reference_calendar'):
            _text(row[name], name)
        try:
            ZoneInfo(row['timezone'])
            name, reference = calendar_name(row), row['rth_reference_calendar']
            if row['custom_sessions'] is None:
                names = (name, reference)
            else:
                if row['calendar_id'] is None:
                    raise ValueError('custom_sessions requires an explicit calendar_id')
                template = json.loads(row['custom_sessions'])
                if not isinstance(template, dict) or template.get('timezone') != row['timezone']:
                    raise ValueError('custom_sessions timezone must match instrument timezone')
                names = () if name == reference else (reference,)
            for cal_id in names:
                if cal_id not in BUILTIN_CALENDAR_IDS and cal_id not in pmc.get_calendar_names():
                    raise ValueError(f'Unknown calendar: {cal_id}')
        except (KeyError, RuntimeError, ValueError) as exc:
            raise ContractValidationError(f'Unknown timezone or calendar: {exc}') from exc
        point = row['point_value']
        if (isinstance(point, (bool, np.bool_)) or not isinstance(point, Real)
                or not np.isfinite(point) or point <= 0):
            raise ContractValidationError('point_value must be a positive finite real number')
        expiry = row['contract_expiry']
        if expiry is not None and not isinstance(expiry, str):
            raise ContractValidationError('contract_expiry must be a string or None')
        code = row['instrument_id'].upper()
        symbol = code.rsplit('.', 1)[0]
        if 'CONT' in code or 'MAIN' in code:
            raise ContractValidationError('continuous/main contracts are unsupported')
        if row['asset_class'] in _DATED_FUTURES_ASSET_CLASSES:
            if (not expiry or re.fullmatch(r'\d{4}-\d{2}(?:-\d{2})?', expiry) is None
                    or _CONTINUOUS_CONTRACT_RE.fullmatch(symbol)):
                raise ContractValidationError('futures require a single concrete contract_expiry')
            try:
                pd.Timestamp(expiry)
            except ValueError as exc:
                raise ContractValidationError('Invalid contract_expiry') from exc
            if row['price_adjustment'] != 'none':
                raise ContractValidationError('futures price_adjustment must be none')
    return frame.loc[:, ALL_METADATA_COLUMNS].reset_index(drop=True)


def calendars_for_bars(metadata: pd.DataFrame, bars: pd.DataFrame) -> dict[str, SessionCalendar]:
    """Bind calendars to data dates, padding overnight ownership and label exits."""
    calendars = {}
    cache = {}
    observed = bars.groupby('instrument_id').timestamp_utc.agg(['min', 'max'])
    raw_coverage = bars.attrs.get('raw_coverage_by_instrument', {})
    for row in metadata.to_dict('records'):
        instrument = row['instrument_id']
        bounds = raw_coverage.get(instrument)
        if bounds is None and instrument in observed.index:
            bounds = observed.loc[instrument]
        if bounds is None or len(bounds) == 0:
            continue
        local = pd.DatetimeIndex(bounds).tz_convert(row['timezone'])
        start = (local.min() - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        end = (local.max() + pd.Timedelta(days=7)).strftime('%Y-%m-%d')
        key = _calendar_key(row, start, end)
        if key not in cache:
            cache[key] = instrument_calendar(row, start, end)
        calendars[instrument] = cache[key]
    return calendars


def store_instrument_metadata(connection: duckdb.DuckDBPyConnection, metadata: pd.DataFrame) -> None:
    """Persist validated metadata inside the caller's Bar writer transaction."""
    metadata = validate_instrument_metadata(metadata)
    connection.execute('''CREATE TABLE IF NOT EXISTS instrument_metadata (
        instrument_id VARCHAR PRIMARY KEY, asset_class VARCHAR NOT NULL,
        exchange VARCHAR NOT NULL, timezone VARCHAR NOT NULL, contract_expiry VARCHAR,
        price_adjustment VARCHAR NOT NULL, point_value DOUBLE NOT NULL,
        rth_reference_calendar VARCHAR NOT NULL)''')
    for name in OPTIONAL_METADATA_COLUMNS:
        connection.execute(f'ALTER TABLE instrument_metadata ADD COLUMN IF NOT EXISTS {name} VARCHAR')
    for row in metadata.itertuples(index=False, name=None):
        existing = connection.execute(
            f'SELECT {", ".join(ALL_METADATA_COLUMNS)} FROM instrument_metadata WHERE instrument_id = ?',
            [row[0]]).fetchone()
        if existing is not None and existing != row:
            raise ContractValidationError(f'Conflicting metadata for {row[0]}')
        if existing is None:
            columns = ', '.join(ALL_METADATA_COLUMNS)
            placeholders = ', '.join('?' for _ in ALL_METADATA_COLUMNS)
            connection.execute(f'INSERT INTO instrument_metadata ({columns}) VALUES ({placeholders})', row)
