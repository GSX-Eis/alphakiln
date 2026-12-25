"""Explicit external minute-Bar normalization and atomic DuckDB imports."""
from __future__ import annotations

from contextlib import nullcontext

import duckdb
import numpy as np
import pandas as pd

from utils.bars.external_adapter import (
    CONVERSION_MARKER,
    ExternalBarSourceSpec,
    _external_timestamps,
    _validate_factors,
    adapt_external_bars,
)
from utils.contracts.bar_contracts import (
    BAR_COLUMNS, PRICE_COLUMNS, ContractValidationError, validate_bar_frame,
)
from utils.db_transactions import import_transaction
from utils.bars.metadata import (
    ALL_METADATA_COLUMNS,
    METADATA_COLUMNS,
    OPTIONAL_METADATA_COLUMNS,
    _calendar_key,
    calendar_name,
    calendars_for_bars,
    instrument_calendar,
    store_instrument_metadata,
    validate_instrument_metadata,
)
from utils.market_db.storage import _require_same_hash
from utils.market_db.validation import (
    market_db_calendar_bounds, require_market_db_profile, validate_market_db_frequencies,
    validate_market_db_metadata, validate_market_db_provider,
)
from utils.time_axis.futures import futures_calendar
from utils.time_axis import BarSchedule, Frequency

STORED_BAR_COLUMNS = (*BAR_COLUMNS, 'money', 'factor')


def import_market_bars(connection: duckdb.DuckDBPyConnection, bars: pd.DataFrame,
                       metadata: pd.DataFrame, *, bucket_strategy: str | None = None,
                       derive: tuple[str, ...] = (), legacy_compatibility: bool = True,
                       slot_provider: str | None = None, check_only: bool = False,
                       _transaction_open: bool = False) -> int:
    """Insert metadata and bars atomically; duplicate keys fail without replacement.

    The caller owns the explicit connection and its database destination. This
    function neither opens a default database nor nests an existing transaction.
    Existing metadata must match exactly, so old bars cannot change interpretation.
    New callers set legacy_compatibility=False. Old domestic calls without a
    policy retain only market_bars and do not create frequency/quality entries.
    """
    profile = require_market_db_profile(connection, write=True)
    if slot_provider is not None:
        validate_market_db_provider(profile, slot_provider)
    if not isinstance(legacy_compatibility, bool):
        raise ContractValidationError('legacy_compatibility must be a boolean')
    metadata = validate_instrument_metadata(metadata)
    frame = validate_bar_frame(bars).reset_index(drop=True)
    if derive and len(frame.frequency.unique()) != 1:
        raise ContractValidationError('derive requires a single source frequency')
    validate_market_db_metadata(profile, metadata, calendar_name=calendar_name)
    validate_market_db_frequencies(profile, (*frame.frequency.unique(), *derive))
    if derive:
        source = Frequency.parse(frame.frequency.iloc[0])
        targets = [Frequency.parse(target) for target in derive]
        if len({target.canonical for target in targets}) != len(targets):
            raise ContractValidationError('Duplicate target frequency')
        if any(target.duration <= source.duration for target in targets):
            raise ContractValidationError('Target frequency must be coarser than source frequency')
    if 'exchange' in frame:
        pairs = frame[['instrument_id', 'exchange']].drop_duplicates()
        for instrument, exchange in pairs.itertuples(index=False, name=None):
            if not isinstance(exchange, str) or profile.exchange_aliases.get(exchange, exchange) != instrument.rsplit('.', 1)[1]:
                raise ContractValidationError(f'Bar exchange {exchange!r} disagrees with {instrument!r}')
    if 'asset_class' in frame:
        assets = frame.instrument_id.map(metadata.set_index('instrument_id').asset_class)
        if not frame.asset_class.eq(assets).fillna(False).all():
            raise ContractValidationError('Bar asset_class disagrees with instrument_metadata')
    _validate_factors(frame, metadata)
    for name in ('money', 'factor', 'open_interest'):
        if name not in frame:
            frame[name] = np.nan
    from utils.bars.catalog import CatalogEntry, create_bar_table, register_entry
    from utils.bars.quality import scan_quality
    from utils.bars.builder import code_version

    frame['_legacy_frequency'] = frame.frequency
    canonical = {value: Frequency.parse(value).canonical for value in frame.frequency.unique()}
    frame['frequency'] = frame.frequency.map(canonical)
    if frame.frequency.isna().any():
        raise ContractValidationError('Invalid frequency for physical Bar table')
    frame = validate_bar_frame(frame).reset_index(drop=True)
    calendars = calendars_for_bars(metadata, frame)
    metadata_by_id = metadata.set_index('instrument_id', drop=False).to_dict('index')
    scoped_calendars = {}
    grids = {}
    plans = []
    revision = code_version()
    for (instrument, frequency), group in frame.groupby(['instrument_id', 'frequency']):
        cal = calendars[instrument]
        owners = cal.session_dates_at(pd.DatetimeIndex(group.timestamp_utc))
        if owners.hasnans:
            raise ContractValidationError('Imported bars must belong to an open Session')
        first, last = owners.min(), owners.max()
        market_db_calendar_bounds(profile, first, last)
        if cal.timezone != profile.timezone:
            raise ContractValidationError(f'Calendar timezone {cal.timezone!r} disagrees with {profile.timezone!r}')
        if cal.is_domestic_futures and bucket_strategy is None and legacy_compatibility and not derive:
            # Preserve the stage-5/6.1 raw import entry without inventing a policy.
            continue
        meta = metadata_by_id[instrument]
        key = _calendar_key(meta, first, last)
        if key not in scoped_calendars:
            scoped_calendars[key] = instrument_calendar(meta, first, last)
        cal = scoped_calendars[key]
        schedule = BarSchedule(cal, frequency, bucket_strategy=bucket_strategy)
        grid_key = (cal.calendar_hash, frequency, schedule.bucket_strategy)
        if grid_key not in grids:
            grids[grid_key] = schedule.session_slots()
        grid = grids[grid_key]
        if not group.timestamp_utc.isin(grid.start_utc).all():
            raise ContractValidationError('Imported timestamp is off the Bar schedule grid')
        plans.append((instrument, frequency, schedule, first, last, group.index, grid))
    if check_only:
        return len(frame)
    with nullcontext() if _transaction_open else import_transaction(connection):
        _require_same_hash(require_market_db_profile(connection, write=True), profile, 'Import database changed')
        store_instrument_metadata(connection, metadata)
        if legacy_compatibility:
            from data_pipeline.loaders.schema_registry import get_table_ddl

            connection.execute(get_table_ddl('market_bars'))
        stored = frame.loc[:, STORED_BAR_COLUMNS].assign(frequency=frame['_legacy_frequency'])
        # A relation avoids registering a persistent caller-visible temporary view.
        # pandas NaN normally becomes SQL NULL; preserve bad-price evidence in
        # the NOT NULL price columns as IEEE NaN for downstream invalid_price.
        projection = ', '.join(
            f'coalesce("{name}", CAST(\'NaN\' AS DOUBLE)) AS "{name}"'
            if name in PRICE_COLUMNS else f'"{name}"' for name in STORED_BAR_COLUMNS)
        if legacy_compatibility:
            connection.from_df(stored).project(projection).insert_into('market_bars')
        # Stage-5 callers mutate market_bars directly. Keep that compatibility
        # snapshot; stage-6 consumers read only the per-frequency physical tables.
        for instrument, frequency, schedule, first, last, indexes, grid in plans:
            name = create_bar_table(connection, frequency)
            incoming = frame.loc[indexes, [*STORED_BAR_COLUMNS, 'open_interest']].assign(
                n_source_bars=1, n_expected_bars=1, is_complete=True)
            # Migration appends columns, so insertion must follow the physical order.
            incoming = incoming[[row[0] for row in connection.execute(f'DESCRIBE {name}').fetchall()]]
            projection = ', '.join(
                f'coalesce("{column}", CAST(\'NaN\' AS DOUBLE)) AS "{column}"'
                if column in PRICE_COLUMNS else f'"{column}"' for column in incoming)
            connection.from_df(incoming).project(projection).insert_into(name)
            # Re-audit whole affected sessions so incremental imports can close gaps.
            observed = connection.execute(
                f'SELECT timestamp_utc, is_complete FROM {name} WHERE instrument_id=? '
                'AND timestamp_utc BETWEEN ? AND ?',
                [instrument, grid.start_utc.min(), grid.start_utc.max()]).fetchdf()
            observed['timestamp_utc'] = pd.to_datetime(observed.timestamp_utc, utc=True)
            scan_quality(connection, instrument, schedule, observed, grid=grid)
            register_entry(connection, CatalogEntry(frequency, name, instrument_id=instrument,
                source_version=','.join(sorted(set(incoming.data_version))), bucket_strategy=schedule.bucket_strategy,
                calendar_hash=schedule.calendar.calendar_hash, code_version=revision,
                coverage_start=first, coverage_end=last, quality_status='scanned'))
        if derive:
            if profile.market_domain == 'cn_equity':
                import slots.jq_ashare_local  # noqa: F401 - register built-in cn_equity panel reader
            from utils.bars.builder import build_bars
            for instrument, frequency, _, first, last, _, _ in plans:
                build_bars(connection, source=frequency, targets=derive, instruments=[instrument],
                           start=first, end=last, bucket_strategy=bucket_strategy,
                           _transaction_open=True)
    return len(frame)
