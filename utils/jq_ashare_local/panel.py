"""Transitional readers for historical A-share panels and snapshots."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from utils.bars.external_adapter import ExternalBarSourceSpec, adapt_external_bars
from utils.bars.catalog import BarCatalog, CatalogEntry, identifier, table_exists
from utils.bars.metadata import calendars_for_bars
from utils.bars.quality import warn_quality
from utils.bars.source import BarSource, MissingBarDataError, _bounds, _instrument_ids, _utc_bound
from utils.contracts.bar_contracts import ContractValidationError, _duration
from utils.contracts.csv_reader import _record_raw_coverage
from utils.data_access_config import DataAccessConfig, load_data_access_config
from utils.data_store import binding_contract, connect_read_only, resolve_connection_binding
from utils.market_db import MarketDbProfile, MarketDbProfileError
from utils.market_db.errors import (
    MARKET_DB_BINDING_MISMATCH, MARKET_DB_DOMAIN_MISMATCH, MARKET_DB_PROFILE_MISSING, MARKET_DB_PROVIDER_MISMATCH,
)
from utils.market_db.storage import _current_catalog, _require_same_hash
from utils.market_db.validation import (
    calendar_key, market_db_calendar_bounds, require_market_db_profile,
    validate_market_db_calendar, validate_market_db_provider,
)
from utils.session_calendar import SessionCalendar
from utils.time_axis import Frequency

if TYPE_CHECKING:
    from utils.duckdb_adapter import DuckDBAdapter

TIMEZONE = 'Asia/Shanghai'
LEGACY_CALENDAR_ID = 'XSHG'
LEGACY_5M_TIMEZONE = TIMEZONE
LEGACY_5M_TIMESTAMP_ANCHOR = 'bar_end'
_DAILY_SEMANTICS = 'local_midnight_day_identifier_pit'
_INTRADAY_SEMANTICS = 'Asia/Shanghai_bar_end'
PRICE_TABLES = {'1d': 'price_data_daily', '5min': 'price_data_5m'}
BAR_KEYS = ['instrument_id', 'timestamp_utc', 'session_id']


def table_columns(connection: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
    return {name: dtype for name, dtype, *_ in
            connection.execute(f'DESCRIBE {identifier(table)}').fetchall()}


def local_day(timestamp: pd.Timestamp) -> pd.Timestamp:
    return timestamp.tz_convert(TIMEZONE).tz_localize(None).normalize()


def require_ashare_panel_profile(
    connection: duckdb.DuckDBPyConnection, *, expected: MarketDbProfile | None = None,
) -> MarketDbProfile:
    profile = require_market_db_profile(connection)
    validate_market_db_provider(profile, 'jq_ashare_local', domain='cn_equity')
    validate_market_db_calendar(profile, LEGACY_CALENDAR_ID, TIMEZONE)
    if expected is not None:
        _require_same_hash(profile, expected, 'Factor database disagrees with its Slot')
    return profile


def validate_ashare_slot_profile(
    actual: MarketDbProfile, expected: MarketDbProfile | None, *,
    require_provider: bool, defer_domain_mismatch: bool,
) -> MarketDbProfile | None:
    """Verify hash agreement and optionally defer domain mismatch to panel reads."""
    if expected is not None:
        _require_same_hash(actual, expected, 'Factor database disagrees with its Slot')
    if require_provider:
        try:
            validate_market_db_provider(actual, 'jq_ashare_local', domain='cn_equity')
        except MarketDbProfileError as exc:
            if defer_domain_mismatch and exc.code in (MARKET_DB_DOMAIN_MISMATCH, MARKET_DB_PROVIDER_MISMATCH):
                return None
            raise
    return actual


def _connection_physical_path(connection: duckdb.DuckDBPyConnection | None) -> Path | None:
    if connection is None:
        return None
    from utils.file_lock import fetcher_lock
    with fetcher_lock(connection):
        _, filename, frozen_path = _current_catalog(connection)
    actual_path = frozen_path or filename
    if not actual_path:
        return None
    return Path(actual_path).expanduser().resolve()


def _connection_matches_path(
    connection: duckdb.DuckDBPyConnection | None, resolved_path: Path, bindings: Mapping | None,
) -> bool:
    if connection is None:
        return False
    from utils.file_lock import fetcher_lock
    with fetcher_lock(connection):
        actual_path = _connection_physical_path(connection)
        if actual_path is None or actual_path != resolved_path:
            return False
        _, _, frozen_path = _current_catalog(connection)
    if binding_contract(dict(bindings) if bindings is not None else None).get('input_db') and frozen_path is None:
        return False
    return True


def _resolved_bound_path(path: str | Path | None, bindings: Mapping | None) -> Path | None:
    if path is None:
        return None
    raw_bindings = dict(bindings) if bindings is not None else None
    contract = binding_contract(raw_bindings)
    bound_path = resolve_connection_binding(path, contract)[0] if contract else path
    return Path(str(bound_path)).expanduser().resolve()


def resolve_ashare_path_profile(
    path: str | Path | None, *, bindings: Mapping | None = None,
    connection: duckdb.DuckDBPyConnection | None = None, expected: MarketDbProfile | None = None,
    has_native: bool = False, require_provider: bool = True,
) -> MarketDbProfile | None:
    """Probe a file-backed DuckDB profile read-only without opening adapter or frozen table views."""
    if path is None:
        return expected
    raw_bindings = dict(bindings) if bindings is not None else None
    contract = binding_contract(raw_bindings)
    resolved = _resolved_bound_path(path, raw_bindings)
    snap_mode = contract.get("input_backend") == "parquet_snapshot"
    if resolved is None or (not snap_mode and not resolved.is_file()) or _connection_matches_path(connection, resolved, raw_bindings):
        return expected
    try:
        # Path binding is already checked above; pass {} locally to skip table views unless in parquet_snapshot mode.
        with connect_read_only(resolved if not snap_mode else path, bindings=(contract if snap_mode else {})) as path_conn:
            actual = require_market_db_profile(path_conn)
    except duckdb.ConnectionException:
        # Another RW handle in the same process holds this file; defer validation to first read.
        if has_native or connection is not None:
            raise
        return expected
    except MarketDbProfileError as exc:
        if expected is not None or exc.code != MARKET_DB_PROFILE_MISSING:
            raise
        return expected
    validated = validate_ashare_slot_profile(
        actual, expected, require_provider=require_provider,
        defer_domain_mismatch=not has_native and connection is None,
    )
    return expected if validated is None else validated


def resolve_ashare_slot_profile(
    factor, native, feed_cls: type,
) -> tuple[MarketDbProfile | None, str | None]:
    """Resolve and cross-check MarketDbProfile across explicit slot, db_connection, and duckdb_path."""
    profile = native.market_db_profile if native is not None else None
    native_feed = getattr(native, 'bar_feed', None)
    native_is_factor_feed = native is not None and isinstance(native_feed, feed_cls)
    native_conn = getattr(native_feed, 'connection', None)
    native_adapter = getattr(native_feed, 'adapter', None) if native_is_factor_feed else None
    native_path = (
        getattr(native_adapter, 'duckdb_path', None) if native_adapter is not None
        else getattr(native_feed, 'path', None)
    ) if native_is_factor_feed else None
    native_bindings = (
        getattr(native_adapter, 'data_bindings', getattr(native_feed, 'bindings', None))
        if native_adapter is not None else getattr(native_feed, 'bindings', None)
    ) if native_is_factor_feed else None
    native_parquet_dir = getattr(native_adapter, 'parquet_dir', None) if native_adapter is not None else None
    native_source_policy = getattr(native_adapter, 'source_policy', None) if native_adapter is not None else None
    native_feed_profile = getattr(native_feed, 'profile', None) if native_is_factor_feed else None
    if native_feed_profile is not None:
        profile = validate_ashare_slot_profile(
            native_feed_profile, profile, require_provider=True, defer_domain_mismatch=False,
        )

    connection = factor.db_connection
    adapter = getattr(factor, '_duckdb_adapter', None)
    if adapter is not None:
        path = getattr(adapter, 'duckdb_path', None)
        bindings = getattr(adapter, 'data_bindings', getattr(factor, 'data_bindings', None))
        factor_parquet_dir = getattr(adapter, 'parquet_dir', None)
        factor_source_policy = getattr(adapter, 'source_policy', None)
    else:
        is_cloud = getattr(factor, '_is_cloud_environment', None)
        bindings = getattr(factor, 'data_bindings', None)
        factor_source_policy = getattr(factor, 'source_policy', None)
        if callable(is_cloud) and is_cloud():
            path = None
            factor_parquet_dir = None
        else:
            factor_parquet_dir = getattr(factor, 'parquet_dir', None)
            path = getattr(factor, 'duckdb_path', None)
            if path is None and connection is None and factor_parquet_dir is None:
                path = binding_contract(bindings).get('input_db')

    resolved_native_path = _resolved_bound_path(native_path, native_bindings) or _connection_physical_path(native_conn)
    resolved_factor_path = _resolved_bound_path(path, bindings)
    same_file_as_native = (
        resolved_native_path is not None and resolved_factor_path is not None
        and resolved_factor_path == resolved_native_path
    )
    resolved_native_parquet = (
        Path(str(native_parquet_dir)).expanduser().resolve() if native_parquet_dir is not None else None
    )
    resolved_factor_parquet = (
        Path(str(factor_parquet_dir)).expanduser().resolve() if factor_parquet_dir is not None else None
    )
    if native_is_factor_feed and resolved_factor_parquet is not None and (
        native_conn is not None
        or resolved_native_parquet is None
        or resolved_factor_parquet != resolved_native_parquet
        or (resolved_native_path is not None and not same_file_as_native)
        or (resolved_native_path is None and resolved_factor_path is not None)
        or native_source_policy != factor_source_policy
    ):
        raise MarketDbProfileError(
            MARKET_DB_BINDING_MISMATCH,
            'Borrowed Slot source disagrees with factor parquet_dir',
        )

    same_conn_target = connection is not None and (
        connection is native_conn
        or (
            resolved_native_path is not None
            and _connection_matches_path(connection, resolved_native_path, bindings)
            and _connection_matches_path(connection, resolved_native_path, native_bindings)
        )
    )
    cross_source = native_is_factor_feed and (
        (connection is not None and not same_conn_target)
        or (resolved_factor_path is not None and not same_file_as_native)
    )

    if native_is_factor_feed and profile is None:
        if native_conn is not None:
            try:
                actual = require_market_db_profile(native_conn)
            except MarketDbProfileError as exc:
                if exc.code != MARKET_DB_PROFILE_MISSING:
                    raise
            else:
                profile = validate_ashare_slot_profile(
                    actual, profile, require_provider=True, defer_domain_mismatch=False,
                )
        if native_path is not None and profile is None:
            profile = resolve_ashare_path_profile(
                native_path, bindings=native_bindings, connection=native_conn, expected=profile,
                has_native=cross_source, require_provider=True,
            )

    if cross_source and profile is None:
        if resolved_native_path is not None and resolved_factor_path is not None and not same_file_as_native:
            raise MarketDbProfileError(
                MARKET_DB_BINDING_MISMATCH,
                'Borrowed Slot path disagrees with factor duckdb_path before profile resolution',
            )
        raise MarketDbProfileError(
            MARKET_DB_PROFILE_MISSING,
            'Borrowed Slot has no verified MarketDbProfile and cannot accept a different factor source',
        )

    if connection is not None and (not native_is_factor_feed or connection is not native_conn):
        try:
            actual = require_market_db_profile(connection)
        except MarketDbProfileError as exc:
            if profile is not None or exc.code != MARKET_DB_PROFILE_MISSING:
                raise
        else:
            profile = validate_ashare_slot_profile(
                actual, profile, require_provider=native is not None or factor.session_calendar is None,
                defer_domain_mismatch=False,
            )

    if not same_file_as_native:
        if (
            native_is_factor_feed
            and resolved_native_path is not None
            and resolved_factor_path is not None
            and not resolved_factor_path.is_file()
        ):
            raise MarketDbProfileError(
                MARKET_DB_BINDING_MISMATCH,
                'Borrowed Slot path disagrees with missing factor duckdb_path',
            )
        profile = resolve_ashare_path_profile(
            path, bindings=bindings, connection=connection or native_conn, expected=profile,
            has_native=native is not None,
            require_provider=native is not None or factor.session_calendar is None or connection is None,
        )

    return profile, factor.duckdb_path or (str(path) if path is not None else None)


class ASharePanelCatalog(BarCatalog):
    def __init__(self, connection: duckdb.DuckDBPyConnection | None = None, *,
                 config: Mapping | None = None) -> None:
        prices = (load_data_access_config().price_tables if config is None else config.get('price_tables', {}))
        entries = []
        for frequency, name in prices.items():
            parsed = Frequency.parse(frequency)
            if not parsed.is_valid:
                raise ValueError(f'Invalid configured frequency: {frequency!r}')
            entries.append(CatalogEntry(parsed.canonical, name, dataset='equity',
                timestamp_semantics=_DAILY_SEMANTICS if parsed.kind == 'session' else _INTRADAY_SEMANTICS))
        super().__init__(connection, entries=entries)

    def _accepts(self, entry: CatalogEntry) -> bool:
        return entry.timestamp_semantics in ('UTC_bar_start', _DAILY_SEMANTICS, _INTRADAY_SEMANTICS)

    def available(self, instrument: str, *, asset_class: str = 'equity',
                  dataset: str | None = None) -> list[CatalogEntry]:
        return [entry for entry in super().available(instrument, asset_class=asset_class, dataset=dataset)
                if entry.timestamp_semantics == 'UTC_bar_start' or asset_class == 'equity']

    def resolve(self, frequency: str, instrument: str, *, asset_class: str = 'equity',
                dataset: str | None = None) -> CatalogEntry:
        return super().resolve(frequency, instrument, asset_class=asset_class, dataset=dataset)


class ASharePanelReader(BarSource):
    _default_asset_class = 'equity'
    catalog_cls = ASharePanelCatalog

    def __init__(self, connection: duckdb.DuckDBPyConnection | None = None, *,
                 duckdb_path: str | Path | None = None,
                 config: Mapping | None = None, legacy_snapshot: bool = False,
                 market_db_profile: MarketDbProfile | None = None) -> None:
        super().__init__(connection, duckdb_path=duckdb_path, config=config)
        self.legacy_snapshot = legacy_snapshot
        self.market_db_profile = market_db_profile
        self.timezone = market_db_profile.timezone if market_db_profile is not None else TIMEZONE
        self.calendar_id = (calendar_key(market_db_profile.calendar_id, market_domain=market_db_profile.market_domain)
                            if market_db_profile is not None else LEGACY_CALENDAR_ID)

    @property
    def provider_kind(self) -> str:
        return 'jq_ashare_local'

    @property
    def supports_panel_fast_path(self) -> bool:
        return True

    @property
    def uses_factor_adjusted_pricing(self) -> bool:
        return True

    def _panel_calendar(self, start, end) -> SessionCalendar:
        if self.market_db_profile is not None:
            start, end = market_db_calendar_bounds(self.market_db_profile, start, end)
        return SessionCalendar(self.calendar_id, start, end)

    def legacy_instrument_metadata(self, instruments: Sequence[str], *, timezone: str | None = None) -> pd.DataFrame:
        profile = self.market_db_profile
        metadata = self._legacy_metadata(list(instruments), timezone or self.timezone, calendar_id=self.calendar_id)
        if profile is not None:
            validate_market_db_provider(profile, 'jq_ashare_local', domain='cn_equity')
            metadata['calendar_id'] = self.calendar_id
            metadata['exchange'] = [
                instrument.rsplit('.', 1)[1] if '.' in instrument else self.calendar_id
                for instrument in instruments
            ]
        return metadata

    @property
    def catalog(self) -> ASharePanelCatalog:
        return ASharePanelCatalog(self.connection, config=self.config)

    def catalog_instruments(self, entry: CatalogEntry) -> list[str]:
        if entry.timestamp_semantics == 'UTC_bar_start':
            return super().catalog_instruments(entry)
        return [row[0] for row in self.connection.execute(
            f'SELECT DISTINCT stock_code FROM {identifier(entry.table_name)}').fetchall()]

    def catalog_metadata(self, instrument: str, frequency: str, *,
                         entry: CatalogEntry | None = None) -> pd.DataFrame:
        if entry is not None and entry.timestamp_semantics != 'UTC_bar_start':
            return self.legacy_instrument_metadata([instrument])
        if table_exists(self.connection, 'instrument_metadata') and self.connection.execute(
                'SELECT EXISTS(SELECT 1 FROM instrument_metadata WHERE instrument_id=?)',
                [instrument]).fetchone()[0]:
            return self.get_instrument_metadata([instrument])
        entry = self.catalog.resolve(frequency, instrument)
        if entry.timestamp_semantics == 'UTC_bar_start':
            raise ValueError(f'Missing instrument metadata: {instrument}')
        return self.legacy_instrument_metadata([instrument])

    def read_catalog_bars(self, entry: CatalogEntry, instrument: str, *, start_utc=None,
                          end_utc=None, calendar: SessionCalendar | None = None) -> pd.DataFrame:
        if entry.timestamp_semantics != _DAILY_SEMANTICS:
            return super().read_catalog_bars(entry, instrument, start_utc=start_utc, end_utc=end_utc,
                                             calendar=calendar)
        # Builders consume session-open labels for daily bars.
        local_bounds = [(bound.tz_convert(self.timezone).normalize().tz_convert('UTC')
                         if bound is not None else None) for bound in (start_utc, end_utc)]
        bars = self.read_legacy_price_table(entry.table_name, [instrument], start_utc=local_bounds[0],
                                            end_utc=local_bounds[1], frequency='1d')
        if bars.empty:
            return bars
        days = bars.timestamp_utc.dt.tz_convert(self.timezone).dt.tz_localize(None).dt.normalize()
        if calendar is None:
            calendar = self._panel_calendar(days.min(), days.max())
        return self._daily_bars_on_calendar(bars, days, calendar, instrument)

    def audit_catalog_bars(self, entry: CatalogEntry, instrument: str, metadata: dict,
                           start: str | None, end: str | None
                           ) -> tuple[pd.DataFrame, SessionCalendar] | None:
        if entry.timestamp_semantics != _DAILY_SEMANTICS:
            return super().audit_catalog_bars(entry, instrument, metadata, start, end)
        bars = self.read_legacy_price_table(entry.table_name, [instrument], frequency='1d')
        if bars.empty:
            return None
        days = bars.timestamp_utc.dt.tz_convert(self.timezone).dt.tz_localize(None).dt.normalize()
        calendar = self._panel_calendar(start or days.min(), end or days.max())
        # An audit only validates source labels within its declared session range.
        selected = days.between(calendar.start, calendar.end)
        return self._daily_bars_on_calendar(bars.loc[selected], days.loc[selected], calendar, instrument), calendar

    @staticmethod
    def _daily_bars_on_calendar(bars: pd.DataFrame, days: pd.Series, calendar: SessionCalendar,
                                instrument: str) -> pd.DataFrame:
        invalid = days.loc[~days.isin(calendar.sessions())]
        if not invalid.empty:
            raise ValueError(f'Cannot audit daily bars on non-trading dates for {instrument}: '
                             f'{sorted(invalid.dt.strftime("%Y-%m-%d").unique())}')
        starts = {day: calendar.session_on(day).segments[0][0] for day in days.unique()}
        return bars.assign(timestamp_utc=pd.to_datetime(days.map(starts), utc=True))

    def _resolve_entry(self, catalog: BarCatalog, frequency: str, instrument: str,
                       asset_class: str) -> CatalogEntry:
        try:
            entry = super()._resolve_entry(catalog, frequency, instrument, asset_class)
        except MissingBarDataError:
            entry = None
        if (self.legacy_snapshot and (entry is None or entry.kind != 'derived')
                and table_exists(self.connection, 'market_bars')
                and self.connection.execute('SELECT EXISTS(SELECT 1 FROM market_bars '
                    'WHERE instrument_id=? AND frequency=?)', [instrument, frequency]).fetchone()[0]):
            return (CatalogEntry(frequency, 'market_bars', dataset=asset_class, instrument_id=instrument)
                    if entry is None else replace(entry, table_name='market_bars',
                                                 timestamp_semantics='UTC_bar_start'))
        if entry is None:
            raise self._missing(frequency, instrument, catalog, asset_class, 'no catalog entry')
        return entry

    def _read_entry(self, entry: CatalogEntry, instrument: str, start, end, view: str,
                    catalog: BarCatalog, asset_class: str, *, require_coverage: bool = True
                    ) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
        if entry.timestamp_semantics == 'UTC_bar_start':
            return super()._read_entry(entry, instrument, start, end, view, catalog, asset_class,
                                       require_coverage=entry.table_name != 'market_bars')
        bounds = self.connection.execute(f'SELECT min(date), max(date) FROM {identifier(entry.table_name)} '
                                         'WHERE stock_code=?', [instrument]).fetchone()
        if bounds[0] is None and not entry.coverage_start:
            raise self._missing(entry.frequency, instrument, catalog, asset_class, 'no instrument coverage')
        shift = Frequency.parse(entry.frequency).duration if entry.timestamp_semantics == _INTRADAY_SEMANTICS else pd.Timedelta(0)
        if (entry.timestamp_semantics == _INTRADAY_SEMANTICS and entry.quality_status == 'scanned'
                and table_exists(self.connection, 'bar_quality')):
            cstart, cend = self._quality_bounds(entry.frequency, instrument)
        else:
            cstart, cend = [pd.Timestamp(value).tz_localize(TIMEZONE).tz_convert('UTC') - shift for value in bounds]
        lower, upper = _utc_bound(start, False, TIMEZONE), _utc_bound(end, True, TIMEZONE)
        lower = cstart if lower is None else lower
        upper = cend if upper is None else upper
        if lower > upper:
            raise ValueError('start must not follow end')
        outside_start, outside_end = lower < cstart, upper > cend
        if start is not None and pd.Timestamp(start).tzinfo is None:
            outside_start = pd.Timestamp(start).date() < cstart.tz_convert(TIMEZONE).date()
        if end is not None and pd.Timestamp(end).tzinfo is None:
            outside_end = pd.Timestamp(end).date() > cend.tz_convert(TIMEZONE).date()
        if outside_start or outside_end:
            raise self._missing(entry.frequency, instrument, catalog, asset_class, 'insufficient coverage')
        return self.read_bars([instrument], entry.frequency, start_utc=lower, end_utc=upper,
                              source_table=entry.table_name, view=view), lower, upper

    def read_bars(self, instrument_ids: Sequence[str], frequency: str, *, start_utc=None, end_utc=None,
                  view: str = 'ETH', calendar=None, source_table: str = 'market_bars',
                  legacy_tz: str | None = None,
                  legacy_timestamp_anchor: str = LEGACY_5M_TIMESTAMP_ANCHOR,
                  data_version: str = 'legacy_unversioned') -> pd.DataFrame:
        parsed = Frequency.parse(frequency)
        if source_table == 'market_bars' or (parsed.is_valid and source_table == parsed.table_name):
            return super().read_bars(instrument_ids, frequency, start_utc=start_utc, end_utc=end_utc,
                                     view=view, calendar=calendar, source_table=source_table)
        expected = {'price_data_5m': '5min', 'price_data_daily': '1d'}
        for key, table in (load_data_access_config().price_tables if self.config is None
                           else self.config.get('price_tables', {})).items():
            expected[table] = Frequency.parse(key).canonical
        if expected.get(source_table) != frequency or frequency not in ('5min', '1d'):
            raise ContractValidationError('A-share source_table and frequency must match 5min or 1d')
        if view not in ('ETH', 'RTH'):
            raise ContractValidationError('view must be ETH or RTH')
        bars = self.read_legacy_price_table(source_table, instrument_ids, start_utc=start_utc,
            end_utc=end_utc, legacy_tz=legacy_tz, legacy_timestamp_anchor=legacy_timestamp_anchor,
            data_version=data_version, frequency=frequency)
        if frequency == '1d':
            return bars
        if calendar is None:
            calendar = calendars_for_bars(pd.DataFrame(bars.attrs['instrument_metadata']), bars)
        return self._filter_view(bars, calendar, view)

    @staticmethod
    def _legacy_metadata(ids: list[str], timezone: str, *, calendar_id: str = LEGACY_CALENDAR_ID) -> pd.DataFrame:
        return pd.DataFrame([dict(instrument_id=instrument, asset_class='equity',
                                  exchange=calendar_id,
                                  timezone=timezone, contract_expiry=None,
                                  price_adjustment='split_dividend_factor', point_value=1.0,
                                  rth_reference_calendar=calendar_id) for instrument in ids])

    @staticmethod
    def _drop_unobserved_legacy_bars(raw: pd.DataFrame) -> pd.DataFrame:
        """Drop legacy DuckDB placeholder rows where volume is NA/NaN.

        Legacy A-share price tables store suspended bars/days with NULL/NaN
        volume; Bar contracts represent missing bars by absence so grids render
        them as ``observed=False`` and ``NaN`` rather than failing or zero-filling.
        """
        if raw.empty or 'volume' not in raw.columns:
            return raw
        volume = raw['volume']
        valid_numeric = is_numeric_dtype(volume.dtype) and not is_bool_dtype(volume.dtype)
        if not valid_numeric and not volume.isna().all():
            return raw
        kept = raw.loc[volume.notna()].reset_index(drop=True)
        if kept.empty:
            for col in ('open', 'high', 'low', 'close', 'volume'):
                if col in kept.columns and raw[col].isna().all():
                    kept[col] = kept[col].astype('float64')
        return kept

    def read_legacy_price_table(self, source_table: str, instrument_ids: Sequence[str], *,
                                start_utc=None, end_utc=None,
                                legacy_tz: str | None = None,
                                legacy_timestamp_anchor: str = LEGACY_5M_TIMESTAMP_ANCHOR,
                                data_version: str = 'legacy_unversioned',
                                frequency: str | None = None) -> pd.DataFrame:
        """Query old tables without DDL, migration, adjustment or writes.

        The 5m preset is Asia/Shanghai + bar_end. Override both semantics for
        another legacy source. Daily dates remain day identifiers at midnight.
        Supply a frozen data_version when using legacy results in research.
        """
        if frequency is None:
            frequency = {'price_data_5m': '5min', 'price_data_daily': '1d'}.get(source_table)
        if frequency not in ('5min', '1d'):
            raise ContractValidationError('Unsupported A-share source_table or frequency')
        legacy_tz = self.timezone if legacy_tz is None else legacy_tz
        ids = _instrument_ids(instrument_ids)
        start, end = _bounds(start_utc, end_utc)
        daily = frequency == '1d'
        spec = ExternalBarSourceSpec(
            timestamp_anchor='bar_start' if daily else legacy_timestamp_anchor,
            source_timezone=legacy_tz, volume_mode='interval',
            column_mapping={'date': 'timestamp', 'stock_code': 'instrument_id',
                            **{c: c for c in ('open', 'high', 'low', 'close', 'volume')}})
        placeholders = ','.join('?' for _ in ids)
        # Names are allowlisted; values are bound. Optional legacy fields survive.
        query = f'SELECT * FROM {identifier(source_table)} WHERE stock_code IN ({placeholders})'
        parameters = list(ids)
        shift = pd.Timedelta(0) if spec.timestamp_anchor == 'bar_start' else _duration(frequency)
        for bound, operator in [(start, '>='), (end, '<=')]:
            if bound is not None:
                query += f' AND date {operator} ?'
                parameters.append((bound + shift).tz_convert(legacy_tz).tz_localize(None))
        raw = self._drop_unobserved_legacy_bars(self.connection.execute(query, parameters).fetchdf())
        metadata = self.legacy_instrument_metadata(ids, timezone=legacy_tz)
        bars = adapt_external_bars(raw, spec, metadata=metadata,
                                   frequency=frequency, source=f'legacy_{source_table}',
                                   data_version=data_version)
        bars.attrs['instrument_metadata'] = metadata.to_dict('records')
        if daily:
            bars.attrs['daily_timestamp_semantics'] = 'local_midnight_day_identifier'
        _record_raw_coverage(bars)
        return bars

    @classmethod
    def _source_columns(cls, conn: duckdb.DuckDBPyConnection, table: str,
                        adapter: DuckDBAdapter | None = None,
                        dataset=None) -> set[str]:
        from utils.data_store import table_name

        def parquet_columns() -> set[str]:
            if adapter is None or adapter.parquet_dir is None or dataset is None:
                return set()
            parquet_path = adapter.parquet_dir / dataset.parquet_subdir
            if not parquet_path.is_dir():
                return set()
            return {row[0] for row in conn.execute(
                'DESCRIBE SELECT * FROM read_parquet(?, hive_partitioning=true)',
                [str(parquet_path / '**' / '*.parquet')],
            ).fetchall()}

        try:
            if adapter is not None and not adapter.duckdb_path and adapter.parquet_dir is not None and dataset is not None:
                return parquet_columns()
            return {row[0] for row in conn.execute(f'DESCRIBE {table_name(table)}').fetchall()}
        except duckdb.Error:
            try:
                return parquet_columns()
            except duckdb.Error:
                return set()

    @classmethod
    def read_panel(cls, instruments: Sequence[str], frequency: str | None, start: str,
                   end: str, fields: Sequence[str], *, config: DataAccessConfig,
                   connection: duckdb.DuckDBPyConnection | None = None,
                   adapter: DuckDBAdapter | None = None, date_field: str = 'date',
                   code_field: str = 'stock_code', additional_condition: str = '',
                   market_db_profile: MarketDbProfile | None = None,
                   check_profile: Callable[[duckdb.DuckDBPyConnection], MarketDbProfile] | None = None,
                   optional_fields: Sequence[str] = (),
                   ) -> pd.DataFrame:
        """Catalog entry for legacy panels, retaining their exact SQL/PIT inputs.

        The adapter continues to own Parquet selection, revision caches and SQL.
        UTC Bar conversion is only used for datasets stored as canonical Bars.
        """
        from utils.data_access_config import Dataset
        from utils.data_store import is_duckdb_connection, quote, table_name

        parsed = Frequency.parse(frequency)
        if not parsed.is_valid:
            raise MissingBarDataError(f'Invalid frequency={frequency!r}')
        if adapter is None and not is_duckdb_connection(connection):
            raise TypeError(f'Supply a DuckDB connection or adapter for frequency={frequency!r}')
        if pd.Timestamp(start) > pd.Timestamp(end):
            raise ValueError('start_date must not be after end_date')
        if not isinstance(instruments, (list, tuple)) or any(
                not isinstance(value, str) or not value for value in instruments):
            raise ValueError('instruments must be a list or tuple of nonempty stock codes')
        adapter_panel = (adapter is not None and date_field == 'date'
                         and code_field == 'stock_code' and not additional_condition)
        catalog = ASharePanelCatalog(config=config.as_dict())
        try:
            entry = catalog.resolve(frequency, '*')
        except LookupError:
            entry = None
        dataset = config.dataset(entry.table_name if entry is not None else parsed.table_name)
        if date_field == 'date':
            date_field = dataset.date_column
        if code_field == 'stock_code':
            code_field = dataset.stock_column
        if not isinstance(fields, (list, tuple)):
            raise ValueError('fields must be a list or tuple of column names')
        excluded = {date_field, code_field, 'date', 'stock_code', 'code'}
        selected = Dataset(dataset.table, date_field, code_field).fields(
            list(dict.fromkeys(field for field in fields if field not in excluded)))
        if not instruments:
            frame = pd.DataFrame(columns=['date', 'code', *selected])
            frame['date'] = pd.to_datetime(frame['date'])
            if adapter is not None:
                frame.attrs['_sorted_by_code_date'] = True
            return frame

        conn = adapter._get_connection() if adapter is not None else connection
        if check_profile is not None:
            market_db_profile = check_profile(conn)
        # Parquet declarations describe file datasets, not in-memory SQL tables.
        if adapter is None or adapter.parquet_dir is None:
            catalog = ASharePanelCatalog(conn, config=config.as_dict())
            try:
                entry = catalog.resolve(frequency, '*')
            except LookupError:
                entry = None
        if entry is None or entry.timestamp_semantics == 'UTC_bar_start':
            with cls(conn, config=config.as_dict(), market_db_profile=market_db_profile) as reader:
                bars = reader.read(instruments, frequency, start, end)
            panel = bars.rename(columns={'timestamp_utc': 'date', 'instrument_id': 'code'})
            panel['date'] = panel.date.dt.tz_convert(TIMEZONE).dt.tz_localize(None)
            final_selected = list(selected)
            for opt in optional_fields:
                if opt in panel.columns and opt not in final_selected and opt not in excluded:
                    final_selected.append(opt)
            return panel[['date', 'code', *final_selected]].sort_values(
                ['code', 'date'], kind='mergesort', ignore_index=True)
        dataset = config.dataset(entry.table_name)
        extra_optional = []
        filter_na_volume = parsed.kind == 'intraday'
        available_cols = (
            cls._source_columns(conn, dataset.table, adapter=adapter if adapter_panel else None, dataset=dataset)
            if (optional_fields or filter_na_volume) else set()
        )
        if optional_fields:
            for opt in optional_fields:
                if opt in available_cols and opt not in selected and opt not in excluded:
                    selected = (*selected, opt)
                    extra_optional.append(opt)
        filter_na_volume = filter_na_volume and 'volume' in available_cols
        added_volume = filter_na_volume and 'volume' not in selected
        if adapter_panel:
            query_fields = [*fields, *extra_optional] if extra_optional else list(fields)
            if added_volume and 'volume' not in query_fields:
                query_fields.append('volume')
            frame = adapter._fetch_panel(dataset, instruments, start, end, query_fields)
        else:
            sql_selected = (*selected, 'volume') if added_volume else selected
            columns = [f'{quote(date_field)} AS date', f'{quote(code_field)} AS code',
                       *[quote(field) for field in sql_selected]]
            placeholders = ', '.join('?' for _ in instruments)
            sql = f"""SELECT {', '.join(columns)} FROM {table_name(dataset.table)}
                WHERE CAST({quote(date_field)} AS TIMESTAMP) >= ?
                  AND CAST({quote(date_field)} AS TIMESTAMP) < ?
                  AND {quote(code_field)} IN ({placeholders})
                  {additional_condition}
                ORDER BY {quote(code_field)}, {quote(date_field)}"""
            frame = conn.execute(sql, [pd.Timestamp(start).to_pydatetime(),
                (pd.Timestamp(end) + pd.Timedelta(days=1)).to_pydatetime(), *instruments]).fetchdf()
            frame['date'] = pd.to_datetime(frame['date'])
        if filter_na_volume:
            saved_attrs = dict(frame.attrs)
            if not frame.empty:
                frame = cls._drop_unobserved_legacy_bars(frame)
            if added_volume and 'volume' in frame.columns:
                frame = frame.drop(columns='volume')
            frame.attrs = saved_attrs
        # Preserve panel attrs, dtypes, ordering and timestamps for old cache keys.
        persisted = (ASharePanelCatalog(conn, config=config.as_dict())
                     if table_exists(conn, entry.table_name) else catalog)
        warn_quality(conn, parsed.canonical, [(instrument,
            persisted.resolve(frequency, instrument),
            pd.Timestamp(start, tz=TIMEZONE).tz_convert('UTC'),
            (pd.Timestamp(end, tz=TIMEZONE) + pd.Timedelta(days=1)).tz_convert('UTC'))
            for instrument in instruments])
        return frame
