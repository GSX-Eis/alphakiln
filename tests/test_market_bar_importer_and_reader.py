"""Synthetic, isolated minute data integration; never opens the real data store."""
from dataclasses import replace

import duckdb

from market_db_samples import declare_equity_bars, declare_futures_bars
import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.time_series.contracts import (
    ContractValidationError, invalid_price_mask, validate_bar_frame,
)
from backtest_and_analysis.time_series.csv_reader import BarAvailability
from backtest_and_analysis.time_series.labels import BarReturnLabeler
from slots.jq_ashare_local.panel import ASharePanelReader
from data_pipeline.loaders.market_bar_importer import (
    CONVERSION_MARKER, ExternalBarSourceSpec, adapt_external_bars,
    import_market_bars, validate_instrument_metadata,
)
from utils.data_revision import connection_revision
from utils.bars.source import MarketBarReader, read_market_bars
from utils.session_calendar import SessionCalendar


def metadata(instrument='NQZ26.CME', **overrides):
    future = instrument.startswith('NQ')
    row = dict(instrument_id=instrument, asset_class='futures' if future else 'equity',
               exchange='CME' if future else 'XSHG',
               timezone='America/Chicago' if future else 'Asia/Shanghai',
               contract_expiry='2026-12' if future else None, price_adjustment='none',
               point_value=20.0 if future else 1.0,
               calendar_id='CME Globex Equity' if future else 'XSHG',
               rth_reference_calendar='NYSE' if future else 'XSHG')
    return pd.DataFrame([{**row, **overrides}])


def bars(instrument='NQZ26.CME', times=('2026-12-01 14:30Z',), frequency='1min', **extra):
    return pd.DataFrame(dict(instrument_id=instrument, timestamp_utc=pd.to_datetime(list(times), utc=True),
                             frequency=frequency, open=100., high=102., low=99., close=101.,
                             volume=10., source='synthetic', data_version='v1', **extra))


def external(times=('2026-12-01 09:31', '2026-12-01 09:32'), volumes=(10., 25.)):
    return pd.DataFrame(dict(Date_Time=list(times), Open=100., High=102., Low=99., Close=101.,
                             TotalVolume=list(volumes)))


def spec(**overrides):
    return ExternalBarSourceSpec(**{**dict(
        timestamp_anchor='bar_end', source_timezone='America/New_York', volume_mode='interval',
        column_mapping={'Date_Time': 'timestamp', 'Open': 'open', 'High': 'high',
                        'Low': 'low', 'Close': 'close', 'TotalVolume': 'volume'}), **overrides})


def adapt(data, source_spec=None, **kwargs):
    return adapt_external_bars(data, source_spec or spec(), metadata=metadata(), frequency='1min',
                               source='IQFeed', data_version='test-v1', instrument_id='NQZ26.CME', **kwargs)


@pytest.fixture
def conn(tmp_path):
    with duckdb.connect(str(tmp_path / 'isolated.duckdb')) as connection:
        declare_futures_bars(connection, 'CME')
        yield connection


def test_atomic_import_schema_revision_and_multimarket_frequencies(conn):
    stocks = ('600001.XSHG', '600002.XSHG')
    markets = [
        (conn, ('NQZ26.CME',), ('2026-09-30 13:30Z', '2026-09-30 13:35Z')),
    ]
    with duckdb.connect() as equity:
        declare_equity_bars(equity)
        markets.append((equity, stocks, ('2026-09-30 01:30Z', '2026-09-30 01:35Z')))
        for connection, ids, times in markets:
            meta = pd.concat([metadata(instrument) for instrument in ids], ignore_index=True)
            frames = [bars(instrument, times, frequency) for instrument in ids for frequency in ('1min', '5min')]
            before = connection_revision(connection)
            assert import_market_bars(connection, pd.concat(frames, ignore_index=True), meta) == 4 * len(ids)
            assert connection_revision(connection) != before
            assert connection.execute('SELECT count(*) FROM instrument_metadata').fetchone()[0] == len(ids)
            reader = MarketBarReader(connection)
            for frequency in ('1min', '5min'):
                result = reader.read_bars(ids, frequency)
                assert len(result) == 2 * len(ids)
                assert str(result.timestamp_utc.dtype) == 'datetime64[ns, UTC]'
                assert set(result.frequency) == {frequency}
                assert set(reader.get_calendars(result)) == set(ids)
                factors = result[['instrument_id', 'timestamp_utc']].drop_duplicates().assign(factor_value=1.)
                labels = BarReturnLabeler(reader.get_calendars(result), horizons=[1]).label(result, factors)
                assert len(labels) == len(result)
                snapshots = reader.build_availability(result)
                if len(ids) == 1:
                    snapshots = {ids[0]: snapshots}
                for row in result.itertuples():
                    assert snapshots[row.instrument_id].status(row.instrument_id, row.timestamp_utc, frequency) == 'observed'
    revision = connection_revision(conn)
    import_market_bars(conn, bars(times=['2026-12-01 14:31Z']), metadata())
    assert connection_revision(conn) != revision


def test_transaction_failure_rolls_back_metadata_bars_schema_and_revision(conn, monkeypatch):
    # Fail during commit after both data inserts, including first-time DDL.
    import data_pipeline.loaders._transactions as transactions
    original = transactions.advance_revision
    def fail(connection):
        original(connection)
        raise RuntimeError('synthetic revision failure')
    before = connection_revision(conn)
    with monkeypatch.context() as patch:
        patch.setattr(transactions, 'advance_revision', fail)
        with pytest.raises(RuntimeError, match='revision failure'):
            import_market_bars(conn, bars(), metadata())
    assert conn.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name IN "
                        "('market_bars', 'instrument_metadata')").fetchone()[0] == 0
    assert connection_revision(conn) == before
    import_market_bars(conn, bars(), metadata())
    revision = connection_revision(conn)
    incoming = pd.concat([bars(), bars('NQH27.CME', ['2026-12-01 14:30Z'])], ignore_index=True)
    with pytest.raises(duckdb.ConstraintException):
        import_market_bars(conn, incoming, pd.concat([metadata(), metadata('NQH27.CME')]))
    assert conn.execute('SELECT count(*) FROM market_bars').fetchone()[0] == 1
    assert conn.execute('SELECT count(*) FROM instrument_metadata').fetchone()[0] == 1
    assert connection_revision(conn) == revision


def test_import_preserves_invalid_price_evidence(conn):
    frame = bars(times=['2026-12-01 14:30Z', '2026-12-01 14:31Z'])
    frame.loc[0, 'open'] = np.nan
    frame.loc[1, 'close'] = -1.
    import_market_bars(conn, frame, metadata())
    result = MarketBarReader(conn).read_bars(['NQZ26.CME'], '1min')
    assert len(result) == 2
    assert invalid_price_mask(result).tolist() == [True, True]
    assert conn.execute('SELECT count(*) FROM market_bars WHERE open IS NULL').fetchone()[0] == 0


def test_optional_null_factor_and_money_are_accepted(conn):
    frame = bars(factor=None, money=None)
    assert import_market_bars(conn, frame, metadata()) == 1
    result = MarketBarReader(conn).read_bars(['NQZ26.CME'], '1min')
    assert result.factor.isna().all() and result.money.isna().all()


@pytest.mark.parametrize('change', ['duplicate', 'naive', 'non_utc', 'futures_factor', 'conflict'])
def test_invalid_import_leaves_existing_data_and_revision_unchanged(conn, change):
    import_market_bars(conn, bars(), metadata())
    revision = connection_revision(conn)
    frame = bars(times=['2026-12-01 14:31Z'])
    meta = metadata()
    if change == 'duplicate':
        frame = pd.concat([frame, frame])
    elif change == 'naive':
        frame['timestamp_utc'] = frame.timestamp_utc.dt.tz_localize(None)
    elif change == 'non_utc':
        frame['timestamp_utc'] = frame.timestamp_utc.dt.tz_convert('America/New_York')
    elif change == 'futures_factor':
        frame['factor'] = 2.
    else:
        meta['point_value'] = 50.
    with pytest.raises(ContractValidationError):
        import_market_bars(conn, frame, meta)
    assert conn.execute('SELECT count(*) FROM market_bars').fetchone()[0] == 1
    assert connection_revision(conn) == revision


@pytest.mark.parametrize('override', [dict(contract_expiry=None), dict(contract_expiry='CONT'),
    dict(contract_expiry='2026-13'), dict(instrument_id='NQ_CONT'), dict(instrument_id='NQ_MAIN'),
    dict(instrument_id='NQ888'), dict(instrument_id='NQ000'), dict(price_adjustment='adjusted'),
    dict(point_value=0), dict(point_value=-1), dict(point_value=np.inf), dict(point_value=True),
    dict(point_value='20'), dict(timezone='bad/timezone'), dict(rth_reference_calendar='unknown'),
    dict(exchange='unknown', calendar_id=None), dict(asset_class=None), dict(contract_expiry=202612)])
def test_invalid_metadata_rejected(override):
    with pytest.raises(ContractValidationError):
        validate_instrument_metadata(metadata(**override))


@pytest.mark.parametrize('column', ['instrument_id', 'asset_class', 'exchange', 'timezone',
                                   'price_adjustment', 'rth_reference_calendar'])
def test_required_metadata_and_equity_point_value_default(column):
    with pytest.raises(ContractValidationError):
        validate_instrument_metadata(metadata().drop(columns=column))
    equity = validate_instrument_metadata(metadata('000001.XSHE').drop(columns=['point_value']))
    assert equity.point_value.iloc[0] == 1.


@pytest.mark.parametrize('field', ['timestamp_anchor', 'source_timezone', 'volume_mode', 'column_mapping'])
def test_missing_external_semantics_rejected(field):
    with pytest.raises(ContractValidationError, match=field):
        spec(**{field: None})


def test_iqfeed_timezone_end_anchor_start_anchor_csv_and_no_repeat(tmp_path):
    data = external()
    original = data.copy(deep=True)
    result = adapt(data)
    assert result.timestamp_utc.tolist() == list(pd.to_datetime(['2026-12-01 14:30Z', '2026-12-01 14:31Z']))
    assert result.volume.tolist() == [10., 25.]
    assert result.attrs['timestamp_anchor'] == 'bar_start'
    pd.testing.assert_frame_equal(data, original)
    with pytest.raises(ContractValidationError, match='already converted'):
        adapt(result)
    marked = data.copy()
    marked.attrs[CONVERSION_MARKER] = True
    with pytest.raises(ContractValidationError, match='already converted'):
        adapt(marked)
    with pytest.raises(ContractValidationError, match='already converted'):
        replace(spec(), conversion_applied=True)
    path = tmp_path / 'iqfeed.csv'
    data.to_csv(path, index=False)
    pd.testing.assert_frame_equal(adapt(path), result)
    utc = external(['2026-12-01 14:30Z', '2026-12-01 14:31+00:00'])
    converted = adapt(utc, spec(timestamp_anchor='bar_start', source_timezone='UTC'))
    assert converted.timestamp_utc.tolist() == result.timestamp_utc.tolist()


@pytest.mark.parametrize('timezone,timestamp', [
    ('UTC', '2026-12-01 14:30'), ('UTC', '2026-12-01 09:30-05:00'),
    ('America/New_York', '2026-12-01 09:30+00:00'),
    ('America/New_York', '2026-03-08 02:30'),
    ('America/New_York', '2026-11-01 01:30'), ('America/New_York', None)])
def test_incompatible_naive_dst_or_missing_timestamp_rejected(timezone, timestamp):
    with pytest.raises(ContractValidationError, match='timestamp'):
        adapt(external([timestamp], [1.]), spec(source_timezone=timezone))


def test_aware_offsets_follow_dst():
    result = adapt(external(['2026-07-07 09:31-04:00', '2026-12-01 09:31-05:00']))
    assert result.timestamp_utc.tolist() == list(pd.to_datetime(['2026-07-07 13:30Z', '2026-12-01 14:30Z']))


def test_csv_mapping_preserves_leading_zero_instrument_ids(tmp_path):
    path = tmp_path / 'equity.csv'
    external(['2026-09-30 09:31'], [10.]).assign(Symbol='000001').to_csv(path, index=False)
    mapped = spec(source_timezone='Asia/Shanghai', column_mapping={**spec().column_mapping,
                                                                 'Symbol': 'instrument_id'})
    result = adapt_external_bars(path, mapped, metadata=metadata('000001'), frequency='1min',
                                 source='external', data_version='v1')
    assert result.instrument_id.tolist() == ['000001']


@pytest.mark.parametrize('mapping', [
    {'Date_Time': 'timestamp'},
    {'Date_Time': 'timestamp', 'Open': 'open', 'High': 'high', 'Low': 'low',
     'Close': 'close', 'TotalVolume': 'volume', 'Missing': 'money'},
    {'Date_Time': 'timestamp', 'Open': 'open', 'High': 'high', 'Low': 'low',
     'Close': 'close', 'TotalVolume': 'volume', 'other': 'close'}])
def test_incomplete_or_duplicate_column_mapping_rejected(mapping):
    with pytest.raises(ContractValidationError, match='column_mapping'):
        adapt(external().assign(other=1.), spec(column_mapping=mapping))


def test_cumulative_volume_resets_by_calendar_session_and_instrument():
    times = ['2026-11-30 18:01', '2026-11-30 18:02', '2026-12-01 09:31',
             '2026-12-01 18:01', '2026-12-01 18:02']
    # A long missing interval within the first session cannot be called one minute volume.
    with pytest.raises(ContractValidationError, match='missing bars'):
        adapt(external(times, [10., 15., 25., 3., 7.]), spec(volume_mode='cumulative_session'))
    data = external([times[i] for i in (0, 1, 3, 4)], [10., 15., 3., 7.])
    result = adapt(data.iloc[::-1], spec(volume_mode='cumulative_session'))
    assert result.volume.tolist() == [10., 5., 3., 4.]
    data['Symbol'] = 'NQZ26.CME'
    other = data.assign(Symbol='NQH27', TotalVolume=[100., 150., 30., 70.])
    mapped = spec(volume_mode='cumulative_session', column_mapping={**spec().column_mapping,
                                                                   'Symbol': 'instrument_id'})
    result = adapt_external_bars(pd.concat([data, other]), mapped,
        metadata=pd.concat([metadata(), metadata('NQH27', contract_expiry='2027-03')]),
        frequency='1min', source='IQFeed', data_version='test')
    assert result.groupby('instrument_id').volume.apply(list).to_dict() == {
        'NQZ26.CME': [10., 5., 3., 4.], 'NQH27': [100., 50., 30., 40.]}


@pytest.mark.parametrize('volumes', [(10., 9.), (10., np.nan), (10., np.inf), (10., -1.)])
def test_bad_cumulative_volume_rejected(volumes):
    with pytest.raises(ContractValidationError, match='volume'):
        adapt(external(volumes=volumes), spec(volume_mode='cumulative_session'))


def test_rth_raw_coverage_labels_availability_and_bounds(conn):
    times = ['2026-11-30 23:00Z', '2026-12-01 14:30Z', '2026-12-01 20:58Z',
             '2026-12-01 20:59Z', '2026-12-01 21:59Z', '2026-12-01 23:00Z',
             '2026-12-02 14:30Z']
    import_market_bars(conn, bars(times=times), metadata())
    reader = MarketBarReader(conn)
    eth = reader.read_bars(['NQZ26.CME'], '1min')
    rth = reader.read_bars(['NQZ26.CME'], '1min', view='RTH')
    assert len(eth) == 7 and len(rth) == 4
    assert rth.attrs['raw_coverage_by_key'] == eth.attrs['raw_coverage_by_key']
    assert rth.attrs['raw_coverage_end_utc'] == pd.Timestamp(times[-1])
    assert rth.attrs['raw_coverage_start_utc'] == pd.Timestamp(times[0])
    calendars = reader.get_calendars(rth)
    labels = BarReturnLabeler(calendars, view='RTH', horizons=[1]).label(rth.assign(factor_value=1.))
    reasons = labels.set_index('signal_timestamp').exclusion_reason.to_dict()
    assert reasons[pd.Timestamp('2026-12-01 20:59Z')] == 'session_boundary'
    assert reasons[pd.Timestamp('2026-12-02 14:30Z')] == 'insufficient_history'
    availability = reader.build_availability(rth, view='RTH')
    assert isinstance(availability, BarAvailability)
    assert availability.status('NQZ26.CME', pd.Timestamp('2026-12-01 21:00Z'), '1min') == 'market_closed'
    assert availability.status('NQZ26.CME', pd.Timestamp('2026-12-01 14:31Z'), '1min') == 'missing_bar'
    bounded = reader.read_bars(['NQZ26.CME'], '1min', start_utc='2026-12-01 14:30Z', end_utc='2026-12-01 21:59Z')
    assert len(bounded) == 4
    empty = reader.read_bars(['NQZ26.CME'], '5min')
    assert empty.empty
    assert empty.attrs['raw_coverage_by_key'] == {}
    with pytest.raises(ContractValidationError, match='UTC'):
        reader.read_bars(['NQZ26.CME'], '1min', start_utc='2026-12-01')
    with pytest.raises(ContractValidationError, match='calendar'):
        wrong = SessionCalendar('NYSE', '2026-11-29', '2026-12-10')
        BarReturnLabeler(wrong, view='RTH', horizons=[1]).label(rth.assign(factor_value=1.))


def test_reader_file_is_read_only_and_borrowed_connection_survives(tmp_path):
    path = tmp_path / 'isolated.duckdb'
    with duckdb.connect(str(path)) as writer:
        declare_futures_bars(writer, 'CME')
        import_market_bars(writer, bars(), metadata())
        with MarketBarReader(writer) as reader:
            assert len(reader.read_bars(['NQZ26.CME'], '1min')) == 1
        assert writer.execute('SELECT 1').fetchone()[0] == 1
    result = read_market_bars(['NQZ26.CME'], '1min', duckdb_path=path)
    assert len(result) == 1
    with MarketBarReader(duckdb_path=path) as reader:
        with pytest.raises(duckdb.InvalidInputException, match='read-only'):
            reader.connection.execute('CREATE TABLE forbidden (x INT)')
    with pytest.raises(ValueError, match='exactly one'):
        MarketBarReader()


def test_legacy_5m_and_daily_read_only_schema_data_revision_unchanged(conn):
    for table, date_type, clock in [('price_data_5m', 'TIMESTAMP', '2026-09-30 09:35:00'),
                                   ('price_data_daily', 'DATE', '2026-09-30')]:
        conn.execute(f'''CREATE TABLE {table} (stock_code VARCHAR, date {date_type},
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE)''')
        conn.execute(f'INSERT INTO {table} VALUES (?, ?, 100, 102, 99, 101, 10, 1000, 2)',
                     ['600001.XSHG', clock])
    before_tables = conn.execute('SHOW TABLES').fetchall()
    before_schema = {table: conn.execute(f'DESCRIBE {table}').fetchall() for table, in before_tables}
    before_data = {table: conn.execute(f'SELECT * FROM {table}').fetchall() for table, in before_tables}
    revision = connection_revision(conn)
    reader = ASharePanelReader(conn)
    minute = reader.read_bars(['600001.XSHG'], '5min', source_table='price_data_5m')
    assert reader.build_availability(minute).status(
        '600001.XSHG', pd.Timestamp('2026-09-30 01:30Z'), '5min') == 'observed'
    daily = reader.read_bars(['600001.XSHG'], '1d', source_table='price_data_daily')
    assert minute.timestamp_utc.iloc[0] == pd.Timestamp('2026-09-30 01:30Z')
    assert daily.timestamp_utc.iloc[0] == pd.Timestamp('2026-09-29 16:00Z')
    assert daily.attrs['daily_timestamp_semantics'] == 'local_midnight_day_identifier'
    for table, frame in [('price_data_5m', minute), ('price_data_daily', daily)]:
        assert len(validate_bar_frame(frame)) == 1
        assert frame.money.iloc[0] == 1000 and frame.factor.iloc[0] == 2
        assert frame.source.iloc[0] == f'legacy_{table}'
        assert conn.execute(f'DESCRIBE {table}').fetchall() == before_schema[table]
        assert conn.execute(f'SELECT * FROM {table}').fetchall() == before_data[table]
    shifted = reader.read_legacy_price_table('price_data_5m', ['600001.XSHG'],
        legacy_timestamp_anchor='bar_start', start_utc='2026-09-30 01:35Z', end_utc='2026-09-30 01:35Z')
    assert shifted.timestamp_utc.iloc[0] == pd.Timestamp('2026-09-30 01:35Z')
    assert reader.read_legacy_price_table('price_data_daily', ['missing']).empty
    assert conn.execute('SHOW TABLES').fetchall() == before_tables
    assert connection_revision(conn) == revision


_RETIRED_BAR_FACTOR_SHIMS = (
    'utils.bar_catalog', 'utils.bar_quality', 'utils.bar_builder',
    'utils.futures_roll', 'utils.continuous_bars', 'utils.market_factor_store',
    'backtest_and_analysis.bar_evaluation_store',
)


def _matches_retired_shim(target: str) -> bool:
    return any(target == shim or target.startswith(f'{shim}.') for shim in _RETIRED_BAR_FACTOR_SHIMS)


def _retired_shim_imports(tree) -> list[tuple[int, str]]:
    import ast

    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches_retired_shim(alias.name):
                    found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if _matches_retired_shim(node.module):
                found.append((node.lineno, node.module))
            else:
                for alias in node.names:
                    candidate = f'{node.module}.{alias.name}'
                    if _matches_retired_shim(candidate):
                        found.append((node.lineno, candidate))
    return sorted(found)


@pytest.mark.parametrize('source, expected', [
    ('import utils.bar_catalog', [(1, 'utils.bar_catalog')]),
    ('from utils.bar_catalog import BarCatalog', [(1, 'utils.bar_catalog')]),
    ('from utils import bar_catalog as catalog', [(1, 'utils.bar_catalog')]),
    ('from utils.bars import catalog', []),
])
def test_retired_shim_scanner_detects_import_forms(source, expected):
    import ast

    assert _retired_shim_imports(ast.parse(source)) == expected


def test_market_bar_importer_zero_retired_shim_imports_and_reexport_identity():
    import ast
    from pathlib import Path
    import utils.bars as bars_pkg
    from data_pipeline.loaders import market_bar_importer as legacy_mod
    from utils.bars import external_adapter as canonical_mod

    for name in ('CONVERSION_MARKER', 'ExternalBarSourceSpec', '_external_timestamps', 'adapt_external_bars'):
        assert getattr(legacy_mod, name) is getattr(canonical_mod, name)
    for name in ('CONVERSION_MARKER', 'ExternalBarSourceSpec', 'adapt_external_bars'):
        assert getattr(bars_pkg, name) is getattr(canonical_mod, name)

    importer_path = Path(__file__).resolve().parents[1] / 'data_pipeline/loaders/market_bar_importer.py'
    tree = ast.parse(importer_path.read_text(encoding='utf-8'), filename=str(importer_path))
    assert _retired_shim_imports(tree) == []


def test_external_adapter_i1_prefix_invariance():
    from utils.bars.external_adapter import CONVERSION_MARKER, _external_timestamps, adapt_external_bars
    from utils.time_axis import BarSchedule

    cal = SessionCalendar('CME Globex Equity', '2026-11-30', '2026-12-02', rth_reference_calendar='NYSE')
    sched = BarSchedule(cal, '1min')
    times = [f'2026-12-01 09:{31 + idx:02d}' for idx in range(10)]
    full = external(times=times, volumes=[10. * (idx + 1) for idx in range(10)])
    full.attrs['raw_source'] = 'synthetic_iqfeed'
    truncated = full.iloc[:5].copy(deep=True)
    truncated.attrs['raw_source'] = 'synthetic_iqfeed'
    perturbed = full.copy(deep=True)
    perturbed.attrs['raw_source'] = 'synthetic_iqfeed'
    perturbed.iloc[5:, perturbed.columns.get_loc('Close')] = 1e6
    perturbed.iloc[5:, perturbed.columns.get_loc('High')] = 1e6
    perturbed.iloc[5:, perturbed.columns.get_loc('TotalVolume')] = 1e9

    cutoff = _external_timestamps(pd.Series([times[4]]), 'America/New_York')[0]
    cum_spec = spec(volume_mode='cumulative_session')
    out_trunc = adapt_external_bars(truncated, cum_spec, metadata=metadata(), calendar=cal,
                                    frequency='1min', source='IQFeed', data_version='v1',
                                    instrument_id='NQZ26.CME', schedule=sched)
    out_pert = adapt_external_bars(perturbed, cum_spec, metadata=metadata(), calendar=cal,
                                   frequency='1min', source='IQFeed', data_version='v1',
                                   instrument_id='NQZ26.CME', schedule=sched, through_utc=cutoff)
    out_pert_no_cutoff = adapt_external_bars(perturbed, cum_spec, metadata=metadata(), calendar=cal,
                                             frequency='1min', source='IQFeed', data_version='v1',
                                             instrument_id='NQZ26.CME', schedule=sched)
    pd.testing.assert_frame_equal(out_trunc, out_pert)
    pd.testing.assert_frame_equal(out_trunc, out_pert_no_cutoff.iloc[:5])
    assert out_trunc.attrs[CONVERSION_MARKER] is True
    assert out_pert.attrs[CONVERSION_MARKER] is True
    assert out_pert_no_cutoff.attrs[CONVERSION_MARKER] is True


@pytest.mark.parametrize('tz,valid_ts,closed_ts,expected_utc,instrument,cal_id,rth_id', [
    ('Asia/Shanghai', '2026-12-01 09:31', '2026-12-05 09:31', '2026-12-01 01:30Z',
     '000001.XSHE', 'XSHG', 'XSHG'),
    ('America/New_York', '2026-12-01 09:31', '2026-12-05 09:31', '2026-12-01 14:30Z',
     'NQZ26.CME', 'CME Globex Equity', 'NYSE'),
])
def test_external_adapter_i2_timezone_and_closed_session_calendar_consistency(
    tz, valid_ts, closed_ts, expected_utc, instrument, cal_id, rth_id,
):
    from utils.bars.external_adapter import _external_timestamps, adapt_external_bars
    from utils.time_axis import BarSchedule

    cal = SessionCalendar(cal_id, '2026-11-30', '2026-12-06', rth_reference_calendar=rth_id)
    sched = BarSchedule(cal, '1min')
    meta = metadata(instrument, timezone=tz, calendar_id=cal_id, rth_reference_calendar=rth_id)
    utc_idx = _external_timestamps(pd.Series([valid_ts]), tz)
    assert len(utc_idx) == 1
    out = adapt_external_bars(external([valid_ts], [10.]), spec(source_timezone=tz), metadata=meta,
                              calendar=cal, frequency='1min', source='ext', data_version='v1',
                              instrument_id=instrument, schedule=sched)
    assert out.timestamp_utc.tolist() == [pd.Timestamp(expected_utc)]
    assert out.timestamp_utc.isin(sched.session_slots().start_utc).all()
    with pytest.raises(ContractValidationError, match='open Session|off the Bar schedule grid'):
        adapt_external_bars(external([closed_ts], [10.]), spec(source_timezone=tz), metadata=meta,
                            calendar=cal, frequency='1min', source='ext', data_version='v1',
                            instrument_id=instrument, schedule=sched)


@pytest.mark.parametrize(('instrument_id', 'asset_class', 'contract_expiry', 'calendar_id', 'should_pass'), [
    ('1000BONKUSDT.BINANCE', 'crypto_perp', None, 'UTC_24X7', True),
    ('1000BONKUSDT.BINANCE', 'perpetual', None, 'BINANCE_UTC', True),
    ('1000BONKUSDT.BINANCE', 'crypto', None, 'UTC_24X7', True),
    ('1000BONKUSDT.BINANCE', 'futures', '2026-06-26', 'UTC_24X7', True),
    ('BTC-20260626.BINANCE', 'dated_futures', '2026-06-26', 'UTC_24X7', True),
    ('BTC-20260626.BINANCE', 'dated_futures', None, 'UTC_24X7', False),
    ('BTC-20260626.BINANCE', 'futures', None, 'UTC_24X7', False),
    ('BTC-20260626.BINANCE', 'crypto_futures', None, 'UTC_24X7', False),
    ('rb888.SHFE', 'futures', '2026-06-26', 'SHFE_RB', False),
    ('rb000.SHFE', 'futures', '2026-06-26', 'SHFE_RB', False),
    ('RB888.SHFE', 'futures', '2026-06-26', 'SHFE_RB', False),
    ('RB8888.SHFE', 'futures', '2026-06-26', 'SHFE_RB', False),
    ('RB0000.SHFE', 'futures', '2026-06-26', 'SHFE_RB', False),
], ids=[
    '1000bonk-perp', '1000bonk-perpetual-binance', '1000bonk-spot', '1000bonk-dated-with-expiry',
    'btc-dated-ok', 'btc-dated-no-expiry', 'btc-futures-no-expiry', 'btc-crypto-futures-no-expiry',
    'rb888-lower', 'rb000-lower', 'rb888-upper', 'rb8888-upper', 'rb0000-upper',
])
def test_crypto_and_dated_futures_metadata_validation_nere3166(
    instrument_id, asset_class, contract_expiry, calendar_id, should_pass,
):
    """C4 (I4): Stop 1000BONK false positive, relax perp/spot expiry, keep continuous and dated-futures guards."""
    exchange = instrument_id.rsplit('.', 1)[1]
    tz = 'Asia/Shanghai' if exchange == 'SHFE' else 'UTC'
    rth = 'SHFE_Day' if exchange == 'SHFE' else calendar_id
    frame = pd.DataFrame([dict(
        instrument_id=instrument_id, asset_class=asset_class, exchange=exchange, timezone=tz,
        contract_expiry=contract_expiry, price_adjustment='none', point_value=1.0,
        calendar_id=calendar_id, rth_reference_calendar=rth,
    )])
    if should_pass:
        validated = validate_instrument_metadata(frame)
        assert validated.instrument_id.iloc[0] == instrument_id
    else:
        with pytest.raises(ContractValidationError):
            validate_instrument_metadata(frame)


def test_i4_halted_reentry_metadata_and_bar_continuity_nere3166(tmp_path):
    """C4 (I4): Halted/suspended crypto perpetual re-entry preserves temporal gaps without bridging stale bars."""
    from utils.market_db import MarketDbProfile, init_market_db

    profile = MarketDbProfile(
        schema_version=1, db_id='crypto_perp_i4', market_domain='custom:crypto_perp_i4',
        allowed_slot_providers=('duckdb_table',), asset_classes=('crypto_perp',),
        timezone='UTC', calendar_id='UTC_24X7', calendar_source='builtin',
        calendar_coverage='2026-03-01..2026-03-31', exchanges=('BINANCE',),
        exchange_aliases={}, instrument_id_pattern=r'^[A-Z0-9]+USDT\.BINANCE$',
        currency='USDT', frequencies=('1h',), session_views=('ETH', 'RTH'),
        market_rules={'st_filter': False, 'price_limit': False, 't_plus': 0},
        default_execution_profile='close_to_close', created_at_utc='2026-03-01T00:00:00Z',
    )
    db_path = tmp_path / 'crypto_perp.duckdb'
    init_market_db(db_path, profile)
    meta = pd.DataFrame([dict(
        instrument_id='1000BONKUSDT.BINANCE', asset_class='crypto_perp', exchange='BINANCE',
        timezone='UTC', contract_expiry=None, price_adjustment='none', point_value=1.0,
        calendar_id='UTC_24X7', rth_reference_calendar='UTC_24X7',
    )])
    # Present at 00:00 & 01:00, halted at 02:00 & 03:00, re-enters at 04:00..06:00.
    observed_times = [
        '2026-03-08 00:00Z', '2026-03-08 01:00Z',
        '2026-03-08 04:00Z', '2026-03-08 05:00Z', '2026-03-08 06:00Z',
    ]
    frame = bars('1000BONKUSDT.BINANCE', times=observed_times, frequency='1h')
    with duckdb.connect(str(db_path)) as connection:
        assert import_market_bars(connection, frame, meta, legacy_compatibility=False) == 5
        reader = MarketBarReader(connection)
        loaded = reader.read_bars(['1000BONKUSDT.BINANCE'], '60min', source_table='market_bars_60min')
        avail = reader.build_availability(loaded)
        assert avail.status('1000BONKUSDT.BINANCE', pd.Timestamp('2026-03-08 01:00Z'), '60min') == 'observed'
        assert avail.status('1000BONKUSDT.BINANCE', pd.Timestamp('2026-03-08 02:00Z'), '60min') == 'missing_bar'
        assert avail.status('1000BONKUSDT.BINANCE', pd.Timestamp('2026-03-08 03:00Z'), '60min') == 'missing_bar'
        assert avail.status('1000BONKUSDT.BINANCE', pd.Timestamp('2026-03-08 04:00Z'), '60min') == 'observed'
        # Labeler must NOT bridge across the 2-hour halt for 1-bar or 2-bar forward returns.
        factors = loaded[['instrument_id', 'timestamp_utc']].assign(factor_value=1.0)
        labeled = BarReturnLabeler(reader.get_calendars(loaded), horizons=[1, 2]).label(loaded, factors)
        row_00_h1 = labeled.loc[(labeled.signal_timestamp == pd.Timestamp('2026-03-08 00:00Z')) & (labeled.horizon_bars == 1)].iloc[0]
        row_00_h2 = labeled.loc[(labeled.signal_timestamp == pd.Timestamp('2026-03-08 00:00Z')) & (labeled.horizon_bars == 2)].iloc[0]
        row_01_h1 = labeled.loc[(labeled.signal_timestamp == pd.Timestamp('2026-03-08 01:00Z')) & (labeled.horizon_bars == 1)].iloc[0]
        row_04_h1 = labeled.loc[(labeled.signal_timestamp == pd.Timestamp('2026-03-08 04:00Z')) & (labeled.horizon_bars == 1)].iloc[0]
        assert pd.notna(row_00_h1['return_pct']) and row_00_h1['exclusion_reason'] is None
        assert pd.isna(row_00_h2['return_pct']) and row_00_h2['exclusion_reason'] is not None
        assert pd.isna(row_01_h1['return_pct']) and row_01_h1['exclusion_reason'] is not None
        assert pd.notna(row_04_h1['return_pct']) and row_04_h1['exclusion_reason'] is None
