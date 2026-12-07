"""Daily query bounds and literal values must agree across local sources."""
import duckdb
import pandas as pd
import pytest

from utils.data_store import migrate_table, table_name as quote_table
from utils.duckdb_adapter import DuckDBAdapter


def make_adapter(root, mode, frame, table='panel', date_column='date'):
    root.mkdir(parents=True, exist_ok=True)
    if mode == 'parquet':
        dates = pd.to_datetime(frame[date_column])
        for (year, month), partition in frame.groupby([dates.dt.year, dates.dt.month]):
            folder = root / table / f'year={year}' / f'month={month}'
            folder.mkdir(parents=True, exist_ok=True)
            partition.to_parquet(folder / 'data.parquet', index=False)
        return DuckDBAdapter(parquet_dir=str(root), data_bindings={})
    source = root / 'source.duckdb'
    with duckdb.connect(str(source)) as conn:
        conn.execute(f'CREATE TABLE {quote_table(table)} AS SELECT * FROM frame')
    if mode == 'bound':
        store = root / 'input.duckdb'
        ref = migrate_table(source, store, table, role='input', execute=True)['ref']
        return DuckDBAdapter(data_bindings={'input_db': str(store), 'inputs': {table: ref}})
    return DuckDBAdapter(duckdb_path=str(source), data_bindings={})


@pytest.fixture(params=['duckdb', 'parquet', 'bound'])
def source_factory(tmp_path, request):
    readers = []

    def create(frame, **kwargs):
        reader = make_adapter(tmp_path / str(len(readers)), request.param, frame, **kwargs)
        readers.append(reader)
        return reader

    yield request.param, create
    for reader in readers:
        reader.close()


def sample_frame():
    return pd.DataFrame({
        'date': pd.to_datetime([
            '2025-12-30 23:59:59', '2025-12-31 00:00:00',
            '2025-12-31 14:55:00', '2026-01-01 23:59:59.999999',
            '2026-01-02 00:00:00',
        ], format='mixed'),
        'stock_code': ['A'] * 5,
        'value': list(range(5)),
    })


def test_all_tables_include_full_end_day_and_exclude_next_day(source_factory):
    _, create = source_factory
    reader = create(sample_frame())
    result = reader.fetch_table_data('panel', ['A'], '2025-12-31', '2026-01-01', ['value'])
    assert result.value.tolist() == [1, 2, 3]


@pytest.mark.parametrize('table', ['price_data_5m', 'main.price_data_5m'])
def test_schema_qualified_table_has_same_intraday_bounds(tmp_path, table):
    reader = make_adapter(tmp_path, 'duckdb', sample_frame(), table='price_data_5m')
    try:
        result = reader.fetch_table_data(table, ['A'], '2025-12-31', '2026-01-01', ['value'])
        assert result.value.tolist() == [1, 2, 3]
    finally:
        reader.close()


@pytest.mark.parametrize("storage", ["date", "iso_string", "timestamp_string"])
def test_date_columns_keep_inclusive_daily_bounds(source_factory, storage):
    _, create = source_factory
    frame = sample_frame()
    if storage == 'date':
        frame['date'] = frame.date.dt.date
    elif storage == 'iso_string':
        frame['date'] = frame.date.dt.strftime('%Y-%m-%d')
    else:
        frame['date'] = frame.date.dt.strftime('%Y-%m-%d %H:%M:%S.%f')
    reader = create(frame)
    result = reader.fetch_table_data('panel', ['A'], '2025-12-31', '2026-01-01', ['value'])
    assert result.value.tolist() == [1, 2, 3]


@pytest.mark.parametrize('stock', ["O'X", "A') OR TRUE --"])
def test_stock_values_are_literals_not_sql(source_factory, stock):
    _, create = source_factory
    frame = pd.DataFrame({'date': pd.to_datetime(['2025-12-31'] * 2),
                          'stock_code': [stock, 'OTHER'], 'value': [7, 99]})
    reader = create(frame)
    result = reader.fetch_table_data('panel', [stock], '2025-12-31', '2025-12-31', ['value'])
    assert result.code.tolist() == [stock]
    assert result.value.tolist() == [7]


def test_identifier_quotes_are_escaped(source_factory):
    mode, create = source_factory
    frame = pd.DataFrame({'trade"date': pd.to_datetime(['2025-12-31']),
                          'stock"code': ['A'], 'close"value': [7]})
    reader = create(frame, table='panel"quoted', date_column='trade"date')
    query = reader._query_from_parquet if mode == 'parquet' else reader._query_from_duckdb
    result = query('panel"quoted', ['A'], '2025-12-31', '2025-12-31',
                   ['stock"code', 'close"value', 'trade"date'], 'trade"date', 'stock"code')
    assert result.columns.tolist() == ['trade"date', 'stock"code', 'close"value']
    assert result['close"value'].tolist() == [7]


def test_invalid_field_is_an_error_not_empty_data(source_factory):
    _, create = source_factory
    reader = create(sample_frame())
    with pytest.raises(duckdb.Error):
        reader.fetch_table_data('panel', ['A'], '2025-12-31', '2026-01-01', ['missing'])


def test_invalid_date_is_an_error(source_factory):
    _, create = source_factory
    reader = create(sample_frame())
    with pytest.raises((duckdb.Error, ValueError)):
        reader.fetch_table_data('panel', ['A'], "2025-12-31' OR TRUE --", '2026-01-01', ['value'])


def test_empty_stocks_and_empty_matches_remain_empty(source_factory):
    mode, create = source_factory
    reader = create(sample_frame())
    query = reader._query_from_parquet if mode == 'parquet' else reader._query_from_duckdb
    assert query('panel', [], '2025-12-31', '2026-01-01', ['value']).empty
    result = reader.fetch_table_data('panel', ['ABSENT'], '2025-12-31', '2026-01-01', ['value'])
    assert result.empty
    assert result.columns.tolist() == ['date', 'code', 'value']
    with pytest.raises(ValueError, match='start_date'):
        reader.fetch_table_data('panel', ['A'], '2026-02-01', '2025-12-01', ['value'])


def test_parquet_path_with_apostrophe_is_a_literal(tmp_path):
    reader = make_adapter(tmp_path / "owner's data", 'parquet', sample_frame())
    try:
        result = reader.fetch_table_data('panel', ['A'], '2025-12-31', '2026-01-01', ['value'])
        assert result.value.tolist() == [1, 2, 3]
    finally:
        reader.close()


@pytest.mark.parametrize('failure', ['missing_table', 'missing_field', 'broken_parquet'])
def test_source_errors_do_not_trigger_successful_fallback(tmp_path, failure, monkeypatch):
    frame = sample_frame()
    parquet = make_adapter(tmp_path / 'parquet', 'parquet', frame)
    parquet.close()
    database = tmp_path / 'input.duckdb'
    with duckdb.connect(str(database)) as conn:
        if failure != 'missing_table':
            columns = 'date, stock_code' if failure == 'missing_field' else '*'
            conn.execute(f'CREATE TABLE panel AS SELECT {columns} FROM frame')
    if failure == 'broken_parquet':
        part = next((tmp_path / 'parquet').rglob('*.parquet'))
        part.write_bytes(b'not a parquet file')
        reader = DuckDBAdapter(parquet_dir=str(tmp_path / 'parquet'), data_bindings={})
    else:
        reader = DuckDBAdapter(duckdb_path=str(database), parquet_dir=str(tmp_path / 'parquet'), data_bindings={},
                               source_policy='duckdb_then_parquet_on_empty')
        def unexpected_fallback(*args, **kwargs):
            pytest.fail('A failed DuckDB query must not fall back to Parquet')
        monkeypatch.setattr(reader, '_query_from_parquet', unexpected_fallback)
    try:
        with pytest.raises(duckdb.Error):
            reader.fetch_table_data('panel', ['A'], '2025-12-31', '2026-01-01', ['value'])
    finally:
        reader.close()


def test_successful_empty_duckdb_query_can_still_fall_back(tmp_path):
    frame = sample_frame()
    parquet = make_adapter(tmp_path / 'parquet', 'parquet', frame)
    parquet.close()
    database = tmp_path / 'input.duckdb'
    with duckdb.connect(str(database)) as conn:
        conn.execute('CREATE TABLE panel AS SELECT * FROM frame WHERE FALSE')
    reader = DuckDBAdapter(duckdb_path=str(database), parquet_dir=str(tmp_path / 'parquet'), data_bindings={},
                               source_policy='duckdb_then_parquet_on_empty')
    try:
        result = reader.fetch_table_data('panel', ['A'], '2025-12-31', '2026-01-01', ['value'])
        assert result.value.tolist() == [1, 2, 3]
    finally:
        reader.close()


def _seed_boundary_sources(root, *, fallback_only=False):
    dates_5m = pd.to_datetime([
        '2021-01-04 09:35:00',
        '2021-01-04 15:00:00',
        '2021-01-05 09:35:00',
        '2021-01-05 15:00:00',
        '2021-01-06 09:35:00',
    ])
    price_5m = pd.DataFrame({
        'date': dates_5m,
        'stock_code': ['A'] * 5,
        'open': [10.0, 10.5, 11.0, 11.5, 12.0],
        'close': [10.1, 10.6, 11.1, 11.6, 12.1],
        'high': [10.2, 10.7, 11.2, 11.7, 12.2],
        'low': [9.9, 10.4, 10.9, 11.4, 11.9],
        'volume': [100.0] * 5,
        'money': [1000.0] * 5,
        'factor': [1.0, 1.0, 1.5, 1.5, 2.0],
    })
    daily = pd.DataFrame({
        'date': pd.to_datetime(['2021-01-04', '2021-01-05', '2021-01-06', '2021-01-05', '2021-01-06']),
        'stock_code': ['A', 'A', 'A', 'B', 'B'],
        'open': [10.0, 11.0, 12.0, 20.0, 21.0],
        'close': [10.6, 11.6, 12.6, 20.5, 21.5],
        'high': [10.7, 11.7, 12.7, 20.6, 21.6],
        'low': [9.9, 10.9, 11.9, 19.9, 20.9],
        'volume': [200.0] * 5,
        'money': [2000.0] * 5,
        'factor': [1.0, 1.5, 2.0, 1.0, 1.0],
    })
    factors = pd.DataFrame({
        'date': pd.to_datetime(['2021-01-04', '2021-01-05', '2021-01-06']),
        'stock_code': ['A', 'A', 'A'],
        'alpha': [0.1, 0.2, 0.3],
    })
    parquet_root = root / 'parquet'
    for table, frame in (('price_data_5m', price_5m), ('price_data_daily', daily), ('factor_data', factors)):
        for (year, month), part in frame.groupby([frame.date.dt.year, frame.date.dt.month]):
            folder = parquet_root / table / f'year={year}' / f'month={month}'
            folder.mkdir(parents=True, exist_ok=True)
            part.to_parquet(folder / 'data.parquet', index=False)
    db_path = root / 'boundary.duckdb'
    with duckdb.connect(str(db_path)) as conn:
        for table, frame in (('price_data_5m', price_5m), ('price_data_daily', daily), ('factor_data', factors)):
            where = ' WHERE FALSE' if fallback_only else ''
            conn.execute(f'CREATE TABLE {table} AS SELECT * FROM frame{where}')
    if fallback_only:
        return DuckDBAdapter(
            duckdb_path=str(db_path),
            parquet_dir=str(parquet_root),
            source_policy='duckdb_then_parquet_on_empty',
            data_bindings={},
            use_cache=False,
        )
    return DuckDBAdapter(duckdb_path=str(db_path), data_bindings={}, use_cache=False)


@pytest.mark.parametrize('fallback_only', [False, True])
@pytest.mark.parametrize('start_bound,end_bound', [
    ('2021-01-04', '2021-01-05 23:59:59'),
    ('2021-01-04', '2021-01-05 23:59:59.999999'),
    ('2021-01-04 00:00:00', '2021-01-05 23:59:59'),
    ('2021-01-04 00:00:00.000000', '2021-01-05 23:59:59.999999'),
    ('2021-01-04T00:00:00', '2021-01-05T23:59:59'),
    ('2021-01-04T00:00:00.000000', '2021-01-05T23:59:59.999999'),
])
def test_ce1_day_boundary_timestamps_match_plain_date_across_entries(
    tmp_path, fallback_only, start_bound, end_bound,
):
    """Spec-First CE-1 (, I2): 23:59:59(.999999) / 00:00:00(.000000) match plain dates without 2021-01-06 leakage."""
    reader = _seed_boundary_sources(tmp_path, fallback_only=fallback_only)
    try:
        cutoff = pd.Timestamp('2021-01-06 00:00:00')
        for freq in ('daily', '5m'):
            base = reader.fetch_price_data(['A'], '2021-01-04', '2021-01-05', ['close', 'factor'], frequency=freq)
            got = reader.fetch_price_data(['A'], start_bound, end_bound, ['close', 'factor'], frequency=freq)
            pd.testing.assert_frame_equal(got, base, check_exact=True)
            assert (got['date'] < cutoff).all()

        base_fac = reader.fetch_factor_data(['A'], '2021-01-04', '2021-01-05', ['alpha'])
        got_fac = reader.fetch_factor_data(['A'], start_bound, end_bound, ['alpha'])
        pd.testing.assert_frame_equal(got_fac, base_fac, check_exact=True)
        assert (got_fac['date'] < cutoff).all()

        base_tbl = reader.fetch_table_data('factor_data', ['A'], '2021-01-04', '2021-01-05', ['alpha'])
        got_tbl = reader.fetch_table_data('factor_data', ['A'], start_bound, end_bound, ['alpha'])
        pd.testing.assert_frame_equal(got_tbl, base_tbl, check_exact=True)

        assert reader.fetch_price_factor_ends(['A'], start_bound, end_bound, frequency='5m') == {'A': 1.5}
        assert reader.fetch_price_factor_ends(['A'], '2021-01-04', '2021-01-05', frequency='5m') == {'A': 1.5}
        assert reader.get_available_stocks(start_bound, end_bound, min_records=2) == ['A']
        assert reader.get_available_stocks('2021-01-04', '2021-01-05', min_records=2) == ['A']
    finally:
        reader.close()


@pytest.mark.parametrize('start_bad,end_bad', [
    ('2021-13-45', '2021-01-05'),
    ('2021-01-04', '2021-13-45'),
    ('2021-1-5', '2021-01-05'),
    ('2021-01-04', '2021-1-5'),
    ('abc', '2021-01-05'),
    ('2021-01-04', ''),
    ('', '2021-01-05'),
    (None, '2021-01-05'),
    ('2021-01-04', 20210105),
    ('2021-01-06', '2021-01-05 23:59:59'),
    ('2021-01-06 00:00:00', '2021-01-05 23:59:59.999999'),
    # CE-4: intraday / mismatched boundary timestamps must fail closed, never widen to full day.
    ('2021-01-04', '2021-01-05 10:30:00'),
    ('2021-01-04', '2021-01-05T10:30:00'),
    ('2021-01-04', '2021-01-05 00:00:00'),
    ('2021-01-04 14:00:00', '2021-01-05'),
    ('2021-01-04 23:59:59', '2021-01-05'),
])
def test_ce3_ce4_invalid_or_intraday_date_bounds_raise_value_error(tmp_path, start_bad, end_bad):
    """Spec-First CE-3/CE-4 (, I1/I2): invalid dates and intraday timestamps fail closed."""
    reader = _seed_boundary_sources(tmp_path, fallback_only=False)
    try:
        for call in (
            lambda: reader.fetch_price_data(['A'], start_bad, end_bad, ['close'], frequency='5m'),
            lambda: reader.fetch_price_data(['A'], start_bad, end_bad, ['close'], frequency='daily'),
            lambda: reader.fetch_factor_data(['A'], start_bad, end_bad, ['alpha']),
            lambda: reader.fetch_table_data('price_data_5m', ['A'], start_bad, end_bad, ['close']),
            lambda: reader.fetch_price_factor_ends(['A'], start_bad, end_bad, frequency='5m'),
            lambda: reader.get_available_stocks(start_bad, end_bad, min_records=1),
            lambda: reader._query_from_duckdb('price_data_5m', ['A'], start_bad, end_bad, ['close']),
        ):
            with pytest.raises(ValueError):
                call()
    finally:
        reader.close()


@pytest.mark.parametrize('bad_index_date', ['2021-1-5', '2021-01-05 00:00:00', '2021-01-05 23:59:59', ''])
def test_index_request_retains_strict_yyyy_mm_dd_validation(tmp_path, bad_index_date):
    db_path = tmp_path / 'idx.duckdb'
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE index_constituents AS SELECT '2021-01-05' AS date, 'A' AS stock_code, '000300.XSHG' AS index_code")
    reader = DuckDBAdapter(duckdb_path=str(db_path), data_bindings={})
    try:
        assert reader.fetch_index_constituents('000300.XSHG', '2021-01-05') == ['A']
        with pytest.raises(ValueError):
            reader.fetch_index_constituents('000300.XSHG', bad_index_date)
    finally:
        reader.close()
