import hashlib
import json

import duckdb

from market_db_samples import declare_market_db
import pandas as pd
import pytest

from utils.config import load_yaml_raw
from utils.trading_calendar import TradingCalendar, CalendarCoverageError, load_trading_calendar
from scripts.import_trading_calendar import import_calendar
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from factor_synthesis.core.factor_data_loader import process_raw_factor_df


@pytest.fixture
def calendar():
    # Explicit fixture: Oct 1-7 are closed; Oct 8/9 are open. No external calls.
    return TradingCalendar(['2024-09-30', '2024-10-08', '2024-10-09'], '2024-09-30', '2024-10-09')


def seed_calendar(conn, calendar):
    days = pd.date_range(calendar.start, calendar.end)
    frame = pd.DataFrame({'calendar_id':'LOCAL_A_SHARE_XSHG_CROSSCHECKED',
                          'date':days, 'is_open':days.isin(calendar.sessions())})
    conn.register('seed_calendar_rows', frame)
    conn.execute('CREATE TABLE trading_calendar AS SELECT calendar_id, CAST(date AS DATE) date, is_open FROM seed_calendar_rows')


def test_holiday_windows_and_bounds(calendar):
    assert calendar.previous_sessions('2024-10-08', 1)[0] == pd.Timestamp('2024-09-30')
    assert calendar.next_sessions('2024-09-30', 1)[0] == pd.Timestamp('2024-10-08')
    assert calendar.sessions('2024-10-01', '2024-10-07').empty
    assert calendar.previous_sessions('2024-10-08', 1, include_anchor=True)[0] == pd.Timestamp('2024-10-08')
    for count in [-1, True, 1.5]:
        with pytest.raises(ValueError): calendar.next_sessions('2024-09-30', count)
    with pytest.raises(CalendarCoverageError): calendar.previous_sessions('2024-09-30', 1)
    with pytest.raises(CalendarCoverageError): calendar.sessions('2024-09-29','2024-10-09')
    with pytest.raises(CalendarCoverageError): calendar.next_sessions('2024-10-09',1)


def test_dense_database_validation(calendar):
    with duckdb.connect() as conn:
        seed_calendar(conn,calendar)
        assert load_trading_calendar(conn).sessions().equals(calendar.sessions())
        conn.execute("DELETE FROM trading_calendar WHERE date='2024-10-03'")
        with pytest.raises(ValueError, match='one DATE/BOOLEAN'): load_trading_calendar(conn)


def test_missing_market_day_does_not_shorten_label(calendar):
    pricing = pd.Series([10.,12.], index=pd.MultiIndex.from_product([
        ['A'], pd.to_datetime(['2024-09-30','2024-10-09'])], names=['asset','date']))
    result = ForwardReturnsCalculator(trading_calendar=calendar).calculate_forward_returns(pricing, (1,2),0)
    assert pd.isna(result.loc[(pd.Timestamp('2024-09-30'),'A'),'1D'])
    assert result.loc[(pd.Timestamp('2024-09-30'),'A'),'2D'] == pytest.approx(.2)


def test_complete_prices_same_results_and_ipo_missing(calendar):
    wide = pd.DataFrame({'A':[10.,11.,12.], 'IPO':[None,20.,21.]}, index=calendar.sessions())
    pricing = wide.rename_axis(index='date', columns='asset').stack()
    result = ForwardReturnsCalculator(trading_calendar=calendar).calculate_forward_returns(pricing,(1,),0)
    expected = (wide.shift(-1)/wide-1).stack().to_frame('1D')
    expected.index.names=['date','asset']
    pd.testing.assert_frame_equal(result,expected)


def test_factor_lag_uses_calendar_even_when_price_table_missing(calendar):
    raw = pd.DataFrame({'date':pd.to_datetime(['2024-09-30','2024-10-09']),
        'stock_code':['A','A'],'factor_name':['x','x'],'factor_value':[10.,30.]})
    with duckdb.connect() as conn:
        seed_calendar(conn,calendar)
        result=process_raw_factor_df(raw,['x'],'2024-09-30','2024-10-09',price_conn=conn,price_table='missing')
        assert result.loc[(pd.Timestamp('2024-10-08'),'A'),'x']==10.
        assert (pd.Timestamp('2024-10-09'),'A') not in result.index
        conn.execute('DROP TABLE trading_calendar')
        with pytest.raises(duckdb.CatalogException):
            process_raw_factor_df(raw,['x'],'2024-09-30','2024-10-09',price_conn=conn)


def test_verified_import_version_and_roundtrip(tmp_path,calendar,monkeypatch):
    from utils.local_outputs import managed_output
    monkeypatch.setattr('scripts.import_trading_calendar.managed_output',
                        lambda _root, purpose: managed_output(tmp_path, purpose))
    csv=tmp_path/'days.csv'; pd.DataFrame({'date':calendar.sessions().strftime('%Y-%m-%d')}).to_csv(csv,index=False)
    receipt=tmp_path/'verified.json'
    receipt.write_text(json.dumps({'status':'verified','differences':{'local_only':[],'online_only':[]},
        'calendar_id':'LOCAL_A_SHARE_XSHG_CROSSCHECKED','start_date':'2024-09-30','end_date':'2024-10-09',
        'trading_days':3,'files':{csv.name:hashlib.sha256(csv.read_bytes()).hexdigest()}}))
    db=tmp_path/'input.duckdb'
    first=import_calendar(db,csv,receipt)
    assert first['ok']
    assert import_calendar(db,csv,receipt)==first
    assert load_trading_calendar(duckdb_path=db,bindings={}).sessions().equals(calendar.sessions())
    with duckdb.connect(str(db),read_only=True) as conn:
        head=conn.execute("SELECT version FROM meta.input_heads WHERE target_table='main.trading_calendar'").fetchone()[0]
    bindings={'input_db':str(db),'inputs':{'trading_calendar':{'role':'input','table':'main.trading_calendar','version':head}}}
    assert load_trading_calendar(duckdb_path=db,bindings=bindings).sessions().equals(calendar.sessions())
    csv.write_text(csv.read_text()+'2024-10-10\n')
    with pytest.raises(ValueError,match='hash'): import_calendar(db,csv,receipt)




def test_price_fetcher_uses_holiday_calendar_and_rejects_future_overflow(tmp_path, calendar):
    from backtest_and_analysis.price_fetcher import PriceFetcher
    db=tmp_path/'prices.duckdb'
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, 'cn_equity')
        seed_calendar(conn,calendar)
        conn.execute("CREATE TABLE price_data_daily AS SELECT d::DATE date, 'A' stock_code, 10. AS close, 10. AS open, 10. AS high, 10. AS low, 1. AS volume, 1. AS money FROM (VALUES ('2024-09-30'),('2024-10-08'),('2024-10-09')) t(d)")
    reader=PriceFetcher(db,'price_data_daily')
    try:
        prices=reader.fetch(['A'],'2024-09-30','2024-09-30',1)
        assert prices.index.get_level_values('date').tolist()==list(pd.to_datetime(['2024-09-30','2024-10-08']))
        with pytest.raises(CalendarCoverageError): reader.fetch(['A'],'2024-10-09','2024-10-09',1)
    finally: reader.close()


def test_synthesis_training_labels_share_sessions_with_and_without_pit(calendar):
    from factor_synthesis.core.factor_ops import calculate_forward_returns
    factors=pd.DataFrame({'x':[1.]}, index=pd.MultiIndex.from_tuples(
        [(pd.Timestamp('2024-09-30'),'A')], names=['date','stock_code']))
    with duckdb.connect() as conn:
        seed_calendar(conn,calendar)
        conn.execute("CREATE TABLE prices AS SELECT d::DATE date, 'A' stock_code, p AS close, 1. AS factor FROM (VALUES ('2024-09-30',10.),('2024-10-09',12.)) t(d,p)")
        for pit in (False,True):
            one=calculate_forward_returns(factors,conn,'prices','unused',1,pit_enabled=pit)
            two=calculate_forward_returns(factors,conn,'prices','unused',2,pit_enabled=pit)
            assert one.empty
            assert two.iloc[0]==pytest.approx(.2)


def test_warmup_resolves_exact_sessions_not_ratio(calendar):
    from types import SimpleNamespace
    from utils.hybrid_fetch import history_start
    factor=SimpleNamespace(_duckdb_adapter=SimpleNamespace(trading_calendar=lambda:calendar))
    assert history_start(factor,'2024-10-08',1)=='2024-09-30'
    with pytest.raises(CalendarCoverageError): history_start(factor,'2024-10-08',2)


def test_missing_calendar_is_not_hidden_by_alphalens(monkeypatch):
    from backtest_and_analysis.alphalens_runner import AlphalensRunner
    monkeypatch.delenv('QUANT_DATA_BINDINGS',raising=False)
    pricing=pd.Series([10.],index=pd.MultiIndex.from_tuples(
        [('A',pd.Timestamp('2024-01-02'))],names=['asset','date']))
    with pytest.raises(ValueError,match='Supply a calendar'):
        AlphalensRunner().run(pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02'])),pricing)


def test_label_cache_depends_on_calendar_content(tmp_path):
    closed=TradingCalendar(['2024-09-30','2024-10-09'],'2024-09-30','2024-10-09')
    opened=TradingCalendar(['2024-09-30','2024-10-08','2024-10-09'],'2024-09-30','2024-10-09')
    prices=pd.Series([10.,12.],index=pd.MultiIndex.from_product([
        ['A'],pd.to_datetime(['2024-09-30','2024-10-09'])],names=['asset','date']))
    calc=ForwardReturnsCalculator(str(tmp_path),trading_calendar=closed)
    first=calc.calculate_or_load_forward_returns(prices,['A'],'2024-09-30','2024-10-09',(1,),0)
    calc.trading_calendar=opened
    with pytest.raises(ValueError, match='未能计算出任何前瞻收益率'):
        calc.calculate_or_load_forward_returns(prices,['A'],'2024-09-30','2024-10-09',(1,),0)
    assert len(first)==1


@pytest.mark.parametrize('method', ['previous_sessions', 'next_sessions'])
@pytest.mark.parametrize('count', [0, 1])
@pytest.mark.parametrize('include', ['False', 'True', 0, 1, 1.0, None, []])
def test_session_window_requires_boolean_include_anchor(calendar, method, count, include):
    with pytest.raises(ValueError, match='include_anchor must be a boolean'):
        getattr(calendar, method)('2024-10-08', count, include_anchor=include)


@pytest.mark.parametrize('method,include,expected', [
    ('previous_sessions', False, '2024-09-30'),
    ('previous_sessions', True, '2024-10-08'),
    ('next_sessions', False, '2024-10-09'),
    ('next_sessions', True, '2024-10-08'),
])
def test_session_window_keeps_boolean_anchor_semantics(calendar, method, include, expected):
    result = getattr(calendar, method)('2024-10-08', 1, include_anchor=include)
    assert result.tolist() == [pd.Timestamp(expected)]
    assert getattr(calendar, method)('2024-10-08', 0, include_anchor=include).empty


@pytest.mark.parametrize('index_kind', ['string', 'datetime', 'date'])
@pytest.mark.parametrize('as_series', [False, True])
@pytest.mark.parametrize('bounds', [(None, None), ('2024-10-08', '2024-10-09')])
def test_align_uses_validated_dates_without_changing_input(calendar, index_kind, as_series, bounds):
    dates = pd.DatetimeIndex(['2024-10-09', '2024-09-30'], name='date')
    index = dates.strftime('%Y-%m-%d') if index_kind == 'string' else (
        pd.Index(dates.date, name='date') if index_kind == 'date' else dates)
    frame = pd.Series([12., 10.], index=index, name='A')
    if not as_series: frame = frame.to_frame()
    frame.attrs['source'] = 'test-input'
    original = frame.copy(deep=True)
    expected = pd.Series([10., float('nan'), 12.], index=calendar.sessions().rename('date'), name='A')
    if bounds[0] is not None: expected = expected.loc[bounds[0]:bounds[1]]
    if not as_series: expected = expected.to_frame()
    expected.attrs['source'] = 'test-input'
    result = calendar.align(frame, *bounds)
    compare = pd.testing.assert_series_equal if as_series else pd.testing.assert_frame_equal
    compare(result, expected)
    compare(frame, original)
    assert result.attrs == original.attrs
    result.iloc[-1] = 999.
    compare(frame, original)


@pytest.mark.parametrize('index', [
    ['2024-09-30', 'bad-date'],
    ['2024-09-30', None],
    ['2024-09-30', '2024-09-30'],
    ['2024-09-30', '2024-10-01'],
    ['2024-09-30 12:00', '2024-10-09'],
    pd.DatetimeIndex(['2024-09-30', '2024-10-09'], tz='Asia/Shanghai'),
])
def test_align_still_rejects_invalid_daily_observations(calendar, index):
    with pytest.raises((ValueError, TypeError)):
        calendar.align(pd.DataFrame({'A': [10., 12.]}, index=index))


# --- Consolidated from test_review_n208_market_calendar.py (/ N208) ---
@pytest.fixture
def n208_calendar():
    return TradingCalendar(['2025-01-02', '2025-01-03', '2025-01-06'],
                           '2025-01-01', '2025-01-07', 'bound-market')


@pytest.fixture
def n208_connection():
    with duckdb.connect(':memory:') as conn:
        conn.execute('CREATE TABLE cap(date DATE, stock_code VARCHAR, natural_log_of_market_cap DOUBLE)')
        conn.executemany('INSERT INTO cap VALUES (?, ?, ?)', [
            ('2025-01-02', 'A', 10.), ('2025-01-03', 'A', None),
            ('2025-01-06', 'A', 30.), ('2025-01-03', 'B', 90.),
        ])
        yield conn


@pytest.mark.parametrize('stocks', [{'A'}, {'A', 'B'}, None])
@pytest.mark.parametrize('missing_row', [False, True])
def test_gap_lag_is_independent_of_stock_union(n208_connection, n208_calendar, stocks, missing_row):
    from factor_synthesis.core.factor_data_loader import load_market_cap_data

    if missing_row:
        n208_connection.execute("DELETE FROM cap WHERE stock_code='A' AND date='2025-01-03'")
    result = load_market_cap_data(n208_connection, 'cap', '2025-01-02', '2025-01-06',
                                  stocks, trading_calendar=n208_calendar)
    assert result.xs('A', level='stock_code').to_dict() == {pd.Timestamp('2025-01-03'): 10.}
    if stocks != {'A'}:
        assert result.xs('B', level='stock_code').to_dict() == {pd.Timestamp('2025-01-06'): 90.}
    assert result.name == 'log_market_cap'


def test_last_observation_moves_to_next_market_session(n208_connection, n208_calendar):
    from factor_synthesis.core.factor_data_loader import load_market_cap_data

    n208_connection.execute("DELETE FROM cap WHERE date>'2025-01-02'")
    result = load_market_cap_data(n208_connection, 'cap', '2025-01-02', '2025-01-06',
                                  {'A'}, trading_calendar=n208_calendar)
    assert result.to_dict() == {(pd.Timestamp('2025-01-03'), 'A'): 10.}


def test_window_does_not_load_warmup_or_fill_gap(n208_connection, n208_calendar):
    from factor_synthesis.core.factor_data_loader import load_market_cap_data

    result = load_market_cap_data(n208_connection, 'cap', '2025-01-03', '2025-01-06',
                                  {'A'}, trading_calendar=n208_calendar)
    assert result.empty
    assert result.name == 'log_market_cap'


@pytest.mark.parametrize('start,end', [('2024-12-31', '2025-01-06'), ('2025-01-02', '2025-01-08')])
def test_coverage_failure_precedes_any_query(n208_calendar, start, end):
    from factor_synthesis.core.factor_data_loader import load_market_cap_data

    class NoQuery:
        def execute(self, *args, **kwargs):
            raise AssertionError('coverage must be checked before SQL')

    with pytest.raises(CalendarCoverageError):
        load_market_cap_data(NoQuery(), 'cap', start, end, trading_calendar=n208_calendar)


def test_calendar_keyword_has_no_default(n208_connection):
    from factor_synthesis.core.factor_data_loader import load_market_cap_data

    with pytest.raises(TypeError, match='trading_calendar'):
        load_market_cap_data(n208_connection, 'cap', '2025-01-02', '2025-01-06')


@pytest.mark.parametrize('tamper_date,new_open', [('2024-10-03', True), ('2024-09-30', False)])
def test_load_trading_calendar_pmc_consistency_fail_closed(tmp_path, tamper_date, new_open):
    from utils.session_calendar import SessionCalendar

    pmc = SessionCalendar.from_pmc('2024-09-25', '2024-10-12')
    with duckdb.connect() as conn:
        seed_calendar(conn, TradingCalendar(pmc.sessions(), '2024-09-25', '2024-10-12'))
        loaded = load_trading_calendar(conn, verify_pmc=True)
        assert loaded.calendar_hash == pmc.calendar_hash
        conn.execute('UPDATE trading_calendar SET is_open = ? WHERE date = ?', [new_open, tamper_date])
        with pytest.raises(ValueError, match='conflicts with PMC'):
            load_trading_calendar(conn, verify_pmc=True)
        unverified = load_trading_calendar(conn, verify_pmc=False)
        with pytest.raises(ValueError, match='conflicts with PMC'):
            unverified.verify_pmc_consistency()

    custom_cfg = tmp_path / 'custom_cal.json'
    custom_cfg.write_text(json.dumps({'table': 'trading_calendar', 'calendar_id': 'SYNTHETIC_TEST_WEEKDAYS'}))
    with duckdb.connect() as conn:
        days = pd.date_range('2024-09-25', '2024-10-12')
        conn.register('_c', pd.DataFrame({'calendar_id': 'SYNTHETIC_TEST_WEEKDAYS', 'date': days, 'is_open': days.dayofweek < 5}))
        conn.execute('CREATE TABLE trading_calendar AS SELECT calendar_id, CAST(date AS DATE) date, is_open FROM _c')
        assert not load_trading_calendar(conn, config_path=custom_cfg).sessions().empty


def test_import_calendar_verifies_pmc_and_records_calendar_hash(tmp_path, monkeypatch):
    from utils.local_outputs import managed_output
    from utils.session_calendar import SessionCalendar

    monkeypatch.setattr('scripts.import_trading_calendar.managed_output',
                        lambda _root, purpose: managed_output(tmp_path, purpose))
    pmc = SessionCalendar.from_pmc('2024-09-25', '2024-10-12')
    csv = tmp_path / 'days.csv'
    pd.DataFrame({'date': pmc.sessions().strftime('%Y-%m-%d')}).to_csv(csv, index=False)
    receipt = tmp_path / 'verified.json'
    receipt.write_text(json.dumps({
        'status': 'verified', 'differences': {'local_only': [], 'online_only': []},
        'calendar_id': 'LOCAL_A_SHARE_XSHG_CROSSCHECKED', 'start_date': '2024-09-25', 'end_date': '2024-10-12',
        'trading_days': len(pmc.sessions()), 'files': {csv.name: hashlib.sha256(csv.read_bytes()).hexdigest()},
    }))
    db = tmp_path / 'input.duckdb'
    res = import_calendar(db, csv, receipt)
    assert res['ok']
    loaded = load_trading_calendar(duckdb_path=db, bindings={})
    assert loaded.calendar_hash == pmc.calendar_hash
    with duckdb.connect(str(db), read_only=True) as conn:
        meta_json = conn.execute(
            "SELECT metadata_json FROM meta.input_batches WHERE target_table = 'main.trading_calendar'"
        ).fetchone()[0]
    assert json.loads(meta_json)['calendar_hash'] == pmc.calendar_hash

    bad_csv = tmp_path / 'bad_days.csv'
    bad_dates = sorted([*pmc.sessions().strftime('%Y-%m-%d').tolist(), '2024-10-03'])
    pd.DataFrame({'date': bad_dates}).to_csv(bad_csv, index=False)
    bad_receipt = tmp_path / 'bad_verified.json'
    bad_receipt.write_text(json.dumps({
        'status': 'verified', 'differences': {'local_only': [], 'online_only': []},
        'calendar_id': 'LOCAL_A_SHARE_XSHG_CROSSCHECKED', 'start_date': '2024-09-25', 'end_date': '2024-10-12',
        'trading_days': len(bad_dates), 'files': {bad_csv.name: hashlib.sha256(bad_csv.read_bytes()).hexdigest()},
    }))
    with pytest.raises(ValueError, match='conflicts with PMC'):
        import_calendar(tmp_path / 'bad.duckdb', bad_csv, bad_receipt)


def test_price_fetcher_ssot_calendar_blocks_ghost_bars_and_respects_overrides(tmp_path, monkeypatch):
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from utils import session_calendar
    from utils.pit import PRICE_ADJUSTED_ATTR, PRICE_ADJUSTMENT_MODE_ATTR

    spec = load_yaml_raw(session_calendar.DEFAULT_OVERRIDES)
    spec['calendars']['XSHG']['remove_sessions'] = [
        {'session_date': '2024-10-09', 'source': 'synthetic closure for C3'}
    ]
    ovr = tmp_path / 'calendar_overrides.json'
    ovr.write_text(json.dumps(spec))
    monkeypatch.setattr(session_calendar, 'DEFAULT_OVERRIDES', ovr)

    expected_cal = session_calendar.SessionCalendar.from_pmc('2024-09-27', '2024-10-11', overrides_path=ovr)
    db = tmp_path / 'prices.duckdb'
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, 'cn_equity')
        seed_calendar(conn, TradingCalendar(expected_cal.sessions(), '2024-09-27', '2024-10-11'))
        rows = [
            ('2024-09-30', 'A', 10.0),
            ('2024-10-03', 'A', 999.0),  # National Day holiday ghost bar
            ('2024-10-05', 'A', 998.0),  # Saturday ghost bar
            ('2024-10-08', 'A', 11.0),
            ('2024-10-09', 'A', 997.0),  # Override-closed day ghost bar
            ('2024-10-10', 'A', 12.0),
            ('2024-10-11', 'A', 13.0),
        ]
        conn.register('_p', pd.DataFrame(rows, columns=['date', 'stock_code', 'close']))
        conn.execute(
            'CREATE TABLE price_data_daily AS '
            'SELECT CAST(date AS DATE) date, stock_code, close, close open, close high, close low, 1.0 volume, 1.0 money, 1.0 factor FROM _p'
        )
    fetcher = PriceFetcher(db, 'price_data_daily')
    try:
        prices = fetcher.fetch(['A'], '2024-09-30', '2024-10-08', future_periods=1)
        got_dates = prices.index.get_level_values('date')
        assert got_dates.tolist() == list(pd.to_datetime(['2024-09-30', '2024-10-08', '2024-10-10']))
        assert set(got_dates).issubset(set(expected_cal.sessions()))
        assert prices.attrs['trading_calendar'].calendar_hash == expected_cal.calendar_hash
        assert prices.attrs[PRICE_ADJUSTED_ATTR] is True
        assert prices.attrs[PRICE_ADJUSTMENT_MODE_ATTR] == 'factor_multiplied'

        orig_fetch = fetcher._fetch_from_duckdb

        def fetch_with_scale(*args, **kwargs):
            frame = orig_fetch(*args, **kwargs)
            frame.attrs['price_scale'] = 'forward_factor'
            return frame

        monkeypatch.setattr(fetcher, '_fetch_from_duckdb', fetch_with_scale)
        scaled = fetcher.fetch(['A'], '2024-09-30', '2024-10-08', future_periods=0)
        assert scaled.attrs['price_scale'] == 'forward_factor'
    finally:
        fetcher.close()


def test_price_fetcher_hot_override_change_invalidates_cache_and_rejects_stale_pricing(tmp_path, monkeypatch):
    """C1/C2: PriceFetcher and daily_evaluation_slot share one SSOT calendar across override edits."""
    from pathlib import Path
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from slots.jq_ashare_local import daily_slot_config
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation
    from utils import session_calendar
    from utils.session_calendar import SessionCalendar

    base_spec = load_yaml_raw(session_calendar.DEFAULT_OVERRIDES)
    ovr = tmp_path / 'calendar_overrides.json'
    ovr.write_text(json.dumps(base_spec))
    monkeypatch.setattr(session_calendar, 'DEFAULT_OVERRIDES', ovr)

    def _build_db(name: str, cal: SessionCalendar) -> Path:
        path = tmp_path / name
        with duckdb.connect(str(path)) as conn:
            declare_market_db(conn, 'cn_equity')
            seed_calendar(conn, TradingCalendar(cal.sessions(), cal.start, cal.end))
            conn.execute(
                'CREATE TABLE price_data_daily AS '
                'SELECT CAST(date AS DATE) AS date, stock_code, '
                'CAST(px AS DOUBLE) AS "close", CAST(px AS DOUBLE) AS "open", '
                'CAST(px AS DOUBLE) AS high, CAST(px AS DOUBLE) AS low, '
                '1.0::DOUBLE AS volume, 1.0::DOUBLE AS money, 1.0::DOUBLE AS factor '
                "FROM (VALUES ('2024-10-08', 'A', 10.0), ('2024-10-09', 'A', 11.0), ('2024-10-10', 'A', 12.0)) "
                't(date, stock_code, px)'
            )
        return path

    cal_init = SessionCalendar.from_pmc('2024-10-08', '2024-10-10', overrides_path=ovr)
    db = _build_db('prices_open.duckdb', cal_init)
    slot_cfg = daily_slot_config(start='2024-10-08', end='2024-10-10')
    factors = pd.DataFrame({'A': [1.0, 2.0, 3.0]}, index=pd.to_datetime(['2024-10-08', '2024-10-09', '2024-10-10']))

    fetcher = PriceFetcher(db, 'price_data_daily')
    try:
        p_init = fetcher.fetch(['A'], '2024-10-08', '2024-10-10', future_periods=0)
        assert [d.strftime('%Y-%m-%d') for d in p_init.index.get_level_values('date')] == [
            '2024-10-08', '2024-10-09', '2024-10-10',
        ]
        slot_init = fetcher.daily_evaluation_slot(p_init, slot_cfg)
        assert slot_init.calendar.calendar_hash == p_init.attrs['trading_calendar'].calendar_hash

        # C1a / C2a: Close 2024-10-09 in overrides -> same fetcher fails closed on both fetch() and stale pricing.
        spec_closed = json.loads(json.dumps(base_spec))
        spec_closed['calendars']['XSHG']['remove_sessions'] = [
            {'session_date': '2024-10-09', 'source': 'ref-6f24edfc C1 closure'},
        ]
        ovr.write_text(json.dumps(spec_closed))
        with pytest.raises(ValueError, match='conflicts with PMC'):
            fetcher.fetch(['A'], '2024-10-08', '2024-10-10', future_periods=0)
        with pytest.raises(ValueError, match='conflicts with PMC'):
            fetcher.daily_evaluation_slot(p_init, slot_cfg)
        with pytest.raises(ValueError, match='conflicts with PMC'):
            publish_legacy_daily_evaluation(
                tmp_path / 'eval_closed', pricing=p_init, factors=factors, price_fetcher=fetcher,
                factor_id='f', pool_name='all', horizons=(1,), entry_offset_bars=0, n_quantiles=2,
            )

        # C1b / C2b: Half-day override keeps open dates matching DB -> same fetcher picks up new hash; stale p_init fails closed.
        spec_half = json.loads(json.dumps(base_spec))
        spec_half['calendars']['XSHG']['special_sessions'] = [{
            'session_date': '2024-10-09',
            'source': 'ref-6f24edfc C1 halfday',
            'segments': [['2024-10-09T01:30:00Z', '2024-10-09T03:30:00Z']],
        }]
        ovr.write_text(json.dumps(spec_half))
        p_half = fetcher.fetch(['A'], '2024-10-08', '2024-10-10', future_periods=0)
        slot_half = fetcher.daily_evaluation_slot(p_half, slot_cfg)
        assert p_half.attrs['trading_calendar'].calendar_hash == slot_half.calendar.calendar_hash
        assert p_half.attrs['trading_calendar'].calendar_hash != p_init.attrs['trading_calendar'].calendar_hash
        with pytest.raises(ValueError, match='clock segments disagree with verified PriceFetcher calendar'):
            fetcher.daily_evaluation_slot(p_init, slot_cfg)
    finally:
        fetcher.close()

    # C1c / C2c: DB synced to closed 2024-10-09 -> new fetch and daily_evaluation_slot agree; stale p_init rejected.
    ovr.write_text(json.dumps(spec_closed))
    cal_closed = SessionCalendar.from_pmc('2024-10-08', '2024-10-10', overrides_path=ovr)
    db_synced = _build_db('prices_synced.duckdb', cal_closed)
    fetcher_synced = PriceFetcher(db_synced, 'price_data_daily')
    try:
        p_closed = fetcher_synced.fetch(['A'], '2024-10-08', '2024-10-10', future_periods=0)
        assert [d.strftime('%Y-%m-%d') for d in p_closed.index.get_level_values('date')] == ['2024-10-08', '2024-10-10']
        slot_closed = fetcher_synced.daily_evaluation_slot(p_closed, slot_cfg)
        assert slot_closed.calendar.calendar_hash == p_closed.attrs['trading_calendar'].calendar_hash == cal_closed.calendar_hash
        with pytest.raises(ValueError, match='sessions disagree with verified PriceFetcher calendar'):
            fetcher_synced.daily_evaluation_slot(p_init, slot_cfg)
    finally:
        fetcher_synced.close()

    # Gate 1 B1: Mid-build override mutation between load_trading_calendar and clock build must not cache/return split slot.
    ovr.write_text(json.dumps(base_spec))
    real_load = session_calendar.load_trading_calendar

    def update_after_verify(*args, **kwargs):
        verified = real_load(*args, **kwargs)
        ovr.write_text(json.dumps(spec_closed))
        return verified

    with monkeypatch.context() as mp:
        mp.setattr(session_calendar, 'load_trading_calendar', update_after_verify)
        f_mid = PriceFetcher(db, 'price_data_daily')
        try:
            with pytest.raises(ValueError, match='conflicts with PMC'):
                f_mid.fetch(['A'], '2024-10-08', '2024-10-10', future_periods=0)
        finally:
            f_mid.close()

    # Gate 1 B2: Wider pricing_cal vs narrower DB with half-day override must fail closed on overlap clock drift.
    ovr.write_text(json.dumps(spec_half))
    cal_narrow = SessionCalendar.from_pmc('2024-10-09', '2024-10-10', overrides_path=ovr)
    new_db = _build_db('narrow.duckdb', cal_narrow)
    p_old = p_init.loc[p_init.index.get_level_values('date') >= pd.Timestamp('2024-10-09')]
    assert p_old.attrs['trading_calendar'].start == pd.Timestamp('2024-10-08')
    f_narrow = PriceFetcher(new_db, 'price_data_daily')
    try:
        cfg_narrow = daily_slot_config(start='2024-10-09', end='2024-10-10')
        with pytest.raises(ValueError, match='clock segments disagree'):
            f_narrow.daily_evaluation_slot(p_old, cfg_narrow)
    finally:
        f_narrow.close()


@pytest.mark.parametrize('route', ['load', 'fetch', 'missing'])
def test_standard_calendar_drift_fails_closed(tmp_path, route):
    from utils.session_calendar import SessionCalendar
    from backtest_and_analysis.price_fetcher import PriceFetcher

    cal = SessionCalendar.from_pmc('2024-09-27', '2024-10-11')
    db = tmp_path / 'prices.duckdb'
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, 'cn_equity')
        seed_calendar(conn, cal)
        conn.execute("UPDATE trading_calendar SET is_open=FALSE WHERE date='2024-10-08'")
        if route == 'load':
            with pytest.raises(ValueError, match='conflicts with PMC'):
                load_trading_calendar(conn)
            return
        if route == 'missing':
            conn.execute('DROP TABLE trading_calendar')
        conn.execute(
            "CREATE TABLE price_data_daily AS "
            "SELECT DATE '2024-10-08' date, 'A' stock_code, 10. AS close, 10. AS open, 10. AS high, 10. AS low, 1. AS volume, 1. AS money"
        )
    fetcher = PriceFetcher(db, 'price_data_daily')
    try:
        with pytest.raises((ValueError, duckdb.CatalogException)):
            fetcher.fetch(['A'], '2024-10-08', '2024-10-08', 0)
    finally:
        fetcher.close()


def _publish_calendar_snapshot(root, db, cal, **kwargs):
    csv, receipt = root / 'days.csv', root / 'verified.json'
    pd.DataFrame({'date': cal.sessions().strftime('%Y-%m-%d')}).to_csv(csv, index=False)
    receipt.write_text(json.dumps(dict(
        status='verified', differences={'local_only': [], 'online_only': []},
        calendar_id=cal.calendar_id, start_date=str(cal.start.date()), end_date=str(cal.end.date()),
        trading_days=len(cal.sessions()), files={csv.name: hashlib.sha256(csv.read_bytes()).hexdigest()},
    )))
    return import_calendar(db, csv, receipt, **kwargs)['results'][0]['ref']['version']


def test_borrowed_frozen_calendar_keeps_version_hash(tmp_path, monkeypatch):
    from utils.data_store import connect_input
    from utils.local_outputs import managed_output
    from utils.session_calendar import SessionCalendar

    monkeypatch.setattr('scripts.import_trading_calendar.managed_output',
                        lambda _, purpose: managed_output(tmp_path, purpose))
    db = tmp_path / 'input.duckdb'
    old = SessionCalendar.from_pmc('2024-09-25', '2024-10-10')
    v1 = _publish_calendar_snapshot(tmp_path, db, old)
    _publish_calendar_snapshot(tmp_path, db, SessionCalendar.from_pmc('2024-09-25', '2024-10-11'))
    bindings = {'input_db': str(db), 'inputs': {'trading_calendar': {'role': 'input', 'table': 'main.trading_calendar', 'version': v1}}}
    assert load_trading_calendar(duckdb_path=db, bindings=bindings).calendar_hash == old.calendar_hash
    with connect_input(db, bindings=bindings) as conn:
        assert load_trading_calendar(conn, require_bound_view=True).calendar_hash == old.calendar_hash


@pytest.mark.parametrize('change', ['extend', 'halfday'])
def test_calendar_import_hash_covers_published_snapshot(tmp_path, monkeypatch, change):
    from utils.local_outputs import managed_output
    from utils.session_calendar import DEFAULT_OVERRIDES, SessionCalendar

    monkeypatch.setattr('scripts.import_trading_calendar.managed_output',
                        lambda _, purpose: managed_output(tmp_path, purpose))
    db, ovr = tmp_path / 'input.duckdb', tmp_path / 'overrides.json'
    spec = load_yaml_raw(DEFAULT_OVERRIDES)
    ovr.write_text(json.dumps(spec))
    first_end = '2024-10-10' if change == 'extend' else '2024-10-11'
    old = SessionCalendar.from_pmc('2024-09-25', first_end, overrides_path=ovr)
    _publish_calendar_snapshot(tmp_path, db, old, overrides_path=ovr)
    if change == 'halfday':
        spec['calendars']['XSHG']['special_sessions'] = [{
            'session_date': '2024-10-09', 'source': 'test halfday',
            'segments': [['2024-10-09T01:30:00Z', '2024-10-09T03:30:00Z']],
        }]
        ovr.write_text(json.dumps(spec))
    incoming = SessionCalendar.from_pmc('2024-10-08' if change == 'extend' else '2024-09-25', '2024-10-11', overrides_path=ovr)
    _publish_calendar_snapshot(tmp_path, db, incoming, overrides_path=ovr)
    expected = SessionCalendar.from_pmc('2024-09-25', '2024-10-11', overrides_path=ovr)
    loaded = load_trading_calendar(duckdb_path=db, bindings={}, overrides_path=ovr)
    assert loaded.sessions().equals(expected.sessions())
    assert loaded.calendar_hash == expected.calendar_hash != old.calendar_hash


def test_calendar_import_clock_reversion_updates_head(tmp_path, monkeypatch):
    from utils.local_outputs import managed_output
    from utils.session_calendar import DEFAULT_OVERRIDES, SessionCalendar

    monkeypatch.setattr('scripts.import_trading_calendar.managed_output',
                        lambda _, purpose: managed_output(tmp_path, purpose))
    db, ovr = tmp_path / 'input.duckdb', tmp_path / 'overrides.json'
    spec = load_yaml_raw(DEFAULT_OVERRIDES)
    a = json.dumps(spec).encode()
    spec['calendars']['XSHG']['special_sessions'] = [{
        'session_date': '2024-10-09', 'source': 'test halfday',
        'segments': [['2024-10-09T01:30:00Z', '2024-10-09T03:30:00Z']],
    }]
    versions = []
    for raw in (a, json.dumps(spec).encode(), a, a):
        ovr.write_bytes(raw)
        cal = SessionCalendar.from_pmc('2024-09-25', '2024-10-11', overrides_path=ovr)
        version = _publish_calendar_snapshot(tmp_path, db, cal, overrides_path=ovr)
        with duckdb.connect(str(db), read_only=True) as conn:
            assert conn.execute("SELECT version FROM meta.input_heads WHERE target_table='main.trading_calendar'").fetchone()[0] == version
        assert load_trading_calendar(duckdb_path=db, bindings={}, overrides_path=ovr).calendar_hash == cal.calendar_hash
        versions.append(version)
    assert len(set(versions[:3])) == 3 and versions[3] == versions[2]
