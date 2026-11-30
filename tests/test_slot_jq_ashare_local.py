"""Synthetic parity and PIT boundaries for the local JoinQuant MarketSlot."""

from datetime import date

import duckdb

from market_db_samples import declare_market_db
import numpy as np
import pandas as pd
import pytest

from slots.jq_ashare_local import UniverseDefinition, build_jq_ashare_local
from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed, read_analysis_price_rows
from slots.jq_ashare_local.panel import ASharePanelCatalog, ASharePanelReader
from utils.bars.catalog import BarCatalog
from utils.data_access_config import load_data_access_config
from utils.duckdb_adapter import DuckDBAdapter
from utils.dynamic_stock_pool import DynamicStockPoolManager, StockFilter
from utils.pit import apply_pit_adjustment, normalize_price_money
from utils.price_adjustment import (
    PRICE_SCALE_ATTR,
    ExecutionView,
    PriceScale,
    PriceScaleError,
    SignalView,
    adjust_prices_by_factor,
    resolve_price_scale,
)
from utils.session_calendar import VERIFIED_XSHG
from utils.time_axis import Frequency


FIELDS = ['open', 'high', 'low', 'close', 'volume', 'money', 'factor', 'paused']
DATES = ('2026-01-06', '2026-01-07', '2026-01-08')


@pytest.fixture
def connection(tmp_path):
    with duckdb.connect(str(tmp_path / 'a-share.duckdb')) as conn:
        declare_market_db(conn, 'cn_equity')
        yield conn


def _prices(connection, table, timestamps):
    connection.execute(f'''CREATE TABLE {table} (stock_code VARCHAR, date TIMESTAMP,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE,
        factor DOUBLE, paused BOOLEAN, high_limit DOUBLE, low_limit DOUBLE)''')
    connection.executemany(f'INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', [
        ('A', timestamps[0], 100, 104, 98, 102, 12, 23, 2, False, 110, 90),
        ('A', timestamps[1], 200, 203, 191, 201, 0, 0, 4, True, 220, 180),
        ('A', timestamps[2], 300, 304, 292, 303, 16, 42, 8, False, 330, 270),
        ('B', timestamps[0], 50, 53, 49, 51, 9, 17, 3, False, 55, 45),
        ('B', timestamps[1], None, None, None, None, None, 0, None, True, None, None),
    ])


@pytest.mark.parametrize(('frequency', 'table', 'suffix', 'first', 'second', 'third', 'completion'), [
    ('1d', 'price_data_daily', '', '07:00', '07:00', '07:00', '07:00'),
    ('5m', 'price_data_5m', ' 09:35:00', '01:30', '01:30', '01:30', '01:35'),
])
def test_bar_views_match_adapter_and_hide_unavailable_factors(
    connection, frequency, table, suffix, first, second, third, completion,
):
    _prices(connection, table, [day + suffix for day in DATES])
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1])
    assert slot.calendar.calendar_id == VERIFIED_XSHG
    first, second, third = [pd.Timestamp(f'{day} {clock}Z')
                            for day, clock in zip(DATES, (first, second, third))]
    anchor = pd.Timestamp(f'{DATES[1]} {completion}Z')
    feed = slot.bar_feed
    parsed = Frequency.parse(frequency)
    tables = connection.execute('SHOW TABLES').fetchall()
    legacy = ASharePanelCatalog(connection).resolve(frequency, 'A')
    assert legacy.table_name == table
    with pytest.raises(LookupError, match='Missing frequency'):
        BarCatalog(connection).resolve(frequency, 'A')
    adapter = DuckDBAdapter(duckdb_path=connection.execute('PRAGMA database_list').fetchone()[2],
                            data_bindings={})
    adapter._conn = connection
    original = adapter._fetch_panel(
        load_data_access_config().dataset(table), ['A', 'B'], DATES[0], DATES[1], FIELDS)
    normalized = normalize_price_money(original, source='local', frequency='daily' if frequency == '1d' else '5m')
    expected = apply_pit_adjustment(normalized)
    actual = feed.read_signal_bars(['A', 'B'], parsed, start_utc=first, end_utc=third, as_of_utc=anchor)
    np.testing.assert_allclose(actual[FIELDS].to_numpy(dtype=float), expected[FIELDS].to_numpy(dtype=float),
                               rtol=0, atol=1e-12, equal_nan=True)
    assert actual.session_id.tolist() == [*DATES[:2], *DATES[:2]]
    assert actual.timestamp_utc.tolist() == [first, second, first, second]
    before = feed.read_signal_bars(['A'], parsed, start_utc=first, end_utc=third,
                                   as_of_utc=anchor - pd.Timedelta(microseconds=1))
    assert before.close.tolist() == [102.0]
    narrower = feed.read_signal_bars(['A'], parsed, start_utc=first, end_utc=first, as_of_utc=anchor)
    assert narrower.close.tolist() == [51.0]
    execution = feed.read_execution_bars(['A'], parsed, start_utc=first, end_utc=third)
    assert execution.close.tolist() == [102, 201, 303]
    assert execution.factor.tolist() == [2, 4, 8]
    assert execution.money.tolist() == [23, 0, 42]
    assert connection.execute('SHOW TABLES').fetchall() == tables


def test_calendar_preserves_close_lunch_and_supported_grid_frequencies(connection):
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1])
    day = DATES[0]
    assert slot.calendar.bar_grid('1d', day, day).timestamp_utc.tolist() == [pd.Timestamp(f'{day} 07:00Z')]
    assert len(slot.calendar.bar_grid('30min', day, day)) == 8
    grid = slot.calendar.bar_grid('5m', day, day)
    assert len(grid) == 48
    assert grid.timestamp_utc.iloc[23:25].tolist() == [
        pd.Timestamp(f'{day} 03:25Z'), pd.Timestamp(f'{day} 05:00Z')]


def test_universe_matches_existing_selector_and_blocks_future_membership(connection):
    connection.execute('''CREATE TABLE factor_data AS SELECT
        stock_code, CAST(date AS DATE) AS date, cap AS val_market_cap,
        false AS paused, false AS is_st, false AS is_new_stock
        FROM (VALUES ('A','2026-01-06',1), ('B','2026-01-06',2), ('C','2026-01-06',3),
                     ('A','2026-01-07',2), ('B','2026-01-07',3), ('C','2026-01-07',1),
                     ('A','2026-01-08',1), ('B','2026-01-08',2), ('C','2026-01-08',3))
        AS v(stock_code, date, cap)''')
    connection.execute('''CREATE TABLE index_constituents AS SELECT index_code, stock_code, CAST(date AS DATE) AS date
        FROM (VALUES ('000300.XSHG'), ('000905.XSHG'), ('8841431.WI')) AS i(index_code)
        CROSS JOIN (VALUES ('A','2026-01-06'), ('A','2026-01-07'), ('B','2026-01-07'), ('C','2026-01-07'),
                           ('C','2026-01-08')) AS v(stock_code, date)''')
    definition = UniverseDefinition((StockFilter('val_market_cap', '>=', 2),), sort_by='val_market_cap')
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1], universes={'custom': definition})
    universe = slot.universe
    manager = DynamicStockPoolManager(connection, price_table='price_data_daily', data_bindings={})
    day = pd.Timestamp(DATES[1]).to_pydatetime()
    anchor = pd.Timestamp('2026-01-07 07:00Z')
    for pool, code in [('csi300', '000300.XSHG'), ('csi500', '000905.XSHG'), ('wind_micro', '8841431.WI')]:
        filters = [StockFilter('paused', '==', 0), StockFilter('is_st', '==', 0), StockFilter('index_code', '==', code)]
        if pool == 'wind_micro':
            filters += [StockFilter('is_new_stock', '==', 0),
                        StockFilter('val_market_cap', 'percentile_between', (20, 80))]
        assert universe.resolve_universe(pool, as_of_utc=anchor) == manager._select_stock_pool(day, filters)
    assert universe.resolve_universe('custom', as_of_utc=anchor) == manager._select_stock_pool(
        day, list(definition.filters), sort_by=definition.sort_by)
    assert universe.resolve_universe('csi300', as_of_utc=anchor - pd.Timedelta(seconds=1)) == ['A']
    assert universe.resolve_universe('000300.XSHG', as_of_utc=anchor) == ['A', 'B', 'C']
    assert universe.resolve_active_contract('A', as_of_utc=anchor) == 'A'
    spec = universe.instrument_spec('A')
    assert (spec.asset_class, spec.currency, spec.lot_size, spec.contract_multiplier) == ('equity', 'CNY', 100, 1.)
    connection.execute("CREATE TABLE security_master AS SELECT 'A' stock_code, DATE '2020-01-02' start_date, 200 lot_size")
    spec = universe.instrument_spec('A')
    assert spec.listing_date == date(2020, 1, 2) and spec.lot_size == 200


def test_aux_reads_snapshot_publish_date_and_timestamp_without_lookahead(connection):
    connection.execute("CREATE TABLE factor_data AS SELECT 'A' stock_code, DATE '2026-01-06' date, 1.25 alpha")
    connection.execute("CREATE TABLE valuation_daily AS SELECT 'A' stock_code, DATE '2026-01-06' date, 2.5 pe")
    connection.execute('''CREATE TABLE earnings_forecast_events AS SELECT
        'A' AS stock_code, CAST(pub_date AS DATE) AS pub_date, DATE '2025-12-31' AS report_date, forecast
        FROM (VALUES ('2026-01-05', 10.), ('2026-01-06', 20.), ('2026-01-06', 21.),
                     ('2026-01-08', 999.)) v(pub_date, forecast)''')
    connection.execute('''CREATE TABLE raw_income_statement_events AS SELECT
        'A' code, DATE '2026-01-06' pub_date, 7.5 AS revenue''')
    connection.execute('''CREATE TABLE regime_cninfo_material_litigation_initial_events_v1 AS SELECT
        'A' issuer_stock_code, TIMESTAMP '2026-01-06 03:00' announcement_timestamp, true AS flag''')
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1])
    grid = pd.DataFrame({'instrument_id': ['A'] * 4, 'session_id': [DATES[0]] * 3 + [DATES[1]],
                         'timestamp_utc': pd.to_datetime([
                             '2026-01-06 02:59:59Z', '2026-01-06 03:00:00Z',
                             '2026-01-06 07:00:00Z', '2026-01-07 07:00:00Z'])})
    announcement = 'regime_cninfo_material_litigation_initial_events_v1.flag'
    forecast = 'earnings_forecast_events.forecast'
    financial = 'raw_income_statement_events.revenue'
    result = slot.read_aux_features(grid, features=['alpha', 'valuation_daily.pe', forecast, financial, announcement])
    assert (result.available_at_utc <= result.timestamp_utc).all()
    matches = result.loc[result[forecast].notna()]
    original = connection.execute(
        "SELECT forecast FROM earnings_forecast_events WHERE pub_date < '2026-01-07' ORDER BY pub_date, forecast"
    ).fetchnumpy()['forecast']
    expected = [*([original[0]] * 3), *original[1:]]
    np.testing.assert_allclose(matches[forecast].sort_values(), expected, rtol=0, atol=1e-12, equal_nan=True)
    assert matches.loc[matches.session_id.eq(DATES[1]), 'available_at_utc'].eq(pd.Timestamp('2026-01-06 16:00Z')).all()
    assert result.loc[result[financial].notna(), 'timestamp_utc'].tolist() == [grid.timestamp_utc.iloc[3]]
    assert result.loc[result.alpha.notna(), 'timestamp_utc'].tolist() == [grid.timestamp_utc.iloc[2]]
    assert result.loc[result[announcement].notna(), 'timestamp_utc'].tolist() == grid.timestamp_utc.iloc[1:].tolist()
    assert result['valuation_daily.pe'].dropna().tolist() == [2.5]
    assert slot.read_aux_features(grid, features=['dividend_events.bonus_ratio_rmb']).empty
    categorical = grid.assign(instrument_id=pd.Categorical(grid.instrument_id))
    pd.testing.assert_frame_equal(slot.read_aux_features(categorical, features=[forecast]),
                                  slot.read_aux_features(grid, features=[forecast]))


def test_microstructure_pause_priority_limits_st_and_t_plus_one(connection):
    _prices(connection, 'price_data_daily', DATES)
    connection.execute("UPDATE price_data_daily SET close=high_limit WHERE date='2026-01-06'")
    connection.execute("UPDATE price_data_daily SET close=low_limit WHERE date='2026-01-08'")
    connection.execute("CREATE TABLE all_a_paused_daily AS SELECT 'A' stock_code, DATE '2026-01-07' date, false paused")
    connection.execute("CREATE TABLE regime_all_a_paused_daily_v1 AS SELECT 'A' stock_code, DATE '2026-01-07' date, true paused")
    connection.execute("CREATE TABLE historical_st_daily AS SELECT 'B' stock_code, DATE '2026-01-06' date, true is_st")
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1], commission_bps=2., sell_tax_bps=5.)
    grid = slot.calendar.bar_grid('1d')
    micro = slot.microstructure
    assert micro.tradability_mask(grid, instrument_id='A').tolist() == [False, False, False]
    assert micro.tradability_mask(grid.assign(side='buy'), instrument_id='A').tolist() == [False, False, True]
    assert micro.tradability_mask(grid.assign(side='sell'), instrument_id='A').tolist() == [True, False, False]
    assert not micro.tradability_mask(grid.assign(side='sell', entry_session_id=grid.session_id),
                                      instrument_id='A').any()
    assert not micro.tradability_mask(grid, instrument_id='B').iloc[0]
    connection.execute('DROP TABLE regime_all_a_paused_daily_v1')
    assert micro.tradability_mask(grid.assign(side='buy'), instrument_id='A').tolist() == [False, True, True]
    connection.execute('DROP TABLE all_a_paused_daily')
    assert not micro.tradability_mask(grid.assign(side='buy'), instrument_id='A').iloc[1]
    profile = micro.execution_profile
    assert (profile.entry_price_field, profile.exit_price_field, profile.min_entry_offset_bars,
            profile.exit_adjustment, profile.return_unit, profile.gap_rule, profile.boundary_policy,
            profile.allow_short, profile.commission_bps, profile.sell_tax_bps) == (
                'close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session', False, 2., 5.)


def test_intraday_tradability_uses_minute_price_and_aligned_t_plus_one(connection):
    _prices(connection, 'price_data_daily', DATES)
    _prices(connection, 'price_data_5m', [day + ' 09:35:00' for day in DATES])
    connection.execute("UPDATE price_data_5m SET close=110 WHERE date='2026-01-06 09:35:00'")
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1])
    grid = slot.calendar.bar_grid('5m', DATES[0], DATES[0]).iloc[:1]
    assert not slot.microstructure.tradability_mask(grid.assign(side='buy'), instrument_id='A').iloc[0]
    assert slot.microstructure.tradability_mask(grid.assign(side='sell'), instrument_id='A').iloc[0]
    assert not slot.microstructure.tradability_mask(
        grid.assign(side='sell', entry_session_id=DATES[0]), instrument_id='A').iloc[0]


def test_compatibility_reader_keeps_old_daily_timestamp(connection):
    _prices(connection, 'price_data_daily', DATES)
    daily = ASharePanelReader(connection).read(['A'], '1d')
    assert daily.timestamp_utc.iloc[0] == pd.Timestamp('2026-01-05 16:00Z')
    assert daily.attrs['daily_timestamp_semantics'] == 'local_midnight_day_identifier'


def test_review_future_dividend_cancellation_preserves_implementation_history(connection):
    connection.execute("""CREATE TABLE dividend_events AS SELECT
        'A' stock_code, DATE '2026-01-05' implementation_pub_date,
        DATE '2026-01-06' a_ex_dividend_date, 'cash dividend' implementation_bonusnote,
        NULL::DATE bonus_cancel_pub_date""")
    slot = build_jq_ashare_local(connection, start=DATES[0], end='2026-01-12')
    grid = slot.calendar.bar_grid('1d').assign(instrument_id='A')
    before_cancel = grid.loc[grid.session_id.eq('2026-01-07')]
    note, cancel = ('dividend_events.implementation_bonusnote', 'dividend_events.bonus_cancel_pub_date')
    before = slot.read_aux_features(before_cancel, features=[note])
    assert before[note].tolist() == ['cash dividend']

    connection.execute("UPDATE dividend_events SET bonus_cancel_pub_date = DATE '2026-01-09'")
    pd.testing.assert_frame_equal(slot.read_aux_features(before_cancel, features=[note]), before)
    result = slot.read_aux_features(grid, features=[note, cancel])
    assert result.loc[result[note].notna(), 'session_id'].tolist() == grid.session_id.tolist()
    cancellation = result.loc[result[cancel].notna()]
    assert cancellation.session_id.tolist() == ['2026-01-12']
    assert cancellation.available_at_utc.tolist() == [pd.Timestamp('2026-01-09 16:00Z')]


def test_review_audit_opinion_is_visible_on_activation_day(connection):
    connection.execute("""CREATE TABLE audit_opinion_events AS SELECT
        'A' stock_code, DATE '2026-01-06' pub_date, DATE '2026-01-07' activation_date,
        'unqualified' opinion_type""")
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1])
    grid = slot.calendar.bar_grid('1d', DATES[0], DATES[1]).assign(instrument_id='A')
    feature = 'audit_opinion_events.opinion_type'
    result = slot.read_aux_features(grid, features=[feature])
    assert result.session_id.tolist() == [DATES[1]]
    assert result[feature].tolist() == ['unqualified']


def test_review_industry_uses_last_effective_snapshot_before_grid_start(connection):
    connection.execute("""CREATE TABLE industry_membership AS SELECT
        date::DATE AS date, stock_code, sw_l1_code FROM (VALUES
        ('2026-01-06', 'A', 'I'), ('2026-01-06', 'B', 'II'),
        ('2026-01-08', 'A', 'III')) AS v(date, stock_code, sw_l1_code)""")
    slot = build_jq_ashare_local(connection, start=DATES[1], end=DATES[-1])
    day_grid = slot.calendar.bar_grid('1d')
    minute_grid = slot.calendar.bar_grid('5m', DATES[-1], DATES[-1]).iloc[:1]
    grid = pd.concat([day_grid, minute_grid], ignore_index=True)
    feature = 'industry_membership.sw_l1_code'
    result = slot.read_aux_features(grid.assign(instrument_id='A'), features=[feature])
    assert result.sort_values('timestamp_utc')[feature].tolist() == ['I', 'I', 'III']
    assert result.sort_values('timestamp_utc').available_at_utc.tolist() == pd.to_datetime([
        '2026-01-06 07:00Z', '2026-01-06 07:00Z', '2026-01-08 07:00Z']).tolist()
    dropped = slot.read_aux_features(grid.assign(instrument_id='B'), features=[feature])
    assert dropped.sort_values('timestamp_utc')[feature].tolist() == ['II', 'II']


def test_review_tradability_requires_valid_prices_at_the_requested_frequency(connection):
    _prices(connection, 'price_data_daily', DATES)
    _prices(connection, 'price_data_5m', [day + ' 09:35:00' for day in DATES])
    connection.execute("DELETE FROM price_data_5m WHERE stock_code='B'")
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1])
    daily = slot.calendar.bar_grid('1d', DATES[0], DATES[0])
    minutes = slot.calendar.bar_grid('5m', DATES[0], DATES[0]).iloc[:1]
    micro = slot.microstructure
    assert micro.tradability_mask(daily, instrument_id='B').tolist() == [True]
    assert micro.tradability_mask(daily, instrument_id='absent').tolist() == [False]
    assert micro.tradability_mask(minutes, instrument_id='B').tolist() == [False]
    assert micro.tradability_mask(minutes, instrument_id='A').tolist() == [True]
    invalid = pd.concat([daily, daily, daily], ignore_index=True).assign(close=[0.0, np.inf, np.nan])
    assert micro.tradability_mask(invalid, instrument_id='A').tolist() == [False, False, False]


@pytest.mark.parametrize('factor', [0.2, 1.0, 2.0, 10.0, 100.0])
def test_tradability_mask_decouples_adjusted_close_from_raw_limits(connection, factor):
    """Spec-First I7/I2 (C1-C5): tradability_mask never mixes adjusted close with raw limits."""
    days = ('2026-01-06', '2026-01-07', '2026-01-08', '2026-01-09')
    connection.execute('''CREATE TABLE price_data_daily (stock_code VARCHAR, date TIMESTAMP,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE,
        factor DOUBLE, paused BOOLEAN, high_limit DOUBLE, low_limit DOUBLE)''')
    connection.executemany('INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', [
        ('A', days[0], 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, factor, False, 11.0, 9.0),  # C1: normal
        ('A', days[1], 11.0, 11.0, 10.5, 11.0, 100.0, 1100.0, factor, False, 11.0, 9.0),  # C2: limit-up
        ('A', days[2], 9.0, 9.5, 9.0, 9.0, 100.0, 900.0, factor, False, 11.0, 9.0),      # C3: limit-down
        ('A', days[3], 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, factor, True, 11.0, 9.0),      # C4: paused
    ])
    connection.execute('''CREATE TABLE price_data_5m (stock_code VARCHAR, date TIMESTAMP,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE,
        factor DOUBLE, paused BOOLEAN, high_limit DOUBLE, low_limit DOUBLE)''')
    connection.executemany('INSERT INTO price_data_5m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', [
        ('A', f'{days[0]} 09:35:00', 10.0, 10.5, 9.5, 10.0, 10.0, 100.0, factor, False, 11.0, 9.0),
        ('A', f'{days[1]} 09:35:00', 11.0, 11.0, 10.5, 11.0, 10.0, 110.0, factor, False, 11.0, 9.0),
    ])
    slot = build_jq_ashare_local(connection, start=days[0], end=days[-1])
    micro = slot.microstructure
    grid = slot.calendar.bar_grid('1d').assign(instrument_id='A')
    raw_closes = np.array([10.0, 11.0, 9.0, 10.0])

    # C5a: attrs['price_adjusted']=True without raw_close must fall back to DuckDB raw prices.
    adj_only = grid.assign(close=raw_closes * factor)
    adj_only.attrs['price_adjusted'] = True
    assert micro.tradability_mask(adj_only.assign(side='buy'), instrument_id='A').tolist() == [True, False, True, False]
    assert micro.tradability_mask(adj_only.assign(side='sell'), instrument_id='A').tolist() == [True, True, False, False]

    # C5b: explicit raw_close column isolates raw execution price from adjusted close.
    with_raw = adj_only.assign(raw_close=raw_closes)
    assert micro.tradability_mask(with_raw.assign(side='buy'), instrument_id='A').tolist() == [True, False, True, False]
    assert micro.tradability_mask(with_raw.assign(side='sell'), instrument_id='A').tolist() == [True, True, False, False]

    # C4: invalid adjusted prices (NaN/0/-1) and same-day T+1 sell remain untradable, never masked by DB.
    for bad_close in (np.nan, 0.0, -1.0):
        invalid_adj = adj_only.iloc[[0]].assign(close=bad_close)
        invalid_adj.attrs['price_adjusted'] = True
        assert micro.tradability_mask(invalid_adj.assign(side='buy'), instrument_id='A').tolist() == [False]
        invalid_raw = with_raw.iloc[[0]].assign(close=bad_close)
        assert micro.tradability_mask(invalid_raw.assign(side='buy'), instrument_id='A').tolist() == [False]
    assert micro.tradability_mask(
        adj_only.iloc[[0]].assign(side='sell', entry_session_id=days[0]), instrument_id='A'
    ).tolist() == [False]

    # C5c: PIT-adjusted 5m signal bars passed to tradability_mask resolve raw minute prices.
    sig_5m = slot.bar_feed.read_signal_bars(
        ['A'], Frequency.parse('5m'),
        start_utc=pd.Timestamp(f'{days[0]} 01:30Z'),
        end_utc=pd.Timestamp(f'{days[1]} 01:30Z'),
        as_of_utc=pd.Timestamp(f'{days[1]} 01:35Z'),
    )
    assert sig_5m.attrs['price_adjusted'] is True
    assert micro.tradability_mask(sig_5m.assign(side='buy'), instrument_id='A').tolist() == [True, False]
    assert micro.tradability_mask(sig_5m.assign(side='sell'), instrument_id='A').tolist() == [True, True]


def test_review_signal_validates_only_minute_rows_visible_at_the_anchor(connection):
    labels = [day + ' 09:35:00' for day in DATES]
    _prices(connection, 'price_data_5m', labels)
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[-1])
    frequency = Frequency.parse('5m')
    start = pd.Timestamp(f'{DATES[0]} 01:30Z')
    end = pd.Timestamp(f'{DATES[0]} 07:00Z')
    anchor = pd.Timestamp(f'{DATES[0]} 01:35Z')
    before = slot.bar_feed.read_signal_bars(['A'], frequency, start_utc=start, end_utc=end, as_of_utc=anchor)
    connection.execute("""INSERT INTO price_data_5m SELECT * REPLACE (TIMESTAMP '2026-01-06 14:01' AS date)
        FROM price_data_5m WHERE stock_code='A' AND date=TIMESTAMP '2026-01-06 09:35'""")
    after = slot.bar_feed.read_signal_bars(['A'], frequency, start_utc=start, end_utc=end, as_of_utc=anchor)
    pd.testing.assert_frame_equal(after, before)
    assert after.close.tolist() == [102.0]
    with pytest.raises(ValueError, match='off-grid'):
        slot.bar_feed.read_signal_bars(['A'], frequency, start_utc=start, end_utc=end,
                                       as_of_utc=pd.Timestamp(f'{DATES[0]} 06:01Z'))


def _build_quarterly_financials(net_profit: float = 100.0, cfo: float = 20.0) -> pd.DataFrame:
    rows = []
    for end_dt in pd.date_range('2018-03-31', '2023-12-31', freq='QE'):
        pub_dt = end_dt + pd.Timedelta(days=45)
        rows.append({
            'statement_type': 'income',
            'stock_code': 'A',
            'pub_date': pub_dt,
            'start_date': pd.Timestamp(year=end_dt.year, month=1, day=1),
            'end_date': end_dt,
            'net_profit': net_profit,
            'net_operate_cash_flow': cfo,
            'total_liability': np.nan,
            'total_assets': np.nan,
        })
        rows.append({
            'statement_type': 'balance',
            'stock_code': 'A',
            'pub_date': pub_dt,
            'start_date': end_dt,
            'end_date': end_dt,
            'net_profit': np.nan,
            'net_operate_cash_flow': np.nan,
            'total_liability': 1000.0,
            'total_assets': 2000.0,
        })
    return pd.DataFrame(rows)


def test_quality_features_preserve_same_pub_date_dedup_parity():
    from slots.jq_ashare_local.aux import _quality_features_for_stock

    financials = _build_quarterly_financials(net_profit=100.0, cfo=20.0)
    conflict_end = pd.Timestamp('2020-12-31')
    financials = pd.concat([
        financials,
        pd.DataFrame([{
            'statement_type': 'income',
            'stock_code': 'A',
            'pub_date': conflict_end + pd.Timedelta(days=45),
            'start_date': pd.Timestamp('2020-01-01'),
            'end_date': conflict_end,
            'net_profit': 200.0,
            'net_operate_cash_flow': 40.0,
            'total_liability': np.nan,
            'total_assets': np.nan,
        }]),
    ], ignore_index=True).sort_values(['stock_code', 'pub_date', 'end_date'])
    dividends = pd.DataFrame([
        {
            'stock_code': 'A',
            'report_date': pd.Timestamp(f'{yr}-12-31'),
            'announcement_date': pd.Timestamp(f'{yr + 1}-04-30'),
            'bonus_amount_rmb': 0.005,
            'comparable_dps': 0.1,
        }
        for yr in (2020, 2021, 2022)
    ])
    valuation = pd.DataFrame({'stock_code': ['A'], 'date': [pd.Timestamp('2024-05-31')], 'market_cap': [10.0]})
    industry = pd.DataFrame({'stock_code': ['A'], 'date': [pd.Timestamp('2024-05-31')], 'sw_l1_name': ['Tech']})
    result = _quality_features_for_stock(pd.Timestamp('2024-06-01'), financials, dividends, valuation, industry)
    assert result is not None
    assert result['roe_mean'] == pytest.approx(0.10)
    assert result['roe_change'] == pytest.approx(0.0)
    assert result['cfo_liability'] == pytest.approx(0.02)


def test_quality_features_ignore_nat_dividend_report_date():
    from slots.jq_ashare_local.aux import _quality_features_for_stock

    financials = _build_quarterly_financials(net_profit=100.0, cfo=20.0)
    nat_only_div = pd.DataFrame([{
        'stock_code': 'A',
        'report_date': pd.NaT,
        'announcement_date': pd.Timestamp('2023-05-01'),
        'bonus_amount_rmb': 1.0,
        'comparable_dps': 0.1,
    }])
    valuation = pd.DataFrame({'stock_code': ['A'], 'date': [pd.Timestamp('2024-05-31')], 'market_cap': [10.0]})
    assert _quality_features_for_stock(
        pd.Timestamp('2024-06-01'), financials, nat_only_div, valuation, None,
    ) is None

    valid_div = pd.DataFrame([
        {
            'stock_code': 'A',
            'report_date': pd.Timestamp(f'{yr}-12-31'),
            'announcement_date': pd.Timestamp(f'{yr + 1}-04-30'),
            'bonus_amount_rmb': 0.005,
            'comparable_dps': 0.1,
        }
        for yr in (2020, 2021, 2022)
    ])
    with_nat_div = pd.concat([valid_div, nat_only_div], ignore_index=True)
    assert _quality_features_for_stock(
        pd.Timestamp('2024-06-01'), financials, with_nat_div, valuation, None,
    ) == _quality_features_for_stock(
        pd.Timestamp('2024-06-01'), financials, valid_div, valuation, None,
    )


def test_quality_features_exact_groupby_sum_preserves_payout_boundary(connection):
    from slots.jq_ashare_local.aux import AShareDividendQualityPlugin, _quality_features_for_stock

    financials = _build_quarterly_financials(net_profit=100000.0, cfo=20000.0)
    dividends = pd.DataFrame([
        {
            'stock_code': 'A',
            'report_date': pd.Timestamp(f'{yr}-12-31'),
            'announcement_date': pd.Timestamp(f'{yr + 1}-04-30'),
            'bonus_amount_rmb': 0.1,
            'comparable_dps': 0.01,
        }
        for yr in (2020, 2021, 2022)
        for _ in range(10)
    ])
    valuation = pd.DataFrame({'stock_code': ['A'], 'date': [pd.Timestamp('2024-05-31')], 'market_cap': [10.0]})
    result = _quality_features_for_stock(
        pd.Timestamp('2024-06-01'), financials, dividends, valuation, None,
    )
    assert result is not None
    assert result['payout_mean'] >= 0.10
    assert result['payout_mean'] == float(np.mean([0.1, 0.1, 0.1]))

    connection.register('fin_df', financials)
    connection.execute('CREATE TABLE dividend_quality_financial_events AS SELECT * FROM fin_df')
    div_table = dividends.rename(columns={'announcement_date': 'implementation_pub_date'}).assign(
        board_plan_pub_date=pd.NaT,
        shareholders_plan_pub_date=pd.NaT,
        bonus_type='年度分红',
        bonus_ratio_rmb=0.1,
        dividend_ratio=0.0,
        transfer_ratio=0.0,
    )
    connection.register('div_df', div_table)
    connection.execute('CREATE TABLE dividend_events AS SELECT * FROM div_df')
    connection.execute("CREATE TABLE valuation_daily AS SELECT 'A' stock_code, DATE '2024-06-01' date, 10.0 market_cap")
    connection.execute("CREATE TABLE industry_membership AS SELECT 'A' stock_code, DATE '2024-06-01' date, 'Tech' sw_l1_name")
    filtered, diagnostics = AShareDividendQualityPlugin(connection).filter_universe(
        {'2024-06-01': ['A']},
        config={'enabled': True, 'min_qualified_count': 1, 'min_score_percentile': 0.0},
    )
    assert filtered == {'2024-06-01': ['A']}
    assert diagnostics['eligible_counts']['2024-06-01'] == 1


@pytest.mark.parametrize('paused_value', [True, 1, 1.0])
def test_intraday_tradability_enforces_minute_paused_flag(connection, paused_value):
    """Spec-First I4 (C1): 5m tradability_mask blocks intraday paused bars."""
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler

    day, next_day = DATES[0], DATES[1]
    _prices(connection, 'price_data_daily', DATES)
    connection.execute('''CREATE TABLE price_data_5m (stock_code VARCHAR, date TIMESTAMP,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE,
        factor DOUBLE, paused DOUBLE, high_limit DOUBLE, low_limit DOUBLE)''')
    connection.executemany('INSERT INTO price_data_5m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', [
        ('A', f'{day} 10:25:00', 100.0, 101.0, 99.0, 100.0, 10.0, 1000.0, 2.0, 0.0, 110.0, 90.0),
        ('A', f'{day} 10:30:00', 100.0, 100.0, 100.0, 100.0, 0.0, 0.0, 2.0, float(paused_value), 110.0, 90.0),
        ('A', f'{day} 10:35:00', 101.0, 102.0, 100.0, 101.0, 12.0, 1212.0, 2.0, 0.0, 110.0, 90.0),
        ('A', f'{day} 15:00:00', 101.5, 102.0, 101.0, 101.5, 12.0, 1218.0, 2.0, float(paused_value), 110.0, 90.0),
        ('A', f'{next_day} 09:35:00', 200.0, 203.0, 191.0, 201.0, 12.0, 2412.0, 4.0, 0.0, 220.0, 180.0),
    ])
    connection.execute("UPDATE price_data_daily SET paused=false WHERE stock_code='A'")
    slot = build_jq_ashare_local(connection, start=day, end=next_day)
    micro = slot.microstructure
    minute_grid = slot.calendar.bar_grid('5m', day, day)
    target_ts = pd.to_datetime([f'{day} 02:20Z', f'{day} 02:25Z', f'{day} 02:30Z'])
    sub_grid = minute_grid.loc[minute_grid.timestamp_utc.isin(target_ts)].reset_index(drop=True)
    assert len(sub_grid) == 3

    # 1) Grid without 'paused' column falls back to price_data_5m.paused.
    assert micro.tradability_mask(sub_grid.assign(side='buy'), instrument_id='A').tolist() == [True, False, True]
    assert micro.tradability_mask(sub_grid.assign(side='sell'), instrument_id='A').tolist() == [True, False, True]

    # 1b) B2: Final 5m bar (15:00 local -> timestamp_utc=07:00Z == daily close, bar_timestamp_utc=06:55Z)
    # must check price_data_5m.paused both with and without explicit bar_frequency.
    last_bar_grid = pd.DataFrame({
        'session_id': [day],
        'close': [101.5],
        'timestamp_utc': pd.to_datetime([f'{day} 07:00Z']),
        'bar_timestamp_utc': pd.to_datetime([f'{day} 06:55Z']),
    })
    assert micro.tradability_mask(last_bar_grid.assign(bar_frequency='5m'), instrument_id='A').tolist() == [False]
    assert micro.tradability_mask(last_bar_grid, instrument_id='A').tolist() == [False]
    connection.execute(f"UPDATE price_data_5m SET paused=0.0 WHERE date=TIMESTAMP '{day} 15:00:00'")
    assert micro.tradability_mask(last_bar_grid, instrument_id='A').tolist() == [True]

    # 2) Grid carrying 'paused' column (bool / numeric / NaN) respects paused != 0 / True.
    with_paused = sub_grid.assign(paused=[0, paused_value, np.nan])
    assert micro.tradability_mask(with_paused.assign(side='buy'), instrument_id='A').tolist() == [True, False, True]
    exec_bars = slot.bar_feed.read_execution_bars(
        ['A'], Frequency.parse('5m'), start_utc=target_ts[0], end_utc=target_ts[-1],
    )
    assert micro.tradability_mask(exec_bars.assign(side='buy'), instrument_id='A').tolist() == [True, False, True]

    # 3) UnifiedReturnLabeler 5m path rejects intraday-paused endpoints (bar_frequency='5m').
    labels = UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=True).label(
        ['A'], Frequency.parse('5m'), start_date=day, end_date=next_day, horizons=(1,), entry_offset_bars=0,
    )
    status_map = dict(zip(labels['signal_timestamp'], zip(labels['status'], labels['exclusion_reason'])))
    assert status_map[target_ts[0]] == ('excluded', 'exit_not_tradable')
    assert status_map[target_ts[1]] == ('excluded', 'entry_not_tradable')
    assert status_map[pd.Timestamp(f'{day} 06:55Z')][0] == 'valid'

    # 4) Daily halt override remains authoritative even if 5m paused is False.
    connection.execute(f"CREATE TABLE regime_all_a_paused_daily_v1 AS SELECT 'A' stock_code, DATE '{day}' date, true paused")
    assert micro.tradability_mask(sub_grid.assign(paused=False, side='buy'), instrument_id='A').tolist() == [False, False, False]


@pytest.mark.parametrize('factor', [0.25, 3.5, 12.0])
def test_ashare_feed_exposes_price_scale_and_c2_c4_tradability_guards(connection, factor):
    """Spec-First C2/C4: PriceScale feed separation, cross-scale rejection, and I1 causality."""
    days = ('2026-01-06', '2026-01-07', '2026-01-08')
    connection.execute('''CREATE TABLE price_data_daily (stock_code VARCHAR, date TIMESTAMP,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE,
        factor DOUBLE, paused BOOLEAN, high_limit DOUBLE, low_limit DOUBLE)''')
    connection.executemany('INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', [
        ('A', days[0], 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, factor, False, 11.0, 9.0),
        ('A', days[1], 11.0, 11.0, 10.5, 11.0, 100.0, 1100.0, factor, False, 11.0, 9.0),
        ('A', days[2], 10.0, 10.2, 9.8, 10.0, 100.0, 1000.0, factor, False, 11.0, 9.0),
    ])
    slot = build_jq_ashare_local(connection, start=days[0], end=days[-1])
    feed = slot.bar_feed
    micro = slot.microstructure
    freq = Frequency.parse('1d')
    start_utc = pd.Timestamp(f'{days[0]} 07:00Z')
    end_utc = pd.Timestamp(f'{days[2]} 07:00Z')

    # Feed methods expose explicit PriceScale and typed views.
    exec_bars = feed.read_execution_bars(['A'], freq, start_utc=start_utc, end_utc=end_utc)
    assert exec_bars.attrs[PRICE_SCALE_ATTR] is PriceScale.RAW
    exec_view = feed.read_execution_view(['A'], freq, start_utc=start_utc, end_utc=end_utc)
    assert exec_view.scale is PriceScale.RAW
    assert micro.tradability_mask(
        ExecutionView(exec_view.frame.assign(side='buy'), PriceScale.RAW),
        instrument_id='A',
    ).tolist() == [True, False, True]

    sig_bars = feed.read_signal_bars(['A'], freq, start_utc=start_utc, end_utc=end_utc, as_of_utc=end_utc)
    assert sig_bars.attrs[PRICE_SCALE_ATTR] is PriceScale.BACKWARD_PIT
    sig_view = feed.read_signal_view(['A'], freq, start_utc=start_utc, end_utc=end_utc, as_of_utc=end_utc)
    assert sig_view.scale is PriceScale.BACKWARD_PIT

    analysis_rows = read_analysis_price_rows(
        connection, ['A'], days[0], days[-1],
        table='price_data_daily', date_column='date', instrument_column='stock_code',
    )
    assert analysis_rows.attrs[PRICE_SCALE_ATTR] is PriceScale.FORWARD_FACTOR

    # AShareDailyEvaluationFeed exposes FORWARD_FACTOR pricing alongside RAW ExecutionView.
    pricing = analysis_rows.assign(date=pd.to_datetime(analysis_rows['date'])).set_index(['stock_code', 'date'])['close']
    pricing.index.names = ['asset', 'date']
    pricing.attrs[PRICE_SCALE_ATTR] = PriceScale.FORWARD_FACTOR
    eval_feed = AShareDailyEvaluationFeed(feed, pricing=pricing)
    eval_bars = eval_feed.read_execution_bars(['A'], freq, start_utc=start_utc, end_utc=end_utc)
    assert resolve_price_scale(eval_bars) is PriceScale.FORWARD_FACTOR
    eval_exec_view = eval_feed.read_execution_view(['A'], freq, start_utc=start_utc, end_utc=end_utc)
    assert eval_exec_view.scale is PriceScale.RAW
    assert micro.tradability_mask(
        ExecutionView(eval_exec_view.frame.assign(side='buy'), PriceScale.RAW),
        instrument_id='A',
    ).tolist() == [True, False, True]

    # C2 (I7): SignalView or FORWARD_FACTOR ExecutionView fail closed; cleared attrs never treat adjusted close as RAW.
    adj_exec = adjust_prices_by_factor(exec_bars.copy(), require_factor=True)
    with pytest.raises(PriceScaleError, match='SignalView cannot be passed'):
        micro.tradability_mask(SignalView(adj_exec, PriceScale.FORWARD_FACTOR), instrument_id='A')
    with pytest.raises(PriceScaleError, match='conflicts with frame scale'):
        ExecutionView(adj_exec, PriceScale.RAW)
    with pytest.raises(PriceScaleError, match='requires raw price scale'):
        ExecutionView(adj_exec, PriceScale.FORWARD_FACTOR)

    cleared = adj_exec.copy()
    cleared.attrs = {}
    assert micro.tradability_mask(cleared.assign(side='buy'), instrument_id='A').tolist() == [True, False, True]
    with pytest.raises(ValueError, match='Ambiguous adjusted execution price'):
        micro.tradability_mask(cleared.assign(side='buy', execution_price_field='open'), instrument_id='A')

    # C4 (I1): Perturbing t > T1 factor/close to extreme values does not alter t <= T1 signals or masks.
    t1_utc = pd.Timestamp(f'{days[1]} 07:00Z')
    sig_before = feed.read_signal_bars(['A'], freq, start_utc=start_utc, end_utc=t1_utc, as_of_utc=t1_utc)
    mask_before = micro.tradability_mask(exec_bars.iloc[:2].assign(side='buy'), instrument_id='A')
    connection.execute(f"UPDATE price_data_daily SET factor=1e4, close=1e4 WHERE date='{days[2]}'")
    sig_after = feed.read_signal_bars(['A'], freq, start_utc=start_utc, end_utc=t1_utc, as_of_utc=t1_utc)
    exec_after = feed.read_execution_bars(['A'], freq, start_utc=start_utc, end_utc=t1_utc)
    mask_after = micro.tradability_mask(exec_after.assign(side='buy'), instrument_id='A')
    pd.testing.assert_frame_equal(sig_before, sig_after, check_exact=True)
    pd.testing.assert_series_equal(mask_before, mask_after, check_exact=True)


def test_daily_evaluation_pricing_missing_scale(connection):
    """Gate 1 B1: AShareDailyEvaluationFeed never certifies untagged pricing as RAW."""
    day = '2026-01-06'
    connection.execute('''CREATE TABLE price_data_daily (
        stock_code VARCHAR, date DATE, close DOUBLE, factor DOUBLE,
        high_limit DOUBLE, low_limit DOUBLE, paused BOOLEAN)''')
    connection.execute("INSERT INTO price_data_daily VALUES ('A', '2026-01-06', 10, 3.5, 11, 9, false)")
    slot = build_jq_ashare_local(connection, start=day, end=day)
    idx = pd.MultiIndex.from_tuples([('A', pd.Timestamp(day))], names=['asset', 'date'])
    pricing = pd.Series([35.0], index=idx)
    pricing.attrs = {}
    feed = AShareDailyEvaluationFeed(slot.bar_feed, pricing=pricing)
    ts = pd.Timestamp(f'{day} 07:00Z')

    eval_bars = feed.read_execution_bars(['A'], Frequency.parse('1d'), start_utc=ts, end_utc=ts)
    assert resolve_price_scale(eval_bars) is None
    assert eval_bars['raw_close'].tolist() == [10.0]

    view = feed.read_execution_view(['A'], Frequency.parse('1d'), start_utc=ts, end_utc=ts)
    assert view.scale is PriceScale.RAW
    assert view.frame.close.tolist() == [10.0]
    assert slot.microstructure.tradability_mask(view, instrument_id='A').tolist() == [True]

    # Without a backing raw table, missing scale fails closed on ExecutionView construction.
    no_raw_feed = AShareDailyEvaluationFeed(slot.bar_feed, pricing=pricing, source_table='missing_daily_table')
    connection.execute('DROP TABLE price_data_daily')
    with pytest.raises(PriceScaleError, match='require'):
        no_raw_feed.read_execution_view(['A'], Frequency.parse('1d'), start_utc=ts, end_utc=ts)


def test_resolve_ashare_path_profile_uses_read_only_facade_and_bindings(tmp_path, monkeypatch):
    import json
    from slots.jq_ashare_local.panel import resolve_ashare_path_profile
    from utils.data_store import migrate_table

    source_db = tmp_path / 'source.duckdb'
    live_db = tmp_path / 'input.duckdb'
    unbound_db = tmp_path / 'unbound.duckdb'
    with duckdb.connect(str(source_db)) as conn:
        expected_profile = declare_market_db(conn, 'cn_equity')
        _prices(conn, 'price_data_daily', [day for day in DATES])
    with duckdb.connect(str(unbound_db)):
        pass
    refs = {
        table: migrate_table(source_db, live_db, table, role='input', execute=True)['ref']
        for table in ('market_db_profile', 'price_data_daily')
    }
    source_db.unlink()
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'input_db': str(live_db), 'inputs': refs}))

    resolved = resolve_ashare_path_profile(live_db)
    assert resolved == expected_profile
    # Probe closes its handle cleanly without leaking an open connection.
    duckdb.connect(str(live_db), read_only=False).close()

    with pytest.raises(ValueError, match='no frozen binding'):
        resolve_ashare_path_profile(unbound_db)
