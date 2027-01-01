"""Synthetic parity and PIT boundaries for the local JoinQuant MarketSlot."""

from datetime import date
import sys

import duckdb

from market_db_samples import declare_market_db
import numpy as np
import pandas as pd
import pytest

from slots.jq_ashare_local import UniverseDefinition, build_jq_ashare_local
from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed, read_analysis_price_rows
from utils.jq_ashare_local.panel import ASharePanelCatalog, ASharePanelReader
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
    tag_price_scale,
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
    from utils.jq_ashare_local.aux_features import _quality_features_for_stock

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
    from utils.jq_ashare_local.aux_features import _quality_features_for_stock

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
    from utils.jq_ashare_local.aux_features import AShareDividendQualityPlugin, _quality_features_for_stock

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
    from utils.jq_ashare_local.panel import resolve_ashare_path_profile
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


_LEGACY_AUX_TABLES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    **{
        table: ('session_close', ('date',), ('stock_code',))
        for table in (
            'factor_data', 'valuation_daily', 'style_factor_exposure',
            'money_flow_daily', 'northbound_holding_daily', 'margin_trading_daily', 'billboard_events',
        )
    },
    **{
        table: ('published', ('pub_date',), ('stock_code',))
        for table in (
            'earnings_forecast_events', 'dividend_quality_financial_events', 'earned_equity_financial_events',
            'statutory_cash_claim_events', 'fund_portfolio_stock_events', 'shareholder_structure',
            'capital_change_events', 'holder_num', 'shares_pledge_events', 'shares_frozen_events',
            'shareholder_share_change_events', 'shareholder_top10_events',
        )
    },
    **{
        table: ('published', ('pub_date',), ('code', 'stock_code'))
        for table in (
            'raw_financial_statements', 'raw_income_statement_events', 'raw_balance_statement_events',
            'raw_cashflow_statement_events', 'listing_compliance_status_events',
        )
    },
    'industry_membership': ('snapshot_close', ('date',), ('stock_code',)),
    'index_price_daily': ('session_close', ('date',), ('index_code',)),
    'audit_opinion_events': ('effective', ('activation_date',), ('stock_code',)),
    'locked_shares_events': ('published', ('date',), ('stock_code',)),
}

_LEGACY_DIVIDEND_FIELDS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    **{
        field: ('published', (clock,), ('stock_code',))
        for clock, fields in (
            ('board_plan_pub_date', ('board_plan_pub_date', 'board_plan_bonusnote')),
            ('shareholders_plan_pub_date', ('shareholders_plan_pub_date', 'shareholders_plan_bonusnote')),
            (
                'implementation_pub_date',
                ('implementation_pub_date', 'implementation_bonusnote', 'a_registration_date', 'a_bonus_date'),
            ),
            ('bonus_cancel_pub_date', ('bonus_cancel_pub_date',)),
        )
        for field in fields
    },
    'plan_progress': (
        'published',
        (
            'a_ex_dividend_date', 'board_plan_pub_date', 'shareholders_plan_pub_date',
            'implementation_pub_date', 'bonus_cancel_pub_date',
        ),
        ('stock_code',),
    ),
    'bonus_amount_rmb': ('published', ('a_ex_dividend_date', 'implementation_pub_date'), ('stock_code',)),
    'bonus_ratio_rmb': ('published', ('a_ex_dividend_date', 'implementation_pub_date'), ('stock_code',)),
}

_LEGACY_REGIME_PREFIXES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    'regime_cninfo_': ('utc', ('announcement_timestamp',), ('issuer_stock_code',)),
    'regime_csrc_': ('local', ('publication_timestamp',), ('issuer_stock_code',)),
    'regime_exchange_': ('local', ('publication_timestamp',), ('issuer_stock_code',)),
}


@pytest.mark.parametrize('table,expected', sorted(_LEGACY_AUX_TABLES.items()))
def test_ce1_legacy_aux_tables_match_manifest_source(table: str, expected: tuple[str, tuple[str, ...], tuple[str, ...]]):
    from utils.jq_ashare_local import aux_features as aux

    spec = aux._source(table, 'value')
    assert (spec.clock, spec.columns, spec.instrument) == expected
    mapped = aux._TABLES[table]
    assert (mapped.clock, mapped.columns, mapped.instrument) == expected


@pytest.mark.parametrize(
    'table,field_name,expected',
    [
        *[('dividend_events', f, exp) for f, exp in sorted(_LEGACY_DIVIDEND_FIELDS.items())],
        *[(f'{prefix}synthetic_event_v1', 'flag', exp) for prefix, exp in sorted(_LEGACY_REGIME_PREFIXES.items())],
    ],
)
def test_ce1_dividend_and_regime_prefix_clocks_match_legacy(
    table: str, field_name: str, expected: tuple[str, tuple[str, ...], tuple[str, ...]],
):
    from utils.jq_ashare_local import aux_features as aux

    spec = aux._source(table, field_name)
    assert (spec.clock, spec.columns, spec.instrument) == expected


def test_ce1_readonly_tables_undeclared_rejection_and_new_table_discovery(connection, monkeypatch):
    from utils.jq_ashare_local import aux_features as aux
    from utils.slots.datasets import DatasetManifest

    with pytest.raises(TypeError):
        aux._TABLES['injected_table'] = aux._TABLES['factor_data']  # type: ignore[index]
    for bad_table in ('undeclared_aux_table', 'regime_unknown_prefix_v1', 'security_master', 'corporate_restructuring_events'):
        with pytest.raises(ValueError, match=f'Unsupported A-share auxiliary table {bad_table!r}'):
            aux._source(bad_table, 'val')

    # B1: current-state write-side table security_master must fail closed on read_aux_features(['security_master.end_date']).
    connection.execute("CREATE TABLE security_master AS SELECT 'A' stock_code, DATE '2025-01-01' start_date, DATE '2026-12-31' end_date")
    slot = build_jq_ashare_local(connection, start=DATES[0], end=DATES[0])
    grid = slot.calendar.bar_grid('1d', DATES[0], DATES[0]).assign(instrument_id='A')
    with pytest.raises(ValueError, match='Unsupported A-share auxiliary table'):
        slot.read_aux_features(grid, features=['security_master.end_date'])

    custom_manifest = DatasetManifest.from_mapping({
        'schema_version': 1,
        'slot_id': 'jq_ashare_local',
        'datasets': {
            'write_only_ds': {
                'table': 'write_only_events',
                'role': 'input',
                'source': 'jq_research',
                'clock': {'kind': 'published', 'columns': ['pub_date'], 'instrument': ['stock_code']},
            },
            'brand_new_aux': {
                'table': 'brand_new_aux_events',
                'role': 'input',
                'source': 'jq_research',
                'aux_read': True,
                'aux_fields': ['safe_metric'],
                'clock': {'kind': 'published', 'columns': ['pub_date'], 'instrument': ['stock_code']},
            },
            'new_snapshot': {
                'table': 'new_snapshot',
                'role': 'input',
                'source': 'synthetic',
                'aux_read': True,
                'clock': {'kind': 'snapshot_close', 'columns': ['date'], 'instrument': ['stock_code']},
            },
        },
    })
    registry = aux._registry_from_manifest(custom_manifest)
    assert 'write_only_events' not in registry.tables
    assert registry.tables['brand_new_aux_events'] == aux._FeatureTable('published', ('pub_date',), ('stock_code',))
    monkeypatch.setattr(aux, '_TABLES', registry.tables)
    monkeypatch.setattr(aux, '_FIELD_CLOCKS', registry.field_clocks)
    monkeypatch.setattr(aux, '_ALLOWED_FIELDS', registry.allowed_fields)
    assert aux._source('brand_new_aux_events', 'safe_metric') == aux._FeatureTable('published', ('pub_date',), ('stock_code',))
    with pytest.raises(ValueError, match='Unsupported A-share auxiliary field'):
        aux._source('brand_new_aux_events', 'unsafe_end_date')

    # B2: manifest-declared snapshot_close table reads from its own table rather than industry_membership.
    for tbl, val in (('new_snapshot', 42), ('industry_membership', 9)):
        connection.execute(f"CREATE TABLE {tbl} AS SELECT 'A' stock_code, DATE '2026-01-06' date, {val} metric")
    out = slot.read_aux_features(grid, features=['new_snapshot.metric'])
    assert out['new_snapshot.metric'].tolist() == [42]


def test_ce2_aux_features_i1_prefix_invariance_across_all_clocks(connection):
    """Spec-First I1 (CE-2/B3): physical DELETE truncation and extreme/NULL perturbation never alter t <= T1."""
    days = ('2026-01-05', '2026-01-06', '2026-01-07', '2026-01-08', '2026-01-09')
    connection.execute('''CREATE TABLE factor_data AS SELECT stock_code, date, alpha::DOUBLE AS alpha FROM (VALUES
        ('A', DATE '2026-01-05', 1.1), ('A', DATE '2026-01-06', 1.2), ('A', DATE '2026-01-07', 1.3),
        ('A', DATE '2026-01-08', 1.4), ('A', DATE '2026-01-09', 1.5),
        ('B', DATE '2026-01-05', 2.1), ('B', DATE '2026-01-07', 2.3), ('B', DATE '2026-01-08', 2.4)
    ) v(stock_code, date, alpha)''')
    connection.execute('''CREATE TABLE earnings_forecast_events AS SELECT stock_code, pub_date, forecast::DOUBLE AS forecast FROM (VALUES
        ('A', DATE '2026-01-04', 10.0), ('A', DATE '2026-01-06', 20.0),
        ('A', DATE '2026-01-07', 30.0), ('B', DATE '2026-01-05', 40.0)
    ) v(stock_code, pub_date, forecast)''')
    connection.execute('''CREATE TABLE dividend_events AS SELECT
        stock_code, board_plan_pub_date, a_ex_dividend_date, implementation_pub_date,
        bonus_amount_rmb::DOUBLE AS bonus_amount_rmb, board_plan_bonusnote FROM (VALUES
        ('A', DATE '2026-01-05', DATE '2026-01-05', DATE '2026-01-06', 0.5, 'board_a'),
        ('A', DATE '2026-01-07', DATE '2026-01-08', DATE '2026-01-08', 0.9, 'board_future')
    ) v(stock_code, board_plan_pub_date, a_ex_dividend_date, implementation_pub_date, bonus_amount_rmb, board_plan_bonusnote)''')
    connection.execute('''CREATE TABLE audit_opinion_events AS SELECT * FROM (VALUES
        ('A', DATE '2026-01-05', DATE '2026-01-06', 'unqualified'),
        ('A', DATE '2026-01-07', DATE '2026-01-08', 'qualified')
    ) v(stock_code, pub_date, activation_date, opinion_type)''')
    connection.execute('''CREATE TABLE industry_membership AS SELECT * FROM (VALUES
        (DATE '2026-01-05', 'A', 'IND_1'), (DATE '2026-01-07', 'A', 'IND_2'), (DATE '2026-01-08', 'A', 'IND_3'),
        (DATE '2026-01-05', 'B', 'IND_B1')
    ) v(date, stock_code, sw_l1_code)''')
    connection.execute('''CREATE TABLE regime_cninfo_material_litigation_initial_events_v1 AS SELECT
        issuer_stock_code, announcement_timestamp, flag::DOUBLE AS flag FROM (VALUES
        ('A', TIMESTAMP '2026-01-06 02:00:00', 1.0),
        ('A', TIMESTAMP '2026-01-07 06:00:00', 2.0),
        ('B', TIMESTAMP '2026-01-08 01:00:00', 3.0)
    ) v(issuer_stock_code, announcement_timestamp, flag)''')
    connection.execute('''CREATE TABLE regime_csrc_issuer_penalty_events_v1 AS SELECT
        issuer_stock_code, publication_timestamp, penalty_flag::DOUBLE AS penalty_flag FROM (VALUES
        ('A', TIMESTAMP '2026-01-06 10:00:00', 10.0),
        ('A', TIMESTAMP '2026-01-07 15:00:00', 20.0)
    ) v(issuer_stock_code, publication_timestamp, penalty_flag)''')

    slot = build_jq_ashare_local(connection, start=days[0], end=days[-1])
    daily_grid = slot.calendar.bar_grid('1d', days[0], days[-1])
    intraday_grid = slot.calendar.bar_grid('5m', '2026-01-07', '2026-01-07').iloc[[12, 23, 24]]
    base_grid = pd.concat([daily_grid, intraday_grid], ignore_index=True).drop_duplicates(subset=['timestamp_utc'])
    full_grid = base_grid.merge(pd.DataFrame({'instrument_id': ['A', 'B']}), how='cross')

    features = [
        'alpha',
        'earnings_forecast_events.forecast',
        'dividend_events.bonus_amount_rmb',
        'dividend_events.board_plan_bonusnote',
        'audit_opinion_events.opinion_type',
        'industry_membership.sw_l1_code',
        'regime_cninfo_material_litigation_initial_events_v1.flag',
        'regime_csrc_issuer_penalty_events_v1.penalty_flag',
    ]

    def _canonical(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_values(['instrument_id', 'timestamp_utc', 'available_at_utc']).reset_index(drop=True)

    full_before = slot.read_aux_features(full_grid, features=features)
    assert (full_before['available_at_utc'] <= full_before['timestamp_utc']).all()
    for feat in features:
        assert full_before[feat].notna().any(), f'{feat} had no non-null historical observation'

    # Per-cutoff physical DELETE (availability > T1) and extreme/NULL perturbation rules.
    cutoff_specs = (
        (
            pd.Timestamp('2026-01-06 07:00:00Z'),
            (
                "DELETE FROM factor_data WHERE date > DATE '2026-01-06'",
                "DELETE FROM earnings_forecast_events WHERE pub_date >= DATE '2026-01-06'",
                "DELETE FROM dividend_events WHERE board_plan_pub_date >= DATE '2026-01-06'",
                "DELETE FROM audit_opinion_events WHERE activation_date > DATE '2026-01-06'",
                "DELETE FROM industry_membership WHERE date > DATE '2026-01-06'",
                "DELETE FROM regime_cninfo_material_litigation_initial_events_v1 WHERE announcement_timestamp > TIMESTAMP '2026-01-06 07:00:00'",
                "DELETE FROM regime_csrc_issuer_penalty_events_v1 WHERE publication_timestamp > TIMESTAMP '2026-01-06 15:00:00'",
            ),
            (
                "UPDATE factor_data SET alpha = 1e6 WHERE date > DATE '2026-01-06' AND stock_code = 'A'",
                "UPDATE factor_data SET alpha = NULL WHERE date > DATE '2026-01-06' AND stock_code = 'B'",
                "INSERT INTO factor_data VALUES ('B', DATE '2026-01-09', NULL)",
                "UPDATE earnings_forecast_events SET forecast = 1e6 WHERE pub_date >= DATE '2026-01-06'",
                "UPDATE dividend_events SET bonus_amount_rmb = NULL, board_plan_bonusnote = 'EXTREME' WHERE board_plan_pub_date >= DATE '2026-01-06'",
                "UPDATE audit_opinion_events SET opinion_type = 'EXTREME' WHERE activation_date > DATE '2026-01-06'",
                "UPDATE industry_membership SET sw_l1_code = 'EXTREME' WHERE date > DATE '2026-01-06'",
                "UPDATE regime_cninfo_material_litigation_initial_events_v1 SET flag = 1e6 WHERE announcement_timestamp > TIMESTAMP '2026-01-06 07:00:00'",
                "UPDATE regime_csrc_issuer_penalty_events_v1 SET penalty_flag = 1e6 WHERE publication_timestamp > TIMESTAMP '2026-01-06 15:00:00'",
            ),
        ),
        (
            pd.Timestamp('2026-01-07 02:30:00Z'),
            (
                "DELETE FROM factor_data WHERE date >= DATE '2026-01-07'",
                "DELETE FROM earnings_forecast_events WHERE pub_date >= DATE '2026-01-07'",
                "DELETE FROM dividend_events WHERE board_plan_pub_date >= DATE '2026-01-07'",
                "DELETE FROM audit_opinion_events WHERE activation_date > DATE '2026-01-07'",
                "DELETE FROM industry_membership WHERE date >= DATE '2026-01-07'",
                "DELETE FROM regime_cninfo_material_litigation_initial_events_v1 WHERE announcement_timestamp > TIMESTAMP '2026-01-07 02:30:00'",
                "DELETE FROM regime_csrc_issuer_penalty_events_v1 WHERE publication_timestamp > TIMESTAMP '2026-01-07 10:30:00'",
            ),
            (
                "UPDATE factor_data SET alpha = 1e6 WHERE date >= DATE '2026-01-07' AND stock_code = 'A'",
                "UPDATE factor_data SET alpha = NULL WHERE date >= DATE '2026-01-07' AND stock_code = 'B'",
                "INSERT INTO factor_data VALUES ('B', DATE '2026-01-09', NULL)",
                "UPDATE earnings_forecast_events SET forecast = 1e6 WHERE pub_date >= DATE '2026-01-07'",
                "UPDATE dividend_events SET bonus_amount_rmb = NULL, board_plan_bonusnote = 'EXTREME' WHERE board_plan_pub_date >= DATE '2026-01-07'",
                "UPDATE audit_opinion_events SET opinion_type = 'EXTREME' WHERE activation_date > DATE '2026-01-07'",
                "UPDATE industry_membership SET sw_l1_code = 'EXTREME' WHERE date >= DATE '2026-01-07'",
                "UPDATE regime_cninfo_material_litigation_initial_events_v1 SET flag = 1e6 WHERE announcement_timestamp > TIMESTAMP '2026-01-07 02:30:00'",
                "UPDATE regime_csrc_issuer_penalty_events_v1 SET penalty_flag = 1e6 WHERE publication_timestamp > TIMESTAMP '2026-01-07 10:30:00'",
            ),
        ),
    )

    for t1, delete_stmts, perturb_stmts in cutoff_specs:
        prefix_grid = full_grid.loc[full_grid['timestamp_utc'] <= t1].copy()
        baseline = _canonical(full_before.loc[full_before['timestamp_utc'] <= t1])
        pd.testing.assert_frame_equal(_canonical(slot.read_aux_features(prefix_grid, features=features)), baseline, check_exact=True)

        for stmts in (perturb_stmts, delete_stmts):
            connection.begin()
            try:
                for stmt in stmts:
                    connection.execute(stmt)
                prefix_out = _canonical(slot.read_aux_features(prefix_grid, features=features))
                full_out = slot.read_aux_features(full_grid, features=features)
                assert (full_out['available_at_utc'] <= full_out['timestamp_utc']).all()
                pd.testing.assert_frame_equal(prefix_out, baseline, check_exact=True)
                pd.testing.assert_frame_equal(_canonical(full_out.loc[full_out['timestamp_utc'] <= t1]), baseline, check_exact=True)
            finally:
                connection.rollback()

    # Effective clock fallback to pub_date when activation_date is absent: verify both perturbation and physical DELETE.
    connection.execute("CREATE OR REPLACE TABLE audit_opinion_events AS SELECT 'A' stock_code, DATE '2026-01-05' pub_date, 'fallback_ok' opinion_type")
    connection.execute("INSERT INTO audit_opinion_events VALUES ('A', DATE '2026-01-07', 'fallback_future')")
    t1_fb = pd.Timestamp('2026-01-06 07:00:00Z')
    fb_grid = full_grid.loc[full_grid['instrument_id'].eq('A') & full_grid['timestamp_utc'].le(t1_fb)].copy()
    fb_before = _canonical(slot.read_aux_features(fb_grid, features=['audit_opinion_events.opinion_type']))
    assert fb_before['audit_opinion_events.opinion_type'].tolist() == ['fallback_ok']
    assert fb_before['available_at_utc'].tolist() == [pd.Timestamp('2026-01-05 16:00:00Z')]
    for stmt in (
        "UPDATE audit_opinion_events SET opinion_type = 'fallback_perturbed' WHERE pub_date >= DATE '2026-01-06'",
        "DELETE FROM audit_opinion_events WHERE pub_date >= DATE '2026-01-06'",
    ):
        connection.execute(stmt)
        pd.testing.assert_frame_equal(
            _canonical(slot.read_aux_features(fb_grid, features=['audit_opinion_events.opinion_type'])),
            fb_before,
            check_exact=True,
        )


def test_ce3_aux_features_i2_calendar_consistency_across_holidays(connection):
    """Spec-First I2 (CE-3): session_close and snapshot_close emit zero ghost bars across holidays/weekends."""
    start, end = '2025-12-30', '2026-01-12'
    connection.execute('''CREATE TABLE factor_data AS SELECT stock_code, date, alpha::DOUBLE AS alpha FROM (VALUES
        ('A', DATE '2025-12-31', 10.0),
        ('A', DATE '2026-01-01', 9999.0),
        ('A', DATE '2026-01-05', 20.0),
        ('A', DATE '2026-01-10', 8888.0),
        ('A', DATE '2026-01-12', 30.0)
    ) v(stock_code, date, alpha)''')
    connection.execute('''CREATE TABLE industry_membership AS SELECT * FROM (VALUES
        (DATE '2025-12-30', 'A', 'PRE_HOLIDAY'),
        (DATE '2026-01-01', 'A', 'GHOST_HOLIDAY'),
        (DATE '2026-01-05', 'A', 'POST_HOLIDAY'),
        (DATE '2026-01-10', 'A', 'GHOST_WEEKEND')
    ) v(date, stock_code, sw_l1_code)''')

    slot = build_jq_ashare_local(connection, start=start, end=end)
    valid_sessions = {s.strftime('%Y-%m-%d') for s in slot.calendar.sessions()}
    assert {'2026-01-01', '2026-01-02', '2026-01-03', '2026-01-04', '2026-01-10', '2026-01-11'}.isdisjoint(valid_sessions)

    daily = slot.calendar.bar_grid('1d', start, end)
    morning_open_post_holiday = slot.calendar.bar_grid('5m', '2026-01-05', '2026-01-05').iloc[[0]]
    morning_open_monday = slot.calendar.bar_grid('5m', '2026-01-12', '2026-01-12').iloc[[0]]
    grid = pd.concat([daily, morning_open_post_holiday, morning_open_monday], ignore_index=True).assign(instrument_id='A')

    result = slot.read_aux_features(grid, features=['alpha', 'industry_membership.sw_l1_code'])
    assert set(result['session_id']).issubset(valid_sessions)
    assert not result['alpha'].isin([9999.0, 8888.0]).any()
    assert not result['industry_membership.sw_l1_code'].isin(['GHOST_HOLIDAY', 'GHOST_WEEKEND']).any()

    # Post-holiday morning (01:30Z) must NOT leak 2026-01-05 session_close alpha or POST_HOLIDAY snapshot.
    morning_ts = morning_open_post_holiday['timestamp_utc'].iloc[0]
    morning_rows = result.loc[result['timestamp_utc'].eq(morning_ts)]
    assert morning_rows['alpha'].dropna().empty
    assert morning_rows['industry_membership.sw_l1_code'].dropna().tolist() == ['PRE_HOLIDAY']
    assert morning_rows.loc[
        morning_rows['industry_membership.sw_l1_code'].notna(), 'available_at_utc'
    ].tolist() == [pd.Timestamp('2025-12-30 07:00:00Z')]

    # Post-holiday close (07:00Z) unlocks both 2026-01-05 alpha and POST_HOLIDAY snapshot.
    close_ts = pd.Timestamp('2026-01-05 07:00:00Z')
    close_rows = result.loc[result['timestamp_utc'].eq(close_ts)]
    assert close_rows['alpha'].dropna().tolist() == [20.0]
    assert close_rows['industry_membership.sw_l1_code'].dropna().tolist() == ['POST_HOLIDAY']

    # Even when the slot starts right after the holiday, a valid pre-holiday snapshot resolves accurately.
    connection.execute("DELETE FROM industry_membership WHERE date = DATE '2026-01-01'")
    post_only_slot = build_jq_ashare_local(connection, start='2026-01-05', end='2026-01-06')
    post_morning = post_only_slot.calendar.bar_grid('5m', '2026-01-05', '2026-01-05').iloc[[0]].assign(instrument_id='A')
    carried = post_only_slot.read_aux_features(post_morning, features=['industry_membership.sw_l1_code'])
    assert carried['industry_membership.sw_l1_code'].tolist() == ['PRE_HOLIDAY']
    assert carried['available_at_utc'].tolist() == [pd.Timestamp('2025-12-30 07:00:00Z')]


def test_ce4_missing_manifest_falls_back_to_public_clocks_and_prefers_package_root(connection, monkeypatch, tmp_path):
    """CB-2 / M11: missing datasets.yaml or datasets module falls back to minimal public clocks; cwd decoy is ignored."""
    from utils.jq_ashare_local import aux_features as aux

    empty_root = tmp_path / 'stripped_public_pkg'
    empty_root.mkdir()
    decoy_cwd = tmp_path / 'cwd_decoy'
    decoy_dir = decoy_cwd / 'slots' / 'jq_ashare_local'
    decoy_dir.mkdir(parents=True)
    (decoy_dir / 'datasets.yaml').write_text(
        'schema_version: 1\nslot_id: jq_ashare_local\ndatasets:\n'
        '  shadow_only:\n    table: shadow_only_table\n    role: input\n    source: shadow\n'
        '    aux_read: true\n    clock: {kind: utc, columns: [ts]}\n',
        encoding='utf-8',
    )
    monkeypatch.chdir(decoy_cwd)

    # Default loading prefers package_root over cwd decoy, retaining the authoritative private manifest.
    pkg_registry = aux._load_clock_registry()
    assert pkg_registry.fallback_used is True
    assert 'shadow_only_table' not in pkg_registry.tables

    # Missing datasets.yaml at package_root smoothly falls back to the 28 public tables + dividend_events + 3 prefixes,
    # even when utils.slots.datasets is absent in a stripped public tree.
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, 'utils.slots.datasets', None)
        fallback_registry = aux._load_clock_registry(repo_root=empty_root, package_root=empty_root)
    assert fallback_registry.fallback_used is True
    for table, expected in _LEGACY_AUX_TABLES.items():
        mapped = fallback_registry.tables[table]
        assert (mapped.clock, mapped.columns, mapped.instrument) == expected
    assert len(fallback_registry.tables) == len(_LEGACY_AUX_TABLES) + 1  # + dividend_events
    assert set(fallback_registry.prefix_rules) == set(_LEGACY_REGIME_PREFIXES)

    # When private datasets.yaml exists, missing utils.slots.datasets must fail loudly rather than silently downgrading.
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, 'utils.slots.datasets', None)
        with pytest.raises(ModuleNotFoundError, match='utils\\.slots\\.datasets'):
            aux._load_clock_registry(repo_root=decoy_cwd, package_root=decoy_cwd)

    monkeypatch.setattr(aux, '_TABLES', fallback_registry.tables)
    monkeypatch.setattr(aux, '_FIELD_CLOCKS', fallback_registry.field_clocks)
    monkeypatch.setattr(aux, '_ALLOWED_FIELDS', fallback_registry.allowed_fields)
    monkeypatch.setattr(aux, '_REGIME_TABLES', fallback_registry.prefix_rules)
    monkeypatch.setattr(aux, '_PREFIX_ORDER', fallback_registry.prefix_order)

    assert aux._source('valuation_daily', 'pe_ratio') == aux._FeatureTable('session_close', ('date',))
    assert aux._source('dividend_events', 'board_plan_pub_date') == aux._FeatureTable('published', ('board_plan_pub_date',))
    assert aux._source('dividend_events', 'bonus_amount_rmb') == aux._FeatureTable('published', ('a_ex_dividend_date', 'implementation_pub_date'))
    assert aux._source('regime_cninfo_test', 'flag') == aux._FeatureTable('utc', ('announcement_timestamp',), ('issuer_stock_code',))
    for private_or_unknown in ('security_master', 'corporate_restructuring_events', 'undeclared_aux_table', 'shadow_only_table'):
        with pytest.raises(ValueError, match=f'Unsupported A-share auxiliary table {private_or_unknown!r}'):
            aux._source(private_or_unknown, 'val')


_DAILY_DDL = 'CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)'


def _seed_daily_slot(conn, start, end, row_list, extra_sql=()):
    declare_market_db(conn, 'cn_equity')
    conn.execute(_DAILY_DDL)
    conn.executemany('INSERT INTO price_data_daily VALUES (?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', row_list)
    for sql in extra_sql:
        conn.execute(sql)
    return build_jq_ashare_local(conn, start=start, end=end)


def test_microstructure_table_columns_cache_and_dynamic_alter(tmp_path):
    """CE-4: table_columns caches inside schema_cache on read-only connections and sees ALTER TABLE on writable ones."""
    from utils.jq_ashare_local.microstructure import AShareMicrostructure
    from utils.bars.catalog import schema_cache
    from utils.session_calendar import SessionCalendar

    db_path = tmp_path / 'schema_cols.duckdb'
    with duckdb.connect(str(db_path)) as rw_conn:
        rw_conn.execute('CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, close DOUBLE)')
        rw_conn.execute("INSERT INTO price_data_daily VALUES ('A', DATE '2026-01-06', 10.0)")
        micro_rw = AShareMicrostructure(rw_conn, SessionCalendar.from_pmc('2026-01-06', '2026-01-06', template_calendar='XSHG'))
        assert pd.isna(micro_rw._daily('price_data_daily', ('close', 'high_limit'), 'A', ['2026-01-06'])['high_limit'].iloc[0])
        rw_conn.execute('ALTER TABLE price_data_daily ADD COLUMN high_limit DOUBLE; UPDATE price_data_daily SET high_limit = 11.0')
        assert micro_rw._daily('price_data_daily', ('close', 'high_limit'), 'A', ['2026-01-06'])['high_limit'].iloc[0] == 11.0

    class _DescribeSpy:
        def __init__(self, inner):
            self._inner, self.describes = inner, 0

        def execute(self, sql, *args, **kwargs):
            self.describes += int(sql.lstrip().upper().startswith('DESCRIBE'))
            return self._inner.execute(sql, *args, **kwargs)

    with duckdb.connect(str(db_path), read_only=True) as ro_conn:
        spy = _DescribeSpy(ro_conn)
        micro_ro = AShareMicrostructure(spy, SessionCalendar.from_pmc('2026-01-06', '2026-01-06', template_calendar='XSHG'))
        with schema_cache(spy):
            for _ in range(4):
                assert micro_ro._daily('price_data_daily', ('close', 'high_limit'), 'A', ['2026-01-06'])['high_limit'].iloc[0] == 11.0
        assert spy.describes == 1


@pytest.mark.parametrize('exec_field', ['open', 'close'])
def test_daily_tradability_table_matches_reference_ce1_ce2_ce3_ce5(tmp_path, exec_field):
    """CE-1/2/3/5 (I1/I2/I4/I7): batch daily tradability matches fallback, rejects holiday/off-anchor, and stays prefix/scale invariant."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    days = ['2025-12-31', '2026-01-05', '2026-01-06', '2026-01-07', '2026-01-08', '2026-01-09', '2026-01-12', '2026-01-13']
    stocks = ['A', 'B', 'C']

    def _eval_all(db_file, prefix_end):
        with duckdb.connect(str(db_file), read_only=True) as ro:
            batch_p = SlotDataProvider(slot=build_jq_ashare_local(ro, start=days[0], end=prefix_end), frequency='1d')
            fb_slot = build_jq_ashare_local(ro, start=days[0], end=prefix_end)
            fb_slot.bar_feed.read_execution_bars = fb_slot.bar_feed.read_execution_bars
            fb_p = SlotDataProvider(slot=fb_slot, frequency='1d')
            out = {}
            for d in [x for x in days if x <= prefix_end] + ['2026-01-01', '2026-01-06T02:00:00Z']:
                for side in ('buy', 'sell', 'hold', 'both'):
                    for non_st in (True, False):
                        got = batch_p.filter_tradeable_stocks(d, stocks, side=side, require_non_st=non_st, execution_price_field=exec_field)
                        exp = fb_p.filter_tradeable_stocks(d, stocks, side=side, require_non_st=non_st, execution_price_field=exec_field)
                        assert got == exp, (d, side, non_st, got, exp)
                        if d in ('2026-01-01', '2026-01-06T02:00:00Z'):
                            assert got == []
                        out[(d, side, non_st)] = got
            return out

    scaled_outs, db_first = {}, None
    extra = (
        'CREATE TABLE all_a_paused_daily (stock_code VARCHAR, date DATE, paused BOOLEAN)',
        "INSERT INTO all_a_paused_daily VALUES ('A', DATE '2026-01-07', false), ('C', DATE '2026-01-08', true)",
        'CREATE TABLE regime_all_a_paused_daily_v1 (stock_code VARCHAR, date DATE, paused BOOLEAN)',
        "INSERT INTO regime_all_a_paused_daily_v1 VALUES ('C', DATE '2026-01-08', false)",
        'CREATE TABLE historical_st_daily (stock_code VARCHAR, date DATE, is_st BOOLEAN)',
        "INSERT INTO historical_st_daily VALUES ('A', DATE '2026-01-12', true)",
        'CREATE TABLE factor_data (stock_code VARCHAR, date DATE, is_st VARCHAR)',
        "INSERT INTO factor_data VALUES ('B', DATE '2026-01-09', 'true'), ('C', DATE '2026-01-09', 'false')",
    )
    for scale in (0.01, 3.7, 100.0):
        db_path = tmp_path / f'batch_{scale}_{exec_field}.duckdb'
        s_a = {'2026-01-06': (10, 0.0, 0, 1), '2026-01-07': (10, 100, 1000, 1), '2026-01-08': (11, 100, 1100, 0), '2026-01-09': (9, 100, 900, 0)}
        rows = []
        for d in days:
            px, v, m, p_flag = s_a.get(d, (10, 100, 1000, 0))
            rows.append(('A', d, px * scale, (px + 0.5) * scale, (px - 0.5) * scale, px * scale, v / scale if v else 0.0, float(m), 1.0, 11.0 * scale, 9.0 * scale, p_flag))
            if d != '2026-01-07':
                rows.append(('B', d, 10.0 * scale, 10.5 * scale, 9.5 * scale, 10.0 * scale, 100.0 / scale, 1000.0, 1.0, 11.0 * scale, 9.0 * scale, None if d == '2026-01-08' else 0))
            rows.append(('C', d, 10.0 * scale, 10.5 * scale, 9.5 * scale, 10.0 * scale, 100.0 / scale, 1000.0, 1.0, 11.0 * scale, 9.0 * scale, 0))
        with duckdb.connect(str(db_path)) as conn:
            _seed_daily_slot(conn, days[0], days[-1], rows, extra)
        scaled_outs[scale] = _eval_all(db_path, days[-1])
        db_first = db_first or db_path
    assert scaled_outs[0.01] == scaled_outs[3.7] == scaled_outs[100.0]

    full_out, trunc_out = scaled_outs[0.01], _eval_all(db_first, '2026-01-09')
    with duckdb.connect(str(db_first)) as mut:
        mut.execute("UPDATE price_data_daily SET open=0.0, close=1e9, paused=1, high_limit=0.01, low_limit=1e9 WHERE date > DATE '2026-01-09'")
        mut.execute("INSERT INTO historical_st_daily VALUES ('C', DATE '2026-01-12', true); INSERT INTO all_a_paused_daily VALUES ('C', DATE '2026-01-13', true)")
    mut_out = _eval_all(db_first, '2026-01-09')
    for k, v in trunc_out.items():
        assert full_out[k] == v == mut_out[k], k
    assert full_out[('2026-01-07', 'buy', True)] == ['A', 'C'] and full_out[('2026-01-08', 'buy', True)] == ['C']
    assert full_out[('2026-01-09', 'sell', False)] == ['B', 'C'] and full_out[('2026-01-12', 'buy', True)] == ['B', 'C'] and full_out[('2026-01-13', 'buy', True)] == stocks


def test_batch_daily_off_anchor_and_df_order_and_calendar_scope_and_mutable_conn(tmp_path):
    """Regressions for Blockers 1-3 & R2 1a/1b: off-anchor ts, ro DF cache order, calendar_hash anchor isolation, mutable UPDATE."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from utils.session_calendar import SessionCalendar

    d = '2026-01-06'
    base_row = ('A', d, 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, 11.0, 9.0, 0)
    with duckdb.connect(str(tmp_path / 'b1.duckdb')) as conn:
        p = SlotDataProvider(slot=_seed_daily_slot(conn, d, d, [base_row]), frequency='1d', tradeability_cache={})
        assert p.filter_tradeable_stocks(f'{d}T07:00:00Z', ['A'], side='buy') == ['A']
        assert p.filter_tradeable_stocks(f'{d}T02:00:00Z', ['A'], side='buy') == []

    # Blocker 2 on read_only=True file DB (ensures cache_allowed=True without false green).
    b2_db = tmp_path / 'b2.duckdb'
    with duckdb.connect(str(b2_db)) as conn:
        _seed_daily_slot(conn, d, d, [('A', d, float('nan'), 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, 11.0, 9.0, 0), ('B', d, 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, 11.0, 9.0, 0)])
    with duckdb.connect(str(b2_db), read_only=True) as ro:
        slot_ro = build_jq_ashare_local(ro, start=d, end=d)
        df = tag_price_scale(pd.DataFrame({'A': [10.0]}, index=[pd.Timestamp(d)]), PriceScale.RAW)
        c1, c2 = {}, {}
        p1, p2 = SlotDataProvider(slot=slot_ro, frequency='1d', tradeability_cache=c1), SlotDataProvider(slot=slot_ro, frequency='1d', tradeability_cache=c2)
        assert p1.filter_tradeable_stocks(d, ['B'], side='buy') == ['B'] and len(c1) > 0
        assert p1.filter_tradeable_stocks(d, ['A'], side='buy') == [] and p1.filter_tradeable_stocks(d, ['A'], side='buy', exec_price_df=df) == ['A']
        assert p2.filter_tradeable_stocks(d, ['A'], side='buy', exec_price_df=df) == ['A'] and p2.filter_tradeable_stocks(d, ['A'], side='buy') == []

    # R2-1a: distinct daily_anchor calendars with shared cache on both :memory: and read_only=True.
    cal_open, cal_close = SessionCalendar('XSHG', d, d, daily_anchor='open'), SessionCalendar('XSHG', d, d, daily_anchor='close')
    assert cal_open.calendar_hash != cal_close.calendar_hash
    with duckdb.connect(':memory:') as mem:
        _seed_daily_slot(mem, d, d, [base_row])
        s1_open = build_jq_ashare_local(mem, start=d, end=d, calendar=cal_open)
        s2_close = build_jq_ashare_local(mem, start=d, end=d, calendar=cal_close)
        shared_mem = {}
        assert SlotDataProvider(slot=s1_open, frequency='1d', tradeability_cache=shared_mem).filter_tradeable_stocks(f'{d}T01:30:00Z', ['A'], side='buy') == ['A']
        assert SlotDataProvider(slot=s2_close, frequency='1d', tradeability_cache=shared_mem).filter_tradeable_stocks(f'{d}T01:30:00Z', ['A'], side='buy') == []

    anchor_db = tmp_path / 'b3a_anchor.duckdb'
    with duckdb.connect(str(anchor_db)) as conn:
        _seed_daily_slot(conn, d, d, [base_row])
    with duckdb.connect(str(anchor_db), read_only=True) as ro:
        shared_ro = {}
        assert SlotDataProvider(slot=build_jq_ashare_local(ro, start=d, end=d, calendar=cal_open), frequency='1d', tradeability_cache=shared_ro).filter_tradeable_stocks(f'{d}T01:30:00Z', ['A'], side='buy') == ['A']
        assert len(shared_ro) > 0
        assert SlotDataProvider(slot=build_jq_ashare_local(ro, start=d, end=d, calendar=cal_close), frequency='1d', tradeability_cache=shared_ro).filter_tradeable_stocks(f'{d}T01:30:00Z', ['A'], side='buy') == []

    # R2-1b: writable DuckDB (:memory: & file) never persists stale hits even with explicit tradeability_cache={}.
    with duckdb.connect(':memory:') as rw:
        shared_mut = {}
        p = SlotDataProvider(slot=_seed_daily_slot(rw, d, d, [base_row]), frequency='1d', tradeability_cache=shared_mut)
        p.prefetch_daily_tradability([d], ['A'])
        assert shared_mut == {}
        assert p.filter_tradeable_stocks(d, ['A'], side='buy') == ['A'] and shared_mut == {}
        rw.execute("UPDATE price_data_daily SET paused = 1 WHERE stock_code = 'A'")
        assert p.filter_tradeable_stocks(d, ['A'], side='buy') == []


@pytest.mark.parametrize('raw_st', ['nan', None, float('nan'), 'true', 'false'])
def test_batch_st_text_nan_matches_reference(tmp_path, raw_st):
    """Regression for Blocker 4: factor_data.is_st VARCHAR='nan' treated consistently with fallback."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    with duckdb.connect(str(tmp_path / f'b4_{raw_st}.duckdb')) as conn:
        slot = _seed_daily_slot(conn, '2026-01-06', '2026-01-06', [('A', '2026-01-06', 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, 11.0, 9.0, 0)], ['CREATE TABLE factor_data (stock_code VARCHAR, date DATE, is_st VARCHAR)'])
        conn.execute("INSERT INTO factor_data VALUES ('A', DATE '2026-01-06', ?)", [raw_st if isinstance(raw_st, str) or not pd.isna(raw_st) else None])
        fb_slot = build_jq_ashare_local(conn, start='2026-01-06', end='2026-01-06')
        fb_slot.bar_feed.read_execution_bars = fb_slot.bar_feed.read_execution_bars
        assert SlotDataProvider(slot=slot, frequency='1d', tradeability_cache={}).filter_tradeable_stocks('2026-01-06', ['A'], side='buy', require_non_st=True) == SlotDataProvider(slot=fb_slot, frequency='1d', tradeability_cache={}).filter_tradeable_stocks('2026-01-06', ['A'], side='buy', require_non_st=True)


def _seed_legacy_5m_suspend_db(conn: duckdb.DuckDBPyConnection) -> None:
    """Create legacy A-share 5m/daily tables including full-day NULL-volume suspension rows."""
    declare_market_db(conn, 'cn_equity')
    conn.execute('''CREATE TABLE price_data_5m (
        stock_code VARCHAR, date TIMESTAMP,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
        volume BIGINT, money DOUBLE, factor DOUBLE)''')
    conn.execute('''CREATE TABLE price_data_daily (
        stock_code VARCHAR, date DATE,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
        volume BIGINT, money DOUBLE, factor DOUBLE,
        paused BIGINT, high_limit DOUBLE, low_limit DOUBLE)''')
    times = ['09:35:00', '09:40:00', '10:00:00', '15:00:00']
    rows_5m = []
    rows_daily = []
    for day, base_px, paused in [
        ('2026-01-06', 10.0, False),
        ('2026-01-07', float('nan'), True),
        ('2026-01-08', 20.0, False),
    ]:
        for idx, tm in enumerate(times):
            if paused:
                rows_5m.append(('A', f'{day} {tm}', float('nan'), float('nan'), float('nan'), float('nan'), None, 0.0, 1.0))
            else:
                px = base_px + idx * 0.5
                rows_5m.append(('A', f'{day} {tm}', px, px + 0.2, px - 0.2, px + 0.1, 100 + idx, (px + 0.1) * (100 + idx), 1.0))
        rows_5m.append(('SUSP_ONLY', f'{day} 09:35:00', float('nan'), float('nan'), float('nan'), float('nan'), None, 0.0, 1.0))
        if paused:
            rows_daily.append(('A', day, float('nan'), float('nan'), float('nan'), float('nan'), None, 0.0, 1.0, 1, 11.0, 9.0))
        else:
            rows_daily.append(('A', day, base_px, base_px + 1.0, base_px - 1.0, base_px + 0.5, 400, (base_px + 0.5) * 400, 1.0, 0, base_px * 1.1, base_px * 0.9))
        rows_daily.append(('SUSP_ONLY', day, float('nan'), float('nan'), float('nan'), float('nan'), None, 0.0, 1.0, 1, 11.0, 9.0))
    conn.executemany('INSERT INTO price_data_5m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', rows_5m)
    conn.executemany('INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', rows_daily)


def test_legacy_price_table_drops_na_volume_preserves_missing_contract():
    """I2/TIME_SERIES_CONTRACT: NULL volume placeholders become missing bars (observed=False, never 0-filled)."""
    from utils.factor_base import FactorBase

    with duckdb.connect(':memory:') as conn:
        _seed_legacy_5m_suspend_db(conn)
        reader = ASharePanelReader(conn)
        bars_5m = reader.read(['A'], '5m')
        assert not bars_5m.empty
        assert bars_5m['volume'].isna().sum() == 0
        assert not (bars_5m['volume'] == 0).any()
        sh_dates = bars_5m['timestamp_utc'].dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d').unique().tolist()
        assert sh_dates == ['2026-01-06', '2026-01-08']

        # Full-suspension query drops all placeholder rows and keeps valid typed empty frame.
        susp_5m = reader.read(['SUSP_ONLY'], '5m')
        assert susp_5m.empty
        assert {'timestamp_utc', 'instrument_id', 'volume'} <= set(susp_5m.columns)

        # On the bar-grid factor feed, the suspended session appears as observed=False & NaN (no ghost bars).
        slot = build_jq_ashare_local(conn, start='2026-01-06', end='2026-01-08')
        bar_factor = FactorBase(
            None, 'grid_probe', '2026-01-06', '2026-01-08',
            stock_pool=['A'], slot=slot, data_frequency='5m', analysis_mode='time_series',
        )
        grid = bar_factor._fetch_market_bars()
        sess = grid['timestamp_utc'].dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d')
        mid_day = grid.loc[sess.eq('2026-01-07')]
        assert len(mid_day) == 48
        assert (~mid_day['observed']).all()
        assert mid_day['close'].isna().all()
        assert mid_day['volume'].isna().all()


@pytest.mark.parametrize('bad_volume', [-1.0, float('inf'), 'bad', True])
def test_legacy_price_table_still_rejects_invalid_volumes(bad_volume):
    """Dropping NA volume placeholders must not relax validate_bar_frame rejection of invalid volumes."""
    from utils.contracts.bar_contracts import ContractValidationError

    with duckdb.connect(':memory:') as conn:
        if isinstance(bad_volume, str):
            conn.execute('''CREATE TABLE price_data_5m AS
                SELECT 'A' AS stock_code, TIMESTAMP '2026-01-06 09:35:00' AS date,
                       10.0 AS open, 10.2 AS high, 9.8 AS low, 10.1 AS close, ?::VARCHAR AS volume, 100.0 AS money, 1.0 AS factor''',
                         [bad_volume])
        elif isinstance(bad_volume, bool):
            conn.execute('''CREATE TABLE price_data_5m AS
                SELECT 'A' AS stock_code, TIMESTAMP '2026-01-06 09:35:00' AS date,
                       10.0 AS open, 10.2 AS high, 9.8 AS low, 10.1 AS close, ?::BOOLEAN AS volume, 100.0 AS money, 1.0 AS factor''',
                         [bad_volume])
        else:
            conn.execute('''CREATE TABLE price_data_5m AS SELECT * FROM (VALUES
                ('A', TIMESTAMP '2026-01-06 09:35:00', NULL::DOUBLE, NULL::DOUBLE, NULL::DOUBLE, NULL::DOUBLE, NULL::DOUBLE, 0.0, 1.0),
                ('A', TIMESTAMP '2026-01-06 09:40:00', 10.0, 10.2, 9.8, 10.1, ?::DOUBLE, 100.0, 1.0)
            ) v(stock_code, date, open, high, low, close, volume, money, factor)''', [bad_volume])
        with pytest.raises(ContractValidationError):
            ASharePanelReader(conn).read(['A'], '5m')


def test_legacy_5m_reentry_temporal_continuity_i4():
    """I4 Temporal Continuity: normal -> full-day NULL volume -> resumed resets cleanly without gap bleed."""
    from utils.factor_base import FactorBase

    class _Reentry5mDailyMeanFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, **kwargs):
            kwargs['data_frequency'] = '5m'
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(['close', 'volume'], table_name='price_data_5m')

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            df = data.loc[data['volume'].notna()].copy()
            if df.empty:
                return pd.DataFrame()
            df['day'] = pd.to_datetime(df['date']).dt.normalize()
            daily = df.groupby(['day', 'code'])['close'].mean().unstack('code')
            return daily

    with duckdb.connect(':memory:') as conn:
        _seed_legacy_5m_suspend_db(conn)
        slot = build_jq_ashare_local(conn, start='2026-01-06', end='2026-01-08')
        factor = _Reentry5mDailyMeanFactor(
            None, 'reentry_5m', '2026-01-06', '2026-01-08',
            stock_pool=['A'], slot=slot, data_frequency='5m', analysis_mode=None,
        )
        out = factor.calculate_factor(factor._get_raw_data_for_factor())
        assert pd.Timestamp('2026-01-07') not in out.index or pd.isna(out.loc[pd.Timestamp('2026-01-07'), 'A'])

        # Resumed day uses post-gap observations directly without contamination from 2026-01-06.
        with duckdb.connect(':memory:') as clean_conn:
            _seed_legacy_5m_suspend_db(clean_conn)
            clean_conn.execute("DELETE FROM price_data_5m WHERE CAST(date AS DATE) < DATE '2026-01-08'")
            clean_slot = build_jq_ashare_local(clean_conn, start='2026-01-08', end='2026-01-08')
            clean_factor = _Reentry5mDailyMeanFactor(
                None, 'reentry_5m_clean', '2026-01-08', '2026-01-08',
                stock_pool=['A'], slot=clean_slot, data_frequency='5m', analysis_mode=None,
            )
            clean_out = clean_factor.calculate_factor(clean_factor._get_raw_data_for_factor())
            np.testing.assert_allclose(out.loc[pd.Timestamp('2026-01-08'), 'A'], clean_out.loc[pd.Timestamp('2026-01-08'), 'A'], rtol=0, atol=1e-12)


@pytest.mark.parametrize('fields', [['close', 'volume'], ['close']])
def test_legacy_factor_panel_excludes_unobserved_5m(tmp_path, fields):
    """I2 (R1 Blocker 1): 5m legacy panel excludes NULL volume rows across SQL & adapter paths."""
    from utils.duckdb_adapter import DuckDBAdapter
    from utils.factor_base import FactorBase

    # Direct SQL connection branch
    with duckdb.connect(':memory:') as conn:
        _seed_legacy_5m_suspend_db(conn)
        slot = build_jq_ashare_local(conn, start='2026-01-06', end='2026-01-08')
        fac = FactorBase(None, 'probe', '2026-01-06', '2026-01-08',
                         stock_pool=['A'], slot=slot,
                         data_frequency='5m', analysis_mode=None)
        raw = fac._fetch_raw_data(fields, table_name='price_data_5m')
        counts = raw.groupby(raw.date.dt.strftime('%Y-%m-%d')).size().to_dict()
        assert counts == {'2026-01-06': 4, '2026-01-08': 4}
        if 'volume' in fields:
            assert raw['volume'].notna().all()
        else:
            assert 'volume' not in raw.columns

    # DuckDBAdapter._fetch_panel branch
    db_file = tmp_path / 'panel_na_vol.duckdb'
    with duckdb.connect(str(db_file)) as file_conn:
        _seed_legacy_5m_suspend_db(file_conn)
    with duckdb.connect(str(db_file), read_only=True) as ro:
        slot_ro = build_jq_ashare_local(ro, start='2026-01-06', end='2026-01-08')
        adapter = DuckDBAdapter(duckdb_path=str(db_file), use_cache=True)
        try:
            fac_ad = FactorBase(None, 'probe_ad', '2026-01-06', '2026-01-08',
                                stock_pool=['A'], slot=slot_ro,
                                data_frequency='5m', analysis_mode=None)
            fac_ad._duckdb_adapter = adapter
            raw_ad = fac_ad._fetch_raw_data(fields, table_name='price_data_5m')
            counts_ad = raw_ad.groupby(raw_ad.date.dt.strftime('%Y-%m-%d')).size().to_dict()
            assert counts_ad == {'2026-01-06': 4, '2026-01-08': 4}
            if 'volume' in fields:
                assert raw_ad['volume'].notna().all()
            else:
                assert 'volume' not in raw_ad.columns
        finally:
            adapter.close()


def test_bar_grid_reentry_session_rolling_and_daily_frame_i4():
    """I4 (Leader ruling): Bar-grid session_rolling & session_daily_frame isolate suspended sessions."""
    from utils.contracts.factor_bridge import session_daily_frame
    from utils.factor_base import FactorBase

    with duckdb.connect(':memory:') as conn, duckdb.connect(':memory:') as clean_conn:
        _seed_legacy_5m_suspend_db(conn)
        _seed_legacy_5m_suspend_db(clean_conn)
        clean_conn.execute("DELETE FROM price_data_5m WHERE CAST(date AS DATE) < DATE '2026-01-08'")

        slot = build_jq_ashare_local(conn, start='2026-01-06', end='2026-01-08')
        clean_slot = build_jq_ashare_local(clean_conn, start='2026-01-08', end='2026-01-08')

        bar_fac = FactorBase(
            None, 'bar_reentry_i4', '2026-01-06', '2026-01-08',
            stock_pool=['A'], slot=slot, data_frequency='5m', analysis_mode='time_series',
        )
        clean_bar_fac = FactorBase(
            None, 'bar_reentry_i4_clean', '2026-01-08', '2026-01-08',
            stock_pool=['A'], slot=clean_slot, data_frequency='5m', analysis_mode='time_series',
        )
        grid = bar_fac._fetch_market_bars()
        clean_grid = clean_bar_fac._fetch_market_bars()
        sh_ts = grid['timestamp_utc'].dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d %H:%M')

        # 1a. Cross-session session_rolling preserves suspended day as NaN and resets across the gap.
        # Bar timestamps use bar_start in Asia/Shanghai (09:35 bar_end -> 09:30 bar_start).
        cross = bar_fac.session_rolling(grid, 'close', window=2, min_periods=2, within_session=False)
        clean_cross = clean_bar_fac.session_rolling(clean_grid, 'close', window=2, min_periods=2, within_session=False)
        assert cross.loc[grid['session_id'].eq('2026-01-07')].isna().all()
        assert pd.isna(cross.loc[sh_ts.eq('2026-01-08 09:30')].iloc[0])
        resumed_mask = grid['session_id'].eq('2026-01-08')
        np.testing.assert_allclose(cross.loc[resumed_mask], clean_cross, rtol=0, atol=1e-12, equal_nan=True)
        assert cross.loc[sh_ts.eq('2026-01-08 09:35')].iloc[0] == pytest.approx(20.35, abs=1e-12)

        # 1b. Within-session session_rolling preserves suspended day as NaN and matches resumed-only slice.
        within = bar_fac.session_rolling(grid, 'close', window=2, min_periods=2, within_session=True)
        clean_within = clean_bar_fac.session_rolling(clean_grid, 'close', window=2, min_periods=2, within_session=True)
        assert within.loc[grid['session_id'].eq('2026-01-07')].isna().all()
        assert pd.isna(within.loc[sh_ts.eq('2026-01-08 09:30')].iloc[0])
        np.testing.assert_allclose(within.loc[resumed_mask], clean_within, rtol=0, atol=1e-12, equal_nan=True)

        # 2. Daily session_daily_frame keeps 2026-01-07 as NaN even for single-stock pool=['A'].
        bar_vals = grid[['timestamp_utc', 'instrument_id']].assign(factor_value=grid['close'])
        daily_wide = session_daily_frame(bar_vals, grid, aggregation='last')
        assert list(daily_wide.index) == [pd.Timestamp('2026-01-06'), pd.Timestamp('2026-01-07'), pd.Timestamp('2026-01-08')]
        assert pd.isna(daily_wide.loc[pd.Timestamp('2026-01-07'), 'A'])
        rolled_daily = daily_wide.rolling(2, min_periods=2).mean()
        assert pd.isna(rolled_daily.loc[pd.Timestamp('2026-01-08'), 'A'])


@pytest.mark.parametrize('kind,publication,next_session', [
    ('financials', '2022-04-29', '2022-05-05'),
    ('dividends', '2022-06-02', '2022-06-03'),
])
def test_quality_date_visible_next_session(kind, publication, next_session):
    from utils.jq_ashare_local.aux_features import _quality_features_for_stock

    fin = _build_quarterly_financials()
    div = pd.DataFrame({
        'report_date': pd.to_datetime(['2019-12-31', '2020-12-31', '2021-12-31']),
        'announcement_date': pd.to_datetime(['2020-04-10', '2021-04-10', '2022-04-10']),
        'bonus_amount_rmb': 0.005, 'comparable_dps': 0.1,
    })
    if kind == 'financials':
        fin.loc[fin.end_date.eq('2021-12-31'), 'pub_date'] = pd.Timestamp(publication)
    else:
        div.loc[2, 'announcement_date'] = pd.Timestamp(publication)
    val = pd.DataFrame({'date': [pd.Timestamp('2022-04-01')], 'market_cap': [10.]})
    assert _quality_features_for_stock(pd.Timestamp(publication), fin, div, val, None) is None
    assert _quality_features_for_stock(pd.Timestamp(next_session), fin, div, val, None)['dividend_years'] == 3


@pytest.mark.parametrize("field", ["next_pub_date", "combined_stage", "stage_id"])
def test_dividend_internal_interval_is_not_a_feature(connection, field):
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures

    connection.execute("""CREATE TABLE dividend_events AS SELECT 'A' stock_code,
        DATE '2026-01-05' board_plan_pub_date, DATE '2026-01-07' implementation_pub_date,
        DATE '2026-01-08' a_ex_dividend_date""")
    grid = pd.DataFrame({'instrument_id': 'A', 'session_id': DATES,
                         'timestamp_utc': pd.to_datetime(list(DATES), utc=True)})
    with pytest.raises(ValueError, match=field):
        AShareAuxFeatures(connection, None).read_aux_features(grid, features=[f'dividend_events.{field}'])


@pytest.mark.parametrize('col_type,pub_literal,expected_utc', [
    ('DATE', "DATE '2026-01-06'", '2026-01-06 16:00:00Z'),
    ('TIMESTAMP', "TIMESTAMP '2026-01-06 09:30:00'", '2026-01-06 01:30:00Z'),
    ('VARCHAR', "'2026-01-06'", '2026-01-06 16:00:00Z'),
    ('VARCHAR', "'2026-01-06 09:30:00'", '2026-01-06 01:30:00Z'),
])
def test_aux_published_clock_delegates_to_pit_manifest(connection, col_type, pub_literal, expected_utc):
    """NERE-3478: AShareAuxFeatures._read_table delegates published clock conversion to compute_pit_available_at_utc."""
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures

    connection.execute(
        f"CREATE TABLE earnings_forecast_events AS SELECT 'A' AS stock_code, "
        f"CAST({pub_literal} AS {col_type}) AS pub_date, 42.0 AS forecast"
    )
    grid = pd.DataFrame({
        'instrument_id': ['A', 'A'],
        'session_id': ['2026-01-06', '2026-01-07'],
        'timestamp_utc': pd.to_datetime(['2026-01-06 07:00:00Z', '2026-01-07 07:00:00Z']),
    })
    out = AShareAuxFeatures(connection, None).read_aux_features(grid, features=['earnings_forecast_events.forecast'])
    assert not out.empty
    assert out['available_at_utc'].iloc[0] == pd.Timestamp(expected_utc)


@pytest.fixture(scope='module')
def _ashare_jan2026_calendar():
    from utils.session_calendar import SessionCalendar

    return SessionCalendar.from_pmc('2026-01-06', '2026-01-08', template_calendar='XSHG')


@pytest.mark.parametrize(
    ('base_paused', 'all_a', 'regime', 'exp_known', 'exp_halted', 'exp_trade'),
    [
        (None, False, 'absent', True, False, True),
        (None, 'absent', False, True, False, True),
        (None, False, True, True, True, False),
        (None, True, False, True, False, True),
        (None, False, None, True, False, True),
        (True, False, None, True, False, True),
        (False, True, None, True, True, False),
        (None, 'absent', 'absent', False, False, False),
        (None, None, None, False, False, False),
        (float('nan'), False, 'absent', True, False, True),
        (float('nan'), 'absent', 'absent', False, False, False),
    ],
    ids=[
        'null-base_all-a-false',
        'null-base_regime-false',
        'null-base_all-a-false_regime-true',
        'null-base_all-a-true_regime-false',
        'null-base_all-a-false_regime-null',
        'true-base_all-a-false_regime-null',
        'false-base_all-a-true_regime-null',
        'all-unknown-absent',
        'all-unknown-null',
        'nan-double-base_all-a-false',
        'nan-double-base_unknown',
    ],
)
def test_microstructure_tri_state_pause_override_parity_i6(
    _ashare_jan2026_calendar, base_paused, all_a, regime, exp_known, exp_halted, exp_trade,
):
    """NERE-3882 (I6): tri-state pause precedence matches across batch, tradability_mask, and slot_provider fallback."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    day = '2026-01-06'
    use_double_paused = isinstance(base_paused, float)
    with duckdb.connect(':memory:') as conn:
        declare_market_db(conn, 'cn_equity')
        p_col_type = 'DOUBLE' if use_double_paused else 'BOOLEAN'
        conn.execute(
            f'CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, '
            f'low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, '
            f'high_limit DOUBLE, low_limit DOUBLE, paused {p_col_type})'
        )
        conn.execute(
            "INSERT INTO price_data_daily VALUES ('A', DATE '2026-01-06', 10.0, 10.5, 9.5, 10.0, "
            '100.0, 1000.0, 1.0, 11.0, 9.0, ?)',
            [base_paused],
        )
        if all_a != 'absent':
            conn.execute('CREATE TABLE all_a_paused_daily (stock_code VARCHAR, date DATE, paused BOOLEAN)')
            conn.execute("INSERT INTO all_a_paused_daily VALUES ('A', DATE '2026-01-06', ?)", [all_a])
        if regime != 'absent':
            conn.execute('CREATE TABLE regime_all_a_paused_daily_v1 (stock_code VARCHAR, date DATE, paused BOOLEAN)')
            conn.execute("INSERT INTO regime_all_a_paused_daily_v1 VALUES ('A', DATE '2026-01-06', ?)", [regime])

        slot = build_jq_ashare_local(conn, start=day, end=day, calendar=_ashare_jan2026_calendar)
        tbl = slot.microstructure.daily_tradability_table([day], ['A'], execution_price_field='close')
        assert tbl is not None
        assert bool(tbl['paused_known'][0, 0]) is exp_known
        assert bool(tbl['halted'][0, 0]) is exp_halted
        assert bool(tbl['buy_ok'][0, 0]) is exp_trade
        assert bool(tbl['sell_ok'][0, 0]) is exp_trade
        assert bool(tbl['hold_ok'][0, 0]) is True

        grid = slot.calendar.bar_grid('1d', day, day)
        assert bool(slot.microstructure.tradability_mask(grid.assign(side='buy'), instrument_id='A').iloc[0]) is exp_trade
        assert bool(slot.microstructure.tradability_mask(grid.assign(side='sell'), instrument_id='A').iloc[0]) is exp_trade

        batch_p = SlotDataProvider(slot=slot, frequency='1d')
        fb_slot = build_jq_ashare_local(conn, start=day, end=day, calendar=_ashare_jan2026_calendar)
        fb_slot.bar_feed.read_execution_bars = fb_slot.bar_feed.read_execution_bars
        fb_p = SlotDataProvider(slot=fb_slot, frequency='1d')
        expected_list = ['A'] if exp_trade else []
        for side in ('buy', 'sell', 'both'):
            assert batch_p.filter_tradeable_stocks(day, ['A'], side=side, execution_price_field='close') == expected_list
            assert fb_p.filter_tradeable_stocks(day, ['A'], side=side, execution_price_field='close') == expected_list
        assert batch_p.filter_tradeable_stocks(day, ['A'], side='hold', execution_price_field='close') == ['A']
        assert fb_p.filter_tradeable_stocks(day, ['A'], side='hold', execution_price_field='close') == ['A']


@pytest.mark.parametrize(
    ('hi_limit', 'lo_limit', 'exp_ok'),
    [
        (11.0, 9.0, True),
        (None, 9.0, False),
        (11.0, None, False),
        (None, None, False),
        (float('nan'), 9.0, False),
        (11.0, float('nan'), False),
        (float('inf'), 9.0, False),
        (11.0, float('-inf'), False),
        (float('inf'), float('-inf'), False),
    ],
    ids=['finite', 'hi-null', 'lo-null', 'both-null', 'hi-nan', 'lo-nan', 'hi-inf', 'lo-neginf', 'both-inf'],
)
def test_microstructure_missing_or_nonfinite_limits_fail_closed_d7a_i6(
    _ashare_jan2026_calendar, hi_limit, lo_limit, exp_ok,
):
    """NERE-3882 (D7=A / I6): missing or non-finite limits fail closed across batch, point mask, fallback, and labels."""
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    days = ['2026-01-06', '2026-01-07']
    with duckdb.connect(':memory:') as conn:
        declare_market_db(conn, 'cn_equity')
        conn.execute(_DAILY_DDL)
        conn.executemany(
            'INSERT INTO price_data_daily VALUES (?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            [
                ('A', days[0], 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, hi_limit, lo_limit, 0),
                ('A', days[1], 10.2, 10.6, 9.8, 10.2, 100.0, 1020.0, 1.0, 11.0, 9.0, 0),
                ('ST', days[0], 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, 11.0, 9.0, 0),
                ('NO_OPEN', days[0], float('nan'), 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, hi_limit, lo_limit, 0),
            ],
        )
        conn.execute('CREATE TABLE historical_st_daily (stock_code VARCHAR, date DATE, is_st BOOLEAN)')
        conn.execute("INSERT INTO historical_st_daily VALUES ('ST', DATE '2026-01-06', true)")

        slot = build_jq_ashare_local(conn, start=days[0], end=days[-1], calendar=_ashare_jan2026_calendar)
        tbl = slot.microstructure.daily_tradability_table(days, ['A', 'ST', 'NO_OPEN'], execution_price_field='close')
        assert tbl is not None
        assert bool(tbl['limits_ok'][0, 0]) is exp_ok
        assert bool(tbl['buy_ok'][0, 0]) is exp_ok
        assert bool(tbl['sell_ok'][0, 0]) is exp_ok
        assert bool(tbl['hold_ok'][0, 0]) is exp_ok
        # ST distinction preserved: buy blocked, sell exit allowed on finite limits.
        assert bool(tbl['buy_ok'][0, 1]) is False and bool(tbl['sell_ok'][0, 1]) is True

        grid0 = slot.calendar.bar_grid('1d', days[0], days[0])
        for side in ('', 'buy', 'sell'):
            assert bool(slot.microstructure.tradability_mask(grid0.assign(side=side), instrument_id='A').iloc[0]) is exp_ok
        assert bool(slot.microstructure.tradability_mask(grid0.assign(side='sell'), instrument_id='ST', exclude_st=True).iloc[0]) is False
        assert bool(slot.microstructure.tradability_mask(grid0.assign(side='sell'), instrument_id='ST', exclude_st=False).iloc[0]) is True

        batch_p = SlotDataProvider(slot=slot, frequency='1d')
        fb_slot = build_jq_ashare_local(conn, start=days[0], end=days[-1], calendar=_ashare_jan2026_calendar)
        fb_slot.bar_feed.read_execution_bars = fb_slot.bar_feed.read_execution_bars
        fb_p = SlotDataProvider(slot=fb_slot, frequency='1d')
        raw_df = tag_price_scale(pd.DataFrame({'NO_OPEN': [10.0]}, index=[pd.Timestamp(days[0])]), PriceScale.RAW)
        expected = ['A'] if exp_ok else []
        expected_fb_px = ['NO_OPEN'] if exp_ok else []
        for side in ('buy', 'sell', 'both', 'hold'):
            assert batch_p.filter_tradeable_stocks(days[0], ['A'], side=side, execution_price_field='close') == expected
            assert fb_p.filter_tradeable_stocks(days[0], ['A'], side=side, execution_price_field='close') == expected
            assert batch_p.filter_tradeable_stocks(days[0], ['NO_OPEN'], side=side, exec_price_df=raw_df, execution_price_field='open') == expected_fb_px
            assert fb_p.filter_tradeable_stocks(days[0], ['NO_OPEN'], side=side, exec_price_df=raw_df, execution_price_field='open') == expected_fb_px

        # labels.py consumer compatibility: fail-closed when entry limits missing/non-finite.
        labels = UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=True).label(
            ['A'], '1d', start_date=days[0], end_date=days[-1], horizons=(1,), entry_offset_bars=0,
        )
        assert labels.iloc[0].status == ('valid' if exp_ok else 'excluded')
        assert labels.iloc[0].exclusion_reason == (None if exp_ok else 'entry_not_tradable')


def test_microstructure_one_word_board_t_plus_one_scale_and_prefix_invariance_i1_i2_i6_i7(_ashare_jan2026_calendar):
    """NERE-3882 (I1/I2/I6/I7): one-word board, T+1, RAW scale invariance, prefix invariance, and holiday calendar."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    days = ['2026-01-06', '2026-01-07', '2026-01-08']
    stocks = ['NORM', 'FLAT', 'NULL_SUPP']

    def _snapshot(conn, prefix_end: str, *, check_holiday: bool = False):
        slot = build_jq_ashare_local(conn, start=days[0], end=prefix_end, calendar=_ashare_jan2026_calendar)
        fb_slot = build_jq_ashare_local(conn, start=days[0], end=prefix_end, calendar=_ashare_jan2026_calendar)
        fb_slot.bar_feed.read_execution_bars = fb_slot.bar_feed.read_execution_bars
        bp, fp = SlotDataProvider(slot=slot, frequency='1d'), SlotDataProvider(slot=fb_slot, frequency='1d')
        eval_days = [d for d in days if d <= prefix_end]
        tbl = slot.microstructure.daily_tradability_table(eval_days, stocks, execution_price_field='close')
        assert tbl is not None
        out = {
            'table': {k: tbl[k].tolist() for k in ('buy_ok', 'sell_ok', 'both_ok', 'hold_ok', 'limits_ok', 'paused_known', 'halted')},
            'mask': {},
            'provider': {},
        }
        grid = slot.calendar.bar_grid('1d', eval_days[0], eval_days[-1])
        for s in stocks:
            for side in ('buy', 'sell'):
                out['mask'][(s, side)] = slot.microstructure.tradability_mask(grid.assign(side=side), instrument_id=s).tolist()
        out['mask'][('NORM', 't1_same')] = slot.microstructure.tradability_mask(
            grid.assign(side='sell', entry_session_id=grid.session_id), instrument_id='NORM',
        ).tolist()
        out['mask'][('NORM', 't1_prev')] = slot.microstructure.tradability_mask(
            grid.assign(side='sell', entry_session_id='2026-01-05'), instrument_id='NORM',
        ).tolist()
        probe_days = [eval_days[0], eval_days[-1]] if len(eval_days) > 1 else eval_days
        for d in probe_days:
            for side in ('buy', 'sell'):
                b_got = bp.filter_tradeable_stocks(d, stocks, side=side, execution_price_field='close')
                f_got = fp.filter_tradeable_stocks(d, stocks, side=side, execution_price_field='close')
                assert b_got == f_got, (d, side, b_got, f_got)
                out['provider'][(d, side)] = b_got
        if check_holiday:
            assert bp.filter_tradeable_stocks('2026-01-01', stocks, side='buy', execution_price_field='close') == []
            assert fp.filter_tradeable_stocks('2026-01-01', stocks, side='buy', execution_price_field='close') == []
        return out

    snapshots = {}
    for k in (0.1, 3.7, 100.0):
        rows = []
        for d in days:
            rows.append(('NORM', d, 10.0 * k, 10.5 * k, 9.5 * k, 10.0 * k, 100.0 / k, 1000.0, 1.0, 11.0 * k, 9.0 * k, 0))
            rows.append(('FLAT', d, 10.0 * k, 10.0 * k, 10.0 * k, 10.0 * k, 100.0 / k, 1000.0, 1.0, 10.0 * k, 10.0 * k, 0))
            rows.append(('NULL_SUPP', d, 10.0 * k, 10.5 * k, 9.5 * k, 10.0 * k, 100.0 / k, 1000.0, 1.0, 11.0 * k, 9.0 * k, None))
        with duckdb.connect(':memory:') as conn:
            declare_market_db(conn, 'cn_equity')
            conn.execute(_DAILY_DDL)
            conn.executemany('INSERT INTO price_data_daily VALUES (?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', rows)
            conn.execute('CREATE TABLE all_a_paused_daily (stock_code VARCHAR, date DATE, paused BOOLEAN)')
            conn.execute("INSERT INTO all_a_paused_daily VALUES ('NULL_SUPP', DATE '2026-01-06', false), ('NULL_SUPP', DATE '2026-01-07', false)")
            snapshots[k] = _snapshot(conn, days[-1], check_holiday=(k == 0.1))
            if k == 0.1:
                prefix_before = _snapshot(conn, '2026-01-07')
                conn.execute("UPDATE price_data_daily SET high_limit=CAST('inf' AS DOUBLE), paused=1 WHERE date = DATE '2026-01-08'")
                conn.execute("INSERT INTO all_a_paused_daily VALUES ('NORM', DATE '2026-01-08', true)")
                conn.execute('CREATE TABLE regime_all_a_paused_daily_v1 (stock_code VARCHAR, date DATE, paused BOOLEAN)')
                conn.execute("INSERT INTO regime_all_a_paused_daily_v1 VALUES ('NULL_SUPP', DATE '2026-01-08', false)")
                prefix_after = _snapshot(conn, '2026-01-07')
                assert prefix_after == prefix_before

    assert snapshots[0.1] == snapshots[3.7] == snapshots[100.0]
    snap = snapshots[0.1]
    assert snap['provider'][('2026-01-06', 'buy')] == ['NORM', 'NULL_SUPP']
    assert snap['provider'][('2026-01-06', 'sell')] == ['NORM', 'NULL_SUPP']
    assert snap['provider'][('2026-01-08', 'buy')] == ['NORM']
    assert snap['provider'][('2026-01-08', 'sell')] == ['NORM']
    assert snap['mask'][('FLAT', 'buy')] == [False, False, False]
    assert snap['mask'][('FLAT', 'sell')] == [False, False, False]
    assert snap['mask'][('NORM', 't1_same')] == [False, False, False]
    assert snap['mask'][('NORM', 't1_prev')] == [True, True, True]


@pytest.mark.parametrize(
    ('base_paused', 'all_a', 'regime', 'exp_valid'),
    [
        (1, False, 'absent', True),
        (None, False, 'absent', True),
        (1, False, True, False),
        (None, 'absent', 'absent', False),
    ],
    ids=['base-true_all-a-false', 'base-null_all-a-false', 'base-true_all-a-false_regime-true', 'base-null_unknown'],
)
def test_label_uses_resolved_daily_pause(_ashare_jan2026_calendar, base_paused, all_a, regime, exp_valid):
    """NERE-3882 R1 P1-1 (I6): daily label endpoints follow resolved tri-state pause overrides instead of raw base paused."""
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler

    day, nxt = DATES[:2]
    with duckdb.connect(':memory:') as conn:
        declare_market_db(conn, 'cn_equity')
        conn.execute(_DAILY_DDL)
        conn.executemany(
            "INSERT INTO price_data_daily VALUES ('A', CAST(? AS DATE), 10, 10.5, 9.5, 10, 100, 1000, 1, 11, 9, ?)",
            [(day, base_paused), (nxt, 0)],
        )
        if all_a != 'absent':
            conn.execute('CREATE TABLE all_a_paused_daily (stock_code VARCHAR, date DATE, paused BOOLEAN)')
            conn.execute("INSERT INTO all_a_paused_daily VALUES ('A', CAST(? AS DATE), ?)", [day, all_a])
        if regime != 'absent':
            conn.execute('CREATE TABLE regime_all_a_paused_daily_v1 (stock_code VARCHAR, date DATE, paused BOOLEAN)')
            conn.execute("INSERT INTO regime_all_a_paused_daily_v1 VALUES ('A', CAST(? AS DATE), ?)", [day, regime])
        slot = build_jq_ashare_local(conn, start=day, end=nxt, calendar=_ashare_jan2026_calendar)
        assert bool(slot.microstructure.daily_tradability_table([day], ['A'])['buy_ok'][0, 0]) is exp_valid
        labels = UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=True).label(
            ['A'], '1d', start_date=day, end_date=nxt, horizons=(1,), entry_offset_bars=0,
        )
        assert labels.iloc[0].status == ('valid' if exp_valid else 'excluded')
        assert labels.iloc[0].exclusion_reason == (None if exp_valid else 'entry_not_tradable')


@pytest.mark.parametrize('px_scale', [PriceScale.RAW, PriceScale.FORWARD_FACTOR], ids=['raw-df', 'adjusted-df'])
def test_missing_daily_row_keeps_hold_with_raw_fallback(_ashare_jan2026_calendar, px_scale):
    """NERE-3882 R1 P1-2 (I6): missing price_data_daily row preserves hold eligibility with valid fallback while buy/sell fail closed."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    day, nxt = DATES[:2]
    px = tag_price_scale(pd.DataFrame({'B': [10.0]}, index=[pd.Timestamp(day)]), px_scale)
    with duckdb.connect(':memory:') as conn:
        declare_market_db(conn, 'cn_equity')
        conn.execute(_DAILY_DDL)
        conn.execute("INSERT INTO price_data_daily VALUES ('B', CAST(? AS DATE), 10, 10.5, 9.5, 10, 100, 1000, 1, 11, 9, 0)", [nxt])
        for use_batch in (True, False):
            slot = build_jq_ashare_local(conn, start=day, end=nxt, calendar=_ashare_jan2026_calendar)
            if not use_batch:
                slot.bar_feed.read_execution_bars = slot.bar_feed.read_execution_bars
            provider = SlotDataProvider(slot=slot, frequency='1d')
            opts = dict(exec_price_df=px, execution_price_field='close')
            assert provider.filter_tradeable_stocks(day, ['B'], side='buy', **opts) == []
            assert provider.filter_tradeable_stocks(day, ['B'], side='sell', **opts) == []
            assert provider.filter_tradeable_stocks(day, ['B'], side='both', **opts) == []
            assert provider.filter_tradeable_stocks(day, ['B'], side='hold', **opts) == ['B']
            # Without fallback price, missing daily row remains excluded even for hold.
            assert provider.filter_tradeable_stocks(day, ['B'], side='hold', execution_price_field='close') == []


def test_minute_bar_without_limits_cannot_use_daily_hold_exception(_ashare_jan2026_calendar):
    """NERE-3882 R2 P1 (I6): 5min bar with NULL limits cannot inherit the daily missing-row fallback hold exception."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    day, nxt = DATES[:2]
    with duckdb.connect(':memory:') as conn:
        declare_market_db(conn, 'cn_equity')
        conn.execute(_DAILY_DDL)
        conn.execute("INSERT INTO price_data_daily VALUES ('B', ?, 10, 10.5, 9.5, 10, 100, 1000, 1, 11, 9, 0)", [nxt])
        conn.execute(
            'CREATE TABLE price_data_5m AS SELECT * REPLACE (CAST(date AS TIMESTAMP) AS date) '
            'FROM price_data_daily WHERE FALSE'
        )
        conn.execute(
            "INSERT INTO price_data_5m VALUES ('B', '2026-01-06 10:25:00', "
            '10, 10.5, 9.5, 10, 100, 1000, 1, NULL, NULL, 0)'
        )
        slot = build_jq_ashare_local(conn, start=day, end=nxt, calendar=_ashare_jan2026_calendar)
        provider = SlotDataProvider(slot=slot, frequency='5min')
        assert provider.filter_tradeable_stocks(
            f'{day} 02:20Z', ['B'], side='hold', execution_price_field='close',
        ) == []
