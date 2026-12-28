"""Independent clock boundaries and the frozen daily calendar regression."""
import hashlib
import json
from pathlib import Path
import pickle

import pandas as pd
import pandas_market_calendars as pmc
import pytest

from utils.config import load_yaml_raw
from utils.session_calendar import DEFAULT_OVERRIDES, SessionCalendar
from utils.time_axis import BarSchedule
from utils.trading_calendar import CalendarCoverageError, TradingCalendar


def ts(value):
    return pd.Timestamp(value, tz='UTC')


@pytest.fixture(scope='module')
def nq():
    return SessionCalendar('NQ', '2026-01-01', '2026-12-31')


@pytest.fixture(scope='module')
def ashare():
    return SessionCalendar('XSHG', '2016-01-04', '2026-09-30')


@pytest.mark.parametrize('day,opening,closing,overnight,maintenance,next_open', [
    ('2026-12-01', '14:30', '21:00', '2026-11-30 23:00', '22:00', '23:00'),
    ('2026-07-07', '13:30', '20:00', '2026-07-06 22:00', '21:00', '22:00'),
    ('2026-03-09', '13:30', '20:00', '2026-03-08 22:00', '21:00', '22:00'),
    ('2026-11-02', '14:30', '21:00', '2026-11-01 23:00', '22:00', '23:00'),
])
def test_dst_rth_eth_boundaries_and_grid(nq, day, opening, closing, overnight, maintenance, next_open):
    a, b = ts(f'{day} {opening}'), ts(f'{day} {closing}')
    assert nq.session_at(a - pd.Timedelta(minutes=1), 'RTH') is None
    assert nq.session_at(a, 'RTH').session_date == day
    assert nq.session_at(b - pd.Timedelta(minutes=1), 'RTH').session_date == day
    assert nq.session_at(b, 'RTH') is None
    assert nq.session_at(ts(overnight)).session_date == day
    close, restart = ts(f'{day} {maintenance}'), ts(f'{day} {next_open}')
    assert nq.session_at(close - pd.Timedelta(minutes=1)).session_date == day
    assert nq.session_at(close) is None
    assert nq.session_at(restart - pd.Timedelta(minutes=1)) is None
    assert nq.session_at(restart).session_date == str(pd.Timestamp(day).date() + pd.Timedelta(days=1))
    for freq, count in [('1min', 390), ('5min', 78)]:
        grid = nq.expected_bar_opens(day, freq, 'RTH')
        assert len(grid) == count
        assert grid.equals(pd.date_range(a, b, freq=freq, inclusive='left'))
    eth = nq.expected_bar_opens(day, '5min')
    assert len(eth) == 276
    assert eth[0] == ts(overnight)
    assert eth[-1] == close - pd.Timedelta(minutes=5)
    assert nq.expected_bar_opens_in_range(close, restart, '1min').empty


@pytest.mark.parametrize('day,opening,closing,count', [
    ('2026-11-27', '14:30', '18:00', 42),
    ('2026-12-24', '14:30', '18:00', 42),
    ('2026-07-02', '13:30', '20:00', 78),
    ('2025-07-03', '13:30', '17:00', 42),
])
def test_reference_early_closes(day, opening, closing, count):
    cal = SessionCalendar('ES', '2025-01-01', '2026-12-31')
    grid = cal.expected_bar_opens(day, '5min', 'RTH')
    assert len(grid) == count
    assert grid[0] == ts(f'{day} {opening}')
    assert grid[-1] == ts(f'{day} {closing}') - pd.Timedelta(minutes=5)


def test_nyse_holiday_intersection(nq):
    assert nq.session_at(ts('2026-11-26 15:00')) is not None
    assert nq.session_at(ts('2026-11-26 15:00'), 'RTH') is None
    assert nq.expected_bar_opens('2026-11-26', '1min', 'RTH').empty
    assert nq.expected_bar_opens('2026-12-25', '1min').empty


def test_xshg_lunch_and_half_open_boundaries(ashare):
    for clock, expected in [('01:29', False), ('01:30', True), ('03:29', True),
                            ('03:30', False), ('04:59', False), ('05:00', True),
                            ('06:59', True), ('07:00', False)]:
        for view in ('ETH', 'RTH'):
            assert (ashare.session_at(ts(f'2026-09-30 {clock}'), view) is not None) == expected
    for freq, count in [('1min', 240), ('5min', 48)]:
        eth = ashare.expected_bar_opens('2026-09-30', freq)
        assert len(eth) == count
        assert eth.equals(ashare.expected_bar_opens('2026-09-30', freq, 'RTH'))
        assert eth.is_monotonic_increasing and eth.is_unique and str(eth.tz) == 'UTC'
    assert ashare.expected_bar_opens_in_range(ts('2026-09-30 03:30'), ts('2026-09-30 05:00'), '1min').empty
    assert ashare.session_at(ts('2026-09-27 02:00')) is None


def test_range_uses_session_anchor_not_query_start(nq):
    grid = nq.expected_bar_opens_in_range(ts('2026-12-01 14:32'), ts('2026-12-01 14:41'), '5min', 'RTH')
    assert grid.equals(pd.DatetimeIndex([ts('2026-12-01 14:35'), ts('2026-12-01 14:40')]))
    overnight = nq.expected_bar_opens_in_range(ts('2026-12-01 21:55'), ts('2026-12-01 23:05'), '5min')
    assert overnight.equals(pd.DatetimeIndex([ts('2026-12-01 21:55'), ts('2026-12-01 23:00')]))


@pytest.mark.parametrize('value', [pd.Timestamp('2026-09-30'), pd.NaT,
                                  pd.Timestamp('2026-09-30', tz='Asia/Shanghai'),
                                  pd.Timestamp('2026-09-30', tz='Europe/London')])
def test_reject_non_utc(ashare, value):
    with pytest.raises(ValueError, match='UTC'):
        ashare.session_at(value)
    with pytest.raises(ValueError, match='UTC'):
        ashare.expected_bar_opens_in_range(value, ts('2026-09-30 07:00'), '1min')


def test_etc_utc_accepted(ashare):
    assert ashare.session_at(pd.Timestamp('2026-09-30 02:00', tz='Etc/UTC')) is not None


@pytest.mark.parametrize('frequency', ['0min', '-1min', 'bad', '', '1month', None, 5])
def test_frequency_validation(ashare, frequency):
    with pytest.raises(ValueError):
        ashare.expected_bar_opens('2026-09-30', frequency)


def test_coverage_including_overnight_edges(ashare):
    for day in ['2016-01-03', '2026-10-01']:
        with pytest.raises(CalendarCoverageError):
            ashare.session_at(ts(f'{day} 02:00'))
        with pytest.raises(CalendarCoverageError):
            ashare.expected_bar_opens(day, '1min')
    cal = SessionCalendar('NQ', '2026-12-01', '2026-12-01')
    assert cal.session_at(ts('2026-11-30 23:00')).session_date == '2026-12-01'
    with pytest.raises(CalendarCoverageError):
        cal.session_at(ts('2026-12-01 23:00'))
    with pytest.raises(CalendarCoverageError):
        ashare.expected_bar_opens_in_range(ts('2026-09-30 07:00'), ts('2026-10-01 00:01'), '1min')


def test_invalid_config_and_view(ashare):
    with pytest.raises(ValueError):
        SessionCalendar('NQ')
    with pytest.raises(ValueError):
        SessionCalendar('XSHG', '2026-09-30', '2016-01-04')
    with pytest.raises(ValueError):
        ashare.session_at(ts('2026-09-30 02:00'), 'bad')
    with pytest.raises(ValueError):
        ashare.expected_bar_opens_in_range(ts('2026-09-30 06:00'), ts('2026-09-30 02:00'), '1min')


def test_override_dates_segments_and_hash(tmp_path):
    base = SessionCalendar('XSHG', '2026-09-25', '2026-09-30')
    spec = load_yaml_raw(DEFAULT_OVERRIDES)
    corrections = spec['calendars']['XSHG']
    corrections['remove_sessions'] = [{'session_date': '2026-09-28', 'source': 'synthetic test closure'}]
    corrections['add_sessions'] = [{'session_date': '2026-09-27', 'source': 'synthetic test opening',
                                    'segments': [['2026-09-27T01:30Z', '2026-09-27T02:30Z']]}]
    corrections['special_sessions'] = [{'session_date': '2026-09-30', 'source': 'synthetic early close',
                                        'segments': [['2026-09-30T01:30Z', '2026-09-30T02:30Z']]}]
    path = tmp_path / 'overrides.json'
    path.write_text(json.dumps(spec))
    changed = SessionCalendar('XSHG', '2026-09-25', '2026-09-30', overrides_path=path)
    assert changed.calendar_hash != base.calendar_hash
    assert changed.session_at(ts('2026-09-28 02:00')) is None
    assert changed.session_at(ts('2026-09-27 02:00')).session_date == '2026-09-27'
    assert len(changed.expected_bar_opens('2026-09-30', '5min')) == 12
    assert changed.expected_bar_opens('2026-09-30', '5min').equals(changed.expected_bar_opens('2026-09-30', '5min', 'RTH'))
    assert len(changed.calendar_hash) == 64
    int(changed.calendar_hash, 16)
    assert changed.calendar_hash == SessionCalendar('XSHG', '2026-09-25', '2026-09-30', overrides_path=path).calendar_hash
    corrections['special_sessions'][0]['source'] = 'updated verification record'
    path.write_text(json.dumps(spec))
    assert changed.calendar_hash != SessionCalendar('XSHG', '2026-09-25', '2026-09-30', overrides_path=path).calendar_hash


def test_daily_dates_and_fingerprint_regression(ashare):
    days = ashare.sessions()
    assert len(days) == 2611
    old = TradingCalendar(days, '2016-01-04', '2026-09-30', 'LOCAL_A_SHARE_XSHG_CROSSCHECKED')
    new = TradingCalendar.from_pmc()
    assert old.fingerprint == new.fingerprint == \
        'efd8f921da9c8ae20aec39c7c3c73502ad470c8051851133e7af17a9ac0703ea'
    assert old.sessions().equals(new.sessions())


def test_reference_override_uses_intersection():
    cal = SessionCalendar('NQ', '2026-12-01', '2026-12-02', rth_reference_calendar='XSHG')
    assert cal.expected_bar_opens('2026-12-01', '5min', 'RTH').equals(
        pd.date_range(ts('2026-12-01 01:30'), periods=24, freq='5min').append(
            pd.date_range(ts('2026-12-01 05:00'), periods=24, freq='5min')))


def test_cme_historical_intraday_pause():
    cal = SessionCalendar('CME_Equity', '2019-12-02', '2019-12-03')
    assert cal.session_at(ts('2019-12-02 21:14')) is not None
    assert cal.session_at(ts('2019-12-02 21:15')) is None
    assert cal.session_at(ts('2019-12-02 21:29')) is None
    assert cal.session_at(ts('2019-12-02 21:30')) is not None
    grid = cal.expected_bar_opens('2019-12-02', '5min')
    assert ts('2019-12-02 21:15') not in grid
    assert ts('2019-12-02 21:30') in grid


@pytest.mark.parametrize('entry', [
    {'session_date': '2026-09-30', 'source': '',
     'segments': [['2026-09-30T01:30Z', '2026-09-30T02:30Z']]},
    {'session_date': '2026-09-30', 'source': 'synthetic',
     'segments': [['2026-09-30T01:30', '2026-09-30T02:30']]},
    {'session_date': '2026-09-30', 'source': 'synthetic',
     'segments': [['2026-09-30T02:30Z', '2026-09-30T01:30Z']]},
    {'session_date': '2026-09-30', 'source': 'synthetic',
     'segments': [['2026-09-30T01:30Z', '2026-09-30T03:30Z'],
                  ['2026-09-30T02:30Z', '2026-09-30T04:30Z']]},
])
def test_reject_invalid_corrections(tmp_path, entry):
    path = tmp_path / 'overrides.json'
    path.write_text(json.dumps({'schema_version': 1, 'calendars': {'XSHG': {'special_sessions': [entry]}}}))
    with pytest.raises(ValueError):
        SessionCalendar('XSHG', '2026-09-30', '2026-09-30', overrides_path=path)


def test_verified_date_operations_match_master_exactly():
    verified = SessionCalendar.from_pmc()
    assert len(verified.sessions()) == 2611
    # Frozen identity supplied by the independently cross-checked pre-S1 calendar.
    assert verified.fingerprint == 'efd8f921da9c8ae20aec39c7c3c73502ad470c8051851133e7af17a9ac0703ea'
    core = SessionCalendar('XSHG', '2024-09-27', '2024-10-09')
    expected = pd.DatetimeIndex(['2024-09-27', '2024-09-30', '2024-10-08', '2024-10-09'])
    explicit = SessionCalendar.from_sessions(expected, '2024-09-27', '2024-10-09')
    legacy = TradingCalendar(expected, '2024-09-27', '2024-10-09')
    price = pd.DataFrame({'close': [3.1, 12.5]}, index=expected[[0, -1]].rename('date'))
    aligned = pd.DataFrame({'close': [3.1, float('nan'), float('nan'), 12.5]}, index=expected.rename('date'))
    for cal in (core, explicit, legacy, verified):
        pd.testing.assert_index_equal(cal.sessions('2024-09-27', '2024-10-09'), expected, exact=True)
        pd.testing.assert_index_equal(cal.previous_sessions('2024-10-08', 2), expected[:2], exact=True)
        pd.testing.assert_index_equal(cal.next_sessions('2024-09-30', 2), expected[2:], exact=True)
        pd.testing.assert_frame_equal(cal.align(price), aligned, check_exact=True)
    assert explicit.fingerprint == legacy.fingerprint
    with pytest.raises(ValueError, match='verified dates only'):
        explicit.bar_grid('1d')


def test_legacy_calendar_pickle_state_keeps_verified_dates():
    old = TradingCalendar(['2026-01-05', '2026-01-06'], '2026-01-05', '2026-01-06')
    days, fingerprint = old.sessions(), old.fingerprint
    old.__dict__['_sessions'] = old.__dict__.pop('_session_dates')
    restored = pickle.loads(pickle.dumps(old))
    pd.testing.assert_index_equal(restored.sessions(), days, exact=True)
    assert restored.fingerprint == fingerprint


def test_custom_sessions_overnight_dst_and_holiday_overrides():
    cal = SessionCalendar('custom_fx', '2026-03-06', '2026-03-11', custom_sessions={
        'timezone': 'America/New_York',
        'weekdays': [0, 1, 2, 3, 4],
        'dates': ['2026-03-07'],
        'segments': [{'open': '17:00', 'close': '16:00'}],
        'overrides': {'2026-03-09': [{'open': '17:00', 'close': '12:00'}], '2026-03-10': None},
    })
    expected = pd.DataFrame({
        'timestamp_utc': pd.to_datetime(['2026-03-06 21:00', '2026-03-07 21:00',
                                        '2026-03-09 16:00', '2026-03-11 20:00'], utc=True),
        'session_id': ['2026-03-06', '2026-03-07', '2026-03-09', '2026-03-11'],
    })
    pd.testing.assert_frame_equal(cal.bar_grid('1d'), expected, check_exact=True)
    assert cal.session_at(ts('2026-03-06 22:00')).session_date == '2026-03-07'
    assert cal.session_at(ts('2026-03-08 21:00')).session_date == '2026-03-09'
    assert cal.session_at(ts('2026-03-09 16:00')) is None
    assert cal.session_at(ts('2026-03-09 22:00')) is None
    assert cal.session_at(ts('2026-03-11 18:00'), frequency='1d') is None
    for row in expected.itertuples():
        assert cal.session_at(row.timestamp_utc, frequency='1d').session_date == row.session_id


def test_custom_anchor_local_time_and_invalid_dst():
    template = {'timezone': 'America/New_York', 'dates': ['2026-03-08'],
                'segments': [{'open': '01:00', 'close': '04:00'}]}
    cal = SessionCalendar('custom', '2026-03-08', '2026-03-08', custom_sessions=template, daily_anchor='03:30')
    timestamp = ts('2026-03-08 07:30')
    assert cal.bar_grid('1d').timestamp_utc.tolist() == [timestamp]
    assert cal.session_at(timestamp, frequency='1d').session_date == '2026-03-08'
    template['segments'][0]['open'] = '02:30'
    with pytest.raises(ValueError, match='nonexistent'):
        SessionCalendar('custom', '2026-03-08', '2026-03-08', custom_sessions=template)


@pytest.mark.parametrize('name', ['24/7', '24/5', 'FOREX', 'NYSE', 'JPX', 'CME Globex Equity'])
def test_global_pmc_daily_grid_round_trips(name):
    cal = SessionCalendar(name, '2026-03-06', '2026-03-12')
    daily = cal.bar_grid('1d')
    assert not daily.empty
    for row in daily.itertuples():
        assert cal.session_at(row.timestamp_utc, frequency='1d').session_date == row.session_id
    if name in ('24/7', '24/5'):
        monday = daily.loc[daily.session_id == '2026-03-09', 'timestamp_utc'].iloc[0]
        assert cal.session_at(monday).session_date == '2026-03-10'


@pytest.mark.parametrize('name', pmc.get_calendar_names())
def test_all_pmc_names_load(name):
    cal = SessionCalendar(name, '2026-03-09', '2026-03-12')
    assert cal.sessions().is_monotonic_increasing


@pytest.mark.parametrize('day,close', [('2026-03-10', '19:00'), ('2026-12-10', '20:00')])
def test_santiago_uses_dynamic_exchange_closes(day, close):
    cal = SessionCalendar('XSGO', day, day)
    assert cal.bar_grid('1d').timestamp_utc.tolist() == [ts(f'{day} {close}')]


def test_wall_clock_anchor_round_trips_without_validating_unrelated_early_close():
    cal = SessionCalendar('NYSE', '2026-11-23', '2026-11-27', daily_anchor='15:30')
    schedule = BarSchedule(cal, '1d')
    grid = schedule.grid('2026-11-23', '2026-11-23')
    key = ts('2026-11-23 20:30')
    assert grid.timestamp_utc.tolist() == [key]
    assert cal.session_at(key, frequency='1d').session_date == '2026-11-23'
    assert schedule.available_at(key) == ts('2026-11-23 21:00')
    assert cal.session_at(ts('2026-11-27 20:30'), frequency='1d') is None
    with pytest.raises(ValueError, match='outside the trading session 2026-11-27'):
        schedule.grid('2026-11-27', '2026-11-27')


@pytest.mark.parametrize('day,close,has_break', [
    ('2000-05-19', '06:00', True),
    ('2000-05-22', '06:00', False),
    ('2026-03-09', '06:30', False),
])
@pytest.mark.parametrize('view', ['ETH', 'RTH'])
def test_xkrx_grid_respects_lunch_break_discontinuation(day, close, has_break, view):
    cal = SessionCalendar('XKRX', day, day)
    expected = pd.date_range(ts(f'{day} 00:00'), ts(f'{day} {close}'), freq='min', inclusive='left')
    if has_break:
        expected = expected[(expected < ts(f'{day} 03:00')) | (expected >= ts(f'{day} 04:00'))]
    pd.testing.assert_index_equal(cal.expected_bar_opens(day, '1min', view=view), expected.rename('start_utc'))


def test_same_verified_clock_has_one_identity():
    pmc_cal = SessionCalendar.from_pmc('2024-09-27', '2024-10-11')
    verified = SessionCalendar.from_verified_sessions(pmc_cal.sessions(), pmc_cal.start, pmc_cal.end)
    assert verified.sessions().equals(pmc_cal.sessions())
    for day in pmc_cal.sessions():
        assert verified.session_on(day).segments == pmc_cal.session_on(day).segments
    assert verified.calendar_hash == pmc_cal.calendar_hash
    assert verified.verify_pmc_consistency().calendar_hash == pmc_cal.calendar_hash


def test_builtin_utc_24x7_and_binance_utc_hash_parity_nere3166():
    """C1 (I2): Built-in UTC_24X7 and BINANCE_UTC construct without slot/custom_sessions and preserve hash."""
    from data_pipeline.extractors.public_markets.binance import SESSIONS
    from utils.session_calendar import BINANCE_UTC, UTC_24X7

    legacy = SessionCalendar('BINANCE_UTC', '2024-11-01', '2026-10-31', custom_sessions=SESSIONS)
    builtin_binance = SessionCalendar(BINANCE_UTC, '2024-11-01', '2026-10-31')
    builtin_utc = SessionCalendar(UTC_24X7, '2024-11-01', '2026-10-31')

    assert builtin_binance.calendar_id == 'BINANCE_UTC'
    assert builtin_binance.rth_reference_calendar == 'BINANCE_UTC'
    assert builtin_binance.timezone == 'UTC'
    assert builtin_binance.calendar_hash == legacy.calendar_hash
    assert builtin_binance.sessions().equals(legacy.sessions())

    assert builtin_utc.calendar_id == 'UTC_24X7'
    assert builtin_utc.rth_reference_calendar == 'UTC_24X7'
    assert builtin_utc.timezone == 'UTC'
    assert len(builtin_utc.calendar_hash) == 64
    assert builtin_utc.sessions().equals(legacy.sessions())
    assert builtin_utc.calendar_hash != builtin_binance.calendar_hash


@pytest.mark.parametrize('cal_id', ['UTC_24X7', 'BINANCE_UTC'])
def test_utc_24x7_midnight_half_open_boundary_uniqueness_nere3166(cal_id):
    """C2 (I2): Exact 00:00:00 UTC midnight belongs uniquely to the new session under half-open [open, close)."""
    cal = SessionCalendar(cal_id, '2026-03-06', '2026-03-10')
    # Spans Friday through Tuesday (crossing weekend and US DST 2026-03-08 with exact 24 hourly UTC bars).
    assert len(cal.sessions()) == 5
    for day in ('2026-03-06', '2026-03-07', '2026-03-08', '2026-03-09', '2026-03-10'):
        assert cal.session_on(day, 'ETH') == cal.session_on(day, 'RTH')
        assert len(cal.expected_bar_opens(day, '1h')) == 24

    # Exact midnight boundary timestamps map uniquely to one session_date.
    probes = pd.DatetimeIndex([
        ts('2026-03-07 23:59:59.999999999'),
        ts('2026-03-08 00:00:00'),
        ts('2026-03-08 00:00:00.000000001'),
        ts('2026-03-09 00:00:00'),
    ])
    expected_dates = ['2026-03-07', '2026-03-08', '2026-03-08', '2026-03-09']
    for stamp, expected in zip(probes, expected_dates):
        assert cal.session_at(stamp, 'ETH').session_date == expected
        assert cal.session_at(stamp, 'RTH').session_date == expected
    assert cal.session_dates_at(probes).tolist() == expected_dates

    # Intraday grids across midnight never duplicate or drop 00:00:00 UTC.
    hourly = cal.expected_bar_opens_in_range(ts('2026-03-07 22:00:00'), ts('2026-03-08 02:00:00'), '1h')
    assert hourly.tolist() == [
        ts('2026-03-07 22:00:00'), ts('2026-03-07 23:00:00'),
        ts('2026-03-08 00:00:00'), ts('2026-03-08 01:00:00'),
    ]
    grid_4h = cal.bar_grid('4h', '2026-03-07', '2026-03-08')
    midnight_rows = grid_4h.loc[grid_4h.timestamp_utc == ts('2026-03-08 00:00:00')]
    assert len(midnight_rows) == 1 and midnight_rows.session_id.iloc[0] == '2026-03-08'

    # Daily anchor round-trips unambiguously for both close and open anchors.
    assert cal.session_at(ts('2026-03-08 00:00:00'), frequency='1d').session_date == '2026-03-07'
    assert cal.session_at(ts('2026-03-11 00:00:00'), frequency='1d').session_date == '2026-03-10'
    open_anchored = SessionCalendar(cal_id, '2026-03-06', '2026-03-10', daily_anchor='open')
    assert open_anchored.session_at(ts('2026-03-08 00:00:00'), frequency='1d').session_date == '2026-03-08'
    with pytest.raises(CalendarCoverageError):
        cal.session_at(ts('2026-03-11 00:00:00'))


@pytest.mark.parametrize(('cal_factory', 'expected_annual'), [
    (lambda: None, 252.0),
    (lambda: SessionCalendar('UTC_24X7', '2026-03-09', '2026-03-09'), 365.0),
    (lambda: SessionCalendar('BINANCE_UTC', '2026-03-01', '2026-03-10'), 365.0),
    (lambda: SessionCalendar('24/7', '2026-03-06', '2026-03-12'), 365.0),
    (lambda: SessionCalendar('XSHG', '2026-03-02', '2026-03-13'), 252.0),
    (lambda: SessionCalendar('NYSE', '2026-03-02', '2026-03-13'), 252.0),
    (lambda: SessionCalendar('CME Globex Equity', '2026-03-02', '2026-03-13'), 252.0),
    (lambda: SessionCalendar('SHFE_RB', '2026-03-02', '2026-03-13'), 252.0),
    (lambda: SessionCalendar('custom_6d', '2026-03-02', '2026-03-15', custom_sessions={
        'timezone': 'UTC', 'weekdays': [0, 1, 2, 3, 4, 6],
        'segments': [{'open': '00:00', 'close': '12:00'}],
    }), 365.0 * 6 / 7),
    (lambda: SessionCalendar.from_sessions(pd.date_range('2026-03-01', '2026-03-14'), '2026-03-01', '2026-03-14'), 365.0),
    (lambda: TradingCalendar(pd.bdate_range('2026-03-02', '2026-03-13'), '2026-03-02', '2026-03-13'), 252.0),
    (lambda: TradingCalendar(
        (days := pd.date_range('2026-03-01', '2026-03-14'))[days.weekday.isin([6, 0, 1, 2, 3])],
        '2026-03-01', '2026-03-14',
    ), 252.0),
    (lambda: SessionCalendar('custom_sun_thu', '2026-03-01', '2026-03-14', custom_sessions={
        'timezone': 'UTC', 'weekdays': [6, 0, 1, 2, 3],
        'segments': [{'open': '07:00', 'close': '15:00'}],
    }), 252.0),
], ids=[
    'none', 'utc-24x7-1d', 'binance-utc', 'pmc-24x7', 'xshg', 'nyse', 'cme', 'shfe-rb',
    'custom-6d', 'date-only-7d', 'date-only-5d', 'date-only-sun-thu-5d', 'custom-sun-thu-5d',
])
def test_calendar_annual_sessions_single_source_of_truth_nere3166(cal_factory, expected_annual):
    """C2 (I2): calendar_annual_sessions derives 365.0 for 7-day, 252.0 for <=5-day, scaled for 6-day."""
    from utils.session_calendar import calendar_annual_sessions

    assert calendar_annual_sessions(cal_factory()) == pytest.approx(expected_annual)


def test_calendar_hash_is_pure_semantic_and_ignores_package_versions_nere3274(tmp_path, monkeypatch):
    """NERE-3274 (I2): calendar_hash is invariant to pmc/exchange-calendars/tzdata version drift,
    and changes whenever holidays, half-days, or overrides_sha256 change."""
    import importlib.metadata
    import utils.session_calendar as sc

    base = SessionCalendar('XSHG', '2026-09-25', '2026-09-30')
    base_hash = base.calendar_hash

    monkeypatch.setattr(sc.pmc, '__version__', '99.0.0-synthetic')
    monkeypatch.setattr(
        importlib.metadata,
        'version',
        lambda pkg: {'exchange-calendars': '99.1.0', 'tzdata': '2099.9'}.get(pkg, '0.0.0'),
    )
    drifted = SessionCalendar('XSHG', '2026-09-25', '2026-09-30')
    assert drifted.calendar_hash == base_hash

    # Any holiday removal, half-day change, or overrides_sha256 change alters calendar_hash.
    spec = load_yaml_raw(DEFAULT_OVERRIDES)
    spec_removed = json.loads(json.dumps(spec))
    spec_removed['calendars']['XSHG']['remove_sessions'] = [
        {'session_date': '2026-09-28', 'source': 'synthetic holiday'}
    ]
    p_removed = tmp_path / 'removed.json'
    p_removed.write_text(json.dumps(spec_removed), encoding='utf-8')
    cal_removed = SessionCalendar('XSHG', '2026-09-25', '2026-09-30', overrides_path=p_removed)
    assert cal_removed.calendar_hash != base_hash

    spec_halfday = json.loads(json.dumps(spec))
    spec_halfday['calendars']['XSHG']['special_sessions'] = [
        {'session_date': '2026-09-30', 'source': 'synthetic half-day',
         'segments': [['2026-09-30T01:30Z', '2026-09-30T03:30Z']]}
    ]
    p_halfday = tmp_path / 'halfday.json'
    p_halfday.write_text(json.dumps(spec_halfday), encoding='utf-8')
    cal_halfday = SessionCalendar('XSHG', '2026-09-25', '2026-09-30', overrides_path=p_halfday)
    assert cal_halfday.calendar_hash != base_hash
    assert cal_halfday.calendar_hash != cal_removed.calendar_hash

    # Same sessions but mutated overrides_sha256 (source note changed) still changes hash.
    spec_halfday['calendars']['XSHG']['special_sessions'][0]['source'] = 'updated note'
    p_halfday.write_text(json.dumps(spec_halfday), encoding='utf-8')
    cal_meta = SessionCalendar('XSHG', '2026-09-25', '2026-09-30', overrides_path=p_halfday)
    assert cal_meta.calendar_hash != cal_halfday.calendar_hash


@pytest.mark.parametrize("package", ["exchange-calendars", "tzdata"])
def test_calendar_hash_ignores_dependency_version(monkeypatch, package):
    """NERE-3274 R1 P1-3: individually perturb exchange-calendars and tzdata across both metadata.version and module-level binding."""
    from importlib import metadata
    import utils.session_calendar as sc

    args = ("XSHG", "2026-09-25", "2026-09-30")
    baseline = sc.SessionCalendar(*args).calendar_hash
    original = metadata.version

    def drifted(name):
        return "9999.0" if name == package else original(name)

    monkeypatch.setattr(metadata, "version", drifted)
    monkeypatch.setattr(sc, "version", drifted, raising=False)
    assert sc.SessionCalendar(*args).calendar_hash == baseline


@pytest.mark.parametrize(
    ("cal_factory", "frequency", "series_unit", "expected"),
    [
        # W-MON sparse custom calendar (Mondays only)
        (lambda: SessionCalendar('W_MON', '2025-01-01', '2025-12-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0], 'segments': [{'open': '09:00', 'close': '16:00'}],
        }), '1d', 'session', 365.0 / 7.0),
        (lambda: SessionCalendar('W_MON', '2025-01-01', '2025-12-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0], 'segments': [{'open': '09:00', 'close': '16:00'}],
        }), '1h', 'session', 365.0 / 7.0),
        (lambda: SessionCalendar('W_MON', '2025-01-01', '2025-12-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0], 'segments': [{'open': '09:00', 'close': '16:00'}],
        }), '4h', 'session', 365.0 / 7.0),
        (lambda: SessionCalendar('W_MON', '2025-01-01', '2025-12-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0], 'segments': [{'open': '09:00', 'close': '16:00'}],
        }), '1w', 'session', 52.0),
        # Multi-weekday sparse calendars (2, 3, 4 weekdays)
        (lambda: SessionCalendar('W_2D', '2025-01-01', '2025-01-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0, 3], 'segments': [{'open': '09:00', 'close': '15:00'}],
        }), '1d', 'session', 365.0 * 2.0 / 7.0),
        (lambda: SessionCalendar('W_3D', '2025-01-01', '2025-01-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0, 2, 4], 'segments': [{'open': '09:00', 'close': '15:00'}],
        }), '1d', 'session', 365.0 * 3.0 / 7.0),
        (lambda: SessionCalendar('W_4D', '2025-01-01', '2025-01-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0, 1, 2, 3], 'segments': [{'open': '09:00', 'close': '15:00'}],
        }), '1d', 'session', 365.0 * 4.0 / 7.0),
        # Weekly 1w always 52.0 across calendars (including None)
        (lambda: None, '1w', 'session', 52.0),
        (lambda: SessionCalendar('UTC_24X7', '2025-01-01', '2025-12-31'), '1w', 'session', 52.0),
        (lambda: SessionCalendar('XSHG', '2025-01-01', '2025-12-31'), '1w', 'session', 52.0),
        # Intraday session-unit zero drift
        (lambda: SessionCalendar('XSHG', '2025-01-01', '2025-01-31'), '1m', 'session', 252.0),
        (lambda: SessionCalendar('XSHG', '2025-01-01', '2025-01-31'), '1h', 'session', 252.0),
        (lambda: SessionCalendar('XSHG', '2025-01-01', '2025-01-31'), '4h', 'session', 252.0),
        (lambda: SessionCalendar('UTC_24X7', '2025-01-01', '2025-01-31'), '1m', 'session', 365.0),
        (lambda: SessionCalendar('UTC_24X7', '2025-01-01', '2025-01-31'), '1h', 'session', 365.0),
        (lambda: SessionCalendar('UTC_24X7', '2025-01-01', '2025-01-31'), '4h', 'session', 365.0),
        # Intraday period-unit multiplies by regular bars/session
        (lambda: SessionCalendar('UTC_24X7', '2025-01-01', '2025-01-31'), '1h', 'period', 365.0 * 24.0),
        (lambda: SessionCalendar('UTC_24X7', '2025-01-01', '2025-01-31'), '4h', 'period', 365.0 * 6.0),
        # Explicit dates-only full-year sparse calendar freezes static basis from declared dates (fencepost-free)
        (lambda: SessionCalendar('DATES_52_MON', '2025-01-01', '2025-12-31', custom_sessions={
            'timezone': 'UTC',
            'dates': [d.strftime('%Y-%m-%d') for d in pd.date_range('2025-01-01', '2025-12-31', freq='W-MON')],
            'segments': [{'open': '09:00', 'close': '16:00'}],
        }), '1d', 'session', 365.0 / 7.0),
        (lambda: SessionCalendar('DATES_12_MONTHLY', '2025-01-01', '2025-12-31', custom_sessions={
            'timezone': 'UTC',
            'dates': [f'2025-{m:02d}-01' for m in range(1, 13)],
            'segments': [{'open': '09:00', 'close': '16:00'}],
        }), '1d', 'session', 365.0 * 11.0 / 334.0),
    ],
)
def test_calendar_annual_periods_contract_nere3476(cal_factory, frequency, series_unit, expected):
    """NERE-3476 (I1/I2): declarative static annualization across 1w, sparse custom, and intraday."""
    from utils.session_calendar import calendar_annual_periods, calendar_annual_sessions

    cal = cal_factory()
    assert calendar_annual_periods(cal, frequency, series_unit=series_unit) == pytest.approx(expected)
    if frequency == '1d' and series_unit == 'session':
        assert calendar_annual_sessions(cal) == pytest.approx(expected)


def test_calendar_annual_periods_fail_closed_and_i1_static_nere3476():
    """NERE-3476: 1M stays fail-closed; W-MON basis is invariant to coverage truncation and holidays."""
    from utils.session_calendar import calendar_annual_periods

    w_mon_2y = SessionCalendar('W_MON', '2025-01-01', '2026-12-31', custom_sessions={
        'timezone': 'UTC', 'weekdays': [0], 'overrides': {'2025-01-06': None},
        'segments': [{'open': '09:00', 'close': '16:00'}],
    })
    w_mon_1y = SessionCalendar('W_MON', '2025-01-01', '2025-12-31', custom_sessions={
        'timezone': 'UTC', 'weekdays': [0], 'overrides': {'2025-01-06': None},
        'segments': [{'open': '09:00', 'close': '16:00'}],
    })
    assert calendar_annual_periods(w_mon_2y, '1d') == pytest.approx(365.0 / 7.0)
    assert calendar_annual_periods(w_mon_1y, '1d') == pytest.approx(365.0 / 7.0)

    # NERE-3476 R1 P1-1: dates-only custom_sessions freezes basis from full declared dates across query windows
    d_start, d_end = '2024-01-01', '2025-12-31'
    mon_dates = pd.date_range(d_start, d_end, freq='W-MON')
    mon_spec = {'timezone': 'UTC', 'dates': mon_dates.strftime('%Y-%m-%d').tolist(),
                'segments': [{'open': '09:00', 'close': '16:00'}]}
    for stop in (d_end, '2024-12-31', '2024-01-13'):
        cal_win = SessionCalendar('DATE_MON', d_start, stop, custom_sessions=mon_spec)
        assert calendar_annual_periods(cal_win) == pytest.approx(365.0 / 7.0)

    # NERE-3476 R1 P1-2: series_unit='period' uses declared regular session despite leading half-day overrides
    short_day = [{'open': '09:00', 'close': '10:00'}]
    h_spec = {'timezone': 'UTC', 'weekdays': [0], 'segments': [{'open': '09:00', 'close': '13:00'}],
              'overrides': {'2025-01-06': short_day, '2025-01-13': short_day}}
    for stop in ('2025-01-19', '2025-03-31'):
        cal_h = SessionCalendar('H_MON', '2025-01-01', stop, custom_sessions=h_spec)
        assert calendar_annual_periods(cal_h, '1h', series_unit='period') == pytest.approx(365.0 / 7.0 * 4.0)

    with pytest.raises(ValueError, match='Invalid frequency'):
        calendar_annual_periods(w_mon_2y, '1M')
    with pytest.raises(ValueError, match='series_unit'):
        calendar_annual_periods(w_mon_2y, '1d', series_unit='invalid')  # type: ignore[arg-type]
