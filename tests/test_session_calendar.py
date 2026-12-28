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
    # NERE-3527 (I2): sub-week (<7d) explicit date calendars across weekends/holidays keep 252.0 (or 365*6/7 for 6d)
    (lambda: SessionCalendar('Weekday', '2026-12-04', '2026-12-09', custom_sessions={
        'timezone': 'UTC', 'dates': ['2026-12-04', '2026-12-07', '2026-12-08', '2026-12-09'],
        'segments': [{'open': '14:30', 'close': '14:50', 'open_day_offset': 0, 'close_day_offset': 0}],
    }), 252.0),
    (lambda: SessionCalendar('S3Ov', '2025-12-30', '2026-01-05', custom_sessions={
        'timezone': 'UTC', 'dates': ['2025-12-31', '2026-01-01', '2026-01-03'],
        'segments': [{'open': '23:50', 'close': '00:10', 'open_day_offset': -1, 'close_day_offset': 0}],
    }), 252.0),
    (lambda: SessionCalendar.from_sessions(
        ['2026-12-04', '2026-12-07', '2026-12-08', '2026-12-09'], '2026-12-04', '2026-12-09',
    ), 252.0),
    (lambda: SessionCalendar('Short6D', '2026-03-02', '2026-03-07', custom_sessions={
        'timezone': 'UTC',
        'dates': ['2026-03-02', '2026-03-03', '2026-03-04', '2026-03-05', '2026-03-06', '2026-03-07'],
        'segments': [{'open': '09:00', 'close': '15:00'}],
    }), 365.0 * 6 / 7),
], ids=[
    'none', 'utc-24x7-1d', 'binance-utc', 'pmc-24x7', 'xshg', 'nyse', 'cme', 'shfe-rb',
    'custom-6d', 'date-only-7d', 'date-only-5d', 'date-only-sun-thu-5d', 'custom-sun-thu-5d',
    'nere3527-short-6d-cross-weekend-custom', 'nere3527-short-4d-holiday-overnight-custom',
    'nere3527-short-6d-cross-weekend-from-sessions', 'nere3527-short-6d-six-weekdays-custom',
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


@pytest.mark.parametrize(
    ('calendar_id', 'sessions', 'start', 'end', 'expected_annual'),
    [
        # SF-D1: 2024 National Day 5-session window across 14 natural days (formerly 130.36)
        (
            'XSHG',
            ['2024-09-30', '2024-10-08', '2024-10-09', '2024-10-10', '2024-10-11'],
            '2024-09-29',
            '2024-10-12',
            252.0,
        ),
        (
            'LOCAL_A_SHARE_XSHG_CROSSCHECKED',
            ['2024-09-30', '2024-10-08', '2024-10-09', '2024-10-10', '2024-10-11'],
            '2024-09-29',
            '2024-10-12',
            252.0,
        ),
        # SF-D1: 2024 Spring Festival month 15-session window across 29 natural days (formerly 188.79)
        (
            'XSHG',
            [
                '2024-02-01', '2024-02-02', '2024-02-05', '2024-02-06', '2024-02-07',
                '2024-02-08', '2024-02-19', '2024-02-20', '2024-02-21', '2024-02-22',
                '2024-02-23', '2024-02-26', '2024-02-27', '2024-02-28', '2024-02-29',
            ],
            '2024-02-01',
            '2024-02-29',
            252.0,
        ),
        (
            'LOCAL_A_SHARE_XSHG_CROSSCHECKED',
            [
                '2024-02-01', '2024-02-02', '2024-02-05', '2024-02-06', '2024-02-07',
                '2024-02-08', '2024-02-19', '2024-02-20', '2024-02-21', '2024-02-22',
                '2024-02-23', '2024-02-26', '2024-02-27', '2024-02-28', '2024-02-29',
            ],
            '2024-02-01',
            '2024-02-29',
            252.0,
        ),
        # Other standard 5-day and 7-day calendars keep declarative basis even over sparse windows
        ('NYSE', ['2024-09-30', '2024-10-08', '2024-10-09'], '2024-09-29', '2024-10-12', 252.0),
        (
            'CME',
            ['2024-09-30', '2024-10-08', '2024-10-09', '2024-10-10', '2024-10-11'],
            '2024-09-29',
            '2024-10-12',
            252.0,
        ),
        ('CMEGlobex_Equity', ['2024-09-30', '2024-10-08', '2024-10-09'], '2024-09-29', '2024-10-12', 252.0),
        ('SHFE', ['2024-09-30', '2024-10-08', '2024-10-09'], '2024-09-29', '2024-10-12', 252.0),
        ('UTC_24X7', ['2024-09-30', '2024-10-08', '2024-10-09'], '2024-09-29', '2024-10-12', 365.0),
        ('BINANCE_UTC', ['2024-09-30', '2024-10-08', '2024-10-09'], '2024-09-29', '2024-10-12', 365.0),
        ('24/7', ['2024-09-30', '2024-10-08', '2024-10-09'], '2024-09-29', '2024-10-12', 365.0),
    ],
)
def test_standard_calendar_id_declarative_basis_across_holidays_nere3525(
    tmp_path, calendar_id, sessions, start, end, expected_annual,
):
    """NERE-3525 SF-D1 (I2): known standard calendar_ids bind declarative annual basis across holiday windows."""
    import duckdb
    from utils.session_calendar import calendar_annual_sessions, load_trading_calendar

    from_sess = SessionCalendar.from_sessions(sessions, start, end, calendar_id=calendar_id)
    trading = TradingCalendar(sessions, start, end, calendar_id=calendar_id)
    assert calendar_annual_sessions(from_sess) == pytest.approx(expected_annual)
    assert calendar_annual_sessions(trading) == pytest.approx(expected_annual)

    # load_trading_calendar must also yield the exact declarative basis on the same window.
    all_days = pd.date_range(start, end)
    open_set = set(pd.DatetimeIndex(sessions))
    conn = duckdb.connect(':memory:')
    try:
        conn.execute('CREATE TABLE trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN)')
        conn.executemany(
            'INSERT INTO trading_calendar VALUES (?, ?, ?)',
            [(calendar_id, d.date(), d in open_set) for d in all_days],
        )
        cfg = tmp_path / f'{calendar_id.replace("/", "_")}_{start}.json'
        cfg.write_text(json.dumps({'table': 'trading_calendar', 'calendar_id': calendar_id}), encoding='utf-8')
        loaded = load_trading_calendar(conn, config_path=cfg, verify_pmc=False)
    finally:
        conn.close()
    assert calendar_annual_sessions(loaded) == pytest.approx(expected_annual)


@pytest.mark.parametrize(
    ('sessions', 'start_a', 'end_a', 'start_b', 'end_b', 'expected_a', 'expected_b', 'max_ratio'),
    [
        # SF-D3 + R2 P1: weekly sparse anonymous dates keep exact 365/7 across 13d and 14d windows
        (
            ['2024-01-01', '2024-01-08'],
            '2024-01-01', '2024-01-13',
            '2024-01-01', '2024-01-14',
            365.0 / 7.0, 365.0 / 7.0, 1.0,
        ),
        # R1 P1-1: 7 sessions across 5 weekdays extending 13d -> 14d stays smooth (no 252 -> 182.5 jump)
        (
            ['2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-08', '2024-01-09', '2024-01-10'],
            '2024-01-02', '2024-01-14',
            '2024-01-02', '2024-01-15',
            365.0 * 7.0 / 13.0, 365.0 * 7.0 / 14.0, 14.0 / 13.0,
        ),
        # R1 P1-1: shifting start earlier by 1 day (13d -> 14d) is equally smooth
        (
            ['2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-08', '2024-01-09', '2024-01-10'],
            '2024-01-02', '2024-01-14',
            '2024-01-01', '2024-01-14',
            365.0 * 7.0 / 13.0, 365.0 * 7.0 / 14.0, 14.0 / 13.0,
        ),
        # R1 P1-1: 4 Mon-Thu sessions extending end from Thu (4d) -> Fri (5d) stay at 252.0
        (
            ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04'],
            '2024-01-01', '2024-01-04',
            '2024-01-01', '2024-01-05',
            252.0, 252.0, 1.0,
        ),
        # NERE-3527 (I2): <7d single-holiday dates keep 252.0 across 4d -> 6d coverage windows
        (
            ['2025-12-31', '2026-01-01', '2026-01-03'],
            '2025-12-31', '2026-01-03',
            '2025-12-31', '2026-01-05',
            252.0, 252.0, 1.0,
        ),
        # 2-weekday sparse schedule (Mon + Thu) stays exact 365*2/7 across 13 -> 14
        (
            ['2024-01-01', '2024-01-04', '2024-01-08', '2024-01-11'],
            '2024-01-01', '2024-01-13',
            '2024-01-01', '2024-01-14',
            365.0 * 2.0 / 7.0, 365.0 * 2.0 / 7.0, 1.0,
        ),
        # Irregular non-weekday-aligned sparse schedule transitions smoothly (14/13 ratio, no cliff)
        (
            ['2024-01-01', '2024-01-10'],
            '2024-01-01', '2024-01-13',
            '2024-01-01', '2024-01-14',
            365.0 * 2.0 / 13.0, 365.0 * 2.0 / 14.0, 14.0 / 13.0,
        ),
        # 6-day schedule stays continuous across 13 -> 14
        (
            [d.strftime('%Y-%m-%d') for d in pd.date_range('2026-03-02', '2026-03-14') if d.weekday() != 6],
            '2026-03-02', '2026-03-14',
            '2026-03-02', '2026-03-15',
            365.0 * 6.0 / 7.0, 365.0 * 6.0 / 7.0, 1.0,
        ),
    ],
)
def test_anonymous_sparse_dates_no_span_13_14_cliff_nere3525(
    sessions, start_a, end_a, start_b, end_b, expected_a, expected_b, max_ratio,
):
    """NERE-3525 SF-D3 + R1 P1-1: explicit date calendars stay continuous across coverage boundary shifts."""
    from utils.session_calendar import calendar_annual_sessions

    for ctor in (SessionCalendar.from_sessions, TradingCalendar):
        cal_a = ctor(sessions, start_a, end_a)
        cal_b = ctor(sessions, start_b, end_b)
        val_a = calendar_annual_sessions(cal_a)
        val_b = calendar_annual_sessions(cal_b)
        assert val_a == pytest.approx(expected_a)
        assert val_b == pytest.approx(expected_b)
        assert max(val_a, val_b) / min(val_a, val_b) <= max_ratio + 1e-9

    # Explicit annual_sessions_basis override and fail-closed validation
    custom = TradingCalendar(sessions, start_a, end_a, annual_sessions_basis=120.0)
    assert calendar_annual_sessions(custom) == pytest.approx(120.0)
    custom_sess = SessionCalendar.from_sessions(sessions, start_a, end_a, annual_sessions_basis=120.0)
    assert calendar_annual_sessions(custom_sess) == pytest.approx(120.0)
    for bad in (0, -10.0, float('nan'), float('inf'), True, '252'):
        with pytest.raises(ValueError, match='annual_sessions_basis'):
            TradingCalendar(sessions, start_a, end_a, annual_sessions_basis=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize('ctor', [SessionCalendar.from_sessions, TradingCalendar], ids=['from_sessions', 'trading'])
def test_anonymous_explicit_dates_smooth_6_to_13_transition_nere3534(ctor):
    """NERE-3534 CB-7 (I2): log-linear blend across span_days=7..12 eliminates 6->7d and 12->13d cliffs."""
    from utils.session_calendar import calendar_annual_sessions

    # Opus [B2] case: 3 sessions extending right or left boundary from 6d -> 7d stays within [0.9, 1.1]
    three_sessions = ['2024-01-03', '2024-01-04', '2024-01-06']
    six = calendar_annual_sessions(ctor(three_sessions, '2024-01-03', '2024-01-08'))
    seven_right = calendar_annual_sessions(ctor(three_sessions, '2024-01-03', '2024-01-09'))
    seven_left = calendar_annual_sessions(ctor(three_sessions, '2024-01-02', '2024-01-08'))
    assert six == 252.0
    assert seven_right == pytest.approx(252.0 * ((365.0 * 3.0 / 7.0) / 252.0) ** (1.0 / 7.0))
    assert seven_left == pytest.approx(seven_right)
    assert 0.9 <= seven_right / six <= 1.1
    assert 0.9 <= seven_left / six <= 1.1

    # Single-session calendar transitions smoothly and monotonically across span=6..14 (including 12->13d R1 P1-1)
    single_vals = [
        calendar_annual_sessions(
            ctor(
                ['2024-01-03'],
                '2024-01-03',
                (pd.Timestamp('2024-01-03') + pd.Timedelta(days=span - 1)).strftime('%Y-%m-%d'),
            )
        )
        for span in range(6, 15)
    ]
    assert single_vals[0] == 252.0
    assert single_vals[1] == pytest.approx(252.0 * ((365.0 / 7.0) / 252.0) ** (1.0 / 7.0))
    assert single_vals[7] == pytest.approx(365.0 / 13.0)
    assert single_vals[8] == pytest.approx(365.0 / 14.0)
    assert all(0.65 <= b / a <= 1.0 for a, b in zip(single_vals, single_vals[1:]))
    # Explicit R1 P1-1 boundary check at transition end (12d -> 13d: 2024-01-14 -> 2024-01-15)
    twelve = calendar_annual_sessions(ctor(['2024-01-03'], '2024-01-03', '2024-01-14'))
    thirteen = calendar_annual_sessions(ctor(['2024-01-03'], '2024-01-03', '2024-01-15'))
    assert 0.5 <= thirteen / twelve <= 1.0

    # Full-coverage 5d / 6d / 7d calendars in the 7..12d transition band stay bit-exact constant
    days_5d = pd.bdate_range('2026-03-02', '2026-03-13')  # span=12
    assert calendar_annual_sessions(ctor(days_5d, '2026-03-02', '2026-03-13')) == 252.0
    days_6d = [d for d in pd.date_range('2026-03-02', '2026-03-11') if d.weekday() != 6]  # span=10
    assert calendar_annual_sessions(ctor(days_6d, '2026-03-02', '2026-03-11')) == 365.0 * 6.0 / 7.0
    days_7d = pd.date_range('2026-03-01', '2026-03-10')  # span=10
    assert calendar_annual_sessions(ctor(days_7d, '2026-03-01', '2026-03-10')) == 365.0

    # NERE-3549 (#14a): weekly Mon and Mon/Thu calendars smoothly converge over 6..14d without 7d->8d cliff
    for full_dates, expected_long in (
        (['2024-01-01', '2024-01-08', '2024-01-15'], 365.0 / 7.0),
        (['2024-01-01', '2024-01-04', '2024-01-08', '2024-01-11', '2024-01-15'], 365.0 * 2.0 / 7.0),
    ):
        vals = []
        for span in range(6, 15):
            end = (pd.Timestamp('2024-01-01') + pd.Timedelta(days=span - 1)).strftime('%Y-%m-%d')
            sub = [d for d in full_dates if d <= end]
            vals.append(calendar_annual_sessions(ctor(sub, '2024-01-01', end)))
        assert vals[0] == 252.0
        assert vals[7] == pytest.approx(expected_long)
        assert vals[8] == pytest.approx(expected_long)
        assert all(b <= a + 1e-12 and (a / b) <= 1.3 for a, b in zip(vals, vals[1:]))

    # NERE-3549 (#14a): 1-day shift inside an 8d window avoids 3.62x jump
    v_sun = calendar_annual_sessions(ctor(['2024-01-01', '2024-01-07'], '2024-01-01', '2024-01-08'))
    v_mon = calendar_annual_sessions(ctor(['2024-01-01', '2024-01-08'], '2024-01-01', '2024-01-08'))
    assert max(v_sun, v_mon) / min(v_sun, v_mon) <= 1.3


def test_custom_sessions_explicit_dates_smooth_6_to_13_transition_nere3534():
    """NERE-3534 CB-7 + R1 P1-2 (I2): dates-only custom_sessions smooths 6->7d and preserves multi-week weekly cadence."""
    from backtest_and_analysis.time_series import BarReturnLabeler, evaluate_bars
    from utils.session_calendar import calendar_annual_sessions

    seg = [{'open': '09:00', 'close': '15:00'}]
    cal_6d = SessionCalendar('Custom6', '2024-01-03', '2024-01-08', custom_sessions={
        'timezone': 'UTC', 'dates': ['2024-01-03', '2024-01-04', '2024-01-08'], 'segments': seg,
    })
    cal_7d = SessionCalendar('Custom7', '2024-01-03', '2024-01-09', custom_sessions={
        'timezone': 'UTC', 'dates': ['2024-01-03', '2024-01-04', '2024-01-09'], 'segments': seg,
    })
    val_6d = calendar_annual_sessions(cal_6d)
    val_7d = calendar_annual_sessions(cal_7d)
    assert val_6d == 252.0
    assert val_7d == pytest.approx(252.0 * ((365.0 * 2.0 / 6.0) / 252.0) ** (1.0 / 7.0))
    assert 0.9 <= val_7d / val_6d <= 1.1

    # R1 P1-2 + NERE-3549 (#14a): two Monday-only assets (>=13d span: 3 Mondays vs 4 Mondays) preserve unified 365/7 basis
    days = ['2024-01-01', '2024-01-08', '2024-01-15', '2024-01-22']
    spec = {'timezone': 'UTC', 'segments': [{'open': '09:00', 'close': '09:20'}]}
    calendars = {
        asset: SessionCalendar(asset, days[0], days[-1], custom_sessions=dict(spec, dates=days[:n]))
        for asset, n in [('A', 3), ('B', 4)]
    }
    assert calendar_annual_sessions(calendars['A']) == pytest.approx(365.0 / 7.0)
    assert calendar_annual_sessions(calendars['B']) == pytest.approx(365.0 / 7.0)
    bars = pd.concat([
        pd.DataFrame(dict(
            timestamp_utc=pd.date_range(f'{day}T09:00Z', periods=4, freq='5min'),
            instrument_id=asset, frequency='5min', open=100., high=120., low=80.,
            close=[100., 100. + i * sign, 100. + 2 * i * sign, 100. + 3 * i * sign],
            volume=1., source='SYNTHETIC', data_version='v1', factor_value=sign,
        ))
        for i, day in enumerate(days[:2], 1)
        for asset, sign in [('A', -1), ('B', 1)]
    ], ignore_index=True)
    row = evaluate_bars(
        bars, labeler=BarReturnLabeler(calendars, horizons=[1]),
        analysis_mode='cross_sectional', min_cross_section_size=2,
    ).portfolio_metrics[0]
    assert row['status'] == 'ok' and row['n_days'] == 2
    assert row['annual_trading_days'] == pytest.approx(365.0 / 7.0)


@pytest.mark.parametrize(
    ('cal_factory', 'expected_basis'),
    [
        # Long-holiday XSHG window (2024 National Day)
        (lambda: SessionCalendar('XSHG', '2024-09-29', '2024-10-12'), 252.0),
        # Sparse custom weekly calendar whose date density differs from 252
        (lambda: SessionCalendar('W_MON_CUSTOM', '2025-01-01', '2025-01-31', custom_sessions={
            'timezone': 'UTC', 'weekdays': [0], 'segments': [{'open': '09:00', 'close': '16:00'}],
        }), 365.0 / 7.0),
        # 24/7 calendar over a 3-day window
        (lambda: SessionCalendar('UTC_24X7', '2025-01-01', '2025-01-03'), 365.0),
    ],
    ids=['xshg-national-day', 'custom-w-mon', 'utc-24x7-short'],
)
def test_downstream_trading_calendar_conversions_preserve_basis_and_hash_nere3525(
    monkeypatch, tmp_path, cal_factory, expected_basis,
):
    """NERE-3525 SF-D2 (I1/I2): all 5 downstream TradingCalendar conversion sites preserve basis and hash."""
    from types import SimpleNamespace
    import duckdb
    from backtest_and_analysis.alphalens_runner import AlphalensRunner
    from backtest_and_analysis.analysis_runner.daily_evaluation import (
        _attach_trading_calendar_attr as daily_attach,
    )
    from factor_synthesis.orchestration.synthesizer import (
        _attach_trading_calendar_attr as synth_attach,
    )
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from utils.contracts.factor_bridge import session_daily_pricing
    from utils.session_calendar import calendar_annual_sessions

    src_cal = cal_factory()
    expected_hash = src_cal.calendar_hash
    assert calendar_annual_sessions(src_cal) == pytest.approx(expected_basis)
    sessions = src_cal.sessions()
    assert len(sessions) >= 3

    # 1. utils/contracts/factor_bridge.py: session_daily_pricing
    grid = pd.DataFrame({
        'timestamp_utc': [pd.Timestamp(d, tz='UTC') + pd.Timedelta(hours=15) for d in sessions],
        'instrument_id': ['AAA'] * len(sessions),
        'session_id': [d.strftime('%Y-%m-%d') for d in sessions],
        'close': [10.0 + i for i in range(len(sessions))],
        'is_complete': [True] * len(sessions),
    })
    pricing = session_daily_pricing(grid, {'AAA': src_cal}, adjusted=False, pit_enabled=False)
    cal_bridge = pricing.attrs['trading_calendar']
    assert isinstance(cal_bridge, TradingCalendar)
    assert cal_bridge._annual_sessions_basis == pytest.approx(expected_basis)
    assert cal_bridge.calendar_hash == expected_hash

    # 2. backtest_and_analysis/analysis_runner/daily_evaluation.py: _attach_trading_calendar_attr
    ic_daily = pd.DataFrame({'1D': [0.1, 0.2]}, index=sessions[:2])
    daily_attach(ic_daily, src_cal)
    cal_daily = ic_daily.attrs['trading_calendar']
    assert isinstance(cal_daily, TradingCalendar)
    assert cal_daily._annual_sessions_basis == pytest.approx(expected_basis)
    assert cal_daily.calendar_hash == expected_hash

    # 3. backtest_and_analysis/alphalens_runner.py: _process_alphalens_results
    idx = pd.MultiIndex.from_product([sessions[:2], ['A', 'B', 'C', 'D']], names=['date', 'asset'])
    factor_data = pd.DataFrame({
        'factor': [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0],
        'factor_quantile': [1, 1, 2, 2, 2, 2, 1, 1],
        '1D': [0.01, 0.02, 0.03, 0.04, 0.04, 0.03, 0.02, 0.01],
    }, index=idx)
    ar_res = AlphalensRunner(periods=(1,), n_quantiles=2)._process_alphalens_results(
        factor_data, trading_calendar=src_cal,
    )
    cal_ar = ar_res['ic'].attrs['trading_calendar']
    assert isinstance(cal_ar, TradingCalendar)
    assert cal_ar._annual_sessions_basis == pytest.approx(expected_basis)
    assert cal_ar.calendar_hash == expected_hash

    # 4. factor_synthesis/orchestration/synthesizer.py: _attach_trading_calendar_attr
    ic_synth = pd.DataFrame({'1D': [0.1, 0.2]}, index=sessions[:2])
    synth_attach(ic_synth, src_cal)
    cal_synth = ic_synth.attrs['trading_calendar']
    assert isinstance(cal_synth, TradingCalendar)
    assert cal_synth._annual_sessions_basis == pytest.approx(expected_basis)
    assert cal_synth.calendar_hash == expected_hash

    # 5. factor_synthesis/vectorbt_adapter/slot_provider.py: _calendar_for_slot sub-window slicing (I1)
    # Build a verified TradingCalendar carrying src_cal's exact basis and slice it to a shorter sub-window.
    verified_parent = TradingCalendar.from_calendar(src_cal)
    assert verified_parent._annual_sessions_basis == pytest.approx(expected_basis)
    assert verified_parent.calendar_hash == expected_hash
    sub_start, sub_end = sessions[0], sessions[-2]
    assert (sub_start, sub_end) != (verified_parent.start, verified_parent.end)

    provider = SlotDataProvider.__new__(SlotDataProvider)
    provider._freq_obj = SimpleNamespace(kind='session')
    fake_slot = SimpleNamespace(
        market_db_profile=SimpleNamespace(calendar_source='local_crosschecked'),
        calendar=src_cal,
    )
    monkeypatch.setattr('utils.trading_calendar.load_trading_calendar', lambda *a, **k: verified_parent)
    monkeypatch.setattr('factor_synthesis.vectorbt_adapter.slot_provider.validate_market_db_calendar', lambda *a, **k: None)
    monkeypatch.setattr('factor_synthesis.vectorbt_adapter.slot_provider.market_db_calendar_bounds', lambda _p: (sub_start, sub_end))
    conn = duckdb.connect(':memory:')
    try:
        cal_sliced = provider._calendar_for_slot(fake_slot, conn)
    finally:
        conn.close()
    assert isinstance(cal_sliced, TradingCalendar)
    assert (cal_sliced.start, cal_sliced.end) == (sub_start, sub_end)
    assert cal_sliced._annual_sessions_basis == pytest.approx(expected_basis)
    assert calendar_annual_sessions(cal_sliced) == pytest.approx(expected_basis)
    # R1 P1-2: cropped sub-window exposes a valid semantic calendar_hash bound to its actual coverage
    # and preserves parent provenance (_source_calendar_hash).
    assert cal_sliced.calendar_hash != expected_hash
    assert cal_sliced._source_calendar_hash == expected_hash
    if src_cal.calendar_id == 'XSHG':
        expected_sub = TradingCalendar.from_pmc(str(sub_start.date()), str(sub_end.date()))
        assert cal_sliced.calendar_hash == expected_sub.calendar_hash
        assert cal_sliced.verify_pmc_consistency().calendar_hash == expected_sub.calendar_hash
    elif src_cal.calendar_id == 'UTC_24X7':
        expected_sub = SessionCalendar('UTC_24X7', sub_start, sub_end)
        assert cal_sliced.calendar_hash == expected_sub.calendar_hash
    else:
        expected_sub = SessionCalendar('W_MON_CUSTOM', sub_start, sub_end, custom_sessions={
            'timezone': 'UTC', 'weekdays': [0], 'segments': [{'open': '09:00', 'close': '16:00'}],
        })
        assert cal_sliced.calendar_hash == expected_sub.calendar_hash

    # R1 P1-2 exact PMC crop parity (including nested crop and verified National Day window)
    pmc_parent = TradingCalendar.from_pmc('2024-09-29', '2024-10-12')
    pmc_expected = TradingCalendar.from_pmc('2024-10-08', '2024-10-10')
    pmc_cropped = TradingCalendar.from_calendar(pmc_parent, start='2024-10-08', end='2024-10-10')
    assert pmc_cropped.sessions().equals(pmc_expected.sessions())
    assert calendar_annual_sessions(pmc_cropped) == calendar_annual_sessions(pmc_parent)
    assert pmc_cropped.calendar_hash == pmc_expected.calendar_hash
    assert pmc_cropped._source_calendar_hash == pmc_parent.calendar_hash

    # Full-range from_calendar preserves both basis and hash verbatim.
    cal_full = TradingCalendar.from_calendar(src_cal, start=src_cal.start, end=src_cal.end)
    assert cal_full._annual_sessions_basis == pytest.approx(expected_basis)
    assert cal_full.calendar_hash == expected_hash

    # Explicit custom annual_sessions_basis survives sub-window slicing verbatim (I1 truncation invariance).
    custom_parent = TradingCalendar(sessions, src_cal.start, src_cal.end, 'CUSTOM_ANON', annual_sessions_basis=123.5)
    custom_sub = TradingCalendar.from_calendar(custom_parent, start=sessions[0], end=sessions[1])
    assert custom_sub._annual_sessions_basis == pytest.approx(123.5)
    assert calendar_annual_sessions(custom_sub) == pytest.approx(123.5)
