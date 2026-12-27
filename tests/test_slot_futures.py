"""Synthetic futures slot coverage with explicitly owned, in-memory databases."""
from collections.abc import Iterator
from functools import cache
import json
import shutil

import duckdb

from market_db_samples import declare_futures_bars
import numpy as np
import pandas as pd
import pandas_market_calendars as pmc
import pytest

from backtest_and_analysis.time_series.contracts import PRICE_COLUMNS
from data_pipeline.loaders.market_bar_importer import import_market_bars, validate_instrument_metadata
from futures_roll_samples import futures_sample
from utils import session_calendar
from utils.bars.catalog import table_exists
from utils.bars.continuous import ContinuousBarSource
from utils.bars.futures_roll import build_roll_schedule
from utils.bars.roll_policy import RollContract, RollInputs, resolve_roll_policy
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule, Frequency


@pytest.fixture(scope='module', autouse=True)
def warm_market_calendars() -> Iterator[None]:
    get_cal, build_sched = pmc.get_calendar, session_calendar._schedule
    names = {
        'SHFE_CU', 'SHFE_RB', 'SHFE_Day', 'INE_SC', 'INE_Day',
        'DCE_M', 'DCE_Day', 'CZCE_SR', 'CZCE_Day',
        'CFFEX_IF', 'GFEX_SI', 'GFEX',
        'CME Globex Equity', 'NYSE', 'CMEGlobex_CL', 'CMEGlobex_Gold',
    }
    holidays = cache(lambda n: (lambda o: (o.weekmask, o.holidays, o.calendar))(get_cal(n).holidays()))
    scheds = cache(lambda n, s, e, o: (lambda r: (tuple(r[0].items()), r[1]))(build_sched(n, s, e, json.loads(o))))

    def fresh_cal(n, *a, **kw):
        c = get_cal(n, *a, **kw)
        if n in names and not (a or kw):
            wm, hol, bd = holidays(n)
            c._holidays = pd.offsets.CustomBusinessDay(weekmask=wm, holidays=hol, calendar=bd)
        return c

    def fresh_sched(n, s, e, o):
        if n not in names:
            return build_sched(n, s, e, o)
        sess, tz = scheds(n, s, e, json.dumps(o, sort_keys=True))
        return dict(sess), tz

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pmc, 'get_calendar', fresh_cal)
        mp.setattr(session_calendar, '_schedule', fresh_sched)
        yield


@pytest.fixture(scope='module')
def _domestic_six_exchange_dbs(tmp_path_factory: pytest.TempPathFactory):
    root_dir = tmp_path_factory.mktemp('slot_futures_domestic')
    prepared = {}
    start, end = '2026-01-05', '2026-01-09'

    def get_db(root: str, exchange: str):
        key = (root, exchange)
        if key not in prepared:
            db_path = root_dir / f'{root}_{exchange}.duckdb'
            with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
                raw, calendar = _populate(conn, root=root, exchange=exchange, start=start, end=end,
                                          expiries=['2026-02', '2026-03'])
                build_roll_schedule(conn, product_roots=[root], start='2026-01-06', end=end)
            prepared[key] = (db_path, raw, calendar)
        return prepared[key]

    return get_db


@pytest.fixture(scope='module')
def _as_of_sample_db(tmp_path_factory: pytest.TempPathFactory):
    db_path = tmp_path_factory.mktemp('slot_futures_as_of') / 'as_of_sample.duckdb'
    interests = [(300, 200, 100)] * 4 + [(100, 400, 200)] * 6
    with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
        futures_sample(conn, oi=interests)
        build_roll_schedule(conn, product_roots=['CU'], start='2026-01-06', end='2026-01-16')
    return db_path


@pytest.mark.parametrize('root,calendar', [
    ('NQ', 'CME Globex Equity'), ('ES', 'CME Globex Equity'),
    ('GC', 'CMEGlobex_Gold'), ('CL', 'CMEGlobex_CL'),
])
def test_named_overseas_product_requires_explicit_calendars(root, calendar):
    row = dict(instrument_id=root+'M26', asset_class='futures', exchange='CME',
               timezone='America/Chicago', contract_expiry='2026-06-18', contract_month='2026-06',
               price_adjustment='none', point_value=20., product_root=root,
               calendar_id=calendar, rth_reference_calendar='NYSE')
    assert validate_instrument_metadata(pd.DataFrame([row])).product_root.item() == root
    for name in ('calendar_id', 'rth_reference_calendar'):
        with pytest.raises(ValueError, match=name):
            validate_instrument_metadata(pd.DataFrame([{**row, name: None}]))


def _populate(connection, *, root, exchange, start, end, expiries,
              calendar_id=None, reference=None, frequency='1d'):
    from utils.time_axis.futures import futures_calendar

    if calendar_id is None:
        mapping = futures_calendar(root)
        calendar_id, reference = mapping['calendar_id'], mapping['rth_reference_calendar']
    if not table_exists(connection, 'market_db_profile'):
        overrides = {'calendar_id': calendar_id} if exchange == 'CME' else {}
        declare_futures_bars(connection, exchange, **overrides)
    cal = SessionCalendar(calendar_id, start, end, rth_reference_calendar=reference)
    schedule = BarSchedule(cal, frequency, bucket_strategy='segment_anchored')
    contracts, bars = [], []
    for index, expiry in enumerate(expiries):
        instrument = f'{root}{expiry[2:7].replace("-", "")}.{exchange}'
        contracts.append(dict(instrument_id=instrument, asset_class='futures', exchange=exchange,
            timezone=cal.timezone, contract_expiry=expiry, contract_month=expiry[:7],
            price_adjustment='none', point_value=20., calendar_id=calendar_id if exchange == 'CME' else None,
            product_root=root, rth_reference_calendar=reference))
        for position, day in enumerate(cal.sessions()):
            slots = schedule.for_session(day)
            price = 100. + 20 * index + position * 2
            bars.append(slots[['session_id']].assign(timestamp_utc=slots.start_utc, instrument_id=instrument,
                frequency=frequency, open=price, high=price+2, low=price-1, close=price+1,
                open_interest=100. if position == 1-index else 300., volume=500. if index else 100.,
                source='synthetic', data_version='v1'))
    raw = pd.concat(bars, ignore_index=True)
    import_market_bars(connection, raw.drop(columns='session_id'), pd.DataFrame(contracts),
                       bucket_strategy='segment_anchored', legacy_compatibility=False)
    return raw, cal


def _prices(actual, expected):
    np.testing.assert_allclose(actual[list(PRICE_COLUMNS)], expected[list(PRICE_COLUMNS)],
                               rtol=0, atol=1e-12, equal_nan=True)


@pytest.mark.usefixtures('warm_market_calendars')
@pytest.mark.parametrize('root,exchange', [
    ('CU', 'SHFE'), ('SC', 'INE'), ('M', 'DCE'), ('SR', 'CZCE'), ('IF', 'CFFEX'), ('SI', 'GFEX'),
])
def test_domestic_max_oi_matches_legacy_across_six_exchanges(_domestic_six_exchange_dbs, root, exchange):
    from slots.cn_futures import build_cn_futures_slot

    start, end = '2026-01-05', '2026-01-09'
    db_path, raw, calendar = _domestic_six_exchange_dbs(root, exchange)
    with duckdb.connect(str(db_path), read_only=True, config={'threads': 1}) as conn:
        rows = conn.execute('SELECT effective_session_id, decision_session_id, from_contract, to_contract, '
            'from_open_interest, to_open_interest FROM futures_roll_schedule ORDER BY 1').fetchall()
        early, late = f'{root}2602.{exchange}', f'{root}2603.{exchange}'
        assert rows == [
            ('2026-01-06', '2026-01-05', None, early, None, 300.),
            ('2026-01-07', '2026-01-06', early, late, 100., 300.),
            ('2026-01-08', '2026-01-07', late, late, 300., 300.),
            ('2026-01-09', '2026-01-08', late, late, 300., 300.),
        ]
        lo = calendar.session_on('2026-01-06').segments[0][0]
        hi = calendar.session_on(end).segments[-1][1]
        reader = ContinuousBarSource(conn)
        for mode, legacy in [('none', 'none'), ('ratio_back', 'ratio_back_adjust'),
                             ('panama_canal', 'diff_back_adjust')]:
            slot = build_cn_futures_slot(conn, product_root=root, start=start, end=end, adjustment=mode)
            signal = slot.bar_feed.read_signal_bars([root], Frequency.parse('1d'),
                                                    start_utc=lo, end_utc=hi, as_of_utc=hi)
            reference = reader.read(root, '1d', '2026-01-06', end, adjust=legacy)
            grid = calendar.bar_grid('1d', '2026-01-06', end)
            pd.testing.assert_frame_equal(signal[list(grid.columns)], grid)
            assert signal.session_id.tolist() == reference.session_id.tolist()
            assert signal.concrete_instrument_id.tolist() == reference.contract_id.tolist()
            _prices(signal, reference)

            execution = slot.bar_feed.read_execution_bars([root], '1d', start_utc=lo, end_utc=hi)
            pd.testing.assert_frame_equal(execution[list(grid.columns)], grid)
            expected = execution[['session_id', 'concrete_instrument_id']].merge(
                raw, left_on=['session_id', 'concrete_instrument_id'],
                right_on=['session_id', 'instrument_id'])
            _prices(execution, expected)
            assert execution.concrete_instrument_id.tolist() == [early, late, late, late]
            if mode == 'ratio_back':
                expected.loc[0, list(PRICE_COLUMNS)] *= 123. / 103.
            elif mode == 'panama_canal':
                expected.loc[0, list(PRICE_COLUMNS)] += 20.
            _prices(signal, expected)


@pytest.mark.usefixtures('warm_market_calendars')
@pytest.mark.parametrize('adjustment', ['none', 'ratio_back', 'panama_canal'])
def test_as_of_uses_closed_bars_and_effective_rolls_beyond_output_end(tmp_path, _as_of_sample_db, adjustment):
    from slots.cn_futures import build_cn_futures_slot

    db_path = tmp_path / f'as_of_{adjustment}.duckdb'
    shutil.copy2(_as_of_sample_db, db_path)
    with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
        slot = build_cn_futures_slot(conn, product_root='CU', start='2026-01-05',
                                     end='2026-01-16', adjustment=adjustment)
        lo, end = pd.Timestamp('2026-01-05 13:00Z'), pd.Timestamp('2026-01-09 07:00Z')
        open_next = pd.Timestamp('2026-01-09 13:00Z')
        before_open = open_next - pd.Timedelta(minutes=1)

        def read(anchor, right=end):
            return slot.bar_feed.read_signal_bars(['CU'], '1d', start_utc=lo,
                                                  end_utc=right, as_of_utc=anchor)

        before = read(before_open)
        assert before.close.tolist() == [103., 105., 107., 109.]
        assert slot.universe.resolve_active_contract('CU', as_of_utc=before_open) == 'CU2602.SHFE'
        assert slot.universe.resolve_active_contract('CU', as_of_utc=open_next) == 'CU2603.SHFE'
        after = read(open_next)
        expected = {'none': before.close, 'ratio_back': before.close * (129. / 109.),
                    'panama_canal': before.close + 20.}[adjustment]
        np.testing.assert_allclose(after.close, expected, rtol=0, atol=1e-12, equal_nan=True)
        # Monday's daily bar is stored at Friday's open and publishes on Monday.
        pd.testing.assert_frame_equal(after, read(open_next, right=pd.Timestamp('2026-01-13 07:00Z')))
        conn.execute('UPDATE market_bars_1d SET close=777, open_interest=9999 WHERE timestamp_utc>=?',
                     [open_next])
        conn.execute("DELETE FROM futures_roll_schedule WHERE effective_session_id>='2026-01-12'")
        pd.testing.assert_frame_equal(before, read(before_open), check_exact=True)


def test_overseas_volume_roll_reads_eth_and_rth_across_dst():
    from slots.global_futures import build_global_futures_slot

    start, end = '2026-03-05', '2026-03-10'
    with duckdb.connect(config={'threads': 1}) as conn:
        _, calendar = _populate(conn, root='NQ', exchange='CME', start=start, end=end,
            expiries=['2026-03-20', '2026-06-18'], calendar_id='CME Globex Equity', reference='NYSE',
            frequency='30min')
        conn.execute("UPDATE market_bars_30min SET volume=600 WHERE instrument_id='NQ2603.CME' "
                     "AND timestamp_utc < '2026-03-06 22:00:00+00'")
        build_roll_schedule(conn, product_roots=['NQ'], start='2026-03-06', end=end, rule='max_volume')
        roll = conn.execute('SELECT decision_session_id, effective_session_id, to_contract, rule '
                            'FROM futures_roll_schedule ORDER BY effective_session_id').fetchall()
        assert roll == [('2026-03-05', '2026-03-06', 'NQ2603.CME', 'max_volume'),
                        ('2026-03-06', '2026-03-09', 'NQ2603.CME', 'max_volume'),
                        ('2026-03-09', '2026-03-10', 'NQ2606.CME', 'max_volume')]
        lo = calendar.session_on('2026-03-06').segments[0][0]
        hi = calendar.session_on(end).segments[-1][1]
        reads = {}
        for view in ('ETH', 'RTH'):
            slot = build_global_futures_slot(conn, product_root='NQ', start=start, end=end,
                                            view=view, adjustment='panama_canal', roll_policy='max_volume')
            dates = slot.calendar.bar_grid('30min', '2026-03-06', '2026-03-09', view=view)
            assert dates.session_id.nunique() == 2
            signal = slot.bar_feed.read_signal_bars(['NQ'], '30min', start_utc=lo, end_utc=hi, as_of_utc=hi)
            execution = slot.bar_feed.read_execution_bars(['NQ'], '30min', start_utc=lo, end_utc=hi)
            assert execution.groupby('session_id').concrete_instrument_id.first().to_dict() == {
                '2026-03-06': 'NQ2603.CME', '2026-03-09': 'NQ2603.CME', '2026-03-10': 'NQ2606.CME'}
            assert execution.loc[execution.session_id.eq('2026-03-09'), 'close'].eq(105.).all()
            assert signal.loc[signal.session_id.eq('2026-03-09'), 'close'].eq(125.).all()
            reads[view] = signal.groupby('session_id').timestamp_utc.first()
        assert reads['ETH']['2026-03-06'] == pd.Timestamp('2026-03-05 23:00Z')
        assert reads['ETH']['2026-03-09'] == pd.Timestamp('2026-03-08 22:00Z')
        assert reads['RTH']['2026-03-06'] == pd.Timestamp('2026-03-06 14:30Z')
        assert reads['RTH']['2026-03-09'] == pd.Timestamp('2026-03-09 13:30Z')

        future_open = calendar.session_on('2026-03-10').segments[0][0]
        anchor = future_open - pd.Timedelta(seconds=1)
        before = slot.bar_feed.read_signal_bars(['NQ'], '30min', start_utc=lo, end_utc=hi, as_of_utc=anchor)
        conn.execute('UPDATE market_bars_30min SET close=999 WHERE timestamp_utc>=?', [future_open])
        conn.execute("DELETE FROM futures_roll_schedule WHERE effective_session_id='2026-03-10'")
        after = slot.bar_feed.read_signal_bars(['NQ'], '30min', start_utc=lo, end_utc=hi, as_of_utc=anchor)
        pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_expiry_policy_and_contract_auxiliary_features_are_point_in_time():
    from slots.futures import DaysBeforeExpiry
    from slots.global_futures import build_global_futures_slot

    start, end = '2026-03-04', '2026-03-12'
    with duckdb.connect(config={'threads': 1}) as conn:
        raw, calendar = _populate(conn, root='ES', exchange='CME', start=start, end=end,
            expiries=['2026-03-10', '2026-06-18'], calendar_id='CME Globex Equity', reference='NYSE')
        policy = DaysBeforeExpiry(2)
        build_roll_schedule(conn, product_roots=['ES'], start='2026-03-05', end=end, rule=policy)
        rows = conn.execute('SELECT decision_session_id, effective_session_id, to_contract '
                            'FROM futures_roll_schedule ORDER BY effective_session_id').fetchall()
        assert rows[:2] == [('2026-03-04', '2026-03-05', 'ES2603.CME'),
                            ('2026-03-05', '2026-03-06', 'ES2606.CME')]
        assert all(decision < effective and contract == 'ES2606.CME' for decision, effective, contract in rows[1:])
        slot = build_global_futures_slot(conn, product_root='ES', start=start, end=end, roll_policy=policy,
                                         commission_bps=1.5, slippage_bps=2., exclude_delivery_month=True)
        spec = slot.universe.instrument_spec('ES2603.CME')
        assert (spec.currency, spec.contract_multiplier, str(spec.expiry_date)) == ('USD', 20., '2026-03-10')
        assert slot.universe.resolve_universe('ES', as_of_utc=calendar.session_on(end).segments[-1][1]) == (
            'ES2606.CME',)
        day = '2026-03-06'
        opened, closed = calendar.session_on(day).segments[0][0], calendar.session_on(day).segments[-1][1]
        grid = pd.DataFrame(dict(instrument_id='ES2603.CME', timestamp_utc=[opened, closed], session_id=day),
                            index=[5, 7])
        aux = slot.read_aux_features(grid, features=['open_interest', 'days_to_expiry'])
        assert aux.open_interest.tolist() == [100., 300.]
        assert aux.days_to_expiry.tolist() == [4, 4]
        assert (aux.available_at_utc <= aux.timestamp_utc).all()
        only_oi = slot.read_aux_features(grid, features=['open_interest'])
        assert only_oi.available_at_utc.tolist() == [calendar.session_on('2026-03-05').segments[-1][1], closed]
        assert slot.microstructure.tradability_mask(grid, instrument_id='ES2603.CME').tolist() == [False, False]
        assert slot.microstructure.tradability_mask(grid, instrument_id='ES2606.CME').tolist() == [True, True]
        profile = slot.microstructure.execution_profile
        assert (profile.entry_price_field, profile.exit_price_field, profile.allow_short,
                profile.commission_bps, profile.slippage_bps) == ('open', 'close', True, 1.5, 2.)
        expiry_day = '2026-03-10'
        grid = raw.loc[raw.session_id.eq(expiry_day) & raw.instrument_id.eq('ES2603.CME')]
        other = build_global_futures_slot(conn, product_root='ES', start=start, end=end)
        assert not other.microstructure.tradability_mask(grid, instrument_id='ES2603.CME').any()


def test_custom_policy_cannot_observe_an_effective_session():
    class FutureVolume:
        name = 'invalid'

        def select(self, inputs):
            return inputs.observe(inputs.effective_session, 'CU2602.SHFE', 'volume')

    with duckdb.connect(config={'threads': 1}) as conn:
        futures_sample(conn, start='2026-01-05', end='2026-01-06')
        with pytest.raises(ValueError, match='decision window'):
            build_roll_schedule(conn, product_roots=['CU'], start='2026-01-06', end='2026-01-06',
                                rule=FutureVolume())


@pytest.mark.parametrize('rule', ['max_oi', 'max_volume'])
@pytest.mark.parametrize('incumbent', [None, 'RB2501'])
def test_liquidity_roll_confirmation_window(rule, incumbent):
    """NERE-3417: only an incumbent needs three consecutive wins to be replaced."""
    near, far = 'RB2501', 'RB2505'
    contracts = (RollContract(near, '2025-01', pd.Timestamp('2025-01-15')),
                 RollContract(far, '2025-05', pd.Timestamp('2025-05-15')))
    days = ('2024-12-04', '2024-12-05', '2024-12-06', '2024-12-09',
            '2024-12-10', '2024-12-11', '2024-12-12', '2024-12-13')
    leaders = dict(zip(days, [near, far, far, far, near, near, near]))
    policy = resolve_roll_policy(rule)

    def observe(day, contract, field):
        return 300 if contract == leaders[day] else 100

    chain = []
    current = incumbent
    for i in range(3, len(days)):
        current = policy.select(RollInputs(contracts, current, days[i-3:i], days[i],
                                           True, observe, lambda *_: 10))
        chain.append(current)
    assert chain == [near if incumbent else far, far, far, far, far]


@pytest.mark.parametrize('days,expiry,error', [
    ((), '2025-01-15', 'decision session'),
    (('2024-12-06',), '2024-12-09', 'No unexpired contracts'),
])
def test_liquidity_roll_requires_decision_and_candidate(days, expiry, error):
    contract = RollContract('RB2501', '2025-01', pd.Timestamp(expiry))
    inputs = RollInputs((contract,), None, days, '2024-12-09', True,
                        lambda *_: pytest.fail('unexpected observation'), lambda *_: 10)
    with pytest.raises(ValueError, match=error):
        resolve_roll_policy('max_oi').select(inputs)


@pytest.mark.parametrize('forward_only,last', [(True, 'CU2603.SHFE'), (False, 'CU2602.SHFE')])
def test_max_volume_confirmation_tie_and_no_backward_roll(_as_of_sample_db, tmp_path, forward_only, last):
    db = shutil.copy2(_as_of_sample_db, tmp_path / _as_of_sample_db.name)
    with duckdb.connect(str(db), config={'threads': 1}) as conn:
        conn.execute('DELETE FROM futures_roll_schedule')
        timestamps = conn.execute('SELECT DISTINCT timestamp_utc FROM market_bars_1d ORDER BY 1').fetchdf().timestamp_utc
        for timestamp, volumes in zip(timestamps, [
                (100, 100, 50), (50, 100, 25), (70, 100, 40), (90, 80, 30), (90, 80, 30)]):
            for contract, volume in zip(('CU2602.SHFE', 'CU2603.SHFE', 'CU2604.SHFE'), volumes):
                conn.execute('UPDATE market_bars_1d SET volume=? '
                             'WHERE timestamp_utc=? AND instrument_id=?', [volume, timestamp, contract])

        build_roll_schedule(conn, product_roots=['CU'], start='2026-01-06', end='2026-01-06',
                            rule='max_volume')
        build_roll_schedule(conn, product_roots=['CU'], start='2026-01-07', end='2026-01-12',
                            rule='max_volume', confirm_days=2, forward_only=forward_only)
        rows = conn.execute('SELECT to_contract FROM futures_roll_schedule '
                            'ORDER BY effective_session_id').fetchall()
        assert rows == [('CU2602.SHFE',), ('CU2602.SHFE',), ('CU2603.SHFE',), ('CU2603.SHFE',), (last,)]


def test_delivery_month_mask_uses_contract_month_not_expiry_month():
    from data_pipeline.loaders.market_bar_importer import store_instrument_metadata
    from slots.global_futures import build_global_futures_slot

    calendar = 'CMEGlobex_CL'
    contract = 'CL2604.CME'
    start, end = '2026-03-05', '2026-03-06'
    with duckdb.connect(config={'threads': 1}) as conn:
        declare_futures_bars(conn, 'CME', calendar_id=calendar)
        store_instrument_metadata(conn, pd.DataFrame([dict(
            instrument_id=contract, asset_class='futures', exchange='CME', timezone='America/Chicago',
            contract_expiry='2026-03-20', contract_month='2026-04', price_adjustment='none',
            point_value=1000., calendar_id=calendar, product_root='CL', rth_reference_calendar=calendar,
        )]))
        slot = build_global_futures_slot(conn, product_root='CL', start=start, end=end,
                                         exclude_delivery_month=True)
        grid = slot.calendar.bar_grid('1d')
        assert slot.microstructure.tradability_mask(grid, instrument_id=contract).all()


def test_review_max_volume_compares_whole_session_across_storage_frequencies():
    from utils.bars.source import BarSource

    with duckdb.connect(config={'threads': 1}) as conn:
        raw, _ = _populate(conn, root='NQ', exchange='CME', start='2026-03-05', end='2026-03-06',
            expiries=['2026-03-20', '2026-06-18'], calendar_id='CME Globex Equity', reference='NYSE',
            frequency='30min')
        conn.execute("UPDATE market_bars_30min SET volume=CASE WHEN instrument_id='NQ2603.CME' THEN 10 ELSE 9 END")
        raw['volume'] = raw.instrument_id.map({'NQ2603.CME': 10., 'NQ2606.CME': 9.})
        grouped = raw.groupby(['instrument_id', 'session_id'], sort=False)
        daily = grouped.first().assign(volume=grouped.volume.sum(), frequency='1d').reset_index()
        assert daily.loc[daily.session_id.eq('2026-03-05'), 'volume'].tolist() == [460., 414.]
        metadata = BarSource(conn).get_instrument_metadata(['NQ2603.CME', 'NQ2606.CME'])

        def leader():
            build_roll_schedule(conn, product_roots=['NQ'], start='2026-03-06', end='2026-03-06',
                                rule='max_volume')
            return conn.execute('SELECT to_contract FROM futures_roll_schedule').fetchone()[0]

        assert leader() == 'NQ2603.CME'
        # Redistribute the same near-month volume so its final bucket is smaller.
        near = raw.loc[raw.instrument_id.eq('NQ2603.CME') & raw.session_id.eq('2026-03-05'), 'timestamp_utc']
        for stamp, volume in [(near.iloc[0], 19.), (near.iloc[-1], 1.)]:
            conn.execute("UPDATE market_bars_30min SET volume=? WHERE instrument_id='NQ2603.CME' AND timestamp_utc=?",
                         [volume, stamp])
        assert leader() == 'NQ2603.CME'
        for contract in ('NQ2606.CME', 'NQ2603.CME'):
            import_market_bars(conn, daily.loc[daily.instrument_id.eq(contract)].drop(columns='session_id'),
                               metadata.loc[metadata.instrument_id.eq(contract)], legacy_compatibility=False)
            assert leader() == 'NQ2603.CME'
        conn.execute('DROP TABLE market_bars_30min')
        assert leader() == 'NQ2603.CME'


def test_review_max_volume_replaces_expiring_incumbent_without_waiting_for_confirmation():
    from slots.global_futures import build_global_futures_slot

    start, end = '2026-03-03', '2026-03-09'
    with duckdb.connect(config={'threads': 1}) as conn:
        bars, calendar = _populate(conn, root='NQ', exchange='CME', start=start, end=end,
            expiries=['2026-03-09', '2026-06-18', '2026-09-18'],
            calendar_id='CME Globex Equity', reference='NYSE')
        conn.execute("UPDATE market_bars_1d SET volume=1000 WHERE instrument_id='NQ2603.CME'")
        for day, volume in [('2026-03-04', 700), ('2026-03-05', 100), ('2026-03-06', 700)]:
            stamp = bars.loc[bars.session_id.eq(day), 'timestamp_utc'].iloc[0]
            conn.execute("UPDATE market_bars_1d SET volume=? WHERE instrument_id='NQ2609.CME' AND timestamp_utc=?",
                         [volume, stamp])
        build_roll_schedule(conn, product_roots=['NQ'], start='2026-03-05', end=end,
                            rule='max_volume', confirm_days=2)
        rows = conn.execute('SELECT effective_session_id, to_contract FROM futures_roll_schedule '
                            'ORDER BY effective_session_id').fetchall()
        assert rows == [('2026-03-05', 'NQ2603.CME'), ('2026-03-06', 'NQ2606.CME'), ('2026-03-09', 'NQ2606.CME')]
        slot = build_global_futures_slot(conn, product_root='NQ', start=start, end=end,
                                        roll_policy='max_volume')
        monday_open = calendar.session_on(end).segments[0][0]
        assert slot.universe.resolve_active_contract('NQ', as_of_utc=monday_open) == 'NQ2606.CME'


def test_review_forced_volume_roll_uses_latest_close_for_newly_listed_contract():
    import json

    decision, effective = '2026-03-05', '2026-03-06'
    with duckdb.connect(config={'threads': 1}) as conn:
        _populate(conn, root='NQ', exchange='CME', start='2026-03-03', end=decision,
                  expiries=['2026-03-09', '2026-06-18'],
                  calendar_id='CME Globex Equity', reference='NYSE')
        conn.execute("UPDATE market_bars_1d SET volume=1000 WHERE instrument_id='NQ2603.CME'")
        build_roll_schedule(conn, product_roots=['NQ'], start=decision, end=decision,
                            rule='max_volume', confirm_days=2)
        assert conn.execute('SELECT to_contract FROM futures_roll_schedule').fetchone() == ('NQ2603.CME',)

        _populate(conn, root='NQ', exchange='CME', start=decision, end=decision,
                  expiries=['2026-09-18'], calendar_id='CME Globex Equity', reference='NYSE')
        conn.execute("UPDATE market_bars_1d SET volume=800 WHERE instrument_id='NQ2609.CME'")
        build_roll_schedule(conn, product_roots=['NQ'], start=effective, end=effective,
                            rule='max_volume', confirm_days=2)
        from_contract, to_contract, decided_on, params = conn.execute(
            'SELECT from_contract, to_contract, decision_session_id, rule_params '
            'FROM futures_roll_schedule WHERE effective_session_id=?', [effective]).fetchone()
        assert (from_contract, to_contract, decided_on) == ('NQ2603.CME', 'NQ2609.CME', decision)
        assert set(json.loads(params)['volume_sources']) == {f'{decision}/NQ2606.CME', f'{decision}/NQ2609.CME'}


def test_review_overnight_daily_bars_use_the_calendar_grid_close_key():
    from slots.global_futures import build_global_futures_slot

    start, day = '2026-03-04', '2026-03-05'
    with duckdb.connect(config={'threads': 1}) as conn:
        _populate(conn, root='ES', exchange='CME', start=start, end=day,
                  expiries=['2026-03-20'], calendar_id='CME Globex Equity', reference='NYSE')
        build_roll_schedule(conn, product_roots=['ES'], start=day, end=day)
        slot = build_global_futures_slot(conn, product_root='ES', start=day, end=day)
        grid = slot.calendar.bar_grid('1d')
        stamp = grid.timestamp_utc.item()
        assert stamp == pd.Timestamp('2026-03-05 22:00Z')
        assert slot.bar_feed.read_signal_bars(
            ['ES'], '1d', start_utc=stamp, end_utc=stamp, as_of_utc=stamp-pd.Timedelta(seconds=1)).empty
        signal = slot.bar_feed.read_signal_bars(['ES'], '1d', start_utc=stamp, end_utc=stamp, as_of_utc=stamp)
        execution = slot.bar_feed.read_execution_bars(['ES'], '1d', start_utc=stamp, end_utc=stamp)
        for frame in (signal, execution):
            pd.testing.assert_frame_equal(frame[list(grid.columns)], grid)
            assert frame.available_at_utc.item() == stamp
            assert frame.close.item() == 103.
            assert frame.concrete_instrument_id.item() == 'ES2603.CME'


def test_review_open_interest_at_first_session_matches_wider_slot():
    from slots.global_futures import build_global_futures_slot

    first, second = '2026-03-05', '2026-03-06'
    with duckdb.connect(config={'threads': 1}) as conn:
        _, calendar = _populate(conn, root='NQ', exchange='CME', start=first, end=second,
            expiries=['2026-03-20'], calendar_id='CME Globex Equity', reference='NYSE')
        wide = build_global_futures_slot(conn, product_root='NQ', start=first, end=second)
        narrow = build_global_futures_slot(conn, product_root='NQ', start=second, end=second)
        grid = narrow.calendar.bar_grid('30min').head(1).assign(instrument_id='NQ2603.CME')
        expected = wide.read_aux_features(grid, features=['open_interest'])
        assert expected.open_interest.item() == 300.
        assert expected.available_at_utc.item() == calendar.session_on(first).segments[-1][1]
        pd.testing.assert_frame_equal(narrow.read_aux_features(grid, features=['open_interest']), expected)


@pytest.mark.parametrize('stored_days', [2, 5])
def test_review_expiry_policy_validates_resolved_default_and_explicit_days(stored_days):
    from slots.futures import DaysBeforeExpiry
    from slots.global_futures import build_global_futures_slot

    start, day = '2026-03-04', '2026-03-05'
    with duckdb.connect(config={'threads': 1}) as conn:
        _, calendar = _populate(conn, root='ES', exchange='CME', start=start, end=day,
            expiries=['2026-03-10', '2026-06-18'], calendar_id='CME Globex Equity', reference='NYSE')
        build_roll_schedule(conn, product_roots=['ES'], start=day, end=day, rule=DaysBeforeExpiry(stored_days))
        open_utc = calendar.session_on(day).segments[0][0]
        for policy, days in [('days_before_expiry', 5), (DaysBeforeExpiry(5), 5), (DaysBeforeExpiry(2), 2)]:
            slot = build_global_futures_slot(conn, product_root='ES', start=start, end=day, roll_policy=policy)
            if days == stored_days:
                contract = slot.universe.resolve_active_contract('ES', as_of_utc=open_utc)
                assert contract == ('ES2603.CME' if days == 2 else 'ES2606.CME')
            else:
                with pytest.raises(ValueError, match='Roll schedule must use days_before_expiry'):
                    slot.universe.resolve_active_contract('ES', as_of_utc=open_utc)


@pytest.mark.usefixtures('warm_market_calendars')
def test_default_max_oi_slot_excludes_expiring_contract_and_matches_tradability_mask(
    tmp_path, _as_of_sample_db,
) -> None:
    from slots.cn_futures import build_cn_futures_slot

    db_path = tmp_path / 'max_oi_expiry.duckdb'
    shutil.copy2(_as_of_sample_db, db_path)
    end = '2026-01-09'
    with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
        conn.execute('DELETE FROM futures_roll_schedule')
        conn.execute("UPDATE instrument_metadata SET contract_expiry='2026-01-08' WHERE instrument_id='CU2602.SHFE'")
        conn.execute("UPDATE market_bars_1d SET open_interest=1000 WHERE instrument_id='CU2602.SHFE'")
        build_roll_schedule(conn, product_roots=['CU'], start='2026-01-06', end=end)
        slot = build_cn_futures_slot(conn, product_root='CU', start='2026-01-06', end=end)
        cal = slot.calendar
        jan6_open = cal.session_on('2026-01-06').segments[0][0]
        jan7_open = cal.session_on('2026-01-07').segments[0][0]
        jan8_open = cal.session_on('2026-01-08').segments[0][0]
        jan8_close = cal.session_on('2026-01-08').segments[-1][1]
        jan9_open = cal.session_on('2026-01-09').segments[0][0]
        jan9_close = cal.session_on('2026-01-09').segments[-1][1]
        assert slot.universe.resolve_active_contract('CU', as_of_utc=jan6_open) == 'CU2602.SHFE'
        assert slot.universe.resolve_active_contract('CU', as_of_utc=jan7_open) == 'CU2603.SHFE'
        assert slot.universe.resolve_active_contract('CU', as_of_utc=jan8_open) == 'CU2603.SHFE'
        grid_jan8 = pd.DataFrame({
            'instrument_id': ['CU', 'CU'],
            'timestamp_utc': [jan8_open, jan8_close],
            'session_id': ['2026-01-08', '2026-01-08'],
            'execution_price_field': ['open', 'close'],
        })
        assert slot.microstructure.tradability_mask(grid_jan8, instrument_id='CU').all()
        assert not slot.microstructure.tradability_mask(grid_jan8, instrument_id='CU2602.SHFE').any()
        assert slot.microstructure.tradability_mask(
            grid_jan8.assign(reduce_only=True), instrument_id='CU2602.SHFE'
        ).tolist() == [True, True]
        grid_jan9 = pd.DataFrame({
            'instrument_id': ['CU2602.SHFE', 'CU2602.SHFE'],
            'timestamp_utc': [jan9_open, jan9_close],
            'session_id': ['2026-01-09', '2026-01-09'],
            'execution_price_field': ['open', 'close'],
            'reduce_only': [True, True],
        })
        assert not slot.microstructure.tradability_mask(grid_jan9, instrument_id='CU2602.SHFE').any()
        bars = slot.bar_feed.read_execution_bars(['CU'], '1d', start_utc=jan8_open, end_utc=jan8_close)
        assert bars.concrete_instrument_id.tolist() == ['CU2603.SHFE']


def _build_abutting_overnight_slot(
    conn: duckdb.DuckDBPyConnection,
    *,
    expiries: tuple[str, str] = ('2026-01-20', '2026-02-20'),
    contract_months: tuple[str, str] = ('2026-01', '2026-02'),
    gap: float = 0.0,
    exclude_delivery_month: bool = False,
    adjustment: str = 'none',
):
    from slots.global_futures import build_global_futures_slot

    spec = {
        'timezone': 'Asia/Shanghai',
        'weekdays': [0, 1, 2, 3, 4],
        'segments': [{'open': '21:00', 'close': '21:00', 'open_day_offset': -1, 'close_day_offset': 0}],
    }
    start, end = '2026-01-05', '2026-01-08'
    cal = SessionCalendar('CME_CONT', start, end, rth_reference_calendar='CME_CONT', custom_sessions=spec)
    sched = BarSchedule(cal, '1h', bucket_strategy='segment_anchored')
    declare_futures_bars(conn, 'CME', calendar_source='custom_sessions', calendar_id='CME_CONT', timezone='Asia/Shanghai')
    contracts = ('ES2601.CME', 'ES2602.CME')
    meta = pd.DataFrame([
        dict(
            instrument_id=cid, asset_class='futures', exchange='CME', timezone='Asia/Shanghai',
            contract_expiry=exp, contract_month=month, price_adjustment='none', point_value=20.,
            calendar_id='CME_CONT', product_root='ES', rth_reference_calendar='CME_CONT',
            custom_sessions=json.dumps(spec),
        )
        for cid, exp, month in zip(contracts, expiries, contract_months)
    ])
    oi_by_day = {
        '2026-01-05': (500., 100.),
        '2026-01-06': (100., 600.),
        '2026-01-07': (100., 600.),
        '2026-01-08': (100., 600.),
    }
    frames = []
    for idx, cid in enumerate(contracts):
        base_price = 100. + (gap if idx else 0.)
        for day in cal.sessions():
            day_str = day.strftime('%Y-%m-%d')
            slots = sched.for_session(day_str)
            frames.append(pd.DataFrame({
                'timestamp_utc': slots['start_utc'], 'instrument_id': cid, 'frequency': '1h',
                'open': base_price, 'high': base_price + 2., 'low': base_price - 1., 'close': base_price,
                'open_interest': oi_by_day[day_str][idx], 'volume': 500., 'source': 'synthetic', 'data_version': 'v1',
            }))
    import_market_bars(conn, pd.concat(frames, ignore_index=True), meta,
                       bucket_strategy='segment_anchored', legacy_compatibility=False)
    build_roll_schedule(conn, product_roots=['ES'], start='2026-01-06', end=end)
    slot = build_global_futures_slot(
        conn, product_root='ES', start='2026-01-06', end=end,
        adjustment=adjustment, exclude_delivery_month=exclude_delivery_month,
    )
    return slot, cal


@pytest.mark.parametrize(
    ('case_name', 'session_date', 'offset_seconds', 'exclude_delivery_month', 'expected_contract', 'expected_tradable'),
    [
        ('abutting_close_respects_session_date_tradable', '2026-01-06', 0, False, 'ES2601.CME', True),
        ('abutting_close_respects_session_date_delivery_blocked', '2026-01-06', 0, True, 'ES2601.CME', False),
        ('past_session_from_later_as_of', '2026-01-06', 3600, False, 'ES2601.CME', None),
        ('future_session_before_open_fails_closed', '2026-01-07', -1, False, None, None),
        ('non_trading_weekend_session_fails_closed', '2026-01-10', 0, False, None, None),
        ('none_session_date_uses_next_open', None, 0, False, 'ES2602.CME', None),
    ],
)
def test_resolve_active_contract_and_tradability_respect_session_date_at_boundaries(
    case_name: str,
    session_date: str | None,
    offset_seconds: int,
    exclude_delivery_month: bool,
    expected_contract: str | None,
    expected_tradable: bool | None,
) -> None:
    from utils.bars.source import MissingBarDataError

    with duckdb.connect(config={'threads': 1}) as conn:
        slot, cal = _build_abutting_overnight_slot(conn, exclude_delivery_month=exclude_delivery_month)
        s1_close = cal.session_on('2026-01-06').segments[-1][1]
        s2_open = cal.session_on('2026-01-07').segments[0][0]
        assert s1_close == s2_open
        as_of = s2_open + pd.Timedelta(seconds=offset_seconds)

        if expected_contract is None:
            with pytest.raises(MissingBarDataError):
                slot.universe.resolve_active_contract('ES', as_of_utc=as_of, session_date=session_date)
        else:
            assert slot.universe.resolve_active_contract(
                'ES', as_of_utc=as_of, session_date=session_date
            ) == expected_contract

        if expected_tradable is not None:
            grid = pd.DataFrame({
                'instrument_id': ['ES'],
                'timestamp_utc': [s1_close],
                'session_id': [session_date],
                'execution_price_field': ['close'],
            })
            assert slot.microstructure.tradability_mask(grid, instrument_id='ES').tolist() == [expected_tradable]
            aux_s1 = slot.read_aux_features(
                grid[['instrument_id', 'timestamp_utc', 'session_id']],
                features=['days_to_expiry', 'open_interest'],
            )
            assert aux_s1['days_to_expiry'].item() == (
                slot.universe.instrument_spec('ES2601.CME').expiry_date - pd.Timestamp('2026-01-06').date()
            ).days
            aux_s2 = slot.read_aux_features(
                pd.DataFrame({'instrument_id': ['ES'], 'timestamp_utc': [s2_open], 'session_id': ['2026-01-07']}),
                features=['days_to_expiry', 'open_interest'],
            )
            assert aux_s2['days_to_expiry'].item() == (
                slot.universe.instrument_spec('ES2602.CME').expiry_date - pd.Timestamp('2026-01-07').date()
            ).days
        elif session_date in ('2026-01-07', '2026-01-10'):
            bad_grid = pd.DataFrame({
                'instrument_id': ['ES'],
                'timestamp_utc': [as_of],
                'session_id': [session_date],
            })
            with pytest.raises(ValueError, match='Futures feature Session mismatch'):
                slot.read_aux_features(bad_grid, features=['days_to_expiry'])


@pytest.mark.parametrize(
    ('session_day', 'expect_active'),
    [
        ('2026-01-06', True),
        ('2026-01-07', False),
        ('2026-01-08', False),
    ],
)
def test_futures_expiry_predicate_unified_across_universe_active_and_tradability(
    session_day: str,
    expect_active: bool,
) -> None:
    from utils.bars.source import MissingBarDataError

    with duckdb.connect(config={'threads': 1}) as conn:
        slot, cal = _build_abutting_overnight_slot(conn, expiries=('2026-01-07', '2026-02-20'))
        session = cal.session_on(session_day)
        opened, closed = session.segments[0][0], session.segments[-1][1]

        universe = slot.universe.resolve_universe('ES', as_of_utc=opened)
        assert ('ES2601.CME' in universe) is expect_active
        assert 'ES2602.CME' in universe

        for anchor, sids in (
            (opened, (None, session_day)),
            (closed - pd.Timedelta(seconds=1), (None, session_day)),
            (closed, (session_day,)),
        ):
            for sid in sids:
                if expect_active:
                    assert slot.universe.resolve_active_contract(
                        'ES2601.CME', as_of_utc=anchor, session_date=sid
                    ) == 'ES2601.CME'
                else:
                    with pytest.raises(MissingBarDataError):
                        slot.universe.resolve_active_contract(
                            'ES2601.CME', as_of_utc=anchor, session_date=sid
                        )

        grid = pd.DataFrame({
            'instrument_id': ['ES2601.CME', 'ES2601.CME'],
            'timestamp_utc': [opened, closed],
            'session_id': [session_day, session_day],
            'execution_price_field': ['open', 'close'],
        })
        assert slot.microstructure.tradability_mask(grid, instrument_id='ES2601.CME').tolist() == [
            expect_active, expect_active
        ]


@pytest.mark.parametrize(
    ('gap', 'adjustment'),
    [
        (0.0, 'none'),
        (50.0, 'panama_canal'),
        (-30.0, 'ratio_back'),
    ],
)
def test_overnight_roll_boundary_parity_with_roll_gap_and_future_tamper(
    gap: float,
    adjustment: str,
) -> None:
    with duckdb.connect(config={'threads': 1}) as conn:
        slot, cal = _build_abutting_overnight_slot(conn, gap=gap, adjustment=adjustment)
        s1_open, s1_close = cal.session_on('2026-01-06').segments[0][0], cal.session_on('2026-01-06').segments[-1][1]
        s2_open = cal.session_on('2026-01-07').segments[0][0]
        assert s1_close == s2_open

        last_s1_bar_start = s1_close - pd.Timedelta(hours=1)
        sig_before = slot.bar_feed.read_signal_bars(
            ['ES'], '1h', start_utc=s1_open, end_utc=last_s1_bar_start, as_of_utc=s1_close - pd.Timedelta(seconds=1)
        )
        exec_s1 = slot.bar_feed.read_execution_bars(['ES'], '1h', start_utc=s1_open, end_utc=last_s1_bar_start)
        assert sig_before['concrete_instrument_id'].iloc[-1] == 'ES2601.CME'
        assert exec_s1['concrete_instrument_id'].iloc[-1] == 'ES2601.CME'
        assert sig_before['close'].iloc[-1] == 100.0
        assert exec_s1['close'].iloc[-1] == 100.0
        assert slot.universe.resolve_active_contract(
            'ES', as_of_utc=s1_close, session_date='2026-01-06'
        ) == 'ES2601.CME'
        grid_close = pd.DataFrame({
            'instrument_id': ['ES'],
            'timestamp_utc': [s1_close],
            'session_id': ['2026-01-06'],
            'execution_price_field': ['close'],
        })
        assert slot.microstructure.tradability_mask(grid_close, instrument_id='ES').tolist() == [True]

        conn.execute('UPDATE market_bars_60min SET close=99999.0 WHERE timestamp_utc>=?', [s2_open])
        conn.execute("DELETE FROM futures_roll_schedule WHERE effective_session_id>='2026-01-07'")
        sig_tampered = slot.bar_feed.read_signal_bars(
            ['ES'], '1h', start_utc=s1_open, end_utc=last_s1_bar_start, as_of_utc=s1_close - pd.Timedelta(seconds=1)
        )
        pd.testing.assert_frame_equal(sig_before, sig_tampered, check_exact=True)
        assert slot.universe.resolve_active_contract(
            'ES', as_of_utc=s1_close, session_date='2026-01-06'
        ) == 'ES2601.CME'
        assert slot.microstructure.tradability_mask(grid_close, instrument_id='ES').tolist() == [True]


@pytest.fixture(scope='module')
def _rb_aux_db(tmp_path_factory: pytest.TempPathFactory, warm_market_calendars):
    del warm_market_calendars
    db_path = tmp_path_factory.mktemp('rb_aux_sample') / 'rb_aux.duckdb'
    start, end = '2026-01-05', '2026-01-08'
    with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
        _, cal = _populate(
            conn, root='RB', exchange='SHFE', start=start, end=end,
            expiries=['2026-02-20', '2026-03-20'],
        )
        t_05 = cal.session_on('2026-01-05').segments[0][0]
        t_06 = cal.session_on('2026-01-06').segments[0][0]
        conn.execute('UPDATE market_bars_1d SET open_interest=500 WHERE instrument_id=? AND timestamp_utc=?', ['RB2602.SHFE', t_05])
        conn.execute('UPDATE market_bars_1d SET open_interest=100 WHERE instrument_id=? AND timestamp_utc=?', ['RB2603.SHFE', t_05])
        conn.execute('UPDATE market_bars_1d SET open_interest=100 WHERE instrument_id=? AND timestamp_utc>=?', ['RB2602.SHFE', t_06])
        conn.execute('UPDATE market_bars_1d SET open_interest=800 WHERE instrument_id=? AND timestamp_utc>=?', ['RB2603.SHFE', t_06])
        build_roll_schedule(conn, product_roots=['RB'], start='2026-01-06', end=end)
    return db_path, cal


@pytest.mark.usefixtures('warm_market_calendars')
@pytest.mark.parametrize(
    'feature_set',
    [('open_interest', 'days_to_expiry'), ('open_interest',), ('days_to_expiry',)],
)
def test_continuous_root_read_aux_features_causal_across_roll(
    tmp_path,
    _rb_aux_db,
    feature_set: tuple[str, ...],
) -> None:
    """C1 (I3): read_aux_features supports continuous root without future roll leakage."""
    from slots.cn_futures import build_cn_futures_slot

    src_db, cal = _rb_aux_db
    db_path = tmp_path / f"rb_aux_{'_'.join(feature_set)}.duckdb"
    shutil.copy2(src_db, db_path)
    end = '2026-01-08'
    with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
        t_07 = cal.session_on('2026-01-07').segments[0][0]
        slot = build_cn_futures_slot(conn, product_root='RB', start='2026-01-06', end=end)

        s06 = cal.session_on('2026-01-06')
        s07 = cal.session_on('2026-01-07')
        grid = pd.DataFrame({
            'instrument_id': ['RB', 'RB', 'RB', 'RB'],
            'timestamp_utc': [s06.segments[0][0], s06.segments[-1][1], s07.segments[0][0], s07.segments[-1][1]],
            'session_id': ['2026-01-06', '2026-01-06', '2026-01-07', '2026-01-07'],
        })
        aux = slot.read_aux_features(grid, features=list(feature_set))
        assert aux['instrument_id'].tolist() == ['RB', 'RB', 'RB', 'RB']
        assert (aux['available_at_utc'] <= aux['timestamp_utc']).all()
        if 'days_to_expiry' in feature_set:
            assert aux['days_to_expiry'].tolist() == [45, 45, 72, 72]
        if 'open_interest' in feature_set:
            # 2026-01-05 has no roll-schedule row -> NaN; 2026-01-07 open must read closed 2026-01-06 RB2602 (100.0).
            assert np.isnan(aux['open_interest'].iloc[0])
            assert aux['open_interest'].iloc[1:].tolist() == [100.0, 100.0, 800.0]
            narrow = build_cn_futures_slot(conn, product_root='RB', start='2026-01-07', end=end)
            narrow_aux = narrow.read_aux_features(grid.iloc[2:3], features=list(feature_set))
            pd.testing.assert_frame_equal(
                aux.iloc[2:3].reset_index(drop=True), narrow_aux.reset_index(drop=True), check_exact=True
            )

        with pytest.raises(ValueError, match='Unknown concrete futures instrument'):
            slot.read_aux_features(grid.iloc[:1].assign(instrument_id='RB_UNKNOWN'), features=list(feature_set))

        # Tampering future bars and deleting roll schedule >= 2026-01-07 must leave 2026-01-06 prefix unchanged.
        conn.execute('UPDATE market_bars_1d SET open_interest=99999 WHERE timestamp_utc>=?', [t_07])
        conn.execute("DELETE FROM futures_roll_schedule WHERE effective_session_id>='2026-01-07'")
        prefix_aux = slot.read_aux_features(grid.iloc[:2], features=list(feature_set))
        pd.testing.assert_frame_equal(aux.iloc[:2].reset_index(drop=True), prefix_aux, check_exact=True)
        if feature_set == ('open_interest',):
            open_07_aux = slot.read_aux_features(grid.iloc[:3], features=['open_interest'])
            pd.testing.assert_frame_equal(aux.iloc[:3].reset_index(drop=True), open_07_aux, check_exact=True)


@pytest.mark.usefixtures('warm_market_calendars')
@pytest.mark.parametrize('case', ['cn_eth_only_rb', 'us_eth_only_nq', 'cn_daytime_only_if'])
def test_rth_daily_read_fails_closed_for_eth_only_and_supports_aligned_rth_source(case: str) -> None:
    """C2 (I4): view='RTH' + frequency='1d' fails closed on misaligned ETH-only sources and allows aligned RTH==ETH."""
    from slots.cn_futures import build_cn_futures_slot
    from slots.global_futures import build_global_futures_slot
    from utils.bars.source import MissingBarDataError

    with duckdb.connect(config={'threads': 1}) as conn:
        cal_kwargs = {}
        if case == 'cn_eth_only_rb':
            root, exchange, builder = 'RB', 'SHFE', build_cn_futures_slot
            start, end = '2026-01-05', '2026-01-07'
            expiries = ['2026-02-20', '2026-03-20']
        elif case == 'us_eth_only_nq':
            root, exchange, builder = 'NQ', 'CME', build_global_futures_slot
            start, end = '2026-03-05', '2026-03-09'
            expiries = ['2026-03-20', '2026-06-18']
            cal_kwargs = {'calendar_id': 'CME Globex Equity', 'reference': 'NYSE'}
        else:
            root, exchange, builder = 'IF', 'CFFEX', build_cn_futures_slot
            start, end = '2026-01-05', '2026-01-07'
            expiries = ['2026-02-20', '2026-03-20']

        _, cal = _populate(conn, root=root, exchange=exchange, start=start, end=end, expiries=expiries, **cal_kwargs)
        slot_start = '2026-03-06' if root == 'NQ' else '2026-01-06'
        build_roll_schedule(conn, product_roots=[root], start=slot_start, end=end)

        slot = builder(conn, product_root=root, start=slot_start, end=end, view='RTH')
        lo = cal.session_on(slot_start).segments[0][0]
        hi = cal.session_on(end).segments[-1][1]
        if case == 'cn_daytime_only_if':
            sig = slot.bar_feed.read_signal_bars([root], '1d', start_utc=lo, end_utc=hi, as_of_utc=hi)
            exe = slot.bar_feed.read_execution_bars([root], '1d', start_utc=lo, end_utc=hi)
            assert len(sig) == len(slot.calendar.sessions()) and len(exe) == len(slot.calendar.sessions())
        else:
            with pytest.raises(MissingBarDataError, match="view='RTH'.*frequency=1d"):
                slot.bar_feed.read_execution_bars([root], '1d', start_utc=lo, end_utc=hi)
            with pytest.raises(MissingBarDataError, match="view='RTH'.*frequency=1d"):
                slot.bar_feed.read_signal_bars([root], '1d', start_utc=lo, end_utc=hi, as_of_utc=hi)
            if case == 'us_eth_only_nq':
                rth_sess = cal.session_on('2026-03-06', 'RTH')
                eth_sess = cal.session_on('2026-03-06', 'ETH')
                rth_ts = rth_sess.segments[-1][1]
                eth_ts = eth_sess.segments[-1][1]
                assert slot.bar_feed.read_signal_bars(
                    [root], '1d', start_utc=rth_ts, end_utc=rth_ts, as_of_utc=rth_ts - pd.Timedelta(seconds=1)
                ).empty
                # Even if an unverified synthetic row exists at rth_open, market_bars_1d still lacks RTH metadata proof.
                conn.execute(
                    "INSERT INTO market_bars_1d (instrument_id, timestamp_utc, frequency, open, high, low, close, "
                    "volume, source, data_version, money, factor, n_source_bars, n_expected_bars, is_complete, open_interest) "
                    "VALUES ('NQ2603.CME', ?, '1d', 200.0, 205.0, 198.0, 202.0, 50.0, 'synthetic', 'v1', NULL, NULL, 1, 1, TRUE, 300.0)",
                    [rth_sess.segments[0][0]],
                )
                for q_ts in (rth_ts, eth_ts):
                    with pytest.raises(MissingBarDataError, match="view='RTH'.*frequency=1d"):
                        slot.bar_feed.read_execution_bars([root], '1d', start_utc=q_ts, end_utc=q_ts)


@pytest.mark.parametrize(
    ('session_day', 'instrument_arg', 'reduce_val', 'exclude_delivery', 'expected'),
    [
        ('2026-01-06', 'ES2601.CME', False, False, [True, True]),
        ('2026-01-06', 'ES2601.CME', False, True, [False, False]),
        ('2026-01-06', 'ES2601.CME', True, True, [True, True]),
        ('2026-01-07', 'ES2601.CME', False, False, [False, False]),
        ('2026-01-07', 'ES2601.CME', False, True, [False, False]),
        ('2026-01-07', 'ES2601.CME', pd.NA, False, [False, False]),
        ('2026-01-07', 'ES2601.CME', 'False', False, [False, False]),
        ('2026-01-07', 'ES2601.CME', '0', False, [False, False]),
        ('2026-01-07', 'ES2601.CME', 'True', True, [False, False]),
        ('2026-01-07', 'ES2601.CME', True, False, [True, True]),
        ('2026-01-07', 'ES2601.CME', np.bool_(True), False, [True, True]),
        ('2026-01-07', 'ES2601.CME', True, True, [True, True]),
        ('2026-01-08', 'ES2601.CME', True, False, [False, False]),
        ('2026-01-08', 'ES2601.CME', True, True, [False, False]),
        ('2026-01-08', 'ES2601.CME', False, True, [False, False]),
        ('2026-01-07', 'ES', True, False, [True, True]),
    ],
)
def test_tradability_mask_reduce_only_contract_on_expiry_boundary(
    session_day: str,
    instrument_arg: str,
    reduce_val: object,
    exclude_delivery: bool,
    expected: list[bool],
) -> None:
    """C3 / CB-2 (I6): Concrete contracts allow reduce_only through expiry even in delivery month."""
    with duckdb.connect(config={'threads': 1}) as conn:
        slot, cal = _build_abutting_overnight_slot(
            conn, expiries=('2026-01-07', '2026-02-20'), exclude_delivery_month=exclude_delivery
        )
        sess = cal.session_on(session_day)
        grid = pd.DataFrame({
            'instrument_id': [instrument_arg, instrument_arg],
            'timestamp_utc': [sess.segments[0][0], sess.segments[-1][1]],
            'session_id': [session_day, session_day],
            'execution_price_field': ['open', 'close'],
            'reduce_only': [reduce_val, reduce_val],
        })
        assert slot.microstructure.tradability_mask(grid, instrument_id=instrument_arg).tolist() == expected


@pytest.mark.parametrize('exclude_delivery_month', [False, True])
def test_futures_tradability_allows_reduce_only_exit_when_exclude_delivery_month_enabled(
    exclude_delivery_month: bool,
) -> None:
    """CB-2 (I6): Gate 2 reproducer for RB2405.XSGE reduce_only exit on expiry inside delivery month."""
    from datetime import date
    from slots.futures.slot import _FuturesData
    from utils.slots.contracts import InstrumentSpec

    cal = SessionCalendar.from_pmc('2024-05-01', '2024-05-31')
    data = object.__new__(_FuturesData)
    data.calendar, data.view, data.root, data.exclude_delivery_month = cal, 'ETH', 'RB', exclude_delivery_month
    data.specs = {
        'RB2405.XSGE': InstrumentSpec(
            instrument_id='RB2405.XSGE', asset_class='futures',
            currency='CNY', contract_multiplier=10.0, expiry_date=date(2024, 5, 15),
        )
    }
    data.metadata = {'RB2405.XSGE': {'contract_month': '2024-05'}}
    ts = cal.session_on('2024-05-15', 'ETH').segments[-1][1]
    grid = pd.DataFrame({
        'timestamp_utc': [ts, ts],
        'session_id': ['2024-05-15', '2024-05-15'],
        'execution_price_field': ['close', 'close'],
        'reduce_only': [False, True],
    })
    assert data.tradability_mask(grid, instrument_id='RB2405.XSGE').tolist() == [False, True]


@pytest.mark.parametrize(
    ('session_day', 'expiries', 'exclude_delivery', 'force_expired_binding'),
    [
        ('2026-01-06', ('2026-01-20', '2026-02-20'), True, False),
        ('2026-01-07', ('2026-01-07', '2026-02-20'), False, True),
    ],
)
def test_tradability_mask_root_blocks_delivery_month_and_expired_even_when_reduce_only(
    session_day: str,
    expiries: tuple[str, str],
    exclude_delivery: bool,
    force_expired_binding: bool,
) -> None:
    """CB-2 (I6): Continuous root must still block delivery-month or expired bindings even with reduce_only=True."""
    with duckdb.connect(config={'threads': 1}) as conn:
        slot, cal = _build_abutting_overnight_slot(
            conn, expiries=expiries, exclude_delivery_month=exclude_delivery
        )
        if force_expired_binding:
            conn.execute(
                "UPDATE futures_roll_schedule SET to_contract='ES2601.CME' WHERE effective_session_id=?",
                [session_day],
            )
        sess = cal.session_on(session_day)
        grid = pd.DataFrame({
            'instrument_id': ['ES', 'ES'],
            'timestamp_utc': [sess.segments[0][0], sess.segments[-1][1]],
            'session_id': [session_day, session_day],
            'execution_price_field': ['open', 'close'],
            'reduce_only': [True, True],
        })
        assert slot.microstructure.tradability_mask(grid, instrument_id='ES').tolist() == [False, False]


@pytest.mark.parametrize(
    ('case_name', 'adjustment'),
    [
        ('es_eth_daily_holiday', 'none'),
        ('es_eth_daily_holiday', 'ratio_back'),
        ('es_eth_daily_holiday', 'panama_canal'),
        ('custom_rth_daily', 'none'),
        ('es_eth_intraday_holiday', 'panama_canal'),
        ('es_rth_intraday_holiday', 'none'),
    ],
)
def test_nere2170_batched_futures_read_matches_continuous_oracle_and_prefix_invariant(case_name: str, adjustment: str) -> None:
    """CE-1/CE-5 (I1/I2): Batched _FuturesData._read matches oracle on UTC/availability/holidays/missing-bar/prefix."""
    from slots.global_futures import build_global_futures_slot
    from utils.bars.source import MissingBarDataError

    with duckdb.connect(config={'threads': 1}) as conn:
        if case_name == 'custom_rth_daily':
            spec = {'timezone': 'UTC', 'weekdays': [0, 1, 2, 3, 4], 'segments': [{'open': '09:00', 'close': '15:00'}]}
            root, exchange, view, freq, start, end, expiries = 'IF', 'CME', 'RTH', '1d', '2026-01-05', '2026-01-12', ['2026-02-20', '2026-03-20']
            cal = SessionCalendar('CUSTOM_DAY', start, end, rth_reference_calendar='CUSTOM_DAY', custom_sessions=spec)
            declare_futures_bars(conn, 'CME', calendar_source='custom_sessions', calendar_id='CUSTOM_DAY', timezone='UTC')
            sched = BarSchedule(cal, freq, bucket_strategy='segment_anchored')
            rows, meta = [], []
            for idx, exp in enumerate(expiries):
                cid = f'{root}{exp[2:7].replace("-", "")}.{exchange}'
                meta.append(dict(instrument_id=cid, asset_class='futures', exchange=exchange, timezone='UTC', contract_expiry=exp, contract_month=exp[:7], price_adjustment='none', point_value=20., calendar_id='CUSTOM_DAY', product_root=root, rth_reference_calendar='CUSTOM_DAY', custom_sessions=json.dumps(spec)))
                for pos, d in enumerate(cal.sessions()):
                    slots = sched.for_session(d)
                    px = 100. + idx * 20. + pos * 2.
                    rows.append(pd.DataFrame(dict(timestamp_utc=slots.start_utc, instrument_id=cid, frequency=freq, open=px, high=px + 2., low=px - 1., close=px + 1., open_interest=300., volume=500., source='synthetic', data_version='v1')))
            import_market_bars(conn, pd.concat(rows, ignore_index=True), pd.DataFrame(meta), bucket_strategy='segment_anchored', legacy_compatibility=False)
        else:
            root, exchange, view = 'ES', 'CME', ('RTH' if 'rth' in case_name else 'ETH')
            freq, start, end, expiries = ('30min' if 'intraday' in case_name else '1d'), '2025-12-31', '2026-01-07', ['2026-03-20', '2026-06-18']
            _, cal = _populate(conn, root=root, exchange=exchange, start=start, end=end, expiries=expiries, frequency=freq, calendar_id='CME Globex Equity', reference='NYSE')

        sessions = [d.strftime('%Y-%m-%d') for d in cal.sessions()]
        roll_start, mid_day = sessions[1], sessions[len(sessions) // 2]
        table_name, first_contract = Frequency.parse(freq).table_name, f'{root}{expiries[0][2:7].replace("-", "")}.{exchange}'
        mid_open, mid_close = cal.session_on(mid_day).segments[0][0], cal.session_on(mid_day).segments[-1][1]
        conn.execute(f'UPDATE {table_name} SET open_interest=900 WHERE instrument_id=? AND timestamp_utc<?', [first_contract, mid_open])
        conn.execute(f'UPDATE {table_name} SET open_interest=50 WHERE instrument_id=? AND timestamp_utc>=?', [first_contract, mid_open])
        build_roll_schedule(conn, product_roots=[root], start=roll_start, end=end)
        slot = build_global_futures_slot(conn, product_root=root, start=roll_start, end=end, view=view, adjustment=adjustment)
        lo, hi = cal.session_on(roll_start).segments[0][0], cal.session_on(end).segments[-1][1]
        legacy_adj = {'none': 'none', 'ratio_back': 'ratio_back_adjust', 'panama_canal': 'diff_back_adjust'}[adjustment]
        oracle_root = ContinuousBarSource(conn).read(root, freq, lo, hi, view=view, adjust=legacy_adj)
        batched_sig = slot.bar_feed.read_signal_bars([root, first_contract], freq, start_utc=lo, end_utc=hi, as_of_utc=hi)
        batched_exec = slot.bar_feed.read_execution_bars([root, first_contract], freq, start_utc=lo, end_utc=hi)
        sig_root = batched_sig.loc[batched_sig.instrument_id.eq(root)].reset_index(drop=True)
        grid = slot.calendar.bar_grid(freq, roll_start, end, view=view).reset_index(drop=True)
        pd.testing.assert_frame_equal(sig_root[['timestamp_utc', 'session_id']], grid)
        assert sig_root.concrete_instrument_id.tolist() == oracle_root.contract_id.tolist()
        if case_name != 'custom_rth_daily':
            assert not sig_root.session_id.isin(['2026-01-01', '2026-01-03', '2026-01-04']).any()
        assert (sig_root['available_at_utc'] <= sig_root['timestamp_utc'] + pd.Timedelta(minutes=30 if freq == '30min' else 0)).all()
        if freq == '1d':
            expected_avail = pd.DatetimeIndex([cal.session_on(s, view).segments[-1][1] for s in sig_root.session_id], tz='UTC').as_unit('ns')
            pd.testing.assert_index_equal(pd.DatetimeIndex(sig_root['available_at_utc']).as_unit('ns'), expected_avail, check_names=False)
        _prices(sig_root, oracle_root)
        if adjustment == 'none':
            exec_root = batched_exec.loc[batched_exec.instrument_id.eq(root)].reset_index(drop=True)
            pd.testing.assert_frame_equal(exec_root[['timestamp_utc', 'session_id']], grid)
            _prices(exec_root, oracle_root)
        next_day = sessions[sessions.index(mid_day) + 1]
        next_open = cal.session_on(next_day).segments[0][0]
        prefix_before = slot.bar_feed.read_signal_bars([root], freq, start_utc=lo, end_utc=mid_close, as_of_utc=mid_close)
        conn.execute(f'UPDATE {table_name} SET close=88888.0, open_interest=99999.0 WHERE timestamp_utc>=?', [next_open])
        conn.execute('DELETE FROM futures_roll_schedule WHERE effective_session_id>=?', [next_day])
        pd.testing.assert_frame_equal(prefix_before, slot.bar_feed.read_signal_bars([root], freq, start_utc=lo, end_utc=mid_close, as_of_utc=mid_close), check_exact=True)
        conn.execute(f'DELETE FROM {table_name} WHERE timestamp_utc>=? AND timestamp_utc<?', [mid_open, mid_close])
        with pytest.raises(MissingBarDataError, match=f'Session={mid_day}'):
            slot.bar_feed.read_execution_bars([root], freq, start_utc=lo, end_utc=mid_close)


def test_nere2170_prefetch_roll_schedule_handles_missing_and_present_table() -> None:
    """CE-3: prefetch_roll_schedule returns None when table absent and session map when built."""
    from slots.global_futures import build_global_futures_slot

    with duckdb.connect(config={'threads': 1}) as conn:
        _populate(conn, root='ES', exchange='CME', start='2026-01-05', end='2026-01-07', expiries=['2026-03-20', '2026-06-18'], calendar_id='CME Globex Equity', reference='NYSE')
        slot_no_tbl = build_global_futures_slot(conn, product_root='ES', start='2026-01-06', end='2026-01-07')
        grid = slot_no_tbl.calendar.bar_grid('1d')
        assert slot_no_tbl.microstructure.prefetch_roll_schedule() is None
        assert not slot_no_tbl.microstructure.tradability_mask(grid, instrument_id='ES').any()
        assert slot_no_tbl.microstructure.tradability_mask(grid, instrument_id='ES2603.CME').all()
        build_roll_schedule(conn, product_roots=['ES'], start='2026-01-06', end='2026-01-07')
        plans = slot_no_tbl.microstructure.prefetch_roll_schedule()
        assert plans is not None and sorted(plans) == ['2026-01-06', '2026-01-07']
        assert slot_no_tbl.microstructure.tradability_mask(grid, instrument_id='ES').all()
