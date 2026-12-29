from functools import cache
import json
import shutil

import duckdb

from market_db_samples import declare_equity_bars, declare_futures_bars
import numpy as np
import pandas as pd
import pandas_market_calendars as pmc
import pytest

from utils.jq_ashare_local.panel import ASharePanelReader
from data_pipeline.loaders.market_bar_importer import import_market_bars
from utils import session_calendar
from utils.bars.builder import _aggregate, build_bars
from utils.bars.source import BarSource
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule

_SAMPLE_CACHE: dict[tuple[str, str, tuple[str, ...], str], tuple[pd.DataFrame, pd.DataFrame, SessionCalendar]] = {}


@pytest.fixture(scope='module', autouse=True)
def _warm_build_bars_calendars():
    get_cal, build_sched = pmc.get_calendar, session_calendar._schedule
    names = {'XSHG', 'SHFE_CU', 'SHFE_Day', 'DCE_M', 'DCE_Day'}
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
    _SAMPLE_CACHE.clear()


@pytest.fixture(scope='module')
def _bar_build_templates(tmp_path_factory, _warm_build_bars_calendars):
    root = tmp_path_factory.mktemp('build_bars_templates')
    templates = {}

    def get_template(calendar_id: str, strategy: str):
        key = (calendar_id, strategy)
        if key not in templates:
            bars, meta, cal = sample(calendar_id, strategy)
            bars.loc[0, 'factor'] = np.nan
            db_path = root / f'{calendar_id}_{strategy}.duckdb'
            with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
                if calendar_id == 'XSHG':
                    declare_equity_bars(conn)
                else:
                    declare_futures_bars(conn, meta.exchange.item())
                import_market_bars(conn, bars, meta, bucket_strategy=strategy)
            templates[key] = (db_path, bars, meta, cal)
        return templates[key]

    return get_template


def sample(calendar_id='XSHG', strategy='segment_anchored', days=('2026-01-06', '2026-01-08'), frequency='5min'):
    key = (calendar_id, strategy, tuple(days), frequency)
    cached = _SAMPLE_CACHE.get(key)
    if cached is not None:
        bars, meta, cal = cached
        return bars.copy(), meta.copy(), cal
    future = calendar_id != 'XSHG'
    root = calendar_id.split('_')[-1] if future else None
    instrument = f'{root}2602.{calendar_id.split("_")[0]}' if future else '000001.XSHG'
    exchange = calendar_id.split('_')[0]
    reference = exchange + '_Day' if future else 'XSHG'
    cal = SessionCalendar(calendar_id, days[0], days[-1], rth_reference_calendar=reference)
    schedule = BarSchedule(cal, frequency, bucket_strategy=strategy)
    grids = [schedule.for_session(d.strftime('%Y-%m-%d'))
             for d in cal.sessions()]
    times = pd.concat(grids).start_utc.reset_index(drop=True)
    x = np.arange(len(times), dtype=float) + 100
    bars = pd.DataFrame(dict(instrument_id=instrument, timestamp_utc=times, frequency=frequency,
        open=x, high=x+2, low=x-1, close=x+1, volume=2., money=20., factor=1.,
        source='synthetic', data_version='v1'))
    meta = pd.DataFrame([dict(instrument_id=instrument, asset_class='futures' if future else 'equity',
        exchange=exchange, timezone='Asia/Shanghai', contract_expiry='2026-02' if future else None,
        price_adjustment='none', point_value=1., calendar_id=calendar_id,
        product_root=root, rth_reference_calendar=reference)])
    _SAMPLE_CACHE[key] = (bars, meta, cal)
    return bars.copy(), meta.copy(), cal


@pytest.mark.parametrize('calendar_id,strategy', [('XSHG','segment_anchored'),
    ('SHFE_CU','segment_anchored'), ('SHFE_CU','session_clock'),
    ('DCE_M','segment_anchored'), ('DCE_M','session_clock')])
@pytest.mark.slow
def test_sql_ohlcv_and_incremental_build(tmp_path, _bar_build_templates, calendar_id, strategy):
    template_db, bars, meta, cal = _bar_build_templates(calendar_id, strategy)
    instrument = meta.instrument_id.iloc[0]
    db_path = tmp_path / 'bars.duckdb'
    shutil.copy2(template_db, db_path)
    with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
        args = dict(source='5min', targets=['15min', '60min', '1d'], instruments=[instrument],
                    start='2026-01-06', end='2026-01-08', bucket_strategy=strategy)
        first = build_bars(conn, **args)
        assert first['rebuilt_sessions'] == 9
        for target in args['targets']:
            result = BarSource(conn).read([instrument], target, args['start'], args['end'], 'ETH')
            expected = []
            bar_schedule = BarSchedule(cal, target, bucket_strategy=strategy)
            for day in cal.sessions():
                slots = bar_schedule.for_session(day.strftime('%Y-%m-%d'))
                for slot in slots.itertuples():
                    group = bars.loc[bars.timestamp_utc.ge(slot.start_utc) & bars.timestamp_utc.lt(slot.end_utc)]
                    expected.append((group.open.iloc[0], group.high.max(), group.low.min(),
                                     group.close.iloc[-1], group.volume.sum(), group.money.sum(), len(group)))
            assert result[['open','high','low','close','volume','money','n_source_bars']].to_numpy() == pytest.approx(np.array(expected))
            assert result.is_complete.all()
            assert result.factor.eq(1.).all()
        logs = conn.execute('SELECT * FROM bar_build_log ORDER BY frequency, session_id').fetchall()
        assert build_bars(conn, **args)['rebuilt_sessions'] == 0
        assert conn.execute('SELECT * FROM bar_build_log ORDER BY frequency, session_id').fetchall() == logs
        conn.execute('UPDATE market_bars_5min SET close=close+0.5 WHERE timestamp_utc=?', [bars.timestamp_utc.iloc[0]])
        assert build_bars(conn, **args)['rebuilt_sessions'] == 3
        versions = conn.execute('SELECT session_id, version FROM bar_build_log').fetchall()
        assert all(v == (2 if day == '2026-01-06' else 1) for day,v in versions)


def test_native_daily_refused_and_check_only_never_writes(tmp_path):
    bars, meta, _ = sample(days=('2026-01-06',))
    with duckdb.connect(str(tmp_path / 'native.duckdb')) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, bars, meta)
        # Synthetic fixture only; the product code must never write these tables.
        conn.execute("CREATE TABLE price_data_daily AS SELECT '000001.XSHG' stock_code, DATE '2026-01-06' date, 100.0 open, 200.0 high, 90.0 low, 148.0 AS \"close\", 96.0 volume, 960.0 money, 1.0 factor")
        args = dict(source='5min', targets=['1d'], instruments=['000001.XSHG'], start='2026-01-06', end='2026-01-06')
        before = conn.execute('SHOW TABLES').fetchall()
        with pytest.raises(ValueError, match='native'):
            build_bars(conn, **args)
        report = build_bars(conn, **args, check_only=True)
        assert report['comparisons'][0]['close_difference'] == 0
        assert report['comparisons'][0]['volume_difference'] == 0
        assert report['comparisons'][0]['missing_days'] == []
        assert conn.execute('SHOW TABLES').fetchall() == before


def test_unaligned_boundaries_refused(tmp_path):
    bars, meta, _ = sample('SHFE_CU', 'session_clock', days=('2026-01-06',), frequency='30min')
    with duckdb.connect(str(tmp_path / 'bad.duckdb')) as conn:
        declare_futures_bars(conn, 'SHFE')
        import_market_bars(conn, bars, meta, bucket_strategy='session_clock')
        with pytest.raises(ValueError, match='boundar'):
            build_bars(conn, source='30min', targets=['60min'], instruments=list(meta.instrument_id),
                       start='2026-01-06', end='2026-01-06', bucket_strategy='segment_anchored')


def test_domestic_strategy_required_on_import_and_build(tmp_path):
    bars, meta, _ = sample('DCE_M', days=('2026-01-06',))
    with duckdb.connect(str(tmp_path / 'futures.duckdb')) as conn:
        declare_futures_bars(conn, 'DCE')
        with pytest.raises(ValueError, match='bucket_strategy'):
            import_market_bars(conn, bars, meta, legacy_compatibility=False)
        import_market_bars(conn, bars, meta, bucket_strategy='segment_anchored')
        with pytest.raises(ValueError, match='bucket_strategy'):
            build_bars(conn, source='5min', targets=['60min'], instruments=list(meta.instrument_id),
                       start='2026-01-06', end='2026-01-06')


def test_disjoint_builds_do_not_claim_unbuilt_sessions(tmp_path):
    from utils.bars.source import MissingBarDataError
    bars, meta, _ = sample()
    with duckdb.connect(str(tmp_path / 'disjoint.duckdb')) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, bars, meta)
        for day in ['2026-01-06', '2026-01-08']:
            build_bars(conn, source='5min', targets=['15min'], instruments=['000001.XSHG'], start=day, end=day)
        with pytest.raises(MissingBarDataError, match='Session coverage'):
            BarSource(conn).read(['000001.XSHG'], '15min', '2026-01-06', '2026-01-08', 'ETH')


def test_harness_build_audit_and_import_derive(tmp_path, capsys):
    import json
    from tools.agent_harness.cli import main
    bars, meta, _ = sample(days=('2026-01-06',))
    csv, metadata = tmp_path / 'bars.csv', tmp_path / 'instruments.json'
    bars.to_csv(csv, index=False)
    meta.to_json(metadata, orient='records')
    path = tmp_path / 'cli.duckdb'
    with duckdb.connect(str(path)) as connection:
        declare_equity_bars(connection)
    common = ['--db', str(path), '--output-root', str(tmp_path / 'reports')]
    assert main(['import-bars', *common, '--bars', str(csv), '--metadata', str(metadata),
                 '--derive', '15min']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['metrics']['imported_bars'] == 48
    assert main(['build-bars', *common, '--source', '5min', '--targets', '60min',
                 '--instruments', '000001.XSHG', '--start', '2026-01-06', '--end', '2026-01-06']) == 0
    assert json.loads(capsys.readouterr().out)['metrics']['rebuilt_sessions'] == 1
    assert main(['audit-bars', *common]) == 0
    assert json.loads(capsys.readouterr().out)['metrics']['audited_sessions'] == 3


def test_legacy_source_in_database_with_other_instrument_metadata(tmp_path):
    with duckdb.connect(str(tmp_path / 'mixed.duckdb')) as conn:
        declare_equity_bars(conn)
        conn.from_df(ASharePanelReader._legacy_metadata(['000002.XSHG'], 'Asia/Shanghai')).create('instrument_metadata')
        legacy = pd.DataFrame(dict(stock_code=['000001.XSHG'], date=pd.to_datetime(['2026-01-06 09:35']),
            open=[100.], high=[102.], low=[99.], close=[101.], volume=[2.]))
        conn.from_df(legacy).create('price_data_5m')
        result = build_bars(conn, source='5min', targets=['15min'], instruments=['000001.XSHG'],
                            start='2026-01-06', end='2026-01-06')
        assert result['rebuilt_sessions'] == 1
        assert conn.execute('SELECT n_source_bars, n_expected_bars FROM market_bars_15min').fetchone() == (1,3)
        from utils.bars.quality import BarDataQualityWarning
        with pytest.warns(BarDataQualityWarning):
            assert len(BarSource(conn).read(['000001.XSHG'], '15min', '2026-01-06', '2026-01-06', 'ETH')) == 1


@pytest.mark.parametrize('flag,money,complete,total', [
    (None, [1., 2., 3.], False, 6.),
    (pd.NA, [1., 2., 3.], False, 6.),
    ('absent', [1., 2., 3.], True, 6.),
    (True, [1., None, 3.], True, None),
    (True, [1., float('nan'), 3.], True, None),
    (True, [None, np.nan, None], True, None),
    (True, [0., 0., 0.], True, 0.),
])
def test_bucket_completeness_and_turnover(tmp_path, _bar_build_templates, flag, money, complete, total):
    template, bars, meta, _ = _bar_build_templates('XSHG', 'segment_anchored')
    db = shutil.copy2(template, tmp_path / 'bucket.duckdb')

    class InputBars(BarSource):
        def read_catalog_bars(self, *args, **kwargs):
            frame = bars.iloc[:3].copy().assign(volume=200., money=money)
            if not isinstance(flag, str):
                frame['is_complete'] = pd.array([True, flag, True], dtype='boolean')
            return frame

    with duckdb.connect(str(db), config={'threads': 1}) as conn:
        build_bars(conn, source='5min', targets=['15min'], instruments=meta.instrument_id.tolist(),
                   start='2026-01-06', end='2026-01-06', bucket_strategy='segment_anchored',
                   reader=InputBars(conn))
        assert conn.execute('SELECT volume, money, is_complete FROM market_bars_15min').fetchall() == [
            (600., total, complete)]


@pytest.mark.parametrize(
    ('volumes', 'moneys', 'expected_vol', 'expected_money', 'expected_complete'),
    [
        # C4 (NERE-3613 #16): non-finite or NULL volume must propagate NULL and mark incomplete
        ([10.0, float('nan')], [20.0, float('nan')], None, None, False),
        ([10.0, None], [20.0, 30.0], None, 50.0, False),
        ([None, None], [20.0, 30.0], None, 50.0, False),
        ([10.0, float('inf')], [20.0, 30.0], None, 50.0, False),
        ([10.0, float('-inf')], [20.0, 30.0], None, 50.0, False),
        # Normal all-finite volumes remain unchanged
        ([10.0, 20.0], [20.0, 40.0], 30.0, 60.0, True),
        ([0.0, 0.0], [0.0, 0.0], 0.0, 0.0, True),
        ([10, 20], [20.0, 40.0], 30.0, 60.0, True),
    ],
    ids=[
        'c4_nan_volume_and_money',
        'c4_null_volume_finite_money',
        'c4_all_null_volume',
        'c4_pos_inf_volume',
        'c4_neg_inf_volume',
        'finite_float_volume',
        'finite_zero_volume',
        'finite_int_volume',
    ],
)
def test_aggregate_propagates_nonfinite_volume(
    volumes, moneys, expected_vol, expected_money, expected_complete,
):
    times = pd.to_datetime(['2026-01-06 01:30:00Z', '2026-01-06 01:35:00Z'])
    raw = pd.DataFrame({
        'timestamp_utc': times,
        'open': [100.0, 102.0],
        'high': [103.0, 105.0],
        'low': [99.0, 101.0],
        'close': [102.0, 104.0],
        'volume': volumes,
        'money': moneys,
        'factor': [1.0, 1.0],
        'is_complete': [True, True],
    })
    mapping = pd.DataFrame({
        'source_start': times,
        'target_start': [times[0], times[0]],
        'n_expected_bars': [2, 2],
    })
    with duckdb.connect() as conn:
        result = _aggregate(conn, raw, mapping, '000001.XSHG', '10min', 'b1', 1)
    assert len(result) == 1
    row = result.iloc[0]
    if expected_vol is None:
        assert pd.isna(row['volume'])
    else:
        assert row['volume'] == pytest.approx(expected_vol)
    if expected_money is None:
        assert pd.isna(row['money'])
    else:
        assert row['money'] == pytest.approx(expected_money)
    assert bool(row['is_complete']) is expected_complete


@pytest.mark.parametrize('scale', [0.01, 3.7, 100.0])
def test_aggregate_i7_adjustment_scale_invariance(scale):
    # I7 (NERE-3613): (P' = k * P, V' = V / k, money' = money) preserves OHLC/k, volume*k, money, and completeness.
    times = pd.to_datetime(['2026-01-06 01:30:00Z', '2026-01-06 01:35:00Z'])
    mapping = pd.DataFrame({
        'source_start': times,
        'target_start': [times[0], times[0]],
        'n_expected_bars': [2, 2],
    })
    base_raw = pd.DataFrame({
        'timestamp_utc': times,
        'open': [100.0, 102.0],
        'high': [103.0, 106.0],
        'low': [98.0, 101.0],
        'close': [102.0, 105.0],
        'volume': [10.0, 25.0],
        'money': [1010.0, 2575.0],
        'factor': [1.0, 1.0],
        'is_complete': [True, True],
    })
    scaled_raw = base_raw.assign(
        open=base_raw['open'] * scale,
        high=base_raw['high'] * scale,
        low=base_raw['low'] * scale,
        close=base_raw['close'] * scale,
        volume=base_raw['volume'] / scale,
    )
    bad_scaled_raw = scaled_raw.assign(volume=[10.0 / scale, float('nan')])

    with duckdb.connect() as conn:
        base_out = _aggregate(conn, base_raw, mapping, '000001.XSHG', '10min', 'b1', 1).iloc[0]
        scaled_out = _aggregate(conn, scaled_raw, mapping, '000001.XSHG', '10min', 'b1', 1).iloc[0]
        bad_out = _aggregate(conn, bad_scaled_raw, mapping, '000001.XSHG', '10min', 'b1', 1).iloc[0]

    for col in ('open', 'high', 'low', 'close'):
        assert scaled_out[col] / scale == pytest.approx(base_out[col], rel=1e-12)
    assert scaled_out['volume'] * scale == pytest.approx(base_out['volume'], rel=1e-12)
    assert scaled_out['money'] == pytest.approx(base_out['money'], rel=1e-12)
    assert bool(scaled_out['is_complete']) is True
    assert pd.isna(bad_out['volume']) and bool(bad_out['is_complete']) is False


@pytest.mark.parametrize(
    ('raw_volumes', 'expect_valid_bucket', 'expected_status', 'expected_actual', 'expected_incomplete'),
    [
        # Gate 1 R1 P1 (NERE-3613): missing/non-finite volume in one bucket leaves a grid gap
        # while persisting valid buckets under the NOT NULL volume table contract.
        ([2., None, 2., 2., 2., 2.], True, 'partial', 1, 15),
        ([2., float('nan'), 2., 2., 2., 2.], True, 'partial', 1, 15),
        ([2., float('inf'), 2., 2., 2., 2.], True, 'partial', 1, 15),
        ([2., None, 2.], False, 'missing_session', 0, 0),
    ],
    ids=[
        'r1_null_volume_keeps_valid_bucket',
        'r1_nan_volume_keeps_valid_bucket',
        'r1_inf_volume_keeps_valid_bucket',
        'r1_all_corrupt_records_missing_session',
    ],
)
def test_build_bars_keeps_valid_bucket_when_raw_volume_is_missing(
    raw_volumes, expect_valid_bucket, expected_status, expected_actual, expected_incomplete,
):
    from utils.bars.quality import BarDataQualityWarning

    day = '2026-01-06'
    bars, meta, _ = sample(days=(day,))
    incoming = bars.iloc[:len(raw_volumes)].assign(volume=raw_volumes)

    class RawReader(BarSource):
        def read_catalog_bars(self, *args, **kwargs):
            return incoming.copy()

    with duckdb.connect(config={'threads': 1}) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, bars, meta)
        built = build_bars(conn, source='5min', targets=['15min'],
                           instruments=meta.instrument_id.tolist(), start=day, end=day,
                           reader=RawReader(conn))
        assert built['rebuilt_sessions'] == 1
        complete = conn.execute('SELECT timestamp_utc, volume FROM market_bars_15min '
                                'WHERE is_complete').fetchall()
        expected_rows = [(bars.timestamp_utc.iloc[3], 6.0)] if expect_valid_bucket else []
        assert complete == expected_rows
        assert conn.execute('SELECT count(*) FROM market_bars_15min').fetchone()[0] == len(expected_rows)
        quality_summary = conn.execute(
            "SELECT n_expected_bars, n_actual_bars, status, incomplete_buckets "
            "FROM bar_quality WHERE frequency='15min' AND session_id=?", [day],
        ).fetchone()
        assert quality_summary == (16, expected_actual, expected_status, expected_incomplete)
        if expect_valid_bucket:
            with pytest.warns(BarDataQualityWarning):
                read_back = BarSource(conn).read(meta.instrument_id.tolist(), '15min', day, day, 'ETH')
            assert len(read_back) == 1 and read_back.volume.iloc[0] == pytest.approx(6.0)


@pytest.mark.parametrize(
    ('corrupt_value', 'expected_vol_diff'),
    [
        (None, None),
        (float('nan'), None),
        (float('inf'), None),
        (2.0, 6.0),
    ],
    ids=['null_volume', 'nan_volume', 'inf_volume', 'finite_control'],
)
def test_build_bars_check_only_does_not_mask_nonfinite_volume(corrupt_value, expected_vol_diff):
    day = '2026-01-06'
    bars, meta, _ = sample(days=(day,))
    incoming = bars.iloc[:6].assign(volume=[2., corrupt_value, 2., 2., 2., 2.])
    native_15m = pd.DataFrame(dict(
        instrument_id=['000001.XSHG'], timestamp_utc=[bars.timestamp_utc.iloc[3]], frequency=['15min'],
        open=[103.], high=[107.], low=[102.], close=[106.], volume=[6.], money=[60.], factor=[1.],
        source=['synthetic'], data_version=['v1'],
    ))

    class RawReader(BarSource):
        def read_catalog_bars(self, entry, *args, **kwargs):
            if entry.frequency == '5min':
                return incoming.copy()
            return super().read_catalog_bars(entry, *args, **kwargs)

    with duckdb.connect(config={'threads': 1}) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, bars, meta)
        import_market_bars(conn, native_15m, meta)
        report = build_bars(conn, source='5min', targets=['15min'],
                            instruments=['000001.XSHG'], start=day, end=day,
                            check_only=True, reader=RawReader(conn))
        actual_diff = report['comparisons'][0]['volume_difference']
        if expected_vol_diff is None:
            assert actual_diff is None
        else:
            assert actual_diff == pytest.approx(expected_vol_diff)
