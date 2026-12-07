"""Offline source parsing and S7 Harness/Slot contract checks for public markets."""
from contextlib import redirect_stderr, redirect_stdout
from functools import cache
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import duckdb
import pandas as pd
import pandas_market_calendars as pmc
import pytest

from data_pipeline.extractors.public_markets import akshare_indices, binance, french
from data_pipeline.extractors.public_markets import common as public_common
from data_pipeline.extractors.public_markets.common import (
    ROOT, PublicMarket, Snapshot, canonical, daily_opens, instrument, sha256,
)
from tools.agent_harness.cli import main as cli_main
from utils import session_calendar
from utils.market_db.research import open_research_slot
from utils.slots.schema import load_slot_config
from utils.time_axis import Frequency

FIXTURES = Path(__file__).parent / 'fixtures/public_markets'
_TEMPLATE_DBS: dict[str, Path] = {}


@pytest.fixture(scope='module', autouse=True)
def _fast_public_market_harness():
    get_cal, build_sched = pmc.get_calendar, session_calendar._schedule
    names = {'XSHG', 'XNYS'}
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

    real_run = subprocess.run

    def inprocess_cli_run(cmd, *, cwd=None, capture_output=False, text=False, check=False, **kwargs):
        if list(cmd[:3]) != [sys.executable, '-m', 'tools.agent_harness.cli']:
            return real_run(cmd, cwd=cwd, capture_output=capture_output, text=text, check=check, **kwargs)
        stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
        old_cwd = os.getcwd()
        rc = 0
        try:
            if cwd is not None:
                os.chdir(cwd)
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                try:
                    rc = int(cli_main(list(cmd[3:])))
                except SystemExit as exc:
                    rc = int(exc.code) if isinstance(exc.code, int) else (1 if exc.code else 0)
        finally:
            os.chdir(old_cwd)
        out, err = stdout_buf.getvalue(), stderr_buf.getvalue()
        if not text:
            out, err = out.encode('utf-8'), err.encode('utf-8')
        proc = subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, output=out, stderr=err)
        return proc

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(pmc, 'get_calendar', fresh_cal)
        monkeypatch.setattr(session_calendar, '_schedule', fresh_sched)
        monkeypatch.setattr(public_common.subprocess, 'run', inprocess_cli_run)
        yield real_run


@pytest.fixture(scope='module')
def _initialized_db_templates(tmp_path_factory, _fast_public_market_harness):
    real_run = _fast_public_market_harness
    root = tmp_path_factory.mktemp('public_market_templates')
    templates: dict[str, Path] = {}

    def get_template(db_id: str) -> Path:
        if db_id not in templates:
            ws = root / db_id
            ws.mkdir(parents=True, exist_ok=True)
            db_path = ws / 'template.duckdb'
            if db_id == akshare_indices.DB_ID:
                # Keep one real subprocess init as CLI entry smoke.
                with pytest.MonkeyPatch.context() as mp:
                    mp.setattr(public_common.subprocess, 'run', real_run)
                    PublicMarket(db_id, ws, db_path, Snapshot(ws), 'frozen-fixture').initialize()
            else:
                PublicMarket(db_id, ws, db_path, Snapshot(ws), 'frozen-fixture').initialize()
            templates[db_id] = db_path
        return templates[db_id]

    _TEMPLATE_DBS.clear()
    try:
        yield get_template
    finally:
        _TEMPLATE_DBS.clear()


@pytest.fixture(scope='module')
def _frozen_original_snapshot(tmp_path_factory, _fast_public_market_harness, _initialized_db_templates):
    ws = tmp_path_factory.mktemp('frozen_original_sample')
    db_id = akshare_indices.DB_ID
    symbol = '000300.XSHG'
    first = daily_opens('XSHG', '2024-11-01', '2024-11-04').iloc[0]
    meta = instrument(symbol, 'index', 'Asia/Shanghai', 'XSHG')
    frame = bars(symbol, first).assign(data_version='frozen-A')
    _TEMPLATE_DBS[db_id] = _initialized_db_templates(db_id)
    market = new_market(ws, db_id, version='frozen-A')
    paths = market.prepare('valid', [frame], [meta])
    market.report['instruments'][symbol] = dict(rows=len(frame), missing_bars=0)
    market.import_bars(paths, [symbol], len(frame), '1d')
    legacy_view = f'public_bars_1d_{hashlib.sha256(b"frozen-A").hexdigest()}'
    with duckdb.connect(str(market.db)) as connection:
        connection.execute(f'CREATE VIEW {legacy_view} AS SELECT * FROM market_bars_1d')
    market.finish()
    with duckdb.connect(str(market.db), read_only=True) as connection:
        assert connection.execute('SELECT view_name FROM duckdb_views() WHERE view_name = ?',
                                  [legacy_view]).fetchall() == []
    return market, load_slot_config(market.workspace / 'slots' / f'{db_id}_1d.json')


def zip_fixture(tmp_path, name):
    path = tmp_path / f'{name}.zip'
    with ZipFile(path, 'w') as archive:
        archive.write(FIXTURES / f'{name}.csv', f'{name}.csv')
    return path


def test_french_daily_sections_and_sentinels(tmp_path):
    value, equal = french.read_daily_returns(zip_fixture(tmp_path, 'french_daily'))
    assert list(value) == list(equal) == ['Agric', 'Food']
    assert value.Food.isna().tolist() == [True, False, True]
    assert equal.Agric.isna().tolist() == [False, True, False]
    index = french.close_index(value.Agric)
    assert index.index.strftime('%Y-%m-%d').tolist() == ['1963-07-01', '1963-07-03']
    assert index.tolist() == pytest.approx([1.1, 1.122])


def test_binance_timestamp_units_and_checksum_failure(tmp_path):
    path = zip_fixture(tmp_path, 'binance_klines')
    checksum = tmp_path / f'{path.name}.CHECKSUM'
    checksum.write_text(f'{sha256(path)}  {path.name}\n')
    binance.verify_checksum(path, checksum, path.name)
    parsed = binance.read_month(path, pd.Period('2025-01', 'M'), 'min')
    assert parsed.timestamp_utc.tolist() == [pd.Timestamp(f'2025-01-01 00:0{minute}Z') for minute in range(2)]
    assert list(parsed.close) == [100, 102]
    assert list(parsed.volume) == [1.5, 1.1]
    checksum.write_text(f'{"0" * 64}  {path.name}\n')
    with pytest.raises(ValueError, match='checksum failed'):
        binance.verify_checksum(path, checksum, path.name)


def test_frozen_snapshot_resume_rejects_mutated_input(tmp_path):
    snapshot = Snapshot(tmp_path)
    source = 'source description'
    original = snapshot.capture('raw.txt', source, lambda path: path.write_text('frozen data'))
    resumed = Snapshot(tmp_path)
    assert resumed.capture('raw.txt', source, lambda _: pytest.fail('fetched again')) == original
    original.write_text('changed')
    with pytest.raises(ValueError, match='Frozen snapshot changed'):
        resumed.capture('raw.txt', source, lambda _: pytest.fail('overwrote original'))


def test_akshare_field_mapping():
    broad = akshare_indices.read_index(FIXTURES / 'akshare_broad.csv', '000300.XSHG')
    industry = akshare_indices.read_index(FIXTURES / 'akshare_shenwan.csv', '801010.SW')
    pd.testing.assert_frame_equal(broad, industry, check_dtype=False)
    assert industry.loc['2024-11-01'].to_dict() == dict(open=100, high=108, low=99, close=105, volume=200)
    with pytest.raises(ValueError, match='disagrees'):
        akshare_indices.read_index(FIXTURES / 'akshare_shenwan.csv', '801030.SW')


def bars(symbol, timestamp, frequency='1d', *, version='frozen-fixture'):
    prices = pd.DataFrame(dict(timestamp_utc=[pd.Timestamp(timestamp)], open=[100.], high=[102.],
                               low=[99.], close=[101.], volume=[4.]))
    return canonical(prices, symbol, frequency, 'fixture', version)


def new_market(tmp_path, db_id, version='frozen-fixture'):
    db_path = tmp_path / 'test.duckdb'
    if not db_path.exists() and db_id in _TEMPLATE_DBS:
        tmp_path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_TEMPLATE_DBS[db_id], db_path)
    snapshot = Snapshot(tmp_path)
    market = PublicMarket(db_id, tmp_path, db_path, snapshot, version)
    market.initialize()
    return market


@pytest.mark.parametrize('case', ['cross_market', 'missing_point', 'off_grid', 'bad_suffix'])
def test_public_market_harness_rejects_invalid_bars(tmp_path, monkeypatch, case, _initialized_db_templates):
    _TEMPLATE_DBS[akshare_indices.DB_ID] = _initialized_db_templates(akshare_indices.DB_ID)
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    market = new_market(tmp_path, akshare_indices.DB_ID)
    symbol, ts, freq = '000300.XSHG', '2024-11-01T01:30:00Z', '1d'
    meta = instrument(symbol, 'index', 'Asia/Shanghai', 'XSHG')
    error = 'point_value'
    if case == 'cross_market':
        symbol, ts, freq = 'BTCUSDT.BINANCE', '2024-11-01T00:00:00Z', '1min'
        meta = instrument(symbol, 'crypto', 'UTC', binance.CALENDAR_ID, binance.SESSIONS)
        error = 'instrument_id|exchange|asset_class'
    if case == 'missing_point':
        del meta['point_value']
    if case == 'off_grid':
        ts, error = '2024-11-01T01:31:00Z', 'off the Bar schedule grid'
    if case == 'bad_suffix':
        symbol, error = '000300.BINANCE', 'instrument_id|exchange'
        meta['instrument_id'] = symbol
    paths = market.prepare('negative', [bars(symbol, ts, freq)], [meta])
    with pytest.raises(ValueError, match=error):
        market.import_bars(paths, [symbol], 1, freq)
    assert market.report['rejected_bars'] == 1


@pytest.mark.parametrize('db_id,symbol,asset,cal,zone', [
    (french.DB_ID, 'AGRIC_VW.KFDL', 'portfolio', 'XNYS', 'America/New_York'),
    (akshare_indices.DB_ID, '000300.XSHG', 'index', 'XSHG', 'Asia/Shanghai'),
    (binance.DB_ID, 'BTCUSDT.BINANCE', 'crypto', binance.CALENDAR_ID, 'UTC'),
])
def test_public_market_init_import_bind_and_check_hash(
    tmp_path, monkeypatch, db_id, symbol, asset, cal, zone, _initialized_db_templates,
):
    _TEMPLATE_DBS[db_id] = _initialized_db_templates(db_id)
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    market = new_market(tmp_path, db_id)
    day = '2024-11-01'
    is_crypto = db_id == binance.DB_ID
    meta = instrument(symbol, asset, zone, cal, binance.SESSIONS if is_crypto else None)
    ts = f'{day}T00:00:00Z' if is_crypto else daily_opens(cal, day, day).iloc[0]
    freq = '1min' if is_crypto else '1d'
    frame = bars(symbol, ts, freq)
    if is_crypto:
        # Two full UTC days, followed by a day with just the opening minute.
        times = pd.date_range(ts, periods=2881, freq='min')
        frame = frame.iloc[[0] * len(times)].assign(timestamp_utc=times)
    paths = market.prepare('valid', [frame], [meta])
    market.report['instruments'][symbol] = dict(rows=len(frame), missing_bars=1439 if is_crypto else 0)
    market.import_bars(paths, [symbol], len(frame), freq)
    market.import_bars(paths, [symbol], len(frame), freq)
    if is_crypto:
        args = ('build-bars', '--db', market.db, '--source', '1min', '--targets', '1d',
                '--instruments', symbol, '--start', day, '--end')
        market.harness(*args, day, '--dry-run')
        market.harness(*args, day)
        market.finish()
        published = load_slot_config(tmp_path / 'slots' / f'{db_id}_1d.json')
        monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {db_id: str(market.db)}}))
        market.harness(*args, '2024-11-03', '--check-only')
        with open_research_slot(db_id, published, tmp_path) as (slot, _):
            assert slot.bar_feed.load(instruments=[symbol]).close.tolist() == [101.]
        market.harness(*args, '2024-11-03')
        with open_research_slot(db_id, published, tmp_path) as (slot, _):
            with pytest.raises(duckdb.CatalogException, match=published.bar_feed.options['table']):
                slot.bar_feed.load(instruments=[symbol])
        with duckdb.connect(str(market.db), read_only=True) as connection:
            complete = connection.execute('SELECT is_complete FROM market_bars_1d ORDER BY timestamp_utc').fetchall()
        assert complete == [(True,), (True,), (False,)]
    market.finish()
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {db_id: str(market.db)}}))
    for config_path in sorted((tmp_path / 'slots').glob('*.json')):
        config = load_slot_config(config_path)
        with open_research_slot(db_id, config, tmp_path) as (slot, _):
            assert slot.market_db_profile.profile_hash == market.profile.profile_hash
            loaded = slot.bar_feed.load(instruments=[symbol])
            assert loaded.close.eq(101.).all()
            if config.bar_feed.options['frequency'] == '1d':
                expected_days = [pd.Timestamp(ts)]
                if is_crypto:
                    expected_days.append(pd.Timestamp('2024-11-02T00:00:00Z'))
                    execution = slot.bar_feed.read_execution_bars(
                        [symbol], Frequency.parse('1d'), start_utc=pd.Timestamp(ts),
                        end_utc=pd.Timestamp('2024-11-03T00:00:00Z'),
                    )
                    assert execution.close.tolist() == [101., 101.]
                assert loaded.timestamp_utc.tolist() == expected_days
            else:
                assert len(loaded) == 2881
    other_id = akshare_indices.DB_ID if is_crypto else binance.DB_ID
    other = ROOT / 'config/market_slots' / other_id / f'{other_id}_1d.yaml'
    with pytest.raises(ValueError, match='market_domain'):
        with open_research_slot(db_id, load_slot_config(other), other.parent):
            pytest.fail('opened wrong Slot')


@pytest.mark.parametrize('full_version', ['frozen-A', 'frozen-B'], ids=['same-source', 'different-source'])
def test_frozen_slot_refuses_different_database_snapshot(
    tmp_path, monkeypatch, full_version, _frozen_original_snapshot,
):
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    db_id = akshare_indices.DB_ID
    symbol = '000300.XSHG'
    first, second = daily_opens('XSHG', '2024-11-01', '2024-11-04')
    meta = instrument(symbol, 'index', 'Asia/Shanghai', 'XSHG')
    first_bar = bars(symbol, first)
    second_bar = bars(symbol, second)
    second_bar[['open', 'high', 'low', 'close']] *= 2
    full_bars = pd.concat([first_bar, second_bar], ignore_index=True)

    market = new_market(tmp_path / 'full', db_id, version=full_version)
    frame = full_bars.assign(data_version=full_version)
    paths = market.prepare('valid', [frame], [meta])
    market.report['instruments'][symbol] = dict(rows=len(frame), missing_bars=0)
    market.import_bars(paths, [symbol], len(frame), '1d')
    legacy_view = f'public_bars_1d_{hashlib.sha256(full_version.encode()).hexdigest()}'
    with duckdb.connect(str(market.db)) as connection:
        connection.execute(f'CREATE VIEW {legacy_view} AS SELECT * FROM market_bars_1d')
    market.finish()
    with duckdb.connect(str(market.db), read_only=True) as connection:
        assert connection.execute('SELECT view_name FROM duckdb_views() WHERE view_name = ?',
                                  [legacy_view]).fetchall() == []
    changed, changed_config = market, load_slot_config(market.workspace / 'slots' / f'{db_id}_1d.json')
    original, original_config = _frozen_original_snapshot
    assert original.profile.profile_hash == changed.profile.profile_hash
    assert original.report['database_snapshot_id'] != changed.report['database_snapshot_id']

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {db_id: str(original.db)}}))
    with open_research_slot(db_id, original_config, tmp_path) as (slot, _):
        loaded = slot.bar_feed.load(instruments=[symbol])
        assert loaded.close.tolist() == [101.]
        assert loaded.data_version.tolist() == ['frozen-A']

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {db_id: str(changed.db)}}))
    with open_research_slot(db_id, original_config, tmp_path) as (slot, _):
        with pytest.raises(duckdb.CatalogException, match=original_config.bar_feed.options['table']):
            slot.bar_feed.load(instruments=[symbol])
    with open_research_slot(db_id, changed_config, tmp_path) as (slot, _):
        loaded = slot.bar_feed.load(instruments=[symbol])
        assert loaded.close.tolist() == [101., 202.]
        assert loaded.data_version.tolist() == [full_version, full_version]

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {db_id: str(original.db)}}))
    with open_research_slot(db_id, changed_config, tmp_path) as (slot, _):
        with pytest.raises(duckdb.CatalogException, match=changed_config.bar_feed.options['table']):
            slot.bar_feed.load(instruments=[symbol])


def test_published_slot_stays_invalid_until_interrupted_import_is_published(
    tmp_path, monkeypatch, _initialized_db_templates,
):
    _TEMPLATE_DBS[akshare_indices.DB_ID] = _initialized_db_templates(akshare_indices.DB_ID)
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    db_id, version = akshare_indices.DB_ID, 'frozen-A'
    market = new_market(tmp_path, db_id, version)
    first, second = '000300.XSHG', '000905.XSHG'
    symbols = [first, second]
    timestamp = daily_opens('XSHG', '2024-11-01', '2024-11-01').iloc[0]
    paths = {}
    for symbol, price_scale in zip(symbols, (1, 2), strict=True):
        frame = bars(symbol, timestamp, version=version)
        frame[['open', 'high', 'low', 'close']] *= price_scale
        meta = instrument(symbol, 'index', 'Asia/Shanghai', 'XSHG')
        paths[symbol] = market.prepare(symbol, [frame], [meta])

    market.import_bars(paths[first], [first], 1, '1d')
    market.report['instruments'][first] = dict(rows=1, missing_bars=0)
    market.finish()
    config_path = market.workspace / 'slots' / f'{db_id}_1d.json'
    old_config = load_slot_config(config_path)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {db_id: str(market.db)}}))

    market.harness('import-bars', '--db', market.db, '--bars', paths[second][0],
                   '--metadata', paths[second][1], '--dry-run')
    market.import_bars(paths[first], [first], 1, '1d')  # The committed batch is skipped.
    with open_research_slot(db_id, old_config, tmp_path) as (slot, _):
        assert slot.bar_feed.load(instruments=symbols).close.tolist() == [101.]

    market.import_bars(paths[second], [second], 1, '1d')
    # Stop after the physical commit and reopen the database before publishing.
    resumed = new_market(tmp_path, db_id, version)
    with duckdb.connect(str(resumed.db), read_only=True) as connection:
        assert connection.execute('SELECT count(*) FROM market_bars_1d').fetchone() == (2,)
    with open_research_slot(db_id, old_config, tmp_path) as (slot, _):
        with pytest.raises(duckdb.CatalogException, match=old_config.bar_feed.options['table']):
            slot.bar_feed.load(instruments=symbols)

    for symbol in symbols:
        resumed.import_bars(paths[symbol], [symbol], 1, '1d')
        resumed.report['instruments'][symbol] = dict(rows=1, missing_bars=0)
    resumed.finish()
    new_config = load_slot_config(config_path)
    assert new_config.bar_feed.options['table'] != old_config.bar_feed.options['table']
    with open_research_slot(db_id, new_config, tmp_path) as (slot, _):
        loaded = slot.bar_feed.load(instruments=symbols)
        assert loaded.set_index('instrument_id').close.to_dict() == {first: 101., second: 202.}
        assert loaded.data_version.tolist() == [version, version]


def _fake_akshare(
    shenwan_codes: list[str], *, has_spot: bool, has_realtime: bool,
    calls: list[tuple[str, str]], version: str = '1.18.0', fail_on_fetch: bool = False,
    broad_sina: object = False, broad_legacy: object = True,
    broad_calls: list[tuple[str, str]] | None = None,
) -> SimpleNamespace:
    def make_broad_fetcher(endpoint: str):
        def fetch_broad(code: str) -> pd.DataFrame:
            if fail_on_fetch:
                raise AssertionError(f'unexpected {endpoint} call on cached snapshot')
            if broad_calls is not None:
                broad_calls.append((endpoint, code))
            return pd.DataFrame({
                'date': ['2024-11-01', '2024-11-04'],
                'open': [100.0, 105.0], 'high': [108.0, 110.0],
                'low': [99.0, 104.0], 'close': [105.0, 109.0], 'volume': [200.0, 150.0],
            })
        return fetch_broad

    def fetch_sw_hist(code: str, period: str = 'day') -> pd.DataFrame:
        if fail_on_fetch:
            raise AssertionError(f'unexpected Shenwan hist call for {code} ({period})')
        return pd.DataFrame({
            '代码': [code, code], '日期': ['2024-11-01', '2024-11-04'],
            '开盘': [100.0, 105.0], '最高': [108.0, 110.0],
            '最低': [99.0, 104.0], '收盘': [105.0, 109.0], '成交量': [200.0, 150.0],
        })

    attrs: dict[str, object] = {
        '__version__': version,
        'index_hist_sw': fetch_sw_hist,
    }
    if broad_sina is True:
        attrs['index_zh_daily_sina'] = make_broad_fetcher('index_zh_daily_sina')
    elif broad_sina is not False:
        attrs['index_zh_daily_sina'] = broad_sina
    if broad_legacy is True:
        attrs['stock_zh_index_daily'] = make_broad_fetcher('stock_zh_index_daily')
    elif broad_legacy is not False:
        attrs['stock_zh_index_daily'] = broad_legacy
    if has_spot:
        def index_spot_sw(symbol: str) -> pd.DataFrame:
            if fail_on_fetch:
                raise AssertionError('unexpected index_spot_sw call on cached snapshot')
            calls.append(('index_spot_sw', symbol))
            return pd.DataFrame({'指数代码': shenwan_codes})
        attrs['index_spot_sw'] = index_spot_sw
    if has_realtime:
        def index_realtime_sw(symbol: str) -> pd.DataFrame:
            if fail_on_fetch:
                raise AssertionError('unexpected index_realtime_sw call on cached snapshot')
            calls.append(('index_realtime_sw', symbol))
            return pd.DataFrame({'指数代码': shenwan_codes})
        attrs['index_realtime_sw'] = index_realtime_sw
    return SimpleNamespace(**attrs)


@pytest.fixture(scope='module')
def xshg_window_opens():
    return daily_opens('XSHG', '2024-10-28', '2024-11-08')


@pytest.fixture(scope='module')
def xnys_window_opens():
    return daily_opens('XNYS', '2024-10-28', '2024-11-08')


@pytest.mark.parametrize('has_spot,has_realtime,expected_endpoint', [
    (True, False, 'index_spot_sw'),
    (True, True, 'index_spot_sw'),
    (False, True, 'index_realtime_sw'),
    (False, False, None),
], ids=['spot-only', 'prefer-spot', 'realtime-fallback', 'both-missing'])
def test_akshare_shenwan_endpoint_compatibility(
    tmp_path, monkeypatch, xshg_window_opens, has_spot, has_realtime, expected_endpoint,
):
    slot = load_slot_config(ROOT / 'config/market_slots' / akshare_indices.DB_ID / f'{akshare_indices.DB_ID}_1d.yaml')
    shenwan = sorted(key.split('.')[0] for key in slot.universe.options['instruments'] if key.endswith('.SW'))
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(akshare_indices.time, 'sleep', lambda _: None)
    monkeypatch.setattr(akshare_indices, 'daily_opens', lambda *_args, **_kw: xshg_window_opens)
    monkeypatch.setitem(sys.modules, 'akshare', _fake_akshare(
        shenwan, has_spot=has_spot, has_realtime=has_realtime, calls=calls,
    ))
    if expected_endpoint is None:
        with pytest.raises(RuntimeError, match='index_spot_sw.*index_realtime_sw'):
            akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
        return
    akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
    assert calls == [(expected_endpoint, '一级行业')]
    manifest = json.loads((tmp_path / 'raw/sha256.json').read_text())
    assert manifest['shenwan-level1.csv']['source'] == f'akshare=1.18.0:{expected_endpoint}(一级行业)'
    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['status'] == 'prepared'
    assert report['instrument_count'] == 37


def test_akshare_offline_snapshot_reuses_legacy_realtime_source(tmp_path, monkeypatch, xshg_window_opens):
    slot = load_slot_config(ROOT / 'config/market_slots' / akshare_indices.DB_ID / f'{akshare_indices.DB_ID}_1d.yaml')
    shenwan = sorted(key.split('.')[0] for key in slot.universe.options['instruments'] if key.endswith('.SW'))
    monkeypatch.setattr(akshare_indices.time, 'sleep', lambda _: None)
    monkeypatch.setattr(akshare_indices, 'daily_opens', lambda *_args, **_kw: xshg_window_opens)
    calls: list[tuple[str, str]] = []
    monkeypatch.setitem(sys.modules, 'akshare', _fake_akshare(
        shenwan, has_spot=False, has_realtime=True, calls=calls, version='1.14.0',
    ))
    akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
    assert calls == [('index_realtime_sw', '一级行业')]

    (tmp_path / 'import_report.json').unlink()
    shutil.rmtree(tmp_path / 'normalized')
    monkeypatch.setitem(sys.modules, 'akshare', _fake_akshare(
        shenwan, has_spot=True, has_realtime=False, calls=[], version='1.18.0', fail_on_fetch=True,
    ))
    akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['status'] == 'prepared'
    assert report['instrument_count'] == 37

    (tmp_path / 'raw/shenwan-level1.csv').write_text('corrupted\n')
    with pytest.raises(ValueError, match='Frozen snapshot changed or is missing: shenwan-level1.csv'):
        akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)


@pytest.mark.parametrize('broad_sina,broad_legacy,version,expected_endpoint', [
    (True, False, '1.20.0', 'index_zh_daily_sina'),
    (True, True, '1.20.0', 'index_zh_daily_sina'),
    (False, True, '1.18.0', 'stock_zh_index_daily'),
    (False, False, '1.20.0', None),
    (None, 'not-callable', '1.20.0', None),
], ids=['sina-only', 'prefer-sina', 'legacy-fallback', 'both-missing', 'non-callable'])
def test_akshare_broad_endpoint_compatibility(
    tmp_path, monkeypatch, xshg_window_opens, broad_sina, broad_legacy, version, expected_endpoint,
):
    slot = load_slot_config(ROOT / 'config/market_slots' / akshare_indices.DB_ID / f'{akshare_indices.DB_ID}_1d.yaml')
    shenwan = sorted(key.split('.')[0] for key in slot.universe.options['instruments'] if key.endswith('.SW'))
    calls: list[tuple[str, str]] = []
    broad_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(akshare_indices.time, 'sleep', lambda _: None)
    monkeypatch.setattr(akshare_indices, 'daily_opens', lambda *_args, **_kw: xshg_window_opens)
    monkeypatch.setitem(sys.modules, 'akshare', _fake_akshare(
        shenwan, has_spot=True, has_realtime=False, calls=calls, version=version,
        broad_sina=broad_sina, broad_legacy=broad_legacy, broad_calls=broad_calls,
    ))
    if expected_endpoint is None:
        with pytest.raises(RuntimeError, match=r'index_zh_daily_sina.*stock_zh_index_daily.*pip install -U "akshare>=1\.14,<2"'):
            akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
        return
    akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
    expected_codes = [code for code, _ in akshare_indices.BROAD.values()]
    assert broad_calls == [(expected_endpoint, code) for code in expected_codes]
    manifest = json.loads((tmp_path / 'raw/sha256.json').read_text())
    for code in expected_codes:
        assert manifest[f'{code}.csv']['source'] == f'akshare={version}:{expected_endpoint}({code})'
    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['status'] == 'prepared'
    assert report['instrument_count'] == 37


def test_akshare_offline_snapshot_reuses_legacy_broad_source(tmp_path, monkeypatch, xshg_window_opens):
    slot = load_slot_config(ROOT / 'config/market_slots' / akshare_indices.DB_ID / f'{akshare_indices.DB_ID}_1d.yaml')
    shenwan = sorted(key.split('.')[0] for key in slot.universe.options['instruments'] if key.endswith('.SW'))
    monkeypatch.setattr(akshare_indices.time, 'sleep', lambda _: None)
    monkeypatch.setattr(akshare_indices, 'daily_opens', lambda *_args, **_kw: xshg_window_opens)
    calls: list[tuple[str, str]] = []
    broad_calls: list[tuple[str, str]] = []
    monkeypatch.setitem(sys.modules, 'akshare', _fake_akshare(
        shenwan, has_spot=True, has_realtime=False, calls=calls, version='1.18.0',
        broad_sina=False, broad_legacy=True, broad_calls=broad_calls,
    ))
    akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
    assert broad_calls == [('stock_zh_index_daily', code) for code, _ in akshare_indices.BROAD.values()]

    (tmp_path / 'import_report.json').unlink()
    shutil.rmtree(tmp_path / 'normalized')
    monkeypatch.setitem(sys.modules, 'akshare', _fake_akshare(
        shenwan, has_spot=True, has_realtime=False, calls=[], version='1.20.0', fail_on_fetch=True,
        broad_sina=True, broad_legacy=False, broad_calls=[],
    ))
    akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)
    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['status'] == 'prepared'
    assert report['instrument_count'] == 37

    (tmp_path / 'raw/sh000001.csv').write_text('corrupted\n')
    with pytest.raises(ValueError, match='Frozen snapshot changed or is missing: sh000001.csv'):
        akshare_indices.run(tmp_path, tmp_path / 'akshare.duckdb', prepare_only=True)


def _mock_french_zips(tmp_path, monkeypatch):
    ind_cols = [f'I{i:02d}' for i in range(1, 50)]
    ind_header = ',' + ','.join(ind_cols)
    ind_row1 = '20241101,' + ','.join(['0.50'] * 49)
    ind_row2 = '20241104,' + ','.join(['0.25'] * 49)
    ind_csv = '\n'.join([
        '  Average Value Weighted Returns -- Daily', ind_header, ind_row1, ind_row2, '',
        '  Average Equal Weighted Returns -- Daily', ind_header, ind_row1, ind_row2, '',
    ])
    ff3_csv = '\n'.join([
        ',Mkt-RF,SMB,HML,RF',
        '20241101,0.40,0.10,-0.05,0.01',
        '20241104,0.20,-0.10,0.05,0.01',
        '',
    ])
    zips = {}
    for archive_name, csv_text in ((french.INDUSTRY, ind_csv), (french.FACTORS, ff3_csv)):
        zip_path = tmp_path / f'src_{archive_name}'
        with ZipFile(zip_path, 'w') as archive:
            archive.writestr(archive_name.replace('_CSV.zip', '.csv'), csv_text)
        zips[french.BASE + archive_name] = zip_path
    monkeypatch.setattr(
        'data_pipeline.extractors.public_markets.common.download',
        lambda url, dest: dest.write_bytes(zips[url].read_bytes()),
    )


def test_french_run_prepare_only_logs_progress_to_stderr_only(tmp_path, monkeypatch, capsys, xnys_window_opens):
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    monkeypatch.setattr(french, 'daily_opens', lambda *_args, **_kw: xnys_window_opens)
    _mock_french_zips(tmp_path, monkeypatch)
    french.run(tmp_path, tmp_path / 'french.duckdb', prepare_only=True)
    captured = capsys.readouterr()
    assert captured.out == ''
    for stage in (
        'Downloading/reading ZIP snapshot',
        'Parsing 49-industry',
        'Parsing FF3',
        'Preparing Parquet frames',
        'prepare_only=True',
    ):
        assert stage in captured.err
    assert json.loads((tmp_path / 'import_report.json').read_text())['status'] == 'prepared'


# Full DuckDB E2E invokes 10 Harness CLI subprocesses (~20-25s), so mark slow for Tier 2/3.
@pytest.mark.slow
def test_french_run_logs_progress_to_stderr_only(tmp_path, monkeypatch, capsys, xnys_window_opens):
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    monkeypatch.setattr(french, 'daily_opens', lambda *_args, **_kw: xnys_window_opens)
    _mock_french_zips(tmp_path, monkeypatch)
    french.run(tmp_path, tmp_path / 'french.duckdb', prepare_only=False)
    captured = capsys.readouterr()
    assert captured.out == ''
    for stage in (
        'Downloading/reading ZIP snapshot',
        'Parsing 49-industry',
        'Parsing FF3',
        'Preparing Parquet frames',
        'Initializing and writing DuckDB',
        'Completed DuckDB build',
    ):
        assert stage in captured.err
    assert json.loads((tmp_path / 'import_report.json').read_text())['status'] == 'imported'


def test_public_market_arguments_compatibility_and_purity(tmp_path):
    db_path = tmp_path / 'market.duckdb'
    for db_id in (french.DB_ID, akshare_indices.DB_ID, binance.DB_ID):
        args = public_common.arguments(db_id, ['--work-dir', str(tmp_path), '--db', str(db_path), '--prepare-only'])
        assert args.work_dir == tmp_path.resolve()
        assert args.db == db_path.resolve()
        assert args.prepare_only is True

    default_binance = binance.parse_args(['--work-dir', str(tmp_path), '--db', str(db_path)])
    assert default_binance.symbols is None
    assert default_binance.start_month is None
    assert default_binance.end_month is None
    assert default_binance.prepare_only is False

    clipped_binance = binance.parse_args([
        '--work-dir', str(tmp_path), '--db', str(db_path),
        '--symbols', ' btcusdt , SOLUSDT , BTCUSDT ',
        '--start-month', '2025-01', '--end-month', '2025-02',
    ])
    assert clipped_binance.symbols == ('BTCUSDT', 'SOLUSDT')
    assert clipped_binance.start_month == '2025-01'
    assert clipped_binance.end_month == '2025-02'

    # C5: Keep common.py free of custom SSL wrappers and binance.py limited to the 3 new flags.
    common_source = Path(public_common.__file__).read_text(encoding='utf-8')
    assert 'truststore' not in common_source
    assert 'SSLAdapter' not in common_source
    assert '--use-system-ca' not in common_source
    with pytest.raises(SystemExit):
        binance.parse_args(['--work-dir', str(tmp_path), '--db', str(db_path), '--disk-budget-gb', '1'])


@pytest.mark.parametrize('start_month,end_month', [
    ('2025-13', None),
    ('2025-1', None),
    ('2025-01-01', None),
    ('abc', None),
    (None, '2025-13'),
    (None, '2025-1'),
    (None, '2025-01-01'),
    (None, 'abc'),
    ('2025-06', '2025-05'),
    ('2026-11', None),
    (None, '2024-10'),
], ids=[
    'start-month-13', 'start-month-1digit', 'start-month-day', 'start-month-alpha',
    'end-month-13', 'end-month-1digit', 'end-month-day', 'end-month-alpha',
    'reversed-range', 'start-after-default-last', 'end-before-default-start',
])
def test_binance_cli_and_run_reject_invalid_months(tmp_path, start_month, end_month):
    db_path = tmp_path / 'binance.duckdb'
    argv = ['--work-dir', str(tmp_path), '--db', str(db_path)]
    if start_month is not None:
        argv.extend(['--start-month', start_month])
    if end_month is not None:
        argv.extend(['--end-month', end_month])
    with pytest.raises(SystemExit):
        binance.parse_args(argv)
    with pytest.raises(ValueError):
        binance.run(tmp_path, db_path, start_month=start_month, end_month=end_month)


@pytest.mark.parametrize(
    'start_month,end_month',
    [
        ('2024-10', '2024-10'),
        ('2026-11', '2026-11'),
        ('2024-10', None),
        (None, '2026-11'),
        ('9999-12', '9999-12'),
        (None, '9999-12'),
    ],
    ids=[
        'both-before-start',
        'both-after-end',
        'start-before-default-end',
        'default-start-after-end',
        'extreme-year-both',
        'extreme-year-end-only',
    ],
)
def test_binance_rejects_outside_profile_before_capture(tmp_path, monkeypatch, capsys, start_month, end_month):
    db_path = tmp_path / 'binance.duckdb'

    def never_snapshot(*_args, **_kwargs):
        pytest.fail('out-of-profile clipping reached Snapshot creation')

    def never_disk_usage(*_args, **_kwargs):
        pytest.fail('out-of-profile clipping reached disk_usage check')

    monkeypatch.setattr(binance, 'Snapshot', never_snapshot)
    monkeypatch.setattr(binance.shutil, 'disk_usage', never_disk_usage)

    argv = ['--work-dir', str(tmp_path), '--db', str(db_path), '--symbols', 'BTCUSDT']
    if start_month is not None:
        argv.extend(['--start-month', start_month])
    if end_month is not None:
        argv.extend(['--end-month', end_month])

    with pytest.raises(SystemExit) as exc_info:
        binance.parse_args(argv)
    assert exc_info.value.code == 2
    assert '2024-11-01..2026-10-31' in capsys.readouterr().err

    with pytest.raises(ValueError, match=r'2024-11-01\.\.2026-10-31'):
        binance.run(tmp_path, db_path, symbols='BTCUSDT', start_month=start_month, end_month=end_month)
    with pytest.raises(ValueError, match=r'2024-11-01\.\.2026-10-31'):
        binance.run(tmp_path, db_path, start_month=start_month, end_month=end_month)


@pytest.mark.parametrize('raw_symbols', [
    '',
    'BTCUSDT,',
    ',BTCUSDT',
    'BTCUSDT,,ETHUSDT',
    'UNKNOWNUSDT',
    (),
], ids=['empty-str', 'trailing-comma', 'leading-comma', 'empty-middle', 'unknown-pair', 'empty-tuple'])
def test_binance_cli_and_run_reject_invalid_symbols(tmp_path, raw_symbols):
    db_path = tmp_path / 'binance.duckdb'
    if isinstance(raw_symbols, str):
        with pytest.raises(SystemExit):
            binance.parse_args(['--work-dir', str(tmp_path), '--db', str(db_path), '--symbols', raw_symbols])
    with pytest.raises(ValueError):
        binance.run(tmp_path, db_path, symbols=raw_symbols)


@pytest.mark.parametrize('raw_symbols,expected', [
    (' btcusdt , SOLUSDT , BTCUSDT ', ('BTCUSDT', 'SOLUSDT')),
    (('solusdt', 'BTCUSDT', 'SOLUSDT'), ('SOLUSDT', 'BTCUSDT')),
], ids=['cli-string', 'iterable-sequence'])
def test_binance_symbol_normalization_preserves_order(raw_symbols, expected):
    assert binance._parse_symbols(raw_symbols) == expected


def _build_binance_zip_bytes(pair: str, interval: str, month_str: str, *, full_first_day: bool) -> bytes:
    scale = 1.0 + binance.PAIRS.index(pair)
    day_start = pd.Timestamp(f'{month_str}-01T00:00:00Z')
    if interval == '1d':
        open_ms = int(day_start.timestamp() * 1000)
        close_ms = open_ms + 86_400_000 - 1
        vol = 1440.0 * scale if full_first_day else 2.0 * scale
        lines = [f'{open_ms},{100*scale},{105*scale},{98*scale},{102*scale},{vol},{close_ms},0,1,0,0,0']
    else:
        count = 1440 if full_first_day else 2
        lines = []
        for idx in range(count):
            open_ms = int(day_start.timestamp() * 1000) + idx * 60_000
            close_ms = open_ms + 59_999
            o = (100.0 if idx == 0 else 101.0) * scale
            h = (105.0 if idx == 1 else 102.0) * scale
            l = (98.0 if idx == 0 else 99.0) * scale
            c = (102.0 if idx == count - 1 else 101.0) * scale
            lines.append(f'{open_ms},{o},{h},{l},{c},{scale},{close_ms},0,1,0,0,0')
    buf = io.BytesIO()
    with ZipFile(buf, 'w') as archive:
        archive.writestr(f'{pair}-{interval}-{month_str}.csv', '\n'.join(lines) + '\n')
    return buf.getvalue()


def _mock_binance_downloads(monkeypatch, *, full_daily_month: str | None = None):
    requested: list[tuple[str, str, str]] = []
    cache: dict[tuple[str, str, str], bytes] = {}

    def fake_download(url: str, dest: Path) -> None:
        assert url.startswith(f'{binance.BASE}/')
        is_checksum = url.endswith('.CHECKSUM')
        clean_url = url.removesuffix('.CHECKSUM')
        _, pair, interval, filename = clean_url.rsplit('/', 3)
        month_str = filename.removeprefix(f'{pair}-{interval}-').removesuffix('.zip')
        key = (pair, interval, month_str)
        if key not in cache:
            cache[key] = _build_binance_zip_bytes(
                pair, interval, month_str, full_first_day=(month_str == full_daily_month),
            )
        payload = cache[key]
        if is_checksum:
            digest = hashlib.sha256(payload).hexdigest()
            dest.write_text(f'{digest}  {filename}\n', encoding='ascii')
        else:
            requested.append(key)
            dest.write_bytes(payload)

    monkeypatch.setattr(public_common, 'download', fake_download)
    monkeypatch.setattr(binance, 'download', fake_download)
    return requested


def test_binance_subset_clipping_prepare_and_reconcile_contract(
    tmp_path, monkeypatch, _initialized_db_templates,
):
    monkeypatch.setattr(binance.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    requested = _mock_binance_downloads(monkeypatch, full_daily_month='2025-02')
    binance.run(
        tmp_path, tmp_path / 'binance.duckdb', prepare_only=True,
        symbols=('SOLUSDT', 'BTCUSDT'), start_month='2025-01', end_month='2025-02',
    )

    assert requested == [
        ('SOLUSDT', '1m', '2025-01'),
        ('SOLUSDT', '1m', '2025-02'),
        ('BTCUSDT', '1m', '2025-01'),
        ('BTCUSDT', '1m', '2025-02'),
        ('SOLUSDT', '1d', '2025-02'),
        ('BTCUSDT', '1d', '2025-02'),
    ]
    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['status'] == 'prepared'
    assert report['official_daily_sample_month'] == '2025-02'
    assert report['subset_selection'] == {
        'symbols': ['SOLUSDT', 'BTCUSDT'],
        'start_month': '2025-01',
        'end_month': '2025-02',
    }
    for pair in ('SOLUSDT', 'BTCUSDT'):
        norm = pd.read_csv(tmp_path / 'normalized' / f'{pair}.csv')
        assert norm['timestamp_utc'].str.startswith('2025-01-').any()
        assert norm['timestamp_utc'].str.startswith('2025-02-').any()

    # Verify daily reconciliation against an initialized MarketDB with 2025-02 market_bars_1d (<2s fast path).
    db_path = tmp_path / 'reconcile.duckdb'
    shutil.copy2(_initialized_db_templates(binance.DB_ID), db_path)
    ts_feb = pd.Timestamp('2025-02-01T00:00:00Z')
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            'CREATE TABLE IF NOT EXISTS market_bars_1d ('
            'instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, '
            'open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, is_complete BOOLEAN)'
        )
        for pair in ('SOLUSDT', 'BTCUSDT'):
            scale = 1.0 + binance.PAIRS.index(pair)
            conn.execute(
                'INSERT INTO market_bars_1d VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                [f'{pair}.BINANCE', ts_feb.to_pydatetime(), 100 * scale, 105 * scale, 98 * scale, 102 * scale, 1440.0 * scale, True],
            )
    daily_month = pd.Period('2025-02', freq='M')
    for pair in ('SOLUSDT', 'BTCUSDT'):
        archive = tmp_path / 'raw' / f'{pair}-1d-2025-02.zip'
        rec = binance.reconcile_daily(db_path, f'{pair}.BINANCE', binance.read_month(archive, daily_month, 'D'))
        assert rec['matched_days'] == 1
        assert rec['different_days'] == []


# Full DuckDB E2E invokes 9 Harness CLI calls (~11-17s), so mark slow for Tier 2/3.
@pytest.mark.slow
def test_binance_subset_clipping_uniform_range_and_daily_reconciliation(
    tmp_path, monkeypatch, _initialized_db_templates,
):
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    monkeypatch.setattr(binance.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    requested = _mock_binance_downloads(monkeypatch, full_daily_month='2025-02')
    db_path = tmp_path / 'binance.duckdb'
    shutil.copy2(_initialized_db_templates(binance.DB_ID), db_path)

    # C3: SOLUSDT (member of PAIRS[2:]) must get the full clipped range, and daily reconciliation uses 2025-02.
    binance.run(
        tmp_path, db_path, prepare_only=False,
        symbols=('SOLUSDT', 'BTCUSDT'), start_month='2025-01', end_month='2025-02',
    )

    assert requested == [
        ('SOLUSDT', '1m', '2025-01'),
        ('SOLUSDT', '1m', '2025-02'),
        ('BTCUSDT', '1m', '2025-01'),
        ('BTCUSDT', '1m', '2025-02'),
        ('SOLUSDT', '1d', '2025-02'),
        ('BTCUSDT', '1d', '2025-02'),
    ]
    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['status'] == 'imported'
    assert report['official_daily_sample_month'] == '2025-02'
    assert report['subset_selection'] == {
        'symbols': ['SOLUSDT', 'BTCUSDT'],
        'start_month': '2025-01',
        'end_month': '2025-02',
    }
    assert set(report['instruments']) == {'SOLUSDT.BINANCE', 'BTCUSDT.BINANCE'}
    for sym in ('SOLUSDT.BINANCE', 'BTCUSDT.BINANCE'):
        assert report['instruments'][sym]['requested_first_date'] == '2025-01-01'
        assert report['instruments'][sym]['requested_last_date'] == '2025-02-28'
        assert report['derived'][sym]['matched_days'] == 1
        assert report['derived'][sym]['different_days'] == []
        assert report['derived'][sym]['rows'] == 2
        assert report['derived'][sym]['incomplete_rows'] == 1


@pytest.mark.parametrize('symbols,start_month,end_month,expected_pairs,expected_start,expected_end', [
    ('SOLUSDT', None, None, ('SOLUSDT',), '2024-11', '2026-10'),
    (None, '2026-09', None, binance.PAIRS, '2026-09', '2026-10'),
    (None, None, '2024-12', binance.PAIRS, '2024-11', '2024-12'),
    ('BTCUSDT', '2024-11', '2024-11', ('BTCUSDT',), '2024-11', '2024-11'),
    ('BTCUSDT', '2026-10', '2026-10', ('BTCUSDT',), '2026-10', '2026-10'),
], ids=['symbols-only', 'start-only', 'end-only', 'profile-start-boundary', 'profile-end-boundary'])
def test_binance_partial_clipping_defaults_and_eliminates_fork(
    tmp_path, monkeypatch, symbols, start_month, end_month, expected_pairs, expected_start, expected_end,
):
    monkeypatch.setattr(binance.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    requested = _mock_binance_downloads(monkeypatch)
    binance.run(
        tmp_path, tmp_path / 'binance.duckdb', prepare_only=True,
        symbols=symbols, start_month=start_month, end_month=end_month,
    )
    expected_months = [str(p) for p in pd.period_range(expected_start, expected_end, freq='M')]
    expected_1m = [(pair, '1m', m) for pair in expected_pairs for m in expected_months]
    expected_1d = [(pair, '1d', expected_end) for pair in expected_pairs]
    assert requested == expected_1m + expected_1d
    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['official_daily_sample_month'] == expected_end
    assert report['subset_selection'] == {
        'symbols': list(expected_pairs),
        'start_month': expected_start,
        'end_month': expected_end,
    }


def test_binance_default_unclipped_backward_compatibility(tmp_path, monkeypatch):
    monkeypatch.setattr(binance.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    requested = _mock_binance_downloads(monkeypatch)
    binance.run(tmp_path, tmp_path / 'binance.duckdb', prepare_only=True)

    full_months = [str(p) for p in pd.period_range(binance.START, binance.LAST_MONTH, freq='M')]
    expected_1m = [
        (pair, '1m', m)
        for pair in binance.PAIRS
        for m in (full_months if pair in binance.PAIRS[:2] else [binance.LAST_MONTH])
    ]
    expected_1d = [(pair, '1d', binance.LAST_MONTH) for pair in binance.PAIRS]
    assert requested == expected_1m + expected_1d

    report = json.loads((tmp_path / 'import_report.json').read_text())
    assert report['status'] == 'prepared'
    assert report['official_daily_sample_month'] == binance.LAST_MONTH
    assert 'subset_selection' not in report
    assert report['instruments']['BTCUSDT.BINANCE']['requested_first_date'] == '2024-11-01'
    assert report['instruments']['SOLUSDT.BINANCE']['requested_first_date'] == '2026-10-01'


@pytest.mark.parametrize('estimate_bytes,is_clipped,expected_reserve', [
    (0, True, 512 * 1024**2),
    (53_568_000, True, 512 * 1024**2),
    (256 * 1024**2, True, 512 * 1024**2),
    (4_000_000_000, True, 8_000_000_000),
    (4 * 1024**3, True, 8 * 1024**3),
    (10 * 1024**3, True, 15 * 1024**3),
    (53_568_000, False, 15 * 1024**3),
    (2_951_424_000, False, 15 * 1024**3),
], ids=[
    'clipped-zero-floor',
    'clipped-small-subset-floor',
    'clipped-floor-crossover',
    'clipped-4gb-2x-scale',
    'clipped-4gib-2x-scale',
    'clipped-cap-15gib',
    'unclipped-small-keeps-15gib',
    'unclipped-full-keeps-15gib',
])
def test_binance_disk_reserve_bytes_contract(estimate_bytes, is_clipped, expected_reserve):
    assert binance._disk_reserve_bytes(estimate_bytes, is_clipped=is_clipped) == expected_reserve


def test_binance_disk_reserve_bytes_rejects_negative():
    with pytest.raises(ValueError, match='non-negative'):
        binance._disk_reserve_bytes(-1, is_clipped=True)


@pytest.mark.parametrize('symbols,start_month,end_month,free_bytes,expected_ok,expected_tokens', [
    ('BTCUSDT', '2026-10', '2026-10', int(9.6 * 1024**3), True, ()),
    ('BTCUSDT', '2026-10', '2026-10', 500 * 1024**2, False, ('51.09 MiB', '512 MiB reserve', 'available 500 MiB')),
    ('BTCUSDT,ETHUSDT,BNBUSDT,XRPUSDT', '2025-02', '2026-08', 11 * 1024**3, False, ('3.71 GiB', '7.43 GiB reserve', 'available 11 GiB')),
    ('BTCUSDT,ETHUSDT,BNBUSDT,XRPUSDT', '2025-02', '2026-08', int(12.5 * 1024**3), True, ()),
    (None, None, None, 17 * 1024**3, False, ('2.75 GiB', '15 GiB reserve', 'available 17 GiB')),
    (None, None, None, 20 * 1024**3, True, ()),
], ids=[
    'c2-1-small-subset-9.6gib-passes',
    'c2-2-small-subset-500mib-fails-accurately',
    'c2-3-large-subset-11gib-fails',
    'c2-3-large-subset-12.5gib-passes',
    'c2-4-full-unclipped-17gib-fails',
    'c2-4-full-unclipped-20gib-passes',
])
def test_binance_dynamic_disk_reserve_end_to_end(
    tmp_path, monkeypatch, symbols, start_month, end_month, free_bytes, expected_ok, expected_tokens,
):
    monkeypatch.setattr(binance.shutil, 'disk_usage', lambda _: SimpleNamespace(free=free_bytes))
    requested = _mock_binance_downloads(monkeypatch)
    db_path = tmp_path / 'binance.duckdb'
    if expected_ok:
        binance.run(
            tmp_path, db_path, prepare_only=True,
            symbols=symbols, start_month=start_month, end_month=end_month,
        )
        assert requested
        report = json.loads((tmp_path / 'import_report.json').read_text())
        assert report['status'] == 'prepared'
    else:
        with pytest.raises(ValueError) as exc_info:
            binance.run(
                tmp_path, db_path, prepare_only=True,
                symbols=symbols, start_month=start_month, end_month=end_month,
            )
        msg = str(exc_info.value)
        assert 'Insufficient free disk for Binance estimate' in msg
        for token in expected_tokens:
            assert token in msg
        if '512 MiB reserve' in expected_tokens:
            assert '15 GiB' not in msg
        assert requested == []


def test_binance_budget_limit_preserved_before_disk_check(tmp_path, monkeypatch):
    def never_disk_usage(*_args, **_kwargs):
        pytest.fail('over-budget run reached disk_usage check')

    monkeypatch.setattr(binance.shutil, 'disk_usage', never_disk_usage)
    with pytest.raises(ValueError, match='exceeds the 5 GB disk limit'):
        binance.run(
            tmp_path, tmp_path / 'binance.duckdb', prepare_only=True,
            symbols=('BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'XRPUSDT'), start_month='2024-11', end_month='2026-10',
        )
