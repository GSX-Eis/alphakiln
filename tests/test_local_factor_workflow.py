"""Execute the documented offline workflow through import, synthesis and build."""
import json
import os
from pathlib import Path
import subprocess
import sys

import duckdb
import pandas as pd
import pytest

from examples.local_factor_workflow import run_workflow
from utils.market_db import read_market_db_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_workflow_uses_price_labels_and_matching_deployment_formula(tmp_path):
    # Ensure real utils.factor_base is loaded in fresh workers before snapshotting
    # aliases so this assertion verifies bundle replay restores it rather than testing cold import.
    import utils.factor_base  # noqa: F401

    aliases = ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter')
    missing = object()
    before = {name: sys.modules.get(name, missing) for name in aliases}
    result = run_workflow(tmp_path/'workflow')
    assert all(sys.modules.get(name, missing) is value for name, value in before.items())
    assert result['imported_rows'] == 80*12
    assert result['score_rows'] > result['evaluation_rows'] > 0
    labels = pd.read_csv(tmp_path/'workflow/labels.csv')
    source = pd.read_csv(tmp_path/'workflow/csv/daily/DEMO000.csv')
    first = labels[labels.stock_code == 'DEMO000'].iloc[0]
    assert first['1D'] == pytest.approx(source.close.iloc[1]/source.close.iloc[0]-1)
    assert first['5D'] == pytest.approx(source.close.iloc[5]/source.close.iloc[0]-1)
    assert (pd.Timestamp(result['bundle_previous_date']) + pd.offsets.BDay(1)
            == pd.Timestamp(result['bundle_execution_date']))
    assert json.loads((tmp_path/'workflow/summary.json').read_text()) == result
    with pytest.raises(FileExistsError):
        run_workflow(tmp_path/'workflow')


def test_local_factor_workflow_cli_end_to_end(tmp_path):
    caller_cwd = tmp_path / 'empty_cwd'
    caller_cwd.mkdir()
    output_dir = tmp_path / 'cli_workflow'

    env = os.environ.copy()
    existing_pythonpath = env.get('PYTHONPATH')
    env['PYTHONPATH'] = (
        f'{REPO_ROOT}{os.pathsep}{existing_pythonpath}' if existing_pythonpath else str(REPO_ROOT)
    )
    # Market-only bindings must not trigger legacy DuckDB initialization inside the generated bundle.
    env['QUANT_DATA_BINDINGS'] = json.dumps({'market_dbs': {'kf_us_portfolios_v1': 'work/french/market.duckdb'}})

    completed = subprocess.run(
        [sys.executable, '-m', 'examples.local_factor_workflow', '--output-dir', str(output_dir)],
        cwd=str(caller_cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    stdout_summary = json.loads(completed.stdout)
    file_summary = json.loads((output_dir / 'summary.json').read_text())
    assert stdout_summary == file_summary
    assert stdout_summary['imported_rows'] == 80 * 12
    assert stdout_summary['score_rows'] > stdout_summary['evaluation_rows'] > 0

    for idx in range(12):
        assert (output_dir / 'csv' / 'daily' / f'DEMO{idx:03d}.csv').is_file()
    for relative_file in (
        'market.duckdb',
        'user_factors.py',
        'requirements.json',
        'features.csv',
        'scores.csv',
        'labels.csv',
        'evaluation_rows.csv',
        'joinquant_strategy.py',
        'summary.json',
    ):
        assert (output_dir / relative_file).is_file(), f'Missing expected artifact: {relative_file}'
    assert (output_dir / 'market_factor_values').is_dir()

    with duckdb.connect(str(output_dir / 'market.duckdb'), read_only=True) as conn:
        profile, source = read_market_db_profile(conn)
    assert source == 'table'
    assert profile.market_domain == 'cn_equity'
    assert 'jq_ashare_local' in profile.allowed_slot_providers
    assert profile.calendar_id == 'XSHG'
    assert profile.timezone == 'Asia/Shanghai'


def test_write_demo_bars_contract(tmp_path):
    import numpy as np
    from examples.synthetic_bars import write_demo_bars
    from utils.session_calendar import SessionCalendar

    bars_csv = tmp_path / 'bars.csv'
    config = write_demo_bars(bars_csv)
    assert config['analysis_mode'] == 'time_series'
    assert config['calendar'] == 'NYSE'
    assert config['start_date'] == '2026-12-01'
    assert config['end_date'] == '2026-12-01'
    assert config['horizons'] == [1, 2, 5]

    bars = pd.read_csv(bars_csv)
    assert len(bars) >= 180
    assert (bars['open'] != bars['close']).all()
    assert (bars['high'] >= np.maximum(bars['open'], bars['close'])).all()
    assert (bars['low'] <= np.minimum(bars['open'], bars['close'])).all()
    assert bars['factor_value'].nunique() > 1

    ts = pd.to_datetime(bars['timestamp_utc'], utc=True)
    rth_start, rth_end = SessionCalendar('NYSE', '2026-12-01', '2026-12-01').session_on('2026-12-01', 'RTH').segments[0]
    assert (ts >= rth_start).all() and (ts < rth_end).all()


def _load_cloud_runtime_factor_base(monkeypatch, *, adapter_available=True):
    import importlib.machinery
    import importlib.util

    source = REPO_ROOT / 'targets' / 'jq_cloud' / '_runtime' / 'factor_base.py.txt'
    name = 'utils._test_cloud_runtime_factor_base'
    loader = importlib.machinery.SourceFileLoader(name, str(source))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    loader.exec_module(module)
    if not adapter_available:
        monkeypatch.setattr(module, 'DUCKDB_ADAPTER_AVAILABLE', False)
    return module.FactorBase


def test_local_factor_workflow_missing_synthesis_hint(tmp_path, monkeypatch, capsys):
    import examples.local_factor_workflow as workflow

    def missing_sklearn(_output_dir=None):
        raise ModuleNotFoundError("No module named 'sklearn'", name='sklearn')

    monkeypatch.setattr(workflow, 'run_workflow', missing_sklearn)
    with pytest.raises(SystemExit) as exc:
        workflow.main(['--output-dir', str(tmp_path / 'unused')])
    assert exc.value.code == 1
    stderr = capsys.readouterr().err
    assert "python3 -m pip install '.[synthesis]'" in stderr
    assert "python3 -m pip install 'alphakiln[synthesis]'" in stderr


@pytest.mark.parametrize('adapter_available', [True, False])
def test_cloud_runtime_factor_base_ignores_market_dbs_only_bindings(tmp_path, monkeypatch, adapter_available):
    from hashlib import sha256

    cloud_factor_base = _load_cloud_runtime_factor_base(monkeypatch, adapter_available=adapter_available)
    market_dbs_only = {'market_dbs': {'kf_us_portfolios_v1': 'work/french/market.duckdb'}}

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps(market_dbs_only))
    factor_from_env = cloud_factor_base(
        None, 'CloudEnvProbe', '2024-01-02', '2024-01-03', stock_pool=['A'], pit_enabled=False,
    )
    assert factor_from_env._duckdb_adapter is None

    transport_file = tmp_path / 'market_dbs_only.json'
    transport_bytes = json.dumps(market_dbs_only).encode('utf-8')
    transport_file.write_bytes(transport_bytes)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', f'@sha256:{sha256(transport_bytes).hexdigest()}:{transport_file}')
    factor_from_transport = cloud_factor_base(
        None, 'CloudTransportProbe', '2024-01-02', '2024-01-03', stock_pool=['A'], pit_enabled=False,
    )
    assert factor_from_transport._duckdb_adapter is None

    factor_from_arg = cloud_factor_base(
        None, 'CloudArgProbe', '2024-01-02', '2024-01-03',
        stock_pool=['A'], data_bindings=market_dbs_only, pit_enabled=False,
    )
    assert factor_from_arg._duckdb_adapter is None

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'duckdb_path': '/nonexistent/legacy.duckdb'}))
    factor_disabled = cloud_factor_base(
        None, 'CloudDisabledProbe', '2024-01-02', '2024-01-03',
        stock_pool=['A'], data_bindings={}, pit_enabled=False,
    )
    assert factor_disabled._duckdb_adapter is None


@pytest.mark.parametrize('adapter_available', [True, False])
@pytest.mark.parametrize('raw_binding,expected_error', [
    ('{"duckdb_path": "/nonexistent/legacy.duckdb"}', (RuntimeError, ValueError)),
    (
        '{"market_dbs": {"kf_us_portfolios_v1": "work/french/market.duckdb"}, '
        '"duckdb_path": "/nonexistent/legacy.duckdb"}',
        (RuntimeError, ValueError),
    ),
    ('{"input_db": "/nonexistent/legacy.duckdb"}', (RuntimeError, FileNotFoundError)),
    ('{invalid-json', json.JSONDecodeError),
    ('[]', ValueError),
    (' null ', ValueError),
    ('{"market_dbs": "not-a-dict"}', ValueError),
    ('{"market_dbs": {"kf_us_portfolios_v1": null}}', ValueError),
    ('{"market_dbs": {"Bad ID": "path.duckdb"}}', ValueError),
    ('{"market_dbs": {"kf_us_portfolios_v1": " "}}', ValueError),
    ('{"market_dbs": {"kf_us_portfolios_v1": "a\\u0000b"}}', ValueError),
])
def test_cloud_runtime_factor_base_keeps_legacy_and_invalid_binding_failures(
    monkeypatch, adapter_available, raw_binding, expected_error,
):
    cloud_factor_base = _load_cloud_runtime_factor_base(monkeypatch, adapter_available=adapter_available)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', raw_binding)
    with pytest.raises(expected_error):
        cloud_factor_base(
            None, 'CloudLegacyProbe', '2024-01-02', '2024-01-03', stock_pool=['A'], pit_enabled=False,
        )


@pytest.mark.parametrize('explicit_binding', [
    {'market_dbs': {'kf_us_portfolios_v1': None}},
    {'market_dbs': {'Bad ID': 'path.duckdb'}},
    {'market_dbs': {'kf_us_portfolios_v1': ' '}},
])
def test_cloud_runtime_factor_base_rejects_invalid_explicit_and_transport_bindings(
    tmp_path, monkeypatch, explicit_binding,
):
    from hashlib import sha256

    cloud_factor_base = _load_cloud_runtime_factor_base(monkeypatch, adapter_available=False)
    with pytest.raises(ValueError):
        cloud_factor_base(
            None, 'CloudExplicitInvalidProbe', '2024-01-02', '2024-01-03',
            stock_pool=['A'], data_bindings=explicit_binding, pit_enabled=False,
        )

    null_file = tmp_path / 'null_transport.json'
    null_bytes = b'null'
    null_file.write_bytes(null_bytes)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', f'@sha256:{sha256(null_bytes).hexdigest()}:{null_file}')
    with pytest.raises(ValueError):
        cloud_factor_base(
            None, 'CloudTransportNullProbe', '2024-01-02', '2024-01-03', stock_pool=['A'], pit_enabled=False,
        )

    monkeypatch.setenv('QUANT_DATA_BINDINGS', f'@sha256:{"0" * 64}:{null_file}')
    with pytest.raises(ValueError):
        cloud_factor_base(
            None, 'CloudTransportMismatchProbe', '2024-01-02', '2024-01-03', stock_pool=['A'], pit_enabled=False,
        )


@pytest.fixture(scope='module')
def _ce1_market_binding_dbs(tmp_path_factory):
    from dataclasses import asdict
    import shutil
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from market_db_samples import declare_equity_bars, declare_futures_bars
    from slots.cn_futures import build_cn_futures_slot
    from test_build_bars import sample
    from utils.data_store import migrate_table
    from utils.bars.futures_roll import build_roll_schedule
    from utils.session_calendar import SessionCalendar
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig
    from utils.time_axis import BarSchedule

    root = tmp_path_factory.mktemp('ce1_market_bindings')
    bars, meta, _ = sample(days=('2026-01-06',))
    equity_db = root / 'equity_market.duckdb'
    futures_db = root / 'futures_market.duckdb'
    source_db = root / 'source.duckdb'
    live_input_db = root / 'live_input.duckdb'
    undeclared_db = root / 'undeclared.duckdb'

    with duckdb.connect(str(equity_db)) as conn:
        equity_profile = declare_equity_bars(conn)
        import_market_bars(conn, bars, meta)
    shutil.copy2(equity_db, source_db)
    refs = {
        table: migrate_table(source_db, live_input_db, table, role='input', execute=True)['ref']
        for table in ('instrument_metadata', 'bar_catalog', 'bar_quality', 'market_bars_5min')
    }
    source_db.unlink()

    with duckdb.connect(str(futures_db)) as conn:
        futures_profile = declare_futures_bars(conn, 'SHFE')
        cal = SessionCalendar('SHFE_CU', '2026-01-05', '2026-01-06', rth_reference_calendar='SHFE_Day')
        sched = BarSchedule(cal, '1d', bucket_strategy='segment_anchored')
        slots = pd.concat([sched.for_session(day) for day in cal.sessions()], ignore_index=True)
        fut_bars = slots[['session_id']].assign(
            timestamp_utc=slots.start_utc, instrument_id='CU2603.SHFE', frequency='1d',
            open=100.0, high=102.0, low=99.0, close=101.0, open_interest=300.0,
            volume=100.0, source='synthetic', data_version='v1',
        ).drop(columns='session_id')
        fut_meta = pd.DataFrame([dict(
            instrument_id='CU2603.SHFE', asset_class='futures', exchange='SHFE',
            timezone=cal.timezone, contract_expiry='2026-03', contract_month='2026-03',
            price_adjustment='none', point_value=20.0, calendar_id='SHFE_CU',
            product_root='CU', rth_reference_calendar='SHFE_Day',
        )])
        import_market_bars(conn, fut_bars, fut_meta, bucket_strategy='segment_anchored', legacy_compatibility=False)
        build_roll_schedule(conn, product_roots=['CU'], start='2026-01-06', end='2026-01-06')
        built = build_cn_futures_slot(conn, product_root='CU', start='2026-01-06', end='2026-01-06')
        exec_prof = ExecutionProfile(**asdict(built.microstructure.execution_profile))

    with duckdb.connect(str(undeclared_db)) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, bars, meta)

    slot_cfg = SlotConfig(
        1, 'ce1_cu_slot',
        ProviderConfig('cn_futures', {'start': '2026-01-06', 'end': '2026-01-06'}),
        ProviderConfig('cn_futures', {'product_root': 'CU'}),
        ProviderConfig('cn_futures', {}),
        ProviderConfig('cn_futures', {}),
        ProviderConfig('cn_futures', {}),
        exec_prof,
    )
    slot_path = root / 'ce1_slot.json'
    slot_path.write_text(json.dumps(slot_cfg.as_dict()), encoding='utf-8')

    return {
        'equity_db': equity_db,
        'equity_id': equity_profile.db_id,
        'futures_db': futures_db,
        'futures_id': futures_profile.db_id,
        'live_input_db': live_input_db,
        'undeclared_db': undeclared_db,
        'refs': refs,
        'slot_path': slot_path,
    }


def test_bar_source_and_storage_slot_db_market_dbs_only_fail_closed(_ce1_market_binding_dbs, monkeypatch):
    """3M-CE1: market_dbs-only rejects undeclared DBs across BarSource and storage --slot-db."""
    from types import SimpleNamespace
    from tools.agent_harness.handlers.storage import _factor_value_calendar
    from utils.bars.continuous import ContinuousBarSource
    from utils.bars.source import BarSource

    dbs = _ce1_market_binding_dbs
    market_only = {
        'market_dbs': {
            dbs['equity_id']: str(dbs['equity_db']),
            dbs['futures_id']: str(dbs['futures_db']),
        }
    }
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps(market_only))

    # 1. Declared market_dbs open via path or db_id and release handles cleanly.
    eq_frames = []
    for target in (dbs['equity_db'], dbs['equity_id']):
        with BarSource(duckdb_path=target) as reader:
            frame = reader.read(['000001.XSHG'], '5min', '2026-01-06', '2026-01-06', 'ETH')
            assert len(frame) == 48
            eq_frames.append(frame)
        duckdb.connect(str(dbs['equity_db']), read_only=False).close()
    pd.testing.assert_frame_equal(eq_frames[0], eq_frames[1])

    with ContinuousBarSource(duckdb_path=dbs['futures_id']) as reader:
        cont = reader.read('CU', '1d', '2026-01-06', '2026-01-06', adjust='none')
        assert cont['contract_id'].tolist() == ['CU2603.SHFE']
    duckdb.connect(str(dbs['futures_db']), read_only=False).close()

    def _slot_args(slot_db: str | Path) -> SimpleNamespace:
        return SimpleNamespace(
            slot_id=None, slot_config_hash=None, adjustment_policy=None, adjust=None,
            slot_data_fingerprint=None, slot_config=str(dbs['slot_path']), slot_db=str(slot_db),
            calendar=None, calendar_start=None, calendar_end=None, rth_reference_calendar=None,
        )

    cal_by_id, slot_meta = _factor_value_calendar(_slot_args(dbs['futures_id']))
    assert slot_meta['slot_id'] == 'ce1_cu_slot' and cal_by_id.timezone == 'Asia/Shanghai'

    # 2. Undeclared databases fail closed under market_dbs-only for both BarSource and storage --slot-db.
    with pytest.raises(ValueError, match='no frozen binding'):
        BarSource(duckdb_path=dbs['undeclared_db'])
    with pytest.raises(ValueError, match='no frozen binding'):
        ContinuousBarSource(duckdb_path=dbs['undeclared_db'])
    with pytest.raises(ValueError, match='no frozen binding'):
        _factor_value_calendar(_slot_args(dbs['undeclared_db']))


@pytest.mark.parametrize('empty_bindings', [{}, {'market_dbs': {}}], ids=['empty-dict', 'empty-market-dbs'])
def test_bar_source_and_storage_slot_db_keep_empty_and_mixed_compatibility(
    _ce1_market_binding_dbs, monkeypatch, empty_bindings,
):
    """3M-CE1: empty bindings allow direct read; mixed bindings route both and reject undeclared."""
    from types import SimpleNamespace
    from tools.agent_harness.handlers.storage import _factor_value_calendar
    from utils.bars.source import BarSource

    dbs = _ce1_market_binding_dbs
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps(empty_bindings))
    with BarSource(duckdb_path=dbs['undeclared_db']) as reader:
        assert len(reader.read(['000001.XSHG'], '5min', '2026-01-06', '2026-01-06', 'ETH')) == 48
    cal, _ = _factor_value_calendar(SimpleNamespace(
        slot_id=None, slot_config_hash=None, adjustment_policy=None, adjust=None,
        slot_data_fingerprint=None, slot_config=str(dbs['slot_path']), slot_db=str(dbs['futures_db']),
        calendar=None, calendar_start=None, calendar_end=None, rth_reference_calendar=None,
    ))
    assert cal.timezone == 'Asia/Shanghai'

    mixed_bindings = {
        'input_db': str(dbs['live_input_db']),
        'inputs': dbs['refs'],
        'market_dbs': {dbs['equity_id']: str(dbs['equity_db'])},
    }
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps(mixed_bindings))
    with BarSource(duckdb_path=dbs['equity_id']) as reader:
        assert len(reader.read(['000001.XSHG'], '5min', '2026-01-06', '2026-01-06', 'ETH')) == 48
    with BarSource(duckdb_path=dbs['live_input_db']) as reader:
        assert len(reader.read(['000001.XSHG'], '5min', '2026-01-06', '2026-01-06', 'ETH')) == 48
    with pytest.raises(ValueError, match='no frozen binding'):
        BarSource(duckdb_path=dbs['undeclared_db'])


@pytest.mark.parametrize("name,windows", [
    ("DemoMomentum", [5]), ("TutorialFast", [5]),
    ("TutorialSlow", [10]), ("TutorialComposite", [5, 10]),
])
def test_daily_momentum_preserves_missing_session(tmp_path, name, windows):
    from backtest_and_analysis.factor_loader import FactorLoader
    from examples.local_factor_workflow import FACTOR_SOURCE
    from examples.momentum import DemoMomentum
    from utils.trading_calendar import TradingCalendar

    cls = DemoMomentum
    if name != "DemoMomentum":
        source = tmp_path / "tutorial.py"
        source.write_text(FACTOR_SOURCE)
        cls, = FactorLoader._load_classes_from_file(str(source), name)
    dates = pd.bdate_range("2024-01-02", periods=26).delete(4)  # Declared holiday.
    factor = object.__new__(cls)
    factor.session_calendar = TradingCalendar(dates, dates[0], dates[-1])
    prices = pd.DataFrame({"A": range(100, 125), "B": range(80, 55, -1)}, index=dates, dtype=float)
    prices = prices.rename_axis(index="date", columns="code")
    prices.loc[dates[11]] = float("nan")
    data = prices.stack().rename("close").reset_index()
    actual = factor.calculate_factor(data)
    expected = sum(prices / prices.shift(n) - 1 for n in windows) / len(windows)
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-12)
    assert actual.loc[dates[11]].isna().all()


@pytest.fixture(scope="module")
def tutorial_with_gap(tmp_path_factory):
    import runpy
    from unittest.mock import patch
    from data_pipeline.loaders.price_data_to_duckdb import DuckDBPriceImporter

    sessions = pd.bdate_range("2024-01-02", periods=80)
    original = DuckDBPriceImporter.import_directory

    def import_with_gap(self, *args, **kwargs):
        receipt = original(self, *args, **kwargs)
        self.conn.execute("DELETE FROM price_data_daily WHERE date = ?", [sessions[-8].date()])
        return receipt

    output = tmp_path_factory.mktemp("tutorial_gap") / "workflow"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(DuckDBPriceImporter, "import_directory", import_with_gap)
        run_workflow(output)  # Compares the generated bundle with all 12 final offline scores.
    scores = pd.read_csv(output / "scores.csv", parse_dates=["date"])
    close = pd.read_csv(output / "csv/daily/DEMO000.csv").close

    with duckdb.connect(str(output / "market.duckdb"), read_only=True) as conn:
        prices = conn.execute("SELECT date, stock_code AS code, close, factor FROM price_data_daily").fetchdf()
    codes = sorted(prices.code.unique())

    def get_price(security, end_date, count, **kwargs):
        frame = prices[prices.code.isin(security) & (prices.date <= pd.Timestamp(end_date))]
        return frame.sort_values("date").groupby("code").tail(count).reset_index(drop=True)

    with patch.dict(sys.modules):
        bundle = runpy.run_path(str(output / "joinquant_strategy.py"))
        bundle["set_external_get_price"](get_price)
    return sessions, scores, close, codes, bundle


@pytest.mark.parametrize("day,count", [
    (-7, 0),   # No signal on the missing session.
    (-6, 12),  # The next signal uses valid anchors.
    (-2, 0),   # The missing session is now the five-session anchor.
    (-1, 12),  # Both anchors are available again.
])
def test_tutorial_replay_preserves_missing_session(tutorial_with_gap, day, count):
    sessions, scores, close, codes, bundle = tutorial_with_gap
    section = scores.loc[scores.date == sessions[day]].set_index("stock_code")
    assert len(section) == count
    if count:
        signal = day - 1
        expected = (close.iloc[signal] / close.iloc[signal - 5] + close.iloc[signal] / close.iloc[signal - 10]) / 2 - 1
        assert section.loc["DEMO000", "score"] == pytest.approx(expected, abs=1e-12)

    deployed = bundle["compute_factor_batch"](
        {"TutorialComposite": bundle["TutorialComposite"]},
        bundle["FACTOR_REQUIREMENTS"], bundle["FACTOR_DEPENDENCIES"],
        codes, str(sessions[day - 1].date()), bundle["JQFactorAdapter"],
        windows=bundle["FACTOR_REQUIRED_WINDOWS"],
    )["TutorialComposite"]
    pd.testing.assert_series_equal(deployed, section.score.reindex(codes), check_names=False, rtol=0, atol=1e-12)
