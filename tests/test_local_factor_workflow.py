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

    source = REPO_ROOT / 'scripts' / 'build' / 'cloud_runtime' / 'factor_base.py.txt'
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
    assert "python3 -m pip install 'jq-factor-lab[synthesis]'" in stderr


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
