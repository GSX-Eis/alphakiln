"""Synthetic CLI oracles: session boundaries, rank statistics and failed retries."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_cli(
    tmp_path, config=None, *extra, command='time-series-analysis', use_subprocess=False,
):
    path = tmp_path / 'config.json'
    if config is not None:
        path.write_text(json.dumps(config), encoding='utf-8')
    config_args = [] if command == 'read-bar-evaluations' else ['--config', str(path)]
    argv = [command, *config_args, '--output-root', str(tmp_path / 'harness'), *extra]
    if use_subprocess:
        proc = subprocess.run(
            [sys.executable, '-m', 'tools.agent_harness.cli', *argv],
            cwd=ROOT, capture_output=True, text=True, timeout=45,
        )
        stdout, stderr, returncode = proc.stdout, proc.stderr, proc.returncode
    else:
        from tools.agent_harness import cli

        out_buf, err_buf = io.StringIO(), io.StringIO()
        prev_cwd = Path.cwd()
        os.chdir(ROOT)
        try:
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                try:
                    returncode = int(cli.main(argv))
                except SystemExit as exc:
                    returncode = int(exc.code) if isinstance(exc.code, int) else 1
        finally:
            os.chdir(prev_cwd)
        stdout, stderr = out_buf.getvalue(), err_buf.getvalue()
    payload = json.loads(stdout)
    assert returncode == payload['exit_code'], stderr
    return payload


def base_config(path, **overrides):
    return dict(bars_csv=str(path), analysis_mode='time_series', calendar='NQ',
                start_date='2026-12-01', end_date='2026-12-01', horizons=[1, 2, 5],
                n_quantiles=3, **overrides)


def nq_bars(tmp_path):
    times = pd.date_range('2026-12-01T20:56Z', periods=12, freq='1min')
    frame = pd.DataFrame(dict(timestamp_utc=times, instrument_id='NQZ26', frequency='1min',
        open=100. + np.arange(12), high=102. + np.arange(12), low=99. + np.arange(12),
        close=101. + np.arange(12), volume=1., source='SYNTHETIC', data_version='NERE711_v1',
        factor_value=np.arange(12) // 2))
    path = tmp_path / 'bars.csv'
    frame.to_csv(path, index=False)
    return path, frame


def read_outputs(payload):
    assert payload['ok'], payload
    items = {item['artifact_type']: Path(item['path']) for item in payload['artifacts']}
    for kind in ['per_bar_labels', 'ic_by_horizon', 'quantile_stats', 'evaluation_summary']:
        item = next(item for item in payload['artifacts'] if item['artifact_type'] == kind)
        assert items[kind].is_absolute()
        assert hashlib.sha256(items[kind].read_bytes()).hexdigest() == item['sha256']
    assert items['evaluation_summary'].name == 'summary.json'
    assert items['summary'] != items['evaluation_summary']
    assert json.loads(items['summary'].read_text()) == payload
    summary = json.loads(items['evaluation_summary'].read_text())
    assert summary['result_schema_version'] == 'bar_evaluation.v2'
    assert 'evaluation_v2' not in items
    assert not items['evaluation_summary'].with_name('evaluation_v2.json').exists()
    for key in ('result_schema_version', 'frequency', 'return_unit', 'splits',
                'interval_usability', 'trial_ledger', 'ic_by_horizon', 'quantile_stats', 'result_identity'):
        assert payload['metrics'][key] == summary[key]
    return (pd.read_csv(items['per_bar_labels']), pd.read_csv(items['ic_by_horizon']),
            pd.read_csv(items['quantile_stats']), summary)


def test_private_bar_results_db_config_still_uses_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.agent_harness import cli, runner

    repo = tmp_path / 'repo'
    caller = tmp_path / 'caller'
    repo.mkdir()
    caller.mkdir()
    monkeypatch.setattr(runner, 'REPO_ROOT', repo)
    monkeypatch.chdir(caller)
    config_path = repo / 'bar.json'
    config_path.write_text(json.dumps({
        'output_dir': 'evaluation',
        'results_db': 'evaluation/summary.json',
    }))
    args = cli.build_parser().parse_args([
        'time-series-analysis', '--config', config_path.name,
        '--output-root', str(tmp_path / 'harness'),
    ])

    result = cli._handle_time_series_analysis(args)
    assert result.exit_code == 2
    assert result.error['code'] == 'bar_evaluation_store_precondition_failed'
    assert str(repo / 'evaluation/summary.json') in result.error['message']
    assert not (repo / 'evaluation').exists()
    assert not (caller / 'evaluation').exists()


@pytest.mark.parametrize('view', ['ETH', 'RTH'])
def test_nq_eth_rth_hand_computed_rows(tmp_path, view):
    path, bars = nq_bars(tmp_path)
    payload = run_cli(tmp_path, base_config(path, view=view))
    labels, ic, quantiles, summary = read_outputs(payload)
    candidates = 12 if view == 'ETH' else 4
    assert len(labels) == candidates * 3
    for row in labels.itertuples():
        i = int((pd.Timestamp(row.signal_timestamp) - bars.timestamp_utc.iloc[0]).total_seconds() / 60)
        h = row.horizon_bars
        reason = ('insufficient_history' if i + h >= 12 else
                  'session_boundary' if view == 'RTH' and i + h >= 4 else None)
        assert row.status == ('excluded' if reason else 'valid')
        if reason:
            assert row.exclusion_reason == reason
            assert np.isnan(row.return_pct)
        else:
            assert pd.isna(row.exclusion_reason)
            assert row.entry_price == 101 + i
            assert row.exit_price == 101 + i + h
            assert row.price_change_points == h
            assert row.return_pct == pytest.approx(100 * h / (101 + i))
            assert pd.Timestamp(row.entry_timestamp) == bars.timestamp_utc.iloc[i + 1]
            assert pd.Timestamp(row.exit_timestamp) == bars.timestamp_utc.iloc[i + h] + pd.Timedelta('1min')
    for h in [1, 2, 5]:
        detail = ic.query("scope == 'per_instrument' and horizon_bars == @h").iloc[0]
        valid_n = max(0, candidates - h)
        assert detail.total_count == candidates
        assert detail.valid_count == valid_n
        assert detail.excluded_count == candidates - valid_n
        reasons = json.loads(detail.exclusion_counts)
        assert reasons == dict(factor_missing=0, insufficient_history=h if view == 'ETH' else 0,
            session_boundary=min(h, 4) if view == 'RTH' else 0, missing_bar=0, invalid_price=0)
        values = pd.Series(np.arange(valid_n) // 2, dtype=float)
        returns = pd.Series(100 * h / (101 + np.arange(valid_n)))
        expected = values.corr(returns, method='spearman') if valid_n >= 3 else np.nan
        assert detail.spearman_ic == pytest.approx(expected, nan_ok=True)
        assert detail.non_overlapping_count == len(range(0, valid_n, h))
        sampled = values.iloc[::h].corr(returns.iloc[::h], method='spearman') if len(values.iloc[::h]) >= 3 else np.nan
        assert detail.non_overlapping_ic == pytest.approx(sampled, nan_ok=True)
        groups = quantiles.query('horizon_bars == @h')
        if valid_n >= 3:
            expected_groups = {11: [range(4), range(4, 8), range(8, 11)],
                10: [range(4), range(4, 6), range(6, 10)],
                7: [range(2), range(2, 4), range(4, 7)], 3: [range(2), range(2, 3)]}[valid_n]
            assert len(groups) == len(expected_groups)
            for group in groups.itertuples():
                r = returns.iloc[list(expected_groups[group.quantile - 1])]
                assert group.sample_count == len(r)
                assert group.mean_return_pct == pytest.approx(r.mean())
                assert group.median_return_pct == pytest.approx(r.median())
                assert group.positive_ratio == 1
        assert groups.descriptive_only.all()
        assert groups.quantile_scope.eq('full_sample_descriptive_only').all()
    assert summary['analysis_mode'] == 'time_series'
    identity = summary['result_identity']
    assert len(identity['config_hash']) == len(identity['calendar_hash']) == 64
    assert identity['input_file_hashes'][str(path)] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert identity['calendar_hash'] == summary['calendar_identity']['calendar_hash']
    assert identity['code_version'] and identity['result_schema_version'] == summary['result_schema_version']
    assert payload['metrics']['exclusion_summary'] == summary['exclusion_summary']


@pytest.mark.parametrize('frequency,external', [('1min', False), ('5min', True)])
def test_cross_sectional_embedded_and_alias_factors(tmp_path, frequency, external):
    records = []
    for i in range(6):
        for j, timestamp in enumerate(pd.date_range('2026-12-01T14:30Z', periods=8, freq=frequency)):
            if i == 1 and j == 5:
                continue
            close = 100. + (6 - i if j == 2 else i + 1)
            if i == 0 and j == 5:
                close = 0.
            factor = 1. if j == 2 else float(i)
            if j == 3 and i >= 2:
                factor = np.nan
            records.append(dict(timestamp_utc=timestamp, instrument_id=f'A{i}', frequency=frequency,
                open=100., close=close, high=max(100., close) + 1, low=min(100., close) - 1,
                volume=1., source='SYNTHETIC', data_version='NERE711_v1', factor_value=factor))
    frame = pd.DataFrame(records)
    path = tmp_path / 'bars.csv'
    config = base_config(path)
    config.update(analysis_mode='cross_sectional', horizons=[1], n_quantiles=2)
    if external:
        factors = tmp_path / 'factors.csv'
        frame[['timestamp_utc', 'instrument_id', 'factor_value']].rename(columns={
            'timestamp_utc': 'timestamp', 'instrument_id': 'symbol'}).to_csv(factors, index=False)
        config['factors_csv'] = str(factors)
        frame = frame.drop(columns='factor_value')
    frame.to_csv(path, index=False)
    labels, ic, quantiles, summary = read_outputs(run_cli(tmp_path, config))
    assert len(labels) == 47
    for label in labels.itertuples():
        i = int(label.instrument_id[1:])
        j = int((pd.Timestamp(label.signal_timestamp) - pd.Timestamp('2026-12-01T14:30Z'))
                / pd.Timedelta(frequency))
        reason = ('factor_missing' if j == 3 and i >= 2 else
                  'insufficient_history' if j == 7 else
                  'missing_bar' if j == 4 and i == 1 else
                  'invalid_price' if j == 4 and i == 0 else None)
        assert label.status == ('excluded' if reason else 'valid')
        if reason:
            assert label.exclusion_reason == reason and np.isnan(label.return_pct)
        else:
            assert pd.isna(label.exclusion_reason)
            assert label.entry_price == 100
            assert label.return_pct == pytest.approx(6 - i if j == 1 else i + 1)
    assert labels.exclusion_reason.value_counts().to_dict() == dict(
        insufficient_history=6, factor_missing=4, missing_bar=1, invalid_price=1)
    sections = summary['cross_sections']
    assert [s['valid_instruments'] for s in sections] == [6, 6, 6, 2, 4, 5, 6, 0]
    assert [s['cs_status'] for s in sections] == ['ok', 'ok', 'constant_factor',
        'insufficient_cross_section', 'ok', 'ok', 'ok', 'insufficient_cross_section']
    row = ic.iloc[0]
    assert row.valid_count == 35 and row.excluded_count == 12
    assert row.valid_cross_sections == 5 and row.excluded_cross_sections == 3
    assert row.mean_ic == pytest.approx(.6)
    assert row.std_ic == pytest.approx(np.sqrt(.8))
    assert row.icir == pytest.approx(.6 / np.sqrt(.8))
    assert row.mean_valid_instruments == pytest.approx(35 / 8)
    assert not quantiles.descriptive_only.any()
    assert quantiles.cross_section_count.tolist() == [5, 5]
    assert quantiles.total_sample_count.tolist() == [14, 13]
    # The five computable sections have lower/upper means (2,5), (5,2),
    # (3.5,5.5), (8/3,5.5), (2,5), each expressed as percentage returns.
    for group, means in zip(quantiles.itertuples(), [[2, 5, 3.5, 8/3, 2], [5, 2, 5.5, 5.5, 5]]):
        assert group.mean_return_pct == pytest.approx(np.mean(means))
        assert group.median_return_pct == pytest.approx(np.median(means))
        assert group.positive_ratio == 1
    assert summary['analysis_mode'] == 'cross_sectional'
    assert len(summary['result_identity']['input_file_hashes']) == (2 if external else 1)


@pytest.mark.parametrize('failure,code', [
    ('missing_mode', 'missing_analysis_mode'), ('invalid_mode', 'invalid_analysis_mode'),
    ('missing_config', 'time_series_precondition_failed'), ('missing_csv', 'time_series_precondition_failed'),
    ('duplicate', 'time_series_precondition_failed'), ('non_utc', 'time_series_precondition_failed'),
    ('calendar_bounds', 'time_series_precondition_failed'),
])
def test_preconditions_remove_stale_completion_marker(tmp_path, failure, code):
    path, frame = nq_bars(tmp_path)
    config = base_config(path)
    if failure == 'missing_mode':
        del config['analysis_mode']
    elif failure == 'invalid_mode':
        config['analysis_mode'] = 'auto'
    elif failure == 'missing_config':
        config = None
    elif failure == 'missing_csv':
        config['bars_csv'] = str(tmp_path / 'absent.csv')
    elif failure == 'duplicate':
        pd.concat([frame, frame.iloc[:1]]).to_csv(path, index=False)
    elif failure == 'non_utc':
        frame['timestamp_utc'] = frame.timestamp_utc.dt.tz_localize(None)
        frame.to_csv(path, index=False)
    else:
        config['start_date'] = config['end_date'] = '2026-12-02'
    destination = tmp_path / 'evaluation'
    destination.mkdir()
    (destination / 'summary.json').write_text('{"old_success": true}')
    payload = run_cli(tmp_path, config, '--output-dir', str(destination))
    assert payload['exit_code'] == 2
    assert payload['error']['code'] == code
    assert payload['error']['message'] and payload['error']['details']
    assert not (destination / 'summary.json').exists()
    assert all(item['artifact_type'] == 'summary' for item in payload['artifacts'])


@pytest.mark.parametrize('nested', [pytest.param(False, marks=pytest.mark.slow), True])
def test_single_factor_dispatch_and_overrides(tmp_path, nested):
    path, _ = nq_bars(tmp_path)
    config = base_config(path)
    if nested:
        config = {'time_series_analysis': config}
    payload = run_cli(tmp_path, config, '--analysis-mode', 'cross_sectional', '--horizons', '1',
        '--view', 'RTH', '--n-quantiles', '2', '--entry-offset-bars', '2', '--calendar', 'NQ',
        command='single-factor-analysis', use_subprocess=not nested)
    labels, _, _, summary = read_outputs(payload)
    assert payload['command']['name'] == 'single-factor-analysis'
    assert summary['analysis_mode'] == 'cross_sectional'
    assert summary['calendar_identity']['view'] == 'RTH'
    assert labels.entry_offset_bars.eq(2).all() and labels.horizon_bars.eq(1).all()


@pytest.mark.parametrize('command', ['time-series-analysis', 'single-factor-analysis'])
@pytest.mark.parametrize('nested', [False, True])
def test_bar_cli_rejects_retired_inference_config(tmp_path, command, nested):
    path, _ = nq_bars(tmp_path)
    config = base_config(path, evaluation_v2=True)
    if nested:
        config = {'time_series_analysis': config}
    destination = tmp_path / 'evaluation'
    payload = run_cli(tmp_path, config, '--output-dir', str(destination), command=command)
    assert payload['exit_code'] == 2
    assert payload['error']['code'] == 'time_series_precondition_failed'
    assert 'evaluation_v2' in payload['error']['message']
    assert '"trial_selection": {"method": "holm"}' in payload['error']['message']
    assert not (destination / 'summary.json').exists()


@pytest.mark.slow
def test_bar_cli_rejects_s1_output_directory_and_succeeds_in_fresh_directory(tmp_path):
    path, _ = nq_bars(tmp_path)
    legacy = tmp_path / 's1'
    legacy.mkdir()
    old_identity = {'result_schema_version': 'bar_evaluation.v1', 'identity_hash': 'a' * 64}
    (legacy / 'summary.json').write_text(json.dumps(dict(
        result_schema_version='bar_evaluation.v1', result_identity=old_identity,
    )))
    (legacy / 'evaluation_v2.json').write_text(json.dumps(dict(
        schema_version='evaluation.v2', result_identity=old_identity, splits={'full': {}},
    )))
    (legacy / 'ic_by_horizon.csv').write_text('horizon_bars,spearman_ic\n1,1.0\n')
    original = {artifact.name: artifact.read_bytes() for artifact in legacy.iterdir()}
    config = base_config(path, trial_selection={'method': 'holm'})

    rejected = run_cli(tmp_path, config, '--output-dir', str(legacy))
    assert rejected['exit_code'] == 2
    assert rejected['error']['code'] == 'time_series_precondition_failed'
    assert 'evaluation_v2.json' in rejected['error']['message']
    assert 'new output directory' in rejected['error']['message']
    assert {artifact.name: artifact.read_bytes() for artifact in legacy.iterdir()} == original

    results_db = tmp_path / 'full.duckdb'
    fresh = run_cli(tmp_path, config, '--output-dir', str(tmp_path / 's2'), '--results-db', str(results_db))
    _, _, _, summary = read_outputs(fresh)
    assert set(summary['splits']) == {'full'}
    assert summary['trial_ledger']['method'] == 'holm'
    read = run_cli(tmp_path, None, '--results-db', str(results_db), '--split', 'full',
                   '--has-trial-ledger', command='read-bar-evaluations')
    assert read['ok'], read
    assert read['metrics']['runs'][0]['trial_ledger_json'] == summary['trial_ledger']
    assert read['metrics']['split_metrics'][0]['metrics_json'] == summary['splits']['full']['horizons'][0]


@pytest.mark.slow
def test_read_bar_evaluations_pages_matching_factors(tmp_path):
    path, _ = nq_bars(tmp_path)
    db = tmp_path / 'pages.duckdb'
    common = ('--results-db', str(db))
    first = run_cli(tmp_path, base_config(path, factor_id='selected'), *common,
                    '--output-dir', str(tmp_path / 'first'))
    second = run_cli(tmp_path, base_config(path, factor_id='selected', view='RTH'), *common,
                     '--output-dir', str(tmp_path / 'second'))
    other = run_cli(tmp_path, base_config(path, factor_id='other'), *common,
                    '--output-dir', str(tmp_path / 'other'))
    assert all(run['ok'] for run in (first, second, other)), (first, second, other)

    for offset, run in enumerate((second, first)):
        page = run_cli(tmp_path, None, *common, '--factor-name', 'selected', '--limit', '1',
                       '--offset', str(offset), command='read-bar-evaluations')
        assert page['ok'] and page['metrics']['run_count'] == 1, page
        record, = page['metrics']['runs']
        assert record['factor_id'] == 'selected'
        assert record['identity_hash'] == run['metrics']['result_identity']['identity_hash']

    invalid = run_cli(tmp_path, None, *common, '--offset', '-1', command='read-bar-evaluations')
    assert invalid['exit_code'] == 2
    assert invalid['error']['message'] == 'offset must be a non-negative integer'


@pytest.mark.parametrize('flag', ['--json-out', '--results-db'])
def test_bar_cli_reserves_retired_sidecar_path(tmp_path, flag):
    path, _ = nq_bars(tmp_path)
    destination = tmp_path / 'evaluation'
    sidecar = destination / 'evaluation_v2.json'
    payload = run_cli(tmp_path, base_config(path), '--output-dir', str(destination), flag, str(sidecar))
    assert payload['exit_code'] == 2
    assert not sidecar.exists()
    assert not (destination / 'summary.json').exists()


def test_daily_dispatch_stays_on_original_runner(tmp_path):
    payload = run_cli(tmp_path, {'analysis_mode': 'cross_sectional'}, '--dry-run',
                      command='single-factor-analysis')
    assert any('run_analysis_main.py' in arg for arg in payload['command']['argv'])


@pytest.mark.parametrize('external', [False, True])
def test_calendar_mapping_and_standard_factor_keys(tmp_path, external):
    path, frame = nq_bars(tmp_path)
    config = base_config(path)
    config.pop('calendar')
    config['calendar_by_instrument'] = {'NQZ26': 'NQ'}
    destination = tmp_path / 'custom'
    if external:
        factors = tmp_path / 'factors.csv'
        frame[['timestamp_utc', 'instrument_id', 'factor_value']].to_csv(factors, index=False)
        frame.drop(columns='factor_value').to_csv(path, index=False)
        config['factors_csv'] = str(factors)
    payload = run_cli(tmp_path, config, '--output-dir', str(destination))
    _, _, _, summary = read_outputs(payload)
    assert summary['calendar_identity']['calendar_id'] == 'per_instrument'
    assert summary['calendar_identity']['calendars']['NQZ26']['calendar_hash']
    assert {p.name for p in destination.iterdir()} == {
        'per_bar_labels.csv', 'ic_by_horizon.csv', 'quantile_stats.csv', 'summary.json'}


@pytest.mark.parametrize('failure', ['malformed_config', 'invalid_horizons', 'duplicate_factors',
    'missing_factors', 'missing_calendar_mapping', 'non_utc_factors'])
def test_additional_config_and_factor_failures(tmp_path, failure):
    path, frame = nq_bars(tmp_path)
    config = base_config(path)
    extra = []
    if failure == 'malformed_config':
        config_path = tmp_path / 'config.json'
        config_path.write_text('[1, 2]')
        config = None
    elif failure == 'invalid_horizons':
        extra = ['--horizons', '1,nope']
    elif failure == 'missing_calendar_mapping':
        config['calendar_by_instrument'] = {'another': 'NQ'}
    else:
        factors = tmp_path / 'factors.csv'
        config['factors_csv'] = str(factors)
        values = frame[['timestamp_utc', 'instrument_id', 'factor_value']]
        if failure == 'duplicate_factors':
            pd.concat([values, values.iloc[:1]]).to_csv(factors, index=False)
        elif failure == 'non_utc_factors':
            values = values.assign(timestamp_utc=values.timestamp_utc.dt.tz_convert('America/New_York'))
            values.to_csv(factors, index=False)
    destination = tmp_path / 'evaluation'
    destination.mkdir()
    (destination / 'summary.json').write_text('{"old_success":true}')
    payload = run_cli(tmp_path, config, '--output-dir', str(destination), *extra)
    assert payload['exit_code'] == 2 and not payload['ok']
    assert not (destination / 'summary.json').exists()


@pytest.mark.parametrize('failure', ['timeout', 'broken_worker'])
def test_execution_failure_removes_completion_marker(tmp_path, monkeypatch, failure):
    from tools.agent_harness import cli
    from tools.agent_harness.handlers import time_series as ts_handler
    path, _ = nq_bars(tmp_path)
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(base_config(path)))
    destination = tmp_path / 'evaluation'
    destination.mkdir()
    (destination / 'summary.json').write_text('{"old_success":true}')
    args = cli.build_parser().parse_args(['time-series-analysis', '--config', str(config_path),
        '--output-root', str(tmp_path / 'harness'), '--output-dir', str(destination), '--timeout-sec', '1'])
    real_run = subprocess.run

    def fake_worker(command, **kwargs):
        if 'tools.agent_harness.time_series_analysis' not in command:
            return real_run(command, **kwargs)
        assert kwargs['timeout'] == 1
        (destination / 'summary.json').write_text('{"partial_success":true}')
        if failure == 'timeout':
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 1, '', 'worker crashed')

    monkeypatch.setattr(ts_handler.subprocess, 'run', fake_worker)
    result = cli._handle_time_series_analysis(args)
    assert result.exit_code == 3
    assert result.error['code'] == 'time_series_execution_failed'
    if failure == 'broken_worker':
        assert 'worker crashed' in result.error['message']
    assert not (destination / 'summary.json').exists()


def test_harness_output_directory_cannot_overwrite_evaluation_summary(tmp_path, monkeypatch):
    from tools.agent_harness import cli, runner
    path, _ = nq_bars(tmp_path)
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(base_config(path)))
    output = tmp_path / 'attempt'
    monkeypatch.setattr(runner, '_output_dir', lambda *args: output)
    args = cli.build_parser().parse_args(['time-series-analysis', '--config', str(config_path),
        '--output-dir', str(output)])
    labels, _, _, summary = read_outputs(cli._handle_time_series_analysis(args).to_dict())
    assert len(labels) == 36
    assert summary['analysis_mode'] == 'time_series'
    assert (output / 'evaluation' / 'summary.json').is_file()


def test_json_mirror_cannot_overwrite_evaluation_marker(tmp_path):
    path, _ = nq_bars(tmp_path)
    destination = tmp_path / 'evaluation'
    payload = run_cli(tmp_path, base_config(path), '--output-dir', str(destination),
                      '--json-out', str(destination / 'summary.json'))
    assert payload['exit_code'] == 2
    assert not (destination / 'summary.json').exists()


@pytest.mark.parametrize('source', ['argument', 'config'])
@pytest.mark.parametrize('shape', ['file', 'summary_directory'])
def test_invalid_evaluation_destination_returns_json(tmp_path, source, shape):
    path, _ = nq_bars(tmp_path)
    destination = tmp_path / 'evaluation'
    if shape == 'file':
        destination.write_text('preserve this file')
    else:
        (destination / 'summary.json').mkdir(parents=True)
        (destination / 'summary.json' / 'keep.txt').write_text('preserve this directory')
    config = base_config(path)
    extra = ['--output-dir', str(destination)] if source == 'argument' else []
    if source == 'config':
        config['output_dir'] = str(destination)
    mirror = tmp_path / 'mirror.json'
    payload = run_cli(tmp_path, config, *extra, '--json-out', str(mirror))
    assert payload['exit_code'] == 2
    assert payload['error']['code'] == 'time_series_precondition_failed'
    assert payload['error']['message'] and payload['error']['details']
    assert json.loads(mirror.read_text()) == payload
    assert [a['artifact_type'] for a in payload['artifacts']] == ['summary']
    if shape == 'file':
        assert destination.read_text() == 'preserve this file'
    else:
        assert (destination / 'summary.json' / 'keep.txt').read_text() == 'preserve this directory'


@pytest.mark.parametrize('source', ['argument', pytest.param('config', marks=pytest.mark.slow)])
def test_run_level_directory_cannot_overwrite_evaluation_summary(tmp_path, source):
    path, _ = nq_bars(tmp_path)
    run_dir = tmp_path / 'harness' / 'time-series-analysis' / 'myrun'
    config = base_config(path)
    extra = ['--output-dir', str(run_dir)] if source == 'argument' else []
    if source == 'config':
        config['output_dir'] = str(run_dir)
    payload = run_cli(tmp_path, config, '--run-id', 'myrun', *extra)
    _, _, _, summary = read_outputs(payload)
    assert summary['analysis_mode'] == 'time_series'
    assert json.loads((run_dir / 'summary.json').read_text()) == payload
    evaluation_path = Path(next(a['path'] for a in payload['artifacts']
                                if a['artifact_type'] == 'evaluation_summary'))
    assert evaluation_path == Path(payload['summary']['output_dir']) / 'evaluation' / 'summary.json'


@pytest.mark.parametrize('config,extra,code', [
    ({'analysis_mode': 'time_series', 'calendar': 'NQ'}, [], 'time_series_precondition_failed'),
    ({'time_series_analysis': {'analysis_mode': 'time_series'}}, [], 'time_series_precondition_failed'),
    ({'time_series_analysis': {'analysis_mode': 'cross_sectional'}}, [], 'time_series_precondition_failed'),
    ({'time_series_analysis': {'horizons': [1]}}, [], 'missing_analysis_mode'),
    ({'time_series_analysis': {}}, [], 'missing_analysis_mode'),
    ({'time_series_analysis': None}, [], 'time_series_precondition_failed'),
    ({}, ['--analysis-mode', 'time_series'], 'time_series_precondition_failed'),
    ({'analysis_mode': 'cross_sectional'}, ['--analysis-mode', 'time_series'], 'time_series_precondition_failed'),
])
def test_explicit_bar_intent_dispatches_before_missing_csv(tmp_path, config, extra, code):
    planned = run_cli(tmp_path, config, '--dry-run', *extra, command='single-factor-analysis')
    assert 'tools.agent_harness.time_series_analysis' in planned['command']['argv']
    # Check the dry-run route first so a regression cannot execute the daily producer.
    payload = run_cli(tmp_path, config, *extra, command='single-factor-analysis')
    assert payload['exit_code'] == 2
    assert payload['error']['code'] == code
    if code == 'time_series_precondition_failed' and config.get('time_series_analysis', {}) is not None:
        assert 'bars_csv' in payload['error']['message']


@pytest.mark.parametrize('mapping', [pytest.param(False, marks=pytest.mark.slow), True])
def test_unknown_calendar_is_a_precondition_failure(tmp_path, mapping):
    path, _ = nq_bars(tmp_path)
    config = base_config(path)
    if mapping:
        config['calendar_by_instrument'] = {'NQZ26': 'UNKNOWN_CAL'}
    else:
        config['calendar'] = 'UNKNOWN_CAL'
    payload = run_cli(tmp_path, config)
    assert payload['exit_code'] == 2
    assert payload['error']['code'] == 'time_series_precondition_failed'
    assert 'UNKNOWN_CAL' in payload['error']['message']
    assert not (Path(payload['summary']['output_dir']) / 'evaluation' / 'summary.json').exists()


def test_config_output_directory_is_relative_to_repository(tmp_path, monkeypatch):
    from tools.agent_harness import cli
    path, _ = nq_bars(tmp_path)
    destination = tmp_path / 'evaluation'
    config = base_config(path)
    config['output_dir'] = os.path.relpath(destination, ROOT)
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    other_cwd = ROOT / 'tools'
    monkeypatch.chdir(other_cwd)
    args = cli.build_parser().parse_args(['time-series-analysis', '--config', str(config_path),
        '--output-root', str(tmp_path / 'harness')])
    payload = cli._handle_time_series_analysis(args).to_dict()
    read_outputs(payload)
    assert (destination / 'summary.json').is_file()


def test_config_output_directory_is_relative_to_external_cwd(tmp_path, monkeypatch):
    from tools.agent_harness import cli
    path, _ = nq_bars(tmp_path)
    cfg_dir = tmp_path / 'cfg'
    cfg_dir.mkdir()
    other_cwd = tmp_path / 'caller'
    other_cwd.mkdir()
    assert not other_cwd.resolve().is_relative_to(ROOT.resolve())
    config = base_config(path)
    config['output_dir'] = 'cfg_eval'
    config_path = cfg_dir / 'config.json'
    config_path.write_text(json.dumps(config))
    monkeypatch.chdir(other_cwd)
    args = cli.build_parser().parse_args(['time-series-analysis', '--config', str(config_path),
        '--output-root', str(tmp_path / 'harness')])
    payload = cli._handle_time_series_analysis(args).to_dict()
    read_outputs(payload)
    assert (other_cwd / 'cfg_eval' / 'summary.json').is_file()
    assert not (cfg_dir / 'cfg_eval').exists()
    assert not (ROOT / 'cfg_eval').exists()


@pytest.mark.slow
@pytest.mark.parametrize('nested_calendar', ['calendar', 'calendar_by_instrument'])
def test_nested_calendar_choice_overrides_top_level_alternative(tmp_path, nested_calendar):
    path, _ = nq_bars(tmp_path)
    config = base_config(path)
    if nested_calendar == 'calendar':
        config.pop('calendar')
        config['calendar_by_instrument'] = {'unrelated': 'NQ'}
        config['time_series_analysis'] = {'calendar': 'NQ'}
    else:
        config['calendar'] = 'UNKNOWN_CAL'
        config['time_series_analysis'] = {'calendar_by_instrument': {'NQZ26': 'NQ'}}
    _, _, _, summary = read_outputs(run_cli(tmp_path, config))
    alternative = 'calendar_by_instrument' if nested_calendar == 'calendar' else 'calendar'
    assert alternative not in summary['config']
    assert summary['calendar_identity']['calendar_id'] == (
        'CME Globex Equity' if nested_calendar == 'calendar' else 'per_instrument')


def _build_private_slot_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    from dataclasses import replace
    from utils.session_calendar import SessionCalendar
    from utils.slots import ExecutionProfile, ProviderConfig, load_slot_config
    from utils.time_axis import BarSchedule

    slot_dir = tmp_path / 'slot_fixture'
    slot_dir.mkdir(parents=True, exist_ok=True)
    example = load_slot_config(ROOT / 'examples' / 'declarative_crypto' / 'slot.yaml')
    days = ('2026-01-05', '2026-01-06')
    cal = SessionCalendar('crypto_utc', days[0], days[1], custom_sessions=example.calendar.options['custom_sessions'])
    sched = BarSchedule(cal, '60min', view='ETH', bucket_strategy='segment_anchored')
    rows = []
    for inst_idx, inst in enumerate(('BTC-USD', 'ETH-USD')):
        step = 0
        for day in cal.sessions():
            for ts in sched.for_session(day.strftime('%Y-%m-%d'))['start_utc']:
                step += 1
                base = 100.0 + 15.0 * inst_idx + 0.4 * step
                rows.append({
                    'time': ts.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'instrument_id': inst,
                    'open': base,
                    'high': base + 1.0,
                    'low': base - 1.0,
                    'close': base + 0.2,
                    'volume': 50.0 + step,
                })
    pd.DataFrame(rows).to_csv(slot_dir / 'bars.csv', index=False)
    universe_opts = dict(example.universe.options)
    universe_opts['instruments'] = {
        inst: {'asset_class': 'crypto', 'currency': 'USD', 'lot_size': 1, 'contract_multiplier': 1.0}
        for inst in ('BTC-USD', 'ETH-USD')
    }
    universe_opts['universes'] = {'spot': ['BTC-USD', 'ETH-USD']}
    bar_opts = {
        **example.bar_feed.options,
        'frequency': '60min',
        'timestamp_anchor': 'bar_start',
        'column_mapping': {
            'time': 'timestamp', 'instrument_id': 'instrument_id',
            'open': 'open', 'high': 'high', 'low': 'low', 'close': 'close', 'volume': 'volume',
        },
        'paths': ['bars.csv'],
    }
    slot_cfg = replace(
        example,
        calendar=replace(example.calendar, options={**example.calendar.options, 'start': days[0], 'end': days[1]}),
        bar_feed=ProviderConfig('csv_files', bar_opts),
        universe=ProviderConfig('static', universe_opts),
        aux_features=ProviderConfig('none', {}),
        execution_profile=ExecutionProfile('open', 'close', 1, -1, 'decimal', 'endpoints_only', 'cross_session'),
    )
    slot_path = slot_dir / 'slot.json'
    slot_path.write_text(json.dumps(slot_cfg.as_dict(), indent=2), encoding='utf-8')
    factor_path = slot_dir / 'probe_factor.py'
    factor_path.write_text(
        'import pandas as pd\n'
        'from utils.factor_base import FactorBase\n\n'
        'class PrivateProbeFactor(FactorBase):\n'
        '    CAUSAL_VECTORIZED = True\n\n'
        '    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n'
        '        vals = self.session_rolling(data, "close", 3, min_periods=1, within_session=False)\n'
        '        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)\n',
        encoding='utf-8',
    )
    return slot_dir, slot_path, factor_path


@pytest.mark.slow
@pytest.mark.parametrize('variant', ['cli_file_slot', 'inline_slot', 'inline_slot_no_output_dir'])
def test_private_slot_dry_run_and_live_execution_parity(tmp_path: Path, variant: str) -> None:
    slot_dir, slot_path, factor_path = _build_private_slot_fixture(tmp_path)
    config: dict = {
        'analysis_mode': 'time_series',
        'start_date': '2026-01-05',
        'end_date': '2026-01-06',
        'frequency': '60min',
        'horizons': [1, 2],
        'n_quantiles': 2,
        'min_ic_samples': 2,
        'min_cross_section_size': 2,
    }
    eval_dir = tmp_path / 'slot_eval'
    results_db = tmp_path / 'slot_results.duckdb'
    json_out = tmp_path / 'dry_plan.json'
    if variant == 'cli_file_slot':
        extra = [
            '--slot', str(slot_path),
            '--factor', str(factor_path),
            '--output-dir', str(eval_dir),
            '--json-out', str(json_out),
            '--results-db', str(results_db),
        ]
        expect_outputs = True
    elif variant == 'inline_slot':
        config.update(
            slot=json.loads(slot_path.read_text(encoding='utf-8')),
            slot_base_dir=str(slot_dir),
            factor_file=str(factor_path),
        )
        extra = [
            '--output-dir', str(eval_dir),
            '--json-out', str(json_out),
            '--results-db', str(results_db),
        ]
        expect_outputs = True
    else:
        config.update(
            slot=json.loads(slot_path.read_text(encoding='utf-8')),
            slot_base_dir=str(slot_dir),
            factor_file=str(factor_path),
        )
        extra = []
        expect_outputs = False

    dry_payload = run_cli(tmp_path, config, '--dry-run', *extra)
    assert dry_payload['ok'] is True
    assert dry_payload['exit_code'] == 0
    assert dry_payload['command']['mode'] == 'dry_run'
    assert dry_payload['summary']['reason'] == 'dry_run'
    assert not eval_dir.exists()
    assert not results_db.exists()
    if expect_outputs:
        assert json.loads(json_out.read_text(encoding='utf-8')) == dry_payload
        assert dry_payload['metrics']['planned_results_db'] == str(results_db.resolve())

    live_payload = run_cli(tmp_path, config, *extra)
    _, _, _, summary = read_outputs(live_payload)
    assert summary['analysis_mode'] == 'time_series'
    if expect_outputs:
        assert live_payload['metrics']['results_db']['status'] == 'inserted'
        assert (eval_dir / 'summary.json').is_file()
        assert results_db.is_file()


@pytest.mark.slow
def test_private_market_db_slot_dry_run_and_live_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from utils.market_db.identity import market_db_identity
    from utils.market_db.research import open_research_slot
    from utils.market_factor import (
        MarketFactorValueStore, build_identity_record, compute_factor_identity_hash,
    )
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig

    profile = load_market_db_profile_yaml(ROOT / 'config/market_databases/us_equity.yaml')
    db_path = tmp_path / 'market.duckdb'
    init_market_db(db_path, profile)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("""
            CREATE TABLE bars AS
            SELECT DATE '2026-01-05' + i::INT + INTERVAL '16 hours' AS timestamp,
                   'AAPL.XNYS' AS instrument_id, 10.0+i AS open, 11.0+i AS high,
                   9.0+i AS low, 10.5+i AS close, 100 AS volume
            FROM range(5) data(i)
        """)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {profile.db_id: str(db_path)}}))
    slot_cfg = SlotConfig(
        1, 'ny_private_fixture',
        ProviderConfig('pmc', {'calendar_id': 'XNYS', 'start': '2026-01-05', 'end': '2026-01-09'}),
        ProviderConfig('duckdb_table', {
            'table': 'bars', 'frequency': '1d', 'timestamp_anchor': 'bar_end',
            'source_timezone': 'America/New_York', 'volume_mode': 'interval', 'data_version': 'fixture',
            'column_mapping': {name: name for name in (
                'instrument_id', 'timestamp', 'open', 'high', 'low', 'close', 'volume',
            )},
        }),
        ProviderConfig('static', {'instruments': {'AAPL.XNYS': {'asset_class': 'equity', 'currency': 'USD'}}}),
        ProviderConfig('none'), ProviderConfig('open'),
        ExecutionProfile('close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session'),
    )
    slot_path = tmp_path / 'slot.json'
    slot_path.write_text(json.dumps(slot_cfg.as_dict()), encoding='utf-8')
    store_root = tmp_path / 'factors'
    with open_research_slot(profile.db_id, slot_cfg, tmp_path) as (slot, _):
        identity_hash, payload = compute_factor_identity_hash(
            factor_id='alpha', factor_class='tests.PrivateMarketFactor', source_sha256='a' * 64, params={},
            frequency='1d', session_view='ETH', analysis_mode='cross_sectional', bucket_strategy='session',
            calendar_hash=slot.calendar.calendar_hash, code_version='test', slot_id=slot.slot_id,
            slot_config_hash=slot.slot_config_hash, adjustment_policy='none',
            slot_data_fingerprint=slot.slot_data_fingerprint,
        )
        record = build_identity_record(factor_identity_hash=identity_hash, payload=payload, code_version_source='test')
        grid = slot.calendar.bar_grid('1d')
        rows = grid[['timestamp_utc', 'session_id']].assign(
            factor_id='alpha', factor_identity_hash=identity_hash, frequency='1d', session_view='ETH',
            instrument_id='AAPL.XNYS', factor_value=np.arange(len(grid), dtype=float), source_build_id='test-build',
            calendar_hash=slot.calendar.calendar_hash, code_version='test',
            created_at=pd.Timestamp('2026-02-01T00:00:00Z'), batch_id=identity_hash[:24],
        )
        MarketFactorValueStore(store_root).append_factor_values(rows, identity_record=record, calendar=slot.calendar)

    eval_dir = tmp_path / 'market_eval'
    results_db = tmp_path / 'market_results.duckdb'
    json_out = tmp_path / 'market_dry.json'
    config = {
        'slot': str(slot_path),
        'slot_db': str(db_path),
        'factor_store_root': str(store_root),
        'factor_id': 'alpha',
        'analysis_mode': 'time_series',
        'frequency': '1d',
        'horizons': [1],
        'start_date': '2026-01-05',
        'end_date': '2026-01-09',
    }
    extra = [
        '--market-db', profile.db_id,
        '--output-dir', str(eval_dir),
        '--json-out', str(json_out),
        '--results-db', str(results_db),
    ]
    dry_payload = run_cli(tmp_path, config, '--dry-run', *extra)
    assert dry_payload['ok'] is True
    assert dry_payload['exit_code'] == 0
    assert dry_payload['command']['mode'] == 'dry_run'
    assert dry_payload['metrics']['market_db'] == market_db_identity(profile)
    assert dry_payload['metrics']['planned_results_db'] == str(results_db.resolve())
    assert json.loads(json_out.read_text(encoding='utf-8')) == dry_payload
    assert not eval_dir.exists()
    assert not results_db.exists()

    live_payload = run_cli(tmp_path, config, *extra)
    read_outputs(live_payload)
    assert live_payload['metrics']['results_db']['status'] == 'inserted'
    assert (eval_dir / 'summary.json').is_file()
    assert results_db.is_file()


@pytest.fixture(scope='module')
def _futures_slot_cli_fixture(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    from dataclasses import asdict
    import duckdb
    from slots.cn_futures import build_cn_futures_slot
    from slots.global_futures import build_global_futures_slot
    from test_slot_futures import _populate
    from utils.bars.futures_roll import build_roll_schedule

    specs = {
        'cn_futures': (build_cn_futures_slot, 'RB', 'SHFE', ['2026-02', '2026-03'], None, None),
        'global_futures': (
            build_global_futures_slot,
            'NQ',
            'CME',
            ['2026-03-20', '2026-06-18'],
            'CME Globex Equity',
            'NYSE',
        ),
    }
    provider = request.param
    builder, root, exchange, expiries, calendar_id, reference = specs[provider]
    sub = tmp_path_factory.mktemp(f'ts_futures_{provider}')
    db_path = sub / f'{provider}.duckdb'
    with duckdb.connect(str(db_path), config={'threads': 1}) as conn:
        _populate(
            conn,
            root=root,
            exchange=exchange,
            start='2026-01-05',
            end='2026-01-09',
            expiries=expiries,
            calendar_id=calendar_id,
            reference=reference,
        )
        build_roll_schedule(conn, product_roots=[root], start='2026-01-06', end='2026-01-09')
        slot = builder(conn, product_root=root, start='2026-01-05', end='2026-01-09')
        assert len(slot.universe.specs) == 2
        exec_prof = asdict(slot.microstructure.execution_profile)
        cal_tz = slot.calendar.timezone

    cal_opts: dict[str, object] = {'start': '2026-01-05', 'end': '2026-01-09'}
    if calendar_id is not None:
        cal_opts['calendar_id'] = calendar_id
        cal_opts['timezone'] = cal_tz
    slot_path = sub / f'{provider}_slot.json'
    slot_path.write_text(
        json.dumps({
            'schema_version': 1,
            'slot_id': provider,
            'calendar': {'provider': provider, 'options': cal_opts},
            'bar_feed': {'provider': provider, 'options': {'product_root': root}},
            'universe': {'provider': provider},
            'aux_features': {'provider': provider},
            'microstructure': {'provider': provider},
            'execution_profile': exec_prof,
        }),
        encoding='utf-8',
    )
    factor_path = sub / f'{provider}_factor.py'
    factor_path.write_text(
        'import pandas as pd\n'
        'from utils.factor_base import FactorBase\n\n'
        'class FuturesProbeFactor(FactorBase):\n'
        '    CAUSAL_VECTORIZED = False\n\n'
        '    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n'
        '        vals = self.session_rolling(data, "close", 2, min_periods=1, within_session=False)\n'
        '        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)\n',
        encoding='utf-8',
    )
    return {
        'builder': builder,
        'root': root,
        'db_path': db_path,
        'slot_path': slot_path,
        'factor_path': factor_path,
    }


@pytest.mark.parametrize('_futures_slot_cli_fixture', ['cn_futures', 'global_futures'], indirect=True)
def test_futures_slot_default_instruments_and_static_parity(
    _futures_slot_cli_fixture: dict[str, object],
) -> None:
    """Spec-First C1/C2: _default_slot_instruments prefers bar_feed.root over specs (<2s unit)."""
    from types import SimpleNamespace
    import duckdb
    from tools.agent_harness.time_series_analysis import _default_slot_instruments

    root = str(_futures_slot_cli_fixture['root'])
    builder = _futures_slot_cli_fixture['builder']
    with duckdb.connect(str(_futures_slot_cli_fixture['db_path']), read_only=True, config={'threads': 1}) as conn:
        slot = builder(conn, product_root=root, start='2026-01-05', end='2026-01-09')
        assert len(slot.universe.specs) == 2
        assert slot.bar_feed.root == root
        assert _default_slot_instruments(slot) == [root]

    declarative_specs_only = SimpleNamespace(
        universe=SimpleNamespace(static=None, specs={'CL': {}, 'NG': {}}),
        bar_feed=SimpleNamespace(root=None),
    )
    assert _default_slot_instruments(declarative_specs_only) == ['CL', 'NG']


@pytest.mark.slow
@pytest.mark.parametrize('_futures_slot_cli_fixture', ['cn_futures', 'global_futures'], indirect=True)
def test_futures_slot_cli_omits_instruments_resolves_product_root(
    tmp_path: Path,
    _futures_slot_cli_fixture: dict[str, object],
) -> None:
    """Spec-First C1/C2: time-series-analysis resolves [root] when futures instruments omitted."""
    root = str(_futures_slot_cli_fixture['root'])
    config = {
        'slot': str(_futures_slot_cli_fixture['slot_path']),
        'slot_db': str(_futures_slot_cli_fixture['db_path']),
        'factor_file': str(_futures_slot_cli_fixture['factor_path']),
        'analysis_mode': 'time_series',
        'frequency': '1d',
        'start_date': '2026-01-06',
        'end_date': '2026-01-09',
        'horizons': [1],
        'n_quantiles': 2,
        'min_ic_samples': 2,
        'min_cross_section_size': 1,
    }
    payload = run_cli(tmp_path, config)
    labels, _, _, summary = read_outputs(payload)
    assert labels['instrument_id'].unique().tolist() == [root]
    assert summary['analysis_mode'] == 'time_series'


def test_time_series_output_dir_isolates_repo_root_and_preserves_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First C1/C2/C3: explicit --output-dir isolates repo root unless --output-root/env is set."""
    from tools.agent_harness import cli, runner

    fake_repo = (tmp_path / 'repo').resolve()
    fake_repo.mkdir()
    data_dir = (tmp_path / 'data').resolve()
    data_dir.mkdir()
    bars_path, _ = nq_bars(data_dir)
    cfg_path = data_dir / 'config.json'
    cfg_path.write_text(json.dumps(base_config(bars_path)), encoding='utf-8')

    monkeypatch.setattr(runner, 'REPO_ROOT', fake_repo)
    monkeypatch.setattr(runner, 'DEFAULT_OUTPUT_ROOT', fake_repo / 'outputs' / 'agent_harness')
    existing_py = os.environ.get('PYTHONPATH', '')
    monkeypatch.setenv('PYTHONPATH', f'{ROOT}{os.pathsep}{existing_py}' if existing_py else str(ROOT))
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)
    monkeypatch.delenv('TASK_MANAGER_ROOT', raising=False)
    monkeypatch.chdir(fake_repo)

    # C1: --output-dir without --output-root / QUANTATION_OUTPUTS_DIR writes nothing to repo root.
    eval_dir = (tmp_path / 'isolated_eval').resolve()
    args_c1 = cli.build_parser().parse_args([
        'time-series-analysis', '--config', str(cfg_path), '--output-dir', str(eval_dir),
    ])
    res_c1 = cli._handle_time_series_analysis(args_c1)
    assert res_c1.ok is True, res_c1.error
    assert (eval_dir / 'summary.json').is_file()
    isolated_side = tmp_path / '.isolated_eval.harness'
    assert res_c1.output_dir.resolve().is_relative_to(isolated_side / 'agent_harness')
    assert (isolated_side / 'cache').exists()
    for repo_dir in ('outputs', 'tmp', 'cache'):
        assert not (fake_repo / repo_dir).exists()

    # C2: omitting --output-dir keeps default outputs/agent_harness layout.
    args_c2 = cli.build_parser().parse_args([
        'time-series-analysis', '--config', str(cfg_path), '--dry-run',
    ])
    res_c2 = cli._handle_time_series_analysis(args_c2)
    assert res_c2.ok is True
    assert res_c2.output_dir.resolve().is_relative_to(fake_repo / 'outputs' / 'agent_harness' / 'time-series-analysis')

    # C3: explicit --output-root and QUANTATION_OUTPUTS_DIR take precedence; overlap guards still reject.
    explicit_root = (tmp_path / 'explicit_root').resolve()
    args_c3_root = cli.build_parser().parse_args([
        'time-series-analysis', '--config', str(cfg_path),
        '--output-dir', str(eval_dir), '--output-root', str(explicit_root), '--dry-run',
    ])
    res_c3_root = cli._handle_time_series_analysis(args_c3_root)
    assert res_c3_root.output_dir.resolve().is_relative_to(explicit_root / 'time-series-analysis')

    env_outputs = (tmp_path / 'env_outputs').resolve()
    monkeypatch.setenv('QUANTATION_OUTPUTS_DIR', str(env_outputs))
    args_c3_env = cli.build_parser().parse_args([
        'time-series-analysis', '--config', str(cfg_path),
        '--output-dir', str(eval_dir), '--dry-run',
    ])
    res_c3_env = cli._handle_time_series_analysis(args_c3_env)
    assert res_c3_env.output_dir.resolve().is_relative_to(env_outputs / 'agent_harness' / 'time-series-analysis')
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)

    overlap_db = cli.build_parser().parse_args([
        'time-series-analysis', '--config', str(cfg_path),
        '--output-dir', str(eval_dir), '--results-db', str(eval_dir / 'summary.json'),
    ])
    res_db = cli._handle_time_series_analysis(overlap_db)
    assert res_db.exit_code == 2 and res_db.error['code'] == 'bar_evaluation_store_precondition_failed'

    overlap_json = cli.build_parser().parse_args([
        'time-series-analysis', '--config', str(cfg_path),
        '--output-dir', str(eval_dir), '--json-out', str(eval_dir / 'summary.json'),
    ])
    res_json = cli._handle_time_series_analysis(overlap_json)
    assert res_json.exit_code == 2 and res_json.error['code'] == 'time_series_precondition_failed'


def test_invalid_explicit_output_path_is_structured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Gate 1 B2: unresolvable --output-dir returns structured JSON exit_code=2 without repo writes."""
    from tools.agent_harness import cli, runner

    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(runner, 'REPO_ROOT', repo)
    monkeypatch.setattr(runner, 'DEFAULT_OUTPUT_ROOT', repo / 'outputs' / 'agent_harness')
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)
    monkeypatch.chdir(repo)
    rc = cli.main(['time-series-analysis', '--output-dir', '~nere1869reviewnonexistentuser/out', '--dry-run'])
    captured = capsys.readouterr()
    assert rc == 2 and json.loads(captured.out)['exit_code'] == 2
    assert captured.err == ''
    assert not (repo / 'outputs').exists()


def test_writable_output_with_readonly_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 1 B3: writable --output-dir with read-only parent falls back inside output-dir."""
    from tools.agent_harness import cli, runner

    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(runner, 'REPO_ROOT', repo)
    monkeypatch.setattr(runner, 'DEFAULT_OUTPUT_ROOT', repo / 'outputs' / 'agent_harness')
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)
    monkeypatch.chdir(repo)
    out = tmp_path / 'mount' / 'out'
    out.mkdir(parents=True)
    out.parent.chmod(0o555)
    try:
        args = cli.build_parser().parse_args(
            ['time-series-analysis', '--output-dir', str(out), '--dry-run'],
        )
        result = cli._handle_time_series_analysis(args)
        assert result.ok and result.exit_code == 0
        assert (result.output_dir / 'summary.json').is_file()
        assert not (repo / 'outputs').exists()
    finally:
        out.parent.chmod(0o755)


def test_writable_output_with_occupied_metadata_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 1 B3: occupied sibling falls back inside writable --output-dir without touching sibling."""
    from tools.agent_harness import cli, runner

    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(runner, 'REPO_ROOT', repo)
    monkeypatch.setattr(runner, 'DEFAULT_OUTPUT_ROOT', repo / 'outputs' / 'agent_harness')
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)
    monkeypatch.chdir(repo)
    out = tmp_path / 'out'
    out.mkdir()
    sibling = out.parent / '.out.harness'
    sibling.write_text('existing user file', encoding='utf-8')
    args = cli.build_parser().parse_args(
        ['time-series-analysis', '--output-dir', str(out), '--dry-run'],
    )
    result = cli._handle_time_series_analysis(args)
    assert result.ok and result.exit_code == 0
    assert result.output_dir.resolve().is_relative_to(out / '.harness' / 'agent_harness')
    assert (result.output_dir / 'summary.json').is_file()
    assert sibling.read_text(encoding='utf-8') == 'existing user file'
    assert not (repo / 'outputs').exists()


@pytest.mark.parametrize('variant', ['both_occupied', 'missing_target_occupied_sibling'])
def test_unusable_metadata_paths_reject_with_precondition_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], variant: str,
) -> None:
    """Leader B3 ruling: when both sibling and nested metadata paths are unusable, fail closed."""
    from tools.agent_harness import cli, runner

    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(runner, 'REPO_ROOT', repo)
    monkeypatch.setattr(runner, 'DEFAULT_OUTPUT_ROOT', repo / 'outputs' / 'agent_harness')
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)
    monkeypatch.chdir(repo)

    out = tmp_path / 'out'
    sibling = out.parent / '.out.harness'
    sibling.write_text('existing sibling file', encoding='utf-8')
    if variant == 'both_occupied':
        out.mkdir()
        (out / '.harness').write_text('existing nested file', encoding='utf-8')

    rc = cli.main(['time-series-analysis', '--output-dir', str(out), '--dry-run'])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc == 2 and payload['exit_code'] == 2
    assert payload['error']['code'] == 'time_series_precondition_failed'
    assert captured.err == ''
    assert sibling.read_text(encoding='utf-8') == 'existing sibling file'
    if variant == 'both_occupied':
        assert (out / '.harness').read_text(encoding='utf-8') == 'existing nested file'
    else:
        assert not out.exists()
    assert not (repo / 'outputs').exists()


@pytest.mark.parametrize('mode', ['explicit_output_root', 'public_output_dir', 'public_pkg_install_output_dir'])
def test_time_series_output_root_and_public_output_dir_isolate_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """Spec-First C2: explicit --output-root and public --output-dir never pollute repo or cwd."""
    from contextlib import ExitStack
    from tools.agent_harness import cli, runner

    fake_repo = (tmp_path / 'repo').resolve()
    fake_repo.mkdir()
    data_dir = (tmp_path / 'data').resolve()
    data_dir.mkdir()
    bars_path, _ = nq_bars(data_dir)
    cfg_path = data_dir / 'config.json'
    cfg_path.write_text(json.dumps(base_config(bars_path)), encoding='utf-8')

    if mode == 'public_pkg_install_output_dir':
        pkg_root = (tmp_path / 'site-packages' / 'alphakiln').resolve()
        pkg_root.mkdir(parents=True)
        monkeypatch.setattr(runner, 'REPO_ROOT', pkg_root)
    else:
        monkeypatch.setattr(runner, 'REPO_ROOT', fake_repo)
    monkeypatch.setattr(runner, 'DEFAULT_OUTPUT_ROOT', fake_repo / 'outputs' / 'agent_harness')
    existing_py = os.environ.get('PYTHONPATH', '')
    monkeypatch.setenv('PYTHONPATH', f'{ROOT}{os.pathsep}{existing_py}' if existing_py else str(ROOT))
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)
    monkeypatch.delenv('TASK_MANAGER_ROOT', raising=False)
    monkeypatch.chdir(fake_repo)

    eval_dir = (tmp_path / f'eval_{mode}').resolve()
    argv = ['time-series-analysis', '--config', str(cfg_path), '--output-dir', str(eval_dir)]
    if mode == 'explicit_output_root':
        explicit_root = (tmp_path / 'explicit_root').resolve()
        argv.extend(['--output-root', str(explicit_root)])
        args = cli.build_parser().parse_args(argv)
        res = cli._handle_time_series_analysis(args)
        assert res.ok is True, res.error
        assert res.output_dir.resolve().is_relative_to(explicit_root / 'time-series-analysis')
        assert (explicit_root / 'cache').exists()
    else:
        args = cli.build_parser(public_bar_cli=True).parse_args(argv)
        with ExitStack() as public_output:
            res = cli._handle_time_series_analysis(args, public_output=public_output)
        assert res.ok is True, res.error
        isolated_side = tmp_path / f'.eval_{mode}.harness'
        assert res.output_dir.resolve().is_relative_to(isolated_side / 'agent_harness')
        assert (isolated_side / 'cache').exists()
        # Overwrite protection still blocks existing output directory without --overwrite.
        args_dup = cli.build_parser(public_bar_cli=True).parse_args(argv)
        with ExitStack() as public_output:
            dup_res = cli._handle_time_series_analysis(args_dup, public_output=public_output)
        assert dup_res.exit_code == cli.EXIT_PRECONDITION

    assert (eval_dir / 'summary.json').is_file()
    for name in ('outputs', 'tmp', 'cache'):
        assert not (fake_repo / name).exists()


@pytest.mark.parametrize(
    'case',
    [
        'config_dir_only',
        'collision_prefers_config_dir',
        'legacy_cwd_fallback_warns',
        'missing_reports_config_dir',
        'workspace_prefix',
        'tilde_and_abs',
        'inline_slot_base_dir_fallback',
        'no_config_dir_backward_compat',
        'jq_ashare_local_preserved',
        'continuous_futures_db',
    ],
)
def test_resolve_public_config_paths_rules_and_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, case: str,
) -> None:
    """Spec-First: config_dir priority, CWD fallback, @workspace/, and legacy signature compat."""
    import logging
    from tools.agent_harness import runner
    from tools.agent_harness.handlers.time_series import _resolve_public_config_paths

    caller = (tmp_path / 'caller').resolve()
    cfg_dir = (tmp_path / 'exp').resolve()
    ws_root = (tmp_path / 'ws').resolve()
    for d in (caller, cfg_dir, ws_root / 'config'):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(caller)
    monkeypatch.setattr(runner, 'REPO_ROOT', ws_root)

    if case == 'config_dir_only':
        target = cfg_dir / 'data' / 'bars.csv'
        target.parent.mkdir()
        target.write_text('x', encoding='utf-8')
        cfg = {'bars_csv': 'data/bars.csv'}
        _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['bars_csv'] == str(target.resolve())
    elif case == 'collision_prefers_config_dir':
        (caller / 'bars.csv').write_text('caller', encoding='utf-8')
        (cfg_dir / 'bars.csv').write_text('cfg', encoding='utf-8')
        cfg = {'bars_csv': 'bars.csv'}
        _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['bars_csv'] == str((cfg_dir / 'bars.csv').resolve())
    elif case == 'legacy_cwd_fallback_warns':
        legacy = caller / 'examples' / 'slot.yaml'
        legacy.parent.mkdir()
        legacy.write_text('{}', encoding='utf-8')
        cfg = {'slot_config': 'examples/slot.yaml'}
        with caplog.at_level(logging.WARNING, logger='tools.agent_harness.handlers.time_series'):
            _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['slot_config'] == str(legacy.resolve())
        assert 'falling back to CWD path' in caplog.text
    elif case == 'missing_reports_config_dir':
        cfg = {'bars_csv': 'missing/bars.csv'}
        _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['bars_csv'] == str((cfg_dir / 'missing' / 'bars.csv').resolve())
    elif case == 'workspace_prefix':
        ov = ws_root / 'config' / 'calendar_overrides.json'
        ov.write_text('{}', encoding='utf-8')
        cfg = {'calendar_overrides_path': '@workspace/config/calendar_overrides.json'}
        _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['calendar_overrides_path'] == str(ov.resolve())
    elif case == 'tilde_and_abs':
        fake_home = tmp_path / 'home'
        fake_home.mkdir()
        monkeypatch.setenv('HOME', str(fake_home))
        abs_f = (tmp_path / 'abs.csv').resolve()
        cfg = {'bars_csv': '~/rel.csv', 'factors_csv': str(abs_f)}
        _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['bars_csv'] == str((fake_home / 'rel.csv').resolve())
        assert cfg['factors_csv'] == str(abs_f)
    elif case == 'inline_slot_base_dir_fallback':
        cfg_with_dir = {'slot': {'slot_id': 'inline'}}
        _resolve_public_config_paths(cfg_with_dir, config_dir=cfg_dir)
        assert cfg_with_dir['slot_base_dir'] == str(cfg_dir)
        cfg_no_dir = {'slot_config': {'slot_id': 'inline'}}
        _resolve_public_config_paths(cfg_no_dir)
        assert cfg_no_dir['slot_base_dir'] == str(caller)
    elif case == 'no_config_dir_backward_compat':
        cfg = {'bars_csv': 'bars.csv'}
        _resolve_public_config_paths(cfg)
        assert cfg['bars_csv'] == str((caller / 'bars.csv').resolve())
    elif case == 'jq_ashare_local_preserved':
        cfg = {'slot': 'jq_ashare_local', 'slot_config': 'jq_ashare_local'}
        _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['slot'] == 'jq_ashare_local'
        assert cfg['slot_config'] == 'jq_ashare_local'
    else:
        db = cfg_dir / 'fut.duckdb'
        db.write_text('', encoding='utf-8')
        cfg = {'continuous_futures': {'db': 'fut.duckdb', 'adjust': 'none'}}
        _resolve_public_config_paths(cfg, config_dir=cfg_dir)
        assert cfg['continuous_futures']['db'] == str(db.resolve())


@pytest.mark.parametrize(
    'bad_ref',
    [
        '@workspace/../../etc/passwd',
        '@workspace//etc/passwd',
        '@workspace/config/../../etc/passwd',
        '@workspace/a\\b',
        '@workspace/a\x00b',
        '@workspace/symlink_escape.json',
    ],
)
def test_resolve_public_config_paths_rejects_workspace_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_ref: str,
) -> None:
    """Spec-First #4: @workspace/ rejects '..' traversal and escaping symlinks."""
    from tools.agent_harness import runner
    from tools.agent_harness.handlers.time_series import _resolve_public_config_paths

    ws_root = (tmp_path / 'ws').resolve()
    ws_root.mkdir()
    outside = (tmp_path / 'outside.json').resolve()
    outside.write_text('{}', encoding='utf-8')
    (ws_root / 'symlink_escape.json').symlink_to(outside)
    monkeypatch.setattr(runner, 'REPO_ROOT', ws_root)

    with pytest.raises(ValueError):
        _resolve_public_config_paths({'calendar_overrides_path': bad_ref}, config_dir=tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(
    'scenario',
    [
        'cwd_isolated_bars_csv',
        'collision_config_dir_wins',
        'legacy_cwd_fallback',
        'workspace_calendar_overrides',
        'workspace_traversal_rejected',
        'cli_flags_stay_cwd_relative',
    ],
)
def test_time_series_cli_config_dir_precedence_and_cli_cwd_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, scenario: str,
) -> None:
    """Spec-First #1-#5: end-to-end Bar CLI path resolution from arbitrary CWD."""
    import logging
    from tools.agent_harness import cli, runner

    caller = (tmp_path / 'caller').resolve()
    exp_dir = (tmp_path / 'exp').resolve()
    ws_root = (tmp_path / 'ws').resolve()
    for d in (caller, exp_dir, ws_root / 'config'):
        d.mkdir(parents=True, exist_ok=True)

    def _write_bars(path: Path, base_price: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        times = pd.date_range('2024-01-08T00:00:00Z', periods=6, freq='1h')
        pd.DataFrame({
            'timestamp_utc': times,
            'instrument_id': 'BTC',
            'frequency': '1h',
            'open': base_price,
            'high': base_price + 1.0,
            'low': base_price - 1.0,
            'close': base_price + np.arange(6, dtype=float),
            'volume': 10.0,
            'source': 'fixture',
            'data_version': 'v1',
            'factor_value': np.arange(6, dtype=float),
        }).to_csv(path, index=False)

    existing_py = os.environ.get('PYTHONPATH', '')
    monkeypatch.setenv('PYTHONPATH', f'{ROOT}{os.pathsep}{existing_py}' if existing_py else str(ROOT))
    monkeypatch.setattr(runner, 'REPO_ROOT', ws_root)
    monkeypatch.setattr(runner, 'DEFAULT_OUTPUT_ROOT', ws_root / 'outputs' / 'agent_harness')
    monkeypatch.delenv('QUANTATION_OUTPUTS_DIR', raising=False)
    monkeypatch.chdir(caller)

    cfg: dict = {
        'analysis_mode': 'time_series',
        'bars_csv': 'data/bars.csv',
        'calendar': '24/7',
        'view': 'ETH',
        'start_date': '2024-01-08',
        'end_date': '2024-01-08',
        'horizons': [1],
        'n_quantiles': 2,
        'min_ic_samples': 2,
    }
    extra: list[str] = ['--output-root', str(tmp_path / 'harness')]
    if scenario == 'cwd_isolated_bars_csv':
        _write_bars(exp_dir / 'data' / 'bars.csv', 50.0)
    elif scenario == 'collision_config_dir_wins':
        cfg['bars_csv'] = 'bars.csv'
        _write_bars(caller / 'bars.csv', 10.0)
        _write_bars(exp_dir / 'bars.csv', 200.0)
    elif scenario == 'legacy_cwd_fallback':
        cfg['bars_csv'] = 'legacy/bars.csv'
        _write_bars(caller / 'legacy' / 'bars.csv', 30.0)
    elif scenario == 'workspace_calendar_overrides':
        _write_bars(exp_dir / 'data' / 'bars.csv', 40.0)
        (ws_root / 'config' / 'calendar_overrides.json').write_text(
            json.dumps({'schema_version': 1, 'calendars': {}}), encoding='utf-8',
        )
        cfg['calendar_overrides_path'] = '@workspace/config/calendar_overrides.json'
    elif scenario == 'workspace_traversal_rejected':
        _write_bars(exp_dir / 'data' / 'bars.csv', 40.0)
        cfg['calendar_overrides_path'] = '@workspace/../../etc/passwd'
    else:
        _write_bars(exp_dir / 'data' / 'bars.csv', 60.0)
        extra = [
            '--output-dir', 'out/run1',
            '--results-db', 'eval.duckdb',
            '--output-root', 'h_root',
        ]

    cfg_path = exp_dir / 'cfg.json'
    cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
    args = cli.build_parser().parse_args(['time-series-analysis', '--config', str(cfg_path), *extra])
    with caplog.at_level(logging.WARNING, logger='tools.agent_harness.handlers.time_series'):
        res = cli._handle_time_series_analysis(args)

    if scenario == 'workspace_traversal_rejected':
        assert res.ok is False and res.exit_code == 2
        assert res.error['code'] == 'time_series_precondition_failed'
        return

    assert res.ok is True, res.error
    if scenario == 'collision_config_dir_wins':
        labels = pd.read_csv(next(item['path'] for item in res.artifacts if item['artifact_type'] == 'per_bar_labels'))
        assert labels['entry_price'].dropna().unique().tolist() == [200.0]
    elif scenario == 'legacy_cwd_fallback':
        assert 'falling back to CWD path' in caplog.text
    elif scenario == 'cli_flags_stay_cwd_relative':
        assert (caller / 'out' / 'run1' / 'summary.json').is_file()
        assert (caller / 'eval.duckdb').is_file()
        assert res.output_dir.resolve().is_relative_to(caller / 'h_root' / 'time-series-analysis')
        assert not (exp_dir / 'out').exists()
        assert not (exp_dir / 'eval.duckdb').exists()


@pytest.mark.parametrize('backend', ['local', 'remote'])
def test_ts_relative_cli_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    """Gate 1 B1: relative TS CLI --config / --factor resolve from CWD inside repo subdirs."""
    from tools.agent_harness import cli, runner
    from tools.agent_harness.handlers.time_series import _build_ts_effective_config, _resolve_public_config_paths

    root = tmp_path.resolve()
    caller = root / 'caller'
    caller.mkdir()
    for base in (root, caller):
        (base / 'cfg.json').write_text('{"bars_csv":"bars.csv"}', encoding='utf-8')
        (base / 'bars.csv').write_text('fixture', encoding='utf-8')
        (base / 'factor.py').write_text('# fixture\n', encoding='utf-8')
    monkeypatch.setattr(runner, 'REPO_ROOT', root)
    monkeypatch.setattr(runner, 'PACKAGE_ROOT', root)
    monkeypatch.chdir(caller)
    args = cli.build_parser().parse_args(['time-series-analysis', '--config', 'cfg.json', '--factor', 'factor.py'])
    if backend == 'local':
        path, cfg, err, _ = _build_ts_effective_config(args)
        assert err is None and path == caller / 'cfg.json'
        _resolve_public_config_paths(cfg, config_dir=path.parent)
        assert cfg['bars_csv'] == str(caller / 'bars.csv')
        assert cfg['factor_file'] == str(caller / 'factor.py')
    else:
        from tools.agent_harness.handlers.remote import _is_routed_ts, _preflight_audit_raw_inputs, maybe_dispatch_remote
        from tools.remote import ALPHAKILN_CONFIG_ENV_VAR, REMOTE_DISABLE_ENV_VAR

        a = _preflight_audit_raw_inputs(args)
        assert (a['cli:config'], a['cfg:bars_csv'], a['cli:factor']) == tuple(
            caller / n for n in ('cfg.json', 'bars.csv', 'factor.py')
        )
        (root / 'sfa_ts.json').write_text('{"analysis_mode":"cross_sectional"}', encoding='utf-8')
        (caller / 'sfa_ts.json').write_text(
            '{"analysis_mode":"time_series","remote":{"disabled":true}}', encoding='utf-8',
        )
        sfa_args = cli.build_parser().parse_args(
            ['single-factor-analysis', '--analysis-mode', 'time_series', '--config', 'sfa_ts.json', '--executor', 'colab'],
        )
        assert _is_routed_ts(sfa_args) is True
        monkeypatch.setenv('HOME', str(tmp_path / 'home'))
        monkeypatch.delenv(REMOTE_DISABLE_ENV_VAR, raising=False)
        monkeypatch.delenv(ALPHAKILN_CONFIG_ENV_VAR, raising=False)
        res = maybe_dispatch_remote(sfa_args)
        assert res is not None and res.ok is False and res.error['code'] == 'remote_execution_disabled'


@pytest.mark.parametrize(
    ('case', 'expected_route', 'expected_base'),
    [
        ('caller_daily_root_daily', 'daily', 'root'),
        ('caller_ts_root_daily', 'daily', 'root'),
        ('caller_daily_root_ts', 'ts', 'root'),
        ('caller_missing_root_ts', 'ts', 'root'),
        ('caller_missing_root_daily', 'daily', 'root'),
        ('explicit_ts_flag_caller_ts_root_daily', 'ts', 'caller'),
    ],
)
def test_sfa_alias_route_matches_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, expected_route: str, expected_base: str,
) -> None:
    """Gate 1 B2/B3: non-explicit SFA preserves REPO_ROOT; explicit TS CLI uses CWD."""
    from tools.agent_harness import cli, runner
    from tools.agent_harness.handlers import analysis, remote, time_series

    root = tmp_path.resolve()
    caller = root / 'caller'
    caller.mkdir()
    daily_payload = lambda year: json.dumps({
        'analysis_mode': 'cross_sectional',
        'start_date': f'{year}-01-01',
        'end_date': f'{year}-01-03',
    })
    if case == 'caller_daily_root_daily':
        (root / 'cfg.json').write_text(daily_payload(2022), encoding='utf-8')
        (caller / 'cfg.json').write_text(daily_payload(2023), encoding='utf-8')
    elif case in ('caller_ts_root_daily', 'explicit_ts_flag_caller_ts_root_daily'):
        (root / 'cfg.json').write_text(daily_payload(2022), encoding='utf-8')
        (caller / 'cfg.json').write_text('{"analysis_mode":"time_series"}', encoding='utf-8')
    elif case == 'caller_daily_root_ts':
        (root / 'cfg.json').write_text('{"analysis_mode":"time_series"}', encoding='utf-8')
        (caller / 'cfg.json').write_text(daily_payload(2023), encoding='utf-8')
    elif case == 'caller_missing_root_ts':
        (root / 'cfg.json').write_text('{"analysis_mode":"time_series"}', encoding='utf-8')
    else:
        (root / 'cfg.json').write_text(daily_payload(2022), encoding='utf-8')

    expected_cfg = (caller if expected_base == 'caller' else root) / 'cfg.json'
    monkeypatch.setattr(runner, 'REPO_ROOT', root)
    monkeypatch.setattr(runner, 'PACKAGE_ROOT', root)
    monkeypatch.chdir(caller)
    extra_flags = ['--analysis-mode', 'time_series'] if case == 'explicit_ts_flag_caller_ts_root_daily' else []
    args = cli.build_parser().parse_args([
        'single-factor-analysis', *extra_flags, '--config', 'cfg.json', '--dry-run', '--output-root', str(tmp_path / 'out'),
    ])

    assert remote._is_routed_ts(args) is (expected_route == 'ts')
    audited = remote._preflight_audit_raw_inputs(args)
    assert audited['cli:config'] == expected_cfg

    seen: dict[str, str] = {}
    if expected_route == 'ts':
        def _ts_stub(routed_args):
            seen['ts_cfg'] = str(time_series._resolve_ts_cli_path(routed_args.config))
            return 'ts'

        monkeypatch.setattr(time_series, '_handle_time_series_analysis', _ts_stub)
        monkeypatch.setattr(runner, '_output_dir', lambda *a, **kw: pytest.fail('local selected daily while remote classified TS'))
        assert analysis._handle_single_factor_analysis(args) == 'ts'
        assert seen['ts_cfg'] == str(expected_cfg)
    else:
        monkeypatch.setattr(
            time_series, '_handle_time_series_analysis',
            lambda *a, **kw: pytest.fail('local selected TS while remote classified daily'),
        )
        res = analysis._handle_single_factor_analysis(args)
        assert res.ok is True
        cmd = res.command
        local = (runner._subprocess_cwd() / cmd[cmd.index('--config') + 1]).resolve()
        assert (local, audited['cli:config']) == (expected_cfg, expected_cfg)
