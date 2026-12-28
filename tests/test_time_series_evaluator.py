"""Synthetic, hand-computed Bar evaluations and publication boundaries."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.time_series import (
    BarCrossSectionalEvaluator, BarReturnLabeler, ContractValidationError,
    EXCLUSION_PRIORITY, RESULT_SCHEMA_VERSION, ResultIdentity, TimeSeriesEvaluator, evaluate_bars,
    read_bar_csv, read_factor_csv, write_evaluation_artifacts,
)
from backtest_and_analysis.time_series.labels import LABEL_COLUMNS
from utils.session_calendar import SessionCalendar


T = pd.Timestamp('2026-12-01T14:30Z')


def labels(factors, returns=None, instrument='A', horizon=1):
    n = len(factors)
    times = pd.date_range(T, periods=n, freq='1min')
    returns = np.asarray(factors if returns is None else returns, dtype=float)
    return pd.DataFrame(dict(
        instrument_id=instrument, frequency='1min', entry_offset_bars=1,
        horizon_bars=horizon, signal_timestamp=times,
        signal_available_at=times + pd.Timedelta('1min'),
        entry_timestamp=times + pd.Timedelta('1min'),
        exit_bar_timestamp=times + pd.Timedelta(minutes=horizon),
        exit_timestamp=times + pd.Timedelta(minutes=horizon + 1),
        entry_price=100., exit_price=100. + returns, price_change_points=returns,
        return_pct=returns, status='valid', exclusion_reason=None,
        factor_value=np.asarray(factors, dtype=float)))


def ts(frame, **kwargs):
    return TimeSeriesEvaluator(analysis_mode='time_series', **kwargs).evaluate(frame)


def cs(frame, **kwargs):
    return BarCrossSectionalEvaluator(analysis_mode='cross_sectional', **kwargs).evaluate(frame)


def instrument_row(result):
    return result.ic_by_horizon.query("scope == 'per_instrument'").iloc[0]


@pytest.mark.parametrize('sign', [1, -1])
def test_monotonic_ic_and_nonoverlapping_sampling(sign):
    frame = labels(np.arange(1, 31), sign * np.arange(1, 31), horizon=5)
    result = ts(frame.sample(frac=1, random_state=7))
    row = instrument_row(result)
    assert row.spearman_ic == pytest.approx(sign)
    assert row.non_overlapping_ic == pytest.approx(sign)
    assert row.valid_count == 30 and row.non_overlapping_count == 6
    assert row.ic_status == row.non_overlapping_status == 'ok'
    assert result.quantile_stats.descriptive_only.all()
    assert result.quantile_stats.quantile_scope.eq('full_sample_descriptive_only').all()


def test_sampling_precedes_valid_filter_and_counts_all_reasons():
    frame = labels(np.arange(30), horizon=5)
    for i, reason in enumerate(EXCLUSION_PRIORITY):
        frame.loc[i, ['status', 'exclusion_reason']] = ['excluded', reason.value]
    row = instrument_row(ts(frame))
    assert row.non_overlapping_count == 5
    assert row.valid_count == 25 and row.excluded_count == 5
    assert list(row.exclusion_counts) == [r.value for r in EXCLUSION_PRIORITY]
    assert all(v == 1 for v in row.exclusion_counts.values())


def test_hand_computed_ties_and_multi_instrument_isolation():
    a = labels([1, 1, 3, 4], [1, 3, 2, 4])
    assert instrument_row(ts(a)).spearman_ic == pytest.approx(3 / np.sqrt(4.5 * 5))
    frame = pd.concat([labels([1, 2, 3, 4]), labels([10, 20, 30, 40], [4, 3, 2, 1], 'B')])
    result = ts(frame)
    rows = result.ic_by_horizon.set_index('instrument_id')
    assert rows.loc['A', 'spearman_ic'] == pytest.approx(1)
    assert rows.loc['B', 'spearman_ic'] == pytest.approx(-1)
    summary = rows.loc['__ALL__']
    assert summary.mean_spearman_ic == pytest.approx(0)
    assert summary.median_spearman_ic == pytest.approx(0)
    assert summary.valid_instrument_count == 2 and summary.valid_count == 8


@pytest.mark.parametrize('values,status,actual', [
    ([1], 'insufficient_samples', 0), ([1, 1, 1], 'constant_factor', 0),
    ([0] * 9 + [1], 'unable_to_form_quantiles', 1),
])
def test_quantile_edge_status(values, status, actual):
    result = ts(labels(values), n_quantiles=5)
    row = instrument_row(result)
    assert row.quantile_status == status
    assert row.actual_quantiles == actual
    if row.actual_quantiles < 2:
        assert result.quantile_stats.empty


def test_reduced_quantiles_do_not_split_ties():
    values = [0] * 4 + [1] * 4 + [2] * 4
    frame = labels(values, np.arange(12))
    result = ts(frame, n_quantiles=5)
    row = instrument_row(result)
    assert row.quantile_status == 'reduced_quantiles'
    # All four zeros/ones stay in the bottom bin, all four twos in the top bin.
    assert result.quantile_stats.sample_count.tolist() == [8, 4]
    assert result.quantile_stats.mean_return_pct.tolist() == [3.5, 9.5]
    assert result.quantile_stats['quantile'].tolist() == [1, 2]


@pytest.mark.parametrize('factors,returns,status', [
    ([1, 2], [2, 1], 'insufficient_samples'),
    ([1, 1, 1], [1, 2, 3], 'constant_factor'),
    ([1, 2, 3], [1, 1, 1], 'constant_return'),
])
def test_uncomputable_ic_is_nan(factors, returns, status):
    row = instrument_row(ts(labels(factors, returns)))
    assert row.ic_status == status and np.isnan(row.spearman_ic)


def test_cross_sectional_ic_quantiles_and_time_aggregation():
    frame = pd.concat([labels([i, i], [i, 4-i], str(i)) for i in range(1, 4)])
    result = cs(frame, n_quantiles=2)
    row = result.ic_by_horizon.iloc[0]
    assert result.cross_sections.spearman_ic.tolist() == pytest.approx([1, -1])
    assert row.mean_ic == pytest.approx(0) and row.median_ic == pytest.approx(0)
    assert row.std_ic == pytest.approx(np.sqrt(2)) and row.icir == pytest.approx(0)
    assert row.positive_ic_ratio == .5
    assert row.valid_cross_sections == 2 and row.excluded_cross_sections == 0
    assert row.mean_valid_instruments == row.median_valid_instruments == 3
    q = result.quantile_stats.set_index('quantile')
    assert q.loc[1, 'mean_return_pct'] == pytest.approx(2)
    assert q.loc[1, 'median_return_pct'] == pytest.approx(2)
    assert q.loc[1, 'total_sample_count'] == 4
    assert q.loc[2, 'cross_section_count'] == 2
    assert not q.descriptive_only.any()


def test_bad_cross_sections_do_not_pollute_good_ones():
    frame = pd.concat([labels([i, 1, i], instrument=str(i)) for i in range(1, 4)], ignore_index=True)
    frame.loc[(frame.signal_timestamp == T + pd.Timedelta('2min')) & (frame.instrument_id != '1'),
              ['status', 'exclusion_reason']] = ['excluded', 'missing_bar']
    result = cs(frame)
    assert result.cross_sections.cs_status.tolist() == ['ok', 'constant_factor', 'insufficient_cross_section']
    row = result.ic_by_horizon.iloc[0]
    assert row.valid_cross_sections == 1 and row.mean_ic == pytest.approx(1)
    assert row.constant_factor_cross_section_count == row.insufficient_cross_section_count == 1
    assert np.isnan(row.std_ic) and np.isnan(row.icir)
    assert row.exclusion_counts['missing_bar'] == 2
    assert result.exclusion_summary['valid_count'] == 7


@pytest.mark.parametrize('mode', [None, '', 'auto', 7, ['time_series']])
def test_explicit_mode_required(mode):
    with pytest.raises(ContractValidationError, match='analysis_mode'):
        evaluate_bars(pd.DataFrame(), analysis_mode=mode)
    with pytest.raises(ContractValidationError, match='analysis_mode'):
        TimeSeriesEvaluator(analysis_mode=mode)


def test_single_instrument_cs_never_infers_time_series():
    result = cs(labels([1, 2, 3]))
    assert result.analysis_mode == 'cross_sectional'
    assert result.cross_sections.cs_status.eq('insufficient_cross_section').all()
    assert result.ic_by_horizon.iloc[0].ic_status == 'insufficient_cross_section'


@pytest.mark.parametrize('factory,param', [(TimeSeriesEvaluator, 'min_ic_samples'),
    (TimeSeriesEvaluator, 'n_quantiles'), (BarCrossSectionalEvaluator, 'min_cross_section_size')])
@pytest.mark.parametrize('value', [True, np.bool_(True), 1, 2.5, '3', None])
def test_integer_parameter_validation(factory, param, value):
    mode = 'time_series' if factory is TimeSeriesEvaluator else 'cross_sectional'
    with pytest.raises(ContractValidationError, match=param):
        factory(analysis_mode=mode, **{param: value})


@pytest.mark.parametrize('column', ['timestamp_utc', 'instrument_id'])
def test_factor_csv_aliases_and_ambiguity(tmp_path, column):
    alias = {'timestamp_utc': 'timestamp', 'instrument_id': 'symbol'}
    path = tmp_path / 'f.csv'
    frame = pd.DataFrame(dict(timestamp=['2026-12-01T14:30Z'], symbol=['000001'], factor_value=[2.]))
    frame.to_csv(path, index=False)
    actual = read_factor_csv(path)
    assert actual.instrument_id.tolist() == ['000001']
    assert actual.timestamp_utc.tolist() == [T]
    frame[column] = frame[alias[column]]
    frame.to_csv(path, index=False)
    with pytest.raises(ContractValidationError, match='ambiguous'):
        read_factor_csv(path)


def test_empty_embedded_factor_dtype_and_alias_utc(tmp_path):
    path = tmp_path / 'empty.csv'
    pd.DataFrame(columns=['timestamp_utc', 'instrument_id', 'frequency', 'open', 'high', 'low',
        'close', 'volume', 'source', 'data_version', 'factor_value']).to_csv(path, index=False)
    assert read_bar_csv(path).factor_value.dtype == np.dtype('float64')
    pd.DataFrame(dict(timestamp=['2026-12-01T14:30'], symbol=['A'], factor_value=[1.])).to_csv(path, index=False)
    with pytest.raises(ContractValidationError, match='UTC'):
        read_factor_csv(path)


@pytest.fixture
def evaluated():
    times = pd.date_range(T, periods=10, freq='1min')
    bars = pd.DataFrame(dict(timestamp_utc=times, instrument_id='000001', frequency='1min',
        open=100., high=120., low=90., close=np.arange(101., 111.), volume=1.,
        source='SYNTHETIC', data_version='v1', factor_value=np.arange(10.)))
    calendar = SessionCalendar('NQ', '2026-12-01', '2026-12-01')
    result = evaluate_bars(bars, labeler=BarReturnLabeler(calendar, horizons=[1, 5]), analysis_mode='time_series')
    identity = ResultIdentity('a'*64, {'bars.csv': 'b'*64}, calendar.calendar_hash, 'test', RESULT_SCHEMA_VERSION)
    return bars, result, identity


def test_factor_join_on_labels_and_bars(evaluated):
    bars, result, _ = evaluated
    factors = bars[['timestamp_utc', 'instrument_id', 'factor_value']].sample(frac=1, random_state=3)
    joined = TimeSeriesEvaluator(analysis_mode='time_series').evaluate(
        result.per_bar_labels.drop(columns='factor_value'), factors)
    pd.testing.assert_frame_equal(joined.per_bar_labels, result.per_bar_labels)
    other = evaluate_bars(bars.drop(columns='factor_value'), factors,
        labeler=BarReturnLabeler(SessionCalendar('NQ', '2026-12-01', '2026-12-01'), horizons=[1, 5]),
        analysis_mode='time_series')
    pd.testing.assert_frame_equal(result.per_bar_labels, other.per_bar_labels)


def test_artifacts_roundtrip_and_identity(tmp_path, evaluated):
    bars, result, identity = evaluated
    paths = write_evaluation_artifacts(result, tmp_path, result_identity=identity, config={'analysis_mode': 'time_series'})
    assert set(paths) == {'per_bar_labels', 'ic_by_horizon', 'quantile_stats', 'summary'}
    raw = pd.read_csv(paths['per_bar_labels'], dtype={'instrument_id': str})
    assert set(raw.columns) == set(LABEL_COLUMNS) | {'factor_value'}
    for name in ['signal_timestamp', 'signal_available_at', 'entry_timestamp', 'exit_bar_timestamp', 'exit_timestamp']:
        assert raw[name].dropna().str.endswith('Z').all()
        pd.testing.assert_series_equal(pd.to_datetime(raw[name], utc=True), result.per_bar_labels[name], check_names=False)
    for name in ['factor_value', 'return_pct', 'entry_price', 'exit_price', 'price_change_points']:
        assert np.allclose(raw[name], result.per_bar_labels[name], equal_nan=True)
    summary_text = paths['summary'].read_text()
    summary = json.loads(summary_text)
    assert summary['data_identity']['instruments'] == ['000001']
    assert summary['data_identity']['raw_coverage_end_utc'] == bars.timestamp_utc.max().isoformat().replace('+00:00', 'Z')
    assert summary['calendar_identity']['calendar_hash'] == identity.calendar_hash
    assert summary['result_identity']['identity_hash'] == identity.identity_hash()
    assert summary['splits'] == {} and summary['trial_ledger'] is None
    assert {row['horizon_bars'] for row in summary['interval_usability']} == {1, 5}
    assert summary['ic_by_horizon'] and summary['quantile_stats']
    assert not any(name in summary_text for name in ['p_value', 't_stat', 'is_significant', 'NaN', 'Infinity'])
    assert len(pd.read_csv(paths['ic_by_horizon'])) == len(result.ic_by_horizon)
    assert len(pd.read_csv(paths['quantile_stats'])) == len(result.quantile_stats)


def test_result_identity_binds_main_schema_and_rejects_v1_publication(tmp_path, evaluated):
    _, result, identity = evaluated
    paths = write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    summary = json.loads(paths['summary'].read_text())
    payload = summary['result_identity']
    assert payload['result_schema_version'] == summary['result_schema_version'] == 'bar_evaluation.v2'
    expected_hash = payload.pop('identity_hash')
    assert ResultIdentity(**payload).identity_hash() == expected_hash

    old_identity = replace(identity, result_schema_version='bar_evaluation.v1')
    assert old_identity.identity_hash() != expected_hash
    with pytest.raises(ContractValidationError, match=r'result_schema_version must be bar_evaluation\.v2'):
        write_evaluation_artifacts(result, tmp_path, result_identity=old_identity)
    assert not paths['summary'].exists()


def test_empty_quantile_artifact_and_json_null(tmp_path, evaluated):
    _, result, identity = evaluated
    result = ts(labels([1, 1, 1]))
    paths = write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    assert pd.read_csv(paths['quantile_stats']).empty
    summary = json.loads(paths['summary'].read_text())
    assert summary['ic_by_horizon'][0]['spearman_ic'] is None


def test_failed_write_invalidates_stale_summary(tmp_path, evaluated, monkeypatch):
    _, result, identity = evaluated
    write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    with pytest.raises(ContractValidationError):
        write_evaluation_artifacts(result, tmp_path, result_identity=identity, config={'bad': object()})
    assert not (tmp_path / 'summary.json').exists()
    write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    def fail(*args, **kwargs):
        raise OSError('disk failure')
    monkeypatch.setattr(pd.DataFrame, 'to_csv', fail)
    with pytest.raises(OSError, match='disk failure'):
        write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    assert not (tmp_path / 'summary.json').exists()


def test_publisher_refuses_legacy_sidecar_before_replacing_summary(tmp_path, evaluated):
    _, result, identity = evaluated
    summary = tmp_path / 'summary.json'
    summary.write_text('{"result_schema_version": "bar_evaluation.v1"}')
    sidecar = tmp_path / 'evaluation_v2.json'
    sidecar.symlink_to(tmp_path / 'missing-sidecar.json')
    with pytest.raises(ContractValidationError, match=r'evaluation_v2\.json.*new output directory'):
        write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    assert json.loads(summary.read_text()) == {'result_schema_version': 'bar_evaluation.v1'}
    assert sidecar.is_symlink()


def test_empty_results_have_readable_artifacts(tmp_path, evaluated):
    _, result, identity = evaluated
    for evaluator in [ts, cs]:
        empty = evaluator(result.per_bar_labels.iloc[:0])
        paths = write_evaluation_artifacts(empty, tmp_path, result_identity=identity)
        assert all(pd.read_csv(paths[name]).empty for name in ['per_bar_labels', 'ic_by_horizon', 'quantile_stats'])


def test_empty_raw_bars(evaluated):
    bars, _, _ = evaluated
    empty = evaluate_bars(bars.iloc[:0], labeler=BarReturnLabeler(
        SessionCalendar('NQ', '2026-12-01', '2026-12-01')), analysis_mode='time_series')
    assert empty.per_bar_labels.empty and empty.ic_by_horizon.empty


def test_frequency_horizon_and_summary_isolate_uncomputable_assets():
    a = labels([1, 2, 3, 4, 5, 6], horizon=2)
    b = labels([1, 1, 1, 1, 1, 1], instrument='B', horizon=2)
    c = labels([6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6], horizon=3)
    d = a.assign(frequency='5min', signal_available_at=a.signal_timestamp + pd.Timedelta('5min'))
    result = ts(pd.concat([a, b, c, d]))
    summary = result.ic_by_horizon.query("scope == 'multi_instrument_summary'")
    assert len(summary) == 3
    h2 = summary.query("frequency == '1min' and horizon_bars == 2").iloc[0]
    assert h2.instrument_count == 2 and h2.valid_instrument_count == 1
    assert h2.mean_spearman_ic == pytest.approx(1)
    h3 = summary.query("frequency == '1min' and horizon_bars == 3").iloc[0]
    assert h3.mean_spearman_ic == pytest.approx(-1)
    assert h3.valid_non_overlapping_instrument_count == 0


def test_cross_sectional_constant_return_and_reduced_tied_groups():
    frame = pd.concat([labels([i, i], [1, 1], str(j))
                       for j, i in enumerate([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])])
    result = cs(frame)
    assert result.cross_sections.cs_status.eq('constant_return').all()
    assert result.ic_by_horizon.iloc[0].ic_status == 'constant_return'
    assert result.quantile_stats.quantile_status.eq('reduced_quantiles').all()
    assert result.quantile_stats.total_sample_count.tolist() == [16, 8]


@pytest.mark.parametrize('column,value', [('signal_timestamp', '2026-12-01'),
                                         ('factor_value', True), ('return_pct', np.inf)])
def test_malformed_label_values_raise_contract_error(column, value):
    frame = labels([1, 2, 3])
    frame[column] = value
    with pytest.raises(ContractValidationError):
        ts(frame)


def test_failure_during_rename_leaves_no_summary(tmp_path, evaluated, monkeypatch):
    import backtest_and_analysis.time_series.artifacts as artifacts
    _, result, identity = evaluated
    write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    original = artifacts.os.replace
    def fail_summary(source, dest):
        if str(dest).endswith('summary.json'):
            raise OSError('rename failed')
        original(source, dest)
    monkeypatch.setattr(artifacts.os, 'replace', fail_summary)
    with pytest.raises(OSError, match='rename failed'):
        write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    assert not (tmp_path / 'summary.json').exists()
    assert not list(tmp_path.glob('.bar-evaluation-*'))


def test_cross_sectional_artifacts_and_per_bar_text(tmp_path, evaluated):
    _, _, identity = evaluated
    frame = pd.concat([labels([i, i], [i, 4-i], str(i)) for i in range(1, 4)])
    result = cs(frame, n_quantiles=2)
    paths = write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    summary = json.loads(paths['summary'].read_text())
    assert summary['analysis_mode'] == 'cross_sectional'
    assert [row['spearman_ic'] for row in summary['cross_sections']] == pytest.approx([1, -1])
    assert summary['ic_by_horizon'][0]['std_ic'] == pytest.approx(np.sqrt(2))
    assert summary['quantile_stats'][0]['quantile_scope'] == 'cross_sectional_time_aggregated'
    assert summary['quantile_stats'][0]['descriptive_only'] is False
    assert len(pd.read_csv(paths['quantile_stats'])) == 2
    # Real labeler exclusions must serialize as reason values, rather than enum reprs.
    _, real, identity = evaluated
    paths = write_evaluation_artifacts(real, tmp_path, result_identity=identity)
    reasons = pd.read_csv(paths['per_bar_labels']).exclusion_reason.dropna()
    assert reasons.eq('insufficient_history').all() and len(reasons) > 0


def test_identity_mismatch_invalidates_previous_publication(tmp_path, evaluated):
    _, result, identity = evaluated
    write_evaluation_artifacts(result, tmp_path, result_identity=identity)
    mismatch = replace(identity, calendar_hash='c'*64)
    with pytest.raises(ContractValidationError, match='calendar_hash'):
        write_evaluation_artifacts(result, tmp_path, result_identity=mismatch)
    assert not (tmp_path / 'summary.json').exists()


def test_join_rejects_wrong_label_key_type_as_contract_error(evaluated):
    bars, result, _ = evaluated
    frame = result.per_bar_labels.assign(instrument_id=1)
    factors = bars[['timestamp_utc', 'instrument_id', 'factor_value']]
    with pytest.raises(ContractValidationError, match='instrument_id'):
        TimeSeriesEvaluator(analysis_mode='time_series').evaluate(frame, factors)


@pytest.mark.parametrize('damage', ['missing_factor', 'infinite_factor', 'duplicate', 'bad_status', 'bad_horizon'])
def test_invalid_evaluation_inputs(damage):
    frame = labels([1, 2, 3])
    if damage == 'missing_factor':
        frame = frame.drop(columns='factor_value')
    elif damage == 'infinite_factor':
        frame.loc[0, 'factor_value'] = np.inf
    elif damage == 'duplicate':
        frame = pd.concat([frame, frame.iloc[:1]])
    elif damage == 'bad_status':
        frame.loc[0, 'status'] = 'unknown'
    else:
        frame.loc[0, 'horizon_bars'] = 0
    with pytest.raises(ContractValidationError):
        ts(frame)


@pytest.mark.parametrize("mode", ["time_series", "cross_sectional"])
def test_bar_adapter_keeps_canonical_labels_and_sparse_statistics(mode, monkeypatch):
    from backtest_and_analysis.evaluation import cross_section

    evaluator = (TimeSeriesEvaluator if mode == "time_series" else BarCrossSectionalEvaluator)(analysis_mode=mode)
    frame = pd.concat([
        labels([1., 2., 3.], instrument=asset, horizon=horizon)
        for asset in ("C", "B", "A")
        for horizon in (2, 1)
    ], ignore_index=True)
    frame = frame.drop([1, 9]).reset_index(drop=True)
    frame.loc[0, ["status", "exclusion_reason"]] = ["excluded", "missing_bar"]
    order = ["instrument_id", "frequency", "horizon_bars", "signal_timestamp"]
    canonical = frame.sort_values(order, ignore_index=True)
    shuffled = frame.sample(frac=1, random_state=827)
    expected = evaluator.evaluate(canonical)
    monkeypatch.setattr(cross_section, "_PARALLEL_STATISTIC_CELLS", 0)
    actual = evaluator.evaluate(shuffled)
    pd.testing.assert_frame_equal(actual.per_bar_labels, canonical)
    for field in ("ic_by_horizon", "quantile_stats", "cross_sections"):
        pd.testing.assert_frame_equal(getattr(actual, field), getattr(expected, field))
    actual.per_bar_labels.loc[0, "factor_value"] = -99.
    assert not shuffled.factor_value.eq(-99.).any()
    with pytest.raises(ContractValidationError, match="duplicate label keys"):
        evaluator.evaluate(pd.concat([shuffled, shuffled.iloc[:1]], ignore_index=True))


def test_parallel_time_series_horizons_keep_serial_results(monkeypatch):
    from backtest_and_analysis.time_series import evaluator as module

    frame = pd.concat([
        labels([1, 8, 3, 3], [4, 2, 1, 7], instrument="A", horizon=2),
        labels([3, 1, 2], [2, 0, 1], instrument="B", horizon=2),
        labels([3, 3, 3, 0], [3, 2, 1, 4], instrument="A", horizon=4),
    ], ignore_index=True)
    frame.loc[len(frame) - 1, ["status", "exclusion_reason"]] = ["excluded", "missing_bar"]
    frame = frame.sample(frac=1, random_state=827)
    evaluator = TimeSeriesEvaluator(analysis_mode="time_series")
    serial = evaluator.evaluate(frame)
    monkeypatch.setattr(module, "_PARALLEL_LABEL_ROWS", 0)
    parallel = evaluator.evaluate(frame)
    for name in ("per_bar_labels", "ic_by_horizon", "quantile_stats"):
        pd.testing.assert_frame_equal(getattr(parallel, name), getattr(serial, name))
    assert parallel.exclusion_summary == serial.exclusion_summary
    assert parallel.data_identity == serial.data_identity


@pytest.mark.parametrize("evaluator_type, mode", [
    (TimeSeriesEvaluator, "time_series"),
    (BarCrossSectionalEvaluator, "cross_sectional"),
])
def test_independent_factors_join_on_label_columns_with_named_index(evaluator_type, mode):
    frame = pd.concat([
        labels([i + 1, 3 - i, 4 + i], [i, 2 + i, 4 - i], instrument=asset)
        for i, asset in enumerate(("A", "B", "C"))
    ], ignore_index=True)
    factors = frame[["signal_timestamp", "instrument_id", "factor_value"]].rename(
        columns={"signal_timestamp": "timestamp_utc"},
    )
    frame = frame.drop(columns="factor_value")
    evaluator = evaluator_type(analysis_mode=mode)
    expected = evaluator.evaluate(frame, factors)
    actual = evaluator.evaluate(frame.set_index("signal_timestamp", drop=False), factors)
    assert len(actual.per_bar_labels) == 9
    for field in ("per_bar_labels", "ic_by_horizon", "quantile_stats", "cross_sections"):
        pd.testing.assert_frame_equal(getattr(actual, field), getattr(expected, field))
    assert actual.exclusion_summary == expected.exclusion_summary


def test_interleaved_bar_horizons_preserve_canonical_labels_and_validate_keys():
    frame = pd.concat([labels([1, 4, 2], horizon=h) for h in (1, 5, 15)], ignore_index=True)
    interleaved = frame.sort_values(["signal_timestamp", "horizon_bars"], ignore_index=True)
    interleaved.loc[2, ["status", "exclusion_reason"]] = ["excluded", "missing_bar"]
    canonical = interleaved.sort_values(["horizon_bars", "signal_timestamp"], ignore_index=True)
    expected = ts(canonical)
    actual = ts(interleaved)
    for field in ("per_bar_labels", "ic_by_horizon", "quantile_stats"):
        pd.testing.assert_frame_equal(getattr(actual, field), getattr(expected, field))
    assert actual.exclusion_summary == expected.exclusion_summary
    duplicate = interleaved.copy()
    duplicate.loc[3, "signal_timestamp"] = duplicate.loc[0, "signal_timestamp"]
    with pytest.raises(ContractValidationError, match="duplicate label keys"):
        ts(duplicate)
    interleaved.loc[0, "exclusion_reason"] = "unknown"
    with pytest.raises(ContractValidationError, match="status and exclusion_reason disagree"):
        ts(interleaved)


def test_portfolio_metrics_branches_and_artifacts_roundtrip(tmp_path):
    cal = SessionCalendar('CSGold', '2026-12-01', '2026-12-02', custom_sessions={
        'timezone': 'UTC', 'dates': ['2026-12-01', '2026-12-02'],
        'segments': [{'open': '14:30', 'close': '14:34', 'open_day_offset': 0, 'close_day_offset': 0}],
    })
    bars = pd.concat([
        pd.DataFrame(dict(
            timestamp_utc=pd.date_range(f'{day}T14:30Z', periods=4, freq='1min'), instrument_id=inst,
            frequency='1min', open=100., high=120., low=90., close=c, volume=1.,
            source='SYNTHETIC', data_version='v1', factor_value=f,
        ))
        for day, spec in (('2026-12-01', [('A', 101., -1.), ('B', 102., 0.), ('C', 103., 1.)]),
                          ('2026-12-02', [('A', 102., 1.), ('B', 102., 0.), ('C', 103., -1.)]))
        for inst, c, f in spec
    ], ignore_index=True)

    cs_b2 = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1, 2]), analysis_mode='cross_sectional')
    cs_b1 = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1, 2]), analysis_mode='cross_sectional', hac_lag=0)
    assert len(cs_b2.portfolio_metrics) == len(cs_b1.portfolio_metrics) == 1
    assert cs_b2.portfolio_metrics == [{k: pytest.approx(v, abs=1e-12) if isinstance(v, float) else v for k, v in cs_b1.portfolio_metrics[0].items()}]
    pm = cs_b2.portfolio_metrics[0]
    assert (pm['split'], pm['scope'], pm['book'], pm['capital_base'], pm['n_days'], pm['n_periods']) == ('full', 'cross_sectional', 1.0, 0.5, 2, 8)
    expected_cs = dict(sharpe=3.7416573867739413, returns=3.78, drawdown=0.03, turnover=1.0, margin_bps=75.0, fitness=7.274613391789284)
    for k, exp in expected_cs.items():
        assert pm[k] == pytest.approx(exp, abs=1e-10)
    assert pm['yearly'] == [dict(year=2026, n_days=2, **{k: pytest.approx(expected_cs[k], abs=1e-10) for k in ('sharpe', 'returns', 'turnover', 'drawdown')})]
    assert pm['long_short_count'] == dict(long_mean=1.0, long_median=1.0, long_min=1, short_mean=1.0, short_median=1.0, short_min=1, n_periods=8)

    ts_b2 = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1, 2]), analysis_mode='time_series')
    ts_b1 = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1, 2]), analysis_mode='time_series', diagnostics=True)
    assert ts_b2.portfolio_metrics == ts_b1.portfolio_metrics
    by_scope = {(r['scope'], r['instrument_id']): r for r in ts_b2.portfolio_metrics}
    assert set(by_scope) == {('per_instrument', 'A'), ('per_instrument', 'B'), ('per_instrument', 'C'), ('multi_instrument_summary', None)}
    assert by_scope['per_instrument', 'A']['returns'] == pytest.approx(3.78, abs=1e-10)
    assert by_scope['per_instrument', 'B']['sharpe'] is None and by_scope['per_instrument', 'B']['returns'] == 0.0
    assert by_scope['per_instrument', 'C']['drawdown'] == pytest.approx(0.09, abs=1e-10)
    for k, exp in dict(sharpe=1.8708286933869707, returns=1.26, drawdown=0.04, turnover=2 / 3, margin_bps=75.0, fitness=3.637306695894642).items():
        assert by_scope['multi_instrument_summary', None][k] == pytest.approx(exp, abs=1e-10)

    no_h1 = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[2]), analysis_mode='cross_sectional')
    assert no_h1.portfolio_metrics[0]['status'] == 'horizon_1_not_present' and no_h1.portfolio_metrics[0]['sharpe'] is None
    identity = ResultIdentity('a' * 64, {'bars.csv': 'b' * 64}, cal.calendar_hash, 'test', RESULT_SCHEMA_VERSION)
    paths = write_evaluation_artifacts(ts_b2, tmp_path / 'out', result_identity=identity)
    assert json.loads(paths['summary'].read_text())['portfolio_metrics'] == ts_b2.portfolio_metrics
    assert list(pd.read_csv(paths['ic_by_horizon']).columns) == list(ts_b2.ic_by_horizon.columns)


@pytest.mark.parametrize('mode', ['cross_sectional', 'time_series'])
def test_portfolio_metrics_i1_i2_i4_invariants(mode):
    cal = SessionCalendar('NQ', '2025-12-30', '2026-01-06')
    times = pd.DatetimeIndex(['2025-12-30T23:00Z', '2025-12-30T23:05Z', '2025-12-31T00:00Z', '2025-12-31T00:05Z',
                              '2026-01-05T14:30Z', '2026-01-05T14:35Z', '2026-01-05T14:40Z', '2026-01-05T14:45Z'])
    bars = pd.concat([pd.DataFrame(dict(
        timestamp_utc=times, instrument_id=inst, frequency='5min', open=100., high=120., low=90.,
        close=100. + np.arange(1, 9) * (0.4 if i == 0 else (-0.2 if i == 1 else 0.7)), volume=1., source='SYNTHETIC',
        data_version='v1', factor_value=np.array([1., -2., 3., -1., 2., -3., 1., 4.]) * (i + 1),
    )) for i, inst in enumerate(('A', 'B', 'C'))], ignore_index=True)
    bars.loc[(bars.instrument_id == 'A') & bars.timestamp_utc.isin(times[2:4]), 'factor_value'] = np.nan
    pm_full = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode=mode).portfolio_metrics[-1]
    assert pm_full['n_days'] == 2 and [y['year'] for y in pm_full['yearly']] == [2025, 2026]
    assert all(y['n_days'] == 1 for y in pm_full['yearly'])
    mut = bars.copy()
    mut.loc[mut.timestamp_utc > times[3], ['factor_value', 'close']] = [999.0, 50.0]
    pm_trunc = evaluate_bars(bars.loc[bars.timestamp_utc <= times[3]].copy(), labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode=mode).portfolio_metrics[-1]
    pm_mut = evaluate_bars(mut, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode=mode).portfolio_metrics[-1]
    n_pre = len(pm_trunc['count_series']['long_count'])
    assert pm_trunc['count_series']['long_count'] == pm_mut['count_series']['long_count'][:n_pre] == pm_full['count_series']['long_count'][:n_pre]
    assert pm_trunc['count_series']['short_count'] == pm_mut['count_series']['short_count'][:n_pre] == pm_full['count_series']['short_count'][:n_pre]
    for fld in ('returns', 'drawdown'):
        assert pm_trunc[fld] == pytest.approx(pm_mut['yearly'][0][fld], abs=1e-12) == pytest.approx(pm_full['yearly'][0][fld], abs=1e-12)
    assert pm_mut['yearly'][0]['turnover'] == pytest.approx(pm_full['yearly'][0]['turnover'], abs=1e-12)


@pytest.mark.parametrize('mode,opts,turnover', [
    ('cross_sectional', {'hac_lag': 0}, 2.0),
    ('time_series', {'diagnostics': True}, 4 / 3),
])
def test_portfolio_missing_scheduled_bar(mode, opts, turnover):
    cal = SessionCalendar('NQ', '2026-12-01', '2026-12-01')
    t = pd.date_range('2026-12-01T14:30Z', periods=5, freq='1min')
    bars = pd.concat([pd.DataFrame(dict(
        timestamp_utc=t, instrument_id=a, frequency='1min', open=100., high=120., low=90.,
        close=np.arange(100., 105.), volume=1., source='SYNTHETIC', data_version='v1', factor_value=f,
    )) for a, f in [('A', 1.), ('B', -1.), ('C', 0.)]], ignore_index=True)
    bars = bars[bars.timestamp_utc != t[2]]
    series = []
    for kw in ({}, opts):
        p = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode=mode, **kw).portfolio_metrics[-1]
        assert p['n_periods'] == 5
        assert p['count_series']['long_count'] == [1, 1, 0, 1, 1]
        assert p['count_series']['short_count'] == [1, 1, 0, 1, 1]
        assert p['turnover'] == pytest.approx(turnover, abs=1e-10)
        series.append(p['count_series']['timestamps'])
    assert series[0] == series[1]


def test_portfolio_per_instrument_session_year():
    def cal(name, day, offset):
        return SessionCalendar(name, '2025-12-31', '2026-01-01', custom_sessions={
            'timezone': 'UTC', 'dates': [day],
            'segments': [{'open': '23:00', 'close': '23:30', 'open_day_offset': offset, 'close_day_offset': offset}],
        })
    cals = {'A': cal('Acal', '2025-12-31', 0), 'B': cal('Bcal', '2026-01-01', -1)}
    t = pd.date_range('2025-12-31T23:00Z', periods=4, freq='5min')
    bars = pd.concat([pd.DataFrame(dict(
        timestamp_utc=t, instrument_id=i, frequency='5min', open=100., high=120., low=90.,
        close=[101., 102., 103., 104.], volume=1., source='SYNTHETIC', data_version='v1', factor_value=1.,
    )) for i in cals], ignore_index=True)
    for diag in (False, True):
        p = evaluate_bars(bars, labeler=BarReturnLabeler(cals, horizons=[1]), analysis_mode='time_series', diagnostics=diag).portfolio_metrics
        assert [r['year'] for r in p[0]['yearly']] == [2025] and [r['year'] for r in p[1]['yearly']] == [2026]
        assert p[-1]['n_days'] == 2 and [r['year'] for r in p[-1]['yearly']] == [2025, 2026]


@pytest.mark.parametrize('scenario', ['same_utc_conflict', 'interleaved_non_monotonic'])
def test_cross_section_conflicting_session_calendars_and_permutation_invariance(scenario):
    def cal(name, dates, offset, open_hm='23:00', close_hm='23:30'):
        return SessionCalendar(name, '2025-12-31', '2026-01-01', custom_sessions={
            'timezone': 'UTC', 'dates': dates,
            'segments': [{'open': open_hm, 'close': close_hm, 'open_day_offset': offset, 'close_day_offset': offset}],
        })

    if scenario == 'same_utc_conflict':
        cal_a, cal_b = cal('Cal25', ['2025-12-31'], 0), cal('Cal26', ['2026-01-01'], -1)
        ta = tb = pd.date_range('2025-12-31T23:00Z', periods=4, freq='5min')
        exp_periods = 4
    else:
        cal_a = cal('CalOv', ['2026-01-01'], -1, '23:00', '23:10')
        cal_b = cal('CalDy', ['2025-12-31'], 0, '23:15', '23:25')
        ta = pd.date_range('2025-12-31T23:00Z', periods=2, freq='5min')
        tb = pd.date_range('2025-12-31T23:15Z', periods=2, freq='5min')
        exp_periods = 4

    def _bars(name_a, name_b):
        return pd.concat([
            pd.DataFrame(dict(timestamp_utc=ta, instrument_id=name_a, frequency='5min', open=100., high=120., low=90., close=np.arange(101., 101. + len(ta)), volume=1., source='SYNTHETIC', data_version='v1', factor_value=1.0)),
            pd.DataFrame(dict(timestamp_utc=tb, instrument_id=name_b, frequency='5min', open=100., high=120., low=90., close=np.arange(102., 102. + len(tb)), volume=1., source='SYNTHETIC', data_version='v1', factor_value=-1.0)),
        ], ignore_index=True)

    outputs = []
    for swap in (False, True):
        na, nb = ('B', 'A') if swap else ('A', 'B')
        cals, bars = {na: cal_a, nb: cal_b}, _bars(na, nb)
        b2 = evaluate_bars(bars, labeler=BarReturnLabeler(cals, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2)
        b1 = evaluate_bars(bars, labeler=BarReturnLabeler(cals, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2, hac_lag=0)
        assert b2.portfolio_metrics == b1.portfolio_metrics and len(b2.portfolio_metrics) == 1
        pm = b2.portfolio_metrics[0]
        assert pm['status'] == 'conflicting_session_calendars' and pm['n_days'] == 0 and pm['yearly'] == []
        assert (pm['sharpe'], pm['returns'], pm['drawdown'], pm['turnover'], pm['margin_bps'], pm['fitness']) == (None,) * 6
        assert pm['long_short_count']['n_periods'] == exp_periods
        if scenario == 'same_utc_conflict':
            assert pm['long_short_count']['long_min'] == 1 and pm['long_short_count']['short_min'] == 1
            assert np.isfinite(b1.ic_by_horizon['mean_ic'].iloc[0])
        outputs.append((pm, b1.ic_by_horizon[['horizon_bars', 'mean_ic']]))

        split_res = evaluate_bars(
            bars, labeler=BarReturnLabeler(cals, horizons=[1]), analysis_mode='cross_sectional',
            min_cross_section_size=2, split={'train_end': ta[0] + pd.Timedelta(minutes=5), 'oos_start': tb[-1] + pd.Timedelta(minutes=5)},
        )
        split_rows = {row['split']: row for row in split_res.portfolio_metrics}
        if scenario == 'same_utc_conflict':
            assert all(row['status'] == 'conflicting_session_calendars' and row['yearly'] == [] for row in split_rows.values())
        else:
            assert split_rows['train']['status'] == 'ok' and [y['year'] for y in split_rows['train']['yearly']] == [2026]
            assert split_rows['oos']['status'] == 'no_valid_returns' and split_rows['oos']['yearly'] == []
    assert outputs[0][0] == outputs[1][0]
    pd.testing.assert_frame_equal(outputs[0][1], outputs[1][1])


@pytest.mark.parametrize('direction', [1, -1])
def test_cross_section_int64_above_2p53_bar_parity(direction):
    cal = SessionCalendar('Int64Cal', '2026-01-02', '2026-01-02', custom_sessions={
        'timezone': 'UTC', 'dates': ['2026-01-02'],
        'segments': [{'open': '14:30', 'close': '14:33', 'open_day_offset': 0, 'close_day_offset': 0}],
    })
    t = pd.date_range('2026-01-02T14:30Z', periods=3, freq='1min')

    def _run(base_val: int):
        bars = pd.concat([
            pd.DataFrame(dict(timestamp_utc=t, instrument_id='A', frequency='1min', open=100., high=120., low=90., close=[100., 101., 102.], volume=1., source='SYNTHETIC', data_version='v1', factor_value=np.array([base_val] * 3, dtype=np.int64))),
            pd.DataFrame(dict(timestamp_utc=t, instrument_id='B', frequency='1min', open=100., high=120., low=90., close=[100., 105., 110.], volume=1., source='SYNTHETIC', data_version='v1', factor_value=np.array([base_val + 1] * 3, dtype=np.int64))),
        ], ignore_index=True)
        b1 = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2, hac_lag=0, direction=direction).portfolio_metrics[0]
        if direction == 1:
            b2 = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2).portfolio_metrics[0]
            assert b2 == b1
        return b1

    ref = _run(0)
    shifted = _run(2**53)
    min_edge = _run(np.iinfo(np.int64).min)
    assert ref['long_short_count']['long_min'] == 1 and ref['long_short_count']['short_min'] == 1
    assert shifted == ref and min_edge == ref


def test_declared_calendar_owners_unavailable():
    from copy import deepcopy

    t = pd.date_range('2025-12-31T23:00Z', periods=4, freq='5min')

    def cal(name, day, offset):
        return SessionCalendar(name, '2025-12-31', '2026-01-01', custom_sessions={
            'timezone': 'UTC', 'dates': [day],
            'segments': [{'open': '23:00', 'close': '23:30', 'open_day_offset': offset, 'close_day_offset': offset}],
        })

    bars = pd.concat([pd.DataFrame(dict(
        timestamp_utc=t, instrument_id=i, frequency='5min', open=100., high=150., low=90., close=q,
        volume=1., source='SYNTHETIC', data_version='v1', factor_value=v,
    )) for i, q, v in [('A', [100., 101., 102., 104.], -1), ('B', [100., 106., 109., 115.], 1)]])
    labeler = BarReturnLabeler({'A': cal('L', '2025-12-31', 0), 'B': cal('R', '2026-01-01', -1)}, horizons=[1])
    raw = evaluate_bars(bars, labeler=labeler, analysis_mode='cross_sectional', min_cross_section_size=2)
    frame, identity = raw.per_bar_labels.copy(), deepcopy(raw.calendar_identity)
    for spec in identity['calendars'].values():
        spec.pop('schedule')
    frame.attrs['calendar_identity'] = identity
    p = cs(frame, min_cross_section_size=2).portfolio_metrics[0]
    assert p['status'] == 'conflicting_session_calendars'
    assert p['n_days'] == 0 and p['yearly'] == [] and p['returns'] is None
    assert p['count_series']['long_count'] == [1] * 4


@pytest.mark.parametrize('kw', [{}, {'hac_lag': 0}])
def test_wide_integer_external_factor_prefix(kw):
    t = pd.date_range('2026-01-02T14:30Z', periods=4, freq='1min')
    cal = SessionCalendar('Test', '2026-01-02', '2026-01-02', custom_sessions={
        'timezone': 'UTC', 'dates': ['2026-01-02'],
        'segments': [{'open': '14:30', 'close': '14:34', 'open_day_offset': 0, 'close_day_offset': 0}],
    })
    bars = pd.concat([pd.DataFrame(dict(
        timestamp_utc=t, instrument_id=i, frequency='1min', open=100., high=120., low=90., close=q,
        volume=1., source='SYNTHETIC', data_version='v1',
    )) for i, q in [('A', [100., 101., 102., 103.]), ('B', [100., 105., 110., 115.])]], ignore_index=True)
    f = bars[['timestamp_utc', 'instrument_id']].assign(
        factor_value=np.repeat(np.array([2**53, 2**53 + 1], dtype=np.int64), 4),
    )

    def run(factors):
        return evaluate_bars(
            bars, factors=factors, labeler=BarReturnLabeler(cal, horizons=[1]),
            analysis_mode='cross_sectional', min_cross_section_size=2, **kw,
        ).portfolio_metrics[0]

    full = run(f)
    removed = run(f.loc[~((f.instrument_id == 'B') & (f.timestamp_utc == t[3]))])
    for key in ('long_count', 'short_count'):
        assert full['count_series'][key] == [1, 1, 1, 1]
        assert removed['count_series'][key] == [1, 1, 1, 0]
    assert removed['returns'] == full['returns'] == pytest.approx(60.48)


@pytest.mark.parametrize('hole, expected, ret', [
    (2, [1, 1, 0, 1], 10.08),
    (3, [1, 1, 1, 0], 30.24),
])
def test_embedded_int64_sparse_bar_parity(hole, expected, ret):
    t = pd.date_range('2026-01-02T14:30Z', periods=4, freq='1min')
    cal = SessionCalendar('Test', '2026-01-02', '2026-01-02', custom_sessions={
        'timezone': 'UTC', 'dates': ['2026-01-02'],
        'segments': [{'open': '14:30', 'close': '14:34', 'open_day_offset': 0, 'close_day_offset': 0}],
    })
    bars = pd.concat([pd.DataFrame(dict(
        timestamp_utc=t, instrument_id=i, frequency='1min', open=100., high=120., low=90.,
        close=q, volume=1., source='SYNTHETIC', data_version='v1',
        factor_value=np.full(4, v, dtype=np.int64),
    )) for i, q, v in [('A', [100., 101., 102., 103.], 2**53), ('B', [100., 105., 110., 115.], 2**53 + 1)]], ignore_index=True)
    bars = bars.loc[~((bars.instrument_id == 'B') & (bars.timestamp_utc == t[hole]))]
    for kw in ({}, {'hac_lag': 0}):
        p = evaluate_bars(
            bars, labeler=BarReturnLabeler(cal, horizons=[1]),
            analysis_mode='cross_sectional', min_cross_section_size=2, **kw,
        ).portfolio_metrics[0]
        assert p['count_series']['long_count'] == expected
        assert p['count_series']['short_count'] == expected
        assert p['returns'] == pytest.approx(ret)


@pytest.mark.parametrize('conflict_split', ['oos', 'train'])
def test_split_calendar_conflict_isolated_to_conflicting_window(conflict_split):
    """I1+I2: calendar conflict in one split window must not contaminate the clean split."""
    def cal(name, dates, offset):
        return SessionCalendar(name, '2026-01-01', '2026-01-08', custom_sessions={
            'timezone': 'UTC', 'dates': dates,
            'segments': [{'open': '23:00', 'close': '23:20', 'open_day_offset': offset, 'close_day_offset': offset}],
        })

    def bars(t, name, factor, closes):
        return pd.DataFrame(dict(
            timestamp_utc=t, instrument_id=name, frequency='5min', open=100., high=150., low=90.,
            close=closes, volume=1., source='SYNTHETIC', data_version='v1', factor_value=factor,
        ))

    d_train1 = pd.date_range('2026-01-02T23:00Z', periods=4, freq='5min')
    d_train2 = pd.date_range('2026-01-05T23:00Z', periods=4, freq='5min')
    d_oos1 = pd.date_range('2026-01-06T23:00Z', periods=4, freq='5min')
    d_oos2 = pd.date_range('2026-01-07T23:00Z', periods=4, freq='5min')
    t_all = d_train1.append(d_train2).append(d_oos1).append(d_oos2)
    cal_us = cal('CalUS', ['2026-01-02', '2026-01-05', '2026-01-06', '2026-01-07'], 0)
    if conflict_split == 'oos':
        cal_conf = cal('CalConf', ['2026-01-07'], -1)
        t_conf = d_oos1
        split = {'train_end': d_train2[-1] + pd.Timedelta(minutes=5), 'oos_start': d_oos1[0] + pd.Timedelta(minutes=5)}
        clean_split = 'train'
    else:
        cal_conf = cal('CalConf', ['2026-01-03'], -1)
        t_conf = d_train1
        split = {'train_end': d_train1[-1] + pd.Timedelta(minutes=5), 'oos_start': d_oos1[0] + pd.Timedelta(minutes=5)}
        clean_split = 'oos'

    closes_a = np.array([100., 101., 102., 103., 100., 102., 105., 109., 100., 101., 103., 106., 100., 103., 107., 112.])
    closes_c = np.array([100., 103., 106., 109., 100., 101., 102., 103., 100., 104., 108., 113., 100., 101., 102., 104.])
    base = pd.concat([bars(t_all, 'A', -1.0, closes_a), bars(t_all, 'C', 1.0, closes_c)], ignore_index=True)
    future = pd.concat([base, bars(t_conf, 'B', 3.0, np.array([100., 102., 104., 106.]))], ignore_index=True)
    cals = {'A': cal_us, 'B': cal_conf, 'C': cal_us}

    def _run(df, **kw):
        res = evaluate_bars(
            df, labeler=BarReturnLabeler(cals, horizons=[1]), analysis_mode='cross_sectional',
            min_cross_section_size=2, split=split, **kw,
        )
        return {row['split']: row for row in res.portfolio_metrics}

    before_b2, after_b2 = _run(base), _run(future)
    after_b1 = _run(future, hac_lag=0)
    assert after_b2 == after_b1
    assert before_b2[clean_split]['status'] == 'ok' and before_b2[clean_split]['n_days'] == 2
    assert before_b2[clean_split]['sharpe'] is not None
    assert after_b2[clean_split] == before_b2[clean_split]
    bad = after_b2[conflict_split]
    assert bad['status'] == 'conflicting_session_calendars' and bad['n_days'] == 0 and bad['yearly'] == []
    assert (bad['sharpe'], bad['returns'], bad['drawdown'], bad['turnover'], bad['margin_bps'], bad['fitness']) == (None,) * 6


def test_split_cross_window_interleaved_calendars_isolated():
    """I2: interleaved non-monotonic calendars across splits conflict only on full sample or inside one split."""
    def cal(name, dates, offset, open_hm, close_hm):
        return SessionCalendar(name, '2025-12-31', '2026-01-03', custom_sessions={
            'timezone': 'UTC', 'dates': dates,
            'segments': [{'open': open_hm, 'close': close_hm, 'open_day_offset': offset, 'close_day_offset': offset}],
        })

    cal_1 = cal('Cal1', ['2026-01-01'], -1, '23:00', '23:15')
    cal_2 = cal('Cal2', ['2025-12-31'], 0, '23:20', '23:35')
    cal_3 = cal('Cal3', ['2026-01-02'], 0, '23:00', '23:15')
    t1 = pd.date_range('2025-12-31T23:00Z', periods=3, freq='5min')
    t2 = pd.date_range('2025-12-31T23:20Z', periods=3, freq='5min')
    t3 = pd.date_range('2026-01-02T23:00Z', periods=3, freq='5min')

    def mk(t, name, f, step):
        return pd.DataFrame(dict(
            timestamp_utc=t, instrument_id=name, frequency='5min', open=100., high=150., low=90.,
            close=100. + step * np.arange(len(t)), volume=1., source='SYNTHETIC', data_version='v1', factor_value=f,
        ))

    bars_cross = pd.concat([
        mk(t1, 'A1', -1.0, 1.0), mk(t1, 'A2', 1.0, 3.0),
        mk(t2, 'B1', -1.0, 2.0), mk(t2, 'B2', 1.0, 5.0),
    ], ignore_index=True)
    cals_cross = {'A1': cal_1, 'A2': cal_1, 'B1': cal_2, 'B2': cal_2}
    split_cross = {'train_end': t1[-1] + pd.Timedelta(minutes=5), 'oos_start': t2[0] + pd.Timedelta(minutes=5)}

    full_b2 = evaluate_bars(bars_cross, labeler=BarReturnLabeler(cals_cross, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2).portfolio_metrics[0]
    full_b1 = evaluate_bars(bars_cross, labeler=BarReturnLabeler(cals_cross, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2, hac_lag=0).portfolio_metrics[0]
    assert full_b2 == full_b1 and full_b2['status'] == 'conflicting_session_calendars'

    split_b2 = {r['split']: r for r in evaluate_bars(bars_cross, labeler=BarReturnLabeler(cals_cross, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2, split=split_cross).portfolio_metrics}
    split_b1 = {r['split']: r for r in evaluate_bars(bars_cross, labeler=BarReturnLabeler(cals_cross, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2, split=split_cross, hac_lag=0).portfolio_metrics}
    assert split_b2 == split_b1
    assert split_b2['train']['status'] == 'ok' and [y['year'] for y in split_b2['train']['yearly']] == [2026]
    assert split_b2['oos']['status'] == 'ok' and [y['year'] for y in split_b2['oos']['yearly']] == [2025]

    bars_in_train = pd.concat([
        mk(t1, 'A1', -1.0, 1.0), mk(t1, 'A2', 1.0, 3.0),
        mk(t2, 'B1', -1.0, 2.0), mk(t2, 'B2', 1.0, 5.0),
        mk(t3, 'C1', -1.0, 1.0), mk(t3, 'C2', 1.0, 4.0),
    ], ignore_index=True)
    cals_in_train = {**cals_cross, 'C1': cal_3, 'C2': cal_3}
    split_in_train = {'train_end': t2[-1] + pd.Timedelta(minutes=5), 'oos_start': t3[0] + pd.Timedelta(minutes=5)}
    intra = {r['split']: r for r in evaluate_bars(bars_in_train, labeler=BarReturnLabeler(cals_in_train, horizons=[1]), analysis_mode='cross_sectional', min_cross_section_size=2, split=split_in_train).portfolio_metrics}
    assert intra['train']['status'] == 'conflicting_session_calendars'
    assert intra['oos']['status'] == 'ok' and [y['year'] for y in intra['oos']['yearly']] == [2026]


@pytest.mark.parametrize('mode,assets', [('time_series', 'A'), ('time_series', 'AB'), ('cross_sectional', 'AB')])
@pytest.mark.parametrize('split', [None, {'train_end': '2026-12-07T23:00Z', 'oos_start': '2026-12-08T00:00Z'}])
def test_bar_portfolio_annual_sessions(mode, assets, split):
    """NERE-3421 I2: identical daily PnL across a weekend, with different declared calendars."""
    days = ['2026-12-04', '2026-12-07', '2026-12-08', '2026-12-09']
    weekday = SessionCalendar('Weekday', days[0], days[-1], custom_sessions={
        'timezone': 'UTC', 'dates': days,
        'segments': [{'open': '14:30', 'close': '14:50', 'open_day_offset': 0, 'close_day_offset': 0}],
    })
    utc = SessionCalendar('UTC_24X7', days[0], days[-1])
    bars = pd.concat([
        pd.DataFrame(dict(
            timestamp_utc=pd.date_range(f'{day}T14:30Z', periods=4, freq='5min'), instrument_id=asset,
            frequency='5min', open=100., high=110., low=90., close=100. + sign * change,
            volume=1., source='SYNTHETIC', data_version='v1', factor_value=sign,
        ))
        for day, change in zip(days, [1., 2., 3., 4.])
        for asset, sign in zip(assets, [1., -1.])
    ], ignore_index=True)

    def metrics(calendar):
        return evaluate_bars(
            bars, labeler=BarReturnLabeler(calendar, horizons=[1]), analysis_mode=mode,
            split=split, min_cross_section_size=2,
        ).portfolio_metrics

    base = metrics(weekday)
    continuous = metrics(utc if len(assets) == 1 else dict.fromkeys(assets, utc))
    assert {row['split'] for row in continuous} == ({'train', 'oos'} if split else {'full'})
    for stock, crypto in zip(base, continuous, strict=True):
        assert stock['annual_trading_days'] == 252.0
        assert crypto['annual_trading_days'] == 365.0
        assert stock['n_days'] == crypto['n_days'] == (2 if split else 4)
        assert crypto['sharpe'] / stock['sharpe'] == pytest.approx(np.sqrt(365 / 252))
        assert crypto['returns'] / stock['returns'] == pytest.approx(365 / 252)
        assert crypto['yearly'][0]['returns'] == pytest.approx(crypto['returns'])

    if len(assets) == 2:
        mixed = metrics({'A': utc, 'B': weekday})
        assert [(r['split'], r['instrument_id']) for r in mixed] == [
            (r['split'], r['instrument_id']) for r in continuous
        ]
        for row in mixed:
            assert row['annual_trading_days'] == (365.0 if row['instrument_id'] == 'A' else 252.0)
            assert row['status'] == 'ok'


@pytest.mark.parametrize("mixed_split,weekday_signal", [("oos", 1.), ("train", 1.), ("oos", np.nan)])
def test_cs_split_annualization_uses_only_scheduled_assets(mixed_split, weekday_signal):
    """NERE-3421 I1/I2: the other window's calendar cannot change a clean split."""
    days = ["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"]
    mixed_days = days[2:] if mixed_split == "oos" else days[:2]
    utc = SessionCalendar("UTC_24X7", days[0], days[-1])
    weekday = SessionCalendar("Weekday", days[0], days[-1], custom_sessions={
        "timezone": "UTC", "dates": mixed_days, "segments": [{
            "open": "14:30", "close": "14:50", "open_day_offset": 0, "close_day_offset": 0}],
    })
    bars = pd.concat([pd.DataFrame(dict(
        timestamp_utc=pd.date_range(f"{day}T14:30Z", periods=4, freq="5min"),
        instrument_id=asset, frequency="5min", open=100., high=120., low=80.,
        close=100. + sign * step * np.arange(4), volume=1., source="SYNTHETIC",
        data_version="v1", factor_value=weekday_signal if asset == "B" else sign,
    )) for step, day in enumerate(days, 1)
        for asset, sign in [("A", -1), ("C", 1), ("B", 1)] if asset != "B" or day in mixed_days])
    split = {"train_end": "2026-12-07T23:00Z", "oos_start": "2026-12-08T00:00Z"}

    def metrics(data):
        rows = evaluate_bars(
            data, labeler=BarReturnLabeler({"A": utc, "B": weekday, "C": utc}, horizons=[1]),
            analysis_mode="cross_sectional", split=split, min_cross_section_size=2,
        ).portfolio_metrics
        return {row["split"]: row for row in rows}

    before, after = metrics(bars[bars.instrument_id != "B"]), metrics(bars)
    clean_split = "train" if mixed_split == "oos" else "oos"
    assert before[clean_split] == after[clean_split]
    assert after[clean_split]["annual_trading_days"] == 365.0
    assert after[mixed_split]["annual_trading_days"] == 252.0


def _weekly_bars_from_calendar(
    cal: SessionCalendar, *, n_valid: int, assets: list[tuple[str, float, float]],
) -> pd.DataFrame:
    """Build synthetic 1w bars on BarSchedule start_utc with alternating +1%/+2% H1 returns."""
    from utils.time_axis import BarSchedule

    slots = BarSchedule(cal, '1w').session_slots()
    ts = pd.DatetimeIndex(slots['start_utc'][: n_valid + 1])
    cov_end = slots['end_utc'].iloc[n_valid] - pd.Timedelta(seconds=1)
    frames = []
    for inst, factor_val, ret_scale in assets:
        opens = [100.0] * (n_valid + 1)
        closes = [100.0] + [100.0 * (1.0 + ret_scale * (0.01 if i % 2 == 0 else 0.02)) for i in range(n_valid)]
        frames.append(pd.DataFrame({
            'timestamp_utc': ts, 'instrument_id': inst, 'frequency': '1w',
            'open': opens, 'high': np.maximum(opens, closes), 'low': np.minimum(opens, closes),
            'close': closes, 'volume': 1.0, 'source': 'SYNTHETIC', 'data_version': 'v1',
            'factor_value': factor_val,
        }))
    out = pd.concat(frames, ignore_index=True)
    out.attrs['raw_coverage_by_key'] = {(inst, '1w'): (ts[0], cov_end) for inst, _, _ in assets}
    return out


@pytest.fixture(scope='module')
def _weekly_cals_nere3476():
    return (
        SessionCalendar('UTC_24X7', '2024-12-23', '2026-02-01'),
        SessionCalendar('XSHG', '2024-12-23', '2026-02-15'),
    )


@pytest.mark.parametrize('cal_key', ['UTC_24X7', 'XSHG'])
@pytest.mark.parametrize('mode', ['time_series', 'cross_sectional'])
def test_weekly_1w_annualization_utc_and_xshg_nere3476(cal_key, mode, _weekly_cals_nere3476):
    """NERE-3476 Spec-First #1 (I2): 1w UTC_24X7 (52w) and XSHG (51w) annualize on 52.0 in TS & CS."""
    utc, xshg = _weekly_cals_nere3476
    cal, n_valid = (utc, 52) if cal_key == 'UTC_24X7' else (xshg, 51)
    assets = [('A', 1.0, 1.0), ('B', -1.0, -1.0)]
    bars = _weekly_bars_from_calendar(cal, n_valid=n_valid, assets=assets)
    res = evaluate_bars(
        bars,
        labeler=BarReturnLabeler(cal, horizons=[1], boundary_policy='cross_session', continuous_source='unadjusted_spot'),
        analysis_mode=mode, min_cross_section_size=2,
    )
    assert all(row['annual_trading_days'] == 52.0 for row in res.portfolio_metrics)
    pm = next(
        r for r in res.portfolio_metrics
        if r['scope'] == ('cross_sectional' if mode == 'cross_sectional' else 'per_instrument')
    )
    rets = [0.01 if i % 2 == 0 else 0.02 for i in range(n_valid)]
    expected_sharpe = float(np.mean(rets)) / float(np.std(rets, ddof=1)) * float(np.sqrt(52.0))
    # CS capital_base=0.5 doubles return vs book=1.0 when both legs gain +1%/+2% (w_A=+0.5, w_B=-0.5 -> +3.0%/wk)
    expected_ret = float(np.mean(rets)) * 52.0 * (2.0 if mode == 'cross_sectional' else 1.0)
    assert pm['n_days'] == n_valid
    assert pm['returns'] == pytest.approx(expected_ret, rel=0, abs=1e-10)
    assert pm['sharpe'] == pytest.approx(expected_sharpe, rel=0, abs=1e-9)


def _build_weekly_test_slot(cal: SessionCalendar, bars_df: pd.DataFrame, *, slot_id: str):
    from types import SimpleNamespace
    from utils.slots.contracts import ExecutionProfile, InstrumentSpec, MarketSlot

    profile = ExecutionProfile(
        entry_price_field='close', exit_price_field='close', min_entry_offset_bars=0,
        exit_adjustment=0, return_unit='decimal', gap_rule='endpoints_only',
        boundary_policy='cross_session',
    )

    def _read_bars(instruments, frequency, *, start_utc, end_utc):
        return bars_df[
            bars_df['instrument_id'].isin(instruments)
            & (bars_df['timestamp_utc'] >= start_utc)
            & (bars_df['timestamp_utc'] <= end_utc)
        ].copy()

    return MarketSlot(
        slot_id=slot_id,
        calendar=cal,
        bar_feed=SimpleNamespace(
            view='ETH', bucket_strategy=None, frequency='1w',
            read_signal_bars=_read_bars, read_execution_bars=_read_bars,
        ),
        universe=SimpleNamespace(
            instrument_spec=lambda i: InstrumentSpec(i, 'equity', 'CNY', 100),
            resolve_universe=lambda i, **kw: list(i),
            resolve_active_contract=lambda i, **kw: i,
        ),
        aux_features=SimpleNamespace(read_aux_features=lambda g, **kw: g.assign(available_at_utc=g.timestamp_utc)),
        microstructure=SimpleNamespace(execution_profile=profile, tradability_mask=lambda *a, **kw: None),
        slot_config_hash='f' * 64,
    )


def test_weekly_1w_native_evaluate_slot_ts_and_cs_nere3476():
    """NERE-3476 Spec-First #1b (I2): native evaluate_slot 2-week XSHG uses 52.0 in TS and CS."""
    from backtest_and_analysis.time_series import evaluate_slot

    xshg = SessionCalendar('XSHG', '2026-01-01', '2026-02-06')
    grid = xshg.bar_grid('1w', '2026-01-05', '2026-01-23')
    ts = pd.DatetimeIndex(grid['timestamp_utc'][:3])
    sids = [str(s) for s in grid['session_id'][:3]]
    bars_df = pd.DataFrame([
        dict(timestamp_utc=t_utc, session_id=sid, instrument_id=inst, frequency='1w', open=c, high=c, low=c, close=c, volume=100.0)
        for inst, closes in (('A', [100.0, 50.0, 50.0]), ('B', [100.0, 101.0, 101.0]))
        for t_utc, sid, c in zip(ts, sids, closes)
    ])
    slot = _build_weekly_test_slot(xshg, bars_df, slot_id='synth_xshg_1w')
    factors = pd.DataFrame([
        dict(timestamp_utc=t_utc, instrument_id=inst, factor_value=fv)
        for t_utc in ts[:2]
        for inst, fv in (('A', 1.0), ('B', -1.0))
    ])

    ts_res = evaluate_slot(
        slot, factors, frequency='1w', start_date='2026-01-05', end_date='2026-01-16',
        instruments=['A', 'B'], horizons=[1], entry_offset_bars=0, analysis_mode='time_series',
        min_ic_samples=2, n_quantiles=2,
    )
    cs_res = evaluate_slot(
        slot, factors, frequency='1w', start_date='2026-01-05', end_date='2026-01-16',
        instruments=['A', 'B'], horizons=[1], entry_offset_bars=0, analysis_mode='cross_sectional',
        min_cross_section_size=2, n_quantiles=2,
    )
    ts_by = {(r['scope'], r['instrument_id']): r for r in ts_res.portfolio_metrics}
    assert ts_by['per_instrument', 'A']['annual_trading_days'] == 52.0
    assert ts_by['per_instrument', 'B']['annual_trading_days'] == 52.0
    assert ts_by['multi_instrument_summary', None]['annual_trading_days'] == 52.0
    # 1 valid H1 week: A=-0.50 (*52=-26.0 vs old -126.0), B=-0.01 (*52=-0.52 vs old -2.52)
    assert ts_by['per_instrument', 'A']['returns'] == pytest.approx(-26.0, abs=1e-10)
    assert ts_by['per_instrument', 'B']['returns'] == pytest.approx(-0.52, abs=1e-10)
    cs_pm = cs_res.portfolio_metrics[0]
    assert cs_pm['annual_trading_days'] == 52.0
    # CS: (0.5*(-0.50) + (-0.5)*(+0.01)) / 0.5 * 52 = -26.52 (vs old -128.52)
    assert cs_pm['returns'] == pytest.approx(-26.52, abs=1e-10)

    # NERE-3476 R1 P1-3: RTH weekly cross-sectional evaluation resolves view-native week owner (UTC_24X7 + NYSE RTH)
    from utils.time_axis import BarSchedule

    rth_cal = SessionCalendar('UTC_24X7', '2025-01-01', '2025-03-01', rth_reference_calendar='NYSE')
    rth_slots = BarSchedule(rth_cal, '1w', view='RTH').session_slots().iloc[:5]
    rth_bars = pd.concat([pd.DataFrame({
        'timestamp_utc': rth_slots.start_utc, 'instrument_id': asset, 'frequency': '1w',
        'open': 100.0, 'high': 103.0, 'low': 97.0, 'volume': 1.0,
        'close': [100.0, 100.0 + sign, 100.0 + 2 * sign, 100.0 + sign, 100.0 + 2 * sign],
        'factor_value': float(sign), 'source': 'SYNTHETIC', 'data_version': 'v1',
    }) for asset, sign in (('A', 1), ('B', -1))], ignore_index=True)
    rth_bounds = (rth_slots.start_utc.iloc[0], rth_slots.end_utc.iloc[-1] - pd.Timedelta(seconds=1))
    rth_bars.attrs['raw_coverage_by_key'] = {(a, '1w'): rth_bounds for a in ('A', 'B')}
    rth_labeler = BarReturnLabeler(
        rth_cal, horizons=[1], view='RTH', boundary_policy='cross_session', continuous_source='unadjusted_spot',
    )
    rth_row = evaluate_bars(
        rth_bars, labeler=rth_labeler, analysis_mode='cross_sectional', min_cross_section_size=2, n_quantiles=2,
    ).portfolio_metrics[0]
    assert (rth_row['status'], rth_row['n_days'], rth_row['annual_trading_days']) == ('ok', 4, 52.0)


def test_sparse_w_mon_and_prefix_invariance_i1_i2_nere3476():
    """NERE-3476 Spec-First #2/#3/#4 (I1/I2): W-MON sparse calendar, intraday zero-drift, and 2y->1y prefix invariance."""
    from backtest_and_analysis.time_series import evaluate_slot

    w_mon = SessionCalendar('W_MON', '2025-01-01', '2025-02-15', custom_sessions={
        'timezone': 'UTC', 'weekdays': [0],
        'segments': [{'open': '09:00', 'close': '13:00', 'open_day_offset': 0, 'close_day_offset': 0}],
    })
    # W-MON intraday 1h -> session-aggregated annualization is 365/7 (never 252 and never multiplied by 4 bars/session)
    w_days = w_mon.sessions('2025-01-06', '2025-01-27')
    bars_1h = pd.concat([
        pd.DataFrame({
            'timestamp_utc': pd.date_range(f'{d.strftime("%Y-%m-%d")}T09:00Z', periods=4, freq='1h'),
            'instrument_id': 'M', 'frequency': '1h',
            'open': 100.0, 'high': 102.0, 'low': 99.0, 'close': [101.0, 102.0, 101.5, 102.5],
            'volume': 1.0, 'source': 'SYNTHETIC', 'data_version': 'v1', 'factor_value': 1.0,
        })
        for d in w_days
    ], ignore_index=True)
    res_1h = evaluate_bars(bars_1h, labeler=BarReturnLabeler(w_mon, horizons=[1]), analysis_mode='time_series')
    assert all(r['annual_trading_days'] == pytest.approx(365.0 / 7.0) for r in res_1h.portfolio_metrics)

    # I1 Prefix Invariance via native evaluate_slot: multi-period 1w panel truncated to prefix vs future-mutated suffix
    utc_win = SessionCalendar('UTC_24X7', '2024-12-23', '2025-07-13')
    grid_win = utc_win.bar_grid('1w', '2025-01-05', '2025-07-06')
    ts_win = pd.DatetimeIndex(grid_win['timestamp_utc'][:25])
    sids_win = [str(s) for s in grid_win['session_id'][:25]]
    rows_win = []
    for inst, sign in (('A', 1.0), ('B', -1.0)):
        px = 100.0
        for i, (t_utc, sid) in enumerate(zip(ts_win, sids_win)):
            rows_win.append(dict(
                timestamp_utc=t_utc, session_id=sid, instrument_id=inst, frequency='1w',
                open=px, high=px, low=px, close=px, volume=100.0,
            ))
            px *= 1.0 + sign * (0.01 if i % 2 == 0 else 0.02)
    bars_win = pd.DataFrame(rows_win)
    factors_win = pd.DataFrame([
        dict(timestamp_utc=t_utc, instrument_id=inst, factor_value=fv)
        for t_utc in ts_win[:24]
        for inst, fv in (('A', 1.0), ('B', -1.0))
    ])
    split_mid = {'train_end': ts_win[11].isoformat(), 'oos_start': ts_win[12].isoformat()}
    slot_win = _build_weekly_test_slot(utc_win, bars_win, slot_id='utc_1w_i1')
    full_split = {
        r['split']: r for r in evaluate_slot(
            slot_win, factors_win, frequency='1w', start_date='2025-01-05', end_date=sids_win[23],
            instruments=['A', 'B'], horizons=[1], entry_offset_bars=0,
            analysis_mode='cross_sectional', split=split_mid, min_cross_section_size=2, n_quantiles=2, hac_lag=0,
        ).portfolio_metrics
    }
    mut_bars = bars_win.copy()
    # Mutate strictly past train_end + H1 exit (ts_win[13:]) to verify I1 prefix invariance
    mut_bars.loc[mut_bars['timestamp_utc'] >= ts_win[13], 'close'] *= 5.0
    slot_mut = _build_weekly_test_slot(utc_win, mut_bars, slot_id='utc_1w_i1')
    mut_split = {
        r['split']: r for r in evaluate_slot(
            slot_mut, factors_win, frequency='1w', start_date='2025-01-05', end_date=sids_win[23],
            instruments=['A', 'B'], horizons=[1], entry_offset_bars=0,
            analysis_mode='cross_sectional', split=split_mid, min_cross_section_size=2, n_quantiles=2, hac_lag=0,
        ).portfolio_metrics
    }
    factors_prefix = factors_win[factors_win['timestamp_utc'] <= ts_win[11]].copy()
    trunc_full = evaluate_slot(
        slot_win, factors_prefix, frequency='1w', start_date='2025-01-05', end_date=sids_win[11],
        instruments=['A', 'B'], horizons=[1], entry_offset_bars=0,
        analysis_mode='cross_sectional', min_cross_section_size=2, n_quantiles=2, hac_lag=0,
    ).portfolio_metrics[0]
    assert full_split['train']['annual_trading_days'] == 52.0
    assert mut_split['train']['annual_trading_days'] == 52.0
    assert trunc_full['annual_trading_days'] == 52.0
    assert full_split['train']['returns'] == pytest.approx(mut_split['train']['returns'], abs=1e-12)
    assert full_split['train']['sharpe'] == pytest.approx(mut_split['train']['sharpe'], abs=1e-12)


@pytest.mark.parametrize('freq', ['2d', '48h'])
def test_nere3502_multiday_precomputed_label_annualization(freq):
    """NERE-3502 CB-5 (I2): valid fixed-duration multi-day precomputed labels (2d/48h) annualize on 252.0."""
    times = pd.date_range('2025-01-06T00:00Z', periods=6, freq=freq)
    step = pd.Timedelta(freq)
    frame = pd.DataFrame(dict(
        instrument_id='A', frequency=freq, entry_offset_bars=1, horizon_bars=1,
        signal_timestamp=times, signal_available_at=times + step,
        entry_timestamp=times + step, exit_bar_timestamp=times + step,
        exit_timestamp=times + 2 * step,
        entry_price=100.0, exit_price=[101.0, 102.0, 101.0, 102.0, 101.0, 102.0],
        price_change_points=[1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        return_pct=[1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        status='valid', exclusion_reason=None,
        factor_value=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ))
    res = TimeSeriesEvaluator(analysis_mode='time_series').evaluate(frame)
    assert res.portfolio_metrics
    assert all(row['annual_trading_days'] == 252.0 for row in res.portfolio_metrics)


@pytest.mark.parametrize('bad_freq', ['1M', 'invalid_freq'])
def test_nere3502_unsupported_monthly_frequency_still_fails_closed(bad_freq):
    """NERE-3502 CB-5: unsupported monthly/invalid frequencies remain fail-closed with ValueError."""
    from backtest_and_analysis.time_series.evaluator import _portfolio_annual_trading_days

    with pytest.raises(ValueError, match='Unsupported frequency'):
        _portfolio_annual_trading_days({None: None}, ('A',), frequency=bad_freq)
