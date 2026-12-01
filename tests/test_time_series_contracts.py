"""Synthetic contract checks, independent of market data and research execution."""
from dataclasses import FrozenInstanceError, asdict
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.time_series import (
    EXCLUSION_PRIORITY, Bar, ContractValidationError, DuplicateKeyError,
    ExclusionReason, FactorValue, LabelRecord, ResultIdentity, invalid_price_mask,
    primary_exclusion_reason, primary_exclusion_reasons, sha256_file,
    validate_bar_frame, validate_factor_frame,
)


T = pd.Timestamp('2026-12-01T14:30Z')


def bar(**changes) -> Bar:
    return Bar(**(dict(instrument_id='NQZ26', timestamp_utc=T, frequency='1min',
                      open=101., high=107., low=100., close=106., volume=0.,
                      source='SYNTHETIC', data_version='v1') | changes))


def label(**changes) -> LabelRecord:
    return LabelRecord(**(dict(
        instrument_id='NQZ26', frequency='1min', entry_offset_bars=1, horizon_bars=5,
        signal_timestamp=T, signal_available_at=T + pd.Timedelta('1min'),
        entry_timestamp=T + pd.Timedelta('1min'),
        exit_bar_timestamp=T + pd.Timedelta('5min'), exit_timestamp=T + pd.Timedelta('6min'),
        entry_price=101., exit_price=106., price_change_points=5.,
        return_pct=(106 / 101 - 1) * 100, status='valid', exclusion_reason=None,
    ) | changes))


def bar_frame() -> pd.DataFrame:
    return pd.DataFrame([asdict(bar()), asdict(bar(instrument_id='ESZ26')),
                         asdict(bar(timestamp_utc=T + pd.Timedelta('1min')))], index=[9, 2, 5])


def factor_frame() -> pd.DataFrame:
    return pd.DataFrame(dict(timestamp_utc=[T + pd.Timedelta('1min'), T, T],
                             instrument_id=['NQZ26', 'NQZ26', 'ESZ26'],
                             factor_value=[np.nan, 2., -3.]), index=[9, 2, 5])


def identity(**changes) -> ResultIdentity:
    return ResultIdentity(**(dict(config_hash='a' * 64,
                                 input_file_hashes={'b.csv': 'b' * 64, 'a.csv': 'c' * 64},
                                 calendar_hash='d' * 64, code_version='b989fefa',
                                 result_schema_version='time_series.v1') | changes))


def test_bar_end_and_frozen_records():
    assert bar().bar_end_utc == T + pd.Timedelta('1min')
    assert bar(frequency='5min').bar_end_utc == T + pd.Timedelta('5min')
    assert bar().has_valid_prices
    assert bar(open=101, high=101, low=101, close=101).has_valid_prices
    for record in (bar(), FactorValue(T, 'NQZ26', 1.), label(), identity()):
        with pytest.raises(FrozenInstanceError):
            record.instrument_id = 'changed'


def test_native_datetime_preserves_submicrosecond_frequency():
    start = T.to_pydatetime()
    assert bar(timestamp_utc=start, frequency='1ns').bar_end_utc == T + pd.Timedelta('1ns')
    assert label(frequency='1ns', horizon_bars=1, signal_timestamp=start,
                 signal_available_at=T + pd.Timedelta('1ns'),
                 entry_timestamp=T + pd.Timedelta('1ns'),
                 exit_bar_timestamp=T + pd.Timedelta('1ns'),
                 exit_timestamp=T + pd.Timedelta('2ns'))


def test_bar_frame_rejects_nonzero_timezone_named_utc():
    frame = bar_frame()
    frame['timestamp_utc'] = frame.timestamp_utc.dt.tz_convert(timezone(timedelta(hours=1), 'UTC'))
    with pytest.raises(ContractValidationError, match='UTC'):
        validate_bar_frame(frame)


@pytest.mark.parametrize('timestamp', [T.to_pydatetime(), datetime(2026, 12, 1, tzinfo=timezone.utc),
                                      datetime(2026, 12, 1, tzinfo=ZoneInfo('UTC'))])
def test_accept_utc_datetimes(timestamp):
    assert bar(timestamp_utc=timestamp).timestamp_utc == timestamp
    assert FactorValue(timestamp, 'A', 0.).timestamp_utc == timestamp


@pytest.mark.parametrize('timestamp', [T.tz_localize(None), T.tz_convert('America/New_York'),
                                      T.tz_convert('Europe/London'), pd.NaT, None, str(T), 0,
                                      datetime(2026, 12, 1, tzinfo=timezone(timedelta(hours=1), 'UTC'))])
def test_reject_naive_non_utc_missing_and_wrong_timestamp_types(timestamp):
    with pytest.raises(ContractValidationError, match='UTC'):
        bar(timestamp_utc=timestamp)
    with pytest.raises(ContractValidationError, match='UTC'):
        FactorValue(timestamp, 'A', 1.)


@pytest.mark.parametrize('field', ['instrument_id', 'source', 'data_version'])
@pytest.mark.parametrize('value', ['', '  ', None, 123, b'A'])
def test_bar_text_fields(field, value):
    with pytest.raises(ContractValidationError, match=field):
        bar(**{field: value})


@pytest.mark.parametrize('frequency', ['', 'not-a-frequency', '0min', '-1min', 'NaT', '1M', None, 1])
def test_invalid_frequency_scalar_and_frame(frequency):
    with pytest.raises(ContractValidationError, match='frequency'):
        bar(frequency=frequency)
    frame = bar_frame()
    frame['frequency'] = frequency
    with pytest.raises(ContractValidationError, match='frequency'):
        validate_bar_frame(frame)


@pytest.mark.parametrize('value', [-1., np.nan, np.inf, -np.inf, '1', None, True, 1j])
def test_invalid_volume(value):
    with pytest.raises(ContractValidationError, match='volume'):
        bar(volume=value)
    frame = bar_frame()
    frame['volume'] = value
    with pytest.raises(ContractValidationError, match='volume'):
        validate_bar_frame(frame)


@pytest.mark.parametrize('field', ['open', 'high', 'low', 'close'])
@pytest.mark.parametrize('value', [True, '101', None, 1j])
def test_price_type_is_structural(field, value):
    with pytest.raises(ContractValidationError, match=field):
        bar(**{field: value})
    frame = bar_frame()
    frame[field] = value
    with pytest.raises(ContractValidationError, match=field):
        validate_bar_frame(frame)


@pytest.mark.parametrize('changes', [
    {'open': np.nan}, {'high': np.nan}, {'low': np.nan}, {'close': np.nan},
    {'open': 0}, {'high': 0}, {'low': 0}, {'close': -1},
    {'open': np.inf}, {'close': -np.inf}, {'high': 102}, {'low': 102},
    {'low': 110, 'high': 109},
])
def test_price_anomalies_survive_validation_and_are_flagged(changes):
    bad = bar(**changes)
    assert not bad.has_valid_prices
    frame = pd.DataFrame([asdict(bar()), asdict(bad)], index=[7, 3])
    pd.testing.assert_series_equal(invalid_price_mask(frame),
                                   pd.Series([False, True], index=[7, 3], name='invalid_price'))
    validated = validate_bar_frame(frame.assign(instrument_id=['A', 'B']))
    assert len(validated) == 2
    assert invalid_price_mask(validated).tolist() == [False, True]


@pytest.mark.parametrize('value', [0., -1., np.nan, np.float64(1)])
def test_factor_allows_nan_and_signed_finite_values(value):
    result = FactorValue(T, 'A', value)
    assert result.factor_value == value or np.isnan(result.factor_value)


@pytest.mark.parametrize('value', [np.inf, -np.inf, '1', None, True, 1j])
def test_factor_rejects_infinite_and_wrong_types(value):
    with pytest.raises(ContractValidationError, match='factor_value'):
        FactorValue(T, 'A', value)
    frame = factor_frame()
    frame['factor_value'] = value
    with pytest.raises(ContractValidationError, match='factor_value'):
        validate_factor_frame(frame)


@pytest.mark.parametrize('value', ['', None, 1])
def test_factor_rejects_bad_instrument(value):
    with pytest.raises(ContractValidationError, match='instrument_id'):
        FactorValue(T, value, 1.)


@pytest.mark.parametrize('make,validate,key', [
    (bar_frame, validate_bar_frame, ['instrument_id', 'timestamp_utc', 'frequency']),
    (factor_frame, validate_factor_frame, ['timestamp_utc', 'instrument_id']),
])
def test_frame_sort_preserves_values_rows_columns_index_and_input(make, validate, key):
    original = make().assign(extra=['first', 'second', 'third'])
    before = original.copy(deep=True)
    expected = original.sort_values(key, kind='stable')
    pd.testing.assert_frame_equal(validate(original), expected)
    pd.testing.assert_frame_equal(validate(original.sample(frac=1, random_state=17)), expected)
    pd.testing.assert_frame_equal(original, before)
    assert validate(original) is not original


@pytest.mark.parametrize('make,validate', [(bar_frame, validate_bar_frame),
                                         (factor_frame, validate_factor_frame)])
def test_duplicate_keys_report_actual_key(make, validate):
    frame = make()
    frame = pd.concat([frame, frame.iloc[:1]])
    with pytest.raises(DuplicateKeyError, match='NQZ26') as error:
        validate(frame)
    assert 'timestamp_utc' in str(error.value)
    assert '2026-12-01' in str(error.value)
    assert isinstance(error.value, ContractValidationError)


def test_bar_frequency_is_part_of_key():
    frame = pd.DataFrame([asdict(bar()), asdict(bar(frequency='5min'))])
    assert len(validate_bar_frame(frame)) == 2


@pytest.mark.parametrize('make,validate', [(bar_frame, validate_bar_frame),
                                         (factor_frame, validate_factor_frame)])
@pytest.mark.parametrize('change', ['missing', 'duplicate_column', 'naive', 'non_utc', 'nat',
                                  'strings', 'empty_id', 'numeric_id', 'bytes_id'])
def test_frame_structure(make, validate, change):
    frame = make()
    if change == 'missing':
        frame = frame.drop(columns='instrument_id')
    elif change == 'duplicate_column':
        frame = pd.concat([frame, frame[['instrument_id']]], axis=1)
    elif change == 'naive':
        frame['timestamp_utc'] = frame.timestamp_utc.dt.tz_localize(None)
    elif change == 'non_utc':
        frame['timestamp_utc'] = frame.timestamp_utc.dt.tz_convert('America/New_York')
    elif change == 'nat':
        frame.loc[frame.index[0], 'timestamp_utc'] = pd.NaT
    elif change == 'strings':
        frame['timestamp_utc'] = frame.timestamp_utc.astype(str)
    elif change == 'empty_id':
        frame.loc[frame.index[0], 'instrument_id'] = ' '
    elif change == 'numeric_id':
        frame.loc[frame.index[0], 'instrument_id'] = 123
    elif change == 'bytes_id':
        frame.loc[frame.index[0], 'instrument_id'] = b'A'
    with pytest.raises(ContractValidationError):
        validate(frame)


@pytest.mark.parametrize('field', ['source', 'data_version'])
@pytest.mark.parametrize('value', ['', None, 1, b'SYNTHETIC'])
def test_bar_frame_metadata(field, value):
    frame = bar_frame()
    frame[field] = value
    with pytest.raises(ContractValidationError, match=field):
        validate_bar_frame(frame)


def test_empty_typed_frames_and_nullable_values():
    assert validate_bar_frame(bar_frame().iloc[:0]).empty
    assert validate_factor_frame(factor_frame().iloc[:0]).empty
    assert invalid_price_mask(bar_frame().iloc[:0]).empty
    frame = bar_frame()
    frame['close'] = pd.array([pd.NA, 106., 106.], dtype='Float64')
    assert invalid_price_mask(frame).tolist() == [True, False, False]
    assert len(validate_bar_frame(frame)) == 3
    factors = factor_frame()
    factors['factor_value'] = factors.factor_value.astype('Float64')
    assert len(validate_factor_frame(factors)) == 3


@pytest.mark.parametrize('validate', [validate_bar_frame, validate_factor_frame, invalid_price_mask,
                                     primary_exclusion_reasons])
def test_dataframe_required(validate):
    with pytest.raises(ContractValidationError, match='DataFrame'):
        validate([])


def test_exclusion_priority_all_32_combinations_scalar_and_vector():
    expected_order = ['factor_missing', 'insufficient_history', 'session_boundary',
                      'missing_bar', 'invalid_price']
    assert [r.value for r in EXCLUSION_PRIORITY] == expected_order
    combinations = list(product([False, True], repeat=5))
    expected = []
    for combination in combinations:
        flags = dict(zip(EXCLUSION_PRIORITY, combination))
        winner = next((r for r in EXCLUSION_PRIORITY if flags[r]), None)
        assert primary_exclusion_reason(flags) is winner
        expected.append(winner)
    frame = pd.DataFrame(combinations, columns=expected_order, index=range(31, -1, -1))
    pd.testing.assert_series_equal(primary_exclusion_reasons(frame),
                                   pd.Series(expected, index=frame.index, name='exclusion_reason'))
    assert primary_exclusion_reason({}) is None
    assert primary_exclusion_reasons(frame.iloc[:0]).empty
    assert primary_exclusion_reasons(frame.rename(columns=dict(zip(expected_order, EXCLUSION_PRIORITY)))).tolist() == expected


@pytest.mark.parametrize('flags', [{'unknown': True}, {ExclusionReason.MISSING_BAR: 1},
                                  {ExclusionReason.MISSING_BAR: None}, []])
def test_bad_scalar_exclusion_flags(flags):
    with pytest.raises(ContractValidationError):
        primary_exclusion_reason(flags)


@pytest.mark.parametrize('change', ['missing', 'null', 'integer'])
def test_bad_vector_exclusion_flags(change):
    frame = pd.DataFrame([[False] * 5], columns=[r.value for r in EXCLUSION_PRIORITY])
    if change == 'missing':
        frame = frame.drop(columns='missing_bar')
    elif change == 'null':
        frame['missing_bar'] = pd.Series([pd.NA], dtype='boolean')
    else:
        frame['missing_bar'] = 1
    with pytest.raises(ContractValidationError):
        primary_exclusion_reasons(frame)


def test_label_percent_units_and_absolute_tolerance():
    record = label()
    assert record.return_pct == pytest.approx(4.950495049504955)
    assert record.price_change_points == 5
    assert label(return_pct=record.return_pct + 0.5e-9)
    assert label(price_change_points=5 + 0.5e-9)
    with pytest.raises(ContractValidationError, match='return_pct'):
        label(return_pct=5 / 101)
    with pytest.raises(ContractValidationError, match='return_pct'):
        label(return_pct=record.return_pct + 2e-9)
    with pytest.raises(ContractValidationError, match='price_change_points'):
        label(price_change_points=5 + 2e-9)
    assert label(entry_price=106., exit_price=101., price_change_points=-5.,
                 return_pct=(101 / 106 - 1) * 100)


@pytest.mark.parametrize('field', ['entry_offset_bars', 'horizon_bars'])
@pytest.mark.parametrize('value', [0, -1, 1.5, True, None, '1'])
def test_label_positive_integer_bar_counts(field, value):
    with pytest.raises(ContractValidationError, match=field):
        label(**{field: value})


@pytest.mark.parametrize('changes', [
    {'status': 'bad'}, {'exclusion_reason': ExclusionReason.MISSING_BAR},
    {'status': 'excluded'}, {'status': 'excluded', 'exclusion_reason': 'missing_bar'},
    {'instrument_id': ''}, {'frequency': '0min'},
    {'signal_available_at': T}, {'entry_timestamp': T},
    {'entry_timestamp': T + pd.Timedelta('6min')},
    {'exit_bar_timestamp': T}, {'exit_timestamp': T + pd.Timedelta('5min')},
    {'exit_timestamp': T},
])
def test_label_status_and_time_invariants(changes):
    with pytest.raises(ContractValidationError):
        label(**changes)


@pytest.mark.parametrize('field', ['signal_timestamp', 'signal_available_at', 'entry_timestamp',
                                  'exit_bar_timestamp', 'exit_timestamp'])
@pytest.mark.parametrize('value', [None, pd.NaT, T.tz_localize(None), T.tz_convert('Asia/Shanghai')])
def test_label_requires_utc_and_valid_record_times(field, value):
    with pytest.raises(ContractValidationError):
        label(**{field: value})


@pytest.mark.parametrize('field', ['entry_price', 'exit_price', 'price_change_points', 'return_pct'])
@pytest.mark.parametrize('value', [None, np.nan, np.inf, -np.inf, '1', True])
def test_valid_label_requires_finite_numbers(field, value):
    with pytest.raises(ContractValidationError, match=field):
        label(**{field: value})


@pytest.mark.parametrize('field', ['entry_price', 'exit_price'])
@pytest.mark.parametrize('value', [0., -1.])
def test_valid_label_requires_positive_prices(field, value):
    with pytest.raises(ContractValidationError, match=field):
        label(**{field: value})


def test_excluded_label_allows_missing_execution_fields_but_checks_supplied_times():
    empty = dict(entry_timestamp=None, exit_bar_timestamp=None, exit_timestamp=None,
                 entry_price=None, exit_price=None, price_change_points=None, return_pct=None,
                 status='excluded', exclusion_reason=ExclusionReason.INSUFFICIENT_HISTORY)
    assert label(**empty).status == 'excluded'
    assert label(status='excluded', exclusion_reason=ExclusionReason.INVALID_PRICE,
                 entry_price=np.nan, exit_price=0., return_pct=None)
    for changes in ({'signal_timestamp': None}, {'signal_available_at': None},
                    {'entry_timestamp': T}, {'exit_bar_timestamp': T},
                    {'exit_timestamp': T.tz_localize(None)}, {'entry_price': 'bad'},
                    {'entry_timestamp': T + pd.Timedelta('3min'),
                     'exit_timestamp': T + pd.Timedelta('2min')}):
        with pytest.raises(ContractValidationError):
            label(**(empty | changes))


def test_sha256_file_bytes_and_missing_file(tmp_path: Path):
    path = tmp_path / 'synthetic.bin'
    content = b'abc\x00\n' * 300000
    path.write_bytes(content)
    assert sha256_file(path) == hashlib.sha256(content).hexdigest()
    assert sha256_file(str(path)) == sha256_file(path)
    path.write_bytes(b'')
    assert sha256_file(path) == hashlib.sha256(b'').hexdigest()
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / 'missing')


def test_identity_hash_is_canonical_and_mapping_immutable():
    record = identity()
    reverse = identity(input_file_hashes={'a.csv': 'c' * 64, 'b.csv': 'b' * 64})
    assert record.identity_hash() == reverse.identity_hash()
    payload = dict(config_hash=record.config_hash, input_file_hashes=dict(record.input_file_hashes),
                   calendar_hash=record.calendar_hash, code_version=record.code_version,
                   result_schema_version=record.result_schema_version)
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert record.identity_hash() == expected
    source = {'a.csv': 'a' * 64}
    copied = identity(input_file_hashes=source)
    before = copied.identity_hash()
    source['a.csv'] = 'f' * 64
    assert copied.identity_hash() == before
    with pytest.raises(TypeError):
        copied.input_file_hashes['a.csv'] = 'f' * 64


@pytest.mark.parametrize('changes', [
    {'config_hash': 'e' * 64}, {'calendar_hash': 'e' * 64}, {'code_version': 'new-code'},
    {'result_schema_version': 'v2'}, {'input_file_hashes': {'a.csv': 'e' * 64}},
    {'input_file_hashes': {'renamed.csv': 'c' * 64, 'b.csv': 'b' * 64}},
])
def test_identity_hash_changes_with_every_field(changes):
    assert identity().identity_hash() != identity(**changes).identity_hash()


@pytest.mark.parametrize('changes', [
    {'config_hash': ''}, {'calendar_hash': 'x' * 64}, {'config_hash': 1},
    {'calendar_hash': 'A' * 64}, {'code_version': ''}, {'result_schema_version': None},
    {'input_file_hashes': []}, {'input_file_hashes': {'': 'a' * 64}},
    {'input_file_hashes': {'a.csv': 'invalid'}}, {'input_file_hashes': {1: 'a' * 64}},
])
def test_identity_field_validation(changes):
    with pytest.raises(ContractValidationError):
        identity(**changes)


@pytest.mark.parametrize('legacy_mod, new_mod, names', [
    ('backtest_and_analysis.time_series.contracts', 'utils.contracts.bar_contracts', (
        'BAR_COLUMNS', 'BAR_KEY', 'EXCLUSION_PRIORITY', 'FACTOR_COLUMNS', 'FACTOR_KEY',
        'PRICE_COLUMNS', 'Bar', 'ContractValidationError', 'DuplicateKeyError',
        'ExclusionReason', 'ExecutionConvention', 'ExecutionRules', 'FactorValue',
        'LabelRecord', 'ResultIdentity', 'invalid_price_mask', 'primary_exclusion_reason',
        'primary_exclusion_reasons', 'sha256_file', 'validate_bar_frame',
        'validate_factor_frame', '_utc', '_duration', '_text',
    )),
    ('backtest_and_analysis.time_series.csv_reader', 'utils.contracts.csv_reader', (
        'BarAvailability', 'BarStatus', 'filter_bars_by_view',
        'read_bar_csv', 'read_factor_csv', '_record_raw_coverage',
    )),
    ('backtest_and_analysis.evaluation.labels', 'utils.contracts.bar_contracts', (
        'ExecutionConvention', 'ExecutionRules', '_price_returns',
    )),
    ('data_pipeline.loaders._transactions', 'utils.db_transactions', (
        'atomic_import', 'import_transaction',
    )),
    ('data_pipeline.loaders.market_bar_importer', 'utils.bars.metadata', (
        'METADATA_COLUMNS', 'OPTIONAL_METADATA_COLUMNS', 'ALL_METADATA_COLUMNS',
        'calendar_name', 'instrument_calendar', '_calendar_key',
        'validate_instrument_metadata', 'calendars_for_bars', 'store_instrument_metadata',
    )),
    ('backtest_and_analysis.time_series.factor_bridge', 'utils.contracts.factor_bridge', (
        'continuous_factor_input', 'bar_factor_frame', 'incomplete_bar_keys',
        'mask_incomplete_bars', 'session_grid', 'session_rolling',
        'session_daily_frame', 'session_daily_pricing', 'read_slot_factor_values',
    )),
    ('backtest_and_analysis.forward_returns_calculator', 'utils.contracts.stats', (
        'newey_west_mean_test',
    )),
])
def test_legacy_contract_reexports_preserve_identity(legacy_mod, new_mod, names):
    from importlib import import_module

    legacy = import_module(legacy_mod)
    target = import_module(new_mod)
    for name in names:
        assert getattr(legacy, name) is getattr(target, name), f'{legacy_mod}.{name}'


def test_contracts_package_init_is_docstring_only():
    import ast

    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / 'utils/contracts/__init__.py').read_text(encoding='utf-8'))
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr)
    assert ast.get_docstring(tree) is not None


@pytest.mark.parametrize('relpath, forbidden_roots', [
    ('utils/contracts/bar_contracts.py', ('slots', 'data_pipeline', 'backtest_and_analysis', 'factor_synthesis', 'tools', 'scripts')),
    ('utils/contracts/csv_reader.py', ('slots', 'data_pipeline', 'backtest_and_analysis', 'factor_synthesis', 'tools', 'scripts')),
    ('utils/db_transactions.py', ('slots', 'data_pipeline', 'backtest_and_analysis', 'factor_synthesis', 'tools', 'scripts')),
    ('utils/bars/metadata.py', ('slots', 'data_pipeline', 'backtest_and_analysis', 'factor_synthesis', 'tools', 'scripts')),
    ('utils/session_calendar.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/bars/source.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/data_revision.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/market_factor/__init__.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/market_factor/reader.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/market_factor/writer.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/market_factor_store.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/contracts/factor_bridge.py', ('slots', 'data_pipeline', 'backtest_and_analysis', 'factor_synthesis', 'tools', 'scripts')),
    ('utils/contracts/stats.py', ('slots', 'data_pipeline', 'backtest_and_analysis', 'factor_synthesis', 'tools', 'scripts')),
    ('utils/bars/continuous.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/bars/builder.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/bars/futures_roll.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/factor_core/bar_bridge.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/factor_core/cache.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/factor_core/slot_fast_path.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/market_factor/bridge.py', ('backtest_and_analysis', 'data_pipeline')),
    ('utils/duckdb_results_writer.py', ('backtest_and_analysis', 'data_pipeline')),
    ('slots/declarative/slot.py', ('backtest_and_analysis',)),
    ('slots/futures/slot.py', ('backtest_and_analysis',)),
    ('slots/jq_ashare_local/panel.py', ('backtest_and_analysis',)),
    ('slots/jq_ashare_local/universe.py', ('backtest_and_analysis',)),
])
def test_layer1_modules_have_no_reverse_imports(relpath, forbidden_roots):
    import ast

    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / relpath).read_text(encoding='utf-8'))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.extend(a.name for a in node.names if a.name.split('.')[0] in forbidden_roots)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split('.')[0] in forbidden_roots:
                hits.append(node.module)
    assert hits == [], f'{relpath} imported forbidden modules: {hits}'


def test_moved_execution_convention_and_bar_frame_equivalence():
    from backtest_and_analysis.evaluation.labels import ExecutionConvention as LegacyConvention
    from utils.contracts.bar_contracts import (
        ExecutionConvention as NewConvention,
        validate_bar_frame as new_validate_bar_frame,
    )

    assert LegacyConvention.OPEN_TO_CLOSE is NewConvention.OPEN_TO_CLOSE
    assert LegacyConvention.CLOSE_TO_CLOSE is NewConvention.CLOSE_TO_CLOSE
    np.testing.assert_allclose(
        NewConvention.OPEN_TO_CLOSE.value.returns(np.array([100.]), np.array([105.])),
        np.array([5.]),
    )
    pd.testing.assert_frame_equal(new_validate_bar_frame(bar_frame()), validate_bar_frame(bar_frame()))


def test_bar_evaluation_has_no_cross_package_private_imports_and_no_layer1_scc():
    import ast
    from collections import defaultdict

    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / 'utils/bar_evaluation').glob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('backtest_and_analysis'):
                privates = [a.name for a in node.names if a.name.startswith('_')]
                assert privates == [], f'{path.name} imports private {privates} from {node.module}'

    files = {}
    for pkg in ('utils', 'slots', 'data_pipeline', 'backtest_and_analysis'):
        for f in (root / pkg).rglob('*.py'):
            rel = f.relative_to(root).as_posix()
            parts = rel[:-3].split('/')
            mod = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
            files[mod] = rel
            if parts[-1] == '__init__':
                files[f'{mod}.__init__'] = rel
    edges = defaultdict(set)
    for rel in set(files.values()):
        cur = rel[:-3].replace('/', '.')[:-9] if rel.endswith('/__init__.py') else rel[:-3].replace('/', '.')
        pkg_parts = cur.split('.') if rel.endswith('/__init__.py') else cur.split('.')[:-1]
        for node in ast.walk(ast.parse((root / rel).read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                cands = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = '.'.join(pkg_parts[:len(pkg_parts) - max(node.level - 1, 0)]) if node.level else ''
                tm = f'{base}.{node.module}'.strip('.') if node.level else (node.module or '')
                cands = [tm, *(f'{tm}.{a.name}'.strip('.') for a in node.names)]
            else:
                continue
            for cand in cands:
                ps = cand.split('.')
                target = next((files['.'.join(ps[:i])] for i in range(len(ps), 0, -1) if '.'.join(ps[:i]) in files), None)
                if target and target != rel:
                    edges[rel].add(target)
    idx, indices, low, stack, on_stack, cross_pkg = 0, {}, {}, [], set(), []
    def sc(v):
        nonlocal idx
        indices[v] = low[v] = idx; idx += 1; stack.append(v); on_stack.add(v)
        for w in edges[v]:
            if w not in indices: sc(w); low[v] = min(low[v], low[w])
            elif w in on_stack: low[v] = min(low[v], indices[w])
        if low[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop(); on_stack.remove(w); comp.append(w)
                if w == v: break
            if len(comp) > 1 and len({c.split('/')[0] for c in comp}) > 1:
                cross_pkg.append(sorted(comp))
    for v in sorted(set(files.values())):
        if v not in indices:
            sc(v)
    assert cross_pkg == [], f'Cross-package SCCs remain: {cross_pkg}'


def test_bar_factor_frame_strips_raw_input_fingerprint_attrs():
    from utils.contracts.factor_bridge import bar_factor_frame
    from utils.data_revision import frame_digest
    from utils.market_db.guards import require_single_market_db
    from utils.market_factor.bridge import factor_rows_on_grid

    source_attrs = {
        'db_id': 'cn_equity_jq_v1',
        'market_domain': 'cn_equity',
        'market_db': {'db_id': 'cn_equity_jq_v1', 'market_domain': 'cn_equity'},
        'market_databases': [{'db_id': 'cn_equity_jq_v1', 'market_domain': 'cn_equity'}],
        'market_db_identity': {'db_id': 'cn_equity_jq_v1', 'market_domain': 'cn_equity'},
    }
    friday = pd.Timestamp('2026-01-09T07:00Z')
    saturday = pd.Timestamp('2026-01-10T07:00Z')
    monday = pd.Timestamp('2026-01-12T07:00Z')
    idx = pd.DatetimeIndex([friday, monday], name='date')
    wide_a = pd.DataFrame({'A': [1.0, 2.0], 'B': [3.0, 4.0]}, index=idx)
    wide_b = pd.DataFrame({'A': [1.0, np.nan, 2.0], 'B': [3.0, np.nan, 4.0]},
                          index=pd.DatetimeIndex([friday, saturday, monday], name='date'))
    wide_a.attrs = {**source_attrs, 'factor_input_fingerprint': {'factor_input_sha256': 'a' * 64}}
    wide_b.attrs = {**source_attrs, 'factor_input_fingerprint': {'factor_input_sha256': 'b' * 64}}
    on_grid = factor_rows_on_grid(
        pd.Series(wide_b.index.isin(idx), index=wide_b.index), wide_b.notna().any(axis=1),
    )
    out_a, out_b = bar_factor_frame(wide_a), bar_factor_frame(wide_b.loc[on_grid])
    assert out_a.attrs == source_attrs and out_b.attrs == source_attrs
    assert 'factor_input_fingerprint' in wide_a.attrs
    assert frame_digest(out_a) == frame_digest(out_b)
    require_single_market_db(out_a)

    long_in = factor_frame()
    long_in.attrs = {**source_attrs, 'factor_input_fingerprint': {'factor_input_sha256': 'c' * 64}}
    long_out = bar_factor_frame(long_in)
    assert long_out.attrs == source_attrs
    assert 'factor_input_fingerprint' in long_in.attrs
    require_single_market_db(long_out)


@pytest.mark.parametrize('ts_method', ['time_series_zscore', 'time_series_rank'])
def test_cb3_ts_staleness_rejects_partial_calendar_coverage_and_emits_nan_with_full_calendar(ts_method):
    from factor_synthesis.pipeline.preprocessing import _attach_ts_calendar_context
    from utils import strategy_kernel as kernel
    from utils.session_calendar import SessionCalendar

    days = pd.bdate_range('2025-01-02', periods=65)
    cal = SessionCalendar.from_sessions(days, days[0], days[-1])
    history = pd.DataFrame(
        {'f': [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_product([days[:3], ['600000.SH']], names=['date', 'stock_code']),
    )
    _attach_ts_calendar_context(history, cal)
    assert len(history.attrs['_ts_trading_dates']) == 3

    raw_series = pd.Series({'600000.SH': 4.0})
    raw_frame = pd.DataFrame({'f': [4.0]}, index=pd.Index(['600000.SH'], name='stock_code'))
    methods = {'ALL': ts_method, '_ts_window': 3, '_ts_min_periods': 3}
    model = {'weights': {'f': 1.0}, 'standardization_method': methods, 'postprocess_cs_standardize': False}

    # Without full authoritative trading_dates covering asof=days[64], fail closed rather than silently standardize.
    with pytest.raises(ValueError, match='confirmed trading_dates'):
        kernel.time_series_standardize_at_asof(raw_series, 'f', ts_method, methods, history=history, asof=days[64])
    with pytest.raises(ValueError, match='confirmed trading_dates'):
        kernel.linear_signal(raw_frame, model, history=history, asof=days[64])

    # Partial left boundary or empty trading_dates must also fail closed when gap exceeds limit.
    with pytest.raises(ValueError, match='confirmed trading_dates'):
        kernel.time_series_standardize_at_asof(
            raw_series, 'f', ts_method, methods, history=history, asof=days[64], trading_dates=days[40:],
        )
    with pytest.raises(ValueError, match='confirmed trading_dates'):
        kernel.time_series_standardize_at_asof(
            raw_series, 'f', ts_method, methods, history=history, asof=days[64], trading_dates=[],
        )

    # With complete 65-day authoritative trading_dates, long-suspended stock emits NaN / empty score.
    asof_out = kernel.time_series_standardize_at_asof(
        raw_series, 'f', ts_method, methods, history=history, asof=days[64], trading_dates=days,
    )
    assert pd.isna(asof_out['600000.SH'])
    score_out, processed_out = kernel.linear_signal(raw_frame, model, history=history, asof=days[64], trading_dates=days)
    assert score_out.empty
    assert pd.isna(processed_out.loc['600000.SH', 'f'])

    # Short unconfirmed gap whose mathematical upper bound <= max_staleness is not falsely rejected.
    short_out = kernel.time_series_standardize_at_asof(
        raw_series, 'f', ts_method, methods, history=history, asof=days[3],
    )
    expected_short = 2.449489742783178 if ts_method == 'time_series_zscore' else 1.0
    assert short_out['600000.SH'] == pytest.approx(expected_short)
