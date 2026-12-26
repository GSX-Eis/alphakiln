"""Cache correctness across sources, adjustment and user factor parameters."""
import inspect
import logging
from pathlib import Path
import pickle

import duckdb
from market_db_samples import declare_market_db
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import pandas as pd

from utils.factor_base import FactorBase
from utils.dynamic_stock_pool import StockFilter
from utils import parquet_cache

CALLS = []


@pytest.mark.parametrize('kind', [
    'corrupt_bytes', 'empty', 'row_numbers', 'date_strings', 'unnamed_dates',
    'duplicate_dates', 'missing_date', 'multiindex', 'duplicate_stocks',
    'numeric_stock', 'empty_stock',
])
def test_invalid_cache_payload_is_recomputed_and_replaced(tmp_path, caplog, kind):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=False)
    CALLS.clear()
    try:
        expected = item.get_factor_values()
        key = item._get_cache_key(item._get_raw_data_for_factor())
        cache_path = tmp_path/'cache'/(key+'.parquet')
        payload = expected.copy()
        if kind == 'corrupt_bytes':
            cache_path.write_bytes(b'not a valid parquet file')
        else:
            if kind == 'empty': payload = expected.iloc[:0]
            elif kind == 'row_numbers': payload.index = pd.Index([0, 1], name='date')
            elif kind == 'date_strings': payload.index = expected.index.strftime('%Y-%m-%d')
            elif kind == 'unnamed_dates': payload.index = expected.index.rename(None)
            elif kind == 'duplicate_dates': payload.index = pd.DatetimeIndex([expected.index[0]]*2, name='date')
            elif kind == 'missing_date': payload.index = pd.DatetimeIndex([expected.index[0], pd.NaT], name='date')
            elif kind == 'multiindex': payload.index = pd.MultiIndex.from_arrays([expected.index, ['A', 'A']])
            elif kind == 'duplicate_stocks': payload = pd.concat([expected, expected], axis=1)
            elif kind == 'numeric_stock': payload.columns = [1]
            elif kind == 'empty_stock': payload.columns = ['']
            if kind in ('duplicate_stocks', 'numeric_stock'):
                # Write a Parquet table directly for column shapes pandas rejects in from_pandas.
                if kind == 'duplicate_stocks':
                    tbl = pa.table({'A': [1.0, 2.0], '__dup__': [1.0, 2.0], 'date': expected.index})
                    tbl = tbl.rename_columns(['A', 'A', 'date'])
                    pq.write_table(tbl, cache_path)
                else:
                    cache_path.write_bytes(b'invalid numeric column schema')
            else:
                pq.write_table(pa.Table.from_pandas(payload, preserve_index=True), cache_path)
        with caplog.at_level(logging.WARNING):
            actual = item.get_factor_values()
        pd.testing.assert_frame_equal(actual, expected)
        assert len(CALLS) == 2
        assert '加载缓存失败' in caplog.text
        pd.testing.assert_frame_equal(item.get_factor_values(), expected)
        assert len(CALLS) == 2
    finally:
        item._duckdb_adapter.close()


@pytest.mark.parametrize('kind', ['all_nan', 'unsorted', 'intraday_timezone', 'object_values'])
def test_cache_validation_preserves_existing_normalized_output_contract(tmp_path, kind):
    item = CachedClose(None, 'valid', '2024-01-02', '2024-01-03',
                       stock_pool=['A'], cache_dir=str(tmp_path), data_bindings={})
    frame = pd.DataFrame({'A': [1., 2.]}, index=pd.date_range('2024-01-02', periods=2, name='date'))
    if kind == 'all_nan': frame[:] = np.nan
    elif kind == 'unsorted': frame = frame.iloc[::-1]
    elif kind == 'intraday_timezone': frame.index = frame.index.tz_localize('Asia/Shanghai') + pd.Timedelta(hours=15)
    elif kind == 'object_values': frame = frame.astype(object)
    frame.attrs['source'] = 'validation-probe'
    pd.testing.assert_frame_equal(FactorBase._normalize_factor_dataframe(frame, pd.DataFrame()), frame)
    item._save_to_cache(frame, 'factor-v3-valid')
    pd.testing.assert_frame_equal(item._load_from_cache('factor-v3-valid'), frame)


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('failure', ['write', 'replace', 'interrupt'])
def test_failed_cache_save_preserves_previous_file_and_cleans_scratch(tmp_path, monkeypatch, existing, failure):
    item = CachedClose(None, 'atomic', '2024-01-02', '2024-01-03',
                       stock_pool=['A'], cache_dir=str(tmp_path), data_bindings={})
    key = 'factor-v3-' + 'a' * 64
    target = tmp_path / (key + '.parquet')
    previous = pd.DataFrame({'A': [1., 2.]}, index=pd.date_range('2024-01-02', periods=2, name='date'))
    replacement = pd.DataFrame({'A': [3., 4.]}, index=previous.index)
    if existing:
        item._save_to_cache(previous, key)
    before = target.read_bytes() if existing else None

    def fail_write(table, where, *args, **kwargs):
        Path(where).write_bytes(b'partial parquet')
        if failure == 'interrupt':
            raise KeyboardInterrupt('simulated interruption')
        raise OSError('simulated write failure')

    def fail_replace(source, destination):
        raise OSError('simulated publication failure')

    if failure == 'replace':
        monkeypatch.setattr(parquet_cache.os, 'replace', fail_replace)
    else:
        monkeypatch.setattr(parquet_cache.pq, 'write_table', fail_write)
    if failure == 'interrupt':
        with pytest.raises(KeyboardInterrupt):
            item._save_to_cache(replacement, key)
    else:
        item._save_to_cache(replacement, key)
    assert (target.read_bytes() if target.exists() else None) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ([target.name] if existing else [])
    if existing:
        pd.testing.assert_frame_equal(item._load_from_cache(key), previous)


def test_cache_reader_sees_old_file_until_new_file_is_published(tmp_path, monkeypatch):
    item = CachedClose(None, 'atomic', '2024-01-02', '2024-01-03',
                       stock_pool=['A'], cache_dir=str(tmp_path), data_bindings={})
    key = 'factor-v3-' + 'b' * 64
    previous = pd.DataFrame({'A': [1., 2.]}, index=pd.date_range('2024-01-02', periods=2, name='date'))
    replacement = pd.DataFrame({'A': [3., 4.]}, index=previous.index)
    replacement.attrs['unit'] = 'factor'
    item._save_to_cache(previous, key)
    original_write = parquet_cache.pq.write_table

    def inspect_write(table, where, *args, **kwargs):
        pd.testing.assert_frame_equal(item._load_from_cache(key), previous)
        original_write(table, where, *args, **kwargs)
        pd.testing.assert_frame_equal(item._load_from_cache(key), previous)

    monkeypatch.setattr(parquet_cache.pq, 'write_table', inspect_write)
    item._save_to_cache(replacement, key)
    pd.testing.assert_frame_equal(item._load_from_cache(key), replacement)
    assert [p.name for p in tmp_path.iterdir()] == [key + '.parquet']


@pytest.mark.parametrize('operator', ['in', 'not_in'])
@pytest.mark.parametrize('container', [set, frozenset])
@pytest.mark.parametrize('members', [['A', 'B'], ['A', 2, None]])
def test_set_filters_reuse_cache_and_member_changes_invalidate(tmp_path, operator, container, members):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    original = container(members)
    condition = StockFilter('stock_code', operator, original)
    item = factor(path, tmp_path/'cache', pit_enabled=False, stock_filters=[condition])
    CALLS.clear()
    try:
        raw = item._get_raw_data_for_factor()
        first_key = item._get_cache_key(raw)
        assert first_key is not None
        first = item.get_factor_values()
        assert condition.value is original
        condition.value = container(reversed(members))
        assert item._get_cache_key(raw) == first_key
        pd.testing.assert_frame_equal(item.get_factor_values(), first)
        assert len(CALLS) == 1
        assert original == container(members)
        assert isinstance(condition.value, container)
        condition.value = container([*members, 'C'])
        assert item._get_cache_key(raw) != first_key
        item.get_factor_values()
        assert len(CALLS) == 2
        item.stock_filters = [StockFilter('stock_code', operator, ['A', 'B'])]
        ordered_key = item._get_cache_key(raw)
        item.stock_filters[0].value = ['B', 'A']
        assert item._get_cache_key(raw) != ordered_key
    finally:
        item._duckdb_adapter.close()


class CachedClose(FactorBase):
    scale = 1.0

    def _get_cache_inputs(self):
        return {'scale': self.scale, 'custom_parameter': getattr(self, 'custom_parameter', None)}

    def _get_raw_data_for_factor(self):
        return self._fetch_raw_data(['close'], table_name='price_data')

    def calculate_factor(self, data):
        CALLS.append(1)
        return data.pivot(index='date', columns='code', values='close') * self.scale


def make_store(path, scale):
    with duckdb.connect(str(path)) as conn:
        declare_market_db(conn, 'cn_equity')
        conn.execute('CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE)')
        conn.execute("INSERT INTO price_data_daily VALUES ('2024-01-02','A',?,1), ('2024-01-03','A',?,2)", [10*scale,12*scale])


def factor(path, cache, **options):
    return CachedClose(None, 'same_name', '2024-01-02', '2024-01-03', stock_pool=['A'],
                       cache_dir=str(cache), duckdb_path=str(path), **options)


def test_cache_reuses_identical_calculation_but_separates_sources_pit_and_parameters(tmp_path):
    a, b = tmp_path/'a.duckdb', tmp_path/'b.duckdb'
    make_store(a, 1); make_store(b, 10)
    CALLS.clear()
    factors = []
    try:
        first = factor(a, tmp_path/'cache', pit_enabled=False); factors.append(first)
        assert first.get_factor_values()['A'].tolist() == [10,12]
        assert first.get_factor_values()['A'].tolist() == [10,12]
        same = factor(a, tmp_path/'cache', pit_enabled=False); factors.append(same)
        same.get_factor_values()
        assert len(CALLS) == 1
        second = factor(b, tmp_path/'cache', pit_enabled=False); factors.append(second)
        assert second.get_factor_values()['A'].tolist() == [100,120]
        adjusted = factor(a, tmp_path/'cache', pit_enabled=True); factors.append(adjusted)
        assert adjusted.get_factor_values()['A'].tolist() == [10,12]
        adjusted.scale = 2
        assert adjusted.get_factor_values()['A'].tolist() == [20,24]
        assert len(CALLS) == 6
    finally:
        for item in factors:
            item._duckdb_adapter.close()


def test_borrowed_connection_mutation_invalidates_calculation_cache(tmp_path):
    with duckdb.connect() as conn:
        conn.execute("CREATE TABLE price_data_daily AS SELECT DATE '2024-01-02' date, 'A' stock_code, 10.0 AS close")
        item = CachedClose(conn, 'same_name', '2024-01-02', '2024-01-03', stock_pool=['A'],
                           cache_dir=str(tmp_path), pit_enabled=False)
        assert item.get_factor_values().iloc[0,0] == 10
        conn.execute('UPDATE price_data_daily SET close=20')
        assert item.get_factor_values().iloc[0,0] == 20


def test_unidentifiable_declared_parameter_disables_cache(tmp_path):
    path = tmp_path/'a.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=False)
    try:
        item.custom_parameter = object()
        assert item._get_cache_key(item._get_raw_data_for_factor()) is None
        item.get_factor_values()
        assert not list((tmp_path/'cache').glob('*.parquet'))
        assert not list((tmp_path/'cache').glob('*.pkl'))
    finally:
        item._duckdb_adapter.close()


class StatefulClose(CachedClose):
    def _get_cache_inputs(self):
        return super()._get_cache_inputs()

    def calculate_factor(self, data):
        self.diagnostic_count = getattr(self, 'diagnostic_count', 0) + 1
        self._frame_cache = data.copy()
        self.runtime_handle = object()
        return super().calculate_factor(data)


class UndeclaredClose(CachedClose):
    """An inherited declaration cannot describe arbitrary new child behavior."""


class DependencyClose(CachedClose):
    dependency = None

    def _get_cache_inputs(self):
        if isinstance(self.dependency, Exception):
            raise self.dependency
        return {'scale': self.scale, 'events': self.dependency}

    def calculate_factor(self, data):
        return super().calculate_factor(data) + self.dependency['value'].sum()


def test_runtime_state_does_not_prevent_same_or_fresh_instance_hits(tmp_path):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    CALLS.clear()
    for _ in range(2):
        item = StatefulClose(None, 'stateful', '2024-01-02', '2024-01-03',
                             stock_pool=['A'], duckdb_path=str(path), cache_dir=str(tmp_path/'cache'), pit_enabled=False)
        try:
            assert item.get_factor_values()['A'].tolist() == [10, 12]
            assert item.get_factor_values()['A'].tolist() == [10, 12]
        finally:
            item._duckdb_adapter.close()
    assert len(CALLS) == 1


def test_undeclared_subclass_computes_without_cache_and_explains_why(tmp_path, caplog):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = UndeclaredClose(None, 'undeclared', '2024-01-02', '2024-01-03',
                           stock_pool=['A'], duckdb_path=str(path), cache_dir=str(tmp_path/'cache'), pit_enabled=False)
    CALLS.clear()
    try:
        with caplog.at_level(logging.WARNING):
            item.get_factor_values(); item.get_factor_values()
        assert len(CALLS) == 2
        assert not list((tmp_path/'cache').glob('*.parquet'))
        assert not list((tmp_path/'cache').glob('*.pkl'))
        assert '_get_cache_inputs' in caplog.text
    finally:
        item._duckdb_adapter.close()


def test_stock_filters_have_stable_identity_and_changes_invalidate(tmp_path):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    CALLS.clear()
    for cutoff in [100, 100, 200]:
        item = factor(path, tmp_path/'cache', pit_enabled=False, use_dynamic_pool=True,
                      stock_pools_by_period={'2024-01': ['A']},
                      stock_filters=[StockFilter('market_cap', '>', cutoff)])
        try:
            item.get_factor_values()
        finally:
            item._duckdb_adapter.close()
    assert len(CALLS) == 2


def test_extra_data_updates_invalidate_same_and_fresh_instances(tmp_path):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    CALLS.clear()
    for values in [[1, 1, 2], [2, 3]]:
        item = DependencyClose(None, 'events', '2024-01-02', '2024-01-03',
                               stock_pool=['A'], duckdb_path=str(path), cache_dir=str(tmp_path/'cache'), pit_enabled=False)
        try:
            for value in values:
                item.dependency = pd.DataFrame({'value': [value]})
                assert item.get_factor_values().iloc[0,0] == 10 + value
        finally:
            item._duckdb_adapter.close()
    assert len(CALLS) == 3


def test_dependency_read_error_is_not_hidden_by_cache(tmp_path):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = DependencyClose(None, 'events', '2024-01-02', '2024-01-03',
                           stock_pool=['A'], duckdb_path=str(path), cache_dir=str(tmp_path/'cache'), pit_enabled=False)
    try:
        item.dependency = pd.DataFrame({'value': [1]})
        item.get_factor_values()
        item.dependency = ValueError('dependency unavailable')
        with pytest.raises(ValueError, match='dependency unavailable'):
            item.get_factor_values()
    finally:
        item._duckdb_adapter.close()


@pytest.mark.parametrize('value', [object(), float('nan'), float('inf'), np.array([1, 2])])
def test_unsupported_declared_inputs_disable_cache_visibly(tmp_path, caplog, value):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=False)
    try:
        item.custom_parameter = value
        with caplog.at_level(logging.WARNING):
            assert item.get_factor_values().iloc[0,0] == 10
        assert not list((tmp_path/'cache').glob('*.parquet'))
        assert not list((tmp_path/'cache').glob('*.pkl'))
        assert 'Cache disabled' in caplog.text
    finally:
        item._duckdb_adapter.close()


def test_class_defaults_force_recalculate_and_broken_cache(tmp_path, monkeypatch):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=False)
    CALLS.clear()
    try:
        item.get_factor_values(); item.get_factor_values(force_recalculate=True)
        assert len(CALLS) == 2
        monkeypatch.setattr(CachedClose, 'scale', 2.)
        assert item.get_factor_values().iloc[0,0] == 20
        assert len(CALLS) == 3
        key = item._get_cache_key(item._get_raw_data_for_factor())
        (tmp_path/'cache'/f'{key}.parquet').write_bytes(b'broken parquet')
        assert item.get_factor_values().iloc[0,0] == 20
        assert len(CALLS) == 4
    finally:
        item._duckdb_adapter.close()


def test_source_changes_invalidate_and_new_keys_do_not_use_v2(tmp_path, monkeypatch):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=False)
    CALLS.clear()
    original = inspect.getsourcefile
    source = tmp_path/'factor_source.py'; source.write_text('version one')
    monkeypatch.setattr(inspect, 'getsourcefile', lambda cls: str(source) if cls is CachedClose else original(cls))
    try:
        key = item._get_cache_key(item._get_raw_data_for_factor())
        assert key.startswith('factor-v5-')
        with (tmp_path/'cache'/(key.replace('factor-v5-', 'factor-v4-')+'.pkl')).open('wb') as out:
            pickle.dump(pd.DataFrame({'A': [999]}), out)
        assert item.get_factor_values().iloc[0,0] == 10
        source.write_text('version two')
        assert item.get_factor_values().iloc[0,0] == 10
        assert len(CALLS) == 2
    finally:
        item._duckdb_adapter.close()


@pytest.mark.parametrize('change', ['index', 'dtype', 'column_order', 'value'])
def test_dataframe_identity_covers_structure_and_contents(tmp_path, change):
    item = CachedClose(None, 'frame', '2024-01-02', '2024-01-03', stock_pool=['A'], pit_enabled=False)
    first = pd.DataFrame({'date': pd.to_datetime(['2024-01-02']), 'code': ['A'], 'close': [10.]})
    second = first.copy()
    if change == 'index': second.index = pd.Index([1], name='row')
    elif change == 'dtype': second['close'] = second['close'].astype('float32')
    elif change == 'column_order': second = second[['close', 'code', 'date']]
    else: second['close'] = 20.
    assert item._get_cache_key(first) != item._get_cache_key(second)


@pytest.mark.parametrize('value', [(1, 2), {1: 'numeric key'}])
def test_non_json_parameter_shapes_are_not_silently_coerced(tmp_path, value, caplog):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=False)
    try:
        item.custom_parameter = value
        with caplog.at_level(logging.WARNING):
            item.get_factor_values()
        assert not list((tmp_path/'cache').glob('*.parquet'))
        assert not list((tmp_path/'cache').glob('*.pkl'))
        assert 'Cache disabled' in caplog.text
    finally:
        item._duckdb_adapter.close()


def test_pool_membership_updates_invalidate(tmp_path):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=True, use_dynamic_pool=True,
                  stock_pools_by_period={'2024-01': ['A']})
    try:
        assert item.get_factor_values()['A'].tolist() == [10, 12]
        item.stock_pools_by_period = {'2024-01-02': ['A'], '2024-01-03': []}
        actual = item.get_factor_values()['A']
        assert actual.iloc[0] == 10 and pd.isna(actual.iloc[1])
    finally:
        item._duckdb_adapter.close()


def test_frame_metadata_and_categorical_order_are_inputs():
    item = CachedClose(None, 'frame', '2024-01-02', '2024-01-03', stock_pool=['A'], pit_enabled=False)
    first = pd.DataFrame({'code': pd.Categorical(['A'], categories=['A', 'B'], ordered=True)})
    different_order = pd.DataFrame({'code': pd.Categorical(['A'], categories=['B', 'A'], ordered=True)})
    assert item._get_cache_key(first) != item._get_cache_key(different_order)
    different_attrs = first.copy(); different_attrs.attrs['adjusted'] = True
    assert item._get_cache_key(first) != item._get_cache_key(different_attrs)
    assert item._get_cache_key(first) == item._get_cache_key(first.copy())


class IncompleteClose(CachedClose):
    declaration = None

    def _get_cache_inputs(self):
        return self.declaration


@pytest.mark.parametrize('declaration', [None, [], {1: 'not a string key'}])
def test_incomplete_declaration_disables_only_the_cache(tmp_path, caplog, declaration):
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = IncompleteClose(None, 'incomplete', '2024-01-02', '2024-01-03',
                           stock_pool=['A'], duckdb_path=str(path), cache_dir=str(tmp_path/'cache'), pit_enabled=False)
    item.declaration = declaration
    CALLS.clear()
    try:
        with caplog.at_level(logging.WARNING):
            assert item.get_factor_values().iloc[0,0] == 10
            assert item.get_factor_values().iloc[0,0] == 10
        assert len(CALLS) == 2
        assert not list((tmp_path/'cache').glob('*.parquet'))
        assert not list((tmp_path/'cache').glob('*.pkl'))
        assert 'Cache disabled' in caplog.text
    finally:
        item._duckdb_adapter.close()


def test_shared_pit_source_change_invalidates_cache(tmp_path, monkeypatch):
    from utils.factor_base import apply_pit_adjustment
    path = tmp_path/'prices.duckdb'; make_store(path, 1)
    item = factor(path, tmp_path/'cache', pit_enabled=True)
    CALLS.clear()
    original = inspect.getsourcefile
    source = tmp_path/'pit_source.py'; source.write_text('pit version one')
    monkeypatch.setattr(inspect, 'getsourcefile', lambda obj: str(source) if obj is apply_pit_adjustment else original(obj))
    try:
        assert item.get_factor_values().iloc[0,0] == 10
        source.write_text('pit version two')
        assert item.get_factor_values().iloc[0,0] == 10
        assert len(CALLS) == 4
    finally:
        item._duckdb_adapter.close()


def test_factor_cache_identity_uses_effective_config_not_mutable_path(tmp_path):
    import json
    from utils.data_access_config import load_data_access_config

    db = tmp_path / 'prices.duckdb'
    make_store(db, 1)
    config = load_data_access_config().as_dict()
    path = tmp_path / 'reader.json'
    path.write_text(json.dumps(config))
    first = factor(db, tmp_path / 'cache', pit_enabled=False, data_config_path=str(path))
    second = None
    try:
        raw = first._get_raw_data_for_factor()
        first_key = first._get_cache_key(raw)
        assert first_key is not None
        config['tables']['price_data_daily']['parquet_subdir'] = 'different_directory'
        path.write_text(json.dumps(config))
        assert first._get_cache_key(raw) == first_key
        second = factor(db, tmp_path / 'cache', pit_enabled=False, data_config_path=str(path))
        assert second._get_cache_key(raw) != first_key
    finally:
        first._duckdb_adapter.close()
        if second is not None:
            second._duckdb_adapter.close()


def test_pit_cache_version_upgrade_blocks_v3_and_slot_pre_v1(tmp_path):
    """Spec-First CE-5: factor-v5- and slot-pre-v2- carry PIT/contract semantics and ignore legacy caches."""
    from utils.factor_core.cache import build_cache_identity_parts, build_slot_pre_read_cache_key
    from utils.pit import apply_pit_adjustment

    path, cache_dir = tmp_path / 'prices.duckdb', tmp_path / 'cache'
    make_store(path, 1)
    pit_item, raw_item = factor(path, cache_dir, pit_enabled=True), factor(path, cache_dir, pit_enabled=False)
    try:
        pit_key = pit_item._get_cache_key(pit_item._get_raw_data_for_factor())
        assert pit_key is not None and pit_key.startswith('factor-v5-')
        assert build_cache_identity_parts(pit_item, FactorBase, StockFilter, apply_pit_adjustment, declared={'scale': 1.0})[1]['pit_adjustment_semantics'] == 'backward_pit_as_of_t'
        assert build_cache_identity_parts(raw_item, FactorBase, StockFilter, apply_pit_adjustment, declared={'scale': 1.0})[1]['pit_adjustment_semantics'] == 'unadjusted'

        cache_dir.mkdir(exist_ok=True)
        for legacy_prefix in ('factor-v4-', 'factor-v3-'):
            stale = cache_dir / (pit_key.replace('factor-v5-', legacy_prefix) + '.pkl')
            with stale.open('wb') as stream:
                pickle.dump(pd.DataFrame({'A': [999.0, 999.0]}, index=pd.to_datetime(['2024-01-02', '2024-01-03']).rename('date')), stream)
        CALLS.clear()
        assert pit_item.get_factor_values()['A'].tolist() == [10.0, 12.0] and len(CALLS) == 2

        slot_factor = CachedClose(None, 'slot_v2', '2024-01-02', '2024-01-03', stock_pool=['A'], cache_dir=str(cache_dir), pit_enabled=True, data_bindings={})
        object.__setattr__(slot_factor.slot, 'slot_data_fingerprint', 'fp-v4-test')
        clock = pd.DataFrame({'timestamp_utc': pd.to_datetime(['2024-01-02 07:00Z'], utc=True), 'signal_available_at': pd.to_datetime(['2024-01-02 07:00Z'], utc=True), 'session_id': ['2024-01-02'], 'instrument_id': ['A']})
        pre_key = build_slot_pre_read_cache_key(slot_factor, FactorBase, StockFilter, apply_pit_adjustment, clock, clock, 'vectorized', remember=False)
        assert pre_key is not None and pre_key.startswith('slot-pre-v2-')
    finally:
        pit_item._duckdb_adapter.close()
        raw_item._duckdb_adapter.close()


def test_unified_panel_cache_isolation_and_unfiltered_no_disk_cache_c4(tmp_path):
    """C4: factor-v5 keys isolate pit/pool/market modes; metrics complete; unfiltered skips disk cache."""
    from slots import build_slot_from_config
    from utils.market_db import load_market_db_profile_yaml
    from utils.market_db.storage import init_market_db
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig

    path, us_path, cache_dir = tmp_path / 'prices.duckdb', tmp_path / 'us.duckdb', tmp_path / 'cache'
    make_store(path, 1)
    init_market_db(us_path, load_market_db_profile_yaml('config/markets/us_equity/database.yaml'))
    with duckdb.connect(str(us_path)) as uc: uc.execute("CREATE TABLE price_data_daily AS SELECT DATE '2024-01-02' AS date, 'A' AS stock_code, 10.0 AS open, 10.0 AS high, 10.0 AS low, 10.0 AS close, 100.0 AS volume")
    pools = {'2024-01-02': ['A']}
    f_pit = factor(path, cache_dir, pit_enabled=True, use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode='factor')
    f_raw = factor(path, cache_dir, pit_enabled=False, use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode='factor')
    f_pool_raw = factor(path, cache_dir, pit_enabled=True, use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode='raw')
    us_slot = build_slot_from_config(SlotConfig(1, 'us_eq_panel',
        ProviderConfig('pmc', {'calendar_id': 'XNYS', 'start': '2024-01-02', 'end': '2024-01-03'}),
        ProviderConfig('duckdb_table', {'path': str(us_path), 'table': 'price_data_daily', 'frequency': '1d', 'timestamp_anchor': 'bar_start', 'source_timezone': 'America/New_York', 'volume_mode': 'interval', 'source': 'syn', 'data_version': 'v1',
            'column_mapping': {'date': 'timestamp_utc', 'stock_code': 'instrument_id'}}),
        ProviderConfig('static', {'instruments': {'A': {'asset_class': 'equity', 'currency': 'USD'}}}),
        ProviderConfig('none'), ProviderConfig('open'), ExecutionProfile('close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session'), market_domain='us_equity'))
    f_us = CachedClose(None, 'same_name', '2024-01-02', '2024-01-03', stock_pool=['A'], slot=us_slot, data_frequency='1d', pit_enabled=True, cache_dir=str(cache_dir))

    try:
        raw_df = f_pit._get_raw_data_for_factor()
        keys = {k_f._get_cache_key(raw_df) for k_f in (f_pit, f_raw, f_pool_raw, f_us)}
        assert len(keys) == 4 and all(k and k.startswith('factor-v5-') for k in keys)

        CALLS.clear(); req = {'raw_fetch_seconds', 'pit_seconds', 'calculate_seconds', 'total_seconds'}
        f_raw.get_factor_values_unfiltered(); assert req <= set(f_raw.last_performance_metrics)
        f_pit.get_factor_values_unfiltered()
        assert req <= set(f_pit.last_performance_metrics) and (not cache_dir.exists() or not list(cache_dir.glob('*.parquet'))) and len(CALLS) == 3

        f_pit.get_factor_values(force_recalculate=True)
        assert req <= set(f_pit.last_performance_metrics) and len(list(cache_dir.glob('factor-v5-*.parquet'))) == 1 and not list(cache_dir.glob('*.pkl')) and len(CALLS) == 5
        f_pit.get_factor_values_unfiltered(); assert len(CALLS) == 7
    finally:
        for item in (f_pit, f_raw, f_pool_raw): item._duckdb_adapter.close()


def test_replay_digest_ignores_equal_attr_object_aliasing():
    """B3: replay_input_digest depends on typed values, never object aliasing or pickle memo layout."""
    from utils.factor_core.slot_fast_path import replay_input_digest

    a = pd.DataFrame({'close': [10., 11.]})
    b, h = a.copy(), 'synthetic_exchange_calendar_hash_v1'
    a.attrs = {'calendar_hash': {'A': h, 'B': h}, 'z': -0.0}
    b.attrs = {'calendar_hash': {'A': h, 'B': (' ' + h)[1:]}, 'z': 0.0}
    assert b.attrs['calendar_hash']['A'] is not b.attrs['calendar_hash']['B'] and a.attrs == b.attrs
    assert replay_input_digest(a) == replay_input_digest(b)
    c = a.copy(); c.attrs = {'calendar_hash': {'A': 1, 'B': '1'}}
    d = a.copy(); d.attrs = {'calendar_hash': {'A': '1', 'B': 1}}
    e = a.copy(); e.attrs = {'calendar_hash': {'A': True, 'B': '1'}}
    assert len({replay_input_digest(a), replay_input_digest(c), replay_input_digest(d), replay_input_digest(e)}) == 4


def test_factor_contract_validation_and_v5_mode_cache_isolation(tmp_path):
    """CE-5: FactorContract validation and factor-v5 cache isolation across contract and PIT modes."""
    from utils.contracts.factor_contract import FactorContract, resolve_factor_contract

    for kwargs, exc, pat in [
        ({"lookback_sessions": 0}, ValueError, "lookback_sessions"),
        ({"lookback_sessions": True}, ValueError, "lookback_sessions"),
        ({"price_scale_invariant": 1}, ValueError, "price_scale_invariant"),
        ({"required_fields": "close"}, TypeError, "required_fields"),
        ({"required_tables": [" "]}, ValueError, "required_tables"),
    ]:
        with pytest.raises(exc, match=pat):
            FactorContract(**kwargs)

    path = tmp_path / "prices.duckdb"
    make_store(path, 1)
    f_base = factor(path, tmp_path / "cache", pit_enabled=True)
    try:
        assert f_base.get_factor_contract() == FactorContract()
        raw = f_base._get_raw_data_for_factor()
        keys = []
        for contract in (
            None,
            FactorContract(lookback_sessions=5, required_fields=("close",), required_tables=("price_data",)),
            FactorContract(lookback_sessions=10, required_fields=("close",), required_tables=("price_data",)),
            FactorContract(lookback_sessions=5, required_fields=("close", "volume"), required_tables=("price_data",)),
            {"lookback_sessions": 5, "price_scale_invariant": False},
        ):
            f_base.FACTOR_CONTRACT = contract
            k = f_base._get_cache_key(raw)
            assert k is not None and k.startswith("factor-v5-")
            keys.append(k)
        assert len(set(keys)) == 5

        f_base.FACTOR_CONTRACT, f_base.pit_window = FactorContract(lookback_sessions=5), 10
        with pytest.raises(ValueError, match="Conflicting lookback_sessions"):
            resolve_factor_contract(f_base)
        assert f_base._get_cache_key(raw) is None
        f_base.pit_window, f_base.FACTOR_CONTRACT = None, None

        k_unverified = f_base._get_cache_key(raw)
        f_base._causal_gate_passed, f_base._causal_gate_price_scale_invariant = True, False
        k_same_anchor = f_base._get_cache_key(raw)
        f_base._causal_gate_price_scale_invariant = True
        k_one_pass = f_base._get_cache_key(raw)
        assert len({k_unverified, k_same_anchor, k_one_pass}) == 3

        CALLS.clear()
        out1 = f_base.get_factor_values()
        assert out1.attrs["factor_input_fingerprint"]["pit_execution_mode"] == f_base.last_performance_metrics["pit_execution_mode"] == "one_pass"
        assert "effective_pit_window" not in out1.attrs["factor_input_fingerprint"] and len(CALLS) == 1
        out2 = f_base.get_factor_values()
        pd.testing.assert_frame_equal(out1, out2)
        assert len(CALLS) == 1 and f_base.last_performance_metrics["slot_cache_hit"] is True and out2.attrs["factor_input_fingerprint"]["pit_execution_mode"] == "one_pass"
    finally:
        f_base._duckdb_adapter.close()


def test_parquet_cache_zero_pkl_preserves_attrs_multiindex_nan_and_ignores_legacy_pkl_nere3274(tmp_path):
    """NERE-3274 (I4/I5): Parquet/Arrow cache writes 0 .pkl files, preserves df.attrs/MultiIndex/DatetimeIndex/NaN
    exactly across cold/warm reads, and never deserializes legacy .pkl files."""
    path, cache_dir = tmp_path / "prices.duckdb", tmp_path / "cache"
    make_store(path, 1)
    item = factor(path, cache_dir, pit_enabled=False)
    CALLS.clear()
    try:
        key = item._get_cache_key(item._get_raw_data_for_factor())
        assert key is not None
        cache_dir.mkdir(exist_ok=True)
        # Drop a poisoned legacy .pkl with the exact same cache key; loader must ignore it completely.
        legacy_pkl = cache_dir / f"{key}.pkl"
        with legacy_pkl.open("wb") as handle:
            pickle.dump(pd.DataFrame({"A": [9999.0, 9999.0]}, index=pd.date_range("2024-01-02", periods=2, name="date")), handle)
        actual = item.get_factor_values()
        assert actual["A"].tolist() == [10.0, 12.0] and len(CALLS) == 1
        assert (cache_dir / f"{key}.parquet").is_file()
        # Removing the seeded legacy file proves the framework itself wrote 0 .pkl files.
        legacy_pkl.unlink()
        assert not list(cache_dir.glob("*.pkl"))

        # Round-trip MultiIndex + DatetimeIndex + out-of-pool NaN + rich typed df.attrs via parquet_cache.
        mi = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-02", tz="UTC"), "A"),
             (pd.Timestamp("2024-01-03", tz="UTC"), "A"),
             (pd.Timestamp("2024-01-03", tz="UTC"), "B")],
            names=["date", "code"],
        )
        panel = pd.DataFrame({"val": [1.5, np.nan, 2.5], "flag": [True, False, True]}, index=mi)
        panel.attrs = {
            "raw_coverage_by_key": {("A", "1d"): (pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-01-03", tz="UTC"))},
            "pit_as_of": pd.Timestamp("2024-01-03", tz="UTC"),
            "missing_ts": pd.NaT,
            "tags": frozenset({"i4", "i5"}),
        }
        p_path = tmp_path / "panel_roundtrip.parquet"
        parquet_cache.write_parquet_frame(panel, p_path, extra_meta={"version": 1})
        loaded, extra = parquet_cache.read_parquet_frame(p_path)
        pd.testing.assert_frame_equal(loaded, panel, check_exact=True)
        assert loaded.attrs["raw_coverage_by_key"] == panel.attrs["raw_coverage_by_key"]
        assert loaded.attrs["pit_as_of"] == panel.attrs["pit_as_of"]
        assert pd.isna(loaded.attrs["missing_ts"])
        assert loaded.attrs["tags"] == panel.attrs["tags"]
        assert extra == {"version": 1}
        assert not list(tmp_path.glob("*.pkl"))
    finally:
        item._duckdb_adapter.close()


def test_cache_folder_never_adds_assets(tmp_path):
    """NERE-3285 (CB-G2-3): Hive-style cache folder names must never inject ghost asset columns."""
    db = tmp_path / "prices.duckdb"
    make_store(db, 1)
    CALLS.clear()
    item = factor(db, tmp_path / "year=2024", pit_enabled=False)
    try:
        cold = item.get_factor_values()
        warm = item.get_factor_values()
        assert len(CALLS) == 1
        pd.testing.assert_frame_equal(warm, cold, check_exact=True)
    finally:
        item._duckdb_adapter.close()


@pytest.mark.parametrize("cache_subdir", ["year=2024", "code=A"])
def test_parquet_cache_single_file_read_bypasses_hive_dataset(tmp_path, monkeypatch, cache_subdir):
    """NERE-3285 (CB-G2-3): read_parquet_frame reads a single Parquet file without dataset Hive discovery."""
    expected = pd.DataFrame(
        {"code": ["A", "B"], "val": [1.5, 2.5]},
        index=pd.date_range("2024-01-02", periods=2, name="date"),
    )
    expected.attrs["source"] = "hive-guard"
    target = tmp_path / cache_subdir / "frame.parquet"
    parquet_cache.write_parquet_frame(expected, target, extra_meta={"tag": cache_subdir})

    def forbid_dataset_api(*args, **kwargs):
        raise AssertionError("single-file cache read must not invoke dataset/Hive API")

    monkeypatch.setattr(parquet_cache.pq, "read_table", forbid_dataset_api)
    monkeypatch.setattr(parquet_cache.pq, "ParquetDataset", forbid_dataset_api)
    loaded, extra = parquet_cache.read_parquet_frame(target)
    pd.testing.assert_frame_equal(loaded, expected, check_exact=True)
    assert list(loaded.columns) == list(expected.columns)
    assert loaded.attrs == expected.attrs
    assert extra == {"tag": cache_subdir}
