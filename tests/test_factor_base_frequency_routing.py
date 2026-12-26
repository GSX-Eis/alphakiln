"""Frequency spelling is a routing contract, independent of execution backend."""
import importlib.machinery
import importlib.util
from pathlib import Path
import sys

import duckdb

from market_db_samples import declare_equity_bars
import pandas as pd
import pytest

from utils.factor_base import FactorBase


@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('frequency', ['1m', '5m', '15m', '30m', '60m', '1h', 'daily', '5M', None, ''])
def test_legacy_and_invalid_construct_without_frequency_validation(tmp_path, local, frequency):
    connection = duckdb.connect() if local else None
    try:
        item = FactorBase(connection, 'route', '2026-01-05', '2026-01-05',
                          stock_pool=['A'], data_bindings={}, data_frequency=frequency,
                          data_config_path=str(tmp_path / 'missing.json'))
        assert item.data_frequency == frequency
        assert item._local_data_config is None
    finally:
        if connection is not None:
            connection.close()


@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('frequency', ['1min', '5min', '15min', '30min', '60min', '1d'])
def test_canonical_requires_explicit_mode(local, frequency):
    connection = duckdb.connect() if local else None
    try:
        with pytest.raises(ValueError, match='analysis_mode'):
            FactorBase(connection, 'route', '2026-01-05', '2026-01-05',
                       stock_pool=['A'], data_bindings={}, data_frequency=frequency)
    finally:
        if connection is not None:
            connection.close()


@pytest.mark.parametrize('frequency', ['1m', '5M', None, ''])
def test_missing_frequency_fails_at_local_read(frequency):
    with duckdb.connect() as connection:
        item = FactorBase(connection, 'route', '2026-01-05', '2026-01-05',
                          stock_pool=['A'], data_bindings={}, data_frequency=frequency,
                          pit_enabled=False)
        with pytest.raises(ValueError, match='frequency'):
            item.get_price_data()


def baseline_base():
    source = Path(__file__).resolve().parents[1] / 'targets/jq_cloud/_runtime/factor_base.py.txt'
    name = 'utils._stage62_factor_base'
    loader = importlib.machinery.SourceFileLoader(name, str(source))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module.FactorBase


def probe(base, connection=None, start='2026-01-05', end='2026-01-06', *, window=3, **options):
    class DailyProbe(base):
        def _get_cache_inputs(self):
            return {'window': window}
    return DailyProbe(connection, 'daily', start, end,
                      stock_pool=['A'], data_bindings={}, **options)


def test_daily_cache_key_invalidates_stage62_and_is_deterministic():
    raw = pd.DataFrame({'date': pd.to_datetime(['2026-01-05']), 'code': ['A'], 'close': [10.]})
    # NERE-3268 removed obsolete local pickle caching from the JoinQuant cloud runtime.
    assert probe(baseline_base())._get_cache_key(raw) is None
    key = probe(FactorBase)._get_cache_key(raw)
    assert isinstance(key, str) and key.startswith('factor-v5-')
    assert probe(FactorBase)._get_cache_key(raw) == key
    raw_changed = raw.assign(close=[11.])
    key_raw = probe(FactorBase)._get_cache_key(raw_changed)
    assert isinstance(key_raw, str) and key_raw.startswith('factor-v5-') and key_raw != key
    key_param = probe(FactorBase, window=5)._get_cache_key(raw)
    assert isinstance(key_param, str) and key_param.startswith('factor-v5-') and key_param != key


@pytest.mark.parametrize('backing', ['borrowed', 'path'])
@pytest.mark.parametrize('pit', [False, True])
def test_daily_sql_pit_and_cache_identity_match_stage62(tmp_path, backing, pit):
    from test_factor_cache_identity import make_store
    path = tmp_path / 'daily.duckdb'
    make_store(path, 1.)
    connection = duckdb.connect(str(path)) if backing == 'borrowed' else None
    options = dict(pit_enabled=pit)
    if backing == 'path':
        options['duckdb_path'] = str(path)
    items = [probe(base, connection, start='2024-01-02', end='2024-01-03', **options)
             for base in (baseline_base(), FactorBase)]
    try:
        raw = [item._fetch_raw_data(['close'], table_name='price_data') for item in items]
        pd.testing.assert_frame_equal(raw[0], raw[1], check_exact=True)
        assert raw[0].attrs == raw[1].attrs
        assert items[0]._get_cache_key(raw[0]) is None
        local_key = items[1]._get_cache_key(raw[1])
        assert isinstance(local_key, str) and local_key.startswith('factor-v5-')
        if pit:
            from utils.pit import apply_pit_adjustment
            pd.testing.assert_frame_equal(
                items[1]._apply_pit_adjustment(raw[1]),
                apply_pit_adjustment(raw[1]),
                check_exact=True,
            )
            assert items[0]._apply_pit_adjustment(raw[0]).attrs['price_adjustment_mode'] == 'pit_factor_end'
            assert items[1]._apply_pit_adjustment(raw[1]).attrs['price_adjustment_mode'] == 'pit_factor_end'
    finally:
        for item in items:
            if item._duckdb_adapter:
                item._duckdb_adapter.close()
        if connection is not None:
            connection.close()


def test_five_minute_explicit_mode_uses_bar_interface():
    item = FactorBase(None, 'route', '2026-01-05', '2026-01-05', stock_pool=['A'],
                      data_bindings={}, data_frequency='5m', analysis_mode='time_series')
    assert item._frequency_route.bar_grid


@pytest.mark.parametrize('frequency', ['1min', '5min', '15min', '30min', '60min', '1d'])
def test_canonical_explicit_mode_constructs_without_local_config(tmp_path, frequency):
    item = FactorBase(None, 'route', '2026-01-05', '2026-01-05', stock_pool=['A'],
                      data_bindings={}, data_frequency=frequency, analysis_mode='cross_sectional',
                      data_config_path=str(tmp_path / 'absent.json'))
    assert item._frequency_route.explicit_interface
    assert item._local_data_config is None


def test_live_facade_edits_invalidate_cache_key(tmp_path, monkeypatch):
    import inspect
    from utils.factor_core.cache import READER_SOURCE_DEPENDENCIES

    original = Path(__file__).resolve().parents[1] / 'utils'
    source = tmp_path / 'utils' / 'factor_base.py'
    source.parent.mkdir()
    source.write_bytes((original / 'factor_base.py').read_bytes())
    core_files = [
        p.relative_to(original).as_posix()
        for p in sorted((original / 'factor_core').glob('*.py'))
    ]
    for name in (*core_files, *READER_SOURCE_DEPENDENCIES):
        target = source.parent / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((original / name).read_bytes())

    getsourcefile = inspect.getsourcefile
    monkeypatch.setattr(inspect, 'getsourcefile',
                        lambda obj: str(source) if obj is FactorBase else getsourcefile(obj))
    raw = pd.DataFrame({'date': pd.to_datetime(['2026-01-05']), 'code': ['A'], 'close': [10.]})
    item = probe(FactorBase)
    before = item._get_cache_key(raw)
    assert before is not None and item._get_cache_key(raw) == before
    source.write_bytes(source.read_bytes() + b'\n')
    after = item._get_cache_key(raw)
    assert after is not None and after != before


def test_declarative_cache_source_manifest_matches_live_digests():
    import hashlib
    from utils.factor_core.cache import READER_SOURCE_DEPENDENCIES, reader_source_hashes

    original = Path(__file__).resolve().parents[1] / 'utils'
    facade = original / 'factor_base.py'
    assert list(READER_SOURCE_DEPENDENCIES) == sorted(READER_SOURCE_DEPENDENCIES)
    assert len(READER_SOURCE_DEPENDENCIES) == len(set(READER_SOURCE_DEPENDENCIES))
    assert all((original / rel_path).is_file() for rel_path in READER_SOURCE_DEPENDENCIES)
    expected = [
        hashlib.sha256((original / rel_path).read_bytes()).hexdigest()
        for rel_path in READER_SOURCE_DEPENDENCIES
    ]
    assert reader_source_hashes(facade) == expected


@pytest.mark.parametrize('frequency', ['1min', '5min', '15min', '30min', '60min'])
def test_new_tables_flow_through_bar_source(frequency):
    from test_build_bars import sample
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    bars, metadata, _ = sample(days=('2026-01-06',), frequency=frequency)
    with duckdb.connect() as connection:
        declare_equity_bars(connection)
        import_market_bars(connection, bars, metadata, legacy_compatibility=False)
        item = FactorBase(connection, 'new-table', '2026-01-06', '2026-01-06', stock_pool=['000001.XSHG'],
                          data_bindings={}, data_frequency=frequency, analysis_mode='time_series')
        grid = item._fetch_market_bars()
        assert len(grid) == len(bars)
        assert grid.observed.all()
        assert item.market_bars.close.tolist() == bars.close.tolist()


def test_legacy_spelling_reads_registered_new_frequency():
    from test_build_bars import sample
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    bars, metadata, _ = sample(days=('2026-01-06',), frequency='15min')
    with duckdb.connect() as connection:
        declare_equity_bars(connection)
        import_market_bars(connection, bars, metadata, legacy_compatibility=False)
        item = FactorBase(connection, 'panel', '2026-01-06', '2026-01-06', stock_pool=['000001.XSHG'],
                          data_bindings={}, data_frequency='15m', pit_enabled=False)
        assert item.get_price_data()['000001.XSHG'].tolist() == bars.close.tolist()


def test_compatibility_snapshot_warns_on_each_quality_marked_read():
    from test_build_bars import sample
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.bars.quality import BarDataQualityWarning
    bars, metadata, _ = sample(days=('2026-01-06',), frequency='1min')
    with duckdb.connect() as connection:
        declare_equity_bars(connection)
        import_market_bars(connection, bars.iloc[1:], metadata)
        item = FactorBase(connection, 'quality', '2026-01-06', '2026-01-06', stock_pool=['000001.XSHG'],
                          data_bindings={}, data_frequency='1min', analysis_mode='time_series')
        for _ in range(2):
            with pytest.warns(BarDataQualityWarning, match='frequency=1min'):
                item._fetch_market_bars()
