"""The Bar package preserves active shims without namespace leaks and tracks live cache dependencies."""
from importlib import import_module
import inspect
from pathlib import Path
import subprocess
import sys

import duckdb
import pandas as pd
import pytest

from test_factor_base_frequency_routing import probe
from utils.factor_base import FactorBase
from utils.factor_core.cache import READER_SOURCE_DEPENDENCIES, reader_source_hashes


ROOT = Path(__file__).resolve().parents[1]
ACTIVE_SHIM_EXPORTS = [
    ('bar_catalog', 'catalog', (
        'BarCatalog', 'CatalogEntry', 'create_bar_table', 'identifier', 'register_entry', 'table_exists',
    )),
    ('bar_quality', 'quality', (
        'BarDataQualityWarning', 'LOGGER', 'quality_row', 'scan_quality', 'warn_quality',
        'write_quality', 'write_quality_rows',
    )),
    ('bar_builder', 'builder', (
        'audit_bars', 'build_bars', 'code_version', 'instrument_calendar', 'slot_mapping',
    )),
    ('futures_roll', 'futures_roll', (
        'MissingSessionCloseError', 'build_roll_schedule', 'product_metadata', 'session_close',
    )),
    ('continuous_bars', 'continuous', (
        'ADJUSTMENTS', 'ContinuousBarSource', 'apply_roll_adjustments',
    )),
]
_FORBIDDEN_SHIM_LEAKS = {
    'os', 're', 'json', 'pd', 'np', 'duckdb', 'logging', 'warnings',
    'hashlib', 'uuid', 'Path', 'Mapping', 'Sequence', 'annotations', 'TYPE_CHECKING',
}


@pytest.mark.parametrize('legacy, current, names', ACTIVE_SHIM_EXPORTS,
                         ids=[row[0] for row in ACTIVE_SHIM_EXPORTS])
def test_legacy_exports_preserve_symbol_identity(legacy, current, names):
    old_module = import_module(f'utils.{legacy}')
    new_module = import_module(f'utils.bars.{current}')
    for name in names:
        if legacy == 'bar_builder' and name == 'audit_bars':
            assert callable(old_module.audit_bars)
            continue
        assert getattr(old_module, name) is getattr(new_module, name), name


@pytest.mark.parametrize('legacy, _current, expected', ACTIVE_SHIM_EXPORTS,
                         ids=[row[0] for row in ACTIVE_SHIM_EXPORTS])
def test_active_compat_shims_tighten_all_without_stdlib_leaks(legacy, _current, expected):
    module = import_module(f'utils.{legacy}')
    exported = getattr(module, '__all__', None)
    assert isinstance(exported, list) and set(exported) == set(expected)
    assert module.__doc__ and 'deprecated' in module.__doc__.lower()
    public_dir = {name for name in dir(module) if not name.startswith('_')}
    assert public_dir == set(expected)
    assert not (public_dir & _FORBIDDEN_SHIM_LEAKS)


def test_market_bar_reader_alias_preserves_context_manager():
    from utils.bars import BarSource, ContinuousBarSource
    from utils.bars.source import MarketBarReader

    assert MarketBarReader is BarSource
    assert issubclass(ContinuousBarSource, MarketBarReader)
    with duckdb.connect() as connection:
        reader = MarketBarReader(connection, config={})
        with reader as entered:
            assert entered is reader
            assert isinstance(entered, BarSource)
            assert entered.connection is connection
            assert entered.config == {}
        assert connection.execute('SELECT 1').fetchone() == (1,)


NEW_MODULES = [f'utils.bars.{name}' for name in
               ('catalog', 'quality', 'source', 'builder', 'futures_roll', 'continuous')]
OLD_MODULES = [f'utils.{row[0]}' for row in ACTIVE_SHIM_EXPORTS]


@pytest.mark.parametrize('modules', [
    [*OLD_MODULES, *NEW_MODULES, 'utils.bars'],
    [*reversed(NEW_MODULES), *reversed(OLD_MODULES), 'utils.bars'],
    ['utils.bars', *NEW_MODULES, *OLD_MODULES],
], ids=['legacy-first', 'new-submodule-first', 'package-first'])
def test_bar_modules_import_in_fresh_process(modules):
    command = ('from importlib import import_module\n'
               'import sys\n'
               'for name in sys.argv[1:]:\n'
               '    import_module(name)\n')
    subprocess.run([sys.executable, '-c', command, *modules], cwd=ROOT, check=True, timeout=30)


def _copy_cache_sources(utils_root: Path, dest_utils: Path) -> Path:
    facade = dest_utils / 'factor_base.py'
    facade.parent.mkdir(parents=True, exist_ok=True)
    facade.write_bytes((utils_root / 'factor_base.py').read_bytes())
    core_files = [
        p.relative_to(utils_root).as_posix()
        for p in sorted((utils_root / 'factor_core').glob('*.py'))
    ]
    for name in (*core_files, *READER_SOURCE_DEPENDENCIES):
        target = facade.parent / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((utils_root / name).read_bytes())
    return facade


@pytest.mark.parametrize('module_file', READER_SOURCE_DEPENDENCIES)
def test_bar_implementation_edits_invalidate_factor_cache(tmp_path, monkeypatch, module_file):
    source = _copy_cache_sources(ROOT / 'utils', tmp_path / 'utils')
    getsourcefile = inspect.getsourcefile
    monkeypatch.setattr(inspect, 'getsourcefile',
                        lambda obj: str(source) if obj is FactorBase else getsourcefile(obj))
    raw = pd.DataFrame({'date': pd.to_datetime(['2026-01-05']), 'code': ['A'], 'close': [10.]})
    item = probe(FactorBase)
    before = item._get_cache_key(raw)
    assert before is not None and item._get_cache_key(raw) == before
    changed = source.parent / module_file
    changed.write_bytes(changed.read_bytes() + b'\n')
    after = item._get_cache_key(raw)
    assert after is not None and before != after


@pytest.mark.parametrize('module_file', ['bars/metadata.py', 'bars/external_adapter.py', '../data_pipeline/loaders/market_bar_importer.py'])
def test_metadata_edit_invalidates_reader_source_identity(tmp_path, module_file):
    facade = _copy_cache_sources(ROOT / 'utils', tmp_path / 'utils')
    before = reader_source_hashes(facade)
    moved = facade.parent / module_file
    moved.write_bytes(moved.read_bytes() + b'\n# future metadata edit\n')
    assert reader_source_hashes(facade) != before


def test_external_adapter_source_is_tracked_and_invalidates_caches(tmp_path, monkeypatch):
    from utils.bars import external_adapter

    source_path = Path(inspect.getsourcefile(external_adapter.adapt_external_bars)).resolve()
    rel_path = source_path.relative_to((ROOT / 'utils').resolve()).as_posix()
    assert rel_path == 'bars/external_adapter.py'
    assert rel_path in READER_SOURCE_DEPENDENCIES

    facade = _copy_cache_sources(ROOT / 'utils', tmp_path / 'utils')
    real_getsourcefile = inspect.getsourcefile
    monkeypatch.setattr(inspect, 'getsourcefile',
                        lambda obj: str(facade) if obj is FactorBase else real_getsourcefile(obj))
    raw = pd.DataFrame({'date': pd.to_datetime(['2026-01-05']), 'code': ['A'], 'close': [10.]})
    item = probe(FactorBase)
    before_hashes = reader_source_hashes(facade)
    before_key = item._get_cache_key(raw)
    assert before_key is not None

    target = facade.parent / rel_path
    target.write_bytes(target.read_bytes() + b'\n# simulated external_adapter edit\n')
    assert reader_source_hashes(facade) != before_hashes
    after_key = item._get_cache_key(raw)
    assert after_key is not None and after_key != before_key


def test_non_ashare_schedule_edit_invalidates_both_cache_keys(tmp_path, monkeypatch):
    from dataclasses import replace
    from slots import build_slot_from_config
    from utils.factor_base import StockFilter, apply_pit_adjustment
    from utils.factor_core.cache import build_slot_pre_read_cache_key

    source = _copy_cache_sources(ROOT / 'utils', tmp_path / 'utils')
    real = inspect.getsourcefile
    monkeypatch.setattr(inspect, 'getsourcefile',
                        lambda obj: str(source) if obj is FactorBase else real(obj))
    slot = replace(build_slot_from_config(ROOT / 'examples/declarative_crypto/slot.yaml'),
                   slot_data_fingerprint='fp-v1')
    item = type(probe(FactorBase))(None, 'daily', '2026-01-05', '2026-01-05',
        stock_pool=['BTC-USD'], data_bindings={}, slot=slot, data_frequency='1h',
        analysis_mode='time_series', cache_dir=str(tmp_path / 'cache'))
    raw = pd.DataFrame({'date': pd.to_datetime(['2026-01-05']), 'code': ['BTC-USD'], 'close': [10.]})
    clock = pd.DataFrame({'timestamp_utc': pd.to_datetime(['2026-01-05T00:00:00Z']),
        'signal_available_at': pd.to_datetime(['2026-01-05T01:00:00Z']),
        'session_id': ['2026-01-05'], 'instrument_id': ['BTC-USD']})

    def keys():
        return item._get_cache_key(raw), build_slot_pre_read_cache_key(
            item, FactorBase, StockFilter, apply_pit_adjustment, clock, clock, 'causal_vectorized', remember=False)

    before = keys()
    assert all(before) and before == keys() and not item._ashare_panel
    p = source.parent / 'time_axis/schedule.py'
    p.write_bytes(p.read_bytes() + b'\n')
    assert all(a is not None and a != b for a, b in zip(keys(), before))
