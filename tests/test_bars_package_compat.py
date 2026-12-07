"""The Bar package preserves canonical exports without namespace leaks, retired shims, or stale cache dependencies."""
import ast
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import resolve_name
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
RETIRED_BAR_SHIMS = (
    'bar_catalog', 'bar_quality', 'bar_builder', 'futures_roll', 'continuous_bars',
)
BARS_PACKAGE_EXPORTS: dict[str, tuple[str, ...]] = {
    'catalog': (
        'BarCatalog', 'CatalogEntry', 'create_bar_table', 'identifier', 'register_entry', 'table_exists',
    ),
    'quality': (
        'BarDataQualityWarning', 'scan_quality', 'warn_quality', 'write_quality',
    ),
    'source': (
        'BarSource', 'MarketBarReader', 'MissingBarDataError', 'read_market_bars',
    ),
    'builder': (
        'audit_bars', 'build_bars', 'code_version', 'instrument_calendar', 'slot_mapping',
    ),
    'futures_roll': (
        'build_roll_schedule', 'product_metadata', 'session_close',
    ),
    'continuous': (
        'ADJUSTMENTS', 'ContinuousBarSource',
    ),
    'external_adapter': (
        'CONVERSION_MARKER', 'ExternalBarSourceSpec', 'adapt_external_bars',
    ),
}
CANONICAL_SUBMODULE_EXPORTS = [
    ('catalog', (
        'BarCatalog', 'CatalogEntry', 'create_bar_table', 'identifier', 'register_entry', 'table_exists',
    )),
    ('quality', (
        'BarDataQualityWarning', 'LOGGER', 'quality_row', 'scan_quality', 'warn_quality',
        'write_quality', 'write_quality_rows',
    )),
    ('builder', (
        'audit_bars', 'build_bars', 'code_version', 'instrument_calendar', 'slot_mapping',
    )),
    ('futures_roll', (
        'MissingSessionCloseError', 'build_roll_schedule', 'product_metadata', 'session_close',
    )),
    ('continuous', (
        'ADJUSTMENTS', 'ContinuousBarSource', 'apply_roll_adjustments',
    )),
]
_FORBIDDEN_PACKAGE_LEAKS = {
    'os', 're', 'json', 'pd', 'np', 'duckdb', 'logging', 'warnings',
    'hashlib', 'uuid', 'Path', 'Mapping', 'Sequence', 'annotations', 'TYPE_CHECKING',
}


@pytest.mark.parametrize('retired', RETIRED_BAR_SHIMS)
def test_retired_bar_shims_are_removed(retired: str) -> None:
    assert not (ROOT / 'utils' / f'{retired}.py').exists()
    with pytest.raises(ModuleNotFoundError):
        import_module(f'utils.{retired}')


def test_bars_package_exports_preserve_submodule_identity_without_stdlib_leaks() -> None:
    import utils.bars as bars_pkg

    exported = getattr(bars_pkg, '__all__', None)
    assert isinstance(exported, list)
    expected = {
        name for names in BARS_PACKAGE_EXPORTS.values() for name in names
    }
    assert set(exported) == expected
    for submod, names in BARS_PACKAGE_EXPORTS.items():
        mod = import_module(f'utils.bars.{submod}')
        for name in names:
            assert getattr(bars_pkg, name) is getattr(mod, name), name
    public_dir = {name for name in dir(bars_pkg) if not name.startswith('_')}
    assert expected <= public_dir
    assert not (public_dir & _FORBIDDEN_PACKAGE_LEAKS)
    assert 'LOGGER' not in bars_pkg.__all__


@pytest.mark.parametrize('submodule, expected', CANONICAL_SUBMODULE_EXPORTS,
                         ids=[row[0] for row in CANONICAL_SUBMODULE_EXPORTS])
def test_canonical_bar_submodules_expose_expected_symbols(submodule: str, expected: tuple[str, ...]) -> None:
    module = import_module(f'utils.bars.{submodule}')
    for name in expected:
        assert hasattr(module, name), name


def test_bars_module_sizes_and_import_graph() -> None:
    directory = ROOT / 'utils' / 'bars'
    modules = {
        ('utils.bars' if path.stem == '__init__' else f'utils.bars.{path.stem}'): path
        for path in sorted(directory.glob('*.py'))
    }
    assert 'utils.bars' in modules
    graph: TopologicalSorter[str] = TopologicalSorter()
    for name, path in modules.items():
        source = path.read_text(encoding='utf-8')
        assert len(source.splitlines()) <= 500, path.name
        parent = name if path.stem == '__init__' else name.rpartition('.')[0]
        graph.add(name)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = resolve_name('.' * node.level + (node.module or ''), parent)
                imports = [f'{base}.{alias.name}' for alias in node.names]
                imports = [target if target in modules else base for target in imports]
            else:
                continue
            graph.add(name, *(target for target in imports if target in modules))
    tuple(graph.static_order())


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


@pytest.mark.parametrize('modules', [
    [*NEW_MODULES, 'utils.bars'],
    [*reversed(NEW_MODULES), 'utils.bars'],
    ['utils.bars', *NEW_MODULES],
], ids=['forward', 'reversed', 'package-first'])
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


class _SqlSpyConn:
    def __init__(self, inner):
        self._inner = inner
        self.sqls: list[str] = []

    def execute(self, sql, *args, **kwargs):
        self.sqls.append(sql)
        return self._inner.execute(sql, *args, **kwargs)


def test_catalog_table_exists_cache_invalidation_and_isolation(tmp_path):
    from utils.bars.catalog import CatalogEntry, create_bar_table, register_entry, schema_cache, table_exists

    db_path = tmp_path / 'catalog_cache.duckdb'
    with duckdb.connect(str(db_path)) as rw_conn:
        spy_rw = _SqlSpyConn(rw_conn)
        with schema_cache(spy_rw):
            assert not table_exists(spy_rw, 'market_bars_1d')
            assert not table_exists(spy_rw, 'market_bars_1d')
            assert sum('information_schema.tables' in s for s in spy_rw.sqls) == 1
            assert create_bar_table(spy_rw, '1d') == 'market_bars_1d'
            assert table_exists(spy_rw, 'market_bars_1d')
            assert not table_exists(spy_rw, 'bar_catalog')
            register_entry(spy_rw, CatalogEntry('1d', 'market_bars_1d'))
            assert table_exists(spy_rw, 'bar_catalog')

    with duckdb.connect(str(db_path), read_only=True) as ro_conn:
        spy_ro = _SqlSpyConn(ro_conn)
        with schema_cache(spy_ro):
            for _ in range(5):
                assert table_exists(spy_ro, 'market_bars_1d')
                assert not table_exists(spy_ro, 'missing_aux_table')
        assert sum('information_schema.tables' in s for s in spy_ro.sqls) == 2

    with duckdb.connect(str(tmp_path / 'empty.duckdb')) as other_conn:
        assert not table_exists(other_conn, 'market_bars_1d')


def test_schema_cache_temp_ddl_on_readonly_connection(tmp_path):
    from utils.bars.catalog import table_exists

    db_path = tmp_path / 'ro_temp.duckdb'
    with duckdb.connect(str(db_path)) as conn:
        conn.execute('CREATE TABLE base_t (id INT)')
    with duckdb.connect(str(db_path), read_only=True) as ro_conn:
        assert not table_exists(ro_conn, 'temp_t')
        ro_conn.execute('CREATE TEMP TABLE temp_t (id INT)')
        assert table_exists(ro_conn, 'temp_t')
