"""Automatic analysis caches identify effective configs and frozen inputs."""
import json
import duckdb
import pandas as pd
import pytest
import run_analysis_main as runner
from utils import data_access_config
from utils.data_access_config import load_data_access_config
from utils.data_store import migrate_table
from utils.dynamic_stock_pool import DynamicStockPoolManager, StockFilter
from utils.session_calendar import SessionCalendar


@pytest.fixture
def pool_store(tmp_path, monkeypatch):
    monkeypatch.delenv('QUANT_DATA_BINDINGS', raising=False)
    source = tmp_path / 'source.duckdb'
    pmc = SessionCalendar.from_pmc('2024-01-01', '2024-03-31')
    days = pd.date_range('2024-01-01', '2024-03-31')
    calendar_frame = pd.DataFrame({
        'calendar_id': 'LOCAL_A_SHARE_XSHG_CROSSCHECKED',
        'date': days,
        'is_open': days.isin(pmc.sessions()),
    })
    with duckdb.connect(str(source)) as conn:
        conn.register('_pmc_calendar_rows', calendar_frame)
        conn.execute('CREATE TABLE trading_calendar AS SELECT calendar_id, CAST(date AS DATE) date, is_open FROM _pmc_calendar_rows')
        conn.execute("CREATE TABLE factor_data AS SELECT DATE '2024-01-31' date, code stock_code, 1. AS close FROM (VALUES ('A'), ('B')) t(code)")
        conn.execute('CREATE TABLE price_data AS SELECT * FROM factor_data')
        conn.execute("CREATE TABLE index_constituents AS SELECT DATE '2024-02-01' date, stock_code, 'I' index_code FROM factor_data WHERE stock_code='A'")
        conn.execute("CREATE TABLE members_b AS SELECT DATE '2024-02-01' date, stock_code, 'I' index_code FROM factor_data WHERE stock_code='B'")
    config = {'duckdb_path': str(source), 'start_date': '2024-02-01', 'end_date': '2024-02-29',
        'pool_snapshot_path': str(tmp_path / 'pool.json')}
    return source, config


POOLS = [{'name': 'demo', 'filters': [StockFilter('index_code', '==', 'I')]}]


def read_pool(config):
    manager = DynamicStockPoolManager(None, duckdb_path=config['duckdb_path'])
    try:
        return {'demo': manager.get_stock_pools_for_period(config['start_date'], config['end_date'],
            POOLS[0]['filters'], rebalance_schedule='monthly')}
    finally:
        manager._duckdb_adapter.close()


def test_default_config_change_invalidates_automatic_pool_snapshot(pool_store, tmp_path, monkeypatch):
    source, config = pool_store
    data = load_data_access_config().as_dict()
    path = tmp_path / 'default.json'
    path.write_text(json.dumps(data))
    monkeypatch.setattr(data_access_config, 'DEFAULT_CONFIG_PATH', path)
    first = read_pool(config)
    runner._save_pool_snapshot(config, POOLS, first)
    assert runner._load_pool_snapshot(config, POOLS) == first
    explicit = {**config, 'data_config_path': str(path)}
    assert runner._pool_snapshot_fingerprint(config, POOLS) == runner._pool_snapshot_fingerprint(explicit, POOLS)
    data['tables']['members_b'] = data['tables']['index_constituents']
    data['index_constituents']['table'] = 'members_b'
    path.write_text(json.dumps(data))
    assert read_pool(config) == {'demo': {'2024-02-01': ['B']}}
    assert runner._load_pool_snapshot(config, POOLS) is None


def test_frozen_version_change_invalidates_only_automatic_snapshot(pool_store, tmp_path, monkeypatch):
    source, config = pool_store
    store = tmp_path / 'input.duckdb'
    refs = {table: migrate_table(source, store, table, role='input', execute=True)['ref']
        for table in ['factor_data', 'price_data', 'index_constituents', 'trading_calendar']}
    with duckdb.connect(str(source)) as conn:
        conn.execute("UPDATE index_constituents SET stock_code='B'")
    revised = migrate_table(source, store, 'index_constituents', role='input', execute=True)['ref']
    config['duckdb_path'] = str(store)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'input_db': str(store), 'inputs': refs}))
    first = read_pool(config)
    runner._save_pool_snapshot(config, POOLS, first)
    assert runner._load_pool_snapshot(config, POOLS) == first
    frozen = {**config, 'pool_snapshot_read_only': True,
        'pool_snapshot_sha256': runner._sha256_file(config['pool_snapshot_path'])}
    before = store.stat()
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'input_db': str(store),
        'inputs': {**refs, 'index_constituents': revised}}))
    assert read_pool(config) == {'demo': {'2024-02-01': ['B']}}
    assert store.stat().st_mtime_ns == before.st_mtime_ns
    assert runner._load_pool_snapshot(config, POOLS) is None
    assert runner._load_pool_snapshot(frozen, POOLS) == first


def test_legacy_filter_snapshot_is_invalidated_but_frozen_evidence_survives(pool_store, monkeypatch):
    _, config = pool_store
    first = read_pool(config)
    with monkeypatch.context() as legacy:
        legacy.setattr(runner, 'POOL_SNAPSHOT_CONTRACT', 'resolved-selection-v2')
        runner._save_pool_snapshot(config, POOLS, first)
    frozen = {**config, 'pool_snapshot_read_only': True,
              'pool_snapshot_sha256': runner._sha256_file(config['pool_snapshot_path'])}
    assert runner._load_pool_snapshot(config, POOLS) is None
    assert runner._load_pool_snapshot(frozen, POOLS) == first


def test_realization_receipt_requires_matching_effective_config(tmp_path, monkeypatch):
    class Cached:
        DATA_FREQUENCY = '5m'
        FACTOR_VALUE_CACHE_DIR = str(tmp_path)
    source_hash = runner._sha256_file(runner.inspect.getsourcefile(Cached))
    values_path = tmp_path / f'{source_hash}.parquet'
    pd.DataFrame({'A': [1.]}, index=pd.to_datetime(['2024-01-02'])).to_parquet(values_path)
    metadata = {'schema_version': 'quanta_alpha.factor_value_cache.v1', 'source_sha256': source_hash,
        'data_file': values_path.name, 'data_sha256': runner._sha256_file(values_path),
        'start_date': '2024-01-01', 'end_date': '2024-01-03'}
    receipt = tmp_path / f'{source_hash}.json'
    config = {'start_date': '2024-01-01', 'end_date': '2024-01-03'}
    receipt.write_text(json.dumps(metadata))
    assert runner._load_factor_value_cache(Cached, config) is None
    data = load_data_access_config().as_dict()
    from factor_mining.symbolic.quanta_alpha import _write_factor_value_cache
    written = _write_factor_value_cache(tmp_path, source_hash=source_hash,
        panel=pd.DataFrame({'date': pd.to_datetime(['2024-01-02']), 'code': ['A']}),
        prediction=pd.Series([1.]), panel_hash='synthetic', **config)
    assert written['data_access'] == data
    assert runner._load_factor_value_cache(Cached, config).iloc[0, 0] == 1.
    data['tables']['revised_intraday'] = dict(data['tables']['price_data_5m'])
    data['price_tables']['5m'] = 'revised_intraday'
    path = tmp_path / 'default.json'
    path.write_text(json.dumps(data))
    monkeypatch.setattr(data_access_config, 'DEFAULT_CONFIG_PATH', path)
    assert runner._load_factor_value_cache(Cached, config) is None


def test_pool_snapshot_invalidated_even_if_database_stat_is_preserved(tmp_path, monkeypatch):
    import os
    from data_pipeline.loaders._transactions import import_transaction
    import run_analysis_main as runner
    monkeypatch.delenv('QUANT_DATA_BINDINGS', raising=False)
    path = tmp_path / 'market.duckdb'
    with duckdb.connect(str(path)) as conn, import_transaction(conn):
        conn.execute("CREATE TABLE prices AS SELECT 10 AS close")
    config = {'duckdb_path': str(path), 'pool_snapshot_path': str(tmp_path / 'pool.json')}
    pools = {'demo': {'2024-01': ['A']}}
    runner._save_pool_snapshot(config, [], pools)
    assert runner._load_pool_snapshot(config, []) == pools
    stat = path.stat()
    with duckdb.connect(str(path)) as conn, import_transaction(conn):
        conn.execute('UPDATE prices SET close=20')
    real_stat = os.stat
    # Hold the old stat identity fixed to isolate the committed generation.
    monkeypatch.setattr(os, "stat", lambda target, *a, **kw:
        stat if str(target) == str(path) else real_stat(target, *a, **kw))
    assert runner._load_pool_snapshot(config, []) is None


@pytest.mark.parametrize("change", ["missing_previous", "source_priority"])
def test_pool_policy_change_invalidates_automatic_snapshot(pool_store, tmp_path, monkeypatch, change):
    from utils import stock_pool_schedule
    _, config = pool_store
    policy = stock_pool_schedule.load_pool_policy()
    path = tmp_path / 'pool_policy.json'
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(stock_pool_schedule, 'DEFAULT_CONFIG', path)
    first = read_pool(config)
    runner._save_pool_snapshot(config, POOLS, first)
    assert runner._load_pool_snapshot(config, POOLS) == first
    if change == 'missing_previous':
        policy['selection']['missing_previous'] = 'raise'
    else:
        policy['selection']['source_priority']['percentile'] = ['fundamental', 'price']
    path.write_text(json.dumps(policy))
    assert runner._load_pool_snapshot(config, POOLS) is None


def test_materialization_cache_evidence(tmp_path):
    from backtest_and_analysis.analysis_runner.cache_and_persistence import materialization_cache_paths

    class Cached:
        DATA_FREQUENCY = "5m"
        FACTOR_VALUE_CACHE_DIR = str(tmp_path)

    config = {"cache_dir": str(tmp_path / "panel"), "forward_returns_cache_dir": str(tmp_path / "shared")}
    paths = materialization_cache_paths(Cached, config, True)
    assert paths[0] == dict(name="factor_value", path=str(tmp_path), cache_enabled=True, cache_hit=True)
    assert {p["path"] for p in paths[1:]} >= set(config.values())
    assert all(not p["cache_enabled"] and not p["cache_hit"] for p in paths[1:])


def test_native_materialization_records_actual_inputs_and_receipt(tmp_path, monkeypatch):
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db
    from slots import build_slot_from_config
    from examples.cn_equity_bars import NativeDailyMomentumFactor
    from backtest_and_analysis.analysis_runner.factor_execution import analyze_factor_dynamic
    from backtest_and_analysis.result_writer import ResultWriter
    from backtest_and_analysis.evaluation.acceptance_binding import raw_hashes

    db = build_native_cn_equity_mini_db(tmp_path / "mini.duckdb", include_5m=False)
    cache = tmp_path / "empty"
    monkeypatch.setenv("QUANT_CACHE_DIR", str(cache))
    writer = ResultWriter(duckdb_path=str(tmp_path / "out.duckdb"), factor_values_store=tmp_path / "store")
    pools = {"2026-01-05": ["000001.XSHE", "600000.XSHG"], "2026-01-08": ["600000.XSHG"]}
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config("config/markets/cn_equity_bars_v1/slots/01_daily.yaml", connection=conn)
        config = dict(_slot=slot, analysis_mode="cross_sectional", start_date="2026-01-05",
                      end_date="2026-01-16", materialize_only=True, cache_dir=str(cache / "factor_values"),
                      forward_returns_cache_dir=str(cache / "forward_returns"),
                      _resolved_factor_start_dates={"NativeDailyMomentumFactor": "2026-01-05"})
        evidence = {}
        assert analyze_factor_dynamic(NativeDailyMomentumFactor, {"name": "all_a"}, config, conn,
                                      writer, None, pools, evidence=evidence, shared_context=object())
    item = json.loads(json.dumps(evidence))
    assert item["period_pools_map_mat"] == pools
    assert item["store_was_empty"] and item["receipt"]["inserted"] > 0
    assert item["receipt"]["skipped"] == 0 and item["receipt"]["shards_written"]
    assert raw_hashes(writer.factor_values_store, item["receipt"]) == item["raw_sha256"]
    assert item["db_snapshot_sha256"] == runner._sha256_file(db)
    directories = {p["name"]: p["path"] for p in item["effective_cache_paths"]}
    assert directories == dict(panel=str(cache / "factor_values"), causal_gate=str(cache / "factor_values"),
                               shared=None, factor_value=None, quant_cache=str(cache),
                               forward_returns=str(cache / "forward_returns"))
    assert all(not p["cache_enabled"] and not p["cache_hit"] for p in item["effective_cache_paths"])


def test_native_materializes_without_pread(tmp_path, monkeypatch):
    import os
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db
    from slots import build_slot_from_config
    from examples.cn_equity_bars import NativeDailyMomentumFactor
    from backtest_and_analysis.analysis_runner.factor_execution import analyze_factor_dynamic
    from backtest_and_analysis.result_writer import ResultWriter

    db = build_native_cn_equity_mini_db(tmp_path / "mini.duckdb", include_5m=False)
    root = tmp_path / "store"
    writer = ResultWriter(duckdb_path=str(tmp_path / "out.duckdb"), factor_values_store=root)
    monkeypatch.delattr(os, "pread", raising=False)
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config("config/markets/cn_equity_bars_v1/slots/01_daily.yaml", connection=conn)
        config = dict(_slot=slot, analysis_mode="cross_sectional", materialize_only=True,
                      start_date="2026-01-05", end_date="2026-01-16",
                      _resolved_factor_start_dates={"NativeDailyMomentumFactor": "2026-01-05"})
        pools = {"2026-01-05": ["000001.XSHE", "600000.XSHG"]}
        evidence = {}
        assert analyze_factor_dynamic(NativeDailyMomentumFactor, {"name": "all_a"},
                                      config, conn, writer, None, pools, evidence=evidence)
        assert "db_snapshot_sha256" not in evidence
    assert list(root.rglob("*.parquet"))
