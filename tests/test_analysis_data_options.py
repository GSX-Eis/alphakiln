"""Exercise the private analysis entrypoints with real local readers."""
import json
from pathlib import Path
import duckdb
from calendar_test_support import seed_calendar
from market_db_samples import declare_market_db
import pandas as pd
import pytest
import run_analysis_main as runner
from backtest_and_analysis.result_writer import ResultWriter
from utils.factor_base import FactorBase
from utils.data_access_config import load_data_access_config
from utils.config_loader import load_and_parse_config
from utils.market_factor import MarketFactorValueStore
from backtest_and_analysis.factor_loader import FactorLoader


FACTOR = '''from utils.factor_base import FactorBase
class Probe(FactorBase):
    def _get_raw_data_for_factor(self):
        return self._fetch_raw_data(['close'], table_name='price_data')
    def calculate_factor(self, data):
        return data.pivot(index='date', columns='code', values='close')
'''

@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv('QUANT_DATA_BINDINGS',raising=False)
    db=tmp_path/'input.duckdb'
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, 'cn_equity')
        seed_calendar(conn, '2024-01-01', '2024-03-01')
        conn.execute(
            "CREATE TABLE price_data_daily AS "
            "SELECT CAST(d AS DATE) date, symbol AS stock_code, "
            "(1. + idx + d_off - 0.1) AS open, (1. + idx + d_off + 0.1) AS high, "
            "(1. + idx + d_off - 0.2) AS low, (1. + idx + d_off) AS close, "
            "1000. AS volume, (1. + idx + d_off) * 1000. AS money, 1. AS factor "
            "FROM (VALUES ('A',0),('B',1),('C',2),('D',3),('E',4),('F',5),('G',6),('H',7),('I',8),('J',9)) t(symbol,idx), "
            "(VALUES ('2024-01-23',-1.2),('2024-01-24',-1.0),('2024-01-25',-0.8),('2024-01-26',-0.6),('2024-01-29',-0.4),('2024-01-30',-0.2),('2024-01-31',0.),('2024-02-01',0.2),('2024-02-02',0.4)) dt(d,d_off)"
        )
        conn.execute(
            "CREATE TABLE wanted_prices AS "
            "SELECT CAST(d AS DATE) trade_date, symbol, "
            "(99. + idx + d_off - 0.1) AS open, (99. + idx + d_off + 0.1) AS high, "
            "(99. + idx + d_off - 0.2) AS low, (99. + idx + d_off) AS close, "
            "1000. AS volume, (99. + idx + d_off) * 1000. AS money, 1. AS factor "
            "FROM (VALUES ('A',0),('B',1),('C',2),('D',3),('E',4),('F',5),('G',6),('H',7),('I',8),('J',9)) t(symbol,idx), "
            "(VALUES ('2024-01-23',-1.2),('2024-01-24',-1.0),('2024-01-25',-0.8),('2024-01-26',-0.6),('2024-01-29',-0.4),('2024-01-30',-0.2),('2024-01-31',0.),('2024-02-01',0.2),('2024-02-02',0.4)) dt(d,d_off)"
        )
    data=load_data_access_config().as_dict()
    data['price_tables']['daily']='wanted_prices'
    data['tables']['wanted_prices']={'date_column':'trade_date','stock_column':'symbol','parquet_subdir':'wanted_prices','default_fields':['close']}
    path=tmp_path/'access.json';path.write_text(json.dumps(data))
    factor=tmp_path/'probe.py';factor.write_text(FACTOR)
    return db,path,factor


@pytest.mark.parametrize('dual', [False,True,'fallback'])
def test_dynamic_analysis_reads_configured_dataset(setup,tmp_path,dual):
    db,path,factor_file=setup
    results_db=tmp_path/'results.duckdb'
    config={'start_date':'2024-01-23','end_date':'2024-01-31','duckdb_path':str(db),
        'data_config_path':str(path),'pit_adjustment':{'enabled':False},'materialize_only':True}
    if dual:
        parquet=tmp_path/'parquet';parquet.mkdir()
        config.update(parquet_dir=str(parquet),source_policy='duckdb_then_parquet_on_empty')
        if dual == 'fallback':
            folder=parquet/'wanted_prices'/'year=2024'/'month=1';folder.mkdir(parents=True)
            with duckdb.connect(str(db)) as conn:
                conn.execute('COPY wanted_prices TO ? (FORMAT PARQUET)',[str(folder/'part.parquet')])
                conn.execute('DELETE FROM wanted_prices')
    cls=FactorLoader.load_factor_class_from_file(str(factor_file))[0]
    writer=ResultWriter(str(results_db),export_parquet=False)
    assert runner.analyze_factor_dynamic(cls,{},config,None,writer,None,{'2024-01':list('ABCDE')})
    stored=MarketFactorValueStore.beside_results_database(results_db).read_factor_values(factor_id='Probe_dynamic_pool')
    wide=stored.pivot(index='session_id',columns='instrument_id',values='factor_value')
    assert wide.loc['2024-01-31','A']==99.


@pytest.mark.parametrize('directory', [False,True])
def test_static_loader_forwards_data_options(setup,directory):
    db,path,factor_file=setup
    load=FactorLoader.load_all_factors if directory else FactorLoader.load_factor_from_file
    factors=load(str(factor_file.parent if directory else factor_file),None,'2024-01-01','2024-01-31',['A'],None,
        duckdb_path=str(db), data_config_path=str(path),pit_enabled=False)
    assert len(factors)==1
    try: assert factors[0].get_factor_values().loc['2024-01-31','A']==99.
    finally: factors[0]._duckdb_adapter.close()


def test_dynamic_file_options_are_resolved_and_reach_analysis_config(setup,tmp_path):
    db,path,_=setup
    cfg=tmp_path/'analysis.json'
    cfg.write_text(json.dumps({'database':{'duckdb_path':str(db),'data_config_path':path.name,
         'source_policy':'duckdb_then_parquet_on_empty'},'dynamic_pools':{'demo':{'filters':[]}}}))
    database,analysis,pools=load_and_parse_config(str(cfg))
    assert analysis['data_config_path']==str(path)
    assert analysis['source_policy']=='duckdb_then_parquet_on_empty'
    assert database['data_config_path']==str(path)


def test_pool_snapshot_identity_includes_mapping_contents(setup):
    db,path,_=setup
    cfg={'duckdb_path':str(db),'data_config_path':str(path)}
    before=runner._pool_snapshot_fingerprint(cfg,[])
    data=json.loads(path.read_text()); data['price_tables']['daily']='price_data_daily';path.write_text(json.dumps(data))
    assert runner._pool_snapshot_fingerprint(cfg,[]) != before


def test_static_main_receives_custom_mapping(setup,tmp_path):
    db,path,factor_file=setup
    results_db=tmp_path/'output.duckdb'
    runner.main({'start_date':'2024-01-23','end_date':'2024-01-31','duckdb_path':str(db),
        'results_duckdb_path':str(results_db),'results_export_parquet':False,
        'price_table':'price_data_daily','n_quantiles':2,'ic_periods':[1],
        'code_list':list('ABCDEFGHIJ'),'factor_file':str(factor_file),
        'data_config_path':str(path),'use_precomputed_returns':False,'max_workers':1})
    stored=MarketFactorValueStore.beside_results_database(results_db).read_factor_values(factor_id='Probe')
    wide=stored.pivot(index='session_id',columns='instrument_id',values='factor_value')
    assert wide.loc['2024-01-31','A']==99.
    with duckdb.connect(str(results_db),read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM factor_analysis_results WHERE factor_name='Probe'").fetchone()[0] > 0


def test_new_data_options_bypass_old_realization_receipt(tmp_path):
    cache_dir=tmp_path/'factor_value_cache'
    cache_dir.mkdir()

    class Cached:
        DATA_FREQUENCY='5m'
        FACTOR_VALUE_CACHE_DIR=str(cache_dir)

    source_hash=runner._sha256_file(runner.inspect.getsourcefile(Cached))
    (cache_dir/f'{source_hash}.json').write_text('{"schema_version":"stale"}',encoding='utf-8')
    with pytest.raises(RuntimeError, match='schema mismatch'):
        runner._load_factor_value_cache(Cached, {'start_date':'2024-01-01','end_date':'2024-01-03'})
    assert runner._load_factor_value_cache(Cached, {'data_config_path':'new.json'}) is None
    assert runner._load_factor_value_cache(Cached, {'source_policy':'duckdb_then_parquet_on_empty'}) is None


def test_dual_source_mutable_pool_cache_is_not_reused(tmp_path):
    path=tmp_path/'snapshot.json'
    cfg={'pool_snapshot_path':str(path),'source_policy':'duckdb_then_parquet_on_empty'}
    path.write_text(json.dumps({'fingerprint':runner._pool_snapshot_fingerprint(cfg,[]),'pools':{'demo':{'2024-01':['OLD']}}}))
    assert runner._load_pool_snapshot(cfg,[]) is None


@pytest.mark.parametrize('dual', [False, True])
def test_main_precomputed_pools_use_configured_index_source(setup,tmp_path,dual):
    db,path,factor_file=setup
    with duckdb.connect(str(db)) as conn:
        conn.execute('CREATE TABLE factor_data AS SELECT * FROM price_data_daily')
        conn.execute("CREATE TABLE members AS SELECT DATE '2024-02-01' AS day, 'A' AS security, 'I' AS benchmark")
    data=json.loads(path.read_text())
    data['tables']['members']={'date_column':'day','stock_column':'security','parquet_subdir':'members','default_fields':[]}
    data['index_constituents']={'table':'members','index_column':'benchmark'}
    path.write_text(json.dumps(data))
    pool_capture=tmp_path/'captured_pool.json'
    factor_file.write_text(
        "import json\n"
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class Probe(FactorBase):\n"
        "    def _get_raw_data_for_factor(self):\n"
        f"        open({str(pool_capture)!r}, 'w', encoding='utf-8').write(json.dumps(self.monthly_stock_pools))\n"
        "        return pd.DataFrame({'date': pd.to_datetime(['2024-02-01'] * 5 + ['2024-02-02'] * 5), 'code': list('ABCDE') * 2, 'value': [99. + i for i in range(5)] * 2})\n"
        "    def calculate_factor(self, data):\n"
        "        return data.pivot(index='date', columns='code', values='value')\n",
        encoding='utf-8',
    )
    results_db=tmp_path/'output.duckdb'
    config={'start_date':'2024-02-01','end_date':'2024-02-29','duckdb_path':str(db),
        'results_duckdb_path':str(results_db),'results_export_parquet':False,
        'price_table':'price_data_daily','fundamental_table':'factor_data','factor_file':str(factor_file),'data_config_path':str(path),
        'materialize_only':True,'max_workers':1,'use_dynamic_pools':True,
        'dynamic_pools':{'demo':{'rebalance_schedule':'monthly',
        'filters':[{'field':'index_code','operator':'==','value':'I'}]}}}
    if dual:
        # Force membership fallback; fundamental tables and calendar stay in DuckDB.
        folder=tmp_path/'parquet'/'members';folder.mkdir(parents=True)
        with duckdb.connect(str(db)) as conn:
            conn.execute('COPY members TO ? (FORMAT PARQUET)',[str(folder/'part.parquet')])
            conn.execute('DELETE FROM members')
        config.update(parquet_dir=str(tmp_path/'parquet'),source_policy='duckdb_then_parquet_on_empty')
    runner.main(config)
    assert json.loads(pool_capture.read_text(encoding='utf-8'))=={'2024-02-01':['A']}
    stored=MarketFactorValueStore.beside_results_database(results_db).read_factor_values(factor_id='Probe_demo')
    assert len(stored)==10
