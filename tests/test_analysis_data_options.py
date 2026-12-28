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
from utils.config import load_and_parse_config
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


def test_factor_data_start_date_decoupled_from_requirements_yaml_and_uses_calendar(monkeypatch):
    """Spec-First #1 (I2 + I1): _factor_data_start_date resolves class contract over trading calendar without requirements.yaml."""
    from backtest_and_analysis.analysis_runner.cache_and_persistence import _factor_data_start_date
    from utils import factor_base
    from utils.contracts.factor_contract import FactorContract
    from utils.trading_calendar import CalendarCoverageError, TradingCalendar

    def forbid_requirements(*_args, **_kwargs):
        pytest.fail("single-factor analysis must not read config/factors/requirements.yaml")

    monkeypatch.setattr(factor_base, "_load_factor_requirements", forbid_requirements)
    monkeypatch.setattr(factor_base, "_get_pit_window_from_config", forbid_requirements)

    # Calendar with weekend (Jan 6-7, Jan 13-14) and mid-week holiday (Jan 10)
    sessions = pd.to_datetime([
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-01-08", "2024-01-09", "2024-01-11", "2024-01-12", "2024-01-15",
    ])
    calendar = TradingCalendar(sessions, "2024-01-02", "2024-01-15", "SYNTH_CAL")
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda **_kw: calendar)

    class SynthContractFactor(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5)

    # No factor_history_start_date -> returns analysis_start unchanged
    assert _factor_data_start_date(SynthContractFactor, {"start_date": "2024-01-15"}) == "2024-01-15"

    # 5 trading sessions before 2024-01-15: [Jan 5, Jan 8, Jan 9, Jan 11, Jan 12] -> Jan 5 (NOT Jan 10 calendar days)
    cfg = {"start_date": "2024-01-15", "factor_history_start_date": "2024-01-02"}
    assert _factor_data_start_date(SynthContractFactor, cfg) == "2024-01-05"

    # Truncating floor raises CalendarCoverageError
    with pytest.raises(CalendarCoverageError, match="truncates declared warmup sessions"):
        _factor_data_start_date(
            SynthContractFactor,
            {"start_date": "2024-01-15", "factor_history_start_date": "2024-01-08"},
        )

    # Multi-declaration takes max; REQUIRED_HISTORY_WINDOW converts intraday bars -> sessions
    class SynthIntradayReqWindow(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=2)
        DATA_FREQUENCY = "5m"
        REQUIRED_HISTORY_WINDOW = 145  # ceil(145 / 48) = 4 sessions > 2

    assert _factor_data_start_date(SynthIntradayReqWindow, cfg) == "2024-01-08"

    class Synth1mReqWindow(FactorBase):
        DATA_FREQUENCY = "1min"
        REQUIRED_HISTORY_WINDOW = 481  # ceil(481 / 240) = 3 sessions

    assert _factor_data_start_date(Synth1mReqWindow, cfg) == "2024-01-09"


@pytest.mark.parametrize(
    "attrs",
    [
        {},
        {"FACTOR_CONTRACT": {"lookback_sessions": 5}, "pit_window": 10},
        {"WARMUP_SESSIONS": True},
        {"WARMUP_SESSIONS": -1},
        {"WARMUP_SESSIONS": 1.5},
        {"REQUIRED_HISTORY_WINDOW": True},
        {"REQUIRED_HISTORY_WINDOW": 0},
        {"REQUIRED_HISTORY_WINDOW": -5},
        {"REQUIRED_HISTORY_WINDOW": 10, "DATA_FREQUENCY": "3m"},
    ],
    ids=[
        "undeclared",
        "conflict_pit_window",
        "warmup_bool",
        "warmup_negative",
        "warmup_float",
        "req_window_bool",
        "req_window_zero",
        "req_window_negative",
        "req_window_unknown_freq",
    ],
)
def test_factor_data_start_date_fail_closed_on_missing_or_invalid_declarations(attrs):
    """Spec-First #2 (I1): missing, conflicting, or invalid warmup declarations fail closed with ValueError."""
    from backtest_and_analysis.analysis_runner.cache_and_persistence import _factor_data_start_date

    synth_cls = type("SynthInvalidFactor", (FactorBase,), attrs)
    cfg = {"start_date": "2024-01-15", "factor_history_start_date": "2024-01-02"}
    with pytest.raises(ValueError):
        _factor_data_start_date(synth_cls, cfg)


def test_factor_data_start_date_explicit_zero_warmup_sessions():
    """Spec-First #2 (I1): explicit WARMUP_SESSIONS=0 returns analysis_start when history_floor <= analysis_start."""
    from backtest_and_analysis.analysis_runner.cache_and_persistence import _factor_data_start_date
    from utils.trading_calendar import CalendarCoverageError

    class SynthZeroWarmup(FactorBase):
        WARMUP_SESSIONS = 0

    assert _factor_data_start_date(
        SynthZeroWarmup,
        {"start_date": "2024-01-15", "factor_history_start_date": "2024-01-15"},
    ) == "2024-01-15"
    with pytest.raises(CalendarCoverageError, match="truncates declared warmup sessions"):
        _factor_data_start_date(
            SynthZeroWarmup,
            {"start_date": "2024-01-15", "factor_history_start_date": "2024-01-16"},
        )


@pytest.mark.parametrize(
    ("cal_id", "freq", "req_window", "expected_sessions"),
    [
        ("UTC_24X7", "1m", 1440, 1),
        ("UTC_24X7", "1m", 1441, 2),
        ("UTC_24X7", "15m", 96, 1),
        ("UTC_24X7", "15m", 97, 2),
        ("UTC_24X7", "1h", 24, 1),
        ("UTC_24X7", "1h", 49, 3),
        ("UTC_24X7", "4h", 6, 1),
        ("UTC_24X7", "4h", 7, 2),
        ("UTC_24X7", "1w", 2, 14),
        ("XSHG", "5m", 145, 4),
        ("XSHG", "1m", 481, 3),
        ("XSHG", "15m", 33, 3),
        ("XSHG", "1h", 5, 2),
    ],
    ids=lambda v: str(v),
)
def test_c3_warmup_sessions_uses_declarative_session_calendar(
    cal_id: str, freq: str, req_window: int, expected_sessions: int,
) -> None:
    """NERE-3168 C3 (I2): warmup sessions derive bars/session from SessionCalendar + Frequency."""
    from backtest_and_analysis.analysis_runner.cache_and_persistence import (
        _factor_data_start_date,
        _resolve_declared_warmup_sessions,
    )
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar(cal_id, "2024-01-01", "2024-01-31")
    cls = type("SynthFreqFactor", (FactorBase,), {"DATA_FREQUENCY": freq, "REQUIRED_HISTORY_WINDOW": req_window})
    cfg = {"start_date": "2024-01-25", "factor_history_start_date": "2024-01-01", "session_calendar": cal}
    assert _resolve_declared_warmup_sessions(cls, cfg) == expected_sessions
    expected_start = cal.previous_sessions("2024-01-25", expected_sessions)[0].strftime("%Y-%m-%d")
    assert _factor_data_start_date(cls, cfg) == expected_start


@pytest.mark.parametrize("bad_freq", ["4h", "3m", "invalid_freq"])
def test_c3_warmup_without_calendar_fails_closed_for_non_legacy_freq(bad_freq: str) -> None:
    """NERE-3168 C3 (I2): without a clock-bearing calendar, non-legacy frequencies fail closed."""
    from backtest_and_analysis.analysis_runner.cache_and_persistence import _resolve_declared_warmup_sessions

    cls = type("SynthNoCalFactor", (FactorBase,), {"DATA_FREQUENCY": bad_freq, "REQUIRED_HISTORY_WINDOW": 10})
    with pytest.raises(ValueError, match="Unsupported data frequency"):
        _resolve_declared_warmup_sessions(cls, {"start_date": "2024-01-15"})


def test_c3_warmup_covers_hours_before_half_day() -> None:
    """NERE-3168 Gate 1 R1 #3 (C3/I2): actual session bar accumulation covers half-days without truncation."""
    from backtest_and_analysis.analysis_runner.cache_and_persistence import _factor_data_start_date
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    class HourlyFactor(FactorBase):
        DATA_FREQUENCY = "1h"
        REQUIRED_HISTORY_WINDOW = 7

    cal = SessionCalendar("NYSE", "2024-11-15", "2024-12-03")
    assert len(BarSchedule(cal, "1h").for_session("2024-11-29")) == 4
    cfg = {"start_date": "2024-12-02", "factor_history_start_date": "2024-11-15", "session_calendar": cal}
    assert _factor_data_start_date(HourlyFactor, cfg) == "2024-11-27"


@pytest.mark.parametrize(
    "case,payload,expected_exc",
    [
        ("missing_file", None, FileNotFoundError),
        ("malformed_json", "{not-json", ValueError),
        ("non_object_json", "[1, 2, 3]", ValueError),
        ("sqlite_results_db", '{"results_database": {"db_backend": "sqlite", "duckdb_path": "r.duckdb"}}', ValueError),
        ("missing_results_duckdb_path", '{"results_database": {"db_backend": "duckdb"}}', ValueError),
        ("bad_pool_filter", '{"dynamic_pools": {"p": {"filters": [{"field": "market_cap"}]}}}', ValueError),
    ],
)
def test_config_analysis_loader_rejects_missing_and_invalid_inputs(
    tmp_path: Path, case: str, payload: str | None, expected_exc: type[Exception]
) -> None:
    """NERE-3271: utils.config analysis loader fails closed on missing/invalid configs and config_loader is retired."""
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("utils.config_loader")

    target = tmp_path / f"{case}.json"
    if payload is not None:
        target.write_text(payload, encoding="utf-8")
    with pytest.raises(expected_exc):
        load_and_parse_config(str(target))


@pytest.mark.parametrize(
    "cfg,expected",
    [
        ({}, {"enabled": True}),
        ({"pit_adjustment": {"enabled": False}}, {"enabled": False}),
    ],
)
def test_load_pit_config_and_pool_filters_via_utils_config(cfg: dict, expected: dict) -> None:
    """NERE-3271: load_pit_config and create_pool_configs_from_json work from utils.config and validate bad types."""
    from utils.config import ConfigError, create_pool_configs_from_json, load_pit_config

    assert load_pit_config(cfg) == expected
    with pytest.raises(ConfigError):
        load_pit_config({"pit_adjustment": {"enabled": "yes"}})

    pools = create_pool_configs_from_json({
        "dynamic_pools": {
            "active": {
                "enabled": True,
                "filters": [{"field": "market_cap", "operator": "between", "value": [10, 50]}],
                "max_stocks": 20,
            },
            "disabled": {"enabled": False, "filters": []},
        }
    })
    assert list(pools) == ["active"]
    assert pools["active"]["filters"][0].value == (10, 50)


@pytest.mark.parametrize(
    "parse_name,payload,field",
    [
        ("load_pit_config", {"pit_adjustment": None}, "pit_adjustment"),
        ("create_pool_configs_from_json", {"dynamic_pools": {"p": {"filters": None}}}, "filters"),
        ("create_pool_configs_from_json", {"dynamic_pools": None}, "dynamic_pools"),
    ],
)
def test_explicit_null_analysis_config_is_rejected(parse_name: str, payload: dict, field: str) -> None:
    """NERE-3271 R1 P1-1: explicit null sections must raise ConfigError instead of coercing to defaults."""
    import utils.config as cfg_mod

    parse = getattr(cfg_mod, parse_name)
    with pytest.raises(cfg_mod.ConfigError, match=field):
        parse(payload)


@pytest.mark.parametrize("bad_uid", ["", "   ", 123, True, []])
def test_dynamic_pool_universe_id_passthrough_and_validation(bad_uid: object) -> None:
    """NERE-3519: universe_id is trimmed/preserved across JSON and runner pool parsers, and invalid values fail closed."""
    from backtest_and_analysis.analysis_runner.batch_workers import parse_dynamic_pool_config
    from utils.config import ConfigError, create_pool_configs_from_json

    cfg = {
        "dynamic_pools": {
            "csi300_constituents": {"enabled": True, "universe_id": "  000300.XSHG  ", "filters": []},
            "default_pool": {"enabled": True, "filters": []},
        }
    }
    parsed_json = create_pool_configs_from_json(cfg)
    assert parsed_json["csi300_constituents"]["universe_id"] == "000300.XSHG"
    assert parsed_json["default_pool"]["universe_id"] is None

    parsed_runner = {item["name"]: item for item in parse_dynamic_pool_config(cfg)}
    assert parsed_runner["csi300_constituents"]["universe_id"] == "000300.XSHG"
    assert parsed_runner["default_pool"]["universe_id"] is None
    # Idempotent when runner parses output already normalized by create_pool_configs_from_json.
    parsed_again = {item["name"]: item for item in parse_dynamic_pool_config({"dynamic_pools": parsed_json})}
    assert parsed_again["csi300_constituents"]["universe_id"] == "000300.XSHG"
    assert parsed_again["default_pool"]["universe_id"] is None

    bad_cfg = {"dynamic_pools": {"p": {"enabled": True, "universe_id": bad_uid, "filters": []}}}
    with pytest.raises(ConfigError, match="universe_id"):
        create_pool_configs_from_json(bad_cfg)
    with pytest.raises(ValueError, match="universe_id"):
        parse_dynamic_pool_config(bad_cfg)


