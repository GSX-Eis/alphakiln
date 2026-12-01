"""Exercise the XNYS profile from Harness import through bound factor evaluation."""
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from test_factor_base_slot_single_track import TurnoverFactor
def _json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False), encoding='utf-8')
    return path
from tools.agent_harness.cli import main
from utils.bar_evaluation_store import query_bar_evaluation_detail
from utils.market_db import load_market_db_profile_yaml
from utils.market_db.identity import market_db_identity
from utils.market_db.research import open_research_slot
from utils.market_factor import MarketFactorValueStore
from utils.session_calendar import SessionCalendar
from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig
from utils.time_axis import BarSchedule, Frequency

ROOT = Path(__file__).resolve().parents[1]
START, END = "2026-03-05", "2026-03-13"
SYMBOLS = ["AAPL.XNAS", "MSFT.XNAS", "JPM.XNYS"]


def _assert_no_ashare_rules(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"st_filter", "price_limit"}:
                assert child is False
            _assert_no_ashare_rules(key)
            _assert_no_ashare_rules(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_ashare_rules(child)
    elif isinstance(value, str):
        assert "XSHG" not in value
        assert "LOCAL_A_SHARE_XSHG_CROSSCHECKED" not in value


def test_stage7_us_equity_import_compute_persist_and_evaluate(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("QUANT_OUTPUT_CONTEXT", raising=False)
    template = ROOT / "config/market_databases/us_equity.yaml"
    profile = load_market_db_profile_yaml(template)
    identity = market_db_identity(profile)
    database = tmp_path / "ny.duckdb"
    out = tmp_path / "runs"
    def run(*args, run_id="stage7-us"):
        code = main([*map(str, args), "--output-root", str(out), "--run-id", run_id])
        payload = json.loads(capsys.readouterr().out)
        assert code == payload["exit_code"] == 0, payload
        return payload

    initialized = run("market-db", "init", "--db", database, "--profile", template)
    assert initialized["metrics"]["profile_hash"] == profile.profile_hash

    calendar = SessionCalendar("XNYS", START, END)
    schedule = BarSchedule(calendar, Frequency.parse("1d"), bucket_strategy="session")
    rows = []
    for day, session in enumerate(calendar.sessions()):
        timestamp = schedule.for_session(session.strftime("%Y-%m-%d")).start_utc.item()
        for index, symbol in enumerate(SYMBOLS):
            close = 50.0 + 20 * index + day * (index + 1) + (-1) ** (index + day) * 0.5
            rows.append({
                "session_id": session.strftime("%Y-%m-%d"), "timestamp_utc": timestamp,
                "instrument_id": symbol, "frequency": "1d", "open": close - 0.25,
                "high": close + 1, "low": close - 1, "close": close,
                "volume": float(100 + 5 * day + index), "source": "synthetic", "data_version": "stage7",
            })
    bars = pd.DataFrame(rows)
    csv = tmp_path / "bars.csv"
    bars.drop(columns="session_id").to_csv(csv, index=False)
    metadata = _json(tmp_path / "instruments.json", [
        {"instrument_id": symbol, "exchange": symbol.split(".")[1], "asset_class": "equity",
         "calendar_id": "XNYS", "rth_reference_calendar": "XNYS", "timezone": "America/New_York",
         "price_adjustment": "none"}
        for symbol in SYMBOLS
    ])
    imported = run("import-bars", "--db", database, "--bars", csv, "--metadata", metadata)
    assert imported["metrics"]["imported_bars"] == len(bars)
    # The declarative adapter accepts a source projection of the canonical bars.
    with duckdb.connect(str(database)) as conn:
        conn.execute("""
            CREATE VIEW us_daily_inputs AS
            SELECT instrument_id, timestamp_utc, open, high, low, close, volume FROM market_bars_1d
        """)
    market_bytes = hashlib.sha256(database.read_bytes()).hexdigest()

    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(database)}}))
    slot_config = SlotConfig(
        1, "stage7_us", ProviderConfig("pmc", {"calendar_id": "XNYS", "start": START, "end": END}),
        ProviderConfig("duckdb_table", {
            "table": "us_daily_inputs", "frequency": "1d", "timestamp_anchor": "bar_start",
            "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "stage7",
            "column_mapping": {"timestamp_utc": "timestamp", **{name: name for name in (
                "instrument_id", "open", "high", "low", "close", "volume",
            )}},
        }),
        ProviderConfig("static", {"instruments": {
            symbol: {"asset_class": "equity", "currency": "USD"} for symbol in SYMBOLS
        }}),
        ProviderConfig("none"), ProviderConfig("open"),
        ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
        market_domain="us_equity",
    )

    store = MarketFactorValueStore(tmp_path / "factors")
    with open_research_slot(profile.db_id, slot_config, tmp_path) as (slot, path):
        assert path == database
        assert slot.calendar.calendar_id == "XNYS"
        assert slot.calendar.timezone == "America/New_York"
        assert {slot.universe.instrument_spec(symbol).currency for symbol in SYMBOLS} == {"USD"}
        clocks = slot.calendar.bar_grid("1d").set_index("session_id").timestamp_utc
        assert clocks.loc["2026-03-06"] == pd.Timestamp("2026-03-06 21:00Z")
        assert clocks.loc["2026-03-09"] == pd.Timestamp("2026-03-09 20:00Z")
        factor = TurnoverFactor(None, "turnover", START, END, stock_pool=SYMBOLS, slot=slot,
                                data_frequency="1d", cache_dir=str(tmp_path / "cache"))
        values = factor.get_factor_values(force_recalculate=True)
        assert values.notna().sum().sum() == len(bars)
        receipt = factor.save_bar_factor_values(store)

    factor_id = receipt.factor_identity_hash
    assert store.verify_store()["ok"]
    identities = store.list_identities(factor_identity_hash=factor_id)
    assert len(identities) == 1
    assert market_db_identity(identities.iloc[0].to_dict()) == identity
    factor_identity = json.loads(identities.iloc[0].identity_payload_json)
    assert market_db_identity(factor_identity) == identity
    _assert_no_ashare_rules(factor_identity)
    keys = ["session_id", "instrument_id"]
    saved = store.read_factor_values(factor_identity_hash=factor_id).set_index(keys).sort_index()
    expected = bars.assign(turnover=bars.close * bars.volume).set_index(keys).sort_index()
    assert saved.index.tolist() == expected.index.tolist()
    np.testing.assert_allclose(saved.factor_value, expected.turnover, rtol=0, atol=1e-12)

    request = _json(tmp_path / "evaluation.json", {
        "slot_config": slot_config.as_dict(), "factor_store_root": str(store.root), "factor_id": "turnover",
        "analysis_mode": "cross_sectional", "frequency": "1d", "horizons": [1], "n_quantiles": 3,
        "start_date": START, "end_date": END,
    })
    for command in ("single-factor-analysis", "time-series-analysis"):
        destination = tmp_path / command
        results_db = tmp_path / f"{command}.duckdb"
        result = run(command, "--config", request, "--market-db", profile.db_id,
                     "--output-dir", destination, "--results-db", results_db, run_id=command)
        manifest_path = Path(result["summary"]["summary_path"])
        assert manifest_path.is_relative_to(out)
        manifest = json.loads(manifest_path.read_text())
        assert manifest == result
        summary = json.loads((destination / "summary.json").read_text())
        stored = query_bar_evaluation_detail(results_db, result["metrics"]["results_db"]["identity_hash"])
        assert market_db_identity(manifest["metrics"]["data_identity"]) == identity
        assert market_db_identity(summary["data_identity"]) == identity
        assert market_db_identity(stored["run"]["data_identity"]) == identity
        assert summary["calendar_identity"]["calendar_id"] == "XNYS"
        assert summary["config"]["factor_identity_hash"] == factor_id
        assert summary["ic_by_horizon"]
        for document in (manifest, summary, stored["run"]):
            _assert_no_ashare_rules(document)
        labels = pd.read_csv(destination / "per_bar_labels.csv")
        assert set(labels.instrument_id) == set(SYMBOLS)
    assert hashlib.sha256(database.read_bytes()).hexdigest() == market_bytes


@pytest.fixture(scope="module")
def _us_split_market_db(tmp_path_factory):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db

    root = tmp_path_factory.mktemp("us_split_e2e")
    profile = load_market_db_profile_yaml(ROOT / "config/market_databases/us_equity.yaml")
    database = root / "ny_split.duckdb"
    init_market_db(database, profile)

    split_start, split_end = "2026-03-04", "2026-03-06"
    calendar = SessionCalendar("XNYS", split_start, split_end)
    schedule = BarSchedule(calendar, Frequency.parse("1d"), bucket_strategy="session")
    rows = []
    for day, session in enumerate(calendar.sessions()):
        timestamp = schedule.for_session(session.strftime("%Y-%m-%d")).start_utc.item()
        for index, symbol in enumerate(SYMBOLS):
            # AAPL.XNAS splits 2-for-1 on day >= 1 (factor 1.0 -> 2.0) while true adjusted close stays 100 + day.
            factor = 2.0 if (symbol == "AAPL.XNAS" and day >= 1) else 1.0
            adj_close = 100.0 + (index + 1) * day
            close = adj_close / factor
            volume = 100.0 * factor
            rows.append({
                "timestamp_utc": timestamp, "instrument_id": symbol, "frequency": "1d",
                "open": close, "high": close + 1.0, "low": close - 1.0, "close": close,
                "volume": volume, "factor": factor, "source": "synthetic", "data_version": "stage7",
            })
    metadata_df = pd.DataFrame([
        {"instrument_id": symbol, "exchange": symbol.split(".")[1], "asset_class": "equity",
         "calendar_id": "XNYS", "rth_reference_calendar": "XNYS", "timezone": "America/New_York",
         "price_adjustment": "split_dividend_factor"}
        for symbol in SYMBOLS
    ])
    with duckdb.connect(str(database)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), metadata_df)
        conn.execute("""
            CREATE VIEW us_daily_factor_inputs AS
            SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1d
        """)
    return profile, database, split_start, split_end


def test_stage7_us_equity_split_signal_factor_and_label_parity(_us_split_market_db, tmp_path, monkeypatch):
    """C2 (I1/I7): XNYS declarative slot with factor column aligns FactorBase and evaluate_slot."""
    from backtest_and_analysis.time_series.evaluator import evaluate_slot

    monkeypatch.delenv("QUANT_OUTPUT_CONTEXT", raising=False)
    profile, database, split_start, split_end = _us_split_market_db
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(database)}}))
    slot_config = SlotConfig(
        1, "stage7_us_split", ProviderConfig("pmc", {"calendar_id": "XNYS", "start": split_start, "end": split_end}),
        ProviderConfig("duckdb_table", {
            "table": "us_daily_factor_inputs", "frequency": "1d", "timestamp_anchor": "bar_start",
            "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "stage7",
            "column_mapping": {"timestamp_utc": "timestamp", **{name: name for name in (
                "instrument_id", "open", "high", "low", "close", "volume",
            )}},
        }),
        ProviderConfig("static", {"instruments": {
            symbol: {"asset_class": "equity", "currency": "USD"} for symbol in SYMBOLS
        }}),
        ProviderConfig("none"), ProviderConfig("open"),
        ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
        market_domain="us_equity",
    )

    store = MarketFactorValueStore(tmp_path / "factors")
    with open_research_slot(profile.db_id, slot_config, tmp_path) as (slot, _):
        assert slot.adjustment_policy == "dynamic_pit"
        factor = TurnoverFactor(
            None, "turnover", split_start, split_end, stock_pool=SYMBOLS, slot=slot,
            data_frequency="1d", cache_dir=None, use_duckdb_cache=False,
        )
        values = factor.get_factor_values(force_recalculate=True)
        aapl_turn = values["AAPL.XNAS"].to_numpy()
        np.testing.assert_allclose(aapl_turn, [10000.0, 10100.0, 10200.0], rtol=0, atol=1e-12)
        receipt = factor.save_bar_factor_values(store)
        committed = store.read_factor_values(factor_identity_hash=receipt.factor_identity_hash)
        eval_result = evaluate_slot(
            slot, committed, frequency="1d", start_date=split_start, end_date=split_end,
            instruments=SYMBOLS, horizons=[1], analysis_mode="cross_sectional", n_quantiles=3,
        )

    identity = json.loads(store.list_identities(factor_identity_hash=receipt.factor_identity_hash).iloc[0].identity_payload_json)
    assert identity["adjustment_policy"] == "dynamic_pit"
    labels = eval_result.per_bar_labels
    aapl_valid = labels.loc[labels.instrument_id.eq("AAPL.XNAS") & labels.status.eq("valid")].sort_values("signal_timestamp")
    np.testing.assert_allclose(aapl_valid["entry_return_price"].to_numpy(), [100.0, 101.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(aapl_valid["exit_return_price"].to_numpy(), [101.0, 102.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        aapl_valid["return_pct"].to_numpy(),
        [101.0 / 100.0 - 1.0, 102.0 / 101.0 - 1.0], rtol=0, atol=1e-12,
    )


@pytest.fixture(scope="module")
def _us_non_i7_split_market_dbs(tmp_path_factory):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db

    root = tmp_path_factory.mktemp("us_non_i7_e2e")
    profile = load_market_db_profile_yaml(ROOT / "config/market_databases/us_equity.yaml")
    start_d, end_d = "2026-03-02", "2026-03-06"
    cal = SessionCalendar("XNYS", start_d, end_d)
    sched = BarSchedule(cal, Frequency.parse("1d"), bucket_strategy="session")
    sessions = [s.strftime("%Y-%m-%d") for s in cal.sessions()]

    def _build(db_name: str, factor_scales: dict[str, float]):
        db_path = root / db_name
        init_market_db(db_path, profile)
        rows = []
        for idx, day in enumerate(sessions):
            ts = sched.for_session(day).start_utc.item()
            for sym_idx, sym in enumerate(SYMBOLS):
                base_f = (3.0 if idx >= 4 else 2.0 if idx >= 2 else 1.0) if sym == "AAPL.XNAS" else (
                    2.0 if (sym == "MSFT.XNAS" and idx >= 3) else 1.0
                )
                f = base_f * factor_scales[sym]
                adj_close = 100.0 + (sym_idx + 1) * (idx * 2.0 + 0.5 * (idx % 2))
                close = adj_close / base_f
                vol = 100.0 * base_f * (1.0 + 0.05 * idx)
                rows.append({
                    "timestamp_utc": ts, "instrument_id": sym, "frequency": "1d",
                    "open": close - 0.25 / base_f, "high": close + 1.0 / base_f, "low": close - 1.0 / base_f,
                    "close": close, "volume": vol, "factor": f, "source": "synthetic", "data_version": "stage7",
                })
        meta = pd.DataFrame([
            {"instrument_id": sym, "exchange": sym.split(".")[1], "asset_class": "equity",
             "calendar_id": "XNYS", "rth_reference_calendar": "XNYS", "timezone": "America/New_York",
             "price_adjustment": "split_dividend_factor"}
            for sym in SYMBOLS
        ])
        with duckdb.connect(str(db_path)) as conn:
            import_market_bars(conn, pd.DataFrame(rows), meta)
            conn.execute("""
                CREATE VIEW us_daily_factor_inputs AS
                SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1d
            """)
        slot_cfg = SlotConfig(
            1, f"stage7_{db_name}", ProviderConfig("pmc", {"calendar_id": "XNYS", "start": start_d, "end": end_d}),
            ProviderConfig("duckdb_table", {
                "table": "us_daily_factor_inputs", "frequency": "1d", "timestamp_anchor": "bar_start",
                "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "stage7",
                "column_mapping": {"timestamp_utc": "timestamp", **{name: name for name in (
                    "instrument_id", "open", "high", "low", "close", "volume",
                )}},
            }),
            ProviderConfig("static", {"instruments": {
                sym: {"asset_class": "equity", "currency": "USD"} for sym in SYMBOLS
            }}),
            ProviderConfig("none"), ProviderConfig("open"),
            ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
            market_domain="us_equity",
        )
        return db_path, slot_cfg, pd.DataFrame(rows)

    base_db, base_cfg, raw_rows = _build("base.duckdb", {sym: 1.0 for sym in SYMBOLS})
    scaled_db, scaled_cfg, _ = _build("scaled.duckdb", {"AAPL.XNAS": 0.17, "MSFT.XNAS": 6.3, "JPM.XNYS": 2.4})
    return profile, start_d, end_d, sched, sessions, base_db, base_cfg, scaled_db, scaled_cfg, raw_rows


def test_stage7_us_equity_non_i7_backward_pit_oracle_and_scale_invariance(
    _us_non_i7_split_market_dbs, tmp_path, monkeypatch,
):
    """E2E (I1/I7): non-I7 factor on US MarketDB declarative slot matches per-day f_T oracle under random c_i."""
    from backtest_and_analysis.time_series.evaluator import evaluate_slot
    from utils.price_adjustment import PRICE_SCALE_ATTR, PriceScale

    monkeypatch.delenv("QUANT_OUTPUT_CONTEXT", raising=False)
    profile, start_d, end_d, sched, sessions, base_db, base_cfg, scaled_db, scaled_cfg, raw_rows = (
        _us_non_i7_split_market_dbs
    )
    window_start = sched.for_session(sessions[0]).start_utc.item()
    window_end = sched.for_session(sessions[-1]).end_utc.item()

    class _Ma3Diff(TurnoverFactor):
        def calculate_factor(self, data):
            ma3 = data.groupby("instrument_id", sort=False)["close"].transform(
                lambda s: s.rolling(3, min_periods=3).mean()
            )
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=ma3 - data["close"])

    store = MarketFactorValueStore(tmp_path / "factors_non_i7")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(base_db)}}))
    with open_research_slot(profile.db_id, base_cfg, tmp_path) as (slot, _):
        assert slot.adjustment_policy == "dynamic_pit"
        assert slot.bar_feed.supports_historical_revision is True
        assert slot.bar_feed.supports_prefix_pit_slice is False
        factor = _Ma3Diff(
            None, "ma3_diff", start_d, end_d, stock_pool=SYMBOLS, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional", cache_dir=None, use_duckdb_cache=False,
        )
        base_vals = factor.get_factor_values(force_recalculate=True)[SYMBOLS]
        # Independent per-day f_T-anchored reference oracle from raw_rows.
        oracle = {}
        for day in sessions:
            day_oracle = {}
            for sym in SYMBOLS:
                hist = raw_rows.loc[(raw_rows["instrument_id"] == sym) & (raw_rows["timestamp_utc"] <= sched.for_session(day).start_utc.item())]
                f_t = float(hist["factor"].iloc[-1])
                scaled_hist = (hist["close"] * hist["factor"] / f_t).to_numpy(dtype=float)
                day_oracle[sym] = float(np.mean(scaled_hist[-3:]) - scaled_hist[-1]) if len(scaled_hist) >= 3 else np.nan
            oracle[pd.Timestamp(day)] = day_oracle
        oracle_df = pd.DataFrame.from_dict(oracle, orient="index")[SYMBOLS]
        np.testing.assert_allclose(base_vals.to_numpy(), oracle_df.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)

        sig_full = slot.bar_feed.read_signal_bars(
            SYMBOLS, Frequency.parse("1d"), start_utc=window_start, end_utc=window_end, as_of_utc=window_end,
        )
        assert sig_full.attrs[PRICE_SCALE_ATTR] is PriceScale.BACKWARD_PIT
        assert sig_full.attrs["pit_as_of"] == window_end

        # Execution bars stay unadjusted while evaluate_slot computes split-adjusted forward returns.
        exe_bars = slot.bar_feed.read_execution_bars(
            SYMBOLS, Frequency.parse("1d"), start_utc=window_start, end_utc=window_end,
        )
        raw_aapl = raw_rows.loc[raw_rows["instrument_id"] == "AAPL.XNAS", "close"].to_numpy()
        np.testing.assert_allclose(exe_bars.loc[exe_bars["instrument_id"] == "AAPL.XNAS", "close"], raw_aapl, rtol=0, atol=1e-12)
        receipt = factor.save_bar_factor_values(store)
        committed = store.read_factor_values(factor_identity_hash=receipt.factor_identity_hash)
        eval_res = evaluate_slot(
            slot, committed, frequency="1d", start_date=start_d, end_date=end_d,
            instruments=SYMBOLS, horizons=[1], analysis_mode="cross_sectional", n_quantiles=3,
        )
        assert not eval_res.per_bar_labels.empty

    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(scaled_db)}}))
    with open_research_slot(profile.db_id, scaled_cfg, tmp_path) as (scaled_slot, _):
        scaled_factor = _Ma3Diff(
            None, "ma3_diff", start_d, end_d, stock_pool=SYMBOLS, slot=scaled_slot,
            data_frequency="1d", analysis_mode="cross_sectional", cache_dir=None, use_duckdb_cache=False,
        )
        scaled_vals = scaled_factor.get_factor_values(force_recalculate=True)[SYMBOLS]
        np.testing.assert_allclose(scaled_vals.to_numpy(), base_vals.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)
