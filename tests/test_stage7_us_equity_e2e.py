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
from backtest_and_analysis.bar_evaluation import query_bar_evaluation_detail
from utils.market_db import load_market_db_profile_yaml
from utils.market_db.identity import market_db_identity
from slots.research import open_research_slot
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
    template = ROOT / "config/markets/us_equity/database.yaml"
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
    profile = load_market_db_profile_yaml(ROOT / "config/markets/us_equity/database.yaml")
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
    profile = load_market_db_profile_yaml(ROOT / "config/markets/us_equity/database.yaml")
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


@pytest.fixture(scope="module", params=["us_equity", "ashare"])
def _c2_market_spec(request, tmp_path_factory):
    import shutil
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from slots import build_slot_from_config
    from utils.market_db import init_market_db

    market = request.param
    base_dir = tmp_path_factory.mktemp(f"c2_{market}")
    if market == "us_equity":
        us_profile = load_market_db_profile_yaml(ROOT / "config/markets/us_equity/database.yaml")
        us_syms = ["AAPL.XNAS", "NVDA.XNAS"]
        us_cal = SessionCalendar("XNYS", "2026-03-02", "2026-03-05")
        us_sessions = [s.strftime("%Y-%m-%d") for s in us_cal.sessions()]
        us_sched = BarSchedule(us_cal, Frequency.parse("1d"), bucket_strategy="session")
        us_meta = pd.DataFrame([
            {
                "instrument_id": sym,
                "exchange": "XNAS",
                "asset_class": "equity",
                "calendar_id": "XNYS",
                "rth_reference_calendar": "XNYS",
                "timezone": "America/New_York",
                "price_adjustment": "split_dividend_factor",
            }
            for sym in us_syms
        ])
        us_template = base_dir / "us_template.duckdb"
        init_market_db(us_template, us_profile)

        def _build_us_slot(
            tag: str, *, scale_k: float = 1.0, tamper_after_idx: int | None = None, trunc_idx: int | None = None,
        ):
            sessions = us_sessions[: trunc_idx + 1] if trunc_idx is not None else us_sessions
            rows = []
            for idx, session_day in enumerate(sessions):
                ts_utc = us_sched.for_session(session_day).start_utc.item()
                for sym_idx, sym in enumerate(us_syms):
                    split_factor = 1.0 if idx < 2 else (2.5 if sym_idx == 0 else 1.5)
                    base_adj_px = 100.0 + idx * (sym_idx + 1.5)
                    is_future_tamper = tamper_after_idx is not None and idx > tamper_after_idx
                    raw_px = 1e6 if is_future_tamper else base_adj_px / split_factor
                    eff_factor = split_factor * (9.5 if is_future_tamper else 1.0)
                    rows.append({
                        "timestamp_utc": ts_utc,
                        "instrument_id": sym,
                        "frequency": "1d",
                        "open": raw_px * scale_k,
                        "high": raw_px * 1.01 * scale_k,
                        "low": raw_px * 0.99 * scale_k,
                        "close": raw_px * scale_k,
                        "volume": (100.0 + idx * 4.0) * split_factor / scale_k,
                        "factor": eff_factor,
                        "source": "syn",
                        "data_version": "c2",
                    })
            db_path = base_dir / f"us_{tag}.duckdb"
            shutil.copy2(us_template, db_path)
            with duckdb.connect(str(db_path)) as conn:
                import_market_bars(conn, pd.DataFrame(rows), us_meta)
                conn.execute(
                    "CREATE VIEW c2_bars AS "
                    "SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1d"
                )
            slot = build_slot_from_config(
                SlotConfig(
                    1,
                    "c2_us",
                    ProviderConfig("pmc", {"calendar_id": "XNYS", "start": sessions[0], "end": sessions[-1]}),
                    ProviderConfig(
                        "duckdb_table",
                        {
                            "path": str(db_path),
                            "table": "c2_bars",
                            "frequency": "1d",
                            "timestamp_anchor": "bar_start",
                            "source_timezone": "America/New_York",
                            "volume_mode": "interval",
                            "data_version": "c2",
                            "column_mapping": {
                                "timestamp_utc": "timestamp",
                                **{col: col for col in ("instrument_id", "open", "high", "low", "close", "volume")},
                            },
                        },
                    ),
                    ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in us_syms}}),
                    ProviderConfig("none"),
                    ProviderConfig("open"),
                    ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
                    market_domain="us_equity",
                ),
                base_dir=base_dir,
            )
            return slot, sessions

        us_cut_idx = 1
        return {
            "market": market,
            "syms": us_syms,
            "cut_idx": us_cut_idx,
            "base": _build_us_slot("base"),
            "trunc": _build_us_slot("trunc", trunc_idx=us_cut_idx),
            "tamper": _build_us_slot("tamper", tamper_after_idx=us_cut_idx),
            "scaled_up": _build_us_slot("scaled_up", scale_k=3.7),
        }

    cn_profile = load_market_db_profile_yaml(ROOT / "config/markets/cn_equity/database.yaml")
    cn_syms = ["000001.XSHE", "000002.XSHE"]
    cn_days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    cn_template = base_dir / "cn_template.duckdb"
    init_market_db(cn_template, cn_profile)

    def _build_cn_db(
        tag: str, *, scale_k: float = 1.0, tamper_after_idx: int | None = None, trunc_idx: int | None = None,
    ):
        used_days = cn_days[: trunc_idx + 1] if trunc_idx is not None else cn_days
        rows = []
        for sym_idx, sym in enumerate(cn_syms):
            for idx, day in enumerate(used_days):
                split_factor = 2.5 if (idx >= 1 and sym_idx == 0) else 1.0
                is_future_tamper = tamper_after_idx is not None and idx > tamper_after_idx
                eff_factor = 9.5 if is_future_tamper else split_factor
                for bar_idx, hhmm in enumerate(("09:35:00", "15:00:00")):
                    adj_px = 100.0 + idx * (sym_idx + 1.5) + bar_idx
                    open_div = 1e6 if is_future_tamper else 1.0
                    raw_close = 1e6 if is_future_tamper else (adj_px / split_factor)
                    vol = (100.0 + idx * 4.0) * split_factor / scale_k
                    rows.append({
                        "stock_code": sym,
                        "date": pd.Timestamp(f"{day} {hhmm}"),
                        "open": (adj_px / open_div) * scale_k,
                        "high": (adj_px / open_div) * scale_k,
                        "low": (adj_px / open_div) * scale_k,
                        "close": raw_close * scale_k,
                        "volume": vol,
                        "money": adj_px * (100.0 + idx * 4.0),
                        "factor": eff_factor,
                        "paused": 0,
                    })
        db_path = base_dir / f"cn_{tag}.duckdb"
        shutil.copy2(cn_template, db_path)
        with duckdb.connect(str(db_path)) as conn:
            conn.from_df(pd.DataFrame(rows)).create("price_data_5m")
        return db_path, used_days

    cn_cut_idx = 1
    return {
        "market": market,
        "syms": cn_syms,
        "cut_idx": cn_cut_idx,
        "base": _build_cn_db("base"),
        "trunc": _build_cn_db("trunc", trunc_idx=cn_cut_idx),
        "tamper": _build_cn_db("tamper", tamper_after_idx=cn_cut_idx),
        "scaled_up": _build_cn_db("scaled_up", scale_k=3.7),
    }


def _make_c2_factor(spec: dict, variant: str, tag: str):
    from utils.factor_base import FactorBase

    class _DimlessRatioBar(FactorBase):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"])
            ma3 = ordered.groupby("instrument_id", sort=False)["close"].transform(
                lambda series: series.rolling(3, min_periods=2).mean()
            )
            turnover_term = 0.01 * (ordered["close"] * ordered["volume"] / 1e4)
            value = (ordered["close"] / ma3) - 1.0 + turnover_term
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=value.reindex(data.index))

    market = spec["market"]
    syms = spec["syms"]
    if market == "us_equity":
        slot, sessions = spec[variant]
        factor = _DimlessRatioBar(
            None, f"c2_us_{tag}", sessions[0], sessions[-1],
            stock_pool=syms, slot=slot, data_frequency="1d",
            analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
            cache_dir=None, use_duckdb_cache=False,
        )
        return factor, len(sessions)

    db_path, sessions = spec[variant]
    factor = _DimlessRatioBar(
        None, f"c2_cn_{tag}", sessions[0], sessions[-1],
        stock_pool=syms, duckdb_path=str(db_path),
        data_frequency="5m", analysis_mode="cross_sectional", pit_enabled=True,
        cache_dir=None, use_duckdb_cache=False,
    )
    sparse = spec.get("sparse_clock_trunc" if variant == "trunc" else "sparse_clock")
    if sparse is None:
        clk = factor._slot_clock()
        sparse = clk.loc[
            clk["timestamp_utc"].dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M").isin(["09:30", "14:55"])
        ].reset_index(drop=True)
        spec["sparse_clock_trunc" if variant == "trunc" else "sparse_clock"] = sparse
    factor._slot_clock = lambda s=sparse: s
    return factor, int(sparse["timestamp_utc"].nunique())


def test_cross_market_raw_plus_dynamic_pit_parity_and_perf_c2(
    _c2_market_spec, monkeypatch,
) -> None:
    """C2: single-read raw_plus_dynamic_pit 0-drift parity & relative latency vs per_cutoff_query."""
    import time
    from dataclasses import replace

    from utils.factor_core import slot_replay
    from utils.slots import ReplayPrefetchMode

    class _PerCutoffFeedWrapper:
        has_historical_revision = True
        read_raw_signal_bars = None

        def __init__(self, feed, counter: list[int]) -> None:
            self._feed = feed
            self._counter = counter

        def __getattr__(self, name: str):
            return getattr(self._feed, name)

        def read_execution_bars(self, *args, **kwargs):
            return self._feed.read_execution_bars(*args, **kwargs)

        def read_signal_bars(self, *args, **kwargs):
            self._counter[0] += 1
            return self._feed.read_signal_bars(*args, **kwargs)

    spec = _c2_market_spec
    market = spec["market"]
    syms = spec["syms"]
    fast_f, n_cutoffs = _make_c2_factor(spec, "base", "base")
    ref_f, _ = _make_c2_factor(spec, "base", "ref")

    try:
        fast_calls = [0]
        read_name = "read_raw_signal_bars" if market == "us_equity" else "read_signal_bars"
        orig_read = getattr(fast_f.slot.bar_feed, read_name)

        def _counting_read(*args, **kwargs):
            fast_calls[0] += 1
            return orig_read(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(fast_f.slot.bar_feed, read_name, _counting_read)
            assert slot_replay.resolve_replay_prefetch_mode(fast_f, has_revision=True) is ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT

            t0 = time.perf_counter()
            fast_df = fast_f.get_factor_values(force_recalculate=True)[syms]
            fast_sec = time.perf_counter() - t0
            assert fast_calls == [1]

        ref_calls = [0]
        ref_f.slot = replace(ref_f.slot, bar_feed=_PerCutoffFeedWrapper(ref_f.slot.bar_feed, ref_calls))
        t1 = time.perf_counter()
        ref_df = ref_f.get_factor_values(force_recalculate=True)[syms]
        ref_sec = time.perf_counter() - t1
        assert ref_calls == [n_cutoffs]
        assert fast_calls[0] < ref_calls[0]
        pd.testing.assert_frame_equal(fast_df, ref_df, check_exact=False, rtol=0.0, atol=1e-12)
        assert fast_sec <= max(ref_sec * 1.5, 0.25)
    finally:
        fast_f.close()
        ref_f.close()


def test_cross_market_raw_plus_dynamic_pit_i1_prefix_c2(_c2_market_spec) -> None:
    """C2 (I1): prefix truncation, future tamper, per-cutoff input values & attrs isolation."""
    spec = _c2_market_spec
    syms = spec["syms"]
    outputs: dict[str, pd.DataFrame] = {}
    observed: dict[str, list] = {}

    for variant in ("base", "trunc", "tamper"):
        factor, _ = _make_c2_factor(spec, variant, f"{variant}_i1")
        orig_calc = factor.calculate_factor
        snapshots: list = []
        cutoffs = sorted(factor._slot_clock()["signal_available_at"].unique())

        def _capture_calc(data: pd.DataFrame, *, _orig=orig_calc, _snaps=snapshots) -> pd.DataFrame:
            attrs = data.attrs
            assert attrs["raw_coverage_end_utc"] <= attrs["pit_as_of"]
            assert all(bounds[1] <= attrs["pit_as_of"] for bounds in attrs["raw_coverage_by_instrument"].values())
            _snaps.append((
                data[["timestamp_utc", "instrument_id", "close", "volume"]].copy(),
                attrs["pit_as_of"],
                attrs["raw_coverage_end_utc"],
                attrs["raw_coverage_by_instrument"],
            ))
            return _orig(data)

        factor.calculate_factor = _capture_calc
        try:
            outputs[variant] = factor.get_factor_values(force_recalculate=True)[syms]
            assert [item[1] for item in snapshots] == cutoffs
            observed[variant] = snapshots
        finally:
            factor.close()

    base_df, trunc_df, tamper_df = outputs["base"], outputs["trunc"], outputs["tamper"]
    pd.testing.assert_frame_equal(trunc_df, base_df.loc[trunc_df.index], check_exact=False, rtol=0.0, atol=1e-12)
    pd.testing.assert_frame_equal(
        tamper_df.loc[trunc_df.index], base_df.loc[trunc_df.index], check_exact=False, rtol=0.0, atol=1e-12,
    )
    assert not tamper_df.drop(index=trunc_df.index).equals(base_df.drop(index=trunc_df.index))

    n_prefix = len(observed["trunc"])
    assert n_prefix > 0
    for b_snap, t_snap, m_snap in zip(*(observed[v][:n_prefix] for v in ("base", "trunc", "tamper"))):
        for other in (t_snap, m_snap):
            pd.testing.assert_frame_equal(b_snap[0], other[0], rtol=0.0, atol=1e-12)
            assert b_snap[1:] == other[1:]


def test_cross_market_raw_plus_dynamic_pit_i7_scale_c2(_c2_market_spec) -> None:
    """C2 (I7): price*k and volume/k adjustment scale invariance under raw_plus_dynamic_pit."""
    spec = _c2_market_spec
    syms = spec["syms"]
    base_f, _ = _make_c2_factor(spec, "base", "base_i7")
    scaled_f, _ = _make_c2_factor(spec, "scaled_up", "scaled_up")

    try:
        base_df = base_f.get_factor_values(force_recalculate=True)[syms]
        scaled_df = scaled_f.get_factor_values(force_recalculate=True)[syms]
        pd.testing.assert_frame_equal(scaled_df, base_df, check_exact=False, rtol=0.0, atol=1e-12)
    finally:
        base_f.close()
        scaled_f.close()
