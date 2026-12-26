"""Real failure semantics tests for FactorSynthesizer.run_synthesis."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from calendar_test_support import seed_calendar
from market_db_samples import declare_market_db
from run_factor_synthesis import FactorSynthesizer
from slots.jq_ashare_local import build_jq_ashare_local
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash


@pytest.fixture(autouse=True)
def _isolate_synthesis_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep standalone execution_directory() outputs out of the shared repository root."""
    monkeypatch.setenv("ALPHAKILN_ROOT", str(tmp_path))
    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(tmp_path / "outputs"))


def _seed_synthesis_config(tmp_path: Path, *, factor_names: list[str], synthesis_methods: dict, performance_evaluation: dict, seed_factor: bool = False) -> Path:
    seed_start, start, end, cal_end, stocks = "2025-12-15", "2026-01-05", "2026-01-23", "2026-02-13", ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    db_path, store = tmp_path / "market.duckdb", MarketFactorValueStore(tmp_path / "store")
    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity"); seed_calendar(conn, seed_start, cal_end)
        slot = build_jq_ashare_local(conn, start=seed_start, end=cal_end)
        px = pd.MultiIndex.from_product([slot.calendar.sessions(seed_start, cal_end), stocks], names=["date", "stock_code"]).to_frame(index=False)
        px["close"] = 10.0 + np.arange(len(px), dtype=float) * 0.05
        px["open"] = px["high"] = px["low"] = px["close"]; px["volume"], px["factor"] = 1000.0, 1.0
        for sql in ("CREATE TABLE price_data_daily AS SELECT date::DATE AS date, stock_code, open, high, low, close, volume, factor FROM px",
                    "CREATE TABLE factor_values (date DATE, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE)",
                    "CREATE TABLE factor_data AS SELECT date::DATE AS date, stock_code, 20.0 AS natural_log_of_market_cap FROM px"): conn.execute(sql)
    if seed_factor:
        rows = slot.calendar.bar_grid("1d", seed_start, end).merge(pd.DataFrame({"instrument_id": stocks}), how="cross")
        ident, payload = compute_factor_identity_hash(
            factor_id="f_a", factor_class="tests.FailFactor", source_sha256="a"*64, params={}, frequency="1d", session_view="ETH",
            analysis_mode="cross_sectional", bucket_strategy="session", calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id,
            slot_config_hash="b"*64, adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"fixture": "v1"}, slot_market_db_identity(slot)), code_version="synthetic")
        batch = rows.assign(factor_id="f_a", factor_identity_hash=ident, frequency="1d", session_view="ETH", factor_value=np.sin(np.arange(len(rows), dtype=float))+1.0,
                            source_build_id="fixture", calendar_hash=slot.calendar.calendar_hash, code_version="synthetic", created_at=pd.Timestamp("2026-02-01", tz="UTC"), batch_id="fixture")
        store.append_factor_values(batch, identity_record=build_identity_record(factor_identity_hash=ident, payload=payload, code_version_source="test"), calendar=slot.calendar)
    cfg = {"database": {"factor_db": {"duckdb_path": str(db_path), "factor_values_table": "factor_values"},
                        "price_db": {"duckdb_path": str(db_path), "price_table": "price_data_daily", "factor_data_table": "factor_data"},
                        "local_db": {"duckdb_path": str(tmp_path / "local.duckdb"), "results_table": "factor_analysis_results"}, "price_table": "price_data_daily"},
           "factor_values_store": str(store.root), "analysis_period": {"start_date": start, "end_date": end},
           "rolling_window": {"train_window_days": 5, "predict_window_days": 5, "step_size_days": 5}, "factor_groups": {"all": {"factors": factor_names}},
           "synthesis_methods": synthesis_methods, "performance_evaluation": performance_evaluation, "cache_settings": {"use_parquet_cache": False},
           "logging": {"level": "INFO"}, "output_settings": {"composite_factor_prefix": "FAILTEST", "weights_output_dir": str(tmp_path / "weights")}}
    cfg_path = tmp_path / "config.json"; cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return cfg_path


def test_run_synthesis_raises_when_every_method_fails(tmp_path: Path) -> None:
    cfg_path = _seed_synthesis_config(tmp_path, factor_names=["missing_factor"], synthesis_methods={"demo": {"method": "lasso", "factor_group": "all"}},
                                      performance_evaluation={"top_k_strategy": {"enabled": False}})
    synthesizer, execution = FactorSynthesizer(str(cfg_path)), {}
    try:
        with pytest.raises(RuntimeError, match="no factor data for demo"): synthesizer.run_synthesis(execution=execution)
    finally:
        for attr in ("price_conn", "factor_conn", "local_conn"): synthesizer._close_conn_attr(attr)
    assert execution["failed"] == 1 and execution["errors"][0]["item"] == "demo"


@pytest.mark.parametrize("top_k_cfg,match", [
    ({"enabled": True}, r"backtest_metrics_missing:.*top_k_5.*missing/non-finite metrics"),
    ({"enabled": True, "top_pct": []}, r"backtest_metrics_missing: no backtest candidates configured"),
])
def test_run_synthesis_fails_when_enabled_backtest_produces_no_metrics(tmp_path: Path, monkeypatch, top_k_cfg: dict, match: str) -> None:
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
    if "top_pct" not in top_k_cfg: monkeypatch.setattr(VectorBTBacktestRunner, "run_backtest", lambda *a, **kw: {})
    cfg_path = _seed_synthesis_config(tmp_path, factor_names=["f_a"], seed_factor=True,
                                      synthesis_methods={"demo": {"method": "weighted_sum", "factor_group": "all", "weights": {"f_a": 1.0}}},
                                      performance_evaluation={"skip_alphalens_analysis": True, "top_k_strategy": top_k_cfg})
    synthesizer, execution = FactorSynthesizer(str(cfg_path)), {}
    try:
        with pytest.raises(RuntimeError, match=match): synthesizer.run_synthesis(execution=execution)
    finally:
        for attr in ("price_conn", "factor_conn", "local_conn"): synthesizer._close_conn_attr(attr)
    assert execution["failed"] == 1 and execution.get("completed", 0) == 0
