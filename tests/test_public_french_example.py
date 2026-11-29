"""Offline deterministic tests for the Kenneth French industry momentum example."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import socket
import struct
import sys
from types import SimpleNamespace
import zlib

import duckdb
import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.evaluation.cross_section import bartlett_hac, evaluate_cross_section
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from data_pipeline.extractors.public_markets.common import canonical, daily_opens, instrument
from examples import french_industry_momentum as fim
from tools.agent_harness.cli import main as harness_main
from utils.slots.schema import load_slot_config

ROOT = Path(__file__).resolve().parents[1]
INSTRUMENTS = ("AGRIC_VW.KFDL", "FOOD_VW.KFDL", "SODA_VW.KFDL", "BEER_VW.KFDL", "SMOKE_VW.KFDL", "TOYS_VW.KFDL")


@pytest.fixture(scope="module")
def offline_french_workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp("french_offline")
    db, out = work / "market.duckdb", work / "harness"
    assert harness_main(["market-db", "init", "--profile", str(ROOT / "config/market_databases/kf_us_portfolios_v1.yaml"),
                         "--db", str(db), "--output-root", str(out), "--run-id", "init"]) == 0
    start, end = "2025-01-02", "2025-03-05"
    opens, rng, frames, meta = daily_opens("XNYS", start, end), np.random.default_rng(17), [], []
    for idx, symbol in enumerate(INSTRUMENTS):
        close = np.cumprod(1.0 + 0.0004 * (idx - 2.5) + rng.normal(0.0, 0.012, size=len(opens))) * (100.0 + 5.0 * idx)
        raw = pd.DataFrame({"timestamp_utc": opens.to_numpy(), "open": close, "high": close, "low": close, "close": close, "volume": 0.0})
        frames.append(canonical(raw, symbol, "1d", "kenneth_french", "offline-fixture-v1"))
        meta.append(instrument(symbol, "portfolio", "America/New_York", "XNYS"))
    bars_csv, meta_json = work / "bars.csv", work / "meta.json"
    pd.concat(frames, ignore_index=True).to_csv(bars_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    meta_json.write_text(json.dumps(meta), encoding="utf-8")
    assert harness_main(["import-bars", "--db", str(db), "--bars", str(bars_csv), "--metadata", str(meta_json),
                         "--output-root", str(out), "--run-id", "import"]) == 0
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE OR REPLACE VIEW public_bars_1d AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume FROM market_bars_1d WHERE is_complete")
    slot_cfg = load_slot_config(ROOT / "config/market_slots/kf_us_portfolios_v1/kf_us_portfolios_v1_1d.yaml").as_dict()
    slot_cfg["calendar"]["options"].update(start=start, end=end)
    slot_cfg["bar_feed"]["options"]["data_version"] = "offline-fixture-v1"
    slot_cfg["universe"]["options"]["instruments"] = {s: {"asset_class": "portfolio", "currency": "USD"} for s in INSTRUMENTS}
    slot_dir = work / "slots"
    slot_dir.mkdir()
    (slot_dir / "kf_us_portfolios_v1_1d.json").write_text(json.dumps(slot_cfg, indent=2), encoding="utf-8")
    return work


def test_french_momentum_i1_prefix_invariance_and_truncation() -> None:
    dates, rng = pd.bdate_range("2025-01-02", periods=30), np.random.default_rng(7)
    rows = [{"date": dt, "code": code, "close": np.nan if (code == INSTRUMENTS[0] and i == 8) else float(val)}
            for code in INSTRUMENTS
            for i, (dt, val) in enumerate(zip(dates, 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=len(dates))))))]
    full_df = pd.DataFrame(rows)
    factor = fim.FrenchIndustryMomentum(None, "french_mom_test", "2025-01-02", dates[-1].strftime("%Y-%m-%d"), lookback=5, skip=1, stock_pool=list(INSTRUMENTS))
    full_out = factor.calculate_factor(full_df)
    for cutoff in (dates[12], dates[20]):
        pd.testing.assert_frame_equal(full_out.loc[:cutoff], factor.calculate_factor(full_df[full_df["date"] <= cutoff].copy()), check_exact=False, atol=1e-12, rtol=0)
        mutated_df = full_df.copy()
        mutated_df.loc[mutated_df["date"] > cutoff, "close"] *= 1e6
        pd.testing.assert_frame_equal(full_out.loc[:cutoff], factor.calculate_factor(mutated_df).loc[:cutoff], check_exact=False, atol=1e-12, rtol=0)


def test_french_rejected_causal_gate_stops_before_factor_or_plot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    marker, plot_path = tmp_path / "f", tmp_path / "should_not_exist.png"
    marker.touch()
    cfg = SimpleNamespace(calendar=SimpleNamespace(options={"start": "2020-01-01"}), universe=SimpleNamespace(options={"instruments": [f"I{i}_VW.KFDL" for i in range(5)]}))
    fake = SimpleNamespace(get_factor_values=lambda: (_ for _ in ()).throw(AssertionError("factor computed after rejected gate")))
    monkeypatch.setattr(fim, "load_slot_config", lambda _p: cfg)
    monkeypatch.setattr(fim, "_narrow_slot_calendar", lambda c, _s, _e: c)
    monkeypatch.setattr(fim, "open_research_slot", lambda *_a, **_kw: nullcontext((None, None)))
    monkeypatch.setattr(fim, "FrenchIndustryMomentum", lambda *_a, **_kw: fake)
    monkeypatch.setattr(fim, "verify_factor_causality", lambda *_a, **_kw: SimpleNamespace(ok=False, status="failed_rejected"))
    assert fim.main(["--db", str(marker), "--slot", str(marker), "--lookback", "2", "--skip", "1", "--plot-out", str(plot_path)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["causal_gate"]["status"] == "failed_rejected" and not plot_path.exists()


def test_horizon_summary_preserves_degenerate_hac_null_and_strict_json() -> None:
    hac = asdict(bartlett_hac([0.2] * 30))
    item = fim._horizon_summary({"horizon_bars": 1, "ic": {"mean": 0.2, "n_valid": 30}, "hac": hac})
    assert hac["reason"] == "degenerate_hac_variance" and item["adaptive_hac"]["reason"] == "degenerate_hac_variance"
    assert item["adaptive_hac"]["t_stat"] is None and item["adaptive_hac"]["p_value"] is None and item["adaptive_hac"]["ci_lower"] is None
    assert item["interval_usability"]["calibration_status"] == "uncalibrated"
    dumped = json.dumps(item, allow_nan=False)
    assert '"t_stat": null' in dumped and '"p_value": null' in dumped


def test_quantile_curves_matches_engine_and_handles_ties_and_missing_labels() -> None:
    ts = pd.Timestamp("2025-01-03T14:30Z")
    tied = pd.DataFrame({"signal_timestamp": [ts] * 5, "horizon_bars": [1] * 5, "status": ["valid"] * 5,
                         "factor_value": [1.0] * 5, "return_pct": [0.01, 0.02, 0.03, 0.04, 0.05]})
    assert fim._quantile_curves(SimpleNamespace(per_bar_labels=tied)).empty

    times = pd.DatetimeIndex([ts, pd.Timestamp("2025-01-06T14:30Z"), pd.Timestamp("2025-01-07T14:30Z")])
    assets = pd.Index([f"I{i}" for i in range(5)])
    factors = np.array([[1., 2., 3., 4., 5.], [5., 4., 3., 2., 1.], [1., 2., 3., 4., 5.]])
    returns = np.array([[0.01, 0.02, 0.03, 0.04, 0.05], [0.05, 0.04, 0.03, 0.02, 0.01], [0.02, 0.04, 0.01, 0.03, 0.05]])
    valid = np.array([[True, True, True, True, False], [True, True, True, True, True], [True, True, False, False, False]])
    rows = [{"signal_timestamp": t, "instrument_id": asset, "horizon_bars": 1, "factor_value": factors[r, c],
             "return_pct": returns[r, c] if valid[r, c] else np.nan, "status": "valid" if valid[r, c] else "excluded"}
            for r, t in enumerate(times) for c, asset in enumerate(assets)]
    curves = fim._quantile_curves(SimpleNamespace(per_bar_labels=pd.DataFrame(rows)))
    assert len(curves) == 2 and np.isnan(curves.iloc[0, 4]) and curves.iloc[0, 0] == pytest.approx(0.01)
    panel = EvaluationPanel(times, assets, factors, {1: np.where(valid, returns, np.nan)}, {1: valid},
                            pd.MultiIndex.from_product([times, assets]), pd.Index(["factor", 1]))
    ref = evaluate_cross_section(panel, frequency="bar", hac_lag=0, n_quantiles=5, min_samples=3,
                                 signal_valid=np.isfinite(factors), signal_diagnostics=False, return_diagnostics=True).horizons[1]
    np.testing.assert_allclose(curves.to_numpy(), ref.bucket_returns[:2], equal_nan=True, atol=1e-12)
    single_bucket = pd.DataFrame([
        {"signal_timestamp": t, "instrument_id": f"I{j:02}", "horizon_bars": 1, "factor_value": float(j + 1),
         "status": "valid" if (i == 1 or j < 3) else "excluded", "return_pct": (j + 1) / 100.0 if (i == 1 or j < 3) else np.nan}
        for i, t in enumerate(times[:2]) for j in range(25)
    ])
    masked = fim._quantile_curves(SimpleNamespace(per_bar_labels=single_bucket))
    assert len(masked) == 1 and (1.0 + masked[1]).prod() == pytest.approx(1.03)


@pytest.mark.slow
def test_french_offline_evaluation_with_plot(offline_french_workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_network(*_args, **_kwargs):
        raise AssertionError("Offline test must not perform network requests")

    monkeypatch.setattr(socket, "create_connection", fail_network)
    if "requests" in sys.modules:
        monkeypatch.setattr("requests.get", fail_network)
    monkeypatch.delenv("QUANT_OUTPUT_CONTEXT", raising=False)
    plot_path = tmp_path / "french_eval.png"
    summary = fim.run_french_example(work_dir=offline_french_workspace, start_date="2025-01-15", end_date="2025-03-05",
                                     lookback=5, skip=1, horizons=(1, 5), n_quantiles=5, n_truncations=1, n_pit_samples=1, plot_out=plot_path)
    json.dumps(summary, allow_nan=False)
    assert summary["ok"] and summary["causal_gate"]["status"] == "passed" and summary["trial_ledger"] is not None
    for item in summary["horizons"]:
        assert np.isfinite(item["mean_spearman_ic"]) and item["valid_cross_sections"] > 0
        assert item["holm"]["method"] == "holm" and np.isfinite(item["holm"]["adjusted_p_value"]) and item["holm"]["significant"] is False
        assert item["interval_usability"]["calibration_status"] == "uncalibrated" and item["interval_usability"]["significance_interpretation_usable"] is False
    raw, pos, ctypes = plot_path.read_bytes(), 8, []
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    while pos + 12 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos:pos + 8])
        assert struct.unpack(">I", raw[pos + 8 + length:pos + 12 + length])[0] == (zlib.crc32(ctype + raw[pos + 8:pos + 8 + length]) & 0xFFFFFFFF)
        ctypes.append(ctype)
        pos += 12 + length
    assert pos == len(raw) and set(ctypes) <= {b"IHDR", b"pHYs", b"IDAT", b"IEND"}
