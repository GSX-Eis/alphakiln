"""Read-only Factor Synthesis and VectorBT backtest adapter, CLI, and API tests."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import duckdb
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pyarrow as arrow
import pytest

from tools.dashboard import app as app_mod, cli as cli_mod, portfolio_adapter as pa
from backtest_and_analysis.bar_evaluation import schema as be_schema
from utils.contracts.bar_contracts import sha256_file
from utils.contracts.execution_record import TABLE_SCHEMAS, write_execution_record


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()}


def _make_manifest(bundle_dir: Path, files: dict[str, str], *, tamper_rel: str | None = None, delete_rel: str | None = None, omit_sha: bool = False) -> None:
    refs = []
    for rel, content in files.items():
        (fpath := bundle_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
        refs.append({"path": rel, "artifact_type": "model_weights", **({} if omit_sha else {"sha256": sha256_file(fpath)})})
    (bundle_dir / "manifest.json").write_text(json.dumps({
        "schema_version": "custom_bundle.v1", "strategy_id": bundle_dir.name, "synthesis_method": "lasso",
        "bundle_hash": hashlib.sha256(bundle_dir.name.encode()).hexdigest(), "model_artifacts": refs,
    }), encoding="utf-8")
    if tamper_rel:
        (bundle_dir / tamper_rel).write_text("TAMPERED_CONTENT\n", encoding="utf-8")
    if delete_rel:
        (bundle_dir / delete_rel).unlink()


@pytest.fixture(scope="module", autouse=True)
def _isolate_dashboard_output_root(tmp_path_factory: pytest.TempPathFactory):
    """Keep dashboard DuckDB spill dirs out of the shared repository root."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ALPHAKILN_ROOT", str(tmp_path_factory.mktemp("dashboard_portfolio_root")))
        yield


@pytest.fixture(scope="module")
def portfolio_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("dash_portfolio")
    with duckdb.connect(str(db_path := root / "results.duckdb")) as conn:
        be_schema._create_tables(conn)
    (outside_secret := root / "outside_secret.txt").write_text("TOP_SECRET_DATA", encoding="utf-8")
    (outside_dir := root / "outside_dir").mkdir()
    (outside_dir / "summary.json").write_text('{"run_id": "escaped"}', encoding="utf-8")

    (synth_root := root / "synthesis_runs").mkdir()
    (run_ws := synth_root / "run_weighted_sum").mkdir()
    (run_ws / "summary.json").write_text(json.dumps({"run_id": "run_weighted_sum", "synthesis_method": "weighted_sum", "blend_weights": {"f_mom": 0.6, "f_val": -0.4},
        "train_ic": 0.08, "oos_ic": 0.06, "train_sharpe": 1.8, "oos_sharpe": 1.4, "correlation_constraints": {"max_correlation": 0.7, "strategy": "hierarchical_clustering", "dropped_factors": ["f_dup"]}}), encoding="utf-8")
    _make_manifest(run_ws / "strategy_bundle", {"weights.csv": "date,f_mom,f_val\n2026-01-05,0.6,-0.4\n"})
    (run_lasso := synth_root / "run_lasso_tampered").mkdir()
    (run_lasso / "result.json").write_text(json.dumps({"run_id": "run_lasso_tampered", "method": "lasso", "metrics": {"train_ic": 0.10, "oos_ic": 0.05}}), encoding="utf-8")
    (run_lasso / "lasso_weights_demo.csv").write_text("date,f1,f2,f3\n2026-01-02,0.5,0.3,0.2\n", encoding="utf-8")
    _make_manifest(run_lasso / "strategy_bundle", {"weights.csv": "date,f1\n2026-01-02,0.5\n", "model.json": '{"ok":true}'}, tamper_rel="weights.csv")
    (run_missing := synth_root / "run_missing_art").mkdir()
    (run_missing / "scores.csv").write_text("factor,score\nf_a,0.75\nf_b,0.25\n", encoding="utf-8")
    _make_manifest(run_missing / "strategy_bundle", {"weights.csv": "date,f_a\n2026-01-02,0.75\n"}, delete_rel="weights.csv")
    (synth_root / "outside_run_link").symlink_to(outside_dir)
    (bt_root := root / "backtest_runs").mkdir()
    ((bt_ce2 := bt_root / "bt_returns_only") / "backtest").mkdir(parents=True)
    (bt_ce2 / "backtest" / "returns.csv").write_text("date,net_return\n2026-01-30,0.10\n2026-02-02,-0.20\n2026-02-03,0.05\n", encoding="utf-8")
    (bt_demo := bt_root / "bt_demo_full").mkdir()
    (bt_demo / "equity_curve.csv").write_text("date,net_return,benchmark_return\n2026-01-30,0.02,0.01\n2026-02-02,0.03,0.01\n2026-02-03,-0.01,0.00\n", encoding="utf-8")
    (bt_demo / "positions.csv").write_text("date,symbol,notional\n2026-01-30,A,600\n2026-01-30,B,400\n2026-02-02,A,500\n2026-02-02,B,500\n2026-02-03,A,800\n2026-02-03,B,200\n", encoding="utf-8")
    (bt_demo / "summary.json").write_text(json.dumps({"run_id": "bt_demo_full", "cost_model": "bps_linear", "cost_bps": 12.5, "trade_count": 6}), encoding="utf-8")
    ((bt_escaped := bt_root / "bt_escaped_csv") / "backtest").mkdir(parents=True)
    (bt_escaped / "backtest" / "returns.csv").symlink_to(outside_secret)
    return {"db": db_path, "synth_root": synth_root, "bt_root": bt_root, "single_synth": run_ws, "single_bt": bt_ce2}


def test_unmounted_mode_and_no_sqlite3_coupling(portfolio_env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    db = portfolio_env["db"]
    client = TestClient(app_mod.create_app(db))
    health = client.get("/api/health").json()
    assert health["synthesis_mounted"] is False and health["backtest_mounted"] is False
    assert health["mounts"] == {"synthesis_mounted": False, "synthesis_run_count": 0, "backtest_mounted": False, "backtest_run_count": 0}
    assert client.get("/api/synthesis/runs").json() == {"mounted": False, "runs": [], "total_count": 0, "methods": [], "method_comparisons": []}
    assert client.get("/api/backtest/runs").json() == {"mounted": False, "runs": [], "total_count": 0}
    assert client.get("/api/synthesis/run_weighted_sum").status_code == 404 and client.get("/api/backtest/bt_returns_only").status_code == 404
    assert cli_mod.main(["--results-db", str(db), "--check-only"], environ={}) == 0
    preflight = json.loads(capsys.readouterr().out)
    assert preflight["synthesis_mounted"] is False and preflight["backtest_mounted"] is False
    probe = "\n".join([
        "import contextlib, io, json, sys",
        "from fastapi.testclient import TestClient",
        "from tools.dashboard import app as a, cli as c",
        f"h = TestClient(a.create_app({str(db)!r})).get('/api/health').json()",
        "buf = io.StringIO()",
        "with contextlib.redirect_stdout(buf):",
        f"    rc = c.main(['--results-db', {str(db)!r}, '--check-only'], environ={{}})",
        "pf = json.loads(buf.getvalue())",
        "assert rc == 0 and h['synthesis_mounted'] is False and pf['backtest_mounted'] is False",
        "assert 'sqlite3' not in sys.modules",
    ])
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False, timeout=20)
    assert proc.returncode == 0, proc.stderr

def test_synthesis_discovery_weights_manifest_and_immutability(portfolio_env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    db, synth_root = portfolio_env["db"], portfolio_env["synth_root"]
    before_hashes = _snapshot_tree_hashes(synth_root)
    client = TestClient(app_mod.create_app(db, synthesis_dir=synth_root))
    listing = client.get("/api/synthesis/runs").json()
    json.dumps(listing, allow_nan=False)
    assert listing["mounted"] is True and {r["run_id"] for r in listing["runs"]} == {"run_weighted_sum", "run_lasso_tampered", "run_missing_art"}
    ws = client.get("/api/synthesis/run_weighted_sum").json()
    assert ws["synthesis_method"] == "weighted_sum" and ws["verification_status"] == "artifact_only"
    assert ws["concentration"]["hhi"] == pytest.approx(0.6**2 + 0.4**2) and ws["metrics"]["oos_retention"] == pytest.approx(0.75)
    assert ws["correlation_constraints"]["max_correlation"] == pytest.approx(0.7)
    tampered = client.get("/api/synthesis/run_lasso_tampered").json()
    assert tampered["verification_status"] == "mismatch" and {a["path"]: a["status"] for a in tampered["provenance"]["artifacts"]} == {"weights.csv": "mismatch", "model.json": "verified"}
    missing = client.get("/api/synthesis/run_missing_art").json()
    assert missing["verification_status"] == "missing" and missing["provenance"]["artifacts"][0]["status"] == "missing"
    assert cli_mod.main(["--results-db", str(db), "--synthesis-dir", str(synth_root), "--check-only"], environ={}) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["synthesis_mounted"] is True and out["synthesis_run_count"] == 3 and _snapshot_tree_hashes(synth_root) == before_hashes

def test_backtest_math_graceful_degradation_and_brush(portfolio_env: dict[str, Path]) -> None:
    db, bt_root = portfolio_env["db"], portfolio_env["bt_root"]
    before_hashes = _snapshot_tree_hashes(bt_root)
    client = TestClient(app_mod.create_app(db, backtest_dir=bt_root))
    ce2 = client.get("/api/backtest/bt_returns_only").json()
    json.dumps(ce2, allow_nan=False)
    assert ce2["has_benchmark"] is False and ce2["series"]["benchmark"] is None
    assert ce2["series"]["equity"] == pytest.approx([1.10, 0.88, 0.924]) and ce2["series"]["drawdown"] == pytest.approx([0.0, -0.20, -0.16])
    assert ce2["kpis"]["max_drawdown"] == pytest.approx(-0.20) and ce2["positions_series"]["available"] is False and ce2["positions_series"]["degraded_reason"]
    monthly = {row["year"]: row for row in ce2["monthly_returns"]}
    assert monthly[2026]["months"][0] == pytest.approx(0.10) and monthly[2026]["months"][1] == pytest.approx(0.80 * 1.05 - 1.0)
    assert monthly[2026]["months"][2] is None and monthly[2026]["annual"] == pytest.approx(0.924 - 1.0)
    full_brush = client.get("/api/backtest/bt_returns_only", params={"brush_start": "2026-01-30", "brush_end": "2026-02-03"}).json()
    assert full_brush["brush_summary"]["total_return"] == pytest.approx(ce2["kpis"]["total_return"])
    sub_brush = client.get("/api/backtest/bt_returns_only", params={"brush_start": "2026-02-02", "brush_end": "2026-02-03"}).json()
    assert sub_brush["brush_summary"]["is_brushed"] is True and sub_brush["brush_summary"]["n_bars"] == 2
    assert sub_brush["brush_summary"]["total_return"] == pytest.approx(0.80 * 1.05 - 1.0) and sub_brush["brush_summary"]["max_drawdown"] == pytest.approx(-0.20)
    demo = client.get("/api/backtest/bt_demo_full").json()
    assert demo["has_benchmark"] is True and len(demo["series"]["benchmark"]) == 3
    assert demo["positions_series"]["available"] is True and demo["positions_series"]["turnover"] == pytest.approx([0.0, 0.1, 0.3])
    assert demo["kpis"]["cost_model"] == "bps_linear" and demo["kpis"]["cost_bps"] == pytest.approx(12.5)
    assert _snapshot_tree_hashes(bt_root) == before_hashes


@pytest.mark.parametrize("case,status,failed_check", [
    ("missing", "artifact_only", None),
    ("stale_hash", "artifact_only", None),
    ("wrong_run_key", "artifact_only", None),
    ("malformed", "artifact_only", None),
    ("rejected", "rejected", "position_continuity"),
    ("empty_equity", "rejected", "equity_mismatch"),
    ("verified", "verified", None),
])
def test_execution_record_verification_requires_bound_verdict(tmp_path, case, status, failed_check):
    empty_equity = case == "empty_equity"
    run_dir = tmp_path / ("no_rows" if empty_equity else "rb")
    rec = write_execution_record(
        run_dir / "execution_record",
        **{name: arrow.Table.from_pylist([], schema=TABLE_SCHEMAS[name]) for name in ("fills", "daily_positions", "costs")},
        equity=arrow.Table.from_pylist(
            [] if empty_equity else [{"timestamp_utc": pd.Timestamp("2026-01-05T07:00:00Z"),
                                     "session_date": "2026-01-05", "equity": 1_000_000.0, "pnl": 0.0}],
            schema=TABLE_SCHEMAS["equity"],
        ),
        bundle_hash="a" * 64, signal_file_sha256="b" * 64, snapshot_manifest_sha256="c" * 64,
        backend_id="vectorbt_native", backend_version="1", backend_config_sha256="d" * 64,
    )
    run_key = "e" * 64
    (run_dir / "run_meta.json").write_text(json.dumps({"run_key": run_key}))
    if case != "missing":
        (run_dir / "import_verdict.json").write_text(json.dumps({
            "record_sha256": "0" * 64 if case == "stale_hash" else sha256_file(rec / "record.json"),
            "run_key": "f" * 64 if case == "wrong_run_key" else run_key,
            "ok": "true" if case == "malformed" else status != "rejected",
            "failed_check_id": failed_check, "gate_passed": None if failed_check else True,
        }))
    before = _snapshot_tree_hashes(tmp_path)
    [summary] = pa.build_backtest_runs_payload(tmp_path)["runs"]
    detail = pa.build_backtest_detail_payload(
        tmp_path, run_dir.name, brush_start="2026-01-05" if empty_equity else None,
    )
    for item in (summary, detail):
        assert item["verification_status"] == status
        assert item["failed_check_id"] == failed_check
        if empty_equity:
            assert item["start_date"] is item["end_date"] is None
            assert item["kpis"]["n_bars"] == 0
            for name in ("total_return", "annual_return", "sharpe", "max_drawdown", "win_rate"):
                assert item["kpis"][name] is None
    assert detail["provenance"]["verification_status"] == status
    if empty_equity:
        assert detail["series"] == {"timestamps": [], "equity": [], "benchmark": None, "drawdown": [], "returns": []}
        assert detail["monthly_returns"] == []
        assert detail["positions_series"]["available"] is False
        assert detail["brush_summary"]["start_utc"] is detail["brush_summary"]["end_utc"] is None
        assert detail["brush_summary"]["n_bars"] == 0
        assert detail["brush_summary"]["total_return"] is None
    assert _snapshot_tree_hashes(tmp_path) == before


@pytest.mark.parametrize("scale", [0.01, 3.7, 100.0])
def test_positions_scale_invariance(tmp_path: Path, scale: float) -> None:
    results = []
    for name, k in (("base", 1.0), (f"scaled_{scale}", scale)):
        (d := tmp_path / name).mkdir()
        (d / "equity_curve.csv").write_text("date,net_return\n2026-01-02,0.01\n2026-01-05,-0.02\n", encoding="utf-8")
        (d / "positions.csv").write_text(f"date,symbol,notional\n2026-01-02,A,{600 * k}\n2026-01-02,B,{400 * k}\n2026-01-05,A,{300 * k}\n2026-01-05,B,{700 * k}\n", encoding="utf-8")
        results.append(pa.build_backtest_detail_payload(d, d.name)["positions_series"])
    assert results[1]["turnover"] == pytest.approx(results[0]["turnover"]) and results[1]["hhi"] == pytest.approx(results[0]["hhi"])

@pytest.mark.parametrize("bad_id", ["../secret", "%2e%2e/x", "%2e%2e", "a\\b", "/etc/passwd", "outside_run_link"])
def test_path_traversal_and_symlink_escape_rejected(portfolio_env: dict[str, Path], bad_id: str) -> None:
    db, synth_root, bt_root = portfolio_env["db"], portfolio_env["synth_root"], portfolio_env["bt_root"]
    with pytest.raises(PermissionError):
        pa.build_synthesis_detail_payload(synth_root, bad_id)
    client = TestClient(app_mod.create_app(db, synthesis_dir=synth_root, backtest_dir=bt_root))
    for prefix in ("/api/synthesis", "/api/backtest"):
        resp = client.get(f"{prefix}/{bad_id}")
        assert resp.status_code in (403, 404) and "TOP_SECRET_DATA" not in resp.text
    esc = client.get("/api/backtest/bt_escaped_csv")
    assert esc.status_code == 403 and "TOP_SECRET_DATA" not in esc.text

def test_single_run_mount_and_cli_wiring(portfolio_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    db, single_s, single_b = portfolio_env["db"], portfolio_env["single_synth"], portfolio_env["single_bt"]
    assert cli_mod.main(["--results-db", str(db), "--synthesis-dir", str(single_s), "--backtest-dir", str(single_b), "--check-only"], environ={}) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["synthesis_run_count"] == 1 and out["backtest_run_count"] == 1
    import uvicorn
    captured: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port, log_level: captured.update(app=app))
    assert cli_mod.main(["--results-db", str(db), "--synthesis-dir", str(single_s), "--backtest-dir", str(single_b), "--no-open"], environ={}) == 0
    client = TestClient(captured["app"])  # type: ignore[arg-type]
    assert client.get("/api/health").json()["mounts"]["synthesis_run_count"] == 1 and client.get("/api/backtest/bt_returns_only").status_code == 200

def test_native_bundle_layout_and_multi_candidate(tmp_path: Path) -> None:
    for name, val in (("trial_a", 0.6), ("trial_b", 0.8)):
        b = tmp_path / "exec" / "strategy_bundles" / name
        (b / "models").mkdir(parents=True)
        (w := b / "models" / "lasso_weights_demo.csv").write_text(f"date,f1,f2\n2026-01-01,{val},{1 - val}\n", encoding="utf-8")
        (b / "manifest.json").write_text(json.dumps({"synthesis_method": "lasso", "model_artifacts": [
            {"path": "models/" + w.name, "sha256": sha256_file(w), "artifact_type": "model_weights"}]}), encoding="utf-8")
        (b / "backtest").mkdir()
        (b / "backtest/returns.csv").write_text(f"date,net_return\n2026-01-01,{0.01 if name == 'trial_a' else 0.02}\n", encoding="utf-8")
    b_a = tmp_path / "exec" / "strategy_bundles" / "trial_a"
    assert {x["factor_id"]: x["weight"] for x in pa.build_synthesis_detail_payload(b_a, b_a.name)["weights"]} == {"f1": 0.6, "f2": 0.4}
    assert len(s_runs := pa.build_synthesis_runs_payload(tmp_path)["runs"]) == 2 and s_runs[0]["weights"] != s_runs[1]["weights"]
    assert len(runs := pa.build_backtest_runs_payload(tmp_path)["runs"]) == 2
    assert pa.build_backtest_detail_payload(tmp_path, runs[0]["run_id"])["kpis"]["total_return"] == pytest.approx(0.01)

def test_unsplit_metrics_not_labeled_train_oos_and_unverified_sha(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps({"synthesis_name": "demo", "metrics": {"ic_summaries": [{"synthesis_name": "demo", "overall_ic": 0.07, "overall_ir": 0.9}]}}), encoding="utf-8")
    _make_manifest(tmp_path, {"w.csv": "date,f1\n2026-01-01,1.0\n"}, omit_sha=True)
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    m["performance_summary"] = {"sharpe_ratio": 1.7}
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    det = pa.build_synthesis_detail_payload(tmp_path, tmp_path.name)
    r = det["metrics"]
    assert r["train_ic"] is None and r["train_icir"] is None and r["oos_sharpe"] is None and r["sharpe_ratio"] == 1.7 and r["overall_ic"] == 0.07
    assert det["verification_status"] == "partial" and det["provenance"]["artifacts"][0]["status"] == "unverified"

def test_native_backtest_kpis_and_intraday_brush(tmp_path: Path) -> None:
    (tmp_path / "returns.csv").write_text("date,net_return\n2026-01-01T10:00:00Z,.001\n2026-01-01T10:05:00Z,-.002\n2026-01-01T10:10:00Z,.003\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"frequency": "5min", "performance_summary": {"annual_return": 0.4, "sharpe_ratio": 2.1}}), encoding="utf-8")
    (tmp_path / "summary.json").write_text('{"win_rate":0.25}', encoding="utf-8")
    det = pa.build_backtest_detail_payload(tmp_path, tmp_path.name, brush_start="2026-01-01T10:05:00Z")
    k = det["kpis"]
    assert k["annual_return"] == pytest.approx(0.4) and k["sharpe"] == pytest.approx(2.1) and k["win_rate"] == pytest.approx(0.25)
    assert det["brush_summary"]["annual_return"] is None and det["brush_summary"]["total_return"] == pytest.approx(0.998 * 1.003 - 1.0)

@pytest.mark.parametrize(("value", "status"), [(None, "insufficient_sample"), (0.0, "legacy_unknown")])
def test_reported_sharpe_status_takes_precedence_over_dashboard_fallback(tmp_path, value, status):
    (tmp_path / "returns.csv").write_text(
        "date,net_return\n2026-01-01,.01\n2026-01-02,-.02\n2026-01-03,.03\n", encoding="utf-8",
    )
    (tmp_path / "summary.json").write_text('{"sharpe_ratio": 2.5}', encoding="utf-8")
    perf = {"sharpe_ratio": value}
    if value is None:
        perf["metric_status"] = {"sharpe_ratio": {
            "status": status, "reason": "too_few_returns", "n_obs": 1,
            "basis": {"freq": "1D", "year_freq": "252D"},
        }}
    (tmp_path / "manifest.json").write_text(json.dumps({"performance_summary": perf}), encoding="utf-8")
    bt = pa.build_backtest_detail_payload(tmp_path, tmp_path.name)["kpis"]
    synth = pa.build_synthesis_detail_payload(tmp_path, tmp_path.name)["metrics"]
    assert bt["sharpe"] is synth["sharpe_ratio"] is None
    assert bt["metric_status"]["sharpe_ratio"]["status"] == synth["metric_status"]["sharpe_ratio"]["status"] == status

@pytest.mark.parametrize(("commission", "slippage"), [(0.001, 0), (0.001, 0.0002), (0, 0.0002)])
def test_fee_components(tmp_path: Path, commission: float, slippage: float) -> None:
    (tmp_path / "returns.csv").write_text("date,net_return\n2026-01-01,.01\n", encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps({"commission_rate": commission, "slippage": slippage}), encoding="utf-8")
    assert pa.build_backtest_detail_payload(tmp_path, tmp_path.name)["kpis"]["cost_bps"] == pytest.approx((commission + slippage) * 10000)

def test_missing_benchmark_and_weight_change(tmp_path: Path) -> None:
    (tmp_path / "returns.csv").write_text("date,net_return,benchmark_return\n2026-01-01,.01,.1\n2026-01-02,.01,\n2026-01-03,.01,.1\n", encoding="utf-8")
    (tmp_path / "positions.csv").write_text("date,symbol,actual_weight\n2026-01-01,A,.2\n2026-01-02,A,.4\n", encoding="utf-8")
    x = pa.build_backtest_detail_payload(tmp_path, tmp_path.name)
    bm, to = x["series"]["benchmark"], x["positions_series"]["turnover"]
    assert bm is not None and bm[0] == pytest.approx(1.1) and bm[1:] == [None, None]
    assert to == pytest.approx([0.0, 0.1]) and x["kpis"]["avg_bar_turnover"] == pytest.approx(0.1) and x["kpis"]["turnover_basis"] == "portfolio_weight_delta"

def test_discovered_ids_round_trip(tmp_path: Path) -> None:
    for rel, ret in (("exec/strategy_bundles/trial", 0.01), ("exec__trial", 0.02)):
        (b := tmp_path / rel / "backtest").mkdir(parents=True)
        (b / "returns.csv").write_text(f"date,net_return\n2026-01-01,{ret}\n", encoding="utf-8")
    runs = pa.build_backtest_runs_payload(tmp_path)["runs"]
    assert len({r["run_id"] for r in runs}) == 2
    for r in runs:
        d = pa.build_backtest_detail_payload(tmp_path, r["run_id"])
        assert d["kpis"]["total_return"] == pytest.approx(r["kpis"]["total_return"])
        assert d["series"]["equity"][-1] == pytest.approx(1.0 + r["kpis"]["total_return"])

@pytest.mark.parametrize(("manifest_trial", "expected", "status"), [
    ("a", 0., "valid"), ("other", None, "legacy_unknown"), (None, None, "undefined"),
])
def test_dashboard_ratio_sources(tmp_path, manifest_trial, expected, status):
    from tools.agent_harness.metrics_parsers import _assemble_factor_synthesis_metrics as assemble

    st = dict(status=status if manifest_trial is None else "valid",
              reason="zero_volatility" if manifest_trial is None else None,
              n_obs=3, basis=dict(freq="1D", year_freq="252D"))
    row = dict(trial_id="a", sharpe_ratio=None if manifest_trial is None else 0., metric_status={"sharpe_ratio": st})
    data = dict(metrics=assemble({}, [], [row], [], [], []),
                method_comparisons=[dict(method="old", sharpe_ratio=0.), dict(method="new", **row)])
    (tmp_path/"summary.json").write_text(json.dumps(data))
    if manifest_trial:
        manifest = dict(rebalance_config=dict(trial_id=manifest_trial), performance_summary=dict(sharpe_ratio=0.))
        (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    (tmp_path/"returns.csv").write_text("date,net_return\n2026-01-01,0\n2026-01-02,.1\n2026-01-03,-.1\n")
    syn = pa.build_synthesis_detail_payload(tmp_path, tmp_path.name)
    bt = pa.build_backtest_detail_payload(tmp_path, tmp_path.name)
    assert syn["metrics"]["sharpe_ratio"] == bt["kpis"]["sharpe"] == expected
    assert syn["metrics"]["metric_status"]["sharpe_ratio"]["status"] == bt["kpis"]["metric_status"]["sharpe_ratio"]["status"] == status
    assert [c["sharpe_ratio"] for c in syn["method_comparisons"]] == [None, row["sharpe_ratio"]]


@pytest.mark.parametrize("first_sharpe", [0, 1])
def test_candidate_metrics_not_parent_metrics(tmp_path: Path, first_sharpe: int) -> None:
    e = tmp_path / "exec"
    for name, ret, sr in (("a", 0.01, first_sharpe), ("b", 0.02, 2)):
        (b := e / "strategy_bundles" / name / "backtest").mkdir(parents=True)
        (b / "returns.csv").write_text(f"date,net_return\n2026-01-01,{ret}\n", encoding="utf-8")
        (b.parent / "manifest.json").write_text(json.dumps({"strategy_id": name, "synthesis_method": "lasso", "rebalance_config": {"trial_id": name}, "performance_summary": {"total_return": ret, "sharpe_ratio": sr}}), encoding="utf-8")
    trial = dict(trial_id="a", sharpe_ratio=first_sharpe, metric_status={"sharpe_ratio": {"status": "valid"}})
    (e / "summary.json").write_text(json.dumps({"run_id": "exec", "train_ic": 0.11, "total_return": 0.8, "sharpe_ratio": 9, "metrics": {"backtest_runs": [trial]}}), encoding="utf-8")
    sruns, bruns = pa.build_synthesis_runs_payload(tmp_path)["runs"], pa.build_backtest_runs_payload(tmp_path)["runs"]
    assert all(r["metrics"]["train_ic"] is None for r in sruns) and sorted(r["metrics"]["sharpe_ratio"] for r in sruns) == [first_sharpe, 2]
    assert sorted(r["kpis"]["total_return"] for r in bruns) == pytest.approx([0.01, 0.02]) and sorted(r["kpis"]["sharpe"] for r in bruns) == [first_sharpe, 2]


@pytest.mark.parametrize(("metadata", "periods"), [
    ({}, None), ({"frequency": "1d"}, None), ({"bars_per_year": 252}, 252),
    ({"frequency": "1d", "calendar_id": "24/7"}, 365),
    ({"frequency": "1d", "calendar_id": "UTC_24X7"}, 365),
    ({"frequency": "1d", "calendar_id": "BINANCE_UTC"}, 365),
])
def test_brush_annualization_prefix_invariant(tmp_path: Path, metadata: dict, periods: int | None) -> None:
    (tmp_path / "summary.json").write_text(json.dumps(metadata))
    f = tmp_path / "returns.csv"
    prefix = "date,net_return\n2026-01-01,.01\n2026-01-02,.01\n"
    samples = []
    for suffix in ("", "2026-01-03,.20\n", "2026-01-03,-.90\n"):
        f.write_text(prefix + suffix)
        before = _snapshot_tree_hashes(tmp_path)
        samples.append(pa.build_backtest_detail_payload(tmp_path, tmp_path.name, brush_end="2026-01-02")["brush_summary"])
        assert _snapshot_tree_hashes(tmp_path) == before
    assert samples[0] == samples[1] == samples[2]
    assert samples[0]["annualization_basis"]
    if periods is None:
        assert samples[0]["annual_return"] is None
    else:
        assert samples[0]["annual_return"] == pytest.approx(1.01 ** periods - 1)


def test_time_axis_sort_with_benchmark_and_positions(tmp_path: Path) -> None:
    (tmp_path / "returns.csv").write_text("date,net_return,benchmark_return\n2026-01-03,-.2,.03\n2026-01-01,-.2,.01\n2026-01-02,.5,.02\n")
    (tmp_path / "positions.csv").write_text("date,A,B\n2026-01-03,0,1\n2026-01-01,1,0\n2026-01-02,.5,.5\n")
    d = pa.build_backtest_detail_payload(tmp_path, tmp_path.name)
    assert d["series"]["timestamps"] == ["2026-01-01", "2026-01-02", "2026-01-03"]
    assert d["series"]["equity"] == pytest.approx([.8, 1.2, .96])
    assert d["series"]["benchmark"] == pytest.approx([1.01, 1.0302, 1.061106])
    assert d["kpis"]["max_drawdown"] == pytest.approx(-.2)
    assert d["brush_summary"]["start_utc"] == "2026-01-01" and d["brush_summary"]["end_utc"] == "2026-01-03"
    assert d["positions_series"]["holding_count"] == [1, 2, 1]
    assert d["positions_series"]["turnover"] == pytest.approx([0, .5, .5])


@pytest.mark.parametrize("bad_date", ["nonsense", "2026-01-01T00:00:00+00:00", "12:00", "today", "now", "2026-01"])
def test_invalid_time_axis_isolated_from_good_sibling(tmp_path: Path, bad_date: str) -> None:
    for name, second in (("good", "2026-01-02"), ("bad", bad_date)):
        (d := tmp_path / name).mkdir()
        (d / "returns.csv").write_text(f"date,net_return\n2026-01-01,.1\n{second},.2\n")
    assert [r["run_id"] for r in pa.build_backtest_runs_payload(tmp_path)["runs"]] == ["good"]
    with pytest.raises(LookupError):
        pa.build_backtest_detail_payload(tmp_path, "bad")


@pytest.mark.parametrize(("header", "first", "second", "eq", "bm"), [
    ("nav,benchmark_return", "100,.01", "101,.02", [1.0, 1.01], [1.0, 1.02]),
    ("net_return,benchmark_nav", ".01,100", ".02,101", [1.0, 1.02], [1.0, 1.01]),
    ("nav,benchmark_nav", "100,500", "101,520", [1.0, 1.01], [1.0, 1.04]),
    ("nav,benchmark_return", "100,.5", "110,.1", [1.0, 1.1], [1.0, 1.1]),
    ("net_return,benchmark_nav", ".5,100", ".1,110", [1.0, 1.1], [1.0, 1.1]),
])
def test_nav_anchor_and_common_scale(tmp_path: Path, header: str, first: str, second: str, eq: list, bm: list) -> None:
    (tmp_path / "equity_curve.csv").write_text(f"date,{header}\n2026-01-31,{first}\n2026-02-01,{second}\n")
    (tmp_path / "summary.json").write_text('{"periods_per_year":252}')
    d = pa.build_backtest_detail_payload(tmp_path, tmp_path.name)
    s = d["series"]
    assert s["equity"] == pytest.approx(eq) and s["benchmark"] == pytest.approx(bm)
    assert s["equity"][0] == pytest.approx(s["benchmark"][0])
    assert s["equity"][1] / s["equity"][0] == pytest.approx(eq[1] / eq[0])
    assert s["benchmark"][1] / s["benchmark"][0] == pytest.approx(bm[1] / bm[0])
    assert "observed_common_anchor" in d["normalization_basis"] and d["kpis"]["bar_win_rate"] == 1
    if header.startswith("nav,"):
        step_ret = eq[1] - 1.0
        assert s["returns"] == [None, pytest.approx(step_ret)]
        assert d["kpis"]["n_bars"] == 1 and d["kpis"]["sharpe"] is None
        assert d["kpis"]["annual_return"] == pytest.approx((1.0 + step_ret) ** 252 - 1)
        assert d["brush_summary"]["annual_return"] == d["kpis"]["annual_return"]
        assert d["monthly_returns"][0]["months"][:2] == [None, pytest.approx(step_ret)]
    else:
        r0, r1 = float(first.split(",")[0]), float(second.split(",")[0])
        full_tot = (1.0 + r0) * (1.0 + r1) - 1.0
        assert s["returns"] == pytest.approx([r0, r1]) and d["kpis"]["n_bars"] == 2
        assert d["kpis"]["total_return"] == pytest.approx(full_tot)
        assert d["brush_summary"]["total_return"] == pytest.approx(full_tot)
        assert d["monthly_returns"][0]["months"][:2] == pytest.approx([r0, r1])


def test_late_benchmark_does_not_rebase_history(tmp_path: Path) -> None:
    f = tmp_path / "equity_curve.csv"
    prefix = "date,net_return,benchmark_nav\n2026-01-01,.1,\n2026-01-02,.2,\n"

    def detail(tail: str) -> dict:
        f.write_text(prefix + tail)
        return pa.build_backtest_detail_payload(tmp_path, tmp_path.name, brush_end="2026-01-02")

    old = detail("")
    for future in (".5", "-.5"):
        new = detail(f"2026-01-03,{future},100\n2026-01-04,.1,110\n")
        s = new["series"]
        assert s["equity"][:2] == pytest.approx(old["series"]["equity"])
        assert s["benchmark"][:2] == [None, None]
        assert s["benchmark"][2] == pytest.approx(s["equity"][2])
        assert s["benchmark"][3] / s["benchmark"][2] == pytest.approx(1.1)
        assert new["brush_summary"] == old["brush_summary"]
        assert "late_benchmark_aligned_at_first_observation" in new["normalization_basis"]


@pytest.mark.parametrize(("csv_text", "expected_eq", "expected_tot"), [
    ("date,net_return,benchmark_nav\n2026-01-01,.1,\n2026-01-02,-1,100\n2026-01-03,.1,110\n", [1.1, 0.0, 0.0], -1.0),
    ("date,net_return,benchmark_nav\n2026-01-01,-1,100\n2026-01-02,.1,110\n", [0.0, 0.0], -1.0),
    ("date,net_return,benchmark_nav\n2026-01-01,-1.5,100\n2026-01-02,.1,110\n", [-0.5, -0.55], -1.55),
])
def test_late_benchmark_at_zero_strategy_equity(tmp_path: Path, csv_text: str, expected_eq: list[float], expected_tot: float) -> None:
    (tmp_path / "equity_curve.csv").write_text(csv_text)
    d = pa.build_backtest_detail_payload(tmp_path, tmp_path.name)
    assert d["series"]["equity"] == pytest.approx(expected_eq)
    assert d["kpis"]["total_return"] == pytest.approx(expected_tot)
    assert d["series"]["benchmark"] is None
    assert d["has_benchmark"] is False
    assert "benchmark omitted" in d["normalization_basis"]


@pytest.mark.parametrize("calendar_id", ["UTC_24X7", "BINANCE_UTC"])
def test_nere3170_c2_247_daily_parity_metrics_vs_dashboard(tmp_path: Path, calendar_id: str) -> None:
    """NERE-3170 C2 (I2/I5): 24/7 daily return series matches metrics.py and dashboard on 365.0 basis."""
    from backtest_and_analysis.execution_record.metrics import compute_record_metrics, summarize_window
    from utils.contracts.execution_record import read_execution_record
    from utils.session_calendar import SessionCalendar

    rets = np.array([0.012, -0.005, 0.018, 0.004, -0.009, 0.015], dtype=np.float64)
    dates = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"]
    init_cap = 100_000.0

    # 1. Direct return-level Sharpe & annualized volatility parity (same return vector, 365.0 basis).
    m_sharpe, m_arith_ret, _, _, _, _ = summarize_window(
        rets, np.zeros_like(rets), book=1.0, capital_base=1.0, annual_trading_days=365.0,
    )
    expected_ann_vol = float(np.std(rets, ddof=1)) * math.sqrt(365.0)
    expected_cagr_365 = float(np.prod(1.0 + rets)) ** (365.0 / len(rets)) - 1.0
    csv_dir = tmp_path / f"csv_{calendar_id}"
    csv_dir.mkdir()
    csv_lines = ["date,net_return"] + [f"{d},{r}" for d, r in zip(dates, rets)]
    (csv_dir / "returns.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (csv_dir / "summary.json").write_text(json.dumps({"frequency": "1d", "calendar_id": calendar_id}), encoding="utf-8")
    csv_kpis = pa.build_backtest_detail_payload(csv_dir, csv_dir.name)["kpis"]
    assert csv_kpis["sharpe"] == pytest.approx(m_sharpe, rel=0, abs=1e-12)
    assert csv_kpis["annual_volatility"] == pytest.approx(expected_ann_vol, rel=0, abs=1e-12)
    assert csv_kpis["annual_return"] == pytest.approx(expected_cagr_365, rel=0, abs=1e-12)
    assert csv_kpis["annualization_basis"] == f"calendar:{calendar_id}:1d"
    assert m_arith_ret == pytest.approx(float(np.mean(rets)) * 365.0, rel=0, abs=1e-12)

    # 2. ExecutionRecord parity: same return series aligns CSV & ExecutionRecord (kpis + brush) on 365.0,
    #    matches metrics.summarize_window on Sharpe/volatility, and scales exactly sqrt(365/252) vs legacy 252.
    rec_run = tmp_path / f"rec_{calendar_id}"
    eq_vals = init_cap * np.cumprod(1.0 + rets)
    prev_eq = np.r_[init_cap, eq_vals[:-1]]
    pnls = eq_vals - prev_eq
    rec_dir = write_execution_record(
        rec_run / "execution_record",
        **{name: arrow.Table.from_pylist([], schema=TABLE_SCHEMAS[name]) for name in ("fills", "daily_positions", "costs")},
        equity=arrow.Table.from_pylist(
            [{"timestamp_utc": pd.Timestamp(f"{d}T23:59:59Z"), "session_date": d, "equity": float(e), "pnl": float(p)}
             for d, e, p in zip(dates, eq_vals, pnls)],
            schema=TABLE_SCHEMAS["equity"],
        ),
        bundle_hash="a" * 64, signal_file_sha256="b" * 64, snapshot_manifest_sha256="c" * 64,
        backend_id="vectorbt_native", backend_version="1", backend_config_sha256="d" * 64,
    )
    (rec_run / "run_meta.json").write_text(json.dumps({"calendar_id": calendar_id}), encoding="utf-8")
    rec_detail = pa.build_backtest_detail_payload(tmp_path, rec_run.name)
    rec_kpis = rec_detail["kpis"]
    for section in ("kpis", "brush_summary"):
        assert rec_detail[section]["annual_return"] == pytest.approx(csv_kpis["annual_return"], rel=0, abs=1e-12)
        assert rec_detail[section]["annual_volatility"] == pytest.approx(expected_ann_vol, rel=0, abs=1e-12)
        assert rec_detail[section]["sharpe"] == pytest.approx(m_sharpe, rel=0, abs=1e-12)
    assert rec_kpis["annualization_basis"] == f"calendar:{calendar_id}:session_daily"

    # Cross-basis scaling check on metrics.compute_record_metrics (365 vs 252).
    rec_obj = read_execution_record(rec_dir)
    cal = SessionCalendar(calendar_id, "2026-01-01", "2026-01-10")
    rec_pm_365 = compute_record_metrics(rec_obj, book=init_cap, capital_base=init_cap, session_calendar=cal)
    rec_pm_252 = compute_record_metrics(rec_obj, book=init_cap, capital_base=init_cap)
    assert rec_pm_365.annual_trading_days == 365.0 and rec_pm_252.annual_trading_days == 252.0
    assert rec_pm_365.sharpe / rec_pm_252.sharpe == pytest.approx(math.sqrt(365.0 / 252.0), rel=0, abs=1e-12)  # type: ignore[operator]
    assert rec_pm_365.returns / rec_pm_252.returns == pytest.approx(365.0 / 252.0, rel=0, abs=1e-12)  # type: ignore[operator]

    # C1 legacy 252 regression lock (Reviewer R2): removing calendar metadata preserves exact dev 252 KPIs.
    (rec_run / "run_meta.json").unlink()
    legacy = pa.build_backtest_detail_payload(tmp_path, rec_run.name)
    for section in ("kpis", "brush_summary"):
        assert legacy[section]["annual_return"] == pytest.approx(3.276030490757697, rel=0, abs=1e-12)
        assert legacy[section]["sharpe"] == pytest.approx(8.378006678633632, rel=0, abs=1e-12)
        assert rec_detail[section]["sharpe"] / legacy[section]["sharpe"] == pytest.approx(math.sqrt(365.0 / 252.0), rel=0, abs=1e-12)
        assert rec_detail[section]["annual_volatility"] / legacy[section]["annual_volatility"] == pytest.approx(math.sqrt(365.0 / 252.0), rel=0, abs=1e-12)


@pytest.mark.parametrize(("source_kind", "meta", "timestamps", "expected_ppy", "note_prefix"), [
    ("csv", {"calendar_id": "UTC_24X7", "frequency": "1h"},
     ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z", "2026-01-01T03:00:00Z"],
     365.0 * 24, "calendar:UTC_24X7:1h"),
    ("csv", {"calendar_id": "BINANCE_UTC", "frequency": "4h"},
     ["2026-01-01T00:00:00Z", "2026-01-01T04:00:00Z", "2026-01-01T08:00:00Z", "2026-01-01T12:00:00Z"],
     365.0 * 6, "calendar:BINANCE_UTC:4h"),
    ("csv", {"calendar_id": "UTC_24X7", "frequency": "12h"},
     ["2026-01-01T00:00:00Z", "2026-01-01T12:00:00Z", "2026-01-02T00:00:00Z"],
     365.0 * 2, "calendar:UTC_24X7:12h"),
    ("csv", {"calendar_id": "UTC_24X7", "frequency": "12h", "periods_per_year": 365},
     ["2026-01-01T00:00:00Z", "2026-01-01T12:00:00Z", "2026-01-02T00:00:00Z"],
     None, "frequency_mismatch:"),
    ("csv", {"calendar_id": "UTC_24X7", "frequency": "1d"},
     ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
     None, "frequency_mismatch:"),
    ("csv", {"calendar_id": "UTC_24X7", "periods_per_year": 365},
     ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
     None, "frequency_mismatch:"),
    ("csv", {"calendar_id": "UTC_24X7"},
     ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
     None, "periods_per_year_unknown:"),
    ("csv", {"calendar_id": "UTC_24X7", "frequency": "1h"},
     ["2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z", "2026-01-01T00:10:00Z"],
     None, "frequency_mismatch:"),
    ("exec_rec", {"calendar_id": "UTC_24X7", "frequency": "1h"},
     ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z", "2026-01-01T03:00:00Z"],
     365.0 * 24, "calendar:UTC_24X7:1h"),
    ("exec_rec", {"calendar_id": "UTC_24X7", "frequency": "1h"},
     ["2026-01-01T23:00:00Z", "2026-01-02T00:00:00Z", "2026-01-02T01:00:00Z"],
     365.0 * 24, "calendar:UTC_24X7:1h"),
    ("exec_rec", {"calendar_id": "UTC_24X7", "frequency": "1h", "periods_per_year": 2190},
     ["2026-01-01T23:00:00Z", "2026-01-02T00:00:00Z", "2026-01-02T01:00:00Z", "2026-01-02T02:00:00Z"],
     None, "frequency_mismatch:"),
    ("exec_rec", {"calendar_id": "UTC_24X7", "periods_per_year": 365},
     ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
     None, "frequency_mismatch:"),
    ("exec_rec", {"calendar_id": "UTC_24X7"},
     ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
     None, "periods_per_year_unknown:"),
    ("exec_rec", {"calendar_id": "UTC_24X7", "frequency": "1h"},
     ["2026-01-01T23:59:59Z", "2026-01-02T23:59:59Z", "2026-01-03T23:59:59Z"],
     365.0, "calendar:UTC_24X7:session_daily"),
    ("exec_rec", {"periods_per_year": 8760},
     ["2026-01-01T23:59:59Z", "2026-01-02T23:59:59Z", "2026-01-03T23:59:59Z"],
     None, "frequency_mismatch:"),
])
def test_nere3170_c3_intraday_frequency_alignment_guard(
    tmp_path: Path, source_kind: str, meta: dict[str, object], timestamps: list[str],
    expected_ppy: float | None, note_prefix: str,
) -> None:
    """NERE-3170 C3 (I2): Never apply daily 365/252 basis to intraday bar returns; validate explicit ppy against frequency/axis."""
    rets = np.array([0.002, -0.001, 0.003, 0.001][: len(timestamps)], dtype=np.float64)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    if source_kind == "csv":
        lines = ["date,net_return"] + [f"{t},{r}" for t, r in zip(timestamps, rets)]
        (run_dir / "returns.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (run_dir / "summary.json").write_text(json.dumps(meta), encoding="utf-8")
    else:
        eq_vals = 100_000.0 * np.cumprod(1.0 + rets)
        pnls = eq_vals - np.r_[100_000.0, eq_vals[:-1]]
        write_execution_record(
            run_dir / "execution_record",
            **{name: arrow.Table.from_pylist([], schema=TABLE_SCHEMAS[name]) for name in ("fills", "daily_positions", "costs")},
            equity=arrow.Table.from_pylist(
                [{"timestamp_utc": pd.Timestamp(t), "session_date": t[:10], "equity": float(e), "pnl": float(p)}
                 for t, e, p in zip(timestamps, eq_vals, pnls)],
                schema=TABLE_SCHEMAS["equity"],
            ),
            bundle_hash="a" * 64, signal_file_sha256="b" * 64, snapshot_manifest_sha256="c" * 64,
            backend_id="vectorbt_native", backend_version="1", backend_config_sha256="d" * 64,
        )
        (run_dir / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    kpis = pa.build_backtest_detail_payload(tmp_path, run_dir.name)["kpis"]
    assert str(kpis["annualization_basis"]).startswith(note_prefix)
    if expected_ppy is None:
        assert kpis["sharpe"] is None and kpis["annual_return"] is None and kpis["annual_volatility"] is None
    else:
        exp_sharpe = (float(np.mean(rets)) / float(np.std(rets, ddof=1))) * math.sqrt(expected_ppy)
        assert kpis["sharpe"] == pytest.approx(exp_sharpe, rel=0, abs=1e-12)
        assert kpis["annual_return"] == pytest.approx(float(np.prod(1.0 + rets)) ** (expected_ppy / len(rets)) - 1.0, rel=0, abs=1e-12)
        assert kpis["annual_volatility"] == pytest.approx(float(np.std(rets, ddof=1)) * math.sqrt(expected_ppy), rel=0, abs=1e-12)


def test_nere3170_execution_record_ppy_source_priority_run_meta_over_record_json(tmp_path: Path) -> None:
    """NERE-3170: ExecutionRecord prefers run_meta.json > record.json > summary.json for periods_per_year."""
    rets = np.array([0.01, -0.005, 0.02], dtype=np.float64)
    dates = ["2026-01-01", "2026-01-02", "2026-01-03"]
    eq_vals = 100_000.0 * np.cumprod(1.0 + rets)
    pnls = eq_vals - np.r_[100_000.0, eq_vals[:-1]]
    run_dir = tmp_path / "prio"
    rec_dir = write_execution_record(
        run_dir / "execution_record",
        **{name: arrow.Table.from_pylist([], schema=TABLE_SCHEMAS[name]) for name in ("fills", "daily_positions", "costs")},
        equity=arrow.Table.from_pylist(
            [{"timestamp_utc": pd.Timestamp(f"{d}T23:59:59Z"), "session_date": d, "equity": float(e), "pnl": float(p)}
             for d, e, p in zip(dates, eq_vals, pnls)],
            schema=TABLE_SCHEMAS["equity"],
        ),
        bundle_hash="a" * 64, signal_file_sha256="b" * 64, snapshot_manifest_sha256="c" * 64,
        backend_id="vectorbt_native", backend_version="1", backend_config_sha256="d" * 64,
    )
    # 1. record.json overrides summary.json.
    rec_json = json.loads((rec_dir / "record.json").read_text(encoding="utf-8"))
    rec_json["periods_per_year"] = 365.0
    (rec_dir / "record.json").write_text(json.dumps(rec_json), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({"periods_per_year": 252.0}), encoding="utf-8")
    kpis_rec = pa.build_backtest_detail_payload(tmp_path, run_dir.name)["kpis"]
    assert kpis_rec["sharpe"] == pytest.approx((float(np.mean(rets)) / float(np.std(rets, ddof=1))) * math.sqrt(365.0), rel=0, abs=1e-12)
    assert kpis_rec["annual_return"] == pytest.approx(float(np.prod(1.0 + rets)) ** (365.0 / len(rets)) - 1.0, rel=0, abs=1e-12)

    # 2. run_meta.json overrides record.json.
    (run_dir / "run_meta.json").write_text(json.dumps({"periods_per_year": 260.0}), encoding="utf-8")
    kpis_meta = pa.build_backtest_detail_payload(tmp_path, run_dir.name)["kpis"]
    assert kpis_meta["sharpe"] == pytest.approx((float(np.mean(rets)) / float(np.std(rets, ddof=1))) * math.sqrt(260.0), rel=0, abs=1e-12)
    assert kpis_meta["annual_return"] == pytest.approx(float(np.prod(1.0 + rets)) ** (260.0 / len(rets)) - 1.0, rel=0, abs=1e-12)


@pytest.mark.parametrize("positions", [
    "date,A,B\n2026-01-01,.4,.6\n2026-01-02,,.6\n",
    "date,symbol,weight\n2026-01-01,A,.4\n2026-01-01,B,.6\n2026-01-02,A,.4\n",
    "date,symbol,weight\n2026-01-01,A,BAD_STR\n",
    "date,symbol,weight\n2026-01-01,A,inf\n",
    "date,A\n2026-01-01,.4\n2026-01-03,.6\n",
    "date,A\n2026-01-01,.4\n12:00,.6\n",
    "date,A\n2026-01-01,.4\ntoday,.6\n",
    "symbol,weight\nA,.6\n",
    'date,A\n2026-01-01,"unterminated\n',
])
def test_bad_positions_never_hide_valid_backtest(tmp_path: Path, positions: str) -> None:
    (tmp_path / "returns.csv").write_text("date,net_return\n2026-01-01,.01\n2026-01-02,.01\n2026-01-03,.01\n")
    (tmp_path / "positions.csv").write_text(positions)
    before = _snapshot_tree_hashes(tmp_path)
    assert pa.build_backtest_runs_payload(tmp_path)["total_count"] == 1
    d = pa.build_backtest_detail_payload(tmp_path, tmp_path.name)
    p = d["positions_series"]
    assert not p["available"] and p["degraded_reason"] and p["turnover"] == []
    assert d["kpis"]["avg_bar_turnover"] is None
    assert _snapshot_tree_hashes(tmp_path) == before


def test_candidate_ic_from_execution_result_and_parent(tmp_path: Path) -> None:
    from dataclasses import replace
    from factor_synthesis.strategy_bundle import write_strategy_bundle
    from strategy_bundle_test_support import _make_sample_strategy_bundle

    parent = tmp_path / "exec"
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    bundle, sources = _make_sample_strategy_bundle(fixture)
    summaries = [{"synthesis_name": "method_b", "overall_ic": .2, "overall_ir": 2},
                 {"synthesis_name": "method_a", "overall_ic": .1, "overall_ir": 1},
                 {"trial_id": "trial_d", "overall_ic": .4, "overall_ir": 4}]
    result = {"metrics": {"ic_summaries": summaries}}
    exec_file = sources[bundle.execution_result_ref]
    exec_payload = json.loads(exec_file.read_text())
    exec_payload.update(result)
    exec_file.write_text(json.dumps(exec_payload))
    for name in ("method_a", "method_b", "no_match", "trial_d"):
        b = parent / "strategy_bundles" / name
        config = {"trial_id": name} if name == "trial_d" else {"synthesis_name": name, "trial_id": name}
        if name == "method_b":  # Legacy candidate with only the parent result.
            b.mkdir(parents=True)
            (b / "manifest.json").write_text(json.dumps({"rebalance_config": config, "synthesis_method": "lasso"}))
        else:
            candidate = replace(bundle, rebalance_config={**bundle.rebalance_config, **config},
                                execution_result_sha256=sha256_file(exec_file), bundle_hash="")
            write_strategy_bundle(candidate, b, source_files=sources)
    (parent / "result.json").write_text(json.dumps(result))
    before = _snapshot_tree_hashes(parent)
    runs = pa.build_synthesis_runs_payload(parent)["runs"]
    assert {r["run_id"]: (r["metrics"]["overall_ic"], r["metrics"]["overall_ir"]) for r in runs} == {
        "method_a": (.1, 1), "method_b": (.2, 2), "no_match": (None, None), "trial_d": (.4, 4),
    }
    d = pa.build_synthesis_detail_payload(parent, "method_a")
    assert d["metrics"]["overall_ic"] == .1 and d["verification_status"] == "verified"
    assert _snapshot_tree_hashes(parent) == before


def test_bad_nested_metadata_and_invalid_single_mount_id(tmp_path: Path) -> None:
    for name in ("good", "bad"):
        (d := tmp_path / name).mkdir()
        (d / "summary.json").write_text(json.dumps({"run_id": "../invalid"}))
        (d / "returns.csv").write_text("date,net_return\n2026-01-01,.01\n")
    bad = tmp_path / "bad"
    (bad / "manifest.json").write_text(json.dumps({"model_artifacts": 12, "factors": 12}))
    (bad / "model_bundle.json").write_text('{"index":12}')
    for build in (pa.build_synthesis_runs_payload, pa.build_backtest_runs_payload):
        assert {r["run_id"] for r in build(tmp_path)["runs"]} == {"good", "bad"}
        assert build(bad)["runs"][0]["run_id"] == "bad"
    assert pa.build_synthesis_detail_payload(bad, "bad")["run_id"] == "bad"
    assert pa.build_backtest_detail_payload(bad, "bad")["run_id"] == "bad"


def test_canonical_provenance_verified_and_primary_source_bound(tmp_path: Path) -> None:
    from factor_synthesis.strategy_bundle import compute_bundle_hash, verify_strategy_bundle, write_strategy_bundle
    from strategy_bundle_test_support import _make_sample_strategy_bundle

    bundle, sources = _make_sample_strategy_bundle(tmp_path)
    run = tmp_path / "run"
    bdir = run / "strategy_bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    verify_strategy_bundle(bdir)
    before = _snapshot_tree_hashes(run)
    assert pa.build_synthesis_detail_payload(run, run.name)["verification_status"] == "verified"
    assert pa.build_backtest_detail_payload(run, run.name)["verification_status"] == "verified"
    assert _snapshot_tree_hashes(run) == before
    (run / "returns.csv").write_text("date,net_return\n2023-01-04,.02\n")
    assert pa.build_backtest_detail_payload(run, run.name)["verification_status"] == "partial"
    manifest_path = bdir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Self-consistent bundle hash is not sufficient: schema validation must also pass.
    manifest.pop("slot_config_hash")
    manifest["bundle_hash"] = compute_bundle_hash(manifest)
    manifest_path.write_text(json.dumps(manifest))
    before = _snapshot_tree_hashes(run)
    for build in (pa.build_synthesis_detail_payload, pa.build_backtest_detail_payload):
        result = build(run, run.name)
        assert result["verification_status"] == "mismatch"
        assert result["provenance"]["bundle_hash_valid"] is True
    assert _snapshot_tree_hashes(run) == before


def test_named_standalone_synthesis_preserves_direct_ic(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(
        json.dumps({"synthesis_method": "lasso", "synthesis_name": "demo",
                    "overall_ic": 0.07, "overall_ir": 0.9,
                    "blend_weights": {"f1": 1.0}}))
    before = _snapshot_tree_hashes(tmp_path)
    detail = pa.build_synthesis_detail_payload(tmp_path, tmp_path.name)
    listing = pa.build_synthesis_runs_payload(tmp_path)["runs"]
    for run in (detail, listing[0]):
        assert run["metrics"]["overall_ic"] == 0.07
        assert run["metrics"]["overall_ir"] == 0.9
    assert _snapshot_tree_hashes(tmp_path) == before


@pytest.mark.parametrize(("layout", "target_id", "expected"), [
    ("standalone_metrics_trial", "run", (0.05, 0.8)),
    ("unmatched_ic_summaries", "run", (None, None)),
    ("strategy_bundles_parent_only", "cand_a", (None, None)),
])
def test_direct_ic_candidate_isolation_and_fail_closed(
    tmp_path: Path, layout: str, target_id: str, expected: tuple[float | None, float | None]
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    if layout == "standalone_metrics_trial":
        (root / "summary.json").write_text(json.dumps({
            "synthesis_method": "lasso", "trial_id": "t1",
            "metrics": {"overall_ic": 0.05, "overall_ir": 0.8}, "blend_weights": {"f1": 1.0},
        }))
    elif layout == "unmatched_ic_summaries":
        (root / "summary.json").write_text(json.dumps({
            "synthesis_method": "lasso", "synthesis_name": "demo",
            "overall_ic": 0.07, "overall_ir": 0.9, "blend_weights": {"f1": 1.0},
            "metrics": {"ic_summaries": [{"synthesis_name": "other", "overall_ic": 0.02, "overall_ir": 0.3}]},
        }))
    else:
        (root / "summary.json").write_text(json.dumps({
            "synthesis_method": "lasso", "overall_ic": 0.11, "overall_ir": 1.2,
        }))
        cand = root / "strategy_bundles" / "cand_a"
        cand.mkdir(parents=True)
        (cand / "manifest.json").write_text(json.dumps({
            "synthesis_method": "lasso", "rebalance_config": {"synthesis_name": "cand_a"},
        }))
    before = _snapshot_tree_hashes(root)
    detail = pa.build_synthesis_detail_payload(root, target_id)
    listing = [r for r in pa.build_synthesis_runs_payload(root)["runs"] if r["run_id"] == target_id]
    assert len(listing) == 1
    exp_ic, exp_ir = expected
    for run in (detail, listing[0]):
        assert run["metrics"]["overall_ic"] == (pytest.approx(exp_ic) if exp_ic is not None else None)
        assert run["metrics"]["overall_ir"] == (pytest.approx(exp_ir) if exp_ir is not None else None)
    assert _snapshot_tree_hashes(root) == before


@pytest.mark.parametrize("names", [["other"], ["demo", "demo"]])
def test_direct_ic_does_not_hide_result_candidates(tmp_path: Path, names: list[str]) -> None:
    rows = [{"synthesis_name": n, "overall_ic": 0.2 + i * 0.1,
             "overall_ir": 2 + i} for i, n in enumerate(names)]
    (tmp_path / "result.json").write_text(json.dumps({
        "metrics": {"ic_summaries": rows}}))
    (tmp_path / "summary.json").write_text(json.dumps({
        "synthesis_method": "lasso", "synthesis_name": "demo",
        "metrics": {"overall_ic": 0.07, "overall_ir": 0.9}}))
    before = _snapshot_tree_hashes(tmp_path)
    detail = pa.build_synthesis_detail_payload(tmp_path, tmp_path.name)
    listing = pa.build_synthesis_runs_payload(tmp_path)["runs"]
    for run in (detail, listing[0]):
        assert (run["metrics"]["overall_ic"],
                run["metrics"]["overall_ir"]) == (None, None)
    assert _snapshot_tree_hashes(tmp_path) == before


@pytest.mark.parametrize("names", [["other"], ["demo", "demo"]])
def test_current_candidate_list_cannot_fall_back_to_old(tmp_path: Path, names: list[str]) -> None:
    (tmp_path / "result.json").write_text(json.dumps({
        "metrics": {"ic_summaries": [
            {"synthesis_name": "demo", "overall_ic": 0.2, "overall_ir": 2}]}}))
    (tmp_path / "summary.json").write_text(json.dumps({
        "synthesis_method": "lasso", "synthesis_name": "demo",
        "metrics": {"ic_summaries": [
            {"synthesis_name": n, "overall_ic": 0.3 + i * 0.1,
             "overall_ir": 3 + i} for i, n in enumerate(names)]}}))
    before = _snapshot_tree_hashes(tmp_path)
    detail = pa.build_synthesis_detail_payload(tmp_path, tmp_path.name)
    listing = pa.build_synthesis_runs_payload(tmp_path)["runs"]
    for run in (detail, listing[0]):
        assert (run["metrics"]["overall_ic"],
                run["metrics"]["overall_ir"]) == (None, None)
    assert _snapshot_tree_hashes(tmp_path) == before


def test_nere3171_c1_dashboard_rejects_retired_v1_execution_record(tmp_path: Path, portfolio_env: dict[str, Path]) -> None:
    """NERE-3171 C1: Dashboard portfolio_adapter and API fail closed with ExecutionRecordError on retired v1 records."""
    import pyarrow.parquet as pq
    from utils.contracts.execution_record import ExecutionRecordError

    run_dir = tmp_path / "legacy_v1_run"
    rec_dir = run_dir / "execution_record"
    rec_dir.mkdir(parents=True)
    tmeta: dict[str, dict[str, str]] = {}
    for name in ("fills", "daily_positions", "equity", "costs"):
        tbl = arrow.Table.from_pylist([], schema=TABLE_SCHEMAS[name])
        p = rec_dir / f"{name}.parquet"
        pq.write_table(tbl, p)
        tmeta[name] = {"file": p.name, "sha256": sha256_file(p)}
    (rec_dir / "record.json").write_text(json.dumps({
        "schema_version": "execution_record.v1",
        "bundle_hash": "a" * 64, "signal_file_sha256": "b" * 64, "snapshot_manifest_sha256": "c" * 64,
        "backend_id": "vectorbt_native", "backend_version": "1", "backend_config_sha256": "d" * 64,
        "tables": tmeta,
    }), encoding="utf-8")

    good = tmp_path / "good"
    good.mkdir()
    (good / "returns.csv").write_text("date,net_return\n2026-01-01,.01\n2026-01-02,.01\n", encoding="utf-8")

    # Gate 1 R1 #4: healthy runs remain listable/searchable when a retired v1 run coexists.
    rows = pa.build_backtest_runs_payload(tmp_path, search="good")["runs"]
    assert [r["run_id"] for r in rows] == ["good"]
    with pytest.raises(ExecutionRecordError, match=r"execution_record\.v1 is retired.*execution_record\.v2"):
        pa.build_backtest_detail_payload(tmp_path, "legacy_v1_run")

    client = TestClient(app_mod.create_app(portfolio_env["db"], backtest_dir=tmp_path))
    assert [r["run_id"] for r in client.get("/api/backtest/runs").json()["runs"]] == ["good"]
    resp = client.get("/api/backtest/legacy_v1_run")
    assert resp.status_code == 422
    assert "execution_record.v1 is retired" in resp.json()["detail"]
    assert "execution_record.v2" in resp.json()["detail"]


@pytest.mark.parametrize(("meta", "expect_valid"), [
    ({"frequency": "1h", "calendar_id": "W_MON", "periods_per_year": 365.0 / 7.0 * 4.0}, True),
    ({"frequency": "1h", "calendar_id": "XSHG", "periods_per_year": 252.0}, False),
    ({"frequency": "1h", "calendar_id": "XSHG", "periods_per_year": 365.0 / 7.0 * 4.0}, False),
    ({"frequency": "1h", "calendar_id": "SHFE_AG", "periods_per_year": 250.0}, False),
    ({"frequency": "1h", "calendar_id": "CN_FUTURES", "periods_per_year": 250.0}, False),
    ({"frequency": "1h", "calendar_id": "CMEGlobex_Equity", "periods_per_year": 250.0}, False),
    ({"frequency": "1h", "periods_per_year": 252.0}, False),
    ({"frequency": "1h", "periods_per_year": 365.0 / 7.0 * 4.0}, False),
    ({"frequency": "1h", "calendar_id": "W_MON", "periods_per_year": 252.0}, False),
    ({"frequency": "1h", "calendar_id": "W_MON", "periods_per_year": 365.0}, False),
])
def test_nere3502_sparse_custom_intraday_periods_per_year(
    tmp_path: Path, meta: dict[str, object], expect_valid: bool,
) -> None:
    """NERE-3502 CB-6 / R1 P1-2 (I2/I5): allow sparse custom-calendar intraday ppy <= 366 while blocking standard calendars."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from utils.session_calendar import SessionCalendar

    w_mon = SessionCalendar("W_MON", "2025-01-01", "2025-12-31", custom_sessions={
        "timezone": "UTC", "weekdays": [0],
        "segments": [{"open": "09:00", "close": "13:00", "open_day_offset": 0, "close_day_offset": 0}],
    })
    provider_ppy = float(SlotDataProvider(frequency="1h").annualization_spec(calendar=w_mon)[2])
    assert provider_ppy == pytest.approx(365.0 / 7.0 * 4.0)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rets = np.array([0.002, -0.001, 0.003, 0.001], dtype=np.float64)
    timestamps = ["2025-01-06T09:00:00Z", "2025-01-06T10:00:00Z", "2025-01-06T11:00:00Z", "2025-01-06T12:00:00Z"]
    (run_dir / "returns.csv").write_text(
        "\n".join(["date,net_return"] + [f"{t},{r}" for t, r in zip(timestamps, rets)]) + "\n",
        encoding="utf-8",
    )
    payload_meta = dict(meta)
    if expect_valid:
        payload_meta["periods_per_year"] = provider_ppy
    (run_dir / "summary.json").write_text(json.dumps(payload_meta), encoding="utf-8")

    kpis = pa.build_backtest_detail_payload(tmp_path, "run")["kpis"]
    if expect_valid:
        exp_sharpe = (float(np.mean(rets)) / float(np.std(rets, ddof=1))) * math.sqrt(provider_ppy)
        exp_ann = float(np.prod(1.0 + rets)) ** (provider_ppy / len(rets)) - 1.0
        assert kpis["sharpe"] == pytest.approx(exp_sharpe, rel=0, abs=1e-12)
        assert kpis["annual_return"] == pytest.approx(exp_ann, rel=0, abs=1e-12)
        assert kpis["annualization_basis"] == "explicit:periods_per_year"
    else:
        assert kpis["sharpe"] is None and kpis["annual_return"] is None
        assert kpis["annualization_basis"] == "frequency_mismatch:explicit_periods_per_year_daily_on_intraday"


@pytest.mark.parametrize(("case_id", "csv_text", "expected_eq", "expected_bm", "expected_basis_sub"), [
    (
        "c1_leading_nan_return_mode",
        "date,net_return,benchmark_return\n2026-01-01,0.02,\n2026-01-02,0.01,0.10\n2026-01-03,0.03,0.20\n",
        [1.02, 1.0302, 1.061106],
        [None, 1.0302, 1.0302 * 1.20],
        "late_benchmark_aligned_at_first_observation",
    ),
    (
        "c1_leading_nan_nav_mode",
        "date,nav,benchmark_return\n2026-01-01,100,\n2026-01-02,110,0.10\n2026-01-03,121,0.20\n",
        [1.0, 1.1, 1.21],
        [None, 1.1, 1.1 * 1.20],
        "late_benchmark_aligned_at_first_observation",
    ),
    (
        "c2_leading_nan_and_internal_gap",
        "date,net_return,benchmark_return\n"
        "2026-01-01,0.02,\n2026-01-02,0.01,0.05\n2026-01-03,0.03,0.10\n2026-01-04,-0.01,\n2026-01-05,0.02,0.02\n",
        [1.02, 1.0302, 1.061106, 1.05049494, 1.0715048388],
        [None, 1.0302, 1.0302 * 1.10, None, None],
        "late_benchmark_aligned_at_first_observation",
    ),
    (
        "c2_multi_leading_nan_single_valid_before_gap",
        "date,net_return,benchmark_return\n"
        "2026-01-01,0.05,\n2026-01-02,0.10,NaN\n2026-01-03,0.02,0.04\n2026-01-04,0.01,inf\n2026-01-05,0.03,0.08\n",
        [1.05, 1.155, 1.1781, 1.189881, 1.22557743],
        [None, None, 1.1781, None, None],
        "late_benchmark_aligned_at_first_observation",
    ),
    (
        "c4_anchor_zero_return_mode",
        "date,net_return,benchmark_return\n2026-01-01,0.02,0.10\n2026-01-02,0.01,0.20\n",
        [1.02, 1.0302],
        [1.10, 1.32],
        "unit_initial_capital; strategy and benchmark returns compounded from pre-bar capital = 1",
    ),
    (
        "c4_anchor_zero_nav_mode",
        "date,nav,benchmark_return\n2026-01-01,100,0.10\n2026-01-02,110,0.20\n",
        [1.0, 1.1],
        [1.0, 1.2],
        "observed_common_anchor; strategy NAV and benchmark returns aligned to 1 at first common observation",
    ),
])
def test_nere3610_benchmark_return_late_anchor_and_gap(
    tmp_path: Path,
    case_id: str,
    csv_text: str,
    expected_eq: list[float],
    expected_bm: list[float | None],
    expected_basis_sub: str,
) -> None:
    """NERE-3610 C1/C2/C4: late benchmark_return anchors at first finite bar, preserves prefix and internal gap truncation."""
    run_dir = tmp_path / case_id
    run_dir.mkdir()
    (run_dir / "returns.csv").write_text(csv_text, encoding="utf-8")
    detail = pa.build_backtest_detail_payload(tmp_path, case_id)
    summary = pa.build_backtest_runs_payload(tmp_path)["runs"][0]

    assert detail["has_benchmark"] is True and summary["has_benchmark"] is True
    assert detail["series"]["equity"] == pytest.approx(expected_eq, rel=1e-12, abs=1e-12)
    bm = detail["series"]["benchmark"]
    assert bm is not None and len(bm) == len(expected_bm)
    for got, exp in zip(bm, expected_bm, strict=True):
        if exp is None:
            assert got is None
        else:
            assert got == pytest.approx(exp, rel=1e-12, abs=1e-12)
    assert expected_basis_sub in detail["normalization_basis"]
    assert detail["normalization_basis"] == summary["normalization_basis"]


@pytest.mark.parametrize(("case_id", "csv_text", "expected_reason"), [
    (
        "c3_zero_strategy_equity_at_anchor",
        "date,net_return,benchmark_return\n2026-01-01,0.10,\n2026-01-02,-1.0,0.05\n2026-01-03,0.10,0.02\n",
        "strategy equity at first valid benchmark bar is non-positive",
    ),
    (
        "c3_negative_strategy_equity_at_anchor",
        "date,net_return,benchmark_return\n2026-01-01,0.10,\n2026-01-02,-1.5,0.05\n2026-01-03,0.10,0.02\n",
        "strategy equity at first valid benchmark bar is non-positive",
    ),
    (
        "c3_zero_benchmark_anchor_return",
        "date,net_return,benchmark_return\n2026-01-01,0.02,\n2026-01-02,0.01,-1.0\n2026-01-03,0.03,0.20\n",
        "benchmark return anchor is non-positive",
    ),
    (
        "c3_negative_benchmark_anchor_return",
        "date,net_return,benchmark_return\n2026-01-01,0.02,\n2026-01-02,0.01,-1.5\n2026-01-03,0.03,0.20\n",
        "benchmark return anchor is non-positive",
    ),
])
def test_nere3610_c3_late_benchmark_return_non_positive_anchor_guards(
    tmp_path: Path,
    case_id: str,
    csv_text: str,
    expected_reason: str,
) -> None:
    """NERE-3610 C3: omit benchmark safely without inf/NaN when strategy equity or benchmark anchor is non-positive."""
    run_dir = tmp_path / case_id
    run_dir.mkdir()
    (run_dir / "returns.csv").write_text(csv_text, encoding="utf-8")
    detail = pa.build_backtest_detail_payload(tmp_path, case_id)
    assert detail["has_benchmark"] is False
    assert detail["series"]["benchmark"] is None
    assert "benchmark omitted" in detail["normalization_basis"]
    assert expected_reason in detail["normalization_basis"]
    json.dumps(detail, allow_nan=False)


def test_nere3610_i2_unsorted_holiday_calendar_and_prefix_invariance(tmp_path: Path) -> None:
    """NERE-3610 I2: late benchmark_return aligns to sorted non-contiguous trading dates without ghost bars or history rebase."""
    run_dir = tmp_path / "calendar_late_bm"
    run_dir.mkdir()
    f = run_dir / "returns.csv"
    # Non-contiguous trading dates skipping 2026-01-01 holiday and 2026-01-03..04 weekend, given unsorted.
    prefix_rows = [
        "2026-01-02,0.02,",
        "2025-12-31,0.01,",
    ]
    f.write_text("date,net_return,benchmark_return\n" + "\n".join(prefix_rows) + "\n", encoding="utf-8")
    base = pa.build_backtest_detail_payload(tmp_path, "calendar_late_bm", brush_end="2026-01-02")

    for fut_ret, fut_bm in (("0.05", "0.20"), ("-0.40", "-0.15")):
        unsorted_full = [
            "date,net_return,benchmark_return",
            f"2026-01-06,{fut_ret},{fut_bm}",
            "2026-01-02,0.02,",
            "2026-01-05,0.03,0.10",
            "2025-12-31,0.01,",
        ]
        f.write_text("\n".join(unsorted_full) + "\n", encoding="utf-8")
        full = pa.build_backtest_detail_payload(tmp_path, "calendar_late_bm", brush_end="2026-01-02")
        s = full["series"]
        assert s["timestamps"] == ["2025-12-31", "2026-01-02", "2026-01-05", "2026-01-06"]
        assert s["equity"][:2] == pytest.approx(base["series"]["equity"], rel=1e-12, abs=1e-12)
        assert full["brush_summary"] == base["brush_summary"]
        assert s["benchmark"][:2] == [None, None]
        assert s["benchmark"][2] == pytest.approx(s["equity"][2], rel=1e-12, abs=1e-12)
        assert s["benchmark"][3] == pytest.approx(s["equity"][2] * (1.0 + float(fut_bm)), rel=1e-12, abs=1e-12)
        assert full["has_benchmark"] is True
        assert "late_benchmark_aligned_at_first_observation" in full["normalization_basis"]
