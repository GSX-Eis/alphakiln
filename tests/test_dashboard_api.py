"""API, static SPA security, and CLI tests for the AlphaKiln FastAPI dashboard."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

import duckdb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dashboard_test_helpers import (
    create_bar_evaluation_tables,
    create_daily_legacy_results,
    create_factor_values,
    insert_cross_section_rows,
    insert_ic_rows,
    insert_quantile_rows,
    insert_run_row,
    insert_split_metrics,
    seed_v2_run,
)
from tools.dashboard import app as app_mod, cli as cli_mod


@pytest.fixture(scope="module")
def api_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("dash_api")
    rich_db, daily_db, empty_db = root / "rich.duckdb", root / "daily.duckdb", root / "empty.duckdb"
    with duckdb.connect(str(rich_db)) as conn:
        create_bar_evaluation_tables(conn)
        seed_v2_run(conn, root, identity_hash="h_pass_" + "0" * 57, factor_id="alpha_pass", slot_id="slot_a", cal_status="calibrated_pass", sig_usable=True, significant=True, train_ic=0.12, oos_ic=0.09)
        seed_v2_run(conn, root, identity_hash="h_uncal_" + "1" * 56, factor_id="alpha_uncal", slot_id="slot_a", cal_status="uncalibrated", sig_usable=False, significant=True, train_ic=0.08, oos_ic=0.04)
        seed_v2_run(conn, root, identity_hash="h_fail_" + "2" * 57, factor_id="alpha_fail", slot_id="slot_b", cal_status="calibrated_fail", sig_usable=False, significant=False, train_ic=0.03, oos_ic=-0.01)
        rng = np.random.default_rng(11)
        create_factor_values(
            conn,
            [(dt.date(2026, 12, d + 1), f"S{s}", fn, float(rng.normal())) for d in range(8) for s in range(3) for fn in ("alpha_pass", "alpha_uncal", "alpha_fail")],
        )
    with duckdb.connect(str(daily_db)) as conn:
        create_daily_legacy_results(
            conn,
            [(fn, dt.date(2026, 12, d), "A0", 1, (d % 3) + 1, 0.04 * (i + 1) + 0.01 * d, 1.1, 0.02 * ((d % 3) + 1)) for d in range(1, 6) for i, fn in enumerate(("d_a", "d_b"))],
        )
    with duckdb.connect(str(empty_db)) as conn:
        create_bar_evaluation_tables(conn)
    return {"root": root, "rich": rich_db, "daily": daily_db, "empty": empty_db}


@pytest.fixture(scope="module")
def static_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("dash_static")
    static_dir = root / "static"
    assets_dir = static_dir / "assets"
    assets_dir.mkdir(parents=True)
    outside = root / "secret.txt"
    outside.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
    (static_dir / "index.html").write_text("<html><body>AlphaKiln SPA</body></html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
    (static_dir / "leak.txt").symlink_to(outside)
    (assets_dir / "leak.js").symlink_to(outside)
    return {"static_dir": static_dir, "outside": outside, "unbuilt_dir": root / "unbuilt"}


def test_c1_c5_all_endpoints_readonly_headers_and_provenance(api_dbs: dict[str, Path], static_fixture: dict[str, Path]) -> None:
    db = api_dbs["rich"]
    before_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    pass_id, uncal_id = "h_pass_" + "0" * 57, "h_uncal_" + "1" * 56
    client = TestClient(app_mod.create_app(db, static_dir=static_fixture["unbuilt_dir"]))

    endpoints = [
        ("/api/health", {}),
        ("/api/factor-space", {"slot_id": "slot_a", "frequency": "5min", "analysis_mode": "cross_sectional", "split": "train", "calibration_status": "calibrated_pass", "calendar_id": "XNYS", "search": "alpha", "limit": 1, "offset": 0}),
        ("/api/factors/correlation", {"slot_id": "slot_a", "ids": f"{pass_id},{uncal_id}", "max_factors": 10}),
        ("/api/factors/compare", {"ids": f"{pass_id},{uncal_id}", "split": "train"}),
        (f"/api/factors/{pass_id}/tearsheet", {"split": "train", "horizon_bars": 1, "brush_start": "2026-12-01T14:35:00Z", "brush_end": "2026-12-01T15:00:00Z", "rolling_window": 5}),
        (f"/api/runs/{pass_id}/provenance", {}),
    ]
    for path, params in endpoints:
        resp = client.get(path, params=params)
        assert resp.status_code == 200, (path, resp.text)
        assert resp.headers.get("cache-control") == "no-store"
        assert resp.headers.get("x-content-type-options") == "nosniff"
        json.dumps(resp.json(), allow_nan=False)

    space = client.get("/api/factor-space", params={"limit": 1, "offset": 1}).json()
    assert space["total_count"] == 3 and len(space["factors"]) == 1
    corr_trunc = client.get("/api/factors/correlation", params={"max_factors": 2}).json()
    assert corr_trunc["truncated"] is True and corr_trunc["total_candidates"] == 3 and corr_trunc["max_factors"] == 2 and corr_trunc["truncation_note"]
    assert client.get("/api/factors/compare", params=[("ids", pass_id), ("ids", uncal_id)]).status_code == 200
    ts = client.get(f"/api/factors/{pass_id}/tearsheet", params={"rolling_window": 5, "brush_start": "2026-12-01T14:35:00Z", "brush_end": "2026-12-01T15:00:00Z"}).json()
    assert ts["ic_series"]["brush_summary"]["is_brushed"] is True and ts["exclusions"]["exclusion_scope"] == "5min / H=1 / overall"
    prov = client.get(f"/api/runs/{pass_id}/provenance").json()
    assert {k: v["status"] for k, v in prov["artifacts"].items()} == {
        "summary": "verified", "per_bar_labels": "mismatch", "ic_by_horizon": "missing", "quantile_stats": "verified",
    }
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before_sha
    duckdb.connect(str(db), read_only=False).close()


def test_c2_readonly_methods_and_input_validation(api_dbs: dict[str, Path], tmp_path: Path) -> None:
    app = app_mod.create_app(api_dbs["rich"])
    for route in app.routes:
        methods = getattr(route, "methods", None) or set()
        assert not (methods & {"POST", "PUT", "PATCH", "DELETE"})

    client = TestClient(app)
    for method, url in (
        ("POST", "/api/factor-space"),
        ("PUT", "/api/factor-space"),
        ("PATCH", "/api/health"),
        ("DELETE", "/api/health"),
        ("POST", "/anything"),
    ):
        resp = client.request(method, url)
        assert resp.status_code == 405
        assert resp.headers.get("x-content-type-options") == "nosniff"

    bad_requests = [
        ("/api/factors/compare", None),
        ("/api/factors/compare?ids=", None),
        ("/api/factors/compare?ids=a,b,c,d,e,f", None),
        ("/api/factors/alpha_pass/tearsheet?rolling_window=0", None),
        ("/api/factors/alpha_pass/tearsheet?rolling_window=366", None),
        ("/api/factors/alpha_pass/tearsheet?brush_start=not-a-timestamp", None),
        ("/api/factors/correlation?max_factors=999", None),
        ("/api/factors/correlation?max_factors=51", None),
        ("/api/factors/correlation?max_factors=0", None),
        ("/api/factors/correlation?ids=", None),
        ("/api/factor-space?limit=0", None),
        ("/api/factor-space?offset=-1", None),
    ]
    for url, _ in bad_requests:
        resp = client.get(url)
        assert resp.status_code in (400, 422), (url, resp.status_code, resp.text)
        assert "Traceback" not in resp.text

    for valid_rw in (253, 365):
        ok_resp = client.get(f"/api/factors/alpha_pass/tearsheet?rolling_window={valid_rw}")
        assert ok_resp.status_code == 200
        assert ok_resp.json()["ic_series"]["rolling_window"] == valid_rw

    assert client.get("/api/runs/unknown_hash/provenance").status_code == 404
    assert client.get("/api/factors/unknown_factor/tearsheet").status_code == 404
    assert client.get("/api/nonexistent").status_code == 404
    assert client.get("/api/harness/overview").status_code == 404
    health = client.get("/api/health").json()
    assert not any(k.startswith("harness_") for k in health)

    sqlite_file = tmp_path / "bad.sqlite"
    sqlite_file.write_bytes(b"SQLite format 3\x00" + b"\x00" * 32)
    bad_client = TestClient(app_mod.create_app(sqlite_file))
    bad_resp = bad_client.get("/api/health")
    assert bad_resp.status_code in (400, 422)
    assert "Traceback" not in bad_resp.text


@pytest.mark.parametrize(
    ("field", "value"),
    [(field, val) for field in ("brush_start", "brush_end") for val in ("NaT", "nat", "nan", "", "   ")],
)
def test_c2_reject_missing_brush_timestamp(api_dbs: dict[str, Path], field: str, value: str) -> None:
    client = TestClient(app_mod.create_app(api_dbs["rich"]))
    resp = client.get("/api/factors/alpha_pass/tearsheet", params={field: value})
    assert resp.status_code in (400, 422)
    assert "detail" in resp.json() and "Traceback" not in resp.text

    single_sided = client.get("/api/factors/alpha_pass/tearsheet", params={field: "2026-12-01T14:40:00Z"})
    assert single_sided.status_code == 200 and single_sided.json()["ic_series"]["brush_summary"]["is_brushed"] is True


def test_c3_static_spa_hosting_503_and_traversal_defense(
    api_dbs: dict[str, Path], static_fixture: dict[str, Path],
) -> None:
    unbuilt_client = TestClient(app_mod.create_app(api_dbs["rich"], static_dir=static_fixture["unbuilt_dir"]))
    unbuilt_root = unbuilt_client.get("/")
    assert unbuilt_root.status_code == 503
    unbuilt_detail = unbuilt_root.json()["detail"]
    assert "tools/dashboard/frontend" not in unbuilt_detail
    assert "pre-built" in unbuilt_detail and "tools/dashboard/static" in unbuilt_detail
    assert unbuilt_client.get("/assets/app.js").status_code == 503
    assert unbuilt_client.get("/api/health").status_code == 200

    app = app_mod.create_app(api_dbs["rich"], static_dir=static_fixture["static_dir"])
    client = TestClient(app)
    root_resp = client.get("/")
    assert root_resp.status_code == 200 and "AlphaKiln SPA" in root_resp.text
    assert root_resp.headers.get("x-content-type-options") == "nosniff"
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/factor-space").status_code == 200
    assert client.get("/assets/missing.js").status_code == 404

    for attack_path in (
        "/../../etc/passwd",
        "/assets/%2e%2e/secret.txt",
        "/assets/..%2fsecret.txt",
        "/%2e%2e/secret.txt",
        "/leak.txt",
        "/assets/leak.js",
    ):
        resp = client.get(attack_path)
        assert resp.status_code in (403, 404), (attack_path, resp.status_code, resp.text)
        assert "TOP_SECRET_OUTSIDE" not in resp.text

    fake_request = type("Req", (), {"scope": {"raw_path": b"/../../etc/passwd"}, "url": type("U", (), {"path": "/../../etc/passwd"})()})()
    raw_resp = app_mod._serve_static(static_fixture["static_dir"].resolve(), fake_request, "../../etc/passwd")
    assert raw_resp.status_code == 403


def test_c4_multisource_compatibility_and_zero_side_effect_import(
    api_dbs: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(duckdb, "connect", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("DB touched on import")))
    for mod in (app_mod, cli_mod):
        importlib.reload(mod)

    monkeypatch.undo()
    missing_db = tmp_path / "does_not_exist.duckdb"
    missing_health = TestClient(app_mod.create_app(missing_db)).get("/api/health")
    assert missing_health.status_code == 200 and missing_health.json()["db_exists"] is False

    for db_key in ("daily", "empty"):
        client = TestClient(app_mod.create_app(api_dbs[db_key]))
        for ep in ("/api/health", "/api/factor-space", "/api/factors/correlation"):
            resp = client.get(ep)
            assert resp.status_code == 200, (db_key, ep, resp.text)
            json.dumps(resp.json(), allow_nan=False)


def test_cli_resolution_check_only_and_loopback_defaults(
    api_dbs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    db = api_dbs["rich"]
    assert cli_mod.resolve_results_db_path(str(db), environ={cli_mod.RESULTS_DB_ENV_VAR: "/wrong.duckdb"}) == db.resolve()
    assert cli_mod.resolve_results_db_path(None, environ={cli_mod.RESULTS_DB_ENV_VAR: str(db)}) == db.resolve()
    with pytest.raises(ValueError):
        cli_mod.resolve_results_db_path(None, environ={})

    before_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    rc = cli_mod.main(["--results-db", str(db), "--check-only"], environ={})
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["db_exists"] is True and out["run_count"] == 3 and out["host"] == "127.0.0.1" and out["port"] == 8765
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before_sha

    assert cli_mod.main(["--results-db", str(tmp_path / "missing.duckdb"), "--check-only"], environ={}) == 1
    assert cli_mod.main(["--results-db", str(db), "--port", "0"], environ={}) == 2

    served: dict[str, object] = {}
    opened_urls: list[str] = []
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port, log_level: served.update(host=host, port=port, title=app.title))

    class _FakeTimer:
        def __init__(self, _delay: float, fn, args=()):
            self.fn, self.args = fn, args
            self.daemon = False
        def start(self) -> None:
            opened_urls.extend(self.args)

    monkeypatch.setattr(cli_mod.threading, "Timer", _FakeTimer)
    assert cli_mod.main(["--results-db", str(db), "--no-open"], environ={}) == 0
    assert served == {"host": "127.0.0.1", "port": 8765, "title": "AlphaKiln Dashboard"} and opened_urls == []

    monkeypatch.setattr(cli_mod.webbrowser, "open", lambda u: True)
    assert cli_mod.main([], environ={cli_mod.RESULTS_DB_ENV_VAR: str(db)}) == 0
    assert opened_urls == ["http://127.0.0.1:8765/"]

    proc = subprocess.run(
        [sys.executable, "-m", "tools.dashboard", "--results-db", str(db), "--check-only"],
        capture_output=True, text=True, check=False, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["run_count"] == 3

    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(["--results-db", str(db), "--harness-root", str(tmp_path), "--check-only"], environ={})
    assert exc_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_cb2_cb4_cb5_cb6_api_contracts(tmp_path: Path) -> None:
    db = tmp_path / "api_g2.duckdb"
    h_bh = "h_api_bh_" + "8" * 55
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(
            conn, identity_hash=h_bh, factor_id="f_api", slot_id="slot_a", exclusion_summary={"nan_factor": 3},
            split_config={"train": {"train_end": "2026-12-01T14:40:00Z", "oos_start": "2026-12-01T14:45:00Z"}},
            trial_ledger={"method": "bh", "alpha": 0.05, "best": ["f_api", 2], "candidates": []},
        )
        m_train = {
            "grid_start_utc": "2026-12-01T14:30:00Z", "grid_end_utc": "2026-12-01T14:40:00Z",
            "buckets": {"1": {"mean": -1.0, "n_times": 10}, "5": {"mean": 1.0, "n_times": 10}},
            "direction_by_bucket": {"1": {"up_count": 2, "denominator": 10}, "5": {"up_count": 10, "denominator": 10}},
            "spread": {"mean": 1.0, "n_times": 10}, "direction": {"accuracy": 0.6, "hits": 12, "denominator": 20},
            "non_overlapping_ic": {"0": {"spearman_ic": 0.0}, "1": {"spearman_ic": 0.2}},
        }
        insert_split_metrics(conn, [{
            "identity_hash": h_bh, "row_index": 0, "split": "train", "horizon_bars": 2, "split_purged_count": 2,
            "ic": 0.12, "n_observations": 30, "calibration_status": "calibrated_pass",
            "significance_interpretation_usable": True, "p_value": 0.005, "adjusted_p_value": 0.01,
            "inference_adjusted_p_value": 0.03, "significant": True, "metrics_json": m_train,
        }])
        insert_cross_section_rows(conn, identity_hash=h_bh, horizon_bars=2,
                                  values=[0.1 if t < 3 else 0.9 for t in range(5)], total_count=10, valid_count=10, excluded_count=0)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    client = TestClient(app_mod.create_app(db))
    fs = client.get("/api/factor-space", params={"split": "train"}).json()
    assert fs["funnel"]["calibrated_significant"] == 1 and fs["funnel"]["holm_significant"] == 0
    f0 = fs["factors"][0]
    assert f0["multiple_testing_method"] == "bh" and f0["sparkline_scope"] == "full_sample" and f0["sparkline"] == [0.1, 0.1, 0.1, 0.9, 0.9]
    assert f0["quick_quantile_spread"] == pytest.approx(1.0) and f0["quick_spread_method"] == "paired_spread"
    assert f0["quick_hit_rate"] == pytest.approx(0.6) and f0["quick_hit_rate_basis"] == "conditional_direction_accuracy"

    cmp_pay = client.get("/api/factors/compare", params={"ids": h_bh, "split": "train"}).json()
    assert cmp_pay["factors"][0]["ic_decay"][0]["inference_adjusted_p_value"] == pytest.approx(0.03)
    assert cmp_pay["factors"][0]["ic_decay"][0]["significance_interpretation_usable"] is True

    ts = client.get(f"/api/factors/{h_bh}/tearsheet", params={"split": "train", "rolling_window": 4}).json()
    assert ts["quantiles"]["spread_top_minus_bottom"] == pytest.approx(1.0) and ts["quantiles"]["spread_method"] == "paired_spread"
    assert ts["quantiles"]["hit_rate"] == pytest.approx(0.6) and ts["quantiles"]["hit_rate_basis"] == "conditional_direction_accuracy"
    assert ts["ic_horizon_decay"][0]["non_overlapping_ic"] == 0.0
    assert ts["ic_series"]["rolling_window"] == 4 and ts["ic_series"]["series_scope"] == "full_sample"
    assert ts["exclusions"]["exclusion_scope"] == "full_run"
    assert ts["splits"][0]["window_start_utc"] == "2026-12-01T14:30:00Z" and ts["splits"][0]["window_end_utc"] == "2026-12-01T14:40:00Z"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_nere2342_c6_pools_pagination_sorting_and_structured_errors(tmp_path: Path) -> None:
    db = tmp_path / "multipool.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(conn, [
            ("F1_syn_pool_a", dt.date(2026, 12, d), "A0", 1, None, 0.05 + 0.01 * d, 1.0, 0.01) for d in range(1, 5)
        ] + [
            ("F2_syn_pool_a", dt.date(2026, 12, d), "A0", 1, None, 0.10 + 0.01 * d, 2.0, 0.02) for d in range(1, 5)
        ] + [
            ("F3_syn_pool_b", dt.date(2026, 12, d), "A0", 1, None, 0.03 * d, 0.8, 0.01) for d in range(1, 5)
        ] + [
            ("SYNTH_ONLY", dt.date(2026, 12, d), "A0", 1, None, 0.01 * d, 0.5, 0.01) for d in range(1, 5)
        ])
        conn.execute("CREATE TABLE monthly_pool_results (pool_type VARCHAR)")
        conn.execute("INSERT INTO monthly_pool_results VALUES ('syn_pool_a'), ('syn_pool_b')")

    client = TestClient(app_mod.create_app(db))
    pools = client.get("/api/pools").json()
    assert pools["total_factors"] == 4 and pools["data_source_mode"] == "daily_legacy"
    assert [p["id"] for p in pools["pools"]] == ["syn_pool_a", "syn_pool_b", "__synthesis_benchmark__"]
    assert pools["pools"][-1]["is_synthesis_group"] is True and pools["pools"][-1]["label"] == "Synthesis & Benchmark"

    for bad_url, params in (
        ("/api/factor-space", None),
        ("/api/factors/correlation", None),
        ("/api/factor-space", {"pool": "syn_pool_a", "sort_by": "bad_col"}),
        ("/api/factor-space", {"pool": "syn_pool_a", "limit": 501}),
        ("/api/factors/compare", {"ids": "daily:F1_syn_pool_a,daily:F3_syn_pool_b", "pool": "syn_pool_a"}),
        ("/api/factors/daily:F3_syn_pool_b/tearsheet", {"pool": "syn_pool_a"}),
    ):
        resp = client.get(bad_url, params=params)
        assert resp.status_code == 422, (bad_url, params, resp.text)
        body = resp.json()
        assert "detail" in body and body.get("error_code") and "Traceback" not in resp.text

    fs = client.get("/api/factor-space", params={"pool": "syn_pool_a", "sort_by": "rank_ic", "sort_dir": "desc", "limit": 1, "offset": 0}).json()
    assert fs["pool"] == "syn_pool_a" and fs["total_count"] == 2 and fs["limit"] == 1 and fs["pca_meta"]["basis_mode"] == "deferred"
    assert fs["factors"][0]["display_name"] == "F2" and fs["factors"][0]["pool"] == "syn_pool_a" and fs["factors"][0]["pca"] == {"x": None, "y": None, "cluster_id": None}
    corr = client.get("/api/factors/correlation", params={"pool": "syn_pool_a", "max_factors": 2}).json()
    assert corr["pool"] == "syn_pool_a" and corr["pca_meta"]["included_count"] == 2 and set(corr["pca_points"]) == set(corr["factor_ids"])
    assert client.get("/api/factors/daily:F1_syn_pool_a/tearsheet", params={"pool": "syn_pool_a"}).status_code == 200
    assert "_load_daily_legacy(" not in Path(app_mod.adapter.__file__).read_text(encoding="utf-8")


def test_nere2343_api_correlation_concurrent_singleflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    db = tmp_path / "api_sf.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(
            conn,
            [(f"F{i}_syn_pool_a", dt.date(2026, 12, d), "S1", 1, None, 0.05 * (i + 1) + 0.01 * d, 1.0, 0.01) for i in range(3) for d in range(1, 6)]
            + [("G0_syn_pool_b", dt.date(2026, 12, d), "S1", 1, None, 0.1 * d, 1.0, 0.01) for d in range(1, 6)],
        )
        conn.execute("CREATE TABLE monthly_pool_results (pool_type VARCHAR)")
        conn.execute("INSERT INTO monthly_pool_results VALUES ('syn_pool_a'), ('syn_pool_b')")

    app_mod.adapter._clear_snapshot_cache()
    calls, orig_core, lock = 0, app_mod.adapter._compute_correlation_core, threading.Lock()

    def _counting_core(snap, factors):
        nonlocal calls
        time.sleep(0.05)
        with lock:
            calls += 1
        return orig_core(snap, factors)

    monkeypatch.setattr(app_mod.adapter, "_compute_correlation_core", _counting_core)
    client = TestClient(app_mod.create_app(db))
    barrier, resps = threading.Barrier(8), [None] * 8

    def _worker(idx: int) -> None:
        barrier.wait(timeout=5)
        resps[idx] = client.get("/api/factors/correlation", params={"pool": "syn_pool_a"})

    threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(8)]
    for t in threads: t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()
    assert calls == 1 and all(r is not None and r.status_code == 200 for r in resps)
    bodies = [r.json() for r in resps]
    assert all(b == bodies[0] and b["pool"] == "syn_pool_a" for b in bodies)


def test_nere2344_api_holm_only_filtering_and_factor_meta(tmp_path: Path) -> None:
    db = tmp_path / "api_holm.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for idx, (fid, oos_ic, sig) in enumerate((("a", 0.09, False), ("b", 0.06, True), ("c", 0.03, False))):
            hid = f"h_{fid}_" + str(idx) * 60
            insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_a",
                           data_identity={"db_id": "test_db", "pool_name": "syn_pool_a"},
                           exclusion_summary={"total_excluded": 0},
                           artifacts=dict.fromkeys(("summary", "per_bar_labels", "ic_by_horizon", "quantile_stats"), ("", "")),
                           trial_ledger={"method": "holm", "alpha": 0.05, "candidates": []})
            insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "oos", "split_purged_count": 2,
                                         "ic": oos_ic, "n_observations": 80, "interval_lower": 0.01, "interval_upper": 0.12,
                                         "calibration_status": "calibrated_pass", "significance_interpretation_usable": True,
                                         "p_value": 0.004 if sig else 0.25, "adjusted_p_value": 0.01 if sig else 0.4,
                                         "inference_adjusted_p_value": 0.01 if sig else 0.4, "significant": sig}])
            insert_cross_section_rows(conn, identity_hash=hid, values=[oos_ic + 0.005 * t for t in range(6)])

    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    all_pass = client.get("/api/factor-space", params={"pool": "syn_pool_a", "calibration_status": "calibrated_pass", "limit": 1, "offset": 0}).json()
    assert all_pass["total_count"] == 3 and all_pass["factors"][0]["factor_id"] == "a"

    sig_space = client.get("/api/factor-space", params={"pool": "syn_pool_a", "calibration_status": "calibrated_pass", "holm_only": 1, "limit": 1, "offset": 0}).json()
    assert sig_space["total_count"] == 1 and sig_space["funnel"]["total"] == 1 and len(sig_space["factors"]) == 1
    assert sig_space["factors"][0]["factor_id"] == "b"

    sig_corr = client.get("/api/factors/correlation", params={"pool": "syn_pool_a", "calibration_status": "calibrated_pass", "holm_only": 1}).json()
    assert sig_corr["factor_ids"] == ["h_b_" + "1" * 60] and sig_corr["mode"] == "single_factor_degraded"

    full_corr = client.get("/api/factors/correlation", params={"pool": "syn_pool_a", "calibration_status": "calibrated_pass"}).json()
    assert len(full_corr["factor_ids"]) == 3
    hid_a = "h_a_" + "0" * 60
    assert set(full_corr["pca_points"][hid_a]) == {"x", "y", "cluster_id"}
    assert full_corr["factor_meta"][hid_a]["display_name"] == "a"
    assert full_corr["factor_meta"][hid_a]["calibration_status"] == "calibrated_pass"
    assert full_corr["factor_meta"][hid_a]["rank_ic"] == pytest.approx(0.09)

    daily_db = tmp_path / "daily_holm.duckdb"
    with duckdb.connect(str(daily_db)) as conn:
        create_daily_legacy_results(conn, [("F1_syn_pool_a", dt.date(2026, 12, d), "A0", 1, None, 0.05, 1.0, None) for d in range(1, 5)])
    daily_client = TestClient(app_mod.create_app(daily_db))
    d_res = daily_client.get("/api/factor-space", params={"holm_only": 1}).json()
    assert d_res["total_count"] == 0 and d_res["factors"] == []


def test_nere2391_api_bar_multipool_shared_id_and_inf_adj_p_sort(tmp_path: Path) -> None:
    db = tmp_path / "api_bar_multipool.duckdb"
    h_west_shared = "h_api_w_shared_" + "1" * 49
    h_west_only = "h_api_w_only_" + "2" * 51
    h_east_shared = "h_api_e_shared_" + "3" * 49
    h_east_usable = "h_api_e_usable_" + "4" * 49
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid, fid, pool_name, ic, usable, inf_p in (
            (h_west_shared, "shared", "west", 0.05, False, 0.001),
            (h_west_only, "west_only", "west", 0.09, True, 0.02),
            (h_east_shared, "shared", "east", 0.22, False, 0.001),
            (h_east_usable, "east_usable", "east", 0.14, True, 0.05),
        ):
            insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_m", config_hash=f"cfg_{hid[:10]}",
                           data_identity={"pool_name": pool_name})
            insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "oos", "ic": ic,
                                         "n_observations": 40, "calibration_status": "calibrated_pass" if usable else "uncalibrated",
                                         "significance_interpretation_usable": usable, "inference_adjusted_p_value": inf_p, "significant": usable}])
            insert_cross_section_rows(conn, identity_hash=hid, values=[ic + 0.001 * t for t in range(5)])

    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    pools = client.get("/api/pools").json()
    assert {p["id"] for p in pools["pools"]} == {"west", "east"}

    page1 = client.get("/api/factor-space", params={"pool": "east", "sort_by": "inf_adj_p", "sort_dir": "asc", "limit": 1, "offset": 0}).json()
    page2 = client.get("/api/factor-space", params={"pool": "east", "sort_by": "inf_adj_p", "sort_dir": "asc", "limit": 1, "offset": 1}).json()
    assert page1["factors"][0]["id"] == h_east_usable and page2["factors"][0]["id"] == h_east_shared

    ts_ok = client.get("/api/factors/shared/tearsheet", params={"pool": "east"})
    assert ts_ok.status_code == 200 and ts_ok.json()["header"]["id"] == h_east_shared
    cmp_ok = client.get("/api/factors/compare", params={"ids": "shared", "pool": "east"})
    assert cmp_ok.status_code == 200 and cmp_ok.json()["factors"][0]["id"] == h_east_shared

    for path, params, code, err_code in (
        (f"/api/factors/{h_west_shared}/tearsheet", {"pool": "east"}, 422, "pool_mismatch"),
        ("/api/factors/compare", {"ids": h_west_shared, "pool": "east"}, 422, "pool_mismatch"),
        ("/api/factors/west_only/tearsheet", {"pool": "east"}, 422, "pool_mismatch"),
        ("/api/factors/missing_xyz/tearsheet", {"pool": "east"}, 404, "unknown_factor"),
    ):
        resp = client.get(path, params=params)
        assert resp.status_code == code and resp.json().get("error_code") == err_code


def _insert_pm_rows(conn: duckdb.DuckDBPyConnection, rows: list[dict[str, object]]) -> None:
    from backtest_and_analysis.bar_evaluation.schema import _PORTFOLIO_TABLE, _PORTFOLIO_TABLE_COLUMNS

    placeholders = ", ".join(["?"] * len(_PORTFOLIO_TABLE_COLUMNS))
    conn.executemany(
        f"INSERT INTO {_PORTFOLIO_TABLE} ({', '.join(_PORTFOLIO_TABLE_COLUMNS)}) VALUES ({placeholders})",
        [tuple(r.get(col) for col in _PORTFOLIO_TABLE_COLUMNS) for r in rows],
    )


def test_nere2441_tearsheet_portfolio_metrics_and_legacy_compat(tmp_path: Path) -> None:
    db = tmp_path / "pm_api.duckdb"
    h_cs = "h_pm_cs_" + "1" * 56
    h_ts = "h_pm_ts_" + "2" * 56
    h_no_pm = "h_pm_empty_" + "3" * 53
    yearly_cs = [{"year": 2026, "n_days": 20, "sharpe": 1.6, "returns": 0.25, "turnover": 0.4, "drawdown": 0.05}]
    series_cs = {"timestamps": ["2026-12-01T14:30:00Z", "2026-12-01T14:35:00Z"], "long_count": [12, 14], "short_count": [11, 13], "granularity": "period"}

    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid, fid, mode, freq in (
            (h_cs, "alpha_cs", "cross_sectional", "5min"),
            (h_ts, "alpha_ts", "time_series", "5min"),
            (h_no_pm, "alpha_old_run", "cross_sectional", "5min"),
        ):
            insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_pm", analysis_mode=mode, frequency=freq)
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "analysis_mode": mode, "scope": "multi_instrument_summary" if mode == "time_series" else "overall", "horizon_bars": 1, "mean_ic": 0.05, "std_ic": 0.03, "icir": 1.5, "positive_ic_ratio": 0.65}])
            insert_quantile_rows(conn, [{"identity_hash": hid, "row_index": q - 1, "analysis_mode": mode, "quantile": q, "mean_return_pct": (q - 3) * 0.1} for q in range(1, 6)])
            if mode == "cross_sectional":
                insert_cross_section_rows(conn, identity_hash=hid, values=[0.04, 0.05, 0.06, 0.03])
        insert_split_metrics(conn, [
            {"identity_hash": h_cs, "row_index": 0, "split": "train", "ic": 0.06, "calibration_status": "calibrated_pass", "significance_interpretation_usable": True},
            {"identity_hash": h_cs, "row_index": 1, "split": "oos", "ic": 0.04, "calibration_status": "calibrated_pass", "significance_interpretation_usable": True},
            {"identity_hash": h_ts, "row_index": 0, "split": "oos", "instrument_id": "A01", "ic": 0.05, "calibration_status": "uncalibrated"},
            {"identity_hash": h_ts, "row_index": 1, "split": "oos", "instrument_id": "B02", "ic": 0.03, "calibration_status": "uncalibrated"},
            {"identity_hash": h_no_pm, "row_index": 0, "split": "train", "ic": 0.05, "calibration_status": "uncalibrated"},
        ])
        _insert_pm_rows(conn, [
            {
                "identity_hash": h_cs, "row_index": 0, "split": "train", "frequency": "5min", "scope": "cross_sectional", "instrument_id": None,
                "horizon_bars": 1, "book": 1.0, "capital_base": 0.5, "status": "ok", "n_days": 20, "n_periods": 40,
                "sharpe": 1.6, "returns": 0.25, "drawdown": 0.05, "turnover": 0.4, "margin_bps": 18.5, "fitness": 2.26,
                "long_count_mean": 13.0, "long_count_median": 13.0, "long_count_min": 12, "short_count_mean": 12.0, "short_count_median": 12.0, "short_count_min": 11,
                "yearly_json": json.dumps(yearly_cs), "count_series_json": json.dumps(series_cs),
            },
            {
                "identity_hash": h_cs, "row_index": 1, "split": "oos", "frequency": "5min", "scope": "cross_sectional", "instrument_id": None,
                "horizon_bars": 1, "book": 1.0, "capital_base": 0.5, "status": "ok", "n_days": 10, "n_periods": 20,
                "sharpe": 1.1, "returns": 0.14, "drawdown": 0.03, "turnover": 0.35, "margin_bps": 12.0, "fitness": 1.4,
                "long_count_mean": 11.0, "long_count_median": 11.0, "long_count_min": 10, "short_count_mean": 10.0, "short_count_median": 10.0, "short_count_min": 9,
                "yearly_json": json.dumps(yearly_cs), "count_series_json": None,
            },
            {
                "identity_hash": h_ts, "row_index": 0, "split": "oos", "frequency": "5min", "scope": "per_instrument", "instrument_id": "A01",
                "horizon_bars": 1, "book": 1.0, "capital_base": 1.0, "status": "ok", "n_days": 8, "n_periods": 16,
                "sharpe": 1.3, "returns": 0.18, "drawdown": 0.04, "turnover": 0.2, "margin_bps": 22.0, "fitness": 1.56,
                "long_count_mean": 0.75, "long_count_median": 1.0, "long_count_min": 0, "short_count_mean": 0.25, "short_count_median": 0.0, "short_count_min": 0,
                "yearly_json": json.dumps(yearly_cs), "count_series_json": None,
            },
            {
                "identity_hash": h_ts, "row_index": 1, "split": "oos", "frequency": "5min", "scope": "multi_instrument_summary", "instrument_id": None,
                "horizon_bars": 1, "book": 1.0, "capital_base": 1.0, "status": "ok", "n_days": 8, "n_periods": 16,
                "sharpe": 0.95, "returns": 0.11, "drawdown": 0.045, "turnover": 0.25, "margin_bps": 15.0, "fitness": 0.89,
                "long_count_mean": 1.2, "long_count_median": 1.0, "long_count_min": 1, "short_count_mean": 0.8, "short_count_median": 1.0, "short_count_min": 0,
                "yearly_json": json.dumps(yearly_cs), "count_series_json": json.dumps(series_cs),
            },
        ])

    before_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))

    # Factor Space zero-regression check: sort keys & item keys untouched
    assert app_mod.adapter._VALID_SORT_BY == frozenset({
        "display_name", "rank_ic", "icir", "oos_retention", "coverage_pct",
        "inf_adj_p", "calibration_status", "quick_hit_rate", "quick_quantile_spread",
    })
    fs_items = client.get("/api/factor-space").json()["factors"]
    assert all("portfolio_metrics" not in item and "sharpe" not in item and "fitness" not in item for item in fs_items)

    # Cross-sectional train & oos
    cs_train = client.get(f"/api/factors/{h_cs}/tearsheet", params={"split": "train"}).json()
    pm_train = cs_train["portfolio_metrics"]
    assert pm_train["available"] is True and pm_train["scope"] == "cross_sectional"
    assert pm_train["sharpe"] == pytest.approx(1.6) and pm_train["returns"] == pytest.approx(0.25)
    assert pm_train["drawdown"] == pytest.approx(0.05) and pm_train["turnover"] == pytest.approx(0.4)
    assert pm_train["margin_bps"] == pytest.approx(18.5) and pm_train["fitness"] == pytest.approx(2.26)
    assert pm_train["yearly"] == yearly_cs and pm_train["long_short_series"] == series_cs
    assert pm_train["long_short_count"]["long_min"] == 12 and pm_train["long_short_count"]["short_min"] == 11

    cs_oos = client.get(f"/api/factors/{h_cs}/tearsheet", params={"split": "oos"}).json()
    assert cs_oos["portfolio_metrics"]["sharpe"] == pytest.approx(1.1)
    assert cs_oos["portfolio_metrics"]["long_short_series"] is None

    # Time-series multi_instrument_summary & per_instrument
    ts_sum = client.get(f"/api/factors/{h_ts}/tearsheet", params={"split": "oos"}).json()
    assert ts_sum["portfolio_metrics"]["scope"] == "multi_instrument_summary"
    assert ts_sum["portfolio_metrics"]["sharpe"] == pytest.approx(0.95)
    ts_inst = client.get(f"/api/factors/{h_ts}/tearsheet", params={"split": "oos", "instrument_id": "A01"}).json()
    assert ts_inst["portfolio_metrics"]["scope"] == "per_instrument"
    assert ts_inst["portfolio_metrics"]["sharpe"] == pytest.approx(1.3)

    # Run without portfolio_metrics rows returns portfolio_metrics: null
    no_pm = client.get(f"/api/factors/{h_no_pm}/tearsheet").json()
    assert no_pm["portfolio_metrics"] is None
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before_sha

    # Legacy v2 DB without bar_evaluation_portfolio_metrics table
    old_db = tmp_path / "old_v2.duckdb"
    with duckdb.connect(str(old_db)) as conn:
        create_bar_evaluation_tables(conn)
        conn.execute("DROP TABLE bar_evaluation_portfolio_metrics")
        insert_run_row(conn, identity_hash=h_no_pm, factor_id="legacy_v2", slot_id="slot_pm")
        insert_ic_rows(conn, [{"identity_hash": h_no_pm, "row_index": 0, "horizon_bars": 1, "mean_ic": 0.04, "std_ic": 0.02, "icir": 2.0}])
        insert_quantile_rows(conn, [{"identity_hash": h_no_pm, "row_index": q - 1, "quantile": q, "mean_return_pct": (q - 3) * 0.1} for q in range(1, 6)])
    old_client = TestClient(app_mod.create_app(old_db))
    old_ts = old_client.get(f"/api/factors/{h_no_pm}/tearsheet")
    assert old_ts.status_code == 200 and old_ts.json()["portfolio_metrics"] is None

    # Daily legacy DB returns portfolio_metrics: null
    daily_db = tmp_path / "daily_pm.duckdb"
    with duckdb.connect(str(daily_db)) as conn:
        create_daily_legacy_results(conn, [("F1", dt.date(2026, 12, d), "A0", 1, None, 0.05, 1.0, 0.01) for d in range(1, 4)])
    daily_client = TestClient(app_mod.create_app(daily_db))
    daily_ts = daily_client.get("/api/factors/daily:F1/tearsheet")
    assert daily_ts.status_code == 200 and daily_ts.json()["portfolio_metrics"] is None


def test_nere2441_full_daily_and_frequency(tmp_path: Path) -> None:
    from backtest_and_analysis.bar_evaluation.schema import _PORTFOLIO_TABLE_COLUMNS

    db = tmp_path / "full_freq.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid, freqs in (("daily_new", ["1d"]), ("multi_new", ["5min", "15min"])):
            insert_run_row(
                conn, identity_hash=hid, factor_id=hid, slot_id="probe",
                frequency=freqs[0] if len(freqs) == 1 else json.dumps(freqs),
                has_split=False, data_identity={"return_unit": "decimal" if hid == "daily_new" else "percent"},
            )
            for i, f in enumerate(freqs):
                insert_ic_rows(conn, [dict(identity_hash=hid, row_index=i, frequency=f, mean_ic=0.04)])
                insert_quantile_rows(conn, [dict(identity_hash=hid, row_index=2 * i + q, frequency=f, quantile=q + 1) for q in range(2)])
                row = dict.fromkeys(_PORTFOLIO_TABLE_COLUMNS)
                row.update(
                    identity_hash=hid, row_index=i, split="full", frequency=f,
                    scope="cross_sectional", horizon_bars=1, status="ok", book=1.0,
                    capital_base=0.5, n_days=2, n_periods=3, sharpe=1.0 + i,
                    returns=0.25 + i, yearly_json="[]",
                )
                _insert_pm_rows(conn, [row])
    before_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    with TestClient(app_mod.create_app(db)) as client:
        for hid, f, s in (("daily_new", "1d", 1.0), ("multi_new", "5min", 1.0), ("multi_new", "15min", 2.0)):
            r = client.get(f"/api/factors/{hid}/tearsheet", params={"split": "full", "frequency": f})
            assert r.status_code == 200 and r.json()["header"]["split_used"] == "full"
            pm = r.json()["portfolio_metrics"]
            assert (pm["sharpe"], pm["returns"]) == (s, s - 0.75)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before_sha


def test_nere2476_cb3_list_skips_portfolio_metrics_and_tearsheet_loads_on_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backtest_and_analysis.bar_evaluation import readonly_facade as ro_facade

    db = tmp_path / "cb3_on_demand.duckdb"
    h1 = "h_cb3_a_" + "1" * 56
    h2 = "h_cb3_b_" + "2" * 56
    series = {"timestamps": ["2026-12-01T14:30:00Z"], "long_count": [10], "short_count": [9], "granularity": "period"}
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid, fid, sharpe_v in ((h1, "f_cb3_a", 1.75), (h2, "f_cb3_b", 0.85)):
            insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_cb3", analysis_mode="cross_sectional", frequency="5min")
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "horizon_bars": 1, "mean_ic": 0.05, "std_ic": 0.02, "icir": 2.5}])
            insert_quantile_rows(conn, [{"identity_hash": hid, "row_index": q - 1, "quantile": q, "mean_return_pct": (q - 3) * 0.1} for q in range(1, 6)])
            insert_cross_section_rows(conn, identity_hash=hid, values=[0.04, 0.05, 0.06, 0.03])
            insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "train", "ic": 0.05}])
            _insert_pm_rows(conn, [{
                "identity_hash": hid, "row_index": 0, "split": "train", "frequency": "5min",
                "scope": "cross_sectional", "instrument_id": None, "horizon_bars": 1,
                "book": 1.0, "capital_base": 0.5, "status": "ok", "n_days": 5, "n_periods": 1,
                "sharpe": sharpe_v, "returns": 0.2, "drawdown": 0.03, "turnover": 0.4,
                "margin_bps": 12.0, "fitness": 1.4, "long_count_mean": 10.0, "long_count_median": 10.0,
                "long_count_min": 10, "short_count_mean": 9.0, "short_count_median": 9.0, "short_count_min": 9,
                "yearly_json": "[]", "count_series_json": json.dumps(series),
            }])

    app_mod.adapter._clear_snapshot_cache()
    pm_queries: list[str] = []
    orig_grouped = ro_facade.fetch_grouped_evaluation_tables
    orig_per_run = ro_facade.fetch_portfolio_metrics_for_run

    class _CountingConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args, **kwargs):
            if "bar_evaluation_portfolio_metrics" in sql:
                pm_queries.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def _spy_grouped(conn, identity_hashes, *, table_names=None, include_portfolio_metrics=True):
        return orig_grouped(_CountingConn(conn), identity_hashes, table_names=table_names, include_portfolio_metrics=include_portfolio_metrics)

    per_run_calls: list[str] = []

    def _spy_per_run(conn, identity_hash, *, table_names=None):
        per_run_calls.append(identity_hash)
        return orig_per_run(_CountingConn(conn), identity_hash, table_names=table_names)

    monkeypatch.setattr(app_mod.adapter, "fetch_grouped_evaluation_tables", _spy_grouped)
    monkeypatch.setattr(app_mod.adapter, "fetch_portfolio_metrics_for_run", _spy_per_run)

    fs = app_mod.adapter.build_factor_space_payload(db)
    corr = app_mod.adapter.build_correlation_payload(db)
    cmp_pay = app_mod.adapter.build_compare_payload(db, [h1, h2])
    assert len(fs["factors"]) == 2 and len(corr["factor_ids"]) == 2 and len(cmp_pay["factors"]) == 2
    assert pm_queries == [] and per_run_calls == []

    # Warm _SNAPSHOT_CACHE hit: Tearsheet still fetches only the selected hid on demand.
    ts = app_mod.adapter.build_tearsheet_payload(db, h1, split="train")
    assert per_run_calls == [h1] and len(pm_queries) == 1
    assert ts["portfolio_metrics"]["sharpe"] == pytest.approx(1.75)
    assert ts["portfolio_metrics"]["long_short_series"] == series

    # Helper returns [] when bar_evaluation_portfolio_metrics table does not exist.
    no_pm_db = tmp_path / "no_pm_table.duckdb"
    with duckdb.connect(str(no_pm_db)) as conn:
        create_bar_evaluation_tables(conn)
        conn.execute("DROP TABLE bar_evaluation_portfolio_metrics")
        assert ro_facade.fetch_portfolio_metrics_for_run(conn, h1) == []


@pytest.fixture(scope="module")
def nere2734_page_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("nere2734_page")
    bar_120, daily_120 = root / "bar_120.duckdb", root / "daily_120.duckdb"
    with duckdb.connect(str(bar_120)) as conn:
        create_bar_evaluation_tables(conn)
        conn.execute(
            "INSERT INTO bar_evaluation_runs (identity_hash, analysis_mode, frequency, calendar_id, calendar_hash, config_hash, "
            "input_file_hashes, data_identity, code_version, result_schema_version, exclusion_summary, summary_path, summary_sha256, "
            "per_bar_labels_path, per_bar_labels_sha256, ic_by_horizon_path, ic_by_horizon_sha256, quantile_stats_path, quantile_stats_sha256, "
            "ingested_at_utc, has_split, split_config_json, trial_ledger_json, calibration_summary_json, factor_id, slot_id) "
            "SELECT 'h120_' || lpad(CAST(i AS VARCHAR), 3, '0') || '_' || repeat('a', 55), "
            "CASE WHEN i % 3 = 0 THEN 'time_series' ELSE 'cross_sectional' END, "
            "CASE WHEN i % 4 = 0 THEN '15min' ELSE '5min' END, "
            "'XNYS', 'ch', 'cfg', '{}', '{}', 'v1', 'bar_evaluation.v2', '{}', 'a', '0', 'b', '0', 'c', '0', 'd', '0', "
            "now(), TRUE, '{}', '{}', '[]', 'f120_' || lpad(CAST(i AS VARCHAR), 3, '0'), 'slot_120' FROM range(120) t(i)"
        )
        conn.execute(
            "INSERT INTO bar_evaluation_split_metrics (identity_hash, row_index, split, frequency, instrument_id, horizon_bars, "
            "split_purged_count, ic, n_observations, interval_method, interval_lower, interval_upper, calibration_status, "
            "descriptive_stats_usable, significance_interpretation_usable, p_value, adjusted_p_value, inference_adjusted_p_value, "
            "significant, metrics_json) "
            "SELECT 'h120_' || lpad(CAST(i AS VARCHAR), 3, '0') || '_' || repeat('a', 55), 0, 'train', "
            "CASE WHEN i % 4 = 0 THEN '15min' ELSE '5min' END, NULL, 1, 0, "
            "CASE WHEN i % 20 = 0 THEN NULL ELSE round(-0.06 + (i % 13) * 0.01, 4) END, 100, 'hac', NULL, NULL, "
            "CASE i % 3 WHEN 0 THEN 'calibrated_pass' WHEN 1 THEN 'uncalibrated' ELSE 'calibrated_fail' END, "
            "TRUE, FALSE, NULL, NULL, NULL, NULL, '{}' FROM range(120) t(i)"
        )

    with duckdb.connect(str(daily_120)) as conn:
        conn.execute("CREATE TABLE factor_analysis_results (factor_name VARCHAR, date DATE, stock_code VARCHAR, period INTEGER, quantile INTEGER, ic DOUBLE, ir DOUBLE, \"return\" DOUBLE)")
        conn.execute(
            "INSERT INTO factor_analysis_results SELECT 'd120_' || lpad(CAST(i AS VARCHAR), 3, '0'), DATE '2026-12-01', 'A0', 1, NULL, "
            "CASE WHEN i % 20 = 0 THEN NULL ELSE round(-0.06 + (i % 13) * 0.01, 4) END, 1.0, 0.01 FROM range(120) t(i)"
        )
    return {"bar_120": bar_120, "daily_120": daily_120}


@pytest.fixture(scope="module")
def nere2734_case_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("nere2734_cases")
    bar_cases, daily_cases = root / "bar_cases.duckdb", root / "daily_cases.duckdb"
    bar_specs = [
        ("f_cs_pass", "cross_sectional", "5min", "calibrated_pass", 0.015),
        ("f_cs_pass_null", "cross_sectional", "5min", "calibrated_pass", None),
        ("f_ts_pass", "time_series", "15min", "calibrated_pass", 0.015),
        ("f_ts_uncal", "time_series", "15min", "uncalibrated", -0.05),
        ("f_ts_fail", "time_series", "5min", "calibrated_fail", 0.0),
        ("f_cs_edge_lo", "cross_sectional", "5min", "uncalibrated", -0.2),
        ("f_cs_edge_hi", "cross_sectional", "5min", "uncalibrated", 0.05),
        ("f_cs_edge_far", "cross_sectional", "15min", "calibrated_pass", 0.3),
        ("f_cs_unknown", "cross_sectional", "5min", "unknown", 0.018),
    ]
    with duckdb.connect(str(bar_cases)) as conn:
        create_bar_evaluation_tables(conn)
        case_splits: list[dict[str, object]] = []
        for idx, (fid, mode, freq, cal, ic_val) in enumerate(bar_specs):
            hid = f"hc_{idx:02d}_{fid}_" + "b" * (58 - len(fid))
            insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_c", analysis_mode=mode, frequency=freq)
            case_splits.append({"identity_hash": hid, "row_index": 0, "split": "train", "frequency": freq, "ic": ic_val, "calibration_status": cal})
            insert_cross_section_rows(conn, identity_hash=hid, frequency=freq, values=[(ic_val or 0.0) + 0.001 * t for t in range(4)])
        insert_split_metrics(conn, case_splits)

    daily_specs = [
        ("d_m02", -0.2), ("d_m005", -0.05), ("d_zero", 0.0), ("d_in", 0.015),
        ("d_p005", 0.05), ("d_p03", 0.3), ("d_null", None),
    ]
    with duckdb.connect(str(daily_cases)) as conn:
        create_daily_legacy_results(
            conn,
            [(fid, dt.date(2026, 12, d), "A0", 1, None, ic_val, 1.0, 0.01) for fid, ic_val in daily_specs for d in range(1, 5)],
        )
    return {"bar_cases": bar_cases, "daily_cases": daily_cases}


@pytest.mark.parametrize("db_kind", ["bar_evaluation", "daily_legacy"])
def test_nere2734_ce1_pagination_facets_and_histogram(nere2734_page_dbs: dict[str, Path], db_kind: str) -> None:
    app_mod.adapter._clear_snapshot_cache()
    db_120 = nere2734_page_dbs["bar_120" if db_kind == "bar_evaluation" else "daily_120"]
    c120 = TestClient(app_mod.create_app(db_120))
    page = c120.get("/api/factor-space", params={"limit": 50, "offset": 50}).json()
    assert page["total_count"] == 120 and len(page["factors"]) == 50
    for dim in ("analysis_mode", "calibration_status", "frequency"):
        assert sum(page["facets"][dim].values()) == 120
    hist = page["ic_histogram"]
    assert hist["bin_width"] == pytest.approx(0.01) and len(hist["bins"]) == 12
    assert hist["bins"][0]["lo"] is None and hist["bins"][0]["hi"] == pytest.approx(-0.05)
    assert hist["bins"][-1]["lo"] == pytest.approx(0.05) and hist["bins"][-1]["hi"] is None
    assert sum(b["count"] for b in hist["bins"]) + hist["missing_count"] == 120
    assert hist["missing_count"] == 6


@pytest.mark.parametrize("db_kind", ["bar_evaluation", "daily_legacy"])
def test_nere2734_ce2_to_ce4_facets_and_ic_histogram(nere2734_case_dbs: dict[str, Path], db_kind: str) -> None:
    app_mod.adapter._clear_snapshot_cache()
    db_cases = nere2734_case_dbs["bar_cases" if db_kind == "bar_evaluation" else "daily_cases"]
    client = TestClient(app_mod.create_app(db_cases))

    # CE2: cross-dimension facet exclusion
    if db_kind == "bar_evaluation":
        ce2 = client.get("/api/factor-space", params={"analysis_mode": "time_series", "calibration_status": "calibrated_pass"}).json()
        assert ce2["total_count"] == 1
        assert ce2["facets"]["analysis_mode"]["cross_sectional"] == 3
        assert ce2["facets"]["analysis_mode"]["time_series"] == 1
        assert ce2["facets"]["calibration_status"] == {"calibrated_fail": 1, "calibrated_pass": 1, "uncalibrated": 1}
    else:
        ce2 = client.get("/api/factor-space", params={"analysis_mode": "time_series", "calibration_status": "uncalibrated"}).json()
        assert ce2["total_count"] == 0
        assert ce2["facets"]["analysis_mode"] == {"cross_sectional": 7}
        assert ce2["facets"]["calibration_status"] == {}
        assert ce2["facets"]["frequency"] == {}

    # CE3: exact left-closed right-open bin edges (-0.2 -> bin 1, -0.05 -> bin 2, 0.0 -> bin 7, 0.05 & 0.3 -> bin 12)
    full = client.get("/api/factor-space").json()
    bins = full["ic_histogram"]["bins"]
    assert bins[0]["count"] == 1  # -0.2
    assert bins[1]["count"] == 1  # -0.05
    assert bins[6]["count"] == 1  # 0.0
    assert bins[11]["count"] == 2  # 0.05 and 0.3
    assert full["ic_histogram"]["missing_count"] == 1

    # CE4: IC range excludes null rank_ic; ic_histogram unaffected by IC range and retains missing_count
    ranged = client.get("/api/factor-space", params={"rank_ic_min": "0.01", "rank_ic_max": "0.02"}).json()
    expected_ids = {"f_cs_pass", "f_ts_pass", "f_cs_unknown"} if db_kind == "bar_evaluation" else {"d_in"}
    assert {f["factor_id"] for f in ranged["factors"]} == expected_ids
    assert all(f["rank_ic"] is not None for f in ranged["factors"])
    assert ranged["ic_histogram"] == full["ic_histogram"]
    assert ranged["ic_histogram"]["missing_count"] == 1

    # Unbounded single-sided IC range checks
    hi_only = client.get("/api/factor-space", params={"rank_ic_min": "0.05"}).json()
    assert hi_only["total_count"] == 2
    lo_only = client.get("/api/factor-space", params={"rank_ic_max": "-0.05"}).json()
    assert lo_only["total_count"] == 1


@pytest.mark.parametrize("endpoint", ["/api/factor-space", "/api/factors/correlation"])
@pytest.mark.parametrize(
    "params",
    [
        {"rank_ic_min": "0.02", "rank_ic_max": "0.01"},
        {"rank_ic_min": "0.01", "rank_ic_max": "0.01"},
        {"rank_ic_min": "nan"},
        {"rank_ic_max": "inf"},
        {"rank_ic_min": "-inf"},
    ],
)
def test_nere2734_ce5_invalid_rank_ic_bounds_return_400(
    nere2734_case_dbs: dict[str, Path], endpoint: str, params: dict[str, str],
) -> None:
    client = TestClient(app_mod.create_app(nere2734_case_dbs["bar_cases"]))
    resp = client.get(endpoint, params=params)
    assert resp.status_code == 400, (endpoint, params, resp.text)
    assert resp.json().get("error_code") == "invalid_rank_ic_range"
    assert "Traceback" not in resp.text


@pytest.mark.parametrize("db_kind", ["bar_evaluation", "daily_legacy"])
def test_nere2734_ce6_ce7_anomaly_only_and_correlation_parity(nere2734_case_dbs: dict[str, Path], db_kind: str) -> None:
    app_mod.adapter._clear_snapshot_cache()
    db_cases = nere2734_case_dbs["bar_cases" if db_kind == "bar_evaluation" else "daily_cases"]
    client = TestClient(app_mod.create_app(db_cases))

    # CE6: anomaly_only keeps non-calibrated_pass (including unknown) or null rank_ic
    anom = client.get("/api/factor-space", params={"anomaly_only": "true"}).json()
    assert anom["total_count"] == len(anom["factors"])
    if db_kind == "bar_evaluation":
        assert {f["factor_id"] for f in anom["factors"]} == {
            "f_cs_pass_null", "f_ts_uncal", "f_ts_fail", "f_cs_edge_lo", "f_cs_edge_hi", "f_cs_unknown",
        }
    else:
        assert anom["total_count"] == 7

    # CE7: same filters on /api/factor-space and /api/factors/correlation yield identical factor sets
    flt = {"rank_ic_min": "-0.05", "rank_ic_max": "0.05", "anomaly_only": "true"}
    space = client.get("/api/factor-space", params=flt).json()
    corr = client.get("/api/factors/correlation", params={**flt, "max_factors": 20}).json()
    space_ids = {f["id"] for f in space["factors"]}
    corr_ids = set(corr["factor_ids"]) | {ex["id"] for ex in corr.get("excluded_factors", [])}
    assert space_ids == corr_ids and len(space_ids) > 0

    # Correlation cache key isolation + max_factors truncation preserved
    corr_unfiltered = client.get("/api/factors/correlation", params={"max_factors": 20}).json()
    assert corr_unfiltered["total_candidates"] > corr["total_candidates"]
    corr_trunc = client.get("/api/factors/correlation", params={**flt, "max_factors": 2}).json()
    assert corr_trunc["total_candidates"] == len(space_ids)
    assert corr_trunc["truncated"] is (len(space_ids) > 2)
    assert bool(corr_trunc["truncation_note"]) is corr_trunc["truncated"]


@pytest.mark.parametrize("db_kind", ["bar_evaluation", "daily_legacy"])
def test_nere2737_correlation_factor_meta_carries_analysis_mode(nere2734_case_dbs: dict[str, Path], db_kind: str) -> None:
    """Cluster cards read `analysis_mode` from `factor_meta`; it must equal the value `/api/factor-space` reports for the same factor."""
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(nere2734_case_dbs["bar_cases" if db_kind == "bar_evaluation" else "daily_cases"]))
    modes = {f["id"]: f["analysis_mode"] for f in client.get("/api/factor-space", params={"limit": 500}).json()["factors"]}
    meta = client.get("/api/factors/correlation").json()["factor_meta"]
    assert meta and all(m["analysis_mode"] == modes[fid] for fid, m in meta.items())
    ids = {f["id"]: f["factor_id"] for f in client.get("/api/factor-space", params={"limit": 500}).json()["factors"]}
    assert all(m["factor_id"] == ids[fid] for fid, m in meta.items())
    assert {m["analysis_mode"] for m in meta.values()} == ({"cross_sectional", "time_series"} if db_kind == "bar_evaluation" else {"cross_sectional"})
    ts = client.get("/api/factors/correlation", params={"analysis_mode": "time_series"}).json()
    assert {m["analysis_mode"] for m in ts["factor_meta"].values()} <= {"time_series"}


@pytest.mark.parametrize("db_kind", ["bar_evaluation", "daily_legacy"])
@pytest.mark.parametrize("base", [{}, {"analysis_mode": "cross_sectional"}], ids=["any_mode", "cross_sectional"])
def test_nere2755_calibration_facet_counts_match_click_while_holm_only(tmp_path: Path, db_kind: str, base: dict[str, str]) -> None:
    """G2-B2: the sidebar clears holm_only when a calibration_status is picked, so its counts must not apply holm_only."""
    db = tmp_path / f"{db_kind}.duckdb"
    if db_kind == "bar_evaluation":
        specs = [  # (factor, mode, calibration_status, significant)
            ("sig_cs", "cross_sectional", "calibrated_pass", True), ("nosig_cs", "cross_sectional", "calibrated_pass", False),
            ("sig_ts", "time_series", "calibrated_pass", True), ("uncal_cs", "cross_sectional", "uncalibrated", False),
            ("fail_ts", "time_series", "calibrated_fail", False),
        ]
        with duckdb.connect(str(db)) as conn:
            create_bar_evaluation_tables(conn)
            for idx, (fid, mode, cal, sig) in enumerate(specs):
                hid = f"hh_{idx}_{fid}_".ljust(64, "c")
                insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_h", analysis_mode=mode)
                insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "train", "ic": 0.02, "calibration_status": cal,
                                             "significance_interpretation_usable": True, "significant": sig}])
    else:
        with duckdb.connect(str(db)) as conn:
            create_daily_legacy_results(conn, [(fid, dt.date(2026, 12, d), "A0", 1, None, 0.02, 1.0, 0.01) for fid in ("d1", "d2", "d3") for d in range(1, 5)])
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    path = "/api/factor-space"
    plain = client.get(path, params=base).json()["facets"]["calibration_status"]
    holm = client.get(path, params={**base, "holm_only": "true"}).json()["facets"]["calibration_status"]
    assert holm and set(holm) == set(plain)  # a status with no significant factor still shows up, with its real count
    for status, count in holm.items():
        assert client.get(path, params={**base, "calibration_status": status}).json()["total_count"] == count
    # analysis_mode keeps holm_only when clicked, so its counts still apply it.
    for mode, count in client.get(path, params={"holm_only": "true"}).json()["facets"]["analysis_mode"].items():
        assert client.get(path, params={"holm_only": "true", "analysis_mode": mode}).json()["total_count"] == count


def test_nere2734_frequency_facet_matches_selection(tmp_path: Path) -> None:
    db = tmp_path / "freq.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for fid, freq in [("a", "5m"), ("b", "5min")]:
            insert_run_row(conn, identity_hash=fid * 64, factor_id=fid, frequency=freq, slot_id="slot_a")
            insert_split_metrics(conn, [{"identity_hash": fid * 64, "row_index": 0, "split": "train", "frequency": freq, "ic": 0.015}])
    client = TestClient(app_mod.create_app(db))
    path = "/api/factor-space"
    counts = client.get(path).json()["facets"]["frequency"]
    assert counts
    for freq, count in counts.items():
        selected = client.get(path, params={"frequency": freq}).json()
        assert count == selected["total_count"] == 2


def test_nere2734_daily_correlation_reports_filtered_ic(tmp_path: Path) -> None:
    db = tmp_path / "daily.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(conn, [
            (name, dt.date(2026, 12, day), "A", 1, None, ic, 1.0, 0.01)
            for name, ic in [("edge", 0.05), ("ctrl", 0.02)]
            for day in range(1, 9)
        ])
    client = TestClient(app_mod.create_app(db))
    params = {"rank_ic_max": "0.05"}
    space = client.get("/api/factor-space", params=params).json()
    corr = client.get("/api/factors/correlation", params=params).json()
    edge = next(f for f in space["factors"] if f["id"] == "daily:edge")
    assert corr["factor_meta"][edge["id"]]["rank_ic"] == edge["rank_ic"] < 0.05


def _seed_4mode_db(db_path: Path, root: Path, *, modes_by_factor: dict[str, tuple[str, ...]], raw_ic_override: float | None = None, per_mode_config: bool = False) -> dict[tuple[str, str], str]:
    mode_ic = {"raw": 0.10, "industry": 0.08, "market_cap": 0.05, "both": 0.04}
    if raw_ic_override is not None:
        mode_ic["raw"] = raw_ic_override
    hashes: dict[tuple[str, str], str] = {}
    with duckdb.connect(str(db_path)) as conn:
        create_bar_evaluation_tables(conn)
        for f_idx, (fid, modes) in enumerate(modes_by_factor.items()):
            for m_idx, mode in enumerate(modes):
                hid = f"n3013_{f_idx}_{mode}_".ljust(64, str(m_idx))
                hashes[(fid, mode)] = hid
                ic_val = mode_ic[mode] + f_idx * 0.01
                seed_v2_run(
                    conn, root, identity_hash=hid, factor_id=fid, slot_id="slot_n",
                    cal_status="calibrated_pass" if mode in ("raw", "both") else "uncalibrated",
                    sig_usable=(mode == "raw"), significant=(mode == "raw"),
                    train_ic=ic_val, oos_ic=ic_val * 0.5, n_cs=8,
                )
                conn.execute(
                    "UPDATE bar_evaluation_runs SET neutralization_mode = ?, data_identity = ? WHERE identity_hash = ?",
                    [mode, json.dumps({"db_id": "test_db", "neutralization": {"mode": mode}}), hid],
                )
                if per_mode_config:
                    cfg = {"factor_id": fid, "frequency": "5min", "neutralization": {"mode": mode}}
                    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    summary = Path(conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [hid]).fetchone()[0])
                    body = json.dumps({"config": cfg}).encode()
                    summary.write_bytes(body)
                    conn.execute("UPDATE bar_evaluation_runs SET config_hash=?, summary_sha256=? WHERE identity_hash=?", [cfg_hash, hashlib.sha256(body).hexdigest(), hid])
    return hashes


@pytest.mark.parametrize("variant_suffix", ["+00:00", ".000000+00:00", "+08:00"])
def test_nere3422_utc_alignment_across_dashboard_views(tmp_path: Path, variant_suffix: str) -> None:
    db = tmp_path / "utc.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"a": ("raw", "industry"), "b": ("raw",)})
    # Inject mixed spellings after DuckDB's TIMESTAMPTZ conversion normalizes them.
    sections = app_mod.adapter._load_snapshot(db)["cross_sections"]
    utc = [f"2025-01-02T07:{minute:02}:00" for minute in range(0, 25, 5)]
    raw = [utc[0] + "Z", "2025-01-02T15:05:00+08:00", *(t + "Z" for t in utc[2:])]
    for key, stamps in [(("a", "raw"), raw), (("a", "industry"), [t + variant_suffix for t in utc]),
                        (("b", "raw"), [t + "+00:00" for t in utc])]:
        sections[ids[key]] = [
            {"signal_timestamp": t, "frequency": "5min", "horizon_bars": 1, "spearman_ic": i / 10}
            for i, t in enumerate(stamps)
        ]
    client = TestClient(app_mod.create_app(db))
    sheet = client.get("/api/factors/a/tearsheet").json()
    if variant_suffix == "+08:00":
        assert sheet["available_neutralizations"] == ["raw"]
    else:
        assert sheet["available_neutralizations"] == ["raw", "industry"]
        assert sheet["variant_summary_strip"][1]["identity_hash"] == ids["a", "industry"]
    assert sheet["ic_series"]["timestamps"] == raw
    assert sheet["ic_series"]["raw_ic"] == [0, 0.1, 0.2, 0.3, 0.4]
    assert sheet["variant_cum_ic_series"]["raw"]["cumulative_ic"] == pytest.approx([0, 0.1, 0.3, 0.6, 1])
    corr = client.get("/api/factors/correlation").json()
    assert corr["mode"] == "cross_section_ic_spearman"
    assert corr["overlap_counts"][0][1] == 5 and corr["matrix"][0][1] == 1
    compare = client.get("/api/factors/compare", params={"ids": "a,b"}).json()
    assert compare["equal_weight_summary"]["n_observations"] == 5


def test_nere3013_dedup_tearsheet_4mode_and_cache_isolation(tmp_path: Path) -> None:
    db = tmp_path / "four_mode.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    hashes = _seed_4mode_db(db, tmp_path, modes_by_factor={"alpha_1": modes, "alpha_2": modes}, per_mode_config=True)
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))

    # Dedup-1: pools, factor-space, correlation, and compare each report 1 row per (factor_id, pool) defaulting to raw
    pools = client.get("/api/pools").json()
    assert pools["total_factors"] == 2 and pools["pools"][0]["factor_count"] == 2
    space = client.get("/api/factor-space").json()
    assert space["total_count"] == 2
    assert {f["id"] for f in space["factors"]} == {hashes[("alpha_1", "raw")], hashes[("alpha_2", "raw")]}
    corr = client.get("/api/factors/correlation").json()
    assert corr["total_candidates"] == 2
    assert set(corr["factor_ids"]) == {hashes[("alpha_1", "raw")], hashes[("alpha_2", "raw")]}
    cmp_res = client.get("/api/factors/compare", params={"ids": "alpha_1,alpha_2"}).json()
    assert [f["id"] for f in cmp_res["factors"]] == [hashes[("alpha_1", "raw")], hashes[("alpha_2", "raw")]]

    # TearSheet-4: default == raw; explicit mode queries by factor_id and by raw identity_hash
    ts_default = client.get("/api/factors/alpha_1/tearsheet").json()
    ts_raw = client.get("/api/factors/alpha_1/tearsheet", params={"neutralization": "raw"}).json()
    assert ts_default == ts_raw
    assert ts_raw["neutralization_mode"] == "raw"
    assert ts_raw["available_neutralizations"] == list(modes)
    assert [item["mode"] for item in ts_raw["variant_summary_strip"]] == list(modes)
    assert all(item["available"] is True for item in ts_raw["variant_summary_strip"])
    by_mode = {item["mode"]: item for item in ts_raw["variant_summary_strip"]}
    assert by_mode["raw"]["retention_vs_raw"] == pytest.approx(1.0)
    assert by_mode["industry"]["retention_vs_raw"] == pytest.approx(0.8)
    assert by_mode["market_cap"]["retention_vs_raw"] == pytest.approx(0.5)
    assert by_mode["both"]["retention_vs_raw"] == pytest.approx(0.4)
    assert set(ts_raw["variant_cum_ic_series"]) == set(modes)
    for m in modes:
        series = ts_raw["variant_cum_ic_series"][m]
        assert len(series["timestamps"]) == 8 and len(series["cumulative_ic"]) == 8

    # Cache-Iso: raw -> both -> raw via raw identity_hash returns exact variant each time
    ts_both = client.get(f"/api/factors/{hashes[('alpha_1', 'raw')]}/tearsheet", params={"neutralization": "both"}).json()
    assert ts_both["neutralization_mode"] == "both"
    assert ts_both["header"]["id"] == hashes[("alpha_1", "both")]
    assert ts_both["header"]["neutralization_mode"] == "both"
    assert ts_both["header"]["kpis"]["rank_ic"] == pytest.approx(0.04)
    ts_raw_again = client.get(f"/api/factors/{hashes[('alpha_1', 'raw')]}/tearsheet", params={"neutralization": "raw"}).json()
    assert ts_raw_again["header"]["id"] == hashes[("alpha_1", "raw")]
    assert ts_raw_again["header"]["kpis"]["rank_ic"] == pytest.approx(0.10)


@pytest.mark.parametrize(
    ("kind", "expected_avail", "missing_mode"),
    [
        ("legacy_no_col", ["raw"], "industry"),
        ("legacy_null_col", ["raw"], "industry"),
        ("partial_two_modes", ["raw", "industry"], "market_cap"),
        ("daily_legacy", ["raw"], "industry"),
    ],
)
def test_nere3013_legacy_and_partial_variant_degradation(
    tmp_path: Path, kind: str, expected_avail: list[str], missing_mode: str,
) -> None:
    db = tmp_path / f"{kind}.duckdb"
    if kind in ("legacy_no_col", "legacy_null_col"):
        with duckdb.connect(str(db)) as conn:
            create_bar_evaluation_tables(conn)
            hid = f"leg_{kind}_".ljust(64, "a")
            seed_v2_run(conn, tmp_path, identity_hash=hid, factor_id="f_leg", slot_id="slot_l",
                        cal_status="uncalibrated", sig_usable=False, significant=False, train_ic=0.06, oos_ic=0.03)
            if kind == "legacy_no_col":
                conn.execute("ALTER TABLE bar_evaluation_runs DROP COLUMN neutralization_mode")
            else:
                conn.execute("UPDATE bar_evaluation_runs SET neutralization_mode = NULL")
        ref = "f_leg"
    elif kind == "partial_two_modes":
        _seed_4mode_db(db, tmp_path, modes_by_factor={"f_part": ("raw", "industry")})
        ref = "f_part"
    else:
        with duckdb.connect(str(db)) as conn:
            create_daily_legacy_results(
                conn,
                [("f_day", dt.date(2026, 12, d), "A0", 1, (d % 3) + 1, 0.04 + 0.01 * d, 1.0, 0.02) for d in range(1, 6)],
            )
        ref = "f_day"

    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    ts = client.get(f"/api/factors/{ref}/tearsheet").json()
    assert ts["neutralization_mode"] == "raw"
    assert ts["available_neutralizations"] == expected_avail
    strip = {item["mode"]: item for item in ts["variant_summary_strip"]}
    assert [m for m, item in strip.items() if item["available"]] == expected_avail
    for m, item in strip.items():
        if not item["available"]:
            assert item["identity_hash"] is None and item["rank_ic"] is None and item["retention_vs_raw"] is None

    miss = client.get(f"/api/factors/{ref}/tearsheet", params={"neutralization": missing_mode})
    assert miss.status_code == 404
    assert miss.json().get("error_code") == "neutralization_not_found"


@pytest.mark.parametrize("bad_mode", ["foo", "", "zscore"])
def test_nere3013_invalid_neutralization_and_zero_raw_ic(tmp_path: Path, bad_mode: str) -> None:
    db = tmp_path / "zero_ic.duckdb"
    _seed_4mode_db(db, tmp_path, modes_by_factor={"f_zero": ("raw", "industry")}, raw_ic_override=0.0)
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))

    bad = client.get("/api/factors/f_zero/tearsheet", params={"neutralization": bad_mode})
    assert bad.status_code == 400
    assert bad.json().get("error_code") == "invalid_neutralization"

    resp = client.get("/api/factors/f_zero/tearsheet")
    assert resp.status_code == 200
    payload = resp.json()
    json.dumps(payload, allow_nan=False)
    for item in payload["variant_summary_strip"]:
        assert item["retention_vs_raw"] is None


def test_nere3013_non_raw_only_factor_graceful_fallback(tmp_path: Path) -> None:
    db = tmp_path / "non_raw_only.duckdb"
    hashes = _seed_4mode_db(db, tmp_path, modes_by_factor={"f_ind_only": ("industry",)})
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))

    space = client.get("/api/factor-space").json()
    assert space["total_count"] == 1 and space["factors"][0]["id"] == hashes[("f_ind_only", "industry")]
    ts = client.get("/api/factors/f_ind_only/tearsheet").json()
    assert ts["neutralization_mode"] == "industry" and ts["available_neutralizations"] == ["industry"]
    assert client.get("/api/factors/f_ind_only/tearsheet", params={"neutralization": "raw"}).status_code == 404


def test_dashboard_dedup_across_slots_and_hash_aliases(tmp_path: Path) -> None:
    db = tmp_path / "dedup.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": ("raw", "industry")})
    with duckdb.connect(str(db)) as conn:
        seed_v2_run(conn, tmp_path, identity_hash="latest", factor_id="f", slot_id="slot_other",
                    cal_status="uncalibrated", sig_usable=False, significant=False,
                    train_ic=0.2, oos_ic=0.1)
        conn.execute("UPDATE bar_evaluation_runs SET ingested_at_utc='2030-01-01' WHERE identity_hash='latest'")
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    space = client.get("/api/factor-space").json()
    corr = client.get("/api/factors/correlation").json()
    cmp = client.get("/api/factors/compare", params={"ids": ",".join((*ids.values(), "latest"))}).json()
    assert space["total_count"] == corr["total_candidates"] == 1
    assert [f["id"] for f in space["factors"]] == ["latest"]
    assert corr["factor_ids"] == ["latest"]
    assert [f["id"] for f in cmp["factors"]] == ["latest"]


def test_tearsheet_keeps_raw_reference_and_attribution_window(tmp_path: Path) -> None:
    db = tmp_path / "windows.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": ("raw", "industry")})
    with duckdb.connect(str(db)) as conn:
        seed_v2_run(conn, tmp_path, identity_hash="new_raw", factor_id="f", slot_id="slot_n",
                    cal_status="uncalibrated", sig_usable=False, significant=False,
                    train_ic=0.2, oos_ic=0.1)
        conn.execute("UPDATE bar_evaluation_runs SET ingested_at_utc='2030-01-01' WHERE identity_hash='new_raw'")
        conn.execute("UPDATE bar_evaluation_cross_sections SET signal_timestamp=signal_timestamp+INTERVAL '1 day' WHERE identity_hash='new_raw'")
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    newest = client.get("/api/factors/f/tearsheet").json()
    old = client.get(f"/api/factors/{ids['f', 'raw']}/tearsheet", params={"neutralization": "raw"}).json()
    assert newest["header"]["id"] == "new_raw"
    assert newest["variant_summary_strip"][1]["retention_vs_raw"] is None
    assert not newest["variant_cum_ic_series"].get("industry", {}).get("timestamps")
    assert old["header"]["id"] == old["variant_summary_strip"][0]["identity_hash"] == ids["f", "raw"]
    assert old["variant_summary_strip"][1]["retention_vs_raw"] == pytest.approx(0.8)


def test_dashboard_selects_latest_raw_with_the_requested_split(tmp_path: Path) -> None:
    db = tmp_path / "split.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": ("raw",)})
    with duckdb.connect(str(db)) as conn:
        seed_v2_run(conn, tmp_path, identity_hash="train_only", factor_id="f", slot_id="slot_n",
                    cal_status="uncalibrated", sig_usable=False, significant=False,
                    train_ic=0.2, oos_ic=0.1)
        conn.execute("UPDATE bar_evaluation_runs SET ingested_at_utc='2030-01-01' WHERE identity_hash='train_only'")
        conn.execute("DELETE FROM bar_evaluation_split_metrics WHERE identity_hash='train_only' AND split='oos'")
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    for path, params, field in (
        ("/api/factor-space", {}, "factors"),
        ("/api/factors/correlation", {}, "factor_ids"),
        ("/api/factors/compare", {"ids": "f"}, "factors"),
    ):
        response = client.get(path, params={"split": "oos", **params})
        assert response.status_code == 200
        assert [r if isinstance(r, str) else r["id"] for r in response.json()[field]] == [ids["f", "raw"]]


@pytest.mark.parametrize(("mode", "ic"), [("raw", 0.10), ("industry", 0.08), ("market_cap", 0.05), ("both", 0.04)])
def test_tearsheet_variants_return_their_own_metrics(tmp_path: Path, mode: str, ic: float) -> None:
    db = tmp_path / "series.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": modes})
    hid = ids["f", mode]
    with duckdb.connect(str(db)) as conn:
        conn.execute("DELETE FROM bar_evaluation_split_metrics")
        conn.execute("UPDATE bar_evaluation_quantiles SET mean_return_pct=? WHERE identity_hash=? AND quantile=5", [ic, hid])
        conn.execute("UPDATE bar_evaluation_cross_sections SET spearman_ic=?, row_index=row_index+10 WHERE identity_hash=?", [ic, hid])
        insert_cross_section_rows(conn, identity_hash=hid, values=[0.75], horizon_bars=5)
        conn.execute("UPDATE bar_evaluation_cross_sections SET row_index=9 WHERE identity_hash=? AND horizon_bars=5", [hid])
        insert_cross_section_rows(conn, identity_hash=hid, values=[0.50], frequency="15min")
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    response = client.get("/api/factors/f/tearsheet", params={"neutralization": mode, "frequency": "5min", "horizon_bars": 1})
    assert response.status_code == 200
    sheet = response.json()
    assert (sheet["neutralization_mode"], sheet["header"]["id"]) == (mode, hid)
    assert sheet["header"]["kpis"]["rank_ic"] == pytest.approx(ic)
    assert sheet["quantiles"]["spread_top_minus_bottom"] == pytest.approx(ic + 0.20)
    series = sheet["variant_cum_ic_series"][mode]
    assert series["timestamps"] == sheet["ic_series"]["timestamps"]
    assert series["cumulative_ic"] == pytest.approx([ic * i for i in range(1, 9)])


def test_tearsheet_matches_configs_differing_only_by_mode(tmp_path: Path) -> None:
    db = tmp_path / "published.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": modes}, per_mode_config=True)
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    for ref in ("f", ids["f", "raw"]):
        response = client.get(f"/api/factors/{ref}/tearsheet", params={"neutralization": "industry"})
        assert response.status_code == 200
        sheet = response.json()
        assert sheet["available_neutralizations"] == list(modes)
        assert sheet["header"]["id"] == ids["f", "industry"]
        assert sheet["variant_summary_strip"][1]["retention_vs_raw"] == pytest.approx(0.8)


def test_tearsheet_switch_uses_variant_advertised_by_raw(tmp_path: Path) -> None:
    db = tmp_path / "switch.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": ("raw", "industry")})
    with duckdb.connect(str(db)) as conn:
        seed_v2_run(conn, tmp_path, identity_hash="new_ind", factor_id="f", slot_id="slot_n",
                    cal_status="uncalibrated", sig_usable=False, significant=False,
                    train_ic=0.2, oos_ic=0.1, n_cs=8)
        conn.execute("UPDATE bar_evaluation_runs SET neutralization_mode='industry', ingested_at_utc='2030-01-01' WHERE identity_hash='new_ind'")
        conn.execute("UPDATE bar_evaluation_cross_sections SET signal_timestamp=signal_timestamp+INTERVAL '1 day' WHERE identity_hash='new_ind'")
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    url = f"/api/factors/{ids['f', 'raw']}/tearsheet"
    raw = client.get(url).json()
    response = client.get(url, params={"neutralization": "industry"})
    assert response.status_code == 200
    sheet = response.json()
    assert sheet["header"]["id"] == raw["variant_summary_strip"][1]["identity_hash"] == ids["f", "industry"]
    assert sheet["variant_summary_strip"][0]["identity_hash"] == ids["f", "raw"]
    assert sheet["variant_summary_strip"][1]["retention_vs_raw"] == pytest.approx(0.8)


def test_compare_name_stays_in_resolved_pool(tmp_path: Path) -> None:
    db = tmp_path / "compare_pools.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid, fid, pool, when in (
            ("east_shared", "shared", "east", "2030-01-01"),
            ("west_shared", "shared", "west", "2026-01-01"),
            ("east_ctrl", "ctrl", "east", "2026-01-01"),
        ):
            seed_v2_run(conn, tmp_path, identity_hash=hid, factor_id=fid, slot_id="slot_n",
                        cal_status="uncalibrated", sig_usable=False, significant=False,
                        train_ic=0.1, oos_ic=0.05, n_cs=8)
            conn.execute("UPDATE bar_evaluation_runs SET data_identity=?, ingested_at_utc=? WHERE identity_hash=?",
                         [json.dumps({"pool_name": pool}), when, hid])
    app_mod.adapter._clear_snapshot_cache()
    response = TestClient(app_mod.create_app(db)).get("/api/factors/compare", params={"ids": "shared,ctrl"})
    assert response.status_code == 200
    assert [(r["id"], r["pool"]) for r in response.json()["factors"]] == [("east_shared", "east"), ("east_ctrl", "east")]


def test_compare_reports_missing_split_for_each_requested_factor(tmp_path: Path) -> None:
    db = tmp_path / "compare_split.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"a": ("raw",), "b": ("raw",)})
    a, b = ids["a", "raw"], ids["b", "raw"]
    with duckdb.connect(str(db)) as conn:
        conn.execute("DELETE FROM bar_evaluation_split_metrics WHERE identity_hash=? AND split='oos'", [a])
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    assert client.get("/api/factors/compare", params={"ids": b, "split": "oos"}).status_code == 200
    response = client.get("/api/factors/compare", params={"ids": f"{a},{b}", "split": "oos"})
    assert response.status_code == 404
    assert a in response.json()["detail"]


def test_tearsheet_switch_uses_latest_variant_with_requested_split(tmp_path: Path) -> None:
    db = tmp_path / "splits.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": ("raw", "industry")})
    with duckdb.connect(str(db)) as conn:
        seed_v2_run(conn, tmp_path, identity_hash="new_ind", factor_id="f", slot_id="slot_n",
                    cal_status="uncalibrated", sig_usable=False, significant=False,
                    train_ic=0.2, oos_ic=0.1, n_cs=8)
        conn.execute("UPDATE bar_evaluation_runs SET neutralization_mode='industry', ingested_at_utc='2030-01-01' WHERE identity_hash='new_ind'")
        conn.execute("DELETE FROM bar_evaluation_split_metrics WHERE identity_hash='new_ind' AND split='oos'")
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    url = f"/api/factors/{ids['f', 'raw']}/tearsheet"
    raw = client.get(url, params={"split": "oos"})
    assert raw.status_code == 200
    industry = raw.json()["variant_summary_strip"][1]
    assert industry["identity_hash"] == ids["f", "industry"]
    assert industry["retention_vs_raw"] == pytest.approx(0.8)
    switched = client.get(url, params={"split": "oos", "neutralization": "industry"})
    assert switched.status_code == 200
    assert switched.json()["header"]["id"] == industry["identity_hash"]


def test_tearsheet_without_raw_keeps_default_display_run(tmp_path: Path) -> None:
    db = tmp_path / "fallback.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": ("industry", "both")})
    industry, both = ids["f", "industry"], ids["f", "both"]
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE bar_evaluation_runs SET ingested_at_utc='2030-01-01' WHERE identity_hash=?", [both])
        conn.execute("UPDATE bar_evaluation_cross_sections SET signal_timestamp=signal_timestamp+INTERVAL '1 day' WHERE identity_hash=?", [industry])
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    compare = client.get("/api/factors/compare", params={"ids": "f"})
    tear = client.get("/api/factors/f/tearsheet")
    assert compare.status_code == tear.status_code == 200
    assert compare.json()["factors"][0]["id"] == both
    assert tear.json()["header"]["id"] == both
    assert tear.json()["available_neutralizations"] == ["both"]


def test_nere3088_cb1_disk_delete_summary_keeps_4mode_family(tmp_path: Path) -> None:
    db = tmp_path / "cb1_disk.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    hashes = _seed_4mode_db(db, tmp_path, modes_by_factor={"alpha_disk": modes}, per_mode_config=True)
    with duckdb.connect(str(db)) as conn:
        for mode in modes:
            hid = hashes[("alpha_disk", mode)]
            sp = Path(conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [hid]).fetchone()[0])
            sp.unlink()
            conn.execute(
                "UPDATE bar_evaluation_runs SET data_identity = ? WHERE identity_hash = ?",
                [json.dumps({"db_id": "test_db", "attribution_group_hash": "grp_h1", "raw_factor_values_sha256": "raw_sha_1", "neutralization": {"mode": mode, "exposure_revision": "rev1"}}), hid],
            )
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    ts = client.get("/api/factors/alpha_disk/tearsheet")
    assert ts.status_code == 200
    assert ts.json()["available_neutralizations"] == list(modes)
    ind = client.get("/api/factors/alpha_disk/tearsheet", params={"neutralization": "industry"})
    assert ind.status_code == 200
    assert ind.json()["header"]["id"] == hashes[("alpha_disk", "industry")]


def test_nere3088_cb1_disk_delete_summary_without_group_hash_keeps_4mode(tmp_path: Path) -> None:
    db = tmp_path / "cb1_disk_nogrp.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    hashes = _seed_4mode_db(db, tmp_path, modes_by_factor={"alpha_legacy_disk": modes}, per_mode_config=True)
    with duckdb.connect(str(db)) as conn:
        for mode in modes:
            hid = hashes[("alpha_legacy_disk", mode)]
            sp = Path(conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [hid]).fetchone()[0])
            sp.unlink()
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    ts = client.get("/api/factors/alpha_legacy_disk/tearsheet")
    assert ts.status_code == 200
    assert ts.json()["available_neutralizations"] == list(modes)
    assert client.get("/api/factors/alpha_legacy_disk/tearsheet", params={"neutralization": "industry"}).status_code == 200


@pytest.mark.parametrize("use_group_hash", [True, False])
def test_nere3088_cb1_neg_f_does_not_pair_old_residuals(tmp_path: Path, use_group_hash: bool) -> None:
    db = tmp_path / f"cb1_negf_{use_group_hash}.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    hashes = _seed_4mode_db(db, tmp_path, modes_by_factor={"alpha_f": modes}, per_mode_config=True)
    neg_hid = "neg_f_raw_".ljust(64, "9")
    with duckdb.connect(str(db)) as conn:
        for mode in modes:
            did = {"db_id": "test_db", "raw_factor_values_sha256": "raw_sha_pos", "neutralization": {"mode": mode, "exposure_revision": "rev1"}}
            if use_group_hash:
                did["attribution_group_hash"] = "grp_pos"
            conn.execute("UPDATE bar_evaluation_runs SET data_identity=? WHERE identity_hash=?", [json.dumps(did), hashes[("alpha_f", mode)]])
        seed_v2_run(conn, tmp_path, identity_hash=neg_hid, factor_id="alpha_f", slot_id="slot_n",
                    cal_status="calibrated_pass", sig_usable=True, significant=True, train_ic=-0.10, oos_ic=-0.05, n_cs=8)
        neg_did = {"db_id": "test_db", "raw_factor_values_sha256": "raw_sha_neg", "neutralization": {"mode": "raw", "exposure_revision": "rev1"}}
        if use_group_hash:
            neg_did["attribution_group_hash"] = "grp_neg"
        cfg = {"factor_id": "alpha_f", "frequency": "5min", "neutralization": {"mode": "raw"}}
        body = json.dumps({"config": cfg}).encode()
        sp = Path(conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [neg_hid]).fetchone()[0])
        sp.write_bytes(body)
        cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        conn.execute(
            "UPDATE bar_evaluation_runs SET neutralization_mode='raw', ingested_at_utc='2030-01-01', data_identity=?, config_hash=?, summary_sha256=? WHERE identity_hash=?",
            [json.dumps(neg_did), cfg_hash, hashlib.sha256(body).hexdigest(), neg_hid],
        )
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    ts = client.get("/api/factors/alpha_f/tearsheet").json()
    assert ts["header"]["id"] == neg_hid
    assert ts["available_neutralizations"] == ["raw"]
    assert client.get("/api/factors/alpha_f/tearsheet", params={"neutralization": "industry"}).status_code == 404


@pytest.mark.parametrize("use_group_hash", [True, False])
def test_nere3088_cb1_cap_revision_does_not_mix_variants(tmp_path: Path, use_group_hash: bool) -> None:
    db = tmp_path / f"cb1_cap_{use_group_hash}.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    hashes = _seed_4mode_db(db, tmp_path, modes_by_factor={"alpha_cap": modes}, per_mode_config=True)
    new_both_hid = "both_rev2_".ljust(64, "8")
    with duckdb.connect(str(db)) as conn:
        for mode in modes:
            did = {"db_id": "test_db", "raw_factor_values_sha256": "raw_sha_1", "neutralization": {"mode": mode, "exposure_revision": "rev1", "sample_scope": "pool_tradable"}}
            if use_group_hash:
                did["attribution_group_hash"] = "grp_rev1"
            conn.execute("UPDATE bar_evaluation_runs SET data_identity=? WHERE identity_hash=?", [json.dumps(did), hashes[("alpha_cap", mode)]])
        seed_v2_run(conn, tmp_path, identity_hash=new_both_hid, factor_id="alpha_cap", slot_id="slot_n",
                    cal_status="calibrated_pass", sig_usable=False, significant=False, train_ic=0.09, oos_ic=0.045, n_cs=8)
        new_did = {"db_id": "test_db", "raw_factor_values_sha256": "raw_sha_1", "neutralization": {"mode": "both", "exposure_revision": "rev2", "sample_scope": "pool_tradable"}}
        if use_group_hash:
            new_did["attribution_group_hash"] = "grp_rev2"
        cfg = {"factor_id": "alpha_cap", "frequency": "5min", "neutralization": {"mode": "both"}}
        body = json.dumps({"config": cfg}).encode()
        sp = Path(conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [new_both_hid]).fetchone()[0])
        sp.write_bytes(body)
        cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        conn.execute(
            "UPDATE bar_evaluation_runs SET neutralization_mode='both', ingested_at_utc='2030-01-01', data_identity=?, config_hash=?, summary_sha256=? WHERE identity_hash=?",
            [json.dumps(new_did), cfg_hash, hashlib.sha256(body).hexdigest(), new_both_hid],
        )
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    ts = client.get(f"/api/factors/{hashes[('alpha_cap', 'raw')]}/tearsheet").json()
    assert ts["available_neutralizations"] == list(modes)
    strip_by_mode = {item["mode"]: item for item in ts["variant_summary_strip"]}
    assert strip_by_mode["both"]["identity_hash"] == hashes[("alpha_cap", "both")]
    assert strip_by_mode["both"]["retention_vs_raw"] == pytest.approx(0.4)
    assert new_both_hid not in [item["identity_hash"] for item in ts["variant_summary_strip"]]


@pytest.mark.parametrize("remove_summaries", [False, True])
def test_tearsheet_matches_legacy_publisher_metadata(tmp_path: Path, remove_summaries: bool) -> None:
    from factor_synthesis.core.single_factor_neutralization import build_neutralization_metadata

    db = tmp_path / "legacy.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": modes}, per_mode_config=True)
    with duckdb.connect(str(db)) as conn:
        for mode in modes:
            hid = ids["f", mode]
            meta = build_neutralization_metadata(mode, exposure_revision="rev1")
            conn.execute("UPDATE bar_evaluation_runs SET data_identity=? WHERE identity_hash=?",
                         [json.dumps({"neutralization": meta}), hid])
            if remove_summaries:
                (path,) = conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [hid]).fetchone()
                Path(path).unlink()
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    url = "/api/factors/f/tearsheet"
    assert client.get(url).json()["available_neutralizations"] == list(modes)
    assert client.get(url, params={"neutralization": "industry"}).status_code == 200


@pytest.mark.parametrize("different_split", [False, True])
def test_tearsheet_checks_persisted_split_when_summaries_are_missing(tmp_path: Path, different_split: bool) -> None:
    db = tmp_path / "compat.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": modes}, per_mode_config=True)
    with duckdb.connect(str(db)) as conn:
        for mode in (modes if different_split else ("industry",)):
            (path,) = conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?",
                                   [ids["f", mode]]).fetchone()
            Path(path).unlink()
        if different_split:
            split = {"train": {"train_end": "2026-12-01T14:45:00Z", "oos_start": "2026-12-01T14:50:00Z"}}
            conn.execute("UPDATE bar_evaluation_runs SET split_config_json=? WHERE identity_hash=?",
                         [json.dumps(split), ids["f", "both"]])
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    result = client.get("/api/factors/f/tearsheet", params={"split": "train"})
    assert result.status_code == 200
    assert result.json()["available_neutralizations"] == list(modes[:-1] if different_split else modes)


@pytest.mark.parametrize("conflict", ["winsorize_percentile", "n_quantiles"])
def test_legacy_raw_cannot_join_conflicting_residuals(tmp_path: Path, conflict: str) -> None:
    from factor_synthesis.core.single_factor_neutralization import build_neutralization_metadata

    db = tmp_path / "compat.duckdb"
    modes = ("raw", "industry", "both")
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": modes}, per_mode_config=True)
    with duckdb.connect(str(db)) as conn:
        for mode in modes:
            hid = ids["f", mode]
            p = 0.10 if mode == "both" and conflict == "winsorize_percentile" else 0.025
            meta = build_neutralization_metadata(mode, exposure_revision="rev1", winsorize_percentile=p)
            conn.execute("UPDATE bar_evaluation_runs SET data_identity=? WHERE identity_hash=?",
                         [json.dumps({"neutralization": meta}), hid])
            if conflict == "n_quantiles":
                (path,) = conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [hid]).fetchone()
                if mode == "raw":
                    Path(path).unlink()
                else:
                    cfg = {"factor_id": "f", "frequency": "5min", "n_quantiles": 5 if mode == "industry" else 10}
                    body = json.dumps({"config": cfg}).encode()
                    Path(path).write_bytes(body)
                    conn.execute("UPDATE bar_evaluation_runs SET summary_sha256=? WHERE identity_hash=?", [hashlib.sha256(body).hexdigest(), hid])
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    res = client.get("/api/factors/f/tearsheet")
    assert res.status_code == 200
    assert res.json()["available_neutralizations"] == ["raw"]
    res_ind = client.get(f"/api/factors/{ids['f', 'industry']}/tearsheet")
    assert res_ind.status_code == 200
    assert res_ind.json()["available_neutralizations"] == ["raw", "industry"]


def test_summary_mismatch_keeps_anchor_metrics_on_cold_cache(tmp_path: Path) -> None:
    db = tmp_path / "compat.duckdb"
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": ("raw", "industry")}, per_mode_config=True)
    with duckdb.connect(str(db), read_only=True) as conn:
        (path,) = conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?",
                               [ids["f", "raw"]]).fetchone()
    Path(path).write_text("{}")
    app_mod.adapter._clear_snapshot_cache()
    res = TestClient(app_mod.create_app(db)).get("/api/factors/f/tearsheet", params={"split": "train"})
    assert res.status_code == 200
    assert res.json()["header"]["kpis"]["rank_ic"] == pytest.approx(0.10)
    assert res.json()["available_neutralizations"] == ["raw"]


def test_nere3088_cb1_mixed_new_raw_with_legacy_residual_isolated(tmp_path: Path) -> None:
    db = tmp_path / "cb1_mixed.duckdb"
    modes = ("raw", "industry")
    hashes = _seed_4mode_db(db, tmp_path, modes_by_factor={"alpha_mix": modes}, per_mode_config=True)
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "UPDATE bar_evaluation_runs SET data_identity=? WHERE identity_hash=?",
            [json.dumps({"db_id": "test_db", "attribution_group_hash": "grp_new", "raw_factor_values_sha256": "sha_new", "neutralization": {"mode": "raw", "exposure_revision": "rev1"}}), hashes[("alpha_mix", "raw")]],
        )
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    ts = client.get(f"/api/factors/{hashes[('alpha_mix', 'raw')]}/tearsheet").json()
    assert ts["available_neutralizations"] == ["raw"]


@pytest.mark.parametrize("remove_summaries", [False, True])
def test_nere3098_cb1_legacy_split_turnover_stripped_and_window_guarded(tmp_path: Path, remove_summaries: bool) -> None:
    from factor_synthesis.core.single_factor_neutralization import build_neutralization_metadata

    db = tmp_path / f"cb1_turnover_{remove_summaries}.duckdb"
    modes = ("raw", "industry", "market_cap", "both")
    turnovers = {"raw": 0.11, "industry": 0.14, "market_cap": 0.18, "both": 0.22}
    ids = _seed_4mode_db(db, tmp_path, modes_by_factor={"f": modes}, per_mode_config=True)
    with duckdb.connect(str(db)) as conn:
        for idx, mode in enumerate(modes):
            hid = ids["f", mode]
            meta = build_neutralization_metadata(mode, exposure_revision="rev1")
            split_cfg = {
                "train": {
                    "train_end": "2026-12-01T14:40:00Z", "oos_start": "2026-12-01T14:45:00Z",
                    "quantile_scheme": "per_cross_section", "split_purged_count": {"1": idx},
                    "turnover": turnovers[mode],
                },
                "oos": {
                    "train_end": "2026-12-01T14:40:00Z", "oos_start": "2026-12-01T14:45:00Z",
                    "quantile_scheme": "per_cross_section", "split_purged_count": {"1": 0},
                    "turnover": {"1d": {"quantiles": [1, 2], "values": [[turnovers[mode], turnovers[mode] + 0.01]]}},
                },
            }
            conn.execute(
                "UPDATE bar_evaluation_runs SET data_identity=?, split_config_json=? WHERE identity_hash=?",
                [json.dumps({"neutralization": meta}), json.dumps(split_cfg), hid],
            )
            if remove_summaries:
                (path,) = conn.execute("SELECT summary_path FROM bar_evaluation_runs WHERE identity_hash=?", [hid]).fetchone()
                Path(path).unlink()
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    assert client.get("/api/factors/f/tearsheet").json()["available_neutralizations"] == list(modes)
    for mode in ("industry", "market_cap", "both"):
        resp = client.get("/api/factors/f/tearsheet", params={"neutralization": mode})
        assert resp.status_code == 200 and resp.json()["neutralization_mode"] == mode

    # Changing train_end on 'both' must still isolate it from the group even with matching turnover.
    with duckdb.connect(str(db)) as conn:
        changed = {
            "train": {"train_end": "2026-12-01T14:42:00Z", "oos_start": "2026-12-01T14:45:00Z", "quantile_scheme": "per_cross_section", "turnover": 0.11},
            "oos": {"train_end": "2026-12-01T14:42:00Z", "oos_start": "2026-12-01T14:45:00Z", "quantile_scheme": "per_cross_section", "turnover": {"1d": {"quantiles": [1, 2], "values": [[0.11, 0.12]]}}},
        }
        conn.execute("UPDATE bar_evaluation_runs SET split_config_json=? WHERE identity_hash=?", [json.dumps(changed), ids["f", "both"]])
    app_mod.adapter._clear_snapshot_cache()
    assert client.get("/api/factors/f/tearsheet").json()["available_neutralizations"] == ["raw", "industry", "market_cap"]
    assert client.get("/api/factors/f/tearsheet", params={"neutralization": "both"}).status_code == 404


def test_nere3718_tearsheet_exclusion_dedup_and_weighted_quantiles(tmp_path: Path) -> None:
    db = tmp_path / "nere3718.duckdb"
    hid = "h_3718_" + "9" * 57
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(
            conn, identity_hash=hid, analysis_mode="time_series", has_split=False,
            factor_id="f_3718", slot_id="slot_a",
            exclusion_summary={"total_count": 999, "valid_count": 900, "excluded_count": 99, "missing_bar": 99},
        )
        insert_ic_rows(conn, [
            {"identity_hash": hid, "row_index": 0, "analysis_mode": "time_series", "scope": "overall", "frequency": "5min", "horizon_bars": 1, "total_count": 100, "valid_count": 90, "excluded_count": 10, "exclusion_counts": {"factor_missing": 10}, "mean_spearman_ic": 0.12},
            {"identity_hash": hid, "row_index": 1, "analysis_mode": "time_series", "scope": "multi_instrument_summary", "instrument_id": "__ALL__", "frequency": "5min", "horizon_bars": 1, "total_count": 100, "valid_count": 90, "excluded_count": 10, "exclusion_counts": {"factor_missing": 10}, "mean_spearman_ic": 0.12},
        ])
        insert_quantile_rows(conn, [
            {"identity_hash": hid, "row_index": 0, "analysis_mode": "time_series", "instrument_id": "AAPL", "frequency": "5min", "horizon_bars": 1, "quantile": 1, "sample_count": 99, "mean_return_pct": 2.0, "positive_ratio": 1.0},
            {"identity_hash": hid, "row_index": 1, "analysis_mode": "time_series", "instrument_id": "MSFT", "frequency": "5min", "horizon_bars": 1, "quantile": 1, "sample_count": 1, "mean_return_pct": -10.0, "positive_ratio": 0.0},
            {"identity_hash": hid, "row_index": 2, "analysis_mode": "time_series", "instrument_id": "AAPL", "frequency": "5min", "horizon_bars": 1, "quantile": 5, "sample_count": 99, "mean_return_pct": 4.0, "positive_ratio": 1.0},
            {"identity_hash": hid, "row_index": 3, "analysis_mode": "time_series", "instrument_id": "MSFT", "frequency": "5min", "horizon_bars": 1, "quantile": 5, "sample_count": 1, "mean_return_pct": 0.0, "positive_ratio": 0.0},
        ])
        conn.execute("UPDATE bar_evaluation_quantiles SET median_return_pct = 1.5 WHERE row_index = 0")
        conn.execute("UPDATE bar_evaluation_quantiles SET median_return_pct = -10.0 WHERE row_index = 1")
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    ts_resp = client.get(f"/api/factors/{hid}/tearsheet", params={"split": "full", "horizon_bars": 1})
    assert ts_resp.status_code == 200
    ts = ts_resp.json()
    json.dumps(ts, allow_nan=False)
    ex = ts["exclusions"]
    assert (ex["total_count"], ex["valid_count"], ex["excluded_count"]) == (100, 90, 10)
    assert ex["breakdown"] == [{"reason": "factor_missing", "count": 10, "pct": pytest.approx(10.0)}]
    assert ex["exclusion_scope"] == "5min / H=1 / overall"
    q_rows = ts["quantiles"]["rows"]
    assert q_rows[0]["quantile"] == 1 and q_rows[0]["sample_count"] == 100
    assert q_rows[0]["mean_return_pct"] == pytest.approx(1.88) and q_rows[0]["positive_ratio"] == pytest.approx(0.99)
    assert q_rows[0]["median_return_pct"] is None
    assert q_rows[1]["quantile"] == 5 and q_rows[1]["mean_return_pct"] == pytest.approx(3.96) and q_rows[1]["median_return_pct"] is None
    assert ts["quantiles"]["spread_top_minus_bottom"] == pytest.approx(3.96 - 1.88)
    fs = client.get("/api/factor-space", params={"split": "full"}).json()
    assert fs["factors"][0]["quick_quantiles"][0]["mean_return_pct"] == pytest.approx(1.88)
    assert fs["factors"][0]["quick_quantiles"][1]["mean_return_pct"] == pytest.approx(3.96)


def test_nere3718_r1_exclusion_scope_shows_all_counted_horizons(tmp_path: Path) -> None:
    db = tmp_path / "review_excl_scope.duckdb"
    hid = "a" * 64
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(conn, identity_hash=hid, analysis_mode="time_series", has_split=False)
        common = {"identity_hash": hid, "analysis_mode": "time_series"}
        insert_ic_rows(conn, [
            {**common, "row_index": 0, "horizon_bars": 1, "total_count": None, "valid_count": None, "excluded_count": None},
            {**common, "row_index": 1, "horizon_bars": 5, "total_count": 50, "valid_count": 40, "excluded_count": 10},
            {**common, "row_index": 2, "horizon_bars": 10, "scope": "per_instrument", "instrument_id": "A", "total_count": 60, "valid_count": 50, "excluded_count": 10},
        ])
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    resp = client.get(f"/api/factors/{hid}/tearsheet", params={"horizon_bars": 1})
    assert resp.status_code == 200
    ex = resp.json()["exclusions"]
    assert (ex["total_count"], ex["valid_count"], ex["excluded_count"]) == (110, 90, 20)
    assert "all_horizons" in ex["exclusion_scope"]


@pytest.mark.parametrize("summary_id", [None, "__ALL__"])
def test_nere3718_r1_full_quantiles_choose_summary_per_bucket(tmp_path: Path, summary_id: str | None) -> None:
    db = tmp_path / f"review_q_{summary_id or 'null'}.duckdb"
    hid = "b" * 64
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(conn, identity_hash=hid, analysis_mode="time_series", has_split=False)
        common = {"identity_hash": hid, "analysis_mode": "time_series"}
        insert_ic_rows(conn, [{**common, "row_index": 0, "mean_spearman_ic": 0.1}])
        insert_quantile_rows(conn, [
            {**common, "row_index": 0, "quantile": 1, "instrument_id": summary_id, "sample_count": 100, "mean_return_pct": 2.0},
            {**common, "row_index": 1, "quantile": 1, "instrument_id": "A", "sample_count": 80, "mean_return_pct": -1.0},
            {**common, "row_index": 2, "quantile": 5, "instrument_id": "A", "sample_count": 80, "mean_return_pct": 4.0},
        ])
    app_mod.adapter._clear_snapshot_cache()
    client = TestClient(app_mod.create_app(db))
    resp = client.get(f"/api/factors/{hid}/tearsheet", params={"horizon_bars": 1})
    assert resp.status_code == 200
    q = resp.json()["quantiles"]
    assert [(r["quantile"], r["sample_count"], r["mean_return_pct"]) for r in q["rows"]] == [
        (1, 100, 2.0), (5, 80, 4.0),
    ]
    assert q["spread_top_minus_bottom"] == pytest.approx(2.0)
    fs = client.get("/api/factor-space", params={"split": "full"}).json()
    assert [(r["quantile"], r["mean_return_pct"]) for r in fs["factors"][0]["quick_quantiles"]] == [
        (1, 2.0), (5, 4.0),
    ]
    assert fs["factors"][0]["quick_quantile_spread"] == pytest.approx(2.0)
