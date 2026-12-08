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
        ("/api/factors/alpha_pass/tearsheet?rolling_window=253", None),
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
    assert unbuilt_client.get("/").status_code == 503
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
