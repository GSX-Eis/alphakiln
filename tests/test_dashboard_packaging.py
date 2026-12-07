"""Offline static bundle, SPA hosting and CLI packaging (/ )."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

import duckdb
from fastapi.testclient import TestClient
import pytest

from dashboard_test_helpers import (
    create_bar_evaluation_tables,
    insert_cross_section_rows,
    insert_ic_rows,
    insert_quantile_rows,
    insert_run_row,
    insert_split_metrics,
)
from tools.dashboard import app as app_mod, cli as cli_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "tools" / "dashboard" / "static"
MAX_STATIC_BUNDLE_BYTES = int(2.5 * 1024 * 1024)

_URL_RE = re.compile(r"https?://[^\s\"'`<>\\)]+", re.IGNORECASE)
_SCHEME_RELATIVE_RESOURCE_RE = re.compile(
    r"""(?:src|href)\s*=\s*["']\s*//|url\(\s*["']?//|@import\s*["']//""", re.IGNORECASE,
)
_ASSET_REF_RE = re.compile(r"(?:src|href)=\"(\./assets/[^\"]+)\"")

# Static W3C XML namespaces and non-fetched vendor comment/error-decoder strings embedded by React/ECharts/Tailwind.
_ALLOWED_STATIC_URLS: frozenset[str] = frozenset({
    "http://www.w3.org/1998/Math/MathML",
    "http://www.w3.org/1999/xhtml",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/XML/1998/namespace",
    "https://tailwindcss.com",
    "https://github.com/ecomfe/zrender/blob/master/LICENSE.txt",
    "https://reactjs.org/docs/error-decoder.html?invariant=",
})


@pytest.fixture(scope="module")
def packaging_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("dash_pkg") / "sample.duckdb"
    identity_hash = "h_pkg_" + "0" * 58
    with duckdb.connect(str(db_path)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(
            conn, identity_hash=identity_hash, factor_id="pkg_alpha", slot_id="slot_pkg",
            data_identity={"db_id": "pkg"}, exclusion_summary={"total_excluded": 0},
            artifacts=dict.fromkeys(("summary", "per_bar_labels", "ic_by_horizon", "quantile_stats"), ("", "")),
            trial_ledger={"method": "holm", "alpha": 0.05, "candidates": []},
        )
        insert_split_metrics(conn, [
            {"identity_hash": identity_hash, "row_index": idx, "split": sp, "split_purged_count": 2,
             "ic": ic, "n_observations": 80, "interval_lower": 0.01, "interval_upper": 0.09,
             "calibration_status": "calibrated_pass", "significance_interpretation_usable": True,
             "p_value": 0.005, "adjusted_p_value": 0.01, "inference_adjusted_p_value": 0.01, "significant": True}
            for idx, (sp, ic) in enumerate((("train", 0.06), ("oos", 0.05)))
        ])
        insert_ic_rows(conn, [{"identity_hash": identity_hash, "row_index": 0, "total_count": 80, "valid_count": 80,
                               "mean_ic": 0.06, "std_ic": 0.04, "icir": 1.5, "positive_ic_ratio": 0.7}])
        insert_quantile_rows(conn, [{"identity_hash": identity_hash, "row_index": q - 1, "quantile": q,
                                     "sample_count": 16, "mean_return_pct": (q - 3) * 0.1, "positive_ratio": 0.6}
                                    for q in range(1, 6)])
        insert_cross_section_rows(conn, identity_hash=identity_hash, values=[0.05] * 6,
                                  total_count=10, valid_count=10, excluded_count=0)
    return db_path


def test_static_bundle_exists_offline_and_under_wheel_budget() -> None:
    index_file = STATIC_DIR / "index.html"
    assert index_file.is_file(), "tools/dashboard/static/index.html must be pre-built"

    index_html = index_file.read_text(encoding="utf-8")
    assert _URL_RE.findall(index_html) == [], f"index.html must not reference external URLs: {_URL_RE.findall(index_html)}"

    asset_refs = _ASSET_REF_RE.findall(index_html)
    assert "AlphaKiln" in index_html
    assert any(ref.endswith(".js") for ref in asset_refs)
    assert any(ref.endswith(".css") for ref in asset_refs)
    for ref in asset_refs:
        assert (STATIC_DIR / ref.removeprefix("./")).is_file(), f"Missing built asset referenced by index.html: {ref}"

    files = {p for p in STATIC_DIR.rglob("*") if p.is_file()}
    # The current Vite build is a single entry JS/CSS pair, with no lazy chunks.
    assert files == {index_file, *(STATIC_DIR / ref.removeprefix("./") for ref in asset_refs)}, (
        "Static directory contains unreferenced/stale build assets"
    )
    total_bytes = sum(p.stat().st_size for p in files)
    assert 0 < total_bytes < MAX_STATIC_BUNDLE_BYTES, (
        f"Static bundle size {total_bytes} bytes must be < {MAX_STATIC_BUNDLE_BYTES} bytes"
    )

    unexpected_urls: list[tuple[str, str]] = []
    for path in files:
        if path.suffix not in {".html", ".js", ".css", ".svg", ".json"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert not _SCHEME_RELATIVE_RESOURCE_RE.search(text), f"Scheme-relative external resource in {path.name}"
        for url in set(_URL_RE.findall(text)):
            if url not in _ALLOWED_STATIC_URLS:
                unexpected_urls.append((str(path.relative_to(STATIC_DIR)), url))
    assert unexpected_urls == [], f"External CDN/font/telemetry URLs detected in static bundle: {unexpected_urls}"


def test_prebuilt_spa_and_api_end_to_end_preserve_duckdb_sha256(packaging_db: Path) -> None:
    before_sha = hashlib.sha256(packaging_db.read_bytes()).hexdigest()
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    asset_refs = [ref.removeprefix("./") for ref in _ASSET_REF_RE.findall(index_html)]

    client = TestClient(app_mod.create_app(packaging_db))
    for path in ("/", "/factor-space", "/tearsheet", "/synthesis", "/backtest", "/harness-ops"):
        resp = client.get(path)
        assert resp.status_code == 200, (path, resp.status_code)
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["content-type"].startswith("text/html")
        assert resp.text == index_html
    for ref in asset_refs:
        resp = client.get(f"/{ref}")
        assert resp.status_code == 200
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.content == (STATIC_DIR / ref).read_bytes()

    resp = client.get("/api/health")
    assert resp.status_code == 200
    health = resp.json()
    json.dumps(health, allow_nan=False)
    assert health["harness_attached"] is False
    assert health["synthesis_mounted"] is False
    assert health["backtest_mounted"] is False
    for path in ("/api/synthesis/runs", "/api/backtest/runs"):
        resp = client.get(path)
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["mounted"] is False
        assert payload["runs"] == [] and payload["total_count"] == 0
        json.dumps(payload, allow_nan=False)

    identity_hash = "h_pkg_" + "0" * 58
    for api_path in (
        "/api/factor-space",
        "/api/factors/correlation",
        f"/api/factors/{identity_hash}/tearsheet",
        f"/api/runs/{identity_hash}/provenance",
    ):
        resp = client.get(api_path)
        assert resp.status_code == 200, (api_path, resp.text)
        json.dumps(resp.json(), allow_nan=False)

    assert hashlib.sha256(packaging_db.read_bytes()).hexdigest() == before_sha
    assert not packaging_db.with_suffix(".duckdb.wal").exists()


def test_cli_check_only_outputs_valid_json_and_preserves_duckdb(packaging_db: Path) -> None:
    before_sha = hashlib.sha256(packaging_db.read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "-m", "tools.dashboard", "--check-only", "--results-db", str(packaging_db)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert payload["db_exists"] is True
    assert payload["static_ready"] is True
    assert payload["run_count"] == 1
    assert hashlib.sha256(packaging_db.read_bytes()).hexdigest() == before_sha


@pytest.fixture(scope="module")
def mounted_roots(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("dash_pkg_mounts")
    synthesis = root / "synthesis"
    backtest = root / "backtest"
    harness = root / "harness"
    state = harness / "state"
    (synthesis / "blend_run").mkdir(parents=True)
    (synthesis / "blend_run" / "summary.json").write_text(json.dumps({
        "run_id": "blend_run", "synthesis_method": "weighted_sum", "blend_weights": {"pkg_alpha": 1.0},
        "train_ic": 0.08, "oos_ic": 0.06,
    }), encoding="utf-8")
    (backtest / "bt_run").mkdir(parents=True)
    (backtest / "bt_run" / "equity_curve.csv").write_text(
        "date,net_return\n2026-01-05,0.01\n2026-01-06,-0.02\n", encoding="utf-8",
    )
    (state / "algorithm_memory").mkdir(parents=True)
    (state / "status.json").write_text('{"round": 2}', encoding="utf-8")
    (state / "algorithm_memory" / "mainline_anchors.json").write_text(
        '{"anchors": [{"combo_id": "pkg_combo", "factor_ids": ["pkg_alpha"]}]}', encoding="utf-8",
    )
    (state / "dashboard_manifest.json").write_text(json.dumps({
        "schema": "dashboard_manifest.v1", "contract_version": 1, "default_pool_id": "pkg_pool",
        "allowed_paths": ["algorithm_memory/mainline_anchors.json"],
    }), encoding="utf-8")
    with closing(sqlite3.connect(state / "task_manager.db")) as conn:
        conn.executescript("""
            CREATE TABLE factor_lineage (
                factor_id TEXT PRIMARY KEY, pool_id TEXT, taxonomy_l1 TEXT,
                taxonomy_l2 TEXT, factor_family TEXT, status TEXT
            );
            CREATE TABLE factor_pool_qualifications (
                factor_id TEXT NOT NULL, pool_id TEXT NOT NULL, status TEXT NOT NULL, score REAL
            );
            CREATE TABLE evaluation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, factor_id TEXT NOT NULL, pool_id TEXT NOT NULL, score REAL, timestamp TEXT
            );
            INSERT INTO factor_lineage VALUES ('pkg_alpha', 'pkg_pool', 'momentum', 'price', 'pkg_family', 'promoted');
            CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 21 AS schema_version, 'pkg_pool' AS default_pool_id;
            CREATE VIEW dashboard_v1_factor_lineage AS SELECT * FROM factor_lineage;
            CREATE VIEW dashboard_v1_pool_qualifications AS SELECT * FROM factor_pool_qualifications;
            CREATE VIEW dashboard_v1_evaluation_history AS SELECT * FROM evaluation_history;
        """)
        conn.commit()
    return {"synthesis_dir": synthesis, "backtest_dir": backtest, "harness_root": harness}


def test_all_mounts_cli_and_api_end_to_end_read_only(
    packaging_db: Path, mounted_roots: dict[str, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    def snapshot() -> dict[Path, str]:
        roots = (*mounted_roots.values(), packaging_db.parent)
        return {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for root in roots for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    db_files = (packaging_db, mounted_roots["harness_root"] / "state" / "task_manager.db")
    for db in db_files:
        for suffix in ("-wal", "-shm", ".wal"):
            assert not db.with_name(db.name + suffix).exists()

    args = ["--results-db", str(packaging_db), "--check-only"]
    for name, path in mounted_roots.items():
        args.extend(("--" + name.replace("_", "-"), str(path)))
    assert cli_mod.main(args, environ={}) == 0
    preflight = json.loads(capsys.readouterr().out)
    assert preflight == {
        "status": "ok", "db_path": str(packaging_db.resolve()), "host": "127.0.0.1", "port": 8765,
        "static_dir": str(STATIC_DIR.resolve()), "static_ready": True,
        "db_exists": True, "run_count": 1,
        "tables": {"bar_evaluation": True, "daily_legacy": False, "factor_values": False},
        "synthesis_mounted": True, "synthesis_run_count": 1,
        "backtest_mounted": True, "backtest_run_count": 1,
        "harness_attached": True, "harness_db_found": True, "harness_db_kind": "task_manager.db",
        "harness_degraded": False, "harness_contract_mode": "view_v1", "harness_contract_version": 1,
        "harness_warnings": [],
        **{name: str(path.resolve()) for name, path in mounted_roots.items()},
    }
    json.dumps(preflight, allow_nan=False)

    with TestClient(app_mod.create_app(packaging_db, **mounted_roots)) as client:
        def get_json(path: str) -> dict:
            resp = client.get(path)
            assert resp.status_code == 200, (path, resp.text)
            payload = resp.json()
            json.dumps(payload, allow_nan=False)
            return payload

        health = get_json("/api/health")
        for key in ("db_exists", "run_count", "synthesis_mounted", "synthesis_run_count",
                    "backtest_mounted", "backtest_run_count", "harness_attached", "harness_db_found",
                    "harness_db_kind", "harness_degraded", "harness_contract_mode",
                    "harness_contract_version", "harness_warnings"):
            assert health[key] == preflight[key], key
        for path, run_id in (("/api/synthesis/runs", "blend_run"), ("/api/backtest/runs", "bt_run")):
            listing = get_json(path)
            assert listing["mounted"] is True and listing["total_count"] == 1
            assert [row["run_id"] for row in listing["runs"]] == [run_id]
        assert get_json("/api/synthesis/blend_run")["synthesis_method"] == "weighted_sum"
        assert get_json("/api/backtest/bt_run")["series"]["equity"] == pytest.approx([1.01, 0.9898])

        harness = {name: get_json(f"/api/harness/{name}")
                   for name in ("overview", "lineage", "coverage", "algorithms")}
        for payload in harness.values():
            assert payload["harness_attached"] is True and payload["degraded"] is False
        assert harness["overview"]["total_factors"] == 1
        assert harness["lineage"]["factors"][0]["factor_id"] == "pkg_alpha"
        assert harness["coverage"]["taxonomy_l1_values"] == ["momentum"]
        assert harness["algorithms"]["mainline_anchors"][0]["combo_id"] == "pkg_combo"

    assert snapshot() == before, "Read-only CLI/API changed a mounted file or left a sidecar"
    for db in db_files:
        for suffix in ("-wal", "-shm", ".wal"):
            assert not db.with_name(db.name + suffix).exists()
