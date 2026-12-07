"""Strictly isolated read-only --harness-root plugin, CLI, and /api/harness/* tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import duckdb
from fastapi.testclient import TestClient
import pytest

from tools.dashboard import app as app_mod, cli as cli_mod, harness_plugin as hp
from utils.bar_evaluation import schema as be_schema


def _seed_harness_db(db_path: Path, *, include_tables: bool = True, with_v1_views: bool = False) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        if include_tables:
            conn.executescript(
                "CREATE TABLE factor_lineage (factor_id TEXT PRIMARY KEY, factor_module TEXT NOT NULL, pool_id TEXT NOT NULL, taxonomy_l1 TEXT NOT NULL, taxonomy_l2 TEXT NOT NULL, factor_family TEXT NOT NULL, duplicate_of TEXT, status TEXT NOT NULL, updated_at TEXT NOT NULL);"
                "CREATE TABLE factor_pool_qualifications (factor_id TEXT NOT NULL, pool_id TEXT NOT NULL, status TEXT NOT NULL, score REAL, latest_decision TEXT, duplicate_cluster_id TEXT, representative_factor_id TEXT, max_abs_rank_corr REAL, PRIMARY KEY (factor_id, pool_id));"
                "CREATE TABLE evaluation_history (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, factor_id TEXT NOT NULL, pool_id TEXT NOT NULL DEFAULT '', score REAL, timestamp TEXT NOT NULL);"
            )
            conn.executemany(
                "INSERT INTO factor_lineage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ("f_mom_1", "mom_1", "pool_alpha", "momentum", "price_mom", "mom_fam", None, "promoted", "2026-12-01T10:00:00Z"),
                    ("f_mom_2", "mom_2", "pool_alpha", "momentum", "price_mom", "mom_fam", "f_mom_1", "evaluated", "2026-12-01T10:05:00Z"),
                    ("f_val_1", "val_1", "pool_beta", "value", "ep", "val_fam", None, "aligned", "2026-12-01T10:10:00Z"),
                    ("f_liq_1", "liq_1", "pool_beta", "liquidity", "turnover", "liq_fam", None, "implemented", "2026-12-01T10:15:00Z"),
                ],
            )
            conn.executemany(
                "INSERT INTO factor_pool_qualifications VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ("f_mom_1", "pool_alpha", "synthesis_eligible", 62.5, "advance", "c1", "f_mom_1", 0.35),
                    ("f_mom_2", "pool_alpha", "redundant", 46.0, "human_review", "c1", "f_mom_1", 0.96),
                    ("f_val_1", "pool_beta", "watch", None, "advance", "", "", None),
                ],
            )
            conn.executemany(
                "INSERT INTO evaluation_history (run_id, factor_id, pool_id, score, timestamp) VALUES (?, ?, ?, ?, ?)",
                [("r1", "f_val_1", "pool_beta", 18.0, "2026-12-01T09:00:00Z"), ("r2", "f_val_1", "pool_beta", 33.5, "2026-12-01T10:10:00Z")],
            )
            if with_v1_views:
                conn.executescript(
                    "CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 21 AS schema_version, 'pool_alpha' AS default_pool_id;"
                    "CREATE VIEW dashboard_v1_factor_lineage AS SELECT * FROM factor_lineage;"
                    "CREATE VIEW dashboard_v1_pool_qualifications AS SELECT * FROM factor_pool_qualifications;"
                    "CREATE VIEW dashboard_v1_evaluation_history AS SELECT * FROM evaluation_history;"
                )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture(scope="module")
def harness_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("dash_harness")
    results_db = root / "results.duckdb"
    with duckdb.connect(str(results_db)) as conn:
        be_schema._create_tables(conn)

    h_reg = root / "harness_reg"
    _seed_harness_db(h_reg / "state" / "registries.db", with_v1_views=True)
    (h_reg / "state" / "status.json").write_text(json.dumps({"round": 5, "eligible": 1, "recorded": 4}), encoding="utf-8")
    (alg := h_reg / "state" / "algorithm_memory").mkdir(parents=True)
    (alg / "mainline_anchors.json").write_text(json.dumps({"anchors": [{"combo_id": "c_default", "factor_ids": ["f_mom_1"], "attempt_count": 3, "passed_count": 2, "best_metrics": {"sharpe_ratio": 1.8}}], "seen_combos": [{"combo_id": "c_default"}]}), encoding="utf-8")
    (alg / "exploration_coverage.json").write_text(json.dumps({"explored_lanes": 4}), encoding="utf-8")
    (alg / "run_facts.jsonl").write_text(json.dumps({"run_id": "alg_r1", "status": "ok"}) + "\n", encoding="utf-8")
    (alg / "pool_beta").mkdir()
    (alg / "pool_beta" / "mainline_anchors.json").write_text(json.dumps({"anchors": [{"combo_id": "c_beta", "factor_ids": ["f_val_1"], "attempt_count": 1, "passed_count": 1, "best_metrics": {"sharpe_ratio": 1.4}}]}), encoding="utf-8")

    h_tm = root / "harness_tm"
    _seed_harness_db(h_tm / "state" / "task_manager.db", with_v1_views=True)
    return {"root": root, "results_db": results_db, "h_reg": h_reg, "h_tm": h_tm}


def test_unmounted_clean_subprocess_zero_sqlite_and_plugin_import(harness_env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    db = harness_env["results_db"]
    (synth := harness_env["root"] / "synthesis").mkdir()
    (backtest := harness_env["root"] / "backtest").mkdir()
    script = (
        "import sys; from fastapi.testclient import TestClient; from tools.dashboard import app as a; "
        f"c = TestClient(a.create_app({str(db)!r})); h = c.get('/api/health').json(); fs = c.get('/api/factor-space').json(); "
        "hs = [c.get(p).json() for p in ('/api/harness/overview', '/api/harness/lineage', '/api/harness/coverage', '/api/harness/algorithms')]; "
        "assert h['harness_attached'] is False and h['harness_db_kind'] is None and h['harness_contract_mode'] == 'unavailable' and h['harness_contract_version'] is None and h['harness_warnings'] == [] and 'factors' in fs; "
        "assert all(x['harness_attached'] is False and x['degraded'] is True and x['contract_mode'] == 'unavailable' and x['contract_version'] is None for x in hs); "
        "assert 'sqlite3' not in sys.modules and 'tools.dashboard.harness_plugin' not in sys.modules; "
        "from pathlib import Path; from tools.dashboard import cli; "
        f"mounts = dict(synthesis_dir={str(synth)!r}, backtest_dir={str(backtest)!r}); "
        f"pf = cli.run_preflight(Path({str(db)!r}), **mounts); c = TestClient(a.create_app({str(db)!r}, **mounts)); "
        "h = c.get('/api/health').json(); "
        "assert not pf['harness_attached'] and not h['harness_attached'] and pf['harness_contract_mode'] == 'unavailable' and h['synthesis_mounted'] and h['backtest_mounted']; "
        "assert c.get('/api/synthesis/runs').json()['mounted'] and c.get('/api/backtest/runs').json()['mounted']; "
        "assert 'sqlite3' not in sys.modules and 'tools.dashboard.harness_plugin' not in sys.modules; "
        "import factor_synthesis as fs; from factor_synthesis import compute_bundle_hash; "
        "assert compute_bundle_hash is fs.strategy_bundle.compute_bundle_hash and set(fs.__all__) <= set(dir(fs))"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=20)
    assert proc.returncode == 0, proc.stderr
    assert cli_mod.main(["--results-db", str(db), "--check-only"], environ={}) == 0
    pf = json.loads(capsys.readouterr().out)
    assert pf["harness_attached"] is False and pf["harness_root"] is None and pf["harness_db_found"] is False and pf["harness_db_kind"] is None and pf["harness_degraded"] is False and pf["harness_contract_mode"] == "unavailable" and pf["harness_contract_version"] is None and pf["harness_warnings"] == []


@pytest.mark.parametrize(("env_key", "db_name"), [("h_reg", "registries.db"), ("h_tm", "task_manager.db")])
def test_readonly_dir_and_files_preserve_sha256_zero_wal_shm(harness_env: dict[str, Path], env_key: str, db_name: str, capsys: pytest.CaptureFixture[str]) -> None:
    db, hroot = harness_env["results_db"], harness_env[env_key]
    sqlite_file, state_dir = hroot / "state" / db_name, hroot / "state"
    before_sha = hashlib.sha256(sqlite_file.read_bytes()).hexdigest()
    os.chmod(sqlite_file, 0o444)
    os.chmod(state_dir, 0o555)
    try:
        client = TestClient(app_mod.create_app(db, harness_root=hroot))
        health = client.get("/api/health").json()
        assert health["harness_attached"] is True and health["harness_db_found"] is True and health["harness_degraded"] is False
        for ep in ("/api/harness/overview", "/api/harness/lineage", "/api/harness/coverage", "/api/harness/algorithms"):
            resp = client.get(ep)
            assert resp.status_code == 200, (ep, resp.text)
            json.dumps(resp.json(), allow_nan=False)
        ov = client.get("/api/harness/overview").json()
        assert ov["db_kind"] == db_name and ov["total_factors"] == 4 and ov["lifecycle_funnel"]["promoted"] == 1
        assert set(ov["pools"]) == {"pool_alpha", "pool_beta"}
        assert health["harness_db_kind"] == db_name and health["harness_contract_mode"] == "view_v1" and health["harness_contract_version"] == 1
        assert cli_mod.main(["--results-db", str(db), "--harness-root", str(hroot), "--check-only"], environ={}) == 0
        pf = json.loads(capsys.readouterr().out)
        assert pf["harness_attached"] is True and pf["harness_db_found"] is True and pf["harness_degraded"] is False and pf["harness_db_kind"] == db_name and pf["harness_contract_mode"] == "view_v1"
    finally:
        os.chmod(state_dir, 0o755)
        os.chmod(sqlite_file, 0o644)
    assert hashlib.sha256(sqlite_file.read_bytes()).hexdigest() == before_sha
    assert [p.name for p in state_dir.iterdir() if p.name.endswith(("-wal", "-shm", "-journal"))] == []


def test_graceful_degradation_empty_missing_table_and_malformed_json(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db = harness_env["results_db"]
    (empty_root := tmp_path / "empty_harness").mkdir()
    c_empty = TestClient(app_mod.create_app(db, harness_root=empty_root))
    for ep in ("/api/harness/overview", "/api/harness/lineage", "/api/harness/coverage", "/api/harness/algorithms"):
        r = c_empty.get(ep)
        assert r.status_code == 200 and r.json()["degraded"] is True and r.json()["warnings"]
    assert list(empty_root.rglob("*")) == []

    no_tbl = tmp_path / "no_table_harness"
    _seed_harness_db(no_tbl / "state" / "registries.db", include_tables=False)
    (no_tbl / "state" / "status.json").write_text("{bad json", encoding="utf-8")
    (no_tbl / "state" / "algorithm_memory").mkdir(parents=True)
    (no_tbl / "state" / "algorithm_memory" / "mainline_anchors.json").write_text("{corrupt", encoding="utf-8")
    c_bad = TestClient(app_mod.create_app(db, harness_root=no_tbl))
    ov, al = c_bad.get("/api/harness/overview").json(), c_bad.get("/api/harness/algorithms").json()
    assert ov["degraded"] is True and len(ov["warnings"]) >= 2 and ov["total_factors"] == 0
    assert al["degraded"] is True and al["warnings"] and al["mainline_anchors"] == []


@pytest.mark.parametrize(
    ("score", "expected"),
    [(60.0, "elite"), (59.99, "strong"), (45.0, "strong"), (44.99, "moderate"), (30.0, "moderate"),
     (29.99, "weak"), (15.0, "weak"), (14.99, "marginal"), (0.0, "marginal"), (-2.0, "marginal"),
     (None, "unscored"), (float("nan"), "unscored")],
)
def test_score_tiers_boundaries(score: float | None, expected: str) -> None:
    assert hp.classify_score_tier(score) == expected


def test_lineage_intersection_filters_coverage_and_algorithms(harness_env: dict[str, Path]) -> None:
    client = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=harness_env["h_reg"]))
    lin = client.get("/api/harness/lineage", params={"pool_id": "pool_alpha", "taxonomy_l1": "momentum", "status": "promoted"}).json()
    assert lin["total_count"] == 1 and lin["factors"][0]["factor_id"] == "f_mom_1" and lin["factors"][0]["score_tier"] == "elite"
    val_lin = client.get("/api/harness/lineage", params={"pool_id": "pool_beta", "search": "val_1"}).json()
    assert val_lin["total_count"] == 1 and val_lin["factors"][0]["latest_score"] == pytest.approx(33.5) and val_lin["factors"][0]["score_tier"] == "moderate"
    cov = client.get("/api/harness/coverage").json()
    assert cov["score_tiers"] == ["elite", "strong", "moderate", "weak", "marginal", "unscored"]
    assert any(r["factor_family"] == "mom_fam" and r["duplicate_count"] == 1 and r["unique_count"] == 1 for r in cov["family_summary"])
    alg_beta = client.get("/api/harness/algorithms", params={"pool_id": "pool_beta"}).json()
    assert [a["combo_id"] for a in alg_beta["mainline_anchors"]] == ["c_beta"]
    alg_def = client.get("/api/harness/algorithms", params={"pool_id": "pool_alpha"}).json()
    assert [a["combo_id"] for a in alg_def["mainline_anchors"]] == ["c_default"] and alg_def["recent_runs"][0]["run_id"] == "alg_r1"


def test_symlink_escape_rejected_without_leak_and_zero_task_manager_dep(harness_env: dict[str, Path], tmp_path: Path) -> None:
    (outside_secret := tmp_path / "outside_secret.json").write_text(json.dumps({"anchors": [{"combo_id": "TOP_SECRET_LEAK"}]}), encoding="utf-8")
    (outside_dir := tmp_path / "outside_dir").mkdir()
    (outside_dir / "mainline_anchors.json").write_text('{"anchors":[{"combo_id":"TOP_SECRET_DIR"}]}', encoding="utf-8")
    hroot = tmp_path / "symlink_harness"
    _seed_harness_db(hroot / "state" / "task_manager.db", with_v1_views=True)
    (alg := hroot / "state" / "algorithm_memory").mkdir(parents=True)
    (alg / "mainline_anchors.json").symlink_to(outside_secret)
    (alg / "pool_beta").symlink_to(outside_dir)
    (hroot / "state" / "status.json").symlink_to(outside_secret)
    client = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=hroot))
    for ep in ("/api/harness/algorithms", "/api/harness/overview"):
        resp = client.get(ep)
        assert resp.status_code == 200 and resp.json()["degraded"] is True and resp.json()["warnings"]
        assert "TOP_SECRET_LEAK" not in resp.text and "TOP_SECRET_DIR" not in resp.text
    for rel in ("tools/dashboard/harness_plugin.py", "tools/dashboard/cli.py", "tools/dashboard/app.py"):
        src = (Path(__file__).resolve().parents[1] / rel).read_text(encoding="utf-8")
        assert "import task_manager" not in src and "from task_manager" not in src


def test_pool_score_prefers_own_evaluation() -> None:
    row = {"factor_id": "f", "pool_id": "A"}
    quals = {"f": [{"pool_id": "A", "score": None}, {"pool_id": "B", "score": 62.0}]}
    scores = {("f", "A"): 12.0, ("f", "B"): 62.0, ("f", ""): 62.0}
    result = hp._enrich_lineage([row], quals, scores, pool_filter="A")
    assert result[0]["latest_score"] == 12.0 and result[0]["score_tier"] == "marginal"
    unscored = hp._enrich_lineage([row], quals, {("f", "B"): 62.0}, pool_filter="A")
    assert unscored[0]["latest_score"] is None and unscored[0]["score_tier"] == "unscored"


@pytest.mark.parametrize("bad_value", [False, True])
def test_algorithm_data_degrades(tmp_path: Path, bad_value: bool) -> None:
    root = tmp_path / "harness"
    _seed_harness_db(root / "state" / "registries.db")
    if bad_value:
        (alg := root / "state" / "algorithm_memory").mkdir(parents=True)
        (alg / "exploration_coverage.json").write_text('{"seen_combo_count": null}', encoding="utf-8")
        (alg / "mainline_anchors.json").write_text('{"anchors": [], "seen_combos": []}', encoding="utf-8")
    payload = hp.build_harness_algorithms_payload(root)
    assert payload["degraded"] is True and payload["warnings"]


@pytest.mark.parametrize("subdir", [None, "pool_beta"])
def test_algorithms_reads_task_manager_native_memory_shapes(tmp_path: Path, subdir: str | None) -> None:
    # Frozen literal from Opus's probe; no producer import.
    alg = tmp_path / "state" / "algorithm_memory"
    if subdir is not None:
        alg = alg / subdir
    alg.mkdir(parents=True)
    (alg / "mainline_anchors.json").write_text(json.dumps({
        "anchors": [{"combo_id": "c1", "factor_ids": ["f1"], "attempt_count": 2, "passed_count": 1}],
        "seen_combo_ids": {"c1": {"combo_id": "c1", "factor_ids": ["f1"]}, "c2": {"combo_id": "c2", "factor_ids": ["f2"]}},
        "updated_at": "2026-12-01T00:00:00Z"}), encoding="utf-8")
    (alg / "factor_exploration_coverage.json").write_text(json.dumps({"total_factors": 3, "eligible_factors": {"f1": {}}, "stock_pool_suffix": "_pool_alpha"}), encoding="utf-8")
    out = hp.build_harness_algorithms_payload(tmp_path, pool_id=subdir or "pool_alpha")
    assert [a["combo_id"] for a in out["mainline_anchors"]] == ["c1"]
    assert out["exploration_coverage"] == {"total_factors": 3, "eligible_factors": {"f1": {}}, "stock_pool_suffix": "_pool_alpha", "seen_combo_count": 2}
    assert out["contract_mode"] == "unavailable" and out["contract_version"] is None
    assert out["degraded"] is False and not out["warnings"]


@pytest.mark.parametrize("filename", ["coverage.json", "exploration_coverage.json"])
def test_algorithm_legacy_coverage_and_seen_combos(tmp_path: Path, filename: str) -> None:
    alg = tmp_path / "state" / "algorithm_memory"
    alg.mkdir(parents=True)
    (alg / filename).write_text('{"eligible_factor_count": 1}', encoding="utf-8")
    (alg / "mainline_anchors.json").write_text('{"anchors": [], "seen_combos": ["c1"]}', encoding="utf-8")
    out = hp.build_harness_algorithms_payload(tmp_path)
    assert out["exploration_coverage"] == {"eligible_factor_count": 1, "seen_combo_count": 1}
    assert out["pools"] == ["default"]
    assert out["contract_mode"] == "unavailable" and out["degraded"] is False


def test_live_wal_warns_without_mutating_snapshot(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db = tmp_path / "state" / "task_manager.db"
    _seed_harness_db(db, with_v1_views=True)
    writer, state_dir, locked = sqlite3.connect(db), db.parent, []
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("DELETE FROM factor_lineage WHERE factor_id='f_mom_1'")
        writer.commit()
        assert writer.execute("SELECT COUNT(*) FROM factor_lineage").fetchone()[0] == 3
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in state_dir.iterdir()}
        assert (state_dir / "task_manager.db-wal").stat().st_size > 0
        locked = [p for p in state_dir.iterdir() if p.is_file()]
        for p in locked:
            os.chmod(p, 0o444)
        os.chmod(state_dir, 0o555)
        try:
            client = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=tmp_path))
            for ep in ("/api/harness/overview", "/api/harness/lineage", "/api/harness/coverage", "/api/harness/algorithms"):
                resp = client.get(ep)
                assert resp.status_code == 200 and (body := resp.json())["degraded"] is True
                assert any("WAL sidecar" in w and "may lag" in w for w in body["warnings"])
                json.dumps(body, allow_nan=False)
                if ep.endswith("/overview"):
                    assert body["total_factors"] == 4
            assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in state_dir.iterdir()} == before
        finally:
            os.chmod(state_dir, 0o755)
            for p in locked:
                os.chmod(p, 0o644)
    finally:
        writer.close()
    assert (ov := hp.build_harness_overview_payload(tmp_path))["total_factors"] == 3 and not ov["warnings"]


def test_direct_unmounted_payloads_agree_with_health() -> None:
    assert hp.inspect_harness_root(None)["harness_attached"] is False
    for build in (hp.build_harness_overview_payload, hp.build_harness_lineage_payload,
                  hp.build_harness_coverage_payload, hp.build_harness_algorithms_payload):
        assert build(None)["harness_attached"] is False


def test_permission_denied_degrades_gracefully(harness_env: dict[str, Path], tmp_path: Path) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 0o000 does not restrict root")
    _seed_harness_db((root := tmp_path / "perm") / "state" / "registries.db")
    (alg := root / "state" / "algorithm_memory").mkdir(parents=True)
    os.chmod(alg, 0o000); os.chmod(root / "state", 0o000)
    try:
        assert TestClient(app_mod.create_app(harness_env["results_db"], harness_root=root / "state" / "nested")).get("/api/health").json()["harness_degraded"] is True
        c2 = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=root))
        for ep in ("/api/harness/overview", "/api/harness/lineage", "/api/harness/coverage", "/api/harness/algorithms"):
            assert (r := c2.get(ep)).status_code == 200 and r.json()["degraded"] is True and r.json()["warnings"]
    finally:
        os.chmod(root / "state", 0o755); os.chmod(alg, 0o755)


def test_db_locator_priority_and_zero_byte_registries_fallback(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db = harness_env["results_db"]
    # C1: 0-byte registries.db + valid task_manager.db -> must select task_manager.db
    ((r_c1 := tmp_path / "c1") / "state").mkdir(parents=True)
    (r_c1 / "state" / "registries.db").write_bytes(b"")
    _seed_harness_db(r_c1 / "state" / "task_manager.db", with_v1_views=True)
    ov1 = TestClient(app_mod.create_app(db, harness_root=r_c1)).get("/api/harness/overview").json()
    assert ov1["db_found"] is True and ov1["db_kind"] == "task_manager.db" and ov1["total_factors"] == 4 and ov1["degraded"] is False

    # C2: only 0-byte registries.db -> db_found False, degraded True, HTTP 200 across preflight and all 4 endpoints
    (r_c2 := tmp_path / "c2" / "state" / "algorithm_memory").mkdir(parents=True)
    (r_c2.parent / "registries.db").write_bytes(b"")
    (r_c2 / "mainline_anchors.json").write_text('{"anchors":[{"combo_id":"c1"}]}', encoding="utf-8")
    c2 = TestClient(app_mod.create_app(db, harness_root=r_c2.parent.parent))
    assert c2.get("/api/health").json()["harness_contract_mode"] == "unavailable"
    for ep in ("/api/harness/overview", "/api/harness/lineage", "/api/harness/coverage", "/api/harness/algorithms"):
        assert (p2 := c2.get(ep).json())["contract_mode"] == "unavailable" and p2["contract_version"] is None and p2["degraded"] and p2["warnings"]
    assert [a["combo_id"] for a in c2.get("/api/harness/algorithms").json()["mainline_anchors"]] == ["c1"]

    # Primary exists as directory -> must NOT fall back to registries.db; C3: absent primary falls back to non-empty registries.db
    (r_dir := tmp_path / "c1_dir" / "state" / "task_manager.db").mkdir(parents=True)
    _seed_harness_db(r_dir.parent / "registries.db")
    assert (ov_dir := hp.build_harness_overview_payload(r_dir.parent.parent))["db_found"] is False and ov_dir["db_kind"] is None and ov_dir["degraded"] and ov_dir["warnings"]
    _seed_harness_db((r_c3 := tmp_path / "c3") / "state" / "registries.db", with_v1_views=False)
    ov3 = TestClient(app_mod.create_app(db, harness_root=r_c3)).get("/api/harness/overview").json()
    assert ov3["db_found"] is True and ov3["db_kind"] == "registries.db" and ov3["contract_mode"] == "compat" and ov3["degraded"] and ov3["total_factors"] == 4 and any("No dashboard_v* read contract declared" in w and "compatibility mode" in w for w in ov3["warnings"])


def test_contract_versions_view_v1_partial_future_and_unsupported_old(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db = harness_env["results_db"]
    def _mk(name: str, sql: str, *, seed: bool = False) -> Path:
        p = tmp_path / name
        _seed_harness_db(p / "state" / "task_manager.db") if seed else (p / "state").mkdir(parents=True)
        with sqlite3.connect(p / "state" / "task_manager.db") as c:
            c.executescript(sql)
        return p

    # C4: view_v1 reads real VIEWs only; plain table stays compat; broken single view keeps healthy views; bad meta -> unavailable
    ov_tbl = hp.build_harness_overview_payload(_mk("c4_tbl", "CREATE TABLE dashboard_v1_meta(contract_version INTEGER); INSERT INTO dashboard_v1_meta VALUES (1);", seed=True))
    assert ov_tbl["contract_mode"] == "compat" and ov_tbl["degraded"] is True and ov_tbl["total_factors"] == 4

    r_v1 = _mk("c4_v1", "CREATE TABLE factor_lineage (factor_id TEXT PRIMARY KEY); INSERT INTO factor_lineage VALUES ('base_stale'); CREATE VIEW dashboard_v1_meta AS SELECT 1 AS view_contract_version, 21 AS schema_version, 'pool_alpha' AS default_pool_id; CREATE VIEW dashboard_v1_factor_lineage AS SELECT 'f_view_1' AS factor_id, 'mod_v' AS factor_module, 'pool_alpha' AS pool_id, 'momentum' AS taxonomy_l1, 'sub' AS taxonomy_l2, 'fam_v' AS factor_family, NULL AS duplicate_of, 'promoted' AS status, '2026-12-02T00:00:00Z' AS updated_at; CREATE VIEW dashboard_v1_pool_qualifications AS SELECT 'f_view_1' AS factor_id, 'pool_alpha' AS pool_id, 'synthesis_eligible' AS status, 70.0 AS score, 'advance' AS latest_decision, '' AS duplicate_cluster_id, 'f_view_1' AS representative_factor_id, 0.1 AS max_abs_rank_corr; CREATE VIEW dashboard_v1_evaluation_history AS SELECT 1 AS id, 'r1' AS run_id, 'f_view_1' AS factor_id, 'pool_alpha' AS pool_id, 70.0 AS score, '2026-12-02T00:00:00Z' AS timestamp;")
    lin4 = TestClient(app_mod.create_app(db, harness_root=r_v1)).get("/api/harness/lineage").json()
    assert lin4["contract_mode"] == "view_v1" and lin4["contract_version"] == 1 and lin4["degraded"] is False and [f["factor_id"] for f in lin4["factors"]] == ["f_view_1"]

    out_bv = hp.build_harness_lineage_payload(_mk("c4_bv", "CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 21 AS schema_version; CREATE VIEW dashboard_v1_factor_lineage AS SELECT 'f1' AS factor_id, 'implemented' AS status; CREATE VIEW dashboard_v1_pool_qualifications AS SELECT * FROM not_yet_migrated; CREATE VIEW dashboard_v1_evaluation_history AS SELECT 'f1' AS factor_id, 'r1' AS run_id, '2026-12-02T00:00:00Z' AS timestamp, 1 AS id, 1 AS score;"))
    assert out_bv["contract_mode"] == "view_v1" and out_bv["contract_version"] == 1 and out_bv["degraded"] is True and out_bv["total_count"] == 1 and any("dashboard_v1_pool_qualifications" in w for w in out_bv["warnings"])

    out_bm = hp.build_harness_overview_payload(_mk("c4_bm", "CREATE VIEW dashboard_v1_meta AS SELECT 21 AS schema_version;", seed=True))
    assert out_bm["contract_mode"] == "unavailable" and out_bm["degraded"] is True and out_bm["total_factors"] == 0

    # C5: partial_future via dashboard_v1_meta(99) and dashboard_v2_meta(2)
    r_fut = _mk("c5_99", "CREATE VIEW dashboard_v1_meta AS SELECT 99 AS contract_version, 30 AS schema_version; CREATE VIEW dashboard_v1_factor_lineage AS SELECT 'f_fut' AS factor_id, 'pool_gamma' AS pool_id, 'value' AS taxonomy_l1, 'ep' AS taxonomy_l2, 'fam_g' AS factor_family, 'evaluated' AS status;")
    ov5a = TestClient(app_mod.create_app(db, harness_root=r_fut)).get("/api/harness/overview").json()
    assert ov5a["contract_mode"] == "partial_future" and ov5a["contract_version"] == 99 and ov5a["degraded"] is True and ov5a["total_factors"] == 1 and any("99" in w and "v1" in w for w in ov5a["warnings"])
    ov5b = TestClient(app_mod.create_app(db, harness_root=_mk("c5_v2", "CREATE VIEW dashboard_v2_meta AS SELECT 2 AS contract_version, 25 AS schema_version;"))).get("/api/harness/overview").json()
    assert ov5b["contract_mode"] == "partial_future" and ov5b["contract_version"] == 2 and ov5b["degraded"] is True and ov5b["total_factors"] == 0

    # C6: unsupported_old via dashboard_v1_meta(contract_version=0) -> empty payloads, base table ignored
    r_old = _mk("c6_old", "CREATE VIEW dashboard_v1_meta AS SELECT 0 AS contract_version, 10 AS schema_version;", seed=True)
    (r_old / "state" / "status.json").write_text('{"round": 9}', encoding="utf-8")
    (r_old / "state" / "algorithm_memory").mkdir(parents=True)
    (r_old / "state" / "algorithm_memory" / "mainline_anchors.json").write_text('{"anchors": [{"combo_id": "should_hide"}]}', encoding="utf-8")
    c6 = TestClient(app_mod.create_app(db, harness_root=r_old))
    for ep in ("/api/harness/overview", "/api/harness/lineage", "/api/harness/coverage", "/api/harness/algorithms"):
        body = c6.get(ep).json()
        assert body["contract_mode"] == "unsupported_old" and body["contract_version"] == 0 and body["degraded"] is True and any(">= 1" in w for w in body["warnings"])
    assert c6.get("/api/harness/overview").json()["total_factors"] == 0 and c6.get("/api/harness/overview").json()["status_summary"] is None
    assert c6.get("/api/harness/lineage").json()["factors"] == [] and c6.get("/api/harness/algorithms").json()["mainline_anchors"] == []


def test_status_summary_allowlist_manifest_and_pool_precedence(harness_env: dict[str, Path], tmp_path: Path) -> None:
    assert not hasattr(hp, "DEFAULT_POOL_ID")
    # C7: status_summary forwards strict allowlist/types only and strips paths
    _seed_harness_db((r_c7 := tmp_path / "c7") / "state" / "task_manager.db", with_v1_views=True)
    (r_c7 / "state" / "status.json").write_text(json.dumps({
        "round": 5, "total": True, "ts": "/example/secret/bad_ts", "paper_source": "/example/secret/papers/ideas.md",
        "repo_root": "/example/secret/repo", "db_path": "/abs/x.db", "runs_path": "/abs/runs.jsonl",
        "metrics_refresh_session_progress": {"done": 2, "secret_note": "/example/secret/x", "nested_list": ["/example/secret/y"]},
    }), encoding="utf-8")
    resp7 = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=r_c7)).get("/api/harness/overview")
    assert resp7.json()["status_summary"] == {"round": 5, "paper_source": "ideas.md", "metrics_refresh_session_progress": {"done": 2}}
    assert "/example/secret" not in resp7.text and "/abs/" not in resp7.text

    # C9: dashboard_manifest.json allowlist + intra-root & outside symlink escape + invalid manifest dir
    (outside := tmp_path / "outside_c9.json").write_text('{"anchors": [{"combo_id": "SECRET_ESCAPE"}]}', encoding="utf-8")
    _seed_harness_db((r_c9 := tmp_path / "c9") / "state" / "task_manager.db", with_v1_views=True)
    (alg := r_c9 / "state" / "algorithm_memory").mkdir(parents=True)
    (r_c9 / "state" / "dashboard_manifest.json").write_text(json.dumps({"allowed_paths": ["algorithm_memory/factor_exploration_coverage.json", "algorithm_memory/pool_beta/mainline_anchors.json", "/example/secret/unsafe_pat"]}), encoding="utf-8")
    (alg / "factor_exploration_coverage.json").write_text('{"eligible_factor_count": 3, "stock_pool_suffix": "_pool_alpha"}', encoding="utf-8")
    (alg / "mainline_anchors.json").write_text('{"anchors": [{"combo_id": "SECRET_UNLISTED"}]}', encoding="utf-8")
    (alg / "recent_runs.json").symlink_to(alg / "mainline_anchors.json")
    (alg / "pool_beta").mkdir()
    (alg / "pool_beta" / "mainline_anchors.json").symlink_to(outside)
    resp9 = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=r_c9)).get("/api/harness/algorithms")
    b9 = resp9.json()
    assert b9["degraded"] is True and b9["warnings"] and b9["mainline_anchors"] == [] and b9["recent_runs"] == [] and b9["exploration_coverage"]["eligible_factor_count"] == 3
    assert "SECRET_UNLISTED" not in resp9.text and "SECRET_ESCAPE" not in resp9.text and "unsafe_pat" not in resp9.text
    (r_c9 / "state" / "dashboard_manifest.json").unlink()
    (r_c9 / "state" / "dashboard_manifest.json").mkdir()
    assert (b9_dir := hp.build_harness_algorithms_payload(r_c9))["degraded"] is True and b9_dir["exploration_coverage"] == {}

    # Default pool label precedence & consistent override on root records without clobbering subdirs
    (alg_p := (r_p := tmp_path / "pool_prec") / "state" / "algorithm_memory").mkdir(parents=True)
    (alg_p / "mainline_anchors.json").write_text('{"anchors": [{"combo_id": "c1", "pool_id": "pool_alpha"}]}', encoding="utf-8")
    ov_p = hp.build_harness_algorithms_payload(r_p, pool_id="pool_beta", default_pool_id="pool_beta")
    assert ov_p["pools"] == ["pool_beta"] and [(a["combo_id"], a["pool_id"]) for a in ov_p["mainline_anchors"]] == [("c1", "pool_beta")]
    (alg_p / "mainline_anchors.json").write_text('{"anchors": [{"combo_id": "c1"}]}', encoding="utf-8")
    assert hp.build_harness_algorithms_payload(r_p)["pools"] == ["default"]
    _seed_harness_db(r_p / "state" / "task_manager.db", with_v1_views=False)
    (alg_p / "pool_beta").mkdir(); (alg_p / "pool_beta" / "mainline_anchors.json").write_text('{"anchors": [{"combo_id": "c2"}]}', encoding="utf-8")
    assert "pool_alpha" in hp.build_harness_algorithms_payload(r_p)["pools"]
    (alg_p / "factor_exploration_coverage.json").write_text('{"stock_pool_suffix": "_pool_gamma"}', encoding="utf-8")
    assert "pool_gamma" in hp.build_harness_algorithms_payload(r_p)["pools"]
    with sqlite3.connect(r_p / "state" / "task_manager.db") as conn:
        conn.executescript("CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 21 AS schema_version, 'pool_meta' AS default_pool_id; CREATE VIEW dashboard_v1_factor_lineage AS SELECT * FROM factor_lineage; CREATE VIEW dashboard_v1_pool_qualifications AS SELECT * FROM factor_pool_qualifications; CREATE VIEW dashboard_v1_evaluation_history AS SELECT * FROM evaluation_history;")
    assert {"pool_meta", "pool_beta"} <= set(hp.build_harness_algorithms_payload(r_p)["pools"]) and "pool_explicit" in hp.build_harness_algorithms_payload(r_p, default_pool_id="pool_explicit")["pools"]


@pytest.mark.parametrize("meta", ["0 AS contract_version, 21 AS schema_version", "21 AS schema_version"])
def test_unavailable_contract_preserves_db_location(tmp_path: Path, meta: str) -> None:
    (db := tmp_path / "state" / "task_manager.db").parent.mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE VIEW dashboard_v1_meta AS SELECT " + meta)
    pre, ov = hp.inspect_harness_root(tmp_path), hp.build_harness_overview_payload(tmp_path)
    assert pre["harness_db_found"] is True and ov["db_found"] is True
    assert ov["db_kind"] == pre["harness_db_kind"] == "task_manager.db" and ov["contract_mode"] == pre["harness_contract_mode"]
    assert ov["degraded"] and ov["total_factors"] == 0 and ov["status_summary"] is None


def test_c9_subdir_alias_bypass_and_container_escapes(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db = harness_env["results_db"]
    get_alg = lambda root: TestClient(app_mod.create_app(db, harness_root=root)).get("/api/harness/algorithms")
    _seed_harness_db((r_a := tmp_path / "c9_alias") / "state" / "task_manager.db", with_v1_views=True)
    alg = r_a / "state" / "algorithm_memory"
    for d, cid in (("pool_allowed", "c_ok"), ("pool_unlisted", "SECRET_SUBDIR")):
        (alg / d).mkdir(parents=True); (alg / d / "mainline_anchors.json").write_text(json.dumps({"anchors": [{"combo_id": cid}]}), encoding="utf-8")
    (alg / "pool_alias_a").symlink_to(alg / "pool_allowed"); (alg / "pool_alias_b").symlink_to(alg / "pool_unlisted")
    manifest = r_a / "state" / "dashboard_manifest.json"
    manifest.write_text('{"allowed_paths":["algorithm_memory/pool_allowed/**"]}', encoding="utf-8")
    res_a = get_alg(r_a).json()
    assert res_a["degraded"] and res_a["pools"] == ["pool_allowed"] and [(a["combo_id"], a["pool_id"]) for a in res_a["mainline_anchors"]] == [("c_ok", "pool_allowed")]
    manifest.write_text('{"allowed_paths":["algorithm_memory/pool_alias_b/**"]}', encoding="utf-8")
    resp_b = get_alg(r_a)
    assert resp_b.json()["degraded"] and resp_b.json()["pools"] == [] and resp_b.json()["mainline_anchors"] == [] and "SECRET_SUBDIR" not in resp_b.text

    for name, target_sub, link_at in (("c9_esc_alg", "outside_state", "state/algorithm_memory"), ("c9_esc_sub", "state/other_in_state", "state/algorithm_memory/sub_escape")):
        _seed_harness_db((r_e := tmp_path / name) / "state" / "task_manager.db", with_v1_views=True)
        (tgt := r_e / target_sub).mkdir(parents=True)
        (tgt / "mainline_anchors.json").write_text('{"anchors":[{"combo_id":"SECRET_ESC"}]}', encoding="utf-8")
        (r_e / link_at).parent.mkdir(parents=True, exist_ok=True)
        (r_e / link_at).symlink_to(tgt)
        resp_e = get_alg(r_e)
        assert resp_e.status_code == 200 and resp_e.json()["degraded"] and resp_e.json()["warnings"] and "SECRET_ESC" not in resp_e.text and str(tgt) not in resp_e.text


def _seed_p1_p2_db(db_path: Path, *, with_v1_views: bool = False) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            "CREATE TABLE factor_lineage (factor_id TEXT PRIMARY KEY, factor_module TEXT, pool_id TEXT, taxonomy_l1 TEXT, taxonomy_l2 TEXT, factor_family TEXT, duplicate_of TEXT, status TEXT, updated_at TEXT, source_document TEXT, parent_factor_id TEXT, replaced_by TEXT, failure_reasons TEXT);"
            "CREATE TABLE factor_pool_qualifications (factor_id TEXT NOT NULL, pool_id TEXT NOT NULL, status TEXT NOT NULL, score REAL, latest_decision TEXT, duplicate_cluster_id TEXT, representative_factor_id TEXT, max_abs_rank_corr REAL, review_run_id TEXT, protocol_version TEXT, latest_validation_run_id TEXT, validated_source_hash TEXT, updated_at TEXT, evidence_json TEXT, PRIMARY KEY (factor_id, pool_id));"
            "CREATE TABLE evaluation_history (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, factor_id TEXT NOT NULL, pool_id TEXT NOT NULL DEFAULT '', score REAL, metrics TEXT, timestamp TEXT NOT NULL);"
        )
        conn.executemany(
            "INSERT INTO factor_lineage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [("p1", "m1", "pool_alpha", "momentum", "price", "fam_mom", None, "promoted", "2026-12-01T08:00:00Z", "factors/m1.py", None, None, "[]"),
             ("p2", "m2", "pool_alpha", "momentum", "price", "fam_mom", None, "implemented", "2026-12-02T09:00:00Z", "/example/secret/cfg/symbolic_effective_config.json", "p1", None, '["low_ic", "high_corr"]'),
             ("p3", "m3", "pool_alpha", "value", "ep", "fam_val", None, "implemented", "2026-12-02T10:00:00Z", "factors/m3.py", "p2", "p1", '["  "]'),
             ("f_orphan", "mo", "pool_alpha", "value", "bp", "fam_val", None, "archived", "2026-12-01T07:00:00Z", "factors/mo.py", "missing_p", None, '["old_fail"]'),
             ("f_a", "ma", "pool_alpha", "liquidity", "turn", "fam_liq", None, "implemented", "2026-12-02T11:00:00Z", "factors/ma.py", "f_b", None, "bad_json"),
             ("f_b", "mb", "pool_alpha", "liquidity", "turn", "fam_liq", None, "evaluated", "2026-12-01T06:00:00Z", "factors/mb.py", "f_a", None, "[]"),
             ("f_self", "ms", "pool_beta", "quality", "roe", "fam_qual", None, "aligned", "2026-12-01T05:00:00Z", "factors/ms.py", "f_self", None, None)],
        )
        st_obj = {"status": "passed", "period_count": 4, "positive_period_fraction": 0.75, "period_means": {"2025Q1": 0.02}}
        ev_bad_num = json.dumps({"status": "fail", "reason": "low_oos", "frozen_direction": -1, "is_mean": 0.04, "oos_mean": float("nan"), "is_lcb80": 0.01, "oos_lcb80": -0.02, "is_coverage": 0.95, "oos_coverage": 0.9, "is_observation_count": 200, "oos_observation_count": 60, "oos_retention_ratio": float("inf"), "is_temporal_stability": st_obj, "oos_temporal_stability": st_obj, "materialized_path": "/example/secret/x.parquet"})
        ev_ok = json.dumps({"status": "pass", "reason": "ok", "frozen_direction": 1, "is_mean": 0.06, "oos_mean": 0.05, "oos_retention_ratio": 0.83})
        conn.executemany(
            "INSERT INTO factor_pool_qualifications VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [("p1", "pool_alpha", "synthesis_eligible", None, "advance", "c1", "p1", 0.2, "rev_1", "v4", "val_1", "hash_1", "2026-12-02T12:00:00Z", ev_ok),
             ("p2", "pool_alpha", "evidence_blocked", None, "human_review", "", "", None, "rev_blk_a1", "v4", "val_2", "hash_2", "2026-12-02T13:00:00Z", ev_bad_num),
             ("p3", "pool_alpha", "evidence_blocked", None, "human_review", "", "", None, "rev_blk_a2", "v4", "val_3", "hash_3", "2026-12-02T14:00:00Z", "not_json"),
             ("f_a", "pool_alpha", "watch", None, "advance", "", "", None, "rev_w", "v4", "val_4", "hash_4", "2026-12-02T11:00:00Z", ev_ok),
             ("f_self", "pool_beta", "evidence_blocked", None, "human_review", "", "", None, "rev_blk_b", "v4", "val_5", "hash_5", "2026-12-02T15:00:00Z", ev_ok)],
        )
        conn.executemany(
            "INSERT INTO evaluation_history (run_id, factor_id, pool_id, score, metrics, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            [("r_a1", "p1", "pool_alpha", 55.0, json.dumps({"decision": "advance", "task_type": "factor_validation"}), "2026-12-02T10:00:00Z"),
             ("r_a2", "p2", "pool_alpha", None, json.dumps({"decision": "hold", "task_type": "factor_alignment_repair", "secret_path": "/example/secret/run", "internal_score": 99}), "2026-12-02T12:00:00Z"),
             ("r_a3", "p3", "pool_alpha", None, "{bad_metrics", "2026-12-02T12:00:00Z"),
             ("r_b1", "f_self", "pool_beta", 40.0, json.dumps({"decision": "advance", "task_type": "factor_validation"}), "2026-12-02T13:00:00Z")],
        )
        if with_v1_views:
            conn.executescript(
                "CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 22 AS schema_version, 'pool_alpha' AS default_pool_id;"
                "CREATE VIEW dashboard_v1_factor_lineage AS SELECT factor_id, factor_module, pool_id, taxonomy_l1, taxonomy_l2, factor_family, duplicate_of, status, updated_at, CASE WHEN source_document LIKE '/%' THEN 'symbolic_effective_config.json' ELSE source_document END AS source_document, parent_factor_id, replaced_by, failure_reasons FROM factor_lineage;"
                "CREATE VIEW dashboard_v1_pool_qualifications AS SELECT factor_id, pool_id, status, score, latest_decision, duplicate_cluster_id, representative_factor_id, max_abs_rank_corr, review_run_id, protocol_version, latest_validation_run_id, validated_source_hash, updated_at, CASE WHEN factor_id = 'p2' THEN 'fail' ELSE json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.status') END AS evidence_status, CASE WHEN factor_id = 'p2' THEN 'low_oos' ELSE json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.reason') END AS evidence_reason, json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.frozen_direction') AS evidence_frozen_direction, CASE WHEN factor_id = 'p2' THEN 0.04 ELSE json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.is_mean') END AS evidence_is_mean, json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.oos_mean') AS evidence_oos_mean, json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.oos_retention_ratio') AS evidence_oos_retention_ratio, CASE WHEN factor_id = 'p2' THEN json('{\"status\":\"passed\",\"period_count\":4,\"positive_period_fraction\":0.75,\"period_means\":{\"2025Q1\":0.02}}') ELSE json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.is_temporal_stability') END AS evidence_is_temporal_stability, CASE WHEN factor_id = 'p2' THEN json('{\"status\":\"passed\",\"period_count\":4,\"positive_period_fraction\":0.75,\"period_means\":{\"2025Q1\":0.02}}') ELSE json_extract(CASE WHEN json_valid(evidence_json) THEN evidence_json ELSE '{}' END, '$.oos_temporal_stability') END AS evidence_oos_temporal_stability FROM factor_pool_qualifications;"
                "CREATE VIEW dashboard_v1_evaluation_history AS SELECT id, run_id, factor_id, pool_id, score, timestamp, CASE WHEN json_valid(metrics) THEN json_extract(metrics, '$.decision') END AS decision, CASE WHEN json_valid(metrics) THEN json_extract(metrics, '$.task_type') END AS task_type FROM evaluation_history;"
            )


def test_p1_p2_c1_through_c8_compat_and_view_v1(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db = harness_env["results_db"]
    _seed_p1_p2_db((r_compat := tmp_path / "p12_compat") / "state" / "task_manager.db", with_v1_views=False)
    c = TestClient(app_mod.create_app(db, harness_root=r_compat))

    # C1 + C2 + C6 in compat mode (pool_alpha)
    ov_resp = c.get("/api/harness/overview", params={"pool_id": "pool_alpha", "eval_limit": 2})
    assert ov_resp.status_code == 200
    json.dumps(ov := ov_resp.json(), allow_nan=False)
    assert ov["contract_mode"] == "compat" and ov["degraded"] is True
    assert "materialized_path" not in ov_resp.text and "/example/secret" not in ov_resp.text and "secret_path" not in ov_resp.text and "internal_score" not in ov_resp.text
    assert any("failure_reasons" in w and "f_a" in w for w in ov["warnings"]) and any("evidence_json" in w and "p3" in w for w in ov["warnings"])
    assert [r["factor_id"] for r in ov["review_queue"]] == ["p3", "p2"] and [r["review_run_id"] for r in ov["review_queue"]] == ["rev_blk_a2", "rev_blk_a1"]
    p2_ev = ov["review_queue"][1]["admission_evidence"]
    assert p2_ev["evidence_status"] == "fail" and p2_ev["oos_mean"] is None and p2_ev["oos_retention_ratio"] is None and p2_ev["is_observation_count"] == 200
    assert p2_ev["is_temporal_stability"]["period_count"] == 4 and p2_ev["oos_temporal_stability"]["positive_period_fraction"] == 0.75
    assert len(ov["admission_evidence"]) == 4 and [r["factor_id"] for r in ov["rejected_factors"]] == ["p2"] and ov["rejected_factors"][0]["failure_reasons"] == ["low_ic", "high_corr"]
    assert [(e["run_id"], e["decision"], e["task_type"]) for e in ov["recent_evaluations"]] == [("r_a3", None, None), ("r_a2", "hold", "factor_alignment_repair")]

    # C3 + C4 + F6 sorting/filtering on /api/harness/lineage
    lin_all = c.get("/api/harness/lineage", params={"sort_by": "updated_at", "sort_dir": "desc"})
    assert lin_all.status_code == 200 and "/example/secret" not in lin_all.text
    lin = lin_all.json()
    assert lin["family_available"] is False and lin["family_unavailable_reason"]
    assert lin["factors"][0]["factor_id"] == "f_a" and lin["factors"][2]["source_document"] == "symbolic_effective_config.json"
    assert [r["factor_id"] for r in lin["review_queue"]] == ["f_self", "p3", "p2"]
    assert c.get("/api/harness/lineage", params={"pool_id": "pool_alpha", "qualification_status": "evidence_blocked"}).json()["total_count"] == 2
    assert c.get("/api/harness/lineage", params={"pool_id": "pool_alpha", "qualification_status": "unqualified"}).json()["total_count"] == 2
    assert [r["factor_id"] for r in c.get("/api/harness/lineage", params={"sort_by": "evil;DROP"}).json()["factors"]] == ["f_a", "f_b", "f_orphan", "f_self", "p1", "p2", "p3"]
    by_root = {n["factor_id"]: n for n in lin["lineage_tree"]}
    assert by_root["p1"]["children"][0]["factor_id"] == "p2" and by_root["p1"]["children"][0]["children"][0]["factor_id"] == "p3" and by_root["p1"]["children"][0]["children"][0]["replaced_by"] == "p1"
    assert by_root["missing_p"]["is_orphan_parent"] is True and by_root["missing_p"]["children"][0]["factor_id"] == "f_orphan"
    assert by_root["f_b"]["cycle_broken"] is True and by_root["f_b"]["children"][0]["factor_id"] == "f_a" and by_root["f_self"]["cycle_broken"] is True
    assert any("Broken cycle" in w for w in lin["warnings"]) and any("Broken self-loop" in w for w in lin["warnings"])

    # C4 + C8 coverage conservation in compat mode (single-pool & all-pools)
    for pf_arg in ({"pool_id": "pool_alpha"}, {}):
        cov_p, ov_p = c.get("/api/harness/coverage", params=pf_arg).json(), c.get("/api/harness/overview", params=pf_arg).json()
        assert cov_p["family_available"] is False and cov_p["family_summary"] == []
        assert cov_p["qualification_statuses"] == ["synthesis_eligible", "watch", "pending", "redundant", "rejected", "evidence_blocked", "unqualified"]
        assert sum(cell["count"] for cell in cov_p["qualification_cells"]) == ov_p["total_factors"]

    # C5 + view_v1 flattened evidence & eval columns
    _seed_p1_p2_db((r_v1 := tmp_path / "p12_v1") / "state" / "task_manager.db", with_v1_views=True)
    cv1 = TestClient(app_mod.create_app(db, harness_root=r_v1))
    cov_v1 = cv1.get("/api/harness/coverage").json()
    assert cov_v1["family_available"] is True and cov_v1["family_unavailable_reason"] is None and {f["factor_family"] for f in cov_v1["family_summary"]} == {"fam_mom", "fam_val", "fam_liq", "fam_qual"}
    ov_v1 = cv1.get("/api/harness/overview", params={"pool_id": "pool_alpha"}).json()
    assert ov_v1["contract_mode"] == "view_v1" and ov_v1["review_queue"][1]["admission_evidence"]["evidence_status"] == "fail" and ov_v1["review_queue"][1]["admission_evidence"]["is_temporal_stability"]["period_count"] == 4
    assert [(e["run_id"], e["decision"], e["task_type"]) for e in ov_v1["recent_evaluations"]][:2] == [("r_a3", None, None), ("r_a2", "hold", "factor_alignment_repair")]


@pytest.mark.parametrize("view", [False, True])
def test_temporal_evidence_contract(view: bool) -> None:
    st = {"status": "passed", "period_count": 4, "positive_period_fraction": 0.75, "period_means": {"2025Q1": 0.02}}
    raw_st = {**st, "extra_secret": "leak", "period_means": {"2025Q1": 0.02, "/example/secret/q1": 0.1, "secret_path": 0.2, "../bad": 0.3}}
    keys = ("is_temporal_stability", "oos_temporal_stability")
    row = {f"evidence_{k}": json.dumps(raw_st) for k in keys} if view else {"evidence_json": json.dumps(dict.fromkeys(keys, raw_st))}
    warnings: list[str] = []
    ev, bad = hp._extract_admission_evidence(row, set(row), "f", "pool_alpha", warnings)
    assert not bad and not warnings and all(ev[k] == st for k in keys)


def test_lineage_deep_chain_no_recursion_error(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db_path = (r := tmp_path / "deep_chain") / "state" / "task_manager.db"
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE factor_lineage (factor_id TEXT PRIMARY KEY, pool_id TEXT, taxonomy_l1 TEXT, status TEXT, parent_factor_id TEXT);")
        conn.executemany("INSERT INTO factor_lineage VALUES (?, ?, ?, ?, ?)", [(f"n_{i:04d}", "pool_a", "mom", "implemented", f"n_{i - 1:04d}" if i > 0 else None) for i in range(400)])
    resp = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=r)).get("/api/harness/lineage")
    assert resp.status_code == 200 and len((body := resp.json())["lineage_edges"]) == 399 and len(body["lineage_tree"]) > 1


def test_heatmap_cross_pool_single_vote(tmp_path: Path) -> None:
    db = (root := tmp_path / "h") / "state" / "task_manager.db"
    _seed_p1_p2_db(db)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO factor_pool_qualifications (factor_id,pool_id,status) VALUES (?,?,?)", ("p2", "pool_beta", "synthesis_eligible"))
    cells = lambda pool: {(c["taxonomy_l1"], c["qualification_status"]): c["count"] for c in hp.build_harness_coverage_payload(root, pool_id=pool)["qualification_cells"]}
    assert cells(None)[("momentum", "synthesis_eligible")] == 2 and cells(None)[("momentum", "evidence_blocked")] == 0
    assert cells("pool_alpha")[("momentum", "evidence_blocked")] == 1 and cells("pool_beta")[("momentum", "synthesis_eligible")] == 1


def test_k4_v1_manifest_and_sanitization(harness_env: dict[str, Path], tmp_path: Path) -> None:
    db = harness_env["results_db"]
    _seed_harness_db((r := tmp_path / "k4_root") / "state" / "task_manager.db", with_v1_views=True)
    (alg := r / "state" / "algorithm_memory" / "pool_alpha").mkdir(parents=True)
    (r / "state" / "algorithm_memory" / "factor_semantics.json").write_text(json.dumps({"version": 2, "factors": {"f_mom_1": {"factor_id": "f_mom_1", "class_name": "Mom1", "factor_module": "m1", "theme": "momentum", "semantic_status": "valid", "mechanism_summary": "price trend", "economic_role": "core", "source_path": "/abs/factor.py"}}}), encoding="utf-8")
    (alg / "factor_exploration_coverage.json").write_text(json.dumps({
        "version": 2, "status": "computed", "updated_at": "/example/secret/bad_ts", "eligible_factor_count": 1,
        "stock_pool_suffix": "_pool_alpha", "source_path": "/abs/top_cov.json",
        "redundancy_notes": "secret_note", "internal_blob": {"x": 1},
        "factor_evidence_protocol": {"campaign_id": "camp_1", "method": "expanding", "eval_period": 20, "secret_path": "/abs/proto.json", "unknown_proto": "drop", "data_versions": {"eq": {"bars": {"role": "primary", "table": "daily_bars", "version": "v2", "internal_extra": "drop"}}, "/example/secret/bad": "x"}},
        "eligible_factors": {"f_mom_1": {"class_name": "Mom1", "factor_module": "m1", "quality_tier": "strong", "evidence_status": "ready", "secret_note": "drop"}},
        "factor_evidence": {"f_mom_1": {"status": "ready", "ic_lcb90": 0.03, "annual_sign_consistency": 0.8, "gross_long_short_ir": float("nan"), "coverage": 0.92, "folds": {"2023": {"ic_mean": 0.04, "ic_lcb90": float("inf"), "direction": 1, "bad": float("inf")}, "/example/secret/fold": {"ic_mean": 0.1}}}},
    }), encoding="utf-8")
    manifest = {"schema": "dashboard_manifest.v1", "contract_version": 1, "files": [{"id": "factor_semantics", "schema": "factor_semantics.v2", "version_key": "version", "paths": ["algorithm_memory/factor_semantics.json"], "pool_scope": "shared"}, {"id": "factor_cov", "schema": "factor_cov.v2", "version_key": "version", "paths": ["algorithm_memory/*/factor_exploration_coverage.json"], "pool_scope": "per_pool"}]}
    (r / "state" / "dashboard_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    warnings: list[str] = []
    manifest_obj, m_bad = hp._load_dashboard_manifest(r, r / "state", warnings)
    assert not m_bad and not warnings and manifest_obj is not None and any(p.fullmatch("algorithm_memory/factor_semantics.json") for p in manifest_obj.patterns)

    c = TestClient(app_mod.create_app(db, harness_root=r))
    resp = c.get("/api/harness/algorithms", params={"pool_id": "pool_alpha"})
    assert resp.status_code == 200 and "source_path" not in resp.text and "/abs/" not in resp.text and "/example/secret" not in resp.text
    json.dumps(body := resp.json(), allow_nan=False)
    assert body["degraded"] is False and body["qualified_factor_evidence"]["updated_at"] is None
    assert "redundancy_notes" not in body["exploration_coverage"] and "internal_blob" not in body["exploration_coverage"] and "secret_note" not in body["exploration_coverage"]["eligible_factors"]["f_mom_1"]
    assert body["qualified_factor_evidence"]["factor_evidence_protocol"] == {"campaign_id": "camp_1", "method": "expanding", "eval_period": 20, "data_versions": {"eq": {"bars": {"role": "primary", "table": "daily_bars", "version": "v2"}}}}
    f1 = body["qualified_factor_evidence"]["factors"][0]
    assert f1["factor_id"] == "f_mom_1" and f1["theme"] == "momentum" and f1["gross_long_short_ir"] is None
    assert "bad" not in f1["folds"]["2023"] and "/example/secret/fold" not in f1["folds"] and f1["folds"]["2023"]["ic_lcb90"] is None and f1["folds"]["2023"]["direction"] == 1

    for bad_sfx in ("_/example/secret/x", "_../bad"):
        (bad_alg := tmp_path / f"bad_{abs(hash(bad_sfx))}" / "state" / "algorithm_memory").mkdir(parents=True)
        (bad_alg / "factor_exploration_coverage.json").write_text(json.dumps({"stock_pool_suffix": bad_sfx, "eligible_factors": {"f1": {"class_name": "C"}}}), encoding="utf-8")
        out_bad = hp.build_harness_algorithms_payload(bad_alg.parent.parent)
        assert out_bad["pools"] == ["default"] and "by_pool" not in out_bad["exploration_coverage"] and out_bad["exploration_coverage"]["stock_pool_suffix"] is None
        assert out_bad["qualified_factor_evidence"]["factors"][0]["pool_id"] == "default" and "/example/secret" not in json.dumps(out_bad) and ".." not in json.dumps(out_bad)

    (r / "state" / "dashboard_manifest.json").write_text(json.dumps({"allowed_paths": ["algorithm_memory/pool_alpha/factor_exploration_coverage.json"]}), encoding="utf-8")
    blocked = c.get("/api/harness/algorithms", params={"pool_id": "pool_alpha"}).json()
    assert blocked["degraded"] is True and any("factor_semantics.json" in w for w in blocked["warnings"]) and blocked["qualified_factor_evidence"]["factors"][0]["theme"] is None


def test_k4_retains_valid_factor_ids() -> None:
    ids = {"demo_factor", "demo_path_efficiency"}
    cov = {
        "eligible_factor_count": 2,
        "eligible_factors": {**{fid: {} for fid in ids}, "/example/secret/f": {}, "../escape": {}},
        "factor_evidence_protocol": {"data_versions": {"eq": {"demo_path_efficiency": {"role": "primary", "table": "t", "version": "v1"}}, "secret_path": {"role": "drop"}}},
    }
    qfe = hp._build_qualified_factor_evidence({"pool_demo": cov}, {}, {}, pool_filter="pool_demo")
    assert qfe["eligible_factor_count"] == len(qfe["factors"]) == 2
    assert {f["factor_id"] for f in qfe["factors"]} == ids
    assert qfe["factor_evidence_protocol"] == {"data_versions": {"eq": {"demo_path_efficiency": {"role": "primary", "table": "t", "version": "v1"}}}}
    projected, bad = hp._project_exploration_coverage(cov, "coverage.json", [])
    assert not bad and set(projected["eligible_factors"]) == ids


@pytest.mark.parametrize("suffix", ["pool_alpha", "_pool_alpha"])
def test_r1_r2_semantics_class_name_fallback_ambiguity_and_same_name_subdir(tmp_path: Path, suffix: str) -> None:
    # R1: class_name fallback, stock_pool_suffix fallback (with & without leading '_'), and ambiguity rejection
    (alg1 := (r1 := tmp_path / "r1") / "state" / "algorithm_memory").mkdir(parents=True)
    (alg1 / "factor_semantics.json").write_text(json.dumps({"version": 2, "factors": {
        "AlphaMom": {"factor_id": "AlphaMom", "class_name": "AlphaMom", "theme": "momentum", "semantic_status": "ready", "mechanism_summary": "trend", "economic_role": "core"},
        "BareOnly": {"factor_id": "BareOnly", "class_name": "BareOnly", "theme": "quality", "semantic_status": "ready", "mechanism_summary": "roe", "economic_role": "anchor"},
        "DupOne": {"factor_id": "DupOne", "class_name": "SharedDup", "theme": "value", "semantic_status": "ready"},
        "DupTwo": {"factor_id": "DupTwo", "class_name": "SharedDup", "theme": "liquidity", "semantic_status": "stale"},
    }}), encoding="utf-8")
    (alg1 / "factor_exploration_coverage.json").write_text(json.dumps({"version": 2, "stock_pool_suffix": suffix, "eligible_factor_count": 3, "eligible_factors": {
        "AlphaMom_pool_alpha": {"class_name": "AlphaMom", "quality_tier": "strong", "evidence_status": "ready"},
        "BareOnly_pool_alpha": {"quality_tier": "moderate", "evidence_status": "ready"},
        "SharedDup_pool_alpha": {"class_name": "SharedDup", "quality_tier": "weak", "evidence_status": "ready"},
    }}), encoding="utf-8")
    by_id1 = {f["factor_id"]: f for f in hp.build_harness_algorithms_payload(r1, pool_id="pool_alpha")["qualified_factor_evidence"]["factors"]}
    assert by_id1["AlphaMom_pool_alpha"]["theme"] == "momentum" and by_id1["AlphaMom_pool_alpha"]["economic_role"] == "core"
    assert by_id1["BareOnly_pool_alpha"]["theme"] == "quality" and by_id1["BareOnly_pool_alpha"]["mechanism_summary"] == "roe"
    assert by_id1["SharedDup_pool_alpha"]["theme"] is None and by_id1["SharedDup_pool_alpha"]["semantic_status"] is None

    # R2: subdir matching root_pool_label overrides root semantics without shadowing + **/ glob
    (alg2 := (r2 := tmp_path / "r2") / "state" / "algorithm_memory").mkdir(parents=True)
    (alg2 / "pool_alpha").mkdir()
    (alg2 / "factor_semantics.json").write_text(json.dumps({"version": 2, "factors": {"AlphaMom": {"class_name": "AlphaMom", "theme": "root_theme", "semantic_status": "root_status"}}}), encoding="utf-8")
    (alg2 / "pool_alpha" / "factor_semantics.json").write_text(json.dumps({"version": 2, "factors": {"AlphaMom": {"class_name": "AlphaMom", "theme": "pool_override", "semantic_status": "override_status"}}}), encoding="utf-8")
    (alg2 / "factor_exploration_coverage.json").write_text(json.dumps({"version": 2, "stock_pool_suffix": "", "eligible_factors": {"AlphaMom_pool_alpha": {"class_name": "AlphaMom"}}}), encoding="utf-8")
    (r2 / "state" / "dashboard_manifest.json").write_text(json.dumps({"schema": "dashboard_manifest.v1", "contract_version": 1, "default_pool_id": "pool_alpha", "files": [
        {"id": "factor_semantics", "schema": "factor_semantics.v2", "version_key": "version", "paths": ["algorithm_memory/**/factor_semantics.json"]},
        {"id": "factor_exploration_coverage", "schema": "factor_exploration_coverage.v2", "version_key": "version", "paths": ["algorithm_memory/factor_exploration_coverage.json"]},
    ]}), encoding="utf-8")
    al2 = hp.build_harness_algorithms_payload(r2, pool_id="pool_alpha", default_pool_id="pool_alpha")
    assert al2["degraded"] is False and al2["qualified_factor_evidence"]["factors"][0]["theme"] == "pool_override" and al2["qualified_factor_evidence"]["factors"][0]["semantic_status"] == "override_status"


def test_r3_r4_manifest_default_pool_versions_and_legacy_files(tmp_path: Path) -> None:
    # R3: 2-col meta + manifest default_pool_id + 2 DB pools + empty suffix + legacy run_facts.jsonl
    _seed_harness_db((r3 := tmp_path / "r3") / "state" / "task_manager.db", with_v1_views=False)
    with sqlite3.connect(r3 / "state" / "task_manager.db") as conn:
        conn.executescript("CREATE VIEW dashboard_v1_meta AS SELECT 21 AS schema_version, 1 AS contract_version; CREATE VIEW dashboard_v1_factor_lineage AS SELECT * FROM factor_lineage; CREATE VIEW dashboard_v1_pool_qualifications AS SELECT * FROM factor_pool_qualifications; CREATE VIEW dashboard_v1_evaluation_history AS SELECT * FROM evaluation_history;")
    (r3 / "state" / "status.json").write_text(json.dumps({"round": 7}), encoding="utf-8")
    (alg3 := r3 / "state" / "algorithm_memory").mkdir(parents=True)
    (alg3 / "run_facts.jsonl").write_text(json.dumps({"run_id": "legacy_1", "status": "ok"}) + "\n", encoding="utf-8")
    (alg3 / "factor_semantics.json").write_text(json.dumps({"version": "v2", "factors": {"AlphaMom": {"class_name": "AlphaMom", "theme": "momentum", "semantic_status": "ready"}}}), encoding="utf-8")
    (alg3 / "factor_exploration_coverage.json").write_text(json.dumps({"version": "2", "stock_pool_suffix": "", "eligible_factor_count": 1, "eligible_factors": {"AlphaMom_pool_alpha": {"class_name": "AlphaMom", "evidence_status": "ready"}}}), encoding="utf-8")
    manifest = {"schema": "dashboard_manifest.v1", "contract_version": 1, "default_pool_id": "pool_alpha", "files": [
        {"id": "factor_exploration_coverage", "schema": "factor_exploration_coverage.v2", "version_key": "version", "paths": ["algorithm_memory/factor_exploration_coverage.json", "algorithm_memory/*/factor_exploration_coverage.json"]},
        {"id": "factor_semantics", "schema": "factor_semantics.v2", "version_key": "version", "paths": ["algorithm_memory/factor_semantics.json"]},
    ]}
    (r3 / "state" / "dashboard_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert (ov3 := hp.build_harness_overview_payload(r3))["degraded"] is False and ov3["status_summary"] == {"round": 7}
    assert (al3_all := hp.build_harness_algorithms_payload(r3))["degraded"] is False and not al3_all["warnings"] and "pool_alpha" in al3_all["pools"] and "default" not in al3_all["pools"]
    assert (al3_sel := hp.build_harness_algorithms_payload(r3, pool_id="pool_alpha"))["qualified_factor_evidence"]["factors"][0]["theme"] == "momentum"

    # R4a: DB view_v1 without dashboard_manifest.json -> compat warning + degraded=True
    (r3 / "state" / "dashboard_manifest.json").unlink()
    al_no_man = hp.build_harness_algorithms_payload(r3)
    assert al_no_man["degraded"] is True and any("dashboard_manifest.json" in w and "compatibility" in w for w in al_no_man["warnings"]) and al_no_man["availability"]["qualified_factor_evidence"] is True and len(al_no_man["qualified_factor_evidence"]["factors"]) == 1

    # R4b: file version mismatch (file version=99 vs schema .v2) -> isolated & unavailable
    (r3 / "state" / "dashboard_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (alg3 / "factor_exploration_coverage.json").write_text(json.dumps({"version": 99, "eligible_factors": {"Secret_f": {"class_name": "Secret"}}}), encoding="utf-8")
    al_bad_ver = hp.build_harness_algorithms_payload(r3, pool_id="pool_alpha")
    assert al_bad_ver["degraded"] is True and al_bad_ver["availability"]["qualified_factor_evidence"] is False and al_bad_ver["qualified_factor_evidence"]["factors"] == [] and "Secret_f" not in json.dumps(al_bad_ver) and any("Version mismatch" in w for w in al_bad_ver["warnings"])

    # R4c: manifest contract_version=0 -> isolated; contract_version=99 -> degraded reading known entries
    (alg3 / "factor_exploration_coverage.json").write_text(json.dumps({"version": 2, "eligible_factors": {"AlphaMom_pool_alpha": {"class_name": "AlphaMom"}}}), encoding="utf-8")
    (r3 / "state" / "dashboard_manifest.json").write_text(json.dumps({**manifest, "contract_version": 0}), encoding="utf-8")
    al_cv0 = hp.build_harness_algorithms_payload(r3, pool_id="pool_alpha")
    assert al_cv0["degraded"] is True and al_cv0["availability"]["qualified_factor_evidence"] is False and al_cv0["qualified_factor_evidence"]["factors"] == []
    (r3 / "state" / "dashboard_manifest.json").write_text(json.dumps({**manifest, "contract_version": 99}), encoding="utf-8")
    al_cv99 = hp.build_harness_algorithms_payload(r3, pool_id="pool_alpha")
    assert al_cv99["degraded"] is True and any("exceeds supported max" in w for w in al_cv99["warnings"]) and len(al_cv99["qualified_factor_evidence"]["factors"]) == 1

    # R4d (B2): future manifest with unsupported file schema (.v99) and explicit status schema version mismatch
    (a4d := (s4d := (r4d := tmp_path / "r4d") / "state") / "algorithm_memory").mkdir(parents=True)
    (a4d / "factor_exploration_coverage.json").write_text(json.dumps({"version": 99, "eligible_factors": {"demo_f": {}}}), encoding="utf-8")
    (s4d / "status.json").write_text(json.dumps({"version": 99, "round": 7}), encoding="utf-8")
    (s4d / "dashboard_manifest.json").write_text(json.dumps({"contract_version": 99, "files": [{"id": "factor_exploration_coverage", "schema": "factor_exploration_coverage.v99", "version_key": "version", "paths": ["algorithm_memory/factor_exploration_coverage.json"]}, {"id": "status", "schema": "status.v1", "version_key": "version", "paths": ["status.json"]}]}), encoding="utf-8")
    alg4d = hp.build_harness_algorithms_payload(r4d)
    assert alg4d["degraded"] and not alg4d["availability"]["qualified_factor_evidence"] and alg4d["qualified_factor_evidence"]["factors"] == [] and hp.build_harness_overview_payload(r4d)["status_summary"] is None


def test_r5_availability_and_strict_view_columns(tmp_path: Path) -> None:
    ((r_fut := tmp_path / "fut_only_v2") / "state").mkdir(parents=True)
    with sqlite3.connect(r_fut / "state" / "task_manager.db") as conn:
        conn.execute("CREATE VIEW dashboard_v2_meta AS SELECT 2 AS contract_version, 30 AS schema_version;")
    assert hp.build_harness_overview_payload(r_fut)["availability"] == {"lineage": False, "pool_qualifications": False, "evaluation_history": False}
    assert hp.build_harness_lineage_payload(r_fut)["availability"] == {"lineage": False, "pool_qualifications": False}
    assert hp.build_harness_coverage_payload(r_fut)["availability"] == {"lineage": False, "pool_qualifications": False}

    ((r_part := tmp_path / "v1_missing_qual") / "state").mkdir(parents=True)
    with sqlite3.connect(r_part / "state" / "task_manager.db") as conn:
        conn.executescript("CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 21 AS schema_version; CREATE VIEW dashboard_v1_factor_lineage AS SELECT 'f1' AS factor_id, 'pool_a' AS pool_id, 'implemented' AS status; CREATE VIEW dashboard_v1_evaluation_history AS SELECT 'f1' AS factor_id, 'pool_a' AS pool_id, 'r1' AS run_id, '2026-12-02T00:00:00Z' AS timestamp, 50.0 AS score;")
    ov_p = hp.build_harness_overview_payload(r_part)
    assert ov_p["degraded"] is True and ov_p["availability"] == {"lineage": True, "pool_qualifications": False, "evaluation_history": True} and ov_p["total_factors"] == 1 and len(ov_p["recent_evaluations"]) == 1

    ((r_bad := tmp_path / "v1_bad_eval_col") / "state").mkdir(parents=True)
    with sqlite3.connect(r_bad / "state" / "task_manager.db") as conn:
        conn.executescript("CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 21 AS schema_version; CREATE VIEW dashboard_v1_factor_lineage AS SELECT 'f1' AS factor_id, 'implemented' AS status; CREATE VIEW dashboard_v1_pool_qualifications AS SELECT 'f1' AS factor_id, 'pool_a' AS pool_id, 'watch' AS status; CREATE VIEW dashboard_v1_evaluation_history AS SELECT 'f1' AS factor_id, 'r1' AS run_id, 50.0 AS score;")
    ov_bc = hp.build_harness_overview_payload(r_bad)
    assert ov_bc["degraded"] is True and ov_bc["availability"] == {"lineage": True, "pool_qualifications": True, "evaluation_history": False} and any("dashboard_v1_evaluation_history" in w and "timestamp" in w for w in ov_bc["warnings"])

    # B3: K4 availability depends on valid coverage source in scope & multi-pool partial rejection
    (a_cov := (r_cov := tmp_path / "k4_avail") / "state" / "algorithm_memory").mkdir(parents=True)
    (a_cov / "factor_semantics.json").write_text('{"version":2,"factors":{}}', encoding="utf-8")
    assert hp.build_harness_algorithms_payload(r_cov)["availability"]["qualified_factor_evidence"] is False
    (a_cov / "factor_exploration_coverage.json").write_text(json.dumps({"version": 2, "stock_pool_suffix": "_pool_demo", "eligible_factor_count": 0, "eligible_factors": {}}), encoding="utf-8")
    good_cov = hp.build_harness_algorithms_payload(r_cov, pool_id="pool_demo")
    assert good_cov["availability"]["qualified_factor_evidence"] is True and good_cov["qualified_factor_evidence"]["eligible_factor_count"] == 0
    assert hp.build_harness_algorithms_payload(r_cov, pool_id="pool_other")["availability"]["qualified_factor_evidence"] is False
    (a_cov / "pool_bad").mkdir(); (a_cov / "pool_bad" / "factor_exploration_coverage.json").write_text("{corrupt", encoding="utf-8")
    assert hp.build_harness_algorithms_payload(r_cov)["availability"]["qualified_factor_evidence"] is False
    assert hp.build_harness_algorithms_payload(r_cov, pool_id="pool_demo")["availability"]["qualified_factor_evidence"] is True


@pytest.mark.parametrize(("bad_key", "bad_val"), [("eligible_factors", ["sample_factor"]), ("factor_evidence", ["sample_factor"]), ("eligible_factors", None)])
def test_k4_invalid_evidence_shape_is_not_empty(tmp_path: Path, bad_key: str, bad_val: Any) -> None:
    ((a := (s := tmp_path / "state") / "algorithm_memory") / "pool_bad").mkdir(parents=True)
    (s / "dashboard_manifest.json").write_text(json.dumps({"contract_version": 1, "files": [{"id": "factor_exploration_coverage", "schema": "factor_exploration_coverage.v2", "version_key": "version", "paths": ["algorithm_memory/**/factor_exploration_coverage.json"]}]}), encoding="utf-8")
    (a / "factor_exploration_coverage.json").write_text(json.dumps({"version": 2, "stock_pool_suffix": "_pool_good", "eligible_factor_count": 0, "eligible_factors": {}}), encoding="utf-8")
    (a / "pool_bad" / "factor_exploration_coverage.json").write_text(json.dumps({"version": 2, bad_key: bad_val}), encoding="utf-8")
    get = lambda pool: hp.build_harness_algorithms_payload(tmp_path, pool_id=pool)
    assert get("pool_good")["availability"]["qualified_factor_evidence"] is True
    for pool in (None, "pool_bad"):
        out = get(pool)
        assert not out["availability"]["qualified_factor_evidence"] and any(bad_key in w for w in out["warnings"])


def test_semantics_exact_key_is_order_independent(tmp_path: Path) -> None:
    (a := tmp_path / "state" / "algorithm_memory").mkdir(parents=True)
    (a / "factor_exploration_coverage.json").write_text(json.dumps({
        "version": 2, "stock_pool_suffix": "_p1",
        "eligible_factors": {"Alpha_p1": {"class_name": "Alpha"}},
    }), encoding="utf-8")
    cards = {
        "Alpha": {"factor_id": "Alpha_p1", "class_name": "Alpha", "theme": "new"},
        "Alpha_p1": {"factor_id": "Alpha_p1", "class_name": "Alpha", "theme": "old"},
    }
    for ordered in (cards, dict(reversed(list(cards.items())))):
        (a / "factor_semantics.json").write_text(json.dumps({"version": 2, "factors": ordered}), encoding="utf-8")
        out = hp.build_harness_algorithms_payload(tmp_path, pool_id="p1")
        assert out["qualified_factor_evidence"]["factors"][0]["theme"] == "old"

    for conflict in (
        {"CardA": {"factor_id": "Alpha_p1", "class_name": "Alpha", "theme": "new"}, "CardB": {"factor_id": "Alpha_p1", "class_name": "Alpha", "theme": "old"}},
        {"CardA": {"factor_id": "Alpha_p1", "class_name": "Alpha", "theme": "new"}, "CardB": {"factor_id": "Alpha_p1", "class_name": "Beta", "theme": "old"}},
    ):
        for ordered in (conflict, dict(reversed(list(conflict.items())))):
            (a / "factor_semantics.json").write_text(json.dumps({"version": 2, "factors": ordered}), encoding="utf-8")
            out = hp.build_harness_algorithms_payload(tmp_path, pool_id="p1")
            assert out["qualified_factor_evidence"]["factors"][0]["theme"] is None


def test_pool_scoped_eval_requires_pool_column(tmp_path: Path) -> None:
    (state := (r_v1 := tmp_path / "v1") / "state").mkdir(parents=True)
    with sqlite3.connect(state / "task_manager.db") as c:
        c.executescript(
            "CREATE VIEW dashboard_v1_meta AS SELECT 1 AS contract_version, 22 AS schema_version;"
            "CREATE VIEW dashboard_v1_factor_lineage AS SELECT 'f1' AS factor_id, 'p1' AS pool_id, 'implemented' AS status;"
            "CREATE VIEW dashboard_v1_pool_qualifications AS SELECT 'f1' AS factor_id, 'p1' AS pool_id, 'watch' AS status;"
            "CREATE VIEW dashboard_v1_evaluation_history AS SELECT 'f1' AS factor_id, 'r1' AS run_id, '2026-12-02' AS timestamp;"
        )
    out = hp.build_harness_overview_payload(r_v1, pool_id="p1")
    assert out["degraded"] is True and out["availability"]["evaluation_history"] is False
    assert any("pool_id" in w for w in out["warnings"])

    (c_state := (r_compat := tmp_path / "compat") / "state").mkdir(parents=True)
    with sqlite3.connect(c_state / "task_manager.db") as c:
        c.executescript(
            "CREATE TABLE factor_lineage (factor_id TEXT PRIMARY KEY, pool_id TEXT, status TEXT);"
            "CREATE TABLE factor_pool_qualifications (factor_id TEXT, pool_id TEXT, status TEXT);"
            "CREATE TABLE evaluation_history (factor_id TEXT, run_id TEXT, timestamp TEXT);"
            "INSERT INTO factor_lineage VALUES ('f1', 'p1', 'implemented');"
            "INSERT INTO evaluation_history VALUES ('f1', 'r1', '2026-12-02');"
        )
    out_cp = hp.build_harness_overview_payload(r_compat, pool_id="p1")
    assert out_cp["degraded"] is True and out_cp["availability"]["evaluation_history"] is False and any("pool_id" in w for w in out_cp["warnings"])
    assert hp.build_harness_overview_payload(r_compat)["availability"]["evaluation_history"] is True

    assert hp.build_harness_algorithms_payload(r_v1)["availability"]["algorithm_memory"] is False
    (alg := state / "algorithm_memory").mkdir()
    assert hp.build_harness_algorithms_payload(r_v1)["availability"]["algorithm_memory"] is True
    (state / "dashboard_manifest.json").write_text(json.dumps({"contract_version": 0, "files": []}), encoding="utf-8")
    blocked_alg = hp.build_harness_algorithms_payload(r_v1)
    assert blocked_alg["availability"] == {"qualified_factor_evidence": False, "algorithm_memory": False}
