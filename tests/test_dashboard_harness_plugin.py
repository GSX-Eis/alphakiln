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


def _seed_harness_db(db_path: Path, *, include_tables: bool = True) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        if include_tables:
            conn.executescript(
                "CREATE TABLE factor_lineage (factor_id TEXT PRIMARY KEY, factor_module TEXT NOT NULL, pool_id TEXT NOT NULL, taxonomy_l1 TEXT NOT NULL, taxonomy_l2 TEXT NOT NULL, factor_family TEXT NOT NULL, duplicate_of TEXT, status TEXT NOT NULL, updated_at TEXT NOT NULL);"
                "CREATE TABLE factor_pool_qualifications (factor_id TEXT NOT NULL, pool_id TEXT NOT NULL, status TEXT NOT NULL, score REAL, latest_decision TEXT, duplicate_cluster_id TEXT, representative_factor_id TEXT, max_abs_rank_corr REAL, PRIMARY KEY (factor_id, pool_id));"
                "CREATE TABLE evaluation_history (id INTEGER PRIMARY KEY AUTOINCREMENT, factor_id TEXT NOT NULL, pool_id TEXT NOT NULL DEFAULT '', score REAL, timestamp TEXT NOT NULL);"
            )
            conn.executemany(
                "INSERT INTO factor_lineage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ("f_mom_1", "mom_1", "small_cap_9_rules", "momentum", "price_mom", "mom_fam", None, "promoted", "2026-12-01T10:00:00Z"),
                    ("f_mom_2", "mom_2", "small_cap_9_rules", "momentum", "price_mom", "mom_fam", "f_mom_1", "evaluated", "2026-12-01T10:05:00Z"),
                    ("f_val_1", "val_1", "csi500", "value", "ep", "val_fam", None, "aligned", "2026-12-01T10:10:00Z"),
                    ("f_liq_1", "liq_1", "csi500", "liquidity", "turnover", "liq_fam", None, "implemented", "2026-12-01T10:15:00Z"),
                ],
            )
            conn.executemany(
                "INSERT INTO factor_pool_qualifications VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ("f_mom_1", "small_cap_9_rules", "synthesis_eligible", 62.5, "advance", "c1", "f_mom_1", 0.35),
                    ("f_mom_2", "small_cap_9_rules", "redundant", 46.0, "human_review", "c1", "f_mom_1", 0.96),
                    ("f_val_1", "csi500", "watch", None, "advance", "", "", None),
                ],
            )
            conn.executemany(
                "INSERT INTO evaluation_history (factor_id, pool_id, score, timestamp) VALUES (?, ?, ?, ?)",
                [("f_val_1", "csi500", 18.0, "2026-12-01T09:00:00Z"), ("f_val_1", "csi500", 33.5, "2026-12-01T10:10:00Z")],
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
    _seed_harness_db(h_reg / "state" / "registries.db")
    (h_reg / "state" / "status.json").write_text(json.dumps({"round": 5, "eligible": 1, "recorded": 4}), encoding="utf-8")
    (alg := h_reg / "state" / "algorithm_memory").mkdir(parents=True)
    (alg / "mainline_anchors.json").write_text(json.dumps({"anchors": [{"combo_id": "c_default", "factor_ids": ["f_mom_1"], "attempt_count": 3, "passed_count": 2, "best_metrics": {"sharpe_ratio": 1.8}}], "seen_combos": [{"combo_id": "c_default"}]}), encoding="utf-8")
    (alg / "exploration_coverage.json").write_text(json.dumps({"explored_lanes": 4}), encoding="utf-8")
    (alg / "run_facts.jsonl").write_text(json.dumps({"run_id": "alg_r1", "status": "ok"}) + "\n", encoding="utf-8")
    (alg / "csi500").mkdir()
    (alg / "csi500" / "mainline_anchors.json").write_text(json.dumps({"anchors": [{"combo_id": "c_csi", "factor_ids": ["f_val_1"], "attempt_count": 1, "passed_count": 1, "best_metrics": {"sharpe_ratio": 1.4}}]}), encoding="utf-8")

    h_tm = root / "harness_tm"
    _seed_harness_db(h_tm / "state" / "task_manager.db")
    return {"root": root, "results_db": results_db, "h_reg": h_reg, "h_tm": h_tm}


def test_unmounted_clean_subprocess_zero_sqlite_and_plugin_import(harness_env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    db = harness_env["results_db"]
    (synth := harness_env["root"] / "synthesis").mkdir()
    (backtest := harness_env["root"] / "backtest").mkdir()
    script = (
        "import sys; from fastapi.testclient import TestClient; from tools.dashboard import app as a; "
        f"c = TestClient(a.create_app({str(db)!r})); h = c.get('/api/health').json(); fs = c.get('/api/factor-space').json(); "
        "hs = [c.get(p).json() for p in ('/api/harness/overview', '/api/harness/lineage', '/api/harness/coverage', '/api/harness/algorithms')]; "
        "assert h['harness_attached'] is False and 'factors' in fs; "
        "assert all(x['harness_attached'] is False and x['degraded'] is True for x in hs); "
        "assert 'sqlite3' not in sys.modules and 'tools.dashboard.harness_plugin' not in sys.modules; "
        "from pathlib import Path; from tools.dashboard import cli; "
        f"mounts = dict(synthesis_dir={str(synth)!r}, backtest_dir={str(backtest)!r}); "
        f"pf = cli.run_preflight(Path({str(db)!r}), **mounts); c = TestClient(a.create_app({str(db)!r}, **mounts)); "
        "h = c.get('/api/health').json(); "
        "assert not pf['harness_attached'] and not h['harness_attached'] and h['synthesis_mounted'] and h['backtest_mounted']; "
        "assert c.get('/api/synthesis/runs').json()['mounted'] and c.get('/api/backtest/runs').json()['mounted']; "
        "assert 'sqlite3' not in sys.modules and 'tools.dashboard.harness_plugin' not in sys.modules; "
        "import factor_synthesis as fs; from factor_synthesis import compute_bundle_hash; "
        "assert compute_bundle_hash is fs.strategy_bundle.compute_bundle_hash and set(fs.__all__) <= set(dir(fs))"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=20)
    assert proc.returncode == 0, proc.stderr
    assert cli_mod.main(["--results-db", str(db), "--check-only"], environ={}) == 0
    pf = json.loads(capsys.readouterr().out)
    assert pf["harness_attached"] is False and pf["harness_root"] is None and pf["harness_db_found"] is False and pf["harness_degraded"] is False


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
        assert set(ov["pools"]) == {"csi500", "small_cap_9_rules"}
        assert cli_mod.main(["--results-db", str(db), "--harness-root", str(hroot), "--check-only"], environ={}) == 0
        pf = json.loads(capsys.readouterr().out)
        assert pf["harness_attached"] is True and pf["harness_db_found"] is True and pf["harness_degraded"] is False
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
    lin = client.get("/api/harness/lineage", params={"pool_id": "small_cap_9_rules", "taxonomy_l1": "momentum", "status": "promoted"}).json()
    assert lin["total_count"] == 1 and lin["factors"][0]["factor_id"] == "f_mom_1" and lin["factors"][0]["score_tier"] == "elite"
    val_lin = client.get("/api/harness/lineage", params={"pool_id": "csi500", "search": "val_1"}).json()
    assert val_lin["total_count"] == 1 and val_lin["factors"][0]["latest_score"] == pytest.approx(33.5) and val_lin["factors"][0]["score_tier"] == "moderate"
    cov = client.get("/api/harness/coverage").json()
    assert cov["score_tiers"] == ["elite", "strong", "moderate", "weak", "marginal", "unscored"]
    assert any(r["factor_family"] == "mom_fam" and r["duplicate_count"] == 1 and r["unique_count"] == 1 for r in cov["family_summary"])
    alg_csi = client.get("/api/harness/algorithms", params={"pool_id": "csi500"}).json()
    assert [a["combo_id"] for a in alg_csi["mainline_anchors"]] == ["c_csi"]
    alg_def = client.get("/api/harness/algorithms", params={"pool_id": "small_cap_9_rules"}).json()
    assert [a["combo_id"] for a in alg_def["mainline_anchors"]] == ["c_default"] and alg_def["recent_runs"][0]["run_id"] == "alg_r1"


def test_symlink_escape_rejected_without_leak_and_zero_task_manager_dep(harness_env: dict[str, Path], tmp_path: Path) -> None:
    (outside_secret := tmp_path / "outside_secret.json").write_text(json.dumps({"anchors": [{"combo_id": "TOP_SECRET_LEAK"}]}), encoding="utf-8")
    (outside_dir := tmp_path / "outside_dir").mkdir()
    (outside_dir / "mainline_anchors.json").write_text('{"anchors":[{"combo_id":"TOP_SECRET_DIR"}]}', encoding="utf-8")
    hroot = tmp_path / "symlink_harness"
    _seed_harness_db(hroot / "state" / "registries.db")
    (alg := hroot / "state" / "algorithm_memory").mkdir(parents=True)
    (alg / "mainline_anchors.json").symlink_to(outside_secret)
    (alg / "csi500").symlink_to(outside_dir)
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


@pytest.mark.parametrize("pool_id", [hp.DEFAULT_POOL_ID, "csi500"])
def test_algorithms_reads_task_manager_native_memory_shapes(tmp_path: Path, pool_id: str) -> None:
    # Frozen literal from Opus's probe; no producer import.
    alg = tmp_path / "state" / "algorithm_memory"
    if pool_id != hp.DEFAULT_POOL_ID:
        alg = alg / pool_id
    alg.mkdir(parents=True)
    (alg / "mainline_anchors.json").write_text(json.dumps({
        "anchors": [{"combo_id": "c1", "factor_ids": ["f1"], "attempt_count": 2, "passed_count": 1}],
        "seen_combo_ids": {"c1": {"combo_id": "c1", "factor_ids": ["f1"]}, "c2": {"combo_id": "c2", "factor_ids": ["f2"]}},
        "updated_at": "2026-12-01T00:00:00Z"}), encoding="utf-8")
    (alg / "factor_exploration_coverage.json").write_text(json.dumps({"total_factors": 3, "eligible_factors": {"f1": {}}}), encoding="utf-8")
    out = hp.build_harness_algorithms_payload(tmp_path, pool_id=pool_id)
    assert [a["combo_id"] for a in out["mainline_anchors"]] == ["c1"]
    assert out["exploration_coverage"] == {"total_factors": 3, "eligible_factors": {"f1": {}}, "seen_combo_count": 2}
    assert out["degraded"] is False and not out["warnings"]


@pytest.mark.parametrize("filename", ["coverage.json", "exploration_coverage.json"])
def test_algorithm_legacy_coverage_and_seen_combos(tmp_path: Path, filename: str) -> None:
    alg = tmp_path / "state" / "algorithm_memory"
    alg.mkdir(parents=True)
    (alg / filename).write_text('{"eligible_factor_count": 1}', encoding="utf-8")
    (alg / "mainline_anchors.json").write_text('{"anchors": [], "seen_combos": ["c1"]}', encoding="utf-8")
    out = hp.build_harness_algorithms_payload(tmp_path)
    assert out["exploration_coverage"] == {"eligible_factor_count": 1, "seen_combo_count": 1}
    assert out["degraded"] is False


def test_live_wal_warns_without_mutating_snapshot(tmp_path: Path) -> None:
    db = tmp_path / "state" / "registries.db"
    _seed_harness_db(db)
    writer = sqlite3.connect(db)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("DELETE FROM factor_lineage WHERE factor_id='f_mom_1'")
        writer.commit()
        assert writer.execute("SELECT COUNT(*) FROM factor_lineage").fetchone()[0] == 3
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in db.parent.iterdir()}
        assert (db.parent / "registries.db-wal").stat().st_size > 0
        overview = hp.build_harness_overview_payload(tmp_path)
        assert overview["total_factors"] == 4
        for payload in (overview, hp.build_harness_lineage_payload(tmp_path), hp.build_harness_coverage_payload(tmp_path)):
            assert any("WAL sidecar" in w and "may lag" in w for w in payload["warnings"])
        assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in db.parent.iterdir()} == before
    finally:
        writer.close()
    overview = hp.build_harness_overview_payload(tmp_path)
    assert overview["total_factors"] == 3 and not overview["warnings"]


def test_direct_unmounted_payloads_agree_with_health() -> None:
    assert hp.inspect_harness_root(None)["harness_attached"] is False
    for build in (hp.build_harness_overview_payload, hp.build_harness_lineage_payload,
                  hp.build_harness_coverage_payload, hp.build_harness_algorithms_payload):
        assert build(None)["harness_attached"] is False


def test_permission_denied_degrades_gracefully(harness_env: dict[str, Path], tmp_path: Path) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 0o000 does not restrict root")
    root = tmp_path / "perm_harness"
    _seed_harness_db(root / "state" / "registries.db")
    (alg := root / "state" / "algorithm_memory").mkdir(parents=True)
    os.chmod(alg, 0o000)
    os.chmod(root / "state", 0o000)
    try:
        client = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=root / "state" / "nested"))
        assert client.get("/api/health").json()["harness_degraded"] is True
        client2 = TestClient(app_mod.create_app(harness_env["results_db"], harness_root=root))
        for ep in ("/api/harness/overview", "/api/harness/lineage", "/api/harness/coverage", "/api/harness/algorithms"):
            resp = client2.get(ep)
            assert resp.status_code == 200 and resp.json()["degraded"] is True and resp.json()["warnings"]
    finally:
        os.chmod(root / "state", 0o755)
        os.chmod(alg, 0o755)
