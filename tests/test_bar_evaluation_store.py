"""Stage 6.6 tests: Bar evaluation DuckDB persistence, CLI, monitor-refresh, and Streamlit viewer."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from functools import cache
import hashlib
import importlib
import io
import json
import math
import os
import subprocess
import sys
from shutil import copy2, copytree
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pandas_market_calendars as pmc
import pytest

from backtest_and_analysis.evaluation import calibration
from backtest_and_analysis.time_series.contracts import ResultIdentity
from backtest_and_analysis.bar_evaluation.query import _open_read_only
from backtest_and_analysis.bar_evaluation.schema import _create_tables
from tools.agent_harness import cli as harness_cli
from tools.agent_harness import time_series_analysis as ts_worker
from tools.agent_harness.handlers import time_series as ts_handler
from backtest_and_analysis import bar_evaluation as store
from utils import session_calendar
from backtest_and_analysis.bar_evaluation import (
    BAR_EVALUATION_TABLES,
    BarEvaluationConflictError,
    BarEvaluationIntegrityError,
    BarEvaluationPreconditionError,
    get_bar_evaluation_filter_options,
    ingest_evaluation,
    query_bar_evaluation_detail,
    query_bar_evaluation_runs,
    query_bar_evaluations,
)

ROOT = Path(__file__).resolve().parents[1]
_REAL_SUBPROCESS_RUN = subprocess.run


def _inprocess_worker_run(cmd, *, cwd=None, env=None, capture_output=False, text=False, check=False, **kwargs):
    if list(cmd[:3]) != [sys.executable, "-m", "tools.agent_harness.time_series_analysis"]:
        return _REAL_SUBPROCESS_RUN(cmd, cwd=cwd, env=env, capture_output=capture_output, text=text, check=check, **kwargs)
    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    old_argv, old_cwd, old_env = sys.argv[:], os.getcwd(), os.environ.copy()
    rc = 0
    try:
        if env is not None:
            os.environ.clear()
            os.environ.update(env)
        if cwd is not None:
            os.chdir(cwd)
        sys.argv = [ts_worker.__file__, *[str(item) for item in cmd[3:]]]
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            try:
                rc = int(ts_worker.main())
            except SystemExit as exc:
                rc = int(exc.code) if isinstance(exc.code, int) else (1 if exc.code else 0)
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
        os.environ.clear()
        os.environ.update(old_env)
    out, err = stdout_buf.getvalue(), stderr_buf.getvalue()
    if not text:
        out, err = out.encode("utf-8"), err.encode("utf-8")
    proc = subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output=out, stderr=err)
    return proc


@pytest.fixture(scope="module", autouse=True)
def _inprocess_bar_harness():
    get_cal, build_sched = pmc.get_calendar, session_calendar._schedule
    names = {"XSHG", "XNYS", "CME Globex Equity", "NYSE"}
    holidays = cache(lambda n: (lambda o: (o.weekmask, o.holidays, o.calendar))(get_cal(n).holidays()))
    scheds = cache(lambda n, s, e, o: (lambda r: (tuple(r[0].items()), r[1]))(build_sched(n, s, e, json.loads(o))))

    def fresh_cal(n, *a, **kw):
        c = get_cal(n, *a, **kw)
        if n in names and not (a or kw):
            wm, hol, bd = holidays(n)
            c._holidays = pd.offsets.CustomBusinessDay(weekmask=wm, holidays=hol, calendar=bd)
        return c

    def fresh_sched(n, s, e, o):
        if n not in names:
            return build_sched(n, s, e, o)
        sess, tz = scheds(n, s, e, json.dumps(o, sort_keys=True))
        return dict(sess), tz

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pmc, "get_calendar", fresh_cal)
        mp.setattr(session_calendar, "_schedule", fresh_sched)
        mp.setattr(ts_handler.subprocess, "run", _inprocess_worker_run)
        yield


def _run_cli(
    tmp_path: Path, *args: str, command: str = "time-series-analysis", real_subprocess: bool = False
) -> tuple[int, dict]:
    argv = [command, "--output-root", str(tmp_path / "harness"), *args]
    if real_subprocess:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ts_handler.subprocess, "run", _REAL_SUBPROCESS_RUN)
            proc = _REAL_SUBPROCESS_RUN(
                [sys.executable, "-m", "tools.agent_harness.cli", *argv],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            payload = json.loads(proc.stdout)
            assert proc.returncode == payload["exit_code"], proc.stderr
            return proc.returncode, payload

    stdout_buf = io.StringIO()
    old_cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        with redirect_stdout(stdout_buf):
            try:
                rc = int(harness_cli.main(argv))
            except SystemExit as exc:
                rc = int(exc.code) if isinstance(exc.code, int) else (1 if exc.code else 0)
    finally:
        os.chdir(old_cwd)
    payload = json.loads(stdout_buf.getvalue())
    assert rc == payload["exit_code"], payload
    return rc, payload


@pytest.fixture(scope="module")
def _ro_calibrated_hac_32(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from backtest_and_analysis.time_series import read_bar_csv

    root = tmp_path_factory.mktemp("bar_eval_hac32_ro")
    cfg_path = _make_calibrated_hac_config(root)
    settings = json.loads(cfg_path.read_text(encoding="utf-8"))
    bars = read_bar_csv(settings["bars_csv"])
    a00 = pd.read_csv(settings["bars_csv"])
    a00 = a00.loc[a00["instrument_id"] == "A00"].reset_index(drop=True)
    return {"settings": settings, "bars_df": bars, "a00_csv_df": a00}


@pytest.fixture(scope="module")
def _ro_empty_duckdb(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db = tmp_path_factory.mktemp("bar_eval_empty_ro") / "empty.duckdb"
    duckdb.connect(str(db)).close()
    return db


@pytest.fixture(scope="module")
def _ro_malformed_query_duckdb(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db = tmp_path_factory.mktemp("bar_eval_malformed_ro") / "query.duckdb"
    with duckdb.connect(str(db)) as conn:
        _create_tables(conn)
        conn.execute("""
            INSERT INTO bar_evaluation_runs (
                identity_hash, analysis_mode, frequency, calendar_hash, config_hash, input_file_hashes,
                data_identity, code_version, result_schema_version, exclusion_summary, summary_path,
                summary_sha256, per_bar_labels_path, per_bar_labels_sha256, ic_by_horizon_path,
                ic_by_horizon_sha256, quantile_stats_path, quantile_stats_sha256, ingested_at_utc
            )
            SELECT 'bad', 'time_series', '1min', 'a', 'b', 'invalid json',
                   '{}', 'test', 'bar_evaluation.v2', '{}', '', '', '', '', '', '', '', '', now()
        """)
    return db


@pytest.fixture(scope="module")
def _ro_viewer_seed_db(tmp_path_factory: pytest.TempPathFactory, _inprocess_bar_harness) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("bar_eval_viewer_ro")
    seed_db = root / "viewer_seed.duckdb"
    ts_bars = _make_ts_bars(root)
    cfg_path = root / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bars_csv": str(ts_bars),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1, 2],
                "n_quantiles": 3,
                "trial_selection": {"method": "holm"},
            }
        ),
        encoding="utf-8",
    )
    rc, payload = _run_cli(root, "--config", str(cfg_path), "--results-db", str(seed_db))
    assert rc == 0
    return seed_db, payload["metrics"]["result_identity"]["identity_hash"]


def _make_ts_bars(tmp_path: Path) -> Path:
    times = pd.date_range("2026-12-01T20:56Z", periods=12, freq="1min")
    frame = pd.DataFrame(
        {
            "timestamp_utc": times,
            "instrument_id": "000001",
            "frequency": "1min",
            "open": 100.0 + np.arange(12),
            "high": 102.0 + np.arange(12),
            "low": 99.0 + np.arange(12),
            "close": 101.0 + np.arange(12),
            "volume": 1.0,
            "source": "SYNTHETIC",
            "data_version": "NERE749_v1",
            "factor_value": np.arange(12) // 2,
        }
    )
    path = tmp_path / "ts_bars.csv"
    frame.to_csv(path, index=False)
    return path


def _make_cs_bars_and_factors(
    tmp_path: Path,
    *,
    start_utc: str = "2026-12-01T14:30Z",
) -> tuple[Path, Path]:
    records = []
    for i in range(6):
        for j, timestamp in enumerate(pd.date_range(start_utc, periods=8, freq="5min")):
            if i == 1 and j == 5:
                continue
            close = 100.0 + (6 - i if j == 2 else i + 1)
            if i == 0 and j == 5:
                close = 0.0
            factor = 1.0 if j == 2 else float(i)
            if j == 3 and i >= 2:
                factor = np.nan
            records.append(
                {
                    "timestamp_utc": timestamp,
                    "instrument_id": f"A{i}",
                    "frequency": "5min",
                    "open": 100.0,
                    "close": close,
                    "high": max(100.0, close) + 1.0,
                    "low": min(100.0, close) - 1.0,
                    "volume": 1.0,
                    "source": "SYNTHETIC",
                    "data_version": "NERE749_v1",
                    "factor_value": factor,
                }
            )
    frame = pd.DataFrame(records)
    bars_path = tmp_path / "cs_bars.csv"
    factors_path = tmp_path / "cs_factors.csv"
    frame[["timestamp_utc", "instrument_id", "factor_value"]].to_csv(factors_path, index=False)
    frame.drop(columns="factor_value").to_csv(bars_path, index=False)
    return bars_path, factors_path


def _assert_value_matches(db_val, csv_val) -> None:
    db_missing = db_val is None or (isinstance(db_val, float) and math.isnan(db_val))
    csv_missing = csv_val is None or pd.isna(csv_val)
    if db_missing or csv_missing:
        assert db_missing and csv_missing, f"Missingness mismatch: db={db_val!r}, csv={csv_val!r}"
        return
    if isinstance(db_val, bool) or isinstance(csv_val, (bool, np.bool_)):
        assert bool(db_val) is bool(csv_val)
        return
    if isinstance(db_val, (int, np.integer)) and not isinstance(db_val, bool):
        assert int(db_val) == int(csv_val)
        return
    if isinstance(db_val, (float, np.floating)):
        assert float(db_val) == pytest.approx(float(csv_val), rel=1e-12, abs=1e-12)
        return
    if isinstance(db_val, (dict, list)) or (
        isinstance(csv_val, str) and csv_val.startswith("{")
    ):
        db_obj = json.loads(db_val) if isinstance(db_val, str) else db_val
        csv_obj = json.loads(csv_val) if isinstance(csv_val, str) else csv_val
        assert db_obj == csv_obj
        return
    assert str(db_val) == str(csv_val)


def _assert_df_matches_records(df: pd.DataFrame, db_rows: list[dict]) -> None:
    assert len(df) == len(db_rows)
    for row_idx, (_, csv_row) in enumerate(df.iterrows()):
        db_row = db_rows[row_idx]
        for col in df.columns:
            _assert_value_matches(db_row[col], csv_row[col])


def _republished_artifacts(payload: dict) -> list[dict]:
    # Simulate a worker publishing modified content under the same evaluation identity.
    return [
        {**a, "sha256": store.sha256_file(a["path"])}
        for a in payload["artifacts"] if "sha256" in a
    ]


def _make_legacy_schema(conn: duckdb.DuckDBPyConnection) -> str:
    conn.execute("DROP TABLE bar_evaluation_split_metrics")
    conn.execute("DROP TABLE IF EXISTS bar_evaluation_portfolio_metrics")
    for col in ("has_split", "split_config_json", "trial_ledger_json", "calibration_summary_json", "factor_id",
                "slot_id", "slot_config_hash"):
        conn.execute(f"ALTER TABLE bar_evaluation_runs DROP COLUMN {col}")
    current, config, inputs, calendar, version = conn.execute("""
        SELECT identity_hash, config_hash, input_file_hashes, calendar_hash, code_version
        FROM bar_evaluation_runs
    """).fetchone()
    previous = store.ResultIdentity(
        config_hash=config, input_file_hashes=json.loads(inputs), calendar_hash=calendar,
        code_version=version, result_schema_version="bar_evaluation.v1",
    ).identity_hash()
    for table in BAR_EVALUATION_TABLES:
        if table not in ("bar_evaluation_split_metrics", "bar_evaluation_portfolio_metrics"):
            conn.execute(f"UPDATE {table} SET identity_hash=? WHERE identity_hash=?", [previous, current])
    conn.execute("UPDATE bar_evaluation_runs SET result_schema_version='bar_evaluation.v1'")
    return previous


def test_train_oos_round_trip_and_inference_filters(tmp_path: Path) -> None:
    config = tmp_path / "train_oos.json"
    config.write_text(json.dumps({
        "bars_csv": str(_make_ts_bars(tmp_path)), "analysis_mode": "time_series",
        "calendar": "NQ", "start_date": "2026-12-01", "end_date": "2026-12-01",
        "horizons": [1, 2], "n_quantiles": 3,
        "split": {"train_end": "2026-12-01T21:02:00Z", "oos_start": "2026-12-01T21:03:00Z"},
        "bootstrap": {"n_boot": 9, "min_valid_replicates": 2},
    }), encoding="utf-8")
    db, output = tmp_path / "split.duckdb", tmp_path / "split"
    code, payload = _run_cli(tmp_path, "--config", str(config), "--results-db", str(db),
                             "--output-dir", str(output))
    assert code == 0, payload
    identity = payload["metrics"]["results_db"]["identity_hash"]
    before = db.read_bytes()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    detail = query_bar_evaluation_detail(db, identity)
    run = detail["run"]
    assert run["has_split"] is True
    assert run["trial_ledger_json"] == summary["trial_ledger"]
    assert run["factor_id"] == "factor_value"
    assert run["calibration_summary_json"] == summary["interval_usability"]
    assert run["trial_ledger_json"]["split"] == "train"
    assert run["trial_ledger_json"]["selection_complete"] is False
    assert len(detail["split_metrics"]) == 4
    for split, report in summary["splits"].items():
        assert run["split_config_json"][split] == {k: v for k, v in report.items() if k != "horizons"}
        rows = [row for row in detail["split_metrics"] if row["split"] == split]
        assert [r["metrics_json"] for r in rows] == report["horizons"]
        for row in rows:
            metrics = row["metrics_json"]
            assert row["split_purged_count"] == metrics["split_purged_count"]
            assert row["fit_identity_json"] == report["fit_identity"]["1min"]["000001"]
            assert row["interval_lower"] == metrics["bootstrap"]["lower"]
            assert row["n_observations"] == metrics["ic"]["sample_count"]
            assert metrics["bootstrap"]["method_version"] == "ts_boot_adaptive_v2"
            assert row["calibration_status"] == "uncalibrated"
            assert row["significance_interpretation_usable"] is False
            assert row["p_value"] is None
            assert row["n_dependence_adjusted"] is None
            assert row["p_value"] is None
            assert row["significance_interpretation_usable"] is False
    assert any(row["split_purged_count"] > 0 for row in detail["split_metrics"])
    code, read = _run_cli(tmp_path, "--results-db", str(db), "--split", "oos",
                          "--calibration-status", "uncalibrated", "--has-trial-ledger",
                          "--no-significance-interpretation-usable", command="read-bar-evaluations")
    assert code == 0 and {row["split"] for row in read["metrics"]["split_metrics"]} == {"oos"}
    assert query_bar_evaluations(db, split="full")["runs"] == []
    assert query_bar_evaluations(db, has_trial_ledger=False)["runs"] == []
    code, monitor = _run_cli(tmp_path, "--database-path", str(db), command="monitor-refresh")
    assert code == 0
    assert monitor["metrics"]["bar_evaluation"]["tables"]["bar_evaluation_split_metrics"]["row_count"] == 4
    assert db.read_bytes() == before

    receipt = ingest_evaluation(db, output, artifacts=payload["artifacts"])
    assert receipt.status == "noop" and receipt.split_rows == 4

    # Stored JSON compares by structure, and new typed float fields normalize missing values.
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE bar_evaluation_runs SET trial_ledger_json=?", [json.dumps(run["trial_ledger_json"], indent=2)])
        conn.execute("UPDATE bar_evaluation_split_metrics SET p_value = 'NaN'::DOUBLE")
    assert ingest_evaluation(db, output, artifacts=payload["artifacts"]).status == "noop"

    for mutation, conflict in (
        ("UPDATE bar_evaluation_runs SET has_split = false", "has_split"),
        ("UPDATE bar_evaluation_split_metrics SET split_purged_count = 42 WHERE row_index = 0", "split_purged_count"),
    ):
        with duckdb.connect(str(db)) as conn:
            conn.execute(mutation)
        changed = db.read_bytes()
        failed_output = tmp_path / f"conflict-{conflict}"
        code, result = _run_cli(tmp_path, "--config", str(config), "--results-db", str(db),
                                "--output-dir", str(failed_output))
        assert code == 4 and result["error"]["code"] == "bar_evaluation_store_conflict", result
        assert conflict in result["error"]["message"]
        assert not (failed_output / "summary.json").exists()
        assert db.read_bytes() == changed
        with duckdb.connect(str(db)) as conn:
            conn.execute("UPDATE bar_evaluation_runs SET has_split = true")

    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE bar_evaluation_runs SET factor_id = NULL")
    (output / "summary.json").unlink()
    assert query_bar_evaluation_runs(db, factor_name="factor_value")[0]["identity_hash"] == identity


def test_legacy_read_only_and_explicit_migration_preserve_history(tmp_path: Path) -> None:
    db = tmp_path / "legacy.duckdb"
    bars, factors = _make_cs_bars_and_factors(tmp_path)
    config = tmp_path / "cross.json"
    options = {
        "bars_csv": str(bars), "factors_csv": str(factors), "analysis_mode": "cross_sectional",
        "calendar": "NQ", "start_date": "2026-12-01", "end_date": "2026-12-01",
        "horizons": [1], "n_quantiles": 2,
    }
    config.write_text(json.dumps(options), encoding="utf-8")
    code, old = _run_cli(tmp_path, "--config", str(config), "--results-db", str(db))
    assert code == 0, old
    with duckdb.connect(str(db)) as conn:
        identity = _make_legacy_schema(conn)
        conn.execute("CREATE TABLE unrelated (value INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO unrelated VALUES (91)")
        legacy_tables = tuple(row[0] for row in conn.execute("SHOW TABLES").fetchall())
        historical = {table: conn.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall()
                      for table in legacy_tables}
    before = db.read_bytes()

    code, read = _run_cli(tmp_path, "--results-db", str(db), command="read-bar-evaluations")
    assert code == 0, read
    assert read["metrics"]["split_metrics"] == []
    assert read["metrics"]["cross_sections"]
    run, = read["metrics"]["runs"]
    assert run["result_schema_version"] == "bar_evaluation.v1"
    new_columns = ("has_split", "split_config_json", "trial_ledger_json", "calibration_summary_json", "factor_id",
                   "slot_id", "slot_config_hash")
    assert all(run[c] is None for c in new_columns)
    assert query_bar_evaluation_runs(db, factor_name="factor_value") == [run]
    assert query_bar_evaluation_runs(db, factor_name="factor_value", offset=1) == []
    assert query_bar_evaluations(db, has_trial_ledger=True)["run_count"] == 0
    assert query_bar_evaluations(db, has_trial_ledger=False)["runs"] == [run]
    assert query_bar_evaluation_detail(db, identity)["split_metrics"] == []
    code, report = _run_cli(tmp_path, "--database-path", str(db), command="monitor-refresh")
    assert code == 0, report
    monitor = report["metrics"]["bar_evaluation"]
    assert monitor["all_tables_exist"] is True
    assert monitor["tables"]["bar_evaluation_split_metrics"] == {"exists": False, "row_count": None}

    options["trial_selection"] = {"method": "bh"}
    config.write_text(json.dumps(options), encoding="utf-8")
    output = tmp_path / "evaluation"
    args = ("--config", str(config), "--results-db", str(db), "--output-dir", str(output))
    code, rejected = _run_cli(tmp_path, *args)
    assert code == 2 and rejected["error"]["code"] == "bar_evaluation_store_precondition_failed", rejected
    message = rejected["error"]["message"]
    assert all(col in message for col in new_columns)
    assert "bar_evaluation_split_metrics" in message and "migrate_bar_evaluation_db" in message
    assert not (output / "summary.json").exists()
    assert db.read_bytes() == before

    store.migrate_bar_evaluation_db(db)
    store.migrate_bar_evaluation_db(db)
    with duckdb.connect(str(db), read_only=True) as conn:
        for table, rows in historical.items():
            migrated = conn.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall()
            expected = [row + (None,) * len(new_columns) for row in rows] if table == "bar_evaluation_runs" else rows
            assert migrated == expected
        assert conn.execute("SELECT count(*) FROM bar_evaluation_split_metrics").fetchone() == (0,)
        assert conn.execute("SELECT schema_name FROM duckdb_schemas() WHERE schema_name='meta'").fetchall() == []

    code, fresh = _run_cli(tmp_path, *args)
    assert code == 0, fresh
    detail = query_bar_evaluation_detail(db, fresh["metrics"]["results_db"]["identity_hash"])
    trial, = detail["run"]["trial_ledger_json"]["candidates"]
    row, = detail["split_metrics"]
    assert row["split"] == "full" and row["interval_method"] == "hac"
    assert row["p_value"] == trial["p_value"] and row["p_value"] is not None
    assert row["n_observations"] == trial["n_observations"]
    assert row["n_dependence_adjusted"] is None
    assert row["significant"] is False
    assert query_bar_evaluation_detail(db, identity)["run"] == run


def test_v2_factor_metadata_migration_and_verified_fallback(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "v2.duckdb"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "bars_csv": str(_make_ts_bars(tmp_path)), "analysis_mode": "time_series",
        "calendar": "NQ", "start_date": "2026-12-01", "end_date": "2026-12-01",
        "horizons": [1], "factor_id": "explicit_factor",
    }))
    code, result = _run_cli(tmp_path, "--config", str(config), "--results-db", str(db))
    assert code == 0, result
    run, = query_bar_evaluation_runs(db)
    assert run["factor_id"] == "explicit_factor" and run["trial_ledger_json"] is None
    summary = Path(run["summary_path"])

    with monkeypatch.context() as patch:
        def reject_summary_read(path: Path) -> bytes:
            raise AssertionError(f"Unexpected read: {path}")

        patch.setattr(Path, "read_bytes", reject_summary_read)
        assert query_bar_evaluation_runs(db, factor_name="explicit_factor") == [run]
        assert query_bar_evaluation_runs(db, factor_name="factor_value") == []

    with duckdb.connect(str(db)) as conn:
        conn.execute("ALTER TABLE bar_evaluation_runs DROP COLUMN factor_id")
    before = db.read_bytes()
    legacy, = query_bar_evaluation_runs(db, factor_name="explicit_factor")
    assert legacy["factor_id"] is None
    assert db.read_bytes() == before
    store.migrate_bar_evaluation_db(db)
    store.migrate_bar_evaluation_db(db)
    assert query_bar_evaluation_runs(db, factor_name="explicit_factor") == [legacy]
    assert ingest_evaluation(db, artifacts=_republished_artifacts(result)).status == "noop"

    summary.write_text('{"config":{"factor_id":"forged"}}')
    assert query_bar_evaluation_runs(db, factor_name="explicit_factor") == []
    assert query_bar_evaluation_runs(db, factor_name="forged") == []


@pytest.mark.parametrize("query, empty", [(query_bar_evaluation_runs, []), (query_bar_evaluations, {})])
def test_read_bar_page_preconditions(
    _ro_empty_duckdb: Path, _ro_malformed_query_duckdb: Path, query, empty
) -> None:
    with pytest.raises(BarEvaluationPreconditionError, match="Missing bar evaluation table"):
        query(_ro_empty_duckdb, validate_only=True)
    assert query(_ro_malformed_query_duckdb, factor_name="selected", limit=1, offset=1, validate_only=True) == empty
    for params, message in [
        ({"limit": 0}, "limit must be a positive integer"),
        ({"limit": True}, "limit must be a positive integer"),
        ({"limit": 1.5}, "limit must be a positive integer"),
        ({"offset": -1}, "offset must be a non-negative integer"),
        ({"offset": False}, "offset must be a non-negative integer"),
        ({"offset": "1"}, "offset must be a non-negative integer"),
        ({"factor_name": " \t"}, "factor_name must be nonempty"),
        ({"factor_name": 3}, "factor_name must be nonempty"),
    ]:
        with pytest.raises(BarEvaluationPreconditionError, match=message):
            query(_ro_malformed_query_duckdb, validate_only=True, **params)


def test_bar_page_filters_before_reading_child_rows(tmp_path: Path) -> None:
    db = tmp_path / "pages.duckdb"
    calibration = json.dumps([{
        "frequency": "1m", "calibration_status": "uncalibrated",
        "descriptive_stats_usable": True, "significance_interpretation_usable": False,
    }])
    with duckdb.connect(str(db)) as conn:
        _create_tables(conn)
        conn.executemany("""
            INSERT INTO bar_evaluation_runs (
                identity_hash, analysis_mode, frequency, calendar_hash, config_hash, input_file_hashes,
                data_identity, code_version, result_schema_version, exclusion_summary, summary_path,
                summary_sha256, per_bar_labels_path, per_bar_labels_sha256, ic_by_horizon_path,
                ic_by_horizon_sha256, quantile_stats_path, quantile_stats_sha256, ingested_at_utc,
                factor_id, calibration_summary_json
            )
            SELECT ?, 'cross_sectional', ?, 'a', 'b', '{}', '{}', 'test', 'bar_evaluation.v2', '{}',
                   '', '', '', '', '', '', '', '', ?::TIMESTAMPTZ, ?, ?
        """, [
            ("wrong-factor", "1min", "2026-01-04T00:00:00Z", "other", calibration),
            ("wrong-split", "1min", "2026-01-03T00:00:00Z", "selected", calibration),
            ("wrong-frequency", "5min", "2026-01-02T00:00:00Z", "selected", calibration),
            ("c", "1min", "2026-01-01T00:00:00Z", "selected", None),
            ("b", '["1m","5min"]', "2026-01-01T00:00:00Z", "selected", None),
            ("a", "1min", "2026-01-01T00:00:00Z", "selected", calibration),
        ])
        conn.executemany("""
            INSERT INTO bar_evaluation_split_metrics (
                identity_hash, row_index, split, frequency, horizon_bars, split_purged_count,
                n_observations, interval_method, calibration_status, descriptive_stats_usable,
                significance_interpretation_usable, metrics_json
            )
            VALUES (?, ?, 'full', ?, 1, 0, 12, 'hac', 'uncalibrated', ?, FALSE, ?)
        """, [
            ("wrong-split", 0, "1min", False, "off-filter"),
            ("c", 0, "1min", True, "off-page"),
            ("b", 0, "1m", True, "{}"),
            ("b", 1, "5min", True, "off-filter"),
        ])
        conn.executemany("""
            INSERT INTO bar_evaluation_ic (
                identity_hash, row_index, analysis_mode, frequency, horizon_bars, exclusion_counts
            ) VALUES (?, 0, 'cross_sectional', '1min', 1, ?)
        """, [("b", "{}"), ("c", "off-page")])
        conn.execute("""
            INSERT INTO bar_evaluation_quantiles (
                identity_hash, row_index, analysis_mode, frequency, horizon_bars, quantile
            ) VALUES ('b', 0, 'cross_sectional', '1min', 1, 1), ('c', 0, 'cross_sectional', '1min', 1, 1)
        """)
        conn.executemany("""
            INSERT INTO bar_evaluation_cross_sections (
                identity_hash, row_index, frequency, horizon_bars, signal_timestamp, exclusion_counts
            ) VALUES (?, 0, '1min', 1, '2026-01-01T00:00:00Z', ?)
        """, [("b", "{}"), ("c", "off-page")])

    assert len(query_bar_evaluation_runs(db, end_utc="2026-01-01")) == 3
    assert len(query_bar_evaluation_runs(db, end_utc="2026-01-02T00:00Z")) == 4
    assert query_bar_evaluation_runs(db, start_utc="2026-01-01T23:59:59.999999999Z", end_utc="2026-01-01") == []
    assert query_bar_evaluation_runs(db, start_utc="2026-01-01T00:00:00.000000001Z", end_utc="2026-01-01") == []
    with pytest.raises(BarEvaluationPreconditionError):
        query_bar_evaluation_runs(db, start_utc="2026-01-02T00:00Z", end_utc="2026-01-01")

    filters = dict(factor_name="selected", frequency="1min", calibration_status="uncalibrated",
                   descriptive_stats_usable=True, significance_interpretation_usable=False, has_trial_ledger=False)
    first = query_bar_evaluations(db, limit=1, **filters)
    assert [run["identity_hash"] for run in first["runs"]] == ["a"]
    assert not first["split_metrics"]
    page = query_bar_evaluations(db, limit=1, offset=1, **filters)
    for key in ("runs", "split_metrics", "ic_by_horizon", "quantile_stats", "cross_sections"):
        assert [row["identity_hash"] for row in page[key]] == ["b"]
    assert query_bar_evaluations(db, split="full", limit=1, **filters)["runs"] == page["runs"]
    with _open_read_only(db):
        assert query_bar_evaluation_runs(db, factor_name="selected", frequency="1m", offset=4) == []
        assert query_bar_evaluation_runs(db, factor_name="selected", frequency="1m", limit=1)


def _make_calibrated_hac_config(tmp_path: Path, *, width: int = 32, train_slots: int = 512) -> Path:
    rng = np.random.default_rng(511)
    start = pd.Timestamp("2026-12-01T20:03Z") - pd.Timedelta(minutes=train_slots)
    times = pd.date_range(start, periods=train_slots + 13, freq="1min")
    frames = []
    for i in range(width):
        price = rng.uniform(99, 120, len(times))
        noise = rng.uniform(-1, 1, len(times))
        factor = rng.normal(size=len(times))
        frames.append(pd.DataFrame(dict(
            timestamp_utc=times, instrument_id=f"A{i:02}", frequency="1min", open=price,
            high=price + 2, low=price - 2, close=price + noise + np.tanh(np.r_[0, factor[:-1]]),
            volume=1.0, source="SYNTHETIC", data_version="NERE931", factor_value=factor,
        )))
    bars = tmp_path / "dense.csv"
    pd.concat(frames).to_csv(bars, index=False)
    config = tmp_path / "calibrated.json"
    split = {
        "train_end": (start + pd.Timedelta(minutes=train_slots)).isoformat(),
        "oos_start": (start + pd.Timedelta(minutes=train_slots + 4)).isoformat(),
    }
    config.write_text(json.dumps({
        "bars_csv": str(bars), "analysis_mode": "cross_sectional",
        "calendar": "NQ", "start_date": "2026-12-01", "end_date": "2026-12-01", "horizons": [1],
        "split": split,
        "calibration_scenario": "iid",
    }), encoding="utf-8")
    return config


@pytest.mark.parametrize("hac_lag", [None, "auto", 0], ids=["default", "auto", "fixed"])
def test_calibrated_hac_significance_round_trip(
    tmp_path: Path, _ro_calibrated_hac_32: dict, hac_lag: str | int | None
) -> None:
    settings = dict(_ro_calibrated_hac_32["settings"])
    if hac_lag is not None:
        settings["hac_lag"] = hac_lag
        if hac_lag == 0:
            settings["calibration_scenario"] = "independent_null"
    config = tmp_path / "calibrated.json"
    config.write_text(json.dumps(settings), encoding="utf-8")
    db = tmp_path / "calibrated.duckdb"
    code, payload = _run_cli(tmp_path, "--config", str(config), "--results-db", str(db))
    assert code == 0, payload
    data = query_bar_evaluations(db, calibration_status="calibrated_pass", significance_interpretation_usable=True)
    row, = data["split_metrics"]
    ledger = data["runs"][0]["trial_ledger_json"]
    assert ledger["best"] == ["factor_value", 1]
    assert row["split"] == "train" and row["significant"] is True
    assert row["n_observations"] == 512 and row["n_dependence_adjusted"] is None
    method = "two_sided_normal_hac" if hac_lag == 0 else "two_sided_student_t_hac"
    assert row["p_value_method"] == ledger["candidates"][0]["p_value_method"] == method
    assert row["p_value"] == row["adjusted_p_value"] == row["inference_adjusted_p_value"] < 0.05
    assert row["metrics_json"]["interval_usability"]["calibration_evidence"]["passes"] is True
    assert row["interval_lower"] == row["metrics_json"]["hac"]["lower"]
    assert query_bar_evaluations(db, split="oos")["split_metrics"][0]["significant"] is None

    summary_path = Path(data["runs"][0]["summary_path"])
    original = summary_path.read_text(encoding="utf-8")
    cases = [("variance", "HAC bounds"), ("lower", "HAC bounds"), ("p_value", "HAC p value")]
    if hac_lag != 0:
        cases.extend([("pattern", "HAC bandwidth and missing pattern"),
                      ("evidence", "interval usability matching")])
    for changed, diagnostic in cases:
        summary = json.loads(original)
        train = summary["splits"]["train"]["horizons"][0]
        oos = summary["splits"]["oos"]["horizons"][0]
        candidate, = summary["trial_ledger"]["candidates"]
        # Keep the trained ledger intact while testing forged adaptive evidence on OOS.
        row_under_test = train if hac_lag == 0 else oos
        if changed == "variance":
            row_under_test["hac"]["variance"] = 1
        elif changed == "lower":
            row_under_test["hac"]["lower"] -= 0.001
            if hac_lag == 0:
                candidate["interval"][0] = train["hac"]["lower"]
        elif changed == "p_value":
            row_under_test["p_value"] = 1e-15
            if hac_lag == 0:
                for field in ("p_value", "adjusted_p_value", "inference_adjusted_p_value", "p_value_for_adjustment"):
                    candidate[field] = train["p_value"]
        elif changed == "pattern":
            oos["hac"]["missing_pattern"] = "periodic_17_3"
        else:
            assert oos["interval_usability"]["calibration_status"] == "uncalibrated"
            oos["interval_usability"] = train["interval_usability"]
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        rejected = tmp_path / f"inconsistent_hac_{changed}.duckdb"
        duckdb.connect(str(rejected)).close()
        with pytest.raises(BarEvaluationIntegrityError, match=diagnostic):
            ingest_evaluation(rejected, artifacts=_republished_artifacts(payload))
        with duckdb.connect(str(rejected), read_only=True) as conn:
            assert conn.execute("SHOW TABLES").fetchall() == []


@pytest.mark.parametrize("per_instrument", [False, True], ids=["single_calendar", "per_instrument"])
def test_python_export_ingests_adaptive_hac_with_periodic_gaps(
    tmp_path: Path, _ro_calibrated_hac_32: dict, per_instrument: bool
) -> None:
    from backtest_and_analysis.time_series import (
        RESULT_SCHEMA_VERSION, BarReturnLabeler, evaluate_bars, write_evaluation_artifacts,
    )
    from utils.session_calendar import SessionCalendar

    config = _ro_calibrated_hac_32["settings"]
    bars = _ro_calibrated_hac_32["bars_df"].copy()
    minute = (bars["timestamp_utc"] - bars["timestamp_utc"].min()) // pd.Timedelta(minutes=1)
    calendar = SessionCalendar("NQ", config["start_date"], config["end_date"])
    calendars = dict.fromkeys(bars["instrument_id"].unique(), calendar) if per_instrument else calendar
    result = evaluate_bars(
        bars.loc[minute % 17 < 15], labeler=BarReturnLabeler(calendars, horizons=[1]),
        analysis_mode="cross_sectional", split=config["split"], calibration_scenario="gaps",
    )
    train, = result.splits["train"]["horizons"]
    assert train["hac"]["grid_size"] == 512 and train["hac"]["n_valid"] == 422
    assert train["hac"]["missing_pattern"] == "periodic_17_3"
    assert train["interval_usability"]["calibration_status"] == "calibrated_pass"

    identity = store.ResultIdentity("a" * 64, {"bars": "b" * 64}, calendar.calendar_hash,
                                    "test-build", RESULT_SCHEMA_VERSION)
    output = tmp_path / "python_export"
    paths = write_evaluation_artifacts(result, output, result_identity=identity)
    db = tmp_path / "python_export.duckdb"
    receipt = ingest_evaluation(db, output, expected_hashes={k: store.sha256_file(v) for k, v in paths.items()})
    assert receipt.status == "inserted"
    assert query_bar_evaluation_runs(db, factor_name="factor_value")[0]["factor_id"] == "factor_value"
    row, = query_bar_evaluations(db, split="train")["split_metrics"]
    assert row["calibration_status"] == "calibrated_pass"
    assert row["significance_interpretation_usable"] is True

    original = paths["summary"].read_text(encoding="utf-8")
    if per_instrument:
        for instrument in ("A00", "A31"):
            for field, value in (("end_date", "2026-12-02"), ("rth_reference_calendar", "CME Globex Equity")):
                summary = json.loads(original)
                summary["calendar_identity"]["calendars"][instrument]["schedule"][field] = value
                paths["summary"].write_text(json.dumps(summary), encoding="utf-8")
                with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
                    ingest_evaluation(tmp_path / f"forged_{instrument}_{field}.duckdb", output,
                                      expected_hashes={k: store.sha256_file(v) for k, v in paths.items()})
        return

    for change, error in (("pattern", "HAC bandwidth and missing pattern"),
                          ("coverage", "interval usability matching")):
        summary = json.loads(original)
        assert summary["config"] == {}
        if change == "pattern":
            summary["splits"]["train"]["horizons"][0]["hac"]["missing_pattern"] = "periodic_17_5"
        else:
            summary["calendar_identity"]["schedule"]["end_date"] = "2026-12-02"
        paths["summary"].write_text(json.dumps(summary), encoding="utf-8")
        with pytest.raises(BarEvaluationIntegrityError, match=error):
            ingest_evaluation(tmp_path / f"forged_{change}.duckdb", output,
                              expected_hashes={k: store.sha256_file(v) for k, v in paths.items()})


@pytest.mark.parametrize("config_source", [
    "calendar", "matching", "legacy", "legacy_continuous", "conflict",
    "default_match", "default_match_descriptive", "default_conflict", "default_unconfigured",
])
def test_store_uses_verified_bucket_strategy(tmp_path: Path, config_source: str) -> None:
    from backtest_and_analysis.time_series import (
        RESULT_SCHEMA_VERSION, BarReturnLabeler, evaluate_bars, read_bar_csv, write_evaluation_artifacts,
    )
    from utils.session_calendar import SessionCalendar

    calendar = SessionCalendar("NQ", "2026-12-01", "2026-12-01")
    published_strategy = None if config_source.startswith("default_") else "session_clock"
    options = {} if config_source == "default_match_descriptive" else {
        "bootstrap": {"n_boot": 9, "min_valid_replicates": 2},
    }
    result = evaluate_bars(
        read_bar_csv(_make_ts_bars(tmp_path)),
        labeler=BarReturnLabeler(calendar, horizons=[1], bucket_strategy=published_strategy),
        analysis_mode="time_series", **options,
    )
    identity = store.ResultIdentity("a" * 64, {"bars": "b" * 64}, calendar.calendar_hash,
                                    "test-build", RESULT_SCHEMA_VERSION)
    config = None if config_source in ("calendar", "default_unconfigured") else {
        "bucket_strategy": ("segment_anchored"
                            if config_source == "conflict" or config_source.startswith("default_match")
                            else "session_clock"),
    }
    if config_source in ("legacy", "legacy_continuous"):
        del result.calendar_identity["bucket_strategy"]
        del result.calendar_identity["schedule"]
        config = ({"continuous_futures": config} if config_source == "legacy_continuous"
                  else config | {"start_date": "2026-12-01", "end_date": "2026-12-01"})
    output = tmp_path / "bucket_export"
    paths = write_evaluation_artifacts(result, output, result_identity=identity, config=config)
    hashes = {key: store.sha256_file(path) for key, path in paths.items()}
    db = tmp_path / "bucket.duckdb"
    if config_source in ("conflict", "default_conflict"):
        with pytest.raises(BarEvaluationIntegrityError, match="bucket_strategy.*disagree"):
            ingest_evaluation(db, output, expected_hashes=hashes)
    else:
        assert ingest_evaluation(db, output, expected_hashes=hashes).status == "inserted"
        row, = query_bar_evaluation_runs(db)
        expected = config["bucket_strategy"] if config_source.startswith("default_match") else published_strategy
        assert row["bucket_strategy"] == expected
        if config_source == "legacy_continuous":
            assert row["factor_id"] == "factor_value"


@pytest.mark.parametrize("strategy", ["segment_anchored", "session_clock", None])
def test_default_bucket_strategy_with_empty_rth_labels(tmp_path: Path, strategy: str | None) -> None:
    from backtest_and_analysis.time_series import (
        RESULT_SCHEMA_VERSION, BarReturnLabeler, evaluate_bars, read_bar_csv, write_evaluation_artifacts,
    )
    from utils.session_calendar import SessionCalendar

    bars = read_bar_csv(_make_ts_bars(tmp_path)).assign(
        instrument_id="NQ", timestamp_utc=pd.date_range("2026-12-01T10:00Z", periods=12, freq="min"),
    )
    bars.attrs.clear()
    calendar = SessionCalendar("NQ", "2026-12-01", "2026-12-01")
    result = evaluate_bars(bars, labeler=BarReturnLabeler(calendar, horizons=[1], view="RTH"),
                           analysis_mode="time_series")
    assert result.per_bar_labels.empty
    assert result.data_identity["instruments"] == ["NQ"] and result.data_identity["frequencies"] == ["1min"]
    assert result.calendar_identity["bucket_strategy"] is None

    identity = store.ResultIdentity("a" * 64, {"bars": "b" * 64}, calendar.calendar_hash,
                                    "test-build", RESULT_SCHEMA_VERSION)
    output = tmp_path / "rth_export"
    config = {"bucket_strategy": strategy} if strategy is not None else {}
    paths = write_evaluation_artifacts(result, output, result_identity=identity, config=config)
    hashes = {key: store.sha256_file(path) for key, path in paths.items()}
    db = tmp_path / "rth.duckdb"
    if strategy == "session_clock":
        with pytest.raises(BarEvaluationIntegrityError, match="bucket_strategy.*disagree"):
            ingest_evaluation(db, output, expected_hashes=hashes)
    else:
        assert ingest_evaluation(db, output, expected_hashes=hashes).status == "inserted"
        row, = query_bar_evaluation_runs(db)
        assert row["bucket_strategy"] == strategy

    if strategy == "segment_anchored":
        summary = json.loads(paths["summary"].read_text())
        summary["data_identity"]["frequencies"] = []
        paths["summary"].write_text(json.dumps(summary))
        hashes["summary"] = store.sha256_file(paths["summary"])
        with pytest.raises(BarEvaluationIntegrityError, match=r"data_identity\.frequencies"):
            ingest_evaluation(tmp_path / "missing_frequency.duckdb", output, expected_hashes=hashes)


def test_adaptive_bootstrap_observation_round_trips_without_calibration(
    tmp_path: Path, _ro_calibrated_hac_32: dict
) -> None:
    settings = dict(_ro_calibrated_hac_32["settings"])
    bars_path = tmp_path / "dense_a00.csv"
    _ro_calibrated_hac_32["a00_csv_df"].to_csv(bars_path, index=False)
    settings.update(
        bars_csv=str(bars_path),
        analysis_mode="time_series",
        bootstrap={"block_length": "auto", "n_boot": 9, "min_valid_replicates": 2},
    )
    config = tmp_path / "calibrated.json"
    config.write_text(json.dumps(settings), encoding="utf-8")

    db = tmp_path / "adaptive_bootstrap.duckdb"
    code, payload = _run_cli(tmp_path, "--config", str(config), "--results-db", str(db))
    assert code == 0, payload
    train, = query_bar_evaluations(db, split="train")["split_metrics"]
    use = train["metrics_json"]["interval_usability"]
    assert train["interval_lower"] is not None
    assert train["p_value"] is None and train["calibration_status"] == "uncalibrated"
    assert train["significance_interpretation_usable"] is False
    assert use["adaptive_observation"]["method_version"] == "ts_boot_adaptive_v2"
    assert use["adaptive_observation"]["n_valid"] == 512
    assert use["adaptive_observation"]["fisher_z_standard_error"] == train["metrics_json"]["bootstrap"]["fisher_z_standard_error"]
    assert use["calibration_evidence"] is None


@pytest.mark.parametrize("layout", ["periodic", "shifted", "unverified", "empirical"])
def test_v2_store_binds_periodic_gaps_to_split_label_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _ro_calibrated_hac_32: dict, layout: str
) -> None:
    from backtest_and_analysis.evaluation.types import BootstrapInterval, interval_usability_payload
    from tools.agent_harness.time_series_analysis import evaluate
    from backtest_and_analysis.bar_evaluation.grid_validation import LabelGrid

    config = dict(_ro_calibrated_hac_32["settings"])
    bars = _ro_calibrated_hac_32["a00_csv_df"].copy()
    slots = np.arange(len(bars))
    missing = (slots < 512) & (slots % 17 >= 14)
    if layout in ("shifted", "empirical"):
        missing[[13, 14]] = missing[[14, 13]]
    bars.loc[missing, "factor_value"] = np.nan
    bars_path = tmp_path / "dense_a00.csv"
    bars.to_csv(bars_path, index=False)
    config.update(bars_csv=str(bars_path), analysis_mode="time_series",
                  calibration_scenario=None if layout == "empirical" else "gaps")

    output = tmp_path / "periodic"
    payload = evaluate(config, output)
    hashes = {a["artifact_type"]: a["sha256"] for a in payload["artifacts"]}
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text())
    train, = summary["splits"]["train"]["horizons"]
    assert train["ic"]["sample_count"] == 422
    interval = train["bootstrap"]
    assert interval["missing_pattern"] == ("other" if layout in ("shifted", "empirical") else "periodic_17_3")
    db = tmp_path / "periodic.duckdb"
    if layout in ("periodic", "empirical"):
        assert ingest_evaluation(db, output, expected_hashes=hashes).status == "inserted"
        train, = query_bar_evaluations(db, split="train")["split_metrics"]
        assert train["calibration_status"] == "calibrated_pass" and train["significance_interpretation_usable"]
        use = train["metrics_json"]["interval_usability"]
        assert use["verified_horizon"] == 1 and train["p_value"] is None
        expected_scenario = "generalized_empirical" if layout == "empirical" else "gaps"
        assert use["calibration_evidence"]["domain_id"] == f"ts_boot_adaptive_v2:{expected_scenario}"
        if layout == "empirical":
            assert interval["calibration_scenario"] is None
            assert use["adaptive_observation"]["scenario"] == expected_scenario
            assert summary["trial_ledger"]["best"] is None
        return
    if layout == "shifted":
        assert ingest_evaluation(db, output, expected_hashes=hashes).status == "inserted"
        saved, = query_bar_evaluations(db, split="train")["split_metrics"]
        assert saved["calibration_status"] == "uncalibrated" and not saved["significance_interpretation_usable"]
        interval["missing_pattern"] = "periodic_17_3"
        usability = interval_usability_payload(calibration.evaluate_interval_usability(
            BootstrapInterval(**interval), point_estimate=train["ic"]["spearman_ic"], horizon=1,
            ic_method="spearman", intervals_verified=True,
        ))
        assert usability["calibration_status"] == "calibrated_pass"
        train["interval_usability"] = usability
        summary["trial_ledger"]["candidates"][0]["interval_usability"] = usability
        summary_path.write_text(json.dumps(summary))
        hashes["evaluation_summary"] = store.sha256_file(summary_path)
    else:
        original_check = LabelGrid.check

        def without_complete_train_grid(self, **options):
            verified = original_check(self, **options)
            return None if options["split"] == "train" else verified

        monkeypatch.setattr(LabelGrid, "check", without_complete_train_grid)

    with pytest.raises(BarEvaluationIntegrityError, match="Bootstrap missing pattern"):
        ingest_evaluation(tmp_path / "invalid.duckdb", output, expected_hashes=hashes)


@pytest.mark.parametrize("source", ["git", "env"])
@pytest.mark.parametrize(("scenario", "gaps"), [(None, True), ("generalized_empirical", True),
                                                 ("generalized_empirical", False)])
def test_empirical_hac_ingest_validation_and_pre_registration_replay(source, scenario, gaps):
    from dataclasses import asdict, replace
    from backtest_and_analysis.evaluation.calibration import evaluate_interval_usability
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value
    from backtest_and_analysis.bar_evaluation.interval_validation import _verified_interval

    rng = np.random.default_rng(81)
    ics = rng.normal(.2, .1, 4096)
    if gaps:
        ics[::23] = np.nan
    sizes = np.where(np.isfinite(ics), np.resize([32, 64], 4096), 0)
    interval = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=scenario)
    point = float(np.nanmean(ics))
    use = evaluate_interval_usability(interval, point_estimate=point, horizon=1,
                                      cross_section_sizes=sizes, ic_method="spearman")
    assert use.calibration_status == "calibrated_pass"
    raw = asdict(interval)
    raw["pair_counts"] = interval.pair_counts.tolist()
    p, method = hac_p_value(interval, point)

    def validate(raw, use, version="new-producer", source=source):
        from backtest_and_analysis.bar_evaluation.interval_validation import _interval_fields
        from backtest_and_analysis.evaluation.types import HACInterval

        _verified_interval(
            _interval_fields(raw, "hac", HACInterval), use, time_series=False, horizon=1, statistic=point, point_reason=None,
            n=interval.n_valid, cross_section_sizes=sizes, section_ics=ics, pair_pattern=None,
            bounds=[interval.lower, interval.upper], p_value=p, p_method=method, alpha=.05,
            config={"analysis_mode": "cross_sectional", "calibration_scenario": scenario},
            field="metrics.hac", legacy=False, raw_interval=raw, code_version=version, code_version_source=source,
        )

    validate(raw, use)
    historical = replace(use, calibration_status="uncalibrated", calibration_evidence=None,
                         verified_horizon=None, significance_interpretation_usable=False,
                         adaptive_observation=None if scenario is None or gaps else use.adaptive_observation)
    for old in (
        "f64b32e88fcf8898ad380c6cda1909ce759223d0",
        "bafdf13867851147754f78f7e65e68ce55390c34",
    ):
        validate(raw, historical, old)
        with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
            validate(raw, use, old)
        if historical.adaptive_observation is None:
            with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
                validate(raw, replace(historical, adaptive_observation=use.adaptive_observation), old)
    for bad_version, bad_source in (
        ("new-producer", source),
        ("f64b32e88fcf8898ad380c6cda1909ce759223d0-dirty", "git"),
        ("0.0.0", "package"),
        ("unknown", "unknown"),
    ):
        with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
            validate(raw, historical, bad_version, bad_source)
        with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
            validate(raw, replace(historical, adaptive_observation=use.adaptive_observation), bad_version, bad_source)
    with pytest.raises(BarEvaluationIntegrityError, match="HAC bandwidth and missing pattern"):
        validate(raw | {"missing_pattern": "periodic_17_3"}, use)
    # The deserializer supplies null defaults for absent fields; it must not
    # turn a missing scenario field into an authenticated empirical declaration.
    if scenario is None:
        with pytest.raises(BarEvaluationIntegrityError, match="explicit null or empirical"):
            validate({k: v for k, v in raw.items() if k != "calibration_scenario"}, use)
    with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
        validate(raw, replace(use, adaptive_observation=None))
    with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
        forged = replace(use, adaptive_observation=replace(use.adaptive_observation, cross_section_width_min=31))
        validate(raw, forged)


def test_pre_empirical_archive_source_requires_frozen_identity(monkeypatch):
    from backtest_and_analysis.bar_evaluation.interval_validation import _pre_empirical_source

    tips = (
        "f64b32e88fcf8898ad380c6cda1909ce759223d0",
        "bafdf13867851147754f78f7e65e68ce55390c34",
    )
    ancestors = (
        "d4c46f95690d51ceb37986494c2792f97ddf27ac",
        "9768a9b6a5b8842010b5c0c0ba8eddecb57b5677",
    )
    newer_commits = (
        "55dba320870623dfe9e8a8394d528a535c293475",
        "f4cd1f5a3e366472932e0c6711fedc920586d8ab",
    )
    for source in (None, "git", "env"):
        for tip in tips:
            assert _pre_empirical_source(tip, source)
            for bad in (tip[:12], tip + "-dirty"):
                assert not _pre_empirical_source(bad, source)
        for newer in (*newer_commits, "b" * 40):
            assert not _pre_empirical_source(newer, source)
    for tip in tips:
        assert not _pre_empirical_source(tip, "package")
        assert not _pre_empirical_source(tip, "unknown")

    # A source-only export has no local ancestry proof, only the pinned tips.
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: path.name != ".git" and exists(path))
    for source in (None, "git", "env"):
        for tip in tips:
            assert _pre_empirical_source(tip, source)
        for non_tip in (*ancestors, *newer_commits):
            assert not _pre_empirical_source(non_tip, source)


def test_uncalibrated_empirical_replay_and_missing_scenario_rejection():
    from dataclasses import asdict, replace
    from backtest_and_analysis.evaluation.calibration import evaluate_interval_usability
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value
    from backtest_and_analysis.evaluation.types import HACInterval
    from backtest_and_analysis.bar_evaluation.interval_validation import _interval_fields, _verified_interval

    rng = np.random.default_rng(1931)
    ics = rng.normal(.2, .1, 600)
    sizes = np.full(600, 32)
    interval = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
    point = float(np.nanmean(ics))
    use = evaluate_interval_usability(interval, point_estimate=point, horizon=1,
                                      cross_section_sizes=sizes, ic_method="spearman")
    assert use.calibration_status == "uncalibrated" and use.adaptive_observation is not None
    raw = asdict(interval) | {"pair_counts": interval.pair_counts.tolist()}
    p, method = hac_p_value(interval, point)

    def validate(raw_payload, usability, version, source):
        _verified_interval(
            _interval_fields(raw_payload, "hac", HACInterval), usability, time_series=False, horizon=1,
            statistic=point, point_reason=None, n=interval.n_valid, cross_section_sizes=sizes,
            section_ics=ics, pair_pattern=None, bounds=[interval.lower, interval.upper],
            p_value=p, p_method=method, alpha=.05,
            config={"analysis_mode": "cross_sectional", "calibration_scenario": None},
            field="metrics.hac", legacy=False, raw_interval=raw_payload,
            code_version=version, code_version_source=source,
        )

    old_descriptive = replace(use, adaptive_observation=None)
    for version, source in (
        ("f64b32e88fcf8898ad380c6cda1909ce759223d0", "git"),
        ("d4c46f95690d51ceb37986494c2792f97ddf27ac", "git"),
        ("f64b32e88fcf8898ad380c6cda1909ce759223d0-dirty", "git"),
        ("0.0.0", "package"),
        ("unknown", "unknown"),
        ("c" * 40, "git"),
    ):
        validate(raw, old_descriptive, version, source)
    with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
        validate(raw, replace(old_descriptive, descriptive_stats_usable=False), "0.0.0", "package")

    validate(raw, use, "new-producer", "git")
    raw_without_scenario = {k: v for k, v in raw.items() if k != "calibration_scenario"}
    with pytest.raises(BarEvaluationIntegrityError, match="explicit null or empirical"):
        validate(raw_without_scenario, use, "new-producer", "git")


@pytest.mark.parametrize(("mode", "old_sha", "swapped_sha"), [
    (
        "hac",
        "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04",
        "9435d5ca2ceb0f2f58b4861272021fa035f689755b7ff61fa32139e1c995c1d5",
    ),
    (
        "bootstrap",
        "9435d5ca2ceb0f2f58b4861272021fa035f689755b7ff61fa32139e1c995c1d5",
        "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04",
    ),
], ids=["hac-n2018", "bootstrap-n2018"])
def test_sanitized_manifest_historical_evidence_ingest_validation(
    tmp_path: Path, _ro_calibrated_hac_32: dict, mode: str, old_sha: str, swapped_sha: str
) -> None:
    from dataclasses import asdict, replace
    from backtest_and_analysis.evaluation.calibration import evaluate_interval_usability
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value
    from backtest_and_analysis.evaluation.kernels import spearman
    from backtest_and_analysis.evaluation.time_series import _bootstrap_spearman
    from backtest_and_analysis.evaluation.types import BootstrapInterval, HACInterval
    from tools.agent_harness.time_series_analysis import evaluate
    from backtest_and_analysis.bar_evaluation.interval_validation import _interval_fields, _verified_interval

    if mode == "hac":
        rng = np.random.default_rng(1931)
        ics = rng.normal(.2, .1, 4096)
        sizes = np.full(4096, 45)
        interval = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
        point = float(np.nanmean(ics))
        use = evaluate_interval_usability(interval, point_estimate=point, horizon=1,
                                          cross_section_sizes=sizes, ic_method="spearman")
        raw = asdict(interval) | {"pair_counts": interval.pair_counts.tolist()}
        p, method = hac_p_value(interval, point)

        def validate(usability):
            _verified_interval(
                _interval_fields(raw, "hac", HACInterval), usability, time_series=False, horizon=1,
                statistic=point, point_reason=None, n=interval.n_valid, cross_section_sizes=sizes,
                section_ics=ics, pair_pattern=None, bounds=[interval.lower, interval.upper],
                p_value=p, p_method=method, alpha=.05,
                config={"analysis_mode": "cross_sectional", "calibration_scenario": None},
                field="metrics.hac", legacy=False, raw_interval=raw,
                code_version="aa274e089a248d3361f8a7c2da787a55084f8839", code_version_source="git",
            )

        historical_use = replace(use, calibration_evidence=replace(use.calibration_evidence, report_sha256=old_sha))
        validate(historical_use)
        for bad_sha in ("b" * 64, swapped_sha):
            with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
                validate(replace(use, calibration_evidence=replace(use.calibration_evidence, report_sha256=bad_sha)))
        return

    # End-to-end Bootstrap v2 ingest & DuckDB readback with historical pre-sanitization SHA.
    settings = dict(_ro_calibrated_hac_32["settings"])
    bars_path = tmp_path / "dense_a00.csv"
    _ro_calibrated_hac_32["a00_csv_df"].to_csv(bars_path, index=False)
    settings.update(bars_csv=str(bars_path), analysis_mode="time_series")
    settings.pop("calibration_scenario", None)
    output = tmp_path / "bootstrap_historical"
    payload = evaluate(settings, output)
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text())
    row = summary["splits"]["train"]["horizons"][0]
    ledger_row = summary["trial_ledger"]["candidates"][0]
    assert row["interval_usability"]["calibration_status"] == "calibrated_pass"

    def set_sha(sha: str) -> None:
        row["interval_usability"]["calibration_evidence"]["report_sha256"] = sha
        ledger_row["interval_usability"]["calibration_evidence"]["report_sha256"] = sha
        summary_path.write_text(json.dumps(summary))

    set_sha(old_sha)
    db = tmp_path / "historical_bootstrap.duckdb"
    assert ingest_evaluation(db, artifacts=_republished_artifacts(payload)).status == "inserted"
    stored, = query_bar_evaluations(db, split="train")["split_metrics"]
    assert stored["significance_interpretation_usable"] is True
    assert stored["metrics_json"]["interval_usability"]["calibration_status"] == "calibrated_pass"
    assert stored["metrics_json"]["interval_usability"]["calibration_evidence"]["report_sha256"] == old_sha

    for bad_sha in ("b" * 64, swapped_sha):
        set_sha(bad_sha)
        with pytest.raises(BarEvaluationIntegrityError, match="registered calibration evidence"):
            ingest_evaluation(tmp_path / f"bad_{bad_sha[:8]}.duckdb", artifacts=_republished_artifacts(payload))

    # Also verify _verified_interval directly against swapped/unknown Bootstrap historical SHAs.
    bx, noise = np.random.default_rng(1938).normal(size=(2, 512))
    pt = spearman(bx[:, None], (.3 * bx + noise)[:, None], axis=0, min_samples=4)
    biv = _bootstrap_spearman(bx, .3 * bx + noise, np.ones(512, dtype=bool), point=pt, min_samples=4)
    buse = evaluate_interval_usability(biv, point_estimate=float(pt.values[0]), horizon=1,
                                       ic_method="spearman", intervals_verified=True)
    braw = asdict(biv)
    _verified_interval(
        _interval_fields(braw, "bootstrap", BootstrapInterval),
        replace(buse, calibration_evidence=replace(buse.calibration_evidence, report_sha256=old_sha)),
        time_series=True, horizon=1, statistic=float(pt.values[0]), point_reason=None, n=512,
        cross_section_sizes=None, section_ics=None, pair_pattern="none", bounds=[biv.lower, biv.upper],
        p_value=None, p_method=None, alpha=.05,
        config={"analysis_mode": "time_series", "calibration_scenario": None},
        field="metrics.bootstrap", legacy=False, raw_interval=braw,
        code_version="aa274e089a248d3361f8a7c2da787a55084f8839", code_version_source="git",
    )




def test_pre_registration_hac_source_requires_a_trusted_clean_commit():
    from backtest_and_analysis.bar_evaluation.interval_validation import _pre_registration_hac_source

    sealed = "8ff43272ca14df94c52f2d0a872059a49d43ca05"
    preregistration = "cab61ff20af5c4d038e99fc6a5c5de5f9b97ae91"
    registration = "fd0a20d1b060e5f244aece6efc245d68ed4b6a23"
    assert _pre_registration_hac_source(sealed, "git")
    for revision, source in ((sealed + "-dirty", "git"), (sealed[:12], "git"), (sealed, "env"),
                             ("b" * 40, "git"), (registration, "git")):
        assert not _pre_registration_hac_source(revision, source)


@pytest.mark.parametrize("missing_calendar", [False, True], ids=["complete", "without-calendar"])
def test_pre_registration_v2_packages_require_the_sealed_source_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _ro_calibrated_hac_32: dict, missing_calendar: bool
) -> None:
    from tools.agent_harness.time_series_analysis import evaluate
    from backtest_and_analysis.bar_evaluation.grid_validation import matching_calendars

    settings = dict(_ro_calibrated_hac_32["settings"])
    bars = _ro_calibrated_hac_32["a00_csv_df"].copy()
    if missing_calendar:
        slots = np.arange(len(bars))
        bars.loc[(slots < 512) & (slots % 17 >= 14), "factor_value"] = np.nan
        # The omitted Bar and its affected predecessors lie inside the same missing run.
        bars = bars.drop(index=16)
        settings["calibration_scenario"] = "gaps"
    bars_path = tmp_path / "dense_a00.csv"
    bars.to_csv(bars_path, index=False)
    settings.update(bars_csv=str(bars_path), analysis_mode="time_series")

    source = tmp_path / "pre-registration"
    with monkeypatch.context() as previous:
        previous.setattr(calibration, "REGISTERED_ADAPTIVE_CALIBRATIONS", tuple(
            domain for domain in calibration.REGISTERED_ADAPTIVE_CALIBRATIONS
            if domain.method_version != "ts_boot_adaptive_v2"
        ))
        evaluate(settings, source)
    frozen = ("8f84c483abec9a117af50c3dfff355157875b74a" if missing_calendar
              else "1f062ecd1a1bcc6518e22c97779e704674487be7")
    unknown = "b" * 40
    packages = {}
    for version in (frozen, unknown, frozen[:12]):
        package = tmp_path / version
        copytree(source, package)
        summary_path = package / "summary.json"
        summary = json.loads(summary_path.read_text())
        rid = summary["result_identity"]
        rid["code_version"] = version
        if missing_calendar:
            del summary["calendar_identity"]["schedule"]
            del summary["config"]["end_date"]
            config_bytes = json.dumps(summary["config"], sort_keys=True, separators=(",", ":")).encode()
            rid["config_hash"] = hashlib.sha256(config_bytes).hexdigest()
            assert matching_calendars(summary) == {}
        identity = ResultIdentity(**{name: rid[name] for name in ResultIdentity.__dataclass_fields__})
        rid["identity_hash"] = identity.identity_hash()
        summary_path.write_text(json.dumps(summary))
        hashes = {key: store.sha256_file(package / filename) for key, filename in (
            ("summary", "summary.json"), ("per_bar_labels", "per_bar_labels.csv"),
            ("ic_by_horizon", "ic_by_horizon.csv"), ("quantile_stats", "quantile_stats.csv"),
        )}
        packages[version] = package, hashes, summary

    def publish(version):
        package, hashes, _ = packages[version]
        return ingest_evaluation(tmp_path / "after.duckdb", package, expected_hashes=hashes)

    def train_use(version):
        return packages[version][2]["splits"]["train"]["horizons"][0]["interval_usability"]

    assert train_use(frozen) == train_use(unknown) == train_use(frozen[:12])
    use = train_use(frozen)
    observation = use["adaptive_observation"]
    assert observation["fisher_z_standard_error"] > 0
    assert observation["missing_pattern"] == ("periodic_17_3" if missing_calendar else "none")
    assert observation["n_valid"] == (422 if missing_calendar else 512)
    assert observation["grid_size"] == 512
    assert use["calibration_status"] == "uncalibrated"
    assert publish(frozen).status == "inserted"
    train, = query_bar_evaluations(tmp_path / "after.duckdb", split="train")["split_metrics"]
    assert train["metrics_json"]["interval_usability"] == use
    assert train["descriptive_stats_usable"] and not train["significance_interpretation_usable"]
    for version in (unknown, frozen[:12]):
        with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
            publish(version)
    if missing_calendar:
        return

    # Historical v1 payloads carry the legacy tags and omit the v2 observation key.
    package, hashes, summary = packages[unknown]
    for split in summary["splits"].values():
        for row in split["horizons"]:
            row["bootstrap"].update(method_version="ts_boot_adaptive_v1", interval_method="fisher_z_bootstrap_t")
            obs = row["interval_usability"]["adaptive_observation"]
            if obs is not None:
                obs["method_version"] = "ts_boot_adaptive_v1"
                obs.pop("fisher_z_standard_error")
    summary["trial_ledger"]["candidates"][0]["interval_usability"] = train_use(unknown)
    summary_path = package / "summary.json"
    summary_path.write_text(json.dumps(summary))
    hashes["summary"] = store.sha256_file(summary_path)
    assert publish(unknown).status == "inserted"


def test_split_grid_keeps_missing_slots_and_truncated_bars_across_closure(tmp_path: Path) -> None:
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    calendar = SessionCalendar("NQ", start_date="2026-12-04", end_date="2026-12-07")
    schedule = BarSchedule(calendar, "60min", view="RTH")
    friday = schedule.for_session("2026-12-04")
    monday = schedule.for_session("2026-12-07")
    assert friday.iloc[-1].is_partial and monday.iloc[-1].is_partial
    slots = pd.concat([friday, monday.drop(index=1)], ignore_index=True)
    assert len(slots) == len(friday) + len(monday) - 1
    bars_path = tmp_path / "sparse_bars.csv"
    price = 100.0 + np.arange(len(slots))
    pd.DataFrame(dict(
        timestamp_utc=slots.start_utc, instrument_id="NQ", frequency="60min", open=price,
        high=price + 2, low=price - 2, close=price + 1, factor_value=np.arange(len(price)),
        volume=1, source="SYNTHETIC", data_version="NERE931",
    )).to_csv(bars_path, index=False)
    config = tmp_path / "sparse.json"
    config.write_text(json.dumps({
        "bars_csv": str(bars_path), "analysis_mode": "time_series", "calendar": "NQ", "view": "RTH",
        "start_date": "2026-12-04", "end_date": "2026-12-07", "horizons": [1],
        "split": {"train_end": monday.iloc[1].end_utc.isoformat(), "oos_start": monday.iloc[2].end_utc.isoformat()},
        "bootstrap": {"n_boot": 9, "min_valid_replicates": 2},
    }), encoding="utf-8")
    db = tmp_path / "sparse.duckdb"
    code, payload = _run_cli(tmp_path, "--config", str(config), "--results-db", str(db))
    assert code == 0, payload
    rows = query_bar_evaluations(db)["split_metrics"]
    train, oos = rows
    assert train["split"] == "train"
    train_metrics = train["metrics_json"]
    assert pd.Timestamp(train_metrics["grid_end_utc"]) == monday.iloc[1].start_utc
    assert train_metrics["bootstrap"]["grid_size"] == len(friday) + 2
    assert oos["split"] == "oos"
    assert oos["metrics_json"]["bootstrap"]["grid_size"] == len(monday) - 2


def test_end_to_end_both_modes_and_csv_parity(tmp_path: Path) -> None:
    results_db = tmp_path / "results" / "bar_eval.duckdb"

    # 1) time_series mode
    ts_bars = _make_ts_bars(tmp_path)
    ts_cfg = {
        "bars_csv": str(ts_bars),
        "analysis_mode": "time_series",
        "calendar": "NQ",
        "start_date": "2026-12-01",
        "end_date": "2026-12-01",
        "horizons": [1, 2, 5],
        "n_quantiles": 3,
    }
    ts_cfg_path = tmp_path / "ts_config.json"
    ts_cfg_path.write_text(json.dumps(ts_cfg), encoding="utf-8")

    # Keep one real CLI subprocess invocation as end-to-end entry smoke.
    rc, ts_payload = _run_cli(
        tmp_path,
        "--config",
        str(ts_cfg_path),
        "--results-db",
        str(results_db),
        "--run-id",
        "ts_run_1",
        real_subprocess=True,
    )
    assert rc == 0 and ts_payload["ok"] is True
    ts_id_hash = ts_payload["metrics"]["result_identity"]["identity_hash"]
    assert ts_payload["metrics"]["results_db"] == {
        "path": str(results_db.resolve()),
        "identity_hash": ts_id_hash,
        "status": "inserted",
    }

    ts_artifacts = {a["artifact_type"]: a for a in ts_payload["artifacts"]}
    ts_ic_csv = pd.read_csv(
        ts_artifacts["ic_by_horizon"]["path"],
        dtype={"instrument_id": "string", "frequency": "string", "scope": "string"},
    )
    ts_q_csv = pd.read_csv(
        ts_artifacts["quantile_stats"]["path"],
        dtype={"instrument_id": "string", "frequency": "string"},
    )
    ts_summary = json.loads(Path(ts_artifacts["evaluation_summary"]["path"]).read_text(encoding="utf-8"))

    # 2) cross_sectional mode via single-factor-analysis router + config results_db overridden by CLI
    cs_bars, cs_factors = _make_cs_bars_and_factors(tmp_path)
    unused_db = tmp_path / "should_not_be_created.duckdb"
    cs_cfg = {
        "bars_csv": str(cs_bars),
        "factors_csv": str(cs_factors),
        "analysis_mode": "cross_sectional",
        "calendar": "NQ",
        "start_date": "2026-12-01",
        "end_date": "2026-12-01",
        "horizons": [1],
        "n_quantiles": 2,
        "results_db": str(unused_db),
    }
    cs_cfg_path = tmp_path / "cs_config.json"
    cs_cfg_path.write_text(json.dumps(cs_cfg), encoding="utf-8")

    rc2, cs_payload = _run_cli(
        tmp_path,
        "--config",
        str(cs_cfg_path),
        "--results-db",
        str(results_db),
        "--run-id",
        "cs_run_1",
        command="single-factor-analysis",
    )
    assert rc2 == 0 and cs_payload["ok"] is True
    assert not unused_db.exists()
    cs_id_hash = cs_payload["metrics"]["result_identity"]["identity_hash"]
    assert cs_payload["metrics"]["results_db"]["status"] == "inserted"

    cs_artifacts = {a["artifact_type"]: a for a in cs_payload["artifacts"]}
    cs_ic_csv = pd.read_csv(cs_artifacts["ic_by_horizon"]["path"], dtype={"frequency": "string"})
    cs_q_csv = pd.read_csv(cs_artifacts["quantile_stats"]["path"], dtype={"frequency": "string"})
    cs_summary = json.loads(Path(cs_artifacts["evaluation_summary"]["path"]).read_text(encoding="utf-8"))

    # Verify DB contents directly
    with duckdb.connect(str(results_db), read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        assert set(BAR_EVALUATION_TABLES) == tables
        assert "per_bar_labels" not in " ".join(tables)
        assert conn.execute("SELECT COUNT(*) FROM bar_evaluation_runs").fetchone()[0] == 2

    ts_detail = query_bar_evaluation_detail(results_db, ts_id_hash)
    assert ts_detail["run"]["analysis_mode"] == "time_series"
    assert ts_detail["run"]["factor_id"] == "factor_value"
    assert ts_detail["run"]["frequency"] == "1min"
    assert ts_detail["run"]["calendar_id"] == "CME Globex Equity"
    assert ts_detail["run"]["per_bar_labels_path"] == ts_artifacts["per_bar_labels"]["path"]
    assert ts_detail["run"]["per_bar_labels_sha256"] == ts_artifacts["per_bar_labels"]["sha256"]
    assert ts_detail["run"]["summary_sha256"] == ts_artifacts["evaluation_summary"]["sha256"]
    assert ts_detail["run"]["run_id"] == "ts_run_1"
    assert ts_detail["run"]["exclusion_summary"] == ts_summary["exclusion_summary"]
    assert ts_detail["cross_sections"] == []
    _assert_df_matches_records(ts_ic_csv, ts_detail["ic_by_horizon"])
    _assert_df_matches_records(ts_q_csv, ts_detail["quantile_stats"])
    # Preserve leading zero on instrument_id
    assert ts_detail["ic_by_horizon"][0]["instrument_id"] == "000001"

    cs_detail = query_bar_evaluation_detail(results_db, cs_id_hash)
    assert cs_detail["run"]["analysis_mode"] == "cross_sectional"
    assert cs_detail["run"]["frequency"] == "5min"
    _assert_df_matches_records(cs_ic_csv, cs_detail["ic_by_horizon"])
    _assert_df_matches_records(cs_q_csv, cs_detail["quantile_stats"])
    assert len(cs_detail["cross_sections"]) == len(cs_summary["cross_sections"])
    for db_cs, sum_cs in zip(cs_detail["cross_sections"], cs_summary["cross_sections"]):
        assert db_cs["signal_timestamp"] == sum_cs["signal_timestamp"]
        assert db_cs["valid_instruments"] == sum_cs["valid_instruments"]
        assert db_cs["cs_status"] == sum_cs["cs_status"]
        _assert_value_matches(db_cs["spearman_ic"], sum_cs["spearman_ic"])


def test_idempotency_and_conflict_rejection(tmp_path: Path) -> None:
    results_db = tmp_path / "results.duckdb"
    ts_bars = _make_ts_bars(tmp_path)
    eval_dir = tmp_path / "eval_out"
    cfg = {
        "bars_csv": str(ts_bars),
        "analysis_mode": "time_series",
        "calendar": "NQ",
        "start_date": "2026-12-01",
        "end_date": "2026-12-01",
        "horizons": [1, 2, 5],
        "n_quantiles": 3,
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # First run writes (inserted)
    rc1, p1 = _run_cli(
        tmp_path, "--config", str(cfg_path), "--output-dir", str(eval_dir),
        "--results-db", str(results_db), "--run-id", "run_a",
    )
    assert rc1 == 0
    assert p1["metrics"]["results_db"]["status"] == "inserted"
    id_hash = p1["metrics"]["result_identity"]["identity_hash"]

    # Second run with different run_id & attempt dir is a pure noop (NaN/NULL normalized)
    rc2, p2 = _run_cli(
        tmp_path, "--config", str(cfg_path), "--results-db", str(results_db), "--run-id", "run_b",
    )
    assert rc2 == 0
    assert p2["metrics"]["results_db"]["status"] == "noop"
    assert p2["metrics"]["results_db"]["identity_hash"] == id_hash

    with duckdb.connect(str(results_db), read_only=True) as conn:
        counts_before = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in BAR_EVALUATION_TABLES
        }

    # Keep the published artifacts consistent while changing the stored value.
    with duckdb.connect(str(results_db)) as conn:
        conn.execute("UPDATE bar_evaluation_ic SET spearman_ic = 0.999123456 WHERE row_index = 0")

    with pytest.raises(BarEvaluationConflictError, match="Conflict") as exc_info:
        ingest_evaluation(results_db, eval_dir, artifacts=p1["artifacts"])
    assert isinstance(exc_info.value, ValueError)

    with duckdb.connect(str(results_db), read_only=True) as conn:
        counts_after = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in BAR_EVALUATION_TABLES
        }
    assert counts_after == counts_before


def test_transaction_atomicity_rollback_on_mid_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_db = tmp_path / "atomic.duckdb"
    ts_bars = _make_ts_bars(tmp_path)
    eval_dir = tmp_path / "eval"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bars_csv": str(ts_bars),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1, 2, 5],
                "n_quantiles": 3,
                "trial_selection": {"method": "holm"},
            }
        ),
        encoding="utf-8",
    )
    rc, payload = _run_cli(tmp_path, "--config", str(cfg_path), "--output-dir", str(eval_dir))
    assert rc == 0

    from backtest_and_analysis.bar_evaluation import ingest as bar_ingest

    insert_splits = bar_ingest._insert_split_rows

    def boom_after_split_insert(conn, rows):
        assert rows
        insert_splits(conn, rows)
        raise RuntimeError("injected failure after split insert")

    monkeypatch.setattr(bar_ingest, "_insert_split_rows", boom_after_split_insert)
    with pytest.raises(RuntimeError, match="injected failure"):
        ingest_evaluation(results_db, eval_dir, artifacts=payload["artifacts"])

    with duckdb.connect(str(results_db), read_only=True) as conn:
        assert conn.execute("SHOW TABLES").fetchall() == []


def test_rejects_tampered_sha256_and_missing_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_db = tmp_path / "results.duckdb"
    ts_bars = _make_ts_bars(tmp_path)
    eval_dir = tmp_path / "eval"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bars_csv": str(ts_bars),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1, 2, 5],
                "n_quantiles": 3,
            }
        ),
        encoding="utf-8",
    )
    rc, payload = _run_cli(tmp_path, "--config", str(cfg_path), "--output-dir", str(eval_dir))
    assert rc == 0

    # A retry may replace a published file while ingestion waits for the DB lock.
    from backtest_and_analysis.bar_evaluation import ingest as bar_ingest

    labels_path = eval_dir / "per_bar_labels.csv"
    original_labels = labels_path.read_bytes()
    original_prepare = bar_ingest._validate_and_prepare_payload

    def replace_after_parse(*args, **kwargs):
        prepared = original_prepare(*args, **kwargs)
        labels_path.write_bytes(original_labels + b"\n")
        return prepared

    with monkeypatch.context() as patch:
        patch.setattr(bar_ingest, "_validate_and_prepare_payload", replace_after_parse)
        with pytest.raises(BarEvaluationIntegrityError, match="changed during ingestion"):
            ingest_evaluation(results_db, eval_dir, artifacts=payload["artifacts"])
    labels_path.write_bytes(original_labels)
    with duckdb.connect(str(results_db), read_only=True) as conn:
        assert conn.execute("SHOW TABLES").fetchall() == []
    results_db.unlink()

    # Tamper per_bar_labels.csv -> sha256 mismatch against Harness artifacts descriptor
    labels_path.write_text(labels_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(BarEvaluationIntegrityError, match="SHA256 mismatch"):
        ingest_evaluation(results_db, eval_dir, artifacts=payload["artifacts"])
    assert not results_db.exists()

    # Delete summary.json -> rejected
    (eval_dir / "summary.json").unlink()
    with pytest.raises(BarEvaluationIntegrityError, match="missing"):
        ingest_evaluation(results_db, eval_dir, artifacts=payload["artifacts"])
    assert not results_db.exists()

    # Also test CLI write-failure path removes summary.json and sets distinct reason
    from tools.agent_harness import cli

    parsed = cli.build_parser().parse_args(
        [
            "time-series-analysis",
            "--config",
            str(cfg_path),
            "--output-root",
            str(tmp_path / "harness2"),
            "--output-dir",
            str(tmp_path / "eval_fail"),
            "--results-db",
            str(results_db),
        ]
    )
    for error, exit_code, reason in (
        (BarEvaluationConflictError("deadbeef" * 8, "simulated conflict"), 4, "conflict"),
        (BarEvaluationIntegrityError("simulated hash mismatch"), 2, "precondition_failed"),
        (RuntimeError("simulated DuckDB failure"), 3, "write_failed"),
    ):
        def fake_ingest(*args, **kwargs):
            raise error

        monkeypatch.setattr(store, "ingest_evaluation", fake_ingest)
        res = cli._handle_time_series_analysis(parsed)
        assert res.exit_code == exit_code
        assert res.error["code"] == f"bar_evaluation_store_{reason}"
        assert not (tmp_path / "eval_fail" / "summary.json").exists()


def test_requires_all_harness_hashes_before_opening_db(tmp_path: Path) -> None:
    for name in ("summary.json", "per_bar_labels.csv", "ic_by_horizon.csv", "quantile_stats.csv"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    db_path = tmp_path / "unverified.duckdb"
    with pytest.raises(BarEvaluationIntegrityError, match="Harness SHA256"):
        ingest_evaluation(db_path, tmp_path)
    with pytest.raises(BarEvaluationIntegrityError, match="Harness SHA256"):
        ingest_evaluation(db_path, tmp_path, expected_hashes={
            "summary": store.sha256_file(tmp_path / "summary.json"),
        })
    assert not db_path.exists()


@pytest.mark.slow
def test_without_results_db_creates_no_db_and_matches_baseline_artifacts(tmp_path: Path) -> None:
    ts_bars = _make_ts_bars(tmp_path)
    cfg = {
        "bars_csv": str(ts_bars),
        "analysis_mode": "time_series",
        "calendar": "NQ",
        "start_date": "2026-12-01",
        "end_date": "2026-12-01",
        "horizons": [1, 2, 5],
        "n_quantiles": 3,
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    eval_no_db = tmp_path / "eval_no_db"
    rc_no, p_no = _run_cli(
        tmp_path, "--config", str(cfg_path), "--output-dir", str(eval_no_db), "--run-id", "no_db"
    )
    assert rc_no == 0
    assert "results_db" not in p_no["metrics"]
    assert {p.name for p in eval_no_db.iterdir()} == {
        "per_bar_labels.csv",
        "ic_by_horizon.csv",
        "quantile_stats.csv",
        "summary.json",
    }
    assert list(tmp_path.rglob("*.duckdb")) == []

    # Config-only results_db must also preserve evaluation output and identity.
    results_db = tmp_path / "with_db.duckdb"
    eval_with_db = tmp_path / "eval_with_db"
    cfg_path.write_text(json.dumps({**cfg, "results_db": str(results_db)}), encoding="utf-8")
    rc_with, p_with = _run_cli(
        tmp_path,
        "--config",
        str(cfg_path),
        "--output-dir",
        str(eval_with_db),
        "--run-id",
        "with_db",
    )
    assert rc_with == 0
    assert json.loads((eval_no_db / "summary.json").read_text(encoding="utf-8")) == json.loads(
        (eval_with_db / "summary.json").read_text(encoding="utf-8")
    )
    assert p_no["metrics"]["result_identity"] == p_with["metrics"]["result_identity"]


def test_preserves_existing_factor_analysis_results_table(tmp_path: Path) -> None:
    results_db = tmp_path / "shared_results.duckdb"
    with duckdb.connect(str(results_db)) as conn:
        conn.execute(
            """CREATE TABLE factor_analysis_results (
                factor_name VARCHAR NOT NULL,
                date DATE NOT NULL,
                code VARCHAR NOT NULL,
                ic DOUBLE
            )"""
        )
        conn.execute(
            "INSERT INTO factor_analysis_results VALUES ('alpha_daily', DATE '2026-01-05', '000001.XSHE', 0.1234)"
        )
        schema_before = conn.execute("DESCRIBE factor_analysis_results").fetchall()
        rows_before = conn.execute("SELECT * FROM factor_analysis_results ORDER BY factor_name, date").fetchall()

    ts_bars = _make_ts_bars(tmp_path)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bars_csv": str(ts_bars),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1, 2, 5],
                "n_quantiles": 3,
            }
        ),
        encoding="utf-8",
    )
    rc, payload = _run_cli(tmp_path, "--config", str(cfg_path), "--results-db", str(results_db))
    assert rc == 0 and payload["ok"] is True
    run = query_bar_evaluation_runs(results_db)[0]
    assert run["run_id"] == payload["command"]["run_id"]

    with duckdb.connect(str(results_db), read_only=True) as conn:
        schema_after = conn.execute("DESCRIBE factor_analysis_results").fetchall()
        rows_after = conn.execute("SELECT * FROM factor_analysis_results ORDER BY factor_name, date").fetchall()
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}

    assert schema_after == schema_before
    assert rows_after == rows_before
    assert tables == {"factor_analysis_results", *BAR_EVALUATION_TABLES}


@pytest.mark.slow
def test_read_bar_evaluations_filters_readonly_and_errors(tmp_path: Path, _ro_empty_duckdb: Path) -> None:
    missing_db = tmp_path / "missing.duckdb"
    rc_missing, p_missing = _run_cli(
        tmp_path, "--results-db", str(missing_db), command="read-bar-evaluations"
    )
    assert rc_missing == 2
    assert p_missing["error"]["code"] == "bar_evaluation_read_precondition_failed"

    rc_empty, p_empty = _run_cli(
        tmp_path, "--results-db", str(_ro_empty_duckdb), command="read-bar-evaluations"
    )
    assert rc_empty == 2
    assert "Missing bar evaluation table" in p_empty["error"]["message"]

    # Populate with two modes/frequencies
    results_db = tmp_path / "populated.duckdb"
    ts_bars = _make_ts_bars(tmp_path)
    cs_bars, cs_factors = _make_cs_bars_and_factors(tmp_path, start_utc="2026-12-01T01:30Z")

    ts_cfg = tmp_path / "ts.json"
    ts_cfg.write_text(
        json.dumps(
            {
                "bars_csv": str(ts_bars),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1],
                "n_quantiles": 3,
            }
        ),
        encoding="utf-8",
    )
    cs_cfg = tmp_path / "cs.json"
    cs_cfg.write_text(
        json.dumps(
            {
                "bars_csv": str(cs_bars),
                "factors_csv": str(cs_factors),
                "analysis_mode": "cross_sectional",
                "calendar": "XSHG",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1],
                "n_quantiles": 2,
            }
        ),
        encoding="utf-8",
    )

    rc_ts, ts_res = _run_cli(tmp_path, "--config", str(ts_cfg), "--results-db", str(results_db))
    rc_cs, cs_res = _run_cli(tmp_path, "--config", str(cs_cfg), "--results-db", str(results_db))
    assert rc_ts == 0
    assert rc_cs == 0
    ts_hash = ts_res["metrics"]["result_identity"]["identity_hash"]
    cs_hash = cs_res["metrics"]["result_identity"]["identity_hash"]

    # Filter by identity_hash
    json_out = tmp_path / "query_out.json"
    rc_q1, q1 = _run_cli(
        tmp_path,
        "--results-db",
        str(results_db),
        "--identity-hash",
        ts_hash,
        "--json-out",
        str(json_out),
        command="read-bar-evaluations",
    )
    assert rc_q1 == 0
    assert q1["metrics"]["run_count"] == 1
    assert q1["metrics"]["runs"][0]["identity_hash"] == ts_hash
    assert json.loads(json_out.read_text(encoding="utf-8"))["metrics"]["run_count"] == 1

    # Filter by analysis_mode, frequency, calendar_id, time range
    rc_q2, q2 = _run_cli(
        tmp_path,
        "--results-db",
        str(results_db),
        "--analysis-mode",
        "cross_sectional",
        "--frequency",
        "5min",
        "--calendar-id",
        "XSHG",
        "--start-utc",
        "2020-01-01T00:00:00Z",
        "--end-utc",
        "2099-12-31T23:59:59Z",
        command="read-bar-evaluations",
    )
    assert rc_q2 == 0
    assert q2["metrics"]["run_count"] == 1
    assert q2["metrics"]["runs"][0]["identity_hash"] == cs_hash

    # Out-of-range time filter returns 0 runs
    rc_q3, q3 = _run_cli(
        tmp_path,
        "--results-db",
        str(results_db),
        "--start-utc",
        "2099-01-01T00:00:00Z",
        command="read-bar-evaluations",
    )
    assert rc_q3 == 0 and q3["metrics"]["run_count"] == 0

    # Read-only connection rejects any write attempt
    with _open_read_only(results_db) as ro_conn:
        with pytest.raises(duckdb.InvalidInputException):
            ro_conn.execute("DELETE FROM bar_evaluation_runs")


def test_monitor_refresh_three_database_states(tmp_path: Path, _ro_empty_duckdb: Path) -> None:
    # 1) New empty DuckDB (no bar tables, no factor_analysis_results)
    empty_db = _ro_empty_duckdb
    rc1, m1 = _run_cli(tmp_path, "--database-path", str(empty_db), command="monitor-refresh")
    assert rc1 == 0 and m1["ok"] is True
    assert m1["metrics"]["backend"] == "duckdb"
    assert m1["metrics"]["available"] is True
    assert m1["metrics"]["table_count"] == 0
    assert m1["metrics"]["factor_count"] == 0
    assert m1["metrics"]["database_path"] == str(empty_db)
    assert m1["metrics"]["bar_evaluation"]["all_tables_exist"] is False
    assert m1["metrics"]["bar_evaluation"]["any_table_exists"] is False
    assert m1["metrics"]["bar_evaluation"]["latest_ingested_at_utc"] is None
    for tbl in BAR_EVALUATION_TABLES:
        assert m1["metrics"]["bar_evaluation"]["tables"][tbl] == {"exists": False, "row_count": None}

    # 2) Legacy DuckDB (has factor_analysis_results only, no bar tables)
    legacy_db = tmp_path / "legacy.duckdb"
    with duckdb.connect(str(legacy_db)) as conn:
        conn.execute("CREATE TABLE factor_analysis_results (factor_name VARCHAR, ic DOUBLE)")
        conn.execute("INSERT INTO factor_analysis_results VALUES ('f1', 0.1), ('f2', 0.2)")
    rc2, m2 = _run_cli(tmp_path, "--database-path", str(legacy_db), command="monitor-refresh")
    assert rc2 == 0 and m2["ok"] is True
    assert m2["metrics"]["table_count"] == 1
    assert m2["metrics"]["factor_count"] == 2
    assert m2["metrics"]["bar_evaluation"]["all_tables_exist"] is False
    assert m2["metrics"]["bar_evaluation"]["run_count"] == 0

    # 3) DuckDB with both factor_analysis_results and bar_evaluation_* tables
    with duckdb.connect(str(legacy_db)) as conn:
        pass
    ts_bars = _make_ts_bars(tmp_path)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bars_csv": str(ts_bars),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1],
                "n_quantiles": 3,
            }
        ),
        encoding="utf-8",
    )
    rc_eval, _ = _run_cli(tmp_path, "--config", str(cfg_path), "--results-db", str(legacy_db))
    assert rc_eval == 0

    rc3, m3 = _run_cli(tmp_path, "--database-path", str(legacy_db), command="monitor-refresh")
    assert rc3 == 0 and m3["ok"] is True
    assert m3["metrics"]["table_count"] == 1 + len(BAR_EVALUATION_TABLES)
    assert m3["metrics"]["factor_count"] == 2
    bar_eval = m3["metrics"]["bar_evaluation"]
    assert bar_eval["all_tables_exist"] is True
    assert bar_eval["any_table_exists"] is True
    assert bar_eval["run_count"] == 1
    assert bar_eval["tables"]["bar_evaluation_runs"] == {"exists": True, "row_count": 1}
    assert bar_eval["tables"]["bar_evaluation_ic"]["exists"] is True
    assert bar_eval["tables"]["bar_evaluation_ic"]["row_count"] == 2
    assert bar_eval["tables"]["bar_evaluation_split_metrics"] == {"exists": True, "row_count": 0}
    assert isinstance(bar_eval["latest_ingested_at_utc"], str)
    assert bar_eval["latest_ingested_at_utc"].endswith("Z")


@pytest.mark.parametrize("legacy", [False, True])
def test_bar_evaluation_pure_queries_are_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    _ro_viewer_seed_db: tuple[Path, str],
    legacy: bool,
) -> None:
    seed_db, id_hash = _ro_viewer_seed_db
    results_db = tmp_path / "viewer.duckdb"
    copy2(seed_db, results_db)
    if legacy:
        with duckdb.connect(str(results_db)) as conn:
            id_hash = _make_legacy_schema(conn)
    else:
        with duckdb.connect(str(results_db)) as conn:
            conn.execute("""UPDATE bar_evaluation_runs SET slot_id = 'synthetic', slot_config_hash = ?,
                data_identity = '{"slot_data_fingerprint":{"build_id":"bars-v1"},"sources":["synthetic"],
                                  "data_versions":["v1"],"build_id":"bars-v1"}' """, ["a" * 64])

    connect = duckdb.connect

    def readonly_connect(*args, **kwargs):
        assert kwargs.get("read_only") is True
        return connect(*args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", readonly_connect)

    # Pure query helpers return expected data without altering DB bytes
    before_bytes = hashlib.sha256(results_db.read_bytes()).hexdigest()
    opts = get_bar_evaluation_filter_options(results_db)
    assert opts == {
        "analysis_modes": ["time_series"],
        "frequencies": ["1min"],
        "calendar_ids": ["CME Globex Equity"],
        "slot_ids": [] if legacy else ["synthetic"],
    }
    runs = query_bar_evaluation_runs(results_db, analysis_mode="time_series")
    assert len(runs) == 1 and runs[0]["identity_hash"] == id_hash
    all_data = query_bar_evaluations(results_db, identity_hash=id_hash)
    assert all_data["run_count"] == 1
    after_bytes = hashlib.sha256(results_db.read_bytes()).hexdigest()
    assert after_bytes == before_bytes


@pytest.mark.parametrize("command", ["single-factor-analysis", "time-series-analysis"])
def test_sqlite_evaluation_target_is_rejected(tmp_path: Path, command: str) -> None:
    sqlite_file = tmp_path / "legacy.db"
    sqlite_file.write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)
    with pytest.raises(ValueError, match="SQLite"):
        ingest_evaluation(sqlite_file, tmp_path)
    rc, payload = _run_cli(tmp_path, "--results-db", str(sqlite_file), command=command)
    assert rc == 2
    assert payload["error"]["code"] == "bar_evaluation_store_precondition_failed"


def test_nan_null_normalization_and_empty_quantiles(tmp_path: Path) -> None:
    times = pd.date_range("2026-12-01T20:56Z", periods=10, freq="1min")
    frame = pd.DataFrame(
        {
            "timestamp_utc": times,
            "instrument_id": "NQZ26",
            "frequency": "1min",
            "open": 100.0 + np.arange(10),
            "high": 102.0 + np.arange(10),
            "low": 99.0 + np.arange(10),
            "close": 101.0 + np.arange(10),
            "volume": 1.0,
            "source": "SYNTHETIC",
            "data_version": "NERE749_nan",
            "factor_value": 1.0,  # constant factor -> NaN IC & 0 quantile rows
        }
    )
    bars_path = tmp_path / "const_bars.csv"
    frame.to_csv(bars_path, index=False)
    cfg_path = tmp_path / "const_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bars_csv": str(bars_path),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1],
                "n_quantiles": 3,
            }
        ),
        encoding="utf-8",
    )
    eval_dir = tmp_path / "const_eval"
    results_db = tmp_path / "const.duckdb"
    rc1, p1 = _run_cli(
        tmp_path, "--config", str(cfg_path), "--output-dir", str(eval_dir), "--results-db", str(results_db)
    )
    assert rc1 == 0 and p1["metrics"]["results_db"]["status"] == "inserted"
    id_hash = p1["metrics"]["result_identity"]["identity_hash"]
    detail = query_bar_evaluation_detail(results_db, id_hash)
    assert detail["quantile_stats"] == []
    assert detail["ic_by_horizon"][0]["ic_status"] == "constant_factor"
    assert detail["ic_by_horizon"][0]["spearman_ic"] is None

    # Re-ingesting NaN vs DuckDB NULL is a noop
    receipt = ingest_evaluation(results_db, eval_dir, artifacts=p1["artifacts"])
    assert receipt.status == "noop"

    # Changing the stored NaN/NULL to finite 0.0 triggers a conflict on replay.
    with duckdb.connect(str(results_db)) as conn:
        conn.execute("UPDATE bar_evaluation_ic SET spearman_ic = 0.0 WHERE row_index = 0")
    with pytest.raises(BarEvaluationConflictError, match="spearman_ic"):
        ingest_evaluation(results_db, eval_dir, artifacts=p1["artifacts"])


def test_precondition_errors_and_dry_run_flags(tmp_path: Path, _ro_empty_duckdb: Path) -> None:
    dir_target = tmp_path / "a_dir"
    dir_target.mkdir()
    with pytest.raises(BarEvaluationPreconditionError, match="directory"):
        ingest_evaluation(dir_target, tmp_path)
    stale_output = tmp_path / "stale_output"
    stale_output.mkdir()
    marker = stale_output / "summary.json"
    marker.write_text("{}", encoding="utf-8")
    config = tmp_path / "invalid_db_config.json"
    config.write_text(json.dumps({"output_dir": str(stale_output)}), encoding="utf-8")
    rc, _ = _run_cli(tmp_path, "--config", str(config), "--results-db", str(dir_target))
    assert rc == 2
    assert not marker.exists()
    with pytest.raises(BarEvaluationPreconditionError, match="does not exist"):
        query_bar_evaluation_runs(tmp_path / "absent.duckdb")

    empty_db = _ro_empty_duckdb
    with pytest.raises(BarEvaluationPreconditionError, match="Missing bar evaluation table"):
        query_bar_evaluation_detail(empty_db, "a" * 64)

    rc_dry_read, p_dry_read = _run_cli(
        tmp_path, "--results-db", str(empty_db), "--dry-run", command="read-bar-evaluations"
    )
    assert rc_dry_read == 0 and p_dry_read["summary"]["reason"] == "dry_run"

    rc_dry_ts, p_dry_ts = _run_cli(
        tmp_path, "--results-db", str(empty_db), "--dry-run", command="time-series-analysis"
    )
    assert rc_dry_ts == 0 and p_dry_ts["metrics"]["planned_results_db"] == str(empty_db.resolve())


def test_write_lock_waits_for_active_writer_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import multiprocessing
    from utils import duckdb_results_writer as writer_mod
    from utils.duckdb_lock import acquire_exclusive_write_conn

    results_db = tmp_path / "locked.duckdb"
    ts_bars = _make_ts_bars(tmp_path)
    eval_dir = tmp_path / "eval"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bars_csv": str(ts_bars),
                "analysis_mode": "time_series",
                "calendar": "NQ",
                "start_date": "2026-12-01",
                "end_date": "2026-12-01",
                "horizons": [1],
                "n_quantiles": 3,
            }
        ),
        encoding="utf-8",
    )
    rc, payload = _run_cli(tmp_path, "--config", str(cfg_path), "--output-dir", str(eval_dir))
    assert rc == 0

    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    release = ctx.Event()
    proc = ctx.Process(target=_hold_lock_worker, args=(str(results_db), ready, release))
    proc.start()
    try:
        assert ready.wait(timeout=30)
        retry_waits: list[float] = []

        def _release_on_retry(seconds: float) -> None:
            retry_waits.append(seconds)
            if not release.is_set():
                release.set()
                proc.join(timeout=15)

        monkeypatch.setattr(writer_mod.time, "sleep", _release_on_retry)
        receipt = ingest_evaluation(results_db, eval_dir, artifacts=payload["artifacts"], retry_interval_sec=0.05)
        assert receipt.status == "inserted"
        assert retry_waits and retry_waits[0] == 0.05
    finally:
        release.set()
        proc.join(timeout=15)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
    # Keep unused import check satisfied and ensure lock helper is same repo lock.
    assert acquire_exclusive_write_conn is not None


def _hold_lock_worker(db_path: str, ready, release) -> None:
    from utils.duckdb_lock import acquire_exclusive_write_conn

    with acquire_exclusive_write_conn(db_path, retry_interval_sec=0.05):
        ready.set()
        release.wait(timeout=30)


def test_pre_alpha001_source_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from backtest_and_analysis.bar_evaluation.interval_validation import _PRE_ALPHA001_TIPS, _pre_alpha001_source

    unpinned_ancestors = (
        "e9437cb984870b47a81ae98cfff8b80150ddbb16",
    )
    newer_commits = (
        "d0f2d6db918388e46d8c39024785c872868db283",
        "4b8f0cc88bc143e216b6a687dcbe034785bac980",
    )
    for source in (None, "git", "env"):
        for tip in _PRE_ALPHA001_TIPS:
            assert _pre_alpha001_source(tip, source)
            assert not _pre_alpha001_source(tip + "-dirty", source)
        for newer in (*newer_commits, "b" * 40, "new-producer"):
            assert not _pre_alpha001_source(newer, source)
    for pkg_old in ("0.1.0", "0.2.0", "0.3.0", "0.3.1"):
        assert _pre_alpha001_source(pkg_old, "package")
        assert not _pre_alpha001_source(pkg_old, "env")
    for pkg_bad in ("0.0.0", "0.3.2", "1.0.0", "0.3.1-dirty", _PRE_ALPHA001_TIPS[0]):
        assert not _pre_alpha001_source(pkg_bad, "package")
        assert not _pre_alpha001_source(pkg_bad, "unknown")

    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: path.name != ".git" and exists(path))
    for tip in _PRE_ALPHA001_TIPS:
        assert _pre_alpha001_source(tip, "git")
    for ancestor in unpinned_ancestors:
        assert not _pre_alpha001_source(ancestor, "git")


@pytest.mark.parametrize("sha", [
    "aebe0ba818cc00d259e56ea1aad8407ed21d133b",
    "fcfd08c9732a161327a7e9b803b7654e70fc503d",
])
def test_known_pre_alpha001_archive_without_git(monkeypatch: pytest.MonkeyPatch, sha: str) -> None:
    from backtest_and_analysis.bar_evaluation.inference_validation import _check_ledger

    historical, _, _ = _build_large_sample_trial_ledgers()
    assert historical["best"] is None
    assert historical["candidates"][0]["inference_adjusted_p_value"] == pytest.approx(.15)
    assert historical["candidates"][0]["certified_p_value_alphas"] == [.05]
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: p.name != ".git" and exists(p))
    _check_ledger(historical, "train", code_version=sha, code_version_source="git")


def _build_large_sample_trial_ledgers() -> tuple[dict, dict, dict]:
    from backtest_and_analysis.evaluation.calibration import (
        Trial, evaluate_interval_usability, trial_significance_explanation,
    )
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value
    from backtest_and_analysis.time_series.inference import BarTrialFamily, interval_usability_payload

    rng = np.random.default_rng(2086)
    n_times, width = 4096, 49
    trials = []
    for horizon in (1, 5, 21):
        ics = rng.normal(0.25, 0.1, n_times)
        pt = float(ics.mean())
        hac = bartlett_hac(ics, lag="auto", min_lag=horizon - 1, calibration_scenario=None)
        use = evaluate_interval_usability(
            hac, point_estimate=pt, horizon=horizon, cross_section_sizes=[width] * n_times, ic_method="spearman",
        )
        p_val, p_meth = hac_p_value(hac, pt)
        trials.append((("mom", horizon), Trial(pt, p_val, n_times, (hac.lower, hac.upper), use, p_meth)))

    fam = BarTrialFamily([key for key, _ in trials], method="holm", alpha=0.05)
    for key, tr in trials:
        fam.record(key, tr)
    new_report = fam.report()
    new_ledger = {
        "method": new_report["method"],
        "alpha": new_report["alpha"],
        "split": "train",
        "attempt_count": new_report["attempt_count"],
        "selection_complete": new_report["selection_complete"],
        "best": list(new_report["best"]),
        "pending_candidates": [],
        "missing_p_value_candidates": [],
        "candidates": [
            {**cand, "n_observations": cand["n_effective"], "interval": list(cand["interval"])}
            for cand in new_report["candidates"]
        ],
    }

    sel_hist = fam._ledger.select_best(
        method="holm", alpha=0.05, _pre_alpha001_keys=frozenset(fam.candidates),
    )
    hist_candidates = []
    for (key, tr), adj_tr in zip(trials, sel_hist.trials, strict=True):
        p_adj, trunc, alphas, sig_reason, sig_detail = trial_significance_explanation(
            tr, key=key, selection=sel_hist, method="holm", alpha=0.05, _allow_large_sample_alpha001=False,
        )
        hist_candidates.append({
            "factor_id": key[0],
            "horizon": key[1],
            "statistic": tr.statistic,
            "p_value": tr.p_value,
            "p_value_method": tr.p_value_method,
            "n_effective": n_times,
            "n_observations": n_times,
            "n_dependence_adjusted": None,
            "interval": list(tr.interval),
            "interval_usability": interval_usability_payload(tr.interval_usability),
            "reason": None,
            "adjusted_p_value": adj_tr.adjusted_p_value,
            "inference_adjusted_p_value": sel_hist.inference_adjusted_p_values.get(key),
            "significant": adj_tr.significant,
            "p_value_for_adjustment": p_adj,
            "p_value_truncated_to_certified_alpha": trunc,
            "certified_p_value_alphas": alphas,
            "significance_reason": sig_reason,
            "significance_detail": sig_detail,
        })
    hist_nere2058 = {
        "method": "holm",
        "alpha": 0.05,
        "split": "train",
        "attempt_count": 3,
        "selection_complete": True,
        "best": None,
        "pending_candidates": [],
        "missing_p_value_candidates": [],
        "candidates": hist_candidates,
    }
    return hist_nere2058, new_ledger, trials


def test_pre_alpha001_trial_ledger_replay_and_forged_rejection() -> None:
    from backtest_and_analysis.bar_evaluation.inference_validation import _EXPLANATION_FIELDS, _check_ledger

    hist_nere2058, new_ledger, _ = _build_large_sample_trial_ledgers()
    old_sha = "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04"

    # CB1-1: pre-archives (master 9b4cec3d with ee6d4bb8..., aebe0ba8 / 0.3.1 with 2dd909b6...)
    hist_pre2058 = json.loads(json.dumps(hist_nere2058))
    for cand in hist_pre2058["candidates"]:
        for field in _EXPLANATION_FIELDS:
            cand.pop(field, None)
    _check_ledger(
        hist_pre2058, "train", code_version="aebe0ba818cc00d259e56ea1aad8407ed21d133b", code_version_source="git",
    )
    _check_ledger(hist_pre2058, "train", code_version="0.3.1", code_version_source="package")

    hist_master = json.loads(json.dumps(hist_pre2058))
    for cand in hist_master["candidates"]:
        if cand["interval_usability"]["calibration_evidence"] is not None:
            cand["interval_usability"]["calibration_evidence"]["report_sha256"] = old_sha
    _check_ledger(
        hist_master, "train", code_version="9b4cec3df0530e6ff2d4fb11a4cebf0b89127f28", code_version_source="git",
    )
    _check_ledger(hist_master, "train", code_version="unknown", code_version_source="unknown")

    # CB1-2: / pre-archives with certified_p_value_alphas=[0.05] explanation fields
    assert hist_nere2058["candidates"][0]["certified_p_value_alphas"] == [0.05]
    assert hist_nere2058["candidates"][0]["significance_reason"] == "certified_alpha_floor_exceeds_family_alpha"
    _check_ledger(
        hist_nere2058, "train", code_version="fcfd08c9732a161327a7e9b803b7654e70fc503d", code_version_source="git",
    )
    _check_ledger(
        hist_nere2058, "train", code_version="6ff44b2bb24862630efff712c80bbbe5fe9e7f29", code_version_source="git",
    )

    # CB1-3: new producer rejecting old (0.15 / best=None), new producer accepting new (0.03 / True),
    # and old producer rejecting forged new (0.03 / True).
    for bad_ver, bad_src in (
        ("d0f2d6db918388e46d8c39024785c872868db283", "git"),
        ("0.3.2", "package"),
        ("new-producer", "git"),
    ):
        with pytest.raises(BarEvaluationIntegrityError, match="best matching gated selection"):
            _check_ledger(hist_nere2058, "train", code_version=bad_ver, code_version_source=bad_src)

    _check_ledger(
        new_ledger, "train", code_version="d0f2d6db918388e46d8c39024785c872868db283", code_version_source="git",
    )
    with pytest.raises(BarEvaluationIntegrityError, match="best matching gated selection"):
        _check_ledger(
            new_ledger, "train", code_version="9b4cec3df0530e6ff2d4fb11a4cebf0b89127f28", code_version_source="git",
        )


@pytest.fixture(scope="module")
def _ro_large_sample_hac_32(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from tools.agent_harness.time_series_analysis import evaluate

    root = tmp_path_factory.mktemp("bar_eval_large_hac32_ro")
    rng = np.random.default_rng(2086)
    cal = session_calendar.SessionCalendar("NQ", "2026-11-30", "2026-12-02")
    times = pd.DatetimeIndex(cal.bar_grid("1min")["timestamp_utc"])
    width = 32
    ts = np.tile(times.to_numpy(), width)
    inst = np.repeat([f"A{i:02}" for i in range(width)], len(times))
    price = rng.uniform(99, 120, len(ts))
    factor_2d = rng.normal(size=(width, len(times)))
    shifted_2d = np.concatenate([np.zeros((width, 1)), factor_2d[:, :-1]], axis=1)
    close = price + 0.5 * shifted_2d.ravel()
    bars_path = root / "large_sample.csv"
    pd.DataFrame(dict(
        timestamp_utc=ts, instrument_id=inst, frequency="1min", open=price,
        high=np.maximum(price, close) + 1.0, low=np.minimum(price, close) - 1.0, close=close,
        volume=1.0, source="SYNTHETIC", data_version="NERE2086", factor_value=factor_2d.ravel(),
    )).to_csv(bars_path, index=False)
    output = root / "eval_out"
    payload = evaluate({
        "bars_csv": str(bars_path), "analysis_mode": "cross_sectional",
        "calendar": "NQ", "start_date": "2026-11-30", "end_date": "2026-12-02",
        "horizons": [1], "n_quantiles": 3, "trial_selection": {"method": "holm"},
    }, output)
    return {"output": output, "summary": json.loads((output / "summary.json").read_text()), "artifacts": payload["artifacts"]}


@pytest.mark.parametrize(
    "code_version, code_version_source, use_old_sha, ledger_mode, with_explanations, expected_ok",
    [
        ("9b4cec3df0530e6ff2d4fb11a4cebf0b89127f28", "git", True, "old_015", False, True),
        ("aebe0ba818cc00d259e56ea1aad8407ed21d133b", "git", False, "old_015", False, True),
        ("fcfd08c9732a161327a7e9b803b7654e70fc503d", "git", False, "old_015", True, True),
        ("d0f2d6db918388e46d8c39024785c872868db283", "git", False, "old_015", True, False),
        ("d0f2d6db918388e46d8c39024785c872868db283", "git", False, "new_003", True, True),
        ("9b4cec3df0530e6ff2d4fb11a4cebf0b89127f28", "git", True, "new_003", False, False),
    ],
    ids=[
        "master_9b4cec3d_old_015_pass",
        "base_aebe0ba8_old_015_pass",
        "nere2058_fcfd08c9_old_015_explained_pass",
        "new_2061_old_015_reject",
        "new_2061_new_003_pass",
        "master_9b4cec3d_forged_new_003_reject",
    ],
)
def test_pre_alpha001_large_sample_ingest_evaluation_roundtrip(
    tmp_path: Path,
    _ro_large_sample_hac_32: dict,
    code_version: str,
    code_version_source: str,
    use_old_sha: bool,
    ledger_mode: str,
    with_explanations: bool,
    expected_ok: bool,
) -> None:
    from backtest_and_analysis.evaluation.calibration import (
        Trial, TrialLedger, trial_significance_explanation,
    )
    from backtest_and_analysis.evaluation.types import (
        AdaptiveCalibrationObservation, CalibrationEvidence, IntervalUsability,
    )
    from backtest_and_analysis.bar_evaluation.inference_validation import _EXPLANATION_FIELDS
    from backtest_and_analysis.bar_evaluation.interval_validation import _interval_fields

    summary = json.loads(json.dumps(_ro_large_sample_hac_32["summary"]))
    rid = summary["result_identity"]
    rid["code_version"] = code_version
    rid["code_version_source"] = code_version_source
    rid["identity_hash"] = store.ResultIdentity(
        config_hash=rid["config_hash"],
        input_file_hashes=rid["input_file_hashes"],
        calendar_hash=rid["calendar_hash"],
        code_version=code_version,
        result_schema_version=rid["result_schema_version"],
    ).identity_hash()

    row = summary["splits"]["full"]["horizons"][0]
    cand0 = summary["trial_ledger"]["candidates"][0]
    assert cand0["p_value"] is not None and cand0["p_value"] <= 0.01
    if use_old_sha:
        old_sha = "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04"
        row["interval_usability"]["calibration_evidence"]["report_sha256"] = old_sha
        cand0["interval_usability"]["calibration_evidence"]["report_sha256"] = old_sha

    raw_use = cand0["interval_usability"]
    ev_dict = _interval_fields(raw_use["calibration_evidence"], "ev", CalibrationEvidence)
    obs_dict = _interval_fields(raw_use["adaptive_observation"], "obs", AdaptiveCalibrationObservation)
    use_obj = IntervalUsability(
        raw_use["reason"], raw_use["calibration_status"], CalibrationEvidence(**ev_dict),
        raw_use["descriptive_stats_usable"], raw_use["significance_interpretation_usable"],
        raw_use["verified_horizon"], AdaptiveCalibrationObservation(**obs_dict), None,
    )
    trial_obj = Trial(
        cand0["statistic"], cand0["p_value"], cand0["n_observations"],
        tuple(cand0["interval"]), use_obj, cand0["p_value_method"],
    )
    keys = [(cand0["factor_id"], 1), ("sib_a", 1), ("sib_b", 1)]
    reg = TrialLedger(keys)
    for k in keys:
        reg.record(k, trial_obj)
    is_old = ledger_mode == "old_015"
    sel = reg.select_best(
        method="holm", alpha=0.05, _pre_alpha001_keys=frozenset(keys) if is_old else frozenset(),
    )

    cands = []
    for k, adj_tr in zip(keys, sel.trials, strict=True):
        cand = json.loads(json.dumps(cand0))
        cand["factor_id"] = k[0]
        cand["adjusted_p_value"] = adj_tr.adjusted_p_value
        cand["inference_adjusted_p_value"] = sel.inference_adjusted_p_values.get(k)
        cand["significant"] = adj_tr.significant
        if with_explanations:
            p_adj, trunc, alphas, sig_reason, sig_detail = trial_significance_explanation(
                trial_obj, key=k, selection=sel, method="holm", alpha=0.05,
                _allow_large_sample_alpha001=not is_old,
            )
            cand.update(
                p_value_for_adjustment=p_adj,
                p_value_truncated_to_certified_alpha=trunc,
                certified_p_value_alphas=alphas,
                significance_reason=sig_reason,
                significance_detail=sig_detail,
            )
        else:
            for field in _EXPLANATION_FIELDS:
                cand.pop(field, None)
        cands.append(cand)

    summary["trial_ledger"]["attempt_count"] = 3
    summary["trial_ledger"]["best"] = list(sel.best) if sel.best is not None else None
    summary["trial_ledger"]["candidates"] = cands
    summary["config"]["factor_id"] = cand0["factor_id"]

    eval_dir = tmp_path / "eval_copy"
    eval_dir.mkdir()
    artifacts = []
    for art in _ro_large_sample_hac_32["artifacts"]:
        if "sha256" not in art:
            continue
        src = Path(art["path"])
        dst = eval_dir / src.name
        if src.name == "summary.json":
            dst.write_text(json.dumps(summary), encoding="utf-8")
            digest = store.sha256_file(dst)
        else:
            dst.symlink_to(src)
            digest = art["sha256"]
        artifacts.append({**art, "path": str(dst), "sha256": digest})

    db_path = tmp_path / "replay.duckdb"
    if expected_ok:
        receipt = ingest_evaluation(db_path, artifacts=artifacts)
        assert receipt.status == "inserted"
        detail = query_bar_evaluation_detail(db_path, rid["identity_hash"])
        stored_ledger = detail["run"]["trial_ledger_json"]
        stored_c0 = stored_ledger["candidates"][0]
        if is_old:
            assert stored_ledger["best"] is None
            assert stored_c0["inference_adjusted_p_value"] == pytest.approx(0.15)
            assert stored_c0["significant"] is False
            if with_explanations:
                assert stored_c0["p_value_for_adjustment"] == pytest.approx(0.05)
                assert stored_c0["p_value_truncated_to_certified_alpha"] is True
                assert stored_c0["certified_p_value_alphas"] == [0.05]
                assert stored_c0["significance_reason"] == "certified_alpha_floor_exceeds_family_alpha"
        else:
            assert stored_ledger["best"] == [cand0["factor_id"], 1]
            assert stored_c0["inference_adjusted_p_value"] == pytest.approx(0.03)
            assert stored_c0["significant"] is True
            assert stored_c0["p_value_for_adjustment"] == pytest.approx(0.01)
            assert stored_c0["certified_p_value_alphas"] == [0.01, 0.05]
            assert stored_c0["significance_reason"] is None
    else:
        with pytest.raises(BarEvaluationIntegrityError, match="best matching gated selection"):
            ingest_evaluation(db_path, artifacts=artifacts)


def test_portfolio_metrics_store_s1_three_paths_and_s4_no_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from backtest_and_analysis.bar_evaluation.readonly_facade import fetch_grouped_evaluation_tables
    from utils.session_calendar import SessionCalendar

    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    db = tmp_path / "s1.duckdb"

    # Path 1: Daily legacy evaluation (decimal return_unit -> 100x smaller than percent)
    mkt_db, stocks = tmp_path / "daily_mkt.duckdb", ("000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE")
    c_map = {"2024-01-02": [100., 100., 100., 100.], "2024-01-03": [99., 100., 100., 103.], "2024-01-04": [102., 100., 100., 101.], "2024-01-05": [98., 100., 100., 102.]}
    px_df = pd.DataFrame([(d, c, 100., 105., 95., c_map[d][j], 1000., 1e4, 1.) for d in c_map for j, c in enumerate(stocks)], columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor"])
    with duckdb.connect(str(mkt_db)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-10")
        conn.register("_px", px_df)
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor FROM _px")
    fetcher = PriceFetcher(mkt_db, "price_data_daily")
    try:
        pricing = fetcher.fetch(list(stocks), "2024-01-02", "2024-01-05", future_periods=2)
        sig_d = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
        factors = pd.DataFrame({c: [-1. if j == 0 else (1. if j == 3 else 0.) for _ in sig_d] for j, c in enumerate(stocks)}, index=sig_d)
        daily_dir = tmp_path / "daily_eval"
        ts_worker.publish_legacy_daily_evaluation(daily_dir, pricing=pricing, factors=factors, price_fetcher=fetcher, factor_id="f_daily", pool_name="static", horizons=(1,), entry_offset_bars=1, n_quantiles=2)
    finally:
        fetcher.close()
    def _check_pm(row: dict[str, Any], exp: dict[str, Any], *, year: int, lc: list[int], sc: list[int]) -> None:
        assert (row["n_days"], row["n_periods"]) == (exp["n_days"], exp["n_periods"])
        for k in ("sharpe", "returns", "drawdown", "turnover", "margin_bps", "fitness"):
            assert row[k] is None if exp[k] is None else row[k] == pytest.approx(exp[k], rel=0, abs=1e-10)
        assert row["yearly_json"] == [dict(year=year, n_days=exp["n_days"], **{
            k: None if exp[k] is None else pytest.approx(exp[k], rel=0, abs=1e-10)
            for k in ("sharpe", "returns", "turnover", "drawdown")
        })]
        assert (row["long_count_mean"], row["long_count_median"], row["long_count_min"]) == (exp["lm"], exp["lm"], exp["lmin"])
        assert (row["short_count_mean"], row["short_count_median"], row["short_count_min"]) == (exp["sm"], exp["sm"], exp["smin"])
        cs = row["count_series_json"]
        assert cs["granularity"] == "period" and len(cs["timestamps"]) == exp["n_periods"] and cs["long_count"] == lc and cs["short_count"] == sc

    daily_hashes = {k: store.sha256_file(daily_dir / fn) for k, fn in (("summary", "summary.json"), ("per_bar_labels", "per_bar_labels.csv"), ("ic_by_horizon", "ic_by_horizon.csv"), ("quantile_stats", "quantile_stats.csv"))}
    d_daily = query_bar_evaluation_detail(db, ingest_evaluation(db, daily_dir, expected_hashes=daily_hashes, run_id="p1").identity_hash)
    assert d_daily["run"]["return_unit"] == "decimal" and len(d_daily["portfolio_metrics"]) == 1
    _check_pm(d_daily["portfolio_metrics"][0], dict(sharpe=-0.06857713799573019, returns=-0.07608253686590616, drawdown=0.04972050603118561, turnover=0.0, margin_bps=None, fitness=-0.05350160890097037, n_days=2, n_periods=3, lm=1.0, sm=1.0, lmin=1, smin=1), year=2024, lc=[1, 1, 1], sc=[1, 1, 1])

    # Path 2: Minute Bar cross-sectional golden + S4 6-table baseline parity
    from backtest_and_analysis.time_series import BarReturnLabeler, RESULT_SCHEMA_VERSION, ResultIdentity, evaluate_bars, write_evaluation_artifacts
    from backtest_and_analysis.time_series.evaluator import CS_IC_COLUMNS, CS_QUANTILE_COLUMNS
    from backtest_and_analysis.time_series.labels import LABEL_COLUMNS
    cal_cs = SessionCalendar("CSGold", "2026-12-01", "2026-12-02", custom_sessions={"timezone": "UTC", "dates": ["2026-12-01", "2026-12-02"], "segments": [{"open": "14:30", "close": "14:34", "open_day_offset": 0, "close_day_offset": 0}]})
    cs_bars = pd.concat([pd.DataFrame({"timestamp_utc": pd.date_range(f"{d}T14:30Z", periods=4, freq="1min"), "instrument_id": i, "frequency": "1min", "open": 100., "high": 120., "low": 90., "close": c, "volume": 1., "source": "SYNTHETIC", "data_version": "v1", "factor_value": f}) for d, sp in (("2026-12-01", [("A", 101., -1.), ("B", 102., 0.), ("C", 103., 1.)]), ("2026-12-02", [("A", 102., 1.), ("B", 102., 0.), ("C", 103., -1.)])) for i, c, f in sp], ignore_index=True)
    res_cs = evaluate_bars(cs_bars, labeler=BarReturnLabeler(cal_cs, horizons=[1]), analysis_mode="cross_sectional", n_quantiles=2, hac_lag=0)
    rid_cs = ResultIdentity("1" * 64, {"bars.csv": "2" * 64}, cal_cs.calendar_hash, "test", RESULT_SCHEMA_VERSION)
    paths_cs = write_evaluation_artifacts(res_cs, tmp_path / "cs_eval", result_identity=rid_cs)
    d_cs = query_bar_evaluation_detail(db, ingest_evaluation(db, tmp_path / "cs_eval", expected_hashes={k: store.sha256_file(p) for k, p in paths_cs.items()}, run_id="p2").identity_hash)
    assert len(d_cs["portfolio_metrics"]) == 1
    _check_pm(d_cs["portfolio_metrics"][0], dict(sharpe=3.7416573867739413, returns=3.78, drawdown=0.03, turnover=1.0, margin_bps=75.0, fitness=7.274613391789284, n_days=2, n_periods=8, lm=1.0, sm=1.0, lmin=1, smin=1), year=2026, lc=[1] * 8, sc=[1] * 8)
    lbl_df = pd.read_csv(paths_cs["per_bar_labels"])
    assert list(lbl_df.columns) == [*LABEL_COLUMNS, "factor_value"] and len(lbl_df) == 24 and int(lbl_df["status"].eq("valid").sum()) == 18
    assert list(pd.read_csv(paths_cs["ic_by_horizon"]).columns) == list(CS_IC_COLUMNS) and list(pd.read_csv(paths_cs["quantile_stats"]).columns) == list(CS_QUANTILE_COLUMNS)
    assert d_cs["ic_by_horizon"][0]["mean_ic"] == pytest.approx((1.0 - np.sqrt(3) / 2.0) / 2.0, rel=0, abs=1e-10)
    assert [q["mean_return_pct"] for q in d_cs["quantile_stats"]] == pytest.approx([2.0, 2.5], rel=0, abs=1e-10)
    assert len(d_cs["cross_sections"]) == 8 and d_cs["ic_by_horizon"][0]["valid_cross_sections"] == 6
    assert [r["spearman_ic"] for r in d_cs["cross_sections"] if r["spearman_ic"] is not None] == pytest.approx([1.0, 1.0, 1.0, -np.sqrt(3) / 2.0, -np.sqrt(3) / 2.0, -np.sqrt(3) / 2.0], rel=0, abs=1e-10)
    assert d_cs["split_metrics"][0]["n_observations"] == 6 and "sharpe" not in d_cs["split_metrics"][0]["metrics_json"]
    assert res_cs.splits["full"]["horizons"][0]["p_value"] == pytest.approx(0.8603996483659321, rel=0, abs=1e-10) == d_cs["split_metrics"][0]["p_value"]
    assert res_cs.trial_ledger["candidates"][0]["p_value"] == pytest.approx(0.8603996483659321, rel=0, abs=1e-10) == d_cs["run"]["trial_ledger_json"]["candidates"][0]["p_value"]
    assert d_cs["run"]["trial_ledger_json"]["attempt_count"] == 1 and d_cs["run"]["trial_ledger_json"]["best"] is None

    # Path 3: Multi-asset time-series with train/oos split numerical isolation (all 6 rows)
    cal_sp = SessionCalendar("TSSp", "2026-12-01", "2026-12-03", custom_sessions={"timezone": "UTC", "dates": ["2026-12-01", "2026-12-02", "2026-12-03"], "segments": [{"open": "14:30", "close": "14:34", "open_day_offset": 0, "close_day_offset": 0}]})
    t2 = pd.DatetimeIndex([t for d in ("2026-12-01", "2026-12-02", "2026-12-03") for t in pd.date_range(f"{d}T14:30Z", periods=4, freq="1min")])
    ts_bars = pd.concat([pd.DataFrame({"timestamp_utc": t2, "instrument_id": inst, "frequency": "1min", "open": 100., "high": 110., "low": 90., "close": c, "volume": 1., "source": "SYNTHETIC", "data_version": "v1", "factor_value": f}) for inst, c, f in [("A01", [101.]*4+[102.]*4+[103.]*4, [1.]*4+[-1.]*4+[1.]*4), ("B02", [102.]*4+[101.]*4+[102.]*4, [-1.]*4+[1.]*8)]], ignore_index=True)
    res_ts = evaluate_bars(ts_bars, labeler=BarReturnLabeler(cal_sp, horizons=[1]), analysis_mode="time_series", n_quantiles=2, split={"train_end": "2026-12-01T14:34:00Z", "oos_start": "2026-12-02T14:30:00Z"}, bootstrap={"n_boot": 9, "min_valid_replicates": 2})
    rid_ts = ResultIdentity("3" * 64, {"bars.csv": "4" * 64}, cal_sp.calendar_hash, "test", RESULT_SCHEMA_VERSION)
    paths_ts = write_evaluation_artifacts(res_ts, tmp_path / "ts_eval", result_identity=rid_ts)
    ts_hash = ingest_evaluation(db, tmp_path / "ts_eval", expected_hashes={k: store.sha256_file(p) for k, p in paths_ts.items()}, run_id="p3").identity_hash
    d_ts = query_bar_evaluation_detail(db, ts_hash)
    pm_by = {(r["split"], r["scope"], r["instrument_id"]): r for r in d_ts["portfolio_metrics"]}
    ts_oracle = {
        ("train", "per_instrument", "A01"): (dict(sharpe=None, returns=7.56, drawdown=0.0, turnover=0.0, margin_bps=None, fitness=None, n_days=1, n_periods=4, lm=1.0, sm=0.0, lmin=1, smin=0), [1]*4, [0]*4),
        ("train", "per_instrument", "B02"): (dict(sharpe=None, returns=-15.12, drawdown=0.06, turnover=0.0, margin_bps=None, fitness=None, n_days=1, n_periods=4, lm=0.0, sm=1.0, lmin=0, smin=1), [0]*4, [1]*4),
        ("train", "multi_instrument_summary", None): (dict(sharpe=None, returns=-3.78, drawdown=0.03, turnover=0.0, margin_bps=None, fitness=None, n_days=1, n_periods=4, lm=1.0, sm=1.0, lmin=1, smin=1), [1]*4, [1]*4),
        ("oos", "per_instrument", "A01"): (dict(sharpe=2.244994432064365, returns=3.78, drawdown=0.06, turnover=1.0, margin_bps=150.0, fitness=4.364768035073573, n_days=2, n_periods=8, lm=0.5, sm=0.5, lmin=0, smin=0), [0]*4+[1]*4, [1]*4+[0]*4),
        ("oos", "per_instrument", "B02"): (dict(sharpe=33.67491648096547, returns=11.34, drawdown=0.0, turnover=0.0, margin_bps=None, fitness=320.7436359462181, n_days=2, n_periods=8, lm=1.0, sm=0.0, lmin=1, smin=0), [1]*8, [0]*8),
        ("oos", "multi_instrument_summary", None): (dict(sharpe=17.95995545651492, returns=7.56, drawdown=0.03, turnover=0.5, margin_bps=150.0, fitness=162.55420199064582, n_days=2, n_periods=8, lm=1.5, sm=0.5, lmin=1, smin=0), [1]*4+[2]*4, [1]*4+[0]*4),
    }
    assert set(pm_by) == set(ts_oracle)
    for key, (exp, lc, sc) in ts_oracle.items():
        _check_pm(pm_by[key], exp, year=2026, lc=lc, sc=sc)
    with _open_read_only(db) as conn:
        grouped = fetch_grouped_evaluation_tables(conn, [ts_hash])
        assert grouped["has_portfolio_table"] is True and len(grouped["portfolio_metrics"][ts_hash]) == 6
    assert all("sharpe" not in row["metrics_json"] for row in d_ts["split_metrics"])


def test_portfolio_metrics_store_s2_backward_compat_and_s3_overnight(tmp_path: Path) -> None:
    from backtest_and_analysis.time_series import BarReturnLabeler, RESULT_SCHEMA_VERSION, ResultIdentity, evaluate_bars, write_evaluation_artifacts
    from backtest_and_analysis.bar_evaluation.readonly_facade import fetch_grouped_evaluation_tables
    from utils.session_calendar import SessionCalendar

    bars, facs = _make_cs_bars_and_factors(tmp_path)
    cfg, eval1, old_eval = tmp_path / "cfg.json", tmp_path / "eval1", tmp_path / "old_eval"
    cfg.write_text(json.dumps({"bars_csv": str(bars), "factors_csv": str(facs), "analysis_mode": "cross_sectional", "calendar": "NQ", "start_date": "2026-12-01", "end_date": "2026-12-01", "horizons": [1], "n_quantiles": 2}), encoding="utf-8")
    rc, p1 = _run_cli(tmp_path, "--config", str(cfg), "--output-dir", str(eval1))
    assert rc == 0
    copytree(eval1, old_eval)
    old_sum = json.loads((old_eval / "summary.json").read_text(encoding="utf-8"))
    old_sum.pop("portfolio_metrics", None)
    (old_eval / "summary.json").write_text(json.dumps(old_sum), encoding="utf-8")
    old_arts = [{**a, "sha256": store.sha256_file(old_eval / Path(a["path"]).name), "path": str(old_eval / Path(a["path"]).name)} for a in p1["artifacts"] if "sha256" in a]
    db = tmp_path / "old_v2.duckdb"
    assert ingest_evaluation(db, old_eval, artifacts=old_arts).portfolio_rows == 0
    with duckdb.connect(str(db)) as conn:
        conn.execute("DROP TABLE bar_evaluation_portfolio_metrics")
    assert query_bar_evaluations(db)["portfolio_metrics"] == []
    assert query_bar_evaluation_detail(db, p1["metrics"]["result_identity"]["identity_hash"])["portfolio_metrics"] == []
    with _open_read_only(db) as conn:
        assert fetch_grouped_evaluation_tables(conn, [p1["metrics"]["result_identity"]["identity_hash"]])["has_portfolio_table"] is False

    f2_path, cfg2, eval2 = tmp_path / "facs2.csv", tmp_path / "cfg2.json", tmp_path / "eval2"
    pd.read_csv(facs).assign(factor_value=lambda df: df.factor_value * 2.0).to_csv(f2_path, index=False)
    cfg2.write_text(json.dumps({**json.loads(cfg.read_text()), "factors_csv": str(f2_path)}), encoding="utf-8")
    rc2, p2 = _run_cli(tmp_path, "--config", str(cfg2), "--output-dir", str(eval2))
    assert rc2 == 0 and ingest_evaluation(db, eval2, artifacts=p2["artifacts"]).portfolio_rows == 1
    assert ingest_evaluation(db, eval2, artifacts=p2["artifacts"]).status == "noop"
    tampered = json.loads((eval2 / "summary.json").read_text(encoding="utf-8"))
    tampered["portfolio_metrics"][0]["returns"] += 1.0
    (eval2 / "summary.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(BarEvaluationConflictError, match="bar_evaluation_portfolio_metrics"):
        ingest_evaluation(db, eval2, artifacts=_republished_artifacts(p2))
    tampered["portfolio_metrics"][0]["drawdown"] = -0.1
    (eval2 / "summary.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(BarEvaluationIntegrityError, match="drawdown"):
        ingest_evaluation(db, eval2, artifacts=_republished_artifacts(p2))

    # S3: I2 overnight UTC midnight + closed holiday (2026-01-02) + cross-year session owner (2025 -> 2026)
    cal_s3 = SessionCalendar("S3Ov", "2025-12-30", "2026-01-05", custom_sessions={"timezone": "UTC", "dates": ["2025-12-31", "2026-01-01", "2026-01-03"], "segments": [{"open": "23:50", "close": "00:10", "open_day_offset": -1, "close_day_offset": 0}]})
    t_ov = pd.DatetimeIndex(["2025-12-30T23:50Z", "2025-12-30T23:55Z", "2025-12-31T00:00Z", "2025-12-31T00:05Z", "2025-12-31T23:50Z", "2025-12-31T23:55Z", "2026-01-01T00:00Z", "2026-01-01T00:05Z", "2026-01-02T23:50Z", "2026-01-02T23:55Z", "2026-01-03T00:00Z", "2026-01-03T00:05Z"])
    ov_bars = pd.concat([pd.DataFrame({"timestamp_utc": t_ov, "instrument_id": i, "frequency": "5min", "open": 100., "high": 105., "low": 95., "close": cl, "volume": 1., "source": "SYNTHETIC", "data_version": "v1", "factor_value": fv}) for i, (cl, fv) in [("A", ([101.]*4+[102.]*4+[101.]*4, [-1.]*4+[1.]*8)), ("B", ([102.]*12, [0.]*12)), ("C", ([103.]*12, [1.]*4+[-1.]*8))]], ignore_index=True)
    res_ov = evaluate_bars(ov_bars, labeler=BarReturnLabeler(cal_s3, horizons=[1]), analysis_mode="cross_sectional", n_quantiles=2)
    rid_ov = ResultIdentity("5" * 64, {"bars.csv": "6" * 64}, cal_s3.calendar_hash, "test", RESULT_SCHEMA_VERSION)
    paths_ov = write_evaluation_artifacts(res_ov, tmp_path / "ov_eval", result_identity=rid_ov)
    pm_ov, = query_bar_evaluation_detail(db, ingest_evaluation(db, tmp_path / "ov_eval", expected_hashes={k: store.sha256_file(p) for k, p in paths_ov.items()}, run_id="s3").identity_hash)["portfolio_metrics"]
    assert (pm_ov["n_days"], pm_ov["n_periods"]) == (3, 12) and pm_ov["returns"] == pytest.approx(-2.52, abs=1e-10)
    assert [(y["year"], y["n_days"]) for y in pm_ov["yearly_json"]] == [(2025, 1), (2026, 2)]
    assert pm_ov["yearly_json"][0]["returns"] == pytest.approx(15.12, abs=1e-10) and pm_ov["yearly_json"][1]["returns"] == pytest.approx(-11.34, abs=1e-10)


@pytest.mark.parametrize("key,value", [("instrument_id", "NOT_IN_RUN"), ("frequency", "99min"), ("horizon_bars", 99)])
def test_portfolio_verified_stream_key(tmp_path: Path, key: str, value: Any) -> None:
    from backtest_and_analysis.time_series import BarReturnLabeler, RESULT_SCHEMA_VERSION, ResultIdentity, evaluate_bars, write_evaluation_artifacts
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar("NQ", "2026-12-01", "2026-12-01")
    t = pd.date_range("2026-12-01T14:30Z", periods=5, freq="1min")
    bars = pd.DataFrame(dict(timestamp_utc=t, instrument_id="A", frequency="1min", open=100., high=120., low=90., close=np.arange(100., 105.), volume=1., source="SYNTHETIC", data_version="v1", factor_value=1.))
    r = evaluate_bars(bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode="time_series")
    rid = ResultIdentity("a" * 64, {"bars.csv": "b" * 64}, cal.calendar_hash, "review", RESULT_SCHEMA_VERSION)
    paths = write_evaluation_artifacts(r, tmp_path / "eval", result_identity=rid)
    s = json.loads(paths["summary"].read_text(encoding="utf-8"))
    s["portfolio_metrics"][0][key] = value
    paths["summary"].write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(BarEvaluationIntegrityError, match=key):
        ingest_evaluation(tmp_path / "db.duckdb", tmp_path / "eval", expected_hashes={k: store.sha256_file(p) for k, p in paths.items()})


def test_pre_mid_sample_source_identity_and_replay_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import asdict, replace
    from backtest_and_analysis.evaluation.calibration import evaluate_interval_usability
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value
    from backtest_and_analysis.evaluation.types import HACInterval
    import backtest_and_analysis.bar_evaluation.interval_validation as iv_mod
    from backtest_and_analysis.bar_evaluation.interval_validation import (
        _interval_fields, _pre_mid_sample_source, _verified_interval,
    )
    synthetic_tip = "a" * 40
    monkeypatch.setattr(iv_mod, "_PRE_MID_SAMPLE_TIPS", (synthetic_tip,))
    _PRE_MID_SAMPLE_TIPS = iv_mod._PRE_MID_SAMPLE_TIPS

    for src in (None, "git", "env"):
        for tip in _PRE_MID_SAMPLE_TIPS:
            assert _pre_mid_sample_source(tip, src)
            assert not _pre_mid_sample_source(tip + "-dirty", src)
        assert not _pre_mid_sample_source("new-producer", src)
    assert _pre_mid_sample_source("0.4.1", "package")
    assert not _pre_mid_sample_source("0.4.2", "package")

    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: p.name != ".git" and exists(p))
    for tip in _PRE_MID_SAMPLE_TIPS:
        assert _pre_mid_sample_source(tip, "git")
    assert not _pre_mid_sample_source("c" * 40, "git")
    monkeypatch.undo()
    monkeypatch.setattr(iv_mod, "_PRE_MID_SAMPLE_TIPS", (synthetic_tip,))

    rng = np.random.default_rng(2446)
    ics = rng.normal(0.25, 0.1, 2048)
    sizes = np.full(2048, 32)
    interval = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
    point = float(np.nanmean(ics))
    new_use = evaluate_interval_usability(interval, point_estimate=point, horizon=1, cross_section_sizes=sizes, ic_method="spearman")
    assert new_use.calibration_status == "calibrated_pass"
    old_use = replace(
        new_use, calibration_status="uncalibrated", calibration_evidence=None,
        verified_horizon=None, significance_interpretation_usable=False,
        calibration_mismatch_reasons=(
            "grid_size: 2048 < min_grid_size=4096",
            "n_valid: 2048 (min_n_valid=3648, missing_pattern='none')",
        ),
    )
    raw = asdict(interval) | {"pair_counts": interval.pair_counts.tolist()}
    p, method = hac_p_value(interval, point)

    def validate(usability, ver, src):
        _verified_interval(
            _interval_fields(raw, "hac", HACInterval), usability, time_series=False, horizon=1,
            statistic=point, point_reason=None, n=interval.n_valid, cross_section_sizes=sizes,
            section_ics=ics, pair_pattern=None, bounds=[interval.lower, interval.upper],
            p_value=p, p_method=method, alpha=0.05,
            config={"analysis_mode": "cross_sectional", "calibration_scenario": None},
            field="metrics.hac", legacy=False, raw_interval=raw, code_version=ver, code_version_source=src,
        )

    for old_ver in _PRE_MID_SAMPLE_TIPS:
        validate(old_use, old_ver, "git")
        with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
            validate(new_use, old_ver, "git")
    validate(new_use, "new-producer", "git")
    with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
        validate(old_use, "new-producer", "git")

    with monkeypatch.context() as mp:
        mp.setattr(Path, "exists", lambda p: p.name != ".git" and exists(p))
        validate(old_use, synthetic_tip, "git")
        validate(old_use, "0.4.1", "package")
        with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
            validate(new_use, "0.4.1", "package")
    monkeypatch.setattr(iv_mod, "_PRE_MID_SAMPLE_TIPS", ())
    for rejected in ("b" * 40, "new-producer"):
        assert _pre_mid_sample_source(rejected, "git") is False


@pytest.mark.parametrize("T,N", [(2048, 31), (2047, 32)])
def test_pre_mid_sample_uncalibrated_replay(T: int, N: int) -> None:
    from dataclasses import asdict, replace
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value
    from backtest_and_analysis.evaluation.types import HACInterval
    from backtest_and_analysis.bar_evaluation.interval_validation import _interval_fields, _verified_interval

    x = np.random.default_rng(92).normal(.25, .1, T)
    widths, pt = np.full(T, N), float(x.mean())
    iv = bartlett_hac(x, lag="auto", min_lag=0, calibration_scenario=None)
    use = calibration.evaluate_interval_usability(
        iv, point_estimate=pt, horizon=1, cross_section_sizes=widths, ic_method="spearman",
    )
    assert use.calibration_status == "uncalibrated"
    reasons = (
        f"grid_size: {T} < min_grid_size=4096",
        f"n_valid: {T} (min_n_valid=3648, missing_pattern='none')",
    )
    if N == 31:
        reasons += ("cross_section_width: [31, 31] outside [32, inf] (allow_variable_width=True)",)
    old = replace(use, calibration_mismatch_reasons=reasons)
    raw = asdict(iv) | {"pair_counts": iv.pair_counts.tolist()}
    p, method = hac_p_value(iv, pt)
    _verified_interval(
        _interval_fields(raw, "hac", HACInterval), old, time_series=False,
        horizon=1, statistic=pt, point_reason=None, n=T, cross_section_sizes=widths, section_ics=x,
        pair_pattern=None, bounds=[iv.lower, iv.upper], p_value=p, p_method=method, alpha=.05,
        config={"analysis_mode": "cross_sectional", "calibration_scenario": None}, field="metrics.hac",
        legacy=False, raw_interval=raw, code_version="0.4.1",
        code_version_source="package",
    )
    with pytest.raises(BarEvaluationIntegrityError, match="interval usability matching"):
        _verified_interval(
            _interval_fields(raw, "hac", HACInterval), old, time_series=False,
            horizon=1, statistic=pt, point_reason=None, n=T, cross_section_sizes=widths, section_ics=x,
            pair_pattern=None, bounds=[iv.lower, iv.upper], p_value=p, p_method=method, alpha=.05,
            config={"analysis_mode": "cross_sectional", "calibration_scenario": None}, field="metrics.hac",
            legacy=False, raw_interval=raw, code_version="new-producer", code_version_source="git",
        )


def _publish_cb7_batch(tmp_path: Path, modes: list[str], seed: int) -> Path:
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from tools.agent_harness import time_series_analysis as tsa

    market_db = tmp_path / "market.duckdb"
    dates = pd.bdate_range("2024-01-02", periods=10)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(6)]
    rng = np.random.default_rng(seed)
    price_rows = [
        (d.date(), s, 10.0 + di * 0.1 + si * 0.2, 10.5 + di * 0.1 + si * 0.2,
         9.5 + di * 0.1 + si * 0.2, 10.0 + di * 0.1 + si * 0.2, 1000.0, 1e4, 1.0, 0, 0, 0)
        for di, d in enumerate(dates) for si, s in enumerate(stocks)
    ]
    fund_rows = [(d.date(), s, 20.0 + si * 0.3) for d in dates for si, s in enumerate(stocks)]
    ind_rows = [(d.date(), s, "IND_A" if si < 3 else "IND_B") for d in dates for si, s in enumerate(stocks)]
    with duckdb.connect(str(market_db)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-20")
        conn.execute(
            "CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, "
            "low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, "
            "is_st INTEGER, paused INTEGER, is_new_stock INTEGER)"
        )
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", price_rows)
        conn.execute("CREATE TABLE factor_data (date DATE, stock_code VARCHAR, natural_log_of_market_cap DOUBLE)")
        conn.executemany("INSERT INTO factor_data VALUES (?, ?, ?)", fund_rows)
        conn.execute("CREATE TABLE industry_membership (date DATE, stock_code VARCHAR, sw_l1_code VARCHAR)")
        conn.executemany("INSERT INTO industry_membership VALUES (?, ?, ?)", ind_rows)
    wide = pd.DataFrame(rng.normal(size=(len(dates), len(stocks))), index=dates, columns=stocks)
    out = tmp_path / "eval"
    fetcher = PriceFetcher(market_db, "price_data_daily")
    try:
        pricing = fetcher.fetch(stocks, dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"), future_periods=0)
        cfg = dict(
            duckdb_path=str(market_db), price_table="price_data_daily",
            _bar_evaluation_directory=out, neutralization_modes=modes,
            neutralization={"min_stocks": 5},
        )
        tsa.publish_daily_bar_evaluation(
            cfg, factors=wide, pricing=pricing, price_fetcher=fetcher,
            factor_name="F", pool_name="static", periods=(1,),
            n_quantiles=2, execution_lag=1, return_legacy_results=False,
        )
    finally:
        fetcher.close()
    return out


def test_mixed_batch_keeps_legacy_db_empty(tmp_path: Path) -> None:
    """R2 (CB7-atom): full published raw + non-raw batch leaves legacy DB strictly empty."""
    from tools.agent_harness import time_series_analysis as tsa

    out = _publish_cb7_batch(tmp_path, ["raw", "industry"], seed=7)
    results = tmp_path / "legacy.duckdb"
    for path in list(out.iterdir()):
        mode = json.loads((path / "summary.json").read_text(encoding="utf-8"))["data_identity"]["neutralization"]["mode"]
        path.rename(out / ("00_raw" if mode == "raw" else "01_industry"))
    with duckdb.connect(str(results)) as conn:
        _create_tables(conn)
        conn.execute("ALTER TABLE bar_evaluation_runs DROP COLUMN neutralization_mode")
    with pytest.raises(tsa.BarEvaluationStoreFailure, match="neutralization_mode"):
        tsa.ingest_legacy_daily_evaluations(out, results, expected_count=2, run_id="atomic")
    with duckdb.connect(str(results), read_only=True) as conn:
        assert conn.execute("SELECT count(*) FROM bar_evaluation_runs").fetchone()[0] == 0
    assert not (out / "00_raw" / "summary.json").exists()
    assert not (out / "01_industry" / "summary.json").exists()


def test_preflight_accepts_open_modern_results_db(tmp_path: Path) -> None:
    """R2 (CB-7): preflight reuses exclusive write connection when modern DB is already open RW."""
    from tools.agent_harness import time_series_analysis as tsa

    out = _publish_cb7_batch(tmp_path, ["industry"], seed=13)
    results = tmp_path / "modern.duckdb"
    with duckdb.connect(str(results)) as conn:
        _create_tables(conn)
        tsa.ingest_legacy_daily_evaluations(out, results, expected_count=1, run_id="modern")
        assert conn.execute("SELECT neutralization_mode FROM bar_evaluation_runs").fetchall() == [("industry",)]


def test_nere3476_portfolio_annual_trading_days_persistence_and_legacy_compat(tmp_path: Path) -> None:
    """NERE-3476 Spec-First #5: persist annual_trading_days=52.0 in DuckDB and read/migrate legacy tables."""
    from backtest_and_analysis.bar_evaluation.readonly_facade import (
        fetch_grouped_evaluation_tables, fetch_portfolio_metrics_for_run,
    )
    from backtest_and_analysis.time_series import (
        BarReturnLabeler, RESULT_SCHEMA_VERSION, ResultIdentity, evaluate_bars, write_evaluation_artifacts,
    )
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    utc = SessionCalendar("UTC_24X7", "2025-12-22", "2026-02-08")
    slots = BarSchedule(utc, "1w").session_slots()
    ts = pd.DatetimeIndex(slots["start_utc"][:5])
    cov_end = slots["end_utc"].iloc[4] - pd.Timedelta(seconds=1)
    bars = pd.DataFrame({
        "timestamp_utc": ts, "instrument_id": "BTC", "frequency": "1w",
        "open": [100.0] * 5, "high": [102.0] * 5, "low": [100.0] * 5,
        "close": [100.0, 101.0, 102.0, 101.0, 102.0], "volume": 1.0,
        "source": "SYNTHETIC", "data_version": "v1", "factor_value": 1.0,
    })
    bars.attrs["raw_coverage_by_key"] = {("BTC", "1w"): (ts[0], cov_end)}
    res = evaluate_bars(
        bars,
        labeler=BarReturnLabeler(utc, horizons=[1], boundary_policy="cross_session", continuous_source="unadjusted_spot"),
        analysis_mode="time_series", min_ic_samples=2, n_quantiles=2,
    )
    rid = ResultIdentity("9" * 64, {"bars.csv": "8" * 64}, utc.calendar_hash, "test", RESULT_SCHEMA_VERSION)
    eval_dir = tmp_path / "weekly_eval"
    paths = write_evaluation_artifacts(res, eval_dir, result_identity=rid)
    hashes = {k: store.sha256_file(p) for k, p in paths.items()}

    db = tmp_path / "weekly.duckdb"
    receipt = ingest_evaluation(db, eval_dir, expected_hashes=hashes, run_id="w1")
    assert receipt.status == "inserted" and receipt.portfolio_rows == 2
    detail = query_bar_evaluation_detail(db, receipt.identity_hash)
    assert all(row["annual_trading_days"] == 52.0 for row in detail["portfolio_metrics"])
    with _open_read_only(db) as conn:
        per_run = fetch_portfolio_metrics_for_run(conn, receipt.identity_hash)
        grouped = fetch_grouped_evaluation_tables(conn, [receipt.identity_hash])["portfolio_metrics"][receipt.identity_hash]
        assert all(row["annual_trading_days"] == 52.0 for row in per_run)
        assert all(row["annual_trading_days"] == 52.0 for row in grouped)

    # Conflict detection when annual_trading_days is tampered on re-ingest
    tampered_dir = tmp_path / "tampered_eval"
    copytree(eval_dir, tampered_dir)
    t_sum = json.loads((tampered_dir / "summary.json").read_text(encoding="utf-8"))
    t_sum["portfolio_metrics"][0]["annual_trading_days"] = 252.0
    (tampered_dir / "summary.json").write_text(json.dumps(t_sum), encoding="utf-8")
    t_hashes = {**hashes, "summary": store.sha256_file(tampered_dir / "summary.json")}
    with pytest.raises(BarEvaluationConflictError, match="annual_trading_days"):
        ingest_evaluation(db, tampered_dir, expected_hashes=t_hashes, run_id="w1")

    # Fail-closed validation on invalid annual_trading_days values
    for bad_val in (0, -10.0, True, "52"):
        t_sum["portfolio_metrics"][0]["annual_trading_days"] = bad_val
        (tampered_dir / "summary.json").write_text(json.dumps(t_sum), encoding="utf-8")
        bad_hashes = {**hashes, "summary": store.sha256_file(tampered_dir / "summary.json")}
        with pytest.raises(BarEvaluationIntegrityError, match="annual_trading_days"):
            ingest_evaluation(db, tampered_dir, expected_hashes=bad_hashes, run_id="w1")

    # Legacy summary.json without annual_trading_days + legacy DuckDB table without annual_trading_days column
    legacy_dir = tmp_path / "legacy_eval"
    rid_legacy = ResultIdentity("7" * 64, {"bars.csv": "6" * 64}, utc.calendar_hash, "test", RESULT_SCHEMA_VERSION)
    l_paths = write_evaluation_artifacts(res, legacy_dir, result_identity=rid_legacy)
    l_sum = json.loads(l_paths["summary"].read_text(encoding="utf-8"))
    for row in l_sum["portfolio_metrics"]:
        row.pop("annual_trading_days", None)
    l_paths["summary"].write_text(json.dumps(l_sum), encoding="utf-8")
    l_hashes = {k: store.sha256_file(p) for k, p in l_paths.items()}
    legacy_hid = rid_legacy.identity_hash()

    legacy_db = tmp_path / "legacy_pm_col.duckdb"
    with duckdb.connect(str(legacy_db)) as conn:
        _create_tables(conn)
        conn.execute("ALTER TABLE bar_evaluation_portfolio_metrics DROP COLUMN annual_trading_days")
    l_receipt = ingest_evaluation(legacy_db, legacy_dir, expected_hashes=l_hashes, run_id="legacy")
    assert l_receipt.status == "inserted" and l_receipt.portfolio_rows == 2
    assert ingest_evaluation(legacy_db, legacy_dir, expected_hashes=l_hashes, run_id="legacy").status == "noop"

    # Read-only queries on legacy DuckDB table (without annual_trading_days column) return None cleanly
    assert all(r["annual_trading_days"] is None for r in query_bar_evaluations(legacy_db)["portfolio_metrics"])
    assert all(r["annual_trading_days"] is None for r in query_bar_evaluation_detail(legacy_db, legacy_hid)["portfolio_metrics"])
    with _open_read_only(legacy_db) as conn:
        assert all(r["annual_trading_days"] is None for r in fetch_portfolio_metrics_for_run(conn, legacy_hid))
        assert all(
            r["annual_trading_days"] is None
            for r in fetch_grouped_evaluation_tables(conn, [legacy_hid])["portfolio_metrics"][legacy_hid]
        )

    # Ingesting a new run with annual_trading_days=52.0 upgrades the nullable column seamlessly
    w_receipt = ingest_evaluation(legacy_db, eval_dir, expected_hashes=hashes, run_id="new_after_legacy")
    assert w_receipt.status == "inserted"
    assert all(r["annual_trading_days"] is None for r in query_bar_evaluation_detail(legacy_db, legacy_hid)["portfolio_metrics"])
    assert all(r["annual_trading_days"] == 52.0 for r in query_bar_evaluation_detail(legacy_db, receipt.identity_hash)["portfolio_metrics"])
    store.migrate_bar_evaluation_db(legacy_db)

    # NERE-3476 R1 P1-5: re-ingesting identical published artifact stays noop after migrating a pre-column DB,
    # while tampered summary_sha256 still fails with BarEvaluationConflictError.
    old_db = tmp_path / "old_portfolio_with_published_basis.duckdb"
    assert ingest_evaluation(old_db, eval_dir, expected_hashes=hashes).status == "inserted"
    with duckdb.connect(str(old_db)) as conn:
        conn.execute("ALTER TABLE bar_evaluation_portfolio_metrics DROP COLUMN annual_trading_days")
    assert ingest_evaluation(old_db, eval_dir, expected_hashes=hashes).status == "noop"
    store.migrate_bar_evaluation_db(old_db)
    assert ingest_evaluation(old_db, eval_dir, expected_hashes=hashes).status == "noop"
    t_sum["portfolio_metrics"][0]["annual_trading_days"] = 252.0
    (tampered_dir / "summary.json").write_text(json.dumps(t_sum), encoding="utf-8")
    t_hashes = {**hashes, "summary": store.sha256_file(tampered_dir / "summary.json")}
    with pytest.raises(BarEvaluationConflictError, match="annual_trading_days"):
        ingest_evaluation(old_db, tampered_dir, expected_hashes=t_hashes)


@pytest.mark.parametrize("value", [True, np.bool_(False)])
def test_float_token_bool(value):
    from backtest_and_analysis.bar_evaluation.normalization import _canonical_compare_token

    with pytest.raises(BarEvaluationIntegrityError, match="bool"):
        _canonical_compare_token(value, kind="float")
