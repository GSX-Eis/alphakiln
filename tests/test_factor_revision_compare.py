from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest
import yaml

from tests.calendar_test_support import seed_calendar
from tests.market_db_samples import declare_market_db
from tools.agent_harness import cli
from tools.agent_harness.handlers.factor_compare import compare_factor_outputs
from tools.agent_harness.run_result import read_execution_result, validate_execution_result_payload
from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_cli(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict]:
    rc = cli.main(["compare-factor-revisions", *args])
    return rc, json.loads(capsys.readouterr().out)


def _write_factor(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path

_DAILY_PIVOT_TPL = (
    "import pandas as pd\nfrom utils.factor_base import FactorBase\nclass SameNamedAlpha(FactorBase):\n"
    "    def _get_raw_data_for_factor(self): return self._fetch_raw_data(['close'], table_name='price_data')\n"
    "    def calculate_factor(self, data):\n        out = data.pivot(index='date', columns='code', values='close')\n        {body}\n        return out\n"
)


@pytest.fixture(scope="module")
def revision_compare_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("rev_compare")
    daily_db = root / "daily_market.duckdb"
    with duckdb.connect(str(daily_db)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-02-29")
        conn.execute("CREATE TABLE price_data_daily AS SELECT date, stock_code, close AS open, close AS high, close AS low, close, 1000.0 AS volume, 1000.0 * close AS money, 1.0 AS factor FROM (SELECT date, stock_code, 10.0 * pow(1.0 + rate, row_number() OVER (PARTITION BY stock_code ORDER BY date)) AS close FROM trading_calendar CROSS JOIN (VALUES ('A', 0.01), ('B', 0.02), ('C', 0.03)) AS assets(stock_code, rate) WHERE is_open)")
        conn.execute("CREATE TABLE factor_data_daily AS SELECT date, stock_code, CASE WHEN stock_code = 'A' THEN 100.0 WHEN stock_code = 'B' AND date >= DATE '2024-02-01' THEN 1000.0 WHEN stock_code = 'B' THEN 150.0 ELSE 500.0 END AS market_cap FROM trading_calendar CROSS JOIN (VALUES ('A'), ('B'), ('C')) AS assets(stock_code) WHERE is_open")

    static_cfg, dynamic_cfg = root / "daily_static.json", root / "daily_dynamic.json"
    static_cfg.write_text(json.dumps({"duckdb_path": str(daily_db), "start_date": "2024-01-02", "end_date": "2024-02-20", "code_list": ["A", "B", "C"], "use_duckdb_cache": False}), encoding="utf-8")
    dynamic_cfg.write_text(json.dumps({
        "database": {"duckdb_path": str(daily_db), "fundamental_table": "factor_data_daily", "price_table": "price_data_daily", "use_duckdb_cache": False},
        "analysis_period": {"start_date": "2024-01-02", "end_date": "2024-02-20"},
        "dynamic_pools": {
            "small_cap": {"enabled": True, "rebalance_schedule": "monthly", "filters": [{"field": "market_cap", "operator": "<=", "value": 200.0}]},
            "all_assets": {"enabled": True, "rebalance_schedule": "monthly", "filters": [{"field": "market_cap", "operator": ">", "value": 0.0}]},
        },
    }), encoding="utf-8")

    bars_csv, days = root / "bars.csv", ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    pd.DataFrame([{"timestamp": f"{d}T21:00:00Z", "instrument_id": inst, "open": 100.0 + i * 10 + j, "high": 101.0 + i * 10 + j, "low": 99.0 + i * 10 + j, "close": 100.0 + i * 10 + j, "volume": 1000.0} for i, inst in enumerate(("AAPL.XNYS", "MSFT.XNYS")) for j, d in enumerate(days)]).to_csv(bars_csv, index=False)
    cols = {n: n for n in ("timestamp", "instrument_id", "open", "high", "low", "close", "volume")}
    slot_cfg = SlotConfig(
        1, "rev_compare_slot", ProviderConfig("pmc", {"calendar_id": "XNYS", "start": days[0], "end": days[-1]}),
        ProviderConfig("csv_files", {"frequency": "1d", "timestamp_anchor": "bar_end", "source_timezone": "UTC", "volume_mode": "interval", "data_version": "fixture", "paths": [str(bars_csv)], "column_mapping": cols}),
        ProviderConfig("static", {"instruments": {i: {"asset_class": "equity", "currency": "USD"} for i in ("AAPL.XNYS", "MSFT.XNYS")}, "universes": {"us": ["AAPL.XNYS", "MSFT.XNYS"]}}),
        ProviderConfig("none", {}), ProviderConfig("open", {}), ExecutionProfile("open", "close", 1, -1, "decimal", "endpoints_only", "cross_session"),
    )
    (slot_json := root / "slot.json").write_text(json.dumps(slot_cfg.as_dict()), encoding="utf-8")
    return {"daily_db": daily_db, "static_cfg": static_cfg, "dynamic_cfg": dynamic_cfg, "slot_json": slot_json, "bars_csv": bars_csv}


@pytest.mark.parametrize("is_bar", [False, True], ids=["wide-panel", "bar-long"])
def test_compare_factor_outputs_c1_to_c4_contracts(is_bar: bool) -> None:
    def _build(data: dict[tuple[str, str], float]) -> pd.DataFrame:
        if not data:
            return pd.DataFrame(columns=["timestamp_utc", "instrument_id", "factor_value"]) if is_bar else pd.DataFrame()
        if is_bar:
            return pd.DataFrame([{"timestamp_utc": pd.Timestamp(f"{d}T21:00:00Z"), "instrument_id": a, "factor_value": v} for (d, a), v in sorted(data.items())])
        frame = pd.DataFrame(index=pd.to_datetime(sorted({k[0] for k in data})), columns=sorted({k[1] for k in data}), dtype=float)
        for (d, a), v in data.items():
            frame.loc[pd.Timestamp(d), a] = v
        return frame

    base = {("2024-01-02", "A"): 1.0, ("2024-01-02", "B"): float("nan"), ("2024-01-03", "A"): 2.0, ("2024-01-03", "B"): -3.0}
    res_c1 = compare_factor_outputs(_build(base), _build({**base, ("2024-01-02", "A"): 1.0 + 1e-12}), is_bar=is_bar)
    assert res_c1["equivalent"] is True and res_c1["mismatch_samples"] == [] and res_c1["summary"]["max_abs_diff"] == pytest.approx(1e-12)
    res_c2 = compare_factor_outputs(_build(base), _build({**base, ("2024-01-03", "A"): 2.001}), is_bar=is_bar)
    assert res_c2["equivalent"] is False and res_c2["summary"]["value_mismatch_count"] == 1 and res_c2["mismatch_samples"][0]["reason"] == "value_mismatch" and res_c2["mismatch_samples"][0]["asset"] == "A"
    res_nan = compare_factor_outputs(_build(base), _build({**base, ("2024-01-02", "B"): 0.0}), is_bar=is_bar)
    assert res_nan["equivalent"] is False and res_nan["summary"]["nan_mismatch_count"] == 1 and res_nan["mismatch_samples"][0]["reason"] == "nan_mismatch"
    inf_case = {**base, ("2024-01-03", "A"): float("inf")}
    res_inf = compare_factor_outputs(_build(inf_case), _build(inf_case), is_bar=is_bar)
    assert res_inf["equivalent"] is False and res_inf["summary"]["non_finite_count"] == 1 and res_inf["mismatch_samples"][0]["reason"] == "non_finite"
    res_idx = compare_factor_outputs(_build(base), _build({**base, ("2024-01-02", "C"): float("nan"), ("2024-01-03", "C"): float("nan")}), is_bar=is_bar)
    assert res_idx["equivalent"] is False and res_idx["summary"]["only_in_new_count"] >= 1
    assert compare_factor_outputs(_build({}), _build({}), is_bar=is_bar)["reason"] == "empty_factor_output"


def test_compare_factor_outputs_bounds_samples() -> None:
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    res = compare_factor_outputs(pd.DataFrame({"A": np.zeros(30)}, index=dates), pd.DataFrame({"A": np.ones(30)}, index=dates), is_bar=False, max_samples=5)
    assert res["equivalent"] is False and res["summary"]["mismatch_count"] == 30 and len(res["mismatch_samples"]) == 5 and res["mismatch_samples_truncated"] is True


def test_cli_daily_static_c1_c5_and_read_only_db(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_before = _sha256(revision_compare_fixtures["daily_db"])
    old_py = _write_factor(tmp_path / "old" / "my_factor.py", _DAILY_PIVOT_TPL.format(body="out = out / out.shift(1) - 1.0"))
    new_eq = _write_factor(tmp_path / "new_eq" / "my_factor.py", _DAILY_PIVOT_TPL.format(body="out = (out - out.shift(1)) / out.shift(1) + 1e-12"))
    new_diff = _write_factor(tmp_path / "new_diff" / "my_factor.py", _DAILY_PIVOT_TPL.format(body="out = out / out.shift(1) - 1.0\n        out.loc[out.index == pd.Timestamp('2024-02-20'), 'A'] = 0.5"))
    out_root, json_out = tmp_path / "harness_out", tmp_path / "eq.json"
    rc, payload = _run_cli(["--old-factor", str(old_py), "--new-factor", str(new_eq), "--config", str(revision_compare_fixtures["static_cfg"]), "--output-root", str(out_root), "--run-id", "daily-eq", "--json-out", str(json_out)], capsys)
    assert rc == cli.EXIT_SUCCESS and payload == json.loads(json_out.read_text(encoding="utf-8")) and payload["metrics"]["equivalent"] is True and payload["metrics"]["old_factor"]["sha256"] == _sha256(old_py)
    validate_execution_result_payload(payload, require_succeeded=True)
    read_execution_result(next((out_root / "compare-factor-revisions" / "daily-eq").rglob("execution_result.json")), command="compare-factor-revisions", run_id="daily-eq", execution_id=payload["execution_id"], source_sha256=payload["config_sha256"])
    rc_diff, diff_payload = _run_cli(["--old-factor", str(old_py), "--new-factor", str(new_diff), "--config", str(revision_compare_fixtures["static_cfg"]), "--output-root", str(out_root), "--run-id", "daily-diff"], capsys)
    assert rc_diff == cli.EXIT_QUALITY_GATE and diff_payload["metrics"]["equivalent"] is False and diff_payload["metrics"]["mismatch_samples"][0]["code"] == "A" and _sha256(revision_compare_fixtures["daily_db"]) == db_before


def test_cli_daily_dynamic_pool_and_slot_bar_mode(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dyn_old, dyn_new = _write_factor(tmp_path / "dyn_old.py", _DAILY_PIVOT_TPL.format(body="pass")), _write_factor(tmp_path / "dyn_new.py", _DAILY_PIVOT_TPL.format(body="if 'C' in out.columns: out['C'] = out['C'] + 99.0"))
    out_root = tmp_path / "dyn_out"
    rc_s, pay_s = _run_cli(["--old-factor", str(dyn_old), "--new-factor", str(dyn_new), "--config", str(revision_compare_fixtures["dynamic_cfg"]), "--pool", "small_cap", "--output-root", str(out_root), "--run-id", "dyn-small"], capsys)
    assert rc_s == cli.EXIT_SUCCESS and pay_s["metrics"]["equivalent"] is True
    rc_a, pay_a = _run_cli(["--old-factor", str(dyn_old), "--new-factor", str(dyn_new), "--config", str(revision_compare_fixtures["dynamic_cfg"]), "--pool", "all_assets", "--output-root", str(out_root), "--run-id", "dyn-all"], capsys)
    assert rc_a == cli.EXIT_QUALITY_GATE and pay_a["metrics"]["mismatch_samples"][0]["code"] == "C"
    bar_tpl = "from utils.factor_base import FactorBase\nclass BarRev(FactorBase):\n    CAUSAL_VECTORIZED = True\n    def calculate_factor(self, data): return data[['timestamp_utc', 'instrument_id']].assign(factor_value=self.session_rolling(data, 'close', 2, min_periods=1, within_session=False){off})\n"
    bar_old, bar_new = _write_factor(tmp_path / "bar_old.py", bar_tpl.format(off="")), _write_factor(tmp_path / "bar_new.py", bar_tpl.format(off=" + 5e-5"))
    rc_t, pay_t = _run_cli(["--old-factor", str(bar_old), "--new-factor", str(bar_new), "--slot", str(revision_compare_fixtures["slot_json"]), "--output-root", str(out_root), "--run-id", "bar-tight"], capsys)
    assert rc_t == cli.EXIT_QUALITY_GATE and pay_t["metrics"]["execution_mode"] == "slot_bar"
    rc_l, pay_l = _run_cli(["--old-factor", str(bar_old), "--new-factor", str(bar_new), "--slot", str(revision_compare_fixtures["slot_json"]), "--atol", "1e-4", "--output-root", str(out_root), "--run-id", "bar-loose"], capsys)
    assert rc_l == cli.EXIT_SUCCESS and pay_l["metrics"]["equivalent"] is True


def test_sparse_monthly_pool(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = json.loads(revision_compare_fixtures["dynamic_cfg"].read_text())
    (snap := tmp_path / "pool.json").write_text(json.dumps({"pools": {"small_cap": {"2024-01": ["A"], "2024-03": ["A"]}}}))
    snap_before = _sha256(snap)
    cfg["analysis_settings"] = {"pool_snapshot_path": str(snap), "pool_snapshot_read_only": True, "pool_snapshot_sha256": snap_before}
    (config := tmp_path / "config.json").write_text(json.dumps(cfg))
    old, new = _write_factor(tmp_path / "old.py", _DAILY_PIVOT_TPL.format(body="pass")), _write_factor(tmp_path / "new.py", _DAILY_PIVOT_TPL.format(body="out.loc[out.index.month == 2, 'A'] += 99."))
    rc, pay = _run_cli(["--old-factor", str(old), "--new-factor", str(new), "--config", str(config), "--pool", "small_cap", "--output-root", str(tmp_path / "out")], capsys)
    assert rc == cli.EXIT_SUCCESS and pay["metrics"]["equivalent"] is True
    rc_prot, _ = _run_cli(["--dry-run", "--old-factor", str(old), "--new-factor", str(new), "--config", str(config), "--output-root", str(tmp_path / "out"), "--json-out", str(snap)], capsys)
    assert rc_prot == cli.EXIT_PRECONDITION and _sha256(snap) == snap_before


def test_no_comparable_finite_evidence() -> None:
    df = pd.DataFrame({"A": [np.nan] * 3}, index=pd.date_range("2024-01-02", periods=3))
    result = compare_factor_outputs(df, df.copy(), is_bar=False)
    assert result["equivalent"] is False and result["summary"]["common_points"] == 3 and result["reason"] == "no_comparable_finite_values"

def test_cli_bar_inf(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tpl = "from utils.factor_base import FactorBase\nclass Same(FactorBase):\n    def calculate_factor(self, data): return data[['timestamp_utc', 'instrument_id']].assign(factor_value={})\n"
    old, new = _write_factor(tmp_path / "old_inf.py", tpl.format("1.0")), _write_factor(tmp_path / "new_inf.py", tpl.format("float('inf')"))
    rc, pay = _run_cli(["--old-factor", str(old), "--new-factor", str(new), "--slot", str(revision_compare_fixtures["slot_json"]), "--output-root", str(tmp_path / "out_inf")], capsys)
    assert rc == cli.EXIT_QUALITY_GATE and pay["metrics"]["equivalent"] is False and pay["metrics"]["summary"]["non_finite_count"] > 0 and pay["metrics"]["mismatch_samples"][0]["reason"] == "non_finite"

def test_finite_difference_overflow_is_json_serializable() -> None:
    dates = pd.to_datetime(["2024-01-02"])
    result = compare_factor_outputs(pd.DataFrame({"A": [1e308]}, index=dates), pd.DataFrame({"A": [-1e308]}, index=dates), is_bar=False)
    assert result["equivalent"] is False and result["summary"]["value_mismatch_count"] == 1 and result["summary"]["max_abs_diff"] is None and json.loads(json.dumps(result, allow_nan=False)) == result


def test_cli_dry_run_and_error_exit_codes(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_root = tmp_path / "err_out"
    assert _run_cli(["--dry-run", "--old-factor", "old.py", "--new-factor", "new.py", "--output-root", str(out_root), "--run-id", "dry"], capsys)[1]["metrics"]["dry_run"] is True
    assert _run_cli(["--old-factor", str(tmp_path / "absent.py"), "--new-factor", str(tmp_path / "absent2.py"), "--config", str(revision_compare_fixtures["static_cfg"]), "--output-root", str(out_root), "--run-id", "missing"], capsys)[0] == cli.EXIT_PRECONDITION
    assert _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--atol", "-1", "--output-root", str(out_root), "--run-id", "bad-tol"], capsys)[0] == cli.EXIT_PRECONDITION
    good_py, crash_py = _write_factor(tmp_path / "good.py", _DAILY_PIVOT_TPL.format(body="pass")), _write_factor(tmp_path / "crash.py", _DAILY_PIVOT_TPL.format(body="raise RuntimeError('boom')"))
    rc, pay = _run_cli(["--old-factor", str(good_py), "--new-factor", str(crash_py), "--config", str(revision_compare_fixtures["static_cfg"]), "--output-root", str(out_root), "--run-id", "crash"], capsys)
    assert rc == cli.EXIT_EXECUTION and pay["execution"]["status"] == "failed"


def test_slot_json_csv_files_protected(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bars_csv, out_root = revision_compare_fixtures["bars_csv"], tmp_path / "blocked_out"
    bars_before = _sha256(bars_csv)
    rc, pay = _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--slot", str(revision_compare_fixtures["slot_json"]), "--output-root", str(out_root), "--json-out", str(bars_csv)], capsys)
    assert rc == cli.EXIT_PRECONDITION and pay["execution"]["status"] == "failed" and _sha256(bars_csv) == bars_before and not out_root.exists()

def test_yaml_and_embedded_slot_sources_protected(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    slot_doc = json.loads(revision_compare_fixtures["slot_json"].read_text(encoding="utf-8"))
    (pq_dir := tmp_path / "pq_data").mkdir()
    (pq_file := pq_dir / "bars.parquet").write_bytes(b"PAR1-stub")
    pq_before = _sha256(pq_file)
    slot_doc["bar_feed"] = {"provider": "parquet_glob", "options": {k: v for k, v in slot_doc["bar_feed"]["options"].items() if k != "paths"} | {"path": "*.parquet"}}
    (slot_yaml := pq_dir / "slot.yaml").write_text(yaml.safe_dump(slot_doc), encoding="utf-8")
    assert _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--slot", str(slot_yaml), "--output-root", str(pq_dir / "sib_out"), "--run-id", "sib"], capsys)[0] == cli.EXIT_SUCCESS
    assert _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--slot", str(slot_yaml), "--output-root", str(tmp_path / "pq_out"), "--json-out", str(pq_file)], capsys)[0] == cli.EXIT_PRECONDITION
    assert _sha256(pq_file) == pq_before and not (tmp_path / "pq_out").exists()
    (emb_csv := tmp_path / "emb_inputs" / "slot_bars.csv").parent.mkdir()
    emb_csv.write_text(revision_compare_fixtures["bars_csv"].read_text(encoding="utf-8"), encoding="utf-8")
    emb_before, emb_slot = _sha256(emb_csv), json.loads(revision_compare_fixtures["slot_json"].read_text(encoding="utf-8"))
    emb_slot["bar_feed"]["options"]["paths"] = ["emb_inputs/slot_bars.csv"]
    (emb_cfg := tmp_path / "emb_cfg.json").write_text(json.dumps({"slot": emb_slot}), encoding="utf-8")
    assert _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--config", str(emb_cfg), "--output-root", str(tmp_path / "emb_out"), "--json-out", str(emb_csv)], capsys)[0] == cli.EXIT_PRECONDITION
    assert _sha256(emb_csv) == emb_before and not (tmp_path / "emb_out").exists()

def test_invalid_slot_and_market_db_fail_closed(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_root, j_out = tmp_path / "fail_out", tmp_path / "out.json"
    (bad_yaml := tmp_path / "bad.yaml").write_text("schema_version: 1\nslot_id: broken\n", encoding="utf-8")
    no_path_doc = json.loads(revision_compare_fixtures["slot_json"].read_text(encoding="utf-8")) | {"bar_feed": {"provider": "duckdb_table", "options": {"table": "bars"}}}
    (no_path_json := tmp_path / "no_path.json").write_text(json.dumps(no_path_doc), encoding="utf-8")
    for extra in (["--slot", str(tmp_path / "missing.yaml")], ["--slot", str(bad_yaml)], ["--slot", str(no_path_json)], ["--market-db", "unknown_db"]):
        rc, pay = _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", *extra, "--output-root", str(out_root), "--json-out", str(j_out)], capsys)
        assert rc == cli.EXIT_PRECONDITION and pay["execution"]["status"] == "failed" and not out_root.exists() and not j_out.exists()

def test_slot_missing_data_source_and_slot_db_fail_closed(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_root, j_out = tmp_path / "miss_out", tmp_path / "miss.json"
    bad_csv = json.loads(revision_compare_fixtures["slot_json"].read_text(encoding="utf-8"))
    bad_csv["bar_feed"]["options"]["paths"] = [str(tmp_path / "no_bars.csv")]
    (bad_csv_json := tmp_path / "bad_csv.json").write_text(json.dumps(bad_csv), encoding="utf-8")
    bad_db = json.loads(revision_compare_fixtures["slot_json"].read_text(encoding="utf-8")) | {"bar_feed": {"provider": "duckdb_table", "options": {"path": str(tmp_path / "no.duckdb"), "table": "bars"}}}
    (bad_db_json := tmp_path / "bad_db.json").write_text(json.dumps(bad_db), encoding="utf-8")
    for extra in (["--slot", str(bad_csv_json)], ["--slot", str(bad_db_json)], ["--slot", "jq_ashare_local", "--slot-db", str(tmp_path / "no_slot.duckdb")]):
        rc, pay = _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", *extra, "--output-root", str(out_root), "--json-out", str(j_out)], capsys)
        assert rc == cli.EXIT_PRECONDITION and pay["execution"]["status"] == "failed" and not out_root.exists() and not j_out.exists()

def test_cross_cwd_relative_slot_db_single_source_of_truth(revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    (cwd_dir := tmp_path / "caller_cwd").mkdir()
    (rel_db := cwd_dir / "rel_slot.duckdb").write_bytes(revision_compare_fixtures["daily_db"].read_bytes())
    db_before, out_root = _sha256(rel_db), tmp_path / "cwd_out"
    monkeypatch.chdir(cwd_dir)
    rc, pay = _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--slot", "jq_ashare_local", "--slot-db", "rel_slot.duckdb", "--output-root", str(out_root), "--json-out", str(rel_db)], capsys)
    assert rc == cli.EXIT_PRECONDITION and pay["execution"]["status"] == "failed" and _sha256(rel_db) == db_before and not out_root.exists()

def test_post_write_json_out_failure_returns_failed_envelope(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.agent_harness.handlers import factor_compare
    out_root, fail_out, real_writer = tmp_path / "wfail_out", tmp_path / "fail_json_out.json", factor_compare._write_authorized_json
    def _boom_on_json_out(target, payload, **kw):
        if Path(target).resolve() == fail_out.resolve():
            raise OSError("disk full")
        return real_writer(target, payload, **kw)
    monkeypatch.setattr(factor_compare, "_write_authorized_json", _boom_on_json_out)
    rc, pay = _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--output-root", str(out_root), "--run-id", "wfail", "--json-out", str(fail_out)], capsys)
    assert rc == cli.EXIT_EXECUTION and pay["execution"]["status"] == "failed" and pay["metrics"]["error_code"] == "JSON_OUT_WRITE_FAILED"
    persisted = json.loads(next((out_root / "compare-factor-revisions" / "wfail").rglob("execution_result.json")).read_text(encoding="utf-8"))
    assert persisted["execution"]["status"] == "failed" and persisted["metrics"]["error_code"] == "JSON_OUT_WRITE_FAILED"


@pytest.mark.parametrize(
    ("case_id", "bad_source", "expected_reason", "expected_exc"),
    [
        ("syntax", "def broken(:\n", "factor_revision_load_failed", "SyntaxError"),
        ("import", "import missing_mod_nere2276\n", "factor_revision_load_failed", "ModuleNotFoundError"),
        ("zero_div", _DAILY_PIVOT_TPL.format(body="1 / 0"), "factor_revision_execution_failed", "ZeroDivisionError"),
        ("key_err", _DAILY_PIVOT_TPL.format(body="{}['missing']"), "factor_revision_execution_failed", "KeyError"),
        ("val_err", _DAILY_PIVOT_TPL.format(body="raise ValueError('bad val')"), "factor_revision_execution_failed", "ValueError"),
        ("custom_exec_err", _DAILY_PIVOT_TPL.format(body="class FactorExecUnavailable(Exception): pass\n        raise FactorExecUnavailable('exec unavailable')"), "factor_revision_execution_failed", "FactorExecUnavailable"),
    ],
)
def test_factor_load_and_execution_errors_cleanup_and_exit_3(
    revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
    case_id: str, bad_source: str, expected_reason: str, expected_exc: str,
) -> None:
    before_mods = {m for m in sys.modules if m.startswith("_factor_compare_")}
    good_py = _write_factor(tmp_path / f"{case_id}_good.py", _DAILY_PIVOT_TPL.format(body="pass"))
    bad_py = _write_factor(tmp_path / f"{case_id}_bad.py", bad_source)
    rc, pay = _run_cli([
        "--old-factor", str(good_py), "--new-factor", str(bad_py),
        "--config", str(revision_compare_fixtures["static_cfg"]),
        "--output-root", str(tmp_path / "out"), "--run-id", f"err-{case_id}",
    ], capsys)
    assert rc == cli.EXIT_EXECUTION
    assert pay["execution"]["status"] == "failed"
    assert pay["metrics"]["reason"] == expected_reason and pay["metrics"]["exception_type"] == expected_exc
    assert {m for m in sys.modules if m.startswith("_factor_compare_")} == before_mods


@pytest.mark.parametrize(("source", "exc_type"), [
    ("class FactorDataUnavailable(Exception): pass\n"
     "raise FactorDataUnavailable('unavailable')\n", "FactorDataUnavailable"),
    ("from concurrent.futures import CancelledError\n"
     "raise CancelledError('cancelled')\n", "CancelledError"),
])
def test_dynamic_load_error_envelope(tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str, exc_type: str) -> None:
    before = {m for m in sys.modules if m.startswith("_factor_compare_")}
    old = _write_factor(tmp_path / "old.py", source)
    new = _write_factor(tmp_path / "new.py", "pass\n")
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    rc, pay = _run_cli(["--old-factor", str(old), "--new-factor", str(new),
                        "--config", str(cfg), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == cli.EXIT_EXECUTION
    assert pay["execution"]["status"] == "failed"
    assert pay["metrics"]["reason"] == "factor_revision_load_failed"
    assert pay["metrics"]["exception_type"] == exc_type
    assert {m for m in sys.modules if m.startswith("_factor_compare_")} == before


def test_keyboard_interrupt_propagates_and_cleans_sys_modules(tmp_path: Path) -> None:
    from tools.agent_harness.handlers.factor_compare import _load_isolated_factor_class

    before = {m for m in sys.modules if m.startswith("_factor_compare_")}
    kb_py = _write_factor(tmp_path / "kb.py", "raise KeyboardInterrupt('interrupt')\n")
    with pytest.raises(KeyboardInterrupt):
        _load_isolated_factor_class(kb_py, None, revision_tag="kb")
    assert {m for m in sys.modules if m.startswith("_factor_compare_")} == before


def test_malformed_config_and_invalid_output_root_precondition(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.agent_harness import _json_io

    good_py = _write_factor(tmp_path / "good.py", _DAILY_PIVOT_TPL.format(body="pass"))
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{broken", encoding="utf-8")
    rc_bad, pay_bad = _run_cli(["--old-factor", str(good_py), "--new-factor", str(good_py), "--config", str(bad_json), "--output-root", str(tmp_path / "out")], capsys)
    assert rc_bad == cli.EXIT_PRECONDITION and pay_bad["metrics"]["reason"] == "factor_compare_precondition_failed"

    rc_nul, pay_nul = _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--output-root", "bad\x00root"], capsys)
    assert rc_nul == cli.EXIT_PRECONDITION and pay_nul["metrics"]["reason"] == "factor_compare_precondition_failed"

    monkeypatch.setattr(_json_io, "_safe_read_json", lambda _p: (_ for _ in ()).throw(ValueError("bad json")))
    rc_err, pay_err = _run_cli(["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--config", str(bad_json), "--output-root", str(tmp_path / "out2")], capsys)
    assert rc_err == cli.EXIT_PRECONDITION and pay_err["metrics"]["reason"] == "factor_compare_precondition_failed"


@pytest.mark.parametrize(
    ("mode", "duckdb_mode", "expected_rc"),
    [
        ("static", "omitted", cli.EXIT_SUCCESS),
        ("static", "empty", cli.EXIT_SUCCESS),
        ("static", "whitespace", cli.EXIT_SUCCESS),
        ("static", "null", cli.EXIT_SUCCESS),
        ("dynamic", "omitted", cli.EXIT_SUCCESS),
        ("dynamic", "whitespace", cli.EXIT_SUCCESS),
        ("static", "matching_rel", cli.EXIT_SUCCESS),
        ("static", "conflict", cli.EXIT_PRECONDITION),
        ("static", "absent", cli.EXIT_PRECONDITION),
        ("dynamic", "conflict", cli.EXIT_PRECONDITION),
        ("dynamic", "absent", cli.EXIT_PRECONDITION),
        ("analysis_settings", "whitespace", cli.EXIT_SUCCESS),
        ("analysis_settings", "matching_rel", cli.EXIT_SUCCESS),
    ],
)
def test_cb4_daily_market_db_override_and_explicit_conflict(
    revision_compare_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch, mode: str, duckdb_mode: str, expected_rc: int,
) -> None:
    daily_db = revision_compare_fixtures["daily_db"]
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"ashare_daily": str(daily_db)}}))
    other_db = tmp_path / "other_market.duckdb"
    if duckdb_mode == "conflict":
        other_db.write_bytes(daily_db.read_bytes())
    special_vals = {"empty": "", "whitespace": "   ", "null": None, "absent": "absent.duckdb"}
    cfg_path = tmp_path / f"{mode}_{duckdb_mode}.json"
    if mode == "static":
        cfg: dict = {"start_date": "2024-01-02", "end_date": "2024-02-20", "code_list": ["A", "B", "C"], "use_duckdb_cache": False}
        if duckdb_mode == "matching_rel":
            (cfg_path.parent / "daily_market.duckdb").write_bytes(daily_db.read_bytes())
            monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"ashare_daily": str(cfg_path.parent / "daily_market.duckdb")}}))
            cfg["duckdb_path"] = "daily_market.duckdb"
        elif duckdb_mode == "conflict":
            cfg["duckdb_path"] = str(other_db)
        elif duckdb_mode in special_vals:
            cfg["duckdb_path"] = special_vals[duckdb_mode]
        extra_args: list[str] = []
    elif mode == "analysis_settings":
        cfg = {
            "database": {"use_duckdb_cache": False},
            "analysis_period": {"start_date": "2024-01-02", "end_date": "2024-02-20"},
            "analysis_settings": {"use_duckdb_cache": False, "code_list": ["A", "B", "C"]},
        }
        if duckdb_mode == "matching_rel":
            (cfg_path.parent / "daily_market.duckdb").write_bytes(daily_db.read_bytes())
            monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"ashare_daily": str(cfg_path.parent / "daily_market.duckdb")}}))
            cfg["analysis_settings"]["duckdb_path"] = "daily_market.duckdb"
        elif duckdb_mode in special_vals:
            cfg["analysis_settings"]["duckdb_path"] = special_vals[duckdb_mode]
        extra_args = []
    else:
        cfg = json.loads(revision_compare_fixtures["dynamic_cfg"].read_text(encoding="utf-8"))
        cfg["database"].pop("duckdb_path", None)
        if duckdb_mode == "conflict":
            cfg["database"]["duckdb_path"] = str(other_db)
        elif duckdb_mode in special_vals:
            cfg["database"]["duckdb_path"] = special_vals[duckdb_mode]
        extra_args = ["--pool", "small_cap"]
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    old_py = _write_factor(tmp_path / "old.py", _DAILY_PIVOT_TPL.format(body="pass"))
    new_py = _write_factor(tmp_path / "new.py", _DAILY_PIVOT_TPL.format(body="pass" if mode != "dynamic" else "if 'C' in out.columns: out['C'] += 99.0"))
    rc, pay = _run_cli([
        "--old-factor", str(old_py), "--new-factor", str(new_py), "--config", str(cfg_path),
        "--market-db", "ashare_daily", *extra_args, "--output-root", str(tmp_path / "out"),
    ], capsys)
    assert rc == expected_rc
    if expected_rc == cli.EXIT_SUCCESS:
        assert pay["execution"]["status"] == "succeeded" and pay["metrics"]["equivalent"] is True
    else:
        assert pay["execution"]["status"] == "failed" and "--market-db conflicts with config duckdb_path" in pay["execution"]["errors"][0]["error"]


def test_nested_explicit_market_db_conflict(revision_compare_fixtures, tmp_path, capsys, monkeypatch):
    db = revision_compare_fixtures["daily_db"]
    other = tmp_path / "other.duckdb"
    other.write_bytes(db.read_bytes())
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"ashare_daily": str(db)}}))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({
        "database": {"use_duckdb_cache": False},
        "analysis_period": {"start_date": "2024-01-02", "end_date": "2024-02-20"},
        "analysis_settings": {"duckdb_path": str(other), "use_duckdb_cache": False,
                              "code_list": ["A", "B", "C"]},
    }))
    old = _write_factor(tmp_path / "old.py", _DAILY_PIVOT_TPL.format(body="pass"))
    new = _write_factor(tmp_path / "new.py", _DAILY_PIVOT_TPL.format(body="pass"))
    rc, pay = _run_cli(["--old-factor", str(old), "--new-factor", str(new),
                        "--config", str(cfg), "--market-db", "ashare_daily",
                        "--output-root", str(tmp_path / "out")], capsys)
    assert rc == cli.EXIT_PRECONDITION
    assert "--market-db conflicts with config duckdb_path" in pay["execution"]["errors"][0]["error"]


@pytest.mark.parametrize(
    "case",
    ["fs_root", "volume_root", "symlink_root", "dotdot_root", "env_protected_root"],
)
def test_output_root_s1_protection_boundaries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    if case == "fs_root":
        target = Path("/")
    elif case == "volume_root":
        target = Path("/Volumes") / "ExternalDisk"
    elif case == "symlink_root":
        real_dir = tmp_path / "real_out"
        real_dir.mkdir()
        target = tmp_path / "link_out"
        target.symlink_to(real_dir)
    elif case == "dotdot_root":
        target = tmp_path / "nested" / ".." / "escaped_out"
    else:
        prot = tmp_path / "readonly_root"
        prot.mkdir()
        monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(prot))
        target = prot / "sub_out"

    rc, pay = _run_cli(
        ["--dry-run", "--old-factor", "o.py", "--new-factor", "n.py", "--output-root", str(target)],
        capsys,
    )
    assert rc == cli.EXIT_PRECONDITION
    assert pay["execution"]["status"] == "failed"
    assert pay["metrics"]["reason"] == "factor_compare_precondition_failed"


@pytest.mark.parametrize(
    ("target_kind", "bad_bindings"),
    [
        ("bound_input_db", None),
        ("bound_input_profile_sidecar", None),
        ("bound_output_profile_sidecar", None),
        ("config_duckdb_profile_sidecar", None),
        ("invalid_bindings_type", "not-an-object"),
        ("retired_bindings_sources", {"sources": {"legacy": "legacy.duckdb"}}),
    ],
)
def test_config_data_bindings_and_sidecar_protection(
    revision_compare_fixtures: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    target_kind: str,
    bad_bindings: object,
) -> None:
    from utils.market_db.storage import market_db_sidecar_path

    daily_db = revision_compare_fixtures["daily_db"]
    bound_in = tmp_path / "bound_in.duckdb"
    bound_out = tmp_path / "bound_out.duckdb"
    bound_in.write_bytes(b"in")
    bound_out.write_bytes(b"out")
    cfg_doc: dict[str, object] = {
        "duckdb_path": str(daily_db),
        "start_date": "2024-01-02",
        "end_date": "2024-02-20",
        "code_list": ["A", "B", "C"],
        "data_bindings": (
            bad_bindings
            if bad_bindings is not None
            else {"input_db": str(bound_in), "output_db": str(bound_out)}
        ),
    }
    cfg_path = tmp_path / f"cfg_{target_kind}.json"
    cfg_path.write_text(json.dumps(cfg_doc), encoding="utf-8")
    out_root = tmp_path / f"out_{target_kind}"

    sidecar_targets = {
        "bound_input_db": bound_in,
        "bound_input_profile_sidecar": market_db_sidecar_path(bound_in),
        "bound_output_profile_sidecar": market_db_sidecar_path(bound_out),
        "config_duckdb_profile_sidecar": market_db_sidecar_path(daily_db),
    }
    extra = ["--json-out", str(sidecar_targets[target_kind])] if target_kind in sidecar_targets else []
    rc, pay = _run_cli(
        [
            "--dry-run", "--old-factor", "o.py", "--new-factor", "n.py",
            "--config", str(cfg_path), "--output-root", str(out_root), *extra,
        ],
        capsys,
    )
    assert rc == cli.EXIT_PRECONDITION
    assert pay["execution"]["status"] == "failed"
    assert pay["metrics"]["reason"] == "factor_compare_precondition_failed"
    assert not out_root.exists()


@pytest.mark.parametrize("db_role", ["input_db", "output_db", "duckdb_path"])
def test_compare_collects_database_profile_sidecars(tmp_path: Path, db_role: str) -> None:
    from argparse import Namespace
    from tools.agent_harness.handlers.factor_compare import _collect_protected_inputs

    input_db = tmp_path / "input.duckdb"
    output_db = tmp_path / "output.duckdb"
    daily_db = tmp_path / "daily.duckdb"
    config = {
        "data_bindings": {"input_db": str(input_db), "output_db": str(output_db)},
        "duckdb_path": str(daily_db),
    }
    protected = set(_collect_protected_inputs(Namespace(), config, None, ()))
    target_db = {"input_db": input_db, "output_db": output_db, "duckdb_path": daily_db}[db_role].resolve()
    assert target_db.with_name(f"{target_db.name}.market_profile.json") in protected


@pytest.mark.parametrize("slot", [False, True])
def test_compare_respects_full(tmp_path, revision_compare_fixtures, capsys, monkeypatch, slot):
    from backtest_and_analysis.evaluation import causal_gate as gate

    cfg = json.loads(revision_compare_fixtures["static_cfg"].read_text())
    if slot:
        cfg = {"slot": str(revision_compare_fixtures["slot_json"]),
               "analysis_settings": {"causal_gate_window_years": "full"}}
    else:
        cfg["causal_gate_window_years"] = "full"
    path = tmp_path / "compare.json"
    path.write_text(json.dumps(cfg))
    body = _DAILY_PIVOT_TPL.replace(
        "    def _get_raw_data_for_factor",
        "    CAUSAL_VECTORIZED = True\n    def _get_raw_data_for_factor",
    ).format(body="out = out.pct_change(fill_method=None)")
    if slot:
        body = """from utils.factor_base import FactorBase
class BarRev(FactorBase):
    CAUSAL_VECTORIZED = True
    def calculate_factor(self, data):
        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=data.close)
"""
    old = _write_factor(tmp_path / "old.py", body)
    new = _write_factor(tmp_path / "new.py", body)
    verify, seen = gate.verify_factor_causality, []

    def record(factor, **kwargs):
        result = verify(factor, **kwargs)
        seen.append(result.gate_window_years)
        return result

    monkeypatch.setattr(gate, "verify_factor_causality", record)
    rc, _ = _run_cli(["--old-factor", str(old), "--new-factor", str(new),
                      "--config", str(path), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and seen == ["full", "full"]


def test_compare_invalid_window_precondition(tmp_path, revision_compare_fixtures, capsys):
    path = tmp_path / "bad.json"
    cfg = json.loads(revision_compare_fixtures["static_cfg"].read_text())
    path.write_text(json.dumps({**cfg, "causal_gate_window_years": False}))
    src = _write_factor(tmp_path / "old.py", _DAILY_PIVOT_TPL.format(body="pass"))
    rc, _ = _run_cli(["--old-factor", str(src), "--new-factor", str(src), "--config", str(path),
                      "--dry-run", "--output-root", str(tmp_path / "out")], capsys)
    assert rc == cli.EXIT_PRECONDITION
