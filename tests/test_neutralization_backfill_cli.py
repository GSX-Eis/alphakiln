"""CLI tests and preflight write-boundary checks for backfill-bar-neutralization."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from test_neutralization_backfill import _seed_market_db, _write_factor_to_store
from tools.agent_harness import cli as harness_cli
from tools.agent_harness.runner import EXIT_PRECONDITION
from backtest_and_analysis.bar_evaluation import query_bar_evaluations
from utils.market_db.storage import market_db_sidecar_path
from utils.market_factor import MarketFactorValueStore


@pytest.fixture(scope="module")
def _cli_panel(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    base, dates = tmp_path_factory.mktemp("nere3071_cli"), pd.bdate_range("2024-01-02", periods=6)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(10)]
    factor_df = pd.DataFrame(np.random.default_rng(7).normal(0.0, 1.0, size=(len(dates), len(stocks))), index=dates, columns=stocks, dtype=float)
    market_db, store_root = base / "market.duckdb", base / "factor_store"
    _seed_market_db(market_db, dates, stocks)
    ident = _write_factor_to_store(MarketFactorValueStore(store_root), market_db, factor_id="CliFactor", factor_df=factor_df)
    return market_db, store_root, ident


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict]:
    return harness_cli.main(argv), json.loads(capsys.readouterr().out)


def _base_argv(market_db: Path, results_db: Path, store_root: Path, output_root: Path, *, run_id: str = "cli_test") -> list[str]:
    return [
        "backfill-bar-neutralization", "--market-db", str(market_db), "--results-db", str(results_db),
        "--factor-store-root", str(store_root), "--factor-id", "CliFactor", "--neutralization-modes", "raw",
        "--horizons", "1", "--n-quantiles", "2", "--min-stocks", "5", "--output-root", str(output_root), "--run-id", run_id,
    ]


@pytest.mark.parametrize("target_kind", ["results_db", "results_lock", "results_wal", "market_db", "sidecar", "store_root", "store_hardlink", "symlink", "hardlink", "state"])
@pytest.mark.parametrize("flag", ["--json-out", "--output-root"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_boundary_preflight_blocks_conflicts_without_writes(_cli_panel, tmp_path, capsys, target_kind, flag, dry_run):
    """Boundary-Preflight: conflicting output/receipt/lock/WAL paths fail stdout-only with zero writes."""
    market_db, store_root, _ = _cli_panel
    results_db, safe_out = tmp_path / "results.duckdb", tmp_path / "safe_out"
    if target_kind == "results_db":
        results_db.write_bytes(b"results-sentinel")
        conflict = results_db
    elif target_kind in ("results_lock", "results_wal"):
        conflict = Path(f"{results_db}{'.write.lock' if target_kind == 'results_lock' else '.wal'}")
    elif target_kind == "market_db":
        conflict = market_db
    elif target_kind == "sidecar":
        market_db = tmp_path / "market_with_sidecar.duckdb"
        market_db.write_bytes(b"market-sentinel")
        (conflict := market_db_sidecar_path(market_db)).write_bytes(b"sidecar-sentinel")
    elif target_kind == "store_root":
        conflict = store_root / ("nested_target.json" if flag == "--json-out" else "nested_out")
    elif target_kind == "store_hardlink":
        os.link(next(p for p in store_root.rglob("*") if p.is_file()), conflict := tmp_path / "store_file_hardlink")
    elif target_kind == "symlink":
        (conflict := tmp_path / "market_symlink").symlink_to(market_db)
    elif target_kind == "hardlink":
        os.link(market_db, conflict := tmp_path / "market_hardlink")
    else:
        conflict = tmp_path / "state" / "receipt.json" if flag == "--json-out" else tmp_path / "state"
    existed_before, before_bytes = conflict.exists(), (conflict.read_bytes() if conflict.is_file() else None)
    passed_out = conflict if flag == "--output-root" else safe_out
    argv = _base_argv(market_db, results_db, store_root, passed_out) + (["--json-out", str(conflict)] if flag == "--json-out" else []) + (["--dry-run"] if dry_run else [])
    code, payload = _run_cli(argv, capsys)
    assert code == EXIT_PRECONDITION and payload["ok"] is False and payload["command"]["mode"] == "preflight"
    assert payload["artifacts"] == [] and payload["error"]["message"]
    assert (conflict.read_bytes() == before_bytes if existed_before and before_bytes is not None else not conflict.exists() or existed_before)
    assert (True if target_kind == "results_db" else not results_db.exists())
    assert not list(passed_out.rglob("summary.json")) if passed_out.is_dir() else True


@pytest.mark.parametrize("dry_run", [False, True])
def test_directory_receipt_fails_before_writes(_cli_panel, tmp_path, capsys, dry_run):
    market, store, _ = _cli_panel
    db, out, receipt = (tmp_path / name for name in ("results.duckdb", "out", "receipt"))
    receipt.mkdir()
    argv = [*_base_argv(market, db, store, out), "--json-out", str(receipt)] + (["--dry-run"] if dry_run else [])
    code, payload = _run_cli(argv, capsys)
    assert code == EXIT_PRECONDITION and payload["command"]["mode"] == "preflight" and payload["artifacts"] == []
    assert not db.exists() and not out.exists() and not list(receipt.iterdir())


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("receipt_subdir", ["", "backfill-bar-neutralization", "backfill-bar-neutralization/cli_test", "bar_evaluations"])
def test_receipt_cannot_be_planned_directory(_cli_panel, tmp_path, capsys, monkeypatch, dry_run, receipt_subdir):
    market, store, _ = _cli_panel
    db, out = tmp_path / "results.duckdb", tmp_path / "out"
    attempt = out / "backfill-bar-neutralization" / "cli_test" / "attempts" / "fixed"
    if receipt_subdir == "bar_evaluations":
        monkeypatch.setattr("tools.agent_harness.runner._output_dir", lambda *a, **kw: attempt)
        receipt = attempt / "bar_evaluations"
    else:
        receipt = out / receipt_subdir
    argv = [*_base_argv(market, db, store, out), "--json-out", str(receipt)] + (["--dry-run"] if dry_run else [])
    code, payload = _run_cli(argv, capsys)
    assert code == EXIT_PRECONDITION and payload["command"]["mode"] == "preflight"
    assert payload["artifacts"] == [] and payload["error"]["message"] and not db.exists() and not out.exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_malformed_store_ledger_returns_preflight(tmp_path, capsys, dry_run):
    store, db, out = (tmp_path / name for name in ("store", "results.duckdb", "out"))
    store.mkdir()
    ledger = store / "batches.jsonl"
    original = b'{"status":"committed"}\n'
    ledger.write_bytes(original)
    args = _base_argv(tmp_path / "market.duckdb", db, store, out)
    if dry_run:
        args.append("--dry-run")
    code, payload = _run_cli(args, capsys)
    assert code == EXIT_PRECONDITION
    assert payload["command"]["mode"] == "preflight"
    assert payload["artifacts"] == [] and payload["error"]["message"]
    assert ledger.read_bytes() == original
    assert not db.exists() and not out.exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_results_alias_wal_loop_returns_preflight(_cli_panel, tmp_path, capsys, dry_run):
    market, store, _ = _cli_panel
    db, alias, out = (tmp_path / name for name in ("results.duckdb", "alias.duckdb", "out"))
    alias.symlink_to(db)
    wal = Path(f"{alias}.wal")
    wal.symlink_to(wal.name)
    argv = _base_argv(market, alias, store, out)
    if dry_run:
        argv.append("--dry-run")
    code, payload = _run_cli(argv, capsys)
    assert code == EXIT_PRECONDITION
    assert payload["command"]["mode"] == "preflight"
    assert payload["artifacts"] == [] and payload["error"]["message"]
    assert not db.exists() and not out.exists()
    assert alias.readlink() == db and wal.readlink() == Path(wal.name)


def test_receipt_symlink_alias_and_store_dir_entry_blocked(_cli_panel, tmp_path, capsys):
    market, orig_store, _ = _cli_panel
    ext_file, db, out = tmp_path / "ext_summary.json", tmp_path / "r.duckdb", tmp_path / "out"
    run_dir = out / "backfill-bar-neutralization" / "cli_test"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").symlink_to(ext_file)
    c1, p1 = _run_cli([*_base_argv(market, db, orig_store, out), "--json-out", str(ext_file), "--dry-run"], capsys)
    assert c1 == EXIT_PRECONDITION and p1["command"]["mode"] == "preflight" and not ext_file.exists() and not db.exists()
    store_copy = tmp_path / "store_copy"
    shutil.copytree(orig_store, store_copy)
    (link_in_store := store_copy / "receipt_link.json").symlink_to(tmp_path / "safe_ext.json")
    c2, p2 = _run_cli([*_base_argv(market, db, store_copy, tmp_path / "out2"), "--json-out", str(link_in_store), "--dry-run"], capsys)
    assert c2 == EXIT_PRECONDITION and p2["command"]["mode"] == "preflight" and not (tmp_path / "safe_ext.json").exists() and not db.exists()


@pytest.mark.parametrize("alias_kind", ["ext_shard", "ext_shard_link", "ext_dir", "identities_link", "batches_link"])
@pytest.mark.parametrize("flag", ["--json-out", "--output-root", "--results-db"])
def test_symlinked_store_shards_and_ledger_protected(_cli_panel, tmp_path, capsys, alias_kind, flag):
    market, orig_store, _ = _cli_panel
    sym_store, ext_parquet = tmp_path / "sym_store", tmp_path / "ext_parquet"
    shutil.copytree(orig_store, sym_store)
    shutil.move(str(sym_store / "parquet_data"), str(ext_parquet))
    (sym_store / "parquet_data").symlink_to(ext_parquet)
    shard = next(p for p in ext_parquet.rglob("*") if p.is_file())
    if alias_kind == "ext_shard":
        target = shard
    elif alias_kind == "ext_dir":
        target = ext_parquet / "new_child"
    else:
        src = shard if alias_kind == "ext_shard_link" else sym_store / ("identities.jsonl" if alias_kind == "identities_link" else "batches.jsonl")
        os.link(src, target := tmp_path / alias_kind)
    before = target.read_bytes() if target.is_file() else None
    db, out = (target if flag == "--results-db" else tmp_path / "r.duckdb"), (target if flag == "--output-root" else tmp_path / "out")
    code, payload = _run_cli(_base_argv(market, db, sym_store, out) + (["--json-out", str(target)] if flag == "--json-out" else []), capsys)
    assert code == EXIT_PRECONDITION and payload["command"]["mode"] == "preflight" and payload["artifacts"] == []
    assert before is None or target.read_bytes() == before
    assert (True if flag == "--results-db" else not db.exists()) and (True if flag == "--output-root" else not out.exists())


def test_run_id_escape_and_intraday_frequency_rejected(_cli_panel, tmp_path, capsys):
    market, store, _ = _cli_panel
    db, out = tmp_path / "results.duckdb", tmp_path / "out"
    c1, p1 = _run_cli([*_base_argv(market, db, store, out, run_id="../escape"), "--dry-run"], capsys)
    assert c1 == EXIT_PRECONDITION and p1["command"]["mode"] == "preflight" and p1["artifacts"] == [] and not db.exists() and not out.exists()
    c2, p2 = _run_cli([*_base_argv(market, db, store, out), "--frequency", "5min", "--dry-run"], capsys)
    assert c2 == EXIT_PRECONDITION and p2["command"]["mode"] == "preflight" and "frequency" in p2["error"]["message"].lower() and not db.exists() and not out.exists()


def test_named_pool_cli_rejected_without_creating_db(_cli_panel, tmp_path, capsys):
    market_db, store_root, _ = _cli_panel
    db = tmp_path / "named_pool.duckdb"
    code, payload = _run_cli([*_base_argv(market_db, db, store_root, tmp_path / "out"), "--pool-name", "unknown_pit_pool"], capsys)
    assert code != 0 and not db.exists() and "pool" in payload["error"]["message"].lower()


@pytest.mark.parametrize("dry_run", [False, True])
def test_store_failure_cli_returns_structured_error(_cli_panel, tmp_path, capsys, dry_run):
    market_db, store_root, _ = _cli_panel
    db = tmp_path / "corrupt.duckdb"
    db.write_text("not duckdb", encoding="utf-8")
    code, payload = _run_cli(_base_argv(market_db, db, store_root, tmp_path / "out") + (["--dry-run"] if dry_run else []), capsys)
    assert code != 0 and payload["ok"] is False and payload["error"]["code"] and payload["error"]["message"]


def test_store_failure_schema_mismatch_revokes_completion(_cli_panel, tmp_path, capsys):
    market_db, store_root, _ = _cli_panel
    db, out_root = tmp_path / "bad_schema.duckdb", tmp_path / "out"
    with duckdb.connect(str(db), config={"threads": 1}) as conn:
        conn.execute("CREATE TABLE bar_evaluation_runs (run_id VARCHAR)")
    code, payload = _run_cli(_base_argv(market_db, db, store_root, out_root, run_id="bad_schema"), capsys)
    assert code == EXIT_PRECONDITION and payload["ok"] is False and payload["error"]["code"] == "bar_evaluation_store_precondition_failed"
    assert payload["error"]["details"]["exception_type"] == "BarEvaluationPreconditionError" and payload["error"]["cleanup"] == {}
    bar_eval_dirs = list(out_root.rglob("bar_evaluations"))
    assert bar_eval_dirs and not list(bar_eval_dirs[0].rglob("summary.json"))


def test_dry_run_and_execute_cli_attempt_artifacts(_cli_panel, tmp_path, capsys):
    market_db, store_root, _ = _cli_panel
    db, out_root, json_out = tmp_path / "exec.duckdb", tmp_path / "out", tmp_path / "receipt.json"
    dry_argv = _base_argv(market_db, db, store_root, out_root, run_id="dry_exec")
    dc, dp = _run_cli([*dry_argv, "--dry-run"], capsys)
    assert dc == 0 and dp["ok"] is True and dp["metrics"]["dry_run"] is True and len(dp["metrics"]["plan"]) == 1 and not db.exists()
    ec, ep = _run_cli([*dry_argv, "--json-out", str(json_out)], capsys)
    assert ec == 0 and ep["ok"] is True and ep["metrics"]["inserted_count"] == 1 and db.is_file() and json_out.is_file()
    assert any(item.get("sha256") for item in ep["artifacts"])
    runs = query_bar_evaluations(db)["runs"]
    sp = Path(runs[0]["summary_path"]).resolve()
    assert len(runs) == 1 and sp.is_file() and "attempts" in sp.parts and "bar_evaluations" in sp.parts and sp.is_relative_to(out_root.resolve())
