"""Contract, drift-lock, parity, and lazy-import tests for Agent Harness Pydantic models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from jsonschema import Draft202012Validator
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from factor_synthesis import write_strategy_bundle
from factor_synthesis.strategy_bundle import sha256_file
from strategy_bundle_test_support import _make_sample_strategy_bundle
from tools.agent_harness import cli, contracts, runner
from tools.agent_harness.handlers import deploy as deploy_handler
from tools.agent_harness.handlers import gates as gates_handler
from tools.agent_harness.handlers import market_db as market_db_handler
from tools.agent_harness.parser import build_parser
from utils.market_db import load_market_db_profile_yaml
from utils.market_db.errors import MARKET_DB_PROFILE_INVALID

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKET_DB_TEMPLATE = REPO_ROOT / "config" / "markets" / "us_equity" / "database.yaml"
COMMANDS = ("factor-synthesis", "export-strategy", "market-db", "verify-factor-causality", "gate-evaluate")


def _norm(obj: object, tmp: Path, exec_id: str = "") -> object:
    if isinstance(obj, dict):
        return {
            k: ("<TS>" if k in ("started_at", "finished_at", "exported_at")
                else "<EXEC>" if k == "execution_id"
                else "<ELAPSED>" if k == "elapsed_sec"
                else _norm(v, tmp, exec_id))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_norm(v, tmp, exec_id) for v in obj]
    if isinstance(obj, str):
        s = obj.replace(str(tmp), "<TMP>").replace(str(REPO_ROOT), "<REPO>")
        return s.replace(exec_id, "<EXEC>") if exec_id else s
    return obj


def _collect_dests_and_required(command: str) -> tuple[set[str], set[str]]:
    sp = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    dests, required = set(), set()
    for action in sp.choices[command]._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        dests.add(action.dest)
        if action.required:
            required.add(action.dest)
        if isinstance(action, argparse._SubParsersAction):
            for sub_p in action.choices.values():
                dests.update(a.dest for a in sub_p._actions if not isinstance(a, (argparse._HelpAction, argparse._SubParsersAction)))
    return dests, required


def _write_gate_v1_request(tmp_path: Path) -> Path:
    ic_csv = tmp_path / "daily_ic.csv"
    ic_csv.write_text("date,ic\n2024-01-02,0.05\n", encoding="utf-8")
    req_path = tmp_path / "gate_request.json"
    req_path.write_text(json.dumps({
        "schema_version": "gate_request.v1", "gate": "supplementary_magnitude",
        "protocol_version": "supplementary_magnitude.v1", "checks": ["is_mean_ic"],
        "direction": 1, "thresholds": {"min_is_mean_ic": 0.03, "min_valid_cross_sections": 1},
        "window": {"start": "2024-01-01", "end": "2024-01-31", "period": 5},
        "inputs": {"daily_ic_ref": {"kind": "daily_ic_csv", "path": str(ic_csv)}},
    }), encoding="utf-8")
    return req_path


def _make_export_fixture(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "bundle_src"
    src.mkdir()
    bundle, sources = _make_sample_strategy_bundle(src)
    bdir = tmp_path / "bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    pos = tmp_path / "positions.jsonl"
    pos.write_text(json.dumps({
        "timestamp_utc": "2023-01-04T07:00:00Z", "session_id": "2023-01-04",
        "instrument_id": "000001.XSHE", "target_weight": 0.5,
    }) + "\n", encoding="utf-8")
    return bdir, pos


@pytest.fixture(scope="module")
def _warm_backtest_handler() -> None:
    import tools.agent_harness.handlers.backtest  # noqa: F401


@pytest.mark.parametrize("command", COMMANDS)
def test_p1_model_fields_match_argparse_dests(command: str) -> None:
    """P1: model field sets stay locked to build_parser() dest sets."""
    expected_dests, _ = _collect_dests_and_required(command)
    assert set(contracts.COMMAND_MODELS[command].model_fields) == expected_dests


def test_p2_valid_argv_and_handler_parity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: all 5 valid argv paths match baseline cf97b514 full JSON payloads."""
    out = tmp_path / "harness"
    rc = cli.main(["factor-synthesis", "--dry-run", "--config", "missing.json",
                   "--timeout-sec", "45", "--output-root", str(out), "--run-id", "syn-p2"])
    syn = json.loads(capsys.readouterr().out)
    assert rc == 0 and _norm(syn, tmp_path, syn["command"]["argv"][-1]) == {
        "ok": True, "exit_code": 0, "warnings": [], "stdout_tail": "", "stderr_tail": "", "error": None,
        "command": {
            "name": "factor-synthesis", "mode": "dry_run", "run_id": "syn-p2",
            "argv": [sys.executable, "<REPO>/run_factor_synthesis.py", "--config", "<REPO>/missing.json",
                     "--return-series-output-dir", "<TMP>/harness/factor-synthesis/syn-p2/attempts/<EXEC>/returns",
                     "--run-id", "syn-p2", "--result-out", "<TMP>/harness/factor-synthesis/syn-p2/attempts/<EXEC>/result.json",
                     "--execution-id", "<EXEC>"],
        },
        "summary": {"action": "factor-synthesis", "status": "dry_run", "reason": "dry_run",
                    "output_dir": "<TMP>/harness/factor-synthesis/syn-p2",
                    "summary_path": "<TMP>/harness/factor-synthesis/syn-p2/summary.json",
                    "started_at": "<TS>", "finished_at": "<TS>", "elapsed_sec": "<ELAPSED>"},
        "artifacts": [
            {"artifact_type": "summary", "path": "<TMP>/harness/factor-synthesis/syn-p2/summary.json"},
            {"artifact_type": "execution_result", "path": "<TMP>/harness/factor-synthesis/syn-p2/attempts/<EXEC>/result.json"},
            {"artifact_type": "synthesis_output_dir", "path": "<TMP>/harness/factor-synthesis/syn-p2/attempts/<EXEC>"},
            {"artifact_type": "algorithm_return_series_dir", "path": "<TMP>/harness/factor-synthesis/syn-p2/attempts/<EXEC>/returns"},
        ],
        "metrics": {"planned_config": "<REPO>/missing.json"},
    }
    assert contracts.FactorSynthesisInput.model_validate({"timeout_sec": "45"}).timeout_sec == 45

    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(out))
    bdir, pos = _make_export_fixture(tmp_path)
    exp_dir = tmp_path / "exp_ok"
    exp, exp_rc = deploy_handler.handle_deploy(cli.build_parser().parse_args([
        "export-strategy", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--output-dir", str(exp_dir), "--target-positions", str(pos),
    ]))
    assert exp_rc == 0 and re.fullmatch(r"\d{8}T\d{6}Z", exp["run_id"])
    exp_norm = _norm(exp, tmp_path)
    dm = exp_norm["metrics"]["deploy_manifest"]
    manifest_file = exp_dir / "deploy_manifest.json"
    manifest_sha = sha256_file(manifest_file)
    exp_run_dir = out / "agent_harness" / "export-strategy" / exp["run_id"] / "attempts" / exp["execution_id"]
    req_sha = sha256_file(exp_run_dir / "request.json")
    created_at, mhash = dm["created_at_utc"], dm["manifest_hash"]
    dm["created_at_utc"], dm["manifest_hash"] = "<TS>", "<MHASH>"
    exp_norm["run_id"], exp_norm["config_sha256"] = "<TS_RUN>", "<REQ_SHA>"
    exp_norm["artifacts"][0]["sha256"] = "<MSHA>"
    assert exp["config_sha256"] == req_sha and exp["artifacts"][0]["sha256"] == manifest_sha
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z", created_at) and re.fullmatch(r"[0-9a-f]{64}", mhash)
    pos_sha = sha256_file(pos)
    bhash = "904d20d488ce23b03b0ffecb0b292d4df1e75498d52e8a197ff2a581ff0ff4dc"
    pq_path = exp_dir / "target_positions.parquet"
    # Parquet bytes embed writer library versions (created_by / pandas creator metadata),
    # so assert decoded rows against baseline literals while keeping file-consistency hash/size checks.
    pq_rows = pq.read_table(pq_path).to_pylist()
    assert [{**r, "timestamp_utc": r["timestamp_utc"].isoformat()} for r in pq_rows] == [{
        "timestamp_utc": "2023-01-04T07:00:00+00:00",
        "session_id": "2023-01-04",
        "instrument_id": "000001.XSHE",
        "target_weight": 0.5,
        "side": "LONG",
        "slot_id": "jq_ashare_local",
        "strategy_id": "demo_strategy",
        "frequency": "1d",
        "bundle_hash": bhash,
    }]
    exp_files = [
        ("target_positions.parquet", sha256_file(pq_path), pq_path.stat().st_size),
        ("target_positions.jsonl", "932ee08b2b6f8fa95e34990648f198799b33bf1c17e34086885c4b82418ee6ea", 287),
        ("trade_orders.jsonl", "e7c9f6240521c2e7457c899ec0cec77c3e017ad4d3aabd698bb7bbc28df614ab", 308),
    ]
    for name, expected_sha, expected_size in exp_files[1:]:
        p = exp_dir / name
        assert sha256_file(p) == expected_sha and p.stat().st_size == expected_size
    exp_arts = [{"path": n, "sha256": s, "artifact_type": n.replace(".", "_"), "size_bytes": sz} for n, s, sz in exp_files]
    assert exp_norm == {
        "schema_version": "execution_result.v1", "command": "export-strategy", "run_id": "<TS_RUN>",
        "execution_id": "<EXEC>", "config_sha256": "<REQ_SHA>",
        "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"},
        "metrics": {
            "target_id": "signal_export", "bundle_hash": bhash,
            "compatibility": {"target_id": "signal_export", "compatible": True, "bundle_hash": bhash,
                              "slot_id": "jq_ashare_local", "issues": [], "warnings": []},
            "deploy_manifest": {
                "schema_version": "deploy_artifact_manifest.v1", "target_id": "signal_export", "strategy_id": "demo_strategy",
                "bundle_hash": bhash, "slot_id": "jq_ashare_local", "frequency": "1d", "created_at_utc": "<TS>",
                "artifacts": exp_arts, "manifest_hash": "<MHASH>",
                "metadata": {
                    "allow_short": False, "formats": ["parquet", "jsonl"], "initial_positions": {}, "optional_columns": [],
                    "order_count": 1, "rebalance_count": 1, "row_count": 1, "signal_source": "explicit_target_positions",
                    "provenance": {
                        "inputs": {"bundle_schema_version": "strategy_bundle.v1", "calendar_hash": "2" * 64,
                                   "execution_result_sha256": sha256_file(tmp_path / "bundle_src" / "src_exec.json"),
                                   "slot_config_hash": "1" * 64, "slot_data_fingerprint": {"snapshot": "v1"}},
                        "original_target_positions": {"path": "positions.jsonl", "sha256": pos_sha, "source": "explicit_file"},
                        "rebalance_plan": {"status": "missing"},
                    },
                },
            },
        },
        "artifacts": [
            {"artifact_type": "deploy_manifest", "path": "<TMP>/exp_ok/deploy_manifest.json", "sha256": "<MSHA>"},
            *[{"path": f"<TMP>/exp_ok/{n}", "sha256": s, "artifact_type": n.replace(".", "_"), "size_bytes": sz} for n, s, sz in exp_files],
        ],
    }
    bad_exp, bad_rc = deploy_handler.handle_deploy(cli.build_parser().parse_args([
        "export-strategy", "--bundle-dir", str(bdir), "--target", "jq_cloud",
        "--output-dir", str(tmp_path / "exp_bad"), "--target-positions", str(pos),
    ]))
    assert bad_rc == runner.EXIT_PRECONDITION == 2 and bad_exp["metrics"]["error_code"] == "DEPLOY_TARGET_REQUEST_FAILED"

    db_path, expected_profile = tmp_path / "market.duckdb", load_market_db_profile_yaml(MARKET_DB_TEMPLATE)
    rc = cli.main(["market-db", "init", "--db", str(db_path), "--profile", str(MARKET_DB_TEMPLATE), "--dry-run", "--output-root", str(out), "--run-id", "mdb-p2"])
    mdb = json.loads(capsys.readouterr().out)
    assert rc == 0 and not db_path.exists() and _norm(mdb, tmp_path, Path(mdb["summary"]["output_dir"]).name) == {
        "ok": True, "exit_code": 0, "artifacts": [], "warnings": [], "stdout_tail": "", "stderr_tail": "", "error": None,
        "command": {"name": "market-db", "mode": "dry-run", "run_id": "mdb-p2",
                    "argv": ["market-db", "init", "--db", "<TMP>/market.duckdb", "--profile", "<REPO>/config/markets/us_equity/database.yaml", "--dry-run"]},
        "summary": {"action": "market-db", "status": "dry-run", "reason": "ok",
                    "output_dir": "<TMP>/harness/market-db/mdb-p2/attempts/<EXEC>",
                    "summary_path": "<TMP>/harness/market-db/mdb-p2/attempts/<EXEC>/summary.json",
                    "started_at": "<TS>", "finished_at": "<TS>", "elapsed_sec": "<ELAPSED>"},
        "metrics": {"operation": "init", "dry_run": True, "operation_committed": False, "database_path": "<TMP>/market.duckdb",
                    "db_id": expected_profile.db_id, "profile": expected_profile.as_dict(),
                    "profile_hash": expected_profile.profile_hash, "source_kind": "table", "validation_status": "passed"},
    }

    rc = cli.main(["verify-factor-causality", "--dry-run", "--factor", "factors/demo.py", "--slot", "slot.yaml",
                   "--n-truncations", "2", "--n-pit-samples", "4", "--seed", "7", "--on-failure", "fallback", "--output-root", str(out), "--run-id", "cg-p2"])
    cg = json.loads(capsys.readouterr().out)
    assert rc == 0 and _norm(cg, tmp_path, Path(cg["summary"]["output_dir"]).name) == {
        "ok": True, "exit_code": 0, "warnings": [], "stdout_tail": "", "stderr_tail": "", "error": None,
        "command": {"name": "verify-factor-causality", "mode": "dry_run", "run_id": "cg-p2",
                    "argv": ["verify-factor-causality", "--factor", "factors/demo.py", "--slot", "slot.yaml"]},
        "summary": {"action": "verify-factor-causality", "status": "dry_run", "reason": "dry_run",
                    "output_dir": "<TMP>/harness/verify-factor-causality/cg-p2/attempts/<EXEC>",
                    "summary_path": "<TMP>/harness/verify-factor-causality/cg-p2/attempts/<EXEC>/summary.json",
                    "started_at": "<TS>", "finished_at": "<TS>", "elapsed_sec": "<ELAPSED>"},
        "artifacts": [{"artifact_type": "summary", "path": "<TMP>/harness/verify-factor-causality/cg-p2/attempts/<EXEC>/summary.json"}],
        "metrics": {"planned_factor": "factors/demo.py", "planned_slot": "slot.yaml", "on_failure": "fallback",
                    "n_truncations": 2, "n_pit_samples": 4, "seed": 7},
    }

    # NERE-3520 SF-5: explicit --db-snapshot-mode frozen_readonly_profile is planned in dry-run argv & metrics.
    rc_f = cli.main(["verify-factor-causality", "--dry-run", "--factor", "factors/demo.py", "--slot", "slot.yaml",
                     "--db-snapshot-mode", "frozen_readonly_profile", "--output-root", str(out), "--run-id", "cg-p2-frozen"])
    cg_f = json.loads(capsys.readouterr().out)
    assert rc_f == 0 and cg_f["ok"] is True
    assert cg_f["command"]["argv"] == [
        "verify-factor-causality", "--factor", "factors/demo.py", "--slot", "slot.yaml",
        "--db-snapshot-mode", "frozen_readonly_profile",
    ]
    assert cg_f["metrics"]["planned_db_snapshot_mode"] == "frozen_readonly_profile"
    with pytest.raises(ValidationError):
        contracts.VerifyFactorCausalityInput.model_validate({"db_snapshot_mode": "sampled"})


def test_gate_evaluate_p2_matches_baseline(tmp_path: Path) -> None:
    request = _write_gate_v1_request(tmp_path)
    sha = hashlib.sha256(request.read_bytes()).hexdigest()
    args = cli.build_parser().parse_args([
        "gate-evaluate", "--request", str(request), "--dry-run",
        "--output-root", str(tmp_path / "harness"), "--run-id", "gate-p2",
    ])
    payload, rc = gates_handler.handle_gate_evaluate(args)
    assert rc == 0
    assert {k: v for k, v in payload.items() if k != "execution_id"} == {
        "schema_version": "execution_result.v1", "command": "gate-evaluate",
        "run_id": "gate-p2", "config_sha256": sha, "artifacts": [],
        "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"},
        "metrics": {
            "dry_run": True, "gate": "supplementary_magnitude", "protocol_version": "supplementary_magnitude.v1",
            "request_sha256": sha, "checks": ["is_mean_ic"], "direction": 1,
            "thresholds": {"min_is_mean_ic": 0.03, "min_valid_cross_sections": 1},
            "window": {"start": "2024-01-01", "end": "2024-01-31", "period": 5},
            "input_ref": {"kind": "daily_ic_csv", "path": str(tmp_path / "daily_ic.csv")},
        },
    }


def test_export_missing_bundle_precedes_conflicting_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(tmp_path / "harness"))
    rc = cli.main([
        "export-strategy", "--target", "jq_cloud", "--bundle-dir", str(tmp_path / "missing"),
        "--output-dir", str(tmp_path / "out"), "--target-positions", str(tmp_path / "positions.parquet"),
    ])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 2 and payload["execution"]["status"] == "failed"
    assert payload["metrics"]["error_code"] == "TARGET_BUNDLE_INVALID"


@pytest.mark.parametrize(("args_kwargs", "cli_argv"), [
    ({"market_db_action": "show", "db": "a.duckdb", "market_db": "db_id"},
     ["market-db", "show", "--db", "a.duckdb", "--market-db", "db_id"]),
    ({"market_db_action": "show", "db": None, "market_db": None}, ["market-db", "show"]),
])
def test_p3_market_db_show_mutual_exclusion(tmp_path: Path, args_kwargs: dict[str, object], cli_argv: list[str]) -> None:
    """P3: market-db show enforces db/market_db XOR on both CLI and handler."""
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(cli_argv)
    assert exc.value.code == 2
    res = market_db_handler.handle_market_db(argparse.Namespace(output_root=str(tmp_path / "out"), run_id="p3", json_out="", dry_run=False, **args_kwargs))
    payload = res.to_dict()
    assert res.exit_code == payload["exit_code"] == runner.EXIT_PRECONDITION == 2
    assert payload["ok"] is False and payload["error"]["code"] == MARKET_DB_PROFILE_INVALID and payload["metrics"]["validation_status"] == "failed"


@pytest.mark.parametrize(("kwargs", "expected_reason"), [
    ({"confirm_trial": "t1"}, "invalid_arguments"),
    ({"confirm_backend": "nautilus", "confirm_trial": "   "}, "invalid_arguments"),
    ({"confirm_backend": "nautilus", "executor": "colab"}, "confirm_backend_unsupported_executor"),
])
def test_factor_synthesis_confirm_errors_preserve_reason(
    tmp_path: Path, _warm_backtest_handler: None, kwargs: dict[str, object], expected_reason: str,
) -> None:
    res = cli._handle_factor_synthesis(argparse.Namespace(
        config="missing.json", output_root=str(tmp_path / "out"), run_id="syn-err",
        fake_result="", dry_run=True, json_out="", timeout_sec=30, return_series_output_dir="", **kwargs,
    ))
    assert res.ok is False and res.exit_code == runner.EXIT_PRECONDITION == 2 and res.reason == expected_reason


def test_p4_merge_causality_config_resolves_relative_paths(tmp_path: Path) -> None:
    """P4: relative config paths resolve against config_path.parent (matching template)."""
    cfg_dir = tmp_path / "configs" / "nested"; cfg_dir.mkdir(parents=True)
    for name in ("alpha.py", "slot.yaml", "market.duckdb"):
        (cfg_dir / name).write_text("", encoding="utf-8")
    cfg_path = cfg_dir / "causal.json"
    cfg_path.write_text(json.dumps({
        "factor_file": "alpha.py", "slot_config": "slot.yaml", "duckdb_path": "market.duckdb",
        "view": "ETH", "instruments": ["AAPL", "MSFT"],
        "time_series_analysis": {"analysis_mode": "time_series", "frequency": "60min", "view": "RTH"},
    }), encoding="utf-8")
    merged = contracts.merge_causality_config(str(cfg_path), {"factor": None, "slot": None, "slot_db": None, "view": None, "start_date": "2025-01-01"})
    assert (merged["factor"], merged["slot"], merged["slot_db"]) == tuple(str((cfg_dir / n).resolve()) for n in ("alpha.py", "slot.yaml", "market.duckdb"))
    assert (merged["analysis_mode"], merged["frequency"], merged["view"], merged["start_date"], merged["instruments"]) == ("time_series", "60min", "RTH", "2025-01-01", "AAPL,MSFT")
    assert contracts.VerifyFactorCausalityInput.model_validate(merged).view == "RTH"
    cfg_local = cfg_dir / "local_slot.json"; cfg_local.write_text(json.dumps({"slot": "jq_ashare_local"}), encoding="utf-8")
    assert contracts.merge_causality_config(str(cfg_local))["slot"] == "jq_ashare_local"
    cfg_pools = cfg_dir / "pools_cfg.json"; (cfg_dir / "pools.json").write_text('{"2026-01-05":["A"]}', encoding="utf-8")
    cfg_pools.write_text(json.dumps({"period_pools_json": "pools.json"}), encoding="utf-8")
    assert contracts.merge_causality_config(str(cfg_pools))["period_pools_json"] == str((cfg_dir / "pools.json").resolve())
    with pytest.raises(ValueError, match="empty"): contracts.merge_causality_config("   ")
    bad_cfg = cfg_dir / "bad.json"; bad_cfg.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"): contracts.merge_causality_config(str(bad_cfg))


def test_p5_json_schemas_match_argparse_required_fields() -> None:
    """P5: json_schemas() exports valid JSON Schemas matching argparse required flags."""
    schemas = contracts.json_schemas()
    assert set(schemas) == set(COMMANDS)
    for command, schema in schemas.items():
        decoded = json.loads(json.dumps(schema))
        Draft202012Validator.check_schema(decoded)
        expected_dests, expected_required = _collect_dests_and_required(command)
        assert decoded["type"] == "object" and set(decoded["properties"]) == expected_dests and set(decoded.get("required", ())) == expected_required


def test_market_db_schema_requires_options_by_action() -> None:
    schema = contracts.json_schemas()["market-db"]
    Draft202012Validator.check_schema(schema)
    v = Draft202012Validator(schema)
    for valid in (
        {"market_db_action": "show", "db": "market.duckdb"},
        {"market_db_action": "show", "db": "market.duckdb", "market_db": None, "profile": None},
        {"market_db_action": "show", "market_db": "db_id"},
        {"market_db_action": "init", "db": "market.duckdb", "profile": "profile.yaml"},
        {"market_db_action": "migrate-profile", "db": "market.duckdb", "profile": "profile.yaml"},
        {"market_db_action": "adopt", "db": "market.duckdb", "profile": "profile.yaml", "sidecar": True},
        {"market_db_action": "adopt", "db": "market.duckdb", "profile": "profile.yaml", "embed": True},
    ): assert v.is_valid(valid), valid
    for invalid in (
        {"market_db_action": "show"},
        {"market_db_action": "show", "db": "market.duckdb", "market_db": "db_id"},
        {"market_db_action": "show", "db": "market.duckdb", "profile": "profile.yaml"},
        {"market_db_action": "init"},
        {"market_db_action": "init", "db": "market.duckdb", "profile": "profile.yaml", "market_db": "db_id"},
        {"market_db_action": "migrate-profile", "db": "market.duckdb"},
        {"market_db_action": "adopt", "db": "market.duckdb", "profile": "profile.yaml"},
        {"market_db_action": "adopt", "db": "market.duckdb", "profile": "profile.yaml", "sidecar": False},
        {"market_db_action": "adopt", "db": "market.duckdb", "profile": "profile.yaml", "embed": False},
        {"market_db_action": "adopt", "db": "market.duckdb", "profile": "profile.yaml", "sidecar": True, "embed": True},
        {"market_db_action": "show", "db": "market.duckdb", "sidecar": True},
        {"market_db_action": "show", "db": "market.duckdb", "embed": True},
        {"market_db_action": "init", "db": "market.duckdb", "profile": "profile.yaml", "sidecar": True},
        {"market_db_action": "init", "db": "market.duckdb", "profile": "profile.yaml", "embed": True},
        {"market_db_action": "migrate-profile", "db": "market.duckdb", "profile": "profile.yaml", "sidecar": True},
        {"market_db_action": "migrate-profile", "db": "market.duckdb", "profile": "profile.yaml", "embed": True},
    ): assert not v.is_valid(invalid), invalid


@pytest.mark.parametrize(("command", "payload", "expected_valid"), [
    # / Opus B3: factor-synthesis cross-field rules (C1/C2)
    ("factor-synthesis", {"confirm_trial": "t0"}, False),
    ("factor-synthesis", {"confirm_backend": None, "confirm_trial": "t0"}, False),
    ("factor-synthesis", {"confirm_backend": "nautilus", "confirm_trial": ""}, False),
    ("factor-synthesis", {"confirm_backend": "nautilus", "confirm_trial": "   "}, False),
    ("factor-synthesis", {"confirm_backend": "nautilus", "executor": "colab"}, False),
    ("factor-synthesis", {"confirm_backend": "nautilus", "confirm_trial": "t0", "executor": "colab"}, False),
    ("factor-synthesis", {}, True),
    ("factor-synthesis", {"confirm_trial": None, "executor": "colab"}, True),
    ("factor-synthesis", {"confirm_backend": "nautilus", "confirm_trial": "t0", "executor": "local"}, True),
    ("factor-synthesis", {"confirm_backend": "nautilus", "executor": "local"}, True),
    ("factor-synthesis", {"confirm_backend": "nautilus", "confirm_trial": " t0 "}, True),
    # / Opus B3: export-strategy cross-field rules (C3/C4)
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "target_positions": "p.csv"}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "current_positions": "c.csv"}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "target_positions": " "}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "market_db": "db"}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "market_db": ""}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "slot": "s"}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "slot": ""}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "signal_export", "factor_file": ["f.py"]}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "signal_export", "requirements": "r.txt"}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "signal_export", "factor_file": ["f.py"], "requirements": "r.txt"}, False),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "factor_file": ["f.py"], "requirements": "r.txt"}, True),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "target_positions": "", "current_positions": "", "market_db": None, "slot": None}, True),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "signal_export", "target_positions": "p.csv", "market_db": "db"}, True),
    ("export-strategy", {"bundle_dir": "b", "output_dir": "o", "target": "signal_export", "factor_file": [], "requirements": ""}, True),
    # / Gemini N2: market-db sidecar/embed restrictions (C5 / NERE-3300)
    ("market-db", {"market_db_action": "show", "db": "m.duckdb", "sidecar": True}, False),
    ("market-db", {"market_db_action": "show", "db": "m.duckdb", "embed": True}, False),
    ("market-db", {"market_db_action": "init", "db": "m.duckdb", "profile": "p.yaml", "sidecar": True}, False),
    ("market-db", {"market_db_action": "init", "db": "m.duckdb", "profile": "p.yaml", "embed": True}, False),
    ("market-db", {"market_db_action": "migrate-profile", "db": "m.duckdb", "profile": "p.yaml", "sidecar": True}, False),
    ("market-db", {"market_db_action": "migrate-profile", "db": "m.duckdb", "profile": "p.yaml", "embed": True}, False),
    ("market-db", {"market_db_action": "adopt", "db": "m.duckdb", "profile": "p.yaml", "sidecar": True, "embed": True}, False),
    ("market-db", {"market_db_action": "show", "db": "m.duckdb", "sidecar": False}, True),
    ("market-db", {"market_db_action": "init", "db": "m.duckdb", "profile": "p.yaml", "sidecar": False}, True),
    ("market-db", {"market_db_action": "adopt", "db": "m.duckdb", "profile": "p.yaml", "sidecar": True}, True),
    ("market-db", {"market_db_action": "adopt", "db": "m.duckdb", "profile": "p.yaml", "embed": True}, True),
])
def test_cross_field_schema_matches_model(command: str, payload: dict[str, object], expected_valid: bool) -> None:
    """Draft 2020-12 JSON Schema matches Pydantic cross-field validation (CB-7 / N2)."""
    schema = contracts.json_schemas()[command]
    Draft202012Validator.check_schema(schema)
    assert Draft202012Validator(schema).is_valid(payload) is expected_valid
    model = contracts.COMMAND_MODELS[command]
    if expected_valid:
        model.model_validate(payload)
    else:
        with pytest.raises(ValidationError):
            model.model_validate(payload)


@pytest.mark.parametrize(("trial", "expected"), [
    ("\u0085", False), ("\u001c", False), ("\ufeff", True), (" t0 ", True),
])
def test_confirm_trial_whitespace_schema_parity(trial: str, expected: bool) -> None:
    """Exported confirm_trial pattern matches Python str.strip() across regex engines (B1)."""
    payload = {"confirm_backend": "nautilus", "confirm_trial": trial}
    if expected:
        contracts.FactorSynthesisInput.model_validate(payload)
    else:
        with pytest.raises(ValidationError, match="non-empty trial_id"):
            contracts.FactorSynthesisInput.model_validate(payload)
    schema = contracts.json_schemas()["factor-synthesis"]
    assert Draft202012Validator(schema).is_valid(payload) is expected
    pattern = schema["allOf"][0]["then"]["properties"]["confirm_trial"]["pattern"]
    assert bool(re.search(pattern, trial, flags=re.ASCII)) is expected


def test_opus_b3_schema_assertions_and_market_db_sidecar_message() -> None:
    """Verbatim Opus B3 assertions plus non-adopt sidecar error text."""
    schemas = contracts.json_schemas()
    assert not Draft202012Validator(schemas["factor-synthesis"]).is_valid({"confirm_trial": "t0"})
    assert not Draft202012Validator(schemas["export-strategy"]).is_valid(
        {"bundle_dir": "b", "output_dir": "o", "target": "jq_cloud", "target_positions": "p.csv"}
    )
    for action, extra in (
        ("show", {"db": "m.duckdb"}),
        ("init", {"db": "m.duckdb", "profile": "p.yaml"}),
        ("migrate-profile", {"db": "m.duckdb", "profile": "p.yaml"}),
    ):
        with pytest.raises(ValidationError, match=f"market-db {action} does not accept --sidecar"):
            contracts.MarketDbInput.model_validate({"market_db_action": action, **extra, "sidecar": True})
        with pytest.raises(ValidationError, match=f"market-db {action} does not accept --embed"):
            contracts.MarketDbInput.model_validate({"market_db_action": action, **extra, "embed": True})


def test_p6_cli_help_cold_start_does_not_import_pydantic() -> None:
    """P6: cold-starting cli --help must not import pydantic or contracts."""
    script = (
        "import sys\nfrom tools.agent_harness import cli\n"
        "try:\n    cli.main(['--help'])\nexcept SystemExit as exc:\n    assert exc.code == 0\n"
        "assert 'pydantic' not in sys.modules\nassert 'tools.agent_harness.contracts' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_handler_validation_rejects_invalid_direct_namespace(tmp_path: Path) -> None:
    """Direct handler calls with invalid types/missing required fields fail with rc=2."""
    cg_res = cli._handle_verify_factor_causality(argparse.Namespace(view="INVALID", output_root=str(tmp_path / "cg"), run_id="bad"))
    assert cg_res.exit_code == runner.EXIT_PRECONDITION == 2 and cg_res.reason == "causal_gate_precondition_failed"
    gate_payload, gate_rc = gates_handler.handle_gate_evaluate(argparse.Namespace(output_root=str(tmp_path / "gate"), run_id="bad", dry_run=True))
    assert gate_rc == runner.EXIT_PRECONDITION == 2 and gate_payload["metrics"]["error_code"] == "GATE_REQUEST_INVALID"
    with pytest.raises(ValidationError): contracts.MarketDbInput.model_validate({"market_db_action": "adopt", "db": "a", "profile": "p"})
    with pytest.raises(ValidationError): contracts.MarketDbInput.model_validate({"market_db_action": "show", "db": "a", "profile": "p"})


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nere3278_cli_emit_json_rejects_non_finite_values(bad_value: float) -> None:
    """NERE-3278: tools/agent_harness/cli._emit_json enforces allow_nan=False for all payloads."""
    with pytest.raises(ValueError):
        cli._emit_json({"metrics": {"score": bad_value}}, exit_code=0)
    with pytest.raises(ValueError, match="allow_nan=True"):
        cli._emit_json({"ok": True}, exit_code=0, allow_nan=True)


@pytest.mark.parametrize("raw,expected", [("3", 3.0), ("3.5", 3.5), ("full", "full")])
def test_gate_window_cli_and_config_parity(tmp_path, capsys, raw, expected):
    from tools.agent_harness.result_content import resolve_effective_analysis_config
    from utils.config.analysis import parse_analysis_config_dict

    key = "causal_gate_window_years"
    cfg = {"database": {"duckdb_path": "unused.duckdb"}, "analysis_settings": {key: raw}}
    assert parse_analysis_config_dict(cfg)[1][key] == expected
    assert resolve_effective_analysis_config(cfg, default_config={})[key] == expected
    path = tmp_path / "daily.json"
    path.write_text(json.dumps({**cfg, "analysis_settings": {key: 1}}))
    for command in ("verify-factor-causality", "single-factor-analysis", "time-series-analysis"):
        extra = {
            "verify-factor-causality": [],
            "single-factor-analysis": ["--config", str(path)],
            "time-series-analysis": ["--analysis-mode", "time_series"],
        }[command]
        rc = cli.main([command, "--dry-run", "--output-root", str(tmp_path / "out"),
                       "--causal-gate-window-years", raw, *extra])
        result = json.loads(capsys.readouterr().out)
        assert rc == 0 and result["metrics"][key] == expected, result
        if command != "time-series-analysis":
            argv = result["command"]["argv"]
            assert argv[argv.index("--causal-gate-window-years") + 1] == str(expected)


@pytest.mark.parametrize("bad", [0, -2, True, float("nan"), float("inf"), "3y", ""])
def test_gate_window_invalid_rejected_before_execution(tmp_path, capsys, bad):
    from backtest_and_analysis.analysis_runner.daily_evaluation import _run_causal_gate_for_factor
    from tools import mcp_server
    from tools.agent_harness.result_content import resolve_effective_analysis_config

    key = "causal_gate_window_years"
    cfg = {key: bad}
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=key):
        contracts.VerifyFactorCausalityInput.model_validate(cfg)
    with pytest.raises(ValueError, match=key):
        contracts.merge_causality_config(str(path))
    with pytest.raises(ValueError, match=key):
        resolve_effective_analysis_config(cfg, default_config={})
    with pytest.raises(ValueError, match=key):
        _run_causal_gate_for_factor(object(), cfg)
    for kwargs in (cfg, {"config_path": str(path)}):
        assert mcp_server.verify_factor_causality(dry_run=True, **kwargs)["exit_code"] == 2
    for command in ("verify-factor-causality", "single-factor-analysis", "time-series-analysis"):
        rc = cli.main([command, "--dry-run", "--output-root", str(tmp_path / "out"),
                       "--causal-gate-window-years", str(bad)])
        result = json.loads(capsys.readouterr().out)
        assert rc == runner.EXIT_PRECONDITION and key in json.dumps(result), result


def test_gate_window_yaml_and_cli_precedence(tmp_path):
    import yaml
    from tools.agent_harness.result_content import resolve_effective_analysis_config

    path = tmp_path / "pipeline.yaml"
    key = "causal_gate_window_years"
    cfg = {
        "database": {"price_table": "px", "factor_table": "fx", "fundamental_table": "fd"},
        "results_database": {"duckdb_path": "out.duckdb", "output_table": "res", "monthly_output_table": "mres"},
        "analysis_period": {"start_date": "2024-01-02", "end_date": "2024-01-12"},
        "analysis_settings": {"factor_dir": "factors", key: "3.5"},
        "dynamic_pools": {"main": {"enabled": True}},
    }
    path.write_text(yaml.safe_dump(cfg))
    assert resolve_effective_analysis_config(config_path=path, default_config={})[key] == 3.5
    assert resolve_effective_analysis_config(config_path=path, default_config={}, **{key: "full"})[key] == "full"
    for bad in (True, -1, "full"):
        path.write_text(yaml.safe_dump({**cfg, key: bad}))
        with pytest.raises(ValueError, match=key):
            resolve_effective_analysis_config(config_path=path, default_config={})


@pytest.mark.parametrize("override,expected", [("full", "full"), ("3.5", 3.5), (None, 2.0)])
def test_gate_window_remote_round_trip(tmp_path, override, expected):
    from examples.synthetic_bars import write_demo_bars
    from tools.agent_harness.handlers.remote import _build_remote_plan
    from tools.agent_harness.handlers.time_series import _build_ts_effective_config

    key = "causal_gate_window_years"
    path = tmp_path / "input.json"
    raw = write_demo_bars(tmp_path / "bars.csv")
    path.write_text(json.dumps({**raw, "analysis_settings": {key: 2, "n_quantiles": 5}}))
    parser = build_parser()
    command = ["time-series-analysis", "--config", str(path)]
    flags = ["--causal-gate-window-years", override] if override else []
    plan = _build_remote_plan(parser.parse_args(command + flags), tmp_path / "snapshot", out_dir=tmp_path / "out")
    packed = plan[6]["tools/_remote_inputs/config.json"]
    assert json.loads(packed)["analysis_settings"] == {"n_quantiles": 5}
    path.write_bytes(packed)
    _, config, error, _ = _build_ts_effective_config(parser.parse_args(command))
    assert error is None and config[key] == expected


@pytest.mark.parametrize("outer,inner,expected", [(0, "full", None), (3, False, None), (3, "full", "full")])
def test_gate_window_nested_override(tmp_path, capsys, outer, inner, expected):
    from tools import mcp_server

    key = "causal_gate_window_years"
    path = tmp_path / "input.json"
    path.write_text(json.dumps({
        key: outer, "time_series_analysis": {"analysis_mode": "time_series", key: inner},
    }))
    rc = cli.main(["time-series-analysis", "--config", str(path), "--dry-run",
                   "--output-root", str(tmp_path / "cli")])
    result = json.loads(capsys.readouterr().out)
    if expected is None:
        mcp = mcp_server.verify_factor_causality(
            config_path=str(path), dry_run=True, output_root=str(tmp_path / "mcp"),
        )
        assert (rc, mcp["exit_code"]) == (2, 2)
    else:
        assert rc == 0 and result["metrics"][key] == expected


@pytest.mark.parametrize("raw", ["0", "3.5", "full", None])
def test_market_db_runner_gate_window(monkeypatch, raw):
    from run_analysis_main import cli_main

    forwarded = []

    def dispatch(argv):
        forwarded.extend(argv)
        return 0

    monkeypatch.setattr(cli, "main", dispatch)
    flag = "--causal-gate-window-years"
    with pytest.raises(SystemExit) as exc:
        cli_main(["--config", "slot.json", "--market-db", "fixture", "--dry-run",
                  *([flag, raw] if raw is not None else [])])
    assert exc.value.code == 0
    if raw is None:
        assert flag not in forwarded
    else:
        assert forwarded[forwarded.index(flag) + 1] == raw


@pytest.mark.parametrize("drawdown", [-1.2, -1.0])
def test_bundle_performance_accepts_recorded_bankruptcy(tmp_path, drawdown):
    from dataclasses import replace
    from factor_synthesis.orchestration.bundle_emitter import _performance_summary
    from factor_synthesis.strategy_bundle import StrategyBundleError, load_strategy_bundle

    bundle, sources = _make_sample_strategy_bundle(tmp_path)
    status = dict(status="undefined", reason="nonpositive_futures_nav", n_obs=2,
                  basis={"freq": "1D", "year_freq": "240D"})
    row = dict(bundle.performance_summary, annual_return=None, calmar_ratio=None,
               total_return=-0.4, max_drawdown=drawdown, metric_status={"calmar_ratio": status})
    summary = _performance_summary(row)
    with pytest.raises(StrategyBundleError, match="bundle_hash mismatch"):
        replace(bundle, performance_summary=summary)
    result = replace(bundle, performance_summary=summary, bundle_hash="")
    assert result.performance_summary["annual_return"] is None
    assert result.performance_summary["max_drawdown"] == drawdown
    path = write_strategy_bundle(result, tmp_path / "bundle", source_files=sources)
    assert load_strategy_bundle(path).performance_summary == result.performance_summary

    for invalid in (
        {k: v for k, v in row.items() if k != "annual_return"},
        dict(row, metric_status={}),
        dict(row, metric_status={"calmar_ratio": dict(status, reason="zero_drawdown")}),
        dict(row, max_drawdown=-0.99),
        dict(row, calmar_ratio=0.0),
        dict(row, annual_turnover=None),
    ):
        with pytest.raises(StrategyBundleError, match="performance_summary"):
            replace(bundle, performance_summary=invalid, bundle_hash="")
