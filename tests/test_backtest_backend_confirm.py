"""Spec-First tests for `factor-synthesis --confirm-backend nautilus` (S11b)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pytest

from slots.cn_futures import build_cn_futures_slot
from tests import test_backtest_backend_nautilus_adapter as s9a
from tests import test_backtest_backend_nautilus_runner as s9b
from tools.agent_harness import parser as harness_parser, run_result, runner as harness_runner
from tools.agent_harness.handlers import backtest as bt_handler, deploy as deploy_handler, remote as remote_handler, synthesis as syn_handler
from tools.agent_harness.runner import HarnessResult
from tools.backtest_backends import env as env_mod
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import TABLE_SCHEMAS, read_execution_record, write_execution_record
from utils.market_db import init_market_db

_base = s9b._base


@pytest.fixture(scope="module")
def dual_fixture(tmp_path_factory: pytest.TempPathFactory, _base: tuple[Any, Any, Path]) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("confirm_dual")
    prof, _, b1h = _base
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    day = days[0]
    ts = s9b._seg_start(_base, day, 0)
    db = root / "market.duckdb"
    init_market_db(db, prof)
    with duckdb.connect(str(db)) as c:
        c.execute("CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
        c.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            s9b._bar(s9b._seg_start(_base, d, 0), "RB2605.SHFE", 3000.0, close)
            for d, close in zip(days, [3000.0, 3000.0, 3100.0])
        ])
        c.execute(
            "CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, 'futures' AS asset_class, "
            "'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, 'SHFE_Day' AS rth_reference_calendar, 'RB' AS product_root, "
            "10.0 AS point_value, '2026-05' AS contract_expiry, '2026-05' AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions FROM market_bars"
        )
        slot = build_cn_futures_slot(c, product_root="RB", start=day, end=days[-1], slot_id="cn_futures_rb", currency="CNY", view="ETH")
        register_entry(c, CatalogEntry("1h", "market_bars", calendar_hash=slot.calendar.calendar_hash))
    prov = {"provider": "cn_futures"}
    slot_cfg = {
        "schema_version": 1, "slot_id": slot.slot_id,
        "calendar": {**prov, "options": {"start": day, "end": days[-1]}},
        "bar_feed": {**prov, "options": {"product_root": "RB"}},
        "universe": prov, "aux_features": prov, "microstructure": prov,
        "execution_profile": dataclasses.asdict(slot.microstructure.execution_profile),
    }
    slot_file = root / "slot.json"
    slot_file.write_text(json.dumps(slot_cfg), encoding="utf-8")
    t2_dir, t1_dir = root / "bundles" / "t2", root / "bundles" / "t1"
    identity = {"slot_id": slot.slot_id, "calendar_hash": slot.calendar.calendar_hash}
    b2 = s9b._write_bundle_variant(b1h, t2_dir, strategy_id="demo__t2", **identity)
    b1 = s9b._write_bundle_variant(b1h, t1_dir, strategy_id="demo__t1", **identity)
    tp_t2, tp_t1 = root / "t2.target_positions.parquet", root / "t1.target_positions.parquet"
    pd.DataFrame([s9b._sig(ts, 0.30, "RB2605.SHFE", day)]).to_parquet(tp_t2, index=False)
    pd.DataFrame([s9b._sig(ts, 0.05, "RB2605.SHFE", day)]).to_parquet(tp_t1, index=False)
    rules_path = root / "rb_rules.json"
    s9a._write_rules(rules_path, fee_open=0.0)
    cfg_path = root / "synthesis.json"
    cfg_path.write_text(json.dumps({
        "factor_values_store": str(root / "fstore"),
        "backtest": {"fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 1_000_000.0, "rules_path": str(rules_path), "initial_prev_close": {"RB2605.SHFE": 3000.0}},
    }, sort_keys=True), encoding="utf-8")
    bindings = {"market_dbs": {prof.db_id: str(db)}}
    empty_tables = {
        name: pa.Table.from_pylist([], schema=schema)
        for name, schema in TABLE_SCHEMAS.items() if name != "equity"
    }
    trial_records = {}
    for trial, trial_days in (("t2", days), ("t1", days[:1])):
        trial_records[trial] = str(write_execution_record(
            root / f"{trial}.record", **empty_tables, backend_id="vectorbt_native", backend_version="test",
            bundle_hash="a" * 64, signal_file_sha256="b" * 64,
            snapshot_manifest_sha256="c" * 64, backend_config_sha256="d" * 64,
            equity=pa.table({
                "timestamp_utc": [slot.calendar.session_on(d, "ETH").segments[-1][1] for d in trial_days],
                "session_date": trial_days, "equity": [1_000_000.0, 1_000_000.0, 1_010_000.0][:len(trial_days)],
                "pnl": [0.0, 0.0, 10_000.0][:len(trial_days)],
            }, schema=TABLE_SCHEMAS["equity"]),
        ))
    return dict(
        root=root, prof=prof, db=db, slot_file=slot_file, slot=slot, days=days, trial_records=trial_records,
        t2_dir=t2_dir, t1_dir=t1_dir, b2=b2, b1=b1, tp_t2=tp_t2, tp_t1=tp_t1,
        cfg_path=cfg_path, bindings=bindings,
    )


def _stub_synthesis_subprocess(
    monkeypatch: pytest.MonkeyPatch, fx: dict[str, Any], *, seen_cmds: list[list[str]], seen_shas: list[str],
    backtest_runs_override: list[dict[str, Any]] | None = None,
) -> None:
    def _fake_run(**kw: Any) -> HarnessResult:
        cmd = list(kw["command"])
        seen_cmds.append(cmd)
        cfg_idx = cmd.index("--config") + 1
        seen_shas.append(run_result.config_sha256(Path(cmd[cfg_idx])))
        emitted = "--emit-target-positions" in cmd
        # Put rejected t1 LAST (and as strategy_bundle pointer) to catch any [-1] / pointer bug.
        t2_entry = {"trial_id": "t2", "bundle_dir": str(fx["t2_dir"]), "bundle_hash": fx["b2"].bundle_hash}
        t1_entry = {"trial_id": "t1", "bundle_dir": str(fx["t1_dir"]), "bundle_hash": fx["b1"].bundle_hash}
        runs = backtest_runs_override if backtest_runs_override is not None else [
            {"trial_id": trial, **({
                "target_positions_path": str(fx[f"tp_{trial}"]), "execution_record_path": fx["trial_records"][trial],
            } if emitted else {})}
            for trial in ("t2", "t1")
        ]
        return harness_runner._success_result(
            action="factor-synthesis", mode="subprocess",
            output_dir=kw["output_dir"], run_id=kw["run_id"] or "run", command=cmd,
            started_at=kw["started_at"],
            metrics={"strategy_bundles": [t2_entry, t1_entry], "strategy_bundle": t1_entry, "backtest_runs": runs},
            artifacts=list(kw["artifacts"]),
        )
    monkeypatch.setattr(harness_runner, "_run_subprocess", _fake_run)


def _invoke(argv: list[str]) -> HarnessResult:
    args = harness_parser.build_parser().parse_args(["factor-synthesis", *argv])
    return syn_handler._handle_factor_synthesis(args)


@pytest.mark.slow
@pytest.mark.parametrize("truncate", [False, True], ids=["complete-equity", "short-equity"])
def test_ce1_ce2_selection_and_confirmation_equity_coverage(
    dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, truncate: bool,
) -> None:
    """Replay the only instruction across the selected trial's three sessions."""
    _skip_without_nautilus_env()
    fx = dual_fixture
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(fx["bindings"]))
    cmds, shas, seen_bt = [], [], []
    _stub_synthesis_subprocess(monkeypatch, fx, seen_cmds=cmds, seen_shas=shas)
    execute_backtest = bt_handler._handle_backtest
    executed = []

    def _observe_confirmation(bt_args: Any) -> HarnessResult:
        seen_bt.append((bt_args.start_date, bt_args.end_date))
        assert bt_args.backend == "nautilus"
        assert bt_args.strategy_ref is None and bt_args.strategy_params is None
        if truncate:
            bt_args.end_date = fx["days"][0]
        result = execute_backtest(bt_args)
        assert result.ok, result.error
        executed.append(result)
        return result

    monkeypatch.setattr(bt_handler, "_handle_backtest", _observe_confirmation)
    common = ["--config", str(fx["cfg_path"]), "--market-db", fx["prof"].db_id, "--slot-config", str(fx["slot_file"]), "--output-root", str(tmp_path / "out")]

    plain = _invoke([*common, "--run-id", "plain"])
    confirmed = _invoke([*common, "--run-id", "conf", "--confirm-backend", "nautilus", "--confirm-trial", "t2"])

    assert plain.ok and confirmed.ok
    assert "confirm_backtest" not in plain.metrics
    assert "--emit-target-positions" not in cmds[0] and "--emit-target-positions" in cmds[1]
    assert shas[0] == shas[1]
    assert plain.metrics["strategy_bundles"][0]["bundle_hash"] == confirmed.metrics["strategy_bundles"][0]["bundle_hash"]
    cb = confirmed.metrics["confirm_backtest"]
    assert cb["bundle_dir"] == str(fx["t2_dir"]) and cb["trial_id"] == "t2", json.dumps(cb)
    assert seen_bt == [(fx["days"][0], fx["days"][-1])]
    exported_target_rows = pd.read_parquet(Path(cb["signal_pack_dir"]) / "target_positions.parquet")
    assert exported_target_rows["target_weight"].tolist() == [0.30]
    assert exported_target_rows["instrument_id"].tolist() == ["RB2605.SHFE"]
    rec_path = next(a["path"] for a in executed[0].artifacts if a["artifact_type"] == "execution_record")
    equity = read_execution_record(rec_path).equity
    records = [a["path"] for a in confirmed.artifacts if a["artifact_type"] == "confirm_backtest_execution_record"]
    if truncate:
        assert equity["session_date"].to_pylist() == fx["days"][:1]
        assert cb["ok"] is False and cb["reason"] == "equity_coverage_mismatch"
        assert f"Equity coverage {fx['days'][0]}..{fx['days'][0]} (1 sessions)" in cb["error"]
        assert f"trial {fx['days'][0]}..{fx['days'][-1]} (3 sessions)" in cb["error"]
        assert not records
    else:
        assert cb["ok"] is True and records == [rec_path]
        assert equity["session_date"].to_pylist() == fx["days"]
        assert equity["equity"].to_pylist() == pytest.approx([1_000_000.0, 1_000_000.0, 1_010_000.0])


@pytest.mark.parametrize(
    ("extra", "runs_override", "expected_reason", "err_sub"),
    [
        ([], None, "confirm_trial_ambiguous", "multiple strategy_bundles"),
        (["--confirm-trial", "missing_id"], None, "confirm_trial_not_found", "missing_id"),
        (["--confirm-trial", "t2"], [{"trial_id": "t2", "target_positions_error": "no decision nav"}], "backend_failed", "no decision nav"),
        (["--confirm-trial", "t2"], [{"trial_id": "t2"}], "backend_failed", "target_positions_path"),
        (["--confirm-trial", "t2"], [{"trial_id": "t1"}], "backend_failed", "not found"),
    ],
)
def test_ce4_and_missing_target_positions_do_not_start_backend(
    dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    extra: list[str], runs_override: list[dict[str, Any]] | None, expected_reason: str, err_sub: str,
) -> None:
    """CE4 + missing target_positions: synthesis stays ok, confirm_backtest reports reason, backend never called."""
    fx = dual_fixture
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(fx["bindings"]))
    cmds, shas, bt_calls = [], [], []
    _stub_synthesis_subprocess(monkeypatch, fx, seen_cmds=cmds, seen_shas=shas, backtest_runs_override=runs_override)
    monkeypatch.setattr(bt_handler, "_handle_backtest", lambda a: bt_calls.append(a))
    res = _invoke([
        "--config", str(fx["cfg_path"]), "--market-db", fx["prof"].db_id, "--slot-config", str(fx["slot_file"]),
        "--output-root", str(tmp_path / "out"), "--run-id", expected_reason, "--confirm-backend", "nautilus", *extra,
    ])
    assert res.ok and not bt_calls
    cb = res.metrics["confirm_backtest"]
    assert cb["ok"] is False and cb["reason"] == expected_reason and err_sub in cb["error"]
    if expected_reason == "confirm_trial_ambiguous":
        assert set(cb["available_trial_ids"]) == {"t2", "t1"}


def test_confirm_missing_market_db_or_slot_and_ignores_strategy_bundle_pointer(tmp_path: Path) -> None:
    """Missing --market-db or slot reports backend_failed; strategy_bundle pointer is never read."""
    for mdb, slot, needle in [(None, "slot.json", "--market-db"), ("db1", "", "slot")]:
        res = SimpleNamespace(
            ok=True,
            metrics={
                "strategy_bundle": {"trial_id": "wrong", "bundle_dir": str(tmp_path / "wrong")},
                "strategy_bundles": [{"trial_id": "t2", "bundle_dir": str(tmp_path / "t2")}],
                "backtest_runs": [{"trial_id": "t2", "target_positions_path": str(tmp_path / "tp.parquet")}],
            },
            artifacts=[],
        )
        syn_handler._attach_confirm_backtest(
            res, confirm_backend="nautilus", output_dir=tmp_path, resolved_config_path=tmp_path / "missing.json",
            slot_arg=slot, market_db=mdb, timeout_sec=None,
        )
        assert res.ok and res.metrics["confirm_backtest"]["reason"] == "backend_failed" and needle in res.metrics["confirm_backtest"]["error"]


def test_ce5_confirm_failure_preserves_synthesis(
    dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE5 (Reviewer R1 #2): OverflowError on backtest.fee_rate=10**309 turns into backend_failed without breaking synthesis."""
    cfg = tmp_path / "synthesis.json"
    cfg.write_text(json.dumps({"backtest": {"fee_rate": 10**309}}), encoding="utf-8")
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **_: {})
    monkeypatch.setattr(deploy_handler, "_export", lambda *a, **kw: None)
    monkeypatch.setattr("factor_synthesis.strategy_bundle.verify_strategy_bundle", lambda *a, **kw: object())
    primary = {"trial_id": "selected", "bundle_dir": str(tmp_path / "selected")}
    result = SimpleNamespace(
        ok=True,
        metrics={
            "strategy_bundle": primary,
            "strategy_bundles": [primary],
            "backtest_runs": [{
                "trial_id": "selected", "target_positions_path": str(tmp_path / "tp.parquet"),
                "execution_record_path": dual_fixture["trial_records"]["t2"],
            }],
        },
        artifacts=[],
    )
    syn_handler._attach_confirm_backtest(
        result, confirm_backend="nautilus", output_dir=tmp_path,
        resolved_config_path=cfg, slot_arg=str(tmp_path / "slot.json"), market_db="rb_db", timeout_sec=None,
    )
    assert result.ok and result.metrics["strategy_bundle"] == primary
    assert result.metrics["confirm_backtest"]["ok"] is False
    assert result.metrics["confirm_backtest"]["reason"] == "backend_failed"
    assert "fee_rate" in result.metrics["confirm_backtest"]["error"]


@pytest.mark.parametrize(
    ("extra", "err_sub"),
    [
        (["--executor", "colab", "--confirm-backend", "nautilus"], "暂不支持 --executor colab"),
        (["--confirm-trial", "t2"], "--confirm-trial requires --confirm-backend"),
        (["--confirm-backend", "nautilus", "--confirm-trial", "   "], "non-empty"),
    ],
)
def test_ce6_cli_preflight_rejects_before_remote_dispatch_or_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], err_sub: str,
) -> None:
    """CE6 + standalone --confirm-trial: rejected before maybe_dispatch_remote and subprocess."""
    dispatched, spawned = [], []
    monkeypatch.setattr(remote_handler, "maybe_dispatch_remote", lambda a: dispatched.append(a))
    monkeypatch.setattr(harness_runner, "_run_subprocess", lambda **kw: spawned.append(kw))
    res = _invoke(["--output-root", str(tmp_path / "out"), "--run-id", "rej", *extra])
    assert res.ok is False and err_sub in res.error["message"] and not dispatched and not spawned


def test_ce3_missing_env_fast(dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CE3 (fast): missing Nautilus env keeps synthesis ok, reports backend_env_missing + repair_command, no uv/pip."""
    fx = dual_fixture
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(fx["bindings"]))
    monkeypatch.setattr(env_mod, "_resolve_env_base", lambda **_: (tmp_path / "empty_envs", False))
    _stub_synthesis_subprocess(monkeypatch, fx, seen_cmds=[], seen_shas=[])
    spawned: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: spawned.append(a))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: spawned.append(a))
    missing_env = _invoke([
        "--config", str(fx["cfg_path"]), "--market-db", fx["prof"].db_id, "--slot-config", str(fx["slot_file"]),
        "--output-root", str(tmp_path / "out"), "--run-id", "missing_env", "--confirm-backend", "nautilus", "--confirm-trial", "t2",
    ])
    cb = missing_env.metrics["confirm_backtest"]
    assert missing_env.ok and cb["ok"] is False and cb["reason"] == "backend_env_missing"
    assert cb.get("repair_command") and not spawned


@pytest.mark.slow
def test_confirm_pack_isolated_by_attempt(dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker #1 (Reviewer R1 #1): interleaved same-run_id confirms write to isolated attempt dirs."""
    fx = dual_fixture
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(fx["bindings"]))
    _stub_synthesis_subprocess(monkeypatch, fx, seen_cmds=[], seen_shas=[])
    args = ["--config", str(fx["cfg_path"]), "--market-db", fx["prof"].db_id,
            "--slot-config", str(fx["slot_file"]), "--output-root", str(tmp_path / "out"),
            "--run-id", "same_run", "--confirm-backend", "nautilus"]
    weights: list[Any] = []

    def read_pack(bt_args: Any) -> Any:
        if not weights:
            weights.append(None)
            _invoke([*args, "--confirm-trial", "t1"])
        pack = Path(bt_args.bundle)
        weights.append(pd.read_parquet(pack / "target_positions.parquet")["target_weight"].tolist())
        trial = "t1" if weights[-1] == [0.05] else "t2"
        return SimpleNamespace(ok=True, backend_version=None, status="succeeded",
                               reason="ok", output_dir=pack, metrics={}, artifacts=[
                                   {"artifact_type": "execution_record", "path": fx["trial_records"][trial]},
                               ])

    monkeypatch.setattr(bt_handler, "_handle_backtest", read_pack)
    first = _invoke([*args, "--confirm-trial", "t2"])
    assert first.metrics["confirm_backtest"]["trial_id"] == "t2"
    assert weights == [None, [0.05], [0.30]]
    assert any(a["artifact_type"] == "confirm_backtest_signal_pack" and a["trial_id"] == "t2" for a in first.artifacts)


def test_confirm_accepts_inline_slot(dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker #2 (Reviewer R1 #2): inline slot_config dict + slot_base_dir work for export & backtest."""
    fx = dual_fixture
    cfg = json.loads(fx["cfg_path"].read_text())
    cfg["slot_config"] = json.loads(fx["slot_file"].read_text())
    inline = tmp_path / "synthesis.json"
    inline.write_text(json.dumps(cfg))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(fx["bindings"]))
    monkeypatch.setattr(env_mod, "_resolve_env_base", lambda **_: (tmp_path / "empty", False))
    _stub_synthesis_subprocess(monkeypatch, fx, seen_cmds=[], seen_shas=[])
    result = _invoke(["--config", str(inline), "--market-db", fx["prof"].db_id,
                      "--output-root", str(tmp_path / "out"), "--confirm-backend",
                      "nautilus", "--confirm-trial", "t2"])
    cb = result.metrics["confirm_backtest"]
    assert result.ok and cb["reason"] == "backend_env_missing"
    assert pd.read_parquet(Path(cb["signal_pack_dir"]) / "target_positions.parquet")["target_weight"].tolist() == [0.30]


def test_confirm_preserves_synthesis_on_duckdb_error(dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker #3 (Reviewer R1 #3): duckdb.Error is converted to backend_failed without breaking synthesis."""
    fx = dual_fixture
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(fx["bindings"]))
    _stub_synthesis_subprocess(monkeypatch, fx, seen_cmds=[], seen_shas=[])

    def failed_query(*args: Any, **kwargs: Any) -> None:
        with duckdb.connect(":memory:") as conn:
            conn.execute("SELECT * FROM unavailable_bars")

    monkeypatch.setattr(deploy_handler, "_export", failed_query)
    res = _invoke(["--config", str(fx["cfg_path"]), "--market-db", fx["prof"].db_id,
                   "--slot-config", str(fx["slot_file"]), "--output-root", str(tmp_path / "out"),
                   "--confirm-backend", "nautilus", "--confirm-trial", "t2"])
    cb = res.metrics["confirm_backtest"]
    assert res.ok and cb["ok"] is False and cb["reason"] == "backend_failed"
    assert "unavailable_bars" in cb["error"]


def test_confirm_rejects_protected_readonly_output_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker #5: preflight rejection, valid confirm entry, and signal pack export refuse writing over bound read-only DBs/sidecars."""
    from utils.market_db.storage import market_db_sidecar_path

    other_db = tmp_path / "other_ro.duckdb"
    other_db.write_bytes(b"KEEP_ME")
    sidecar = market_db_sidecar_path(other_db)
    sidecar.write_bytes(b"KEEP_SC")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"other_db": str(other_db)}}))
    r_pre = _invoke(["--executor", "colab", "--confirm-backend", "nautilus", "--output-root", str(tmp_path / "out"), "--run-id", "c", "--json-out", str(other_db)])
    assert r_pre.ok is False and "rejected" in r_pre.error["message"] and other_db.read_bytes() == b"KEEP_ME"

    spawned: list[Any] = []
    monkeypatch.setattr(harness_runner, "_run_subprocess", lambda **kw: spawned.append(kw))
    r_valid = _invoke(["--confirm-backend", "nautilus", "--output-root", str(tmp_path / "out"), "--run-id", "v", "--json-out", str(sidecar)])
    assert r_valid.ok is False and r_valid.reason == "protected_output_path" and not spawned and sidecar.read_bytes() == b"KEEP_SC"

    exported: list[Any] = []
    monkeypatch.setattr(deploy_handler, "_export", lambda *a, **k: exported.append(a))
    primary = {"trial_id": "t2", "bundle_dir": str(tmp_path / "t2")}
    res = SimpleNamespace(ok=True, metrics={"strategy_bundles": [primary], "backtest_runs": [{"trial_id": "t2", "target_positions_path": str(tmp_path / "tp.parquet")}]}, artifacts=[])
    syn_handler._attach_confirm_backtest(
        res, confirm_backend="nautilus", output_dir=tmp_path, resolved_config_path=tmp_path / "missing.json",
        slot_arg=str(tmp_path / "slot.json"), market_db="other_db", timeout_sec=None,
    )
    assert res.ok and res.metrics["confirm_backtest"]["reason"] == "backend_failed" and "protected" in res.metrics["confirm_backtest"]["error"]
    assert not exported and other_db.read_bytes() == b"KEEP_ME"


@pytest.mark.parametrize(
    ("confirm", "with_market_db", "via_binding_output"),
    [(True, True, False), (True, False, False), (True, False, True), (False, True, False)],
    ids=["confirm-rejects", "confirm-no-market-db-rejects", "confirm-no-market-db-binding-output-rejects", "plain-unchanged"],
)
def test_confirm_checks_config_derived_result_db_against_all_bindings(
    dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    confirm: bool, with_market_db: bool, via_binding_output: bool,
) -> None:
    """CE1/CE2: confirm rejects database.local_db.duckdb_path targeting another bound RO DB; plain unchanged."""
    fx = dual_fixture
    other_db = tmp_path / "other_ro.duckdb"
    other_db.write_bytes(b"KEEP_OTHER")
    cfg = json.loads(fx["cfg_path"].read_text(encoding="utf-8"))
    cfg["database"] = {"local_db": {"duckdb_path": str(tmp_path / "safe_local.duckdb" if via_binding_output else other_db)}}
    cfg_path = tmp_path / "syn_other_db.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    bindings: dict[str, Any] = {"market_dbs": {**fx["bindings"]["market_dbs"], "other_db": str(other_db)}}
    if via_binding_output:
        bindings.update(input_backend="duckdb", input_db=str(tmp_path / "input.duckdb"), output_db=str(other_db))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(bindings))
    spawned: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: spawned.append(("popen", a)))
    monkeypatch.setattr(harness_runner, "_run_subprocess", lambda **kw: (
        spawned.append(("run", kw)) or harness_runner._success_result(
            action="factor-synthesis", mode="subprocess", output_dir=kw["output_dir"],
            run_id=kw["run_id"] or "r", command=list(kw["command"]), started_at=kw["started_at"],
            metrics={}, artifacts=list(kw["artifacts"]),
        )
    ))
    res = _invoke([
        "--config", str(cfg_path),
        *(["--market-db", fx["prof"].db_id, "--slot-config", str(fx["slot_file"])] if with_market_db else []),
        "--output-root", str(tmp_path / "out"), "--run-id", f"ce_{confirm}_{with_market_db}",
        *(["--confirm-backend", "nautilus", "--confirm-trial", "t2"] if confirm else []),
    ])
    assert other_db.read_bytes() == b"KEEP_OTHER"
    if confirm:
        assert res.ok is False and res.reason == "market_db_precondition_failed" and not spawned
    else:
        assert res.ok is True and len(spawned) == 1


@pytest.mark.slow
def test_ce1_ce3_real_nautilus_e2e_and_missing_env(
    dual_fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE1–CE3 (slow, Blocker #4): real run_factor_synthesis.py subprocess -> real deploy._export -> real Nautilus."""
    from tests.test_factor_base_slot_single_track import TurnoverFactor
    from utils.market_factor import MarketFactorValueStore

    fx = dual_fixture
    days = ["2025-12-31", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
    start_d, end_d = days[0], days[-1]
    db_dir, store_dir, ret_dir, cache_dir = (tmp_path / n for n in ("db", "store", "ret", "fcache"))
    db_dir.mkdir()
    db = db_dir / "real_market.duckdb"
    init_market_db(db, fx["prof"])
    closes = [100.0, 100.0, 102.0, 101.0, 103.0, 102.0]
    with duckdb.connect(str(db)) as c:
        c.execute("CREATE TABLE market_bars_1d (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, source VARCHAR, data_version VARCHAR)")
        c.execute(
            "CREATE TABLE instrument_metadata AS SELECT 'RB2605.SHFE' AS instrument_id, 'SHFE' AS exchange, 'futures' AS asset_class, "
            "'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, 'SHFE_Day' AS rth_reference_calendar, 'RB' AS product_root, "
            "10.0 AS point_value, '2026-05' AS contract_expiry, '2026-05' AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions"
        )
        c.execute(
            "CREATE TABLE futures_roll_schedule (product_root VARCHAR, effective_session_id VARCHAR, decision_session_id VARCHAR, "
            "from_contract VARCHAR, to_contract VARCHAR NOT NULL, rule VARCHAR, rule_params JSON, from_open_interest DOUBLE, "
            "to_open_interest DOUBLE, source_hash VARCHAR, version BIGINT, build_id VARCHAR, code_version VARCHAR, code_version_source VARCHAR)"
        )
        c.executemany("INSERT INTO futures_roll_schedule VALUES ('RB', ?, '2025-12-30', NULL, 'RB2605.SHFE', 'max_oi', '{}', NULL, 1000.0, '0', 1, 'b1', 'v1', 'test')", [(d,) for d in days])
        slot = build_cn_futures_slot(c, product_root="RB", start=start_d, end=end_d, slot_id="cn_futures_rb", currency="CNY", view="ETH")
        bars = [("RB2605.SHFE", slot.calendar.session_on(d, "ETH").segments[0][0], "1d", 100.0 if i == 0 else closes[i - 1], 105.0, 95.0, px, 500.0, "test", "v1") for i, (d, px) in enumerate(zip(days, closes))]
        c.executemany("INSERT INTO market_bars_1d VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", bars)
        register_entry(c, CatalogEntry("1d", "market_bars_1d", calendar_hash=slot.calendar.calendar_hash, bucket_strategy="session"))
    store = MarketFactorValueStore(store_dir)
    with duckdb.connect(str(db), read_only=True) as c_ro:
        rslot = build_cn_futures_slot(c_ro, product_root="RB", start=start_d, end=end_d, slot_id="cn_futures_rb", currency="CNY", view="ETH")
        fac = TurnoverFactor(c_ro, "turnover", start_d, end_d, stock_pool=["RB"], slot=rslot, analysis_mode="time_series", data_frequency="1d", cache_dir=str(cache_dir))
        assert not fac.get_factor_values(force_recalculate=True).empty
        fac.save_bar_factor_values(store)
    slot_cfg = json.loads(fx["slot_file"].read_text())
    slot_cfg["calendar"]["options"] = {"start": start_d, "end": end_d}
    slot_file = tmp_path / "slot.json"
    slot_file.write_text(json.dumps(slot_cfg), encoding="utf-8")
    rules_path = tmp_path / "rb_rules.json"
    s9a._write_rules(rules_path, fee_open=3.0)
    # t2 (+1.0 * turnover > 0) -> long; t1 (-1.0 * turnover < 0) -> short (t1 placed LAST).
    cfg = {
        "analysis_period": {"start_date": start_d, "end_date": end_d},
        "factor_groups": {"all": {"factors": ["turnover"]}},
        "synthesis_methods": {
            "t2": {"method": "weighted_sum", "factor_group": "all", "weights": {"turnover": 1.0}, "preprocess": {}},
            "t1": {"method": "weighted_sum", "factor_group": "all", "weights": {"turnover": -1.0}, "preprocess": {}},
        },
        "performance_evaluation": {
            "quantiles": 3, "ic_periods": [1, 2], "skip_alphalens_analysis": True,
            "top_k_strategy": {
                "enabled": True, "top_k": 1, "holding_period": 1, "rebalance_freq": "daily",
                "cost_rate": 0.0, "slippage": 0.0, "init_cash": 1_000_000.0, "allow_short": True,
                "enable_tday_filter": False, "execution_mode": "futures_contract",
                "futures_execution": {"margin_rate": 0.1, "roll_sizing": "same_lots"},
            },
        },
        "output_settings": {"composite_factor_prefix": "ce1"},
        "cache_settings": {"use_parquet_cache": False},
        "backtest": {"fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 1_000_000.0, "rules_path": str(rules_path), "initial_prev_close": {"RB2605.SHFE": 100.0}},
    }
    cfg_path = tmp_path / "synthesis.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    fixed_exec = "0" * 32
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {fx["prof"].db_id: str(db)}}))
    monkeypatch.setattr(syn_handler.uuid, "uuid4", lambda: SimpleNamespace(hex=fixed_exec))
    common = [
        "--config", str(cfg_path), "--market-db", fx["prof"].db_id, "--slot-config", str(slot_file),
        "--factor-values-store", str(store_dir), "--return-series-output-dir", str(ret_dir),
        "--run-id", "fixed_run", "--frequency", "1d",
    ]
    sha_before = run_result.config_sha256(cfg_path)
    plain = _invoke([*common, "--output-root", str(tmp_path / "out_plain")])
    assert plain.ok, (plain.reason, plain.error, plain.stderr_tail)
    bundles_p = plain.metrics["strategy_bundles"]
    assert bundles_p[-1]["synthesis_name"] == "t1"
    t2_tid = next(b["trial_id"] for b in bundles_p if b["synthesis_name"] == "t2")
    confirmed = _invoke([*common, "--output-root", str(tmp_path / "out_conf"), "--confirm-backend", "nautilus", "--confirm-trial", t2_tid])
    assert confirmed.ok and "confirm_backtest" not in plain.metrics
    cb = confirmed.metrics["confirm_backtest"]
    if cb["reason"] in ("backend_env_missing", "backend_env_mismatch"):
        pytest.skip(f"Nautilus env unavailable ({cb['reason']}): {cb.get('error')}; repair: {cb.get('repair_command')}")
    summary = json.loads((Path(cb["output_dir"]) / "summary.json").read_text()) if cb.get("output_dir") and (Path(cb["output_dir"]) / "summary.json").is_file() else {}
    assert cb["ok"] is True, json.dumps({"err": cb.get("error"), "stderr": summary.get("stderr_tail", "")})
    assert sha_before == run_result.config_sha256(cfg_path)
    t2_run = next(r for r in confirmed.metrics["backtest_runs"] if r["trial_id"] == t2_tid)
    t1_run = next(r for r in confirmed.metrics["backtest_runs"] if r["trial_id"] != t2_tid)
    emitted_t2, emitted_t1 = pd.read_parquet(t2_run["target_positions_path"]), pd.read_parquet(t1_run["target_positions_path"])
    exported = pd.read_parquet(Path(cb["signal_pack_dir"]) / "target_positions.parquet")
    stamp = pd.Timestamp("2026-01-05T01:00:00Z")
    for frame, weight in ((emitted_t2, 1.0), (emitted_t1, -1.0), (exported, 1.0)):
        at_anchor = (
            pd.to_datetime(frame["timestamp_utc"], utc=True).eq(stamp)
            & frame["session_id"].astype(str).eq("2026-01-05")
            & frame["instrument_id"].eq("RB2605.SHFE")
        )
        assert frame.loc[at_anchor, "target_weight"].tolist() == pytest.approx([weight])
    plain_t2 = next(b for b in bundles_p if b["trial_id"] == t2_tid)
    conf_t2 = next(b for b in confirmed.metrics["strategy_bundles"] if b["trial_id"] == t2_tid)
    assert plain_t2["bundle_hash"] == conf_t2["bundle_hash"] and cb["bundle_dir"] == conf_t2["bundle_dir"]
    assert emitted_t2["target_weight"].tolist() == pytest.approx([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]), emitted_t2["target_weight"].tolist()
    assert emitted_t1["target_weight"].tolist() == pytest.approx([0.0, -1.0, -1.0, -1.0, -1.0, -1.0]), emitted_t1["target_weight"].tolist()
    assert pd.to_datetime(exported["timestamp_utc"], utc=True).tolist() == pd.to_datetime(emitted_t2["timestamp_utc"], utc=True).tolist()
    assert exported["session_id"].astype(str).tolist() == emitted_t2["session_id"].astype(str).tolist() == days
    assert exported["instrument_id"].tolist() == emitted_t2["instrument_id"].tolist() == ["RB2605.SHFE"] * len(days)
    assert exported["target_weight"].tolist() == pytest.approx([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    rec_arts = [a for a in confirmed.artifacts if a["artifact_type"] == "confirm_backtest_execution_record"]
    assert len(rec_arts) == 1
    confirm_record = read_execution_record(rec_arts[0]["path"])
    trial_record = read_execution_record(t2_run["execution_record_path"])
    assert confirm_record.metadata.strategy_source_sha256 is None
    assert confirm_record.equity["session_date"].to_pylist() == trial_record.equity["session_date"].unique().to_pylist() == days

    monkeypatch.setattr(env_mod, "_resolve_env_base", lambda **_: (tmp_path / "empty_envs", False))
    _orig_popen = subprocess.Popen
    spawned: list[str] = []
    def _spy_popen(*a: Any, **kw: Any) -> Any:
        spawned.append(" ".join(map(str, a[0])) if a and isinstance(a[0], (list, tuple)) else str(a))
        return _orig_popen(*a, **kw)
    monkeypatch.setattr(subprocess, "Popen", _spy_popen)
    missing_env = _invoke([*common, "--output-root", str(tmp_path / "out_miss"), "--confirm-backend", "nautilus", "--confirm-trial", t2_tid])
    assert missing_env.ok and missing_env.metrics["confirm_backtest"]["reason"] == "backend_env_missing"
    assert len(spawned) == 1 and "run_factor_synthesis.py" in spawned[0], spawned


def _skip_without_nautilus_env() -> None:
    from tools.backtest_backends.env import check_env

    env = check_env("nautilus")
    if env.status != "ok":
        pytest.skip(f"Nautilus env unavailable: {env.detail}; repair: {env.repair_command}")
