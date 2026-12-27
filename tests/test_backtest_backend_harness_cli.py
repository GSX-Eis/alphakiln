"""Spec-First counterexample tests for Harness `backtest` and `backend-env`."""
from __future__ import annotations

import json, re, shutil, subprocess, sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb, pandas as pd, pyarrow.compute as pc, pyarrow.parquet as pq, pytest

from backtest_and_analysis.execution_record.metrics import compute_record_metrics
from factor_synthesis.strategy_bundle import BundleArtifactRef, load_strategy_bundle, sha256_file, write_strategy_bundle
from targets._contracts.normalization import DEPLOY_MANIFEST_FILENAME
from targets.signal_export import SignalExportTarget
from tests.test_backtest_backend_importer import BarSchedule, _S0, _S1, _S2, _build_env, _profile, _slot, _write_bundle
from tools.agent_harness import cli as harness_cli, runner as harness_runner
from tools.agent_harness.handlers import (
    _backtest_config as bt_cfg, _backtest_diagnostics as bt_diag, _backtest_executors as bt_exec, backtest as bt_handler,
)
from tools.backtest_backends import (
    BACKEND_REGISTRY, EnvCheckResult, ImportVerificationOptions, env_dir_for, repair_command_for,
    sha256_file as backend_sha256,
)
import tools.backtest_backends.env as env_mod
from tools.backtest_backends.launcher import FailureReason, LaunchResult
from tools.dashboard.portfolio_adapter import build_backtest_runs_payload
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import BackendId, read_execution_record
from utils.market_db import init_market_db

_HEX_C = "c" * 64


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    rc = harness_cli.main(argv)
    return rc, json.loads(capsys.readouterr().out)


@pytest.fixture()
def s8_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    env = _build_env(tmp_path / "base")
    v1_dir, v2_open_dir = tmp_path / "signal_pack_v1", tmp_path / "signal_pack_v2_open"
    open_sig_rows = [
        {
            "timestamp_utc": env["opens"][s].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session_id": s,
            "instrument_id": cid,
            "target_weight": 0.3,
        }
        for s, cid in ((_S0, "RB2505.SHFE"), (_S1, "RB2510.SHFE"), (_S2, "RB2510.SHFE"))
    ]
    SignalExportTarget().export(tmp_path / "base" / "bundle", v1_dir, target_positions=open_sig_rows)
    SignalExportTarget().export(
        tmp_path / "base" / "bundle", v2_open_dir, target_positions=open_sig_rows,
        market_db=env["db_path"], slot=env["slot"],
    )
    env["signal_v2"], env["signal_v1"] = v2_open_dir, v1_dir
    env["signal_sha"] = sha256_file(v2_open_dir / "target_positions.parquet")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])
    return env


class _FakeNautilusAdapter:
    backend_id, implemented = BackendId.NAUTILUS, True
    def __init__(self, lockfile: Path, runner_script: Path) -> None:
        self._lockfile, self._runner = lockfile, runner_script
    def lockfile_path(self) -> Path: return self._lockfile
    def runner_source_path(self) -> Path: return self._runner
    def prepare_job(self, job_dir: Path, run_spec: dict[str, Any], inputs: dict[str, Path]) -> None:
        (job_dir / "inputs.json").write_text(json.dumps({k: str(v) for k, v in inputs.items()}), encoding="utf-8")
    def build_command(self, env_dir: Path, job_dir: Path) -> list[str]:
        return [str(env_dir / "bin" / "python"), str(self._runner), "--job", str(job_dir)]


def _make_fake_env(adapter: _FakeNautilusAdapter, env_root: Path, *, recorded_sha: str | None = None) -> Path:
    lock_sha = backend_sha256(adapter.lockfile_path())
    target = env_dir_for(adapter.backend_id, lock_sha, env_root=env_root)
    (target / "bin").mkdir(parents=True, exist_ok=True)
    py_bin = target / "bin" / "python"
    py_bin.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8"); py_bin.chmod(0o755)
    (target / env_mod.ENV_META_FILENAME).write_text(json.dumps({"backend_id": adapter.backend_id.value, "lockfile_sha256": recorded_sha or lock_sha}), encoding="utf-8")
    return target


@pytest.mark.parametrize("case", ["missing", "mismatch"])
def test_ce1_nautilus_env_missing_or_mismatch_no_install(s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str) -> None:
    lockfile, rscript = tmp_path / "uv.lock", tmp_path / "runner.py"
    lockfile.write_text("version = 1\n", encoding="utf-8"); rscript.write_text("raise SystemExit(0)\n", encoding="utf-8")
    adapter, env_root = _FakeNautilusAdapter(lockfile, rscript), tmp_path / "envs"
    if case == "mismatch":
        _make_fake_env(adapter, env_root, recorded_sha=_HEX_C)
    monkeypatch.setitem(BACKEND_REGISTRY, BackendId.NAUTILUS, adapter)
    calls: list[Any] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: calls.append(("run", a)))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: calls.append(("Popen", a)))
    rc, payload = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus", "--env-root", str(env_root), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and payload["ok"] is False and payload["backend"] == "nautilus" and calls == []
    assert payload["summary"]["reason"] == ("backend_env_missing" if case == "missing" else "backend_env_mismatch")
    assert payload["metrics"]["repair_command"] == repair_command_for(BackendId.NAUTILUS)


def test_nautilus_unregistered_fails_closed_without_fallback(s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    called: list[Any] = []
    monkeypatch.delitem(BACKEND_REGISTRY, BackendId.NAUTILUS, raising=False)
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: called.append(kw))
    rc, payload = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus", "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and payload["ok"] is False and payload["backend"] == "nautilus" and called == []
    assert payload["summary"]["reason"] == "backend_failed" and "not registered" in payload["error"]["message"].lower()


def test_ce2_default_backend_and_cli_overrides_config(s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # S1: futures slot omitting --backend and config defaults to nautilus on dry-run.
    rc_dry, p_dry = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out_dry"), "--dry-run"], capsys)
    assert rc_dry == 0 and p_dry["ok"] is True and p_dry["backend"] == "nautilus" and p_dry["metrics"]["backend"] == "nautilus"

    # S4(a): explicit --backend vectorbt_native and config backend=vectorbt_native still work on futures slots.
    rc1, p1 = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "vectorbt_native", "--output-root", str(tmp_path / "out1")], capsys)
    assert rc1 == 0 and p1["ok"] is True and p1["backend"] == "vectorbt_native" and p1["backend_version"].startswith(("futures_contract:", "vectorbt:"))
    assert {"execution_record", "execution_loss_report", "execution_loss_deviations", "snapshot_manifest"} <= {a["artifact_type"] for a in p1["artifacts"]}
    assert p1["metrics"]["record_metrics"]["status"] == "ok" and p1["metrics"]["reconciliation"]["compared_count"] == 3
    cfg_vbt = tmp_path / "bt.yaml"
    cfg_vbt.write_text("backtest:\n  backend: vectorbt_native\n", encoding="utf-8")
    rc_cfg, p_cfg = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg_vbt), "--output-root", str(tmp_path / "out_cfg"), "--dry-run"], capsys)
    assert rc_cfg == 0 and p_cfg["ok"] is True and p_cfg["backend"] == "vectorbt_native" and p_cfg["metrics"]["backend"] == "vectorbt_native"

    # S4(b): CLI --backend vnpy overrides config backend=vectorbt_native and fails closed.
    native_calls: list[Any] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: native_calls.append(kw))
    rc2, p2 = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg_vbt), "--backend", "vnpy", "--output-root", str(tmp_path / "out2")], capsys)
    assert rc2 != 0 and p2["ok"] is False and p2["backend"] == "vnpy" and native_calls == []
    assert p2["summary"]["reason"] == "backend_failed" and "not implemented" in p2["error"]["message"].lower()

    # S4(c): CLI --backend vectorbt_native overrides config backend=nautilus.
    cfg_nau = tmp_path / "bt_nau.yaml"
    cfg_nau.write_text("backtest:\n  backend: nautilus\n", encoding="utf-8")
    rc3, p3 = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg_nau), "--backend", "vectorbt_native", "--output-root", str(tmp_path / "out3"), "--dry-run"], capsys)
    assert rc3 == 0 and p3["ok"] is True and p3["backend"] == "vectorbt_native" and p3["metrics"]["backend"] == "vectorbt_native"


def _make_equity_proxy_slot(futures_slot: Any) -> Any:
    return SimpleNamespace(
        slot_id="jq_ashare_local",
        slot_config_hash=futures_slot.slot_config_hash,
        calendar=futures_slot.calendar,
        adjustment_policy="none",
        market_db_profile=SimpleNamespace(asset_classes=("equity",), market_domain="cn_equity", currency="CNY"),
        bar_feed=SimpleNamespace(provider_kind="equity", view="ETH", frequency=None, bucket_strategy="segment_anchored"),
    )


@pytest.mark.parametrize("case", ["fake_env_ok", "env_missing"])
def test_futures_default_routes_to_nautilus_without_fallback(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str,
) -> None:
    """S2(a)/(b): futures slot omitting --backend routes to nautilus and never falls back to vectorbt_native."""
    lockfile, rscript = tmp_path / "uv.lock", tmp_path / "runner.py"
    lockfile.write_text("version = 1\n", encoding="utf-8")
    rscript.write_text("raise SystemExit(0)\n", encoding="utf-8")
    adapter, env_root = _FakeNautilusAdapter(lockfile, rscript), tmp_path / "envs"
    if case == "fake_env_ok":
        _make_fake_env(adapter, env_root)
    monkeypatch.setitem(BACKEND_REGISTRY, BackendId.NAUTILUS, adapter)
    native_calls: list[Any] = []
    launch_backends: list[BackendId] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: native_calls.append(kw))
    if case == "fake_env_ok":
        monkeypatch.setattr(
            bt_exec, "launch_backend",
            lambda adp, **kw: (launch_backends.append(adp.backend_id), LaunchResult(False, adp.backend_id, 2, failure_reason=FailureReason.BACKEND_FAILED, error="fake_stop"))[1],
        )
    rc, payload = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--env-root", str(env_root), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and payload["ok"] is False and payload["backend"] == "nautilus" and native_calls == []
    if case == "fake_env_ok":
        assert launch_backends == [BackendId.NAUTILUS] and payload["summary"]["reason"] == "backend_failed"
    else:
        assert launch_backends == [] and payload["summary"]["reason"] == "backend_env_missing"


def test_non_futures_slot_defaults_to_vectorbt_native(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """S3: non-futures slot omitting --backend defaults to vectorbt_native without checking Nautilus env."""
    equity_slot = _make_equity_proxy_slot(s8_env["slot"])
    assert not bt_cfg._is_futures_slot(equity_slot)
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: equity_slot)
    nautilus_calls: list[str] = []
    monkeypatch.setattr(bt_handler, "get_backend", lambda *a: (nautilus_calls.append("get_backend"), (_ for _ in ()).throw(AssertionError("get_backend must not run"))))
    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: (nautilus_calls.append("check_env"), (_ for _ in ()).throw(AssertionError("check_env must not run"))))
    rc_dry, p_dry = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out_dry"), "--dry-run"], capsys)
    assert rc_dry == 0 and p_dry["backend"] == "vectorbt_native" and p_dry["metrics"]["backend"] == "vectorbt_native" and nautilus_calls == []
    monkeypatch.setattr(bt_handler, "export_backtest_snapshot", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("reached_vbt_snapshot")))
    rc_run, p_run = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out_run")], capsys)
    assert rc_run != 0 and p_run["backend"] == "vectorbt_native" and "reached_vbt_snapshot" in p_run["error"]["message"] and nautilus_calls == []


@pytest.mark.parametrize("bt_cfg,match", [
    ({"fee_rate": 0.0001}, "rules_path"),
    ({"futures_execution": {"lot_rounding": "nearest"}}, "lot_rounding"),
    ({"futures_execution": {"execution_mode": "nominal_weight"}}, "execution_mode"),
    ({"futures_execution": {"margin_rate": 0.5}}, "margin_rate"),
])
def test_futures_default_nautilus_preflight_blocks_invalid_configs(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    bt_cfg: dict[str, Any], match: str,
) -> None:
    """S5: futures slot omitting --backend enforces identical Nautilus pre-launch gates."""
    rules = _write_rb_rules(tmp_path / "rb_rules.json")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), **bt_cfg}}), encoding="utf-8")
    native_calls: list[Any] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: native_calls.append(kw))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: native_calls.append(a))
    out_root = tmp_path / "out"
    rc, res = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(out_root)], capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and res["ok"] is False
    assert res["summary"]["reason"] == "backend_failed" and res["backend"] == "nautilus"
    assert match in res["error"]["message"] and native_calls == [] and not list(out_root.rglob("execution_record"))


def test_futures_default_nautilus_rejects_weekly_1w(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """S6: futures slot with 1w pack omitting --backend fails closed as nautilus."""
    sig_w = tmp_path / "pack_1w"
    b_w, _ = _write_bundle(tmp_path / "b_1w", s8_env["slot"], frequency="1w")
    SignalExportTarget().export(
        b_w, sig_w, market_db=s8_env["db_path"], slot=s8_env["slot"],
        target_positions=[{"timestamp_utc": s8_env["opens"][_S0].isoformat(), "session_id": _S0, "instrument_id": "RB2505.SHFE", "target_weight": 0.1}],
    )
    monkeypatch.setattr(bt_handler, "export_backtest_snapshot", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("snapshot must not run")))
    rc, res = _run_cli(["backtest", "--bundle", str(sig_w), "--output-root", str(tmp_path / "out_w")], capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and res["ok"] is False
    assert res["summary"]["reason"] == "backend_failed" and res["backend"] == "nautilus" and "1w" in res["error"]["message"]


@pytest.mark.parametrize("case,extra_argv,expect_ok,expect_backend", [
    ("futures_default", [], True, "nautilus"),
    ("equity_default", [], False, "vectorbt_native"),
    ("futures_explicit_vbt", ["--backend", "vectorbt_native"], False, "vectorbt_native"),
])
def test_strategy_ref_gate_follows_resolved_default_backend(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    case: str, extra_argv: list[str], expect_ok: bool, expect_backend: str,
) -> None:
    """S7: --strategy-ref gate evaluates against the resolved backend."""
    if case == "equity_default":
        equity_slot = _make_equity_proxy_slot(s8_env["slot"])
        monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: equity_slot)
    argv = [
        "backtest", "--bundle", str(s8_env["signal_v2"]), *extra_argv,
        "--strategy-ref", "active_passive_chase:ActivePassiveChaseStrategy",
        "--output-root", str(tmp_path / f"out_{case}"), "--dry-run",
    ]
    rc, res = _run_cli(argv, capsys)
    assert res["backend"] == expect_backend
    if expect_ok:
        assert rc == 0 and res["ok"] is True and res["metrics"]["backend"] == "nautilus"
    else:
        assert rc == harness_runner.EXIT_PRECONDITION and res["ok"] is False
        assert "only supported for --backend nautilus" in res["error"]["message"]


@pytest.mark.slow
def test_default_nautilus_accepts_yaml_rules(tmp_path, monkeypatch, capsys):
    """Gate 1 R1 #1: default Nautilus preserves YAML suffix when staging rules."""
    _skip_without_nautilus_env()
    import yaml

    _, pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    source = _write_rb_rules(tmp_path / "rb.json")
    rules = tmp_path / "rb.yaml"
    rules.write_text(yaml.safe_dump(json.loads(source.read_text())))
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {
        "rules_path": str(rules), "weight_tolerance": 1.0,
        "initial_prev_close": {"RB2605.SHFE": 3400., "RB2610.SHFE": 3450.},
    }}))
    rc, p = _run_cli(["backtest", "--bundle", str(pack), "--config", str(cfg),
                      "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["backend"] == "nautilus", p["error"]
    assert p["metrics"]["backend"] == "nautilus"
    assert p["metrics"]["import_checks"]
    assert all(check["passed"] for check in p["metrics"]["import_checks"])


def test_nq_default_remains_runnable(tmp_path, monkeypatch, capsys):
    """Gate 1 R1 #2 (I5): global_futures stays on vectorbt_native until USD/rules parity lands."""
    from slots.global_futures import build_global_futures_slot
    from tests.test_slot_futures import _populate
    from utils.market_db import load_market_db_profile_yaml

    profile = load_market_db_profile_yaml("config/markets/global_futures/database.yaml")
    db = tmp_path / "nq.duckdb"
    init_market_db(db, profile)
    start, end, day = "2026-03-03", "2026-03-09", "2026-03-05"
    with duckdb.connect(str(db)) as conn:
        _populate(conn, root="NQ", exchange="CME", start=start, end=end,
                  expiries=["2026-06-18", "2026-09-18"], calendar_id="CME Globex Equity",
                  reference="NYSE")
        slot = build_global_futures_slot(conn, product_root="NQ", start=start, end=end)
    bundle, _ = _write_bundle(tmp_path, slot)
    ts = slot.calendar.session_on(day, "ETH").segments[0][0]
    pack = tmp_path / "pack"
    SignalExportTarget().export(bundle, pack, market_db=db, slot=slot, target_positions=[
        dict(timestamp_utc=ts.isoformat(), session_id=day, instrument_id="NQ2606.CME", target_weight=0.01),
    ])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: slot)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(db)}}))
    rc, p = _run_cli(["backtest", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["ok"], p["error"]
    assert p["backend"] == p["metrics"]["backend"] == "vectorbt_native"
    assert p["metrics"]["reconciliation"]["compared_count"] == 1


@pytest.mark.parametrize("case,expected_rc,backend", [
    ("calendar", 2, "nautilus"),
    ("missing_env", 2, "nautilus"),
    ("success", 0, "vectorbt_native"),
])
def test_resolved_backend_fields(s8_env, tmp_path, monkeypatch, capsys, case, expected_rc, backend):
    """Gate 1 R1 #3: backend and metrics.backend stay consistent across errors and successes."""
    args = ["backtest", "--bundle", str(s8_env["signal_v2"]),
            "--env-root", str(tmp_path / "envs"), "--output-root", str(tmp_path / "out")]
    if case == "calendar":
        monkeypatch.setattr(bt_handler, "resolve_slot_calendar_hash", lambda slot: "f" * 64)
    if case == "success":
        args += ["--backend", "vectorbt_native"]
    rc, p = _run_cli(args, capsys)
    assert rc == expected_rc
    if case == "calendar":
        assert "calendar_hash" in p["error"]["message"]
    if case == "missing_env":
        assert p["summary"]["reason"] == "backend_env_missing"
    assert p["backend"] == p["metrics"]["backend"] == backend


@pytest.mark.parametrize("extra", [[], ["--backend", "nautilus"]])
def test_bound_bundle_fee_gate_precedes_export(s8_env, tmp_path, capsys, extra):
    """Gate 1 R1 #4: default and explicit Nautilus block invalid fee_rate before auto-export."""
    original = tmp_path / "base" / "bundle"
    signals = tmp_path / "targets.parquet"
    cols = ["timestamp_utc", "session_id", "instrument_id", "target_weight"]
    pd.read_parquet(s8_env["signal_v2"] / "target_positions.parquet")[cols].to_parquet(signals)
    ref = BundleArtifactRef("signals/target_positions.parquet", sha256_file(signals),
                            "target_positions_parquet", signals.stat().st_size)
    bundle = load_strategy_bundle(original)
    sources = {p.relative_to(original).as_posix(): p for p in original.rglob("*")
               if p.is_file() and p.name != "manifest.json"}
    sources[ref.path] = signals
    bound = write_strategy_bundle(replace(bundle, model_artifacts=(*bundle.model_artifacts, ref),
                                          bundle_hash=""), tmp_path / "bound", source_files=sources)
    cfg, out = tmp_path / "bt.json", tmp_path / "out"
    cfg.write_text(json.dumps({"backtest": {"fee_rate": 0.0001}}))
    rc, p = _run_cli(["backtest", "--bundle", str(bound), "--config", str(cfg),
                      "--output-root", str(out), *extra], capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and p["backend"] == p["metrics"]["backend"] == "nautilus"
    assert p["summary"]["reason"] == "backend_failed" and "set fee_rate=0" in p["error"]["message"]
    assert not list(out.rglob("signal_export"))


@pytest.mark.slow
def test_default_syn_backtest_uses_builtin_rules_yaml(tmp_path, monkeypatch, capsys):
    """1A: omitting --backend and rules_path runs built-in rules.yaml for synthetic SYN."""
    _skip_without_nautilus_env()
    from utils.market_db import validation as market_db_validation

    orig_futures_calendar = market_db_validation.futures_calendar
    monkeypatch.setattr(
        market_db_validation,
        "futures_calendar",
        lambda pr: {"calendar_id": "SHFE_RB", "rth_reference_calendar": "SHFE_Day"} if pr == "SYN" else orig_futures_calendar(pr),
    )
    _, pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch, product_root="SYN")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {
        "weight_tolerance": 1.0,
        "initial_prev_close": {"SYN2605.SHFE": 3400.0, "SYN2610.SHFE": 3450.0},
    }}), encoding="utf-8")
    rc, p = _run_cli(["backtest", "--bundle", str(pack), "--config", str(cfg),
                      "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["ok"] is True, p["error"]
    assert p["backend"] == p["metrics"]["backend"] == "nautilus"
    assert p["metrics"]["reconciliation"]["compared_count"] > 0
    checks = p["metrics"]["import_checks"]
    assert checks and all(check["passed"] for check in checks)


def test_default_rb_missing_builtin_rules_hint(tmp_path, monkeypatch, capsys):
    """1A: omitting --backend and rules_path for RB fails closed with rules_path and vectorbt_native hint."""
    _skip_without_nautilus_env()
    _, pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    rc, p = _run_cli(["backtest", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and p["ok"] is False
    assert p["summary"]["reason"] == "backend_failed"
    assert p["backend"] == p["metrics"]["backend"] == "nautilus"
    msg = p["error"]["message"]
    assert "Cannot infer product_root" in msg
    assert "config/markets/cn_futures/rules.yaml" in msg
    assert "rules_path" in msg and "--backend vectorbt_native" in msg


def test_ce3_identical_runs_reuse_record_and_match_metrics(s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    real_exec, calls = bt_exec._execute_vectorbt_native, 0
    def _spy(**kw: Any) -> Path:
        nonlocal calls; calls += 1; return real_exec(**kw)
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", _spy)
    out_root = tmp_path / "out"
    rc1, p1 = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(out_root), "--run-id", "r1"], capsys)
    rc2, p2 = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(out_root), "--run-id", "r2"], capsys)
    assert rc1 == 0 and rc2 == 0 and p1["ok"] and p2["ok"] and calls == 1
    assert p1["metrics"]["reused"] is False and p2["metrics"]["reused"] is True and p1["metrics"]["run_key"] == p2["metrics"]["run_key"]
    assert p1["metrics"]["record_metrics"] == p2["metrics"]["record_metrics"] and p1["metrics"]["reconciliation"] == p2["metrics"]["reconciliation"]
    assert s8_env["roll_gap"] == 200.0
    record_ref = next(a["path"] for a in p1["artifacts"] if a["artifact_type"] == "execution_record")
    legacy_metrics = compute_record_metrics(
        read_execution_record(record_ref), book=1_000_000.0, capital_base=1_000_000.0,
        session_calendar=s8_env["slot"].calendar,
    )
    assert json.dumps(p1["metrics"]["record_metrics"], sort_keys=True) == json.dumps(
        bt_diag._record_metrics_dict(legacy_metrics), sort_keys=True,
    )


def test_ce4_s7_record_rejected_no_fallback_no_stdout_parsing(s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    bad_runner_src = f'''import argparse, hashlib, json
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
ap = argparse.ArgumentParser(); ap.add_argument("--job", required=True)
spec = json.loads((Path(ap.parse_args().job) / "run_spec.json").read_text(encoding="utf-8"))
out = Path(spec["output_record_dir"]); out.mkdir(parents=True, exist_ok=True); ts = pa.timestamp("ns", tz="UTC")
tbls = {{"fills": pa.table({{"fill_id": ["f1"], "timestamp_utc": pa.array([pd.Timestamp({s8_env["opens"][_S0].isoformat()!r})], ts), "instrument_id": ["RB2505.SHFE"], "side": ["buy"], "qty": [1.0], "price": [9999.0], "multiplier": [10.0], "fee": [0.0], "leg_id": pa.array([None], pa.string()), "spread_group_id": pa.array([None], pa.string())}}), "daily_positions": pa.table({{"session_date": ["{_S0}"], "instrument_id": ["RB2505.SHFE"], "qty": [1.0]}}), "equity": pa.table({{"timestamp_utc": pa.array([pd.Timestamp({s8_env["closes"][_S0].isoformat()!r})], ts), "session_date": ["{_S0}"], "equity": [1000000.0], "pnl": [0.0]}}), "costs": pa.table({{"session_date": ["{_S0}"], "commission": [0.0], "slippage": [0.0], "other": [0.0]}}), "cashflows": pa.table({{"cashflow_id": pa.array([], pa.string()), "timestamp_utc": pa.array([], ts), "session_date": pa.array([], pa.string()), "instrument_id": pa.array([], pa.string()), "venue": pa.array([], pa.string()), "kind": pa.array([], pa.string()), "amount": pa.array([], pa.float64()), "currency": pa.array([], pa.string()), "fx_rate_to_base": pa.array([], pa.float64())}})}}
meta = {{n: {{"file": f"{{n}}.parquet", "sha256": hashlib.sha256((out / f"{{n}}.parquet").read_bytes()).hexdigest()}} for n, t in tbls.items() if not pq.write_table(t, out / f"{{n}}.parquet")}}
encoded = json.dumps(spec["run_spec"], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
(out / "record.json").write_text(json.dumps({{"schema_version": "execution_record.v2", "bundle_hash": spec["bundle_hash"], "signal_file_sha256": {s8_env["signal_sha"]!r}, "snapshot_manifest_sha256": spec["snapshot_manifest_sha256"], "backend_id": "nautilus", "backend_version": "1.231.0-fake", "backend_config_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(), "tables": meta}}), encoding="utf-8")
print("夏普比率: 99.99")
'''
    lockfile, rscript = tmp_path / "uv.lock", tmp_path / "bad_runner.py"
    lockfile.write_text("version = 1\n", encoding="utf-8"); rscript.write_text(bad_runner_src, encoding="utf-8")
    adapter, env_root = _FakeNautilusAdapter(lockfile, rscript), tmp_path / "envs"
    _make_fake_env(adapter, env_root)
    monkeypatch.setitem(BACKEND_REGISTRY, BackendId.NAUTILUS, adapter)
    native_calls: list[Any] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: native_calls.append(kw))
    rc, payload = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus", "--env-root", str(env_root), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and payload["ok"] is False and payload["summary"]["reason"] == "record_rejected"
    assert payload["backend"] == "nautilus" and payload["backend_version"] == "1.231.0-fake" and payload["metrics"]["failed_check_id"] == "fill_outside_bar_range"
    assert any(c["check_id"] == "fill_outside_bar_range" and not c["passed"] for c in payload["metrics"]["checks"])
    assert native_calls == [] and "99.99" not in json.dumps(payload["metrics"])


def _norm_payload(obj: Any, out_root: Path) -> Any:
    if isinstance(obj, dict):
        return {k: ("<TS>" if k in ("started_at", "finished_at") else (0.0 if k == "elapsed_sec" else _norm_payload(v, out_root))) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_norm_payload(v, out_root) for v in obj]
    if isinstance(obj, str):
        s = obj.replace(str(out_root.resolve()), "<OUT>").replace(str(harness_runner.REPO_ROOT.resolve()), "<REPO>").replace(sys.executable, "<PY>")
        return re.sub(r"[0-9a-f]{32}", "<EXEC_ID>", s)
    return obj


@pytest.mark.parametrize(("subcmd", "expected_argv"), [
    ("single-factor-analysis", ["<PY>", "<REPO>/run_analysis_main.py", "--result-out", "<OUT>/single-factor-analysis/fixed/attempts/<EXEC_ID>/result.json", "--run-id", "fixed", "--execution-id", "<EXEC_ID>"]),
    ("factor-synthesis", ["<PY>", "<REPO>/run_factor_synthesis.py", "--config", "<REPO>/config/synthesis/presets/lasso.yaml", "--return-series-output-dir", "<OUT>/factor-synthesis/fixed/attempts/<EXEC_ID>/returns", "--run-id", "fixed", "--result-out", "<OUT>/factor-synthesis/fixed/attempts/<EXEC_ID>/result.json", "--execution-id", "<EXEC_ID>"]),
])
def test_ce5_existing_subcommands_output_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], subcmd: str, expected_argv: list[str],
) -> None:
    out_root = tmp_path / "out"
    rc, payload = _run_cli([subcmd, "--fake-result", "success", "--output-root", str(out_root), "--run-id", "fixed"], capsys)
    expected = {
        "ok": True, "command": {"name": subcmd, "argv": expected_argv, "mode": "fake", "run_id": "fixed"},
        "summary": {"action": subcmd, "status": "fake", "reason": "ok", "output_dir": f"<OUT>/{subcmd}/fixed", "summary_path": f"<OUT>/{subcmd}/fixed/summary.json", "started_at": "<TS>", "finished_at": "<TS>", "elapsed_sec": 0.0},
        "artifacts": [{"artifact_type": "summary", "path": f"<OUT>/{subcmd}/fixed/summary.json"}],
        "metrics": {"fake_result": "success"}, "warnings": [], "exit_code": 0, "stdout_tail": "", "stderr_tail": "", "error": None,
    }
    assert rc == 0 and _norm_payload(payload, out_root) == expected


def test_ce6_v1_signal_pack_rejected_with_reexport_hint(s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, payload = _run_cli(["backtest", "--bundle", str(s8_env["signal_v1"]), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and payload["ok"] is False and all(k in payload["error"]["message"].lower() for k in ("v1", "v2", "re-export"))


def test_backend_env_sync_invokes_s5_sync_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[tuple[Any, Any]] = []
    monkeypatch.setattr(bt_handler, "sync_env", lambda b, *, env_root=None, task_root=None: (seen.append((b, env_root)), EnvCheckResult("ok", BackendId.NAUTILUS, tmp_path / "env", "a" * 64, "a" * 64))[1])
    rc, payload = _run_cli(["backend-env", "sync", "nautilus", "--env-root", str(tmp_path / "envs"), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and payload["ok"] is True and payload["backend"] == "nautilus" and payload["metrics"]["status"] == "ok" and seen == [("nautilus", str(tmp_path / "envs"))]


# Gate 1 R1 regression suite (Blockers 1-5)
def test_native_does_not_trade_on_an_unsignalled_session(s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = s8_env
    rows = pd.read_parquet(env["signal_v2"] / "target_positions.parquet")
    rows = rows.loc[rows.session_id != _S1].assign(instrument_id="RB2505.SHFE")
    pack = tmp_path / "sparse"
    SignalExportTarget().export(tmp_path / "base" / "bundle", pack, target_positions=rows, market_db=env["db_path"], slot=env["slot"])
    rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["ok"]
    path = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record")
    positions = read_execution_record(path).daily_positions.to_pandas().set_index("session_date")
    assert positions.loc[_S1, "qty"] == pytest.approx(100.0) and positions.loc[_S0, "qty"] == pytest.approx(100.0)


def test_native_executes_both_hourly_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    profile = _profile(freqs=("1h",))
    slot, inst, db = _slot(profile), "RB2505.SHFE", tmp_path / "hourly.duckdb"
    schedule = BarSchedule(slot.calendar, "1h", view="ETH", bucket_strategy="segment_anchored")
    init_market_db(db, profile)
    with duckdb.connect(str(db)) as conn:
        times = list(schedule.for_session(_S2)["start_utc"])
        conn.register("src", pd.DataFrame(dict(instrument_id=inst, timestamp_utc=times, frequency="1h", open=100., high=110., low=90., close=100., volume=1000)))
        conn.execute("CREATE TABLE bars AS SELECT * FROM src")
        register_entry(conn, CatalogEntry("1h", "bars", instrument_id=inst, bucket_strategy="segment_anchored", calendar_hash=slot.calendar.calendar_hash))
    bundle, _ = _write_bundle(tmp_path, slot, frequency="1h")
    pack = tmp_path / "pack"
    SignalExportTarget().export(bundle, pack, market_db=db, slot=slot, target_positions=[
        dict(timestamp_utc=t.strftime("%Y-%m-%dT%H:%M:%SZ"), session_id=_S2, instrument_id=inst, target_weight=w) for t, w in zip(times[:2], [0.1, 0.2])])
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **_: {"market_dbs": {profile.db_id: str(db)}})
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_: slot)
    rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["metrics"]["reconciliation"]["max_abs_deviation"] == pytest.approx(0.0)


def test_distinct_run_keys_keep_old_record(s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    common = ["backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out")]
    results = [_run_cli(common + ["--run-id", run, "--initial-capital", cap], capsys) for run, cap in [("a", "1000000"), ("b", "2000000"), ("c", "1000000")]]
    assert [rc for rc, _ in results] == [0, 0, 0]
    a, b, c = [p for _, p in results]
    assert a["metrics"]["run_key"] != b["metrics"]["run_key"] and c["metrics"]["reused"]
    for p, capital in [(a, 1_000_000), (b, 2_000_000)]:
        ref = next(x["path"] for x in p["artifacts"] if x["artifact_type"] == "execution_record")
        eq = read_execution_record(ref).equity
        assert eq["equity"][0].as_py() - eq["pnl"][0].as_py() == pytest.approx(capital)


def test_native_cache_recomputes_record_from_other_fee_config(s8_env, tmp_path, capsys) -> None:
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute("UPDATE market_bars SET close=open")
    sig = tmp_path / "one_day"
    rows = pd.read_parquet(s8_env["signal_v2"] / "target_positions.parquet")
    SignalExportTarget().export(
        tmp_path / "base" / "bundle", sig, target_positions=rows[rows["session_id"] == _S0],
        market_db=s8_env["db_path"], slot=s8_env["slot"],
    )
    argv = ["backtest", "--backend", "vectorbt_native", "--bundle", str(sig), "--output-root", str(tmp_path / "out"),
            "--start-date", _S0, "--end-date", _S0, "--initial-capital", "1000000"]
    cfg = tmp_path / "fee.json"
    cfg.write_text(json.dumps({"backtest": {"fee_rate": 0.001}}))
    results = [_run_cli([*argv, "--run-id", name, *extra], capsys) for name, extra in
               [("no_fee", []), ("with_fee", ["--config", str(cfg)])]]
    assert [rc for rc, _ in results] == [0, 0], results
    free, charged = [Path(next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record"))
                     for _, p in results]
    assert read_execution_record(charged).equity["equity"][-1].as_py() < 1_000_000
    shutil.rmtree(free)
    shutil.copytree(charged, free)
    rc, res = _run_cli([*argv, "--run-id", "retry"], capsys)
    assert rc == 0 and res["ok"] and res["metrics"]["reused"] is False
    assert read_execution_record(free).equity["equity"][-1].as_py() == 1_000_000


@pytest.mark.parametrize(
    "case,status,failed_check,gate_passed",
    [
        ("accepted", "verified", None, True),
        ("missing_roll_sell", "rejected", "position_continuity", None),
        ("quality_gate", "verified", None, False),
    ],
)
def test_backtest_publishes_record_import_verdict(s8_env, tmp_path, capsys, case, status, failed_check, gate_passed):
    argv = ["backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out")]
    rc, res = _run_cli([*argv, "--run-id", "first"], capsys)
    assert rc == 0 and res["ok"]
    record_dir = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    manifest = record_dir / "record.json"
    extra = []
    if case == "missing_roll_sell":
        fills = pq.read_table(record_dir / "fills.parquet")
        old_sell = pc.and_(pc.equal(fills["instrument_id"], "RB2505.SHFE"), pc.equal(fills["side"], "sell"))
        assert pc.sum(old_sell).as_py() == 1
        pq.write_table(fills.filter(pc.invert(old_sell)), record_dir / "fills.parquet")
        meta = json.loads(manifest.read_text())
        meta["tables"]["fills"]["sha256"] = backend_sha256(record_dir / "fills.parquet")
        manifest.write_text(json.dumps(meta))
    elif case == "quality_gate":
        cfg = tmp_path / "gate.json"
        cfg.write_text(json.dumps({"backtest": {"gate": {"min_sharpe": 1e6}}}))
        extra = ["--config", str(cfg)]

    rc, result = _run_cli([*argv, "--run-id", "retry", *extra], capsys)
    assert (rc == 0) == (case == "accepted"), result
    assert result["metrics"]["reused"] is True
    assert result["metrics"].get("failed_check_id") == failed_check
    verdict = json.loads((record_dir.parent / "import_verdict.json").read_text())
    assert verdict == {
        "record_sha256": backend_sha256(manifest), "run_key": result["metrics"]["run_key"],
        "ok": failed_check is None, "failed_check_id": failed_check, "gate_passed": gate_passed,
    }
    [run] = build_backtest_runs_payload(record_dir.parent)["runs"]
    assert (run["verification_status"], run["failed_check_id"], run["gate_passed"]) == (status, failed_check, gate_passed)


def test_bundle_uses_its_own_signal_pack(s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "base" / "bundle"
    a = replace(load_strategy_bundle(source), strategy_id="different_strategy", bundle_hash="")
    files = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file() and p.name != "manifest.json"}
    outer = write_strategy_bundle(a, tmp_path / "outer", source_files=files)
    shutil.copytree(s8_env["signal_v2"], outer / "signal_export")
    rc, p = _run_cli(["backtest", "--bundle", str(outer), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and not p["ok"] and p["summary"]["reason"] == "backend_failed"


def test_real_slot_direct_v2_and_exec_dir_guard(
    s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "backtest", "--bundle", str(s8_env["signal_v2"]),
        "--output-root", str(tmp_path / "out2"), "--execution-dir", str(tmp_path / "outside"),
    ]
    rc2, p2 = _run_cli(argv, capsys)
    assert rc2 != 0 and not p2["ok"] and p2["summary"]["reason"] == "backend_failed"


def test_bound_strategy_bundle_auto_exports_v2(s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src_b, tp_clean = tmp_path / "base" / "bundle", tmp_path / "tp_raw.parquet"
    pd.read_parquet(s8_env["signal_v2"] / "target_positions.parquet")[["timestamp_utc", "session_id", "instrument_id", "target_weight"]].to_parquet(tp_clean, index=False)
    b_orig = load_strategy_bundle(src_b)
    b_sig = replace(b_orig, model_artifacts=(*b_orig.model_artifacts, BundleArtifactRef("signals/target_positions.parquet", sha256_file(tp_clean), "target_positions_parquet", tp_clean.stat().st_size)), bundle_hash="")
    files = {p.relative_to(src_b).as_posix(): p for p in src_b.rglob("*") if p.is_file() and p.name != "manifest.json"} | {"signals/target_positions.parquet": tp_clean}
    bound_dir = write_strategy_bundle(b_sig, tmp_path / "bound", source_files=files)
    rc1, p1 = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(bound_dir), "--output-root", str(tmp_path / "out1")], capsys)
    assert rc1 == 0 and p1["ok"] and p1["metrics"]["bundle_hash"] == load_strategy_bundle(bound_dir).bundle_hash


def test_nonobject_manifest_returns_harness_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / DEPLOY_MANIFEST_FILENAME).write_text("[]", encoding="utf-8")
    rc, p = _run_cli(["backtest", "--bundle", str(tmp_path), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"


@pytest.mark.parametrize("raw_val", ["null", '"abc"', "0", "-1", ".inf", ".nan", "true", str(10**309)])
def test_invalid_timeout_returns_structured_failure(s8_env, tmp_path, monkeypatch, capsys, raw_val: str) -> None:
    cfg = tmp_path / "timeout.yaml"
    cfg.write_text(f"backtest:\n  timeout_sec: {raw_val}\n", encoding="utf-8")
    launched: list[Any] = []
    monkeypatch.setattr(bt_exec, "launch_backend", lambda *a, **kw: launched.append(kw))
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: launched.append(kw))
    argv = [
        "backtest", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / "out")
    ]
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert "timeout_sec" in p["error"]["message"] and launched == []
    if raw_val == str(10**309):
        assert raw_val in p["error"]["message"]


@pytest.mark.parametrize(
    ("field", "raw_value"),
    [
        ("fee_rate", str(10**309)),
        ("fee_rate", "NaN"),
        ("fee_rate", "-1"),
        ("fee_rate", '"0.01"'),
        ("slippage_rate", str(10**309)),
        ("slippage_rate", "-1"),
        ("slippage_rate", "true"),
        ("book", str(10**309)),
        ("book", "0"),
        ("weight_tolerance", str(10**309)),
        ("weight_tolerance", "Infinity"),
        ("weight_tolerance", "-1"),
        *[("initial_capital", value) for value in (str(10**309), "null", "true", "-1", "0", "NaN", '"bad"')],
        ("gate", "[]"),
        ("gate", "null"),
        ("gate.min_sharpe", str(10**309)),
        ("gate.min_sharpe", "true"),
        ("gate.max_drawdown", "-0.1"),
        ("gate.max_abs_weight_deviation", "Infinity"),
        ("gate.max_abs_weight_deviation", "-0.01"),
    ],
)
def test_invalid_numeric_config_writes_only_requested_failure_json(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    field: str, raw_value: str,
) -> None:
    cfg = tmp_path / "backtest.json"
    key, _, gate_field = field.partition(".")
    value = f'{{"{gate_field}": {raw_value}}}' if gate_field else raw_value
    cfg.write_text(f'{{"backtest": {{"{key}": {value}}}}}', encoding="utf-8")
    out = tmp_path / "out"
    json_out = tmp_path / "result.json"
    launched = []
    monkeypatch.setattr(bt_exec, "launch_backend", lambda *a, **kw: launched.append(kw))
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda *a, **kw: launched.append(kw))
    rc, payload = _run_cli([
        "backtest", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg),
        "--output-root", str(out), "--json-out", str(json_out),
    ], capsys)
    assert rc == harness_runner.EXIT_PRECONDITION
    assert payload["ok"] is False and payload["summary"]["reason"] == payload["error"]["code"] == "backend_failed"
    assert f"backtest.{field}" in payload["error"]["message"]
    assert not launched and not out.exists()
    assert json.loads(json_out.read_text(encoding="utf-8")) == payload


@pytest.mark.parametrize(
    ("cfg_text", "extra_argv", "expected"),
    [
        ("backtest:\n  timeout_sec: 0.25\n", [], 0.25),
        ("backtest:\n  timeout_sec: 0.25\n", ["--timeout-sec", "2"], 2.0),
        (None, [], 600.0),
    ],
)
def test_backtest_config_timeout_reaches_launcher(
    s8_env, tmp_path, monkeypatch, capsys, cfg_text: str | None, extra_argv: list[str], expected: float
) -> None:
    argv = [
        "backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus",
        "--output-root", str(tmp_path / "out"), *extra_argv,
    ]
    if cfg_text is not None:
        cfg = tmp_path / "backtest.yaml"
        cfg.write_text(cfg_text, encoding="utf-8")
        argv.extend(["--config", str(cfg)])
    monkeypatch.setattr(bt_handler, "get_backend", lambda *_: object())
    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: SimpleNamespace(status="ok"))
    seen: list[Any] = []

    def _fake_launch(*_a: Any, **kw: Any) -> LaunchResult:
        seen.append(kw["timeout_sec"])
        return LaunchResult(False, BackendId.NAUTILUS, 3, failure_reason=FailureReason.BACKEND_TIMEOUT)

    monkeypatch.setattr(bt_exec, "launch_backend", _fake_launch)
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["summary"]["reason"] == "backend_timeout" and seen == [expected]


def test_output_root_overlapping_bound_market_db_writes_nothing(s8_env, capsys) -> None:
    db_dir = Path(s8_env["db_path"]).parent
    before = sorted(p.relative_to(db_dir).as_posix() for p in db_dir.rglob("*"))
    rc, p = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(db_dir)], capsys)
    after = sorted(p.relative_to(db_dir).as_posix() for p in db_dir.rglob("*"))
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed" and before == after


def test_default_cache_root_symlink_rejected_without_writing_external_dir(s8_env, tmp_path, capsys) -> None:
    out_root, external = tmp_path / "out", tmp_path / "external_cache"
    external.mkdir()
    (out_root / "backtest").mkdir(parents=True)
    (out_root / "backtest" / "cache").symlink_to(external)
    rc, p = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(out_root)], capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed" and not list(external.iterdir())


def test_final_backend_dir_symlink_rejected_without_executing_backend(s8_env, tmp_path, monkeypatch, capsys) -> None:
    out_root, external = tmp_path / "out", tmp_path / "external_backend"
    cache_dir = out_root / "custom_cache"
    external.mkdir()
    cache_dir.mkdir(parents=True)
    (cache_dir / "vectorbt_native").symlink_to(external)
    called: list[Any] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: called.append(kw))
    argv = [
        "backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(out_root),
        "--execution-dir", str(cache_dir),
    ]
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert not list(external.iterdir()) and called == []


@pytest.mark.parametrize("bad_run_id", ["../escape", "a/b", "run..1"])
def test_run_id_traversal_and_protected_json_out_rejected(s8_env, tmp_path, capsys, bad_run_id: str) -> None:
    out_root = tmp_path / "out"
    base_argv = ["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(out_root)]
    rc, p = _run_cli([*base_argv, "--run-id", bad_run_id], capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed" and not out_root.exists()
    bad_json = harness_runner.REPO_ROOT / "state" / "nere2810_bad.json"
    rc2, p2 = _run_cli([*base_argv, "--json-out", str(bad_json)], capsys)
    assert rc2 != 0 and p2["ok"] is False and p2["summary"]["reason"] == "backend_failed" and not bad_json.exists()


@pytest.mark.parametrize("option", ["--output-root", "--json-out"])
def test_invalid_output_path_type_returns_structured_failure(tmp_path, monkeypatch, capsys, option: str) -> None:
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    bad = tmp_path / "invalid"
    if option == "--output-root":
        bad.write_text("keep", encoding="utf-8")
        output_args = [option, str(bad)]
    else:
        bad.mkdir()
        output_args = ["--output-root", str(tmp_path / "out"), option, str(bad)]
    argv = ["backtest", "--bundle", str(tmp_path / "unused"), "--timeout-sec", "0", *output_args]
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert option in p["error"]["message"]


@pytest.mark.parametrize("raw_bindings", ["{", '{"input_backend":[]}'])
def test_malformed_bindings_return_structured_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raw_bindings: str,
) -> None:
    monkeypatch.setenv("QUANT_DATA_BINDINGS", raw_bindings)
    out = tmp_path / "out"
    argv = ["backtest", "--bundle", str(tmp_path / "unused"), "--output-root", str(out)]
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert not out.exists()


@pytest.mark.parametrize("json_rel", ["", "backtest"])
def test_backtest_conflicting_output_path_roles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    json_rel: str,
) -> None:
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    out = tmp_path / "out"
    json_target = out / json_rel if json_rel else out
    argv = [
        "backtest",
        "--bundle",
        str(tmp_path / "unused"),
        "--timeout-sec",
        "0",
        "--output-root",
        str(out),
        "--json-out",
        str(json_target),
    ]
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert "--json-out" in p["error"]["message"]
    assert not out.exists()


def _add_rb_specs(env: dict[str, Any]) -> None:
    with duckdb.connect(str(env["db_path"])) as db:
        db.execute(
            """CREATE TABLE instrument_metadata AS
            SELECT DISTINCT instrument_id, 10.0 AS point_value, 'SHFE' AS exchange,
            'futures' AS asset_class, 'SHFE_RB' AS calendar_id,
            'Asia/Shanghai' AS timezone FROM market_bars"""
        )


@pytest.mark.parametrize("slippage_rate", [0.0, 0.0001], ids=["no_slippage", "slippage_breakdown"])
def test_native_futures_use_integer_lots(s8_env, tmp_path, capsys, slippage_rate: float) -> None:
    _add_rb_specs(s8_env)
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute("UPDATE market_bars SET open = close WHERE instrument_id = 'RB2505.SHFE'")
    rows = pd.read_parquet(s8_env["signal_v2"] / "target_positions.parquet")
    pack = tmp_path / "integer_lots"
    SignalExportTarget().export(
        tmp_path / "base" / "bundle", pack, target_positions=rows.assign(target_weight=0.31),
        market_db=s8_env["db_path"], slot=s8_env["slot"],
    )
    cfg = tmp_path / "costs.yaml"
    cfg.write_text(f"backtest:\n  slippage_rate: {slippage_rate}\n", encoding="utf-8")
    rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--config", str(cfg), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["ok"]
    rec = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record")
    dev_path = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_loss_deviations")
    record = read_execution_record(rec)
    assert record.fills["qty"][0].as_py() == 10.0
    assert record.costs["commission"][0].as_py() == record.fills["fee"][0].as_py()
    assert record.costs["slippage"][0].as_py() == pytest.approx(slippage_rate * 300_000.0)
    expected_equity = 1_000_000.0 - slippage_rate * 300_000.0
    assert pd.read_parquet(dev_path).iloc[0]["weight_deviation"] == pytest.approx(300_000.0 / expected_equity - 0.31)


def test_native_fill_prefix_ignores_later_hourly_close(tmp_path, monkeypatch, capsys) -> None:
    profile = _profile(freqs=("1h",))
    slot, inst = _slot(profile), "RB2505.SHFE"
    sched = BarSchedule(slot.calendar, "1h", view="ETH", bucket_strategy="segment_anchored")
    times = list(sched.for_session(_S2)["start_utc"])
    bundle, _ = _write_bundle(tmp_path, slot, frequency="1h")
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: slot)
    prefix = []
    for close in (100.0, 120.0):
        db, pack = tmp_path / f"m{close}.duckdb", tmp_path / f"s{close}"
        init_market_db(db, profile)
        with duckdb.connect(str(db)) as c:
            c.register(
                "src",
                pd.DataFrame(dict(
                    instrument_id=inst, timestamp_utc=times, frequency="1h",
                    open=100.0, low=90.0, high=125.0, volume=1000, close=[close] + [100.0] * (len(times) - 1),
                )),
            )
            c.execute("CREATE TABLE bars AS SELECT * FROM src")
            register_entry(
                c, CatalogEntry("1h", "bars", instrument_id=inst, bucket_strategy="segment_anchored",
                                calendar_hash=slot.calendar.calendar_hash)
            )
        monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(db)}}))
        sig = [dict(timestamp_utc=times[0].isoformat(), session_id=_S2, instrument_id=inst, target_weight=0.1)]
        SignalExportTarget().export(bundle, pack, market_db=db, slot=slot, target_positions=sig)
        rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
        assert rc == 0 and p["ok"]
        rec = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record")
        prefix.append([r for r in read_execution_record(rec).fills.to_pylist() if r["timestamp_utc"] <= times[0]])
    assert prefix[0] == prefix[1]
    assert prefix[0][0]["price"] == pytest.approx(100.0) and prefix[0][0]["timestamp_utc"] == times[0]


def test_native_daily_signal_at_open_executes_at_bar_start(s8_env, tmp_path, capsys) -> None:
    _add_rb_specs(s8_env)
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute("UPDATE market_bars SET open = close")
    pack = tmp_path / "daily_open"
    sig = [{
        "timestamp_utc": s8_env["opens"][_S0].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session_id": _S0, "instrument_id": "RB2505.SHFE", "target_weight": 0.31,
    }]
    SignalExportTarget().export(
        tmp_path / "base" / "bundle", pack, target_positions=sig, market_db=s8_env["db_path"], slot=s8_env["slot"]
    )
    rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["ok"]
    rec = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record")
    fill0 = read_execution_record(rec).fills.to_pylist()[0]
    assert fill0["timestamp_utc"] == s8_env["opens"][_S0] and fill0["price"] == pytest.approx(3000.0)
    assert p["metrics"]["reconciliation"]["max_abs_deviation"] == pytest.approx(0.01)


def test_native_cache_binds_contract_multiplier(s8_env, tmp_path, capsys) -> None:
    _add_rb_specs(s8_env)
    argv = ["backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out")]
    rc1, a = _run_cli(argv, capsys)
    assert rc1 == 0 and a["ok"]
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute("UPDATE instrument_metadata SET point_value = 20")
    rc2, b = _run_cli(argv, capsys)
    assert rc2 == 0 and b["ok"] and b["metrics"]["reused"] is False
    assert a["metrics"]["run_key"] != b["metrics"]["run_key"]
    rec = next(x["path"] for x in b["artifacts"] if x["artifact_type"] == "execution_record")
    assert read_execution_record(rec).fills["multiplier"][0].as_py() == 20.0


def _build_cn_futures_v2_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, product_root: str = "RB",
) -> tuple[Path, Path, Any]:
    from slots.cn_futures import build_cn_futures_slot
    from tests import test_backtest_backend_snapshot as s6
    from utils.market_db import load_market_db_profile_yaml

    cn_prof = replace(
        load_market_db_profile_yaml("config/markets/cn_futures/database.yaml"),
        calendar_coverage="2025-12-01..2026-02-01",
        profile_hash="",
    )
    monkeypatch.setattr(s6, "_make_profile", lambda: cn_prof)
    db, pack, _, profile, _, _ = s6._build_synthetic_fixture(tmp_path)
    rows = pd.read_parquet(pack / "target_positions.parquet")
    c0, c1 = f"{product_root}2605.SHFE", f"{product_root}2610.SHFE"
    rows["instrument_id"] = rows["instrument_id"].str.replace("RB25", f"{product_root}26", regex=False)
    with duckdb.connect(str(db)) as c:
        c.execute(f"UPDATE market_bars SET instrument_id = replace(instrument_id, 'RB25', '{product_root}26')")
        c.execute(
            "CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, "
            "'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, "
            f"'SHFE_Day' AS rth_reference_calendar, '{product_root}' AS product_root, 10.0 AS point_value, "
            f"CASE WHEN instrument_id = '{c0}' THEN '2026-05' ELSE '2026-10' END AS contract_expiry, "
            "contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions "
            f"FROM market_bars WHERE instrument_id IN ('{c0}', '{c1}')"
        )
    with duckdb.connect(str(db), read_only=True) as ro:
        formal_slot = build_cn_futures_slot(
            ro,
            product_root=product_root,
            slot_id=f"cn_futures_{product_root.lower()}",
            currency=profile.currency or "CNY",
            view=profile.session_views[0],
        )
    with duckdb.connect(str(db)) as c:
        c.execute("UPDATE bar_catalog SET calendar_hash = ?", [formal_slot.calendar.calendar_hash])
    rows["timestamp_utc"] = [
        formal_slot.calendar.session_on(str(s), "ETH").segments[0][0].strftime("%Y-%m-%dT%H:%M:%SZ")
        for s in rows["session_id"]
    ]
    formal_bundle, _ = _write_bundle(tmp_path / "formal_b", formal_slot)
    native_pack = tmp_path / "native_pack"
    SignalExportTarget().export(formal_bundle, native_pack, target_positions=rows, market_db=db, slot=formal_slot)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(db)}}))
    return db, native_pack, profile


def test_native_rb_v2_uses_product_calendar(tmp_path, monkeypatch, capsys) -> None:
    _, native_pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(native_pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["ok"] and p["metrics"]["reconciliation"]["bar_count"] == 4


@pytest.mark.parametrize("case", ["two_roots", "missing_root", "bad_calendar_hash"])
def test_native_slot_resolution_invalid_cases_hint_slot(tmp_path, monkeypatch, capsys, case: str) -> None:
    db, native_pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    if case in ("two_roots", "missing_root"):
        sql = (
            "UPDATE instrument_metadata SET product_root = 'CU' WHERE instrument_id = 'RB2610.SHFE'"
            if case == "two_roots"
            else "UPDATE instrument_metadata SET product_root = NULL WHERE instrument_id = 'RB2605.SHFE'"
        )
        with duckdb.connect(str(db)) as c:
            c.execute(sql)
    else:
        from targets._contracts.manifest import verify_deploy_manifest, write_deploy_manifest

        m = verify_deploy_manifest(native_pack)
        ident = dict(m.metadata["market_identity"])
        h = ident["calendar_hash"]
        ident["calendar_hash"] = ("0" if h[0] != "0" else "1") + h[1:]
        # Keep the pack internally consistent to exercise resolved-slot validation.
        provenance = m.metadata["provenance"]
        provenance = {**provenance, "inputs": {**provenance["inputs"], "calendar_hash": ident["calendar_hash"]}}
        bad_m = replace(
            m, metadata={**m.metadata, "market_identity": ident, "provenance": provenance}, manifest_hash="",
        )
        write_deploy_manifest(bad_m, native_pack)
    rc, p = _run_cli(["backtest", "--bundle", str(native_pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert "--slot" in p["error"]["message"]


def test_execution_price_field_close_rejected_without_running_backend(s8_env, tmp_path, monkeypatch, capsys) -> None:
    cfg = tmp_path / "close.yaml"
    cfg.write_text("backtest:\n  execution_price_field: close\n", encoding="utf-8")
    called: list[Any] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: called.append(kw))
    argv = [
        "backtest", "--bundle", str(s8_env["signal_v2"]),
        "--config", str(cfg), "--output-root", str(tmp_path / "out"),
    ]
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert "execution_price_field" in p["error"]["message"] and called == []


@pytest.mark.parametrize("backend", ["vectorbt_native", "nautilus"])
def test_native_rejects_signal_after_bar_start(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    pack = tmp_path / "late_signal"
    close_ts = s8_env["closes"][_S0].strftime("%Y-%m-%dT%H:%M:%SZ")
    SignalExportTarget().export(
        tmp_path / "base" / "bundle",
        pack,
        market_db=s8_env["db_path"],
        slot=s8_env["slot"],
        target_positions=[
            {"timestamp_utc": close_ts, "session_id": _S0, "instrument_id": "RB2505.SHFE", "target_weight": 0.31}
        ],
    )
    called: list[Any] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: called.append(kw))
    monkeypatch.setattr(bt_exec, "launch_backend", lambda *a, **kw: called.append(kw))
    argv = ["backtest", "--backend", backend, "--bundle", str(pack), "--output-root", str(tmp_path / "out")]
    if backend == "nautilus":
        monkeypatch.setattr(bt_handler, "get_backend", lambda *_: object())
        monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: SimpleNamespace(status="ok"))
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert "RB2505.SHFE" in p["error"]["message"] and "2025-12-30" in p["error"]["message"] and called == []


@pytest.mark.parametrize("policy", ["default", "record", "raise"])
def test_native_liquidation_preserves_fill_prefix(
    s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], policy: str,
) -> None:
    _add_rb_specs(s8_env)
    t0, pack, cfg = s8_env["opens"][_S0], tmp_path / "short", tmp_path / "margin.yaml"
    SignalExportTarget().export(
        tmp_path / "base" / "bundle",
        pack,
        market_db=s8_env["db_path"],
        slot=s8_env["slot"],
        target_positions=[
            {"timestamp_utc": t0.isoformat(), "session_id": _S0, "instrument_id": "RB2505.SHFE", "target_weight": -0.9}
        ],
    )
    pol_line = "" if policy == "default" else f"    liquidation_policy: {policy}\n"
    cfg_body = (
        "backtest:\n  futures_execution:\n"
        f"    margin_rate: 0.2\n    maintenance_margin_rate: 0.2\n{pol_line}"
    )
    cfg.write_text(cfg_body, encoding="utf-8")
    base_argv = ["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--config", str(cfg)]
    if policy == "default":
        rc, p = _run_cli([*base_argv, "--output-root", str(tmp_path / "out")], capsys)
        assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
        assert "liquidation_policy" in p["error"]["message"]
        assert not any(a["artifact_type"] == "execution_record" for a in p["artifacts"])
        return
    sql_upd = (
        "UPDATE market_bars SET open=3000, high=6500, close=? "
        "WHERE instrument_id='RB2505.SHFE' AND timestamp_utc=?"
    )
    if policy == "raise":
        with duckdb.connect(str(s8_env["db_path"])) as db:
            db.execute(sql_upd, [6000, t0])
        rc, p = _run_cli([*base_argv, "--output-root", str(tmp_path / "out")], capsys)
        assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
        return
    prefix = []
    for close in (3000, 6000):
        with duckdb.connect(str(s8_env["db_path"])) as db:
            db.execute(sql_upd, [close, t0])
        rc, p = _run_cli([*base_argv, "--output-root", str(tmp_path / f"out-{close}")], capsys)
        assert rc == 0 and p["ok"]
        ref = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record")
        prefix.append([r for r in read_execution_record(ref).fills.to_pylist() if r["timestamp_utc"] <= t0])
    assert prefix[0] == prefix[1] and len(prefix[0]) == 1


@pytest.mark.slow
@pytest.mark.parametrize("check_key", [False, True], ids=["blocks_delivery_month", "run_key_differs"])
def test_native_respects_explicit_slot_delivery_month(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], check_key: bool,
) -> None:
    from slots.cn_futures import build_cn_futures_slot

    db, _, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "UPDATE instrument_metadata SET contract_expiry='2026-01', contract_month='2026-01' "
            "WHERE instrument_id='RB2605.SHFE'"
        )
    with duckdb.connect(str(db), read_only=True) as conn:
        kw = dict(product_root="RB", slot_id="cn_futures_rb")
        slot_excl = build_cn_futures_slot(conn, **kw, exclude_delivery_month=True)
        slot_incl = build_cn_futures_slot(conn, **kw, exclude_delivery_month=False)
        day, pack = "2026-01-05", tmp_path / "delivery"
        ts = slot_excl.calendar.session_on(day, "ETH").segments[0][0]
        SignalExportTarget().export(
            tmp_path / "formal_b" / "bundle",
            pack,
            market_db=db,
            slot=slot_excl,
            target_positions=[
                {
                    "timestamp_utc": ts.isoformat(),
                    "session_id": day,
                    "instrument_id": "RB2605.SHFE",
                    "target_weight": 0.31,
                }
            ],
        )
        monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: slot_excl)
        rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
        assert rc == 0 and p["ok"]
        ref = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record")
        assert len(read_execution_record(ref).fills) == 0
        if check_key:
            monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: slot_incl)
            rc2, p2 = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out2")], capsys)
            assert rc2 == 0 and p2["ok"] and p2["metrics"]["run_key"] != p["metrics"]["run_key"]


@pytest.mark.slow
def test_native_slot_resolution_ignores_future_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from utils.session_calendar import SessionCalendar

    db, pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    argv = ["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")]
    rc, before = _run_cli(argv, capsys)
    assert rc == 0 and before["ok"]
    cal = SessionCalendar("SHFE_RB", "2026-01-08", "2026-01-09", rth_reference_calendar="SHFE_Day")
    ts = cal.session_on("2026-01-09", "ETH").segments[0][0]
    with duckdb.connect(str(db)) as conn:
        conn.execute("INSERT INTO market_bars VALUES ('RB2605.SHFE', ?, '1d', 3470, 3480, 3460, 3475, 1000)", [ts])
    rc, after = _run_cli(argv, capsys)
    assert rc == 0 and after["ok"] and after["metrics"]["run_key"] == before["metrics"]["run_key"]


def test_native_slot_metadata_schema_returns_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    db, pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    with duckdb.connect(str(db)) as conn:
        conn.execute("ALTER TABLE instrument_metadata DROP COLUMN asset_class")
    rc, p = _run_cli(["backtest", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc != 0 and p["ok"] is False and p["summary"]["reason"] == "backend_failed"
    assert "--slot" in p["error"]["message"]


def test_native_daily_open_reconciliation_uses_open(
    s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _add_rb_specs(s8_env)
    t0 = s8_env["opens"][_S0]
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute(
            "UPDATE market_bars SET open=3000, close=3600, high=3700 "
            "WHERE instrument_id='RB2505.SHFE' AND timestamp_utc=?",
            [t0],
        )
    pack = tmp_path / "open_check"
    SignalExportTarget().export(
        tmp_path / "base" / "bundle",
        pack,
        market_db=s8_env["db_path"],
        slot=s8_env["slot"],
        target_positions=[
            {"timestamp_utc": t0.isoformat(), "session_id": _S0, "instrument_id": "RB2505.SHFE", "target_weight": 0.31}
        ],
    )
    rc, p = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and p["ok"]
    assert p["metrics"]["reconciliation"]["max_abs_deviation"] == pytest.approx(0.01)


@pytest.mark.parametrize("policy,flatten", [("raise", False), ("hold", False), ("hold", True)])
def test_native_missing_close_is_a_mark_error(s8_env, tmp_path, capsys, policy, flatten) -> None:
    """C4: a NULL first close cannot remove a valid open instruction."""
    _add_rb_specs(s8_env)
    inst, t0 = "RB2505.SHFE", s8_env["opens"][_S0]
    missing_session = _S1 if flatten else _S0
    signals = [dict(timestamp_utc=t0.isoformat(), session_id=_S0, instrument_id=inst, target_weight=0.3)]
    if flatten:
        signals.append(dict(timestamp_utc=s8_env["opens"][_S1].isoformat(), session_id=_S1, instrument_id=inst, target_weight=0.0))
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute("UPDATE market_bars SET open=3000 WHERE instrument_id=? AND timestamp_utc=?", [inst, t0])
        db.execute("UPDATE market_bars SET close=NULL WHERE instrument_id=? AND timestamp_utc=?", [inst, s8_env["opens"][missing_session]])
    pack, cfg = tmp_path / "missing_close", tmp_path / "missing_close.json"
    cfg.write_text(json.dumps({"backtest": {"futures_execution": {"missing_execution_bar_policy": policy}}}))
    SignalExportTarget().export(
        tmp_path / "base" / "bundle", pack, market_db=s8_env["db_path"], slot=s8_env["slot"],
        target_positions=signals,
    )
    rc, res = _run_cli([
        "backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--config", str(cfg), "--end-date", _S2,
        "--output-root", str(tmp_path / "out"),
    ], capsys)
    assert rc != 0 and res["summary"]["reason"] == "backend_failed"
    msg = res["error"]["message"]
    assert re.search(r"Missing .*close", msg) and inst in msg and missing_session in msg


@pytest.mark.slow
def test_native_daily_equity_and_fills_preserve_prefix(s8_env, tmp_path, capsys) -> None:
    """C5 (I1): truncation and changing day 3 preserve days 1–2."""
    _add_rb_specs(s8_env)
    inst, t0 = "RB2505.SHFE", s8_env["opens"][_S0]
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute("UPDATE market_bars SET open=3000, close=3000, high=3100 WHERE instrument_id=?", [inst])
    pack = tmp_path / "prefix"
    SignalExportTarget().export(
        tmp_path / "base" / "bundle", pack, market_db=s8_env["db_path"], slot=s8_env["slot"],
        target_positions=[dict(timestamp_utc=t0.isoformat(), session_id=_S0, instrument_id=inst, target_weight=0.3)],
    )

    def run(end_date):
        rc, res = _run_cli([
            "backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--end-date", end_date, "--output-root", str(tmp_path / "out"),
        ], capsys)
        assert rc == 0 and res["ok"], res.get("error")
        return read_execution_record(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))

    full, short = run(_S2), run(_S1)
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute("UPDATE market_bars SET close=3100 WHERE instrument_id=? AND timestamp_utc=?", [inst, s8_env["opens"][_S2]])
    changed = run(_S2)
    assert short.equity.equals(full.equity.slice(0, 2)) and short.equity.equals(changed.equity.slice(0, 2))
    assert changed.equity["equity"].to_pylist() == [1_000_000., 1_000_000., 1_010_000.]
    assert short.fills.equals(full.fills) and short.fills.equals(changed.fills)
    assert short.fills["qty"].to_pylist() == [10.0]


@pytest.mark.parametrize(("has_comparison", "gated"), [
    pytest.param(True, True, id="partial_coverage"),
    pytest.param(False, True, id="no_coverage"),
    pytest.param(True, False, id="partial_coverage_no_gate"),
])
def test_native_hold_with_missing_open_keeps_eod_mark(
    s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], has_comparison: bool, gated: bool,
) -> None:
    _add_rb_specs(s8_env)
    inst, opens = "RB2505.SHFE", s8_env["opens"]
    with duckdb.connect(str(s8_env["db_path"])) as db:
        db.execute(
            "UPDATE market_bars SET open=? WHERE instrument_id=? AND timestamp_utc=?",
            [3000.0 if has_comparison else None, inst, opens[_S0]],
        )
        db.execute("UPDATE market_bars SET open=NULL WHERE instrument_id=? AND timestamp_utc=?", [inst, opens[_S1]])
    pack, cfg = tmp_path / "hold", tmp_path / "hold.yaml"
    cfg.write_text(
        "backtest:\n  futures_execution:\n    missing_execution_bar_policy: hold\n"
        + ("  gate:\n    max_abs_weight_deviation: 0.01\n" if gated else ""),
        encoding="utf-8",
    )
    SignalExportTarget().export(
        tmp_path / "base" / "bundle",
        pack,
        market_db=s8_env["db_path"],
        slot=s8_env["slot"],
        target_positions=[
            {"timestamp_utc": opens[s].isoformat(), "session_id": s, "instrument_id": inst, "target_weight": 0.30}
            for s in ((_S0, _S1) if has_comparison else (_S0,))
        ],
    )
    rc, p = _run_cli(
        ["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--config", str(cfg), "--output-root", str(tmp_path / "out")],
        capsys,
    )
    loss = p["metrics"]["reconciliation"]
    assert loss["missing_reference_rows"] == 1 and loss["status"] == "incomplete"
    if gated:
        assert rc == harness_runner.EXIT_QUALITY_GATE and p["ok"] is False
        gate = p["metrics"]["gate"]
        assert gate["passed"] is False
        check, = gate["checks"]
        assert check["id"] == "max_abs_weight_deviation" and check["passed"] is False
        if not has_comparison:
            assert (loss["bar_count"], loss["compared_count"], loss["coverage"]) == (1, 0, 0.0)
            assert loss["mean_abs_deviation"] is None and loss["max_abs_deviation"] is None
            assert check["actual"] is None and "no valid reconciliation" in check["reason"]
            return
        assert check["actual"] <= check["threshold"]
        assert "incomplete reconciliation evidence" in check["reason"]
    else:
        assert rc == 0 and p["ok"] is True
    assert (loss["bar_count"], loss["compared_count"], loss["coverage"]) == (2, 1, 0.5)
    ref = next(a["path"] for a in p["artifacts"] if a["artifact_type"] == "execution_record")
    rec = read_execution_record(ref)
    assert len(rec.fills) == 1 and rec.daily_positions["qty"].to_pylist() == [10.0, 10.0]
    assert rec.equity["equity"].to_pylist() == pytest.approx([1_000_000, 1_002_000])


@pytest.mark.slow
def test_native_custom_calendar_requires_and_accepts_explicit_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from dataclasses import asdict
    from slots.cn_futures import build_cn_futures_slot

    db, _, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    days = {"start": "2025-12-15", "end": "2026-01-31"}
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_cn_futures_slot(conn, product_root="RB", slot_id="cn_futures_rb", **days)
    provider = {"provider": "cn_futures"}
    cfg: dict[str, Any] = {key: provider for key in ("universe", "aux_features", "microstructure")}
    cfg.update(
        schema_version=1,
        slot_id=slot.slot_id,
        calendar={**provider, "options": days},
        bar_feed={**provider, "options": {"product_root": "RB"}},
        execution_profile=asdict(slot.microstructure.execution_profile),
    )
    slot_file = tmp_path / "rb.json"
    slot_file.write_text(json.dumps(cfg), encoding="utf-8")
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE bar_catalog SET calendar_hash = ?", [slot.calendar.calendar_hash])
    day, pack = "2026-01-05", tmp_path / "custom_pack"
    t = slot.calendar.session_on(day, "ETH").segments[0][0]
    bundle, _ = _write_bundle(tmp_path / "custom", slot)
    SignalExportTarget().export(
        bundle,
        pack,
        market_db=db,
        slot=slot,
        target_positions=[
            dict(timestamp_utc=t.isoformat(), session_id=day, instrument_id="RB2605.SHFE", target_weight=0.31)
        ],
    )
    argv = ["backtest", "--backend", "vectorbt_native", "--bundle", str(pack), "--output-root", str(tmp_path / "out")]
    rc, p = _run_cli(argv, capsys)
    assert rc != 0 and "calendar_hash" in p["error"]["message"] and "--slot" in p["error"]["message"]
    assert _run_cli([*argv, "--slot", str(slot_file)], capsys)[0] == 0


def test_equity_slot_declaration_returns_structured_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from slots import build_slot_from_config
    from slots.jq_ashare_local import daily_slot_config
    from utils.market_db import load_market_db_profile_yaml

    day, cid = "2026-01-05", "000001.XSHE"
    profile = replace(
        load_market_db_profile_yaml("config/markets/cn_equity/database.yaml"),
        calendar_coverage=f"{day}..2026-01-09",
        profile_hash="",
    )
    db, cfg, pack = tmp_path / "market.duckdb", tmp_path / "slot.json", tmp_path / "pack"
    init_market_db(db, profile)
    cfg.write_text(json.dumps(daily_slot_config(start=day, end="2026-01-09").as_dict()), encoding="utf-8")
    with duckdb.connect(str(db)) as conn:
        slot = build_slot_from_config(cfg, connection=conn)
        ts = slot.calendar.session_on(day, "ETH").segments[0][0]
        conn.execute(
            "CREATE TABLE bars AS SELECT ? AS instrument_id, ? AS timestamp_utc, "
            "10.0 AS open, 12.0 AS high, 9.0 AS low, 11.0 AS close, 100 AS volume",
            [cid, ts],
        )
        register_entry(conn, CatalogEntry("1d", "bars", calendar_hash=slot.calendar.calendar_hash))
    bundle, _ = _write_bundle(tmp_path, slot)
    SignalExportTarget().export(
        bundle, pack, market_db=db, slot=slot,
        target_positions=[dict(timestamp_utc=ts.isoformat(), session_id=day, instrument_id=cid, target_weight=0.1)],
    )
    argv = [
        "backtest", "--bundle", str(pack), "--market-db", str(db),
        "--slot", str(cfg), "--output-root", str(tmp_path / "out"),
    ]
    rc, payload = _run_cli(argv, capsys)
    assert rc != 0 and payload["summary"]["reason"] == "backend_failed"


def _write_rb_rules(path: Path, *, fee_open: float = 3.0, fee_close: float = 3.0) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": "execution_rules.v1",
                "product_root_inference": "prefix_alpha",
                "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
                "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
                "products": {
                    "RB": {
                        "fee_mode": "per_lot",
                        "fee_open": fee_open,
                        "fee_close": fee_close,
                        "fee_close_today": 6.0,
                        "margin_rate": 0.1,
                        "limit_pct": 0.05,
                        "tick_size": 1.0,
                    }
                },
                "contracts": {},
            }
        ),
        encoding="utf-8",
    )
    return path


def _build_nautilus_1h_cli_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bar_rows: list[tuple[Any, ...]],
    signal_rows: list[dict[str, Any]],
    *,
    initial_prev_close: dict[str, float] | None = None,
    initial_capital: float = 100_000.0,
    fee_open: float = 3.0,
    fee_close: float = 3.0,
    frequency: str = "1h",
    include_rules_path: bool = True,
    bucket_strategy: str | None = None,
) -> tuple[Path, Path, Path, Path, Any]:
    from slots.cn_futures import build_cn_futures_slot
    from utils.bars.catalog import CatalogEntry, register_entry
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    profile = replace(
        load_market_db_profile_yaml("config/markets/cn_futures/database.yaml"),
        calendar_coverage="2025-12-01..2026-02-01",
        profile_hash="",
    )
    db = tmp_path / "market.duckdb"
    init_market_db(db, profile)
    with duckdb.connect(str(db)) as c:
        c.execute(
            "CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)"
        )
        c.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        c.execute(
            "CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, "
            "'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, "
            "'SHFE_Day' AS rth_reference_calendar, 'RB' AS product_root, 10.0 AS point_value, "
            "CASE WHEN instrument_id = 'RB2605.SHFE' THEN '2026-05' ELSE '2026-10' END AS contract_expiry, "
            "contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions "
            "FROM market_bars"
        )
        slot = build_cn_futures_slot(
            c, product_root="RB", slot_id="cn_futures_rb", currency="CNY", view="ETH",
        )
        register_entry(c, CatalogEntry(
            frequency, "market_bars", calendar_hash=slot.calendar.calendar_hash, bucket_strategy=bucket_strategy,
        ))
    bundle, _ = _write_bundle(tmp_path / f"bundle_{frequency}", slot, frequency=frequency)
    pack = tmp_path / "pack"
    SignalExportTarget().export(bundle, pack, target_positions=pd.DataFrame(signal_rows), market_db=db, slot=slot)
    rules = _write_rb_rules(tmp_path / "rb_rules.json", fee_open=fee_open, fee_close=fee_close)
    cids = sorted({str(r[0]) for r in bar_rows})
    bt_cfg: dict[str, Any] = {
        "initial_capital": initial_capital,
        "weight_tolerance": 1.0,
        "initial_prev_close": initial_prev_close or {cid: 100.0 for cid in cids},
    }
    if include_rules_path:
        bt_cfg["rules_path"] = str(rules)
    cfg = tmp_path / "nautilus.json"
    cfg.write_text(json.dumps({"backtest": bt_cfg}), encoding="utf-8")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(db)}}))
    return pack, cfg, tmp_path / "out", rules, slot


def _run_real_nautilus_cli(
    pack: Path, cfg: Path, out: Path, capsys: pytest.CaptureFixture[str], *, run_id: str | None = None
) -> tuple[int, dict[str, Any]]:
    argv = ["backtest", "--backend", "nautilus", "--bundle", str(pack), "--config", str(cfg), "--output-root", str(out)]
    if run_id:
        argv.extend(["--run-id", run_id])
    rc, res = _run_cli(argv, capsys)
    reason = (res.get("summary") or {}).get("reason")
    if reason in ("backend_env_missing", "backend_env_mismatch"):
        pytest.skip(f"Nautilus env unavailable ({reason}): {res.get('error')}; repair: {res['metrics']['repair_command']}")
    return rc, res


@pytest.mark.slow
@pytest.mark.parametrize("strategy,starts,ends", [
    ("session_clock", ["01:00", "02:00", "03:15", "06:15"], ["02:00", "03:15", "06:15", "07:00"]),
    ("segment_anchored", ["01:00", "02:00", "02:30", "05:30", "06:30"],
     ["02:00", "02:15", "03:30", "06:30", "07:00"]),
])
def test_hourly_snapshot_reaches_both_backends(tmp_path, monkeypatch, capsys, strategy, starts, ends) -> None:
    """C1/C2 (I2): verify execution plus the Nautilus Bar event times across breaks."""
    from tools.backtest_backends.nautilus import adapter

    inst = "RB2605.SHFE"
    start_ts = pd.DatetimeIndex([f"{_S2}T{t}:00Z" for t in starts])
    end_ts = pd.DatetimeIndex([f"{_S2}T{t}:00Z" for t in ends])
    rows = [(inst, t, "1h", 100., 104., 99., 100. if t != start_ts[-1] else 103., 200.) for t in start_ts]
    signal = [dict(timestamp_utc=start_ts[2], session_id=_S2, instrument_id=inst, target_weight=0.03)]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, rows, signal, fee_open=0., bucket_strategy=strategy,
    )
    native_cfg = tmp_path / "native.json"
    native_bt = {
        k: v for k, v in json.loads(cfg.read_text(encoding="utf-8"))["backtest"].items() if k != "rules_path"
    }
    native_cfg.write_text(json.dumps({"backtest": native_bt}), encoding="utf-8")
    args = ["backtest", "--bundle", str(pack), "--config", str(cfg), "--output-root", str(out)]
    rc, native = _run_cli(
        ["backtest", "--bundle", str(pack), "--config", str(native_cfg), "--output-root", str(out), "--backend", "vectorbt_native"],
        capsys,
    )
    assert rc == 0 and native["ok"], native.get("error")
    rc, nautilus = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and nautilus["ok"], nautilus.get("error")
    for payload in (native, nautilus):
        rec = read_execution_record(next(a["path"] for a in payload["artifacts"] if a["artifact_type"] == "execution_record"))
        assert rec.fills.select(["timestamp_utc", "price", "qty", "fee"]).to_pylist() == [
            dict(timestamp_utc=start_ts[2], price=100., qty=3., fee=0.),
        ]
        assert rec.equity["equity"][-1].as_py() == 100_090.

    sroot = tmp_path / "strategies"
    sroot.mkdir()
    (sroot / "bar_end.py").write_text(
        "from nautilus_trader.trading.strategy import Strategy, StrategyConfig\n"
        "class Observe(Strategy):\n"
        "    def __init__(self, ctx, params):\n"
        "        super().__init__(StrategyConfig())\n"
        f"        self.bar_type, self.ends = ctx['bar_types'][{inst!r}], []\n"
        "    def on_start(self): self.subscribe_bars(self.bar_type)\n"
        "    def on_bar(self, bar): self.ends.append(int(bar.ts_event))\n"
        f"    def on_stop(self): assert self.ends == {[int(t.value) for t in end_ts]}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(adapter, "STRATEGIES_DIR", sroot)
    rc, observed = _run_cli([*args, "--backend", "nautilus", "--strategy-ref", "bar_end:Observe"], capsys)
    assert rc == 0 and observed["ok"], observed.get("error")


@pytest.mark.slow
def test_nautilus_r1_real_profile_calendar_and_ce6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1 + CE #6: formal CN futures profile via real _resolve_slot (no slot mock) returns 1.231.0."""
    _, pack, _ = _build_cn_futures_v2_fixture(tmp_path, monkeypatch)
    rules = _write_rb_rules(tmp_path / "rb_rules.json")
    cfg = tmp_path / "nautilus.json"
    cfg.write_text(
        json.dumps(
            {
                "backtest": {
                    "rules_path": str(rules),
                    "weight_tolerance": 1.0,
                    "initial_prev_close": {"RB2605.SHFE": 3400.0, "RB2610.SHFE": 3450.0},
                }
            }
        ),
        encoding="utf-8",
    )
    rc, res = _run_real_nautilus_cli(pack, cfg, tmp_path / "out", capsys)
    assert rc == 0 and res["ok"], (res.get("summary"), res.get("error"), res.get("stderr_tail"))
    assert res["backend"] == "nautilus" and res["backend_version"] == "1.231.0"
    assert all(c["passed"] for c in res["metrics"]["import_checks"])
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    diag_path = rec_path.parent / "diagnostics.json"
    assert diag_path.is_file() and not (rec_path / "diagnostics.json").exists()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    run_log = json.loads((rec_path.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    assert diag["rejected_orders"] == run_log["rejected_orders"]
    assert res["metrics"]["diagnostics_path"] == str(diag_path)
    assert res["metrics"]["diagnostics"] == {
        "rejected_orders_count": len(run_log["rejected_orders"]),
        "margin_clipped_events": diag["margin_clipped_events"],
        "liquidation_count": diag["liquidation_count"],
        "open_deferred_rolls_at_end": diag["open_deferred_rolls_at_end"],
        "lot_floored_to_zero_events": diag["lot_floored_to_zero_events"],
    }
    # C4: deleting sidecar on cache hit returns defaults without error.
    diag_path.unlink()
    rc2, cached = _run_real_nautilus_cli(pack, cfg, tmp_path / "out", capsys, run_id="c4_cached")
    assert rc2 == 0 and cached["ok"] and cached["metrics"]["reused"] is True
    assert cached["metrics"]["diagnostics_path"] is None
    assert cached["metrics"]["diagnostics"] == {
        "rejected_orders_count": None,
        "margin_clipped_events": None,
        "liquidation_count": None,
        "open_deferred_rolls_at_end": None,
        "lot_floored_to_zero_events": None,
    }


@pytest.mark.slow
@pytest.mark.parametrize(
    "case,open_px,close_px,tw1,expect_fills,expect_pos,expect_side",
    [
        ("open_and_close_limit_up", 105.0, 105.0, 0.2, 1, 10.0, "BUY"),
        ("open_below_close_limit_up", 100.0, 105.0, 0.2, 2, 19.0, None),
        ("sell_at_lower_limit", 95.0, 95.0, 0.0, 1, 10.0, "SELL"),
    ],
)
def test_nautilus_ce2_price_limit_rejection_i6(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
    open_px: float,
    close_px: float,
    tw1: float,
    expect_fills: int,
    expect_pos: float,
    expect_side: str | None,
) -> None:
    """CE #2 (I6): buy/sell rejected at open limit up/down; filled when open is inside limits even if close hits limit."""
    cid, day = "RB2605.SHFE", "2026-01-05"
    from utils.market_db import load_market_db_profile_yaml
    from tests import test_backtest_backend_snapshot as s6

    cal = s6._make_slot(load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")).calendar
    t0 = pd.Timestamp(cal.session_on(day, "ETH").segments[0][0]).tz_convert("UTC")
    t1 = t0 + pd.Timedelta(hours=1)
    bars = [
        (cid, t0, "1h", 100.0, 100.0, 100.0, 100.0, 200.0),
        (cid, t1, "1h", open_px, max(open_px, close_px), min(open_px, close_px), close_px, 200.0),
    ]
    sigs = [
        {"timestamp_utc": t0, "session_id": day, "instrument_id": cid, "target_weight": 0.1},
        {"timestamp_utc": t1, "session_id": day, "instrument_id": cid, "target_weight": tw1},
    ]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(tmp_path, monkeypatch, bars, sigs)
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and res["ok"], (res.get("summary"), res.get("error"), res.get("stderr_tail"))
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    rec = read_execution_record(rec_path)
    assert rec.fills.num_rows == expect_fills
    assert rec.daily_positions["qty"].to_pylist() == [expect_pos]
    log = json.loads((rec_path.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    diag = json.loads((rec_path.parent / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag["rejected_orders"] == log["rejected_orders"]
    assert res["metrics"]["diagnostics"]["rejected_orders_count"] == len(log["rejected_orders"])
    if expect_side is not None:
        assert len(log["rejected_orders"]) == 1
        rej = log["rejected_orders"][0]
        assert (rej["contract_id"], rej["timestamp_ns"], rej["side"]) == (cid, int(t1.value), expect_side)
    else:
        assert log["rejected_orders"] == []


@pytest.mark.slow
def test_nautilus_ce5_spread_legs_and_reverse_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CE #5 & #5b: spread fills match exact (side, leg_id, spread_group_id, ts) and FuturesSpread ID (+1, -1)."""
    day = "2026-01-05"
    from utils.market_db import load_market_db_profile_yaml
    from tests import test_backtest_backend_snapshot as s6

    cal = s6._make_slot(load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")).calendar
    t0 = pd.Timestamp(cal.session_on(day, "ETH").segments[0][0]).tz_convert("UTC")
    bars = [
        ("RB2605.SHFE", t0, "1h", 100.0, 100.0, 100.0, 100.0, 200.0),
        ("RB2610.SHFE", t0, "1h", 100.0, 100.0, 100.0, 100.0, 200.0),
    ]
    sigs = [
        {"timestamp_utc": t0, "session_id": day, "instrument_id": "RB2605.SHFE", "target_weight": 0.2, "leg_id": "near", "spread_group_id": "G1"},
        {"timestamp_utc": t0, "session_id": day, "instrument_id": "RB2610.SHFE", "target_weight": -0.2, "leg_id": "far", "spread_group_id": "G1"},
    ]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(tmp_path, monkeypatch, bars, sigs)
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and res["ok"], (res.get("summary"), res.get("error"), res.get("stderr_tail"))
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    fills = read_execution_record(rec_path).fills.to_pandas()
    by_cid = {
        r["instrument_id"]: (r["side"], r["leg_id"], r["spread_group_id"], pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"))
        for r in fills.to_dict("records")
    }
    expected = {"RB2605.SHFE": ("BUY", "near", "G1", t0), "RB2610.SHFE": ("SELL", "far", "G1", t0)}
    assert by_cid == expected
    log = json.loads((rec_path.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    spread_info = log["spreads"]["G1"]
    assert spread_info["legs"] == [["RB2605.SHFE", 1], ["RB2610.SHFE", -1]]
    assert spread_info["instrument_id"] == "(1)RB2605___((1))RB2610.SHFE"


@pytest.mark.slow
def test_nautilus_r4_default_rules_change_invalidates_run_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R4: without rules_path, mutating DEFAULT_RULES_PATH invalidates run_key and updates per-lot fees."""
    day = "2026-01-05"
    from utils.contracts import execution_rules as exec_rules
    from utils.market_db import load_market_db_profile_yaml
    from tests import test_backtest_backend_snapshot as s6

    cal = s6._make_slot(load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")).calendar
    t0 = pd.Timestamp(cal.session_on(day, "ETH").segments[0][0]).tz_convert("UTC")
    bars = [
        ("RB2605.SHFE", t0, "1h", 100.0, 100.0, 100.0, 100.0, 200.0),
        ("RB2610.SHFE", t0, "1h", 100.0, 100.0, 100.0, 100.0, 200.0),
    ]
    sigs = [
        {"timestamp_utc": t0, "session_id": day, "instrument_id": "RB2605.SHFE", "target_weight": 0.04},
        {"timestamp_utc": t0, "session_id": day, "instrument_id": "RB2610.SHFE", "target_weight": 0.04},
    ]
    pack, cfg, out, rules, _ = _build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, bars, sigs, fee_open=3.0, include_rules_path=False
    )
    monkeypatch.setattr(exec_rules, "DEFAULT_RULES_PATH", rules)
    rc1, first = _run_real_nautilus_cli(pack, cfg, out, capsys, run_id="r1")
    assert rc1 == 0 and first["ok"], first
    _write_rb_rules(rules, fee_open=4.0)
    rc2, second = _run_real_nautilus_cli(pack, cfg, out, capsys, run_id="r2")
    assert rc2 == 0 and second["ok"], second
    assert second["metrics"]["reused"] is False
    assert first["metrics"]["run_key"] != second["metrics"]["run_key"]
    rec_path = next(a["path"] for a in second["artifacts"] if a["artifact_type"] == "execution_record")
    assert read_execution_record(rec_path).fills["fee"].to_pylist() == [16.0, 16.0]


def test_nautilus_r4b_nonzero_fee_rejected_pointing_to_rules_path(
    s8_env: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A7: nautilus rejects non-zero fee_rate before launch and points to rules_path."""
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"fee_rate": 0.0001}}), encoding="utf-8")
    called: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: called.append(a))
    rc, res = _run_cli(
        [
            "backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]),
            "--config", str(cfg), "--output-root", str(tmp_path / "out"),
        ],
        capsys,
    )
    assert rc == harness_runner.EXIT_PRECONDITION and res["ok"] is False
    assert res["summary"]["reason"] == "backend_failed" and called == []
    assert "rules_path" in res["error"]["message"]


@pytest.mark.parametrize("bt_cfg,match", [
    ({"lot_rounding": "trunc"}, "futures_execution.lot_rounding"),
    ({"lot_rounding": "floor"}, "futures_execution.lot_rounding"),
    ({"futures_execution": {"lot_rounding": "nearest"}}, "lot_rounding"),
    ({"futures_execution": {"roll_sizing": "match_notional"}}, "roll_sizing"),
    ({"futures_execution": {"maintenance_margin_rate": 0.08}}, "maintenance_margin_rate"),
    ({"futures_execution": {"margin_rates": {"RB": 0.2}}}, "margin_rates"),
    ({"futures_execution": {"margin_rate": 0.5}}, "margin_rate"),
])
def test_nautilus_rejects_unsupported_or_mismatched_config_pre_launch(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    bt_cfg: dict[str, Any], match: str,
) -> None:
    """A3/A8: unsupported options and mismatched margin rates fail pre-launch with EXIT_PRECONDITION."""
    rules = _write_rb_rules(tmp_path / "rb_rules.json")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), **bt_cfg}}), encoding="utf-8")
    called: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: called.append(a))
    monkeypatch.setattr(bt_handler, "export_backtest_snapshot", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("snapshot must not run")))
    rc, res = _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and not res["ok"] and res["summary"]["reason"] == "backend_failed" and not called and match in res["error"]["message"]


def test_root_only_margin_key_cannot_pass_shared_preflight() -> None:
    """A5/A8/I5: reject product-root alias; concrete override matches even on extra contracts."""
    from factor_synthesis.vectorbt_adapter.futures.types import FuturesExecutionConfig
    from utils.contracts.execution_rules import parse_execution_rules

    cid, extra = "RB2605.SHFE", "RB2610.SHFE"
    rules = parse_execution_rules({
        "schema_version": "execution_rules.v1", "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "products": {"RB": dict(fee_mode="per_lot", fee_open=0, fee_close=0, fee_close_today=0, tick_size=1, limit_pct=0.1, margin_rate=0.1)},
        "contracts": {cid: {"product_root": "RB", "margin_rate": 0.12}},
    })
    with pytest.raises(ValueError, match="margin_rates"):
        bt_cfg._validate_nautilus_margin_config(FuturesExecutionConfig(margin_rates={"RB": 0.12}, target_weight_basis="margin"), rules, [cid], slot=None)
    bt_cfg._validate_nautilus_margin_config(FuturesExecutionConfig(margin_rates={cid: 0.12}), rules, [cid, extra], slot=None)
    with pytest.raises(ValueError, match="margin_rates"):
        bt_cfg._validate_nautilus_margin_config(FuturesExecutionConfig(margin_rates={cid: 0.2}), rules, [cid], slot=None)


@pytest.mark.parametrize("alias", ["rb", "RB.SHFE"])
def test_margin_alias_fails_preflight(alias: str) -> None:
    from factor_synthesis.vectorbt_adapter.futures.types import FuturesExecutionConfig
    from utils.contracts.execution_rules import parse_execution_rules

    cid = "RB2605.SHFE"
    rules = parse_execution_rules({
        "schema_version": "execution_rules.v1", "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "products": {"RB": dict(fee_mode="per_lot", fee_open=0, fee_close=0,
                               fee_close_today=0, tick_size=1, limit_pct=0.1, margin_rate=0.1)},
        "contracts": {cid: {"product_root": "RB", "margin_rate": 0.12}},
    })
    cfg = FuturesExecutionConfig(margin_rates={alias: 0.1}, target_weight_basis="margin")
    with pytest.raises(ValueError, match="margin_rates"):
        bt_cfg._validate_nautilus_margin_config(cfg, rules, [cid], slot=None)


@pytest.mark.parametrize(("margin_rate_cfg", "expected_rc"), [(None, 0), (1.0, 2), (0.1, 0)])
def test_nautilus_explicit_margin_rate_one_checked_against_rules(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], margin_rate_cfg: float | None, expected_rc: int,
) -> None:
    """F5 (CB-6): explicit margin_rate=1.0 must fail closed against rules table margin_rate=0.1."""
    rules = tmp_path / "rb_rules.json"
    rules.write_text(json.dumps({
        "schema_version": "execution_rules.v1", "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "products": {"RB": dict(fee_mode="per_lot", fee_open=0, fee_close=0, fee_close_today=0,
                                tick_size=1, limit_pct=0.1, margin_rate=0.1)},
        "contracts": {},
    }), encoding="utf-8")
    fe: dict[str, Any] = {} if margin_rate_cfg is None else {"margin_rate": margin_rate_cfg}
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "futures_execution": fe}}), encoding="utf-8")
    rc, res = _run_cli([
        "backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]),
        "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run",
    ], capsys)
    assert rc == expected_rc, res
    if expected_rc != 0:
        assert res["summary"]["reason"] == "backend_failed" and "margin_rate" in res["error"]["message"]


@pytest.mark.parametrize("nested", [False, True])
def test_nautilus_rejects_top_k_margin_rate_one(
    s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], nested: bool
) -> None:
    """Gate1-R1 B5 (CB-6): nested top_k_strategy margin_rate=1.0 fails rules consistency."""
    top: dict[str, Any] = {"margin_rate": 1.0}
    if nested:
        top = {"futures_execution": top}
    rules = _write_rb_rules(tmp_path / "rb_rules.json")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "top_k_strategy": top}}), encoding="utf-8")
    rc, payload = _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]),
                            "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run"], capsys)
    assert rc == 2 and payload["summary"]["reason"] == "backend_failed"
    assert "must match rules table margin_rate" in payload["error"]["message"]


def test_equity_gate_uses_nominal_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Gate1-R1 B1 (I5): nominal equity execution ignores futures leverage in weight gate."""
    from slots.jq_ashare_local import build_jq_ashare_local
    from utils.market_db import load_market_db_profile_yaml

    day, cid = "2026-01-05", "000001.XSHE"
    db, pack, cfg = [tmp_path / n for n in ("market.duckdb", "pack", "bt.json")]
    prof = replace(load_market_db_profile_yaml("config/markets/cn_equity/database.yaml"),
                   calendar_coverage=f"{day}..2026-01-09", profile_hash="")
    init_market_db(db, prof)
    with duckdb.connect(str(db)) as conn:
        slot = build_jq_ashare_local(conn, start=day, end="2026-01-09")
        ts = slot.calendar.session_on(day, "ETH").segments[0][0]
        conn.execute("CREATE TABLE bars AS SELECT ? AS instrument_id, ? AS timestamp_utc, "
                     "100.0 AS open, 100.0 AS high, 100.0 AS low, 100.0 AS close, 1000 AS volume", [cid, ts])
        register_entry(conn, CatalogEntry("1d", "bars", calendar_hash=slot.calendar.calendar_hash))
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_jq_ashare_local(conn, start=day, end="2026-01-09")
        bundle, _ = _write_bundle(tmp_path, slot)
        SignalExportTarget().export(bundle, pack, market_db=db, slot=slot, target_positions=[
            dict(timestamp_utc=ts.isoformat(), session_id=day, instrument_id=cid, target_weight=0.1)])
        monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: slot)
        cfg.write_text(json.dumps({"backtest": {"futures_execution": {"leverage": 2.0},
                                                "gate": {"max_abs_weight_deviation": 0.01}}}), encoding="utf-8")
        rc, res = _run_cli(["backtest", "--bundle", str(pack), "--market-db", str(db),
                            "--config", str(cfg), "--output-root", str(tmp_path / "out")], capsys)
    assert rc == 0 and res["metrics"]["gate"]["checks"][0]["actual"] == 0.0


def test_nautilus_concrete_margin_override_passes_post_snapshot_recheck(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """post-snapshot recheck validates margin_rates against signal|snapshot union."""
    rules = tmp_path / "rb_override.json"
    rules.write_text(json.dumps({
        "schema_version": "execution_rules.v1", "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "products": {"RB": dict(fee_mode="per_lot", fee_open=0, fee_close=0, fee_close_today=0, tick_size=1, limit_pct=0.1, margin_rate=0.1)},
        "contracts": {"RB2505.SHFE": {"product_root": "RB", "margin_rate": 0.12}},
    }), encoding="utf-8")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "futures_execution": {"margin_rates": {"RB2505.SHFE": 0.12}}}}), encoding="utf-8")
    orig_export = bt_handler.export_backtest_snapshot
    launched: list[bool] = []
    monkeypatch.setattr(bt_handler, "export_backtest_snapshot", lambda *a, **kw: SimpleNamespace(**{**orig_export(*a, **kw).__dict__, "instruments": ("RB2505.SHFE", "RB2510.SHFE")}))
    monkeypatch.setattr(bt_handler, "get_backend", lambda *_: SimpleNamespace(runner_source_path=lambda: Path(__file__)))
    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: SimpleNamespace(status="ok", lockfile_sha256="a" * 64))
    monkeypatch.setattr(bt_exec, "launch_backend", lambda *a, **kw: (launched.append(True), LaunchResult(False, BackendId.NAUTILUS, 2, failure_reason=FailureReason.BACKEND_FAILED))[1])
    _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / "out")], capsys)
    assert launched == [True]


def test_nautilus_forwards_missing_bar_and_roll_fallback_policies(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """non-native Nautilus forwards missing_execution_bar_policy & roll_close_fallback_policy and hashes run_key."""
    rules = _write_rb_rules(tmp_path / "rb_rules.json")
    monkeypatch.setattr(bt_handler, "get_backend", lambda *_: SimpleNamespace(runner_source_path=lambda: Path(__file__)))
    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: SimpleNamespace(status="ok", lockfile_sha256="a" * 64))
    captured: list[tuple[dict[str, Any], str]] = []
    monkeypatch.setattr(
        bt_exec, "launch_backend",
        lambda *a, **kw: (
            captured.append((kw["run_spec"], Path(kw["execution_dir"]).name)),
            LaunchResult(False, BackendId.NAUTILUS, 3, "rk", failure_reason=FailureReason.BACKEND_FAILED,
                         error="backend subprocess exited with code 3",
                         stderr="nautilus runner runtime error: Missing physical roll exit open bar for 'RB2505.SHFE'"),
        )[1],
    )
    for idx, fe in enumerate(({}, {"missing_execution_bar_policy": "hold", "roll_close_fallback_policy": "last_close"})):
        cfg = tmp_path / f"bt_{idx}.json"
        cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "futures_execution": fe}}), encoding="utf-8")
        rc, res = _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / f"out_{idx}")], capsys)
        assert rc == harness_runner.EXIT_EXECUTION and not res["ok"] and res["summary"]["reason"] == "backend_failed"
        assert "RB2505.SHFE" in res["error"]["message"]
    assert captured[0][0]["missing_execution_bar_policy"] == "raise" and captured[0][0]["roll_close_fallback_policy"] == "raise"
    assert captured[1][0]["missing_execution_bar_policy"] == "hold" and captured[1][0]["roll_close_fallback_policy"] == "last_close"
    assert captured[0][1] != captured[1][1]


def test_nautilus_margin_and_liquidation_harness_errors(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """B3/B6: matching maintenance_margin_rate passes preflight; launch stderr surfaces in error message."""
    rules = tmp_path / "rb_mm.json"
    rules.write_text(json.dumps({
        "schema_version": "execution_rules.v1", "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "products": {"RB": dict(fee_mode="per_lot", fee_open=0, fee_close=0, fee_close_today=0,
                                tick_size=1, limit_pct=0.1, margin_rate=0.1, maintenance_margin_rate=0.08)},
        "contracts": {},
    }), encoding="utf-8")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "futures_execution": {
        "maintenance_margin_rate": 0.08, "insufficient_margin_policy": "raise", "liquidation_policy": "raise",
    }}}), encoding="utf-8")
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(bt_handler, "get_backend", lambda *_: SimpleNamespace(runner_source_path=lambda: Path(__file__)))
    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: SimpleNamespace(status="ok", lockfile_sha256="a" * 64))
    monkeypatch.setattr(
        bt_exec, "launch_backend",
        lambda *a, **kw: (
            captured.append(kw["run_spec"]),
            LaunchResult(False, BackendId.NAUTILUS, 3, "rk", failure_reason=FailureReason.BACKEND_FAILED,
                         error="backend subprocess exited with code 3",
                         stderr="nautilus runner runtime error: Insufficient margin for [RB2505.SHFE]: required=150000.00"),
        )[1],
    )
    out_root = tmp_path / "out"
    rc, res = _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(out_root)], capsys)
    assert rc == harness_runner.EXIT_EXECUTION and not res["ok"] and res["summary"]["reason"] == "backend_failed"
    assert "RB2505.SHFE" in res["error"]["message"] and "150000.00" in res["error"]["message"]
    assert captured and captured[0]["insufficient_margin_policy"] == "raise" and captured[0]["liquidation_policy"] == "raise"
    assert not list(out_root.rglob("execution_record"))


@pytest.mark.parametrize("opts,native,field", [
    ({"execution_mode": "nominal_weight"}, False, "execution_mode"),
    ({"leverage": 2.0}, True, "leverage"),
    ({"target_weight_basis": "margin"}, True, "target_weight_basis"),
    ({"insufficient_margin_policy": "raise"}, True, "insufficient_margin_policy"),
    ({"liquidation_policy": "record"}, True, "liquidation_policy"),
    ({"missing_execution_bar_policy": "hold"}, True, "missing_execution_bar_policy"),
    ({"roll_close_fallback_policy": "last_close"}, True, "roll_close_fallback_policy"),
])
def test_nautilus_rejects_ignored_execution_options(
    s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], opts: dict[str, Any], native: bool, field: str,
) -> None:
    """explicit nominal_weight and ignored native-strategy options fail pre-launch."""
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"backtest": {"futures_execution": opts}}), encoding="utf-8")
    argv = ["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run"]
    if native:
        argv += ["--strategy-ref", "active_passive_chase:ActivePassiveChaseStrategy"]
    rc, res = _run_cli(argv, capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and res["summary"]["reason"] == "backend_failed" and field in res["error"]["message"]


def test_nautilus_accepts_matching_margin_rate_and_rejects_1w_before_snapshot(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A8/A9: matching margin_rate=0.1 passes pre-check; weekly 1w fails before snapshot export."""
    rules = _write_rb_rules(tmp_path / "rb_rules.json")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "futures_execution": {"margin_rate": 0.1, "lot_rounding": "floor"}}}), encoding="utf-8")
    seen_env: list[str] = []
    monkeypatch.setattr(bt_handler, "get_backend", lambda *_: object())
    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: (seen_env.append("checked"), SimpleNamespace(status="backend_env_missing", detail="stop", repair_command="sync", env_dir=tmp_path, lockfile_sha256="a"*64, recorded_sha256=None))[1])
    rc_ok, res_ok = _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / "out_ok")], capsys)
    assert seen_env == ["checked"] and res_ok["summary"]["reason"] == "backend_env_missing" and rc_ok != 0
    sig_w = tmp_path / "pack_1w"
    b_w, _ = _write_bundle(tmp_path / "b_1w", s8_env["slot"], frequency="1w")
    SignalExportTarget().export(b_w, sig_w, market_db=s8_env["db_path"], slot=s8_env["slot"], target_positions=[{"timestamp_utc": s8_env["opens"][_S0].isoformat(), "session_id": _S0, "instrument_id": "RB2505.SHFE", "target_weight": 0.1}])
    monkeypatch.setattr(bt_handler, "export_backtest_snapshot", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("snapshot must not run")))
    rc_w, res_w = _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(sig_w), "--output-root", str(tmp_path / "out_w")], capsys)
    assert rc_w == harness_runner.EXIT_PRECONDITION and not res_w["ok"] and "1w" in res_w["error"]["message"]


def test_nautilus_run_key_sensitive_to_exec_fields(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A10: changing leverage, target_weight_basis, slippage_rate, or lot_rounding alters run_key."""
    from tools.backtest_backends.launcher import compute_run_key

    rules = _write_rb_rules(tmp_path / "rb_rules.json")
    monkeypatch.setattr(bt_handler, "get_backend", lambda *_: SimpleNamespace(runner_source_path=lambda: Path(__file__)))
    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: SimpleNamespace(status="ok", lockfile_sha256="a" * 64))

    captured_keys: list[str] = []
    captured_specs: list[dict[str, Any]] = []

    def _capture_spec(_adapter: Any, **kw: Any) -> LaunchResult:
        captured_specs.append(dict(kw["run_spec"]))
        rk = compute_run_key(
            bundle_hash=kw["bundle_hash"], snapshot_manifest_sha256=kw["snapshot_manifest_sha256"],
            run_spec=kw["run_spec"], lockfile_sha256="a" * 64, runner_source_sha256=backend_sha256(Path(__file__)),
        )
        captured_keys.append(rk)
        return LaunchResult(False, BackendId.NAUTILUS, 2, failure_reason=FailureReason.BACKEND_FAILED, run_key=rk)

    monkeypatch.setattr(bt_exec, "launch_backend", _capture_spec)
    variants = [
        {"rules_path": str(rules)},
        {"rules_path": str(rules), "futures_execution": {"leverage": 2.0}},
        {"rules_path": str(rules), "futures_execution": {"target_weight_basis": "margin"}},
        {"rules_path": str(rules), "slippage_rate": 0.001},
    ]
    for i, v in enumerate(variants):
        cfg = tmp_path / f"v{i}.json"
        cfg.write_text(json.dumps({"backtest": v}), encoding="utf-8")
        _run_cli(["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / f"o{i}")], capsys)
    assert len(set(captured_keys)) == len(variants) and captured_specs[0]["lot_rounding"] == "floor"
    lr_key = compute_run_key(bundle_hash="b" * 64, snapshot_manifest_sha256="s" * 64, run_spec={**captured_specs[0], "lot_rounding": "nearest"}, lockfile_sha256="a" * 64, runner_source_sha256=backend_sha256(Path(__file__)))
    base_key = compute_run_key(bundle_hash="b" * 64, snapshot_manifest_sha256="s" * 64, run_spec=captured_specs[0], lockfile_sha256="a" * 64, runner_source_sha256=backend_sha256(Path(__file__)))
    assert lr_key != base_key


@pytest.mark.slow
def test_nautilus_a4_a5_a6_dual_backend_leverage_margin_slippage_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A4/A5/A6 (I5): leverage, margin basis, and slippage match vectorbt_native on the same signal pack."""
    _skip_without_nautilus_env()
    from tests import test_backtest_backend_snapshot as s6
    from utils.market_db import load_market_db_profile_yaml

    cal = s6._make_slot(load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")).calendar
    days = ["2026-01-05", "2026-01-06"]
    t0, t1 = (pd.Timestamp(cal.session_on(d, "ETH").segments[0][0]).tz_convert("UTC") for d in days)
    te0, te1 = (pd.Timestamp(cal.bar_grid("1h", d, d, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"].iloc[-1]).tz_convert("UTC") for d in days)
    bars = [
        ("RB2605.SHFE", t0, "1h", 3400.0, 3420.0, 3390.0, 3420.0, 500.0),
        ("RB2605.SHFE", te0, "1h", 3420.0, 3420.0, 3420.0, 3420.0, 500.0),
        ("RB2605.SHFE", t1, "1h", 3420.0, 3450.0, 3410.0, 3450.0, 500.0),
        ("RB2605.SHFE", te1, "1h", 3450.0, 3450.0, 3450.0, 3450.0, 500.0),
    ]
    sigs = [
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.1},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
    ]
    fee_r = 1e-7
    pack, _, out_root, rules, _ = _build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, bars, sigs, initial_capital=1_000_000.0, fee_open=fee_r,
        initial_prev_close={"RB2605.SHFE": 3400.0},
    )
    rules.write_text(json.dumps({
        "schema_version": "execution_rules.v1", "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"}, "contracts": {},
        "products": {"RB": {"fee_mode": "notional_rate", "fee_open": fee_r, "fee_close": fee_r, "fee_close_today": fee_r, "margin_rate": 0.1, "limit_pct": 0.1, "tick_size": 1.0}},
    }), encoding="utf-8")

    def _run_pair(name: str, *, lev: float = 1.0, basis: str = "notional", slip: float = 0.0) -> dict[str, Any]:
        recs: dict[str, Any] = {}
        for be in ("vectorbt_native", "nautilus"):
            bt: dict[str, Any] = {
                "initial_capital": 1_000_000.0, "weight_tolerance": 20.0, "slippage_rate": slip,
                "fee_rate": fee_r if be == "vectorbt_native" else 0.0,
                "futures_execution": {"lot_rounding": "floor", "leverage": lev, "target_weight_basis": basis, "margin_rate": 0.1},
            }
            if be == "nautilus":
                bt["rules_path"] = str(rules)
                bt["initial_prev_close"] = {"RB2605.SHFE": 3400.0}
            cfg = tmp_path / f"{name}_{be}.json"
            cfg.write_text(json.dumps({"backtest": bt}), encoding="utf-8")
            rc, res = _run_cli(["backtest", "--backend", be, "--bundle", str(pack), "--config", str(cfg), "--output-root", str(out_root), "--run-id", f"{name}_{be}"], capsys)
            assert rc == 0 and res["ok"], f"{name}/{be}: {res.get('error')} {res.get('stderr_tail')}"
            recs[be] = read_execution_record(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
        eq_v = recs["vectorbt_native"].equity.to_pandas().groupby("session_date", sort=True)["equity"].last()
        eq_n = recs["nautilus"].equity.to_pandas().groupby("session_date", sort=True)["equity"].last()
        for a, b in zip(eq_v.tolist(), eq_n.tolist()):
            assert abs(a - b) / max(abs(a), abs(b), 1.0) <= 1e-6, f"{name}: {a} vs {b}"
        assert recs["nautilus"].fills["qty"].to_pylist() == recs["vectorbt_native"].fills["qty"].to_pylist()
        return recs

    r_base = _run_pair("a4_lev1", lev=1.0)
    assert r_base["nautilus"].costs["commission"].to_pylist()[0] == pytest.approx(0.0068, abs=1e-9)
    r_lev2 = _run_pair("a4_lev2", lev=2.0)
    assert r_base["nautilus"].fills["qty"].to_pylist() == [2.0, 2.0]
    assert r_lev2["nautilus"].fills["qty"].to_pylist() == [5.0, 5.0]

    r_margin = _run_pair("a5_margin", lev=1.0, basis="margin")
    assert r_margin["nautilus"].fills["qty"].to_pylist() == [29.0, 29.0]

    r_slip = _run_pair("a6_slip", lev=1.0, basis="notional", slip=0.001)
    base_df = r_base["nautilus"].fills.to_pandas()
    fills_df = r_slip["nautilus"].fills.to_pandas()
    exp_slip_px = [
        px * (1.0 + 0.001) if side == "BUY" else px * (1.0 - 0.001)
        for px, side in zip(base_df["price"].tolist(), base_df["side"].tolist())
    ]
    assert fills_df["price"].tolist() == pytest.approx(exp_slip_px, abs=1e-9)
    exp_slip_fees = (fills_df["qty"].abs() * fills_df["price"] * fills_df["multiplier"] * fee_r).tolist()
    assert fills_df["fee"].tolist() == pytest.approx(exp_slip_fees, abs=1e-12)
    assert r_slip["nautilus"].costs["commission"].to_pylist() == pytest.approx(exp_slip_fees, abs=1e-12)
    expected_slip_by_day = [
        abs(rec_px - raw_px) * abs(q) * mult
        for rec_px, raw_px, q, mult in zip(fills_df["price"], base_df["price"], fills_df["qty"], fills_df["multiplier"])
    ]
    assert r_slip["nautilus"].costs["slippage"].to_pylist() == pytest.approx(expected_slip_by_day, abs=1e-9)
    eq0 = r_base["nautilus"].equity.to_pandas().set_index("session_date")["equity"]
    eqs = r_slip["nautilus"].equity.to_pandas().set_index("session_date")["equity"]
    base_comm = r_base["nautilus"].costs["commission"].to_pylist()
    slip_comm = r_slip["nautilus"].costs["commission"].to_pylist()
    cum_delta = pd.Series([s + (sc - bc) for s, sc, bc in zip(expected_slip_by_day, slip_comm, base_comm)], index=days).cumsum()
    for d in days:
        assert (eq0.loc[d] - eqs.loc[d]) == pytest.approx(cum_delta.loc[d], abs=1e-6)
    r_sub = _run_pair("a6_subcent", lev=1.0, basis="notional", slip=1e-7)
    sub_df = r_sub["nautilus"].fills.to_pandas()
    exp_sub_px = [
        px * (1.0 + 1e-7) if side == "BUY" else px * (1.0 - 1e-7)
        for px, side in zip(base_df["price"].tolist(), base_df["side"].tolist())
    ]
    assert sub_df["price"].tolist() == pytest.approx(exp_sub_px, abs=1e-12)
    sub_exp = [
        abs(rec_px - raw_px) * abs(q) * mult
        for rec_px, raw_px, q, mult in zip(sub_df["price"], base_df["price"], sub_df["qty"], sub_df["multiplier"])
    ]
    assert r_sub["nautilus"].costs["slippage"].to_pylist() == pytest.approx(sub_exp, abs=1e-12)
    eq_sub = r_sub["nautilus"].equity.to_pandas().set_index("session_date")["equity"]
    sub_comm = r_sub["nautilus"].costs["commission"].to_pylist()
    assert (eq0.loc[days[0]] - eq_sub.loc[days[0]]) == pytest.approx(sub_exp[0] + (sub_comm[0] - base_comm[0]), abs=1e-9)


@pytest.mark.slow
def test_nautilus_limit_rejection_precedes_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """price-limit rejection runs before _OPEN_TICK_QTY capacity check."""
    cid, day = "RB2605.SHFE", "2026-01-05"
    t = pd.Timestamp("2026-01-05T01:00:00Z")
    bars = [(cid, t, "1h", 21.0, 21.0, 21.0, 21.0, 200.0)]
    sigs = [dict(timestamp_utc=t, session_id=day, instrument_id=cid, target_weight=1.0)]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, bars, sigs,
        initial_capital=3_000_000_000, initial_prev_close={cid: 20.0},
    )
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and res["ok"], (res.get("summary"), res.get("error"), res.get("stderr_tail"))
    record = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    assert read_execution_record(record).fills.num_rows == 0
    log = json.loads((record.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    (rejection,) = log["rejected_orders"]
    assert (rejection["contract_id"], rejection["side"], rejection["timestamp_ns"]) == (cid, "BUY", t.value)


@pytest.mark.parametrize("prev_close", [None, True, 0.0, -1.0, 10**309])
def test_nautilus_invalid_initial_prev_close(
    s8_env: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    prev_close: Any,
) -> None:
    """invalid initial_prev_close fails closed with backend_failed naming field and contract."""
    rules = _write_rb_rules(tmp_path / "rules.json")
    cfg = tmp_path / "bt.json"
    cfg.write_text(
        json.dumps(
            {
                "backtest": {
                    "rules_path": str(rules),
                    "initial_prev_close": {"RB2605.SHFE": prev_close, "RB2610.SHFE": 3450.0},
                }
            }
        ),
        encoding="utf-8",
    )
    called: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: called.append(a))
    rc, res = _run_real_nautilus_cli(s8_env["signal_v2"], cfg, tmp_path / "out", capsys)
    assert rc != 0 and res["summary"]["reason"] == "backend_failed" and called == []
    assert "initial_prev_close" in res["error"]["message"] and "RB2605.SHFE" in res["error"]["message"]


@pytest.mark.parametrize("with_partial_row", [True, False])
def test_last_close_is_importable(tmp_path, monkeypatch, capsys, with_partial_row):
    from tests.test_backtest_backend_nautilus_runner import _bar, _bar_missing_open, _sig
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, end1, t1, end2 = map(pd.Timestamp, [
        "2026-01-05 01:00Z", "2026-01-05 06:30Z", "2026-01-05 13:00Z", "2026-01-06 06:30Z",
    ])
    bars = [_bar(t0, a, 100, 101), _bar(end1, a, 101, 101), _bar(t1, b), _bar(end2, b)]
    bars += [_bar_missing_open(t1, a, 102) if with_partial_row else _bar(end2, a, 102, 102)]
    sigs = [_sig(t0, .05, a, d1), _sig(t1, .05, b, d2)]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(tmp_path, monkeypatch, bars, sigs, fee_open=0.)
    data = json.loads(cfg.read_text())
    data["backtest"]["futures_execution"] = {"roll_close_fallback_policy": "last_close"}
    cfg.write_text(json.dumps(data))
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and res["ok"], res.get("error")
    rec = read_execution_record(next(x["path"] for x in res["artifacts"] if x["artifact_type"] == "execution_record"))
    assert [(f["qty"], f["price"]) for f in rec.fills.to_pylist()
            if f["instrument_id"] == a and f["side"] == "SELL"] == [(5., 101.)]
    assert [(p["instrument_id"], p["qty"]) for p in rec.daily_positions.to_pylist()
            if p["session_date"] == d2] == [(b, 5.)]


@pytest.mark.parametrize("policy", ["hold", "raise"])
def test_policy_when_target_bar_row_is_absent(tmp_path, monkeypatch, capsys, policy):
    from tests.test_backtest_backend_nautilus_runner import _bar, _sig
    a, d1, d2 = "RB2605.SHFE", "2026-01-05", "2026-01-06"
    t0, end1, t1, end2 = map(pd.Timestamp, [
        "2026-01-05 01:00Z", "2026-01-05 06:30Z", "2026-01-05 13:00Z", "2026-01-06 06:30Z",
    ])
    bars = [_bar(t0, a, 100, 101), _bar(end1, a, 101, 101), _bar(end2, a, 102, 102)]
    sigs = [_sig(t0, .05, a, d1), _sig(t1, .10, a, d2)]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(tmp_path, monkeypatch, bars, sigs, fee_open=0.)
    data = json.loads(cfg.read_text())
    data["backtest"]["futures_execution"] = {"missing_execution_bar_policy": policy}
    cfg.write_text(json.dumps(data))
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    if policy == "raise":
        assert rc == harness_runner.EXIT_EXECUTION and res["summary"]["reason"] == "backend_failed"
        assert "Missing physical execution open bar" in res["error"]["message"]
        assert a in res["error"]["message"] and str(t1.value) in res["error"]["message"]
        assert not list(out.rglob("execution_record"))
    else:
        assert rc == 0 and res["ok"], res.get("error")
        rec = read_execution_record(next(x["path"] for x in res["artifacts"] if x["artifact_type"] == "execution_record"))
        assert rec.fills.num_rows == 1
        assert [(p["instrument_id"], p["qty"]) for p in rec.daily_positions.to_pylist()
                if p["session_date"] == d2] == [(a, 5.)]


def test_first_missing_open_raises_before_later_fill(tmp_path, monkeypatch, capsys):
    from tests.test_backtest_backend_nautilus_runner import _bar, _bar_missing_open, _sig
    d, a = "2026-01-05", "RB2605.SHFE"
    t0, t1, end = map(pd.Timestamp, ["2026-01-05 01:00Z", "2026-01-05 02:30Z", "2026-01-05 06:30Z"])
    bars = [_bar_missing_open(t0, a, 100), _bar(t1, a), _bar(end, a)]
    sigs = [_sig(t0, .05, a, d), _sig(t1, .05, a, d)]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(tmp_path, monkeypatch, bars, sigs, fee_open=0.)
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == harness_runner.EXIT_EXECUTION and res["summary"]["reason"] == "backend_failed"
    assert a in res["error"]["message"] and str(t0.value) in res["error"]["message"]
    assert not list(out.rglob("execution_record"))


@pytest.mark.slow
@pytest.mark.parametrize("old_tw", [None, 0.0, 0.001])
def test_locked_old_leg_does_not_open_replacement(tmp_path, monkeypatch, capsys, old_tw):
    from tests.test_backtest_backend_nautilus_runner import _bar, _sig
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, end1, t1, end2 = map(pd.Timestamp, [
        "2026-01-05 01:00Z", "2026-01-05 06:30Z", "2026-01-05 13:00Z", "2026-01-06 06:30Z",
    ])
    bars = [_bar(t0, a), _bar(end1, a), _bar(t1, a, 95, 95), _bar(end2, a, 95, 95), _bar(t1, b), _bar(end2, b)]
    sigs = [_sig(t0, .05, a, d1), *([_sig(t1, old_tw, a, d2)] if old_tw is not None else []), _sig(t1, .05, b, d2)]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(tmp_path, monkeypatch, bars, sigs, fee_open=0.)
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and res["ok"], res.get("error")
    rec = read_execution_record(next(x["path"] for x in res["artifacts"] if x["artifact_type"] == "execution_record"))
    assert rec.fills.num_rows == 1
    assert [(p["instrument_id"], p["qty"]) for p in rec.daily_positions.to_pylist()
            if p["session_date"] == d2] == [(a, 5.)]


@pytest.mark.slow
def test_last_close_completed_at_signal_timestamp(tmp_path, monkeypatch, capsys):
    from tests.test_backtest_backend_nautilus_runner import _bar, _bar_missing_open, _sig
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, end1, night, prev, roll = map(pd.Timestamp, [
        "2026-01-05 01:00Z", "2026-01-05 06:30Z", "2026-01-05 13:00Z", "2026-01-06 05:30Z", "2026-01-06 06:30Z",
    ])
    bars = [_bar(t0, a), _bar(end1, a), _bar(night, b), _bar_missing_open(prev, a, 101), _bar_missing_open(roll, a, 103)]
    sigs = [_sig(t0, .05, a, d1), _sig(roll, 0., b, d2)]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(tmp_path, monkeypatch, bars, sigs, fee_open=0.)
    settings = json.loads(cfg.read_text())
    settings["backtest"]["futures_execution"] = {"roll_close_fallback_policy": "last_close"}
    cfg.write_text(json.dumps(settings))
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and res["ok"], res.get("error")
    rec = read_execution_record(next(x["path"] for x in res["artifacts"] if x["artifact_type"] == "execution_record"))
    assert [(f["qty"], f["price"]) for f in rec.fills.to_pylist() if f["instrument_id"] == a and f["side"] == "SELL"] == [(5., 101.)]
    assert [p for p in rec.daily_positions.to_pylist() if p["session_date"] == d2] == []


@pytest.mark.slow
@pytest.mark.parametrize("frequency", ["1d", "1h"])
def test_roll_close_fallback_missing_entire_session(tmp_path, monkeypatch, capsys, frequency):
    """F1/F2 (I3/I6): Real Nautilus CLI + importer pass when rolled old leg has zero bars all day."""
    from utils.session_calendar import SessionCalendar

    d0, d1, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    cal = SessionCalendar("SHFE_RB", "2025-12-01", "2026-02-01", rth_reference_calendar="SHFE_Day")
    o0 = cal.session_on(d0, "ETH").segments[0][0]
    o1 = cal.session_on(d1, "ETH").segments[0][0]
    if frequency == "1d":
        bars = [
            (a, o0, "1d", 4000.0, 4060.0, 3990.0, 4040.0, 1000.0),
            (b, o1, "1d", 4050.0, 4120.0, 4040.0, 4100.0, 1000.0),
        ]
        sig_t0, sig_t1, fee_close, slip_rate = o0, o1, 0.0, 0.0
    else:
        sig_t0, end0 = pd.Timestamp("2026-01-05T01:00Z"), pd.Timestamp("2026-01-05T06:30Z")
        sig_t1, end1 = pd.Timestamp("2026-01-05T13:00Z"), pd.Timestamp("2026-01-06T06:30Z")
        bars = [
            (a, sig_t0, "1h", 4000.0, 4060.0, 3990.0, 4040.0, 1000.0),
            (a, end0, "1h", 4040.0, 4050.0, 4030.0, 4040.0, 1000.0),
            (b, sig_t1, "1h", 4050.0, 4120.0, 4040.0, 4100.0, 1000.0),
            (b, end1, "1h", 4100.0, 4110.0, 4090.0, 4100.0, 1000.0),
        ]
        fee_close, slip_rate = 3.0, 0.0005
    sigs = [
        {"timestamp_utc": sig_t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": a, "target_weight": 0.40},
        {"timestamp_utc": sig_t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d1, "instrument_id": b, "target_weight": 0.40},
    ]
    pack, cfg, out, _, _ = _build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, bars, sigs,
        initial_capital=1_000_000.0, initial_prev_close={a: 4000.0, b: 4050.0},
        fee_open=0.0, fee_close=fee_close, frequency=frequency,
    )
    settings = json.loads(cfg.read_text(encoding="utf-8"))
    settings["backtest"]["slippage_rate"] = slip_rate
    settings["backtest"]["futures_execution"] = {"roll_close_fallback_policy": "last_close"}
    cfg.write_text(json.dumps(settings), encoding="utf-8")
    rc, res = _run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc == 0 and res["ok"], res.get("error")
    rec = read_execution_record(next(x["path"] for x in res["artifacts"] if x["artifact_type"] == "execution_record"))
    fills = rec.fills.to_pylist()
    assert [(f["instrument_id"], f["side"], f["qty"]) for f in fills] == [
        (a, "BUY", 10.0), (a, "SELL", 10.0), (b, "BUY", 9.0),
    ]
    exp_px = [4000.0 * (1.0 + slip_rate), 4040.0, 4050.0 * (1.0 + slip_rate)]
    assert [f["price"] for f in fills] == pytest.approx(exp_px, abs=1e-9)
    pos_by_day: dict[str, dict[str, float]] = {}
    for p in rec.daily_positions.to_pylist():
        pos_by_day.setdefault(p["session_date"], {})[p["instrument_id"]] = p["qty"]
    assert pos_by_day == {d0: {a: 10.0}, d1: {b: 9.0}}
    if frequency == "1d":
        assert rec.equity["equity"].to_pylist() == pytest.approx([1_004_000.0, 1_008_500.0])
        assert rec.equity["pnl"].to_pylist() == pytest.approx([4_000.0, 4_500.0])
    else:
        # Decision #1 three-step slippage + explicit zero-slippage roll_close_fallback (SELL 10 @ 4040.0).
        fee_fb_a = 10.0 * fee_close
        slip_open_a = abs(exp_px[0] - 4000.0) * 10.0 * 10.0
        slip_open_b = abs(exp_px[2] - 4050.0) * 9.0 * 10.0
        assert [f["fee"] for f in fills] == pytest.approx([0.0, fee_fb_a, 0.0], abs=1e-9)
        costs = {r["session_date"]: r for r in rec.costs.to_pylist()}
        assert costs[d0]["commission"] == pytest.approx(0.0, abs=1e-9)
        assert costs[d0]["slippage"] == pytest.approx(slip_open_a, abs=1e-9)
        assert costs[d1]["commission"] == pytest.approx(fee_fb_a, abs=1e-9)
        assert costs[d1]["slippage"] == pytest.approx(slip_open_b, abs=1e-9)
        exp_pnl0 = 4_000.0 - slip_open_a
        exp_pnl1 = 4_500.0 - fee_fb_a - slip_open_b
        assert rec.equity["pnl"].to_pylist() == pytest.approx([exp_pnl0, exp_pnl1], abs=1e-6)
        assert rec.equity["equity"].to_pylist() == pytest.approx([1_000_000.0 + exp_pnl0, 1_000_000.0 + exp_pnl0 + exp_pnl1], abs=1e-6)


@pytest.mark.parametrize("case", ["valid", "missing", "corrupt", "symlink", "bad_types"])
def test_read_nautilus_diagnostics_sidecar(tmp_path: Path, case: str) -> None:
    """C3/C4: expose sidecar counts cleanly and degrade to None on missing/invalid/symlink sidecar."""
    rec_dir = tmp_path / "execution_record"
    rec_dir.mkdir()
    diag_p = tmp_path / "diagnostics.json"
    if case == "valid":
        diag_p.write_text(json.dumps({
            "initial_cash": 100_000.0, "bar_frequency": "1h",
            "rejected_orders": [{"contract_id": "RB2605.SHFE"}],
            "margin_clipped_events": 1, "liquidation_count": 2,
            "open_deferred_rolls_at_end": 3, "lot_floored_to_zero_events": 4,
        }), encoding="utf-8")
    elif case == "corrupt":
        diag_p.write_text("{not-json", encoding="utf-8")
    elif case == "symlink":
        target = tmp_path / "real.json"
        target.write_text("{}", encoding="utf-8")
        diag_p.symlink_to(target)
    elif case == "bad_types":
        diag_p.write_text(json.dumps({
            "rejected_orders": "oops", "margin_clipped_events": True,
            "liquidation_count": -1, "open_deferred_rolls_at_end": "x", "lot_floored_to_zero_events": 1.5,
        }), encoding="utf-8")
    path_out, counts = bt_diag._read_nautilus_diagnostics(rec_dir)
    if case == "valid":
        assert path_out == str(diag_p)
        assert counts == {
            "rejected_orders_count": 1, "margin_clipped_events": 1, "liquidation_count": 2,
            "open_deferred_rolls_at_end": 3, "lot_floored_to_zero_events": 4,
        }
    elif case == "bad_types":
        assert path_out == str(diag_p)
        assert all(v is None for v in counts.values())
    else:
        assert path_out is None and all(v is None for v in counts.values())


def test_optional_diagnostics_log_lstat_eio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R4: runner.log lstat EIO degrades cleanly to None diagnostics instead of failing backtest."""
    import errno
    from tools.agent_harness.handlers._backtest_diagnostics import _read_nautilus_diagnostics

    record_dir = tmp_path / "execution_record"
    record_dir.mkdir()
    log_path = tmp_path / "job" / "runner.log"
    log_path.parent.mkdir()
    log_path.write_text('{"fills": 1}', encoding="utf-8")
    original = Path.lstat

    def fail_log_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == log_path:
            raise OSError(errno.EIO, "runner.log metadata unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", fail_log_lstat)
    path, counts = _read_nautilus_diagnostics(record_dir)
    assert path is None
    assert counts == dict.fromkeys((
        "rejected_orders_count", "margin_clipped_events", "liquidation_count",
        "open_deferred_rolls_at_end", "lot_floored_to_zero_events",
    ))


def test_nautilus_accepts_scientific_margin_rate_yaml(s8_env, tmp_path, capsys):
    """Gate1-R1 B1 (I5): strict YAML loader parses scientific notation margin_rate consistently."""
    rules = _write_rb_rules(tmp_path / "rules.yaml")
    raw = rules.read_text(encoding="utf-8").replace('"margin_rate": 0.1', '"margin_rate": 1e-1')
    rules.write_text(raw, encoding="utf-8")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {
        "rules_path": str(rules), "futures_execution": {"margin_rate": 0.1},
    }}), encoding="utf-8")
    rc, res = _run_cli([
        "backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]),
        "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run",
    ], capsys)
    assert rc == 0 and res["ok"], res


def test_nautilus_accepts_empty_extends_in_standalone_rules(s8_env, tmp_path, capsys):
    rules = _write_rb_rules(tmp_path / "rules.yaml")
    payload = json.loads(rules.read_text(encoding="utf-8"))
    payload["extends"] = []
    rules.write_text(json.dumps(payload), encoding="utf-8")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {
        "rules_path": str(rules), "futures_execution": {"margin_rate": 0.1},
    }}), encoding="utf-8")
    rc, res = _run_cli([
        "backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]),
        "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run",
    ], capsys)
    assert rc == 0 and res["ok"], res


def test_nautilus_run_key_binds_product_root(s8_env, tmp_path, monkeypatch, capsys):
    """NERE-3167 Gate1-R1 B1: changing instrument_metadata.product_root invalidates run_key."""
    rules = _write_rb_rules(tmp_path / "rules.json")
    payload = json.loads(rules.read_text(encoding="utf-8"))
    rb = payload["products"]["RB"]
    payload.update(schema_version="execution_rules.v1",
                   products={"ALT": rb, "OTHER": {**rb, "fee_open": 4.0}})
    rules.write_text(json.dumps(payload), encoding="utf-8")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules)}}), encoding="utf-8")
    keys = []

    def launch(_adapter, **kw):
        keys.append(kw["execution_dir"].name)
        return LaunchResult(False, BackendId.NAUTILUS, 2, failure_reason=FailureReason.BACKEND_FAILED)

    monkeypatch.setattr(bt_handler, "check_env", lambda *a, **kw: SimpleNamespace(status="ok", lockfile_sha256="a" * 64))
    monkeypatch.setattr(bt_exec, "launch_backend", launch)
    with duckdb.connect(str(s8_env["db_path"])) as conn:
        conn.execute(
            "CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'ALT' AS product_root, "
            "'SHFE' AS exchange, 'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id FROM market_bars"
        )
    argv = ["backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg)]
    _run_cli(argv + ["--output-root", str(tmp_path / "first")], capsys)
    with duckdb.connect(str(s8_env["db_path"])) as conn:
        conn.execute("UPDATE instrument_metadata SET product_root = 'OTHER'")
    _run_cli(argv + ["--output-root", str(tmp_path / "second")], capsys)
    assert len(keys) == 2 and keys[0] != keys[1]


def test_nautilus_margin_preflight_uses_db_root(s8_env, tmp_path, capsys):
    """NERE-3167 Gate1-R1 B2 (C2): Nautilus margin preflight resolves DB instrument_metadata.product_root."""
    with duckdb.connect(str(s8_env["db_path"])) as conn:
        conn.execute("CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'ALT' AS product_root FROM market_bars")
    rules = _write_rb_rules(tmp_path / "rules.json")
    payload = json.loads(rules.read_text(encoding="utf-8"))
    payload.update(schema_version="execution_rules.v1", products={"ALT": payload["products"]["RB"]})
    rules.write_text(json.dumps(payload), encoding="utf-8")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {
        "rules_path": str(rules), "futures_execution": {"margin_rate": 0.1},
    }}), encoding="utf-8")
    rc, result = _run_cli([
        "backtest", "--backend", "nautilus", "--bundle", str(s8_env["signal_v2"]),
        "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run",
    ], capsys)
    assert rc == 0 and result["ok"], result


def _skip_without_nautilus_env() -> None:
    from tools.backtest_backends.env import check_env

    env = check_env("nautilus")
    if env.status != "ok":
        pytest.skip(f"Nautilus env unavailable: {env.detail}; repair: {env.repair_command}")


def _write_v1_exec_rules(path: Path, **overrides: Any) -> Path:
    payload: dict[str, Any] = {
        "schema_version": "execution_rules.v1",
        "product_root_inference": "prefix_alpha",
        "fee_model": {"kind": "offset_schedule", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"},
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "fill_model": {"kind": "bar_open", "t_plus": 0},
        "products": {
            "RB": {
                "fee_mode": "per_lot", "fee_open": 3.0, "fee_close": 3.0, "fee_close_today": 3.0,
                "margin_rate": 0.1, "limit_pct": 0.05, "tick_size": 1.0,
            },
            "NQ": {
                "fee_mode": "per_lot", "fee_open": 2.0, "fee_close": 2.0, "fee_close_today": 2.0,
                "margin_rate": 0.1, "limit_pct": 0.07, "tick_size": 0.25,
            },
        },
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_c1_declarative_routing_priority_and_no_cn_futures_helper(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3168 C1: 3-tier deterministic routing replaces _is_cn_futures_slot without regressions."""
    from utils.session_calendar import SessionCalendar

    assert not hasattr(bt_handler, "_is_cn_futures_slot")

    # Priority 3 (domestic futures default -> nautilus) & Priority 1 (--backend vectorbt_native wins).
    rc_def, p_def = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "o1"), "--dry-run"], capsys)
    assert rc_def == 0 and p_def["backend"] == "nautilus"
    rc_vbt, p_vbt = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "vectorbt_native", "--output-root", str(tmp_path / "o2"), "--dry-run"], capsys)
    assert rc_vbt == 0 and p_vbt["backend"] == "vectorbt_native"

    # Non-domestic calendar CNY futures slot: Priority 3 defaults to vectorbt_native, Priority 2 explicit execution_rules.v1 routes to nautilus.
    non_dom_cal = SessionCalendar("CME Globex Equity", "2025-12-29", "2026-01-08", rth_reference_calendar="NYSE")
    non_dom_slot = SimpleNamespace(
        slot_id="custom_cny_futures",
        slot_config_hash=s8_env["slot"].slot_config_hash,
        calendar=non_dom_cal,
        adjustment_policy="none",
        market_db_profile=SimpleNamespace(asset_classes=("futures",), market_domain="global_futures", currency="CNY"),
        bar_feed=SimpleNamespace(provider_kind="futures", view="ETH", frequency=None),
    )
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: non_dom_slot)
    monkeypatch.setattr(bt_handler, "resolve_slot_calendar_hash", lambda _s: s8_env["slot"].calendar.calendar_hash)
    rc_gdef, p_gdef = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "o3"), "--dry-run"], capsys)
    assert rc_gdef == 0 and p_gdef["backend"] == "vectorbt_native"

    rules = _write_v1_exec_rules(tmp_path / "exec_rules.json")
    cfg = tmp_path / "bt_rules.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules)}}), encoding="utf-8")
    rc_grules, p_grules = _run_cli(["backtest", "--bundle", str(s8_env["signal_v2"]), "--config", str(cfg), "--output-root", str(tmp_path / "o4"), "--dry-run"], capsys)
    assert rc_grules == 0 and p_grules["backend"] == "nautilus"


@pytest.mark.parametrize(
    ("extra_argv", "rules_overrides", "use_equity_slot", "match"),
    [
        ([], {"carry_model": {"kind": "funding_rate", "settlement_hours": [8]}}, False, "carry_model"),
        ([], {"margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"}}, False, "margin_model"),
        ([], {"fill_model": {"kind": "bar_close", "t_plus": 0}}, False, "fill_model"),
        ([], {"defaults": {"inverse_perp": {"fee_mode": "notional_rate", "fee_open": 0.0002, "fee_close": 0.0002, "fee_close_today": 0.0002, "margin_rate": 0.1, "limit_pct": 0.05, "tick_size": 0.1}}}, False, "reserved"),
        (["--backend", "nautilus"], {"carry_model": {"kind": "funding_rate", "settlement_hours": [8]}}, False, "crypto_perp_native"),
        (["--backend", "nautilus"], {"margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "bar_close"}}, False, "crypto_perp_native"),
        (["--backend", "nautilus"], {"margin_model": {"kind": "futures_margin", "liquidation_price_source": "mark_price"}}, False, "crypto_perp_native"),
        (["--backend", "nautilus"], {"fill_model": {"kind": "bar_close", "t_plus": 0}}, False, "fill_model"),
        (["--backend", "nautilus"], {"fill_model": {"kind": "bar_open", "t_plus": 1}}, True, "t_plus"),
        (["--backend", "nautilus"], {"fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.001}}, True, "stamp_duty_sell_rate"),
        (["--backend", "vectorbt_native"], {}, False, "vectorbt_native"),
    ],
    ids=[
        "rules_funding_rate", "rules_mmr_mark", "rules_bar_close", "rules_reserved_inverse_perp",
        "explicit_nautilus_funding_rate", "explicit_nautilus_isolated_mmr", "explicit_nautilus_mark_liq",
        "explicit_nautilus_bar_close", "explicit_nautilus_t_plus_1", "explicit_nautilus_stamp_duty",
        "explicit_vbt_with_rules_path",
    ],
)
def test_c1_capability_mismatch_fails_closed(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    extra_argv: list[str], rules_overrides: dict[str, Any] | None, use_equity_slot: bool, match: str,
) -> None:
    """NERE-3168/NERE-3179 C4: backend capability mismatches fail closed without silent downgrade or subprocess launch."""
    if use_equity_slot:
        monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: _make_equity_proxy_slot(s8_env["slot"]))
    argv = ["backtest", "--bundle", str(s8_env["signal_v2"]), *extra_argv, "--output-root", str(tmp_path / "out"), "--dry-run"]
    if rules_overrides is not None:
        rules = _write_v1_exec_rules(tmp_path / "bad_rules.json", **rules_overrides)
        cfg = tmp_path / "cfg.json"
        cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules)}}), encoding="utf-8")
        argv += ["--config", str(cfg)]
    calls: list[Any] = []
    monkeypatch.setattr(bt_exec, "_execute_vectorbt_native", lambda **kw: calls.append(("vbt", kw)))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: calls.append(("popen", a)))
    rc, res = _run_cli(argv, capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and res["ok"] is False and calls == []
    assert match in res["error"]["message"]


def test_c1_dynamic_year_freq_derives_252d_and_365d(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3168: _execute_vectorbt_native derives year_freq dynamically via calendar_annual_sessions."""
    from utils.session_calendar import SessionCalendar

    seen_year_freqs: list[str] = []
    real_sim = bt_exec.execute_portfolio_simulation

    def _spy_sim(*args: Any, **kwargs: Any) -> Any:
        seen_year_freqs.append(str(kwargs["year_freq"]))
        return real_sim(*args, **kwargs)

    monkeypatch.setattr(bt_exec, "execute_portfolio_simulation", _spy_sim)
    rc1, p1 = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out_252")], capsys)
    assert rc1 == 0 and p1["ok"] is True
    assert seen_year_freqs == ["252D"]

    # 7-day 24/7 calendar resolves to 365D.
    cal_365 = SessionCalendar("UTC_24X7", "2025-12-29", "2026-01-08")
    assert f"{int(round(bt_exec.calendar_annual_sessions(cal_365)))}D" == "365D"
    monkeypatch.setattr(bt_exec, "calendar_annual_sessions", lambda _cal: 365.0)
    rc2, p2 = _run_cli(["backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]), "--output-root", str(tmp_path / "out_365")], capsys)
    assert rc2 == 0 and p2["ok"] is True
    assert seen_year_freqs == ["252D", "365D"]


def test_c4_i6_position_continuity_with_suspended_bar_rejection(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3168 C4 (I6): new declarative router preserves position conservation across suspended-bar order rejection."""
    # Hold RB2505 across 3 sessions, mark day 2 untradable so rebalance is rejected without phantom liquidation.
    sig_pack = tmp_path / "pack_c4"
    rows = [
        {"timestamp_utc": s8_env["opens"][s].strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": s, "instrument_id": "RB2505.SHFE", "target_weight": w}
        for s, w in ((_S0, 0.3), (_S1, 0.0), (_S2, 0.3))
    ]
    SignalExportTarget().export(tmp_path / "base" / "bundle" if (tmp_path / "base" / "bundle").is_dir() else s8_env["db_path"].parent / "bundle",
                                sig_pack, target_positions=rows, market_db=s8_env["db_path"], slot=s8_env["slot"])

    def _mask_day2(grid: pd.DataFrame, instrument_id: str | None = None) -> pd.Series:
        del instrument_id
        sids = grid["session_id"].astype(str) if "session_id" in grid.columns else pd.Series(grid.index.strftime("%Y-%m-%d"), index=grid.index)
        return pd.Series(sids.ne(_S1).to_numpy(), index=grid.index, dtype=bool)

    suspended_slot = SimpleNamespace(
        **{**vars(s8_env["slot"]), "microstructure": SimpleNamespace(tradability_mask=_mask_day2, exclude_delivery_month=False)}
    )
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: suspended_slot)
    rc, res = _run_cli([
        "backtest", "--backend", "vectorbt_native", "--bundle", str(sig_pack),
        "--weight-tolerance", "1.0", "--output-root", str(tmp_path / "out_c4"),
    ], capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    assert all(c["passed"] for c in res["metrics"]["import_checks"])
    rec = read_execution_record(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    pos_df = rec.daily_positions.to_pandas().sort_values("session_date")
    by_day = dict(zip(pos_df["session_date"], pos_df["qty"]))
    # Day 1 enters long (100 lots); Day 2 is suspended (zero fills, held at 100); Day 3 rebalances cleanly (99 lots).
    assert by_day[_S0] > 0
    assert by_day[_S1] == pytest.approx(by_day[_S0])
    assert by_day[_S2] > 0
    # Position conservation: pos_t == pos_{t-1} + fills_t across every session, with 0 fills on suspended day 2.
    fills_df = rec.fills.to_pandas()
    signed = fills_df["qty"].where(fills_df["side"].str.lower() == "buy", -fills_df["qty"])
    fill_days = pd.to_datetime(fills_df["timestamp_utc"], utc=True).map(lambda ts: s8_env["slot"].calendar.session_at(ts, "ETH").session_date)
    fills_by_day = signed.groupby(fill_days).sum().to_dict()
    assert fills_by_day.get(_S1, 0.0) == pytest.approx(0.0)
    prev = 0.0
    for day in (_S0, _S1, _S2):
        assert by_day[day] == pytest.approx(prev + fills_by_day.get(day, 0.0))
        prev = by_day[day]


@pytest.mark.parametrize("explicit", [None, "nautilus"])
def test_c1_nautilus_multi_currency_routing_and_mixed_currency_fail_closed(explicit: str | None) -> None:
    """NERE-3179 C1/C4: USD CME routes to Nautilus with rules/explicit flag, while mixed currencies and inverse fail closed."""
    from tools.agent_harness.handlers._backtest_config import _resolve_backend_route
    from utils.contracts.execution_rules import parse_execution_rules
    from utils.session_calendar import SessionCalendar
    from utils.slots.contracts import InstrumentSpec

    cal = SessionCalendar("CME Globex Equity", "2025-12-29", "2026-01-08", rth_reference_calendar="NYSE")
    slot = SimpleNamespace(
        slot_id="custom_cme",
        calendar=cal,
        bar_feed=SimpleNamespace(provider_kind="futures"),
        market_db_profile=SimpleNamespace(asset_classes=("futures",), currency="USD"),
    )
    rules = parse_execution_rules({
        "schema_version": "execution_rules.v1",
        "price_limit_model": {"enabled": False},
        "products": {"NQ": {
            "fee_mode": "per_lot", "fee_open": 2, "fee_close": 2, "fee_close_today": 2,
            "margin_rate": 0.1, "tick_size": 0.25,
        }},
    })
    assert _resolve_backend_route(None, slot=slot, explicit_ruleset=None) == BackendId.VECTORBT_NATIVE
    assert _resolve_backend_route(BackendId(explicit) if explicit else None, slot=slot, explicit_ruleset=rules) == BackendId.NAUTILUS
    if explicit == "nautilus":
        assert _resolve_backend_route(BackendId.NAUTILUS, slot=slot, explicit_ruleset=None) == BackendId.NAUTILUS

    mixed_slot = SimpleNamespace(
        slot_id="mixed_ccy",
        calendar=cal,
        bar_feed=SimpleNamespace(provider_kind="crypto"),
        market_db_profile=SimpleNamespace(asset_classes=("crypto",), currency="USDT"),
        universe=SimpleNamespace(specs={
            "SYNUSDT.BINANCE": InstrumentSpec("SYNUSDT.BINANCE", "crypto", "USDT", instrument_kind="spot", settlement_currency="USDT", venue="BINANCE"),
            "NQ2606.CME": InstrumentSpec("NQ2606.CME", "futures", "USD", instrument_kind="dated_futures", settlement_currency="USD", venue="CME"),
        }),
    )
    with pytest.raises(ValueError, match="single shared settlement currency"):
        _resolve_backend_route(BackendId(explicit) if explicit else None, slot=mixed_slot, explicit_ruleset=rules)

    inv_slot = SimpleNamespace(
        slot_id="inv_perp",
        calendar=cal,
        bar_feed=SimpleNamespace(provider_kind="crypto"),
        market_db_profile=SimpleNamespace(asset_classes=("crypto",), currency="USD"),
        universe=SimpleNamespace(specs={
            "BTCUSD.BINANCE": InstrumentSpec("BTCUSD.BINANCE", "crypto", "USD", instrument_kind="linear_perp", pnl_model="inverse", settlement_currency="USD", venue="BINANCE"),
        }),
    )
    with pytest.raises(ValueError, match="pnl_model='inverse'"):
        _resolve_backend_route(BackendId(explicit) if explicit else None, slot=inv_slot, explicit_ruleset=rules)


def test_nere3171_snapshot_universe_and_run_meta_periods_per_year(
    s8_env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3171: _SnapshotUniverse preserves P1-D fractional fields and backtest writes v2 + periods_per_year to run_meta.json."""
    from tools.backtest_backends.importer import ContractSpecRecord

    frac_spec = ContractSpecRecord(
        "BTCUSDT.BINANCE", multiplier=1.0, expiry_date=None, qty_step=0.001,
        min_qty=0.002, min_notional=10.0, instrument_kind="linear_perp",
        venue="BINANCE", settlement_currency="USDT", pnl_model="linear",
    )
    uni = bt_exec._SnapshotUniverse({"BTCUSDT.BINANCE": frac_spec}, asset_class="futures", currency="USDT")
    inst_spec = uni.instrument_spec("BTCUSDT.BINANCE")
    assert (inst_spec.qty_step, inst_spec.min_qty, inst_spec.min_notional, inst_spec.instrument_kind) == (
        0.001, 0.002, 10.0, "linear_perp"
    )
    assert inst_spec.venue == "BINANCE" and inst_spec.settlement_currency == "USDT"

    rc, res = _run_cli([
        "backtest", "--backend", "vectorbt_native", "--bundle", str(s8_env["signal_v2"]),
        "--output-root", str(tmp_path / "out_v2"),
    ], capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    rec = read_execution_record(rec_path)
    assert rec.metadata.schema_version == "execution_record.v2"
    assert (rec_path / "cashflows.parquet").is_file()
    assert rec.cashflows.num_rows == 0
    assert rec.metadata.periods_per_year == 252.0 and rec.metadata.calendar_id == "SHFE_RB"
    run_meta = json.loads((rec_path.parent / "run_meta.json").read_text(encoding="utf-8"))
    assert run_meta["periods_per_year"] == 252.0 and run_meta["calendar_id"] == "SHFE_RB"


def _build_nautilus_multi_market_cli_env(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    db_id: str,
    market_domain: str,
    asset_classes: tuple[str, ...],
    exchanges: tuple[str, ...],
    currency: str,
    calendar_id: str,
    timezone_name: str,
    rth_reference: str | None = None,
    frequency: str = "1h",
    start_date: str = "2026-01-05",
    end_date: str = "2026-01-06",
    specs: dict[str, Any],
    bar_rows: list[tuple[Any, ...]],
    signal_rows: list[dict[str, Any]],
    rules_payload: dict[str, Any],
    l2_rows: list[dict[str, Any]] | None = None,
    bt_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from utils.market_db.profile import MarketDbProfile
    from utils.session_calendar import SessionCalendar

    root.mkdir(parents=True, exist_ok=True)
    cal = SessionCalendar(calendar_id, "2025-12-20", "2026-02-01", rth_reference_calendar=rth_reference)
    prof = MarketDbProfile(
        schema_version=1, db_id=db_id, market_domain=market_domain, allowed_slot_providers=("synthetic",),
        asset_classes=asset_classes, exchanges=exchanges, exchange_aliases={}, timezone=timezone_name,
        calendar_id=calendar_id, calendar_source="exchange_schedule", calendar_coverage="2025-12-20..2026-02-01",
        instrument_id_pattern=r"^[A-Za-z0-9._-]+$", currency=currency, frequencies=(frequency,), session_views=("ETH",),
        default_execution_profile="synthetic", market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-01-01T00:00:00Z",
    )
    db_path = root / "market.duckdb"
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)"
        )
        conn.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        conn.execute(
            "CREATE TABLE instrument_metadata (instrument_id VARCHAR, exchange VARCHAR, asset_class VARCHAR, "
            "timezone VARCHAR, calendar_id VARCHAR, product_root VARCHAR, point_value DOUBLE, expiry_date VARCHAR, "
            "qty_step DOUBLE, min_qty DOUBLE, min_notional DOUBLE, instrument_kind VARCHAR, venue VARCHAR, "
            "settlement_currency VARCHAR, pnl_model VARCHAR)"
        )
        for cid, sp in specs.items():
            conn.execute(
                "INSERT INTO instrument_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    cid, sp.venue or exchanges[0], sp.asset_class, timezone_name, calendar_id,
                    sp.product_root or cid.split(".", 1)[0], float(sp.contract_multiplier),
                    sp.expiry_date.isoformat() if sp.expiry_date else None,
                    float(sp.qty_step), float(sp.min_qty), float(sp.min_notional),
                    sp.instrument_kind, sp.venue or exchanges[0],
                    sp.settlement_currency or sp.currency, sp.pnl_model,
                ],
            )
        if l2_rows is not None:
            import pyarrow as pa

            l2_df = pd.DataFrame(l2_rows)
            l2_tbl = pa.Table.from_pandas(l2_df, preserve_index=False)
            for col in ("timestamp_utc", "available_at_utc"):
                if col in l2_tbl.column_names:
                    idx = l2_tbl.schema.get_field_index(col)
                    ns_arr = pa.array(pd.DatetimeIndex(pd.to_datetime(l2_df[col], utc=True)).as_unit("ns").asi8, type=pa.timestamp("ns"))
                    l2_tbl = l2_tbl.set_column(idx, col, ns_arr)
            conn.register("_l2_src", l2_tbl)
            conn.execute("CREATE TABLE orderbook_l2 AS SELECT * FROM _l2_src")
            conn.unregister("_l2_src")
        bstrat = "session" if frequency == "1d" else "segment_anchored"
        register_entry(conn, CatalogEntry(frequency, "market_bars", bucket_strategy=bstrat, calendar_hash=cal.calendar_hash))
    slot = SimpleNamespace(
        slot_id=f"{market_domain.replace(':', '_')}_slot",
        slot_config_hash="a" * 64,
        calendar=cal,
        adjustment_policy="none",
        market_db_profile=prof,
        bar_feed=SimpleNamespace(provider_kind=asset_classes[0], view="ETH", frequency=None, bucket_strategy="session" if frequency == "1d" else "segment_anchored"),
        universe=SimpleNamespace(specs=dict(specs), instrument_spec=lambda cid: specs[cid]),
    )
    bundle, _ = _write_bundle(root / "bundle", slot, frequency=frequency)
    pack = root / "pack"
    SignalExportTarget().export(bundle, pack, market_db=db_path, slot=slot, target_positions=signal_rows)
    rules_path = root / "rules.json"
    rules_path.write_text(json.dumps(rules_payload), encoding="utf-8")
    backtest_config: dict[str, Any] = {
        "rules_path": str(rules_path),
        "start_date": start_date,
        "end_date": end_date,
        "initial_capital": 10_000.0,
        "weight_tolerance": 0.05,
        **(bt_extra or {}),
    }
    cfg_path = root / "bt.json"
    cfg_path.write_text(json.dumps({"backtest": backtest_config}), encoding="utf-8")
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(bindings))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: slot)
    return {"db_path": db_path, "profile": prof, "slot": slot, "pack": pack, "cfg": cfg_path, "rules": rules_path, "bindings": bindings}


def _resign_record_copy(src_record_dir: Path, dst_record_dir: Path, mutate_fn: Any) -> Path:
    from utils.contracts.execution_record import RECORD_METADATA_FILENAME

    shutil.copytree(src_record_dir, dst_record_dir)
    mutate_fn(dst_record_dir)
    meta_path = dst_record_dir / RECORD_METADATA_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for info in meta["tables"].values():
        p = dst_record_dir / info["file"]
        info["sha256"] = sha256_file(p)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dst_record_dir


@pytest.mark.parametrize(
    ("market_case", "expected_inst_type", "explicit_backend"),
    [
        ("usd_cme_futures", "FuturesContract", True),
        ("usdt_crypto_spot", "CurrencyPair", False),
        ("usdt_crypto_dated_future", "CryptoFuture", True),
        ("usd_equity_etf", "Equity", True),
    ],
)
def test_nere3179_c1_public_cli_nautilus_multi_market_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    market_case: str, expected_inst_type: str, explicit_backend: bool,
) -> None:
    """NERE-3179 C1: public backtest CLI runs USD CME, USDT CurrencyPair, CryptoFuture, and USD Equity via Nautilus 1.231.0."""
    _skip_without_nautilus_env()
    from datetime import date as _date
    from utils.slots.contracts import InstrumentSpec

    if market_case == "usd_cme_futures":
        cid, ccy, ex, cal_id, tz, rth = "NQ2606.CME", "USD", "CME", "CME Globex Equity", "America/Chicago", "NYSE"
        t0 = pd.Timestamp("2026-01-05T00:00:00Z")
        spec = InstrumentSpec(cid, "futures", "USD", contract_multiplier=20.0, qty_step=1.0, expiry_date=_date(2026, 6, 18), instrument_kind="dated_futures", venue="CME", settlement_currency="USD", product_root="NQ")
        bars = [(cid, t0, "1h", 100.0, 102.0, 99.0, 101.0, 500.0)]
        sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.2}]
        rules = {
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "offset_schedule", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
            "products": {"NQ": {"fee_mode": "per_lot", "fee_open": 2.0, "fee_close": 2.0, "fee_close_today": 2.0, "margin_rate": 0.1, "tick_size": 0.25}},
        }
        domain, assets, end_d = "global_futures", ("futures",), "2026-01-05"
    elif market_case == "usdt_crypto_spot":
        cid, ccy, ex, cal_id, tz, rth = "SYNUSDT.BINANCE", "USDT", "BINANCE", "UTC_24X7", "UTC", None
        t0 = pd.Timestamp("2026-01-05T00:00:00Z")
        spec = InstrumentSpec(cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, instrument_kind="spot", venue="BINANCE", settlement_currency="USDT", product_root="SYN")
        bars = [(cid, t0, "1h", 100.0, 103.0, 99.0, 102.0, 500.0)]
        sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.25}]
        rules = {
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "none", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
            "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.001, "fee_close": 0.001, "fee_close_today": 0.001, "margin_rate": 1.0, "tick_size": 0.01}},
        }
        domain, assets, end_d = "custom:crypto_spot", ("crypto",), "2026-01-05"
    elif market_case == "usdt_crypto_dated_future":
        cid, ccy, ex, cal_id, tz, rth = "SYN-20260327.BINANCE", "USDT", "BINANCE", "UTC_24X7", "UTC", None
        t0 = pd.Timestamp("2026-01-05T00:00:00Z")
        spec = InstrumentSpec(cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, expiry_date=_date(2026, 3, 27), instrument_kind="dated_futures", venue="BINANCE", settlement_currency="USDT", product_root="SYN")
        bars = [(cid, t0, "1h", 200.0, 205.0, 198.0, 204.0, 500.0)]
        sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.25}]
        rules = {
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
            "defaults": {"dated_futures": {"fee_mode": "notional_rate", "fee_open": 0.0004, "fee_close": 0.0004, "fee_close_today": 0.0004, "margin_rate": 0.1, "tick_size": 0.01}},
        }
        domain, assets, end_d = "custom:crypto_dated_futures", ("crypto",), "2026-01-05"
    else:
        cid, ccy, ex, cal_id, tz, rth = "SPY.ARCA", "USD", "ARCA", "NYSE", "America/New_York", None
        t0 = pd.Timestamp("2026-01-05T14:30:00Z")
        spec = InstrumentSpec(cid, "equity", "USD", contract_multiplier=1.0, qty_step=1.0, instrument_kind="spot", venue="ARCA", settlement_currency="USD", product_root="SPY")
        bars = [(cid, t0, "1h", 100.0, 102.0, 99.0, 101.0, 500.0)]
        sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.3}]
        rules = {
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "none", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
            "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0002, "fee_close": 0.0002, "fee_close_today": 0.0002, "margin_rate": 1.0, "tick_size": 0.01}},
        }
        domain, assets, end_d = "us_equity", ("equity",), "2026-01-05"

    env = _build_nautilus_multi_market_cli_env(
        tmp_path / market_case, monkeypatch,
        db_id=f"{market_case}_v1", market_domain=domain, asset_classes=assets, exchanges=(ex,),
        currency=ccy, calendar_id=cal_id, timezone_name=tz, rth_reference=rth,
        start_date="2026-01-05", end_date=end_d, specs={cid: spec},
        bar_rows=bars, signal_rows=sigs, rules_payload=rules,
    )
    argv = [
        "backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]),
        *(["--backend", "nautilus"] if explicit_backend else []),
        "--output-root", str(tmp_path / f"out_{market_case}"),
    ]
    rc, res = _run_cli(argv, capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    assert res["backend"] == res["metrics"]["backend"] == "nautilus"
    assert all(c["passed"] for c in res["metrics"]["import_checks"])
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    rec = read_execution_record(rec_path)
    assert len(rec.fills) == 1
    log = json.loads((rec_path.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    assert log["instrument_types"][cid] == expected_inst_type
    assert log["settlement_currency"] == ccy


def test_nere3179_c2_public_cli_nautilus_l2_e2e_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3179 C2 (I5): public CLI auto-exports orderbook_l2, reconciles multi-level sweep != bar open, rejects tamper & missing L2 table."""
    _skip_without_nautilus_env()
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    cid = "SYNUSDT.BINANCE"
    t0 = pd.Timestamp("2026-01-05T00:00:00Z")
    spec = InstrumentSpec(cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, instrument_kind="spot", venue="BINANCE", settlement_currency="USDT", product_root="SYN")
    # Bar open=98.0 (order sizing target 0.02 * 10000 / 98 = 2.040 -> 2.040 units) while L2 asks are [100.0 x 1.0, 102.0 x 5.0] -> VWAP = (100 + 1.04*102)/2.04 != 98.0!
    bars = [(cid, t0, "1h", 100.0, 105.0, 97.0, 101.0, 500.0)]
    sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.02}]
    l2_rows = [{
        "instrument_id": cid, "timestamp_utc": t0, "available_at_utc": t0, "sequence": 1,
        "bid_prices": [99.0, 98.0], "bid_sizes": [5.0, 5.0],
        "ask_prices": [101.0, 103.0], "ask_sizes": [1.0, 5.0],
    }]
    rules = {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "none", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 1.0, "tick_size": 0.01}},
    }
    env = _build_nautilus_multi_market_cli_env(
        tmp_path / "l2_ok", monkeypatch,
        db_id="crypto_l2_v1", market_domain="custom:crypto_spot", asset_classes=("crypto",), exchanges=("BINANCE",),
        currency="USDT", calendar_id="UTC_24X7", timezone_name="UTC",
        start_date="2026-01-05", end_date="2026-01-05", specs={cid: spec},
        bar_rows=bars, signal_rows=sigs, rules_payload=rules, l2_rows=l2_rows,
    )
    rc, res = _run_cli(["backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]), "--backend", "nautilus", "--output-root", str(tmp_path / "out_l2")], capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    assert all(c["passed"] for c in res["metrics"]["import_checks"])
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    snap_manifest = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "snapshot_manifest"))
    rec = read_execution_record(rec_path)
    fills = rec.fills.to_pylist()
    assert len(fills) == 1 and fills[0]["qty"] == pytest.approx(2.0) and fills[0]["price"] == pytest.approx(102.0)
    assert fills[0]["price"] != pytest.approx(100.0)  # strictly deviates from bar open!

    # Tampering fill price outside L2 VWAP envelope must be rejected by importer.py
    def _tamper_px(d: Path) -> None:
        tbl = pq.read_table(d / "fills.parquet")
        df = tbl.to_pandas()
        df["price"] = 102.5
        pq.write_table(pa.Table.from_pandas(df, schema=tbl.schema, preserve_index=False), d / "fills.parquet")

    import pyarrow as pa
    tampered = _resign_record_copy(rec_path, tmp_path / "tampered_l2_rec", _tamper_px)
    imp_bad = import_execution_record(
        tampered, signal_pack=env["pack"], snapshot_manifest=snap_manifest, market_db=env["profile"].db_id,
        data_bindings=env["bindings"], slot=env["slot"], execution_dir=tmp_path / "imp_bad",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", require_exact_open=False,
        ),
    )
    assert imp_bad.ok is False and imp_bad.failed_check_id == "fill_outside_bar_range"

    # Missing orderbook_l2 table in DuckDB must fail closed via public CLI
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.execute("DROP TABLE orderbook_l2")
    rc_miss, res_miss = _run_cli(["backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]), "--backend", "nautilus", "--output-root", str(tmp_path / "out_miss")], capsys)
    assert rc_miss != 0 and res_miss["ok"] is False and "orderbook_l2" in res_miss["error"]["message"]


@pytest.mark.slow
def test_nere3179_c3_l2_late_book_visible_clock_nautilus_and_importer_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3179 C3 (I1): late available_at_utc > timestamp_utc matches identically across Nautilus and importer; premature forged fills fail closed."""
    _skip_without_nautilus_env()
    import pyarrow as pa
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    cid = "SYNUSDT.BINANCE"
    t0, t1, t2 = pd.Timestamp("2026-01-05T00:00:00Z"), pd.Timestamp("2026-01-05T01:00:00Z"), pd.Timestamp("2026-01-05T02:00:00Z")
    spec = InstrumentSpec(cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, instrument_kind="spot", venue="BINANCE", settlement_currency="USDT", product_root="SYN")
    bars = [
        (cid, t0, "1h", 100.0, 105.0, 94.0, 100.0, 500.0),
        (cid, t1, "1h", 100.0, 105.0, 94.0, 100.0, 500.0),
        (cid, t2, "1h", 100.0, 105.0, 94.0, 100.0, 500.0),
    ]
    sigs = [
        {"timestamp_utc": t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.02},
        {"timestamp_utc": t2.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.04},
    ]
    l2_rows = [
        {"instrument_id": cid, "timestamp_utc": t0, "available_at_utc": t0, "sequence": 1, "bid_prices": [94.0], "bid_sizes": [10.0], "ask_prices": [95.0], "ask_sizes": [10.0]},
        {"instrument_id": cid, "timestamp_utc": t1, "available_at_utc": t1 + pd.Timedelta(1, unit="ns"), "sequence": 2, "bid_prices": [99.0], "bid_sizes": [10.0], "ask_prices": [100.0], "ask_sizes": [10.0]},
    ]
    rules = {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "none", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 1.0, "tick_size": 0.01}},
    }
    env = _build_nautilus_multi_market_cli_env(
        tmp_path / "l2_late", monkeypatch,
        db_id="crypto_l2_late_v1", market_domain="custom:crypto_spot", asset_classes=("crypto",), exchanges=("BINANCE",),
        currency="USDT", calendar_id="UTC_24X7", timezone_name="UTC",
        start_date="2026-01-05", end_date="2026-01-05", specs={cid: spec},
        bar_rows=bars, signal_rows=sigs, rules_payload=rules, l2_rows=l2_rows,
    )
    rc, res = _run_cli(["backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]), "--backend", "nautilus", "--output-root", str(tmp_path / "out_late")], capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    snap_manifest = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "snapshot_manifest"))
    fills = read_execution_record(rec_path).fills.to_pylist()
    assert [f["price"] for f in fills] == pytest.approx([95.0, 100.0])

    # Forge record pretending late seq=2 (ask=100.0, avail=t1+1ns) was filled at t1 before available_at_utc -> importer rejects!
    def _forge_early(d: Path) -> None:
        ft = pq.read_table(d / "fills.parquet")
        fdf = ft.to_pandas()
        fdf.loc[0, "price"] = 100.0
        pq.write_table(pa.Table.from_pandas(fdf, schema=ft.schema, preserve_index=False), d / "fills.parquet")
        et = pq.read_table(d / "equity.parquet")
        edf = et.to_pandas()
        edf["equity"], edf["pnl"] = 10_000.0, 0.0
        pq.write_table(pa.Table.from_pandas(edf, schema=et.schema, preserve_index=False), d / "equity.parquet")

    forged = _resign_record_copy(rec_path, tmp_path / "forged_early_l2", _forge_early)
    imp_early = import_execution_record(
        forged, signal_pack=env["pack"], snapshot_manifest=snap_manifest, market_db=env["profile"].db_id,
        data_bindings=env["bindings"], slot=env["slot"], execution_dir=tmp_path / "imp_early",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", require_exact_open=False,
        ),
    )
    assert imp_early.ok is False and imp_early.failed_check_id == "fill_outside_bar_range"

    # Also verify a fill BEFORE the very first late book's available_at_utc is rejected ("No causal orderbook_l2 snapshot").
    def _forge_before_first(d: Path) -> None:
        ft = pq.read_table(d / "fills.parquet")
        fdf = ft.to_pandas().iloc[:1].copy()
        fdf["timestamp_utc"] = pd.Timestamp("2026-01-05T00:00:00Z")
        pq.write_table(pa.Table.from_pandas(fdf, schema=ft.schema, preserve_index=False), d / "fills.parquet")

    env_only_late = _build_nautilus_multi_market_cli_env(
        tmp_path / "l2_only_late", monkeypatch,
        db_id="crypto_l2_only_late_v1", market_domain="custom:crypto_spot", asset_classes=("crypto",), exchanges=("BINANCE",),
        currency="USDT", calendar_id="UTC_24X7", timezone_name="UTC",
        start_date="2026-01-05", end_date="2026-01-05", specs={cid: spec},
        bar_rows=bars[:1], signal_rows=[{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.02}],
        rules_payload=rules, l2_rows=[{"instrument_id": cid, "timestamp_utc": t0, "available_at_utc": t0 + pd.Timedelta(1, unit="ns"), "sequence": 1, "bid_prices": [94.0], "bid_sizes": [10.0], "ask_prices": [95.0], "ask_sizes": [10.0]}],
    )
    rc_ol, res_ol = _run_cli(["backtest", "--bundle", str(env_only_late["pack"]), "--config", str(env_only_late["cfg"]), "--backend", "nautilus", "--output-root", str(tmp_path / "out_ol")], capsys)
    assert rc_ol == 0 and res_ol["ok"] is True, res_ol.get("error")
    ol_rec = Path(next(a["path"] for a in res_ol["artifacts"] if a["artifact_type"] == "execution_record"))
    ol_snap = Path(next(a["path"] for a in res_ol["artifacts"] if a["artifact_type"] == "snapshot_manifest"))
    assert len(read_execution_record(ol_rec).fills) == 0
    forged_none = _resign_record_copy(rec_path, tmp_path / "forged_before_first", _forge_before_first)
    # Rebind provenance hashes to env_only_late so importer reaches L2 check cleanly.
    ol_meta = json.loads((ol_rec / "record.json").read_text(encoding="utf-8"))
    f_meta = json.loads((forged_none / "record.json").read_text(encoding="utf-8"))
    for k in ("bundle_hash", "signal_file_sha256", "snapshot_manifest_sha256", "backend_config_sha256"):
        f_meta[k] = ol_meta[k]
    (forged_none / "record.json").write_text(json.dumps(f_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    imp_none = import_execution_record(
        forged_none, signal_pack=env_only_late["pack"], snapshot_manifest=ol_snap,
        market_db=env_only_late["profile"].db_id, data_bindings=env_only_late["bindings"],
        slot=env_only_late["slot"], execution_dir=tmp_path / "imp_none",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", require_exact_open=False,
        ),
    )
    assert imp_none.ok is False and imp_none.failed_check_id == "fill_outside_bar_range"
    assert "No causal orderbook_l2 snapshot" in (imp_none.error or "")


@pytest.mark.parametrize("case,match", [
    ("mixed_currency_db", "single shared settlement currency"),
    ("inverse_perp_db", "inverse_perp"),
    ("inverse_pnl_db", "pnl_model='inverse'"),
    ("venue_capitals_sum_mismatch", "Sum of venue_capitals"),
])
def test_nere3179_c4_preflight_db_specs_and_venue_capitals_fail_closed(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    case: str, match: str,
) -> None:
    """NERE-3179 C4: mixed settlement currencies, inverse contracts in DB metadata, and mismatched venue_capitals fail closed in preflight."""
    calls: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: calls.append(a))
    if case != "venue_capitals_sum_mismatch":
        with duckdb.connect(str(s8_env["db_path"])) as conn:
            conn.execute(
                "CREATE TABLE instrument_metadata (instrument_id VARCHAR, settlement_currency VARCHAR, instrument_kind VARCHAR, pnl_model VARCHAR)"
            )
            if case == "mixed_currency_db":
                conn.execute("INSERT INTO instrument_metadata VALUES ('RB2505.SHFE', 'USD', 'dated_futures', 'linear'), ('RB2510.SHFE', 'USDT', 'dated_futures', 'linear')")
            elif case == "inverse_perp_db":
                conn.execute("INSERT INTO instrument_metadata VALUES ('RB2505.SHFE', 'USD', 'inverse_perp', 'linear')")
            else:
                conn.execute("INSERT INTO instrument_metadata VALUES ('RB2505.SHFE', 'USD', 'dated_futures', 'inverse')")
    cfg = tmp_path / "bt.json"
    bt_cfg: dict[str, Any] = {"initial_capital": 10_000.0}
    if case == "venue_capitals_sum_mismatch":
        bt_cfg["venue_capitals"] = {"SHFE": 6_000.0}
    cfg.write_text(json.dumps({"backtest": bt_cfg}), encoding="utf-8")
    rc, res = _run_cli([
        "backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus",
        "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run",
    ], capsys)
    assert rc == harness_runner.EXIT_PRECONDITION and res["ok"] is False and calls == []
    assert match in res["error"]["message"]


def test_nere3179_c5_public_cli_nautilus_multi_venue_equity_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3179 C5 (I5/I6): dual-venue Nautilus with asymmetric venue_capitals and divergent day-1 PnL reconciles with max_abs_deviation == 0.0."""
    _skip_without_nautilus_env()
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    a, b = "SYNUSDT.VENUE_A", "SYN2USDT.VENUE_B"
    d0, d1 = "2026-01-05", "2026-01-06"
    t0, t1 = pd.Timestamp(f"{d0}T00:00:00Z"), pd.Timestamp(f"{d1}T00:00:00Z")
    specs = {
        a: InstrumentSpec(a, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, instrument_kind="spot", venue="VENUE_A", settlement_currency="USDT", product_root="SYN"),
        b: InstrumentSpec(b, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, instrument_kind="spot", venue="VENUE_B", settlement_currency="USDT", product_root="SYN2"),
    }
    # Day 0: VENUE_A starts 6000, buys 30 @ 100 -> closes 120 (+600, eq=6600); VENUE_B starts 4000, buys 20 @ 100 -> closes 80 (-400, eq=3600).
    # Day 1: VENUE_A rebalances to 0.5 of 6600 @ 120 -> 27.5 units; VENUE_B rebalances to 0.5 of 3600 @ 80 -> 22.5 units.
    bars = [
        (a, t0, "1h", 100.0, 122.0, 99.0, 120.0, 500.0),
        (b, t0, "1h", 100.0, 101.0, 79.0, 80.0, 500.0),
        (a, t1, "1h", 120.0, 125.0, 118.0, 120.0, 500.0),
        (b, t1, "1h", 80.0, 82.0, 78.0, 80.0, 500.0),
    ]
    sigs = [
        {"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": a, "target_weight": 0.5},
        {"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": b, "target_weight": 0.5},
        {"timestamp_utc": t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d1, "instrument_id": a, "target_weight": 0.5},
        {"timestamp_utc": t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d1, "instrument_id": b, "target_weight": 0.5},
    ]
    rules = {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "none", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 1.0, "tick_size": 0.01}},
    }
    env = _build_nautilus_multi_market_cli_env(
        tmp_path / "mv", monkeypatch,
        db_id="crypto_mv_v1", market_domain="custom:crypto_spot", asset_classes=("crypto",), exchanges=("VENUE_A", "VENUE_B"),
        currency="USDT", calendar_id="UTC_24X7", timezone_name="UTC",
        start_date=d0, end_date=d1, specs=specs, bar_rows=bars, signal_rows=sigs, rules_payload=rules,
        bt_extra={"initial_capital": 10_000.0, "venue_capitals": {"VENUE_A": 6_000.0, "VENUE_B": 4_000.0}, "weight_tolerance": 1e-6},
    )
    rc1, res1 = _run_cli(["backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]), "--backend", "nautilus", "--output-root", str(tmp_path / "out_mv1")], capsys)
    assert rc1 == 0 and res1["ok"] is True, res1.get("error")
    assert all(c["passed"] for c in res1["metrics"]["import_checks"])
    assert res1["metrics"]["reconciliation"]["compared_count"] == 2
    assert res1["metrics"]["reconciliation"]["max_abs_deviation"] == pytest.approx(0.0, abs=1e-9)

    # Without venue_capitals, portfolio-total reconciliation disagrees sharply (> 0.05) — proving per-venue wiring is active!
    rec_path = Path(next(x["path"] for x in res1["artifacts"] if x["artifact_type"] == "execution_record"))
    snap_manifest = Path(next(x["path"] for x in res1["artifacts"] if x["artifact_type"] == "snapshot_manifest"))
    imp_no_vc = import_execution_record(
        rec_path, signal_pack=env["pack"], snapshot_manifest=snap_manifest, market_db=env["profile"].db_id,
        data_bindings=env["bindings"], slot=env["slot"], execution_dir=tmp_path / "imp_no_vc",
        options=ImportVerificationOptions(initial_capital=10_000.0, weight_tolerance=1e-6),
    )
    assert imp_no_vc.ok is True and imp_no_vc.reconciliation_summary is not None
    assert (imp_no_vc.reconciliation_summary.max_abs_deviation or 0.0) > 0.05

    # Changing venue_capitals must invalidate run_key cache and still reconcile with 0.0 deviation.
    cfg2 = tmp_path / "bt_mv2.json"
    raw_cfg = json.loads(env["cfg"].read_text(encoding="utf-8"))
    raw_cfg["backtest"]["venue_capitals"] = {"VENUE_A": 7_200.0, "VENUE_B": 2_800.0}
    cfg2.write_text(json.dumps(raw_cfg), encoding="utf-8")
    rc2, res2 = _run_cli(["backtest", "--bundle", str(env["pack"]), "--config", str(cfg2), "--backend", "nautilus", "--output-root", str(tmp_path / "out_mv2")], capsys)
    assert rc2 == 0 and res2["ok"] is True, res2.get("error")
    assert res2["metrics"]["run_key"] != res1["metrics"]["run_key"]
    assert res2["metrics"]["reconciliation"]["max_abs_deviation"] == pytest.approx(0.0, abs=1e-9)


def test_nautilus_ignores_unused_registry_currency(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3179 Gate1-R1 P1-1: unused currency in slot.universe.specs never blocks single-currency Nautilus run."""
    from utils.slots.contracts import InstrumentSpec

    traded = InstrumentSpec("RB2505.SHFE", "futures", "CNY")
    unused = InstrumentSpec("SYNUSD.VENUE_B", "crypto", "USD")
    specs = {sp.instrument_id: sp for sp in (traded, unused)}
    monkeypatch.setattr(
        s8_env["slot"], "universe",
        SimpleNamespace(specs=specs, instrument_spec=lambda cid: None), raising=False,
    )
    rc, result = _run_cli([
        "backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus",
        "--dry-run", "--output-root", str(tmp_path / "out"),
    ], capsys)
    assert rc == 0 and result["ok"] is True, result


@pytest.mark.parametrize("db_second_ccy", ["USD", None])
def test_nautilus_preflight_uses_db_currency_for_missing_slot_spec(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    db_second_ccy: str | None,
) -> None:
    """NERE-3179 Gate1-R2 P1: missing slot spec uses DuckDB currency before profile fallback; true fallback mismatch still fails closed."""
    from utils.slots.contracts import InstrumentSpec

    with duckdb.connect(str(s8_env["db_path"])) as conn:
        conn.execute(
            """CREATE TABLE instrument_metadata AS
            SELECT DISTINCT instrument_id,
                CASE WHEN instrument_id = 'RB2505.SHFE' THEN 'USD' ELSE ? END AS settlement_currency,
                10.0 AS point_value, 'SHFE' AS exchange, 'futures' AS asset_class,
                'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id,
                'RB' AS product_root FROM market_bars""",
            [db_second_ccy],
        )
    contract = InstrumentSpec("RB2505.SHFE", "futures", "USD", contract_multiplier=10)
    specs = {contract.instrument_id: contract}
    monkeypatch.setattr(
        s8_env["slot"], "universe",
        SimpleNamespace(specs=specs, instrument_spec=specs.get), raising=False,
    )
    rc, result = _run_cli([
        "backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus",
        "--dry-run", "--output-root", str(tmp_path / "out"),
    ], capsys)
    if db_second_ccy == "USD":
        assert rc == 0 and result["ok"] is True, result
    else:
        assert rc == 2 and result["ok"] is False
        assert "['CNY', 'USD']" in result["error"]["message"]


@pytest.mark.parametrize("aux_cfg", [{" orderbook_l2 ": "custom_book"}, [" orderbook_l2 "]])
def test_l2_auto_export_preserves_alias(
    s8_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    aux_cfg: Any,
) -> None:
    """NERE-3179 Gate1-R1 P1-2: auto-adding orderbook_l2 checks stripped role names and preserves explicit aliases."""
    tbl_name = "custom_book" if isinstance(aux_cfg, dict) else "orderbook_l2"
    with duckdb.connect(str(s8_env["db_path"])) as conn:
        conn.execute(
            f"CREATE TABLE {tbl_name} AS SELECT instrument_id, timestamp_utc, "
            "1::BIGINT AS sequence, [99.0]::DOUBLE[] AS bid_prices, [1.0]::DOUBLE[] AS bid_sizes, "
            "[100.0]::DOUBLE[] AS ask_prices, [1.0]::DOUBLE[] AS ask_sizes FROM market_bars "
            "WHERE instrument_id = 'RB2505.SHFE' ORDER BY timestamp_utc LIMIT 1"
        )
    rules = _write_v1_exec_rules(tmp_path / "rules.json", fill_model={"kind": "l2_orderbook"})
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "aux_tables": aux_cfg}}), encoding="utf-8")
    monkeypatch.setattr(bt_handler, "check_env", lambda *_a, **_kw: SimpleNamespace(status="ok"))

    def stop(_adapter: Any, **kwargs: Any) -> Any:
        assert kwargs["inputs"]["snapshot_manifest"].is_file()
        raise ValueError("snapshot staged")

    monkeypatch.setattr(bt_exec, "launch_backend", stop)
    _, result = _run_cli([
        "backtest", "--bundle", str(s8_env["signal_v2"]), "--backend", "nautilus",
        "--config", str(cfg), "--output-root", str(tmp_path / "out"),
    ], capsys)
    assert result["error"]["message"] == "snapshot staged"


def test_nere3179_c3_out_of_order_late_seq2_nautilus_cli_and_importer_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3179 Gate1-R1 P0-2 (C3/I1): seq=1(t0,t0), seq=2(mid,late), seq=3(t1,t1) runs end-to-end via Nautilus CLI and importer without seq=2 overwriting seq=3."""
    _skip_without_nautilus_env()
    from utils.slots.contracts import InstrumentSpec

    cid = "SYNUSDT.BINANCE"
    t0 = pd.Timestamp("2026-01-05T00:00:00Z")
    mid, t1 = t0 + pd.Timedelta(minutes=30), t0 + pd.Timedelta(hours=1)
    t2 = t1 + pd.Timedelta(hours=1)
    late = t1 + pd.Timedelta(minutes=45)
    t3 = t2 + pd.Timedelta(hours=1)
    spec = InstrumentSpec(
        cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001,
        instrument_kind="spot", venue="BINANCE", settlement_currency="USDT", product_root="SYN",
    )
    bars = [
        (cid, ts, "1h", 100.0, 105.0, 94.0, 101.0, 500.0)
        for ts in (t0, t1, t2, t3)
    ]
    sigs = [
        {"timestamp_utc": t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.02},
        {"timestamp_utc": t2.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.04},
    ]
    # DuckDB source is in event order (seq=1,2,3); snapshot exports by avail_ns order (seq=1,3,2).
    # At t1 (before late): seq=3 (ask=101.0) is visible. At t2 (after late=t1+45m): late seq=2 (ask=100.0) has arrived but MUST NOT overwrite seq=3 (ask=101.0).
    l2_rows = [
        {"instrument_id": cid, "timestamp_utc": t0, "available_at_utc": t0, "sequence": 1, "bid_prices": [94.0], "bid_sizes": [10.0], "ask_prices": [95.0], "ask_sizes": [10.0]},
        {"instrument_id": cid, "timestamp_utc": mid, "available_at_utc": late, "sequence": 2, "bid_prices": [99.0], "bid_sizes": [10.0], "ask_prices": [100.0], "ask_sizes": [10.0]},
        {"instrument_id": cid, "timestamp_utc": t1, "available_at_utc": t1, "sequence": 3, "bid_prices": [100.0], "bid_sizes": [10.0], "ask_prices": [101.0], "ask_sizes": [10.0]},
    ]
    rules = {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "none", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 1.0, "tick_size": 0.01}},
    }
    env = _build_nautilus_multi_market_cli_env(
        tmp_path / "ooo_late_seq2", monkeypatch,
        db_id="crypto_ooo_l2_v1", market_domain="custom:crypto_spot", asset_classes=("crypto",), exchanges=("BINANCE",),
        currency="USDT", calendar_id="UTC_24X7", timezone_name="UTC",
        start_date="2026-01-05", end_date="2026-01-05", specs={cid: spec},
        bar_rows=bars, signal_rows=sigs, rules_payload=rules, l2_rows=l2_rows,
    )
    rc, res = _run_cli([
        "backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]),
        "--backend", "nautilus", "--output-root", str(tmp_path / "out_ooo"),
    ], capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    assert all(c["passed"] for c in res["metrics"]["import_checks"])
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    fills = read_execution_record(rec_path).fills.to_pylist()
    assert [f["price"] for f in fills] == pytest.approx([101.0, 101.0])


@pytest.mark.parametrize("fixture_kind", ["all_markets", "harness_cli"])
def test_nautilus_cli_fixture_patches_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixture_kind: str,
) -> None:
    """NERE-3275 Gate 1 R1 P0-1: Nautilus CLI test fixtures patch _backtest_config._resolve_slot without shadowing."""
    from tests.test_all_markets_e2e import _build_nautilus_cli_env
    from utils.slots.contracts import InstrumentSpec

    build = _build_nautilus_cli_env if fixture_kind == "all_markets" else _build_nautilus_multi_market_cli_env
    cid, day = "SYNUSDT.BINANCE", "2026-01-05"
    start = pd.Timestamp(day, tz="UTC")
    spec = InstrumentSpec(
        cid, "crypto", "USDT", contract_multiplier=1.0,
        qty_step=0.001, instrument_kind="spot", venue="BINANCE",
        settlement_currency="USDT", product_root="SYN",
    )
    env = build(
        tmp_path, monkeypatch, db_id="review_spot_v1", market_domain="custom:crypto_spot",
        asset_classes=("crypto",), exchanges=("BINANCE",), currency="USDT",
        calendar_id="UTC_24X7", timezone_name="UTC", start_date=day, end_date=day,
        specs={cid: spec}, bar_rows=[(cid, start, "1h", 103, 105, 102, 104, 500)],
        signal_rows=[dict(timestamp_utc=start.isoformat(), session_id=day, instrument_id=cid, target_weight=0.25)],
        rules_payload={},
    )
    assert bt_cfg._resolve_slot() is env["slot"]


def test_vectorbt_native_equity_flat_bar_slippage_importable_and_tamper_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3286 CB-G2-6 (Gemini B3): vectorbt_native equity flat bar O=H=L=C=100 with slippage passes CLI+importer, and 1bp tamper fails closed."""
    from tools.backtest_backends.importer import ImportCheckId, import_execution_record
    from tools.backtest_backends.snapshot import export_backtest_snapshot
    from utils.contracts.execution_record import write_execution_record
    from utils.market_db import MarketDbProfile
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar("XSHG", "2026-01-01", "2026-01-31")
    d0, d1 = "2026-01-05", "2026-01-06"
    t0 = cal.session_on(d0, "RTH").segments[0][0].tz_convert("UTC")
    t1 = cal.session_on(d1, "RTH").segments[0][0].tz_convert("UTC")
    db_path = tmp_path / "eq_flat.duckdb"
    prof = MarketDbProfile(
        schema_version=1, db_id="eq_flat_cb_g2_6", market_domain="cn_equity", allowed_slot_providers=("duckdb_table",),
        asset_classes=("equity",), exchanges=("XSHE",), exchange_aliases={}, timezone="Asia/Shanghai",
        calendar_id="XSHG", calendar_source="exchange_schedule", calendar_coverage="2026-01-01..2026-01-31",
        instrument_id_pattern=r"^\d{6}\.XSHE$", currency="CNY", frequencies=("1d",), session_views=("RTH",),
        default_execution_profile="cn_equity_sim", market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-01-01T00:00:00Z",
    )
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.register("bars_src", pd.DataFrame([
            {"instrument_id": "000001.XSHE", "timestamp_utc": ts, "frequency": "1d", "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1_000_000.0}
            for ts in (t0, t1)
        ]))
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM bars_src")
        register_entry(conn, CatalogEntry("1d", "market_bars", calendar_hash=cal.calendar_hash))
    slot = SimpleNamespace(
        slot_id="jq_ashare_local", slot_config_hash="a" * 64, calendar=cal, adjustment_policy="none",
        market_db_profile=prof, bar_feed=SimpleNamespace(provider_kind="equity", view="RTH", frequency=None, bucket_strategy="session"),
    )
    b_dir, _ = _write_bundle(tmp_path / "bundle", slot, frequency="1d")
    pack_dir = tmp_path / "signal_pack"
    SignalExportTarget().export(
        b_dir, pack_dir, market_db=db_path, slot=slot,
        target_positions=[
            {"timestamp_utc": t0.isoformat(), "session_id": d0, "instrument_id": "000001.XSHE", "target_weight": 0.5},
            {"timestamp_utc": t1.isoformat(), "session_id": d1, "instrument_id": "000001.XSHE", "target_weight": 0.0},
        ],
    )
    cfg_path = tmp_path / "bt.json"
    cfg_path.write_text(json.dumps({"backtest": {"initial_capital": 100_000.0, "slippage_rate": 0.001, "fee_rate": 0.0}}), encoding="utf-8")
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(bindings))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: slot)
    out_root = tmp_path / "out"
    rc, res = _run_cli([
        "backtest", "--backend", "vectorbt_native", "--bundle", str(pack_dir),
        "--config", str(cfg_path), "--output-root", str(out_root), "--run-id", "flat_eq_slip",
    ], capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    snap_verify = export_backtest_snapshot(pack_dir, tmp_path / "snap_verify", slot=slot, data_bindings=bindings)
    rec = read_execution_record(rec_path)
    assert rec.fills["price"].to_pylist() == pytest.approx([100.1, 99.9], abs=1e-9)
    assert rec.costs["slippage"].to_pylist() == pytest.approx([50.0, 50.0], abs=1e-9)

    # Tampering fill[0].price by +1 bp MUST still be rejected fail-closed by importer!
    f_bad = rec.fills.to_pandas()
    f_bad.loc[0, "price"] = 100.1 * 1.0001
    bad_dir = write_execution_record(
        tmp_path / "tampered_eq", fills=f_bad, daily_positions=rec.daily_positions, equity=rec.equity,
        costs=rec.costs, cashflows=rec.cashflows, bundle_hash=rec.metadata.bundle_hash,
        signal_file_sha256=rec.metadata.signal_file_sha256, snapshot_manifest_sha256=snap_verify.manifest_sha256,
        backend_id=rec.metadata.backend_id, backend_version=rec.metadata.backend_version,
        backend_config_sha256=rec.metadata.backend_config_sha256,
    )
    imp_bad = import_execution_record(
        bad_dir, signal_pack=pack_dir, snapshot_manifest=snap_verify,
        data_bindings=bindings, slot=slot, execution_dir=tmp_path / "imp_bad",
        options=ImportVerificationOptions(initial_capital=100_000.0, fill_model="bar_open", slippage_rate=0.001),
    )
    assert not imp_bad.ok and imp_bad.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


def test_nautilus_three_step_slippage_contract_expectations() -> None:
    """NERE-3286 CB-G2-7 / R1 P1-3 (Gemini B1): execute real Nautilus runner settlement logic without requiring Nautilus venv."""
    import __future__
    import ast
    import math
    from tools.backtest_backends._slippage import unslip_price

    src = Path(__file__).resolve().parents[1] / "tools/backtest_backends/nautilus/runner.py"
    names = {"_apply_slippage", "_calc_fee", "_RuleTableFeeModel", "_resolve_fill_settlement"}
    nodes = [n for n in ast.parse(src.read_text(encoding="utf-8")).body if getattr(n, "name", "") in names]
    ns: dict[str, Any] = dict(
        math=math, FeeModel=object, Money=lambda amount, currency: amount, ne=SimpleNamespace(OrderSide=SimpleNamespace(BUY="BUY")),
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(src), "exec", flags=__future__.annotations.compiler_flag), ns)

    slip, fee_close = 0.0005, 3.0
    rule = dict(fee_mode="per_lot", fee_open=0.0, fee_close=fee_close, fee_close_today=fee_close)
    model = ns["_RuleTableFeeModel"]({"A": rule, "B": rule}, {"A": 10.0, "B": 10.0}, {"A": "A", "B": "B"}, {}, slippage_rate=slip)
    settle = ns["_resolve_fill_settlement"]
    inst_a, inst_b = SimpleNamespace(id="A", quote_currency="CNY"), SimpleNamespace(id="B", quote_currency="CNY")

    model.get_commission(SimpleNamespace(client_order_id="entry", side="BUY"), SimpleNamespace(as_double=lambda: 10.0), SimpleNamespace(as_double=lambda: 4000.0), inst_a)
    assert settle(model, "entry", 4000.0, "BUY", 10.0, 10.0, 0.0, slip) == pytest.approx((0.0, 4000.0, 4002.0, 200.0))

    model.set_override_price("roll", 4040.0)
    model.get_commission(SimpleNamespace(client_order_id="roll", side="SELL"), SimpleNamespace(as_double=lambda: 10.0), SimpleNamespace(as_double=lambda: 3990.0), inst_a)
    assert settle(model, "roll", 4040.0, "SELL", 10.0, 10.0, 0.0, slip) == pytest.approx((30.0, 4040.0, 4040.0, 0.0))

    model.get_commission(SimpleNamespace(client_order_id="reopen", side="BUY"), SimpleNamespace(as_double=lambda: 9.0), SimpleNamespace(as_double=lambda: 4050.0), inst_b)
    assert settle(model, "reopen", 4050.0, "BUY", 9.0, 10.0, 0.0, slip) == pytest.approx((0.0, 4050.0, 4052.025, 182.25))

    assert unslip_price(4002.0, "BUY", slip, fill_id="entry", inst="A") == pytest.approx(4000.0)
    assert unslip_price(4052.025, "BUY", slip, fill_id="reopen", inst="B") == pytest.approx(4050.0)


@pytest.mark.parametrize("field,value,layer", [
    ("lot_rounding", "nearest", 0), ("insufficient_margin_policy", "raise", 1),
    ("liquidation_policy", "record", 2), ("liquidation_policy", "raise", 0),
    ("margin_rates", {"BTCUSDT": .2}, 1), ("margin_rates", {}, 2),
    ("roll_sizing", "match_notional", 0), ("roll_close_fallback_policy", "last_close", 2),
    *(("execution_mode", "nominal_weight", i) for i in range(3)),
])
def test_nere3424_perp_preconditions_before_bundle(tmp_path, capsys, field, value, layer):
    bt = {"futures_execution": {}, "top_k_strategy": {"futures_execution": {}}}
    top = bt["top_k_strategy"]
    if layer:
        bt["futures_execution"]["execution_mode"] = "futures_contract"
    (bt["futures_execution"], top, top["futures_execution"])[layer][field] = value
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"backtest": bt}))
    rc, data = _run_cli([
        "backtest", "--backend", "crypto_perp_native", "--bundle", str(tmp_path / "unread"),
        "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run",
    ], capsys)
    assert rc == 2 and f"futures_execution.{field}" in data["error"]["message"]
    if field == "margin_rates":
        assert "rules_path" in data["error"]["message"]
