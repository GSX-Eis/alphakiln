from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(output_root: Path, *args: str, capsys=None, monkeypatch=None) -> subprocess.CompletedProcess[str]:
    argv = [*args, "--output-root", str(output_root)]
    if capsys is None:
        return subprocess.run(
            [sys.executable, "-m", "tools.agent_harness.cli", *argv],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            timeout=30,
        )
    if monkeypatch is not None:
        monkeypatch.syspath_prepend(str(REPO_ROOT))
        monkeypatch.chdir(REPO_ROOT)
    from tools.agent_harness import cli as harness_cli

    capsys.readouterr()
    try:
        returncode = int(harness_cli.main(argv))
    except SystemExit as exc:
        returncode = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return subprocess.CompletedProcess(["tools.agent_harness.cli", *argv], returncode, captured.out, captured.err)


def _payload(proc: subprocess.CompletedProcess[str]) -> dict:
    return json.loads(proc.stdout)


def test_dry_run_shape_for_all_commands(tmp_path: Path, capsys, monkeypatch) -> None:
    commands = [
        ["time-series-analysis", "--dry-run", "--config", "missing.json"],
        ["single-factor-analysis", "--dry-run", "--factor", "factors/exp/example.py"],
        ["factor-synthesis", "--dry-run", "--config", "missing.json"],
        ["monitor-refresh", "--dry-run"],
    ]
    required_top_level = {
        "ok",
        "command",
        "summary",
        "artifacts",
        "metrics",
        "warnings",
        "exit_code",
    }

    for idx, command in enumerate(commands):
        json_out = tmp_path / f"dry_run_{idx}.json"
        output_root = tmp_path / f"harness_{idx}"
        proc = _run(output_root, *command, "--json-out", str(json_out), capsys=capsys, monkeypatch=monkeypatch)
        assert proc.returncode == 0, proc.stderr
        payload = _payload(proc)
        assert required_top_level.issubset(payload.keys())
        assert payload["ok"] is True
        assert payload["summary"]["reason"] == "dry_run"
        assert next(output_root.rglob("summary.json"), None) is not None
        assert json_out.exists()
        mirrored = json.loads(json_out.read_text(encoding="utf-8"))
        assert mirrored["command"]["name"] == payload["command"]["name"]


def test_symbolic_quality_gate_failure_preserves_explicit_reason(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli

    reason = (
        "post_rerank_quality_gate_failed: "
        "no final candidate passed lightweight/QD gates; "
        "best_miss=rank=1 period=10 rank_ic=0.077250"
    )
    payload = {
        "ok": False,
        "exit_code": harness_cli.EXIT_QUALITY_GATE,
        "run_id": "sym_fail",
        "failure_reason": reason,
        "post_rerank": {
            "enabled": True,
            "required": True,
            "dual_gate_passed": False,
            "selected_reason": "fallback_search_best_no_dual_gate_pass",
            "quality_gate_failure_reason": reason,
            "top_k": 9,
            "qd_bucket_count": 0,
        },
        "validation": {"ok": True},
    }
    command = [
        sys.executable,
        "-c",
        "import sys; print(sys.argv[1]); sys.exit(4)",
        json.dumps(payload),
    ]

    result = harness_cli._run_subprocess(
        action="symbolic-factor-mining",
        output_dir=tmp_path / "out",
        run_id="sym_fail",
        command=command,
        timeout_sec=30,
        started_at=harness_cli._utc_now(),
        artifacts=[],
        json_out="",
        success_metrics_builder=harness_cli._extract_symbolic_factor_mining_metrics,
    )

    assert result.ok is False
    assert result.exit_code == harness_cli.EXIT_QUALITY_GATE
    assert result.reason == "post_rerank_quality_gate_failed"
    assert result.metrics["failure_reason"] == reason
    assert result.metrics["post_rerank"]["dual_gate_passed"] is False
    assert reason in result.stderr_tail


def test_fake_result_is_machine_readable(tmp_path: Path) -> None:
    proc = _run(tmp_path, "single-factor-analysis", "--fake-result", "success")
    payload = _payload(proc)
    assert proc.returncode == 0
    assert payload["ok"] is True
    assert payload["command"]["name"] == "single-factor-analysis"


def test_single_factor_materialize_only_is_forwarded(tmp_path: Path, capsys, monkeypatch) -> None:
    proc = _run(
        tmp_path,
        "single-factor-analysis",
        "--dry-run",
        "--config",
        "config/dynamic.json",
        "--factor",
        "factors/exp/example.py",
        "--materialize-only",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )

    assert proc.returncode == 0, proc.stderr
    payload = _payload(proc)
    assert payload["command"]["argv"][-1] == "--materialize-only"
    assert payload["metrics"]["planned_materialize_only"] is True


def test_single_factor_materialize_only_requires_explicit_factor(tmp_path: Path, capsys, monkeypatch) -> None:
    proc = _run(
        tmp_path,
        "single-factor-analysis",
        "--dry-run",
        "--config",
        "config/dynamic.json",
        "--materialize-only",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )

    assert proc.returncode == 2
    assert "--materialize-only requires --factor" in proc.stderr


def test_single_factor_mining_only_is_forwarded(tmp_path: Path, capsys, monkeypatch) -> None:
    proc = _run(
        tmp_path,
        "single-factor-analysis",
        "--dry-run",
        "--factor",
        "factors/exp/example.py",
        "--mining-only",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )

    assert proc.returncode == 0, proc.stderr
    assert "--mining-only" in _payload(proc)["command"]["argv"]


def test_factor_synthesis_resolves_relative_config_from_repo_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli
    from tools.agent_harness import runner as harness_runner

    repo_root = tmp_path / "execution_repo"
    config_path = repo_root / "config" / "test_factor_synthesis.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text('{"synthesis_methods": {"demo": {"method": "weighted_sum"}}}', encoding="utf-8")

    monkeypatch.setattr(harness_runner, "REPO_ROOT", repo_root)
    monkeypatch.setattr(
        harness_runner, "DEFAULT_OUTPUT_ROOT", repo_root / "outputs" / "agent_harness"
    )
    monkeypatch.setattr(
        harness_runner,
        "DEFAULT_MONITOR_DB",
        repo_root / "data" / "duckdb" / "analysis_results.duckdb",
    )

    captured: dict[str, object] = {}

    def _fake_run_subprocess(**kwargs):
        captured.update(kwargs)
        return harness_cli.HarnessResult(
            action="factor-synthesis",
            ok=True,
            exit_code=harness_cli.EXIT_SUCCESS,
            status="succeeded",
            reason="ok",
            mode="subprocess",
            output_dir=Path(kwargs["output_dir"]),
            command=list(kwargs["command"]),
            metrics={},
            artifacts=[],
            warnings=[],
            run_id="",
        )

    monkeypatch.setattr(harness_runner, "_run_subprocess", _fake_run_subprocess)

    args = argparse.Namespace(
        config="config/test_factor_synthesis.json",
        output_root="",
        run_id="",
        fake_result="",
        dry_run=False,
        json_out="",
        timeout_sec=30,
        return_series_output_dir="",
    )

    result = harness_cli._handle_factor_synthesis(args)

    assert result.ok is True
    assert captured["command"][:-4] == [
        sys.executable,
        str(repo_root / "run_factor_synthesis.py"),
        "--config",
        str(config_path),
        "--return-series-output-dir",
        str(
            repo_root
            / "outputs"
            / "agent_harness"
            / "factor-synthesis"
            / captured["output_dir"].name
            / "attempts"
            / captured["command"][-1]
            / "returns"
        ),
        "--run-id",
        captured["output_dir"].name,
    ]
    from tools.agent_harness.run_result import execution_result

    command = captured["command"]
    with execution_result(command[-3], command="factor-synthesis", run_id=captured["output_dir"].name,
                          execution_id=command[-1], config_path=config_path) as payload:
        payload["execution"].update(expected=1, completed=1)
        payload["metrics"]["ic_summaries"] = [
            dict(synthesis_name="demo", factor_name="demo", status="succeeded", overall_ic=0.1),
        ]
    metrics = captured["success_metrics_builder"]("", "")
    assert metrics["execution"]["completed"] == 1


def test_factor_synthesis_neutralized_input_warning_is_structured(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli

    warning = "[中性化输入缺失] raw=FactorA expected=FactorA__neu fallback=raw"
    warnings = harness_cli._extract_neutralized_input_warnings(
        "", f"2026-07-10 12:00:00,000 - FactorSynthesizer - WARNING - {warning}"
    )
    metrics = harness_cli._assemble_factor_synthesis_metrics(
        {"synthesis_methods": {"demo": {}}}, [], [], [], [], warnings
    )

    assert metrics["neutralized_input_warning_count"] == 1
    assert metrics["neutralized_input_warnings"] == [warning]
    result = harness_cli._success_result(
        action="factor-synthesis",
        mode="subprocess",
        output_dir=tmp_path,
        run_id="run",
        command=["factor-synthesis"],
        started_at=harness_cli._utc_now(),
        metrics={k: v for k, v in metrics.items() if k != "_warnings"},
        artifacts=[],
        warnings=metrics["_warnings"],
    )
    assert result.to_dict()["warnings"] == [warning]




def _write_external_bar_workspace(caller_dir: Path) -> None:
    import duckdb
    import pandas as pd
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig

    caller_dir.mkdir(parents=True, exist_ok=True)
    assert not caller_dir.resolve().is_relative_to(REPO_ROOT.resolve())
    days = ("2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09")
    pd.DataFrame([
        {
            "timestamp": f"{day}T21:00:00Z", "instrument_id": inst,
            "open": 100.0 + idx * 10.0 + d * 0.5, "high": 101.0 + idx * 10.0 + d * 0.5,
            "low": 99.0 + idx * 10.0 + d * 0.5, "close": 100.0 + idx * 10.0 + d * 0.5 + 0.3 * ((d % 2) * 2 - 1),
            "volume": 1000.0 + d * 10.0,
        }
        for idx, inst in enumerate(("AAPL.XNYS", "MSFT.XNYS")) for d, day in enumerate(days)
    ]).to_csv(caller_dir / "bars.csv", index=False)
    (caller_dir / "my_factor.py").write_text(
        "import pandas as pd\nfrom utils.factor_base import FactorBase\n\n"
        "class ExternalCwdFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n"
        '        vals = self.session_rolling(data, "close", 2, min_periods=1, within_session=False)\n'
        '        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)\n',
        encoding="utf-8",
    )
    cols = {n: n for n in ("timestamp", "instrument_id", "open", "high", "low", "close", "volume")}
    slot_cfg = SlotConfig(
        1, "ext_ny_slot",
        ProviderConfig("pmc", {"calendar_id": "XNYS", "start": days[0], "end": days[-1]}),
        ProviderConfig("csv_files", {"frequency": "1d", "timestamp_anchor": "bar_end",
                                     "source_timezone": "UTC", "volume_mode": "interval",
                                     "data_version": "fixture", "paths": ["bars.csv"], "column_mapping": cols}),
        ProviderConfig("static", {"instruments": {i: {"asset_class": "equity", "currency": "USD"} for i in ("AAPL.XNYS", "MSFT.XNYS")},
                                  "universes": {"us": ["AAPL.XNYS", "MSFT.XNYS"]}}),
        ProviderConfig("none", {}), ProviderConfig("open", {}),
        ExecutionProfile("open", "close", 1, -1, "decimal", "endpoints_only", "cross_session"),
    )
    (caller_dir / "slot.json").write_text(json.dumps(slot_cfg.as_dict()), encoding="utf-8")
    (caller_dir / "ts_config.json").write_text(json.dumps({
        "analysis_mode": "time_series", "slot": "slot.json", "start_date": days[0], "end_date": days[-1],
        "frequency": "1d", "horizons": [1], "n_quantiles": 2, "min_ic_samples": 2,
        "min_cross_section_size": 2, "output_dir": "out/cfg_eval", "results_db": "results/cfg.duckdb",
    }), encoding="utf-8")
    with duckdb.connect(str(caller_dir / "daily_input.duckdb")) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-31")
        conn.execute(
            "CREATE TABLE price_data_daily AS WITH prices AS ("
            "SELECT date, stock_code, 100 * pow(1 + rate, row_number() OVER (PARTITION BY stock_code ORDER BY date)) AS close "
            "FROM trading_calendar CROSS JOIN (VALUES ('A', 0.01), ('B', 0.02), ('C', 0.03), ('D', 0.04)) AS assets(stock_code, rate) "
            "WHERE is_open) SELECT *, close AS open, close AS high, close AS low, 1000 AS volume, 1000 * close AS money, 1.0 AS factor FROM prices"
        )
    (caller_dir / "daily_factor.py").write_text(
        "import pandas as pd\nfrom utils.factor_base import FactorBase\n\n"
        "class SiteDailyFactor(FactorBase):\n"
        "    def _get_raw_data_for_factor(self):\n"
        "        return self._fetch_raw_data(['close'], table_name='price_data')\n"
        "    def calculate_factor(self, data):\n"
        "        dates = pd.to_datetime(data['date']).drop_duplicates().sort_values()\n"
        "        return pd.DataFrame({a: r for r, a in enumerate('ABCD')}, index=dates)\n",
        encoding="utf-8",
    )
    (caller_dir / "daily_sfa.json").write_text(json.dumps({
        "duckdb_path": "daily_input.duckdb", "start_date": "2024-01-02", "end_date": "2024-01-22",
        "code_list": list("ABCD"), "ic_periods": [1], "n_quantiles": 2, "max_workers": 1,
        "results_export_parquet": False, "use_duckdb_cache": False,
    }), encoding="utf-8")


def _run_harness_cli(cwd: Path, env: dict[str, str], *args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "tools.agent_harness.cli", *args],
        cwd=str(cwd), env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    return json.loads(proc.stdout)


def test_external_cwd_and_site_packages_path_resolution(tmp_path: Path, monkeypatch) -> None:
    from tools.agent_harness import cli as harness_cli
    from tools.agent_harness import d9_capacity_audit, runner
    from utils.local_outputs import output_root
    from utils.output_paths import execution_directory

    caller_dir = (tmp_path / "ext_caller").resolve()
    caller_dir.mkdir()
    (caller_dir / "cfg.json").write_text("{}", encoding="utf-8")
    (caller_dir / "factor.py").write_text("class F: pass\n", encoding="utf-8")
    site_dir = (tmp_path / "venv" / "lib" / "python3.12" / "site-packages").resolve()
    site_dir.mkdir(parents=True)

    for key in ("ALPHAKILN_OUTPUTS_DIR", "ALPHAKILN_ROOT", "TASK_MANAGER_ROOT", "QUANT_EXECUTION_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(caller_dir)

    for fake_repo_root in (REPO_ROOT, site_dir):
        monkeypatch.setattr(runner, "REPO_ROOT", fake_repo_root)
        assert runner._resolve_repo_relative_path("cfg.json") == caller_dir / "cfg.json"
        assert runner._resolve_repo_relative_path("factor.py") == caller_dir / "factor.py"
        assert runner._resolve_args_output_root("") == caller_dir / "outputs" / "agent_harness"
        assert runner._default_monitor_db() == caller_dir / "data" / "duckdb" / "analysis_results.duckdb"
        assert runner._default_task_root() == caller_dir
        assert runner._subprocess_cwd() == caller_dir
        assert output_root() == caller_dir
        assert execution_directory().is_relative_to(caller_dir / "outputs" / "agent_harness")
        assert Path(harness_cli.build_parser().parse_args(["outputs-gc"]).task_root) == caller_dir
        assert Path(harness_cli.build_parser().parse_args(["monitor-refresh"]).database_path) == (
            caller_dir / "data" / "duckdb" / "analysis_results.duckdb"
        )
        monkeypatch.setattr(d9_capacity_audit, "REPO_ROOT", fake_repo_root)
        assert d9_capacity_audit._configured_path("rel/proto.json", caller_dir / "cfg.json", "frozen_protocol_path") == (
            caller_dir / "rel" / "proto.json"
        )

    assert harness_cli.main([
        "single-factor-analysis", "--dry-run", "--config", "cfg.json", "--factor", "factor.py", "--json-out", "out/dry.json",
    ]) == 0
    dry_payload = json.loads((caller_dir / "out" / "dry.json").read_text(encoding="utf-8"))
    assert Path(dry_payload["summary"]["summary_path"]).is_relative_to(caller_dir / "outputs" / "agent_harness")
    assert str(caller_dir / "cfg.json") in dry_payload["command"]["argv"]
    assert str(caller_dir / "factor.py") in dry_payload["command"]["argv"]
    assert not any(site_dir.iterdir())


@pytest.mark.slow
def test_external_cwd_cli_resolves_relative_paths_and_outputs_to_cwd(tmp_path: Path) -> None:
    import os

    caller_dir = (tmp_path / "external_caller").resolve()
    _write_external_bar_workspace(caller_dir)
    env = {k: v for k, v in os.environ.items() if k not in ("ALPHAKILN_OUTPUTS_DIR", "ALPHAKILN_ROOT", "TASK_MANAGER_ROOT")}
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)

    payload = _run_harness_cli(
        caller_dir, env, "time-series-analysis", "--config", "ts_config.json",
        "--factor", "my_factor.py", "--output-dir", "out/cli_eval",
        "--results-db", "results/cli_ts.duckdb", "--json-out", "out/ts_cli.json",
    )
    assert payload["ok"] is True and (caller_dir / "out" / "ts_cli.json").is_file()
    assert Path(payload["summary"]["summary_path"]).resolve().is_relative_to(caller_dir / "outputs" / "agent_harness")
    assert (caller_dir / "out" / "cli_eval" / "summary.json").is_file() and not (caller_dir / "out" / "cfg_eval").exists()
    assert (caller_dir / "results" / "cli_ts.duckdb").is_file() and not (caller_dir / "results" / "cfg.duckdb").exists()


@pytest.mark.slow
def test_site_packages_install_writes_only_to_cwd_and_keeps_package_assets(tmp_path: Path) -> None:
    import hashlib, os, shutil

    site_dir = (tmp_path / "venv" / "lib" / "python3.12" / "site-packages").resolve()
    site_dir.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for d in ("tools", "utils", "slots", "backtest_and_analysis", "data_pipeline", "factor_synthesis", "factors/_shared", "scripts", "config"):
        if (REPO_ROOT / d).is_dir():
            shutil.copytree(REPO_ROOT / d, site_dir / d, ignore=ignore)
    assert [p.name for p in (site_dir / "factors").iterdir()] == ["_shared"]
    for f in ("run_analysis_main.py", "run_factor_synthesis.py", "run_symbolic_factor_mining.py"):
        if (REPO_ROOT / f).is_file():
            shutil.copy2(REPO_ROOT / f, site_dir / f)

    caller_dir = (tmp_path / "user_workspace").resolve()
    _write_external_bar_workspace(caller_dir)
    def _snap(root: Path) -> dict[str, str | None]:
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None for p in sorted(root.rglob("*"))}

    before_snapshot = _snap(site_dir)
    env = {k: v for k, v in os.environ.items() if k not in ("ALPHAKILN_OUTPUTS_DIR", "ALPHAKILN_ROOT", "TASK_MANAGER_ROOT", "QUANT_DATA_BINDINGS")}
    env.update(PYTHONPATH=str(site_dir), PYTHONDONTWRITEBYTECODE="1")

    def _set_readonly(readonly: bool) -> None:
        for p in sorted(site_dir.rglob("*"), reverse=True):
            os.chmod(p, (0o555 if p.is_dir() else 0o444) if readonly else (0o755 if p.is_dir() else 0o644))
        os.chmod(site_dir, 0o555 if readonly else 0o755)

    _set_readonly(True)
    try:
        ts_payload = _run_harness_cli(
            caller_dir, env, "time-series-analysis", "--config", "ts_config.json",
            "--factor", "my_factor.py", "--output-dir", "out/site_cli_eval", "--results-db", "results/site.duckdb",
        )
        assert ts_payload["ok"] is True and (caller_dir / "results" / "site.duckdb").is_file()
        assert Path(ts_payload["summary"]["summary_path"]).resolve().is_relative_to(caller_dir / "outputs" / "agent_harness")
        assert (caller_dir / "out" / "site_cli_eval" / "summary.json").is_file() and not (caller_dir / "out" / "cfg_eval").exists()

        sfa_payload = _run_harness_cli(caller_dir, env, "single-factor-analysis", "--config", "daily_sfa.json", "--factor", "daily_factor.py")
        expected_db = (caller_dir / "data" / "duckdb" / "analysis_results.duckdb").resolve()
        assert sfa_payload["ok"] is True and expected_db.is_file()
        assert Path(sfa_payload["summary"]["summary_path"]).resolve().is_relative_to(caller_dir / "outputs" / "agent_harness")

        mon_payload = _run_harness_cli(caller_dir, env, "monitor-refresh")
        assert mon_payload["ok"] is True and Path(mon_payload["metrics"]["database_path"]).resolve() == expected_db and mon_payload["metrics"]["factor_count"] >= 1

        synth_payload = _run_harness_cli(caller_dir, env, "factor-synthesis", "--dry-run")
        assert synth_payload["command"]["argv"][1] == str(site_dir / "run_factor_synthesis.py")
        assert synth_payload["metrics"]["planned_config"] == str(site_dir / "config" / "synthesis" / "presets" / "lasso.yaml")
    finally:
        _set_readonly(False)

    assert _snap(site_dir) == before_snapshot


@pytest.mark.parametrize("subcommand", ["symbolic-factor-mining", "factor-synthesis"])
def test_harness_missing_default_config_exits_2_with_guidance(
    tmp_path: Path, capsys, monkeypatch, subcommand: str
) -> None:
    """G1: missing default --config exits 2 with structured --config guidance."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli
    from tools.agent_harness import runner as harness_runner

    empty_repo = tmp_path / "public_like_repo"
    empty_repo.mkdir()
    monkeypatch.setattr(harness_runner, "REPO_ROOT", empty_repo)
    monkeypatch.chdir(empty_repo)

    output_root = tmp_path / "harness_out"
    capsys.readouterr()
    try:
        rc = int(harness_cli.main([subcommand, "--output-root", str(output_root)]))
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc == 2
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert payload["summary"]["reason"] == "missing_config"
    assert "--config" in payload["error"]["message"]
    assert "--config" in payload["metrics"]["error"]


def test_run_factor_synthesis_missing_default_config_exits_2_with_guidance(
    tmp_path: Path, capsys, monkeypatch,
) -> None:
    """G1: direct run_factor_synthesis.py without default config exits 2 with --config hint."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    import run_factor_synthesis

    monkeypatch.setattr(run_factor_synthesis, "FactorSynthesizer", object)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_factor_synthesis.py"])
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_info:
        run_factor_synthesis.main()
    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    error_lines = [line for line in captured.err.splitlines() if "error:" in line.lower()]
    assert error_lines and "--config" in "\n".join(error_lines)


@pytest.mark.parametrize(
    "case",
    ["no_config", "no_config_use_dynamic", "empty_pools_config", "two_pools_config"],
)
def test_single_factor_materialize_only_invalid_pools_exits_2_without_invalid_result(
    tmp_path: Path, capsys, monkeypatch, case: str
) -> None:
    """G4: --materialize-only without unique dynamic pool exits 2 and writes result.json."""
    factor_file = tmp_path / "demo_factor.py"
    factor_file.write_text("class DemoFactor:\n    pass\n", encoding="utf-8")

    args = ["single-factor-analysis", "--factor", str(factor_file), "--materialize-only"]
    if case == "no_config_use_dynamic":
        args.append("--use-dynamic")
    elif case == "empty_pools_config":
        cfg = tmp_path / "empty_pools.json"
        cfg.write_text(
            json.dumps({"database": {"duckdb_path": "unused.duckdb", "fundamental_table": "factor_data"}}),
            encoding="utf-8",
        )
        args.extend(["--config", str(cfg)])
    elif case == "two_pools_config":
        cfg = tmp_path / "two_pools.json"
        cfg.write_text(
            json.dumps(
                {
                    "database": {"duckdb_path": "unused.duckdb", "fundamental_table": "factor_data"},
                    "dynamic_pools": {
                        "pool_a": {"filters": []},
                        "pool_b": {"filters": []},
                    },
                }
            ),
            encoding="utf-8",
        )
        args.extend(["--config", str(cfg)])

    proc = _run(tmp_path / "harness_out", *args, capsys=capsys, monkeypatch=monkeypatch)
    payload = _payload(proc)
    assert proc.returncode == 2
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert payload["summary"]["reason"] != "invalid_execution_result"
    assert "--materialize-only" in payload["error"]["message"]
    assert "dynamic pool" in payload["error"]["message"]
    result_artifacts = [a for a in payload["artifacts"] if a["artifact_type"] == "execution_result"]
    assert result_artifacts and Path(result_artifacts[0]["path"]).is_file()


@pytest.mark.parametrize("table", ["omit", None, "", "   "])
@pytest.mark.parametrize("trigger", ["use_dynamic_flag", "dynamic_pools_cfg"])
def test_single_factor_dynamic_missing_fundamental_table_exits_2_before_sql(
    tmp_path: Path, capsys, monkeypatch, table, trigger: str
) -> None:
    """G2: Harness single-factor-analysis rejects missing/blank fundamental_table with rc=2 before SQL."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    import utils.dynamic_stock_pool as dsp

    monkeypatch.setattr(
        dsp,
        "DynamicStockPoolManager",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("SQL/DynamicStockPoolManager must not run")),
    )
    db_cfg: dict = {"duckdb_path": str(tmp_path / "unused.duckdb")}
    if table != "omit":
        db_cfg["fundamental_table"] = table
    raw_cfg: dict = {"database": db_cfg}
    if trigger == "dynamic_pools_cfg":
        raw_cfg["dynamic_pools"] = {"p1": {"filters": []}}
    cfg = tmp_path / "dyn.json"
    cfg.write_text(json.dumps(raw_cfg), encoding="utf-8")
    factor_file = tmp_path / "demo_factor.py"
    factor_file.write_text("class DemoFactor:\n    pass\n", encoding="utf-8")

    argv = ["single-factor-analysis", "--config", str(cfg), "--factor", str(factor_file)]
    if trigger == "use_dynamic_flag":
        argv.append("--use-dynamic")

    proc = _run(tmp_path / "harness_out", *argv, capsys=capsys, monkeypatch=monkeypatch)
    payload = _payload(proc)
    assert proc.returncode == 2
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert payload["summary"]["reason"] != "invalid_execution_result"
    assert "database.fundamental_table" in payload["error"]["message"]
    assert "database.fundamental_table" in payload["metrics"]["error"]


@pytest.mark.parametrize("directory", [False, True])
def test_daily_dry_run_preserves_results_db_preflight(
    tmp_path: Path, capsys, monkeypatch, directory: bool
) -> None:
    """C1: --dry-run preserves --results-db validation and --bar-results-db command forwarding."""
    cfg = tmp_path / "daily.json"
    cfg.write_text(json.dumps({"database": {"duckdb_path": "unused.duckdb"}}), encoding="utf-8")
    db = tmp_path / "out.duckdb"
    if directory:
        db.mkdir()
    proc = _run(
        tmp_path / "harness",
        "single-factor-analysis",
        "--config",
        str(cfg),
        "--results-db",
        str(db),
        "--dry-run",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )
    payload = _payload(proc)
    if directory:
        assert proc.returncode == 2
        assert payload["summary"]["reason"] == "bar_evaluation_store_precondition_failed"
    else:
        assert proc.returncode == 0
        argv = payload["command"]["argv"]
        assert argv[argv.index("--bar-results-db") + 1] == str(db)
        assert not db.exists()


def test_agent_harness_has_no_stdout_metric_regex_parsers() -> None:
    """CE-5: no regex parsing 夏普比率 / 最大回撤 under tools/agent_harness/, removed helpers absent."""
    from tools.agent_harness import cli as harness_cli, metrics_parsers

    for py_file in sorted((REPO_ROOT / "tools" / "agent_harness").rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        assert "夏普比率" not in text and "最大回撤" not in text, str(py_file)
    for name in (
        "_BACKTEST_HEADER_RE", "_BACKTEST_METRIC_RE", "_ANNUAL_RETURN_RE", "_VECTORBT_RESULT_SUMMARIES_RE",
        "_IC_PERIOD_RE", "_IC_OVERALL_RE", "_IR_PERIOD_RE", "_IR_OVERALL_RE", "_SYNTHESIS_DIAGNOSTICS_RE",
        "_BENCHMARK_REPORT_RE", "_parse_factor_synthesis_backtest_runs", "_parse_vectorbt_result_summaries",
        "_extract_factor_synthesis_metrics", "_parse_factor_synthesis_ic_summary",
        "_parse_factor_synthesis_diagnostics", "_parse_benchmark_reports", "_pct_to_ratio",
    ):
        assert not hasattr(metrics_parsers, name) and not hasattr(harness_cli, name), name
    assert callable(metrics_parsers._extract_neutralized_input_warnings)
    assert callable(metrics_parsers._extract_symbolic_factor_mining_metrics)


def test_symbolic_mining_default_config_and_null_analysis_config(tmp_path: Path) -> None:
    """A4: default --config points to dso_default.yaml; analysis_config: null fails fast with ValueError."""
    from factor_mining.symbolic.pipeline import materialize_rerank_candidate, run_symbolic_mining_pipeline
    from tools.agent_harness import cli as harness_cli

    default_cfg = Path(harness_cli.build_parser().parse_args(["symbolic-factor-mining"]).config).resolve()
    assert default_cfg == (REPO_ROOT / "config" / "factors" / "mining" / "dso_default.yaml").resolve()
    assert default_cfg.is_file()

    novelty = tmp_path / "novelty.json"
    novelty.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="analysis_config"):
        run_symbolic_mining_pipeline(str(default_cfg), novelty_context_path=str(novelty))
    with pytest.raises(ValueError, match="analysis_config"):
        materialize_rerank_candidate(str(default_cfg), run_id="r1", rank=1)


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--horizons", "1,5"),
        ("--entry-offset-bars", "1"),
        ("--n-quantiles", "5"),
        ("--output-dir", "bar_out"),
        ("--calendar", "XSHG"),
        ("--view", "ETH"),
        ("--factors-csv", "factors.csv"),
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_nere3289_daily_single_factor_rejects_bar_only_flags(
    tmp_path: Path, capsys, monkeypatch, flag: str, value: str, dry_run: bool,
) -> None:
    """NERE-3289 C2 (#11): legacy daily single-factor-analysis fails closed on 7 Bar/Slot flags."""
    cfg = tmp_path / "daily.json"
    cfg.write_text(json.dumps({"database": {"duckdb_path": "unused.duckdb"}}), encoding="utf-8")
    argv = ["single-factor-analysis", "--config", str(cfg), flag, value]
    if dry_run:
        argv.append("--dry-run")

    proc = _run(tmp_path / "harness", *argv, capsys=capsys, monkeypatch=monkeypatch)
    payload = _payload(proc)
    assert proc.returncode == 2
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert flag in payload["error"]["message"]


@pytest.mark.parametrize("bad_mode", ["invalid", "", "CROSS_SECTIONAL"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_nere3289_daily_single_factor_rejects_invalid_analysis_mode(
    tmp_path: Path, capsys, monkeypatch, bad_mode: str, dry_run: bool,
) -> None:
    """NERE-3289 C2 (#11): legacy daily single-factor-analysis rejects invalid --analysis-mode."""
    cfg = tmp_path / "daily.json"
    cfg.write_text(json.dumps({"database": {"duckdb_path": "unused.duckdb"}}), encoding="utf-8")
    argv = ["single-factor-analysis", "--config", str(cfg), "--analysis-mode", bad_mode]
    if dry_run:
        argv.append("--dry-run")

    proc = _run(tmp_path / "harness", *argv, capsys=capsys, monkeypatch=monkeypatch)
    payload = _payload(proc)
    assert proc.returncode == 2
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert "--analysis-mode" in payload["error"]["message"]


def test_nere3289_daily_single_factor_allows_cross_sectional_and_preserves_bar_route(
    tmp_path: Path, capsys, monkeypatch,
) -> None:
    """NERE-3289 C2 (#11): --analysis-mode cross_sectional passes daily dry-run; Bar route stays intact."""
    cfg = tmp_path / "daily.json"
    cfg.write_text(json.dumps({"database": {"duckdb_path": "unused.duckdb"}}), encoding="utf-8")
    proc_daily = _run(
        tmp_path / "harness_daily",
        "single-factor-analysis",
        "--config",
        str(cfg),
        "--analysis-mode",
        "cross_sectional",
        "--dry-run",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )
    payload_daily = _payload(proc_daily)
    assert proc_daily.returncode == 0
    assert payload_daily["ok"] is True

    proc_bar = _run(
        tmp_path / "harness_bar",
        "single-factor-analysis",
        "--analysis-mode",
        "time_series",
        "--horizons",
        "1,5",
        "--view",
        "ETH",
        "--dry-run",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )
    payload_bar = _payload(proc_bar)
    assert proc_bar.returncode == 0
    assert payload_bar["ok"] is True
    assert "tools.agent_harness.time_series_analysis" in payload_bar["command"]["argv"]


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--horizons", "1,5"),
        ("--entry-offset-bars", "1"),
        ("--n-quantiles", "5"),
        ("--output-dir", "bar_out"),
        ("--calendar", "XSHG"),
        ("--view", "ETH"),
        ("--factors-csv", "factors.csv"),
        ("--analysis-mode", "invalid"),
    ],
)
def test_nere3289_daily_colab_rejects_unsupported_args(
    tmp_path: Path, monkeypatch, capsys, flag: str, value: str,
) -> None:
    """NERE-3289 Gate 1 R1 P1-1: daily Colab dry-run reuses local validation and fails closed with rc=2."""
    import duckdb

    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("ALPHAKILN_DISABLE_REMOTE", "ALPHAKILN_CONFIG", "QUANT_DATA_BINDINGS", "QUANT_OUTPUT_CONTEXT"):
        monkeypatch.delenv(key, raising=False)
    db, cfg = tmp_path / "daily.duckdb", tmp_path / "daily.json"
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE price_data_daily AS SELECT DATE '2024-01-02' AS date, "
            "'DEMO' AS stock_code, 10.0 AS close"
        )
        conn.execute(
            "CREATE TABLE trading_calendar AS SELECT day::DATE AS date, true AS is_open, "
            "'LOCAL_A_SHARE_XSHG_CROSSCHECKED' AS calendar_id FROM generate_series("
            "DATE '2024-01-02', DATE '2024-01-05', INTERVAL 1 DAY) AS d(day)"
        )
    cfg.write_text(
        json.dumps({"duckdb_path": str(db), "start_date": "2024-01-02", "end_date": "2024-01-02", "ic_periods": [1]}),
        encoding="utf-8",
    )
    proc = _run(
        tmp_path / "out",
        "single-factor-analysis",
        "--executor", "colab",
        "--remote-dir", str(tmp_path / "drive"),
        "--config", str(cfg),
        "--dry-run",
        flag, value,
        capsys=capsys,
        monkeypatch=monkeypatch,
    )
    payload = _payload(proc)
    assert (proc.returncode, payload["ok"]) == (2, False)
    assert payload["summary"]["reason"] == "unsupported_daily_arguments"
    assert flag in payload["error"]["message"]


def test_nere3289_daily_colab_preserves_remote_disable_and_valid_cross_sectional(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    """NERE-3289 Gate 1 R1 P1-1: remote disable precedence and valid cross_sectional Colab dry-run stay intact."""
    import duckdb

    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("ALPHAKILN_CONFIG", "QUANT_DATA_BINDINGS", "QUANT_OUTPUT_CONTEXT"):
        monkeypatch.delenv(key, raising=False)
    db, cfg = tmp_path / "daily.duckdb", tmp_path / "daily.json"
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE price_data_daily AS SELECT DATE '2024-01-02' AS date, "
            "'DEMO' AS stock_code, 10.0 AS close"
        )
        conn.execute(
            "CREATE TABLE trading_calendar AS SELECT day::DATE AS date, true AS is_open, "
            "'LOCAL_A_SHARE_XSHG_CROSSCHECKED' AS calendar_id FROM generate_series("
            "DATE '2024-01-02', DATE '2024-01-05', INTERVAL 1 DAY) AS d(day)"
        )
    cfg.write_text(
        json.dumps({"duckdb_path": str(db), "start_date": "2024-01-02", "end_date": "2024-01-02", "ic_periods": [1]}),
        encoding="utf-8",
    )

    # 1. ALPHAKILN_DISABLE_REMOTE=1 still takes precedence over daily argument validation.
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "1")
    proc_disabled = _run(
        tmp_path / "out_disabled",
        "single-factor-analysis",
        "--executor", "colab",
        "--remote-dir", str(tmp_path / "drive"),
        "--config", str(cfg),
        "--dry-run",
        "--horizons", "1,5",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )
    payload_disabled = _payload(proc_disabled)
    assert (proc_disabled.returncode, payload_disabled["ok"]) == (2, False)
    assert payload_disabled["summary"]["reason"] == "remote_execution_disabled"

    # 2. Valid --analysis-mode cross_sectional succeeds on daily Colab dry-run.
    monkeypatch.delenv("ALPHAKILN_DISABLE_REMOTE", raising=False)
    proc_ok = _run(
        tmp_path / "out_ok",
        "single-factor-analysis",
        "--executor", "colab",
        "--remote-dir", str(tmp_path / "drive"),
        "--config", str(cfg),
        "--dry-run",
        "--analysis-mode", "cross_sectional",
        capsys=capsys,
        monkeypatch=monkeypatch,
    )
    payload_ok = _payload(proc_ok)
    assert (proc_ok.returncode, payload_ok["ok"]) == (0, True)
    assert payload_ok["metrics"]["remote_command"] == "single-factor-analysis"


def _build_d9_audit_fixture(tmp_path: Path, *, gamma: float, weights: dict, selection_extra: dict | None = None):
    import hashlib

    tmp_path.mkdir(parents=True, exist_ok=True)
    models, windows = [], []
    for day in range(1, 13):
        train = {"train_start": f"2024-12-{day:02}", "train_end": "2024-12-31"}
        date = f"2025-01-{day:02}"
        selection = {
            **train,
            "validation_start": date,
            "validation_end": date,
            "selected_residual_gamma": gamma,
            **(selection_extra or {}),
        }
        models.append({"selection": selection, "weights": dict(weights)})
        windows.append({**train, "configured_factor_count": 2, "surviving_factor_count": 2})

    def write(name: str, payload: dict) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    end = "2025-01-12"
    context = {
        "model_bundle_path": write("models.json", {"index": {"models": models}}),
        "training_audit_path": write("training.json", {"windows": windows}),
        "expected_factor_count": 2,
        "max_allowed_date": end,
        "synthesis_name": "test",
        "group_name": "pair",
        "protocol_path": "protocol.json",
        "snapshot_path": "snapshot.json",
    }
    returns = tmp_path / "returns.csv"
    returns.write_bytes(b"date,return\n2025-01-12,0.0\n")
    metadata = {"end_date": end, "sha256": hashlib.sha256(returns.read_bytes()).hexdigest()}
    artifact = {
        "artifact_type": "algorithm_return_series",
        "format": "csv",
        "path": str(returns),
        "metadata_path": write("metadata.json", metadata),
    }
    return context, {"backtest_summary": {"return_series_artifact": artifact}}


@pytest.mark.parametrize("gamma,weight,inactive", [
    (0.5, 0.5, 0.0), (0.5, -0.5, -0.0), (0.0, 0.5, 0.0),
])
def test_nere3419_capacity_excludes_inactive_weights(tmp_path, gamma, weight, inactive):
    from tools.agent_harness.d9_capacity_audit import build_capacity_audit

    context, metrics = _build_d9_audit_fixture(
        tmp_path, gamma=gamma, weights={"f_pos": weight, "f_zero": inactive}
    )
    audit = build_capacity_audit(context, {}, metrics)
    active = {"f_pos": weight} if gamma else {}
    for window in audit["windows"]:
        assert window["active_residual_nonzero_count"] == len(active)
        assert window["active_factor_ids"] == list(active)
        assert window["active_coefficients"] == active
    for key in ("factor_selection_frequency", "coefficient_sign_stability"):
        assert audit["aggregate"][key] == ({"f_pos": 1.0} if gamma else {})


@pytest.mark.parametrize("gamma", [0.5, 0.0])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), True, False, "0.5"])
@pytest.mark.parametrize("target_field", ["weights", "residual_sleeve_coefficients"])
def test_nere3477_capacity_rejects_invalid_numeric_mappings(tmp_path, gamma, bad_value, target_field):
    from tools.agent_harness.d9_capacity_audit import D9CapacityAuditError, build_capacity_audit

    if target_field == "weights":
        weights = {"f_ok": 0.5, "f_bad": bad_value}
        extra = {"residual_sleeve_coefficients": {"f_ok": 0.5}}
    else:
        weights = {"f_ok": 0.5}
        extra = {"residual_sleeve_coefficients": {"f_ok": 0.5, "f_bad": bad_value}}

    context, metrics = _build_d9_audit_fixture(
        tmp_path, gamma=gamma, weights=weights, selection_extra=extra
    )
    with pytest.raises(D9CapacityAuditError) as exc_info:
        build_capacity_audit(context, {}, metrics)
    assert exc_info.value.code == "d9_audit_artifact_contract_failed"
    assert exc_info.value.details["ordinal"] == 1
    assert exc_info.value.details["field"] == target_field
    assert exc_info.value.details["factor"] == "f_bad"


@pytest.mark.parametrize(
    "gamma,selection_extra,expected_fitted,expected_active",
    [
        (0.5, {"residual_sleeve_coefficients": {}}, 1, 1),
        (0.0, {"residual_sleeve_coefficients": {}}, 0, 0),
        (0.5, {"residual_sleeve_coefficients": {}, "residual_sleeve_n_selected": 0}, 0, 1),
        (0.5, {"residual_sleeve_coefficients": None}, 1, 1),
    ],
    ids=[
        "legacy_positive_gamma_empty_dict_fallback",
        "explicit_empty_gamma_zero_no_fallback",
        "explicit_empty_with_n_selected_zero_no_fallback",
        "omitted_none_uses_weights",
    ],
)
def test_nere3477_capacity_empty_residual_coefficients_compat_and_explicit(
    tmp_path, gamma, selection_extra, expected_fitted, expected_active
):
    from tools.agent_harness.d9_capacity_audit import D9CapacityAuditError, build_capacity_audit

    context, metrics = _build_d9_audit_fixture(
        tmp_path,
        gamma=gamma,
        weights={"f_pos": 0.5, "f_zero": 0.0},
        selection_extra=selection_extra,
    )
    audit = build_capacity_audit(context, {}, metrics)
    assert all(w["fitted_residual_nonzero_count"] == expected_fitted for w in audit["windows"])
    assert all(w["active_residual_nonzero_count"] == expected_active for w in audit["windows"])

    bad_ctx, bad_metrics = _build_d9_audit_fixture(
        tmp_path / "bad",
        gamma=0.0,
        weights={"f_bad": float("nan")},
        selection_extra={"residual_sleeve_coefficients": {}},
    )
    with pytest.raises(D9CapacityAuditError) as exc_info:
        build_capacity_audit(bad_ctx, {}, bad_metrics)
    assert exc_info.value.details["field"] == "weights"
    assert exc_info.value.details["factor"] == "f_bad"


@pytest.mark.parametrize("bad_count", [True, False])
def test_nere3477_capacity_rejects_bool_residual_sleeve_n_selected(tmp_path, bad_count):
    from tools.agent_harness.d9_capacity_audit import D9CapacityAuditError, build_capacity_audit

    context, metrics = _build_d9_audit_fixture(
        tmp_path,
        gamma=0.5,
        weights={"f_pos": 0.5},
        selection_extra={"residual_sleeve_coefficients": {}, "residual_sleeve_n_selected": bad_count},
    )
    with pytest.raises(D9CapacityAuditError) as exc_info:
        build_capacity_audit(context, {}, metrics)
    assert exc_info.value.code == "d9_audit_artifact_contract_failed"
    assert exc_info.value.details["field"] == "residual_sleeve_n_selected"


def test_nere3477_d9_counts_fitted_weights_from_emitted_positive_gamma_bundle(tmp_path):
    from factor_synthesis.orchestration.bundle_emitter import build_lasso_bundle_model
    from tools.agent_harness.d9_capacity_audit import build_capacity_audit

    weights = {"f_pos": 0.5}
    context, metrics = _build_d9_audit_fixture(tmp_path, gamma=0.5, weights=weights)
    path = Path(context["model_bundle_path"])
    bundle = json.loads(path.read_text(encoding="utf-8"))
    models = bundle["index"]["models"]
    for i, model in enumerate(models):
        info = {**model["selection"], "n_selected": 1, "coefficients": weights}
        models[i] = build_lasso_bundle_model(
            train_end=info["train_end"],
            weights=weights,
            model_info=info,
            synthesis_config={},
            parent_baseline={},
        )
    path.write_text(json.dumps(bundle), encoding="utf-8")
    assert all(m["selection"]["residual_sleeve_coefficients"] is None for m in models)
    windows = build_capacity_audit(context, {}, metrics)["windows"]
    assert all(w["active_residual_nonzero_count"] == 1 for w in windows)
    assert all(w["fitted_residual_nonzero_count"] == 1 for w in windows)
