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


def test_factor_synthesis_extracts_structured_diagnostics(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"synthesis_methods": {"ar_demo_p1": {"method": "lightgbm"}}}),
        encoding="utf-8",
    )
    stdout = "\n".join(
        [
            "📊 TM_AR_DEMO IC数据分析:",
            "  1D: 均值=0.0320, 标准差=0.1100, 范围=[-0.2100, 0.2600], 正值占比=63.00%, 样本数=100",
            "🎯 TM_AR_DEMO 整体IC: 0.0320",
            "📈 TM_AR_DEMO IR数据分析:",
            "  1D: IR=0.4500",
            "🎯 TM_AR_DEMO 整体IR: 0.4500",
            "📋 TM_AR_DEMO 分位数收益分析:",
            "📊 VectorBT 回测结果 (top_pct=0.06):",
            "  年化收益: 82.4%",
            "  夏普比率: 2.32",
            "  Calmar比率: 3.35",
            "  Sortino比率: 3.66",
            "  最大回撤: -24.6%",
            "  总收益: 909.4%",
            "  交易次数: 88",
            "📅 年度收益分解:",
            "  2024: 149.8%",
            (
                "ALGORITHM_SYNTHESIS_DIAGNOSTICS: "
                '{"synthesis_name":"ar_demo_p1","method_family":"lightgbm",'
                '"model_count":4,"nonzero_feature_count_mean":2.0,'
                '"feature_importance_sum_mean":18.5,"final_composite_std":0.91,'
                '"blend_ratio_mean":0.42,"blend_ratio_max":0.5,'
                '"backtest_signature":{"sharpe_ratio":2.32}}'
            ),
        ]
    )

    metrics = harness_cli._extract_factor_synthesis_metrics(
        stdout, "", str(config_path)
    )

    assert metrics["synthesis_method_names"] == ["ar_demo_p1"]
    assert metrics["overall_ic"] == 0.032
    assert metrics["overall_ir"] == 0.45
    assert metrics["quality_metrics"]["overall_ic"] == 0.032
    assert metrics["quality_metrics"]["overall_ir"] == 0.45
    assert metrics["synthesis_diagnostic"]["synthesis_name"] == "ar_demo_p1"
    assert metrics["synthesis_diagnostic"]["feature_importance_sum_mean"] == 18.5
    assert metrics["backtest_summary"]["backtest_signature"]["annual_return"] == 0.824
    assert metrics["backtest_summary"]["backtest_signature"]["yearly_returns"] == {
        "2024": 1.498
    }


def test_factor_synthesis_extracts_return_series_artifacts_from_structured_summary(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"synthesis_methods": {"demo": {}}}), encoding="utf-8"
    )
    artifact = {
        "artifact_type": "algorithm_return_series",
        "format": "csv",
        "path": "outputs/agent_harness/run/returns/trial_a.csv",
        "metadata_path": "outputs/agent_harness/run/returns/trial_a.metadata.json",
        "trial_id": "trial_a",
        "selection_mode": "top_pct",
        "top_pct": 0.06,
        "top_k": None,
        "frequency": "daily",
        "return_column": "net_return",
    }
    stdout = "VECTORBT_RESULT_SUMMARIES: " + json.dumps(
        [
            {
                "trial_id": "trial_a",
                "selection_mode": "top_pct",
                "top_pct": 0.06,
                "annual_return": 0.22,
                "sharpe_ratio": 1.4,
                "return_series_artifact": artifact,
            }
        ]
    )

    metrics = harness_cli._extract_factor_synthesis_metrics(
        stdout, "", str(config_path)
    )

    assert metrics["backtest_runs"][0]["return_series_artifact"] == artifact
    assert metrics["backtest_summary"]["trial_id"] == "trial_a"


def test_factor_synthesis_does_not_load_unbound_benchmark_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli

    output_dir = tmp_path / "execution"
    output_dir.mkdir()
    report = {
        "benchmarks": {
            "factor1_top": {
                "net": {
                    "annual_turnover": 2.5,
                    "holding_count_violation_details": [{"orders": ["large"]}],
                }
            },
            "candidate": {
                "active_vs_parent": {
                    "benchmark": "factor1_top",
                    "annual_active_return": 0.02,
                    "information_ratio": 0.3,
                }
            },
        }
    }
    (output_dir / "benchmark_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "synthesis_methods": {"demo": {}},
                "output_settings": {"diagnostics_output_dir": str(output_dir)},
            }
        ),
        encoding="utf-8",
    )

    metrics = harness_cli._extract_factor_synthesis_metrics(
        "\n".join(
            [
                'VECTORBT_RESULT_SUMMARIES: [{"annual_turnover": 1.0}]',
                "ALGORITHM_BENCHMARK_REPORT_PATH: benchmark_report.json",
            ]
        ),
        "",
        str(config_path),
    )

    assert "benchmark_report" not in metrics
    assert "benchmark_report" not in metrics["backtest_summary"]
    assert metrics["quality_metrics"]["has_benchmark_report"] is False


def test_factor_synthesis_neutralized_input_warning_is_structured(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from tools.agent_harness import cli as harness_cli

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"synthesis_methods": {"demo": {}}}), encoding="utf-8"
    )
    warning = "[中性化输入缺失] raw=FactorA expected=FactorA__neu fallback=raw"

    metrics = harness_cli._extract_factor_synthesis_metrics(
        "",
        f"2026-07-10 12:00:00,000 - FactorSynthesizer - WARNING - {warning}",
        str(config_path),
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

    for key in ("QUANTATION_OUTPUTS_DIR", "TASK_MANAGER_ROOT", "FACTORPILOT_ROOT", "QUANT_EXECUTION_DIR"):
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
    env = {k: v for k, v in os.environ.items() if k not in ("QUANTATION_OUTPUTS_DIR", "TASK_MANAGER_ROOT", "FACTORPILOT_ROOT")}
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
    for d in ("tools", "utils", "slots", "backtest_and_analysis", "data_pipeline", "factor_synthesis", "scripts", "config"):
        if (REPO_ROOT / d).is_dir():
            shutil.copytree(REPO_ROOT / d, site_dir / d, ignore=ignore)
    for f in ("run_analysis_main.py", "run_factor_synthesis.py", "run_symbolic_factor_mining.py"):
        if (REPO_ROOT / f).is_file():
            shutil.copy2(REPO_ROOT / f, site_dir / f)

    caller_dir = (tmp_path / "user_workspace").resolve()
    _write_external_bar_workspace(caller_dir)
    def _snap(root: Path) -> dict[str, str | None]:
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None for p in sorted(root.rglob("*"))}

    before_snapshot = _snap(site_dir)
    env = {k: v for k, v in os.environ.items() if k not in ("QUANTATION_OUTPUTS_DIR", "TASK_MANAGER_ROOT", "FACTORPILOT_ROOT", "QUANT_DATA_BINDINGS")}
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
        assert synth_payload["metrics"]["planned_config"] == str(site_dir / "config" / "factor_synthesis_config.json")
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
