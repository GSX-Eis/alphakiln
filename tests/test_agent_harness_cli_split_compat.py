import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

from tools.agent_harness import cli, runner
from tools.agent_harness.handlers import time_series
from tools.agent_harness.run_result import execution_result


def test_cli_legacy_imports() -> None:
    callables = (
        "main build_parser HarnessResult "
        "_utc_now _tail _write_json _safe_read_json _resolve_repo_relative_path "
        "_bound_result_metrics _output_dir _success_result _failure_result _complete_result "
        "_fake_result _build_extra_metrics _classify_subprocess_failure "
        "_run_subprocess _run_subprocess_body _resolve_args_output_root _common_artifacts "
        "_strip_log_prefix _extract_neutralized_input_warnings _coerce_signature_float "
        "_build_backtest_signature _compact_benchmark_report "
        "_assemble_factor_synthesis_metrics _extract_symbolic_factor_mining_metrics "
        "_bar_artifact_paths _validate_bar_output_paths _parse_strict_utc_csv_column _duckdb_count_tables "
        "_handle_time_series_analysis _handle_read_bar_evaluations _handle_single_factor_analysis "
        "_handle_verify_factor_causality "
        "_handle_symbolic_factor_mining _handle_quanta_alpha_realize _handle_factor_synthesis "
        "_handle_parent_factor_screen _handle_monitor_refresh "
        "_handle_alignment_run _handle_bar_storage _handle_factor_values_store "
        "config_sha256 read_execution_result D9CapacityAuditError build_capacity_audit "
        "load_capacity_audit_context preflight_capacity_audit write_capacity_audit "
        "dataclass datetime timezone Path Dict List Mapping Sequence"
    ).split()
    for name in callables:
        assert callable(getattr(cli, name)), name
    other_bindings = (
        "Any argparse json math os re signal sys traceback uuid annotations "
        "_LOG_PREFIX_RE _BENCHMARK_DETAIL_KEYS _NEUTRALIZED_INPUT_WARNING_TOKEN"
    ).split()
    for name in other_bindings:
        assert name in vars(cli), name
    assert cli.subprocess is subprocess
    assert (cli.EXIT_SUCCESS, cli.EXIT_PRECONDITION, cli.EXIT_EXECUTION, cli.EXIT_QUALITY_GATE) == (0, 2, 3, 4)
    assert cli.REPO_ROOT == Path(cli.__file__).resolve().parents[2]
    assert cli.DEFAULT_OUTPUT_ROOT == cli.REPO_ROOT / "outputs" / "agent_harness"
    assert cli.DEFAULT_MONITOR_DB == cli.REPO_ROOT / "data" / "duckdb" / "analysis_results.duckdb"


def test_cli_subcommand_inventory() -> None:
    parser = cli.build_parser()
    commands = next(action.choices for action in parser._actions if action.dest == "command")
    assert list(commands) == [
        "outputs-gc", "market-db", "build-bars", "audit-bars", "import-bars", "build-roll-schedule",
        "write-factor-values", "read-factor-values", "verify-factor-values",
        "export-strategy", "verify-target-alignment", "alignment-run", "compare-factor-revisions",
        "single-factor-analysis", "time-series-analysis", "verify-factor-causality", "read-bar-evaluations",
        "symbolic-factor-mining", "quanta-alpha-realize", "factor-synthesis", "parent-factor-screen",
        "monitor-refresh", "gate-evaluate", "trial-ledger-adjust",
        "remote", "remote-snapshot", "remote-job", "remote-bundle",
        "backtest", "backend-env", "backfill-bar-neutralization",
    ]


@pytest.mark.parametrize("command", ["time-series-analysis", "single-factor-analysis"])
def test_cli_rejects_retired_bar_sidecar_flag(command, capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args([command, "--evaluation-v2"])
    assert exit_info.value.code == 2
    assert "unrecognized arguments: --evaluation-v2" in capsys.readouterr().err


def test_cli_outputs_gc_rejects_removed_task_manager_flag_and_supports_cache_budget(capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["outputs-gc", "--task-manager", "task-manager"])
    assert exit_info.value.code == 2
    assert "unrecognized arguments: --task-manager" in capsys.readouterr().err
    parsed = cli.build_parser().parse_args([
        "outputs-gc", "--scope", "cache", "--cache-purpose", "execution-inputs", "--cache-max-bytes", "1024",
    ])
    assert parsed.cache_purpose == "execution-inputs" and parsed.cache_max_bytes == 1024


def test_cli_monitor_defaults_and_result_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "monitor.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE factor_analysis_results (factor_name VARCHAR)")
        conn.execute("INSERT INTO factor_analysis_results VALUES ('alpha_demo')")
    output_root = tmp_path / "reports"
    monkeypatch.delenv("ALPHAKILN_OUTPUTS_DIR", raising=False)
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    monkeypatch.setattr(runner, "DEFAULT_MONITOR_DB", db)
    monkeypatch.setattr(runner, "DEFAULT_OUTPUT_ROOT", output_root)
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)

    assert cli.build_parser().parse_args(["outputs-gc"]).task_root == str(tmp_path)
    assert cli.main(["monitor-refresh", "--run-id", "split"]) == cli.EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["metrics"]["database_path"] == str(db)
    assert payload["metrics"]["table_count"] == 1
    assert payload["metrics"]["factor_count"] == 1
    assert payload["summary"]["started_at"] <= payload["summary"]["finished_at"]
    output_dir = Path(payload["summary"]["output_dir"])
    assert output_dir.is_relative_to(output_root / "monitor-refresh" / "split")
    assert json.loads((output_dir / "summary.json").read_text(encoding="utf-8")) == payload


def test_cli_single_factor_uses_patched_subprocess_and_bound_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    demo_py = tmp_path / "demo.py"
    demo_py.write_text("# demo\n", encoding="utf-8")
    cfg, output_root, seen_commands = tmp_path / "config.json", tmp_path / "reports", []
    cfg.write_text(json.dumps({"use_dynamic_pools": False, "factor_file": str(demo_py)}), encoding="utf-8")

    class FakePopen:
        returncode, pid = 0, 12345

        def __init__(self, command, **_kwargs) -> None:
            seen_commands.append(list(command))
            result_path = Path(command[command.index("--result-out") + 1])
            with execution_result(
                result_path, command="single-factor-analysis",
                run_id=command[command.index("--run-id") + 1],
                execution_id=command[command.index("--execution-id") + 1], config_path=cfg,
            ) as result:
                result["execution"].update(expected=1, completed=1)
                result["metrics"]["analysis_items"] = [{
                    "factor_name": "DemoFactor", "factor_source": str(demo_py.resolve()),
                    "pool": None, "mode": "evaluation", "status": "succeeded", "finite_stat_count": 2,
                    "stat_summary": {"ic": {"1D": {"sample_count": 2, "mean": 0.1}}},
                }]

        def communicate(self, timeout=None): return "", ""

    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner.subprocess, "Popen", FakePopen)
    assert cli.main(["single-factor-analysis", "--config", cfg.name, "--output-root", str(output_root), "--run-id", "split"]) == cli.EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert seen_commands[0][1] == str(tmp_path / "run_analysis_main.py")
    assert payload["metrics"]["analysis_items"][0]["factor_name"] == "DemoFactor"
    assert payload["metrics"]["execution"] == {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}
    result_path = Path(seen_commands[0][seen_commands[0].index("--result-out") + 1])
    assert json.loads(result_path.read_text(encoding="utf-8"))["config_sha256"] == cli.config_sha256(cfg)


@pytest.mark.parametrize("replace_binding", [False, True], ids=["patch-run", "replace-module"])
def test_cli_bar_worker_uses_patched_subprocess_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_binding: bool,
) -> None:
    attempt = tmp_path / "forced-attempt"
    calls = []

    def run_worker(command, *, cwd, **kwargs) -> subprocess.CompletedProcess:
        assert command[2:4] == ["tools.agent_harness.time_series_analysis", str(attempt / "config" / "resolved.json")]
        assert cwd == tmp_path
        calls.append(command)
        payload = {"ok": True, "metrics": {"worker": "patched"}, "artifacts": []}
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner, "_output_dir", lambda *args: attempt)
    monkeypatch.setenv("ALPHAKILN_ROOT", str(tmp_path))

    original_run = subprocess.run

    def run_with_worker_probe(command, *args, **kwargs) -> subprocess.CompletedProcess:
        if not isinstance(command, (list, tuple)) or tuple(command[1:3]) != (
            "-m", "tools.agent_harness.time_series_analysis",
        ):
            return original_run(command, *args, **kwargs)
        if replace_binding:
            raise AssertionError("Bar worker bypassed the time_series subprocess binding")
        return run_worker(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_with_worker_probe)
    if replace_binding:
        monkeypatch.setattr(time_series, "subprocess", SimpleNamespace(run=run_worker))
    args = cli.build_parser().parse_args(["time-series-analysis"])

    result = cli._handle_time_series_analysis(args)
    assert len(calls) == 1
    assert result.output_dir == attempt
    assert not result.ok
    assert result.reason == "time_series_execution_failed"
    assert result.metrics["error"] == "invalid Bar evaluation schema or mode"
    assert json.loads((attempt / "summary.json").read_text()) == result.to_dict()


def test_cli_runner_uses_replaced_subprocess_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class ProbeError(Exception):
        pass

    pipe = object()
    recorded: list[tuple[tuple, dict]] = []
    stdlib_called = False

    def fake_popen(*args, **kwargs):
        recorded.append((args, kwargs))
        raise ProbeError("façade Popen called")

    def stdlib_popen(*_args, **_kwargs):
        nonlocal stdlib_called
        stdlib_called = True
        raise AssertionError("unexpected call to stdlib subprocess.Popen")

    monkeypatch.setattr(subprocess, "Popen", stdlib_popen)
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(Popen=fake_popen, PIPE=pipe))
    command = [sys.executable, "-c", "print('child-ran')"]

    with pytest.raises(ProbeError, match="Popen called"):
        cli._run_subprocess_body(
            action="split-probe",
            output_dir=tmp_path / "attempt",
            run_id="split",
            command=command,
            timeout_sec=10,
            started_at=cli._utc_now(),
            artifacts=[],
            json_out="",
        )
    assert not stdlib_called
    assert len(recorded) == 1
    assert recorded[0][0] == (command,)
    assert recorded[0][1] == {
        "cwd": str(cli.REPO_ROOT), "env": None, "pass_fds": (),
        "stdout": pipe, "stderr": pipe, "text": True, "start_new_session": True,
    }


def test_cli_runner_uses_patched_cwd_and_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = object()

    class CwdEchoPopen:
        def __init__(self, command, *, cwd, **_kwargs) -> None:
            self.cwd = cwd
            self.returncode = 0
            self.pid = 12346

        def communicate(self, timeout=None):
            return f"{self.cwd}\n", ""

    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(
        Popen=CwdEchoPopen, PIPE=pipe,
        CompletedProcess=subprocess.CompletedProcess, TimeoutExpired=subprocess.TimeoutExpired,
    ))
    json_out = tmp_path / "final.json"
    attempt_dir = tmp_path / "attempt"

    result = cli._run_subprocess_body(
        action="split-probe",
        output_dir=attempt_dir,
        run_id="split",
        command=["probe-cwd"],
        timeout_sec=10,
        started_at=cli._utc_now(),
        artifacts=[],
        json_out=str(json_out),
    )
    assert result.exit_code == cli.EXIT_SUCCESS
    assert result.stdout_tail.strip() == str(tmp_path)
    assert json.loads((attempt_dir / "summary.json").read_text(encoding="utf-8")) == result.to_dict()
    assert json.loads(json_out.read_text(encoding="utf-8")) == result.to_dict()


def test_cli_fake_result_and_handler_dispatch_are_late_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    command = ["single-factor-analysis", "--output-root", str(tmp_path), "--run-id", "fake-run"]
    assert cli.main([*command, "--fake-result", "success"]) == cli.EXIT_SUCCESS
    fake_payload = json.loads(capsys.readouterr().out)
    assert fake_payload["command"]["mode"] == "fake"
    assert fake_payload["metrics"] == {"fake_result": "success"}
    assert Path(fake_payload["summary"]["summary_path"]).is_file()

    dispatched: list[tuple[str, str]] = []

    def custom_handler(args) -> cli.HarnessResult:
        dispatched.append((args.command, args.output_root))
        return cli._success_result(
            action="single-factor-analysis", output_dir=tmp_path / "out", run_id=args.run_id,
            started_at=cli._utc_now(), command=command, mode="patched",
            metrics={"handler": "late_bound"}, artifacts=[],
        )

    monkeypatch.setattr(cli, "_handle_single_factor_analysis", custom_handler)
    assert cli.main(command) == cli.EXIT_SUCCESS
    assert dispatched == [("single-factor-analysis", str(tmp_path))]
    assert json.loads(capsys.readouterr().out)["metrics"] == {"handler": "late_bound"}


def test_cli_split_modules_can_run_without_loading_facade(tmp_path: Path) -> None:
    script = """
import sys
from tools.agent_harness import metrics_parsers, parser, runner
from tools.agent_harness.handlers import analysis

args = parser.build_parser().parse_args(["single-factor-analysis", "--fake-result", "success",
                                        "--output-root", sys.argv[1]])
assert analysis._handle_single_factor_analysis(args).ok
assert runner._resolve_repo_relative_path("relative") == runner.REPO_ROOT / "relative"
assert isinstance(metrics_parsers._assemble_factor_synthesis_metrics({}, [], [], [], [], []), dict)
assert "tools.agent_harness.cli" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=cli.REPO_ROOT, check=True)


@pytest.mark.parametrize(
    ("case", "expected_rc"),
    [
        ("help_head", 0),
        ("help_immediate_close", 0),
        ("large_json_head", 0),
        ("alignment_failed_immediate_close", 4),
        ("large_json_failure_head", 4),
    ],
)
def test_cli_broken_pipe_exits_cleanly_without_stderr_noise(
    tmp_path: Path, case: str, expected_rc: int,
) -> None:
    """Spec-First C4: early pipe closure produces zero stderr noise and preserves exit code."""
    if case in ("large_json_head", "large_json_failure_head"):
        exit_code = 4 if case == "large_json_failure_head" else 0
        factory = (
            f"cli._failure_result(action='monitor-refresh', mode='local', "
            f"output_dir=__import__('pathlib').Path(args.output_root or '.'), run_id='', "
            f"command=['monitor-refresh'], started_at=cli._utc_now(), reason='alignment_threshold_failed', "
            f"exit_code={exit_code}, metrics={{'blob': 'x' * 131072}}, artifacts=[])"
            if exit_code
            else "cli._success_result(action='monitor-refresh', mode='local', "
                 "output_dir=__import__('pathlib').Path(args.output_root or '.'), run_id='', "
                 "command=['monitor-refresh'], started_at=cli._utc_now(), metrics={'blob': 'x' * 131072}, artifacts=[])"
        )
        script = (
            "from tools.agent_harness import cli\n"
            f"cli._handle_monitor_refresh = lambda args: {factory}\n"
            "raise SystemExit(cli.main(['monitor-refresh', '--output-root', __import__('sys').argv[1]]))\n"
        )
        cmd = [sys.executable, "-c", script, str(tmp_path)]
    elif case == "alignment_failed_immediate_close":
        cmd = [
            sys.executable, "-m", "tools.agent_harness.cli",
            "monitor-refresh", "--fake-result", "alignment_failed", "--output-root", str(tmp_path),
        ]
    else:
        cmd = [sys.executable, "-m", "tools.agent_harness.cli", "--help"]

    proc = subprocess.Popen(cmd, cwd=cli.REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stderr is not None
    if case in ("help_head", "large_json_head", "large_json_failure_head"):
        for _ in range(5):
            proc.stdout.readline()
    proc.stdout.close()
    returncode = proc.wait(timeout=15)
    stderr = proc.stderr.read()
    proc.stderr.close()
    assert returncode == expected_rc, stderr
    assert stderr == "", stderr


def test_cli_help_and_market_db_errors_omit_internal_scheme_b_jargon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First C5: remove internal 'Scheme B' wording without changing flags."""
    parser = cli.build_parser()
    assert "scheme b" not in parser.format_help().lower()
    subcommands = next(action.choices for action in parser._actions if action.dest == "command")
    for name in ("write-factor-values", "read-factor-values", "verify-factor-values",
                 "factor-synthesis", "time-series-analysis"):
        help_text = subcommands[name].format_help()
        assert "scheme b" not in help_text.lower(), name
    for name in ("write-factor-values", "read-factor-values", "verify-factor-values", "factor-synthesis"):
        assert "--factor-values-store" in subcommands[name].format_help()

    ts_args = parser.parse_args(["time-series-analysis", "--market-db", "dummy", "--factor", "x.py",
                                 "--output-root", str(tmp_path / "ts")])
    ts_res = cli._handle_time_series_analysis(ts_args)
    assert ts_res.exit_code == 2
    assert "committed market factors" in ts_res.error["message"]
    assert "scheme b" not in ts_res.error["message"].lower()

    db = tmp_path / "market.duckdb"
    db.write_bytes(b"")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"dummy": str(db)}}))
    cfg = tmp_path / "synth.json"
    cfg.write_text("{}", encoding="utf-8")
    synth_args = parser.parse_args(["factor-synthesis", "--market-db", "dummy", "--config", str(cfg),
                                    "--output-root", str(tmp_path / "synth")])
    synth_res = cli._handle_factor_synthesis(synth_args)
    assert synth_res.exit_code == 2
    assert "factor values store" in synth_res.error["message"]
    assert "scheme b" not in synth_res.error["message"].lower()


def test_cli_alignment_run_accepts_optional_requirements_and_forwards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.alignment import alignment_cycle
    from tools.agent_harness import alignment

    parser = cli.build_parser()
    default_args = parser.parse_args(["alignment-run", "--factor", "f.py", "--factor-class", "F", "--output-dir", str(tmp_path / "out1")])
    assert default_args.requirements is None
    req_file = tmp_path / "req.yaml"
    req_file.write_text('version: "1.0"\nfactors: {}\n', encoding="utf-8")
    explicit_args = parser.parse_args([
        "alignment-run", "--factor", "f.py", "--factor-class", "F",
        "--requirements", str(req_file), "--output-dir", str(tmp_path / "out2"),
    ])
    assert explicit_args.requirements == str(req_file)

    captured: list[Path | None] = []
    monkeypatch.setattr(
        alignment_cycle,
        "run_cycle",
        lambda **kwargs: (captured.append(kwargs.get("requirements")), {"status": "PASS"})[1],
    )
    assert alignment.run(default_args, cli.REPO_ROOT)["status"] == "PASS"
    assert alignment.run(explicit_args, cli.REPO_ROOT)["status"] == "PASS"
    assert captured == [None, req_file]


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--instruments", "CU2602.SHFE"],
        ["--bucket-strategy", "segment_anchored"],
        ["--instruments", "CU2602.SHFE", "--bucket-strategy", "session"],
    ],
)
def test_nere3289_build_roll_schedule_parser_rejects_unused_flags_and_keeps_siblings(
    capsys: pytest.CaptureFixture[str], bad_args: list[str],
) -> None:
    """NERE-3289 C3 (#12): build-roll-schedule drops --instruments/--bucket-strategy; siblings intact."""
    parser = cli.build_parser()
    base = [
        "build-roll-schedule", "--db", "input.duckdb",
        "--product-roots", "CU", "--start", "2026-01-06", "--end", "2026-01-08",
    ]
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([*base, *bad_args])
    assert exc_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err

    subcommands = next(action.choices for action in parser._actions if action.dest == "command")
    roll_help = subcommands["build-roll-schedule"].format_help()
    assert "--instruments" not in roll_help
    assert "--bucket-strategy" not in roll_help
    for sibling in ("build-bars", "audit-bars", "import-bars"):
        assert "--bucket-strategy" in subcommands[sibling].format_help()
    for sibling in ("build-bars", "audit-bars"):
        assert "--instruments" in subcommands[sibling].format_help()


@pytest.mark.parametrize(
    ("overrides", "expected_flag"),
    [
        ({"instruments": "CU2602.SHFE"}, "--instruments"),
        ({"bucket_strategy": "segment_anchored"}, "--bucket-strategy"),
        ({"instruments": "CU2602.SHFE", "bucket_strategy": "session"}, "--instruments"),
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_nere3289_build_roll_schedule_handler_defensively_rejects_unused_args(
    tmp_path: Path, overrides: dict[str, str], expected_flag: str, dry_run: bool,
) -> None:
    """NERE-3289 C3 (#12): programmatic _handle_bar_storage rejects non-empty instruments/bucket_strategy."""
    import argparse

    from tools.agent_harness.handlers import storage

    db = tmp_path / "input.duckdb"
    db.write_bytes(b"")
    ns_fields = dict(
        command="build-roll-schedule",
        db=str(db),
        product_roots="CU",
        start="2026-01-06",
        end="2026-01-08",
        rule="max_oi",
        confirm_days=1,
        forward_only=True,
        output_root=str(tmp_path / "out"),
        run_id="roll-guard",
        json_out="",
        dry_run=dry_run,
        **overrides,
    )
    res = storage._handle_bar_storage(argparse.Namespace(**ns_fields))
    assert res.ok is False
    assert res.exit_code == cli.EXIT_PRECONDITION
    assert expected_flag in res.metrics["message"]
