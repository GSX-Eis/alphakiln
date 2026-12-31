import asyncio
import builtins
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from examples.generate_data import make_prices
from examples.synthetic_bars import write_demo_bars
from test_public_entry_harness_e2e import _prepare_external_workspace
from tools import mcp_server


ROOT = Path(__file__).resolve().parents[1]
DEMO_OPTIONS = {"output_dir": None, "overwrite": False, "dry_run": False, "compact": False}
REQUIRED = inspect.Parameter.empty
REMOTE_OPTIONS = {"executor": "local", "remote_dir": None, "wait_sec": 0}
READ_ONLY_TOOLS = {"read_bar_evaluations", "get_remote_job_status", "verify_factor_causality", "evaluate_gate"}
SCHEMAS = {
    "run_daily_demo": DEMO_OPTIONS,
    "run_bar_demo": DEMO_OPTIONS,
    "run_import_demo": DEMO_OPTIONS,
    "run_mining_demo": DEMO_OPTIONS,
    "run_backtest_demo": DEMO_OPTIONS,
    "run_single_factor_analysis": {"config_path": REQUIRED, **DEMO_OPTIONS, **REMOTE_OPTIONS},
    "run_time_series_analysis": {
        "config_path": REQUIRED, "output_root": None, "results_db": None,
        "diagnostics_report": True, "overwrite": False, "dry_run": False, **REMOTE_OPTIONS,
    },
    "read_bar_evaluations": {"results_db": REQUIRED, "factor_name": None, "limit": 20},
    "run_factor_synthesis_demo": {"method": "weighted_sum", **DEMO_OPTIONS},
    "get_remote_job_status": {"job_id": REQUIRED, "remote_dir": None},
    "collect_remote_job": {"job_id": REQUIRED, "remote_dir": None},
    "cancel_remote_job": {"job_id": REQUIRED, "remote_dir": None},
    "run_factor_synthesis": {
        "config_path": REQUIRED, "output_root": None, "slot_config": None, "slot_id": None,
        "factor_values_store": None, "frequency": None, "market_db": None,
        "return_series_output_dir": None, "run_id": None, "executor": "local", "remote_dir": None,
        "wait": False, "confirm_backend": None, "confirm_trial": None, "timeout_sec": None,
        "dry_run": False,
    },
    "export_strategy": {
        "bundle_dir": REQUIRED, "target": REQUIRED, "output_dir": REQUIRED,
        "market_db": None, "slot": None, "factor_files": None, "requirements": None,
        "target_positions": None, "current_positions": None, "dry_run": False,
    },
    "manage_market_db": {"action": REQUIRED, "db_path": None, "profile": None, "market_db": None, "output_root": None, "run_id": None, "dry_run": False},
    "verify_factor_causality": {
        "config_path": None, "factor_file": None, "factor_class": None, "slot": None,
        "slot_id": None, "slot_db": None, "market_db": None, "start_date": None, "end_date": None,
        "frequency": None, "analysis_mode": None, "view": None, "instruments": None,
        "period_pools_json": None,
        "slot_execution_mode": None, "n_truncations": None, "n_pit_samples": None, "seed": None,
        "on_failure": "reject", "output_root": None, "run_id": None, "timeout_sec": None,
        "dry_run": False, "no_cache": False, "causal_gate_window_years": None,
    },
    "evaluate_gate": {"request_path": None, "input_path": None, "output_root": None, "run_id": None, "dry_run": False},
}


@pytest.fixture(scope="module")
def gate_worker(tmp_path_factory):
    out = tmp_path_factory.mktemp("gate_worker")
    default = mcp_server.verify_factor_causality(dry_run=True, output_root=str(out))
    assert default["ok"] and "causal_gate_window_years" not in default["metrics"]
    return mcp_server.verify_factor_causality


@pytest.mark.parametrize("raw,expected", [("3", 3.0), (3.5, 3.5), ("full", "full")])
def test_mcp_gate_window_dry_run(tmp_path, gate_worker, raw, expected):
    cfg = tmp_path / "gate.json"
    key = "causal_gate_window_years"
    cfg.write_text(json.dumps({"time_series_analysis": {key: raw}}))
    options = dict(config_path=str(cfg), dry_run=True, output_root=str(tmp_path / "out"))
    planned = gate_worker(**options)
    assert planned["ok"] and planned["metrics"][key] == expected
    override = gate_worker(**options, causal_gate_window_years=0.5)
    assert override["ok"] and override["metrics"][key] == 0.5


def test_mcp_gate_window_nested_override(tmp_path, gate_worker):
    key = "causal_gate_window_years"
    cfg = tmp_path / "gate.json"
    cfg.write_text(json.dumps({
        key: 3, "time_series_analysis": {"analysis_mode": "time_series", key: "full"},
    }))
    planned = gate_worker(config_path=str(cfg), dry_run=True, output_root=str(tmp_path / "out"))
    assert planned["exit_code"] == 0 and planned["metrics"][key] == "full"


def test_tool_registration_and_signatures():
    server = Mock()
    mcp_server._register_tools(server, dict)
    registrations = {call.args[0].__name__: call for call in server.add_tool.call_args_list}
    assert set(registrations) == set(SCHEMAS)
    assert server.add_tool.call_count == len(SCHEMAS)
    for name, expected in SCHEMAS.items():
        call = registrations[name]
        params = inspect.signature(call.args[0]).parameters
        assert list(params) == list(expected)
        assert {key: param.default for key, param in params.items()} == expected
        assert all(param.annotation is not inspect.Parameter.empty for param in params.values())
        annotations = call.kwargs["annotations"]
        assert annotations["readOnlyHint"] is (name in READ_ONLY_TOOLS)
        assert annotations["destructiveHint"] is False
        assert annotations["openWorldHint"] is False


def _wrap_handler_with_fake_mcp(monkeypatch: pytest.MonkeyPatch, fake_handler: object):
    from types import ModuleType, SimpleNamespace

    fake_mcp, fake_types = ModuleType("mcp"), ModuleType("mcp.types")

    class _CallToolRequest:
        pass

    class _CallToolResult:
        def __init__(self, *, content: list[object], structuredContent: dict[str, object], isError: bool = False) -> None:
            self.content, self.structuredContent, self.isError = content, structuredContent, isError

        def model_copy(self, *, update: dict[str, object]) -> "_CallToolResult":
            return _CallToolResult(content=self.content, structuredContent=self.structuredContent, isError=bool(update.get("isError", self.isError)))

    class _ServerResult:
        def __init__(self, root: object) -> None:
            self.root = root

    fake_types.CallToolRequest, fake_types.CallToolResult, fake_types.ServerResult = _CallToolRequest, _CallToolResult, _ServerResult
    fake_mcp.types = fake_types
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(sys.modules, "mcp.types", fake_types)
    server = SimpleNamespace(add_tool=lambda *_a, **_kw: None, _mcp_server=SimpleNamespace(request_handlers={_CallToolRequest: fake_handler}))
    mcp_server._register_tools(server, dict)
    return server._mcp_server.request_handlers[_CallToolRequest], _CallToolResult, _ServerResult


def test_call_tool_error_handler_sets_protocol_is_error_and_preserves_payload(monkeypatch):
    async def fake_handler(req: dict[str, object]):
        payload = req["payload"]
        assert isinstance(payload, dict)
        return server_result_cls(call_result_cls(content=[json.dumps(payload)], structuredContent=payload, isError=False))

    wrapped_handler, call_result_cls, server_result_cls = _wrap_handler_with_fake_mcp(monkeypatch, fake_handler)

    ok_res = asyncio.run(wrapped_handler({"payload": {"ok": True, "exit_code": 0}})).root
    assert ok_res.isError is False
    assert ok_res.structuredContent == {"ok": True, "exit_code": 0}

    err_payload = {
        "ok": False,
        "exit_code": 4,
        "error": {
            "code": "causal_fast_path_gate_failed",
            "message": "rejected",
            "fix": "remove lookahead",
            "retryable": False,
        },
    }
    err_res = asyncio.run(wrapped_handler({"payload": err_payload})).root
    assert err_res.isError is True
    assert err_res.structuredContent == err_payload
    assert json.loads(err_res.content[0]) == err_payload


def test_missing_sdk_produces_install_hint(monkeypatch, capsys):
    original = builtins.__import__

    def import_without_mcp(name, *args, **kwargs):
        if name.split(".")[0] == "mcp":
            raise ModuleNotFoundError("mcp unavailable", name="mcp")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_mcp)
    assert mcp_server.main() == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "python3 -m pip install '.[mcp]'" in output.err
    assert "python3 -m pip install 'alphakiln[mcp]'" in output.err
    assert "Traceback" not in output.err


def test_cli_tool_dry_run_and_invalid_limit_are_structured(tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    result = mcp_server.run_daily_demo(output_dir="out", dry_run=True, compact=True)
    assert result["dry_run"] and result["ok"] and result["exit_code"] == 0
    assert result["plan"]["output_dir"] == str(tmp_path / "out")
    assert not list(tmp_path.iterdir())
    spec = write_demo_bars(Path("bars.csv"))
    spec["diagnostics_report"] = True
    Path("bars.json").write_text(json.dumps(spec))
    bar = mcp_server.run_time_series_analysis("bars.json", "harness", "result.duckdb",
                                             diagnostics_report=False, dry_run=True)
    assert bar["ok"] and bar["plan"]["diagnostics_report"] is False
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bars.csv", "bars.json"]

    failure = mcp_server.read_bar_evaluations("missing.duckdb", limit=0)
    assert failure["ok"] is False and failure["exit_code"] == 2
    assert failure["error"]["fix"]
    assert capfd.readouterr().out == ""


@pytest.mark.parametrize("tool_name,expected_key", [
    ("run_import_demo", "db_id"),
    ("run_mining_demo", "backend"),
    ("run_backtest_demo", "engine"),
])
def test_new_demo_mcp_tools_dry_run_and_contract(
    tool_name: str, expected_key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    if tool_name == "run_backtest_demo" and importlib.util.find_spec("vectorbt") is None:
        pytest.skip("run_backtest_demo requires [backtest]")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    tool = getattr(mcp_server, tool_name)
    out_dir = str(tmp_path / tool_name)
    dry = tool(output_dir=out_dir, dry_run=True, compact=True)
    assert dry["ok"] is True and dry["dry_run"] is True and dry["exit_code"] == 0
    assert dry["plan"]["output_dir"] == out_dir
    assert expected_key in dry["plan"]
    assert not list(tmp_path.iterdir())
    assert capfd.readouterr().out == ""


def test_mcp_run_import_demo_forwards_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, tuple[str, ...], dict[str, object]]] = []

    def fake_run(command: str, *flags: str, **options: object) -> dict[str, object]:
        captured.append((command, flags, options))
        return {"ok": True, "exit_code": 0, "command": command}

    monkeypatch.setattr(mcp_server, "_run", fake_run)
    target = str(tmp_path / "demo_out")
    for tool_fn, cmd in (
        (mcp_server.run_import_demo, "import-demo"),
        (mcp_server.run_mining_demo, "mining-demo"),
        (mcp_server.run_backtest_demo, "backtest-demo"),
    ):
        res = tool_fn(output_dir=target, overwrite=True, dry_run=False, compact=True)
        assert res["ok"] is True and res["command"] == cmd
    assert [c[0] for c in captured] == ["import-demo", "mining-demo", "backtest-demo"]
    assert all(
        c[2] == {"output_dir": target, "overwrite": True, "dry_run": False, "compact": True}
        for c in captured
    )


def test_pyproject_config_package_data_includes_all_json() -> None:
    import tomllib

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_config = pyproject["tool"]["setuptools"]["package-data"]["config"]
    assert "*.json" in package_config
    assert "**/*.yaml" in package_config


# Spawns a cold Python subprocess running full mining-demo + causal gate (~2.54s call).
@pytest.mark.slow
def test_mcp_run_mining_demo_executes_from_external_cwd_with_config_package_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    assert not tmp_path.resolve().is_relative_to(ROOT)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    out_dir = tmp_path / "mining_mcp_out"
    result = mcp_server.run_mining_demo(output_dir=str(out_dir))
    assert result["ok"] is True, result
    assert result["exit_code"] == 0
    assert result["backend"] == "random_v0"
    assert result["causal_gate"]["status"] == "passed"
    assert Path(result["compiled_factor_path"]).is_file()
    assert (out_dir / "summary.json").is_file()
    assert capfd.readouterr().out == ""


def test_tool_call_contains_python_and_native_stdout(tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    make_prices(sessions=80).to_csv("prices.csv", index=False)
    Path("noisy.py").write_text(
        "import ctypes\nimport os\nfrom examples.momentum import DemoMomentum\n"
        "print('python stdout log')\nos.write(1, b'native stdout log\\n')\n"
        "ctypes.CDLL(None).puts(b'buffered native log')\n"
        "class NoisyMomentum(DemoMomentum):\n    pass\n"
    )
    Path("config.json").write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": "noisy.py", "factor_class": "NoisyMomentum",
        "calendar_file": str(ROOT / "config/demo_calendar.json"), "periods": [1, 5],
    }))
    result = mcp_server.run_single_factor_analysis("config.json", output_dir="out")
    assert result["ok"] and result["factor"] == "NoisyMomentum"
    output = capfd.readouterr()
    assert output.out == ""
    assert "buffered native log" in output.err
    assert "python stdout log" in output.err and "native stdout log" in output.err


def test_mcp_external_lookahead_rejection_remedies_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not tmp_path.resolve().is_relative_to(ROOT)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    make_prices(sessions=80).to_csv("prices.csv", index=False)
    Path("lookahead.py").write_text(
        "from examples.momentum import DemoMomentum\n"
        "class LookaheadMomentum(DemoMomentum):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data):\n"
        '        prices = data.pivot(index="date", columns="code", values="close").sort_index()\n'
        "        return prices.shift(-2) / prices.shift(-1) - 1\n",
        encoding="utf-8",
    )
    Path("daily.json").write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": "lookahead.py", "factor_class": "LookaheadMomentum",
        "calendar_file": str(ROOT / "config/demo_calendar.json"), "periods": [1, 5],
    }), encoding="utf-8")

    result = mcp_server.run_single_factor_analysis("daily.json", output_dir="rejected")
    assert result["ok"] is False
    assert result["exit_code"] == 4
    assert result["error"]["code"] == "causal_fast_path_gate_failed"
    gate = result["causal_gate"]
    assert gate == result["error"]["details"]["causal_gate"]
    assert gate["status"] == "failed_rejected"
    assert gate["failure_reason"]
    assert gate["violating_dates"]
    fix = result["error"]["fix"].lower()
    assert "lookahead" in fix
    assert "disable" not in fix
    assert "causal_vectorized" not in fix
    assert not Path("rejected").exists()


def test_mcp_external_time_series_repeats_and_reads_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller = _prepare_external_workspace(tmp_path)
    monkeypatch.chdir(caller)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    config.update(slot="slot.json", factor_file="my_probe_factor.py")
    Path("config.json").write_text(json.dumps(config), encoding="utf-8")
    database = "results/evaluation.duckdb"

    first = mcp_server.run_time_series_analysis("config.json", output_root="first", results_db=database)
    second = mcp_server.run_time_series_analysis("config.json", output_root="second", results_db=database)
    assert first["ok"] is True, first
    assert second["ok"] is True, second
    assert first["metrics"]["causal_gate"]["status"] == "passed"
    inserted = first["metrics"]["results_db"]
    repeated = second["metrics"]["results_db"]
    assert inserted["status"] == "inserted"
    assert repeated["status"] == "noop"
    assert repeated["identity_hash"] == inserted["identity_hash"]

    read = mcp_server.read_bar_evaluations(database, factor_name="ProbeRollingFactor")
    assert read["ok"] is True, read
    assert read["metrics"]["run_count"] == 1
    assert read["metrics"]["runs"][0]["identity_hash"] == inserted["identity_hash"]


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="wire test requires [mcp]")
def test_fastmcp_stdio_protocol_and_structured_output(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def check():
        mcp_env = {k: v for k, v in os.environ.items() if k not in {"ALPHAKILN_REMOTE_DIR", "QUANT_REMOTE_DIR"}}
        mcp_env["PYTHONPATH"] = str(ROOT)
        server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "tools.mcp_server"],
                                       cwd=str(tmp_path), env=mcp_env)
        async with stdio_client(server) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = {tool.name: tool for tool in (await session.list_tools()).tools}
                assert set(tools) == set(SCHEMAS)
                for name, expected in SCHEMAS.items():
                    schema = tools[name].inputSchema
                    assert set(schema["properties"]) == set(expected)
                    assert set(schema.get("required", [])) == {k for k, v in expected.items() if v is REQUIRED}
                    assert tools[name].annotations is not None
                    assert tools[name].annotations.destructiveHint is False
                    assert tools[name].annotations.openWorldHint is False
                    assert tools[name].annotations.readOnlyHint is (name in READ_ONLY_TOOLS)
                result = await session.call_tool("run_bar_demo", {"dry_run": True})
                assert result.isError is False
                assert result.structuredContent["plan"]["data"] == "synthetic"
                optional_demo_deps: dict[str, tuple[str, ...]] = {
                    "run_daily_demo": (),
                    "run_import_demo": (),
                    "run_mining_demo": (),
                    "run_backtest_demo": ("vectorbt",),
                    "run_factor_synthesis_demo": ("sklearn", "dcor", "joblib", "threadpoolctl"),
                }
                for demo_tool, required_deps in optional_demo_deps.items():
                    demo_res = await session.call_tool(demo_tool, {"dry_run": True})
                    demo_data = demo_res.structuredContent
                    assert json.loads(demo_res.content[0].text) == demo_data
                    if all(importlib.util.find_spec(dep) is not None for dep in required_deps):
                        assert demo_res.isError is False and demo_data["ok"] is True and demo_data["dry_run"] is True
                    else:
                        assert demo_res.isError is True and demo_data["ok"] is False and demo_data["exit_code"] == 1
                        assert demo_data["error"]["code"] == "missing_optional_dependency"
                assert not list(tmp_path.iterdir())
                failure = await session.call_tool(
                    "read_bar_evaluations", {"results_db": "missing.duckdb", "limit": 0},
                )
                assert failure.isError is True
                assert failure.structuredContent["ok"] is False
                assert failure.structuredContent["exit_code"] == 2
                assert failure.structuredContent["error"]["code"]
                assert failure.structuredContent["error"]["message"]
                assert failure.structuredContent["error"]["fix"]
                assert failure.structuredContent["error"]["retryable"] is False
                assert json.loads(failure.content[0].text) == failure.structuredContent

                # CE-2B-2 over live MCP stdio: valid config with missing remote_dir and unknown job_id propagate isError=True.
                make_prices(sessions=60, assets=4).to_csv(tmp_path / "prices.csv", index=False)
                valid_daily_config = tmp_path / "daily.json"
                valid_daily_config.write_text(json.dumps({
                    "input_csv": "prices.csv", "factor_file": str(ROOT / "examples/momentum.py"),
                    "factor_class": "DemoMomentum", "calendar_file": str(ROOT / "config/demo_calendar.json"), "periods": [1, 5],
                }), encoding="utf-8")
                no_rdir = await session.call_tool("run_single_factor_analysis", {"config_path": str(valid_daily_config), "executor": "colab"})
                data = no_rdir.structuredContent
                assert no_rdir.isError is True and data["ok"] is False and data["exit_code"] == 2
                assert "ALPHAKILN_REMOTE_DIR" in data["error"]["fix"]
                assert data["next_actions"]
                assert json.loads(no_rdir.content[0].text) == data
                bad_col = await session.call_tool("collect_remote_job", {"job_id": "nonexistent-job", "remote_dir": str(tmp_path / "r")})
                assert bad_col.isError is True and bad_col.structuredContent["error"]["code"] == "remote_job_not_found"
                assert bad_col.structuredContent["next_actions"] and json.loads(bad_col.content[0].text) == bad_col.structuredContent
                for tname, targs, ecode in (
                    ("run_factor_synthesis", {"config_path": str(tmp_path / "missing_syn.json")}, "missing_config"),
                    ("export_strategy", {"bundle_dir": str(tmp_path / "b"), "target": "bad_target", "output_dir": str(tmp_path / "o")}, "invalid_arguments"),
                    ("manage_market_db", {"action": "invalid_action"}, "invalid_arguments"),
                    ("verify_factor_causality", {}, "causal_gate_precondition_failed"),
                    ("evaluate_gate", {"request_path": str(tmp_path / "missing_gate.json")}, "GATE_REQUEST_NOT_FOUND"),
                ):
                    bad = await session.call_tool(tname, targs)
                    assert bad.isError is True and bad.structuredContent["ok"] is False
                    assert bad.structuredContent["error"]["code"] == ecode and bad.structuredContent["error"]["fix"]
                    assert json.loads(bad.content[0].text) == bad.structuredContent

    asyncio.run(check())


def test_mcp_colab_async_submit_and_error_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    import io, time
    from contextlib import redirect_stdout
    from tools import demo_cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.delenv("ALPHAKILN_REMOTE_DIR", raising=False)
    monkeypatch.delenv("QUANT_REMOTE_DIR", raising=False)

    make_prices(sessions=60, assets=4).to_csv(tmp_path / "prices.csv", index=False)
    (tmp_path / "daily.json").write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(ROOT / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(ROOT / "config/demo_calendar.json"), "periods": [1, 5],
    }), encoding="utf-8")

    # CE-2B-2: missing remote_dir and unknown job_id return structured ok=False errors + next_actions.
    missing_dir = mcp_server.run_single_factor_analysis(str(tmp_path / "daily.json"), executor="colab")
    assert missing_dir["ok"] is False and missing_dir["exit_code"] == 2 and missing_dir["next_actions"]
    assert "ALPHAKILN_REMOTE_DIR" in missing_dir["error"]["fix"]

    remote_dir = tmp_path / "drive"
    for fn in (mcp_server.get_remote_job_status, mcp_server.collect_remote_job, mcp_server.cancel_remote_job):
        err = fn("nonexistent-job", remote_dir=str(remote_dir))
        assert err["ok"] is False and err["error"]["code"] == "remote_job_not_found" and err["next_actions"]

    # Zero-sleep proof + warm <1.0s non-blocking contract.
    with monkeypatch.context() as mp:
        mp.setattr(time, "sleep", lambda _: (_ for _ in ()).throw(AssertionError("unexpected sleep")))
        with redirect_stdout(io.StringIO()):
            assert demo_cli.main(["single-factor-analysis", "--config", str(tmp_path / "daily.json"),
                                  "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"]) == 0
        t0 = time.monotonic()
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert demo_cli.main(["single-factor-analysis", "--config", str(tmp_path / "daily.json"),
                                  "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"]) == 0
        assert (time.monotonic() - t0) < 1.0
        warm = json.loads(buf.getvalue())
        assert warm["ok"] is True and warm["status"] in {"submitted", "running"} and warm["next_actions"]

    submitted = mcp_server.run_single_factor_analysis(
        str(tmp_path / "daily.json"), output_dir=str(tmp_path / "sfa_out"),
        executor="colab", remote_dir=str(remote_dir),
    )
    assert submitted["ok"] is True and submitted["status"] in {"submitted", "running"} and submitted["next_actions"]
    assert mcp_server.get_remote_job_status(submitted["job_id"], remote_dir=str(remote_dir))["status"] == "submitted"
    assert mcp_server.collect_remote_job(submitted["job_id"], remote_dir=str(remote_dir))["ok"] is False
    assert mcp_server.cancel_remote_job(submitted["job_id"], remote_dir=str(remote_dir))["status"] == "cancelled"
    assert capfd.readouterr().out == ""


@pytest.mark.slow
def test_mcp_colab_worker_roundtrip_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io, time
    from contextlib import redirect_stdout
    from tools import demo_cli
    from tools.remote.worker import run_remote_job

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.delenv("ALPHAKILN_REMOTE_DIR", raising=False)
    monkeypatch.delenv("QUANT_REMOTE_DIR", raising=False)
    raw = make_prices(sessions=60, assets=4)
    codes = sorted(raw["stock_code"].unique())
    raw.replace({codes[0]: "001", codes[1]: "010"}).to_csv(tmp_path / "prices.csv", index=False)
    cal = json.loads((ROOT / "config/demo_calendar.json").read_text(encoding="utf-8"))
    cal["start_date"], cal["end_date"] = "2020-01-01", "2020-09-15"
    (tmp_path / "cal.json").write_text(json.dumps(cal), encoding="utf-8")
    (tmp_path / "daily.json").write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(ROOT / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(tmp_path / "cal.json"), "periods": [1, 5],
    }), encoding="utf-8")
    (tmp_path / "bars.json").write_text(json.dumps(write_demo_bars(tmp_path / "bars.csv")), encoding="utf-8")
    remote_dir = tmp_path / "drive"

    local_sfa = mcp_server.run_single_factor_analysis(str(tmp_path / "daily.json"), output_dir=str(tmp_path / "loc_sfa"))
    assert local_sfa["ok"] is True
    exp_buf = io.StringIO()
    with redirect_stdout(exp_buf):
        assert demo_cli.main([
            "single-factor-analysis", "--config", str(tmp_path / "daily.json"),
            "--executor", "local", "--output-dir", str(tmp_path / "exp_sfa"), "--compact",
        ]) == 0
    explicit_sfa = json.loads(exp_buf.getvalue())
    assert explicit_sfa["ok"] is True
    assert explicit_sfa["calendar_sha256"] == local_sfa["calendar_sha256"]
    assert explicit_sfa["ic_mean"] == pytest.approx(local_sfa["ic_mean"], rel=1e-12, abs=1e-12)
    exp_fcols = set((tmp_path / "exp_sfa" / "factor_values.csv").read_text(encoding="utf-8").splitlines()[0].split(","))
    assert {"001", "010"} <= exp_fcols

    if importlib.util.find_spec("mcp") is not None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def check_stdio() -> dict[str, object]:
            env = {k: v for k, v in os.environ.items() if k not in {"ALPHAKILN_REMOTE_DIR", "QUANT_REMOTE_DIR"}}
            env["PYTHONPATH"] = str(ROOT)
            server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "tools.mcp_server"], cwd=str(tmp_path), env=env)
            async with stdio_client(server) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    t0 = time.monotonic()
                    sub = await session.call_tool("run_single_factor_analysis", {
                        "config_path": str(tmp_path / "daily.json"), "output_dir": str(tmp_path / "sfa_out"),
                        "executor": "colab", "remote_dir": str(remote_dir),
                    })
                    assert (time.monotonic() - t0) < 5.0 and sub.isError is False
                    sc = sub.structuredContent
                    assert sc["ok"] is True and sc["status"] in {"submitted", "running"} and sc["job_id"] and sc["next_actions"]
                    assert json.loads(sub.content[0].text) == sc

                    t1 = time.monotonic()
                    ts_wait = await session.call_tool("run_time_series_analysis", {
                        "config_path": str(tmp_path / "bars.json"), "executor": "colab",
                        "remote_dir": str(remote_dir), "wait_sec": 1,
                    })
                    assert (time.monotonic() - t1) < 6.0 and ts_wait.isError is False
                    tw = ts_wait.structuredContent
                    assert tw["ok"] is True and tw["status"] in {"submitted", "running"} and tw["job_id"] and tw["next_actions"]
                    return sc

        submitted = asyncio.run(check_stdio())
    else:
        t0 = time.monotonic()
        submitted = mcp_server.run_single_factor_analysis(
            str(tmp_path / "daily.json"), output_dir=str(tmp_path / "sfa_out"), executor="colab", remote_dir=str(remote_dir),
        )
        assert (time.monotonic() - t0) < 5.0 and submitted["ok"] is True and submitted["status"] in {"submitted", "running"}
        assert submitted["job_id"] and submitted["next_actions"]
        t1 = time.monotonic()
        ts_wait = mcp_server.run_time_series_analysis(
            str(tmp_path / "bars.json"), executor="colab", remote_dir=str(remote_dir), wait_sec=1,
        )
        assert (time.monotonic() - t1) < 6.0 and ts_wait["ok"] is True and ts_wait["status"] in {"submitted", "running"} and ts_wait["next_actions"]
    assert run_remote_job(remote_dir / "jobs" / "pending" / submitted["job_id"], local_mode=True)["ok"] is True
    collected = mcp_server.collect_remote_job(submitted["job_id"], remote_dir=str(remote_dir))
    assert collected["ok"] is True and collected["status"] == "imported"
    assert collected["output_dir"] == str((tmp_path / "sfa_out").resolve())
    col_sum = collected["summary"]
    assert col_sum["calendar_sha256"] == local_sfa["calendar_sha256"]
    assert col_sum["ic_mean"] == pytest.approx(local_sfa["ic_mean"], rel=1e-12, abs=1e-12)
    fcols = set((tmp_path / "sfa_out" / "factor_values.csv").read_text(encoding="utf-8").splitlines()[0].split(","))
    assert {"001", "010"} <= fcols
    recollected = mcp_server.collect_remote_job(submitted["job_id"], remote_dir=str(remote_dir))
    assert recollected["ok"] is True and recollected["already_imported"] is True
    assert recollected["output_dir"] == str((tmp_path / "sfa_out").resolve())
    assert recollected["summary"] == col_sum
    other_out, rej_buf = tmp_path / "other_sfa_out", io.StringIO()
    with redirect_stdout(rej_buf):
        assert demo_cli.main([
            "remote", "collect", submitted["job_id"], "--remote-dir", str(remote_dir),
            "--output-dir", str(other_out), "--compact",
        ]) == 2
    rej_pay = json.loads(rej_buf.getvalue())
    assert rej_pay["ok"] is False and rej_pay["error"]["code"] == "remote_collect_target_mismatch"
    assert str((tmp_path / "sfa_out").resolve()) in rej_pay["error"]["message"]
    assert not other_out.exists()


def test_mcp_collect_remote_job_uses_authoritative_ledger_target_and_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from contextlib import redirect_stdout
    from tools import demo_cli
    from tools.remote.contracts import JobSpec
    from tools.remote.ledger import RemoteJobState

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    remote_dir, orig_dir, other_dir = tmp_path / "drive", tmp_path / "ledger_orig", tmp_path / "wrong_other"
    orig_dir.mkdir()
    other_dir.mkdir()
    (orig_dir / "summary.json").write_text(json.dumps({"sentinel": "ledger_orig"}), encoding="utf-8")
    (other_dir / "summary.json").write_text(json.dumps({"sentinel": "wrong_other"}), encoding="utf-8")

    backend = demo_cli._colab_backend(str(remote_dir))
    spec = JobSpec(
        job_id="mcp-imported-1", command="tools.demo_cli", argv=("single-factor-analysis",), executor="colab",
        source_hash="a" * 64, binding_hash=None, profile_hash=None,
        output_context={"command": "single-factor-analysis", "overwrite": False},
        date_window={"start": "2024-01-02", "feature_end": "2024-01-02", "label_end": "2024-01-02"},
        created_at="2024-01-02T00:00:00+00:00",
    )
    backend.ledger.register(
        "mcp-imported-1", executor="colab", command="tools.demo_cli", source_hash="a" * 64,
        metadata={
            "job_spec": spec.to_dict(), "target_dir": str(orig_dir.resolve()),
            "import_payload": {"target_dir": str(orig_dir.resolve())}, "imported_artifacts": ["summary.json"],
        },
    )
    for st in (RemoteJobState.SUBMITTED, RemoteJobState.RUNNING, RemoteJobState.COLLECTED, RemoteJobState.IMPORTED):
        backend.ledger.transition("mcp-imported-1", st)

    idem = mcp_server.collect_remote_job("mcp-imported-1", remote_dir=str(remote_dir))
    assert idem["ok"] is True and idem["already_imported"] is True
    assert idem["output_dir"] == str(orig_dir.resolve())
    assert idem["summary"] == {"sentinel": "ledger_orig"}

    rej_buf = io.StringIO()
    with redirect_stdout(rej_buf):
        assert demo_cli.main([
            "remote", "collect", "mcp-imported-1", "--remote-dir", str(remote_dir),
            "--output-dir", str(other_dir), "--compact",
        ]) == 2
    rej = json.loads(rej_buf.getvalue())
    assert rej["ok"] is False and rej["error"]["code"] == "remote_collect_target_mismatch"
    assert str(orig_dir.resolve()) in rej["error"]["message"]


def test_mcp_remote_disable_switch_blocks_all_remote_entries_without_subprocess_and_keeps_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from tools.remote import backend as remote_backend

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    remote_dir = tmp_path / "never_touched_remote"

    make_prices(sessions=60, assets=4).to_csv(tmp_path / "prices.csv", index=False)
    daily_cfg = tmp_path / "daily.json"
    daily_cfg.write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(ROOT / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(ROOT / "config/demo_calendar.json"), "periods": [1, 5],
    }), encoding="utf-8")
    bars_cfg = tmp_path / "bars.json"
    bars_cfg.write_text(json.dumps(write_demo_bars(tmp_path / "bars.csv")), encoding="utf-8")

    # IO and directory-resolution spies to prove zero touch on remote_dir.
    remote_prefix = os.path.abspath(str(remote_dir))

    def _forbid_remote(op: str, target: object) -> None:
        try:
            cand = os.path.abspath(os.fspath(target))  # type: ignore[arg-type]
        except TypeError:
            return
        if cand == remote_prefix or cand.startswith(remote_prefix + os.sep):
            raise AssertionError(f"remote_dir {op} touched while disabled: {target}")

    for meth_name in ("mkdir", "open", "exists", "is_dir", "is_file", "is_symlink", "stat", "lstat", "iterdir", "glob", "rglob"):
        orig_meth = getattr(Path, meth_name)

        def _make_path_spy(orig_fn, name):
            def _spied(self: Path, *args, **kwargs):
                _forbid_remote(f"Path.{name}", self)
                return orig_fn(self, *args, **kwargs)
            return _spied

        monkeypatch.setattr(Path, meth_name, _make_path_spy(orig_meth, meth_name))

    for os_fn_name in ("stat", "lstat", "listdir", "scandir", "makedirs", "mkdir", "open"):
        orig_os_fn = getattr(os, os_fn_name)

        def _make_os_spy(orig_fn, name):
            def _spied(path, *args, **kwargs):
                _forbid_remote(f"os.{name}", path)
                return orig_fn(path, *args, **kwargs)
            return _spied

        monkeypatch.setattr(os, os_fn_name, _make_os_spy(orig_os_fn, os_fn_name))

    monkeypatch.setattr(
        remote_backend, "resolve_remote_dir",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("resolve_remote_dir called while disabled")),
    )

    def _assert_rejected(payload: dict[str, object], *, expected_code: str = "remote_execution_disabled") -> None:
        assert payload["ok"] is False
        assert payload["exit_code"] == 2
        assert payload["error"]["code"] == expected_code
        assert payload["next_actions"]

    def _no_worker(mp: pytest.MonkeyPatch, msg: str) -> None:
        import subprocess
        mp.setattr(mcp_server._WORKER, "call", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError(msg)))
        mp.setattr(subprocess, "Popen", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError(msg)))
        mp.setattr(subprocess, "run", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError(msg)))

    def _assert_all_6_blocked_without_subprocess() -> None:
        with monkeypatch.context() as mp:
            _no_worker(mp, "worker/subprocess called while remote disabled")
            _assert_rejected(mcp_server.run_single_factor_analysis(str(daily_cfg), executor="colab"))
            _assert_rejected(mcp_server.run_single_factor_analysis(str(daily_cfg), executor="colab", remote_dir=str(remote_dir)))
            _assert_rejected(mcp_server.run_time_series_analysis(str(bars_cfg), executor="colab", wait_sec=1))
            _assert_rejected(mcp_server.run_single_factor_analysis(str(daily_cfg), executor="colab", wait_sec=-5))
            _assert_rejected(mcp_server.run_time_series_analysis(str(bars_cfg), executor="colab", wait_sec=-5))
            _assert_rejected(mcp_server.get_remote_job_status("job-1", remote_dir=str(remote_dir)))
            _assert_rejected(mcp_server.collect_remote_job("job-1", remote_dir=str(remote_dir)))
            _assert_rejected(mcp_server.cancel_remote_job("job-1", remote_dir=str(remote_dir)))

    # 1. Environment variable switch across all 6 MCP remote entry modes + local unaffected.
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "1")
    _assert_all_6_blocked_without_subprocess()
    assert mcp_server.run_single_factor_analysis(str(daily_cfg), executor="local", wait_sec=10, dry_run=True)["ok"] is True
    assert mcp_server.run_time_series_analysis(str(bars_cfg), executor="local", remote_dir=str(remote_dir), wait_sec=10, dry_run=True)["ok"] is True
    monkeypatch.delenv("ALPHAKILN_DISABLE_REMOTE")

    # 2. Config-file switches (ALPHAKILN_CONFIG and ./alphakiln.toml) across all 6 MCP remote entry modes.
    ext_toml = tmp_path / "policy.toml"
    ext_toml.write_text("[remote]\ndisabled = true\n", encoding="utf-8")
    monkeypatch.setenv("ALPHAKILN_CONFIG", str(ext_toml))
    _assert_all_6_blocked_without_subprocess()
    monkeypatch.delenv("ALPHAKILN_CONFIG")

    (tmp_path / "alphakiln.toml").write_text("[remote]\ndisabled = true\n", encoding="utf-8")
    _assert_all_6_blocked_without_subprocess()
    assert mcp_server.run_single_factor_analysis(str(daily_cfg), executor="local", dry_run=True)["ok"] is True
    (tmp_path / "alphakiln.toml").unlink()

    # 3. Per-run config_path disable switch for both analysis tools, plus fail-closed config auditing at MCP entry.
    disabled_daily = tmp_path / "daily_disabled.json"
    disabled_daily.write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(ROOT / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(ROOT / "config/demo_calendar.json"),
        "periods": [1, 5], "remote": {"disabled": True},
    }), encoding="utf-8")
    disabled_bars = tmp_path / "bars_disabled.json"
    bars_payload = json.loads(bars_cfg.read_text(encoding="utf-8"))
    bars_payload["disable_remote"] = True
    disabled_bars.write_text(json.dumps(bars_payload), encoding="utf-8")

    sym_cfg = tmp_path / "sym_daily.json"
    sym_cfg.symlink_to(daily_cfg)
    bad_ext = tmp_path / "secret.env"
    bad_ext.write_text("SECRET=1\n", encoding="utf-8")
    malformed_cfg = tmp_path / "malformed.json"
    malformed_cfg.write_text("{not json", encoding="utf-8")

    with monkeypatch.context() as mp:
        _no_worker(mp, "worker/subprocess called at MCP guard")
        _assert_rejected(mcp_server.run_single_factor_analysis(str(disabled_daily), executor="colab"))
        _assert_rejected(mcp_server.run_time_series_analysis(str(disabled_bars), executor="colab", remote_dir=str(remote_dir)))
        for bad_cfg in ("", str(tmp_path / "missing.json"), str(sym_cfg), str(bad_ext)):
            _assert_rejected(mcp_server.run_single_factor_analysis(bad_cfg, executor="colab"), expected_code="security_audit_failed")
            _assert_rejected(mcp_server.run_time_series_analysis(bad_cfg, executor="colab", wait_sec=1), expected_code="security_audit_failed")
        _assert_rejected(mcp_server.run_single_factor_analysis(str(malformed_cfg), executor="colab"), expected_code="remote_config_invalid")


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="wire test requires [mcp]")
def test_fastmcp_stdio_remote_disable_switch_and_local_parity(tmp_path: Path) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    make_prices(sessions=60, assets=4).to_csv(tmp_path / "prices.csv", index=False)
    daily_cfg = tmp_path / "daily.json"
    daily_cfg.write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(ROOT / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(ROOT / "config/demo_calendar.json"), "periods": [1, 5],
    }), encoding="utf-8")
    bars_cfg = tmp_path / "bars.json"
    bars_cfg.write_text(json.dumps(write_demo_bars(tmp_path / "bars.csv")), encoding="utf-8")
    policy_toml = tmp_path / "policy.toml"
    policy_toml.write_text("[remote]\ndisabled = true\n", encoding="utf-8")
    remote_dir = tmp_path / "never_touched_stdio_drive"

    async def verify_with_env(extra_env: dict[str, str]) -> None:
        env = {k: v for k, v in os.environ.items() if k not in {"ALPHAKILN_REMOTE_DIR", "QUANT_REMOTE_DIR", "ALPHAKILN_DISABLE_REMOTE", "ALPHAKILN_CONFIG"}}
        env["PYTHONPATH"] = str(ROOT)
        env.update(extra_env)
        server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "tools.mcp_server"], cwd=str(tmp_path), env=env)
        async with stdio_client(server) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                for tool_name, args in (
                    ("run_single_factor_analysis", {"config_path": str(daily_cfg), "executor": "colab"}),
                    ("run_single_factor_analysis", {"config_path": str(daily_cfg), "executor": "colab", "remote_dir": str(remote_dir)}),
                    ("run_time_series_analysis", {"config_path": str(bars_cfg), "executor": "colab", "wait_sec": 1}),
                    ("get_remote_job_status", {"job_id": "job-1", "remote_dir": str(remote_dir)}),
                    ("collect_remote_job", {"job_id": "job-1", "remote_dir": str(remote_dir)}),
                    ("cancel_remote_job", {"job_id": "job-1", "remote_dir": str(remote_dir)}),
                ):
                    res = await session.call_tool(tool_name, args)
                    assert res.isError is True, (tool_name, args)
                    assert res.structuredContent["ok"] is False
                    assert res.structuredContent["error"]["code"] == "remote_execution_disabled"
                    assert json.loads(res.content[0].text) == res.structuredContent
                local_res = await session.call_tool(
                    "run_single_factor_analysis", {"config_path": str(daily_cfg), "executor": "local", "remote_dir": str(remote_dir), "dry_run": True},
                )
                assert local_res.isError is False
                assert local_res.structuredContent["ok"] is True
                assert local_res.structuredContent["dry_run"] is True

    asyncio.run(verify_with_env({"ALPHAKILN_DISABLE_REMOTE": "1"}))
    asyncio.run(verify_with_env({"ALPHAKILN_CONFIG": str(policy_toml)}))
    assert not remote_dir.exists()


def _make_minimal_signal_bundle(bundle_dir: Path) -> Path:
    from dataclasses import asdict
    from factor_synthesis import BundleArtifactRef, StrategyBundle, StrategyFactorSpec, write_strategy_bundle
    from factor_synthesis.strategy_bundle import sha256_file
    from utils.slots import ExecutionProfile

    src = bundle_dir.parent / "_bundle_src"; src.mkdir(parents=True, exist_ok=True)
    files = {
        "models/weights.json": json.dumps({"index": {"models": [{"train_end": "2023-02-24", "weights": {"alpha": 1.0}, "feature_names": ["alpha"]}]}, "metadata": {"method": "weighted_sum"}}) + "\n",
        "backtest/returns.csv": "date,net_return\n2023-03-01,0.01\n", "backtest/nav.csv": "date,nav\n2023-03-01,1.01\n",
        "provenance/execution_result.json": json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r", "execution_id": "e", "config_sha256": "c" * 64, "metrics": {}, "artifacts": [], "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}}),
    }
    src_map = {rel: p for rel, txt in files.items() if [(p := src / Path(rel).name).write_text(txt, encoding="utf-8")]}
    ref = lambda rel, atype: BundleArtifactRef(path=rel, sha256=sha256_file(src_map[rel]), artifact_type=atype, size_bytes=src_map[rel].stat().st_size)  # noqa: E731
    ep = ExecutionProfile(entry_price_field="close", exit_price_field="close", min_entry_offset_bars=0, exit_adjustment=0, return_unit="decimal", gap_rule="endpoints_only", boundary_policy="cross_session", allow_short=False, commission_bps=2.5, sell_tax_bps=0.0, slippage_bps=1.0, benchmark_instrument=None)
    bundle = StrategyBundle(
        strategy_id="mcp_demo", slot_id="declarative_custom", slot_config_hash="1" * 64, calendar_hash="2" * 64, slot_data_fingerprint={"snapshot": "declarative_crypto"}, frequency="1d",
        factors=(StrategyFactorSpec(factor_id="alpha", factor_identity_hash="3" * 64, frequency="1d"),), synthesis_method="weighted_sum", model_artifacts=(ref("models/weights.json", "model_bundle"),),
        preprocessing_params={"preprocess": {"alpha": "none"}}, random_seed=42, rebalance_config={"rebalance_freq": "weekly", "selection_mode": "top_k", "top_k": 2},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=False, benchmark_instrument=None,
        performance_summary={"annual_return": 0.14, "sharpe_ratio": 1.35, "max_drawdown": -0.07, "annual_turnover": 1.8},
        backtest_returns=ref("backtest/returns.csv", "backtest_returns"), backtest_nav=ref("backtest/nav.csv", "backtest_nav"),
        execution_result_ref="provenance/execution_result.json", execution_result_sha256=sha256_file(src_map["provenance/execution_result.json"]),
    )
    write_strategy_bundle(bundle, bundle_dir, source_files=src_map)
    return bundle_dir


def test_causality_config_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"view": "RTH"}), encoding="utf-8")
    monkeypatch.setattr(mcp_server, "_run_harness", lambda _, **opts: opts)
    assert mcp_server.verify_factor_causality(config_path=str(p))["view"] == "RTH"
    assert mcp_server.verify_factor_causality(config_path=str(p), view="ETH")["view"] == "ETH"
    assert mcp_server.verify_factor_causality(factor_file="f.py", slot="s.yaml")["view"] == "ETH"


def test_market_db_rejects_nonshow_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_run_harness", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected Harness call")))
    for action in ("init", "adopt", "migrate-profile"):
        res = mcp_server.manage_market_db(action, db_path="a.duckdb", profile="p.json", market_db="another_db")  # type: ignore[arg-type]
        assert res["ok"] is False and res["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("change", ["edit", "workspace"])
def test_worker_helper_freshness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    import importlib
    from tools import _mcp_worker as worker
    name = "mcp_review_factor_helper"
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    p = a / f"{name}.py"
    p.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(a))
    worker._evict_dynamic_user_modules()
    try:
        assert importlib.import_module(name).VALUE == 1
        if change == "edit":
            p.write_text("VALUE = 200\n", encoding="utf-8")
        else:
            (b / p.name).write_text("VALUE = 200\n", encoding="utf-8")
            monkeypatch.syspath_prepend(str(b))
        worker._evict_dynamic_user_modules()
        assert importlib.import_module(name).VALUE == 200
    finally:
        sys.modules.pop(name, None)


def test_worker_cached_helper_same_second(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib, py_compile
    from tools import _mcp_worker as worker
    name = "mcp_review_timestamp_helper"
    p = tmp_path / f"{name}.py"
    ns = 1700000000_100000000
    p.write_text("VALUE = 1\n", encoding="utf-8")
    os.utime(p, ns=(ns, ns))
    pyc = Path(py_compile.compile(str(p), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP))
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        worker._evict_dynamic_user_modules()
        assert importlib.import_module(name).VALUE == 1
        p.write_text("VALUE = 2\n", encoding="utf-8")
        os.utime(p, ns=(ns + 200000000, ns + 200000000))
        worker._evict_dynamic_user_modules()
        assert importlib.import_module(name).VALUE == 2
        assert pyc.is_file()
    finally:
        sys.modules.pop(name, None)


def test_worker_reuse_cold_vs_warm_latency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    import time
    monkeypatch.chdir(tmp_path); monkeypatch.setenv("PYTHONPATH", str(ROOT))
    mcp_server._WORKER.shutdown()
    t0 = time.perf_counter(); r1 = mcp_server.run_daily_demo(dry_run=True, compact=True); cold_sec, pid1 = time.perf_counter() - t0, mcp_server._worker_pid()
    t1 = time.perf_counter(); r2 = mcp_server.run_daily_demo(dry_run=True, compact=True); warm_sec = time.perf_counter() - t1
    assert r1["ok"] is True and r2["ok"] is True and pid1 is not None and mcp_server._worker_pid() == pid1
    assert warm_sec < cold_sec and capfd.readouterr().out == ""


@pytest.mark.slow
def test_worker_crash_recovery_after_sigkill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import signal, time
    monkeypatch.chdir(tmp_path); monkeypatch.setenv("PYTHONPATH", str(ROOT))
    assert mcp_server.run_daily_demo(dry_run=True, compact=True)["ok"] is True
    assert (pid1 := mcp_server._worker_pid()) is not None
    os.kill(pid1, signal.SIGKILL)
    deadline = time.monotonic() + 2.0
    while mcp_server._worker_pid() is not None and time.monotonic() < deadline: time.sleep(0.02)
    recovered = mcp_server.run_daily_demo(dry_run=True, compact=True)
    assert recovered["ok"] is True and (pid2 := mcp_server._worker_pid()) is not None and pid2 != pid1


@pytest.mark.parametrize("case", ["market_db", "export", "causality", "gate", "synthesis"])
def test_new_5_mcp_tools_dry_run_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    monkeypatch.chdir(tmp_path); monkeypatch.setenv("PYTHONPATH", str(ROOT))
    if case == "synthesis":
        (cfg := tmp_path / "syn.json").write_text(json.dumps({"factors": []}), encoding="utf-8")
        assert mcp_server.run_factor_synthesis(str(cfg), output_root=str(tmp_path / "syn_out"), dry_run=True)["ok"] is True
        err = mcp_server.run_factor_synthesis(str(tmp_path / "missing.json"), output_root=str(tmp_path / "syn_out"))
        assert err["ok"] is False and err["exit_code"] == 2 and err["error"]["code"] == "missing_config"
    elif case == "export":
        bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
        dry = mcp_server.export_strategy(str(bdir), "signal_export", str(tmp_path / "exp_dry"), dry_run=True)
        assert dry["ok"] is True and dry["dry_run"] is True and dry["plan"]["compatible"] is True and not (tmp_path / "exp_dry").exists()
        assert mcp_server.export_strategy(str(bdir), "bad_target", str(tmp_path / "exp_bad"))["error"]["code"] == "invalid_arguments"  # type: ignore[arg-type]
    elif case == "market_db":
        db_file, prof = tmp_path / "m.duckdb", ROOT / "examples" / "declarative_crypto" / "market_db.yaml"
        assert mcp_server.manage_market_db("init", db_path=str(db_file), profile=str(prof), output_root=str(tmp_path / "o"), dry_run=True)["ok"] is True and not db_file.exists()
        assert mcp_server.manage_market_db("drop", db_path=str(db_file))["error"]["code"] == "invalid_arguments"  # type: ignore[arg-type]
    elif case == "causality":
        (f := tmp_path / "f.py").write_text("from utils.factor_base import FactorBase\n", encoding="utf-8")
        (cfg := tmp_path / "cfg.json").write_text(json.dumps({"slot": str(ROOT / "examples/declarative_crypto/slot.yaml")}), encoding="utf-8")
        assert mcp_server.verify_factor_causality(config_path=str(cfg), factor_file=str(f), output_root=str(tmp_path / "o"), dry_run=True)["ok"] is True
        assert mcp_server.verify_factor_causality(config_path=str(tmp_path / "missing.json"))["error"]["code"] == "invalid_input"
    else:
        (ic := tmp_path / "ic.csv").write_text("date,ic\n2020-01-01,0.08\n", encoding="utf-8")
        (req := tmp_path / "g.json").write_text(json.dumps({"schema_version": "gate_request.v1", "gate": "supplementary_magnitude", "protocol_version": "supplementary_magnitude.v1", "checks": ["is_mean_ic"], "direction": 1, "thresholds": {"min_is_mean_ic": 0.03, "min_valid_cross_sections": 1}, "window": {"start": "2020-01-01", "end": "2020-01-10", "period": 5}, "inputs": {"daily_ic_ref": {"kind": "daily_ic_csv", "path": str(ic)}}}), encoding="utf-8")
        assert mcp_server.evaluate_gate(input_path=str(req), output_root=str(tmp_path / "o"), dry_run=True)["ok"] is True
        assert mcp_server.evaluate_gate(request_path=str(req), input_path="other.json")["error"]["code"] == "invalid_arguments"


@pytest.mark.slow
def test_new_5_mcp_tools_execute_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path); monkeypatch.setenv("PYTHONPATH", str(ROOT))
    bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
    (pos := tmp_path / "pos.jsonl").write_text(json.dumps({"timestamp_utc": "2026-01-05T16:00:00Z", "session_id": "2026-01-05", "instrument_id": "BTC-USD.SPOT", "target_weight": 0.5, "signal_score": 1.0}) + "\n", encoding="utf-8")
    assert mcp_server.export_strategy(str(bdir), "signal_export", str(tmp_path / "exp_out"), target_positions=str(pos))["ok"] is True and (tmp_path / "exp_out" / "deploy_manifest.json").is_file()
    db_file, prof = tmp_path / "market.duckdb", ROOT / "examples" / "declarative_crypto" / "market_db.yaml"
    mdb_init = mcp_server.manage_market_db("init", db_path=str(db_file), profile=str(prof), output_root=str(tmp_path / "mdb_out"))
    assert mdb_init["ok"] is True and mdb_init["metrics"]["operation_committed"] is True
    assert mcp_server.manage_market_db("show", db_path=str(db_file), output_root=str(tmp_path / "mdb_out"))["metrics"]["db_id"] == mdb_init["metrics"]["db_id"]
    caller = _prepare_external_workspace(tmp_path / "causal_ws")
    (nf := caller / "noisy_slot_factor.py").write_text("import os\nfrom utils.factor_base import FactorBase\nprint('causal python noise')\nos.write(1, b'causal fd1 noise\\n')\nclass NoisySlotFactor(FactorBase):\n    CAUSAL_VECTORIZED = True\n    def calculate_factor(self, data):\n        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=self.session_rolling(data, 'close', 3, min_periods=1, within_session=False))\n", encoding="utf-8")
    causal_ok = mcp_server.verify_factor_causality(factor_file=str(nf), factor_class="NoisySlotFactor", slot=str(caller / "slot.json"), start_date="2026-01-05", end_date="2026-01-06", frequency="60min", analysis_mode="time_series", output_root=str(caller / "causal_out"))
    assert causal_ok["ok"] is True and causal_ok["metrics"]["causal_gate"]["status"] == "passed"
    (ic_csv := tmp_path / "ic.csv").write_text("date,ic\n2020-01-01,0.08\n2020-01-02,0.07\n", encoding="utf-8")
    (gate_req := tmp_path / "gate_req.json").write_text(json.dumps({"schema_version": "gate_request.v1", "gate": "supplementary_magnitude", "protocol_version": "supplementary_magnitude.v1", "checks": ["is_mean_ic"], "direction": 1, "thresholds": {"min_is_mean_ic": 0.03, "min_valid_cross_sections": 1}, "window": {"start": "2020-01-01", "end": "2020-01-10", "period": 5}, "inputs": {"daily_ic_ref": {"kind": "daily_ic_csv", "path": str(ic_csv)}}}), encoding="utf-8")
    assert mcp_server.evaluate_gate(request_path=str(gate_req), output_root=str(tmp_path / "gate_out"))["gate_verdict"]["status"] == "passed"
    out = capfd.readouterr()
    assert out.out == "" and "causal python noise" in out.err and "causal fd1 noise" in out.err


@pytest.mark.parametrize("tool_name,kwargs,expected_code", [("evaluate_gate", {"request_path": "missing_gate.json"}, "GATE_REQUEST_NOT_FOUND"), ("verify_factor_causality", {}, "causal_gate_precondition_failed"), ("manage_market_db", {"action": "invalid_action"}, "invalid_arguments")])
def test_new_tools_error_propagation_sets_is_error_through_wrapper(tool_name: str, kwargs: dict[str, object], expected_code: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path); monkeypatch.setenv("PYTHONPATH", str(ROOT))
    payload = getattr(mcp_server, tool_name)(**kwargs)
    assert payload["ok"] is False and payload["error"].get("code") == expected_code and payload["error"].get("fix"), payload
    async def fake_handler(_req: object):
        return sr_cls(cr_cls(content=[json.dumps(payload)], structuredContent=payload, isError=False))
    wrapped, cr_cls, sr_cls = _wrap_handler_with_fake_mcp(monkeypatch, fake_handler)
    res = asyncio.run(wrapped(None)).root
    assert res.isError is True and res.structuredContent == payload


@pytest.mark.slow
def test_persistent_worker_prefix_invariance_and_cold_parity_i1_i4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    import pandas as pd, subprocess
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", f"{ROOT}{os.pathsep}{tmp_path}")
    mcp_server._WORKER.shutdown()
    prices = make_prices(sessions=80, assets=4)
    prices_path, helper_path, factor_path, cfg_path = tmp_path / "prices.csv", tmp_path / "my_helper.py", tmp_path / "my_factor.py", tmp_path / "daily.json"
    prices.to_csv(prices_path, index=False); helper_path.write_text("SIGN = 1\n", encoding="utf-8")
    factor_path.write_text("import os, sys, my_helper\nfrom examples.momentum import DemoMomentum\nassert os.read(0, 8) == b'' and sys.stdin.read() == ''\nclass MyFlipFactor(DemoMomentum):\n    def calculate_factor(self, data):\n        return my_helper.SIGN * super().calculate_factor(data)\n", encoding="utf-8")
    cfg_path.write_text(json.dumps({"input_csv": "prices.csv", "factor_file": "my_factor.py", "factor_class": "MyFlipFactor", "calendar_file": str(ROOT / "config/demo_calendar.json"), "periods": [1, 5]}), encoding="utf-8")

    sfa_full = mcp_server.run_single_factor_analysis(str(cfg_path), output_dir=str(tmp_path / "sfa_full"))
    pid1 = mcp_server._worker_pid()
    assert sfa_full["ok"] is True and pid1 is not None
    cutoff = sorted(prices["date"].unique())[49]
    prices[prices["date"] <= cutoff].to_csv(prices_path, index=False)
    sfa_trunc = mcp_server.run_single_factor_analysis(str(cfg_path), output_dir=str(tmp_path / "sfa_trunc"))
    f_full = pd.read_csv(sfa_full["artifacts"]["factor_values_csv"], index_col=0)
    f_trunc = pd.read_csv(sfa_trunc["artifacts"]["factor_values_csv"], index_col=0)
    pd.testing.assert_frame_equal(f_full[f_full.index.astype(str) <= str(cutoff)], f_trunc)

    helper_path.write_text("SIGN = -1\n", encoding="utf-8")
    sfa_flip = mcp_server.run_single_factor_analysis(str(cfg_path), output_dir=str(tmp_path / "sfa_flip"))
    cold_flip = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "tools.demo_cli", "single-factor-analysis", f"--config={cfg_path}", f"--output-dir={tmp_path / 'sfa_flip_cold'}"], text=True))
    assert sfa_flip["ic_mean"] == pytest.approx(cold_flip["ic_mean"], rel=1e-12, abs=1e-12) and mcp_server._worker_pid() == pid1

    ws = _prepare_external_workspace(tmp_path / "ts_ws"); monkeypatch.chdir(ws)
    ts_cfg1 = {**json.loads((ws / "config.json").read_text(encoding="utf-8")), "slot": "slot.json", "factor_file": "my_probe_factor.py"}
    (ws / "config.json").write_text(json.dumps(ts_cfg1), encoding="utf-8"); (ws / "config2.json").write_text(json.dumps({**ts_cfg1, "horizons": [1, 3]}), encoding="utf-8")
    db = str(ws / "eval.duckdb")
    warm_ts1 = mcp_server.run_time_series_analysis("config.json", output_root="out1", results_db=db)
    read1 = mcp_server.read_bar_evaluations(db)
    assert read1["ok"] is True and read1["metrics"]["run_count"] == 1 and mcp_server.read_bar_evaluations(db)["metrics"] == read1["metrics"]
    warm_ts2 = mcp_server.run_time_series_analysis("config2.json", output_root="out2", results_db=db)
    cold_ts2 = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "tools.demo_cli", "time-series-analysis", "--config=config2.json", "--output-root=out2_cold"], cwd=ws, text=True))
    assert warm_ts1["metrics"]["ic_by_horizon"] != warm_ts2["metrics"]["ic_by_horizon"] and warm_ts2["metrics"]["ic_by_horizon"] == cold_ts2["metrics"]["ic_by_horizon"]
    assert mcp_server.read_bar_evaluations(db)["metrics"]["run_count"] == 2 and mcp_server._worker_pid() == pid1 and capfd.readouterr().out == ""


def test_worker_large_csv_mtime_preserved_replacement_invalidates_cache_i1_i4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools import demo_cli

    target_bytes = 16 * 1024 * 1024 + 1024
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))

    prices_path, cfg_path = tmp_path / "prices.csv", tmp_path / "daily.json"
    cfg_path.write_text(json.dumps({
        "input_csv": "prices.csv",
        "factor_file": "@workspace/examples/momentum.py",
        "factor_class": "DemoMomentum",
        "calendar_file": "@workspace/config/demo_calendar.json",
        "periods": [1, 5],
    }), encoding="utf-8")

    def _write_padded_prices(sessions: int) -> None:
        raw = make_prices(sessions=sessions, assets=4).to_csv(index=False).encode("utf-8")
        assert len(raw) < target_bytes
        prices_path.write_bytes(raw + b"\n" * (target_bytes - len(raw)))

    _write_padded_prices(20)
    st1 = prices_path.stat()
    hot1 = mcp_server.run_single_factor_analysis(str(cfg_path), dry_run=True, compact=True)
    pid1 = mcp_server._worker_pid()
    assert hot1["ok"] is True and hot1["plan"]["rows"] == 80 and pid1 is not None

    _write_padded_prices(10)
    os.utime(prices_path, ns=(st1.st_atime_ns, st1.st_mtime_ns))
    st2 = prices_path.stat()
    assert st2.st_size == st1.st_size == target_bytes and st2.st_mtime_ns == st1.st_mtime_ns

    hot2 = mcp_server.run_single_factor_analysis(str(cfg_path), dry_run=True, compact=True)
    assert mcp_server._worker_pid() == pid1
    assert hot2["ok"] is True and hot2["plan"]["rows"] == 40

    cold_rows = len(demo_cli.read_prices(prices_path))
    assert cold_rows == hot2["plan"]["rows"] == 40


def test_worker_cache_fail_closed_when_oversized_or_digest_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backtest_and_analysis.time_series as ts_pkg
    import backtest_and_analysis.time_series.csv_reader as ts_csv_reader
    import pandas as pd
    from tools import _mcp_worker as worker, demo_cli
    import backtest_and_analysis.bar_evaluation as bar_eval_pkg
    import backtest_and_analysis.bar_evaluation.query as bar_query
    import utils.contracts.csv_reader as csv_reader

    for mod, attr in (
        (csv_reader, "read_bar_csv"), (ts_csv_reader, "read_bar_csv"), (ts_pkg, "read_bar_csv"),
        (csv_reader, "read_factor_csv"), (ts_csv_reader, "read_factor_csv"), (ts_pkg, "read_factor_csv"),
        (demo_cli, "read_prices"),
        (bar_query, "query_bar_evaluations"), (bar_eval_pkg, "query_bar_evaluations"),
    ):
        monkeypatch.setattr(mod, attr, getattr(mod, attr))

    price_calls, query_calls = 0, 0

    def _orig_prices(p: Path) -> pd.DataFrame:
        nonlocal price_calls
        price_calls += 1
        return pd.DataFrame({"val": [price_calls]})

    def _orig_query(db_path: str | Path, **_kwargs: object) -> dict[str, object]:
        nonlocal query_calls
        query_calls += 1
        return {"ok": True, "call": query_calls, "wal": Path(f"{db_path}.wal").read_text(encoding="utf-8")}

    monkeypatch.setattr(demo_cli, "read_prices", _orig_prices)
    monkeypatch.setattr(bar_query, "query_bar_evaluations", _orig_query)
    cache = worker._ReadOnlyWorkerCache()
    worker._install_read_only_caches(cache)

    csv_path = tmp_path / "prices.csv"
    csv_path.write_bytes(b"a" * 256)
    with monkeypatch.context() as mp:
        mp.setattr(worker, "_MAX_CACHE_BYTES", 128)
        assert worker._file_fingerprint(csv_path) is None
        assert int(demo_cli.read_prices(csv_path)["val"].iloc[0]) == 1
        assert int(demo_cli.read_prices(csv_path)["val"].iloc[0]) == 2
        assert len(cache._entries) == 0 and price_calls == 2

    with monkeypatch.context() as mp:
        mp.setattr(worker, "_file_fingerprint", lambda p: (str(p), 1, 10, None))
        assert int(demo_cli.read_prices(csv_path)["val"].iloc[0]) == 3
        assert int(demo_cli.read_prices(csv_path)["val"].iloc[0]) == 4
        assert len(cache._entries) == 0 and price_calls == 4

    db_path = tmp_path / "eval.duckdb"
    wal_path = tmp_path / "eval.duckdb.wal"
    db_path.write_bytes(b"db-v1")
    wal_path.write_text("wal-v1", encoding="utf-8")
    wal_stat = wal_path.stat()
    assert bar_query.query_bar_evaluations(db_path)["wal"] == "wal-v1"
    assert bar_query.query_bar_evaluations(db_path)["call"] == 1
    assert query_calls == 1 and len(cache._entries) == 1

    wal_path.write_text("wal-v2", encoding="utf-8")
    os.utime(wal_path, ns=(wal_stat.st_atime_ns, wal_stat.st_mtime_ns))
    assert bar_query.query_bar_evaluations(db_path)["wal"] == "wal-v2"
    assert query_calls == 2 and len(cache._entries) == 2

    with monkeypatch.context() as mp:
        mp.setattr(worker, "_MAX_CACHE_BYTES", 4)
        assert worker._db_fingerprint(db_path) is None
        assert bar_query.query_bar_evaluations(db_path)["call"] == 3
        assert bar_query.query_bar_evaluations(db_path)["call"] == 4
        assert query_calls == 4 and len(cache._entries) == 2

    with monkeypatch.context() as mp:
        mp.setattr(worker, "_file_fingerprint", lambda p: (str(p), 1, 10, None))
        assert worker._db_fingerprint(db_path) is None
        assert bar_query.query_bar_evaluations(db_path)["call"] == 5
        assert query_calls == 5 and len(cache._entries) == 2

    real_fp = worker._file_fingerprint
    for sc in (wal_path, Path(f"{db_path}.shm")):
        sc.write_bytes(b"s" * 9)
        with monkeypatch.context() as mp:
            mp.setattr(worker, "_MAX_CACHE_BYTES", 8)
            assert worker._file_fingerprint(db_path) is not None
            assert worker._db_fingerprint(db_path) is None
            n = len(cache._entries)
            a = bar_query.query_bar_evaluations(db_path)["call"]
            assert bar_query.query_bar_evaluations(db_path)["call"] == a + 1
            assert len(cache._entries) == n
        sc.write_bytes(b"s" * 6)
        with monkeypatch.context() as mp:
            mp.setattr(
                worker, "_file_fingerprint",
                lambda p, target=sc.resolve(): (str(p), 1, 6, None) if p.resolve() == target else real_fp(p),
            )
            assert worker._file_fingerprint(db_path) is not None
            assert worker._db_fingerprint(db_path) is None
            n = len(cache._entries)
            a = bar_query.query_bar_evaluations(db_path)["call"]
            assert bar_query.query_bar_evaluations(db_path)["call"] == a + 1
            assert len(cache._entries) == n


@pytest.mark.parametrize("kind", ["csv", "db"])
def test_worker_bypass_preserves_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    import backtest_and_analysis.time_series as ts
    import backtest_and_analysis.time_series.csv_reader as tc
    from tools import _mcp_worker as w, demo_cli
    import backtest_and_analysis.bar_evaluation as be
    import backtest_and_analysis.bar_evaluation.query as bq
    import utils.contracts.csv_reader as cr

    for mod in (ts, tc, cr):
        for name in ("read_bar_csv", "read_factor_csv"):
            monkeypatch.setattr(mod, name, getattr(mod, name))
    for mod in (be, bq):
        monkeypatch.setattr(mod, "query_bar_evaluations", mod.query_bar_evaluations)
    monkeypatch.setattr(demo_cli, "read_prices", demo_cli.read_prices)

    mod, name = (demo_cli, "read_prices") if kind == "csv" else (bq, "query_bar_evaluations")
    calls: list[int] = []

    def source(*_args: object, **_kwargs: object) -> object:
        calls.append(1)
        raise OSError("fixture read failed")

    monkeypatch.setattr(mod, name, source)
    w._install_read_only_caches(w._ReadOnlyWorkerCache())
    p = tmp_path / "snapshot"
    p.write_bytes(b"12")
    monkeypatch.setattr(w, "_MAX_CACHE_BYTES", 1)
    with pytest.raises(OSError, match="fixture read failed"):
        getattr(mod, name)(p)
    assert len(calls) == 1


def test_worker_protocol_error_recovers_on_same_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    assert mcp_server.run_daily_demo(dry_run=True, compact=True)["ok"] is True
    pid1 = mcp_server._worker_pid()
    proc = mcp_server._WORKER._proc
    assert pid1 is not None and proc is not None and proc.stdin is not None and proc.stdout is not None

    proc.stdin.write("{bad\n")
    proc.stdin.flush()
    proto_resp = json.loads(proc.stdout.readline())
    assert proto_resp["id"] is None
    assert proto_resp["result"]["ok"] is False and proto_resp["result"]["exit_code"] == 1
    assert proto_resp["result"]["error"]["code"] == "worker_protocol_error"

    follow_up = mcp_server.run_daily_demo(dry_run=True, compact=True)
    assert follow_up["ok"] is True and mcp_server._worker_pid() == pid1


def test_worker_narrowed_boundaries_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import factor_synthesis.strategy_bundle as sb_mod
    from targets._contracts.normalization import TARGET_SLOT_INCOMPATIBLE
    from tools import _mcp_worker as worker
    import tools.agent_harness.cli as harness_cli

    assert not hasattr(worker, "_run_export_strategy_dry_run")
    retired_ep = worker._handle_request({
        "entrypoint": "export_strategy_dry_run", "cwd": str(tmp_path), "env": dict(os.environ),
    })
    assert (retired_ep["ok"], retired_ep["exit_code"], retired_ep["error"]["code"]) == (False, 2, "invalid_arguments")

    def _call_dry(bundle_dir: str, target: str, out_dir: str) -> dict[str, object]:
        return worker._handle_request({
            "entrypoint": "agent_harness",
            "cwd": str(tmp_path), "env": dict(os.environ),
            "argv": [
                "export-strategy", f"--bundle-dir={bundle_dir}", f"--target={target}",
                f"--output-dir={out_dir}", "--dry-run",
            ],
        })

    missing_res = _call_dry(str(tmp_path / "missing_bundle"), "signal_export", str(tmp_path / "exp_out"))
    assert (missing_res["ok"], missing_res["exit_code"], missing_res["error"]["code"]) == (False, 2, "invalid_input")

    corrupt_dir = tmp_path / "corrupt_bundle"
    corrupt_dir.mkdir()
    (corrupt_dir / "manifest.json").write_text("{bad", encoding="utf-8")
    corrupt_res = _call_dry(str(corrupt_dir), "signal_export", str(tmp_path / "exp_out"))
    assert (corrupt_res["ok"], corrupt_res["exit_code"], corrupt_res["error"]["code"]) == (False, 2, "invalid_input")

    signal_bundle = _make_minimal_signal_bundle(tmp_path / "signal_bundle")
    incompat_res = _call_dry(str(signal_bundle), "jq_cloud", str(tmp_path / "exp_out"))
    assert (incompat_res["ok"], incompat_res["exit_code"], incompat_res["error"]["code"]) == (False, 2, TARGET_SLOT_INCOMPATIBLE)

    orig_emit, orig_stderr, orig_stdout = harness_cli._emit_json, sys.stderr, sys.stdout
    monkeypatch.setattr(harness_cli, "main", lambda _argv: (_ for _ in ()).throw(RuntimeError("boom")))
    harness_res = worker._handle_request({
        "entrypoint": "agent_harness", "argv": ["gate-evaluate"], "cwd": str(tmp_path), "env": dict(os.environ),
    })
    assert harness_res == {
        "ok": False, "exit_code": 1,
        "error": {
            "code": "cli_execution_failed",
            "message": "boom",
            "fix": "Check gate-evaluate inputs and stderr.",
            "retryable": False,
        },
    }
    assert sys.stderr is orig_stderr and sys.stdout is orig_stdout and harness_cli._emit_json is orig_emit

    monkeypatch.setattr(sb_mod, "verify_strategy_bundle", lambda _p: (_ for _ in ()).throw(RuntimeError("internal_boom")))
    internal_err = _call_dry(str(signal_bundle), "signal_export", str(tmp_path / "exp_out"))
    assert (internal_err["ok"], internal_err["exit_code"], internal_err["error"]["code"]) == (False, 1, "cli_execution_failed")

    bad_argv_res = worker._handle_request({"entrypoint": "demo_cli", "argv": 123, "cwd": str(tmp_path), "env": dict(os.environ)})  # type: ignore[dict-item]
    assert (bad_argv_res["ok"], bad_argv_res["exit_code"], bad_argv_res["error"]["code"]) == (False, 2, "invalid_arguments")

    evict_calls = [0]
    orig_evict = worker._evict_dynamic_user_modules

    def flaky_evict() -> None:
        evict_calls[0] += 1
        if evict_calls[0] == 2:
            raise RuntimeError("cleanup_boom")
        orig_evict()

    monkeypatch.setattr(worker, "_evict_dynamic_user_modules", flaky_evict)
    cleanup_err = worker._handle_request({
        "entrypoint": "demo_cli", "argv": ["daily-demo", "--dry-run", "--compact"],
        "cwd": str(tmp_path), "env": dict(os.environ),
    })
    assert evict_calls[0] == 2
    assert (cleanup_err["ok"], cleanup_err["exit_code"], cleanup_err["error"]["code"]) == (False, 1, "cli_execution_failed")
    assert "cleanup_boom" in cleanup_err["error"]["message"]


def test_export_output_resolution_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools import _mcp_worker as worker

    bundle = _make_minimal_signal_bundle(tmp_path / "bundle")
    out = tmp_path / "out"
    orig = Path.resolve

    def resolve(self: Path, *args: object, **kwargs: object) -> Path:
        if self == out:
            raise RuntimeError("path resolution failed")
        return orig(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "resolve", resolve)
    res = worker._handle_request({
        "entrypoint": "agent_harness",
        "cwd": str(tmp_path), "env": dict(os.environ),
        "argv": [
            "export-strategy", f"--bundle-dir={bundle}", "--target=signal_export",
            f"--output-dir={out}", "--dry-run",
        ],
    })
    assert (res["ok"], res["exit_code"], res["error"]["code"]) == (False, 2, "invalid_input")


@pytest.mark.parametrize("bad_field", ["bundle_dir", "output_dir"])
def test_export_invalid_home_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_field: str) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    signal_bundle = _make_minimal_signal_bundle(tmp_path / "signal_bundle")
    bundle_dir = "~nere2413_nonexistent_user/bundle" if bad_field == "bundle_dir" else str(signal_bundle)
    output_dir = "~nere2413_nonexistent_user/out" if bad_field == "output_dir" else str(tmp_path / "out")
    res = mcp_server.export_strategy(bundle_dir, "signal_export", output_dir, dry_run=True)
    assert (res["ok"], res["exit_code"], res["error"]["code"]) == (False, 2, "invalid_input")


def test_worker_main_catches_json_recursion_error_and_continues(tmp_path: Path) -> None:
    import subprocess

    script = "\n".join([
        "import json, tools._mcp_worker as w",
        "orig = json.loads",
        "def patched(s, *a, **kw):",
        "    if '__trigger_recursion__' in s:",
        "        raise RecursionError('max json depth')",
        "    return orig(s, *a, **kw)",
        "json.loads = patched",
        "raise SystemExit(w.main())",
    ])
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", script],
        cwd=str(tmp_path), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write('{"__trigger_recursion__": true}\n')
        proc.stdin.write(json.dumps({"id": 2, "entrypoint": "demo_cli", "argv": ["daily-demo", "--dry-run", "--compact"], "cwd": str(tmp_path), "env": dict(os.environ)}) + "\n")
        proc.stdin.flush()
        proc.stdin.close()
        lines = [json.loads(line) for line in proc.stdout.read().splitlines() if line.strip()]
    finally:
        proc.wait(timeout=5)
    assert proc.returncode == 0
    assert lines[0]["id"] is None and lines[0]["result"]["error"]["code"] == "worker_protocol_error"
    assert lines[1]["id"] == 2 and lines[1]["result"]["ok"] is True


_HARNESS_MCP_MAPPINGS: tuple[tuple[str, str, dict[str, str], frozenset[str], dict[str, object]], ...] = (
    (
        "run_factor_synthesis", "factor-synthesis",
        {"config_path": "config"},
        frozenset({"json_out", "fake_result"}),
        {"config_path": "syn.json", "output_root": "out", "slot_config": "slot.yaml", "slot_id": "s1",
         "factor_values_store": "fvs", "frequency": "1d", "market_db": "mdb",
         "return_series_output_dir": "ret", "run_id": "r1", "executor": "local",
         "confirm_backend": "nautilus", "confirm_trial": "trial_001", "timeout_sec": 120, "dry_run": True},
    ),
    (
        "export_strategy", "export-strategy",
        {"factor_files": "factor_file"},
        frozenset(),
        {"bundle_dir": "b", "target": "jq_cloud", "output_dir": "o", "factor_files": ["f1.py", "f2.py"],
         "requirements": "req.json", "dry_run": True},
    ),
    (
        "manage_market_db", "market-db",
        {"action": "market_db_action", "db_path": "db"},
        frozenset({"json_out", "sidecar", "embed"}),
        {"action": "adopt", "db_path": "m.duckdb", "profile": "p.yaml", "output_root": "out", "run_id": "r1", "dry_run": True},
    ),
    (
        "verify_factor_causality", "verify-factor-causality",
        {"factor_file": "factor"},
        frozenset({"json_out", "fake_result", "db_snapshot_mode"}),
        {"factor_file": "f.py", "factor_class": "MyFactor", "slot": "s.yaml", "slot_id": "s1", "slot_db": "s.duckdb",
         "market_db": "mdb", "start_date": "2024-01-01", "end_date": "2024-01-10", "frequency": "60min",
         "analysis_mode": "time_series", "view": "RTH", "instruments": "A,B",
         "slot_execution_mode": "vectorized", "n_truncations": 4, "n_pit_samples": 7, "seed": 99,
         "on_failure": "fallback", "output_root": "out", "run_id": "cg1", "timeout_sec": 90,
         "dry_run": True, "no_cache": True},
    ),
    (
        "evaluate_gate", "gate-evaluate",
        {"request_path": "request", "input_path": "request"},
        frozenset({"json_out"}),
        {"request_path": "g.json", "output_root": "out", "run_id": "r1", "dry_run": True},
    ),
)


def test_harness_mcp_covers_all_contract_models() -> None:
    """NERE-3278: every contracts.COMMAND_MODELS entry is locked in _HARNESS_MCP_MAPPINGS."""
    from tools.agent_harness import contracts

    assert {cmd for _, cmd, *_ in _HARNESS_MCP_MAPPINGS} == set(contracts.COMMAND_MODELS)


@pytest.mark.parametrize("tool_name,cmd,aliases,cli_only_fields,sample_kwargs", _HARNESS_MCP_MAPPINGS)
def test_harness_mcp_params_and_argv_match_contracts_and_parser(
    monkeypatch: pytest.MonkeyPatch, tool_name: str, cmd: str, aliases: dict[str, str],
    cli_only_fields: frozenset[str], sample_kwargs: dict[str, object],
) -> None:
    from tools.agent_harness import contracts, parser

    model_fields = set(contracts.COMMAND_MODELS[cmd].model_fields)
    mcp_params = set(inspect.signature(getattr(mcp_server, tool_name)).parameters)
    non_model_allowed = {"config_path"} if tool_name == "verify_factor_causality" else set()
    mapped_fields: set[str] = set()
    for param in mcp_params:
        if param in non_model_allowed:
            continue
        target_field = aliases.get(param, param)
        assert target_field in model_fields, f"{tool_name}.{param} not mapped to {cmd}"
        mapped_fields.add(target_field)
    missing_from_mcp = model_fields - mapped_fields - cli_only_fields
    assert not missing_from_mcp, f"{cmd} contract fields missing from MCP {tool_name}: {sorted(missing_from_mcp)}"

    captured: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        mcp_server, "_call_worker",
        lambda entrypoint, argv=(), **_kw: (captured.append((entrypoint, list(argv))), {"ok": True, "exit_code": 0})[1],
    )
    res = getattr(mcp_server, tool_name)(**sample_kwargs)
    assert res["ok"] is True and len(captured) == 1 and captured[0][0] == "agent_harness"
    parsed = parser.build_parser().parse_args(captured[0][1])
    assert parsed.command == cmd
    for param, expected_value in sample_kwargs.items():
        target_attr = aliases.get(param, param)
        assert getattr(parsed, target_attr) == expected_value, (
            f"{tool_name}.{param} -> {target_attr}: expected {expected_value!r}, got {getattr(parsed, target_attr)!r}"
        )
    if tool_name == "manage_market_db":
        assert parsed.sidecar is True
    if tool_name == "verify_factor_causality":
        assert captured[0][1].count("--no-cache") == 1
        for options in ({}, {"no_cache": False}):
            captured.clear()
            assert mcp_server.verify_factor_causality(factor_file="f.py", slot="s.yaml", **options)["ok"]
            assert "--no-cache" not in captured[0][1]
        for pools_arg in ("pools.json", '{"2026-01-05":["A","B"],"2026-01-12":["B","C"]}'):
            captured.clear()
            res_p = mcp_server.verify_factor_causality(
                factor_file="f.py", slot="s.yaml", period_pools_json=pools_arg, no_cache=True,
            )
            assert res_p["ok"] is True and len(captured) == 1
            parsed_p = parser.build_parser().parse_args(captured[0][1])
            assert parsed_p.period_pools_json == pools_arg and parsed_p.instruments is None and parsed_p.no_cache is True
        captured.clear()
        conflict = mcp_server.verify_factor_causality(
            factor_file="f.py", slot="s.yaml", instruments="A,B", period_pools_json="pools.json",
        )
        assert conflict["ok"] is False and conflict["exit_code"] == 2 and conflict["error"]["code"] == "invalid_arguments"
        assert captured == []


def test_harness_mcp_newly_exposed_remote_and_signal_export_params_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3278: colab executor/remote_dir/wait on factor_synthesis and market_db/slot on export_strategy."""
    from tools.agent_harness import parser

    syn_cfg = tmp_path / "syn.json"
    syn_cfg.write_text("{}", encoding="utf-8")
    captured: list[tuple[str, list[str]]] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mcp_server, "_call_worker",
        lambda entrypoint, argv=(), **_kw: (captured.append((entrypoint, list(argv))), {"ok": True, "exit_code": 0})[1],
    )

    syn_res = mcp_server.run_factor_synthesis(
        config_path=str(syn_cfg), executor="colab", remote_dir=str(tmp_path / "drive"), wait=True, dry_run=True,
    )
    assert syn_res["ok"] is True
    syn_parsed = parser.build_parser().parse_args(captured[-1][1])
    assert (syn_parsed.executor, syn_parsed.remote_dir, syn_parsed.wait, syn_parsed.dry_run) == (
        "colab", str(tmp_path / "drive"), True, True,
    )

    exp_res = mcp_server.export_strategy(
        bundle_dir="b", target="signal_export", output_dir="o",
        market_db="mdb_1", slot="slot.yaml", target_positions="tp.jsonl", current_positions="cp.json", dry_run=True,
    )
    assert exp_res["ok"] is True
    exp_parsed = parser.build_parser().parse_args(captured[-1][1])
    assert (exp_parsed.market_db, exp_parsed.slot, exp_parsed.dry_run) == ("mdb_1", "slot.yaml", True)

    # ALPHAKILN_DISABLE_REMOTE=1 blocks run_factor_synthesis remote execution before spawning worker.
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "1")
    before = len(captured)
    blocked = mcp_server.run_factor_synthesis(config_path=str(syn_cfg), executor="colab")
    assert (blocked["ok"], blocked["exit_code"], blocked["error"]["code"]) == (False, 2, "remote_execution_disabled")
    assert len(captured) == before


def test_export_strategy_dry_run_cli_and_mcp_exact_parity_no_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3278: CLI and MCP export-strategy --dry-run return identical payloads and write zero artifacts."""
    from tools import _mcp_worker as worker
    from tools.agent_harness import cli as harness_cli

    monkeypatch.chdir(tmp_path)
    receipt_root = tmp_path / "harness_receipts"
    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(receipt_root))
    monkeypatch.setattr(
        mcp_server._WORKER, "call",
        lambda entrypoint, argv=(): worker._handle_request({
            "entrypoint": entrypoint, "argv": list(argv), "cwd": os.getcwd(), "env": dict(os.environ),
        }),
    )
    bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
    out_dir = tmp_path / "exp_dry_out"

    cli_rc = harness_cli.main([
        "export-strategy", "--bundle-dir", str(bdir), "--target", "signal_export",
        "--output-dir", str(out_dir), "--dry-run",
    ])
    cli_payload = json.loads(capsys.readouterr().out)
    mcp_payload = mcp_server.export_strategy(str(bdir), "signal_export", str(out_dir), dry_run=True)

    assert cli_rc == 0
    assert cli_payload == mcp_payload
    assert cli_payload["ok"] is True and cli_payload["dry_run"] is True and cli_payload["plan"]["compatible"] is True
    assert not out_dir.exists()
    assert not receipt_root.exists()

    # Mismatched target options rejected identically on both paths with zero writes.
    cli_bad_rc = harness_cli.main([
        "export-strategy", "--bundle-dir", str(bdir), "--target", "jq_cloud",
        "--output-dir", str(out_dir), "--market-db", "mdb", "--dry-run",
    ])
    cli_bad = json.loads(capsys.readouterr().out)
    mcp_bad = mcp_server.export_strategy(str(bdir), "jq_cloud", str(out_dir), market_db="mdb", dry_run=True)
    assert cli_bad_rc == 2
    assert cli_bad == mcp_bad
    assert (cli_bad["ok"], cli_bad["exit_code"], cli_bad["error"]["code"]) == (False, 2, "invalid_arguments")
    assert not out_dir.exists() and not receipt_root.exists()


def test_export_dry_run_validation_payload_parity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3278 R1 P1-3: CLI and MCP export-strategy --dry-run validation error payloads match identically."""
    from tools.agent_harness import cli

    bundle, out = tmp_path / "bundle", tmp_path / "out"
    rc = cli.main([
        "export-strategy", f"--bundle-dir={bundle}", "--target=jq_cloud",
        f"--output-dir={out}", "--market-db=demo", "--dry-run",
    ])
    cli_payload = json.loads(capsys.readouterr().out)
    mcp_payload = mcp_server.export_strategy(
        str(bundle), "jq_cloud", str(out), market_db="demo", dry_run=True,
    )
    assert rc == 2 and cli_payload == mcp_payload and not out.exists()


@pytest.mark.parametrize("option", ["wait", "remote_dir"])
def test_local_mcp_synthesis_runs_when_remote_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str,
) -> None:
    """NERE-3278 R1 P1-4: explicit executor='local' runs even with wait/remote_dir when ALPHAKILN_DISABLE_REMOTE=1."""
    from tools import _mcp_worker as worker

    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "1")
    monkeypatch.setattr(
        mcp_server._WORKER, "call",
        lambda entrypoint, argv=(): worker._handle_request({
            "entrypoint": entrypoint, "argv": list(argv), "cwd": os.getcwd(), "env": dict(os.environ),
        }),
    )
    config = tmp_path / "syn.json"
    config.write_text('{"factors": []}', encoding="utf-8")
    opts = {option: True if option == "wait" else str(tmp_path / "remote")}
    result = mcp_server.run_factor_synthesis(
        str(config), output_root=str(tmp_path / "out"), executor="local", dry_run=True, **opts,
    )
    assert result["ok"] is True and result["exit_code"] == 0


def test_verify_causality_reuses_contracts_merge_without_local_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.agent_harness import contracts

    assert not hasattr(mcp_server, "_merge_causality_config")
    cfg = tmp_path / "causal.json"
    cfg.write_text(json.dumps({"view": "RTH", "instruments": ["A", "B"]}), encoding="utf-8")
    calls: list[str] = []
    orig_merge = contracts.merge_causality_config

    def _spy(config_path: str, opts=None):
        calls.append(config_path)
        return orig_merge(config_path, opts)

    monkeypatch.setattr(contracts, "merge_causality_config", _spy)
    monkeypatch.setattr(mcp_server, "_run_harness", lambda _, **opts: opts)
    assert mcp_server.verify_factor_causality(config_path=str(cfg))["view"] == "RTH"
    assert mcp_server.verify_factor_causality(config_path=str(cfg), view="ETH")["view"] == "ETH"
    assert mcp_server.verify_factor_causality(factor_file="f.py", slot="s.yaml")["view"] == "ETH"
    assert calls == [str(cfg), str(cfg)]


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("kwargs", [
    {"target": "jq_cloud", "target_positions": "x.parquet"},
    {"target": "jq_cloud", "current_positions": "c.json"},
    {"target": "signal_export", "factor_files": ["f.py"]},
    {"target": "signal_export", "requirements": "r.json"},
    {"target": "bad"},
])
def test_export_strategy_contract_rejects_conflicts_without_worker(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, object], dry_run: bool,
) -> None:
    monkeypatch.setattr(mcp_server._WORKER, "call", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("worker called")))
    res = mcp_server.export_strategy(bundle_dir="b", output_dir="o", dry_run=dry_run, **kwargs)  # type: ignore[arg-type]
    assert (res["ok"], res["exit_code"], res["error"]["code"]) == (False, 2, "invalid_arguments")


@pytest.mark.parametrize("kwargs", [
    {"action": "drop", "db_path": "m.duckdb"},
    {"action": "show"},
    {"action": "show", "db_path": "   "},
    {"action": "show", "db_path": "m.duckdb", "market_db": "mdb"},
    {"action": "show", "db_path": "   ", "market_db": "mdb"},
    {"action": "show", "db_path": "sample.duckdb", "market_db": "   "},
    {"action": "show", "db_path": "   ", "market_db": "   "},
    {"action": "show", "db_path": "", "market_db": "mdb"},
    {"action": "show", "db_path": "m.duckdb", "profile": "p.yaml"},
    {"action": "show", "db_path": "m.duckdb", "profile": "   "},
    {"action": "init", "db_path": "m.duckdb", "profile": "p.yaml", "market_db": "mdb"},
    {"action": "init", "db_path": "m.duckdb", "profile": "p.yaml", "market_db": ""},
    {"action": "init", "db_path": "   ", "profile": "p.yaml"},
    {"action": "adopt", "db_path": "m.duckdb", "profile": "   "},
    {"action": "migrate-profile", "db_path": "", "profile": "p.yaml"},
])
def test_manage_market_db_contract_rejects_invalid_combos_without_worker(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, object],
) -> None:
    monkeypatch.setattr(mcp_server._WORKER, "call", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("worker called")))
    res = mcp_server.manage_market_db(**kwargs)  # type: ignore[arg-type]
    assert (res["ok"], res["exit_code"], res["error"]["code"]) == (False, 2, "invalid_arguments")


@pytest.mark.parametrize("tool_name,kwargs", [
    ("verify_factor_causality", {"view": "BAD"}),
    ("verify_factor_causality", {"on_failure": "ignore"}),
    ("verify_factor_causality", {"analysis_mode": "bad"}),
    ("evaluate_gate", {}),
    ("evaluate_gate", {"request_path": "   "}),
    ("evaluate_gate", {"request_path": "a.json", "input_path": "b.json"}),
    ("evaluate_gate", {"request_path": "", "input_path": "b.json"}),
])
def test_causality_and_gate_contract_reject_invalid_inputs_without_worker(
    monkeypatch: pytest.MonkeyPatch, tool_name: str, kwargs: dict[str, object],
) -> None:
    monkeypatch.setattr(mcp_server._WORKER, "call", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("worker called")))
    res = getattr(mcp_server, tool_name)(**kwargs)
    assert (res["ok"], res["exit_code"], res["error"]["code"]) == (False, 2, "invalid_arguments")


def test_verify_causality_rejects_invalid_enum_from_config_and_pyproject_declares_pydantic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tomllib

    monkeypatch.setattr(mcp_server._WORKER, "call", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("worker called")))
    bad_cfg = tmp_path / "bad_causal.json"
    bad_cfg.write_text(json.dumps({"view": "BAD"}), encoding="utf-8")
    res = mcp_server.verify_factor_causality(config_path=str(bad_cfg))
    assert (res["ok"], res["exit_code"], res["error"]["code"]) == (False, 2, "invalid_arguments")

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "pydantic>=2,<3" in pyproject["project"]["dependencies"]


@pytest.mark.parametrize("run", [mcp_server.run_single_factor_analysis, mcp_server.run_time_series_analysis])
@pytest.mark.parametrize("wait", [-5, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("disabled", ["0", "1"])
def test_local_wait_sec_mcp(run, wait, disabled, monkeypatch):
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", disabled)
    monkeypatch.setattr(mcp_server._WORKER, "call", lambda *args: pytest.fail("invalid wait started worker"))
    result = run("unused.json", executor="local", wait_sec=wait, dry_run=True)
    assert (result["ok"], result["exit_code"], result["error"]["code"]) == (False, 2, "invalid_input")
    assert result["error"]["message"] == "--wait-sec must be a finite number >= 0"
    assert result["error"]["retryable"] is False
    assert result["next_actions"] == [result["error"]["fix"]]


@pytest.mark.parametrize("wait", [False, True, "1", None, pytest.param(10**400, id="overflow")])
def test_mcp_invalid_wait_types_without_worker(wait, monkeypatch):
    monkeypatch.setattr(mcp_server._WORKER, "call", lambda *args: pytest.fail("invalid wait started worker"))
    for run in (mcp_server.run_single_factor_analysis, mcp_server.run_time_series_analysis):
        result = run("unused.json", wait_sec=wait)
        assert (result["exit_code"], result["error"]["code"]) == (2, "invalid_input")


@pytest.mark.parametrize("cfg_payload,call_kwargs", [
    pytest.param({"instruments": ["A"], "period_pools_json": {"2026-01-05": ["B"]}}, {}, id="cb4_1_cfg_both_top"),
    pytest.param(
        {"instruments": ["A"], "time_series_analysis": {"period_pools_json": {"2026-01-05": ["B"]}}},
        {}, id="cb4_1_cfg_both_nested",
    ),
    pytest.param({"instruments": ["A", "B"], "period_pools_json": {}}, {}, id="cb4_2_cfg_empty_dict_with_instruments"),
    pytest.param({"instruments": ["A"], "period_pools_json": None}, {}, id="r1_p1_2_cfg_null_pool_with_instruments"),
    pytest.param({"period_pools_json": None}, {}, id="r1_p1_2_cfg_null_pool_only"),
    pytest.param({"instruments": None, "period_pools_json": {"2026-01-05": ["A"]}}, {}, id="r1_p1_2_cfg_null_instruments_with_pool"),
    pytest.param({"instruments": None}, {}, id="r1_p1_2_cfg_null_instruments_only"),
    pytest.param({"instruments": ["A", "B"], "period_pools_json": 123}, {}, id="cb4_2_cfg_bad_type_with_instruments"),
    pytest.param({"instruments": ["A", "B"], "period_pools_json": ""}, {}, id="cb4_2_cfg_empty_str_with_instruments"),
    pytest.param({"period_pools_json": {}}, {}, id="cb4_2_cfg_empty_dict"),
    pytest.param({"period_pools_json": "{}"}, {}, id="cb4_2_cfg_empty_json_str"),
    pytest.param({"period_pools_json": "   "}, {}, id="cb4_2_cfg_blank_str"),
    pytest.param({"period_pools_json": 123}, {}, id="cb4_2_cfg_int"),
    pytest.param({"period_pools_json": []}, {}, id="cb4_2_cfg_list"),
    pytest.param({"instruments": ["A", "B"]}, {"period_pools_json": {}}, id="cb4_2_arg_empty_dict_over_cfg"),
    pytest.param({"instruments": ["A", "B"]}, {"period_pools_json": "{}"}, id="cb4_2_arg_empty_json_over_cfg"),
    pytest.param({"instruments": ["A", "B"]}, {"period_pools_json": ""}, id="cb4_2_arg_empty_str_over_cfg"),
    pytest.param({"instruments": ["A", "B"]}, {"period_pools_json": 123}, id="cb4_2_arg_bad_type_over_cfg"),
    pytest.param(None, {"period_pools_json": {}}, id="cb4_2_arg_empty_dict_direct"),
    pytest.param(None, {"period_pools_json": "{}"}, id="cb4_2_arg_empty_json_direct"),
    pytest.param(None, {"period_pools_json": 123}, id="cb4_2_arg_bad_type_direct"),
    pytest.param(
        {"instruments": ["A"]},
        {"instruments": "A", "period_pools_json": {"2026-01-05": ["B"]}},
        id="cb4_3_arg_both_with_cfg",
    ),
])
def test_verify_causality_pool_selection_rejects_conflicts_and_invalid_pools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    cfg_payload: dict[str, object] | None, call_kwargs: dict[str, object],
) -> None:
    """NERE-3505 (AK2-CB-4): fail closed on conflicting or invalid instruments/period_pools_json."""
    monkeypatch.setattr(mcp_server._WORKER, "call", lambda *_a, **_kw: pytest.fail("invalid pool selection started worker"))
    kwargs: dict[str, object] = {"dry_run": True, "output_root": str(tmp_path), **call_kwargs}
    if cfg_payload is not None:
        cfg_file = tmp_path / "cfg.json"
        cfg_file.write_text(json.dumps(cfg_payload), encoding="utf-8")
        kwargs["config_path"] = str(cfg_file)
    res = mcp_server.verify_factor_causality(**kwargs)  # type: ignore[arg-type]
    assert res["ok"] is False and res["exit_code"] == 2


@pytest.mark.parametrize("cfg_payload,call_kwargs,expected_opt,forbidden_opt", [
    pytest.param(
        {"instruments": ["A"]},
        {"period_pools_json": {"2026-01-05": ["A", "B"]}},
        "--period-pools-json", "--instruments",
        id="cb4_3_dict_pools_overrides_cfg_instruments",
    ),
    pytest.param(
        {"instruments": ["A"]},
        {"period_pools_json": '{"2026-01-05":["A","B"]}'},
        "--period-pools-json", "--instruments",
        id="cb4_3_str_pools_overrides_cfg_instruments",
    ),
    pytest.param(
        {"period_pools_json": {"2026-01-05": ["A"]}},
        {"instruments": "X,Y"},
        "--instruments", "--period-pools-json",
        id="cb4_3_instruments_overrides_cfg_pools",
    ),
])
def test_verify_causality_explicit_pool_arg_overrides_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    cfg_payload: dict[str, object], call_kwargs: dict[str, object],
    expected_opt: str, forbidden_opt: str,
) -> None:
    """NERE-3505 (AK2-CB-4 · CB4-3): explicit pool selection cleanly overrides config layer."""
    from tools import _mcp_worker as worker

    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(cfg_payload), encoding="utf-8")
    captured_argv: list[list[str]] = []

    def _inprocess_worker(entrypoint: str, argv: tuple[str, ...] | list[str] = ()) -> dict[str, object]:
        captured_argv.append(list(argv))
        return worker._handle_request({
            "entrypoint": entrypoint, "argv": list(argv), "cwd": os.getcwd(), "env": dict(os.environ),
        })

    monkeypatch.setattr(mcp_server._WORKER, "call", _inprocess_worker)
    res = mcp_server.verify_factor_causality(
        config_path=str(cfg_file), dry_run=True, output_root=str(tmp_path / "out"), **call_kwargs,  # type: ignore[arg-type]
    )
    assert res["ok"] is True and res["exit_code"] == 0, res
    assert len(captured_argv) == 1
    argv = captured_argv[0]
    assert any(a == expected_opt or a.startswith(f"{expected_opt}=") for a in argv), argv
    assert not any(a == forbidden_opt or a.startswith(f"{forbidden_opt}=") for a in argv), argv


@pytest.mark.parametrize("source", ["config", "config_overridden", "arg", "valid_file_config", "valid_file_overridden"])
def test_verify_causality_pool_file_validation_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str,
) -> None:
    """NERE-3505 R1 P1-1: reject empty/invalid pool files before dry-run/override; keep valid relative files working."""
    from tools import _mcp_worker as worker

    pools = tmp_path / "pools.json"
    cfg = tmp_path / "cfg.json"
    kwargs: dict[str, object] = {}
    is_valid = source.startswith("valid_")
    pools.write_text('{"2026-01-05":["A"]}' if is_valid else "{}", encoding="utf-8")
    if source == "arg":
        cfg.write_text("{}", encoding="utf-8")
        kwargs["period_pools_json"] = str(pools)
    else:
        cfg.write_text(json.dumps({"period_pools_json": pools.name}), encoding="utf-8")
        if source in ("config_overridden", "valid_file_overridden"):
            kwargs["instruments"] = "A"
    if not is_valid:
        monkeypatch.setattr(mcp_server._WORKER, "call", lambda *_a, **_kw: pytest.fail("empty pool file started worker"))
        res = mcp_server.verify_factor_causality(
            config_path=str(cfg), dry_run=True, output_root=str(tmp_path / "out"), **kwargs,  # type: ignore[arg-type]
        )
        assert (res["exit_code"], res["ok"]) == (2, False)
        return
    captured_argv: list[list[str]] = []
    monkeypatch.setattr(
        mcp_server._WORKER, "call",
        lambda entrypoint, argv=(): (
            captured_argv.append(list(argv)),
            worker._handle_request({"entrypoint": entrypoint, "argv": list(argv), "cwd": os.getcwd(), "env": dict(os.environ)}),
        )[1],
    )
    res = mcp_server.verify_factor_causality(
        config_path=str(cfg), dry_run=True, output_root=str(tmp_path / "out"), **kwargs,  # type: ignore[arg-type]
    )
    assert (res["exit_code"], res["ok"]) == (0, True), res
    if source == "valid_file_config":
        assert f"--period-pools-json={pools.resolve()}" in captured_argv[0]
    else:
        assert "--instruments=A" in captured_argv[0] and not any(a.startswith("--period-pools-json") for a in captured_argv[0])
