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
SCHEMAS = {
    "run_daily_demo": DEMO_OPTIONS,
    "run_bar_demo": DEMO_OPTIONS,
    "run_import_demo": DEMO_OPTIONS,
    "run_mining_demo": DEMO_OPTIONS,
    "run_backtest_demo": DEMO_OPTIONS,
    "run_single_factor_analysis": {"config_path": REQUIRED, **DEMO_OPTIONS},
    "run_time_series_analysis": {
        "config_path": REQUIRED, "output_root": None, "results_db": None,
        "diagnostics_report": True, "overwrite": False, "dry_run": False,
    },
    "read_bar_evaluations": {"results_db": REQUIRED, "factor_name": None, "limit": 20},
    "run_factor_synthesis_demo": {"method": "weighted_sum", **DEMO_OPTIONS},
}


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
        assert annotations["readOnlyHint"] is (name == "read_bar_evaluations")
        assert annotations["destructiveHint"] is False
        assert annotations["openWorldHint"] is False


def test_call_tool_error_handler_sets_protocol_is_error_and_preserves_payload(monkeypatch):
    from types import ModuleType, SimpleNamespace

    fake_mcp = ModuleType("mcp")
    fake_types = ModuleType("mcp.types")

    class _CallToolRequest:
        pass

    class _CallToolResult:
        def __init__(self, *, content: list[object], structuredContent: dict[str, object], isError: bool = False) -> None:
            self.content, self.structuredContent, self.isError = content, structuredContent, isError

        def model_copy(self, *, update: dict[str, object]) -> "_CallToolResult":
            return _CallToolResult(
                content=self.content,
                structuredContent=self.structuredContent,
                isError=bool(update.get("isError", self.isError)),
            )

    class _ServerResult:
        def __init__(self, root: object) -> None:
            self.root = root

    fake_types.CallToolRequest = _CallToolRequest
    fake_types.CallToolResult = _CallToolResult
    fake_types.ServerResult = _ServerResult
    fake_mcp.types = fake_types
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(sys.modules, "mcp.types", fake_types)

    async def fake_handler(req: dict[str, object]) -> _ServerResult:
        payload = req["payload"]
        assert isinstance(payload, dict)
        return _ServerResult(_CallToolResult(content=[json.dumps(payload)], structuredContent=payload, isError=False))

    server = SimpleNamespace(
        add_tool=lambda *_args, **_kwargs: None,
        _mcp_server=SimpleNamespace(request_handlers={_CallToolRequest: fake_handler}),
    )
    mcp_server._register_tools(server, dict)
    wrapped_handler = server._mcp_server.request_handlers[_CallToolRequest]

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
    assert "python3 -m pip install 'jq-factor-lab[mcp]'" in output.err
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
    assert "market_databases/*.yaml" in package_config
    assert "market_slots/*/*.yaml" in package_config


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


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="wire test requires [mcp]")
def test_fastmcp_stdio_protocol_and_structured_output(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def check():
        server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "tools.mcp_server"],
                                       cwd=str(tmp_path), env={**os.environ, "PYTHONPATH": str(ROOT)})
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
                    assert tools[name].annotations.readOnlyHint is (name == "read_bar_evaluations")
                result = await session.call_tool("run_bar_demo", {"dry_run": True})
                assert result.isError is False
                assert result.structuredContent["plan"]["data"] == "synthetic"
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

    asyncio.run(check())
