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
READ_ONLY_TOOLS = {"read_bar_evaluations", "get_remote_job_status"}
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
        assert annotations["readOnlyHint"] is (name in READ_ONLY_TOOLS)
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

    def _assert_all_6_blocked_without_subprocess() -> None:
        with monkeypatch.context() as mp:
            mp.setattr(
                subprocess, "run",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("subprocess.run called while remote disabled")),
            )
            _assert_rejected(mcp_server.run_single_factor_analysis(str(daily_cfg), executor="colab"))
            _assert_rejected(mcp_server.run_single_factor_analysis(str(daily_cfg), remote_dir=str(remote_dir)))
            _assert_rejected(mcp_server.run_time_series_analysis(str(bars_cfg), wait_sec=1))
            _assert_rejected(mcp_server.get_remote_job_status("job-1", remote_dir=str(remote_dir)))
            _assert_rejected(mcp_server.collect_remote_job("job-1", remote_dir=str(remote_dir)))
            _assert_rejected(mcp_server.cancel_remote_job("job-1", remote_dir=str(remote_dir)))

    # 1. Environment variable switch across all 6 MCP remote entry modes + local unaffected.
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "1")
    _assert_all_6_blocked_without_subprocess()
    assert mcp_server.run_single_factor_analysis(str(daily_cfg), executor="local", dry_run=True)["ok"] is True
    assert mcp_server.run_time_series_analysis(str(bars_cfg), executor="local", dry_run=True)["ok"] is True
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
        mp.setattr(
            subprocess, "run",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("subprocess.run called at MCP guard")),
        )
        _assert_rejected(mcp_server.run_single_factor_analysis(str(disabled_daily), executor="colab"))
        _assert_rejected(mcp_server.run_time_series_analysis(str(disabled_bars), remote_dir=str(remote_dir)))
        for bad_cfg in ("", str(tmp_path / "missing.json"), str(sym_cfg), str(bad_ext)):
            _assert_rejected(mcp_server.run_single_factor_analysis(bad_cfg, executor="colab"), expected_code="security_audit_failed")
            _assert_rejected(mcp_server.run_time_series_analysis(bad_cfg, wait_sec=1), expected_code="security_audit_failed")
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
                    ("run_single_factor_analysis", {"config_path": str(daily_cfg), "remote_dir": str(remote_dir)}),
                    ("run_time_series_analysis", {"config_path": str(bars_cfg), "wait_sec": 1}),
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
                    "run_single_factor_analysis", {"config_path": str(daily_cfg), "executor": "local", "dry_run": True},
                )
                assert local_res.isError is False
                assert local_res.structuredContent["ok"] is True
                assert local_res.structuredContent["dry_run"] is True

    asyncio.run(verify_with_env({"ALPHAKILN_DISABLE_REMOTE": "1"}))
    asyncio.run(verify_with_env({"ALPHAKILN_CONFIG": str(policy_toml)}))
    assert not remote_dir.exists()
