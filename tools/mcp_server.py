"""Local stdio tools for offline factor research."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from collections.abc import Callable
from typing import Any, Literal

INSTALL = "python3 -m pip install '.[mcp]' (from a local checkout) or python3 -m pip install 'alphakiln[mcp]'"


def _run(command: str, *flags: str, **options: str | bool | int | None) -> dict[str, Any]:
    # A separate process also isolates logging from native libraries and trusted factor modules.
    argv = [sys.executable, "-B", "-m", "tools.demo_cli", command, *flags]
    for name, value in options.items():
        option = "--" + name.replace("_", "-")
        if value is True:
            argv.append(option)
        elif value is not None and value is not False:
            argv.append(f"{option}={value}")
    try:
        process = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, check=False)
        result = json.loads(process.stdout)
        if isinstance(result, dict) and result.get("exit_code") == process.returncode:
            return result
    except (OSError, ValueError):
        pass
    return {"ok": False, "exit_code": 1, "error": {
        "code": "cli_execution_failed",
        "message": f"{command} did not return a valid CLI response.",
        "fix": f"Run alphakiln {command} directly and inspect stderr.",
        "retryable": False,
    }}


def run_daily_demo(output_dir: str | None = None, overwrite: bool = False,
                   dry_run: bool = False, compact: bool = False) -> dict[str, Any]:
    """Evaluate fictional daily prices. Use dry_run to check the output plan."""
    return _run("daily-demo", output_dir=output_dir, overwrite=overwrite, dry_run=dry_run, compact=compact)


def run_bar_demo(output_dir: str | None = None, overwrite: bool = False,
                 dry_run: bool = False, compact: bool = False) -> dict[str, Any]:
    """Evaluate fictional minute Bars and write a local results database."""
    return _run("bar-demo", output_dir=output_dir, overwrite=overwrite, dry_run=dry_run, compact=compact)


_UNSET = object()


def _remote_guard_error(config_path: Any = _UNSET) -> dict[str, Any] | None:
    from tools.agent_harness.handlers.remote import _audit_explicit_input_file
    from tools.remote.backend import ensure_remote_enabled
    from tools.remote.contracts import RemoteDisabledError, RemoteExecutionError, SecurityAuditError

    fix = "Unset ALPHAKILN_DISABLE_REMOTE (or remove remote.disabled / disable_remote from configuration) or use executor='local'."
    try:
        ensure_remote_enabled()
        if config_path is not _UNSET:
            audited_cfg = _audit_explicit_input_file(
                config_path, allowed_exts={".json", ".yaml", ".yml"}, label="config", base_dirs=(Path.cwd(),),
            )
            ensure_remote_enabled(config=audited_cfg)
    except RemoteDisabledError as exc:
        return {
            "ok": False,
            "exit_code": 2,
            "error": {
                "code": exc.code,
                "message": str(exc),
                "fix": fix,
                "retryable": False,
            },
            "next_actions": [fix],
        }
    except SecurityAuditError as exc:
        sec_fix = "Remove disallowed or sensitive files from the source workspace before submitting."
        return {
            "ok": False,
            "exit_code": 2,
            "error": {
                "code": "security_audit_failed",
                "message": str(exc),
                "fix": sec_fix,
                "retryable": False,
            },
            "next_actions": [sec_fix],
        }
    except (RemoteExecutionError, ValueError, OSError) as exc:
        cfg_fix = "Fix or remove the invalid ALPHAKILN_DISABLE_REMOTE / ALPHAKILN_CONFIG / remote configuration."
        return {
            "ok": False,
            "exit_code": 2,
            "error": {
                "code": "remote_config_invalid",
                "message": str(exc),
                "fix": cfg_fix,
                "retryable": False,
            },
            "next_actions": [cfg_fix],
        }
    return None


def _remote_cli_args(
    executor: Literal["local", "colab"], remote_dir: str | None, wait_sec: int,
) -> tuple[tuple[str, ...], dict[str, str | bool | int | None]]:
    if executor == "local" and remote_dir is None and wait_sec == 0:
        return (), {}
    flags = ("--wait",) if wait_sec > 0 else ("--no-wait",)
    opts: dict[str, str | bool | int | None] = {"executor": executor, "remote_dir": remote_dir}
    if wait_sec != 0:
        opts["wait_sec"] = wait_sec
    return flags, opts


def run_single_factor_analysis(
    config_path: str, output_dir: str | None = None,
    overwrite: bool = False, dry_run: bool = False, compact: bool = False,
    executor: Literal["local", "colab"] = "local",
    remote_dir: str | None = None, wait_sec: int = 0,
) -> dict[str, Any]:
    """Evaluate local daily prices or submit to Colab. Execution imports Python code from the trusted local config."""
    if executor == "colab" or remote_dir is not None or wait_sec != 0:
        if (blocked := _remote_guard_error(config_path)) is not None:
            return blocked
    flags, remote_opts = _remote_cli_args(executor, remote_dir, wait_sec)
    return _run(
        "single-factor-analysis", *flags, config=config_path, output_dir=output_dir,
        overwrite=overwrite, dry_run=dry_run, compact=compact, **remote_opts,
    )


def run_time_series_analysis(
    config_path: str, output_root: str | None = None, results_db: str | None = None,
    diagnostics_report: bool = True, overwrite: bool = False, dry_run: bool = False,
    executor: Literal["local", "colab"] = "local",
    remote_dir: str | None = None, wait_sec: int = 0,
) -> dict[str, Any]:
    """Evaluate local Bar data or submit to Colab. An explicit results_db requests ingestion into that database."""
    if executor == "colab" or remote_dir is not None or wait_sec != 0:
        if (blocked := _remote_guard_error(config_path)) is not None:
            return blocked
    diagnostics = "--diagnostics-report" if diagnostics_report else "--no-diagnostics-report"
    flags, remote_opts = _remote_cli_args(executor, remote_dir, wait_sec)
    return _run(
        "time-series-analysis", diagnostics, *flags, config=config_path, output_root=output_root,
        results_db=results_db, overwrite=overwrite, dry_run=dry_run, **remote_opts,
    )


def get_remote_job_status(job_id: str, remote_dir: str | None = None) -> dict[str, Any]:
    """Read the status of an asynchronous remote Colab job without blocking."""
    if (blocked := _remote_guard_error()) is not None:
        return blocked
    return _run("remote", "status", job_id, remote_dir=remote_dir)


def collect_remote_job(job_id: str, remote_dir: str | None = None) -> dict[str, Any]:
    """Verify and import artifacts from a completed remote Colab job."""
    if (blocked := _remote_guard_error()) is not None:
        return blocked
    return _run("remote", "collect", job_id, remote_dir=remote_dir)


def cancel_remote_job(job_id: str, remote_dir: str | None = None) -> dict[str, Any]:
    """Cancel a pending or running remote Colab job."""
    if (blocked := _remote_guard_error()) is not None:
        return blocked
    return _run("remote", "cancel", job_id, remote_dir=remote_dir)


def read_bar_evaluations(results_db: str, factor_name: str | None = None, limit: int = 20) -> dict[str, Any]:
    """Read up to limit latest runs from a local evaluation database, optionally by recorded factor ID."""
    return _run("read-bar-evaluations", results_db=results_db, factor_name=factor_name, limit=limit)


def run_factor_synthesis_demo(method: str = "weighted_sum", output_dir: str | None = None,
                              overwrite: bool = False, dry_run: bool = False,
                              compact: bool = False) -> dict[str, Any]:
    """Combine fictional features using the installed synthesis pipeline."""
    return _run("factor-synthesis-demo", method=method, output_dir=output_dir, overwrite=overwrite,
                dry_run=dry_run, compact=compact)


def run_import_demo(output_dir: str | None = None, overwrite: bool = False,
                    dry_run: bool = False, compact: bool = False) -> dict[str, Any]:
    """Import declarative crypto sample bars into an isolated DuckDB market store."""
    return _run("import-demo", output_dir=output_dir, overwrite=overwrite, dry_run=dry_run, compact=compact)


def run_mining_demo(output_dir: str | None = None, overwrite: bool = False,
                    dry_run: bool = False, compact: bool = False) -> dict[str, Any]:
    """Run offline symbolic factor search, compile FactorBase, and verify causality."""
    return _run("mining-demo", output_dir=output_dir, overwrite=overwrite, dry_run=dry_run, compact=compact)


def run_backtest_demo(output_dir: str | None = None, overwrite: bool = False,
                      dry_run: bool = False, compact: bool = False) -> dict[str, Any]:
    """Run a deterministic local VectorBT portfolio backtest on synthetic data."""
    return _run("backtest-demo", output_dir=output_dir, overwrite=overwrite, dry_run=dry_run, compact=compact)


def _wrap_call_tool_error_handler(server: Any) -> None:
    """Propagate ok=False to MCP protocol CallToolResult.isError across mcp>=1.13,<2."""
    lowlevel = getattr(server, "_mcp_server", None)
    handlers = getattr(lowlevel, "request_handlers", None)
    if not isinstance(handlers, dict):
        return
    from mcp.types import CallToolRequest, CallToolResult, ServerResult

    existing = handlers.get(CallToolRequest)
    if existing is None or getattr(existing, "_jq_error_wrapped", False):
        return

    async def handle_call_tool(req: Any) -> Any:
        server_result = await existing(req)
        root = getattr(server_result, "root", None)
        if (
            isinstance(root, CallToolResult)
            and isinstance(root.structuredContent, dict)
            and root.structuredContent.get("ok") is False
            and not root.isError
        ):
            return ServerResult(root.model_copy(update={"isError": True}))
        return server_result

    handle_call_tool._jq_error_wrapped = True
    handlers[CallToolRequest] = handle_call_tool


def _register_tools(server: Any, annotate: Callable[..., Any]) -> None:
    read_only_tools = {read_bar_evaluations, get_remote_job_status}
    for tool in (run_daily_demo, run_bar_demo, run_import_demo, run_mining_demo,
                 run_factor_synthesis_demo, run_backtest_demo,
                 run_single_factor_analysis, run_time_series_analysis, read_bar_evaluations,
                 get_remote_job_status, collect_remote_job, cancel_remote_job):
        server.add_tool(
            tool,
            annotations=annotate(readOnlyHint=tool in read_only_tools, destructiveHint=False, openWorldHint=False),
        )
    _wrap_call_tool_error_handler(server)


def main() -> int:
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError:
        print(f"The alphakiln MCP server requires the [mcp] extra. Run {INSTALL}", file=sys.stderr)
        return 1
    server = FastMCP("alphakiln")
    _register_tools(server, ToolAnnotations)
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
