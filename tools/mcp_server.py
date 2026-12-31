"""Local stdio tools for offline factor research."""
from __future__ import annotations

import atexit
from collections.abc import Callable, Sequence
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Literal

from utils.causal_gate_window import GateWindowYears

INSTALL = "python3 -m pip install '.[mcp]' (from a local checkout) or python3 -m pip install 'alphakiln[mcp]'"
_UNSET = object()


def _fd2_identity() -> tuple[int, int] | None:
    try:
        st = os.fstat(2)
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


class _WorkerClient:
    """Lazy-started persistent JSON-lines worker with crash recovery and clean shutdown."""

    def __init__(self) -> None:
        self._lock, self._proc, self._next_id, self._stderr_id = threading.Lock(), None, 0, None

    @property
    def pid(self) -> int | None:
        with self._lock:
            return self._proc.pid if (self._proc is not None and self._proc.poll() is None) else None

    def _spawn_locked(self, stderr_id: tuple[int, int] | None = None) -> None:
        self._stderr_id = _fd2_identity() if stderr_id is None else stderr_id
        self._proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "tools._mcp_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            text=True, encoding="utf-8", errors="replace",
        )

    def _close_locked(self, *, graceful: bool = False) -> None:
        proc, self._proc, self._stderr_id = self._proc, None, None
        if proc is None:
            return
        for fn in (lambda: proc.stdin and not proc.stdin.closed and proc.stdin.close(), lambda: graceful and proc.wait(timeout=3.0),
                   lambda: proc.poll() is None and (proc.terminate(), proc.wait(timeout=2.0)), lambda: proc.poll() is None and (proc.kill(), proc.wait(timeout=2.0)),
                   lambda: proc.stdout and not proc.stdout.closed and proc.stdout.close()):
            try: fn()
            except (OSError, subprocess.TimeoutExpired): pass

    def call(self, entrypoint: str, argv: Sequence[str] = ()) -> dict[str, Any]:
        stderr_id = _fd2_identity()
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or (stderr_id is not None and self._stderr_id is not None and stderr_id != self._stderr_id):
                self._close_locked()
                self._spawn_locked(stderr_id)
            self._next_id += 1
            req_id = self._next_id
            line = json.dumps({"id": req_id, "entrypoint": entrypoint, "argv": list(argv), "cwd": os.getcwd(), "env": dict(os.environ)}, ensure_ascii=True) + "\n"
            for attempt in range(2):
                if (proc := self._proc) is None or proc.stdin is None or proc.stdout is None:
                    raise RuntimeError("MCP worker pipes are unavailable.")
                try:
                    proc.stdin.write(line); proc.stdin.flush(); break
                except OSError:
                    self._close_locked()
                    if attempt == 1: raise
                    self._spawn_locked(stderr_id)
            try:
                assert self._proc is not None and self._proc.stdout is not None
                if not (raw_resp := self._proc.stdout.readline()):
                    raise RuntimeError("MCP worker exited before returning a response.")
                resp = json.loads(raw_resp)
                if not isinstance(resp, dict) or resp.get("id") != req_id or not isinstance(resp.get("result"), dict):
                    raise ValueError("Invalid MCP worker response envelope.")
                return resp["result"]
            except (OSError, ValueError, RuntimeError):
                self._close_locked()
                raise

    def shutdown(self) -> None:
        with self._lock:
            self._close_locked(graceful=True)


_WORKER = _WorkerClient()
atexit.register(_WORKER.shutdown)
_worker_pid = lambda: _WORKER.pid  # noqa: E731
_structured_error = lambda exit_code, code, message, fix: {"ok": False, "exit_code": exit_code, "error": {"code": code, "message": message, "fix": fix, "retryable": False}}  # noqa: E731


def _build_cli_argv(command: str, *flags: str, **options: Any) -> list[str]:
    argv = [command, *flags]
    for name, value in options.items():
        option = "--" + name.replace("_", "-")
        if value is True:
            argv.append(option)
        elif isinstance(value, (list, tuple)):
            argv.extend(f"{option}={item}" for item in value)
        elif value is not None and value is not False:
            argv.append(f"{option}={value}")
    return argv


def _call_worker(
    entrypoint: str, argv: Sequence[str] = (), *, command_label: str,
) -> dict[str, Any]:
    try:
        return _WORKER.call(entrypoint, argv)
    except (OSError, ValueError, RuntimeError):
        return _structured_error(
            1, "cli_execution_failed", f"{command_label} did not return a valid CLI response.",
            f"Run alphakiln {command_label} directly and inspect stderr.",
        )


def _run(command: str, *flags: str, **options: str | bool | int | None) -> dict[str, Any]:
    return _call_worker("demo_cli", _build_cli_argv(command, *flags, **options), command_label=command)


def _run_harness(command: str, *flags: str, **options: Any) -> dict[str, Any]:
    return _call_worker("agent_harness", _build_cli_argv(command, *flags, **options), command_label=command)


def run_daily_demo(output_dir: str | None = None, overwrite: bool = False,
                   dry_run: bool = False, compact: bool = False) -> dict[str, Any]:
    """Evaluate fictional daily prices. Use dry_run to check the output plan."""
    return _run("daily-demo", output_dir=output_dir, overwrite=overwrite, dry_run=dry_run, compact=compact)


def run_bar_demo(output_dir: str | None = None, overwrite: bool = False,
                 dry_run: bool = False, compact: bool = False) -> dict[str, Any]:
    """Evaluate fictional minute Bars and write a local results database."""
    return _run("bar-demo", output_dir=output_dir, overwrite=overwrite, dry_run=dry_run, compact=compact)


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


def _wait_sec_error(wait_sec: int) -> dict[str, Any] | None:
    if isinstance(wait_sec, (int, float)) and not isinstance(wait_sec, bool):
        try:
            if wait_sec >= 0 and math.isfinite(wait_sec):
                return None
        except OverflowError:
            pass  # An integer outside the CLI float range is invalid too.
    fix = "Check input paths, configuration and permissions, then run the command again."
    result = _structured_error(2, "invalid_input", "--wait-sec must be a finite number >= 0", fix)
    return {**result, "next_actions": [fix]}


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
    if executor == "colab":
        if (blocked := _remote_guard_error(config_path)) is not None:
            return blocked
    if (error := _wait_sec_error(wait_sec)) is not None:
        return error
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
    if executor == "colab":
        if (blocked := _remote_guard_error(config_path)) is not None:
            return blocked
    if (error := _wait_sec_error(wait_sec)) is not None:
        return error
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


def _norm_nonblank(value: Any) -> Any:
    return None if isinstance(value, str) and not value.strip() else value


def _validate_harness(command: str, payload: dict[str, Any], *, fix: str) -> tuple[Any | None, dict[str, Any] | None]:
    from pydantic import ValidationError
    from tools.agent_harness import contracts

    models = {
        "factor-synthesis": contracts.FactorSynthesisInput,
        "export-strategy": contracts.ExportStrategyInput,
        "market-db": contracts.MarketDbInput,
        "verify-factor-causality": contracts.VerifyFactorCausalityInput,
        "gate-evaluate": contracts.GateEvaluateInput,
    }
    try:
        return models[command].model_validate(payload), None
    except ValidationError as exc:
        _, message = contracts.validation_error_detail(exc)
        return None, _structured_error(2, "invalid_arguments", message, fix)


def run_factor_synthesis(
    config_path: str, output_root: str | None = None, slot_config: str | None = None,
    slot_id: str | None = None, factor_values_store: str | None = None,
    frequency: str | None = None, market_db: str | None = None,
    return_series_output_dir: str | None = None, run_id: str | None = None,
    executor: Literal["local", "colab"] = "local", remote_dir: str | None = None,
    wait: bool = False, confirm_backend: Literal["nautilus"] | None = None,
    confirm_trial: str | None = None, timeout_sec: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the Harness factor-synthesis pipeline from a local JSON or YAML configuration."""
    payload = {
        k: v for k, v in {
            "config": config_path, "output_root": output_root, "slot_config": slot_config,
            "slot_id": slot_id, "factor_values_store": factor_values_store, "frequency": frequency,
            "market_db": market_db, "return_series_output_dir": return_series_output_dir,
            "run_id": run_id, "executor": executor, "remote_dir": remote_dir, "wait": wait,
            "confirm_backend": confirm_backend, "confirm_trial": confirm_trial,
            "timeout_sec": timeout_sec, "dry_run": dry_run,
        }.items() if v is not None
    }
    model, err = _validate_harness("factor-synthesis", payload, fix="Pass valid factor-synthesis arguments.")
    if err is not None:
        return err
    if model.executor == "colab":
        if (blocked := _remote_guard_error(config_path)) is not None:
            return blocked
    run_opts = model.model_dump(exclude_unset=True)
    flags: tuple[str, ...] = ()
    if "wait" in run_opts:
        wait_val = bool(run_opts.pop("wait"))
        flags = ("--wait",) if wait_val else ("--no-wait",)
    return _run_harness("factor-synthesis", *flags, **run_opts)


def export_strategy(
    bundle_dir: str, target: Literal["jq_cloud", "signal_export"], output_dir: str,
    market_db: str | None = None, slot: str | None = None,
    factor_files: list[str] | None = None, requirements: str | None = None,
    target_positions: str | None = None, current_positions: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export an offline deployment candidate from a verified StrategyBundle."""
    from tools.agent_harness.contracts import EXPORT_STRATEGY_FIX

    payload = {
        "bundle_dir": bundle_dir, "target": target, "output_dir": output_dir,
        "market_db": market_db, "slot": slot,
        "factor_file": factor_files, "requirements": requirements,
        "target_positions": target_positions, "current_positions": current_positions,
        "dry_run": dry_run,
    }
    model, err = _validate_harness("export-strategy", payload, fix=EXPORT_STRATEGY_FIX)
    if err is not None:
        if dry_run:
            return {
                "ok": False,
                "exit_code": err["exit_code"],
                "command": "export-strategy",
                "dry_run": True,
                "error": err["error"],
            }
        return err
    return _run_harness("export-strategy", **model.model_dump(exclude_unset=True))


def manage_market_db(
    action: Literal["init", "adopt", "show", "migrate-profile"],
    db_path: str | None = None, profile: str | None = None, market_db: str | None = None,
    output_root: str | None = None, run_id: str | None = None, dry_run: bool = False,
) -> dict[str, Any]:
    """Initialize, adopt, inspect, or migrate a local market DuckDB profile."""
    both_show_selectors = action == "show" and db_path is not None and market_db is not None
    payload: dict[str, Any] = {
        "market_db_action": action,
        "db": db_path if both_show_selectors else _norm_nonblank(db_path),
        "profile": profile if action == "show" else _norm_nonblank(profile),
        "market_db": (market_db if both_show_selectors else _norm_nonblank(market_db)) if action == "show" else market_db,
        "sidecar": action == "adopt",
        **{k: v for k, v in {"output_root": output_root, "run_id": run_id, "dry_run": dry_run}.items() if v is not None},
    }
    model, err = _validate_harness(
        "market-db", payload,
        fix="Use show with exactly one of db_path/market_db, or init/adopt/migrate-profile with non-empty db_path and profile.",
    )
    if err is not None:
        return err
    flags = (model.market_db_action, *(("--sidecar",) if model.sidecar else ()))
    opts = {k: v for k, v in model.model_dump(exclude_unset=True).items() if k not in ("market_db_action", "sidecar")}
    return _run_harness("market-db", *flags, **opts)


def verify_factor_causality(
    config_path: str | None = None, factor_file: str | None = None, factor_class: str | None = None,
    slot: str | None = None, slot_id: str | None = None, slot_db: str | None = None,
    market_db: str | None = None, start_date: str | None = None, end_date: str | None = None,
    frequency: str | None = None, analysis_mode: Literal["time_series", "cross_sectional"] | None = None,
    view: Literal["ETH", "RTH"] | None = None, instruments: str | None = None,
    period_pools_json: str | dict[str, list[str]] | None = None,
    slot_execution_mode: Literal["auto", "vectorized", "incremental", "pit_replay"] | None = None,
    n_truncations: int | None = None, n_pit_samples: int | None = None, seed: int | None = None,
    on_failure: Literal["reject", "fallback"] = "reject",
    output_root: str | None = None, run_id: str | None = None, timeout_sec: int | None = None,
    dry_run: bool = False, no_cache: bool = False,
    causal_gate_window_years: GateWindowYears = None,
) -> dict[str, Any]:
    """Run the automatic causal verification gate (read-only on research inputs)."""
    opts: dict[str, Any] = {
        "factor": factor_file, "factor_class": factor_class, "slot": slot, "slot_id": slot_id,
        "slot_db": slot_db, "market_db": market_db, "start_date": start_date, "end_date": end_date,
        "frequency": frequency, "analysis_mode": analysis_mode, "view": view, "instruments": instruments,
        "period_pools_json": period_pools_json,
        "slot_execution_mode": slot_execution_mode, "n_truncations": n_truncations,
        "n_pit_samples": n_pit_samples, "seed": seed, "on_failure": on_failure,
        "output_root": output_root, "run_id": run_id, "timeout_sec": timeout_sec, "dry_run": dry_run,
        "no_cache": no_cache, "causal_gate_window_years": causal_gate_window_years,
    }
    if period_pools_json is not None:
        from tools.agent_harness import contracts

        try:
            opts["period_pools_json"] = contracts.normalize_period_pools_option(period_pools_json)
        except ValueError as exc:
            return _structured_error(2, "invalid_arguments", str(exc), "Pass valid verify-factor-causality arguments.")
    if config_path is not None:
        from tools.agent_harness import contracts

        try:
            opts = contracts.merge_causality_config(config_path, opts)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return _structured_error(2, "invalid_input", str(exc), "Pass a valid JSON config file.")
    non_null_fields = frozenset({
        "factor", "output_root", "run_id", "view",
        "causal_gate_window_years", "n_truncations", "n_pit_samples", "seed", "timeout_sec", "dry_run", "no_cache",
    })
    payload = {k: v for k, v in opts.items() if not (k in non_null_fields and v is None)}
    model, err = _validate_harness("verify-factor-causality", payload, fix="Pass valid verify-factor-causality arguments.")
    if err is not None:
        return err
    run_opts = model.model_dump(exclude_unset=True)
    run_opts["view"] = model.view
    return _run_harness("verify-factor-causality", **run_opts)


def evaluate_gate(request_path: str | None = None, input_path: str | None = None, output_root: str | None = None, run_id: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Evaluate a read-only gate_request.v1 JSON against daily IC evidence."""
    if request_path is not None and input_path is not None and request_path != input_path:
        return _structured_error(2, "invalid_arguments", "Pass either request_path or input_path, not conflicting values.", "Supply a single gate_request.v1 JSON path.")
    eff = request_path if request_path is not None else input_path
    payload = {
        k: v for k, v in {
            "request": _norm_nonblank(eff), "output_root": output_root, "run_id": run_id, "dry_run": dry_run,
        }.items() if v is not None
    }
    model, err = _validate_harness("gate-evaluate", payload, fix="Supply a gate_request.v1 JSON path.")
    if err is not None:
        return err
    return _run_harness("gate-evaluate", **model.model_dump(exclude_unset=True))


def _wrap_call_tool_error_handler(server: Any) -> None:
    """Propagate ok=False to MCP protocol CallToolResult.isError across mcp>=1.13,<2."""
    lowlevel = getattr(server, "_mcp_server", None)
    handlers = getattr(lowlevel, "request_handlers", None)
    if not isinstance(handlers, dict):
        return
    import mcp.types as mcp_types
    CallToolRequest, CallToolResult, ServerResult = mcp_types.CallToolRequest, mcp_types.CallToolResult, mcp_types.ServerResult
    TextContent = getattr(mcp_types, "TextContent", None)

    existing = handlers.get(CallToolRequest)
    if existing is None or getattr(existing, "_jq_error_wrapped", False):
        return

    async def handle_call_tool(req: Any) -> Any:
        server_result = await existing(req)
        root = getattr(server_result, "root", None)
        if not isinstance(root, CallToolResult):
            return server_result
        if isinstance(root.structuredContent, dict) and root.structuredContent.get("ok") is False and not root.isError:
            return ServerResult(root.model_copy(update={"isError": True}))
        if root.isError and root.structuredContent is None and TextContent is not None:
            msg = next((getattr(c, "text", "") for c in (root.content or ()) if getattr(c, "text", "")), "Invalid MCP tool arguments.")
            err = _structured_error(2, "invalid_arguments", msg, "Pass valid arguments matching the tool input schema.")
            return ServerResult(root.model_copy(update={"isError": True, "structuredContent": err, "content": [TextContent(type="text", text=json.dumps(err))]}))
        return server_result

    handle_call_tool._jq_error_wrapped = True
    handlers[CallToolRequest] = handle_call_tool


def _register_tools(server: Any, annotate: Callable[..., Any]) -> None:
    read_only_tools = {read_bar_evaluations, get_remote_job_status, verify_factor_causality, evaluate_gate}
    for tool in (
        run_daily_demo, run_bar_demo, run_import_demo, run_mining_demo, run_backtest_demo,
        run_single_factor_analysis, run_time_series_analysis, read_bar_evaluations,
        run_factor_synthesis_demo, get_remote_job_status, collect_remote_job, cancel_remote_job,
        run_factor_synthesis, export_strategy, manage_market_db, verify_factor_causality, evaluate_gate,
    ):
        server.add_tool(
            tool, annotations=annotate(readOnlyHint=tool in read_only_tools, destructiveHint=False, openWorldHint=False),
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
    try:
        server.run(transport="stdio")
    finally:
        _WORKER.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
