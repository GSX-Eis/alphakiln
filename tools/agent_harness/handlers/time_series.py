"""Handle Bar evaluation and read-only evaluation queries."""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from tools.agent_harness import _json_io, runner
from tools.agent_harness.runner import HarnessResult

logger = logging.getLogger(__name__)
_WORKSPACE_PREFIX = "@workspace/"
_TS_ROUTE_KEYS = frozenset({
    "bars_csv", "time_series_analysis", "continuous_futures",
    "slot", "slot_id", "slot_config", "factor_store_root", "market_db",
})


def _is_ts_config_payload(raw_config: Any) -> bool:
    return isinstance(raw_config, dict) and (
        bool(raw_config.keys() & _TS_ROUTE_KEYS)
        or raw_config.get("analysis_mode") == "time_series"
    )


def _bar_artifact_paths(evaluation_dir: Path, diagnostics_report: bool) -> set[Path]:
    from backtest_and_analysis.time_series.artifacts import (
        DIAGNOSTICS_CSV, DIAGNOSTICS_MARKDOWN, LEGACY_EVALUATION_SIDECAR,
    )

    # Reserve the retired name so auxiliary outputs cannot recreate a sidecar.
    names = ("summary.json", "per_bar_labels.csv", "ic_by_horizon.csv", "quantile_stats.csv",
             LEGACY_EVALUATION_SIDECAR)
    if diagnostics_report:
        names += (DIAGNOSTICS_CSV, DIAGNOSTICS_MARKDOWN)
    return {evaluation_dir / name for name in names}


def _validate_bar_output_paths(db_path: Path, output_dir: Path, json_out: str,
                               evaluation_dir: Path | None = None, *, diagnostics_report: bool = False,
                               database_label: str = "results_db") -> None:
    from backtest_and_analysis.bar_evaluation import BarEvaluationPreconditionError

    targets = [output_dir / "summary.json", output_dir / "config/resolved.json",
               output_dir / "output_bindings.json"]
    if output_dir.parent.name == "attempts":
        targets.append(output_dir.parent.parent / "summary.json")
    if json_out:
        targets.append(Path(json_out).expanduser())
    if evaluation_dir is not None:
        targets.extend(_bar_artifact_paths(evaluation_dir, diagnostics_report))
    db_path = db_path.resolve()
    for target in targets:
        target = target.resolve()
        if (db_path == target or db_path in target.parents or target in db_path.parents
                or (db_path.exists() and target.exists() and db_path.samefile(target))):
            raise BarEvaluationPreconditionError(
                f"{database_label} path overlaps an output path: {db_path} / {target}")


def _resolve_workspace_prefix(raw_path: str, *, workspace_root: Path | None = None) -> Path | None:
    """Resolve '@workspace/<rel>' without dereferencing leaf symlinks, rejecting path traversal."""
    if not (raw_path == "@workspace" or raw_path.startswith(_WORKSPACE_PREFIX)):
        return None
    ws_root = Path(workspace_root if workspace_root is not None else runner.REPO_ROOT).expanduser().resolve()
    rel = raw_path[len(_WORKSPACE_PREFIX):] if raw_path.startswith(_WORKSPACE_PREFIX) else ""
    if "\x00" in rel or "\\" in rel or Path(rel).is_absolute() or rel.startswith("~") or ".." in rel.split("/"):
        raise ValueError(f"Path traversal rejected for @workspace/ reference: {raw_path!r}")
    candidate = ws_root / rel if rel else ws_root
    if not candidate.resolve().is_relative_to(ws_root):
        raise ValueError(f"Path escapes workspace root: {raw_path!r}")
    return candidate


def _resolve_config_path_value(
    raw_value: str,
    *,
    config_dir: Path | None = None,
    workspace_root: Path | None = None,
    field_name: str = "path",
) -> str:
    raw = raw_value.strip()
    if (ws_candidate := _resolve_workspace_prefix(raw, workspace_root=workspace_root)) is not None:
        return str(ws_candidate.resolve())
    expanded = Path(raw).expanduser()
    if raw.startswith("~") or expanded.is_absolute():
        return str(expanded.resolve())
    if config_dir is not None:
        resolved_cfg_dir = Path(config_dir).expanduser().resolve()
        cfg_candidate = (resolved_cfg_dir / expanded).resolve()
        if cfg_candidate.exists():
            return str(cfg_candidate)
        cwd_candidate = (Path.cwd() / expanded).resolve()
        if cwd_candidate.exists():
            logger.warning(
                "Config field %s=%r not found under config_dir %s; falling back to CWD path %s",
                field_name, raw, resolved_cfg_dir, cwd_candidate,
            )
            return str(cwd_candidate)
        return str(cfg_candidate)
    return str(expanded.resolve())


def _resolve_public_config_paths(
    config: Dict[str, Any],
    *,
    config_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> None:
    """Resolve Bar config file paths relative to config_dir (with CWD fallback) and @workspace/."""
    for name in (
        "bars_csv", "factors_csv", "factor_file", "slot_db", "duckdb_path",
        "factor_store_root", "slot_base_dir", "slot", "slot_config",
        "calendar_overrides_path",
    ):
        value = config.get(name)
        if (isinstance(value, str) and value.strip()
                and not (name in ("slot", "slot_config") and value.strip() == "jq_ashare_local")):
            config[name] = _resolve_config_path_value(
                value, config_dir=config_dir, workspace_root=workspace_root, field_name=name,
            )
    raw_slot_base = config.get("slot_base_dir")
    if (any(isinstance(config.get(name), dict) for name in ("slot", "slot_config"))
            and not (isinstance(raw_slot_base, str) and raw_slot_base.strip())):
        fallback_base = Path(config_dir).expanduser().resolve() if config_dir is not None else Path.cwd().resolve()
        config["slot_base_dir"] = str(fallback_base)
    continuous = config.get("continuous_futures")
    if isinstance(continuous, dict):
        db = continuous.get("db")
        if isinstance(db, str) and db.strip():
            continuous["db"] = _resolve_config_path_value(
                db, config_dir=config_dir, workspace_root=workspace_root, field_name="continuous_futures.db",
            )


def _path_writable_or_creatable(path: Path) -> bool:
    """Return True if path is a writable directory or its nearest existing ancestor is."""
    if os.path.lexists(path):
        return path.is_dir() and os.access(path, os.W_OK | os.X_OK)
    for ancestor in path.parents:
        if os.path.lexists(ancestor):
            return ancestor.is_dir() and os.access(ancestor, os.W_OK | os.X_OK)
    return False


def _can_use_isolated_root(candidate: Path) -> bool:
    return (
        _path_writable_or_creatable(candidate)
        and _path_writable_or_creatable(candidate / "agent_harness")
    )


def _isolated_output_side_root(raw_output_dir: str) -> Path:
    """Keep Harness attempt/tmp/cache metadata on the explicit --output-dir side."""
    target = Path(raw_output_dir).expanduser().resolve()
    if not target.name or target.parent == target:
        fallback = Path(tempfile.gettempdir()).resolve() / "agent_harness_isolated"
        if _can_use_isolated_root(fallback):
            return fallback
        raise ValueError(f"Cannot isolate harness metadata for --output-dir {raw_output_dir!r}")
    sibling = target.parent / f".{target.name}.harness"
    if _can_use_isolated_root(sibling):
        return sibling
    if target.is_dir() and os.access(target, os.W_OK | os.X_OK):
        nested = target / ".harness"
        if _can_use_isolated_root(nested):
            return nested
    raise ValueError(f"Cannot isolate harness metadata for --output-dir {raw_output_dir!r}: no writable metadata path")


def _resolve_ts_output_root(
    args: argparse.Namespace, *, public_output: ExitStack | None = None,
) -> tuple[Path, Path | None, Exception | None]:
    isolated_task_root: Path | None = None
    if (
        getattr(args, "output_dir", None)
        and not getattr(args, "output_root", "")
        and not os.environ.get("ALPHAKILN_OUTPUTS_DIR")
        and (public_output is not None or not runner._is_external_workspace())
    ):
        try:
            isolated_task_root = _isolated_output_side_root(args.output_dir)
        except (OSError, ValueError, RuntimeError) as exc:
            return Path(tempfile.gettempdir()).resolve() / "agent_harness_isolated" / "agent_harness", None, exc
        return isolated_task_root / "agent_harness", isolated_task_root, None
    explicit_or_env_root = getattr(args, "output_root", "") or (
        "" if os.environ.get("ALPHAKILN_OUTPUTS_DIR") else getattr(args, "_default_public_output_root", "")
    )
    return runner._resolve_args_output_root(explicit_or_env_root), None, None


def _resolve_ts_cli_base(*, public_output: ExitStack | None = None) -> Path:
    """Resolve explicit TS CLI path flags relative to CWD, keeping REPO_ROOT override when external."""
    cwd = Path.cwd().resolve()
    repo_root = Path(runner.REPO_ROOT).resolve()
    if public_output is not None or runner._is_external_workspace() or cwd.is_relative_to(repo_root):
        return cwd
    return runner._workspace_root()


def _resolve_ts_cli_path(raw_path: str, *, public_output: ExitStack | None = None) -> Path:
    candidate = Path(str(raw_path or "")).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (_resolve_ts_cli_base(public_output=public_output) / candidate).resolve()


def _build_ts_effective_config(
    args: argparse.Namespace,
    *,
    public_output: ExitStack | None = None,
    preloaded_config: Mapping[str, Any] | None = None,
) -> tuple[Path | None, Dict[str, Any], Exception | None, Dict[str, Any]]:
    from tools.agent_harness.time_series_analysis import _flatten_ts_config_payload, load_config
    from utils.causal_gate_window import GateWindowError, resolve_gate_window
    config_error = None
    config_path = (
        _resolve_ts_cli_path(args.config, public_output=public_output)
        if getattr(args, "config", "") else None
    )
    try:
        if preloaded_config is not None:
            config = _flatten_ts_config_payload(deepcopy(dict(preloaded_config)))
        else:
            config = load_config(config_path) if config_path is not None else {}
    except GateWindowError:
        raise
    except Exception as exc:
        config, config_error = {}, exc
    key = "causal_gate_window_years"
    years = resolve_gate_window(config, getattr(args, key, None))
    settings = config.get("analysis_settings")
    if isinstance(settings, Mapping) and key in settings:
        config["analysis_settings"] = {k: v for k, v in settings.items() if k != key}
    if years is not None:
        config[key] = years
    for name in ("bars_csv", "factors_csv", "analysis_mode", "view", "calendar",
                 "entry_offset_bars", "n_quantiles", "slot", "slot_id", "market_db"):
        value = getattr(args, name, None)
        if value is not None:
            if name in ("bars_csv", "factors_csv") and isinstance(value, str) and value.strip():
                val_s = value.strip()
                config[name] = (
                    val_s if (val_s == "@workspace" or val_s.startswith(_WORKSPACE_PREFIX))
                    else str(Path(val_s).expanduser().resolve())
                )
            else:
                config[name] = value
    if getattr(args, "factor", None):
        config["factor_file"] = str(_resolve_ts_cli_path(args.factor, public_output=public_output))
    if getattr(args, "factor_class", None):
        config["factor_class"] = args.factor_class
    if getattr(args, "causal_gate_policy", None) is not None:
        config["causal_gate_policy"] = args.causal_gate_policy
    cli_slot = getattr(args, "slot", None)
    if cli_slot is not None:
        config.pop("slot_config", None)
        if cli_slot and cli_slot != "jq_ashare_local":
            config["slot"] = str(Path(cli_slot).expanduser().resolve())
    guard_config = config
    if config_error is not None and config_path is not None:
        try:
            guard_config = _json_io._safe_read_json(config_path)
        except (OSError, ValueError, TypeError):
            pass
    return config_path, config, config_error, guard_config


def _resolve_ts_explicit_destination(
    args: argparse.Namespace, guard_config: Dict[str, Any], destination: Path,
    harness_summary_dirs: set[Path], *, public_output: ExitStack | None = None,
    enforce_overwrite: bool | None = None,
) -> tuple[Path | None, Path]:
    from backtest_and_analysis.time_series.artifacts import validate_evaluation_output_dir

    requested_destination = None
    if getattr(args, "output_dir", None):
        requested_destination = Path(args.output_dir).expanduser()
    elif guard_config.get("output_dir"):
        requested_destination = (
            Path(guard_config["output_dir"]).expanduser() if public_output is not None
            else runner._resolve_repo_relative_path(guard_config["output_dir"])
        )
    if requested_destination is not None:
        check_symlink_and_overwrite = (public_output is not None) if enforce_overwrite is None else enforce_overwrite
        if check_symlink_and_overwrite:
            from utils.local_outputs import check_output_directory

            requested_destination = check_output_directory(
                requested_destination, overwrite=getattr(args, 'overwrite', False))
        elif requested_destination.is_symlink():
            raise ValueError(f"Output directory must not be a symlink: {requested_destination}")
        requested_destination = requested_destination.resolve()
    guarded_destination = requested_destination or destination
    if guarded_destination in harness_summary_dirs:
        guarded_destination = destination
    validate_evaluation_output_dir(guarded_destination)
    return requested_destination, guarded_destination


def _resolve_ts_results_db(
    args: argparse.Namespace, guard_config: Dict[str, Any], output_dir: Path,
    guarded_destination: Path, *, diagnostics_requested: bool, public_output: ExitStack | None = None,
) -> tuple[Any, Any, Path | None]:
    cli_results_db = getattr(args, "results_db", None)
    raw_db = cli_results_db if cli_results_db is not None else guard_config.get("results_db")
    guarded_db = None
    if isinstance(raw_db, str) and raw_db.strip():
        guarded_db = (
            Path(raw_db).expanduser().resolve()
            if cli_results_db is not None or public_output is not None
            else runner._resolve_repo_relative_path(raw_db)
        )
    if guarded_db is not None:
        _validate_bar_output_paths(
            guarded_db, output_dir, getattr(args, "json_out", ""), guarded_destination,
            diagnostics_report=diagnostics_requested,
        )
    return raw_db, cli_results_db, guarded_db


def _finalize_ts_config_and_results_db(
    args: argparse.Namespace, config: Dict[str, Any], raw_db: Any, cli_results_db: Any, guarded_db: Path | None,
) -> Path | None:
    from backtest_and_analysis.bar_evaluation import BarEvaluationPreconditionError
    from backtest_and_analysis.bar_evaluation.validation import _validate_db_target_path

    config.pop("results_db", None)
    if raw_db is not None and guarded_db is None:
        option = "--results-db" if cli_results_db is not None else "config results_db"
        raise BarEvaluationPreconditionError(f"{option} must be a nonempty path")
    results_db_path = _validate_db_target_path(guarded_db) if guarded_db is not None else None
    source_db = config.get("slot_db", config.get("duckdb_path"))
    if (results_db_path is not None and isinstance(source_db, str)
            and any(config.get(key) is not None for key in ("slot", "slot_id", "slot_config", "factor_store_root"))):
        source = runner._resolve_repo_relative_path(source_db)
        if source == results_db_path or (source.is_file() and results_db_path.is_file() and source.samefile(results_db_path)):
            raise BarEvaluationPreconditionError("results_db must differ from the Slot source database")
    if getattr(args, "horizons", None) is not None:
        config["horizons"] = [int(h.strip()) for h in args.horizons.split(",")]
    if getattr(args, "calendar", None) is not None:
        config.pop("calendar_by_instrument", None)
    if (diag_override := getattr(args, "diagnostics_report", None)) is not None:
        config["diagnostics_report"] = diag_override
    return results_db_path


def _handle_time_series_analysis(
    args: argparse.Namespace, *, public_output: ExitStack | None = None,
    write_dry_run: bool = True,
) -> HarnessResult:
    if public_output is None:
        from tools.agent_harness.handlers import remote

        if (remote_res := remote.maybe_dispatch_remote(args)) is not None:
            return remote_res
    from backtest_and_analysis.time_series.artifacts import (
        DIAGNOSTICS_CSV, DIAGNOSTICS_MARKDOWN,
    )
    from backtest_and_analysis.time_series.contracts import sha256_file
    from tools.agent_harness.result_content import validate_bar_content
    from tools.agent_harness.time_series_analysis import (
        BarEvaluationStoreFailure, resolve_slot_request, revoke_evaluation_completion,
    )
    from backtest_and_analysis.bar_evaluation import (
        BarEvaluationPreconditionError,
        ingest_evaluation,
    )
    from utils.local_outputs import check_output_directory
    from utils.output_paths import execution_environment

    action = args.command
    output_root, isolated_task_root, isolated_resolve_error = _resolve_ts_output_root(
        args, public_output=public_output,
    )
    output_dir = runner._output_dir("time-series-analysis", output_root, args.run_id)
    harness_summary_dirs = {output_dir.resolve()}
    if output_dir.parent.name == "attempts":
        harness_summary_dirs.add(output_dir.parent.parent.resolve())
    destination = output_dir / "evaluation"
    command = [sys.executable, "-m", "tools.agent_harness.time_series_analysis"]
    started_at = runner._utc_now()
    common = dict(action=action, output_dir=output_dir, run_id=args.run_id,
                  started_at=started_at, command=command)
    phase = "preflight"
    guard_reason = "time_series_precondition_failed"
    remote_snap_stack = ExitStack()
    try:
        config_path, config, config_error, guard_config = _build_ts_effective_config(args, public_output=public_output)
        selection = None
        diagnostics_override = getattr(args, 'diagnostics_report', None)
        diagnostics_requested = (guard_config.get('diagnostics_report') is True
                                 if diagnostics_override is None else diagnostics_override)
        if isolated_resolve_error is not None:
            raise isolated_resolve_error
        _resolve_public_config_paths(
            config,
            config_dir=config_path.parent if config_path is not None else None,
        )
        if public_output is not None:
            check_output_directory(output_dir, overwrite=True)
        requested_destination, guarded_destination = _resolve_ts_explicit_destination(
            args, guard_config, destination, harness_summary_dirs, public_output=public_output,
        )

        # A retry can target an artifact published by an earlier attempt.
        if args.json_out:
            json_out = Path(args.json_out).expanduser().resolve()
            protected = (path.resolve() for path in _bar_artifact_paths(
                guarded_destination, diagnostics_report=True))
            if any(path == json_out or path in json_out.parents for path in protected):
                raise ValueError("--json-out must differ from evaluation artifact paths")

        guard_reason = "bar_evaluation_store_precondition_failed"
        raw_db, cli_results_db, guarded_db = _resolve_ts_results_db(
            args, guard_config, output_dir, guarded_destination,
            diagnostics_requested=diagnostics_requested, public_output=public_output,
        )
        if config.get("market_db") is not None and not args.fake_result:
            from utils.market_db import market_db_sidecar_path
            from utils.market_db.identity import slot_market_db_identity
            from slots.research import open_research_slot
            from utils.market_db.research import same_database

            guard_reason = "market_db_precondition_failed"
            if config_error is not None:
                raise config_error
            if any(getattr(args, name, None) for name in ("materialize_only", "mining_only", "use_dynamic", "pool", "factor")):
                raise ValueError("--market-db selects a Slot evaluation over committed market factors")
            frozen, base_dir = resolve_slot_request(config)
            from utils.data_store import _is_remote_strict
            if _is_remote_strict() and config.get("_remote_slot_meta"):
                from tools.agent_harness.time_series_analysis import _materialize_remote_slot_snapshot
                config, frozen, base_dir = _materialize_remote_slot_snapshot(config, frozen, base_dir, remote_snap_stack)
                config["slot_config"] = frozen.as_dict()
            with open_research_slot(
                config["market_db"], frozen, base_dir,
                declared_db=config.get("slot_db", config.get("duckdb_path")),
            ) as (slot, source):
                selection = slot_market_db_identity(slot)
            for protected in (source, market_db_sidecar_path(source)):
                _validate_bar_output_paths(protected, output_dir, args.json_out, guarded_destination,
                                           diagnostics_report=diagnostics_requested, database_label="market_db")
                if guarded_db is not None and same_database(protected, guarded_db):
                    raise ValueError("results_db must differ from the market database and its profile")
            config["market_db_identity"] = selection
        if (public_output is not None and requested_destination is not None and config_error is None
                and not (args.fake_result or args.dry_run)):
            from utils.local_outputs import reserve_output_directory

            guard_reason = "time_series_precondition_failed"
            public_output.enter_context(reserve_output_directory(requested_destination, overwrite=args.overwrite))
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        remote_snap_stack.close()
        # Report path failures on stdout before writing any summary or clearing a marker.
        result = runner._failure_result(**common, mode="preflight",
            reason=guard_reason, exit_code=runner.EXIT_PRECONDITION,
            metrics={"error": str(exc)}, artifacts=[])
        result.error["message"] = str(exc)
        return result
    if args.fake_result and not (public_output is not None and args.dry_run):
        return runner._fake_result(**common, fake_result=args.fake_result, json_out=args.json_out)
    if args.dry_run and public_output is None:
        dry_metrics: Dict[str, Any] = {"planned_config": args.config or ""}
        if config.get("causal_gate_window_years") is not None:
            dry_metrics["causal_gate_window_years"] = config["causal_gate_window_years"]
        if selection is not None:
            dry_metrics["market_db"] = selection
        if getattr(args, "results_db", None) is not None:
            dry_metrics["planned_results_db"] = str(Path(args.results_db).expanduser().resolve())
        return runner._complete_result(runner._success_result(**common, mode="dry_run", reason="dry_run",
            metrics=dry_metrics, artifacts=runner._common_artifacts(output_dir)), args.json_out)

    try:
        if public_output is not None and config_error is not None:
            raise config_error
        # Clear an explicit CLI retry's marker even if config loading itself fails.
        if (args.output_dir or (config_error is None and config.get("output_dir"))) and not args.dry_run:
            destination = guarded_destination
            (destination / "summary.json").unlink(missing_ok=True)
        if config_error is not None:
            raise config_error
        results_db_path = _finalize_ts_config_and_results_db(args, config, raw_db, cli_results_db, guarded_db)
        if args.dry_run:
            from tools.agent_harness.time_series_analysis import evaluate

            plan = evaluate(config, None)
            if config.get("causal_gate_window_years") is not None:
                plan["causal_gate_window_years"] = config["causal_gate_window_years"]
            plan.update(config=str(config_path) if args.config else None,
                        planned_config=args.config,
                        output_dir=str(guarded_destination), output_root=str(output_root),
                        results_db=str(results_db_path) if results_db_path else None,
                        overwrite=args.overwrite, diagnostics_report=diagnostics_requested)
            if selection is not None:
                plan['market_db'] = selection
            if results_db_path is not None:
                plan['planned_results_db'] = str(results_db_path)
            dry_result = runner._success_result(**common, mode='dry_run', reason='dry_run',
                                                metrics=plan, artifacts=[])
            return dry_result if not write_dry_run else runner._complete_result(dry_result, args.json_out)
        output_dir.mkdir(parents=True, exist_ok=True)
        resolved_config = output_dir / "config" / "resolved.json"
        runner._write_json(resolved_config, config)
        command.extend([str(resolved_config), str(destination)])
        phase = "subprocess"
        if isolated_task_root is not None:
            task_root = isolated_task_root
        elif args.output_root or os.environ.get("ALPHAKILN_OUTPUTS_DIR") or public_output is not None:
            task_root = output_root
        else:
            task_root = runner._execution_task_root()
        with execution_environment(output_dir, task_root=task_root) as (environment, leases):
            from utils.file_lock import subprocess_lease_kwargs

            env = runner._subprocess_env(environment)
            proc = subprocess.run(command, cwd=runner._subprocess_cwd(), env=env, **subprocess_lease_kwargs(leases),
                capture_output=True, text=True, timeout=args.timeout_sec, check=False)
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Bar evaluation worker returned invalid JSON (exit {proc.returncode}): "
                               f"{runner._tail(proc.stderr or proc.stdout)}") from exc
        if not payload["ok"]:
            err_details = payload["error"].get("details") if isinstance(payload["error"], dict) else None
            fail_metrics = (
                {"causal_gate": err_details["causal_gate"]}
                if isinstance(err_details, dict) and "causal_gate" in err_details
                else {}
            )
            result = runner._failure_result(**common, mode="subprocess", reason=payload["error"]["code"],
                exit_code=payload["exit_code"], metrics=fail_metrics, artifacts=runner._common_artifacts(output_dir))
            result.error = payload["error"]
        elif proc.returncode != 0:
            raise RuntimeError(f"Bar evaluation worker exited {proc.returncode}: {proc.stderr}")
        else:
            metrics_out = payload["metrics"]
            validate_bar_content(metrics_out)
            if metrics_out["analysis_mode"] != config.get("analysis_mode"):
                raise ValueError("Bar evaluation mode differs from the request")
            horizons = config.get("horizons")
            if horizons is not None and {row["horizon_bars"] for row in metrics_out["ic_by_horizon"]} != set(horizons):
                raise ValueError("Bar evaluation horizons differ from the request")
            expected_files = {
                "evaluation_summary": "summary.json", "per_bar_labels": "per_bar_labels.csv",
                "ic_by_horizon": "ic_by_horizon.csv", "quantile_stats": "quantile_stats.csv",
            }
            if diagnostics_requested:
                expected_files.update(diagnostics_report_csv=DIAGNOSTICS_CSV,
                                      diagnostics_report_markdown=DIAGNOSTICS_MARKDOWN)
            directory = destination.resolve()
            for artifact in payload["artifacts"]:
                kind = artifact["artifact_type"]
                if kind not in expected_files:
                    raise ValueError(f"unexpected or duplicate Bar evaluation artifact: {kind}")
                path = directory / expected_files.pop(kind)
                if (Path(artifact["path"]).resolve() != path or not path.is_file()
                        or sha256_file(path) != artifact.get("sha256")):
                    raise ValueError(f"missing or hash-mismatched Bar evaluation artifact: {kind}")
            if expected_files:
                raise ValueError(f"missing Bar evaluation artifacts: {sorted(expected_files)}")
            published = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            published.pop("config")
            if published != {key: value for key, value in metrics_out.items() if key != "causal_gate"}:
                raise ValueError("Bar worker metrics differ from the published evaluation summary")
            if "causal_gate" in metrics_out:
                from backtest_and_analysis.evaluation.causal_gate import validate_causal_gate_evidence

                validate_causal_gate_evidence(metrics_out["causal_gate"])
            warnings_out: list[str] = []
            gate_report = metrics_out.get("causal_gate")
            if isinstance(gate_report, dict) and gate_report.get("status") == "failed_fallback":
                warnings_out.append(
                    f"Causal fast-path gate fell back to pit_replay for {gate_report.get('factor_name')}: "
                    f"{gate_report.get('failure_reason')}"
                )
            if results_db_path is not None:
                phase = "results_db"
                receipt = ingest_evaluation(
                    results_db_path,
                    evaluation_dir=destination,
                    artifacts=payload["artifacts"],
                    run_id=args.run_id,
                )
                metrics_out["results_db"] = {
                    "path": str(receipt.db_path),
                    "identity_hash": receipt.identity_hash,
                    "status": receipt.status,
                }
            result = runner._success_result(**common, mode="subprocess", metrics=metrics_out,
                artifacts=runner._common_artifacts(output_dir) + payload["artifacts"], warnings=warnings_out)
    except Exception as exc:
        if phase == "results_db":
            failure = BarEvaluationStoreFailure(exc, [destination])
            result = runner._failure_result(
                **common,
                mode="results_db",
                reason=failure.code,
                exit_code=failure.exit_code,
                metrics=failure.details,
                artifacts=runner._common_artifacts(output_dir),
            )
            result.error["message"] = str(failure)
            result.error["details"].update(failure.cleanup)
        else:
            precondition = phase == "preflight" and isinstance(exc, (OSError, ValueError, TypeError, KeyError))
            reason = (
                "bar_evaluation_store_precondition_failed"
                if isinstance(exc, BarEvaluationPreconditionError)
                else ("time_series_precondition_failed" if precondition else "time_series_execution_failed")
            )
            result = runner._failure_result(**common, mode="preflight" if precondition else "subprocess",
                reason=reason,
                exit_code=runner.EXIT_PRECONDITION if precondition else runner.EXIT_EXECUTION,
                metrics={"exception_type": type(exc).__name__, "error": str(exc)},
                artifacts=runner._common_artifacts(output_dir))
            result.error["message"] = str(exc)
    if args.dry_run and not write_dry_run:
        return result
    if not result.ok and phase != "results_db" and not args.dry_run:
        result.error["details"].update(revoke_evaluation_completion([destination]))
    remote_snap_stack.close()
    return runner._complete_result(result, args.json_out)


def _handle_read_bar_evaluations(args: argparse.Namespace, *, public_read: bool = False) -> HarnessResult:
    from backtest_and_analysis.bar_evaluation import (
        BarEvaluationPreconditionError,
        query_bar_evaluations,
    )

    action = "read-bar-evaluations"
    output_dir = runner._output_dir(
        action, runner._resolve_args_output_root(args.output_root), args.run_id
    )
    started_at = runner._utc_now()
    db_path = Path(args.results_db).expanduser().resolve()
    command = [action, "--results-db", str(db_path)]
    slot_id = getattr(args, "slot_id", None)
    if slot_id is not None:
        command.extend(["--slot-id", slot_id])
    artifacts = [] if public_read and (args.dry_run or not args.json_out) else runner._common_artifacts(output_dir)
    common = dict(
        action=action,
        output_dir=output_dir,
        run_id=args.run_id,
        command=command,
        started_at=started_at,
        artifacts=artifacts,
    )
    def finish(result: HarnessResult, json_out: str) -> HarnessResult:
        if public_read and (args.dry_run or not json_out):
            return result
        return runner._complete_result(result, json_out)

    try:
        _validate_bar_output_paths(db_path, output_dir, args.json_out)
    except (OSError, ValueError, TypeError) as exc:
        result = runner._failure_result(**{**common, "artifacts": []}, mode="preflight",
            reason="bar_evaluation_read_precondition_failed", exit_code=runner.EXIT_PRECONDITION,
            metrics={"results_db": str(db_path), "error": str(exc)})
        result.error["message"] = str(exc)
        return result
    if args.fake_result and not (public_read and args.dry_run):
        return runner._fake_result(
            action=action,
            fake_result=args.fake_result,
            output_dir=output_dir,
            run_id=args.run_id,
            started_at=started_at,
            command=command,
            json_out=args.json_out,
        )
    if args.dry_run and not public_read:
        return finish(
            runner._success_result(
                **common,
                mode="dry_run",
                reason="dry_run",
                metrics={"results_db": str(db_path)},
            ),
            json_out=args.json_out,
        )

    try:
        payload = query_bar_evaluations(
            db_path,
            identity_hash=args.identity_hash,
            analysis_mode=args.analysis_mode,
            frequency=args.frequency,
            calendar_id=args.calendar_id,
            slot_id=slot_id,
            start_utc=args.start_utc,
            end_utc=args.end_utc,
            split=args.split,
            calibration_status=args.calibration_status,
            descriptive_stats_usable=args.descriptive_stats_usable,
            significance_interpretation_usable=args.significance_interpretation_usable,
            has_trial_ledger=args.has_trial_ledger,
            factor_name=args.factor_name,
            limit=args.limit,
            offset=args.offset,
            validate_only=public_read and args.dry_run,
        )
        if args.dry_run:
            return runner._success_result(**common, mode="dry_run", reason="dry_run",
                                          metrics={"results_db": str(db_path)})
        return finish(
            runner._success_result(
                **common,
                mode="local",
                metrics={"results_db": str(db_path), **payload},
            ),
            json_out=args.json_out,
        )
    except (BarEvaluationPreconditionError, FileNotFoundError, ValueError) as exc:
        result = runner._failure_result(
            **common,
            mode="preflight",
            reason="bar_evaluation_read_precondition_failed",
            exit_code=runner.EXIT_PRECONDITION,
            metrics={"results_db": str(db_path), "error": str(exc)},
        )
        result.error["message"] = str(exc)
        return finish(result, json_out=args.json_out)
    except Exception as exc:
        result = runner._failure_result(
            **common,
            mode="local",
            reason="bar_evaluation_read_failed",
            exit_code=runner.EXIT_EXECUTION,
            metrics={"results_db": str(db_path), "error": str(exc)},
        )
        result.error["message"] = str(exc)
        return finish(result, json_out=args.json_out)
