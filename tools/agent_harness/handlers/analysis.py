"""Handle single-factor analysis, symbolic mining, and alpha realization."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from tools.agent_harness import _json_io, metrics_parsers, run_result, runner
from tools.agent_harness.handlers import time_series
from tools.agent_harness.runner import HarnessResult

_DAILY_UNSUPPORTED_BAR_FLAGS: tuple[tuple[str, str], ...] = (
    ("horizons", "--horizons"),
    ("entry_offset_bars", "--entry-offset-bars"),
    ("n_quantiles", "--n-quantiles"),
    ("output_dir", "--output-dir"),
    ("calendar", "--calendar"),
    ("view", "--view"),
    ("factors_csv", "--factors-csv"),
)


def _validate_daily_single_factor_args(
    args: argparse.Namespace,
) -> tuple[str, list[str], object] | None:
    """Return (message, unsupported_flags, analysis_mode) when legacy daily args are invalid."""
    unsupported_flags = [
        flag for attr, flag in _DAILY_UNSUPPORTED_BAR_FLAGS
        if getattr(args, attr, None) is not None
    ]
    analysis_mode = getattr(args, "analysis_mode", None)
    invalid_mode = analysis_mode is not None and analysis_mode != "cross_sectional"
    if not unsupported_flags and not invalid_mode:
        return None
    reasons: list[str] = []
    if unsupported_flags:
        reasons.append(
            f"Legacy daily single-factor-analysis does not support Bar/Slot options "
            f"{', '.join(unsupported_flags)}; pass --bars-csv, --market-db, --slot, "
            "--slot-id, --analysis-mode time_series, or a Bar/Slot config (or use "
            "time-series-analysis), and use --output-root for daily outputs"
        )
    if invalid_mode:
        reasons.append(
            f"Unsupported --analysis-mode {analysis_mode!r} for single-factor-analysis; "
            "expected 'cross_sectional' or 'time_series'"
        )
    return "; ".join(reasons), unsupported_flags, analysis_mode


def _read_analysis_config(path: Path) -> dict:
    """Read a single-factor analysis YAML (schema-validated) or legacy JSON config."""
    if path.suffix.lower() in {".yaml", ".yml"}:
        from utils.config.schemas.synthesis import SynthesisPipelineConfig, load_synthesis_config_dict

        resolved = path.resolve()
        repo_cfg_root = (runner.REPO_ROOT / "config").resolve()
        cfg_root = repo_cfg_root if resolved.is_relative_to(repo_cfg_root) else None
        return load_synthesis_config_dict(resolved, config_root=cfg_root, schema=SynthesisPipelineConfig)
    return _json_io._safe_read_json(path)


def _is_native_cs_slot_request(args: argparse.Namespace, raw_config: dict | None) -> bool:
    """Return True for explicit cross-sectional daily/slot factor analysis (not Bar/TS eval)."""
    cfg = raw_config if isinstance(raw_config, dict) else {}
    settings = cfg.get("analysis_settings") if isinstance(cfg.get("analysis_settings"), dict) else {}
    cfg_mode = settings.get("analysis_mode") if settings.get("analysis_mode") is not None else cfg.get("analysis_mode")
    merged_keys = cfg.keys() | settings.keys()
    if (args.bars_csv is not None or args.analysis_mode == "time_series"
            or getattr(args, "horizons", None) is not None or getattr(args, "output_dir", None) is not None
            or cfg_mode == "time_series"
            or (merged_keys & {"bars_csv", "time_series_analysis", "continuous_futures", "factor_store_root", "horizons"})):
        return False
    explicit_cs = args.analysis_mode == "cross_sectional" or (args.analysis_mode is None and cfg_mode == "cross_sectional")
    has_slot = any(getattr(args, k, None) is not None for k in ("market_db", "slot", "slot_id")) or bool(merged_keys & {"slot", "slot_config", "slot_id", "market_db"})
    return explicit_cs and has_slot


def _dry_run_inputs(slot, config, run_id, snapshot, *, snapshot_mode: str = "full_sha256"):
    from backtest_and_analysis.analysis_runner.batch_workers import (
        _precalculate_dynamic_pools, parse_dynamic_pool_config,
    )
    from backtest_and_analysis.evaluation.acceptance_binding import database_snapshot, effective_input_metrics
    from utils.session_calendar import CalendarCoverageError

    pools = None
    selected = parse_dynamic_pool_config(config)
    if config.get("use_dynamic_pools") and len(selected) == 1:
        try:
            pools = _precalculate_dynamic_pools({**config, "_slot": slot}, selected)[selected[0]["name"]]
        except CalendarCoverageError:
            # Frequency-only preflights can use defaults outside the Slot calendar.
            pass
    if database_snapshot(slot.bar_feed.connection, snapshot_mode=snapshot_mode) != snapshot:
        raise ValueError("Analysis preflight snapshot changed")
    return effective_input_metrics(run_id, snapshot, pools, config.get("start_date"), config.get("end_date"))


def _handle_single_factor_analysis(args: argparse.Namespace) -> HarnessResult:
    from tools.agent_harness.handlers import remote

    if (remote_res := remote.maybe_dispatch_remote(args)) is not None:
        return remote_res
    raw_config = None
    resolved_config_path = None
    config_read_error: str | None = None
    if args.config:
        resolved_config_path = runner._resolve_repo_relative_path(args.config)
        try:
            raw_config = _read_analysis_config(resolved_config_path)
        except (OSError, ValueError, TypeError) as exc:
            config_read_error = str(exc)
    native_cs_slot = config_read_error is None and _is_native_cs_slot_request(args, raw_config)
    if not native_cs_slot:
        if (getattr(args, "market_db", None) is not None or args.bars_csv is not None
                or args.analysis_mode == "time_series"
                or getattr(args, "slot", None) is not None or getattr(args, "slot_id", None) is not None):
            return time_series._handle_time_series_analysis(args)
        if config_read_error is None and time_series._is_ts_config_payload(raw_config):
            routed_args = argparse.Namespace(**{**vars(args), "config": str(resolved_config_path)})
            return time_series._handle_time_series_analysis(routed_args)
    from tools.agent_harness.result_content import resolve_effective_analysis_config

    action = "single-factor-analysis"
    output_dir = runner._output_dir(
        action, runner._resolve_args_output_root(args.output_root), args.run_id
    )
    started_at = runner._utc_now()
    execution_id = uuid.uuid4().hex
    effective_run_id = args.run_id or output_dir.name
    result_path = output_dir / "attempts" / execution_id / "result.json"
    command = [sys.executable, str(runner.REPO_ROOT / "run_analysis_main.py"),
               "--result-out", str(result_path), "--run-id", effective_run_id,
               "--execution-id", execution_id]
    artifacts = runner._common_artifacts(output_dir) + [{"artifact_type": "execution_result", "path": str(result_path)}]
    artifacts.append({"artifact_type": "analysis_output_dir", "path": str(output_dir)})

    if (daily_err := _validate_daily_single_factor_args(args)) is not None:
        msg, unsupported_flags, analysis_mode = daily_err
        preflight_artifacts = runner._common_artifacts(output_dir) + [
            {"artifact_type": "analysis_output_dir", "path": str(output_dir)}
        ]
        result = runner._failure_result(
            action=action,
            mode="preflight",
            output_dir=output_dir,
            run_id=args.run_id,
            command=command,
            started_at=started_at,
            reason="unsupported_daily_arguments",
            exit_code=runner.EXIT_PRECONDITION,
            metrics={
                "error": msg,
                "failure_reason": "unsupported_daily_arguments",
                "unsupported_flags": unsupported_flags,
                "analysis_mode": analysis_mode,
            },
            artifacts=preflight_artifacts,
            stderr_tail=msg,
        )
        result.error["message"] = msg
        return runner._complete_result(result, json_out=args.json_out)

    if config_read_error is not None:
        preflight_artifacts = runner._common_artifacts(output_dir) + [
            {"artifact_type": "analysis_output_dir", "path": str(output_dir)}
        ]
        result = runner._failure_result(
            action=action,
            mode="preflight",
            output_dir=output_dir,
            run_id=args.run_id,
            command=command,
            started_at=started_at,
            reason="invalid_config",
            exit_code=runner.EXIT_PRECONDITION,
            metrics={"error": config_read_error, "failure_reason": "invalid_config"},
            artifacts=preflight_artifacts,
            stderr_tail=config_read_error,
        )
        result.error["message"] = config_read_error
        return runner._complete_result(result, json_out=args.json_out)

    source_sha256 = None
    is_yaml_config = (
        resolved_config_path is not None
        and resolved_config_path.suffix.lower() in {".yaml", ".yml"}
    )
    effective_config_path = resolved_config_path
    resolved_config_sha256: str | None = None
    default_eval_config: dict | None = None
    if not args.fake_result and not args.dry_run:
        try:
            if args.config:
                source_sha256 = run_result.config_sha256(resolved_config_path)
            else:
                default_paths = run_result.default_evaluation_config_paths(runner.REPO_ROOT)
                source_sha256, default_yaml_payload = run_result.snapshot_config_sha256(default_paths)
                if default_yaml_payload is None:
                    raise ValueError("default evaluation YAML config missing or invalid")
                from backtest_and_analysis import config as evaluation_config_mod

                default_eval_config = evaluation_config_mod._load_evaluation_defaults(
                    default_paths[1],
                    _raw_payload=default_yaml_payload,
                )
        except (OSError, ValueError) as exc:
            return runner._complete_result(runner._failure_result(
                action=action, mode="preflight", output_dir=output_dir, run_id=args.run_id,
                command=command, started_at=started_at, reason="missing_config",
                exit_code=runner.EXIT_PRECONDITION, metrics={"error": str(exc)}, artifacts=artifacts,
            ), json_out=args.json_out)

    raw_pools = raw_config.get("dynamic_pools") if isinstance(raw_config, dict) else None
    single_raw_pool = (
        isinstance(raw_pools, dict)
        and len([p for p in raw_pools.values() if isinstance(p, dict) and p.get("enabled", True)]) == 1
    )
    raw_neu_modes = getattr(args, "neutralization_modes", None)
    parsed_neu_modes = (
        [item.strip() for item in raw_neu_modes.split(",") if item.strip()]
        if raw_neu_modes is not None else None
    )
    effective_raw_config = raw_config
    if native_cs_slot and isinstance(raw_config, dict):
        effective_raw_config = {
            **raw_config,
            "analysis_mode": "cross_sectional",
            **({"slot": args.slot} if getattr(args, "slot", None) is not None else {}),
            **({"slot_id": args.slot_id} if getattr(args, "slot_id", None) is not None else {}),
            **({"market_db": args.market_db} if getattr(args, "market_db", None) is not None else {}),
        }
    try:
        if args.materialize_only and not single_raw_pool:
            from utils.causal_gate_window import resolve_gate_window

            years = resolve_gate_window(effective_raw_config or {}, getattr(args, "causal_gate_window_years", None))
            effective_config = {"causal_gate_window_years": years} if years is not None else {}
        else:
            effective_config = resolve_effective_analysis_config(
                effective_raw_config,
                config_path=resolved_config_path,
                default_config=default_eval_config,
                factor=args.factor,
                pools=args.pool or (),
                use_dynamic=args.use_dynamic,
                materialize_only=args.materialize_only,
                mining_only=args.mining_only,
                causal_gate_policy=getattr(args, "causal_gate_policy", None),
                causal_gate_window_years=getattr(args, "causal_gate_window_years", None),
                neutralization_modes=parsed_neu_modes,
                filter_pools=True,
                parse_pool_filters=native_cs_slot and args.dry_run and single_raw_pool,
            )
    except (OSError, ValueError, TypeError) as exc:
        preflight_artifacts = runner._common_artifacts(output_dir) + [
            {"artifact_type": "analysis_output_dir", "path": str(output_dir)}
        ]
        result = runner._failure_result(
            action=action,
            mode="preflight",
            output_dir=output_dir,
            run_id=args.run_id,
            command=command,
            started_at=started_at,
            reason="invalid_config",
            exit_code=runner.EXIT_PRECONDITION,
            metrics={"error": str(exc), "failure_reason": "invalid_config"},
            artifacts=preflight_artifacts,
            stderr_tail=str(exc),
        )
        result.error["message"] = str(exc)
        return runner._complete_result(result, json_out=args.json_out)

    evaluation_db = None
    if getattr(args, "results_db", None) is not None:
        from backtest_and_analysis.bar_evaluation.validation import _validate_db_target_path

        try:
            requested_db = Path(args.results_db).expanduser().resolve()
            time_series._validate_bar_output_paths(requested_db, output_dir, args.json_out)
            time_series._validate_bar_output_paths(requested_db, result_path.parent, args.json_out,
                                                   result_path.parent / "bar-evaluations")
            if requested_db.is_relative_to(result_path.parent):
                raise ValueError("results_db must differ from bound analysis output paths")
            if args.materialize_only or args.mining_only or effective_config.get("materialize_only") or effective_config.get("mining_only"):
                raise ValueError("--results-db requires a full daily analysis")
            evaluation_db = _validate_db_target_path(args.results_db)
            database = effective_config.get("database", effective_config)
            source_path = database.get("duckdb_path") if isinstance(database, dict) else None
            if isinstance(source_path, str) and source_path:
                source = runner._resolve_repo_relative_path(source_path)
                if source == evaluation_db or (source.is_file() and evaluation_db.is_file()
                                                 and source.samefile(evaluation_db)):
                    raise ValueError("results_db must differ from the input database")
            command.extend(["--bar-results-db", str(evaluation_db)])
        except (OSError, ValueError, TypeError) as exc:
            result = runner._failure_result(
                action=action, mode="preflight", output_dir=output_dir, run_id=args.run_id,
                command=command, started_at=started_at, reason="bar_evaluation_store_precondition_failed",
                exit_code=runner.EXIT_PRECONDITION, metrics={"error": str(exc)}, artifacts=[],
            )
            result.error["message"] = str(exc)
            return result

    if not args.fake_result and not args.dry_run and is_yaml_config and raw_config is not None:
        from tools.agent_harness.handlers.synthesis import _freeze_yaml_config_snapshot

        frozen_payload = dict(raw_config)
        settings_block = frozen_payload.get("analysis_settings")
        if isinstance(settings_block, dict) and isinstance(settings_block.get("factor_dir"), str):
            fdir = Path(settings_block["factor_dir"]).expanduser()
            if not fdir.is_absolute():
                repo_cfg_root = (runner.REPO_ROOT / "config").resolve()
                in_repo_cfg = (
                    resolved_config_path is not None
                    and resolved_config_path.resolve().is_relative_to(repo_cfg_root)
                )
                base_dir = runner.REPO_ROOT if in_repo_cfg else runner._subprocess_cwd()
                frozen_payload["analysis_settings"] = {
                    **settings_block,
                    "factor_dir": str((base_dir / fdir).resolve()),
                }
        effective_config_path, resolved_config_sha256 = _freeze_yaml_config_snapshot(
            frozen_payload, result_path.parent / "config" / "resolved_config.json"
        )
        raw_config = frozen_payload
        source_sha256 = resolved_config_sha256

    if args.config:
        if resolved_config_sha256 is not None:
            command.extend(["--config", str(effective_config_path)])
        else:
            command.extend([
                "--config",
                str(resolved_config_path) if runner._is_external_workspace() else args.config,
            ])
    dry_inputs = {}
    native_slot_meta: dict[str, Any] | None = None
    if native_cs_slot:
        raw_dict = raw_config if isinstance(raw_config, dict) else {}
        cfg_dict = {**raw_dict, **(raw_dict["analysis_settings"] if isinstance(raw_dict.get("analysis_settings"), dict) else {})}
        slot_arg = getattr(args, "slot", None) or cfg_dict.get("slot_config") or cfg_dict.get("slot")
        slot_id = getattr(args, "slot_id", None) or cfg_dict.get("slot_id")
        market_db = getattr(args, "market_db", None) or cfg_dict.get("market_db")
        slot_db = cfg_dict.get("slot_db") or (cfg_dict.get("database", {}).get("duckdb_path") if isinstance(cfg_dict.get("database"), dict) else None) or cfg_dict.get("duckdb_path")
        base_dir = resolved_config_path.parent if resolved_config_path is not None else runner._subprocess_cwd()
        if isinstance(slot_arg, str) and slot_arg and slot_arg != "jq_ashare_local":
            cand = runner._resolve_repo_relative_path(slot_arg) if getattr(args, "slot", None) else (base_dir / slot_arg).resolve()
            if cand.is_file():
                slot_arg = str(cand)
        if not args.fake_result:
            from contextlib import ExitStack, redirect_stdout
            from backtest_and_analysis.factor_loader import FactorLoader
            from tools.agent_harness.handlers.causal_gate import _resolve_slot_and_defaults, _slot_provenance
            from utils.factor_core.slot_binding import uses_legacy_panel_adapter
            from utils.time_axis.frequency import resolve_slot_factor_frequencies

            try:
                with ExitStack() as preflight_stack:
                    opened_slot, frozen = _resolve_slot_and_defaults(
                        slot_arg=slot_arg if isinstance(slot_arg, str) else None,
                        slot_id=slot_id, slot_db=slot_db, market_db=market_db, base_dir=base_dir, stack=preflight_stack,
                    )
                    native_slot_meta = _slot_provenance(opened_slot)
                    if not uses_legacy_panel_adapter(opened_slot):
                        if not (args.materialize_only or cfg_dict.get("materialize_only")):
                            msg = (
                                "Native cross-sectional Slot analysis only supports --materialize-only; "
                                "pass --materialize-only (or run verify-factor-causality for causal verification)"
                            )
                            result = runner._failure_result(
                                action=action, mode="preflight", output_dir=output_dir, run_id=args.run_id, command=command,
                                started_at=started_at, reason="unsupported_native_cross_sectional_mode",
                                exit_code=runner.EXIT_PRECONDITION,
                                metrics={"error": msg, "failure_reason": "unsupported_native_cross_sectional_mode"},
                                artifacts=[],
                            )
                            result.error["message"] = msg
                            return runner._complete_result(result, json_out=args.json_out)
                        snapshot = None
                        snapshot_mode = "full_sha256"
                        if args.dry_run and opened_slot.provider_kind == "cn_equity_bars":
                            from backtest_and_analysis.evaluation.acceptance_binding import try_database_snapshot
                            from utils.config.analysis import resolve_optional_db_snapshot_mode

                            snapshot_mode = resolve_optional_db_snapshot_mode(effective_config or raw_dict)
                            snapshot = try_database_snapshot(
                                opened_slot.bar_feed.connection,
                                snapshot_mode=snapshot_mode,
                            )
                        factor_arg = args.factor or cfg_dict.get("factor_file")
                        if isinstance(factor_arg, str) and factor_arg.strip():
                            factor_path = (
                                runner._resolve_repo_relative_path(factor_arg)
                                if args.factor
                                else (base_dir / factor_arg).resolve()
                            )
                            if not factor_path.is_file():
                                raise FileNotFoundError(f"Factor file not found: {factor_path}")
                            with redirect_stdout(sys.stderr):
                                classes = FactorLoader.load_factor_class_from_file(
                                    str(factor_path), cfg_dict.get("factor_class"),
                                )
                            if not classes:
                                raise ValueError(f"No FactorBase subclasses found in {factor_path}")
                            slot_decl_freq = frozen.bar_feed.options.get("frequency")
                            resolved_freqs = [
                                resolve_slot_factor_frequencies(
                                    opened_slot,
                                    cls,
                                    slot_declared_frequency=slot_decl_freq,
                                    configured_output_frequency=cfg_dict.get("output_frequency"),
                                    analysis_mode="cross_sectional",
                                )
                                for cls in classes
                            ]
                            if len(set(resolved_freqs)) == 1:
                                native_slot_meta["frequency"], native_slot_meta["output_frequency"] = resolved_freqs[0]
                        if snapshot is not None:
                            dry_inputs = _dry_run_inputs(
                                opened_slot, effective_config, effective_run_id, snapshot,
                                snapshot_mode=snapshot_mode,
                            )
            except (OSError, ValueError, TypeError, LookupError) as exc:
                result = runner._failure_result(
                    action=action, mode="preflight", output_dir=output_dir, run_id=args.run_id, command=command,
                    started_at=started_at, reason="market_db_precondition_failed", exit_code=runner.EXIT_PRECONDITION,
                    metrics={"error": str(exc)}, artifacts=[],
                )
                result.error["message"] = str(exc)
                return runner._complete_result(result, json_out=args.json_out)
        command.extend(["--analysis-mode", "cross_sectional"])
        for flag, val in (("--slot-config", slot_arg if isinstance(slot_arg, str) else None), ("--slot-id", slot_id),
                          ("--market-db", market_db), ("--slot-db", slot_db if not market_db else None)):
            if val:
                command.extend([flag, str(val)])

    if args.factor:
        command.extend([
            "--factor",
            str(runner._resolve_repo_relative_path(args.factor))
            if runner._is_external_workspace()
            else args.factor,
        ])
    if getattr(args, "causal_gate_policy", None) is not None:
        command.extend(["--causal-gate-policy", args.causal_gate_policy])
    if getattr(args, "causal_gate_window_years", None) is not None:
        command.extend(["--causal-gate-window-years", str(effective_config["causal_gate_window_years"])])
    if raw_neu_modes is not None:
        command.extend(["--neutralization-modes", raw_neu_modes])
    if args.use_dynamic:
        command.append("--use-dynamic")
    if args.materialize_only:
        command.append("--materialize-only")
    if args.mining_only:
        command.append("--mining-only")
    if args.pool:
        command.extend(["--pools", *args.pool])

    if args.fake_result:
        return runner._fake_result(
            action=action,
            fake_result=args.fake_result,
            output_dir=output_dir,
            run_id=args.run_id,
            started_at=started_at,
            command=command,
            json_out=args.json_out,
        )
    if args.dry_run:
        metrics = {
            "planned_factor": args.factor or "",
            "planned_config": args.config or "",
            "planned_materialize_only": bool(args.materialize_only),
            **({"causal_gate_window_years": effective_config["causal_gate_window_years"]}
               if effective_config.get("causal_gate_window_years") is not None else {}),
            **dry_inputs,
            **({"slot_identity": native_slot_meta, **native_slot_meta} if native_slot_meta else {}),
        }
        return runner._complete_result(
            runner._success_result(
                action=action,
                mode="dry_run",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                metrics=metrics,
                artifacts=artifacts,
                reason="dry_run",
            ),
            json_out=args.json_out,
        )

    def bound_metrics(_stdout: str, _stderr: str) -> dict:
        metrics = runner._bound_result_metrics(
            result_path, action=action, run_id=effective_run_id, execution_id=execution_id,
            source_sha256=source_sha256, config_payload=effective_raw_config, config_path=effective_config_path,
            default_config=default_eval_config, factor=args.factor, pools=args.pool or (),
            use_dynamic=args.use_dynamic, materialize_only=args.materialize_only,
            mining_only=args.mining_only,
        )
        if native_cs_slot and not metrics["_execution_failed"]:
            from backtest_and_analysis.evaluation.acceptance_binding import effective_input_metrics

            items = metrics["analysis_items"]
            if len(items) == 1 and items[0]["mode"] == "materialize_only":
                item = items[0]
                metrics.update(effective_input_metrics(
                    effective_run_id, item, item.get("period_pools_map_mat"),
                    item.get("start_date"), item.get("end_date"),
                ))
        if resolved_config_sha256 is not None:
            metrics.setdefault("source_config_path", str(resolved_config_path))
            metrics.setdefault("resolved_config_sha256", resolved_config_sha256)
        if evaluation_db is not None and not metrics["_execution_failed"]:
            artifact, = [item for item in metrics["_artifacts"] if item["artifact_type"] == "bar_evaluation_manifest"]
            manifest = json.loads(Path(artifact["path"]).read_text(encoding="utf-8"))
            metrics["results_db"] = manifest["results_db"]
            existing_artifacts = {
                (item.get("artifact_type"), str(Path(item["path"]).resolve())): item
                for item in metrics["_artifacts"]
                if isinstance(item, dict) and item.get("path")
            }
            for item in manifest["artifacts"]:
                if not isinstance(item, dict) or not item.get("path"):
                    raise ValueError("bar_evaluation_manifest contains invalid artifact entry")
                key = (item.get("artifact_type"), str(Path(item["path"]).resolve()))
                if key in existing_artifacts:
                    if existing_artifacts[key].get("sha256") != item.get("sha256"):
                        raise ValueError(f"bar_evaluation_manifest artifact sha256 mismatch for {key[0]}")
                    continue
                metrics["_artifacts"].append(item)
            binding_artifacts = [
                item for item in metrics["_artifacts"]
                if isinstance(item, dict) and item.get("artifact_type") == "factor_values_binding"
            ]
            if not binding_artifacts:
                raise ValueError("single-factor-analysis with --results-db missing factor_values_binding artifact")
            for item in binding_artifacts:
                bpath = Path(str(item.get("path") or "")).resolve()
                if not bpath.is_file() or run_result.config_sha256(bpath) != item.get("sha256"):
                    raise ValueError("factor_values_binding artifact missing or sha256 mismatch")
        gate_report = metrics.get("causal_gate")
        if isinstance(gate_report, dict) and gate_report.get("status") == "failed_fallback":
            metrics.setdefault("_warnings", []).append(
                f"Causal fast-path gate fell back to pit_replay for {gate_report.get('factor_name')}: "
                f"{gate_report.get('failure_reason')}"
            )
        return metrics

    return runner._run_subprocess(
        action=action,
        output_dir=output_dir,
        run_id=args.run_id,
        command=command,
        timeout_sec=args.timeout_sec,
        started_at=started_at,
        artifacts=artifacts,
        json_out=args.json_out,
        success_metrics_builder=bound_metrics,
    )


def _handle_symbolic_factor_mining(args: argparse.Namespace) -> HarnessResult:
    action = "symbolic-factor-mining"
    output_dir = runner._output_dir(
        action, runner._resolve_args_output_root(args.output_root), args.run_id
    )
    started_at = runner._utc_now()
    resolved_config = (
        str(runner._resolve_repo_relative_path(args.config))
        if runner._is_external_workspace()
        else args.config
    )
    command = [
        sys.executable,
        str(runner.REPO_ROOT / "run_symbolic_factor_mining.py"),
        "--config",
        resolved_config,
    ]
    if args.run_id:
        command.extend(["--run-id", args.run_id])
    if getattr(args, "novelty_context", ""):
        command.extend(["--novelty-context", args.novelty_context])
    if getattr(args, "marginal_context", ""):
        command.extend(["--marginal-context", args.marginal_context])
    if args.skip_validation:
        command.append("--skip-validation")
    if getattr(args, "materialize_candidate_rank", 0):
        command.extend(
            ["--materialize-candidate-rank", str(args.materialize_candidate_rank)]
        )
    if getattr(args, "factor_path", ""):
        command.extend(["--factor-path", args.factor_path])

    artifacts = runner._common_artifacts(output_dir)
    artifacts.append(
        {"artifact_type": "symbolic_harness_output_dir", "path": str(output_dir)}
    )

    if args.fake_result:
        return runner._fake_result(
            action=action,
            fake_result=args.fake_result,
            output_dir=output_dir,
            run_id=args.run_id,
            started_at=started_at,
            command=command,
            json_out=args.json_out,
        )
    if args.dry_run:
        return runner._complete_result(
            runner._success_result(
                action=action,
                mode="dry_run",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                metrics={
                    "planned_config": args.config,
                    "skip_validation": args.skip_validation,
                },
                artifacts=artifacts,
                reason="dry_run",
            ),
            json_out=args.json_out,
        )

    config_path = runner._resolve_repo_relative_path(args.config)
    if not config_path.is_file():
        return runner._missing_config_result(
            action=action,
            label="symbolic mining",
            output_dir=output_dir,
            run_id=args.run_id,
            command=command,
            started_at=started_at,
            config_path=config_path,
            default_rel_path=("config", "factors", "mining", "dso_default.yaml"),
            artifacts=artifacts,
            json_out=args.json_out,
        )

    return runner._run_subprocess(
        action=action,
        output_dir=output_dir,
        run_id=args.run_id,
        command=command,
        timeout_sec=args.timeout_sec,
        started_at=started_at,
        artifacts=artifacts,
        json_out=args.json_out,
        success_metrics_builder=metrics_parsers._extract_symbolic_factor_mining_metrics,
    )


def _handle_quanta_alpha_realize(args: argparse.Namespace) -> HarnessResult:
    action = "quanta-alpha-realize"
    output_dir = runner._output_dir(
        action, runner._resolve_args_output_root(args.output_root), args.run_id
    )
    started_at = runner._utc_now()
    realization_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else output_dir / "realization.json"
    )
    command = [action, "--input", args.input, "--output", str(realization_path)]
    artifacts = runner._common_artifacts(output_dir) + [
        {
            "artifact_type": "quanta_alpha_realization",
            "path": str(realization_path),
            "schema_version": "quanta_alpha_realization_v1",
        }
    ]
    if args.dry_run:
        return runner._complete_result(
            runner._success_result(
                action=action,
                mode="dry_run",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                metrics={"input": args.input, "output": str(realization_path)},
                artifacts=artifacts,
                reason="dry_run",
            ),
            json_out=args.json_out,
        )
    try:
        from factor_mining.symbolic.quanta_alpha import (
            QuantaAlphaEvidenceError,
            realize_proposals,
        )

        realization = realize_proposals(args.input, realization_path)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        return runner._complete_result(
            runner._failure_result(
                action=action,
                mode="preflight",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                reason="quanta_alpha_input_invalid",
                exit_code=runner.EXIT_PRECONDITION,
                metrics={"error": str(exc)},
                artifacts=artifacts,
            ),
            json_out=args.json_out,
        )
    except QuantaAlphaEvidenceError as exc:
        return runner._complete_result(
            runner._failure_result(
                action=action,
                mode="execution",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                reason="quanta_alpha_evidence_blocked",
                exit_code=runner.EXIT_EXECUTION,
                metrics={"error": str(exc)},
                artifacts=artifacts,
            ),
            json_out=args.json_out,
        )
    except Exception as exc:
        return runner._complete_result(
            runner._failure_result(
                action=action,
                mode="execution",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                reason="quanta_alpha_realization_failed",
                exit_code=runner.EXIT_EXECUTION,
                metrics={"error": str(exc)},
                artifacts=artifacts,
            ),
            json_out=args.json_out,
        )
    return runner._complete_result(
        runner._success_result(
            action=action,
            mode="execution",
            output_dir=output_dir,
            run_id=args.run_id,
            command=command,
            started_at=started_at,
            metrics={
                "profile": realization["profile"],
                "top_k": realization["top_k"],
                "input_hash": realization["input_hash"],
                "output_hash": realization["output_hash"],
                "selected_proposal_ids": realization["selected_proposal_ids"],
                "proposal_count": len(realization["proposals"]),
            },
            artifacts=artifacts,
        ),
        json_out=args.json_out,
    )
