"""Handle factor synthesis and parent-factor screening."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from tools.agent_harness import _json_io, d9_capacity_audit, run_result, runner
from tools.agent_harness.runner import HarnessResult


def _resolve_synthesis_inputs(args: argparse.Namespace) -> dict[str, Any]:
    cfg_p = runner._resolve_repo_relative_path(args.config)
    slot_cfg, slot_id, store_arg, freq = (str(getattr(args, k, "") or "").strip() for k in ("slot_config", "slot_id", "factor_values_store", "frequency"))
    r_slot = (slot_cfg if slot_cfg == "jq_ashare_local" else str(runner._resolve_repo_relative_path(slot_cfg))) if slot_cfg else None
    r_store = str(runner._resolve_repo_relative_path(store_arg)) if store_arg else None
    raw = _json_io._safe_read_json(cfg_p) if cfg_p.is_file() else {}
    mdb, slot, sel = (args.market_db if getattr(args, "market_db", None) is not None else raw.get("market_db")), None, None
    if mdb is not None and not getattr(args, "fake_result", ""):
        from utils.market_db.identity import slot_market_db_identity
        from utils.market_db.research import open_research_slot, resolve_research_slot, synthesis_market_db_paths
        if not cfg_p.is_file():
            raise FileNotFoundError(cfg_p)
        decl_db, _ = synthesis_market_db_paths(raw)
        if not store_arg and not raw.get("factor_values_store") and not raw.get("database", {}).get("factor_db", {}).get("duckdb_path"):
            raise ValueError("--market-db requires a factor values store")
        decl = r_slot or raw.get("slot_config") or raw.get("slot")
        if isinstance(decl, str) and decl != "jq_ashare_local":
            decl = str(runner._resolve_slot_declaration_path(decl, config_path=cfg_p, repo_root=runner.REPO_ROOT, package_root=runner.PACKAGE_ROOT))
        frozen, base_dir = resolve_research_slot(decl, slot_id or raw.get("slot_id"), Path(raw.get("slot_base_dir") or cfg_p.parent).expanduser().resolve())
        with open_research_slot(mdb, frozen, base_dir, declared_db=decl_db) as (slot, _):
            sel = slot_market_db_identity(slot)
    return {"resolved_config_path": cfg_p, "raw_config": raw, "market_db": mdb, "resolved_slot_cfg": r_slot, "slot_id_arg": slot_id, "resolved_factor_store": r_store, "frequency_arg": freq, "selection": sel, "slot": slot}
def _handle_factor_synthesis(args: argparse.Namespace) -> HarnessResult:
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from tools.agent_harness.handlers import remote
    from utils.data_store import _is_remote_strict
    if (remote_res := remote.maybe_dispatch_remote(args)) is not None:
        return remote_res
    with ExitStack() as stk:
        act, out, ts, cfg_p = "factor-synthesis", runner._output_dir("factor-synthesis", runner._resolve_args_output_root(args.output_root), args.run_id), runner._utc_now(), runner._resolve_repo_relative_path(args.config)
        raw = _json_io._safe_read_json(cfg_p) if cfg_p.is_file() else {}
        if _is_remote_strict() and raw.get("_remote_slot_meta"):
            from tools.agent_harness.time_series_analysis import _materialize_remote_slot_snapshot
            from utils.market_db.research import resolve_research_slot
            eff_in = {**raw, **({"market_db": args.market_db} if getattr(args, "market_db", None) else {})}
            frz, bdir = resolve_research_slot(getattr(args, "slot_config", None) or eff_in.get("slot_config") or eff_in.get("slot"), getattr(args, "slot_id", None) or eff_in.get("slot_id"), Path(eff_in.get("slot_base_dir") or cfg_p.parent).expanduser().resolve())
            eff_cfg, frz, _ = _materialize_remote_slot_snapshot(eff_in, frz, bdir, stk)
            eff_cfg["slot_config"] = frz.as_dict(); eff_cfg.pop("slot", None)
            cfg_p = Path(stk.enter_context(TemporaryDirectory(prefix="syn-cfg-"))) / "config.json"
            cfg_p.write_text(json.dumps(eff_cfg, indent=2, sort_keys=True), encoding="utf-8")
            args.config, args.slot_config, args.factor_values_store = str(cfg_p), "", ""
        return _run_factor_synthesis_body(args, act, out, ts, cfg_p)
def _run_factor_synthesis_body(args: argparse.Namespace, action: str, output_dir: Path, started_at: str, resolved_config_path: Path) -> HarnessResult:
    execution_id = uuid.uuid4().hex
    return_series_output_dir = (
        Path(args.return_series_output_dir).expanduser().resolve()
        if args.return_series_output_dir
        else output_dir / "attempts" / execution_id / "returns"
    )
    effective_run_id = args.run_id or output_dir.name
    result_path = output_dir / "attempts" / execution_id / "result.json"
    slot_config_arg = str(getattr(args, "slot_config", "") or "").strip()
    slot_id_arg = str(getattr(args, "slot_id", "") or "").strip()
    factor_store_arg = str(getattr(args, "factor_values_store", "") or "").strip()
    frequency_arg = str(getattr(args, "frequency", "") or "").strip()
    command = [
        sys.executable,
        str(runner.REPO_ROOT / "run_factor_synthesis.py"),
        "--config",
        str(resolved_config_path),
        "--return-series-output-dir",
        str(return_series_output_dir),
        "--run-id",
        effective_run_id,
    ]
    resolved_slot_cfg = None
    if slot_config_arg:
        resolved_slot_cfg = (
            slot_config_arg
            if slot_config_arg == "jq_ashare_local"
            else str(runner._resolve_repo_relative_path(slot_config_arg))
        )
        command.extend(["--slot-config", resolved_slot_cfg])
    market_db_arg = getattr(args, "market_db", None)
    if market_db_arg is not None:
        command.extend(["--market-db", market_db_arg])
    if slot_id_arg:
        command.extend(["--slot-id", slot_id_arg])
    if factor_store_arg:
        command.extend(
            ["--factor-values-store", str(runner._resolve_repo_relative_path(factor_store_arg))]
        )
    if frequency_arg:
        command.extend(["--frequency", frequency_arg])
    command.extend(["--result-out", str(result_path), "--execution-id", execution_id])
    artifacts = runner._common_artifacts(output_dir) + [{"artifact_type": "execution_result", "path": str(result_path)}]
    artifacts.append(
        {
            "artifact_type": "synthesis_output_dir",
            "path": str(result_path.parent),
        }
    )
    artifacts.append(
        {
            "artifact_type": "algorithm_return_series_dir",
            "path": str(return_series_output_dir),
        }
    )
    selection = None
    try:
        raw_config = _json_io._safe_read_json(resolved_config_path) if resolved_config_path.is_file() else {}
        market_db = market_db_arg if market_db_arg is not None else raw_config.get("market_db")
        if market_db is not None:
            from utils.market_db.research import check_synthesis_market_outputs, resolve_research_market_db

            source = resolve_research_market_db(market_db)
            if market_db_arg is None:
                command.extend(["--market-db", market_db])
            check_synthesis_market_outputs(
                source, raw_config, result_path.parent, return_series_output_dir,
                files=(*runner._result_output_paths(output_dir, args.json_out), output_dir / "d9_capacity_audit.json"),
                directories=(result_path.parent,), cwd=runner._workspace_root(),
            )
            selection = _resolve_synthesis_inputs(args)["selection"]
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        result = runner._failure_result(
            action=action, mode="preflight", output_dir=output_dir, run_id=args.run_id,
            command=command, started_at=started_at, reason="market_db_precondition_failed",
            exit_code=runner.EXIT_PRECONDITION, metrics={"error": str(exc)}, artifacts=[],
        )
        result.error["message"] = str(exc)
        return result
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
        dry_metrics = {"planned_config": str(resolved_config_path)}
        if selection is not None:
            dry_metrics["market_db"] = selection
        if slot_config_arg:
            dry_metrics["planned_slot_config"] = slot_config_arg
        if slot_id_arg:
            dry_metrics["planned_slot_id"] = slot_id_arg
        if factor_store_arg:
            dry_metrics["planned_factor_values_store"] = factor_store_arg
        if frequency_arg:
            dry_metrics["planned_frequency"] = frequency_arg
        return runner._complete_result(
            runner._success_result(
                action=action,
                mode="dry_run",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                metrics=dry_metrics,
                artifacts=artifacts,
                reason="dry_run",
            ),
            json_out=args.json_out,
        )
    if not resolved_config_path.exists():
        return runner._complete_result(
            runner._failure_result(
                action=action,
                mode="preflight",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                reason="missing_config",
                exit_code=runner.EXIT_PRECONDITION,
                metrics={"missing_path": str(resolved_config_path)},
                artifacts=artifacts,
            ),
            json_out=args.json_out,
        )
    try:
        audit_context = d9_capacity_audit.load_capacity_audit_context(resolved_config_path)
        audit_preflight = (
            d9_capacity_audit.preflight_capacity_audit(audit_context)
            if audit_context is not None
            else None
        )
    except d9_capacity_audit.D9CapacityAuditError as exc:
        return runner._complete_result(
            runner._failure_result(
                action=action,
                mode="preflight",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                reason=exc.code,
                exit_code=runner.EXIT_PRECONDITION,
                metrics={
                    "d9_capacity_audit_error": {
                        "message": str(exc),
                        "details": exc.details,
                    }
                },
                artifacts=artifacts,
            ),
            json_out=args.json_out,
        )
    source_sha256 = run_result.config_sha256(resolved_config_path)
    config_payload = json.loads(resolved_config_path.read_text(encoding="utf-8"))
    result = runner._run_subprocess(
        action=action,
        output_dir=output_dir,
        run_id=args.run_id,
        command=command,
        timeout_sec=args.timeout_sec,
        started_at=started_at,
        artifacts=artifacts,
        json_out=args.json_out,
        success_metrics_builder=lambda stdout, stderr: runner._bound_result_metrics(
            result_path, action=action, run_id=effective_run_id, execution_id=execution_id,
            source_sha256=source_sha256, config_payload=config_payload,
            config_path=resolved_config_path, stdout=stdout, stderr=stderr,
            slot_config=resolved_slot_cfg, slot_id=slot_id_arg,
            frequency=frequency_arg, market_db=market_db,
        ),
    )
    if audit_context is None or not result.ok:
        return result
    try:
        audit = d9_capacity_audit.build_capacity_audit(
            audit_context,
            audit_preflight or {},
            result.metrics,
        )
        audit_path = d9_capacity_audit.write_capacity_audit(output_dir / "d9_capacity_audit.json", audit)
    except d9_capacity_audit.D9CapacityAuditError as exc:
        failed_metrics = dict(result.metrics)
        failed_metrics["d9_capacity_audit_error"] = {
            "message": str(exc),
            "details": exc.details,
        }
        return runner._complete_result(
            runner._failure_result(
                action=action,
                mode="subprocess",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                reason=exc.code,
                exit_code=runner.EXIT_QUALITY_GATE,
                metrics=failed_metrics,
                artifacts=list(result.artifacts),
                warnings=result.warnings,
                stdout_tail=result.stdout_tail,
                stderr_tail=result.stderr_tail,
            ),
            json_out=args.json_out,
        )
    result.metrics["d9_capacity_audit"] = {
        "schema_version": audit["schema_version"],
        "path": str(audit_path),
        "preflight": audit["preflight"],
        "aggregate": audit["aggregate"],
        "return_series_artifact": audit["return_series_artifact"],
    }
    result.artifacts.append(
        {
            "artifact_type": "d9_capacity_audit",
            "path": str(audit_path),
            "schema_version": audit["schema_version"],
        }
    )
    return runner._complete_result(result, json_out=args.json_out)


def _handle_parent_factor_screen(args: argparse.Namespace) -> HarnessResult:
    from tools.agent_harness.handlers import remote

    if (remote_res := remote.maybe_dispatch_remote(args)) is not None:
        return remote_res
    action = "parent-factor-screen"
    output_dir = runner._output_dir(
        action, runner._resolve_args_output_root(args.output_root), args.run_id
    )
    started_at = runner._utc_now()
    job_path = Path(args.job).expanduser().resolve()
    evidence_path = Path(args.output).expanduser().resolve()
    command = [
        sys.executable,
        "-m",
        "tools.agent_harness.cli",
        action,
        "--job",
        str(job_path),
        "--output",
        str(evidence_path),
    ]
    artifacts = runner._common_artifacts(output_dir) + [
        {"artifact_type": "algorithm_parent_factor_screen", "path": str(evidence_path)}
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
                metrics={"job": str(job_path), "output": str(evidence_path)},
                artifacts=artifacts,
                reason="dry_run",
            ),
            json_out=args.json_out,
        )
    try:
        from factor_synthesis.parent_factor_screen import (
            ParentFactorScreenError,
            run_parent_factor_screen,
        )

        evidence = run_parent_factor_screen(job_path, evidence_path)
    except (FileNotFoundError, json.JSONDecodeError, ParentFactorScreenError, ValueError) as exc:
        return runner._complete_result(
            runner._failure_result(
                action=action,
                mode="preflight",
                output_dir=output_dir,
                run_id=args.run_id,
                command=command,
                started_at=started_at,
                reason="parent_factor_screen_invalid",
                exit_code=runner.EXIT_PRECONDITION,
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
                reason="parent_factor_screen_failed",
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
                "tested_factor_count": evidence["tested_factor_count"],
                "computed_factor_count": evidence["computed_factor_count"],
                "classification_counts": evidence["classification_counts"],
                "evidence_path": str(evidence_path),
            },
            artifacts=artifacts,
        ),
        json_out=args.json_out,
    )
