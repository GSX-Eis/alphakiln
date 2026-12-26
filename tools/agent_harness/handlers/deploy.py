"""Harness entry points for offline strategy candidates and replay evidence."""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tools.agent_harness import runner
from tools.agent_harness.result_content import validate_deploy_content
from tools.agent_harness.run_result import SCHEMA_VERSION, config_sha256, execution_result
from utils.protected_paths import (
    collect_protected_readonly_paths,
    expand_db_sidecar_paths,
    raw_output_root,
    validate_output_path,
)

if TYPE_CHECKING:
    from factor_synthesis.strategy_bundle import StrategyBundle
    from targets._contracts.alignment import AlignmentReport, DeployTarget


def _read_json(path: str) -> Any:
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


def _read_positions(path: str) -> list[dict[str, Any]]:
    from targets.signal_export.schema import read_jsonl_records, read_parquet_records

    source = Path(path).expanduser()
    if source.suffix.lower() == ".parquet":
        return read_parquet_records(source, label=str(source))
    if source.suffix.lower() == ".jsonl":
        return read_jsonl_records(source, label=str(source))
    raise ValueError("Position file must have a .parquet or .jsonl suffix")


@contextmanager
def _resolve_signal_export_market_identity(
    args: argparse.Namespace,
) -> Iterator[tuple[dict[str, Any], Path | None]]:
    raw_db = getattr(args, "market_db", None)
    raw_slot = getattr(args, "slot", None)
    if raw_db is None and raw_slot is None:
        yield {}, None
        return
    if raw_db is None:
        raise ValueError("--slot requires --market-db for signal_export.v2 (missing --market-db)")
    if raw_slot is None:
        raise ValueError("--market-db requires --slot for signal_export.v2 (missing --slot)")
    db_id = raw_db.strip() if isinstance(raw_db, str) else ""
    if not db_id:
        raise ValueError("--market-db must be a non-empty db_id from QUANT_DATA_BINDINGS.market_dbs")
    if isinstance(raw_slot, Mapping):
        if not raw_slot:
            raise ValueError("--slot mapping must be non-empty")
        resolved_slot_arg: Any = raw_slot
    else:
        slot_arg = raw_slot.strip() if isinstance(raw_slot, str) else ""
        if not slot_arg:
            raise ValueError("--slot must be a non-empty SlotConfig path or jq_ashare_local")
        resolved_slot_arg = slot_arg
        if slot_arg != "jq_ashare_local" and not Path(slot_arg).expanduser().exists():
            resolved_slot_arg = str(runner._resolve_slot_declaration_path(slot_arg))

    from utils.data_store import binding_contract
    from slots.research import open_research_slot, resolve_research_slot

    data_bindings = binding_contract(include_market_dbs=True)
    raw_base = getattr(args, "slot_base_dir", None)
    base_hint = Path(raw_base).expanduser().resolve() if raw_base else Path.cwd()
    config, base_dir = resolve_research_slot(resolved_slot_arg, getattr(args, "slot_id", None) or None, base_hint)
    with open_research_slot(db_id, config, base_dir) as (slot, db_path):
        yield {"market_db": db_id, "slot": slot, "data_bindings": data_bindings}, db_path


def _check_signal_export_db_overlap(root: Path, db_path: Path, target_id: str) -> None:
    from targets._contracts.normalization import (
        DEPLOY_MANIFEST_FILENAME,
        TARGET_ARTIFACT_INTEGRITY_FAILED,
        DeployTargetError,
    )
    from targets.signal_export.exporter import (
        TARGET_POSITIONS_JSONL_FILENAME,
        TARGET_POSITIONS_PARQUET_FILENAME,
        TRADE_ORDERS_JSONL_FILENAME,
    )
    from utils.market_db.research import same_database
    from utils.market_db.storage import market_db_sidecar_path

    protected_paths = (db_path, market_db_sidecar_path(db_path))
    protected_resolved = tuple(p.resolve() for p in protected_paths)
    managed_names = (
        TARGET_POSITIONS_PARQUET_FILENAME,
        TARGET_POSITIONS_JSONL_FILENAME,
        TRADE_ORDERS_JSONL_FILENAME,
        DEPLOY_MANIFEST_FILENAME,
        f".{target_id}.lock",
    )
    for candidate in (root, *(root / name for name in managed_names)):
        resolved_candidate = candidate.resolve()
        for orig, resolved_prot in zip(protected_paths, protected_resolved):
            if (
                same_database(candidate, orig)
                or same_database(resolved_candidate, resolved_prot)
                or resolved_candidate == resolved_prot
            ):
                raise DeployTargetError(
                    f"Export output path {candidate} overlaps read-only market database or profile sidecar: {orig}",
                    code=TARGET_ARTIFACT_INTEGRITY_FAILED,
                )


def validate_export_output_dir(
    raw_output_dir: str | Path,
    *,
    target_name: str,
    bundle_dir: str | Path | None = None,
    factor_files: Sequence[str | Path] | Mapping[str, str | Path] | None = None,
    requirements: str | Path | None = None,
    target_positions: str | Path | None = None,
    current_positions: str | Path | None = None,
    slot_path: str | Path | None = None,
    db_path: Path | None = None,
    mount_root: str | Path | None = None,
) -> Path:
    """Shared CLI + MCP export output-path validation (raw symlink + exact roots + overlap + mount)."""
    factor_paths = tuple(factor_files.values()) if isinstance(factor_files, Mapping) else tuple(factor_files or ())
    extra_inputs: list[str | Path | None] = [bundle_dir, requirements, target_positions, current_positions, *factor_paths]
    if isinstance(slot_path, (str, Path)) and str(slot_path).strip() not in ("", "jq_ashare_local"):
        slot_cand = Path(slot_path).expanduser()
        if slot_cand.exists() or slot_cand.is_symlink():
            extra_inputs.append(slot_cand)
    db_extra = expand_db_sidecar_paths(db_path) if db_path is not None else ()
    protected = collect_protected_readonly_paths(
        repo_root=runner.REPO_ROOT, extra_readonly=(*extra_inputs, *db_extra),
        include_env=True, include_env_bindings=True,
    )
    root = validate_output_path(
        raw_output_dir, label="output_dir", protected=protected, expect_dir=True, mount_root=mount_root,
    )
    managed = (
        ("target_positions.parquet", "target_positions.jsonl", "trade_orders.jsonl", "deploy_manifest.json", f".{target_name}.lock")
        if target_name == "signal_export"
        else ("jq_strategy_candidate.py", "cloud_factor_dumper.py", "factor_requirements_slice.json", "deploy_manifest.json")
    )
    for name in managed:
        validate_output_path(
            root / name, label=f"output_dir/{name}", protected=protected,
            must_be_under=root, expect_dir=False, mount_root=mount_root,
        )
    return root


def _export(
    args: argparse.Namespace, target: DeployTarget, bundle: StrategyBundle, payload: dict[str, Any],
) -> None:
    from targets._contracts.normalization import (
        DEPLOY_MANIFEST_FILENAME,
        TARGET_ARTIFACT_INTEGRITY_FAILED,
        DeployTargetError,
    )

    options = {}
    if args.target == "jq_cloud":
        options.update(factor_files=args.factor_file, requirements_path=args.requirements)

    compatibility = target.check_compatibility(bundle, bundle_dir=args.bundle_dir, **options)
    payload["metrics"]["compatibility"] = compatibility.to_dict()
    if not compatibility.compatible:
        issue = compatibility.issues[0]
        raise DeployTargetError(issue.message, code=issue.code)

    if args.target_positions:
        options["target_positions"] = args.target_positions
    if args.current_positions:
        positions = _read_json(args.current_positions)
        if not isinstance(positions, dict):
            raise ValueError("--current-positions requires an instrument-to-weight JSON object")
        options["current_positions"] = positions

    slot_arg = getattr(args, "slot", None)

    def _checked_root(db_path: Path | None = None) -> Path:
        try:
            return validate_export_output_dir(
                args.output_dir, target_name=args.target, bundle_dir=args.bundle_dir,
                factor_files=args.factor_file if args.target == "jq_cloud" else None,
                requirements=(args.requirements or None) if args.target == "jq_cloud" else None,
                target_positions=(args.target_positions or None) if args.target == "signal_export" else None,
                current_positions=(args.current_positions or None) if args.target == "signal_export" else None,
                slot_path=slot_arg if (args.target == "signal_export" and isinstance(slot_arg, (str, Path))) else None,
                db_path=db_path,
            )
        except ValueError as exc:
            raise DeployTargetError(
                f"Output directory overlaps a protected input or invalid root: {exc}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ) from exc

    if args.target == "signal_export":
        with _resolve_signal_export_market_identity(args) as (market_options, db_path):
            if db_path is not None:
                try:
                    resolved_out = Path(args.output_dir).expanduser().resolve()
                except (OSError, RuntimeError) as exc:
                    raise DeployTargetError(f"Invalid output directory: {exc}", code=TARGET_ARTIFACT_INTEGRITY_FAILED) from exc
                _check_signal_export_db_overlap(resolved_out, db_path, args.target)
            root = _checked_root(db_path)
            manifest = target.export(bundle, root, bundle_dir=args.bundle_dir, **options, **market_options)
    else:
        root = _checked_root()
        manifest = target.export(bundle, root, bundle_dir=args.bundle_dir, **options)
    payload["metrics"]["deploy_manifest"] = manifest.to_dict()
    manifest_path = root / DEPLOY_MANIFEST_FILENAME
    payload["artifacts"].append(dict(
        artifact_type="deploy_manifest", path=str(manifest_path), sha256=config_sha256(manifest_path),
    ))
    payload["artifacts"].extend(
        dict(entry.to_dict(), path=str(root / entry.path)) for entry in manifest.artifacts
    )


def _verify(
    args: argparse.Namespace, target: DeployTarget, bundle: StrategyBundle | str,
) -> AlignmentReport:
    if args.target == "signal_export":
        if args.replay_inputs or args.reference_factors or args.trusted_manifest_hash:
            raise ValueError("--replay-inputs, --reference-factors and --trusted-manifest-hash require jq_cloud")
        options: dict[str, Any] = {
            "reference_positions": _read_positions(args.reference_positions) if args.reference_positions else None,
        }
        if getattr(args, "require_reference", None) is not None:
            options["require_reference"] = args.require_reference
        with _resolve_signal_export_market_identity(args) as (market_options, _):
            return target.verify_alignment(
                bundle, args.artifact_dir, bundle_dir=args.bundle_dir, **options, **market_options
            )
    else:
        import pandas as pd

        if getattr(args, "require_reference", False):
            raise ValueError("--require-reference requires signal_export")
        if getattr(args, "market_db", None) is not None or getattr(args, "slot", None) is not None:
            raise ValueError("--market-db and --slot require signal_export")

        virtual = None
        if args.replay_inputs:
            data = _read_json(args.replay_inputs)
            if (not isinstance(data, dict)
                    or data.keys() - {"stocks", "asof", "bars_by_frequency", "pool_history"}
                    or not {"stocks", "asof", "bars_by_frequency"} <= data.keys()
                    or not isinstance(data["bars_by_frequency"], dict)):
                raise ValueError("Replay JSON requires stocks, asof and bars_by_frequency, plus optional pool_history")
            virtual = dict(data, bars_by_frequency={
                frequency: pd.DataFrame(rows) for frequency, rows in data["bars_by_frequency"].items()
            })
        weights = _read_json(args.reference_positions) if args.reference_positions else None
        if args.reference_positions and not isinstance(weights, dict):
            raise ValueError("JoinQuant reference positions require an instrument-to-weight JSON object")
        options = {
            "trusted_manifest_hash": args.trusted_manifest_hash,
            "virtual_cloud_inputs": virtual,
            "local_factor_values": pd.read_parquet(Path(args.reference_factors).expanduser())
            if args.reference_factors else None,
            "local_positions": weights,
        }
    return target.verify_alignment(bundle, args.artifact_dir, bundle_dir=args.bundle_dir, **options)


def _resolve_user_path(raw: str | Path) -> Path:
    text = os.fspath(raw) if isinstance(raw, os.PathLike) else str(raw)
    if not text.strip() or "\x00" in text:
        raise ValueError(f"Path must be non-empty without NUL: {raw!r}")
    try:
        return Path(text).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(str(exc)) from exc


def _export_dry_run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    from pydantic import ValidationError
    from factor_synthesis.strategy_bundle import verify_strategy_bundle
    from targets import DeployTargetError, build_default_target_registry
    from tools.agent_harness.contracts import (
        EXPORT_STRATEGY_FIX,
        ExportStrategyInput,
        validation_error_message,
    )

    def _err(code: str, message: str) -> tuple[dict[str, Any], int]:
        return {
            "ok": False,
            "exit_code": runner.EXIT_PRECONDITION,
            "command": "export-strategy",
            "dry_run": True,
            "error": {"code": code, "message": message, "fix": EXPORT_STRATEGY_FIX, "retryable": False},
        }, runner.EXIT_PRECONDITION

    try:
        ExportStrategyInput.model_validate(vars(args))
    except ValidationError as exc:
        return _err("invalid_arguments", validation_error_message(exc))

    try:
        bdir_path = _resolve_user_path(args.bundle_dir)
        bundle = verify_strategy_bundle(bdir_path)
        target = build_default_target_registry().get(args.target)
        opts = (
            {"factor_files": args.factor_file, "requirements_path": args.requirements}
            if args.target == "jq_cloud"
            else {}
        )
        compat = target.check_compatibility(bundle, bundle_dir=bdir_path, **opts)
        if not compat.compatible:
            raise DeployTargetError(compat.issues[0].message, code=compat.issues[0].code)
        positions: dict[str, Any] | None = None
        if args.current_positions:
            positions = _read_json(args.current_positions)
            if not isinstance(positions, dict):
                raise ValueError("--current-positions requires an instrument-to-weight JSON object")
        slot_arg = getattr(args, "slot", None)
        if args.target == "signal_export":
            from targets.signal_export.exporter import validate_signal_export_inputs

            with _resolve_signal_export_market_identity(args) as (market_options, db_path):
                validate_signal_export_inputs(
                    bundle,
                    verified_dir=bdir_path,
                    target_positions=args.target_positions or None,
                    current_positions=positions,
                    require_positions=False,
                    **market_options,
                )
                if db_path is not None:
                    _check_signal_export_db_overlap(_resolve_user_path(args.output_dir), db_path, args.target)
                root = validate_export_output_dir(
                    args.output_dir,
                    target_name=args.target,
                    bundle_dir=bdir_path,
                    target_positions=args.target_positions or None,
                    current_positions=args.current_positions or None,
                    slot_path=slot_arg if isinstance(slot_arg, (str, Path)) else None,
                    db_path=db_path,
                )
        else:
            root = validate_export_output_dir(
                args.output_dir,
                target_name=args.target,
                bundle_dir=bdir_path,
                factor_files=args.factor_file,
                requirements=args.requirements or None,
            )
        plan: dict[str, Any] = {
            "bundle_dir": str(bdir_path),
            "target": args.target,
            "output_dir": str(root),
            "bundle_hash": bundle.bundle_hash,
            "compatible": True,
        }
        if getattr(args, "market_db", None) is not None:
            plan["market_db"] = args.market_db
        if slot_arg is not None:
            plan["slot"] = str(slot_arg)
        return {
            "ok": True,
            "exit_code": runner.EXIT_SUCCESS,
            "command": "export-strategy",
            "dry_run": True,
            "plan": plan,
            "metrics": {
                "target_id": args.target,
                "bundle_hash": bundle.bundle_hash,
                "compatibility": compat.to_dict(),
            },
            "artifacts": [],
            "next_actions": ["Run again without --dry-run to export deployment artifacts."],
        }, runner.EXIT_SUCCESS
    except (DeployTargetError, ValueError, TypeError, KeyError, OSError) as exc:
        return _err(str(getattr(exc, "code", None) or "invalid_input"), str(exc) or type(exc).__name__)


def handle_deploy(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    from factor_synthesis.strategy_bundle import verify_strategy_bundle
    from targets import DeployTargetError, TARGET_BUNDLE_INVALID, build_default_target_registry

    action = args.command
    if action == "export-strategy" and getattr(args, "dry_run", False):
        return _export_dry_run(args)
    try:
        raw_root = raw_output_root("", default_root=runner._default_output_root())
        run_prot = collect_protected_readonly_paths(repo_root=runner.REPO_ROOT, include_env=True, include_env_bindings=True)
        validated_root = validate_output_path(raw_root, label="harness_output_root", protected=run_prot, expect_dir=True)
        output = runner._output_dir(action, validated_root, "")
        validate_output_path(output, label="harness_output_dir", protected=run_prot, must_be_under=validated_root, expect_dir=True)
        request = validate_output_path(output / "request.json", label="request.json", protected=run_prot, must_be_under=output, expect_dir=False)
        result = validate_output_path(output / "execution_result.json", label="execution_result.json", protected=run_prot, must_be_under=output, expect_dir=False)
    except (OSError, RuntimeError, ValueError) as exc:
        fallback = runner._output_dir(action, runner._default_output_root(), "")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "command": action,
            "run_id": fallback.parent.parent.name,
            "execution_id": fallback.name,
            "config_sha256": None,
            "execution": {
                "expected": 1, "completed": 0, "failed": 1, "status": "failed",
                "errors": [{"item": action, "error": str(exc)}],
            },
            "metrics": {"target_id": getattr(args, "target", None), "error_code": "DEPLOY_OUTPUT_PATH_INVALID"},
            "artifacts": [],
        }
        return payload, runner.EXIT_PRECONDITION
    runner._write_json(request, vars(args))
    exit_code = runner.EXIT_SUCCESS
    try:
        with execution_result(
            result, command=action, run_id=output.parent.parent.name, execution_id=output.name,
            config_path=request,
        ) as payload:
            payload["execution"]["expected"] = 1
            payload["metrics"]["target_id"] = args.target
            try:
                target = build_default_target_registry().get(args.target)
                if action == "verify-target-alignment" and args.target == "signal_export":
                    # Let the verifier report bundle integrity failures as L1 results.
                    bundle: StrategyBundle | str = args.bundle_dir
                else:
                    try:
                        bundle = verify_strategy_bundle(args.bundle_dir)
                    except (ValueError, OSError, RuntimeError) as exc:
                        raise DeployTargetError(str(exc), code=TARGET_BUNDLE_INVALID) from exc
                    payload["metrics"]["bundle_hash"] = bundle.bundle_hash
                completed = 1
                if action == "export-strategy":
                    assert not isinstance(bundle, str)
                    from pydantic import ValidationError
                    from tools.agent_harness.contracts import ExportStrategyInput, validation_error_message

                    try:
                        ExportStrategyInput.model_validate(vars(args))
                    except ValidationError as exc:
                        raise ValueError(validation_error_message(exc)) from exc
                    _export(args, target, bundle, payload)
                else:
                    report = _verify(args, target, bundle)
                    payload["metrics"]["alignment_report"] = report.to_dict()
                    payload["metrics"]["bundle_hash"] = report.bundle_hash
                    if not report.passed:
                        exit_code = runner.EXIT_QUALITY_GATE
                        failure = next(check for check in report.checks if not check.passed)
                        raise DeployTargetError(failure.reason, code=report.error_code)
                    completed = len(report.checks)
                validate_deploy_content(
                    action, payload["metrics"], completed,
                    expected_target=args.target,
                    expected_bundle_hash=None if isinstance(bundle, str) else bundle.bundle_hash,
                )
            except Exception as exc:
                payload["execution"]["failed"] = 1
                payload["metrics"]["error_code"] = getattr(exc, "code", "DEPLOY_TARGET_REQUEST_FAILED")
                if exit_code == runner.EXIT_SUCCESS:
                    exit_code = (runner.EXIT_PRECONDITION if isinstance(exc, (ValueError, OSError))
                                 else runner.EXIT_EXECUTION)
                raise
            payload["execution"].update(expected=completed, completed=completed)
    except Exception:
        if exit_code == runner.EXIT_SUCCESS or not result.is_file():
            raise
    return json.loads(result.read_text(encoding="utf-8")), exit_code
