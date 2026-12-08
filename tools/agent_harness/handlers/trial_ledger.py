"""Harness CLI handler for `trial-ledger-adjust` (persisted trial_family.v1 adjustment)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

from backtest_and_analysis.evaluation.gates.trial_family import (
    TrialFamilyValidationError, classify_member_state, evaluate_trial_family, validate_trial_family,
)
from tools.agent_harness import runner
from tools.agent_harness.handlers.gates import (
    _AuthorizedTarget, _GateHandlerError, _assert_authorized_write_target, _is_writable_output_dir,
    _paths_overlap, _precond, _reject_nonfinite_json, _write_authorized_json,
)
from tools.agent_harness.run_result import SCHEMA_VERSION, validate_execution_result_payload

_ACTION = "trial-ledger-adjust"


def _err_payload(*, run_id: str, execution_id: str, family_sha256: str | None, dry_run: bool, error_code: str, message: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION, "command": _ACTION, "run_id": run_id,
        "execution_id": execution_id, "config_sha256": family_sha256,
        "execution": {"expected": 1, "completed": 0, "failed": 1, "errors": [{"item": _ACTION, "error": message}], "status": "failed"},
        "metrics": {"dry_run": dry_run, "selection_ready": False, "best": None, "error_code": error_code},
        "artifacts": [],
    }


def _read_family_input(raw_arg: str) -> tuple[Path | None, bytes | None, str | None, Any, _GateHandlerError | None]:
    if "\x00" in raw_arg:
        return None, None, None, None, _precond("Family path must not contain NUL bytes", "TRIAL_FAMILY_INVALID")
    if not raw_arg:
        return None, None, None, None, _precond("--family is required", "TRIAL_FAMILY_NOT_FOUND")
    raw_path = Path(raw_arg).expanduser()
    try:
        if raw_path.is_symlink() and not raw_path.exists():
            return None, None, None, None, _precond(f"Family path is a broken symlink: {raw_path}", "TRIAL_FAMILY_INVALID")
        resolved = raw_path.resolve()
        if not raw_path.exists():
            return resolved, None, None, None, _precond(f"Family file not found: {resolved}", "TRIAL_FAMILY_NOT_FOUND")
        if not raw_path.is_file():
            return resolved, None, None, None, _precond(f"Family path is not a regular file: {raw_path}", "TRIAL_FAMILY_INVALID")
        family_bytes = resolved.read_bytes()
        raw_payload = json.loads(family_bytes.decode("utf-8"), parse_constant=_reject_nonfinite_json)
        return resolved, family_bytes, hashlib.sha256(family_bytes).hexdigest(), raw_payload, None
    except (OSError, RuntimeError, ValueError) as exc:
        return None, None, None, None, _precond(str(exc), "TRIAL_FAMILY_INVALID")


def _authorize_targets(
    args: argparse.Namespace, output: Path, output_err: _GateHandlerError | None, protected: Sequence[Path],
) -> tuple[_AuthorizedTarget | None, _AuthorizedTarget | None, _AuthorizedTarget | None, _GateHandlerError | None]:
    result_path, adjustment_path = output / "execution_result.json", output / "trial_ledger" / "adjustment.json"
    auth_result = auth_adjustment = auth_json_out = None
    if output_err is None:
        try:
            if _is_writable_output_dir(output) and not any(_paths_overlap(output, p) for p in protected):
                auth_result = _assert_authorized_write_target(result_path, protected_inputs=protected, forbidden_targets=(adjustment_path,))
                auth_adjustment = _assert_authorized_write_target(adjustment_path, protected_inputs=protected, forbidden_targets=(result_path,))
        except _GateHandlerError as exc:
            output_err = exc
        except (OSError, RuntimeError, ValueError) as exc:
            output_err = _precond(str(exc), "TRIAL_OUTPUT_DIR_INVALID")
    if raw_json_out := str(getattr(args, "json_out", "") or "").strip():
        try:
            if "\x00" in raw_json_out:
                raise _precond("--json-out path must not contain NUL bytes", "TRIAL_OUTPUT_PATH_INVALID")
            auth_json_out = _assert_authorized_write_target(Path(raw_json_out), protected_inputs=protected, forbidden_targets=(result_path, adjustment_path))
        except _GateHandlerError as exc:
            output_err = output_err or exc
    return auth_result, auth_adjustment, auth_json_out, output_err


def _write_outputs(
    final_payload: dict[str, Any], *, exit_code: int, auth_result: _AuthorizedTarget | None,
    auth_json_out: _AuthorizedTarget | None, protected_inputs: Sequence[Path], forbidden_targets: Sequence[Path],
) -> tuple[dict[str, Any], int]:
    def _degrade(err: Exception, default_code: str) -> int:
        final_payload["execution"].update(status="failed", completed=0, failed=1)
        final_payload["execution"]["errors"].append({"item": _ACTION, "error": str(err)})
        final_payload["metrics"]["error_code"] = err.error_code if isinstance(err, _GateHandlerError) else default_code
        return err.exit_code if isinstance(err, _GateHandlerError) else runner.EXIT_EXECUTION

    committed: _AuthorizedTarget | None = None
    if auth_result is not None:
        try:
            committed, _ = _write_authorized_json(auth_result.raw_path, final_payload, protected_inputs=protected_inputs, forbidden_targets=forbidden_targets, expected_target=auth_result)
        except (OSError, _GateHandlerError) as exc:
            exit_code = _degrade(exc, "TRIAL_RESULT_WRITE_FAILED")
    if auth_result is not None and auth_json_out is not None and auth_json_out.resolved_path != auth_result.resolved_path:
        try:
            _write_authorized_json(auth_json_out.raw_path, final_payload, protected_inputs=protected_inputs, forbidden_targets=(*forbidden_targets, auth_result.resolved_path), expected_target=auth_json_out)
        except (OSError, _GateHandlerError) as exc:
            exit_code = _degrade(exc, "TRIAL_OUTPUT_WRITE_FAILED")
            if committed is not None:
                try:
                    _write_authorized_json(committed.raw_path, final_payload, protected_inputs=protected_inputs, forbidden_targets=forbidden_targets, expected_target=committed)
                except (OSError, _GateHandlerError):
                    pass
    validate_execution_result_payload(final_payload, require_succeeded=(exit_code == runner.EXIT_SUCCESS), require_identity=(final_payload.get("config_sha256") is not None))
    return final_payload, exit_code


def handle_trial_ledger_adjust(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Execute or dry-run `trial-ledger-adjust` on a persisted trial_family.v1 JSON."""
    dry_run = bool(getattr(args, "dry_run", False))
    raw_run_id = str(getattr(args, "run_id", "") or "")
    invalid_run_id = bool(raw_run_id and ("\x00" in raw_run_id or raw_run_id.strip() != raw_run_id or "/" in raw_run_id or "\\" in raw_run_id or raw_run_id in (".", "..")))
    raw_output_root = str(getattr(args, "output_root", "") or "")
    output_err: _GateHandlerError | None = None
    try:
        if "\x00" in raw_output_root:
            raise ValueError("--output-root path must not contain NUL bytes")
        output = runner._output_dir(_ACTION, runner._resolve_args_output_root(raw_output_root), "" if invalid_run_id else raw_run_id)
    except (OSError, RuntimeError, ValueError) as exc:
        output = runner._output_dir(_ACTION, runner._default_output_root(), "")
        output_err = _precond(str(exc), "TRIAL_OUTPUT_DIR_INVALID")
    run_id, execution_id, adjustment_path = output.parent.parent.name, output.name, output / "trial_ledger" / "adjustment.json"

    family_path, family_bytes, family_sha, raw_payload, read_err = _read_family_input(str(getattr(args, "family", "") or "").strip())
    protected = [family_path] if family_path is not None else []
    auth_result = auth_adj = auth_json_out = None
    if read_err is None or family_path is not None:
        auth_result, auth_adj, auth_json_out, output_err = _authorize_targets(args, output, output_err, protected)

    err = output_err or (_precond(f"Invalid --run-id: {raw_run_id!r}", "TRIAL_INVALID_RUN_ID") if invalid_run_id else read_err)
    if err is None and (auth_result is None or auth_adj is None):
        err = _precond(f"Output directory is unavailable or overlaps a protected path: {output}", "TRIAL_OUTPUT_DIR_INVALID")
    family = None
    if err is None and family_bytes is not None:
        try:
            family = validate_trial_family(raw_payload, method_override=getattr(args, "method", None), alpha_override=getattr(args, "alpha", None))
        except (ValueError, TypeError, TrialFamilyValidationError) as exc:
            err = _precond(str(exc), "TRIAL_FAMILY_INVALID")
    if err is not None:
        return _write_outputs(
            _err_payload(run_id=run_id, execution_id=execution_id, family_sha256=family_sha, dry_run=dry_run, error_code=err.error_code, message=str(err)),
            exit_code=err.exit_code, auth_result=None if output_err is not None else auth_result,
            auth_json_out=None if output_err is not None else auth_json_out, protected_inputs=protected, forbidden_targets=(adjustment_path,),
        )

    assert family is not None and family_sha is not None and auth_result is not None and auth_adj is not None
    result_path = output / "execution_result.json"
    if dry_run:
        states = [classify_member_state(m) for m in family.members]
        pending_count = sum(1 for s in states if s == "pending")
        terminal_count = sum(1 for s in states if s == "terminal_uninferable")
        missing_count = sum(1 for s in states if s == "missing")
        final_payload, exit_code = {
            "schema_version": SCHEMA_VERSION, "command": _ACTION, "run_id": run_id, "execution_id": execution_id, "config_sha256": family_sha,
            "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"},
            "metrics": {"dry_run": True, "family_id": family.family_id, "pool_id": family.pool_id, "family_sha256": family_sha,
                        "method": family.method, "alpha": family.alpha, "attempt_count": len(family.members),
                        "selection_ready": False, "best": None, "pending_count": pending_count,
                        "terminal_uninferable_count": terminal_count, "missing_result_count": missing_count},
            "artifacts": [],
        }, runner.EXIT_SUCCESS
    else:
        adjustment = evaluate_trial_family(family, family_sha256=family_sha)
        try:
            verified_adj, adj_sha = _write_authorized_json(auth_adj.raw_path, adjustment, protected_inputs=protected, forbidden_targets=(result_path,), expected_target=auth_adj)
            artifact_ref = {"path": str(verified_adj.resolved_path), "sha256": adj_sha}
            ready = bool(adjustment["selection_ready"])
            exit_code = runner.EXIT_SUCCESS if ready else runner.EXIT_PRECONDITION
            final_payload = {
                "schema_version": SCHEMA_VERSION, "command": _ACTION, "run_id": run_id, "execution_id": execution_id, "config_sha256": family_sha,
                "execution": {"expected": 1, "completed": int(ready), "failed": int(not ready),
                              "errors": [] if ready else [{"item": _ACTION, "error": f"Family selection blocked: {adjustment['reason']}"}],
                              "status": "succeeded" if ready else "failed"},
                "metrics": {"dry_run": False, **adjustment, "adjustment_summary": artifact_ref, **({} if ready else {"error_code": str(adjustment["reason"])})},
                "artifacts": [{"artifact_type": "trial_ledger_adjustment", **artifact_ref}],
            }
        except _GateHandlerError as exc:
            final_payload, exit_code = _err_payload(run_id=run_id, execution_id=execution_id, family_sha256=family_sha, dry_run=False, error_code=exc.error_code, message=str(exc)), exc.exit_code
        except (OSError, ValueError, RuntimeError) as exc:
            final_payload, exit_code = _err_payload(run_id=run_id, execution_id=execution_id, family_sha256=family_sha, dry_run=False, error_code="TRIAL_LEDGER_EXECUTION_FAILED", message=str(exc)), runner.EXIT_EXECUTION

    return _write_outputs(final_payload, exit_code=exit_code, auth_result=auth_result, auth_json_out=auth_json_out, protected_inputs=protected, forbidden_targets=(adjustment_path,))
