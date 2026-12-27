"""Diagnostics reading, import verdicts, quality gate, and failure/report formatting for `backtest`."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tools.agent_harness import runner
from tools.agent_harness.handlers._backtest_config import (
    _DEFAULT_RULES_MISSING_PRODUCT_HINT, _MISSING_PRODUCT_RULES_TOKENS,
)
from tools.backtest_backends.env import sha256_file
from tools.backtest_backends.launcher import JOB_DIRNAME
from utils.contracts import execution_rules
from utils.contracts.execution_record import IMPORT_VERDICT_FILENAME, BackendId, ExecutionRecordError
from utils.local_outputs import json_compatible
from utils.protected_paths import write_bytes_anchored

_NAUTILUS_DIAGNOSTICS_FILENAME = "diagnostics.json"
_NAUTILUS_DIAG_COUNT_KEYS = (
    "margin_clipped_events", "liquidation_count", "open_deferred_rolls_at_end", "lot_floored_to_zero_events",
)
_CRYPTO_PERP_DIAG_COUNT_KEYS = (
    "liquidation_count", "margin_clipped_events", "below_min_qty_events", "below_min_notional_events",
    "step_rounded_to_zero_events", "l2_depth_rejected_events", "duplicate_funding_rows_skipped",
)


def _write_json_anchored(
    path: Path, payload: Any, *, protected: Sequence[Path], label: str, must_be_under: Path | None = None,
) -> None:
    encoded = (json.dumps(json_compatible(payload), ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")
    write_bytes_anchored(path, encoded, protected=protected, label=label, must_be_under=must_be_under)


def _complete_result_anchored(
    result: runner.HarnessResult, *, protected: Sequence[Path], output_root: Path | None, json_out: str = "",
) -> runner.HarnessResult:
    payload = result.to_dict()
    for summary_path in runner._result_output_paths(result.output_dir, ""):
        _write_json_anchored(summary_path, payload, protected=protected, label="summary_path", must_be_under=output_root)
    if json_out:
        _write_json_anchored(Path(json_out).expanduser(), payload, protected=protected, label="--json-out")
    return result


def _opt_nonneg_int(val: Any) -> int | None:
    return None if (isinstance(val, bool) or not isinstance(val, int) or val < 0) else val


def _read_nautilus_diagnostics(record_dir: Path) -> tuple[str | None, dict[str, int | None]]:
    defaults: dict[str, int | None] = {"rejected_orders_count": None, **{k: None for k in _NAUTILUS_DIAG_COUNT_KEYS}}
    try:
        log_path = record_dir.parent / JOB_DIRNAME / "runner.log"
        if log_path.is_symlink():
            return None, defaults
        if log_path.is_file():
            log_raw = json.loads(log_path.read_text(encoding="utf-8"))
            if not isinstance(log_raw, Mapping) or log_raw.get("diagnostics_write_error") is not None:
                return None, defaults
        diag_path = record_dir.parent / _NAUTILUS_DIAGNOSTICS_FILENAME
        if diag_path.is_symlink() or not diag_path.is_file():
            return None, defaults
        raw = json.loads(diag_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, defaults
    if not isinstance(raw, Mapping):
        return None, defaults
    rej = raw.get("rejected_orders")
    counts = {
        "rejected_orders_count": len(rej) if isinstance(rej, list) else None,
        **{k: _opt_nonneg_int(raw.get(k)) for k in _NAUTILUS_DIAG_COUNT_KEYS},
    }
    return str(diag_path), counts


def _read_crypto_perp_diagnostics(record_dir: Path) -> tuple[str | None, dict[str, int | None]]:
    defaults: dict[str, int | None] = {k: None for k in _CRYPTO_PERP_DIAG_COUNT_KEYS}
    diag_path = record_dir.parent / _NAUTILUS_DIAGNOSTICS_FILENAME
    if diag_path.is_symlink() or not diag_path.is_file():
        return None, defaults
    try:
        raw = json.loads(diag_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, defaults
    if not isinstance(raw, Mapping):
        return None, defaults
    return str(diag_path), {k: _opt_nonneg_int(raw.get(k)) for k in _CRYPTO_PERP_DIAG_COUNT_KEYS}


def _write_import_verdict(
    record_manifest: Path, *, record_sha256: str, run_key: str | None,
    ok: bool, failed_check_id: str | None, gate_passed: bool | None, protected: Sequence[Path] = (),
) -> None:
    if record_manifest.is_symlink() or sha256_file(record_manifest) != record_sha256:
        raise ExecutionRecordError("record.json changed during backtest import")
    exec_parent = record_manifest.parent.parent
    _write_json_anchored(
        exec_parent / IMPORT_VERDICT_FILENAME,
        {"record_sha256": record_sha256, "run_key": run_key, "ok": ok, "failed_check_id": failed_check_id, "gate_passed": gate_passed},
        protected=protected, label=IMPORT_VERDICT_FILENAME, must_be_under=exec_parent,
    )


def _evaluate_backtest_gate(pm: Any, loss_summary: Any, gate_cfg: Mapping[str, float]) -> tuple[bool, list[dict[str, Any]]]:
    specs = (
        ("min_sharpe", pm.sharpe, lambda actual, limit: actual >= limit),
        ("max_drawdown", pm.drawdown, lambda actual, limit: actual <= limit),
        ("max_abs_weight_deviation", loss_summary.max_abs_deviation, lambda actual, limit: actual <= limit),
    )
    missing_ref_rows = int(getattr(loss_summary, "missing_reference_rows", 0) or 0)
    loss_status = str(getattr(loss_summary, "status", "ok") or "ok")
    checks = []
    for key, actual, compare in specs:
        if key not in gate_cfg:
            continue
        limit = gate_cfg[key]
        if key == "max_abs_weight_deviation" and loss_status == "not_applicable":
            checks.append({"id": key, "passed": False, "actual": None, "threshold": limit, "reason": "target-weight reconciliation is not_applicable in event-driven mode"})
            continue
        if key == "max_abs_weight_deviation" and missing_ref_rows > 0:
            reason = (
                "no valid reconciliation samples" if actual is None
                else f"incomplete reconciliation evidence ({missing_ref_rows} row(s) missing reference price)"
            )
            checks.append({"id": key, "passed": False, "actual": actual, "threshold": limit, "reason": reason})
            continue
        check = {"id": key, "passed": actual is not None and compare(actual, limit), "actual": actual, "threshold": limit}
        if actual is None:
            check["reason"] = "no valid reconciliation samples" if key == "max_abs_weight_deviation" else "metric is undefined"
        checks.append(check)
    return all(c["passed"] for c in checks), checks


def _record_metrics_dict(pm: Any) -> dict[str, Any]:
    return {
        "status": pm.status, "n_days": pm.n_days, "n_periods": pm.n_periods, "book": pm.book, "capital_base": pm.capital_base,
        "sharpe": pm.sharpe, "returns": pm.returns, "drawdown": pm.drawdown, "turnover": pm.turnover, "margin_bps": pm.margin_bps, "fitness": pm.fitness,
        "yearly": [{"year": y.year, "n_days": y.n_days, "sharpe": y.sharpe, "returns": y.returns, "turnover": y.turnover, "drawdown": y.drawdown} for y in pm.yearly],
    }


def _finish_fail(
    *, action: str, output_dir: Path, run_id: str, cmd: list[str], started_at: str, artifacts: list[dict[str, Any]],
    json_out: str, reason: str, exit_code: int, message: str, backend: str,
    metrics: dict[str, Any] | None = None, backend_version: str | None = None, stdout_tail: str = "", stderr_tail: str = "",
    write_summary: bool = True, protected: Sequence[Path] = (), output_root: Path | None = None,
) -> runner.HarnessResult:
    merged_metrics = {"error": message, **(metrics or {})}
    if backend:
        merged_metrics.setdefault("backend", backend)
    res = runner._failure_result(
        action=action, mode="local", output_dir=output_dir, run_id=run_id, command=cmd, started_at=started_at,
        reason=reason, exit_code=exit_code, metrics=merged_metrics, artifacts=artifacts,
        stdout_tail=stdout_tail, stderr_tail=stderr_tail or message, backend=backend, backend_version=backend_version,
    )
    res.error["message"] = message
    try:
        if write_summary:
            if output_root is not None:
                return _complete_result_anchored(res, protected=protected, output_root=output_root, json_out=json_out)
            return runner._complete_result(res, json_out=json_out)
        if json_out:
            _write_json_anchored(Path(json_out).expanduser(), res.to_dict(), protected=protected, label="--json-out")
    except ValueError as exc:
        res.artifacts = []
        res.error["message"] = f"{message}; output write refused: {exc}"
    return res


def _build_backtest_report(
    *, backend_id: BackendId, sig_manifest: Any, snap: Any, record_dir: Path, run_key: str | None, reused: bool,
    import_res: Any, pm: Any, gate_passed: bool, gate_checks: list[dict[str, Any]], artifacts: list[dict[str, Any]],
) -> dict[str, Any]:
    artifacts.extend([
        {"artifact_type": "execution_record", "path": str(record_dir)},
        {"artifact_type": "execution_loss_report", "path": str(import_res.report_path)},
        {"artifact_type": "execution_loss_deviations", "path": str(import_res.deviations_path)},
        {"artifact_type": "snapshot_manifest", "path": str(snap.manifest_path)},
    ])
    metrics: dict[str, Any] = {
        "backend": backend_id.value, "bundle_hash": sig_manifest.bundle_hash, "snapshot_manifest_sha256": snap.manifest_sha256,
        "run_key": run_key, "reused": reused, "record_metrics": _record_metrics_dict(pm),
        "reconciliation": asdict(import_res.reconciliation_summary), "import_checks": [asdict(c) for c in import_res.checks],
        "gate": {"passed": gate_passed, "checks": gate_checks},
    }
    if backend_id == BackendId.NAUTILUS:
        metrics["diagnostics_path"], metrics["diagnostics"] = _read_nautilus_diagnostics(record_dir)
    elif backend_id == BackendId.CRYPTO_PERP_NATIVE:
        metrics["diagnostics_path"], metrics["diagnostics"] = _read_crypto_perp_diagnostics(record_dir)
    rec_meta = import_res.record.metadata
    if rec_meta.strategy_source_sha256 is not None:
        metrics["strategy_source_sha256"] = rec_meta.strategy_source_sha256
    if rec_meta.strategy_params_sha256 is not None:
        metrics["strategy_params_sha256"] = rec_meta.strategy_params_sha256
    return metrics


def _format_backtest_error_message(exc: Exception, *, backend_id: BackendId | None, cfg_bt: Mapping[str, Any]) -> str:
    msg = str(exc)
    if backend_id == BackendId.NAUTILUS and not cfg_bt.get("rules_path") and (
        isinstance(exc, execution_rules.ExecutionRulesError) or any(tok in msg for tok in _MISSING_PRODUCT_RULES_TOKENS)
    ):
        return f"{msg} ({_DEFAULT_RULES_MISSING_PRODUCT_HINT})"
    return msg
