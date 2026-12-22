"""Build Harness results and manage bound subprocess execution."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from tools.agent_harness import metrics_parsers, run_result
from tools.agent_harness.result_content import validate_bound_content
from tools.agent_harness._json_io import _safe_read_json as _safe_read_json
from utils.contracts.execution_result import backtest_metric_errors

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT


def _is_package_install(root: Path) -> bool:
    return any(part in ("site-packages", "dist-packages") for part in root.parts)


DEFAULT_OUTPUT_ROOT = (
    (Path.cwd().resolve() if _is_package_install(PACKAGE_ROOT) else REPO_ROOT)
    / "outputs"
    / "agent_harness"
)
DEFAULT_MONITOR_DB = (
    (Path.cwd().resolve() if _is_package_install(PACKAGE_ROOT) else REPO_ROOT)
    / "data"
    / "duckdb"
    / "analysis_results.duckdb"
)
_INITIAL_DEFAULT_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT
_INITIAL_DEFAULT_MONITOR_DB = DEFAULT_MONITOR_DB

EXIT_SUCCESS = 0
EXIT_PRECONDITION = 2
EXIT_EXECUTION = 3
EXIT_QUALITY_GATE = 4
EXIT_INDETERMINATE = 5


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tail(value: str, limit: int = 4000) -> str:
    if len(value) <= limit:
        return value
    return value[-limit:]


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    from utils.local_outputs import write_json
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)


def _is_external_workspace() -> bool:
    repo_root = Path(REPO_ROOT).resolve()
    cwd = Path.cwd().resolve()
    return _is_package_install(repo_root) or (
        repo_root == PACKAGE_ROOT.resolve() and not cwd.is_relative_to(repo_root)
    )


def _workspace_root(
    *,
    repo_root: Path | None = None,
    package_root: Path | None = None,
) -> Path:
    if repo_root is None:
        repo_root = Path(REPO_ROOT)
    resolved_repo = Path(repo_root).resolve()
    resolved_pkg = Path(package_root or PACKAGE_ROOT).resolve()
    cwd = Path.cwd().resolve()
    if _is_package_install(resolved_repo):
        return cwd
    if resolved_repo != resolved_pkg:
        return resolved_repo
    if cwd.is_relative_to(resolved_repo):
        return resolved_repo
    return cwd


def _execution_task_root() -> Path | None:
    if _is_package_install(Path(REPO_ROOT).resolve()):
        return Path.cwd().resolve()
    return None


def _default_output_root() -> Path:
    if DEFAULT_OUTPUT_ROOT != _INITIAL_DEFAULT_OUTPUT_ROOT:
        return Path(DEFAULT_OUTPUT_ROOT)
    if _is_external_workspace():
        return Path.cwd().resolve() / "outputs" / "agent_harness"
    return Path(DEFAULT_OUTPUT_ROOT)


def _default_monitor_db() -> Path:
    if DEFAULT_MONITOR_DB != _INITIAL_DEFAULT_MONITOR_DB:
        return Path(DEFAULT_MONITOR_DB)
    if _is_external_workspace():
        return Path.cwd().resolve() / "data" / "duckdb" / "analysis_results.duckdb"
    return Path(DEFAULT_MONITOR_DB)


def _default_task_root() -> Path:
    return _workspace_root()


def _subprocess_cwd() -> Path:
    if _is_external_workspace():
        return Path.cwd().resolve()
    return Path(REPO_ROOT)


def _subprocess_env(environment: Mapping[str, str] | None) -> dict[str, str] | None:
    if environment is None:
        return None
    env = dict(environment)
    if _is_external_workspace() and not _is_package_install(PACKAGE_ROOT):
        pkg = str(PACKAGE_ROOT.resolve())
        existing = env.get("PYTHONPATH", "")
        parts = [part for part in existing.split(os.pathsep) if part]
        if pkg not in parts:
            env["PYTHONPATH"] = os.pathsep.join((*parts, pkg)) if parts else pkg
    return env


def _resolve_repo_relative_path(raw_path: str) -> Path:
    candidate = Path(str(raw_path or "")).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (_workspace_root() / candidate).resolve()


def _resolve_slot_declaration_path(
    raw_slot: str,
    *,
    config_path: Path | None = None,
    repo_root: Path | None = None,
    package_root: Path | None = None,
) -> Path:
    """Resolve relative slot declarations identically across preflight, worker, and validation."""
    from utils.slots import resolve_slot_declaration_path

    effective_repo_root = Path(REPO_ROOT) if repo_root is None else repo_root
    effective_package_root = PACKAGE_ROOT if package_root is None else package_root
    return resolve_slot_declaration_path(
        raw_slot,
        config_path=config_path,
        repo_root=effective_repo_root,
        package_root=effective_package_root,
    )


def _bound_result_metrics(path, *, action, run_id, execution_id, source_sha256,
                          config_payload=None, config_path=None, default_config=None,
                          stdout="", stderr="", factor=None, pools=(), use_dynamic=False,
                          materialize_only=False, mining_only=False,
                          slot_config=None, slot_id=None, frequency=None, market_db=None):
    payload = run_result.read_execution_result(
        path, command=action, run_id=run_id, execution_id=execution_id,
        source_sha256=source_sha256,
    )
    raw = payload["metrics"]
    if action == "factor-synthesis":
        for key in ("ic_summaries", "backtest_runs", "synthesis_diagnostics", "benchmark_reports"):
            if not isinstance(raw.get(key, []), list) or any(not isinstance(item, dict) for item in raw.get(key, [])):
                raise ValueError(f"invalid synthesis result field: {key}")
        top_k = (config_payload or {}).get("performance_evaluation", {}).get("top_k_strategy", {})
        if payload["execution"]["status"] == "succeeded" and top_k.get("enabled"):
            backtest_runs = raw.get("backtest_runs", [])
            valid_runs = [
                item for item in backtest_runs
                if "error" not in item and not backtest_metric_errors(item)
            ]
            if not valid_runs:
                raise ValueError("backtest_metrics_missing")
            for item in backtest_runs:
                if item not in valid_runs:
                    raise ValueError(
                        f"backtest_candidate_failed: trial_id={item.get('trial_id')!r}, error={item.get('error')!r}"
                    )
            expected_trials = run_result.expected_backtest_trials(
                config_payload or {}, config_path=config_path, metrics=raw
            )
            if expected_trials:
                expected_by_id = {item["trial_id"]: item for item in expected_trials}
                expected_ids = [item["trial_id"] for item in expected_trials]
                expected_id_set = set(expected_ids)
                non_reranker_runs = [
                    item for item in backtest_runs if not item.get("local_reranker_profile")
                ]
                seen_run_trials: set[str] = set()
                for item in non_reranker_runs:
                    tid = str(item.get("trial_id") or "").strip()
                    if not tid:
                        raise ValueError("backtest_candidate_missing_trial_id")
                    if tid in seen_run_trials:
                        raise ValueError(f"backtest_candidate_duplicate: trial_id={tid!r}")
                    if tid not in expected_id_set:
                        raise ValueError(f"backtest_candidate_unexpected: trial_id={tid!r}")
                    exp = expected_by_id[tid]
                    run_result._validate_trial_selection_fields(
                        item,
                        expected=exp,
                        context=f"backtest_candidate({tid})",
                        require_fields=True,
                    )
                    if item.get("factor_name") is not None:
                        fname = str(item.get("factor_name") or "").strip()
                        if fname != exp["factor_name"]:
                            raise ValueError(
                                f"backtest_candidate({tid}) factor_name mismatch: "
                                f"{fname!r} != {exp['factor_name']!r}"
                            )
                    ret_art = item.get("return_series_artifact")
                    if isinstance(ret_art, Mapping):
                        if ret_art.get("trial_id") is not None:
                            rtid = str(ret_art.get("trial_id") or "").strip()
                            if rtid != tid:
                                raise ValueError(
                                    f"backtest_candidate({tid}) return_series_artifact trial_id mismatch: {rtid!r}"
                                )
                        run_result._validate_trial_selection_fields(
                            ret_art,
                            expected=exp,
                            context=f"backtest_candidate({tid}).return_series_artifact",
                            require_fields=False,
                            check_synthesis_name=False,
                        )
                    seen_run_trials.add(tid)
                missing_run_trials = [tid for tid in expected_ids if tid not in seen_run_trials]
                if missing_run_trials:
                    raise ValueError(
                        f"backtest_candidate_missing: expected trial_id(s) {missing_run_trials}"
                    )

                bundle_expected_trials = [
                    item for item in expected_trials if item.get("method") != "pca"
                ]
                bundle_expected_ids = [item["trial_id"] for item in bundle_expected_trials]
                if bundle_expected_ids:
                    bundle_expected_by_id = {
                        item["trial_id"]: item for item in bundle_expected_trials
                    }
                    bundle_expected_set = set(bundle_expected_ids)
                    raw_bundles = raw.get("strategy_bundles")
                    if not isinstance(raw_bundles, list) or not raw_bundles:
                        raise ValueError(
                            f"strategy_bundle_missing_for_trials: {bundle_expected_ids}"
                        )
                    primary_sb = raw.get("strategy_bundle")
                    if not isinstance(primary_sb, Mapping):
                        raise ValueError("strategy_bundle_primary_missing")
                    seen_bundle_trials: set[str] = set()
                    bundle_dir_by_trial: Dict[str, str] = {}
                    for sb in raw_bundles:
                        if not isinstance(sb, Mapping):
                            raise ValueError("strategy_bundle_entry_invalid")
                        tid = str(sb.get("trial_id") or "").strip()
                        if not tid:
                            raise ValueError("strategy_bundle_missing_trial_id")
                        if tid in seen_bundle_trials:
                            raise ValueError(f"strategy_bundle_duplicate_trial_id: {tid!r}")
                        if tid not in bundle_expected_set:
                            raise ValueError(f"strategy_bundle_unexpected_trial_id: {tid!r}")
                        run_result._validate_trial_selection_fields(
                            sb,
                            expected=bundle_expected_by_id[tid],
                            context=f"strategy_bundles({tid})",
                            require_fields=True,
                        )
                        seen_bundle_trials.add(tid)
                        bundle_dir_by_trial[tid] = str(Path(str(sb.get("bundle_dir") or "")).resolve())
                    missing_bundle_trials = [
                        tid for tid in bundle_expected_ids if tid not in seen_bundle_trials
                    ]
                    if missing_bundle_trials:
                        raise ValueError(
                            f"strategy_bundle_missing_for_trials: {missing_bundle_trials}"
                        )
                    primary_tid = str(primary_sb.get("trial_id") or "").strip()
                    if not primary_tid:
                        raise ValueError("strategy_bundle_primary_missing_trial_id")
                    if primary_tid not in bundle_expected_set:
                        raise ValueError(
                            f"strategy_bundle_primary_unexpected_trial_id: {primary_tid!r}"
                        )
                    run_result._validate_trial_selection_fields(
                        primary_sb,
                        expected=bundle_expected_by_id[primary_tid],
                        context=f"strategy_bundle({primary_tid})",
                        require_fields=True,
                    )
                    sb_artifacts = [
                        art for art in payload.get("artifacts", [])
                        if isinstance(art, Mapping) and art.get("artifact_type") == "strategy_bundle"
                    ]
                    artifact_trials: set[str] = set()
                    for art in sb_artifacts:
                        bdir = Path(str(art.get("bundle_dir") or "")).resolve()
                        manifest_data = _safe_read_json(bdir / "manifest.json") or {}
                        rebal = manifest_data.get("rebalance_config") or {}
                        manifest_tid = str(rebal.get("trial_id") or "").strip()
                        if not manifest_tid:
                            raise ValueError(
                                f"strategy_bundle_manifest_missing_trial_id: {bdir}"
                            )
                        if manifest_tid in artifact_trials:
                            raise ValueError(
                                f"strategy_bundle_artifact_duplicate_trial_id: {manifest_tid!r}"
                            )
                        if manifest_tid not in bundle_expected_set:
                            raise ValueError(
                                f"strategy_bundle_artifact_unexpected_trial_id: {manifest_tid!r}"
                            )
                        if bundle_dir_by_trial.get(manifest_tid) != str(bdir):
                            raise ValueError(
                                f"strategy_bundle_trial_dir_mismatch: {manifest_tid!r}"
                            )
                        run_result._validate_trial_selection_fields(
                            rebal,
                            expected=bundle_expected_by_id[manifest_tid],
                            context=f"strategy_bundle_manifest({manifest_tid})",
                            require_fields=True,
                        )
                        artifact_trials.add(manifest_tid)
                    missing_art_trials = [
                        tid for tid in bundle_expected_ids if tid not in artifact_trials
                    ]
                    if missing_art_trials:
                        raise ValueError(
                            f"strategy_bundle_artifact_missing_for_trials: {missing_art_trials}"
                        )
    execution = payload["execution"]
    if execution["status"] == "succeeded":
        validate_bound_content(
            action, raw, execution["completed"], config=config_payload, config_path=config_path,
            default_config=default_config, factor=factor, pools=pools, use_dynamic=use_dynamic,
            materialize_only=materialize_only, mining_only=mining_only,
            slot_config=slot_config, slot_id=slot_id, frequency=frequency, market_db=market_db,
            artifacts=payload["artifacts"],
        )
    if action == "factor-synthesis":
        metrics = metrics_parsers._assemble_factor_synthesis_metrics(
            config_payload or {}, raw.get("ic_summaries", []), raw.get("backtest_runs", []),
            raw.get("synthesis_diagnostics", []), raw.get("benchmark_reports", []),
            metrics_parsers._extract_neutralized_input_warnings(stdout, stderr),
        )
        if isinstance(raw.get("strategy_bundle"), dict):
            metrics["strategy_bundle"] = raw["strategy_bundle"]
        if isinstance(raw.get("strategy_bundles"), list):
            metrics["strategy_bundles"] = raw["strategy_bundles"]
    else:
        metrics = dict(raw)
    metrics["execution"] = execution
    metrics["_execution_failed"] = payload["execution"]["status"] != "succeeded"
    metrics["_artifacts"] = payload["artifacts"]
    return metrics


@dataclass
class HarnessResult:
    action: str
    ok: bool
    exit_code: int
    status: str
    reason: str
    mode: str
    output_dir: Path
    command: List[str]
    metrics: Dict[str, Any]
    artifacts: List[Dict[str, Any]]
    warnings: List[str]
    stdout_tail: str = ""
    stderr_tail: str = ""
    started_at: str = ""
    finished_at: str = ""
    elapsed_sec: float = 0.0
    run_id: str = ""
    error: Dict[str, Any] | None = None
    backend: str | None = None
    backend_version: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        summary_path = self.output_dir / "summary.json"
        payload: Dict[str, Any] = {
            "ok": self.ok,
            "command": {
                "name": self.action,
                "argv": list(self.command),
                "mode": self.mode,
                "run_id": self.run_id,
            },
            "summary": {
                "action": self.action,
                "status": self.status,
                "reason": self.reason,
                "output_dir": str(self.output_dir),
                "summary_path": str(summary_path),
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_sec": self.elapsed_sec,
            },
            "artifacts": list(self.artifacts),
            "metrics": dict(self.metrics),
            "warnings": list(self.warnings),
            "exit_code": self.exit_code,
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "error": self.error,
        }
        if self.backend is not None or self.backend_version is not None:
            payload["backend"] = self.backend
            payload["backend_version"] = self.backend_version
        return payload


def _output_dir(action: str, output_root: Path, run_id: str) -> Path:
    if run_id:
        suffix = run_id
    else:
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = output_root / action / suffix
    # These two producers already create their own bound execution result attempt.
    if action in {"single-factor-analysis", "factor-synthesis"}:
        return root
    return root / "attempts" / uuid.uuid4().hex


def _success_result(
    *,
    action: str,
    mode: str,
    output_dir: Path,
    run_id: str,
    command: Sequence[str],
    started_at: str,
    metrics: Dict[str, Any],
    artifacts: List[Dict[str, Any]],
    warnings: List[str] | None = None,
    reason: str = "ok",
    stdout_tail: str = "",
    stderr_tail: str = "",
    backend: str | None = None,
    backend_version: str | None = None,
) -> HarnessResult:
    finished_at = _utc_now()
    started_dt = datetime.fromisoformat(started_at)
    finished_dt = datetime.fromisoformat(finished_at)
    return HarnessResult(
        action=action,
        ok=True,
        exit_code=EXIT_SUCCESS,
        status="succeeded" if mode == "subprocess" else mode,
        reason=reason,
        mode=mode,
        output_dir=output_dir,
        command=list(command),
        metrics=metrics,
        artifacts=artifacts,
        warnings=list(warnings or []),
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        started_at=started_at,
        finished_at=finished_at,
        elapsed_sec=max((finished_dt - started_dt).total_seconds(), 0.0),
        run_id=run_id,
        backend=backend,
        backend_version=backend_version,
    )


def _failure_result(
    *,
    action: str,
    mode: str,
    output_dir: Path,
    run_id: str,
    command: Sequence[str],
    started_at: str,
    reason: str,
    exit_code: int,
    metrics: Dict[str, Any],
    artifacts: List[Dict[str, Any]],
    warnings: List[str] | None = None,
    stdout_tail: str = "",
    stderr_tail: str = "",
    backend: str | None = None,
    backend_version: str | None = None,
) -> HarnessResult:
    finished_at = _utc_now()
    started_dt = datetime.fromisoformat(started_at)
    finished_dt = datetime.fromisoformat(finished_at)
    return HarnessResult(
        action=action,
        ok=False,
        exit_code=exit_code,
        status="failed",
        reason=reason,
        mode=mode,
        output_dir=output_dir,
        command=list(command),
        metrics=metrics,
        artifacts=artifacts,
        warnings=list(warnings or []),
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        started_at=started_at,
        finished_at=finished_at,
        elapsed_sec=max((finished_dt - started_dt).total_seconds(), 0.0),
        run_id=run_id,
        error={"code": reason, "message": reason, "details": dict(metrics)},
        backend=backend,
        backend_version=backend_version,
    )


def _result_output_paths(output_dir: Path, json_out: str) -> list[Path]:
    paths = [output_dir / "summary.json"]
    if output_dir.parent.name == "attempts":
        paths.append(output_dir.parent.parent / "summary.json")
    if json_out:
        paths.append(Path(json_out).expanduser().resolve())
    return paths


def _complete_result(result: HarnessResult, json_out: str = "") -> HarnessResult:
    payload = result.to_dict()
    for path in _result_output_paths(result.output_dir, json_out):
        _write_json(path, payload)
    return result


def _missing_config_result(
    *,
    action: str,
    label: str,
    output_dir: Path,
    run_id: str,
    command: Sequence[str],
    started_at: str,
    config_path: Path,
    default_rel_path: tuple[str, ...],
    artifacts: List[Dict[str, Any]],
    json_out: str = "",
) -> HarnessResult:
    default_path = REPO_ROOT.joinpath(*default_rel_path).resolve()
    msg = (
        f"Default {label} config not found: {config_path}. Pass --config <path> explicitly."
        if config_path == default_path
        else f"{label.capitalize()} config not found: {config_path}. Pass a valid --config <path>."
    )
    result = _failure_result(
        action=action,
        mode="preflight",
        output_dir=output_dir,
        run_id=run_id,
        command=command,
        started_at=started_at,
        reason="missing_config",
        exit_code=EXIT_PRECONDITION,
        metrics={"missing_path": str(config_path), "error": msg},
        artifacts=artifacts,
        stderr_tail=msg,
    )
    result.error["message"] = msg
    return _complete_result(result, json_out=json_out)


def _fake_result(
    *,
    action: str,
    fake_result: str,
    output_dir: Path,
    run_id: str,
    started_at: str,
    command: Sequence[str],
    json_out: str = "",
) -> HarnessResult:
    artifacts = [{"artifact_type": "summary", "path": str(output_dir / "summary.json")}]
    if fake_result == "success":
        return _complete_result(
            _success_result(
                action=action,
                mode="fake",
                output_dir=output_dir,
                run_id=run_id,
                command=command,
                started_at=started_at,
                metrics={"fake_result": fake_result},
                artifacts=artifacts,
            ),
            json_out=json_out,
        )
    if fake_result == "alignment_failed":
        return _complete_result(
            _failure_result(
                action=action,
                mode="fake",
                output_dir=output_dir,
                run_id=run_id,
                command=command,
                started_at=started_at,
                reason="alignment_threshold_failed",
                exit_code=EXIT_QUALITY_GATE,
                metrics={"fake_result": fake_result, "alignment_status": "failed"},
                artifacts=artifacts,
            ),
            json_out=json_out,
        )
    if fake_result == "degraded":
        return _complete_result(
            _failure_result(
                action=action,
                mode="fake",
                output_dir=output_dir,
                run_id=run_id,
                command=command,
                started_at=started_at,
                reason="research_metrics_degraded",
                exit_code=EXIT_QUALITY_GATE,
                metrics={"fake_result": fake_result, "oos_non_degraded": False},
                artifacts=artifacts,
            ),
            json_out=json_out,
        )
    return _complete_result(
        _failure_result(
            action=action,
            mode="fake",
            output_dir=output_dir,
            run_id=run_id,
            command=command,
            started_at=started_at,
            reason="command_failed",
            exit_code=EXIT_EXECUTION,
            metrics={"fake_result": fake_result},
            artifacts=artifacts,
        ),
        json_out=json_out,
    )


def _kill_process_group(pgid: int) -> None:
    """Kill the entire process group by PGID."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass
    import time

    time.sleep(0.5)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


def _build_extra_metrics(
    success_metrics_builder, stdout: str, stderr: str
) -> Dict[str, Any]:
    if not success_metrics_builder:
        return {}
    return success_metrics_builder(stdout or "", stderr or "") or {}


def _classify_subprocess_failure(
    *,
    action: str,
    subprocess_exit_code: int,
    extra_metrics: Mapping[str, Any],
) -> tuple[str, int, str]:
    if (
        action == "symbolic-factor-mining"
        and str(extra_metrics.get("failure_reason") or "") == "data_preflight_failed"
    ):
        # Data backend unreachable (e.g. unmounted volume): structured code so
        # operators and the task manager can distinguish it from real
        # execution failures and avoid burning further runs.
        return "data_preflight_failed", EXIT_EXECUTION, "data_preflight_failed"
    if action == "symbolic-factor-mining" and subprocess_exit_code == EXIT_QUALITY_GATE:
        post_rerank = extra_metrics.get("post_rerank")
        if (
            isinstance(post_rerank, Mapping)
            and post_rerank.get("dual_gate_passed") is False
        ):
            detail = str(
                post_rerank.get("quality_gate_failure_reason")
                or extra_metrics.get("failure_reason")
                or post_rerank.get("selected_reason")
                or "post_rerank_quality_gate_failed"
            )
            return "post_rerank_quality_gate_failed", EXIT_QUALITY_GATE, detail
        detail = str(
            extra_metrics.get("failure_reason") or "symbolic_quality_gate_failed"
        )
        return "symbolic_quality_gate_failed", EXIT_QUALITY_GATE, detail
    if (
        action == "single-factor-analysis"
        and subprocess_exit_code == EXIT_QUALITY_GATE
        and str(extra_metrics.get("failure_reason") or "") == "causal_fast_path_gate_failed"
    ):
        return "causal_fast_path_gate_failed", EXIT_QUALITY_GATE, "causal_fast_path_gate_failed"
    if subprocess_exit_code == EXIT_PRECONDITION:
        reason = str(extra_metrics.get("failure_reason") or "invalid_config")
        detail = str(
            extra_metrics.get("error")
            or extra_metrics.get("failure_reason")
            or "precondition_failed"
        )
        return reason, EXIT_PRECONDITION, detail
    return "command_failed", EXIT_EXECUTION, ""


def _run_subprocess(**kwargs) -> HarnessResult:
    from utils.output_paths import execution_environment
    command = kwargs["command"]
    if "--result-out" in command:
        attempt = Path(command[command.index("--result-out") + 1]).parent
    else:
        attempt = kwargs["output_dir"]
        if attempt.parent.name != "attempts":
            attempt = attempt / "attempts" / uuid.uuid4().hex
    try:
        with execution_environment(attempt, task_root=_execution_task_root()) as (environment, leases):
            if "--config" in command:
                source = Path(command[command.index("--config") + 1])
                if source.is_file():
                    config_dir = attempt / "config"
                    config_dir.mkdir(exist_ok=True)
                    if source.suffix.lower() in {".yaml", ".yml"}:
                        from utils.config.schemas.synthesis import load_synthesis_config_dict

                        payload = load_synthesis_config_dict(source)
                        (config_dir / "source.json").write_text(
                            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
                            encoding="utf-8",
                        )
                    else:
                        (config_dir / "source.json").write_bytes(source.read_bytes())
                        payload = json.loads(source.read_text(encoding="utf-8"))
                    settings = payload.get("output_settings", {})
                    if isinstance(settings, dict) and settings.get("diagnostic_logs") is True:
                        environment["QUANT_DEBUG_OUTPUTS"] = "1"
            result = _run_subprocess_body(
                **kwargs, environment=_subprocess_env(environment), leases=leases
            )
            if not result.ok:
                raise subprocess.CalledProcessError(result.exit_code, command)
    except subprocess.CalledProcessError:
        if "result" not in locals():
            raise
    return result


def _run_subprocess_body(
    *,
    action: str,
    output_dir: Path,
    run_id: str,
    command: Sequence[str],
    timeout_sec: int,
    started_at: str,
    artifacts: List[Dict[str, Any]],
    json_out: str,
    success_metrics_builder=None,
    environment=None, leases=(),
) -> HarnessResult:
    from utils.file_lock import subprocess_lease_kwargs

    popen = subprocess.Popen(
        list(command),
        cwd=str(_subprocess_cwd()),
        env=environment,
        **subprocess_lease_kwargs(leases),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = popen.communicate(timeout=timeout_sec)
        proc = subprocess.CompletedProcess(
            list(command), popen.returncode, stdout, stderr
        )
    except subprocess.TimeoutExpired:
        _kill_process_group(popen.pid)
        stdout, stderr = "", ""
        try:
            stdout, stderr = popen.communicate(timeout=5)
        except Exception:
            pass
        return _complete_result(
            _failure_result(
                action=action,
                mode="subprocess",
                output_dir=output_dir,
                run_id=run_id,
                command=command,
                started_at=started_at,
                reason="timeout",
                exit_code=EXIT_EXECUTION,
                metrics={"timeout_sec": timeout_sec},
                artifacts=artifacts,
                stdout_tail=_tail(stdout or ""),
                stderr_tail=_tail((stderr or "") + "\ncommand_timeout"),
            ),
            json_out=json_out,
        )

    except BaseException:
        _kill_process_group(popen.pid)
        try:
            popen.communicate(timeout=5)
        except BaseException:
            pass
        raise

    try:
        extra_metrics = _build_extra_metrics(
            success_metrics_builder, proc.stdout or "", proc.stderr or ""
        )
    except Exception as exc:
        return _complete_result(
            _failure_result(
                action=action, mode="subprocess", output_dir=output_dir, run_id=run_id,
                command=command, started_at=started_at, reason="invalid_execution_result",
                exit_code=EXIT_EXECUTION, artifacts=artifacts,
                metrics={"subprocess_exit_code": proc.returncode, "result_error": str(exc)},
                stdout_tail=_tail(proc.stdout), stderr_tail=_tail(proc.stderr),
            ), json_out=json_out,
        )
    structured_warnings = list(extra_metrics.pop("_warnings", []))
    artifacts.extend(extra_metrics.pop("_artifacts", []))
    execution_failed = extra_metrics.pop("_execution_failed", False)

    if proc.returncode != 0 or execution_failed:
        store_failure = (
            extra_metrics.pop("_bar_store_failure", None)
            if action == "single-factor-analysis" and "--bar-results-db" in command else None
        )
        metrics = {"subprocess_exit_code": proc.returncode, **extra_metrics}
        stderr_tail = proc.stderr
        if store_failure is not None:
            mode, reason, exit_code = "results_db", store_failure["code"], store_failure["exit_code"]
            metrics.update(store_failure["details"])
        else:
            mode = "subprocess"
            reason, exit_code, failure_detail = _classify_subprocess_failure(
                action=action,
                subprocess_exit_code=int(proc.returncode),
                extra_metrics=extra_metrics,
            )
            if failure_detail:
                if exit_code == EXIT_PRECONDITION:
                    metrics.setdefault("failure_reason", reason)
                    metrics.setdefault("error", failure_detail)
                else:
                    metrics["failure_reason"] = failure_detail
                if failure_detail not in (stderr_tail or ""):
                    stderr_tail = (stderr_tail or "") + "\n" + failure_detail
        result = _failure_result(
            action=action,
            mode=mode,
            output_dir=output_dir,
            run_id=run_id,
            command=command,
            started_at=started_at,
            reason=reason,
            exit_code=exit_code,
            metrics=metrics,
            artifacts=artifacts,
            warnings=structured_warnings,
            stdout_tail=_tail(proc.stdout),
            stderr_tail=_tail(stderr_tail),
        )
        if store_failure is not None:
            result.error["message"] = store_failure["details"]["error"]
            result.error["details"].update(store_failure["cleanup"])
        elif exit_code == EXIT_PRECONDITION and failure_detail:
            result.error["message"] = failure_detail
        return _complete_result(result, json_out=json_out)

    return _complete_result(
        _success_result(
            action=action,
            mode="subprocess",
            output_dir=output_dir,
            run_id=run_id,
            command=command,
            started_at=started_at,
            metrics={"subprocess_exit_code": proc.returncode, **extra_metrics},
            artifacts=artifacts,
            warnings=structured_warnings,
            reason="ok",
            stdout_tail=_tail(proc.stdout),
            stderr_tail=_tail(proc.stderr),
        ),
        json_out=json_out,
    )


def _resolve_args_output_root(raw: str) -> Path:
    if raw:
        return Path(raw).expanduser().resolve()
    configured = os.environ.get("QUANTATION_OUTPUTS_DIR")
    return Path(configured).expanduser().resolve() / "agent_harness" if configured else _default_output_root()


def _common_artifacts(output_dir: Path) -> List[Dict[str, Any]]:
    return [{"artifact_type": "summary", "path": str(output_dir / "summary.json")}]
