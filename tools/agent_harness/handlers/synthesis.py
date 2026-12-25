"""Handle factor synthesis and parent-factor screening."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import sys
from typing import Any
import uuid
from pathlib import Path

from tools.agent_harness import _json_io, d9_capacity_audit, run_result, runner
from tools.agent_harness.runner import HarnessResult


def _read_synthesis_config(path: Path, *, strict: bool = False) -> dict[str, Any]:
    """Read synthesis YAML (schema-validated with extends) or JSON config."""
    if path.suffix.lower() in {".yaml", ".yml"} or strict:
        from utils.config.schemas.synthesis import SynthesisPresetConfig, load_synthesis_config_dict

        resolved = path.resolve()
        repo_cfg_root = (runner.REPO_ROOT / "config").resolve()
        cfg_root = repo_cfg_root if resolved.is_relative_to(repo_cfg_root) else None
        return load_synthesis_config_dict(resolved, config_root=cfg_root, schema=SynthesisPresetConfig)
    return _json_io._safe_read_json(path)


def _freeze_yaml_config_snapshot(payload: Mapping[str, Any], snapshot_path: Path) -> tuple[Path, str]:
    """Persist resolved YAML payload as canonical JSON so execution and hashing share one immutable snapshot."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(canonical, encoding="utf-8")
    return snapshot_path, run_result.config_sha256(snapshot_path)


def _confirm_fail(
    backend: str, reason: str, error: str, *, bundle_dir: str = "", trial_id: str = "",
    available_trial_ids: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "backend": backend, "ok": False, "status": "failed", "reason": reason, "error": error, "reused": False,
    }
    if bundle_dir:
        payload["bundle_dir"] = bundle_dir
    if trial_id:
        payload["trial_id"] = trial_id
    if available_trial_ids is not None:
        payload["available_trial_ids"] = available_trial_ids
    return payload


def _select_confirm_bundle(
    metrics: Mapping[str, Any], *, confirm_backend: str, confirm_trial: str | None,
) -> tuple[Mapping[str, Any] | None, dict[str, Any] | None]:
    raw = metrics.get("strategy_bundles")
    bundles = [b for b in raw if isinstance(b, Mapping)] if isinstance(raw, list) else []
    if not bundles:
        return None, _confirm_fail(confirm_backend, "strategy_bundle_missing", "factor-synthesis produced no strategy_bundles for confirmation backtest")
    trial_ids = [str(b.get("trial_id") or "").strip() for b in bundles]
    wanted = str(confirm_trial).strip() if confirm_trial is not None else ""
    if wanted:
        matches = [b for b in bundles if str(b.get("trial_id") or "").strip() == wanted]
        if not matches:
            return None, _confirm_fail(confirm_backend, "confirm_trial_not_found", f"--confirm-trial {wanted!r} not found in strategy_bundles", available_trial_ids=trial_ids)
        if len(matches) > 1:
            return None, _confirm_fail(confirm_backend, "confirm_trial_ambiguous", f"--confirm-trial {wanted!r} matches multiple strategy_bundles", available_trial_ids=trial_ids)
        return matches[0], None
    if len(bundles) == 1:
        return bundles[0], None
    return None, _confirm_fail(confirm_backend, "confirm_trial_ambiguous", f"multiple strategy_bundles emitted ({len(bundles)}); pass --confirm-trial <trial_id>", available_trial_ids=trial_ids)


def _lookup_confirm_trial_run(
    metrics: Mapping[str, Any], *, trial_id: str,
) -> tuple[Mapping[str, Any] | None, str | None]:
    raw_runs = metrics.get("backtest_runs")
    runs = [r for r in raw_runs if isinstance(r, Mapping)] if isinstance(raw_runs, list) else []
    matches = [r for r in runs if str(r.get("trial_id") or "").strip() == trial_id]
    if not matches:
        return None, f"backtest_runs summary not found for trial_id {trial_id!r}"
    if len(matches) > 1:
        return None, f"multiple backtest_runs summaries match trial_id {trial_id!r}"
    trial_run = matches[0]
    if str(trial_run.get("target_positions_path") or "").strip():
        return trial_run, None
    tp_err = str(trial_run.get("target_positions_error") or "").strip()
    return None, tp_err or f"missing target_positions_path for trial_id {trial_id!r}"


_SIGNAL_EXPORT_MANAGED = (
    "target_positions.parquet", "target_positions.jsonl", "trade_orders.jsonl",
    "deploy_manifest.json", ".signal_export.lock",
)


def _confirm_slot_spec(
    resolved_slot_cfg: str | None, slot_id_arg: str, raw_config: Mapping[str, Any], resolved_config_path: Path,
) -> tuple[Any, Path | None, str | None]:
    raw_base = raw_config.get("slot_base_dir")
    base_dir = Path(raw_base or resolved_config_path.parent).expanduser().resolve() if (raw_base or resolved_config_path) else None
    eff_slot_id = str(slot_id_arg or raw_config.get("slot_id") or "").strip() or None
    if resolved_slot_cfg:
        return resolved_slot_cfg, base_dir if raw_base else None, eff_slot_id
    raw_slot = raw_config.get("slot_config") or raw_config.get("slot")
    if isinstance(raw_slot, Mapping):
        return raw_slot, base_dir, eff_slot_id
    if isinstance(raw_slot, str) and (text := raw_slot.strip()):
        if text == "jq_ashare_local":
            return text, base_dir if raw_base else None, eff_slot_id
        return str(runner._resolve_slot_declaration_path(text, config_path=resolved_config_path, repo_root=runner.REPO_ROOT, package_root=runner.PACKAGE_ROOT)), base_dir if raw_base else None, eff_slot_id
    return slot_id_arg, base_dir if raw_base else None, eff_slot_id


def _validate_confirm_output_paths(
    output_dir: Path,
    *,
    json_out: str = "",
    extra_dirs: tuple[Path, ...] = (),
    extra_files: tuple[Path, ...] = (),
    pack_dir: Path | None = None,
) -> None:
    """Validate confirm-enabled output, managed, and result paths against all bound read-only DBs."""
    from tools.agent_harness.handlers import _backtest_config as _bt_cfg, backtest as bt_handler

    protected = _bt_cfg._protected_output_paths(bt_handler.binding_contract(include_market_dbs=True))
    _bt_cfg._validate_output_path(output_dir, label="output_dir", protected=protected)
    for d in extra_dirs:
        _bt_cfg._validate_output_path(d, label="output_subdir", protected=protected)
    for p in (*runner._result_output_paths(output_dir, json_out), *extra_files):
        _bt_cfg._validate_output_path(p, label="result_path", protected=protected, expect_dir=False)
    if pack_dir is not None:
        _bt_cfg._validate_output_path(pack_dir.parent, label="confirm_dir", protected=protected, must_be_under=output_dir)
        _bt_cfg._validate_output_path(pack_dir, label="signal_pack_dir", protected=protected, must_be_under=output_dir)
        for name in _SIGNAL_EXPORT_MANAGED:
            _bt_cfg._validate_output_path(pack_dir / name, label=f"signal_pack/{name}", protected=protected, must_be_under=output_dir, expect_dir=False)


def _confirm_arg_error_result(
    args: argparse.Namespace, *, reason: str, msg: str,
) -> HarnessResult:
    confirm_backend, raw_trial = getattr(args, "confirm_backend", None), getattr(args, "confirm_trial", None)
    out = runner._output_dir("factor-synthesis", runner._resolve_args_output_root(getattr(args, "output_root", "")), getattr(args, "run_id", ""))
    json_out = str(getattr(args, "json_out", "") or "")
    cmd = ["factor-synthesis", *(["--confirm-backend", str(confirm_backend)] if confirm_backend else []), *(["--confirm-trial", str(raw_trial)] if raw_trial is not None else [])]
    can_write = True
    try:
        import yaml
        _validate_confirm_output_paths(out, json_out=json_out)
    except (TypeError, ValueError, OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        can_write, msg = False, f"{msg}; output path rejected: {exc}"
    res = runner._failure_result(action="factor-synthesis", mode="preflight", output_dir=out, run_id=getattr(args, "run_id", ""), command=cmd, started_at=runner._utc_now(), reason=reason, exit_code=runner.EXIT_PRECONDITION, metrics={"error": msg}, artifacts=[], stderr_tail=msg)
    res.error["message"] = msg
    return runner._complete_result(res, json_out=json_out) if can_write else res


def _validate_confirm_args(args: argparse.Namespace) -> HarnessResult | None:
    confirm_backend, raw_trial = getattr(args, "confirm_backend", None), getattr(args, "confirm_trial", None)
    msg, reason = None, "invalid_arguments"
    if raw_trial is not None and not confirm_backend:
        msg = "--confirm-trial requires --confirm-backend"
    elif raw_trial is not None and not str(raw_trial).strip():
        msg = "--confirm-trial must be a non-empty trial_id"
    elif confirm_backend and getattr(args, "executor", "local") == "colab":
        reason, msg = "confirm_backend_unsupported_executor", "--confirm-backend 暂不支持 --executor colab，请用 --executor local"
    if msg is None:
        return None
    return _confirm_arg_error_result(args, reason=reason, msg=msg)


def _attach_confirm_backtest(
    result: HarnessResult, *, confirm_backend: str, output_dir: Path, resolved_config_path: Path,
    slot_arg: Any, market_db: str | None, timeout_sec: float | None, confirm_trial: str | None = None,
    execution_id: str | None = None, slot_base_dir: Path | None = None, slot_id: str | None = None,
) -> None:
    """Export the selected trial's target_positions to a v2 pack and run one signal-driven confirm backtest."""
    from contextlib import ExitStack
    import duckdb
    import yaml
    from factor_synthesis.strategy_bundle import verify_strategy_bundle
    from targets import DeployTargetError, build_default_target_registry
    from tools.agent_harness.handlers import backtest as bt_handler, deploy as deploy_handler
    from tools.backtest_backends.registry import BacktestBackendError
    from utils.contracts.execution_record import ExecutionRecordError, read_execution_record
    from utils.market_db.profile import MarketDbProfileError

    selected, sel_err = _select_confirm_bundle(result.metrics, confirm_backend=confirm_backend, confirm_trial=confirm_trial)
    if sel_err is not None or selected is None:
        result.metrics["confirm_backtest"] = sel_err
        return
    bundle_dir, trial_id = str(selected.get("bundle_dir") or "").strip(), str(selected.get("trial_id") or "").strip()
    if not bundle_dir:
        result.metrics["confirm_backtest"] = _confirm_fail(confirm_backend, "strategy_bundle_missing", f"selected strategy_bundle for trial_id {trial_id!r} has empty bundle_dir", trial_id=trial_id)
        return
    trial_run, tp_err = _lookup_confirm_trial_run(result.metrics, trial_id=trial_id)
    if trial_run is None:
        result.metrics["confirm_backtest"] = _confirm_fail(confirm_backend, "backend_failed", tp_err or "missing target_positions_path", bundle_dir=bundle_dir, trial_id=trial_id)
        return
    mdb_str = str(market_db).strip() if market_db is not None else ""
    has_slot = (bool(slot_arg) if isinstance(slot_arg, Mapping) else bool(str(slot_arg or "").strip()))
    if not mdb_str or not has_slot:
        missing = "--market-db" if not mdb_str else "slot (--slot-config)"
        result.metrics["confirm_backtest"] = _confirm_fail(confirm_backend, "backend_failed", f"missing {missing} for confirmation signal export", bundle_dir=bundle_dir, trial_id=trial_id)
        return

    confirm_run_id = f"confirm-{confirm_backend}"
    attempt_id = str(execution_id or "").strip() or uuid.uuid4().hex
    pack_dir = output_dir / "attempts" / attempt_id / confirm_run_id / "signal_export"
    confirmed_record_path = None
    coverage_error = None
    try:
        _validate_confirm_output_paths(output_dir, pack_dir=pack_dir)
        trial_record_path = str(trial_run.get("execution_record_path") or "").strip()
        if not trial_record_path:
            raise ValueError(f"missing vectorized execution_record_path for trial_id {trial_id!r}")
        trial_record = read_execution_record(trial_record_path)
        expected_days = set(trial_record.equity["session_date"].unique().to_pylist())
        if not expected_days:
            raise ValueError(f"vectorized execution record has no equity sessions for trial_id {trial_id!r}")
        start_date, end_date = min(expected_days), max(expected_days)
        slot_val: Any = slot_arg if isinstance(slot_arg, Mapping) else str(slot_arg).strip()
        export_args = argparse.Namespace(
            command="export-strategy", target="signal_export", bundle_dir=bundle_dir, output_dir=str(pack_dir),
            target_positions=str(trial_run["target_positions_path"]).strip(), current_positions="", factor_file=[], requirements="", market_db=mdb_str,
            slot=slot_val, slot_base_dir=str(slot_base_dir) if slot_base_dir is not None else None, slot_id=slot_id,
        )
        deploy_handler._export(export_args, build_default_target_registry().get("signal_export"), verify_strategy_bundle(bundle_dir), {"metrics": {}, "artifacts": []})
        result.artifacts.append({"artifact_type": "confirm_backtest_signal_pack", "path": str(pack_dir), "backend": confirm_backend, "trial_id": trial_id})
        with ExitStack() as stk:
            bt_slot: Any = slot_val
            if isinstance(slot_val, Mapping) or slot_base_dir is not None:
                from slots.research import open_research_slot, resolve_research_slot
                frozen, rbase = resolve_research_slot(slot_val, slot_id, slot_base_dir or resolved_config_path.parent)
                bt_slot, _ = stk.enter_context(open_research_slot(mdb_str, frozen, rbase))
            bt_args = argparse.Namespace(
                bundle=str(pack_dir), backend=confirm_backend, config=str(resolved_config_path) if resolved_config_path.is_file() else "",
                slot=bt_slot, market_db=mdb_str, start_date=start_date, end_date=end_date, initial_capital=None, book=None,
                weight_tolerance=None, timeout_sec=timeout_sec, env_root=None, execution_dir="", output_root=str(output_dir),
                run_id=confirm_run_id, json_out="", dry_run=False, strategy_ref=None, strategy_params=None,
            )
            res = bt_handler._handle_backtest(bt_args)
        if res.ok:
            confirmed_record_path = next(
                (art["path"] for art in res.artifacts if art.get("artifact_type") == "execution_record"), None,
            )
            if confirmed_record_path is None:
                raise ExecutionRecordError("confirmation backtest returned no execution record")
            confirmed_record = read_execution_record(confirmed_record_path)
            actual_days = set(confirmed_record.equity["session_date"].unique().to_pylist())
            if actual_days != expected_days:
                actual_window = f"{min(actual_days)}..{max(actual_days)}" if actual_days else "empty"
                coverage_error = (
                    f"Equity coverage {actual_window} ({len(actual_days)} sessions) "
                    f"differs from trial {start_date}..{end_date} ({len(expected_days)} sessions). "
                    f"Missing: {sorted(expected_days - actual_days)[:3]}; "
                    f"unexpected: {sorted(actual_days - expected_days)[:3]}"
                )
    except (
        BacktestBackendError, DeployTargetError, ExecutionRecordError, MarketDbProfileError, duckdb.Error,
        ValueError, OverflowError, TypeError, OSError, KeyError, RuntimeError, json.JSONDecodeError, yaml.YAMLError,
    ) as exc:
        result.metrics["confirm_backtest"] = _confirm_fail(confirm_backend, "backend_failed", str(exc) or type(exc).__name__, bundle_dir=bundle_dir, trial_id=trial_id)
        return

    payload: dict[str, Any] = {
        "backend": confirm_backend, "backend_version": res.backend_version, "trial_id": trial_id,
        "bundle_dir": bundle_dir, "signal_pack_dir": str(pack_dir), "ok": bool(res.ok), "status": res.status,
        "reason": res.reason, "output_dir": str(res.output_dir), "run_key": res.metrics.get("run_key"),
        "reused": bool(res.metrics.get("reused", False)),
    }
    if coverage_error is not None:
        payload.update(ok=False, status="failed", reason="equity_coverage_mismatch", error=coverage_error)
    elif res.ok:
        for k in ("record_metrics", "reconciliation", "gate"):
            payload[k] = res.metrics.get(k)
        result.artifacts.append({"artifact_type": "confirm_backtest_execution_record", "path": confirmed_record_path, "backend": confirm_backend, "trial_id": trial_id})
    else:
        err_msg = res.error.get("message") if isinstance(res.error, Mapping) else None
        payload["error"] = err_msg or res.metrics.get("error") or res.reason
        if res.metrics.get("repair_command"):
            payload["repair_command"] = res.metrics["repair_command"]
    result.metrics["confirm_backtest"] = payload


def _resolve_synthesis_inputs(
    args: argparse.Namespace,
    *,
    preloaded_config: Mapping[str, Any] | None = None,
    slot_loader: Any = None,
) -> dict[str, Any]:
    cfg_p = runner._resolve_repo_relative_path(args.config)
    slot_cfg, slot_id, store_arg, freq = (str(getattr(args, k, "") or "").strip() for k in ("slot_config", "slot_id", "factor_values_store", "frequency"))
    r_slot = (slot_cfg if slot_cfg == "jq_ashare_local" else str(runner._resolve_repo_relative_path(slot_cfg))) if slot_cfg else None
    r_store = str(runner._resolve_repo_relative_path(store_arg)) if store_arg else None
    if preloaded_config is not None:
        raw = dict(preloaded_config)
        if cfg_p.suffix.lower() in {".yaml", ".yml"}:
            from utils.config.schemas.synthesis import SynthesisPresetConfig

            SynthesisPresetConfig.model_validate(raw)
    else:
        raw = _read_synthesis_config(cfg_p) if cfg_p.is_file() else {}
    mdb, slot, sel = (args.market_db if getattr(args, "market_db", None) is not None else raw.get("market_db")), None, None
    resolved_slot_pair: tuple[Any, Path] | None = None
    if mdb is not None and not getattr(args, "fake_result", ""):
        from utils.market_db.identity import slot_market_db_identity
        from slots.research import open_research_slot, resolve_research_slot
        from utils.market_db.research import synthesis_market_db_paths
        if not cfg_p.is_file():
            raise FileNotFoundError(cfg_p)
        decl_db, _ = synthesis_market_db_paths(raw)
        if not store_arg and not raw.get("factor_values_store") and not raw.get("database", {}).get("factor_db", {}).get("duckdb_path"):
            raise ValueError("--market-db requires a factor values store")
        decl = r_slot or raw.get("slot_config") or raw.get("slot")
        decl_base = Path(raw.get("slot_base_dir") or cfg_p.parent).expanduser().resolve()
        if isinstance(decl, str) and decl != "jq_ashare_local":
            decl_p = runner._resolve_slot_declaration_path(decl, config_path=cfg_p, repo_root=runner.REPO_ROOT, package_root=runner.PACKAGE_ROOT)
            if slot_loader is not None and decl_p.suffix.lower() in {".yaml", ".yml"}:
                decl, decl_base = dict(slot_loader(decl_p)), decl_p.resolve().parent
            else:
                decl = str(decl_p)
        frozen, base_dir = resolve_research_slot(decl, slot_id or raw.get("slot_id"), decl_base)
        resolved_slot_pair = (frozen, base_dir)
        with open_research_slot(mdb, frozen, base_dir, declared_db=decl_db) as (slot, _):
            sel = slot_market_db_identity(slot)
    return {
        "resolved_config_path": cfg_p, "raw_config": raw, "market_db": mdb,
        "resolved_slot_cfg": r_slot, "slot_id_arg": slot_id, "resolved_factor_store": r_store,
        "frequency_arg": freq, "selection": sel, "slot": slot, "resolved_slot_pair": resolved_slot_pair,
    }
def _handle_factor_synthesis(args: argparse.Namespace) -> HarnessResult:
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from pydantic import ValidationError
    from tools.agent_harness.contracts import FactorSynthesisInput, validation_error_detail
    from tools.agent_harness.handlers import remote
    from utils.data_store import _is_remote_strict
    try:
        params = FactorSynthesisInput.model_validate(vars(args))
    except ValidationError as exc:
        err_type, msg = validation_error_detail(exc)
        reason = "confirm_backend_unsupported_executor" if err_type == "confirm_backend_unsupported_executor" else "invalid_arguments"
        return _confirm_arg_error_result(args, reason=reason, msg=msg)
    if (remote_res := remote.maybe_dispatch_remote(args)) is not None:
        return remote_res
    with ExitStack() as stk:
        act, out, ts, cfg_p = "factor-synthesis", runner._output_dir("factor-synthesis", runner._resolve_args_output_root(params.output_root), params.run_id), runner._utc_now(), runner._resolve_repo_relative_path(params.config)
        try:
            raw = _read_synthesis_config(cfg_p) if cfg_p.is_file() else {}
        except (OSError, ValueError, TypeError) as exc:
            return _confirm_arg_error_result(args, reason="invalid_config", msg=str(exc))
        if _is_remote_strict() and raw.get("_remote_slot_meta"):
            from tools.agent_harness.time_series_analysis import _materialize_remote_slot_snapshot
            from slots.research import resolve_research_slot
            eff_in = {**raw, **({"market_db": params.market_db} if params.market_db else {})}
            frz, bdir = resolve_research_slot(params.slot_config or eff_in.get("slot_config") or eff_in.get("slot"), params.slot_id or eff_in.get("slot_id"), Path(eff_in.get("slot_base_dir") or cfg_p.parent).expanduser().resolve())
            eff_cfg, frz, _ = _materialize_remote_slot_snapshot(eff_in, frz, bdir, stk)
            eff_cfg["slot_config"] = frz.as_dict(); eff_cfg.pop("slot", None)
            cfg_p = Path(stk.enter_context(TemporaryDirectory(prefix="syn-cfg-"))) / "config.json"
            cfg_p.write_text(json.dumps(eff_cfg, indent=2, sort_keys=True), encoding="utf-8")
            args.config, args.slot_config, args.factor_values_store = str(cfg_p), "", ""
            params = params.model_copy(update={"config": str(cfg_p), "slot_config": "", "factor_values_store": ""})
        return _run_factor_synthesis_body(args, act, out, ts, cfg_p, params=params)
def _run_factor_synthesis_body(args: argparse.Namespace, action: str, output_dir: Path, started_at: str, resolved_config_path: Path, *, params: Any = None) -> HarnessResult:
    if params is None:
        from tools.agent_harness.contracts import FactorSynthesisInput
        params = FactorSynthesisInput.model_validate(vars(args))
    execution_id = uuid.uuid4().hex
    return_series_output_dir = (
        Path(params.return_series_output_dir).expanduser().resolve()
        if params.return_series_output_dir
        else output_dir / "attempts" / execution_id / "returns"
    )
    effective_run_id = params.run_id or output_dir.name
    result_path = output_dir / "attempts" / execution_id / "result.json"
    slot_config_arg = params.slot_config.strip()
    slot_id_arg = params.slot_id.strip()
    factor_store_arg = params.factor_values_store.strip()
    frequency_arg = params.frequency.strip()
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
    market_db_arg = params.market_db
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
    confirm_backend = params.confirm_backend
    raw_confirm_trial = params.confirm_trial
    confirm_trial = raw_confirm_trial.strip() if raw_confirm_trial is not None else None
    if confirm_backend:
        command.append("--emit-target-positions")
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
    if confirm_backend:
        try:
            import yaml
            _validate_confirm_output_paths(
                output_dir, json_out=str(args.json_out or ""),
                extra_dirs=(result_path.parent, return_series_output_dir),
                extra_files=(result_path, output_dir / "d9_capacity_audit.json"),
                pack_dir=output_dir / "attempts" / execution_id / f"confirm-{confirm_backend}" / "signal_export",
            )
        except (TypeError, ValueError, OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
            res = runner._failure_result(action=action, mode="preflight", output_dir=output_dir, run_id=args.run_id, command=command, started_at=started_at, reason="protected_output_path", exit_code=runner.EXIT_PRECONDITION, metrics={"error": str(exc)}, artifacts=[], stderr_tail=str(exc))
            res.error["message"] = str(exc)
            return res
    if not args.fake_result and not args.dry_run and not resolved_config_path.is_file():
        return runner._missing_config_result(
            action=action,
            label="factor synthesis",
            output_dir=output_dir,
            run_id=args.run_id,
            command=command,
            started_at=started_at,
            config_path=resolved_config_path,
            default_rel_path=("config", "synthesis", "presets", "lasso.yaml"),
            artifacts=artifacts,
            json_out=args.json_out,
        )
    try:
        raw_config = _read_synthesis_config(resolved_config_path) if resolved_config_path.is_file() else {}
        market_db = market_db_arg if market_db_arg is not None else raw_config.get("market_db")
        if market_db is not None or confirm_backend:
            from utils.market_db.research import check_synthesis_market_outputs, resolve_research_market_db

            source = resolve_research_market_db(market_db) if market_db is not None else None
            if market_db is not None and market_db_arg is None:
                command.extend(["--market-db", market_db])
            check_kwargs: dict[str, Any] = {}
            if confirm_backend:
                from tools.agent_harness.handlers import _backtest_config as _bt_cfg, backtest as bt_handler
                check_kwargs["protected"] = _bt_cfg._protected_output_paths(
                    bt_handler.binding_contract(include_market_dbs=True)
                )
            check_synthesis_market_outputs(
                source, raw_config, result_path.parent, return_series_output_dir,
                files=(*runner._result_output_paths(output_dir, args.json_out), output_dir / "d9_capacity_audit.json"),
                directories=(result_path.parent,), cwd=runner._workspace_root(),
                **check_kwargs,
            )
            if market_db is not None:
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
        if confirm_backend:
            dry_metrics["planned_confirm_backend"] = confirm_backend
            if confirm_trial:
                dry_metrics["planned_confirm_trial"] = confirm_trial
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
    effective_config_path = resolved_config_path
    resolved_config_sha256: str | None = None
    if resolved_config_path.suffix.lower() in {".yaml", ".yml"} and resolved_config_path.is_file():
        effective_config_path, resolved_config_sha256 = _freeze_yaml_config_snapshot(
            raw_config, result_path.parent / "config" / "resolved_config.json"
        )
        command[command.index("--config") + 1] = str(effective_config_path)
    try:
        audit_context = d9_capacity_audit.load_capacity_audit_context(effective_config_path)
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
    source_sha256 = resolved_config_sha256 or run_result.config_sha256(effective_config_path)
    config_payload = raw_config if resolved_config_sha256 is not None else _read_synthesis_config(effective_config_path, strict=True)
    def _build_synthesis_metrics(stdout: str, stderr: str) -> dict[str, Any]:
        metrics = runner._bound_result_metrics(
            result_path, action=action, run_id=effective_run_id, execution_id=execution_id,
            source_sha256=source_sha256, config_payload=config_payload,
            config_path=effective_config_path, stdout=stdout, stderr=stderr,
            slot_config=resolved_slot_cfg, slot_id=slot_id_arg,
            frequency=frequency_arg, market_db=market_db,
        )
        if resolved_config_sha256 is not None:
            metrics.setdefault("source_config_path", str(resolved_config_path))
            metrics.setdefault("resolved_config_sha256", resolved_config_sha256)
        return metrics

    result = runner._run_subprocess(
        action=action,
        output_dir=output_dir,
        run_id=args.run_id,
        command=command,
        timeout_sec=args.timeout_sec,
        started_at=started_at,
        artifacts=artifacts,
        json_out=args.json_out,
        success_metrics_builder=_build_synthesis_metrics,
    )
    if not result.ok:
        return result
    c_slot, c_base, c_sid = _confirm_slot_spec(resolved_slot_cfg, slot_id_arg, raw_config, resolved_config_path) if confirm_backend else ("", None, None)
    confirm_kw = dict(
        confirm_backend=confirm_backend, output_dir=output_dir, resolved_config_path=resolved_config_path,
        slot_arg=c_slot, market_db=market_db, timeout_sec=getattr(args, "timeout_sec", None),
        confirm_trial=confirm_trial, execution_id=execution_id, slot_base_dir=c_base, slot_id=c_sid,
    )
    if audit_context is None:
        if not confirm_backend:
            return result
        _attach_confirm_backtest(result, **confirm_kw)
        return runner._complete_result(result, json_out=args.json_out)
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
    if confirm_backend:
        _attach_confirm_backtest(result, **confirm_kw)
    return runner._complete_result(result, json_out=args.json_out)


def _handle_parent_factor_screen(args: argparse.Namespace) -> HarnessResult:
    from tools.agent_harness.handlers import remote

    if (confirm_err := _validate_confirm_args(args)) is not None:
        return confirm_err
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
