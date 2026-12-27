"""Harness handlers for `backtest` and `backend-env` subcommands."""
from __future__ import annotations

import argparse, json, os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
import pandas as pd, yaml

from backtest_and_analysis.execution_record.metrics import compute_record_metrics
from factor_synthesis.vectorbt_adapter.futures_execution import (
    FuturesExecutionError, FuturesMarginError, parse_futures_execution_config,
)
from targets._contracts.normalization import DeployTargetError
from targets.signal_export.schema import resolve_slot_calendar_hash
from tools.agent_harness import runner
from tools.agent_harness.handlers import (
    _backtest_config as _bt_cfg, _backtest_diagnostics as _bt_diag, _backtest_executors as _bt_exec,
)
from tools.backtest_backends.env import check_env, repair_command_for, sha256_file, sync_env
from tools.backtest_backends.importer import import_execution_record, load_contract_specs
from tools.backtest_backends.launcher import FailureReason
from tools.backtest_backends.registry import BacktestBackendError, get_backend
from tools.backtest_backends.snapshot import export_backtest_snapshot
from tools.backtest_backends.strategy_loader import (
    REDACTED_STRATEGY_PARAMS, redact_strategy_ref, resolve_allowed_strategy_roots,
)
from utils.contracts.execution_record import RECORD_METADATA_FILENAME, BackendId, ExecutionRecordError
from utils.data_store import binding_contract
from utils.market_db.errors import MarketDbProfileError
from utils.protected_paths import collect_protected_readonly_paths, load_env_data_bindings


def _handle_backtest(args: argparse.Namespace) -> runner.HarnessResult:
    started_at = runner._utc_now()
    strategy_ref_arg = getattr(args, "strategy_ref", None)
    strategy_params_arg = getattr(args, "strategy_params", None)
    cmd = [
        "backtest", "--bundle", str(args.bundle),
        *(["--backend", args.backend] if args.backend else []),
        *(["--strategy-ref", redact_strategy_ref(strategy_ref_arg)] if strategy_ref_arg else []),
        *(["--strategy-params", REDACTED_STRATEGY_PARAMS] if strategy_params_arg else []),
    ]
    backend_label = args.backend or BackendId.VECTORBT_NATIVE.value
    safe_json_out, raw_root, output_root = "", None, None
    output_dir = runner._output_dir("backtest", runner._default_output_root(), args.run_id)
    artifacts: list[dict[str, Any]] = []
    protected: tuple[Path, ...] = ()
    outputs_authorized = False
    resolved_strategy: Any = None
    sensitive_strategy_items: list[str | Path | None] = []
    if isinstance(strategy_ref_arg, str) and ("/" in strategy_ref_arg or "\\" in strategy_ref_arg or strategy_ref_arg.startswith("~")):
        left_ref, sep_ref, _ = strategy_ref_arg.rpartition(":")
        sensitive_strategy_items.append(left_ref if sep_ref else strategy_ref_arg)
    if strategy_params_arg:
        sensitive_strategy_items.append(strategy_params_arg)

    def _add_sensitive_paths(*items: str | Path | None) -> None:
        for it in items:
            if it is not None and str(it).strip():
                sensitive_strategy_items.append(it)

    def fail(reason: str, code: int, msg: str, *, write_summary: bool = True, **kw: Any) -> runner.HarnessResult:
        allow_write = write_summary and outputs_authorized
        sens_tokens = _bt_cfg._collect_sensitive_strategy_tokens(sensitive_strategy_items)
        safe_msg = _bt_cfg._redact_sensitive_text(msg, sens_tokens)
        if resolved_strategy is not None and bool(getattr(resolved_strategy, "is_external", False)):
            kw["stdout_tail"], kw["stderr_tail"] = "", ""
        else:
            for k in ("stderr_tail", "stdout_tail"):
                if k in kw and isinstance(kw[k], str):
                    kw[k] = _bt_cfg._redact_sensitive_text(kw[k], sens_tokens)
        return _bt_diag._finish_fail(
            action="backtest", output_dir=output_dir, run_id=args.run_id, cmd=cmd, started_at=started_at,
            artifacts=artifacts if allow_write else [], json_out=safe_json_out if outputs_authorized else "",
            reason=reason, exit_code=code, message=safe_msg, backend=kw.pop("backend", None) or backend_label,
            write_summary=allow_write, protected=protected, output_root=output_root, **kw,
        )

    cfg_bt: dict[str, Any] = {}
    cfg_allowed_strategy_roots: Any = None
    try:
        raw_root = _bt_cfg._raw_output_root(args.output_root)
        output_dir = runner._output_dir("backtest", raw_root, args.run_id)
        data_bindings = binding_contract(include_market_dbs=True)
        _, binding_files = load_env_data_bindings()
        cfg_bt = _bt_cfg._load_backtest_config(args.config)
        cfg_allowed_strategy_roots = cfg_bt.get("allowed_strategy_roots")
        if cfg_allowed_strategy_roots is not None:
            for r_path in resolve_allowed_strategy_roots(cfg_allowed_strategy_roots):
                _add_sensitive_paths(r_path)
        eff_market_db = args.market_db if args.market_db is not None else cfg_bt.get("market_db")
        eff_slot = args.slot or cfg_bt.get("slot") or ""
        cfg_rules_input = (
            Path(raw_cfg_rules).expanduser()
            if isinstance(raw_cfg_rules := cfg_bt.get("rules_path"), (str, os.PathLike)) and str(raw_cfg_rules).strip()
            else None
        )
        base_protected = _bt_cfg._protected_output_paths(
            data_bindings, extra_readonly=(*binding_files, *_bt_cfg._collect_market_db_readonly_paths(eff_market_db, data_bindings)),
        )
        cand_strat_src = _bt_cfg._strategy_source_candidate(
            strategy_ref_arg, allowed_strategy_roots=cfg_allowed_strategy_roots,
            backend_hint=str(args.backend or cfg_bt.get("backend") or "") or None,
        )
        if cand_strat_src is not None:
            _add_sensitive_paths(cand_strat_src)
        run_inputs = collect_protected_readonly_paths(
            extra_readonly=(args.bundle or None, args.config or None, cfg_rules_input, cand_strat_src, strategy_params_arg, *_bt_cfg._collect_slot_readonly_paths(eff_slot)),
            include_env=False,
        )
        protected = tuple(dict.fromkeys((*base_protected, *run_inputs)))
    except (BacktestBackendError, TypeError, ValueError, OSError, RuntimeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, str(exc), write_summary=False)

    def _validate_all_outputs(
        *, extra_db_inputs: Sequence[str | Path | None] = (), extra_inputs: Sequence[str | Path | None] = (),
    ) -> Path:
        nonlocal base_protected, run_inputs, protected, output_root, output_dir, safe_json_out, outputs_authorized
        assert raw_root is not None
        if extra_db_inputs:
            base_protected = tuple(dict.fromkeys((*base_protected, *collect_protected_readonly_paths(extra_readonly=extra_db_inputs, include_env=False))))
        if extra_inputs:
            run_inputs = tuple(dict.fromkeys((*run_inputs, *collect_protected_readonly_paths(extra_readonly=extra_inputs, include_env=False))))
        protected = tuple(dict.fromkeys((*base_protected, *run_inputs)))
        outputs_authorized, candidate_json_out = False, ""
        try:
            validated_root = _bt_cfg._validate_output_path(raw_root, label="--output-root", protected=base_protected)
            for inp in run_inputs:
                if validated_root.is_relative_to(inp):
                    raise ValueError(f"--output-root overlaps protected read-only path ({inp}): {validated_root}")
            if args.run_id and (any(c in args.run_id for c in ("\x00", "/", "\\")) or ".." in args.run_id or args.run_id == "."):
                raise ValueError(f"--run-id must not contain path separators or '..': {args.run_id!r}")
            validated_dir = output_dir if output_root is not None else runner._output_dir("backtest", validated_root, args.run_id)
            _bt_cfg._validate_output_path(validated_dir, label="output_dir", protected=protected, must_be_under=validated_root)
            for summary_path in runner._result_output_paths(validated_dir, ""):
                _bt_cfg._validate_output_path(summary_path, label="summary_path", protected=protected, must_be_under=validated_root, expect_dir=False)
            if args.json_out:
                candidate_json_out = str(_bt_cfg._validate_output_path(args.json_out, label="--json-out", protected=protected, expect_dir=False))
                json_out_path = Path(candidate_json_out)
                if json_out_path == validated_root or json_out_path == validated_dir or validated_dir.is_relative_to(json_out_path):
                    raise ValueError(f"--json-out conflicts with output directory: {json_out_path}")
        except ValueError:
            safe_json_out, outputs_authorized = "", False
            raise
        output_root, output_dir, safe_json_out, outputs_authorized = validated_root, validated_dir, candidate_json_out, True
        return validated_root

    try:
        output_root = _validate_all_outputs()
    except ValueError as exc:
        return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, str(exc), write_summary=False)

    artifacts = runner._common_artifacts(output_dir)
    backend_id: BackendId | None = None
    try:
        explicit_backend = args.backend if args.backend is not None else (cfg_bt.get("backend") or None)
        if explicit_backend is not None:
            backend_label = str(explicit_backend)
            try:
                backend_id = BackendId(backend_label)
            except ValueError:
                return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, f"Unknown backtest backend: {backend_label!r}")

        timeout_sec = _bt_cfg._parse_timeout_sec(args.timeout_sec, cfg_bt)
        execution_price_field = _bt_cfg._parse_execution_price_field(cfg_bt)
        futures_cfg = parse_futures_execution_config(cfg_bt)
        explicit_margin_rate = _bt_cfg._has_explicit_margin_rate(cfg_bt)
        try:
            params = _bt_cfg._parse_numeric_backtest_params(args, cfg_bt)
        except ValueError as exc:
            return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, str(exc), write_summary=False)

        def _check_backend_preconditions(resolved_bid: BackendId) -> tuple[Any, runner.HarnessResult | None]:
            resolved, err_msg = _bt_cfg._validate_backend_preconditions(
                resolved_bid, cfg_bt=cfg_bt, futures_cfg=futures_cfg, params=params,
                strategy_ref_arg=strategy_ref_arg, strategy_params_arg=strategy_params_arg,
                cfg_allowed_strategy_roots=cfg_allowed_strategy_roots,
            )
            if err_msg is not None:
                return None, fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, err_msg)
            if resolved is not None:
                if resolved.is_external:
                    _add_sensitive_paths(resolved.source_path)
                if resolved.params_path is not None:
                    _add_sensitive_paths(resolved.params_path)
                if "--strategy-ref" in cmd and (idx := cmd.index("--strategy-ref")) + 1 < len(cmd):
                    cmd[idx + 1] = resolved.strategy_ref
            return resolved, None

        if backend_id is not None:
            resolved_strategy, pre_err = _check_backend_preconditions(backend_id)
            if pre_err is not None:
                return pre_err

        explicit_rules_file, explicit_rules_bytes, explicit_rules_sha, explicit_ruleset = (
            (_bt_cfg._load_explicit_rules(cfg_bt) or (None, None, None, None)) if backend_id != BackendId.VNPY else (None, None, None, None)
        )
        resolved_pre_inputs = [
            explicit_rules_file,
            resolved_strategy.source_path if resolved_strategy is not None else None,
            resolved_strategy.params_path if resolved_strategy is not None else None,
        ]
        if any(p is not None for p in resolved_pre_inputs):
            _validate_all_outputs(extra_inputs=resolved_pre_inputs)
        route_verified = False

        def _resolve_default_backend(slot_obj: Any, instruments: Sequence[str] | None = None) -> tuple[Any, runner.HarnessResult | None]:
            nonlocal backend_id, backend_label, resolved_strategy, route_verified
            was_unset = backend_id is None
            backend_id = _bt_cfg._resolve_backend_route(
                backend_id, slot=slot_obj, explicit_ruleset=explicit_ruleset,
                rules_label=str(explicit_rules_file) if explicit_rules_file is not None else None, instruments=instruments,
            )
            backend_label, route_verified = backend_id.value, True
            if was_unset:
                resolved_strategy, pre_err = _check_backend_preconditions(backend_id)
                if pre_err is None and resolved_strategy is not None:
                    _validate_all_outputs(extra_inputs=(resolved_strategy.source_path, resolved_strategy.params_path))
                return resolved_strategy, pre_err
            return resolved_strategy, None

        def _before_bundle_export(slot_obj: Any, sig_insts: Sequence[str] = ()) -> None:
            _, pre_err = _resolve_default_backend(slot_obj, instruments=sig_insts)
            if pre_err is not None:
                raise _bt_cfg._PreconditionAbort(pre_err)

        env_root = args.env_root if args.env_root is not None else cfg_bt.get("env_root")
        market_db = args.market_db if args.market_db is not None else cfg_bt.get("market_db")
        slot_arg = args.slot or cfg_bt.get("slot") or ""
        start_date = args.start_date if args.start_date is not None else cfg_bt.get("start_date")
        end_date = args.end_date if args.end_date is not None else cfg_bt.get("end_date")

        cache_root = _bt_cfg._resolve_cache_root(args.execution_dir, output_root, protected)
        try:
            pack_dir, sig_manifest, identity, sig_df, signal_sha = _bt_cfg._resolve_v2_signal_pack(
                args.bundle, output_dir=output_dir, slot_arg=slot_arg, market_db=market_db,
                data_bindings=data_bindings, before_export=_before_bundle_export,
            )
        except _bt_cfg._PreconditionAbort as abort:
            return abort.result
        sig_instruments = tuple(sorted({str(v).strip() for v in sig_df["instrument_id"].tolist() if pd.notna(v) and str(v).strip()}))
        resolved_slot = _bt_cfg._resolve_slot(slot_arg, identity, market_db, data_bindings, sig_instruments, sig_manifest.frequency)
        if not route_verified:
            resolved_strategy, pre_err = _resolve_default_backend(resolved_slot, instruments=sig_instruments)
            if pre_err is not None:
                return pre_err
        assert backend_id is not None
        if (resolved_hash := resolve_slot_calendar_hash(resolved_slot)) != identity["calendar_hash"]:
            raise ValueError(f"Resolved calendar_hash {resolved_hash} != market_identity.calendar_hash {identity['calendar_hash']}; pass --slot")
        db_ref = identity["db_id"] if market_db is None else market_db
        _validate_all_outputs(
            extra_db_inputs=_bt_cfg._collect_market_db_readonly_paths(db_ref, data_bindings),
            extra_inputs=() if pack_dir.resolve().is_relative_to(output_dir.resolve()) else (pack_dir,),
        )
        cache_root = _bt_cfg._resolve_cache_root(args.execution_dir, output_root, protected)
        nautilus_rules = (explicit_rules_file, explicit_rules_bytes, explicit_rules_sha, explicit_ruleset) if backend_id == BackendId.NAUTILUS else (None, None, None, None)
        parsed_venue_capitals = _bt_cfg._parse_venue_capitals(cfg_bt) if backend_id in (BackendId.NAUTILUS, BackendId.CRYPTO_PERP_NATIVE) else None
        has_margin_override = explicit_margin_rate or futures_cfg.margin_rate != 1.0 or bool(futures_cfg.margin_rates) or futures_cfg.maintenance_margin_rate is not None
        if backend_id == BackendId.NAUTILUS:
            nautilus_rules, preflight_err = _bt_cfg._run_nautilus_preflight(
                cfg_bt=cfg_bt, sig_manifest=sig_manifest, sig_instruments=sig_instruments, resolved_slot=resolved_slot,
                db_ref=db_ref, data_bindings=data_bindings, initial_capital=params.initial_capital, futures_cfg=futures_cfg,
                explicit_margin_rate=explicit_margin_rate, has_margin_override=has_margin_override,
                parsed_venue_capitals=parsed_venue_capitals, rules_tuple=nautilus_rules,
            )
            if preflight_err is not None:
                return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, preflight_err)
        if args.dry_run:
            if backend_id == BackendId.CRYPTO_PERP_NATIVE and explicit_ruleset is not None and has_margin_override:
                specs = load_contract_specs(sig_instruments, market_db=db_ref, data_bindings=data_bindings, slot=resolved_slot)
                _bt_cfg._validate_crypto_perp_margins(
                    futures_cfg, explicit_ruleset, sig_instruments, slot=resolved_slot,
                    explicit_margin_rate=explicit_margin_rate, contract_specs=specs,
                )
            return _bt_diag._complete_result_anchored(runner._success_result(
                action="backtest", mode="dry-run", output_dir=output_dir, run_id=args.run_id, command=cmd, started_at=started_at,
                artifacts=artifacts, backend=backend_id.value, backend_version=None,
                metrics={"bundle": str(pack_dir), "bundle_hash": sig_manifest.bundle_hash, "backend": backend_id.value, "initial_capital": params.initial_capital},
            ), protected=protected, output_root=output_root, json_out=safe_json_out)

        adapter, env_chk = None, None
        if backend_id not in (BackendId.VECTORBT_NATIVE, BackendId.CRYPTO_PERP_NATIVE):
            adapter = get_backend(backend_id)
            env_chk = check_env(adapter, env_root=env_root)
            if env_chk.status != "ok":
                return fail(
                    env_chk.status, runner.EXIT_PRECONDITION, env_chk.detail or env_chk.status, backend=backend_id.value,
                    metrics={"repair_command": env_chk.repair_command, "env_dir": str(env_chk.env_dir), "lockfile_sha256": env_chk.lockfile_sha256, "recorded_sha256": env_chk.recorded_sha256},
                )

        aux_req, aux_err = _bt_cfg._resolve_aux_tables(
            backend_id, cfg_bt, db_ref=db_ref, data_bindings=data_bindings, resolved_strategy=resolved_strategy,
            explicit_ruleset=explicit_ruleset, nautilus_ruleset=nautilus_rules[3],
        )
        if aux_err is not None:
            return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, aux_err)
        snap = export_backtest_snapshot(
            pack_dir, output_dir, slot=resolved_slot, market_db=market_db, data_bindings=data_bindings,
            start_date=start_date, end_date=end_date, aux_tables=aux_req, protected=protected,
        )
        all_spec_cids = sorted(set(sig_instruments) | set(snap.instruments))
        contract_specs = load_contract_specs(all_spec_cids, market_db=db_ref, data_bindings=data_bindings, slot=resolved_slot) if all_spec_cids else {}
        if backend_id == BackendId.NAUTILUS:
            _bt_cfg._validate_nautilus_specs(all_spec_cids, contract_specs, resolved_slot)
        if nautilus_rules[3] is not None and has_margin_override:
            _bt_cfg._validate_nautilus_margin_config(futures_cfg, nautilus_rules[3], all_spec_cids, slot=resolved_slot, explicit_margin_rate=explicit_margin_rate, contract_specs=contract_specs)
        snap_bars_df, snap_bar_sids, snap_exact_bars = _bt_exec._load_snapshot_bars_and_validate_signals(
            snap, sig_df, resolved_slot, sig_manifest.frequency,
            allow_missing_bars=(backend_id == BackendId.CRYPTO_PERP_NATIVE or (backend_id == BackendId.NAUTILUS and resolved_strategy is None)),
        )
        run_spec = _bt_cfg._build_base_run_spec(
            backend_id=backend_id, params=params, execution_price_field=execution_price_field,
            futures_cfg=futures_cfg, contract_specs=contract_specs, resolved_slot=resolved_slot,
        )
        plan = _bt_exec._BacktestExecPlan(
            backend_id=backend_id, cache_root=cache_root, cfg_bt=cfg_bt, run_spec=run_spec, sig_manifest=sig_manifest,
            sig_df=sig_df, pack_dir=pack_dir, signal_sha=signal_sha, sig_instruments=sig_instruments, snap=snap,
            resolved_slot=resolved_slot, contract_specs=contract_specs, futures_cfg=futures_cfg,
            execution_price_field=execution_price_field, explicit_margin_rate=explicit_margin_rate, params=params,
            parsed_venue_capitals=parsed_venue_capitals, explicit_ruleset=explicit_ruleset, explicit_rules_sha=explicit_rules_sha,
            nautilus_rules=nautilus_rules, resolved_strategy=resolved_strategy, cfg_allowed_strategy_roots=cfg_allowed_strategy_roots,
            protected=protected,
        )
        if backend_id == BackendId.VECTORBT_NATIVE:
            outcome = _bt_exec._run_vectorbt_native_backend(plan, bars_df=snap_bars_df, bar_sids=snap_bar_sids, exact_bars=snap_exact_bars)
        elif backend_id == BackendId.CRYPTO_PERP_NATIVE:
            outcome = _bt_exec._run_crypto_perp_backend(plan, adapter=get_backend(backend_id), sensitive_strategy_items=sensitive_strategy_items)
        else:
            def _register_rules_file(path: Path) -> tuple[Path, ...]:
                _validate_all_outputs(extra_inputs=(path,))
                return protected

            outcome = _bt_exec._run_external_backend(plan, adapter=adapter, env_chk=env_chk, env_root=env_root, timeout_sec=timeout_sec, on_rules_file=_register_rules_file)
        if not outcome.ok or outcome.record_dir is None:
            return fail(
                outcome.error_reason or FailureReason.BACKEND_FAILED.value, outcome.error_exit_code or runner.EXIT_EXECUTION,
                outcome.error_message or FailureReason.BACKEND_FAILED.value, backend=backend_id.value,
                stdout_tail=outcome.stdout_tail, stderr_tail=outcome.stderr_tail, metrics=outcome.error_metrics,
            )

        record_dir, run_key, reused = outcome.record_dir, outcome.run_key, outcome.reused
        launched_ver, stdout_tail, stderr_tail = outcome.backend_version, outcome.stdout_tail, outcome.stderr_tail
        record_manifest = record_dir / RECORD_METADATA_FILENAME
        if record_manifest.is_symlink():
            raise ExecutionRecordError("Refusing to import symlinked record.json")
        record_sha256 = sha256_file(record_manifest)
        import_options, import_prep_err = _bt_exec._resolve_import_params(plan, outcome)
        if import_prep_err is not None or import_options is None:
            return fail(
                FailureReason.BACKEND_FAILED.value, runner.EXIT_EXECUTION, import_prep_err or "Failed to resolve import parameters",
                backend=backend_id.value, backend_version=launched_ver, stdout_tail=stdout_tail, stderr_tail=stderr_tail,
                metrics={"run_key": run_key, "reused": reused},
            )
        import_res = import_execution_record(
            record_dir, signal_pack=pack_dir, snapshot_manifest=snap, market_db=market_db, data_bindings=data_bindings,
            slot=resolved_slot, execution_dir=output_dir, options=import_options, protected=protected,
        )
        if (
            not import_res.ok or import_res.record is None or import_res.reconciliation_summary is None
            or import_res.daily_net_pnl is None or import_res.fill_session_dates is None
        ):
            _bt_diag._write_import_verdict(record_manifest, record_sha256=record_sha256, run_key=run_key, ok=False, failed_check_id=import_res.failed_check_id, gate_passed=None, protected=protected)
            return fail(
                FailureReason.RECORD_REJECTED.value, runner.EXIT_QUALITY_GATE, import_res.error or "execution record rejected",
                backend=backend_id.value, backend_version=launched_ver, stdout_tail=stdout_tail, stderr_tail=stderr_tail,
                metrics={"failed_check_id": import_res.failed_check_id, "checks": [asdict(c) for c in import_res.checks], "run_key": run_key, "reused": reused},
            )

        pm = compute_record_metrics(
            import_res.record, book=params.book, capital_base=params.initial_capital, session_calendar=resolved_slot.calendar,
            bar_frequency=sig_manifest.frequency, verified_daily_pnl=import_res.daily_net_pnl, verified_fill_sessions=import_res.fill_session_dates,
        )
        gate_passed, gate_checks = _bt_diag._evaluate_backtest_gate(pm, import_res.reconciliation_summary, params.gate_cfg)
        _bt_diag._write_import_verdict(record_manifest, record_sha256=record_sha256, run_key=run_key, ok=True, failed_check_id=None, gate_passed=gate_passed, protected=protected)
        b_ver = import_res.record.metadata.backend_version
        metrics = _bt_diag._build_backtest_report(
            backend_id=backend_id, sig_manifest=sig_manifest, snap=snap, record_dir=record_dir, run_key=run_key, reused=reused,
            import_res=import_res, pm=pm, gate_passed=gate_passed, gate_checks=gate_checks, artifacts=artifacts,
        )
        if not gate_passed:
            return fail(
                FailureReason.RECORD_REJECTED.value, runner.EXIT_QUALITY_GATE, "backtest quality gate failed",
                backend=backend_id.value, backend_version=b_ver, metrics=metrics, stdout_tail=stdout_tail, stderr_tail=stderr_tail,
            )
        return _bt_diag._complete_result_anchored(runner._success_result(
            action="backtest", mode="local", output_dir=output_dir, run_id=args.run_id, command=cmd, started_at=started_at,
            metrics=metrics, artifacts=artifacts, stdout_tail=stdout_tail, stderr_tail=stderr_tail, backend=backend_id.value, backend_version=b_ver,
        ), protected=protected, output_root=output_root, json_out=safe_json_out)
    except (
        BacktestBackendError, DeployTargetError, ExecutionRecordError, FuturesExecutionError, FuturesMarginError,
        MarketDbProfileError, RuntimeError, ValueError, OSError, json.JSONDecodeError, yaml.YAMLError,
    ) as exc:
        return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, _bt_diag._format_backtest_error_message(exc, backend_id=backend_id, cfg_bt=cfg_bt))


def _handle_backend_env(args: argparse.Namespace) -> runner.HarnessResult:
    started_at, output_dir = runner._utc_now(), runner._output_dir("backend-env", runner._resolve_args_output_root(args.output_root), args.run_id)
    cmd, artifacts = ["backend-env", args.backend_env_action, args.backend], runner._common_artifacts(output_dir)
    if args.dry_run:
        return runner._complete_result(runner._success_result(
            action="backend-env", mode="dry-run", output_dir=output_dir, run_id=args.run_id, command=cmd, started_at=started_at, artifacts=artifacts,
            backend=args.backend, backend_version=None, metrics={"backend": args.backend, "action": args.backend_env_action, "repair_command": repair_command_for(args.backend)},
        ), json_out=args.json_out)
    try:
        env_res = sync_env(args.backend, env_root=args.env_root, task_root=args.task_root)
    except (BacktestBackendError, ValueError, OSError) as exc:
        return _bt_diag._finish_fail(
            action="backend-env", output_dir=output_dir, run_id=args.run_id, cmd=cmd, started_at=started_at, artifacts=artifacts, json_out=args.json_out,
            reason=FailureReason.BACKEND_FAILED.value, exit_code=runner.EXIT_PRECONDITION, message=str(exc), backend=args.backend,
        )
    metrics = {"status": env_res.status, "env_dir": str(env_res.env_dir), "lockfile_sha256": env_res.lockfile_sha256, "recorded_sha256": env_res.recorded_sha256, "repair_command": env_res.repair_command}
    if env_res.status != "ok":
        return _bt_diag._finish_fail(
            action="backend-env", output_dir=output_dir, run_id=args.run_id, cmd=cmd, started_at=started_at, artifacts=artifacts, json_out=args.json_out,
            reason=env_res.status, exit_code=runner.EXIT_EXECUTION, message=env_res.detail or env_res.status, backend=env_res.backend_id.value, metrics=metrics,
        )
    return runner._complete_result(runner._success_result(
        action="backend-env", mode="local", output_dir=output_dir, run_id=args.run_id, command=cmd, started_at=started_at,
        metrics=metrics, artifacts=artifacts, backend=env_res.backend_id.value, backend_version=None,
    ), json_out=args.json_out)
