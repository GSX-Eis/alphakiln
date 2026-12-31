"""Handle automatic causal verification gate checks for Slot and FactorBase factors."""
from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import sys
from typing import Any

from tools.agent_harness import runner
from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
from tools.agent_harness.runner import HarnessResult


def _resolve_factor_db_context(
    *,
    slot_db: str | None,
    market_db: str | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Return read-only duckdb_path and matching frozen data_bindings for --slot-db / --market-db."""
    from utils.data_store import _is_snapshot_input_path, binding_contract
    from utils.market_db.research import resolve_research_market_db

    resolved_path: Path | None = None
    if market_db is not None:
        resolved_path = resolve_research_market_db(market_db)
    elif slot_db is not None:
        if not isinstance(slot_db, str) or not slot_db.strip():
            raise ValueError("--slot-db must be a nonempty path")
        resolved_path = Path(slot_db).expanduser().resolve()

    if resolved_path is None:
        return None, None

    contract = binding_contract()
    if contract:
        resolved_str = str(resolved_path)
        input_db = contract.get("input_db")
        if (
            (input_db and str(Path(input_db).expanduser().resolve()) == resolved_str)
            or _is_snapshot_input_path(resolved_str, contract)
        ):
            return resolved_str, contract
    return str(resolved_path), None


def _slot_provenance(slot: Any, fallback_config_hash: str | None = None) -> dict[str, Any]:
    profile = getattr(slot, "market_db_profile", None)
    return {
        "provider": getattr(slot, "provider_kind", None), "slot_id": getattr(slot, "slot_id", None),
        "db_id": getattr(profile, "db_id", None) if profile is not None else None,
        "profile_hash": getattr(profile, "profile_hash", None) if profile is not None else None,
        "slot_config_hash": getattr(slot, "slot_config_hash", None) or fallback_config_hash,
        "calendar_id": getattr(slot.calendar, "calendar_id", None), "calendar_hash": getattr(slot.calendar, "calendar_hash", None),
    }


def _resolve_slot_and_defaults(
    *,
    slot_arg: str | None,
    slot_id: str | None,
    slot_db: str | None,
    market_db: str | None,
    base_dir: Path,
    stack: ExitStack,
):
    from slots import build_slot_from_config, is_native_slot_provider
    from utils.duckdb_results_writer import connect_read_only_with_retry
    from slots.research import open_research_slot, resolve_research_slot

    frozen, resolved_base = resolve_research_slot(slot_arg, slot_id, base_dir)
    if market_db is not None:
        slot, _ = stack.enter_context(
            open_research_slot(market_db, frozen, resolved_base, declared_db=slot_db)
        )
    else:
        connection = None
        if is_native_slot_provider(frozen.bar_feed.provider):
            if not isinstance(slot_db, str) or not slot_db.strip():
                raise ValueError("Native Slot causal verification requires --slot-db")
            connection = connect_read_only_with_retry(Path(slot_db).expanduser().resolve())
            stack.callback(connection.close)
            connection.execute("BEGIN TRANSACTION")
        slot = build_slot_from_config(frozen, connection=connection, base_dir=resolved_base)
    return slot, frozen


def _load_period_pools_json(raw: str) -> dict[str, list[str]]:
    """Load, validate, and canonicalize a {period_key: [instrument_ids...]} mapping."""
    from utils.factor_base import FactorBase

    text = raw.strip() if isinstance(raw, str) else ""
    if not text:
        raise ValueError("--period-pools-json must not be empty")
    if text.startswith("{"):
        payload = json.loads(text)
    else:
        path = runner._resolve_repo_relative_path(text)
        if not path.is_file():
            raise FileNotFoundError(f"Period pools JSON file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError("--period-pools-json must be a non-empty JSON object mapping period_key to instrument lists")
    normalized: dict[str, list[str]] = {}
    for key, ids in payload.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("--period-pools-json keys must be non-empty strings")
        if not isinstance(ids, list) or not all(isinstance(x, str) and x.strip() for x in ids):
            raise ValueError(f"--period-pools-json[{key!r}] must be a list of non-empty instrument IDs")
        normalized[key] = sorted({x.strip() for x in ids})
    if not any(normalized.values()):
        raise ValueError("--period-pools-json must contain at least one instrument across periods")
    FactorBase._parse_stock_pool_intervals(normalized)
    return dict(sorted(normalized.items()))


def _normalize_consumed_period_pools(raw_consumed: Any) -> dict[str, list[str]]:
    if not isinstance(raw_consumed, dict) or not raw_consumed:
        raise ValueError("Dynamic-pool causal gate did not retain stock_pools_by_period")
    norm: dict[str, list[str]] = {}
    for k, ids in sorted(raw_consumed.items()):
        if not isinstance(k, str) or not k.strip() or not isinstance(ids, (list, tuple, set)):
            raise ValueError("Dynamic-pool causal gate stock_pools_by_period must map period keys to instrument lists")
        if not all(isinstance(x, str) and x.strip() for x in ids):
            raise ValueError(f"Dynamic-pool causal gate stock_pools_by_period[{k!r}] contains invalid instrument IDs")
        norm[k] = sorted({x.strip() for x in ids})
    return norm


def _assert_factor_honors_period_pools(factor: Any, expected: dict[str, list[str]], expected_union: list[str]) -> dict[str, list[str]]:
    if not getattr(factor, "use_dynamic_pool", False):
        raise ValueError("Factor ignored requested --period-pools-json (use_dynamic_pool is not True)")
    norm = _normalize_consumed_period_pools(getattr(factor, "stock_pools_by_period", None))
    if norm != expected:
        raise ValueError("Factor stock_pools_by_period does not match requested --period-pools-json")
    raw_stocks = getattr(factor, "all_stocks", None)
    if not isinstance(raw_stocks, (list, tuple, set)) or sorted({str(x).strip() for x in raw_stocks}) != expected_union:
        raise ValueError("Factor all_stocks does not match requested --period-pools-json union")
    return norm


def _default_instruments_for_slot(slot: Any, explicit: str | None) -> list[str]:
    if explicit:
        items = [item.strip() for item in explicit.split(",") if item.strip()]
        if not items or len(set(items)) != len(items):
            raise ValueError("--instruments must contain distinct nonempty instrument IDs")
        return items
    static = getattr(slot.universe, "static", None)
    if isinstance(static, dict) and static:
        first_pool = next(iter(static.values()))
        if first_pool:
            return list(first_pool)
    # Check bar_feed.root before universe.specs: futures slots populate specs with concrete contracts.
    root = getattr(slot.bar_feed, "root", None)
    if isinstance(root, str) and root:
        return [root]
    specs = getattr(slot.universe, "specs", None)
    if isinstance(specs, dict) and specs:
        return sorted(specs.keys())
    raise ValueError("--instruments is required when the Slot universe has no static instruments")


def _prefers_legacy_panel_route(cls: type, slot: Any, requested_frequency: str | None) -> bool:
    """Return True when omitted --analysis-mode targets a legacy panel factor on a panel Slot."""
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_binding import uses_legacy_panel_adapter
    from utils.time_axis.frequency import Frequency

    if not uses_legacy_panel_adapter(slot):
        return False
    if requested_frequency is not None and Frequency.parse(requested_frequency).spelling != "legacy":
        return False
    if getattr(cls, "OUTPUT_FREQUENCY", None) is not None:
        return False
    if cls._get_raw_data_for_factor is FactorBase._get_raw_data_for_factor:
        return False
    if (
        cls._fetch_market_bars is not FactorBase._fetch_market_bars
        or cls.get_bar_factor_frame is not FactorBase.get_bar_factor_frame
    ):
        return False
    if getattr(cls, "INCREMENTAL_SPEC", None) is not None:
        return False
    if cls.get_incremental_engine is not FactorBase.get_incremental_engine:
        return False
    return (
        cls.init_incremental_state is FactorBase.init_incremental_state
        or cls.step_incremental is FactorBase.step_incremental
    )


def _instantiate_gate_factor(
    cls: type,
    *,
    start_date: str,
    end_date: str,
    instruments: list[str] | None,
    slot: Any,
    frequency: str,
    args: argparse.Namespace,
    period_pools: dict[str, list[str]] | None = None,
    output_frequency: str | None = None,
    duckdb_path: str | None = None,
    data_bindings: dict[str, Any] | None = None,
) -> Any:
    """Instantiate cls for causal gate, preserving legacy 5m panel mode when --analysis-mode is omitted."""
    from utils.factor_core.slot_binding import uses_legacy_panel_adapter
    from utils.time_axis.frequency import Frequency

    kwargs: dict[str, Any] = dict(
        slot=slot,
        data_frequency=frequency,
        session_view=args.view,
        slot_execution_mode=args.slot_execution_mode,
    )
    if period_pools is not None:
        kwargs["use_dynamic_pool"] = True
        kwargs["stock_pools_by_period"] = {k: list(v) for k, v in period_pools.items()}
    else:
        kwargs["stock_pool"] = instruments
    if duckdb_path is not None:
        kwargs["duckdb_path"] = duckdb_path
    if data_bindings is not None:
        kwargs["data_bindings"] = data_bindings
    if output_frequency is not None and (
        getattr(cls, "OUTPUT_FREQUENCY", None) is not None
        or (args.analysis_mode == "cross_sectional" and not uses_legacy_panel_adapter(slot))
    ):
        kwargs["output_frequency"] = output_frequency
    elif getattr(cls, "OUTPUT_FREQUENCY", None) is not None:
        kwargs["output_frequency"] = getattr(cls, "OUTPUT_FREQUENCY")
    if args.analysis_mode is not None:
        return cls(None, cls.__name__, start_date, end_date, analysis_mode=args.analysis_mode, **kwargs)
    if _prefers_legacy_panel_route(cls, slot, args.frequency):
        try:
            factor = cls(None, cls.__name__, start_date, end_date, analysis_mode=None, **kwargs)
            freq = Frequency.parse(getattr(factor, "data_frequency", None))
            if freq.is_valid and freq.kind == "intraday" and freq.spelling == "legacy":
                return factor
        except ValueError as exc:
            if "analysis_mode must be explicit" not in str(exc):
                raise
    return cls(None, cls.__name__, start_date, end_date, analysis_mode="time_series", **kwargs)


def _handle_verify_factor_causality(args: argparse.Namespace) -> HarnessResult:
    from pydantic import ValidationError
    from tools.agent_harness.contracts import VerifyFactorCausalityInput, validation_error_message

    action = "verify-factor-causality"
    output_dir = runner._output_dir(
        action, runner._resolve_args_output_root(getattr(args, "output_root", "")), getattr(args, "run_id", "")
    )
    started_at = runner._utc_now()
    raw_factor = getattr(args, "factor", "") or ""
    raw_slot = getattr(args, "slot", None)
    command = [action]
    if raw_factor:
        command.extend(["--factor", str(raw_factor)])
    if raw_slot:
        command.extend(["--slot", str(raw_slot)])
    artifacts = runner._common_artifacts(output_dir)
    common = dict(
        action=action,
        output_dir=output_dir,
        run_id=getattr(args, "run_id", ""),
        command=command,
        started_at=started_at,
        artifacts=artifacts,
    )
    try:
        params = VerifyFactorCausalityInput.model_validate(vars(args))
    except ValidationError as exc:
        msg = validation_error_message(exc)
        result = runner._failure_result(
            **common,
            mode="preflight",
            reason="causal_gate_precondition_failed",
            exit_code=runner.EXIT_PRECONDITION,
            metrics={"exception_type": "ValidationError", "error": msg},
        )
        result.error["message"] = msg
        return runner._complete_result(result, json_out=getattr(args, "json_out", ""))

    if params.causal_gate_window_years is not None:
        command.extend(["--causal-gate-window-years", str(params.causal_gate_window_years)])
    if params.no_cache:
        command.append("--no-cache")
    if params.period_pools_json is not None:
        command.extend(["--period-pools-json", str(params.period_pools_json)])
    if params.db_snapshot_mode != "full_sha256":
        command.extend(["--db-snapshot-mode", params.db_snapshot_mode])
    if params.fake_result:
        common.pop("artifacts")  # The fake runner builds its own summary artifact.
        return runner._fake_result(**common, fake_result=params.fake_result, json_out=params.json_out)

    if params.dry_run:
        dry_metrics: dict[str, Any] = {
            "planned_factor": params.factor,
            "planned_slot": params.slot or "",
            "on_failure": params.on_failure,
            "n_truncations": params.n_truncations,
            "n_pit_samples": params.n_pit_samples,
            "seed": params.seed,
        }
        if params.causal_gate_window_years is not None:
            dry_metrics["causal_gate_window_years"] = params.causal_gate_window_years
        if params.period_pools_json is not None:
            dry_metrics["planned_period_pools_json"] = params.period_pools_json
        if params.db_snapshot_mode != "full_sha256":
            dry_metrics["planned_db_snapshot_mode"] = params.db_snapshot_mode
        return runner._complete_result(
            runner._success_result(
                **common,
                mode="dry_run",
                reason="dry_run",
                metrics=dry_metrics,
            ),
            json_out=params.json_out,
        )

    from backtest_and_analysis.evaluation.acceptance_binding import (
        database_snapshot, effective_input_metrics, factor_source_sha256, try_database_snapshot,
    )
    from utils.code_version import resolve_code_version
    from backtest_and_analysis.factor_loader import FactorLoader

    try:
        if not params.factor:
            raise ValueError("--factor is required")
        factor_path = runner._resolve_repo_relative_path(params.factor)
        if not factor_path.is_file():
            raise FileNotFoundError(f"Factor file not found: {factor_path}")
        with redirect_stdout(sys.stderr):
            classes = FactorLoader.load_factor_class_from_file(str(factor_path), params.factor_class)
        if not classes:
            raise ValueError(f"No FactorBase subclasses found in {factor_path}")

        sources = {factor_source_sha256(cls) for cls in classes}
        if len(sources) != 1 or None in sources:
            raise ValueError("Missing or inconsistent factor source")
        source_digest, = sources
        code_version = resolve_code_version()[0]
        with ExitStack() as stack:
            slot_arg = params.slot
            if isinstance(slot_arg, str) and slot_arg and slot_arg != "jq_ashare_local":
                cand = runner._resolve_repo_relative_path(slot_arg)
                if cand.is_file():
                    slot_arg = str(cand)
            market_db = params.market_db
            slot_db = params.slot_db
            slot = None
            frozen = None
            if slot_arg is not None or market_db is not None:
                slot, frozen = _resolve_slot_and_defaults(
                    slot_arg=slot_arg,
                    slot_id=params.slot_id,
                    slot_db=slot_db,
                    market_db=market_db,
                    base_dir=factor_path.parent,
                    stack=stack,
                )
            else:
                raise ValueError("--slot or --market-db is required for verify-factor-causality")

            duckdb_path, data_bindings = _resolve_factor_db_context(
                slot_db=slot_db,
                market_db=market_db,
            )

            sessions = slot.calendar.sessions()
            if sessions.empty:
                raise ValueError("Slot calendar has no sessions")
            start_date = params.start_date or sessions[0].strftime("%Y-%m-%d")
            end_date = params.end_date or sessions[-1].strftime("%Y-%m-%d")
            from utils.time_axis.frequency import (
                resolve_slot_factor_frequencies,
                validate_slot_factor_instance_frequencies,
            )

            slot_decl_freq = frozen.bar_feed.options.get("frequency") if frozen is not None else None
            resolved_specs: list[tuple[type, str, str, str, bool]] = []
            for cls in classes:
                canonical_freq, canonical_out_freq = resolve_slot_factor_frequencies(
                    slot,
                    cls,
                    requested_frequency=params.frequency,
                    slot_declared_frequency=slot_decl_freq,
                    analysis_mode=params.analysis_mode,
                )
                legacy_panel = params.analysis_mode is None and _prefers_legacy_panel_route(cls, slot, params.frequency)
                factor_freq = params.frequency if (params.frequency is not None and legacy_panel) else canonical_freq
                resolved_specs.append((cls, factor_freq, canonical_freq, canonical_out_freq, legacy_panel))
            period_pools = (
                _load_period_pools_json(params.period_pools_json)
                if params.period_pools_json is not None
                else None
            )
            if period_pools is not None:
                import pandas as pd
                from utils.factor_base import FactorBase

                end_ts = pd.Timestamp(end_date).normalize()
                for period_key, ids in period_pools.items():
                    (period_start, _, _), = FactorBase._parse_stock_pool_intervals({period_key: ids})
                    if period_start > end_ts:
                        raise ValueError(
                            f"--period-pools-json period key {period_key!r} starts after end_date {end_date!r}"
                        )
            expected_period_union = (
                sorted({s for ids in period_pools.values() for s in ids})
                if period_pools is not None
                else []
            )
            requested = None if period_pools is not None else _default_instruments_for_slot(slot, params.instruments)
            consumed_pools: list[list[str]] = []
            consumed_period_maps: list[dict[str, list[str]] | None] = []
            static_pool = True

            connection = getattr(slot.bar_feed, "connection", None)
            snapshot = try_database_snapshot(connection, snapshot_mode=params.db_snapshot_mode)
            gate_parameters = dict(n_truncations=params.n_truncations, n_pit_samples=params.n_pit_samples,
                                   seed=params.seed, on_failure=params.on_failure, use_cache=not params.no_cache)
            if params.causal_gate_window_years is not None:
                gate_parameters["causal_gate_window_years"] = params.causal_gate_window_years
            modes = set()
            reports: list[dict[str, Any]] = []
            warnings: list[str] = []
            verified_freqs: list[tuple[str, str]] = []
            for cls, factor_freq, canonical_freq, canonical_out_freq, legacy_panel in resolved_specs:
                factor = _instantiate_gate_factor(
                    cls,
                    start_date=start_date,
                    end_date=end_date,
                    instruments=requested.copy() if requested is not None else None,
                    period_pools=period_pools,
                    slot=slot,
                    frequency=factor_freq,
                    output_frequency=canonical_out_freq,
                    args=params,
                    duckdb_path=duckdb_path,
                    data_bindings=data_bindings,
                )
                try:
                    actual_in, actual_out = validate_slot_factor_instance_frequencies(
                        slot,
                        factor,
                        expected_input_frequency=None if legacy_panel else canonical_freq,
                        expected_output_frequency=None if legacy_panel else canonical_out_freq,
                        slot_declared_frequency=slot_decl_freq,
                    )
                    verified_freqs.append((actual_in, actual_out))
                    modes.add(factor.analysis_mode)
                    if period_pools is not None:
                        _assert_factor_honors_period_pools(factor, period_pools, expected_period_union)
                    gate = verify_factor_causality(factor, **gate_parameters, apply_to_factor=True)
                    if period_pools is not None or getattr(factor, "use_dynamic_pool", False):
                        norm_consumed = (
                            _assert_factor_honors_period_pools(factor, period_pools, expected_period_union)
                            if period_pools is not None
                            else _normalize_consumed_period_pools(getattr(factor, "stock_pools_by_period", None))
                        )
                        consumed_period_maps.append(norm_consumed)
                        consumed_pools.append(expected_period_union if period_pools is not None else sorted(set(factor.all_stocks)))
                        static_pool = False
                    else:
                        consumed_period_maps.append(None)
                        # The Slot clock and Bar reader both consume all_stocks.
                        consumed_pools.append(list(dict.fromkeys(factor.all_stocks)))
                finally:
                    factor.close()
                report = gate.to_dict()
                reports.append(report)
                if gate.status == "failed_fallback":
                    warnings.append(
                        f"{cls.__name__} failed causal gate ({gate.failure_reason}); "
                        f"falling back to pit_replay"
                    )

            if snapshot is not None and database_snapshot(connection, snapshot_mode=params.db_snapshot_mode) != snapshot:
                raise ValueError("Causal gate snapshot changed")

        if hashlib.sha256(factor_path.read_bytes()).hexdigest() != source_digest:
            raise ValueError("Factor source changed during causal verification")
        primary = reports[0]
        instruments = consumed_pools[0]
        primary_period_pools = (
            consumed_period_maps[0]
            if (
                not static_pool
                and consumed_period_maps[0] is not None
                and all(m == consumed_period_maps[0] for m in consumed_period_maps[1:])
            )
            else None
        )
        all_ok = all(item["ok"] for item in reports)
        metrics: dict[str, Any] = {
            "gate_parameters": {**gate_parameters, "analysis_mode": next(iter(modes)) if len(modes) == 1 else None},
            "db_snapshot": snapshot,
            "factor_source_sha256": source_digest,
            "code_version": code_version,
            "causal_gate": primary,
            "causal_gates": reports,
            **_slot_provenance(slot),
            "frequency": verified_freqs[0][0],
            "output_frequency": verified_freqs[0][1],
            "start_date": start_date,
            "end_date": end_date,
            "instruments": instruments,
            **({"period_pools_map_gate": primary_period_pools} if primary_period_pools is not None else {}),
        }
        if not all_ok:
            failed = next(item for item in reports if not item["ok"])
            metrics["failure_reason"] = "causal_fast_path_gate_failed"
            result = runner._failure_result(
                **common,
                mode="local",
                reason="causal_fast_path_gate_failed",
                exit_code=runner.EXIT_QUALITY_GATE,
                metrics=metrics,
                warnings=warnings,
            )
            result.error = {
                "code": "causal_fast_path_gate_failed",
                "message": (
                    f"Causal fast-path gate rejected {failed['factor_name']}: "
                    f"{failed['failure_reason']}"
                ),
                "details": {"causal_gate": failed},
            }
            return runner._complete_result(result, json_out=params.json_out)

        if modes == {"cross_sectional"} and metrics["provider"] == "cn_equity_bars":
            effective_pools: dict[str, list[str]] | None = None
            if static_pool and all(set(pool) == set(instruments) for pool in consumed_pools[1:]):
                effective_pools = {f"{start_date}..{end_date}": instruments}
            elif primary_period_pools is not None:
                effective_pools = primary_period_pools
            if effective_pools is not None:
                # The attempt directory is nested under <run_id>/attempts/.
                effective_run_id = params.run_id or output_dir.parents[1].name
                metrics.update(effective_input_metrics(
                    effective_run_id, snapshot, effective_pools, start_date, end_date,
                ))
        return runner._complete_result(
            runner._success_result(
                **common,
                mode="local",
                metrics=metrics,
                warnings=warnings,
            ),
            json_out=params.json_out,
        )
    except (OSError, ValueError, TypeError, LookupError, ImportError) as exc:
        result = runner._failure_result(
            **common,
            mode="preflight",
            reason="causal_gate_precondition_failed",
            exit_code=runner.EXIT_PRECONDITION,
            metrics={"exception_type": type(exc).__name__, "error": str(exc)},
        )
        result.error["message"] = str(exc)
        return runner._complete_result(result, json_out=params.json_out)
    except Exception as exc:
        result = runner._failure_result(
            **common,
            mode="local",
            reason="causal_gate_execution_failed",
            exit_code=runner.EXIT_EXECUTION,
            metrics={"exception_type": type(exc).__name__, "error": str(exc)},
        )
        result.error["message"] = str(exc)
        return runner._complete_result(result, json_out=params.json_out)
