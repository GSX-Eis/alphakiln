"""Harness handlers for `backtest` and `backend-env` subcommands."""
from __future__ import annotations

import argparse, contextlib, hashlib, inspect, io, json, math, os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import duckdb
import numpy as np, pandas as pd, yaml

from backtest_and_analysis.execution_record.metrics import compute_record_metrics
from factor_synthesis.strategy_bundle import MANIFEST_FILENAME as BUNDLE_MANIFEST_FILENAME
from factor_synthesis.strategy_bundle import StrategyBundleError, verify_strategy_bundle
from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import write_execution_record_artifact
from factor_synthesis.vectorbt_adapter.futures_execution import (
    FuturesExecutionConfig,
    FuturesExecutionError,
    FuturesMarginError,
    execute_portfolio_simulation,
    parse_futures_execution_config,
)
from factor_synthesis.vectorbt_adapter.slot_provider import sanitize_execution_prices
from utils.contracts import execution_rules
from targets._contracts.manifest import DeployArtifactManifest, verify_deploy_manifest
from targets._contracts.normalization import DEPLOY_MANIFEST_FILENAME, TARGET_BUNDLE_INVALID, DeployTargetError
from targets.signal_export import SignalExportTarget
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from targets.signal_export.schema import (
    SIGNAL_EXPORT_SCHEMA_VERSION_V1, SIGNAL_EXPORT_SCHEMA_VERSION_V2, SIGNAL_EXPORT_TARGET_ID,
    load_bundle_signal_positions, resolve_slot_calendar_hash, validate_bundle_calendar_hash, validate_market_identity_mapping,
)
from tools.agent_harness import runner
from tools.backtest_backends._slippage import canonical_slippage_overrides
from tools.backtest_backends.env import check_env, repair_command_for, sha256_file, sync_env
from tools.backtest_backends.importer import (
    ContractSpecRecord, VerificationPolicy, import_execution_record, load_contract_specs,
)
from tools.backtest_backends.launcher import (
    EXIT_CONFIG_ERROR, JOB_DIRNAME, RECORD_DIRNAME, RUN_META_FILENAME, FailureReason,
    _sha256_canonical_json, _try_reuse, compute_adapter_run_key, compute_run_key, launch_backend,
)
from tools.backtest_backends.crypto_perp_native import CryptoPerpConfig, CryptoPerpStrategy, resolve_crypto_perp_strategy, run_crypto_perp_backtest
from tools.backtest_backends.nautilus.adapter import resolve_nautilus_strategy
from tools.backtest_backends.registry import BacktestBackendError, get_backend
from tools.backtest_backends.snapshot import SNAPSHOT_ROLE_PIT_EVENTS, BacktestSnapshotResult, export_backtest_snapshot
from tools.backtest_backends.strategy_loader import (
    REDACTED_STRATEGY_PARAMS, REDACTED_STRATEGY_PATH, candidate_strategy_source_path,
    load_strategy_class, load_strategy_params, redact_strategy_ref, resolve_allowed_strategy_roots,
)
from utils.contracts.execution_record import (
    IMPORT_VERDICT_FILENAME, RECORD_METADATA_FILENAME, TABLE_SCHEMAS, BackendId, ExecutionRecordError,
)
from utils.data_store import binding_contract
from utils.local_outputs import json_compatible, reserve_output_directory
from utils.market_db.bindings import open_market_db
from utils.market_db.errors import MarketDbProfileError
from utils.protected_paths import (
    collect_protected_readonly_paths,
    expand_db_sidecar_paths,
    load_env_data_bindings,
    raw_output_root,
    safe_cleanup_owned_dir,
    validate_output_path,
    write_bytes_anchored,
)
from utils.session_calendar import calendar_annual_sessions
from utils.slots.contracts import InstrumentSpec
from utils.time_axis import BarSchedule, Frequency

_DEFAULT_CAPITAL, _DEFAULT_WEIGHT_TOL = 1_000_000.0, 0.01
_DEFAULT_RULES_MISSING_PRODUCT_HINT = (
    "Built-in config/markets/cn_futures/rules.yaml only defines synthetic verification products "
    "(SYN, SYN_RATE); configure backtest.rules_path or pass --backend vectorbt_native during transition."
)
_MISSING_PRODUCT_RULES_TOKENS = (
    "Cannot infer product_root",
    "Cannot resolve execution rules",
    "Unknown CN futures product_root",
    "Failed to build CN futures rule tables",
    "Failed to build execution rule tables",
)
_NAUTILUS_DIAGNOSTICS_FILENAME = "diagnostics.json"
_NAUTILUS_DIAG_COUNT_KEYS = (
    "margin_clipped_events",
    "liquidation_count",
    "open_deferred_rolls_at_end",
    "lot_floored_to_zero_events",
)
_CRYPTO_PERP_DIAG_COUNT_KEYS = (
    "liquidation_count",
    "margin_clipped_events",
    "below_min_qty_events",
    "below_min_notional_events",
    "step_rounded_to_zero_events",
    "l2_depth_rejected_events",
    "duplicate_funding_rows_skipped",
)
_OWNED_RECORD_FILENAMES: frozenset[str] = frozenset(
    {RECORD_METADATA_FILENAME, *(f"{name}.parquet" for name in TABLE_SCHEMAS)}
)


def _parse_timeout_sec(cli_timeout: Any, cfg_bt: Mapping[str, Any]) -> float:
    raw = cli_timeout if cli_timeout is not None else cfg_bt.get("timeout_sec", 600.0)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Invalid backtest timeout_sec: {raw!r} (must be a finite number > 0)")
    try:
        value = float(raw)
    except OverflowError as exc:
        raise ValueError(f"Invalid backtest timeout_sec: {raw!r} (must be a finite number > 0)") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"Invalid backtest timeout_sec: {raw!r} (must be a finite number > 0)")
    return value


def _parse_backtest_number(field: str, raw: Any, *, positive: bool = False, allow_negative: bool = False) -> float:
    qualifier = " > 0" if positive else ("" if allow_negative else " >= 0")
    message = f"backtest.{field} must be a finite number{qualifier}"
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(message)
    try:
        value = float(raw)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(value) or (positive and value <= 0.0) or (not allow_negative and value < 0.0):
        raise ValueError(message)
    return value


def _protected_output_paths(
    data_bindings: Mapping[str, Any] | None, *, extra_readonly: Sequence[str | Path | None] = (),
) -> tuple[Path, ...]:
    return collect_protected_readonly_paths(
        repo_root=runner.REPO_ROOT, data_bindings=data_bindings, extra_readonly=extra_readonly, include_env=True,
    )


def _raw_output_root(raw: str) -> Path:
    return raw_output_root(raw, default_root=runner._default_output_root())


def _validate_output_path(
    raw_path: str | Path, *, label: str, protected: Sequence[Path], must_be_under: Path | None = None, expect_dir: bool = True,
) -> Path:
    return validate_output_path(raw_path, label=label, protected=protected, must_be_under=must_be_under, expect_dir=expect_dir)


def _collect_market_db_readonly_paths(db_ref: Any, data_bindings: Mapping[str, Any] | None) -> tuple[Path, ...]:
    if not isinstance(db_ref, (str, Path)):
        return ()
    text = os.fspath(db_ref) if isinstance(db_ref, os.PathLike) else str(db_ref)
    if not text.strip():
        return ()
    mdbs = data_bindings.get("market_dbs") if isinstance(data_bindings, Mapping) else None
    if isinstance(mdbs, Mapping) and text in mdbs:
        return expand_db_sidecar_paths(mdbs[text])
    cand = Path(text).expanduser()
    if isinstance(db_ref, Path) or cand.is_absolute() or os.sep in text or cand.suffix.lower() == ".duckdb" or cand.exists() or cand.is_symlink():
        return expand_db_sidecar_paths(cand)
    return ()


def _collect_slot_readonly_paths(slot_arg: Any) -> tuple[Path, ...]:
    if not isinstance(slot_arg, (str, Path)):
        return ()
    text = os.fspath(slot_arg) if isinstance(slot_arg, os.PathLike) else str(slot_arg)
    if not text.strip() or text.strip() == "jq_ashare_local":
        return ()
    cand = Path(text).expanduser()
    return (cand.resolve(),) if (cand.exists() or cand.is_symlink()) else ()


def _collect_sensitive_strategy_tokens(items: Sequence[str | Path | None]) -> tuple[str, ...]:
    tokens: list[str] = []
    for item in items:
        if item is None:
            continue
        raw = os.fspath(item) if isinstance(item, os.PathLike) else str(item)
        if not raw.strip():
            continue
        tokens.append(raw)
        try:
            p = Path(raw).expanduser()
            tokens.append(str(p))
            tokens.append(str(p.resolve()))
        except (OSError, RuntimeError):
            pass
    return tuple(sorted({t for t in tokens if len(t) > 1}, key=len, reverse=True))


def _redact_sensitive_text(text: str, sensitive_tokens: Sequence[str]) -> str:
    if not text or not sensitive_tokens:
        return text
    out = text
    for tok in sensitive_tokens:
        if tok in out:
            out = out.replace(tok, REDACTED_STRATEGY_PATH)
    return out


def _strategy_source_candidate(strategy_ref: Any, *, allowed_strategy_roots: Any = None, backend_hint: str | None = None) -> Path | None:
    from tools.backtest_backends import crypto_perp_native as cp_mod
    from tools.backtest_backends.nautilus import adapter as na_mod

    n_pair = (na_mod.STRATEGIES_DIR, "tools.backtest_backends.nautilus.strategies.")
    c_pair = (cp_mod.STRATEGIES_DIR, "tools.backtest_backends.crypto_perp_native.strategies.")
    pairs = (c_pair,) if backend_hint == BackendId.CRYPTO_PERP_NATIVE.value else ((n_pair,) if backend_hint == BackendId.NAUTILUS.value else (n_pair, c_pair))
    for bdir, prefix in pairs:
        if (cand := candidate_strategy_source_path(strategy_ref, builtin_dir=bdir, builtin_pkg_prefix=prefix, allowed_strategy_roots=allowed_strategy_roots)) is not None:
            return cand
    return None


def _can_bind_sig(sig: inspect.Signature, /, *args: Any, **kwargs: Any) -> bool:
    try:
        sig.bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def _instantiate_crypto_perp_strategy(cls: type, params: Mapping[str, Any]) -> CryptoPerpStrategy:
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError) as exc:
        raise BacktestBackendError(f"Strategy class {cls.__name__!r} has an uninspectable constructor") from exc
    if not params:
        if _can_bind_sig(sig):
            inst = cls()
        elif _can_bind_sig(sig, params):
            inst = cls(params)
        else:
            raise BacktestBackendError(
                f"Strategy class {cls.__name__!r} constructor {sig} requires arguments not provided by strategy_params"
            )
    else:
        if _can_bind_sig(sig, params):
            inst = cls(params)
        elif all(isinstance(k, str) for k in params) and _can_bind_sig(sig, **params):
            inst = cls(**params)
        else:
            raise BacktestBackendError(
                f"Strategy class {cls.__name__!r} constructor {sig} does not accept strategy_params"
            )
    if not isinstance(inst, CryptoPerpStrategy):
        raise BacktestBackendError(f"Strategy class {cls.__name__!r} must instantiate CryptoPerpStrategy")
    return inst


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


def _load_backtest_config(raw_path: str) -> dict[str, Any]:
    if not raw_path:
        return {}
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Backtest config not found: {path}")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if data is not None and not isinstance(data, Mapping):
        raise ValueError(f"Backtest config must be a mapping: {path}")
    return dict(data["backtest"]) if isinstance(data, Mapping) and isinstance(data.get("backtest"), Mapping) else {}


def _load_v2_pack(pack_dir: Path, *, expected_bundle: Any = None) -> tuple[Path, DeployArtifactManifest, dict[str, str], pd.DataFrame, str]:
    raw_manifest = json.loads((pack_dir / DEPLOY_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    if isinstance(raw_manifest, Mapping):
        meta = raw_manifest.get("metadata")
        if raw_manifest.get("target_id") == SIGNAL_EXPORT_TARGET_ID and (not isinstance(meta, Mapping) or meta.get("schema_version") in (None, SIGNAL_EXPORT_SCHEMA_VERSION_V1)):
            raise ValueError("v1 signal pack (signal_export.v1) is not supported; please re-export a v2 signal pack (signal_export.v2) with --market-db and --slot")
    manifest = verify_deploy_manifest(pack_dir)
    if manifest.target_id != SIGNAL_EXPORT_TARGET_ID or manifest.metadata.get("schema_version") != SIGNAL_EXPORT_SCHEMA_VERSION_V2:
        raise ValueError(f"Unsupported signal pack ({manifest.target_id}/{manifest.metadata.get('schema_version')}); re-export as {SIGNAL_EXPORT_TARGET_ID}/{SIGNAL_EXPORT_SCHEMA_VERSION_V2}")
    if expected_bundle is not None and (manifest.bundle_hash != expected_bundle.bundle_hash or manifest.strategy_id != expected_bundle.strategy_id):
        raise ValueError(f"Signal pack ({manifest.strategy_id}/{manifest.bundle_hash}) does not match StrategyBundle ({expected_bundle.strategy_id}/{expected_bundle.bundle_hash})")
    identity = validate_market_identity_mapping(manifest.metadata.get("market_identity"), expected_slot_id=manifest.slot_id)
    provenance = manifest.metadata.get("provenance")
    inputs = provenance.get("inputs") if isinstance(provenance, Mapping) else None
    research_hash = inputs.get("calendar_hash") if isinstance(inputs, Mapping) else None
    validate_bundle_calendar_hash(research_hash, identity["calendar_hash"], code=TARGET_BUNDLE_INVALID)
    if expected_bundle is not None:
        validate_bundle_calendar_hash(
            expected_bundle.calendar_hash, identity["calendar_hash"], code=TARGET_BUNDLE_INVALID,
        )
    by_path = {entry.path: entry.sha256 for entry in manifest.artifacts}
    for fname, is_pq in ((TARGET_POSITIONS_PARQUET_FILENAME, True), (TARGET_POSITIONS_JSONL_FILENAME, False)):
        if fname in by_path:
            p = pack_dir / fname
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"Invalid target positions artifact: {p}")
            df = pd.read_parquet(p) if is_pq else pd.DataFrame([json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
            return pack_dir.resolve(), manifest, identity, df, by_path[fname]
    raise ValueError("Signal pack missing target_positions artifact")


def _parse_execution_price_field(cfg_bt: Mapping[str, Any]) -> str:
    raw = cfg_bt.get("execution_price_field", "open")
    if not isinstance(raw, str) or raw.strip().lower() != "open":
        raise ValueError(f"Unsupported backtest.execution_price_field: {raw!r} (only 'open' is supported)")
    return "open"


_RESERVED_UNSUPPORTED_INSTRUMENT_KINDS = frozenset({"inverse_perp", "option"})
_NAUTILUS_UNSUPPORTED_INSTRUMENT_KINDS = _RESERVED_UNSUPPORTED_INSTRUMENT_KINDS
_NAUTILUS_SUPPORTED_FILL_MODELS = frozenset({"bar_open", "l2_orderbook"})
_NAUTILUS_SUPPORTED_FEE_MODELS = frozenset({"offset_schedule", "flat_bps", "maker_taker"})
_NAUTILUS_SUPPORTED_MARGIN_MODELS = frozenset({"none", "futures_margin"})
_CRYPTO_PERP_UNSUPPORTED_KINDS = frozenset({"inverse_perp", "option", "spot", "equity", "dated_futures", "futures"})
_CRYPTO_AUX_ROLES = ("funding_rates", "mark_and_index_bars", "orderbook_l2")


class _PreconditionAbort(Exception):
    def __init__(self, result: runner.HarnessResult) -> None:
        self.result = result


def _is_futures_slot(slot: Any) -> bool:
    prof = getattr(slot, "market_db_profile", None)
    if prof is not None:
        asset_classes = tuple(getattr(prof, "asset_classes", ()) or ())
        domain = str(getattr(prof, "market_domain", "") or "").lower()
        if "futures" in asset_classes or "futures" in domain:
            return True
    if getattr(getattr(slot, "bar_feed", None), "provider_kind", None) == "futures":
        return True
    return "futures" in str(getattr(slot, "slot_id", "")).lower()


def _is_domestic_futures_calendar(slot: Any) -> bool:
    return bool(getattr(getattr(slot, "calendar", None), "is_domestic_futures", False))


def _ruleset_declared_kinds(ruleset: execution_rules.ExecutionRuleSet) -> set[str]:
    kinds = {str(k) for k in ruleset.defaults}
    for ov in ruleset.contracts.values():
        if isinstance(ov, Mapping) and "instrument_kind" in ov and ov["instrument_kind"] is not None:
            kinds.add(str(ov["instrument_kind"]))
    return kinds


def _parse_venue_capitals(cfg_bt: Mapping[str, Any]) -> dict[str, float] | None:
    raw_vcap = cfg_bt.get("venue_capitals")
    if raw_vcap is None:
        return None
    if not isinstance(raw_vcap, Mapping) or not raw_vcap:
        raise ValueError("backtest.venue_capitals must be a non-empty mapping")
    parsed: dict[str, float] = {}
    for raw_k, raw_v in raw_vcap.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise ValueError(f"backtest.venue_capitals key must be a non-empty string, got {raw_k!r}")
        venue = raw_k.strip()
        if venue in parsed:
            raise ValueError(f"Duplicate backtest.venue_capitals key: {venue!r}")
        parsed[venue] = _parse_backtest_number(f"venue_capitals.{venue}", raw_v, positive=True)
    return parsed


def _slot_instrument_spec(slot: Any, cid: str) -> Any:
    universe = getattr(slot, "universe", None)
    if universe is not None and hasattr(universe, "instrument_spec"):
        try:
            return universe.instrument_spec(cid)
        except (KeyError, LookupError, ValueError):
            return None
    return None


def _resolve_contract_venue(cid: str, spec: ContractSpecRecord | None, slot: Any) -> str:
    if spec is not None and isinstance(spec.venue, str) and spec.venue.strip():
        return spec.venue.strip()
    slot_spec = _slot_instrument_spec(slot, cid)
    if slot_spec is not None and isinstance(getattr(slot_spec, "venue", None), str) and slot_spec.venue.strip():
        return slot_spec.venue.strip()
    return cid.rsplit(".", 1)[1].strip() if "." in cid else ""


def _validate_nautilus_specs(
    contracts: Sequence[str], specs: Mapping[str, ContractSpecRecord], slot: Any
) -> None:
    prof_ccy = getattr(getattr(slot, "market_db_profile", None), "currency", None)
    prof_ccy_norm = prof_ccy.strip().upper() if isinstance(prof_ccy, str) and prof_ccy.strip() else None
    currencies: set[str] = set()
    for cid in sorted(set(contracts) | set(specs)):
        spec = specs.get(cid)
        slot_spec = _slot_instrument_spec(slot, cid)
        for src in (spec, slot_spec):
            if src is None:
                continue
            if (ik := getattr(src, "instrument_kind", None)) in _RESERVED_UNSUPPORTED_INSTRUMENT_KINDS:
                raise ValueError(f"nautilus backend does not support reserved instrument_kind {ik!r} for {cid!r}")
            if getattr(src, "pnl_model", None) == "inverse":
                raise ValueError(f"nautilus backend does not support pnl_model='inverse' for {cid!r}")
        raw_c = (
            (spec.settlement_currency if spec is not None else None)
            or (getattr(slot_spec, "settlement_currency", None) if slot_spec is not None else None)
            or (getattr(slot_spec, "currency", None) if slot_spec is not None else None)
            or prof_ccy_norm
        )
        if isinstance(raw_c, str) and raw_c.strip():
            currencies.add(raw_c.strip().upper())
    if len(currencies) > 1:
        raise ValueError(f"nautilus backend requires a single shared settlement currency, got {sorted(currencies)}")


def _active_slot_specs(slot: Any, instruments: Sequence[str] | None) -> list[Any]:
    specs = getattr(getattr(slot, "universe", None), "specs", None)
    if instruments is not None:
        out: list[Any] = []
        for cid in instruments:
            sp = specs.get(cid) if isinstance(specs, Mapping) else None
            if sp is None:
                sp = _slot_instrument_spec(slot, cid)
            if sp is not None:
                out.append(sp)
        return out
    return [s for s in specs.values() if s is not None] if isinstance(specs, Mapping) else []


def _backend_capability_mismatch(
    backend_id: BackendId,
    *,
    slot: Any,
    ruleset: execution_rules.ExecutionRuleSet | None,
    instruments: Sequence[str] | None = None,
) -> str | None:
    prof = getattr(slot, "market_db_profile", None)
    slot_assets = {str(a) for a in (getattr(prof, "asset_classes", ()) or ())}
    if reserved := sorted(slot_assets & _RESERVED_UNSUPPORTED_INSTRUMENT_KINDS):
        return f"slot asset_classes {reserved} are reserved (fail-closed) and unsupported"
    kinds = _ruleset_declared_kinds(ruleset) if ruleset is not None else set()
    if reserved_k := sorted(kinds & _RESERVED_UNSUPPORTED_INSTRUMENT_KINDS):
        return f"execution rules instrument_kind {reserved_k} are reserved (fail-closed) and unsupported"
    active_specs = _active_slot_specs(slot, instruments)
    if active_specs:
        spec_kinds = {str(s.instrument_kind) for s in active_specs if getattr(s, "instrument_kind", None)}
        if reserved_s := sorted(spec_kinds & _RESERVED_UNSUPPORTED_INSTRUMENT_KINDS):
            return f"slot instrument_kind {reserved_s} are reserved (fail-closed) and unsupported"
        if any(getattr(s, "pnl_model", None) == "inverse" for s in active_specs):
            return "slot pnl_model='inverse' is reserved (fail-closed) and unsupported"

    if backend_id == BackendId.NAUTILUS:
        currencies: set[str] = set()
        for s in active_specs:
            raw_c = getattr(s, "settlement_currency", None) or getattr(s, "currency", None)
            if isinstance(raw_c, str) and raw_c.strip():
                currencies.add(raw_c.strip().upper())
        if len(currencies) > 1:
            return f"nautilus backend requires a single shared settlement currency, got {sorted(currencies)}"
        if ruleset is None:
            return None
        checks = (
            (bool(bad := sorted(kinds & _NAUTILUS_UNSUPPORTED_INSTRUMENT_KINDS)), f"instrument_kind {bad}"),
            (ruleset.carry_model.kind == "funding_rate", "carry_model.kind='funding_rate' (route to 'crypto_perp_native')"),
            (ruleset.carry_model.kind != "none", f"carry_model.kind={ruleset.carry_model.kind!r}"),
            (ruleset.margin_model.kind == "isolated_cross_mmr", "margin_model.kind='isolated_cross_mmr' (route to 'crypto_perp_native')"),
            (ruleset.margin_model.kind not in _NAUTILUS_SUPPORTED_MARGIN_MODELS, f"margin_model.kind={ruleset.margin_model.kind!r}"),
            (ruleset.margin_model.liquidation_price_source == "mark_price", "margin_model.liquidation_price_source='mark_price' (route to 'crypto_perp_native')"),
            (ruleset.margin_model.liquidation_price_source != "bar_close", f"margin_model.liquidation_price_source={ruleset.margin_model.liquidation_price_source!r}"),
            (ruleset.fill_model.kind not in _NAUTILUS_SUPPORTED_FILL_MODELS, f"fill_model.kind={ruleset.fill_model.kind!r}"),
            (ruleset.fill_model.t_plus != 0, f"fill_model.t_plus={ruleset.fill_model.t_plus}"),
            (ruleset.fee_model.kind not in _NAUTILUS_SUPPORTED_FEE_MODELS, f"fee_model.kind={ruleset.fee_model.kind!r}"),
            (ruleset.fee_model.stamp_duty_sell_rate > 0.0, f"fee_model.stamp_duty_sell_rate={ruleset.fee_model.stamp_duty_sell_rate}"),
        )
        return next((f"nautilus backend does not support {msg}" for failed, msg in checks if failed), None)

    if backend_id == BackendId.CRYPTO_PERP_NATIVE:
        if ruleset is not None:
            checks = (
                (bool(bad := sorted(kinds & _CRYPTO_PERP_UNSUPPORTED_KINDS)), f"instrument_kind {bad}"),
                (ruleset.price_limit_model.enabled, "price_limit_model.enabled=True"),
                (ruleset.fill_model.t_plus != 0, f"fill_model.t_plus={ruleset.fill_model.t_plus}"),
                (ruleset.fee_model.stamp_duty_sell_rate > 0.0, f"fee_model.stamp_duty_sell_rate={ruleset.fee_model.stamp_duty_sell_rate}"),
                (ruleset.carry_model.kind == "borrow_dividend", "carry_model.kind='borrow_dividend'"),
                (ruleset.margin_model.kind not in ("isolated_cross_mmr", "futures_margin"), f"margin_model.kind={ruleset.margin_model.kind!r}"),
                (ruleset.margin_model.liquidation_price_source != "mark_price", f"margin_model.liquidation_price_source={ruleset.margin_model.liquidation_price_source!r}"),
            )
            return next((f"crypto_perp_native backend does not support {msg}" for failed, msg in checks if failed), None)
        return None

    if backend_id == BackendId.VECTORBT_NATIVE and ruleset is not None:
        checks = (
            (ruleset.carry_model.kind != "none", f"carry_model.kind={ruleset.carry_model.kind!r}"),
            (ruleset.margin_model.kind == "isolated_cross_mmr", "margin_model.kind='isolated_cross_mmr'"),
            (ruleset.margin_model.liquidation_price_source != "bar_close", f"margin_model.liquidation_price_source={ruleset.margin_model.liquidation_price_source!r}"),
            (ruleset.fill_model.kind != "bar_open", f"fill_model.kind={ruleset.fill_model.kind!r}"),
            (ruleset.fill_model.t_plus != 0, f"fill_model.t_plus={ruleset.fill_model.t_plus}"),
            (ruleset.price_limit_model.enabled, "execution_rules.v1 price limits (rules_path)"),
        )
        return next(
            (f"vectorbt_native backend does not support {msg}" for failed, msg in checks if failed),
            "vectorbt_native backend does not execute external execution_rules.v1 files (rules_path); omit rules_path or select a rule-capable backend",
        )
    return None


def _wants_crypto_perp_native(
    ruleset: execution_rules.ExecutionRuleSet, slot: Any, *, instruments: Sequence[str] | None = None,
) -> bool:
    kinds = _ruleset_declared_kinds(ruleset)
    active_specs = _active_slot_specs(slot, instruments)
    spec_kinds = {str(s.instrument_kind) for s in active_specs if getattr(s, "instrument_kind", None)}
    all_kinds = kinds | spec_kinds
    is_linear_perp = "linear_perp" in all_kinds and not (all_kinds & _CRYPTO_PERP_UNSUPPORTED_KINDS)
    needs_perp_cap = (
        ruleset.carry_model.kind == "funding_rate"
        or ruleset.margin_model.kind == "isolated_cross_mmr"
        or ruleset.margin_model.liquidation_price_source == "mark_price"
    )
    return (
        is_linear_perp
        and needs_perp_cap
        and _backend_capability_mismatch(
            BackendId.CRYPTO_PERP_NATIVE, slot=slot, ruleset=ruleset, instruments=instruments
        ) is None
    )


def _resolve_backend_route(
    explicit_backend_id: BackendId | None,
    *,
    slot: Any,
    explicit_ruleset: execution_rules.ExecutionRuleSet | None,
    rules_label: str | None = None,
    instruments: Sequence[str] | None = None,
) -> BackendId:
    """Resolve backtest backend via 3-tier deterministic priority with fail-closed capability check."""
    if explicit_backend_id is not None:
        if (mismatch := _backend_capability_mismatch(
            explicit_backend_id, slot=slot, ruleset=explicit_ruleset, instruments=instruments
        )) is not None:
            raise ValueError(mismatch)
        return explicit_backend_id
    if explicit_ruleset is not None:
        if _wants_crypto_perp_native(explicit_ruleset, slot, instruments=instruments):
            return BackendId.CRYPTO_PERP_NATIVE
        if (mismatch := _backend_capability_mismatch(
            BackendId.NAUTILUS, slot=slot, ruleset=explicit_ruleset, instruments=instruments
        )) is None:
            return BackendId.NAUTILUS
        suffix = f" ({rules_label})" if rules_label else ""
        raise ValueError(f"No registered backtest backend supports explicit execution rules{suffix}: {mismatch}")
    resolved = BackendId.NAUTILUS if (_is_futures_slot(slot) and _is_domestic_futures_calendar(slot)) else BackendId.VECTORBT_NATIVE
    if (mismatch := _backend_capability_mismatch(resolved, slot=slot, ruleset=None, instruments=instruments)) is not None:
        raise ValueError(mismatch)
    return resolved


def _load_explicit_rules(
    cfg_bt: Mapping[str, Any],
) -> tuple[Path, bytes, str, execution_rules.ExecutionRuleSet] | None:
    raw_rules = cfg_bt.get("rules_path")
    if raw_rules is None or raw_rules == "":
        return None
    rules_file = _resolve_nautilus_rules_file(cfg_bt)
    raw_bytes = rules_file.read_bytes()
    return (
        rules_file,
        raw_bytes,
        hashlib.sha256(raw_bytes).hexdigest(),
        execution_rules.load_execution_rules_from_bytes(raw_bytes, suffix=rules_file.suffix, label=str(rules_file)),
    )


_SQL_MAIN_TABLES = "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"


def _main_tables(conn: Any) -> set[str]:
    return {r[0] for r in conn.execute(_SQL_MAIN_TABLES).fetchall()}


def _resolve_slot(
    slot_arg: Any,
    identity: Mapping[str, str],
    market_db: str | Path | None = None,
    data_bindings: dict[str, Any] | None = None,
    instruments: Sequence[str] = (),
    frequency: str | None = None,
) -> Any:
    if slot_arg is not None and not isinstance(slot_arg, (str, Path)):
        return slot_arg
    raw, slot_id = str(slot_arg or "").strip(), str(identity.get("slot_id") or "").strip()
    if not raw:
        raw = "jq_ashare_local" if slot_id == "jq_ashare_local" else next(
            (str(sorted(hits)[0]) for base in (runner.REPO_ROOT / "config" / "markets", runner.REPO_ROOT / "config" / "slots")
             if base.is_dir() and (hits := [
                 p for p in base.rglob("*")
                 if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".json")
                 and (p.stem == slot_id or (p.parent.name == "slots" and f"{p.parent.parent.name}_{p.stem}" == slot_id))
             ])), ""
        )
    if raw:
        if raw == "jq_ashare_local":
            from slots import JQAShareLocalSlot

            return JQAShareLocalSlot()
        from slots import build_slot_from_config, is_native_futures_provider
        from utils.slots import load_slot_config

        target = raw if Path(raw).expanduser().exists() else str(runner._resolve_slot_declaration_path(raw))
        cfg_path = Path(target).expanduser().resolve()
        try:
            slot_cfg = load_slot_config(cfg_path)
            if is_native_futures_provider(slot_cfg.bar_feed.provider):
                db_ref = identity.get("db_id") if market_db is None else market_db
                if not db_ref:
                    raise ValueError(f"Native slot provider {slot_cfg.bar_feed.provider!r} requires market_db")
                with open_market_db(db_ref, read_only=True, data_bindings=data_bindings) as (conn, _, _):
                    return build_slot_from_config(slot_cfg, connection=conn, base_dir=cfg_path.parent)
            return build_slot_from_config(slot_cfg, base_dir=cfg_path.parent)
        except (
            duckdb.Error,
            RuntimeError,
            KeyError,
            LookupError,
            TypeError,
            ValueError,
            MarketDbProfileError,
        ) as exc:
            raise ValueError(f"Failed to build slot from {cfg_path}: {exc}; pass --slot") from exc

    db_ref = identity.get("db_id") if market_db is None else market_db
    cids = sorted({str(c).strip() for c in instruments if isinstance(c, str) and str(c).strip()})
    if not db_ref or not cids:
        raise ValueError(f"--slot is required to resolve slot_id {slot_id!r}")

    try:
        with open_market_db(db_ref, read_only=True, data_bindings=data_bindings) as (conn, prof, _):
            cols = (
                {r[0] for r in conn.execute("DESCRIBE main.instrument_metadata").fetchall()}
                if "instrument_metadata" in _main_tables(conn)
                else set()
            )
            if "instrument_id" not in cols or "product_root" not in cols:
                raise ValueError(f"Missing instrument_metadata.product_root; pass --slot to resolve {slot_id!r}")
            ph = ", ".join(["?"] * len(cids))
            rows = conn.execute(
                f"SELECT instrument_id, product_root FROM main.instrument_metadata WHERE instrument_id IN ({ph})",
                cids,
            ).fetchall()
            by_cid = {
                str(i).strip(): str(r).strip()
                for i, r in rows
                if i is not None and r is not None and not pd.isna(r) and str(r).strip()
            }
            if missing := [cid for cid in cids if cid not in by_cid]:
                raise ValueError(f"Missing product_root in instrument_metadata for {missing}; pass --slot")
            roots = sorted(set(by_cid.values()))
            if len(roots) != 1:
                raise ValueError(f"Signal pack contains multiple product_root values {roots}; pass --slot")
            product_root = roots[0]
            view = prof.session_views[0] if prof.session_views else "ETH"
            target_slot_id = slot_id or prof.market_domain or "futures"
            from slots import build_native_futures_slot

            resolved = build_native_futures_slot(
                conn,
                prof,
                product_root=product_root,
                slot_id=target_slot_id,
                view=view,
            )
            if resolved is None:
                raise ValueError(f"Cannot auto-resolve slot for market_domain={prof.market_domain!r}; pass --slot")
    except (
        duckdb.Error,
        RuntimeError,
        KeyError,
        LookupError,
        TypeError,
        ValueError,
        MarketDbProfileError,
    ) as exc:
        msg = str(exc)
        if "--slot" not in msg:
            msg = f"Failed to construct slot for {slot_id or db_ref!r}: {msg}; pass --slot"
        raise ValueError(msg) from exc

    got_slot_id = getattr(resolved, "slot_id", None)
    if slot_id and got_slot_id != slot_id:
        raise ValueError(f"Resolved slot_id {got_slot_id!r} != expected {slot_id!r}; pass --slot")
    return resolved


def _resolve_v2_signal_pack(
    raw_bundle: str, *, output_dir: Path, slot_arg: Any, market_db: str | Path | None, data_bindings: dict[str, Any] | None,
    before_export: Any = None,
) -> tuple[Path, DeployArtifactManifest, dict[str, str], pd.DataFrame, str]:
    raw_path = Path(raw_bundle).expanduser()
    if not str(raw_bundle).strip() or ".." in raw_path.parts or raw_path.is_symlink() or not raw_path.is_dir():
        raise ValueError(f"Bundle must be an existing non-symlink directory: {raw_bundle}")
    bundle_manifest = raw_path / BUNDLE_MANIFEST_FILENAME
    outer_bundle = None
    if bundle_manifest.exists() or bundle_manifest.is_symlink():
        try:
            outer_bundle = verify_strategy_bundle(raw_path)
        except TypeError as exc:
            raise StrategyBundleError(f"Invalid StrategyBundle manifest {bundle_manifest}: {exc}") from exc
    if (raw_path / DEPLOY_MANIFEST_FILENAME).is_file():
        return _load_v2_pack(raw_path, expected_bundle=outer_bundle)
    if outer_bundle is not None:
        nested = raw_path / SIGNAL_EXPORT_TARGET_ID
        if (nested / DEPLOY_MANIFEST_FILENAME).is_file() and not nested.is_symlink():
            return _load_v2_pack(nested, expected_bundle=outer_bundle)
        if (loaded_sig := load_bundle_signal_positions(outer_bundle, raw_path)) is not None:
            sig_src_df, _ = loaded_sig
            mdbs = data_bindings.get("market_dbs") if isinstance(data_bindings, Mapping) else None
            db_ref = market_db if market_db is not None else (next(iter(mdbs)) if isinstance(mdbs, Mapping) and len(mdbs) == 1 else None)
            if db_ref is None:
                raise ValueError("--market-db is required to export a v2 signal pack from StrategyBundle")
            raw_insts = (
                sig_src_df["instrument_id"].dropna()
                if isinstance(sig_src_df, pd.DataFrame)
                else (r.get("instrument_id") for r in sig_src_df if isinstance(r, Mapping))
            )
            sig_insts = tuple(sorted({str(v).strip() for v in raw_insts if v is not None and str(v).strip()}))
            slot_obj = _resolve_slot(
                slot_arg,
                {"slot_id": outer_bundle.slot_id, "calendar_hash": outer_bundle.calendar_hash, "db_id": str(db_ref)},
                db_ref,
                data_bindings,
                sig_insts,
                outer_bundle.frequency,
            )
            if before_export is not None:
                before_export(slot_obj, sig_insts)
            export_dir = output_dir / "signal_export"
            SignalExportTarget().export(outer_bundle, export_dir, bundle_dir=raw_path, market_db=db_ref, slot=slot_obj, data_bindings=data_bindings)
            return _load_v2_pack(export_dir, expected_bundle=outer_bundle)
        raise ValueError("StrategyBundle has no exported v2 signal pack; re-export with `export-strategy --target signal_export --market-db <db_id> --slot <slot>`")
    raise ValueError(f"Missing {DEPLOY_MANIFEST_FILENAME} in bundle directory: {raw_path}")


def _resolve_cache_root(raw_exec_dir: str, output_root: Path, protected: Sequence[Path]) -> Path:
    raw = Path(raw_exec_dir).expanduser() if str(raw_exec_dir or "").strip() else (output_root / "backtest" / "cache")
    label = "--execution-dir" if str(raw_exec_dir or "").strip() else "cache_root"
    return _validate_output_path(raw, label=label, protected=protected, must_be_under=output_root)


class _SnapshotBarFeed:
    def __init__(self, bars_df: pd.DataFrame, *, view: str, bucket_strategy: str, provider_kind: str) -> None:
        self._bars, self.view, self.bucket_strategy, self.provider_kind = bars_df, view, bucket_strategy, provider_kind

    def read_execution_bars(
        self, instruments: Sequence[str], frequency: Any, *, start_utc: Any, end_utc: Any
    ) -> pd.DataFrame:
        del frequency, start_utc, end_utc
        inst_set = {str(i).strip() for i in instruments}
        return self._bars.loc[self._bars["instrument_id"].isin(inst_set)].copy()


class _SnapshotUniverse:
    def __init__(self, specs: Mapping[str, ContractSpecRecord], *, asset_class: str, currency: str) -> None:
        self._specs, self._asset_class, self._currency = specs, asset_class, currency

    def resolve_active_contract(self, instrument_id: str, as_of_utc: Any, session_date: str | None = None) -> str:
        del as_of_utc, session_date
        return str(instrument_id)

    def instrument_spec(self, contract_id: str) -> InstrumentSpec:
        rec = self._specs.get(contract_id)
        mult = float(rec.multiplier) if (rec is not None and rec.multiplier is not None) else 1.0
        exp = date.fromisoformat(rec.expiry_date) if (rec is not None and rec.expiry_date) else None
        qty_step = (
            float(rec.qty_step) if (rec is not None and rec.qty_step is not None)
            else (float(rec.lot_size) if (rec is not None and rec.lot_size is not None) else 1.0)
        )
        min_qty = float(rec.min_qty) if (rec is not None and rec.min_qty is not None) else None
        min_notional = float(rec.min_notional) if (rec is not None and rec.min_notional is not None) else 0.0
        default_kind = "dated_futures" if self._asset_class == "futures" else "spot"
        inst_kind = rec.instrument_kind if (rec is not None and rec.instrument_kind) else default_kind
        return InstrumentSpec(
            contract_id, self._asset_class, self._currency,
            qty_step=qty_step, contract_multiplier=mult, expiry_date=exp,
            min_qty=min_qty, min_notional=min_notional, instrument_kind=inst_kind,  # type: ignore[arg-type]
            venue=rec.venue if rec is not None else None,
            settlement_currency=rec.settlement_currency if rec is not None else None,
            pnl_model=(rec.pnl_model if (rec is not None and rec.pnl_model) else "linear"),  # type: ignore[arg-type]
            product_root=rec.product_root if rec is not None else None,
        )


def _load_snapshot_bars_and_validate_signals(
    snap: BacktestSnapshotResult,
    sig_df: pd.DataFrame,
    slot: Any,
    frequency: str,
    *,
    allow_missing_bars: bool = False,
) -> tuple[pd.DataFrame, list[str], dict[tuple[str, int, str], pd.Timestamp]]:
    """Load snapshot bars and verify every signal timestamp equals a bar start in its session."""
    cal, freq_obj = slot.calendar, Frequency.parse(frequency)
    view = str(snap.manifest.pit_metadata.get("view") or getattr(getattr(slot, "bar_feed", None), "view", "ETH"))
    bucket_strategy = snap.manifest.pit_metadata.get("bucket_strategy")
    if not isinstance(bucket_strategy, str):
        raise ValueError("Snapshot pit_metadata is missing bucket_strategy")
    sched = BarSchedule(cal, freq_obj, view=view, bucket_strategy=bucket_strategy)
    sessions = [s.strftime("%Y-%m-%d") for s in cal.sessions(snap.date_window["start"], snap.date_window["label_end"])]
    grid_meta = {
        int(pd.Timestamp(s_ts).tz_convert("UTC").value): s_str
        for s_str in sessions
        for grid in (sched.for_session(s_str),)
        for s_ts in grid["start_utc"]
    }
    frames = [
        df
        for info in snap.manifest.tables.values()
        if isinstance(info, Mapping) and isinstance(info.get("relpath"), str)
        for df in (pd.read_parquet(snap.snapshot_dir / info["relpath"]),)
        if {"instrument_id", "timestamp_utc", "close"}.issubset(df.columns)
    ]
    cols = ["instrument_id", "timestamp_utc", "open", "high", "low", "close", "volume"]
    bars_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    raw_ts = pd.to_datetime(bars_df["timestamp_utc"], utc=True)
    inst_series = bars_df["instrument_id"].astype(str).str.strip()
    bar_sids: list[str] = []
    exact_bars: dict[tuple[str, int, str], pd.Timestamp] = {}
    for inst, ts in zip(inst_series, raw_ts):
        ts_utc = pd.Timestamp(ts)
        start_ns = int(ts_utc.value)
        if (s_str := grid_meta.get(start_ns)) is None:
            raise ValueError(f"Snapshot bar {ts_utc} for {inst} is outside the declared calendar bar schedule")
        bar_sids.append(s_str)
        exact_bars[(inst, start_ns, s_str)] = ts_utc

    sig_ts_col = pd.to_datetime(sig_df["timestamp_utc"], utc=True)
    for idx, row in enumerate(sig_df.to_dict(orient="records")):
        inst = str(row["instrument_id"]).strip()
        s_str = str(row["session_id"]).strip()
        ts_val = pd.Timestamp(sig_ts_col.iloc[idx])
        if allow_missing_bars:
            ok = not pd.isna(ts_val) and grid_meta.get(int(ts_val.value)) == s_str
        else:
            ok = not pd.isna(ts_val) and (inst, int(ts_val.value), s_str) in exact_bars
        if not ok:
            raise ValueError(
                f"Signal timestamp {ts_val.isoformat() if pd.notna(ts_val) else row.get('timestamp_utc')!r} "
                f"for {inst} (session {s_str}) does not match any "
                f"{'declared calendar' if allow_missing_bars else 'snapshot'} bar start"
            )
    bars_df = bars_df.assign(instrument_id=inst_series, timestamp_utc=raw_ts)
    return bars_df, bar_sids, exact_bars


def _execute_vectorbt_native(
    *,
    exec_dir: Path,
    run_key: str,
    sig_manifest: DeployArtifactManifest,
    sig_df: pd.DataFrame,
    signal_sha: str,
    snap: BacktestSnapshotResult,
    slot: Any,
    contract_specs: Mapping[str, ContractSpecRecord],
    futures_config: FuturesExecutionConfig,
    initial_capital: float,
    fee_rate: float,
    slippage_rate: float,
    backend_config_sha256: str,
    bars_df: pd.DataFrame,
    bar_sids: Sequence[str],
    exact_bars: Mapping[tuple[str, int, str], pd.Timestamp],
    protected: Sequence[Path] = (),
) -> Path:
    """Execute v2 signal pack via ``execute_portfolio_simulation`` and write ``execution_record.v2``."""
    cal, freq_obj = slot.calendar, Frequency.parse(sig_manifest.frequency)
    view = str(snap.manifest.pit_metadata.get("view") or getattr(getattr(slot, "bar_feed", None), "view", "ETH"))
    bucket_strategy = snap.manifest.pit_metadata["bucket_strategy"]
    raw_ts = bars_df["timestamp_utc"]
    inst_series = bars_df["instrument_id"]

    is_daily = freq_obj.kind == "session"
    panel_idx_vals = [pd.Timestamp(s) for s in bar_sids] if is_daily else raw_ts
    bars_df = bars_df.assign(
        instrument_id=inst_series, concrete_instrument_id=inst_series,
        timestamp_utc=raw_ts, session_id=list(bar_sids), _panel_idx=panel_idx_vals,
    )
    session_open_utc = {s: ts for s, ts in zip(bar_sids, raw_ts)} if is_daily else None
    bar_groups = bars_df.groupby(["_panel_idx", "instrument_id"], sort=True, observed=True)
    has_bar = bar_groups.size().unstack(fill_value=0).gt(0)
    close_panel = bar_groups["close"].last().unstack().astype(float)
    open_panel = (
        bar_groups["open"].last().unstack().astype(float)
        if "open" in bars_df.columns
        else pd.DataFrame(np.nan, index=has_bar.index, columns=has_bar.columns, dtype=float)
    )
    target_df = pd.DataFrame(np.nan, index=has_bar.index, columns=has_bar.columns, dtype=float)
    bar_signals: dict[pd.Timestamp, dict[str, tuple[float, str | None, str | None]]] = {}
    sig_ts_col = pd.to_datetime(sig_df["timestamp_utc"], utc=True)
    for idx, row in enumerate(sig_df.to_dict(orient="records")):
        inst = str(row["instrument_id"]).strip()
        s_str = str(row["session_id"]).strip()
        ts_ns = int(pd.Timestamp(sig_ts_col.iloc[idx]).value)
        matched_ts = exact_bars[(inst, ts_ns, s_str)]
        panel_key = pd.Timestamp(s_str) if is_daily else matched_ts
        leg = str(row["leg_id"]) if row.get("leg_id") is not None and not pd.isna(row.get("leg_id")) else None
        sg = (
            str(row["spread_group_id"])
            if row.get("spread_group_id") is not None and not pd.isna(row.get("spread_group_id"))
            else None
        )
        bar_signals.setdefault(panel_key, {})[inst] = (float(row["target_weight"]), leg, sg)
    for bar_ts, sigs in bar_signals.items():
        observed = has_bar.loc[bar_ts]
        for col in observed.index[observed]:
            target_df.at[bar_ts, col] = sigs[col][0] if col in sigs else 0.0

    is_futures = _is_futures_slot(slot)
    execution_mode = "futures_contract" if is_futures else "nominal_weight"
    effective_cfg = replace(futures_config, execution_mode=execution_mode)
    prof = getattr(slot, "market_db_profile", None)
    kind, ccy = ("futures" if is_futures else "equity"), str(getattr(prof, "currency", None) or "CNY")
    slot_micro = getattr(slot, "microstructure", None)
    if slot_micro is None or not hasattr(slot_micro, "tradability_mask"):
        slot_micro = SimpleNamespace(
            tradability_mask=lambda grid, instrument_id=None: pd.Series(True, index=grid.index, dtype=bool)
        )
    snap_slot = SimpleNamespace(
        slot_id=getattr(slot, "slot_id", "vectorbt_native"),
        slot_config_hash=getattr(slot, "slot_config_hash", ""),
        adjustment_policy=getattr(slot, "adjustment_policy", "none"),
        calendar=cal,
        market_db_profile=prof,
        bar_feed=_SnapshotBarFeed(bars_df, view=view, bucket_strategy=bucket_strategy, provider_kind=kind),
        universe=_SnapshotUniverse(contract_specs, asset_class=kind, currency=ccy),
        microstructure=slot_micro,
    )
    year_freq = f"{int(round(calendar_annual_sessions(cal)))}D"
    pf, _ = execute_portfolio_simulation(
        execution_mode=execution_mode, futures_config=effective_cfg,
        target_weights=target_df if execution_mode == "futures_contract" else (target_df * float(initial_capital)),
        price_aligned=close_panel, open_aligned=open_panel, use_open=True, slot=snap_slot,
        frequency=sig_manifest.frequency, init_cash=initial_capital, buy_cost_rate=fee_rate,
        sell_cost_rate=fee_rate, slippage=slippage_rate, allow_short=True,
        vbt_freq="1D" if freq_obj.kind == "session" else sig_manifest.frequency, year_freq=year_freq,
        last_order_fees=None, portfolio_audit_enabled=False, sanitize_prices_fn=sanitize_execution_prices,
    )
    orders_df = pf.orders.records_readable.copy()
    missing_marks = ~np.isfinite(close_panel) | close_panel.le(0)
    if missing_marks.to_numpy().any():
        holdings = pf.lots_history if is_futures else pf.assets()
        unmarked = missing_marks & holdings.ne(0)
        if not orders_df.empty:
            # The importer also needs the session close for fills that leave a flat position.
            session_by_bar = dict(zip(panel_idx_vals, bar_sids))
            last_bars = bars_df.groupby(["session_id", "instrument_id"], observed=True)["_panel_idx"].max()
            for ts, col in zip(orders_df["Timestamp"], orders_df["Column"]):
                last_bar = last_bars.at[(session_by_bar[ts], col)]
                if missing_marks.at[last_bar, col]:
                    unmarked.at[last_bar, col] = True
        invalid = unmarked.to_numpy()
        if invalid.any():
            i, j = np.unravel_index(invalid.argmax(), invalid.shape)
            bar_ts, inst = unmarked.index[i], unmarked.columns[j]
            session = str(bar_ts.date()) if is_daily else None
            physical_ts = session_open_utc[session] if session_open_utc is not None else bar_ts
            label = f"{physical_ts.isoformat()} (session {session})" if is_daily else physical_ts.isoformat()
            raise ExecutionRecordError(f"Missing close for {inst} at bar {label}")
    if not orders_df.empty:
        col_names = orders_df["Column"].astype(str)
        sig_pairs = [
            bar_signals.get(pd.Timestamp(t), {}).get(c, (0.0, None, None))
            for t, c in zip(orders_df["Timestamp"], col_names)
        ]
        orders_df = orders_df.assign(
            **{"Leg Id": [p[1] for p in sig_pairs], "Spread Group Id": [p[2] for p in sig_pairs]}
        )
    vbt_runner = SimpleNamespace(
        slot=snap_slot, frequency=sig_manifest.frequency, init_cash=initial_capital, slippage=slippage_rate,
        buy_cost_rate=fee_rate, sell_cost_rate=fee_rate, allow_short=True, execution_mode=execution_mode,
        futures_config=effective_cfg, effective_entry_price_field="open", return_series_trial_id="vbt",
    )
    prov = {
        "bundle_hash": sig_manifest.bundle_hash, "signal_file_sha256": signal_sha,
        "snapshot_manifest_sha256": snap.manifest_sha256, "backend_config_sha256": backend_config_sha256,
    }
    rec_out = exec_dir / RECORD_DIRNAME
    if rec_out.exists() or rec_out.is_symlink():
        safe_cleanup_owned_dir(
            rec_out,
            controlled_root=exec_dir,
            protected=protected,
            allowed_filenames=_OWNED_RECORD_FILENAMES,
            label="record_dir",
        )
    written, _ = write_execution_record_artifact(
        vbt_runner, pf, orders_frame=orders_df, provenance_overrides=prov,
        output_record_dir=rec_out, fill_timestamp_lookup=session_open_utc,
    )
    if written is None:
        raise ExecutionRecordError("vectorbt_native failed to write execution_record.v2")
    rec_meta_raw = json.loads((Path(written) / RECORD_METADATA_FILENAME).read_text(encoding="utf-8"))
    run_meta_payload: dict[str, Any] = {
        "backend_id": BackendId.VECTORBT_NATIVE.value,
        "run_key": run_key,
        "record_dir": RECORD_DIRNAME,
        "calendar_id": cal.calendar_id,
    }
    if rec_meta_raw.get("periods_per_year") is not None:
        run_meta_payload["periods_per_year"] = rec_meta_raw["periods_per_year"]
    if isinstance(pf_diag := getattr(pf, "diagnostics", None), Mapping):
        diag_path = exec_dir / _NAUTILUS_DIAGNOSTICS_FILENAME
        if diag_path.is_symlink():
            raise ExecutionRecordError(f"Refusing to write symlinked diagnostics path: {diag_path}")
        _write_json_anchored(
            diag_path,
            {k: int(pf_diag.get(k, 0)) for k in ("min_notional_rejected_events", "lot_floored_to_zero_events", "margin_clipped_events", "liquidation_count", "blocked_order_count")},
            protected=protected, label="diagnostics.json", must_be_under=exec_dir,
        )
    _write_json_anchored(exec_dir / RUN_META_FILENAME, run_meta_payload, protected=protected, label=RUN_META_FILENAME, must_be_under=exec_dir)
    return Path(written)


def _opt_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return None
    return val


def _read_nautilus_diagnostics(record_dir: Path) -> tuple[str | None, dict[str, int | None]]:
    defaults: dict[str, int | None] = {
        "rejected_orders_count": None,
        **{k: None for k in _NAUTILUS_DIAG_COUNT_KEYS},
    }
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
    ok: bool, failed_check_id: str | None, gate_passed: bool | None,
    protected: Sequence[Path] = (),
) -> None:
    if record_manifest.is_symlink() or sha256_file(record_manifest) != record_sha256:
        raise ExecutionRecordError("record.json changed during backtest import")
    exec_parent = record_manifest.parent.parent
    _write_json_anchored(
        exec_parent / IMPORT_VERDICT_FILENAME,
        {
            "record_sha256": record_sha256,
            "run_key": run_key,
            "ok": ok,
            "failed_check_id": failed_check_id,
            "gate_passed": gate_passed,
        },
        protected=protected,
        label=IMPORT_VERDICT_FILENAME,
        must_be_under=exec_parent,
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
                "no valid reconciliation samples"
                if actual is None
                else f"incomplete L2 reconciliation evidence ({missing_ref_rows} row(s) missing reference price)"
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


def _validate_nautilus_config(
    cfg_bt: Mapping[str, Any], futures_cfg: FuturesExecutionConfig, *, is_native: bool = False
) -> None:
    if "lot_rounding" in cfg_bt:
        raise ValueError(
            "Top-level backtest.lot_rounding is not supported for nautilus backend; "
            "use futures_execution.lot_rounding"
        )
    top_k_cfg = cfg_bt.get("top_k_strategy") if isinstance(cfg_bt.get("top_k_strategy"), Mapping) else {}
    fut_sources = (
        cfg_bt.get("futures_execution") if isinstance(cfg_bt.get("futures_execution"), Mapping) else {},
        top_k_cfg,
        top_k_cfg.get("futures_execution") if isinstance(top_k_cfg.get("futures_execution"), Mapping) else {},
    )
    if any(src.get("execution_mode") is not None for src in fut_sources) and futures_cfg.execution_mode != "futures_contract":
        raise ValueError(
            f"nautilus backend only supports futures_execution.execution_mode='futures_contract', "
            f"got {futures_cfg.execution_mode!r}"
        )
    if is_native:
        if futures_cfg.leverage != 1.0:
            raise ValueError(f"nautilus native strategy does not support futures_execution.leverage={futures_cfg.leverage!r}")
        if futures_cfg.target_weight_basis != "notional":
            raise ValueError(
                f"nautilus native strategy does not support futures_execution.target_weight_basis={futures_cfg.target_weight_basis!r}"
            )
        if futures_cfg.insufficient_margin_policy != "clip":
            raise ValueError(
                f"nautilus native strategy does not support futures_execution.insufficient_margin_policy={futures_cfg.insufficient_margin_policy!r}"
            )
        if futures_cfg.liquidation_policy != "liquidate":
            raise ValueError(
                f"nautilus native strategy does not support futures_execution.liquidation_policy={futures_cfg.liquidation_policy!r}"
            )
        for field_name, default_val in (
            ("missing_execution_bar_policy", "raise"),
            ("roll_close_fallback_policy", "raise"),
        ):
            val = getattr(futures_cfg, field_name)
            if val != default_val:
                raise ValueError(
                    f"nautilus native strategy does not support futures_execution.{field_name}={val!r} "
                    f"(expected default {default_val!r})"
                )
    if futures_cfg.lot_rounding != "floor":
        raise ValueError(
            f"nautilus backend only supports futures_execution.lot_rounding='floor', got {futures_cfg.lot_rounding!r}"
        )
    if futures_cfg.roll_sizing != "same_lots":
        raise ValueError(
            f"nautilus backend only supports futures_execution.roll_sizing='same_lots', got {futures_cfg.roll_sizing!r}"
        )


def _resolve_nautilus_rules_file(cfg_bt: Mapping[str, Any]) -> Path:
    raw_rules = cfg_bt.get("rules_path")
    if raw_rules is not None and not isinstance(raw_rules, (str, os.PathLike)):
        raise ValueError(f"Invalid backtest.rules_path: {raw_rules!r}")
    rules_file = Path(raw_rules).expanduser() if raw_rules else execution_rules.DEFAULT_RULES_PATH
    if rules_file.is_symlink() or not rules_file.is_file():
        raise ValueError(f"rules_file must be an existing non-symlink file: {rules_file}")
    return rules_file


def _find_staged_rules_file(exec_dir: Path) -> Path | None:
    rules_dir = exec_dir / "job" / "rules"
    if rules_dir.is_symlink():
        return rules_dir
    if not rules_dir.is_dir():
        return None
    for name in ("source_rules.json", "source_rules.yaml", "source_rules.yml"):
        candidate = rules_dir / name
        if candidate.exists() or candidate.is_symlink():
            return candidate
    return None


def _has_explicit_margin_rate(cfg_bt: Mapping[str, Any]) -> bool:
    top_fut = cfg_bt.get("futures_execution")
    top_k = cfg_bt.get("top_k_strategy")
    sub_fut = top_k.get("futures_execution") if isinstance(top_k, Mapping) else None
    return any(
        isinstance(src, Mapping) and src.get("margin_rate") is not None
        for src in (top_fut, top_k, sub_fut)
    )


def _validate_nautilus_margin_config(
    futures_cfg: FuturesExecutionConfig,
    ruleset: execution_rules.ExecutionRuleSet,
    contracts: Sequence[str],
    *,
    slot: Any,
    explicit_margin_rate: bool = False,
    contract_specs: Mapping[str, ContractSpecRecord] | None = None,
) -> None:
    resolved_by_cid = {
        cid: ruleset.resolve(
            cid,
            slot=slot,
            product_root=contract_specs[cid].product_root if (contract_specs and cid in contract_specs) else None,
            instrument_kind=contract_specs[cid].instrument_kind if (contract_specs and cid in contract_specs) else None,
        )
        for cid in contracts
    }
    if explicit_margin_rate or futures_cfg.margin_rate != 1.0:
        for cid, rule in sorted(resolved_by_cid.items()):
            if not math.isclose(futures_cfg.margin_rate, rule.margin_rate, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"nautilus backend futures_execution.margin_rate ({futures_cfg.margin_rate}) "
                    f"must match rules table margin_rate ({rule.margin_rate}) for {cid!r}"
                )
    for key, cfg_val in sorted(futures_cfg.margin_rates.items()):
        if key not in resolved_by_cid:
            raise ValueError(
                f"nautilus backend futures_execution.margin_rates[{key!r}] is not a traded contract ID; "
                "请改用本次运行交易的具体合约 ID"
            )
        rule = resolved_by_cid[key]
        if not math.isclose(cfg_val, rule.margin_rate, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"nautilus backend futures_execution.margin_rates[{key!r}] ({cfg_val}) "
                f"must match rules table margin_rate ({rule.margin_rate}) for {rule.contract_id!r}"
            )
    if futures_cfg.maintenance_margin_rate is not None:
        for cid, rule in sorted(resolved_by_cid.items()):
            eff_mm = rule.margin_rate if rule.maintenance_margin_rate is None else rule.maintenance_margin_rate
            if not math.isclose(futures_cfg.maintenance_margin_rate, eff_mm, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"nautilus backend futures_execution.maintenance_margin_rate ({futures_cfg.maintenance_margin_rate}) "
                    f"must match rules table maintenance_margin_rate ({eff_mm}) for {cid!r}"
                )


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
    safe_json_out = ""
    raw_root: Path | None = None
    output_root: Path | None = None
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
        sens_tokens = _collect_sensitive_strategy_tokens(sensitive_strategy_items)
        safe_msg = _redact_sensitive_text(msg, sens_tokens)
        is_ext = resolved_strategy is not None and bool(getattr(resolved_strategy, "is_external", False))
        if is_ext:
            kw["stdout_tail"] = ""
            kw["stderr_tail"] = ""
        else:
            if "stderr_tail" in kw and isinstance(kw["stderr_tail"], str):
                kw["stderr_tail"] = _redact_sensitive_text(kw["stderr_tail"], sens_tokens)
            if "stdout_tail" in kw and isinstance(kw["stdout_tail"], str):
                kw["stdout_tail"] = _redact_sensitive_text(kw["stdout_tail"], sens_tokens)
        return _finish_fail(
            action="backtest", output_dir=output_dir, run_id=args.run_id, cmd=cmd, started_at=started_at,
            artifacts=artifacts if allow_write else [], json_out=safe_json_out if outputs_authorized else "", reason=reason, exit_code=code,
            message=safe_msg, backend=kw.pop("backend", None) or backend_label, write_summary=allow_write,
            protected=protected, output_root=output_root, **kw,
        )

    cfg_bt: dict[str, Any] = {}
    cfg_allowed_strategy_roots: Any = None
    try:
        raw_root = _raw_output_root(args.output_root)
        output_dir = runner._output_dir("backtest", raw_root, args.run_id)
        data_bindings = binding_contract(include_market_dbs=True)
        _, binding_files = load_env_data_bindings()
        cfg_bt = _load_backtest_config(args.config)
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
        base_protected = _protected_output_paths(
            data_bindings,
            extra_readonly=(*binding_files, *_collect_market_db_readonly_paths(eff_market_db, data_bindings)),
        )
        cand_strat_src = _strategy_source_candidate(
            strategy_ref_arg,
            allowed_strategy_roots=cfg_allowed_strategy_roots,
            backend_hint=str(args.backend or cfg_bt.get("backend") or "") or None,
        )
        if cand_strat_src is not None:
            _add_sensitive_paths(cand_strat_src)
        run_inputs = collect_protected_readonly_paths(
            extra_readonly=(
                args.bundle or None,
                args.config or None,
                cfg_rules_input,
                cand_strat_src,
                strategy_params_arg,
                *_collect_slot_readonly_paths(eff_slot),
            ),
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
        outputs_authorized = False
        candidate_json_out = ""
        try:
            validated_root = _validate_output_path(raw_root, label="--output-root", protected=base_protected)
            for inp in run_inputs:
                if validated_root.is_relative_to(inp):
                    raise ValueError(f"--output-root overlaps protected read-only path ({inp}): {validated_root}")
            if args.run_id and (any(c in args.run_id for c in ("\x00", "/", "\\")) or ".." in args.run_id or args.run_id == "."):
                raise ValueError(f"--run-id must not contain path separators or '..': {args.run_id!r}")
            validated_dir = output_dir if output_root is not None else runner._output_dir("backtest", validated_root, args.run_id)
            _validate_output_path(validated_dir, label="output_dir", protected=protected, must_be_under=validated_root)
            for summary_path in runner._result_output_paths(validated_dir, ""):
                _validate_output_path(summary_path, label="summary_path", protected=protected, must_be_under=validated_root, expect_dir=False)
            if args.json_out:
                candidate_json_out = str(_validate_output_path(args.json_out, label="--json-out", protected=protected, expect_dir=False))
                json_out_path = Path(candidate_json_out)
                if json_out_path == validated_root or json_out_path == validated_dir or validated_dir.is_relative_to(json_out_path):
                    raise ValueError(f"--json-out conflicts with output directory: {json_out_path}")
        except ValueError:
            safe_json_out = ""
            outputs_authorized = False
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
                return fail(
                    FailureReason.BACKEND_FAILED.value,
                    runner.EXIT_PRECONDITION,
                    f"Unknown backtest backend: {backend_label!r}",
                )

        timeout_sec = _parse_timeout_sec(args.timeout_sec, cfg_bt)
        execution_price_field = _parse_execution_price_field(cfg_bt)
        futures_cfg = parse_futures_execution_config(cfg_bt)
        explicit_margin_rate = _has_explicit_margin_rate(cfg_bt)
        try:
            initial_capital = _parse_backtest_number(
                "initial_capital",
                args.initial_capital if args.initial_capital is not None else cfg_bt.get("initial_capital", _DEFAULT_CAPITAL),
                positive=True,
            )
            book = _parse_backtest_number(
                "book", args.book if args.book is not None else cfg_bt.get("book", initial_capital), positive=True,
            )
            weight_tol = _parse_backtest_number(
                "weight_tolerance",
                args.weight_tolerance if args.weight_tolerance is not None else cfg_bt.get("weight_tolerance", _DEFAULT_WEIGHT_TOL),
            )
            fee_rate = _parse_backtest_number("fee_rate", cfg_bt.get("fee_rate", 0.0))
            slippage_rate = _parse_backtest_number("slippage_rate", cfg_bt.get("slippage_rate", 0.0))
            if slippage_rate >= 1.0:
                raise ValueError(f"backtest.slippage_rate must be < 1.0, got {slippage_rate!r}")
            raw_l2_ref = cfg_bt.get("l2_reference_price", "bbo_directional")
            if not isinstance(raw_l2_ref, str) or raw_l2_ref.strip() not in ("bbo_directional", "mid"):
                raise ValueError(
                    f"Unsupported backtest.l2_reference_price: {raw_l2_ref!r} (expected 'bbo_directional' or 'mid')"
                )
            l2_reference_price = raw_l2_ref.strip()
            slippage_overrides = canonical_slippage_overrides(cfg_bt.get("slippage_overrides"), err_cls=ValueError)
            raw_gate_cfg = cfg_bt.get("gate", {})
            if not isinstance(raw_gate_cfg, Mapping):
                raise ValueError("backtest.gate must be a mapping")
            gate_cfg = {
                key: _parse_backtest_number(f"gate.{key}", raw_gate_cfg[key], allow_negative=key == "min_sharpe")
                for key in ("min_sharpe", "max_drawdown", "max_abs_weight_deviation")
                if key in raw_gate_cfg
            }
        except ValueError as exc:
            return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, str(exc), write_summary=False)

        def _validate_backend_preconditions(resolved_bid: BackendId) -> tuple[Any, runner.HarnessResult | None]:
            if (
                resolved_bid == BackendId.VECTORBT_NATIVE
                and futures_cfg.maintenance_margin_rate is not None
                and futures_cfg.liquidation_policy == "liquidate"
            ):
                raise ValueError(
                    "vectorbt_native open execution does not support close-triggered liquidation "
                    "(maintenance_margin_rate with liquidation_policy='liquidate'); "
                    "use liquidation_policy='record' or 'raise'"
                )
            if resolved_bid == BackendId.NAUTILUS:
                if fee_rate != 0.0:
                    return None, fail(
                        FailureReason.BACKEND_FAILED.value,
                        runner.EXIT_PRECONDITION,
                        "nautilus backend reads fees from the shared rules table configured via rules_path; "
                        "set fee_rate=0",
                    )
                _validate_nautilus_config(cfg_bt, futures_cfg, is_native=strategy_ref_arg is not None)
            if slippage_overrides is not None and resolved_bid != BackendId.CRYPTO_PERP_NATIVE:
                return None, fail(
                    FailureReason.BACKEND_FAILED.value,
                    runner.EXIT_PRECONDITION,
                    "backtest.slippage_overrides is only supported for --backend crypto_perp_native",
                )
            if strategy_ref_arg is not None or strategy_params_arg is not None:
                if resolved_bid not in (BackendId.NAUTILUS, BackendId.CRYPTO_PERP_NATIVE):
                    return None, fail(
                        FailureReason.BACKEND_FAILED.value,
                        runner.EXIT_PRECONDITION,
                        "--strategy-ref and --strategy-params are only supported for --backend nautilus or --backend crypto_perp_native",
                    )
                if strategy_ref_arg is None:
                    return None, fail(
                        FailureReason.BACKEND_FAILED.value,
                        runner.EXIT_PRECONDITION,
                        "--strategy-params requires --strategy-ref",
                    )
                if resolved_bid == BackendId.CRYPTO_PERP_NATIVE and "max_abs_weight_deviation" in gate_cfg:
                    return None, fail(
                        FailureReason.BACKEND_FAILED.value,
                        runner.EXIT_PRECONDITION,
                        "backtest.gate.max_abs_weight_deviation is not supported for --backend crypto_perp_native with --strategy-ref (I5 target-weight reconciliation is not_applicable)",
                    )
                resolved = (
                    resolve_crypto_perp_strategy(
                        strategy_ref_arg,
                        strategy_params_arg,
                        allowed_strategy_roots=cfg_allowed_strategy_roots,
                    )
                    if resolved_bid == BackendId.CRYPTO_PERP_NATIVE
                    else resolve_nautilus_strategy(
                        strategy_ref_arg,
                        strategy_params_arg,
                        allowed_strategy_roots=cfg_allowed_strategy_roots,
                    )
                )
                if resolved.is_external:
                    _add_sensitive_paths(resolved.source_path)
                if resolved.params_path is not None:
                    _add_sensitive_paths(resolved.params_path)
                if "--strategy-ref" in cmd:
                    idx = cmd.index("--strategy-ref")
                    if idx + 1 < len(cmd):
                        cmd[idx + 1] = resolved.strategy_ref
                return resolved, None
            return None, None

        if backend_id is not None:
            resolved_strategy, pre_err = _validate_backend_preconditions(backend_id)
            if pre_err is not None:
                return pre_err

        explicit_rules_file, explicit_rules_bytes, explicit_rules_sha, explicit_ruleset = (
            (_load_explicit_rules(cfg_bt) or (None, None, None, None))
            if backend_id != BackendId.VNPY
            else (None, None, None, None)
        )
        resolved_pre_inputs: list[str | Path | None] = [
            explicit_rules_file,
            resolved_strategy.source_path if resolved_strategy is not None else None,
            resolved_strategy.params_path if resolved_strategy is not None else None,
        ]
        if any(p is not None for p in resolved_pre_inputs):
            _validate_all_outputs(extra_inputs=resolved_pre_inputs)
        route_verified = False

        def _resolve_default_backend(
            slot_obj: Any, instruments: Sequence[str] | None = None
        ) -> tuple[Any, runner.HarnessResult | None]:
            nonlocal backend_id, backend_label, resolved_strategy, route_verified
            was_unset = backend_id is None
            backend_id = _resolve_backend_route(
                backend_id, slot=slot_obj, explicit_ruleset=explicit_ruleset,
                rules_label=str(explicit_rules_file) if explicit_rules_file is not None else None,
                instruments=instruments,
            )
            backend_label, route_verified = backend_id.value, True
            if was_unset:
                resolved_strategy, pre_err = _validate_backend_preconditions(backend_id)
                if pre_err is None and resolved_strategy is not None:
                    _validate_all_outputs(extra_inputs=(resolved_strategy.source_path, resolved_strategy.params_path))
                return resolved_strategy, pre_err
            return resolved_strategy, None

        def _before_bundle_export(slot_obj: Any, sig_insts: Sequence[str] = ()) -> None:
            _, pre_err = _resolve_default_backend(slot_obj, instruments=sig_insts)
            if pre_err is not None:
                raise _PreconditionAbort(pre_err)

        env_root, market_db = (args.env_root if args.env_root is not None else cfg_bt.get("env_root")), (args.market_db if args.market_db is not None else cfg_bt.get("market_db"))
        slot_arg, start_date, end_date = (args.slot or cfg_bt.get("slot") or ""), (args.start_date if args.start_date is not None else cfg_bt.get("start_date")), (args.end_date if args.end_date is not None else cfg_bt.get("end_date"))

        cache_root = _resolve_cache_root(args.execution_dir, output_root, protected)
        try:
            pack_dir, sig_manifest, identity, sig_df, signal_sha = _resolve_v2_signal_pack(
                args.bundle, output_dir=output_dir, slot_arg=slot_arg, market_db=market_db,
                data_bindings=data_bindings, before_export=_before_bundle_export,
            )
        except _PreconditionAbort as abort:
            return abort.result
        sig_instruments = tuple(
            sorted({str(v).strip() for v in sig_df["instrument_id"].tolist() if pd.notna(v) and str(v).strip()})
        )
        resolved_slot = _resolve_slot(
            slot_arg, identity, market_db, data_bindings, sig_instruments, sig_manifest.frequency
        )
        if not route_verified:
            resolved_strategy, pre_err = _resolve_default_backend(resolved_slot, instruments=sig_instruments)
            if pre_err is not None:
                return pre_err
        resolved_hash = resolve_slot_calendar_hash(resolved_slot)
        if resolved_hash != identity["calendar_hash"]:
            raise ValueError(f"Resolved calendar_hash {resolved_hash} != market_identity.calendar_hash {identity['calendar_hash']}; pass --slot")
        db_ref = identity["db_id"] if market_db is None else market_db
        _validate_all_outputs(
            extra_db_inputs=_collect_market_db_readonly_paths(db_ref, data_bindings),
            extra_inputs=() if pack_dir.resolve().is_relative_to(output_dir.resolve()) else (pack_dir,),
        )
        cache_root = _resolve_cache_root(args.execution_dir, output_root, protected)
        nautilus_rules_file, nautilus_rules_bytes, nautilus_rules_sha, nautilus_ruleset = (
            (explicit_rules_file, explicit_rules_bytes, explicit_rules_sha, explicit_ruleset)
            if backend_id == BackendId.NAUTILUS
            else (None, None, None, None)
        )
        parsed_venue_capitals = (
            _parse_venue_capitals(cfg_bt)
            if backend_id in (BackendId.NAUTILUS, BackendId.CRYPTO_PERP_NATIVE)
            else None
        )
        has_margin_override = (
            explicit_margin_rate
            or futures_cfg.margin_rate != 1.0
            or bool(futures_cfg.margin_rates)
            or futures_cfg.maintenance_margin_rate is not None
        )
        if backend_id == BackendId.NAUTILUS:
            if Frequency.parse(sig_manifest.frequency).kind == "week":
                return fail(
                    FailureReason.BACKEND_FAILED.value,
                    runner.EXIT_PRECONDITION,
                    f"nautilus backend does not support weekly frequency {sig_manifest.frequency!r}",
                )
            if parsed_venue_capitals is not None and not math.isclose(
                sum(parsed_venue_capitals.values()), initial_capital, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError(
                    f"Sum of venue_capitals ({sum(parsed_venue_capitals.values())}) != initial_capital ({initial_capital})"
                )
            preflight_specs = (
                load_contract_specs(sig_instruments, market_db=db_ref, data_bindings=data_bindings, slot=resolved_slot)
                if sig_instruments else {}
            )
            _validate_nautilus_specs(sig_instruments, preflight_specs, resolved_slot)
            if parsed_venue_capitals is not None and sig_instruments:
                preflight_venues = sorted({
                    v for cid in sig_instruments
                    if (v := _resolve_contract_venue(cid, preflight_specs.get(cid), resolved_slot))
                })
                if preflight_venues and set(parsed_venue_capitals) != set(preflight_venues):
                    raise ValueError(
                        f"venue_capitals keys ({sorted(parsed_venue_capitals)}) must match job venues ({preflight_venues})"
                    )
            if has_margin_override:
                if nautilus_ruleset is None:
                    nautilus_rules_file = _resolve_nautilus_rules_file(cfg_bt)
                    nautilus_rules_bytes = nautilus_rules_file.read_bytes()
                    nautilus_rules_sha = hashlib.sha256(nautilus_rules_bytes).hexdigest()
                    nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(
                        nautilus_rules_bytes, suffix=nautilus_rules_file.suffix, label=str(nautilus_rules_file)
                    )
                _validate_nautilus_margin_config(
                    futures_cfg,
                    nautilus_ruleset,
                    sig_instruments,
                    slot=resolved_slot,
                    explicit_margin_rate=explicit_margin_rate,
                    contract_specs=preflight_specs,
                )
        if args.dry_run:
            return _complete_result_anchored(runner._success_result(
                action="backtest", mode="dry-run", output_dir=output_dir, run_id=args.run_id, command=cmd, started_at=started_at,
                artifacts=artifacts, backend=backend_id.value, backend_version=None,
                metrics={"bundle": str(pack_dir), "bundle_hash": sig_manifest.bundle_hash, "backend": backend_id.value, "initial_capital": initial_capital},
            ), protected=protected, output_root=output_root, json_out=safe_json_out)

        adapter, env_chk = None, None
        if backend_id not in (BackendId.VECTORBT_NATIVE, BackendId.CRYPTO_PERP_NATIVE):
            adapter = get_backend(backend_id)
            env_chk = check_env(adapter, env_root=env_root)
            if env_chk.status != "ok":
                return fail(env_chk.status, runner.EXIT_PRECONDITION, env_chk.detail or env_chk.status, backend=backend_id.value,
                            metrics={"repair_command": env_chk.repair_command, "env_dir": str(env_chk.env_dir), "lockfile_sha256": env_chk.lockfile_sha256, "recorded_sha256": env_chk.recorded_sha256})

        aux_req = cfg_bt.get("aux_tables")
        if backend_id == BackendId.CRYPTO_PERP_NATIVE:
            if resolved_strategy is not None and explicit_ruleset is not None and explicit_ruleset.fill_model.kind != "l2_orderbook":
                return fail(
                    FailureReason.BACKEND_FAILED.value,
                    runner.EXIT_PRECONDITION,
                    f"crypto_perp_native --strategy-ref requires fill_model='l2_orderbook' (orderbook_l2), got {explicit_ruleset.fill_model.kind!r}",
                )
            if aux_req is None or resolved_strategy is not None:
                with open_market_db(db_ref, read_only=True, data_bindings=data_bindings) as (aux_conn, _, _):
                    avail_t = _main_tables(aux_conn)
                cp_roles = (*_CRYPTO_AUX_ROLES, SNAPSHOT_ROLE_PIT_EVENTS) if resolved_strategy is not None else _CRYPTO_AUX_ROLES
                if aux_req is None:
                    aux_req = {r: r for r in cp_roles if r in avail_t} or None
                elif isinstance(aux_req, Mapping):
                    merged_aux = dict(aux_req)
                    present = {str(k).strip() for k in merged_aux if isinstance(k, str)}
                    for r in cp_roles:
                        if r not in present and r in avail_t:
                            merged_aux[r] = r
                    aux_req = merged_aux
                elif isinstance(aux_req, Sequence) and not isinstance(aux_req, (str, bytes)):
                    merged_list = list(aux_req)
                    present = {str(k).strip() for k in merged_list if isinstance(k, str)}
                    for r in cp_roles:
                        if r not in present and r in avail_t:
                            merged_list.append(r)
                    aux_req = merged_list
        elif backend_id == BackendId.NAUTILUS and nautilus_ruleset is not None and nautilus_ruleset.fill_model.kind == "l2_orderbook":
            if aux_req is None:
                aux_req = {"orderbook_l2": "orderbook_l2"}
            elif isinstance(aux_req, Mapping):
                if not any(isinstance(k, str) and k.strip() == "orderbook_l2" for k in aux_req):
                    aux_req = {**aux_req, "orderbook_l2": "orderbook_l2"}
            elif isinstance(aux_req, Sequence) and not isinstance(aux_req, (str, bytes)):
                if not any(isinstance(k, str) and k.strip() == "orderbook_l2" for k in aux_req):
                    aux_req = [*aux_req, "orderbook_l2"]
        snap = export_backtest_snapshot(pack_dir, output_dir, slot=resolved_slot, market_db=market_db, data_bindings=data_bindings, start_date=start_date, end_date=end_date, aux_tables=aux_req, protected=protected)
        all_spec_cids = sorted(set(sig_instruments) | set(snap.instruments))
        contract_specs = (
            load_contract_specs(all_spec_cids, market_db=db_ref, data_bindings=data_bindings, slot=resolved_slot)
            if all_spec_cids else {}
        )
        if backend_id == BackendId.NAUTILUS:
            _validate_nautilus_specs(all_spec_cids, contract_specs, resolved_slot)
        if nautilus_ruleset is not None and has_margin_override:
            _validate_nautilus_margin_config(
                futures_cfg,
                nautilus_ruleset,
                all_spec_cids,
                slot=resolved_slot,
                explicit_margin_rate=explicit_margin_rate,
                contract_specs=contract_specs,
            )
        snap_bars_df, snap_bar_sids, snap_exact_bars = _load_snapshot_bars_and_validate_signals(
            snap, sig_df, resolved_slot, sig_manifest.frequency,
            allow_missing_bars=(backend_id == BackendId.CRYPTO_PERP_NATIVE or (backend_id == BackendId.NAUTILUS and resolved_strategy is None)),
        )
        canonical_specs = {
            cid: {
                "multiplier": spec.multiplier,
                "expiry_date": spec.expiry_date,
                "lot_size": spec.lot_size,
                "qty_step": spec.qty_step,
                "min_qty": spec.min_qty,
                "min_notional": spec.min_notional,
                **{
                    k: v
                    for k, v in (
                        ("instrument_kind", spec.instrument_kind),
                        ("pnl_model", spec.pnl_model),
                        ("venue", spec.venue),
                        ("settlement_currency", spec.settlement_currency),
                        ("product_root", spec.product_root),
                    )
                    if v is not None
                },
            }
            for cid, spec in sorted(contract_specs.items())
        }
        slot_micro = getattr(resolved_slot, "microstructure", None)
        slot_rules = {
            "slot_id": str(getattr(resolved_slot, "slot_id", "")),
            "slot_config_hash": str(getattr(resolved_slot, "slot_config_hash", "")),
            "exclude_delivery_month": getattr(slot_micro, "exclude_delivery_month", None),
        }
        run_spec = {
            "backend": backend_id.value,
            "initial_capital": initial_capital,
            "book": book,
            "fee_rate": fee_rate,
            "slippage_rate": slippage_rate,
            "weight_tolerance": weight_tol,
            "execution_price_field": execution_price_field,
            "futures_execution": asdict(futures_cfg),
            "contract_specs_sha256": _sha256_canonical_json(canonical_specs),
            "slot_rules": slot_rules,
        }
        stdout_tail, stderr_tail, launched_ver = "", "", None
        cp_cfg: CryptoPerpConfig | None = None
        if backend_id == BackendId.VECTORBT_NATIVE:
            config_sha = _sha256_canonical_json(run_spec)
            run_key = compute_run_key(bundle_hash=sig_manifest.bundle_hash, snapshot_manifest_sha256=snap.manifest_sha256,
                                      run_spec=run_spec, lockfile_sha256=hashlib.sha256(b"vectorbt_native").hexdigest(), runner_source_sha256=sha256_file(Path(__file__)))
            exec_dir = _validate_output_path(
                cache_root / backend_id.value / run_key,
                label="backend_execution_dir",
                protected=protected,
                must_be_under=cache_root,
            )
            with reserve_output_directory(exec_dir, overwrite=True):
                if (exec_dir / RECORD_DIRNAME).is_symlink() or (exec_dir / RUN_META_FILENAME).is_symlink():
                    raise ExecutionRecordError(f"Refusing to touch symlinked execution path under {exec_dir}")
                cached = _try_reuse(
                    exec_dir, backend_id=backend_id, run_key=run_key, bundle_hash=sig_manifest.bundle_hash,
                    snapshot_manifest_sha256=snap.manifest_sha256, backend_config_sha256=config_sha,
                )
                if cached is not None and _is_futures_slot(resolved_slot):
                    diag_p = exec_dir / _NAUTILUS_DIAGNOSTICS_FILENAME
                    if diag_p.is_symlink() or not diag_p.is_file():
                        cached = None
                if cached is not None:
                    record_dir, reused = cached[0], True
                else:
                    record_dir = _execute_vectorbt_native(
                        exec_dir=exec_dir,
                        run_key=run_key,
                        sig_manifest=sig_manifest,
                        sig_df=sig_df,
                        signal_sha=signal_sha,
                        snap=snap,
                        slot=resolved_slot,
                        contract_specs=contract_specs,
                        futures_config=futures_cfg,
                        initial_capital=initial_capital,
                        fee_rate=fee_rate,
                        slippage_rate=slippage_rate,
                        backend_config_sha256=config_sha,
                        bars_df=snap_bars_df,
                        bar_sids=snap_bar_sids,
                        exact_bars=snap_exact_bars,
                        protected=protected,
                    )
                    reused = False
        elif backend_id == BackendId.CRYPTO_PERP_NATIVE:
            adapter = get_backend(backend_id)
            cp_cfg = CryptoPerpConfig(
                initial_capital=initial_capital, margin_mode=str(cfg_bt.get("margin_mode", "isolated")), leverage=futures_cfg.leverage,  # type: ignore[arg-type]
                target_weight_basis=futures_cfg.target_weight_basis, fee_rate=fee_rate, slippage_rate=slippage_rate,  # type: ignore[arg-type]
                liquidation_fee_rate=_parse_backtest_number("liquidation_fee_rate", cfg_bt.get("liquidation_fee_rate", 0.005)),
                l2_insufficient_depth_policy=str(cfg_bt.get("l2_insufficient_depth_policy", "partial")),  # type: ignore[arg-type]
                l2_reference_price=l2_reference_price,  # type: ignore[arg-type]
                slippage_overrides=slippage_overrides,
                venue_capitals=parsed_venue_capitals,
                default_margin_rate=futures_cfg.margin_rate if explicit_margin_rate else 0.1,
                default_maintenance_margin_rate=futures_cfg.maintenance_margin_rate if futures_cfg.maintenance_margin_rate is not None else 0.05,
            )
            run_spec.update({**asdict(cp_cfg), "rules_sha256": explicit_rules_sha})
            if resolved_strategy is not None:
                run_spec["strategy_ref"] = resolved_strategy.strategy_ref
                run_spec["strategy_source_sha256"] = resolved_strategy.source_sha256
                if resolved_strategy.params_sha256 is not None:
                    run_spec["strategy_params_sha256"] = resolved_strategy.params_sha256
                pit_shas = sorted(
                    str(info["sha256"]) for info in snap.manifest.tables.values()
                    if isinstance(info, Mapping) and info.get("role") == SNAPSHOT_ROLE_PIT_EVENTS and info.get("sha256")
                )
                if pit_shas:
                    run_spec["pit_events_sha256"] = pit_shas[0]
            config_sha = _sha256_canonical_json(run_spec)
            run_key = compute_adapter_run_key(
                adapter, bundle_hash=sig_manifest.bundle_hash, snapshot_manifest_sha256=snap.manifest_sha256,
                run_spec=run_spec, lockfile_sha256=hashlib.sha256(b"crypto_perp_native").hexdigest(),
            )
            exec_dir = _validate_output_path(cache_root / backend_id.value / run_key, label="backend_execution_dir", protected=protected, must_be_under=cache_root)
            with reserve_output_directory(exec_dir, overwrite=True):
                diag_p = exec_dir / _NAUTILUS_DIAGNOSTICS_FILENAME
                if (exec_dir / RECORD_DIRNAME).is_symlink() or (exec_dir / RUN_META_FILENAME).is_symlink() or diag_p.is_symlink():
                    raise ExecutionRecordError(f"Refusing to touch symlinked execution path under {exec_dir}")
                cached = _try_reuse(
                    exec_dir, backend_id=backend_id, run_key=run_key, bundle_hash=sig_manifest.bundle_hash,
                    snapshot_manifest_sha256=snap.manifest_sha256, backend_config_sha256=config_sha,
                    strategy_source_sha256=resolved_strategy.source_sha256 if resolved_strategy is not None else None,
                    strategy_params_sha256=resolved_strategy.params_sha256 if resolved_strategy is not None else None,
                )
                if cached is not None and not diag_p.is_file():
                    cached = None
                if cached is not None:
                    record_dir, reused, launched_ver = cached[0], True, cached[1].backend_version
                else:
                    rec_out = exec_dir / RECORD_DIRNAME
                    if rec_out.exists() or rec_out.is_symlink():
                        safe_cleanup_owned_dir(
                            rec_out,
                            controlled_root=exec_dir,
                            protected=protected,
                            allowed_filenames=_OWNED_RECORD_FILENAMES,
                            label="record_dir",
                        )
                    strat_inst: CryptoPerpStrategy | None = None
                    strat_out, strat_err = io.StringIO(), io.StringIO()
                    try:
                        with contextlib.ExitStack() as stack:
                            if resolved_strategy is not None:
                                stack.enter_context(contextlib.redirect_stdout(strat_out))
                                stack.enter_context(contextlib.redirect_stderr(strat_err))
                                strat_cls = load_strategy_class(resolved_strategy, expected_sha256=resolved_strategy.source_sha256, base_class=CryptoPerpStrategy)
                                strat_params = load_strategy_params(resolved_strategy, expected_sha256=resolved_strategy.params_sha256)
                                strat_inst = _instantiate_crypto_perp_strategy(strat_cls, strat_params)
                            cp_res = run_crypto_perp_backtest(
                                record_dir=rec_out, snapshot_dir=snap, signal_pack=pack_dir, slot=resolved_slot, contract_specs=contract_specs,
                                rules=explicit_ruleset, config=cp_cfg, bundle_hash=sig_manifest.bundle_hash, signal_file_sha256=signal_sha,
                                snapshot_manifest_sha256=snap.manifest_sha256, backend_config_sha256=config_sha, diagnostics_path=diag_p,
                                strategy=strat_inst,
                                strategy_source_sha256=resolved_strategy.source_sha256 if resolved_strategy is not None else None,
                                strategy_params_sha256=resolved_strategy.params_sha256 if resolved_strategy is not None else None,
                            )
                    finally:
                        if resolved_strategy is not None:
                            if resolved_strategy.is_external:
                                stdout_tail, stderr_tail = "", ""
                            else:
                                sens_tokens = _collect_sensitive_strategy_tokens(sensitive_strategy_items)
                                stdout_tail = _redact_sensitive_text(runner._tail(strat_out.getvalue()), sens_tokens)
                                stderr_tail = _redact_sensitive_text(runner._tail(strat_err.getvalue()), sens_tokens)
                    _write_json_anchored(
                        exec_dir / RUN_META_FILENAME,
                        {"backend_id": backend_id.value, "run_key": run_key, "record_dir": RECORD_DIRNAME, "calendar_id": resolved_slot.calendar.calendar_id, "periods_per_year": float(calendar_annual_sessions(resolved_slot.calendar))},
                        protected=protected, label=RUN_META_FILENAME, must_be_under=exec_dir,
                    )
                    record_dir, reused, launched_ver = cp_res.record_dir, False, cp_res.backend_version
        else:
            run_spec["lot_rounding"] = futures_cfg.lot_rounding
            run_spec["leverage"] = futures_cfg.leverage
            run_spec["target_weight_basis"] = futures_cfg.target_weight_basis
            run_spec["slippage_rate"] = slippage_rate
            run_spec["insufficient_margin_policy"] = futures_cfg.insufficient_margin_policy
            run_spec["liquidation_policy"] = futures_cfg.liquidation_policy
            run_spec["missing_execution_bar_policy"] = futures_cfg.missing_execution_bar_policy
            run_spec["roll_close_fallback_policy"] = futures_cfg.roll_close_fallback_policy
            if parsed_venue_capitals is not None:
                run_spec["venue_capitals"] = dict(parsed_venue_capitals)
            if (init_pc := cfg_bt.get("initial_prev_close")) is not None:
                if not isinstance(init_pc, Mapping):
                    raise ValueError("backtest.initial_prev_close must be a mapping")
                parsed_pc: dict[str, float] = {}
                for k, v in init_pc.items():
                    cid = str(k).strip()
                    msg = f"backtest.initial_prev_close[{cid!r}] must be a positive finite number, got {v!r}"
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        raise ValueError(msg)
                    try:
                        value = float(v)
                    except OverflowError as exc:
                        raise ValueError(msg) from exc
                    if not math.isfinite(value) or value <= 0.0:
                        raise ValueError(msg)
                    parsed_pc[cid] = value
                run_spec["initial_prev_close"] = parsed_pc
            if nautilus_rules_file is None or nautilus_rules_bytes is None or nautilus_rules_sha is None:
                nautilus_rules_file = _resolve_nautilus_rules_file(cfg_bt)
                _validate_all_outputs(extra_inputs=(nautilus_rules_file,))
                nautilus_rules_bytes = nautilus_rules_file.read_bytes()
                nautilus_rules_sha = hashlib.sha256(nautilus_rules_bytes).hexdigest()
            rules_file = nautilus_rules_file
            run_spec["rules_sha256"] = nautilus_rules_sha
            ext_inputs: dict[str, Any] = {
                "signal_pack": pack_dir,
                "snapshot_dir": snap.snapshot_dir,
                "snapshot_manifest": snap.manifest_path,
                "slot": resolved_slot,
                "contract_specs": contract_specs,
                "rules_file": rules_file,
            }
            if resolved_strategy is not None:
                run_spec["strategy_ref"] = resolved_strategy.strategy_ref
                run_spec["strategy_source_sha256"] = resolved_strategy.source_sha256
                ext_inputs["strategy_ref"] = (
                    f"{resolved_strategy.source_path}:{resolved_strategy.class_name}"
                    if resolved_strategy.is_external
                    else resolved_strategy.strategy_ref
                )
                if cfg_allowed_strategy_roots is not None:
                    ext_inputs["allowed_strategy_roots"] = cfg_allowed_strategy_roots
                if resolved_strategy.params_path is not None and resolved_strategy.params_sha256 is not None:
                    run_spec["strategy_params_sha256"] = resolved_strategy.params_sha256
                    ext_inputs["strategy_params"] = resolved_strategy.params_path
            lock_sha = getattr(env_chk, "lockfile_sha256", None) or hashlib.sha256(backend_id.value.encode()).hexdigest()
            ext_key = (
                compute_adapter_run_key(
                    adapter, bundle_hash=sig_manifest.bundle_hash, snapshot_manifest_sha256=snap.manifest_sha256,
                    run_spec=run_spec, lockfile_sha256=lock_sha,
                )
                if (hasattr(adapter, "runner_source_paths") or hasattr(adapter, "runner_source_path"))
                else compute_run_key(
                    bundle_hash=sig_manifest.bundle_hash, snapshot_manifest_sha256=snap.manifest_sha256,
                    run_spec=run_spec, lockfile_sha256=lock_sha, runner_source_sha256=lock_sha,
                )
            )
            ext_exec_dir = _validate_output_path(
                cache_root / backend_id.value / ext_key,
                label="backend_execution_dir",
                protected=protected,
                must_be_under=cache_root,
            )
            launch_res = launch_backend(
                adapter, execution_dir=ext_exec_dir, bundle_hash=sig_manifest.bundle_hash,
                snapshot_manifest_sha256=snap.manifest_sha256, run_spec=run_spec,
                inputs=ext_inputs, timeout_sec=timeout_sec, env_root=env_root, protected=protected,
            )
            ext_strategy_active = resolved_strategy is not None and resolved_strategy.is_external
            if ext_strategy_active:
                if (launch_res.stdout or launch_res.stderr) and ext_exec_dir.is_dir():
                    diag_blob = f"=== STDOUT ===\n{launch_res.stdout}\n=== STDERR ===\n{launch_res.stderr}\n".encode("utf-8", errors="replace")
                    try:
                        write_bytes_anchored(
                            ext_exec_dir / JOB_DIRNAME / "external_strategy_stdio.log",
                            diag_blob,
                            protected=protected,
                            label="external_strategy_stdio",
                            must_be_under=ext_exec_dir,
                        )
                    except ValueError:
                        pass
                stdout_tail, stderr_tail = "", ""
            else:
                stdout_tail, stderr_tail = runner._tail(launch_res.stdout), runner._tail(launch_res.stderr)
            if not launch_res.ok or launch_res.record_dir is None:
                reason = launch_res.failure_reason.value if launch_res.failure_reason else FailureReason.BACKEND_FAILED.value
                exit_code = runner.EXIT_PRECONDITION if launch_res.exit_code == EXIT_CONFIG_ERROR else runner.EXIT_EXECUTION
                if ext_strategy_active:
                    err_msg = f"{launch_res.error or reason} (external strategy diagnostics redacted; inspect local job/runner.log)"
                else:
                    err_msg = launch_res.error or reason
                    err_lines = [ln.strip() for ln in (launch_res.stderr or "").splitlines() if ln.strip() and ln.strip() != "\x1b[0m"]
                    last_err = next((ln for ln in reversed(err_lines) if "runner runtime error:" in ln or "runner config error:" in ln), err_lines[-1] if err_lines else "")
                    if last_err:
                        err_msg = f"{err_msg}: {last_err}"
                return fail(reason, exit_code, err_msg, backend=backend_id.value, stdout_tail=stdout_tail, stderr_tail=stderr_tail,
                            metrics={"repair_command": launch_res.repair_command, "run_key": launch_res.run_key})
            record_dir, run_key, reused = launch_res.record_dir, launch_res.run_key, launch_res.reused
            launched_ver = launch_res.metadata.backend_version if launch_res.metadata else None
            ext_meta_path = record_dir.parent / RUN_META_FILENAME
            if not ext_meta_path.is_symlink() and ext_meta_path.is_file():
                ext_meta = json.loads(ext_meta_path.read_text(encoding="utf-8"))
                if isinstance(ext_meta, dict) and (
                    ext_meta.get("periods_per_year") is None or ext_meta.get("calendar_id") is None
                ):
                    if ext_meta.get("calendar_id") is None:
                        ext_meta["calendar_id"] = resolved_slot.calendar.calendar_id
                    if ext_meta.get("periods_per_year") is None:
                        ext_meta["periods_per_year"] = float(calendar_annual_sessions(resolved_slot.calendar))
                    _write_json_anchored(ext_meta_path, ext_meta, protected=protected, label=RUN_META_FILENAME, must_be_under=record_dir.parent)

        record_manifest = record_dir / RECORD_METADATA_FILENAME
        if record_manifest.is_symlink():
            raise ExecutionRecordError("Refusing to import symlinked record.json")
        record_sha256 = sha256_file(record_manifest)
        use_futures_unit = backend_id == BackendId.NAUTILUS or _is_futures_slot(resolved_slot)
        all_import_cids = sorted(set(sig_instruments) | set(snap.instruments))
        import_margin_rates: dict[str, float] | None = None
        import_product_roots: dict[str, str] | None = None
        import_mmr: dict[str, float] | None = None
        import_fill_model, import_val_src, import_margin_mode = "bar", "bar_close", "cross"
        import_venue_map: dict[str, str] | None = None
        import_venue_caps: Mapping[str, float] | None = None
        import_slippage_rate: float | None = None
        import_slippage_overrides: Mapping[str, Any] | None = None
        import_l2_reference_price: str = l2_reference_price
        import_carry_kind: str | None = None
        import_fund_hours: Sequence[int] | None = None
        if backend_id == BackendId.CRYPTO_PERP_NATIVE:
            assert cp_cfg is not None
            use_futures_unit, import_val_src, import_margin_mode = True, "mark_price", cp_cfg.margin_mode
            if explicit_ruleset is not None:
                import_fill_model = explicit_ruleset.fill_model.kind
                import_carry_kind = explicit_ruleset.carry_model.kind
                import_fund_hours = explicit_ruleset.carry_model.settlement_hours if import_carry_kind == "funding_rate" else None
                res_r = {cid: explicit_ruleset.resolve(cid, slot=resolved_slot, instrument_kind="linear_perp", product_root=contract_specs[cid].product_root if cid in contract_specs else None) for cid in all_import_cids}
                import_margin_rates = {cid: float(r.margin_rate) for cid, r in res_r.items()}
                import_mmr = {cid: float(r.maintenance_margin_rate if r.maintenance_margin_rate is not None else r.margin_rate) for cid, r in res_r.items()}
            else:
                import_fill_model = "l2_orderbook" if any(info.get("role") == "orderbook_l2" for info in snap.manifest.tables.values()) else "bar_open"
                import_margin_rates = {cid: float(cp_cfg.default_margin_rate) for cid in all_import_cids}
                import_mmr = {cid: float(cp_cfg.default_maintenance_margin_rate) for cid in all_import_cids}
            import_slippage_rate = cp_cfg.slippage_rate if import_fill_model in ("bar_open", "bar_close", "l2_orderbook") else None
            import_slippage_overrides = cp_cfg.slippage_overrides if import_fill_model in ("bar_open", "bar_close", "l2_orderbook") else None
            import_l2_reference_price = cp_cfg.l2_reference_price
            import_venue_map = {cid: str((contract_specs[cid].venue if cid in contract_specs and contract_specs[cid].venue else (cid.rsplit(".", 1)[1] if "." in cid else ""))).strip() for cid in all_import_cids}
            import_venue_caps = dict(cp_cfg.venue_capitals) if cp_cfg.venue_capitals is not None else None
        elif backend_id == BackendId.NAUTILUS:
            staged_rules_path = _find_staged_rules_file(ext_exec_dir)
            need_ruleset = (
                futures_cfg.target_weight_basis == "margin"
                or futures_cfg.roll_close_fallback_policy == "last_close"
            )
            if staged_rules_path is not None:
                if staged_rules_path.is_symlink():
                    return fail(
                        FailureReason.BACKEND_FAILED.value,
                        runner.EXIT_EXECUTION,
                        f"Refusing to read symlinked staged rules file: {staged_rules_path}",
                        backend=backend_id.value,
                        backend_version=launched_ver,
                        stdout_tail=stdout_tail,
                        stderr_tail=stderr_tail,
                        metrics={"run_key": run_key, "reused": reused},
                    )
                staged_bytes = staged_rules_path.read_bytes()
                staged_sha = hashlib.sha256(staged_bytes).hexdigest()
                if staged_sha != run_spec["rules_sha256"]:
                    return fail(
                        FailureReason.BACKEND_FAILED.value,
                        runner.EXIT_EXECUTION,
                        (
                            f"Staged rules sha256 mismatch: {staged_sha} != {run_spec['rules_sha256']} "
                            f"({staged_rules_path})"
                        ),
                        backend=backend_id.value,
                        backend_version=launched_ver,
                        stdout_tail=stdout_tail,
                        stderr_tail=stderr_tail,
                        metrics={"run_key": run_key, "reused": reused},
                    )
                if nautilus_ruleset is None:
                    nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(
                        staged_bytes, suffix=staged_rules_path.suffix, label=str(staged_rules_path)
                    )
            elif need_ruleset and nautilus_ruleset is None:
                if nautilus_rules_bytes is None or nautilus_rules_sha != run_spec["rules_sha256"]:
                    return fail(
                        FailureReason.BACKEND_FAILED.value,
                        runner.EXIT_EXECUTION,
                        "Cannot verify Nautilus rules snapshot for reconciliation (missing staged and pre-read rules)",
                        backend=backend_id.value,
                        backend_version=launched_ver,
                        stdout_tail=stdout_tail,
                        stderr_tail=stderr_tail,
                        metrics={"run_key": run_key, "reused": reused},
                    )
                nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(
                    nautilus_rules_bytes, suffix=rules_file.suffix, label=f"{rules_file} (locked snapshot)"
                )
            elif nautilus_ruleset is None and nautilus_rules_bytes is not None and nautilus_rules_sha == run_spec["rules_sha256"]:
                nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(
                    nautilus_rules_bytes, suffix=rules_file.suffix, label=f"{rules_file} (locked snapshot)"
                )
            import_fill_model = "bar_open"
            import_slippage_rate = slippage_rate
            if nautilus_ruleset is not None:
                import_fill_model = "l2_orderbook" if nautilus_ruleset.fill_model.kind == "l2_orderbook" else "bar_open"
                import_carry_kind = nautilus_ruleset.carry_model.kind
                if need_ruleset or staged_rules_path is not None or explicit_ruleset is not None:
                    resolved_rules = {
                        cid: nautilus_ruleset.resolve(
                            cid,
                            slot=resolved_slot,
                            product_root=contract_specs[cid].product_root if cid in contract_specs else None,
                            instrument_kind=contract_specs[cid].instrument_kind if cid in contract_specs else None,
                        )
                        for cid in all_import_cids
                    }
                    import_margin_rates = {cid: float(r.margin_rate) for cid, r in resolved_rules.items()}
                    import_product_roots = {cid: str(r.product_root) for cid, r in resolved_rules.items()}
            nautilus_venue_map = {
                cid: _resolve_contract_venue(cid, contract_specs.get(cid), resolved_slot)
                for cid in all_import_cids
            }
            nautilus_venues = sorted({v for v in nautilus_venue_map.values() if v})
            if parsed_venue_capitals is not None:
                import_venue_map = nautilus_venue_map
                import_venue_caps = dict(parsed_venue_capitals)
            elif len(nautilus_venues) > 1:
                import_venue_map = nautilus_venue_map
                import_venue_caps = {v: initial_capital / len(nautilus_venues) for v in nautilus_venues}
        elif use_futures_unit:
            import_margin_rates = {
                cid: float(futures_cfg.margin_rate_for(cid))
                for cid in all_import_cids
            }
        import_res = import_execution_record(
            record_dir, signal_pack=pack_dir, snapshot_manifest=snap, market_db=market_db,
            data_bindings=data_bindings, slot=resolved_slot, execution_dir=output_dir, initial_capital=initial_capital, weight_tolerance=weight_tol,
            allow_roll_close_fallback=(
                backend_id == BackendId.NAUTILUS and futures_cfg.roll_close_fallback_policy == "last_close"
            ),
            allow_close_liquidation=(
                (backend_id == BackendId.NAUTILUS and futures_cfg.liquidation_policy == "liquidate")
                or backend_id == BackendId.CRYPTO_PERP_NATIVE
            ),
            require_exact_open=(
                execution_price_field == "open"
                and backend_id != BackendId.CRYPTO_PERP_NATIVE
                and import_fill_model != "l2_orderbook"
            ),
            target_weight_basis=futures_cfg.target_weight_basis if use_futures_unit else "notional",
            leverage=futures_cfg.leverage if use_futures_unit else 1.0,
            margin_rates=import_margin_rates,
            product_roots=import_product_roots,
            fill_model=import_fill_model,
            valuation_price_source=import_val_src,
            maintenance_margin_rates=import_mmr,
            margin_mode=import_margin_mode,
            venue_by_instrument=import_venue_map,
            venue_capitals=import_venue_caps,
            liquidation_fee_rate=cp_cfg.liquidation_fee_rate if cp_cfg is not None else None,
            slippage_rate=import_slippage_rate,
            slippage_overrides=import_slippage_overrides,
            l2_reference_price=import_l2_reference_price,
            carry_model_kind=import_carry_kind,
            funding_settlement_hours=import_fund_hours,
            reconcile_target_weights=not (backend_id == BackendId.CRYPTO_PERP_NATIVE and resolved_strategy is not None),
            verification_policy=VerificationPolicy(
                close_liq_l2_cutoff_before_session_end=(import_val_src == "mark_price"),
                require_full_liquidation=(import_val_src == "mark_price"),
                allow_l2_same_ts_stepping=(backend_id == BackendId.NAUTILUS and resolved_strategy is not None),
                allow_expiry_settlement=True,
            ),
            protected=protected,
        )
        if (
            not import_res.ok or import_res.record is None
            or import_res.reconciliation_summary is None or import_res.daily_net_pnl is None
            or import_res.fill_session_dates is None
        ):
            _write_import_verdict(record_manifest, record_sha256=record_sha256, run_key=run_key,
                                  ok=False, failed_check_id=import_res.failed_check_id, gate_passed=None, protected=protected)
            return fail(FailureReason.RECORD_REJECTED.value, runner.EXIT_QUALITY_GATE, import_res.error or "execution record rejected",
                        backend=backend_id.value, backend_version=launched_ver, stdout_tail=stdout_tail, stderr_tail=stderr_tail,
                        metrics={"failed_check_id": import_res.failed_check_id, "checks": [asdict(c) for c in import_res.checks], "run_key": run_key, "reused": reused})

        pm = compute_record_metrics(
            import_res.record, book=book, capital_base=initial_capital, session_calendar=resolved_slot.calendar,
            bar_frequency=sig_manifest.frequency, verified_daily_pnl=import_res.daily_net_pnl,
            verified_fill_sessions=import_res.fill_session_dates,
        )
        gate_passed, gate_checks = _evaluate_backtest_gate(pm, import_res.reconciliation_summary, gate_cfg)
        _write_import_verdict(record_manifest, record_sha256=record_sha256, run_key=run_key,
                              ok=True, failed_check_id=None, gate_passed=gate_passed, protected=protected)
        b_ver = import_res.record.metadata.backend_version
        artifacts.extend([
            {"artifact_type": "execution_record", "path": str(record_dir)}, {"artifact_type": "execution_loss_report", "path": str(import_res.report_path)},
            {"artifact_type": "execution_loss_deviations", "path": str(import_res.deviations_path)}, {"artifact_type": "snapshot_manifest", "path": str(snap.manifest_path)},
        ])
        metrics = {
            "backend": backend_id.value,
            "bundle_hash": sig_manifest.bundle_hash, "snapshot_manifest_sha256": snap.manifest_sha256, "run_key": run_key, "reused": reused,
            "record_metrics": _record_metrics_dict(pm), "reconciliation": asdict(import_res.reconciliation_summary),
            "import_checks": [asdict(c) for c in import_res.checks], "gate": {"passed": gate_passed, "checks": gate_checks},
        }
        if backend_id == BackendId.NAUTILUS:
            diag_path, diag_counts = _read_nautilus_diagnostics(record_dir)
            metrics["diagnostics_path"] = diag_path
            metrics["diagnostics"] = diag_counts
        elif backend_id == BackendId.CRYPTO_PERP_NATIVE:
            diag_path, diag_counts = _read_crypto_perp_diagnostics(record_dir)
            metrics["diagnostics_path"] = diag_path
            metrics["diagnostics"] = diag_counts
        rec_meta = import_res.record.metadata
        if rec_meta.strategy_source_sha256 is not None:
            metrics["strategy_source_sha256"] = rec_meta.strategy_source_sha256
        if rec_meta.strategy_params_sha256 is not None:
            metrics["strategy_params_sha256"] = rec_meta.strategy_params_sha256
        if not gate_passed:
            return fail(FailureReason.RECORD_REJECTED.value, runner.EXIT_QUALITY_GATE, "backtest quality gate failed",
                        backend=backend_id.value, backend_version=b_ver, metrics=metrics, stdout_tail=stdout_tail, stderr_tail=stderr_tail)
        return _complete_result_anchored(runner._success_result(
            action="backtest", mode="local", output_dir=output_dir, run_id=args.run_id, command=cmd, started_at=started_at,
            metrics=metrics, artifacts=artifacts, stdout_tail=stdout_tail, stderr_tail=stderr_tail, backend=backend_id.value, backend_version=b_ver,
        ), protected=protected, output_root=output_root, json_out=safe_json_out)
    except (
        BacktestBackendError,
        DeployTargetError,
        ExecutionRecordError,
        FuturesExecutionError,
        FuturesMarginError,
        MarketDbProfileError,
        RuntimeError,
        ValueError,
        OSError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as exc:
        msg = str(exc)
        if (
            backend_id == BackendId.NAUTILUS
            and not cfg_bt.get("rules_path")
            and (
                isinstance(exc, execution_rules.ExecutionRulesError)
                or any(tok in msg for tok in _MISSING_PRODUCT_RULES_TOKENS)
            )
        ):
            msg = f"{msg} ({_DEFAULT_RULES_MISSING_PRODUCT_HINT})"
        return fail(FailureReason.BACKEND_FAILED.value, runner.EXIT_PRECONDITION, msg)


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
        return _finish_fail(action="backend-env", output_dir=output_dir, run_id=args.run_id, cmd=cmd, started_at=started_at, artifacts=artifacts, json_out=args.json_out,
                            reason=FailureReason.BACKEND_FAILED.value, exit_code=runner.EXIT_PRECONDITION, message=str(exc), backend=args.backend)
    metrics = {"status": env_res.status, "env_dir": str(env_res.env_dir), "lockfile_sha256": env_res.lockfile_sha256, "recorded_sha256": env_res.recorded_sha256, "repair_command": env_res.repair_command}
    if env_res.status != "ok":
        return _finish_fail(action="backend-env", output_dir=output_dir, run_id=args.run_id, cmd=cmd, started_at=started_at, artifacts=artifacts, json_out=args.json_out,
                            reason=env_res.status, exit_code=runner.EXIT_EXECUTION, message=env_res.detail or env_res.status, backend=env_res.backend_id.value, metrics=metrics)
    return runner._complete_result(runner._success_result(
        action="backend-env", mode="local", output_dir=output_dir, run_id=args.run_id, command=cmd, started_at=started_at,
        metrics=metrics, artifacts=artifacts, backend=env_res.backend_id.value, backend_version=None,
    ), json_out=args.json_out)
