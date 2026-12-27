"""Configuration parsing, routing, path protection, and spec assembly for `backtest`."""
from __future__ import annotations

import argparse, hashlib, inspect, json, math, os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import duckdb, pandas as pd, yaml

from factor_synthesis.strategy_bundle import (
    MANIFEST_FILENAME as BUNDLE_MANIFEST_FILENAME, StrategyBundleError, verify_strategy_bundle,
)
from factor_synthesis.vectorbt_adapter.futures_execution import FuturesExecutionConfig
from targets._contracts.manifest import DeployArtifactManifest, verify_deploy_manifest
from targets._contracts.normalization import DEPLOY_MANIFEST_FILENAME, TARGET_BUNDLE_INVALID
from targets.signal_export import SignalExportTarget
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from targets.signal_export.schema import (
    SIGNAL_EXPORT_SCHEMA_VERSION_V1, SIGNAL_EXPORT_SCHEMA_VERSION_V2, SIGNAL_EXPORT_TARGET_ID,
    load_bundle_signal_positions, validate_bundle_calendar_hash, validate_market_identity_mapping,
)
from tools.agent_harness import runner
from tools.backtest_backends._slippage import canonical_slippage_overrides
from tools.backtest_backends.crypto_perp_native import CryptoPerpStrategy, resolve_crypto_perp_strategy
from tools.backtest_backends.importer import ContractSpecRecord, load_contract_specs
from tools.backtest_backends.launcher import _sha256_canonical_json
from tools.backtest_backends.nautilus.adapter import resolve_nautilus_strategy
from tools.backtest_backends.registry import BacktestBackendError
from tools.backtest_backends.snapshot import SNAPSHOT_ROLE_PIT_EVENTS
from tools.backtest_backends.strategy_loader import REDACTED_STRATEGY_PATH, candidate_strategy_source_path
from utils.contracts import execution_rules
from utils.contracts.execution_record import BackendId
from utils.market_db.bindings import open_market_db
from utils.market_db.errors import MarketDbProfileError
from utils.protected_paths import (
    collect_protected_readonly_paths, expand_db_sidecar_paths, raw_output_root, validate_output_path,
)
from utils.time_axis import Frequency

_DEFAULT_CAPITAL, _DEFAULT_WEIGHT_TOL = 1_000_000.0, 0.01
_DEFAULT_RULES_MISSING_PRODUCT_HINT = (
    "Built-in config/markets/cn_futures/rules.yaml only defines synthetic verification products "
    "(SYN, SYN_RATE); configure backtest.rules_path or pass --backend vectorbt_native during transition."
)
_MISSING_PRODUCT_RULES_TOKENS = (
    "Cannot infer product_root", "Cannot resolve execution rules", "Unknown CN futures product_root",
    "Failed to build CN futures rule tables", "Failed to build execution rule tables",
)
_RESERVED_UNSUPPORTED_INSTRUMENT_KINDS = frozenset({"inverse_perp", "option"})
_NAUTILUS_UNSUPPORTED_INSTRUMENT_KINDS = _RESERVED_UNSUPPORTED_INSTRUMENT_KINDS
_NAUTILUS_SUPPORTED_FILL_MODELS = frozenset({"bar_open", "l2_orderbook"})
_NAUTILUS_SUPPORTED_FEE_MODELS = frozenset({"offset_schedule", "flat_bps", "maker_taker"})
_NAUTILUS_SUPPORTED_MARGIN_MODELS = frozenset({"none", "futures_margin"})
_CRYPTO_PERP_UNSUPPORTED_KINDS = frozenset({"inverse_perp", "option", "spot", "equity", "dated_futures", "futures"})
_CRYPTO_AUX_ROLES = ("funding_rates", "mark_and_index_bars", "orderbook_l2")
_SQL_MAIN_TABLES = "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"


class _PreconditionAbort(Exception):
    def __init__(self, result: runner.HarnessResult) -> None:
        self.result = result


@dataclass(frozen=True)
class _NumericBacktestParams:
    initial_capital: float
    book: float
    weight_tol: float
    fee_rate: float
    slippage_rate: float
    l2_reference_price: str
    slippage_overrides: dict[str, dict[str, Any]] | None
    gate_cfg: dict[str, float]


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


def _parse_numeric_backtest_params(args: argparse.Namespace, cfg_bt: Mapping[str, Any]) -> _NumericBacktestParams:
    initial_capital = _parse_backtest_number(
        "initial_capital",
        args.initial_capital if args.initial_capital is not None else cfg_bt.get("initial_capital", _DEFAULT_CAPITAL),
        positive=True,
    )
    book = _parse_backtest_number("book", args.book if args.book is not None else cfg_bt.get("book", initial_capital), positive=True)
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
        raise ValueError(f"Unsupported backtest.l2_reference_price: {raw_l2_ref!r} (expected 'bbo_directional' or 'mid')")
    slippage_overrides = canonical_slippage_overrides(cfg_bt.get("slippage_overrides"), err_cls=ValueError)
    raw_gate_cfg = cfg_bt.get("gate", {})
    if not isinstance(raw_gate_cfg, Mapping):
        raise ValueError("backtest.gate must be a mapping")
    gate_cfg = {
        key: _parse_backtest_number(f"gate.{key}", raw_gate_cfg[key], allow_negative=key == "min_sharpe")
        for key in ("min_sharpe", "max_drawdown", "max_abs_weight_deviation")
        if key in raw_gate_cfg
    }
    return _NumericBacktestParams(
        initial_capital, book, weight_tol, fee_rate, slippage_rate, raw_l2_ref.strip(), slippage_overrides, gate_cfg,
    )


def _protected_output_paths(
    data_bindings: Mapping[str, Any] | None, *, extra_readonly: Sequence[str | Path | None] = (),
) -> tuple[Path, ...]:
    return collect_protected_readonly_paths(
        repo_root=runner.REPO_ROOT, data_bindings=data_bindings, extra_readonly=extra_readonly, include_env=True,
    )


def _raw_output_root(raw: str) -> Path:
    return raw_output_root(raw, default_root=runner._default_output_root())


def _validate_output_path(
    raw_path: str | Path, *, label: str, protected: Sequence[Path], must_be_under: Path | None = None,
    expect_dir: bool = True, mount_root: str | Path | None = None,
) -> Path:
    return validate_output_path(
        raw_path, label=label, protected=protected, must_be_under=must_be_under,
        expect_dir=expect_dir, mount_root=mount_root,
    )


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
            raise BacktestBackendError(f"Strategy class {cls.__name__!r} constructor {sig} requires arguments not provided by strategy_params")
    else:
        if _can_bind_sig(sig, params):
            inst = cls(params)
        elif all(isinstance(k, str) for k in params) and _can_bind_sig(sig, **params):
            inst = cls(**params)
        else:
            raise BacktestBackendError(f"Strategy class {cls.__name__!r} constructor {sig} does not accept strategy_params")
    if not isinstance(inst, CryptoPerpStrategy):
        raise BacktestBackendError(f"Strategy class {cls.__name__!r} must instantiate CryptoPerpStrategy")
    return inst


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
        validate_bundle_calendar_hash(expected_bundle.calendar_hash, identity["calendar_hash"], code=TARGET_BUNDLE_INVALID)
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


def _parse_initial_prev_close(init_pc: Any) -> dict[str, float]:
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
    return parsed_pc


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


def _validate_nautilus_specs(contracts: Sequence[str], specs: Mapping[str, ContractSpecRecord], slot: Any) -> None:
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
    backend_id: BackendId, *, slot: Any, ruleset: execution_rules.ExecutionRuleSet | None, instruments: Sequence[str] | None = None,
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
        and _backend_capability_mismatch(BackendId.CRYPTO_PERP_NATIVE, slot=slot, ruleset=ruleset, instruments=instruments) is None
    )


def _resolve_backend_route(
    explicit_backend_id: BackendId | None,
    *, slot: Any, explicit_ruleset: execution_rules.ExecutionRuleSet | None,
    rules_label: str | None = None, instruments: Sequence[str] | None = None,
) -> BackendId:
    """Resolve backtest backend via 3-tier deterministic priority with fail-closed capability check."""
    if explicit_backend_id is not None:
        if (mismatch := _backend_capability_mismatch(explicit_backend_id, slot=slot, ruleset=explicit_ruleset, instruments=instruments)) is not None:
            raise ValueError(mismatch)
        return explicit_backend_id
    if explicit_ruleset is not None:
        if _wants_crypto_perp_native(explicit_ruleset, slot, instruments=instruments):
            return BackendId.CRYPTO_PERP_NATIVE
        if (mismatch := _backend_capability_mismatch(BackendId.NAUTILUS, slot=slot, ruleset=explicit_ruleset, instruments=instruments)) is None:
            return BackendId.NAUTILUS
        suffix = f" ({rules_label})" if rules_label else ""
        raise ValueError(f"No registered backtest backend supports explicit execution rules{suffix}: {mismatch}")
    resolved = BackendId.NAUTILUS if (_is_futures_slot(slot) and _is_domestic_futures_calendar(slot)) else BackendId.VECTORBT_NATIVE
    if (mismatch := _backend_capability_mismatch(resolved, slot=slot, ruleset=None, instruments=instruments)) is not None:
        raise ValueError(mismatch)
    return resolved


def _load_explicit_rules(cfg_bt: Mapping[str, Any]) -> tuple[Path, bytes, str, execution_rules.ExecutionRuleSet] | None:
    raw_rules = cfg_bt.get("rules_path")
    if raw_rules is None or raw_rules == "":
        return None
    rules_file = _resolve_nautilus_rules_file(cfg_bt)
    raw_bytes = rules_file.read_bytes()
    return (
        rules_file, raw_bytes, hashlib.sha256(raw_bytes).hexdigest(),
        execution_rules.load_execution_rules_from_bytes(raw_bytes, suffix=rules_file.suffix, label=str(rules_file)),
    )


def _main_tables(conn: Any) -> set[str]:
    return {r[0] for r in conn.execute(_SQL_MAIN_TABLES).fetchall()}


def _resolve_slot(
    slot_arg: Any, identity: Mapping[str, str], market_db: str | Path | None = None,
    data_bindings: dict[str, Any] | None = None, instruments: Sequence[str] = (), frequency: str | None = None,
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
        except (duckdb.Error, RuntimeError, KeyError, LookupError, TypeError, ValueError, MarketDbProfileError) as exc:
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
                f"SELECT instrument_id, product_root FROM main.instrument_metadata WHERE instrument_id IN ({ph})", cids,
            ).fetchall()
            by_cid = {
                str(i).strip(): str(r).strip()
                for i, r in rows if i is not None and r is not None and not pd.isna(r) and str(r).strip()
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

            resolved = build_native_futures_slot(conn, prof, product_root=product_root, slot_id=target_slot_id, view=view)
            if resolved is None:
                raise ValueError(f"Cannot auto-resolve slot for market_domain={prof.market_domain!r}; pass --slot")
    except (duckdb.Error, RuntimeError, KeyError, LookupError, TypeError, ValueError, MarketDbProfileError) as exc:
        msg = str(exc)
        if "--slot" not in msg:
            msg = f"Failed to construct slot for {slot_id or db_ref!r}: {msg}; pass --slot"
        raise ValueError(msg) from exc

    got_slot_id = getattr(resolved, "slot_id", None)
    if slot_id and got_slot_id != slot_id:
        raise ValueError(f"Resolved slot_id {got_slot_id!r} != expected {slot_id!r}; pass --slot")
    return resolved


def _resolve_v2_signal_pack(
    raw_bundle: str, *, output_dir: Path, slot_arg: Any, market_db: str | Path | None,
    data_bindings: dict[str, Any] | None, before_export: Any = None,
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
                sig_src_df["instrument_id"].dropna() if isinstance(sig_src_df, pd.DataFrame)
                else (r.get("instrument_id") for r in sig_src_df if isinstance(r, Mapping))
            )
            sig_insts = tuple(sorted({str(v).strip() for v in raw_insts if v is not None and str(v).strip()}))
            slot_obj = _resolve_slot(
                slot_arg, {"slot_id": outer_bundle.slot_id, "calendar_hash": outer_bundle.calendar_hash, "db_id": str(db_ref)},
                db_ref, data_bindings, sig_insts, outer_bundle.frequency,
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


def _validate_nautilus_config(cfg_bt: Mapping[str, Any], futures_cfg: FuturesExecutionConfig, *, is_native: bool = False) -> None:
    if "lot_rounding" in cfg_bt:
        raise ValueError("Top-level backtest.lot_rounding is not supported for nautilus backend; use futures_execution.lot_rounding")
    top_k_cfg = cfg_bt.get("top_k_strategy") if isinstance(cfg_bt.get("top_k_strategy"), Mapping) else {}
    fut_sources = (
        cfg_bt.get("futures_execution") if isinstance(cfg_bt.get("futures_execution"), Mapping) else {},
        top_k_cfg,
        top_k_cfg.get("futures_execution") if isinstance(top_k_cfg.get("futures_execution"), Mapping) else {},
    )
    if any(src.get("execution_mode") is not None for src in fut_sources) and futures_cfg.execution_mode != "futures_contract":
        raise ValueError(f"nautilus backend only supports futures_execution.execution_mode='futures_contract', got {futures_cfg.execution_mode!r}")
    if is_native:
        if futures_cfg.leverage != 1.0:
            raise ValueError(f"nautilus native strategy does not support futures_execution.leverage={futures_cfg.leverage!r}")
        if futures_cfg.target_weight_basis != "notional":
            raise ValueError(f"nautilus native strategy does not support futures_execution.target_weight_basis={futures_cfg.target_weight_basis!r}")
        if futures_cfg.insufficient_margin_policy != "clip":
            raise ValueError(f"nautilus native strategy does not support futures_execution.insufficient_margin_policy={futures_cfg.insufficient_margin_policy!r}")
        if futures_cfg.liquidation_policy != "liquidate":
            raise ValueError(f"nautilus native strategy does not support futures_execution.liquidation_policy={futures_cfg.liquidation_policy!r}")
        for field_name, default_val in (("missing_execution_bar_policy", "raise"), ("roll_close_fallback_policy", "raise")):
            val = getattr(futures_cfg, field_name)
            if val != default_val:
                raise ValueError(f"nautilus native strategy does not support futures_execution.{field_name}={val!r} (expected default {default_val!r})")
    if futures_cfg.lot_rounding != "floor":
        raise ValueError(f"nautilus backend only supports futures_execution.lot_rounding='floor', got {futures_cfg.lot_rounding!r}")
    if futures_cfg.roll_sizing != "same_lots":
        raise ValueError(f"nautilus backend only supports futures_execution.roll_sizing='same_lots', got {futures_cfg.roll_sizing!r}")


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


def _has_explicit_futures_field(cfg_bt: Mapping[str, Any], field: str) -> bool:
    # Match the non-null layers in parse_futures_execution_config before defaults.
    top_fut, top_k = cfg_bt.get("futures_execution"), cfg_bt.get("top_k_strategy")
    sub_fut = top_k.get("futures_execution") if isinstance(top_k, Mapping) else None
    return any(isinstance(src, Mapping) and src.get(field) is not None for src in (top_fut, top_k, sub_fut))


def _has_explicit_margin_rate(cfg_bt: Mapping[str, Any]) -> bool:
    return _has_explicit_futures_field(cfg_bt, "margin_rate")


def _validate_crypto_perp_config(cfg_bt: Mapping[str, Any], futures_cfg: FuturesExecutionConfig) -> None:
    if _has_explicit_futures_field(cfg_bt, "margin_rates"):
        raise ValueError("crypto_perp_native does not support futures_execution.margin_rates; use rules_path for contract margins")
    supported = {
        "lot_rounding": "floor", "insufficient_margin_policy": "clip", "liquidation_policy": "liquidate",
        "roll_sizing": "same_lots", "roll_close_fallback_policy": "raise",
    }
    if _has_explicit_futures_field(cfg_bt, "execution_mode"):
        supported["execution_mode"] = "futures_contract"
    for field, expected in supported.items():
        value = getattr(futures_cfg, field)
        if value != expected:
            raise ValueError(f"crypto_perp_native only supports futures_execution.{field}={expected!r}, got {value!r}")


def _validate_crypto_perp_margins(
    futures_cfg: FuturesExecutionConfig, ruleset: execution_rules.ExecutionRuleSet, contracts: Sequence[str],
    *, slot: Any, explicit_margin_rate: bool, contract_specs: Mapping[str, ContractSpecRecord],
) -> None:
    imr = futures_cfg.margin_rate if explicit_margin_rate else None
    mmr = futures_cfg.maintenance_margin_rate
    if imr is None and mmr is None:
        return
    for cid in contracts:
        rule = ruleset.resolve(
            cid, slot=slot, instrument_kind="linear_perp",
            product_root=contract_specs[cid].product_root if cid in contract_specs else None,
        )
        rule_mmr = rule.margin_rate if rule.maintenance_margin_rate is None else rule.maintenance_margin_rate
        for field, value, expected in (("margin_rate", imr, rule.margin_rate), ("maintenance_margin_rate", mmr, rule_mmr)):
            if value is not None and not math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"crypto_perp_native futures_execution.{field} ({value}) must match rules table {field} ({expected}) for {cid!r}"
                )


def _validate_nautilus_margin_config(
    futures_cfg: FuturesExecutionConfig, ruleset: execution_rules.ExecutionRuleSet, contracts: Sequence[str],
    *, slot: Any, explicit_margin_rate: bool = False, contract_specs: Mapping[str, ContractSpecRecord] | None = None,
) -> None:
    resolved_by_cid = {
        cid: ruleset.resolve(
            cid, slot=slot,
            product_root=contract_specs[cid].product_root if (contract_specs and cid in contract_specs) else None,
            instrument_kind=contract_specs[cid].instrument_kind if (contract_specs and cid in contract_specs) else None,
        )
        for cid in contracts
    }
    if explicit_margin_rate or futures_cfg.margin_rate != 1.0:
        for cid, rule in sorted(resolved_by_cid.items()):
            if not math.isclose(futures_cfg.margin_rate, rule.margin_rate, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"nautilus backend futures_execution.margin_rate ({futures_cfg.margin_rate}) must match rules table margin_rate ({rule.margin_rate}) for {cid!r}")
    for key, cfg_val in sorted(futures_cfg.margin_rates.items()):
        if key not in resolved_by_cid:
            raise ValueError(f"nautilus backend futures_execution.margin_rates[{key!r}] is not a traded contract ID; 请改用本次运行交易的具体合约 ID")
        rule = resolved_by_cid[key]
        if not math.isclose(cfg_val, rule.margin_rate, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"nautilus backend futures_execution.margin_rates[{key!r}] ({cfg_val}) must match rules table margin_rate ({rule.margin_rate}) for {rule.contract_id!r}")
    if futures_cfg.maintenance_margin_rate is not None:
        for cid, rule in sorted(resolved_by_cid.items()):
            eff_mm = rule.margin_rate if rule.maintenance_margin_rate is None else rule.maintenance_margin_rate
            if not math.isclose(futures_cfg.maintenance_margin_rate, eff_mm, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"nautilus backend futures_execution.maintenance_margin_rate ({futures_cfg.maintenance_margin_rate}) must match rules table maintenance_margin_rate ({eff_mm}) for {cid!r}")


def _validate_backend_preconditions(
    resolved_bid: BackendId, *, cfg_bt: Mapping[str, Any], futures_cfg: FuturesExecutionConfig,
    params: _NumericBacktestParams, strategy_ref_arg: Any, strategy_params_arg: Any, cfg_allowed_strategy_roots: Any,
) -> tuple[Any, str | None]:
    if resolved_bid == BackendId.VECTORBT_NATIVE and futures_cfg.maintenance_margin_rate is not None and futures_cfg.liquidation_policy == "liquidate":
        raise ValueError("vectorbt_native open execution does not support close-triggered liquidation (maintenance_margin_rate with liquidation_policy='liquidate'); use liquidation_policy='record' or 'raise'")
    if resolved_bid == BackendId.NAUTILUS:
        if params.fee_rate != 0.0:
            return None, "nautilus backend reads fees from the shared rules table configured via rules_path; set fee_rate=0"
        _validate_nautilus_config(cfg_bt, futures_cfg, is_native=strategy_ref_arg is not None)
    if resolved_bid == BackendId.CRYPTO_PERP_NATIVE:
        _validate_crypto_perp_config(cfg_bt, futures_cfg)
    if params.slippage_overrides is not None and resolved_bid != BackendId.CRYPTO_PERP_NATIVE:
        return None, "backtest.slippage_overrides is only supported for --backend crypto_perp_native"
    if strategy_ref_arg is not None or strategy_params_arg is not None:
        if resolved_bid not in (BackendId.NAUTILUS, BackendId.CRYPTO_PERP_NATIVE):
            return None, "--strategy-ref and --strategy-params are only supported for --backend nautilus or --backend crypto_perp_native"
        if strategy_ref_arg is None:
            return None, "--strategy-params requires --strategy-ref"
        if resolved_bid == BackendId.CRYPTO_PERP_NATIVE and "max_abs_weight_deviation" in params.gate_cfg:
            return None, "backtest.gate.max_abs_weight_deviation is not supported for --backend crypto_perp_native with --strategy-ref (I5 target-weight reconciliation is not_applicable)"
        resolved = (
            resolve_crypto_perp_strategy(strategy_ref_arg, strategy_params_arg, allowed_strategy_roots=cfg_allowed_strategy_roots)
            if resolved_bid == BackendId.CRYPTO_PERP_NATIVE
            else resolve_nautilus_strategy(strategy_ref_arg, strategy_params_arg, allowed_strategy_roots=cfg_allowed_strategy_roots)
        )
        return resolved, None
    return None, None


def _run_nautilus_preflight(
    *, cfg_bt: Mapping[str, Any], sig_manifest: DeployArtifactManifest, sig_instruments: Sequence[str],
    resolved_slot: Any, db_ref: str | Path, data_bindings: dict[str, Any] | None,
    initial_capital: float, futures_cfg: FuturesExecutionConfig, explicit_margin_rate: bool, has_margin_override: bool,
    parsed_venue_capitals: Mapping[str, float] | None, rules_tuple: tuple[Path | None, bytes | None, str | None, execution_rules.ExecutionRuleSet | None],
) -> tuple[tuple[Path | None, bytes | None, str | None, execution_rules.ExecutionRuleSet | None], str | None]:
    nautilus_rules_file, nautilus_rules_bytes, nautilus_rules_sha, nautilus_ruleset = rules_tuple
    if Frequency.parse(sig_manifest.frequency).kind == "week":
        return rules_tuple, f"nautilus backend does not support weekly frequency {sig_manifest.frequency!r}"
    if parsed_venue_capitals is not None and not math.isclose(sum(parsed_venue_capitals.values()), initial_capital, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"Sum of venue_capitals ({sum(parsed_venue_capitals.values())}) != initial_capital ({initial_capital})")
    preflight_specs = load_contract_specs(sig_instruments, market_db=db_ref, data_bindings=data_bindings, slot=resolved_slot) if sig_instruments else {}
    _validate_nautilus_specs(sig_instruments, preflight_specs, resolved_slot)
    if parsed_venue_capitals is not None and sig_instruments:
        preflight_venues = sorted({v for cid in sig_instruments if (v := _resolve_contract_venue(cid, preflight_specs.get(cid), resolved_slot))})
        if preflight_venues and set(parsed_venue_capitals) != set(preflight_venues):
            raise ValueError(f"venue_capitals keys ({sorted(parsed_venue_capitals)}) must match job venues ({preflight_venues})")
    if has_margin_override:
        if nautilus_ruleset is None:
            nautilus_rules_file = _resolve_nautilus_rules_file(cfg_bt)
            nautilus_rules_bytes = nautilus_rules_file.read_bytes()
            nautilus_rules_sha = hashlib.sha256(nautilus_rules_bytes).hexdigest()
            nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(nautilus_rules_bytes, suffix=nautilus_rules_file.suffix, label=str(nautilus_rules_file))
        _validate_nautilus_margin_config(futures_cfg, nautilus_ruleset, sig_instruments, slot=resolved_slot, explicit_margin_rate=explicit_margin_rate, contract_specs=preflight_specs)
    return (nautilus_rules_file, nautilus_rules_bytes, nautilus_rules_sha, nautilus_ruleset), None


def _resolve_aux_tables(
    backend_id: BackendId, cfg_bt: Mapping[str, Any], *, db_ref: str | Path, data_bindings: dict[str, Any] | None,
    resolved_strategy: Any, explicit_ruleset: execution_rules.ExecutionRuleSet | None, nautilus_ruleset: execution_rules.ExecutionRuleSet | None,
) -> tuple[Any, str | None]:
    aux_req = cfg_bt.get("aux_tables")
    if backend_id == BackendId.CRYPTO_PERP_NATIVE:
        if resolved_strategy is not None and explicit_ruleset is not None and explicit_ruleset.fill_model.kind != "l2_orderbook":
            return None, f"crypto_perp_native --strategy-ref requires fill_model='l2_orderbook' (orderbook_l2), got {explicit_ruleset.fill_model.kind!r}"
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
    return aux_req, None


def _build_base_run_spec(
    *, backend_id: BackendId, params: _NumericBacktestParams, execution_price_field: str,
    futures_cfg: FuturesExecutionConfig, contract_specs: Mapping[str, ContractSpecRecord], resolved_slot: Any,
) -> dict[str, Any]:
    canonical_specs = {
        cid: {
            "multiplier": spec.multiplier, "expiry_date": spec.expiry_date, "lot_size": spec.lot_size,
            "qty_step": spec.qty_step, "min_qty": spec.min_qty, "min_notional": spec.min_notional,
            **{k: v for k, v in (("instrument_kind", spec.instrument_kind), ("pnl_model", spec.pnl_model), ("venue", spec.venue), ("settlement_currency", spec.settlement_currency), ("product_root", spec.product_root)) if v is not None},
        }
        for cid, spec in sorted(contract_specs.items())
    }
    slot_micro = getattr(resolved_slot, "microstructure", None)
    slot_rules = {
        "slot_id": str(getattr(resolved_slot, "slot_id", "")),
        "slot_config_hash": str(getattr(resolved_slot, "slot_config_hash", "")),
        "exclude_delivery_month": getattr(slot_micro, "exclude_delivery_month", None),
    }
    return {
        "backend": backend_id.value, "initial_capital": params.initial_capital, "book": params.book,
        "fee_rate": params.fee_rate, "slippage_rate": params.slippage_rate, "weight_tolerance": params.weight_tol,
        "execution_price_field": execution_price_field, "futures_execution": asdict(futures_cfg),
        "contract_specs_sha256": _sha256_canonical_json(canonical_specs), "slot_rules": slot_rules,
    }
