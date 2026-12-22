"""Alignment and integrity verifier for targets/signal_export artifacts."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from factor_synthesis.strategy_bundle import BundleArtifactRef, StrategyBundle
from targets._contracts.alignment import AlignmentCheckItem, AlignmentReport
from targets._contracts.bundle_resolution import (
    StrategyBundleSource,
    resolve_verified_bundle_with_dir,
)
from targets._contracts.manifest import (
    DeployArtifactEntry,
    DeployArtifactManifest,
    verify_deploy_manifest,
)
from targets._contracts.normalization import (
    TARGET_ALIGNMENT_MISMATCH,
    TARGET_ARTIFACT_INTEGRITY_FAILED,
    TARGET_BUNDLE_INVALID,
    TARGET_EXECUTION_CONTRACT_UNSUPPORTED,
    TARGET_SIGNAL_SOURCE_MISSING,
    DeployTargetError,
)
from targets.signal_export.schema import (
    DEFAULT_REFERENCE_WEIGHT_ATOL,
    DEFAULT_REFERENCE_WEIGHT_RTOL,
    DEFAULT_REQUIRE_REFERENCE,
    MAX_INT64,
    ORDER_OUTPUT_COLUMNS,
    POSITION_BASE_OUTPUT_COLUMNS,
    POSITION_OPTIONAL_COLUMNS,
    POSITION_OPTIONAL_STRING_COLUMNS,
    POSITION_REQUIRED_COLUMNS,
    SIGNAL_EXPORT_SCHEMA_VERSION_V1,
    SIGNAL_EXPORT_SCHEMA_VERSION_V2,
    SIGNAL_EXPORT_TARGET_ID,
    SIGNAL_POSITION_ARTIFACT_TYPES,
    VALID_ACTIONS,
    VALID_SIDES,
    build_position_jsonl_records,
    compute_normalized_rows_sha256,
    derive_order_action,
    derive_side,
    explicit_position_provenance,
    format_utc_timestamp,
    load_bundle_signal_positions,
    normalize_current_positions,
    normalize_formats,
    normalize_optional_clean_str,
    normalize_target_positions,
    parse_utc_timestamp,
    read_jsonl_records,
    read_parquet_records,
    require_clean_str,
    require_finite_float,
    signal_export_provenance,
    validate_bundle_calendar_hash,
    validate_instruments_for_market_profile,
    validate_market_identity_mapping,
    validate_spread_groups,
    validate_unique_session_per_timestamp,
)
from utils.market_db import MarketDbProfileError, open_market_db
from utils.slots.contracts import resolve_slot_calendar_hash

_ALLOWED_ARTIFACT_TYPES = frozenset(
    {"target_positions_parquet", "target_positions_jsonl", "trade_orders_jsonl"}
)
_PROVENANCE_COLUMNS = frozenset((*POSITION_REQUIRED_COLUMNS, *POSITION_OPTIONAL_COLUMNS))


def _validate_position_rows(
    rows: list[dict[str, Any]],
    *,
    bundle: StrategyBundle,
    source_name: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not rows:
        raise DeployTargetError(
            f"{source_name} must contain at least one position row",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
    expected_base = set(POSITION_BASE_OUTPUT_COLUMNS)
    first_cols = set(rows[0].keys())
    missing_base = expected_base - first_cols
    if missing_base:
        raise DeployTargetError(
            f"{source_name} missing required fields: {sorted(missing_base)}",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
    extra_cols = first_cols - expected_base - set(POSITION_OPTIONAL_COLUMNS)
    if extra_cols:
        raise DeployTargetError(
            f"{source_name} contains unexpected fields: {sorted(extra_cols)}",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
    optional_cols = [col for col in POSITION_OPTIONAL_COLUMNS if col in first_cols]

    normalized_rows: list[dict[str, Any]] = []
    prev_sort_key: tuple[pd.Timestamp, str] | None = None
    seen_keys: set[tuple[pd.Timestamp, str]] = set()

    for idx, raw in enumerate(rows):
        if set(raw.keys()) != first_cols:
            raise DeployTargetError(
                f"{source_name} row {idx} schema does not match header",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
        ts = parse_utc_timestamp(
            raw["timestamp_utc"],
            field_name=f"{source_name}[{idx}].timestamp_utc",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
        session_id = require_clean_str(
            raw["session_id"],
            f"{source_name}[{idx}].session_id",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
        instrument_id = require_clean_str(
            raw["instrument_id"],
            f"{source_name}[{idx}].instrument_id",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
        target_weight = require_finite_float(
            raw["target_weight"],
            f"{source_name}[{idx}].target_weight",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
        side = require_clean_str(
            raw["side"],
            f"{source_name}[{idx}].side",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
        if side not in VALID_SIDES or side != derive_side(target_weight):
            raise DeployTargetError(
                f"{source_name}[{idx}] side {side!r} inconsistent with target_weight {target_weight}",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
        for meta_key, expected_val in (
            ("slot_id", bundle.slot_id),
            ("strategy_id", bundle.strategy_id),
            ("frequency", bundle.frequency),
            ("bundle_hash", bundle.bundle_hash),
        ):
            actual_val = raw[meta_key]
            if actual_val != expected_val:
                raise DeployTargetError(
                    f"{source_name}[{idx}].{meta_key}={actual_val!r} does not match bundle {expected_val!r}",
                    code=TARGET_BUNDLE_INVALID,
                )

        sort_key = (ts, instrument_id)
        if sort_key in seen_keys:
            raise DeployTargetError(
                f"{source_name} contains duplicate key ({format_utc_timestamp(ts)}, {instrument_id!r})",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
        if prev_sort_key is not None and sort_key < prev_sort_key:
            raise DeployTargetError(
                f"{source_name} is not sorted deterministically by (timestamp_utc, instrument_id)",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
        seen_keys.add(sort_key)
        prev_sort_key = sort_key

        clean_row: dict[str, Any] = {
            "timestamp_utc": ts,
            "session_id": session_id,
            "instrument_id": instrument_id,
            "target_weight": target_weight,
            "side": side,
            "slot_id": bundle.slot_id,
            "strategy_id": bundle.strategy_id,
            "frequency": bundle.frequency,
            "bundle_hash": bundle.bundle_hash,
        }
        for opt_col in optional_cols:
            if opt_col == "lot_size":
                val = raw[opt_col]
                if hasattr(val, "item") and not isinstance(val, (bytes, bytearray)):
                    val = val.item()
                if type(val) is not int or val < 1 or val > MAX_INT64:
                    raise DeployTargetError(
                        f"{source_name}[{idx}].lot_size must be an integer in [1, {MAX_INT64}]",
                        code=TARGET_ALIGNMENT_MISMATCH,
                    )
                clean_row[opt_col] = val
            elif opt_col in POSITION_OPTIONAL_STRING_COLUMNS:
                clean_row[opt_col] = normalize_optional_clean_str(
                    raw[opt_col],
                    f"{source_name}[{idx}].{opt_col}",
                    code=TARGET_ALIGNMENT_MISMATCH,
                )
            else:
                num = require_finite_float(
                    raw[opt_col],
                    f"{source_name}[{idx}].{opt_col}",
                    code=TARGET_ALIGNMENT_MISMATCH,
                )
                clean_row[opt_col] = num
        normalized_rows.append(clean_row)

    validate_unique_session_per_timestamp(
        [(row["timestamp_utc"], row["session_id"]) for row in normalized_rows],
        source_name=source_name,
        code=TARGET_ALIGNMENT_MISMATCH,
    )
    if "spread_group_id" in optional_cols or "leg_id" in optional_cols:
        validate_spread_groups(
            normalized_rows,
            source_name=source_name,
            code=TARGET_ALIGNMENT_MISMATCH,
        )
    return normalized_rows, optional_cols


def _compare_parquet_and_jsonl(
    parquet_rows: list[dict[str, Any]],
    parquet_opt_cols: list[str],
    jsonl_rows: list[dict[str, Any]],
    jsonl_opt_cols: list[str],
) -> tuple[bool, float, str]:
    if parquet_opt_cols != jsonl_opt_cols:
        return (
            False,
            float("inf"),
            f"Optional columns differ: parquet={parquet_opt_cols}, jsonl={jsonl_opt_cols}",
        )
    if len(parquet_rows) != len(jsonl_rows):
        return (
            False,
            float("inf"),
            f"Row count mismatch: parquet={len(parquet_rows)}, jsonl={len(jsonl_rows)}",
        )
    max_diff = 0.0
    exact_opt_cols = [
        c for c in parquet_opt_cols if c == "lot_size" or c in POSITION_OPTIONAL_STRING_COLUMNS
    ]
    numeric_cols = ["target_weight", *[c for c in parquet_opt_cols if c not in exact_opt_cols]]
    exact_cols = [
        "timestamp_utc",
        "session_id",
        "instrument_id",
        "side",
        "slot_id",
        "strategy_id",
        "frequency",
        "bundle_hash",
        *exact_opt_cols,
    ]
    for idx, (p_row, j_row) in enumerate(zip(parquet_rows, jsonl_rows)):
        for col in exact_cols:
            if p_row[col] != j_row[col]:
                return (
                    False,
                    float("inf"),
                    f"Row {idx} field {col!r} mismatch: parquet={p_row[col]!r}, jsonl={j_row[col]!r}",
                )
        for col in numeric_cols:
            diff = abs(float(p_row[col]) - float(j_row[col]))
            if diff > max_diff:
                max_diff = diff
            if diff != 0.0:
                return (
                    False,
                    diff,
                    f"Row {idx} numeric field {col!r} differs by {diff}: "
                    f"parquet={p_row[col]!r}, jsonl={j_row[col]!r}",
                )
    return True, max_diff, ""


def _validate_trade_orders(
    order_rows: list[dict[str, Any]],
    position_rows: list[dict[str, Any]],
    *,
    bundle: StrategyBundle,
    initial_positions: Mapping[str, float],
    allow_short: bool,
) -> tuple[bool, str, str]:
    if not order_rows:
        return False, "trade_orders.jsonl must not be empty", TARGET_ALIGNMENT_MISMATCH
    expected_cols = set(ORDER_OUTPUT_COLUMNS)
    state: dict[str, float] = {
        str(k): (0.0 if float(v) == 0.0 else float(v))
        for k, v in initial_positions.items()
    }
    pos_by_ts: dict[pd.Timestamp, dict[str, tuple[str, float]]] = {}
    for row in position_rows:
        pos_by_ts.setdefault(row["timestamp_utc"], {})[row["instrument_id"]] = (
            row["session_id"],
            row["target_weight"],
        )

    parsed_orders_by_ts: dict[pd.Timestamp, dict[str, dict[str, Any]]] = {}
    for idx, raw in enumerate(order_rows):
        if not isinstance(raw, Mapping):
            return (
                False,
                f"trade_orders[{idx}] must be a mapping",
                TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        if set(raw.keys()) != expected_cols:
            return (
                False,
                f"trade_orders[{idx}] schema mismatch: {sorted(raw.keys())}",
                TARGET_ALIGNMENT_MISMATCH,
            )
        try:
            ts = parse_utc_timestamp(
                raw["timestamp_utc"],
                field_name=f"trade_orders[{idx}].timestamp_utc",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
            session_id = require_clean_str(
                raw["session_id"],
                f"trade_orders[{idx}].session_id",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
            instrument_id = require_clean_str(
                raw["instrument_id"],
                f"trade_orders[{idx}].instrument_id",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
            prev_w = require_finite_float(
                raw["prev_weight"],
                f"trade_orders[{idx}].prev_weight",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
            target_w = require_finite_float(
                raw["target_weight"],
                f"trade_orders[{idx}].target_weight",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
            delta_w = require_finite_float(
                raw["delta_weight"],
                f"trade_orders[{idx}].delta_weight",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
            action = require_clean_str(
                raw["action"],
                f"trade_orders[{idx}].action",
                code=TARGET_ALIGNMENT_MISMATCH,
            )
        except DeployTargetError as exc:
            return False, str(exc), exc.code
        for meta_key, expected_val in (
            ("slot_id", bundle.slot_id),
            ("strategy_id", bundle.strategy_id),
            ("bundle_hash", bundle.bundle_hash),
        ):
            if raw[meta_key] != expected_val:
                return (
                    False,
                    f"trade_orders[{idx}].{meta_key} mismatch: {raw[meta_key]!r} != {expected_val!r}",
                    TARGET_BUNDLE_INVALID,
                )

        if not allow_short and (prev_w < 0.0 or target_w < 0.0 or action in ("SHORT", "COVER")):
            return (
                False,
                f"trade_orders[{idx}] violates allow_short=False: prev={prev_w}, target={target_w}, action={action}",
                TARGET_EXECUTION_CONTRACT_UNSUPPORTED,
            )

        expected_delta = target_w - prev_w
        if not math.isfinite(expected_delta):
            return (
                False,
                f"trade_orders[{idx}] target_weight - prev_weight exceeds finite float range",
                TARGET_ALIGNMENT_MISMATCH,
            )
        if expected_delta == 0.0:
            expected_delta = 0.0
        if delta_w != expected_delta:
            return (
                False,
                f"trade_orders[{idx}] delta_weight {delta_w!r} != target_weight - prev_weight ({expected_delta!r})",
                TARGET_ALIGNMENT_MISMATCH,
            )
        expected_action = derive_order_action(prev_w, target_w)
        if action not in VALID_ACTIONS or action != expected_action:
            return (
                False,
                f"trade_orders[{idx}] action {action!r} != expected {expected_action!r}",
                TARGET_ALIGNMENT_MISMATCH,
            )

        ts_bucket = parsed_orders_by_ts.setdefault(ts, {})
        if instrument_id in ts_bucket:
            return (
                False,
                f"trade_orders contains duplicate key ({format_utc_timestamp(ts)}, {instrument_id!r})",
                TARGET_ALIGNMENT_MISMATCH,
            )
        ts_bucket[instrument_id] = {
            "session_id": session_id,
            "prev_weight": prev_w,
            "target_weight": target_w,
        }

    if list(sorted(parsed_orders_by_ts)) != list(sorted(pos_by_ts)):
        return (
            False,
            "trade_orders rebalance timestamps do not match target_positions timestamps",
            TARGET_ALIGNMENT_MISMATCH,
        )

    for ts in sorted(pos_by_ts):
        targets_at_ts = pos_by_ts[ts]
        orders_at_ts = parsed_orders_by_ts[ts]
        expected_session = next(iter(targets_at_ts.values()))[0]
        active_held = {inst for inst, w in state.items() if w != 0.0}
        expected_instruments = set(targets_at_ts) | active_held
        if set(orders_at_ts) != expected_instruments:
            return (
                False,
                f"trade_orders instruments at {format_utc_timestamp(ts)} do not match expected rebalance set",
                TARGET_ALIGNMENT_MISMATCH,
            )
        for inst in sorted(expected_instruments):
            order = orders_at_ts[inst]
            if order["session_id"] != expected_session:
                return (
                    False,
                    f"trade_orders session_id mismatch for {inst!r} at {format_utc_timestamp(ts)}",
                    TARGET_ALIGNMENT_MISMATCH,
                )
            expected_prev = state.get(inst, 0.0)
            if order["prev_weight"] != expected_prev:
                return (
                    False,
                    f"trade_orders prev_weight continuity mismatch for {inst!r} at {format_utc_timestamp(ts)}: "
                    f"expected {expected_prev}, got {order['prev_weight']}",
                    TARGET_ALIGNMENT_MISMATCH,
                )
            expected_target = targets_at_ts[inst][1] if inst in targets_at_ts else 0.0
            if order["target_weight"] != expected_target:
                return (
                    False,
                    f"trade_orders target_weight mismatch for {inst!r} at {format_utc_timestamp(ts)}: "
                    f"expected {expected_target}, got {order['target_weight']}",
                    TARGET_ALIGNMENT_MISMATCH,
                )
            state[inst] = expected_target

    return True, "", ""


class _VerificationStepFailed(Exception):
    """Internal control-flow signal carrying structured failure details for a single step."""

    def __init__(
        self, name: str, reason: str, code: str,
        max_abs_diff: float | None = None, metrics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(reason)
        self.name, self.reason, self.code = name, reason, code
        self.max_abs_diff, self.metrics = max_abs_diff, metrics


def _extract_bundle_hash_hint(bundle: StrategyBundle | StrategyBundleSource | str | Path) -> str:
    bundle_hint = bundle.bundle if isinstance(bundle, StrategyBundleSource) else bundle
    bh = getattr(bundle_hint, "bundle_hash", None) if isinstance(bundle_hint, StrategyBundle) else None
    return bh if isinstance(bh, str) and len(bh) == 64 else ""


def _step_verify_bundle(
    bundle: StrategyBundle | StrategyBundleSource | str | Path, *, bundle_dir: str | Path | None,
) -> tuple[StrategyBundle, Path | None]:
    """Step 1: Load and verify the StrategyBundle fail-closed."""
    try:
        return resolve_verified_bundle_with_dir(bundle, bundle_dir=bundle_dir, require_verified_source=True)
    except DeployTargetError as exc:
        raise _VerificationStepFailed("bundle_valid", str(exc), exc.code) from exc


def _step_verify_manifest_integrity(
    artifact: DeployArtifactManifest | str | Path,
    *, output_dir: str | Path | None, checks: list[AlignmentCheckItem],
) -> tuple[DeployArtifactManifest, Path]:
    """Step 2: Verify deploy manifest schema, hash, containment, and artifact SHA-256s."""
    try:
        manifest = verify_deploy_manifest(artifact, output_dir=output_dir)
    except DeployTargetError as exc:
        raise _VerificationStepFailed("manifest_integrity", str(exc), exc.code) from exc
    checks.append(AlignmentCheckItem(
        name="manifest_integrity", passed=True,
        reason="manifest_hash, path containment, and artifact SHA-256 checksums verified",
    ))
    return manifest, getattr(manifest, "_base_dir")


def _step_verify_bundle_binding(
    manifest: DeployArtifactManifest, verified_bundle: StrategyBundle,
    *, target_id: str, checks: list[AlignmentCheckItem],
) -> None:
    """Step 3: Verify manifest metadata matches StrategyBundle identity fields."""
    mismatches: list[str] = []
    if manifest.target_id != target_id:
        mismatches.append(f"target_id {manifest.target_id!r} != {target_id!r}")
    if manifest.bundle_hash != verified_bundle.bundle_hash:
        mismatches.append(f"bundle_hash {manifest.bundle_hash} != {verified_bundle.bundle_hash}")
    for key in ("slot_id", "frequency", "strategy_id"):
        m_val, b_val = getattr(manifest, key), getattr(verified_bundle, key)
        if m_val != b_val:
            mismatches.append(f"{key} {m_val!r} != {b_val!r}")
    if mismatches:
        raise _VerificationStepFailed("bundle_binding", "; ".join(mismatches), TARGET_BUNDLE_INVALID)
    checks.append(AlignmentCheckItem(
        name="bundle_binding", passed=True,
        reason="bundle_hash, slot_id, frequency, and strategy_id match StrategyBundle",
    ))


def _step_resolve_declared_artifacts(
    manifest: DeployArtifactManifest,
) -> tuple[DeployArtifactEntry | None, DeployArtifactEntry | None, DeployArtifactEntry]:
    """Step 4: Validate manifest artifact types and declared export formats."""
    by_type: dict[str, DeployArtifactEntry] = {}
    for entry in manifest.artifacts:
        if entry.artifact_type not in _ALLOWED_ARTIFACT_TYPES:
            raise _VerificationStepFailed("position_artifacts_present", f"Unsupported artifact_type in manifest: {entry.artifact_type!r}", TARGET_ARTIFACT_INTEGRITY_FAILED)
        if entry.artifact_type in by_type:
            raise _VerificationStepFailed("position_artifacts_present", f"Duplicate artifact_type in manifest: {entry.artifact_type!r}", TARGET_ARTIFACT_INTEGRITY_FAILED)
        by_type[entry.artifact_type] = entry
    parquet_entry, jsonl_entry, orders_entry = by_type.get("target_positions_parquet"), by_type.get("target_positions_jsonl"), by_type.get("trade_orders_jsonl")
    if "formats" not in manifest.metadata:
        raise _VerificationStepFailed("position_artifacts_present", "Manifest metadata missing required 'formats' declaration", TARGET_ARTIFACT_INTEGRITY_FAILED)
    try:
        declared_formats = normalize_formats(manifest.metadata["formats"])
    except DeployTargetError as exc:
        raise _VerificationStepFailed("position_artifacts_present", f"Invalid manifest metadata.formats: {exc}", TARGET_ARTIFACT_INTEGRITY_FAILED) from exc
    declared_pos_types = {f"target_positions_{fmt}" for fmt in declared_formats}
    actual_pos_types = {t for t in ("target_positions_parquet", "target_positions_jsonl") if t in by_type}
    if declared_pos_types != actual_pos_types:
        raise _VerificationStepFailed(
            "position_artifacts_present",
            f"Manifest metadata.formats {list(declared_formats)!r} requires position artifacts {sorted(declared_pos_types)}, found {sorted(actual_pos_types)}",
            TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    if parquet_entry is None and jsonl_entry is None:
        raise _VerificationStepFailed("position_artifacts_present", "Manifest contains neither target_positions_parquet nor target_positions_jsonl", TARGET_ARTIFACT_INTEGRITY_FAILED)
    if orders_entry is None:
        raise _VerificationStepFailed("trade_orders_present", "Manifest missing trade_orders_jsonl artifact", TARGET_ARTIFACT_INTEGRITY_FAILED)
    return parquet_entry, jsonl_entry, orders_entry


def _validate_position_rows_export_contract(rows: list[dict[str, Any]]) -> None:
    """Enforce exporter normalization constraints in L2 so L2 never accepts rows export rejects."""
    try:
        normalize_target_positions(
            [{k: v for k, v in row.items() if k in _PROVENANCE_COLUMNS} for row in rows],
            allow_short=True,
            missing_error_code=TARGET_ALIGNMENT_MISMATCH,
        )
    except DeployTargetError as exc:
        raise _VerificationStepFailed("position_schema", str(exc), TARGET_ALIGNMENT_MISMATCH) from exc


def _step_load_and_validate_positions(
    root: Path, verified_bundle: StrategyBundle,
    parquet_entry: DeployArtifactEntry | None, jsonl_entry: DeployArtifactEntry | None,
    *, checks: list[AlignmentCheckItem],
) -> tuple[list[dict[str, Any]] | None, list[str], list[dict[str, Any]] | None, list[str], list[dict[str, Any]], list[str]]:
    """Step 5: Load exported Parquet/JSONL positions and validate row schemas and ordering."""
    parquet_rows: list[dict[str, Any]] | None = None
    parquet_opt_cols: list[str] = []
    jsonl_rows: list[dict[str, Any]] | None = None
    jsonl_opt_cols: list[str] = []
    try:
        if parquet_entry is not None:
            parquet_rows, parquet_opt_cols = _validate_position_rows(
                read_parquet_records(root / parquet_entry.path, label=parquet_entry.path),
                bundle=verified_bundle, source_name=parquet_entry.path,
            )
        if jsonl_entry is not None:
            jsonl_rows, jsonl_opt_cols = _validate_position_rows(
                read_jsonl_records(root / jsonl_entry.path, label=jsonl_entry.path),
                bundle=verified_bundle, source_name=jsonl_entry.path,
            )
    except DeployTargetError as exc:
        raise _VerificationStepFailed("position_schema", str(exc), exc.code) from exc
    for rows in (parquet_rows, jsonl_rows):
        if rows is not None:
            _validate_position_rows_export_contract(rows)
    checks.append(AlignmentCheckItem(
        name="position_schema", passed=True,
        reason="Exported target position rows satisfy UTC, sort, key uniqueness, session uniqueness, and metadata contracts",
    ))
    canonical_rows = parquet_rows if parquet_rows is not None else jsonl_rows
    canonical_opt_cols = parquet_opt_cols if parquet_rows is not None else jsonl_opt_cols
    assert canonical_rows is not None
    return parquet_rows, parquet_opt_cols, jsonl_rows, jsonl_opt_cols, canonical_rows, canonical_opt_cols


def _step_verify_market_identity(
    manifest: DeployArtifactManifest,
    verified_bundle: StrategyBundle,
    canonical_rows: list[dict[str, Any]],
    *,
    market_db: str | Path | None,
    slot: Any,
    data_bindings: dict[str, Any] | None,
    checks: list[AlignmentCheckItem],
) -> Any:
    """Step 5b: Verify v2 schema_version, market_identity binding, calendar_hash, and instrument_id contract."""
    schema_version = manifest.metadata.get("schema_version", SIGNAL_EXPORT_SCHEMA_VERSION_V1)
    if schema_version not in (SIGNAL_EXPORT_SCHEMA_VERSION_V1, SIGNAL_EXPORT_SCHEMA_VERSION_V2):
        raise _VerificationStepFailed(
            "market_identity",
            f"Unsupported signal_export schema_version: {schema_version!r}",
            TARGET_ARTIFACT_INTEGRITY_FAILED,
        )

    current_cal_hash = None
    if slot is not None:
        try:
            current_cal_hash = resolve_slot_calendar_hash(slot)
            validate_bundle_calendar_hash(
                verified_bundle.calendar_hash, current_cal_hash, code=TARGET_ALIGNMENT_MISMATCH,
            )
        except DeployTargetError as exc:
            raise _VerificationStepFailed("market_identity", str(exc), exc.code) from exc
        except (ValueError, TypeError, AttributeError) as exc:
            raise _VerificationStepFailed(
                "market_identity",
                f"Failed to resolve current slot calendar_hash: {exc}",
                TARGET_ARTIFACT_INTEGRITY_FAILED,
            ) from exc
    if schema_version == SIGNAL_EXPORT_SCHEMA_VERSION_V1:
        return None

    try:
        identity = validate_market_identity_mapping(
            manifest.metadata.get("market_identity"),
            expected_slot_id=verified_bundle.slot_id,
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    except DeployTargetError as exc:
        raise _VerificationStepFailed("market_identity", str(exc), exc.code) from exc

    db_target: str | Path = market_db if market_db is not None else identity["db_id"]
    try:
        with open_market_db(db_target, read_only=True, data_bindings=data_bindings) as (_, profile, _):
            pass
    except (MarketDbProfileError, OSError, ValueError) as exc:
        raise _VerificationStepFailed(
            "market_identity",
            f"market_identity.db_id {identity['db_id']!r} could not be verified read-only: {exc}",
            TARGET_ARTIFACT_INTEGRITY_FAILED,
        ) from exc

    if profile.db_id != identity["db_id"]:
        raise _VerificationStepFailed(
            "market_identity",
            f"market_identity.db_id ({identity['db_id']!r}) != current market_db db_id ({profile.db_id!r})",
            TARGET_ALIGNMENT_MISMATCH,
        )
    if profile.profile_hash != identity["profile_hash"]:
        raise _VerificationStepFailed(
            "market_identity",
            f"market_identity.profile_hash ({identity['profile_hash']}) != current market_db profile_hash ({profile.profile_hash})",
            TARGET_ALIGNMENT_MISMATCH,
        )

    if slot is None:
        raise _VerificationStepFailed(
            "market_identity",
            "v2 verification requires current slot to verify market_identity.calendar_hash",
            TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    slot_id = getattr(slot, "slot_id", None)
    if slot_id != identity["slot_id"]:
        raise _VerificationStepFailed(
            "market_identity",
            f"market_identity.slot_id ({identity['slot_id']!r}) != current slot.slot_id ({slot_id!r})",
            TARGET_ALIGNMENT_MISMATCH,
        )
    slot_profile = getattr(slot, "market_db_profile", None)
    if slot_profile is not None and (
        getattr(slot_profile, "db_id", None) != profile.db_id
        or getattr(slot_profile, "profile_hash", None) != profile.profile_hash
    ):
        raise _VerificationStepFailed(
            "market_identity",
            "slot market_db_profile disagrees with current market_db profile_hash",
            TARGET_ALIGNMENT_MISMATCH,
        )
    if current_cal_hash != identity["calendar_hash"]:
        raise _VerificationStepFailed(
            "market_identity",
            f"market_identity.calendar_hash ({identity['calendar_hash']}) != current slot calendar_hash ({current_cal_hash})",
            TARGET_ALIGNMENT_MISMATCH,
        )

    try:
        validate_instruments_for_market_profile(
            [row["instrument_id"] for row in canonical_rows],
            profile,
            source_name="target_positions",
            code=TARGET_ALIGNMENT_MISMATCH,
        )
    except DeployTargetError as exc:
        raise _VerificationStepFailed("market_identity", str(exc), exc.code) from exc

    checks.append(AlignmentCheckItem(
        name="market_identity",
        passed=True,
        reason=f"signal_export.v2 market_identity verified against read-only market_db {profile.db_id!r}",
    ))
    return profile


def _step_verify_parquet_jsonl_parity(
    parquet_rows: list[dict[str, Any]] | None, parquet_opt_cols: list[str],
    jsonl_rows: list[dict[str, Any]] | None, jsonl_opt_cols: list[str],
    *, checks: list[AlignmentCheckItem],
) -> float | None:
    """Step 6: Verify bit-for-bit parity between Parquet and JSONL target positions when both exist."""
    max_abs_diff: float | None = 0.0
    if parquet_rows is not None and jsonl_rows is not None:
        eq_ok, format_diff, eq_reason = _compare_parquet_and_jsonl(parquet_rows, parquet_opt_cols, jsonl_rows, jsonl_opt_cols)
        max_abs_diff = format_diff if math.isfinite(format_diff) else None
        if not eq_ok:
            raise _VerificationStepFailed("parquet_jsonl_parity", eq_reason, TARGET_ALIGNMENT_MISMATCH, max_abs_diff)
        checks.append(AlignmentCheckItem(
            name="parquet_jsonl_parity", passed=True,
            reason="Parquet and JSONL target positions match bit-for-bit (max_abs_diff == 0.0)",
        ))
    return max_abs_diff


def _step_verify_allow_short(
    verified_bundle: StrategyBundle, manifest: DeployArtifactManifest, canonical_rows: list[dict[str, Any]],
    *, max_abs_diff: float | None, checks: list[AlignmentCheckItem],
) -> bool:
    """Step 7: Enforce execution_profile.allow_short across manifest metadata and position rows."""
    allow_short = bool(verified_bundle.execution_profile["allow_short"])
    if "allow_short" in manifest.metadata and manifest.metadata["allow_short"] is not allow_short:
        raise _VerificationStepFailed(
            "allow_short_constraint",
            f"Manifest metadata.allow_short ({manifest.metadata['allow_short']!r}) disagrees with bundle allow_short ({allow_short!r})",
            TARGET_EXECUTION_CONTRACT_UNSUPPORTED, max_abs_diff,
        )
    if not allow_short:
        neg_rows = [r for r in canonical_rows if r["target_weight"] < 0.0 or r["side"] == "SHORT"]
        if neg_rows:
            sample = neg_rows[0]
            raise _VerificationStepFailed(
                "allow_short_constraint",
                f"Negative weight {sample['target_weight']} for {sample['instrument_id']!r} violates execution_profile.allow_short=False",
                TARGET_EXECUTION_CONTRACT_UNSUPPORTED, max_abs_diff,
            )
    checks.append(AlignmentCheckItem(name="allow_short_constraint", passed=True, reason=f"All positions respect allow_short={allow_short}"))
    return allow_short


def _step_verify_trade_orders_closure(
    root: Path, verified_bundle: StrategyBundle, manifest: DeployArtifactManifest,
    orders_entry: DeployArtifactEntry, canonical_rows: list[dict[str, Any]], canonical_opt_cols: list[str],
    *, allow_short: bool, max_abs_diff: float | None, checks: list[AlignmentCheckItem],
) -> list[dict[str, Any]]:
    """Step 8: Verify trade_orders.jsonl closure, initial_positions, and manifest summary counts."""
    try:
        raw_orders = read_jsonl_records(root / orders_entry.path, label=orders_entry.path)
    except DeployTargetError as exc:
        raise _VerificationStepFailed("trade_orders_closure", str(exc), exc.code, max_abs_diff) from exc
    initial_positions_raw = manifest.metadata.get("initial_positions", {})
    if "initial_positions" in manifest.metadata and not isinstance(initial_positions_raw, Mapping):
        raise _VerificationStepFailed("trade_orders_closure", "Manifest metadata.initial_positions must be a mapping", TARGET_ARTIFACT_INTEGRITY_FAILED, max_abs_diff)
    try:
        initial_positions = normalize_current_positions(initial_positions_raw, allow_short=allow_short)
    except DeployTargetError as exc:
        err_code = TARGET_ARTIFACT_INTEGRITY_FAILED if exc.code == TARGET_BUNDLE_INVALID else exc.code
        raise _VerificationStepFailed("trade_orders_closure", f"Invalid manifest metadata.initial_positions: {exc}", err_code, max_abs_diff) from exc
    orders_ok, orders_reason, orders_code = _validate_trade_orders(
        raw_orders, canonical_rows, bundle=verified_bundle, initial_positions=initial_positions, allow_short=allow_short,
    )
    if not orders_ok:
        raise _VerificationStepFailed("trade_orders_closure", orders_reason, orders_code, max_abs_diff)
    rebalance_timestamps = {row["timestamp_utc"] for row in canonical_rows}
    for meta_key, actual_count in (("row_count", len(canonical_rows)), ("order_count", len(raw_orders)), ("rebalance_count", len(rebalance_timestamps))):
        if meta_key in manifest.metadata:
            meta_val = manifest.metadata[meta_key]
            if type(meta_val) is not int or meta_val != actual_count:
                raise _VerificationStepFailed("trade_orders_closure", f"Manifest metadata.{meta_key} ({meta_val!r}) != actual ({actual_count})", TARGET_ALIGNMENT_MISMATCH, max_abs_diff)
    if "optional_columns" in manifest.metadata:
        opt_cols_meta = manifest.metadata["optional_columns"]
        if isinstance(opt_cols_meta, (str, bytes)) or not isinstance(opt_cols_meta, Sequence) or list(opt_cols_meta) != canonical_opt_cols:
            raise _VerificationStepFailed("trade_orders_closure", f"Manifest metadata.optional_columns ({opt_cols_meta!r}) != actual ({canonical_opt_cols!r})", TARGET_ALIGNMENT_MISMATCH, max_abs_diff)
    checks.append(AlignmentCheckItem(
        name="trade_orders_closure", passed=True,
        reason="All trade orders satisfy delta_weight == target_weight - prev_weight and rebalance state continuity",
    ))
    return raw_orders


def _step_verify_signal_provenance(
    bundle: StrategyBundle, manifest: DeployArtifactManifest,
    position_entry: DeployArtifactEntry,
    signal_refs: Sequence[BundleArtifactRef],
) -> dict[str, Any]:
    source = manifest.metadata.get("signal_source")
    path = manifest.metadata.get("signal_artifact_path")
    original_ref: BundleArtifactRef | DeployArtifactEntry | None = None
    if "signal_source" in manifest.metadata and source not in ("explicit_target_positions", "bundle_artifact"):
        raise _VerificationStepFailed("signal_binding", f"Unsupported manifest metadata.signal_source: {source!r}", TARGET_ARTIFACT_INTEGRITY_FAILED)
    if source == "bundle_artifact":
        if not signal_refs:
            raise _VerificationStepFailed("signal_binding", "Manifest declares bundle_artifact but bundle binds no signal artifact", TARGET_SIGNAL_SOURCE_MISSING)
        if len(signal_refs) != 1 or (path is not None and path != signal_refs[0].path):
            raise _VerificationStepFailed("signal_binding", "Manifest signal_artifact_path does not identify a unique bundle signal artifact", TARGET_BUNDLE_INVALID)
        original_ref = signal_refs[0]
    elif path is not None:
        raise _VerificationStepFailed("signal_binding", "Manifest sets signal_artifact_path without declaring bundle_artifact", TARGET_ARTIFACT_INTEGRITY_FAILED)
    elif source == "explicit_target_positions":
        original_ref = position_entry
    provenance = signal_export_provenance(bundle, source, original_ref)
    recorded = manifest.metadata.get("provenance")
    original = recorded.get("original_target_positions") if isinstance(recorded, Mapping) else None
    if source == "explicit_target_positions" and isinstance(original, Mapping):
        kind = original.get("source")
        if kind in ("explicit_file", "normalized_rows"):
            try:
                provenance["original_target_positions"] = explicit_position_provenance(
                    kind, original.get("sha256"), original.get("path")
                )
            except DeployTargetError as exc:
                raise _VerificationStepFailed("signal_binding", str(exc), exc.code) from exc
    if "provenance" in manifest.metadata and recorded != provenance:
        raise _VerificationStepFailed("signal_binding", "Manifest provenance disagrees with bundle or position artifact identities", TARGET_ARTIFACT_INTEGRITY_FAILED)
    return provenance


def _position_map(rows: list[dict[str, Any]]) -> dict[tuple[pd.Timestamp, str], tuple[str, float]]:
    return {
        (row["timestamp_utc"], row["instrument_id"]): (row["session_id"], row["target_weight"])
        for row in rows
    }


def _compare_positions(
    actual: dict[tuple[pd.Timestamp, str], tuple[str, float]],
    reference: dict[tuple[pd.Timestamp, str], tuple[str, float]],
    *, label: str,
) -> tuple[float, tuple[pd.Timestamp, str] | None]:
    missing = reference.keys() - actual.keys()
    extra = actual.keys() - reference.keys()
    if missing or extra:
        details = []
        if missing:
            ts, instrument = min(missing)
            details.append(f"missing_in_{label}={len(missing)} (first missing position: {instrument!r} at {format_utc_timestamp(ts)})")
        if extra:
            ts, instrument = min(extra)
            details.append(f"extra_in_{label}={len(extra)} (first extra position: {instrument!r} at {format_utc_timestamp(ts)})")
        raise _VerificationStepFailed("reference_positions_alignment", "; ".join(details), TARGET_ALIGNMENT_MISMATCH)
    worst_diff = 0.0
    worst_key = None
    for key in actual:
        act_session, act_weight = actual[key]
        ref_session, ref_weight = reference[key]
        if act_session != ref_session:
            raise _VerificationStepFailed(
                "reference_positions_alignment",
                f"{label} session_id mismatch for {key[1]!r} at {format_utc_timestamp(key[0])}: {act_session!r} vs {ref_session!r}",
                TARGET_ALIGNMENT_MISMATCH,
            )
        diff = abs(act_weight - ref_weight)
        if diff > worst_diff:
            worst_diff, worst_key = diff, key
    return worst_diff, worst_key


def _step_verify_reference_alignment(
    canonical_rows: list[dict[str, Any]], raw_orders: list[dict[str, Any]],
    reference_positions: pd.DataFrame | Sequence[Mapping[str, Any]] | None,
    bound_positions: Sequence[Mapping[str, Any]] | None,
    *, allow_short: bool, max_abs_diff: float | None, checks: list[AlignmentCheckItem],
) -> tuple[float, float]:
    """Compare the two available references before comparing either with the export."""
    references = []
    for rows in (reference_positions, bound_positions):
        if rows is None:
            continue
        try:
            frame = normalize_target_positions(rows, allow_short=allow_short, missing_error_code=TARGET_ALIGNMENT_MISMATCH)
        except DeployTargetError as exc:
            code = TARGET_ALIGNMENT_MISMATCH if exc.code == TARGET_BUNDLE_INVALID else exc.code
            raise _VerificationStepFailed("reference_positions_alignment", str(exc), code, max_abs_diff) from exc
        references.append(_position_map(frame.to_dict(orient="records")))
    if len(references) == 2:
        try:
            diff, key = _compare_positions(*references, label="external reference")
        except _VerificationStepFailed as exc:
            raise _VerificationStepFailed("reference_positions_alignment", f"Reference conflict: {exc.reason}", exc.code) from exc
        if key is not None:
            raise _VerificationStepFailed(
                "reference_positions_alignment",
                f"Reference conflict for {key[1]!r} at {format_utc_timestamp(key[0])}: weight difference {diff:.3e}",
                TARGET_ALIGNMENT_MISMATCH,
            )
    worst_diff, key = _compare_positions(_position_map(canonical_rows), references[0], label="exported")
    if worst_diff > DEFAULT_REFERENCE_WEIGHT_ATOL:
        assert key is not None
        failure_metrics = {"row_count": len(canonical_rows), "order_count": len(raw_orders)}
        finite_diff = math.isfinite(worst_diff)
        if finite_diff:
            failure_metrics["reference_max_abs_diff"] = worst_diff
            max_abs_diff = max(max_abs_diff or 0.0, worst_diff)
        else:
            failure_metrics["reference_max_abs_diff_overflow"] = True
            max_abs_diff = None
        diff_label = f"{worst_diff:.3e}" if finite_diff else "inf (float overflow)"
        raise _VerificationStepFailed(
            "reference_positions_alignment",
            f"Reference weight max_abs_diff={diff_label} exceeds atol={DEFAULT_REFERENCE_WEIGHT_ATOL:g} for {key[1]!r} at {format_utc_timestamp(key[0])}",
            TARGET_ALIGNMENT_MISMATCH, max_abs_diff, failure_metrics,
        )
    checks.append(AlignmentCheckItem(
        name="reference_positions_alignment", passed=True,
        reason=f"Reference weights aligned within rtol={DEFAULT_REFERENCE_WEIGHT_RTOL:g}, atol={DEFAULT_REFERENCE_WEIGHT_ATOL:g} (max_abs_diff={worst_diff:.3e})",
    ))
    return worst_diff, max(max_abs_diff or 0.0, worst_diff)


def verify_signal_export_alignment(
    bundle: StrategyBundle | StrategyBundleSource | str | Path,
    artifact: DeployArtifactManifest | str | Path,
    *,
    reference_positions: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    require_reference: bool = DEFAULT_REQUIRE_REFERENCE,
    output_dir: str | Path | None = None,
    bundle_dir: str | Path | None = None,
    market_db: str | Path | None = None,
    slot: Any = None,
    data_bindings: dict[str, Any] | None = None,
    target_id: str = SIGNAL_EXPORT_TARGET_ID,
) -> AlignmentReport:
    """Verify integrity, artifact legality and available reference positions."""
    checks: list[AlignmentCheckItem] = []
    bundle_hash_for_report = _extract_bundle_hash_hint(bundle)
    levels = {
        name: {"status": "not_executed", "reason": "An earlier verification level did not pass"}
        for name in ("L1", "L2", "L3")
    }
    levels["L4"] = {"status": "not_executed", "reason": "Signal export does not independently replay frozen strategy inputs"}
    metrics: dict[str, Any] = {"verification_levels": levels, "reference_sources": []}
    error_code = ""
    level = "L1"
    try:
        verified_bundle, verified_bundle_dir = _step_verify_bundle(bundle, bundle_dir=bundle_dir)
        bundle_hash_for_report = verified_bundle.bundle_hash
        manifest, root = _step_verify_manifest_integrity(artifact, output_dir=output_dir, checks=checks)
        _step_verify_bundle_binding(manifest, verified_bundle, target_id=target_id, checks=checks)
        parquet_entry, jsonl_entry, orders_entry = _step_resolve_declared_artifacts(manifest)
        position_entry = parquet_entry or jsonl_entry
        assert position_entry is not None
        signal_refs = [
            ref for ref in verified_bundle.model_artifacts if ref.artifact_type in SIGNAL_POSITION_ARTIFACT_TYPES
        ]
        metrics["provenance"] = _step_verify_signal_provenance(
            verified_bundle, manifest, position_entry, signal_refs
        )
        original_prov = metrics["provenance"].get("original_target_positions")
        original_source = original_prov.get("source") if isinstance(original_prov, Mapping) else None
        check_normalized_digest = "provenance" in manifest.metadata and original_source == "normalized_rows"
        if "provenance" not in manifest.metadata:
            l1_reason = "Bundle and deploy manifest bindings and file digests verified; original_target_positions provenance is missing"
        elif original_source == "explicit_file":
            l1_reason = "Bundle and deploy manifest bindings and file digests verified; explicit_file source digest is self-declared and unverified (自声明引用、未复核)"
        elif check_normalized_digest:
            l1_reason = "Bundle and deploy manifest bindings and file digests verified; digest not compared: rows rejected by L2"
        else:
            l1_reason = "Bundle and deploy manifest bindings and file digests verified"
        levels["L1"] = {"status": "executed_passed", "reason": l1_reason}
        level = "L2"
        schema_checks: list[AlignmentCheckItem] = [] if check_normalized_digest else checks
        parquet_rows, parquet_opt_cols, jsonl_rows, jsonl_opt_cols, canonical_rows, canonical_opt_cols = _step_load_and_validate_positions(
            root, verified_bundle, parquet_entry, jsonl_entry, checks=schema_checks,
        )
        if check_normalized_digest:
            actual_sha256 = compute_normalized_rows_sha256(
                build_position_jsonl_records(canonical_rows, canonical_opt_cols)
            )
            expected_sha256 = original_prov["sha256"]
            if actual_sha256 != expected_sha256:
                level = "L1"
                raise _VerificationStepFailed(
                    "signal_binding",
                    f"original_target_positions normalized_rows digest mismatch (来源摘要与产物不符): manifest={expected_sha256}, actual={actual_sha256}",
                    TARGET_ARTIFACT_INTEGRITY_FAILED,
                )
            levels["L1"] = {
                "status": "executed_passed",
                "reason": "Bundle and deploy manifest bindings, file digests, and normalized_rows source digest verified",
            }
            checks.extend(schema_checks)
        market_profile = _step_verify_market_identity(
            manifest,
            verified_bundle,
            canonical_rows,
            market_db=market_db,
            slot=slot,
            data_bindings=data_bindings,
            checks=checks,
        )
        max_abs_diff = _step_verify_parquet_jsonl_parity(parquet_rows, parquet_opt_cols, jsonl_rows, jsonl_opt_cols, checks=checks)
        allow_short = _step_verify_allow_short(verified_bundle, manifest, canonical_rows, max_abs_diff=max_abs_diff, checks=checks)
        raw_orders = _step_verify_trade_orders_closure(
            root, verified_bundle, manifest, orders_entry, canonical_rows, canonical_opt_cols,
            allow_short=allow_short, max_abs_diff=max_abs_diff, checks=checks,
        )
        if market_profile is not None:
            init_keys = list(manifest.metadata.get("initial_positions", {}).keys())
            try:
                validate_instruments_for_market_profile(
                    [*init_keys, *(row["instrument_id"] for row in raw_orders)],
                    market_profile,
                    source_name="trade_orders/initial_positions",
                    code=TARGET_ALIGNMENT_MISMATCH,
                )
            except DeployTargetError as exc:
                raise _VerificationStepFailed("trade_orders_closure", str(exc), exc.code, max_abs_diff) from exc
        levels["L2"] = {"status": "executed_passed", "reason": "Position schema, constraints and order closure verified"}
        metrics.update(
            row_count=len(canonical_rows), order_count=len(raw_orders),
            parquet_checked=parquet_rows is not None, jsonl_checked=jsonl_rows is not None,
        )
        level = "L3"
        sources = metrics["reference_sources"]
        if reference_positions is not None:
            sources.append("external_explicit")
        bound_positions = None
        if signal_refs:
            sources.append("bundle_bound")
            try:
                loaded_signal = load_bundle_signal_positions(verified_bundle, verified_bundle_dir)
            except DeployTargetError as exc:
                raise _VerificationStepFailed("reference_positions_alignment", str(exc), exc.code, max_abs_diff) from exc
            assert loaded_signal is not None
            bound_positions = loaded_signal[0]
        if sources:
            ref_max_diff, max_abs_diff = _step_verify_reference_alignment(
                canonical_rows, raw_orders, reference_positions, bound_positions,
                allow_short=allow_short, max_abs_diff=max_abs_diff, checks=checks,
            )
            metrics["reference_max_abs_diff"] = ref_max_diff
            levels["L3"] = {"status": "executed_passed", "reason": checks[-1].reason}
        else:
            reason = "No reference positions available for comparison"
            levels["L3"] = {"status": "not_executed", "reason": reason}
            levels["L4"]["reason"] = f"{reason}; {levels['L4']['reason']}"
            if require_reference:
                raise _VerificationStepFailed(
                    "reference_positions_alignment", f"{reason} (require_reference=True)",
                    TARGET_SIGNAL_SOURCE_MISSING, max_abs_diff,
                )
    except _VerificationStepFailed as failure:
        skipped = level == "L3" and not metrics["reference_sources"]
        levels[level] = {
            "status": "not_executed" if skipped else "executed_failed", "reason": failure.reason,
        }
        checks.append(AlignmentCheckItem(name=failure.name, passed=False, reason=failure.reason, code=failure.code))
        error_code, max_abs_diff = failure.code, failure.max_abs_diff
        metrics.update(failure.metrics or {})
    return AlignmentReport(
        target_id=target_id, passed=not error_code, bundle_hash=bundle_hash_for_report,
        checks=tuple(checks), metrics=metrics, max_abs_diff=max_abs_diff, error_code=error_code,
    )


__all__ = ["verify_signal_export_alignment"]
