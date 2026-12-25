"""Signal and target-position exporter for targets/signal_export."""
from __future__ import annotations

import math
import os
import stat
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from factor_synthesis.strategy_bundle import (
    MANIFEST_FILENAME,
    StrategyBundle,
)
from utils import file_lock
from utils.market_db.bindings import resolve_market_db_path
from utils.protected_paths import (
    assert_lstat_id, cleanup_flat_dir_by_ids, cleanup_owned_tree_at,
    collect_protected_readonly_paths, ensure_dir_identity_path, expand_db_sidecar_paths,
    is_link_stat, mkdir_temp_at, open_anchored_dir, paths_overlap, pin_directory_path,
    read_file_at, read_regular_file_path, supports_anchored_dir_fd, write_file_at,
    write_file_exclusive_path,
)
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
    DEPLOY_MANIFEST_FILENAME,
    TARGET_ARTIFACT_INTEGRITY_FAILED,
    TARGET_BUNDLE_INVALID,
    TARGET_SIGNAL_SOURCE_MISSING,
    DeployTargetError,
    resolve_path_checked,
    utc_now_iso,
    validate_utc_iso_timestamp,
)
from targets.signal_export.schema import (
    DEFAULT_EXPORT_FORMATS,
    ORDER_OUTPUT_COLUMNS,
    POSITION_BASE_OUTPUT_COLUMNS,
    POSITION_OPTIONAL_COLUMNS,
    SIGNAL_EXPORT_SCHEMA_VERSION_V2,
    SIGNAL_EXPORT_TARGET_ID,
    SIGNAL_POSITION_ARTIFACT_TYPES,
    build_position_jsonl_records,
    check_bundle_compatibility,
    compute_normalized_rows_sha256,
    derive_order_action,
    derive_side,
    explicit_position_provenance,
    format_jsonl,
    format_utc_timestamp,
    load_bundle_signal_positions,
    normalize_current_positions,
    normalize_formats,
    normalize_target_positions,
    read_jsonl_records,
    read_market_identity,
    read_parquet_records,
    signal_export_provenance,
    validate_bundle_calendar_hash,
    validate_instruments_for_market_profile,
)

TARGET_POSITIONS_PARQUET_FILENAME = "target_positions.parquet"
TARGET_POSITIONS_JSONL_FILENAME = "target_positions.jsonl"
TRADE_ORDERS_JSONL_FILENAME = "trade_orders.jsonl"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _validate_managed_destination(
    root: Path,
    rel_name: str,
    *,
    protected: Sequence[Path] = (),
    protected_ids: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset(),
) -> None:
    """Reject managed destination paths that escape output_dir, overlap protected paths, or are non-regular."""
    candidate = root / rel_name
    try:
        st = os.lstat(candidate)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise DeployTargetError(
            f"Failed to inspect destination path {rel_name!r}: {exc}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        ) from exc

    if is_link_stat(st):
        resolved = resolve_path_checked(
            candidate,
            label=f"destination path {rel_name!r}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
        if not resolved.is_relative_to(root):
            raise DeployTargetError(
                f"Destination path {rel_name!r} is a symlink escaping output directory",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        if any(paths_overlap(resolved, prot) for prot in protected):
            raise DeployTargetError(
                f"Destination path {rel_name!r} is a symlink overlapping protected read-only path",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        try:
            target_st = os.stat(resolved)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise DeployTargetError(
                f"Failed to inspect resolved destination path {rel_name!r}: {exc}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ) from exc
        if not stat.S_ISREG(target_st.st_mode) or (target_st.st_dev, target_st.st_ino) in protected_ids:
            raise DeployTargetError(
                f"Destination path {rel_name!r} is a symlink to an unsupported or protected file",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        return

    if stat.S_ISDIR(st.st_mode):
        raise DeployTargetError(
            f"Destination path {rel_name!r} is a directory; expected a regular file",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    if not stat.S_ISREG(st.st_mode):
        raise DeployTargetError(
            f"Destination path {rel_name!r} has unsupported file type",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    if (st.st_dev, st.st_ino) in protected_ids or any(paths_overlap(candidate, prot) for prot in protected):
        raise DeployTargetError(
            f"Destination path {rel_name!r} overlaps protected read-only path",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )


def _collect_protected_bundle_paths(
    bundle: StrategyBundle,
    bundle_dir: Path,
) -> set[Path]:
    """Return resolved paths of the StrategyBundle manifest and all referenced files."""
    protected = {
        resolve_path_checked(
            bundle_dir / MANIFEST_FILENAME,
            label="StrategyBundle manifest",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    }
    for ref in bundle.model_artifacts:
        protected.add(
            resolve_path_checked(
                bundle_dir / ref.path,
                label=f"StrategyBundle artifact {ref.path!r}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        )
    protected.add(
        resolve_path_checked(
            bundle_dir / bundle.backtest_returns.path,
            label="StrategyBundle backtest_returns",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    )
    if bundle.backtest_nav is not None:
        protected.add(
            resolve_path_checked(
                bundle_dir / bundle.backtest_nav.path,
                label="StrategyBundle backtest_nav",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        )
    protected.add(
        resolve_path_checked(
            bundle_dir / bundle.execution_result_ref,
            label="StrategyBundle execution_result_ref",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    )
    return protected


def _ensure_no_bundle_output_overlap(
    bundle: StrategyBundle,
    bundle_dir: Path | None,
    output_root: Path,
    destination_names: Sequence[str],
) -> None:
    """Reject exports whose resolved output paths would overwrite or unlink verified bundle files."""
    if bundle_dir is None:
        return
    protected_paths = _collect_protected_bundle_paths(bundle, bundle_dir)
    for rel_name in destination_names:
        dest = output_root / rel_name
        resolved_dest = resolve_path_checked(
            dest,
            label=f"output destination {rel_name!r}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
        if {dest, resolved_dest} & protected_paths:
            raise DeployTargetError(
                f"output_dir destination {dest} overlaps protected StrategyBundle path",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )


def _build_position_export_frame(
    normalized_positions: pd.DataFrame,
    bundle: StrategyBundle,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    present_optional = [
        col for col in POSITION_OPTIONAL_COLUMNS if col in normalized_positions.columns
    ]
    sides = [derive_side(float(w)) for w in normalized_positions["target_weight"].tolist()]
    export_df = pd.DataFrame(
        {
            "timestamp_utc": normalized_positions["timestamp_utc"],
            "session_id": normalized_positions["session_id"].astype(str),
            "instrument_id": normalized_positions["instrument_id"].astype(str),
            "target_weight": normalized_positions["target_weight"].astype(float),
            "side": sides,
            "slot_id": [bundle.slot_id] * len(normalized_positions),
            "strategy_id": [bundle.strategy_id] * len(normalized_positions),
            "frequency": [bundle.frequency] * len(normalized_positions),
            "bundle_hash": [bundle.bundle_hash] * len(normalized_positions),
        }
    )
    for col in present_optional:
        export_df[col] = normalized_positions[col]

    ordered_cols = [*POSITION_BASE_OUTPUT_COLUMNS, *present_optional]
    export_df = export_df.loc[:, ordered_cols]
    jsonl_records = build_position_jsonl_records(
        export_df.to_dict(orient="records"),
        present_optional,
    )
    return export_df, jsonl_records


def _build_trade_orders(
    normalized_positions: pd.DataFrame,
    bundle: StrategyBundle,
    initial_positions: Mapping[str, float],
) -> tuple[list[dict[str, Any]], int]:
    state: dict[str, float] = dict(initial_positions)
    orders: list[dict[str, Any]] = []
    rebalance_count = 0

    for ts_utc, group in normalized_positions.groupby("timestamp_utc", sort=True):
        rebalance_count += 1
        ts_str = format_utc_timestamp(pd.Timestamp(ts_utc))
        session_id = str(group["session_id"].iloc[0])
        targets_at_ts = {
            str(inst): (0.0 if float(w) == 0.0 else float(w))
            for inst, w in zip(group["instrument_id"], group["target_weight"])
        }
        active_held = {inst for inst, prev_w in state.items() if prev_w != 0.0}
        ordered_instruments = sorted(set(targets_at_ts) | active_held)

        for inst in ordered_instruments:
            prev_w = 0.0 if state.get(inst, 0.0) == 0.0 else float(state.get(inst, 0.0))
            target_w = targets_at_ts.get(inst, 0.0)
            delta_w = target_w - prev_w
            if not math.isfinite(delta_w):
                raise DeployTargetError(
                    f"Order delta_weight for {inst!r} at {ts_str} exceeds finite float range",
                    code=TARGET_BUNDLE_INVALID,
                )
            delta_w = 0.0 if delta_w == 0.0 else delta_w
            action = derive_order_action(prev_w, target_w)
            orders.append(
                {
                    "timestamp_utc": ts_str,
                    "session_id": session_id,
                    "instrument_id": inst,
                    "prev_weight": prev_w,
                    "target_weight": target_w,
                    "delta_weight": delta_w,
                    "action": action,
                    "slot_id": bundle.slot_id,
                    "strategy_id": bundle.strategy_id,
                    "bundle_hash": bundle.bundle_hash,
                }
            )
            state[inst] = target_w

    return orders, rebalance_count


def validate_signal_export_inputs(
    verified_bundle: StrategyBundle,
    *,
    verified_dir: Path,
    target_positions: pd.DataFrame | Sequence[Mapping[str, Any]] | str | Path | None = None,
    current_positions: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    market_db: str | Path | None = None,
    slot: Any = None,
    data_bindings: dict[str, Any] | None = None,
    require_positions: bool = True,
) -> dict[str, Any]:
    """Read-only validation of signal_export positions, market identity, calendar hash, and instruments."""
    allow_short = bool(verified_bundle.execution_profile["allow_short"])
    signal_source_kind = "explicit_target_positions"
    signal_artifact_path: str | None = None
    explicit_ref = None
    explicit_positions_path: Path | None = None
    if isinstance(target_positions, (str, Path)):
        input_path = Path(target_positions).expanduser()
        explicit_positions_path = input_path
        suffix = input_path.suffix.lower()
        if suffix not in (".jsonl", ".parquet"):
            raise ValueError("Position file must have a .parquet or .jsonl suffix")
        try:
            raw_bytes = input_path.read_bytes()
        except OSError as exc:
            raise DeployTargetError(f"Failed to read {input_path.name}: {exc}", code=TARGET_ARTIFACT_INTEGRITY_FAILED) from exc
        explicit_ref = explicit_position_provenance("explicit_file", sha256(raw_bytes).hexdigest(), input_path.name)
        raw_positions = (
            read_jsonl_records(raw_bytes, label=input_path.name) if suffix == ".jsonl"
            else read_parquet_records(BytesIO(raw_bytes), label=input_path.name)
        )
        del raw_bytes
    else:
        raw_positions = target_positions
    if raw_positions is None:
        loaded_bundle_signal = load_bundle_signal_positions(verified_bundle, verified_dir)
        if loaded_bundle_signal is not None:
            raw_positions, signal_artifact_path = loaded_bundle_signal
            signal_source_kind = "bundle_artifact"

    if (market_db is None) != (slot is None):
        raise DeployTargetError(
            "Both market_db and slot are required to export signal_export.v2 market_identity",
            code=TARGET_BUNDLE_INVALID,
        )
    market_identity: dict[str, str] | None = None
    market_profile = None
    resolved_market_db: Path | None = None
    if market_db is not None:
        market_identity, market_profile = read_market_identity(
            market_db,
            slot,
            expected_slot_id=verified_bundle.slot_id,
            data_bindings=data_bindings,
            code=TARGET_BUNDLE_INVALID,
        )
        validate_bundle_calendar_hash(
            verified_bundle.calendar_hash, market_identity["calendar_hash"], code=TARGET_BUNDLE_INVALID,
        )
        resolved_market_db = resolve_market_db_path(market_db, data_bindings=data_bindings)

    norm_positions = (
        normalize_target_positions(
            raw_positions,
            allow_short=allow_short,
            missing_error_code=TARGET_SIGNAL_SOURCE_MISSING,
        )
        if (require_positions or raw_positions is not None)
        else None
    )
    initial_positions = normalize_current_positions(
        current_positions,
        allow_short=allow_short,
    )
    if market_profile is not None and (norm_positions is not None or initial_positions):
        pos_insts = norm_positions["instrument_id"].tolist() if norm_positions is not None else []
        validate_instruments_for_market_profile(
            [*pos_insts, *initial_positions.keys()],
            market_profile,
            source_name="target_positions/initial_positions",
            code=TARGET_BUNDLE_INVALID,
        )
    return {
        "allow_short": allow_short,
        "signal_source_kind": signal_source_kind,
        "signal_artifact_path": signal_artifact_path,
        "explicit_ref": explicit_ref,
        "explicit_positions_path": explicit_positions_path,
        "market_identity": market_identity,
        "market_profile": market_profile,
        "resolved_market_db": resolved_market_db,
        "norm_positions": norm_positions,
        "initial_positions": initial_positions,
    }


def export_signal_artifacts(
    bundle: StrategyBundle | StrategyBundleSource | str | Path,
    output_dir: str | Path,
    *,
    target_positions: pd.DataFrame | Sequence[Mapping[str, Any]] | str | Path | None = None,
    current_positions: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    bundle_dir: str | Path | None = None,
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
    created_at_utc: str | None = None,
    market_db: str | Path | None = None,
    slot: Any = None,
    data_bindings: dict[str, Any] | None = None,
    target_id: str = SIGNAL_EXPORT_TARGET_ID,
) -> DeployArtifactManifest:
    """Validate StrategyBundle + signal positions and export standardized artifacts transactionally.

    When ``target_positions`` is omitted, resolves a directory-bound signal artifact
    (``BundleArtifactRef`` with ``artifact_type`` in ``{"target_positions",
    "target_positions_parquet", "target_positions_jsonl"}`` inside
    ``StrategyBundle.model_artifacts``) from the verified ``bundle_dir``.
    A JSONL or Parquet path records the source bytes' digest and basename.
    """
    verified_bundle, verified_dir = resolve_verified_bundle_with_dir(
        bundle,
        bundle_dir=bundle_dir,
        require_verified_source=True,
    )
    compat = check_bundle_compatibility(
        verified_bundle,
        bundle_dir=verified_dir,
        target_id=target_id,
    )
    if not compat.compatible:
        first_issue = compat.issues[0]
        raise DeployTargetError(
            first_issue.message,
            code=first_issue.code,
        )

    timestamp_str = (
        validate_utc_iso_timestamp(created_at_utc, "created_at_utc")
        if created_at_utc is not None
        else utc_now_iso()
    )
    norm_formats = normalize_formats(formats)
    validated = validate_signal_export_inputs(
        verified_bundle,
        verified_dir=verified_dir,
        target_positions=target_positions,
        current_positions=current_positions,
        market_db=market_db,
        slot=slot,
        data_bindings=data_bindings,
        require_positions=True,
    )
    allow_short = validated["allow_short"]
    signal_source_kind = validated["signal_source_kind"]
    signal_artifact_path = validated["signal_artifact_path"]
    explicit_ref = validated["explicit_ref"]
    explicit_positions_path = validated["explicit_positions_path"]
    market_identity = validated["market_identity"]
    resolved_market_db = validated["resolved_market_db"]
    norm_positions = validated["norm_positions"]
    initial_positions = validated["initial_positions"]

    export_df, jsonl_position_records = _build_position_export_frame(
        norm_positions, verified_bundle
    )
    if signal_artifact_path is None and explicit_ref is None:
        explicit_ref = explicit_position_provenance(
            "normalized_rows",
            compute_normalized_rows_sha256(jsonl_position_records),
        )
    trade_orders, rebalance_count = _build_trade_orders(
        norm_positions, verified_bundle, initial_positions
    )

    extra_readonly: list[str | Path] = []
    if explicit_positions_path is not None:
        extra_readonly.append(explicit_positions_path)
    if isinstance(slot, (str, Path)) and str(slot).strip() not in ("", "jq_ashare_local"):
        slot_cand = Path(slot).expanduser()
        if slot_cand.exists() or slot_cand.is_symlink():
            extra_readonly.append(slot_cand)
    if resolved_market_db is not None:
        extra_readonly.extend(expand_db_sidecar_paths(resolved_market_db))
    bundle_protected = (
        tuple(_collect_protected_bundle_paths(verified_bundle, verified_dir))
        if verified_dir is not None
        else ()
    )
    try:
        protected = collect_protected_readonly_paths(
            repo_root=_REPO_ROOT,
            data_bindings=data_bindings,
            extra_readonly=extra_readonly,
            include_env=True,
            include_env_bindings=True,
        )
        managed_protected = tuple(dict.fromkeys((*protected, *bundle_protected)))
        protected_ids: set[tuple[int, int]] = set()
        for prot in managed_protected:
            try:
                pst = os.stat(prot)
                protected_ids.add((pst.st_dev, pst.st_ino))
            except FileNotFoundError:
                pass
    except (OSError, ValueError) as exc:
        raise DeployTargetError(str(exc), code=TARGET_ARTIFACT_INTEGRITY_FAILED) from exc

    managed_names = (
        TARGET_POSITIONS_PARQUET_FILENAME,
        TARGET_POSITIONS_JSONL_FILENAME,
        TRADE_ORDERS_JSONL_FILENAME,
        DEPLOY_MANIFEST_FILENAME,
    )
    lock_filename = f".{target_id}.lock"

    use_dir_fd = supports_anchored_dir_fd()
    root_stack = ExitStack()
    _noop = lambda: None
    verify_root: Any = _noop
    root_fd: int | None = None
    try:
        if use_dir_fd:
            root_fd, root, root_id = root_stack.enter_context(open_anchored_dir(output_dir, protected=protected, label="output_dir", create=True))
        else:
            root, root_id = ensure_dir_identity_path(output_dir, protected=protected, label="output_dir", create=True)
            _, verify_root = root_stack.enter_context(pin_directory_path(root, root_id, label="output_dir", protected_ids=protected_ids))
    except (OSError, ValueError) as exc:
        root_stack.close()
        raise DeployTargetError(str(exc), code=TARGET_ARTIFACT_INTEGRITY_FAILED) from exc
    lock_path = root / lock_filename
    try:
        _ensure_no_bundle_output_overlap(verified_bundle, verified_dir, root, (*managed_names, lock_filename))
        for rel_name in managed_names:
            _validate_managed_destination(root, rel_name, protected=managed_protected, protected_ids=protected_ids)
        try:
            lst = os.stat(lock_filename, dir_fd=root_fd, follow_symlinks=False) if root_fd is not None else os.lstat(lock_path)
            if is_link_stat(lst) or not stat.S_ISREG(lst.st_mode) or (lst.st_dev, lst.st_ino) in protected_ids or any(paths_overlap(lock_path, prot) for prot in managed_protected):
                raise DeployTargetError(f"Destination path {lock_filename!r} must not be a symlink, protected, or non-regular file", code=TARGET_ARTIFACT_INTEGRITY_FAILED)
        except FileNotFoundError:
            pass
        open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        lock_fd = os.open(lock_filename, open_flags, 0o600, dir_fd=root_fd) if root_fd is not None else os.open(lock_path, open_flags, 0o600)
        if root_fd is None:
            try:
                fst = os.fstat(lock_fd)
                if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) in protected_ids:
                    raise DeployTargetError(f"Destination path {lock_filename!r} is not a safe regular file", code=TARGET_ARTIFACT_INTEGRITY_FAILED)
                verify_root()
            except (DeployTargetError, OSError, ValueError):
                os.close(lock_fd); raise
    except (DeployTargetError, OSError, ValueError) as exc:
        root_stack.close()
        if isinstance(exc, DeployTargetError):
            raise
        raise DeployTargetError(f"Failed to open export lock file {lock_path}: {exc}", code=TARGET_ARTIFACT_INTEGRITY_FAILED) from exc

    def _write_entry(
        dir_path: Path, dir_fd: int | None, rel_name: str, data: bytes,
        *, mode: int, exact_mode: bool = False, id_registry: dict[str, tuple[int, int]] | None = None,
        verify_dir: Any = _noop,
    ) -> None:
        if dir_fd is not None:
            fid = write_file_at(dir_fd, rel_name, data, mode=mode, exact_mode=exact_mode, label=rel_name)
        else:
            verify_root(); verify_dir()
            fid = write_file_exclusive_path(dir_path / rel_name, data, mode=mode, exact_mode=exact_mode)
            if id_registry is not None:
                id_registry[rel_name] = fid
            verify_dir()
            assert_lstat_id(dir_path / rel_name, fid, is_dir=False, label=rel_name, protected_ids=protected_ids)
        if id_registry is not None:
            id_registry[rel_name] = fid

    def _unlink_root(rel_name: str) -> None:
        if root_fd is not None:
            if (os.fstat(root_fd).st_dev, os.fstat(root_fd).st_ino) != root_id:
                raise OSError(f"output_dir identity drifted before unlink: {root}")
            os.unlink(rel_name, dir_fd=root_fd)
        else:
            verify_root()
            os.unlink(root / rel_name)

    locked = False
    try:
        try:
            file_lock.flock(lock_fd, file_lock.LOCK_EX | file_lock.LOCK_NB)
            locked = True
        except OSError as exc:
            raise DeployTargetError(
                f"Concurrent export already in progress for output_dir: {root}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ) from exc

        for rel_name in managed_names:
            _validate_managed_destination(root, rel_name, protected=managed_protected, protected_ids=protected_ids)

        stage_name = stage_fd = stage_id = backup_name = backup_fd = backup_id = stage_dir = backup_dir = None
        stage_pin_stack, backup_pin_stack = ExitStack(), ExitStack()
        verify_stage = verify_backup = _noop
        preserve_backup, backed_up_symlinks = False, set()
        stage_file_ids: dict[str, tuple[int, int]] = {}
        backup_file_ids: dict[str, tuple[int, int]] = {}
        backup_sym_ids: dict[str, tuple[int, int]] = {}
        try:
            if root_fd is not None:
                stage_name, stage_fd, stage_id = mkdir_temp_at(root_fd, f".{target_id}_stage_", label="signal_export_stage")
                stage_dir = root / stage_name
            else:
                verify_root()
                stage_dir = Path(tempfile.mkdtemp(prefix=f".{target_id}_stage_", dir=root))
                verify_root()
                stage_id = assert_lstat_id(stage_dir, is_dir=True, label="signal_export_stage", protected_ids=protected_ids)
                stage_name = stage_dir.name
                _, verify_stage = stage_pin_stack.enter_context(pin_directory_path(stage_dir, stage_id, label="signal_export_stage", protected_ids=protected_ids))
            artifact_entries: list[DeployArtifactEntry] = []

            def _stage_bytes(rel_name: str, data: bytes, artifact_type: str) -> None:
                assert stage_dir is not None
                _write_entry(
                    stage_dir, stage_fd, rel_name, data, mode=0o644,
                    id_registry=stage_file_ids, verify_dir=verify_stage,
                )
                artifact_entries.append(DeployArtifactEntry(path=rel_name, sha256=sha256(data).hexdigest(), artifact_type=artifact_type, size_bytes=len(data)))

            if "parquet" in norm_formats:
                parquet_buf = BytesIO()
                export_df.to_parquet(parquet_buf, index=False)
                _stage_bytes(TARGET_POSITIONS_PARQUET_FILENAME, parquet_buf.getvalue(), "target_positions_parquet")

            if "jsonl" in norm_formats:
                pos_cols = [
                    *POSITION_BASE_OUTPUT_COLUMNS,
                    *(c for c in POSITION_OPTIONAL_COLUMNS if c in export_df.columns),
                ]
                _stage_bytes(TARGET_POSITIONS_JSONL_FILENAME, format_jsonl(jsonl_position_records, pos_cols).encode("utf-8"), "target_positions_jsonl")

            _stage_bytes(TRADE_ORDERS_JSONL_FILENAME, format_jsonl(trade_orders, ORDER_OUTPUT_COLUMNS).encode("utf-8"), "trade_orders_jsonl")

            metadata: dict[str, Any] = {
                "formats": list(norm_formats),
                "row_count": int(len(export_df)),
                "order_count": int(len(trade_orders)),
                "rebalance_count": int(rebalance_count),
                "allow_short": allow_short,
                "initial_positions": initial_positions,
                "optional_columns": [
                    col for col in POSITION_OPTIONAL_COLUMNS if col in export_df.columns
                ],
                "signal_source": signal_source_kind,
            }
            source_ref = None
            if signal_artifact_path is not None:
                metadata["signal_artifact_path"] = signal_artifact_path
                source_ref = next(
                    ref for ref in verified_bundle.model_artifacts
                    if ref.artifact_type in SIGNAL_POSITION_ARTIFACT_TYPES and ref.path == signal_artifact_path
                )
            provenance = signal_export_provenance(verified_bundle, signal_source_kind, source_ref)
            if explicit_ref is not None:
                provenance["original_target_positions"] = explicit_ref
            metadata["provenance"] = provenance
            if market_identity is not None:
                metadata["schema_version"] = SIGNAL_EXPORT_SCHEMA_VERSION_V2
                metadata["market_identity"] = market_identity

            manifest = DeployArtifactManifest(
                target_id=target_id,
                strategy_id=verified_bundle.strategy_id,
                bundle_hash=verified_bundle.bundle_hash,
                slot_id=verified_bundle.slot_id,
                frequency=verified_bundle.frequency,
                created_at_utc=timestamp_str,
                artifacts=tuple(artifact_entries),
                metadata=metadata,
            )
            _write_entry(
                stage_dir, stage_fd, DEPLOY_MANIFEST_FILENAME, manifest.to_json().encode("utf-8"),
                mode=0o600, exact_mode=True, id_registry=stage_file_ids, verify_dir=verify_stage,
            )

            publish_names = [entry.path for entry in manifest.artifacts] + [DEPLOY_MANIFEST_FILENAME]
            if root_fd is not None:
                backup_name, backup_fd, backup_id = mkdir_temp_at(root_fd, f".{target_id}_backup_", label="signal_export_backup")
                backup_dir = root / backup_name
            else:
                verify_root()
                backup_dir = Path(tempfile.mkdtemp(prefix=f".{target_id}_backup_", dir=root))
                verify_root()
                backup_id = assert_lstat_id(backup_dir, is_dir=True, label="signal_export_backup", protected_ids=protected_ids)
                backup_name = backup_dir.name
                _, verify_backup = backup_pin_stack.enter_context(pin_directory_path(backup_dir, backup_id, label="signal_export_backup", protected_ids=protected_ids))
            backed_up: list[str] = []
            for rel_name in managed_names:
                try:
                    st = os.stat(rel_name, dir_fd=root_fd, follow_symlinks=False) if root_fd is not None else os.lstat(root / rel_name)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    if root_fd is not None and backup_fd is not None:
                        os.symlink(os.readlink(rel_name, dir_fd=root_fd), rel_name, dir_fd=backup_fd)
                    else:
                        verify_root(); verify_backup()
                        os.symlink(os.readlink(root / rel_name), backup_dir / rel_name)
                        verify_backup()
                        lst = os.lstat(backup_dir / rel_name)
                        if not stat.S_ISLNK(lst.st_mode):
                            raise ValueError(f"Backup symlink identity check failed: {rel_name!r}")
                        backup_sym_ids[rel_name] = (lst.st_dev, lst.st_ino)
                    backed_up_symlinks.add(rel_name)
                elif stat.S_ISREG(st.st_mode):
                    raw_existing = read_file_at(root_fd, rel_name, protected=managed_protected, label=rel_name) if root_fd is not None else read_regular_file_path(root / rel_name, protected=managed_protected, label=rel_name)
                    _write_entry(backup_dir, backup_fd, rel_name, raw_existing, mode=stat.S_IMODE(st.st_mode), exact_mode=True, id_registry=backup_file_ids, verify_dir=verify_backup)
                else:
                    raise ValueError(f"Refusing to back up non-regular managed entry: {rel_name!r}")
                backed_up.append(rel_name)

            def _replace_pinned(
                src_dir: Path, src_fd: int | None, rel_name: str, src_dir_id: tuple[int, int] | None,
                *, verify_src: Any = _noop,
                src_reg_ids: Mapping[str, tuple[int, int]] | None = None,
                src_sym_ids: Mapping[str, tuple[int, int]] | None = None,
                on_replaced: Any = None,
            ) -> None:
                if root_fd is not None and src_fd is not None:
                    if (os.fstat(root_fd).st_dev, os.fstat(root_fd).st_ino) != root_id:
                        raise OSError(f"output_dir identity drifted before publish: {root}")
                    if src_dir_id is not None and (os.fstat(src_fd).st_dev, os.fstat(src_fd).st_ino) != src_dir_id:
                        raise OSError(f"staging directory identity drifted before publish: {src_dir}")
                    os.replace(rel_name, rel_name, src_dir_fd=src_fd, dst_dir_fd=root_fd)
                    if on_replaced is not None:
                        on_replaced()
                    return
                verify_root(); verify_src()
                assert_lstat_id(root, root_id, is_dir=True, label="output_dir", protected_ids=protected_ids)
                if src_dir_id is not None:
                    assert_lstat_id(src_dir, src_dir_id, is_dir=True, label=src_dir.name, protected_ids=protected_ids)
                src_path = src_dir / rel_name
                if src_reg_ids is not None and rel_name in src_reg_ids:
                    assert_lstat_id(src_path, src_reg_ids[rel_name], is_dir=False, label=rel_name, protected_ids=protected_ids)
                elif src_sym_ids is not None and rel_name in src_sym_ids:
                    slst = os.lstat(src_path)
                    if not stat.S_ISLNK(slst.st_mode) or (slst.st_dev, slst.st_ino) != src_sym_ids[rel_name]:
                        raise ValueError(f"backup symlink identity drifted before restore: {rel_name!r}")
                os.replace(src_path, root / rel_name)
                if on_replaced is not None:
                    on_replaced()
                verify_root(); verify_src()

            modified_names: list[str] = []
            try:
                for rel_name in publish_names:
                    _replace_pinned(
                        stage_dir, stage_fd, rel_name, stage_id,
                        verify_src=verify_stage, src_reg_ids=stage_file_ids,
                        on_replaced=lambda name=rel_name: modified_names.append(name),
                    )
                for stale_name in (TARGET_POSITIONS_PARQUET_FILENAME, TARGET_POSITIONS_JSONL_FILENAME):
                    if stale_name not in publish_names:
                        try:
                            _unlink_root(stale_name)
                            modified_names.append(stale_name)
                        except FileNotFoundError:
                            pass
                verified_manifest = verify_deploy_manifest(root)
            except Exception as exc:
                rollback_errors: list[str] = []
                for rel_name in dict.fromkeys(modified_names):
                    try:
                        if rel_name in backed_up:
                            try:
                                _replace_pinned(
                                    backup_dir, backup_fd, rel_name, backup_id,
                                    verify_src=verify_backup, src_reg_ids=backup_file_ids, src_sym_ids=backup_sym_ids,
                                )
                            except FileNotFoundError:
                                pass
                        else:
                            try:
                                _unlink_root(rel_name)
                            except FileNotFoundError:
                                pass
                    except Exception as rb_exc:
                        rollback_errors.append(f"{rel_name}: {rb_exc}")
                        if rel_name == DEPLOY_MANIFEST_FILENAME:
                            # Never leave an unverified failed manifest readable on disk when restoring the prior one fails.
                            try:
                                _unlink_root(DEPLOY_MANIFEST_FILENAME)
                            except Exception as unlink_exc:
                                rollback_errors.append(
                                    f"{DEPLOY_MANIFEST_FILENAME} withdraw: {unlink_exc}"
                                )
                try:
                    has_backup = bool(os.listdir(backup_fd)) if backup_fd is not None else (backup_dir is not None and any(backup_dir.iterdir()))
                except OSError:
                    has_backup = backup_dir is not None
                if rollback_errors and has_backup:
                    preserve_backup = True
                rb_summary = "; ".join(rollback_errors)
                if preserve_backup:
                    rb_summary = f"{rb_summary}; preserved backup at {backup_dir}"
                if isinstance(exc, DeployTargetError):
                    if rollback_errors:
                        raise DeployTargetError(
                            f"{exc}; rollback errors: {rb_summary}",
                            code=exc.code,
                        ) from exc
                    raise
                detail = f"Failed to publish deployment artifacts atomically: {exc}"
                if rollback_errors:
                    detail += f" (rollback errors: {rb_summary})"
                raise DeployTargetError(
                    detail,
                    code=TARGET_ARTIFACT_INTEGRITY_FAILED,
                ) from exc

            object.__setattr__(verified_manifest, "_base_dir", root)
            return verified_manifest
        except DeployTargetError:
            raise
        except (OSError, ValueError) as exc:
            raise DeployTargetError(f"Failed to stage deployment artifacts safely: {exc}", code=TARGET_ARTIFACT_INTEGRITY_FAILED) from exc
        finally:
            managed_set = frozenset(managed_names)
            if root_fd is not None and backup_fd is not None and not preserve_backup:
                for sym_name in backed_up_symlinks:
                    try:
                        if stat.S_ISLNK(os.stat(sym_name, dir_fd=backup_fd, follow_symlinks=False).st_mode):
                            os.unlink(sym_name, dir_fd=backup_fd)
                    except OSError:
                        pass
            for fd, dir_id, name, dpath, reg_ids, sym_ids, keep, lbl, pin_stack in (
                (stage_fd, stage_id, stage_name, stage_dir, stage_file_ids, {}, False, "signal_export_stage", stage_pin_stack),
                (backup_fd, backup_id, backup_name, backup_dir, backup_file_ids, backup_sym_ids, preserve_backup, "signal_export_backup", backup_pin_stack),
            ):
                try:
                    pin_stack.close()
                    if name is not None and not keep:
                        if root_fd is not None:
                            try:
                                cleanup_owned_tree_at(root_fd, name, allowed_relpaths=managed_set, protected=managed_protected, label=lbl, child_fd=fd, expected_id=dir_id)
                            except ValueError:
                                pass
                        elif dpath is not None and dir_id is not None:
                            try:
                                verify_root()
                                cleanup_flat_dir_by_ids(dpath, expected_dir_id=dir_id, owned_reg_ids=reg_ids, owned_sym_ids=sym_ids)
                            except (OSError, ValueError):
                                pass
                finally:
                    if fd is not None:
                        os.close(fd)
    finally:
        if locked:
            try:
                file_lock.flock(lock_fd, file_lock.LOCK_UN)
            except OSError:
                pass
        os.close(lock_fd)
        root_stack.close()


__all__ = [
    "TARGET_POSITIONS_JSONL_FILENAME",
    "TARGET_POSITIONS_PARQUET_FILENAME",
    "TRADE_ORDERS_JSONL_FILENAME",
    "export_signal_artifacts",
]
