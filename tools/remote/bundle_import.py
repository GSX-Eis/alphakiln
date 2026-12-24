"""Result bundle verification and idempotent local import/replay."""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
import hmac
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Any, Iterator, Literal

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tools.remote.backend import ensure_remote_enabled
from tools.remote.contracts import (
    BundleImporter, BundleVerificationError, BundleVerificationResult, ContractValidationError,
    JobSpec, PathMappingError, ResultBundle, SCHEMA_VERSION, validate_relative_path,
)
from tools.remote.manifest import (
    atomic_write_bytes, atomic_write_json, canonical_json_bytes, read_result_bundle, sha256_file,
)
from tools.remote.path_mapper import PLACEHOLDER_OUTPUT, PLACEHOLDER_WORKSPACE, RemotePathMapper
from utils.contracts.execution_record import (
    RECORD_METADATA_FILENAME, RetiredExecutionRecordError, read_execution_record,
)

_UNSET: Any = object()
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_TABULAR_SUFFIXES = frozenset({".parquet", ".csv"})
_SUPPORTED_TEMPORAL_SUFFIXES = frozenset({".parquet", ".csv", ".json"})
_STANDARD_WORKER_LOG_RELPATHS = frozenset({"logs/stdout.log", "logs/stderr.log"})
_DATE_FIELDS = frozenset({
    "date", "trade_date", "session_date", "session_id", "timestamp_utc", "datetime", "timestamp",
    "available_at_utc", "as_of_utc", "effective_date", "pub_date", "ann_date", "available_at",
    "publish_date", "report_date", "max_date", "observed_max_date", "max_observed_date", "feature_end", "end_date",
})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_bundle_id(bundle_id: str) -> str:
    if not isinstance(bundle_id, str) or bundle_id in (".", "..") or not _SAFE_ID_RE.fullmatch(bundle_id):
        raise BundleVerificationError(f"Unsafe bundle_id rejected: {bundle_id!r}")
    return bundle_id


def _resolve_bundle_manifest(bundle_dir: Path) -> Path:
    for name in ("bundle.json", "result_bundle.json"):
        if (cand := bundle_dir / name).exists():
            return cand
    raise BundleVerificationError(f"Missing bundle.json or result_bundle.json in {bundle_dir}")


def _parse_iso_date(raw: Any, label: str) -> date:
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    try:
        if isinstance(raw, (datetime, pd.Timestamp)) or (isinstance(raw, str) and raw.strip()):
            ts = pd.Timestamp(raw.strip() if isinstance(raw, str) else raw)
            if not pd.isna(ts):
                return ts.date()
    except Exception:
        pass
    raise BundleVerificationError(f"Invalid date value in {label}: {raw!r}")


def _check_date_bound(raw: Any, max_allowed: date, tag: str, label: str, errors: list[str]) -> bool:
    try:
        d = _parse_iso_date(raw, label)
    except BundleVerificationError as exc:
        errors.append(f"invalid_date:{exc}")
        return False
    if d > max_allowed:
        errors.append(f"{tag}:{label}:{d.isoformat()}>{max_allowed.isoformat()}")
        return False
    return True


def _check_json_temporal_value(
    val: Any, *, max_allowed: date, errors: list[str], source: str, key: str,
    extra_keys: frozenset[str], matched_keys: set[str] | None,
) -> int:
    label = f"{source}:{key}"
    if val is None:
        errors.append(f"invalid_date:{label}:null")
        return 0
    if isinstance(val, list):
        if not val:
            errors.append(f"invalid_date:{label}:empty_list")
            return 0
        count = 0
        for item in val:
            if isinstance(item, Mapping):
                sub = _scan_json_dates(
                    item, max_allowed=max_allowed, errors=errors, source=label,
                    extra_keys=extra_keys, matched_keys=matched_keys,
                )
                if sub == 0:
                    errors.append(f"invalid_date:{label}:empty_mapping")
                count += sub
            else:
                count += _check_json_temporal_value(
                    item, max_allowed=max_allowed, errors=errors, source=source, key=key,
                    extra_keys=extra_keys, matched_keys=matched_keys,
                )
        return count
    if isinstance(val, Mapping):
        sub = _scan_json_dates(
            val, max_allowed=max_allowed, errors=errors, source=label,
            extra_keys=extra_keys, matched_keys=matched_keys,
        )
        if sub == 0:
            errors.append(f"invalid_date:{label}:no_valid_date")
        return sub
    _check_date_bound(val, max_allowed, "artifact_date_exceeds_feature_end", label, errors)
    return 1


def _scan_json_dates(
    obj: Any, *, max_allowed: date, errors: list[str], source: str,
    extra_keys: frozenset[str] = frozenset(), matched_keys: set[str] | None = None,
) -> int:
    count = 0
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            if k_str == "column_mapping" and isinstance(v, Mapping):
                continue
            if k_str.lower() in _DATE_FIELDS or k_str in extra_keys:
                if matched_keys is not None:
                    matched_keys.add(k_str)
                count += _check_json_temporal_value(
                    v, max_allowed=max_allowed, errors=errors, source=source, key=k_str,
                    extra_keys=extra_keys, matched_keys=matched_keys,
                )
            else:
                count += _scan_json_dates(
                    v, max_allowed=max_allowed, errors=errors, source=source,
                    extra_keys=extra_keys, matched_keys=matched_keys,
                )
    elif isinstance(obj, list):
        for item in obj:
            count += _scan_json_dates(
                item, max_allowed=max_allowed, errors=errors, source=source,
                extra_keys=extra_keys, matched_keys=matched_keys,
            )
    return count


def _check_staging_db(
    staging_path: Path, *, max_d: date, expected_ctx: Mapping[str, Any] | None,
    staging_inspector: Callable[..., Mapping[str, Any]] | None, errors: list[str],
) -> None:
    inspector = staging_inspector
    if inspector is None:
        try:
            inspector = getattr(importlib.import_module("utils.data_store"), "inspect_captured_outputs", None)
        except Exception:
            inspector = None
    if inspector is None:
        errors.append("staging_inspector_unavailable")
        return
    try:
        report = inspector(
            staging_path, max_feature_end=max_d.isoformat(),
            expected_context=dict(expected_ctx) if expected_ctx is not None else None,
        )
    except Exception as exc:
        errors.append(f"staging_inspection_failed:{exc}")
        return
    if not isinstance(report, Mapping):
        errors.append("staging_inspection_invalid_response")
        return
    for err in report.get("errors") or ():
        errors.append(f"staging_inspection_error:{err}")
    if report.get("ok") is not True and not (report.get("errors")):
        errors.append("staging_inspection_rejected")
    if (obs_max := report.get("max_observed_date")) is not None:
        _check_date_bound(obs_max, max_d, "staging_date_exceeds_feature_end", "staging.max_observed_date", errors)
    if isinstance(tables := report.get("tables"), Mapping):
        for tname, tmeta in tables.items():
            if isinstance(tmeta, Mapping):
                for key in ("max_date", "max_observed_date"):
                    if tmeta.get(key) is not None:
                        _check_date_bound(tmeta[key], max_d, "staging_date_exceeds_feature_end", f"staging.{tname}.{key}", errors)


def _check_execution_record(
    bundle_dir: Path, relpath: PurePosixPath, artifact_paths: Collection[PurePosixPath], errors: list[str],
) -> set[PurePosixPath]:
    try:
        record = read_execution_record(bundle_dir / relpath.parent)
    except RetiredExecutionRecordError:
        raise
    except (ValueError, OSError, RecursionError) as exc:
        errors.append(f"invalid_execution_record:{relpath}:{exc}")
        return set()

    tables = {relpath.parent / entry["file"] for entry in record.metadata.tables.values()}
    if len(tables) != len(record.metadata.tables):
        errors.append(f"invalid_execution_record:{relpath}:table filenames must be distinct")
    for table in sorted(tables):
        if table not in artifact_paths:
            errors.append(f"missing_execution_record_artifact:{table}")
        elif table.suffix.lower() != ".parquet":
            errors.append(f"unverified_artifact_format:{table}")
    return tables


def _check_artifact_date_bounds(
    bundle_dir: Path, bundle: ResultBundle, max_allowed: date, errors: list[str], *,
    non_temporal_artifacts: frozenset[str],
    artifact_schemas: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    meta = bundle.runtime_metadata
    for key in ("observed_max_date", "max_observed_date"):
        if meta.get(key) is not None:
            _check_date_bound(meta[key], max_allowed, "observed_date_exceeds_feature_end", f"runtime_metadata.{key}", errors)
    if isinstance(obs := meta.get("observed_date_window"), Mapping):
        for k in ("feature_end", "max_date", "end"):
            if obs.get(k) is not None:
                _check_date_bound(obs[k], max_allowed, "observed_date_exceeds_feature_end", f"runtime_metadata.observed_date_window.{k}", errors)

    schemas = artifact_schemas or {}
    artifact_paths = {PurePosixPath(entry.relpath) for entry in bundle.artifacts}
    records = {
        rel for rel in artifact_paths
        if rel.name == RECORD_METADATA_FILENAME and (
            (len(rel.parts) >= 4 and rel.parts[-4] == "execution_records")
            or (len(rel.parts) >= 2 and rel.parts[-2] == "execution_record")
        )
    }
    record_tables: set[PurePosixPath] = set()
    for rel in sorted(records):
        record_tables.update(_check_execution_record(bundle_dir, rel, artifact_paths, errors))

    for entry in bundle.artifacts:
        rel = PurePosixPath(entry.relpath)
        path, suffix = bundle_dir / rel, rel.suffix.lower()
        is_record_table = rel in record_tables
        if path.is_symlink():
            errors.append(f"artifact_symlink_rejected:{entry.relpath}")
            continue
        if rel in records:
            continue
        # A record's declared tables must pass the date scan even if a caller exempts them.
        if not is_record_table and (
            entry.relpath == bundle.staging_db_relpath
            or entry.relpath in non_temporal_artifacts
            or (entry.role == "log" and entry.relpath in _STANDARD_WORKER_LOG_RELPATHS)
        ):
            continue
        if suffix not in _SUPPORTED_TEMPORAL_SUFFIXES:
            errors.append(f"unverified_artifact_format:{entry.relpath}")
            continue
        schema_entry = schemas.get(entry.relpath)
        schema_cols = tuple(str(c) for c in schema_entry.get("date_columns", ())) if isinstance(schema_entry, Mapping) else ()
        try:
            if suffix == ".json":
                parsed = json.loads(path.read_text(encoding="utf-8"))
                matched_keys: set[str] = set()
                valid_cnt = _scan_json_dates(
                    parsed, max_allowed=max_allowed, errors=errors, source=entry.relpath,
                    extra_keys=frozenset(schema_cols), matched_keys=matched_keys,
                )
                if (schema_cols and not set(schema_cols).issubset(matched_keys)) or (not matched_keys and valid_cnt == 0):
                    errors.append(f"unverified_artifact_temporal_schema:{entry.relpath}")
                continue
            table = pq.read_table(path) if suffix == ".parquet" else None
            # Execution records validate physical columns and define timestamp_utc in UTC.
            df = table.to_pandas(ignore_metadata=is_record_table) if table is not None else pd.read_csv(path)
            if is_record_table and "timestamp_utc" in df and isinstance(df["timestamp_utc"].dtype, pd.DatetimeTZDtype):
                df["timestamp_utc"] = df["timestamp_utc"].dt.tz_convert("UTC")
        except Exception as exc:
            errors.append(f"unreadable_artifact_for_date_check:{entry.relpath}:{exc}")
            continue

        pa_date_cols = (
            {f.name for f in table.schema if pa.types.is_date(f.type) or pa.types.is_timestamp(f.type)}
            if table is not None else set()
        )
        detected_cols = [
            c for c in df.columns
            if str(c).lower() in _DATE_FIELDS or c in pa_date_cols
            or pd.api.types.is_datetime64_any_dtype(df[c].dtype) or isinstance(df[c].dtype, pd.DatetimeTZDtype)
        ]
        if schema_cols:
            if any(c not in df.columns for c in schema_cols):
                errors.append(f"unverified_artifact_temporal_schema:{entry.relpath}")
                continue
            date_cols = list(dict.fromkeys([*schema_cols, *detected_cols]))
        else:
            date_cols = detected_cols
        if not date_cols:
            errors.append(f"unverified_artifact_temporal_schema:{entry.relpath}")
            continue
        for col in date_cols:
            for val in df[col]:
                if not pd.api.types.is_scalar(val):
                    errors.append(f"invalid_date:{entry.relpath}:{col}:non_scalar_temporal_value")
                    break
                if pd.isna(val):
                    errors.append(f"invalid_date:{entry.relpath}:{col}:null_temporal_value")
                    break
                if not _check_date_bound(val, max_allowed, "artifact_date_exceeds_feature_end", f"{entry.relpath}:{col}", errors):
                    break


def _validate_ancestor_chain(
    path: Path, *, expect_leaf: Literal["dir", "file"], label: str, allow_os_root_symlinks: bool = True,
) -> None:
    raw_p = Path(path)
    base_parts = raw_p.parts if raw_p.is_absolute() else (*Path.cwd().parts, *raw_p.parts)
    children = [p for p in base_parts[1:] if p not in ("", ".")]
    cur = Path(base_parts[0])
    steps = [cur] if not children else []
    for part in children:
        cur = cur / part
        steps.append(cur)
    for idx, node in enumerate(steps):
        is_leaf = idx == len(steps) - 1
        try:
            st = node.lstat()
        except FileNotFoundError:
            if is_leaf:
                return
            continue
        if stat.S_ISLNK(st.st_mode):
            if (
                not is_leaf and allow_os_root_symlinks and len(node.parts) == 2 and node.parts[0] == "/"
                and node.parts[1] in ("tmp", "var", "etc") and node.resolve() == Path("/private") / node.parts[1]
            ):
                continue
            raise BundleVerificationError(f"{label} {'cannot be a symlink' if is_leaf else 'ancestor symlink rejected'}: {node}")
        if not is_leaf:
            if not stat.S_ISDIR(st.st_mode):
                raise BundleVerificationError(f"{label} ancestor must be a directory: {node}")
        elif expect_leaf == "dir" and not stat.S_ISDIR(st.st_mode):
            raise BundleVerificationError(f"{label} must be a regular directory: {node}")
        elif expect_leaf == "file" and not stat.S_ISREG(st.st_mode):
            raise BundleVerificationError(f"{label} must be a regular file: {node}")


def _validate_trusted_root(target_dir: Path) -> tuple[Path, Path]:
    dest_root = Path(target_dir)
    _validate_ancestor_chain(dest_root, expect_leaf="dir", label="Target root", allow_os_root_symlinks=True)
    dest_resolved = dest_root.resolve(strict=False)
    _validate_ancestor_chain(dest_root / ".bundle_imports", expect_leaf="dir", label="Internal import directory", allow_os_root_symlinks=True)
    _validate_ancestor_chain(dest_resolved / ".bundle_imports", expect_leaf="dir", label="Internal import directory", allow_os_root_symlinks=False)
    return dest_root, dest_resolved


def _resolve_dest_relpath(relpath: str, mapper: RemotePathMapper, target_dir: Path, dest_resolved: Path) -> tuple[Path, str]:
    if relpath.startswith((f"{PLACEHOLDER_OUTPUT}/", f"{PLACEHOLDER_WORKSPACE}/")):
        candidate = mapper.to_local(relpath)
    else:
        clean = validate_relative_path(relpath, error_cls=BundleVerificationError)
        candidate = target_dir / clean
    _validate_ancestor_chain(candidate, expect_leaf="file", label=f"Target destination ({relpath})", allow_os_root_symlinks=True)
    resolved_cand = candidate.resolve(strict=False)
    if not resolved_cand.is_relative_to(dest_resolved):
        raise BundleVerificationError(f"Target escapes root: {relpath}")
    _validate_ancestor_chain(resolved_cand, expect_leaf="file", label=f"Target destination ({relpath})", allow_os_root_symlinks=False)
    norm_rel = resolved_cand.relative_to(dest_resolved).as_posix()
    if norm_rel in (".", ".bundle_imports") or norm_rel.startswith(".bundle_imports/"):
        raise BundleVerificationError(f"Reserved destination path rejected: {norm_rel}")
    return candidate, norm_rel


def _validate_output_db_path(target_output_db: str | Path) -> str:
    db_path = Path(target_output_db)
    _validate_ancestor_chain(db_path, expect_leaf="file", label="Target output DB", allow_os_root_symlinks=True)
    return str(db_path.resolve(strict=False))


def _open_nofollow_regular(path: Path, flags: int, *, mode: int = 0o600, label: str) -> int:
    _validate_ancestor_chain(path, expect_leaf="file", label=label, allow_os_root_symlinks=False)
    try:
        fd = os.open(str(path), flags | getattr(os, "O_NOFOLLOW", 0), mode)
    except OSError as exc:
        raise BundleVerificationError(f"Failed to open {label} safely: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise BundleVerificationError(f"{label} is not a regular file")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read_receipt_safe(receipt_path: Path) -> dict[str, Any]:
    fd = _open_nofollow_regular(receipt_path, os.O_RDONLY, label="Import receipt")
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        raise BundleVerificationError(f"Corrupt import receipt JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BundleVerificationError("Import receipt must be a JSON object")
    return data


def _rollback_files(backups: list[tuple[Path, bytes | None]]) -> None:
    for dest_file, prev_bytes in backups:
        if prev_bytes is None:
            dest_file.unlink(missing_ok=True)
        else:
            atomic_write_bytes(dest_file, prev_bytes)


@contextmanager
def _import_lock(lock_path: Path) -> Iterator[None]:
    _validate_ancestor_chain(lock_path, expect_leaf="file", label="Import lock", allow_os_root_symlinks=False)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = _open_nofollow_regular(lock_path, os.O_CREAT | os.O_RDWR, mode=0o600, label="Import lock")
    locked = False
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
        yield
    finally:
        if locked and fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _ensure_artifacts_restored(planned: list[tuple[Any, Path, str]], root: Path) -> None:
    for entry, dest_file, _ in planned:
        if dest_file.is_symlink():
            raise BundleVerificationError(f"Destination symlink rejected during recovery: {entry.relpath}")
        need_write = not dest_file.exists()
        if not need_write:
            if not stat.S_ISREG(dest_file.lstat().st_mode):
                raise BundleVerificationError(f"Destination non-regular file during recovery: {entry.relpath}")
            need_write = sha256_file(dest_file) != entry.sha256
        if need_write:
            atomic_write_bytes(dest_file, (root / entry.relpath).read_bytes())
            if sha256_file(dest_file) != entry.sha256:
                raise BundleVerificationError(f"Recovered file digest mismatch: {entry.relpath}")


def _verify_committed_state(
    existing: Mapping[str, Any], planned: list[tuple[Any, Path, str]], *,
    staging_local: Path | None, target_output_db: str | Path | None,
) -> dict[str, Any]:
    for entry, dest_file, _ in planned:
        if dest_file.is_symlink() or not dest_file.exists() or not stat.S_ISREG(dest_file.lstat().st_mode):
            raise BundleVerificationError(f"Previously imported artifact missing or modified on disk: {entry.relpath}")
        if sha256_file(dest_file) != entry.sha256:
            raise BundleVerificationError(f"Previously imported artifact missing or modified on disk: {entry.relpath}")
    if staging_local is not None:
        if staging_local.is_symlink() or not staging_local.exists() or not stat.S_ISREG(staging_local.lstat().st_mode):
            raise BundleVerificationError("Previously imported staging DB missing or invalid on disk")
        if existing.get("staging_sha256") != sha256_file(staging_local):
            raise BundleVerificationError("Committed staging_sha256 mismatch on disk")
        if target_output_db is None:
            raise BundleVerificationError("target_output_db is required for committed staging bundle")
        db_p = Path(target_output_db)
        if db_p.is_symlink() or not db_p.exists() or not stat.S_ISREG(db_p.lstat().st_mode):
            raise BundleVerificationError(f"Committed target_output_db missing or invalid: {db_p}")
        replay_res = existing.get("replay_result")
        if not isinstance(replay_res, Mapping) or replay_res.get("ok") is not True:
            raise BundleVerificationError("Committed receipt missing valid replay_result.ok=True")
    return {**existing, "already_imported": True, "recovered": False}


def _invoke_replay(
    replay_fn: Callable[..., dict[str, Any]] | None, staging_local: Path,
    target_output_db: str | Path | None, ctx: dict[str, Any],
) -> dict[str, Any]:
    resolved_replay = replay_fn or getattr(importlib.import_module("utils.data_store"), "replay_captured_outputs", None)
    if resolved_replay is None:
        raise BundleVerificationError("utils.data_store.replay_captured_outputs is unavailable")
    replay_result = resolved_replay(staging_local, target_output_db, expected_context=ctx)
    if not isinstance(replay_result, Mapping) or replay_result.get("ok") is not True:
        raise BundleVerificationError("Staging replay failed or did not return ok=True")
    return dict(replay_result)


@dataclass
class RemoteBundleImporter(BundleImporter):
    """Verifies ResultBundle integrity/bounds and performs idempotent local import."""

    def verify_bundle(
        self, bundle_dir: Path, *, expected_job: JobSpec | None = None,
        expected_source_hash: Any = _UNSET, expected_binding_hash: Any = _UNSET,
        expected_profile_hash: Any = _UNSET, expected_output_context: Any = _UNSET,
        max_feature_end: Any = _UNSET, staging_inspector: Callable[..., Mapping[str, Any]] | None = None,
        non_temporal_artifacts: Collection[str] = (),
        artifact_schemas: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> BundleVerificationResult:
        ensure_remote_enabled()
        root, errors = Path(bundle_dir), []
        bundle_id, job_id, bundle_sha = "", (expected_job.job_id if expected_job is not None else ""), ""
        if not root.is_dir() or root.is_symlink():
            return BundleVerificationResult(
                ok=False, bundle_id=bundle_id, job_id=job_id, bundle_sha256=bundle_sha,
                errors=(f"invalid_bundle_dir:{root}",), verified_at=_utc_now_iso(), schema_version=SCHEMA_VERSION,
            )
        complete_marker, failed_marker = root / "COMPLETE", root / "FAILED"
        if failed_marker.exists() or failed_marker.is_symlink():
            errors.append("bundle_marked_failed")
        if complete_marker.is_symlink() or not complete_marker.is_file() or not stat.S_ISREG(complete_marker.lstat().st_mode):
            errors.append("missing_or_invalid_complete_marker")
        bundle: ResultBundle | None = None
        try:
            manifest_path = _resolve_bundle_manifest(root)
            if manifest_path.is_symlink():
                raise BundleVerificationError(f"Bundle manifest cannot be a symlink: {manifest_path}")
            bundle = read_result_bundle(manifest_path, verify_hash=True, root_dir=root)
            _validate_bundle_id(bundle.bundle_id)
            bundle_id, job_id, bundle_sha = bundle.bundle_id, bundle.job_id, bundle.bundle_sha256
        except (BundleVerificationError, ContractValidationError, PathMappingError, OSError) as exc:
            errors.append(f"bundle_integrity_failed:{exc}")

        if bundle is not None:
            exp_src, exp_bind, exp_prof, exp_ctx, eff_fe = (
                expected_source_hash, expected_binding_hash, expected_profile_hash, expected_output_context, max_feature_end,
            )
            if expected_job is not None:
                if bundle.job_id != expected_job.job_id:
                    errors.append(f"job_id_mismatch:{bundle.job_id}!={expected_job.job_id}")
                if bundle.date_window != expected_job.date_window:
                    errors.append(f"date_window_mismatch:{bundle.date_window}!={expected_job.date_window}")
                exp_src = expected_job.source_hash if exp_src is _UNSET else exp_src
                exp_bind = expected_job.binding_hash if exp_bind is _UNSET else exp_bind
                exp_prof = expected_job.profile_hash if exp_prof is _UNSET else exp_prof
                exp_ctx = expected_job.output_context if exp_ctx is _UNSET else exp_ctx
                if eff_fe is _UNSET or eff_fe is None:
                    eff_fe = expected_job.date_window["feature_end"]
                elif str(eff_fe) != expected_job.date_window["feature_end"]:
                    errors.append(f"feature_end_expectation_conflict:{eff_fe}!={expected_job.date_window['feature_end']}")

            if exp_src is _UNSET:
                errors.append("missing_trusted_source_hash")
            elif exp_src is None or not hmac.compare_digest(bundle.source_hash, str(exp_src)):
                errors.append(f"source_hash_mismatch:{bundle.source_hash}!={exp_src}")
            if exp_bind is _UNSET:
                errors.append("missing_trusted_binding_hash")
            elif bundle.binding_hash != exp_bind:
                errors.append(f"binding_hash_mismatch:{bundle.binding_hash}!={exp_bind}")
            if exp_prof is _UNSET:
                errors.append("missing_trusted_profile_hash")
            elif bundle.profile_hash != exp_prof:
                errors.append(f"profile_hash_mismatch:{bundle.profile_hash}!={exp_prof}")
            if exp_ctx is _UNSET:
                errors.append("missing_trusted_output_context")
            elif not isinstance(exp_ctx, Mapping) or canonical_json_bytes(bundle.output_context) != canonical_json_bytes(dict(exp_ctx)):
                errors.append("output_context_mismatch")

            if eff_fe is _UNSET or eff_fe is None:
                errors.append("missing_trusted_feature_end")
            else:
                try:
                    max_d = _parse_iso_date(eff_fe, "max_feature_end")
                    _check_date_bound(bundle.date_window["feature_end"], max_d, "feature_end_exceeded", "bundle.date_window.feature_end", errors)
                    _check_artifact_date_bounds(
                        root, bundle, max_d, errors, non_temporal_artifacts=frozenset(non_temporal_artifacts),
                        artifact_schemas=artifact_schemas,
                    )
                    if bundle.staging_db_relpath is not None:
                        _check_staging_db(
                            root / bundle.staging_db_relpath, max_d=max_d,
                            expected_ctx=(dict(exp_ctx) if isinstance(exp_ctx, Mapping) else None),
                            staging_inspector=staging_inspector, errors=errors,
                        )
                except BundleVerificationError as exc:
                    errors.append(f"invalid_feature_end:{exc}")

        return BundleVerificationResult(
            ok=not errors, bundle_id=bundle_id, job_id=job_id, bundle_sha256=bundle_sha,
            errors=tuple(errors), verified_at=_utc_now_iso(), schema_version=SCHEMA_VERSION,
        )

    def import_bundle(
        self, bundle_dir: Path, target_dir: Path, *, target_output_db: str | Path | None = None,
        replay_fn: Callable[..., dict[str, Any]] | None = None,
        staging_inspector: Callable[..., Mapping[str, Any]] | None = None,
        expected_job: JobSpec | None = None, expected_source_hash: Any = _UNSET,
        expected_binding_hash: Any = _UNSET, expected_profile_hash: Any = _UNSET,
        expected_output_context: Any = _UNSET, max_feature_end: Any = _UNSET,
        non_temporal_artifacts: Collection[str] = (),
        artifact_schemas: Mapping[str, Mapping[str, Any]] | None = None,
        allow_overwrite: bool = False,
    ) -> dict[str, Any]:
        ensure_remote_enabled()
        root = Path(bundle_dir)
        verification = self.verify_bundle(
            root, expected_job=expected_job, expected_source_hash=expected_source_hash,
            expected_binding_hash=expected_binding_hash, expected_profile_hash=expected_profile_hash,
            expected_output_context=expected_output_context, max_feature_end=max_feature_end,
            staging_inspector=staging_inspector, non_temporal_artifacts=non_temporal_artifacts,
            artifact_schemas=artifact_schemas,
        )
        if not verification.ok:
            raise BundleVerificationError("; ".join(verification.errors))

        bundle = read_result_bundle(_resolve_bundle_manifest(root), verify_hash=True, root_dir=root)
        dest_root, dest_resolved = _validate_trusted_root(target_dir)
        mapper = RemotePathMapper(workspace_root=dest_root, output_root=dest_root)
        rel_map: Mapping[str, str] = bundle.runtime_metadata.get("remote_to_local_relpaths", {})
        if not isinstance(rel_map, Mapping):
            raise BundleVerificationError("remote_to_local_relpaths must be a mapping")

        planned: list[tuple[Any, Path, str]] = []
        seen_dests: set[str] = set()
        for entry in bundle.artifacts:
            mapped_rel = rel_map.get(entry.relpath, entry.relpath)
            dest_file, norm_rel = _resolve_dest_relpath(mapped_rel, mapper, dest_root, dest_resolved)
            if norm_rel in seen_dests:
                raise BundleVerificationError(f"Duplicate destination path in bundle: {norm_rel}")
            seen_dests.add(norm_rel)
            planned.append((entry, dest_file, norm_rel))

        staging_local: Path | None = None
        if bundle.staging_db_relpath is not None:
            if target_output_db is None:
                raise BundleVerificationError("target_output_db is required to replay staging_db_relpath")
            staging_mapped = rel_map.get(bundle.staging_db_relpath, bundle.staging_db_relpath)
            staging_local, _ = _resolve_dest_relpath(staging_mapped, mapper, dest_root, dest_resolved)

        resolved_target_db = _validate_output_db_path(target_output_db) if target_output_db is not None else None
        receipt_path = dest_resolved / ".bundle_imports" / f"{_validate_bundle_id(bundle.bundle_id)}.json"
        if not receipt_path.resolve(strict=False).is_relative_to(dest_resolved / ".bundle_imports"):
            raise BundleVerificationError("Receipt path escapes internal import directory")
        ctx = dict(expected_output_context) if expected_output_context not in (_UNSET, None) else (
            dict(expected_job.output_context) if expected_job is not None else dict(bundle.output_context)
        )
        staging_entry_sha = next((e.sha256 for e in bundle.artifacts if e.relpath == bundle.staging_db_relpath), None)

        with _import_lock(dest_resolved / ".bundle_imports" / ".import.lock"):
            def _make_receipt(state: str, *, recovered: bool = False, replay_result: dict[str, Any] | None = None) -> dict[str, Any]:
                return {
                    "state": state, "ok": state == "committed", "already_imported": False, "recovered": recovered,
                    "bundle_id": bundle.bundle_id, "job_id": bundle.job_id, "bundle_sha256": bundle.bundle_sha256,
                    "target_output_db": resolved_target_db, "staging_sha256": staging_entry_sha,
                    "restored_relpaths": [norm_rel for _, _, norm_rel in planned],
                    "replay_result": replay_result, "imported_at": _utc_now_iso(),
                }

            if receipt_path.exists() or receipt_path.is_symlink():
                existing = _read_receipt_safe(receipt_path)
                if existing.get("bundle_sha256") != bundle.bundle_sha256:
                    raise BundleVerificationError(f"Bundle ID collision with different bundle_sha256: {bundle.bundle_id}")
                if existing.get("target_output_db") != resolved_target_db:
                    raise BundleVerificationError(f"Bundle already imported for different target_output_db: {bundle.bundle_id}")
                if staging_local is not None and existing.get("staging_sha256") != staging_entry_sha:
                    raise BundleVerificationError(f"Bundle staging_sha256 mismatch in receipt: {bundle.bundle_id}")
                state = existing.get("state", "committed")
                if state == "committed":
                    return _verify_committed_state(
                        existing, planned, staging_local=staging_local, target_output_db=target_output_db,
                    )
                if state == "replaying":
                    _ensure_artifacts_restored(planned, root)
                    replay_res = _invoke_replay(replay_fn, staging_local, target_output_db, ctx) if staging_local is not None else None
                    committed = _make_receipt("committed", recovered=True, replay_result=replay_res)
                    atomic_write_json(receipt_path, committed)
                    return committed
                raise BundleVerificationError(f"Unsupported bundle import receipt state: {state!r}")

            backups: list[tuple[Path, bytes | None]] = []
            for entry, dest_file, norm_rel in planned:
                if dest_file.is_symlink():
                    raise BundleVerificationError(f"Destination symlink rejected: {norm_rel}")
                if dest_file.exists():
                    if not stat.S_ISREG(dest_file.lstat().st_mode):
                        raise BundleVerificationError(f"Destination exists and is not a regular file: {norm_rel}")
                    prev = dest_file.read_bytes()
                    if sha256_file(dest_file) != entry.sha256 and not allow_overwrite:
                        raise BundleVerificationError(f"Pre-existing destination file differs from bundle artifact: {norm_rel}")
                    backups.append((dest_file, prev))
                else:
                    backups.append((dest_file, None))

            try:
                for entry, dest_file, _ in planned:
                    atomic_write_bytes(dest_file, (root / entry.relpath).read_bytes())
                    if sha256_file(dest_file) != entry.sha256:
                        raise BundleVerificationError(f"Restored file digest mismatch: {entry.relpath}")
            except BaseException:
                _rollback_files(backups)
                raise

            replay_result: dict[str, Any] | None = None
            if staging_local is not None:
                try:
                    atomic_write_json(receipt_path, _make_receipt("replaying"))
                    replay_result = _invoke_replay(replay_fn, staging_local, target_output_db, ctx)
                except BaseException:
                    receipt_path.unlink(missing_ok=True)
                    _rollback_files(backups)
                    raise

            committed = _make_receipt("committed", replay_result=replay_result)
            if staging_local is None:
                try:
                    atomic_write_json(receipt_path, committed)
                except BaseException:
                    receipt_path.unlink(missing_ok=True)
                    _rollback_files(backups)
                    raise
            else:
                # Replay already committed target_output_db; preserve local artifacts and replaying receipt on receipt I/O failure.
                atomic_write_json(receipt_path, committed)
            return committed


def verify_bundle(bundle_dir: Path, **kwargs: Any) -> BundleVerificationResult:
    """Verify a remote ResultBundle directory before importing."""
    return RemoteBundleImporter().verify_bundle(bundle_dir, **kwargs)


def import_bundle(bundle_dir: Path, target_dir: Path, **kwargs: Any) -> dict[str, Any]:
    """Verify and idempotently import a remote ResultBundle into target_dir."""
    return RemoteBundleImporter().import_bundle(bundle_dir, target_dir, **kwargs)
