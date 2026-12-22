"""Read-only Parquet snapshot export for external backtest backends (v2 signal packs)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
import json, os, shutil, stat, tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from targets._contracts.manifest import DeployArtifactManifest, verify_deploy_manifest
from targets._contracts.normalization import DeployTargetError, TARGET_ARTIFACT_INTEGRITY_FAILED
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from targets.signal_export.schema import (
    SIGNAL_EXPORT_SCHEMA_VERSION_V2, SIGNAL_EXPORT_TARGET_ID,
    resolve_slot_calendar_hash, validate_instruments_for_market_profile, validate_market_identity_mapping,
)
from tools.backtest_backends.registry import BacktestBackendError
from tools.remote.contracts import ContractValidationError, SnapshotManifest
from tools.remote.manifest import canonical_json_sha256, read_snapshot_manifest
from tools.remote.snapshot_export import ParquetSnapshotExporter
from utils.bars.catalog import BarCatalog
from utils.bars.metadata import calendar_name
from utils.market_db.bindings import open_market_db, resolve_market_db_path
from utils.market_db.errors import MarketDbProfileError
from utils.market_db.storage import _read_sidecar, market_db_sidecar_path
from utils.market_db.validation import (
    market_db_calendar_bounds, validate_market_db_calendar, validate_market_db_metadata,
)
from utils.slots import SlotConfig
from utils.time_axis import BarSchedule, Frequency

JOB_DIRNAME, SNAPSHOT_DIRNAME, MANIFEST_FILENAME = "job", "snapshot", "manifest.json"
_INT_SQL_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "INT", "INT4", "INT8"})


class SnapshotExportError(BacktestBackendError):
    """Raised fail-closed when backtest snapshot export or verification fails."""


@dataclass(frozen=True)
class BacktestSnapshotResult:
    """Verified backtest snapshot location, manifest, and concrete-contract scope."""

    snapshot_dir: Path
    manifest_path: Path
    manifest: SnapshotManifest
    manifest_sha256: str
    instruments: tuple[str, ...]
    date_window: dict[str, str]


def _reject_unsafe_path(raw: str | Path, label: str) -> Path:
    text = str(raw)
    if not text.strip() or "\x00" in text:
        raise SnapshotExportError(f"{label} must be a non-empty path without NUL bytes")
    path = Path(text)
    if ".." in path.parts:
        raise SnapshotExportError(f"{label} must not contain '..' path traversal: {raw!r}")
    return path


def _validate_execution_dir(execution_dir: str | Path) -> tuple[Path, Path, Path]:
    raw_exec = _reject_unsafe_path(execution_dir, "execution_dir")
    job_dir, snap_dir = raw_exec / JOB_DIRNAME, raw_exec / JOB_DIRNAME / SNAPSHOT_DIRNAME
    exec_resolved = raw_exec.resolve(strict=False)
    for label, p in (("execution_dir", raw_exec), ("job", job_dir), ("snapshot", snap_dir)):
        if p.is_symlink() or (p.exists() and not p.is_dir()) or (p is not raw_exec and not p.resolve(strict=False).is_relative_to(exec_resolved)):
            raise SnapshotExportError(f"Refusing unsafe or symlinked {label} path: {p}")
    if snap_dir.exists():
        for dirpath, dirnames, filenames in os.walk(snap_dir, topdown=True, followlinks=False):
            for name in (*dirnames, *filenames):
                entry = Path(dirpath) / name
                if entry.is_symlink() or not entry.resolve(strict=False).is_relative_to(exec_resolved):
                    raise SnapshotExportError(f"Refusing symlink or escaped path inside snapshot directory: {entry}")
    return raw_exec, job_dir, snap_dir


def _read_signal_positions(pack_dir: Path, manifest: DeployArtifactManifest) -> pd.DataFrame:
    paths = {entry.path for entry in manifest.artifacts}
    for fname, is_pq in ((TARGET_POSITIONS_PARQUET_FILENAME, True), (TARGET_POSITIONS_JSONL_FILENAME, False)):
        if fname in paths:
            p = pack_dir / fname
            if p.is_symlink() or not p.is_file():
                raise SnapshotExportError(f"Invalid target positions artifact: {p}")
            return pd.read_parquet(p) if is_pq else pd.DataFrame([json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
    raise SnapshotExportError("Signal pack manifest contains neither target_positions.parquet nor target_positions.jsonl")


def _load_v2_signal_pack(signal_pack: str | Path) -> tuple[DeployArtifactManifest, dict[str, str], tuple[str, ...], str, str]:
    pack_dir = _reject_unsafe_path(signal_pack, "signal_pack")
    if pack_dir.is_symlink() or not pack_dir.is_dir():
        raise SnapshotExportError(f"signal_pack must be an existing non-symlink directory: {pack_dir}")
    try:
        manifest = verify_deploy_manifest(pack_dir)
    except DeployTargetError as exc:
        raise SnapshotExportError(f"Signal pack manifest verification failed: {exc}") from exc
    if manifest.target_id != SIGNAL_EXPORT_TARGET_ID or manifest.metadata.get("schema_version") != SIGNAL_EXPORT_SCHEMA_VERSION_V2:
        raise SnapshotExportError(f"Requires {SIGNAL_EXPORT_TARGET_ID!r} / {SIGNAL_EXPORT_SCHEMA_VERSION_V2!r}")
    try:
        identity = validate_market_identity_mapping(manifest.metadata.get("market_identity"), expected_slot_id=manifest.slot_id)
    except DeployTargetError as exc:
        raise SnapshotExportError(f"Invalid signal pack market_identity: {exc}") from exc

    pos_df = _read_signal_positions(pack_dir, manifest)
    if pos_df.empty or "instrument_id" not in pos_df.columns or "session_id" not in pos_df.columns:
        raise SnapshotExportError("Signal pack target_positions must be non-empty with instrument_id and session_id")
    raw_insts = pos_df["instrument_id"].tolist()
    if any(not isinstance(v, str) or not v.strip() for v in raw_insts):
        raise SnapshotExportError("Signal pack contains empty or non-string instrument_id")
    sessions: list[str] = []
    for raw_s in pos_df["session_id"].tolist():
        if not isinstance(raw_s, str) or not raw_s.strip():
            raise SnapshotExportError(f"Invalid session_id in signal pack: {raw_s!r}")
        try:
            sessions.append(date.fromisoformat(raw_s.strip()).isoformat())
        except ValueError as exc:
            raise SnapshotExportError(f"Signal pack session_id is not ISO YYYY-MM-DD: {raw_s!r}") from exc
    return manifest, identity, tuple(sorted({v.strip() for v in raw_insts})), min(sessions), max(sessions)


def _resolve_slot(slot: Any, identity: Mapping[str, str]) -> Any:
    if isinstance(slot, (str, Path, SlotConfig)):
        from slots import build_slot_from_config
        slot = build_slot_from_config(slot)
    if slot is None or getattr(slot, "slot_id", None) != identity["slot_id"]:
        raise SnapshotExportError(f"slot.slot_id disagrees with market_identity.slot_id ({identity['slot_id']!r})")
    try:
        cal_hash = resolve_slot_calendar_hash(slot)
    except (AttributeError, TypeError, ValueError) as exc:
        raise SnapshotExportError(f"Failed to read calendar_hash from slot: {exc}") from exc
    if cal_hash != identity["calendar_hash"]:
        raise SnapshotExportError(f"slot calendar_hash ({cal_hash}) != market_identity.calendar_hash ({identity['calendar_hash']})")
    sp = getattr(slot, "market_db_profile", None)
    if sp is not None and (getattr(sp, "db_id", None) != identity["db_id"] or getattr(sp, "profile_hash", None) != identity["profile_hash"]):
        raise SnapshotExportError("slot.market_db_profile disagrees with signal pack market_identity")
    return slot


def _parse_session_label(raw: Any) -> date | None:
    if isinstance(raw, date) and not hasattr(raw, "hour"):
        return raw
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    try:
        text = str(raw).strip()
        return date.fromisoformat(text) if len(text) == 10 else pd.Timestamp(raw).date()
    except (TypeError, ValueError):
        return None


def select_contract_grid_bars(
    df: pd.DataFrame, *, calendar: Any, frequency: str, start: date, cutoff: date,
    view: str = "ETH", bucket_strategy: str | None = None,
) -> pd.DataFrame:
    """Select UTC_bar_start rows strictly matching frequency, BarSchedule grid, and session labels."""
    int_cols = tuple(c for c in df.attrs.get("_duckdb_int_cols", ()) if c != "end_utc")
    freq_obj = Frequency.parse(frequency)
    if not freq_obj.is_valid:
        raise SnapshotExportError(f"Invalid snapshot frequency: {frequency!r}")
    if "timestamp_utc" not in df.columns:
        raise SnapshotExportError("Market bar table missing required timestamp_utc column")
    work = df
    if "frequency" in work.columns and not work.empty:
        fmask = work["frequency"].map(lambda v: isinstance(v, str) and v.strip() != "" and Frequency.parse(v.strip()).canonical == freq_obj.canonical)
        work = work.loc[fmask]
    strat = bucket_strategy or ("session" if freq_obj.kind == "session" else "segment_anchored")
    sched = BarSchedule(calendar, freq_obj, view=view, bucket_strategy=strat)
    grid_bounds = {
        first: (date.fromisoformat(s_str), last)
        for sess in calendar.sessions(start.isoformat(), cutoff.isoformat())
        for s_str in (sess.strftime("%Y-%m-%d"),)
        for grid in (sched.for_session(s_str),)
        for first, last in zip(grid["start_utc"], grid["end_utc"])
    }
    parsed_ts = pd.to_datetime(work["timestamp_utc"], utc=True)
    bounds = [grid_bounds.get(ts) for ts in parsed_ts]
    keep = [bar is not None for bar in bounds]
    for dcol in ("session_id", "session_date"):
        if dcol in work.columns:
            keep = [ok and _parse_session_label(label) == bar[0] for ok, label, bar in zip(keep, work[dcol], bounds)]
    kept_bounds = [bar for bar, ok in zip(bounds, keep) if ok and bar is not None]
    out = work.loc[keep].copy().reset_index(drop=True)
    out["end_utc"] = pd.DatetimeIndex([end for _, end in kept_bounds], tz="UTC")
    for col in int_cols:
        if col in out.columns and str(out[col].dtype) != "int64" and out[col].notna().all():
            out[col] = out[col].astype("int64")
    if int_cols:
        out.attrs["_duckdb_int_cols"] = int_cols
    out.attrs["_pre_filtered_session_dates"] = tuple(owner for owner, _ in kept_bounds)
    return out


def _load_verified_contract_bars(
    db_target: str | Path, *, identity: Mapping[str, str], instruments: Sequence[str],
    frequency: str, start: date, cutoff: date, slot: Any, view: str,
    tables: Sequence[str] | None, data_bindings: dict[str, Any] | None,
) -> tuple[dict[str, pd.DataFrame], str, dict[str, int | str] | None, dict[str, Any], str]:
    try:
        with open_market_db(db_target, read_only=True, data_bindings=data_bindings) as (conn, profile, profile_source):
            if profile.db_id != identity["db_id"] or profile.profile_hash != identity["profile_hash"]:
                raise SnapshotExportError(f"market_db identity ({profile.db_id!r}, {profile.profile_hash}) != signal pack market_identity")
            validate_instruments_for_market_profile(instruments, profile, source_name="signal_pack", code=TARGET_ARTIFACT_INTEGRITY_FAILED)
            market_db_calendar_bounds(profile, start.isoformat(), cutoff.isoformat())
            all_tables = {r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND table_type='BASE TABLE'").fetchall()}

            expected_cal: str | None = None
            if "instrument_metadata" in all_tables:
                meta_df = conn.execute(
                    f"SELECT * FROM main.instrument_metadata WHERE instrument_id IN ({', '.join('?' for _ in instruments)})",
                    list(instruments),
                ).df()
                if not meta_df.empty:
                    validate_market_db_metadata(profile, meta_df, calendar_name=calendar_name)
                    cals = {calendar_name(row) for row in meta_df.to_dict("records")}
                    expected_cal = next(iter(cals)) if len(cals) == 1 else None
            cal = slot.calendar
            validate_market_db_calendar(profile, getattr(cal, "calendar_id", profile.calendar_id), getattr(cal, "timezone", profile.timezone), expected_calendar=expected_cal)

            sidecar_fp = None
            if profile_source == "sidecar":
                sc = _read_sidecar(market_db_sidecar_path(resolve_market_db_path(db_target, data_bindings)))
                sidecar_fp = sc[1] if sc is not None else None

            catalog = BarCatalog(conn)
            allowed_tables = set(tables) if tables is not None else None
            if allowed_tables is not None and (not allowed_tables or any(t not in all_tables for t in allowed_tables)):
                raise SnapshotExportError(f"Requested market_db bar table(s) missing: {sorted(allowed_tables - all_tables) or 'empty'}")

            int_cols_cache: dict[str, tuple[str, ...]] = {}
            by_table: dict[str, list[pd.DataFrame]] = {}
            is_session = Frequency.parse(frequency).kind == "session"
            bucket_strategy = "session" if is_session else None
            for cid in instruments:
                try:
                    entry = catalog.resolve(frequency, cid)
                except (LookupError, ValueError) as exc:
                    raise SnapshotExportError(f"bar_catalog resolution failed for ({frequency!r}, {cid!r}): {exc}") from exc
                if allowed_tables is not None and entry.table_name not in allowed_tables:
                    raise SnapshotExportError(f"Resolved bar table {entry.table_name!r} for {cid!r} not in requested tables")
                if entry.calendar_hash and entry.calendar_hash != identity["calendar_hash"]:
                    raise SnapshotExportError(f"bar_catalog calendar_hash mismatch for ({entry.table_name}, {cid}): {entry.calendar_hash} != {identity['calendar_hash']}")
                strategy = "session" if is_session else (entry.bucket_strategy or "segment_anchored")
                if bucket_strategy is not None and strategy != bucket_strategy:
                    raise SnapshotExportError(f"Inconsistent bucket_strategy for {cid}: {strategy!r} != {bucket_strategy!r}")
                bucket_strategy = strategy
                qtbl = entry.table_name.replace('"', '""')
                if entry.table_name not in int_cols_cache:
                    desc = conn.execute(f'DESCRIBE main."{qtbl}"').fetchall()
                    int_cols_cache[entry.table_name] = tuple(
                        r[0] for r in desc if r[0] != "end_utc" and str(r[1]).upper() in _INT_SQL_TYPES
                    )
                raw_df = conn.execute(f'SELECT * FROM main."{qtbl}" WHERE "instrument_id" = ?', [cid]).df()
                if int_cols_cache[entry.table_name]:
                    raw_df.attrs["_duckdb_int_cols"] = int_cols_cache[entry.table_name]
                sel_df = select_contract_grid_bars(
                    raw_df, calendar=cal, frequency=frequency, start=start, cutoff=cutoff,
                    view=view, bucket_strategy=bucket_strategy,
                )
                by_table.setdefault(entry.table_name, []).append(sel_df)

            frames: dict[str, pd.DataFrame] = {}
            for tname, parts in sorted(by_table.items()):
                merged = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
                merged_owners = tuple(d for p in parts for d in p.attrs.get("_pre_filtered_session_dates", ()))
                if len(merged_owners) == len(merged):
                    merged.attrs["_pre_filtered_session_dates"] = merged_owners
                if int_cols_cache.get(tname):
                    merged.attrs["_duckdb_int_cols"] = int_cols_cache[tname]
                frames[tname] = merged
            db_meta = {
                "db_id": profile.db_id, "profile_hash": profile.profile_hash, "profile_source": profile_source,
                "sidecar_fingerprint": sidecar_fp, "market_domain": profile.market_domain,
                "calendar_id": profile.calendar_id,
                "calendar_coverage": profile.calendar_coverage,
                "calendar_hash": identity["calendar_hash"],
                "timezone": profile.timezone, "requested_window": {"start": start.isoformat(), "cutoff": cutoff.isoformat()},
            }
            if bucket_strategy is None:
                raise SnapshotExportError("Snapshot requires at least one contract to resolve bucket_strategy")
            return frames, profile_source, sidecar_fp, db_meta, bucket_strategy
    except SnapshotExportError:
        raise
    except (MarketDbProfileError, DeployTargetError, OSError, ValueError) as exc:
        raise SnapshotExportError(f"Market DB read-only identity verification failed: {exc}") from exc


def _publish_staged_snapshot(stage_dir: Path, job_dir: Path, snap_dir: Path) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    sibling = Path(tempfile.mkdtemp(prefix=".snapshot_publish_", dir=str(job_dir)))
    backup: Path | None = None
    try:
        shutil.copytree(stage_dir, sibling, dirs_exist_ok=True, symlinks=False)
        if snap_dir.exists():
            backup = Path(tempfile.mkdtemp(prefix=".snapshot_backup_", dir=str(job_dir)))
            backup.rmdir()
            os.replace(snap_dir, backup)
        try:
            os.replace(sibling, snap_dir)
        except OSError:
            if backup is not None and backup.exists() and not snap_dir.exists():
                os.replace(backup, snap_dir)
            raise
    finally:
        for p in (sibling, backup):
            if p is not None and p.exists():
                shutil.rmtree(p, ignore_errors=True)


def compute_stable_snapshot_sha256(manifest: SnapshotManifest) -> str:
    """Compute I1-stable snapshot content sha256 excluding physical file-level sidecar_fingerprint."""
    payload = manifest.to_dict()
    for volatile in ("content_sha256", "snapshot_id", "created_at"):
        payload.pop(volatile, None)
    pit = dict(payload.get("pit_metadata") or {})
    pit.pop("sidecar_fingerprint", None)
    if isinstance(pit.get("market_db"), Mapping):
        mdb = dict(pit["market_db"])
        mdb.pop("sidecar_fingerprint", None)
        pit["market_db"] = mdb
    payload["pit_metadata"] = pit
    return canonical_json_sha256(payload)


def read_backtest_snapshot_manifest(snapshot_dir: str | Path) -> SnapshotManifest:
    """Read and verify a backtest snapshot manifest and all on-disk partition digests."""
    snap_path = _reject_unsafe_path(snapshot_dir, "snapshot_dir")
    if snap_path.is_symlink() or not snap_path.is_dir():
        raise SnapshotExportError(f"snapshot_dir must be an existing non-symlink directory: {snap_path}")
    m_path = snap_path / MANIFEST_FILENAME
    if m_path.is_symlink() or not m_path.is_file() or not stat.S_ISREG(m_path.lstat().st_mode):
        raise SnapshotExportError(f"Snapshot manifest missing or not a regular file: {m_path}")
    try:
        return read_snapshot_manifest(m_path, verify_hash=True, root_dir=snap_path)
    except ContractValidationError as exc:
        raise SnapshotExportError(f"Snapshot manifest verification failed: {exc}") from exc


def export_backtest_snapshot(
    signal_pack: str | Path, execution_dir: str | Path, *, slot: Any,
    market_db: str | Path | None = None, data_bindings: dict[str, Any] | None = None,
    start_date: str | None = None, end_date: str | None = None,
    tables: Sequence[str] | None = None, view: str | None = None,
) -> BacktestSnapshotResult:
    """Export concrete-contract Parquet bars and manifest to <execution_dir>/job/snapshot/."""
    _, job_dir, snap_dir = _validate_execution_dir(execution_dir)
    sig_manifest, identity, instruments, min_session, max_session = _load_v2_signal_pack(signal_pack)
    resolved_slot = _resolve_slot(slot, identity)
    eff_start = start_date.strip() if isinstance(start_date, str) and start_date.strip() else min_session
    eff_end = end_date.strip() if isinstance(end_date, str) and end_date.strip() else max_session
    try:
        d_start, d_end = date.fromisoformat(eff_start), date.fromisoformat(eff_end)
    except ValueError as exc:
        raise SnapshotExportError(f"Invalid snapshot date bounds ({eff_start!r}, {eff_end!r}): {exc}") from exc
    if d_start > d_end:
        raise SnapshotExportError(f"start_date ({eff_start}) must not exceed end_date ({eff_end})")
    window = {"start": d_start.isoformat(), "feature_end": d_end.isoformat(), "label_end": d_end.isoformat()}
    eff_view = str(view).strip() if view is not None else str(getattr(getattr(resolved_slot, "bar_feed", None), "view", "ETH"))

    db_target: str | Path = identity["db_id"] if market_db is None else market_db
    frames, profile_source, sidecar_fp, db_meta, bucket_strategy = _load_verified_contract_bars(
        db_target, identity=identity, instruments=instruments, frequency=sig_manifest.frequency,
        start=d_start, cutoff=d_end, slot=resolved_slot, view=eff_view, tables=tables, data_bindings=data_bindings,
    )
    extra_meta = {
        "db_id": identity["db_id"], "profile_hash": identity["profile_hash"], "profile_source": profile_source,
        "sidecar_fingerprint": sidecar_fp, "slot_id": identity["slot_id"], "calendar_hash": identity["calendar_hash"],
        "instruments": list(instruments), "signal_bundle_hash": sig_manifest.bundle_hash,
        "signal_manifest_hash": sig_manifest.manifest_hash,
        "view": eff_view, "bucket_strategy": bucket_strategy,
        "market_db": db_meta,
    }
    with tempfile.TemporaryDirectory(prefix="backtest-snapshot-stage-") as tmp_str:
        stage_dir = Path(tmp_str)
        try:
            ParquetSnapshotExporter().export_snapshot(
                stage_dir, date_window=window, mode="general", frames=frames, market_slot=resolved_slot,
                instruments=instruments, frequency=sig_manifest.frequency, view=eff_view,
                require_remote_enabled=False, extra_pit_metadata=extra_meta,
                allow_slot_bar_feed_fallback=False, pre_filtered_calendar_tables=tuple(frames),
                market_db_profile_hash=identity["profile_hash"],
            )
            read_snapshot_manifest(stage_dir / MANIFEST_FILENAME, verify_hash=True, root_dir=stage_dir)
        except (ContractValidationError, MarketDbProfileError, OSError, ValueError) as exc:
            raise SnapshotExportError(f"Snapshot export failed: {exc}") from exc
        _validate_execution_dir(execution_dir)
        _publish_staged_snapshot(stage_dir, job_dir, snap_dir)

    verified = read_backtest_snapshot_manifest(snap_dir)
    return BacktestSnapshotResult(
        snapshot_dir=snap_dir, manifest_path=snap_dir / MANIFEST_FILENAME, manifest=verified,
        manifest_sha256=compute_stable_snapshot_sha256(verified), instruments=instruments, date_window=window,
    )


__all__ = [
    "BacktestSnapshotResult", "JOB_DIRNAME", "MANIFEST_FILENAME", "SNAPSHOT_DIRNAME",
    "SnapshotExportError", "compute_stable_snapshot_sha256", "export_backtest_snapshot",
    "read_backtest_snapshot_manifest", "select_contract_grid_bars",
]
