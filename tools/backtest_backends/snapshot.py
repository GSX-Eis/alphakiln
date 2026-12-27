"""Read-only Parquet snapshot export for external backtest backends (v2 signal packs)."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import date, datetime
import hmac, json, os, secrets, stat, tempfile
from numbers import Integral
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from targets._contracts.manifest import DeployArtifactManifest, verify_deploy_manifest
from targets._contracts.normalization import (
    DEPLOY_MANIFEST_FILENAME, DeployTargetError, TARGET_ARTIFACT_INTEGRITY_FAILED,
)
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from targets.signal_export.schema import (
    SIGNAL_EXPORT_SCHEMA_VERSION_V2, SIGNAL_EXPORT_TARGET_ID,
    resolve_slot_calendar_hash, validate_instruments_for_market_profile, validate_market_identity_mapping,
)
from tools.backtest_backends.registry import BacktestBackendError
from tools.remote.contracts import ContractValidationError, SnapshotFileEntry, SnapshotManifest, validate_relative_path
from tools.remote.manifest import (
    canonical_json_sha256, compute_manifest_content_sha256, read_snapshot_manifest, sha256_file, write_snapshot_manifest,
)
from tools.remote.snapshot_export import (
    ParquetSnapshotExporter, _L2_SEQ_COLS, _SAFE_TABLE_RE, _default_bar_end_utc, _default_cutoff_utc,
    _localize_duckdb_utc_ns, _parse_cutoff_utc, _parse_strict_utc_ns, _validate_l2_input_order,
)
from utils.bars.catalog import BarCatalog
from utils.bars.metadata import calendar_name
from utils.market_db.bindings import open_market_db, resolve_market_db_path
from utils.market_db.errors import MarketDbProfileError
from utils.market_db.storage import _read_sidecar, market_db_sidecar_path
from utils.market_db.validation import (
    market_db_calendar_bounds, validate_market_db_calendar, validate_market_db_metadata,
)
from utils.protected_paths import (
    assert_lstat_id, cleanup_owned_tree_at, cleanup_owned_tree_path, copy_regular_file_exclusive_path,
    ensure_dir_identity_path, mkdir_temp_at, open_anchored_dir, pin_directory_path, read_file_at,
    read_regular_file_path_with_id, supports_anchored_dir_fd, verify_file_digest_at,
    verify_file_digest_path, verify_owned_tree_at, verify_owned_tree_path,
)
from utils.slots import SlotConfig
from utils.time_axis import BarSchedule, Frequency

JOB_DIRNAME, SNAPSHOT_DIRNAME, MANIFEST_FILENAME = "job", "snapshot", "manifest.json"
SNAPSHOT_ROLE_BARS, SNAPSHOT_ROLE_FUNDING_RATES, SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, SNAPSHOT_ROLE_ORDERBOOK_L2, SNAPSHOT_ROLE_PIT_EVENTS = (
    "bars", "funding_rates", "mark_and_index_bars", "orderbook_l2", "pit_events",
)
AUX_SNAPSHOT_ROLES: frozenset[str] = frozenset({SNAPSHOT_ROLE_FUNDING_RATES, SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, SNAPSHOT_ROLE_ORDERBOOK_L2, SNAPSHOT_ROLE_PIT_EVENTS})
BACKTEST_SNAPSHOT_ROLES: frozenset[str] = frozenset({SNAPSHOT_ROLE_BARS, *AUX_SNAPSHOT_ROLES})
SNAPSHOT_CLOCK_CONTRACT: dict[str, str] = {
    "market_clock": "timestamp_utc (bar_start UTC ns), end_utc (bar_end UTC ns)",
    "settlement_clock": "timestamp_utc / settlement_ts_utc (UTC ns settlement instant)",
    "event_clock": "event_ts_utc (UTC ns event occurrence instant)",
    "knowledge_clock": "available_at_utc (UTC ns PIT availability instant, strictly <= cutoff_utc)",
}
_INT_SQL_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "INT", "INT4", "INT8"})
_L2_WIDE_COLS, _L2_LONG_COLS = frozenset({"bid_prices", "bid_sizes", "ask_prices", "ask_sizes"}), frozenset({"side", "price", "size"})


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


def _complete_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy partitions may omit the flag. Filter each partition before concatenation."""
    return df.loc[df["is_complete"].eq(True).fillna(False)] if "is_complete" in df else df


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
    work = _complete_bars(df)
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


def resolve_backtest_snapshot_tables(tables: Mapping[str, Any]) -> dict[str, list[tuple[str, Mapping[str, Any]]]]:
    """Group manifest tables strictly by explicit role (legacy single-table 'data' maps to 'bars')."""
    if not isinstance(tables, Mapping) or not tables:
        raise SnapshotExportError("Snapshot manifest contains no tables")
    entries = sorted(tables.items(), key=lambda kv: str(kv[0]))
    if len(entries) == 1:
        t0, info0 = entries[0]
        if isinstance(info0, Mapping) and isinstance(info0.get("relpath"), str) and info0["relpath"].strip() and info0.get("role") == "data":
            return {SNAPSHOT_ROLE_BARS: [(str(t0), info0)]}
    by_role: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
    for tname, info in entries:
        if not isinstance(info, Mapping) or not isinstance(info.get("relpath"), str) or not info["relpath"].strip():
            raise SnapshotExportError(f"Snapshot table {tname!r} missing valid relpath")
        raw_role = info.get("role")
        if not isinstance(raw_role, str) or raw_role not in BACKTEST_SNAPSHOT_ROLES:
            raise SnapshotExportError(f"Snapshot table {tname!r} has missing or unsupported role {raw_role!r}; expected {sorted(BACKTEST_SNAPSHOT_ROLES)}")
        by_role.setdefault(raw_role, []).append((str(tname), info))
    if not by_role.get(SNAPSHOT_ROLE_BARS):
        raise SnapshotExportError("Snapshot manifest contains no tables with role='bars'")
    if dup := [r for r in AUX_SNAPSHOT_ROLES if len(by_role.get(r, ())) > 1]:
        raise SnapshotExportError(f"Snapshot manifest contains multiple tables for auxiliary role(s): {sorted(dup)}")
    return by_role


def _normalize_aux_request(aux_tables: Mapping[str, str | pd.DataFrame] | Sequence[str] | None) -> dict[str, str | pd.DataFrame]:
    if aux_tables is None:
        return {}
    items = list(aux_tables.items()) if isinstance(aux_tables, Mapping) else ([(str(n), str(n)) for n in aux_tables] if isinstance(aux_tables, Sequence) and not isinstance(aux_tables, (str, bytes)) else None)
    if items is None:
        raise SnapshotExportError("aux_tables must be a mapping or sequence of auxiliary role names")
    out: dict[str, str | pd.DataFrame] = {}
    for raw_role, src in items:
        role = raw_role.strip() if isinstance(raw_role, str) else ""
        if role not in AUX_SNAPSHOT_ROLES:
            raise SnapshotExportError(f"Unsupported auxiliary snapshot role {raw_role!r}; expected {sorted(AUX_SNAPSHOT_ROLES)}")
        if not ((isinstance(src, str) and src.strip()) or isinstance(src, pd.DataFrame)):
            raise SnapshotExportError(f"aux_tables[{role!r}] must be a non-empty DuckDB table name or DataFrame")
        out[role] = src.strip() if isinstance(src, str) else src
    return out


def _prepare_aux_frame(
    role: str, df: pd.DataFrame, *, instruments: Sequence[str],
    start: date, end: date, start_utc: pd.Timestamp, cutoff_utc: pd.Timestamp,
    bar_end_cutoff_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Validate and UTC-nanosecond-window an auxiliary table without BarSchedule grid filtering."""
    if role == SNAPSHOT_ROLE_MARK_AND_INDEX_BARS:
        df = _complete_bars(df)
    cols, work, inst_set = set(df.columns), df.copy(), {str(i) for i in instruments}
    start_ns, cutoff_ns = int(start_utc.as_unit("ns").value), int(cutoff_utc.as_unit("ns").value)
    bar_end_ns = int((bar_end_cutoff_utc or cutoff_utc).as_unit("ns").value)

    def _norm_ts(col: str) -> pd.DatetimeIndex:
        try:
            work[col] = idx = _parse_strict_utc_ns(work[col], col_name=f"{role}.{col}")
        except ContractValidationError as exc:
            raise SnapshotExportError(str(exc)) from exc
        return idx

    if role == SNAPSHOT_ROLE_PIT_EVENTS:
        if missing := {"event_ts_utc", "available_at_utc"} - cols:
            raise SnapshotExportError(f"pit_events missing required column(s): {sorted(missing)}")
        if "instrument_id" in cols:
            work = work.loc[work["instrument_id"].isna() | work["instrument_id"].astype(str).isin(inst_set)].copy()
        ev_idx, av_idx = _norm_ts("event_ts_utc"), _norm_ts("available_at_utc")
        out = work.loc[(av_idx.asi8 <= cutoff_ns) & ((av_idx.asi8 >= start_ns) | (ev_idx.asi8 >= start_ns))].copy().reset_index(drop=True)
        owner_ts = pd.DatetimeIndex(out["available_at_utc"])
    else:
        if missing := {"instrument_id", "timestamp_utc"} - cols:
            raise SnapshotExportError(f"{role} missing required column(s): {sorted(missing)}")
        if (role == SNAPSHOT_ROLE_FUNDING_RATES and "funding_rate" not in cols) or (role == SNAPSHOT_ROLE_MARK_AND_INDEX_BARS and "mark_close" not in cols and "close" not in cols) or (role == SNAPSHOT_ROLE_ORDERBOOK_L2 and not (_L2_WIDE_COLS.issubset(cols) or _L2_LONG_COLS.issubset(cols))):
            raise SnapshotExportError(f"{role} missing required role-specific columns")
        work = work.loc[work["instrument_id"].astype(str).isin(inst_set)].copy()
        ts_idx = _norm_ts("timestamp_utc")
        if role == SNAPSHOT_ROLE_ORDERBOOK_L2:
            try:
                _validate_l2_input_order(work, ts_idx.asi8, wide=_L2_WIDE_COLS.issubset(cols))
            except ContractValidationError as exc:
                raise SnapshotExportError(str(exc)) from exc
        end_ok: Any = True
        if "end_utc" in cols:
            end_idx = _norm_ts("end_utc")
            if len(end_idx) and bool(np.any(end_idx.asi8 <= ts_idx.asi8)):
                raise SnapshotExportError(f"{role}.end_utc must be strictly greater than timestamp_utc")
            if role == SNAPSHOT_ROLE_MARK_AND_INDEX_BARS:
                end_ok = end_idx.asi8 <= bar_end_ns
        avail_limit_ns = bar_end_ns if role == SNAPSHOT_ROLE_MARK_AND_INDEX_BARS else cutoff_ns
        settle_ok = (_norm_ts("settlement_ts_utc").asi8 <= cutoff_ns) if "settlement_ts_utc" in cols else True
        avail_ok: Any = True
        if "available_at_utc" in cols:
            av_ns = _norm_ts("available_at_utc").asi8
            if role == SNAPSHOT_ROLE_ORDERBOOK_L2 and not _L2_WIDE_COLS.issubset(cols) and len(work):
                av_ns = pd.Series(np.maximum(ts_idx.asi8, av_ns)).groupby([work["instrument_id"].astype(str).str.strip().to_numpy(), ts_idx.asi8]).transform("max").to_numpy(dtype=np.int64)
            avail_ok = av_ns <= avail_limit_ns
        keep = (ts_idx.asi8 >= start_ns) & (ts_idx.asi8 <= cutoff_ns) & end_ok & settle_ok & avail_ok
        out = work.loc[keep].copy().reset_index(drop=True)
        if role == SNAPSHOT_ROLE_FUNDING_RATES and not out.empty:
            rates = pd.to_numeric(out["funding_rate"], errors="coerce")
            if rates.isna().any() or not bool(np.all(np.isfinite(rates.to_numpy(dtype="float64")))):
                raise SnapshotExportError("funding_rates.funding_rate contains null or non-finite values")
        owner_ts = pd.DatetimeIndex(out["timestamp_utc"])
    out.attrs["_pre_filtered_session_dates"] = tuple(max(start, min(end, ts.date())) for ts in owner_ts)
    return out


def _finalize_l2_partition(
    raw_pq: Path, stage_dir: Path, tbl_name: str, *, row_count: int, has_avail: bool,
    min_d: date | None, max_d: date | None, end: date,
    schema_cols: Sequence[tuple[str, str]], parsed_cutoff_utc: pd.Timestamp | None,
) -> tuple[str, SnapshotFileEntry, dict[str, Any]]:
    sha, sdir = sha256_file(raw_pq), _SAFE_TABLE_RE.sub("_", tbl_name.strip()).strip("._") or "orderbook_l2"
    relpath = f"partitions/{sdir}/part-{sha[:16]}.parquet"; dest = stage_dir / relpath; dest.parent.mkdir(parents=True, exist_ok=True); os.replace(raw_pq, dest)
    meta: dict[str, Any] = {
        "relpath": relpath, "sha256": sha, "role": SNAPSHOT_ROLE_ORDERBOOK_L2, "row_count": int(row_count),
        "date_column": "timestamp_utc", "pit_columns": ["timestamp_utc"] + (["available_at_utc"] if has_avail else []),
        "is_static": False, "min_date": min_d.isoformat() if min_d else None, "max_date": max_d.isoformat() if max_d else None,
        "cutoff_date": end.isoformat(), "price_scale": "raw", "schema": [{"name": n, "dtype": t} for n, t in schema_cols],
        **({"cutoff_utc": parsed_cutoff_utc.isoformat()} if parsed_cutoff_utc is not None else {}),
    }
    return tbl_name, SnapshotFileEntry(relpath=relpath, sha256=sha, size_bytes=dest.stat().st_size, role=SNAPSHOT_ROLE_ORDERBOOK_L2, table=tbl_name), meta


def _external_sort_l2_parquet(conn: Any, raw_pq: Path, stage_dir: Path, tbl_name: str, *, has_avail: bool) -> None:
    """Losslessly external-sort an L2 Parquet by (avail_ns, timestamp_utc_ns, instrument_id) using int64 ns clocks."""
    in_i64, out_i64, restored = (stage_dir / f".l2_{k}_{tbl_name}.parquet" for k in ("in64", "out64", "ns"))
    pf = pq.ParquetFile(raw_pq); ns_t, w_in, w_out, off = pa.timestamp("ns", tz="UTC"), None, None, 0
    ts_i, av_i = pf.schema_arrow.get_field_index("timestamp_utc"), (pf.schema_arrow.get_field_index("available_at_utc") if has_avail else -1)
    try:
        for rb in pf.iter_batches(batch_size=1024):
            t = pa.Table.from_batches([rb]); ts64 = pc.cast(t.column(ts_i), pa.int64()); t = t.set_column(ts_i, "timestamp_utc", ts64)
            eff64 = ts64
            if av_i >= 0: av64 = pc.cast(t.column(av_i), pa.int64()); t = t.set_column(av_i, "available_at_utc", av64); eff64 = pc.max_element_wise(ts64, av64)
            t = t.append_column("_ak_avail_ns", eff64).append_column("_ak_ord", pa.array(range(off, off + len(rb)), type=pa.int64())); off += len(rb)
            w_in = w_in or pq.ParquetWriter(in_i64, t.schema, compression="snappy"); w_in.write_table(t)
        if w_in is not None: w_in.close(); w_in = None
        in_q, out_q = str(in_i64).replace("'", "''"), str(out_i64).replace("'", "''")
        conn.execute(f"COPY (SELECT * EXCLUDE (_ak_avail_ns, _ak_ord, _ak_fav) FROM (SELECT *, MAX(_ak_avail_ns) OVER (PARTITION BY \"instrument_id\", \"timestamp_utc\") AS _ak_fav FROM read_parquet('{in_q}')) ORDER BY _ak_fav, \"timestamp_utc\", \"instrument_id\", _ak_ord) TO '{out_q}' (FORMAT PARQUET, COMPRESSION SNAPPY)")
        for rb in pq.ParquetFile(out_i64).iter_batches(batch_size=1024):
            t = pa.Table.from_batches([rb]).set_column(ts_i, pa.field("timestamp_utc", ns_t), pc.cast(rb.column(ts_i), ns_t))
            if av_i >= 0: t = t.set_column(av_i, pa.field("available_at_utc", ns_t), pc.cast(rb.column(av_i), ns_t))
            w_out = w_out or pq.ParquetWriter(restored, t.schema, compression="snappy"); w_out.write_table(t)
        if w_out is not None: w_out.close(); w_out = None
        os.replace(restored, raw_pq)
    finally:
        for w in (w_in, w_out):
            if w is not None: w.close()
        for tmp_p in (in_i64, out_i64, restored): tmp_p.unlink(missing_ok=True)


def _arrow_col_utc_ns(arr: pa.Array | pa.ChunkedArray, col_name: str, sql_type: str) -> tuple[pa.Array, np.ndarray]:
    ns_t = pa.timestamp("ns", tz="UTC")
    if pa.types.is_timestamp(arr.type):
        if arr.null_count: raise SnapshotExportError(f"Null timestamp in PIT column {col_name!r}")
        if arr.type.tz is None and sql_type != "TIMESTAMP_NS": raise SnapshotExportError(f"PIT column {col_name!r} must be timezone-aware UTC, got naive {sql_type}")
        i64 = pc.cast(arr, pa.int64()) if arr.type.tz is None else pc.cast(pc.cast(arr, ns_t), pa.int64())
        return pc.cast(i64, ns_t), i64.to_numpy(zero_copy_only=False)
    try: idx = _parse_strict_utc_ns(arr.to_pandas(), col_name=col_name)
    except ContractValidationError as exc: raise SnapshotExportError(str(exc)) from exc
    return pa.array(idx.asi8, type=ns_t), idx.asi8


def _stream_duckdb_l2_partition(
    conn: Any, tbl_name: str, desc: Sequence[tuple[Any, ...]], stage_dir: Path, *,
    instruments: Sequence[str], start: date, end: date, start_utc: pd.Timestamp,
    cutoff_utc: pd.Timestamp, parsed_cutoff_utc: pd.Timestamp | None,
) -> tuple[str, SnapshotFileEntry, dict[str, Any]]:
    """Push window/instrument filters into DuckDB and stream orderbook_l2 to Parquet in O(#instruments) memory."""
    col_types = {str(r[0]): str(r[1]).upper() for r in desc}
    cols, seq_col, wide = set(col_types), next((c for c in _L2_SEQ_COLS if c in col_types), None), _L2_WIDE_COLS.issubset(col_types)
    if not {"instrument_id", "timestamp_utc"}.issubset(cols) or seq_col is None or not (wide or _L2_LONG_COLS.issubset(cols)):
        raise SnapshotExportError("orderbook_l2 missing required columns")
    qtbl, clauses, params = tbl_name.replace('"', '""'), ([f'"instrument_id" IN ({", ".join("?" for _ in instruments)})'] if instruments else ["1 = 0"]), list(instruments)
    us_pad, has_av, ns_t = pd.Timedelta(microseconds=1), "available_at_utc" in cols, pa.timestamp("ns", tz="UTC")
    pred_cols = (("timestamp_utc", start_utc, cutoff_utc), ("available_at_utc", None, cutoff_utc)) if wide else (("timestamp_utc", start_utc, cutoff_utc),)
    for col, lb, ub in pred_cols:
        if (st := col_types.get(col)) is None: continue
        is_tz, is_ns = ("TIME ZONE" in st or "TIMESTAMPTZ" in st), (st == "TIMESTAMP_NS")
        if (cast_t := "TIMESTAMPTZ" if is_tz else ("TIMESTAMP_NS" if is_ns else ("TIMESTAMP" if st.startswith("TIMESTAMP") else None))) is not None:
            fmt = (lambda t: t.isoformat()) if is_tz else (lambda t: t.tz_localize(None).isoformat())
            if lb is not None: clauses.append(f'"{col}" >= CAST(? AS {cast_t})'); params.append(fmt(lb if is_ns else lb - us_pad))
            clauses.append(f'"{col}" <= CAST(? AS {cast_t})'); params.append(fmt(ub if is_ns else ub + us_pad))
    sql, start_ns, cutoff_ns = f'SELECT * FROM main."{qtbl}" WHERE {" AND ".join(clauses)}', int(start_utc.as_unit("ns").value), int(cutoff_utc.as_unit("ns").value)
    raw_pq, writer, prev_state, pending_long = stage_dir / f".stream_{tbl_name}.parquet", None, {}, {}
    row_count, min_d, max_d, last_key, g_sorted = 0, None, None, None, True
    res_q = conn.execute(sql, params)
    reader = res_q.to_arrow_reader(batch_size=1024) if hasattr(res_q, "to_arrow_reader") else res_q.fetch_record_batch(1024)
    out_schema = pa.schema([pa.field(f.name, ns_t) if f.name in ("timestamp_utc", "available_at_utc") else f for f in reader.schema])
    ts_ci, av_ci = out_schema.get_field_index("timestamp_utc"), (out_schema.get_field_index("available_at_utc") if has_av else -1)

    def _chk_seq(inst: str, t_ns: int, rseq: Any) -> int:
        if rseq is None or isinstance(rseq, bool) or not isinstance(rseq, Integral): raise SnapshotExportError(f"orderbook_l2 {inst}: invalid sequence {rseq!r}")
        seq = int(rseq)
        if (prev := prev_state.get(inst)) is not None and (t_ns <= prev[0] or seq != prev[1] + 1): raise SnapshotExportError(f"orderbook_l2 out-of-order ts or sequence gap for {inst}")
        prev_state[inst] = (t_ns, seq); return seq

    def _emit(t_out: pa.Table, k_ts: np.ndarray, k_av: np.ndarray, k_inst: np.ndarray) -> None:
        nonlocal writer, row_count, min_d, max_d, last_key, g_sorted
        if t_out.num_rows == 0: return
        if g_sorted and ((last_key is not None and (int(k_av[0]), int(k_ts[0]), str(k_inst[0])) < last_key) or (len(k_ts) > 1 and bool(np.any((k_av[1:] < k_av[:-1]) | ((k_av[1:] == k_av[:-1]) & (k_ts[1:] < k_ts[:-1])) | ((k_av[1:] == k_av[:-1]) & (k_ts[1:] == k_ts[:-1]) & (k_inst[1:] < k_inst[:-1])))))):
            g_sorted = False
        last_key, row_count = (int(k_av[-1]), int(k_ts[-1]), str(k_inst[-1])), row_count + t_out.num_rows
        lo_d, hi_d = (max(start, min(end, pd.Timestamp(int(v), tz="UTC").date())) for v in (k_ts.min(), k_ts.max()))
        min_d, max_d = (min(min_d, lo_d) if min_d else lo_d), (max(max_d, hi_d) if max_d else hi_d)
        writer = writer or pq.ParquetWriter(raw_pq, out_schema, compression="snappy"); writer.write_table(t_out)

    def _flush_long(inst: str) -> None:
        f_ts, f_seq, f_av, chunks = pending_long.pop(inst)
        if f_av > cutoff_ns: return
        _chk_seq(inst, f_ts, f_seq)
        ft = pa.concat_tables(chunks) if len(chunks) > 1 else chunks[0]
        _emit(ft, np.full(ft.num_rows, f_ts, dtype=np.int64), np.full(ft.num_rows, f_av, dtype=np.int64), np.full(ft.num_rows, inst, dtype=object))

    try:
        for batch in reader:
            if batch.num_rows == 0: continue
            tbl = pa.Table.from_batches([batch])
            ts_pa, ts_arr = _arrow_col_utc_ns(tbl.column(ts_ci), "orderbook_l2.timestamp_utc", col_types["timestamp_utc"])
            tbl, av_arr = tbl.set_column(ts_ci, pa.field("timestamp_utc", ns_t), ts_pa), None
            if av_ci >= 0:
                av_pa, av_arr = _arrow_col_utc_ns(tbl.column(av_ci), "orderbook_l2.available_at_utc", col_types["available_at_utc"])
                tbl = tbl.set_column(av_ci, pa.field("available_at_utc", ns_t), av_pa)
            keep_m = (ts_arr >= start_ns) & (ts_arr <= cutoff_ns) & (av_arr <= cutoff_ns if (wide and av_arr is not None) else True)
            if not bool(np.any(keep_m)): continue
            if not bool(np.all(keep_m)):
                tbl, ts_arr = tbl.filter(pa.array(keep_m)), ts_arr[keep_m]
                if av_arr is not None: av_arr = av_arr[keep_m]
            insts, seqs = [str(v).strip() for v in tbl["instrument_id"].to_pylist()], tbl[seq_col].to_pylist()
            if wide:
                for i, (inst, rseq) in enumerate(zip(insts, seqs)): _chk_seq(inst, int(ts_arr[i]), rseq)
                _emit(tbl, ts_arr, np.maximum(ts_arr, av_arr) if av_arr is not None else ts_arr, np.array(insts, dtype=object))
            else:
                i, n = 0, tbl.num_rows
                while i < n:
                    inst, t_ns, rseq = insts[i], int(ts_arr[i]), seqs[i]
                    if rseq is None or isinstance(rseq, bool) or not isinstance(rseq, Integral): raise SnapshotExportError(f"orderbook_l2 {inst}: invalid sequence {rseq!r}")
                    seq, run_av, j = int(rseq), max(t_ns, int(av_arr[i])) if av_arr is not None else t_ns, i + 1
                    while j < n and insts[j] == inst and int(ts_arr[j]) == t_ns:
                        if seqs[j] is None or isinstance(seqs[j], bool) or not isinstance(seqs[j], Integral) or int(seqs[j]) != seq: raise SnapshotExportError(f"orderbook_l2 conflicting sequence for {inst} at {t_ns}")
                        if av_arr is not None: run_av = max(run_av, int(av_arr[j]))
                        j += 1
                    if (cur := pending_long.get(inst)) is not None and cur[0] != t_ns: _flush_long(inst); cur = None
                    if cur is None: pending_long[inst] = [t_ns, seq, run_av, [tbl.slice(i, j - i)]]
                    elif cur[1] != seq: raise SnapshotExportError(f"orderbook_l2 conflicting sequence for {inst} at {t_ns}")
                    else: cur[2] = max(cur[2], run_av); cur[3].append(tbl.slice(i, j - i))
                    i = j
        for inst in sorted(pending_long, key=lambda k: (pending_long[k][2], pending_long[k][0], k)): _flush_long(inst)
        if writer is None: pq.write_table(pa.Table.from_pydict({f.name: pa.array([], type=f.type) for f in out_schema}, schema=out_schema), raw_pq, compression="snappy")
        else: writer.close(); writer = None
        if not g_sorted and row_count > 1: _external_sort_l2_parquet(conn, raw_pq, stage_dir, tbl_name, has_avail=has_av)
    finally:
        if writer is not None: writer.close()
    return _finalize_l2_partition(raw_pq, stage_dir, tbl_name, row_count=row_count, has_avail=has_av, min_d=min_d, max_d=max_d, end=end, schema_cols=[(f.name, str(f.type)) for f in out_schema], parsed_cutoff_utc=parsed_cutoff_utc)


def _write_l2_frame_partition(df: pd.DataFrame, tbl_name: str, stage_dir: Path, *, start: date, end: date, parsed_cutoff_utc: pd.Timestamp | None) -> tuple[str, SnapshotFileEntry, dict[str, Any]]:
    has_av, min_d, max_d, raw_pq = "available_at_utc" in df.columns, None, None, stage_dir / f".frame_{tbl_name}.parquet"
    if not df.empty:
        k_ts, inst_arr = pd.DatetimeIndex(df["timestamp_utc"]).as_unit("ns").asi8, df["instrument_id"].astype(str).str.strip().to_numpy()
        k_av = np.maximum(k_ts, pd.DatetimeIndex(df["available_at_utc"]).as_unit("ns").asi8) if has_av else k_ts
        if has_av and not _L2_WIDE_COLS.issubset(df.columns):
            k_av = pd.Series(k_av).groupby([inst_arr, k_ts]).transform("max").to_numpy(dtype=np.int64)
        df = df.iloc[np.lexsort((inst_arr, k_ts, k_av))].reset_index(drop=True)
        min_d, max_d = (max(start, min(end, pd.Timestamp(int(v), tz="UTC").date())) for v in (k_ts.min(), k_ts.max()))
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), raw_pq, compression="snappy")
    return _finalize_l2_partition(raw_pq, stage_dir, tbl_name, row_count=len(df), has_avail=has_av, min_d=min_d, max_d=max_d, end=end, schema_cols=[(str(c), str(df[c].dtype)) for c in df.columns], parsed_cutoff_utc=parsed_cutoff_utc)


def _load_verified_contract_bars(
    db_target: str | Path, *, identity: Mapping[str, str], instruments: Sequence[str],
    frequency: str, start: date, cutoff: date, slot: Any, view: str,
    tables: Sequence[str] | None, data_bindings: dict[str, Any] | None,
    aux_db_tables: Mapping[str, str] | None = None,
    l2_stream_ctx: tuple[Path, pd.Timestamp, pd.Timestamp, pd.Timestamp | None] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, tuple[str, pd.DataFrame]], tuple[str, SnapshotFileEntry, dict[str, Any]] | None, str, dict[str, int | str] | None, dict[str, Any], str]:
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

            loaded_aux: dict[str, tuple[str, pd.DataFrame]] = {}; streamed_l2: tuple[str, SnapshotFileEntry, dict[str, Any]] | None = None
            for aux_role, tbl_name in sorted((aux_db_tables or {}).items()):
                if tbl_name not in all_tables: raise SnapshotExportError(f"Requested auxiliary market_db table {tbl_name!r} for role {aux_role!r} not found")
                qtbl = tbl_name.replace('"', '""'); aux_desc = conn.execute(f'DESCRIBE main."{qtbl}"').fetchall()
                if aux_role == SNAPSHOT_ROLE_ORDERBOOK_L2 and l2_stream_ctx is not None:
                    s_dir, s_utc, c_utc, p_cut = l2_stream_ctx
                    streamed_l2 = _stream_duckdb_l2_partition(conn, tbl_name, aux_desc, s_dir, instruments=instruments, start=start, end=cutoff, start_utc=s_utc, cutoff_utc=c_utc, parsed_cutoff_utc=p_cut)
                else:
                    raw_aux = conn.execute(f'SELECT * FROM main."{qtbl}" WHERE "instrument_id" IN ({", ".join("?" for _ in instruments)})', list(instruments)).df() if ("instrument_id" in {str(r[0]) for r in aux_desc} and aux_role != SNAPSHOT_ROLE_PIT_EVENTS) else conn.execute(f'SELECT * FROM main."{qtbl}"').df()
                    loaded_aux[aux_role] = (tbl_name, _localize_duckdb_utc_ns(raw_aux, aux_desc))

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
            return frames, loaded_aux, streamed_l2, profile_source, sidecar_fp, db_meta, bucket_strategy
    except SnapshotExportError:
        raise
    except (MarketDbProfileError, DeployTargetError, OSError, ValueError) as exc:
        raise SnapshotExportError(f"Market DB read-only identity verification failed: {exc}") from exc


def _parse_existing_manifest(
    raw: bytes, *, snap_name: str, expected_manifest: Literal["snapshot", "signal_pack"],
) -> tuple[str, list[tuple[str, int, str]]]:
    manifest_name = MANIFEST_FILENAME if expected_manifest == "snapshot" else DEPLOY_MANIFEST_FILENAME
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise SnapshotExportError(f"Refusing to replace unowned {expected_manifest} directory {snap_name}: invalid manifest")
    if expected_manifest == "snapshot":
        manifest = SnapshotManifest.from_dict(data)
        raw_no_hash = {k: v for k, v in data.items() if k != "content_sha256"}
        if not hmac.compare_digest(manifest.content_sha256, compute_manifest_content_sha256(manifest)) or not hmac.compare_digest(
            manifest.content_sha256, canonical_json_sha256(raw_no_hash),
        ):
            raise SnapshotExportError(f"Refusing to replace snapshot {snap_name}: manifest content_sha256 mismatch")
        return manifest_name, [(e.relpath, e.size_bytes, e.sha256) for e in manifest.files]
    if not data.get("manifest_hash"):
        raise SnapshotExportError(f"Refusing to replace unowned signal_pack directory {snap_name}: missing manifest_hash")
    dmanifest = DeployArtifactManifest.from_mapping(data)
    if dmanifest.target_id != SIGNAL_EXPORT_TARGET_ID:
        raise SnapshotExportError(f"Refusing to replace unowned signal_pack directory {snap_name}: unexpected target_id {dmanifest.target_id!r}")
    return manifest_name, [(e.path, e.size_bytes, e.sha256) for e in dmanifest.artifacts]


def _open_verified_snapshot(
    job_fd: int | None, job_root: Path, job_id: tuple[int, int], snap_name: str, *, protected: Sequence[Path],
    expected_manifest: Literal["snapshot", "signal_pack"] = "snapshot",
) -> tuple[int | None, tuple[int, int], frozenset[str], dict[str, tuple[int, int]] | None] | None:
    """Verify existing *snap_name* manifest + on-disk digests before swap; return verified file ids on non-``dir_fd``."""
    if expected_manifest not in ("snapshot", "signal_pack"):
        raise SnapshotExportError(f"Unsupported expected_manifest kind: {expected_manifest!r}")
    snap_fd: int | None = None
    snap_path = job_root / snap_name
    try:
        if job_fd is not None:
            snap_fd = os.open(snap_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=job_fd)
            sst = os.fstat(snap_fd)
            snap_id = (sst.st_dev, sst.st_ino)
        else:
            snap_id = assert_lstat_id(snap_path, is_dir=True, label=snap_name)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise SnapshotExportError(f"Refusing to replace unowned snapshot directory {snap_name}: {exc}") from exc
    try:
        manifest_name = MANIFEST_FILENAME if expected_manifest == "snapshot" else DEPLOY_MANIFEST_FILENAME
        if snap_fd is not None and job_fd is not None:
            if not _exists_at(snap_fd, manifest_name):
                raise SnapshotExportError(f"Refusing to replace unowned {expected_manifest} directory {snap_name}: missing {manifest_name}")
            raw_manifest = read_file_at(snap_fd, manifest_name, protected=protected, label=manifest_name)
            manifest_name, entries = _parse_existing_manifest(raw_manifest, snap_name=snap_name, expected_manifest=expected_manifest)
            for raw_rel, size_bytes, sha256_hex in entries:
                rel = validate_relative_path(raw_rel, error_cls=ContractValidationError)
                verify_file_digest_at(snap_fd, rel, expected_size=size_bytes, expected_sha256=sha256_hex, protected=protected, label="existing_snapshot")
            allowed = frozenset({manifest_name, *(raw_rel for raw_rel, _, _ in entries)})
            verify_owned_tree_at(job_fd, snap_name, allowed_relpaths=allowed, protected=protected, label="existing_snapshot", child_fd=snap_fd, expected_id=snap_id)
            return snap_fd, snap_id, allowed, None
        verified_file_ids: dict[str, tuple[int, int]] = {}
        with pin_directory_path(snap_path, snap_id, label="existing_snapshot") as (_, verify_snap):
            if not os.path.lexists(snap_path / manifest_name):
                raise SnapshotExportError(f"Refusing to replace unowned {expected_manifest} directory {snap_name}: missing {manifest_name}")
            raw_manifest, m_id = read_regular_file_path_with_id(snap_path / manifest_name, protected=protected, label=manifest_name)
            verified_file_ids[manifest_name] = m_id
            manifest_name, entries = _parse_existing_manifest(raw_manifest, snap_name=snap_name, expected_manifest=expected_manifest)
            for raw_rel, size_bytes, sha256_hex in entries:
                rel = validate_relative_path(raw_rel, error_cls=ContractValidationError)
                verified_file_ids[PurePosixPath(rel).as_posix()] = verify_file_digest_path(
                    snap_path, rel, expected_size=size_bytes, expected_sha256=sha256_hex, protected=protected, label="existing_snapshot",
                )
            verify_snap()
            allowed = frozenset({manifest_name, *(raw_rel for raw_rel, _, _ in entries)})
            verify_owned_tree_path(
                snap_path, allowed_relpaths=allowed, protected=protected, label="existing_snapshot",
                expected_id=snap_id, expected_parent_id=job_id, expected_file_ids=verified_file_ids,
            )
        return None, snap_id, allowed, verified_file_ids
    except (SnapshotExportError, ContractValidationError, DeployTargetError, OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        if snap_fd is not None: os.close(snap_fd)
        if isinstance(exc, SnapshotExportError): raise
        raise SnapshotExportError(f"Refusing to replace unowned {expected_manifest} directory {snap_name}: {exc}") from exc


def _exists_at(dir_fd: int, name: str) -> bool:
    try: os.stat(name, dir_fd=dir_fd, follow_symlinks=False); return True
    except FileNotFoundError: return False


def _collect_stage_relpaths(stage_dir: Path) -> frozenset[str]:
    rels: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(stage_dir, topdown=True, followlinks=False):
        rel_parent = Path(dirpath).relative_to(stage_dir)
        if any((Path(dirpath) / d).is_symlink() for d in dirnames):
            raise ValueError(f"Refusing symlink directory inside staged snapshot: {dirpath}")
        for fname in filenames:
            if not stat.S_ISREG((Path(dirpath) / fname).lstat().st_mode):
                raise ValueError(f"Refusing non-regular entry inside staged snapshot: {fname!r}")
            rels.add((rel_parent / fname).as_posix() if str(rel_parent) != "." else fname)
    return frozenset(rels)


def _copy_stage_into_fd(stage_dir: Path, dst_fd: int, relpaths: frozenset[str]) -> None:
    dir_flags, read_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    src_root_fd = os.open(stage_dir, dir_flags)
    try:
        for rel in sorted(relpaths):
            parts = PurePosixPath(rel).parts
            s_fds, d_fds, r_fd, w_fd = [src_root_fd], [dst_fd], None, None
            try:
                for seg in parts[:-1]:
                    s_fds.append(os.open(seg, dir_flags, dir_fd=s_fds[-1]))
                    try: os.mkdir(seg, 0o755, dir_fd=d_fds[-1])
                    except FileExistsError: pass
                    d_fds.append(os.open(seg, dir_flags, dir_fd=d_fds[-1]))
                pre = os.stat(parts[-1], dir_fd=s_fds[-1], follow_symlinks=False)
                if not stat.S_ISREG(pre.st_mode): raise ValueError(f"Staged snapshot entry is not a regular file: {rel!r}")
                r_fd = os.open(parts[-1], read_flags, dir_fd=s_fds[-1])
                rst = os.fstat(r_fd)
                if not stat.S_ISREG(rst.st_mode) or (rst.st_dev, rst.st_ino) != (pre.st_dev, pre.st_ino):
                    raise ValueError(f"Staged snapshot entry changed during copy: {rel!r}")
                w_fd = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=d_fds[-1])
                while chunk := os.read(r_fd, 1 << 20):
                    view, written = memoryview(chunk), 0
                    while written < len(chunk): written += os.write(w_fd, view[written:])
            finally:
                for fd in (w_fd, r_fd, *reversed(d_fds[1:]), *reversed(s_fds[1:])):
                    if fd is not None: os.close(fd)
    finally: os.close(src_root_fd)


def _copy_stage_into_path(
    stage_dir: Path, dst_root: Path, dst_id: tuple[int, int], relpaths: frozenset[str],
    copied_ids: dict[str, tuple[int, int]],
) -> None:
    """Bounded 1 MiB chunk copy from pinned *stage_dir* + nested subdirs into pinned *dst_root* with O_EXCL|O_BINARY."""
    with ExitStack() as stack:
        _, verify_src_root = stack.enter_context(pin_directory_path(stage_dir, label="snapshot_stage"))
        _, verify_dst_root = stack.enter_context(pin_directory_path(dst_root, dst_id, label="snapshot_sibling"))
        src_pins: dict[Path, Callable[[], None]] = {stage_dir: verify_src_root}
        dst_pins: dict[Path, Callable[[], None]] = {dst_root: verify_dst_root}
        for rel in sorted(relpaths):
            parts, src_cur, dst_cur = PurePosixPath(rel).parts, stage_dir, dst_root
            for seg in parts[:-1]:
                src_cur, dst_cur = src_cur / seg, dst_cur / seg
                if src_cur not in src_pins:
                    _, src_pins[src_cur] = stack.enter_context(pin_directory_path(src_cur, label=f"staged parent {rel!r}"))
                if dst_cur not in dst_pins:
                    try: os.mkdir(dst_cur, 0o755)
                    except FileExistsError: pass
                    _, dst_pins[dst_cur] = stack.enter_context(pin_directory_path(dst_cur, label=f"dest parent {rel!r}"))
            src_pins[src_cur](); dst_pins[dst_cur]()
            copied_ids[PurePosixPath(rel).as_posix()] = copy_regular_file_exclusive_path(
                src_cur / parts[-1], dst_cur / parts[-1], mode=0o644, label=rel,
            )


def _publish_staged_snapshot(
    stage_dir: Path, job_dir: Path, snap_dir: Path,
    *, stage_relpaths: frozenset[str] | None = None, protected: Sequence[Path] = (),
    expected_manifest: Literal["snapshot", "signal_pack"] = "snapshot",
) -> None:
    try:
        relpaths = _collect_stage_relpaths(stage_dir) if stage_relpaths is None else stage_relpaths
        use_dir_fd = supports_anchored_dir_fd()
        anchored_ctx = open_anchored_dir(job_dir, protected=protected, label="snapshot_job_dir", create=True) if use_dir_fd else None
        pin_job_ctx = None
        verify_job = None
        job_fd: int | None = None
        if anchored_ctx is not None:
            job_fd, job_resolved, job_id = anchored_ctx.__enter__()
        else:
            job_resolved, job_id = ensure_dir_identity_path(job_dir, protected=protected, label="snapshot_job_dir", create=True)
            pin_job_ctx = pin_directory_path(job_resolved, job_id, label="snapshot_job_dir")
            _, verify_job = pin_job_ctx.__enter__()
        sibling_fd: int | None = None
        backup_fd: int | None = None
        try:
            if job_fd is not None:
                sibling_name, sibling_fd, sibling_id = mkdir_temp_at(job_fd, ".snapshot_publish_", label="snapshot_sibling")
            else:
                sib_path = Path(tempfile.mkdtemp(prefix=".snapshot_publish_", dir=job_resolved))
                sibling_name, sibling_id = sib_path.name, assert_lstat_id(sib_path, is_dir=True, label="snapshot_sibling")
            backup_name = backup_id = old_relpaths = old_file_ids = None
            sibling_file_ids: dict[str, tuple[int, int]] = {}
            backup_moved = sibling_moved = preserve_backup = False

            def _swap(src: str, dst: str, expected_src_id: tuple[int, int], drift_msg: str) -> None:
                if job_fd is not None:
                    st = os.stat(src, dir_fd=job_fd, follow_symlinks=False)
                    if (st.st_dev, st.st_ino) != expected_src_id: raise ValueError(drift_msg)
                    os.rename(src, dst, src_dir_fd=job_fd, dst_dir_fd=job_fd)
                else:
                    if verify_job is not None: verify_job()
                    try: assert_lstat_id(job_resolved / src, expected_src_id, is_dir=True, label=src)
                    except ValueError as exc: raise ValueError(drift_msg) from exc
                    os.rename(job_resolved / src, job_resolved / dst)

            def _cleanup(
                name: str, allowed: frozenset[str], lbl: str, fd: int | None, eid: tuple[int, int] | None,
                file_ids: Mapping[str, tuple[int, int]] | None,
            ) -> None:
                if job_fd is not None:
                    cleanup_owned_tree_at(job_fd, name, allowed_relpaths=allowed, protected=protected, label=lbl, child_fd=fd, expected_id=eid)
                else:
                    if verify_job is not None: verify_job()
                    cleanup_owned_tree_path(
                        job_resolved / name, allowed_relpaths=allowed, protected=protected, label=lbl,
                        expected_id=eid, expected_parent_id=job_id, expected_file_ids=file_ids,
                    )

            try:
                if sibling_fd is not None: _copy_stage_into_fd(stage_dir, sibling_fd, relpaths)
                else: _copy_stage_into_path(stage_dir, job_resolved / sibling_name, sibling_id, relpaths, sibling_file_ids)
                if (verified_old := _open_verified_snapshot(job_fd, job_resolved, job_id, snap_dir.name, protected=protected, expected_manifest=expected_manifest)) is not None:
                    backup_fd, backup_id, old_relpaths, old_file_ids = verified_old
                    exists_fn = (lambda c: _exists_at(job_fd, c)) if job_fd is not None else (lambda c: os.path.lexists(job_resolved / c))
                    backup_name = next((c for _ in range(64) if not exists_fn(c := f".snapshot_backup_{secrets.token_hex(6)}")), None)
                    if backup_name is None: raise ValueError("Could not allocate unique snapshot backup name")
                    _swap(snap_dir.name, backup_name, backup_id, f"Snapshot directory drifted before swap: {snap_dir.name!r}")
                    backup_moved = True
                try:
                    _swap(sibling_name, snap_dir.name, sibling_id, f"Staged snapshot drifted before publish: {sibling_name!r}")
                    sibling_moved = True
                except (OSError, ValueError) as pub_exc:
                    if backup_moved and backup_name is not None and backup_id is not None:
                        try:
                            _swap(backup_name, snap_dir.name, backup_id, f"Snapshot backup drifted before restore: {backup_name!r}")
                            backup_moved, backup_name = False, None
                        except (OSError, ValueError) as rb_exc:
                            preserve_backup = True
                            raise SnapshotExportError(
                                f"Snapshot publish failed ({pub_exc}); rollback failed ({rb_exc}); preserved backup at {job_resolved / backup_name}"
                            ) from pub_exc
                    raise
            finally:
                try:
                    if not sibling_moved: _cleanup(sibling_name, relpaths, "snapshot_sibling", sibling_fd, sibling_id, sibling_file_ids)
                finally:
                    if sibling_fd is not None: os.close(sibling_fd)
                try:
                    if sibling_moved and backup_moved and not preserve_backup and backup_name is not None and old_relpaths is not None:
                        _cleanup(backup_name, old_relpaths, "snapshot_backup", backup_fd, backup_id, old_file_ids)
                finally:
                    if backup_fd is not None: os.close(backup_fd)
        finally:
            if pin_job_ctx is not None: pin_job_ctx.__exit__(None, None, None)
            if anchored_ctx is not None: anchored_ctx.__exit__(None, None, None)
    except SnapshotExportError: raise
    except (OSError, ValueError) as exc:
        raise SnapshotExportError(f"Snapshot publish failed safety check: {exc}") from exc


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
    aux_tables: Mapping[str, str | pd.DataFrame] | Sequence[str] | None = None,
    cutoff_utc: str | datetime | pd.Timestamp | None = None,
    protected: Sequence[Path] = (),
) -> BacktestSnapshotResult:
    """Export concrete-contract Parquet bars, optional aux tables, and manifest to <execution_dir>/job/snapshot/."""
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
    aux_req = _normalize_aux_request(aux_tables)
    try:
        parsed_cutoff_utc = _parse_cutoff_utc(cutoff_utc, field_name="cutoff_utc") if cutoff_utc is not None else None
    except ContractValidationError as exc:
        raise SnapshotExportError(str(exc)) from exc
    sess_idx = resolved_slot.calendar.sessions(d_start.isoformat(), d_end.isoformat()) if hasattr(resolved_slot.calendar, "sessions") else pd.DatetimeIndex([])
    first_s = resolved_slot.calendar.session_on(pd.Timestamp(sess_idx[0]).strftime("%Y-%m-%d"), eff_view) if len(sess_idx) > 0 and hasattr(resolved_slot.calendar, "session_on") else None
    start_utc = pd.Timestamp(first_s.segments[0][0]).tz_convert("UTC").as_unit("ns") if (first_s and first_s.segments) else pd.Timestamp(f"{d_start.isoformat()}T00:00:00Z").as_unit("ns")
    cal_tz = getattr(resolved_slot.calendar, "timezone", None)
    window_end_utc = _default_cutoff_utc(d_end, start=d_start, timezone_name=cal_tz, calendar=resolved_slot.calendar, calendar_view=eff_view)
    window_bar_end_utc = _default_bar_end_utc(d_end, start=d_start, timezone_name=cal_tz, calendar=resolved_slot.calendar, calendar_view=eff_view)
    eff_cutoff_utc = min(parsed_cutoff_utc, window_end_utc) if parsed_cutoff_utc is not None else window_end_utc
    eff_bar_end_utc = min(parsed_cutoff_utc, window_bar_end_utc) if parsed_cutoff_utc is not None else window_bar_end_utc
    aux_db_tables = {role: src for role, src in aux_req.items() if isinstance(src, str)}
    db_target: str | Path = identity["db_id"] if market_db is None else market_db
    with tempfile.TemporaryDirectory(prefix="backtest-snapshot-stage-") as tmp_str:
        stage_dir = Path(tmp_str)
        frames, loaded_aux, streamed_l2, profile_source, sidecar_fp, db_meta, bucket_strategy = _load_verified_contract_bars(
            db_target, identity=identity, instruments=instruments, frequency=sig_manifest.frequency,
            start=d_start, cutoff=d_end, slot=resolved_slot, view=eff_view, tables=tables, data_bindings=data_bindings,
            aux_db_tables=aux_db_tables or None, l2_stream_ctx=(stage_dir, start_utc, eff_cutoff_utc, parsed_cutoff_utc),
        )
        table_roles, all_frames = {tname: SNAPSHOT_ROLE_BARS for tname in frames}, dict(frames)
        for aux_role, src in sorted(aux_req.items()):
            if aux_role == SNAPSHOT_ROLE_ORDERBOOK_L2 and streamed_l2 is not None:
                if streamed_l2[0] in all_frames: raise SnapshotExportError(f"Auxiliary table name {streamed_l2[0]!r} (role={aux_role!r}) collides with existing snapshot table")
                continue
            tname, raw_aux_df = loaded_aux[aux_role] if isinstance(src, str) else (aux_role, src)
            if tname in all_frames: raise SnapshotExportError(f"Auxiliary table name {tname!r} (role={aux_role!r}) collides with existing snapshot table")
            prepared = _prepare_aux_frame(aux_role, raw_aux_df, instruments=instruments, start=d_start, end=d_end, start_utc=start_utc, cutoff_utc=eff_cutoff_utc, bar_end_cutoff_utc=eff_bar_end_utc)
            if aux_role == SNAPSHOT_ROLE_ORDERBOOK_L2:
                streamed_l2 = _write_l2_frame_partition(prepared, tname, stage_dir, start=d_start, end=d_end, parsed_cutoff_utc=parsed_cutoff_utc); continue
            all_frames[tname], table_roles[tname] = prepared, aux_role
        extra_meta = {"db_id": identity["db_id"], "profile_hash": identity["profile_hash"], "profile_source": profile_source, "sidecar_fingerprint": sidecar_fp, "slot_id": identity["slot_id"], "calendar_hash": identity["calendar_hash"], "instruments": list(instruments), "signal_bundle_hash": sig_manifest.bundle_hash, "signal_manifest_hash": sig_manifest.manifest_hash, "view": eff_view, "bucket_strategy": bucket_strategy, "clock_contract": dict(SNAPSHOT_CLOCK_CONTRACT), "market_db": db_meta}
        try:
            manifest = ParquetSnapshotExporter().export_snapshot(
                stage_dir, date_window=window, mode="general", frames=all_frames, market_slot=resolved_slot,
                instruments=instruments, frequency=sig_manifest.frequency, view=eff_view,
                require_remote_enabled=False, extra_pit_metadata=extra_meta,
                allow_slot_bar_feed_fallback=False, pre_filtered_calendar_tables=tuple(all_frames),
                market_db_profile_hash=identity["profile_hash"],
                cutoff_utc=parsed_cutoff_utc, table_roles=table_roles,
            )
            if streamed_l2 is not None:
                l2_name, l2_entry, l2_meta = streamed_l2
                new_pit = {**manifest.pit_metadata, "table_price_scales": {**(manifest.pit_metadata.get("table_price_scales") or {}), l2_name: "raw"}}
                draft = replace(manifest, files=tuple(sorted((*manifest.files, l2_entry), key=lambda e: e.table)), tables={**manifest.tables, l2_name: l2_meta}, pit_metadata=new_pit)
                write_snapshot_manifest(stage_dir / MANIFEST_FILENAME, replace(draft, content_sha256=compute_manifest_content_sha256(draft)))
            staged_manifest = read_snapshot_manifest(stage_dir / MANIFEST_FILENAME, verify_hash=True, root_dir=stage_dir)
        except (ContractValidationError, MarketDbProfileError, OSError, ValueError) as exc:
            raise SnapshotExportError(f"Snapshot export failed: {exc}") from exc
        _validate_execution_dir(execution_dir)
        stage_relpaths = frozenset({MANIFEST_FILENAME, *(entry.relpath for entry in staged_manifest.files)})
        _publish_staged_snapshot(stage_dir, job_dir, snap_dir, stage_relpaths=stage_relpaths, protected=protected)

    verified = read_backtest_snapshot_manifest(snap_dir)
    resolve_backtest_snapshot_tables(verified.tables)
    return BacktestSnapshotResult(
        snapshot_dir=snap_dir, manifest_path=snap_dir / MANIFEST_FILENAME, manifest=verified,
        manifest_sha256=compute_stable_snapshot_sha256(verified), instruments=instruments, date_window=window,
    )


__all__ = [
    "AUX_SNAPSHOT_ROLES", "BACKTEST_SNAPSHOT_ROLES", "BacktestSnapshotResult",
    "JOB_DIRNAME", "MANIFEST_FILENAME", "SNAPSHOT_CLOCK_CONTRACT", "SNAPSHOT_DIRNAME",
    "SNAPSHOT_ROLE_BARS", "SNAPSHOT_ROLE_FUNDING_RATES", "SNAPSHOT_ROLE_MARK_AND_INDEX_BARS",
    "SNAPSHOT_ROLE_ORDERBOOK_L2", "SNAPSHOT_ROLE_PIT_EVENTS",
    "SnapshotExportError", "compute_stable_snapshot_sha256", "export_backtest_snapshot",
    "read_backtest_snapshot_manifest", "resolve_backtest_snapshot_tables", "select_contract_grid_bars",
]
