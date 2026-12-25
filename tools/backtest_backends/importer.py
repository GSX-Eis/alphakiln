"""Fail-closed importer and I5 target-weight reconciler for execution_record.v2."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
import hashlib, json, math, os, tempfile
from numbers import Integral, Real
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

from targets._contracts.manifest import DeployArtifactManifest, verify_deploy_manifest
from targets._contracts.normalization import DeployTargetError
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from targets.signal_export.schema import (
    SIGNAL_EXPORT_SCHEMA_VERSION_V2, SIGNAL_EXPORT_TARGET_ID,
    resolve_slot_calendar_hash, validate_market_identity_mapping,
)
from tools.backtest_backends.launcher import FailureReason
from tools.backtest_backends.snapshot import (
    BacktestSnapshotResult, MANIFEST_FILENAME, SNAPSHOT_ROLE_BARS, SNAPSHOT_ROLE_FUNDING_RATES,
    SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, SNAPSHOT_ROLE_ORDERBOOK_L2,
    SnapshotExportError, compute_stable_snapshot_sha256,
    read_backtest_snapshot_manifest, resolve_backtest_snapshot_tables,
)
from tools.remote.contracts import SnapshotManifest
from utils.bars.catalog import BarCatalog
from utils.contracts.execution_record import (
    BackendId, ExecutionRecord, ExecutionRecordError, RetiredExecutionRecordError, read_execution_record,
)
from utils.contracts.execution_rules import funding_settlement_hour_matches
from utils.market_db.bindings import open_market_db
from utils.market_db.errors import MarketDbProfileError
from utils.session_calendar import CalendarCoverageError, SessionCalendar
from utils.slots.contracts import InstrumentSpec, quantize_qty_to_step, to_decimal
from utils.time_axis import BarSchedule, Frequency

LOSS_REPORT_SCHEMA_VERSION, LOSS_REPORT_FILENAME, LOSS_DEVIATIONS_FILENAME = "execution_loss_report.v1", "execution_loss_report.json", "execution_loss_deviations.parquet"
_EXPIRY_COLS, _MULT_COLS = ("contract_expiry", "expiry_date", "last_trading_date", "expiration_date"), ("point_value", "contract_multiplier")
_VALID_FILL_MODELS = frozenset({"bar", "bar_open", "bar_close", "l2_orderbook"})
_VALID_L2_REF_PRICES = frozenset({"bbo_directional", "mid"})
_VALID_VALUATION_SOURCES = frozenset({"bar_close", "mark_price"})
_VALID_CARRY_MODELS = frozenset({"none", "funding_rate", "borrow_dividend"})
_L2_SEQ_COLS = ("sequence", "seq", "update_id")
_MARK_OHLC_RANGE_COLS = frozenset({"open", "high", "low", "mark_open", "mark_high", "mark_low"})


class ImportCheckId(str, Enum):
    RECORD_SCHEMA = "record_schema"; PROVENANCE_MISMATCH = "provenance_mismatch"
    FILL_OUTSIDE_BAR_RANGE = "fill_outside_bar_range"; POSITION_CONTINUITY = "position_continuity"
    EQUITY_MISMATCH = "equity_mismatch"


@dataclass(frozen=True)
class ImportCheckItem:
    check_id: str; passed: bool; reason: str


@dataclass(frozen=True)
class ExecutionLossSummary:
    bar_count: int
    compared_count: int
    mean_abs_deviation: float | None
    max_abs_deviation: float | None
    exceeding_tolerance_bars: int
    weight_tolerance: float
    coverage: float
    missing_reference_rows: int = 0
    status: str = "ok"


@dataclass(frozen=True)
class ExecutionRecordImportResult:
    ok: bool; failure_reason: FailureReason | None; failed_check_id: str | None
    error: str | None; checks: tuple[ImportCheckItem, ...]
    record: ExecutionRecord | None = None; reconciliation_summary: ExecutionLossSummary | None = None
    reconciliation_table: pd.DataFrame | None = None; report_path: Path | None = None; deviations_path: Path | None = None
    daily_net_pnl: Mapping[str, float] | None = None
    fill_session_dates: Mapping[str, str] | None = None


@dataclass(frozen=True)
class _BarRow:
    instrument_id: str
    start_ns: int
    end_ns: int
    session_date: str
    low: float
    high: float
    close: float
    open: float = float("nan")
    avail_ns: int | None = None


def _bar_avail_ns(bar: _BarRow) -> int:
    return bar.end_ns if bar.avail_ns is None else bar.avail_ns


def _latest_causal_bar(
    bars: Sequence[_BarRow], as_of_ns: int, *, session_date: str | None = None, require_finite_close: bool = True,
) -> _BarRow | None:
    """Filter bars by visible clock ``avail_ns <= as_of_ns`` first, then pick newest by event time ``(end_ns, start_ns)``."""
    best: _BarRow | None = None
    best_key: tuple[int, int, int] | None = None
    for b in bars:
        av = _bar_avail_ns(b)
        if av > as_of_ns:
            continue
        if session_date is not None and b.session_date != session_date:
            continue
        if require_finite_close and not math.isfinite(b.close):
            continue
        k = (b.end_ns, b.start_ns, av)
        if best_key is None or k >= best_key:
            best, best_key = b, k
    return best


@dataclass(frozen=True)
class _L2BookSnapshot:
    ts_ns: int
    seq: int | None
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    avail_ns: int | None = None


class _CheckFailed(Exception):
    def __init__(self, check_id: ImportCheckId, reason: str) -> None:
        super().__init__(reason)
        self.check_id, self.reason = check_id, reason


def _req(cond: bool, check_id: ImportCheckId, msg: str) -> None:
    if not cond:
        raise _CheckFailed(check_id, msg)


def _safe_path(raw: str | Path, label: str, check_id: ImportCheckId) -> Path:
    text = str(raw)
    _req(bool(text.strip()) and "\x00" not in text and ".." not in Path(text).parts, check_id, f"Unsafe {label} path: {raw!r}")
    return Path(text)


class ContractSpecConflictError(ValueError):
    """Raised when contract metadata from market_db and slot.universe conflict."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


_SPEC_UNSET: Any = object()


@dataclass(frozen=True)
class ContractSpecRecord:
    instrument_id: str; multiplier: float | None = None; expiry_date: str | None = None
    lot_size: int | None = _SPEC_UNSET; product_root: str | None = None; qty_step: float | None = None
    min_qty: float | None = None; min_notional: float = 0.0; instrument_kind: str | None = None
    venue: str | None = None; settlement_currency: str | None = None; pnl_model: str | None = None

    def __post_init__(self) -> None:
        valid_qs = self.qty_step is not None and not isinstance(self.qty_step, bool) and isinstance(self.qty_step, Real) and math.isfinite(float(self.qty_step)) and float(self.qty_step) > 0.0
        if self.lot_size is _SPEC_UNSET:
            if valid_qs:
                qs = float(self.qty_step)
                object.__setattr__(self, "lot_size", int(qs) if (qs >= 1.0 and qs.is_integer()) else None)
            elif self.qty_step is None:
                object.__setattr__(self, "lot_size", 1)
                object.__setattr__(self, "qty_step", 1.0)
                valid_qs = True
        else:
            valid_ls = isinstance(self.lot_size, Integral) and not isinstance(self.lot_size, bool) and int(self.lot_size) >= 1
            if self.qty_step is None and valid_ls:
                object.__setattr__(self, "qty_step", float(int(self.lot_size)))
                valid_qs = True
            elif valid_ls and valid_qs and to_decimal(float(self.qty_step)) != Decimal(int(self.lot_size)):
                raise ValueError(f"Conflicting qty_step ({self.qty_step}) and lot_size ({int(self.lot_size)})")
        if self.min_qty is None and valid_qs:
            object.__setattr__(self, "min_qty", float(self.qty_step))


def _norm_date_value(raw: Any, label: str) -> str | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)) or pd.isna(raw):
        return None
    if isinstance(raw, date) and not hasattr(raw, "hour"):
        return raw.isoformat()
    if not (text := str(raw).strip()):
        return None
    try:
        if len(text) >= 10:
            return date.fromisoformat(text[:10]).isoformat()
        ts = pd.Timestamp(text)
        return (ts + pd.offsets.MonthEnd(0) if len(text) == 7 else ts).date().isoformat()
    except (TypeError, ValueError) as exc:
        raise ContractSpecConflictError("expiry", f"Invalid date for {label}: {raw!r}") from exc


def load_contract_specs(
    instruments: Sequence[str], *, conn: Any | None = None, market_db: str | Path | None = None,
    data_bindings: dict[str, Any] | None = None, slot: Any = None,
) -> dict[str, ContractSpecRecord]:
    """Load canonical contract multiplier and expiry from read-only market_db and slot."""
    cids = sorted({str(v).strip() for v in instruments if isinstance(v, str) and str(v).strip()})
    db_expiries: dict[str, str] = {}
    db_mults: dict[str, float] = {}
    fmaps: dict[str, dict[str, float]] = {k: {} for k in ("qty_step", "min_qty", "min_notional")}
    smaps: dict[str, dict[str, str]] = {k: {} for k in ("product_root", "instrument_kind", "venue", "settlement_currency", "pnl_model")}
    _STR_COLS = tuple(smaps)

    def _merge_float(kind: str, cid: str, val: Any, *, allow_zero: bool = False) -> None:
        if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
            return
        if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(float(val)) or (float(val) < 0.0 if allow_zero else float(val) <= 0.0):
            raise ContractSpecConflictError(kind, f"Invalid {kind} for {cid}: {val!r}")
        fv, target = float(val), fmaps[kind]
        if cid in target and to_decimal(target[cid]) != to_decimal(fv):
            raise ContractSpecConflictError(kind, f"Conflicting {kind} for {cid}")
        target[cid] = fv

    def _merge_str(kind: str, cid: str, val: Any) -> None:
        if isinstance(val, str) and val.strip():
            sv, target = val.strip(), smaps[kind]
            if cid in target and target[cid] != sv:
                raise ContractSpecConflictError(kind, f"Conflicting {kind} for {cid}")
            target[cid] = sv

    def _read_db(db_conn: Any) -> None:
        q_tbls = "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        if "instrument_metadata" not in {r[0] for r in db_conn.execute(q_tbls).fetchall()}:
            return
        cols = {r[0] for r in db_conn.execute("DESCRIBE main.instrument_metadata").fetchall()}
        exp_col, mult_col = next((c for c in _EXPIRY_COLS if c in cols), None), next((c for c in _MULT_COLS if c in cols), None)
        opt_cols = ("qty_step", "lot_size", "min_qty", "min_notional", *_STR_COLS)
        if "instrument_id" not in cols or not (exp_col or mult_col or any(c in cols for c in opt_cols)):
            return
        sel = ['"instrument_id"', f'"{exp_col}"' if exp_col else "NULL", f'"{mult_col}"' if mult_col else "NULL",
               *(f'"{c}"' if c in cols else "NULL" for c in opt_cols)]
        where = f" WHERE instrument_id IN ({', '.join(['?'] * len(cids))})" if cids else ""
        for row in db_conn.execute(f"SELECT {', '.join(sel)} FROM main.instrument_metadata{where}", cids).fetchall():
            inst_id, raw_exp, raw_m, raw_qs, raw_ls, raw_mq, raw_mn, *raw_strs = row
            if not (isinstance(inst_id, str) and inst_id.strip()):
                continue
            cid = inst_id.strip()
            if (norm_exp := _norm_date_value(raw_exp, f"instrument_metadata.{cid}")) is not None:
                db_expiries[cid] = norm_exp
            if raw_m is not None and not pd.isna(raw_m) and math.isfinite(float(raw_m)) and float(raw_m) > 0.0:
                db_mults[cid] = float(raw_m)
            _merge_float("qty_step", cid, raw_qs)
            _merge_float("qty_step", cid, raw_ls)
            _merge_float("min_qty", cid, raw_mq)
            _merge_float("min_notional", cid, raw_mn, allow_zero=True)
            for k, v in zip(_STR_COLS, raw_strs):
                _merge_str(k, cid, v)

    if conn is not None:
        _read_db(conn)
    elif market_db is not None:
        with open_market_db(market_db, read_only=True, data_bindings=data_bindings) as (db_conn, _, _):
            _read_db(db_conn)

    universe = getattr(slot, "universe", None) if slot is not None else None
    if universe is not None and hasattr(universe, "instrument_spec"):
        for cid in cids:
            try:
                spec = universe.instrument_spec(cid)
            except (KeyError, LookupError, ValueError):
                continue
            sm = getattr(spec, "contract_multiplier", None)
            if sm is not None and math.isfinite(float(sm)) and float(sm) > 0.0:
                if cid in db_mults and abs(db_mults[cid] - float(sm)) > 1e-9:
                    raise ContractSpecConflictError("multiplier", f"Conflicting multiplier for {cid}")
                db_mults[cid] = float(sm)
            for attr in _EXPIRY_COLS:
                if (se := _norm_date_value(getattr(spec, attr, None), f"slot.universe.{cid}")) is not None:
                    if cid in db_expiries and db_expiries[cid] != se:
                        raise ContractSpecConflictError("expiry", f"Conflicting expiry for {cid}")
                    db_expiries[cid] = se
                    break
            if isinstance(spec, InstrumentSpec) or hasattr(spec, "qty_step"):
                _merge_float("qty_step", cid, spec.qty_step)
            elif hasattr(spec, "lot_size"):
                raw_ls = spec.lot_size
                if isinstance(raw_ls, bool) or not isinstance(raw_ls, Integral) or int(raw_ls) < 1:
                    raise ContractSpecConflictError("lot_size", f"Invalid lot_size for {cid}: {raw_ls!r}")
                _merge_float("qty_step", cid, float(int(raw_ls)))
            _merge_float("min_qty", cid, getattr(spec, "min_qty", None))
            _merge_float("min_notional", cid, getattr(spec, "min_notional", None), allow_zero=True)
            for k in _STR_COLS:
                _merge_str(k, cid, getattr(spec, k, None))

    all_cids = sorted(set(db_mults) | set(db_expiries) | set().union(*fmaps.values()) | set().union(*smaps.values()))
    return {
        cid: ContractSpecRecord(
            cid, db_mults.get(cid), db_expiries.get(cid),
            int(qs) if (qs >= 1.0 and float(qs).is_integer()) else None, smaps["product_root"].get(cid),
            qty_step=qs, min_qty=fmaps["min_qty"].get(cid, qs), min_notional=fmaps["min_notional"].get(cid, 0.0),
            instrument_kind=smaps["instrument_kind"].get(cid), venue=smaps["venue"].get(cid),
            settlement_currency=smaps["settlement_currency"].get(cid), pnl_model=smaps["pnl_model"].get(cid),
        )
        for cid in all_cids for qs in (fmaps["qty_step"].get(cid, 1.0),)
    }


def _norm_date(raw: Any, label: str) -> str | None:
    try:
        return _norm_date_value(raw, label)
    except ContractSpecConflictError as exc:
        raise _CheckFailed(ImportCheckId.POSITION_CONTINUITY, str(exc)) from exc


def _resolve_snapshot_dir(snapshot_manifest: str | Path | BacktestSnapshotResult) -> tuple[Path, str | None]:
    P = ImportCheckId.PROVENANCE_MISMATCH
    if isinstance(snapshot_manifest, BacktestSnapshotResult):
        return _safe_path(snapshot_manifest.snapshot_dir, "snapshot_dir", P), snapshot_manifest.manifest_sha256
    p = _safe_path(snapshot_manifest, "snapshot_manifest", P)
    _req(not p.is_symlink(), P, f"snapshot_manifest must not be a symlink: {p}")
    if p.is_dir():
        return p, None
    _req(p.name == MANIFEST_FILENAME and p.is_file(), P, f"snapshot_manifest must be a snapshot dir or {MANIFEST_FILENAME}: {p}")
    return p.parent, None


def _verify_provenance(
    record: ExecutionRecord, *, signal_pack: str | Path, snapshot_manifest: str | Path | BacktestSnapshotResult,
    market_db: str | Path | None, data_bindings: dict[str, Any] | None, slot: Any,
) -> tuple[DeployArtifactManifest, pd.DataFrame, SnapshotManifest, Path, dict[str, str], dict[str, float], dict[str, str], dict[str, str], str]:
    P = ImportCheckId.PROVENANCE_MISMATCH
    pack_dir = _safe_path(signal_pack, "signal_pack", P)
    _req(not pack_dir.is_symlink() and pack_dir.is_dir(), P, f"signal_pack must be an existing directory: {pack_dir}")
    try:
        sig_manifest = verify_deploy_manifest(pack_dir)
        _req(sig_manifest.target_id == SIGNAL_EXPORT_TARGET_ID and sig_manifest.metadata.get("schema_version") == SIGNAL_EXPORT_SCHEMA_VERSION_V2, P, f"Signal pack must be {SIGNAL_EXPORT_TARGET_ID}/{SIGNAL_EXPORT_SCHEMA_VERSION_V2}")
        identity = validate_market_identity_mapping(sig_manifest.metadata.get("market_identity"), expected_slot_id=sig_manifest.slot_id)
    except DeployTargetError as exc:
        raise _CheckFailed(P, f"Signal pack verification failed: {exc}") from exc

    by_path = {e.path: e.sha256 for e in sig_manifest.artifacts}
    sig_df, active_sig_sha = None, None
    for fname, is_pq in ((TARGET_POSITIONS_PARQUET_FILENAME, True), (TARGET_POSITIONS_JSONL_FILENAME, False)):
        if fname in by_path:
            p = pack_dir / fname
            _req(not p.is_symlink() and p.is_file(), P, f"Invalid signal positions artifact: {p}")
            sig_df = pd.read_parquet(p) if is_pq else pd.DataFrame([json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
            active_sig_sha = by_path[fname]
            break
    _req(sig_df is not None and active_sig_sha is not None, P, "Signal pack missing target_positions artifact")

    snap_dir, expected_stable = _resolve_snapshot_dir(snapshot_manifest)
    try:
        verified_snap = read_backtest_snapshot_manifest(snap_dir)
    except SnapshotExportError as exc:
        raise _CheckFailed(P, f"Snapshot manifest verification failed: {exc}") from exc
    stable_sha = compute_stable_snapshot_sha256(verified_snap)
    _req(expected_stable is None or expected_stable == stable_sha, P, "BacktestSnapshotResult.manifest_sha256 disagrees with on-disk manifest")

    meta, pit = record.metadata, verified_snap.pit_metadata
    _req(meta.bundle_hash == sig_manifest.bundle_hash, P, f"bundle_hash mismatch: {meta.bundle_hash} != {sig_manifest.bundle_hash}")
    _req(meta.signal_file_sha256 == active_sig_sha, P, f"signal_file_sha256 mismatch: {meta.signal_file_sha256} != {active_sig_sha}")
    _req(meta.snapshot_manifest_sha256 == stable_sha, P, f"snapshot_manifest_sha256 mismatch: {meta.snapshot_manifest_sha256} != {stable_sha}")
    _req(pit.get("signal_bundle_hash") == sig_manifest.bundle_hash and pit.get("signal_manifest_hash") == sig_manifest.manifest_hash, P, "Snapshot signal_bundle_hash/signal_manifest_hash disagrees with signal pack")
    _req(verified_snap.market_db_profile_hash == identity["profile_hash"] and all(pit.get(k) == identity[k] for k in ("db_id", "profile_hash", "slot_id", "calendar_hash")), P, "Snapshot market identity disagrees with signal pack")
    if slot is not None:
        _req(getattr(slot, "slot_id", None) == identity["slot_id"] and resolve_slot_calendar_hash(slot) == identity["calendar_hash"], P, "Current slot disagrees with snapshot/signal_pack identity")

    cids = sorted({str(v).strip() for v in (*sig_df["instrument_id"].tolist(), *record.fills["instrument_id"].to_pylist()) if isinstance(v, str) and v.strip()})
    db_expiries, db_mults, contract_strats, db_roots, base_currency = {}, {}, {}, {}, ""
    try:
        with open_market_db(identity["db_id"] if market_db is None else market_db, read_only=True, data_bindings=data_bindings) as (conn, profile, _):
            _req(profile.db_id == identity["db_id"] and profile.profile_hash == identity["profile_hash"], P, f"Current market_db ({profile.db_id!r}, {profile.profile_hash}) != manifest")
            base_currency = str(profile.currency)
            specs = load_contract_specs(cids, conn=conn, slot=slot)
            db_expiries = {cid: s.expiry_date for cid, s in specs.items() if s.expiry_date is not None}
            db_mults = {cid: s.multiplier for cid, s in specs.items() if s.multiplier is not None}
            db_roots = {cid: s.product_root for cid, s in specs.items() if s.product_root is not None}
            tbls = {
        r[0]
        for r in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        ).fetchall()
    }
            if "bar_catalog" in tbls:
                cat = BarCatalog(conn)
                for cid in cids:
                    try:
                        if (bs := cat.resolve(sig_manifest.frequency, cid).bucket_strategy):
                            contract_strats[cid] = str(bs)
                    except (LookupError, ValueError):
                        pass
    except _CheckFailed:
        raise
    except ContractSpecConflictError as exc:
        check_id = ImportCheckId.EQUITY_MISMATCH if exc.kind == "multiplier" else ImportCheckId.POSITION_CONTINUITY
        raise _CheckFailed(check_id, str(exc)) from exc
    except (MarketDbProfileError, OSError, ValueError) as exc:
        raise _CheckFailed(P, f"Read-only market_db identity check failed: {exc}") from exc
    return sig_manifest, sig_df, verified_snap, snap_dir, db_expiries, db_mults, contract_strats, db_roots, base_currency


def _resolve_snapshot_view_and_sessions(snap: SnapshotManifest, slot: Any) -> tuple[SessionCalendar, str, list[str]]:
    P = ImportCheckId.PROVENANCE_MISMATCH
    raw_view = snap.pit_metadata.get("view")
    _req(isinstance(raw_view, str) and bool(raw_view.strip()), P, "Snapshot pit_metadata missing non-empty 'view'")
    snap_view = raw_view.strip()

    dw = snap.date_window
    valid_dw = isinstance(dw, Mapping) and all(
        isinstance(dw.get(k), str) and dw[k].strip() for k in ("start", "label_end")
    )
    _req(valid_dw, P, "Snapshot date_window missing 'start' or 'label_end'")

    cal = getattr(slot, "calendar", None) if slot is not None else None
    if cal is None:
        mdb = snap.pit_metadata.get("market_db")
        cal_id = mdb.get("calendar_id") if isinstance(mdb, Mapping) else None
        raw_cov = mdb.get("calendar_coverage") if isinstance(mdb, Mapping) else None
        if isinstance(cal_id, str) and cal_id.strip():
            cov = raw_cov.split("..", 1) if isinstance(raw_cov, str) and ".." in raw_cov else None
            c_start, c_end = (cov[0].strip(), cov[1].strip()) if cov else (dw["start"], dw["label_end"])
            try:
                cal = SessionCalendar(cal_id, c_start, c_end)
            except (ValueError, KeyError, LookupError, TypeError):
                cal = None
    _req(cal is not None, P, "Unable to resolve trading calendar for snapshot")
    expected_cal_hash = snap.pit_metadata.get("calendar_hash")
    _req(
        isinstance(expected_cal_hash, str) and cal.calendar_hash == expected_cal_hash,
        P,
        f"Resolved calendar_hash {cal.calendar_hash} != snapshot calendar_hash {expected_cal_hash}",
    )

    try:
        sessions = [sess.strftime("%Y-%m-%d") for sess in cal.sessions(dw["start"], dw["label_end"])]
    except (ValueError, KeyError, LookupError, TypeError) as exc:
        raise _CheckFailed(P, f"Failed to resolve snapshot calendar sessions: {exc}") from exc
    return cal, snap_view, sessions


def _build_bar_index(
    by_role: Mapping[str, list[tuple[str, Mapping[str, Any]]]],
    snap_dir: Path,
    *,
    frequency: str,
    cal: SessionCalendar,
    view: str,
    sessions: list[str],
    contract_strats: Mapping[str, str],
) -> tuple[dict[tuple[str, int], _BarRow], dict[str, list[_BarRow]], dict[tuple[str, str], _BarRow], dict[str, list[tuple[int, int]]]]:
    req_cols = {"instrument_id", "timestamp_utc", "low", "high", "close"}
    frames: list[pd.DataFrame] = []
    for tname, info in by_role.get(SNAPSHOT_ROLE_BARS, ()):
        df = pq.read_table(snap_dir / info["relpath"]).to_pandas()
        _req(req_cols.issubset(df.columns), ImportCheckId.FILL_OUTSIDE_BAR_RANGE, f"Snapshot bars table {tname!r} missing required columns")
        frames.append(df)
    _req(bool(frames), ImportCheckId.FILL_OUTSIDE_BAR_RANGE, "Snapshot contains no role='bars' table")
    bars_df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    freq_obj = Frequency.parse(frequency)
    default_strat = "session" if freq_obj.kind == "session" else "segment_anchored"
    grid_by_strat, sess_segs = {}, {}
    for s_str in sessions:
        if (sess_obj := cal.session_on(s_str, view)) is not None:
            sess_segs[s_str] = [
                (int(pd.Timestamp(a).tz_convert("UTC").value), int(pd.Timestamp(b).tz_convert("UTC").value))
                for a, b in sess_obj.segments
            ]
    for strat in {default_strat, *contract_strats.values()}:
        sched = BarSchedule(cal, freq_obj, view=view, bucket_strategy=strat)
        grid_by_strat[strat] = {
            int(pd.Timestamp(s_ts).tz_convert("UTC").value): (s_str, int(pd.Timestamp(e_ts).tz_convert("UTC").value))
            for s_str in sessions
            for grid in (sched.for_session(s_str),)
            for s_ts, e_ts in zip(grid["start_utc"], grid["end_utc"])
        }

    dcol = "session_date" if "session_date" in bars_df.columns else ("session_id" if "session_id" in bars_df.columns else None)
    has_open = "open" in bars_df.columns
    exact, by_inst, by_sess, ts_vals = {}, {}, {}, pd.to_datetime(bars_df["timestamp_utc"], utc=True)
    for idx, row in enumerate(bars_df.itertuples(index=False)):
        ts = pd.Timestamp(ts_vals.iloc[idx])
        if pd.isna(ts):
            continue
        inst, start_ns = str(getattr(row, "instrument_id")).strip(), int(ts.value)
        cal_hit = grid_by_strat.get(contract_strats.get(inst, default_strat), {}).get(start_ns)
        sess_str = (_norm_date(getattr(row, dcol), "bar.session_date") if dcol else None) or (cal_hit[0] if cal_hit else ts.strftime("%Y-%m-%d"))
        raw_open = getattr(row, "open") if has_open else float("nan")
        open_px = float(raw_open) if has_open and pd.notna(raw_open) else float("nan")
        bar = _BarRow(
            inst,
            start_ns,
            cal_hit[1] if cal_hit else start_ns,
            sess_str,
            float(row.low),
            float(row.high),
            float(row.close),
            open_px,
        )
        exact[(inst, start_ns)] = bar
        by_inst.setdefault(inst, []).append(bar)
        if (prev := by_sess.get((inst, sess_str))) is None or bar.start_ns >= prev.start_ns:
            by_sess[(inst, sess_str)] = bar
    for blist in by_inst.values():
        blist.sort(key=lambda b: b.start_ns)
    return exact, by_inst, by_sess, sess_segs


def _match_bar(
    inst: str,
    ts_ns: int,
    exact: Mapping[tuple[str, int], _BarRow],
    by_inst: Mapping[str, list[_BarRow]],
    *,
    session_date: str | None = None,
) -> _BarRow | None:
    bar = exact.get((inst, ts_ns))
    if bar is not None and (session_date is None or bar.session_date == session_date):
        return bar
    return next(
        (
            b
            for b in by_inst.get(inst, ())
            if b.start_ns <= ts_ns <= b.end_ns and (session_date is None or b.session_date == session_date)
        ),
        None,
    )


def _build_signal_targets_by_ts(sig_df: pd.DataFrame) -> dict[int, dict[str, float]]:
    by_ts: dict[int, dict[str, float]] = {}
    if sig_df.empty:
        return by_ts
    ts_col = pd.to_datetime(sig_df["timestamp_utc"], utc=True)
    for idx, row in enumerate(sig_df.itertuples(index=False)):
        by_ts.setdefault(int(pd.Timestamp(ts_col.iloc[idx]).value), {})[
            str(row.instrument_id).strip()
        ] = float(row.target_weight)
    return by_ts


def _match_close_liquidation_bar(
    inst: str,
    ts_ns: int,
    price: float,
    signed_qty: float,
    prior_pos: float,
    by_inst: Mapping[str, list[_BarRow]],
    sess_segs: Mapping[str, list[tuple[int, int]]],
    *,
    price_eps: float,
    qty_eps: float,
    allow_prior_end: bool = False,
) -> _BarRow | None:
    if abs(prior_pos) <= qty_eps or prior_pos * signed_qty >= 0.0 or abs(prior_pos + signed_qty) > qty_eps:
        return None
    if allow_prior_end:
        prev_bar = _latest_causal_bar(by_inst.get(inst, ()), ts_ns, require_finite_close=False)
    else:
        prev_bar = next((b for b in reversed(by_inst.get(inst, ())) if b.end_ns == ts_ns), None)
    if prev_bar is None:
        return None
    if not (
        math.isfinite(prev_bar.close)
        and math.isfinite(prev_bar.low)
        and math.isfinite(prev_bar.high)
        and math.isclose(price, prev_bar.close, rel_tol=0.0, abs_tol=price_eps)
        and prev_bar.low - price_eps <= price <= prev_bar.high + price_eps
    ):
        return None
    if allow_prior_end:
        if sess_segs and not any(a <= ts_ns <= b for segs in sess_segs.values() for a, b in segs):
            return None
        return prev_bar
    segs = sess_segs.get(prev_bar.session_date)
    if segs is not None and not any(a <= ts_ns <= b for a, b in segs):
        return None
    return prev_bar


def _is_causal_last_close_fallback(
    inst: str,
    ts_ns: int,
    price: float,
    side: str,
    qty: float,
    bar: _BarRow | None,
    by_inst: Mapping[str, list[_BarRow]],
    prior_pos: float,
    *,
    price_eps: float,
    qty_eps: float,
    signal_targets_by_ts: Mapping[int, Mapping[str, float]] | None = None,
    batch_start_pos: float | None = None,
    batch_signed_qty: float | None = None,
    product_roots: Mapping[str, str] | None = None,
) -> bool:
    if bar is not None and math.isfinite(bar.open):
        return False
    if signal_targets_by_ts is None:
        return False
    if ts_ns not in signal_targets_by_ts:
        return False
    ts_targets = signal_targets_by_ts.get(ts_ns, {})
    if inst in ts_targets:
        inst_root = product_roots.get(inst) if product_roots is not None else None
        has_other_nonzero = (
            inst_root is not None
            and any(
                other != inst and abs(w) > 1e-12 and product_roots.get(other) == inst_root
                for other, w in ts_targets.items()
            )
        )
        if abs(ts_targets[inst]) > 1e-12 or not has_other_nonzero:
            return False
    signed = qty if side == "BUY" else -qty
    if abs(prior_pos) <= qty_eps or prior_pos * signed >= 0.0 or qty > abs(prior_pos) + qty_eps:
        return False
    eff_start = prior_pos if batch_start_pos is None else batch_start_pos
    eff_batch = signed if batch_signed_qty is None else batch_signed_qty
    if abs(eff_start + eff_batch) > qty_eps:
        return False
    prior_closes = [b.close for b in by_inst.get(inst, ()) if b.end_ns <= ts_ns and math.isfinite(b.close)]
    return bool(prior_closes) and math.isclose(price, prior_closes[-1], rel_tol=0.0, abs_tol=price_eps)


def _req_finite_float(raw: Any, check_id: ImportCheckId, label: str, *, positive: bool = False, non_negative: bool = False) -> float:
    _req(raw is not None and not isinstance(raw, bool) and isinstance(raw, (Real, Decimal)), check_id, f"{label}: expected numeric value, got {raw!r}")
    fv = float(raw)
    _req(math.isfinite(fv) and (fv > 0.0 if positive else (fv >= 0.0 if non_negative else True)), check_id, f"{label}: invalid numeric value {fv!r}")
    return fv


def _parse_slip_rate(raw: Any, label: str, *, require_lt_one: bool, err_cls: Any) -> float:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (Real, Decimal)):
        raise err_cls(f"{label}: expected finite non-negative number, got {raw!r}")
    try:
        val = float(raw)
    except OverflowError as exc:
        raise err_cls(f"{label}: expected finite non-negative number, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0 or (require_lt_one and val >= 1.0):
        bound = "in [0, 1)" if require_lt_one else ">= 0"
        raise err_cls(f"{label}: slippage rate must be finite and {bound}, got {val!r}")
    return val


def normalize_slippage_overrides(
    raw: Mapping[Any, Any] | None, *, err_cls: Any = ValueError,
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Validate and split slippage overrides into contract-level and (contract_id, side) maps."""
    contract_rates: dict[str, float] = {}
    side_rates: dict[tuple[str, str], float] = {}
    if raw is None:
        return contract_rates, side_rates
    if not isinstance(raw, Mapping):
        raise err_cls(f"slippage_overrides must be a mapping, got {type(raw).__name__}")
    for key, val in raw.items():
        if isinstance(key, tuple):
            if len(key) != 2 or not isinstance(key[0], str) or not isinstance(key[1], str):
                raise err_cls(f"slippage_overrides tuple key must be (contract_id, side), got {key!r}")
            cid, side = key[0].strip(), key[1].strip().upper()
            if not cid or side not in ("BUY", "SELL"):
                raise err_cls(f"slippage_overrides invalid (contract_id, side) key: {key!r}")
            if (cid, side) in side_rates:
                raise err_cls(f"Duplicate slippage_overrides entry for ({cid!r}, {side!r})")
            side_rates[(cid, side)] = _parse_slip_rate(
                val, f"slippage_overrides[{cid!r}, {side!r}]", require_lt_one=(side == "SELL"), err_cls=err_cls,
            )
            continue
        if not isinstance(key, str) or not key.strip():
            raise err_cls(f"slippage_overrides key must be a non-empty contract_id or (contract_id, side), got {key!r}")
        cid = key.strip()
        if isinstance(val, Mapping):
            if not val:
                raise err_cls(f"slippage_overrides[{cid!r}] mapping must be non-empty")
            for sk, sv in val.items():
                if not isinstance(sk, str) or not sk.strip():
                    raise err_cls(f"slippage_overrides[{cid!r}] side key must be 'BUY', 'SELL', or 'DEFAULT', got {sk!r}")
                su = sk.strip().upper()
                if su == "DEFAULT":
                    if cid in contract_rates:
                        raise err_cls(f"Duplicate slippage_overrides contract entry for {cid!r}")
                    contract_rates[cid] = _parse_slip_rate(sv, f"slippage_overrides[{cid!r}]", require_lt_one=True, err_cls=err_cls)
                elif su in ("BUY", "SELL"):
                    if (cid, su) in side_rates:
                        raise err_cls(f"Duplicate slippage_overrides entry for ({cid!r}, {su!r})")
                    side_rates[(cid, su)] = _parse_slip_rate(
                        sv, f"slippage_overrides[{cid!r}][{su!r}]", require_lt_one=(su == "SELL"), err_cls=err_cls,
                    )
                else:
                    raise err_cls(f"slippage_overrides[{cid!r}] unsupported side key {sk!r}; expected 'BUY', 'SELL', or 'DEFAULT'")
        else:
            if cid in contract_rates:
                raise err_cls(f"Duplicate slippage_overrides contract entry for {cid!r}")
            contract_rates[cid] = _parse_slip_rate(val, f"slippage_overrides[{cid!r}]", require_lt_one=True, err_cls=err_cls)
    return contract_rates, side_rates


def canonical_slippage_overrides(
    raw: Mapping[Any, Any] | None, *, err_cls: Any = ValueError,
) -> dict[str, dict[str, float]] | None:
    """Return a JSON-serializable canonical representation of slippage_overrides (or None if empty)."""
    contract_rates, side_rates = normalize_slippage_overrides(raw, err_cls=err_cls)
    if not contract_rates and not side_rates:
        return None
    out: dict[str, dict[str, float]] = {}
    for cid, rate in sorted(contract_rates.items()):
        out.setdefault(cid, {})["DEFAULT"] = rate
    for (cid, side), rate in sorted(side_rates.items()):
        out.setdefault(cid, {})[side] = rate
    return {cid: dict(sorted(sides.items())) for cid, sides in sorted(out.items())}


def resolve_effective_slippage(
    inst: str,
    side: str,
    base_rate: float,
    contract_rates: Mapping[str, float],
    side_rates: Mapping[tuple[str, str], float],
) -> float:
    """Resolve effective slippage with precedence: (contract_id, side) > contract_id > global slippage_rate."""
    side_u = side.upper()
    if (inst, side_u) in side_rates:
        return side_rates[(inst, side_u)]
    if inst in contract_rates:
        return contract_rates[inst]
    return base_rate


def _unslip_price(recorded_px: float, side: str, eff_slip: float, *, fill_id: str, inst: str) -> float:
    """Invert Step 2 (`recorded_px = raw_px * (1 ± s)`) to recover Step 1 `raw_px`."""
    if eff_slip == 0.0:
        return recorded_px
    _req(
        side != "SELL" or eff_slip < 1.0,
        ImportCheckId.FILL_OUTSIDE_BAR_RANGE,
        f"fill {fill_id!r} ({inst}): SELL slippage_rate must be < 1.0, got {eff_slip!r}",
    )
    return recorded_px / ((1.0 + eff_slip) if side == "BUY" else (1.0 - eff_slip))


class L2OrderbookStream:
    """O(#instruments)-memory streaming L2 cursor ordered by avail_ns with exact VWAP depth consumption."""

    def __init__(self, source: Path | Mapping[str, Sequence[_L2BookSnapshot]], *, err_cls: Any = None) -> None:
        self._err = (lambda m: _CheckFailed(ImportCheckId.FILL_OUTSIDE_BAR_RANGE, m)) if err_cls is None else err_cls
        self._latest: dict[str, list[Any]] = {}; self._seen: dict[str, list[Any]] = {}; self._last_avail_ns: int | None = None
        self._same_ts_ns: int | None = None
        self._same_ts_queue: dict[str, list[tuple[int, int | None, int, Any, Any]]] = {}
        self._same_ts_stepped: set[str] = set()
        self._it = self._iter_parquet(source) if isinstance(source, Path) else self._iter_mapping(source)
        self._pending = next(self._it, None)

    def _fval(self, raw: Any, label: str, *, pos: bool = False) -> float:
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (Real, Decimal)) or not math.isfinite(float(raw)): raise self._err(f"orderbook_l2 {label}: invalid numeric {raw!r}")
        if (pos and (v := float(raw)) <= 0.0) or (not pos and (v := float(raw)) < 0.0): raise self._err(f"orderbook_l2 {label}: out of range {v!r}")
        return v

    def _ival(self, raw: Any, label: str, min_val: int | None = None) -> int:
        if raw is None or pd.isna(raw) or isinstance(raw, bool) or not isinstance(raw, Integral) or (min_val is not None and int(raw) < min_val): raise self._err(f"orderbook_l2 {label}: invalid integer {raw!r}")
        return int(raw)

    def _iter_mapping(self, books: Mapping[str, Sequence[_L2BookSnapshot]]) -> Iterator[tuple[str, int, int | None, int, Any, Any]]:
        for av_ns, ts_ns, inst, seq, bids, asks in sorted(((max(b.ts_ns, b.avail_ns if b.avail_ns is not None else b.ts_ns), b.ts_ns, i, b.seq, b.bids, b.asks) for i, seqs in books.items() for b in seqs), key=lambda x: (x[0], x[1], x[2])):
            yield (inst, ts_ns, seq, av_ns, bids, asks)

    def _iter_parquet(self, path: Path) -> Iterator[tuple[str, int, int | None, int, Any, Any]]:
        pf = pq.ParquetFile(path); cols = set(pf.schema_arrow.names)
        seq_col, wide, long_fmt, has_lvl, has_av = next((c for c in _L2_SEQ_COLS if c in cols), None), {"bid_prices", "bid_sizes", "ask_prices", "ask_sizes"}.issubset(cols), {"side", "price", "size"}.issubset(cols), "level" in cols, "available_at_utc" in cols
        if not {"instrument_id", "timestamp_utc"}.issubset(cols) or seq_col is None or not (wide or long_fmt): raise self._err("orderbook_l2 missing required columns")
        active: dict[str, list[Any]] = {}
        for batch in pf.iter_batches(batch_size=1024):
            if (df := batch.to_pandas()).empty: continue
            if (ts_c := pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")).isna().any(): raise self._err("orderbook_l2 invalid timestamp_utc")
            ts_arr, av_arr = pd.DatetimeIndex(ts_c).as_unit("ns").asi8, None
            if has_av:
                if (av_c := pd.to_datetime(df["available_at_utc"], utc=True, errors="coerce")).isna().any(): raise self._err("orderbook_l2 invalid available_at_utc")
                av_arr = pd.DatetimeIndex(av_c).as_unit("ns").asi8
            for i in range(len(df)):
                inst, ts_ns, seq = str(df["instrument_id"].iat[i]).strip(), int(ts_arr[i]), self._ival(df[seq_col].iat[i], "sequence")
                av_ns = max(ts_ns, int(av_arr[i])) if av_arr is not None else ts_ns
                if wide:
                    bp, bs, ap, asz = (df[c].iat[i] for c in ("bid_prices", "bid_sizes", "ask_prices", "ask_sizes"))
                    if not all(isinstance(x, (list, tuple, np.ndarray)) for x in (bp, bs, ap, asz)) or len(bp) != len(bs) or len(ap) != len(asz): raise self._err(f"orderbook_l2 {inst}: expected equal-length level sequences")
                    yield (inst, ts_ns, seq, av_ns, tuple(sorted(((self._fval(p, f"{inst}.bp", pos=True), self._fval(s, f"{inst}.bs")) for p, s in zip(bp, bs)), reverse=True)), tuple(sorted(((self._fval(p, f"{inst}.ap", pos=True), self._fval(s, f"{inst}.as")) for p, s in zip(ap, asz)))))
                    continue
                if (side := str(df["side"].iat[i]).strip().lower()) not in ("bid", "ask"): raise self._err(f"orderbook_l2 {inst}: invalid side {side!r}")
                px, sz = self._fval(df["price"].iat[i], f"{inst}.price", pos=True), self._fval(df["size"].iat[i], f"{inst}.size")
                for old_i in sorted((k for k, v in active.items() if k != inst and (v[2], v[0], k) < (av_ns, ts_ns, inst)), key=lambda k: (active[k][2], active[k][0], k)):
                    oc = active.pop(old_i); yield (old_i, oc[0], oc[1], oc[2], tuple(sorted(oc[3], reverse=True)), tuple(sorted(oc[4])))
                if (cur := active.get(inst)) is not None and cur[0] != ts_ns:
                    oc = active.pop(inst); yield (inst, oc[0], oc[1], oc[2], tuple(sorted(oc[3], reverse=True)), tuple(sorted(oc[4]))); cur = None
                if cur is None: active[inst] = cur = [ts_ns, seq, av_ns, [], [], set()]
                else:
                    if cur[1] != seq: raise self._err(f"orderbook_l2 conflicting sequence for {inst} at {ts_ns}")
                    cur[2] = max(cur[2], av_ns)
                if has_lvl:
                    if (lk := (side, self._ival(df["level"].iat[i], f"{inst}.level", 0))) in cur[5]: raise self._err(f"orderbook_l2 duplicate level {lk} for {inst}")
                    cur[5].add(lk)
                (cur[3] if side == "bid" else cur[4]).append((px, sz))
        for inst, cur in sorted(active.items(), key=lambda kv: (kv[1][2], kv[1][0], kv[0])):
            yield (inst, cur[0], cur[1], cur[2], tuple(sorted(cur[3], reverse=True)), tuple(sorted(cur[4])))

    def _record_monotonic(self, inst: str, b_ts: int, seq: int | None, av_ns: int) -> None:
        if self._last_avail_ns is not None and av_ns < self._last_avail_ns:
            raise self._err(f"orderbook_l2 unsorted available_at_utc for {inst}: {av_ns} < {self._last_avail_ns}")
        self._last_avail_ns = av_ns
        st = self._seen.get(inst)
        if seq is None:
            if st is not None and b_ts <= st[3]:
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: {b_ts} <= {st[3]}")
            self._seen[inst] = [0, 0, b_ts, b_ts, {}]
            return
        if st is None:
            self._seen[inst] = [seq, seq, b_ts, b_ts, {}]
            return
        lo_s, hi_s, lo_t, hi_t, ooo = st
        if (lo_s <= seq <= hi_s) or (seq in ooo):
            raise self._err(f"orderbook_l2 duplicate sequence for {inst}: ({b_ts}, {seq})")
        if seq == hi_s + 1:
            succ = min((k for k in ooo if k > seq), default=None)
            if b_ts <= hi_t or (succ is not None and b_ts >= ooo[succ]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            hi_s, hi_t = seq, b_ts
            while (hi_s + 1) in ooo:
                nxt_t = ooo.pop(hi_s + 1)
                if nxt_t <= hi_t:
                    raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({nxt_t}, {hi_s + 1})")
                hi_s, hi_t = hi_s + 1, nxt_t
        elif seq == lo_s - 1:
            pred = max((k for k in ooo if k < seq), default=None)
            if b_ts >= lo_t or (pred is not None and b_ts <= ooo[pred]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            lo_s, lo_t = seq, b_ts
            while (lo_s - 1) in ooo:
                prv_t = ooo.pop(lo_s - 1)
                if prv_t >= lo_t:
                    raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({prv_t}, {lo_s - 1})")
                lo_s, lo_t = lo_s - 1, prv_t
        elif seq > hi_s + 1:
            pred = max((k for k in ooo if hi_s < k < seq), default=None)
            succ = min((k for k in ooo if k > seq), default=None)
            if b_ts <= (hi_t if pred is None else ooo[pred]) or (succ is not None and b_ts >= ooo[succ]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            ooo[seq] = b_ts
        else:
            pred = max((k for k in ooo if k < seq), default=None)
            succ = min((k for k in ooo if seq < k < lo_s), default=None)
            if b_ts >= (lo_t if succ is None else ooo[succ]) or (pred is not None and b_ts <= ooo[pred]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            ooo[seq] = b_ts
        st[0], st[1], st[2], st[3] = lo_s, hi_s, lo_t, hi_t

    def _check_closed_sequences(self) -> None:
        for inst, st in self._seen.items():
            if st[4]:
                raise self._err(f"orderbook_l2 sequence gap for {inst}: unclosed {sorted(st[4])} outside [{st[0]}, {st[1]}]")

    def _apply_book(self, inst: str, b_ts: int, seq: int | None, av_ns: int, bids: Any, asks: Any) -> bool:
        cur = self._latest.get(inst)
        is_newer = (
            cur is None
            or (seq is not None and cur[1] is not None and seq > cur[1])
            or ((seq is None or cur[1] is None) and b_ts > cur[0])
        )
        if is_newer:
            self._latest[inst] = [b_ts, seq, av_ns, [[p, s] for p, s in bids], [[p, s] for p, s in asks]]
        return is_newer

    def _flush_same_ts(self) -> None:
        if self._same_ts_ns is None:
            return
        for inst, items in self._same_ts_queue.items():
            for b_ts, seq, av_ns, bids, asks in items:
                self._apply_book(inst, b_ts, seq, av_ns, bids, asks)
        self._same_ts_queue.clear()
        self._same_ts_stepped.clear()
        self._same_ts_ns = None

    def advance_to(self, ts_ns: int) -> None:
        if self._same_ts_ns is not None:
            if self._same_ts_ns <= ts_ns:
                self._flush_same_ts()
            else:
                return
        while self._pending is not None and self._pending[3] <= ts_ns:
            inst, b_ts, seq, av_ns, bids, asks = self._pending
            self._record_monotonic(inst, b_ts, seq, av_ns)
            self._apply_book(inst, b_ts, seq, av_ns, bids, asks)
            self._pending = next(self._it, None)

    def stage_same_ts(self, ts_ns: int) -> None:
        """Advance strictly before ``ts_ns`` and stage all snapshots with ``avail_ns == ts_ns`` per instrument."""
        if self._same_ts_ns == ts_ns:
            return
        self.advance_to(ts_ns - 1)
        self._same_ts_ns = ts_ns
        self._same_ts_queue.clear()
        self._same_ts_stepped.clear()
        while self._pending is not None and self._pending[3] == ts_ns:
            inst, b_ts, seq, av_ns, bids, asks = self._pending
            self._record_monotonic(inst, b_ts, seq, av_ns)
            self._same_ts_queue.setdefault(inst, []).append((b_ts, seq, av_ns, bids, asks))
            self._pending = next(self._it, None)

    def step_same_ts(self, inst: str) -> bool:
        """Apply the next genuinely newer staged snapshot for ``inst`` at the staged ``avail_ns``."""
        q = self._same_ts_queue.get(inst)
        while q:
            b_ts, seq, av_ns, bids, asks = q.pop(0)
            if self._apply_book(inst, b_ts, seq, av_ns, bids, asks):
                self._same_ts_stepped.add(inst)
                return True
        return False

    def validate_remaining(self) -> None:
        self._flush_same_ts()
        while self._pending is not None:
            self._record_monotonic(self._pending[0], self._pending[1], self._pending[2], self._pending[3])
            self._pending = next(self._it, None)
        self._check_closed_sequences()

    def has_snapshot(self, inst: str) -> bool:
        return inst in self._latest

    def next_avail_ns(self) -> int | None:
        return self._pending[3] if self._pending is not None else None

    def top_of_book(self, inst: str, *, qty_eps: float = 1e-12) -> tuple[float | None, float | None]:
        """Return strictly causal (best_bid, best_ask) with positive remaining depth, or (None, None)."""
        if (book := self._latest.get(inst)) is None:
            return None, None
        best_bid = next((float(lv[0]) for lv in book[3] if lv[1] > qty_eps), None)
        best_ask = next((float(lv[0]) for lv in book[4] if lv[1] > qty_eps), None)
        return best_bid, best_ask

    def sweep(
        self, inst: str, side: str, qty: float, *, commit: bool = True, allow_partial: bool = False,
        qty_step: float | None = None, qty_eps: float = 1e-12, limit_price: float | None = None,
    ) -> tuple[float, float, float]:
        if limit_price is not None:
            if isinstance(limit_price, bool) or not isinstance(limit_price, Real) or not math.isfinite(float(limit_price)) or float(limit_price) <= 0.0:
                raise self._err(f"Invalid limit_price: {limit_price!r}")
            lim = float(limit_price)
        else:
            lim = None
        if (book := self._latest.get(inst)) is None: raise self._err(f"No causal orderbook_l2 snapshot for {inst}")
        if not (raw_levels := [lv for lv in (book[4] if side == "BUY" else book[3]) if lv[1] > qty_eps]): return 0.0, 0.0, 0.0
        ref_px = raw_levels[0][0]
        levels = raw_levels if lim is None else [lv for lv in raw_levels if (lv[0] <= lim if side == "BUY" else lv[0] >= lim)]
        if not levels: return 0.0, 0.0, ref_px
        avail, fill_q = math.fsum(lv[1] for lv in levels), float(qty)
        if fill_q <= qty_eps: return 0.0, 0.0, ref_px
        if fill_q > avail + qty_eps:
            if not allow_partial: return 0.0, 0.0, ref_px
            if (fill_q := float(quantize_qty_to_step(avail, qty_step, rounding="floor")) if qty_step is not None else avail) <= qty_eps: return 0.0, 0.0, ref_px
        rem, notional = fill_q, 0.0
        for lv in levels:
            take = min(rem, lv[1]); notional += take * lv[0]; rem -= take
            if commit: lv[1] = max(0.0, lv[1] - take)
            if rem <= qty_eps: break
        return fill_q, notional / fill_q, ref_px


def _fill_id_sort_key(fill_id: str) -> tuple[str, int, int, str]:
    for prefix in ("f-", "liq-close-", "liq-open-"):
        if fill_id.startswith(prefix):
            tail = fill_id[len(prefix):]
            if tail and tail.isascii() and tail.isdigit():
                return (prefix, 0, int(tail), fill_id)
    return (fill_id, 1, 0, fill_id)


def _load_orderbook_l2(by_role: Mapping[str, list[tuple[str, Mapping[str, Any]]]], snap_dir: Path) -> dict[str, list[_L2BookSnapshot]]:
    if not (entries := by_role.get(SNAPSHOT_ROLE_ORDERBOOK_L2, ())): return {}
    stream, books = L2OrderbookStream(snap_dir / entries[0][1]["relpath"]), {}
    while stream._pending is not None:
        inst, b_ts, seq, av_ns, bids, asks = stream._pending; stream._record_monotonic(inst, b_ts, seq, av_ns)
        books.setdefault(inst, []).append(_L2BookSnapshot(b_ts, seq, bids, asks, av_ns)); stream._pending = next(stream._it, None)
    stream._check_closed_sequences()
    return books


def _build_mark_bar_index(by_role: Mapping[str, list[tuple[str, Mapping[str, Any]]]], snap_dir: Path, *, cal: SessionCalendar, view: str) -> tuple[dict[tuple[str, str], _BarRow], dict[str, list[_BarRow]]]:
    if not (entries := by_role.get(SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, ())):
        return {}, {}
    E, df = ImportCheckId.EQUITY_MISMATCH, pq.read_table(snap_dir / entries[0][1]["relpath"]).to_pandas()
    cols = set(df.columns)
    close_col = next((c for c in ("mark_close", "close") if c in cols), None)
    _req({"instrument_id", "timestamp_utc"}.issubset(cols) and close_col is not None, E, "mark_and_index_bars missing instrument_id, timestamp_utc, or mark_close/close")
    low_col, high_col = next((c for c in ("mark_low", "low") if c in cols), close_col), next((c for c in ("mark_high", "high") if c in cols), close_col)
    open_col, dcol = next((c for c in ("mark_open", "open") if c in cols), None), next((c for c in ("session_date", "session_id") if c in cols), None)
    ts_vals = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    _req(not ts_vals.isna().any(), E, "mark_and_index_bars contains null or unparseable timestamp_utc")
    if _MARK_OHLC_RANGE_COLS & cols:
        _req("end_utc" in cols, E, "mark_and_index_bars with OHLC range columns requires end_utc completion clock")
    end_vals = pd.to_datetime(df["end_utc"], utc=True, errors="coerce") if "end_utc" in cols else None
    _req(end_vals is None or not end_vals.isna().any(), E, "mark_and_index_bars contains null or unparseable end_utc")
    avail_vals = pd.to_datetime(df["available_at_utc"], utc=True, errors="coerce") if "available_at_utc" in cols else None
    _req(avail_vals is None or not avail_vals.isna().any(), E, "mark_and_index_bars contains null or unparseable available_at_utc")
    by_sess, by_inst = {}, {}
    for i in range(len(df)):
        inst, ts = str(df["instrument_id"].iat[i]).strip(), pd.Timestamp(ts_vals.iloc[i]).as_unit("ns")
        start_ns = int(ts.value)
        if end_vals is not None:
            end_ns = int(pd.Timestamp(end_vals.iloc[i]).as_unit("ns").value)
            _req(end_ns > start_ns, E, f"mark_and_index_bars end_utc <= timestamp_utc for {inst}")
        else:
            end_ns = start_ns
        avail_ns = max(end_ns, int(pd.Timestamp(avail_vals.iloc[i]).as_unit("ns").value)) if avail_vals is not None else end_ns
        owner = cal.session_at(ts, view)
        _req(owner is not None, E, f"mark_and_index_bars timestamp {ts} for {inst} outside declared calendar sessions")
        sess_str = owner.session_date
        if dcol and (decl_s := _norm_date(df[dcol].iat[i], "mark_and_index_bars.session_date")) is not None:
            _req(decl_s == sess_str, E, f"mark_and_index_bars session_date {decl_s!r} disagrees with calendar owner {sess_str!r} for {inst} at {ts}")
        c_px = _req_finite_float(df[close_col].iat[i], E, f"mark_and_index_bars.{close_col}", positive=True)
        l_px = _req_finite_float(df[low_col].iat[i], E, f"mark_and_index_bars.{low_col}", positive=True) if pd.notna(df[low_col].iat[i]) else c_px
        h_px = _req_finite_float(df[high_col].iat[i], E, f"mark_and_index_bars.{high_col}", positive=True) if pd.notna(df[high_col].iat[i]) else c_px
        o_px = _req_finite_float(df[open_col].iat[i], E, f"mark_and_index_bars.{open_col}", positive=True) if (open_col and pd.notna(df[open_col].iat[i])) else c_px
        bar = _BarRow(inst, start_ns, end_ns, sess_str, l_px, h_px, c_px, o_px, avail_ns)
        by_inst.setdefault(inst, []).append(bar)
        if (prev := by_sess.get((inst, sess_str))) is None or (bar.end_ns, bar.start_ns, _bar_avail_ns(bar)) >= (prev.end_ns, prev.start_ns, _bar_avail_ns(prev)):
            by_sess[(inst, sess_str)] = bar
    for blist in by_inst.values():
        blist.sort(key=lambda b: (b.end_ns, b.start_ns, _bar_avail_ns(b)))
    return by_sess, by_inst


def _check_fills_in_bars(
    record: ExecutionRecord, exact: Mapping[tuple[str, int], _BarRow],
    by_inst: Mapping[str, list[_BarRow]], sess_segs: Mapping[str, list[tuple[int, int]]], *, price_eps: float,
    allow_roll_close_fallback: bool = False, qty_eps: float = 1e-9,
    allow_close_liquidation: bool = False,
    require_exact_open: bool = True,
    signal_targets_by_ts: Mapping[int, Mapping[str, float]] | None = None,
    product_roots: Mapping[str, str] | None = None,
    fill_model: str = "bar",
    l2_books: Mapping[str, list[_L2BookSnapshot]] | None = None,
    l2_stream: L2OrderbookStream | None = None,
    mark_by_inst: Mapping[str, list[_BarRow]] | None = None,
    slippage_rate: float | None = None,
    slippage_overrides: Mapping[Any, Any] | None = None,
    expiries: Mapping[str, str] | None = None,
    expiry_tz: str | ZoneInfo = "UTC",
    liq_cf_sessions: Mapping[tuple[str, int], str] | None = None,
    daily_pos_by_sess: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    F, df, matched, fill_mults = ImportCheckId.FILL_OUTSIDE_BAR_RANGE, record.fills.to_pandas(), [], {}
    slip = _req_finite_float(slippage_rate, F, "slippage_rate", non_negative=True) if slippage_rate is not None else None
    if slip is not None:
        _req(slip < 1.0, F, f"slippage_rate: must be < 1.0, got {slip!r}")
    ov_contract, ov_side = normalize_slippage_overrides(slippage_overrides, err_cls=lambda m: _CheckFailed(F, m))
    has_slip = slip is not None or bool(ov_contract or ov_side)
    stream = l2_stream if l2_stream is not None else (L2OrderbookStream(l2_books or {}) if fill_model == "l2_orderbook" else None)
    if df.empty:
        if stream is not None: stream.validate_remaining()
        return matched, fill_mults
    ts_ns_col = record.fills["timestamp_utc"].cast(pa.int64()).to_numpy(zero_copy_only=False)
    sess_rank = {s: r_i for r_i, s in enumerate(sess_segs)}

    def _resolve_liq_sess(inst_id: str, t_ns: int, prev_q: float, fallback: str | None = None) -> str | None:
        start_s = next((s for s, segs in sess_segs.items() if any(a <= t_ns < b for a, b in segs)), None)
        end_s = next((s for s, segs in sess_segs.items() if segs and t_ns == segs[-1][1]), None)
        if end_s is not None and start_s is not None and end_s != start_s:
            if liq_cf_sessions and (decl := liq_cf_sessions.get((inst_id, t_ns))) in (end_s, start_s):
                return decl
            if daily_pos_by_sess is not None and abs(prev_q) > qty_eps and abs(daily_pos_by_sess.get(end_s, {}).get(inst_id, 0.0)) <= qty_eps:
                return end_s
            return start_s
        return start_s or end_s or fallback

    # Determine session & phase before sorting so same-ns ordering follows:
    # D close liq (D, 0) -> D bar_close (D, 1) -> D+1 funding liq (D+1, 0) -> D+1 open fill (D+1, 1).
    pre_sess: list[str | None] = []
    pre_stage: list[int] = []
    for i in range(len(df)):
        r = df.iloc[i]
        fid_i, inst_i, t_i = str(r["fill_id"]), str(r["instrument_id"]), int(ts_ns_col[i])
        if fid_i.startswith("liq-close-"):
            pre_sess.append(_resolve_liq_sess(inst_i, t_i, 1.0))
            pre_stage.append(0)
        elif fid_i.startswith("liq-open-"):
            pre_sess.append(next((s for s, segs in sess_segs.items() if any(a <= t_i < b for a, b in segs)), None))
            pre_stage.append(0)
        elif fill_model == "bar_close" and not fid_i.startswith("exp-"):
            b_end = next((b for b in reversed(by_inst.get(inst_i, ())) if b.end_ns == t_i), None)
            pre_sess.append(b_end.session_date if b_end is not None else next((s for s, segs in sess_segs.items() if any(a <= t_i < b for a, b in segs)), None))
            pre_stage.append(1)
        else:
            pre_sess.append(
                next((s for s, segs in sess_segs.items() if any(a <= t_i < b for a, b in segs)), None)
                or next((s for s, segs in sess_segs.items() if segs and t_i == segs[-1][1]), None)
            )
            pre_stage.append(1)
    order_idx = sorted(
        range(len(df)),
        key=lambda i: (
            int(ts_ns_col[i]),
            sess_rank.get(pre_sess[i], len(sess_rank)) if pre_sess[i] is not None else len(sess_rank),
            pre_stage[i],
            _fill_id_sort_key(str(df.iloc[i]["fill_id"])),
        ),
    )
    batch_signed_by_key: dict[tuple[str, int], float] = {}
    for i in order_idx:
        r = df.iloc[i]
        fid = str(r["fill_id"])
        if fid.startswith(("liq-close-", "liq-open-", "exp-")):
            continue
        key = (str(r["instrument_id"]), int(ts_ns_col[i]))
        sq = float(r["qty"]) if str(r["side"]).upper() == "BUY" else -float(r["qty"])
        batch_signed_by_key[key] = batch_signed_by_key.get(key, 0.0) + sq
    batch_start_pos: dict[tuple[str, int], float] = {}
    running_pos: dict[str, float] = {}
    exp_tz_obj = ZoneInfo(expiry_tz) if isinstance(expiry_tz, str) else expiry_tz

    rec_meta = getattr(record, "metadata", None)
    rec_backend_id = getattr(rec_meta, "backend_id", None)
    rec_strategy_sha = getattr(rec_meta, "strategy_source_sha256", None)
    is_cp_native = rec_backend_id == BackendId.CRYPTO_PERP_NATIVE
    is_nautilus_native_strategy = (
        rec_backend_id == BackendId.NAUTILUS
        and isinstance(rec_strategy_sha, str)
        and bool(rec_strategy_sha.strip())
    )
    l2_latest_only = not is_nautilus_native_strategy

    def _sweep_l2_at_cutoff(
        inst: str, ts_cutoff: int, side: str, qty: float, recorded_px: float, eff_slip: float, *, fill_id: str,
        latest_only: bool = False,
    ) -> None:
        assert stream is not None
        if latest_only:
            stream.advance_to(ts_cutoff)
        else:
            stream.stage_same_ts(ts_cutoff)
            if inst not in stream._same_ts_stepped:
                stream.step_same_ts(inst)
        raw_px = _unslip_price(recorded_px, side, eff_slip, fill_id=fill_id, inst=inst)
        last_fq, last_vwap = 0.0, 0.0
        while True:
            if stream.has_snapshot(inst):
                fq, vwap, _ = stream.sweep(inst, side, qty, commit=False, allow_partial=False, qty_eps=qty_eps)
                last_fq, last_vwap = fq, vwap
                if fq + qty_eps >= qty and vwap > 0.0:
                    exp_px = vwap * (1.0 + eff_slip) if side == "BUY" else vwap * (1.0 - eff_slip)
                    if (
                        math.isclose(raw_px, vwap, rel_tol=1e-9, abs_tol=price_eps)
                        and math.isclose(recorded_px, exp_px, rel_tol=1e-9, abs_tol=price_eps)
                    ):
                        stream.sweep(inst, side, qty, commit=True, allow_partial=False, qty_eps=qty_eps)
                        return
            if latest_only or not stream.step_same_ts(inst):
                break
        _req(stream.has_snapshot(inst), F, f"No causal orderbook_l2 snapshot for {inst}")
        _req(last_fq + qty_eps >= qty and last_vwap > 0.0, F, f"fill {fill_id!r} ({inst}): qty {qty} exceeds remaining L2 {side} depth")
        exp_px = last_vwap * (1.0 + eff_slip) if side == "BUY" else last_vwap * (1.0 - eff_slip)
        _req(
            False,
            F,
            f"fill {fill_id!r} ({inst}): price {recorded_px} (raw {raw_px}) != exact L2 {side} VWAP {last_vwap} with slippage {eff_slip} ({exp_px})",
        )

    for idx in order_idx:
        row = df.iloc[idx]
        fill_id = str(row["fill_id"])
        inst, price, qty, mult, fee, side, ts_ns = (
            str(row["instrument_id"]), float(row["price"]), float(row["qty"]),
            float(row["multiplier"]), float(row["fee"]), str(row["side"]).upper(), int(ts_ns_col[idx]),
        )
        signed_qty = qty if side == "BUY" else -qty
        prior_pos = running_pos.get(inst, 0.0)
        is_close_liq = fill_id.startswith("liq-close-")
        is_open_liq = fill_id.startswith("liq-open-")
        is_liq = is_close_liq or is_open_liq
        is_expiry_settle = fill_id.startswith("exp-")
        fb_ok = False
        l2_consumed = False
        if is_expiry_settle:
            # Explicit zero-slippage policy for expiry settlement fills (raw_px == recorded_px).
            exp_date = (expiries or {}).get(inst)
            _req(exp_date is not None, F, f"fill {fill_id!r} ({inst}): expiry settlement fill requires declared expiry_date")
            _req(abs(prior_pos) > qty_eps and prior_pos * signed_qty < 0.0 and abs(prior_pos + signed_qty) <= qty_eps, F, f"fill {fill_id!r} ({inst}): expiry settlement must strictly close an existing position to zero")
            sess_date = next((s for s, segs in sess_segs.items() if any(a <= ts_ns < b for a, b in segs)), None) or next((s for s, segs in sess_segs.items() if segs and ts_ns == segs[-1][1]), None)
            _req(sess_date is not None and sess_date == exp_date, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): expiry settlement session {sess_date!r} != expiry_date {exp_date!r}")
            d_exp = date.fromisoformat(exp_date[:10])
            exp_lower_ns = int(datetime(d_exp.year, d_exp.month, d_exp.day, 23, 59, 59, tzinfo=exp_tz_obj).astimezone(timezone.utc).timestamp()) * 1_000_000_000
            _req(ts_ns >= exp_lower_ns, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): expiry settlement precedes contract expiry clock ({exp_date} 23:59:59 {exp_tz_obj})")
            l2_matched = False
            if fill_model == "l2_orderbook":
                assert stream is not None
                if l2_latest_only:
                    stream.advance_to(ts_ns)
                else:
                    stream.stage_same_ts(ts_ns)
                    if inst not in stream._same_ts_stepped:
                        stream.step_same_ts(inst)
                had_exec_depth, last_vwap = False, 0.0
                while True:
                    if stream.has_snapshot(inst):
                        fq, vwap, _ = stream.sweep(inst, side, qty, commit=False, allow_partial=False, qty_eps=qty_eps)
                        if fq + qty_eps >= qty and vwap > 0.0:
                            had_exec_depth, last_vwap = True, vwap
                            if math.isclose(price, vwap, rel_tol=0.0, abs_tol=price_eps):
                                stream.sweep(inst, side, qty, commit=True, allow_partial=False, qty_eps=qty_eps)
                                l2_matched = True
                                l2_consumed = True
                                break
                    if l2_latest_only or not stream.step_same_ts(inst):
                        break
                if not l2_matched and had_exec_depth:
                    _req(False, F, f"fill {fill_id!r} ({inst}): expiry price {price} != exact zero-slippage L2 {side} VWAP {last_vwap}")
            if not l2_matched:
                cov_bar = next((b for b in reversed(by_inst.get(inst, ())) if b.session_date == sess_date and b.start_ns <= ts_ns <= b.end_ns), None)
                if cov_bar is not None:
                    _req(math.isfinite(cov_bar.low) and math.isfinite(cov_bar.high) and cov_bar.low - price_eps <= price <= cov_bar.high + price_eps, F, f"fill {fill_id!r} ({inst}): expiry price {price} outside covering bar [{cov_bar.low}, {cov_bar.high}]")
                else:
                    prev_bar = next((b for b in reversed(by_inst.get(inst, ())) if b.end_ns <= ts_ns and math.isfinite(b.close)), None)
                    _req(prev_bar is not None and math.isclose(price, prev_bar.close, rel_tol=0.0, abs_tol=price_eps), F, f"fill {fill_id!r} ({inst}): expiry price {price} != causal prior close")
        elif fill_model == "l2_orderbook":
            assert stream is not None
            if is_liq:
                _req(allow_close_liquidation, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): liquidation fill requires allow_close_liquidation")
                pos_ok = (
                    abs(prior_pos) > qty_eps and prior_pos * signed_qty < 0.0
                    and (abs(prior_pos + signed_qty) <= qty_eps if is_close_liq else abs(signed_qty) <= abs(prior_pos) + qty_eps)
                )
                _req(pos_ok, F, f"fill {fill_id!r} ({inst}): liquidation must {'close' if is_close_liq else 'reduce'} an existing position")
                sess_date = _resolve_liq_sess(inst, ts_ns, prior_pos) if is_close_liq else next((s for s, segs in sess_segs.items() if any(a <= ts_ns < b for a, b in segs)), None)
            else:
                sess_date = next((s for s, segs in sess_segs.items() if any(a <= ts_ns < b for a, b in segs)), None)
            _req(sess_date is not None, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
            l2_cutoff = (ts_ns - 1) if (is_cp_native and is_close_liq and (s_segs := sess_segs.get(sess_date)) and ts_ns == s_segs[-1][1]) else ts_ns
            eff_slip = 0.0 if is_liq else resolve_effective_slippage(inst, side, slip or 0.0, ov_contract, ov_side)
            _sweep_l2_at_cutoff(inst, l2_cutoff, side, qty, price, eff_slip, fill_id=fill_id, latest_only=l2_latest_only)
            l2_consumed = True
        elif is_close_liq:
            # Explicit zero-slippage policy for close liquidation fills.
            _req(allow_close_liquidation, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): close liquidation fill requires allow_close_liquidation")
            bar = _match_close_liquidation_bar(inst, ts_ns, price, signed_qty, prior_pos, by_inst, sess_segs, price_eps=price_eps, qty_eps=qty_eps)
            if bar is None and mark_by_inst:
                bar = _match_close_liquidation_bar(inst, ts_ns, price, signed_qty, prior_pos, mark_by_inst, sess_segs, price_eps=price_eps, qty_eps=qty_eps, allow_prior_end=True)
            _req(bar is not None, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): invalid close liquidation fill")
            sess_date = _resolve_liq_sess(inst, ts_ns, prior_pos, fallback=bar.session_date)
        elif is_open_liq:
            # Explicit zero-slippage policy for deferred liquidation fills (full or partial IOC reduction) at tradable open bar.
            _req(allow_close_liquidation, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): deferred liquidation fill requires allow_close_liquidation")
            _req(abs(prior_pos) > qty_eps and prior_pos * signed_qty < 0.0 and abs(signed_qty) <= abs(prior_pos) + qty_eps, F, f"fill {fill_id!r} ({inst}): deferred liquidation must reduce an existing position without overshooting")
            bar = exact.get((inst, ts_ns))
            _req(bar is not None and math.isfinite(bar.open), F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): deferred liquidation requires exact tradable open bar")
            sess_date = bar.session_date
            segs = sess_segs.get(sess_date)
            _req(segs is None or any(a <= ts_ns < b for a, b in segs), F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
            _req(math.isclose(price, bar.open, rel_tol=1e-9, abs_tol=price_eps), F, f"fill {fill_id!r} ({inst}): deferred liquidation price {price} != zero-slippage bar.open {bar.open}")
        elif fill_model == "bar_close":
            bar = next((b for b in reversed(by_inst.get(inst, ())) if b.end_ns == ts_ns), None)
            _req(bar is not None and math.isfinite(bar.close), F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): no completed bar ending at bar_close timestamp")
            sess_date = bar.session_date
            segs = sess_segs.get(sess_date)
            _req(segs is None or any(a <= ts_ns <= b for a, b in segs), F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
            eff_slip = resolve_effective_slippage(inst, side, slip or 0.0, ov_contract, ov_side)
            raw_px = _unslip_price(price, side, eff_slip, fill_id=fill_id, inst=inst)
            exp_px = bar.close * (1.0 + eff_slip) if side == "BUY" else bar.close * (1.0 - eff_slip)
            _req(
                math.isclose(raw_px, bar.close, rel_tol=1e-9, abs_tol=price_eps)
                and math.isclose(price, exp_px, rel_tol=1e-9, abs_tol=price_eps),
                F,
                f"fill {fill_id!r} ({inst}): bar_close price {price} (raw {raw_px}) != causal {exp_px}",
            )
        else:
            batch_key = (inst, ts_ns)
            if batch_key not in batch_start_pos:
                batch_start_pos[batch_key] = prior_pos
            use_exact = require_exact_open or (fill_model == "bar_open" and has_slip)
            bar = exact.get((inst, ts_ns)) if use_exact else _match_bar(inst, ts_ns, exact, by_inst)
            if bar is not None and math.isfinite(bar.open):
                sess_date = bar.session_date
                segs = sess_segs.get(sess_date)
                _req(segs is None or any(a <= ts_ns <= b for a, b in segs), F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
                eff_slip = resolve_effective_slippage(inst, side, slip or 0.0, ov_contract, ov_side) if has_slip else 0.0
                raw_px = _unslip_price(price, side, eff_slip, fill_id=fill_id, inst=inst)
                if fill_model == "bar_open" and (has_slip or require_exact_open):
                    exp_px = bar.open * (1.0 + eff_slip) if side == "BUY" else bar.open * (1.0 - eff_slip)
                    _req(
                        math.isclose(raw_px, bar.open, rel_tol=1e-9, abs_tol=price_eps)
                        and math.isclose(price, exp_px, rel_tol=1e-9, abs_tol=price_eps),
                        F,
                        f"fill {fill_id!r} ({inst}): bar_open price {price} (raw {raw_px}) != causal {exp_px}",
                    )
                else:
                    range_tol = max(price_eps, 1e-9 * max(abs(bar.low), abs(bar.high), abs(raw_px))) if eff_slip > 0.0 else price_eps
                    _req(
                        math.isfinite(bar.low) and math.isfinite(bar.high)
                        and bar.low - range_tol <= raw_px <= bar.high + range_tol,
                        F,
                        f"fill {fill_id!r} ({inst}): raw price {raw_px} (recorded {price}, slippage {eff_slip}) outside [{bar.low}, {bar.high}]",
                    )
            else:
                # Explicit zero-slippage policy for roll close fallback fills (recorded_px == causal last_close).
                fb_ok = bool(allow_roll_close_fallback and _is_causal_last_close_fallback(
                    inst, ts_ns, price, side, qty, bar, by_inst, prior_pos,
                    price_eps=price_eps, qty_eps=qty_eps,
                    signal_targets_by_ts=signal_targets_by_ts,
                    batch_start_pos=batch_start_pos.get(batch_key, prior_pos),
                    batch_signed_qty=batch_signed_by_key.get(batch_key, signed_qty),
                    product_roots=product_roots,
                ))
                _req(fb_ok, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): no matching bar")
                sess_date = bar.session_date if bar is not None else next((s for s, segs in sess_segs.items() if any(a <= ts_ns <= b for a, b in segs)), None)
                _req(sess_date is not None, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
                segs = sess_segs.get(sess_date)
                _req(segs is None or any(a <= ts_ns <= b for a, b in segs), F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
        _req(inst not in fill_mults or abs(fill_mults[inst] - mult) <= 1e-9, ImportCheckId.EQUITY_MISMATCH, f"fill {fill_id!r} ({inst}): inconsistent multiplier {mult}")
        fill_mults[inst] = mult
        running_pos[inst] = prior_pos + signed_qty
        matched.append({"fill_id": fill_id, "instrument_id": inst, "session_date": sess_date, "ts_ns": ts_ns, "qty": qty, "signed_qty": signed_qty, "price": price, "multiplier": mult, "fee": fee, "roll_close_fallback": fb_ok, "l2_consumed": l2_consumed})
    if stream is not None: stream.validate_remaining()
    return matched, fill_mults


def _check_position_continuity(
    record: ExecutionRecord, matched_fills: list[dict[str, Any]], *, expected_sessions: list[str], expiries: Mapping[str, str], qty_eps: float,
) -> dict[str, dict[str, float]]:
    C, fills_by_sess, pos_by_sess = ImportCheckId.POSITION_CONTINUITY, {}, {}
    for f in matched_fills:
        _req(f["qty"] >= 0.0, C, f"fill {f['fill_id']!r}: negative qty {f['qty']}")
        _req((exp := expiries.get(f["instrument_id"])) is None or f["session_date"] <= exp, C, f"fill {f['fill_id']!r}: {f['instrument_id']} traded after expiry {exp}")
        bucket = fills_by_sess.setdefault(f["session_date"], {})
        bucket[f["instrument_id"]] = bucket.get(f["instrument_id"], 0.0) + f["signed_qty"]
    for row in record.daily_positions.to_pandas().itertuples(index=False):
        pos_by_sess.setdefault(str(row.session_date), {})[str(row.instrument_id)] = float(row.qty)
    expected_set = set(expected_sessions)
    for tbl_name, raw_dates in (
        ("equity", record.equity["session_date"].to_pylist()),
        ("daily_positions", pos_by_sess.keys()),
        ("costs", record.costs["session_date"].to_pylist()),
        ("fills", fills_by_sess.keys()),
    ):
        extra = sorted({str(d) for d in raw_dates} - expected_set)
        _req(not extra, C, f"Record {tbl_name} contains session_date outside snapshot window: {extra}")
    prev_pos: dict[str, float] = {}
    for sess in expected_sessions:
        rec_s, fl_s = pos_by_sess.get(sess, {}), fills_by_sess.get(sess, {})
        for inst in sorted(set(prev_pos) | set(fl_s) | set(rec_s)):
            expected, actual = prev_pos.get(inst, 0.0) + fl_s.get(inst, 0.0), rec_s.get(inst, 0.0)
            _req(abs(actual - expected) <= qty_eps, C, f"I6 mismatch on {sess} for {inst}: actual={actual} != expected={expected}")
            _req((exp := expiries.get(inst)) is None or sess <= exp or abs(actual) <= qty_eps, C, f"I6 violation on {sess}: {inst} held (qty={actual}) after expiry {exp}")
            if abs(actual) > qty_eps:
                prev_pos[inst] = actual
            else:
                prev_pos.pop(inst, None)
    return pos_by_sess


def _balance_tol(open_eq: float, close_eq: float, *, equity_atol: float) -> float:
    """Scale balance reconciliation tolerance strictly by balance ULP, never coarse rel_tol."""
    return max(equity_atol, 4.0 * max(math.ulp(float(open_eq)), math.ulp(float(close_eq))))


def _check_cashflows(
    record: ExecutionRecord,
    *,
    cal: SessionCalendar,
    view: str,
    expected_sessions: list[str],
    sess_segs: Mapping[str, list[tuple[int, int]]],
    base_currency: str,
) -> dict[str, list[dict[str, Any]]]:
    """Validate cashflows PK, session ownership (half-open midnight), currency/FX, and finite amounts."""
    E = ImportCheckId.EQUITY_MISMATCH
    cf_df = record.cashflows.to_pandas()
    if cf_df.empty:
        return {}
    ts_ns_col = record.cashflows["timestamp_utc"].cast(pa.int64()).to_numpy(zero_copy_only=False)
    expected_set = set(expected_sessions)
    base_ccy = str(base_currency).strip().upper()
    seen_ids: set[str] = set()
    by_sess: dict[str, list[dict[str, Any]]] = {}
    for idx, row in enumerate(cf_df.itertuples(index=False)):
        cf_id = str(row.cashflow_id).strip()
        _req(bool(cf_id) and cf_id not in seen_ids, E, f"cashflow {cf_id!r}: duplicate or empty cashflow_id")
        seen_ids.add(cf_id)
        s_date = str(row.session_date).strip()
        _req(s_date in expected_set, E, f"cashflow {cf_id!r}: session_date {s_date!r} outside snapshot window")
        amount, fx = float(row.amount), float(row.fx_rate_to_base)
        _req(math.isfinite(amount), E, f"cashflow {cf_id!r}: non-finite amount {amount!r}")
        _req(
            math.isfinite(fx) and fx == 1.0,
            E,
            f"cashflow {cf_id!r}: fx_rate_to_base={fx!r} != 1.0 is unsupported (fail-closed)",
        )
        ccy = str(row.currency).strip().upper()
        _req(
            ccy == base_ccy,
            E,
            f"cashflow {cf_id!r}: currency {ccy!r} != base_currency {base_ccy!r} is unsupported (fail-closed)",
        )
        ts_ns = int(ts_ns_col[idx])
        ts_utc = pd.Timestamp(ts_ns, unit="ns", tz="UTC")
        try:
            owner = cal.session_at(ts_utc, view)
        except (CalendarCoverageError, ValueError) as exc:
            raise _CheckFailed(E, f"cashflow {cf_id!r}: timestamp {ts_utc} outside calendar coverage ({exc})") from exc
        if owner is not None:
            segs = sess_segs.get(s_date)
            liq_close_end = str(row.kind) == "liquidation" and segs is not None and ts_ns == segs[-1][1]
            _req(
                owner.session_date == s_date or liq_close_end,
                E,
                f"cashflow {cf_id!r}: timestamp {ts_utc} belongs to session {owner.session_date!r}, not {s_date!r}",
            )
        else:
            segs = sess_segs.get(s_date)
            _req(
                segs is not None and ts_ns == segs[-1][1],
                E,
                f"cashflow {cf_id!r}: timestamp {ts_utc} outside declared trading session {s_date!r}",
            )
        by_sess.setdefault(s_date, []).append({
            "cashflow_id": cf_id,
            "ts_ns": ts_ns,
            "session_date": s_date,
            "instrument_id": str(row.instrument_id).strip() if row.instrument_id is not None and pd.notna(row.instrument_id) and str(row.instrument_id).strip() else None,
            "venue": str(row.venue).strip() if row.venue is not None and pd.notna(row.venue) and str(row.venue).strip() else None,
            "kind": str(row.kind),
            "amount": amount,
            "fx_rate_to_base": fx,
            "base_amount": amount * fx,
        })
    for rows in by_sess.values():
        rows.sort(key=lambda r: (r["ts_ns"], r["cashflow_id"]))
    return by_sess


def _venue_eod_equities(
    fills_by_sess: Mapping[str, Sequence[Mapping[str, Any]]], cashflows_by_sess: Mapping[str, Sequence[Mapping[str, Any]]],
    pos_by_sess: Mapping[str, Mapping[str, float]], mark_by_sess: Mapping[tuple[str, str], _BarRow], *,
    expected_sessions: Sequence[str], multipliers: Mapping[str, float],
    venue_by_instrument: Mapping[str, str], venue_capitals: Mapping[str, float], qty_eps: float,
) -> dict[tuple[str, str], float]:
    E, out = ImportCheckId.EQUITY_MISMATCH, {}
    for v, cap in venue_capitals.items():
        eq, prev_pos, prev_px = _req_finite_float(cap, E, f"venue_capitals[{v!r}]", positive=True), {}, {}
        for ps in expected_sessions:
            vf = [f for f in fills_by_sess.get(ps, ()) if venue_by_instrument.get(f["instrument_id"]) == v]
            vc = [
                c for c in cashflows_by_sess.get(ps, ())
                if (venue_by_instrument.get(str(c["instrument_id"])) == v if c.get("instrument_id") is not None else c.get("venue") == v)
            ]
            for k in (*prev_pos, *(f["instrument_id"] for f in vf)): _req((k, ps) in mark_by_sess and k in multipliers, E, f"Missing mark bar or multiplier for {k} on {ps}")
            eq += math.fsum([q * (mark_by_sess[(k, ps)].close - prev_px[k]) * multipliers[k] for k, q in prev_pos.items()] + [f["signed_qty"] * (mark_by_sess[(f["instrument_id"], ps)].close - f["price"]) * f["multiplier"] for f in vf]) - math.fsum(f["fee"] for f in vf) + math.fsum(c["base_amount"] for c in vc)
            out[(v, ps)] = eq
            prev_pos = {k: float(q) for k, q in pos_by_sess.get(ps, {}).items() if abs(q) > qty_eps and venue_by_instrument.get(k) == v}
            for k in prev_pos: _req((k, ps) in mark_by_sess, E, f"Missing EOD mark bar for held {k} on {ps}")
            prev_px = {k: mark_by_sess[(k, ps)].close for k in prev_pos}
    return out


def _close_exact(act: float, exp: float, rel_tol: float) -> bool:
    return math.isclose(act, 0.0, rel_tol=0.0, abs_tol=1e-15) if exp == 0.0 else (act != 0.0 and math.isclose(act, exp, rel_tol=rel_tol, abs_tol=4.0 * math.ulp(exp)))


def _check_funding_cashflows(
    tables_by_role: Mapping[str, list[tuple[str, Mapping[str, Any]]]], snap_dir: Path,
    matched_fills: Sequence[Mapping[str, Any]], cashflows_by_sess: Mapping[str, Sequence[Mapping[str, Any]]],
    price_by_inst: Mapping[str, list[_BarRow]], sess_segs: Mapping[str, list[tuple[int, int]]], *,
    multipliers: Mapping[str, float], equity_atol: float, equity_rtol: float, qty_eps: float,
    valuation_price_source: str, carry_model_kind: str | None = None, funding_settlement_hours: Sequence[int] | None = None,
) -> list[tuple[str, int, str]]:
    """Bidirectionally verify funding cashflows 1-to-1 and return trusted funding clock events ``(cid, ts_ns, session)``."""
    E, fund_cfs = ImportCheckId.EQUITY_MISMATCH, [c for rows in cashflows_by_sess.values() for c in rows if c["kind"] == "funding"]
    _req(carry_model_kind is None or carry_model_kind in _VALID_CARRY_MODELS, E, f"Unsupported carry_model_kind {carry_model_kind!r}")
    if carry_model_kind == "none": _req(not fund_cfs, E, "Funding cashflows are forbidden when carry_model_kind='none'"); return []
    has_fr = SNAPSHOT_ROLE_FUNDING_RATES in tables_by_role
    if not ((carry_model_kind == "funding_rate") or (has_fr and (valuation_price_source == "mark_price" or bool(fund_cfs)))):
        _req(not (fund_cfs and valuation_price_source == "mark_price"), E, "Funding cashflows under mark_price valuation require snapshot role='funding_rates'"); return []
    _req(has_fr, E, "carry_model_kind='funding_rate' requires snapshot role='funding_rates'")
    df = pq.read_table(snap_dir / tables_by_role[SNAPSHOT_ROLE_FUNDING_RATES][0][1]["relpath"]).to_pandas()
    cols, ts_col = set(df.columns), ("settlement_ts_utc" if "settlement_ts_utc" in df.columns else ("timestamp_utc" if "timestamp_utc" in df.columns else None))
    _req({"instrument_id", "funding_rate"}.issubset(cols) and ts_col is not None, E, "funding_rates missing required columns")
    rates: dict[tuple[str, int], tuple[float, int]] = {}
    if not df.empty:
        _req(not (ts_vals := pd.to_datetime(df[ts_col], utc=True, errors="coerce")).isna().any(), E, "funding_rates invalid timestamp")
        ts_arr, av_arr = pd.DatetimeIndex(ts_vals).as_unit("ns").asi8, None
        if "available_at_utc" in cols:
            _req(not (av_vals := pd.to_datetime(df["available_at_utc"], utc=True, errors="coerce")).isna().any(), E, "funding_rates invalid available_at_utc")
            av_arr = pd.DatetimeIndex(av_vals).as_unit("ns").asi8
        for i in range(len(df)):
            cid, t_ns = str(df["instrument_id"].iat[i]).strip(), int(ts_arr[i])
            rate, av_ns = _req_finite_float(df["funding_rate"].iat[i], E, "funding_rates.funding_rate"), (int(av_arr[i]) if av_arr is not None else t_ns)
            if (prev := rates.get((cid, t_ns))) is not None:
                _req(math.isclose(prev[0], rate, rel_tol=0.0, abs_tol=1e-15), E, f"Conflicting duplicate funding_rate for ({cid}, {t_ns})")
                rates[(cid, t_ns)] = (rate, max(prev[1], av_ns))
            else: rates[(cid, t_ns)] = (rate, av_ns)
    bounds = [(a, b) for segs in sess_segs.values() for a, b in segs]
    win_lo, win_hi = (min(a for a, _ in bounds), max(b for _, b in bounds)) if bounds else (None, None)
    expected_funding: dict[tuple[str, int], float] = {}
    funding_schedule: list[tuple[str, int, str]] = []
    for (cid, t_ns), (rate, av_ns) in rates.items():
        if (win_lo is not None and not (win_lo <= t_ns < win_hi)) or (funding_settlement_hours is not None and not funding_settlement_hour_matches(t_ns, funding_settlement_hours)): continue
        t_sess = next((s for s, segs in sess_segs.items() if any(a <= t_ns < b for a, b in segs)), None)
        if t_sess is not None:
            funding_schedule.append((cid, t_ns, t_sess))
        q_pre = math.fsum(
            f["signed_qty"] for f in matched_fills
            if f["instrument_id"] == cid and ((t_sess is not None and "session_date" in f and f["session_date"] < t_sess) or int(f["ts_ns"]) < t_ns)
        )
        if abs(q_pre) <= qty_eps: continue
        _req(av_ns <= t_ns, E, f"Funding rate for ({cid}, {t_ns}): available_at_utc {av_ns} > settlement {t_ns}")
        mbar = _latest_causal_bar(price_by_inst.get(cid, ()), t_ns)
        _req(mbar is not None, E, f"Missing causal price bar for funding settlement ({cid}, {t_ns})")
        expected_funding[(cid, t_ns)] = -q_pre * mbar.close * _req_finite_float(multipliers.get(cid), E, f"multipliers[{cid!r}]", positive=True) * rate
    seen_cf: set[tuple[str, int]] = set()
    for cf in fund_cfs:
        cid, t_ns = cf.get("instrument_id"), int(cf["ts_ns"])
        _req(bool(cid) and (key := (str(cid), t_ns)) not in seen_cf and key in expected_funding, E, f"Invalid/duplicate/unbacked funding cashflow {cf['cashflow_id']!r}")
        seen_cf.add(key); exp_amt, act_amt = expected_funding[key], float(cf["base_amount"])
        _req(_close_exact(act_amt, exp_amt, max(equity_rtol, 1e-9)), E, f"Funding cashflow {cf['cashflow_id']!r} ({cid}) amount={act_amt:.12g} != expected={exp_amt:.12g}")
    for key, exp_amt in expected_funding.items():
        if exp_amt != 0.0: _req(key in seen_cf, E, f"Missing required funding cashflow for {key}: expected={exp_amt:.12g}")
    return funding_schedule


def _check_liquidation_fee_cashflows(
    matched_fills: Sequence[Mapping[str, Any]], cashflows_by_sess: Mapping[str, Sequence[Mapping[str, Any]]], *,
    liquidation_fee_rate: float | None, equity_atol: float,
) -> tuple[dict[tuple[str, int], Mapping[str, Any]], list[tuple[str, int, str, str]]]:
    E = ImportCheckId.EQUITY_MISMATCH
    fee_r = _req_finite_float(liquidation_fee_rate, E, "liquidation_fee_rate", non_negative=True) if liquidation_fee_rate is not None else None
    liq_fills: dict[tuple[str, int], Mapping[str, Any]] = {}; liq_events: list[tuple[str, int, str, str]] = []; seen_cf: set[tuple[str, int]] = set()
    for f in matched_fills:
        if str(f["fill_id"]).startswith("liq-"):
            lkey = (str(f["instrument_id"]), int(f["ts_ns"])); _req(lkey not in liq_fills, E, f"Duplicate liquidation fill for {lkey}: {f['fill_id']!r}")
            liq_fills[lkey] = f; liq_events.append((lkey[0], lkey[1], str(f["session_date"]), f"fill {f['fill_id']!r}"))
    for s_date, cfs in cashflows_by_sess.items():
        for cf in cfs:
            if cf["kind"] != "liquidation": continue
            _req(bool(cf.get("instrument_id")) and float(cf["base_amount"]) <= equity_atol, E, f"Invalid liquidation cashflow {cf['cashflow_id']!r}")
            lkey = (str(cf["instrument_id"]), int(cf["ts_ns"])); _req(lkey not in seen_cf, E, f"Duplicate liquidation cashflow for {lkey}: {cf['cashflow_id']!r}"); seen_cf.add(lkey)
            if liq_fills or fee_r is not None:
                _req(lkey in liq_fills, E, f"Liquidation cashflow {cf['cashflow_id']!r} has no matching liquidation fill at {lkey}")
                if fee_r is not None:
                    lf = liq_fills[lkey]; exp_lf = -float(lf["qty"]) * float(lf["price"]) * float(lf["multiplier"]) * fee_r
                    _req(_close_exact(float(cf["base_amount"]), exp_lf, 1e-9), E, f"Liquidation fee {cf['cashflow_id']!r} mismatch: {cf['base_amount']} != {exp_lf}")
            liq_events.append((lkey[0], lkey[1], s_date, f"cashflow {cf['cashflow_id']!r}"))
    if fee_r is not None and fee_r > 0.0:
        for lkey, lf in liq_fills.items(): _req(lkey in seen_cf, E, f"Missing required liquidation fee cashflow for fill {lf['fill_id']!r} at {lkey}")
    return liq_fills, liq_events


def _check_mark_liquidations(
    matched_fills: list[dict[str, Any]], cashflows_by_sess: Mapping[str, Sequence[Mapping[str, Any]]],
    pos_by_sess: Mapping[str, Mapping[str, float]], recomputed_eod_eq: Mapping[str, float],
    mark_by_sess: Mapping[tuple[str, str], _BarRow], mark_by_inst: Mapping[str, list[_BarRow]], *,
    expected_sessions: list[str], initial_capital: float, multipliers: Mapping[str, float],
    maintenance_margin_rates: Mapping[str, float] | None, equity_atol: float, qty_eps: float,
    margin_mode: str = "cross", margin_rates: Mapping[str, float] | None = None,
    venue_by_instrument: Mapping[str, str] | None = None, venue_capitals: Mapping[str, float] | None = None,
    liquidation_fee_rate: float | None = None,
    sess_segs: Mapping[str, list[tuple[int, int]]] | None = None,
    costs_other: Mapping[str, float] | None = None,
    funding_schedule: Sequence[tuple[str, int, str]] | None = None,
    backend_id: BackendId | None = None,
) -> None:
    """Verify reported liquidations AND independently detect omitted mandatory MMR liquidations causally."""
    E = ImportCheckId.EQUITY_MISMATCH
    _req(margin_mode in ("cross", "isolated"), E, f"Unsupported margin_mode {margin_mode!r}")
    _, liq_events = _check_liquidation_fee_cashflows(matched_fills, cashflows_by_sess, liquidation_fee_rate=liquidation_fee_rate, equity_atol=equity_atol)
    has_mmr = isinstance(maintenance_margin_rates, Mapping) and bool(maintenance_margin_rates)
    if liq_events:
        _req(has_mmr, E, "Mark-price liquidation requires trusted non-empty maintenance_margin_rates")
    elif not has_mmr:
        return
    assert maintenance_margin_rates is not None

    expected_set = set(expected_sessions)
    strict_clock = sess_segs is not None
    require_full_liq = strict_clock or backend_id == BackendId.CRYPTO_PERP_NATIVE
    use_venues = bool(margin_mode == "cross" and venue_by_instrument and venue_capitals)
    wallet: dict[str, float] = (
        {v: _req_finite_float(cap, E, f"venue_capitals[{v!r}]", positive=True) for v, cap in (venue_capitals or {}).items()}
        if use_venues else {"__ALL__": float(initial_capital)}
    )
    def _venue_of(inst: str) -> str:
        if not use_venues:
            return "__ALL__"
        assert venue_by_instrument is not None and venue_capitals is not None
        _req(inst in venue_by_instrument and venue_by_instrument[inst] in venue_capitals, E, f"Missing venue mapping/capital for {inst!r}")
        return venue_by_instrument[inst]

    def _cf_venue(c: Mapping[str, Any]) -> str:
        if not use_venues:
            return "__ALL__"
        cid_c = c.get("instrument_id")
        if cid_c is not None and not pd.isna(cid_c) and str(cid_c).strip():
            return _venue_of(str(cid_c).strip())
        raw_v = c.get("venue")
        v_str = str(raw_v).strip() if raw_v is not None and not pd.isna(raw_v) and str(raw_v).strip() else None
        _req(v_str is not None and v_str in wallet, E, f"Cashflow {c.get('cashflow_id')!r}: missing or unknown venue {v_str!r} in multi-venue mode")
        assert v_str is not None
        return v_str

    # Bucket fills, cashflows, trusted funding clock, and causal mark bar deliveries per (session, ts_ns).
    fills_by_s_t: dict[tuple[str, int], list[dict[str, Any]]] = {}
    liq_fills_by_s: dict[str, list[tuple[str, int]]] = {}
    for f in matched_fills:
        key = (str(f["session_date"]), int(f["ts_ns"]))
        fills_by_s_t.setdefault(key, []).append(f)
        if str(f["fill_id"]).startswith("liq-"):
            liq_fills_by_s.setdefault(key[0], []).append((str(f["instrument_id"]), key[1]))
    cfs_by_s_t: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for s_d, rows in cashflows_by_sess.items():
        for c in rows:
            cfs_by_s_t.setdefault((s_d, int(c["ts_ns"])), []).append(c)
    sched_fund_by_s_t: dict[tuple[str, int], set[str]] = {}
    for f_cid, f_ts, f_s in (funding_schedule or ()):
        if f_s in expected_set:
            sched_fund_by_s_t.setdefault((f_s, int(f_ts)), set()).add(str(f_cid))
    marks_by_s_t: dict[tuple[str, int], list[_BarRow]] = {}
    sess_end_list = [(s, sess_segs[s][-1][1]) for s in expected_sessions if sess_segs and s in sess_segs and sess_segs[s]]
    for blist in mark_by_inst.values():
        for b in blist:
            av = _bar_avail_ns(b)
            if sess_end_list:
                if av > sess_end_list[-1][1]:
                    continue
                if b.start_ns < av:
                    target_s = next((s for s, end_b in sess_end_list if av <= end_b), None)
                else:
                    target_s = next((s for s in expected_sessions if s in (sess_segs or {}) and any(a <= av < e for a, e in sess_segs[s])), None) or (b.session_date if b.session_date in expected_set else None)
            else:
                target_s = b.session_date if b.session_date in expected_set else None
            if target_s is not None:
                marks_by_s_t.setdefault((target_s, av), []).append(b)

    qty: dict[str, float] = {}
    avg_e: dict[str, float] = {}
    iso_m: dict[str, float] = {}
    opened_ns: dict[str, int] = {}
    last_mark: dict[str, _BarRow] = {}
    verified_events: set[tuple[str, int, str]] = set()

    def _apply_fill(f: Mapping[str, Any]) -> None:
        inst, dq, px = str(f["instrument_id"]), float(f["signed_qty"]), float(f["price"])
        mult, fv = float(f["multiplier"]), float(f["fee"])
        old_q, old_avg = qty.get(inst, 0.0), avg_e.get(inst, 0.0)
        cq = 0.0 if (abs(old_q) <= qty_eps or old_q * dq > 0.0) else min(abs(old_q), abs(dq))
        realized = ((1.0 if old_q > 0.0 else -1.0) * cq * (px - old_avg) * mult) if cq > 0.0 else 0.0
        v_key = _venue_of(inst) if (margin_mode == "cross" and use_venues) else "__ALL__"
        if v_key in wallet:
            wallet[v_key] += realized - fv
        nq = old_q + dq
        imr = _req_finite_float(margin_rates[inst], E, f"margin_rates[{inst!r}]", positive=True) if (margin_mode == "isolated" and isinstance(margin_rates, Mapping) and inst in margin_rates) else 0.0
        if abs(nq) <= qty_eps:
            qty.pop(inst, None); avg_e.pop(inst, None); iso_m.pop(inst, None); opened_ns.pop(inst, None)
        elif abs(old_q) <= qty_eps or old_q * nq < 0.0:
            qty[inst], avg_e[inst], opened_ns[inst] = nq, px, int(f["ts_ns"])
            iso_m[inst] = abs(nq) * px * mult * imr if margin_mode == "isolated" else 0.0
        elif abs(nq) > abs(old_q):
            avg_e[inst] = (abs(old_q) * old_avg + abs(dq) * px) / abs(nq)
            qty[inst] = nq
            if margin_mode == "isolated":
                iso_m[inst] = iso_m.get(inst, 0.0) + abs(dq) * px * mult * imr
        else:
            if margin_mode == "isolated":
                iso_m[inst] = iso_m.get(inst, 0.0) * (abs(nq) / abs(old_q))
            qty[inst] = nq

    def _adv_px(inst: str, fresh: set[str], *, allow_hist_range: bool) -> float:
        b = last_mark[inst]
        op = opened_ns.get(inst)
        exposed = op is not None and b.start_ns >= op and b.end_ns > op
        use_range = exposed and (inst in fresh or (allow_hist_range and not strict_clock))
        if use_range:
            return min(b.low, b.close) if qty[inst] > 0.0 else max(b.high, b.close)
        return b.close

    for s in expected_sessions:
        ts_list = sorted({
            *(t for ss, t in fills_by_s_t if ss == s),
            *(t for ss, t in cfs_by_s_t if ss == s),
            *(t for ss, t in marks_by_s_t if ss == s),
            *(t for ss, t in sched_fund_by_s_t if ss == s),
        })
        for ts_ns in ts_list:
            # 1. Causal mark updates becoming visible at (s, ts_ns)
            fresh: set[str] = set()
            for b in sorted(marks_by_s_t.get((s, ts_ns), ()), key=lambda x: (x.end_ns, x.start_ns, _bar_avail_ns(x))):
                prev_b = last_mark.get(b.instrument_id)
                if prev_b is None or (b.end_ns, b.start_ns, _bar_avail_ns(b)) >= (prev_b.end_ns, prev_b.start_ns, _bar_avail_ns(prev_b)):
                    last_mark[b.instrument_id] = b
                    fresh.add(b.instrument_id)

            # 2. Funding and non-liquidation cashflows + trusted funding clock (including 0% rate) at (s, ts_ns)
            cfs_here = cfs_by_s_t.get((s, ts_ns), ())
            funded_cids: set[str] = set()
            funded_venues: set[str] = set()
            liq_cfs_here: list[Mapping[str, Any]] = []
            for c in cfs_here:
                if c["kind"] == "liquidation":
                    liq_cfs_here.append(c)
                    continue
                cid_c = c.get("instrument_id")
                amt = float(c["base_amount"])
                v_c = _cf_venue(c)
                wallet[v_c] += amt
                if c["kind"] == "funding":
                    funded_venues.add(v_c)
                    if cid_c is not None:
                        funded_cids.add(str(cid_c))
                        if margin_mode == "isolated" and str(cid_c) in qty:
                            iso_m[str(cid_c)] = iso_m.get(str(cid_c), 0.0) + amt
            for f_cid in sched_fund_by_s_t.get((s, ts_ns), ()):
                if f_cid in qty and abs(qty[f_cid]) > qty_eps:
                    funded_cids.add(f_cid)
                    funded_venues.add(_venue_of(f_cid) if (margin_mode == "cross" and use_venues) else "__ALL__")

            # Partition fills at (s, ts_ns) into liquidation vs regular
            fills_here = fills_by_s_t.get((s, ts_ns), ())
            liq_fills_here = [f for f in fills_here if str(f["fill_id"]).startswith("liq-")]
            reg_fills_here = [f for f in fills_here if not str(f["fill_id"]).startswith("liq-")]
            # Non-close liquidation fills (legacy 'liq-1') allowed same-ns regular fills before them
            non_close_liq = [f for f in liq_fills_here if not str(f["fill_id"]).startswith("liq-close-")]
            if non_close_liq and not strict_clock:
                for rf in reg_fills_here:
                    _apply_fill(rf)
                reg_fills_here = []

            liq_signed_by_cid: dict[str, float] = {}
            for lf in liq_fills_here:
                lc_id = str(lf["instrument_id"])
                liq_signed_by_cid[lc_id] = liq_signed_by_cid.get(lc_id, 0.0) + float(lf["signed_qty"])
            fully_liq_cids = {
                c for c, lq in liq_signed_by_cid.items()
                if c in qty and qty[c] * lq < 0.0 and (not require_full_liq or abs(qty[c] + lq) <= qty_eps)
            }
            rep_liq_cids = set(liq_signed_by_cid) | {str(c["instrument_id"]) for c in liq_cfs_here if c.get("instrument_id")}
            # 3A. Verify every reported liquidation at (s, ts_ns)
            for inst in sorted(rep_liq_cids):
                verified_events.add((inst, ts_ns, s))
                _req(inst in last_mark and math.isfinite(last_mark[inst].close), E, f"Missing completed causal mark_and_index_bars on {s} for liquidation ({inst})")
                _req(inst in qty and abs(qty[inst]) > qty_eps, E, f"Liquidation ({inst}) on {s} has no open at-risk position")
                if backend_id == BackendId.CRYPTO_PERP_NATIVE and inst in liq_signed_by_cid:
                    _req(inst in fully_liq_cids, E, f"Native liquidation ({inst}) on {s} must close full position {qty[inst]} (got {liq_signed_by_cid[inst]})")
                if margin_mode == "isolated":
                    _req(isinstance(margin_rates, Mapping) and inst in margin_rates, E, f"Isolated liquidation ({inst}) requires margin_rates")
                    imr = _req_finite_float(margin_rates[inst], E, f"margin_rates[{inst!r}]", positive=True)
                    mmr = _req_finite_float(maintenance_margin_rates.get(inst), E, f"maintenance_margin_rates[{inst!r}]", positive=True)
                    mult = _req_finite_float(multipliers.get(inst), E, f"multipliers[{inst!r}]", positive=True)
                    _req(mmr <= imr <= 1.0, E, f"Invalid isolated rates for {inst}: mmr={mmr}, imr={imr}")
                    adv = _adv_px(inst, fresh, allow_hist_range=(inst not in funded_cids))
                    iso_eq = iso_m.get(inst, 0.0) + qty[inst] * (adv - avg_e[inst]) * mult
                    iso_req = abs(qty[inst]) * adv * mult * mmr
                    _req(iso_eq < iso_req + equity_atol, E, f"Isolated liquidation ({inst}) unsupported: iso_eq={iso_eq:.6f} >= maint_req={iso_req:.6f}")
                else:
                    v_k = _venue_of(inst)
                    ov = [c for c in qty if abs(qty[c]) > qty_eps and _venue_of(c) == v_k]
                    _req(bool(ov) and inst in ov, E, f"Liquidation ({inst}) has no open at-risk position")
                    adv_map, mmr_map = {}, {}
                    for k in ov:
                        _req(k in multipliers and math.isfinite(float(multipliers[k])) and float(multipliers[k]) > 0.0, E, f"Missing valid multiplier for {k} at liquidation ({inst})")
                        _req(k in maintenance_margin_rates, E, f"Missing maintenance_margin_rate for {k} at liquidation ({inst})")
                        mmr_k = _req_finite_float(maintenance_margin_rates[k], E, f"maintenance_margin_rates[{k!r}]", positive=True)
                        _req(mmr_k <= 1.0, E, f"maintenance_margin_rates[{k!r}] must be <= 1.0, got {mmr_k!r}")
                        _req(k in last_mark and math.isfinite(last_mark[k].close), E, f"Missing completed causal mark_and_index_bars for held {k} at liquidation ({inst})")
                        mmr_map[k] = mmr_k
                        adv_map[k] = _adv_px(k, fresh, allow_hist_range=(v_k not in funded_venues))
                    adverse_eq = wallet[v_k] + math.fsum(qty[k] * (adv_map[k] - avg_e[k]) * float(multipliers[k]) for k in ov)
                    maint_req = math.fsum(abs(qty[k]) * adv_map[k] * float(multipliers[k]) * mmr_map[k] for k in ov)
                    _req(adverse_eq < maint_req + equity_atol, E, f"Liquidation ({inst}) unsupported by mark_and_index_bars: equity={adverse_eq:.6f} >= maint_req={maint_req:.6f}")

            # 3B. Independent omission detection (CB-5): mandatory MMR breach without liquidation fill MUST fail closed
            if fresh or funded_cids or funded_venues:
                if margin_mode == "isolated":
                    if isinstance(margin_rates, Mapping):
                        for c in list(qty):
                            if c in fully_liq_cids or not (c in fresh or c in funded_cids):
                                continue
                            if c not in maintenance_margin_rates or c not in margin_rates or c not in last_mark or c not in multipliers:
                                continue
                            imr = _req_finite_float(margin_rates[c], E, f"margin_rates[{c!r}]", positive=True)
                            mmr = _req_finite_float(maintenance_margin_rates[c], E, f"maintenance_margin_rates[{c!r}]", positive=True)
                            mult = _req_finite_float(multipliers[c], E, f"multipliers[{c!r}]", positive=True)
                            _req(mmr <= imr <= 1.0, E, f"Invalid isolated rates for {c}: mmr={mmr}, imr={imr}")
                            adv = _adv_px(c, fresh, allow_hist_range=False)
                            iso_eq = iso_m.get(c, 0.0) + qty[c] * (adv - avg_e[c]) * mult
                            iso_req = abs(qty[c]) * adv * mult * mmr
                            if iso_eq < iso_req - max(equity_atol, 1e-9):
                                has_later_same_sess = (not strict_clock) and any(lc == c and lt >= ts_ns for lc, lt in liq_fills_by_s.get(s, ()))
                                _req(has_later_same_sess, E, f"Missing required isolated liquidation for {c} on {s} at {ts_ns}: iso_eq={iso_eq:.6f} < maint_req={iso_req:.6f}")
                else:
                    for v_k in sorted(wallet):
                        ov = [c for c in qty if abs(qty[c]) > qty_eps and _venue_of(c) == v_k]
                        if not ov or not (any(c in fresh for c in ov) or v_k in funded_venues):
                            continue
                        if not all(c in maintenance_margin_rates and c in last_mark and c in multipliers for c in ov):
                            continue
                        mmr_map = {c: _req_finite_float(maintenance_margin_rates[c], E, f"maintenance_margin_rates[{c!r}]", positive=True) for c in ov}
                        adv_map = {c: _adv_px(c, fresh, allow_hist_range=False) for c in ov}
                        adverse_eq = wallet[v_k] + math.fsum(qty[c] * (adv_map[c] - avg_e[c]) * float(multipliers[c]) for c in ov)
                        maint_req = math.fsum(abs(qty[c]) * adv_map[c] * float(multipliers[c]) * mmr_map[c] for c in ov)
                        if adverse_eq < maint_req - max(equity_atol, 1e-9):
                            for c in ov:
                                has_later_same_sess = (not strict_clock) and any(lc == c and lt >= ts_ns for lc, lt in liq_fills_by_s.get(s, ()))
                                _req(c in fully_liq_cids or has_later_same_sess, E, f"Missing required cross liquidation for {c} (venue={v_k}) on {s} at {ts_ns}: equity={adverse_eq:.6f} < maint_req={maint_req:.6f}")

            # 4. Apply liquidation fills & fees, then regular fills at (s, ts_ns)
            for lf in liq_fills_here:
                _apply_fill(lf)
            for lc in liq_cfs_here:
                v_c = _cf_venue(lc)
                wallet[v_c] += float(lc["base_amount"])
            for rf in reg_fills_here:
                _apply_fill(rf)
        if not use_venues and costs_other and (oc := float(costs_other.get(s, 0.0))) != 0.0:
            wallet["__ALL__"] -= oc

    for inst, ts_ns, s_date, label in liq_events:
        _req((inst, ts_ns, s_date) in verified_events, E, f"Unverified liquidation {label} ({inst}) on {s_date}")


def _check_equity_mtm(
    record: ExecutionRecord, matched_fills: list[dict[str, Any]], pos_by_sess: Mapping[str, Mapping[str, float]],
    by_sess_bar: Mapping[tuple[str, str], _BarRow], sess_segs: Mapping[str, list[tuple[int, int]]], *,
    expected_sessions: list[str], multipliers: Mapping[str, float], initial_capital: float | None,
    equity_atol: float, equity_rtol: float, qty_eps: float,
    cashflows_by_sess: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    price_source_label: str = "close",
    mark_by_inst: Mapping[str, list[_BarRow]] | None = None,
    used_bars_out: dict[tuple[str, str], _BarRow] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Verify row accounting, independently recompute session MTM, fees, and cashflows.

    Balance reconciliation uses ``max(equity_atol, 4 * max(ulp(open_eq), ulp(close_eq)))``
    without scaling a coarse ``rel_tol`` by total equity. Daily PnL delta and commission
    comparisons scale ``rel_tol`` only by the delta/fee magnitudes themselves.
    ``costs.slippage`` is an attribution memo column and is never deducted; ``costs.other``
    and ``cashflows`` are strictly mutually exclusive on any session.
    """
    E = ImportCheckId.EQUITY_MISMATCH
    _req(initial_capital is not None and not isinstance(initial_capital, bool) and math.isfinite(float(initial_capital)) and float(initial_capital) > 0.0, E, "initial_capital must be a trusted positive finite number")
    eq_df, eod_eq, eod_ts_ns, sess_pnl = record.equity.to_pandas(), {}, {}, {}
    ts_ns_col = record.equity["timestamp_utc"].cast(pa.int64()).to_numpy(zero_copy_only=False) if len(eq_df) else []
    prev_equity = float(initial_capital)
    for idx, row in enumerate(eq_df.itertuples(index=False)):
        s, ts_ns = str(row.session_date), int(ts_ns_col[idx])
        _req((segs := sess_segs.get(s)) is None or segs[0][0] <= ts_ns <= segs[-1][1], E, f"equity timestamp {row.timestamp_utc} outside session {s}")
        equity, pnl = float(row.equity), float(row.pnl)
        delta = equity - prev_equity
        bal_tol = _balance_tol(prev_equity, equity, equity_atol=equity_atol)
        _req(
            math.isclose(delta, pnl, abs_tol=bal_tol, rel_tol=equity_rtol), E,
            f"equity delta mismatch on {s} at {row.timestamp_utc}: delta={delta:.6f} vs pnl={pnl:.6f}",
        )
        eod_eq[s], eod_ts_ns[s], sess_pnl[s] = equity, ts_ns, sess_pnl.get(s, 0.0) + pnl
        prev_equity = equity
    costs = {str(row.session_date): row for row in record.costs.to_pandas().itertuples(index=False)}
    costs_other = {session: float(row.other) for session, row in costs.items()}
    fills_by_sess: dict[str, list[dict[str, Any]]] = {}
    for f in matched_fills:
        fills_by_sess.setdefault(f["session_date"], []).append(f)

    sessions = list(expected_sessions)
    for s in sessions:
        _req(s in eod_eq, E, f"Missing equity row for required session {s}")

    init_cap_f = float(initial_capital)
    prev_pos, prev_close, recomputed_eq = {}, {}, init_cap_f
    recomputed_eod: dict[str, float] = {}
    daily_net_pnl: dict[str, float] = {}
    cum_pnls: list[float] = []
    for s in sessions:
        s_fills, gross_pnl = fills_by_sess.get(s, []), 0.0
        end_pos = pos_by_sess.get(s, {})
        fallback_px = {f["instrument_id"]: f["price"] for f in s_fills if f.get("roll_close_fallback")}

        def _mark_or_fallback(inst: str, kind: str) -> float:
            if price_source_label != "close" and mark_by_inst is not None and s in eod_ts_ns:
                bar = _latest_causal_bar(mark_by_inst.get(inst, ()), eod_ts_ns[s], session_date=s)
            else:
                bar = by_sess_bar.get((inst, s))
            if bar is not None and math.isfinite(bar.close):
                if price_source_label != "close" and s in eod_ts_ns:
                    _req(_bar_avail_ns(bar) <= eod_ts_ns[s], E, f"Unfinished {price_source_label} bar on {s} for {kind} {inst}: avail_ns {_bar_avail_ns(bar)} > valuation {eod_ts_ns[s]}")
                if used_bars_out is not None:
                    used_bars_out[(inst, s)] = bar
                return bar.close
            if price_source_label == "close" and inst in fallback_px and abs(end_pos.get(inst, 0.0)) <= qty_eps:
                pivot = prev_close.get(inst, fallback_px[inst])
                if math.isfinite(pivot):
                    return pivot
            _req(False, E, f"Missing {price_source_label} on {s} for {kind} {inst}")
            return 0.0

        gross_terms: list[float] = []
        for inst, q_prev in prev_pos.items():
            mult = multipliers.get(inst)
            _req(mult is not None and mult > 0.0, E, f"Missing close or multiplier on {s} for held {inst}")
            gross_terms.append(q_prev * (_mark_or_fallback(inst, "held") - prev_close[inst]) * mult)
        for f in s_fills:
            mark = _mark_or_fallback(f["instrument_id"], "filled")
            gross_terms.append(f["signed_qty"] * (mark - f["price"]) * f["multiplier"])
        gross_pnl = math.fsum(gross_terms)
        fill_fees = math.fsum(f["fee"] for f in s_fills)
        commission = float(costs[s].commission) if s in costs else 0.0
        _req(
            math.isclose(commission, fill_fees, abs_tol=equity_atol, rel_tol=equity_rtol), E,
            f"costs.commission mismatch on {s}: commission={commission:.6f} vs fill fees={fill_fees:.6f}",
        )
        s_cfs = (cashflows_by_sess or {}).get(s, ())
        other_cost = costs_other.get(s, 0.0)
        _req(
            not (abs(other_cost) > 0.0 and bool(s_cfs)), E,
            f"costs.other ({other_cost}) and cashflows are mutually exclusive on session {s}",
        )
        cf_base_sum = math.fsum(c["base_amount"] for c in s_cfs)
        net_pnl = math.fsum((gross_pnl, -fill_fees, -other_cost, cf_base_sum))
        opening_eq = recomputed_eq
        cum_pnls.append(net_pnl)
        recomputed_eq = init_cap_f + math.fsum(cum_pnls)
        bal_tol = _balance_tol(opening_eq, recomputed_eq, equity_atol=equity_atol)
        recomputed_eod[s], daily_net_pnl[s] = recomputed_eq, net_pnl
        actual_eq = eod_eq[s]
        _req(
            math.isfinite(recomputed_eq) and abs(actual_eq - recomputed_eq) <= bal_tol
            and math.isclose(sess_pnl[s], net_pnl, abs_tol=bal_tol, rel_tol=equity_rtol),
            E, f"I3 MTM mismatch on {s}: eq={actual_eq:.6f} vs {recomputed_eq:.6f}, pnl={sess_pnl[s]:.6f} vs {net_pnl:.6f}",
        )
        next_pos: dict[str, float] = {}
        for inst, q_now in pos_by_sess.get(s, {}).items():
            if abs(q_now) > qty_eps:
                next_pos[inst], prev_close[inst] = q_now, _mark_or_fallback(inst, "EOD")
        prev_pos = next_pos
    return recomputed_eod, costs_other, daily_net_pnl


def _reconcile_i5(
    sig_df: pd.DataFrame,
    pos_by_sess: Mapping[str, Mapping[str, float]],
    recomputed_eod_eq: Mapping[str, float],
    by_sess_bar: Mapping[tuple[str, str], _BarRow],
    *,
    exact_bars: Mapping[tuple[str, int], _BarRow],
    bars_by_inst: Mapping[str, list[_BarRow]],
    matched_fills: list[dict[str, Any]],
    sess_segs: Mapping[str, list[tuple[int, int]]],
    costs_other: Mapping[str, float],
    expected_sessions: list[str],
    initial_capital: float,
    multipliers: Mapping[str, float],
    weight_tolerance: float,
    qty_eps: float,
    target_weight_basis: str = "notional",
    leverage: float = 1.0,
    margin_rates: Mapping[str, float] | None = None,
    cashflows_by_sess: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    venue_by_instrument: Mapping[str, str] | None = None,
    venue_capitals: Mapping[str, float] | None = None,
    fill_model: str = "bar",
    l2_stream: L2OrderbookStream | None = None,
    l2_reference_price: str = "bbo_directional",
    mark_by_inst: Mapping[str, list[_BarRow]] | None = None,
    reconcile_target_weights: bool = True,
    backend_id: BackendId | None = None,
) -> tuple[pd.DataFrame, ExecutionLossSummary]:
    if not reconcile_target_weights:
        cols = ["timestamp_utc", "session_date", "instrument_id", "target_weight", "actual_qty", "multiplier", "price", "equity", "notional_weight", "actual_weight", "weight_deviation", "abs_deviation", "exceeds_tolerance"]
        return pd.DataFrame(columns=cols), ExecutionLossSummary(0, 0, None, None, 0, float(weight_tolerance), 0.0, 0, "not_applicable")
    if target_weight_basis not in ("notional", "margin"):
        raise ValueError(f"Unsupported target_weight_basis {target_weight_basis!r}; expected 'notional' or 'margin'")
    if isinstance(leverage, bool) or not math.isfinite(float(leverage)) or float(leverage) <= 0.0:
        raise ValueError(f"leverage must be a positive finite number, got {leverage!r}")
    if l2_reference_price not in _VALID_L2_REF_PRICES:
        raise ValueError(f"Unsupported l2_reference_price {l2_reference_price!r}; expected 'bbo_directional' or 'mid'")
    use_l2 = fill_model == "l2_orderbook"
    if use_l2 and l2_stream is None:
        raise ValueError("fill_model='l2_orderbook' requires l2_stream for I5 reconciliation")
    lev, use_close = float(leverage), (fill_model == "bar_close")
    sig_by_bar: dict[tuple[pd.Timestamp, str], dict[str, float]] = {}
    ts_col = pd.to_datetime(sig_df["timestamp_utc"], utc=True)
    for idx, row in enumerate(sig_df.itertuples(index=False)):
        key = (pd.Timestamp(ts_col.iloc[idx]), str(row.session_id).strip())
        sig_by_bar.setdefault(key, {})[str(row.instrument_id).strip()] = float(row.target_weight)
    fills_by_sess: dict[str, list[dict[str, Any]]] = {}
    for fill in matched_fills:
        fills_by_sess.setdefault(fill["session_date"], []).append(fill)
    ordered_fills = sorted(
        matched_fills,
        key=lambda f: (int(f["ts_ns"]), 0 if str(f.get("fill_id", "")).startswith(("liq-close-", "liq-open-")) else 1, _fill_id_sort_key(str(f.get("fill_id", "")))),
    ) if use_l2 else []
    f_ptr = 0
    ordered_cfs_by_sess: dict[str, list[Mapping[str, Any]]] = {
        sess_k: sorted(rows_v, key=lambda c: (int(c["ts_ns"]), str(c.get("cashflow_id", ""))))
        for sess_k, rows_v in (cashflows_by_sess or {}).items()
    }
    prev_sess_map = {s: (expected_sessions[i - 1] if i > 0 else None) for i, s in enumerate(expected_sessions)}
    use_venue = bool(venue_by_instrument and venue_capitals)
    venue_eod = (
        _venue_eod_equities(
            fills_by_sess, ordered_cfs_by_sess, pos_by_sess, by_sess_bar,
            expected_sessions=expected_sessions, multipliers=multipliers,
            venue_by_instrument=venue_by_instrument or {}, venue_capitals=venue_capitals or {}, qty_eps=qty_eps,
        )
        if use_venue else None
    )
    bars_by_end = {(inst, b.end_ns): b for inst, blist in bars_by_inst.items() for b in blist} if use_close else {}
    rows, bar_exceed = [], {}
    for ts, s in sorted(sig_by_bar):
        sig_ns, targets = int(ts.value), sig_by_bar[(ts, s)]
        if use_close:
            ends = [b.end_ns for inst in targets if (b := exact_bars.get((inst, sig_ns))) is not None and b.session_date == s]
            ts_ns, eval_s = (max(ends) if ends else sig_ns), s
        else:
            ts_ns, eval_s = sig_ns, s
        if use_l2:
            assert l2_stream is not None
            while f_ptr < len(ordered_fills):
                f_it = ordered_fills[f_ptr]
                f_ts, f_is_liq = int(f_it["ts_ns"]), str(f_it.get("fill_id", "")).startswith(("liq-close-", "liq-open-"))
                if f_ts > ts_ns or (f_ts == ts_ns and not f_is_liq):
                    break
                f_segs = sess_segs.get(f_it["session_date"])
                is_cp_native_i5 = backend_id == BackendId.CRYPTO_PERP_NATIVE
                l2_stream.advance_to((f_ts - 1) if (is_cp_native_i5 and f_is_liq and f_segs and f_ts == f_segs[-1][1]) else f_ts)
                if f_it.get("l2_consumed", True) and l2_stream.has_snapshot(f_it["instrument_id"]):
                    f_side = "BUY" if float(f_it["signed_qty"]) > 0.0 else "SELL"
                    l2_stream.sweep(f_it["instrument_id"], f_side, abs(float(f_it["signed_qty"])), commit=True, allow_partial=False, qty_eps=qty_eps)
                f_ptr += 1
            l2_stream.advance_to(ts_ns)
        prev_s = prev_sess_map.get(eval_s)
        prev_held = {k: float(v) for k, v in pos_by_sess.get(prev_s, {}).items() if abs(v) > qty_eps} if prev_s else {}
        fills_le_t = [f for f in fills_by_sess.get(eval_s, ()) if f["ts_ns"] <= ts_ns]
        fills_pre_t = [f for f in fills_le_t if f["ts_ns"] < ts_ns or str(f.get("fill_id", "")).startswith(("liq-close-", "liq-open-"))] if use_l2 else []
        pre_held = dict(prev_held) if use_l2 else {}
        if use_l2:
            for fill in fills_pre_t:
                pre_held[fill["instrument_id"]] = pre_held.get(fill["instrument_id"], 0.0) + fill["signed_qty"]
        held = dict(prev_held)
        for fill in fills_le_t:
            held[fill["instrument_id"]] = held.get(fill["instrument_id"], 0.0) + fill["signed_qty"]
        segs = sess_segs.get(eval_s)
        other = costs_other.get(eval_s, 0.0) if segs and ts_ns >= segs[-1][1] else 0.0

        def _l2_val_px(k: str) -> float:
            if mark_by_inst is not None and (mb := _latest_causal_bar(mark_by_inst.get(k, ()), ts_ns)) is not None:
                return mb.close
            assert l2_stream is not None
            b, a = l2_stream.top_of_book(k, qty_eps=qty_eps)
            return 0.5 * (b + a) if (b is not None and a is not None) else float("nan")

        def _scope_eq(
            v_name: str | None,
            *,
            fills_subset: Sequence[dict[str, Any]] = fills_le_t,
            held_map: Mapping[str, float] = held,
        ) -> float:
            in_v = (lambda k: venue_by_instrument.get(k) == v_name) if (v_name is not None and venue_by_instrument) else (lambda _k: True)
            b_eq = (float(venue_eod[(v_name, prev_s)]) if (prev_s and venue_eod is not None) else float((venue_capitals or {}).get(v_name, float("nan")))) if v_name is not None else (float(recomputed_eod_eq.get(prev_s, float("nan"))) if prev_s else float(initial_capital))
            if not math.isfinite(b_eq): return float("nan")
            legs: list[tuple[str, float, float, float]] = []
            for k, q_prev in prev_held.items():
                if not in_v(k): continue
                pbar, mult = by_sess_bar.get((k, prev_s)), multipliers.get(k)
                if pbar is None or not math.isfinite(pbar.close) or mult is None or mult <= 0.0: return float("nan")
                legs.append((k, q_prev, pbar.close, mult))
            vf = [f for f in fills_subset if in_v(f["instrument_id"])]
            legs.extend((f["instrument_id"], f["signed_qty"], f["price"], f["multiplier"]) for f in vf)
            gross_pnl = 0.0
            for k, qty_leg, ref_px, mult_leg in legs:
                if use_l2:
                    val_px = _l2_val_px(k)
                else:
                    cb, ob = (bars_by_end.get((k, ts_ns)) if use_close else None), exact_bars.get((k, ts_ns))
                    val_px = cb.close if (cb is not None and math.isfinite(cb.close)) else (ob.open if (ob is not None and ob.session_date == eval_s and math.isfinite(ob.open)) else float("nan"))
                if math.isfinite(val_px): gross_pnl += qty_leg * (val_px - ref_px) * mult_leg
                elif abs(held_map.get(k, 0.0)) > qty_eps: return float("nan")
                else: gross_pnl -= qty_leg * ref_px * mult_leg
            cf_le_t = sum(
                float(c["base_amount"]) if "base_amount" in c else float(c["amount"]) * float(c.get("fx_rate_to_base", 1.0))
                for c in ordered_cfs_by_sess.get(eval_s, ())
                if int(c["ts_ns"]) <= ts_ns and (
                    v_name is None
                    or (in_v(str(c["instrument_id"])) if c.get("instrument_id") is not None else c.get("venue") == v_name)
                )
            )
            return b_eq + gross_pnl - (sum(f["fee"] for f in vf) + (0.0 if v_name is not None else other)) + cf_le_t

        port_eq, eq_cache, bar_key = (float("nan") if use_venue else _scope_eq(None)), {}, (ts, s)
        pre_port_eq, pre_eq_cache = (float("nan") if (use_venue or not use_l2) else _scope_eq(None, fills_subset=fills_pre_t, held_map=pre_held)), {}
        bar_exceed[bar_key] = False
        for inst in sorted(set(targets) | {i for i, q in held.items() if abs(q) > qty_eps}):
            tw, qty, mult = targets.get(inst, 0.0), float(held.get(inst, 0.0)), float(multipliers.get(inst, 1.0))
            if use_venue and venue_by_instrument is not None and inst in venue_by_instrument:
                vn = venue_by_instrument[inst]
                eq = eq_cache[vn] if vn in eq_cache else eq_cache.setdefault(vn, _scope_eq(vn))
                pre_eq = (pre_eq_cache[vn] if vn in pre_eq_cache else pre_eq_cache.setdefault(vn, _scope_eq(vn, fills_subset=fills_pre_t, held_map=pre_held))) if use_l2 else float("nan")
            else:
                eq, pre_eq = port_eq, pre_port_eq
            eq_valid = math.isfinite(eq) and eq > 0.0
            mr: float | None = None
            if (abs(qty) > qty_eps or (use_l2 and abs(tw) > qty_eps)) and target_weight_basis == "margin":
                raw_mr = margin_rates.get(inst) if margin_rates is not None else None
                if raw_mr is None or isinstance(raw_mr, bool) or not math.isfinite(float(raw_mr)) or not (0.0 < float(raw_mr) <= 1.0):
                    raise ValueError(f"Missing or invalid margin_rate for {inst!r} under target_weight_basis='margin'")
                mr = float(raw_mr)
            if use_l2:
                assert l2_stream is not None
                bid, ask = l2_stream.top_of_book(inst, qty_eps=qty_eps)
                if not l2_stream.has_snapshot(inst) or (bid is None and ask is None):
                    px = float("nan")
                elif l2_reference_price == "mid":
                    px = 0.5 * (bid + ask) if (bid is not None and ask is not None) else float("nan")
                else:
                    pre_q = float(pre_held.get(inst, 0.0))
                    denom_mr = mr if (target_weight_basis == "margin" and mr is not None) else 1.0
                    anchor_px: float | None = None
                    if bid is not None and ask is not None:
                        anchor_px = 0.5 * (bid + ask)
                    elif mark_by_inst is not None and (mb := _latest_causal_bar(mark_by_inst.get(inst, ()), ts_ns)) is not None:
                        anchor_px = mb.close
                    prelim_delta: float | None = None
                    if not math.isfinite(pre_eq):
                        prelim_delta = None
                    elif pre_eq <= 0.0:
                        prelim_delta = -pre_q
                    elif anchor_px is not None:
                        raw_t_pre = (tw * pre_eq * lev) / (anchor_px * mult * denom_mr)
                        prelim_delta = raw_t_pre - pre_q
                    elif abs(pre_q) <= qty_eps:
                        prelim_delta = 0.0 if abs(tw) <= qty_eps else (1.0 if tw > 0.0 else -1.0)
                    if prelim_delta is None:
                        px = float("nan")
                    elif prelim_delta > qty_eps:
                        px = ask if ask is not None else float("nan")
                    elif prelim_delta < -qty_eps:
                        px = bid if bid is not None else float("nan")
                    elif bid is not None and ask is not None:
                        px = 0.5 * (bid + ask)
                    else:
                        px = float(bid if bid is not None else ask) if (abs(qty) <= qty_eps and abs(tw) <= qty_eps) else float("nan")
            else:
                bar = exact_bars.get((inst, sig_ns))
                if bar is not None and bar.session_date != s: bar = None
                px = (bar.close if use_close else bar.open) if bar is not None else float("nan")
            if eq_valid and math.isfinite(px):
                row_px, row_eq = px, eq
                nw = 0.0 if abs(qty) <= qty_eps else (qty * mult * px) / eq
                if abs(qty) <= qty_eps:
                    aw = 0.0
                elif mr is not None:
                    aw = nw * mr / lev
                else:
                    aw = nw / lev
                dev, adev = aw - tw, abs(aw - tw)
                exc = bool(adev > weight_tolerance)
            else:
                row_px = row_eq = nw = aw = dev = adev = float("nan")
                exc = False
            bar_exceed[bar_key] = bar_exceed[bar_key] or exc
            rows.append({
                "timestamp_utc": ts, "session_date": s, "instrument_id": inst, "target_weight": tw,
                "actual_qty": qty, "multiplier": mult, "price": row_px, "equity": row_eq,
                "notional_weight": nw, "actual_weight": aw, "weight_deviation": dev,
                "abs_deviation": adev, "exceeds_tolerance": exc,
            })
    if use_l2:
        incomplete_bars = {(r["timestamp_utc"], r["session_date"]) for r in rows if not math.isfinite(r["abs_deviation"])}
        missing_ref_rows = sum(1 for r in rows if not math.isfinite(r["abs_deviation"]))
        compared_rows = [
            r for r in rows
            if math.isfinite(r["abs_deviation"]) and (r["timestamp_utc"], r["session_date"]) not in incomplete_bars
        ]
    else:
        missing_ref_rows = 0
        compared_rows = [r for r in rows if math.isfinite(r["abs_deviation"])]
    finite_devs = [r["abs_deviation"] for r in compared_rows]
    compared_count = len({(r["timestamp_utc"], r["session_date"]) for r in compared_rows})
    return pd.DataFrame(rows), ExecutionLossSummary(
        len(bar_exceed),
        compared_count,
        float(sum(finite_devs) / len(finite_devs)) if finite_devs else None,
        float(max(finite_devs)) if finite_devs else None,
        sum(bar_exceed.values()),
        float(weight_tolerance),
        compared_count / len(bar_exceed) if bar_exceed else 0.0,
        missing_reference_rows=missing_ref_rows,
    )


def _atomic_write(target: Path, writer: Any) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked report path: {target}")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.stem}_", dir=str(target.parent)); os.close(fd)
    try:
        writer(Path(tmp)); os.replace(tmp, target)
    except (OSError, pa.ArrowException, ValueError, TypeError):
        Path(tmp).unlink(missing_ok=True); raise


def _write_loss_report(out_dir: Path, record: ExecutionRecord, dev_df: pd.DataFrame, summary: ExecutionLossSummary) -> tuple[Path, Path]:
    if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
        raise ValueError(f"execution_dir must be a non-symlink directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_path, rep_path = out_dir / LOSS_DEVIATIONS_FILENAME, out_dir / LOSS_REPORT_FILENAME
    _atomic_write(dev_path, lambda p: pq.write_table(pa.Table.from_pandas(dev_df, preserve_index=False), p))
    m = record.metadata
    payload = {"schema_version": LOSS_REPORT_SCHEMA_VERSION, "bundle_hash": m.bundle_hash, "signal_file_sha256": m.signal_file_sha256, "snapshot_manifest_sha256": m.snapshot_manifest_sha256, "backend_id": m.backend_id.value, "backend_version": m.backend_version, "summary": asdict(summary), "deviations_file": LOSS_DEVIATIONS_FILENAME, "deviations_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest()}
    _atomic_write(rep_path, lambda p: p.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"))
    return rep_path, dev_path


def import_execution_record(
    record_dir: str | Path, *, signal_pack: str | Path, snapshot_manifest: str | Path | BacktestSnapshotResult,
    market_db: str | Path | None = None, data_bindings: dict[str, Any] | None = None, slot: Any = None,
    execution_dir: str | Path | None = None, contract_expiries: Mapping[str, str | date] | None = None,
    multipliers: Mapping[str, float] | None = None, initial_capital: float | None = None,
    equity_atol: float = 1e-9, equity_rtol: float = 1e-9, weight_tolerance: float = 0.01,
    price_eps: float = 1e-9, qty_eps: float = 1e-9,
    allow_roll_close_fallback: bool = False,
    allow_close_liquidation: bool = False,
    require_exact_open: bool = True,
    target_weight_basis: str = "notional",
    leverage: float = 1.0,
    margin_rates: Mapping[str, float] | None = None,
    product_roots: Mapping[str, str] | None = None,
    fill_model: str = "bar",
    valuation_price_source: str = "bar_close",
    maintenance_margin_rates: Mapping[str, float] | None = None,
    margin_mode: str = "cross",
    venue_by_instrument: Mapping[str, str] | None = None,
    venue_capitals: Mapping[str, float] | None = None,
    liquidation_fee_rate: float | None = None,
    slippage_rate: float | None = None,
    slippage_overrides: Mapping[Any, Any] | None = None,
    l2_reference_price: str = "bbo_directional",
    carry_model_kind: str | None = None,
    funding_settlement_hours: Sequence[int] | None = None,
    reconcile_target_weights: bool = True,
) -> ExecutionRecordImportResult:
    """Validate an execution_record.v2 fail-closed and write an I5 target-weight loss report."""
    checks: list[ImportCheckItem] = []
    try:
        _req(fill_model in _VALID_FILL_MODELS, ImportCheckId.FILL_OUTSIDE_BAR_RANGE, f"Unsupported fill_model {fill_model!r}")
        _req(l2_reference_price in _VALID_L2_REF_PRICES, ImportCheckId.FILL_OUTSIDE_BAR_RANGE, f"Unsupported l2_reference_price {l2_reference_price!r}")
        _req(valuation_price_source in _VALID_VALUATION_SOURCES, ImportCheckId.EQUITY_MISMATCH, f"Unsupported valuation_price_source {valuation_price_source!r}")
        rec_path = _safe_path(record_dir, "record_dir", ImportCheckId.RECORD_SCHEMA)
        _req(not rec_path.is_symlink() and rec_path.is_dir(), ImportCheckId.RECORD_SCHEMA, f"record_dir must be an existing directory: {rec_path}")
        try:
            record = read_execution_record(rec_path)
        except RetiredExecutionRecordError:
            raise
        except (ExecutionRecordError, OSError) as exc:
            raise _CheckFailed(ImportCheckId.RECORD_SCHEMA, str(exc)) from exc
        checks.append(ImportCheckItem(ImportCheckId.RECORD_SCHEMA.value, True, "execution_record.v2 schema and digests valid"))

        sig_manifest, sig_df, verified_snap, snap_dir, db_expiries, db_mults, contract_strats, db_roots, base_currency = _verify_provenance(
            record, signal_pack=signal_pack, snapshot_manifest=snapshot_manifest, market_db=market_db, data_bindings=data_bindings, slot=slot,
        )
        try:
            tables_by_role = resolve_backtest_snapshot_tables(verified_snap.tables)
        except SnapshotExportError as exc:
            raise _CheckFailed(ImportCheckId.PROVENANCE_MISMATCH, str(exc)) from exc
        cal, snap_view, expected_sessions = _resolve_snapshot_view_and_sessions(verified_snap, slot)
        sig_sessions = {
            str(s).strip()
            for s in sig_df["session_id"].tolist()
            if s is not None and not pd.isna(s) and str(s).strip()
        }
        extra_sig_sessions = sorted(sig_sessions - set(expected_sessions))
        _req(
            not extra_sig_sessions,
            ImportCheckId.PROVENANCE_MISMATCH,
            f"Signal pack session_id outside snapshot window: {extra_sig_sessions}",
        )
        checks.append(ImportCheckItem(ImportCheckId.PROVENANCE_MISMATCH.value, True, "bundle, signal, snapshot, and market_db identities verified"))

        exact_bars, bars_by_inst, bars_by_sess, sess_segs = _build_bar_index(
            tables_by_role,
            snap_dir,
            frequency=sig_manifest.frequency,
            cal=cal,
            view=snap_view,
            sessions=expected_sessions,
            contract_strats=contract_strats,
        )
        l2_path: Path | None = None
        l2_stream: L2OrderbookStream | None = None
        if fill_model == "l2_orderbook":
            _req(SNAPSHOT_ROLE_ORDERBOOK_L2 in tables_by_role, ImportCheckId.FILL_OUTSIDE_BAR_RANGE, "fill_model='l2_orderbook' requires role='orderbook_l2'")
            l2_path = snap_dir / tables_by_role[SNAPSHOT_ROLE_ORDERBOOK_L2][0][1]["relpath"]
            l2_stream = L2OrderbookStream(l2_path)
        mark_by_sess, mark_by_inst = ({}, {})
        if valuation_price_source == "mark_price":
            _req(SNAPSHOT_ROLE_MARK_AND_INDEX_BARS in tables_by_role, ImportCheckId.EQUITY_MISMATCH, "valuation_price_source='mark_price' requires role='mark_and_index_bars'; refusing fallback to trade close")
            mark_by_sess, mark_by_inst = _build_mark_bar_index(tables_by_role, snap_dir, cal=cal, view=snap_view)
        merged_expiries = dict(db_expiries)
        for src_label, src_map in (("pit_metadata.contract_expiries", verified_snap.pit_metadata.get("contract_expiries")), ("contract_expiries", contract_expiries)):
            if isinstance(src_map, Mapping):
                for k, v in src_map.items():
                    if (nd := _norm_date(v, f"{src_label}.{k}")):
                        cid = str(k).strip()
                        _req(cid not in db_expiries or db_expiries[cid] == nd, ImportCheckId.POSITION_CONTINUITY, f"Explicit expiry for {cid} conflicts with canonical {db_expiries.get(cid)}")
                        merged_expiries[cid] = nd
        liq_cf_sessions: dict[tuple[str, int], str] = {}
        if record.cashflows.num_rows > 0:
            cf_pdf = record.cashflows.to_pandas()
            cf_ts_arr = record.cashflows["timestamp_utc"].cast(pa.int64()).to_numpy(zero_copy_only=False)
            for c_i, c_row in enumerate(cf_pdf.itertuples(index=False)):
                if str(c_row.kind) == "liquidation" and c_row.instrument_id is not None and pd.notna(c_row.instrument_id):
                    liq_cf_sessions[(str(c_row.instrument_id).strip(), int(cf_ts_arr[c_i]))] = str(c_row.session_date).strip()
        raw_dp_by_sess: dict[str, dict[str, float]] = {}
        for dp_row in record.daily_positions.to_pandas().itertuples(index=False):
            raw_dp_by_sess.setdefault(str(dp_row.session_date), {})[str(dp_row.instrument_id)] = float(dp_row.qty)

        signal_targets_by_ts = _build_signal_targets_by_ts(sig_df)
        merged_roots = {**db_roots, **(product_roots or {})}
        matched_fills, fill_mults = _check_fills_in_bars(
            record, exact_bars, bars_by_inst, sess_segs,
            price_eps=price_eps, allow_roll_close_fallback=allow_roll_close_fallback, qty_eps=qty_eps,
            allow_close_liquidation=allow_close_liquidation,
            require_exact_open=require_exact_open,
            signal_targets_by_ts=signal_targets_by_ts,
            product_roots=merged_roots or None,
            fill_model=fill_model, l2_stream=l2_stream,
            mark_by_inst=mark_by_inst if valuation_price_source == "mark_price" else None,
            slippage_rate=slippage_rate,
            slippage_overrides=slippage_overrides,
            expiries=merged_expiries,
            expiry_tz=cal.timezone,
            liq_cf_sessions=liq_cf_sessions or None,
            daily_pos_by_sess=raw_dp_by_sess,
        )
        checks.append(ImportCheckItem(ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value, True, f"All {len(matched_fills)} fill(s) within bar [low, high] and trading session"))

        pos_by_sess = _check_position_continuity(record, matched_fills, expected_sessions=expected_sessions, expiries=merged_expiries, qty_eps=qty_eps)
        checks.append(ImportCheckItem(ImportCheckId.POSITION_CONTINUITY.value, True, "I6 position continuity and expiry bounds verified"))

        merged_mults = dict(db_mults)
        for k, v in (multipliers or {}).items():
            cid, fv = str(k).strip(), float(v)
            _req(cid not in db_mults or abs(db_mults[cid] - fv) <= 1e-9, ImportCheckId.EQUITY_MISMATCH, f"Explicit multiplier for {cid} ({fv}) conflicts with canonical {db_mults.get(cid)}")
            merged_mults[cid] = fv
        for cid, fm in fill_mults.items():
            _req(cid not in merged_mults or abs(merged_mults[cid] - fm) <= 1e-9, ImportCheckId.EQUITY_MISMATCH, f"Fill multiplier for {cid} ({fm}) conflicts with canonical {merged_mults.get(cid)}")
            merged_mults[cid] = fm

        cashflows_by_sess = _check_cashflows(
            record,
            cal=cal,
            view=snap_view,
            expected_sessions=expected_sessions,
            sess_segs=sess_segs,
            base_currency=base_currency,
        )
        funding_schedule = _check_funding_cashflows(
            tables_by_role, snap_dir, matched_fills, cashflows_by_sess,
            mark_by_inst if valuation_price_source == "mark_price" else bars_by_inst, sess_segs,
            multipliers=merged_mults, equity_atol=equity_atol, equity_rtol=equity_rtol, qty_eps=qty_eps,
            valuation_price_source=valuation_price_source, carry_model_kind=carry_model_kind,
            funding_settlement_hours=funding_settlement_hours,
        )
        mtm_bars_by_sess = mark_by_sess if valuation_price_source == "mark_price" else bars_by_sess
        mtm_label = "mark price (mark_and_index_bars)" if valuation_price_source == "mark_price" else "close"
        used_mtm_bars: dict[tuple[str, str], _BarRow] = {}
        recomputed_eod_eq, costs_other, daily_net_pnl = _check_equity_mtm(
            record, matched_fills, pos_by_sess, mtm_bars_by_sess, sess_segs, expected_sessions=expected_sessions,
            multipliers=merged_mults, initial_capital=initial_capital, equity_atol=equity_atol, equity_rtol=equity_rtol, qty_eps=qty_eps,
            cashflows_by_sess=cashflows_by_sess,
            price_source_label=mtm_label,
            mark_by_inst=mark_by_inst if valuation_price_source == "mark_price" else None,
            used_bars_out=used_mtm_bars if valuation_price_source == "mark_price" else None,
        )
        effective_mtm_bars = used_mtm_bars if valuation_price_source == "mark_price" else mtm_bars_by_sess
        if valuation_price_source == "mark_price":
            _check_mark_liquidations(
                matched_fills, cashflows_by_sess, pos_by_sess, recomputed_eod_eq, effective_mtm_bars, mark_by_inst,
                expected_sessions=expected_sessions, initial_capital=float(initial_capital),
                multipliers=merged_mults, maintenance_margin_rates=maintenance_margin_rates,
                equity_atol=equity_atol, qty_eps=qty_eps,
                margin_mode=margin_mode, margin_rates=margin_rates,
                venue_by_instrument=venue_by_instrument, venue_capitals=venue_capitals,
                liquidation_fee_rate=liquidation_fee_rate,
                sess_segs=sess_segs, costs_other=costs_other,
                funding_schedule=funding_schedule, backend_id=record.metadata.backend_id,
            )
        elif liquidation_fee_rate is not None:
            _check_liquidation_fee_cashflows(
                matched_fills, cashflows_by_sess, liquidation_fee_rate=liquidation_fee_rate, equity_atol=equity_atol,
            )
        checks.append(ImportCheckItem(
            ImportCheckId.EQUITY_MISMATCH.value, True, "Equity deltas, daily MTM PnL, fill fees, and cashflows reconcile",
        ))
        try:
            dev_df, summary = _reconcile_i5(
                sig_df,
                pos_by_sess,
                recomputed_eod_eq,
                effective_mtm_bars,
                exact_bars=exact_bars,
                bars_by_inst=bars_by_inst,
                matched_fills=matched_fills,
                sess_segs=sess_segs,
                costs_other=costs_other,
                expected_sessions=expected_sessions,
                initial_capital=float(initial_capital),
                multipliers=merged_mults,
                weight_tolerance=weight_tolerance,
                qty_eps=qty_eps,
                target_weight_basis=target_weight_basis,
                leverage=leverage,
                margin_rates=margin_rates,
                cashflows_by_sess=cashflows_by_sess,
                venue_by_instrument=venue_by_instrument,
                venue_capitals=venue_capitals,
                fill_model=fill_model,
                l2_stream=(L2OrderbookStream(l2_path) if (reconcile_target_weights and l2_path is not None) else None),
                l2_reference_price=l2_reference_price,
                mark_by_inst=(mark_by_inst if valuation_price_source == "mark_price" else None),
                reconcile_target_weights=reconcile_target_weights,
                backend_id=record.metadata.backend_id,
            )
        except ValueError as exc:
            raise _CheckFailed(ImportCheckId.EQUITY_MISMATCH, str(exc)) from exc
    except _CheckFailed as fail:
        checks.append(ImportCheckItem(fail.check_id.value, False, fail.reason))
        return ExecutionRecordImportResult(False, FailureReason.RECORD_REJECTED, fail.check_id.value, fail.reason, tuple(checks))
    if execution_dir is not None and (not str(execution_dir).strip() or "\x00" in str(execution_dir) or ".." in Path(str(execution_dir)).parts):
        raise ValueError(f"Unsafe execution_dir path: {execution_dir!r}")
    out_dir = Path(str(execution_dir)) if execution_dir is not None else rec_path.resolve().parent
    rep_path, dev_path = _write_loss_report(out_dir, record, dev_df, summary)
    return ExecutionRecordImportResult(
        True, None, None, None, tuple(checks), record, summary, dev_df, rep_path, dev_path,
        daily_net_pnl=daily_net_pnl, fill_session_dates={fill["fill_id"]: fill["session_date"] for fill in matched_fills},
    )


__all__ = [
    "ContractSpecConflictError", "ContractSpecRecord", "ExecutionLossSummary", "ExecutionRecordImportResult",
    "ImportCheckId", "ImportCheckItem", "L2OrderbookStream", "LOSS_DEVIATIONS_FILENAME", "LOSS_REPORT_FILENAME",
    "LOSS_REPORT_SCHEMA_VERSION", "canonical_slippage_overrides", "import_execution_record", "load_contract_specs",
    "normalize_slippage_overrides", "resolve_effective_slippage",
]
