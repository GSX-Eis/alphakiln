"""Fail-closed importer and I5 target-weight reconciler facade for execution_record.v2."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import pandas as pd, pyarrow as pa

from targets._contracts.manifest import DeployArtifactManifest, verify_deploy_manifest
from targets._contracts.normalization import DeployTargetError
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from targets.signal_export.schema import (
    SIGNAL_EXPORT_SCHEMA_VERSION_V2, SIGNAL_EXPORT_TARGET_ID,
    resolve_slot_calendar_hash, validate_market_identity_mapping,
)
from tools.backtest_backends._checks_fills import (
    _SignalBatchCheck, _build_bar_index, _build_signal_targets_by_ts, _check_fills_in_bars,
    _fill_id_sort_key, _load_orderbook_l2,  # noqa: F401
)
from tools.backtest_backends._checks_ledger import (
    _build_mark_bar_index, _check_bar_close_liquidations, _check_cashflows, _check_equity_mtm, _check_funding_cashflows,
    _check_liquidation_fee_cashflows, _check_mark_liquidations, _check_position_continuity,
)
from tools.backtest_backends._contract_specs import (
    ContractSpecConflictError, ContractSpecRecord, ExecutionLossSummary, ExecutionRecordImportResult,
    ImportCheckId, ImportCheckItem, ImportVerificationOptions, LOSS_DEVIATIONS_FILENAME,
    LOSS_REPORT_FILENAME, LOSS_REPORT_SCHEMA_VERSION, VerificationPolicy,
    _BarRow, _CausalBarIndex, _CheckFailed, _VALID_FILL_MODELS, _VALID_L2_REF_PRICES, _VALID_VALUATION_SOURCES,
    _l2_err, _norm_date, _req, _safe_path, load_contract_specs,
)
from tools.backtest_backends._l2_stream import L2BookMirror, L2OrderbookStream, _L2BookSnapshot  # noqa: F401
from tools.backtest_backends._reconcile_i5 import _reconcile_i5, _write_loss_report
from tools.backtest_backends._slippage import (
    canonical_slippage_overrides, normalize_slippage_overrides, resolve_effective_slippage,
)
from tools.backtest_backends.launcher import FailureReason
from tools.backtest_backends.snapshot import (
    BacktestSnapshotResult, MANIFEST_FILENAME, SNAPSHOT_ROLE_FUNDING_RATES, SNAPSHOT_ROLE_MARK_AND_INDEX_BARS,
    SNAPSHOT_ROLE_ORDERBOOK_L2, SnapshotExportError, compute_stable_snapshot_sha256,
    read_backtest_snapshot_manifest, resolve_backtest_snapshot_tables,
)
from tools.remote.contracts import SnapshotManifest
from utils.bars.catalog import BarCatalog
from utils.contracts.execution_record import (
    ExecutionRecord, ExecutionRecordError, RetiredExecutionRecordError, read_execution_record,
)
from utils.market_db.bindings import open_market_db
from utils.market_db.errors import MarketDbProfileError
from utils.session_calendar import SessionCalendar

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
) -> tuple[DeployArtifactManifest, pd.DataFrame, SnapshotManifest, Path, dict[str, ContractSpecRecord], dict[str, str], str]:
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
    contract_strats = {}
    try:
        with open_market_db(identity["db_id"] if market_db is None else market_db, read_only=True, data_bindings=data_bindings) as (conn, profile, _):
            _req(profile.db_id == identity["db_id"] and profile.profile_hash == identity["profile_hash"], P, f"Current market_db ({profile.db_id!r}, {profile.profile_hash}) != manifest")
            base_currency = str(profile.currency)
            specs = load_contract_specs(cids, conn=conn, slot=slot)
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
    return sig_manifest, sig_df, verified_snap, snap_dir, specs, contract_strats, base_currency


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

def import_execution_record(
    record_dir: str | Path, *, signal_pack: str | Path, snapshot_manifest: str | Path | BacktestSnapshotResult,
    market_db: str | Path | None = None, data_bindings: dict[str, Any] | None = None, slot: Any = None,
    execution_dir: str | Path | None = None, options: ImportVerificationOptions | None = None,
    protected: Sequence[Path] = (),
) -> ExecutionRecordImportResult:
    """Validate an execution_record.v2 fail-closed and write an I5 target-weight loss report."""
    opts = ImportVerificationOptions() if options is None else options
    if not isinstance(opts, ImportVerificationOptions):
        raise TypeError(f"options must be an ImportVerificationOptions instance or None, got {type(opts).__name__}")
    checks: list[ImportCheckItem] = []
    has_trusted_mmr = isinstance(opts.maintenance_margin_rates, Mapping) and bool(opts.maintenance_margin_rates)
    policy = opts.verification_policy if opts.verification_policy is not None else VerificationPolicy(
        close_liq_l2_cutoff_before_session_end=(opts.valuation_price_source == "mark_price"),
        require_full_liquidation=(opts.valuation_price_source == "mark_price"),
        allow_l2_same_ts_stepping=False,
        allow_expiry_settlement=True,
        allow_liquidation_open=(opts.valuation_price_source == "bar_close" and opts.allow_close_liquidation and has_trusted_mmr),
    )
    try:
        _req(opts.fill_model in _VALID_FILL_MODELS, ImportCheckId.FILL_OUTSIDE_BAR_RANGE, f"Unsupported fill_model {opts.fill_model!r}")
        _req(opts.l2_reference_price in _VALID_L2_REF_PRICES, ImportCheckId.FILL_OUTSIDE_BAR_RANGE, f"Unsupported l2_reference_price {opts.l2_reference_price!r}")
        _req(opts.valuation_price_source in _VALID_VALUATION_SOURCES, ImportCheckId.EQUITY_MISMATCH, f"Unsupported valuation_price_source {opts.valuation_price_source!r}")
        rec_path = _safe_path(record_dir, "record_dir", ImportCheckId.RECORD_SCHEMA)
        _req(not rec_path.is_symlink() and rec_path.is_dir(), ImportCheckId.RECORD_SCHEMA, f"record_dir must be an existing directory: {rec_path}")
        try:
            record = read_execution_record(rec_path)
        except RetiredExecutionRecordError:
            raise
        except (ExecutionRecordError, OSError) as exc:
            raise _CheckFailed(ImportCheckId.RECORD_SCHEMA, str(exc)) from exc
        checks.append(ImportCheckItem(ImportCheckId.RECORD_SCHEMA.value, True, "execution_record.v2 schema and digests valid"))

        sig_manifest, sig_df, verified_snap, snap_dir, specs, contract_strats, base_currency = _verify_provenance(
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
        l2_stream: L2OrderbookStream | None = None
        i5_mirror: L2BookMirror | None = None
        i5_snapshots: dict[int, dict[str, tuple[float | None, float | None]]] | None = None
        i5_capture_ts: list[int] | None = None
        if opts.fill_model == "l2_orderbook":
            _req(SNAPSHOT_ROLE_ORDERBOOK_L2 in tables_by_role, ImportCheckId.FILL_OUTSIDE_BAR_RANGE, "fill_model='l2_orderbook' requires role='orderbook_l2'")
            l2_path = snap_dir / tables_by_role[SNAPSHOT_ROLE_ORDERBOOK_L2][0][1]["relpath"]
            if opts.reconcile_target_weights:
                i5_mirror = L2BookMirror(err_cls=_l2_err)
                i5_snapshots = {}
                i5_capture_ts = sorted({int(pd.Timestamp(t).value) for t in pd.to_datetime(sig_df["timestamp_utc"], utc=True)})
            l2_stream = L2OrderbookStream(l2_path, err_cls=_l2_err, mirror=i5_mirror)
        mark_by_sess, mark_by_inst = ({}, {})
        if opts.valuation_price_source == "mark_price":
            _req(SNAPSHOT_ROLE_MARK_AND_INDEX_BARS in tables_by_role, ImportCheckId.EQUITY_MISMATCH, "valuation_price_source='mark_price' requires role='mark_and_index_bars'; refusing fallback to trade close")
            mark_by_sess, mark_by_inst = _build_mark_bar_index(tables_by_role, snap_dir, cal=cal, view=snap_view)
        db_expiries = {cid: s.expiry_date for cid, s in specs.items() if s.expiry_date is not None}
        db_mults = {cid: s.multiplier for cid, s in specs.items() if s.multiplier is not None}
        db_roots = {cid: s.product_root for cid, s in specs.items() if s.product_root is not None}
        merged_expiries = dict(db_expiries)
        for src_label, src_map in (("pit_metadata.contract_expiries", verified_snap.pit_metadata.get("contract_expiries")), ("contract_expiries", opts.contract_expiries)):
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
                if c_row.instrument_id is not None and pd.notna(c_row.instrument_id):
                    c_kind = str(c_row.kind)
                    if c_kind == "liquidation":
                        liq_cf_sessions[(str(c_row.instrument_id).strip(), int(cf_ts_arr[c_i]))] = str(c_row.session_date).strip()
                    elif c_kind == "insurance_fund":
                        liq_cf_sessions.setdefault((str(c_row.instrument_id).strip(), int(cf_ts_arr[c_i])), str(c_row.session_date).strip())
        raw_dp_by_sess: dict[str, dict[str, float]] = {}
        for dp_row in record.daily_positions.to_pandas().itertuples(index=False):
            raw_dp_by_sess.setdefault(str(dp_row.session_date), {})[str(dp_row.instrument_id)] = float(dp_row.qty)

        signal_targets_by_ts = _build_signal_targets_by_ts(sig_df)
        merged_roots = {**db_roots, **(opts.product_roots or {})}
        matched_fills, fill_mults = _check_fills_in_bars(
            record, exact_bars, bars_by_inst, sess_segs,
            price_eps=opts.price_eps, allow_roll_close_fallback=opts.allow_roll_close_fallback, qty_eps=opts.qty_eps,
            allow_close_liquidation=opts.allow_close_liquidation,
            require_exact_open=opts.require_exact_open,
            signal_targets_by_ts=signal_targets_by_ts,
            product_roots=merged_roots or None,
            fill_model=opts.fill_model, l2_stream=l2_stream,
            mark_by_inst=mark_by_inst if opts.valuation_price_source == "mark_price" else None,
            slippage_rate=opts.slippage_rate,
            slippage_overrides=opts.slippage_overrides,
            expiries=merged_expiries,
            expiry_tz=cal.timezone,
            liq_cf_sessions=liq_cf_sessions or None,
            daily_pos_by_sess=raw_dp_by_sess,
            verification_policy=policy,
            i5_capture_ts=i5_capture_ts,
            i5_mirror=i5_mirror,
            i5_snapshots_out=i5_snapshots,
        )
        checks.append(ImportCheckItem(ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value, True, f"All {len(matched_fills)} fill(s) within bar [low, high] and trading session"))

        pos_by_sess = _check_position_continuity(record, matched_fills, expected_sessions=expected_sessions, expiries=merged_expiries, qty_eps=opts.qty_eps)
        checks.append(ImportCheckItem(ImportCheckId.POSITION_CONTINUITY.value, True, "I6 position continuity and expiry bounds verified"))

        merged_mults = dict(db_mults)
        for k, v in (opts.multipliers or {}).items():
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
            mark_by_inst if opts.valuation_price_source == "mark_price" else bars_by_inst, sess_segs,
            multipliers=merged_mults, equity_atol=opts.equity_atol, equity_rtol=opts.equity_rtol, qty_eps=opts.qty_eps,
            valuation_price_source=opts.valuation_price_source, carry_model_kind=opts.carry_model_kind,
            funding_settlement_hours=opts.funding_settlement_hours,
        )
        mtm_bars_by_sess = mark_by_sess if opts.valuation_price_source == "mark_price" else bars_by_sess
        mtm_label = "mark price (mark_and_index_bars)" if opts.valuation_price_source == "mark_price" else "close"
        used_mtm_bars: dict[tuple[str, str], _BarRow] = {}
        recomputed_eod_eq, costs_other, daily_net_pnl = _check_equity_mtm(
            record, matched_fills, pos_by_sess, mtm_bars_by_sess, sess_segs, expected_sessions=expected_sessions,
            multipliers=merged_mults, initial_capital=opts.initial_capital, equity_atol=opts.equity_atol, equity_rtol=opts.equity_rtol, qty_eps=opts.qty_eps,
            cashflows_by_sess=cashflows_by_sess,
            price_source_label=mtm_label,
            mark_by_inst=mark_by_inst if opts.valuation_price_source == "mark_price" else None,
            used_bars_out=used_mtm_bars if opts.valuation_price_source == "mark_price" else None,
        )
        batch_check = None
        if any("batch_start" in f for f in matched_fills):
            prices = (
                {(b.instrument_id, b.end_ns): b.close for b in exact_bars.values()}
                if opts.fill_model == "bar_close" else {key: b.open for key, b in exact_bars.items()}
            )
            fallback_marks = {}
            if opts.valuation_price_source == "bar_close":
                # Signal sizing uses visible marks for held gaps independently of EOD MTM.
                _, marks = _build_mark_bar_index(tables_by_role, snap_dir, cal=cal, view=snap_view)
                fallback_marks = {cid: _CausalBarIndex(rows) for cid, rows in marks.items()}
            batch_check = _SignalBatchCheck(opts, specs, prices, merged_mults, fallback_marks)
        effective_mtm_bars = used_mtm_bars if opts.valuation_price_source == "mark_price" else mtm_bars_by_sess
        if opts.valuation_price_source == "mark_price":
            _check_mark_liquidations(
                matched_fills, cashflows_by_sess, pos_by_sess, recomputed_eod_eq, effective_mtm_bars, mark_by_inst,
                expected_sessions=expected_sessions, initial_capital=float(opts.initial_capital), batch_check=batch_check,
                multipliers=merged_mults, maintenance_margin_rates=opts.maintenance_margin_rates,
                equity_atol=opts.equity_atol, qty_eps=opts.qty_eps,
                margin_mode=opts.margin_mode, margin_rates=opts.margin_rates,
                venue_by_instrument=opts.venue_by_instrument, venue_capitals=opts.venue_capitals,
                liquidation_fee_rate=opts.liquidation_fee_rate,
                sess_segs=sess_segs, costs_other=costs_other,
                funding_schedule=funding_schedule, verification_policy=policy, price_eps=opts.price_eps,
                liquidation_accounting=record.metadata.liquidation_accounting,
            )
        else:
            funding_verified = opts.carry_model_kind != "none" and (
                opts.carry_model_kind == "funding_rate" or SNAPSHOT_ROLE_FUNDING_RATES in tables_by_role
            )
            _check_bar_close_liquidations(
                matched_fills, cashflows_by_sess, bars_by_inst,
                expected_sessions=expected_sessions, initial_capital=float(opts.initial_capital), batch_check=batch_check,
                multipliers=merged_mults, maintenance_margin_rates=opts.maintenance_margin_rates,
                equity_atol=opts.equity_atol, qty_eps=opts.qty_eps,
                venue_by_instrument=opts.venue_by_instrument, venue_capitals=opts.venue_capitals,
                costs_other=costs_other,
                liquidation_fee_rate=opts.liquidation_fee_rate,
                funding_verified=funding_verified,
            )
            if opts.liquidation_fee_rate is not None:
                _check_liquidation_fee_cashflows(
                    matched_fills, cashflows_by_sess, liquidation_fee_rate=opts.liquidation_fee_rate, equity_atol=opts.equity_atol,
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
                initial_capital=float(opts.initial_capital),
                multipliers=merged_mults,
                weight_tolerance=opts.weight_tolerance,
                qty_eps=opts.qty_eps,
                target_weight_basis=opts.target_weight_basis,
                leverage=opts.leverage,
                margin_rates=opts.margin_rates,
                cashflows_by_sess=cashflows_by_sess,
                venue_by_instrument=opts.venue_by_instrument,
                venue_capitals=opts.venue_capitals,
                fill_model=opts.fill_model,
                l2_i5_snapshots=i5_snapshots,
                l2_reference_price=opts.l2_reference_price,
                mark_by_inst=(mark_by_inst if opts.valuation_price_source == "mark_price" else None),
                reconcile_target_weights=opts.reconcile_target_weights,
                verification_policy=policy,
            )
        except ValueError as exc:
            raise _CheckFailed(ImportCheckId.EQUITY_MISMATCH, str(exc)) from exc
    except _CheckFailed as fail:
        checks.append(ImportCheckItem(fail.check_id.value, False, fail.reason))
        return ExecutionRecordImportResult(False, FailureReason.RECORD_REJECTED, fail.check_id.value, fail.reason, tuple(checks))
    if execution_dir is not None and (not str(execution_dir).strip() or "\x00" in str(execution_dir) or ".." in Path(str(execution_dir)).parts):
        raise ValueError(f"Unsafe execution_dir path: {execution_dir!r}")
    out_dir = Path(str(execution_dir)) if execution_dir is not None else rec_path.parent
    rep_path, dev_path = _write_loss_report(out_dir, record, dev_df, summary, protected=protected)
    return ExecutionRecordImportResult(
        True, None, None, None, tuple(checks), record, summary, dev_df, rep_path, dev_path,
        daily_net_pnl=daily_net_pnl, fill_session_dates={fill["fill_id"]: fill["session_date"] for fill in matched_fills},
    )


__all__ = [
    "ContractSpecConflictError", "ContractSpecRecord", "ExecutionLossSummary", "ExecutionRecordImportResult",
    "ImportCheckId", "ImportCheckItem", "ImportVerificationOptions", "L2BookMirror", "L2OrderbookStream",
    "LOSS_DEVIATIONS_FILENAME", "LOSS_REPORT_FILENAME", "LOSS_REPORT_SCHEMA_VERSION", "VerificationPolicy",
    "canonical_slippage_overrides", "import_execution_record", "load_contract_specs",
    "normalize_slippage_overrides", "resolve_effective_slippage",
]
