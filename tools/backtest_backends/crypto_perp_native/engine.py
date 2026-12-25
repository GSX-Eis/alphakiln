"""Deterministic USDT-margined linear perpetual backtest engine."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
import heapq, json, math
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

from targets._contracts.manifest import verify_deploy_manifest
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from tools.backtest_backends._l2_stream import L2OrderbookStream
from tools.backtest_backends._slippage import normalize_slippage_overrides, resolve_effective_slippage
from tools.backtest_backends.crypto_perp_native.strategy import (
    CryptoPerpStrategy, InstrumentView, LiquidationEvent, OrderResult, PerpContext, PitEvent, PositionView, freeze_value,
)
from tools.backtest_backends.registry import BacktestBackendError
from tools.backtest_backends.snapshot import (
    BacktestSnapshotResult, SNAPSHOT_ROLE_BARS, SNAPSHOT_ROLE_FUNDING_RATES,
    SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, SNAPSHOT_ROLE_ORDERBOOK_L2, SNAPSHOT_ROLE_PIT_EVENTS,
    read_backtest_snapshot_manifest, resolve_backtest_snapshot_tables,
)
from utils.contracts.execution_record import BackendId, TABLE_SCHEMAS, write_execution_record
from utils.contracts.execution_rules import ExecutionRuleSet, funding_settlement_hour_matches
from utils.local_outputs import write_json
from utils.session_calendar import calendar_annual_sessions
from utils.slots.contracts import (
    UNSUPPORTED_INSTRUMENT_KINDS, UNSUPPORTED_PNL_MODELS, quantize_order_qty, quantize_qty_to_step, to_decimal,
)

ENGINE_VERSION, _QTY_EPS = "0.1.0", Decimal("1e-12")
_MARK_OHLC = frozenset({"open", "high", "low", "mark_open", "mark_high", "mark_low"})


@dataclass(frozen=True)
class CryptoPerpConfig:
    initial_capital: float = 1_000_000.0; margin_mode: Literal["isolated", "cross"] = "isolated"
    leverage: float = 1.0; target_weight_basis: Literal["notional", "margin"] = "notional"
    fee_rate: float = 0.0; slippage_rate: float = 0.0; liquidation_fee_rate: float = 0.005
    l2_insufficient_depth_policy: Literal["partial", "reject"] = "partial"
    l2_reference_price: Literal["bbo_directional", "mid"] = "bbo_directional"
    slippage_overrides: Mapping[Any, Any] | None = None
    venue_capitals: Mapping[str, float] | None = None
    default_margin_rate: float = 0.1; default_maintenance_margin_rate: float = 0.05


@dataclass(frozen=True)
class CryptoPerpRunResult:
    record_dir: Path; diagnostics_path: Path | None; diagnostics: dict[str, int]
    venue_equities: dict[str, float]; backend_version: str = ENGINE_VERSION


@dataclass
class _Pos:
    qty: Decimal = Decimal("0"); avg_entry: float = 0.0; iso_margin: float = 0.0; opened_ns: int = -1


def _fin(raw: Any, label: str, *, pos: bool = False, nonneg: bool = False) -> float:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, Real) or not math.isfinite(float(raw)):
        raise BacktestBackendError(f"{label}: expected finite number, got {raw!r}")
    v = float(raw)
    if (pos and v <= 0.0) or (nonneg and v < 0.0): raise BacktestBackendError(f"{label}: out of range ({v!r})")
    return v


def _ts_ns(series: pd.Series, label: str) -> np.ndarray:
    if (parsed := pd.to_datetime(series, utc=True, errors="coerce")).isna().any():
        raise BacktestBackendError(f"{label}: invalid or null UTC timestamp")
    return pd.DatetimeIndex(parsed).as_unit("ns").asi8


def _norm_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.isoformat()
    if isinstance(val, np.ndarray):
        return [_norm_cell(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_norm_cell(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _norm_cell(v) for k, v in val.items()}
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, float) and (math.isnan(val) or not math.isfinite(val)):
        return None if math.isnan(val) else val
    return val


def _load_pit_events(
    pe_df: pd.DataFrame, *, first_start: int, last_end: int, diag: dict[str, int],
) -> dict[int, tuple[PitEvent, ...]]:
    cols = set(pe_df.columns)
    if missing := {"event_ts_utc", "available_at_utc"} - cols:
        raise BacktestBackendError(f"pit_events missing required column(s): {sorted(missing)}")
    if pe_df.empty:
        return {}
    ev_arr, av_arr = _ts_ns(pe_df["event_ts_utc"], "pit_events.event_ts_utc"), _ts_ns(pe_df["available_at_utc"], "pit_events.available_at_utc")
    extra_cols = sorted(c for c in pe_df.columns if c not in ("event_ts_utc", "available_at_utc"))
    seen_ids: dict[tuple[int, int, str], tuple[str | None, str]] = {}
    records: list[tuple[int, int, int, str, int, PitEvent]] = []
    for i in range(len(pe_df)):
        ev_ns, av_ns = int(ev_arr[i]), int(av_arr[i])
        if av_ns < ev_ns:
            raise BacktestBackendError(f"pit_events row {i}: available_at_utc ({av_ns}) < event_ts_utc ({ev_ns})")
        eff_ns = max(ev_ns, av_ns)
        if not (first_start <= eff_ns < last_end):
            continue
        raw_inst = _norm_cell(pe_df["instrument_id"].iat[i]) if "instrument_id" in cols else None
        inst_id = str(raw_inst).strip() if raw_inst is not None and str(raw_inst).strip() else None
        raw_eid = _norm_cell(pe_df["event_id"].iat[i]) if "event_id" in cols else None
        event_id = str(raw_eid).strip() if raw_eid is not None and str(raw_eid).strip() else None
        raw_payload = {c: _norm_cell(pe_df[c].iat[i]) for c in extra_cols}
        if event_id is not None:
            payload_key = json.dumps(raw_payload, sort_keys=True, separators=(",", ":"), default=str)
            dkey = (eff_ns, ev_ns, event_id)
            if (prev := seen_ids.get(dkey)) is not None:
                if prev != (inst_id, payload_key):
                    raise BacktestBackendError(f"Conflicting duplicate pit_events for event_id={event_id!r} at eff_ns={eff_ns}")
                diag["duplicate_pit_events_skipped"] = diag.get("duplicate_pit_events_skipped", 0) + 1
                continue
            seen_ids[dkey] = (inst_id, payload_key)
        ev = PitEvent(ev_ns, av_ns, eff_ns, inst_id, event_id, freeze_value(raw_payload))
        records.append((eff_ns, ev_ns, 0 if event_id is not None else 1, event_id or "", 0 if event_id is not None else i, ev))
    records.sort(key=lambda r: r[:5])
    grouped: dict[int, list[PitEvent]] = {}
    for rec in records:
        grouped.setdefault(rec[0], []).append(rec[5])
    return {k: tuple(v) for k, v in grouped.items()}


def run_crypto_perp_backtest(
    *, record_dir: str | Path, snapshot_dir: str | Path | BacktestSnapshotResult, signal_pack: str | Path,
    slot: Any, contract_specs: Mapping[str, Any], rules: ExecutionRuleSet | None = None,
    config: CryptoPerpConfig | None = None, bundle_hash: str, signal_file_sha256: str,
    snapshot_manifest_sha256: str, backend_config_sha256: str, diagnostics_path: str | Path | None = None,
    strategy: CryptoPerpStrategy | None = None,
    strategy_source_sha256: str | None = None, strategy_params_sha256: str | None = None,
) -> CryptoPerpRunResult:
    """Run deterministic linear-perpetual simulation and write 5-table execution_record.v2."""
    cfg = config or CryptoPerpConfig()
    if strategy is not None and not isinstance(strategy, CryptoPerpStrategy):
        raise BacktestBackendError(f"strategy must inherit from CryptoPerpStrategy, got {type(strategy).__name__}")
    if (
        cfg.margin_mode not in ("isolated", "cross")
        or cfg.l2_insufficient_depth_policy not in ("partial", "reject")
        or cfg.l2_reference_price not in ("bbo_directional", "mid")
    ):
        raise BacktestBackendError(
            f"Unsupported crypto_perp_native config: {cfg.margin_mode!r}/{cfg.l2_insufficient_depth_policy!r}/{cfg.l2_reference_price!r}"
        )
    for k, pos_flag in (("initial_capital", True), ("leverage", True), ("fee_rate", False), ("slippage_rate", False), ("liquidation_fee_rate", False)):
        _fin(getattr(cfg, k), k, pos=pos_flag, nonneg=not pos_flag)
    if float(cfg.slippage_rate) >= 1.0:
        raise BacktestBackendError(f"slippage_rate must be < 1.0, got {cfg.slippage_rate!r}")
    ov_contract, ov_side = normalize_slippage_overrides(cfg.slippage_overrides, err_cls=BacktestBackendError)
    if rules is not None:
        if (bad_k := (set(rules.defaults) | {v.get("instrument_kind") for v in rules.contracts.values() if isinstance(v, Mapping)}) & UNSUPPORTED_INSTRUMENT_KINDS):
            raise BacktestBackendError(f"crypto_perp_native rejects unsupported instrument_kind: {sorted(bad_k)}")
        if rules.carry_model.kind == "borrow_dividend" or rules.margin_model.kind not in ("isolated_cross_mmr", "futures_margin") or rules.margin_model.liquidation_price_source != "mark_price" or rules.price_limit_model.enabled or rules.fill_model.t_plus != 0 or rules.fee_model.stamp_duty_sell_rate > 0.0:
            raise BacktestBackendError(f"crypto_perp_native rejects unsupported rule model: carry={rules.carry_model.kind!r}, margin={rules.margin_model.kind!r}/{rules.margin_model.liquidation_price_source!r}")
    snap_path = snapshot_dir.snapshot_dir if isinstance(snapshot_dir, BacktestSnapshotResult) else Path(snapshot_dir)
    manifest = read_backtest_snapshot_manifest(snap_path); by_role = resolve_backtest_snapshot_tables(manifest.tables)
    if SNAPSHOT_ROLE_MARK_AND_INDEX_BARS not in by_role:
        raise BacktestBackendError("crypto_perp_native requires snapshot role='mark_and_index_bars'; refusing fallback to trade close")
    use_l2 = (rules.fill_model.kind == "l2_orderbook") if rules is not None else (SNAPSHOT_ROLE_ORDERBOOK_L2 in by_role)
    if strategy is not None and (not use_l2 or SNAPSHOT_ROLE_ORDERBOOK_L2 not in by_role):
        raise BacktestBackendError("crypto_perp_native event-driven --strategy-ref mode requires fill_model='l2_orderbook' and snapshot role='orderbook_l2'")
    if use_l2 and SNAPSHOT_ROLE_ORDERBOOK_L2 not in by_role: raise BacktestBackendError("fill_model='l2_orderbook' requires snapshot role='orderbook_l2'")
    use_close_px, pack_path = (rules is not None and rules.fill_model.kind == "bar_close"), Path(signal_pack)
    sig_df = (pd.read_parquet(pack_path / TARGET_POSITIONS_PARQUET_FILENAME) if TARGET_POSITIONS_PARQUET_FILENAME in {e.path for e in verify_deploy_manifest(pack_path).artifacts}
              else pd.DataFrame([json.loads(ln) for ln in (pack_path / TARGET_POSITIONS_JSONL_FILENAME).read_text(encoding="utf-8").splitlines() if ln.strip()]))
    if not (cids := sorted({str(v).strip() for v in sig_df["instrument_id"].tolist() if pd.notna(v) and str(v).strip()})):
        raise BacktestBackendError("Signal pack contains no instruments")
    cal, view = slot.calendar, str(manifest.pit_metadata.get("view") or getattr(getattr(slot, "bar_feed", None), "view", "ETH"))
    sessions = [s.strftime("%Y-%m-%d") for s in cal.sessions(manifest.date_window["start"], manifest.date_window["label_end"])]
    sess_bounds = {s: (int(pd.Timestamp(so.segments[0][0]).tz_convert("UTC").value), int(pd.Timestamp(so.segments[-1][1]).tz_convert("UTC").value)) for s in sessions if (so := cal.session_on(s, view)) is not None and so.segments}
    first_start, last_end = sess_bounds[sessions[0]][0], sess_bounds[sessions[-1]][1]
    base_ccy = str(getattr(getattr(slot, "market_db_profile", None), "currency", None) or "USDT").strip().upper()
    meta, missing_venue = {}, []
    for cid in cids:
        sp = contract_specs.get(cid) or (slot.universe.instrument_spec(cid) if hasattr(getattr(slot, "universe", None), "instrument_spec") else None)
        pnl_m, ikind = getattr(sp, "pnl_model", None) or "linear", getattr(sp, "instrument_kind", None)
        if pnl_m in UNSUPPORTED_PNL_MODELS or ikind in UNSUPPORTED_INSTRUMENT_KINDS or (ikind is not None and ikind != "linear_perp"):
            raise BacktestBackendError(f"crypto_perp_native fail-closed on {cid}: pnl_model={pnl_m!r}, instrument_kind={ikind!r}")
        if (sc := getattr(sp, "settlement_currency", None)) is not None and str(sc).strip() and str(sc).strip().upper() != base_ccy:
            raise BacktestBackendError(f"crypto_perp_native fail-closed on {cid}: settlement_currency={sc!r} != {base_ccy!r}")
        spec_v, id_v = str(getattr(sp, "venue", None) or "").strip(), (cid.rsplit(".", 1)[1].strip() if "." in cid else "")
        if spec_v and id_v and spec_v.upper() != id_v.upper():
            raise BacktestBackendError(f"{cid}: venue {spec_v!r} conflicts with instrument_id suffix {id_v!r}")
        if not spec_v and not id_v:
            raise BacktestBackendError(f"{cid}: unknown venue (missing contract_specs.venue and instrument_id suffix)")
        if not spec_v: missing_venue.append(cid)
        r = rules.resolve(cid, slot=slot, instrument_kind="linear_perp", product_root=getattr(sp, "product_root", None)) if rules is not None else None
        qs = _fin(getattr(sp, "qty_step", None) or (r.qty_step if r else 1.0), f"{cid}.qty_step", pos=True)
        imr, mmr = _fin(r.margin_rate if r is not None else cfg.default_margin_rate, f"{cid}.imr", pos=True), _fin((r.maintenance_margin_rate if r.maintenance_margin_rate is not None else r.margin_rate) if r is not None else cfg.default_maintenance_margin_rate, f"{cid}.mmr", pos=True)
        if mmr > imr or imr > 1.0: raise BacktestBackendError(f"{cid}: invalid margin rates imr={imr}, mmr={mmr}")
        meta[cid] = dict(venue=(spec_v or id_v), mult=_fin(getattr(sp, "multiplier", None) or getattr(sp, "contract_multiplier", None) or (r.point_value if r and r.point_value else 1.0), f"{cid}.mult", pos=True),
                         qty_step=qs, min_qty=_fin(getattr(sp, "min_qty", None) or (r.min_qty if r else qs), f"{cid}.min_qty", pos=True),
                         min_notional=_fin(getattr(sp, "min_notional", 0.0) if sp is not None else (r.min_notional if r else 0.0), f"{cid}.min_notional", nonneg=True), imr=imr, mmr=mmr, rule=r)
    active_venues = sorted({m["venue"] for m in meta.values()})
    if (cfg.venue_capitals is not None or len(active_venues) > 1) and missing_venue:
        raise BacktestBackendError(f"Multi-venue / venue_capitals mode requires explicit venue for: {missing_venue}")
    if cfg.venue_capitals is not None:
        if set(active_venues) - set(cfg.venue_capitals): raise BacktestBackendError(f"venue_capitals missing active venue(s): {sorted(set(active_venues) - set(cfg.venue_capitals))}")
        wallet = {str(v).strip(): _fin(cap, f"venue_capitals[{v!r}]", pos=True) for v, cap in cfg.venue_capitals.items()}
        if not math.isclose(math.fsum(wallet.values()), cfg.initial_capital, rel_tol=1e-9, abs_tol=1e-6): raise BacktestBackendError("sum(venue_capitals) must equal initial_capital")
        venues = sorted(wallet)
    else:
        if len(active_venues) > 1: raise BacktestBackendError(f"Multi-venue backtest ({active_venues}) requires explicit venue_capitals")
        venues, wallet = active_venues, {active_venues[0]: cfg.initial_capital}
    bars_map, bars_by_end = {}, {}
    if not use_l2:
        bars_df = pd.concat([pq.read_table(snap_path / info["relpath"]).to_pandas() for _, info in by_role[SNAPSHOT_ROLE_BARS]], ignore_index=True)
        b_ts, b_end = _ts_ns(bars_df["timestamp_utc"], "bars.timestamp_utc"), (_ts_ns(bars_df["end_utc"], "bars.end_utc") if "end_utc" in bars_df.columns else None)
        if use_close_px and b_end is None: raise BacktestBackendError("fill_model='bar_close' requires bars.end_utc")
        for i, r in enumerate(bars_df.itertuples(index=False)):
            if (cid := str(r.instrument_id).strip()) not in meta: continue
            s_ns, e_ns = int(b_ts[i]), int(b_end[i]) if b_end is not None else int(b_ts[i])
            tup = (float(getattr(r, "open", r.close)), float(r.low), float(r.high), float(r.close), e_ns)
            bars_map[(cid, s_ns)] = tup
            if b_end is not None: bars_by_end[(cid, e_ns)] = tup
    m_df = pq.read_table(snap_path / by_role[SNAPSHOT_ROLE_MARK_AND_INDEX_BARS][0][1]["relpath"]).to_pandas()
    mcols, mc = set(m_df.columns), next((c for c in ("mark_close", "close") if c in m_df.columns), None)
    if not {"instrument_id", "timestamp_utc"}.issubset(mcols) or mc is None or ((_MARK_OHLC & mcols) and "end_utc" not in mcols):
        raise BacktestBackendError("mark_and_index_bars missing required columns or end_utc")
    ml, mh = next((c for c in ("mark_low", "low") if c in mcols), mc), next((c for c in ("mark_high", "high") if c in mcols), mc)
    ms, me, ma = _ts_ns(m_df["timestamp_utc"], "mark.ts"), (_ts_ns(m_df["end_utc"], "mark.end") if "end_utc" in mcols else None), (_ts_ns(m_df["available_at_utc"], "mark.avail") if "available_at_utc" in mcols else None)
    mark_ev: dict[int, list[tuple[int, int, str, float, float, float]]] = {}
    for i in range(len(m_df)):
        if (cid := str(m_df["instrument_id"].iat[i]).strip()) not in meta: continue
        s_ns, e_ns = int(ms[i]), (int(me[i]) if me is not None else int(ms[i]))
        if me is not None and e_ns <= s_ns: raise BacktestBackendError(f"mark_and_index_bars end_utc <= timestamp_utc for {cid}")
        if (eff_ns := max(e_ns, int(ma[i])) if ma is not None else e_ns) <= last_end:
            c_px = _fin(m_df[mc].iat[i], f"mark.{mc}", pos=True)
            mark_ev.setdefault(eff_ns, []).append((e_ns, s_ns, cid, _fin(m_df[ml].iat[i], f"mark.{ml}", pos=True) if pd.notna(m_df[ml].iat[i]) else c_px, _fin(m_df[mh].iat[i], f"mark.{mh}", pos=True) if pd.notna(m_df[mh].iat[i]) else c_px, c_px))
    diag = {k: 0 for k in ("liquidation_count", "margin_clipped_events", "below_min_qty_events", "below_min_notional_events", "step_rounded_to_zero_events", "l2_depth_rejected_events", "duplicate_funding_rows_skipped")}
    fund_ev: dict[int, dict[str, float]] = {}
    if (rules is None or rules.carry_model.kind != "none") and SNAPSHOT_ROLE_FUNDING_RATES in by_role and not (f_df := pq.read_table(snap_path / by_role[SNAPSHOT_ROLE_FUNDING_RATES][0][1]["relpath"]).to_pandas()).empty:
        fts = _ts_ns(f_df["settlement_ts_utc" if "settlement_ts_utc" in f_df.columns else "timestamp_utc"], "funding_rates.ts")
        fav = _ts_ns(f_df["available_at_utc"], "funding_rates.avail") if "available_at_utc" in f_df.columns else None
        allowed_h = rules.carry_model.settlement_hours if (rules is not None and rules.carry_model.kind == "funding_rate") else None
        for i in range(len(f_df)):
            cid, ts_ns = str(f_df["instrument_id"].iat[i]).strip(), int(fts[i])
            if cid not in meta or not funding_settlement_hour_matches(ts_ns, allowed_h) or not (first_start <= ts_ns < last_end): continue
            if fav is not None and int(fav[i]) > ts_ns: raise BacktestBackendError(f"funding_rates {cid}: available_at_utc ({int(fav[i])}) > settlement ({ts_ns})")
            rate, bkt = _fin(f_df["funding_rate"].iat[i], f"funding_rate[{cid}]"), fund_ev.setdefault(ts_ns, {})
            if cid in bkt and not math.isclose(bkt[cid], rate, rel_tol=0.0, abs_tol=1e-15): raise BacktestBackendError(f"Conflicting duplicate funding_rate for ({cid}, {ts_ns})")
            diag["duplicate_funding_rows_skipped"] += int(cid in bkt); bkt[cid] = rate
    sig_ts, sig_ev = _ts_ns(sig_df["timestamp_utc"], "signals.timestamp_utc"), {}
    for i, r in enumerate(sig_df.itertuples(index=False)):
        cid, raw_ns = str(r.instrument_id).strip(), int(sig_ts[i])
        exec_ns = bars_map[(cid, raw_ns)][4] if (use_close_px and (cid, raw_ns) in bars_map) else raw_ns
        sig_ev.setdefault(exec_ns, {})[cid] = (float(r.target_weight), str(r.leg_id) if getattr(r, "leg_id", None) is not None and not pd.isna(getattr(r, "leg_id", None)) else None, str(r.spread_group_id) if getattr(r, "spread_group_id", None) is not None and not pd.isna(getattr(r, "spread_group_id", None)) else None)
    pit_ev: dict[int, tuple[PitEvent, ...]] = (
        _load_pit_events(pq.read_table(snap_path / by_role[SNAPSHOT_ROLE_PIT_EVENTS][0][1]["relpath"]).to_pandas(), first_start=first_start, last_end=last_end, diag=diag)
        if (strategy is not None and SNAPSHOT_ROLE_PIT_EVENTS in by_role) else {}
    )
    l2_path = (snap_path / by_role[SNAPSHOT_ROLE_ORDERBOOK_L2][0][1]["relpath"]) if use_l2 else None
    if strategy is not None:
        assert l2_path is not None
        mark_cids = {row[2] for rows in mark_ev.values() for row in rows}
        if missing_m := sorted(set(cids) - mark_cids):
            raise BacktestBackendError(f"crypto_perp_native event-driven mode missing mark_and_index_bars coverage for: {missing_m}")
        l2_schema = set(pq.ParquetFile(l2_path).schema_arrow.names)
        l2_cols = ["instrument_id", "timestamp_utc", *(["available_at_utc"] if "available_at_utc" in l2_schema else [])]
        l2_cov_df = pq.read_table(l2_path, columns=l2_cols).to_pandas()
        l2_cids: set[str] = set()
        if not l2_cov_df.empty:
            l2_ts_arr = _ts_ns(l2_cov_df["timestamp_utc"], "orderbook_l2.timestamp_utc")
            l2_av_arr = _ts_ns(l2_cov_df["available_at_utc"], "orderbook_l2.available_at_utc") if "available_at_utc" in l2_cov_df.columns else l2_ts_arr
            eff_l2 = np.maximum(l2_ts_arr, l2_av_arr)
            l2_cids = {str(c).strip() for c, ok in zip(l2_cov_df["instrument_id"].tolist(), eff_l2 < last_end) if ok and pd.notna(c)}
        if missing_l2 := sorted(set(cids) - l2_cids):
            raise BacktestBackendError(f"crypto_perp_native event-driven mode missing orderbook_l2 coverage for: {missing_l2}")
    l2 = L2OrderbookStream(l2_path, err_cls=BacktestBackendError) if l2_path is not None else None
    pos, group_pos, last_mark, bankrupted = {c: _Pos() for c in cids}, {c: {} for c in cids}, {}, set()
    inst_views = {
        c: InstrumentView(c, meta[c]["venue"], meta[c]["mult"], meta[c]["qty_step"], meta[c]["min_qty"], meta[c]["min_notional"], meta[c]["imr"], meta[c]["mmr"])
        for c in cids
    }
    init_venue_caps = MappingProxyType({v: float(wallet[v]) for v in venues})
    fills_rows, cf_rows, dp_rows, eq_rows, cost_rows, fill_seq, cf_seq, prev_eq = [], [], [], [], [], 0, 0, cfg.initial_capital
    _fee = lambda cid, qa, px, ic: (qa * px * meta[cid]["mult"] * cfg.fee_rate) if meta[cid]["rule"] is None else (qa * (meta[cid]["rule"].fee_close if ic else meta[cid]["rule"].fee_open) * (1.0 if meta[cid]["rule"].fee_mode == "per_lot" else px * meta[cid]["mult"]))
    _veq = lambda v, marks: wallet[v] + math.fsum(float(pos[c].qty) * (marks[c] - pos[c].avg_entry) * meta[c]["mult"] for c in cids if meta[c]["venue"] == v and pos[c].qty != 0)
    _adv = lambda c, active: (min(last_mark[c][2], last_mark[c][4]) if pos[c].qty > 0 else max(last_mark[c][3], last_mark[c][4])) if (c in active and pos[c].opened_ns >= 0 and last_mark[c][1] >= pos[c].opened_ns and last_mark[c][0] > pos[c].opened_ns) else last_mark[c][4]
    def _apply_slip(base_px: float, cid: str, side: str) -> float:
        rate = resolve_effective_slippage(cid, side, float(cfg.slippage_rate), ov_contract, ov_side)
        if side == "SELL" and rate >= 1.0:
            raise BacktestBackendError(f"{cid}: SELL slippage rate must be < 1.0, got {rate!r}")
        return base_px * (1.0 + rate) if side == "BUY" else base_px * (1.0 - rate)
    def _px_at(cid: str, ts_ns: int, pre_tob: Mapping[str, tuple[float | None, float | None]] | None = None) -> float:
        if use_l2:
            if cid in last_mark: return last_mark[cid][4]
            assert l2 is not None
            b, a = pre_tob[cid] if (pre_tob is not None and cid in pre_tob) else l2.top_of_book(cid)
            if b is not None and a is not None: return 0.5 * (b + a)
            raise BacktestBackendError(f"Missing causal valuation price (mark or L2 mid) for {cid} at {ts_ns}")
        if use_close_px and (cid, ts_ns) in bars_by_end: return bars_by_end[(cid, ts_ns)][3]
        if not use_close_px and (cid, ts_ns) in bars_map: return bars_map[(cid, ts_ns)][0]
        if cid in last_mark: return last_mark[cid][4]
        raise BacktestBackendError(f"Missing causal mark/bar price for {cid} at {ts_ns}")
    def _apply(cid: str, delta: Decimal, px: float, ref_px: float, ts_ns: int, s_str: str, *, liq: bool = False, leg: str | None = None, sg: str | None = None, s_comm: list[float], s_slip: list[float], s_fill: set[str]) -> tuple[str, float, float]:
        nonlocal fill_seq, cf_seq
        p, m, iso = pos[cid], meta[cid], cfg.margin_mode == "isolated"
        v, mult, old_q, new_q = m["venue"], m["mult"], p.qty, p.qty + delta
        cq = Decimal("0") if (old_q == 0 or old_q * delta > 0) else min(abs(old_q), abs(delta))
        fv = (_fee(cid, float(cq), px, True) if cq > 0 else 0.0) + (_fee(cid, float(abs(delta) - cq), px, False) if abs(delta) > cq else 0.0)
        wallet[v] += ((1.0 if old_q > 0 else -1.0) * float(cq) * (px - p.avg_entry) * mult if cq > 0 else 0.0) - fv
        if new_q == 0: p.qty, p.avg_entry, p.iso_margin, p.opened_ns = Decimal("0"), 0.0, 0.0, -1
        elif old_q == 0 or old_q * new_q < 0: p.qty, p.avg_entry, p.iso_margin, p.opened_ns = new_q, px, (abs(float(new_q)) * px * mult * m["imr"] if iso else 0.0), ts_ns
        elif abs(new_q) > abs(old_q):
            p.avg_entry = (abs(float(old_q)) * p.avg_entry + abs(float(delta)) * px) / abs(float(new_q))
            p.qty, p.iso_margin = new_q, (p.iso_margin + abs(float(delta)) * px * mult * m["imr"] if iso else 0.0)
        else: p.iso_margin, p.qty = (p.iso_margin * abs(float(new_q)) / abs(float(old_q)) if iso else 0.0), new_q
        fill_seq += 1; s_fill.add(cid); s_comm.append(fv); s_slip.append(abs(px - ref_px) * abs(float(delta)) * mult)
        fid = f"{'liq-close-' if liq else 'f-'}{fill_seq:06d}"
        fills_rows.append({"fill_id": fid, "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "instrument_id": cid, "side": "BUY" if delta > 0 else "SELL", "qty": abs(float(delta)), "price": px, "multiplier": mult, "fee": fv, "leg_id": leg, "spread_group_id": sg, "fill_kind": "liquidation_close" if liq else "regular"})
        lf = 0.0
        if liq:
            lf = abs(float(delta)) * px * mult * cfg.liquidation_fee_rate; wallet[v] -= lf; cf_seq += 1; diag["liquidation_count"] += 1
            cf_rows.append({"cashflow_id": f"cf-liq-{cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "session_date": s_str, "instrument_id": cid, "venue": v, "kind": "liquidation", "amount": -lf, "currency": base_ccy, "fx_rate_to_base": 1.0})
        return fid, fv, lf
    sess_idx, s_comm, s_slip, s_fill, sess_mark = 0, [], [], set(), set()
    def _close_session() -> None:
        nonlocal sess_idx, s_comm, s_slip, s_fill, sess_mark, prev_eq
        s_str, eod_marks = sessions[sess_idx], {}
        for cid in cids:
            if pos[cid].qty != 0 or cid in s_fill:
                if cid not in last_mark or cid not in sess_mark: raise BacktestBackendError(f"Missing mark_and_index_bars on session {s_str} for {cid}")
                eod_marks[cid] = last_mark[cid][4]; dp_rows.append({"session_date": s_str, "instrument_id": cid, "qty": float(pos[cid].qty)})
        cur_eq = math.fsum(_veq(v, eod_marks) for v in venues)
        eq_rows.append({"timestamp_utc": pd.Timestamp(sess_bounds[s_str][1], unit="ns", tz="UTC"), "session_date": s_str, "equity": cur_eq, "pnl": cur_eq - prev_eq})
        cost_rows.append({"session_date": s_str, "commission": math.fsum(s_comm), "slippage": math.fsum(s_slip), "other": 0.0})
        prev_eq, sess_idx, s_comm, s_slip, s_fill, sess_mark = cur_eq, sess_idx + 1, [], [], set(), set()
    def _apply_marks(rows: list[tuple[int, int, str, float, float, float]], s_start: int) -> set[str]:
        fresh: set[str] = set()
        for e_ns, s_ns, cid, lo, hi, cl in sorted(rows, key=lambda x: (x[0], x[1])):
            if cid not in last_mark or (e_ns, s_ns) >= (last_mark[cid][0], last_mark[cid][1]):
                last_mark[cid] = (e_ns, s_ns, lo, hi, cl); fresh.add(cid)
                if s_ns >= s_start: sess_mark.add(cid)
        return fresh
    def _run_liq(cur_s: str, ts_ns: int, active: set[str], f_cids: set[str], f_venues: set[str]) -> tuple[set[str], list[LiquidationEvent]]:
        liq_now: set[str] = set()
        liq_evs: list[LiquidationEvent] = []
        def _do_liq(c: str) -> None:
            cl, lpx = last_mark[c][4], last_mark[c][4]
            l_side, l_qty = ("SELL" if pos[c].qty > 0 else "BUY"), float(abs(pos[c].qty))
            cleared = tuple(sorted(g for g, q in group_pos[c].items() if g is not None and abs(q) > _QTY_EPS))
            if use_l2:
                fq, lpx, _ = l2.sweep(c, l_side, l_qty, commit=True, allow_partial=False)
                if fq + 1e-12 < l_qty: raise BacktestBackendError(f"Insufficient L2 depth to liquidate {c}")
            fid, fv, lf = _apply(c, -pos[c].qty, lpx, cl, ts_ns, cur_s, liq=True, s_comm=s_comm, s_slip=s_slip, s_fill=s_fill)
            group_pos[c].clear(); liq_now.add(c)
            liq_evs.append(LiquidationEvent(ts_ns, cur_s, c, meta[c]["venue"], l_side, l_qty, lpx, fv, lf, fid, cleared))
        if cfg.margin_mode == "isolated":
            for cid in cids:
                if (cid in active or cid in f_cids) and pos[cid].qty != 0 and cid in last_mark and pos[cid].iso_margin + float(pos[cid].qty) * (_adv(cid, active) - pos[cid].avg_entry) * meta[cid]["mult"] < abs(float(pos[cid].qty)) * _adv(cid, active) * meta[cid]["mult"] * meta[cid]["mmr"]:
                    _do_liq(cid)
        else:
            for v in venues:
                ov = [c for c in cids if meta[c]["venue"] == v and pos[c].qty != 0]
                if ov and (any(c in active for c in ov) or v in f_venues) and all(c in last_mark for c in ov) and wallet[v] + math.fsum(float(pos[c].qty) * (_adv(c, active) - pos[c].avg_entry) * meta[c]["mult"] for c in ov) < math.fsum(abs(float(pos[c].qty)) * _adv(c, active) * meta[c]["mult"] * meta[c]["mmr"] for c in ov):
                    for c in ov: _do_liq(c)
                    if wallet[v] <= 0.0: bankrupted.add(v)
        return liq_now, liq_evs
    def _clip_margin(
        cid: str, side: str, eff_delta: Decimal, ref_px: float, px: float, ts_ns: int, *,
        pre_tob: Mapping[str, tuple[float | None, float | None]] | None = None, limit_price: float | None = None,
    ) -> tuple[Decimal, float, float]:
        old_q, m, v = pos[cid].qty, meta[cid], meta[cid]["venue"]
        is_close = old_q != 0 and old_q * eff_delta < 0 and abs(eff_delta) <= abs(old_q)
        if is_close:
            return eff_delta, px, ref_px
        sign, step_d = (Decimal("1") if eff_delta > 0 else Decimal("-1")), Decimal(str(m["qty_step"]))
        is_flip = old_q != 0 and old_q * (old_q + eff_delta) < 0
        close_q, max_open = (abs(old_q) if is_flip else Decimal("0")), (abs(old_q + eff_delta) if (old_q == 0 or is_flip) else abs(eff_delta))
        if cfg.margin_mode == "isolated":
            base_free, val_c = wallet[v] - math.fsum(pos[c].iso_margin for c in cids if meta[c]["venue"] == v and (not is_flip or c != cid)), 0.0
        else:
            vm = {c: _px_at(c, ts_ns, pre_tob) for c in cids if meta[c]["venue"] == v and pos[c].qty != 0}
            if use_l2:
                assert l2 is not None
                b_c, a_c = pre_tob[cid] if (pre_tob is not None and cid in pre_tob) else l2.top_of_book(cid)
                val_c = vm[cid] if cid in vm else (last_mark[cid][4] if cid in last_mark else (0.5 * (b_c + a_c) if (b_c is not None and a_c is not None) else ref_px))
            else:
                val_c = 0.0
            base_free = wallet[v] + math.fsum(float(pos[c].qty) * (vm[c] - pos[c].avg_entry) * meta[c]["mult"] for c in vm if (not is_flip or c != cid)) - math.fsum(abs(float(pos[c].qty)) * vm[c] * meta[c]["mult"] * meta[c]["imr"] for c in vm if (not is_flip or c != cid))
        def _eval_open(oq: Decimal) -> tuple[bool, float, float]:
            tq = close_q + oq
            if tq <= _QTY_EPS: return True, ref_px, ref_px
            if use_l2:
                assert l2 is not None
                sfq, evwap, rpx = l2.sweep(cid, side, float(tq), commit=False, allow_partial=False, limit_price=limit_price)
                if sfq + 1e-12 < float(tq) or evwap <= 0.0: return False, 0.0, 0.0
                epx = _apply_slip(evwap, cid, side)
            else: epx, rpx = px, ref_px
            avail_f = base_free + (((1.0 if old_q > 0 else -1.0) * float(close_q) * (epx - pos[cid].avg_entry) * m["mult"] - _fee(cid, float(close_q), epx, True)) if is_flip else 0.0)
            open_fee = _fee(cid, float(oq), epx, False)
            im_ok = float(oq) * epx * m["mult"] * m["imr"] + open_fee <= max(0.0, avail_f) + 1e-12
            if im_ok and use_l2 and cfg.margin_mode == "cross" and oq > _QTY_EPS:
                im_ok = avail_f + float(sign) * float(oq) * (val_c - epx) * m["mult"] - float(oq) * val_c * m["mult"] * m["imr"] - open_fee >= -1e-12
            return im_ok, epx, rpx
        ok, px, ref_px = _eval_open(max_open)
        if not ok:
            diag["margin_clipped_events"] += 1
            lo, hi = 0, int((max_open / step_d).to_integral_value(rounding=ROUND_FLOOR))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _eval_open(step_d * mid)[0]: lo = mid
                else: hi = mid - 1
            ok, px, ref_px = _eval_open(step_d * lo)
            eff_delta = (close_q + (step_d * lo if ok else Decimal("0"))) * sign
        return eff_delta, px, ref_px

    def _run_sigs(cur_s: str, ts_ns: int, sigs: Mapping[str, tuple[float, str | None, str | None]], liq_now: set[str]) -> None:
        b_lookup, plan = (bars_by_end if use_close_px else bars_map), []
        pre_tob = {c: l2.top_of_book(c) for c in cids} if use_l2 else {}
        def _raw_target(tw: float, eq_v: float, rpx: float, m: Mapping[str, Any], cur_q: Decimal, v: str) -> Decimal:
            if cfg.margin_mode == "isolated" and eq_v <= 0.0:
                return cur_q if (tw != 0.0 and cur_q != 0 and (tw > 0.0) == (cur_q > 0)) else Decimal("0")
            if v in bankrupted or eq_v <= 0.0: return Decimal("0")
            return (to_decimal(tw) * to_decimal(eq_v) * to_decimal(cfg.leverage)) / (to_decimal(rpx) * to_decimal(m["mult"]) * (to_decimal(m["imr"]) if cfg.target_weight_basis == "margin" else Decimal("1")))
        cand_cids = sorted(set(sigs) | {c for c in cids if pos[c].qty != 0 and (pre_tob.get(c, (None, None)) != (None, None) if use_l2 else (c, ts_ns) in b_lookup)})
        for cid in cand_cids:
            if cid in liq_now or (not use_l2 and (bar := b_lookup.get((cid, ts_ns))) is None): continue
            tw, leg, sg = sigs.get(cid, (0.0, None, None)); m, v = meta[cid], meta[cid]["venue"]
            eq_v = _veq(v, {c: _px_at(c, ts_ns, pre_tob) for c in cids if meta[c]["venue"] == v and pos[c].qty != 0})
            if use_l2:
                assert l2 is not None
                bid, ask = pre_tob[cid]
                if not l2.has_snapshot(cid) or (bid is None and ask is None):
                    raise BacktestBackendError(f"Missing visible causal orderbook_l2 for {cid} at {ts_ns}")
                if cfg.l2_reference_price == "mid":
                    if bid is None or ask is None:
                        raise BacktestBackendError(f"Missing two-sided orderbook_l2 for mid reference price on {cid} at {ts_ns}")
                    ref_px = 0.5 * (bid + ask)
                    raw_t = _raw_target(tw, eq_v, ref_px, m, pos[cid].qty, v)
                    qr = quantize_order_qty(raw_t, current_qty=pos[cid].qty, qty_step=m["qty_step"], min_qty=m["min_qty"], min_notional=m["min_notional"], exec_price=ref_px, contract_multiplier=m["mult"])
                    if qr.rejected: diag[f"{qr.reject_reason}_events"] = diag.get(f"{qr.reject_reason}_events", 0) + 1; continue
                    delta = qr.qty - pos[cid].qty
                else:
                    if bid is not None and ask is not None:
                        prelim_delta = _raw_target(tw, eq_v, 0.5 * (bid + ask), m, pos[cid].qty, v) - pos[cid].qty
                    elif cid in last_mark:
                        prelim_delta = _raw_target(tw, eq_v, last_mark[cid][4], m, pos[cid].qty, v) - pos[cid].qty
                    elif pos[cid].qty == 0:
                        prelim_delta = Decimal("0") if (v in bankrupted or eq_v <= 0.0 or tw == 0.0) else (Decimal("1") if tw > 0.0 else Decimal("-1"))
                    else:
                        raise BacktestBackendError(f"Missing causal anchor price (L2 mid or mark) for {cid} at {ts_ns}")
                    if abs(prelim_delta) <= _QTY_EPS: continue
                    dir_px = ask if prelim_delta > 0 else bid
                    if dir_px is None: diag["l2_depth_rejected_events"] += 1; continue
                    ref_px = dir_px
                    raw_t = _raw_target(tw, eq_v, ref_px, m, pos[cid].qty, v)
                    qr = quantize_order_qty(raw_t, current_qty=pos[cid].qty, qty_step=m["qty_step"], min_qty=m["min_qty"], min_notional=m["min_notional"], exec_price=ref_px, contract_multiplier=m["mult"])
                    if qr.rejected: diag[f"{qr.reject_reason}_events"] = diag.get(f"{qr.reject_reason}_events", 0) + 1; continue
                    delta = qr.qty - pos[cid].qty
                    if abs(delta) <= _QTY_EPS or (prelim_delta * delta < 0): continue
            else:
                ref_px = bar[3] if use_close_px else bar[0]
                raw_t = _raw_target(tw, eq_v, ref_px, m, pos[cid].qty, v)
                qr = quantize_order_qty(raw_t, current_qty=pos[cid].qty, qty_step=m["qty_step"], min_qty=m["min_qty"], min_notional=m["min_notional"], exec_price=ref_px, contract_multiplier=m["mult"])
                if qr.rejected: diag[f"{qr.reject_reason}_events"] = diag.get(f"{qr.reject_reason}_events", 0) + 1; continue
                delta = qr.qty - pos[cid].qty
            if abs(delta) > _QTY_EPS:
                plan.append((0 if (pos[cid].qty != 0 and pos[cid].qty * delta < 0 and abs(delta) <= abs(pos[cid].qty)) else 1, cid, delta, ref_px, leg, sg))
        for _, cid, delta, ref_px, leg, sg in sorted(plan, key=lambda x: (x[0], x[1])):
            m, side, eff_delta, v = meta[cid], ("BUY" if delta > 0 else "SELL"), delta, meta[cid]["venue"]
            old_q, sign, step_d = pos[cid].qty, (Decimal("1") if delta > 0 else Decimal("-1")), Decimal(str(m["qty_step"]))
            if use_l2:
                assert l2 is not None
                fq, vwap, ref_px = l2.sweep(cid, side, float(abs(eff_delta)), commit=False, allow_partial=(cfg.l2_insufficient_depth_policy == "partial"), qty_step=m["qty_step"])
                if fq <= 1e-12: diag["l2_depth_rejected_events"] += 1; continue
                eff_delta = quantize_qty_to_step(fq, m["qty_step"], rounding="floor") * sign
                px = _apply_slip(vwap, cid, side)
            else:
                px = _apply_slip(ref_px, cid, side)
            eff_delta, px, ref_px = _clip_margin(cid, side, eff_delta, ref_px, px, ts_ns, pre_tob=pre_tob)
            if abs(eff_delta) <= _QTY_EPS: continue
            final_q = old_q + eff_delta
            if abs(final_q) > _QTY_EPS:
                if float(abs(final_q)) + 1e-12 < m["min_qty"]: diag["below_min_qty_events"] += 1; continue
                if m["min_notional"] > 0.0 and float(abs(final_q)) * px * m["mult"] + 1e-12 < m["min_notional"]: diag["below_min_notional_events"] += 1; continue
            if use_l2:
                assert l2 is not None
                fq, vwap, ref_px = l2.sweep(cid, side, float(abs(eff_delta)), commit=True, allow_partial=False)
                if fq + 1e-12 < float(abs(eff_delta)): diag["l2_depth_rejected_events"] += 1; continue
                px = _apply_slip(vwap, cid, side)
            _apply(cid, eff_delta, px, ref_px, ts_ns, cur_s, leg=leg, sg=sg, s_comm=s_comm, s_slip=s_slip, s_fill=s_fill)
    def _resolve_venue_arg(venue: str | None) -> str:
        if venue is None:
            if len(venues) == 1: return venues[0]
            raise BacktestBackendError("venue is required in multi-venue mode")
        v_s = str(venue).strip()
        if v_s not in wallet: raise BacktestBackendError(f"Unknown venue: {venue!r}")
        return v_s

    def _free_margin_at(venue: str | None, ts_ns: int) -> float:
        v = _resolve_venue_arg(venue)
        if cfg.margin_mode == "isolated":
            return float(wallet[v] - math.fsum(pos[c].iso_margin for c in cids if meta[c]["venue"] == v))
        ov = [c for c in cids if meta[c]["venue"] == v and pos[c].qty != 0]
        vm = {c: _px_at(c, ts_ns) for c in ov}
        return float(wallet[v] + math.fsum(float(pos[c].qty) * (vm[c] - pos[c].avg_entry) * meta[c]["mult"] for c in ov) - math.fsum(abs(float(pos[c].qty)) * vm[c] * meta[c]["mult"] * meta[c]["imr"] for c in ov))

    def _make_ctx(cur_s: str, ts_ns: int, events: tuple[PitEvent, ...], *, allow_orders: bool) -> tuple[PerpContext, Any]:
        active = [True]

        def _require_active() -> None:
            if not active[0]:
                raise BacktestBackendError("Expired PerpContext context cannot be used outside its active callback")

        def _timer(target_ns: int) -> None:
            _require_active()
            if isinstance(target_ns, bool) or not isinstance(target_ns, Integral):
                raise BacktestBackendError(f"schedule_timer requires integer ts_ns, got {target_ns!r}")
            t_i = int(target_ns)
            if t_i <= ts_ns:
                raise BacktestBackendError(f"schedule_timer requires ts_ns ({t_i}) > current ts_ns ({ts_ns})")
            if t_i <= last_end and t_i not in scheduled_ts:
                scheduled_ts.add(t_i); heapq.heappush(ts_heap, t_i)

        def _submit(cid: str, side: str, qty: float, *, leg_id: str | None = None, spread_group_id: str | None = None, reduce_only: bool = False, limit_price: float | None = None) -> OrderResult:
            _require_active()
            if not allow_orders: return OrderResult(0.0, 0.0, 0.0, None, "session_closed")
            c = str(cid).strip()
            if c not in meta: return OrderResult(0.0, 0.0, 0.0, None, "unknown_instrument")
            side_u = str(side).strip().upper()
            if side_u not in ("BUY", "SELL"): return OrderResult(0.0, 0.0, 0.0, None, "invalid_side")
            if isinstance(qty, bool) or not isinstance(qty, Real) or not math.isfinite(float(qty)) or float(qty) <= 0.0:
                return OrderResult(0.0, 0.0, 0.0, None, "invalid_qty")
            lim: float | None = None
            if limit_price is not None:
                if isinstance(limit_price, bool) or not isinstance(limit_price, Real) or not math.isfinite(float(limit_price)) or float(limit_price) <= 0.0:
                    return OrderResult(0.0, 0.0, 0.0, None, "invalid_limit_price")
                lim = float(limit_price)
            m, v = meta[c], meta[c]["venue"]
            req_q = quantize_qty_to_step(float(qty), m["qty_step"], rounding="floor")
            if req_q <= _QTY_EPS: diag["step_rounded_to_zero_events"] += 1; return OrderResult(0.0, 0.0, 0.0, None, "step_rounded_to_zero")
            sign = Decimal("1") if side_u == "BUY" else Decimal("-1")
            delta = req_q * sign
            leg_s = str(leg_id).strip() if leg_id is not None and str(leg_id).strip() else None
            sg_s = str(spread_group_id).strip() if spread_group_id is not None and str(spread_group_id).strip() else None
            old_q, grp_map = pos[c].qty, group_pos[c]
            grp_q = grp_map.get(sg_s, Decimal("0"))
            other_qs = [q for g, q in grp_map.items() if g != sg_s and abs(q) > _QTY_EPS]
            if reduce_only:
                if old_q == 0 or old_q * delta > 0 or grp_q == 0 or grp_q * delta > 0:
                    return OrderResult(0.0, 0.0, 0.0, None, "reduce_only_rejected")
                max_red = quantize_qty_to_step(min(abs(old_q), abs(grp_q)), m["qty_step"], rounding="floor")
                if max_red <= _QTY_EPS: return OrderResult(0.0, 0.0, 0.0, None, "reduce_only_rejected")
                if abs(delta) > max_red: delta = max_red * sign
            else:
                new_gq = grp_q + delta
                if other_qs and abs(new_gq) > _QTY_EPS and (other_qs[0] * new_gq < 0):
                    return OrderResult(0.0, 0.0, 0.0, None, "opposite_direction_shared_position")
            is_close_req = old_q != 0 and old_q * delta < 0 and abs(delta) <= abs(old_q)
            if v in bankrupted and not is_close_req:
                return OrderResult(0.0, 0.0, 0.0, None, "venue_bankrupted")
            if use_l2:
                assert l2 is not None
                if not l2.has_snapshot(c): diag["l2_depth_rejected_events"] += 1; return OrderResult(0.0, 0.0, 0.0, None, "l2_depth_rejected")
                allow_p = (lim is not None) or (cfg.l2_insufficient_depth_policy == "partial")
                fq, vwap, ref_px = l2.sweep(c, side_u, float(abs(delta)), commit=False, allow_partial=allow_p, qty_step=m["qty_step"], limit_price=lim)
                if fq <= 1e-12:
                    diag["l2_depth_rejected_events"] += 1
                    has_unlim = lim is not None and l2.sweep(c, side_u, float(abs(delta)), commit=False, allow_partial=True, qty_step=m["qty_step"])[0] > 1e-12
                    return OrderResult(0.0, 0.0, 0.0, None, "limit_price_no_fill" if has_unlim else "l2_depth_rejected")
                eff_delta = quantize_qty_to_step(fq, m["qty_step"], rounding="floor") * sign
                px = _apply_slip(vwap, c, side_u)
            else:
                bar = (bars_by_end if use_close_px else bars_map).get((c, ts_ns))
                if bar is None: return OrderResult(0.0, 0.0, 0.0, None, "missing_bar")
                ref_px = bar[3] if use_close_px else bar[0]
                if lim is not None and ((side_u == "BUY" and ref_px > lim) or (side_u == "SELL" and ref_px < lim)):
                    return OrderResult(0.0, 0.0, 0.0, None, "limit_price_no_fill")
                eff_delta, px = delta, _apply_slip(ref_px, c, side_u)
            eff_delta, px, ref_px = _clip_margin(c, side_u, eff_delta, ref_px, px, ts_ns, limit_price=lim)
            if abs(eff_delta) <= _QTY_EPS: return OrderResult(0.0, 0.0, 0.0, None, "insufficient_margin")
            is_close = old_q != 0 and old_q * eff_delta < 0 and abs(eff_delta) <= abs(old_q)
            final_q, new_gq = old_q + eff_delta, grp_q + eff_delta
            if not (is_close and (abs(final_q) <= _QTY_EPS or abs(new_gq) <= _QTY_EPS)):
                chk_q = abs(final_q) if (old_q != 0 and old_q * final_q < 0) else abs(eff_delta)
                if float(chk_q) + 1e-12 < m["min_qty"]: diag["below_min_qty_events"] += 1; return OrderResult(0.0, 0.0, 0.0, None, "below_min_qty")
                if m["min_notional"] > 0.0 and float(chk_q) * px * m["mult"] + 1e-12 < m["min_notional"]: diag["below_min_notional_events"] += 1; return OrderResult(0.0, 0.0, 0.0, None, "below_min_notional")
            if use_l2:
                assert l2 is not None
                fq, vwap, ref_px = l2.sweep(c, side_u, float(abs(eff_delta)), commit=True, allow_partial=False, limit_price=lim)
                if fq + 1e-12 < float(abs(eff_delta)): diag["l2_depth_rejected_events"] += 1; return OrderResult(0.0, 0.0, 0.0, None, "l2_depth_rejected")
                px = _apply_slip(vwap, c, side_u)
            fid, fv, _ = _apply(c, eff_delta, px, ref_px, ts_ns, cur_s, leg=leg_s, sg=sg_s, s_comm=s_comm, s_slip=s_slip, s_fill=s_fill)
            if abs(new_gq) <= _QTY_EPS: grp_map.pop(sg_s, None)
            else: grp_map[sg_s] = new_gq
            return OrderResult(float(abs(eff_delta)), px, fv, fid, None)

        def _pos_view(cid: str) -> PositionView:
            _require_active()
            c = str(cid).strip()
            if c not in meta: raise KeyError(f"Unknown instrument {cid!r}")
            p = pos[c]
            named = sorted((g, float(q)) for g, q in group_pos[c].items() if g is not None and abs(q) > _QTY_EPS)
            return PositionView(c, float(p.qty), float(p.avg_entry), float(p.iso_margin), int(p.opened_ns), MappingProxyType(dict(named)))

        def _spec_view(cid: str) -> InstrumentView:
            _require_active()
            c = str(cid).strip()
            if c not in inst_views: raise KeyError(f"Unknown instrument {cid!r}")
            return inst_views[c]

        def _wallet_view(v: str | None = None) -> float:
            _require_active()
            return wallet[_resolve_venue_arg(v)]

        def _fm_view(v: str | None = None) -> float:
            _require_active()
            return _free_margin_at(v, ts_ns)

        def _tob_view(c: str) -> tuple[float | None, float | None]:
            _require_active()
            return l2.top_of_book(str(c).strip()) if (l2 is not None and str(c).strip() in meta) else (None, None)

        def _mark_view(c: str) -> float | None:
            _require_active()
            return float(last_mark[str(c).strip()][4]) if str(c).strip() in last_mark else None

        ctx_obj = PerpContext(
            ts_ns=ts_ns, session_date=cur_s, initial_capital=cfg.initial_capital, venue_capitals=init_venue_caps, events=events,
            wallet_fn=_wallet_view, free_margin_fn=_fm_view, position_fn=_pos_view, spec_fn=_spec_view,
            tob_fn=_tob_view, mark_fn=_mark_view, timer_fn=_timer, submit_fn=_submit,
        )
        return ctx_obj, lambda: active.__setitem__(0, False)

    def _schedule_next_l2() -> None:
        if strategy is not None and l2 is not None:
            nxt = l2.next_avail_ns()
            if nxt is not None and first_start <= nxt < last_end and nxt not in scheduled_ts:
                scheduled_ts.add(nxt); heapq.heappush(ts_heap, nxt)

    scheduled_ts = {*mark_ev, *fund_ev, *sig_ev, *(eb for _, eb in sess_bounds.values()), *pit_ev}
    ts_heap = sorted(scheduled_ts)
    heapq.heapify(ts_heap)
    if strategy is not None and l2 is not None:
        l2.advance_to(first_start - 1)
        _schedule_next_l2()
    while ts_heap:
        ts_ns = heapq.heappop(ts_heap)
        if ts_ns > last_end or sess_idx >= len(sessions): break
        m_up, liq_evs_prev = mark_ev.get(ts_ns, []), []
        if sess_bounds[sessions[sess_idx]][1] == ts_ns:  # Prefix-invariant session D close-out before D+1 open
            if l2 is not None: l2.advance_to(ts_ns - 1)
            cur_s = sessions[sess_idx]
            fresh_prev = _apply_marks([r for r in m_up if r[1] < ts_ns], sess_bounds[cur_s][0])
            liq_prev, liq_evs_prev = _run_liq(cur_s, ts_ns, fresh_prev, set(), set()) if fresh_prev else (set(), [])
            if strategy is None and use_close_px and (sigs := sig_ev.get(ts_ns)): _run_sigs(cur_s, ts_ns, sigs, liq_prev)
            _close_session()
            if sess_idx >= len(sessions) or ts_ns < sess_bounds[sessions[sess_idx]][0]:
                if strategy is not None and liq_evs_prev:
                    ctx_closed, deactivate_closed = _make_ctx(cur_s, ts_ns, (), allow_orders=False)
                    try:
                        for lev in liq_evs_prev: strategy.on_liquidation(ctx_closed, lev)
                    finally:
                        deactivate_closed()
                if sess_idx < len(sessions) and l2 is not None:
                    l2.advance_to(ts_ns)
                    _schedule_next_l2()
                continue
            m_up = [r for r in m_up if r[1] >= ts_ns]
        if l2 is not None:
            l2.advance_to(ts_ns)
            _schedule_next_l2()
        cur_s = sessions[sess_idx]
        fresh, f_cids, f_venues = _apply_marks(m_up, sess_bounds[cur_s][0]), set(), set()
        for cid, rate in sorted(fund_ev.get(ts_ns, {}).items()):  # Phase 1: Funding before MMR & same-ns orders
            if pos[cid].qty == 0: continue
            if cid not in last_mark: raise BacktestBackendError(f"Missing causal mark price for funding {cid} at {ts_ns}")
            m = meta[cid]; amt = -float(pos[cid].qty) * last_mark[cid][4] * m["mult"] * rate; wallet[m["venue"]] += amt
            if cfg.margin_mode == "isolated": pos[cid].iso_margin += amt
            cf_seq += 1; f_cids.add(cid); f_venues.add(m["venue"])
            cf_rows.append({"cashflow_id": f"cf-fund-{cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "session_date": cur_s, "instrument_id": cid, "venue": m["venue"], "kind": "funding", "amount": amt, "currency": base_ccy, "fx_rate_to_base": 1.0})
        liq_now, liq_evs_now = _run_liq(cur_s, ts_ns, fresh, f_cids, f_venues) if (fresh or f_cids) else (set(), [])
        if strategy is not None:
            in_sess = sess_bounds[cur_s][0] <= ts_ns < sess_bounds[cur_s][1]
            for lev in (*liq_evs_prev, *liq_evs_now):
                ctx_l, deact_l = _make_ctx(cur_s, ts_ns, (), allow_orders=in_sess)
                try: strategy.on_liquidation(ctx_l, lev)
                finally: deact_l()
            if in_sess:
                ctx_s, deact_s = _make_ctx(cur_s, ts_ns, pit_ev.get(ts_ns, ()), allow_orders=True)
                try: strategy.on_step(ctx_s)
                finally: deact_s()
        elif (sigs := sig_ev.get(ts_ns)) and not (use_close_px and ts_ns == sess_bounds[cur_s][0]):
            _run_sigs(cur_s, ts_ns, sigs, liq_now)
    if l2 is not None: l2.validate_remaining()
    _tbl = lambda rows, name: pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS[name]) if rows else pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS[name]}, schema=TABLE_SCHEMAS[name])
    out_dir = write_execution_record(
        record_dir, fills=_tbl(fills_rows, "fills"), daily_positions=_tbl(dp_rows, "daily_positions"), equity=_tbl(eq_rows, "equity"),
        costs=_tbl(cost_rows, "costs"), cashflows=_tbl(cf_rows, "cashflows"), bundle_hash=bundle_hash, signal_file_sha256=signal_file_sha256,
        snapshot_manifest_sha256=snapshot_manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version=ENGINE_VERSION,
        backend_config_sha256=backend_config_sha256, strategy_source_sha256=strategy_source_sha256,
        strategy_params_sha256=strategy_params_sha256, periods_per_year=float(calendar_annual_sessions(cal)), calendar_id=cal.calendar_id,
    )
    if diagnostics_path is not None: write_json(Path(diagnostics_path), diag)
    return CryptoPerpRunResult(out_dir, Path(diagnostics_path) if diagnostics_path is not None else None, diag, {v: _veq(v, {c: last_mark[c][4] for c in cids if pos[c].qty != 0}) for v in venues})
