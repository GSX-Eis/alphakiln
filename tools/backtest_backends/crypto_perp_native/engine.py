"""Deterministic USDT-margined linear perpetual backtest engine."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
import json, math
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

from targets._contracts.manifest import verify_deploy_manifest
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from tools.backtest_backends.registry import BacktestBackendError
from tools.backtest_backends.snapshot import (
    BacktestSnapshotResult, SNAPSHOT_ROLE_BARS, SNAPSHOT_ROLE_FUNDING_RATES,
    SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, SNAPSHOT_ROLE_ORDERBOOK_L2,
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


def run_crypto_perp_backtest(
    *, record_dir: str | Path, snapshot_dir: str | Path | BacktestSnapshotResult, signal_pack: str | Path,
    slot: Any, contract_specs: Mapping[str, Any], rules: ExecutionRuleSet | None = None,
    config: CryptoPerpConfig | None = None, bundle_hash: str, signal_file_sha256: str,
    snapshot_manifest_sha256: str, backend_config_sha256: str, diagnostics_path: str | Path | None = None,
) -> CryptoPerpRunResult:
    """Run deterministic linear-perpetual simulation and write 5-table execution_record.v2."""
    from tools.backtest_backends.importer import (
        L2OrderbookStream, normalize_slippage_overrides, resolve_effective_slippage,
    )
    cfg = config or CryptoPerpConfig()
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
    l2 = L2OrderbookStream(snap_path / by_role[SNAPSHOT_ROLE_ORDERBOOK_L2][0][1]["relpath"], err_cls=BacktestBackendError) if use_l2 else None
    pos, last_mark, bankrupted = {c: _Pos() for c in cids}, {}, set()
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
    def _apply(cid: str, delta: Decimal, px: float, ref_px: float, ts_ns: int, s_str: str, *, liq: bool = False, leg: str | None = None, sg: str | None = None, s_comm: list[float], s_slip: list[float], s_fill: set[str]) -> None:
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
        fills_rows.append({"fill_id": f"{'liq-close-' if liq else 'f-'}{fill_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "instrument_id": cid, "side": "BUY" if delta > 0 else "SELL", "qty": abs(float(delta)), "price": px, "multiplier": mult, "fee": fv, "leg_id": leg, "spread_group_id": sg})
        if liq:
            lf = abs(float(delta)) * px * mult * cfg.liquidation_fee_rate; wallet[v] -= lf; cf_seq += 1; diag["liquidation_count"] += 1
            cf_rows.append({"cashflow_id": f"cf-liq-{cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "session_date": s_str, "instrument_id": cid, "venue": v, "kind": "liquidation", "amount": -lf, "currency": base_ccy, "fx_rate_to_base": 1.0})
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
    def _run_liq(cur_s: str, ts_ns: int, active: set[str], f_cids: set[str], f_venues: set[str]) -> set[str]:
        liq_now: set[str] = set()
        def _do_liq(c: str) -> None:
            cl, lpx = last_mark[c][4], last_mark[c][4]
            if use_l2:
                fq, lpx, _ = l2.sweep(c, "SELL" if pos[c].qty > 0 else "BUY", float(abs(pos[c].qty)), commit=True, allow_partial=False)
                if fq + 1e-12 < float(abs(pos[c].qty)): raise BacktestBackendError(f"Insufficient L2 depth to liquidate {c}")
            _apply(c, -pos[c].qty, lpx, cl, ts_ns, cur_s, liq=True, s_comm=s_comm, s_slip=s_slip, s_fill=s_fill); liq_now.add(c)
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
        return liq_now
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
            is_close, is_flip = (old_q != 0 and old_q * eff_delta < 0 and abs(eff_delta) <= abs(old_q)), (old_q != 0 and old_q * (old_q + eff_delta) < 0)
            if not is_close:
                close_q, max_open = (abs(old_q) if is_flip else Decimal("0")), (abs(old_q + eff_delta) if (old_q == 0 or is_flip) else abs(eff_delta))
                if cfg.margin_mode == "isolated":
                    base_free = wallet[v] - math.fsum(pos[c].iso_margin for c in cids if meta[c]["venue"] == v and (not is_flip or c != cid))
                    val_c = 0.0
                else:
                    vm = {c: _px_at(c, ts_ns, pre_tob) for c in cids if meta[c]["venue"] == v and pos[c].qty != 0}
                    val_c = (vm[cid] if cid in vm else _px_at(cid, ts_ns, pre_tob)) if use_l2 else 0.0
                    base_free = wallet[v] + math.fsum(float(pos[c].qty) * (vm[c] - pos[c].avg_entry) * meta[c]["mult"] for c in vm if (not is_flip or c != cid)) - math.fsum(abs(float(pos[c].qty)) * vm[c] * meta[c]["mult"] * meta[c]["imr"] for c in vm if (not is_flip or c != cid))
                def _eval_open(oq: Decimal) -> tuple[bool, float, float]:
                    tq = close_q + oq
                    if tq <= _QTY_EPS: return True, ref_px, ref_px
                    if use_l2:
                        assert l2 is not None
                        sfq, evwap, rpx = l2.sweep(cid, side, float(tq), commit=False, allow_partial=False)
                        if sfq + 1e-12 < float(tq) or evwap <= 0.0: return False, 0.0, 0.0
                        epx = _apply_slip(evwap, cid, side)
                    else: epx, rpx = px, ref_px
                    avail_f = base_free + (((1.0 if old_q > 0 else -1.0) * float(close_q) * (epx - pos[cid].avg_entry) * m["mult"] - _fee(cid, float(close_q), epx, True)) if is_flip else 0.0)
                    open_fee = _fee(cid, float(oq), epx, False)
                    im_ok = float(oq) * epx * m["mult"] * m["imr"] + open_fee <= max(0.0, avail_f) + 1e-12
                    if im_ok and use_l2 and cfg.margin_mode == "cross" and oq > _QTY_EPS:
                        post_avail = avail_f + float(sign) * float(oq) * (val_c - epx) * m["mult"] - float(oq) * val_c * m["mult"] * m["imr"] - open_fee
                        im_ok = post_avail >= -1e-12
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
    for ts_ns in sorted({*mark_ev, *fund_ev, *sig_ev, *(eb for _, eb in sess_bounds.values())}):
        if ts_ns > last_end or sess_idx >= len(sessions): break
        if l2 is not None: l2.advance_to(ts_ns)
        m_up = mark_ev.get(ts_ns, [])
        if sess_bounds[sessions[sess_idx]][1] == ts_ns:  # Prefix-invariant session D close-out before D+1 open
            cur_s = sessions[sess_idx]
            fresh_prev = _apply_marks([r for r in m_up if r[1] < ts_ns], sess_bounds[cur_s][0])
            liq_prev = _run_liq(cur_s, ts_ns, fresh_prev, set(), set()) if fresh_prev else set()
            if use_close_px and (sigs := sig_ev.get(ts_ns)): _run_sigs(cur_s, ts_ns, sigs, liq_prev)
            _close_session()
            if sess_idx >= len(sessions) or ts_ns < sess_bounds[sessions[sess_idx]][0]: continue
            m_up = [r for r in m_up if r[1] >= ts_ns]
        cur_s = sessions[sess_idx]
        fresh, f_cids, f_venues = _apply_marks(m_up, sess_bounds[cur_s][0]), set(), set()
        for cid, rate in sorted(fund_ev.get(ts_ns, {}).items()):  # Phase 1: Funding before MMR & same-ns orders
            if pos[cid].qty == 0: continue
            if cid not in last_mark: raise BacktestBackendError(f"Missing causal mark price for funding {cid} at {ts_ns}")
            m = meta[cid]; amt = -float(pos[cid].qty) * last_mark[cid][4] * m["mult"] * rate; wallet[m["venue"]] += amt
            if cfg.margin_mode == "isolated": pos[cid].iso_margin += amt
            cf_seq += 1; f_cids.add(cid); f_venues.add(m["venue"])
            cf_rows.append({"cashflow_id": f"cf-fund-{cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "session_date": cur_s, "instrument_id": cid, "venue": m["venue"], "kind": "funding", "amount": amt, "currency": base_ccy, "fx_rate_to_base": 1.0})
        liq_now = _run_liq(cur_s, ts_ns, fresh, f_cids, f_venues) if (fresh or f_cids) else set()
        if (sigs := sig_ev.get(ts_ns)) and not (use_close_px and ts_ns == sess_bounds[cur_s][0]): _run_sigs(cur_s, ts_ns, sigs, liq_now)
    if l2 is not None: l2.validate_remaining()
    _tbl = lambda rows, name: pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS[name]) if rows else pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS[name]}, schema=TABLE_SCHEMAS[name])
    out_dir = write_execution_record(
        record_dir, fills=_tbl(fills_rows, "fills"), daily_positions=_tbl(dp_rows, "daily_positions"), equity=_tbl(eq_rows, "equity"),
        costs=_tbl(cost_rows, "costs"), cashflows=_tbl(cf_rows, "cashflows"), bundle_hash=bundle_hash, signal_file_sha256=signal_file_sha256,
        snapshot_manifest_sha256=snapshot_manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version=ENGINE_VERSION,
        backend_config_sha256=backend_config_sha256, periods_per_year=float(calendar_annual_sessions(cal)), calendar_id=cal.calendar_id,
    )
    if diagnostics_path is not None: write_json(Path(diagnostics_path), diag)
    return CryptoPerpRunResult(out_dir, Path(diagnostics_path) if diagnostics_path is not None else None, diag, {v: _veq(v, {c: last_mark[c][4] for c in cids if pos[c].qty != 0}) for v in venues})
