"""Deterministic USDT-margined linear perpetual backtest engine (<=350 lines)."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
import json, math
from numbers import Integral, Real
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
from utils.contracts.execution_rules import ExecutionRuleSet
from utils.local_outputs import write_json
from utils.session_calendar import calendar_annual_sessions
from utils.slots.contracts import (
    UNSUPPORTED_INSTRUMENT_KINDS, UNSUPPORTED_PNL_MODELS, quantize_order_qty, quantize_qty_to_step,
)

ENGINE_VERSION, _QTY_EPS = "0.1.0", Decimal("1e-12")
_MARK_OHLC = frozenset({"open", "high", "low", "mark_open", "mark_high", "mark_low"})
_WIDE_L2, _LONG_L2 = frozenset({"bid_prices", "bid_sizes", "ask_prices", "ask_sizes"}), frozenset({"side", "price", "size"})


@dataclass(frozen=True)
class CryptoPerpConfig:
    initial_capital: float = 1_000_000.0; margin_mode: Literal["isolated", "cross"] = "isolated"
    leverage: float = 1.0; target_weight_basis: Literal["notional", "margin"] = "notional"
    fee_rate: float = 0.0; slippage_rate: float = 0.0; liquidation_fee_rate: float = 0.005
    l2_insufficient_depth_policy: Literal["partial", "reject"] = "partial"
    venue_capitals: Mapping[str, float] | None = None
    default_margin_rate: float = 0.1; default_maintenance_margin_rate: float = 0.05


@dataclass(frozen=True)
class CryptoPerpRunResult:
    record_dir: Path; diagnostics_path: Path | None; diagnostics: dict[str, int]
    venue_equities: dict[str, float]; backend_version: str = ENGINE_VERSION


@dataclass
class _Pos:
    qty: Decimal = Decimal("0"); avg_entry: float = 0.0; iso_margin: float = 0.0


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


def _int_req(raw: Any, label: str, min_val: int | None = None) -> int:
    if raw is None or pd.isna(raw) or isinstance(raw, bool) or not isinstance(raw, Integral) or (min_val is not None and int(raw) < min_val):
        raise BacktestBackendError(f"{label}: invalid integer {raw!r}")
    return int(raw)


class _L2StreamReader:
    """Bounded-memory streaming L2 cursor holding only the latest book per instrument."""

    def __init__(self, path: Path) -> None:
        self._pf = pq.ParquetFile(path); cols = set(self._pf.schema_arrow.names)
        self._seq_col = next((c for c in ("sequence", "seq", "update_id") if c in cols), None)
        self._wide, self._has_lvl = _WIDE_L2.issubset(cols), "level" in cols
        if not {"instrument_id", "timestamp_utc"}.issubset(cols) or self._seq_col is None or not (self._wide or _LONG_L2.issubset(cols)):
            raise BacktestBackendError("orderbook_l2 missing required columns")
        self._it = self._iter_books(); self._pending = next(self._it, None); self._latest: dict[str, tuple[int, int, Any, Any]] = {}

    def _iter_books(self) -> Iterator[tuple[str, int, int, tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]]:
        active: dict[str, list[Any]] = {}
        for batch in self._pf.iter_batches(batch_size=1024):
            if (df := batch.to_pandas()).empty: continue
            ts_arr = _ts_ns(df["timestamp_utc"], "orderbook_l2.timestamp_utc")
            for i in range(len(df)):
                inst, ts_ns, seq = str(df["instrument_id"].iat[i]).strip(), int(ts_arr[i]), _int_req(df[self._seq_col].iat[i], "orderbook_l2.sequence")
                if self._wide:
                    bp, bs, ap, asz = (df[c].iat[i] for c in ("bid_prices", "bid_sizes", "ask_prices", "ask_sizes"))
                    if not all(isinstance(x, (list, tuple, np.ndarray)) for x in (bp, bs, ap, asz)) or len(bp) != len(bs) or len(ap) != len(asz):
                        raise BacktestBackendError(f"orderbook_l2 {inst}: malformed wide arrays")
                    yield (inst, ts_ns, seq, tuple(sorted(((_fin(p, "bid_p", pos=True), _fin(s, "bid_s", nonneg=True)) for p, s in zip(bp, bs)), reverse=True)),
                           tuple(sorted((_fin(p, "ask_p", pos=True), _fin(s, "ask_s", nonneg=True)) for p, s in zip(ap, asz))))
                    continue
                if (side := str(df["side"].iat[i]).strip().lower()) not in ("bid", "ask"): raise BacktestBackendError(f"orderbook_l2 {inst}: invalid side {side!r}")
                px, sz = _fin(df["price"].iat[i], "l2.price", pos=True), _fin(df["size"].iat[i], "l2.size", nonneg=True)
                for old_i in sorted(k for k, v in active.items() if v[0] < ts_ns):
                    oc = active.pop(old_i)
                    yield (old_i, oc[0], oc[1], tuple(sorted(oc[2], reverse=True)), tuple(sorted(oc[3])))
                if (cur := active.get(inst)) is not None and cur[0] != ts_ns:
                    yield (inst, cur[0], cur[1], tuple(sorted(cur[2], reverse=True)), tuple(sorted(cur[3])))
                    cur = active.pop(inst) and None
                if cur is None: active[inst] = cur = [ts_ns, seq, [], [], set()]
                elif cur[1] != seq: raise BacktestBackendError(f"orderbook_l2 {inst}: conflicting sequence at {ts_ns}")
                if self._has_lvl:
                    if (lk := (side, _int_req(df["level"].iat[i], "orderbook_l2.level", 0))) in cur[4]: raise BacktestBackendError(f"orderbook_l2 {inst}: duplicate level {lk}")
                    cur[4].add(lk)
                (cur[2] if side == "bid" else cur[3]).append((px, sz))
        for inst in sorted(active):
            cur = active[inst]; yield (inst, cur[0], cur[1], tuple(sorted(cur[2], reverse=True)), tuple(sorted(cur[3])))

    def advance_to(self, ts_ns: int) -> None:
        while self._pending is not None and self._pending[1] <= ts_ns:
            inst, b_ts, seq, bids, asks = self._pending
            if (prev := self._latest.get(inst)) is not None and (b_ts <= prev[0] or seq != prev[1] + 1):
                raise BacktestBackendError(f"orderbook_l2 {inst}: out-of-order ts or sequence gap")
            self._latest[inst], self._pending = (b_ts, seq, bids, asks), next(self._it, None)

    def sweep(self, inst: str, side: str, qty: Decimal, *, m: Mapping[str, Any], policy: str, is_close: bool) -> tuple[Decimal, float, float]:
        if (book := self._latest.get(inst)) is None: raise BacktestBackendError(f"No causal orderbook_l2 snapshot for {inst}")
        levels = [lv for lv in (book[3] if side == "BUY" else book[2]) if lv[1] > 0.0]
        if not levels: return Decimal("0"), 0.0, 0.0
        avail, fill_q = math.fsum(sz for _, sz in levels), qty
        if float(qty) > avail + 1e-12:
            if policy == "reject": return Decimal("0"), 0.0, levels[0][0]
            fill_q = quantize_qty_to_step(avail, m["qty_step"], rounding="floor")
            if fill_q <= 0 or (not is_close and (float(fill_q) < m["min_qty"] or (m["min_notional"] > 0.0 and float(fill_q) * levels[0][0] * m["mult"] < m["min_notional"]))):
                return Decimal("0"), 0.0, levels[0][0]
        rem, notional = float(fill_q), 0.0
        for px, sz in levels:
            take = min(rem, sz); notional += take * px; rem -= take
            if rem <= 1e-12: break
        return fill_q, notional / float(fill_q), levels[0][0]


def _hour_ok(ts_ns: int, hours: tuple[int, ...] | None) -> bool:
    if hours is None: return True
    ts = pd.Timestamp(ts_ns, unit="ns", tz="UTC")
    return not (ts.minute or ts.second or ts.nanosecond) and any((24 % sh == 0 and ts.hour % sh == 0) or ((ts.hour or 24) == sh) for sh in hours)


def run_crypto_perp_backtest(
    *, record_dir: str | Path, snapshot_dir: str | Path | BacktestSnapshotResult, signal_pack: str | Path,
    slot: Any, contract_specs: Mapping[str, Any], rules: ExecutionRuleSet | None = None,
    config: CryptoPerpConfig | None = None, bundle_hash: str, signal_file_sha256: str,
    snapshot_manifest_sha256: str, backend_config_sha256: str, diagnostics_path: str | Path | None = None,
) -> CryptoPerpRunResult:
    """Run deterministic linear-perpetual simulation and write 5-table execution_record.v2."""
    cfg = config or CryptoPerpConfig()
    if cfg.margin_mode not in ("isolated", "cross") or cfg.l2_insufficient_depth_policy not in ("partial", "reject"):
        raise BacktestBackendError(f"Unsupported crypto_perp_native config: {cfg.margin_mode!r}/{cfg.l2_insufficient_depth_policy!r}")
    for k, pos in (("initial_capital", True), ("leverage", True), ("fee_rate", False), ("slippage_rate", False), ("liquidation_fee_rate", False)):
        _fin(getattr(cfg, k), k, pos=pos, nonneg=not pos)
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
    sess_set = set(sessions)
    sess_bounds = {s: (int(pd.Timestamp(so.segments[0][0]).tz_convert("UTC").value), int(pd.Timestamp(so.segments[-1][1]).tz_convert("UTC").value)) for s in sessions if (so := cal.session_on(s, view)) is not None and so.segments}
    base_ccy = str(getattr(getattr(slot, "market_db_profile", None), "currency", None) or "USDT").strip().upper()
    if rules is not None and (bad_k := (set(rules.defaults) | {v.get("instrument_kind") for v in rules.contracts.values() if isinstance(v, Mapping)}) & UNSUPPORTED_INSTRUMENT_KINDS):
        raise BacktestBackendError(f"crypto_perp_native rejects unsupported instrument_kind: {sorted(bad_k)}")
    meta: dict[str, dict[str, Any]] = {}
    for cid in cids:
        sp = contract_specs.get(cid) or (slot.universe.instrument_spec(cid) if hasattr(getattr(slot, "universe", None), "instrument_spec") else None)
        pnl_m, ikind = getattr(sp, "pnl_model", None) or "linear", getattr(sp, "instrument_kind", None)
        if pnl_m in UNSUPPORTED_PNL_MODELS or ikind in UNSUPPORTED_INSTRUMENT_KINDS or (ikind is not None and ikind != "linear_perp"):
            raise BacktestBackendError(f"crypto_perp_native fail-closed on {cid}: pnl_model={pnl_m!r}, instrument_kind={ikind!r}")
        r = rules.resolve(cid, slot=slot, instrument_kind="linear_perp", product_root=getattr(sp, "product_root", None)) if rules is not None else None
        qs = _fin(getattr(sp, "qty_step", None) or (r.qty_step if r else 1.0), f"{cid}.qty_step", pos=True)
        imr, mmr = _fin(r.margin_rate if r is not None else cfg.default_margin_rate, f"{cid}.imr", pos=True), _fin((r.maintenance_margin_rate if r.maintenance_margin_rate is not None else r.margin_rate) if r is not None else cfg.default_maintenance_margin_rate, f"{cid}.mmr", pos=True)
        if mmr > imr or imr > 1.0: raise BacktestBackendError(f"{cid}: invalid margin rates imr={imr}, mmr={mmr}")
        meta[cid] = dict(venue=str(getattr(sp, "venue", None) or "DEFAULT").strip(), mult=_fin(getattr(sp, "multiplier", None) or getattr(sp, "contract_multiplier", None) or (r.point_value if r and r.point_value else 1.0), f"{cid}.mult", pos=True),
                         qty_step=qs, min_qty=_fin(getattr(sp, "min_qty", None) or (r.min_qty if r else qs), f"{cid}.min_qty", pos=True),
                         min_notional=_fin(getattr(sp, "min_notional", 0.0) if sp is not None else (r.min_notional if r else 0.0), f"{cid}.min_notional", nonneg=True), imr=imr, mmr=mmr, rule=r)
    venues = sorted({m["venue"] for m in meta.values()})
    if cfg.venue_capitals is not None:
        if set(venues) - set(cfg.venue_capitals): raise BacktestBackendError(f"venue_capitals missing active venue(s): {sorted(set(venues) - set(cfg.venue_capitals))}")
        wallet = {v: _fin(cfg.venue_capitals[v], f"venue_capitals[{v!r}]", pos=True) for v in venues}
        if not math.isclose(math.fsum(wallet.values()), cfg.initial_capital, rel_tol=1e-9, abs_tol=1e-6): raise BacktestBackendError("sum(venue_capitals) must equal initial_capital")
    else: wallet = {v: cfg.initial_capital / len(venues) for v in venues}
    bars_df = pd.concat([pq.read_table(snap_path / info["relpath"]).to_pandas() for _, info in by_role[SNAPSHOT_ROLE_BARS]], ignore_index=True)
    b_ts = _ts_ns(bars_df["timestamp_utc"], "bars.timestamp_utc")
    bars_map = {(str(r.instrument_id).strip(), int(b_ts[i])): (float(getattr(r, "open", r.close)), float(r.low), float(r.high), float(r.close)) for i, r in enumerate(bars_df.itertuples(index=False)) if str(r.instrument_id).strip() in meta}
    m_df = pq.read_table(snap_path / by_role[SNAPSHOT_ROLE_MARK_AND_INDEX_BARS][0][1]["relpath"]).to_pandas()
    mcols, mc = set(m_df.columns), next((c for c in ("mark_close", "close") if c in m_df.columns), None)
    if not {"instrument_id", "timestamp_utc"}.issubset(mcols) or mc is None or ((_MARK_OHLC & mcols) and "end_utc" not in mcols):
        raise BacktestBackendError("mark_and_index_bars missing required columns or end_utc")
    ml, mh = next((c for c in ("mark_low", "low") if c in mcols), mc), next((c for c in ("mark_high", "high") if c in mcols), mc)
    ms, me, ma = _ts_ns(m_df["timestamp_utc"], "mark.ts"), (_ts_ns(m_df["end_utc"], "mark.end") if "end_utc" in mcols else None), (_ts_ns(m_df["available_at_utc"], "mark.avail") if "available_at_utc" in mcols else None)
    mark_ev: dict[tuple[str, int], dict[str, tuple[float, float, float]]] = {}
    for i in range(len(m_df)):
        if (cid := str(m_df["instrument_id"].iat[i]).strip()) not in meta: continue
        s_ns, e_ns = int(ms[i]), (int(me[i]) if me is not None else int(ms[i]))
        if me is not None and e_ns <= s_ns: raise BacktestBackendError(f"mark_and_index_bars end_utc <= timestamp_utc for {cid}")
        if (owner := cal.session_at(pd.Timestamp(s_ns, unit="ns", tz="UTC"), view)) is not None and owner.session_date in sess_set:
            c_px = _fin(m_df[mc].iat[i], f"mark.{mc}", pos=True)
            mark_ev.setdefault((owner.session_date, max(e_ns, int(ma[i])) if ma is not None else e_ns), {})[cid] = (
                _fin(m_df[ml].iat[i], f"mark.{ml}", pos=True) if pd.notna(m_df[ml].iat[i]) else c_px, _fin(m_df[mh].iat[i], f"mark.{mh}", pos=True) if pd.notna(m_df[mh].iat[i]) else c_px, c_px)
    diag = {k: 0 for k in ("liquidation_count", "margin_clipped_events", "below_min_qty_events", "below_min_notional_events", "step_rounded_to_zero_events", "l2_depth_rejected_events", "duplicate_funding_rows_skipped")}
    fund_ev: dict[tuple[str, int], dict[str, float]] = {}
    if SNAPSHOT_ROLE_FUNDING_RATES in by_role and not (f_df := pq.read_table(snap_path / by_role[SNAPSHOT_ROLE_FUNDING_RATES][0][1]["relpath"]).to_pandas()).empty:
        fts = _ts_ns(f_df["settlement_ts_utc" if "settlement_ts_utc" in f_df.columns else "timestamp_utc"], "funding_rates.ts")
        allowed_h = rules.carry_model.settlement_hours if (rules is not None and rules.carry_model.kind == "funding_rate") else None
        for i in range(len(f_df)):
            cid, ts_ns = str(f_df["instrument_id"].iat[i]).strip(), int(fts[i])
            if cid not in meta or not _hour_ok(ts_ns, allowed_h) or (owner := cal.session_at(pd.Timestamp(ts_ns, unit="ns", tz="UTC"), view)) is None or owner.session_date not in sess_set: continue
            rate, bkt = _fin(f_df["funding_rate"].iat[i], f"funding_rate[{cid}]"), fund_ev.setdefault((owner.session_date, ts_ns), {})
            if cid in bkt and not math.isclose(bkt[cid], rate, rel_tol=0.0, abs_tol=1e-15): raise BacktestBackendError(f"Conflicting duplicate funding_rate for ({cid}, {ts_ns})")
            diag["duplicate_funding_rows_skipped"] += int(cid in bkt); bkt[cid] = rate
    sig_ts, sig_ev = _ts_ns(sig_df["timestamp_utc"], "signals.timestamp_utc"), {}
    for i, r in enumerate(sig_df.itertuples(index=False)):
        sig_ev.setdefault((str(r.session_id).strip(), int(sig_ts[i])), {})[str(r.instrument_id).strip()] = (
            float(r.target_weight), str(r.leg_id) if getattr(r, "leg_id", None) is not None and not pd.isna(getattr(r, "leg_id", None)) else None,
            str(r.spread_group_id) if getattr(r, "spread_group_id", None) is not None and not pd.isna(getattr(r, "spread_group_id", None)) else None)
    l2 = _L2StreamReader(snap_path / by_role[SNAPSHOT_ROLE_ORDERBOOK_L2][0][1]["relpath"]) if use_l2 else None
    pos, last_mark, bankrupted = {c: _Pos() for c in cids}, {}, set()
    fills_rows, cf_rows, dp_rows, eq_rows, cost_rows, fill_seq, cf_seq, prev_eq = [], [], [], [], [], 0, 0, cfg.initial_capital
    _fee = lambda cid, qa, px, ic: (qa * px * meta[cid]["mult"] * cfg.fee_rate) if meta[cid]["rule"] is None else (qa * (meta[cid]["rule"].fee_close if ic else meta[cid]["rule"].fee_open) * (1.0 if meta[cid]["rule"].fee_mode == "per_lot" else px * meta[cid]["mult"]))
    _veq = lambda v, marks: wallet[v] + math.fsum(float(pos[c].qty) * (marks[c] - pos[c].avg_entry) * meta[c]["mult"] for c in cids if meta[c]["venue"] == v and pos[c].qty != 0)
    _adv = lambda c: (min(last_mark[c][0], last_mark[c][2]) if pos[c].qty > 0 else max(last_mark[c][1], last_mark[c][2]))
    def _px_at(cid: str, ts_ns: int) -> float:
        if (cid, ts_ns) in bars_map: return bars_map[(cid, ts_ns)][0]
        if cid in last_mark: return last_mark[cid][2]
        raise BacktestBackendError(f"Missing causal mark/bar price for {cid} at {ts_ns}")
    def _apply(cid: str, delta: Decimal, px: float, ref_px: float, ts_ns: int, s_str: str, *, liq: bool = False, leg: str | None = None, sg: str | None = None, s_comm: list[float], s_slip: list[float], s_fill: set[str]) -> None:
        nonlocal fill_seq, cf_seq
        p, m, iso = pos[cid], meta[cid], cfg.margin_mode == "isolated"
        v, mult, old_q, new_q = m["venue"], m["mult"], p.qty, p.qty + delta
        cq = Decimal("0") if (old_q == 0 or old_q * delta > 0) else min(abs(old_q), abs(delta))
        fv = (_fee(cid, float(cq), px, True) if cq > 0 else 0.0) + (_fee(cid, float(abs(delta) - cq), px, False) if abs(delta) > cq else 0.0)
        wallet[v] += ((1.0 if old_q > 0 else -1.0) * float(cq) * (px - p.avg_entry) * mult if cq > 0 else 0.0) - fv
        if new_q == 0: p.qty, p.avg_entry, p.iso_margin = Decimal("0"), 0.0, 0.0
        elif old_q == 0 or old_q * new_q < 0: p.qty, p.avg_entry, p.iso_margin = new_q, px, (abs(float(new_q)) * px * mult * m["imr"] if iso else 0.0)
        elif abs(new_q) > abs(old_q):
            p.avg_entry = (abs(float(old_q)) * p.avg_entry + abs(float(delta)) * px) / abs(float(new_q))
            p.qty, p.iso_margin = new_q, (p.iso_margin + abs(float(delta)) * px * mult * m["imr"] if iso else 0.0)
        else: p.iso_margin, p.qty = (p.iso_margin * abs(float(new_q)) / abs(float(old_q)) if iso else 0.0), new_q
        fill_seq += 1; s_fill.add(cid); s_comm.append(fv); s_slip.append(abs(px - ref_px) * abs(float(delta)) * mult)
        fills_rows.append({"fill_id": f"{'liq-close-' if liq else 'f-'}{fill_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "instrument_id": cid, "side": "BUY" if delta > 0 else "SELL", "qty": abs(float(delta)), "price": px, "multiplier": mult, "fee": fv, "leg_id": leg, "spread_group_id": sg})
        if liq:
            lf = abs(float(delta)) * px * mult * cfg.liquidation_fee_rate; wallet[v] -= lf; cf_seq += 1; diag["liquidation_count"] += 1
            cf_rows.append({"cashflow_id": f"cf-liq-{cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "session_date": s_str, "instrument_id": cid, "venue": v, "kind": "liquidation", "amount": -lf, "currency": base_ccy, "fx_rate_to_base": 1.0})
    for s_str in sessions:
        s_comm, s_slip, sess_mark, s_fill = [], [], {}, set()
        for ts_ns in sorted({ts for ss, ts in (*fund_ev, *mark_ev, *sig_ev) if ss == s_str}):
            if l2 is not None: l2.advance_to(ts_ns)
            if (m_up := mark_ev.get((s_str, ts_ns))):
                for cid, tup in m_up.items(): last_mark[cid] = sess_mark[cid] = tup
            for cid, rate in sorted(fund_ev.get((s_str, ts_ns), {}).items()):  # Phase 1: Funding before same-ns orders
                if pos[cid].qty == 0: continue
                if cid not in last_mark: raise BacktestBackendError(f"Missing causal mark price for funding {cid} at {ts_ns}")
                m = meta[cid]; amt = -float(pos[cid].qty) * last_mark[cid][2] * m["mult"] * rate; wallet[m["venue"]] += amt
                if cfg.margin_mode == "isolated": pos[cid].iso_margin += amt
                cf_seq += 1; cf_rows.append({"cashflow_id": f"cf-fund-{cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "session_date": s_str, "instrument_id": cid, "venue": m["venue"], "kind": "funding", "amount": amt, "currency": base_ccy, "fx_rate_to_base": 1.0})
            liq_now: set[str] = set()
            if m_up:  # Phase 2: Mark-price MMR liquidation (isolated per-leg or cross per-venue)
                def _do_liq(c: str) -> None:
                    cl, m, lpx = last_mark[c][2], meta[c], last_mark[c][2]
                    if use_l2:
                        fq, lpx, _ = l2.sweep(c, "SELL" if pos[c].qty > 0 else "BUY", abs(pos[c].qty), m=m, policy="reject", is_close=True)
                        if fq < abs(pos[c].qty): raise BacktestBackendError(f"Insufficient L2 depth to liquidate {c}")
                    _apply(c, -pos[c].qty, lpx, cl, ts_ns, s_str, liq=True, s_comm=s_comm, s_slip=s_slip, s_fill=s_fill); liq_now.add(c)
                if cfg.margin_mode == "isolated":
                    for cid in cids:
                        if pos[cid].qty != 0 and cid in last_mark and pos[cid].iso_margin + float(pos[cid].qty) * (_adv(cid) - pos[cid].avg_entry) * meta[cid]["mult"] < abs(float(pos[cid].qty)) * _adv(cid) * meta[cid]["mult"] * meta[cid]["mmr"]:
                            _do_liq(cid)
                            if wallet[meta[cid]["venue"]] <= 0.0: bankrupted.add(meta[cid]["venue"])
                else:
                    for v in venues:
                        ov = [c for c in cids if meta[c]["venue"] == v and pos[c].qty != 0]
                        if ov and all(c in last_mark for c in ov) and wallet[v] + math.fsum(float(pos[c].qty) * (_adv(c) - pos[c].avg_entry) * meta[c]["mult"] for c in ov) < math.fsum(abs(float(pos[c].qty)) * _adv(c) * meta[c]["mult"] * meta[c]["mmr"] for c in ov):
                            for c in ov: _do_liq(c)
                            if wallet[v] <= 0.0: bankrupted.add(v)
            if (sigs := sig_ev.get((s_str, ts_ns))):  # Phase 3: Signals (reduces first, then opens/flips)
                plan = []
                for cid in sorted(set(sigs) | {c for c in cids if pos[c].qty != 0 and (c, ts_ns) in bars_map}):
                    if cid in liq_now or ((bar := bars_map.get((cid, ts_ns))) is None and not use_l2): continue
                    tw, leg, sg = sigs.get(cid, (0.0, None, None)); m, v = meta[cid], meta[cid]["venue"]
                    ref_px = (bar[3] if use_close_px else bar[0]) if bar is not None else _px_at(cid, ts_ns)
                    eq_v = _veq(v, {c: _px_at(c, ts_ns) for c in cids if meta[c]["venue"] == v and pos[c].qty != 0})
                    raw_t = 0.0 if (v in bankrupted or eq_v <= 0.0) else (tw * eq_v * cfg.leverage) / (ref_px * m["mult"] * (m["imr"] if cfg.target_weight_basis == "margin" else 1.0))
                    qr = quantize_order_qty(raw_t, current_qty=pos[cid].qty, qty_step=m["qty_step"], min_qty=m["min_qty"], min_notional=m["min_notional"], exec_price=ref_px, contract_multiplier=m["mult"])
                    if qr.rejected: diag[f"{qr.reject_reason}_events"] = diag.get(f"{qr.reject_reason}_events", 0) + 1
                    elif abs(delta := qr.qty - pos[cid].qty) > _QTY_EPS:
                        plan.append((0 if (pos[cid].qty != 0 and pos[cid].qty * delta < 0 and abs(qr.qty) <= abs(pos[cid].qty)) else 1, cid, delta, ref_px, bar, leg, sg))
                for is_inc, cid, delta, ref_px, bar, leg, sg in sorted(plan, key=lambda x: (x[0], x[1])):
                    m, side, is_close, eff_delta, v = meta[cid], ("BUY" if delta > 0 else "SELL"), (is_inc == 0), delta, meta[cid]["venue"]
                    if not is_close:
                        is_flip = pos[cid].qty != 0 and pos[cid].qty * (pos[cid].qty + eff_delta) < 0
                        if cfg.margin_mode == "isolated":
                            free = wallet[v] + (float(pos[cid].qty) * (ref_px - pos[cid].avg_entry) * m["mult"] if is_flip else 0.0) - math.fsum(pos[c].iso_margin for c in cids if meta[c]["venue"] == v and (not is_flip or c != cid))
                        else:
                            vm = {c: _px_at(c, ts_ns) for c in cids if meta[c]["venue"] == v and pos[c].qty != 0}
                            free = _veq(v, vm) - math.fsum(abs(float(pos[c].qty)) * vm[c] * meta[c]["mult"] * meta[c]["imr"] for c in vm if (not is_flip or c != cid))
                        op = abs(pos[cid].qty + eff_delta) if (pos[cid].qty == 0 or is_flip) else abs(eff_delta)
                        if float(op) * ref_px * m["mult"] * m["imr"] > max(0.0, free) + 1e-12:
                            cq = quantize_qty_to_step(max(0.0, free) / (ref_px * m["mult"] * m["imr"]), m["qty_step"], rounding="floor"); diag["margin_clipped_events"] += 1
                            eff_delta = ((cq if eff_delta > 0 else -cq) if (pos[cid].qty == 0 or is_flip) else (pos[cid].qty + (cq if eff_delta > 0 else -cq))) - pos[cid].qty
                            if abs(eff_delta) <= _QTY_EPS: continue
                    if use_l2:
                        fq, px, ref_px = l2.sweep(cid, side, abs(eff_delta), m=m, policy=cfg.l2_insufficient_depth_policy, is_close=is_close)
                        if fq <= 0: diag["l2_depth_rejected_events"] += 1; continue
                        eff_delta = fq if side == "BUY" else -fq
                    else:
                        px = ref_px * (1.0 + cfg.slippage_rate) if side == "BUY" else ref_px * (1.0 - cfg.slippage_rate)
                        px = min(max(px, bar[1]), bar[2]) if bar is not None else px
                    _apply(cid, eff_delta, px, ref_px, ts_ns, s_str, leg=leg, sg=sg, s_comm=s_comm, s_slip=s_slip, s_fill=s_fill)
        eod_marks: dict[str, float] = {}
        for cid in cids:
            if pos[cid].qty != 0 or cid in s_fill:
                if cid not in sess_mark: raise BacktestBackendError(f"Missing mark_and_index_bars on session {s_str} for {cid}")
                eod_marks[cid] = sess_mark[cid][2]; dp_rows.append({"session_date": s_str, "instrument_id": cid, "qty": float(pos[cid].qty)})
        cur_eq = math.fsum(_veq(v, eod_marks) for v in venues)
        eq_rows.append({"timestamp_utc": pd.Timestamp(sess_bounds[s_str][1], unit="ns", tz="UTC"), "session_date": s_str, "equity": cur_eq, "pnl": cur_eq - prev_eq})
        cost_rows.append({"session_date": s_str, "commission": math.fsum(s_comm), "slippage": math.fsum(s_slip), "other": 0.0}); prev_eq = cur_eq
    _tbl = lambda rows, name: pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS[name]) if rows else pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS[name]}, schema=TABLE_SCHEMAS[name])
    out_dir = write_execution_record(
        record_dir, fills=_tbl(fills_rows, "fills"), daily_positions=_tbl(dp_rows, "daily_positions"), equity=_tbl(eq_rows, "equity"),
        costs=_tbl(cost_rows, "costs"), cashflows=_tbl(cf_rows, "cashflows"), bundle_hash=bundle_hash, signal_file_sha256=signal_file_sha256,
        snapshot_manifest_sha256=snapshot_manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version=ENGINE_VERSION,
        backend_config_sha256=backend_config_sha256, periods_per_year=float(calendar_annual_sessions(cal)), calendar_id=cal.calendar_id,
    )
    if diagnostics_path is not None: write_json(Path(diagnostics_path), diag)
    return CryptoPerpRunResult(out_dir, Path(diagnostics_path) if diagnostics_path is not None else None, diag, {v: _veq(v, {c: last_mark[c][2] for c in cids if pos[c].qty != 0}) for v in venues})
