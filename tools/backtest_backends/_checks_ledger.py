"""Ledger-stage validation: position continuity, cashflows, funding, liquidations, and equity MTM."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import accumulate
import math
from pathlib import Path
from typing import Any

import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

from tools.backtest_backends._checks_fills import _SignalBatchCheck, _is_liq_fill
from tools.backtest_backends._contract_specs import (
    ImportCheckId, VerificationPolicy, _BarRow, _CausalBarIndex, _CheckFailed,
    _MARK_OHLC_RANGE_COLS, _VALID_CARRY_MODELS, _bar_avail_ns,
    _latest_causal_bar, _norm_date, _req, _req_finite_float,
)
from tools.backtest_backends.snapshot import SNAPSHOT_ROLE_FUNDING_RATES, SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, _complete_bars
from utils.contracts.execution_record import (
    ExecutionRecord, ISOLATED_LIQUIDATION_ACCOUNTING_V1, LIQUIDATION_ACCOUNTING_MODES,
)
from utils.contracts.execution_rules import funding_settlement_hour_matches
from utils.session_calendar import CalendarCoverageError, SessionCalendar

def _build_mark_bar_index(by_role: Mapping[str, list[tuple[str, Mapping[str, Any]]]], snap_dir: Path, *, cal: SessionCalendar, view: str) -> tuple[dict[tuple[str, str], _BarRow], dict[str, list[_BarRow]]]:
    if not (entries := by_role.get(SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, ())):
        return {}, {}
    E, df = ImportCheckId.EQUITY_MISMATCH, pq.read_table(snap_dir / entries[0][1]["relpath"]).to_pandas()
    df = _complete_bars(df)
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
    starts = pd.DatetimeIndex(ts_vals).as_unit("ns").asi8
    ends = pd.DatetimeIndex(end_vals).as_unit("ns").asi8 if end_vals is not None else None
    available = pd.DatetimeIndex(avail_vals).as_unit("ns").asi8 if avail_vals is not None else None
    declared = df[dcol].tolist() if dcol else None
    prices = {c: df[c].tolist() for c in {close_col, low_col, high_col, open_col} if c}
    owners: dict[int, str] = {}
    for i, raw_inst in enumerate(df["instrument_id"].tolist()):
        inst, start_ns = str(raw_inst).strip(), int(starts[i])
        end_ns = int(ends[i]) if ends is not None else start_ns
        if ends is not None:
            _req(end_ns > start_ns, E, f"mark_and_index_bars end_utc <= timestamp_utc for {inst}")
        avail_ns = max(end_ns, int(available[i])) if available is not None else end_ns
        if start_ns not in owners:
            ts = pd.Timestamp(start_ns, unit="ns", tz="UTC")
            owner = cal.session_at(ts, view)
            _req(owner is not None, E, f"mark_and_index_bars timestamp {ts} for {inst} outside declared calendar sessions")
            owners[start_ns] = owner.session_date
        sess_str = owners[start_ns]
        if declared is not None and (decl_s := _norm_date(declared[i], "mark_and_index_bars.session_date")) is not None and decl_s != sess_str:
            ts = pd.Timestamp(start_ns, unit="ns", tz="UTC")
            raise _CheckFailed(E, f"mark_and_index_bars session_date {decl_s!r} disagrees with calendar owner {sess_str!r} for {inst} at {ts}")
        c_px = _req_finite_float(prices[close_col][i], E, f"mark_and_index_bars.{close_col}", positive=True)
        l_px = _req_finite_float(prices[low_col][i], E, f"mark_and_index_bars.{low_col}", positive=True) if low_col != close_col and pd.notna(prices[low_col][i]) else c_px
        h_px = _req_finite_float(prices[high_col][i], E, f"mark_and_index_bars.{high_col}", positive=True) if high_col != close_col and pd.notna(prices[high_col][i]) else c_px
        o_px = _req_finite_float(prices[open_col][i], E, f"mark_and_index_bars.{open_col}", positive=True) if open_col and pd.notna(prices[open_col][i]) else c_px
        bar = _BarRow(inst, start_ns, end_ns, sess_str, l_px, h_px, c_px, o_px, avail_ns)
        by_inst.setdefault(inst, []).append(bar)
        if (prev := by_sess.get((inst, sess_str))) is None or (bar.end_ns, bar.start_ns, _bar_avail_ns(bar)) >= (prev.end_ns, prev.start_ns, _bar_avail_ns(prev)):
            by_sess[(inst, sess_str)] = bar
    for blist in by_inst.values():
        blist.sort(key=lambda b: (b.end_ns, b.start_ns, _bar_avail_ns(b)))
    return by_sess, by_inst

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
            liq_close_end = str(row.kind) in ("liquidation", "insurance_fund") and segs is not None and ts_ns == segs[-1][1]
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


class _SessionIndex:
    """Half-open calendar segments, including breaks between sessions."""

    def __init__(self, segments: Mapping[str, list[tuple[int, int]]]) -> None:
        self.segments = sorted((a, b, s) for s, spans in segments.items() for a, b in spans)
        self.starts = [a for a, _, _ in self.segments]
        self.sessions = [s for _, _, s in self.segments]
        self.owners: dict[int, str | None] = {}

    def owner(self, ts: int) -> str | None:
        if ts not in self.owners:
            i = bisect_right(self.starts, ts) - 1
            self.owners[ts] = self.sessions[i] if i >= 0 and ts < self.segments[i][1] else None
        return self.owners[ts]


class _FundingPositions:
    """Index the union of strictly earlier timestamps and strictly earlier sessions."""

    def __init__(self, fills: Sequence[Mapping[str, Any]]) -> None:
        rows = sorted(fills, key=lambda f: (int(f["ts_ns"]), f.get("session_date", "")))
        self.times = [int(f["ts_ns"]) for f in rows]
        quantities = [Fraction(float(f["signed_qty"])) for f in rows]
        self.prefix = list(accumulate(quantities, initial=Fraction()))
        self.days = [f["session_date"] for f in rows if "session_date" in f]
        self.ordered = len(self.days) == len(rows) and self.days == sorted(self.days)
        if self.ordered:
            return

        # Interleaved sessions need a two-dimensional query. Each Fenwick node
        # covers a range of session labels and stores its own time prefix sums.
        self.days = sorted(set(self.days))
        self.blocks: dict[int, list[tuple[int, Fraction]]] = defaultdict(list)
        for f, ts, qty in zip(rows, self.times, quantities):
            if "session_date" not in f:
                continue
            i = bisect_left(self.days, f["session_date"]) + 1
            while i <= len(self.days):
                block = self.blocks[i]
                block.append((ts, block[-1][1] + qty if block else qty))
                i += i & -i

    def before(self, ts: int, session: str | None) -> float:
        count = bisect_left(self.times, ts)
        if session is None:
            return float(self.prefix[count])
        i = bisect_left(self.days, session)
        if self.ordered:
            # The union of two prefixes is the longer prefix.
            return float(self.prefix[max(count, i)])

        total = self.prefix[count]
        while i:
            # Add only earlier-session fills not already included by time.
            block = self.blocks[i]
            j = bisect_left(block, (ts,))
            total += block[-1][1] - (block[j - 1][1] if j else 0)
            i -= i & -i
        return float(total)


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
        rate_values = df["funding_rate"].tolist()
        for i, inst in enumerate(df["instrument_id"].tolist()):
            cid, t_ns = str(inst).strip(), int(ts_arr[i])
            rate, av_ns = _req_finite_float(rate_values[i], E, "funding_rates.funding_rate"), (int(av_arr[i]) if av_arr is not None else t_ns)
            if (prev := rates.get((cid, t_ns))) is not None:
                _req(math.isclose(prev[0], rate, rel_tol=0.0, abs_tol=1e-15), E, f"Conflicting duplicate funding_rate for ({cid}, {t_ns})")
                rates[(cid, t_ns)] = (rate, max(prev[1], av_ns))
            else: rates[(cid, t_ns)] = (rate, av_ns)
    calendar = _SessionIndex(sess_segs)
    fills_by_inst = defaultdict(list)
    for f in matched_fills:
        fills_by_inst[f["instrument_id"]].append(f)
    positions = {cid: _FundingPositions(rows) for cid, rows in fills_by_inst.items()}
    prices: dict[str, _CausalBarIndex] = {}
    expected_funding: dict[tuple[str, int], float] = {}
    funding_schedule: list[tuple[str, int, str]] = []
    for (cid, t_ns), (rate, av_ns) in rates.items():
        if calendar.segments and not (calendar.starts[0] <= t_ns < calendar.segments[-1][1]):
            continue
        if funding_settlement_hours is not None and not funding_settlement_hour_matches(t_ns, funding_settlement_hours):
            continue
        t_sess = calendar.owner(t_ns)
        if t_sess is not None:
            funding_schedule.append((cid, t_ns, t_sess))
        position = positions.get(cid)
        if position is None:
            continue
        q_pre = position.before(t_ns, t_sess)
        if abs(q_pre) <= qty_eps: continue
        _req(av_ns <= t_ns, E, f"Funding rate for ({cid}, {t_ns}): available_at_utc {av_ns} > settlement {t_ns}")
        if cid not in prices:
            prices[cid] = _CausalBarIndex(price_by_inst.get(cid, ()))
        mbar = _latest_causal_bar(prices[cid], t_ns)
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
        if _is_liq_fill(f):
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
    verification_policy: VerificationPolicy | None = None,
    batch_check: _SignalBatchCheck | None = None,
    price_eps: float = 1e-9,
    liquidation_accounting: str | None = None,
) -> None:
    """Verify reported liquidations AND independently detect omitted mandatory MMR liquidations causally."""
    E = ImportCheckId.EQUITY_MISMATCH
    policy = verification_policy or VerificationPolicy()
    _req(margin_mode in ("cross", "isolated"), E, f"Unsupported margin_mode {margin_mode!r}")
    _req(
        liquidation_accounting is None or liquidation_accounting in LIQUIDATION_ACCOUNTING_MODES,
        E,
        f"Unsupported liquidation_accounting {liquidation_accounting!r}",
    )
    liq_fills, liq_events = _check_liquidation_fee_cashflows(matched_fills, cashflows_by_sess, liquidation_fee_rate=liquidation_fee_rate, equity_atol=equity_atol)
    ins_cfs_by_key: dict[tuple[str, int], tuple[str, Mapping[str, Any]]] = {}
    for s_d, rows in cashflows_by_sess.items():
        for cf in rows:
            if cf["kind"] != "insurance_fund":
                continue
            _req(margin_mode == "isolated", E, f"Insurance fund cashflow {cf['cashflow_id']!r} is forbidden in margin_mode={margin_mode!r}")
            _req(bool(cf.get("instrument_id")), E, f"Insurance fund cashflow {cf['cashflow_id']!r} requires non-empty instrument_id")
            amt = float(cf["base_amount"])
            _req(math.isfinite(amt) and amt > equity_atol, E, f"Insurance fund cashflow {cf['cashflow_id']!r} must have amount > {equity_atol}, got {amt!r}")
            ikey = (str(cf["instrument_id"]), int(cf["ts_ns"]))
            _req(ikey not in ins_cfs_by_key, E, f"Duplicate insurance_fund cashflow for {ikey}: {cf['cashflow_id']!r}")
            lf = liq_fills.get(ikey)
            _req(
                lf is not None and lf.get("fill_kind") == "liquidation_close" and str(lf["session_date"]) == s_d,
                E,
                f"Insurance fund cashflow {cf['cashflow_id']!r} at {(ikey[0], ikey[1], s_d)} has no matching isolated liquidation_close fill",
            )
            ins_cfs_by_key[ikey] = (s_d, cf)
    has_mmr = isinstance(maintenance_margin_rates, Mapping) and bool(maintenance_margin_rates)
    if liq_events:
        _req(has_mmr, E, "Mark-price liquidation requires trusted non-empty maintenance_margin_rates")
    elif not has_mmr and batch_check is None:
        return
    maintenance_margin_rates = maintenance_margin_rates or {}

    expected_set = set(expected_sessions)
    strict_clock = sess_segs is not None
    require_full_liq = strict_clock or policy.require_full_liquidation
    use_venues = bool(venue_by_instrument and venue_capitals and (margin_mode == "cross" or batch_check is not None))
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
    ts_by_sess: dict[str, set[int]] = defaultdict(set)
    fills_by_s_t: dict[tuple[str, int], list[dict[str, Any]]] = {}
    liq_fills_by_s: dict[str, list[tuple[str, int]]] = {}
    for f in matched_fills:
        key = (str(f["session_date"]), int(f["ts_ns"]))
        fills_by_s_t.setdefault(key, []).append(f)
        ts_by_sess[key[0]].add(key[1])
        if _is_liq_fill(f):
            liq_fills_by_s.setdefault(key[0], []).append((str(f["instrument_id"]), key[1]))
    cfs_by_s_t: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for s_d, rows in cashflows_by_sess.items():
        for c in rows:
            cfs_by_s_t.setdefault((s_d, int(c["ts_ns"])), []).append(c)
            ts_by_sess[s_d].add(int(c["ts_ns"]))
    sched_fund_by_s_t: dict[tuple[str, int], set[str]] = {}
    for f_cid, f_ts, f_s in (funding_schedule or ()):
        if f_s in expected_set:
            sched_fund_by_s_t.setdefault((f_s, int(f_ts)), set()).add(str(f_cid))
            ts_by_sess[f_s].add(int(f_ts))
    marks_by_s_t: dict[tuple[str, int], list[_BarRow]] = {}
    spans = {s: sess_segs[s] for s in expected_sessions if sess_segs and sess_segs.get(s)}
    calendar = _SessionIndex(spans)
    sess_names = list(spans)
    # The first prefix maximum reaching av is the first eligible session in
    # replay order, even when an earlier session resumes after a later one.
    ends = [segs[-1][1] for segs in spans.values()]
    sess_end_ts = list(accumulate(ends, max))
    for blist in mark_by_inst.values():
        for b in blist:
            av = _bar_avail_ns(b)
            if sess_end_ts:
                if av > ends[-1]:
                    continue
                if b.start_ns < av:
                    target_s = sess_names[bisect_left(sess_end_ts, av)]
                else:
                    target_s = calendar.owner(av) or (b.session_date if b.session_date in expected_set else None)
            else:
                target_s = b.session_date if b.session_date in expected_set else None
            if target_s is not None:
                marks_by_s_t.setdefault((target_s, av), []).append(b)
                ts_by_sess[target_s].add(av)

    qty: dict[str, float] = {}
    avg_e: dict[str, float] = {}
    iso_m: dict[str, float] = {}
    exposure: dict[str, tuple[int, str]] = {}
    last_mark: dict[str, _BarRow] = {}
    verified_events: set[tuple[str, int, str]] = set()
    verified_ins_keys: set[tuple[str, int, str]] = set()

    def _apply_fill(f: Mapping[str, Any]) -> None:
        inst, dq, px = str(f["instrument_id"]), float(f["signed_qty"]), float(f["price"])
        mult, fv = float(f["multiplier"]), float(f["fee"])
        old_q, old_avg = qty.get(inst, 0.0), avg_e.get(inst, 0.0)
        cq = 0.0 if (abs(old_q) <= qty_eps or old_q * dq > 0.0) else min(abs(old_q), abs(dq))
        realized = ((1.0 if old_q > 0.0 else -1.0) * cq * (px - old_avg) * mult) if cq > 0.0 else 0.0
        v_key = _venue_of(inst)
        if v_key in wallet:
            wallet[v_key] += realized - fv
        nq = batch_check.position_after(inst, old_q, dq) if batch_check is not None else old_q + dq
        imr = _req_finite_float(margin_rates[inst], E, f"margin_rates[{inst!r}]", positive=True) if (margin_mode == "isolated" and isinstance(margin_rates, Mapping) and inst in margin_rates) else 0.0
        if abs(nq) <= qty_eps:
            qty.pop(inst, None); avg_e.pop(inst, None); iso_m.pop(inst, None); exposure.pop(inst, None)
        elif abs(old_q) <= qty_eps or old_q * nq < 0.0:
            qty[inst], avg_e[inst] = nq, px
            exposure[inst] = (int(f["ts_ns"]), str(f["session_date"]))
            iso_m[inst] = abs(nq) * px * mult * imr if margin_mode == "isolated" else 0.0
        elif abs(nq) > abs(old_q):
            exposure[inst] = (int(f["ts_ns"]), str(f["session_date"]))
            avg_e[inst] = (abs(old_q) * old_avg + abs(dq) * px) / abs(nq)
            qty[inst] = nq
            if margin_mode == "isolated":
                iso_m[inst] = iso_m.get(inst, 0.0) + abs(dq) * px * mult * imr
        else:
            if margin_mode == "isolated":
                iso_m[inst] = iso_m.get(inst, 0.0) * (abs(nq) / abs(old_q))
            qty[inst] = nq

    def _risk_close(inst: str) -> float | None:
        bar = last_mark.get(inst)
        if bar is None:
            return None
        since, fill_session = exposure[inst]
        # At equal timestamps only the next session's point quote follows the fill.
        next_point = bar.start_ns == bar.end_ns == since and bar.session_date != fill_session
        if bar.end_ns > since or next_point:
            return bar.close
        # At rollover, funding may immediately follow a prior-session fill.
        funded = inst in funded_cids if margin_mode == "isolated" else _venue_of(inst) in funded_venues
        if funded and fill_session != s and ts_ns == since == bar.end_ns:
            return bar.close
        return None

    def _adv_px(inst: str, fresh: set[str], *, allow_hist_range: bool) -> float:
        b = last_mark[inst]
        close = _risk_close(inst)
        _req(close is not None, E, f"Liquidation ({inst}) unsupported by mark before position exposure")
        assert close is not None
        if b.end_ns > exposure[inst][0] and b.start_ns >= exposure[inst][0] and (inst in fresh or (allow_hist_range and not strict_clock)):
            return min(b.low, close) if qty[inst] > 0.0 else max(b.high, close)
        return close

    for s in expected_sessions:
        for ts_ns in sorted(ts_by_sess.get(s, ())):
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
            ins_cfs_here: list[Mapping[str, Any]] = []
            for c in cfs_here:
                if c["kind"] == "liquidation":
                    liq_cfs_here.append(c)
                    continue
                if c["kind"] == "insurance_fund":
                    ins_cfs_here.append(c)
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
            liq_fills_here = [f for f in fills_here if _is_liq_fill(f)]
            reg_fills_here = [f for f in fills_here if not _is_liq_fill(f)]
            # Non-close liquidation fills allowed same-ns regular fills before them under non-strict clock
            non_close_liq = [f for f in liq_fills_here if f.get("fill_kind") != "liquidation_close"]
            if non_close_liq and not strict_clock:
                for rf in reg_fills_here:
                    _apply_fill(rf)
                reg_fills_here = []

            liq_signed_by_cid: dict[str, float] = {}
            for lf in liq_fills_here:
                lc_id = str(lf["instrument_id"])
                if strict_clock and lc_id in qty and lf.get("fill_kind") == "liquidation_close" and not lf.get("l2_consumed"):
                    close = _risk_close(lc_id)
                    _req(close is not None and math.isclose(float(lf["price"]), close, rel_tol=0., abs_tol=price_eps),
                         E, f"Liquidation ({lc_id}) has no matching exposure-valid close")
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
                if policy.require_full_liquidation and inst in liq_signed_by_cid:
                    _req(inst in fully_liq_cids, E, f"Liquidation ({inst}) on {s} must close full position {qty[inst]} (got {liq_signed_by_cid[inst]})")
                if margin_mode == "isolated":
                    _req(not strict_clock or inst in fresh or inst in funded_cids, E, f"Isolated liquidation ({inst}) without fresh mark or funding")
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
                    _req(not strict_clock or v_k in funded_venues or any(c in fresh for c in ov), E,
                         f"Cross liquidation ({inst}) without fresh mark or funding")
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
                            if c not in maintenance_margin_rates or c not in margin_rates or _risk_close(c) is None or c not in multipliers:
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
                        if not all(c in maintenance_margin_rates and _risk_close(c) is not None and c in multipliers for c in ov):
                            continue
                        mmr_map = {c: _req_finite_float(maintenance_margin_rates[c], E, f"maintenance_margin_rates[{c!r}]", positive=True) for c in ov}
                        adv_map = {c: _adv_px(c, fresh, allow_hist_range=False) for c in ov}
                        adverse_eq = wallet[v_k] + math.fsum(qty[c] * (adv_map[c] - avg_e[c]) * float(multipliers[c]) for c in ov)
                        maint_req = math.fsum(abs(qty[c]) * adv_map[c] * float(multipliers[c]) * mmr_map[c] for c in ov)
                        if adverse_eq < maint_req - max(equity_atol, 1e-9):
                            for c in ov:
                                has_later_same_sess = (not strict_clock) and any(lc == c and lt >= ts_ns for lc, lt in liq_fills_by_s.get(s, ()))
                                _req(c in fully_liq_cids or has_later_same_sess, E, f"Missing required cross liquidation for {c} (venue={v_k}) on {s} at {ts_ns}: equity={adverse_eq:.6f} < maint_req={maint_req:.6f}")

            # 4. Apply liquidation fills, fees, & isolated insurance fund compensation, then regular fills at (s, ts_ns)
            liq_cf_by_inst = {str(c["instrument_id"]): float(c["base_amount"]) for c in liq_cfs_here if c.get("instrument_id")}
            ins_cf_by_inst = {str(c["instrument_id"]): c for c in ins_cfs_here if c.get("instrument_id")}
            for lf in liq_fills_here:
                if margin_mode == "isolated" and lf.get("fill_kind") == "liquidation_close":
                    inst = str(lf["instrument_id"])
                    dq, px, mult, fv = float(lf["signed_qty"]), float(lf["price"]), float(lf["multiplier"]), float(lf["fee"])
                    old_q, old_avg = qty.get(inst, 0.0), avg_e.get(inst, 0.0)
                    cq = 0.0 if (abs(old_q) <= qty_eps or old_q * dq > 0.0) else min(abs(old_q), abs(dq))
                    realized = ((1.0 if old_q > 0.0 else -1.0) * cq * (px - old_avg) * mult) if cq > 0.0 else 0.0
                    expected_ins = max(0.0, -math.fsum((iso_m.get(inst, 0.0), realized, -fv, liq_cf_by_inst.get(inst, 0.0))))
                    ins_cf = ins_cf_by_inst.get(inst)
                    if liquidation_accounting == ISOLATED_LIQUIDATION_ACCOUNTING_V1:
                        if expected_ins > equity_atol:
                            _req(
                                ins_cf is not None, E,
                                f"Missing required insurance_fund cashflow for isolated liquidation ({inst}) on {s} at {ts_ns}: expected={expected_ins:.12g}",
                            )
                            assert ins_cf is not None
                            act_ins = float(ins_cf["base_amount"])
                            _req(
                                math.isclose(act_ins, expected_ins, rel_tol=1e-9, abs_tol=max(equity_atol, 4.0 * math.ulp(expected_ins))),
                                E,
                                f"Insurance fund cashflow {ins_cf['cashflow_id']!r} ({inst}) amount={act_ins:.12g} != expected={expected_ins:.12g}",
                            )
                            verified_ins_keys.add((inst, ts_ns, s))
                        elif ins_cf is not None:
                            raise _CheckFailed(
                                E,
                                f"Unexpected insurance_fund cashflow {ins_cf['cashflow_id']!r} for non-bankrupt isolated liquidation ({inst}) on {s} at {ts_ns}: expected={expected_ins:.12g}",
                            )
                    elif ins_cf is not None:
                        _req(
                            expected_ins > equity_atol, E,
                            f"Unbacked insurance_fund cashflow {ins_cf['cashflow_id']!r} for non-bankrupt isolated liquidation ({inst}) on {s} at {ts_ns}: expected={expected_ins:.12g}",
                        )
                        act_ins = float(ins_cf["base_amount"])
                        _req(
                            math.isclose(act_ins, expected_ins, rel_tol=1e-9, abs_tol=max(equity_atol, 4.0 * math.ulp(expected_ins))),
                            E,
                            f"Insurance fund cashflow {ins_cf['cashflow_id']!r} ({inst}) amount={act_ins:.12g} != expected={expected_ins:.12g}",
                        )
                        verified_ins_keys.add((inst, ts_ns, s))
                _apply_fill(lf)
            for lc in liq_cfs_here:
                v_c = _cf_venue(lc)
                wallet[v_c] += float(lc["base_amount"])
            for ic in ins_cfs_here:
                v_c = _cf_venue(ic)
                wallet[v_c] += float(ic["base_amount"])
            if batch_check is not None:
                batch_check.verify(reg_fills_here, qty, avg_e, wallet, _venue_of, last_mark)
            for rf in reg_fills_here:
                _apply_fill(rf)
        if not use_venues and costs_other and (oc := float(costs_other.get(s, 0.0))) != 0.0:
            wallet["__ALL__"] -= oc

    for inst, ts_ns, s_date, label in liq_events:
        _req((inst, ts_ns, s_date) in verified_events, E, f"Unverified liquidation {label} ({inst}) on {s_date}")
    for (inst, ts_ns), (s_date, ic) in ins_cfs_by_key.items():
        _req((inst, ts_ns, s_date) in verified_ins_keys, E, f"Unverified insurance_fund cashflow {ic['cashflow_id']!r} ({inst}) on {s_date}")


def _check_bar_close_liquidations(
    matched_fills: Sequence[Mapping[str, Any]], cashflows_by_sess: Mapping[str, Sequence[Mapping[str, Any]]],
    bars_by_inst: Mapping[str, Sequence[_BarRow]], *,
    expected_sessions: Sequence[str], initial_capital: float, multipliers: Mapping[str, float],
    maintenance_margin_rates: Mapping[str, float] | None, equity_atol: float, qty_eps: float,
    venue_by_instrument: Mapping[str, str] | None = None, venue_capitals: Mapping[str, float] | None = None,
    costs_other: Mapping[str, float] | None = None,
    liquidation_fee_rate: float | None = None,
    batch_check: _SignalBatchCheck | None = None,
    funding_verified: bool = False,
) -> None:
    """Independently verify bar_close liquidation_close and deferred liquidation_open fills against MMR breaches."""
    E = ImportCheckId.EQUITY_MISMATCH
    for s_cf, rows in cashflows_by_sess.items():
        for c in rows:
            _req(
                str(c.get("kind", "")) != "insurance_fund", E,
                f"Bar-close liquidation verification rejects 'insurance_fund' cashflow {c.get('cashflow_id')!r} on {s_cf}",
            )
    has_liq = any(_is_liq_fill(f) for f in matched_fills)
    if not has_liq and batch_check is None:
        return
    if has_liq:
        _req(
            isinstance(maintenance_margin_rates, Mapping) and bool(maintenance_margin_rates), E,
            "Bar-close liquidation fill requires trusted non-empty maintenance_margin_rates for independent trigger verification",
        )
        assert maintenance_margin_rates is not None
        for s_cost, raw_other in (costs_other or {}).items():
            oc = _req_finite_float(raw_other, E, f"costs.other[{s_cost!r}]")
            _req(
                oc == 0.0, E,
                f"Bar-close liquidation verification rejects unverified costs.other={oc!r} on {s_cost}",
            )
        if liquidation_fee_rate is not None:
            _check_liquidation_fee_cashflows(
                matched_fills, cashflows_by_sess, liquidation_fee_rate=liquidation_fee_rate, equity_atol=equity_atol,
            )
        for s_cf, rows in cashflows_by_sess.items():
            for c in rows:
                kind = str(c.get("kind", ""))
                if kind == "funding":
                    _req(
                        funding_verified, E,
                        f"Bar-close liquidation verification rejects unverified funding cashflow {c.get('cashflow_id')!r} on {s_cf} without snapshot funding_rates",
                    )
                elif kind == "liquidation":
                    _req(
                        liquidation_fee_rate is not None, E,
                        f"Bar-close liquidation verification rejects unverified liquidation cashflow {c.get('cashflow_id')!r} on {s_cf} without liquidation_fee_rate",
                    )
                else:
                    _req(
                        False, E,
                        f"Bar-close liquidation verification rejects unverified {kind!r} cashflow {c.get('cashflow_id')!r} on {s_cf}",
                    )
    expected_set = set(expected_sessions)
    use_venues = bool(venue_by_instrument and venue_capitals)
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

    ts_by_sess: dict[str, set[int]] = defaultdict(set)
    fills_by_s_t: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for f in matched_fills:
        key = (str(f["session_date"]), int(f["ts_ns"]))
        fills_by_s_t.setdefault(key, []).append(f)
        ts_by_sess[key[0]].add(key[1])
    cfs_by_s_t: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for s_d, rows in cashflows_by_sess.items():
        for c in rows:
            cfs_by_s_t.setdefault((s_d, int(c["ts_ns"])), []).append(c)
            ts_by_sess[s_d].add(int(c["ts_ns"]))
    closes_by_s_t: dict[tuple[str, int], list[_BarRow]] = {}
    for blist in bars_by_inst.values():
        for b in blist:
            if b.session_date in expected_set and math.isfinite(b.close):
                closes_by_s_t.setdefault((b.session_date, b.end_ns), []).append(b)
                ts_by_sess[b.session_date].add(b.end_ns)

    qty: dict[str, float] = {}
    avg_e: dict[str, float] = {}
    last_close: dict[str, float] = {}
    pending_liq: set[str] = set()

    def _apply_fill(f: Mapping[str, Any]) -> None:
        inst, dq, px = str(f["instrument_id"]), float(f["signed_qty"]), float(f["price"])
        mult, fv = float(f["multiplier"]), float(f["fee"])
        old_q, old_avg = qty.get(inst, 0.0), avg_e.get(inst, 0.0)
        cq = 0.0 if (abs(old_q) <= qty_eps or old_q * dq > 0.0) else min(abs(old_q), abs(dq))
        realized = ((1.0 if old_q > 0.0 else -1.0) * cq * (px - old_avg) * mult) if cq > 0.0 else 0.0
        wallet[_venue_of(inst)] += realized - fv
        nq = batch_check.position_after(inst, old_q, dq) if batch_check is not None else old_q + dq
        if abs(nq) <= qty_eps:
            qty.pop(inst, None); avg_e.pop(inst, None); pending_liq.discard(inst)
        elif abs(old_q) <= qty_eps or old_q * nq < 0.0:
            qty[inst], avg_e[inst] = nq, px
            pending_liq.discard(inst)
        elif abs(nq) > abs(old_q):
            avg_e[inst] = (abs(old_q) * old_avg + abs(dq) * px) / abs(nq)
            qty[inst] = nq
        else:
            qty[inst] = nq

    for s in expected_sessions:
        for ts_ns in sorted(ts_by_sess.get(s, ())):
            closed_cids: set[str] = set()
            for b in closes_by_s_t.get((s, ts_ns), ()):
                last_close[b.instrument_id] = b.close
                closed_cids.add(b.instrument_id)
            liq_cfs_here: list[Mapping[str, Any]] = []
            for c in cfs_by_s_t.get((s, ts_ns), ()):
                if c["kind"] == "liquidation":
                    liq_cfs_here.append(c)
                    continue
                wallet[_cf_venue(c)] += float(c["base_amount"])
            breached_now: set[str] = set()
            if has_liq and closed_cids:
                for v_k in sorted(wallet):
                    ov = [c for c in qty if abs(qty[c]) > qty_eps and _venue_of(c) == v_k]
                    if not ov:
                        continue
                    px_map = {c: last_close.get(c, avg_e[c]) for c in ov}
                    mmr_map = {}
                    for c in ov:
                        _req(c in multipliers and math.isfinite(float(multipliers[c])) and float(multipliers[c]) > 0.0, E, f"Missing valid multiplier for {c} at bar_close liquidation check")
                        _req(c in maintenance_margin_rates, E, f"Missing maintenance_margin_rate for {c} at bar_close liquidation check")
                        mmr_c = _req_finite_float(maintenance_margin_rates[c], E, f"maintenance_margin_rates[{c!r}]", positive=True)
                        _req(mmr_c <= 1.0, E, f"maintenance_margin_rates[{c!r}] must be <= 1.0, got {mmr_c!r}")
                        mmr_map[c] = mmr_c
                    eq_v = wallet[v_k] + math.fsum(qty[c] * (px_map[c] - avg_e[c]) * float(multipliers[c]) for c in ov)
                    maint_v = math.fsum(abs(qty[c]) * px_map[c] * float(multipliers[c]) * mmr_map[c] for c in ov)
                    if eq_v < maint_v:
                        breached_now.update(ov)
                        pending_liq.update(ov)
            fills_here = fills_by_s_t.get((s, ts_ns), ())
            liq_fills_here = [f for f in fills_here if _is_liq_fill(f)]
            reg_fills_here = [f for f in fills_here if not _is_liq_fill(f)]
            for lf in liq_fills_here:
                inst, fk, lq = str(lf["instrument_id"]), str(lf["fill_kind"]), float(lf["signed_qty"])
                _req(inst in qty and abs(qty[inst]) > qty_eps and qty[inst] * lq < 0.0, E, f"Bar-close liquidation {lf['fill_id']!r} ({inst}) has no open reducing position")
                if fk == "liquidation_close":
                    _req(inst in breached_now, E, f"Liquidation fill {lf['fill_id']!r} ({inst}) on {s} unsupported by bar_close MMR breach")
                    _req(abs(qty[inst] + lq) <= qty_eps, E, f"Close liquidation fill {lf['fill_id']!r} ({inst}) must close full position {qty[inst]}")
                else:
                    _req(inst in pending_liq, E, f"Deferred liquidation_open fill {lf['fill_id']!r} ({inst}) on {s} has no prior bar_close MMR breach evidence")
                    _req(abs(lq) <= abs(qty[inst]) + qty_eps, E, f"Deferred liquidation_open fill {lf['fill_id']!r} ({inst}) overshoots open position {qty[inst]}")
                _apply_fill(lf)
            for lc in liq_cfs_here:
                wallet[_cf_venue(lc)] += float(lc["base_amount"])
            if batch_check is not None:
                batch_check.verify(reg_fills_here, qty, avg_e, wallet, _venue_of, {})
            for rf in reg_fills_here:
                _apply_fill(rf)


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
    marks: dict[str, _CausalBarIndex] = {}
    for s in sessions:
        s_fills, gross_pnl = fills_by_sess.get(s, []), 0.0
        end_pos = pos_by_sess.get(s, {})
        fallback_px = {f["instrument_id"]: f["price"] for f in s_fills if f.get("roll_close_fallback")}

        def _mark_or_fallback(inst: str, kind: str) -> float:
            if price_source_label != "close" and mark_by_inst is not None and s in eod_ts_ns:
                if inst not in marks:
                    marks[inst] = _CausalBarIndex(mark_by_inst.get(inst, ()))
                bar = _latest_causal_bar(marks[inst], eod_ts_ns[s], session_date=s)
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
