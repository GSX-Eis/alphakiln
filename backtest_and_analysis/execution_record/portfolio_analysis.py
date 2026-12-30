"""Pure-function portfolio post-processing for ``execution_record.v2`` artifacts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
import math, re
from typing import Any, Literal

import numpy as np, pandas as pd, pyarrow as pa
from backtest_and_analysis._sharpe import compute_sharpe_ratio
from backtest_and_analysis.evaluation.types import PortfolioMetrics
from backtest_and_analysis.execution_record.metrics import (
    _group_session_dates, _resolve_annual_trading_days, _resolve_fill_session_positions, compute_record_metrics,
)
from utils.contracts.execution_record import ExecutionRecord, ExecutionRecordError, TABLE_SCHEMAS
from utils.session_calendar import CalendarCoverageError, SessionCalendar, VERIFIED_XSHG
from utils.time_axis import Frequency

DropTopKMode = Literal["attribution", "counterfactual_rerun"]
RebalanceRule = Literal["daily", "buy_and_hold"]
MissingPolicy = Literal["propagate_nan", "raise", "pairwise"]
_DATE_RE, _TS_UTC, _EPS = re.compile(r"^\d{4}-\d{2}-\d{2}$"), pa.timestamp("ns", tz="UTC"), 1e-12


def _nz(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)

def _check_finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or (positive and out <= 0.0):
        raise ValueError(f"{name} must be a finite number{' > 0' if positive else ''}, got {value!r}")
    return out

def _check_date(value: str, name: str) -> str:
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value):
        raise ValueError(f"{name} must be a YYYY-MM-DD date string, got {value!r}")
    date.fromisoformat(value)
    return value

def _sharpe(returns: np.ndarray, ann_days: float) -> float | None:
    return compute_sharpe_ratio(returns, math.sqrt(ann_days), scale_reference=1.0)


def _check_monotonic_ts(table: pa.Table, table_name: str) -> np.ndarray:
    if table.num_rows == 0:
        return np.empty(0, dtype=np.int64)
    col = table["timestamp_utc"]
    if col.null_count > 0:
        raise ExecutionRecordError(f"{table_name}.timestamp_utc: contains {col.null_count} null value(s)")
    ts_ns = col.cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
    if len(ts_ns) > 1 and bool(np.any(ts_ns[:-1] > ts_ns[1:])):
        raise ExecutionRecordError(f"{table_name}.timestamp_utc: non-monotonic order")
    return ts_ns


@dataclass(frozen=True)
class EventAttribution:
    event_id: str; start_session: str; end_session: str; fill_count: int; cashflow_count: int
    trading_pnl: float; fees: float; cashflow_pnl: float; event_pnl: float; is_closed: bool
    daily_pnl: Mapping[str, float]
    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "daily_pnl": dict(self.daily_pnl)}


@dataclass(frozen=True)
class DropTopKResult:
    mode: DropTopKMode; k: int; total_events: int
    dropped_event_ids: tuple[str, ...]; ranked_events: tuple[EventAttribution, ...]
    dropped_pnl: float; baseline_metrics: PortfolioMetrics; adjusted_metrics: PortfolioMetrics
    window_start: str | None = None; window_end: str | None = None
    warnings: tuple[str, ...] = ()
    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "k": self.k, "total_events": self.total_events,
            "dropped_event_ids": list(self.dropped_event_ids), "ranked_events": [e.to_dict() for e in self.ranked_events],
            "dropped_pnl": self.dropped_pnl, "baseline_metrics": self.baseline_metrics.to_dict(),
            "adjusted_metrics": self.adjusted_metrics.to_dict(), "window_start": self.window_start, "window_end": self.window_end,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class DeltaSharpeResult:
    status: str; calendar_id: str; annual_trading_days: float
    n_calendar_sessions: int; n_valid_overlap: int; candidate_zero_return_days: int; benchmark_zero_return_days: int
    candidate_missing_dates: tuple[str, ...]; benchmark_missing_dates: tuple[str, ...]
    candidate_sharpe: float | None; benchmark_sharpe: float | None; blended_sharpe: float | None; delta_sharpe: float | None
    aligned_returns: pd.DataFrame
    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k in self.__dataclass_fields__ if k != "aligned_returns" and ((v := getattr(self, k)) or True)}


def _ev_acc() -> dict[str, Any]:
    return {"sessions": [], "fill_count": 0, "cf_count": 0, "trade": [], "fee": [], "cf": [], "daily": {}, "fids": set(), "deltas": []}

def _filter_session(table: pa.Table, start: str | None, end: str | None) -> pa.Table:
    if table.num_rows == 0 or (start is None and end is None):
        return table
    return table.filter(pa.array([(start is None or d >= start) and (end is None or d <= end) for d in table["session_date"].to_pylist()]))

def _slice_record(
    record: ExecutionRecord, *, session_calendar: SessionCalendar | None, bar_frequency: str | None,
    verified_fill_sessions: Mapping[str, str] | None, start: str | None, end: str | None,
) -> tuple[ExecutionRecord, list[str]]:
    _check_monotonic_ts(record.fills, "fills")
    _check_monotonic_ts(record.cashflows, "cashflows")
    eq_dates = np.array(record.equity["session_date"].to_pylist(), dtype=object)
    eq_ts_ns = record.equity["timestamp_utc"].cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
    unique_dates, _ = _group_session_dates(eq_dates)
    fill_sessions: list[str] = []
    if record.fills.num_rows > 0:
        if len(eq_ts_ns) == 0:
            raise ExecutionRecordError("fills.timestamp_utc: fills present with empty equity time axis")
        pos_idx = _resolve_fill_session_positions(
            record, unique_dates, eq_ts_ns, session_calendar=session_calendar,
            bar_frequency=bar_frequency, verified_fill_sessions=verified_fill_sessions,
        )
        fill_sessions = [str(unique_dates[i]) for i in pos_idx]
    if start is None and end is None:
        return record, fill_sessions
    f_mask = [(start is None or s >= start) and (end is None or s <= end) for s in fill_sessions]
    sliced = ExecutionRecord(
        record.metadata, record.fills.filter(pa.array(f_mask)) if record.fills.num_rows else record.fills,
        _filter_session(record.daily_positions, start, end), _filter_session(record.equity, start, end),
        _filter_session(record.costs, start, end), _filter_session(record.cashflows, start, end),
    )
    return sliced, [s for s, keep in zip(fill_sessions, f_mask) if keep]

def _validate_id_map(mapping: Mapping[str, str] | None, label: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in (mapping or {}).items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
            raise ValueError(f"{label} keys and values must be non-empty strings, got ({k!r}: {v!r})")
        out[k] = v.strip()
    return out

def _pos_at(timeline: Sequence[tuple[int, str, float | None]], ts_ns: int, session: str, *, inclusive: bool) -> float:
    key = (ts_ns, session)
    acc: list[float] = []
    for f_ts, f_sess, sq in timeline:
        if (f_ts, f_sess) <= key if inclusive else (f_ts, f_sess) < key:
            if sq is None:
                acc.clear()
            else:
                acc.append(sq)
    return math.fsum(acc)


def _build_events(
    record: ExecutionRecord, fill_sessions: Sequence[str], *,
    fill_event_map: Mapping[str, str] | None = None, cashflow_event_map: Mapping[str, str] | None = None,
    window_start: str | None = None,
) -> tuple[list[EventAttribution], list[list[tuple[str, float]]], set[str], set[str], dict[str, dict[str, Any]]]:
    f_map, cf_map = _validate_id_map(fill_event_map, "fill_event_map"), _validate_id_map(cashflow_event_map, "cashflow_event_map")
    fills = record.fills
    fill_ts = _check_monotonic_ts(fills, "fills")
    rt_pos, rt_seq, fill_legs, sg_eids, mapped_eids = {}, {}, [], set(), set()
    accs: dict[str, dict[str, Any]] = {}
    inst_state: dict[tuple[str, str], list[float]] = {}
    timeline: dict[str, dict[str, list[tuple[int, str, float | None]]]] = {}
    liq_fill_groups: dict[tuple[str, int, str], list[tuple[str, bool]]] = {}

    fill_kinds = (
        fills["fill_kind"].to_pylist()
        if "fill_kind" in fills.column_names
        else [None] * fills.num_rows
    )
    for fid, fkind, inst, side, sg, ts_ns, qty, px, mult, fee, sess in zip(
        fills["fill_id"].to_pylist(), fill_kinds, fills["instrument_id"].to_pylist(), fills["side"].to_pylist(),
        fills["spread_group_id"].to_pylist(), fill_ts, fills["qty"].to_pylist(), fills["price"].to_pylist(),
        fills["multiplier"].to_pylist(), fills["fee"].to_pylist(), fill_sessions,
    ):
        qty_f, fee_f = float(qty), float(fee)
        if qty_f < 0.0:
            raise ExecutionRecordError(f"fills.qty: must be >= 0, got {qty!r}")
        sign = 1.0 if side.upper() == "BUY" else -1.0
        sq = sign * qty_f
        is_liq = (fkind in ("liquidation_close", "liquidation_open")) if fkind is not None else fid.startswith("liq-")
        liq_full_flat = False
        # Event key priority: fills.spread_group_id > pre-liquidation ownership check > explicit fill_event_map > round-trip.
        if sg is not None and sg.strip():
            eid = sg.strip()
            sg_eids.add(eid)
            legs = [(eid, sq, fee_f, 1.0)]
        else:
            liq_sole_eid: str | None = None
            if is_liq:
                active_states = sorted((e, p) for (e, i), (p, _) in inst_state.items() if i == inst and abs(p) > _EPS)
                active_all = [e for e, _ in active_states]
                has_named = any(e in sg_eids or e in mapped_eids for e in active_all)
                if len(active_states) >= 2 and has_named:
                    raise ValueError(
                        f"Cannot perform exact per-group drop-Top-k attribution when ungrouped liquidation "
                        f"{fid!r} closes shared multi-group position on {inst!r} (active groups: {active_all})"
                    )
                if len(active_states) == 1 and has_named:
                    sole_eid, sole_pos = active_states[0]
                    if sole_pos * sq < 0.0 and math.isclose(abs(sole_pos), qty_f, rel_tol=1e-9, abs_tol=_EPS):
                        liq_sole_eid = sole_eid
                    elif fid not in f_map:
                        raise ValueError(
                            f"Cannot attribute ungrouped liquidation {fid!r} on {inst!r} to sole active group "
                            f"{sole_eid!r}: position={sole_pos!r}, fill_qty={sq!r}"
                        )
            if liq_sole_eid is not None:
                liq_full_flat = True
                legs = [(liq_sole_eid, sq, fee_f, 1.0)]
            elif fid in f_map:
                eid = f_map[fid]
                mapped_eids.add(eid)
                legs = [(eid, sq, fee_f, 1.0)]
            else:
                seq = rt_seq.get(inst, 0)
                prev_dec = rt_pos.get(inst, Decimal(0))
                dec_sq = Decimal(str(qty)) if sign > 0 else -Decimal(str(qty))
                new_dec = prev_dec + dec_sq
                if prev_dec != 0 and prev_dec * new_dec < 0:
                    c_dec, o_dec = abs(prev_dec), abs(new_dec)
                    c_frac = float(c_dec / abs(dec_sq))
                    o_frac = 1.0 - c_frac
                    legs = [(f"rt:{inst}:{seq}", sign * float(c_dec), fee_f * c_frac, c_frac),
                            (f"rt:{inst}:{seq + 1}", sign * float(o_dec), fee_f * o_frac, o_frac)]
                    rt_seq[inst] = seq + 1
                else:
                    legs = [(f"rt:{inst}:{seq}", sq, fee_f, 1.0)]
                    if new_dec == 0:
                        rt_seq[inst] = seq + 1
                rt_pos[inst] = new_dec
        if is_liq:
            liq_fill_groups.setdefault((inst, int(ts_ns), sess), []).extend((e, liq_full_flat) for e, _, _, _ in legs)

        fill_legs.append([(eid, frac) for eid, _, _, frac in legs])
        in_win = window_start is None or sess >= window_start
        for eid, leg_sq, leg_fee, _ in legs:
            st = inst_state.setdefault((eid, inst), [0.0, 0.0])
            pos, avg_px = st
            acc = accs.setdefault(eid, _ev_acc())
            acc["sessions"].append(sess)
            acc["fids"].add(fid)
            tl_entries = timeline.setdefault(inst, {}).setdefault(eid, [])
            if liq_full_flat:
                acc["deltas"].append((sess, inst, -pos))
                tl_entries.append((int(ts_ns), sess, None))
                new_pos = 0.0
            else:
                acc["deltas"].append((sess, inst, leg_sq))
                tl_entries.append((int(ts_ns), sess, leg_sq))
                new_pos = pos + leg_sq
            # Post-hoc attribution realizes price PnL on closing fills; use mode='counterfactual_rerun' for multi-day MTM.
            if abs(pos) <= _EPS or pos * leg_sq > 0.0:
                realized = 0.0
                new_avg = (abs(pos) * avg_px + abs(leg_sq) * float(px)) / abs(new_pos) if abs(new_pos) > _EPS else 0.0
            else:
                realized = (float(px) - avg_px) * min(abs(pos), abs(leg_sq)) * (1.0 if pos > 0.0 else -1.0) * float(mult)
                new_avg = 0.0 if abs(new_pos) <= _EPS else (float(px) if new_pos * pos < 0.0 else avg_px)
            st[0], st[1] = (0.0 if abs(new_pos) <= _EPS else new_pos), new_avg
            if in_win:
                acc["fill_count"] += 1
                if realized != 0.0:
                    acc["trade"].append(realized)
                    acc["daily"].setdefault(sess, []).append(realized)
                if leg_fee != 0.0:
                    acc["fee"].append(leg_fee)
                    acc["daily"].setdefault(sess, []).append(-leg_fee)

    ev_open = {eid for (eid, _), (pos, _) in inst_state.items() if abs(pos) > _EPS}
    cfs = record.cashflows
    if cfs.num_rows > 0:
        cf_ts = _check_monotonic_ts(cfs, "cashflows")
        bounds = {eid: (min(a["sessions"]), max(a["sessions"])) for eid, a in accs.items()}
        liq_cf_idx: dict[tuple[str, int, str, str], int] = {}
        for cid, ts_j, sess_j, inst_j, kind_j, amt_j, fx_j in zip(
            cfs["cashflow_id"].to_pylist(), cf_ts, cfs["session_date"].to_pylist(),
            cfs["instrument_id"].to_pylist(), cfs["kind"].to_pylist(),
            cfs["amount"].to_pylist(), cfs["fx_rate_to_base"].to_pylist(),
        ):
            pnl_j, targets, kind_l = float(amt_j) * float(fx_j), [], kind_j.strip().lower()
            if kind_l in ("liquidation", "insurance_fund") and inst_j is not None and inst_j in timeline:
                liq_key = (inst_j, int(ts_j), sess_j)
                if matched_groups := liq_fill_groups.get(liq_key):
                    distinct_owners = sorted({owner for owner, _ in matched_groups})
                    if kind_l == "insurance_fund" and len(distinct_owners) >= 2:
                        if cid in cf_map:
                            targets = [(cf_map[cid], 1.0)]
                        else:
                            raise ValueError(
                                f"Cannot attribute unmapped insurance_fund cashflow {cid!r} on {inst_j!r} "
                                f"({sess_j}) across multiple liquidated groups {distinct_owners}; provide cashflow_event_map"
                            )
                    else:
                        idx_key = (*liq_key, kind_l)
                        idx = liq_cf_idx.get(idx_key, 0)
                        liq_cf_idx[idx_key] = idx + 1
                        owner, verified_owner = matched_groups[min(idx, len(matched_groups) - 1)]
                        targets = [(owner, 1.0)] if verified_owner else ([(cf_map[cid], 1.0)] if cid in cf_map else [(owner, 1.0)])
                else:
                    cmap = timeline[inst_j]
                    # Evaluate pre-liquidation positions first so same-ns reopens never absorb old liquidation fees.
                    pre_active = [(e, abs(p)) for e in sorted(cmap) if abs(p := _pos_at(cmap[e], int(ts_j), sess_j, inclusive=False)) > _EPS]
                    active = (
                        pre_active
                        or [(e, abs(p)) for e in sorted(cmap) if abs(p := _pos_at(cmap[e], int(ts_j), sess_j, inclusive=True)) > _EPS]
                        or [(e, 1.0) for e in sorted(cmap) if bounds[e][0] <= sess_j <= bounds[e][1]]
                    )
                    shared_all = sorted(e for e, _ in active)
                    if len(shared_all) >= 2 and any(e in sg_eids or e in mapped_eids for e in shared_all):
                        raise ValueError(
                            f"Cannot perform exact per-group drop-Top-k attribution when ungrouped liquidation "
                            f"cashflow {cid!r} hits shared multi-group position on {inst_j!r} (active groups: {shared_all})"
                        )
                    if len(pre_active) == 1 and (pre_active[0][0] in sg_eids or pre_active[0][0] in mapped_eids):
                        targets = [(pre_active[0][0], 1.0)]
                    elif cid in cf_map:
                        targets = [(cf_map[cid], 1.0)]
                    elif active:
                        tot_w = math.fsum(w for _, w in active)
                        targets = [(e, w / tot_w) for e, w in active]
            elif cid in cf_map:
                targets = [(cf_map[cid], 1.0)]
            elif inst_j is not None and inst_j in timeline:
                cmap = timeline[inst_j]
                if kind_l == "funding":
                    # Funding settles strictly on pre-fill position: (ts_ns, session) < (ts_j, sess_j); same-session funding precedes same-ns fills.
                    active = [(e, abs(p)) for e in sorted(cmap) if abs(p := _pos_at(cmap[e], int(ts_j), sess_j, inclusive=False)) > _EPS]
                else:
                    active = (
                        [(e, abs(p)) for e in sorted(cmap) if abs(p := _pos_at(cmap[e], int(ts_j), sess_j, inclusive=True)) > _EPS]
                        or [(e, abs(p)) for e in sorted(cmap) if abs(p := _pos_at(cmap[e], int(ts_j), sess_j, inclusive=False)) > _EPS]
                        or [(e, 1.0) for e in sorted(cmap) if bounds[e][0] <= sess_j <= bounds[e][1]]
                    )
                if active:
                    tot_w = math.fsum(w for _, w in active)
                    targets = [(e, w / tot_w) for e, w in active]
            in_win = window_start is None or sess_j >= window_start
            for eid, w in targets:
                acc = accs.setdefault(eid, _ev_acc())
                acc["sessions"].append(sess_j)
                if in_win:
                    acc["cf_count"] += 1
                    share = pnl_j * w
                    acc["cf"].append(share)
                    acc["daily"].setdefault(sess_j, []).append(share)

    out = [
        EventAttribution(
            eid, min(a["sessions"]), max(a["sessions"]), a["fill_count"], a["cf_count"],
            (tr := _nz(math.fsum(a["trade"]))), (fe := _nz(math.fsum(a["fee"]))), (cfp := _nz(math.fsum(a["cf"]))),
            _nz(math.fsum((tr, -fe, cfp))), eid not in ev_open,
            {s: _nz(math.fsum(ps)) for s, ps in sorted(a["daily"].items())},
        )
        for eid, a in sorted(accs.items())
        if window_start is None or max(a["sessions"]) >= window_start
    ]
    out.sort(key=lambda e: (-e.event_pnl, e.event_id))
    return out, fill_legs, sg_eids, mapped_eids, accs


def _adjust_positions(daily_positions: pa.Table, win_dates: Sequence[str], dropped_deltas: Sequence[tuple[str, str, float]]) -> pa.Table:
    if not dropped_deltas:
        return daily_positions
    pos_map = {(d, i): float(q) for d, i, q in zip(daily_positions["session_date"].to_pylist(), daily_positions["instrument_id"].to_pylist(), daily_positions["qty"].to_pylist())}
    by_inst: dict[str, list[tuple[str, float]]] = {}
    for sess, inst, dq in dropped_deltas:
        by_inst.setdefault(inst, []).append((sess, dq))
    for inst, items in by_inst.items():
        items.sort(key=lambda x: x[0])
        idx, run = 0, 0.0
        for d in win_dates:
            while idx < len(items) and items[idx][0] <= d:
                run += items[idx][1]
                idx += 1
            if abs(run) > _EPS:
                pos_map[(d, inst)] = pos_map.get((d, inst), 0.0) - run
    rows = [{"session_date": d, "instrument_id": i, "qty": q} for (d, i), q in sorted(pos_map.items()) if abs(q) > _EPS]
    schema = TABLE_SCHEMAS["daily_positions"]
    return pa.Table.from_pylist(rows, schema=schema) if rows else pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)

def _adjust_fills(fills: pa.Table, fill_sessions: Sequence[str], fill_legs: Sequence[Sequence[tuple[str, float]]], drop_set: set[str]) -> tuple[pa.Table, dict[str, str] | None]:
    if fills.num_rows == 0:
        return fills, None
    keep_rows, vmap = [], {}
    for row, sess, legs in zip(fills.to_pylist(), fill_sessions, fill_legs):
        if (k_frac := math.fsum(frac for eid, frac in legs if eid not in drop_set)) > _EPS:
            if k_frac < 1.0 - _EPS:
                row = {**row, "qty": float(row["qty"]) * k_frac, "fee": float(row["fee"]) * k_frac}
            keep_rows.append(row)
            vmap[row["fill_id"]] = sess
    schema = TABLE_SCHEMAS["fills"]
    return (pa.Table.from_pylist(keep_rows, schema=schema), vmap) if keep_rows else (pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema), None)


def _attribution_warnings(
    accs: Mapping[str, Mapping[str, Any]], all_sessions: Sequence[str], window_start: str | None,
) -> tuple[str, ...]:
    multi_day: list[str] = []
    unclosed: list[str] = []
    for eid in sorted(accs):
        by_inst_sess: dict[str, dict[str, list[float]]] = {}
        for sess, inst, dq in accs[eid]["deltas"]:
            by_inst_sess.setdefault(inst, {}).setdefault(sess, []).append(dq)
        has_carry_in, is_open = False, False
        for sess_map in by_inst_sess.values():
            pos = 0.0
            for s in all_sessions:
                if abs(pos) > _EPS and (window_start is None or s >= window_start):
                    has_carry_in = True
                if dqs := sess_map.get(s):
                    pos = math.fsum((pos, *dqs))
                    if abs(pos) <= _EPS:
                        pos = 0.0
            if abs(pos) > _EPS:
                is_open = True
        if has_carry_in:
            multi_day.append(eid)
        if is_open:
            unclosed.append(eid)
    warnings_list: list[str] = []
    if multi_day:
        warnings_list.append(
            f"multi_day_mtm: post-hoc attribution realizes price PnL on closing fills only for multi-day event(s) "
            f"{multi_day}; intermediate session MTM is not removed (use mode='counterfactual_rerun' for exact path)."
        )
    if unclosed:
        warnings_list.append(
            f"unclosed_events: post-hoc attribution omits unrealized MTM PnL for unclosed event(s) "
            f"{unclosed}; ranking and adjusted metrics are approximate (use mode='counterfactual_rerun' for exact path)."
        )
    return tuple(warnings_list)


def analyze_drop_top_k(
    record: ExecutionRecord, *, k: int, book: float, capital_base: float,
    mode: DropTopKMode = "attribution", counterfactual_record: ExecutionRecord | None = None,
    session_calendar: SessionCalendar | None = None, bar_frequency: str | None = None,
    verified_fill_sessions: Mapping[str, str] | None = None, annual_trading_days: float | None = None,
    fill_event_map: Mapping[str, str] | None = None, cashflow_event_map: Mapping[str, str] | None = None,
    window_start: str | None = None, window_end: str | None = None, dropped_event_ids: Sequence[str] | None = None,
) -> DropTopKResult:
    """Compute event-level ``drop-Top-k`` in explicit ``attribution`` or ``counterfactual_rerun`` mode."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    if mode not in ("attribution", "counterfactual_rerun") or (mode == "attribution") == (counterfactual_record is not None):
        raise ValueError("Invalid mode or mismatched counterfactual_record")
    w_start = _check_date(window_start, "window_start") if window_start is not None else None
    w_end = _check_date(window_end, "window_end") if window_end is not None else None
    if w_start is not None and w_end is not None and w_start > w_end:
        raise ValueError(f"window_start ({w_start}) must be <= window_end ({w_end})")

    # Truncate strictly at <= w_end first (I1 prefix invariance), keeping pre-w_start fills for cost basis.
    prefix_rec, prefix_sessions = _slice_record(record, session_calendar=session_calendar, bar_frequency=bar_frequency, verified_fill_sessions=verified_fill_sessions, start=None, end=w_end)
    ranked, prefix_legs, sg_eids, mapped_eids, accs = _build_events(prefix_rec, prefix_sessions, fill_event_map=fill_event_map, cashflow_event_map=cashflow_event_map, window_start=w_start)
    dropped = ranked[:k]
    expected_ids = tuple(e.event_id for e in dropped)
    if dropped_event_ids is not None and tuple(str(x) for x in dropped_event_ids) != expected_ids:
        raise ValueError(f"dropped_event_ids does not match deterministic Top-{k} ranking {expected_ids!r}")

    win_mask = [w_start is None or s >= w_start for s in prefix_sessions]
    win_rec = prefix_rec if w_start is None else ExecutionRecord(
        prefix_rec.metadata, prefix_rec.fills.filter(pa.array(win_mask)) if prefix_rec.fills.num_rows else prefix_rec.fills,
        _filter_session(prefix_rec.daily_positions, w_start, None), _filter_session(prefix_rec.equity, w_start, None),
        _filter_session(prefix_rec.costs, w_start, None), _filter_session(prefix_rec.cashflows, w_start, None),
    )
    win_sessions, win_legs = [s for s, k_ in zip(prefix_sessions, win_mask) if k_], [lg for lg, k_ in zip(prefix_legs, win_mask) if k_]
    m_kw: dict[str, Any] = dict(book=book, capital_base=capital_base, session_calendar=session_calendar, bar_frequency=bar_frequency, annual_trading_days=annual_trading_days)
    base_vmap = dict(zip(win_rec.fills["fill_id"].to_pylist(), win_sessions)) if win_rec.fills.num_rows else None
    base_pm = compute_record_metrics(win_rec, verified_fill_sessions=base_vmap, **m_kw)
    dropped_pnl = _nz(math.fsum(e.event_pnl for e in dropped))

    warnings: tuple[str, ...] = ()
    if mode == "attribution":
        drop_set = set(expected_ids)
        base_daily: dict[str, list[float]] = {}
        for d, p in zip(win_rec.equity["session_date"].to_pylist(), win_rec.equity["pnl"].to_pylist()):
            base_daily.setdefault(d, []).append(float(p))
        for e in dropped:
            if orphan := sorted(set(e.daily_pnl) - set(base_daily)):
                raise ExecutionRecordError(f"Dropped event {e.event_id!r} references session(s) missing from equity: {orphan}")
        adj_daily = {d: _nz(math.fsum((*ps, *(-e.daily_pnl[d] for e in dropped if d in e.daily_pnl)))) for d, ps in base_daily.items()}
        adj_fills, adj_vmap = _adjust_fills(win_rec.fills, win_sessions, win_legs, drop_set)
        adj_pos = _adjust_positions(win_rec.daily_positions, sorted(base_daily), [it for eid in expected_ids for it in accs[eid]["deltas"]])
        adj_rec = ExecutionRecord(win_rec.metadata, adj_fills, adj_pos, win_rec.equity, win_rec.costs, win_rec.cashflows)
        adj_pm = compute_record_metrics(adj_rec, verified_daily_pnl=adj_daily if win_rec.equity.num_rows else None, verified_fill_sessions=adj_vmap, **m_kw)
        all_sessions = sorted({*prefix_rec.equity["session_date"].to_pylist(), *(s for a in accs.values() for s, _, _ in a["deltas"])})
        warnings = _attribution_warnings(accs, all_sessions, w_start)
    else:
        assert counterfactual_record is not None
        cf_win, cf_sessions = _slice_record(counterfactual_record, session_calendar=session_calendar, bar_frequency=bar_frequency, verified_fill_sessions=None, start=w_start, end=w_end)
        if expected_ids:
            if (dropped_sg := set(expected_ids) & sg_eids) and cf_win.fills.num_rows > 0:
                if leaked := sorted(dropped_sg & {s.strip() for s in cf_win.fills["spread_group_id"].to_pylist() if s and s.strip()}):
                    raise ValueError(f"counterfactual_record still contains dropped spread_group_id(s): {leaked}")
            if (dropped_m := set(expected_ids) & mapped_eids) and cf_win.fills.num_rows > 0:
                cf_sigs = set(zip(cf_win.fills["fill_id"].to_pylist(), cf_win.fills["timestamp_utc"].to_pylist(), cf_win.fills["instrument_id"].to_pylist(), cf_win.fills["side"].to_pylist()))
                base_sigs = {sig for fid, *rest in zip(win_rec.fills["fill_id"].to_pylist(), win_rec.fills["timestamp_utc"].to_pylist(), win_rec.fills["instrument_id"].to_pylist(), win_rec.fills["side"].to_pylist()) if fid in set().union(*(accs[e]["fids"] for e in dropped_m)) and ((sig := (fid, *rest)) or True)}
                if base_sigs & cf_sigs:
                    raise ValueError("counterfactual_record still contains fill(s) mapped to dropped events")
            if unverified := [eid for eid in expected_ids if eid not in sg_eids and eid not in mapped_eids]:
                raise ValueError(f"mode='counterfactual_rerun' requires stable fills.spread_group_id or fill_event_map; auto round-trip events {unverified} are only supported in mode='attribution'")
        cf_vmap = dict(zip(cf_win.fills["fill_id"].to_pylist(), cf_sessions)) if cf_win.fills.num_rows else None
        adj_pm = compute_record_metrics(cf_win, verified_fill_sessions=cf_vmap, **m_kw)
    return DropTopKResult(mode, k, len(ranked), expected_ids, tuple(ranked), dropped_pnl, base_pm, adj_pm, w_start, w_end, warnings)


def _align_returns(
    source: ExecutionRecord | pd.Series, *, label: str, session_calendar: SessionCalendar,
    expected_dates: list[str], capital_base: float | None, rebalance: RebalanceRule = "daily",
    start_date: str | None = None, end_date: str | None = None,
) -> np.ndarray:
    expected_set = set(expected_dates)
    if isinstance(source, ExecutionRecord):
        if source.metadata.calendar_id is not None and source.metadata.calendar_id != session_calendar.calendar_id:
            raise ValueError(f"{label} calendar_id mismatch: {source.metadata.calendar_id!r} != {session_calendar.calendar_id!r}")
        cap = _check_finite(capital_base, f"{label}_capital_base", positive=True) if capital_base is not None else None
        eq = source.equity
        if eq.num_rows == 0:
            if cap is None:
                raise ValueError(f"{label}: empty equity requires explicit {label}_capital_base")
            return np.full(len(expected_dates), np.nan, dtype=np.float64)
        has_clock = hasattr(session_calendar, "_intervals")
        eq_ts_ns = eq["timestamp_utc"].cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
        by_date: dict[str, list[tuple[int, int, float, float]]] = {}
        for idx, (raw_ts, t_ns, d, raw_e, raw_p) in enumerate(zip(
            eq["timestamp_utc"].to_pylist(), eq_ts_ns, eq["session_date"].to_pylist(),
            eq["equity"].to_pylist(), eq["pnl"].to_pylist(),
        )):
            if rebalance == "buy_and_hold" and ((start_date is not None and d < start_date) or (end_date is not None and d > end_date)):
                continue
            p_f, e_f = float(raw_p), float(raw_e)
            if d not in expected_set or not math.isfinite(p_f):
                raise ValueError(f"{label} invalid session_date/pnl ({d!r}, {raw_p!r}) for {session_calendar.calendar_id!r}")
            if rebalance == "buy_and_hold" and not math.isfinite(e_f):
                raise ValueError(f"{label} non-finite equity ({raw_e!r}) on session {d!r}")
            if has_clock:
                owners = set()
                for freq in ("1d", None):
                    try:
                        if (s_obj := session_calendar.session_at(raw_ts, frequency=freq) if freq else session_calendar.session_at(raw_ts)) is not None:
                            owners.add(s_obj.session_date)
                    except (CalendarCoverageError, ValueError):
                        pass
                if d not in owners:
                    raise ValueError(f"{label} equity.timestamp_utc {raw_ts!r} does not belong to session_date {d!r} in {session_calendar.calendar_id!r}")
            by_date.setdefault(d, []).append((int(t_ns), idx, e_f, p_f))
        if not by_date:
            if cap is None:
                raise ValueError(f"{label}: empty equity in window requires explicit {label}_capital_base")
            return np.full(len(expected_dates), np.nan, dtype=np.float64)
        if rebalance == "daily":
            if cap is None:
                cap = _check_finite(float(eq["equity"][0].as_py()) - float(eq["pnl"][0].as_py()), f"{label}_capital_base", positive=True)
            return pd.Series(
                {d: math.fsum(r[3] for r in rows) / cap for d, rows in by_date.items()}, dtype=np.float64,
            ).reindex(expected_dates).to_numpy(dtype=np.float64)
        # buy_and_hold: per-session opening-equity returns r_t = pnl_t / eq_{t-1}, without bridging missing sessions.
        out = np.full(len(expected_dates), np.nan, dtype=np.float64)
        prev_eq: float | None = None
        shift: float | None = None
        last_idx = len(expected_dates) - 1
        for i, d in enumerate(expected_dates):
            if d not in by_date:
                prev_eq = None
                continue
            rows = sorted(by_date[d], key=lambda r: (r[0], r[1]))
            raw_open = rows[0][2] - rows[0][3]
            raw_close = rows[-1][2]
            sess_pnl = math.fsum(r[3] for r in rows)
            if shift is None:
                shift = (cap - raw_open) if cap is not None else 0.0
            open_eq = prev_eq if prev_eq is not None else (raw_open + shift)
            close_eq = raw_close + shift
            if not math.isfinite(open_eq) or open_eq <= 0.0:
                raise ValueError(f"{label} non-positive or non-finite opening equity ({open_eq!r}) on session {d!r}")
            for j, (_, _, r_eq, _) in enumerate(rows):
                adj_eq = r_eq + shift
                is_final_row = i == last_idx and j == len(rows) - 1
                if not math.isfinite(adj_eq) or adj_eq < -_EPS or (adj_eq <= _EPS and not is_final_row):
                    raise ValueError(f"{label} non-positive or non-finite equity ({adj_eq!r}) on session {d!r}")
            implied_close = open_eq + sess_pnl
            if not math.isfinite(close_eq) or not math.isfinite(implied_close):
                raise ValueError(f"{label} non-finite closing equity on session {d!r}")
            if close_eq < -_EPS or implied_close < -_EPS:
                raise ValueError(f"{label} negative closing equity ({close_eq!r}) on session {d!r}")
            is_zero_close = close_eq <= _EPS or implied_close <= _EPS
            if is_zero_close and i < last_idx:
                raise ValueError(f"{label} non-positive closing equity ({close_eq!r}) before final session on {d!r}")
            ret = sess_pnl / open_eq
            if not math.isfinite(ret):
                raise ValueError(f"{label} non-finite return ({ret!r}) on session {d!r}")
            out[i] = _nz(ret)
            prev_eq = 0.0 if is_zero_close else close_eq
        return out

    if not isinstance(source, pd.Series):
        raise TypeError(f"{label} must be ExecutionRecord or pandas.Series, got {type(source).__name__}")
    if (ser_cal := source.attrs.get("calendar_id")) is not None and str(ser_cal) != session_calendar.calendar_id:
        raise ValueError(f"{label} calendar_id mismatch: {ser_cal!r} != {session_calendar.calendar_id!r}")
    norm_dates, keep_idx, seen = [], [], set()
    for pos, v in enumerate(source.index):
        d_str = (
            _check_date(v, f"{label}.index") if isinstance(v, str) else
            v.strftime("%Y-%m-%d") if (isinstance(v, pd.Timestamp) and not pd.isna(v) and v.tzinfo is None and v == v.normalize()) else
            v.isoformat() if (isinstance(v, date) and not hasattr(v, "hour")) else ""
        )
        if not d_str:
            raise ValueError(f"{label} invalid/duplicate/non-session date {v!r} for {session_calendar.calendar_id!r}")
        if rebalance == "buy_and_hold" and ((start_date is not None and d_str < start_date) or (end_date is not None and d_str > end_date)):
            continue
        if d_str in seen or d_str not in expected_set:
            raise ValueError(f"{label} invalid/duplicate/non-session date {v!r} for {session_calendar.calendar_id!r}")
        seen.add(d_str)
        norm_dates.append(d_str)
        keep_idx.append(pos)
    vals = pd.to_numeric(source.iloc[keep_idx], errors="raise").to_numpy(dtype=np.float64, copy=True) if keep_idx else np.array([], dtype=np.float64)
    if bool(np.isinf(vals).any()):
        raise ValueError(f"{label} contains non-finite (+/-inf) return values")
    out = pd.Series(vals, index=norm_dates, dtype=np.float64).reindex(expected_dates).to_numpy(dtype=np.float64)
    if rebalance == "buy_and_hold":
        last_idx = len(expected_dates) - 1
        for i, (d, r_val) in enumerate(zip(expected_dates, out)):
            if not math.isfinite(float(r_val)):
                continue
            if float(r_val) < -1.0 - _EPS:
                raise ValueError(f"{label} return ({r_val!r}) implies negative equity on session {d!r}")
            if float(r_val) <= -1.0 + _EPS and i < last_idx:
                raise ValueError(f"{label} return ({r_val!r}) implies non-positive equity before final session on {d!r}")
    return out

def _date_only_weekly_dates(
    session_calendar: SessionCalendar, s_date: str | None, e_date: str | None,
) -> list[str]:
    win_start, win_end = session_calendar.validate_coverage(
        session_calendar.start if s_date is None else s_date,
        session_calendar.end if e_date is None else e_date,
    )
    all_sessions = session_calendar.sessions()
    if not all_sessions.size:
        return []
    by_week: dict[pd.Timestamp, list[pd.Timestamp]] = {}
    for ts in all_sessions:
        monday = ts - pd.Timedelta(days=int(ts.weekday()))
        by_week.setdefault(monday, []).append(ts)
    cal_start, cal_end = session_calendar.start, session_calendar.end
    weekdays = {int(ts.weekday()) for ts in all_sessions}
    min_wd, max_wd = min(weekdays), max(weekdays)
    ref_id = "XSHG" if session_calendar.calendar_id == VERIFIED_XSHG else session_calendar.calendar_id

    def _week_covered(monday: pd.Timestamp) -> bool:
        sunday = monday + pd.Timedelta(days=6)
        if cal_start <= monday and sunday <= cal_end:
            return True
        try:
            ref_sessions = SessionCalendar(ref_id, monday, sunday).sessions()
        except (KeyError, ValueError, RuntimeError):
            return cal_start <= monday + pd.Timedelta(days=min_wd) and monday + pd.Timedelta(days=max_wd) <= cal_end
        return all(cal_start <= ts <= cal_end for ts in ref_sessions)

    return [
        week[-1].strftime("%Y-%m-%d")
        for monday, week in sorted(by_week.items())
        if win_start <= week[-1] <= win_end and _week_covered(monday)
    ]


def _blend_returns(r_base: np.ndarray, r_cand: np.ndarray, *, w_base: float, w_cand: float, rebalance: RebalanceRule) -> np.ndarray:
    if rebalance == "daily":
        return (w_base * r_base if w_base != 0.0 else 0.0) + (w_cand * r_cand if w_cand != 0.0 else 0.0)
    out = np.full(len(r_base), np.nan, dtype=np.float64)
    wb, wc, cash = w_base, w_cand, 1.0 - (w_base + w_cand)
    for i, (rb, rc) in enumerate(zip(r_base, r_cand)):
        if (w_base != 0.0 and not math.isfinite(float(rb))) or (w_cand != 0.0 and not math.isfinite(float(rc))):
            break
        if not math.isfinite(prev_w := cash + wb + wc) or prev_w <= 0.0:
            return out
        wb, wc = (wb * (1.0 + float(rb)) if w_base != 0.0 else wb), (wc * (1.0 + float(rc)) if w_cand != 0.0 else wc)
        out[i] = (cash + wb + wc - prev_w) / prev_w
    return out


def compute_delta_sharpe(
    candidate: ExecutionRecord | pd.Series, benchmark: ExecutionRecord | pd.Series, *,
    session_calendar: SessionCalendar, start_date: str | None = None, end_date: str | None = None,
    candidate_capital_base: float | None = None, benchmark_capital_base: float | None = None,
    w_base: float = 0.0, w_cand: float = 1.0, rebalance: RebalanceRule = "daily",
    missing_policy: MissingPolicy = "propagate_nan", bar_frequency: str | None = None,
) -> DeltaSharpeResult:
    """Compute ``ΔSR = SR(blended) - SR(benchmark)`` on one frozen declarative calendar axis.

    Return basis by ``rebalance``:
    - ``daily``: ``ExecutionRecord`` uses fixed-capital daily returns ``sum(pnl_t) / capital_base``
      (defaulting to ``equity_0 - pnl_0``); ``pd.Series`` inputs are used directly as daily returns.
    - ``buy_and_hold``: ``ExecutionRecord`` aggregates per-session PnL and divides by prior valid
      closing equity (opening session derived from ``equity_0 - pnl_0``; explicit ``*_capital_base``
      rebases the window equity path by ``capital_base - (equity_0 - pnl_0)``), without bridging
      missing sessions; ``pd.Series`` inputs are treated directly as per-session period returns.
      Both ``candidate`` and ``benchmark`` use the identical basis before blending.
    """
    if not isinstance(session_calendar, SessionCalendar):
        raise TypeError(f"session_calendar must be a SessionCalendar, got {type(session_calendar).__name__}")
    wb, wc = _check_finite(w_base, "w_base"), _check_finite(w_cand, "w_cand")
    if (wb == 0.0 and wc == 0.0) or rebalance not in ("daily", "buy_and_hold") or missing_policy not in ("propagate_nan", "raise", "pairwise"):
        raise ValueError(f"Invalid weights/rebalance/missing_policy: ({wb}, {wc}, {rebalance!r}, {missing_policy!r})")
    s_date = _check_date(start_date, "start_date") if start_date is not None else None
    e_date = _check_date(end_date, "end_date") if end_date is not None else None
    if s_date is not None and e_date is not None and s_date > e_date:
        raise ValueError(f"start_date ({s_date}) must be <= end_date ({e_date})")

    ann_days = _resolve_annual_trading_days(
        session_calendar=session_calendar, bar_frequency=bar_frequency,
    )
    if bar_frequency is not None and Frequency.parse(bar_frequency).kind == "week":
        if hasattr(session_calendar, "_intervals"):
            grid = session_calendar.bar_grid(bar_frequency, s_date, e_date)
            expected_dates = [str(d) for d in grid["session_id"].tolist()]
        else:
            expected_dates = _date_only_weekly_dates(session_calendar, s_date, e_date)
    else:
        expected_dates = [ts.strftime("%Y-%m-%d") for ts in session_calendar.sessions(s_date, e_date)]
    cand_arr = _align_returns(
        candidate, label="candidate", session_calendar=session_calendar, expected_dates=expected_dates,
        capital_base=candidate_capital_base, rebalance=rebalance, start_date=s_date, end_date=e_date,
    )
    bench_arr = _align_returns(
        benchmark, label="benchmark", session_calendar=session_calendar, expected_dates=expected_dates,
        capital_base=benchmark_capital_base, rebalance=rebalance, start_date=s_date, end_date=e_date,
    )
    cand_missing = tuple(d for d, ok in zip(expected_dates, np.isfinite(cand_arr)) if not ok)
    bench_missing = tuple(d for d, ok in zip(expected_dates, np.isfinite(bench_arr)) if not ok)
    valid_both = np.isfinite(cand_arr) & np.isfinite(bench_arr)
    has_missing = bool(cand_missing or bench_missing)
    if missing_policy == "raise" and has_missing:
        raise ValueError(f"Missing observations on {session_calendar.calendar_id!r}: candidate={list(cand_missing)}, benchmark={list(bench_missing)}")

    blend_arr = _blend_returns(bench_arr, cand_arr, w_base=wb, w_cand=wc, rebalance=rebalance)
    aligned_df = pd.DataFrame({"candidate": cand_arr, "benchmark": bench_arr, "blended": blend_arr}, index=pd.Index(expected_dates, name="session_date"))
    bah_gap = rebalance == "buy_and_hold" and ((wb != 0.0 and bool(bench_missing)) or (wc != 0.0 and bool(cand_missing)))
    use_pw = missing_policy == "pairwise" and has_missing and not bah_gap
    c_u, b_u = (cand_arr[valid_both], bench_arr[valid_both]) if use_pw else (cand_arr, bench_arr)
    bl_u = blend_arr[valid_both] if use_pw else blend_arr
    cand_sr = None if (not use_pw and cand_missing) else _sharpe(c_u, ann_days)
    bench_sr = None if (not use_pw and bench_missing) else _sharpe(b_u, ann_days)
    blend_sr = None if (bah_gap or bool(np.any(~np.isfinite(bl_u)))) else _sharpe(bl_u, ann_days)
    delta_sr = None if (blend_sr is None or bench_sr is None) else float(blend_sr - bench_sr)
    status = "missing_observations" if ((missing_policy == "propagate_nan" and has_missing) or bah_gap) else (("ok_pairwise_excluded_missing" if has_missing else "ok") if delta_sr is not None else "insufficient_variance")

    return DeltaSharpeResult(
        status, session_calendar.calendar_id, ann_days, len(expected_dates), int(np.sum(valid_both)),
        int(np.sum(np.isfinite(cand_arr) & (cand_arr == 0.0))), int(np.sum(np.isfinite(bench_arr) & (bench_arr == 0.0))),
        cand_missing, bench_missing, cand_sr, bench_sr, blend_sr, delta_sr, aligned_df,
    )


__all__ = ["DeltaSharpeResult", "DropTopKMode", "DropTopKResult", "EventAttribution", "MissingPolicy", "RebalanceRule", "analyze_drop_top_k", "compute_delta_sharpe"]
