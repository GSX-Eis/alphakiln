"""Pure-function portfolio post-processing for ``execution_record.v2`` artifacts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
import math, re
from typing import Any, Literal

import numpy as np, pandas as pd, pyarrow as pa
from backtest_and_analysis.evaluation.types import PortfolioMetrics
from backtest_and_analysis.execution_record.metrics import _group_session_dates, _resolve_fill_session_positions, compute_record_metrics
from utils.contracts.execution_record import ExecutionRecord, ExecutionRecordError
from utils.session_calendar import SessionCalendar, calendar_annual_sessions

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
    if len(returns) < 2 or bool(np.all(returns == returns[0])):
        return None
    mean, std = float(np.mean(returns)), float((returns - returns[0]).std(ddof=1))
    val = mean / std * math.sqrt(ann_days) if (math.isfinite(mean) and math.isfinite(std) and std > 0.0) else float("nan")
    return float(val) if math.isfinite(val) else None


@dataclass(frozen=True)
class EventAttribution:
    event_id: str
    start_session: str
    end_session: str
    fill_count: int
    cashflow_count: int
    trading_pnl: float
    fees: float
    cashflow_pnl: float
    event_pnl: float
    is_closed: bool
    daily_pnl: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "daily_pnl": dict(self.daily_pnl)}


@dataclass(frozen=True)
class DropTopKResult:
    mode: DropTopKMode
    k: int
    total_events: int
    dropped_event_ids: tuple[str, ...]
    ranked_events: tuple[EventAttribution, ...]
    dropped_pnl: float
    baseline_metrics: PortfolioMetrics
    adjusted_metrics: PortfolioMetrics
    window_start: str | None = None
    window_end: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "k": self.k, "total_events": self.total_events,
            "dropped_event_ids": list(self.dropped_event_ids), "ranked_events": [e.to_dict() for e in self.ranked_events],
            "dropped_pnl": self.dropped_pnl, "baseline_metrics": self.baseline_metrics.to_dict(),
            "adjusted_metrics": self.adjusted_metrics.to_dict(), "window_start": self.window_start, "window_end": self.window_end,
        }


@dataclass(frozen=True)
class DeltaSharpeResult:
    status: str
    calendar_id: str
    annual_trading_days: float
    n_calendar_sessions: int
    n_valid_overlap: int
    candidate_zero_return_days: int
    benchmark_zero_return_days: int
    candidate_missing_dates: tuple[str, ...]
    benchmark_missing_dates: tuple[str, ...]
    candidate_sharpe: float | None
    benchmark_sharpe: float | None
    blended_sharpe: float | None
    delta_sharpe: float | None
    aligned_returns: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k in self.__dataclass_fields__ if k != "aligned_returns" and ((v := getattr(self, k)) or True)}


def _ev_acc() -> dict[str, Any]:
    return {"sessions": [], "fill_count": 0, "cf_count": 0, "trade": [], "fee": [], "cf": [], "daily": {}}


def _filter_session(table: pa.Table, start: str | None, end: str | None) -> pa.Table:
    if table.num_rows == 0 or (start is None and end is None):
        return table
    return table.filter(pa.array([(start is None or d >= start) and (end is None or d <= end) for d in table["session_date"].to_pylist()]))

def _slice_window(
    record: ExecutionRecord, *, session_calendar: SessionCalendar | None, bar_frequency: str | None,
    verified_fill_sessions: Mapping[str, str] | None, start: str | None, end: str | None,
) -> tuple[ExecutionRecord, list[str]]:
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

def _pos_at(timeline: Sequence[tuple[int, float]], ts_ns: int, *, inclusive: bool) -> float:
    return math.fsum(sq for f_ts, sq in timeline if f_ts < ts_ns or (inclusive and f_ts == ts_ns))


def _build_events(
    record: ExecutionRecord, fill_sessions: Sequence[str], *,
    fill_event_map: Mapping[str, str] | None = None, cashflow_event_map: Mapping[str, str] | None = None,
) -> tuple[list[EventAttribution], list[str], set[str]]:
    f_map, cf_map = _validate_id_map(fill_event_map, "fill_event_map"), _validate_id_map(cashflow_event_map, "cashflow_event_map")
    fills = record.fills
    fill_ts = fills["timestamp_utc"].cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
    rt_pos, rt_seq, fill_eids, sg_eids = {}, {}, [], set()
    accs: dict[str, dict[str, Any]] = {}
    inst_state: dict[tuple[str, str], list[float]] = {}
    timeline: dict[str, dict[str, list[tuple[int, float]]]] = {}

    for fid, inst, side, sg, ts_ns, qty, px, mult, fee, sess in zip(
        fills["fill_id"].to_pylist(), fills["instrument_id"].to_pylist(), fills["side"].to_pylist(),
        fills["spread_group_id"].to_pylist(), fill_ts, fills["qty"].to_pylist(), fills["price"].to_pylist(),
        fills["multiplier"].to_pylist(), fills["fee"].to_pylist(), fill_sessions,
    ):
        if float(qty) < 0.0:
            raise ExecutionRecordError(f"fills.qty: must be >= 0, got {qty!r}")
        sign = 1.0 if side.upper() == "BUY" else -1.0
        sq = sign * float(qty)
        if fid in f_map:
            eid = f_map[fid]
        elif sg is not None and sg.strip():
            eid = sg.strip()
            sg_eids.add(eid)
        else:
            seq = rt_seq.get(inst, 0)
            eid = f"rt:{inst}:{seq}"
            new_dec = rt_pos.get(inst, Decimal(0)) + (Decimal(str(qty)) if sign > 0 else -Decimal(str(qty)))
            rt_pos[inst] = new_dec
            if new_dec == 0:
                rt_seq[inst] = seq + 1
        fill_eids.append(eid)
        acc = accs.setdefault(eid, _ev_acc())
        acc["sessions"].append(sess)
        acc["fill_count"] += 1
        timeline.setdefault(inst, {}).setdefault(eid, []).append((int(ts_ns), sq))

        st = inst_state.setdefault((eid, inst), [0.0, 0.0])
        pos, avg_px = st
        new_pos = pos + sq
        # Post-hoc attribution realizes price PnL on closing fills (exact total PnL); use mode='counterfactual_rerun' for path-exact multi-day MTM.
        if abs(pos) <= _EPS or pos * sq > 0.0:
            realized = 0.0
            new_avg = (abs(pos) * avg_px + abs(sq) * float(px)) / abs(new_pos) if abs(new_pos) > _EPS else 0.0
        else:
            realized = (float(px) - avg_px) * min(abs(pos), abs(sq)) * (1.0 if pos > 0.0 else -1.0) * float(mult)
            new_avg = 0.0 if abs(new_pos) <= _EPS else (float(px) if new_pos * pos < 0.0 else avg_px)
        st[0], st[1] = (0.0 if abs(new_pos) <= _EPS else new_pos), new_avg
        if realized != 0.0:
            acc["trade"].append(realized)
            acc["daily"].setdefault(sess, []).append(realized)
        if fee != 0.0:
            acc["fee"].append(float(fee))
            acc["daily"].setdefault(sess, []).append(-float(fee))

    ev_open = {eid for (eid, _), (pos, _) in inst_state.items() if abs(pos) > _EPS}
    cfs = record.cashflows
    if cfs.num_rows > 0:
        cf_ts = cfs["timestamp_utc"].cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
        bounds = {eid: (min(a["sessions"]), max(a["sessions"])) for eid, a in accs.items()}
        for cid, ts_j, sess_j, inst_j, amt_j, fx_j in zip(
            cfs["cashflow_id"].to_pylist(), cf_ts, cfs["session_date"].to_pylist(),
            cfs["instrument_id"].to_pylist(), cfs["amount"].to_pylist(), cfs["fx_rate_to_base"].to_pylist(),
        ):
            pnl_j, targets = float(amt_j) * float(fx_j), []
            if cid in cf_map:
                targets = [(cf_map[cid], 1.0)]
            elif inst_j is not None and inst_j in timeline:
                cmap = timeline[inst_j]
                active = (
                    [(e, abs(p)) for e in sorted(cmap) if abs(p := _pos_at(cmap[e], int(ts_j), inclusive=True)) > _EPS]
                    or [(e, abs(p)) for e in sorted(cmap) if abs(p := _pos_at(cmap[e], int(ts_j), inclusive=False)) > _EPS]
                    or [(e, 1.0) for e in sorted(cmap) if bounds[e][0] <= sess_j <= bounds[e][1]]
                )
                if active:
                    tot_w = math.fsum(w for _, w in active)
                    targets = [(e, w / tot_w) for e, w in active]
            for eid, w in targets:
                acc = accs.setdefault(eid, _ev_acc())
                acc["sessions"].append(sess_j)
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
    ]
    out.sort(key=lambda e: (-e.event_pnl, e.event_id))
    return out, fill_eids, sg_eids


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

    sliced, fill_sessions = _slice_window(
        record, session_calendar=session_calendar, bar_frequency=bar_frequency,
        verified_fill_sessions=verified_fill_sessions, start=w_start, end=w_end,
    )
    ranked, fill_eids, sg_eids = _build_events(
        sliced, fill_sessions, fill_event_map=fill_event_map, cashflow_event_map=cashflow_event_map,
    )
    dropped = ranked[:k]
    expected_ids = tuple(e.event_id for e in dropped)
    if dropped_event_ids is not None and tuple(str(x) for x in dropped_event_ids) != expected_ids:
        raise ValueError(f"dropped_event_ids does not match deterministic Top-{k} ranking {expected_ids!r}")

    m_kw: dict[str, Any] = dict(book=book, capital_base=capital_base, session_calendar=session_calendar, bar_frequency=bar_frequency, annual_trading_days=annual_trading_days)
    base_vmap = dict(zip(sliced.fills["fill_id"].to_pylist(), fill_sessions)) if sliced.fills.num_rows else None
    base_pm = compute_record_metrics(sliced, verified_fill_sessions=base_vmap, **m_kw)
    dropped_pnl = _nz(math.fsum(e.event_pnl for e in dropped))

    if mode == "attribution":
        drop_set = set(expected_ids)
        base_daily: dict[str, list[float]] = {}
        for d, p in zip(sliced.equity["session_date"].to_pylist(), sliced.equity["pnl"].to_pylist()):
            base_daily.setdefault(d, []).append(float(p))
        for e in dropped:
            if orphan := sorted(set(e.daily_pnl) - set(base_daily)):
                raise ExecutionRecordError(f"Dropped event {e.event_id!r} references session(s) missing from equity: {orphan}")
        adj_daily = {d: _nz(math.fsum((*ps, *(-e.daily_pnl[d] for e in dropped if d in e.daily_pnl)))) for d, ps in base_daily.items()}
        keep_mask = [eid not in drop_set for eid in fill_eids]
        adj_fills = sliced.fills.filter(pa.array(keep_mask)) if sliced.fills.num_rows else sliced.fills
        adj_vmap = {fid: s for fid, s, keep in zip(sliced.fills["fill_id"].to_pylist(), fill_sessions, keep_mask) if keep} if adj_fills.num_rows else None
        adj_rec = ExecutionRecord(sliced.metadata, adj_fills, sliced.daily_positions, sliced.equity, sliced.costs, sliced.cashflows)
        adj_pm = compute_record_metrics(adj_rec, verified_daily_pnl=adj_daily if sliced.equity.num_rows else None, verified_fill_sessions=adj_vmap, **m_kw)
    else:
        assert counterfactual_record is not None
        cf_sliced, cf_sessions = _slice_window(counterfactual_record, session_calendar=session_calendar, bar_frequency=bar_frequency, verified_fill_sessions=None, start=w_start, end=w_end)
        if (dropped_sg := set(expected_ids) & sg_eids) and cf_sliced.fills.num_rows > 0:
            if leaked := sorted(dropped_sg & {s.strip() for s in cf_sliced.fills["spread_group_id"].to_pylist() if s and s.strip()}):
                raise ValueError(f"counterfactual_record still contains dropped spread_group_id(s): {leaked}")
        cf_vmap = dict(zip(cf_sliced.fills["fill_id"].to_pylist(), cf_sessions)) if cf_sliced.fills.num_rows else None
        adj_pm = compute_record_metrics(cf_sliced, verified_fill_sessions=cf_vmap, **m_kw)
    return DropTopKResult(mode, k, len(ranked), expected_ids, tuple(ranked), dropped_pnl, base_pm, adj_pm, w_start, w_end)


def _align_returns(
    source: ExecutionRecord | pd.Series, *, label: str, session_calendar: SessionCalendar,
    expected_dates: list[str], capital_base: float | None,
) -> np.ndarray:
    expected_set = set(expected_dates)
    if isinstance(source, ExecutionRecord):
        if source.metadata.calendar_id is not None and source.metadata.calendar_id != session_calendar.calendar_id:
            raise ValueError(f"{label} calendar_id mismatch: {source.metadata.calendar_id!r} != {session_calendar.calendar_id!r}")
        eq = source.equity
        if capital_base is not None:
            cap = _check_finite(capital_base, f"{label}_capital_base", positive=True)
        elif eq.num_rows > 0:
            cap = _check_finite(float(eq["equity"][0].as_py()) - float(eq["pnl"][0].as_py()), f"{label}_capital_base", positive=True)
        else:
            raise ValueError(f"{label}: empty equity requires explicit {label}_capital_base")
        by_date: dict[str, list[float]] = {}
        for d, p in zip(eq["session_date"].to_pylist(), eq["pnl"].to_pylist()):
            if d not in expected_set or not math.isfinite(float(p)):
                raise ValueError(f"{label} invalid session_date/pnl ({d!r}, {p!r}) for {session_calendar.calendar_id!r}")
            by_date.setdefault(d, []).append(float(p))
        return pd.Series({d: math.fsum(vs) / cap for d, vs in by_date.items()}, dtype=np.float64).reindex(expected_dates).to_numpy(dtype=np.float64)

    if not isinstance(source, pd.Series):
        raise TypeError(f"{label} must be ExecutionRecord or pandas.Series, got {type(source).__name__}")
    if (ser_cal := source.attrs.get("calendar_id")) is not None and str(ser_cal) != session_calendar.calendar_id:
        raise ValueError(f"{label} calendar_id mismatch: {ser_cal!r} != {session_calendar.calendar_id!r}")
    norm_dates, seen = [], set()
    for v in source.index:
        if isinstance(v, str):
            d_str = _check_date(v, f"{label}.index")
        elif isinstance(v, pd.Timestamp) and not pd.isna(v) and v.tzinfo is None and v == v.normalize():
            d_str = v.strftime("%Y-%m-%d")
        elif isinstance(v, date) and not hasattr(v, "hour"):
            d_str = v.isoformat()
        else:
            raise ValueError(f"{label}.index contains unsupported date value {v!r}")
        if d_str in seen or d_str not in expected_set:
            raise ValueError(f"{label} duplicate or non-session/out-of-window date {d_str!r} for {session_calendar.calendar_id!r}")
        seen.add(d_str)
        norm_dates.append(d_str)
    vals = pd.to_numeric(source, errors="raise").to_numpy(dtype=np.float64, copy=True)
    if bool(np.isinf(vals).any()):
        raise ValueError(f"{label} contains non-finite (+/-inf) return values")
    return pd.Series(vals, index=norm_dates, dtype=np.float64).reindex(expected_dates).to_numpy(dtype=np.float64)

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
    missing_policy: MissingPolicy = "propagate_nan",
) -> DeltaSharpeResult:
    """Compute ``ΔSR = SR(blended) - SR(benchmark)`` on one frozen declarative calendar axis."""
    if not isinstance(session_calendar, SessionCalendar):
        raise TypeError(f"session_calendar must be a SessionCalendar, got {type(session_calendar).__name__}")
    wb, wc = _check_finite(w_base, "w_base"), _check_finite(w_cand, "w_cand")
    if (wb == 0.0 and wc == 0.0) or rebalance not in ("daily", "buy_and_hold") or missing_policy not in ("propagate_nan", "raise", "pairwise"):
        raise ValueError(f"Invalid weights/rebalance/missing_policy: ({wb}, {wc}, {rebalance!r}, {missing_policy!r})")

    expected_dates = [ts.strftime("%Y-%m-%d") for ts in session_calendar.sessions(start_date, end_date)]
    ann_days = float(calendar_annual_sessions(session_calendar))
    cand_arr = _align_returns(candidate, label="candidate", session_calendar=session_calendar, expected_dates=expected_dates, capital_base=candidate_capital_base)
    bench_arr = _align_returns(benchmark, label="benchmark", session_calendar=session_calendar, expected_dates=expected_dates, capital_base=benchmark_capital_base)
    cand_missing = tuple(d for d, ok in zip(expected_dates, np.isfinite(cand_arr)) if not ok)
    bench_missing = tuple(d for d, ok in zip(expected_dates, np.isfinite(bench_arr)) if not ok)
    valid_both = np.isfinite(cand_arr) & np.isfinite(bench_arr)
    has_missing = bool(cand_missing or bench_missing)
    if missing_policy == "raise" and has_missing:
        raise ValueError(f"Missing observations on {session_calendar.calendar_id!r}: candidate={list(cand_missing)}, benchmark={list(bench_missing)}")

    blend_arr = _blend_returns(bench_arr, cand_arr, w_base=wb, w_cand=wc, rebalance=rebalance)
    aligned_df = pd.DataFrame({"candidate": cand_arr, "benchmark": bench_arr, "blended": blend_arr}, index=pd.Index(expected_dates, name="session_date"))
    use_pw = missing_policy == "pairwise" and has_missing
    c_u, b_u = (cand_arr[valid_both], bench_arr[valid_both]) if use_pw else (cand_arr, bench_arr)
    bl_u = _blend_returns(b_u, c_u, w_base=wb, w_cand=wc, rebalance=rebalance) if use_pw else blend_arr
    cand_sr = None if (not use_pw and cand_missing) else _sharpe(c_u, ann_days)
    bench_sr = None if (not use_pw and bench_missing) else _sharpe(b_u, ann_days)
    blend_sr = None if (not use_pw and bool(np.any(~np.isfinite(bl_u)))) else _sharpe(bl_u, ann_days)
    delta_sr = None if (blend_sr is None or bench_sr is None) else float(blend_sr - bench_sr)
    status = "missing_observations" if (missing_policy == "propagate_nan" and has_missing) else (("ok_pairwise_excluded_missing" if has_missing else "ok") if delta_sr is not None else "insufficient_variance")

    return DeltaSharpeResult(
        status, session_calendar.calendar_id, ann_days, len(expected_dates), int(np.sum(valid_both)),
        int(np.sum(np.isfinite(cand_arr) & (cand_arr == 0.0))), int(np.sum(np.isfinite(bench_arr) & (bench_arr == 0.0))),
        cand_missing, bench_missing, cand_sr, bench_sr, blend_sr, delta_sr, aligned_df,
    )


__all__ = ["DeltaSharpeResult", "DropTopKMode", "DropTopKResult", "EventAttribution", "MissingPolicy", "RebalanceRule", "analyze_drop_top_k", "compute_delta_sharpe"]
