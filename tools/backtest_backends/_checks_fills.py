"""Fill-stage validation: bar indexing, L2 orderbook sweep, slippage, and timestamp bounds."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

from tools.backtest_backends._contract_specs import (
    ContractSpecRecord, ImportVerificationOptions, ImportCheckId, VerificationPolicy, _BarRow, _CausalBarIndex, _l2_err,
    _latest_causal_bar, _norm_date, _req, _req_finite_float,
)
from tools.backtest_backends._l2_stream import L2BookMirror, L2OrderbookStream, _L2BookSnapshot
from tools.backtest_backends._slippage import normalize_slippage_overrides, resolve_effective_slippage, unslip_price
from tools.backtest_backends.snapshot import SNAPSHOT_ROLE_BARS, SNAPSHOT_ROLE_ORDERBOOK_L2, _complete_bars
from utils.contracts.execution_record import BackendId, FILL_KINDS, ExecutionRecord
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import quantize_order_qty, quantize_qty_to_step, to_decimal
from utils.time_axis import BarSchedule, Frequency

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
        frames.append(_complete_bars(df))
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

def _row_fill_kind(row: Any) -> str:
    raw = row["fill_kind"] if "fill_kind" in row.index else None
    if raw is None or pd.isna(raw):
        return "regular"
    fk = str(raw).strip()
    _req(fk in FILL_KINDS, ImportCheckId.FILL_OUTSIDE_BAR_RANGE, f"Invalid fill_kind {raw!r}")
    return fk


def _is_liq_fill(fill: Mapping[str, Any]) -> bool:
    return fill.get("fill_kind") in ("liquidation_close", "liquidation_open")


def _fill_id_sort_key(fill_id: str, fill_kind: str = "regular") -> tuple[str, int, int, str]:
    head, sep, tail = fill_id.rpartition("-")
    if sep and tail and tail.isascii() and tail.isdigit() and (
        head == "f"
        or fill_kind in ("liquidation_close", "liquidation_open")
        or len(tail) >= 6
        or tail.startswith("0")
    ):
        return (f"{head}{sep}", 0, int(tail), fill_id)
    return (fill_id, 1, 0, fill_id)


def _load_orderbook_l2(by_role: Mapping[str, list[tuple[str, Mapping[str, Any]]]], snap_dir: Path) -> dict[str, list[_L2BookSnapshot]]:
    if not (entries := by_role.get(SNAPSHOT_ROLE_ORDERBOOK_L2, ())): return {}
    stream, books = L2OrderbookStream(snap_dir / entries[0][1]["relpath"], err_cls=_l2_err), {}
    while stream._pending is not None:
        inst, b_ts, seq, av_ns, bids, asks = stream._pending; stream._record_monotonic(inst, b_ts, seq, av_ns)
        books.setdefault(inst, []).append(_L2BookSnapshot(b_ts, seq, bids, asks, av_ns)); stream._pending = next(stream._it, None)
    stream._check_closed_sequences()
    return books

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
    verification_policy: VerificationPolicy | None = None,
    i5_capture_ts: Sequence[int] | None = None,
    i5_mirror: L2BookMirror | None = None,
    i5_snapshots_out: dict[int, dict[str, tuple[float | None, float | None]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    F, df, matched, fill_mults = ImportCheckId.FILL_OUTSIDE_BAR_RANGE, record.fills.to_pandas(), [], {}
    policy = verification_policy or VerificationPolicy()
    l2_latest_only = not policy.allow_l2_same_ts_stepping
    slip = _req_finite_float(slippage_rate, F, "slippage_rate", non_negative=True) if slippage_rate is not None else None
    if slip is not None:
        _req(slip < 1.0, F, f"slippage_rate: must be < 1.0, got {slip!r}")
    ov_contract, ov_side = normalize_slippage_overrides(slippage_overrides, err_cls=_l2_err)
    has_slip = slip is not None or bool(ov_contract or ov_side)
    stream = l2_stream if l2_stream is not None else (L2OrderbookStream(l2_books or {}, err_cls=_l2_err) if fill_model == "l2_orderbook" else None)
    capture_ts = sorted({int(t) for t in (i5_capture_ts or ())})
    cap_ptr = 0

    def _capture_due_i5(limit_ts: int | None, *, include_eq: bool) -> None:
        nonlocal cap_ptr
        if stream is None or i5_mirror is None or i5_snapshots_out is None:
            return
        while cap_ptr < len(capture_ts):
            sig_t = capture_ts[cap_ptr]
            if limit_ts is not None and (sig_t > limit_ts or (sig_t == limit_ts and not include_eq)):
                break
            if l2_latest_only:
                stream.advance_to(sig_t)
            else:
                stream.stage_same_ts(sig_t)
            i5_snapshots_out[sig_t] = i5_mirror.snapshot_tops(qty_eps=qty_eps)
            cap_ptr += 1

    if df.empty:
        _capture_due_i5(None, include_eq=True)
        if stream is not None:
            stream.validate_remaining()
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
    row_kinds = [_row_fill_kind(df.iloc[i]) for i in range(len(df))]
    pre_sess: list[str | None] = []
    pre_stage: list[int] = []
    for i in range(len(df)):
        r = df.iloc[i]
        fk_i, inst_i, t_i = row_kinds[i], str(r["instrument_id"]), int(ts_ns_col[i])
        if fk_i == "liquidation_close":
            pre_sess.append(_resolve_liq_sess(inst_i, t_i, 1.0))
            pre_stage.append(0)
        elif fk_i == "liquidation_open":
            pre_sess.append(next((s for s, segs in sess_segs.items() if any(a <= t_i < b for a, b in segs)), None))
            pre_stage.append(0)
        elif fill_model == "bar_close" and fk_i != "expiry_settlement":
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
            _fill_id_sort_key(str(df.iloc[i]["fill_id"]), row_kinds[i]),
        ),
    )
    batch_signed_by_key: dict[tuple[str, int], float] = {}
    for i in order_idx:
        if row_kinds[i] != "regular":
            continue
        r = df.iloc[i]
        key = (str(r["instrument_id"]), int(ts_ns_col[i]))
        sq = float(r["qty"]) if str(r["side"]).upper() == "BUY" else -float(r["qty"])
        batch_signed_by_key[key] = batch_signed_by_key.get(key, 0.0) + sq
    batch_start_pos: dict[tuple[str, int], float] = {}
    running_pos: dict[str, float] = {}
    exp_tz_obj = ZoneInfo(expiry_tz) if isinstance(expiry_tz, str) else expiry_tz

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
        raw_px = unslip_price(recorded_px, side, eff_slip, fill_id=fill_id, inst=inst, err_cls=_l2_err)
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

    strict_bar_clock = fill_model == "bar_close" or (fill_model == "bar_open" and mark_by_inst is not None)
    check_batch = strict_bar_clock and record.metadata.backend_id == BackendId.CRYPTO_PERP_NATIVE
    seen_batches: set[tuple[str, int]] = set()
    for idx in order_idx:
        row = df.iloc[idx]
        fill_id, fill_kind = str(row["fill_id"]), row_kinds[idx]
        inst, price, qty, mult, fee, side, ts_ns = (
            str(row["instrument_id"]), float(row["price"]), float(row["qty"]),
            float(row["multiplier"]), float(row["fee"]), str(row["side"]).upper(), int(ts_ns_col[idx]),
        )
        signed_qty = qty if side == "BUY" else -qty
        prior_pos = running_pos.get(inst, 0.0)
        is_close_liq = fill_kind == "liquidation_close"
        is_open_liq = fill_kind == "liquidation_open"
        is_liq = is_close_liq or is_open_liq
        is_expiry_settle = fill_kind == "expiry_settlement"
        _capture_due_i5(ts_ns, include_eq=not is_liq)
        fb_ok = False
        l2_consumed = False
        if is_expiry_settle:
            # Explicit zero-slippage policy for expiry settlement fills (raw_px == recorded_px).
            _req(policy.allow_expiry_settlement, F, f"fill {fill_id!r} ({inst}): expiry settlement disabled by verification policy")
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
                _req(not is_open_liq or policy.allow_liquidation_open, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): deferred liquidation_open fill requires verification_policy.allow_liquidation_open")
                pos_ok = (
                    abs(prior_pos) > qty_eps and prior_pos * signed_qty < 0.0
                    and (abs(prior_pos + signed_qty) <= qty_eps if is_close_liq else abs(signed_qty) <= abs(prior_pos) + qty_eps)
                )
                _req(pos_ok, F, f"fill {fill_id!r} ({inst}): liquidation must {'close' if is_close_liq else 'reduce'} an existing position")
                sess_date = _resolve_liq_sess(inst, ts_ns, prior_pos) if is_close_liq else next((s for s, segs in sess_segs.items() if any(a <= ts_ns < b for a, b in segs)), None)
            else:
                sess_date = next((s for s, segs in sess_segs.items() if any(a <= ts_ns < b for a, b in segs)), None)
            _req(sess_date is not None, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
            l2_cutoff = (ts_ns - 1) if (policy.close_liq_l2_cutoff_before_session_end and is_close_liq and (s_segs := sess_segs.get(sess_date)) and ts_ns == s_segs[-1][1]) else ts_ns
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
            _req(allow_close_liquidation and policy.allow_liquidation_open, F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): deferred liquidation_open fill requires allow_close_liquidation and verification_policy.allow_liquidation_open")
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
            raw_px = unslip_price(price, side, eff_slip, fill_id=fill_id, inst=inst, err_cls=_l2_err)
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
            use_exact = strict_bar_clock or require_exact_open or (fill_model == "bar_open" and has_slip)
            bar = exact.get((inst, ts_ns)) if use_exact else _match_bar(inst, ts_ns, exact, by_inst)
            if bar is not None and math.isfinite(bar.open):
                sess_date = bar.session_date
                segs = sess_segs.get(sess_date)
                _req(segs is None or any(a <= ts_ns <= b for a, b in segs), F, f"fill {fill_id!r} ({inst} @ {row['timestamp_utc']}): timestamp in non-trading break")
                eff_slip = resolve_effective_slippage(inst, side, slip or 0.0, ov_contract, ov_side) if has_slip else 0.0
                raw_px = unslip_price(price, side, eff_slip, fill_id=fill_id, inst=inst, err_cls=_l2_err)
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
                fb_ok = bool(not strict_bar_clock and allow_roll_close_fallback and _is_causal_last_close_fallback(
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
        if l2_consumed and i5_mirror is not None and i5_mirror.has_snapshot(inst):
            i5_mirror.sweep(inst, side, qty, commit=True, allow_partial=False, qty_eps=qty_eps)
        matched.append({"fill_id": fill_id, "fill_kind": fill_kind, "instrument_id": inst, "session_date": sess_date, "ts_ns": ts_ns, "qty": qty, "signed_qty": signed_qty, "price": price, "multiplier": mult, "fee": fee, "roll_close_fallback": fb_ok, "l2_consumed": l2_consumed})
        if check_batch and not is_liq and not is_expiry_settle:
            # A close belongs to the batch at the bar start, even at a session boundary.
            targets = (signal_targets_by_ts or {}).get(bar.start_ns)
            key = (inst, bar.start_ns)
            _req(targets is not None and key not in seen_batches, F, f"fill {fill_id!r}: no unique signal batch for {key}")
            seen_batches.add(key)
            matched[-1]["batch_start"] = bar.start_ns
            matched[-1]["batch_target"] = targets.get(inst, 0.0)
    _capture_due_i5(None, include_eq=True)
    if stream is not None: stream.validate_remaining()
    return matched, fill_mults


@dataclass(frozen=True)
class _SignalBatchCheck:
    """Check native bar orders against the ledger immediately before the batch."""

    options: ImportVerificationOptions
    specs: Mapping[str, ContractSpecRecord]
    prices: Mapping[tuple[str, int], float]
    multipliers: Mapping[str, float]
    fallback_marks: Mapping[str, _CausalBarIndex]

    def position_after(self, inst: str, old: float, delta: float) -> float:
        # Match the engine's decimal position before computing average entry and PnL.
        spec = self.specs.get(inst) or ContractSpecRecord(inst)
        return float(quantize_qty_to_step(to_decimal(old) + to_decimal(delta), spec.qty_step, rounding="nearest"))

    def verify(
        self, fills: Sequence[Mapping[str, Any]], qty: Mapping[str, float], avg_entry: Mapping[str, float],
        wallet: Mapping[str, float], venue_of: Callable[[str], str], last_marks: Mapping[str, _BarRow],
    ) -> None:
        F, opts = ImportCheckId.FILL_OUTSIDE_BAR_RANGE, self.options
        equities = {}
        for fill in fills:
            if "batch_start" not in fill:
                continue
            inst, ts = fill["instrument_id"], fill["ts_ns"]
            venue = venue_of(inst)
            if venue not in equities:
                pnl = []
                for cid, held in qty.items():
                    if venue_of(cid) != venue:
                        continue
                    px = self.prices.get((cid, ts))
                    if px is None:
                        mark = last_marks.get(cid)
                        if mark is None and cid in self.fallback_marks:
                            bars = self.fallback_marks[cid]
                            mark = _latest_causal_bar(bars, ts)
                            # The next session's point quote follows the closing batch.
                            if mark and mark.start_ns == ts and mark.session_date != fill["session_date"]:
                                mark = _latest_causal_bar([b for b in bars if b.start_ns < ts], ts)
                        _req(mark is not None, F, f"Missing valuation for {cid} at signal batch {ts}")
                        px = mark.close
                    pnl.append(held * (px - avg_entry[cid]) * self.multipliers[cid])
                equities[venue] = wallet[venue] + math.fsum(pnl)

            eq, target = equities[venue], fill["batch_target"]
            spec = self.specs.get(inst) or ContractSpecRecord(inst)
            ref = _req_finite_float(self.prices[inst, ts], F, "signal batch price", positive=True)
            leverage = _req_finite_float(opts.leverage, F, "leverage", positive=True)
            old, delta = qty.get(inst, 0.), fill["signed_qty"]
            mult = self.multipliers[inst]
            rate = 1.
            if opts.target_weight_basis == "margin":
                rate = _req_finite_float((opts.margin_rates or {}).get(inst), F, f"margin_rates[{inst}]", positive=True)
            raw = (to_decimal(target) * to_decimal(max(eq, 0.)) * to_decimal(leverage)) / (
                to_decimal(ref) * to_decimal(mult) * to_decimal(rate)
            )
            if eq <= 0 and opts.margin_mode == "isolated" and old * target > 0:
                raw = to_decimal(old)
            step = spec.qty_step
            _req(step is not None, F, f"Missing quantity step for {inst}")
            current = quantize_qty_to_step(old, step, rounding="nearest")
            order = quantize_order_qty(
                raw, current_qty=current, qty_step=step, min_qty=spec.min_qty, min_notional=spec.min_notional,
                exec_price=ref, contract_multiplier=mult,
            )
            limit = float(order.qty - current)
            # Margin clipping may trim the opening leg of a flip, never the closing leg.
            after = old + delta
            _req(
                not order.rejected and delta * limit > 0 and abs(delta) <= abs(limit) + opts.qty_eps
                and abs(delta - float(quantize_qty_to_step(delta, step, rounding="nearest"))) <= opts.qty_eps
                and (abs(after) <= opts.qty_eps or after * float(order.qty) > 0),
                F, f"fill {fill['fill_id']!r}: inconsistent with signal batch {(inst, fill['batch_start'])}: "
                f"prior={old}, delta={delta}, target_qty={order.qty}",
            )
