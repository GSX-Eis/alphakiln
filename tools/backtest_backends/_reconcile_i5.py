"""I5 target-weight reconciliation and anchored execution loss report output."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import hashlib, json, math
from pathlib import Path
from typing import Any

import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

from tools.backtest_backends._checks_fills import _fill_id_sort_key, _is_liq_fill
from tools.backtest_backends._checks_ledger import _venue_eod_equities
from tools.backtest_backends._contract_specs import (
    ExecutionLossSummary, LOSS_DEVIATIONS_FILENAME, LOSS_REPORT_FILENAME,
    LOSS_REPORT_SCHEMA_VERSION, VerificationPolicy, _BarRow, _VALID_L2_REF_PRICES,
    _latest_causal_bar,
)
from tools.backtest_backends._l2_stream import L2OrderbookStream
from utils.contracts.execution_record import ExecutionRecord
from utils.protected_paths import ensure_dir_identity_path, open_anchored_dir, supports_anchored_dir_fd, write_bytes_anchored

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
    l2_i5_snapshots: Mapping[int, Mapping[str, tuple[float | None, float | None]]] | None = None,
    l2_reference_price: str = "bbo_directional",
    mark_by_inst: Mapping[str, list[_BarRow]] | None = None,
    reconcile_target_weights: bool = True,
    verification_policy: VerificationPolicy | None = None,
) -> tuple[pd.DataFrame, ExecutionLossSummary]:
    if not reconcile_target_weights:
        cols = ["timestamp_utc", "session_date", "instrument_id", "target_weight", "actual_qty", "multiplier", "price", "equity", "notional_weight", "actual_weight", "weight_deviation", "abs_deviation", "exceeds_tolerance"]
        return pd.DataFrame(columns=cols), ExecutionLossSummary(0, 0, None, None, 0, float(weight_tolerance), 0.0, 0, "not_applicable")
    policy = verification_policy or VerificationPolicy()
    if target_weight_basis not in ("notional", "margin"):
        raise ValueError(f"Unsupported target_weight_basis {target_weight_basis!r}; expected 'notional' or 'margin'")
    if isinstance(leverage, bool) or not math.isfinite(float(leverage)) or float(leverage) <= 0.0:
        raise ValueError(f"leverage must be a positive finite number, got {leverage!r}")
    if l2_reference_price not in _VALID_L2_REF_PRICES:
        raise ValueError(f"Unsupported l2_reference_price {l2_reference_price!r}; expected 'bbo_directional' or 'mid'")
    use_l2 = fill_model == "l2_orderbook"
    if use_l2 and l2_i5_snapshots is None and l2_stream is None:
        raise ValueError("fill_model='l2_orderbook' requires l2_stream or l2_i5_snapshots for I5 reconciliation")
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
        key=lambda f: (
            int(f["ts_ns"]),
            0 if _is_liq_fill(f) else 1,
            _fill_id_sort_key(str(f.get("fill_id", "")), str(f.get("fill_kind") or "regular")),
        ),
    ) if (use_l2 and l2_i5_snapshots is None) else []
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
    # An omitted holding can still close when every explicit target is missing its bar.
    batch_ends: dict[tuple[int, str], int] = {}
    if use_close:
        for bar in exact_bars.values():
            key = (bar.start_ns, bar.session_date)
            batch_ends[key] = max(batch_ends.get(key, bar.end_ns), bar.end_ns)
    rows, bar_exceed = [], {}
    for ts, s in sorted(sig_by_bar):
        sig_ns, targets = int(ts.value), sig_by_bar[(ts, s)]
        ts_ns, eval_s = batch_ends.get((sig_ns, s), sig_ns), s
        snap_tops: Mapping[str, tuple[float | None, float | None]] | None = None
        if use_l2:
            if l2_i5_snapshots is not None:
                snap_tops = l2_i5_snapshots.get(ts_ns, {})
            else:
                assert l2_stream is not None
                while f_ptr < len(ordered_fills):
                    f_it = ordered_fills[f_ptr]
                    f_ts, f_is_liq = int(f_it["ts_ns"]), _is_liq_fill(f_it)
                    if f_ts > ts_ns or (f_ts == ts_ns and not f_is_liq):
                        break
                    f_segs = sess_segs.get(f_it["session_date"])
                    l2_stream.advance_to((f_ts - 1) if (policy.close_liq_l2_cutoff_before_session_end and f_is_liq and f_segs and f_ts == f_segs[-1][1]) else f_ts)
                    if f_it.get("l2_consumed", True) and l2_stream.has_snapshot(f_it["instrument_id"]):
                        f_side = "BUY" if float(f_it["signed_qty"]) > 0.0 else "SELL"
                        l2_stream.sweep(f_it["instrument_id"], f_side, abs(float(f_it["signed_qty"])), commit=True, allow_partial=False, qty_eps=qty_eps)
                    f_ptr += 1
                l2_stream.advance_to(ts_ns)
        prev_s = prev_sess_map.get(eval_s)
        prev_held = {k: float(v) for k, v in pos_by_sess.get(prev_s, {}).items() if abs(v) > qty_eps} if prev_s else {}
        fills_le_t = [f for f in fills_by_sess.get(eval_s, ()) if f["ts_ns"] <= ts_ns]
        fills_pre_t = [f for f in fills_le_t if f["ts_ns"] < ts_ns or _is_liq_fill(f)] if use_l2 else []
        pre_held = dict(prev_held) if use_l2 else {}
        if use_l2:
            for fill in fills_pre_t:
                pre_held[fill["instrument_id"]] = pre_held.get(fill["instrument_id"], 0.0) + fill["signed_qty"]
        held = dict(prev_held)
        for fill in fills_le_t:
            held[fill["instrument_id"]] = held.get(fill["instrument_id"], 0.0) + fill["signed_qty"]
        segs = sess_segs.get(eval_s)
        other = costs_other.get(eval_s, 0.0) if segs and ts_ns >= segs[-1][1] else 0.0

        def _l2_has_and_top(k: str) -> tuple[bool, float | None, float | None]:
            if snap_tops is not None:
                if k not in snap_tops:
                    return False, None, None
                b, a = snap_tops[k]
                return True, b, a
            assert l2_stream is not None
            b, a = l2_stream.top_of_book(k, qty_eps=qty_eps)
            return l2_stream.has_snapshot(k), b, a

        def _l2_val_px(k: str) -> float:
            if mark_by_inst is not None and (mb := _latest_causal_bar(mark_by_inst.get(k, ()), ts_ns)) is not None:
                return mb.close
            _, b, a = _l2_has_and_top(k)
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
                    bar = (bars_by_end if use_close else exact_bars).get((k, ts_ns))
                    val_px = float("nan")
                    if bar is not None and bar.session_date == eval_s:
                        val_px = bar.close if use_close else bar.open
                    # A visible mark can value a holding, never supply an execution reference.
                    if not math.isfinite(val_px) and mark_by_inst is not None:
                        # Session close precedes the next open, even at the same timestamp.
                        closing_session = eval_s if use_close and segs and ts_ns == segs[-1][1] else None
                        mark = _latest_causal_bar(mark_by_inst.get(k, ()), ts_ns, session_date=closing_session)
                        if mark is not None:
                            val_px = mark.close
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
                has_snap, bid, ask = _l2_has_and_top(inst)
                if not has_snap or (bid is None and ask is None):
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
    missing_ref_rows = sum(1 for r in rows if not math.isfinite(r["abs_deviation"]))
    if use_l2:
        incomplete_bars = {(r["timestamp_utc"], r["session_date"]) for r in rows if not math.isfinite(r["abs_deviation"])}
        compared_rows = [
            r for r in rows
            if math.isfinite(r["abs_deviation"]) and (r["timestamp_utc"], r["session_date"]) not in incomplete_bars
        ]
    else:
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
        status="incomplete" if missing_ref_rows and not use_l2 else "ok",
    )


def _write_loss_report(
    out_dir: Path, record: ExecutionRecord, dev_df: pd.DataFrame, summary: ExecutionLossSummary,
    *, protected: Sequence[Path] = (),
) -> tuple[Path, Path]:
    buf = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(dev_df, preserve_index=False), buf)
    dev_bytes = buf.getvalue().to_pybytes()
    m = record.metadata
    payload = {
        "schema_version": LOSS_REPORT_SCHEMA_VERSION, "bundle_hash": m.bundle_hash,
        "signal_file_sha256": m.signal_file_sha256, "snapshot_manifest_sha256": m.snapshot_manifest_sha256,
        "backend_id": m.backend_id.value, "backend_version": m.backend_version, "summary": asdict(summary),
        "deviations_file": LOSS_DEVIATIONS_FILENAME, "deviations_sha256": hashlib.sha256(dev_bytes).hexdigest(),
    }
    rep_bytes = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

    def _write_both(out_resolved: Path, out_id: tuple[int, int]) -> tuple[Path, Path]:
        dev_path = write_bytes_anchored(
            out_resolved / LOSS_DEVIATIONS_FILENAME, dev_bytes, protected=protected,
            label=LOSS_DEVIATIONS_FILENAME, must_be_under=out_resolved, expected_under_id=out_id,
        )
        rep_path = write_bytes_anchored(
            out_resolved / LOSS_REPORT_FILENAME, rep_bytes, protected=protected,
            label=LOSS_REPORT_FILENAME, must_be_under=out_resolved, expected_under_id=out_id,
        )
        return rep_path, dev_path

    if supports_anchored_dir_fd():
        with open_anchored_dir(out_dir, protected=protected, label="execution_dir", create=True) as (_, out_resolved, out_id):
            return _write_both(out_resolved, out_id)
    out_resolved, out_id = ensure_dir_identity_path(out_dir, protected=protected, label="execution_dir", create=True)
    return _write_both(out_resolved, out_id)
