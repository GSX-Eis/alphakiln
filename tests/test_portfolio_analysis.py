"""Spec-First tests for portfolio_analysis (drop-Top-k / ΔSR) and multi-capital batch backtest (NERE-3172)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import backtest_and_analysis.execution_record as exec_rec_pkg
from backtest_and_analysis.execution_record import (
    DeltaSharpeResult,
    DropTopKResult,
    EventAttribution,
    analyze_drop_top_k,
    compute_delta_sharpe,
)
from backtest_and_analysis.execution_record.metrics import compute_record_metrics
from factor_synthesis.strategy_bundle import (
    BundleArtifactRef,
    StrategyBundle,
    StrategyFactorSpec,
    sha256_file,
    write_strategy_bundle,
)
from targets.signal_export import SignalExportTarget
from tools.agent_harness import runner as harness_runner
from tools.agent_harness.handlers import _backtest_config as bt_cfg, _backtest_diagnostics as bt_diag, backtest as bt_handler
from tools.agent_harness.handlers.backtest_batch import DEFAULT_CAPITAL_TIERS, run_capital_batch
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import (
    SCHEMA_VERSION,
    TABLE_SCHEMAS,
    BackendId,
    ExecutionRecord,
    ExecutionRecordError,
    ExecutionRecordMetadata,
    RetiredExecutionRecordError,
    read_execution_record,
)
from utils.market_db import init_market_db
from utils.market_db.profile import MarketDbProfile
from utils.session_calendar import SessionCalendar
from utils.slots import ExecutionProfile
from utils.slots.contracts import InstrumentSpec, REJECT_BELOW_MIN_NOTIONAL

_SHA_A, _SHA_B, _SHA_C, _SHA_D = "a" * 64, "b" * 64, "c" * 64, "d" * 64


def _utc(ymd: str, hour: int = 0, minute: int = 0) -> datetime:
    y, m, d = (int(x) for x in ymd.split("-"))
    return datetime(y, m, d, hour, minute, 0, tzinfo=timezone.utc)


def _empty(name: str) -> pa.Table:
    return pa.Table.from_arrays([pa.array([], type=f.type) for f in TABLE_SCHEMAS[name]], schema=TABLE_SCHEMAS[name])


def _make_record(
    *,
    fills: pa.Table | None = None,
    daily_positions: pa.Table | None = None,
    equity: pa.Table,
    costs: pa.Table | None = None,
    cashflows: pa.Table | None = None,
    calendar_id: str | None = "UTC_24X7",
    periods_per_year: float | None = 365.0,
) -> ExecutionRecord:
    meta = ExecutionRecordMetadata(
        SCHEMA_VERSION, _SHA_A, _SHA_B, _SHA_C, BackendId.VECTORBT_NATIVE, "futures_contract:1.0", _SHA_D,
        {k: {"file": f"{k}.parquet", "sha256": _SHA_A} for k in TABLE_SCHEMAS},
        periods_per_year=periods_per_year, calendar_id=calendar_id,
    )
    return ExecutionRecord(
        meta,
        _empty("fills") if fills is None else fills,
        _empty("daily_positions") if daily_positions is None else daily_positions,
        equity,
        _empty("costs") if costs is None else costs,
        _empty("cashflows") if cashflows is None else cashflows,
    )


def _c1_five_dual_leg_record() -> tuple[ExecutionRecord, SessionCalendar, list[str]]:
    """Build C1 record: 5 dual-leg spread events (2 tied after funding cashflows) across 6 UTC_24X7 days."""
    days = [f"2026-01-0{d}" for d in range(1, 7)]
    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-10")
    # 5 dual-leg events (leg A: BTC, leg B: ETH, mult=1.0), intentionally placing ev_tie_b before ev_tie_a:
    # 1. ev_top   (day 1): BTC +100, ETH +25, fees 5, funding -20 -> net = +100.0
    # 2. ev_tie_b (day 2): BTC +60,  ETH +10, fees 4, funding -16 -> net = +50.0  (tie with ev_tie_a!)
    # 3. ev_tie_a (day 3): BTC +55,  ETH +5,  fees 2, funding -8  -> net = +50.0  (must rank BEFORE ev_tie_b!)
    # 4. ev_mid   (day 4): BTC +30,  ETH -5,  fees 3, funding -2  -> net = +20.0
    # 5. ev_loss  (day 5): BTC -40,  ETH +10, fees 2, funding +2  -> net = -30.0
    # Day 6: flat day with 0.0 PnL.
    specs = [
        ("ev_top", "2026-01-01", 100.0, 25.0, 2.5, 2.5, -20.0, 1.0),
        ("ev_tie_b", "2026-01-02", 60.0, 10.0, 2.0, 2.0, -8.0, 2.0),  # fx_rate=2.0 -> -16.0 base!
        ("ev_tie_a", "2026-01-03", 55.0, 5.0, 1.0, 1.0, -8.0, 1.0),
        ("ev_mid", "2026-01-04", 30.0, -5.0, 1.5, 1.5, -2.0, 1.0),
        ("ev_loss", "2026-01-05", -40.0, 10.0, 1.0, 1.0, 2.0, 1.0),
    ]
    fill_rows: list[dict[str, Any]] = []
    cf_rows: list[dict[str, Any]] = []
    daily_pnls = {d: 0.0 for d in days}
    fid_seq = 0
    for eid, d, leg_a_pnl, leg_b_pnl, fee_a, fee_b, cf_amt, cf_fx in specs:
        # Leg A: BUY 1 @ 1000 at 01:00, SELL 1 @ 1000+leg_a_pnl at 12:00
        # Leg B: SELL 1 @ 500 at 01:00, BUY 1 @ 500-leg_b_pnl at 12:00
        for ts_h, inst, side, px, fee, leg in (
            (1, "BTCUSDT.BINANCE", "BUY", 1000.0, fee_a / 2, "leg_a"),
            (1, "ETHUSDT.BINANCE", "SELL", 500.0, fee_b / 2, "leg_b"),
            (12, "BTCUSDT.BINANCE", "SELL", 1000.0 + leg_a_pnl, fee_a / 2, "leg_a"),
            (12, "ETHUSDT.BINANCE", "BUY", 500.0 - leg_b_pnl, fee_b / 2, "leg_b"),
        ):
            fid_seq += 1
            fill_rows.append({
                "fill_id": f"f{fid_seq}", "timestamp_utc": _utc(d, ts_h), "instrument_id": inst,
                "side": side, "qty": 1.0, "price": px, "multiplier": 1.0, "fee": fee,
                "leg_id": leg, "spread_group_id": eid,
            })
        # Funding cashflow at 08:00 while BTC leg is open (between 01:00 and 12:00)
        cf_rows.append({
            "cashflow_id": f"cf_{eid}", "timestamp_utc": _utc(d, 8), "session_date": d,
            "instrument_id": "BTCUSDT.BINANCE", "venue": "BINANCE", "kind": "funding",
            "amount": cf_amt, "currency": "USDT", "fx_rate_to_base": cf_fx,
        })
        daily_pnls[d] = leg_a_pnl + leg_b_pnl - (fee_a + fee_b) + cf_amt * cf_fx

    pnls = [daily_pnls[d] for d in days]
    eq = pa.table({
        "timestamp_utc": [_utc(d, 23, 59) for d in days],
        "session_date": days,
        "equity": [10_000.0 + s for s in np.cumsum(pnls)],
        "pnl": pnls,
    }, schema=TABLE_SCHEMAS["equity"])
    rec = _make_record(
        fills=pa.Table.from_pylist(fill_rows, schema=TABLE_SCHEMAS["fills"]),
        equity=eq,
        cashflows=pa.Table.from_pylist(cf_rows, schema=TABLE_SCHEMAS["cashflows"]),
    )
    return rec, cal, days


def test_package_exports_preserve_metrics_isolation() -> None:
    """NERE-3172 exports portfolio_analysis from __init__ without exposing metrics kernel symbols."""
    assert hasattr(exec_rec_pkg, "analyze_drop_top_k")
    assert hasattr(exec_rec_pkg, "compute_delta_sharpe")
    assert not hasattr(exec_rec_pkg, "compute_record_metrics")
    assert not hasattr(exec_rec_pkg, "summarize_window")


@pytest.mark.parametrize(("k", "expected_dropped", "expected_dropped_pnl"), [
    (0, (), 0.0),
    (1, ("ev_top",), 100.0),
    (2, ("ev_top", "ev_tie_a"), 150.0),
    (3, ("ev_top", "ev_tie_a", "ev_tie_b"), 200.0),
])
def test_c1_drop_top_k_dual_leg_cashflows_and_tie_break(
    k: int, expected_dropped: tuple[str, ...], expected_dropped_pnl: float,
) -> None:
    """NERE-3172 C1 (I1): Deterministic (-pnl, event_id) tie-break, full cashflow attribution, explicit mode."""
    rec, cal, _ = _c1_five_dual_leg_record()
    res = analyze_drop_top_k(rec, k=k, book=10_000.0, capital_base=10_000.0, session_calendar=cal)
    assert isinstance(res, DropTopKResult)
    assert res.mode == "attribution" and res.to_dict()["mode"] == "attribution"
    assert res.total_events == 5
    assert [e.event_id for e in res.ranked_events] == ["ev_top", "ev_tie_a", "ev_tie_b", "ev_mid", "ev_loss"]
    assert res.dropped_event_ids == expected_dropped
    assert res.dropped_pnl == pytest.approx(expected_dropped_pnl, abs=1e-12)

    # Verify FX-converted funding cashflow was fully attributed to ev_tie_b (-8.0 * 2.0 = -16.0).
    tie_b = next(e for e in res.ranked_events if e.event_id == "ev_tie_b")
    assert isinstance(tie_b, EventAttribution)
    assert tie_b.cashflow_count == 1 and tie_b.cashflow_pnl == pytest.approx(-16.0)
    assert tie_b.trading_pnl == pytest.approx(70.0) and tie_b.fees == pytest.approx(4.0)
    assert tie_b.event_pnl == pytest.approx(50.0) and tie_b.is_closed is True

    # Conservation: adjusted mean daily return reflects exact removal of dropped_pnl on 6-day UTC_24X7 axis (365).
    assert res.baseline_metrics.annual_trading_days == 365.0
    assert res.adjusted_metrics.annual_trading_days == 365.0
    expected_adj_ret = ((190.0 - expected_dropped_pnl) / 6.0) * 365.0 / 10_000.0
    assert res.adjusted_metrics.returns == pytest.approx(expected_adj_ret, abs=1e-12)
    if k == 0:
        assert res.adjusted_metrics == res.baseline_metrics
    else:
        assert res.adjusted_metrics.turnover < res.baseline_metrics.turnover  # type: ignore[operator]


def test_c1_counterfactual_rerun_mode_separation_and_guards() -> None:
    """NERE-3172 C1: mode='counterfactual_rerun' uses independent rerun record & rejects mode confusion."""
    rec, cal, days = _c1_five_dual_leg_record()
    # Independent counterfactual rerun (ev_top excluded; remaining events have slightly different fills/PnL).
    cf_fills = rec.fills.filter(pa.array([sg != "ev_top" for sg in rec.fills["spread_group_id"].to_pylist()]))
    cf_cfs = rec.cashflows.filter(pa.array([cid != "cf_ev_top" for cid in rec.cashflows["cashflow_id"].to_pylist()]))
    cf_pnls = [0.0, 48.0, 51.0, 19.0, -31.0, 0.0]  # path-dependent rerun differs from attribution!
    cf_eq = pa.table({
        "timestamp_utc": [_utc(d, 23, 59) for d in days],
        "session_date": days,
        "equity": [10_000.0 + s for s in np.cumsum(cf_pnls)],
        "pnl": cf_pnls,
    }, schema=TABLE_SCHEMAS["equity"])
    cf_rec = _make_record(fills=cf_fills, equity=cf_eq, cashflows=cf_cfs)

    res_cf = analyze_drop_top_k(
        rec, k=1, book=10_000.0, capital_base=10_000.0,
        mode="counterfactual_rerun", counterfactual_record=cf_rec, session_calendar=cal,
    )
    res_attr = analyze_drop_top_k(rec, k=1, book=10_000.0, capital_base=10_000.0, mode="attribution", session_calendar=cal)
    assert res_cf.mode == "counterfactual_rerun" and res_cf.to_dict()["mode"] == "counterfactual_rerun"
    assert res_cf.dropped_event_ids == ("ev_top",)
    assert res_cf.adjusted_metrics == compute_record_metrics(cf_rec, book=10_000.0, capital_base=10_000.0, session_calendar=cal)
    assert res_cf.adjusted_metrics.returns != res_attr.adjusted_metrics.returns

    # Fail-closed mode guards: never fake counterfactual or leak dropped events.
    with pytest.raises(ValueError, match="counterfactual_record"):
        analyze_drop_top_k(rec, k=1, book=10_000.0, capital_base=10_000.0, mode="counterfactual_rerun", session_calendar=cal)
    with pytest.raises(ValueError, match="counterfactual_record"):
        analyze_drop_top_k(rec, k=1, book=10_000.0, capital_base=10_000.0, mode="attribution", counterfactual_record=cf_rec, session_calendar=cal)
    with pytest.raises(ValueError, match="still contains dropped spread_group_id"):
        analyze_drop_top_k(rec, k=1, book=10_000.0, capital_base=10_000.0, mode="counterfactual_rerun", counterfactual_record=rec, session_calendar=cal)


def test_c1_i1_prefix_invariance_and_roundtrip_fallback() -> None:
    """NERE-3172 I1: Window truncation & future mutation (>T1) leave <=T1 drop-Top-k identical; round-trip works without spread_group_id."""
    rec, cal, days = _c1_five_dual_leg_record()
    cutoff = "2026-01-03"
    res_win = analyze_drop_top_k(rec, k=2, book=10_000.0, capital_base=10_000.0, session_calendar=cal, window_end=cutoff)

    # Truncated record at cutoff
    t_mask_eq = pa.array([d <= cutoff for d in rec.equity["session_date"].to_pylist()])
    t_mask_f = pa.array([t.strftime("%Y-%m-%d") <= cutoff for t in rec.fills["timestamp_utc"].to_pylist()])
    t_mask_cf = pa.array([d <= cutoff for d in rec.cashflows["session_date"].to_pylist()])
    trunc = _make_record(fills=rec.fills.filter(t_mask_f), equity=rec.equity.filter(t_mask_eq), cashflows=rec.cashflows.filter(t_mask_cf))
    res_trunc = analyze_drop_top_k(trunc, k=2, book=10_000.0, capital_base=10_000.0, session_calendar=cal)

    # Mutated future (>cutoff) fills/cashflows/pnl to extreme values
    mut_pnls = rec.equity["pnl"].to_pylist()
    mut_pnls[3:] = [9e5, -8e5, 7e5]
    mut_eq = pa.table({
        "timestamp_utc": rec.equity["timestamp_utc"], "session_date": rec.equity["session_date"],
        "equity": [10_000.0 + s for s in np.cumsum(mut_pnls)], "pnl": mut_pnls,
    }, schema=TABLE_SCHEMAS["equity"])
    mut_cf_amt = rec.cashflows["amount"].to_pylist()
    mut_cf_amt[3:] = [1e6, -1e6]
    mut_cf = rec.cashflows.set_column(
        rec.cashflows.schema.get_field_index("amount"),
        rec.cashflows.schema.field("amount"),
        pa.array(mut_cf_amt, type=pa.float64()),
    )
    mut_rec = _make_record(fills=rec.fills, equity=mut_eq, cashflows=mut_cf)
    res_mut = analyze_drop_top_k(mut_rec, k=2, book=10_000.0, capital_base=10_000.0, session_calendar=cal, window_end=cutoff)

    assert res_win.ranked_events == res_trunc.ranked_events == res_mut.ranked_events
    assert res_win.dropped_event_ids == res_trunc.dropped_event_ids == res_mut.dropped_event_ids == ("ev_top", "ev_tie_a")
    assert res_win.baseline_metrics == res_trunc.baseline_metrics == res_mut.baseline_metrics
    assert res_win.adjusted_metrics == res_trunc.adjusted_metrics == res_mut.adjusted_metrics

    # Round-trip fallback when spread_group_id is None
    rt_fills = pa.Table.from_pylist([
        {"fill_id": "r1", "timestamp_utc": _utc("2026-01-01", 1), "instrument_id": "BTC", "side": "BUY", "qty": 0.1, "price": 1000.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "r2", "timestamp_utc": _utc("2026-01-01", 5), "instrument_id": "BTC", "side": "SELL", "qty": 0.1, "price": 1200.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "r3", "timestamp_utc": _utc("2026-01-02", 1), "instrument_id": "BTC", "side": "BUY", "qty": 0.2, "price": 1000.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "r4", "timestamp_utc": _utc("2026-01-02", 5), "instrument_id": "BTC", "side": "SELL", "qty": 0.2, "price": 1300.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ], schema=TABLE_SCHEMAS["fills"])
    rt_eq = pa.table({
        "timestamp_utc": [_utc("2026-01-01", 23), _utc("2026-01-02", 23)],
        "session_date": ["2026-01-01", "2026-01-02"], "equity": [10_020.0, 10_080.0], "pnl": [20.0, 60.0],
    }, schema=TABLE_SCHEMAS["equity"])
    res_rt = analyze_drop_top_k(_make_record(fills=rt_fills, equity=rt_eq), k=1, book=10_000.0, capital_base=10_000.0, session_calendar=cal)
    assert [e.event_id for e in res_rt.ranked_events] == ["rt:BTC:1", "rt:BTC:0"]
    assert res_rt.dropped_event_ids == ("rt:BTC:1",) and res_rt.dropped_pnl == pytest.approx(60.0)


def test_c2_i2_delta_sharpe_utc_365_zero_vs_nan_and_calendar_mismatch() -> None:
    """NERE-3172 C2 (I2): 30-day UTC_24X7 ΔSR distinguishes 0.0 flat vs NaN missing, uses 365.0, fails closed on mismatch."""
    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-30")
    dates = [d.strftime("%Y-%m-%d") for d in cal.sessions()]
    assert len(dates) == 30

    rng = np.random.default_rng(42)
    cand_vals = rng.normal(0.002, 0.01, size=30)
    cand_vals[[4, 11, 22]] = 0.0  # 3 explicit flat-position 0.0 days
    bench_vals = rng.normal(0.001, 0.01, size=30)

    cand_s = pd.Series(cand_vals, index=dates, dtype=float)
    missing_day = dates[14]  # "2026-01-15"
    bench_s_missing = pd.Series(bench_vals, index=dates, dtype=float).drop(index=missing_day)

    # 1. Default missing_policy='propagate_nan': NEVER fillna(0); candidate flat 0.0 days preserved; benchmark NaN flagged.
    res_prop = compute_delta_sharpe(cand_s, bench_s_missing, session_calendar=cal)
    assert isinstance(res_prop, DeltaSharpeResult)
    assert res_prop.annual_trading_days == 365.0
    assert res_prop.n_calendar_sessions == 30 and res_prop.n_valid_overlap == 29
    assert res_prop.candidate_zero_return_days == 3 and res_prop.candidate_missing_dates == ()
    assert res_prop.benchmark_missing_dates == (missing_day,)
    assert res_prop.status == "missing_observations"
    assert res_prop.benchmark_sharpe is None and res_prop.delta_sharpe is None
    assert res_prop.aligned_returns.loc[dates[4], "candidate"] == 0.0
    assert np.isnan(res_prop.aligned_returns.loc[missing_day, "benchmark"])
    expected_cand_sr_365 = float(np.mean(cand_vals) / np.std(cand_vals, ddof=1) * np.sqrt(365.0))
    assert res_prop.candidate_sharpe == pytest.approx(expected_cand_sr_365, abs=1e-12)

    # 2. missing_policy='raise': fails closed citing missing day.
    with pytest.raises(ValueError, match=missing_day):
        compute_delta_sharpe(cand_s, bench_s_missing, session_calendar=cal, missing_policy="raise")

    # 3. missing_policy='pairwise': drops missing day (never fills 0.0), keeps 3 flat 0.0 days, uses sqrt(365.0).
    res_pw = compute_delta_sharpe(cand_s, bench_s_missing, session_calendar=cal, missing_policy="pairwise")
    assert res_pw.status == "ok_pairwise_excluded_missing" and res_pw.annual_trading_days == 365.0
    keep = np.arange(30) != 14
    c_29, b_29 = cand_vals[keep], bench_vals[keep]
    sr_c29 = float(np.mean(c_29) / np.std(c_29, ddof=1) * np.sqrt(365.0))
    sr_b29 = float(np.mean(b_29) / np.std(b_29, ddof=1) * np.sqrt(365.0))
    assert res_pw.delta_sharpe == pytest.approx(sr_c29 - sr_b29, abs=1e-12)
    # Must strictly differ from a buggy fillna(0) benchmark!
    b_buggy_fill0 = bench_vals.copy()
    b_buggy_fill0[14] = 0.0
    sr_b_fill0 = float(np.mean(b_buggy_fill0) / np.std(b_buggy_fill0, ddof=1) * np.sqrt(365.0))
    assert res_pw.benchmark_sharpe != pytest.approx(sr_b_fill0, abs=1e-6)

    # 4. Complete 30-day portfolio blend (daily & buy_and_hold) with ExecutionRecord inputs.
    bench_complete = pd.Series(bench_vals, index=dates, dtype=float)
    res_blend = compute_delta_sharpe(
        cand_s, bench_complete, session_calendar=cal, w_base=0.7, w_cand=0.3, rebalance="daily",
    )
    bl_expected = 0.7 * bench_vals + 0.3 * cand_vals
    sr_bl = float(np.mean(bl_expected) / np.std(bl_expected, ddof=1) * np.sqrt(365.0))
    sr_b30 = float(np.mean(bench_vals) / np.std(bench_vals, ddof=1) * np.sqrt(365.0))
    assert res_blend.status == "ok" and res_blend.delta_sharpe == pytest.approx(sr_bl - sr_b30, abs=1e-12)
    res_bah = compute_delta_sharpe(
        cand_s, bench_complete, session_calendar=cal, w_base=0.7, w_cand=0.3, rebalance="buy_and_hold",
    )
    assert res_bah.status == "ok" and res_bah.delta_sharpe is not None
    # Prefix invariance (I1) on buy_and_hold blended returns before a future missing day:
    res_bah_miss = compute_delta_sharpe(
        cand_s, bench_s_missing, session_calendar=cal, w_base=0.7, w_cand=0.3, rebalance="buy_and_hold",
    )
    np.testing.assert_allclose(
        res_bah_miss.aligned_returns["blended"].iloc[:14].to_numpy(),
        res_bah.aligned_returns["blended"].iloc[:14].to_numpy(),
        rtol=0.0, atol=1e-12,
    )
    assert res_bah_miss.aligned_returns["blended"].iloc[14:].isna().all()
    assert res_bah_miss.delta_sharpe is None and res_bah_miss.status == "missing_observations"

    # 5. Calendar mismatch fail-closed (record calendar_id mismatch, series attrs mismatch, and weekend on 5-day cal).
    bad_eq = pa.table({
        "timestamp_utc": [_utc(d, 23, 59) for d in dates], "session_date": dates,
        "equity": [10_000.0 * (1.0 + s) for s in np.cumsum(cand_vals)], "pnl": (10_000.0 * cand_vals).tolist(),
    }, schema=TABLE_SCHEMAS["equity"])
    bad_cal_rec = _make_record(equity=bad_eq, calendar_id="XSHG", periods_per_year=252.0)
    with pytest.raises(ValueError, match="calendar_id mismatch"):
        compute_delta_sharpe(bad_cal_rec, bench_complete, session_calendar=cal, candidate_capital_base=10_000.0)

    cal_5d = SessionCalendar(
        "SYNTH_5D", "2026-01-01", "2026-01-30",
        custom_sessions={"timezone": "UTC", "weekdays": [0, 1, 2, 3, 4], "segments": [{"open": "09:00", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0}]},
    )
    with pytest.raises(ValueError, match="non-session"):
        compute_delta_sharpe(cand_s, bench_complete, session_calendar=cal_5d)


def _write_synth_bundle(tmp_path: Path, slot: Any) -> Path:
    bdir, src = tmp_path / "bundle", tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    mf, rf, nf, ef = src / "w.json", src / "r.csv", src / "n.csv", src / "e.json"
    mf.write_text('{"index":{"models":[{"train_end":"2026-01-01","weights":{"f1":1.0},"feature_names":["f1"]}]},"metadata":{"method":"weighted_sum"}}\n', encoding="utf-8")
    rf.write_text("date,net_return\n2026-01-01,0.0\n", encoding="utf-8")
    nf.write_text("date,nav\n2026-01-01,1.0\n", encoding="utf-8")
    ef.write_text(json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r1", "execution_id": "e1", "config_sha256": _SHA_B, "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}, "metrics": {}, "artifacts": []}), encoding="utf-8")
    ep = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session", True, 1.0, 0.0, 0.5, None)
    bundle = StrategyBundle(
        strategy_id="synth_btc_min_notional", slot_id=slot.slot_id, slot_config_hash="1" * 64, calendar_hash=slot.calendar.calendar_hash,
        slot_data_fingerprint={"snapshot": slot.slot_id}, frequency="1d",
        factors=(StrategyFactorSpec("f1", "3" * 64, "1d", "zscore", (), "factors.f1"),), synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/w.json", sha256_file(mf), "model_bundle", mf.stat().st_size),),
        preprocessing_params={"preprocess": {"f1": "zscore"}}, random_seed=42, rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 1},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=True, benchmark_instrument=None,
        performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.0, "max_drawdown": -0.05, "annual_turnover": 1.0},
        backtest_returns=BundleArtifactRef("backtest/r.csv", sha256_file(rf), "backtest_returns", rf.stat().st_size),
        backtest_nav=BundleArtifactRef("backtest/n.csv", sha256_file(nf), "backtest_nav", nf.stat().st_size),
        execution_result_ref="provenance/e.json", execution_result_sha256=sha256_file(ef),
    )
    write_strategy_bundle(bundle, bdir, source_files={"models/w.json": mf, "backtest/r.csv": rf, "backtest/n.csv": nf, "provenance/e.json": ef})
    return bdir


def _build_crypto_min_notional_env(tmp_path: Path) -> dict[str, Any]:
    """Build real synthetic crypto-perp env with qty_step=0.001, min_notional=10.0, price=8000, weight=0.008."""
    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-10")
    days = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    opens = {s: cal.session_on(s, "ETH").segments[0][0] for s in days}
    cid = "BTCUSDT.BINANCE"
    db_path = tmp_path / "crypto_market.duckdb"
    profile = MarketDbProfile(
        schema_version=1, db_id="synth_crypto_v1", market_domain="custom:crypto_perp",
        allowed_slot_providers=("duckdb_table",), asset_classes=("futures",),
        exchanges=("BINANCE",), exchange_aliases={}, timezone="UTC",
        calendar_id="UTC_24X7", calendar_source="builtin", calendar_coverage="2026-01-01..2026-01-10",
        instrument_id_pattern=r"^[A-Z0-9]+\.BINANCE$", currency="USDT", frequencies=("1d",),
        session_views=("ETH",), default_execution_profile="crypto_perp_sim",
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-01-01T00:00:00Z",
    )
    init_market_db(db_path, profile)
    prices_open = [8000.0, 8100.0, 8250.0, 8400.0]
    prices_close = [8100.0, 8250.0, 8400.0, 8500.0]
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE instrument_metadata ("
            "instrument_id VARCHAR, exchange VARCHAR, asset_class VARCHAR, calendar_id VARCHAR, timezone VARCHAR, "
            "point_value DOUBLE, qty_step DOUBLE, min_qty DOUBLE, min_notional DOUBLE, "
            "instrument_kind VARCHAR, venue VARCHAR, settlement_currency VARCHAR, pnl_model VARCHAR)"
        )
        conn.execute(
            "INSERT INTO instrument_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [cid, "BINANCE", "futures", "UTC_24X7", "UTC", 1.0, 0.001, 0.001, 10.0, "linear_perp", "BINANCE", "USDT", "linear"],
        )
        bars_df = pd.DataFrame([
            {"instrument_id": cid, "timestamp_utc": opens[s], "frequency": "1d", "open": o, "high": max(o, c), "low": min(o, c), "close": c, "volume": 100.0}
            for s, o, c in zip(days, prices_open, prices_close)
        ])
        conn.register("bars_src", bars_df)
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM bars_src")
        register_entry(conn, CatalogEntry("1d", "market_bars", calendar_hash=cal.calendar_hash))
    spec = InstrumentSpec(
        cid, "futures", "USDT", contract_multiplier=1.0, qty_step=0.001, min_qty=0.001, min_notional=10.0,
        instrument_kind="linear_perp", venue="BINANCE", settlement_currency="USDT", pnl_model="linear",
    )
    slot = SimpleNamespace(
        slot_id="synth_crypto_um_perp", slot_config_hash="e" * 64, adjustment_policy="none",
        calendar=cal, market_db_profile=profile,
        bar_feed=SimpleNamespace(view="ETH", frequency=None, bucket_strategy="left_open", provider_kind="futures"),
        universe=SimpleNamespace(asset_class="futures", currency="USDT", instrument_spec=lambda k: spec),
        microstructure=SimpleNamespace(tradability_mask=lambda g, instrument_id=None: pd.Series(True, index=g.index, dtype=bool)),
    )
    bundle_dir = _write_synth_bundle(tmp_path, slot)
    sig_dir = tmp_path / "signal_pack_v2"
    # weight oscillates 0.008 -> 0.0 -> 0.008 -> 0.0:
    # $1k -> $8 notional (< $10 min_notional => REJECTED, 0 fills); $10k -> $75-$80 notional (=> FILLED, 0 rejects).
    weights = [0.008, 0.0, 0.008, 0.0]
    sig_rows = [
        {"timestamp_utc": opens[s].strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": s, "instrument_id": cid, "target_weight": w}
        for s, w in zip(days, weights)
    ]
    SignalExportTarget().export(bundle_dir, sig_dir, target_positions=sig_rows, market_db=db_path, slot=slot)
    bindings = {"market_dbs": {profile.db_id: str(db_path)}}
    return {"signal_v2": sig_dir, "slot": slot, "bindings": bindings, "db_path": db_path}


def test_c3_multi_capital_batch_independent_paths_and_min_notional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3172 C3: Independent $1k vs $10k execution produces distinct execution_record.v2 & real min_notional rejection."""
    env = _build_crypto_min_notional_env(tmp_path)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])

    batch = run_capital_batch(
        bundle=env["signal_v2"],
        output_root=tmp_path / "batch_out",
        capitals=[1000.0, 10000.0],
        backend="vectorbt_native",
    )
    assert batch.all_ok is True
    assert batch.capitals == (1000.0, 10000.0)
    t_1k, t_10k = batch.tiers
    assert t_1k.execution_record_path is not None and t_10k.execution_record_path is not None
    assert t_1k.execution_record_path != t_10k.execution_record_path

    # Verify both tiers produced valid independent execution_record.v2 artifacts.
    rec_1k = read_execution_record(t_1k.execution_record_path)
    rec_10k = read_execution_record(t_10k.execution_record_path)
    assert rec_1k.metadata.schema_version == "execution_record.v2"
    assert rec_10k.metadata.schema_version == "execution_record.v2"
    assert t_1k.annual_trading_days == 365.0 and t_10k.annual_trading_days == 365.0

    # $1k tier genuinely rejected by min_notional ($8 < $10) -> 0 fills, min_notional_rejected_count >= 1!
    # $10k tier genuinely filled ($80 >= $10) -> fill_count >= 1, min_notional_rejected_count == 0, non-zero return!
    assert t_1k.fill_count == 0 and (t_1k.min_notional_rejected_count or 0) >= 1
    assert (t_10k.fill_count or 0) >= 1 and t_10k.min_notional_rejected_count == 0
    assert t_1k.returns == 0.0 and (t_10k.returns or 0.0) > 0.0

    df = batch.to_dataframe()
    assert list(df["initial_capital"]) == [1000.0, 10000.0]
    assert {"sharpe", "returns", "fill_count", "min_notional_rejected_count", "execution_record_path"} <= set(df.columns)


def test_capital_batch_validation_and_nautilus_rejected_orders_parsing(tmp_path: Path) -> None:
    """Validate fail-closed inputs and rejected_orders diagnostics parsing for external backends."""
    assert DEFAULT_CAPITAL_TIERS == (1000.0, 2000.0, 10000.0, 20000.0)
    for bad_caps in ([], [-100.0], [0.0], [float("nan")], [True], [1000.0, 1000.0]):
        with pytest.raises(ValueError):
            run_capital_batch(bundle="b", output_root=tmp_path, capitals=bad_caps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="run_id_prefix"):
        run_capital_batch(bundle="b", output_root=tmp_path, capitals=[1000.0], run_id_prefix="../escape")

    # Verify custom runner + rejected_orders reason='below_min_notional' counting across 4 default tiers.
    seen_caps: list[float] = []
    def _fake_runner(ns: argparse.Namespace) -> harness_runner.HarnessResult:
        seen_caps.append(float(ns.initial_capital))
        rej_list = [{"reason": REJECT_BELOW_MIN_NOTIONAL}, {"reason": "price_limit"}] if ns.initial_capital <= 2000.0 else []
        return harness_runner.HarnessResult(
            action="backtest", ok=True, exit_code=0, status="succeeded", reason="ok", mode="local",
            output_dir=tmp_path / ns.run_id, command=["backtest"],
            metrics={
                "record_metrics": {"sharpe": 1.5, "returns": 0.2, "drawdown": 0.05, "turnover": 0.1, "annual_trading_days": 365.0},
                "diagnostics": {"rejected_orders": rej_list},
            },
            artifacts=[], warnings=[], run_id=ns.run_id, backend="nautilus",
        )

    res = run_capital_batch(bundle="b", output_root=tmp_path, capitals=np.array(DEFAULT_CAPITAL_TIERS), backtest_runner=_fake_runner)
    assert seen_caps == [1000.0, 2000.0, 10000.0, 20000.0]
    assert [t.min_notional_rejected_count for t in res.tiers] == [1, 1, 0, 0]
    assert res.to_dict()["all_ok"] is True


def _review_ledger(trades: list[tuple[str, float, float]], pnls: list[float], group: str | None = None):
    days = ["2026-01-01", "2026-01-02", "2026-01-03"]
    cal = SessionCalendar("UTC_24X7", days[0], "2026-01-05")
    fills = pa.Table.from_pylist([
        dict(fill_id=f"f{i}", timestamp_utc=_utc(days[i], 12), instrument_id="SYN",
             side=side, qty=qty, price=price, multiplier=1., fee=0., spread_group_id=group)
        for i, (side, qty, price) in enumerate(trades)
    ], schema=TABLE_SCHEMAS["fills"])
    eq = pa.table(dict(session_date=days, timestamp_utc=[_utc(d, 23) for d in days],
                       equity=1000. + np.cumsum(pnls), pnl=pnls), schema=TABLE_SCHEMAS["equity"])
    return _make_record(fills=fills, equity=eq), cal, days


def test_drop_top_k_retains_opening_basis_before_window() -> None:
    """Gate 1 R1 P0 #1: Cross-window close retains pre-window opening cost basis."""
    rec, cal, days = _review_ledger([("BUY", 1., 100.), ("SELL", 1., 120.)], [0., 20., 0.], "event")
    out = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000.,
                             session_calendar=cal, window_start=days[1])
    assert out.ranked_events[0].is_closed
    assert out.dropped_pnl == pytest.approx(20.)
    assert out.adjusted_metrics.returns == pytest.approx(0.)


def test_drop_top_k_splits_reversal_roundtrips() -> None:
    """Gate 1 R1 P0 #2: Reversal fill without spread_group_id splits into close + open round-trips."""
    rec, cal, _ = _review_ledger(
        [("BUY", 1., 100.), ("SELL", 2., 120.), ("BUY", 1., 130.)], [0., 20., -10.])
    out = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal)
    assert [e.event_pnl for e in out.ranked_events] == pytest.approx([20., -10.])
    assert out.dropped_pnl == pytest.approx(20.)


def test_drop_top_k_rejects_original_record_for_roundtrip_rerun() -> None:
    """Gate 1 R1 P1 #3a: Counterfactual rerun fails closed for unverified/leaked round-trip record."""
    rec, cal, _ = _review_ledger(
        [("BUY", 1., 100.), ("SELL", 1., 120.)], [0., 20., 0.])
    with pytest.raises(ValueError):
        analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal,
                           mode="counterfactual_rerun", counterfactual_record=rec)


def test_drop_top_k_prefers_spread_group_over_fallback_mapping() -> None:
    """Gate 1 R1 P1 #3b: fills.spread_group_id takes precedence over fill_event_map fallback."""
    rec, cal, _ = _review_ledger(
        [("BUY", 1., 100.), ("SELL", 1., 120.)], [0., 20., 0.], "event")
    out = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal,
                             fill_event_map={"f0": "fallback"})
    assert [(e.event_id, e.fill_count) for e in out.ranked_events] == [("event", 2)]


def test_drop_top_k_adjusted_exposure_excludes_removed_event() -> None:
    """Gate 1 R1 P1 #4: Attribution mode removes dropped event's daily_positions exposure."""
    rec, cal, days = _review_ledger(
        [("BUY", 1., 100.), ("SELL", 1., 120.)], [0., 20., 0.], "event")
    positions = pa.Table.from_pylist(
        [{"session_date": days[0], "instrument_id": "SYN", "qty": 1.}],
        schema=TABLE_SCHEMAS["daily_positions"])
    rec = _make_record(fills=rec.fills, equity=rec.equity, daily_positions=positions)
    out = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal)
    series = out.adjusted_metrics.count_series
    assert series is None or tuple(series.long_count) == (0, 0, 0)


def test_delta_sharpe_rejects_shifted_utc_record_timestamps() -> None:
    """Gate 1 R1 P1 #5 (I2): ΔSR verifies equity.timestamp_utc ownership against session_date."""
    rec, cal, days = _review_ledger([], [10., 20., -10.])
    ref, _, _ = _review_ledger([], [5., -10., 10.])
    field = rec.equity.schema.field("timestamp_utc")
    shifted = pa.array([pd.Timestamp(_utc(d, 23)) + pd.Timedelta(days=1) for d in days],
                       type=field.type)
    eq = rec.equity.set_column(0, field, shifted)
    with pytest.raises(ValueError):
        compute_delta_sharpe(_make_record(equity=eq), ref, session_calendar=cal, end_date=days[-1])


def test_delta_sharpe_buy_and_hold_does_not_bridge_unknown_weight() -> None:
    """Gate 1 R1 P1 #6: buy_and_hold + pairwise does not bridge over missing days with unknown weights."""
    _, cal, days = _review_ledger([], [0., 0., 0.])
    cand = pd.Series([.3, .2, -.1], index=days)
    base = pd.Series([.1, np.nan, .3], index=days)
    out = compute_delta_sharpe(cand, base, session_calendar=cal, end_date=days[-1],
                               w_base=.5, w_cand=.5, rebalance="buy_and_hold",
                               missing_policy="pairwise")
    assert out.delta_sharpe is None


def test_capital_batch_retries_incomplete_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 1 R1 P1 #7: Failed diagnostics write must not publish reusable cache without diagnostics."""
    env = _build_crypto_min_notional_env(tmp_path)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    args = dict(bundle=env["signal_v2"], output_root=tmp_path / "batch",
                capitals=[1000., 10000.], backend="vectorbt_native")
    write = bt_diag._write_json_anchored
    def fail_diagnostics(path: Path, payload: Any, **kwargs: Any) -> Any:
        if path.name == "diagnostics.json":
            raise OSError("synthetic diagnostics write failure")
        return write(path, payload, **kwargs)
    with monkeypatch.context() as mp:
        mp.setattr(bt_diag, "_write_json_anchored", fail_diagnostics)
        assert not run_capital_batch(**args).all_ok
    retry = run_capital_batch(**args)
    assert retry.all_ok
    assert [tier.min_notional_rejected_count for tier in retry.tiers] == [1, 0]


def test_counterfactual_rerun_accepts_reused_local_fill_numbers() -> None:
    """Gate 1 R2 P1 #1: Valid counterfactual rerun with re-numbered local vbt:* fill_ids succeeds."""
    from dataclasses import replace

    rec, cal, _ = _c1_five_dual_leg_record()
    kept = rec.fills.filter(pa.array([sg != "ev_top" for sg in rec.fills["spread_group_id"].to_pylist()]))
    kept_flows = rec.cashflows.filter(pa.array([cid != "cf_ev_top" for cid in rec.cashflows["cashflow_id"].to_pylist()]))

    def numbered(fills: pa.Table) -> pa.Table:
        return fills.set_column(0, fills.schema.field("fill_id"),
                                pa.array([f"vbt:{i}" for i in range(fills.num_rows)]))

    cf_pnls = [0., 48., 51., 19., -31., 0.]
    cf_eq = pa.table(dict(timestamp_utc=rec.equity["timestamp_utc"],
                          session_date=rec.equity["session_date"],
                          equity=10_000. + np.cumsum(cf_pnls), pnl=cf_pnls),
                     schema=TABLE_SCHEMAS["equity"])
    base = replace(rec, fills=numbered(rec.fills))
    rerun = _make_record(fills=numbered(kept), equity=cf_eq, cashflows=kept_flows)
    out = analyze_drop_top_k(base, k=1, book=10_000., capital_base=10_000.,
                             session_calendar=cal, mode="counterfactual_rerun",
                             counterfactual_record=rerun)
    assert out.dropped_event_ids == ("ev_top",)
    assert out.adjusted_metrics == compute_record_metrics(
        rerun, book=10_000., capital_base=10_000., session_calendar=cal)


def test_delta_sharpe_accepts_utc_daily_close_at_calendar_end() -> None:
    """Gate 1 R2 P1 #2 (I2): ΔSR accepts legal UTC_24X7 1d close anchor on the final covered session."""
    rec, _, days = _review_ledger([], [10., 20., -10.])
    cal = SessionCalendar("UTC_24X7", days[0], days[-1])
    field = rec.equity.schema.field("timestamp_utc")
    closes = pa.array(cal.bar_grid("1d")["timestamp_utc"], type=field.type)
    equity = rec.equity.set_column(0, field, closes)
    candidate = _make_record(equity=equity)
    benchmark = pd.Series([.005, -.01, .01], index=days)
    result = compute_delta_sharpe(candidate, benchmark, session_calendar=cal)
    assert result.status == "ok"
    assert result.n_valid_overlap == 3
    assert result.annual_trading_days == 365.0


def test_counterfactual_rejects_unchanged_roundtrip_fills_with_changed_equity() -> None:
    """Gate 1 R3 P1 / Leader R4 ruling: Auto round-trips without stable event ID always fail closed in counterfactual_rerun."""
    from dataclasses import replace

    rec, cal, _ = _review_ledger(
        [("BUY", 1., 100.), ("SELL", 1., 120.)], [0., 20., 0.])
    i = rec.equity.schema.get_field_index("equity")
    field = rec.equity.schema.field(i)
    equity = rec.equity.set_column(i, field, pa.array([1100., 1120., 1120.], type=field.type))
    rerun = replace(rec, equity=equity)
    with pytest.raises(ValueError, match="spread_group_id|fill_event_map"):
        analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000.,
                           session_calendar=cal, mode="counterfactual_rerun",
                           counterfactual_record=rerun, dropped_event_ids=("rt:SYN:0",))


def test_cb8_funding_same_ns_as_reversal_attributes_to_pre_fill_roundtrip() -> None:
    """NERE-3186 CB-8 (I1/I6): Same-ns funding during reversal attributes to pre-fill round-trip (< ts_ns)."""
    day = "2026-01-01"
    cal = SessionCalendar("UTC_24X7", day, "2026-01-02")
    cid = "BTCUSDT.BINANCE"
    fills = pa.Table.from_pylist([
        {"fill_id": "f0", "timestamp_utc": _utc(day, 0), "instrument_id": cid, "side": "BUY", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f1", "timestamp_utc": _utc(day, 8), "instrument_id": cid, "side": "SELL", "qty": 2.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f2", "timestamp_utc": _utc(day, 12), "instrument_id": cid, "side": "BUY", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ], schema=TABLE_SCHEMAS["fills"])
    cfs = pa.Table.from_pylist([
        {"cashflow_id": "cf_fund_8", "timestamp_utc": _utc(day, 8), "session_date": day, "instrument_id": cid, "venue": "BINANCE", "kind": "funding", "amount": -10.0, "currency": "USDT", "fx_rate_to_base": 1.0},
    ], schema=TABLE_SCHEMAS["cashflows"])
    eq = pa.table({
        "timestamp_utc": [_utc(day, 23, 59)], "session_date": [day], "equity": [990.0], "pnl": [-10.0],
    }, schema=TABLE_SCHEMAS["equity"])
    rec = _make_record(fills=fills, equity=eq, cashflows=cfs)

    res = analyze_drop_top_k(rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
    by_id = {e.event_id: e for e in res.ranked_events}
    assert by_id[f"rt:{cid}:0"].cashflow_pnl == pytest.approx(-10.0)
    assert by_id[f"rt:{cid}:0"].event_pnl == pytest.approx(-10.0)
    assert by_id[f"rt:{cid}:1"].cashflow_pnl == pytest.approx(0.0)
    assert by_id[f"rt:{cid}:1"].event_pnl == pytest.approx(0.0)
    assert res.dropped_event_ids == (f"rt:{cid}:1",)
    assert res.dropped_pnl == pytest.approx(0.0)

    # Explicit cashflow_event_map retains top priority over automatic attribution.
    res_mapped = analyze_drop_top_k(
        rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal,
        cashflow_event_map={"cf_fund_8": f"rt:{cid}:1"},
    )
    mapped_by_id = {e.event_id: e for e in res_mapped.ranked_events}
    assert mapped_by_id[f"rt:{cid}:1"].cashflow_pnl == pytest.approx(-10.0)
    assert res_mapped.dropped_event_ids == (f"rt:{cid}:0",)


def test_cb8_same_ns_funding_vs_non_funding_spread_group_priority() -> None:
    """NERE-3186 CB-8: Funding uses pre-fill (< ts_ns) while non-funding (gas) keeps opening-fill (<= ts_ns)."""
    day = "2026-01-01"
    cal = SessionCalendar("UTC_24X7", day, "2026-01-02")
    cid = "ETHUSDT.BINANCE"
    fills = pa.Table.from_pylist([
        {"fill_id": "f0", "timestamp_utc": _utc(day, 0), "instrument_id": cid, "side": "BUY", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_old"},
        {"fill_id": "f1", "timestamp_utc": _utc(day, 8), "instrument_id": cid, "side": "SELL", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_old"},
        {"fill_id": "f2", "timestamp_utc": _utc(day, 8), "instrument_id": cid, "side": "BUY", "qty": 2.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_new"},
        {"fill_id": "f3", "timestamp_utc": _utc(day, 12), "instrument_id": cid, "side": "SELL", "qty": 2.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_new"},
    ], schema=TABLE_SCHEMAS["fills"])
    cfs = pa.Table.from_pylist([
        {"cashflow_id": "cf_gas_0", "timestamp_utc": _utc(day, 0), "session_date": day, "instrument_id": cid, "venue": "BINANCE", "kind": "gas", "amount": -2.0, "currency": "USDT", "fx_rate_to_base": 1.0},
        {"cashflow_id": "cf_fund_8", "timestamp_utc": _utc(day, 8), "session_date": day, "instrument_id": cid, "venue": "BINANCE", "kind": "funding", "amount": -10.0, "currency": "USDT", "fx_rate_to_base": 1.0},
    ], schema=TABLE_SCHEMAS["cashflows"])
    eq = pa.table({
        "timestamp_utc": [_utc(day, 23, 59)], "session_date": [day], "equity": [988.0], "pnl": [-12.0],
    }, schema=TABLE_SCHEMAS["equity"])
    res = analyze_drop_top_k(_make_record(fills=fills, equity=eq, cashflows=cfs), k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
    by_id = {e.event_id: e for e in res.ranked_events}
    assert by_id["ev_old"].cashflow_pnl == pytest.approx(-12.0)
    assert by_id["ev_new"].cashflow_pnl == pytest.approx(0.0)
    assert res.dropped_event_ids == ("ev_new",)


@pytest.mark.parametrize("funding_hour", [7, 8])
def test_cb8_funding_with_flat_pre_fill_position(funding_hour: int) -> None:
    """Gate 1 R1 P1-1 (CB-8): Auto funding uses strictly pre-fill (< ts_ns) positions; flat pre-fill stays unattributed."""
    day = "2026-01-01"
    cal = SessionCalendar("UTC_24X7", day, "2026-01-02")
    fills = pa.Table.from_pylist([
        dict(fill_id=f"f{i}", timestamp_utc=_utc(day, hour), instrument_id="SYN",
             side=side, qty=1., price=100., multiplier=1., fee=0.)
        for i, (hour, side) in enumerate([(1, "BUY"), (4, "SELL"), (8, "BUY"), (12, "SELL")])
    ], schema=TABLE_SCHEMAS["fills"])
    cashflows = pa.Table.from_pylist([
        dict(cashflow_id="cf", timestamp_utc=_utc(day, funding_hour), session_date=day,
             instrument_id="SYN", kind="funding", amount=10., currency="USDT",
             fx_rate_to_base=1.)
    ], schema=TABLE_SCHEMAS["cashflows"])
    equity = pa.Table.from_pylist([
        dict(timestamp_utc=_utc(day, 23), session_date=day, equity=1010., pnl=10.)
    ], schema=TABLE_SCHEMAS["equity"])
    rec = _make_record(fills=fills, equity=equity, cashflows=cashflows)
    result = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal)
    assert [e.cashflow_pnl for e in result.ranked_events] == [0., 0.]
    assert result.dropped_event_ids == ("rt:SYN:0",)


def test_cb9_capital_batch_propagates_v1_retired_and_fails_corrupt_record(tmp_path: Path) -> None:
    """NERE-3186 CB-9: run_capital_batch raises RetiredExecutionRecordError on v1 and marks corrupt ledgers not ok."""
    def _runner_for(record_dir: Path) -> Any:
        def _run(ns: argparse.Namespace) -> harness_runner.HarnessResult:
            return harness_runner.HarnessResult(
                action="backtest", ok=True, exit_code=0, status="succeeded", reason="ok", mode="local",
                output_dir=tmp_path / ns.run_id, command=["backtest"],
                metrics={"record_metrics": {"sharpe": 1.0, "returns": 0.1, "drawdown": 0.01, "turnover": 0.1, "annual_trading_days": 365.0}},
                artifacts=[{"artifact_type": "execution_record", "path": str(record_dir)}],
                warnings=[], run_id=ns.run_id, backend="vectorbt_native",
            )
        return _run

    v1_dir = tmp_path / "rec_v1"
    v1_dir.mkdir()
    (v1_dir / "record.json").write_text(json.dumps({"schema_version": "execution_record.v1"}), encoding="utf-8")
    with pytest.raises(ExecutionRecordError, match="execution_record.v2") as exc_info:
        run_capital_batch(bundle="b", output_root=tmp_path / "out_v1", capitals=[1000.0], backtest_runner=_runner_for(v1_dir))
    assert isinstance(exc_info.value, RetiredExecutionRecordError)

    corrupt_dir = tmp_path / "rec_corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "record.json").write_text(json.dumps({"schema_version": "execution_record.v99"}), encoding="utf-8")
    batch = run_capital_batch(bundle="b", output_root=tmp_path / "out_corrupt", capitals=[1000.0], backtest_runner=_runner_for(corrupt_dir))
    assert batch.all_ok is False
    assert batch.tiers[0].ok is False
    assert batch.tiers[0].exit_code != 0
    assert batch.tiers[0].fill_count is None
    assert batch.tiers[0].error is not None and "execution_record.v2" in batch.tiers[0].error


def test_drop_top_k_funding_after_previous_session_close(tmp_path: Path) -> None:
    """NERE-3187 P1-1 (I6): Cross-midnight D bar_close entry precedes D+1 00:00Z funding at identical ns."""
    from test_backtest_backend_crypto_perp_native import (
        _C, _S0, _S1, _perp_rules, _replay, _signal, _ts, CryptoPerpConfig,
    )
    funding = pd.DataFrame([dict(instrument_id=_C, funding_rate=.06,
                                 timestamp_utc=_ts(f"{_S1}T00:00:00Z"))])
    env, _, record = _replay(
        tmp_path, [_signal(_S0, 20, .1)], funding=funding,
        cfg=CryptoPerpConfig(initial_capital=10_000, margin_mode="isolated",
                             liquidation_fee_rate=.005),
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0, settlement_hours=[8]),
    )
    assert record.cashflows["amount"].to_pylist() == [-60., -5.]
    result = analyze_drop_top_k(
        record, k=1, book=10_000, capital_base=10_000,
        session_calendar=env["slot"].calendar, bar_frequency="4h",
        verified_fill_sessions={"f-000001": _S0, "liq-close-000002": _S1},
    )
    assert result.ranked_events[0].cashflow_pnl == result.dropped_pnl == -65.


@pytest.mark.parametrize(
    ("fill_specs", "verified_sessions", "expected_cf_by_id"),
    [
        # D bar_close open (+1) then D+1 00:00Z reversal (-2) & close (+1): D+1 funding goes 100% to rt:0.
        (
            [("f0", "2026-01-02", 0, "BUY", 1.0), ("f1", "2026-01-02", 0, "SELL", 2.0), ("f2", "2026-01-02", 12, "BUY", 1.0)],
            {"f0": "2026-01-01", "f1": "2026-01-02", "f2": "2026-01-02"},
            {"rt:SYN:0": -10.0, "rt:SYN:1": 0.0},
        ),
        # D intraday open (+1) closed at D bar_close (-1, 2026-01-02 00:00Z, sess=D): flat before D+1 funding -> 0.
        (
            [("f0", "2026-01-01", 12, "BUY", 1.0), ("f1", "2026-01-02", 0, "SELL", 1.0)],
            {"f0": "2026-01-01", "f1": "2026-01-01"},
            {"rt:SYN:0": 0.0},
        ),
        # Same-session D+1 00:00Z open (+1) & close (-1): funding precedes same-session fill -> flat pre-fill -> 0.
        (
            [("f0", "2026-01-02", 0, "BUY", 1.0), ("f1", "2026-01-02", 12, "SELL", 1.0)],
            {"f0": "2026-01-02", "f1": "2026-01-02"},
            {"rt:SYN:0": 0.0},
        ),
    ],
    ids=["cross_midnight_reversal", "closed_at_prev_session_close", "same_session_midnight_open"],
)
def test_p1_1_midnight_funding_session_boundary_cases(
    fill_specs: list[tuple[str, str, int, str, float]],
    verified_sessions: dict[str, str],
    expected_cf_by_id: dict[str, float],
) -> None:
    """NERE-3187 P1-1 (I6): Joint (ts_ns, session_date) ordering preserves same-session precedence & explicit maps."""
    days = ["2026-01-01", "2026-01-02"]
    cal = SessionCalendar("UTC_24X7", days[0], "2026-01-03")
    fills = pa.Table.from_pylist([
        dict(fill_id=fid, timestamp_utc=_utc(d, h), instrument_id="SYN", side=side, qty=qty, price=100.0, multiplier=1.0, fee=0.0)
        for fid, d, h, side, qty in fill_specs
    ], schema=TABLE_SCHEMAS["fills"])
    cfs = pa.Table.from_pylist([
        dict(cashflow_id="cf_mid", timestamp_utc=_utc("2026-01-02", 0), session_date="2026-01-02",
             instrument_id="SYN", kind="funding", amount=-10.0, currency="USDT", fx_rate_to_base=1.0),
    ], schema=TABLE_SCHEMAS["cashflows"])
    eq = pa.table(
        dict(timestamp_utc=[_utc("2026-01-01", 23, 59), _utc("2026-01-02", 23, 59)],
             session_date=days, equity=[1000.0, 990.0], pnl=[0.0, -10.0]),
        schema=TABLE_SCHEMAS["equity"],
    )
    rec = _make_record(fills=fills, equity=eq, cashflows=cfs)
    res = analyze_drop_top_k(
        rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal,
        verified_fill_sessions=verified_sessions,
    )
    assert {e.event_id: e.cashflow_pnl for e in res.ranked_events} == pytest.approx(expected_cf_by_id)
    # Explicit cashflow_event_map keeps top priority over session+timestamp attribution.
    mapped = analyze_drop_top_k(
        rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal,
        verified_fill_sessions=verified_sessions, cashflow_event_map={"cf_mid": "manual_override"},
    )
    assert {e.event_id: e.cashflow_pnl for e in mapped.ranked_events}["manual_override"] == pytest.approx(-10.0)


@pytest.mark.parametrize("case", ["ungrouped_liq_fill", "ungrouped_liq_cashflow_only", "normal_grouped_closes"])
def test_nere3239_shared_multigroup_liquidation_fail_closed(case: str) -> None:
    """NERE-3239 I6 (Reviewer P0-4): exact per-group drop-Top-k rejects ungrouped liquidation on shared multi-group contract."""
    days = ["2026-01-01"]
    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-02")
    fill_rows = [
        dict(fill_id="f-000001", timestamp_utc=_utc("2026-01-01", 1), instrument_id="BTCUSDT.BINANCE", side="BUY", qty=2.0, price=100.0, multiplier=1.0, fee=0.0, spread_group_id="A"),
        dict(fill_id="f-000002", timestamp_utc=_utc("2026-01-01", 2), instrument_id="BTCUSDT.BINANCE", side="BUY", qty=1.0, price=100.0, multiplier=1.0, fee=0.0, spread_group_id="B"),
    ]
    cf_rows: list[dict[str, Any]] = []
    if case == "ungrouped_liq_fill":
        fill_rows.append(dict(fill_id="liq-close-000003", timestamp_utc=_utc("2026-01-01", 6), instrument_id="BTCUSDT.BINANCE", side="SELL", qty=3.0, price=80.0, multiplier=1.0, fee=0.0, spread_group_id=None))
    elif case == "ungrouped_liq_cashflow_only":
        cf_rows.append(dict(cashflow_id="cf-liq-000001", timestamp_utc=_utc("2026-01-01", 6), session_date="2026-01-01", instrument_id="BTCUSDT.BINANCE", kind="liquidation", amount=-1.5, currency="USDT", fx_rate_to_base=1.0))
    else:
        fill_rows.extend([
            dict(fill_id="f-000003", timestamp_utc=_utc("2026-01-01", 6), instrument_id="BTCUSDT.BINANCE", side="SELL", qty=1.0, price=105.0, multiplier=1.0, fee=0.0, spread_group_id="B"),
            dict(fill_id="f-000004", timestamp_utc=_utc("2026-01-01", 8), instrument_id="BTCUSDT.BINANCE", side="SELL", qty=2.0, price=102.0, multiplier=1.0, fee=0.0, spread_group_id="A"),
        ])
        cf_rows.append(dict(cashflow_id="cf-fund-000001", timestamp_utc=_utc("2026-01-01", 6), session_date="2026-01-01", instrument_id="BTCUSDT.BINANCE", kind="funding", amount=-0.3, currency="USDT", fx_rate_to_base=1.0))
    eq = pa.table(dict(timestamp_utc=[_utc("2026-01-01", 23, 59)], session_date=days, equity=[1008.7], pnl=[8.7]), schema=TABLE_SCHEMAS["equity"])
    rec = _make_record(
        fills=pa.Table.from_pylist(fill_rows, schema=TABLE_SCHEMAS["fills"]),
        equity=eq,
        cashflows=pa.Table.from_pylist(cf_rows, schema=TABLE_SCHEMAS["cashflows"]) if cf_rows else None,
    )
    if case != "normal_grouped_closes":
        with pytest.raises(ValueError, match="shared multi-group position"):
            analyze_drop_top_k(rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
    else:
        res = analyze_drop_top_k(rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
        by_id = {e.event_id: e.event_pnl for e in res.ranked_events}
        assert by_id["B"] == pytest.approx(4.9) and by_id["A"] == pytest.approx(3.8)


@pytest.mark.parametrize(
    "case",
    [
        "solo_zero_liq_fee_external_record",
        "solo_liq_with_same_ns_reopen",
        "multigroup_fill_and_cf_map_bypass_blocked",
        "multigroup_cf_only_map_bypass_blocked",
        "solo_mismatched_liq_qty_fail_closed",
    ],
)
def test_nere3254_cb1_liquidation_attribution_contracts(case: str) -> None:
    """NERE-3254 CB-1 (I6): solo named liquidation closes cleanly without ghost rt:*, same-ns reopen isolates liq fee, and multi-group cannot be bypassed via maps."""
    cal = SessionCalendar("UTC_24X7", "2026-03-10", "2026-03-11")
    t0, t1 = _utc("2026-03-10", 0), _utc("2026-03-10", 4)
    if case == "solo_zero_liq_fee_external_record":
        fills = pa.Table.from_pylist([
            dict(fill_id="f-000001", timestamp_utc=t0, instrument_id="SYNA.BINANCE", side="SELL", qty=20.0, price=100.0, multiplier=1.0, fee=1.0, leg_id="p", spread_group_id="evt_1"),
            dict(fill_id="liq-close-000002", timestamp_utc=t1, instrument_id="SYNA.BINANCE", side="BUY", qty=20.0, price=138.0, multiplier=1.0, fee=1.38, leg_id=None, spread_group_id=None),
        ], schema=TABLE_SCHEMAS["fills"])
        dp = pa.Table.from_pylist([dict(session_date="2026-03-10", instrument_id="SYNA.BINANCE", qty=0.0)], schema=TABLE_SCHEMAS["daily_positions"])
        eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11", 0), session_date="2026-03-10", equity=11237.62, pnl=-762.38)], schema=TABLE_SCHEMAS["equity"])
        costs = pa.Table.from_pylist([dict(session_date="2026-03-10", commission=2.38, slippage=0.0, other=0.0)], schema=TABLE_SCHEMAS["costs"])
        rec = _make_record(fills=fills, daily_positions=dp, equity=eq, costs=costs)
        res = analyze_drop_top_k(rec, k=1, book=12000.0, capital_base=12000.0, session_calendar=cal)
        assert [e.event_id for e in res.ranked_events] == ["evt_1"]
        assert res.ranked_events[0].is_closed is True
        assert res.ranked_events[0].event_pnl == pytest.approx(-762.38)
        return

    if case == "solo_liq_with_same_ns_reopen":
        fills = pa.Table.from_pylist([
            dict(fill_id="f-000001", timestamp_utc=t0, instrument_id="BTCUSDT.BINANCE", side="BUY", qty=2.0, price=100.0, multiplier=1.0, fee=0.0, spread_group_id="A"),
            dict(fill_id="liq-close-000002", timestamp_utc=t1, instrument_id="BTCUSDT.BINANCE", side="SELL", qty=2.0, price=90.0, multiplier=1.0, fee=0.0, spread_group_id=None),
            dict(fill_id="f-000003", timestamp_utc=t1, instrument_id="BTCUSDT.BINANCE", side="BUY", qty=1.0, price=90.0, multiplier=1.0, fee=0.0, spread_group_id="C"),
        ], schema=TABLE_SCHEMAS["fills"])
        cfs = pa.Table.from_pylist([
            dict(cashflow_id="cf-liq-000001", timestamp_utc=t1, session_date="2026-03-10", instrument_id="BTCUSDT.BINANCE", kind="liquidation", amount=-0.90, currency="USDT", fx_rate_to_base=1.0),
        ], schema=TABLE_SCHEMAS["cashflows"])
        eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11", 0), session_date="2026-03-10", equity=979.10, pnl=-20.90)], schema=TABLE_SCHEMAS["equity"])
        rec = _make_record(fills=fills, equity=eq, cashflows=cfs)
        res = analyze_drop_top_k(rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
        by_id = {e.event_id: e for e in res.ranked_events}
        assert sorted(by_id) == ["A", "C"]
        assert by_id["A"].is_closed is True and by_id["A"].cashflow_pnl == pytest.approx(-0.90) and by_id["A"].event_pnl == pytest.approx(-20.90)
        assert by_id["C"].is_closed is False and by_id["C"].cashflow_count == 0 and by_id["C"].event_pnl == pytest.approx(0.0)
        return

    if case == "solo_mismatched_liq_qty_fail_closed":
        fills = pa.Table.from_pylist([
            dict(fill_id="f-000001", timestamp_utc=t0, instrument_id="BTCUSDT.BINANCE", side="BUY", qty=2.0, price=100.0, multiplier=1.0, fee=0.0, spread_group_id="A"),
            dict(fill_id="liq-close-000002", timestamp_utc=t1, instrument_id="BTCUSDT.BINANCE", side="SELL", qty=1.0, price=90.0, multiplier=1.0, fee=0.0, spread_group_id=None),
        ], schema=TABLE_SCHEMAS["fills"])
        eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11", 0), session_date="2026-03-10", equity=990.0, pnl=-10.0)], schema=TABLE_SCHEMAS["equity"])
        rec = _make_record(fills=fills, equity=eq)
        with pytest.raises(ValueError, match="Cannot attribute ungrouped liquidation"):
            analyze_drop_top_k(rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
        return

    fill_rows = [
        dict(fill_id="f-000001", timestamp_utc=t0, instrument_id="BTCUSDT.BINANCE", side="BUY", qty=1.0, price=100.0, multiplier=1.0, fee=0.0, spread_group_id="A"),
        dict(fill_id="f-000002", timestamp_utc=t0, instrument_id="BTCUSDT.BINANCE", side="BUY", qty=1.0, price=100.0, multiplier=1.0, fee=0.0, spread_group_id="B"),
    ]
    if case == "multigroup_fill_and_cf_map_bypass_blocked":
        fill_rows.append(dict(fill_id="liq-close-000003", timestamp_utc=t1, instrument_id="BTCUSDT.BINANCE", side="SELL", qty=2.0, price=70.0, multiplier=1.0, fee=0.0, spread_group_id=None))
    cfs = pa.Table.from_pylist([
        dict(cashflow_id="cf-liq-000001", timestamp_utc=t1, session_date="2026-03-10", instrument_id="BTCUSDT.BINANCE", kind="liquidation", amount=-0.70, currency="USDT", fx_rate_to_base=1.0),
    ], schema=TABLE_SCHEMAS["cashflows"])
    eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11", 0), session_date="2026-03-10", equity=939.30, pnl=-60.70)], schema=TABLE_SCHEMAS["equity"])
    rec = _make_record(fills=pa.Table.from_pylist(fill_rows, schema=TABLE_SCHEMAS["fills"]), equity=eq, cashflows=cfs)
    with pytest.raises(ValueError, match="shared multi-group position"):
        analyze_drop_top_k(
            rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal,
            fill_event_map={"liq-close-000003": "A"} if case == "multigroup_fill_and_cf_map_bypass_blocked" else None,
            cashflow_event_map={"cf-liq-000001": "A"},
        )


@pytest.mark.parametrize("maps", [
    {"fill_event_map": {"liq-close-000002": "C"}},
    {"cashflow_event_map": {"cf-liq-000001": "C"}},
])
def test_nere3254_r1_p0_1_solo_liquidation_owner_takes_precedence(maps: dict[str, dict[str, str]]) -> None:
    """NERE-3254 R1 P0-1 (I6): verified sole liquidation owner takes precedence over caller fill/cashflow maps."""
    d, inst = "2026-03-10", "SYNA.BINANCE"
    fills = pa.Table.from_pylist([
        dict(fill_id=fid, timestamp_utc=_utc(d, h), instrument_id=inst,
             side=side, qty=qty, price=price, multiplier=1., fee=0., spread_group_id=group)
        for fid, h, side, qty, price, group in [
            ("f-000001", 0, "BUY", 2., 100., "A"),
            ("liq-close-000002", 4, "SELL", 2., 90., None),
            ("f-000003", 4, "BUY", 1., 90., "C"),
        ]
    ], schema=TABLE_SCHEMAS["fills"])
    cfs = pa.Table.from_pylist([dict(cashflow_id="cf-liq-000001", timestamp_utc=_utc(d, 4),
        session_date=d, instrument_id=inst, kind="liquidation", amount=-0.9,
        currency="USDT", fx_rate_to_base=1.)], schema=TABLE_SCHEMAS["cashflows"])
    eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11"), session_date=d,
        equity=979.1, pnl=-20.9)], schema=TABLE_SCHEMAS["equity"])
    out = analyze_drop_top_k(_make_record(fills=fills, equity=eq, cashflows=cfs),
        k=1, book=1000., capital_base=1000., session_calendar=SessionCalendar("UTC_24X7", d, "2026-03-11"), **maps)
    events = {e.event_id: e for e in out.ranked_events}
    assert events["A"].is_closed and events["A"].event_pnl == pytest.approx(-20.9)
    assert events["C"].cashflow_count == 0


@pytest.mark.parametrize(
    "case",
    ["solo_paired_with_reopen", "two_grouped_same_ts_no_crosstalk", "sparse_multigroup_insurance_fund", "multigroup_ungrouped_ins_rejected"],
)
def test_nere3597_insurance_fund_attribution_and_multigroup_guard(case: str) -> None:
    """NERE-3597 / NERE-3628 B3 (I6): solo insurance_fund attributes cleanly while multi-group same-key insurance_fund requires explicit mapping."""
    d, inst = "2026-03-10", "BTCUSDT.BINANCE"
    cal = SessionCalendar("UTC_24X7", d, "2026-03-11")
    if case == "solo_paired_with_reopen":
        fills = pa.Table.from_pylist([
            dict(fill_id="f-000001", timestamp_utc=_utc(d, 0), instrument_id=inst, side="BUY", qty=10., price=100., multiplier=1., fee=0., spread_group_id="A"),
            dict(fill_id="liq-close-000002", timestamp_utc=_utc(d, 4), instrument_id=inst, side="SELL", qty=10., price=50., multiplier=1., fee=0., spread_group_id=None, fill_kind="liquidation_close"),
            dict(fill_id="f-000003", timestamp_utc=_utc(d, 4), instrument_id=inst, side="BUY", qty=1., price=50., multiplier=1., fee=0., spread_group_id="C"),
        ], schema=TABLE_SCHEMAS["fills"])
        cfs = pa.Table.from_pylist([
            dict(cashflow_id="cf-liq-000001", timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst, kind="liquidation", amount=-2.5, currency="USDT", fx_rate_to_base=1.),
            dict(cashflow_id="cf-ins-000002", timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst, kind="insurance_fund", amount=402.5, currency="USDT", fx_rate_to_base=1.),
        ], schema=TABLE_SCHEMAS["cashflows"])
        eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11"), session_date=d, equity=900., pnl=-100.)], schema=TABLE_SCHEMAS["equity"])
        out = analyze_drop_top_k(_make_record(fills=fills, equity=eq, cashflows=cfs), k=1, book=1000., capital_base=1000., session_calendar=cal)
        events = {e.event_id: e for e in out.ranked_events}
        assert events["A"].is_closed and events["A"].cashflow_count == 2
        assert events["A"].cashflow_pnl == pytest.approx(400.0) and events["A"].event_pnl == pytest.approx(-100.0)
        assert events["C"].cashflow_count == 0 and events["C"].event_pnl == pytest.approx(0.0)
        return
    if case == "two_grouped_same_ts_no_crosstalk":
        fills = pa.Table.from_pylist([
            dict(fill_id="f-000001", timestamp_utc=_utc(d, 0), instrument_id=inst, side="BUY", qty=10., price=100., multiplier=1., fee=0., spread_group_id="A"),
            dict(fill_id="f-000002", timestamp_utc=_utc(d, 0), instrument_id=inst, side="BUY", qty=5., price=100., multiplier=1., fee=0., spread_group_id="B"),
            dict(fill_id="liq-close-000003", timestamp_utc=_utc(d, 4), instrument_id=inst, side="SELL", qty=10., price=50., multiplier=1., fee=0., spread_group_id="A", fill_kind="liquidation_close"),
            dict(fill_id="liq-close-000004", timestamp_utc=_utc(d, 4), instrument_id=inst, side="SELL", qty=5., price=50., multiplier=1., fee=0., spread_group_id="B", fill_kind="liquidation_close"),
        ], schema=TABLE_SCHEMAS["fills"])
        cfs = pa.Table.from_pylist([
            dict(cashflow_id="cf-liq-000001", timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst, kind="liquidation", amount=-2.5, currency="USDT", fx_rate_to_base=1.),
            dict(cashflow_id="cf-ins-000002", timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst, kind="insurance_fund", amount=402.5, currency="USDT", fx_rate_to_base=1.),
            dict(cashflow_id="cf-liq-000003", timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst, kind="liquidation", amount=-1.25, currency="USDT", fx_rate_to_base=1.),
            dict(cashflow_id="cf-ins-000004", timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst, kind="insurance_fund", amount=201.25, currency="USDT", fx_rate_to_base=1.),
        ], schema=TABLE_SCHEMAS["cashflows"])
        eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11"), session_date=d, equity=850., pnl=-150.)], schema=TABLE_SCHEMAS["equity"])
        rec = _make_record(fills=fills, equity=eq, cashflows=cfs)
        with pytest.raises(ValueError, match="insurance_fund"):
            analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal)
        out = analyze_drop_top_k(
            rec, k=1, book=1000., capital_base=1000., session_calendar=cal,
            cashflow_event_map={"cf-ins-000002": "A", "cf-ins-000004": "B"},
        )
        events = {e.event_id: e for e in out.ranked_events}
        assert events["A"].cashflow_pnl == pytest.approx(400.0) and events["A"].event_pnl == pytest.approx(-100.0)
        assert events["B"].cashflow_pnl == pytest.approx(200.0) and events["B"].event_pnl == pytest.approx(-50.0)
        return
    if case == "sparse_multigroup_insurance_fund":
        fills = pa.Table.from_pylist(
            [
                dict(fill_id=f"f-{g}", timestamp_utc=_utc(d), instrument_id=inst, side="BUY",
                     qty=q, price=p, multiplier=1., fee=0., spread_group_id=g, fill_kind="regular")
                for g, q, p in [("A", 10., 54.), ("B", 5., 100.)]
            ] + [
                dict(fill_id=f"liq-close-{g}", timestamp_utc=_utc(d, 4), instrument_id=inst, side="SELL",
                     qty=q, price=50., multiplier=1., fee=0., spread_group_id=g, fill_kind="liquidation_close")
                for g, q in [("A", 10.), ("B", 5.)]
            ],
            schema=TABLE_SCHEMAS["fills"],
        )
        cfs = pa.Table.from_pylist(
            [
                dict(cashflow_id=str(i), timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst,
                     kind=k, amount=a, currency="USDT", fx_rate_to_base=1.)
                for i, (k, a) in enumerate([("liquidation", -2.5), ("liquidation", -1.25), ("insurance_fund", 201.25)])
            ],
            schema=TABLE_SCHEMAS["cashflows"],
        )
        eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11"), session_date=d, equity=907.5, pnl=-92.5)], schema=TABLE_SCHEMAS["equity"])
        rec = _make_record(fills=fills, equity=eq, cashflows=cfs)
        mapped = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal, cashflow_event_map={"2": "B"})
        assert {e.event_id: e.event_pnl for e in mapped.ranked_events} == pytest.approx({"A": -42.5, "B": -50.0})
        with pytest.raises(ValueError, match="insurance_fund"):
            analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal)
        return
    fills = pa.Table.from_pylist([
        dict(fill_id="f-000001", timestamp_utc=_utc(d, 0), instrument_id=inst, side="BUY", qty=1., price=100., multiplier=1., fee=0., spread_group_id="A"),
        dict(fill_id="f-000002", timestamp_utc=_utc(d, 0), instrument_id=inst, side="BUY", qty=1., price=100., multiplier=1., fee=0., spread_group_id="B"),
    ], schema=TABLE_SCHEMAS["fills"])
    cfs = pa.Table.from_pylist([
        dict(cashflow_id="cf-ins-000001", timestamp_utc=_utc(d, 4), session_date=d, instrument_id=inst, kind="insurance_fund", amount=10.0, currency="USDT", fx_rate_to_base=1.),
    ], schema=TABLE_SCHEMAS["cashflows"])
    eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11"), session_date=d, equity=1010., pnl=10.)], schema=TABLE_SCHEMAS["equity"])
    with pytest.raises(ValueError, match="shared multi-group position"):
        analyze_drop_top_k(_make_record(fills=fills, equity=eq, cashflows=cfs), k=1, book=1000., capital_base=1000., session_calendar=cal, cashflow_event_map={"cf-ins-000001": "A"})


@pytest.mark.parametrize("n", [3, 5])
def test_nere3254_r1_p0_2_fractional_liquidation_flattens_group(n: int) -> None:
    """NERE-3254 R1 P0-2 (I6): full-matched fractional liquidation flattens group state, timeline, and deltas without float residue."""
    d = "2026-03-10"
    rows = [
        ("f-000001", 0, "BUY", 10000.1, 100., "A"),
        ("f-000002", 1, "BUY", 10000.2, 100., "A"),
        ("liq-close-000003", 4, "SELL", 20000.3, 90., None),
        ("f-000004", 5, "BUY", 1., 90., "C"),
        ("liq-close-000005", 8, "SELL", 1., 80., None),
    ]
    fills = pa.Table.from_pylist([
        dict(fill_id=fid, timestamp_utc=_utc(d, h), instrument_id="SYNA.BINANCE",
             side=side, qty=qty, price=price, multiplier=1., fee=0., spread_group_id=group)
        for fid, h, side, qty, price, group in rows[:n]
    ], schema=TABLE_SCHEMAS["fills"])
    cfs = (
        pa.Table.from_pylist([dict(cashflow_id="cf-fund-000001", timestamp_utc=_utc(d, 6),
            session_date=d, instrument_id="SYNA.BINANCE", kind="funding", amount=-1.0,
            currency="USDT", fx_rate_to_base=1.)], schema=TABLE_SCHEMAS["cashflows"])
        if n == 5 else None
    )
    pnl = -200003. if n == 3 else -200014.
    eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11"), session_date=d,
        equity=1e6 + pnl, pnl=pnl)], schema=TABLE_SCHEMAS["equity"])
    out = analyze_drop_top_k(_make_record(fills=fills, equity=eq, cashflows=cfs), k=1, book=1e6,
        capital_base=1e6, session_calendar=SessionCalendar("UTC_24X7", d, "2026-03-11"))
    assert {e.event_id for e in out.ranked_events} == ({"A"} if n == 3 else {"A", "C"})
    assert all(e.is_closed for e in out.ranked_events)
    if n == 5:
        by_id = {e.event_id: e for e in out.ranked_events}
        assert by_id["A"].cashflow_count == 0 and by_id["C"].cashflow_pnl == pytest.approx(-1.0)


@pytest.mark.parametrize("paired", [True, False])
def test_nere3254_r2_p1_1_liquidation_fee_map_without_verified_owner(paired: bool) -> None:
    """NERE-3254 R2 P1-1 (I6): explicit cashflow_event_map retains priority when no pre-liquidation named owner is verified."""
    d, inst = "2026-03-10", "SYNA.BINANCE"
    rows = [("f-000001", 0, "BUY", 2., 100., None),
            ("liq-close-000002", 4, "SELL", 2., 90., None)] if paired else [
            ("f-000003", 4, "BUY", 1., 90., "C")]
    fills = pa.Table.from_pylist([
        dict(fill_id=fid, timestamp_utc=_utc(d, h), instrument_id=inst, side=side,
             qty=q, price=px, multiplier=1., fee=0., spread_group_id=g)
        for fid, h, side, q, px, g in rows
    ], schema=TABLE_SCHEMAS["fills"])
    cfs = pa.Table.from_pylist([dict(cashflow_id="cf-liq-000001", timestamp_utc=_utc(d, 4),
        session_date=d, instrument_id=inst, kind="liquidation", amount=-0.9,
        currency="USDT", fx_rate_to_base=1.)], schema=TABLE_SCHEMAS["cashflows"])
    pnl = -20.9 if paired else -0.9
    eq = pa.Table.from_pylist([dict(timestamp_utc=_utc("2026-03-11"), session_date=d,
        equity=1000. + pnl, pnl=pnl)], schema=TABLE_SCHEMAS["equity"])
    out = analyze_drop_top_k(_make_record(fills=fills, equity=eq, cashflows=cfs),
        k=1, book=1000., capital_base=1000., session_calendar=SessionCalendar("UTC_24X7", d, "2026-03-11"),
        cashflow_event_map={"cf-liq-000001": "A"})
    assert {e.event_id: e.cashflow_pnl for e in out.ranked_events if e.cashflow_count} == {"A": -0.9}


def test_buy_and_hold_uses_opening_equity() -> None:
    """NERE-3266 (I1/I2): buy_and_hold uses opening-equity returns for ExecutionRecord while daily keeps fixed capital."""
    rec, cal, days = _review_ledger([], [200., 200., -100.])
    bench = pd.Series([.01, -.02, .03], index=days)
    out = compute_delta_sharpe(
        rec, bench, session_calendar=cal, end_date=days[-1],
        rebalance="buy_and_hold",
    )
    expected = np.array([.2, 1 / 6, -1 / 14])
    np.testing.assert_allclose(out.aligned_returns["candidate"], expected)
    np.testing.assert_allclose(out.aligned_returns["blended"], expected)
    assert np.prod(1 + out.aligned_returns["blended"]) == pytest.approx(1.3)

    def sharpe(returns: np.ndarray | pd.Series) -> float:
        return float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(365))

    assert out.delta_sharpe == pytest.approx(sharpe(expected) - sharpe(bench))
    assert out.status == "ok"

    # daily mode keeps fixed-capital simple returns pnl / cap unchanged.
    daily_out = compute_delta_sharpe(rec, bench, session_calendar=cal, end_date=days[-1], rebalance="daily")
    np.testing.assert_allclose(daily_out.aligned_returns["candidate"], np.array([0.2, 0.2, -0.1]))

    # Counterexample 2: capital=100, 5-day PnL [20, 20, -10, 5, 10] -> exact terminal 1.45 (not old 1.49688).
    days5 = [f"2026-01-0{i}" for i in range(1, 6)]
    pnls5 = [20., 20., -10., 5., 10.]
    eq5 = pa.table(
        dict(session_date=days5, timestamp_utc=[_utc(d, 23) for d in days5],
             equity=100. + np.cumsum(pnls5), pnl=pnls5),
        schema=TABLE_SCHEMAS["equity"],
    )
    out5 = compute_delta_sharpe(
        _make_record(equity=eq5), pd.Series([.01, -.01, .02, -.005, .015], index=days5),
        session_calendar=SessionCalendar("UTC_24X7", days5[0], days5[-1]),
        rebalance="buy_and_hold",
    )
    exp5 = np.array([20 / 100, 20 / 120, -10 / 140, 5 / 130, 10 / 135])
    np.testing.assert_allclose(out5.aligned_returns["blended"], exp5)
    assert np.prod(1 + out5.aligned_returns["blended"]) == pytest.approx(1.45)
    assert np.prod(1 + out5.aligned_returns["blended"]) != pytest.approx(1.49688, abs=1e-4)


def test_buy_and_hold_multi_row_window_i1_i2_override_and_parity() -> None:
    """NERE-3266 (I1/I2): multi-row session aggregation, window/prefix invariance, no gap bridging, capital_base override, final-day zeroing, zero weights & parity."""
    days = [f"2026-01-0{i}" for i in range(1, 6)]
    cal = SessionCalendar("UTC_24X7", days[0], days[-1])
    bench5 = pd.Series([.01, -.02, .03, .01, -.01], index=days)

    # 1. Multiple PnL rows within the same session aggregate cleanly with opening equity from first row.
    multi_eq = pa.table(
        dict(
            timestamp_utc=[_utc(days[0], 12), _utc(days[0], 23), _utc(days[1], 12), _utc(days[1], 23), _utc(days[2], 23)],
            session_date=[days[0], days[0], days[1], days[1], days[2]],
            equity=[1050., 1200., 1300., 1400., 1300.],
            pnl=[50., 150., 100., 100., -100.],
        ),
        schema=TABLE_SCHEMAS["equity"],
    )
    out_multi = compute_delta_sharpe(_make_record(equity=multi_eq), bench5.iloc[:3], session_calendar=cal, end_date=days[2], rebalance="buy_and_hold")
    np.testing.assert_allclose(out_multi.aligned_returns["blended"], np.array([.2, 1 / 6, -1 / 14]))
    assert np.prod(1 + out_multi.aligned_returns["blended"]) == pytest.approx(1.3)

    # 2. Window start truncation + I1 future perturbation (including NaN/extreme future beyond end_date).
    pnls5 = [200., 200., -100., 50., 100.]
    eq5 = pa.table(
        dict(session_date=days, timestamp_utc=[_utc(d, 23) for d in days], equity=1000. + np.cumsum(pnls5), pnl=pnls5),
        schema=TABLE_SCHEMAS["equity"],
    )
    mut_eq5 = pa.table(
        dict(
            session_date=days, timestamp_utc=[_utc(d, 23) for d in days],
            equity=[1200., 1400., 1300., float("nan"), -9e9], pnl=[200., 200., -100., 9e9, -9e9],
        ),
        schema=TABLE_SCHEMAS["equity"],
    )
    sub_eq = eq5.slice(1, 2)
    r_win = compute_delta_sharpe(_make_record(equity=eq5), bench5, session_calendar=cal, start_date=days[1], end_date=days[2], rebalance="buy_and_hold")
    r_sub = compute_delta_sharpe(_make_record(equity=sub_eq), bench5, session_calendar=cal, start_date=days[1], end_date=days[2], rebalance="buy_and_hold")
    r_mut = compute_delta_sharpe(_make_record(equity=mut_eq5), bench5, session_calendar=cal, start_date=days[1], end_date=days[2], rebalance="buy_and_hold")
    np.testing.assert_allclose(r_win.aligned_returns["blended"], np.array([1 / 6, -1 / 14]))
    pd.testing.assert_frame_equal(r_win.aligned_returns, r_sub.aligned_returns)
    pd.testing.assert_frame_equal(r_win.aligned_returns, r_mut.aligned_returns)
    assert r_win.delta_sharpe == pytest.approx(r_mut.delta_sharpe)

    # 3. Missing session (I2): never bridges D0 equity across missing D1 into D2; holiday/weekend bridges across non-session days.
    gap_eq = pa.table(
        dict(session_date=[days[0], days[2]], timestamp_utc=[_utc(days[0], 23), _utc(days[2], 23)],
             equity=[1200., 1870.], pnl=[200., 170.]),
        schema=TABLE_SCHEMAS["equity"],
    )
    r_gap = compute_delta_sharpe(
        _make_record(equity=gap_eq), bench5.iloc[:3], session_calendar=cal, end_date=days[2],
        rebalance="buy_and_hold", missing_policy="pairwise",
    )
    assert r_gap.candidate_missing_dates == (days[1],)
    assert r_gap.aligned_returns.loc[days[0], "candidate"] == pytest.approx(0.2)
    assert np.isnan(r_gap.aligned_returns.loc[days[1], "candidate"])
    assert r_gap.aligned_returns.loc[days[2], "candidate"] == pytest.approx(0.1)  # 170 / (1870 - 170), NOT 170 / 1200
    assert r_gap.aligned_returns["blended"].iloc[1:].isna().all()
    assert r_gap.delta_sharpe is None and r_gap.status == "missing_observations"

    cal_5d = SessionCalendar(
        "SYNTH_5D", "2026-01-01", "2026-01-07",
        custom_sessions={"timezone": "UTC", "weekdays": [0, 1, 2, 3, 4], "segments": [{"open": "09:00", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0}]},
    )
    wk_days = ["2026-01-02", "2026-01-05", "2026-01-06"]  # Fri -> Mon -> Tue (Sat/Sun closed)
    wk_eq = pa.table(
        dict(session_date=wk_days, timestamp_utc=[_utc(d, 15) for d in wk_days], equity=[1200., 1400., 1300.], pnl=[200., 200., -100.]),
        schema=TABLE_SCHEMAS["equity"],
    )
    r_wk = compute_delta_sharpe(
        _make_record(equity=wk_eq, calendar_id="SYNTH_5D", periods_per_year=252.0),
        pd.Series([.01, -.02, .03], index=wk_days),
        session_calendar=cal_5d, start_date=wk_days[0], end_date=wk_days[-1], rebalance="buy_and_hold",
    )
    np.testing.assert_allclose(r_wk.aligned_returns["blended"], np.array([.2, 1 / 6, -1 / 14]))
    assert r_wk.candidate_missing_dates == () and r_wk.status == "ok"

    # 4. capital_base override rebases ExecutionRecord equity path while pd.Series stays direct period returns.
    rec3, cal3, days3 = _review_ledger([], [200., 200., -100.])
    r_cap = compute_delta_sharpe(
        rec3, bench5.iloc[:3], session_calendar=cal3, end_date=days3[-1],
        candidate_capital_base=2000.0, benchmark_capital_base=5000.0, rebalance="buy_and_hold",
    )
    np.testing.assert_allclose(r_cap.aligned_returns["candidate"], np.array([200 / 2000, 200 / 2200, -100 / 2400]))
    assert np.prod(1 + r_cap.aligned_returns["blended"]) == pytest.approx(2300.0 / 2000.0)
    np.testing.assert_allclose(r_cap.aligned_returns["benchmark"], bench5.iloc[:3].to_numpy())

    # 5. Final-day zeroing allowed (r_last = -1.0, wealth = 0.0).
    zero_end_eq = pa.table(
        dict(session_date=days3, timestamp_utc=[_utc(d, 23) for d in days3], equity=[1200., 1400., 0.0], pnl=[200., 200., -1400.]),
        schema=TABLE_SCHEMAS["equity"],
    )
    r_zero_end = compute_delta_sharpe(_make_record(equity=zero_end_eq), bench5.iloc[:3], session_calendar=cal3, end_date=days3[-1], rebalance="buy_and_hold")
    np.testing.assert_allclose(r_zero_end.aligned_returns["blended"], np.array([.2, 1 / 6, -1.0]))
    assert np.prod(1 + r_zero_end.aligned_returns["blended"]) == pytest.approx(0.0, abs=1e-12)
    assert r_zero_end.status == "ok" and r_zero_end.delta_sharpe is not None

    # 6. Zero-weight policy & benchmark vs blended same-basis parity.
    for wb, wc in ((0.5, 0.5), (0.0, 1.0), (1.0, 0.0)):
        r_same = compute_delta_sharpe(rec3, rec3, session_calendar=cal3, end_date=days3[-1], w_base=wb, w_cand=wc, rebalance="buy_and_hold")
        np.testing.assert_allclose(r_same.aligned_returns["benchmark"], np.array([.2, 1 / 6, -1 / 14]))
        np.testing.assert_allclose(r_same.aligned_returns["blended"], r_same.aligned_returns["benchmark"])
        assert r_same.delta_sharpe == pytest.approx(0.0, abs=1e-12)

    # Zero candidate weight ignores candidate missing day under pairwise; 50% cash + 50% cand preserves weight drift.
    r_wc0 = compute_delta_sharpe(
        _make_record(equity=gap_eq), rec3, session_calendar=cal3, end_date=days3[-1],
        w_base=1.0, w_cand=0.0, rebalance="buy_and_hold", missing_policy="pairwise",
    )
    assert r_wc0.delta_sharpe == pytest.approx(0.0, abs=1e-12) and r_wc0.status == "ok_pairwise_excluded_missing"

    bench_miss = pd.Series([.01, np.nan, .03], index=days3)
    r_drift = compute_delta_sharpe(
        rec3, bench_miss, session_calendar=cal3, end_date=days3[-1],
        w_base=0.0, w_cand=0.5, rebalance="buy_and_hold", missing_policy="pairwise",
    )
    # Full path weights: D0 (0.5+0.6=1.1 -> r=0.1), D1 (0.5+0.7=1.2 -> r=0.1/1.1), D2 (0.5+0.65=1.15 -> r=-0.05/1.2).
    exp_bl_ov = np.array([0.1, -0.05 / 1.2])
    exp_sr_bl = float(np.mean(exp_bl_ov) / np.std(exp_bl_ov, ddof=1) * np.sqrt(365.0))
    assert r_drift.blended_sharpe == pytest.approx(exp_sr_bl, abs=1e-12)


@pytest.mark.parametrize(
    ("equities", "pnls", "cap_override"),
    [
        ([1200., float("nan"), 1300.], [200., 200., -100.], None),
        ([1200., float("inf"), 1300.], [200., 200., -100.], None),
        ([1200., 1400., 1300.], [200., float("nan"), -100.], None),
        ([200., 400., 300.], [200., 200., -100.], None),        # opening equity = 0.0
        ([150., 350., 250.], [200., 200., -100.], None),        # opening equity = -50.0
        ([1200., 0.0, 100.], [200., -1200., 100.], None),       # mid-session zero equity
        ([1200., 1400., -10.], [200., 200., -1410.], None),     # final-session negative equity
        ([400., 500., 600.], [-600., 100., 100.], 500.0),       # capital_base override drives equity negative
    ],
    ids=[
        "nan_equity", "inf_equity", "nan_pnl", "zero_open_equity",
        "neg_open_equity", "mid_zero_equity", "final_neg_equity", "cap_override_neg_equity",
    ],
)
def test_buy_and_hold_non_finite_or_non_positive_equity_fail_closed(
    equities: list[float], pnls: list[float], cap_override: float | None,
) -> None:
    """NERE-3266: buy_and_hold fails closed on any non-finite, negative, or non-final zero equity."""
    days = ["2026-01-01", "2026-01-02", "2026-01-03"]
    cal = SessionCalendar("UTC_24X7", days[0], days[-1])
    eq = pa.table(
        dict(session_date=days, timestamp_utc=[_utc(d, 23) for d in days], equity=equities, pnl=pnls),
        schema=TABLE_SCHEMAS["equity"],
    )
    bench = pd.Series([.01, -.02, .03], index=days)
    with pytest.raises(ValueError):
        compute_delta_sharpe(
            _make_record(equity=eq), bench, session_calendar=cal,
            candidate_capital_base=cap_override, rebalance="buy_and_hold",
        )
    # pd.Series in buy_and_hold enforces matching equity-positivity rules (final -1.0 allowed, mid -1.0 / <-1.0 fail-closed).
    for bad_s in ([0.1, -1.0, 0.05], [0.1, 0.05, -1.2]):
        with pytest.raises(ValueError):
            compute_delta_sharpe(pd.Series(bad_s, index=days), bench, session_calendar=cal, rebalance="buy_and_hold")
    ok_zero_end = compute_delta_sharpe(pd.Series([0.2, 1 / 6, -1.0], index=days), bench, session_calendar=cal, rebalance="buy_and_hold")
    assert ok_zero_end.status == "ok" and np.prod(1 + ok_zero_end.aligned_returns["blended"]) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("scenario", ["clean_intraday", "multi_day_closed", "unclosed_only", "multi_day_and_unclosed"])
def test_drop_top_k_attribution_warnings_contract(scenario: str) -> None:
    """NERE-3266: mode='attribution' flags multi-day MTM and unclosed events in warnings with zero false positives on clean intraday events."""
    if scenario == "clean_intraday":
        rec, cal, _ = _c1_five_dual_leg_record()
        res = analyze_drop_top_k(rec, k=1, book=10_000.0, capital_base=10_000.0, mode="attribution", session_calendar=cal)
        assert res.warnings == () and res.to_dict()["warnings"] == []
        return

    days = ["2026-01-01", "2026-01-02", "2026-01-03"]
    cal = SessionCalendar("UTC_24X7", days[0], days[-1])
    if scenario == "multi_day_closed":
        fills = pa.Table.from_pylist([
            dict(fill_id="f0", timestamp_utc=_utc(days[0], 10), instrument_id="SYN", side="BUY", qty=1., price=100., multiplier=1., fee=0., spread_group_id="ev_md"),
            dict(fill_id="f1", timestamp_utc=_utc(days[2], 10), instrument_id="SYN", side="SELL", qty=1., price=120., multiplier=1., fee=0., spread_group_id="ev_md"),
        ], schema=TABLE_SCHEMAS["fills"])
        eq = pa.table(dict(session_date=days, timestamp_utc=[_utc(d, 23) for d in days], equity=[1010., 1015., 1020.], pnl=[10., 5., 5.]), schema=TABLE_SCHEMAS["equity"])
        rec = _make_record(fills=fills, equity=eq)
        res = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., mode="attribution", session_calendar=cal)
        assert len(res.warnings) == 1
        assert "multi_day_mtm" in res.warnings[0] and "ev_md" in res.warnings[0] and "counterfactual_rerun" in res.warnings[0]
        assert res.to_dict()["warnings"] == list(res.warnings)
        # mode='counterfactual_rerun' does not emit attribution approximation warnings.
        cf_eq = pa.table(dict(session_date=days, timestamp_utc=[_utc(d, 23) for d in days], equity=[1000., 1000., 1000.], pnl=[0., 0., 0.]), schema=TABLE_SCHEMAS["equity"])
        res_cf = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., mode="counterfactual_rerun", counterfactual_record=_make_record(equity=cf_eq), session_calendar=cal)
        assert res_cf.warnings == ()
    elif scenario == "unclosed_only":
        fills = pa.Table.from_pylist([
            dict(fill_id="f0", timestamp_utc=_utc(days[2], 10), instrument_id="SYN", side="BUY", qty=1., price=100., multiplier=1., fee=0., spread_group_id="ev_open"),
        ], schema=TABLE_SCHEMAS["fills"])
        eq = pa.table(dict(session_date=days, timestamp_utc=[_utc(d, 23) for d in days], equity=[1000., 1000., 1010.], pnl=[0., 0., 10.]), schema=TABLE_SCHEMAS["equity"])
        res = analyze_drop_top_k(_make_record(fills=fills, equity=eq), k=1, book=1000., capital_base=1000., mode="attribution", session_calendar=cal)
        assert len(res.warnings) == 1
        assert "unclosed_events" in res.warnings[0] and "ev_open" in res.warnings[0]
    else:
        fills = pa.Table.from_pylist([
            dict(fill_id="f0", timestamp_utc=_utc(days[0], 10), instrument_id="SYN", side="BUY", qty=1., price=100., multiplier=1., fee=0., spread_group_id="ev_md"),
            dict(fill_id="f1", timestamp_utc=_utc(days[1], 10), instrument_id="SYN", side="SELL", qty=1., price=110., multiplier=1., fee=0., spread_group_id="ev_md"),
            dict(fill_id="f2", timestamp_utc=_utc(days[2], 10), instrument_id="SYN", side="BUY", qty=1., price=110., multiplier=1., fee=0., spread_group_id="ev_open"),
        ], schema=TABLE_SCHEMAS["fills"])
        eq = pa.table(dict(session_date=days, timestamp_utc=[_utc(d, 23) for d in days], equity=[1005., 1010., 1025.], pnl=[5., 5., 15.]), schema=TABLE_SCHEMAS["equity"])
        res = analyze_drop_top_k(_make_record(fills=fills, equity=eq), k=1, book=1000., capital_base=1000., mode="attribution", session_calendar=cal)
        assert len(res.warnings) == 2
        assert any("multi_day_mtm" in w and "ev_md" in w for w in res.warnings)
        assert any("unclosed_events" in w and "ev_open" in w for w in res.warnings)


@pytest.mark.parametrize("intraday_equity", [-100., 0.])
def test_buy_and_hold_rejects_intraday_nonpositive_equity(intraday_equity: float) -> None:
    """NERE-3266 R1 P0 #1: buy_and_hold rejects intraday zero/negative equity rows; final-day zero exception applies only to final row of final session."""
    _, cal, days = _review_ledger([], [200., 200., -100.])
    equity = pa.table(dict(
        session_date=[days[0], *days],
        timestamp_utc=[_utc(days[0], 12), *[_utc(d, 23) for d in days]],
        equity=[intraday_equity, 1200., 1400., 1300.],
        pnl=[intraday_equity - 1000., 1200. - intraday_equity, 200., -100.],
    ), schema=TABLE_SCHEMAS["equity"])
    bench = pd.Series([.01, -.02, .03], index=days)
    with pytest.raises(ValueError):
        compute_delta_sharpe(_make_record(equity=equity), bench,
                             session_calendar=cal, end_date=days[-1],
                             rebalance="buy_and_hold")
    # Also verify non-final intraday zero on the final session fails closed even if closing row recovers.
    eq_final_dip = pa.table(dict(
        session_date=[*days[:2], days[2], days[2]],
        timestamp_utc=[_utc(days[0], 23), _utc(days[1], 23), _utc(days[2], 12), _utc(days[2], 23)],
        equity=[1200., 1400., 0., 1300.],
        pnl=[200., 200., -1400., 1300.],
    ), schema=TABLE_SCHEMAS["equity"])
    with pytest.raises(ValueError):
        compute_delta_sharpe(_make_record(equity=eq_final_dip), bench,
                             session_calendar=cal, end_date=days[-1],
                             rebalance="buy_and_hold")


@pytest.mark.parametrize("extra_session", [False, True])
def test_delta_sharpe_daily_preserves_input_contract(extra_session: bool) -> None:
    """NERE-3266 R1 P1 #2: daily mode preserves baseline Series capital_base ignore and strict calendar-axis rejection."""
    _, cal, days = _review_ledger([], [200., 200., -100.])
    series = pd.Series([.01, -.02, .03], index=days)
    kwargs: dict[str, Any] = dict(session_calendar=cal, end_date=days[-1], rebalance="daily")
    if extra_session:
        extra = pd.concat([series, pd.Series([.02], index=["2026-01-04"])])
        with pytest.raises(ValueError, match="non-session date"):
            compute_delta_sharpe(series, extra, **kwargs)
    else:
        result = compute_delta_sharpe(series, series, candidate_capital_base=0., **kwargs)
        np.testing.assert_allclose(result.aligned_returns["candidate"], series.to_numpy())


def test_buy_and_hold_ignores_duplicate_future_sessions() -> None:
    """NERE-3266 R1 P1 #3 (I1): buy_and_hold truncates out-of-window Series dates before duplicate checks."""
    rec, cal, days = _review_ledger([], [200., 200., -100.])
    bench = pd.Series([.01, -.02, .03], index=days)
    future = pd.Series([.1, .2], index=["2026-01-04"] * 2)
    kwargs: dict[str, Any] = dict(session_calendar=cal, end_date=days[-1], rebalance="buy_and_hold")
    expected = compute_delta_sharpe(rec, bench, **kwargs)
    actual = compute_delta_sharpe(rec, pd.concat([bench, future]), **kwargs)
    pd.testing.assert_frame_equal(actual.aligned_returns, expected.aligned_returns)
    assert actual.delta_sharpe == expected.delta_sharpe


@pytest.mark.parametrize("carry_in", [True, False])
def test_attribution_warnings_follow_held_positions(carry_in: bool) -> None:
    """NERE-3266 R1 P1 #4: attribution warnings track actual cross-session held exposure and carry-in unclosed positions."""
    rec, cal, days = _review_ledger([("BUY", 1., 100.)], [0., 10., 20.], "evt")
    if not carry_in:
        rows = [dict(fill_id=str(i), timestamp_utc=_utc(days[i // 2], 12 + i % 2),
                     instrument_id="SYN", side=side, qty=1., price=price,
                     multiplier=1., fee=0., spread_group_id="evt")
                for i, (side, price) in enumerate(
                    [("BUY", 100.), ("SELL", 110.), ("BUY", 100.), ("SELL", 120.)])]
        ledger, _, _ = _review_ledger([], [10., 20., 0.])
        rec = _make_record(equity=ledger.equity,
                           fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
    out = analyze_drop_top_k(rec, k=1, book=1000., capital_base=1000., session_calendar=cal,
                             window_start=days[1] if carry_in else None, window_end=days[-1])
    if carry_in:
        assert any("unclosed_events" in w and "evt" in w for w in out.warnings)
    else:
        assert out.warnings == ()


@pytest.mark.parametrize(
    ("error_payload", "reason", "exit_code", "expected_msg", "expected_exit"),
    [
        (None, "runner crashed", 1, "runner crashed", 1),
        ({}, "empty error map", 2, "empty error map", 2),
        (None, "", 0, "backtest failed", 1),
        ({"message": "explicit err"}, "fallback reason", 3, "explicit err", 3),
    ],
    ids=["error_none_uses_reason", "empty_error_dict_uses_reason", "empty_error_and_reason_uses_default", "explicit_error_message"],
)
def test_nere3265_capital_batch_failed_tier_error_fallback(
    tmp_path: Path,
    error_payload: dict[str, Any] | None,
    reason: str,
    exit_code: int,
    expected_msg: str,
    expected_exit: int,
) -> None:
    """NERE-3265 TD-P0-1: failed tier with res.error=None or empty error never raises AttributeError on .summary/.get."""
    def _failing_runner(ns: argparse.Namespace) -> harness_runner.HarnessResult:
        return harness_runner.HarnessResult(
            action="backtest", ok=False, exit_code=exit_code, status="failed", reason=reason,
            mode="local", output_dir=tmp_path / ns.run_id, command=["backtest"],
            metrics={}, artifacts=[], warnings=[], run_id=ns.run_id,
            error=error_payload, backend="vectorbt_native",
        )

    batch = run_capital_batch(bundle="b", output_root=tmp_path / "out", capitals=[1000.0], backtest_runner=_failing_runner)
    assert batch.all_ok is False
    tier = batch.tiers[0]
    assert tier.ok is False
    assert tier.exit_code == expected_exit
    assert tier.error == expected_msg


def test_nere3476_execution_record_weekly_and_sparse_calendar_annualization() -> None:
    """NERE-3476 Spec-First #5 (I2): execution_record metrics, drop-Top-k, and delta-Sharpe align on 52.0 / 365/7."""
    utc = SessionCalendar("UTC_24X7", "2024-12-23", "2026-02-01")
    grid = utc.bar_grid("1w", "2025-01-05", "2026-01-18")
    ts = pd.DatetimeIndex(grid["timestamp_utc"][:52])
    sids = [str(s) for s in grid["session_id"][:52]]
    pnls = [1.0 if i % 2 == 0 else 2.0 for i in range(52)]
    eq = pa.table({
        "timestamp_utc": pa.array(ts, type=pa.timestamp("ns", tz="UTC")),
        "session_date": pa.array(sids, type=pa.string()),
        "equity": pa.array(100.0 + np.cumsum(pnls), type=pa.float64()),
        "pnl": pa.array(pnls, type=pa.float64()),
    }, schema=TABLE_SCHEMAS["equity"])
    rec = _make_record(equity=eq, calendar_id="UTC_24X7")

    pm_1w = compute_record_metrics(rec, book=100.0, capital_base=100.0, session_calendar=utc, bar_frequency="1w")
    expected_sharpe = 0.015 / float(np.std([p / 100.0 for p in pnls], ddof=1)) * float(np.sqrt(52.0))
    assert pm_1w.annual_trading_days == 52.0
    assert pm_1w.returns == pytest.approx(0.78, abs=1e-12)
    assert pm_1w.sharpe == pytest.approx(expected_sharpe, abs=1e-10)

    # Intraday bar_frequency still annualizes session-aggregated PnL by sessions/year (365.0)
    pm_1h = compute_record_metrics(rec, book=100.0, capital_base=100.0, session_calendar=utc, bar_frequency="1h")
    assert pm_1h.annual_trading_days == 365.0

    # drop-Top-k and compute_delta_sharpe propagate bar_frequency='1w' -> 52.0
    drop_res = analyze_drop_top_k(rec, k=0, book=100.0, capital_base=100.0, session_calendar=utc, bar_frequency="1w")
    assert drop_res.baseline_metrics.annual_trading_days == 52.0
    assert drop_res.adjusted_metrics.annual_trading_days == 52.0

    bench_pnls = [0.5 if i % 2 == 0 else 1.5 for i in range(52)]
    bench_eq = pa.table({
        "timestamp_utc": pa.array(ts, type=pa.timestamp("ns", tz="UTC")),
        "session_date": pa.array(sids, type=pa.string()),
        "equity": pa.array(100.0 + np.cumsum(bench_pnls), type=pa.float64()),
        "pnl": pa.array(bench_pnls, type=pa.float64()),
    }, schema=TABLE_SCHEMAS["equity"])
    bench_rec = _make_record(equity=bench_eq, calendar_id="UTC_24X7")
    dsr_1w = compute_delta_sharpe(
        rec, bench_rec, session_calendar=utc, start_date=sids[0], end_date=sids[-1],
        candidate_capital_base=100.0, benchmark_capital_base=100.0, bar_frequency="1w",
    )
    assert dsr_1w.status == "ok"
    assert dsr_1w.annual_trading_days == 52.0
    assert dsr_1w.candidate_sharpe == pytest.approx(expected_sharpe, abs=1e-10)

    # Sparse custom W-MON calendar -> 365.0 / 7.0
    w_mon = SessionCalendar("W_MON", "2025-01-01", "2025-12-31", custom_sessions={
        "timezone": "UTC", "weekdays": [0],
        "segments": [{"open": "09:00", "close": "16:00", "open_day_offset": 0, "close_day_offset": 0}],
    })
    w_grid = w_mon.bar_grid("1d", "2025-01-06", "2025-02-03")
    w_pnls = [1.0, 2.0, 1.0, 2.0, 1.0][: len(w_grid)]
    w_eq = pa.table({
        "timestamp_utc": pa.array(pd.DatetimeIndex(w_grid["timestamp_utc"]), type=pa.timestamp("ns", tz="UTC")),
        "session_date": pa.array([str(s) for s in w_grid["session_id"]], type=pa.string()),
        "equity": pa.array(100.0 + np.cumsum(w_pnls), type=pa.float64()),
        "pnl": pa.array(w_pnls, type=pa.float64()),
    }, schema=TABLE_SCHEMAS["equity"])
    w_rec = _make_record(equity=w_eq, calendar_id="W_MON")
    w_pm = compute_record_metrics(w_rec, book=100.0, capital_base=100.0, session_calendar=w_mon)
    assert w_pm.annual_trading_days == pytest.approx(365.0 / 7.0)
    w_dsr = compute_delta_sharpe(
        w_rec, w_rec, session_calendar=w_mon,
        start_date=str(w_grid["session_id"].iloc[0]), end_date=str(w_grid["session_id"].iloc[-1]),
        candidate_capital_base=100.0, benchmark_capital_base=100.0,
    )
    assert w_dsr.annual_trading_days == pytest.approx(365.0 / 7.0)

    # NERE-3476 R1 P1-6: weekly delta-Sharpe derives week-end axis on date-only TradingCalendar
    from utils.session_calendar import TradingCalendar

    b_dates = pd.date_range("2025-01-06", "2025-01-17", freq="B")
    date_only_cal = TradingCalendar(b_dates, "2025-01-06", "2025-01-17", "SYNTH")
    cand_s = pd.Series([0.01, 0.02], index=b_dates[[4, 9]])
    bench_s = pd.Series([0.005, 0.015], index=b_dates[[4, 9]])
    dsr_date_only = compute_delta_sharpe(cand_s, bench_s, session_calendar=date_only_cal, bar_frequency="1w")
    assert (dsr_date_only.status, dsr_date_only.n_calendar_sessions, dsr_date_only.annual_trading_days) == (
        "ok", 2, 52.0
    )


@pytest.mark.parametrize(("start_date", "end_date", "friday_indices", "expected_n"), [
    ("2025-01-10", "2025-01-24", [4, 9, 14], 3),
    ("2025-01-13", "2025-01-24", [9, 14], 2),
    ("2025-01-06", "2025-01-22", [4, 9], 2),
])
def test_nere3502_date_only_weekly_window_matches_bar_grid(
    start_date: str, end_date: str, friday_indices: list[int], expected_n: int,
) -> None:
    """NERE-3502 CB-4 (I2): date-only TradingCalendar weekly window filters by week-end label."""
    from utils.session_calendar import TradingCalendar

    b_dates = pd.bdate_range("2025-01-06", "2025-01-24")
    cal = TradingCalendar(b_dates, "2025-01-06", "2025-01-24", "SYNTH")
    x = pd.Series([0.01 * (i + 1) for i in range(len(friday_indices))], index=b_dates[friday_indices])
    dsr = compute_delta_sharpe(
        x, x, session_calendar=cal, bar_frequency="1w", start_date=start_date, end_date=end_date,
    )
    assert (dsr.status, dsr.n_calendar_sessions, dsr.annual_trading_days) == ("ok", expected_n, 52.0)

    # Differential check against clocked SessionCalendar.bar_grid('1w', start_date, end_date)
    clocked = SessionCalendar("XSHG", "2025-01-06", "2025-01-24")
    expected_labels = [str(d) for d in clocked.bar_grid("1w", start_date, end_date)["session_id"].tolist()]
    assert list(dsr.aligned_returns.index) == expected_labels


@pytest.mark.parametrize(("cal_start", "cal_end", "win_start", "win_end", "expected_dates"), [
    ("2025-01-08", "2025-01-24", "2025-01-10", "2025-01-24", ["2025-01-17", "2025-01-24"]),
    ("2025-01-06", "2025-01-22", "2025-01-06", "2025-01-22", ["2025-01-10", "2025-01-17"]),
    ("2024-09-23", "2024-09-30", None, None, ["2024-09-27", "2024-09-30"]),
    ("2024-10-08", "2024-10-18", None, None, ["2024-10-11", "2024-10-18"]),
])
def test_nere3502_date_only_weekly_excludes_incomplete_calendar_week(
    cal_start: str, cal_end: str, win_start: str | None, win_end: str | None, expected_dates: list[str],
) -> None:
    """NERE-3502 R1 P1-1 & R2 P1-4 (I2): date-only TradingCalendar matches SessionCalendar on truncated and holiday boundary weeks."""
    from utils.session_calendar import TradingCalendar

    clocked = SessionCalendar("XSHG", cal_start, cal_end)
    date_only = TradingCalendar(clocked.sessions(), cal_start, cal_end, "XSHG")
    returns = pd.Series([0.01, 0.02], index=pd.to_datetime(expected_dates))
    for cal in (clocked, date_only):
        result = compute_delta_sharpe(
            returns, returns, session_calendar=cal, bar_frequency="1w",
            start_date=win_start, end_date=win_end,
        )
        assert (result.status, result.n_calendar_sessions, result.annual_trading_days) == ("ok", 2, 52.0)
        assert list(result.aligned_returns.index) == expected_dates


@pytest.mark.parametrize(("case_id", "series"), [
    ("c1_float_noise", np.array([0.1 + 0.2, 0.3, 0.3, 0.3], dtype=np.float64)),
    ("c2_large_offset_noise", np.array([100.0, 100.0 + 1e-12, 100.0, 100.0], dtype=np.float64)),
])
def test_nere3570_h2_portfolio_sharpe_near_constant_and_delta_sharpe(case_id: str, series: np.ndarray) -> None:
    """NERE-3570 C1/C2 (H2, I1): near-constant returns yield None Sharpe in _sharpe, delta-Sharpe, and drop-Top-k."""
    from backtest_and_analysis.execution_record.portfolio_analysis import _sharpe

    assert _sharpe(series, 252.0) is None, case_id

    cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-10")
    days = [ts.strftime("%Y-%m-%d") for ts in cal.sessions()[:6]]
    cand = pd.Series(series, index=days[:4])
    bench = pd.Series([0.01, -0.02, 0.015, 0.005], index=days[:4])
    res_trunc = compute_delta_sharpe(cand, bench, session_calendar=cal, start_date=days[0], end_date=days[3])
    assert res_trunc.candidate_sharpe is None and res_trunc.blended_sharpe is None and res_trunc.delta_sharpe is None
    assert res_trunc.status == "insufficient_variance"

    # I1 prefix invariance (buy_and_hold slicing): future sessions beyond end_date do not alter degeneracy outcome.
    res_bah_trunc = compute_delta_sharpe(
        cand, bench, session_calendar=cal, start_date=days[0], end_date=days[3], rebalance="buy_and_hold",
    )
    assert res_bah_trunc.candidate_sharpe is None and res_bah_trunc.delta_sharpe is None
    assert res_bah_trunc.status == "insufficient_variance"
    cand_ext = pd.concat([cand, pd.Series([0.5, -0.5], index=days[4:6])])
    bench_ext = pd.concat([bench, pd.Series([0.2, -0.2], index=days[4:6])])
    res_bah_ext = compute_delta_sharpe(
        cand_ext, bench_ext, session_calendar=cal, start_date=days[0], end_date=days[3], rebalance="buy_and_hold",
    )
    assert (res_bah_ext.status, res_bah_ext.candidate_sharpe, res_bah_ext.delta_sharpe) == (
        res_bah_trunc.status, res_bah_trunc.candidate_sharpe, res_bah_trunc.delta_sharpe,
    )

    # analyze_drop_top_k: dropping the single profitable event leaves near-constant daily PnL -> sharpe/fitness None.
    eq_dates = days[:4]
    ts = [datetime.fromisoformat(f"{d}T15:00:00+00:00") for d in eq_dates]
    base_pnls = series.copy()
    base_pnls[0] += 10.0
    eq = pa.table({
        "timestamp_utc": pa.array(ts, type=pa.timestamp("ns", tz="UTC")),
        "session_date": pa.array(eq_dates, type=pa.string()),
        "equity": pa.array(1000.0 + np.cumsum(base_pnls), type=pa.float64()),
        "pnl": pa.array(base_pnls, type=pa.float64()),
    }, schema=TABLE_SCHEMAS["equity"])
    fills = pa.table({
        "fill_id": ["f_open", "f_close"],
        "timestamp_utc": pa.array([
            datetime.fromisoformat(f"{eq_dates[0]}T02:00:00+00:00"),
            datetime.fromisoformat(f"{eq_dates[0]}T06:00:00+00:00"),
        ], type=pa.timestamp("ns", tz="UTC")),
        "instrument_id": ["A", "A"],
        "side": ["BUY", "SELL"],
        "qty": [1.0, 1.0],
        "price": [100.0, 110.0],
        "multiplier": [1.0, 1.0],
        "fee": [0.0, 0.0],
        "leg_id": [None, None],
        "spread_group_id": ["ev1", "ev1"],
        "fill_kind": ["regular", "regular"],
    }, schema=TABLE_SCHEMAS["fills"])
    drop_res = analyze_drop_top_k(
        _make_record(fills=fills, equity=eq, calendar_id="XSHG"),
        k=1, book=100.0, capital_base=100.0, session_calendar=cal,
    )
    assert drop_res.adjusted_metrics.sharpe is None and drop_res.adjusted_metrics.fitness is None


@pytest.mark.parametrize("scale", [1e-4, 0.01, 1.0, 100.0])
def test_nere3570_h2_portfolio_sharpe_scale_invariance_and_low_vol(scale: float) -> None:
    """NERE-3570 C3/C4 (H2): positive scale invariance and genuine low-vol offset preservation in _sharpe."""
    from backtest_and_analysis.execution_record.portfolio_analysis import _sharpe

    base = np.array([0.0001, 0.0002, 0.0001, 0.0003], dtype=np.float64)
    ref = _sharpe(base, 252.0)
    scaled = _sharpe(scale * base, 252.0)
    assert ref is not None and scaled is not None
    assert np.isfinite(scaled) and np.isclose(scaled, ref, rtol=1e-9, atol=0.0)

    low_vol = 1.0 + 1e-6 * np.array([0.0, 1.0, -1.0, 2.0], dtype=np.float64)
    lv = _sharpe(low_vol, 252.0)
    assert lv is not None and np.isfinite(lv)


def test_nere3719_p0_2_delta_sharpe_residual_returns_and_low_vol() -> None:
    """NERE-3719 P0-2 (I7): _sharpe and compute_delta_sharpe reject residual return noise and keep genuine low-vol signal."""
    from backtest_and_analysis.execution_record.portfolio_analysis import _sharpe

    residual = np.array([-6.94e-18] * 9 + [0.0], dtype=np.float64)
    assert _sharpe(residual, 252.0) is None

    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-10")
    days = [ts.strftime("%Y-%m-%d") for ts in cal.sessions()]
    cand = pd.Series(residual, index=days)
    bench = pd.Series([0.01 * ((-1) ** i) + 0.002 * i for i in range(10)], index=days)
    res = compute_delta_sharpe(cand, bench, session_calendar=cal)
    assert res.candidate_sharpe is None and res.blended_sharpe is None and res.delta_sharpe is None
    assert res.status == "insufficient_variance"

    low_vol = np.array([1e-9, 1.01e-9, 0.99e-9], dtype=np.float64)
    assert _sharpe(low_vol, 252.0) == pytest.approx(1587.4507866387544, rel=1e-9)


@pytest.mark.parametrize("perm", [(1, 0, 2), (0, 2, 1), (2, 1, 0)])
def test_nere3719_p1_3_in_memory_non_monotonic_fills_fail_closed(perm: tuple[int, int, int]) -> None:
    """NERE-3719 P1-3 (I6): in-memory out-of-order fills fail closed; ordered and same-ns fills preserve row order."""
    from backtest_and_analysis.execution_record.portfolio_analysis import _build_events

    day = "2026-01-01"
    cal = SessionCalendar("UTC_24X7", day, "2026-01-02")
    ordered_rows = [
        {"fill_id": "f0", "timestamp_utc": _utc(day, 1), "instrument_id": "SYN", "side": "BUY", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
        {"fill_id": "f1", "timestamp_utc": _utc(day, 2), "instrument_id": "SYN", "side": "SELL", "qty": 2.0, "price": 110.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
        {"fill_id": "f2", "timestamp_utc": _utc(day, 3), "instrument_id": "SYN", "side": "BUY", "qty": 1.0, "price": 108.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
    ]
    eq = pa.table(
        {"timestamp_utc": [_utc(day, 23, 59)], "session_date": [day], "equity": [1012.0], "pnl": [12.0]},
        schema=TABLE_SCHEMAS["equity"],
    )

    ordered_rec = _make_record(fills=pa.Table.from_pylist(ordered_rows, schema=TABLE_SCHEMAS["fills"]), equity=eq)
    ordered_res = analyze_drop_top_k(ordered_rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
    assert [e.event_pnl for e in ordered_res.ranked_events] == pytest.approx([10.0, 2.0])
    assert ordered_res.dropped_pnl == pytest.approx(10.0)

    bad_fills = pa.Table.from_pylist([ordered_rows[i] for i in perm], schema=TABLE_SCHEMAS["fills"])
    bad_rec = _make_record(fills=bad_fills, equity=eq)
    with pytest.raises(ExecutionRecordError, match=r"fills\.timestamp_utc: non-monotonic order"):
        analyze_drop_top_k(bad_rec, k=1, book=1000.0, capital_base=1000.0, session_calendar=cal)
    with pytest.raises(ExecutionRecordError, match=r"fills\.timestamp_utc: non-monotonic order"):
        _build_events(bad_rec, [day, day, day])


def test_nere3719_p1_3_same_ns_order_preserved_and_cashflows_monotonic() -> None:
    """NERE-3719 P1-3 (I6): same-ns fills keep original row order; out-of-order cashflows and counterfactual fills fail closed."""
    day = "2026-01-01"
    cal = SessionCalendar("UTC_24X7", day, "2026-01-02")
    same_ts = _utc(day, 1)
    same_ns_fills = pa.Table.from_pylist([
        {"fill_id": "f0", "timestamp_utc": same_ts, "instrument_id": "SYN", "side": "BUY", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
        {"fill_id": "f1", "timestamp_utc": same_ts, "instrument_id": "SYN", "side": "SELL", "qty": 2.0, "price": 110.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
        {"fill_id": "f2", "timestamp_utc": same_ts, "instrument_id": "SYN", "side": "BUY", "qty": 1.0, "price": 108.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
    ], schema=TABLE_SCHEMAS["fills"])
    eq = pa.table(
        {"timestamp_utc": [_utc(day, 23, 59)], "session_date": [day], "equity": [1012.0], "pnl": [12.0]},
        schema=TABLE_SCHEMAS["equity"],
    )
    same_ns_res = analyze_drop_top_k(
        _make_record(fills=same_ns_fills, equity=eq), k=1, book=1000.0, capital_base=1000.0, session_calendar=cal,
    )
    assert [e.event_pnl for e in same_ns_res.ranked_events] == pytest.approx([10.0, 2.0])
    assert same_ns_res.dropped_pnl == pytest.approx(10.0)
    # Adjusted turnover keeps the remaining 2nd round-trip (half of reversal f1 @ 110 + f2 @ 108 = 218 / 1000).
    assert same_ns_res.adjusted_metrics.turnover == pytest.approx(218.0 / 1000.0, rel=1e-12)

    bad_cfs = pa.Table.from_pylist([
        {"cashflow_id": "c1", "timestamp_utc": _utc(day, 8), "session_date": day, "instrument_id": "SYN", "venue": "BINANCE", "kind": "funding", "amount": -1.0, "currency": "USDT", "fx_rate_to_base": 1.0},
        {"cashflow_id": "c0", "timestamp_utc": _utc(day, 4), "session_date": day, "instrument_id": "SYN", "venue": "BINANCE", "kind": "funding", "amount": -1.0, "currency": "USDT", "fx_rate_to_base": 1.0},
    ], schema=TABLE_SCHEMAS["cashflows"])
    with pytest.raises(ExecutionRecordError, match=r"cashflows\.timestamp_utc: non-monotonic order"):
        analyze_drop_top_k(
            _make_record(fills=same_ns_fills, equity=eq, cashflows=bad_cfs),
            k=1, book=1000.0, capital_base=1000.0, session_calendar=cal,
        )

    # Counterfactual rerun record with out-of-order fills must also fail closed.
    named_fills = pa.Table.from_pylist([
        {"fill_id": "g0", "timestamp_utc": _utc(day, 1), "instrument_id": "SYN", "side": "BUY", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_top", "fill_kind": "regular"},
        {"fill_id": "g1", "timestamp_utc": _utc(day, 2), "instrument_id": "SYN", "side": "SELL", "qty": 1.0, "price": 110.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_top", "fill_kind": "regular"},
    ], schema=TABLE_SCHEMAS["fills"])
    bad_cf_fills = pa.Table.from_pylist([
        {"fill_id": "h1", "timestamp_utc": _utc(day, 3), "instrument_id": "SYN", "side": "SELL", "qty": 1.0, "price": 108.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_other", "fill_kind": "regular"},
        {"fill_id": "h0", "timestamp_utc": _utc(day, 2), "instrument_id": "SYN", "side": "BUY", "qty": 1.0, "price": 105.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "ev_other", "fill_kind": "regular"},
    ], schema=TABLE_SCHEMAS["fills"])
    with pytest.raises(ExecutionRecordError, match=r"fills\.timestamp_utc: non-monotonic order"):
        analyze_drop_top_k(
            _make_record(fills=named_fills, equity=eq),
            k=1, book=1000.0, capital_base=1000.0, mode="counterfactual_rerun",
            counterfactual_record=_make_record(fills=bad_cf_fills, equity=eq),
            session_calendar=cal,
        )
