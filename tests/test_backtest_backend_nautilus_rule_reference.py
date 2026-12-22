"""Nautilus single-sided hand-calculated reference tests for D9 (limit-down rejection) and D10 (offset fees).

VectorBT native does not support price-limit rejection or close-today/close-previous fee schedules, so D9 and D10
cannot be dual-backend parity tests. Reference values are derived solely from fixture inputs (prices, multiplier,
fee rates, and initial capital) without calling any Nautilus or runner calculation helper.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pytest

from slots.cn_futures import build_cn_futures_slot
from targets.signal_export import SignalExportTarget
from tests import test_backtest_backend_harness_cli as s8
from tests import test_backtest_backend_parity as parity
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import read_execution_record
from utils.market_db import init_market_db, load_market_db_profile_yaml

_REL_TOL = parity.PARITY_EQUITY_REL_TOL
_INIT_CAP = parity.PARITY_INITIAL_CAPITAL
_MULT = parity.RB_MULTIPLIER


def _run_nautilus_rule_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    frequency: str,
    bars: list[tuple[Any, ...]],
    sigs: list[dict[str, Any]],
    *,
    initial_prev_close: dict[str, float],
    fee_open: float = 0.0,
    fee_close: float = 0.0,
    fee_close_today: float = 0.0,
    limit_pct: float = 0.10,
    weight_tolerance: float = 1.0,
    run_id: str = "nautilus_rule_ref",
) -> tuple[dict[str, Any], Any, Path]:
    profile = replace(
        load_market_db_profile_yaml("config/markets/cn_futures/database.yaml"),
        calendar_coverage="2025-12-01..2026-02-01",
        profile_hash="",
    )
    db = tmp_path / "market.duckdb"
    init_market_db(db, profile)
    cids = sorted({str(r[0]) for r in bars})
    bucket_strategy = parity._bucket_strategy_for_freq(frequency)
    with duckdb.connect(str(db)) as c:
        c.execute(
            "CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)"
        )
        c.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bars)
        meta_rows = [
            (
                cid, "SHFE", "futures", "Asia/Shanghai", "SHFE_RB", "SHFE_Day", "RB", _MULT,
                parity._rb_contract_month(cid), parity._rb_contract_month(cid), "none", None,
            )
            for cid in cids
        ]
        c.execute(
            "CREATE TABLE instrument_metadata (instrument_id VARCHAR, exchange VARCHAR, asset_class VARCHAR, "
            "timezone VARCHAR, calendar_id VARCHAR, rth_reference_calendar VARCHAR, product_root VARCHAR, "
            "point_value DOUBLE, contract_expiry VARCHAR, contract_month VARCHAR, price_adjustment VARCHAR, "
            "custom_sessions VARCHAR)"
        )
        c.executemany("INSERT INTO instrument_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", meta_rows)
        slot = build_cn_futures_slot(c, product_root="RB", slot_id="cn_futures_rb", currency="CNY", view="ETH")
        register_entry(
            c,
            CatalogEntry(frequency, "market_bars", calendar_hash=slot.calendar.calendar_hash, bucket_strategy=bucket_strategy),
        )
    bundle, _ = s8._write_bundle(tmp_path / f"bundle_{frequency}", slot, frequency=frequency)
    pack = tmp_path / "pack"
    SignalExportTarget().export(bundle, pack, target_positions=pd.DataFrame(sigs), market_db=db, slot=slot)
    rules_path = parity._write_custom_rb_rules(
        tmp_path / "rb_rules.json",
        fee_open=fee_open,
        fee_close=fee_close,
        fee_close_today=fee_close_today,
        limit_pct=limit_pct,
    )
    cfg = tmp_path / "nautilus_cfg.json"
    cfg.write_text(
        json.dumps(
            {
                "backtest": {
                    "initial_capital": _INIT_CAP,
                    "execution_price_field": parity.PARITY_EXECUTION_PRICE_FIELD,
                    "weight_tolerance": weight_tolerance,
                    "futures_execution": {"lot_rounding": "floor", "target_weight_basis": "notional", "margin_rate": 0.1},
                    "rules_path": str(rules_path),
                    "initial_prev_close": initial_prev_close,
                }
            }
        ),
        encoding="utf-8",
    )
    out_root = tmp_path / "out"
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(db)}}))
    rc, res = s8._run_real_nautilus_cli(pack, cfg, out_root, capsys, run_id=run_id)
    assert rc == 0 and res["ok"], f"nautilus failed: {res.get('summary')} {res.get('error')} {res.get('stderr_tail')}"
    rec = read_execution_record(parity._artifact_path(res, "execution_record"))
    snap_manifest = parity._artifact_path(res, "snapshot_manifest")
    return res, rec, snap_manifest


def _assert_equity_close(actual: list[float], expected: list[float], label: str) -> None:
    assert len(actual) == len(expected), f"{label} length mismatch: {len(actual)} vs {len(expected)}"
    for i, (a, b) in enumerate(zip(actual, expected)):
        rel = abs(a - b) / max(abs(a), abs(b), 1.0)
        assert rel <= _REL_TOL, f"{label}[{i}] rel_err={rel} exceeds {_REL_TOL} ({a} vs {b})"


@pytest.mark.slow
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d9_limit_down_reject_twice_then_retry_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], frequency: str
) -> None:
    """D9 (I6): two consecutive limit-down sell rejections hold position, then day-3 retry fills at open."""
    cid = "RB2605.SHFE"
    days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    ts = [parity._session_bar_starts(d, frequency)[0] for d in days]
    # prev_close = 4000 -> limit_down(d1) = 3600 -> limit_down(d2) = 3240 -> limit_down(d3) = 2916; d3 open=3300 fills.
    bars = [
        *parity._freq_session_bars(cid, days[0], frequency, 4000.0, 4000.0),
        *parity._freq_session_bars(cid, days[1], frequency, 3600.0, 3600.0),
        *parity._freq_session_bars(cid, days[2], frequency, 3240.0, 3240.0),
        *parity._freq_session_bars(cid, days[3], frequency, 3300.0, 3350.0),
    ]
    sigs = [
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": cid, "target_weight": 0.40},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": cid, "target_weight": 0.0},
        {"timestamp_utc": ts[2], "session_id": days[2], "instrument_id": cid, "target_weight": 0.0},
        {"timestamp_utc": ts[3], "session_id": days[3], "instrument_id": cid, "target_weight": 0.0},
    ]
    res, rec, snap_manifest = _run_nautilus_rule_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={cid: 4000.0}, limit_pct=0.10, run_id=f"d9_{frequency}",
    )

    rejected = parity._runner_log(res)["rejected_orders"]
    expected_rejected = [
        {
            "contract_id": cid,
            "timestamp_ns": int(ts[1].as_unit("ns").value),
            "side": "SELL",
            "open_price": 3600.0,
            "limit_price": 3600.0,
            "reason": "price_limit",
        },
        {
            "contract_id": cid,
            "timestamp_ns": int(ts[2].as_unit("ns").value),
            "side": "SELL",
            "open_price": 3240.0,
            "limit_price": 3240.0,
            "reason": "price_limit",
        },
    ]
    assert rejected == expected_rejected

    # Hand-derived fills:
    # d0 open: floor((0.40 * 1_000_000) / (4000 * 10)) = 10 lots BUY @ 4000.0
    # d1, d2 open: rejected at limit-down (3600.0, 3240.0)
    # d3 open: retry SELL 10 lots @ 3300.0 (> 2916.0 limit-down)
    fills_df = rec.fills.to_pandas().sort_values(["timestamp_utc", "fill_id"], kind="mergesort").reset_index(drop=True)
    got_fills = [
        (
            pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"),
            str(r["instrument_id"]),
            str(r["side"]).lower(),
            float(r["qty"]),
            float(r["price"]),
        )
        for r in fills_df.to_dict(orient="records")
    ]
    assert got_fills == [
        (ts[0], cid, "buy", 10.0, 4000.0),
        (ts[3], cid, "sell", 10.0, 3300.0),
    ]

    nau_bars = parity._rebuild_nautilus_bars(
        parity._artifact_path(res, "execution_record"), snap_manifest, initial_capital=_INIT_CAP
    )
    parity._assert_position_identity(nau_bars, fills_df, daily_positions_df=rec.daily_positions.to_pandas())

    # Hand-derived per-session equity (zero fees):
    # d0: 1_000_000
    # d1: 1_000_000 + 10 * (3600 - 4000) * 10 = 960_000
    # d2: 960_000 + 10 * (3240 - 3600) * 10 = 924_000
    # d3: 924_000 + 10 * (3300 - 3240) * 10 = 930_000 (flat after exit at 3300)
    eq_d0 = _INIT_CAP
    eq_d1 = eq_d0 + 10.0 * (3600.0 - 4000.0) * _MULT
    eq_d2 = eq_d1 + 10.0 * (3240.0 - 3600.0) * _MULT
    eq_d3 = eq_d2 + 10.0 * (3300.0 - 3240.0) * _MULT
    if frequency == "1h":
        expected_eq = [eq_d0, eq_d0, eq_d1, eq_d1, eq_d2, eq_d2, eq_d3, eq_d3]
        expected_pos = [{cid: 10.0}] * 6 + [{}, {}]
    else:
        expected_eq = [eq_d0, eq_d1, eq_d2, eq_d3]
        expected_pos = [{cid: 10.0}] * 3 + [{}]
    assert nau_bars["positions"].tolist() == expected_pos
    _assert_equity_close(nau_bars["equity"].tolist(), expected_eq, f"d9_{frequency}_equity")


# D10 is 1h-only: a 1d session has a single bar and cannot express open + close-today in one session.
@pytest.mark.slow
def test_d10_open_close_today_then_close_previous_fees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D10 (I6): day 1 open + close-today, day 2 open, day 3 close-previous match hand-calculated fees and equity."""
    cid = "RB2605.SHFE"
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    bar_starts = [parity._session_bar_starts(d, "1h") for d in days]
    t0_open, t0_term = bar_starts[0][0], bar_starts[0][-1]
    t1_open = bar_starts[1][0]
    t2_open = bar_starts[2][0]
    assert t0_term != t0_open, "1h session must expose distinct open and terminal bars"

    fee_open, fee_close, fee_close_today = 0.0001, 0.0002, 0.0005
    bars = [
        *parity._freq_session_bars(cid, days[0], "1h", 4000.0, 4050.0),
        *parity._freq_session_bars(cid, days[1], "1h", 4000.0, 4020.0),
        *parity._freq_session_bars(cid, days[2], "1h", 4100.0, 4120.0),
    ]
    sigs = [
        {"timestamp_utc": t0_open, "session_id": days[0], "instrument_id": cid, "target_weight": 0.40},
        {"timestamp_utc": t0_term, "session_id": days[0], "instrument_id": cid, "target_weight": 0.0},
        {"timestamp_utc": t1_open, "session_id": days[1], "instrument_id": cid, "target_weight": 0.40},
        {"timestamp_utc": t2_open, "session_id": days[2], "instrument_id": cid, "target_weight": 0.0},
    ]
    res, rec, snap_manifest = _run_nautilus_rule_case(
        tmp_path, monkeypatch, capsys, "1h", bars, sigs,
        initial_prev_close={cid: 4000.0},
        fee_open=fee_open, fee_close=fee_close, fee_close_today=fee_close_today,
        run_id="d10_1h",
    )
    assert parity._runner_log(res)["rejected_orders"] == []

    # Hand-derived commissions from fixture inputs:
    # d0: BUY 10 @ 4000 (open) + SELL 10 @ 4050 (close_today)
    comm_d0_open = 10.0 * 4000.0 * _MULT * fee_open
    comm_d0_close_today = 10.0 * 4050.0 * _MULT * fee_close_today
    # d1: BUY 10 @ 4000 (open); floor(0.40 * 1_004_757.5 / 40_000) = 10
    comm_d1_open = 10.0 * 4000.0 * _MULT * fee_open
    # d2: SELL 10 @ 4100 (close previous-session position)
    comm_d2_close_prev = 10.0 * 4100.0 * _MULT * fee_close

    costs_df = rec.costs.to_pandas().sort_values("session_date").reset_index(drop=True)
    assert costs_df["session_date"].tolist() == days
    assert costs_df["commission"].tolist() == pytest.approx(
        [comm_d0_open + comm_d0_close_today, comm_d1_open, comm_d2_close_prev],
        rel=_REL_TOL,
        abs=1e-6,
    )

    fills_df = rec.fills.to_pandas().sort_values(["timestamp_utc", "fill_id"], kind="mergesort").reset_index(drop=True)
    got_fills = [
        (
            pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"),
            str(r["instrument_id"]),
            str(r["side"]).lower(),
            float(r["qty"]),
            float(r["price"]),
        )
        for r in fills_df.to_dict(orient="records")
    ]
    assert got_fills == [
        (t0_open, cid, "buy", 10.0, 4000.0),
        (t0_term, cid, "sell", 10.0, 4050.0),
        (t1_open, cid, "buy", 10.0, 4000.0),
        (t2_open, cid, "sell", 10.0, 4100.0),
    ]
    assert fills_df["fee"].tolist() == pytest.approx(
        [comm_d0_open, comm_d0_close_today, comm_d1_open, comm_d2_close_prev],
        rel=_REL_TOL,
        abs=1e-6,
    )

    nau_bars = parity._rebuild_nautilus_bars(
        parity._artifact_path(res, "execution_record"), snap_manifest, initial_capital=_INIT_CAP
    )
    parity._assert_position_identity(nau_bars, fills_df, daily_positions_df=rec.daily_positions.to_pandas())

    # Hand-derived per-bar equity:
    eq_0 = _INIT_CAP + 10.0 * (4050.0 - 4000.0) * _MULT - comm_d0_open
    eq_1 = eq_0 - comm_d0_close_today
    eq_2 = eq_1 + 10.0 * (4020.0 - 4000.0) * _MULT - comm_d1_open
    eq_3 = eq_2
    eq_4 = eq_3 + 10.0 * (4100.0 - 4020.0) * _MULT - comm_d2_close_prev
    eq_5 = eq_4
    assert nau_bars["positions"].tolist() == [{cid: 10.0}, {}, {cid: 10.0}, {cid: 10.0}, {}, {}]
    _assert_equity_close(nau_bars["equity"].tolist(), [eq_0, eq_1, eq_2, eq_3, eq_4, eq_5], "d10_1h_equity")
