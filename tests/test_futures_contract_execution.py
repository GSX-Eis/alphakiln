"""Tests for nominal-mode continuous futures protection and contract-level futures execution."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from data_pipeline.loaders.market_bar_importer import import_market_bars
from factor_synthesis.vectorbt_adapter import (
    ContinuousFuturesNominalModeError,
    FuturesExecutionConfig,
    FuturesExecutionError,
    FuturesMarginError,
    VectorBTBacktestRunner,
)
from factor_synthesis.vectorbt_adapter.futures_execution import (
    parse_futures_execution_config,
    round_contract_lots,
    simulate_futures_contract_portfolio,
)
from market_db_samples import declare_futures_bars
from slots.cn_futures import build_cn_futures_slot
from utils.bars.futures_roll import build_roll_schedule
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import ExecutionProfile, InstrumentSpec, MarketSlot
from utils.time_axis import BarSchedule, Frequency


pytestmark = pytest.mark.usefixtures("warm_market_calendars")


@pytest.fixture(scope="module")
def _default_cu_db(tmp_path_factory: pytest.TempPathFactory):
    db_path = tmp_path_factory.mktemp("futures_exec_default") / "default_cu.duckdb"
    roll_start, end, c1, c2 = _build_rolling_futures_db(db_path, jump_pct=0.10)
    return db_path, roll_start, end, c1, c2


@pytest.fixture(scope="module")
def _roll_manual_cu_ctx(tmp_path_factory: pytest.TempPathFactory):
    db_path = tmp_path_factory.mktemp("futures_exec_manual") / "manual_cu.duckdb"
    c1_opens = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0]
    c1_closes = [101.0, 103.0, 105.0, 107.0, 109.0, 111.0, 113.0]
    c2_opens = [110.0, 112.2, 114.4, 116.6, 118.8, 121.0, 123.2]
    c2_closes = [111.0, 113.2, 115.4, 117.6, 119.8, 122.0, 124.2]
    roll_start, end, c1, c2 = _build_rolling_futures_db(
        db_path,
        point_value=10.0,
        c1_opens=c1_opens,
        c1_closes=c1_closes,
        c2_opens=c2_opens,
        c2_closes=c2_closes,
    )
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot_exec = build_cn_futures_slot(
            conn,
            product_root="CU",
            start=roll_start,
            end=end,
            commission_bps=5.0,
            slippage_bps=2.0,
        )
        slot_sig = build_cn_futures_slot(
            conn,
            product_root="CU",
            start=roll_start,
            end=end,
            adjustment="ratio_back",
            commission_bps=5.0,
            slippage_bps=2.0,
        )
        grid = slot_sig.calendar.bar_grid("1d")
        sig_bars = slot_sig.bar_feed.read_signal_bars(
            ["CU"],
            Frequency.parse("1d"),
            start_utc=grid["timestamp_utc"].min(),
            end_utc=grid["timestamp_utc"].max(),
            as_of_utc=grid["timestamp_utc"].max(),
        ).sort_values("timestamp_utc")
        idx = pd.DatetimeIndex(pd.to_datetime(sig_bars["session_id"]))
        close_sig = pd.DataFrame({"CU": sig_bars["close"].to_numpy(dtype=float)}, index=idx)
        open_sig = pd.DataFrame({"CU": sig_bars["open"].to_numpy(dtype=float)}, index=idx)
        yield {
            "c1": c1,
            "c2": c2,
            "c1_opens": c1_opens,
            "c1_closes": c1_closes,
            "c2_opens": c2_opens,
            "c2_closes": c2_closes,
            "slot_exec": slot_exec,
            "close_sig": close_sig,
            "open_sig": open_sig,
            "idx": idx,
        }
    finally:
        conn.close()


@pytest.fixture(scope="module")
def _margin_cu_db(tmp_path_factory: pytest.TempPathFactory):
    db_path = tmp_path_factory.mktemp("futures_exec_margin") / "margin_cu.duckdb"
    roll_start, end, c1, c2 = _build_rolling_futures_db(
        db_path,
        point_value=10.0,
        c1_opens=[100.0, 100.0, 100.0, 102.0, 104.0, 106.0, 108.0],
        c1_closes=[100.0, 100.0, 102.0, 104.0, 106.0, 108.0, 110.0],
        c2_opens=[120.0, 120.0, 120.0, 122.0, 124.0, 126.0, 128.0],
        c2_closes=[120.0, 120.0, 122.0, 124.0, 126.0, 128.0, 130.0],
    )
    return db_path, roll_start, end, c1, c2


def _build_rolling_futures_db(
    db_path: Path,
    *,
    root: str = "CU",
    exchange: str = "SHFE",
    point_value: float = 10.0,
    jump_pct: float = 0.10,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
    c1_opens: list[float] | None = None,
    c1_closes: list[float] | None = None,
    c2_opens: list[float] | None = None,
    c2_closes: list[float] | None = None,
):
    """Create a synthetic futures DuckDB with deterministic roll from C1 to C2."""
    from utils.time_axis.futures import futures_calendar

    start, end = "2026-01-05", "2026-01-13"
    fcal = futures_calendar(root)
    cal = SessionCalendar(
        fcal["calendar_id"],
        start,
        end,
        rth_reference_calendar=fcal["rth_reference_calendar"],
    )
    sessions = cal.sessions()
    n = len(sessions)
    assert n == 7, f"Expected 7 sessions in {start}..{end}, got {n}"

    schedule = BarSchedule(cal, "1d", bucket_strategy="segment_anchored")
    slot_times = pd.concat(
        [schedule.for_session(day) for day in sessions], ignore_index=True
    )["start_utc"]

    c1 = f"{root}2603.{exchange}"
    c2 = f"{root}2604.{exchange}"
    contracts = [c1, c2]

    if c1_opens is None:
        c1_opens = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0]
    if c1_closes is None:
        c1_closes = [101.0, 103.0, 105.0, 107.0, 109.0, 111.0, 113.0]
    if c2_opens is None:
        c2_opens = [round(p * (1.0 + jump_pct), 6) for p in c1_opens]
    if c2_closes is None:
        c2_closes = [round(p * (1.0 + jump_pct), 6) for p in c1_closes]

    meta = pd.DataFrame(
        [
            dict(
                instrument_id=c,
                product_root=root,
                asset_class="futures",
                exchange=exchange,
                timezone=cal.timezone,
                contract_expiry="2026-03-16" if i == 0 else "2026-04-16",
                contract_month="2026-03" if i == 0 else "2026-04",
                price_adjustment="none",
                point_value=float(point_value),
                rth_reference_calendar=fcal["rth_reference_calendar"],
            )
            for i, c in enumerate(contracts)
        ]
    )

    # Session 0..2: C1 dominates OI (decision on session 2 close keeps C1 on session 3?
    # Wait: decision on session 2 (2026-01-07) -> effective session 3 (2026-01-08)!
    # Let's make C1 dominate sessions 0..2 and C2 dominate sessions 3..6 so roll effective on session 4 (2026-01-09).
    oi_c1 = [500.0, 500.0, 500.0, 100.0, 100.0, 100.0, 100.0]
    oi_c2 = [100.0, 100.0, 100.0, 500.0, 500.0, 500.0, 500.0]

    bars_list = []
    for idx, (c, opens, closes, ois) in enumerate(
        [(c1, c1_opens, c1_closes, oi_c1), (c2, c2_opens, c2_closes, oi_c2)]
    ):
        opens_arr = np.asarray(opens, dtype=float)
        closes_arr = np.asarray(closes, dtype=float)
        bars_list.append(
            pd.DataFrame(
                {
                    "timestamp_utc": slot_times,
                    "instrument_id": c,
                    "frequency": "1d",
                    "open": opens_arr,
                    "high": np.maximum(opens_arr, closes_arr) + 2.0,
                    "low": np.minimum(opens_arr, closes_arr) - 2.0,
                    "close": closes_arr,
                    "open_interest": ois,
                    "volume": 500.0,
                    "source": "SYNTH",
                    "data_version": "v1",
                }
            )
        )

    roll_start = sessions[1].strftime("%Y-%m-%d")
    conn = duckdb.connect(str(db_path))
    try:
        declare_futures_bars(conn, exchange)
        import_market_bars(
            conn,
            pd.concat(bars_list, ignore_index=True),
            meta,
            bucket_strategy="segment_anchored",
            legacy_compatibility=False,
        )
        build_roll_schedule(conn, product_roots=[root], start=roll_start, end=end)
    finally:
        conn.close()

    return roll_start, end, c1, c2


def _read_continuous_wide(slot: MarketSlot, root: str, score_value: float = 1.0):
    grid = slot.calendar.bar_grid("1d")
    exec_bars = slot.bar_feed.read_execution_bars(
        [root],
        Frequency.parse("1d"),
        start_utc=grid["timestamp_utc"].min(),
        end_utc=grid["timestamp_utc"].max(),
    )
    exec_bars = exec_bars.sort_values("timestamp_utc")
    idx = pd.DatetimeIndex(pd.to_datetime(exec_bars["session_id"]))
    close_wide = pd.DataFrame({root: exec_bars["close"].to_numpy(dtype=float)}, index=idx)
    open_wide = pd.DataFrame({root: exec_bars["open"].to_numpy(dtype=float)}, index=idx)
    factor_wide = pd.DataFrame(score_value, index=idx, columns=[root])
    return exec_bars, close_wide, open_wide, factor_wide


def test_nominal_weight_mode_rejects_rolling_continuous_futures(_default_cu_db) -> None:
    db_path, roll_start, end, c1, c2 = _default_cu_db

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
        exec_bars, close_wide, open_wide, factor_wide = _read_continuous_wide(slot, "CU")
        assert exec_bars["concrete_instrument_id"].nunique() == 2

        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 1,
                    "rebalance_freq": "daily",
                }
            },
            slot=slot,
            frequency="1d",
        )
        assert runner.execution_mode == "nominal_weight"
        with pytest.raises(ContinuousFuturesNominalModeError, match=r"nominal_weight.*CU"):
            runner.run_backtest(factor_wide, close_wide, open_df=open_wide)

        # Direct _simulate_portfolio call is also protected.
        target_dummy = pd.DataFrame(100_000.0, index=close_wide.index, columns=["CU"])
        with pytest.raises(ContinuousFuturesNominalModeError):
            runner._simulate_portfolio(target_dummy, close_wide, open_wide, True)
        runner.close()
    finally:
        conn.close()


def test_nominal_weight_mode_allows_concrete_non_rolling_contracts(_default_cu_db) -> None:
    db_path, roll_start, end, c1, c2 = _default_cu_db
    contracts = [c1, c2]

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
        grid = slot.calendar.bar_grid("1d")
        bars = slot.bar_feed.read_execution_bars(
            contracts,
            Frequency.parse("1d"),
            start_utc=grid["timestamp_utc"].min(),
            end_utc=grid["timestamp_utc"].max(),
        )
        bars["date"] = pd.to_datetime(bars["session_id"])
        close_wide = bars.pivot(index="date", columns="instrument_id", values="close").sort_index()
        open_wide = bars.pivot(index="date", columns="instrument_id", values="open").sort_index()
        factor_wide = pd.DataFrame(
            np.tile([1.0, -1.0], (len(close_wide), 1)),
            index=close_wide.index,
            columns=contracts,
        )
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 1,
                    "rebalance_freq": "daily",
                }
            },
            slot=slot,
            frequency="1d",
        )
        res = runner.run_backtest(factor_wide, close_wide, open_df=open_wide)
        runner.close()
    finally:
        conn.close()

    assert "error" not in res, res
    assert res["trade_count"] > 0


def test_nominal_weight_mode_rejects_mock_slot_resolve_active_contract_switch(_default_cu_db) -> None:
    """Even if read_execution_bars omits concrete_instrument_id, resolve_active_contract switching fails fast."""
    db_path, roll_start, end, c1, c2 = _default_cu_db

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        base_slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
        _, close_wide, open_wide, factor_wide = _read_continuous_wide(base_slot, "CU")

        class _NoConcreteColFeed:
            def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
                return base_slot.bar_feed.read_signal_bars(
                    instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
                )

            def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
                df = base_slot.bar_feed.read_execution_bars(
                    instruments, frequency, start_utc=start_utc, end_utc=end_utc
                )
                return df.drop(columns=["concrete_instrument_id"])

        wrapped = replace(base_slot, bar_feed=_NoConcreteColFeed())
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 1, "score_source": "input_factor", "holding_period": 1}},
            slot=wrapped,
            frequency="1d",
        )
        with pytest.raises(ContinuousFuturesNominalModeError):
            runner.run_backtest(factor_wide, close_wide, open_df=open_wide)
        runner.close()
    finally:
        conn.close()


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize("use_open", [True, False])
def test_continuous_futures_roll_manual_pnl_zero_gap_pollution(
    _roll_manual_cu_ctx, direction: str, use_open: bool
) -> None:
    """Verify exact manual bar-by-bar PnL across a +10% (and +50%) roll jump gap."""
    c1 = _roll_manual_cu_ctx["c1"]
    c2 = _roll_manual_cu_ctx["c2"]
    c1_opens = _roll_manual_cu_ctx["c1_opens"]
    c1_closes = _roll_manual_cu_ctx["c1_closes"]
    c2_opens = _roll_manual_cu_ctx["c2_opens"]
    c2_closes = _roll_manual_cu_ctx["c2_closes"]
    slot_exec = _roll_manual_cu_ctx["slot_exec"]
    close_sig = _roll_manual_cu_ctx["close_sig"].copy()
    open_sig = _roll_manual_cu_ctx["open_sig"].copy()
    idx = _roll_manual_cu_ctx["idx"]

    score_val = 1.0 if direction == "long" else -1.0
    sign = 1 if direction == "long" else -1
    init_cash = 100_000.0
    cost_rate = 0.0005  # 5 bps
    slippage = 0.0002   # 2 bps
    fee_mult = cost_rate + slippage
    mult = 10.0

    factor_wide = pd.DataFrame(score_val, index=idx, columns=["CU"])

    if not use_open:
        open_arg = None

        class _CloseMicro:
            def __init__(self, inner):
                self._inner = inner
                self.execution_profile = replace(
                    inner.execution_profile,
                    entry_price_field="close",
                    exit_adjustment=0,
                )

            def tradability_mask(self, g, *, instrument_id):
                return self._inner.tradability_mask(g, instrument_id=instrument_id)

        slot_exec = replace(slot_exec, microstructure=_CloseMicro(slot_exec.microstructure))
    else:
        open_arg = open_sig

    # Single entry at bar 1 (bar 0 has no T-1 factor), then held across roll on bar 3.
    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 1,
                "score_source": "input_factor",
                "holding_period": 10,
                "init_cash": init_cash,
                "execution_mode": "futures_contract",
                "margin_rate": 0.5,
            }
        },
        slot=slot_exec,
        frequency="1d",
    )
    res = runner.run_backtest(
        factor_wide,
        close_sig,
        open_df=open_arg,
        rebalance_dates=[idx[1].to_pydatetime()],
    )
    runner.close()

    assert "error" not in res, res
    pf = res["portfolio"]
    diag = res["futures_execution"]

    # Sessions 1..6 (roll_start is session 1 = 2026-01-06).
    # In _build_rolling_futures_db:
    # session 1..3: C1, session 4..6: C2 -> roll occurs at bar index 3 (2026-01-09)!
    # Entry occurs at bar index 1 (first bar with a causal T-1 factor value).
    c1_o = c1_opens[1:]
    c1_c = c1_closes[1:]
    c2_o = c2_opens[1:]
    c2_c = c2_closes[1:]
    assert len(c1_o) == 6

    # Manual bar-by-bar settlement:
    entry_idx = 1
    roll_idx = 3
    entry_px_c1 = c1_o[entry_idx] if use_open else c1_c[entry_idx]
    lots_c1 = int(init_cash // (entry_px_c1 * mult)) * sign
    assert abs(lots_c1) > 0

    exit_px_c1 = c1_o[roll_idx] if use_open else c1_c[roll_idx]
    entry_px_c2 = c2_o[roll_idx] if use_open else c2_c[roll_idx]
    # roll_sizing="same_lots" keeps same lots across non-rebalance roll:
    lots_c2 = lots_c1

    open_cost_c1 = abs(lots_c1) * entry_px_c1 * mult * fee_mult
    close_cost_c1 = abs(lots_c1) * exit_px_c1 * mult * fee_mult
    open_cost_c2 = abs(lots_c2) * entry_px_c2 * mult * fee_mult

    expected_equity = []
    for t in range(len(c1_o)):
        if t < entry_idx:
            eq = init_cash
        elif t < roll_idx:
            eq = init_cash - open_cost_c1 + lots_c1 * (c1_c[t] - entry_px_c1) * mult
        else:
            pnl_c1 = lots_c1 * (exit_px_c1 - entry_px_c1) * mult
            pnl_c2 = lots_c2 * (c2_c[t] - entry_px_c2) * mult
            eq = init_cash - open_cost_c1 - close_cost_c1 - open_cost_c2 + pnl_c1 + pnl_c2
        expected_equity.append(eq)

    np.testing.assert_allclose(pf.value().to_numpy(dtype=float), expected_equity, rtol=0.0, atol=1e-8)
    assert diag["roll_count"] == 1
    assert diag["roll_events"][0]["from_contract"] == c1
    assert diag["roll_events"][0]["to_contract"] == c2
    assert diag["roll_cost_total"] == pytest.approx(close_cost_c1 + open_cost_c2, rel=0, abs=1e-8)
    assert diag["roll_events"][0]["price_gap"] == pytest.approx(entry_px_c2 - exit_px_c1, rel=0, abs=1e-8)

    # Verify order audit records contain concrete contracts and roll types.
    orders = pf.orders.records_readable
    assert list(orders["Order Type"]) == ["REBALANCE", "ROLL_CLOSE", "ROLL_OPEN"]
    assert list(orders["Concrete Instrument"]) == [c1, c1, c2]


def test_contract_multiplier_and_lot_size_floor_rounding(tmp_path: Path) -> None:
    """Verify contract_multiplier=300.0 & lot_size floor rounding prevents silent leverage."""
    db_path = tmp_path / "futures_if_lots.duckdb"
    # Price ~ 4000, multiplier = 300 -> 1 lot notional = 1,200,000.
    roll_start, end, c1, c2 = _build_rolling_futures_db(
        db_path,
        root="IF",
        exchange="CFFEX",
        point_value=300.0,
        c1_opens=[4000.0] * 7,
        c1_closes=[4050.0, 4050.0, 4050.0, 4050.0, 4050.0, 4050.0, 4050.0],
        c2_opens=[4100.0] * 7,
        c2_closes=[4150.0] * 7,
    )

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_cn_futures_slot(conn, product_root="IF", start=roll_start, end=end)
        _, close_wide, open_wide, factor_wide = _read_continuous_wide(slot, "IF")

        # Case 1: init_cash = 1,000,000 < 1,200,000 -> floor to 0 lots!
        runner_zero = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 10,
                    "init_cash": 1_000_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 1.0,
                    "lot_rounding": "floor",
                }
            },
            slot=slot,
            frequency="1d",
        )
        res_zero = runner_zero.run_backtest(
            factor_wide,
            close_wide,
            open_df=open_wide,
            rebalance_dates=[close_wide.index[1].to_pydatetime()],
        )
        runner_zero.close()
        assert "error" not in res_zero, res_zero
        np.testing.assert_allclose(res_zero["portfolio"].value().to_numpy(), 1_000_000.0)
        assert res_zero["futures_execution"]["max_abs_lots"] == 0
        assert res_zero["futures_execution"]["lot_floored_to_zero_events"] >= 1

        # Case 2: init_cash = 3,000,000 -> 3,000,000 / 1,200,000 = 2.5 -> floor to 2 lots!
        runner_two = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 10,
                    "init_cash": 3_000_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 1.0,
                    "lot_rounding": "floor",
                }
            },
            slot=slot,
            frequency="1d",
        )
        res_two = runner_two.run_backtest(
            factor_wide,
            close_wide,
            open_df=open_wide,
            rebalance_dates=[close_wide.index[1].to_pydatetime()],
        )
        runner_two.close()
        assert "error" not in res_two, res_two
        assert res_two["futures_execution"]["max_abs_lots"] == 2
        assert res_two["futures_execution"]["contract_multipliers"][c1] == 300.0
        # Bar 0 is flat (no T-1 signal); bar 1 close PnL: 2 lots * (4050 - 4000) * 300 = +30,000.
        assert res_two["portfolio"].value().iloc[0] == pytest.approx(3_000_000.0)
        assert res_two["portfolio"].value().iloc[1] == pytest.approx(3_030_000.0)
    finally:
        conn.close()

    # Case 3: lot_size = 5 rounds down to integer multiples of 5.
    assert round_contract_lots(990_000.0, 100.0, 100.0, lot_size=5, lot_rounding="floor") == 95
    assert round_contract_lots(-490_000.0, 100.0, 100.0, lot_size=5, lot_rounding="floor") == -45
    assert round_contract_lots(49_000.0, 100.0, 100.0, lot_size=5, lot_rounding="floor") == 0


def test_margin_rates_leverage_amplification_and_diagnostics(_margin_cu_db) -> None:
    """Verify margin occupancy, leveraged PnL amplification, and per-instrument margin_rates."""
    db_path, roll_start, end, c1, c2 = _margin_cu_db

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
        _, close_wide, open_wide, factor_wide = _read_continuous_wide(slot, "CU")

        # 1x notional (margin_rate=0.5, leverage=1.0 -> sufficient margin headroom across roll)
        r1 = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 10,
                    "init_cash": 100_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 0.5,
                    "leverage": 1.0,
                }
            },
            slot=slot,
            frequency="1d",
        )
        res1 = r1.run_backtest(
            factor_wide,
            close_wide,
            open_df=open_wide,
            rebalance_dates=[close_wide.index[1].to_pydatetime()],
        )
        r1.close()

        # 4x leveraged (margin_rate=0.20, leverage=4.0 -> 80% margin utilization)
        r4 = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 10,
                    "init_cash": 100_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 0.25,
                    "margin_rates": {"CU": 0.20},
                    "leverage": 4.0,
                }
            },
            slot=slot,
            frequency="1d",
        )
        res4 = r4.run_backtest(
            factor_wide,
            close_wide,
            open_df=open_wide,
            rebalance_dates=[close_wide.index[1].to_pydatetime()],
        )
        r4.close()
    finally:
        conn.close()

    assert res1["futures_execution"]["max_abs_lots"] == 100
    assert res4["futures_execution"]["max_abs_lots"] == 400
    # 1x return vs 4x return amplification on exact integer lots:
    pnl_1x = res1["portfolio"].value().iloc[-1] - 100_000.0
    pnl_4x = res4["portfolio"].value().iloc[-1] - 100_000.0
    assert pnl_4x == pytest.approx(4.0 * pnl_1x, rel=0, abs=1e-8)

    # Margin used at bar 1 (entry bar) on 400 lots @ close=102 * mult=10 * margin_rate=0.20 = 81,600.
    pf4 = res4["portfolio"]
    assert pf4.margin_used.iloc[1] == pytest.approx(400 * 102.0 * 10.0 * 0.20)
    assert pf4.margin_utilization.iloc[1] == pytest.approx(
        (400 * 102.0 * 10.0 * 0.20) / pf4.value().iloc[1]
    )


def test_insufficient_margin_clip_and_raise_and_maintenance_liquidation() -> None:
    """Verify clip vs raise on insufficient initial margin and maintenance margin liquidation."""
    dates = pd.bdate_range("2026-01-05", periods=4)
    # Price drops sharply on bar 1 from 100 -> 75 (-25%), then recovers on bar 2 -> 90.
    close_df = pd.DataFrame({"FUT": [100.0, 75.0, 90.0, 95.0]}, index=dates)
    open_df = pd.DataFrame({"FUT": [100.0, 100.0, 75.0, 90.0]}, index=dates)
    target_weights = pd.DataFrame({"FUT": [1.0, np.nan, np.nan, np.nan]}, index=dates)
    specs = {"FUT": InstrumentSpec("FUT", "futures", "CNY", lot_size=1, contract_multiplier=10.0)}

    # 1. Initial margin insufficient: margin_rate=0.80, leverage=2.0 -> req 160k > 100k.
    cfg_clip = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=0.80,
        leverage=2.0,
        insufficient_margin_policy="clip",
    )
    pf_clip, diag_clip = simulate_futures_contract_portfolio(
        target_weights=target_weights,
        price_aligned=close_df,
        open_aligned=open_df,
        use_open=True,
        slot=None,
        frequency="1d",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=cfg_clip,
        target_value_mode="target_weight",
        instrument_specs=specs,
    )
    # Max affordable lots = floor(100_000 / (100 * 10 * 0.8)) = 125 lots.
    assert diag_clip["margin_clipped_events"] == 1
    assert diag_clip["max_abs_lots"] == 125
    assert pf_clip.margin_utilization.iloc[0] <= 1.0 + 1e-9

    cfg_raise = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=0.80,
        leverage=2.0,
        insufficient_margin_policy="raise",
    )
    with pytest.raises(FuturesMarginError, match="Insufficient margin"):
        simulate_futures_contract_portfolio(
            target_weights=target_weights,
            price_aligned=close_df,
            open_aligned=open_df,
            use_open=True,
            slot=None,
            frequency="1d",
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg_raise,
            target_value_mode="target_weight",
            instrument_specs=specs,
        )

    # 2. Maintenance margin liquidation: margin_rate=0.20, leverage=4.0 (400 lots @ 100 = 400k notional).
    # Bar 1 close drops to 75 -> PnL = 400 * (75 - 100) * 10 = -100,000? Let's use -20% (close=80):
    # At close=80: equity = 100_000 - 80_000 = 20_000; maint_req @ 0.10 = 400 * 80 * 10 * 0.10 = 32_000 -> BREACH!
    close_drop = pd.DataFrame({"FUT": [100.0, 80.0, 95.0, 95.0]}, index=dates)
    open_drop = pd.DataFrame({"FUT": [100.0, 100.0, 80.0, 95.0]}, index=dates)

    cfg_liq = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=0.20,
        maintenance_margin_rate=0.10,
        leverage=4.0,
        liquidation_policy="liquidate",
    )
    pf_liq, diag_liq = simulate_futures_contract_portfolio(
        target_weights=target_weights,
        price_aligned=close_drop,
        open_aligned=open_drop,
        use_open=True,
        slot=None,
        frequency="1d",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=cfg_liq,
        target_value_mode="target_weight",
        instrument_specs=specs,
    )
    assert diag_liq["liquidation_count"] == 1
    assert pf_liq.lots_history.iloc[1, 0] == 0
    assert pf_liq.lots_history.iloc[2, 0] == 0
    # Equity frozen at 20,000 after liquidation (misses bar 2 rebound to 95).
    assert pf_liq.value().iloc[-1] == pytest.approx(20_000.0)

    # Record-only policy does not liquidate, so bar 2 rebound restores equity!
    cfg_rec = replace(cfg_liq, liquidation_policy="record")
    pf_rec, diag_rec = simulate_futures_contract_portfolio(
        target_weights=target_weights,
        price_aligned=close_drop,
        open_aligned=open_drop,
        use_open=True,
        slot=None,
        frequency="1d",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=cfg_rec,
        target_value_mode="target_weight",
        instrument_specs=specs,
    )
    assert diag_rec["liquidation_count"] == 1
    assert pf_rec.lots_history.iloc[2, 0] == 400
    assert pf_rec.value().iloc[-1] == pytest.approx(80_000.0)

    cfg_liq_raise = replace(cfg_liq, liquidation_policy="raise")
    with pytest.raises(FuturesMarginError, match="Maintenance margin breached"):
        simulate_futures_contract_portfolio(
            target_weights=target_weights,
            price_aligned=close_drop,
            open_aligned=open_drop,
            use_open=True,
            slot=None,
            frequency="1d",
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg_liq_raise,
            target_value_mode="target_weight",
            instrument_specs=specs,
        )


def test_config_validation_rejects_invalid_futures_execution_params() -> None:
    with pytest.raises(ValueError, match="execution_mode"):
        parse_futures_execution_config({"top_k_strategy": {"execution_mode": "unknown"}})
    with pytest.raises(ValueError, match="margin_rate"):
        parse_futures_execution_config({"top_k_strategy": {"margin_rate": 0.0}})
    with pytest.raises(ValueError, match="maintenance_margin_rate"):
        parse_futures_execution_config(
            {"top_k_strategy": {"margin_rate": 0.15, "maintenance_margin_rate": 0.20}}
        )
    with pytest.raises(ValueError, match="lot_rounding"):
        parse_futures_execution_config({"top_k_strategy": {"lot_rounding": "ceil"}})
    with pytest.raises(ValueError, match="insufficient_margin_policy"):
        parse_futures_execution_config({"top_k_strategy": {"insufficient_margin_policy": "ignore"}})
    with pytest.raises(ValueError, match="liquidation_policy"):
        parse_futures_execution_config({"top_k_strategy": {"liquidation_policy": "ignore"}})
    with pytest.raises(ValueError, match="missing_execution_bar_policy"):
        parse_futures_execution_config({"top_k_strategy": {"missing_execution_bar_policy": "fallback"}})
    with pytest.raises(ValueError, match="roll_close_fallback_policy"):
        parse_futures_execution_config({"top_k_strategy": {"roll_close_fallback_policy": "ignore"}})


def test_futures_contract_audit_artifacts_and_margin_basis(tmp_path: Path, _margin_cu_db) -> None:
    """Verify target_weight_basis='margin' and audit/return-series artifact generation."""
    db_path, roll_start, end, c1, c2 = _margin_cu_db
    diag_dir = tmp_path / "diag"
    ret_dir = tmp_path / "returns"

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
        _, close_wide, open_wide, factor_wide = _read_continuous_wide(slot, "CU")

        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 1,
                    "rebalance_freq": "daily",
                    "init_cash": 100_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 0.20,
                    "target_weight_basis": "margin",
                    "enable_portfolio_audit": True,
                }
            },
            slot=slot,
            frequency="1d",
            diagnostics_output_dir=str(diag_dir),
            return_series_output_dir=str(ret_dir),
            return_series_trial_id="fut_margin_trial",
        )
        res = runner.run_backtest(
            factor_wide,
            close_wide,
            open_df=open_wide,
            rebalance_freq="daily",
        )
        runner.close()
    finally:
        conn.close()

    assert "error" not in res, res
    # Bar 0 is flat (no T-1 factor); bar 1 enters 500 lots @ 100*10 with margin_rate=0.20.
    assert res["portfolio"].lots_history.iloc[0, 0] == 0
    assert res["portfolio"].lots_history.iloc[1, 0] == 500
    assert res["return_series_artifact"] is not None
    assert Path(res["return_series_artifact"]["path"]).exists()
    assert res["portfolio_audit_artifacts"] is not None
    assert Path(res["portfolio_audit_artifacts"]["orders_path"]).exists()
    assert res["execution_diagnostics"]["effective_execution_mode"] == "futures_contract"
    assert res["futures_execution"]["roll_count"] == 1


def test_roll_gap_invariance_10pct_vs_50pct_and_roll_sizing_match_notional(tmp_path: Path) -> None:
    """Equity curves for +10% vs +50% roll jump gaps are identical when post-roll increments match."""
    c1_opens = [100.0, 100.0, 102.0, 104.0, 106.0, 108.0, 110.0]
    c1_closes = [100.0, 101.0, 103.0, 105.0, 107.0, 109.0, 111.0]
    # C2 base=110 (+10%) vs C2 base=150 (+50%), identical +2/bar post-roll increments.
    c2_10_o = [104.0, 106.0, 108.0, 110.0, 112.0, 114.0, 116.0]
    c2_10_c = [105.0, 107.0, 109.0, 111.0, 113.0, 115.0, 117.0]
    c2_50_o = [p + 40.0 for p in c2_10_o]
    c2_50_c = [p + 40.0 for p in c2_10_c]

    equities: list[np.ndarray] = []
    for tag, c2_o, c2_c in [("10pct", c2_10_o, c2_10_c), ("50pct", c2_50_o, c2_50_c)]:
        db_path = tmp_path / f"futures_gap_{tag}.duckdb"
        roll_start, end, _, _ = _build_rolling_futures_db(
            db_path,
            point_value=10.0,
            c1_opens=c1_opens,
            c1_closes=c1_closes,
            c2_opens=c2_o,
            c2_closes=c2_c,
        )
        conn = duckdb.connect(str(db_path), read_only=True)
        try:
            slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
            _, close_wide, open_wide, factor_wide = _read_continuous_wide(slot, "CU")
            runner = VectorBTBacktestRunner(
                {
                    "top_k_strategy": {
                        "top_k": 1,
                        "score_source": "input_factor",
                        "holding_period": 10,
                        "init_cash": 100_000.0,
                        "execution_mode": "futures_contract",
                        "margin_rate": 0.5,
                        "roll_sizing": "same_lots",
                    }
                },
                slot=slot,
                frequency="1d",
            )
            res = runner.run_backtest(
                factor_wide,
                close_wide,
                open_df=open_wide,
                rebalance_dates=[close_wide.index[1].to_pydatetime()],
            )
            runner.close()
            assert "error" not in res, res
            equities.append(res["portfolio"].value().to_numpy(dtype=float))
        finally:
            conn.close()

    np.testing.assert_allclose(equities[0], equities[1], rtol=0.0, atol=1e-8)

    # Also verify roll_sizing="match_notional" rescales lots across the jump gap.
    db_path = tmp_path / "futures_gap_50pct.duckdb"
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
        _, close_wide, open_wide, factor_wide = _read_continuous_wide(slot, "CU")
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 10,
                    "init_cash": 100_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 1.0,
                    "roll_sizing": "match_notional",
                }
            },
            slot=slot,
            frequency="1d",
        )
        res = runner.run_backtest(
            factor_wide,
            close_wide,
            open_df=open_wide,
            rebalance_dates=[close_wide.index[1].to_pydatetime()],
        )
        runner.close()
        assert "error" not in res, res
        roll_evt = res["futures_execution"]["roll_events"][0]
        # Entry on bar 1 @ 102.0 -> 98 lots; at roll (bar 3), C1 @ 106.0 = 103,880 notional;
        # C2 @ 152.0 -> floor(103,880 / 1,520) = 68 lots.
        assert roll_evt["closed_lots"] == 98
        assert roll_evt["opened_lots"] == 68
    finally:
        conn.close()


def test_missing_execution_bar_never_falls_back_to_adjusted_prices() -> None:
    """Missing concrete execution bar must fail fast by default and hold at last real price when configured."""
    dates = pd.bdate_range("2026-01-05", periods=4)
    utc_dates = pd.DatetimeIndex(dates).tz_localize("UTC")
    # Signal/aligned prices are ratio_back-adjusted (~109.7) while physical C1 is 100 -> 101 -> 102 -> 103.
    adj_close = pd.DataFrame({"CU": [109.7, 110.797, 111.894, 112.991]}, index=dates)
    adj_open = adj_close.copy()

    class _MockCalendar:
        @property
        def calendar_hash(self) -> str:
            return "mock_cal"

        def sessions(self, start=None, end=None):
            return dates

        def session_at(self, ts_utc, view="ETH", *, frequency=None):
            return None

        def bar_grid(self, freq: str, start: str, end: str) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "session_id": [d.strftime("%Y-%m-%d") for d in dates],
                    "timestamp_utc": utc_dates,
                }
            )

    class _MockUniverse:
        def resolve_universe(self, universe_id: str, *, as_of_utc):
            return ("CU2603.SHFE",)

        def resolve_active_contract(self, instrument_id: str, *, as_of_utc) -> str:
            return "CU2603.SHFE"

        def instrument_spec(self, contract_id: str) -> InstrumentSpec:
            return InstrumentSpec(
                contract_id, "futures", "CNY", lot_size=1, contract_multiplier=1.0
            )

    class _MissingBarFeed:
        def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc) -> pd.DataFrame:
            return pd.DataFrame()

        def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc) -> pd.DataFrame:
            rows = []
            # Drop bar 1 (2026-01-06) completely from execution feed!
            for idx, (d, utc_ts, px) in enumerate(zip(dates, utc_dates, [100.0, 101.0, 102.0, 103.0])):
                if idx == 1:
                    continue
                rows.append(
                    {
                        "timestamp_utc": utc_ts,
                        "session_id": d.strftime("%Y-%m-%d"),
                        "instrument_id": "CU",
                        "concrete_instrument_id": "CU2603.SHFE",
                        "open": px,
                        "close": px,
                    }
                )
            return pd.DataFrame(rows)

    class _MockAux:
        def read_aux_features(self, grid, *, features):
            return pd.DataFrame()

    class _MockMicro:
        @property
        def execution_profile(self) -> ExecutionProfile:
            return ExecutionProfile(
                entry_price_field="close",
                exit_price_field="close",
                min_entry_offset_bars=1,
                exit_adjustment=0,
                return_unit="decimal",
                gap_rule="endpoints_only",
                boundary_policy="same_session",
                allow_short=True,
            )

        def tradability_mask(self, grid, *, instrument_id: str) -> pd.Series:
            return pd.Series(True, index=grid.index, dtype=bool)

    mock_slot = MarketSlot(
        slot_id="cn_futures",
        calendar=_MockCalendar(),
        universe=_MockUniverse(),
        bar_feed=_MissingBarFeed(),
        aux_features=_MockAux(),
        microstructure=_MockMicro(),
    )

    hold_weights = pd.DataFrame({"CU": [1.0, np.nan, np.nan, np.nan]}, index=dates)
    rebal_weights = pd.DataFrame({"CU": [1.0, 0.5, np.nan, np.nan]}, index=dates)

    # 1. Default policy="raise" fails fast instead of falling back to adjusted price_aligned.
    cfg_raise = FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=1.0)
    for w_df in (hold_weights, rebal_weights):
        with pytest.raises(FuturesExecutionError, match=r"Missing physical execution bar.*CU"):
            simulate_futures_contract_portfolio(
                target_weights=w_df,
                price_aligned=adj_close,
                open_aligned=adj_open,
                use_open=False,
                slot=mock_slot,
                frequency="1d",
                init_cash=10_000.0,
                buy_cost_rate=0.0,
                sell_cost_rate=0.0,
                slippage=0.0,
                config=cfg_raise,
                target_value_mode="target_weight",
            )

    # 2. Explicit policy="hold" does not trade and marks to last real price (no fake +882/+441 PnL).
    cfg_hold = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=1.0,
        missing_execution_bar_policy="hold",
    )
    for w_df in (hold_weights, rebal_weights):
        pf, diag = simulate_futures_contract_portfolio(
            target_weights=w_df,
            price_aligned=adj_close,
            open_aligned=adj_open,
            use_open=False,
            slot=mock_slot,
            frequency="1d",
            init_cash=10_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg_hold,
            target_value_mode="target_weight",
        )
        np.testing.assert_allclose(
            pf.value().to_numpy(dtype=float),
            [10_000.0, 10_000.0, 10_200.0, 10_300.0],
            rtol=0.0,
            atol=1e-8,
        )
        assert list(pf.lots_history["CU"]) == [100, 100, 100, 100]
        assert diag["missing_execution_bar_count"] == 1


def test_missing_roll_close_bar_fails_fast_by_default_and_allows_explicit_last_close(
    _default_cu_db,
) -> None:
    """Missing C_old bar at roll must fail fast by default instead of silently using prev close."""
    db_path, roll_start, end, c1, c2 = _default_cu_db

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        base_slot = build_cn_futures_slot(conn, product_root="CU", start=roll_start, end=end)
        _, close_wide, open_wide, factor_wide = _read_continuous_wide(base_slot, "CU")

        class _MissingOldRollBarFeed:
            def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
                return base_slot.bar_feed.read_signal_bars(
                    instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
                )

            def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
                if list(instruments) == [c1]:
                    raise RuntimeError(f"Missing roll exit bar for {c1}")
                return base_slot.bar_feed.read_execution_bars(
                    instruments, frequency, start_utc=start_utc, end_utc=end_utc
                )

        wrapped_slot = replace(base_slot, bar_feed=_MissingOldRollBarFeed())

        runner_raise = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 10,
                    "init_cash": 100_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 0.5,
                }
            },
            slot=wrapped_slot,
            frequency="1d",
        )
        with pytest.raises(FuturesExecutionError, match=r"Missing physical roll exit bar.*CU"):
            runner_raise.run_backtest(
                factor_wide,
                close_wide,
                open_df=open_wide,
                rebalance_dates=[close_wide.index[1].to_pydatetime()],
            )
        runner_raise.close()

        runner_fallback = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 10,
                    "init_cash": 100_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 0.5,
                    "roll_close_fallback_policy": "last_close",
                }
            },
            slot=wrapped_slot,
            frequency="1d",
        )
        res = runner_fallback.run_backtest(
            factor_wide,
            close_wide,
            open_df=open_wide,
            rebalance_dates=[close_wide.index[1].to_pydatetime()],
        )
        runner_fallback.close()
        assert "error" not in res, res
        assert res["futures_execution"]["roll_close_fallback_count"] == 1
        assert res["futures_execution"]["roll_events"][0]["close_price_fallback"] is True
    finally:
        conn.close()


@pytest.mark.parametrize("kind", ["noop", "no_signal"])
@pytest.mark.parametrize("roll_sizing", ["same_lots", "match_notional"])
def test_p1_06_roll_noop_and_no_signal_carry_lots_and_nav_conservation(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    roll_sizing: str,
) -> None:
    """C1/C2: Non-rebalance noop and no_signal bars must both carry rolled_from to C_new."""
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot

    dates = pd.bdate_range("2026-01-05", periods=5)
    open_p = {"A": [100.0, 100.0, 200.0, 200.0, 200.0]}
    close_p = {"A": [100.0, 100.0, 210.0, 210.0, 210.0]}
    cmap = {(0, "A"): "A_C1", (1, "A"): "A_C1", (2, "A"): "A_C2", (3, "A"): "A_C2", (4, "A"): "A_C2"}
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0) for k in ("A", "A_C1", "A_C2")}
    slot = _make_contract_priced_mock_slot(
        dates=dates, instruments=["A"], open_panel=open_p, close_panel=close_p,
        contract_open_panel={"A_C1": [100.0] * 5, "A_C2": [200.0] * 5},
        contract_close_panel={"A_C1": [100.0] * 5, "A_C2": [210.0] * 5},
        contract_map=cmap, specs=specs, allow_short=False, commission_bps=10.0,
    )
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {
            "top_k": 1, "score_source": "input_factor", "holding_period": 1, "init_cash": 100_000.0,
            "execution_mode": "futures_contract", "margin_rate": 0.25, "roll_sizing": roll_sizing,
            "allow_short": False, "cost_rate": 0.001, "buy_cost_rate": 0.001, "sell_cost_rate": 0.001, "slippage": 0.0,
        }},
        slot=slot, frequency="1d",
    )
    rebal = [dates[1].to_pydatetime()]
    if kind == "no_signal":
        rebal.append(dates[2].to_pydatetime())
        from utils.execution_schedule import ExecutionScheduler

        orig_sig_ts = ExecutionScheduler.signal_timestamp_for_position
        monkeypatch.setattr(
            ExecutionScheduler, "signal_timestamp_for_position",
            lambda self, all_dates, pos: None if pos == 2 else orig_sig_ts(self, all_dates, pos),
        )
    res = runner.run_backtest(pd.DataFrame({"A": [1.0] * 5}, index=dates), pd.DataFrame(close_p, index=dates), open_df=pd.DataFrame(open_p, index=dates), rebalance_dates=rebal)
    runner.close()
    assert "error" not in res, res
    pf, diag = res["portfolio"], res["futures_execution"]
    expected_new_lots = 1000 if roll_sizing == "same_lots" else 500
    assert pf.lots_history.loc[dates[1], "A"] == 1000
    assert pf.lots_history.loc[dates[2], "A"] == expected_new_lots
    assert diag["roll_count"] == 1
    assert diag["roll_events"][0]["closed_lots"] == 1000
    assert diag["roll_events"][0]["opened_lots"] == expected_new_lots
    expected_eq_bar2 = 100_000.0 - 100.0 - 100.0 - expected_new_lots * 200.0 * 0.001 + expected_new_lots * 10.0
    assert pf.value().loc[dates[2]] == pytest.approx(expected_eq_bar2, abs=1e-6)
    assert pf.margin_used.loc[dates[2]] == pytest.approx(expected_new_lots * 210.0 * 0.25, abs=1e-6)


@pytest.mark.parametrize(
    "fault_mode",
    ["missing_c_new_bar", "untradable_c_new", "margin_clip", "margin_clip_to_zero", "pending_roll_c_old_blocked"],
)
def test_p1_06_roll_fault_injection_open_blocked_margin_clip_and_pending_roll(
    monkeypatch: pytest.MonkeyPatch,
    fault_mode: str,
) -> None:
    """C7/C8: Missing/untradable/clip-to-zero C_new records open_blocked; margin clip & deferred roll preserve invariants."""
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot

    dates = pd.bdate_range("2026-01-05", periods=5)
    c2_px = 300_000.0 if fault_mode == "margin_clip_to_zero" else 200.0
    c2_open, c2_close = [c2_px] * 5, [c2_px] * 5
    a_open, a_close = [100.0, 100.0, c2_px, c2_px, c2_px], [100.0, 100.0, c2_px, c2_px, c2_px]
    if fault_mode == "missing_c_new_bar":
        c2_open[2] = c2_close[2] = a_open[2] = a_close[2] = float("nan")
    c1_open = [100.0, 100.0, 75.0 if fault_mode == "margin_clip" else 100.0, 100.0, 100.0]
    cmap = {(0, "A"): "A_C1", (1, "A"): "A_C1", (2, "A"): "A_C2", (3, "A"): "A_C2", (4, "A"): "A_C2"}
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0) for k in ("A", "A_C1", "A_C2")}
    roll_day = dates[2].strftime("%Y-%m-%d")

    def _mask_fn(grid: pd.DataFrame, instrument_id: str) -> pd.Series:
        is_roll = grid["session_id"].astype(str) == roll_day
        if fault_mode == "untradable_c_new" and instrument_id == "A_C2" and "side" in grid.columns:
            return ~(is_roll & (grid["side"] == "buy"))
        if fault_mode == "pending_roll_c_old_blocked" and instrument_id == "A_C1":
            return ~is_roll
        return pd.Series(True, index=grid.index, dtype=bool)

    slot = _make_contract_priced_mock_slot(
        dates=dates, instruments=["A"], open_panel={"A": a_open}, close_panel={"A": a_close},
        contract_open_panel={"A_C1": c1_open, "A_C2": c2_open},
        contract_close_panel={"A_C1": list(c1_open), "A_C2": c2_close},
        contract_map=cmap, tradability_fn=_mask_fn, specs=specs, allow_short=False,
    )
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {
            "top_k": 1, "score_source": "input_factor", "holding_period": 1, "init_cash": 100_000.0,
            "execution_mode": "futures_contract", "margin_rate": 0.5, "roll_sizing": "same_lots",
            "missing_execution_bar_policy": "hold", "insufficient_margin_policy": "clip", "allow_short": False,
        }},
        slot=slot, frequency="1d",
    )
    rebal = [dates[1].to_pydatetime()]
    if fault_mode == "margin_clip_to_zero":
        rebal.append(dates[2].to_pydatetime())
        from utils.execution_schedule import ExecutionScheduler

        orig_sig = ExecutionScheduler.signal_timestamp_for_position
        monkeypatch.setattr(
            ExecutionScheduler, "signal_timestamp_for_position",
            lambda self, all_dates, pos: None if pos == 2 else orig_sig(self, all_dates, pos),
        )
    res = runner.run_backtest(pd.DataFrame({"A": [1.0] * 5}, index=dates), pd.DataFrame({"A": a_close}, index=dates), open_df=pd.DataFrame({"A": a_open}, index=dates), rebalance_dates=rebal)
    runner.close()
    assert "error" not in res, res
    pf, diag = res["portfolio"], res["futures_execution"]
    if fault_mode in ("missing_c_new_bar", "untradable_c_new", "margin_clip_to_zero"):
        assert diag["roll_count"] == 1 and diag["roll_open_blocked_count"] == 1
        assert diag["roll_events"][0]["open_blocked"] is True and diag["roll_events"][0]["opened_lots"] == 0
        assert pf.lots_history.loc[dates[2], "A"] == 0 and pf.margin_used.loc[dates[2]] == pytest.approx(0.0)
        assert any(e["order_type"] == "ROLL_OPEN" for e in diag["blocked_order_events"])
        if fault_mode == "margin_clip_to_zero":
            assert diag["margin_clipped_events"] == 1
            assert diag["roll_events"][0]["open_block_reason"] == "insufficient_margin"
            assert pf.value().loc[dates[2]] == pytest.approx(100_000.0)
    elif fault_mode == "margin_clip":
        assert diag["margin_clipped_events"] >= 1 and pf.lots_history.loc[dates[2], "A"] == 750
        assert pf.value().loc[dates[2]] == pytest.approx(75_000.0)
        assert pf.margin_used.loc[dates[2]] == pytest.approx(75_000.0) and pf.margin_utilization.loc[dates[2]] <= 1.0 + 1e-9
    else:
        assert diag["roll_deferred_count"] == 1 and diag["roll_count"] == 1
        assert pf.lots_history.loc[dates[2], "A"] == 1000
        assert pd.Timestamp(diag["roll_events"][0]["timestamp"]) == dates[3]
        assert diag["roll_events"][0]["opened_lots"] == 1000 and pf.value().loc[dates[3]] == pytest.approx(100_000.0)


@pytest.mark.parametrize(
    ("branch_mode", "scenario", "expect_blocked"),
    [
        ("branch_topk", "single_keep", True),
        ("branch_topk", "multi_keep", True),
        ("branch_topk", "multi_topk2_budget", True),
        ("branch_topk", "multi_exit", False),
        ("branch_overlay", "single_keep", True),
        ("branch_overlay", "multi_keep", True),
        ("branch_long_short", "single_keep", True),
        ("branch_long_short", "multi_keep", True),
    ],
)
def test_p1_06_roll_day_rebalance_hold_preserves_top_rank_and_blocks_c_new(
    branch_mode: str,
    scenario: str,
    expect_blocked: bool,
) -> None:
    """R1/R2 (CB-1 / ): side='hold' on rolled_from keeps top rank in ranked instead of fabricating an exit."""
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot

    dates = pd.bdate_range("2026-01-05", periods=4)
    roll_day = dates[2].strftime("%Y-%m-%d")
    multi = scenario != "single_keep"
    insts = ["A", "B", "C"] if scenario == "multi_topk2_budget" else (["A", "B"] if multi else ["A"])
    open_p = {k: [100.0] * 4 for k in insts}
    cmap = {(i, "A"): ("A_C2" if i >= 2 else "A_C1") for i in range(4)}
    for k in insts:
        if k != "A":
            cmap |= {(i, k): f"{k}_C1" for i in range(4)}
    c_open = {"A_C1": [100.0] * 4, "A_C2": [100.0] * 4} | {f"{k}_C1": [100.0] * 4 for k in insts if k != "A"}
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0) for k in set(insts) | set(c_open)}
    slot = _make_contract_priced_mock_slot(
        dates=dates,
        instruments=insts,
        open_panel=open_p,
        close_panel=dict(open_p),
        contract_open_panel=c_open,
        contract_close_panel=dict(c_open),
        contract_map=cmap,
        specs=specs,
        allow_short=(branch_mode == "branch_long_short"),
        tradability_fn=lambda g, iid: (g["session_id"].astype(str) != roll_day) if iid == "A_C2" else pd.Series(True, index=g.index, dtype=bool),
    )
    strat = {
        "top_k": 2 if scenario == "multi_topk2_budget" else 1,
        "score_source": "input_factor",
        "holding_period": 1,
        "init_cash": 100_000.0,
        "execution_mode": "futures_contract",
        "margin_rate": 0.5,
        "allow_short": (branch_mode == "branch_long_short"),
    }
    if branch_mode == "branch_overlay":
        strat["partial_rebalance"] = {"enabled": True, "trade_rate": 1.0, "min_weight": 0.01}
    if scenario == "multi_exit":
        # T-1 signal at dates[1] reverses A below B on dates[2].
        scores = pd.DataFrame({"A": [10.0, 1.0, 1.0, 1.0], "B": [1.0, 10.0, 10.0, 10.0]}, index=dates)
    elif scenario == "multi_topk2_budget":
        scores = pd.DataFrame({"A": [10.0] * 4, "B": [5.0] * 4, "C": [1.0] * 4}, index=dates)
    elif multi:
        scores = pd.DataFrame({"A": [10.0] * 4, "B": [1.0] * 4}, index=dates)
    else:
        scores = pd.DataFrame({"A": [10.0] * 4}, index=dates)

    runner = VectorBTBacktestRunner({"top_k_strategy": strat}, slot=slot, frequency="1d")
    res = runner.run_backtest(
        scores,
        pd.DataFrame(open_p, index=dates),
        open_df=pd.DataFrame(open_p, index=dates),
        rebalance_dates=[dates[1].to_pydatetime(), dates[2].to_pydatetime()],
    )
    runner.close()
    assert "error" not in res, res
    pf, diag = res["portfolio"], res["futures_execution"]
    lots_bar2 = pf.lots_history.iloc[2].to_dict()
    assert pf.value().iloc[2] == pytest.approx(100_000.0)
    assert diag["roll_count"] == 1
    if expect_blocked:
        assert lots_bar2["A"] == 0
        assert diag["roll_events"][0]["open_blocked"] is True
        assert diag["roll_events"][0]["open_block_reason"] == "tradability_mask_blocked"
        assert diag["roll_open_blocked_count"] == 1
        assert any(e["order_type"] == "ROLL_OPEN" and e["reason"] == "tradability_mask_blocked" for e in diag["blocked_order_events"])
        if scenario == "multi_keep" and branch_mode != "branch_long_short":
            assert lots_bar2["B"] == 0
        elif scenario == "multi_topk2_budget":
            # A reserves its Top-K carry slot/budget instead of letting B grab all 1000 lots.
            assert lots_bar2["B"] == 500 and lots_bar2["C"] == 0
    else:
        assert lots_bar2["A"] == 0 and lots_bar2["B"] == 1000
        assert diag["roll_events"][0]["open_blocked"] is False
        assert diag["roll_open_blocked_count"] == 0
        assert diag["blocked_order_events"] == []


@pytest.mark.parametrize(
    ("driver_mode", "roll_sizing", "c_new_mode", "expect_open_blocked", "expected_reason", "expect_floored"),
    [
        ("no_signal", "same_lots", "missing_c_new", True, "missing_execution_price", 0),
        ("matrix_nan", "same_lots", "missing_c_new", True, "missing_execution_price", 0),
        ("matrix_nan", "same_lots", "sell_blocked_missing_c_new", True, "missing_execution_price", 0),
        ("matrix_nan", "same_lots", "untradable_c_new", True, "tradability_mask_blocked", 0),
        ("matrix_nan", "same_lots", "valid_c_new", False, None, 1),
        ("no_signal", "match_notional", "valid_high_px", False, None, 1),
        ("matrix_zero_exit", "same_lots", "missing_c_new", False, None, 0),
        ("matrix_flip_short", "same_lots", "sell_blocked_c_new", True, "tradability_mask_blocked", 0),
        ("matrix_flip_short", "same_lots", "buy_blocked_c_new", False, None, 1),
        ("matrix_flip_short", "same_lots", "buy_blocked_missing_c_new", True, "missing_execution_price", 0),
        ("matrix_flip_short", "same_lots", "sell_blocked_missing_c_new", True, "tradability_mask_blocked", 0),
        ("matrix_flip_short_disallowed", "same_lots", "sell_blocked_missing_c_new", False, None, 0),
        ("policy_overlay_flip_short", "same_lots", "buy_blocked_missing_c_new", True, "missing_execution_price", 0),
        ("policy_overlay_flip_short_disallowed", "same_lots", "sell_blocked_missing_c_new", False, None, 0),
        ("policy_overlay_nan_allow_short", "same_lots", "sell_blocked_missing_c_new", True, "missing_execution_price", 0),
        ("policy_overlay_nan_no_short", "same_lots", "sell_blocked_missing_c_new", True, "missing_execution_price", 0),
        ("policy_weights_nan_allow_short", "same_lots", "sell_blocked_missing_c_new", True, "missing_execution_price", 0),
        ("policy_weights_nan_no_short", "same_lots", "sell_blocked_missing_c_new", True, "missing_execution_price", 0),
    ],
)
def test_p1_06_roll_carry_zero_lots_distinguishes_blocked_from_floored(
    monkeypatch: pytest.MonkeyPatch,
    driver_mode: str,
    roll_sizing: str,
    c_new_mode: str,
    expect_open_blocked: bool,
    expected_reason: str | None,
    expect_floored: int,
) -> None:
    """R3/R4 (CB-2 / / ): Distinguish blocked C_new (incl. missing-bar flip) from floored-to-zero and exit."""
    from types import SimpleNamespace
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot
    from factor_synthesis.vectorbt_adapter.portfolio_policy import BarPolicyDecision

    dates = pd.bdate_range("2026-01-05", periods=4)
    roll_day = dates[2].strftime("%Y-%m-%d")
    is_missing_c_new = c_new_mode in (
        "missing_c_new",
        "sell_blocked_missing_c_new",
        "buy_blocked_missing_c_new",
    )
    c2_px = 1_000_000.0 if c_new_mode == "valid_high_px" else 100.0
    a_px = [100.0, 100.0, float("nan") if is_missing_c_new else c2_px, c2_px]
    c2_arr = [100.0, 100.0, float("nan") if is_missing_c_new else c2_px, c2_px]
    new_lot_size = 1 if c_new_mode == "valid_high_px" else 1000
    cmap = {(i, "A"): ("A_C2" if i >= 2 else "A_C1") for i in range(4)}
    specs = {
        "A": InstrumentSpec("A", "futures", "CNY", lot_size=1, contract_multiplier=1.0),
        "A_C1": InstrumentSpec("A_C1", "futures", "CNY", lot_size=1, contract_multiplier=1.0),
        "A_C2": InstrumentSpec("A_C2", "futures", "CNY", lot_size=new_lot_size, contract_multiplier=1.0),
    }

    def _mask_fn(g: pd.DataFrame, iid: str) -> pd.Series:
        if iid != "A_C2":
            return pd.Series(True, index=g.index, dtype=bool)
        if c_new_mode == "untradable_c_new":
            return g["session_id"].astype(str) != roll_day
        if c_new_mode in ("sell_blocked_c_new", "sell_blocked_missing_c_new") and "side" in g.columns:
            return g["side"] != "sell"
        if c_new_mode in ("buy_blocked_c_new", "buy_blocked_missing_c_new") and "side" in g.columns:
            return g["side"] != "buy"
        return pd.Series(True, index=g.index, dtype=bool)

    masked_modes = (
        "untradable_c_new",
        "sell_blocked_c_new",
        "buy_blocked_c_new",
        "sell_blocked_missing_c_new",
        "buy_blocked_missing_c_new",
    )
    allow_short = driver_mode in (
        "matrix_flip_short",
        "policy_overlay_flip_short",
        "policy_overlay_nan_allow_short",
        "policy_weights_nan_allow_short",
    )
    is_policy_driver = driver_mode.startswith("policy_")
    is_flip_family = is_policy_driver or driver_mode in (
        "matrix_flip_short",
        "matrix_flip_short_disallowed",
    )
    init_cash = 100_000.0 if is_flip_family else 50_000.0
    slot = _make_contract_priced_mock_slot(
        dates=dates,
        instruments=["A"],
        open_panel={"A": a_px},
        close_panel={"A": a_px},
        contract_open_panel={"A_C1": [100.0] * 4, "A_C2": c2_arr},
        contract_close_panel={"A_C1": [100.0] * 4, "A_C2": c2_arr},
        contract_map=cmap,
        specs=specs,
        allow_short=allow_short,
        tradability_fn=_mask_fn if c_new_mode in masked_modes else None,
    )
    if driver_mode == "no_signal":
        from utils.execution_schedule import ExecutionScheduler

        orig_sig_ts = ExecutionScheduler.signal_timestamp_for_position
        monkeypatch.setattr(
            ExecutionScheduler,
            "signal_timestamp_for_position",
            lambda self, all_dates, pos: None if pos == 2 else orig_sig_ts(self, all_dates, pos),
        )
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 1,
                    "init_cash": init_cash,
                    "execution_mode": "futures_contract",
                    "margin_rate": 1.0,
                    "roll_sizing": roll_sizing,
                    "missing_execution_bar_policy": "hold",
                    "allow_short": False,
                }
            },
            slot=slot,
            frequency="1d",
        )
        res = runner.run_backtest(
            pd.DataFrame({"A": [1.0] * 4}, index=dates),
            pd.DataFrame({"A": a_px}, index=dates),
            open_df=pd.DataFrame({"A": a_px}, index=dates),
            rebalance_dates=[dates[1].to_pydatetime(), dates[2].to_pydatetime()],
        )
        runner.close()
        assert "error" not in res, res
        pf, diag = res["portfolio"], res["futures_execution"]
    elif is_policy_driver:
        p_df = pd.DataFrame({"A": a_px}, index=dates)
        use_direct = not driver_mode.startswith("policy_weights_")
        bar2_val = (
            float("nan")
            if driver_mode.startswith(("policy_overlay_nan_", "policy_weights_nan_"))
            else -50_000.0
        )
        bar2_weight = (
            float("nan")
            if driver_mode.startswith(("policy_overlay_nan_", "policy_weights_nan_"))
            else -0.5
        )

        class _OverlayFlipStub:
            runner = SimpleNamespace(_alignment_writer=None, strict_max_actual_holdings=False)

            def evaluate_bar(self, *, ctx, date, account, exposure_by_date):
                idx = list(dates).index(date)
                if idx == 0:
                    return BarPolicyDecision(
                        kind="branch_overlay" if use_direct else "branch_long_short",
                        date=date,
                        date_normalized=date,
                        date_str=date.strftime("%Y-%m-%d"),
                        is_rebalance=True,
                        is_skip=False,
                        target_values={"A": 50_000.0} if use_direct else {},
                        target_weights={"A": 0.5},
                        use_direct_notional_targets=use_direct,
                    )
                if idx == 2:
                    return BarPolicyDecision(
                        kind="branch_overlay" if use_direct else "branch_long_short",
                        date=date,
                        date_normalized=date,
                        date_str=date.strftime("%Y-%m-%d"),
                        is_rebalance=True,
                        is_skip=False,
                        target_values={"A": bar2_val} if use_direct else {},
                        target_weights={"A": bar2_weight} if not use_direct else {},
                        use_direct_notional_targets=use_direct,
                    )
                return BarPolicyDecision(
                    kind="noop",
                    date=date,
                    date_normalized=date,
                    date_str=date.strftime("%Y-%m-%d"),
                    is_rebalance=False,
                    is_skip=False,
                )

        policy_ctx = SimpleNamespace(
            instruments=["A"],
            norm_bar_fn=lambda x: x,
            rebalance_set={dates[0], dates[2]},
            skip_liquidation_bars=set(),
            capture_decisions=False,
        )
        pf, diag = simulate_futures_contract_portfolio(
            target_weights=None,
            price_aligned=p_df,
            open_aligned=p_df,
            use_open=True,
            slot=slot,
            frequency="1d",
            init_cash=init_cash,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=FuturesExecutionConfig(
                execution_mode="futures_contract",
                margin_rate=1.0,
                roll_sizing=roll_sizing,
                missing_execution_bar_policy="hold",
            ),
            allow_short=allow_short,
            policy=_OverlayFlipStub(),
            policy_ctx=policy_ctx,
        )
    else:
        if driver_mode == "matrix_zero_exit":
            w0, w2 = 1.0, 0.0
        elif driver_mode in ("matrix_flip_short", "matrix_flip_short_disallowed"):
            w0, w2 = 0.5, -0.5
        else:
            w0, w2 = 1.0, float("nan")
        w_df = pd.DataFrame({"A": [w0, float("nan"), w2, float("nan")]}, index=dates)
        p_df = pd.DataFrame({"A": a_px}, index=dates)
        pf, diag = simulate_futures_contract_portfolio(
            target_weights=w_df,
            price_aligned=p_df,
            open_aligned=p_df,
            use_open=True,
            slot=slot,
            frequency="1d",
            init_cash=init_cash,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=FuturesExecutionConfig(
                execution_mode="futures_contract",
                margin_rate=1.0,
                roll_sizing=roll_sizing,
                missing_execution_bar_policy="hold",
            ),
            allow_short=allow_short,
        )

    assert pf.lots_history.loc[dates[2], "A"] == 0
    if is_flip_family:
        assert list(pf.lots_history["A"]) == [500, 500, 0, 0]
    assert pf.margin_used.loc[dates[2]] == pytest.approx(0.0)
    assert pf.value().loc[dates[2]] == pytest.approx(init_cash)
    assert diag["roll_count"] == 1
    assert diag["roll_events"][0]["opened_lots"] == 0
    assert diag["roll_events"][0]["open_blocked"] is expect_open_blocked
    assert diag["roll_events"][0]["open_block_reason"] == expected_reason
    assert diag["roll_open_blocked_count"] == (1 if expect_open_blocked else 0)
    assert diag["lot_floored_to_zero_events"] == expect_floored
    if expect_open_blocked:
        expected_side = (
            "sell" if driver_mode in ("matrix_flip_short", "policy_overlay_flip_short") else "buy"
        )
        assert [
            (e["order_type"], e["side"], e["reason"]) for e in diag["blocked_order_events"]
        ] == [("ROLL_OPEN", expected_side, expected_reason)]
    else:
        assert not any(e["order_type"] == "ROLL_OPEN" for e in diag["blocked_order_events"])


def _build_policy_roll_fixture(
    *,
    px_c2: float,
    lot_size_c2: int,
    block_side: str,
    allow_short: bool,
    reverse_scores: bool = True,
):
    """Build deterministic 2-instrument roll fixtures for real run_backtest() policy probes."""
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot

    dates = pd.bdate_range("2026-01-05", periods=5)
    panels = {"A": [100.0, 100.0, 100.0, px_c2, 100.0], "B": [100.0] * 5}
    contract_panels = {"A_C1": [100.0] * 5, "A_C2": panels["A"], "B_C1": [100.0] * 5}
    specs = {
        k: InstrumentSpec(
            k,
            "futures",
            "CNY",
            lot_size=lot_size_c2 if k == "A_C2" else 1,
            contract_multiplier=1.0,
        )
        for k in ("A", "A_C1", "A_C2", "B", "B_C1")
    }
    cmap = {(i, "A"): ("A_C1" if i < 3 else "A_C2") for i in range(5)} | {
        (i, "B"): "B_C1" for i in range(5)
    }

    def _mask(g: pd.DataFrame, iid: str) -> pd.Series:
        if iid == "A_C2" and "side" in g.columns:
            return g["side"] != block_side
        return pd.Series(True, index=g.index, dtype=bool)

    slot = _make_contract_priced_mock_slot(
        dates=dates,
        instruments=["A", "B"],
        open_panel=panels,
        close_panel=panels,
        contract_open_panel=contract_panels,
        contract_close_panel=contract_panels,
        contract_map=cmap,
        specs=specs,
        allow_short=allow_short,
        tradability_fn=_mask,
    )
    scores = (
        pd.DataFrame({"A": [2.0, 2.0, 1.0, 1.0, 1.0], "B": [1.0, 1.0, 2.0, 2.0, 2.0]}, index=dates)
        if reverse_scores
        else pd.DataFrame({"A": [1.0, 1.0, 2.0, 2.0, 2.0], "B": [2.0, 2.0, 1.0, 1.0, 1.0]}, index=dates)
    )
    return dates, slot, scores, pd.DataFrame(panels, index=dates)


@pytest.mark.parametrize(
    ("branch_mode", "pretrade_fixed"),
    [
        ("branch_long_short", True),
        ("branch_overlay", True),
        ("branch_overlay", False),
    ],
)
@pytest.mark.parametrize(
    ("missing_c2", "block_side", "lot_size_c2", "expected_reason"),
    [
        (True, "buy", 1000, "missing_execution_price"),
        (True, "sell", 1000, "tradability_mask_blocked"),
        (False, "sell", 1000, "tradability_mask_blocked"),
        (False, "sell", 1, "tradability_mask_blocked"),
    ],
)
def test_p1_06_policy_roll_flip_blocked_direction_preserved_via_run_backtest(
    branch_mode: str,
    pretrade_fixed: bool,
    missing_c2: bool,
    block_side: str,
    lot_size_c2: int,
    expected_reason: str,
) -> None:
    """CB-1: Real policy roll flip preserves blocked target direction instead of carrying old side."""
    dates, slot, scores, price_df = _build_policy_roll_fixture(
        px_c2=float("nan") if missing_c2 else 100.0,
        lot_size_c2=lot_size_c2,
        block_side=block_side,
        allow_short=True,
        reverse_scores=True,
    )
    strat: dict[str, object] = {
        "top_k": 1,
        "score_source": "input_factor",
        "holding_period": 1,
        "init_cash": 100_000.0,
        "cost_rate": 0.0,
        "slippage": 0.0,
        "execution_mode": "futures_contract",
        "margin_rate": 1.0,
        "allow_short": True,
        "roll_sizing": "same_lots",
        "missing_execution_bar_policy": "hold",
        "pretrade_fixed_targets": pretrade_fixed,
    }
    if branch_mode == "branch_overlay":
        strat["weighting"] = {"method": "equal", "max_weight": 0.6}

    runner = VectorBTBacktestRunner({"top_k_strategy": strat}, slot=slot, frequency="1d")
    res = runner.run_backtest(
        scores,
        price_df,
        open_df=price_df,
        rebalance_dates=[dates[1].to_pydatetime(), dates[3].to_pydatetime()],
    )
    runner.close()
    assert "error" not in res, res
    pf, diag = res["portfolio"], res["futures_execution"]
    assert list(pf.lots_history["A"]) == [0, 500, 500, 0, 0]
    assert pf.value().iloc[3] == pytest.approx(100_000.0)
    assert pf.margin_used.iloc[3] == pytest.approx(50_000.0)
    assert diag["lot_floored_to_zero_events"] == 0
    assert diag["roll_events"][0]["open_blocked"] is True
    assert diag["roll_events"][0]["open_block_reason"] == expected_reason
    assert [
        (e["instrument_id"], e["order_type"], e["side"], e["reason"])
        for e in diag["blocked_order_events"]
    ] == [("A", "ROLL_OPEN", "sell", expected_reason)]


@pytest.mark.parametrize(
    "case_name",
    [
        "noop_true_carry",
        "explicit_exit_no_short",
        "overlay_short_clipped_by_allow_short_false",
        "short_to_long_flip_blocked_buy",
    ],
)
def test_p1_06_policy_roll_controls_via_run_backtest(case_name: str) -> None:
    """CE-4: Verify true carry, explicit exit, allow_short clipping, and short-to-long flip."""
    dates, slot, scores, price_df = _build_policy_roll_fixture(
        px_c2=100.0 if case_name == "short_to_long_flip_blocked_buy" else float("nan"),
        lot_size_c2=1 if case_name == "short_to_long_flip_blocked_buy" else 1000,
        block_side="buy" if case_name == "short_to_long_flip_blocked_buy" else "sell",
        allow_short=case_name in ("noop_true_carry", "short_to_long_flip_blocked_buy"),
        reverse_scores=case_name != "short_to_long_flip_blocked_buy",
    )
    strat: dict[str, object] = {
        "top_k": 1,
        "score_source": "input_factor",
        "holding_period": 1,
        "init_cash": 100_000.0,
        "cost_rate": 0.0,
        "slippage": 0.0,
        "execution_mode": "futures_contract",
        "margin_rate": 1.0,
        "allow_short": case_name in ("noop_true_carry", "short_to_long_flip_blocked_buy"),
        "roll_sizing": "same_lots",
        "missing_execution_bar_policy": "hold",
    }
    if case_name in ("explicit_exit_no_short", "overlay_short_clipped_by_allow_short_false"):
        strat["weighting"] = {"method": "equal", "max_weight": 0.6}

    runner = VectorBTBacktestRunner({"top_k_strategy": strat}, slot=slot, frequency="1d")
    if case_name == "overlay_short_clipped_by_allow_short_false":
        runner._strategy_plugin = (
            lambda ranked, _k: {"A": 1.0} if float(ranked.loc["A"]) > float(ranked.loc["B"]) else {"B": 0.5, "A": -0.5}
        )
    rebal = [dates[1].to_pydatetime()] if case_name == "noop_true_carry" else [dates[1].to_pydatetime(), dates[3].to_pydatetime()]
    res = runner.run_backtest(scores, price_df, open_df=price_df, rebalance_dates=rebal)
    runner.close()
    assert "error" not in res, res
    pf, diag = res["portfolio"], res["futures_execution"]
    orders = [(e["instrument_id"], e["order_type"], e["side"], e["reason"]) for e in diag["blocked_order_events"]]

    if case_name == "noop_true_carry":
        assert list(pf.lots_history["A"]) == [0, 500, 500, 0, 0]
        assert orders == [("A", "ROLL_OPEN", "buy", "missing_execution_price")]
    elif case_name == "short_to_long_flip_blocked_buy":
        assert list(pf.lots_history["A"]) == [0, -500, -500, 0, 0]
        assert orders == [("A", "ROLL_OPEN", "buy", "tradability_mask_blocked")]
        assert diag["lot_floored_to_zero_events"] == 0
    else:
        # max_weight=0.6 with top_k=1 caps A at 0.6 (40% cash), yielding 600 lots.
        assert list(pf.lots_history["A"]) == [0, 600, 600, 0, 0]
        assert orders == []
        assert diag["roll_open_blocked_count"] == 0


def test_p1_06_policy_target_values_none_does_not_raise() -> None:
    """NB1: Defensive None check on BarPolicyDecision.target_values[inst]."""
    from types import SimpleNamespace
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot
    from factor_synthesis.vectorbt_adapter.portfolio_policy import BarPolicyDecision

    dates = pd.bdate_range("2026-01-05", periods=2)
    panels = {"A": [100.0, 100.0]}
    cmap = {(0, "A"): "A_C1", (1, "A"): "A_C1"}
    specs = {
        k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0)
        for k in ("A", "A_C1")
    }
    slot = _make_contract_priced_mock_slot(
        dates=dates,
        instruments=["A"],
        open_panel=panels,
        close_panel=panels,
        contract_open_panel={"A_C1": [100.0, 100.0]},
        contract_close_panel={"A_C1": [100.0, 100.0]},
        contract_map=cmap,
        specs=specs,
        allow_short=True,
    )

    class _NoneTargetStub:
        runner = SimpleNamespace(_alignment_writer=None, strict_max_actual_holdings=False)

        def evaluate_bar(self, *, ctx, date, account, exposure_by_date):
            return BarPolicyDecision(
                kind="branch_overlay",
                date=date,
                date_normalized=date,
                date_str=date.strftime("%Y-%m-%d"),
                is_rebalance=True,
                is_skip=False,
                target_values={"A": None},  # type: ignore[dict-item]
                target_weights={},
                use_direct_notional_targets=True,
            )

    policy_ctx = SimpleNamespace(
        instruments=["A"],
        norm_bar_fn=lambda x: x,
        rebalance_set=set(dates),
        skip_liquidation_bars=set(),
        capture_decisions=False,
    )
    p_df = pd.DataFrame(panels, index=dates)
    pf, diag = simulate_futures_contract_portfolio(
        target_weights=None,
        price_aligned=p_df,
        open_aligned=p_df,
        use_open=True,
        slot=slot,
        frequency="1d",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=1.0),
        allow_short=True,
        policy=_NoneTargetStub(),
        policy_ctx=policy_ctx,
    )
    assert list(pf.lots_history["A"]) == [0, 0]
    assert diag["blocked_order_events"] == []


@pytest.mark.parametrize("capital,expect_rejects", [(1000.0, 1), (2000.0, 0)])
def test_c1_c3_fractional_btc_min_notional_and_position_continuity(
    capital: float, expect_rejects: int
) -> None:
    """NERE-3169 C1 + C3 (I5/I6): 0.001 BTC step, min_notional rejection at $1k vs $2k, full close leaves zero dust."""
    dates = pd.date_range("2026-01-05", periods=5, freq="D")
    # Bar 0: weight 0.008 -> $8 (< $10 rejected at $1k) vs $16 (>= $10 filled 0.002 at $2k) at px=8000.
    # Bar 1: weight 0.5 -> $500 (0.062 BTC) / $1000 (0.125 BTC).
    # Bar 2: price drops to 4000, weight 0.25 -> partial reduction.
    # Bar 3: price drops to 3000, weight 0.0 -> full close to 0 (must never be trapped by min_notional).
    px_df = pd.DataFrame({"BTC": [8000.0, 8000.0, 4000.0, 3000.0, 3000.0]}, index=dates)
    w_df = pd.DataFrame({"BTC": [0.008, 0.5, 0.25, 0.0, 0.0]}, index=dates)
    specs = {
        "BTC": InstrumentSpec(
            "BTC", "crypto", "USDT", qty_step=0.001, min_qty=0.001, min_notional=10.0,
            contract_multiplier=1.0, instrument_kind="linear_perp", venue="BINANCE",
        )
    }
    pf, diag = simulate_futures_contract_portfolio(
        target_weights=w_df, price_aligned=px_df, open_aligned=px_df, use_open=True, slot=None,
        frequency="1d", init_cash=capital, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
        config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=1.0, lot_rounding="floor"),
        instrument_specs=specs,
    )
    assert diag["min_notional_rejected_events"] == expect_rejects
    assert diag["qty_steps"] == {"BTC": 0.001}
    assert diag["lot_sizes"] == {"BTC": None}
    assert pf.lots_history.loc[dates[3], "BTC"] == 0.0
    assert pf.lots_history.loc[dates[4], "BTC"] == 0.0
    # I6 conservation: pos_t == pos_{t-1} + sum(fills_t) at every bar with zero residual dust.
    orders = pf.orders.records_readable
    pos_running = 0.0
    for dt in dates:
        fills_dt = orders.loc[orders["Timestamp"] == dt, "Signed Lots"].sum() if not orders.empty else 0.0
        pos_running = round(pos_running + float(fills_dt), 12)
        assert pf.lots_history.loc[dt, "BTC"] == pytest.approx(pos_running, abs=1e-12)


@pytest.mark.parametrize("roll_gap", [0.0, 50.0, -30.0])
def test_c2_i3_roll_gap_invariance_and_nearest_zero_regression(roll_gap: float) -> None:
    """NERE-3169 C2 (I3): non-zero roll gap Δ ∈ {+50, -30} under nearest rounding has zero gap PnL leakage."""
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot

    dates = pd.bdate_range("2026-01-05", periods=5)
    c1_px = [100.0, 102.0, 104.0, 106.0, 108.0]
    c2_px = [p + roll_gap for p in c1_px]
    c_open = {"A_C1": c1_px, "A_C2": c2_px}
    cmap = {(i, "A"): ("A_C1" if i < 2 else "A_C2") for i in range(5)}
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=10.0) for k in ("A", "A_C1", "A_C2")}
    slot = _make_contract_priced_mock_slot(
        dates=dates, instruments=["A"],
        open_panel={"A": [c1_px[i] if i < 2 else c2_px[i] for i in range(5)]},
        close_panel={"A": [c1_px[i] if i < 2 else c2_px[i] for i in range(5)]},
        contract_open_panel=c_open, contract_close_panel=c_open, contract_map=cmap, specs=specs, allow_short=True,
    )
    p_df = pd.DataFrame({"A": [c1_px[i] if i < 2 else c2_px[i] for i in range(5)]}, index=dates)
    w_df = pd.DataFrame({"A": [0.5, float("nan"), float("nan"), float("nan"), 0.0]}, index=dates)
    pf, diag = simulate_futures_contract_portfolio(
        target_weights=w_df, price_aligned=p_df, open_aligned=p_df, use_open=True, slot=slot,
        frequency="1d", init_cash=10_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
        config=FuturesExecutionConfig(
            execution_mode="futures_contract", margin_rate=1.0, lot_rounding="nearest", roll_sizing="same_lots",
        ),
    )
    # Opened 5 lots of C1 at 100, rolled at C1=104 -> C2=104+Δ (same 5 lots), closed C2 at 108+Δ.
    # True PnL = 5 * (104 - 100) * 10 + 5 * ((108 + Δ) - (104 + Δ)) * 10 = 400 independent of Δ.
    assert diag["roll_count"] == 1
    assert diag["roll_events"][0]["price_gap"] == pytest.approx(roll_gap)
    assert list(pf.lots_history["A"]) == [5, 5, 5, 5, 0]
    np.testing.assert_allclose(pf.value(), [10000., 10100., 10200., 10300., 10400.], rtol=0, atol=1e-9)
    assert pf.annual_returns().to_dict() == pytest.approx({2026: 0.04})


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_c4_i7_adjustment_scale_invariance_and_min_notional_exception(scale_k: float) -> None:
    """NERE-3169 C4 (I7): min_notional=0 is scale-invariant under (P'=kP, step'=step/k); min_notional=10 is explicitly price-sensitive."""
    dates = pd.date_range("2026-01-05", periods=4, freq="D")
    base_px = np.array([100.0, 105.0, 102.0, 110.0])
    w_df = pd.DataFrame({"A": [0.29, 0.5, 0.2, 0.0]}, index=dates)
    cfg = FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=1.0, lot_rounding="floor")

    # Path 1: min_notional=0.0 dimensionless weight path with commensurate (P'=kP, qty_step'=qty_step/k) -> invariant equity.
    pf_base, _ = simulate_futures_contract_portfolio(
        target_weights=w_df, price_aligned=pd.DataFrame({"A": base_px}, index=dates),
        open_aligned=pd.DataFrame({"A": base_px}, index=dates), use_open=True, slot=None, frequency="1d",
        init_cash=10_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, config=cfg,
        instrument_specs={"A": InstrumentSpec("A", "crypto", "USDT", qty_step=0.01, min_notional=0.0)},
    )
    pf_scaled, _ = simulate_futures_contract_portfolio(
        target_weights=w_df, price_aligned=pd.DataFrame({"A": base_px * scale_k}, index=dates),
        open_aligned=pd.DataFrame({"A": base_px * scale_k}, index=dates), use_open=True, slot=None, frequency="1d",
        init_cash=10_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, config=cfg,
        instrument_specs={"A": InstrumentSpec("A", "crypto", "USDT", qty_step=0.01 / scale_k, min_notional=0.0)},
    )
    pd.testing.assert_series_equal(pf_scaled.value(), pf_base.value(), rtol=1e-9, atol=1e-9)

    # Path 2: min_notional=10.0 is an explicit nominal-currency (price-sensitive) threshold under fixed qty_step=1.0.
    _, diag_nom = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({"A": [1.0, 1.0, 1.0, 0.0]}, index=dates),
        price_aligned=pd.DataFrame({"A": base_px * scale_k}, index=dates),
        open_aligned=pd.DataFrame({"A": base_px * scale_k}, index=dates), use_open=True, slot=None, frequency="1d",
        init_cash=5.0 * max(scale_k, 1.0) if scale_k < 1.0 else 500.0 * scale_k,
        buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, config=cfg,
        instrument_specs={"A": InstrumentSpec("A", "crypto", "USDT", qty_step=1.0, min_notional=10.0)},
    )
    if scale_k == 0.01:
        assert diag_nom["min_notional_rejected_events"] >= 1
    else:
        assert diag_nom["min_notional_rejected_events"] == 0


@pytest.mark.parametrize(
    "cash,price,weight,step,minimum,mode,expected",
    [
        (10_000.0, 40.0, 0.17, 1.0, 0.0, "nearest", 43),
        (300.0, 100.0, 3.0, 1.0, 0.0, "nearest", 3),
        (30.0, 10_000.0, 3.0, 0.001, 30.0, "floor", 0.003),
    ],
)
def test_sizing_preserves_legacy_and_exact_margin_boundary(
    cash: float, price: float, weight: float, step: float, minimum: float, mode: str, expected: float
) -> None:
    """NERE-3169 Gate1-R1 B1: preserve legacy nearest half-step and exact Decimal margin-clip ratio."""
    dates = pd.date_range("2026-01-05", periods=2)
    prices = pd.DataFrame({"SYN": [price, price]}, index=dates)
    pf, diag = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({"SYN": [weight, 0.0]}, index=dates),
        price_aligned=prices, open_aligned=prices, use_open=True, slot=None,
        frequency="1d", init_cash=cash, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
        config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=1.0, lot_rounding=mode),
        instrument_specs={"SYN": InstrumentSpec("SYN", "futures", "USD", qty_step=step, min_notional=minimum)},
    )
    assert pf.lots_history["SYN"].tolist() == [expected, 0]
    assert diag.get("min_notional_rejected_events", 0) == 0


@pytest.mark.parametrize(
    "fields",
    [{"pnl_model": "inverse"}, {"instrument_kind": "inverse_perp"}, {"instrument_kind": "option"}],
)
def test_vectorbt_rejects_reserved_instruments(fields: dict[str, str]) -> None:
    """NERE-3169 Gate1-R1 B2 (C5): VectorBT simulator fails closed on inverse and option instruments."""
    dates = pd.date_range("2026-01-05", periods=2)
    prices = pd.DataFrame({"SYN": [100.0, 120.0]}, index=dates)
    with pytest.raises((ValueError, FuturesExecutionError), match="inverse|option"):
        simulate_futures_contract_portfolio(
            target_weights=pd.DataFrame({"SYN": [0.5, 0.0]}, index=dates),
            price_aligned=prices, open_aligned=prices, use_open=True, slot=None,
            frequency="1d", init_cash=1000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
            config=FuturesExecutionConfig(execution_mode="futures_contract"),
            instrument_specs={"SYN": InstrumentSpec("SYN", "crypto", "USD", **fields)},
        )


def test_min_notional_rejection_keeps_sell_side_and_single_roll_reason() -> None:
    """NERE-3169 Gate1-R1 B4: rejected partial reduction logs sell side; roll min_notional logs one consistent event."""
    from test_futures_single_account_and_tradability import _make_contract_priced_mock_slot

    dates = pd.date_range("2026-01-05", periods=3)
    prices = pd.DataFrame({"SYN": [5000.0] * 3}, index=dates)
    pf, diag = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({"SYN": [0.025, 0.02, 0.0]}, index=dates),
        price_aligned=prices, open_aligned=prices, use_open=True, slot=None,
        frequency="1d", init_cash=1000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
        config=FuturesExecutionConfig(execution_mode="futures_contract", lot_rounding="floor"),
        instrument_specs={"SYN": InstrumentSpec("SYN", "crypto", "USD", qty_step=0.001, min_notional=10.0)},
    )
    assert pf.lots_history["SYN"].tolist() == [0.005, 0.005, 0.0]
    assert diag["min_notional_rejected_events"] == 1
    (event,) = diag["blocked_order_events"]
    assert (event["side"], event["requested_delta_lots"], event["reason"]) == ("sell", -0.001, "below_min_notional")

    rdates = pd.bdate_range("2026-01-05", periods=2)
    rprices = pd.DataFrame({"SYN": [10000.0, 5000.0]}, index=rdates)
    panel = rprices.to_dict("list")
    legs = {"SYN_C1": [10000.0] * 2, "SYN_C2": [5000.0] * 2}
    specs = {c: InstrumentSpec(c, "futures", "USD", qty_step=0.001, min_notional=10.0) for c in ("SYN", *legs)}
    slot = _make_contract_priced_mock_slot(
        dates=rdates, instruments=["SYN"], open_panel=panel, close_panel=panel,
        contract_open_panel=legs, contract_close_panel=legs, specs=specs, allow_short=True,
        contract_map={(0, "SYN"): "SYN_C1", (1, "SYN"): "SYN_C2"},
    )
    _, rdiag = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({"SYN": [0.01, float("nan")]}, index=rdates),
        price_aligned=rprices, open_aligned=rprices, use_open=True, slot=slot,
        frequency="1d", init_cash=1000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
        config=FuturesExecutionConfig(execution_mode="futures_contract", lot_rounding="floor", roll_sizing="same_lots"),
    )
    (revent,) = rdiag["blocked_order_events"]
    assert revent["reason"] == rdiag["roll_events"][0]["open_block_reason"] == "below_min_notional"


@pytest.mark.parametrize("accessor", [True, False])
def test_futures_first_loss_then_flat(monkeypatch, accessor):
    from factor_synthesis.vectorbt_adapter.futures import types

    dates = pd.to_datetime(["2024-02-29", "2024-12-31", "2025-01-02"])
    close = pd.DataFrame({"A": [90., 90., 90.]}, index=dates)
    pf, _ = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({"A": [1., np.nan, np.nan]}, index=dates),
        price_aligned=close, open_aligned=pd.DataFrame({"A": [100., 90., 90.]}, index=dates),
        use_open=True, slot=None, frequency="1d", init_cash=100., year_freq="240D",
        buy_cost_rate=0., sell_cost_rate=0., slippage=0.,
        config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1),
    )
    monkeypatch.setattr(types, "_VBT_AVAILABLE", accessor)
    assert (pf._accessor() is not None) == accessor
    np.testing.assert_allclose(pf.value(), [90., 90., 90.])
    assert pf.max_drawdown() == pytest.approx(-0.1)
    assert pf.annual_returns().to_dict() == pytest.approx({2024: -0.1, 2025: 0.})
    assert pf.annualized_return() == pytest.approx(0.9 ** 80 - 1)
    assert pf.calmar_ratio() == pytest.approx((0.9 ** 80 - 1) / 0.1)


def test_futures_session_year_prefix_and_later_peaks():
    dates = pd.to_datetime(["2024-02-29", "2024-12-31", "2025-01-02", "2025-01-03"])

    def simulate(prices):
        axis = dates[:len(prices)]
        pf, _ = simulate_futures_contract_portfolio(
            target_weights=pd.DataFrame({"A": [1.] + [np.nan] * (len(axis) - 1)}, index=axis),
            price_aligned=pd.DataFrame({"A": prices}, index=axis),
            open_aligned=pd.DataFrame({"A": [100.] + prices[:-1]}, index=axis),
            use_open=True, slot=None, frequency="1d", init_cash=100.,
            buy_cost_rate=0., sell_cost_rate=0., slippage=0.,
            config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1),
        )
        return pf

    prefix = simulate([90., 95.])
    assert prefix.annual_returns().to_dict() == pytest.approx({2024: -0.05})
    for high, last in np.random.default_rng(3804).uniform([110., 40.], [160., 95.], (20, 2)):
        full = simulate([90., 95., high, last])
        pd.testing.assert_series_equal(full.value().iloc[:2], prefix.value())
        assert full.annual_returns().to_dict() == pytest.approx({2024: -0.05, 2025: last / 95. - 1})
        assert full.max_drawdown() == pytest.approx(last / high - 1)


def test_conflicting_futures_session_years_rejected(monkeypatch):
    from test_futures_single_account_and_tradability import _make_mock_futures_slot

    dates = pd.DatetimeIndex(["2024-12-31 23:00Z"])
    prices = pd.DataFrame({"A": [100.], "B": [100.]}, index=dates)
    panel = prices.to_dict("list")
    slot = _make_mock_futures_slot(dates=dates, instruments=["A", "B"], open_panel=panel, close_panel=panel)
    read = slot.bar_feed.read_execution_bars

    def conflicting_bars(*args, **kwargs):
        bars = read(*args, **kwargs)
        bars.loc[bars.instrument_id == "B", "session_id"] = "2025-01-01"
        return bars

    monkeypatch.setattr(slot.bar_feed, "read_execution_bars", conflicting_bars)
    with pytest.raises(FuturesExecutionError, match="Conflicting session years"):
        simulate_futures_contract_portfolio(
            target_weights=prices * 0., price_aligned=prices, open_aligned=prices, use_open=True,
            slot=slot, frequency="1h", init_cash=100., buy_cost_rate=0., sell_cost_rate=0., slippage=0.,
            config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1),
        )


@pytest.fixture(params=[True, False], ids=["vectorbt", "fallback"])
def record_portfolio(request, monkeypatch):
    from factor_synthesis.vectorbt_adapter.futures import types

    monkeypatch.setattr(types, "_VBT_AVAILABLE", request.param)

    def simulate(close, last):
        dates = pd.to_datetime(["2024-12-31", "2025-01-02"])
        pf, _ = simulate_futures_contract_portfolio(
            target_weights=pd.DataFrame({"A": [1., np.nan]}, index=dates),
            price_aligned=pd.DataFrame({"A": [close, last]}, index=dates),
            open_aligned=pd.DataFrame({"A": [100., close]}, index=dates),
            use_open=True, slot=None, frequency="1d", init_cash=100., year_freq="240D",
            buy_cost_rate=0., sell_cost_rate=0., slippage=0.,
            config=FuturesExecutionConfig(
                execution_mode="futures_contract", margin_rate=0.1,
                maintenance_margin_rate=0.05, liquidation_policy="record", leverage=2.,
            ),
        )
        return pf

    return simulate


@pytest.mark.parametrize("close,last,nav,end", [(40., 80., -20., 60.), (50., 75., 0., 50.), (60., 80., 20., 60.)])
def test_futures_yearly_returns_reconcile_after_negative_nav(record_portfolio, close, last, nav, end):
    pf = record_portfolio(close, last)
    np.testing.assert_allclose(pf.value(), [nav, end])
    np.testing.assert_array_equal(pf.lots_history["A"], [2, 2])
    pnl = 2 * np.diff([100., close, last])
    np.testing.assert_allclose(pf.value(), 100. + pnl.cumsum())
    assert pf.total_return() == pytest.approx(pnl.sum() / 100.)
    assert pf.max_drawdown() == pytest.approx(nav / 100. - 1.)
    for freq in ("2D", "240D", "252D"):
        annual = pf.annualized_return(year_freq=freq)
        calmar = pf.calmar_ratio(year_freq=freq)
        if nav <= 0:
            assert pd.isna(annual) and pd.isna(calmar)
        else:
            expected = -0.4 if freq == "2D" else -1.0
            assert annual == pytest.approx(expected)
            assert calmar == pytest.approx(expected / 0.8)
    yearly = pf.annual_returns()
    assert list(yearly.index) == [2024, 2025]
    assert yearly[2024] == pytest.approx(nav / 100. - 1.)
    if nav <= 0:
        assert pd.isna(yearly[2025])
    else:
        assert yearly[2025] == pytest.approx(2.)
        assert (1. + yearly).prod() - 1. == pytest.approx(pf.total_return())


@pytest.mark.parametrize("close,last", [(40., 80.), (50., 75.), (60., 80.)])
def test_record_annual_report_and_validation(record_portfolio, close, last, tmp_path):
    from factor_synthesis.orchestration.backtest_bridge import validate_synthesis_backtest_outcomes
    from factor_synthesis.vectorbt_adapter.equity_runner import extract_results, format_results
    from utils.contracts.execution_record import read_execution_record

    pf = record_portfolio(close, last)
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "init_cash": 100.}},
        return_series_output_dir=str(tmp_path), return_series_trial_id="test",
    )
    report = extract_results(runner, pf)
    assert "error" not in report
    report.pop("portfolio")
    summary = json.loads(json.dumps(report, allow_nan=False))
    ledger = read_execution_record(summary["execution_record_path"]).equity
    np.testing.assert_allclose(ledger["equity"].to_pylist(), pf.value())
    np.testing.assert_allclose(ledger["pnl"].to_pylist(), 2 * np.diff([100., close, last]))
    assert summary["total_return"] == pytest.approx(pf.total_return())
    assert summary["max_drawdown"] == pytest.approx(pf.max_drawdown())
    if close <= 50.:
        assert summary["annual_return"] is None and summary["calmar_ratio"] is None
        assert summary["metric_status"]["calmar_ratio"]["status"] == "undefined"
        assert summary["annual_returns"] == {"2024": close / 50. - 2., "2025": None}
        assert "年化收益: N/A" in format_results(report)
        assert "2025: undefined" in format_results(report)
    else:
        assert summary["annual_return"] == -1.
        assert summary["calmar_ratio"] == pytest.approx(-1.25)
        assert "年化收益: -100.0%" in format_results(report)

    synth = SimpleNamespace(
        config={"performance_evaluation": {"top_k_strategy": {"enabled": True}}},
        _expected_backtest_trials=lambda *_: [{"trial_id": "test"}],
    )
    summary["trial_id"] = "test"
    validate_synthesis_backtest_outcomes(synth, "demo", {}, [summary])
    del summary["annual_return"]
    with pytest.raises(RuntimeError, match="backtest_metrics_missing"):
        validate_synthesis_backtest_outcomes(synth, "demo", {}, [summary])
    summary["annual_return"] = None
    summary.pop("metric_status")
    with pytest.raises(RuntimeError, match="backtest_metrics_missing"):
        validate_synthesis_backtest_outcomes(synth, "demo", {}, [summary])


@pytest.mark.parametrize("opening", [90., 0., -20.])
def test_record_session_year_prefix_with_overnight_recovery(opening):
    from factor_synthesis.vectorbt_adapter.futures.types import FuturesPortfolio

    bars = pd.to_datetime(["2025-12-30T22:00Z", "2025-12-31T22:00Z", "2026-01-01T02:00Z"])
    sessions = pd.to_datetime(["2025-12-31", "2026-01-01", "2026-01-01"])

    def make(values):
        nav = pd.Series(values, index=bars[:len(values)], dtype=float)
        prev = nav.shift(fill_value=100.)
        returns = (nav / prev.where(prev > 0.) - 1.).fillna(0.)
        return FuturesPortfolio(
            equity=nav, returns=returns, asset_values=nav.to_frame("A"), orders=pd.DataFrame(),
            trades=pd.DataFrame(), trade_count=0, win_rate=0., logs=pd.DataFrame(), init_cash=100.,
            vbt_freq="1h", year_freq="240D", lots_history=nav.to_frame("A") * 0.,
            margin_used=nav * 0., margin_utilization=nav * 0., roll_events=[],
            liquidation_events=[], diagnostics={}, session_dates=sessions[:len(values)],
        ).annual_returns()

    prefix = make([opening])
    for last in (-20., 50.):
        years = make([opening, 0., last])
        assert years[2025] == pytest.approx(prefix[2025])
        assert years[2026] == pytest.approx(last / opening - 1.) if opening > 0. else pd.isna(years[2026])
