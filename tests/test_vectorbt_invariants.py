"""Tier 1/2 invariant tests for VectorBT portfolio conservation, cost monotonicity, and causality."""

from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import compute_target_weights
from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_cs_matrix
from factor_synthesis.vectorbt_adapter.futures_execution import FuturesExecutionConfig, execute_portfolio_simulation
from factor_synthesis.vectorbt_adapter.portfolio_policy import _fast_rank_scores, is_sanitized_execution_prices
from factor_synthesis.vectorbt_adapter.slot_provider import sanitize_execution_prices
from slots.declarative import build_declarative_slot
from utils.slots import SlotConfig
from utils.strategy_kernel import preprocess_cross_section_series, rank_scores
from utils.trading_calendar import TradingCalendar

SYMBOLS = ("A", "B", "C", "D")
SEEDS = list(range(16))


def _slot_cfg(slot_id: str, csv_name: str, commission_bps: float, sell_tax_bps: float) -> dict[str, Any]:
    return {
        "schema_version": 1, "slot_id": slot_id,
        "calendar": {"provider": "custom_sessions", "options": {
            "calendar_id": "crypto_utc", "start": "2026-01-05", "end": "2026-01-05",
            "custom_sessions": {"timezone": "UTC", "weekdays": [0, 1, 2, 3, 4, 5, 6],
                "segments": [{"open": "00:00", "close": "00:00", "open_day_offset": 0, "close_day_offset": 1}]},
        }},
        "bar_feed": {"provider": "csv_files", "options": {
            "paths": [csv_name], "frequency": "1h", "timestamp_anchor": "bar_end", "source_timezone": "UTC",
            "volume_mode": "interval", "data_version": "v1",
            "column_mapping": {"symbol": "instrument_id", "time": "timestamp", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"},
        }},
        "universe": {"provider": "static", "options": {"instruments": {s: {"asset_class": "crypto", "currency": "USD"} for s in SYMBOLS}, "universes": {"spot": list(SYMBOLS)}}},
        "aux_features": {"provider": "none"},
        "microstructure": {"provider": "open"},
        "execution_profile": {
            "entry_price_field": "open", "exit_price_field": "open", "min_entry_offset_bars": 1, "exit_adjustment": 0,
            "return_unit": "decimal", "gap_rule": "endpoints_only", "boundary_policy": "cross_session",
            "allow_short": False, "commission_bps": commission_bps, "sell_tax_bps": sell_tax_bps, "slippage_bps": 0.0, "benchmark_instrument": None,
        },
    }


@pytest.fixture(scope="module")
def hourly_slot_factory(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Build reusable 24x7 declarative slots keyed by (commission_bps, sell_tax_bps)."""
    base = tmp_path_factory.mktemp("vbt-inv-slot")
    hours = pd.date_range("2026-01-05 00:00:00Z", periods=4, freq="1h")
    csv_path = base / "bars.csv"
    pd.DataFrame([
        {"symbol": s, "time": (ts + pd.Timedelta(hours=1)).isoformat(), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0}
        for s in SYMBOLS for ts in hours
    ]).to_csv(csv_path, index=False)
    cache: dict[tuple[float, float], tuple[Any, pd.DatetimeIndex]] = {}

    def _get(commission_bps: float = 0.0, sell_tax_bps: float = 0.0) -> tuple[Any, pd.DatetimeIndex]:
        key = (commission_bps, sell_tax_bps)
        if key not in cache:
            cfg = _slot_cfg(f"inv_24x7_{commission_bps}_{sell_tax_bps}", csv_path.name, commission_bps, sell_tax_bps)
            cache[key] = (build_declarative_slot(SlotConfig.from_mapping(cfg), base_dir=base), hours)
        return cache[key]

    return _get


def _random_market(seed: int, hours: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n, m = len(hours), len(SYMBOLS)
    open_mat = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=(n, m)), axis=0))
    close_mat = open_mat * (1.0 + rng.normal(0.0, 0.005, size=(n, m)))
    return (pd.DataFrame(rng.normal(size=(n, m)), index=hours, columns=list(SYMBOLS)),
            pd.DataFrame(close_mat, index=hours, columns=list(SYMBOLS)),
            pd.DataFrame(open_mat, index=hours, columns=list(SYMBOLS)))


def _assert_fill_and_cash_conservation(pf: Any, close_df: pd.DataFrame, init_cash: float) -> None:
    orders = pf.orders.records_readable
    assert len(orders) > 0
    share_deltas = pd.DataFrame(0.0, index=close_df.index, columns=list(SYMBOLS))
    cash_flows = pd.Series(0.0, index=close_df.index)
    for row in orders.itertuples(index=False):
        col = row.Column[-1] if isinstance(row.Column, tuple) else str(row.Column)
        ts = pd.Timestamp(row.Timestamp).tz_convert("UTC")
        signed = float(row.Size) if row.Side == "Buy" else -float(row.Size)
        share_deltas.loc[ts, col] += signed
        cash_flows.loc[ts] -= signed * float(row.Price) + float(row.Fees)

    expected_shares = share_deltas.cumsum()
    actual_shares = pf.asset_value(group_by=False) / close_df
    np.testing.assert_allclose(actual_shares.to_numpy(float), expected_shares.to_numpy(float), rtol=0, atol=1e-6)
    expected_cash = init_cash + cash_flows.cumsum()
    cash, holdings, equity = pf.cash(), pf.asset_value(group_by=True), pf.value()
    assert (cash >= -1e-6).all()
    np.testing.assert_allclose(cash.to_numpy(float), expected_cash.to_numpy(float), rtol=0, atol=1e-6)
    np.testing.assert_allclose(equity.to_numpy(float), (cash + holdings).to_numpy(float), rtol=0, atol=1e-6)


def _run(slot: Any, scores: pd.DataFrame, close_df: pd.DataFrame, open_df: pd.DataFrame, hours: pd.DatetimeIndex,
         *, slippage: float = 0.0, init_cash: float = 100_000.0) -> tuple[VectorBTBacktestRunner, dict[str, Any]]:
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 2, "holding_period": 1, "score_source": "input_factor", "slippage": slippage, "init_cash": init_cash}},
        slot=slot, frequency="1h",
    )
    res = runner.run_backtest(scores, close_df, open_df=open_df, rebalance_dates=[h.to_pydatetime() for h in hours[1::2]])
    runner.close()
    assert "error" not in res, res
    return runner, res


@pytest.mark.parametrize("chunk", [0, 1, 2, 3])
def test_simulation_conservation_flat_and_cost_monotonicity(hourly_slot_factory: Any, chunk: int) -> None:
    """Verify fill-level share/cash/equity conservation, flat-price conservation, and strict fee decrease across 16 seeds."""
    slot, hours = hourly_slot_factory(0.0, 0.0)
    flat = pd.DataFrame(100.0, index=hours, columns=list(SYMBOLS))
    init_cash = 100_000.0

    for seed in SEEDS[chunk * 4 : (chunk + 1) * 4]:
        rng = np.random.default_rng(seed)
        _, close_df, open_df = _random_market(seed, hours)
        targets = pd.DataFrame(np.nan, index=hours, columns=list(SYMBOLS))
        pick1 = rng.choice(len(SYMBOLS), size=2, replace=False)
        pick2 = rng.choice(len(SYMBOLS), size=2, replace=False)
        for j in range(len(SYMBOLS)):
            targets.iloc[1, j] = 45_000.0 if j in pick1 else 0.0
            targets.iloc[3, j] = 45_000.0 if j in pick2 else 0.0

        def _sim(buy_rate: float, sell_rate: float, slip: float, c_df: pd.DataFrame, o_df: pd.DataFrame) -> Any:
            pf, _ = execute_portfolio_simulation(
                execution_mode="nominal_weight", futures_config=FuturesExecutionConfig(), target_weights=targets,
                price_aligned=c_df, open_aligned=o_df, use_open=True, slot=slot, frequency="1h", init_cash=init_cash,
                buy_cost_rate=buy_rate, sell_cost_rate=sell_rate, slippage=slip, allow_short=False, vbt_freq="1h",
                year_freq="365D", last_order_fees=None, portfolio_audit_enabled=False, sanitize_prices_fn=lambda df: df,
            )
            return pf

        low_pf = _sim(0.0, 0.0, 0.0, close_df, open_df)
        _assert_fill_and_cash_conservation(low_pf, close_df, init_cash)

        flat_pf = _sim(0.0, 0.0, 0.0, flat, flat)
        assert len(flat_pf.orders.records_readable) > 0
        np.testing.assert_allclose(flat_pf.value().to_numpy(float), init_cash, rtol=0, atol=1e-6)

        high_pf = _sim(0.0015, 0.0020, 0.002, close_df, open_df)
        high_orders = high_pf.orders.records_readable
        assert len(high_orders) > 0 and (high_orders["Fees"] > 0).all()
        assert high_pf.value().iloc[-1] < low_pf.value().iloc[-1]


def test_runner_prefix_truncation_and_fill_integration(hourly_slot_factory: Any) -> None:
    """Full VectorBTBacktestRunner fill conservation and prefix truncation invariance (t <= cutoff)."""
    slot, hours = hourly_slot_factory(0.0, 0.0)
    scores, close_df, open_df = _random_market(15, hours)
    base_runner, base_res = _run(slot, scores, close_df, open_df, hours)
    _assert_fill_and_cash_conservation(base_res["portfolio"], close_df, 100_000.0)
    cutoff = hours[2]

    trunc_runner, trunc_res = _run(slot, scores.loc[:cutoff], close_df.loc[:cutoff], open_df.loc[:cutoff], hours[:3])
    pd.testing.assert_frame_equal(trunc_runner._last_target_weights.loc[:cutoff], base_runner._last_target_weights.loc[:cutoff])
    np.testing.assert_allclose(trunc_res["portfolio"].cash().loc[:cutoff].to_numpy(float), base_res["portfolio"].cash().loc[:cutoff].to_numpy(float), rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        trunc_res["portfolio"].asset_value(group_by=False).loc[:cutoff].to_numpy(float),
        base_res["portfolio"].asset_value(group_by=False).loc[:cutoff].to_numpy(float),
        rtol=0, atol=1e-8,
    )


def test_runner_future_price_causality_integration(hourly_slot_factory: Any) -> None:
    """Full VectorBTBacktestRunner invariance under extreme future (t > cutoff) price tampering."""
    slot, hours = hourly_slot_factory(0.0, 0.0)
    scores, close_df, open_df = _random_market(0, hours)
    base_runner, base_res = _run(slot, scores, close_df, open_df, hours)
    _assert_fill_and_cash_conservation(base_res["portfolio"], close_df, 100_000.0)
    cutoff = hours[2]

    fut_close, fut_open = close_df.copy(), open_df.copy()
    fut_close.loc[hours > cutoff] *= 1e4
    fut_open.loc[hours > cutoff] *= 1e4
    causal_runner, causal_res = _run(slot, scores, fut_close, fut_open, hours)
    pd.testing.assert_frame_equal(causal_runner._last_target_weights.loc[:cutoff], base_runner._last_target_weights.loc[:cutoff])
    np.testing.assert_allclose(causal_res["portfolio"].cash().loc[:cutoff].to_numpy(float), base_res["portfolio"].cash().loc[:cutoff].to_numpy(float), rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        causal_res["portfolio"].asset_value(group_by=False).loc[:cutoff].to_numpy(float),
        base_res["portfolio"].asset_value(group_by=False).loc[:cutoff].to_numpy(float),
        rtol=0, atol=1e-8,
    )


@pytest.fixture(scope="module")
def zero_cost_runner(hourly_slot_factory: Any) -> Any:
    """Reusable zero-cost VectorBTBacktestRunner for stateless _compute_target_weights sweeps."""
    slot, hours = hourly_slot_factory(0.0, 0.0)
    runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 2, "holding_period": 1, "score_source": "input_factor"}}, slot=slot, frequency="1h")
    try:
        yield runner, slot, hours
    finally:
        runner.close()


@pytest.mark.parametrize("chunk", list(range(8)))
def test_policy_and_simulation_causality_sweep(zero_cost_runner: Any, chunk: int) -> None:
    """Verify prefix truncation and future price t > T causality across all 16 seeds via _compute_target_weights + simulation."""
    runner, slot, hours = zero_cost_runner
    cutoff = hours[2]
    rebal_full = [h.to_pydatetime() for h in hours[1::2]]
    rebal_trunc = [hours[1].to_pydatetime()]
    for seed in SEEDS[chunk * 2 : (chunk + 1) * 2]:
        scores, close_df, open_df = _random_market(seed, hours)
        fut_close, fut_open = close_df.copy(), open_df.copy()
        fut_close.loc[hours > cutoff] *= 1e4
        fut_open.loc[hours > cutoff] *= 1e4

        w_base = runner._compute_target_weights(scores, close_df, {}, rebal_full, open_df=open_df)
        w_trunc = runner._compute_target_weights(scores.loc[:cutoff], close_df.loc[:cutoff], {}, rebal_trunc, open_df=open_df.loc[:cutoff])
        w_tamper = runner._compute_target_weights(scores, fut_close, {}, rebal_full, open_df=fut_open)
        pd.testing.assert_frame_equal(w_trunc, w_base.loc[:cutoff])
        pd.testing.assert_frame_equal(w_tamper.loc[:cutoff], w_base.loc[:cutoff])

        pf_base, _ = execute_portfolio_simulation(
            execution_mode="nominal_weight", futures_config=FuturesExecutionConfig(), target_weights=w_base,
            price_aligned=close_df, open_aligned=open_df, use_open=True, slot=slot, frequency="1h", init_cash=100_000.0,
            buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, allow_short=False, vbt_freq="1h", year_freq="365D",
            last_order_fees=None, portfolio_audit_enabled=False, sanitize_prices_fn=lambda df: df,
        )
        pf_trunc, _ = execute_portfolio_simulation(
            execution_mode="nominal_weight", futures_config=FuturesExecutionConfig(), target_weights=w_trunc,
            price_aligned=close_df.loc[:cutoff], open_aligned=open_df.loc[:cutoff], use_open=True, slot=slot, frequency="1h",
            init_cash=100_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, allow_short=False, vbt_freq="1h",
            year_freq="365D", last_order_fees=None, portfolio_audit_enabled=False, sanitize_prices_fn=lambda df: df,
        )
        np.testing.assert_allclose(pf_trunc.cash().to_numpy(float), pf_base.cash().loc[:cutoff].to_numpy(float), rtol=0, atol=1e-8)
        np.testing.assert_allclose(pf_trunc.asset_value(group_by=False).to_numpy(float), pf_base.asset_value(group_by=False).loc[:cutoff].to_numpy(float), rtol=0, atol=1e-8)


def test_degenerate_empty_and_zero_signals_produce_zero_trades(hourly_slot_factory: Any) -> None:
    """Runner explicitly rejects all-NaN scores; low-level simulation produces zero trades for NaN and zero targets."""
    slot, hours = hourly_slot_factory(0.0, 0.0)
    _, close_df, open_df = _random_market(1, hours)
    nan_df = pd.DataFrame(np.nan, index=hours, columns=list(SYMBOLS))
    runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 2, "holding_period": 1, "score_source": "input_factor"}}, slot=slot, frequency="1h")
    res = runner.run_backtest(nan_df, close_df, open_df=open_df, rebalance_dates=[h.to_pydatetime() for h in hours[1::2]])
    runner.close()
    assert res == {"error": "All weights NaN"}

    for targets in (nan_df, pd.DataFrame(0.0, index=hours, columns=list(SYMBOLS))):
        pf, _ = execute_portfolio_simulation(
            execution_mode="nominal_weight", futures_config=FuturesExecutionConfig(), target_weights=targets,
            price_aligned=close_df, open_aligned=open_df, use_open=True, slot=slot, frequency="1h", init_cash=100_000.0,
            buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, allow_short=False, vbt_freq="1h", year_freq="365D",
            last_order_fees=None, portfolio_audit_enabled=False, sanitize_prices_fn=lambda df: df,
        )
        assert len(pf.orders.records_readable) == 0
        np.testing.assert_allclose(pf.value().to_numpy(float), 100_000.0, rtol=0, atol=1e-9)


def test_runner_cost_wiring_integration(hourly_slot_factory: Any) -> None:
    """Verify VectorBTBacktestRunner wires asymmetric slot fees and slippage into realized order fees."""
    low_slot, hours = hourly_slot_factory(0.0, 0.0)
    high_slot, _ = hourly_slot_factory(15.0, 20.0)
    scores, close_df, open_df = _random_market(0, hours)
    _, low_res = _run(low_slot, scores, close_df, open_df, hours, slippage=0.0)
    _, high_res = _run(high_slot, scores, close_df, open_df, hours, slippage=0.002)
    assert (high_res["portfolio"].orders.records_readable["Fees"] > 0).all()
    assert high_res["portfolio"].value().iloc[-1] < low_res["portfolio"].value().iloc[-1]


def _assert_vbt_parity(pf_auto: Any, pf_exp: Any) -> None:
    np.testing.assert_allclose(pf_exp.value().to_numpy(float), pf_auto.value().to_numpy(float), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(pf_exp.returns().to_numpy(float), pf_auto.returns().to_numpy(float), rtol=0.0, atol=1e-12)
    o_auto, o_exp = pf_auto.orders.records_readable, pf_exp.orders.records_readable
    assert len(o_exp) == len(o_auto)
    if len(o_auto) > 0:
        assert list(o_exp["Timestamp"]) == list(o_auto["Timestamp"]) and list(o_exp["Side"]) == list(o_auto["Side"]) and list(o_exp["Column"]) == list(o_auto["Column"])
        for col in ("Size", "Price", "Fees"):
            np.testing.assert_allclose(o_exp[col].to_numpy(float), o_auto[col].to_numpy(float), rtol=0.0, atol=1e-12)


def _sim_runner(w: pd.DataFrame, close_df: pd.DataFrame, open_df: pd.DataFrame, r: VectorBTBacktestRunner, cs: Any, *, fees: Any = "runner") -> Any:
    return execute_portfolio_simulation(
        execution_mode="nominal_weight", futures_config=FuturesExecutionConfig(), target_weights=w,
        price_aligned=close_df, open_aligned=open_df, use_open=True, slot=None, frequency="1d",
        init_cash=r.init_cash, buy_cost_rate=r.buy_cost_rate, sell_cost_rate=r.sell_cost_rate, slippage=r.slippage,
        allow_short=r.allow_short, vbt_freq="1D", year_freq="252D",
        last_order_fees=r._last_order_fees if fees == "runner" else fees,
        portfolio_audit_enabled=False, sanitize_prices_fn=sanitize_execution_prices, call_seq=cs,
    )[0]


@pytest.mark.parametrize("branch", ["topk", "overlay", "long_short"])
def test_explicit_call_seq_matches_auto_across_all_branches_2169_ce1(monkeypatch: pytest.MonkeyPatch, branch: str) -> None:
    """CE-1 (I6): Explicit 2D int64 call_seq matches call_seq='auto' across topk, overlay (60%->20% trim), and long_short flips."""
    dates, cols = pd.bdate_range("2024-02-01", periods=6), ["A", "B", "C", "D"]
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]))
    scores = pd.DataFrame([[10., 5., 1., .5], [10., 5., 1., .5], [2., 1., 9., 8.], [2., 1., 9., 8.], [.5, 9., 2., 1.], [.5, 9., 2., 1.]], index=dates, columns=cols)
    close_df, open_df = pd.DataFrame(100.0, index=dates, columns=cols), pd.DataFrame(100.0, index=dates, columns=cols)
    open_df.iloc[2], close_df.iloc[2:] = [104.0, 101.0, 97.0, 99.0], [105.0, 102.0, 98.0, 100.0]
    open_df.iloc[4], close_df.iloc[4:] = [96.0, 106.0, 103.0, 101.0], [95.0, 107.0, 104.0, 102.0]
    extra = {"top_k": 3, "weighting": {"scheme": "raw_score"}} if branch == "overlay" else ({"top_k": 1, "allow_short": True} if branch == "long_short" else {"top_k": 2})
    runner = VectorBTBacktestRunner({"top_k_strategy": {"score_source": "input_factor", "enable_tday_filter": False, "cost_rate": 0.001, "slippage": 0.0005, "init_cash": 100_000.0, **extra}})
    runner.buy_cost_rate, runner.sell_cost_rate, runner.cost_rate = 0.001, 0.0025, 0.001
    assert runner.buy_cost_rate == 0.001 and runner.sell_cost_rate == 0.0025
    weights = compute_target_weights(runner, scores, close_df, {}, [dates[i].to_pydatetime() for i in (1, 2, 4)], open_df=open_df)
    call_seq = runner._last_call_seq
    assert call_seq is not None and call_seq.shape == weights.shape and call_seq.dtype == np.int64 and "call_seq" not in weights.attrs
    for r in range(len(dates)):
        assert np.array_equal(np.sort(call_seq[r]), np.arange(len(cols), dtype=np.int64))
    if branch == "overlay":
        assert weights.iloc[2, 0] > 0.0 and list(call_seq[2]).index(0) < min(list(call_seq[2]).index(2), list(call_seq[2]).index(3))
    pf_auto, pf_exp = _sim_runner(weights, close_df, open_df, runner, None), _sim_runner(weights, close_df, open_df, runner, call_seq)
    _assert_vbt_parity(pf_auto, pf_exp)
    orders = pf_exp.orders.records_readable
    assert len(orders) > 0
    rates = orders["Fees"] / (orders["Size"] * orders["Price"])
    assert np.allclose(rates[orders["Side"] == "Buy"], 0.001, atol=1e-12) and np.allclose(rates[orders["Side"] == "Sell"], 0.0025, atol=1e-12)


def test_call_seq_partial_fill_near_tie_2169_ce1(monkeypatch: pytest.MonkeyPatch) -> None:
    """B1 regression (I6/CE-1): Explicit call_seq matches auto order sequence after slippage/fee partial fills."""
    d = pd.bdate_range("2024-02-01", periods=4)
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(d, d[0], d[-1]))
    f, p = pd.DataFrame([[1.0, 1.0, 1.0]] + [[1.0, 1.0, 0.99999]] * 3, index=d, columns=list("ABC")), pd.DataFrame(100.0, index=d, columns=list("ABC"))
    r = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 3, "score_source": "input_factor", "enable_tday_filter": False, "slippage": 0.005, "init_cash": 100_000.0, "weighting": {"scheme": "raw_score"}}})
    r.buy_cost_rate, r.sell_cost_rate, r.cost_rate = 0.001, 0.0025, 0.001
    w = compute_target_weights(r, f, p, {}, list(d[1:]), open_df=p)
    _assert_vbt_parity(_sim_runner(w, p, p, r, None), _sim_runner(w, p, p, r, r._last_call_seq))


@pytest.mark.parametrize("case_id", ["ties_nan_inf_negzero", "int_index_nullable", "large_int64", "empty_and_all_nan"])
def test_fast_rank_scores_matches_strategy_kernel_2169_ce3(case_id: str) -> None:
    """CE-3 (I5): Local ranking matches frozen utils.strategy_kernel.rank_scores bit-for-bit, including int64 >2**53."""
    if case_id == "ties_nan_inf_negzero":
        scores = pd.Series([1.0, 1.0, 0.0, -0.0, np.nan, np.inf, -np.inf, 1.0, -0.0], index=["S10", "S2", "B", "A", "Z", "INF1", "NINF", "S1", "C"])
    elif case_id == "int_index_nullable":
        scores = pd.Series([1, pd.NA, 1, 2], index=[10, 3, 2, 5], dtype="Int64")
    elif case_id == "large_int64":
        scores = pd.Series([2**53, 2**53 + 1], index=["A", "B"], dtype="int64")
        assert rank_scores(scores) == ["B", "A"]
    else:
        for s in (pd.Series(dtype=float), pd.Series([np.nan, np.nan], index=["A", "B"])):
            assert _fast_rank_scores(s) == rank_scores(s)
        return
    assert _fast_rank_scores(scores) == rank_scores(scores)


def test_reentry_and_future_tampering_causality_2169_ce4(monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-4 (I1/I4): Dynamic pool enter->exit/pause->re-enter, truncation, and future tampering preserve prefix weights/call_seq/orders."""
    dates, cols = pd.bdate_range("2024-03-01", periods=10), ["A", "B", "C", "D"]
    scores = pd.DataFrame(np.tile([4.0, 3.0, 2.0, 1.0], (10, 1)), index=dates, columns=cols)
    close_df = pd.DataFrame(100.0 + np.arange(10)[:, None] * [1.0, 0.5, 0.2, 0.1], index=dates, columns=cols)
    open_df = close_df.copy()
    open_df.loc[dates[3], "A"] = np.nan
    pools = {dates[0].strftime("%Y-%m-%d"): cols, dates[3].strftime("%Y-%m-%d"): ["B", "C", "D"], dates[6].strftime("%Y-%m-%d"): cols}
    rebal, cutoff = [dates[i].to_pydatetime() for i in (1, 3, 6, 8)], dates[6]
    tampered_scores, tampered_close, tampered_open = scores.copy(), close_df.copy(), open_df.copy()
    tampered_scores.loc[dates > cutoff], tampered_close.loc[dates > cutoff], tampered_open.loc[dates > cutoff] = -1e6, close_df.loc[dates > cutoff] * 1e4, np.nan
    cfg = {"top_k_strategy": {"top_k": 2, "score_source": "input_factor", "enable_tday_filter": False, "init_cash": 100_000.0}}

    def _run_case(f: pd.DataFrame, p: pd.DataFrame, o: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        ds = f.index
        monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(ds, ds[0], ds[-1]))
        r = VectorBTBacktestRunner(cfg)
        w = compute_target_weights(r, f, p, pools, [x for x in rebal if x <= ds[-1]], open_df=o)
        return w, r._last_call_seq, _sim_runner(w, p, o, r, r._last_call_seq).orders.records_readable

    a, ca, oa = _run_case(scores, close_df, open_df)
    b, cb, ob = _run_case(scores.loc[:cutoff], close_df.loc[:cutoff], open_df.loc[:cutoff])
    c, cc, oc = _run_case(tampered_scores, tampered_close, tampered_open)
    for w, cs, orders in ((b, cb, ob), (c, cc, oc)):
        pd.testing.assert_frame_equal(a.loc[:cutoff], w.loc[:cutoff])
        np.testing.assert_array_equal(ca[:7], cs[:7])
        pd.testing.assert_frame_equal(oa[oa.Timestamp <= cutoff], orders[orders.Timestamp <= cutoff])
    assert pd.isna(a.loc[dates[3], "A"]) and a.loc[dates[4], "A"] == 0.0 and a.loc[dates[6], "A"] == pytest.approx(51024.08931660347, abs=1e-9)


def test_degenerate_wide_and_guard_boundaries_2169_ce5(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """CE-5: All-NaN day, empty pool, 200-col call_seq permutation validity, skip_liquidation, and guards."""
    dates = pd.bdate_range("2024-04-01", periods=10)
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]))
    monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path))
    monkeypatch.delenv("QUANT_DEBUG_OUTPUTS", raising=False)
    diag_calls: list[str] = []
    import factor_synthesis.vectorbt_adapter.portfolio_policy as policy_mod
    orig_open_diag = policy_mod.open_diagnostic
    monkeypatch.setattr(policy_mod, "open_diagnostic", lambda name, *a, **k: diag_calls.append(name) or orig_open_diag(name, *a, **k))

    cols, rng = [f"S{i:03d}" for i in range(200)], np.random.default_rng(7)
    scores, prices = pd.DataFrame(rng.normal(size=(10, 200)), index=dates, columns=cols), pd.DataFrame(100.0 + rng.uniform(0, 5, (10, 200)), index=dates, columns=cols)
    scores.iloc[3] = np.nan
    pools, rebal = {dates[0].strftime("%Y-%m-%d"): cols, dates[6].strftime("%Y-%m-%d"): []}, [dates[i].to_pydatetime() for i in (1, 4, 6, 8)]
    runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 5, "score_source": "input_factor", "enable_tday_filter": False, "init_cash": 100_000.0}, "calendar_filters": {"skip_months": ["04-03:04-04"]}})
    assert runner.portfolio_audit_enabled is False and runner.diagnostics_output_dir is None
    w = compute_target_weights(runner, scores, prices, pools, rebal, open_df=prices)
    cs = runner._last_call_seq
    assert cs is not None and cs.shape == (10, 200) and cs.dtype == np.int64 and not diag_calls
    expected = np.arange(200, dtype=np.int64)
    for r in range(10):
        assert np.array_equal(np.sort(cs[r]), expected)
        fc = int(w.iloc[r].notna().sum())
        if 0 < fc < 200:
            assert w.iloc[r, cs[r, :fc]].notna().all() and w.iloc[r, cs[r, fc:]].isna().all()
    assert (w.iloc[0] == 0.0).all() and is_sanitized_execution_prices(prices)
    bad = prices.copy()
    bad.iloc[0, 0] = -1.0
    assert not is_sanitized_execution_prices(bad)
    sub_r = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 4, "cost_rate": 0.0, "init_cash": 100_000.0}})
    _assert_vbt_parity(_sim_runner(w.iloc[:, :4], prices.iloc[:, :4], prices.iloc[:, :4], sub_r, None, fees=None),
                       _sim_runner(w.iloc[:, :4], prices.iloc[:, :4], prices.iloc[:, :4], sub_r, cs, fees=None))


@pytest.mark.parametrize("empty", [False, True])
def test_call_seq_single_and_empty_tradeable_2169_ce5(monkeypatch: pytest.MonkeyPatch, empty: bool) -> None:
    """CE-5: Single-stock universe and empty tradeable pool produce exact target weights and (T, 1) call_seq."""
    d = pd.bdate_range("2024-04-01", periods=4)
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(d, d[0], d[-1]))
    f, p = pd.DataFrame([1.0, np.nan, 1.0, 1.0], index=d, columns=["A"]), pd.DataFrame(100.0, index=d, columns=["A"])
    r = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1, "score_source": "input_factor", "enable_tday_filter": True, "cost_rate": 0.0}})
    monkeypatch.setattr(r, "_filter_tradeable_stocks", lambda date, stocks, **k: [] if empty else stocks)
    w = compute_target_weights(r, f, p, {}, list(d[1:]), open_df=p)
    np.testing.assert_array_equal(w.to_numpy().ravel(), [np.nan] * 4 if empty else [0.0, 100_000.0, 0.0, 100_000.0])
    np.testing.assert_array_equal(r._last_call_seq, np.zeros((4, 1), dtype=np.int64))


@pytest.mark.parametrize("method", ["zscore", "winsorize_zscore", "raw_zscore", "rank_zscore", "rank", "binning", "gauss_rank", "none"])
def test_vectorized_preprocess_cs_matrix_parity_2172_ce1(method: str) -> None:
    """CE-1 (I5): Vectorized matrix preprocessing matches strategy_kernel across all 7 CS methods and edge cases."""
    cfg = {"_winsorize_percentile": 0.05, "_binning_n_bins": 5}
    vectors = [
        [5.0], [np.nan], [np.inf], [1.0, 3.0], [2.0, 2.0], [1.0, np.inf],
        [np.nan, np.nan, np.nan, np.nan], [3.0, 3.0, 3.0, 3.0, 3.0], [3.0, np.nan, 3.0, 3.0, np.nan],
        [1.0, 1.0, 1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0],
        [-np.inf, -1e9, 0.0, 1.0, 2.0, np.nan, 1e9, np.inf],
        [0.4, -1.2, 3.1, 0.4, np.nan, -0.7, 2.5, 1.8, -2.0, 0.9],
    ]
    for vec in vectors:
        mat = np.asarray(vec, dtype=np.float64)[:, None]
        actual = preprocess_cs_matrix(mat, ["f0"], {**cfg, "f0": method}, default_method="zscore")[:, 0]
        expected = preprocess_cross_section_series(pd.Series(vec, dtype=float), method, cfg).to_numpy(dtype=np.float64)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12, equal_nan=True)
        if method != "none":
            assert not np.isinf(actual).any()
            nan_mat = np.where(np.isfinite(mat), mat, np.nan)
            ref_nan = preprocess_cs_matrix(nan_mat, ["f0"], {**cfg, "f0": method}, default_method="zscore")[:, 0]
            np.testing.assert_allclose(actual, ref_nan, rtol=0.0, atol=1e-12, equal_nan=True)

    # Multi-column heterogeneous batch check for N=10.
    mat_10 = np.column_stack([vectors[-1], [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0], np.full(10, np.nan)])
    batch = preprocess_cs_matrix(mat_10, ["f0", "f1", "f2"], {**cfg, "ALL": method}, default_method="zscore")
    for j in range(3):
        ref = preprocess_cross_section_series(pd.Series(mat_10[:, j], dtype=float), method, cfg).to_numpy(dtype=np.float64)
        np.testing.assert_allclose(batch[:, j], ref, rtol=0.0, atol=1e-12, equal_nan=True)


def _build_scoring_store_env(tmp_dir: Path, *, seed: int = 11, tamper_after: int | None = None) -> dict[str, Any]:
    from factor_synthesis.factor_reader import FactorReader, PreloadedFactorPanelCache
    from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
    from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash

    tmp_dir.mkdir(parents=True, exist_ok=True)
    dates, stocks, factors = pd.bdate_range("2024-05-01", periods=15), ["A", "B", "C", "D", "E", "F"], ["f_rank", "f_win", "f_bin", "f_blend"]
    csv_path = tmp_dir / "daily_bars.csv"
    pd.DataFrame([{"symbol": s, "time": (ts + pd.Timedelta(hours=15)).isoformat(), "open": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i, "close": 100.0 + i, "volume": 1000.0} for i, ts in enumerate(dates) for s in stocks]).to_csv(csv_path, index=False)
    cfg = {
        "schema_version": 1, "slot_id": "inv_daily_b3",
        "calendar": {"provider": "custom_sessions", "options": {"calendar_id": "cn_equity", "start": str(dates[0].date()), "end": str(dates[-1].date()), "custom_sessions": {"timezone": "UTC", "weekdays": [0, 1, 2, 3, 4], "segments": [{"open": "09:30", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0}]}}},
        "bar_feed": {"provider": "csv_files", "options": {"paths": [csv_path.name], "frequency": "1d", "timestamp_anchor": "bar_end", "source_timezone": "UTC", "volume_mode": "interval", "data_version": "v1", "column_mapping": {"symbol": "instrument_id", "time": "timestamp", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}}},
        "universe": {"provider": "static", "options": {"instruments": {s: {"asset_class": "equity", "currency": "CNY"} for s in stocks}, "universes": {"all": stocks}}},
        "aux_features": {"provider": "none"}, "microstructure": {"provider": "open"},
        "execution_profile": {"entry_price_field": "open", "exit_price_field": "open", "min_entry_offset_bars": 1, "exit_adjustment": 0, "return_unit": "decimal", "gap_rule": "endpoints_only", "boundary_policy": "cross_session", "allow_short": False, "commission_bps": 0.0, "sell_tax_bps": 0.0, "slippage_bps": 0.0, "benchmark_instrument": None},
    }
    slot, store, rng = build_declarative_slot(SlotConfig.from_mapping(cfg), base_dir=tmp_dir), MarketFactorValueStore(tmp_dir / "store"), np.random.default_rng(seed)
    mdb, rows, idents = slot_market_db_identity(slot), slot.calendar.bar_grid("1d", str(dates[0].date()), str(dates[-1].date())).merge(pd.DataFrame({"instrument_id": stocks}), how="cross"), {}
    fp = bind_market_db_fingerprint({"v": 1}, mdb)
    for fname in factors:
        ident, payload = compute_factor_identity_hash(factor_id=fname, factor_class="tests.B3Factor", source_sha256="a" * 64, params={}, frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session", calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id, slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint=fp, code_version="syn")
        vals = np.round(rng.normal(size=len(rows)), 0) if fname == "f_bin" else rng.normal(size=len(rows))
        vals[rows["session_id"].eq(str(dates[4].date())) & rows["instrument_id"].eq("C")] = np.nan
        if tamper_after is not None:
            vals[rows["session_id"] > str(dates[tamper_after].date())] = 1e6
        store.append_factor_values(rows.assign(factor_id=fname, factor_identity_hash=ident, frequency="1d", session_view="ETH", factor_value=vals, source_build_id="fx", calendar_hash=slot.calendar.calendar_hash, code_version="syn", created_at=pd.Timestamp("2024-06-01", tz="UTC"), batch_id="fx"), identity_record=build_identity_record(factor_identity_hash=ident, payload=payload, code_version_source="test"), calendar=slot.calendar)
        idents[fname] = ident
    preloaded, trunc_preloaded = PreloadedFactorPanelCache(), PreloadedFactorPanelCache()
    FactorReader(str(tmp_dir / "dummy.duckdb"), factor_values_store=store, slot=slot, factor_identities=idents, panel_cache=preloaded).get_multiple_factors(factors, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks)
    FactorReader(str(tmp_dir / "dummy.duckdb"), factor_values_store=store, slot=slot, factor_identities=idents, panel_cache=trunc_preloaded).get_multiple_factors(factors, str(dates[0].date()), str(dates[9].date()), stock_pool=stocks)
    return {"slot": slot, "store": store, "idents": idents, "preloaded": preloaded, "trunc_preloaded": trunc_preloaded, "dates": dates, "stocks": stocks, "factors": factors, "price_df": pd.DataFrame({s: 100.0 + np.arange(len(dates)) * (0.5 + 0.1 * j) for j, s in enumerate(stocks)}, index=dates)}


@pytest.fixture(scope="module")
def b3_scoring_envs(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Any]]:
    root = tmp_path_factory.mktemp("b3-scoring")
    return _build_scoring_store_env(root / "base"), _build_scoring_store_env(root / "tamper", tamper_after=9)


def _write_test_bundle(path: Path, bundle_kind: str, dates: pd.DatetimeIndex, *, tamper_future: bool = False) -> Path:
    std_map = {"f_rank": "rank_zscore", "f_win": "winsorize_zscore", "f_bin": "binning", "f_blend": "zscore"}
    train_ends = [str(dates[0].date()), str(dates[5].date()), str(dates[10].date())]
    if bundle_kind == "linear":
        models = [
            {"train_end": train_ends[0], "weights": {"f_rank": 0.6, "f_win": 0.4, "f_bin": 0.2}, "intercept": 0.0, "standardize": True, "standardization_method": std_map, "postprocess_cs_standardize": True, "blend_with_original_ratio": 0.25, "blend_weights": {"f_blend": 1.0}},
            {"train_end": train_ends[1], "weights": {"f_rank": 0.3, "f_win": -0.5, "f_bin": 0.4}, "intercept": 0.1, "standardize": True, "standardization_method": std_map, "postprocess_cs_standardize": True, "blend_with_original_ratio": 0.0, "blend_weights": {}},
            {"train_end": train_ends[2], "weights": {"f_rank": -999.0 if tamper_future else -0.4, "f_win": 0.7, "f_bin": -0.2}, "intercept": 0.0, "standardize": True, "standardization_method": std_map, "postprocess_cs_standardize": True, "blend_with_original_ratio": 0.0, "blend_weights": {}},
        ]
        payload = {"index": {"models": models}}
    else:
        lgb = pytest.importorskip("lightgbm")
        rng, models, model_strs = np.random.default_rng(7), [], {}
        for wi, te in enumerate(train_ends):
            X = rng.normal(size=(30, 3))
            y = (-100.0 if (tamper_future and wi == 2) else (1.0 if wi % 2 == 0 else -1.0)) * (X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2])
            booster = lgb.train({"objective": "regression", "num_leaves": 4, "min_data_in_leaf": 2, "verbose": -1, "num_threads": 1}, lgb.Dataset(X, y), num_boost_round=3)
            mf = f"m_{wi}.txt"
            model_strs[mf] = booster.model_to_string()
            models.append({"train_end": te, "model_file": mf, "feature_names": ["f_rank", "f_win", "f_bin"], "standardization_method": std_map, "postprocess_cs_standardize": True, "blend_with_original_ratio": 0.3 if wi == 0 else 0.0, "blend_weights": {"f_blend": 1.0} if wi == 0 else {}})
        payload = {"index": {"models": models}, "models": model_strs}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _b3_runner(env: dict[str, Any], bp: Path, cfg: dict[str, Any] | None = None, **kw: Any) -> VectorBTBacktestRunner:
    return VectorBTBacktestRunner(cfg or {"top_k_strategy": {"top_k": 2, "enable_tday_filter": False}}, bundle_path=str(bp), slot=env["slot"], frequency="1d", factor_values_store=env["store"], factor_identities=env["idents"], **kw)


def _tiny_lgb_bundle(path: Path, model_extra: dict[str, Any] | None = None, *, seed: int = 0) -> tuple[Any, dict[str, Any], Path]:
    lgb = pytest.importorskip("lightgbm")
    X = np.random.default_rng(seed).normal(size=(16, 2))
    bst = lgb.train({"objective": "regression", "num_leaves": 4, "min_data_in_leaf": 2, "verbose": -1, "num_threads": 1}, lgb.Dataset(X, X[:, 0]), num_boost_round=2)
    m = {"train_end": "2024-01-01", "model_file": "m.txt", "feature_names": ["f0", "f1"], "standardization_method": {"ALL": "zscore"}, **(model_extra or {})}
    path.write_text(json.dumps({"index": {"models": [m]}, "models": {"m.txt": bst.model_to_string()}}), encoding="utf-8")
    return lgb, m, path


@pytest.mark.parametrize("bundle_kind", ["linear", "lightgbm"])
def test_rolling_window_batch_and_causality_2172_ce2(b3_scoring_envs: tuple[dict[str, Any], dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle_kind: str) -> None:
    """CE-2 (I1): Rolling train_end < asof boundary, window-batched LGB predict count, truncation, and future tampering invariance."""
    env, tamper_env = b3_scoring_envs
    dates, price_df = env["dates"], env["price_df"]
    bundle, bundle_tamper = _write_test_bundle(tmp_path / f"{bundle_kind}.json", bundle_kind, dates), _write_test_bundle(tmp_path / f"{bundle_kind}_t.json", bundle_kind, dates, tamper_future=True)
    rebal, cfg = [dates[i].to_pydatetime() for i in (2, 3, 5, 6, 7, 10, 11, 13, 14)], {"top_k_strategy": {"top_k": 3, "enable_tday_filter": False, "init_cash": 100_000.0}}
    predict_calls, scores_by_runner = [], {}
    orig_get = VectorBTBacktestRunner._get_synthesis_score
    monkeypatch.setattr(VectorBTBacktestRunner, "_get_synthesis_score", lambda self, ds, sl: (res := orig_get(self, ds, sl), scores_by_runner.setdefault(id(self), {}).__setitem__(ds, res[0].copy()))[0])
    if bundle_kind == "lightgbm":
        import lightgbm as lgb
        orig_predict = lgb.Booster.predict
        monkeypatch.setattr(lgb.Booster, "predict", lambda self, data, *a, **kw: (predict_calls.append(len(data)), orig_predict(self, data, *a, **kw))[1])

    r_fast, r_ref = _b3_runner(env, bundle, cfg, preloaded_factor_cache=env["preloaded"]), _b3_runner(env, bundle, cfg, preloaded_factor_cache=None)
    w_fast = compute_target_weights(r_fast, price_df, price_df, {}, rebal, open_df=price_df)
    assert r_fast._batch_score_lookup is None and (bundle_kind != "lightgbm" or len(predict_calls) == 3)
    w_ref = compute_target_weights(r_ref, price_df, price_df, {}, rebal, open_df=price_df)
    np.testing.assert_allclose(w_fast.to_numpy(float), w_ref.to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)
    assert set(scores_by_runner[id(r_fast)]) == set(scores_by_runner[id(r_ref)])
    for ds, sf in scores_by_runner[id(r_fast)].items():
        pd.testing.assert_series_equal(sf.sort_index(), scores_by_runner[id(r_ref)][ds].sort_index(), rtol=0.0, atol=1e-12)

    cutoff = dates[9]
    r_trunc = _b3_runner(env, bundle, cfg, preloaded_factor_cache=env["trunc_preloaded"])
    w_trunc = compute_target_weights(r_trunc, price_df.loc[:cutoff], price_df.loc[:cutoff], {}, [d for d in rebal if d <= cutoff.to_pydatetime()], open_df=price_df.loc[:cutoff])
    r_tamp = _b3_runner(tamper_env, bundle_tamper, cfg, preloaded_factor_cache=tamper_env["preloaded"])
    w_tamp = compute_target_weights(r_tamp, price_df, price_df, {}, rebal, open_df=price_df)
    pd.testing.assert_frame_equal(w_fast.loc[:cutoff], w_trunc, rtol=0.0, atol=1e-12)
    pd.testing.assert_frame_equal(w_fast.loc[:cutoff], w_tamp.loc[:cutoff], rtol=0.0, atol=1e-12)
    prefix = scores_by_runner[id(r_trunc)]
    assert len(prefix) == sum(d <= cutoff.to_pydatetime() for d in rebal)
    for ds, st in prefix.items():
        sf = scores_by_runner[id(r_fast)][ds].sort_index()
        for s in (st, scores_by_runner[id(r_tamp)][ds]):
            pd.testing.assert_series_equal(s.sort_index(), sf, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("bundle_kind", ["linear", "lightgbm"])
def test_dynamic_pool_reentry_cross_section_isolation_2172_ce3(b3_scoring_envs: tuple[dict[str, Any], dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle_kind: str) -> None:
    """CE-3 (I4): Dynamic pool changes and re-entry within the same rolling window never leak off-pool values into CS standardization."""
    env, _ = b3_scoring_envs
    dates, price_df = env["dates"], env["price_df"]
    bundle = _write_test_bundle(tmp_path / f"{bundle_kind}_dyn.json", bundle_kind, dates)
    pools = {str(dates[0].date()): ["A", "B", "C", "D"], str(dates[3].date()): ["B", "C", "D", "E"], str(dates[7].date()): ["A", "B", "E", "F"]}
    rebal, cfg = [dates[i].to_pydatetime() for i in (2, 3, 4, 8)], {"top_k_strategy": {"top_k": 2, "enable_tday_filter": False, "init_cash": 100_000.0}}
    scores_by_runner: dict[int, dict[str, pd.Series]] = {}
    orig_get = VectorBTBacktestRunner._get_synthesis_score
    monkeypatch.setattr(VectorBTBacktestRunner, "_get_synthesis_score", lambda self, ds, sl: (res := orig_get(self, ds, sl), scores_by_runner.setdefault(id(self), {}).__setitem__(ds, res[0].copy()))[0])
    r_fast, r_ref = _b3_runner(env, bundle, cfg, preloaded_factor_cache=env["preloaded"]), _b3_runner(env, bundle, cfg, preloaded_factor_cache=None)
    np.testing.assert_allclose(compute_target_weights(r_fast, price_df, price_df, pools, rebal, open_df=price_df).to_numpy(float), compute_target_weights(r_ref, price_df, price_df, pools, rebal, open_df=price_df).to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)
    for ds, sf in scores_by_runner[id(r_fast)].items():
        np.testing.assert_allclose(sf.sort_index().to_numpy(float), scores_by_runner[id(r_ref)][ds].sort_index().to_numpy(float), rtol=0.0, atol=1e-12)


def test_alignment_ts_fallback_and_frozen_runtime_2172_ce4(b3_scoring_envs: tuple[dict[str, Any], dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-4 (I5): Alignment snapshots, verbose_alignment, and time_series_* safely fall back; frozen_runtime_hashes stays intact."""
    from targets.jq_cloud.compiler import frozen_runtime_hashes

    hashes = frozen_runtime_hashes()
    assert set(hashes) == {"factor_base.py.txt", "jq_factor_adapter.py.txt"} and all(len(h) == 64 for h in hashes.values())
    env, _ = b3_scoring_envs
    dates, price_df, rebal = env["dates"], env["price_df"], [env["dates"][i].to_pydatetime() for i in (3, 7)]
    bundle_align = _write_test_bundle(tmp_path / "linear_align.json", "linear", dates)
    for bk in ("linear", "lightgbm"):
        b_path = bundle_align if bk == "linear" else _write_test_bundle(tmp_path / "lgb_align.json", "lightgbm", dates)
        r_align = _b3_runner(env, b_path, preloaded_factor_cache=env["preloaded"], save_alignment_data=True, alignment_output_dir=str(tmp_path / f"al_{bk}"), experiment_name=f"ce4_{bk}")
        r_align_ref = _b3_runner(env, b_path, preloaded_factor_cache=None, save_alignment_data=True, alignment_output_dir=str(tmp_path / f"al_{bk}_ref"), experiment_name=f"ce4_{bk}_ref")
        snaps, snaps_ref = [], []
        monkeypatch.setattr(r_align._alignment_writer, "add_rebalance_snapshot", lambda **kw: snaps.append(kw))
        monkeypatch.setattr(r_align_ref._alignment_writer, "add_rebalance_snapshot", lambda **kw: snaps_ref.append(kw))
        compute_target_weights(r_align, price_df, price_df, {}, rebal, open_df=price_df)
        compute_target_weights(r_align_ref, price_df, price_df, {}, rebal, open_df=price_df)
        assert len(snaps) == 2 == len(snaps_ref)
        for s, sr in zip(snaps, snaps_ref):
            assert s["raw_factors"] is not None and s["processed_factors"] is not None
            pd.testing.assert_frame_equal(s["raw_factors"].sort_index(), sr["raw_factors"].sort_index(), rtol=0.0, atol=1e-12)
            pd.testing.assert_frame_equal(s["processed_factors"].sort_index(), sr["processed_factors"].sort_index(), rtol=0.0, atol=1e-12)
            pd.testing.assert_series_equal(s["composite_scores"].sort_index(), sr["composite_scores"].sort_index(), rtol=0.0, atol=1e-12)

    r_verbose = _b3_runner(env, bundle_align, {"top_k_strategy": {"top_k": 2, "enable_tday_filter": False}, "logging": {"verbose_alignment": True}}, preloaded_factor_cache=env["preloaded"], diagnostics_output_dir=str(tmp_path / "diag_out"))
    w_verbose = compute_target_weights(r_verbose, price_df, price_df, {}, rebal, open_df=price_df)
    assert (tmp_path / "diag_out" / "local_factor_values.txt").is_file()
    w_ref = compute_target_weights(_b3_runner(env, bundle_align, preloaded_factor_cache=None), price_df, price_df, {}, rebal, open_df=price_df)
    np.testing.assert_allclose(w_verbose.to_numpy(float), w_ref.to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)

    ts_bundle = tmp_path / "ts_bundle.json"
    ts_bundle.write_text(json.dumps({"index": {"models": [{"train_end": str(dates[0].date()), "weights": {"f_rank": 1.0}, "standardize": True, "standardization_method": {"f_rank": "time_series_zscore", "_ts_window": 3, "_ts_min_periods": 2}, "postprocess_cs_standardize": False}]}}), encoding="utf-8")
    np.testing.assert_allclose(
        compute_target_weights(_b3_runner(env, ts_bundle, preloaded_factor_cache=env["preloaded"]), price_df, price_df, {}, [dates[6].to_pydatetime()], open_df=price_df).to_numpy(float),
        compute_target_weights(_b3_runner(env, ts_bundle, preloaded_factor_cache=None), price_df, price_df, {}, [dates[6].to_pydatetime()], open_df=price_df).to_numpy(float),
        rtol=0.0, atol=1e-12, equal_nan=True,
    )
    assert frozen_runtime_hashes() == hashes


def test_scale_invariance_and_booster_cache_count_2172_ce5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-5 (I7): Positive linear scaling invariance and lgb.Booster parsed W=2 times across R=20 rebalance dates."""
    lgb = pytest.importorskip("lightgbm")
    base_mat, cfg = np.array([[1.0, 10.0, 2.0], [3.0, 5.0, 8.0], [2.0, 20.0, 4.0], [4.0, 15.0, 6.0], [5.0, 25.0, 1.0]]), {"f0": "zscore", "f1": "rank_zscore", "f2": "gauss_rank"}
    ref = preprocess_cs_matrix(base_mat, ["f0", "f1", "f2"], cfg, default_method="zscore")
    for k in (0.01, 3.7, 100.0):
        np.testing.assert_allclose(preprocess_cs_matrix(base_mat * k, ["f0", "f1", "f2"], cfg, default_method="zscore"), ref, rtol=0.0, atol=1e-12)

    dates, rng, bundle_data = pd.bdate_range("2024-01-02", periods=22), np.random.default_rng(19), {"index": {"models": []}, "models": {}}
    for wi, te in enumerate((str(dates[0].date()), str(dates[10].date()))):
        X = rng.normal(size=(24, 2))
        mf = f"w_{wi}.txt"
        bundle_data["models"][mf] = lgb.train({"objective": "regression", "num_leaves": 4, "min_data_in_leaf": 2, "verbose": -1, "num_threads": 1}, lgb.Dataset(X, X[:, 0] - X[:, 1]), num_boost_round=2).model_to_string()
        bundle_data["index"]["models"].append({"train_end": te, "model_file": mf, "feature_names": ["f0", "f1"], "standardization_method": {"ALL": "zscore"}})
    bpath = tmp_path / "booster_cache.json"
    bpath.write_text(json.dumps(bundle_data), encoding="utf-8")
    orig_booster, calls = lgb.Booster, {"n": 0}
    monkeypatch.setattr(lgb, "Booster", lambda *a, **kw: (calls.__setitem__("n", calls["n"] + 1), orig_booster(*a, **kw))[1])
    runner = VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bpath))
    for d in dates[1:21]:
        ds = str(d.date())
        b_cached = runner._load_lgb_booster_for_date(ds)
        probe = rng.normal(size=(4, 2))
        np.testing.assert_array_equal(b_cached.predict(probe), orig_booster(model_str=bundle_data["models"][runner._get_model_for_date(ds)["model_file"]]).predict(probe))
    assert calls["n"] == 2


def _make_b3_mem_env(dates: pd.DatetimeIndex, stocks: list[str], arrays: dict[str, np.ndarray]):
    from factor_synthesis.factor_reader import PreloadedFactorPanelCache, _CachedPanelEntry
    cache = PreloadedFactorPanelCache()
    entry = _CachedPanelEntry(store_root="m", slot_id="s", frequency="1d", session_view="ETH", resolved_session_views=frozenset({"ETH"}), market_db={}, factor_identities={}, hash_to_factor_ids={}, ambiguous_if_unpinned=frozenset(), covered_factors=frozenset(arrays), bounds_kind="session", covered_start_ts=dates[0], covered_end_ts=dates[-1], is_utc_axis=False, covered_instruments=frozenset(stocks), store_stamp=(None, None), market_factor_inputs=None, dates=dates, bar_sessions=dates, date_pos={ts: i for i, ts in enumerate(dates)}, stocks=pd.Index(stocks), stock_pos={s: i for i, s in enumerate(stocks)}, arrays=arrays, present={k: np.ones_like(v, dtype=bool) for k, v in arrays.items()})
    class _MemLoader:
        _market_store = object()
        def __init__(self, c): self._preloaded_factor_cache = c
        def _is_session_key(self, d): return True
        def _match_preloaded(self, *a, **kw): return entry
        def load_factors(self, ds, sl, fl): return pd.DataFrame({f: arrays[f][entry.date_pos[pd.Timestamp(ds)], [entry.stock_pos[s] for s in sl]] for f in fl}, index=sl)
    return cache, entry, _MemLoader


def test_b3_cancellation_parity(tmp_path: Path) -> None:
    """B1: Linear and LGB-blend reductions match scalar pandas order under catastrophic cancellation."""
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import _score_lgb_window_batch, _score_linear_window_batch
    from utils.strategy_kernel import linear_signal
    stocks, d, arrays = ["S0", "S1", "S2"], pd.DatetimeIndex([pd.Timestamp("2024-01-02")]), {"f0": np.array([[1.1, 0.0, 1.2]]), "f1": np.array([[-1.1, 0.0, -1.2]]), "ft": np.array([[1e-16, 2e-16, 3e-16]])}
    cache, entry, loader_cls = _make_b3_mem_env(d, stocks, arrays)
    cmap, m_lin = (np.arange(3, dtype=np.intp), np.arange(3, dtype=np.intp)), {"weights": {"f0": 1.0, "f1": 1.0, "ft": 1.0}, "standardize": False, "postprocess_cs_standardize": False}
    np.testing.assert_array_equal(_score_linear_window_batch(cache, entry, loader_cls(cache), m_lin, [("2024-01-02", stocks, frozenset(stocks), cmap)])[("2024-01-02", frozenset(stocks))].to_numpy(), linear_signal(pd.DataFrame({k: v[0] for k, v in arrays.items()}, index=stocks), m_lin)[0].to_numpy())
    lgb, m_lgb, bp = _tiny_lgb_bundle(tmp_path / "b1_lgb.json", {"standardize": False, "postprocess_cs_standardize": False, "blend_with_original_ratio": 0.5, "blend_weights": {"f0": 1.0, "f1": 1.0, "ft": 1.0}})
    r_fast, r_ref = VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bp), preloaded_factor_cache=cache), VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bp))
    r_fast._factor_loader, r_ref._factor_loader = loader_cls(cache), loader_cls(None)
    np.testing.assert_array_equal(_score_lgb_window_batch(r_fast, cache, entry, r_fast._factor_loader, m_lgb, [("2024-01-02", stocks, frozenset(stocks), cmap)], lgb)[("2024-01-02", frozenset(stocks))].to_numpy(), r_ref._compute_lgb_prediction("2024-01-02", stocks)[0].to_numpy())


def test_b3_linear_pool_order_parity(tmp_path: Path) -> None:
    """B2: Linear batch scoring preserves runtime stock pool order under extreme cross-sectional variance."""
    stocks, dates = ["S3", "S0", "S1", "S2"], pd.bdate_range("2024-01-02", periods=4)
    cache, _, loader_cls = _make_b3_mem_env(dates, stocks, {"f0": np.array([[9999999999.996, 0.001, 0.002, 0.003]] * 4, dtype=np.float64)})
    bp = tmp_path / "b2.json"
    bp.write_text(json.dumps({"index": {"models": [{"train_end": "2024-01-01", "weights": {"f0": 1.0}, "standardize": True, "standardization_method": {"f0": "zscore"}, "postprocess_cs_standardize": True}]}}), encoding="utf-8")
    px, cfg = pd.DataFrame({s: [10.0, 10.1, 10.2, 10.3] for s in stocks}, index=dates), {"top_k_strategy": {"top_k": 2, "enable_tday_filter": False, "init_cash": 100_000.0}}
    r_fast, r_ref = VectorBTBacktestRunner(cfg, bundle_path=str(bp), frequency="1d", factor_db_path="m", preloaded_factor_cache=cache), VectorBTBacktestRunner(cfg, bundle_path=str(bp), frequency="1d", factor_db_path="m")
    r_fast._factor_loader, r_ref._factor_loader = loader_cls(cache), loader_cls(None)
    np.testing.assert_allclose(compute_target_weights(r_fast, px, px, {}, [dates[2].to_pydatetime()], open_df=px).to_numpy(float), compute_target_weights(r_ref, px, px, {}, [dates[2].to_pydatetime()], open_df=px).to_numpy(float), rtol=0.0, atol=0.0, equal_nan=True)


def test_b3_lgb_float32_fallback(tmp_path: Path) -> None:
    """B3: LightGBM float32 feature frames fall back to legacy scalar preprocessing."""
    _, _, bp = _tiny_lgb_bundle(tmp_path / "b3_f32.json", {"standardization_method": {"ALL": "raw_zscore"}}, seed=1)
    df32 = pd.DataFrame({"f0": np.array([1.0, 2.0, 4.0], dtype=np.float32), "f1": np.array([4.0, 2.0, 1.0], dtype=np.float32)}, index=["A", "B", "C"])
    r_c, r_n = VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bp)), VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bp))
    r_c._factor_loader, r_n._factor_loader = type("L1", (), {"_preloaded_factor_cache": object(), "load_factors": lambda *a, **k: df32})(), type("L2", (), {"_preloaded_factor_cache": None, "load_factors": lambda *a, **k: df32})()
    sc, proc_c, _ = r_c._compute_lgb_prediction("2024-01-02", ["A", "B", "C"], return_raw_factors=True)
    sn, proc_n, _ = r_n._compute_lgb_prediction("2024-01-02", ["A", "B", "C"], return_raw_factors=True)
    pd.testing.assert_series_equal(sc, sn, check_exact=True)
    pd.testing.assert_frame_equal(proc_c, proc_n, check_exact=True)
    for col in ("f0", "f1"):
        pd.testing.assert_series_equal(proc_c[col], preprocess_cross_section_series(df32[col], "raw_zscore"), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("method", ["zscore", "winsorize_zscore", "raw_zscore", "rank_zscore"])
def test_preprocess_cs_matrix_bit_exact_vs_kernel(method: str) -> None:
    """CB-4 (I5): Multi-column CS preprocessing matches strategy_kernel bit-for-bit without 2D reduction drift."""
    v11 = np.arange(11, dtype=float)[::-1].copy()
    v11[:2] = np.nan
    const8 = np.full(8, 5.0)
    const8[0] = np.nan
    rng = np.random.default_rng(0)
    w500 = rng.normal(size=500)
    w500[rng.random(500) < 0.1] = np.nan
    for col in (v11, const8, w500):
        got = preprocess_cs_matrix(np.column_stack([col, col, col]), ["a", "b", "c"], {"ALL": method}, default_method=method)
        ref = preprocess_cross_section_series(pd.Series(col), method, {}).to_numpy(float)
        for j in range(3):
            np.testing.assert_array_equal(got[:, j], ref)


def test_b3_lgb_zero_threshold_split_bit_exact_and_topk(tmp_path: Path) -> None:
    """CB-4 (I5): Zero-threshold (~1e-35) LightGBM splits match legacy scalar scoring bit-for-bit with identical TopK."""
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import _score_lgb_window_batch

    lgb = pytest.importorskip("lightgbm")
    X_tr = np.array([[-1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    y_tr = np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    bst = lgb.train({"objective": "regression", "min_data_in_leaf": 1, "min_data_in_bin": 1, "num_leaves": 2, "learning_rate": 1.0, "verbosity": -1, "num_threads": 1}, lgb.Dataset(X_tr, y_tr), num_boost_round=1)
    m_str = bst.model_to_string()
    thresholds = [float(t) for line in m_str.splitlines() if line.startswith("threshold=") for t in line.split("=", 1)[1].split("||")]
    assert thresholds and any(0.0 < abs(t) <= 1e-34 for t in thresholds)
    assert bst.predict(np.array([[0.0, 0.0]]))[0] != bst.predict(np.array([[3.6e-16, 0.0]]))[0]

    d = "2024-01-02"
    stocks = [f"S{i:02d}" for i in range(11)]
    v11 = np.arange(11, dtype=float)[::-1].copy()
    v11[:2] = np.nan
    cache, entry, loader_cls = _make_b3_mem_env(pd.DatetimeIndex([d]), stocks, {"f0": v11[None, :], "f1": np.arange(11, dtype=float)[None, :]})
    model = {"train_end": "2024-01-01", "model_file": "m", "feature_names": ["f0", "f1"], "standardization_method": {"ALL": "rank_zscore"}, "postprocess_cs_standardize": False}
    bp = tmp_path / "lgb_zero_thresh.json"
    bp.write_text(json.dumps({"index": {"models": [model]}, "models": {"m": m_str}}), encoding="utf-8")

    r_fast, r_ref = VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bp), preloaded_factor_cache=cache), VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bp))
    r_fast._factor_loader, r_ref._factor_loader = loader_cls(cache), loader_cls(None)
    cmap = (np.arange(11, dtype=np.intp), np.arange(11, dtype=np.intp))
    batch_s = _score_lgb_window_batch(r_fast, cache, entry, r_fast._factor_loader, model, [(d, stocks, frozenset(stocks), cmap)], lgb)[(d, frozenset(stocks))]
    ref_s = r_ref._compute_lgb_prediction(d, stocks)[0]
    np.testing.assert_array_equal(batch_s.to_numpy(float), ref_s.to_numpy(float))
    assert rank_scores(batch_s)[:5] == rank_scores(ref_s)[:5]


def test_exact_call_seq_matches_vbt_auto_min_size_tie() -> None:
    """CB-5 (I6): Explicit call_seq aligns min_size and order direction with vbt.Portfolio.from_orders(call_seq='auto')."""
    import vectorbt as vbt
    from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import _build_vbt_call_seq, _compute_exact_vbt_call_seq_nb

    idx = pd.date_range("2024-01-02", periods=3, freq="B")
    cols = ["A", "B"]
    tv = pd.DataFrame([[100.0, 100.0], [np.nan, 100.0 + 5e-9], [600.0, 600.0]], index=idx, columns=cols)
    px = pd.DataFrame(10.0, index=idx, columns=cols)
    cs = _compute_exact_vbt_call_seq_nb(tv.to_numpy(), px.to_numpy(), np.zeros((3, 2)), 0.0, 1000.0, False)
    kw = dict(size=tv, price=px, size_type="targetvalue", init_cash=1000.0, cash_sharing=True, group_by=True, fees=0.0, freq="1D")
    auto = vbt.Portfolio.from_orders(px, call_seq="auto", **kw)
    expl = vbt.Portfolio.from_orders(px, call_seq=cs, **kw)
    np.testing.assert_array_equal(expl.assets().to_numpy(), auto.assets().to_numpy())

    tv_neg = pd.DataFrame([[100.0, 100.0], [-50.0, 300.0]], index=idx[:2], columns=cols)
    px_neg = pd.DataFrame(10.0, index=idx[:2], columns=cols)
    cs_neg = _build_vbt_call_seq(tv_neg.to_numpy(), px_neg.to_numpy(), np.zeros((2, 2)), slippage=0.0, init_cash=1000.0, allow_short=False)
    kw_neg = dict(size=tv_neg, price=px_neg, size_type="targetvalue", init_cash=1000.0, cash_sharing=True, group_by=True, fees=0.0, freq="1D")
    np.testing.assert_array_equal(
        vbt.Portfolio.from_orders(px_neg, call_seq=cs_neg, **kw_neg).assets().to_numpy(),
        vbt.Portfolio.from_orders(px_neg, call_seq="auto", **kw_neg).assets().to_numpy(),
    )


@pytest.mark.parametrize("case", ["shortonly", "reject_prob"])
def test_exact_call_seq_nondefault_order_settings(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Gate 1 B1 (I6): ShortOnly target negation matches VectorBT approx_order_value_nb; stochastic reject_prob falls back to auto."""
    import vectorbt as vbt
    from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import _build_vbt_call_seq

    cfg = vbt.settings.portfolio
    if case == "shortonly":
        monkeypatch.setitem(cfg, "order_direction", "shortonly")
        monkeypatch.setitem(cfg, "lock_cash", True)
        tv = pd.DataFrame([[600.0, 800.0]])
    else:
        monkeypatch.setitem(cfg, "reject_prob", 0.5)
        monkeypatch.setitem(cfg, "seed", 0)
        tv = pd.DataFrame([[100.0, 200.0], [600.0, 400.0], [300.0, 800.0], [400.0, 500.0]])
    px = pd.DataFrame(10.0, index=tv.index, columns=tv.columns)
    kw = dict(size=tv, price=px, size_type="targetvalue", init_cash=1000.0, cash_sharing=True, group_by=True, fees=0.0, freq="1D")
    auto = vbt.Portfolio.from_orders(px, call_seq="auto", **kw)
    cs = _build_vbt_call_seq(tv.to_numpy(), px.to_numpy(), np.zeros(tv.shape), slippage=0.0, init_cash=1000.0, allow_short=False)
    if case == "reject_prob":
        assert cs is None
    expl = vbt.Portfolio.from_orders(px, call_seq="auto" if cs is None else cs, **kw)
    np.testing.assert_array_equal(expl.assets(), auto.assets())


def test_b3_reject_multidimensional_prediction(tmp_path: Path) -> None:
    """B4: Batch LGB scoring returns empty (triggering scalar fallback) on non-1D booster.predict output."""
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import _score_lgb_window_batch
    stocks, d, model = ["S0", "S1", "S2"], pd.DatetimeIndex([pd.Timestamp("2024-01-02")]), {"train_end": "2024-01-01", "model_file": "m.txt", "feature_names": ["f0"], "standardization_method": {"ALL": "zscore"}}
    cache, entry, loader_cls = _make_b3_mem_env(d, stocks, {"f0": np.array([[1.0, 2.0, 3.0]])})
    bp = tmp_path / "b4.json"
    bp.write_text(json.dumps({"index": {"models": [model]}, "models": {"m.txt": "tree"}}), encoding="utf-8")
    fake_lgb = type("M", (), {"Booster": staticmethod(lambda model_str=None: type("B", (), {"predict": lambda self, x: np.ones((len(x), 2))})())})()
    assert _score_lgb_window_batch(VectorBTBacktestRunner({"top_k_strategy": {}}, bundle_path=str(bp)), cache, entry, loader_cls(cache), model, [("2024-01-02", stocks, frozenset(stocks), (np.arange(3), np.arange(3)))], fake_lgb) == {}


def test_b3_score_cache_does_not_poison_alignment(b3_scoring_envs: tuple[dict[str, Any], dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B5: Shared _synthesis_score_cache populated with (score, None, None) is rejected when alignment snapshots need factor frames."""
    env, _ = b3_scoring_envs
    dates, price_df, bp, shared = env["dates"], env["price_df"], _write_test_bundle(tmp_path / "b5.json", "linear", env["dates"]), {}
    compute_target_weights(_b3_runner(env, bp, preloaded_factor_cache=env["preloaded"], synthesis_score_cache=shared), price_df, price_df, {}, [dates[3].to_pydatetime()], open_df=price_df)
    r_on = _b3_runner(env, bp, synthesis_score_cache=shared, save_alignment_data=True, alignment_output_dir=str(tmp_path / "b5_al"), experiment_name="b5")
    snaps: list[dict[str, Any]] = []
    monkeypatch.setattr(r_on._alignment_writer, "add_rebalance_snapshot", lambda **kw: snaps.append(kw))
    compute_target_weights(r_on, price_df, price_df, {}, [dates[3].to_pydatetime()], open_df=price_df)
    assert shared and len(snaps) == 1 and snaps[0]["raw_factors"] is not None and snaps[0]["processed_factors"] is not None


@pytest.mark.parametrize("blend_only", [False, True])
def test_b3_linear_weight_key_order(blend_only: bool) -> None:
    """B1-R2: Linear weights and blend preserve sorted column order matching strategy_kernel.weighted_score."""
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import _score_linear_window_batch
    from utils.strategy_kernel import linear_signal
    d, stocks = "2024-01-02", ["A", "B", "C"]
    x = np.array([[1e16, -1e16, .25], [1e16, -1e16, .5], [1e16, -1e16, 1.]])
    arrays = {n: x[:, j][None, :] for j, n in enumerate("abc")}
    c, e, L = _make_b3_mem_env(pd.DatetimeIndex([d]), stocks, arrays)
    w = {"a": 1., "c": 1., "b": 1.}
    m = {"standardize": False, "postprocess_cs_standardize": False}
    m.update({"blend_only": True, "blend_weights": w, "blend_with_original_ratio": 1.} if blend_only else {"weights": w})
    items = [(d, stocks, tuple(stocks), (np.arange(3), np.arange(3)))]
    got = _score_linear_window_batch(c, e, L(c), m, items)[d, tuple(stocks)]
    ref, _ = linear_signal(pd.DataFrame(x, index=stocks, columns=list("abc")), m)
    pd.testing.assert_series_equal(got, ref, check_exact=True)
    assert rank_scores(got) == rank_scores(ref) == ["C", "B", "A"]


def test_b3_lgb_canonical_pool_order() -> None:
    """B2-R2: LightGBM batch scoring uses canonical sorted pool order while indexing cache by runtime tuple."""
    from types import SimpleNamespace as NS
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import precompute_rebalance_scores
    lgb = pytest.importorskip("lightgbm")
    class ReverseSet(set):
        def __iter__(self): return iter(sorted(super().__iter__(), reverse=True))
    d, stocks = "2024-01-02", ["A", "B", "C"]
    x = np.array([9999999999.996, 9999999999.993, 10000000000.005])
    c, e, L = _make_b3_mem_env(pd.DatetimeIndex([d]), stocks, {"f": x[None, :]})
    bst = lgb.train({"objective": "regression", "num_leaves": 2, "min_data_in_leaf": 1, "min_data_in_bin": 1, "verbose": -1, "num_threads": 1, "learning_rate": 1.}, lgb.Dataset(np.array([[-.3205], [-.3204], [-.3201], [-.3200]]), label=[0, 0, 1, 1]), num_boost_round=1)
    model = {"train_end": "2024-01-01", "model_file": "m", "feature_names": ["f"], "standardization_method": {"ALL": "raw_zscore"}}
    r = NS(_preloaded_factor_cache=c, _factor_loader=L(c), _bundle_models=[model], _load_bundle=lambda: {"models": {"m": bst.model_to_string()}}, _is_lightgbm_bundle=lambda: True, _backtest_previous_dates={"b": d}, verbose_alignment=False)
    ctx = NS(all_dates=[1], norm_bar_fn=lambda v: v, skip_liquidation_bars=set(), rebalance_set={1}, sorted_pool_dates=[], all_stocks_set=ReverseSet(stocks), bar_key_fn=lambda _: "b")
    got = next(iter(precompute_rebalance_scores(r, ctx, lgb, True).values()))
    z = preprocess_cross_section_series(pd.Series(x, index=stocks), "raw_zscore")
    ref = pd.Series(bst.predict(z.to_numpy()[:, None]), index=stocks)
    np.testing.assert_allclose(got.reindex(stocks), ref, rtol=0, atol=1e-12)
    assert rank_scores(got) == rank_scores(ref)


def _ce1_synth_env(tmp_path: Path, reuse: Optional[bool]) -> Any:
    import duckdb, exchange_calendars as xcals, json
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer
    from slots.jq_ashare_local import build_jq_ashare_local
    from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity

    sessions = list(xcals.get_calendar("XSHG").sessions_in_range("2024-01-02", "2024-03-20"))[:45]
    stocks = [f"{i:06d}.XSHE" for i in range(1, 11)]
    pdb, ldb, store_root = tmp_path / "p.duckdb", tmp_path / "l.duckdb", tmp_path / "fstore"
    if not store_root.exists():
        rng = np.random.default_rng(2173)
        prows = [(ts.strftime("%Y-%m-%d"), st, op := 10.0 * (1.0 + 0.002 * t_i + 0.004 * rng.normal()), max(op, cl := op * (1.0 + 0.005 * rng.normal())) * 1.01, min(op, cl) * 0.99, cl, 1_000_000.0 + 10_000.0 * s_i, cl * 1e6, 0, False, 1.0, op, op * 1.1, op * 0.9) for t_i, ts in enumerate(sessions) for s_i, st in enumerate(stocks)]
        init_market_db(pdb, load_market_db_profile_yaml(Path(__file__).resolve().parents[1] / "config" / "markets" / "cn_equity" / "database.yaml"))
        with duckdb.connect(str(pdb)) as c:
            c.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, paused INTEGER, st BOOLEAN, factor DOUBLE, pre_close DOUBLE, high_limit DOUBLE, low_limit DOUBLE)")
            c.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", prows)
            c.execute("CREATE TABLE trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN)")
            open_set = {t.tz_localize(None).normalize() for t in sessions}
            c.executemany("INSERT INTO trading_calendar VALUES ('LOCAL_A_SHARE_XSHG_CROSSCHECKED', ?, ?)", [(d.strftime("%Y-%m-%d"), d in open_set) for d in pd.date_range(sessions[0].tz_localize(None), sessions[-1].tz_localize(None), freq="D")])
            c.execute("COMMENT ON TABLE trading_calendar IS 'synthetic_test_fixture'")
        with duckdb.connect(str(pdb), read_only=True) as rc:
            slot = build_jq_ashare_local(rc)
        rows = slot.calendar.bar_grid("1d", sessions[0].strftime("%Y-%m-%d"), sessions[-16].strftime("%Y-%m-%d")).merge(pd.DataFrame({"instrument_id": stocks}), how="cross")
        store, m_db = MarketFactorValueStore(store_root), slot_market_db_identity(slot)
        for fid in ("f1", "f2"):
            dig, pay = compute_factor_identity_hash(factor_id=fid, factor_class="tests.Synthetic", source_sha256="b" * 64, params={}, frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session", calendar_hash=slot.calendar.calendar_hash, slot_id="jq_ashare_local", slot_config_hash="0" * 64, adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"fid": fid}, m_db), code_version="syn")
            store.append_factor_values(rows.assign(factor_value=rng.normal(size=len(rows)), factor_id=fid, factor_identity_hash=dig, frequency="1d", session_view="ETH", source_build_id="b1", calendar_hash=slot.calendar.calendar_hash, code_version="syn", created_at=pd.Timestamp("2026-02-01T00:00:00Z"), batch_id=fid), identity_record=build_identity_record(factor_identity_hash=dig, payload=pay, code_version_source="test"), calendar=slot.calendar)
    out, end_dt = tmp_path / ("on" if reuse else "default_off"), sessions[-16].strftime("%Y-%m-%d")
    tk_cfg: dict[str, Any] = {"enabled": True, "top_k": 3, "rebalance_freq": "weekly", "use_open_price": True, "init_cash": 100_000.0, "cost_rate": 0.001, "portfolio_audit_enabled": False}
    if reuse is not None: tk_cfg["allow_oos_score_reuse"] = reuse
    cfg = {"database": {"price_db": {"duckdb_path": str(pdb), "table": "price_data_daily"}, "local_db": {"duckdb_path": str(ldb)}}, "factor_values_store": str(store_root), "logging": {"level": "WARNING"}, "stock_pool": {"use_dynamic_pools": False}, "analysis_period": {"start_date": sessions[0].strftime("%Y-%m-%d"), "end_date": end_dt}, "factor_groups": {"g": {"factors": ["f1", "f2"], "factors_list": ["f1", "f2"]}}, "synthesis_methods": {"ws": {"method": "weighted_sum", "enabled": True, "factor_group": "g", "weights": {"f1": 0.6, "f2": 0.4}, "standardize": True, "preprocess": {"ALL": "zscore"}}}, "rolling_training": {"mode": "expanding", "min_train_months": 1, "retrain_interval_months": 1, "validation_months": 1, "start_date": sessions[0].strftime("%Y-%m-%d"), "end_date": end_dt}, "evaluation": {"start_date": sessions[0].strftime("%Y-%m-%d"), "end_date": end_dt, "periods": [1, 5], "method": "rank_ic"}, "performance_evaluation": {"ic_periods": [1, 5], "top_k_strategy": tk_cfg}, "output_settings": {"weights_output_dir": str(out), "composite_factor_prefix": "comp", "save_to_database": False, "save_alignment_data": False}}
    cfg_path = out / "cfg.json"
    out.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return FactorSynthesizer(str(cfg_path))


def test_a5_oos_score_reuse_parity_and_default_off(tmp_path: Path) -> None:
    """CE-1 (I1+I5): Omitted A5 defaults to 'bundle'; reuse=True matches bundle (NAV, valid target_weights cells, trades) and satisfies prefix invariance."""
    from factor_synthesis.orchestration import backtest_bridge as bb_mod
    from factor_synthesis.orchestration.backtest_bridge import _unshift_composite_scores_to_signal_dates

    captured: list[tuple[str, pd.DataFrame, pd.Series, int]] = []

    class _SpyRunner(VectorBTBacktestRunner):
        def run_backtest(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            res = super().run_backtest(*args, **kwargs)
            captured.append((self.score_source, self._last_target_weights.copy(), res["portfolio"].value().copy(), int(res["trade_count"])))
            return res

    orig_run = bb_mod.run_vectorbt_backtest
    bb_mod.run_vectorbt_backtest = lambda *a, **kw: orig_run(*a, **{**kw, "runner_cls": _SpyRunner})
    try:
        for flag in (None, True):
            synth = _ce1_synth_env(tmp_path, flag)
            try:
                synth.run_synthesis()
            finally:
                synth.__del__()
    finally:
        bb_mod.run_vectorbt_backtest = orig_run
    assert [c[0] for c in captured] == ["bundle", "input_factor"]
    assert captured[0][3] == captured[1][3] > 0
    np.testing.assert_allclose(captured[0][2].to_numpy(float), captured[1][2].to_numpy(float), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(captured[0][1].to_numpy(float), captured[1][1].to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)

    d = pd.bdate_range("2024-01-02", periods=10)
    cols = [f"S{i}" for i in range(10)]
    fw = pd.DataFrame(np.arange(100.0).reshape(10, 10), index=d, columns=cols)
    pw = pd.DataFrame(10.0, index=d, columns=cols)
    fw_fut = fw.copy(); fw_fut.iloc[6:] = -9999.0
    u_full = _unshift_composite_scores_to_signal_dates(fw, pw, slot=None, price_conn=None, frequency="1d")[0]
    u_trim = _unshift_composite_scores_to_signal_dates(fw_fut.iloc[:6], pw.iloc[:6], slot=None, price_conn=None, frequency="1d")[0]
    pd.testing.assert_frame_equal(u_full.iloc[:5], u_trim)


@pytest.mark.parametrize("case,reason", [
    ("dynamic_pools_unflagged", "dynamic_pools_enabled"), ("dynamic_pools_shrink", "dynamic_pools_cross_section_mismatch"),
    ("quality_filter", "quality_filter_enabled"), ("save_alignment", "save_alignment_data_enabled"),
    ("verbose_alignment", "verbose_alignment_enabled"), ("score_decay", "score_decay_enabled"),
    ("score_direction", "score_direction_not_one"), ("missing_ffill", "missing_data_strategy_not_drop"),
    ("ffill", "composite_ffill_enabled"), ("neutralization", "neutralization_enabled"),
    ("entry_offset", "entry_offset_not_one"), ("parent_baseline", "parent_baseline_configured"),
    ("blend_ratio", "blend_with_original_ratio_positive"), ("dynamic_blend", "dynamic_blend_enabled"),
    ("dist_norm", "distribution_normalization_enabled"), ("ts_prep", "ts_preprocess_unproven"),
    ("prep_mismatch", "preprocess_contract_mismatch"), ("override", "preprocess_contract_mismatch"),
    ("window", "model_window_mismatch"), ("axis_gap", "model_window_gap"), ("coverage_mismatch", "signal_date_coverage_mismatch"),
    ("weights_mismatch", "weights_contract_mismatch"), ("postprocess_mismatch", "postprocess_cs_standardize_mismatch"),
    ("small_universe", "small_universe_preprocess_mismatch"), ("lgb_implicit_prep", "lightgbm_implicit_preprocess_mismatch"),
])
def test_a5_gate_rejection_matrix(tmp_path: Path, case: str, reason: str) -> None:
    """CE-2 (I1+I4+I5): All disallowed flags, overrides, directions, gaps, and window boundary leaks fail closed."""
    import json
    from factor_synthesis.orchestration.backtest_bridge import _resolve_oos_score_reuse_gate

    dates = pd.bdate_range("2024-02-01", periods=5)
    cols = [f"S{i}" for i in range(8 if case == "small_universe" else 10)]
    fw = pd.DataFrame(np.tile(np.arange(float(len(cols))), (len(dates) - 1, 1)), index=dates[1:], columns=cols)
    pw = pd.DataFrame(10.0, index=dates, columns=cols)
    is_lgb = case == "lgb_implicit_prep"
    m_cfg: dict[str, Any] = {"method": "lightgbm" if is_lgb else ("lasso" if case in ("window", "axis_gap") else "weighted_sum"), "factor_group": "g", "standardize": True, "preprocess": {} if is_lgb else {"ALL": "zscore"}, "weights": {"f1": 1.0}}
    tk: dict[str, Any] = {"allow_oos_score_reuse": True}
    pe: dict[str, Any] = {}
    dyn: dict[str, Any] = {"2024-02-01": cols} if case == "dynamic_pools_unflagged" else ({"2024-02-01": cols[:-1]} if case == "dynamic_pools_shrink" else {})
    sp_cfg: dict[str, Any] = {"use_dynamic_pools": case == "dynamic_pools_shrink"}
    extra_cfg: dict[str, Any] = {"missing_data_strategy": "ffill"} if case == "missing_ffill" else {}
    model: dict[str, Any] = {"train_end": "2024-02-01" if case == "window" else "2024-01-31", "standardize": True, "postprocess_cs_standardize": case == "postprocess_mismatch", "standardization_method": {} if is_lgb else {"ALL": "zscore"}, "feature_names": ["f1"], "weights": {"f1": 1.0}}
    overrides: dict[str, Any] = {
        "quality_filter": lambda: tk.update(quality_filter={"enabled": True}),
        "score_decay": lambda: tk.update(score_decay={"enabled": True}),
        "score_direction": lambda: tk.update(score_direction=-1.0),
        "ffill": lambda: pe.update(ffill_within_membership=True),
        "neutralization": lambda: m_cfg.update(neutralization={"enabled": True}),
        "entry_offset": lambda: tk.update(entry_offset_bars=2),
        "parent_baseline": lambda: m_cfg.update(parent_baseline="p"),
        "blend_ratio": lambda: m_cfg.update(blend_with_original_ratio=0.2),
        "dynamic_blend": lambda: m_cfg.update(dynamic_blend={"enabled": True}),
        "dist_norm": lambda: m_cfg.update(distribution_normalization={"enabled": True}),
        "ts_prep": lambda: (m_cfg.update(preprocess={"ALL": "time_series_zscore", "_ts_window": 2}), model.update(standardization_method={"ALL": "time_series_zscore", "_ts_window": 2})),
        "prep_mismatch": lambda: m_cfg.update(preprocess={"ALL": "raw_zscore"}),
        "override": lambda: model["standardization_method"].update(f1="rank"),
        "weights_mismatch": lambda: m_cfg.update(weights={"f1": 0.5}),
    }
    if case in overrides: overrides[case]()
    if case == "axis_gap": fw = fw.drop(dates[2])
    if case == "coverage_mismatch": fw = fw.iloc[1:]
    bp = tmp_path / "b.json"
    bp.write_text(json.dumps({"index": {"synthesis_name": "m", "factor_group": "g", "models": [model]}}), encoding="utf-8")
    synth = type("S", (), {"config": {"stock_pool": sp_cfg, "factor_groups": {"g": {"factors": ["f1"]}}, **extra_cfg}})()
    ok, got_reason, _ = _resolve_oos_score_reuse_gate(
        synth, synthesis_method=m_cfg["method"], method_name="m", method_cfg=m_cfg, bundle_path=str(bp),
        factor_wide=fw, price_wide=pw, open_wide=pw, dynamic_pools=dyn, top_k_cfg=tk, pe_config=pe,
        save_alignment_data=(case == "save_alignment"), verbose_alignment=(case == "verbose_alignment"),
        slot=None, price_conn=None, frequency="1d",
    )
    assert not ok and got_reason == reason


def test_a5_rolling_window_boundary_and_reentry_parity_2173(tmp_path: Path, monkeypatch) -> None:
    """CE-2b (I4+I5): Aligned LightGBM window passes gate with exact weight/NAV parity; crossing train_end boundary or pool exit-reentry rejects cleanly."""
    import json, lightgbm as lgb
    from factor_synthesis.orchestration.backtest_bridge import _resolve_oos_score_reuse_gate
    from utils.market_factor import MarketFactorValueStore
    from factor_synthesis.factor_reader import PreloadedFactorPanelCache, _CachedPanelEntry, _store_stamp

    dates = pd.bdate_range("2024-02-01", periods=10).normalize().as_unit("ns"); dates.freq = None
    cols = [f"S{i:02d}" for i in range(12)]
    rng = np.random.default_rng(21731)
    x = rng.normal(size=(10, 12))
    bst = lgb.train({"objective": "regression", "verbosity": -1}, lgb.Dataset(rng.normal(size=(80, 1)), label=rng.normal(size=80)), num_boost_round=5)
    bst.save_model(str(tmp_path / "m.txt"))
    m_txt = (tmp_path / "m.txt").read_text(encoding="utf-8")
    def _mk_bundle(path: Path, models: list[dict[str, Any]]) -> None:
        path.write_text(json.dumps({"models": {"m.txt": m_txt}, "index": {"synthesis_name": "m", "factor_group": "g", "models": models}}), encoding="utf-8")

    m_cfg = {"method": "lightgbm", "factor_group": "g", "standardize": True, "preprocess": {"ALL": "raw_zscore"}}
    synth = type("S", (), {"config": {"stock_pool": {"use_dynamic_pools": True}, "factor_groups": {"g": {"factors": ["f1"]}}}})()
    comp = pd.DataFrame(index=dates[1:], columns=cols, dtype=float)
    for t in range(1, 10):
        z = (x[t - 1] - x[t - 1].mean()) / x[t - 1].std(ddof=0)
        comp.iloc[t - 1] = bst.predict(z[:, None])
    pw = pd.DataFrame(100.0 + np.arange(120).reshape(10, 12) * 0.1, index=dates, columns=cols)
    bp_ok = tmp_path / "ok.json"
    _mk_bundle(bp_ok, [{"train_end": "2024-01-31", "predict_start": "2024-02-02", "model_file": "m.txt", "feature_names": ["f1"], "standardize": True, "postprocess_cs_standardize": False, "standardization_method": {"ALL": "raw_zscore"}}])
    ok, reason, unshifted = _resolve_oos_score_reuse_gate(
        synth, synthesis_method="lightgbm", method_name="m", method_cfg=m_cfg, bundle_path=str(bp_ok),
        factor_wide=comp, price_wide=pw, open_wide=pw, dynamic_pools={}, top_k_cfg={"allow_oos_score_reuse": True},
        pe_config={}, save_alignment_data=False, verbose_alignment=False, slot=None, price_conn=None, frequency="1d",
    )
    assert ok and reason == "ok" and unshifted is not None
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]))
    sd = tmp_path / "fs"; sd.mkdir(); st = MarketFactorValueStore(sd); msk = np.ones((10, 12), dtype=bool)
    pc = PreloadedFactorPanelCache(); pc._entries.append(_CachedPanelEntry(store_root=str(st.root), slot_id="jq_ashare_local", frequency="1d", session_view=None, resolved_session_views=frozenset(), market_db={}, factor_identities={}, hash_to_factor_ids={}, ambiguous_if_unpinned=frozenset(), covered_factors=frozenset({"f1"}), bounds_kind="session", covered_start_ts=dates[0], covered_end_ts=dates[-1], is_utc_axis=False, covered_instruments=frozenset(cols), store_stamp=_store_stamp(st), market_factor_inputs=None, dates=dates, bar_sessions=dates, date_pos={t: i for i, t in enumerate(dates)}, stocks=pd.Index(cols), stock_pos={s: i for i, s in enumerate(cols)}, arrays={"f1": x}, present={"f1": msk}))
    r_b = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 3, "rebalance_freq": "weekly", "score_source": "bundle", "enable_tday_filter": False, "portfolio_audit_enabled": False}}, bundle_path=str(bp_ok), factor_values_store=sd, preloaded_factor_cache=pc)
    r_i = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 3, "rebalance_freq": "weekly", "score_source": "input_factor", "enable_tday_filter": False, "portfolio_audit_enabled": False}})
    rb, ri = r_b.run_backtest(comp, pw, open_df=pw, rebalance_freq="weekly"), r_i.run_backtest(unshifted, pw, open_df=pw, rebalance_freq="weekly")
    np.testing.assert_allclose(rb["portfolio"].value().to_numpy(), ri["portfolio"].value().to_numpy(), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(r_b._last_target_weights.to_numpy(float), r_i._last_target_weights.to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)

    bp_roll = tmp_path / "roll.json"
    _mk_bundle(bp_roll, [
        {"train_end": "2024-01-31", "model_file": "m.txt", "feature_names": ["f1"], "standardize": True, "postprocess_cs_standardize": False, "standardization_method": {"ALL": "raw_zscore"}},
        {"train_end": dates[5].strftime("%Y-%m-%d"), "model_file": "m.txt", "feature_names": ["f1"], "standardize": True, "postprocess_cs_standardize": False, "standardization_method": {"ALL": "raw_zscore"}},
    ])
    ok_r, reason_r, _ = _resolve_oos_score_reuse_gate(synth, synthesis_method="lightgbm", method_name="m", method_cfg=m_cfg, bundle_path=str(bp_roll), factor_wide=comp, price_wide=pw, open_wide=pw, dynamic_pools={}, top_k_cfg={"allow_oos_score_reuse": True}, pe_config={}, save_alignment_data=False, verbose_alignment=False, slot=None, price_conn=None, frequency="1d")
    assert not ok_r and reason_r == "model_window_mismatch"
    reentry_pools = {d.strftime("%Y-%m-%d"): (cols[1:] if i in (3, 4) else cols) for i, d in enumerate(dates)}
    ok_p, reason_p, _ = _resolve_oos_score_reuse_gate(synth, synthesis_method="lightgbm", method_name="m", method_cfg=m_cfg, bundle_path=str(bp_ok), factor_wide=comp, price_wide=pw, open_wide=pw, dynamic_pools=reentry_pools, top_k_cfg={"allow_oos_score_reuse": True}, pe_config={}, save_alignment_data=False, verbose_alignment=False, slot=None, price_conn=None, frequency="1d")
    assert not ok_p and reason_p == "dynamic_pools_cross_section_mismatch"


def test_execution_bars_fingerprint_and_frozen_runtime_2173() -> None:
    """CE-4 (I1+I5): Execution bars fingerprint skips scan only with verified revision + full coverage, tracks volume/unversioned DB/partial window, and preserves frozen hashes."""
    import duckdb
    from types import SimpleNamespace
    from factor_synthesis.orchestration.bundle_emitter import compute_execution_bars_fingerprint
    from targets.jq_cloud.compiler import frozen_runtime_hashes
    from utils.data_revision import advance_revision

    dates = pd.bdate_range("2024-02-01", periods=4)
    pw = pd.DataFrame(10.0, index=dates, columns=["A", "B"])
    bars = pd.DataFrame({"timestamp_utc": dates, "instrument_id": "A", "close": 10.0, "volume": 100.0})
    scans = {"n": 0}
    bar_feed = SimpleNamespace(read_execution_bars=lambda *a, **k: scans.__setitem__("n", scans["n"] + 1) or bars.copy())
    cal = SimpleNamespace(calendar_hash="ch", start=dates[0], end=dates[-1], bar_grid=lambda *a, **k: pd.DataFrame({"timestamp_utc": dates}))

    slot_no_rev = SimpleNamespace(slot_id="s", calendar=cal, bar_feed=bar_feed)
    kw_rev = dict(price_wide=pw.iloc[:, :1], open_wide=pw.iloc[:, :1], factor_ratio_df=None, slot=slot_no_rev, price_conn=None, start_date="2024-02-01", end_date="2024-02-06")
    fp_v1 = compute_execution_bars_fingerprint(**kw_rev)
    assert scans["n"] == 1 and "execution_bars_reuse_mode" not in fp_v1
    assert fp_v1["execution_bars_sha256"] == compute_execution_bars_fingerprint(**kw_rev)["execution_bars_sha256"]
    bars.loc[1, "volume"] = 0.0
    assert compute_execution_bars_fingerprint(**kw_rev)["execution_bars_sha256"] != fp_v1["execution_bars_sha256"]

    with duckdb.connect(":memory:") as mem:
        fp_mem = compute_execution_bars_fingerprint(price_wide=pw, open_wide=pw, factor_ratio_df=None, slot=None, price_conn=mem, start_date="2024-02-01", end_date="2024-02-06")
        assert "execution_bars_reuse_mode" not in fp_mem
        advance_revision(mem)
        slot_ver = SimpleNamespace(slot_id="s", calendar=cal, bar_feed=bar_feed, slot_data_fingerprint={"snapshot": "v1"})
        scans["n"] = 0
        fp_part = compute_execution_bars_fingerprint(price_wide=pw.iloc[:2], open_wide=pw.iloc[:2], factor_ratio_df=None, slot=slot_ver, price_conn=None, start_date="2024-02-01", end_date="2024-02-06")
        assert scans["n"] == 1 and "execution_bars_reuse_mode" not in fp_part
        fp1 = compute_execution_bars_fingerprint(price_wide=pw, open_wide=pw, factor_ratio_df=None, slot=slot_ver, price_conn=None, start_date="2024-02-01", end_date="2024-02-06")
        pw_mut = pw.copy(); pw_mut.iloc[2, 1] = 10.5
        fp2 = compute_execution_bars_fingerprint(price_wide=pw_mut, open_wide=pw_mut, factor_ratio_df=None, slot=slot_ver, price_conn=None, start_date="2024-02-01", end_date="2024-02-06")
        assert scans["n"] == 1 and fp1["execution_bars_reuse_mode"] == "in_memory_frames" and fp1["execution_bars_sha256"] != fp2["execution_bars_sha256"]

    hashes = frozen_runtime_hashes()
    assert hashes and all(len(v) == 64 for v in hashes.values())


def test_a5_lgb_partial_missing_falls_back(tmp_path: Path) -> None:
    """B1-R2 (I4+I5): Partial asset missingness in LightGBM OOS panel must fail closed back to bundle."""
    import lightgbm as lgb
    from types import SimpleNamespace as NS
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    from factor_synthesis.orchestration.backtest_bridge import _resolve_oos_score_reuse_gate

    d = pd.bdate_range("2024-02-01", periods=5)
    cols = list("ABCDEFGHIJ")
    raw = pd.DataFrame(1.0, index=pd.MultiIndex.from_product([d, cols], names=["date", "stock_code"]), columns=["f1"])
    raw.loc[(d[2], "A"), "f1"] = np.nan
    aligned = process_raw_factor_df(raw, ["f1"], str(d[0].date()), str(d[-1].date()), grid=d)
    bst = lgb.train({"objective": "regression", "min_data_in_leaf": 1, "min_data_in_bin": 1, "num_leaves": 2, "learning_rate": 1.0, "verbosity": -1, "num_threads": 1}, lgb.Dataset(np.array([[0.0], [0.0], [1.0], [1.0]]), label=[10.0, 10.0, 0.0, 0.0]), num_boost_round=1)
    fw = pd.Series(bst.predict(aligned[["f1"]]), index=aligned.index).unstack()
    p = pd.DataFrame(10.0, index=d, columns=cols)
    bp = tmp_path / "bundle.json"
    bp.write_text(json.dumps({"models": {"m": bst.model_to_string()}, "index": {"models": [{"train_end": "2024-01-31", "model_file": "m", "feature_names": ["f1"], "standardize": True, "standardization_method": {"ALL": "none"}, "postprocess_cs_standardize": False}]}}), encoding="utf-8")
    ok, reason, _ = _resolve_oos_score_reuse_gate(NS(config={"stock_pool": {}, "factor_groups": {"g": {"factors": ["f1"]}}}), synthesis_method="lightgbm", method_name="m", method_cfg={"factor_group": "g", "standardize": True, "preprocess": {"ALL": "none"}}, bundle_path=str(bp), factor_wide=fw, price_wide=p, open_wide=p, dynamic_pools={}, top_k_cfg={"allow_oos_score_reuse": True}, pe_config={}, save_alignment_data=False, verbose_alignment=False, slot=None, price_conn=None, frequency="1d")
    assert not ok and reason == "partial_missing_scores_unproven"


def test_execution_fingerprint_tracks_separate_bar_revision() -> None:
    """B3-R2 (I5): Dual-connection execution fingerprint binds bar_conn & price_conn revisions independently and falls back if bar_conn is unversioned."""
    import duckdb
    from types import SimpleNamespace as NS
    from utils.data_revision import advance_revision
    from factor_synthesis.orchestration.bundle_emitter import compute_execution_bars_fingerprint

    d = pd.bdate_range("2024-02-01", periods=4)
    p = pd.DataFrame(10.0, index=d, columns=["A"])
    cal = NS(start=d[0], end=d[-1], calendar_hash="ch", bar_grid=lambda *a, **k: pd.DataFrame({"timestamp_utc": d}))
    with duckdb.connect(":memory:") as bar, duckdb.connect(":memory:") as price:
        bar.execute("CREATE TABLE bars AS SELECT 100.0 AS volume")
        advance_revision(price)
        scans = {"n": 0}
        feed = NS(connection=bar, read_execution_bars=lambda *a, **k: scans.__setitem__("n", scans["n"] + 1) or pd.DataFrame({"timestamp_utc": d, "instrument_id": "A", "close": 10.0, "volume": bar.execute("SELECT volume FROM bars").fetchone()[0]}))
        kw = dict(price_wide=p, open_wide=p, factor_ratio_df=None, slot=NS(slot_id="s", calendar=cal, bar_feed=feed), price_conn=price, start_date="2024-02-01", end_date="2024-02-06")
        unver = compute_execution_bars_fingerprint(**kw)
        assert scans["n"] == 1 and "execution_bars_reuse_mode" not in unver
        advance_revision(bar)
        before = compute_execution_bars_fingerprint(**kw)
        assert scans["n"] == 1 and before.get("execution_bars_reuse_mode") == "in_memory_frames" and "bar_feed_db_revision" in before
        bar.execute("UPDATE bars SET volume = 0.0")
        advance_revision(bar)
        after = compute_execution_bars_fingerprint(**kw)
        assert before["execution_bars_sha256"] != after["execution_bars_sha256"]


def test_a5_first_bar_prewindow_signal_gate_and_e2e_parity(tmp_path: Path) -> None:
    """CB-1 (I1/I5/I6): Reject A5 on first-bar pre-window signal divergence while allowing safe weekly / train_end cases with 0.0 diff."""
    import duckdb, logging
    from types import SimpleNamespace as NS
    from factor_synthesis.orchestration import backtest_bridge as bb_mod
    from factor_synthesis.orchestration.backtest_bridge import _resolve_oos_score_reuse_gate
    from slots.jq_ashare_local import build_jq_ashare_local
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
    from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash

    cal_dates = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]).as_unit("ns")
    price_dates = cal_dates[1:]
    stocks = ["000001.XSHE", "000002.XSHE"]
    pdb = tmp_path / "p.duckdb"
    init_market_db(pdb, load_market_db_profile_yaml(Path(__file__).resolve().parents[1] / "config" / "markets" / "cn_equity" / "database.yaml"))
    with duckdb.connect(str(pdb)) as c:
        c.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, paused INTEGER, st BOOLEAN, factor DOUBLE, pre_close DOUBLE, high_limit DOUBLE, low_limit DOUBLE)")
        c.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            (d.strftime("%Y-%m-%d"), s, 10.0 + i if s == stocks[0] else 10.0, 11.0 + i, 9.0 + i, 10.0 + i if s == stocks[0] else 10.0, 1e6, 1e7, 0, False, 1.0, 10.0, 12.0, 8.0)
            for i, d in enumerate(price_dates) for s in stocks
        ])
        c.execute("CREATE TABLE trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN)")
        c.executemany("INSERT INTO trading_calendar VALUES ('LOCAL_A_SHARE_XSHG_CROSSCHECKED', ?, TRUE)", [(d.strftime("%Y-%m-%d"),) for d in cal_dates])
        c.execute("COMMENT ON TABLE trading_calendar IS 'synthetic_test_fixture'")

    f_arr = np.array([[10.0, 1.0], [10.0, 1.0], [1.0, 10.0], [1.0, 10.0]], dtype=np.float64)
    fw = pd.DataFrame(f_arr, index=cal_dates, columns=stocks)
    comp_full = fw.shift(1).loc[price_dates]
    pw = pd.DataFrame([[10.0, 10.0], [11.0, 10.0], [12.0, 10.0]], index=price_dates, columns=stocks)
    sd = tmp_path / "fs"
    store = MarketFactorValueStore(sd)
    with duckdb.connect(str(pdb), read_only=True) as rc:
        slot = build_jq_ashare_local(rc)
        m_db = slot_market_db_identity(slot)
        dig, pay = compute_factor_identity_hash(
            factor_id="f1", factor_class="tests.Synthetic", source_sha256="b" * 64, params={},
            frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session",
            calendar_hash=slot.calendar.calendar_hash, slot_id="jq_ashare_local", slot_config_hash="0" * 64,
            adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"fid": "f1"}, m_db), code_version="syn",
        )
        rows = slot.calendar.bar_grid("1d", "2026-01-05", "2026-01-08").merge(pd.DataFrame({"instrument_id": stocks}), how="cross")
        f_long = pd.DataFrame([(d.strftime("%Y-%m-%d"), s, f_arr[i, j]) for i, d in enumerate(cal_dates) for j, s in enumerate(stocks)], columns=["session_id", "instrument_id", "factor_value"])
        store.append_factor_values(
            rows.merge(f_long, on=["session_id", "instrument_id"]).assign(
                factor_id="f1", factor_identity_hash=dig, frequency="1d", session_view="ETH", source_build_id="b1",
                calendar_hash=slot.calendar.calendar_hash, code_version="syn", created_at=pd.Timestamp("2026-02-01T00:00:00Z"), batch_id="f1",
            ),
            identity_record=build_identity_record(factor_identity_hash=dig, payload=pay, code_version_source="test"),
            calendar=slot.calendar,
        )

        m_cfg = {"method": "weighted_sum", "weights": {"f1": 1.0}, "standardize": False, "postprocess_cs_standardize": False, "preprocess": {"f1": "none"}}
        bundle_ws = tmp_path / "weighted_sum_bundle_ws.json"

        def _write_bundle(train_end: str) -> None:
            bundle_ws.write_text(json.dumps({"index": {"synthesis_name": "ws", "expected_model_count": 1, "models": [{
                "train_end": train_end, "feature_names": ["f1"], "weights": {"f1": 1.0},
                "standardize": False, "postprocess_cs_standardize": False, "standardization_method": {"f1": "none"},
            }]}}), encoding="utf-8")

        _write_bundle("2026-01-01")
        synth_stub = NS(config={"missing_data_strategy": "drop"}, skip_months_evaluation=False, skip_months=None, skip_months_backtest=True)
        ok_daily, reason_daily, _ = _resolve_oos_score_reuse_gate(
            synth_stub, synthesis_method="weighted_sum", method_name="ws", method_cfg=m_cfg,
            bundle_path=str(bundle_ws), factor_wide=comp_full, price_wide=pw, open_wide=pw, dynamic_pools={},
            top_k_cfg={"rebalance_freq": "daily", "allow_oos_score_reuse": True},
            pe_config={"use_dynamic_pool_nan_metrics": True, "ffill_within_membership": False},
            save_alignment_data=False, verbose_alignment=False, slot=slot, price_conn=rc, frequency="1d",
        )
        assert not ok_daily and reason_daily == "first_bar_prewindow_signal_mismatch"

        def _run_pair(factor_panel: pd.DataFrame, tk_extra: dict[str, Any]) -> list[tuple[str, pd.Series, pd.DataFrame, int]]:
            captured: list[tuple[str, pd.Series, pd.DataFrame, int]] = []

            class _Spy(VectorBTBacktestRunner):
                def run_backtest(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                    res = super().run_backtest(*args, **kwargs)
                    captured.append((self.score_source, res["portfolio"].value().copy(), self._last_target_weights.copy(), int(res["trade_count"])))
                    return res

            for reuse in (False, True):
                tk = {"top_k": 1, "allow_oos_score_reuse": reuse, "enable_tday_filter": False, "init_cash": 1000.0, "cost_rate": 0.0, "portfolio_audit_enabled": False, **tk_extra}
                synth = NS(
                    config={"analysis_period": {"start_date": "2026-01-06", "end_date": "2026-01-08"}, "synthesis_methods": {"ws": m_cfg},
                            "performance_evaluation": {"top_k_strategy": tk}, "output_settings": {"weights_output_dir": str(tmp_path), "save_alignment_data": False},
                            "missing_data_strategy": "drop", "logging": {"verbose_alignment": False}},
                    config_path=str(tmp_path / "cfg.json"), run_id="cb1", factor_duckdb_path=None, price_duckdb_path=str(pdb),
                    return_series_output_dir=None, frequency="1d", factor_values_store=sd, factor_identities={"f1": dig},
                    _vectorbt_result_summaries=[], _p2_benchmark_done=True,
                    skip_months_evaluation=False, skip_months=None, skip_months_backtest=True,
                    logger=logging.getLogger("test_cb1"),
                    _resolve_active_synthesis_name=lambda fn, synthesis_name=None: "ws",
                    _get_price_conn=lambda: rc,
                    _get_complete_price_data_for_vectorbt=lambda s, a, b: (pw.copy(), None),
                    _use_slot_feeds=lambda: True, _get_slot=lambda: slot,
                    _get_open_price_data=lambda s, a, b: pw.copy(),
                    _compute_dynamic_pools_for_topk=lambda a, b: {},
                    _compute_execution_bars_fingerprint=lambda **kw: {"execution_bars_sha256": "0" * 64},
                    _build_backtest_trial_id=lambda **kw: "t1",
                    _extract_portfolio_returns=lambda pf: pd.Series(dtype=float),
                    _resolve_effective_execution_profile=lambda **kw: {},
                    _resolve_universe_filter_snapshot=lambda *a, **kw: {},
                )
                bb_mod.run_vectorbt_backtest(synth, factor_panel, "ws", pw.stack().swaplevel(), synthesis_name="ws", runner_cls=_Spy)
            return captured

        cap_daily = _run_pair(comp_full, {"rebalance_freq": "daily"})
        assert [c[0] for c in cap_daily] == ["bundle", "bundle"]
        assert cap_daily[0][3] == cap_daily[1][3] > 0 and pd.notna(cap_daily[0][2].iloc[0, 0])
        np.testing.assert_allclose(cap_daily[0][1].to_numpy(), cap_daily[1][1].to_numpy(), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(cap_daily[0][2].to_numpy(float), cap_daily[1][2].to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)

        ok_wk, reason_wk, _ = _resolve_oos_score_reuse_gate(
            synth_stub, synthesis_method="weighted_sum", method_name="ws", method_cfg=m_cfg,
            bundle_path=str(bundle_ws), factor_wide=comp_full, price_wide=pw, open_wide=pw, dynamic_pools={},
            top_k_cfg={"rebalance_freq": "weekly", "nth_trading_day": 3, "allow_oos_score_reuse": True},
            pe_config={"use_dynamic_pool_nan_metrics": True, "ffill_within_membership": False},
            save_alignment_data=False, verbose_alignment=False, slot=slot, price_conn=rc, frequency="1d",
        )
        assert ok_wk and reason_wk == "ok"
        cap_wk = _run_pair(comp_full, {"rebalance_freq": "weekly", "nth_trading_day": 3})
        assert [c[0] for c in cap_wk] == ["bundle", "input_factor"]
        np.testing.assert_allclose(cap_wk[0][1].to_numpy(), cap_wk[1][1].to_numpy(), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(cap_wk[0][2].to_numpy(float), cap_wk[1][2].to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)

        _write_bundle("2026-01-05")
        ok_closed, reason_closed, _ = _resolve_oos_score_reuse_gate(
            synth_stub, synthesis_method="weighted_sum", method_name="ws", method_cfg=m_cfg,
            bundle_path=str(bundle_ws), factor_wide=comp_full.iloc[1:], price_wide=pw, open_wide=pw, dynamic_pools={},
            top_k_cfg={"rebalance_freq": "daily", "allow_oos_score_reuse": True},
            pe_config={"use_dynamic_pool_nan_metrics": True, "ffill_within_membership": False},
            save_alignment_data=False, verbose_alignment=False, slot=slot, price_conn=rc, frequency="1d",
        )
        assert ok_closed and reason_closed == "ok"
        cap_closed = _run_pair(comp_full.iloc[1:], {"rebalance_freq": "daily"})
        assert [c[0] for c in cap_closed] == ["bundle", "input_factor"]
        np.testing.assert_allclose(cap_closed[0][1].to_numpy(), cap_closed[1][1].to_numpy(), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(cap_closed[0][2].to_numpy(float), cap_closed[1][2].to_numpy(float), rtol=0.0, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("method,intercept,expected_reason", [
    ("weighted_sum", 0.0, "postprocess_cs_standardize_mismatch"),
    ("lasso", 0.0, "postprocess_cs_standardize_mismatch"),
    ("weighted_sum", 0.25, "weighted_sum_nonzero_intercept"),
])
def test_a5_gate_rejects_omitted_postprocess_cs_standardize_on_linear_bundle(
    tmp_path: Path, method: str, intercept: float, expected_reason: str
) -> None:
    """CB-2 (I5): Omitted postprocess_cs_standardize on linear bundles defaults to True in replay and must be rejected; nonzero weighted_sum intercept must be rejected."""
    from types import SimpleNamespace
    from factor_synthesis.orchestration.backtest_bridge import _resolve_oos_score_reuse_gate

    model: dict[str, Any] = {
        "train_end": "2023-12-29", "feature_names": ["f1"], "weights": {"f1": 1.0},
        "standardize": False, "standardization_method": {"f1": "none"},
    }
    if intercept != 0.0:
        model["postprocess_cs_standardize"] = False
        model["intercept"] = intercept
    bp = tmp_path / "bundle.json"
    bp.write_text(json.dumps({"index": {"synthesis_name": "ws", "expected_model_count": 1, "models": [model]}}), encoding="utf-8")
    dates = pd.bdate_range("2024-01-02", periods=5)
    fw = pd.DataFrame([[100.0, 40.0, 35.0, 5.0]] * 4, index=dates[1:], columns=["S1", "S2", "S3", "S4"])
    pw = pd.DataFrame(10.0, index=dates, columns=["S1", "S2", "S3", "S4"])
    synth = SimpleNamespace(config={"missing_data_strategy": "drop"}, skip_months_evaluation=False, skip_months=None, skip_months_backtest=True)
    ok, reason, _ = _resolve_oos_score_reuse_gate(
        synth, synthesis_method=method, method_name="ws",
        method_cfg={"weights": {"f1": 1.0}, "standardize": False, "preprocess": {"f1": "none"}},
        bundle_path=str(bp), factor_wide=fw, price_wide=pw, open_wide=pw, dynamic_pools={},
        top_k_cfg={"weighting": {"scheme": "raw_score"}},
        pe_config={"use_dynamic_pool_nan_metrics": True, "ffill_within_membership": False},
        save_alignment_data=False, verbose_alignment=False, slot=None, price_conn=None, frequency="1d",
    )
    assert not ok and reason == expected_reason


def test_a5_dynamic_pool_fractional_holding_period_fails_closed() -> None:
    """Gate 1 B1 (I2/I5/I6): Non-integer or non-positive dynamic_pools holding_period must fail closed instead of int()-truncating."""
    from types import SimpleNamespace
    from factor_synthesis.orchestration.backtest_bridge import _check_first_bar_prewindow_signal

    days = pd.bdate_range("2026-01-05", periods=11)
    prices = pd.DataFrame(10.0, index=days[5:], columns=["A", "B"])
    pools = {str(d.date()): ["A", "B"] for d in days}
    slot = SimpleNamespace(calendar=TradingCalendar(days, days[0], days[-1], "synthetic"))
    cfg = {"holding_period": 2.5}
    runner = VectorBTBacktestRunner({"top_k_strategy": cfg}, frequency="1d")
    dates = runner._slot_provider.resolve_pool_rebalance_dates(prices.index, pools)
    assert prices.index[0] in [pd.Timestamp(d) for i, d in enumerate(dates) if i % runner.holding_period == 0]
    assert _check_first_bar_prewindow_signal(
        [{"train_end": "2026-01-01"}],
        price_wide=prices,
        dynamic_pools=pools,
        top_k_cfg=cfg,
        slot=slot,
        price_conn=None,
        price_db_path=None,
        frequency="1d",
    ) == "first_bar_prewindow_signal_mismatch"
    assert _check_first_bar_prewindow_signal(
        [{"train_end": "2026-01-01"}],
        price_wide=prices,
        dynamic_pools=pools,
        top_k_cfg={"holding_period": 0},
        slot=slot,
        price_conn=None,
        price_db_path=None,
        frequency="1d",
    ) == "first_bar_prewindow_signal_mismatch"


@pytest.fixture(scope="module")
def _nere3265_fallback_env() -> Any:
    import duckdb
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local

    conn = duckdb.connect(":memory:", config={"threads": 1})
    declare_market_db(conn, "cn_equity")
    seed_calendar(conn, "2026-01-01", "2026-01-31")
    conn.execute(
        "CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, "
        "close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)"
    )
    slot = build_jq_ashare_local(conn, start="2026-01-01", end="2026-01-31")
    try:
        yield conn, slot
    finally:
        conn.close()


@pytest.mark.parametrize("index_order", ["asset_date", "date_asset"])
def test_nere3265_price_wide_none_fallback_pivot_and_prefix_invariance(
    tmp_path: Path, _nere3265_fallback_env: Any, index_order: str
) -> None:
    """NERE-3265 TD-P0-2 (I1/I5/I6): price_wide=None fallback pivots pricing cleanly, matches normal orders/holdings/cash, and preserves prefix."""
    import logging
    from types import SimpleNamespace as NS
    from factor_synthesis.orchestration.backtest_bridge import run_vectorbt_backtest

    dates = pd.bdate_range("2026-01-05", periods=8)
    prices = pd.DataFrame(
        {
            "A": np.linspace(10.0, 12.0, len(dates)),
            "B": np.linspace(20.0, 19.0, len(dates)),
            "C": np.linspace(15.0, 16.5, len(dates)),
        },
        index=dates,
    )
    scores = pd.DataFrame(
        {
            "A": np.linspace(3.0, 1.0, len(dates)),
            "B": np.linspace(1.0, 3.0, len(dates)),
            "C": np.full(len(dates), 2.0),
        },
        index=dates,
    )

    conn, slot = _nere3265_fallback_env

    def _run(pw: pd.DataFrame, sc: pd.DataFrame, *, fallback: bool = True) -> Any:
        stacked = pw.stack()
        if index_order == "asset_date":
            stacked = stacked.swaplevel()
        stacked.index = stacked.index.set_names([None, None])
        conn.execute("DELETE FROM price_data_daily")
        conn.executemany(
            "INSERT INTO price_data_daily VALUES (?, CAST(? AS DATE), ?, ?, ?, ?, 1000.0, 10000.0, 1.0, ?, ?, 0)",
            [(c, str(d.date()), float(pw.loc[d, c]), float(pw.loc[d, c]) * 1.02, float(pw.loc[d, c]) * 0.98,
              float(pw.loc[d, c]), float(pw.loc[d, c]) * 1.1, float(pw.loc[d, c]) * 0.9)
             for d in pw.index for c in pw.columns],
        )
        captured_pf: list[Any] = []

        def _capture_returns(pf: Any) -> pd.Series:
            captured_pf.append(pf)
            return pf.returns().copy()

        complete_price = (
            (None, None)
            if fallback
            else (pw.rename_axis(index="date", columns="stock_code"), None)
        )
        synth = NS(
            config={
                "analysis_period": {"start_date": str(pw.index[0].date()), "end_date": str(pw.index[-1].date())},
                "synthesis_methods": {"m": {"method": "size_conditional_elasticnet"}},
                "performance_evaluation": {
                    "top_k_strategy": {
                        "enabled": True, "top_k": 1, "rebalance_freq": "daily",
                        "score_source": "input_factor", "enable_tday_filter": False,
                        "init_cash": 10_000.0, "cost_rate": 0.0, "portfolio_audit_enabled": False,
                    }
                },
                "output_settings": {"save_alignment_data": False},
            },
            config_path=str(tmp_path / "cfg.json"), run_id="fb",
            factor_duckdb_path=None, price_duckdb_path=None, return_series_output_dir=None,
            frequency="1d", _vectorbt_result_summaries=[], _execution_metrics={},
            _p2_benchmark_done=True, skip_months_backtest=True, logger=logging.getLogger("test_fb"),
            _resolve_active_synthesis_name=lambda fn, synthesis_name=None: "m",
            _get_price_conn=lambda: conn,
            _get_complete_price_data_for_vectorbt=lambda s, a, b, _cp=complete_price: _cp,
            _use_slot_feeds=lambda: True, _get_slot=lambda: slot,
            _get_open_price_data=lambda s, a, b: None,
            _compute_dynamic_pools_for_topk=lambda a, b: {},
            _compute_execution_bars_fingerprint=lambda **kw: {"execution_bars_sha256": "0" * 64},
            _build_backtest_trial_id=lambda **kw: "t1",
            _extract_portfolio_returns=_capture_returns,
            _resolve_effective_execution_profile=lambda **kw: {},
            _resolve_universe_filter_snapshot=lambda *a, **kw: {},
        )
        run_vectorbt_backtest(synth, sc, "m", stacked, synthesis_name="m")
        assert len(synth._vectorbt_result_summaries) == 1
        assert "error" not in synth._vectorbt_result_summaries[0], synth._vectorbt_result_summaries[0]
        assert len(captured_pf) == 1
        return captured_pf[0]

    def _instrument(label: Any) -> Any:
        return label[-1] if isinstance(label, tuple) else label

    def _holdings_and_orders(pf: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        holdings = pf.assets().copy()
        holdings.columns = holdings.columns.map(_instrument)
        orders = pf.orders.records_readable.copy()
        orders["Column"] = orders["Column"].map(_instrument)
        return holdings, orders

    cutoff = dates[4]
    mutated = prices.copy()
    mutated.loc[mutated.index > cutoff, :] *= 100.0
    pf_fallback = _run(prices, scores, fallback=True)
    pf_normal = _run(prices, scores, fallback=False)
    pf_trunc = _run(prices.loc[:cutoff], scores.loc[:cutoff], fallback=True)
    pf_mut = _run(mutated, scores, fallback=True)

    # I1: history prefix invariance under truncation and future price perturbation.
    pd.testing.assert_series_equal(pf_fallback.returns().loc[:cutoff], pf_trunc.returns(), rtol=0.0, atol=1e-12)
    pd.testing.assert_series_equal(pf_fallback.returns().loc[:cutoff], pf_mut.returns().loc[:cutoff], rtol=0.0, atol=1e-12)

    # I6: fallback orders, holdings, and cash match normal complete-price path identically.
    actual_pos, actual_orders = _holdings_and_orders(pf_fallback)
    expected_pos, expected_orders = _holdings_and_orders(pf_normal)
    assert len(actual_orders) >= 2
    pd.testing.assert_frame_equal(actual_orders, expected_orders)
    pd.testing.assert_frame_equal(actual_pos, expected_pos, check_names=False)
    pd.testing.assert_series_equal(pf_fallback.cash(), pf_normal.cash(), check_names=False)


@pytest.mark.parametrize(
    "exc_cls",
    [AttributeError, TypeError, ValueError, RuntimeError],
    ids=["attribute_error", "type_error", "value_error", "runtime_error"],
)
def test_nere3265_run_vectorbt_backtest_propagates_programming_and_contract_errors(
    tmp_path: Path, exc_cls: type[Exception]
) -> None:
    """NERE-3265 TD-P0-2: outer run_vectorbt_backtest must never swallow programming/contract exceptions."""
    import logging
    from types import SimpleNamespace as NS
    from factor_synthesis.orchestration.backtest_bridge import run_vectorbt_backtest

    dates = pd.bdate_range("2026-01-05", periods=4)
    prices = pd.DataFrame({"A": [10.0, 11.0, 12.0, 13.0]}, index=dates)
    synth = NS(
        config={
            "analysis_period": {"start_date": "2026-01-05", "end_date": "2026-01-08"},
            "synthesis_methods": {"m": {"method": "size_conditional_elasticnet"}},
            "performance_evaluation": {"top_k_strategy": {"enabled": True, "top_k": 1}},
            "output_settings": {},
        },
        config_path=str(tmp_path / "cfg.json"), run_id="err",
        factor_duckdb_path=None, price_duckdb_path=None, return_series_output_dir=None,
        _vectorbt_result_summaries=[], logger=logging.getLogger("test_err"),
        _resolve_active_synthesis_name=lambda fn, synthesis_name=None: "m",
        _get_price_conn=lambda: None,
        _get_complete_price_data_for_vectorbt=lambda *a, **kw: (_ for _ in ()).throw(exc_cls("injected boom")),
    )
    with pytest.raises(exc_cls, match="injected boom"):
        run_vectorbt_backtest(synth, prices, "m", prices.rename_axis(index="date", columns="asset").stack(), synthesis_name="m")
