"""Tier 1/2 invariant tests for VectorBT portfolio conservation, cost monotonicity, and causality."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.futures_execution import FuturesExecutionConfig, execute_portfolio_simulation
from slots.declarative import build_declarative_slot
from utils.slots import SlotConfig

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
