"""Tests for vectorbt_native execution_record.v1 export and stdout regex removal."""

from __future__ import annotations

from datetime import date
import logging
from math import isinf, isnan
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.orchestration.backtest_bridge import extract_portfolio_returns, run_vectorbt_backtest
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.equity_runner import extract_results, format_results, write_execution_record_artifact
from factor_synthesis.vectorbt_adapter.equity_runner import artifacts
from factor_synthesis.vectorbt_adapter.futures.simulator import simulate_futures_contract_portfolio
from factor_synthesis.vectorbt_adapter.futures.types import FuturesExecutionConfig
from tools.agent_harness import metrics_parsers
from utils.contracts.execution_record import BackendId, ExecutionRecord, ExecutionRecordError, read_execution_record
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import ExecutionProfile, InstrumentSpec
from utils.trading_calendar import TradingCalendar

# Numeric baselines from dev b7273e07, with ratio availability specified by.
def _expected_ratio_status(n_obs: int, *, no_drawdown: bool = False) -> dict:
    reasons = {"calmar_ratio": "zero_drawdown", "sortino_ratio": "zero_downside_deviation"} if no_drawdown else {}
    return {
        ratio: {
            "status": "undefined" if ratio in reasons else "valid",
            "reason": reasons.get(ratio),
            "n_obs": n_obs,
            "basis": {"freq": "1D", "year_freq": "252D"},
        }
        for ratio in ("sharpe_ratio", "calmar_ratio", "sortino_ratio")
    }


_EQ_GOLDEN_ROW: dict[str, Any] = {
    "annual_return": 11.311703830653803, "annual_returns": {2024: 0.10475657162420537},
    "annual_turnover": 37.78139665506613, "avg_exposure": 1.0, "avg_holding_count": 2.0,
    "calmar_ratio": 7549.934716595355, "cost_rate": 0.001, "factor_name": "eq_factor",
    "holding_count_violation_dates": [], "holding_count_violation_days": 0,
    "max_drawdown": -0.0014982518730645156, "max_excess_holding_notional": 0.0, "max_holding_count": 2,
    "overlay": {"banding": False, "breadth_filter": False, "crisis_guard": False, "drawdown_control": False, "external_regime": None, "liquidity_cap": False, "max_weight": None, "partial_rebalance": None, "regime_filter": False, "strategy_plugin": None, "tranches": 1, "vol_targeting": False, "weighting": "signal"},
    "return_series_artifact": {"artifact_type": "algorithm_return_series", "format": "csv", "frequency": "daily", "return_column": "net_return", "selection_mode": "top_k", "top_k": 2, "top_pct": None, "trial_id": "eq_demo_top_k"},
    "selection_mode": "top_k", "sharpe_ratio": 21.630359383318794, "slippage": 0.0005,
    "sortino_ratio": 336.2793056962187, "synthesis_name": "eq_demo", "top_k": 2, "top_pct": None,
    "total_return": 0.10475657162420525, "trade_count": 5, "trial_id": "eq_demo_top_k",
    "metric_status": _expected_ratio_status(10),
}
_EQ_GOLDEN_SIG = {"annual_return": 11.311704, "max_drawdown": -0.001498, "sharpe_ratio": 21.630359, "sortino_ratio": 336.279306, "top_pct": None, "total_return": 0.104757, "yearly_returns": {"2024": 0.104757}}
_EQ_GOLDEN_QM = {"annual_return": 11.311703830653803, "calmar_ratio": 7549.934716595355, "has_backtest_summary": True, "has_benchmark_report": False, "has_ic_summary": False, "has_synthesis_diagnostic": False, "max_drawdown": -0.0014982518730645156, "sharpe_ratio": 21.630359383318794, "sortino_ratio": 336.2793056962187, "top_pct": None, "total_return": 0.10475657162420525, "trade_count": 5}

_FUT_GOLDEN_ROW: dict[str, Any] = {
    "annual_return": 0.6744900207887266, "annual_returns": {2025: 0.01650000000000018},
    "annual_turnover": 47.00639791291385, "avg_exposure": None, "avg_holding_count": 1.0,
    "calmar_ratio": None, "cost_rate": 0.0, "factor_name": "fut_factor",
    "holding_count_violation_dates": [], "holding_count_violation_days": 0,
    "max_drawdown": 0.0, "max_excess_holding_notional": 0.0, "max_holding_count": 1, "overlay": None,
    "return_series_artifact": {"artifact_type": "algorithm_return_series", "format": "csv", "frequency": "daily", "return_column": "net_return", "selection_mode": "top_k", "top_k": 1, "top_pct": None, "trial_id": "fut_demo_top_k"},
    "selection_mode": "top_k", "sharpe_ratio": 19.169740082685742, "slippage": 0.0,
    "sortino_ratio": None, "synthesis_name": "fut_demo", "top_k": 1, "top_pct": None,
    "total_return": 0.01649999999999996, "trade_count": 2, "trial_id": "fut_demo_top_k",
    "metric_status": _expected_ratio_status(8, no_drawdown=True),
}
_FUT_GOLDEN_SIG = {"annual_return": 0.67449, "max_drawdown": 0.0, "sharpe_ratio": 19.16974, "sortino_ratio": None, "top_pct": None, "total_return": 0.0165, "yearly_returns": {"2025": 0.0165}}
_FUT_GOLDEN_QM = {"annual_return": 0.6744900207887266, "calmar_ratio": None, "has_backtest_summary": True, "has_benchmark_report": False, "has_ic_summary": False, "has_synthesis_diagnostic": False, "max_drawdown": 0.0, "sharpe_ratio": 19.169740082685742, "sortino_ratio": None, "top_pct": None, "total_return": 0.01649999999999996, "trade_count": 2}


def _assert_nested_equal(actual: Any, expected: Any, path: str = "root") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual)}"
        assert set(actual.keys()) == set(expected.keys()), f"{path}: key mismatch {set(actual) ^ set(expected)}"
        for k in expected:
            _assert_nested_equal(actual[k], expected[k], f"{path}.{k}")
    elif expected is None:
        assert actual is None, f"{path}: expected None, got {actual!r}"
    elif isinstance(expected, float) and isnan(expected):
        assert isinstance(actual, float) and isnan(actual), f"{path}: {actual!r}"
    elif isinstance(expected, float) and isinf(expected):
        assert isinstance(actual, float) and isinf(actual) and (actual > 0) == (expected > 0), f"{path}: {actual!r}"
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual == expected, (
            f"{path}: {actual!r} != {expected!r}"
        )
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _assert_position_continuity(record: ExecutionRecord, cal: SessionCalendar) -> None:
    """Assert I6: pos_t == pos_{t-1} + fills_t on every session_date and instrument_id."""
    eq_dates = list(dict.fromkeys(record.equity["session_date"].to_pylist()))
    fills_by_date: dict[str, dict[str, float]] = {}
    for ts, inst, side, qty in zip(
        record.fills["timestamp_utc"].to_pylist(), record.fills["instrument_id"].to_pylist(),
        record.fills["side"].to_pylist(), record.fills["qty"].to_pylist(),
    ):
        sess = cal.session_at(ts, frequency="1d") or cal.session_at(ts)
        assert sess is not None, f"fill timestamp {ts!r} outside calendar"
        d = str(sess.session_date)
        fills_by_date.setdefault(d, {})
        fills_by_date[d][inst] = fills_by_date[d].get(inst, 0.0) + (float(qty) if side.lower() == "buy" else -float(qty))
    recorded_by_date: dict[str, dict[str, float]] = {}
    for d, inst, qty in zip(record.daily_positions["session_date"].to_pylist(), record.daily_positions["instrument_id"].to_pylist(), record.daily_positions["qty"].to_pylist()):
        recorded_by_date.setdefault(str(d), {})[str(inst)] = float(qty)
    prev: dict[str, float] = {}
    for d in eq_dates:
        day_fills, day_pos = fills_by_date.get(d, {}), recorded_by_date.get(d, {})
        next_prev: dict[str, float] = {}
        for inst in set(prev) | set(day_fills) | set(day_pos):
            expected = prev.get(inst, 0.0) + day_fills.get(inst, 0.0)
            actual = day_pos.get(inst, 0.0)
            assert actual == pytest.approx(expected, abs=1e-10, rel=1e-10), f"I6 violation on {d} for {inst}: {actual} != {expected}"
            if abs(actual) > 1e-12:
                next_prev[inst] = actual
        prev = next_prev


def _build_roll_slot(dates: pd.DatetimeIndex, *, delta: float, roll_idx: int = 4) -> Any:
    str_dates = [d.strftime("%Y-%m-%d") for d in dates]
    cal = SessionCalendar.from_verified_sessions(str_dates, str_dates[0], str_dates[-1], calendar_id="XSHG", template_calendar="XSHG")
    ts_utc = pd.to_datetime(cal.bar_grid("1d", str_dates[0], str_dates[-1])["timestamp_utc"], utc=True).tolist()
    base = np.array([3000.0 + 10.0 * i for i in range(len(dates))], dtype=float)
    new_close = base + float(delta)
    rows = []
    for i, (sid, ts) in enumerate(zip(str_dates, ts_utc)):
        cid = "RB2505" if i < roll_idx else "RB2510"
        px = base[i] if i < roll_idx else new_close[i]
        rows.append({"timestamp_utc": ts, "session_id": sid, "instrument_id": "RB", "concrete_instrument_id": cid, "open": px, "close": px})
        if i == roll_idx:
            rows.append({"timestamp_utc": ts, "session_id": sid, "instrument_id": "RB2505", "concrete_instrument_id": "RB2505", "open": base[i], "close": base[i]})
    bars_df = pd.DataFrame(rows)
    roll_date_str = str_dates[roll_idx]
    slot = SimpleNamespace(
        slot_id="synthetic_cn_futures", calendar=cal,
        bar_feed=SimpleNamespace(frequency="1d", options={}, read_execution_bars=lambda insts, frequency="1d", *, start_utc=None, end_utc=None, **_kw: bars_df.loc[bars_df["instrument_id"].isin({str(x) for x in insts}) | bars_df["concrete_instrument_id"].isin({str(x) for x in insts})].copy()),
        universe=SimpleNamespace(
            resolve_active_contract=lambda inst, *, as_of_utc, session_date=None: "RB2505" if str(session_date or pd.Timestamp(as_of_utc).strftime("%Y-%m-%d"))[:10] < roll_date_str else "RB2510",
            instrument_spec=lambda cid: InstrumentSpec(cid, "futures", "CNY", contract_multiplier=10.0, lot_size=1, expiry_date=date(2025, 12, 31)),
        ),
        microstructure=SimpleNamespace(
            execution_profile=ExecutionProfile("open", "open", 0, 0, "decimal", "endpoints_only", "cross_session"),
            has_explicit_fees=False, is_tradable=lambda **_kw: True,
            tradability_mask=lambda grid, **_kw: pd.Series(True, index=range(len(grid)), dtype=bool),
        ),
    )
    return slot, cal, pd.DataFrame({"RB": np.where(np.arange(len(dates)) < roll_idx, base, new_close)}, index=dates)


def _make_bridge_synth(tmp_path: Path, config: dict[str, Any], *, ret_dir: Path, prices: pd.DataFrame, slot: Any = None) -> Any:
    return SimpleNamespace(
        config=config, logger=logging.getLogger("bridge_ce1"), run_id="d4_run",
        config_path=str(tmp_path / "cfg.json"), return_series_output_dir=str(ret_dir),
        factor_duckdb_path=None, price_duckdb_path=None,
        _vectorbt_result_summaries=[], _bundle_backtests=[], _last_bundle_backtest=None,
        _p2_benchmark_done=False, price_table="price_data_daily", frequency="1d",
        _get_price_conn=lambda: None,
        _resolve_active_synthesis_name=lambda fn, synthesis_name=None: synthesis_name,
        _use_slot_feeds=lambda: slot is not None, _get_slot=lambda: slot,
        _get_complete_price_data_for_vectorbt=lambda *a, **k: (prices.copy(), None),
        _get_open_price_data=lambda *a, **k: prices.copy(),
        _compute_dynamic_pools_for_topk=lambda *a, **k: {},
        _compute_execution_bars_fingerprint=lambda **k: "fp_test",
        _build_backtest_trial_id=lambda **k: f"{k['synthesis_name']}_{k['selection_mode']}",
        _resolve_effective_execution_profile=lambda **k: {"entry": "open"},
        _resolve_universe_filter_snapshot=lambda *a, **k: None,
        _extract_portfolio_returns=extract_portfolio_returns,
    )


@pytest.mark.parametrize("mode", ["equity", "futures"])
def test_bridge_ce1_preserves_baseline_summary_and_exports_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """D4 (CE-1, CE-2, CE-3): real run_vectorbt_backtest -> Harness preserves exact b7273e07 baseline fields."""
    if mode == "equity":
        dates = pd.bdate_range("2024-01-02", periods=10)
        cal_stub = TradingCalendar(dates, "2024-01-01", "2024-01-21", annual_sessions_basis=252.0)
        monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: cal_stub)
        stocks = ["A", "B", "C", "D"]
        scores = pd.DataFrame([[4., 3., 2., 1.]] * 5 + [[1., 2., 3., 4.]] * 5, index=dates, columns=stocks)
        prices = pd.DataFrame({s: np.linspace(b, b + 1.8, 10) for s, b in zip(stocks, [10., 20., 15., 12.])}, index=dates)
        cfg = {"analysis_period": {"start_date": "2024-01-02", "end_date": "2024-01-15"}, "synthesis_methods": {"eq_demo": {"method": "size_conditional_elasticnet"}}, "performance_evaluation": {"top_k_strategy": {"top_k": 2, "cost_rate": 0.001, "slippage": 0.0005, "init_cash": 100_000.0, "score_source": "input_factor", "enable_tday_filter": False, "rebalance_freq": "weekly", "weighting": {"scheme": "signal"}}}}
        synth = _make_bridge_synth(tmp_path, cfg, ret_dir=tmp_path / "eq_ret", prices=prices)
        run_vectorbt_backtest(synth, scores, "eq_factor", prices.stack().rename_axis(["date", "asset"]), synthesis_name="eq_demo")
        golden_row, golden_sig, golden_qm = _EQ_GOLDEN_ROW, _EQ_GOLDEN_SIG, _EQ_GOLDEN_QM
        cal = SessionCalendar.from_verified_sessions([d.strftime("%Y-%m-%d") for d in dates], "2024-01-02", "2024-01-15", calendar_id="XSHG")
        init_cash, expected_mult = 100_000.0, 1.0
    else:
        dates = pd.bdate_range("2025-01-06", periods=8)
        slot, cal, prices = _build_roll_slot(dates, delta=0.0, roll_idx=4)
        scores = pd.DataFrame({"RB": [1.0] * len(dates)}, index=dates)
        cfg = {"analysis_period": {"start_date": "2025-01-06", "end_date": "2025-01-15"}, "synthesis_methods": {"fut_demo": {"method": "size_conditional_elasticnet"}}, "performance_evaluation": {"top_k_strategy": {"top_k": 1, "cost_rate": 0.0, "slippage": 0.0, "init_cash": 1_000_000.0, "score_source": "input_factor", "enable_tday_filter": False, "rebalance_freq": "weekly", "execution_mode": "futures_contract", "futures_execution": {"margin_rate": 0.1, "roll_sizing": "same_lots"}}}}
        synth = _make_bridge_synth(tmp_path, cfg, ret_dir=tmp_path / "fut_ret", prices=prices, slot=slot)
        run_vectorbt_backtest(synth, scores, "fut_factor", prices.stack().rename_axis(["date", "asset"]), synthesis_name="fut_demo")
        golden_row, golden_sig, golden_qm = _FUT_GOLDEN_ROW, _FUT_GOLDEN_SIG, _FUT_GOLDEN_QM
        init_cash, expected_mult = 1_000_000.0, 10.0

    assert len(synth._vectorbt_result_summaries) == 1
    row = synth._vectorbt_result_summaries[0]
    assert set(row) - {"execution_record_path", "record_metrics"} == set(golden_row)
    sanitized = dict(row)
    sanitized["return_series_artifact"] = {k: v for k, v in row["return_series_artifact"].items() if k not in {"path", "metadata_path", "data_refs"}}
    _assert_nested_equal({k: v for k, v in sanitized.items() if k not in {"execution_record_path", "record_metrics"}}, golden_row, f"{mode}.row")

    added = {"execution_record_path", "record_metrics"}
    expected_summary = {**golden_row, "backtest_signature": golden_sig}
    assembled = metrics_parsers._assemble_factor_synthesis_metrics(cfg, [], [dict(sanitized)], [], [], [])
    for label, summary in (
        ("backtest_summary", assembled["backtest_summary"]),
        ("qm.backtest_summary", assembled["quality_metrics"]["backtest_summary"]),
    ):
        _assert_nested_equal({k: v for k, v in summary.items() if k not in added}, expected_summary, f"{mode}.{label}")
    qm_actual = {**assembled["quality_metrics"], "backtest_summary": expected_summary}
    _assert_nested_equal(qm_actual, {
        **golden_qm, "backtest_summary": expected_summary, "metric_status": golden_row["metric_status"],
    }, f"{mode}.qm")
    assert assembled["backtest_runs"][0]["execution_record_path"] == row["execution_record_path"]
    assert assembled["backtest_runs"][0]["record_metrics"]["status"] == "ok"

    rec = read_execution_record(row["execution_record_path"])
    assert rec.metadata.backend_id is BackendId.VECTORBT_NATIVE and rec.fills.num_rows > 0
    assert all(m == expected_mult for m in rec.fills["multiplier"].to_pylist())
    _assert_position_continuity(rec, cal)
    csv_rets = pd.read_csv(row["return_series_artifact"]["path"])["net_return"].to_numpy(float)
    np.testing.assert_allclose(rec.equity["equity"].to_numpy(zero_copy_only=False), init_cash * np.cumprod(1.0 + csv_rets), rtol=1e-12, atol=0.0)
    assert "夏普比率" in format_results(row)


@pytest.mark.parametrize("delta", [0.0, 50.0, -30.0])
def test_futures_roll_execution_record_i3_and_i6(tmp_path: Path, delta: float) -> None:
    """CE-2 (I6), CE-3, CE-4 (I3): futures roll emits old-close + new-open fills, zero ghost pos, zero delta jump."""
    dates = pd.bdate_range("2025-01-06", periods=8)
    roll_idx = 4
    slot_ref, _, prices_ref = _build_roll_slot(dates, delta=0.0, roll_idx=roll_idx)
    slot_d, cal_d, prices_d = _build_roll_slot(dates, delta=delta, roll_idx=roll_idx)
    weights = pd.DataFrame({"RB": [0.06] + [np.nan] * 7}, index=dates)
    fcfg = FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1, roll_sizing="same_lots")

    def _run(slot_obj, price_df, name: str):
        pf, _ = simulate_futures_contract_portfolio(target_weights=weights, price_aligned=price_df, open_aligned=price_df, use_open=True, slot=slot_obj, frequency="1d", init_cash=1_000_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, config=fcfg, allow_short=True)
        runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1, "init_cash": 1_000_000.0, "cost_rate": 0.0, "slippage": 0.0}}, slot=slot_obj, return_series_output_dir=str(tmp_path / name), return_series_trial_id=name)
        return pf, extract_results(runner, pf)

    _, res_ref = _run(slot_ref, prices_ref, "ref")
    pf_d, res_d = _run(slot_d, prices_d, f"delta_{int(delta)}")
    rec_ref, rec_d = read_execution_record(res_ref["execution_record_path"]), read_execution_record(res_d["execution_record_path"])
    _assert_position_continuity(rec_d, cal_d)
    roll_date_str = dates[roll_idx].strftime("%Y-%m-%d")
    roll_fills = [(i, s, q) for t, i, s, q in zip(rec_d.fills["timestamp_utc"].to_pylist(), rec_d.fills["instrument_id"].to_pylist(), rec_d.fills["side"].to_pylist(), rec_d.fills["qty"].to_pylist()) if str(cal_d.session_at(t, frequency="1d").session_date) == roll_date_str]
    assert len(roll_fills) == 2 and roll_fills[0][:2] == ("RB2505", "sell") and roll_fills[1][:2] == ("RB2510", "buy") and roll_fills[0][2] == roll_fills[1][2]
    assert [i for d, i in zip(rec_d.daily_positions["session_date"].to_pylist(), rec_d.daily_positions["instrument_id"].to_pylist()) if d == roll_date_str] == ["RB2510"]
    eq_d = rec_d.equity["equity"].to_numpy(zero_copy_only=False)
    np.testing.assert_allclose(eq_d, 1_000_000.0 * np.cumprod(1.0 + pf_d.returns().to_numpy(dtype=float)), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(eq_d, rec_ref.equity["equity"].to_numpy(zero_copy_only=False), rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(rec_d.equity["pnl"].to_numpy(zero_copy_only=False), rec_ref.equity["pnl"].to_numpy(zero_copy_only=False), rtol=1e-12, atol=1e-10)


def test_native_record_preserves_daily_session_grid(tmp_path: Path) -> None:
    """D1 (I1/I2): 24/7 daily grid preserves exact session_date & timestamps under prefix/perturbation."""
    import vectorbt as vbt

    cal = SessionCalendar("24/7", "2024-01-02", "2024-01-04")
    grid = cal.bar_grid("1d", "2024-01-02", "2024-01-04")
    axis = pd.DatetimeIndex(grid["timestamp_utc"])
    runner = SimpleNamespace(slot=SimpleNamespace(calendar=cal), frequency="1d", return_series_output_dir=tmp_path)

    def export(trial: str, prices: list[float]):
        n = len(prices)
        runner.return_series_trial_id = trial
        pf = vbt.Portfolio.from_orders(pd.Series(prices, index=axis[:n]), [1.0, 0.0, 0.0][:n], init_cash=1000.0, freq="1d")
        return read_execution_record(write_execution_record_artifact(runner, pf)[0]).equity

    prefix = export("prefix", [100.0, 101.0])
    assert prefix["session_date"].to_pylist() == grid["session_id"].iloc[:2].tolist()
    for trial, last in [("full", 102.0), ("perturbed", 500.0)]:
        full = export(trial, [100.0, 101.0, last])
        assert full["timestamp_utc"].to_pylist() == list(axis) and full.slice(0, 2).equals(prefix)


def test_hourly_fill_year_does_not_depend_on_future_bars(tmp_path: Path) -> None:
    """D1 (I1/I2): declared 1h frequency prevents cross-year hourly bars from being misclassified as 1d."""
    import vectorbt as vbt

    cal = SessionCalendar("24/7", "2023-12-31", "2024-01-02")
    axis = pd.date_range("2023-12-31 23:00", periods=3, freq="1h", tz="UTC")
    for n in (2, 3):
        runner = SimpleNamespace(slot=SimpleNamespace(calendar=cal), frequency="1h", return_series_output_dir=tmp_path, return_series_trial_id=str(n))
        pf = vbt.Portfolio.from_orders(pd.Series([100., 100., 500.][:n], index=axis[:n]), [0., 1., 0.][:n], init_cash=1000., freq="1h")
        _, metrics = write_execution_record_artifact(runner, pf)
        assert {row["year"]: row["turnover"] for row in metrics["yearly"]} == {2023: 0.0, 2024: 0.1}


def test_native_snapshot_hash_includes_concrete_roll_exit(tmp_path: Path) -> None:
    """D3 + D2: concrete roll exit bar price change alters snapshot_manifest_sha256 and content-addressed path."""
    dates = pd.bdate_range("2025-01-06", periods=8)
    weights = pd.DataFrame({"RB": [0.06] + [np.nan] * 7}, index=dates)
    config = FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1)

    def export(old_price: float):
        slot, _, prices = _build_roll_slot(dates, delta=0.0)
        read_bars = slot.bar_feed.read_execution_bars
        def read(*args, **kwargs):
            bars = read_bars(*args, **kwargs)
            bars.loc[bars.instrument_id.eq("RB2505"), ["open", "close"]] = old_price
            return bars
        slot.bar_feed.read_execution_bars = read
        pf, _ = simulate_futures_contract_portfolio(target_weights=weights, price_aligned=prices, open_aligned=prices, use_open=True, slot=slot, frequency="1d", init_cash=1_000_000., buy_cost_rate=0., sell_cost_rate=0., slippage=0., config=config, allow_short=True)
        runner = SimpleNamespace(slot=slot, frequency="1d", return_series_output_dir=tmp_path / "shared", return_series_trial_id="same", _last_price_snapshot_frames=(prices, prices), _last_target_weights=weights, futures_execution_config=config)
        path, _ = write_execution_record_artifact(runner, pf)
        return path, read_execution_record(path)

    pa_path, a = export(3040.)
    pb_path, b = export(3090.)
    assert [r.equity["equity"][-1].as_py() for r in (a, b)] == [1_001_400., 1_002_400.]
    assert a.metadata.snapshot_manifest_sha256 != b.metadata.snapshot_manifest_sha256
    assert pa_path != pb_path


def test_native_record_snapshot_hash_changes_with_prices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """D2: relocation-invariant hashes, content-addressed rerun preserves old bytes, CSV parity, idempotent reuse, no diag fallback."""
    dates = pd.bdate_range("2024-01-02", periods=5)
    cal = TradingCalendar(dates, dates[0], dates[-1])
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: cal)
    cfg = {"top_k_strategy": {"top_k": 1, "init_cash": 1000.0, "score_source": "input_factor", "enable_tday_filter": False}}
    scores = pd.DataFrame({"A": [2.0] * 5, "B": [1.0] * 5}, index=dates)

    def export(name: str, last: float):
        prices = pd.DataFrame({"A": [10.0, 11.0, 12.0, 13.0, last], "B": [20.0] * 5}, index=dates)
        runner = VectorBTBacktestRunner(cfg, return_series_output_dir=str(tmp_path / name), return_series_trial_id="same-trial")
        return runner.run_backtest(scores, prices, open_df=prices, rebalance_dates=[dates[1]])

    r_orig, r_reloc = export("original", 14.0), export("relocated", 14.0)
    m_orig, m_reloc = read_execution_record(r_orig["execution_record_path"]).metadata, read_execution_record(r_reloc["execution_record_path"]).metadata
    assert m_orig.signal_file_sha256 == m_reloc.signal_file_sha256 and m_orig.snapshot_manifest_sha256 == m_reloc.snapshot_manifest_sha256

    p1 = Path(r_orig["execution_record_path"])
    before_bytes = {f.name: f.read_bytes() for f in sorted(p1.iterdir())}
    mtime1 = (p1 / "record.json").stat().st_mtime_ns
    assert export("original", 14.0)["execution_record_path"] == str(p1) and (p1 / "record.json").stat().st_mtime_ns == mtime1

    r_changed = export("original", 100.0)
    p2 = Path(r_changed["execution_record_path"])
    assert p2 != p1 and read_execution_record(p2).metadata.snapshot_manifest_sha256 != m_orig.snapshot_manifest_sha256
    assert {f.name: f.read_bytes() for f in sorted(p1.iterdir())} == before_bytes
    csv_rets = pd.read_csv(r_changed["return_series_artifact"]["path"])["net_return"].to_numpy(float)
    np.testing.assert_allclose(read_execution_record(p2).equity["equity"].to_numpy(zero_copy_only=False), 1000.0 * np.cumprod(1.0 + csv_rets), rtol=1e-12, atol=0.0)

    # diagnostics_output_dir alone does NOT write execution_records
    p_diag = pd.DataFrame({"A": [10., 11., 12., 13., 14.], "B": [20.] * 5}, index=dates)
    res_diag = VectorBTBacktestRunner(cfg, diagnostics_output_dir=str(tmp_path / "diag_only"), return_series_trial_id="alignment").run_backtest(scores, p_diag, open_df=p_diag, rebalance_dates=[dates[1]])
    assert "execution_record_path" not in res_diag and not (tmp_path / "diag_only" / "execution_records").exists()


def test_native_equity_costs_match_realized_loss(tmp_path: Path) -> None:
    """Gate 1 #3: buy/sell slippage uses reference price difference so commission + slippage == -pnl."""
    import vectorbt as vbt

    dates = pd.bdate_range("2024-01-02", periods=3)
    pf = vbt.Portfolio.from_orders(pd.Series([100.0] * 3, index=dates), [0.0, 1.0, -1.0], init_cash=1000.0, slippage=0.1, fees=0.01, freq="1d")
    runner = SimpleNamespace(frequency="1d", return_series_output_dir=tmp_path, return_series_trial_id="cost", slippage=0.1)
    record = read_execution_record(write_execution_record_artifact(runner, pf)[0])
    assert record.costs["slippage"].to_pylist() == pytest.approx([0.0, 10.0, 10.0])
    assert np.array(record.costs["commission"].to_pylist()) + np.array(record.costs["slippage"].to_pylist()) == pytest.approx(-np.array(record.equity["pnl"].to_pylist()))


def test_daily_export_keeps_declared_frequency_with_intraday_feed(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """R1 (I1/I2): declared 1d frequency is never inferred from 1h feed; undeclared frequency skips export."""
    import vectorbt as vbt

    cal = SessionCalendar("XSHG", "2025-01-06", "2025-01-07")
    axis = pd.DatetimeIndex(cal.bar_grid("1d", "2025-01-06", "2025-01-07")["timestamp_utc"])
    slot = SimpleNamespace(calendar=cal, bar_feed=SimpleNamespace(frequency="1h"))
    runner = SimpleNamespace(slot=slot, frequency="1d", return_series_output_dir=tmp_path)
    equity = []
    for n in (1, 2):
        runner.return_series_trial_id = str(n)
        prices = pd.Series([100.0, 101.0][:n], index=axis[:n])
        pf = vbt.Portfolio.from_orders(prices, [1.0, 0.0][:n], init_cash=1000.0, freq="1d")
        path, _ = write_execution_record_artifact(runner, pf)
        equity.append(read_execution_record(path).equity)
    assert equity[0]["session_date"].to_pylist() == ["2025-01-06"]
    assert equity[0].equals(equity[1].slice(0, 1))

    undeclared = SimpleNamespace(slot=slot, return_series_output_dir=tmp_path, return_series_trial_id="none_freq")
    with caplog.at_level(logging.WARNING):
        assert write_execution_record_artifact(undeclared, pf) == (None, None)
    assert any("declared frequency" in rec.message for rec in caplog.records)


def test_identical_concurrent_record_exports_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 (D2): concurrent identical first-time writes reuse one record dir with no leftover temp dirs."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import vectorbt as vbt

    prices = pd.Series([100.0, 101.0], index=pd.date_range("2025-01-06", periods=2))
    pf = vbt.Portfolio.from_orders(prices, [1.0, 0.0], init_cash=1000.0, freq="1d")
    runner = SimpleNamespace(frequency="1d", return_series_output_dir=tmp_path, return_series_trial_id="same")
    writer, gate = artifacts.write_execution_record, Barrier(2)

    def publish(*args: Any, **kwargs: Any) -> Path:
        gate.wait(timeout=8)
        return writer(*args, **kwargs)

    monkeypatch.setattr(artifacts, "write_execution_record", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(artifacts.write_execution_record_artifact, runner, pf) for _ in range(2)]
        first, second = (job.result() for job in jobs)
    assert first[0] == second[0]
    assert first[1]["status"] == second[1]["status"] == "ok"
    assert [p.resolve() for p in (tmp_path / "execution_records" / "same").iterdir()] == [Path(first[0]).resolve()]


@pytest.mark.parametrize("read_error", [ExecutionRecordError, OSError, ValueError, RuntimeError])
def test_record_publish_conflict_preserves_expected_read_error_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_error: type[Exception],
) -> None:
    destination = tmp_path / "record"
    publish_error = FileExistsError("competing writer published first")
    retry_error = read_error("unable to read competing record")
    real_writer = artifacts.write_execution_record

    def publish_then_conflict(*args: Any, **kwargs: Any) -> None:
        real_writer(*args, **kwargs)
        raise publish_error

    def fail_read(path: Path) -> None:
        assert path == destination and (path / "record.json").is_file()
        raise retry_error

    monkeypatch.setattr(artifacts, "write_execution_record", publish_then_conflict)
    monkeypatch.setattr(artifacts, "read_execution_record", fail_read)
    equity = pd.Series([1000.0, 1000.0], index=pd.date_range("2025-01-06", periods=2))
    expected = retry_error if read_error is RuntimeError else publish_error
    with pytest.raises(type(expected)) as caught:
        write_execution_record_artifact(
            SimpleNamespace(frequency="1d", init_cash=1000.0),
            SimpleNamespace(value=lambda: equity),
            orders_frame=pd.DataFrame(), output_record_dir=destination,
        )
    assert caught.value is expected
    assert read_execution_record(destination).equity["equity"].to_pylist() == [1000.0, 1000.0]


def test_native_weekly_record_preserves_summary(tmp_path: Path) -> None:
    """D1' (I2): weekly declared frequency resolves weekly session anchors without breaking summary."""
    import vectorbt as vbt

    cal = SessionCalendar("XSHG", "2025-01-06", "2025-01-17")
    axis = pd.DatetimeIndex(cal.bar_grid("1w")["timestamp_utc"])
    slot = SimpleNamespace(calendar=cal, microstructure=SimpleNamespace(execution_profile=None))
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1}},
        slot=slot,
        frequency="1w",
        return_series_output_dir=tmp_path,
        return_series_trial_id="weekly",
    )
    pf = vbt.Portfolio.from_orders(
        pd.Series([100.0, 110.0], index=axis), [1.0, 0.0], init_cash=1000.0, freq="7D"
    )
    result = extract_results(runner, pf)
    assert "error" not in result, result.get("error")
    assert (result["total_return"], result["trade_count"]) == (0.01, 1)
    record = read_execution_record(result["execution_record_path"])
    assert record.equity["session_date"].to_pylist() == ["2025-01-10", "2025-01-17"]
    assert result["record_metrics"]["status"] == "ok"


def test_nere3171_record_annualization_is_independent_of_first_session() -> None:
    """NERE-3171 Gate 1 R1 #2: intraday periods_per_year is invariant to half-day first session and honors slot config."""
    from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import _resolve_record_periods_per_year

    cal = SessionCalendar("NYSE", "2026-11-23", "2026-12-04")
    early = _resolve_record_periods_per_year(cal, "1h", ["2026-11-27"], view="RTH")
    regular = _resolve_record_periods_per_year(cal, "1h", ["2026-11-30"], view="RTH")
    assert early == regular == 1764.0
    declared_slot = SimpleNamespace(
        market_db_profile=SimpleNamespace(market_rules={"bars_per_session": {"1h": 6}}),
        bar_feed=SimpleNamespace(view="RTH", bucket_strategy="segment_anchored"),
    )
    assert _resolve_record_periods_per_year(cal, "1h", ["2026-11-27"], slot=declared_slot) == 252.0 * 6.0


def test_nere3502_reuse_record_refreshes_stale_periods_per_year(tmp_path: Path) -> None:
    """NERE-3502 CB-7 (I2/I5): reusing a content-matching record refreshes stale periods_per_year atomically."""
    import json

    w_mon = SessionCalendar("W_MON", "2025-01-01", "2025-12-31", custom_sessions={
        "timezone": "UTC", "weekdays": [0],
        "segments": [{"open": "09:00", "close": "13:00", "open_day_offset": 0, "close_day_offset": 0}],
    })
    dates = w_mon.sessions("2025-01-06", "2025-01-27")
    equity = pd.Series([1000.0, 1010.0, 1020.0, 1035.0], index=dates)
    slot = SimpleNamespace(calendar=w_mon, bar_feed=SimpleNamespace(view="ETH", bucket_strategy=None))
    runner = SimpleNamespace(
        slot=slot, frequency="1d", init_cash=1000.0,
        return_series_output_dir=tmp_path, return_series_trial_id="wmon_trial",
    )
    pf = SimpleNamespace(value=lambda: equity)

    # 1. Explicit output_record_dir: stale 252.0 metadata is refreshed to 365/7 on matching content reuse.
    dst = tmp_path / "explicit_record"
    path1, metrics1 = write_execution_record_artifact(runner, pf, orders_frame=pd.DataFrame(), output_record_dir=dst)
    assert read_execution_record(path1).metadata.periods_per_year == pytest.approx(365.0 / 7.0)
    assert metrics1["annual_trading_days"] == pytest.approx(365.0 / 7.0)

    meta_path = Path(path1) / "record.json"
    stale_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    stale_payload["periods_per_year"] = 252.0
    meta_path.write_text(json.dumps(stale_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert read_execution_record(path1).metadata.periods_per_year == 252.0

    path2, metrics2 = write_execution_record_artifact(runner, pf, orders_frame=pd.DataFrame(), output_record_dir=dst)
    assert Path(path2) == dst
    assert read_execution_record(path2).metadata.periods_per_year == pytest.approx(metrics2["annual_trading_days"])
    assert read_execution_record(path2).metadata.periods_per_year == pytest.approx(365.0 / 7.0)

    # 2. Auto-path (output_record_dir=None) isolates distinct periods_per_year without mutating prior path.
    auto_path1, _ = write_execution_record_artifact(runner, pf, orders_frame=pd.DataFrame())
    auto_meta = Path(auto_path1) / "record.json"
    auto_stale = json.loads(auto_meta.read_text(encoding="utf-8"))
    auto_stale["periods_per_year"] = 252.0
    auto_meta.write_text(json.dumps(auto_stale, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    auto_path2, auto_metrics2 = write_execution_record_artifact(runner, pf, orders_frame=pd.DataFrame())
    assert auto_path2 != auto_path1
    assert read_execution_record(auto_path1).metadata.periods_per_year == 252.0
    assert read_execution_record(auto_path2).metadata.periods_per_year == pytest.approx(auto_metrics2["annual_trading_days"])
    auto_path3, _ = write_execution_record_artifact(runner, pf, orders_frame=pd.DataFrame())
    assert auto_path3 == auto_path2

    # 3. Genuine content collision still fails closed with ExecutionRecordError without overwriting dst.
    altered_equity = pd.Series([1000.0, 1010.0, 1020.0, 1099.0], index=dates)
    with pytest.raises(ExecutionRecordError, match="content key collision"):
        write_execution_record_artifact(
            runner, SimpleNamespace(value=lambda: altered_equity),
            orders_frame=pd.DataFrame(), output_record_dir=dst,
        )
    assert read_execution_record(dst).equity["equity"].to_pylist() == [1000.0, 1010.0, 1020.0, 1035.0]


def test_nere3502_automatic_record_path_preserves_distinct_annualization(tmp_path: Path) -> None:
    """NERE-3502 R1 P1-3 (CB-7): auto-path keeps distinct valid annualization bases isolated."""
    cal = SessionCalendar("XSHG", "2025-01-06", "2025-01-10")
    times = pd.date_range("2025-01-06T01:30:00Z", periods=4, freq="D")
    pf = SimpleNamespace(value=lambda: pd.Series([1000.0, 1010.0, 1005.0, 1020.0], index=times))

    def export(bucket_strategy: str) -> str:
        feed = SimpleNamespace(view="ETH", bucket_strategy=bucket_strategy)
        slot = SimpleNamespace(calendar=cal, bar_feed=feed)
        runner = SimpleNamespace(
            slot=slot, frequency="90min", init_cash=1000.0,
            return_series_output_dir=tmp_path, return_series_trial_id="same-trial",
        )
        return write_execution_record_artifact(runner, pf, orders_frame=pd.DataFrame())[0]

    first = export("segment_anchored")
    second = export("session_clock")
    assert first != second
    assert read_execution_record(first).metadata.periods_per_year == 1008.0
    assert read_execution_record(second).metadata.periods_per_year == 756.0
    assert export("session_clock") == second


@pytest.mark.parametrize("gap", [None, 0., 50., -30.], ids=["equity", "flat", "up", "down"])
def test_session_year_report(gap, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3804: the roll and recovery at 23:00 UTC belong to next year's session."""
    import vectorbt as vbt
    from factor_synthesis.vectorbt_adapter.futures import types

    cal = SessionCalendar("night", "2024-12-31", "2025-01-01", custom_sessions={
        "timezone": "UTC", "weekdays": [0, 1, 2, 3, 4],
        "segments": [{"open": "23:00", "close": "01:00"}],
    })
    bars = cal.bar_grid("1h")
    axis = pd.DatetimeIndex(bars["timestamp_utc"])
    assert axis[2] == pd.Timestamp("2024-12-31 23:00Z")
    slot = SimpleNamespace(
        slot_id="night", calendar=cal, market_db_profile=None,
        microstructure=SimpleNamespace(
            execution_profile=ExecutionProfile("open", "open", 0, 0, "decimal", "endpoints_only", "cross_session"),
            has_explicit_fees=False, is_tradable=lambda **kw: True,
            tradability_mask=lambda grid, **kw: pd.Series(True, index=range(len(grid))),
        ),
    )
    if gap is None:
        pf = vbt.Portfolio.from_orders(
            pd.Series([90., 90., 99., 99.], index=axis), [1., 0., 0., 0.],
            price=100., init_cash=100., freq="1h",
        )
    else:
        bars["instrument_id"] = "A"
        bars["concrete_instrument_id"] = ["C1", "C1", "C2", "C2"]
        bars["open"] = [100., 90., 90. + gap, 99. + gap]
        bars["close"] = [90., 90., 99. + gap, 99. + gap]
        old = bars.iloc[[2]].assign(instrument_id="C1", concrete_instrument_id="C1", open=90., close=90.)
        feed = pd.concat([bars, old], ignore_index=True)
        slot.bar_feed = SimpleNamespace(
            frequency="1h", options={},
            read_execution_bars=lambda insts, frequency, **kw: feed[feed.instrument_id.isin(insts)].copy(),
        )
        slot.universe = SimpleNamespace(
            resolve_active_contract=lambda inst, **kw: "C1" if kw["session_date"] == "2024-12-31" else "C2",
            instrument_spec=lambda cid: InstrumentSpec(cid, "futures", "CNY", contract_multiplier=1., lot_size=1),
        )
        pf, diag = simulate_futures_contract_portfolio(
            target_weights=pd.DataFrame({"A": [1., np.nan, np.nan, np.nan]}, index=axis),
            price_aligned=pd.DataFrame({"A": bars["close"].to_numpy()}, index=axis),
            open_aligned=pd.DataFrame({"A": bars["open"].to_numpy()}, index=axis),
            use_open=True, slot=slot, frequency="1h", vbt_freq="1h", year_freq=pd.Timedelta(hours=504),
            init_cash=100., buy_cost_rate=0., sell_cost_rate=0., slippage=0.,
            config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1, roll_sizing="same_lots"),
        )
        assert diag["roll_events"][0]["price_gap"] == pytest.approx(gap)
        assert list(pf.lots_history["A"]) == [1, 1, 1, 1]
        with monkeypatch.context() as mp:
            for available in (True, False):
                mp.setattr(types, "_VBT_AVAILABLE", available)
                assert (pf._accessor() is not None) == available
                assert pf.annual_returns().to_dict() == pytest.approx({2024: -0.1, 2025: 0.1})
                assert pf.max_drawdown() == pytest.approx(-0.1)

    runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1}}, slot=slot, frequency="1h")
    report = extract_results(runner, pf)
    np.testing.assert_allclose(pf.returns(), [-0.1, 0., 0.1, 0.])
    assert report["annual_returns"] == pytest.approx({2024: -0.1, 2025: 0.1})
    assert np.prod([1 + r for r in report["annual_returns"].values()]) - 1 == pytest.approx(report["total_return"])
    assert report["annual_return"] == pytest.approx(0.99 ** (504 / 4) - 1)
    assert report["max_drawdown"] == pytest.approx(-0.1)
    assert report["calmar_ratio"] == pytest.approx(report["annual_return"] / 0.1)


def test_equity_first_loss_and_year_prefix() -> None:
    import vectorbt as vbt

    dates = pd.to_datetime(["2024-02-29", "2024-12-31", "2025-01-02"])
    cal = SessionCalendar.from_verified_sessions(dates, dates[0], dates[-1], calendar_id="XSHG")
    slot = SimpleNamespace(calendar=cal, microstructure=SimpleNamespace(execution_profile=None))
    runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1}}, slot=slot)
    for prices in ([90., 90.], [90., 90., 99.], [90., 90., 1.]):
        pf = vbt.Portfolio.from_orders(
            pd.Series(prices, index=dates[:len(prices)]), [1., 0., 0.][:len(prices)],
            price=100., init_cash=100., freq="1d",
        )
        report = extract_results(runner, pf)
        assert report["max_drawdown"] == pytest.approx(min(prices) / 100. - 1)
        assert report["annual_returns"][2024] == pytest.approx(-0.1)
