"""Tests for liquidity_cap application and regime_filter in the overlay path."""

from __future__ import annotations

import importlib
import hashlib
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from calendar_test_support import seed_calendar
from market_db_samples import declare_market_db

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

VectorBTBacktestRunner = importlib.import_module(
    "factor_synthesis.vectorbt_adapter.backtest_runner"
).VectorBTBacktestRunner


def _make_adv_duckdb(adv_rows, as_of: str = "2024-01-10") -> duckdb.DuckDBPyConnection:
    """Real in-memory DuckDB market fixture seeded with daily traded value rows."""
    conn = duckdb.connect(":memory:")
    declare_market_db(conn, "cn_equity")
    seed_calendar(conn, "2023-12-01", "2024-01-31")
    conn.execute(
        "CREATE TABLE price_data_daily ("
        "stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, "
        "close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, "
        "paused INTEGER, high_limit DOUBLE, low_limit DOUBLE)"
    )
    conn.executemany(
        "INSERT INTO price_data_daily VALUES "
        "(?, CAST(? AS DATE), 10.0, 10.0, 10.0, 10.0, ?, ?, 1.0, 0, 11.0, 9.0)",
        [(code, as_of, float(adv) / 10.0, float(adv)) for code, adv in adv_rows],
    )
    return conn


def _make_index_duckdb(frame: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """Real in-memory DuckDB market fixture seeded with index_price_daily rows."""
    conn = duckdb.connect(":memory:")
    declare_market_db(conn, "cn_equity")
    seed_calendar(conn, "2022-01-01", "2024-01-01")
    conn.register("_idx_frame", frame)
    conn.execute(
        "CREATE TABLE index_price_daily AS "
        "SELECT CAST(date AS DATE) AS date, index_code, close FROM _idx_frame"
    )
    conn.unregister("_idx_frame")
    return conn


def _runner(strategy_extra=None, holding_period=1):
    strategy = {"top_pct": 0.05, "holding_period": holding_period, "cost_rate": 0.003}
    strategy.update(strategy_extra or {})
    return VectorBTBacktestRunner({"top_k_strategy": strategy})


def test_overlay_defaults_keep_new_features_disabled():
    runner = _runner()
    assert runner.overlay_active is False
    assert runner.overlay["liquidity_cap"]["enabled"] is False
    assert runner.overlay["risk_overlay"]["regime_filter"]["enabled"] is False


def test_external_daily_signal_expires_and_keeps_legacy_opt_in(tmp_path):
    path = tmp_path / "signal.parquet"
    dates = pd.to_datetime(["2023-12-01", "2023-12-06"])
    signal = pd.DataFrame({"effective_date": dates[:1],
                           "observed_through": pd.to_datetime(["2023-11-30"]),
                           "valid_until": dates[:1], "regime_score": [-1.]})
    signal.to_parquet(path, index=False)
    external = {"enabled": True, "position_plugin_id": "one_sided_linear_v1",
                "signal_path": str(path), "signal_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "require_valid_until": True, "missing_exposure": 1.0}
    runner = _runner({"risk_overlay": {"external_regime": external}})
    try:
        returns = pd.Series(0., index=dates)
        exposure = runner._compute_exposure_by_date(returns, list(dates), pd.DataFrame(index=dates), [])
        assert exposure[dates[0]] == .5
        assert exposure[dates[1]] == 1.0  # no unbounded ffill
        signal.drop(columns="valid_until").to_parquet(path, index=False)
        cfg = dict(runner.overlay["risk_overlay"]["external_regime"])
        cfg["signal_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="requires valid_until"):
            runner._load_external_regime_signal(cfg)
        cfg["require_valid_until"] = False
        assert len(runner._load_external_regime_signal(cfg)) == 1
    finally:
        runner.close()


def test_liquidity_cap_and_regime_activate_overlay():
    liq = _runner({"liquidity_cap": {"enabled": True}})
    assert liq.overlay_active is True
    regime = _runner({"risk_overlay": {"regime_filter": {"enabled": True}}})
    assert regime.overlay_active is True
    assert regime._risk_overlay_active(regime.overlay) is True


def test_apply_liquidity_cap_clips_and_redistributes():
    runner = _runner(
        {
            "liquidity_cap": {
                "enabled": True,
                "adv_lookback_days": 20,
                "max_participation": 0.1,
                "capital_base": 10_000_000,
            }
        }
    )
    # A is illiquid: cap = 0.1 * 1_000_000 * 1 / 10_000_000 = 0.01
    # B and C are deep enough to absorb the excess.
    conn = _make_adv_duckdb(
        [("A", 1_000_000.0), ("B", 500_000_000.0), ("C", 500_000_000.0)]
    )
    try:
        runner.price_db_conn = conn
        weights = {"A": 0.5, "B": 0.25, "C": 0.25}
        capped = runner._apply_liquidity_cap(weights, "2024-01-10", deployed_capital=10_000_000)
        assert capped["A"] == 1e-2 or abs(capped["A"] - 0.01) < 1e-9
        # Total weight preserved because B/C had headroom.
        assert abs(sum(capped.values()) - 1.0) < 1e-9
        assert capped["B"] > 0.25 and capped["C"] > 0.25
    finally:
        conn.close()


def test_apply_liquidity_cap_residual_goes_to_cash_when_all_capped():
    runner = _runner(
        {
            "liquidity_cap": {
                "enabled": True,
                "adv_lookback_days": 20,
                "max_participation": 0.1,
                "capital_base": 100_000_000,
            }
        }
    )
    # Both names capped at 0.1 * 2_000_000 / 100_000_000 = 0.002.
    conn = _make_adv_duckdb([("A", 2_000_000.0), ("B", 2_000_000.0)])
    try:
        runner.price_db_conn = conn
        capped = runner._apply_liquidity_cap({"A": 0.5, "B": 0.5}, "2024-01-10", deployed_capital=100_000_000)
        assert abs(capped["A"] - 0.002) < 1e-9
        assert abs(capped["B"] - 0.002) < 1e-9
        assert sum(capped.values()) < 1.0  # residual stays in cash
    finally:
        conn.close()


def test_apply_liquidity_cap_keeps_names_without_adv_data():
    runner = _runner({"liquidity_cap": {"enabled": True, "capital_base": 10_000_000}})
    conn = _make_adv_duckdb([("A", 1_000_000.0)])  # no row for B
    try:
        runner.price_db_conn = conn
        capped = runner._apply_liquidity_cap({"A": 0.5, "B": 0.5}, "2024-01-10", deployed_capital=10_000_000)
        assert capped["B"] >= 0.5  # untouched or grew via redistribution
    finally:
        conn.close()


def test_regime_spread_zscore_flags_microcap_crash():
    dates = pd.date_range("2022-01-03", periods=400, freq="B")
    rng = np.random.default_rng(7)
    bench = pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0002, 0.005, len(dates))), index=dates)
    micro_rets = rng.normal(0.0002, 0.005, len(dates))
    micro_rets[-15:] = -0.04  # micro-cap crash at the tail
    micro = pd.Series(100.0 * np.cumprod(1 + micro_rets), index=dates)
    frame = pd.concat(
        [
            pd.DataFrame({"date": dates, "index_code": "399101.XSHE", "close": micro.values}),
            pd.DataFrame({"date": dates, "index_code": "000300.XSHG", "close": bench.values}),
        ],
        ignore_index=True,
    )
    runner = _runner({"risk_overlay": {"regime_filter": {"enabled": True}}})
    conn = _make_index_duckdb(frame)
    try:
        runner.price_db_conn = conn
        z = runner._regime_spread_zscore(runner.overlay["risk_overlay"]["regime_filter"])
        assert z is not None and len(z) > 0
        assert float(z.iloc[-1]) < -2.0  # crash shows up as a strongly negative z
    finally:
        conn.close()


def test_compute_exposure_applies_regime_derisk_and_exit():
    runner = _runner(
        {
            "risk_overlay": {
                "regime_filter": {
                    "enabled": True,
                    "derisk_z": -1.5,
                    "derisk_exposure": 0.5,
                    "exit_z": -2.5,
                }
            }
        }
    )
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    z = pd.Series([0.0, 0.0, -1.8, -1.8, -3.0, -3.0], index=dates)
    runner._regime_spread_zscore = lambda rf: z  # bypass DB
    returns = pd.Series(0.001, index=dates)
    rebalance_dates = [dates[1], dates[3], dates[5]]
    price_df = pd.DataFrame({"A": 1.0}, index=dates)
    exposure = runner._compute_exposure_by_date(returns, rebalance_dates, price_df, ["A"])
    norm = {pd.Timestamp(k).normalize(): v for k, v in exposure.items()}
    assert norm[dates[1].normalize()] == 1.0  # prior z = 0
    assert norm[dates[3].normalize()] == 0.5  # prior z = -1.8 -> derisk
    assert norm[dates[5].normalize()] == 0.0  # prior z = -3.0 -> exit


def test_regime_filter_skips_gracefully_without_connection():
    runner = _runner({"risk_overlay": {"regime_filter": {"enabled": True}}})
    runner.price_db_conn = None
    assert runner._regime_spread_zscore(runner.overlay["risk_overlay"]["regime_filter"]) is None


@pytest.mark.parametrize("tail_mode", ["nan_rows", "omitted_rows"])
def test_nere3572_c1_regime_spread_missing_tail_does_not_reuse_expired_trigger(tail_mode: str):
    """NERE-3572 C1 (H3/I1): Tail NaN or missing sessions do not carry over expired spread triggers."""
    from factor_synthesis.vectorbt_adapter.equity_runner.risk_overlay import (
        compute_exposure_by_date,
        parse_overlay_config,
    )
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    dates = pd.bdate_range("2024-01-01", periods=30)
    micro = np.r_[100.0 * np.cumprod(1.0 + np.array([0.001, -0.002, 0.003, -0.001] * 6)), 65.0, [np.nan] * 5]
    frame = pd.DataFrame(
        {
            "date": np.tile(dates, 2),
            "index_code": np.repeat(["A", "B"], 30),
            "close": np.r_[micro, np.full(30, 100.0)],
        }
    )
    if tail_mode == "omitted_rows":
        frame = frame.loc[frame["date"] < dates[25]].reset_index(drop=True)
    provider = SlotDataProvider(frequency="1d")
    risk = parse_overlay_config(
        {
            "risk_overlay": {
                "regime_filter": {
                    "enabled": True,
                    "spread_window_days": 2,
                    "zscore_window_days": 20,
                    "exit_z": -2.5,
                }
            }
        }
    )["risk_overlay"]
    z = provider._compute_spread_z(frame, "A", "B", risk["regime_filter"], ())
    assert z is not None
    if tail_mode == "nan_rows":
        assert z.index.equals(dates)
        assert z.iloc[-5:].isna().all()
    exposure = compute_exposure_by_date(
        pd.Series(0.0, index=dates),
        list(dates[-5:]),
        pd.DataFrame({"A": 1.0}, index=dates),
        ["A"],
        risk,
        regime_spread_fn=lambda _: z,
    )
    assert list(exposure.values()) == [0.0, 1.0, 1.0, 1.0, 1.0]

    # Cooldown still decays after a valid trigger while missing days add zero new votes.
    cg_risk = parse_overlay_config(
        {
            "risk_overlay": {
                "crisis_guard": {
                    "enabled": True,
                    "min_triggers": 1,
                    "hard_exit_triggers": 1,
                    "derisk_exposure": 0.3,
                    "cooldown_days": 2,
                    "signals": {
                        "limit_down": {"enabled": False},
                        "turnover_collapse": {"enabled": False},
                        "breadth": {"enabled": False},
                        "spread": {
                            "enabled": True,
                            "spread_window_days": 2,
                            "zscore_window_days": 20,
                            "z_threshold": -2.5,
                        },
                    },
                }
            }
        }
    )["risk_overlay"]
    cg_exp = compute_exposure_by_date(
        pd.Series(0.0, index=dates),
        list(dates[-5:]),
        pd.DataFrame({"A": 1.0}, index=dates),
        ["A"],
        cg_risk,
        regime_spread_fn=lambda _: z,
    )
    assert list(cg_exp.values()) == pytest.approx([0.0, 0.3, 0.3, 1.0, 1.0])


def test_nere3572_c2_spread_z_does_not_compress_window_across_nan_gap():
    """NERE-3572 C2 (H3/I4): Middle NaN gap is preserved and requires a full valid window to recover."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    dates = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(11)
    micro = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.01, len(dates)))
    bench = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.005, len(dates)))
    micro[26:29] = np.nan
    frame = pd.DataFrame(
        {
            "date": np.tile(dates, 2),
            "index_code": np.repeat(["M", "B"], len(dates)),
            "close": np.r_[micro, bench],
        }
    )
    rf = {"spread_window_days": 2, "zscore_window_days": 20}
    provider = SlotDataProvider(frequency="1d")
    z = provider._compute_spread_z(frame, "M", "B", rf, ("c2",))
    assert z is not None and z.index.equals(dates)
    assert np.isfinite(z.iloc[25])
    # Indices 26..30 have NaN spread; 31..49 have <20 valid points in their 20-day rolling window.
    assert z.iloc[26:50].isna().all()
    assert np.isfinite(z.iloc[50])

    # Post-gap recovery at index 50+ matches an isolated clean re-entry slice (I4).
    clean_frame = frame.loc[frame["date"] >= dates[29]].reset_index(drop=True)
    z_clean = SlotDataProvider(frequency="1d")._compute_spread_z(clean_frame, "M", "B", rf, ("c2_clean",))
    assert z_clean is not None
    pd.testing.assert_series_equal(
        z.iloc[50:], z_clean.loc[dates[50:]], rtol=1e-12, atol=1e-12, check_names=False
    )


def test_nere3572_c3_turnover_and_breadth_missing_sessions_vs_holidays():
    """NERE-3572 C3 (H3/I2): Genuine 0.0 turnover triggers; zero-denom/NaN/paused/no-bar do not; holidays bridge."""
    from types import SimpleNamespace
    from factor_synthesis.vectorbt_adapter.equity_runner.risk_overlay import (
        compute_exposure_by_date,
        crisis_guard_vote_series,
        parse_overlay_config,
    )
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from utils.trading_calendar import TradingCalendar

    # 14 trading sessions with a declared holiday on 2024-01-09 (between session 5 and session 6).
    all_bdays = pd.bdate_range("2024-01-01", periods=15)
    holiday = pd.Timestamp("2024-01-09")
    sessions = all_bdays[all_bdays != holiday]
    cal = TradingCalendar(sessions, sessions[0], sessions[-1], "SYNTHETIC_HOLIDAY_TEST")

    # Session 11 is completely omitted (whole-day no bar); session 9 is NaN money; session 10 is paused.
    present_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13]
    money_by_pos = {
        0: 100.0, 1: 100.0, 2: 100.0, 3: 5.0,
        4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0,
        9: np.nan, 10: 100.0, 12: 100.0, 13: 100.0,
    }
    bars = pd.DataFrame(
        {
            "session_id": [sessions[i].strftime("%Y-%m-%d") for i in present_idx],
            "timestamp_utc": [sessions[i].tz_localize("UTC") for i in present_idx],
            "instrument_id": ["A"] * len(present_idx),
            "close": [9.0 if i == 4 else np.nan for i in present_idx],
            "low_limit": [9.0] * len(present_idx),
            "money": [money_by_pos[i] for i in present_idx],
            "paused": [1 if i == 10 else 0 for i in present_idx],
        }
    )
    fake_slot = SimpleNamespace(
        calendar=cal,
        bar_feed=SimpleNamespace(read_execution_bars=lambda *a, **k: bars),
    )
    provider = SlotDataProvider(frequency="1d")
    provider._resolve_slot_and_conn = lambda *a, **k: (fake_slot, None, None)
    provider._window_utc_bounds = lambda *a, **k: (
        sessions[0].tz_localize("UTC"),
        sessions[-1].tz_localize("UTC"),
    )

    ratio = provider.pool_turnover_ratio(["A"], 1, 5, None, None)
    assert ratio is not None and ratio.index.equals(sessions)
    # Sessions 4..7 have real 0.0 turnover over positive long_ma -> ratio == 0.0.
    assert list(ratio.iloc[4:8]) == [0.0, 0.0, 0.0, 0.0]
    # Session 8 has long_ma == 0.0; session 9 NaN; session 10 paused; session 11 no-bar -> all NaN.
    assert ratio.iloc[8:12].isna().all()

    risk = parse_overlay_config(
        {
            "risk_overlay": {
                "crisis_guard": {
                    "enabled": True,
                    "min_triggers": 1,
                    "hard_exit_triggers": 1,
                    "cooldown_days": 0,
                    "signals": {
                        "limit_down": {"enabled": False},
                        "breadth": {"enabled": False},
                        "spread": {"enabled": False},
                        "turnover_collapse": {
                            "enabled": True,
                            "short_window": 1,
                            "long_window": 5,
                            "ratio_threshold": 0.6,
                        },
                    },
                }
            }
        }
    )["risk_overlay"]
    exposure = compute_exposure_by_date(
        pd.Series(0.0, index=sessions),
        list(sessions[5:13]),
        pd.DataFrame({"A": 1.0}, index=sessions),
        ["A"],
        risk,
        slot_provider=provider,
        market_cal=cal,
    )
    # Session 6 (first session after holiday 2024-01-09) legitimately consumes session 5's ratio=0.0 (I2).
    # Sessions 9, 10, 11, 12 follow NaN/paused/no-bar sessions -> 1.0 (no expired trigger carryover).
    assert list(exposure.values()) == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]

    # Whole-day no-bar gap in price_df does not carry over breadth_filter trigger across missing session.
    bf_risk = parse_overlay_config(
        {
            "risk_overlay": {
                "breadth_filter": {
                    "enabled": True,
                    "loss_threshold": -0.05,
                    "breadth_threshold": 0.5,
                    "derisk_exposure": 0.5,
                }
            }
        }
    )["risk_overlay"]
    prices_gap = pd.DataFrame({"A": [100.0, 90.0, 90.0]}, index=sessions[[0, 1, 3]])
    bf_exp = compute_exposure_by_date(
        pd.Series(0.0, index=sessions[:4]),
        list(sessions[2:4]),
        prices_gap,
        ["A"],
        bf_risk,
        market_cal=cal,
    )
    assert bf_exp == {sessions[2]: 0.5, sessions[3]: 1.0}

    # All four crisis_guard_vote_series channels preserve index and evaluate NaN rows to False.
    cg_all = parse_overlay_config(
        {
            "risk_overlay": {
                "crisis_guard": {
                    "enabled": True,
                    "signals": {
                        "limit_down": {"enabled": True, "fraction_threshold": 0.5},
                        "turnover_collapse": {
                            "enabled": True,
                            "short_window": 1,
                            "long_window": 5,
                            "ratio_threshold": 0.6,
                        },
                        "breadth": {"enabled": True, "loss_threshold": -0.05, "breadth_threshold": 0.5},
                        "spread": {"enabled": True, "z_threshold": -1.5},
                    },
                }
            }
        }
    )["risk_overlay"]["crisis_guard"]
    z_nan = pd.Series([np.nan, -2.0, np.nan], index=sessions[:3])
    votes = crisis_guard_vote_series(
        cg_all,
        ["A"],
        pd.DataFrame({"A": [100.0, np.nan, 100.0]}, index=sessions[:3]),
        slot_provider=provider,
        regime_spread_fn=lambda _: z_nan,
    )
    assert len(votes) == 4
    assert all(v.dtype == bool for v in votes)
    assert bool(votes[0].loc[sessions[4]]) is True and bool(votes[0].loc[sessions[5]]) is False
    assert bool(votes[1].loc[sessions[4]]) is True and bool(votes[1].loc[sessions[8]]) is False
    assert bool(votes[2].loc[sessions[1]]) is False
    assert bool(votes[3].loc[sessions[1]]) is True and bool(votes[3].loc[sessions[2]]) is False

    # Multi-stock UTC-indexed pool_turnover_ratio also preserves interior missing-bar sessions as NaN.
    bars_multi = pd.concat([bars, bars.assign(instrument_id="B")], ignore_index=True)
    provider_multi = SlotDataProvider(frequency="1d")
    provider_multi._resolve_slot_and_conn = lambda *a, **k: (
        SimpleNamespace(calendar=cal, bar_feed=SimpleNamespace(read_execution_bars=lambda *a, **k: bars_multi)),
        None,
        None,
    )
    provider_multi._window_utc_bounds = provider._window_utc_bounds
    ratio_multi = provider_multi.pool_turnover_ratio(["A", "B"], 1, 5, None, None)
    assert ratio_multi is not None and len(ratio_multi) == len(sessions)
    assert ratio_multi.iloc[8:12].isna().all()


@pytest.fixture(scope="module")
def _nere3572_c4_runner():
    """Module-scoped lightweight runner for NERE-3572 C4 drawdown target-weight checks."""
    from calendar_test_support import synthetic_calendar

    cal = synthetic_calendar("2024-01-01", "2024-01-31")
    runner = _runner(
        {
            "top_k": 1,
            "score_source": "input_factor",
            "cost_rate": 0.0,
            "init_cash": 100_000.0,
            "risk_overlay": {"drawdown_control": {"enabled": True}},
        }
    )
    runner._trading_calendar = lambda: cal
    try:
        yield runner
    finally:
        runner.close()


@pytest.mark.parametrize(
    ("day0_ret", "expected_exposures"),
    [
        (-0.25, [1.0, 0.0, 0.0]),
        (-0.15, [1.0, 0.5, 0.5]),
        (-0.05, [1.0, 1.0, 1.0]),
    ],
)
def test_nere3572_c4_drawdown_control_detects_day0_drop_and_preserves_i1_i6(
    _nere3572_c4_runner,
    day0_ret: float,
    expected_exposures: list[float],
):
    """NERE-3572 C4 (M3/I1/I6): Initial equity 1.0 peak catches day-0 loss causally and scales target weights."""
    from factor_synthesis.vectorbt_adapter.equity_runner.risk_overlay import (
        compute_exposure_by_date,
        parse_overlay_config,
    )

    dates = pd.bdate_range("2024-01-01", periods=3)
    returns = pd.Series([day0_ret, 0.0, 0.0], index=dates)
    risk = parse_overlay_config(
        {"risk_overlay": {"drawdown_control": {"enabled": True}}}
    )["risk_overlay"]
    price_df = pd.DataFrame({"A": 1.0}, index=dates)
    exposure = compute_exposure_by_date(returns, list(dates), price_df, ["A"], risk)
    assert list(exposure.values()) == pytest.approx(expected_exposures)

    # I1 prefix invariance: mutating future day-2 return never alters day-0 or day-1 exposure.
    mutated = returns.copy()
    mutated.iloc[2] = 0.80
    exp_mut = compute_exposure_by_date(mutated, list(dates), price_df, ["A"], risk)
    assert [exp_mut[dates[0]], exp_mut[dates[1]]] == pytest.approx(expected_exposures[:2])

    # I6 exposure landing: _compute_target_weights lands scaled exposure cleanly on rebalance bars.
    dates4 = pd.bdate_range("2024-01-01", periods=4)
    exp4 = {dates4[1]: expected_exposures[0], dates4[2]: expected_exposures[1], dates4[3]: expected_exposures[2]}
    factors = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0]}, index=dates4)
    prices = pd.DataFrame({"A": [100.0, 100.0, 100.0, 100.0]}, index=dates4)
    target_vals = _nere3572_c4_runner._compute_target_weights(
        factors, prices, {}, list(dates4[1:]), exposure_by_date=exp4
    )
    assert list(target_vals.loc[dates4[1:], "A"]) == pytest.approx(
        [100_000.0 * e for e in expected_exposures]
    )


@pytest.mark.parametrize(
    ("min_triggers", "hard_exit_triggers", "active_votes", "expected_exposures"),
    [
        # C5: hard_exit_triggers < min_triggers still triggers hard exit + cooldown decay
        (3, 2, 2, [1.0, 0.0, 0.3, 0.3, 1.0, 1.0]),
        (3, 2, 1, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        # C6: conventional min_triggers <= hard_exit_triggers unchanged
        (2, 3, 2, [1.0, 0.3, 0.3, 0.3, 1.0, 1.0]),
        (2, 3, 3, [1.0, 0.0, 0.3, 0.3, 1.0, 1.0]),
    ],
)
def test_nere3572_c5_c6_crisis_guard_hard_exit_priority_and_conventional(
    min_triggers: int,
    hard_exit_triggers: int,
    active_votes: int,
    expected_exposures: list[float],
):
    """NERE-3572 C5 & C6 (M4): Hard-exit threshold takes independent priority while keeping config compatibility."""
    from factor_synthesis.vectorbt_adapter.equity_runner.risk_overlay import (
        compute_exposure_by_date,
        parse_crisis_guard_config,
        parse_overlay_config,
    )

    cfg_in = {
        "enabled": True,
        "min_triggers": min_triggers,
        "hard_exit_triggers": hard_exit_triggers,
        "derisk_exposure": 0.3,
        "cooldown_days": 2,
    }
    parsed = parse_crisis_guard_config(cfg_in)
    assert parsed["min_triggers"] == min_triggers
    assert parsed["hard_exit_triggers"] == hard_exit_triggers

    dates = pd.bdate_range("2024-01-01", periods=6)
    risk = parse_overlay_config({"risk_overlay": {"crisis_guard": cfg_in}})["risk_overlay"]
    fire_once = pd.Series([True, False, False, False, False, False], index=dates)
    votes = [fire_once] * active_votes
    exposure = compute_exposure_by_date(
        pd.Series(0.0, index=dates),
        list(dates),
        pd.DataFrame({"A": 1.0}, index=dates),
        ["A"],
        risk,
        crisis_votes_fn=lambda *a, **k: votes,
    )
    assert list(exposure.values()) == pytest.approx(expected_exposures)


def test_nere3572_p0_1_intraday_crisis_vote_is_prior_session_and_prefix_invariant():
    """NERE-3572 R1 P0-1 (H3/I1/I2): Appending future intraday bars must not alter prior-session votes."""
    from types import SimpleNamespace
    from utils.session_calendar import SessionCalendar
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from factor_synthesis.vectorbt_adapter.equity_runner import risk_overlay as ro

    cal = SessionCalendar("XSHG", "2024-02-01", "2024-02-02")
    grid = cal.bar_grid("5m")
    times = pd.DatetimeIndex(grid.timestamp_utc)
    bars = grid[["session_id", "timestamp_utc"]].assign(
        instrument_id="A", close=9.0, low_limit=9.0
    )
    signals = {
        k: {"enabled": k == "limit_down"}
        for k in ("limit_down", "turnover_collapse", "breadth", "spread")
    }
    risk = ro.parse_overlay_config(
        {
            "risk_overlay": {
                "crisis_guard": {
                    "enabled": True,
                    "min_triggers": 1,
                    "hard_exit_triggers": 1,
                    "cooldown_days": 0,
                    "signals": signals,
                }
            }
        }
    )["risk_overlay"]
    prices = pd.DataFrame({"A": 10.0}, index=times)
    exposures = []
    for rows, px in [(bars.iloc[[0]], prices.iloc[:2]), (bars.iloc[[0, 2]], prices)]:
        feed = SimpleNamespace(read_execution_bars=lambda *a, **k: rows)
        slot = SimpleNamespace(calendar=cal, market_db_profile=None, bar_feed=feed)
        provider = SlotDataProvider(slot=slot, frequency="5m")
        exposures.append(
            ro.compute_exposure_by_date(
                pd.Series(0.0, index=px.index),
                [times[1]],
                px,
                ["A"],
                risk,
                slot_provider=provider,
            )
        )
    assert exposures[0] == exposures[1] == {times[1]: 1.0}


@pytest.mark.parametrize(
    ("overlay_cfg", "first_exposure"),
    [
        (
            {
                "breadth_filter": {
                    "enabled": True,
                    "loss_threshold": -0.05,
                    "breadth_threshold": 0.5,
                    "derisk_exposure": 0.5,
                }
            },
            0.5,
        ),
        (
            {
                "crisis_guard": {
                    "enabled": True,
                    "hard_exit_triggers": 1,
                    "cooldown_days": 0,
                    "signals": {
                        "limit_down": {"enabled": False},
                        "turnover_collapse": {"enabled": False},
                        "spread": {"enabled": False},
                        "breadth": {
                            "enabled": True,
                            "loss_threshold": -0.05,
                            "breadth_threshold": 0.5,
                        },
                    },
                }
            },
            0.0,
        ),
    ],
)
def test_nere3572_p1_1_breadth_reentry_does_not_count_return_across_missing_session(
    overlay_cfg: dict,
    first_exposure: float,
):
    """NERE-3572 R1 P1-1 (H3/I2/I4): Sparse missing sessions match explicit NaN rows for breadth returns."""
    from utils.trading_calendar import TradingCalendar
    from factor_synthesis.vectorbt_adapter.equity_runner import risk_overlay as ro

    days = pd.bdate_range("2024-02-01", periods=5)
    cal = TradingCalendar(days, days[0], days[-1], "synthetic")
    sparse = pd.DataFrame({"A": [100.0, 90.0, 75.0, 75.0]}, index=days[[0, 1, 3, 4]])
    risk = ro.parse_overlay_config({"risk_overlay": overlay_cfg})["risk_overlay"]
    expected = dict(zip(days[2:], [first_exposure, 1.0, 1.0]))
    for prices in (sparse, sparse.reindex(days)):
        result = ro.compute_exposure_by_date(
            pd.Series(0.0, index=days),
            list(days[2:]),
            prices,
            ["A"],
            risk,
            market_cal=cal,
        )
        assert result == expected


def test_nere3572_p1_2_turnover_preserves_rows_when_all_unpaused_money_is_missing():
    """NERE-3572 R1 P1-2 (H3/C3): Unpaused bars with all-NaN money keep aligned NaN ratio and False votes."""
    from types import SimpleNamespace
    from utils.session_calendar import SessionCalendar
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from factor_synthesis.vectorbt_adapter.equity_runner import risk_overlay as ro

    cal = SessionCalendar("XSHG", "2024-02-01", "2024-02-07")
    bars = cal.bar_grid("1d").assign(instrument_id="A", paused=0, money=np.nan)
    feed = SimpleNamespace(read_execution_bars=lambda *a, **k: bars)
    provider = SlotDataProvider(slot=SimpleNamespace(calendar=cal, bar_feed=feed))
    ratio = provider.pool_turnover_ratio(["A"], 1, 2, None, None)
    assert ratio is not None and ratio.index.equals(cal.sessions())
    assert ratio.isna().all()

    cg = ro.parse_overlay_config(
        {
            "risk_overlay": {
                "crisis_guard": {
                    "enabled": True,
                    "signals": {
                        "limit_down": {"enabled": False},
                        "breadth": {"enabled": False},
                        "spread": {"enabled": False},
                        "turnover_collapse": {
                            "enabled": True,
                            "short_window": 1,
                            "long_window": 2,
                            "ratio_threshold": 0.6,
                        },
                    },
                }
            }
        }
    )["risk_overlay"]["crisis_guard"]
    votes = ro.crisis_guard_vote_series(
        cg, ["A"], pd.DataFrame({"A": 10.0}, index=cal.sessions()), slot_provider=provider
    )
    assert len(votes) == 1 and votes[0].index.equals(cal.sessions()) and not bool(votes[0].any())


@pytest.mark.slow
def test_nere3572_p1_3_drawdown_overlay_exit_lands_in_fills_and_holdings():
    """NERE-3572 R1 P1-3 (M3/I6): Real two-pass backtest lands drawdown exit in fills, holdings, and cash."""
    from calendar_test_support import synthetic_calendar

    days = pd.bdate_range("2024-02-01", periods=5)
    prices = pd.DataFrame({"A": [100.0, 100.0, 75.0, 75.0, 75.0]}, index=days)
    scores = pd.DataFrame({"A": 1.0}, index=days)
    runner = _runner(
        {
            "top_k": 1,
            "score_source": "input_factor",
            "init_cash": 100_000.0,
            "cost_rate": 0.0,
            "enable_tday_filter": False,
            "portfolio_audit_enabled": False,
            "risk_overlay": {"drawdown_control": {"enabled": True}},
        }
    )
    runner._trading_calendar = lambda: synthetic_calendar("2024-02-01", "2024-02-29")
    try:
        result = runner.run_backtest(
            scores, prices, open_df=prices, rebalance_dates=list(days[1:])
        )
        assert "error" not in result, result
        pf = result["portfolio"]
        orders = pf.orders.records_readable
        signed = orders["Size"].where(orders["Side"].eq("Buy"), -orders["Size"])
        ledger = signed.groupby(orders["Timestamp"]).sum().reindex(days, fill_value=0).cumsum()
        np.testing.assert_allclose(list(runner._last_exposure_by_date.values()), [1.0, 1.0, 0.0, 0.0])
        np.testing.assert_allclose(pf.assets()["A"], [0.0, 1000.0, 1000.0, 0.0, 0.0])
        np.testing.assert_allclose(pf.assets()["A"], ledger)
        assert pf.cash().iloc[-1] == pytest.approx(75_000.0)
    finally:
        runner.close()


@pytest.mark.parametrize("case", ["codex_multiday_gap", "opus_cny_holiday_gap", "r1_p0_trailing_gap_i1_pit"])
def test_nere3582_b1_intraday_turnover_omitted_rows_match_nan(case: str):
    """NERE-3582 B1 (H3/I1/I2/I4): Intraday pool_turnover_ratio pads interior and session-tail missing bars identically to NaN."""
    from types import SimpleNamespace
    from utils.session_calendar import SessionCalendar
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from factor_synthesis.vectorbt_adapter.equity_runner import risk_overlay as ro

    signals = {k: {"enabled": False} for k in ("limit_down", "breadth", "spread")}
    signals["turnover_collapse"] = {"enabled": True, "short_window": 1, "long_window": 5}
    risk = ro.parse_overlay_config(
        {
            "risk_overlay": {
                "crisis_guard": {
                    "enabled": True,
                    "min_triggers": 1,
                    "hard_exit_triggers": 1,
                    "cooldown_days": 0,
                    "signals": signals,
                }
            }
        }
    )["risk_overlay"]

    if case == "r1_p0_trailing_gap_i1_pit":
        # Reviewer R1 P0 (I1/PIT): Trailing omitted bars in a completed session must match explicit NaN and future-appended bars.
        cal = SessionCalendar("XSHG", "2024-02-01", "2024-02-05")
        grid = cal.bar_grid("5m")
        bars = grid.assign(instrument_id="A", paused=0, close=10.0, money=100.0)
        bars.loc[4, "money"] = 1.0
        reb = pd.Timestamp(grid.loc[48, "timestamp_utc"])

        def _exposure(rows: pd.DataFrame, through: int) -> float:
            def _read(*args, start_utc, end_utc, **kwargs):
                return rows.loc[rows.timestamp_utc.between(start_utc, end_utc)]

            slot = SimpleNamespace(calendar=cal, bar_feed=SimpleNamespace(read_execution_bars=_read), market_db_profile=None)
            provider = SlotDataProvider(slot=slot, frequency="5m")
            idx = pd.DatetimeIndex(grid.loc[:through, "timestamp_utc"])
            return ro.compute_exposure_by_date(
                pd.Series(0.0, index=idx), [reb], pd.DataFrame({"A": 100.0}, index=idx), ["A"], risk, slot_provider=provider
            )[reb]

        explicit = bars.iloc[:48].copy()
        explicit.loc[5:, "money"] = np.nan
        assert _exposure(bars.iloc[:5], 48) == _exposure(explicit, 48) == _exposure(bars.iloc[[0, 1, 2, 3, 4, 96]], 96) == 1.0
        # Countercheck: a genuine closing-bar collapse on a complete session still triggers hard exit (0.0).
        closing_drop = bars.iloc[:48].copy()
        closing_drop.loc[4, "money"] = 100.0
        closing_drop.loc[47, "money"] = 1.0
        assert _exposure(closing_drop, 48) == 0.0
        return

    if case == "codex_multiday_gap":
        cal = SessionCalendar("XSHG", "2024-02-01", "2024-02-06")
        grid = cal.bar_grid("5m")
        bars = grid.assign(instrument_id="A", paused=0, close=10.0, money=100.0)
        bars.loc[bars.index[48:143], "money"] = np.nan
        bars.loc[bars.index[143], "money"] = 1.0
        reb = pd.DatetimeIndex(grid["timestamp_utc"])[-1]
    else:
        cal = SessionCalendar("XSHG", "2024-02-01", "2024-02-19")
        grid = cal.bar_grid("5m")
        first = grid.groupby("session_id", sort=True).head(1).iloc[:7]
        bars = first.iloc[:6].assign(
            instrument_id="A",
            paused=0,
            close=10.0,
            money=[100.0, 100.0, 100.0, 100.0, np.nan, 1.0],
        )
        reb = pd.Timestamp(first["timestamp_utc"].iloc[-1])

    prices = pd.DataFrame({"A": 100.0}, index=pd.DatetimeIndex(grid["timestamp_utc"]))
    omitted = bars.dropna(subset=["money"]).reset_index(drop=True)
    ratios = []
    exposures = []
    for rows in (omitted, bars):
        feed = SimpleNamespace(read_execution_bars=lambda *a, _r=rows, **k: _r)
        slot = SimpleNamespace(calendar=cal, bar_feed=feed, market_db_profile=None)
        provider = SlotDataProvider(slot=slot, frequency="5m")
        ratios.append(provider.pool_turnover_ratio(["A"], 1, 5, None, None))
        exposures.append(
            ro.compute_exposure_by_date(
                pd.Series(0.0, index=prices.index),
                [reb],
                prices,
                ["A"],
                risk,
                slot_provider=provider,
            )
        )

    assert ratios[0] is not None and ratios[1] is not None
    pd.testing.assert_series_equal(ratios[0], ratios[1], check_exact=False, rtol=1e-12, atol=1e-12)
    assert exposures[0] == exposures[1] == {reb: 1.0}


def test_nere3582_b1_intraday_turnover_holiday_continuity_zero_and_i1_prefix():
    """NERE-3582 B1 (H3/I1/I2/I4): Holidays stay unpadded, real 0.0 stays valid, and prefixes stay invariant."""
    from types import SimpleNamespace
    from utils.session_calendar import SessionCalendar
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

    # I2 holiday non-padding: 2024-02-09..2024-02-18 CNY holiday must not inject NaN bars between 02-08 and 02-19.
    cal = SessionCalendar("XSHG", "2024-02-08", "2024-02-19")
    grid = cal.bar_grid("5m")
    bars = grid.assign(instrument_id="A", paused=0, close=10.0, money=100.0)
    reopen_pos = int((bars["session_id"] == "2024-02-19").to_numpy().argmax())
    bars.loc[bars.index[reopen_pos], "money"] = 1.0
    reopen_ts = pd.Timestamp(bars.loc[bars.index[reopen_pos], "timestamp_utc"])

    def _ratio_for(rows: pd.DataFrame) -> pd.Series:
        feed = SimpleNamespace(read_execution_bars=lambda *a, **k: rows)
        slot = SimpleNamespace(calendar=cal, bar_feed=feed, market_db_profile=None)
        out = SlotDataProvider(slot=slot, frequency="5m").pool_turnover_ratio(["A"], 1, 5, None, None)
        assert out is not None
        return out

    ratio_full = _ratio_for(bars)
    expected_reopen = 1.0 / ((4.0 * 100.0 + 1.0) / 5.0)
    assert float(ratio_full.loc[reopen_ts]) == pytest.approx(expected_reopen, rel=1e-12)

    # Real 0.0 unpaused turnover remains finite 0.0, unlike omitted/missing bars which produce NaN.
    day0_bars = bars.iloc[:6].copy()
    day0_zero = day0_bars.copy()
    day0_zero.loc[day0_zero.index[4], "money"] = 0.0
    ratio_zero = _ratio_for(day0_zero)
    ts4 = pd.Timestamp(day0_zero.loc[day0_zero.index[4], "timestamp_utc"])
    assert float(ratio_zero.loc[ts4]) == pytest.approx(0.0, abs=1e-15)

    day0_missing = day0_bars.drop(index=day0_bars.index[4]).reset_index(drop=True)
    ratio_missing = _ratio_for(day0_missing)
    assert pd.isna(ratio_missing.loc[ts4])

    # I1 prefix invariance: truncating or mutating bars after T1 never changes ratio at t <= T1.
    t1_idx = reopen_pos
    t1_ts = reopen_ts
    ratio_trunc = _ratio_for(bars.iloc[: t1_idx + 1].copy())
    bars_mut = bars.copy()
    bars_mut.loc[bars_mut.index[t1_idx + 1 :], "money"] = 1e9
    ratio_mut = _ratio_for(bars_mut)
    pd.testing.assert_series_equal(ratio_full.loc[:t1_ts], ratio_trunc.loc[:t1_ts], check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_series_equal(ratio_full.loc[:t1_ts], ratio_mut.loc[:t1_ts], check_exact=False, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bad", ["Input_Factor", "unknown", "", None, 0])
def test_strict_score_source(bad):
    with pytest.raises(ValueError, match="score_source"):
        _runner({"score_source": bad})


@pytest.mark.parametrize("bad", ["Signal", "MVO", "unknown", "", None, False])
def test_strict_weighting_scheme(bad):
    with pytest.raises(ValueError, match="weighting.scheme"):
        _runner({"weighting": {"scheme": bad}})


@pytest.mark.parametrize("scheme,expected", [("signal", 2 / 3), ("raw_score", 0.8), ("equal", 0.5)])
def test_strict_weighting_preserves_valid_weights(scheme, expected):
    runner = _runner({"weighting": {"scheme": scheme}})
    try:
        scores = pd.Series({"A": 4., "B": 1.})
        weights = runner._compute_overlay_weights(["A", "B"], scores, pd.DataFrame(), "2026-01-05")
        assert weights == pytest.approx({"A": expected, "B": 1 - expected})
    finally:
        runner.close()
