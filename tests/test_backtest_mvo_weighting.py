"""Tests for the MVO weighting scheme in the overlay path."""

from __future__ import annotations

import importlib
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


def _runner(mvo_extra=None, max_weight=None):
    mvo = {"risk_aversion": 8.0, "turnover_penalty": 0.0, "cov_lookback_days": 120,
           "cov_min_obs": 40, "style_dev_limit": None, "industry_dev_limit": None}
    mvo.update(mvo_extra or {})
    weighting = {"scheme": "mvo", "mvo": mvo}
    if max_weight is not None:
        weighting["max_weight"] = max_weight
    return VectorBTBacktestRunner(
        {"top_k_strategy": {"top_pct": 0.05, "holding_period": 1, "weighting": weighting}}
    )


def _price_df(vols, n_days=200, seed=3):
    """Wide close-price frame with per-stock daily vol given by ``vols``."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    data = {}
    for i, vol in enumerate(vols):
        rets = rng.normal(0.0003, vol, n_days)
        data[f"S{i}"] = 10.0 * np.cumprod(1 + rets)
    return pd.DataFrame(data, index=dates)


def test_mvo_config_defaults_parsed():
    runner = _runner()
    cfg = runner.overlay["weighting"]["mvo"]
    assert cfg["risk_aversion"] == 8.0
    assert cfg["cov_lookback_days"] == 120
    assert cfg["style_dev_limit"] is None
    assert runner.overlay_active is True  # scheme mvo activates the overlay


def test_shrunk_covariance_shape_and_psd():
    runner = _runner()
    price_df = _price_df([0.01, 0.02, 0.03])
    sigma = runner._shrunk_covariance(
        ["S0", "S1", "S2"], price_df, price_df.index[-1], runner.overlay["weighting"]["mvo"]
    )
    assert sigma is not None and sigma.shape == (3, 3)
    eigvals = np.linalg.eigvalsh(sigma)
    assert eigvals.min() > 0  # PSD after shrinkage
    # annualized daily vol of ~2% -> variance order of magnitude check
    assert 0.001 < sigma[0, 0] < 1.0


def test_shrunk_covariance_requires_min_obs():
    runner = _runner()
    price_df = _price_df([0.01, 0.02], n_days=20)  # < cov_min_obs=40
    sigma = runner._shrunk_covariance(
        ["S0", "S1"], price_df, price_df.index[-1], runner.overlay["weighting"]["mvo"]
    )
    assert sigma is None


def test_mvo_prefers_high_alpha_and_respects_bounds():
    runner = _runner(max_weight=0.6)
    price_df = _price_df([0.02, 0.02, 0.02])
    scores = pd.Series({"S0": 3.0, "S1": 2.0, "S2": 1.0})
    weights = runner._mvo_weights(["S0", "S1", "S2"], scores, price_df, price_df.index[-1], {})
    assert weights is not None
    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert weights["S0"] >= weights["S1"] >= weights["S2"]
    assert all(w <= 0.6 + 1e-9 for w in weights.values())
    assert all(w >= -1e-12 for w in weights.values())


def test_mvo_risk_aversion_penalizes_volatile_name():
    runner = _runner({"risk_aversion": 50.0})
    # equal alpha, S1 has 5x the vol of S0/S2 -> should get the least weight
    price_df = _price_df([0.01, 0.05, 0.01])
    scores = pd.Series({"S0": 1.0, "S1": 1.0, "S2": 1.0})
    weights = runner._mvo_weights(["S0", "S1", "S2"], scores, price_df, price_df.index[-1], {})
    assert weights is not None
    assert weights["S1"] < weights["S0"]
    assert weights["S1"] < weights["S2"]


def test_mvo_turnover_penalty_anchors_to_previous_weights():
    price_df = _price_df([0.02, 0.02, 0.02])
    scores = pd.Series({"S0": 3.0, "S1": 2.0, "S2": 1.0})
    prev = {"S0": 0.2, "S1": 0.3, "S2": 0.5}
    free = _runner({"turnover_penalty": 0.0})._mvo_weights(
        ["S0", "S1", "S2"], scores, price_df, price_df.index[-1], prev
    )
    sticky = _runner({"turnover_penalty": 50.0})._mvo_weights(
        ["S0", "S1", "S2"], scores, price_df, price_df.index[-1], prev
    )
    assert free is not None and sticky is not None
    turnover_free = sum(abs(free[s] - prev[s]) for s in prev)
    turnover_sticky = sum(abs(sticky[s] - prev[s]) for s in prev)
    assert turnover_sticky < turnover_free
    assert abs(sticky["S2"] - 0.5) < 0.05  # heavy penalty pins weights near prev


def test_mvo_falls_back_to_signal_weights_on_short_history():
    runner = _runner()
    price_df = _price_df([0.02, 0.02], n_days=10)  # too short for covariance
    scores = pd.Series({"S0": 2.0, "S1": 1.0})
    weights = runner._compute_overlay_weights(
        ["S0", "S1"], scores, price_df, price_df.index[-1], {}
    )
    # signal fallback: rank weights 2:1 normalized
    assert abs(weights["S0"] - 2.0 / 3.0) < 1e-9
    assert abs(weights["S1"] - 1.0 / 3.0) < 1e-9


def test_mvo_style_constraint_limits_exposure_drift():
    price_df = _price_df([0.02, 0.02, 0.02, 0.02])
    stocks = ["S0", "S1", "S2", "S3"]
    # One style factor: S0 has an extreme exposure; unconstrained MVO would
    # overweight S0 (highest alpha).
    style = pd.DataFrame(
        {"stock_code": stocks, "date": ["2023-06-01"] * 4, "size": [3.0, 0.0, 0.0, 0.0]}
    )
    scores = pd.Series({"S0": 4.0, "S1": 1.0, "S2": 1.0, "S3": 1.0})

    unconstrained = _runner({"style_dev_limit": None})
    constrained = _runner({"style_dev_limit": 0.15})
    conn = duckdb.connect(":memory:")
    try:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2023-01-01", "2023-12-31")
        conn.register("_style_frame", style)
        conn.execute(
            "CREATE TABLE style_factor_exposure AS "
            "SELECT stock_code, CAST(date AS DATE) AS date, size FROM _style_frame"
        )
        conn.unregister("_style_frame")
        constrained.price_db_conn = conn

        w_free = unconstrained._mvo_weights(stocks, scores, price_df, price_df.index[-1], {})
        w_band = constrained._mvo_weights(stocks, scores, price_df, price_df.index[-1], {})
    finally:
        conn.close()
    assert w_free is not None and w_band is not None

    exposure = lambda w: sum(w[s] * x for s, x in zip(stocks, [3.0, 0.0, 0.0, 0.0]))
    eq_exposure = 3.0 / 4.0
    assert exposure(w_free) - eq_exposure > 0.15  # would drift without the band
    assert abs(exposure(w_band) - eq_exposure) <= 0.15 + 1e-6


def test_mvo_industry_constraint_limits_sector_drift():
    price_df = _price_df([0.02, 0.02, 0.02, 0.02], n_days=205)
    stocks = ["S0", "S1", "S2", "S3"]
    scores = pd.Series({"S0": 4.0, "S1": 3.5, "S2": 1.0, "S3": 1.0})
    rows = [("S0", "801010"), ("S1", "801010"), ("S2", "801080"), ("S3", "801080")]

    runner = _runner({"industry_dev_limit": 0.1, "style_dev_limit": None})
    conn = duckdb.connect(":memory:")
    try:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2023-01-01", "2023-12-31")
        conn.execute(
            "CREATE TABLE industry_membership (stock_code VARCHAR, date DATE, sw_l1_code VARCHAR)"
        )
        conn.executemany(
            "INSERT INTO industry_membership VALUES (?, DATE '2023-06-01', ?)",
            rows,
        )
        runner.price_db_conn = conn
        weights = runner._mvo_weights(stocks, scores, price_df, price_df.index[-1], {})
    finally:
        conn.close()
    assert weights is not None
    sector_801010 = weights["S0"] + weights["S1"]
    assert sector_801010 <= 0.5 + 0.1 + 1e-6  # equal-weight share 0.5 + band 0.1


@pytest.mark.parametrize(
    "case_id,expect_valid",
    [
        ("utc_match", True), ("shanghai_to_utc", True), ("ny_to_utc", True),
        ("utc_idx_naive_cutoff", False), ("naive_idx_utc_cutoff", False),
        ("invalid_cutoff_str", False), ("none_cutoff", False), ("nat_cutoff", False),
        ("non_monotonic_index", False), ("short_pre_cutoff_abundant_future", False),
    ],
)
def test_p2_09_causal_slicing_timezone_fail_closed_and_prefix_invariance(
    case_id: str, expect_valid: bool
) -> None:
    """P2-09 (I1): Causal slicing aligns valid timezones, fails closed on mismatch/invalid, and never leaks future."""
    base = _price_df([0.015, 0.030], n_days=100, seed=11)
    cutoff_pos = 1 if case_id == "short_pre_cutoff_abundant_future" else 59
    naive_dates = base.index
    naive_cutoff = naive_dates[cutoff_pos]

    if case_id == "utc_match":
        idx, as_of = naive_dates.tz_localize("UTC"), pd.Timestamp(naive_cutoff).tz_localize("UTC")
    elif case_id == "shanghai_to_utc":
        idx = (naive_dates + pd.Timedelta(hours=15)).tz_localize("Asia/Shanghai")
        as_of = pd.Timestamp(idx[cutoff_pos]).tz_convert("UTC")
    elif case_id == "ny_to_utc":
        idx = (naive_dates + pd.Timedelta(hours=16)).tz_localize("America/New_York")
        as_of = pd.Timestamp(idx[cutoff_pos]).tz_convert("UTC")
    elif case_id == "utc_idx_naive_cutoff":
        idx, as_of = naive_dates.tz_localize("UTC"), pd.Timestamp(naive_cutoff)
    elif case_id == "naive_idx_utc_cutoff":
        idx, as_of = naive_dates, pd.Timestamp(naive_cutoff).tz_localize("UTC")
    elif case_id == "non_monotonic_index":
        perm = list(range(len(naive_dates)))
        perm[10], perm[11] = perm[11], perm[10]
        idx, as_of = naive_dates[perm], pd.Timestamp(naive_cutoff)
    else:
        idx = naive_dates
        as_of = {"invalid_cutoff_str": "not-a-date", "none_cutoff": None, "nat_cutoff": pd.NaT}.get(case_id, pd.Timestamp(naive_cutoff))

    full_df = pd.DataFrame(base.to_numpy(copy=True), index=idx, columns=base.columns)
    tampered_df = full_df.copy()
    tampered_df.iloc[cutoff_pos + 1 :, 0] = 1e6
    tampered_df.iloc[cutoff_pos + 1 :, 1] = 0.001
    tampered_df.iloc[cutoff_pos + 2, :] = np.nan

    mvo_runner = _runner({"cov_lookback_days": 50, "cov_min_obs": 40})
    vol_runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 2, "weighting": {"scheme": "inverse_vol", "vol_lookback_days": 50}}})
    cfg, stocks, scores = mvo_runner.overlay["weighting"]["mvo"], ["S0", "S1"], pd.Series({"S0": 2.0, "S1": 1.0})

    sigma_full = mvo_runner._shrunk_covariance(stocks, full_df, as_of, cfg)
    sigma_tamp = mvo_runner._shrunk_covariance(stocks, tampered_df, as_of, cfg)
    vols_full = vol_runner._trailing_volatility(stocks, full_df, as_of)
    vols_tamp = vol_runner._trailing_volatility(stocks, tampered_df, as_of)

    if expect_valid:
        trunc_df = full_df.iloc[: cutoff_pos + 1]
        sigma_trunc = mvo_runner._shrunk_covariance(stocks, trunc_df, as_of, cfg)
        vols_trunc = vol_runner._trailing_volatility(stocks, trunc_df, as_of)
        assert sigma_full is not None and sigma_tamp is not None and sigma_trunc is not None
        np.testing.assert_allclose(sigma_full, sigma_trunc, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sigma_full, sigma_tamp, rtol=1e-12, atol=1e-12)
        rets_df = full_df.pct_change()
        np.testing.assert_allclose(mvo_runner._shrunk_covariance(stocks, full_df, as_of, cfg, returns_df=rets_df), sigma_full, rtol=1e-12, atol=1e-12)
        vols_rets = vol_runner._trailing_volatility(stocks, full_df, as_of, returns_df=rets_df)
        for s in stocks:
            assert vols_full[s] == pytest.approx(vols_trunc[s], rel=1e-12, abs=1e-12)
            assert vols_full[s] == pytest.approx(vols_tamp[s], rel=1e-12, abs=1e-12)
            assert vols_rets[s] == pytest.approx(vols_full[s], rel=1e-12, abs=1e-12)
    else:
        assert sigma_full is None and sigma_tamp is None
        assert vols_full == {"S0": None, "S1": None} and vols_tamp == {"S0": None, "S1": None}
        assert mvo_runner._compute_overlay_weights(stocks, scores, tampered_df, as_of, {}) == {"S0": pytest.approx(2.0 / 3.0), "S1": pytest.approx(1.0 / 3.0)}
        assert vol_runner._compute_overlay_weights(stocks, scores, tampered_df, as_of, {}) == {"S0": pytest.approx(0.5), "S1": pytest.approx(0.5)}
