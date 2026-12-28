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


@pytest.mark.parametrize("bad_cap", [0.0, -0.1, float("nan"), float("inf"), True])
@pytest.mark.parametrize("n_stocks", [1, 2])
def test_nere3546_ce2a_mvo_weights_rejects_invalid_max_weight(
    bad_cap: object, n_stocks: int
) -> None:
    """CE-2a: mvo_weights fails fast on invalid max_weight even when n < 2."""
    from factor_synthesis.vectorbt_adapter.equity_runner import mvo_weights

    stocks = [f"S{i}" for i in range(n_stocks)]
    price_df = _price_df([0.02] * n_stocks, n_days=60, seed=17)
    scores = pd.Series({s: float(i + 1) for i, s in enumerate(stocks)})
    cfg = _runner().overlay["weighting"]["mvo"]
    with pytest.raises(ValueError, match="max_weight"):
        mvo_weights(stocks, scores, price_df, price_df.index[-1], {}, cfg, max_weight=bad_cap)  # type: ignore[arg-type]


def test_nere3546_ce2b_mvo_infeasible_cap_returns_none_and_falls_back_with_cash(caplog) -> None:
    """CE-2b: n=2, max_weight=0.4 returns None from mvo_weights and leaves 20% cash via fallback."""
    runner = _runner(max_weight=0.4)
    price_df = _price_df([0.02, 0.02], n_days=80, seed=19)
    scores = pd.Series({"S0": 3.0, "S1": 1.0})

    with caplog.at_level("WARNING"):
        direct = runner._mvo_weights(["S0", "S1"], scores, price_df, price_df.index[-1], {})
    assert direct is None
    assert any("infeasible" in rec.message for rec in caplog.records)

    weights = runner._compute_overlay_weights(
        ["S0", "S1"], scores, price_df, price_df.index[-1], {}
    )
    assert runner._mvo_diagnostics[-1]["state"] == "fallback_signal"
    assert weights == pytest.approx({"S0": 0.4, "S1": 0.4}, abs=1e-12)
    assert sum(weights.values()) == pytest.approx(0.8, abs=1e-12)


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_nere3546_ce2c_mvo_clears_slsqp_dust_and_keeps_i7_scale_invariance(
    monkeypatch, scale_k: float
) -> None:
    """CE-2c & I7: mvo_weights zeros SLSQP dust (<1e-12), caps overshoot, and is scale-invariant."""
    from types import SimpleNamespace
    import scipy.optimize
    from factor_synthesis.vectorbt_adapter.equity_runner import apply_max_weight_cap, mvo_weights
    from factor_synthesis.vectorbt_adapter.slot_provider import apply_magnitude_caps

    price_df = _price_df([0.02, 0.02, 0.02], n_days=100, seed=23)
    scaled_df = price_df * scale_k
    stocks = ["S0", "S1", "S2"]
    scores = pd.Series({"S0": 100.0, "S1": 100.0, "S2": -1000.0})
    cfg = _runner({"risk_aversion": 0.5, "turnover_penalty": 0.0}).overlay["weighting"]["mvo"]

    w_base = mvo_weights(stocks, scores, price_df, price_df.index[-1], {}, cfg, max_weight=0.5)
    w_scaled = mvo_weights(stocks, scores, scaled_df, scaled_df.index[-1], {}, cfg, max_weight=0.5)
    assert w_base is not None and w_scaled is not None
    assert w_base["S2"] == 0.0
    assert w_scaled["S2"] == 0.0
    assert w_base == pytest.approx(w_scaled, abs=1e-12)
    assert all(v <= 0.5 + 1e-12 for v in w_base.values())
    assert apply_max_weight_cap(w_base, 0.5)["S2"] == 0.0
    assert apply_magnitude_caps(w_base, {s: 0.5 for s in stocks})["S2"] == 0.0

    # Deterministic SLSQP dust + post-normalization cap overshoot path
    monkeypatch.setattr(
        scipy.optimize,
        "minimize",
        lambda *a, **k: SimpleNamespace(
            success=True,
            x=np.array([0.5, 0.5 - 5e-11, 5e-13], dtype=float),
            message="ok",
        ),
    )
    w_dust = mvo_weights(stocks, scores, price_df, price_df.index[-1], {}, cfg, max_weight=0.5)
    assert w_dust is not None
    assert w_dust["S2"] == 0.0
    assert w_dust["S0"] <= 0.5 + 1e-12 and w_dust["S1"] <= 0.5 + 1e-12
    assert apply_max_weight_cap(w_dust, 0.5)["S2"] == 0.0


def test_nere3546_ce3c_shrunk_covariance_rejects_suspended_ffill_and_nonpositive() -> None:
    """CE-3c (I1): shrunk_covariance never fabricates 0.0 or cross-gap returns on NaN/<=0 prices."""
    dates = pd.bdate_range("2024-01-02", periods=30)
    # Alternating NaNs/<=0 mean zero valid adjacent positive price pairs -> must return None
    raw = [100.0, np.nan, np.nan, 80.0, 0.0, -10.0] * 5
    price_df = pd.DataFrame({"S0": raw, "S1": raw}, index=dates)
    cfg = _runner({"cov_lookback_days": 25, "cov_min_obs": 10}).overlay["weighting"]["mvo"]
    assert _runner()._shrunk_covariance(["S0", "S1"], price_df, dates[-1], cfg) is None
