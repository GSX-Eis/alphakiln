"""Unit, differential-oracle, invariant, and integration tests for spanning regression."""

from __future__ import annotations

import json
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from backtest_and_analysis.evaluation import SpanningRegressionResult, evaluate_spanning_regression
from backtest_and_analysis.evaluation.cross_section import evaluate_cross_section
from backtest_and_analysis.evaluation.panel import EvaluationPanel

TOL = 1e-12


def _ar1_errors(rng: np.random.Generator, n: int, rho: float, scale: float = 0.01) -> np.ndarray:
    eps = rng.normal(0.0, scale, size=n)
    out = np.empty(n, dtype=np.float64)
    prev = 0.0
    for idx in range(n):
        prev = rho * prev + eps[idx]
        out[idx] = prev
    return out


def _assert_all_stats_nan(result: SpanningRegressionResult) -> None:
    scalar_fields = (
        result.alpha,
        result.annualized_alpha,
        result.alpha_se,
        result.alpha_t_stat,
        result.alpha_p_value,
        result.alpha_ci_lower,
        result.alpha_ci_upper,
        result.r_squared,
        result.adj_r_squared,
        result.residual_std,
        result.appraisal_ratio,
        result.annualized_appraisal_ratio,
        result.target_sharpe,
        result.benchmark_sharpe,
    )
    assert all(np.isnan(val) for val in scalar_fields)
    for mapping in (result.betas, result.beta_se, result.beta_t_stats, result.beta_p_values):
        assert mapping
        assert all(np.isnan(val) for val in mapping.values())


def _assert_results_identical(left: SpanningRegressionResult, right: SpanningRegressionResult) -> None:
    d_left = left.to_dict()
    d_right = right.to_dict()
    assert d_left.keys() == d_right.keys()
    for key in d_left:
        v_left, v_right = d_left[key], d_right[key]
        if isinstance(v_left, dict):
            assert v_left.keys() == v_right.keys()
            for sub_key in v_left:
                if math.isnan(v_left[sub_key]):
                    assert math.isnan(v_right[sub_key])
                else:
                    assert v_left[sub_key] == v_right[sub_key]
        elif isinstance(v_left, float) and math.isnan(v_left):
            assert isinstance(v_right, float) and math.isnan(v_right)
        else:
            assert v_left == v_right


@pytest.mark.parametrize("hac_lag", [0, 1, 5])
def test_ce1_single_benchmark_statsmodels_parity(hac_lag: int) -> None:
    rng = np.random.default_rng(101)
    n = 120
    dates = pd.bdate_range("2023-01-02", periods=n)
    bench = pd.Series(rng.normal(0.0005, 0.015, n), index=dates, name="MKT_RF")
    target = pd.Series(0.0006 + 0.85 * bench.to_numpy() + _ar1_errors(rng, n, rho=0.6), index=dates)

    res = evaluate_spanning_regression(target, bench, hac_lag=hac_lag, alpha=0.05, annualization=252.0)

    exog = sm.add_constant(bench.to_numpy(), has_constant="add")
    fit = sm.OLS(target.to_numpy(), exog).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lag, "use_correction": False}, use_t=True,
    )
    ci = fit.conf_int(alpha=0.05)

    assert res.reason is None
    assert res.calibration_status == "uncalibrated"
    assert res.bandwidth_method == "fixed"
    assert res.hac_lag == hac_lag
    assert res.n_total == n and res.n_valid == n and res.n_dropped == 0
    assert res.alpha == pytest.approx(fit.params[0], abs=TOL, rel=0)
    assert res.annualized_alpha == pytest.approx(res.alpha * 252.0, abs=TOL, rel=0)
    assert res.alpha_se == pytest.approx(fit.bse[0], abs=TOL, rel=0)
    assert res.alpha_t_stat == pytest.approx(fit.tvalues[0], abs=TOL, rel=0)
    assert res.alpha_p_value == pytest.approx(fit.pvalues[0], abs=TOL, rel=0)
    assert res.alpha_ci_lower == pytest.approx(ci[0, 0], abs=TOL, rel=0)
    assert res.alpha_ci_upper == pytest.approx(ci[0, 1], abs=TOL, rel=0)
    assert res.betas["MKT_RF"] == pytest.approx(fit.params[1], abs=TOL, rel=0)
    assert res.beta_se["MKT_RF"] == pytest.approx(fit.bse[1], abs=TOL, rel=0)
    assert res.beta_t_stats["MKT_RF"] == pytest.approx(fit.tvalues[1], abs=TOL, rel=0)
    assert res.beta_p_values["MKT_RF"] == pytest.approx(fit.pvalues[1], abs=TOL, rel=0)
    assert res.r_squared == pytest.approx(fit.rsquared, abs=TOL, rel=0)
    assert res.adj_r_squared == pytest.approx(fit.rsquared_adj, abs=TOL, rel=0)
    assert res.annualized_appraisal_ratio == pytest.approx(res.appraisal_ratio * math.sqrt(252.0), abs=TOL, rel=0)
    assert np.isfinite(res.target_sharpe) and np.isfinite(res.benchmark_sharpe)

    payload = res.to_dict()
    assert type(payload["alpha"]) is float
    assert type(payload["hac_lag"]) is int
    json.dumps(payload, allow_nan=True)


def test_ce2_multi_benchmark_alignment_and_statsmodels_parity() -> None:
    rng = np.random.default_rng(202)
    full_dates = pd.bdate_range("2023-01-02", periods=90)
    target_dates = full_dates[:-4]
    bench_dates = full_dates[3:]

    bench_full = pd.DataFrame(
        rng.normal(0.0002, 0.012, (len(full_dates), 3)),
        index=full_dates,
        columns=["MKT", "SMB", "HML"],
    )
    target_vals = (
        0.0004
        + bench_full.to_numpy() @ np.array([0.9, 0.3, -0.25])
        + _ar1_errors(rng, len(full_dates), rho=0.4)
    )
    target = pd.Series(target_vals[: len(target_dates)], index=target_dates, name="strategy")
    bench = bench_full.iloc[3:].copy()

    # Inject NaN and +/-inf at distinct aligned slots.
    target.iloc[5] = np.nan
    target.iloc[12] = np.inf
    bench.iloc[20, 1] = np.nan
    bench.iloc[35, 2] = -np.inf

    res = evaluate_spanning_regression(target, bench, hac_lag=2)

    common = target.index.intersection(bench.index)
    aligned = pd.concat([target.loc[common].rename("y"), bench.loc[common]], axis=1)
    finite_rows = np.isfinite(aligned.to_numpy()).all(axis=1)
    clean = aligned.iloc[finite_rows]

    exog = sm.add_constant(clean[["MKT", "SMB", "HML"]].to_numpy(), has_constant="add")
    fit = sm.OLS(clean["y"].to_numpy(), exog).fit(
        cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": False}, use_t=True,
    )

    assert res.reason is None
    assert res.calibration_status == "uncalibrated"
    assert res.n_total == len(common)
    assert res.n_valid == len(clean)
    assert res.n_dropped == len(common) - len(clean) == 4
    assert np.isnan(res.benchmark_sharpe)
    assert np.isnan(res.annualized_alpha) and np.isnan(res.annualized_appraisal_ratio)
    assert res.alpha == pytest.approx(fit.params[0], abs=TOL, rel=0)
    assert res.alpha_se == pytest.approx(fit.bse[0], abs=TOL, rel=0)
    assert res.alpha_t_stat == pytest.approx(fit.tvalues[0], abs=TOL, rel=0)
    assert res.alpha_p_value == pytest.approx(fit.pvalues[0], abs=TOL, rel=0)
    for idx, col in enumerate(("MKT", "SMB", "HML"), start=1):
        assert res.betas[col] == pytest.approx(fit.params[idx], abs=TOL, rel=0)
        assert res.beta_se[col] == pytest.approx(fit.bse[idx], abs=TOL, rel=0)
        assert res.beta_t_stats[col] == pytest.approx(fit.tvalues[idx], abs=TOL, rel=0)
        assert res.beta_p_values[col] == pytest.approx(fit.pvalues[idx], abs=TOL, rel=0)
    assert res.r_squared == pytest.approx(fit.rsquared, abs=TOL, rel=0)
    assert res.adj_r_squared == pytest.approx(fit.rsquared_adj, abs=TOL, rel=0)


def test_ce3_auto_nw94_bandwidth_responds_to_autocorrelation() -> None:
    rng = np.random.default_rng(303)
    n = 250
    bench = rng.normal(0.0, 0.015, n)
    y_wn = 0.0003 + 0.7 * bench + rng.normal(0.0, 0.01, n)
    y_ar = 0.0003 + 0.7 * bench + _ar1_errors(rng, n, rho=0.85, scale=0.01)

    res_wn = evaluate_spanning_regression(y_wn, bench, hac_lag="auto")
    res_ar = evaluate_spanning_regression(y_ar, bench, hac_lag="auto")

    for res in (res_wn, res_ar):
        assert res.reason is None
        assert res.calibration_status == "uncalibrated"
        assert res.bandwidth_method == "nw94"
        assert 0 <= res.hac_lag < res.n_valid
        assert np.isfinite(res.alpha_se) and np.isfinite(res.alpha_t_stat) and np.isfinite(res.alpha_p_value)
    assert res_ar.hac_lag > res_wn.hac_lag


def _boundary_cases() -> list[tuple[str, Any, Any, int | str, str]]:
    rng = np.random.default_rng(404)
    dates = pd.bdate_range("2024-01-02", periods=30)
    x = rng.normal(0.0, 0.02, 30)
    y = 0.001 + 0.5 * x + rng.normal(0.0, 0.005, 30)
    const = np.full(30, 0.002)

    return [
        ("ce4_constant_series", y, const, 1, "collinear_or_constant_benchmark"),
        (
            "ce4_collinear_df",
            pd.Series(y, index=dates),
            pd.DataFrame({"b1": x, "b2": 2.0 * x + 0.01}, index=dates),
            1,
            "collinear_or_constant_benchmark",
        ),
        ("ce5_insufficient_sample", y[:3], np.column_stack([x[:3], x[:3] ** 2]), 0, "insufficient_sample"),
        (
            "ce5_empty_intersection",
            pd.Series(y[:5], index=dates[:5]),
            pd.Series(x[:5], index=dates[10:15]),
            0,
            "insufficient_sample",
        ),
        ("ce5_lag_ge_n_valid", y[:10], x[:10], 10, "insufficient_hac_lag_sample"),
        (
            "ce6_non_monotonic_index",
            pd.Series(y[:10], index=dates[:10][::-1]),
            pd.Series(x[:10], index=dates[:10][::-1]),
            1,
            "non_monotonic_index",
        ),
        (
            "ce6_duplicate_index",
            pd.Series(y[:10], index=dates[:10]),
            pd.Series(x[:10], index=dates[:10].where(np.arange(10) != 5, dates[4])),
            1,
            "non_monotonic_index",
        ),
        ("ce7_zero_residual_linear_fit", 0.002 + 0.8 * x, x, 1, "degenerate_hac_variance"),
        ("ce7_constant_target", const, x, 1, "constant_target"),
    ]


@pytest.mark.parametrize(
    ("case_id", "target", "benchmark", "hac_lag", "expected_reason"),
    _boundary_cases(),
    ids=lambda val: val if isinstance(val, str) and val.startswith("ce") else None,
)
def test_ce4_to_ce7_fail_closed_boundaries(
    case_id: str,
    target: Any,
    benchmark: Any,
    hac_lag: int | str,
    expected_reason: str,
) -> None:
    res = evaluate_spanning_regression(target, benchmark, hac_lag=hac_lag)
    assert res.reason == expected_reason, case_id
    assert res.calibration_status == "uncalibrated"
    _assert_all_stats_nan(res)


@pytest.mark.parametrize("hac_lag", [2, "auto"])
def test_ce8_prefix_invariance_i1(hac_lag: int | str) -> None:
    rng = np.random.default_rng(505)
    dates = pd.bdate_range("2024-01-02", periods=36)
    bench = pd.DataFrame(rng.normal(0.0, 0.015, (36, 2)), index=dates, columns=["b1", "b2"])
    target = pd.Series(0.0005 + bench["b1"] * 0.6 - bench["b2"] * 0.2 + _ar1_errors(rng, 36, 0.5), index=dates)
    target.iloc[4] = np.nan

    cutoff = dates[23]
    res_truncated = evaluate_spanning_regression(target.loc[:cutoff], bench.loc[:cutoff], hac_lag=hac_lag)

    target_future_corrupted = target.copy()
    bench_future_corrupted = bench.copy()
    target_future_corrupted.iloc[24:] = [1e6 if idx % 2 == 0 else np.nan for idx in range(12)]
    bench_future_corrupted.iloc[24:, :] = -1e6

    res_sliced = evaluate_spanning_regression(
        target_future_corrupted.loc[:cutoff],
        bench_future_corrupted.loc[:cutoff],
        hac_lag=hac_lag,
    )
    _assert_results_identical(res_truncated, res_sliced)


@pytest.mark.parametrize("scale", [1e-300, 1e-150, 1e-4, 3.7, 100.0, 1e150])
@pytest.mark.parametrize("hac_lag", [3, "auto"])
def test_scale_sanity_invariance(scale: float, hac_lag: int | str) -> None:
    rng = np.random.default_rng(606)
    b = rng.normal(0.0003, 0.015, (80, 2))
    y = 0.0004 + 0.7 * b[:, 0] - 0.3 * b[:, 1] + _ar1_errors(rng, 80, rho=0.5)

    base = evaluate_spanning_regression(y, b, hac_lag=hac_lag, annualization=252.0)
    scaled = evaluate_spanning_regression(y * scale, b * scale, hac_lag=hac_lag, annualization=252.0)

    assert base.reason is None and scaled.reason is None
    assert scaled.hac_lag == base.hac_lag
    assert scaled.alpha == pytest.approx(base.alpha * scale, rel=1e-12, abs=0)
    assert scaled.annualized_alpha == pytest.approx(base.annualized_alpha * scale, rel=1e-12, abs=0)
    assert scaled.alpha_se == pytest.approx(base.alpha_se * scale, rel=1e-12, abs=0)
    assert scaled.alpha_ci_lower == pytest.approx(base.alpha_ci_lower * scale, rel=1e-12, abs=0)
    assert scaled.alpha_ci_upper == pytest.approx(base.alpha_ci_upper * scale, rel=1e-12, abs=0)
    assert scaled.residual_std == pytest.approx(base.residual_std * scale, rel=1e-12, abs=0)
    assert scaled.alpha / scaled.alpha_se == pytest.approx(scaled.alpha_t_stat, rel=1e-12, abs=0)
    for key in base.betas:
        assert scaled.betas[key] == pytest.approx(base.betas[key], rel=1e-12, abs=1e-12)
        assert scaled.beta_se[key] == pytest.approx(base.beta_se[key], rel=1e-12, abs=1e-12)
        assert scaled.beta_t_stats[key] == pytest.approx(base.beta_t_stats[key], rel=1e-12, abs=1e-12)
        assert scaled.beta_p_values[key] == pytest.approx(base.beta_p_values[key], rel=1e-12, abs=1e-12)
        assert scaled.betas[key] / scaled.beta_se[key] == pytest.approx(scaled.beta_t_stats[key], rel=1e-12, abs=1e-12)
    for attr in ("alpha_t_stat", "alpha_p_value", "r_squared", "adj_r_squared", "appraisal_ratio", "target_sharpe"):
        assert getattr(scaled, attr) == pytest.approx(getattr(base, attr), rel=1e-12, abs=1e-12)


def test_ce9_cross_section_spread_end_to_end() -> None:
    rng = np.random.default_rng(707)
    dates = pd.bdate_range("2024-01-02", periods=40)
    assets = [f"A{i}" for i in range(6)]
    index = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
    factor = rng.normal(0.0, 1.0, len(index))
    mkt = rng.normal(0.0005, 0.01, len(dates))
    returns = np.repeat(mkt, len(assets)) + 0.005 * factor + rng.normal(0.0, 0.005, len(index))
    long_df = pd.DataFrame({"factor": factor, "1D": returns}, index=index)
    # Force head and tail rows to produce NaN spread entries.
    long_df.loc[(dates[0], slice(None)), "factor"] = np.nan
    long_df.loc[(dates[-1], slice(None)), "1D"] = np.nan

    cs = evaluate_cross_section(EvaluationPanel.from_long(long_df), hac_lag=1, n_quantiles=2)
    spread = cs.horizons["1D"].spread
    assert np.isnan(spread[0]) and np.isnan(spread[-1])

    bench_series = pd.Series(mkt, index=dates, name="MKT")
    res_series = evaluate_spanning_regression(pd.Series(spread, index=cs.datetimes, name="LS"), bench_series, hac_lag=1)
    res_array = evaluate_spanning_regression(spread, mkt, hac_lag=1)

    for res in (res_series, res_array):
        assert res.reason is None
        assert res.calibration_status == "uncalibrated"
        assert res.n_total == len(dates)
        assert res.n_valid == len(dates) - 2
        assert res.n_dropped == 2
    assert res_series.alpha == pytest.approx(res_array.alpha, abs=TOL, rel=0)
    assert res_series.betas["MKT"] == pytest.approx(res_array.betas["benchmark"], abs=TOL, rel=0)
    assert res_series.alpha_t_stat == pytest.approx(res_array.alpha_t_stat, abs=TOL, rel=0)
    assert res_series.r_squared == pytest.approx(res_array.r_squared, abs=TOL, rel=0)


def test_benchmark_naming_mixed_inputs_and_param_validation() -> None:
    rng = np.random.default_rng(808)
    dates = pd.bdate_range("2024-01-02", periods=20)
    y = rng.normal(0.0, 0.01, 20)
    x = rng.normal(0.0, 0.01, 20)

    assert list(evaluate_spanning_regression(y, pd.Series(x, index=dates)).betas) == ["benchmark"]
    assert list(evaluate_spanning_regression(y, pd.Series(x, index=dates, name="")).betas) == ["benchmark"]
    assert list(evaluate_spanning_regression(y, pd.Series(x, index=dates, name=0)).betas) == ["0"]
    assert list(evaluate_spanning_regression(y, rng.normal(0.0, 0.01, (20, 2))).betas) == ["benchmark_0", "benchmark_1"]
    assert evaluate_spanning_regression(pd.Series(y, index=dates), x, hac_lag=1).reason is None

    with pytest.raises(ValueError):
        evaluate_spanning_regression(pd.Series(y, index=dates), x[:-1])
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, x, alpha=0.0)
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, x, alpha=1.0)
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, x, alpha=math.nextafter(0.0, 1.0))
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, x, annualization=0.0)
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, x, hac_lag=-1)
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, x, hac_lag=True)
    with pytest.raises(ValueError):
        evaluate_spanning_regression(np.column_stack([y, y]), x)
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, pd.DataFrame(index=dates))


def test_near_collinear_hac_basis_parity() -> None:
    rng = np.random.default_rng(42)
    b = rng.normal(size=120) * 0.01
    z = rng.normal(size=120) * 0.01
    y = 0.001 + 0.7 * b + rng.normal(size=120) * 0.005
    x = np.column_stack([b, b + 1e-7 * z])
    assert np.linalg.matrix_rank(sm.add_constant(x)) == 3
    ref = sm.OLS(y, sm.add_constant(np.column_stack([b, z]))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False}, use_t=True,
    )
    got = evaluate_spanning_regression(y, x, hac_lag=3)
    assert got.reason is None
    np.testing.assert_allclose(got.beta_se["benchmark_1"] * 1e-7, ref.bse[2], rtol=1e-6, atol=0)
    np.testing.assert_allclose(got.beta_t_stats["benchmark_1"], ref.tvalues[2], rtol=1e-6, atol=0)
    np.testing.assert_allclose(got.beta_p_values["benchmark_1"], ref.pvalues[2], rtol=1e-6, atol=0)


def test_finite_extreme_benchmark_does_not_escape() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = evaluate_spanning_regression([1, 2, 4, 3, 7], [1e308, 1e308, -1e308, 1e308, -1e308], hac_lag=0)
    assert r.reason == "degenerate_hac_variance"
    assert r.calibration_status == "uncalibrated"
    _assert_all_stats_nan(r)


@pytest.mark.parametrize("param", ["alpha", "annualization"])
@pytest.mark.parametrize("bad", [np.complex128(0.05 + 1j), 10**400])
def test_invalid_real_scalar_raises_valueerror(param: str, bad: Any) -> None:
    with pytest.raises(ValueError):
        evaluate_spanning_regression([1, 3, 2, 6, 4], [1, 2, 3, 4, 5], **{param: bad})


def _non_real_input_cases() -> list[tuple[str, Any, Any]]:
    dates = pd.bdate_range("2024-01-02", periods=8)
    real_y = np.array([0.01, -0.02, 0.03, 0.015, -0.01, 0.04, 0.005, -0.025])
    real_b = np.array([0.02, 0.01, -0.01, 0.03, 0.015, -0.02, 0.01, 0.025])
    complex_vals = np.arange(8, dtype=np.complex128) + 1j
    tz_dates = pd.date_range("2024-01-02", periods=8, tz="UTC")
    td_vals = pd.to_timedelta(np.arange(8), unit="D")
    multi_idx = pd.MultiIndex.from_tuples([(int(i), int(i) + 1) for i in range(8)])
    return [
        ("complex_ndarray_target", complex_vals, real_b),
        ("complex_ndarray_bench", real_y, complex_vals),
        ("complex_series_target", pd.Series(complex_vals, index=dates), pd.Series(real_b, index=dates)),
        ("complex_series_bench", pd.Series(real_y, index=dates), pd.Series(complex_vals, index=dates)),
        ("complex_df_bench", pd.Series(real_y, index=dates), pd.DataFrame({"c": complex_vals}, index=dates)),
        ("datetime64_series_target", pd.Series(dates), real_b),
        ("datetime64_ndarray_bench", real_y, dates.to_numpy()),
        ("datetime64_tz_bench", pd.Series(real_y, index=dates), pd.Series(tz_dates, index=dates)),
        ("datetime64_df_col", pd.Series(real_y, index=dates), pd.DataFrame({"date": dates, "MKT": real_b}, index=dates)),
        ("timedelta64_series_bench", real_y, pd.Series(td_vals)),
        ("timedelta64_ndarray_target", td_vals.to_numpy(), real_b),
        ("period_series_bench", real_y, pd.Series(pd.period_range("2024-01", periods=8, freq="M"))),
        ("categorical_series_bench", real_y, pd.Series(pd.Categorical(np.arange(8)))),
        ("string_series_bench", real_y, pd.Series([f"v{i}" for i in range(8)], dtype="string")),
        ("object_bool_series", real_y, pd.Series([True if i == 0 else float(i) for i in range(8)], dtype=object)),
        ("object_complex_list", real_y, [1 + 2j if i == 0 else float(i) for i in range(8)]),
        ("object_timestamp_series", real_y, pd.Series([pd.Timestamp("2024-01-02") if i == 0 else float(i) for i in range(8)], dtype=object)),
        ("object_timedelta_array", real_y, np.array([pd.Timedelta("1D") if i == 0 else float(i) for i in range(8)], dtype=object)),
        ("object_str_list", real_y, [float(i) if i != 2 else "bad" for i in range(8)]),
        ("object_nested_list", real_y, np.array([[1.0, 2.0], *range(7)], dtype=object)),
        ("object_complex_nan_series", pd.Series([complex(np.nan, 1.0), *real_y[1:]], dtype=object), real_b),
        ("object_complex_nan_array", real_y, np.array([complex(np.nan, 1.0), *real_b[1:]], dtype=object)),
        ("nested_mixed_dims_row0", real_y, [[1.0], 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        ("nested_mixed_dims_row1", real_y, [1.0, [2.0], 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        ("nested_ragged_2d", real_y, [[1.0, 2.0], [3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        ("nested_3d_list", real_y, [[[float(i + 1)]] for i in range(8)]),
        ("multiindex_target", multi_idx, real_b),
        ("multiindex_bench", real_y, multi_idx),
    ]


@pytest.mark.parametrize(
    ("case_id", "target", "benchmark"),
    _non_real_input_cases(),
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_cb1_rejects_non_real_inputs(case_id: str, target: Any, benchmark: Any) -> None:
    with pytest.raises(ValueError):
        evaluate_spanning_regression(target, benchmark, hac_lag=0)


@pytest.mark.parametrize(
    "bad",
    [
        [True, 3, 2, 5, 6, 2, 1, 5],
        [np.bool_(True), 3, 2, 5, 6, 2, 1, 5],
        (True, 3, 2, 5, 6, 2, 1, 5),
        np.array([np.timedelta64(1, "ns"), 3, 2, 5, 6, 2, 1, 5], dtype=object),
        pd.Series([np.timedelta64(1, "ns"), 3, 2, 5, 6, 2, 1, 5], dtype=object),
    ],
)
@pytest.mark.parametrize("side", ["target", "benchmark"])
def test_cb1_mixed_non_real_scalar_rejected(bad: Any, side: str) -> None:
    real = [2, 1, 4, 3, 1, 5, 4, 2]
    y, x = (bad, real) if side == "target" else (real, bad)
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, x, hac_lag=0)


@pytest.mark.parametrize(
    ("case_id", "bad_rows"),
    [
        ("ndarray_datetime64", [np.array([v], dtype="datetime64[ns]") for v in [2, 1, 4, 3, 1, 5, 4, 2]]),
        ("ndarray_timedelta64", [np.array([v], dtype="timedelta64[ns]") for v in [2, 1, 4, 3, 1, 5, 4, 2]]),
        ("ndarray_bool", [np.array([v % 2 == 0], dtype=bool) for v in range(8)]),
        ("ndarray_complex128", [np.array([v + 1j], dtype=np.complex128) for v in range(8)]),
        ("series_datetime64", [pd.Series([pd.Timestamp("2024-01-01") + pd.Timedelta(days=v)]) for v in range(8)]),
        ("index_datetime64", [pd.DatetimeIndex([pd.Timestamp("2024-01-01") + pd.Timedelta(days=v)]) for v in range(8)]),
        ("ext_boolean", [pd.array([v % 2 == 0], dtype="boolean") for v in range(8)]),
        ("multiindex_rows", [pd.MultiIndex.from_tuples([(v, v + 1)]) for v in [2, 1, 4, 3, 1, 5, 4, 2]]),
    ],
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_cb1_typed_rows_in_2d_sequence_rejected(case_id: str, bad_rows: list[Any]) -> None:
    y = [1, 3, 2, 5, 6, 2, 1, 5]
    with pytest.raises(ValueError):
        evaluate_spanning_regression(y, bad_rows, hac_lag=0)


def test_cb1_valid_2d_typed_and_missing_rows_accepted() -> None:
    y = [1, 3, 2, 5, 6, 2, 1, 5]
    b_ndarray_rows = [np.array([float(v), float((v * 3) % 7)], dtype=np.float64) for v in [2, 1, 4, 3, 1, 5, 4, 2]]
    res_nd = evaluate_spanning_regression(y, b_ndarray_rows, hac_lag=0)
    assert res_nd.reason is None and res_nd.n_valid == 8

    b_ext_rows = [
        pd.array([pd.NA if idx == 0 else float(v), float((v * 3) % 7)], dtype="Float64")
        for idx, v in enumerate([2, 1, 4, 3, 1, 5, 4, 2])
    ]
    res_ext = evaluate_spanning_regression(y, b_ext_rows, hac_lag=0)
    assert res_ext.reason is None and res_ext.n_valid == 7 and res_ext.n_dropped == 1

    b_na_list_rows = [
        [pd.NaT if idx == 0 else None if idx == 1 else float(v), float((v * 3) % 7)]
        for idx, v in enumerate([2, 1, 4, 3, 1, 5, 4, 2])
    ]
    res_na = evaluate_spanning_regression(y, b_na_list_rows, hac_lag=0)
    assert res_na.reason is None and res_na.n_valid == 6 and res_na.n_dropped == 2


@pytest.mark.parametrize(
    "missing",
    [pd.NaT, np.datetime64("NaT"), np.timedelta64("NaT")],
)
def test_cb1_object_missing_values(missing: Any) -> None:
    y = np.array([missing, 3, 2, 5, 6, 2, 1, 5], dtype=object)
    x = [2, 1, 4, 3, 1, 5, 4, 2]
    res = evaluate_spanning_regression(y, x, hac_lag=0)
    expected = evaluate_spanning_regression([None, 3, 2, 5, 6, 2, 1, 5], x, hac_lag=0)
    assert res.reason is None and res.n_valid == 7 and res.n_dropped == 1
    _assert_results_identical(res, expected)


def test_cb1_nullable_and_none_real_inputs_remain_valid() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)
    y_vals = [1, -2, 3, pd.NA, 5, -1, 4, 2, -3, 6]
    b_vals = [2.0, 1.0, 4.0, 3.0, pd.NA, 5.0, 1.0, 3.0, 2.0, 4.0]
    res_nullable = evaluate_spanning_regression(
        pd.Series(y_vals, index=dates, dtype="Int64"),
        pd.Series(b_vals, index=dates, dtype="Float64"),
        hac_lag=0,
    )
    assert res_nullable.reason is None
    assert res_nullable.n_total == 10 and res_nullable.n_valid == 8 and res_nullable.n_dropped == 2

    res_list = evaluate_spanning_regression(
        [1.0, -2.0, 3.0, None, 5.0, -1.0, 4.0, 2.0, -3.0, 6.0],
        [2.0, 1.0, 4.0, 3.0, np.nan, 5.0, 1.0, 3.0, 2.0, 4.0],
        hac_lag=0,
    )
    assert res_list.reason is None
    _assert_results_identical(res_nullable, res_list)


@pytest.mark.parametrize(
    ("case_id", "target", "benchmark"),
    [
        (
            "subnormal_denormalization",
            np.nextafter(0.0, 1.0) * np.array([1, 3, 2, 5, 6, 2, 1, 5], dtype=float),
            np.nextafter(0.0, 1.0) * np.array([2, 1, 4, 3, 1, 5, 4, 2], dtype=float),
        ),
        (
            "asymmetric_high_y_low_b",
            1e200 * np.array([1, 3, 2, 5, 6, 2, 1, 5], dtype=float),
            1e-200 * np.array([2, 1, 4, 3, 1, 5, 4, 2], dtype=float),
        ),
        (
            "asymmetric_low_y_high_b",
            1e-200 * np.array([1, 3, 2, 5, 6, 2, 1, 5], dtype=float),
            1e200 * np.array([2, 1, 4, 3, 1, 5, 4, 2], dtype=float),
        ),
    ],
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_cb2_subnormal_and_asymmetric_scales_fail_closed_without_warnings(
    case_id: str,
    target: np.ndarray,
    benchmark: np.ndarray,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = evaluate_spanning_regression(target, benchmark, hac_lag=0)
    assert res.reason == "degenerate_hac_variance", case_id
    assert res.calibration_status == "uncalibrated"
    _assert_all_stats_nan(res)


@pytest.mark.parametrize(("case_id", "values"), [
    ("c1_float_noise", np.array([0.1 + 0.2, 0.3, 0.3, 0.3], dtype=np.float64)),
    ("c2_large_offset_noise", np.array([100.0, 100.0 + 1e-12, 100.0, 100.0], dtype=np.float64)),
])
def test_nere3570_h2_spanning_sharpe_near_constant_is_nan(case_id: str, values: np.ndarray) -> None:
    """NERE-3570 C1/C2 (H2): near-constant float-noise series returns NaN in spanning._sharpe."""
    from backtest_and_analysis.evaluation.spanning import _sharpe

    assert np.isnan(_sharpe(values, math.sqrt(252.0))), case_id


@pytest.mark.parametrize("scale", [1e-4, 0.01, 1.0, 100.0])
def test_nere3570_h2_spanning_sharpe_scale_invariance_and_low_vol(scale: float) -> None:
    """NERE-3570 C3/C4 (H2): positive scale invariance and genuine low-vol offset preservation in spanning._sharpe."""
    from backtest_and_analysis.evaluation.spanning import _sharpe

    base = np.array([0.0001, 0.0002, 0.0001, 0.0003], dtype=np.float64)
    ann_sqrt = math.sqrt(252.0)
    ref = _sharpe(base, ann_sqrt)
    scaled = _sharpe(scale * base, ann_sqrt)
    assert np.isfinite(ref) and np.isfinite(scaled) and np.isclose(scaled, ref, rtol=1e-9, atol=0.0)

    low_vol = 1.0 + 1e-6 * np.array([0.0, 1.0, -1.0, 2.0], dtype=np.float64)
    assert np.isfinite(_sharpe(low_vol, ann_sqrt))
