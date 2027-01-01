"""Regression coverage for the round-two synthesis audit fixes."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from factor_synthesis.diagnostics.multicollinearity_checker import compute_condition_number
from factor_synthesis.factor_composer import FactorComposer, SynthesisConfig
from factor_synthesis.pipeline.dynamic_blend import (
    DynamicBlendConfig,
    blend_predictions,
    compute_dynamic_blend_ratio,
    compute_rolling_ic_stats,
)


def test_factor_composer_uses_forward_return_at_signal_date_including_friday() -> None:
    composer = FactorComposer(SynthesisConfig(method="ridge", prediction_window=1), factor_reader=None)
    dates = pd.to_datetime(["2024-01-05", "2024-01-08"])
    factors = pd.DataFrame({"date": dates, "stock": ["A", "A"], "factor": [1.0, 2.0]})
    labels = pd.DataFrame({"A": [7 / 9, 9 / 16]}, index=dates)

    aligned = composer._align_target_returns(factors, labels)

    assert aligned.target_return.tolist() == pytest.approx([7 / 9, 9 / 16])


def test_factor_composer_evaluation_does_not_shift_forward_labels_again() -> None:
    composer = FactorComposer(SynthesisConfig(method="ridge", prediction_window=1), factor_reader=None)
    dates = pd.to_datetime(["2024-01-05", "2024-01-08"])
    composer.synthesis_results["composite"] = {
        "factor_data": pd.DataFrame({"A": [1.0, 2.0]}, index=dates)
    }

    metrics = composer.evaluate_performance("composite", pd.DataFrame({"A": [0.1, 0.2]}, index=dates))

    assert metrics["mse"] == pytest.approx(2.025)


@pytest.mark.parametrize(
    ("use_icir", "correlation_aware"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_dynamic_blend_preserves_negative_rank_ic_and_favors_positive_signal(
    use_icir: bool, correlation_aware: bool
) -> None:
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    stocks = [f"S{i:02d}" for i in range(10)]
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    forward_returns = pd.Series(np.tile(np.arange(10, dtype=float), 2), index=index)
    ml_predictions = forward_returns.copy()
    prior_composite = -forward_returns
    config = DynamicBlendConfig(
        base_ratio=0.5,
        max_delta=0.3,
        lookback_window=2,
        min_samples=2,
        use_icir=use_icir,
        correlation_aware=correlation_aware,
    )

    prior_ic, _, _ = compute_rolling_ic_stats(prior_composite, forward_returns, window=2, min_periods=2)
    result = compute_dynamic_blend_ratio(ml_predictions, prior_composite, forward_returns, config)
    blended = blend_predictions(ml_predictions, prior_composite, result.blend_ratio)

    assert prior_ic == pytest.approx(-1.0)
    assert result.ml_ic == pytest.approx(1.0)
    assert result.prior_ic == pytest.approx(-1.0)
    assert result.blend_ratio < config.base_ratio
    assert not np.allclose(blended.to_numpy(), 0.0)


@pytest.mark.parametrize("shrinkage, expected", [(0.0, 0.0), (0.5, 0.25)])
def test_correlation_aware_blend_rejects_stronger_negative_prior(shrinkage, expected):
    # NERE-3414: unequal opposite ICIRs with positively correlated predictions.
    rng = np.random.default_rng(42)
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2025-01-02", periods=30), range(40)], names=["date", "stock_code"]
    )
    y, common, e1, e2 = [pd.Series(rng.normal(size=len(index)), index=index) for _ in range(4)]
    ml = 0.55 * y + 0.60 * common + 0.45 * e1
    prior = -0.95 * y + 0.95 * common + 0.12 * e2
    config = DynamicBlendConfig(correlation_aware=True, shrinkage=shrinkage)
    result = compute_dynamic_blend_ratio(ml, prior, y, config)

    assert result.computation_successful and result.signal_correlation > 0
    assert (result.ml_ic, result.prior_ic) == pytest.approx((0.56468, -0.66728), abs=1e-5)
    assert result.raw_optimal_ratio == 0.0
    assert result.blend_ratio == expected
    blended = blend_predictions(ml, prior, result.blend_ratio)
    assert compute_rolling_ic_stats(blended, y)[0] > 0


def test_forward_returns_are_order_independent_and_validate_horizons() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    index = pd.MultiIndex.from_product([["A", "B"], dates], names=["asset", "date"])
    pricing = pd.Series([10, 11, 12, 20, 22, 24], index=index, dtype=float)
    from utils.trading_calendar import TradingCalendar
    calculator = ForwardReturnsCalculator(trading_calendar=TradingCalendar(dates, dates.min(), dates.max()))

    expected = calculator.calculate_forward_returns(pricing, periods=(1,), execution_lag=0)
    actual = calculator.calculate_forward_returns(pricing.sample(frac=1.0, random_state=7), periods=(1,), execution_lag=0)

    pd.testing.assert_frame_equal(actual, expected)
    for bad_periods, bad_lag, message in [((0,), 0, "periods"), ((-1,), 0, "periods"), ((1,), -1, "execution_lag")]:
        with pytest.raises(ValueError, match=message):
            calculator.calculate_forward_returns(pricing, periods=bad_periods, execution_lag=bad_lag)


def test_forward_returns_reject_duplicate_price_keys() -> None:
    index = pd.MultiIndex.from_tuples(
        [("A", "2024-01-02"), ("A", "2024-01-02")], names=["asset", "date"]
    )
    with pytest.raises(ValueError, match="重复"):
        ForwardReturnsCalculator().calculate_forward_returns(pd.Series([10.0, 11.0], index=index), periods=(1,))


def test_forward_returns_reject_null_asset_keys() -> None:
    index = pd.MultiIndex.from_tuples(
        [("A", "2024-01-02"), (None, "2024-01-03")], names=["asset", "date"]
    )
    with pytest.raises(ValueError, match="空的 asset"):
        ForwardReturnsCalculator().calculate_forward_returns(pd.Series([10.0, 11.0], index=index), periods=(1,))


def test_rank_deficient_condition_number_is_infinite() -> None:
    values = np.arange(20, dtype=float)
    factor_df = pd.DataFrame({"left": values, "right": values})

    condition_number = compute_condition_number(factor_df, ["left", "right"], 100, logging.getLogger(__name__))

    assert np.isinf(condition_number)


def _weighted_quantile_objective(
    X: np.ndarray,
    y: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    *,
    tau: float,
    alpha: float,
    l1_ratio: float,
    sample_weight: np.ndarray | None = None,
) -> float:
    r = y - (X @ coef + intercept)
    pinball = np.where(r >= 0.0, tau * r, (tau - 1.0) * r)
    s = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    data_term = float(np.sum(s * pinball) / np.sum(s))
    reg_term = alpha * l1_ratio * float(np.sum(np.abs(coef))) + 0.5 * alpha * (1.0 - l1_ratio) * float(np.sum(coef ** 2))
    return data_term + reg_term


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_nere3288_quantile_elasticnet_matches_exact_lp_and_l1_monotonicity(weighted: bool) -> None:
    """NERE-3288 C1/C2: IRLS penalty scaling matches QuantileRegressor(highs) and L1 norm decreases with alpha."""
    from sklearn.linear_model import QuantileRegressor
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    rng = np.random.default_rng(3288)
    X = rng.standard_normal((120, 6))
    true_beta = np.array([1.5, -1.0, 0.6, 0.0, 0.0, 0.0])
    y = X @ true_beta + 0.4 + rng.standard_normal(120) * 0.35
    sw = rng.uniform(0.2, 5.0, size=120) if weighted else None
    tau = 0.8

    l1_norms: list[float] = []
    for alpha in (0.01, 0.05, 0.10):
        qr = QuantileRegressor(quantile=tau, alpha=alpha, solver="highs").fit(X, y, sample_weight=sw)
        qen = QuantileElasticNet(alpha=alpha, l1_ratio=1.0, quantile=tau, max_irls_iter=40, tol=1e-6).fit(
            X, y, sample_weight=sw
        )
        qr_obj = _weighted_quantile_objective(X, y, qr.coef_, float(qr.intercept_), tau=tau, alpha=alpha, l1_ratio=1.0, sample_weight=sw)
        qen_obj = _weighted_quantile_objective(X, y, qen.coef_, qen.intercept_, tau=tau, alpha=alpha, l1_ratio=1.0, sample_weight=sw)
        assert abs(qen_obj - qr_obj) < 1e-3, f"alpha={alpha}: IRLS obj {qen_obj} diverged from LP {qr_obj}"
        l1_norms.append(float(np.sum(np.abs(qen.coef_))))

    assert l1_norms[0] >= l1_norms[1] >= l1_norms[2]
    assert l1_norms[0] > l1_norms[2]


def test_nere3288_quantile_elasticnet_elastic_positive_zero_alpha_and_invalid_weights() -> None:
    """NERE-3288 C1/C2: l1_ratio=0.5, positive=True, alpha=0.0, zero-entry weights, and invalid weight rejection."""
    from sklearn.linear_model import QuantileRegressor
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    rng = np.random.default_rng(3289)
    X = rng.standard_normal((100, 5))
    y = X @ np.array([1.2, 0.8, -0.5, 0.0, 0.3]) + 0.2 + rng.standard_normal(100) * 0.3

    qen_en = QuantileElasticNet(alpha=0.05, l1_ratio=0.5, quantile=0.75, positive=True).fit(X, y)
    assert np.all(qen_en.coef_ >= -1e-12)
    assert np.isfinite(qen_en.predict(X)).all()

    qr0 = QuantileRegressor(quantile=0.75, alpha=0.0, solver="highs").fit(X, y)
    qen0 = QuantileElasticNet(alpha=0.0, l1_ratio=0.5, quantile=0.75, max_irls_iter=40).fit(X, y)
    obj_qr0 = _weighted_quantile_objective(X, y, qr0.coef_, float(qr0.intercept_), tau=0.75, alpha=0.0, l1_ratio=0.5)
    obj_qen0 = _weighted_quantile_objective(X, y, qen0.coef_, qen0.intercept_, tau=0.75, alpha=0.0, l1_ratio=0.5)
    assert abs(obj_qen0 - obj_qr0) < 1e-3

    # Non-negative weights with exact zero entries and positive sum remain valid and match LP.
    sw_partial = np.where(np.arange(100) % 5 == 0, 0.0, rng.uniform(0.5, 3.0, size=100))
    qr_p = QuantileRegressor(quantile=0.75, alpha=0.05, solver="highs").fit(X, y, sample_weight=sw_partial)
    qen_p = QuantileElasticNet(alpha=0.05, l1_ratio=1.0, quantile=0.75, max_irls_iter=40).fit(X, y, sample_weight=sw_partial)
    obj_qr_p = _weighted_quantile_objective(X, y, qr_p.coef_, float(qr_p.intercept_), tau=0.75, alpha=0.05, l1_ratio=1.0, sample_weight=sw_partial)
    obj_qen_p = _weighted_quantile_objective(X, y, qen_p.coef_, qen_p.intercept_, tau=0.75, alpha=0.05, l1_ratio=1.0, sample_weight=sw_partial)
    assert abs(obj_qen_p - obj_qr_p) < 1e-3

    for bad_sw in (
        np.full(100, -1.0),
        np.r_[-0.1, np.ones(99)],
        np.zeros(100),
        np.r_[np.nan, np.ones(99)],
        np.r_[np.inf, np.ones(99)],
        np.ones(99),
    ):
        with pytest.raises(ValueError):
            QuantileElasticNet(alpha=0.05, l1_ratio=1.0, quantile=0.8).fit(X, y, sample_weight=bad_sw)


def test_nere3288_positive_mixed_quantile_penalty_matches_hand_solution() -> None:
    """NERE-3288 R1 P1-4: l1_ratio=0.5, positive=True, alpha>0 matches analytic optimum 0.000505."""
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    X = np.array([[-1.0], [1.0]])
    y = np.array([-0.02, 0.02])
    model = QuantileElasticNet(alpha=0.05, l1_ratio=0.5, quantile=0.75, positive=True).fit(X, y)
    r = y - model.predict(X)
    beta = model.coef_[0]
    loss = np.maximum(0.75 * r, -0.25 * r).mean() + 0.025 * abs(beta) + 0.0125 * beta**2
    assert beta >= 0.0
    assert abs(loss - 0.000505) < 2e-6


def _smoothed_mm_objective(
    X: np.ndarray,
    y: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    *,
    tau: float,
    alpha: float,
    l1_ratio: float,
    eps: float,
    sample_weight: np.ndarray | None = None,
) -> float:
    r = y - (X @ coef + intercept)
    abs_r = np.abs(r)
    h = np.where(abs_r <= eps, 0.5 * (r ** 2) / eps + 0.5 * eps, abs_r)
    loss = 0.5 * h + (tau - 0.5) * r
    s = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    data_term = float(np.sum(s * loss) / np.sum(s))
    reg_term = alpha * l1_ratio * float(np.sum(np.abs(coef))) + 0.5 * alpha * (1.0 - l1_ratio) * float(np.sum(coef ** 2))
    return data_term + reg_term


@pytest.mark.parametrize(
    ("weighted", "tau"),
    [
        (False, 0.8),
        (True, 0.8),
        (False, 0.2),
        (True, 0.2),
    ],
    ids=["unweighted-q80", "weighted-q80", "unweighted-q20", "weighted-q20"],
)
def test_nere3297_quantile_elasticnet_mm_non_oscillatory_convergence(weighted: bool, tau: float) -> None:
    """NERE-3297 C1/C4: Hunter-Lange MM converges monotonically without asymmetric weight oscillation."""
    from sklearn.linear_model import QuantileRegressor
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    rng = np.random.default_rng(3288)
    X = rng.standard_normal((120, 6))
    true_beta = np.array([1.5, -1.0, 0.6, 0.0, 0.0, 0.0])
    y = X @ true_beta + 0.4 + rng.standard_normal(120) * 0.35
    sw = rng.uniform(0.2, 5.0, size=120) if weighted else None

    for alpha in (0.01, 0.05, 0.10):
        qr = QuantileRegressor(quantile=tau, alpha=alpha, solver="highs").fit(X, y, sample_weight=sw)
        qr_obj = _weighted_quantile_objective(
            X, y, qr.coef_, float(qr.intercept_), tau=tau, alpha=alpha, l1_ratio=1.0, sample_weight=sw
        )
        qen_40 = QuantileElasticNet(alpha=alpha, l1_ratio=1.0, quantile=tau, max_irls_iter=40, tol=1e-6).fit(
            X, y, sample_weight=sw
        )
        qen_200 = QuantileElasticNet(alpha=alpha, l1_ratio=1.0, quantile=tau, max_irls_iter=200, tol=1e-6).fit(
            X, y, sample_weight=sw
        )
        diff_40 = abs(
            _weighted_quantile_objective(
                X, y, qen_40.coef_, qen_40.intercept_, tau=tau, alpha=alpha, l1_ratio=1.0, sample_weight=sw
            )
            - qr_obj
        )
        diff_200 = abs(
            _weighted_quantile_objective(
                X, y, qen_200.coef_, qen_200.intercept_, tau=tau, alpha=alpha, l1_ratio=1.0, sample_weight=sw
            )
            - qr_obj
        )
        assert diff_40 < 1e-3, f"alpha={alpha}: 40-iter diff {diff_40:.6e} >= 1e-3"
        assert diff_200 <= diff_40 + 1e-7, f"alpha={alpha}: 200-iter diff {diff_200:.6e} worsened vs 40-iter {diff_40:.6e}"
        assert diff_200 < 1e-4, f"alpha={alpha}: 200-iter diff {diff_200:.6e} did not tighten below 1e-4"

    # C4: smoothed MM objective descends monotonically across iteration checkpoints.
    checkpoints = (1, 5, 10, 20, 40, 80)
    smooth_objs: list[float] = []
    for max_it in checkpoints:
        model = QuantileElasticNet(alpha=0.01, l1_ratio=1.0, quantile=tau, max_irls_iter=max_it, tol=1e-6).fit(
            X, y, sample_weight=sw
        )
        smooth_objs.append(
            _smoothed_mm_objective(
                X,
                y,
                model.coef_,
                model.intercept_,
                tau=tau,
                alpha=0.01,
                l1_ratio=1.0,
                eps=model.irls_eps,
                sample_weight=sw,
            )
        )
    for prev, curr in zip(smooth_objs, smooth_objs[1:]):
        assert curr <= prev + 1e-8, f"Smoothed MM objective rose from {prev:.8f} to {curr:.8f}: {smooth_objs}"


@pytest.mark.parametrize(
    ("X_rows", "y_vals", "weights", "tau"),
    [
        (
            [[-1.0], [1.0], [-1.0], [1.0]],
            [0.0, 0.0, 1.0, 1.0],
            [39.0, 39.0, 11.0, 11.0],
            0.8,
        ),
        (
            [[-1.0], [1.0], [-1.0], [1.0]],
            [1.0, 1.0, 0.0, 0.0],
            [39.0, 39.0, 11.0, 11.0],
            0.2,
        ),
        (
            [[-1.0], [-1.0], [1.0], [1.0]],
            [0.0, 1.0, 0.0, -1.0],
            [39.0, 11.0, 39.0, 11.0],
            0.8,
        ),
        (
            [[-1.0], [-1.0], [1.0], [1.0]],
            [0.0, 1.0, 0.0, -1.0],
            [39.0, 11.0, 39.0, 11.0],
            0.2,
        ),
    ],
    ids=[
        "intercept-mass-q80",
        "intercept-mass-q20",
        "coef-mass-q80",
        "coef-mass-q20",
    ],
)
def test_nere3297_quantile_mm_meets_budget_with_mass_near_quantile(
    X_rows: list[list[float]],
    y_vals: list[float],
    weights: list[float],
    tau: float,
) -> None:
    """NERE-3297 R1 P1: weighted mass near tau meets 30/40-iter budget and stays monotone to 200 iters."""
    from sklearn.linear_model import QuantileRegressor
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    X = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    sw = np.asarray(weights, dtype=np.float64)
    oracle = QuantileRegressor(quantile=tau, alpha=0.01, solver="highs").fit(X, y, sample_weight=sw)
    oracle_obj = _weighted_quantile_objective(
        X, y, oracle.coef_, float(oracle.intercept_), tau=tau, alpha=0.01, l1_ratio=1.0, sample_weight=sw
    )

    diffs: list[float] = []
    for max_it in (30, 40, 200):
        model = QuantileElasticNet(quantile=tau, alpha=0.01, l1_ratio=1.0, tol=1e-6, max_irls_iter=max_it).fit(
            X, y, sample_weight=sw
        )
        diff = abs(
            _weighted_quantile_objective(
                X, y, model.coef_, model.intercept_, tau=tau, alpha=0.01, l1_ratio=1.0, sample_weight=sw
            )
            - oracle_obj
        )
        assert diff < 1e-3, f"max_irls_iter={max_it}: diff {diff:.6e} >= 1e-3"
        diffs.append(diff)

    assert diffs[1] <= diffs[0] + 1e-7
    assert diffs[2] <= diffs[1] + 1e-7
    assert diffs[2] < 1e-5


@pytest.mark.parametrize("alpha", [0.0, 0.01], ids=["alpha0", "alpha001"])
def test_nere3335_cb1_zero_residual_ties_do_not_trigger_premature_early_stop(alpha: float) -> None:
    """NERE-3335 CB1: KKT guard prevents premature exit when duplicate zero residuals shrink MM steps."""
    from sklearn.linear_model import QuantileRegressor
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    X = np.array([[-1.0], [-1.0], [1.0], [1.0], [1.0]])
    y = np.array([-3.0, 0.0, -6.0, 0.0, 2.0])
    w = np.array([2.0, 6.0, 2.0, 3.0, 3.0])

    ref = QuantileRegressor(quantile=0.8, alpha=alpha, solver="highs").fit(X, y, sample_weight=w)
    ref_obj = _weighted_quantile_objective(
        X, y, ref.coef_, float(ref.intercept_), tau=0.8, alpha=alpha, l1_ratio=1.0, sample_weight=w
    )
    for budget in (30, 40, 200):
        model = QuantileElasticNet(quantile=0.8, alpha=alpha, l1_ratio=1.0, max_irls_iter=budget).fit(
            X, y, sample_weight=w
        )
        model_obj = _weighted_quantile_objective(
            X, y, model.coef_, model.intercept_, tau=0.8, alpha=alpha, l1_ratio=1.0, sample_weight=w
        )
        assert abs(model_obj - ref_obj) < 1e-3, f"alpha={alpha} budget={budget}: {model_obj} vs {ref_obj}"

    # ElasticNet + positive=True variant (exact optima: 0.35 for alpha=0, 0.3575 for alpha=0.01 at beta=1, b=1)
    expected_pos_obj = 0.35 + alpha * 0.5 * 1.0 + 0.5 * alpha * 0.5 * 1.0
    for budget in (30, 40, 200):
        pos_model = QuantileElasticNet(
            quantile=0.8, alpha=alpha, l1_ratio=0.5, positive=True, max_irls_iter=budget
        ).fit(X, y, sample_weight=w)
        pos_obj = _weighted_quantile_objective(
            X, y, pos_model.coef_, pos_model.intercept_, tau=0.8, alpha=alpha, l1_ratio=0.5, sample_weight=w
        )
        assert np.all(pos_model.coef_ >= -1e-12)
        assert abs(pos_obj - expected_pos_obj) < 1e-3

    # Flipped sign with positive=True hits active zero-coef boundary (exact optimum 0.525 at beta=0, b=0)
    pos_bound = QuantileElasticNet(
        quantile=0.8, alpha=alpha, l1_ratio=0.5, positive=True, max_irls_iter=40
    ).fit(-X, y, sample_weight=w)
    pos_bound_obj = _weighted_quantile_objective(
        -X, y, pos_bound.coef_, pos_bound.intercept_, tau=0.8, alpha=alpha, l1_ratio=0.5, sample_weight=w
    )
    assert np.all(pos_bound.coef_ >= -1e-12)
    assert abs(pos_bound_obj - 0.525) < 1e-3


@pytest.mark.parametrize("max_iter", [10_000, 20], ids=["default-inner", "tight-inner"])
def test_nere3335_cb2_monotone_inner_mm_descent_matches_lp(max_iter: int) -> None:
    """NERE-3335 CB2: warm-started inner solve + monotone acceptance never rebounds above prior iterates."""
    from sklearn.linear_model import QuantileRegressor
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    X = np.array(
        [
            [0.7769, 0.9649],
            [-1.0822, 0.867],
            [-0.1682, -0.1897],
            [1.1206, -0.4368],
            [-1.2796, -0.4695],
        ]
    )
    y = np.array([-2.8506, 0.0983, -1.6119, -0.523, 2.6505])
    w = np.array([3.9892, 2.364, 3.3059, 4.4968, 0.3407])

    lp = QuantileRegressor(quantile=0.8, alpha=0.01, solver="highs").fit(X, y, sample_weight=w)
    lp_obj = _weighted_quantile_objective(
        X, y, lp.coef_, float(lp.intercept_), tau=0.8, alpha=0.01, l1_ratio=1.0, sample_weight=w
    )
    fitted = [
        QuantileElasticNet(
            quantile=0.8, alpha=0.01, l1_ratio=1.0, tol=1e-6, max_iter=max_iter, max_irls_iter=n
        ).fit(X, y, sample_weight=w)
        for n in (2, 40, 200)
    ]
    first, middle, last = (
        _weighted_quantile_objective(
            X, y, m.coef_, m.intercept_, tau=0.8, alpha=0.01, l1_ratio=1.0, sample_weight=w
        )
        for m in fitted
    )
    assert middle <= first + 1e-7 and last <= middle + 1e-7
    assert last - lp_obj < 1e-3


def test_nere3335_cb3_small_scale_and_degenerate_intercept_preserve_sign_and_lp_parity() -> None:
    """NERE-3335 CB3: degenerate constant/zero X and small-scale targets avoid fixed-eps sign inversion."""
    from sklearn.linear_model import QuantileRegressor
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    # Degenerate zero-feature matrix
    X_zero = np.zeros((3, 1))
    y_small = np.array([-3e-6, -2e-6, -1e-6])
    lp_zero = QuantileRegressor(quantile=0.8, alpha=0.01, solver="highs").fit(X_zero, y_small)
    m_zero = QuantileElasticNet(quantile=0.8, alpha=0.01, l1_ratio=1.0).fit(X_zero, y_small)
    np.testing.assert_allclose(m_zero.predict(X_zero), lp_zero.predict(X_zero), atol=1e-8, rtol=0.0)

    # Constant non-zero active X (with zero-weight outlier row) and n_features == 0
    X_const = np.array([[999.0], [5.0], [5.0], [5.0]])
    y_const = np.array([100.0, -3e-6, -2e-6, -1e-6])
    w_const = np.array([0.0, 1.0, 1.0, 1.0])
    m_const = QuantileElasticNet(quantile=0.8, alpha=0.01, l1_ratio=1.0).fit(X_const, y_const, sample_weight=w_const)
    np.testing.assert_allclose(m_const.predict(X_const[1:]), np.full(3, -1e-6), atol=1e-12, rtol=0.0)

    X_empty = np.empty((3, 0))
    m_empty = QuantileElasticNet(quantile=0.8, alpha=0.01, l1_ratio=1.0).fit(X_empty, y_small)
    assert m_empty.coef_.shape == (0,)
    np.testing.assert_allclose(m_empty.predict(X_empty), np.full(3, -1e-6), atol=1e-12, rtol=0.0)

    # Non-degenerate features + tiny negative target (1e-6 scale): adaptive eps_eff preserves negative sign
    X_nz = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    y_nz = np.array([-3.0e-6, -2.5e-6, -2.0e-6, -1.5e-6, -1.0e-6])
    lp_nz = QuantileRegressor(quantile=0.8, alpha=1e-8, solver="highs").fit(X_nz, y_nz)
    m_nz = QuantileElasticNet(quantile=0.8, alpha=1e-8, l1_ratio=1.0).fit(X_nz, y_nz)
    preds_nz = m_nz.predict(X_nz)
    assert np.all(preds_nz < 0.0)
    np.testing.assert_allclose(preds_nz, lp_nz.predict(X_nz), atol=1e-8, rtol=0.0)

    # I7 weight-scale invariance on weighted quantile problem
    w_nz = np.array([1.0, 2.5, 0.5, 3.0, 1.5])
    m_w1 = QuantileElasticNet(quantile=0.8, alpha=1e-8, l1_ratio=0.5, tol=1e-6).fit(X_nz, y_nz, sample_weight=w_nz)
    m_w2 = QuantileElasticNet(quantile=0.8, alpha=1e-8, l1_ratio=0.5, tol=1e-6).fit(
        X_nz, y_nz, sample_weight=w_nz * 100.0
    )
    np.testing.assert_allclose(m_w1.predict(X_nz), m_w2.predict(X_nz), atol=1e-10, rtol=1e-6)


@pytest.mark.parametrize(
    ("X_rows", "y_vals"),
    [
        ([[0.0, 0.0, 0.0], [1.0, 15.0, -7.0], [-4.0, -15.0, 8.0]], [-2.0, 2.0, -2.0]),
        ([[9.0, 15.0, -5.0], [-6.0, -3.0, 1.0], [3.0, 9.0, -3.0]], [2.0, 2.0, -2.0]),
    ],
    ids=["initial-solve", "mm-solve"],
)
def test_nere3335_r1_nonnegative_unregularized_quantile_handles_collinear_factors(
    X_rows: list[list[float]], y_vals: list[float]
) -> None:
    """NERE-3335 R1 P0: rank-deficient collinear features with alpha=0, positive=True converge cleanly."""
    from factor_synthesis.qlib_adapter import QuantileElasticNet

    X = np.array(X_rows, dtype=np.float64)
    y = np.array(y_vals, dtype=np.float64)
    model = QuantileElasticNet(alpha=0.0, positive=True).fit(X, y)
    assert np.isfinite(model.predict(X)).all()
    assert (model.coef_ >= 0.0).all()


@pytest.mark.parametrize("positive", [False, True], ids=["unconstrained", "positive"])
def test_nere3335_r1_unregularized_quantile_preserves_informative_column(positive: bool) -> None:
    """NERE-3335 R1 P1-1: column scaling prevents 1e15 nuisance column from truncating informative column."""
    from factor_synthesis.qlib_adapter import QuantileElasticNet

    X = np.array([[-1e15, 0.0], [-1e15, 1.0], [1e15, 0.0], [1e15, 1.0]])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    model = QuantileElasticNet(alpha=0.0, quantile=0.8, positive=positive, max_irls_iter=200).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    ("X_in", "y_in", "params"),
    [
        (np.zeros((3, 1)), [1.0, 2.0, np.inf], {}),
        (np.array([[-1.0], [0.0], [1.0]]), [1.0, 2.0, 3.0], {"alpha": -1.0, "l1_ratio": 0.0}),
        (np.array([[np.nan], [0.0], [1.0]]), [1.0, 2.0, 3.0], {"alpha": 0.0}),
        (np.array([[-1.0], [0.0], [1.0]]), [1.0, 2.0, 3.0], {"alpha": 0.1, "l1_ratio": 1.5}),
    ],
    ids=["inf-y-zero-X", "neg-alpha-ridge", "nan-X-unreg", "invalid-l1-ratio"],
)
def test_nere3335_r1_quantile_fit_rejects_invalid_inputs_before_solver_selection(
    X_in: np.ndarray, y_in: list[float], params: dict[str, float]
) -> None:
    """NERE-3335 R1 P1-2: invalid X/y/hyperparameters raise ValueError before degenerate/direct-WLS paths."""
    from factor_synthesis.qlib_adapter import QuantileElasticNet

    with pytest.raises(ValueError):
        QuantileElasticNet(**params).fit(X_in, y_in)


@pytest.mark.parametrize("positive", [False, True], ids=["unconstrained", "positive"])
def test_nere3335_r1_pure_ridge_quantile_matches_hand_solution(positive: bool) -> None:
    """NERE-3335 R1 P1-3: pure Ridge (alpha>0, l1_ratio=0) direct branch matches exact optimum 0.375."""
    from factor_synthesis.qlib_adapter import QuantileElasticNet

    X = np.array([[-1.0], [1.0]])
    y = X[:, 0].copy()
    model = QuantileElasticNet(alpha=1.0, l1_ratio=0.0, quantile=0.5, positive=positive).fit(X, y)
    objective = -model.score(X, y) + 0.5 * float(np.dot(model.coef_, model.coef_))
    np.testing.assert_allclose(model.coef_, [0.5], atol=1e-5, rtol=0.0)
    assert objective == pytest.approx(0.375, abs=1e-6)


@pytest.mark.parametrize(
    ("w0", "w1", "expected"),
    [
        ({"f1": 0.5, "f2": np.nan, "f3": 0.0}, {"f1": 0.0, "f2": np.nan, "f3": 0.5}, 0.0),
        ({"f1": np.nan, "f2": np.inf}, {"f1": np.nan, "f2": -np.inf}, 0.0),
        ({"f1": 0.5, "f2": np.inf}, {"f1": 0.5, "f2": 0.0}, 1.0),
        ({"f1": 0.0, "f2": np.nan}, {"f1": 0.0, "f2": -np.inf}, 0.0),
        ({"f1": 0.5, "f2": None}, {"f1": 0.5, "f2": "bad"}, 1.0),
    ],
    ids=["nan-disjoint", "all-nonfinite", "inf-ignored", "empty-union", "coerced-nonnumeric"],
)
def test_nere3549_jaccard_stability_excludes_nonfinite_weights(
    w0: dict[str, object], w1: dict[str, object], expected: float
) -> None:
    """NERE-3549 (#8): NaN/±inf/non-numeric weights are excluded from selected factor sets."""
    from factor_synthesis.diagnostics.stability_analyzer import compute_jaccard_stability

    mean_j, series_j = compute_jaccard_stability([pd.Series(w0), pd.Series(w1)], logging.getLogger(__name__))
    assert mean_j == pytest.approx(expected)
    assert series_j == [pytest.approx(expected)]


def test_nere3549_multicollinearity_diagnostics_excludes_nonfinite_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """NERE-3549 (#8): run_multicollinearity_diagnostics excludes NaN/±inf weights and fails closed on non-finite Jaccard."""
    import factor_synthesis.diagnostics as diag_mod

    rng = np.random.default_rng(3549)
    factor_df = pd.DataFrame(
        {"f1": rng.normal(size=40), "f2": rng.normal(size=40), "f3": rng.normal(size=40), "f4": rng.normal(size=40)}
    )
    cfg = {
        "multicollinearity_diagnostics": {
            "enabled": True,
            "jaccard_threshold": 0.5,
            "vif_threshold": 10.0,
            "condition_number_threshold": 30.0,
            "weight_cv_threshold": 2.0,
            "save_detailed_report": True,
        },
        "output_settings": {"weights_output_dir": str(tmp_path)},
        "synthesis_methods": {"lasso": {}},
    }
    w_rows = [
        pd.Series({"f1": 0.5, "f2": 0.4, "f3": np.nan, "f4": np.inf}),
        pd.Series({"f1": 0.5, "f2": 0.4, "f3": -np.inf, "f4": np.nan}),
    ]
    res = diag_mod.run_multicollinearity_diagnostics(
        w_rows, ["f1", "f2", "f3", "f4"], factor_df, cfg, logging.getLogger(__name__)
    )
    assert res["jaccard_mean"] == pytest.approx(1.0)
    assert set(res["vif_metrics"].keys()) == {"f1", "f2"}

    # Non-finite jaccard_mean must fail closed across diagnostics_passed, recommendations, and CSV report.
    for bad_j in (np.nan, np.inf):
        monkeypatch.setattr(diag_mod, "compute_jaccard_stability", lambda _rows, _log, v=bad_j: (v, []))
        bad_dir = tmp_path / f"bad_{'nan' if np.isnan(bad_j) else 'inf'}"
        bad_cfg = {**cfg, "output_settings": {"weights_output_dir": str(bad_dir)}}
        bad_res = diag_mod.run_multicollinearity_diagnostics(
            w_rows, ["f1", "f2", "f3", "f4"], factor_df, bad_cfg, logging.getLogger(__name__)
        )
        assert bad_res["diagnostics_passed"] is False
        assert any("Jaccard" in msg for msg in bad_res["issues_found"])
        assert any("Stability Selection" in rec for rec in bad_res["recommendations"])
        reports = list(bad_dir.glob("lasso_diagnostics_*.csv"))
        assert len(reports) == 1
        j_row = pd.read_csv(reports[0]).loc[lambda df: df["metric_type"] == "jaccard_stability"].iloc[0]
        assert bool(j_row["passed"]) is False


@pytest.mark.parametrize(
    "unselected_c",
    [
        [0.0, np.nan, 0.0],
        [0.0, np.inf, 0.0],
        [0.0, -np.inf, 0.0],
        [0.0, None, 0.0],
        [0.0, "bad", 0.0],
    ],
    ids=["C1-nan", "C1-pos-inf", "C1-neg-inf", "C1-none", "C1-nonnumeric"],
)
def test_nere3612_c1_nonfinite_weight_matches_zero_and_passes_diagnostics(
    unselected_c: list[object], tmp_path
) -> None:
    """NERE-3612 C1 (#23): explicit NaN/±inf/non-numeric weights never trigger fake switches or fail diagnostics."""
    import factor_synthesis.diagnostics as diag_mod
    from factor_synthesis.diagnostics.stability_analyzer import (
        compute_weight_variability,
        identify_unstable_factors,
    )

    logger = logging.getLogger(__name__)
    factor_names = ["A", "B", "C"]
    rows_test = [pd.Series({"A": 0.5, "B": 0.4, "C": c}) for c in unselected_c]
    rows_ctrl = [pd.Series({"A": 0.5, "B": 0.4, "C": 0.0}) for _ in unselected_c]

    cv_test, sw_test = compute_weight_variability(rows_test, factor_names, logger)
    cv_ctrl, sw_ctrl = compute_weight_variability(rows_ctrl, factor_names, logger)

    assert sw_test == sw_ctrl == {"A": 0, "B": 0, "C": 0}
    assert cv_test["A"] == pytest.approx(0.0)
    assert cv_test["B"] == pytest.approx(0.0)
    assert np.isnan(cv_test["C"]) and np.isnan(cv_ctrl["C"])
    assert identify_unstable_factors(cv_test, sw_test, 2.0, logger, n_windows=len(rows_test)) == []

    rng = np.random.default_rng(3612)
    factor_df = pd.DataFrame(
        {"A": rng.normal(size=40), "B": rng.normal(size=40), "C": rng.normal(size=40)}
    )
    cfg = {
        "multicollinearity_diagnostics": {
            "enabled": True,
            "jaccard_threshold": 0.5,
            "vif_threshold": 10.0,
            "condition_number_threshold": 30.0,
            "weight_cv_threshold": 2.0,
            "save_detailed_report": False,
        },
        "output_settings": {"weights_output_dir": str(tmp_path)},
        "synthesis_methods": {"lasso": {}},
    }
    res_test = diag_mod.run_multicollinearity_diagnostics(rows_test, factor_names, factor_df, cfg, logger)
    res_ctrl = diag_mod.run_multicollinearity_diagnostics(rows_ctrl, factor_names, factor_df, cfg, logger)
    assert res_test["diagnostics_passed"] is True
    assert res_ctrl["diagnostics_passed"] is True
    assert res_test["jaccard_mean"] == pytest.approx(1.0)
    assert res_test["zero_nonzero_switches"] == res_ctrl["zero_nonzero_switches"] == {"A": 0, "B": 0, "C": 0}
    assert np.isnan(res_test["weight_cv"]["C"])


@pytest.mark.parametrize(
    ("raw_series", "ctrl_series", "expected_cv", "expected_switches"),
    [
        ([0.5, np.nan, 0.5], [0.5, 0.0, 0.5], 0.0, 2),
        ([0.5, np.inf, 0.5], [0.5, 0.0, 0.5], 0.0, 2),
        ([0.5, -np.inf, 0.5], [0.5, 0.0, 0.5], 0.0, 2),
        ([0.5, np.nan, 1.5], [0.5, 0.0, 1.5], 0.5, 2),
        ([0.5, np.nan, 0.0], [0.5, 0.0, 0.0], 0.0, 1),
        ([0.5, "bad", 0.5], [0.5, 0.0, 0.5], 0.0, 2),
    ],
    ids=[
        "C2-mixed-nan-const",
        "C2-mixed-pos-inf",
        "C2-mixed-neg-inf",
        "C2-mixed-nan-varying",
        "C2-single-finite-nonzero",
        "C2-mixed-nonnumeric",
    ],
)
def test_nere3612_c2_mixed_finite_and_nonfinite_weights_match_zero_control(
    raw_series: list[object],
    ctrl_series: list[float],
    expected_cv: float,
    expected_switches: int,
) -> None:
    """NERE-3612 C2 (#23): nonzero_weights excludes NaN/±inf so CV and switches match 0-substituted control."""
    from factor_synthesis.diagnostics.stability_analyzer import (
        _selected_factor_index,
        compute_weight_variability,
    )

    logger = logging.getLogger(__name__)
    rows_raw = [pd.Series({"F": v}) for v in raw_series]
    rows_ctrl = [pd.Series({"F": v}) for v in ctrl_series]

    cv_raw, sw_raw = compute_weight_variability(rows_raw, ["F"], logger)
    cv_ctrl, sw_ctrl = compute_weight_variability(rows_ctrl, ["F"], logger)

    assert cv_raw["F"] == pytest.approx(expected_cv)
    assert cv_raw["F"] == pytest.approx(cv_ctrl["F"])
    assert sw_raw["F"] == sw_ctrl["F"] == expected_switches
    # Selection switches agree strictly with Jaccard's finite non-zero membership.
    selected_flags = [int("F" in _selected_factor_index(row)) for row in rows_raw]
    assert sw_raw["F"] == int(np.sum(np.abs(np.diff(selected_flags))))


@pytest.mark.parametrize(
    ("bad_val", "use_multiindex"),
    [
        (np.inf, False),
        (-np.inf, False),
        (np.inf, True),
        (-np.inf, True),
    ],
    ids=["C3-pos-inf-flat", "C3-neg-inf-flat", "C3-pos-inf-multiindex", "C3-neg-inf-multiindex"],
)
def test_nere3612_c3_vif_and_condition_filter_nonfinite_rows(
    bad_val: float, use_multiindex: bool, tmp_path
) -> None:
    """NERE-3612 C3-1 (#22): ±inf rows are dropped consistently across VIF, condition number, and correlation."""
    import factor_synthesis.diagnostics as diag_mod
    from factor_synthesis.diagnostics.multicollinearity_checker import (
        compute_factor_correlation_matrix,
        compute_vif_metrics,
    )

    logger = logging.getLogger(__name__)
    rng = np.random.default_rng(22)
    n = 30
    a_vals = rng.normal(size=n)
    b_vals = rng.normal(size=n)
    if use_multiindex:
        idx = pd.MultiIndex.from_product(
            [pd.date_range("2025-01-01", periods=6, freq="B"), [f"S{i}" for i in range(5)]],
            names=["date", "stock_code"],
        )
    else:
        idx = pd.RangeIndex(n)
    base_df = pd.DataFrame({"A": a_vals, "B": b_vals}, index=idx)
    dirty_df = base_df.copy()
    dirty_df.iloc[0, 0] = bad_val
    dirty_df.iloc[1, 1] = -bad_val
    clean_expected = base_df.iloc[2:]

    vif_dirty = compute_vif_metrics(dirty_df, ["A", "B"], 100, logger)
    vif_clean = compute_vif_metrics(clean_expected, ["A", "B"], 100, logger)
    cond_dirty = compute_condition_number(dirty_df, ["A", "B"], 100, logger)
    cond_clean = compute_condition_number(clean_expected, ["A", "B"], 100, logger)
    corr_dirty = compute_factor_correlation_matrix(dirty_df, ["A", "B"], logger)
    corr_clean = compute_factor_correlation_matrix(clean_expected, ["A", "B"], logger)

    assert set(vif_dirty) == {"A", "B"}
    assert all(np.isfinite(v) for v in vif_dirty.values())
    assert vif_dirty["A"] == pytest.approx(vif_clean["A"])
    assert vif_dirty["B"] == pytest.approx(vif_clean["B"])
    assert np.isfinite(cond_dirty) and cond_dirty == pytest.approx(cond_clean)
    pd.testing.assert_frame_equal(corr_dirty, corr_clean)

    cfg = {
        "multicollinearity_diagnostics": {
            "enabled": True,
            "jaccard_threshold": 0.5,
            "vif_threshold": 10.0,
            "condition_number_threshold": 30.0,
            "weight_cv_threshold": 2.0,
            "save_detailed_report": False,
        },
        "output_settings": {"weights_output_dir": str(tmp_path)},
        "synthesis_methods": {"lasso": {}},
    }
    w_rows = [pd.Series({"A": 0.5, "B": 0.4}), pd.Series({"A": 0.5, "B": 0.4})]
    res = diag_mod.run_multicollinearity_diagnostics(w_rows, ["A", "B"], dirty_df, cfg, logger)
    assert res["diagnostics_passed"] is True
    assert res["vif_metrics"]["A"] == pytest.approx(vif_clean["A"])
    assert res["condition_number"] == pytest.approx(cond_clean)


@pytest.mark.parametrize(
    "inject_nonfinite",
    [False, True],
    ids=["C3-collinear-pure", "C3-collinear-with-inf-row"],
)
def test_nere3612_c3_collinear_preserves_infinite_vif_and_fails_closed(
    inject_nonfinite: bool, tmp_path
) -> None:
    """NERE-3612 C3-2 (#22): exact linear collinearity still yields VIF=inf and cond=inf and fails diagnostics."""
    import factor_synthesis.diagnostics as diag_mod
    from factor_synthesis.diagnostics.multicollinearity_checker import compute_vif_metrics

    logger = logging.getLogger(__name__)
    a = np.linspace(-2.0, 2.0, 20)
    b = 2.5 * a - 1.0
    if inject_nonfinite:
        a = np.concatenate([[np.inf, -np.inf], a])
        b = np.concatenate([[1.0, 2.0], b])
    factor_df = pd.DataFrame({"A": a, "B": b})

    vif = compute_vif_metrics(factor_df, ["A", "B"], 100, logger)
    cond = compute_condition_number(factor_df, ["A", "B"], 100, logger)

    assert np.isinf(vif["A"]) and np.isinf(vif["B"])
    assert np.isinf(cond)

    cfg = {
        "multicollinearity_diagnostics": {
            "enabled": True,
            "jaccard_threshold": 0.5,
            "vif_threshold": 10.0,
            "condition_number_threshold": 30.0,
            "weight_cv_threshold": 2.0,
            "save_detailed_report": False,
        },
        "output_settings": {"weights_output_dir": str(tmp_path)},
        "synthesis_methods": {"lasso": {}},
    }
    w_rows = [pd.Series({"A": 0.5, "B": 0.4}), pd.Series({"A": 0.5, "B": 0.4})]
    res = diag_mod.run_multicollinearity_diagnostics(w_rows, ["A", "B"], factor_df, cfg, logger)
    assert res["diagnostics_passed"] is False
    assert any("VIF" in issue for issue in res["issues_found"])
    assert any("条件数" in issue for issue in res["issues_found"])


@pytest.mark.parametrize(
    "rows",
    [
        {"A": [np.inf, -np.inf], "B": [1.0, 2.0]},
        {"A": [np.inf, -np.inf, np.nan], "B": [1.0, 2.0, 3.0]},
        {"A": [1.0, 2.0], "B": [np.inf, -np.inf]},
        {"A": [np.nan, np.nan], "B": [1.0, 2.0]},
    ],
    ids=[
        "C3-empty-after-inf-A-pair",
        "C3-empty-after-inf-A-mixed",
        "C3-empty-after-inf-B",
        "C3-empty-after-nan-A",
    ],
)
def test_nere3612_c3_all_nonfinite_rows_preserve_insufficient_sample_contract(
    rows: dict[str, list[float]]
) -> None:
    """NERE-3612 C3-3 / R1 P1-1 (#22): zero finite rows fail diagnostics closed while keeping low-level contracts."""
    from factor_synthesis.diagnostics import run_multicollinearity_diagnostics
    from factor_synthesis.diagnostics.multicollinearity_checker import (
        compute_factor_correlation_matrix,
        compute_vif_metrics,
    )

    logger = logging.getLogger(__name__)
    factor_df = pd.DataFrame(rows)

    assert compute_vif_metrics(factor_df, ["A", "B"], 100, logger) == {}
    assert np.isnan(compute_condition_number(factor_df, ["A", "B"], 100, logger))
    assert compute_factor_correlation_matrix(factor_df, ["A", "B"], logger).empty

    weights = [pd.Series({"A": 0.5, "B": 0.4}) for _ in range(2)]
    config = {"multicollinearity_diagnostics": {"enabled": True, "save_detailed_report": False}}
    result = run_multicollinearity_diagnostics(weights, ["A", "B"], factor_df, config, logger)
    assert result["diagnostics_passed"] is False
    assert result["vif_metrics"] == {}
    assert np.isnan(result["condition_number"])
    assert any("样本不足" in issue for issue in result["issues_found"])

    # Fewer than two selected factors skip VIF/condition checks and do not fail on sample filtering.
    single_weights = [pd.Series({"A": 0.5, "B": 0.0}) for _ in range(2)]
    single_res = run_multicollinearity_diagnostics(single_weights, ["A", "B"], factor_df, config, logger)
    assert single_res["diagnostics_passed"] is True
    assert single_res["issues_found"] == []



@pytest.mark.parametrize("rank", [False, True])
@pytest.mark.parametrize("demean", [False, True])
@pytest.mark.parametrize("standardize", [False, True])
def test_target_switches_and_prefix(rank, demean, standardize):
    from factor_synthesis.pipeline.preprocessing import (
        apply_target_cs_preprocessing, _apply_target_cs_preprocessing_fallback,
    )

    index = pd.MultiIndex.from_product([pd.date_range("2026-01-05", periods=2), list("ABC")],
                                       names=["date", "stock_code"])
    y = pd.Series([4., 1., 2., -100., 100., 0.], index=index, name="target")
    flags = (demean, rank, standardize)
    actual = apply_target_cs_preprocessing(y, *flags)
    fallback = _apply_target_cs_preprocessing_fallback(y, *flags, 1e-8, None)
    pd.testing.assert_series_equal(actual, fallback)
    pd.testing.assert_series_equal(actual.iloc[:3], apply_target_cs_preprocessing(y.iloc[:3], *flags))
    expected = np.array([1., 1/3, 2/3]) if rank else y.iloc[:3].to_numpy()
    if demean:
        expected = expected - expected.mean()
    if standardize:
        expected = expected / expected.std(ddof=1)
    np.testing.assert_allclose(actual.iloc[:3], expected, atol=1e-14)


@pytest.mark.parametrize("icir,default", [(False, 0.1), (True, 0.5)])
def test_blend_scale_defaults(icir, default):
    index = pd.MultiIndex.from_product([pd.date_range("2026-01-05", periods=4), range(12)],
                                       names=["date", "stock_code"])
    rng = np.random.default_rng(3888)
    y, ml, prior = [pd.Series(rng.normal(size=len(index)), index=index) for _ in range(3)]

    def ratio(scale):
        cfg = DynamicBlendConfig(min_samples=2, use_icir=icir, smoothing_scale=scale)
        return compute_dynamic_blend_ratio(ml, prior, y, cfg).blend_ratio

    assert ratio(None) == ratio(default)
    assert abs(ratio(0.01) - ratio(100.0)) > 0.1
