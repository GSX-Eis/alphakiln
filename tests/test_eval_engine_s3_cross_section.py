"""Frozen counterexamples and Alphalens parity for the cross-sectional layer."""

from dataclasses import asdict
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy.stats import pearsonr

from backtest_and_analysis.evaluation.calibration import evaluate_interval_usability
from backtest_and_analysis.evaluation.cross_section import bartlett_hac, evaluate_cross_section
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.types import HACInterval, ReturnMode
from reference.alphalens_ref import performance as ref
from reference.alphalens_ref.utils import quantize_factor

TOL = {"abs": 1e-12, "rel": 0}
ARRAY_TOL = {"atol": 1e-12, "rtol": 0}


def _panel(factor: npt.ArrayLike, returns: npt.ArrayLike, **horizons: npt.ArrayLike) -> EvaluationPanel:
    factor = np.asarray(factor)
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-02", periods=factor.shape[0]), range(factor.shape[1])],
        names=["date", "asset"],
    )
    return EvaluationPanel.from_long(pd.DataFrame(
        {"factor": factor.ravel(), "1D": np.ravel(returns),
         **{key: np.ravel(value) for key, value in horizons.items()}},
        index=index,
    ))


def test_pairwise_ranks_and_horizon_independence() -> None:
    factor = [[1, 1, 3, 4], [2, 2, 2, 2], [np.nan] * 4, [1, 2, 3, 4], [1, 2, 3, 4]]
    returns = [[.02, .01, .03, .04], [.01, .02, .03, .04],
               [np.nan] * 4, [.01, np.nan, .03, .04], [2, np.nan, 1, 3]]
    long = [[.05, .10, .15, .20]] * 5
    short_ic = [.9486832980505138, np.nan, np.nan, 1, .5]
    short_returns = [[.015, .035], [np.nan, np.nan], [np.nan, np.nan], [.01, .035], [2, 2]]
    complete = evaluate_cross_section(_panel(factor, returns, **{"5D": long}), hac_lag=1, n_quantiles=2)
    missing = evaluate_cross_section(
        _panel(factor, returns, **{"5D": [[np.nan] * 4] + long[1:]}), hac_lag=1, n_quantiles=2,
    )
    np.testing.assert_array_equal(complete.quantiles.labels, missing.quantiles.labels)
    assert complete.quantile_reasons.tolist() == [
        None, "unable_to_form_quantiles", "unable_to_form_quantiles", None, None,
    ]
    for result in (complete, missing):
        short = result.horizons["1D"]
        np.testing.assert_allclose(short.ic.values, short_ic, **ARRAY_TOL)
        assert short.ic.counts.tolist() == [4, 4, 0, 3, 3]
        assert short.ic.reasons.tolist() == [None, "constant_factor", "insufficient_cross_section", None, None]
        np.testing.assert_allclose(short.bucket_returns, short_returns, **ARRAY_TOL)
        assert short.bucket_counts.tolist() == [[2, 2], [0, 0], [0, 0], [1, 2], [1, 2]]
        valid_ic = pd.Series(short_ic).dropna()
        assert short.ic_summary.mean == pytest.approx(valid_ic.mean(), **TOL)
        assert short.ic_summary.median == pytest.approx(valid_ic.median(), **TOL)
        assert short.ic_summary.sample_std == pytest.approx(valid_ic.std(), **TOL)
        assert short.ic_summary.icir == pytest.approx(valid_ic.mean() / valid_ic.std(), **TOL)
    assert np.isfinite(complete.horizons["5D"].ic.values[0])
    assert np.isnan(missing.horizons["5D"].ic.values[0])
    assert missing.horizons["5D"].bucket_counts[0].tolist() == [0, 0]


def test_ic_thresholds_single_valid_and_zero_variance() -> None:
    panel = _panel([[1, 2], [1, 2]], [[.01, .02], [.01, np.nan]])
    daily = evaluate_cross_section(panel, hac_lag=3).horizons["1D"]
    assert daily.ic_summary.n_valid == 1
    assert daily.ic_summary.mean == daily.ic_summary.median == pytest.approx(1, **TOL)
    assert daily.ic_summary.positive_fraction == 1
    assert np.isnan(daily.ic_summary.sample_std) and np.isnan(daily.ic_summary.icir)
    assert daily.ic_summary.reason == daily.hac.reason == "insufficient_valid_cross_sections"
    assert daily.ic.reasons.tolist() == [None, "insufficient_cross_section"]

    bar = evaluate_cross_section(panel, hac_lag=0, frequency="bar").horizons["1D"]
    assert bar.ic_summary.n_valid == 0
    assert np.isnan(bar.ic_summary.positive_fraction)
    assert bar.ic_summary.reason == "no_valid_cross_sections"
    assert bar.ic.reasons.tolist() == ["insufficient_cross_section"] * 2
    override = evaluate_cross_section(panel, hac_lag=0, frequency="bar", min_samples=2)
    np.testing.assert_array_equal(override.horizons["1D"].ic.values, daily.ic.values)

    # Perfect correlations from differently sized rows must not create a spurious ICIR.
    flat = _panel([[1, 2, 3, 4, 5, 6]] * 2, [[1, 2, np.nan, np.nan, np.nan, np.nan], [1, 2, 3, 4, 5, 6]])
    repeated = evaluate_cross_section(flat, hac_lag=0).horizons["1D"]
    assert repeated.ic_summary.n_valid == 2
    assert repeated.ic_summary.sample_std == 0
    assert np.isnan(repeated.ic_summary.icir)
    assert repeated.ic_summary.reason == "zero_ic_std"
    assert repeated.hac.reason == "degenerate_hac_variance"


@pytest.mark.parametrize("sign", [-1, 1])
def test_two_pair_pearson_returns_exact_signed_units(sign: int) -> None:
    panel = _panel([[.1, .2], [.1, .2]], sign * np.array([[.2, .5], [.1, .2]]))
    result = evaluate_cross_section(panel, hac_lag=0, ic_method="pearson").horizons["1D"]
    np.testing.assert_array_equal(result.ic.values, [sign, sign])
    assert result.ic_summary.reason == "zero_ic_std"
    assert result.hac.reason == "degenerate_hac_variance"


@pytest.mark.parametrize("sign", [-1, 1])
def test_pearson_linear_rescalings_produce_zero_ic_variance(sign: int) -> None:
    factor = np.array([0., 1., 4.])
    panel = _panel([factor, factor], sign * factor * np.array([[1], [3]]) / 128)
    result = evaluate_cross_section(panel, hac_lag=0, ic_method="pearson").horizons["1D"]
    np.testing.assert_array_equal(result.ic.values, [sign, sign])
    assert result.ic_summary.sample_std == 0
    assert np.isnan(result.ic_summary.icir)
    assert result.ic_summary.reason == "zero_ic_std"
    assert result.hac.reason == "degenerate_hac_variance"


@pytest.mark.parametrize("sign", [-1, 1])
def test_pearson_retains_a_representable_gap_from_unit_correlation(sign: int) -> None:
    factor = np.array([-1., 0., 1.])
    perturbed = factor + 2.0**-26 * np.array([1, -2, 1])
    panel = _panel([factor, factor], sign * np.array([factor, perturbed]))
    result = evaluate_cross_section(panel, hac_lag=0, ic_method="pearson").horizons["1D"]
    # Orthogonal perturbation gives |r| = (1 + 3 * 2**-52)**(-1/2).
    np.testing.assert_array_equal(result.ic.values, [sign, sign * (1 - 3 * 2.0**-53)])
    assert result.ic_summary.sample_std > 0


@pytest.mark.parametrize("reverse", [False, True], ids=["original", "reversed"])
def test_pearson_zero_and_tiny_positive_ic_survive_asset_reordering(reverse: bool) -> None:
    factor = np.array([0, 0, 0, 0, 1])
    returns = np.array([0., 4., 4., 4., 3.]) / 128
    tiny_positive = returns.copy()
    tiny_positive[-1] = np.nextafter(returns[-1], np.inf)
    asset_order = slice(None, None, -1 if reverse else 1)
    result = evaluate_cross_section(
        _panel([factor[asset_order]], [returns[asset_order]]), hac_lag=0, ic_method="pearson",
    ).horizons["1D"]
    assert result.ic.values[0] == 0
    assert result.ic_summary.positive_fraction == 0
    result = evaluate_cross_section(
        _panel([factor[asset_order]], [tiny_positive[asset_order]]), hac_lag=0, ic_method="pearson",
    ).horizons["1D"]
    # The exact covariance numerator is 4 * delta, and the norm product is
    # very close to the unperturbed value sqrt(4 * 60) / 128.
    delta = tiny_positive[-1] - returns[-1]
    expected = 4 * delta * 128 / np.sqrt(4 * 60)
    assert result.ic.values[0] == pytest.approx(expected, rel=1e-14, abs=0)
    assert result.ic_summary.positive_fraction == 1


def test_pearson_zero_with_cancelling_binary_float_products() -> None:
    rng = np.random.default_rng(821)
    factor_groups = rng.normal(size=(8, 8))
    shocks = rng.normal(size=(8, 8))
    # Each factor value sees opposite returns. Both the return sum and
    # the sum of cross products are exactly zero for every asset order.
    factor = np.column_stack((factor_groups, factor_groups))
    returns = np.column_stack((shocks, -shocks))
    shuffled = np.argsort(rng.random(factor.shape), axis=1)
    panel = _panel(
        np.take_along_axis(factor, shuffled, axis=1),
        np.take_along_axis(returns, shuffled, axis=1),
    )
    result = evaluate_cross_section(panel, hac_lag=0, ic_method="pearson").horizons["1D"]
    np.testing.assert_array_equal(result.ic.values, np.zeros(len(factor)))
    assert result.ic_summary.positive_fraction == 0


def test_time_weighted_buckets_and_simultaneously_paired_spread() -> None:
    # Both buckets are assigned on every row. Exit-label availability varies afterward.
    panel = _panel(
        [list(range(1, 21))] * 3,
        [[0, 0] + [np.nan] * 8 + [.02] + [np.nan] * 9,
         [.06] * 10 + [.12] + [np.nan] * 9,
         [np.nan] * 10 + [.50] + [np.nan] * 9],
    )
    result = evaluate_cross_section(panel, hac_lag=0, n_quantiles=2).horizons["1D"]
    np.testing.assert_allclose(result.bucket_returns, [[0, .02], [.06, .12], [np.nan, .50]], **ARRAY_TOL)
    assert result.bucket_counts.tolist() == [[2, 1], [10, 1], [0, 1]]
    low = result.bucket_summary[1]
    assert (low.mean, low.standard_error, low.n_times) == pytest.approx((.03, .03, 2), **TOL)
    assert np.average(result.bucket_returns[:2, 0], weights=result.bucket_counts[:2, 0]) == pytest.approx(.05)
    np.testing.assert_allclose(result.spread, [.02, .06, np.nan], **ARRAY_TOL)
    spread = result.spread_summary
    assert (spread.mean, spread.standard_error, spread.n_times) == pytest.approx((.04, .02, 2), **TOL)


@pytest.mark.parametrize("return_mode", ["raw", "cross_section_excess"])
def test_bucket_mode_and_common_shift(return_mode: ReturnMode) -> None:
    factor = [[1, 2, 3, 4]]
    returns = np.array([[.01, .03, .05, .07]])
    kwargs = {"hac_lag": 0, "n_quantiles": 2, "return_mode": return_mode}
    original = evaluate_cross_section(_panel(factor, returns), **kwargs)
    shifted = evaluate_cross_section(_panel(factor, returns + .125), **kwargs)
    assert original.return_mode == shifted.return_mode == return_mode
    expected = np.array([[.02, .06] if return_mode == "raw" else [-.02, .02]])
    np.testing.assert_allclose(original.horizons["1D"].bucket_returns, expected, **ARRAY_TOL)
    delta = .125 if return_mode == "raw" else 0
    np.testing.assert_allclose(shifted.horizons["1D"].bucket_returns, expected + delta, **ARRAY_TOL)


def test_bucket_and_spread_missing_states_and_fixed_extreme_buckets() -> None:
    panel = _panel([[1, 1, 3, 4], [1, 1, 3, 4]], [[.01, .02, np.nan, np.nan], [np.nan, np.nan, .04, .05]])
    result = evaluate_cross_section(panel, hac_lag=0, n_quantiles=4)
    horizon = result.horizons["1D"]
    assert result.quantiles.n_bins.tolist() == [3, 3]
    assert horizon.bucket_summary[4].reason == "empty_bucket"
    assert horizon.bucket_summary[4].n_times == 0
    assert np.isnan(horizon.bucket_summary[4].mean)
    assert horizon.bucket_summary[1].reason == "insufficient_time_points"
    assert horizon.bucket_summary[1].n_times == 1
    assert np.isnan(horizon.bucket_summary[1].standard_error)
    assert horizon.spread_summary.reason == "no_paired_bucket_returns"
    assert horizon.spread_summary.n_times == 0

    # Selecting existing buckets still requires both to be present at the same time.
    custom = evaluate_cross_section(panel, hac_lag=0, n_quantiles=4, high_quantile=3)
    assert custom.horizons["1D"].spread_summary.reason == "no_paired_bucket_returns"
    paired = evaluate_cross_section(
        _panel([[1, 2, 3, 4]], [[.01, .03, .05, .07]]), hac_lag=0, n_quantiles=2,
    ).horizons["1D"].spread_summary
    assert paired.n_times == 1 and paired.mean == pytest.approx(.04, **TOL)
    assert paired.reason == "insufficient_time_points" and np.isnan(paired.standard_error)

    one_bin = evaluate_cross_section(_panel([[1, 1, 2]], [[.01, .02, .03]]), hac_lag=0, n_quantiles=2)
    assert one_bin.quantiles.n_bins.tolist() == [1]
    assert one_bin.quantile_reasons.tolist() == ["unable_to_form_quantiles"]
    assert one_bin.horizons["1D"].bucket_counts.tolist() == [[0, 0]]


def test_bartlett_hac_preserves_missing_grid_slots() -> None:
    ic = np.array([.5, np.nan, -.5, .5, -.5])
    grid = bartlett_hac(ic, lag=1)
    compacted = bartlett_hac(ic[np.isfinite(ic)], lag=1)
    assert grid.n_valid == compacted.n_valid == 4
    assert grid.grid_size == 5 and grid.pair_counts.tolist() == [2]
    assert compacted.grid_size == 4 and compacted.pair_counts.tolist() == [3]
    assert grid.variance == .03125
    assert compacted.variance == .015625
    half_width = NormalDist().inv_cdf(.975) * np.sqrt(.03125)
    assert (grid.lower, grid.upper) == pytest.approx((-half_width, half_width), **TOL)

    # An entirely absent observation time is still part of the explicit panel grid.
    factor = [[1, 2, 3]] * 5
    returns = [[2, 1, 3], [np.nan] * 3, [2, 3, 1], [2, 1, 3], [2, 3, 1]]
    unfiltered = _panel(factor, returns)
    observed = unfiltered.to_long().drop(index=unfiltered.datetimes[1], level="date")
    panel = EvaluationPanel.from_long(observed, datetimes=unfiltered.datetimes)
    result = evaluate_cross_section(panel, hac_lag=1).horizons["1D"]
    np.testing.assert_allclose(result.ic.values, ic, **ARRAY_TOL)
    assert result.hac.pair_counts.tolist() == [2]
    assert result.hac.variance == pytest.approx(grid.variance, **TOL)


def test_five_step_overlap_bartlett_attenuation() -> None:
    # Opposite impulses nine steps apart yield two isolated signed five-step runs.
    # The centered lag products sum to twice the population autocovariances.
    ic = np.convolve([1] + [0] * 8 + [-1], np.ones(5))
    products = [np.dot(ic, ic)] + [np.dot(ic[k:], ic[:-k]) for k in range(1, 5)]
    assert products == [10, 8, 6, 4, 2]
    assert (products[0] + 2 * sum(products[1:])) / 2 == 25
    interval = bartlett_hac(ic, lag=4)
    assert interval.pair_counts.tolist() == [13, 12, 11, 10]
    assert interval.variance * ic.size**2 / 2 == pytest.approx(17, **TOL)


@pytest.mark.parametrize(
    "ic, lag, reason, counts",
    [
        ([np.nan, .3], 2, "insufficient_valid_cross_sections", [0, 0]),
        ([1, -1], 3, "insufficient_hac_grid", [1, 0, 0]),
        ([.3, .3, .3], 1, "degenerate_hac_variance", [2]),
    ],
)
def test_hac_missing_reason_precedence(ic: list[float], lag: int, reason: str, counts: list[int]) -> None:
    interval = bartlett_hac(ic, lag=lag)
    assert interval.reason == reason
    assert interval.pair_counts.tolist() == counts
    assert np.isnan([interval.variance, interval.lower, interval.upper]).all()


def test_directional_accuracy_always_long() -> None:
    result = evaluate_cross_section(
        _panel([[1] * 5], [[.01, .02, .03, .04, -.01]]), hac_lag=0,
    ).horizons["1D"]
    accuracy = result.direction
    assert (accuracy.hits, accuracy.denominator, accuracy.up_count) == (4, 5, 4)
    assert (accuracy.accuracy, accuracy.up_baseline, accuracy.lift) == pytest.approx((.80, .80, 0), **TOL)
    assert result.direction_by_bucket[1].reason == "no_directional_samples"


def test_direction_is_time_weighted_with_matching_denominators_by_bucket() -> None:
    panel = _panel(
        [[-2, -1, 0, 1, 2, np.nan], [-2, -1, 0, 1, 2, np.nan], [0] * 6],
        [[.01, .01, .01, 0, -.01, .01], [0, np.nan, .01, np.nan, 0, .01], [.01] * 6],
    )
    result = evaluate_cross_section(panel, hac_lag=0, n_quantiles=2, direction=-1).horizons["1D"]
    accuracy = result.direction
    assert (accuracy.hits, accuracy.denominator, accuracy.up_count) == (3, 6, 2)
    assert (accuracy.accuracy, accuracy.up_baseline, accuracy.lift) == pytest.approx((.375, .25, .125), **TOL)
    low, high = result.direction_by_bucket.values()
    assert (low.hits, low.denominator, low.up_count) == (2, 3, 2)
    assert (low.accuracy, low.up_baseline, low.lift) == pytest.approx((.5, .5, 0), **TOL)
    assert (high.hits, high.denominator, high.up_count) == (1, 3, 0)
    assert (high.accuracy, high.up_baseline, high.lift) == pytest.approx((.25, 0, .25), **TOL)


def test_signal_validity_and_return_mask_remain_independent() -> None:
    panel = _panel([[1, 2, 3, 4, 5]] * 2, [[.1, .2, .3, .4, .5]] * 2)
    panel.valid["1D"][0, 4] = False
    signal_valid = np.ones(panel.factor.shape, dtype=bool)
    signal_valid[:, 0] = False
    result = evaluate_cross_section(
        panel, hac_lag=0, n_quantiles=2, return_mode="cross_section_excess", signal_valid=signal_valid,
    )
    horizon = result.horizons["1D"]
    assert result.quantiles.labels.tolist() == [[0, 1, 1, 2, 2]] * 2
    assert horizon.ic.counts.tolist() == [3, 4]
    assert horizon.bucket_counts.tolist() == [[2, 1], [2, 2]]
    np.testing.assert_allclose(horizon.bucket_returns, [[-.05, .10], [-.10, .10]], **ARRAY_TOL)
    assert result.turnover[1].tolist() == [0, 0]


@pytest.mark.parametrize("period", [1, 2])
def test_synthetic_panel_matches_alphalens_reference(period: int) -> None:
    dates = pd.bdate_range("2024-01-02", periods=8, name="date")
    assets = pd.Index(list("ABCDEFGH"), name="asset")
    index = pd.MultiIndex.from_product([dates, assets])
    rng = np.random.default_rng(791)
    data = pd.DataFrame({"factor": rng.integers(0, 30, size=len(index)),
                         "1D": rng.normal(0, .02, size=len(index))}, index=index)
    # Changing universes exercise rank-then-match and turnover's current-set denominator.
    data = data.drop([(dates[1], "A"), (dates[2], "H"), (dates[4], "B")])
    # Keep an empty signal date to exercise period shifts along the frozen grid.
    data = data.drop(index=dates[3], level="date")
    data["factor_quantile"] = quantize_factor(data, quantiles=3)
    panel = EvaluationPanel.from_long(data[["factor", "1D"]], datetimes=dates)
    for mode in ("raw", "cross_section_excess"):
        result = evaluate_cross_section(
            panel, n_quantiles=3, hac_lag=2, return_mode=mode, diagnostic_period=period,
        )
        horizon = result.horizons["1D"]
        expected_ic = ref.factor_information_coefficient(data)["1D"].reindex(dates)
        np.testing.assert_allclose(horizon.ic.values, expected_ic, **ARRAY_TOL)
        assert horizon.ic_summary.positive_fraction == (expected_ic.dropna() > 0).mean()

        demeaned = mode == "cross_section_excess"
        means, _ = ref.mean_return_by_quantile(data, by_date=True, demeaned=demeaned)
        means = means["1D"].unstack("factor_quantile").reindex(dates)
        np.testing.assert_allclose(horizon.bucket_returns, means, **ARRAY_TOL)
        summary, errors = ref.mean_return_by_quantile(data, by_date=False, demeaned=demeaned)
        for q, bucket in horizon.bucket_summary.items():
            assert bucket.mean == pytest.approx(summary.loc[q, "1D"], **TOL)
            assert bucket.standard_error == pytest.approx(errors.loc[q, "1D"], **TOL)

        autocorrelation = ref.factor_rank_autocorrelation(data, period).reindex(dates)
        np.testing.assert_allclose(result.rank_autocorrelation, autocorrelation, **ARRAY_TOL)
        for q in range(1, 4):
            turnover = ref.quantile_turnover(data["factor_quantile"], q, period).reindex(dates)
            np.testing.assert_allclose(result.turnover[:, q - 1], turnover, **ARRAY_TOL)

    pearson = evaluate_cross_section(panel, hac_lag=0, ic_method="pearson")
    expected = data.groupby(level="date").apply(lambda row: pearsonr(row["factor"], row["1D"]).statistic)
    np.testing.assert_allclose(pearson.horizons["1D"].ic.values, expected.reindex(dates), **ARRAY_TOL)


def test_empty_panel_and_input_validation() -> None:
    panel = _panel([[1, 2]], [[.1, .2]])
    empty = EvaluationPanel.from_long(panel.to_long().iloc[:0])
    result = evaluate_cross_section(empty, hac_lag=0, n_quantiles=2)
    assert result.rank_autocorrelation.size == result.turnover.size == 0
    assert result.horizons["1D"].ic_summary.reason == "no_valid_cross_sections"
    assert result.horizons["1D"].direction.reason == "no_directional_samples"
    with pytest.raises(ValueError, match="signal grid"):
        bartlett_hac([[1, -1]], lag=0)
    with pytest.raises(ValueError, match="lag"):
        bartlett_hac([1, -1], lag=-1)
    with pytest.raises(ValueError, match="alpha"):
        bartlett_hac([1, -1], lag=0, alpha=1)
    with pytest.raises(ValueError, match="quantile"):
        evaluate_cross_section(panel, hac_lag=0, low_quantile=2, high_quantile=1)
    with pytest.raises(ValueError, match="chronological"):
        unordered = _panel([[1, 2]] * 2, [[.1, .2]] * 2)
        evaluate_cross_section(
            EvaluationPanel.from_long(unordered.to_long(), datetimes=unordered.datetimes[::-1]), hac_lag=0,
        )
    for bad_flag in (1, 0, "true", "yes", None, np.bool_(True)):
        with pytest.raises(ValueError, match="resolve_calibration"):
            evaluate_cross_section(panel, hac_lag=0, resolve_calibration=bad_flag)  # type: ignore[arg-type]


def _synthetic_cs_panel(
    n_times: int, n_assets: int, *, seed: int = 2064, horizons: tuple[object, ...] = ("1D",),
) -> EvaluationPanel:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n_times)
    assets = pd.Index([f"A{i:02d}" for i in range(n_assets)], name="asset")
    index = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
    data: dict[str, npt.NDArray[np.float64]] = {"factor": rng.standard_normal(n_times * n_assets)}
    for key in horizons:
        data[str(key)] = rng.standard_normal(n_times * n_assets) * 0.01
    frame = pd.DataFrame(data, index=index)
    if horizons != tuple(str(h) for h in horizons):
        frame = frame.rename(columns={str(h): h for h in horizons})
    return EvaluationPanel.from_long(frame)


def _assert_hac_equal(left: HACInterval, right: HACInterval) -> None:
    left_dict, right_dict = asdict(left), asdict(right)
    np.testing.assert_array_equal(left_dict.pop("pair_counts"), right_dict.pop("pair_counts"))
    assert left_dict == right_dict


@pytest.mark.parametrize(
    "n_times, scenario, hac_lag, expected_status, expect_evidence",
    [
        (512, "generalized_ar_heteroskedastic", "auto", "uncalibrated", False),
        (4096, "generalized_empirical", "auto", "uncalibrated", False),
        (512, "independent_null", 0, "calibrated_pass", True),
    ],
    ids=["adaptive_s5", "adaptive_large_sample", "fixed_lag_registered"],
)
def test_resolve_calibration_default_false_preserves_existing_outputs(
    n_times: int, scenario: str, hac_lag: int | str, expected_status: str, expect_evidence: bool,
) -> None:
    panel = _synthetic_cs_panel(n_times, 32, seed=101 + n_times)
    omitted = evaluate_cross_section(panel, hac_lag=hac_lag, calibration_scenario=scenario)
    explicit = evaluate_cross_section(
        panel, hac_lag=hac_lag, calibration_scenario=scenario, resolve_calibration=False,
    )
    for result in (omitted, explicit):
        rh = result.horizons["1D"]
        assert rh.interval_usability is None
        assert rh.hac.calibration_status == expected_status
        assert (rh.hac.calibration_evidence is not None) is expect_evidence
    _assert_hac_equal(omitted.horizons["1D"].hac, explicit.horizons["1D"].hac)


@pytest.mark.parametrize(
    "n_times, scenario, hac_lag, ic_method, horizon_key, expected_status, expected_verified",
    [
        (512, "generalized_ar_heteroskedastic", "auto", "spearman", "1D", "calibrated_pass", 1),
        (512, "generalized_ar_heteroskedastic", "auto", "spearman", "5d", "calibrated_pass", 5),
        (4096, "generalized_empirical", "auto", "spearman", "1D", "calibrated_pass", 1),
        (64, "generalized_ar_heteroskedastic", "auto", "spearman", "1D", "uncalibrated", None),
        (512, "generalized_ar_heteroskedastic", "auto", "pearson", "1D", "uncalibrated", None),
        (512, "independent_null", 0, "spearman", "1D", "calibrated_pass", 1),
    ],
    ids=[
        "s5_1d_pass",
        "s5_5d_pass",
        "large_sample_1d_pass",
        "too_short_uncalibrated",
        "pearson_uncalibrated",
        "fixed_lag_pass",
    ],
)
def test_resolve_calibration_true_matches_manual_usability_and_is_idempotent(
    n_times: int,
    scenario: str,
    hac_lag: int | str,
    ic_method: str,
    horizon_key: str,
    expected_status: str,
    expected_verified: int | None,
) -> None:
    panel = _synthetic_cs_panel(n_times, 32, seed=202 + n_times, horizons=(horizon_key,))
    baseline = evaluate_cross_section(
        panel, hac_lag=hac_lag, ic_method=ic_method, calibration_scenario=scenario,  # type: ignore[arg-type]
    ).horizons[horizon_key]
    resolved = evaluate_cross_section(
        panel,
        hac_lag=hac_lag,
        ic_method=ic_method,  # type: ignore[arg-type]
        calibration_scenario=scenario,
        resolve_calibration=True,
    ).horizons[horizon_key]

    steps = int(horizon_key[:-1])
    manual = evaluate_interval_usability(
        baseline.hac,
        point_estimate=baseline.ic_summary.mean,
        point_reason=baseline.ic_summary.reason,
        horizon=steps,
        cross_section_sizes=baseline.ic.counts,
        ic_method=ic_method,  # type: ignore[arg-type]
    )
    assert resolved.interval_usability == manual
    assert resolved.interval_usability.calibration_status == expected_status
    assert resolved.interval_usability.verified_horizon == expected_verified
    assert resolved.hac.calibration_status == resolved.interval_usability.calibration_status
    assert resolved.hac.calibration_evidence == resolved.interval_usability.calibration_evidence
    if expected_status == "uncalibrated":
        assert resolved.interval_usability.calibration_mismatch_reasons
    rechecked = evaluate_interval_usability(
        resolved.hac,
        point_estimate=resolved.ic_summary.mean,
        point_reason=resolved.ic_summary.reason,
        horizon=steps,
        cross_section_sizes=resolved.ic.counts,
        ic_method=ic_method,  # type: ignore[arg-type]
    )
    assert rechecked == resolved.interval_usability


@pytest.mark.parametrize(
    "frequency, horizon_key, hac_lag, hac_min_lag, scenario, n_times, n_assets, expected_status",
    [
        ("daily", "custom", 0, None, "generalized_ar_heteroskedastic", 32, 8, "uncalibrated"),
        ("daily", "custom", 0, None, "independent_null", 512, 32, "calibrated_pass"),
        ("daily", "0D", 0, None, "generalized_ar_heteroskedastic", 32, 8, "uncalibrated"),
        ("bar", "1D", 0, None, "generalized_ar_heteroskedastic", 32, 8, "uncalibrated"),
        ("daily", "custom", "auto", {"custom": 2}, "generalized_ar_heteroskedastic", 32, 8, "uncalibrated"),
    ],
    ids=[
        "daily_custom_fixed",
        "daily_custom_fixed_registered",
        "daily_zero_fixed",
        "bar_str_fixed",
        "daily_custom_adaptive",
    ],
)
def test_resolve_calibration_non_positive_or_custom_horizon_passes_none(
    frequency: str,
    horizon_key: str,
    hac_lag: int | str,
    hac_min_lag: dict[str, int] | None,
    scenario: str,
    n_times: int,
    n_assets: int,
    expected_status: str,
) -> None:
    panel = _synthetic_cs_panel(n_times, n_assets, seed=303, horizons=(horizon_key,))
    baseline = evaluate_cross_section(
        panel,
        frequency=frequency,  # type: ignore[arg-type]
        hac_lag=hac_lag,
        hac_min_lag=hac_min_lag,
        calibration_scenario=scenario,
    ).horizons[horizon_key]
    resolved = evaluate_cross_section(
        panel,
        frequency=frequency,  # type: ignore[arg-type]
        hac_lag=hac_lag,
        hac_min_lag=hac_min_lag,
        calibration_scenario=scenario,
        resolve_calibration=True,
    ).horizons[horizon_key]
    manual = evaluate_interval_usability(
        baseline.hac,
        point_estimate=baseline.ic_summary.mean,
        point_reason=baseline.ic_summary.reason,
        horizon=None,
        cross_section_sizes=baseline.ic.counts,
        ic_method="spearman",
    )
    assert resolved.interval_usability == manual
    assert resolved.interval_usability.calibration_status == expected_status
    assert resolved.interval_usability.verified_horizon is None
    assert resolved.hac.calibration_status == resolved.interval_usability.calibration_status


def test_resolve_calibration_prefix_invariance_i1() -> None:
    """I1 (C7-I1): Future tampering never perturbs t <= T1 statistics or prefix interval_usability."""
    t_prefix, t_total, n_assets = 512, 560, 32
    panel = _synthetic_cs_panel(t_total, n_assets, seed=404, horizons=("1D",))
    tf = panel.factor.copy()
    tr = panel.returns["1D"].copy()
    tf[t_prefix:] = 1e6
    tr[t_prefix:] = np.nan
    tampered = EvaluationPanel(
        panel.datetimes,
        panel.assets,
        tf,
        {"1D": tr},
        {"1D": panel.valid["1D"] & np.isfinite(tf) & np.isfinite(tr)},
        panel._index,
        panel._columns,
    )

    def _slice_prefix(src: EvaluationPanel) -> EvaluationPanel:
        return EvaluationPanel(
            src.datetimes[:t_prefix],
            src.assets,
            src.factor[:t_prefix],
            {"1D": src.returns["1D"][:t_prefix]},
            {"1D": src.valid["1D"][:t_prefix]},
            src._index[: t_prefix * n_assets],
            src._columns,
        )

    tampered_full = evaluate_cross_section(
        tampered, calibration_scenario="generalized_ar_heteroskedastic", resolve_calibration=True,
    ).horizons["1D"]
    prefix_from_base = evaluate_cross_section(
        _slice_prefix(panel), calibration_scenario="generalized_ar_heteroskedastic", resolve_calibration=True,
    ).horizons["1D"]
    prefix_from_tampered = evaluate_cross_section(
        _slice_prefix(tampered), calibration_scenario="generalized_ar_heteroskedastic", resolve_calibration=True,
    ).horizons["1D"]

    sl = slice(None, t_prefix)
    np.testing.assert_allclose(tampered_full.ic.values[sl], prefix_from_base.ic.values, atol=0, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(tampered_full.ic.counts[sl], prefix_from_base.ic.counts)
    np.testing.assert_allclose(
        tampered_full.bucket_returns[sl], prefix_from_base.bucket_returns, atol=0, rtol=0, equal_nan=True,
    )
    np.testing.assert_allclose(tampered_full.spread[sl], prefix_from_base.spread, atol=0, rtol=0, equal_nan=True)

    assert prefix_from_tampered.interval_usability == prefix_from_base.interval_usability
    assert prefix_from_base.interval_usability is not None
    assert prefix_from_base.interval_usability.calibration_status == "calibrated_pass"
    _assert_hac_equal(prefix_from_tampered.hac, prefix_from_base.hac)


@pytest.mark.parametrize(
    "defect_kind, expected_row_count",
    [
        ("constant_factor", 45),
        ("insufficient_samples", 2),
        ("all_nan", 0),
    ],
    ids=["constant_factor_row", "insufficient_samples_row", "all_nan_row"],
)
def test_resolve_calibration_masks_nonfinite_ic_sizes_for_adaptive_hac_cb2(
    defect_kind: str, expected_row_count: int,
) -> None:
    """CB-2: adaptive HAC masks ic.counts where ic.values is non-finite without mutating rh.ic.counts."""
    from backtest_and_analysis.time_series.inference import _cross_section_rows, interval_usability_payload

    t_len, n_assets = 4096, 45
    panel = _synthetic_cs_panel(t_len, n_assets, seed=2086, horizons=(1,))
    factor = panel.factor.copy()
    valid_1 = panel.valid[1].copy()
    defect_idx = 17
    if defect_kind == "constant_factor":
        factor[defect_idx, :] = 1.0
    elif defect_kind == "insufficient_samples":
        valid_1[defect_idx, 2:] = False
    else:
        factor[defect_idx, :] = np.nan

    masked_panel = EvaluationPanel(
        panel.datetimes,
        panel.assets,
        factor,
        panel.returns,
        {1: valid_1},
        panel._index,
        panel._columns,
    )
    res_default = evaluate_cross_section(masked_panel, frequency="bar", resolve_calibration=False)
    res_resolved = evaluate_cross_section(masked_panel, frequency="bar", resolve_calibration=True)
    rh_off, rh_on = res_default.horizons[1], res_resolved.horizons[1]

    # CB2-2: resolve_calibration=False keeps default unresolved state unchanged.
    assert rh_off.hac.calibration_status == "uncalibrated"
    assert rh_off.interval_usability is None

    # CB2-1: resolve_calibration=True matches _cross_section_rows and manual finite-IC-masked call.
    assert rh_on.interval_usability is not None
    assert rh_on.interval_usability.calibration_status == "calibrated_pass"
    assert rh_on.interval_usability.calibration_mismatch_reasons is None
    assert rh_on.hac.calibration_status == "calibrated_pass"
    np.testing.assert_array_equal(rh_on.ic.counts, rh_off.ic.counts)
    assert rh_on.ic.counts[defect_idx] == expected_row_count
    assert np.isnan(rh_on.ic.values[defect_idx])

    cs_rows = _cross_section_rows(res_default, "1m")
    assert interval_usability_payload(rh_on.interval_usability) == cs_rows[0]["interval_usability"]

    masked_sizes = np.where(np.isfinite(rh_off.ic.values), rh_off.ic.counts, 0)
    manual = evaluate_interval_usability(
        rh_off.hac,
        point_estimate=rh_off.ic_summary.mean,
        point_reason=rh_off.ic_summary.reason,
        horizon=1,
        cross_section_sizes=masked_sizes,
        ic_method="spearman",
    )
    assert rh_on.interval_usability == manual
    rechecked = evaluate_interval_usability(
        rh_on.hac,
        point_estimate=rh_on.ic_summary.mean,
        point_reason=rh_on.ic_summary.reason,
        horizon=1,
        cross_section_sizes=masked_sizes,
        ic_method="spearman",
    )
    assert rechecked == rh_on.interval_usability
