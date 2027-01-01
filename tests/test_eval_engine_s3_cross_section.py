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


def _naive_cs_portfolio_oracle(
    factor: np.ndarray, returns_dec: np.ndarray, session_dates: list[str],
    direction: int = 1, eligible: np.ndarray | None = None,
) -> dict[str, object]:
    elig = np.isfinite(factor) if eligible is None else (np.isfinite(factor) & eligible)
    w, bp, bt = np.zeros(factor.shape), np.full(len(factor), np.nan), np.full(len(factor), np.nan)
    lc, sc = [], []
    for t in range(len(factor)):
        idx = np.flatnonzero(elig[t])
        if len(idx) >= 2 and not np.all((vals := factor[t, idx].astype(float) * direction) == vals[0]):
            c = vals - vals.mean()
            if (l1 := np.abs(c).sum()) > 0:
                w[t, idx] = c / l1
        lc.append(int((w[t] > 0).sum()))
        sc.append(int((w[t] < 0).sum()))
        if t >= 1:
            bt[t] = float(np.abs(w[t] - w[t - 1]).sum())
        paired = elig[t] & np.isfinite(returns_dec[t])
        nz = w[t] != 0
        if nz.any():
            if (~nz | paired).all():
                bp[t] = float(np.sum(w[t, paired] * returns_dec[t, paired]))
            else:
                pos, neg = (w[t] > 0) & paired, (w[t] < 0) & paired
                l_sum, s_sum = float(w[t, pos].sum()), float((-w[t, neg]).sum())
                if l_sum > 0 and s_sum > 0:
                    bp[t] = float(
                        0.5 * np.sum(w[t, pos] * returns_dec[t, pos]) / l_sum
                        + 0.5 * np.sum(w[t, neg] * returns_dec[t, neg]) / s_sum
                    )
        elif paired.any():
            bp[t] = 0.0
    dp, dt = {}, {}
    for t, d in enumerate(session_dates):
        if np.isfinite(bp[t]): dp[d] = dp.get(d, 0.0) + float(bp[t])
        if np.isfinite(bt[t]): dt[d] = dt.get(d, 0.0) + float(bt[t])
    def _agg(pv: list[float], tv: list[float]) -> tuple[float | None, ...]:
        a, ta = np.array(pv, float), np.array(tv, float)
        s = float(a.mean() / a.std(ddof=1) * np.sqrt(252.0)) if len(a) >= 2 and not np.all(a == a[0]) and a.std(ddof=1) > 0 else None
        r = float(a.mean() * 252.0 / 0.5) if len(a) else None
        dd = float(np.max(np.maximum.accumulate(np.r_[0.0, np.cumsum(a)])[1:] - np.cumsum(a)) / 0.5) if len(a) else None
        to = float(ta.mean()) if len(ta) else None
        m = float(a.sum() / ta.sum() * 10_000.0) if len(a) and ta.sum() > 0 else None
        fit = s * np.sqrt(abs(r) / max(to, 0.125)) if None not in (s, r, to) else None
        return s, r, dd, to, m, fit
    s, r, dd, to, m, fit = _agg(list(dp.values()), list(dt.values()))
    yearly = {y: (len(yp := [v for k, v in dp.items() if int(k[:4]) == y]), *_agg(yp, [v for k, v in dt.items() if int(k[:4]) == y])[:4]) for y in sorted({int(k[:4]) for k in dp} | {int(k[:4]) for k in dt})}
    return {"n_days": len(dp), "sharpe": s, "returns": r, "drawdown": dd, "turnover": to, "margin_bps": m, "fitness": fit, "yearly": yearly, "long_count": lc, "short_count": sc}


@pytest.mark.parametrize("direction, return_unit", [(1, "decimal"), (-1, "decimal"), (1, "percent"), (-1, "percent")])
def test_portfolio_metrics_daily_cross_section_golden_and_return_unit(direction: int, return_unit: str) -> None:
    """C1: Daily cross-section 8 metrics match independent oracle across direction & decimal/percent units."""
    dates = pd.DatetimeIndex(["2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06"])
    factor = np.array([[1., 2., 3., 4.], [4., 3., 2., 1.], [2., 2., 2., 2.], [1., 3., 5., 7.], [2., 4., 6., 8.]])
    ret_dec = np.array([[0.01, -0.02, 0.03, 0.04], [-0.02, 0.01, 0.00, 0.02], [0.01, 0.02, 0.03, 0.04], [0.02, -0.01, 0.01, 0.05], [-0.01, 0.02, -0.02, 0.03]])
    index = pd.MultiIndex.from_product([dates, list("ABCD")], names=["date", "asset"])
    panel = EvaluationPanel.from_long(pd.DataFrame({"factor": factor.ravel(), "1D": (ret_dec * (100.0 if return_unit == "percent" else 1.0)).ravel()}, index=index))
    pm = evaluate_cross_section(panel, hac_lag=1, n_quantiles=2, direction=direction, return_unit=return_unit).portfolio_metrics  # type: ignore[arg-type]
    assert pm is not None and pm.status == "ok" and pm.scope == "cross_sectional" and (pm.book, pm.capital_base, pm.horizon_bars, pm.n_periods) == (1.0, 0.5, 1, 5)
    oracle = _naive_cs_portfolio_oracle(factor, ret_dec, [d.strftime("%Y-%m-%d") for d in dates], direction=direction)
    assert pm.n_days == oracle["n_days"] == 5 and [y.year for y in pm.yearly] == [2024, 2025]
    for field in ("sharpe", "returns", "drawdown", "turnover", "margin_bps", "fitness"):
        assert getattr(pm, field) == pytest.approx(oracle[field], **TOL)
    for y_item in pm.yearly:
        yn, ys, yr, ydd, yto = oracle["yearly"][y_item.year]  # type: ignore[index]
        assert (y_item.n_days, y_item.sharpe, y_item.returns, y_item.turnover, y_item.drawdown) == pytest.approx((yn, ys, yr, yto, ydd), **TOL)
    assert pm.count_series is not None and pm.count_series.granularity == "period" and list(pm.count_series.long_count) == oracle["long_count"] and list(pm.count_series.short_count) == oracle["short_count"]
    assert pm.long_short_count.long_min == 0 and pm.long_short_count.long_mean == pytest.approx(1.6, **TOL)
    if return_unit == "percent":
        dec_pm = evaluate_cross_section(EvaluationPanel.from_long(pd.DataFrame({"factor": factor.ravel(), "1D": ret_dec.ravel()}, index=index)), hac_lag=1, n_quantiles=2, direction=direction).portfolio_metrics
        assert dec_pm is not None and pm.long_short_count == dec_pm.long_short_count and pm.count_series == dec_pm.count_series
        for field in ("sharpe", "returns", "drawdown", "turnover", "margin_bps", "fitness"):
            assert getattr(pm, field) == pytest.approx(getattr(dec_pm, field), **TOL)


def test_portfolio_metrics_bar_session_dates_i2_and_compression() -> None:
    """C2 (I2): Declarative session_dates keep overnight UTC bars in one day, skip holiday/NaN ghost days, and compress >5000."""
    times = pd.DatetimeIndex(["2024-01-01 21:00Z", "2024-01-01 23:30Z", "2024-01-02 01:30Z", "2024-01-04 01:30Z", "2024-01-04 02:30Z", "2024-01-04 03:30Z", "2024-01-05 01:30Z", "2024-01-05 02:30Z", "2024-01-05 03:30Z", "2024-01-08 01:30Z", "2024-01-08 02:30Z", "2024-01-08 03:30Z"])
    session_dates = ["2024-01-02"] * 3 + ["2024-01-04"] * 3 + ["2024-01-05"] * 3 + ["2024-01-08"] * 3
    rng = np.random.default_rng(2439)
    factor, ret_dec = rng.normal(size=(12, 4)), rng.normal(0.0, 0.01, size=(12, 4))
    ret_dec[9:, :] = np.nan
    panel = EvaluationPanel.from_long(pd.DataFrame({"factor": factor.ravel(), 1: ret_dec.ravel()}, index=pd.MultiIndex.from_product([times, list("ABCD")], names=["datetime", "asset"])))
    pm = evaluate_cross_section(panel, frequency="bar", hac_lag=0, session_dates=session_dates).portfolio_metrics
    assert pm is not None and pm.n_days == 3 and pm.n_periods == 12 and [y.year for y in pm.yearly] == [2024] and pm.yearly[0].n_days == 3
    oracle = _naive_cs_portfolio_oracle(factor, ret_dec, session_dates)
    for field in ("sharpe", "returns", "drawdown", "turnover", "margin_bps", "fitness"):
        assert getattr(pm, field) == pytest.approx(oracle[field], **TOL)
    n_bars = 5005
    long_times = pd.date_range("2024-01-02 09:30", periods=n_bars, freq="min", tz="UTC")
    long_sessions = np.repeat(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"], 1001)
    long_factor = np.tile([1., 2., 3., 4.], (n_bars, 1))
    long_factor[0, 3] = np.nan
    compressed = evaluate_cross_section(EvaluationPanel.from_long(pd.DataFrame({"factor": long_factor.ravel(), 1: np.full((n_bars, 4), 0.001).ravel()}, index=pd.MultiIndex.from_product([long_times, list("ABCD")], names=["datetime", "asset"]))), frequency="bar", hac_lag=0, session_dates=long_sessions).portfolio_metrics
    assert compressed is not None and compressed.count_series is not None and compressed.count_series.granularity == "daily_mean"
    assert compressed.count_series.timestamps == ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08") and compressed.long_short_count.n_periods == n_bars and compressed.long_short_count.long_min == 1
    assert compressed.count_series.long_count[0] == pytest.approx(2001 / 1001, **TOL)


def test_portfolio_metrics_cross_section_prefix_i1_and_reentry_i4() -> None:
    """C4 (I1) + C5 (I4): Split train invariance under OOS tampering and pool exit/re-entry metrics match oracle."""
    from backtest_and_analysis.evaluation.engine import EvaluationEngine
    from backtest_and_analysis.evaluation.split import SplitConfig

    panel, t1 = _synthetic_cs_panel(20, 5, seed=707, horizons=(1,)), 10
    tf, tr = panel.factor.copy(), panel.returns[1].copy()
    tf[t1:], tr[t1:] = 1e6, np.nan
    tampered = EvaluationPanel(panel.datetimes, panel.assets, tf, {1: tr}, {1: panel.valid[1] & np.isfinite(tf) & np.isfinite(tr)}, panel._index, panel._columns)
    times = panel.datetimes.tz_localize("UTC")
    exits = np.repeat((panel.datetimes + pd.Timedelta(days=1)).to_numpy()[:, None], 5, axis=1)
    engine, split = EvaluationEngine("cross_sectional", frequency="bar"), SplitConfig(train_end=times[t1 - 1], oos_start=times[t1 + 1])
    assert engine.evaluate(panel, split=split, signal_available_at=times, exit_timestamps={1: exits}, hac_lag=0).splits["train"].statistics.portfolio_metrics == engine.evaluate(tampered, split=split, signal_available_at=times, exit_timestamps={1: exits}, hac_lag=0).splits["train"].statistics.portfolio_metrics

    p_i4 = _synthetic_cs_panel(12, 4, seed=808, horizons=("1D",))
    sig_valid, f_i4 = np.ones_like(p_i4.factor, dtype=bool), p_i4.factor.copy()
    sig_valid[4:6, 0], f_i4[6:8, 0] = False, np.nan
    res_i4 = evaluate_cross_section(EvaluationPanel(p_i4.datetimes, p_i4.assets, f_i4, p_i4.returns, p_i4.valid, p_i4._index, p_i4._columns), signal_valid=sig_valid, hac_lag=0).portfolio_metrics
    ora_i4 = _naive_cs_portfolio_oracle(f_i4, p_i4.returns["1D"], [d.strftime("%Y-%m-%d") for d in p_i4.datetimes], eligible=sig_valid)
    assert res_i4 is not None and res_i4.count_series is not None
    for field in ("sharpe", "returns", "drawdown", "turnover", "margin_bps", "fitness"):
        assert getattr(res_i4, field) == pytest.approx(ora_i4[field], **TOL)
    assert list(res_i4.count_series.long_count) == ora_i4["long_count"] and list(res_i4.count_series.short_count) == ora_i4["short_count"]


@pytest.mark.parametrize("mode", ["cs", "ts"])
def test_portfolio_prefix_actual_bars(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """C4/C5: Exact per-bar PnL, turnover, and long/short counts match under future tampering, truncation, and re-entry."""
    from backtest_and_analysis.evaluation import portfolio_metrics as pm
    from backtest_and_analysis.evaluation.time_series import evaluate_time_series

    x = np.array([[3, 1, -1], [1, 3, -1], [5, 2, -1], [-4, 2, 4], [2, -2, 4], [-2, 3, 1]], float)
    y = np.array([[.03, .02, .01], [.02, -.02, .01], [.02, .01, .03], [.01, .04, -.01], [.04, -.02, .01], [.05, .01, -.03]])
    mask = np.ones(x.shape, bool)
    mask[1:3, 0] = False
    real, seen = pm._build_portfolio_metrics_from_bars, []
    def capture(**kw):
        seen.append(tuple(np.asarray(kw[k]).copy() for k in ("bar_pnl", "bar_turnover", "long_count", "short_count")))
        return real(**kw)
    monkeypatch.setattr(pm, "_build_portfolio_metrics_from_bars", capture)
    def run(a, b):
        seen.clear()
        p = EvaluationPanel.from_long(pd.DataFrame({"factor": a.ravel(), 1: b.ravel()}, index=pd.MultiIndex.from_product([pd.date_range("2024-12-30", periods=len(a)), list("ABC")])))
        if mode == "cs": evaluate_cross_section(p, hac_lag=0, signal_valid=mask[:len(a)])
        else: evaluate_time_series(p, None, block_length=1, signal_valid=mask[:len(a)])
        return tuple(seen)
    tx, ty = x.copy(), y.copy()
    tx[4:], ty[4:] = 1e6, np.nan
    for f, c, p in zip(run(x, y), run(tx, ty), run(x[:4], y[:4]), strict=True):
        for a, b, d in zip(f, c, p, strict=True):
            np.testing.assert_array_equal(a[:4], b[:4])
            np.testing.assert_array_equal(a[:4], d)
    np.testing.assert_allclose(run(x, y)[0][1][:4], [np.nan, 1, 0, 12 / 7 if mode == "cs" else 1], atol=1e-12)


@pytest.mark.parametrize(
    "values, returns, scales, expected_ls, expected_ret, sign",
    [
        ([0.0, 1.0 - 20 * np.spacing(1.0), 2.0], [0.0, 0.03, 0.0], (1.0, 0.01, 100.0), (1, 2), None, -1),
        ([0.0, float(2**50 + 3), float(2**51)], [0.0, 0.03, 0.0], (1.0, 0.01, 100.0), (2, 1), None, 1),
        ([-1.0, 0.0, 1.0], [0.01, 0.02, 0.03], (1.0, 0.01, 100.0), (1, 1), 5.04, None),
        ([1.0, 2.0, 3.0], [0.01, 0.02, 0.03], (2**-7, 1.0, 2**7), (1, 1), 5.04, None),
        ([1e16, 1e16 + 2.0, 1e16 + 4.0], [0.01, 0.02, 0.03], (2**-7, 1.0, 2**7), (1, 1), 5.04, None),
        ([0.1, 0.2, 0.3], [0.01, 0.02, 0.03], (2**-7, 1.0, 2**7), (2, 1), 5.04, None),
        ([0.0, 1e308, 1e308], [0.01, 0.02, 0.03], (2**-7, 1.0), (2, 1), 3.78, None),
    ],
    ids=["resolvable_sub_center", "resolvable_2p50", "exact_zero_center", "exact_int_tie", "large_offset_tie", "non_dyadic_exact_sign", "extreme_1e308"],
)
def test_portfolio_center_tie_i7(values, returns, scales, expected_ls, expected_ret, sign) -> None:
    """B1 (I7): Exact integer centering resolves near-ties and preserves dyadic/exact-tie I7 invariance."""
    base_m = None
    for s in scales:
        m = evaluate_cross_section(_panel(np.array([values]) * s, [returns]), hac_lag=0).portfolio_metrics
        assert m is not None and m.count_series is not None and m.n_days == 1 and m.status == "ok"
        assert (m.count_series.long_count[0], m.count_series.short_count[0]) == expected_ls
        if expected_ret is not None:
            assert m.returns == pytest.approx(expected_ret, **TOL)
        if sign is not None:
            assert m.returns is not None and (m.returns > 0 if sign > 0 else m.returns < 0)
        if base_m is None:
            base_m = m
        elif values == [0.1, 0.2, 0.3]:
            assert m.returns == base_m.returns and m.long_short_count == base_m.long_short_count


@pytest.mark.parametrize("mode", ["cs", "ts"])
def test_portfolio_year_with_turnover_only(mode: str) -> None:
    """B3: Years with valid turnover and no valid forward returns appear in yearly with n_days=0."""
    from backtest_and_analysis.evaluation.time_series import evaluate_time_series
    idx = pd.MultiIndex.from_product([pd.to_datetime(["2024-12-31", "2025-01-02", "2025-01-03"]), ["A", "B"]])
    p = EvaluationPanel.from_long(pd.DataFrame({"factor": [1, -1, -1, 1, 1, -1], 1: [.01, -.01, *([np.nan] * 4)]}, index=idx))
    m = evaluate_cross_section(p, hac_lag=0).portfolio_metrics if mode == "cs" else evaluate_time_series(p, None, block_length=1).portfolio_metrics.summary
    assert m is not None
    y = {v.year: v for v in m.yearly}[2025]
    assert (y.n_days, y.turnover) == (0, 2.) and (y.sharpe, y.returns, y.drawdown) == (None, None, None)


@pytest.mark.parametrize("scale", [0.01, 100.0])
def test_portfolio_metrics_scale_invariance_i7(scale: float) -> None:
    """C6 (I7): Positive factor rescaling k * factor keeps cross-sectional portfolio_metrics identical."""
    panel = _synthetic_cs_panel(10, 5, seed=909, horizons=("1D",))
    base = evaluate_cross_section(panel, hac_lag=0).portfolio_metrics
    scaled = evaluate_cross_section(EvaluationPanel(panel.datetimes, panel.assets, panel.factor * scale, panel.returns, panel.valid, panel._index, panel._columns), hac_lag=0).portfolio_metrics
    assert base is not None and scaled is not None and scaled.long_short_count == base.long_short_count and scaled.count_series == base.count_series
    for field in ("sharpe", "returns", "drawdown", "turnover", "margin_bps", "fitness"):
        assert getattr(scaled, field) == pytest.approx(getattr(base, field), **TOL)


@pytest.mark.parametrize("case", ["constant_factor", "all_nan", "single_day", "empty", "no_h1", "zero_turnover"])
def test_portfolio_metrics_degenerate_boundaries_and_no_drift(case: str) -> None:
    """C6: Degenerate inputs produce valid JSON-safe None metrics and never alter existing IC/HAC/buckets."""
    import json
    p0 = _panel([[1., 2.]], [[0.01, 0.02]])
    if case == "empty": panel = EvaluationPanel.from_long(p0.to_long().iloc[:0])
    elif case == "no_h1":
        p = _panel([[1., 2., 3.], [2., 3., 1.]], [[0.01, 0.02, 0.03]] * 2)
        panel = EvaluationPanel(p.datetimes, p.assets, p.factor, {"5D": p.returns["1D"]}, {"5D": p.valid["1D"]}, p._index, pd.Index(["factor", "5D"]))
    elif case == "single_day": panel = _panel([[1., 2., 3., 4.]], [[0.01, 0.02, 0.03, 0.04]])
    elif case == "constant_factor": panel = _panel([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]], [[0.01, 0.02, 0.03], [0.02, 0.03, 0.04]])
    elif case == "all_nan": panel = _panel([[np.nan] * 3] * 3, [[0.01, 0.02, 0.03]] * 3)
    else: panel = _panel([[1., 2., 3., 4.]] * 3, [[0.01, 0.02, 0.03, 0.04], [-0.01, 0.0, 0.01, 0.02], [0.02, 0.01, 0.0, 0.03]])

    res_on, res_off = evaluate_cross_section(panel, hac_lag=0, n_quantiles=2), evaluate_cross_section(panel, hac_lag=0, n_quantiles=2, portfolio_diagnostics=False)
    pm = res_on.portfolio_metrics
    assert res_off.portfolio_metrics is None and pm is not None
    assert "NaN" not in (enc := json.dumps(pm.to_dict(), allow_nan=False)) and "Infinity" not in enc
    if case == "no_h1": assert pm.status == "horizon_1_not_present" and (pm.sharpe, pm.returns, pm.drawdown, pm.turnover, pm.margin_bps, pm.fitness) == (None,) * 6
    elif case == "constant_factor": assert pm.sharpe is None and pm.returns == 0.0 and pm.drawdown == 0.0
    elif case == "zero_turnover": assert pm.turnover == 0.0 and pm.margin_bps is None and pm.fitness is not None
    else: assert pm.sharpe is None
    for h_key in res_on.horizons:
        np.testing.assert_array_equal(res_on.horizons[h_key].ic.values, res_off.horizons[h_key].ic.values)
        np.testing.assert_array_equal(res_on.horizons[h_key].bucket_returns, res_off.horizons[h_key].bucket_returns)


@pytest.mark.parametrize("direction", [1, -1])
def test_portfolio_metrics_int64_above_2p53_exact_weights(direction: int) -> None:
    """CB-2: int64 factors >= 2**53 and INT64_MIN preserve exact [-0.5, +0.5] weights and metrics."""
    from backtest_and_analysis.evaluation.portfolio_metrics import _cross_sectional_weights

    times = pd.to_datetime(["2026-01-02", "2026-01-05"])
    assets = pd.Index(["A", "B"])
    idx = pd.MultiIndex.from_product([times, assets])
    ret = np.array([[0.01, 0.05], [0.02, 0.04]], dtype=np.float64)
    val = np.ones((2, 2), dtype=bool)

    def _eval_int(base: int):
        fac = np.array([[base, base + 1], [base + 1, base]], dtype=np.int64)
        panel = EvaluationPanel(times, assets, fac, {1: ret}, {1: val}, idx, pd.Index(["factor", 1]))
        w = _cross_sectional_weights(fac, val, direction)
        pm = evaluate_cross_section(panel, hac_lag=0, n_quantiles=2, direction=direction).portfolio_metrics
        return w, pm

    w_ref, pm_ref = _eval_int(0)
    w_53, pm_53 = _eval_int(2**53)
    w_min, pm_min = _eval_int(int(np.iinfo(np.int64).min))
    np.testing.assert_array_equal(w_ref, np.array([[-0.5, 0.5], [0.5, -0.5]]) * direction)
    np.testing.assert_array_equal(w_53, w_ref)
    np.testing.assert_array_equal(w_min, w_ref)
    assert pm_ref is not None and pm_53 == pm_ref and pm_min == pm_ref
    assert pm_53.long_short_count.long_min == 1 and pm_53.long_short_count.short_min == 1


def test_split_conflicting_session_calendars_status() -> None:
    """CB-1: evaluate_splits propagates session_calendar_conflict=True without crashing."""
    from backtest_and_analysis.evaluation.engine import EvaluationEngine
    from backtest_and_analysis.evaluation.split import SplitConfig

    panel = _synthetic_cs_panel(8, 3, seed=2476, horizons=(1,))
    times = panel.datetimes.tz_localize("UTC")
    exits = np.repeat((panel.datetimes + pd.Timedelta(days=1)).to_numpy()[:, None], 3, axis=1)
    split = SplitConfig(train_end=times[3], oos_start=times[5])
    out = EvaluationEngine("cross_sectional", frequency="bar").evaluate(
        panel, split=split, signal_available_at=times, exit_timestamps={1: exits},
        hac_lag=0, n_quantiles=2, session_calendar_conflict=True,
    )
    for name in ("train", "oos"):
        pm = out.splits[name].statistics.portfolio_metrics
        assert pm is not None and pm.status == "conflicting_session_calendars"
        assert pm.n_days == 0 and pm.yearly == ()
        assert (pm.sharpe, pm.returns, pm.drawdown, pm.turnover, pm.margin_bps, pm.fitness) == (None,) * 6
        assert pm.long_short_count.long_min == 1 and pm.long_short_count.short_min == 1


@pytest.mark.parametrize("conflict_split", ["oos", "train"])
def test_split_session_dates_resolver_per_window(conflict_split: str) -> None:
    """CB-1-S: session_dates_resolver isolates session calendar conflicts to the offending split."""
    from backtest_and_analysis.evaluation.engine import EvaluationEngine
    from backtest_and_analysis.evaluation.split import SplitConfig

    panel = _synthetic_cs_panel(8, 3, seed=2476, horizons=(1,))
    times = panel.datetimes.tz_localize("UTC")
    exits = np.repeat((panel.datetimes + pd.Timedelta(days=1)).to_numpy()[:, None], 3, axis=1)
    split = SplitConfig(train_end=times[3], oos_start=times[5])
    dates = panel.datetimes.strftime("%Y-%m-%d").to_numpy(dtype=object)

    def _resolver(rows_mask: np.ndarray):
        is_oos = bool(rows_mask[5:].any() and not rows_mask[:4].any())
        if (conflict_split == "oos") == is_oos:
            return None, True
        return dates[rows_mask], False

    out = EvaluationEngine("cross_sectional", frequency="bar").evaluate(
        panel, split=split, signal_available_at=times, exit_timestamps={1: exits},
        hac_lag=0, n_quantiles=2, session_calendar_conflict=True, session_dates_resolver=_resolver,
    )
    clean_split = "train" if conflict_split == "oos" else "oos"
    clean_pm = out.splits[clean_split].statistics.portfolio_metrics
    bad_pm = out.splits[conflict_split].statistics.portfolio_metrics
    assert clean_pm is not None and clean_pm.status == "ok" and clean_pm.sharpe is not None
    assert bad_pm is not None and bad_pm.status == "conflicting_session_calendars" and bad_pm.yearly == ()
    assert (bad_pm.sharpe, bad_pm.returns, bad_pm.drawdown, bad_pm.turnover, bad_pm.margin_bps, bad_pm.fitness) == (None,) * 6

    with pytest.raises(ValueError, match="callable"):
        EvaluationEngine("cross_sectional", frequency="bar").evaluate(
            panel, split=split, signal_available_at=times, exit_timestamps={1: exits},
            session_dates_resolver="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="cross_sectional"):
        EvaluationEngine("time_series", frequency="bar").evaluate(
            panel, split=split, signal_available_at=times, exit_timestamps={1: exits},
            entry_timestamps={1: exits}, session_dates_resolver=_resolver,
        )


@pytest.mark.parametrize("days", [252.0, 365.0])
def test_cross_section_portfolio_annual_sessions(days):
    panel = _panel([[-1., 0., 1.]] * 3, [[0., 0., x] for x in (.01, .02, .03)])
    pm = evaluate_cross_section(panel, hac_lag=0, annual_trading_days=days).portfolio_metrics
    assert pm.annual_trading_days == days
    assert pm.returns == pytest.approx(.02 * days)
    assert pm.sharpe == pytest.approx(2 * np.sqrt(days))


@pytest.mark.parametrize(
    "factor_row, ret_row, expected_status, expected_pnl",
    [
        ([1., 2., 3., 4.], [np.nan, np.nan, 0.05, 0.05], "no_valid_returns", None),
        ([1., 2., 3., 4.], [0.05, 0.05, np.nan, np.nan], "no_valid_returns", None),
        ([1., 2., 3., 4.], [np.nan, 0.01, 0.01, 0.01], "ok", 0.0),
        ([1., 2., 3., 4.], [np.nan, 0.01, 0.02, 0.04], "ok", 0.0125),
        ([2., 2., 2., 2.], [np.nan, 0.01, np.nan, np.nan], "ok", 0.0),
    ],
    ids=["ce1a_missing_short_leg", "ce1a_missing_long_leg", "ce1b_dollar_neutral", "ce1b_leg_renorm", "zero_weight_partial"],
)
def test_portfolio_missing_forward_returns_dollar_neutral_and_i7(
    factor_row: list[float], ret_row: list[float], expected_status: str, expected_pnl: float | None,
) -> None:
    """NERE-3545 (#1 CE-1a/CE-1b · I7): leg-wise renormalization preserves dollar neutrality and fails closed on missing leg."""
    for scale in (1.0, 0.01, 3.7, 100.0):
        pm = evaluate_cross_section(_panel([np.asarray(factor_row) * scale], [ret_row]), hac_lag=0).portfolio_metrics
        assert pm is not None and pm.status == expected_status
        if expected_pnl is None:
            assert pm.n_days == 0 and pm.returns is None
        else:
            assert pm.n_days == 1 and pm.returns == pytest.approx(expected_pnl * 252.0 / 0.5, **TOL)


def test_portfolio_missing_returns_preserves_weights_and_turnover_i1(monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3545 (#1 CE-1c · I1): missing future returns never alter weights, turnover, or long/short counts."""
    from backtest_and_analysis.evaluation import portfolio_metrics as pm_mod

    factor = np.array([[1., 2., 3., 4.], [4., 1., 3., 2.], [2., 4., 1., 3.], [3., 2., 4., 1.]])
    ret_full = np.array([[0.01, 0.02, 0.03, 0.04], [0.02, -0.01, 0.01, 0.03], [0.01, 0.01, 0.01, 0.01], [0.03, 0.02, 0.01, 0.00]])
    ret_missing = ret_full.copy()
    ret_missing[0, 0] = np.nan
    ret_missing[1, [1, 3]] = np.nan
    ret_missing[2, 0] = np.nan

    real, real_to, seen, seen_w = pm_mod._build_portfolio_metrics_from_bars, pm_mod._bar_turnover, [], []

    def capture(**kw):
        seen.append({k: np.asarray(kw[k]).copy() for k in ("bar_pnl", "bar_turnover", "long_count", "short_count")})
        return real(**kw)

    def capture_weights(weights: np.ndarray) -> np.ndarray:
        seen_w.append(weights.copy())
        return real_to(weights)

    monkeypatch.setattr(pm_mod, "_build_portfolio_metrics_from_bars", capture)
    monkeypatch.setattr(pm_mod, "_bar_turnover", capture_weights)
    dates = pd.date_range("2025-01-02", periods=len(factor))
    idx = pd.MultiIndex.from_product([dates, list("ABCD")], names=["date", "asset"])

    def _run(r: np.ndarray):
        seen.clear()
        seen_w.clear()
        p = EvaluationPanel.from_long(pd.DataFrame({"factor": factor.ravel(), 1: r.ravel()}, index=idx))
        res = evaluate_cross_section(p, hac_lag=0).portfolio_metrics
        return res, seen[0], seen_w[0]

    pm_full, bars_full, w_full = _run(ret_full)
    pm_miss, bars_miss, w_miss = _run(ret_missing)
    assert pm_full is not None and pm_miss is not None
    np.testing.assert_array_equal(w_miss, w_full)
    for key in ("bar_turnover", "long_count", "short_count"):
        np.testing.assert_array_equal(bars_miss[key], bars_full[key])
    assert pm_miss.turnover == pm_full.turnover and pm_miss.long_short_count == pm_full.long_short_count
    assert np.isnan(bars_miss["bar_pnl"][1]) and bars_miss["bar_pnl"][2] == pytest.approx(0.0, **TOL)
    oracle = _naive_cs_portfolio_oracle(factor, ret_missing, [d.strftime("%Y-%m-%d") for d in dates])
    assert pm_miss.n_days == oracle["n_days"] == 3 and pm_miss.returns == pytest.approx(oracle["returns"], **TOL)


@pytest.mark.parametrize("factor_row", [
    [1.0, 2.0, 3.0],
    [100.0, 101.0, 102.0],
    [1e6, 1e6 + 1.0, 1e6 + 2.0],
], ids=["unit_tie", "offset_100_tie", "offset_1e6_tie"])
@pytest.mark.parametrize("r", [[np.nan, 0.01, 0.04], [0.04, 0.01, np.nan]], ids=["missing_short_leg", "missing_long_leg"])
def test_portfolio_partial_missing_returns_ignores_ulp_center_dust_i7(factor_row: list[float], r: list[float]) -> None:
    """NERE-3558 (CB-5 · I7): partial missing-return leg check ignores IEEE-754 center-tie ULP dust across scales."""
    for direction in (1, -1):
        for k in (1.0, 0.01, 3.7, 100.0):
            pm = evaluate_cross_section(
                _panel(np.array([factor_row]) * k, [r]), hac_lag=0, direction=direction,
            ).portfolio_metrics
            assert pm is not None
            assert (pm.status, pm.n_days, pm.returns) == ("no_valid_returns", 0, None)


@pytest.mark.parametrize("delta", [1e-12, 2e-12, 1e-13, 1e-14])
def test_portfolio_preserves_resolvable_partial_leg_i7(delta: float) -> None:
    """NERE-3558 R1 P1-1 (CB-5 · I7): resolvable non-zero partial legs survive scaling without threshold cliffs."""
    factor = np.array([[1.0, 2.0 - delta, 2.0 + delta, 3.0]])
    returns = [[np.nan, 0.01, 0.02, 0.04]]
    for scale in (1.0, 0.01, 3.7, 100.0):
        pm = evaluate_cross_section(
            _panel(factor * scale, returns), hac_lag=0,
        ).portfolio_metrics
        assert pm is not None
        assert (pm.status, pm.n_days) == ("ok", 1)
        assert pm.returns == pytest.approx(7.56, abs=1e-9, rel=0)


@pytest.mark.parametrize(
    "factor_row, ret_row, scales",
    [
        ([1.0, 2.0, 2.01, 4.0], [np.nan, 0.01, 0.02, 0.04], (1.0, 0.01, 3.7, 100.0)),
        ([1.0, 2.0 - 1e-6, 2.0 + 1e-6, 3.0], [np.nan, 0.01, 0.02, 0.04], (1.0, 0.01, 3.7, 100.0)),
        ([1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0], [np.nan, 0.01, 0.02, 0.04], (2**-7, 1.0, 2**7)),
    ],
    ids=["four_stock_small_short_leg", "micro_real_short_leg_above_tol", "large_offset_1e16_real_leg"],
)
def test_portfolio_partial_missing_returns_preserves_small_real_leg_i7(
    factor_row: list[float], ret_row: list[float], scales: tuple[float, ...],
) -> None:
    """NERE-3558 (CB-5 · I7): legitimate non-zero surviving legs above ULP dust still use B2 leg renormalization."""
    shifted = np.array([factor_row], dtype=np.float64) - factor_row[0]
    oracle = _naive_cs_portfolio_oracle(shifted, np.array([ret_row]), ["2025-01-02"])
    assert oracle["n_days"] == 1 and oracle["returns"] is not None
    for k in scales:
        pm = evaluate_cross_section(
            _panel(np.array([factor_row]) * k, [ret_row]), hac_lag=0,
        ).portfolio_metrics
        assert pm is not None and pm.status == "ok" and pm.n_days == 1
        assert pm.returns == pytest.approx(oracle["returns"], **TOL)


@pytest.mark.parametrize("standardization", ["zscore", "median_mad", None])
def test_nere3720_p1_7_quantile_fit_directional_signal_nonfinite_and_missing_center(
    standardization: str | None,
) -> None:
    """NERE-3720 P1-7 (I4): directional_signal propagates NaN for non-finite inputs and missing centers."""
    from backtest_and_analysis.evaluation.quantiles import InstrumentFit, QuantileFit

    fit = QuantileFit(
        assets=("A", "B"),
        instruments=(
            InstrumentFit(edges=(0.0, 1.0, 2.0), center=1.0 if standardization is not None else None, scale=1.0 if standardization is not None else None),
            InstrumentFit(edges=(), center=None, scale=None),
        ),
        n_quantiles=2,
        direction=1,
        standardization=standardization,  # type: ignore[arg-type]
    )
    probe = np.array([
        [np.nan, 1.0],
        [1.0, 2.0],
        [2.0, np.nan],
        [0.5, np.inf],
        [np.inf, -np.inf],
        [-np.inf, 0.0],
    ], dtype=np.float64)
    got = fit.directional_signal(probe)
    if standardization is None:
        exp_a = np.array([np.nan, 1.0, 2.0, 0.5, np.nan, np.nan])
        exp_b = np.array([1.0, 2.0, np.nan, np.nan, np.nan, 0.0])
    else:
        exp_a = np.array([np.nan, 0.0, 1.0, -1.0, np.nan, np.nan])
        exp_b = np.full(len(probe), np.nan)
    np.testing.assert_array_equal(np.isnan(got[:, 0]), np.isnan(exp_a))
    np.testing.assert_array_equal(np.isnan(got[:, 1]), np.isnan(exp_b))
    np.testing.assert_allclose(got[np.isfinite(exp_a), 0], exp_a[np.isfinite(exp_a)], **ARRAY_TOL)
    np.testing.assert_allclose(got[np.isfinite(exp_b), 1], exp_b[np.isfinite(exp_b)], **ARRAY_TOL)
    # Overflow-safe check on extreme finite bounds.
    if standardization is not None:
        extreme = QuantileFit(
            assets=("A",),
            instruments=(InstrumentFit(edges=(-1.6e308, 0.0, 1.6e308), center=0.0, scale=1.6e308),),
            n_quantiles=2,
            direction=1,
            standardization=standardization,  # type: ignore[arg-type]
        ).directional_signal(np.array([[-1.6e308], [0.0], [1.6e308]], dtype=np.float64))
        np.testing.assert_array_equal(extreme[:, 0], [-1.0, 0.0, 1.0])


@pytest.mark.parametrize("standardization", ["zscore", "median_mad"])
def test_nere3720_p1_7_time_series_eval_preserves_positions_and_i1_i4(standardization: str) -> None:
    """NERE-3720 P1-7 (I1/I4): NaN directional_signal preserves time-series positions, accuracy, and prefix invariance."""
    from backtest_and_analysis.evaluation.split import SplitConfig, evaluate_splits

    times = pd.date_range("2025-01-02 14:30Z", periods=8, freq="1h")
    entries = np.repeat(times.tz_localize(None).to_numpy()[:, None], 2, axis=1)
    exits = entries + np.timedelta64(1, "h")
    # Asset A has training center=1.0; asset B is all-NaN in train (center=None) and re-enters in OOS.
    base_factor = np.array([
        [0.0, np.nan],
        [1.0, np.nan],
        [2.0, np.nan],
        [1.0, np.nan],
        [np.nan, 5.0],
        [1.0, 6.0],
        [2.0, -3.0],
        [0.5, 4.0],
    ], dtype=np.float64)
    base_ret = np.array([
        [-0.01, 0.02],
        [0.01, 0.02],
        [0.02, 0.02],
        [-0.01, 0.02],
        [0.03, 0.03],
        [0.02, 0.02],
        [0.04, -0.02],
        [-0.02, 0.01],
    ], dtype=np.float64)

    def _run(factor: np.ndarray, ret: np.ndarray):
        idx = pd.MultiIndex.from_product([times, ["A", "B"]], names=["time", "asset"])
        panel = EvaluationPanel.from_long(pd.DataFrame({"factor": factor.ravel(), 1: ret.ravel()}, index=idx))
        return evaluate_splits(
            panel, SplitConfig(times[3], times[4]), mode="time_series",
            signal_available_at=times, entry_timestamps={1: entries}, exit_timestamps={1: exits},
            n_quantiles=2, direction=1, standardization=standardization,  # type: ignore[arg-type]
            block_length=1, n_boot=8, min_valid_replicates=4, seed=7,
        )

    res = _run(base_factor, base_ret)
    oos = res["oos"].statistics
    dir_a = oos.horizons[1].instruments["A"].direction
    dir_b = oos.horizons[1].instruments["B"].direction
    # Asset A OOS rows: [NaN (excluded), 1.0 (tie -> 0.0 abstain), 2.0 (+1 hit), 0.5 (-1 hit)] -> 2/2.
    assert (dir_a.hits, dir_a.denominator) == (2, 2)
    # Asset B has center=None -> directional_signal is NaN -> flat/abstain (0/0).
    assert (dir_b.hits, dir_b.denominator) == (0, 0)
    pm = oos.portfolio_metrics
    assert pm is not None
    pm_a, pm_b = pm.instruments["A"], pm.instruments["B"]
    assert pm_a.status == "ok" and pm_a.long_short_count.long_min == 0
    assert pm_b.long_short_count.long_mean == 0.0 and pm_b.long_short_count.short_mean == 0.0
    # I1 prefix invariance: perturbing OOS factors/returns must not alter train fit or train stats.
    pert_factor = base_factor.copy()
    pert_factor[4:, :] = np.array([[1e6, -1e6], [np.nan, 1e6], [-1e6, np.nan], [1e6, 1e6]])
    pert_ret = base_ret.copy()
    pert_ret[4:, :] = -9.0
    res_pert = _run(pert_factor, pert_ret)
    assert res["oos"].fit_identity == res_pert["oos"].fit_identity
    assert res["train"].statistics.horizons[1].instruments["A"].direction == res_pert["train"].statistics.horizons[1].instruments["A"].direction


@pytest.mark.parametrize(
    ("raw_values", "index"),
    [
        pytest.param([0.1, 0.2, 0.3], [10, 20, 30], id="nonzero_int_index"),
        pytest.param([-0.2, 0.0, 0.4], ["d1", "d2", "d3"], id="string_index"),
        pytest.param([0.2], [10], id="single_nonzero_index"),
        pytest.param([0.2, 0.2], [10, 20], id="constant_nonzero_index"),
        pytest.param([], [], id="empty_series"),
    ],
)
def test_nere3880_ic_summary_non_default_series_index_parity(
    raw_values: list[float],
    index: list[object],
) -> None:
    """NERE-3880 #28: _ic_summary coerces Series/ArrayLike via np.asarray and matches ndarray field-by-field."""
    from backtest_and_analysis.evaluation.cross_section import _ic_summary

    arr = np.asarray(raw_values, dtype=np.float64)
    ser = pd.Series(raw_values, index=index, dtype=np.float64)
    expected = asdict(_ic_summary(arr))
    for candidate in (ser, raw_values):
        actual = asdict(_ic_summary(candidate))
        assert actual.keys() == expected.keys()
        for field, exp_val in expected.items():
            act_val = actual[field]
            if isinstance(exp_val, float) and np.isnan(exp_val):
                assert isinstance(act_val, float) and np.isnan(act_val), field
            elif isinstance(exp_val, float):
                assert act_val == pytest.approx(exp_val, **TOL), field
            else:
                assert act_val == exp_val, field
