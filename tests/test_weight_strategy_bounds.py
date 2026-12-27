"""Portfolio limits must hold after final normalization."""
import numpy as np
import pandas as pd
import pytest

from factor_synthesis.weighting import get_weight_strategy


@pytest.mark.parametrize('method', ['score', 'rank', 'softmax'])
@pytest.mark.parametrize('scores', [[100., 1., 0., -1., -2.], [1.] * 5, [10000., 0., 0., 0., 0.], [1e308, 1., 0., -1., -1e308]])
@pytest.mark.parametrize('minimum', [0., .05, .2])
def test_feasible_bounds_are_preserved(method, scores, minimum):
    values = pd.Series(scores, index=list('ABCDE'))
    weights = get_weight_strategy(method, dict(top_pct=1, min_weight=minimum, max_weight=.3)).calculate_weights(values)
    assert weights.sum() == pytest.approx(1)
    assert weights.max() <= .3 + 1e-12
    assert weights.min() >= minimum - 1e-12
    assert weights.index.is_unique
    assert set(weights.index) <= set(values.index)
    assert np.isfinite(weights).all()


@pytest.mark.parametrize('method', ['score', 'rank', 'softmax'])
@pytest.mark.parametrize('options', [dict(top_pct=.4, max_weight=.3), dict(min_weight=.21, max_weight=.4)])
def test_infeasible_limits_fail_instead_of_being_overridden(method, options):
    config = dict(top_pct=1, min_weight=0, max_weight=1)
    config.update(options)
    with pytest.raises(ValueError, match='Infeasible'):
        get_weight_strategy(method, config).calculate_weights(pd.Series([5., 4., 3., 2., 1.]))


@pytest.mark.parametrize('method', ['score', 'rank', 'softmax'])
def test_selection_and_empty_input(method):
    strategy = get_weight_strategy(method, dict(top_pct=.5, max_weight=.3, min_weight=.01))
    assert strategy.calculate_weights(pd.Series(dtype=float)).empty
    weights = strategy.calculate_weights(pd.Series(range(10)))
    assert set(weights.index) == set(range(5, 10))
    assert weights.sum() == pytest.approx(1)


@pytest.mark.parametrize("top,bottom,expected", [
    (0., .2, [.5, 1., 1., 1., 1.]),
    (0., 1., [.5] * 5),
    (0., 0., [1.] * 5),
    (1., 0., [5.] * 5),
    (.25, .25, [.5, 1., 1., 5., 5.]),
])
def test_sample_quantile_buckets_and_prefix(top, bottom, expected):
    from factor_synthesis.pipeline.sample_weighting import _quantile_weights, compute_return_based_weights

    cfg = dict(top_pct=top, bottom_pct=bottom)
    config = dict(sample_weight_method="quantile", sample_weight_config=cfg)
    y = np.arange(1., 6.)
    np.testing.assert_array_equal(_quantile_weights(y, cfg), expected)
    index = pd.MultiIndex.from_product([[1, 2], list("ABCDE")])
    for future in (y, -y, np.ones_like(y)):
        weights = compute_return_based_weights(np.r_[y, future], index, config)
        np.testing.assert_allclose(weights[:5], expected / np.mean(expected))
        if top == .25 and np.ptp(future) == 0:
            np.testing.assert_array_equal(_quantile_weights(future, cfg), np.ones(5))


@pytest.mark.parametrize("temperature", [0., -5., np.inf, -np.inf, np.nan, .5])
@pytest.mark.parametrize("mode", ["panel", "singleton", "direct"])
def test_sample_softmax_temperature(temperature, mode):
    from factor_synthesis.pipeline.sample_weighting import _softmax_weights, compute_return_based_weights

    cfg = dict(temperature=temperature)
    y = np.array([0., 1.])

    def compute():
        if mode == "direct":
            return _softmax_weights(y, cfg)
        dates = [1, 2] if mode == "singleton" else [1, 1]
        index = pd.MultiIndex.from_arrays([dates, ["A", "B"]])
        return compute_return_based_weights(y, index, dict(sample_weight_method="softmax", sample_weight_config=cfg))

    if temperature == .5:
        expected = np.ones(2) if mode == "singleton" else 2 * np.array([1., np.exp(2)]) / (1 + np.exp(2))
        np.testing.assert_allclose(compute(), expected)
    else:
        with pytest.raises(ValueError, match="temperature"):
            compute()


@pytest.mark.parametrize("future", [[.02, -.03], [-.04, .08]])
def test_full_bottom_zero_preserves_cross_sectional_prefix(future):
    from factor_synthesis.pipeline.sample_weighting import compute_return_based_weights

    index = pd.MultiIndex.from_tuples([(1, "A"), (2, "A"), (2, "B")])
    labels = np.array([.01, *future])
    config = dict(sample_weight_method="quantile", sample_weight_config=dict(
        top_pct=0., bottom_pct=1., bottom_weight=0.,
    ))
    prefix = compute_return_based_weights(labels[:1], index[:1], config)
    weights = compute_return_based_weights(labels, index, config)
    np.testing.assert_array_equal(prefix, [1.])
    np.testing.assert_array_equal(weights[1:], [0., 0.])
    np.testing.assert_array_equal(weights[:1], prefix)


@pytest.mark.parametrize("k,scores", [
    (3, pd.Series([2., 1., np.nan, np.nan], index=list("ABCD"))),
    (1, pd.Series([1., -np.inf])),
    (1, pd.Series(["10", "2"])),
    (1, pd.Series([1., pd.NA], dtype="Float64")),
    (1, pd.Series([2., 1.], index=["A", "A"])),
    *((k, pd.Series([3., 2., 1.])) for k in (0, -1, 1.5, True)),
])
def test_equal_weight_rejects_invalid_selection(k, scores):
    with pytest.raises(ValueError, match="top_k|unique stock keys"):
        get_weight_strategy("equal", {"top_k": k}).calculate_weights(scores)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_equal_weight_exact_count_and_ties(k):
    strategy = get_weight_strategy("equal", {"top_k": k})
    assert strategy.calculate_weights(pd.Series(dtype=object)).empty
    scores = pd.Series({"A": 3., "B": 2., "C": 1.})
    expected = scores.iloc[:k]
    pd.testing.assert_series_equal(strategy.calculate_weights(scores),
                                   pd.Series(1 / len(expected), index=expected.index))
    tied = pd.Series(1., index=range(7))
    assert strategy.get_selected_stocks(tied) == list(range(k))
