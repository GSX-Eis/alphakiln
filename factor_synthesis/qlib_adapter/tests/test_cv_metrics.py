# -*- coding: utf-8 -*-
"""
Test suite for CV metric evaluator.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd
import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from factor_synthesis.qlib_adapter.cv_metrics import CVMetricEvaluator


def create_synthetic_cv_data(
    n_dates: int = 30,
    n_stocks: int = 20,
    seed: int = 42,
) -> tuple:
    """
    Create synthetic predictions/returns with positive long-short signal.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_dates, freq="D")
    stocks = [f"S{i:04d}" for i in range(n_stocks)]

    index = pd.MultiIndex.from_product(
        [dates, stocks], names=["datetime", "instrument"]
    )

    base = np.tile(np.linspace(-1, 1, n_stocks), n_dates)
    y_true = base + rng.normal(scale=0.05, size=len(index))
    y_pred = y_true + rng.normal(scale=0.02, size=len(index))

    return y_pred, y_true, index.get_level_values(0)


class TestCVMetricEvaluator(unittest.TestCase):
    """Test deflated Sharpe and GT-Score metrics."""

    def test_deflated_sharpe_penalizes_multiple_trials(self):
        y_pred, y_true, dates = create_synthetic_cv_data()
        cfg = {"top_k_size": 5, "target_period": 1}

        evaluator_low = CVMetricEvaluator("deflated_sharpe", cfg, n_trials=1)
        evaluator_high = CVMetricEvaluator("deflated_sharpe", cfg, n_trials=200)

        score_low = evaluator_low.evaluate(y_pred, y_true, dates)
        score_high = evaluator_high.evaluate(y_pred, y_true, dates)

        self.assertTrue(0.0 <= score_low <= 1.0)
        self.assertTrue(0.0 <= score_high <= 1.0)
        self.assertGreaterEqual(score_low, score_high)

    def test_gt_score_is_finite(self):
        y_pred, y_true, dates = create_synthetic_cv_data()
        cfg = {"top_k_size": 5, "target_period": 1}

        evaluator = CVMetricEvaluator("gt_score", dict(cfg, frequency="1d"))
        score = evaluator.evaluate(y_pred, y_true, dates)

        self.assertTrue(np.isfinite(score))
        self.assertGreater(score, -1.0)


def _reference_long_short_daily_diff(df: pd.DataFrame, top_k: int) -> pd.Series | None:
    """Stateless per-day reference oracle for M5 long-short half-shrinking."""
    out: dict[object, float] = {}
    for day, group in df.groupby("date", sort=True, observed=True):
        valid = group.dropna(subset=["y_pred", "y_true"])
        n = len(valid)
        k_eff = min(int(top_k), n // 2)
        if k_eff < 1:
            continue
        ranks = valid["y_pred"].rank(method="first", ascending=False)
        long_mask = ranks <= k_eff
        short_mask = ranks > (n - k_eff)
        assert not bool((long_mask & short_mask).any())
        out[day] = float(valid.loc[long_mask, "y_true"].mean() - valid.loc[short_mask, "y_true"].mean())
    if not out:
        return None
    return pd.Series(out, dtype=float)


def _reference_score_weighted_return(df: pd.DataFrame, top_pct: float) -> float:
    """Stateless per-day reference oracle for M6 score-weighted top-K return."""
    daily: list[float] = []
    for _, group in df.groupby("date", sort=True, observed=True):
        valid = group.dropna(subset=["y_pred", "y_true"])
        if valid.empty:
            continue
        threshold = float(valid["y_pred"].quantile(1.0 - top_pct))
        excess = np.maximum(valid["y_pred"].to_numpy(dtype=float) - threshold, 0.0)
        total_excess = float(excess.sum())
        if total_excess <= 1e-8:
            continue
        weights = excess / total_excess
        daily.append(float(np.dot(valid["y_true"].to_numpy(dtype=float), weights)))
    if not daily:
        return float("-inf")
    return float(np.mean(daily))


@pytest.mark.parametrize(
    "case_id,top_k,y_pred,y_true,expected_diff",
    [
        # C1: even small cross-section n=6, top_k=4 -> k_eff=3, zero overlap
        (
            "nere3596_c1_even_n6_topk4",
            4,
            [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            [0.06, 0.05, 0.04, 0.03, 0.02, 0.01],
            0.03,
        ),
        # C2: odd small cross-section n=5, top_k=4 -> k_eff=2, median rank 3 excluded
        (
            "nere3596_c2_odd_n5_topk4",
            4,
            [5.0, 4.0, 3.0, 2.0, 1.0],
            [0.05, 0.04, 1.00, 0.02, 0.01],
            0.03,
        ),
        # C2: minimal valid cross-section n=2, top_k=4 -> k_eff=1
        (
            "nere3596_c2_min_n2_topk4",
            4,
            [2.0, 1.0],
            [0.10, 0.02],
            0.08,
        ),
        # C3: large cross-section n=10, top_k=4 -> k_eff=4, no regression
        (
            "nere3596_c3_large_n10_topk4",
            4,
            [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            [0.10, 0.09, 0.08, 0.07, 0.50, -0.50, 0.04, 0.03, 0.02, 0.01],
            0.06,
        ),
        # C3: tied predictions on small cross-section n=6, top_k=4 -> disjoint ranks
        (
            "nere3596_c3_tied_all_equal_n6",
            4,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.06, 0.05, 0.04, 0.03, 0.02, 0.01],
            0.03,
        ),
        # C3: partial ties on odd small cross-section n=5, top_k=4 -> median excluded
        (
            "nere3596_c3_tied_partial_n5",
            4,
            [2.0, 2.0, 2.0, 1.0, 1.0],
            [0.05, 0.04, 0.99, 0.02, 0.01],
            0.03,
        ),
    ],
    ids=lambda val: val if isinstance(val, str) and val.startswith("nere3596_") else None,
)
def test_m5_long_short_half_shrinking_and_zero_overlap(
    case_id, top_k, y_pred, y_true, expected_diff
):
    """NERE-3596 M5 (C1/C2/C3): small cross-sections shrink k_eff to n//2 with zero overlap."""
    evaluator = CVMetricEvaluator("sharpe", {"frequency": "1d", "top_k_size": top_k, "target_period": 1})
    df = pd.DataFrame({
        "y_pred": np.asarray(y_pred, dtype=float),
        "y_true": np.asarray(y_true, dtype=float),
        "date": [pd.Timestamp("2024-01-02")] * len(y_pred),
    })

    daily_diff = evaluator._compute_long_short_daily_diff(df)
    ref = _reference_long_short_daily_diff(df, top_k)

    assert daily_diff is not None and ref is not None
    assert len(daily_diff) == 1
    assert daily_diff.iloc[0] == pytest.approx(expected_diff, abs=1e-12)
    assert daily_diff.iloc[0] == pytest.approx(ref.iloc[0], abs=1e-12)


@pytest.mark.parametrize(
    "metric",
    ["sharpe", "deflated_sharpe", "gt_score"],
)
def test_m5_skips_single_asset_days_and_returns_neg_inf_when_all_invalid(metric):
    """NERE-3596 M5 (C2): n<2 days are skipped without 0.0 dilution; all-invalid returns -inf."""
    evaluator = CVMetricEvaluator(metric, {"frequency": "1d", "top_k_size": 4, "target_period": 1})

    # Mixed panel: 2 valid days (n=4) + 1 single-asset day (n=1)
    d1, d2, d3 = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    df_valid_only = pd.DataFrame({
        "y_pred": [4.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0],
        "y_true": [0.05, 0.03, 0.01, -0.01, 0.08, 0.06, 0.02, 0.00],
        "date": [d1] * 4 + [d2] * 4,
    })
    df_with_n1 = pd.concat(
        [
            df_valid_only,
            pd.DataFrame({"y_pred": [10.0], "y_true": [0.50], "date": [d3]}),
        ],
        ignore_index=True,
    )

    diff_with_n1 = evaluator._compute_long_short_daily_diff(df_with_n1)
    diff_valid = evaluator._compute_long_short_daily_diff(df_valid_only)
    assert diff_with_n1 is not None and diff_valid is not None
    assert list(diff_with_n1.index) == [d1, d2]
    pd.testing.assert_series_equal(diff_with_n1, diff_valid, check_names=False)

    score_with_n1 = evaluator.evaluate(
        df_with_n1["y_pred"].to_numpy(),
        df_with_n1["y_true"].to_numpy(),
        df_with_n1["date"].to_numpy(),
    )
    score_valid = evaluator.evaluate(
        df_valid_only["y_pred"].to_numpy(),
        df_valid_only["y_true"].to_numpy(),
        df_valid_only["date"].to_numpy(),
    )
    assert np.isfinite(score_with_n1)
    assert score_with_n1 == pytest.approx(score_valid, abs=1e-12)

    # All days n < 2 -> _compute_long_short_daily_diff is None and metric is -inf
    all_n1_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    all_n1_df = pd.DataFrame({
        "y_pred": [1.0, 2.0, 3.0],
        "y_true": [0.05, -0.02, 0.03],
        "date": all_n1_dates,
    })
    assert evaluator._compute_long_short_daily_diff(all_n1_df) is None
    all_n1_score = evaluator.evaluate(
        all_n1_df["y_pred"].to_numpy(),
        all_n1_df["y_true"].to_numpy(),
        all_n1_df["date"].to_numpy(),
    )
    assert all_n1_score == float("-inf")
    assert not np.isfinite(all_n1_score)

    with pytest.raises(ValueError, match="top_k_size"):
        CVMetricEvaluator(metric, {"top_k_size": 0, "target_period": 1})


def test_m5_bottom_truncation_interaction_prevents_overlap():
    """NERE-3596 M5 (C3): bottom truncation reducing n=10 to n=6 (< 2*top_k) still shrinks k_eff=3."""
    cfg = {
        "top_k_size": 4,
        "target_period": 1,
        "eval_truncate_bottom_pct": 0.4,
    }
    evaluator = CVMetricEvaluator("sharpe", dict(cfg, frequency="1d"))
    d1, d2 = pd.to_datetime(["2024-01-02", "2024-01-03"])
    y_pred = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1] * 2, dtype=float)
    # After 40% bottom truncation on [10..1] (quantile 0.4 = 4.6), remaining 6 are [10,9,8,7,6,5]
    # Day 1 top-3=[0.06,0.05,0.04], bottom-3=[0.03,0.02,0.01] -> diff=0.03
    # Day 2 top-3=[0.12,0.10,0.08], bottom-3=[0.04,0.02,0.00] -> diff=0.08
    y_true = np.array(
        [0.06, 0.05, 0.04, 0.03, 0.02, 0.01, -0.5, -0.5, -0.5, -0.5]
        + [0.12, 0.10, 0.08, 0.04, 0.02, 0.00, -0.5, -0.5, -0.5, -0.5],
        dtype=float,
    )
    dates = np.array([d1] * 10 + [d2] * 10)

    df = pd.DataFrame({"y_pred": y_pred, "y_true": y_true, "date": dates})
    truncated = evaluator._truncate_bottom(df)
    assert list(truncated.groupby("date").size()) == [6, 6]

    daily_diff = evaluator._compute_long_short_daily_diff(truncated)
    assert daily_diff is not None
    np.testing.assert_allclose(daily_diff.to_numpy(), [0.03, 0.08], atol=1e-12)

    expected_sharpe = (np.mean([0.03, 0.08]) / np.std([0.03, 0.08], ddof=1)) * np.sqrt(252.0)
    assert evaluator.evaluate(y_pred, y_true, dates) == pytest.approx(expected_sharpe, rel=1e-12)


@pytest.mark.parametrize(
    "case_id,metric,y_pred,y_true,dates_raw,expected",
    [
        # C4: constant prediction day skipped without diluting valid day return 0.10
        (
            "nere3596_c4_skip_constant_day_top_k",
            "top_k",
            [0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
            [0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.10],
            ["2024-01-02"] * 5 + ["2024-01-03"] * 5,
            0.10,
        ),
        # C4: topk_return alias and near-zero excess <= 1e-8 skipped
        (
            "nere3596_c4_skip_tiny_excess_alias",
            "topk_return",
            [1.0, 1.0, 1.0, 1.0, 1.0 + 1e-10, 1.0, 2.0, 3.0, 4.0, 5.0],
            [0.50, 0.50, 0.50, 0.50, 0.50, 0.0, 0.0, 0.0, 0.0, 0.10],
            ["2024-01-02"] * 5 + ["2024-01-03"] * 5,
            0.10,
        ),
        # C5-1: legitimate zero-return day with differentiated predictions is preserved
        (
            "nere3596_c5_keep_legitimate_zero_return_day",
            "top_k",
            [1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10],
            ["2024-01-02"] * 5 + ["2024-01-03"] * 5,
            0.05,
        ),
        # C5-2: all days constant -> -inf (same missing sentinel as _compute_ic)
        (
            "nere3596_c5_all_constant_returns_neg_inf",
            "top_k",
            [0.5, 0.5, 0.5, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0, 2.0],
            [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
            ["2024-01-02"] * 5 + ["2024-01-03"] * 5,
            float("-inf"),
        ),
    ],
    ids=lambda val: val if isinstance(val, str) and val.startswith("nere3596_") else None,
)
def test_m6_score_weighted_skips_zero_weight_days(
    case_id, metric, y_pred, y_true, dates_raw, expected
):
    """NERE-3596 M6 (C4/C5): score_weighted skips zero-weight days and returns -inf if all invalid."""
    cfg = {"cv_weight_mode": "score_weighted", "cv_top_pct": 0.2, "top_k_size": 2}
    evaluator = CVMetricEvaluator(metric, cfg)
    dates = pd.to_datetime(dates_raw)
    score = evaluator.evaluate(
        np.asarray(y_pred, dtype=float),
        np.asarray(y_true, dtype=float),
        dates,
    )

    if np.isinf(expected):
        assert score == float("-inf")
        assert not np.isfinite(score)
        ic_score = CVMetricEvaluator("ic", cfg).evaluate(
            np.asarray(y_pred, dtype=float),
            np.asarray(y_true, dtype=float),
            dates,
        )
        assert score == ic_score
    else:
        assert score == pytest.approx(expected, abs=1e-12)

    # Categorical date dtype must not re-materialize skipped days as 0.0
    cat_score = evaluator.evaluate(
        np.asarray(y_pred, dtype=float),
        np.asarray(y_true, dtype=float),
        pd.Categorical(dates_raw),
    )
    if np.isinf(expected):
        assert cat_score == float("-inf")
    else:
        assert cat_score == pytest.approx(expected, abs=1e-12)


def test_m5_m6_invariants_i1_prefix_and_i4_dynamic_cross_section():
    """NERE-3596 (C6 / I1 / I4): prefix invariance and dynamic sparse re-entry match isolated oracle."""
    # Construct a 6-day panel with dynamic cross-section sizes (I4: dropout, n=1, constant day, re-entry)
    days = pd.date_range("2024-02-01", periods=6, freq="B")
    rows = [
        # Day 0: n=8 (normal)
        *[(days[0], f"S{i}", float(8 - i), 0.01 * (8 - i)) for i in range(8)],
        # Day 1: n=5 (shrinks below 2*top_k=8 -> k_eff=2)
        *[(days[1], f"S{i}", float(5 - i), 0.02 * (5 - i)) for i in range(5)],
        # Day 2: n=1 (suspended/delisted -> skipped in both M5 and M6)
        (days[2], "S0", 3.0, 0.99),
        # Day 3: n=6 constant prediction (valid for M5 tie-breaking, skipped in M6)
        *[(days[3], f"S{i}", 0.5, 0.01 * (6 - i)) for i in range(6)],
        # Day 4: n=8 re-entry (full universe restored)
        *[(days[4], f"S{i}", float(8 - i), 0.015 * (8 - i)) for i in range(8)],
        # Day 5: n=6 small cross-section
        *[(days[5], f"S{i}", float(6 - i), 0.03 * (6 - i)) for i in range(6)],
    ]
    full_df = pd.DataFrame(rows, columns=["date", "instrument", "y_pred", "y_true"])

    # I4: Vectorized M5 & M6 match stateless day-by-day isolated oracle
    ls_eval = CVMetricEvaluator("sharpe", {"frequency": "1d", "top_k_size": 4, "target_period": 1})
    sw_eval = CVMetricEvaluator(
        "top_k", {"cv_weight_mode": "score_weighted", "cv_top_pct": 0.25, "top_k_size": 4}
    )

    daily_diff_full = ls_eval._compute_long_short_daily_diff(full_df)
    ref_diff_full = _reference_long_short_daily_diff(full_df, top_k=4)
    assert daily_diff_full is not None and ref_diff_full is not None
    assert days[2] not in daily_diff_full.index  # n=1 day skipped
    pd.testing.assert_series_equal(daily_diff_full, ref_diff_full, check_names=False)

    sw_score_full = sw_eval.evaluate(
        full_df["y_pred"].to_numpy(),
        full_df["y_true"].to_numpy(),
        full_df["date"].to_numpy(),
    )
    sw_ref_full = _reference_score_weighted_return(full_df, top_pct=0.25)
    assert sw_score_full == pytest.approx(sw_ref_full, abs=1e-12)

    # I1: Prefix invariance under both truncation and future extreme/constant corruption
    cutoff = days[3]
    prefix_df = full_df[full_df["date"] <= cutoff].copy()
    corrupted_df = full_df.copy()
    future_mask = corrupted_df["date"] > cutoff
    corrupted_df.loc[future_mask, "y_pred"] = 1e6  # constant extreme future predictions
    corrupted_df.loc[future_mask, "y_true"] = -1e6

    diff_prefix = ls_eval._compute_long_short_daily_diff(prefix_df)
    diff_corrupted = ls_eval._compute_long_short_daily_diff(corrupted_df)
    assert diff_prefix is not None and diff_corrupted is not None
    pd.testing.assert_series_equal(
        diff_prefix,
        daily_diff_full.loc[daily_diff_full.index <= cutoff],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        diff_prefix,
        diff_corrupted.loc[diff_corrupted.index <= cutoff],
        check_names=False,
    )

    # For M6: appending future constant-prediction days (total_excess <= 1e-8) leaves prefix score invariant
    sw_prefix = sw_eval.evaluate(
        prefix_df["y_pred"].to_numpy(),
        prefix_df["y_true"].to_numpy(),
        prefix_df["date"].to_numpy(),
    )
    sw_with_const_future = sw_eval.evaluate(
        corrupted_df["y_pred"].to_numpy(),
        corrupted_df["y_true"].to_numpy(),
        corrupted_df["date"].to_numpy(),
    )
    assert sw_with_const_future == pytest.approx(sw_prefix, abs=1e-12)


if __name__ == "__main__":
    unittest.main()


def test_return_keys_preserve_prefix_and_reentry():
    from factor_synthesis.qlib_adapter.cv_metrics import aligned_returns

    days = pd.bdate_range("2024-03-01", periods=16)
    keys = pd.MultiIndex.from_product([days, list("ABC")], names=["datetime", "instrument"])
    raw = pd.Series(np.arange(len(keys)) / 1000, index=keys)
    raw = raw.drop([(day, "A") for day in days[5:10]])
    raw.loc[(days[3], "B")] = -np.inf
    evaluator = CVMetricEvaluator("top_k", {"top_k_size": 1})
    predictions = np.tile([2., 2., 1.], len(days))
    expected = [raw.get((day, "A"), raw[day, "B"]) for day in days]
    for seed in range(20):
        cutoff = days[7 + seed % 8]
        prefix = keys[keys.get_level_values(0) <= cutoff]
        shuffled = raw.sample(frac=1, random_state=seed)
        future = shuffled.index.get_level_values(0) > cutoff
        before = aligned_returns(shuffled[~future], prefix)
        shuffled.loc[future] = 1e6
        actual = aligned_returns(shuffled, keys)[:len(prefix)]
        np.testing.assert_equal(actual, before)
        assert np.isnan(actual[10])
        dates = prefix.get_level_values(0)
        score = evaluator.evaluate(predictions[:len(prefix)], actual, dates)
        assert score == pytest.approx(np.mean(expected[:dates.nunique()]))


def test_r2_is_scale_invariant_for_nonconstant_truth():
    evaluator = CVMetricEvaluator("r2", {})
    dates = np.zeros(5)
    for scale in np.geomspace(1e-200, 1e150, 20).tolist() + [1e-10]:
        truth = np.arange(5.) * scale
        assert evaluator.evaluate(truth, truth, dates) == 1.
        assert evaluator.evaluate(truth + scale, truth, dates) == pytest.approx(.5)
        assert evaluator.evaluate(truth, np.full(5, scale), dates) == 0.


def test_nere3886_regression_r2_sample_weight_matches_sklearn():
    from sklearn.metrics import r2_score
    from factor_synthesis.qlib_adapter.cv_metrics import regression_r2

    y_true = np.array([1.0, 2.0, 3.0, 4.0, 50.0])
    y_pred = np.array([1.1, 1.9, 3.1, 3.9, 0.0])

    # Downweighting the outlier validation point matches sklearn within 1e-12.
    for weights in (
        np.array([1.0, 1.0, 1.0, 1.0, 0.01]),
        np.array([1.0, 2.0, 3.0, 4.0, 0.0]),
        np.array([0.5, 1.5, 2.5, 3.5, 1e-4]) * 1e4,
    ):
        actual = regression_r2(y_true, y_pred, sample_weight=weights)
        expected = float(r2_score(y_true, y_pred, sample_weight=weights))
        assert actual == pytest.approx(expected, abs=1e-12)

    # Weight scale invariance & extreme target scale invariance.
    w = np.array([1.0, 2.0, 3.0, 4.0, 0.01])
    assert regression_r2(y_true, y_pred, sample_weight=w) == pytest.approx(
        regression_r2(y_true, y_pred, sample_weight=w * 7.5), abs=1e-12
    )
    assert regression_r2(y_true * 1e-100, y_pred * 1e-100, sample_weight=w) == pytest.approx(
        regression_r2(y_true, y_pred, sample_weight=w), abs=1e-12
    )

    # Constant active targets, all-zero weights, and invalid weight validation.
    assert regression_r2(np.array([2.0, 2.0, 99.0]), np.array([2.0, 2.0, 0.0]), sample_weight=[1.0, 1.0, 0.0]) == 1.0
    assert regression_r2(np.array([2.0, 2.0, 99.0]), np.array([2.0, 3.0, 0.0]), sample_weight=[1.0, 1.0, 0.0]) == 0.0
    assert np.isnan(regression_r2(y_true, y_pred, sample_weight=np.zeros_like(y_true)))
    for bad_w in ([-1.0, 1.0, 1.0, 1.0, 1.0], [np.nan, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0]):
        with pytest.raises(ValueError, match="sample_weight"):
            regression_r2(y_true, y_pred, sample_weight=bad_w)


@pytest.mark.parametrize("metric", ["mse", "rmse", "ic", "top_k", "topk_return", "deflated_sharpe", "net_topk_dsr"])
@pytest.mark.parametrize(
    "cfg",
    [
        {"frequency": "5m"},
        {"frequency": "1w"},
        {"frequency": "1d", "periods_per_year": 252, "label_definition": {"mode": "next_rebalance_close"}},
    ],
)
def test_nere3886_cv_evaluator_non_annualized_and_rmse_truncation(metric: str, cfg: dict):
    dates = pd.to_datetime(["2025-01-02"] * 6 + ["2025-01-03"] * 6)
    instruments = np.tile([f"S{i}" for i in range(6)], 2)
    y_pred = np.tile(np.arange(6.0), 2)
    y_true = np.tile(np.array([50.0, -50.0, 40.0, 3.0, 4.0, 5.0]), 2)
    evaluator = CVMetricEvaluator(metric, cfg)
    score = evaluator.evaluate(y_pred, y_true, dates, instruments)
    assert np.isfinite(score)

    if metric in ("mse", "rmse") and cfg == {"frequency": "5m"}:
        eval_trunc = CVMetricEvaluator(metric, {"eval_truncate_bottom_pct": 0.5})
        trunc_score = eval_trunc.evaluate(y_pred, y_true, dates, instruments)
        assert trunc_score == pytest.approx(0.0, abs=1e-12)
        assert trunc_score > score
        assert CVMetricEvaluator(metric, {"eval_truncate_bottom_pct": None}).truncate_bottom_pct == 0.0
        with pytest.raises(ValueError, match="eval_truncate_bottom_pct"):
            CVMetricEvaluator(metric, {"eval_truncate_bottom_pct": True})
