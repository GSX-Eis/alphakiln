from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from utils.strategy_kernel import preprocess_cross_section_series, standardize_composite_scores


class _Loader:
    def __init__(self) -> None:
        self.requested: list[str] = []

    def load_factors(self, _date: str, stocks: list[str], factors: list[str]) -> pd.DataFrame:
        self.requested = list(stocks)
        values = {stock: float(int(stock[-1])) for stock in stocks}
        return pd.DataFrame({factors[0]: pd.Series(values)})


class _Booster:
    def predict(self, values: np.ndarray) -> np.ndarray:
        return values[:, 0]


def test_lgb_prediction_canonicalizes_dynamic_pool_stock_order() -> None:
    runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
    loader = _Loader()
    runner._factor_loader = loader
    runner._get_model_for_date = lambda _date: {
        "feature_names": ["factor"],
        "standardization_method": {"factor": "none"},
        "postprocess_cs_standardize": False,
    }
    runner._load_lgb_booster_for_date = lambda _date: _Booster()

    score, _, _ = runner._compute_lgb_prediction(
        "2024-01-02", ["S3", "S1", "S2", "S1"]
    )

    assert loader.requested == ["S1", "S2", "S3"]
    assert score.index.tolist() == ["S1", "S2", "S3"]


def test_shared_synthesis_score_cache_reuses_exact_result() -> None:
    shared_cache = {}
    expected_score = pd.Series([1.25, -0.5], index=["S1", "S2"])
    expected_processed = pd.DataFrame({"FactorA": [0.5, -0.5]}, index=["S1", "S2"])
    expected_raw = pd.DataFrame({"FactorA": [10.0, 20.0]}, index=["S1", "S2"])
    calls = 0

    first = VectorBTBacktestRunner({}, synthesis_score_cache=shared_cache)
    second = VectorBTBacktestRunner({}, synthesis_score_cache=shared_cache)

    def compute_once(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return expected_score, expected_processed, expected_raw

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("shared score cache was not used")

    first._compute_synthesis_score = compute_once
    second._compute_synthesis_score = fail_if_called

    actual_first = first._get_synthesis_score("2024-01-02", ["S1", "S2"])
    pd.testing.assert_series_equal(actual_first[0], expected_score, check_exact=True)
    pd.testing.assert_frame_equal(actual_first[1], expected_processed, check_exact=True)
    pd.testing.assert_frame_equal(actual_first[2], expected_raw, check_exact=True)
    actual_first[0].iloc[0] = 99.0
    actual_second = second._get_synthesis_score("2024-01-02", ["S1", "S2"])

    assert calls == 1
    pd.testing.assert_series_equal(actual_second[0], expected_score, check_exact=True)
    pd.testing.assert_frame_equal(
        actual_second[1], expected_processed, check_exact=True
    )
    pd.testing.assert_frame_equal(actual_second[2], expected_raw, check_exact=True)


@pytest.mark.parametrize("postprocess_setting", [True, None])
def test_lgb_replay_standardizes_return_scale_predictions_before_blending(
    postprocess_setting: bool | None,
) -> None:
    """[I5 C2] Return-scale O(0.01) predictions must be standardized BEFORE blending."""
    stocks = [f"S{i}" for i in range(1, 7)]
    # Return-scale model predictions O(0.01) move opposite to a heavily skewed original factor.
    raw_preds = np.array([-0.015, -0.008, -0.002, 0.003, 0.009, 0.014])
    blend_values = np.array([100.0, 20.0, 10.0, 5.0, 2.0, 1.0])
    frame = pd.DataFrame(
        {"f_feat": raw_preds, "f_blend": blend_values},
        index=stocks,
    )

    class _PanelLoader:
        def load_factors(self, _date: str, req_stocks: list[str], factors: list[str]) -> pd.DataFrame:
            return frame.reindex(index=req_stocks, columns=factors)

    class _ReturnScaleBooster:
        def predict(self, values: np.ndarray) -> np.ndarray:
            return values[:, 0]

    model_info: dict = {
        "feature_names": ["f_feat"],
        "standardization_method": {"f_feat": "none", "f_blend": "rank_zscore"},
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f_blend": 1.0},
    }
    if postprocess_setting is not None:
        model_info["postprocess_cs_standardize"] = postprocess_setting

    runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
    runner._factor_loader = _PanelLoader()
    runner._get_model_for_date = lambda _d: model_info
    runner._load_lgb_booster_for_date = lambda _d: _ReturnScaleBooster()

    score, _, _ = runner._compute_lgb_prediction("2024-01-02", stocks)

    expected_ml = standardize_composite_scores(pd.Series(raw_preds, index=stocks))
    expected_prior = preprocess_cross_section_series(
        pd.Series(blend_values, index=stocks), "rank_zscore"
    )
    expected = expected_ml * 0.5 + expected_prior * 0.5
    np.testing.assert_allclose(score.reindex(stocks), expected, rtol=0, atol=1e-12)
    # Without pre-blend standardization, corr(score, expected_prior) was > 0.999;
    # here opposing signals cancel cleanly instead of being swamped.
    assert abs(float(np.corrcoef(score.reindex(stocks), expected_prior)[0, 1])) < 0.5


def test_lgb_replay_respects_standardize_false_on_blend_weights() -> None:
    """[I5] When standardize=False, blend factors stay raw (matching _blend_with_original)."""
    stocks = ["S1", "S2", "S3", "S4"]
    frame = pd.DataFrame(
        {"f_feat": [0.01, 0.02, 0.03, 0.04], "f_blend": [10.0, 20.0, 30.0, 40.0]},
        index=stocks,
    )

    class _PanelLoader:
        def load_factors(self, _date: str, req_stocks: list[str], factors: list[str]) -> pd.DataFrame:
            return frame.reindex(index=req_stocks, columns=factors)

    class _Booster:
        def predict(self, values: np.ndarray) -> np.ndarray:
            return values[:, 0]

    runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
    runner._factor_loader = _PanelLoader()
    runner._get_model_for_date = lambda _d: {
        "feature_names": ["f_feat"],
        "standardization_method": {"f_feat": "none", "f_blend": "zscore"},
        "standardize": False,
        "postprocess_cs_standardize": True,
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f_blend": 1.0},
    }
    runner._load_lgb_booster_for_date = lambda _d: _Booster()

    score, _, _ = runner._compute_lgb_prediction("2024-01-02", stocks)
    expected_ml = standardize_composite_scores(frame["f_feat"])
    expected = expected_ml * 0.5 + frame["f_blend"] * 0.5
    np.testing.assert_allclose(score.reindex(stocks), expected, rtol=0, atol=1e-12)
