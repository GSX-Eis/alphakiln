from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.core.top10_utility import (
    TOP10_UTILITY_VERSION,
    filter_common_top10_context,
    prepare_top10_context,
    top10_net_utility,
)
from factor_synthesis.preselection import portfolio_boundary_strategy as strategy_module
from factor_synthesis.preselection.portfolio_boundary_strategy import (
    PortfolioBoundaryReplacementStrategy,
)


def test_factor_direction_is_learned_before_sleeve_packing() -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=3), ["a", "b"]],
        names=["date", "instrument"],
    )
    X = pd.DataFrame(
        {"positive": [1, 2, 1, 2, 1, 2], "negative": [2, 1, 2, 1, 2, 1]}, index=index
    )
    y = pd.Series(0.0, index=index)
    baseline = pd.Series(0.0, index=index)
    strategy = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "Factor1",
            "sleeve_count": 1,
            "max_factors_per_sleeve": 2,
            "max_intra_sleeve_similarity": 1.0,
            "min_fold_observations": 2,
            "selection_fraction": 1.0,
            "fallback_on_missing_baseline": False,
        }
    )

    def score(signal: pd.Series, *_args: pd.Series) -> dict[str, float | int]:
        contribution = (
            1.0 if np.all(signal.to_numpy()[::2] < signal.to_numpy()[1::2]) else -1.0
        )
        return {
            "gross_replacement_delta": contribution,
            "candidate_turnover": 0.0,
            "baseline_turnover": 0.0,
            "incremental_turnover": 0.0,
            "net_contribution": contribution,
            "rebalance_observations": 2,
            "complete_input_dates": 3,
        }

    strategy._score_signal = score  # type: ignore[method-assign]

    assert strategy.select(X, y, baseline_scores=baseline) == ["negative", "positive"]
    report = strategy.get_performance_report().set_index("name")
    assert report.loc["negative", "direction"] == -1
    assert report.loc["positive", "direction"] == 1


def test_no_positive_contribution_returns_empty_selection() -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=2), ["a", "b"]],
        names=["date", "instrument"],
    )
    X = pd.DataFrame({"negative": [1, 2, 2, 1]}, index=index)
    y = pd.Series(0.0, index=index)
    strategy = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "Factor1",
            "min_fold_observations": 2,
            "fallback_on_missing_baseline": False,
        }
    )
    strategy._score_signal = lambda *_args: {  # type: ignore[method-assign]
        "gross_replacement_delta": -1.0,
        "candidate_turnover": 0.0,
        "baseline_turnover": 0.0,
        "incremental_turnover": 0.0,
        "net_contribution": -1.0,
        "rebalance_observations": 2,
        "complete_input_dates": 2,
    }

    assert strategy.select(X, y, baseline_scores=y) == []


def test_mandatory_factor_is_kept_outside_top_sleeve() -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=2), ["a", "b"]],
        names=["date", "instrument"],
    )
    X = pd.DataFrame(
        {"mandatory": [1, 2, 1, 2], "optional": [2, 1, 2, 1]}, index=index
    )
    y = pd.Series(0.0, index=index)
    strategy = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "Factor1",
            "sleeve_count": 2,
            "max_factors_per_sleeve": 1,
            "min_fold_observations": 2,
            "selection_fraction": 0.5,
            "mandatory_factors": ["mandatory"],
        }
    )

    def score(signal: pd.Series, *_args: pd.Series) -> dict[str, float | int]:
        contribution = 2.0 if abs(signal.iloc[0]) == 1.0 else -1.0
        return {
            "gross_replacement_delta": contribution,
            "candidate_turnover": 0.0,
            "baseline_turnover": 0.0,
            "incremental_turnover": 0.0,
            "net_contribution": contribution,
            "rebalance_observations": 2,
            "complete_input_dates": 2,
        }

    strategy._score_signal = score  # type: ignore[method-assign]

    assert strategy.select(X, y, baseline_scores=y) == ["optional", "mandatory"]


def test_missing_parent_history_can_return_empty_selection() -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=2), ["a", "b"]],
        names=["date", "instrument"],
    )
    X = pd.DataFrame({"factor": [1, 2, 1, 2]}, index=index)
    y = pd.Series(0.0, index=index)
    strategy = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "parent",
            "empty_on_missing_baseline": True,
        }
    )

    assert strategy.select(X, y, baseline_scores=None) == []
    assert strategy.get_performance_report().attrs["fallback_reason"] == (
        "baseline scores unavailable"
    )


def test_residual_gamma_scores_the_deployed_parent_blend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=2), ["a", "b"]],
        names=["date", "instrument"],
    )
    signal = pd.Series([1.0, 2.0, 1.0, 2.0], index=index)
    returns = pd.Series(0.0, index=index)
    baseline = pd.Series([0.2, -0.2, 0.3, -0.3], index=index)
    seen: list[np.ndarray] = []
    dates = pd.DatetimeIndex(index.get_level_values("date").unique())
    monkeypatch.setattr(
        strategy_module, "prepare_top10_context", lambda *_args, **_kwargs: None
    )

    def utility(values, *_args, **_kwargs):
        seen.append(np.asarray(values))
        return 0.0, pd.Series([0.0, 0.0], index=dates), 0.0

    monkeypatch.setattr(strategy_module, "top10_net_utility", utility)
    strategy = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "parent",
            "residual_gamma": 0.1,
            "min_fold_observations": 2,
        }
    )

    strategy._score_signal(signal, returns, baseline)

    residual = signal.groupby(level="date").transform(
        lambda values: (values - values.mean()) / (values.std() + 1e-8)
    )
    np.testing.assert_allclose(seen[0], (baseline + 0.1 * residual).to_numpy())
    np.testing.assert_allclose(seen[1], baseline.to_numpy())


@pytest.mark.parametrize(
    (
        "case_id",
        "periods",
        "stocks",
        "top_k",
        "candidate_values",
        "baseline_values",
        "residual_gamma",
        "expected_obs",
        "expected_turnover",
    ),
    [
        pytest.param(
            "nere_3606_c1_single_stock_week_missing_candidate",
            3,
            ["A", "B"],
            1,
            [3.0, 1.0] * 3,
            [1.0, 0.0, np.nan, 1.0, 1.0, 0.0],
            1.0,
            2,
            0.25,
            id="C1-single-stock-week-missing-candidate",
        ),
        pytest.param(
            "nere_3606_c2_state_chain_continuity_i4_i6_residual",
            4,
            ["A", "B", "C"],
            1,
            [3.0, 2.0, 1.0] * 4,
            [
                3.0, 2.0, 1.0,
                np.nan, 5.0, np.nan,
                3.0, 2.0, 1.0,
                3.0, 2.0, 1.0,
            ],
            1.0,
            3,
            1.0 / 6.0,
            id="C2-state-chain-continuity-residual-i4-i6",
        ),
        pytest.param(
            "nere_3606_c2_state_chain_continuity_i6_nonfinite_week",
            4,
            ["A", "B", "C"],
            1,
            [
                3.0, 2.0, 1.0,
                np.inf, np.inf, np.inf,
                3.0, 2.0, 1.0,
                3.0, 2.0, 1.0,
            ],
            [
                3.0, 2.0, 1.0,
                1.0, 5.0, 0.0,
                3.0, 2.0, 1.0,
                3.0, 2.0, 1.0,
            ],
            None,
            3,
            1.0 / 6.0,
            id="C2-state-chain-continuity-nonfinite-week-i6",
        ),
        pytest.param(
            "nere_3606_r1_partial_top_k_coverage_i4_i6",
            3,
            ["A", "B", "C"],
            3,
            [3.0, 2.0, 1.0] * 3,
            [
                3.0, 2.0, 1.0,
                np.inf, 2.0, 1.0,
                3.0, 2.0, 1.0,
            ],
            None,
            2,
            0.25,
            id="C2-partial-top-k-coverage-i4-i6",
        ),
    ],
)
def test_common_rebalance_state_chain_prevents_spurious_turnover_gain(
    case_id: str,
    periods: int,
    stocks: list[str],
    top_k: int,
    candidate_values: list[float],
    baseline_values: list[float],
    residual_gamma: float | None,
    expected_obs: int,
    expected_turnover: float,
) -> None:
    del case_id
    index = pd.MultiIndex.from_product(
        [pd.date_range("2026-01-05", periods=periods, freq="W-MON"), stocks],
        names=["date", "instrument"],
    )
    selector = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "B",
            "top_k": top_k,
            "min_fold_observations": 2,
            "residual_gamma": residual_gamma,
            "turnover_cost_rate": 0.03,
        }
    )
    returns = pd.Series(0.0, index=index)
    baseline = pd.Series(baseline_values, index=index)
    signal = pd.Series(candidate_values, index=index)

    direct = selector._score_signal(signal, returns, baseline)
    assert direct is not None
    assert direct["rebalance_observations"] == expected_obs
    assert direct["candidate_turnover"] == pytest.approx(expected_turnover)
    assert direct["baseline_turnover"] == pytest.approx(expected_turnover)
    assert direct["incremental_turnover"] == pytest.approx(0.0)
    assert direct["gross_replacement_delta"] == pytest.approx(0.0)
    assert direct["net_contribution"] == pytest.approx(0.0)

    if np.all(np.isfinite(candidate_values)):
        factors = pd.DataFrame({"candidate": candidate_values}, index=index)
        assert selector.select(factors, returns, baseline_scores=baseline) == []
        report = selector.get_performance_report()
        row = report[report["record_type"] == "factor"].iloc[0]
        assert row["rebalance_observations"] == expected_obs
        assert row["candidate_turnover"] == pytest.approx(expected_turnover)
        assert row["baseline_turnover"] == pytest.approx(expected_turnover)
        assert row["incremental_turnover"] == pytest.approx(0.0)
        assert row["gross_replacement_delta"] == pytest.approx(0.0)
        assert row["net_contribution"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("signal_values", "baseline_values", "residual_gamma"),
    [
        pytest.param(
            [3.0, 1.0, 3.0, 1.0, 3.0, 1.0],
            [1.0, 0.0, np.nan, 1.0, np.nan, 1.0],
            1.0,
            id="C3-one-common-rebalance-week",
        ),
        pytest.param(
            [3.0, 1.0, 3.0, 1.0],
            [np.nan, 1.0, np.nan, 1.0],
            1.0,
            id="C3-zero-common-rebalance-weeks",
        ),
        pytest.param(
            [np.inf, np.inf, 3.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            None,
            id="C3-one-common-week-nonfinite-signal",
        ),
    ],
)
def test_insufficient_common_rebalance_weeks_returns_none(
    signal_values: list[float],
    baseline_values: list[float],
    residual_gamma: float | None,
) -> None:
    periods = len(signal_values) // 2
    index = pd.MultiIndex.from_product(
        [pd.date_range("2026-01-05", periods=periods, freq="W-MON"), ["A", "B"]],
        names=["date", "instrument"],
    )
    selector = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "B",
            "top_k": 1,
            "min_fold_observations": 2,
            "residual_gamma": residual_gamma,
            "turnover_cost_rate": 0.03,
            "empty_on_missing_baseline": True,
        }
    )
    signal = pd.Series(signal_values, index=index)
    returns = pd.Series(0.0, index=index)
    baseline = pd.Series(baseline_values, index=index)

    assert selector._score_signal(signal, returns, baseline) is None
    if np.all(np.isfinite(signal_values)):
        factors = pd.DataFrame({"candidate": signal_values}, index=index)
        assert selector.select(factors, returns, baseline_scores=baseline) == []


def test_common_week_genuine_turnover_penalty_is_preserved() -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2026-01-05", periods=3, freq="W-MON"), ["A", "B"]],
        names=["date", "instrument"],
    )
    selector = PortfolioBoundaryReplacementStrategy(
        {
            "baseline_factor": "B",
            "top_k": 1,
            "min_fold_observations": 2,
            "turnover_cost_rate": 0.03,
        }
    )
    # Candidate switches A -> B -> A across 3 common weeks while baseline stays A -> A -> A.
    signal = pd.Series([3.0, 1.0, 1.0, 3.0, 3.0, 1.0], index=index)
    baseline = pd.Series([3.0, 1.0] * 3, index=index)
    returns = pd.Series(0.0, index=index)

    score = selector._score_signal(signal, returns, baseline)
    assert score is not None
    assert score["rebalance_observations"] == 3
    assert score["candidate_turnover"] == pytest.approx(2.5 / 3.0)
    assert score["baseline_turnover"] == pytest.approx(0.5 / 3.0)
    assert score["incremental_turnover"] == pytest.approx(2.0 / 3.0)
    assert score["net_contribution"] == pytest.approx(-0.02)


@pytest.mark.parametrize(
    ("predictions", "expected_returns", "expected_turnover"),
    [
        pytest.param(
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.01, 0.04],
            0.25,
            id="C4-tie-break-by-stock-code-and-initial-half-turnover",
        ),
        pytest.param(
            [1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
            [0.03, 0.04],
            0.75,
            id="C4-full-switch-turnover-and-3-tuple-contract",
        ),
    ],
)
def test_top10_net_utility_backward_compatibility_and_context_filter(
    predictions: list[float],
    expected_returns: list[float],
    expected_turnover: float,
) -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2026-01-05", periods=2, freq="W-MON"), ["A", "B", "C"]],
        names=["date", "stock_code"],
    )
    raw_returns = np.array([0.01, 0.05, 0.03, 0.04, 0.02, 0.06], dtype=float)
    pred = np.array(predictions, dtype=float)

    result = top10_net_utility(
        pred,
        raw_returns,
        index,
        top_k=1,
        cost_rate=0.0,
        target_period=1,
    )
    assert len(result) == 3
    sharpe, weekly, avg_turnover = result
    assert np.isfinite(sharpe)
    assert weekly.attrs["top10_utility_version"] == TOP10_UTILITY_VERSION
    np.testing.assert_allclose(weekly.to_numpy(), expected_returns)
    assert avg_turnover == pytest.approx(expected_turnover)

    context = prepare_top10_context(raw_returns, index, top_k=1)
    empty_context = filter_common_top10_context(context, np.full(len(index), np.nan))
    assert len(empty_context["rebalance_dates"]) == 0
    assert empty_context["row_positions"] == ()
    with pytest.raises(ValueError, match="lengths differ"):
        filter_common_top10_context(context, pred[:-1])
