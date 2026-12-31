import logging

import numpy as np
import pandas as pd

from factor_synthesis.preselection.stability_selection_strategy import (
    StabilitySelectionPreStrategy,
)
from factor_synthesis.qlib_adapter.qlib_linear_model import QlibLinearWrapper
from run_factor_synthesis import _lasso_outer_fold_diagnostics


class _NegMSE:
    def evaluate(self, prediction, target, _dates):
        return -float(np.mean((prediction - target) ** 2))


def test_contiguous_stability_blocks_keep_whole_dates():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=10), ["a", "b"]],
        names=["date", "stock"],
    )
    X = pd.DataFrame({"f": np.arange(len(index))}, index=index)
    strategy = StabilitySelectionPreStrategy(
        {
            "sampling_mode": "contiguous_time_blocks",
            "parallel": {"enabled": False},
        }
    )
    sampled = []

    def capture(_X, _y, indices, *_args):
        sampled.append(indices)
        return ["f"], {}

    strategy._run_single_bootstrap = capture
    strategy._run_stability_selection(
        X,
        pd.Series(np.arange(len(index)), index=index),
        "ic",
        n_bootstrap=3,
        subsample_ratio=0.4,
        selection_mode="top_k",
        per_sample_top_k=1,
        per_sample_top_pct=1.0,
        per_sample_metric_threshold=0.0,
    )

    assert [len(indices) for indices in sampled] == [8, 8, 8]
    assert all(
        len(pd.Index(index[indices].get_level_values("date")).unique()) == 4
        for indices in sampled
    )


def test_inner_cv_scores_regularization_and_factor_count_together():
    rng = np.random.default_rng(7)
    dates = np.repeat(pd.date_range("2024-01-01", periods=12), 3)
    index = pd.MultiIndex.from_arrays(
        [dates, np.tile(["a", "b", "c"], 12)],
        names=["datetime", "instrument"],
    )
    X = rng.normal(size=(len(index), 3))
    y = X[:, 0] - 0.3 * X[:, 1] + rng.normal(scale=0.01, size=len(index))
    wrapper = QlibLinearWrapper(
        {
            "model_type": "elasticnet",
            "cv_n_jobs": 1,
            "cv_warm_start": False,
            "lasso_max_iter": 2000,
        },
        logging.getLogger(__name__),
    )
    scores = wrapper._score_param_grid_cv(
        X,
        y,
        index,
        None,
        [(np.arange(0, 24), np.arange(24, 36))],
        [(0.001, 0.5)],
        _NegMSE(),
        factor_counts=[1, 2],
    )

    assert set(scores) == {(0.001, 0.5, 1), (0.001, 0.5, 2)}


def test_outer_diagnostics_report_worst_untouched_fold(tmp_path):
    path = tmp_path / "returns.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6),
            "net_return": [0.02, 0.01, 0.0, -0.03, -0.02, 0.0],
        }
    ).to_csv(path, index=False)

    result = _lasso_outer_fold_diagnostics(
        [
            {"validation_start": "2024-01-01", "validation_end": "2024-01-03"},
            {"validation_start": "2024-01-04", "validation_end": "2024-01-06"},
        ],
        [
            {
                "annual_return": -0.1,
                "max_drawdown": -0.05,
                "annual_turnover": 8.0,
                "return_series_artifact": {"path": str(path)},
            }
        ],
        periods_per_year=252,
    )

    assert result["outer_fold_count"] == 2
    assert result["worst_outer_fold"]["fold"] == 2
    assert result["annual_turnover"] == 8.0


def test_outer_fold_includes_initial_capital(tmp_path):
    path = tmp_path / "daily.csv"
    dates = ["2024-12-30", "2024-12-31", "2025-01-02"]
    pd.DataFrame({"date": dates, "net_return": [-0.1, 0.0, 0.01]}).to_csv(path, index=False)
    result = _lasso_outer_fold_diagnostics(
        [{"validation_start": dates[0]}, {"validation_start": dates[2]}],
        [{"return_series_artifact": {"path": path}}], periods_per_year=252,
    )
    fold, last = result["outer_folds"]
    assert (fold["observations"], last["observations"]) == (2, 1)
    assert last["start"] == last["end"] == dates[2]
    assert (fold["start"], fold["end"]) == ("2024-12-30", "2024-12-31")
    np.testing.assert_allclose(fold["max_drawdown"], -0.1)
    np.testing.assert_allclose(fold["annual_return"], 0.9 ** 126 - 1)


def test_hourly_outer_fold_boundaries_and_prefix(tmp_path):
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar("UTC_24X7", "2024-12-30", "2025-01-02")
    grid = cal.bar_grid("1h", "2024-12-31", "2025-01-01")
    bars = list(grid.timestamp_utc[21:27])
    path = tmp_path / "hourly.csv"
    windows = [{"validation_start": t.isoformat()} for t in bars[::3]]

    def diagnose(infos, values):
        pd.DataFrame({"date": bars[:len(values)], "net_return": values}).to_csv(path, index=False)
        return _lasso_outer_fold_diagnostics(
            infos, [{"return_series_artifact": {"path": path}}], periods_per_year=8760,
        )["outer_folds"]

    prefix = [0.001, -0.002, 0.0]
    first, = diagnose(windows[:1], prefix)
    assert (first["start"], first["end"]) == (bars[0].isoformat(), bars[2].isoformat())
    for future in np.random.default_rng(42).uniform(-0.0002, 0.0002, (20, 3)):
        earlier, last = diagnose(windows, [*prefix, *future])
        assert earlier == first
        assert [earlier["observations"], last["observations"]] == [3, 3]
        assert last["end"] == bars[-1].isoformat()
        np.testing.assert_allclose(last["annual_return"], np.prod(1 + future) ** 2920 - 1)
    explicit = [dict(windows[0], validation_end=bars[1].isoformat()), windows[1]]
    earlier, last = diagnose(explicit, [*prefix, -0.1, 0.0, 0.0])
    assert earlier["observations"] == 2
    assert earlier["end"] == bars[1].isoformat()
    np.testing.assert_allclose(last["max_drawdown"], -0.1)
