import numpy as np
import pandas as pd
import pytest

from factor_synthesis.preselection.gaussian_knockoff_strategy import (
    GaussianKnockoffPreSelectionStrategy,
    _knockoff_plus_threshold,
)
from factor_synthesis.preselection.time_series_knockoff_strategy import (
    TimeSeriesKnockoffPreSelectionStrategy,
)


def test_knockoff_plus_threshold_controls_empty_and_selected_cases() -> None:
    statistics = np.array([3.0, 2.0, 1.0, -0.2])
    assert _knockoff_plus_threshold(statistics, 0.5) == 1.0
    assert np.isinf(_knockoff_plus_threshold(statistics, 0.2))


def test_gaussian_knockoff_records_empty_selection_diagnostics() -> None:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=24, freq="B")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "code"])
    X = pd.DataFrame(rng.normal(size=(len(index), 6)), index=index)
    y = pd.Series(rng.normal(size=len(index)), index=index)

    selector = GaussianKnockoffPreSelectionStrategy(
        {"fdr": 0.01, "cv_folds": 3, "purge_dates": 1, "random_seed": 3}
    )
    selector.select(X, y)

    summary = selector.get_performance_report().attrs
    assert summary["strategy"] == "gaussian_knockoff"
    assert summary["positive_count"] + summary["negative_count"] + summary["zero_count"] == 6
    assert "threshold" in summary
    assert summary["lasso_alpha"] > 0


def test_time_series_knockoff_aggregates_subsample_e_values(monkeypatch) -> None:
    dates = pd.date_range("2024-01-01", periods=8, freq="B")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "code"])
    X = pd.DataFrame(np.arange(len(index) * 2).reshape(len(index), 2), index=index)
    y = pd.Series(np.arange(len(index)), index=index)

    def fake_select(self, X, y):
        selected = [X.columns[0]]
        self._performance_report = pd.DataFrame(
            {
                "factor_name": X.columns,
                "knockoff_statistic": [1.0, -1.0],
                "selected": [True, False],
            }
        )
        self._performance_report.attrs.update(
            {"negative_count": 0, "selected_count": 1}
        )
        return selected

    monkeypatch.setattr(GaussianKnockoffPreSelectionStrategy, "select", fake_select)
    selector = TimeSeriesKnockoffPreSelectionStrategy(
        {"subsampling_q": 1, "subsample_fdr": 0.1, "fdr": 1.0}
    )

    assert selector.select(X, y) == [0]
    report = selector.get_performance_report()
    assert report.attrs["group_count"] == 2
    assert len(report.attrs["groups"][0]["factor_statistics"]) == 2
    assert report.loc[report["factor_name"] == 0, "subsample_selected_count"].item() == 2


def test_nere3265_gaussian_knockoff_real_lassocv_no_n_alphas_deprecation_and_pyproject() -> None:
    """NERE-3265 TD-P1-11: real LassoCV(alphas=int) fit emits no n_alphas warning and pyproject uses scikit-learn>=1.7."""
    from pathlib import Path
    import tomllib
    import warnings
    from packaging.requirements import Requirement

    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    index = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "code"])
    X = pd.DataFrame(rng.normal(size=(len(index), 5)), index=index, columns=[f"f{i}" for i in range(5)])
    y = 2.5 * X["f0"] - 1.5 * X["f1"] + rng.normal(scale=0.1, size=len(index))

    selector = GaussianKnockoffPreSelectionStrategy(
        {"fdr": 0.5, "cv_folds": 3, "purge_dates": 1, "n_alphas": 12, "random_seed": 7}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selected = selector.select(X, y)

    dep_msgs = [str(w.message) for w in caught if "n_alphas" in str(w.message)]
    assert dep_msgs == [], f"Unexpected n_alphas deprecation warnings: {dep_msgs}"
    summary = selector.get_performance_report().attrs
    assert summary["lasso_alpha"] > 0 and np.isfinite(summary["lasso_alpha"])
    assert isinstance(selected, list)

    pyproj = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    synth_reqs = {
        Requirement(r).name.lower(): Requirement(r)
        for r in pyproj["project"]["optional-dependencies"]["synthesis"]
    }
    sk_req = synth_reqs["scikit-learn"]
    assert sk_req.specifier.contains("1.7.0") and sk_req.specifier.contains("1.9.0")
    assert not sk_req.specifier.contains("1.6.1")


@pytest.mark.parametrize(
    "n_dates, purge_dates, subsample_fdr",
    [
        (6, 5, None),
        (6, 5, 0.2),
        (24, 1, None),
    ],
)
def test_nere3614_c4_time_series_knockoff_zero_fdr_no_divide_warning(
    n_dates: int, purge_dates: int, subsample_fdr: float | None
) -> None:
    """NERE-3614 C4 (#14): fdr=0.0 short-circuits e-BH cleanly without divide-by-zero warning or error."""
    import warnings

    rng = np.random.default_rng(14)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "code"])
    X = pd.DataFrame(
        rng.normal(size=(len(index), 2)), index=index, columns=["f0", "f1"]
    )
    y = pd.Series(2.0 * X["f0"] + rng.normal(scale=0.1, size=len(index)), index=index)

    cfg = {"fdr": 0.0, "subsampling_q": 1, "purge_dates": purge_dates, "random_seed": 7}
    if subsample_fdr is not None:
        cfg["subsample_fdr"] = subsample_fdr

    selector = TimeSeriesKnockoffPreSelectionStrategy(cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with np.errstate(divide="raise"):
            selected = selector.select(X, y)

    divide_warnings = [
        str(w.message) for w in caught if "divide" in str(w.message).lower()
    ]
    assert divide_warnings == [], f"Unexpected divide warnings: {divide_warnings}"
    assert selected == []
    report = selector.get_performance_report()
    assert list(report["factor_name"]) == ["f0", "f1"]
    assert "e_value" in report.columns and "subsample_selected_count" in report.columns
    assert report.attrs["fdr"] == 0.0
    assert np.isinf(report.attrs["e_value_cutoff"])
    assert report.attrs["selected_count"] == 0
    assert report.attrs["failure_reason"] == "e_bh_empty"
    assert len(report.attrs["groups"]) == 2
