import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.core.factor_ops import apply_feature_preprocessing
from factor_synthesis.pipeline.lasso_method import _blend_with_original, run_lasso_synthesis
from factor_synthesis.qlib_adapter import QlibLinearWrapper
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from run_factor_synthesis import _build_lasso_bundle_model
from utils.strategy_kernel import linear_signal, rank_scores


def _synthesizer() -> SimpleNamespace:
    return SimpleNamespace(
        config={"rolling_window": {"predict_window_days": 10, "min_train_samples": 2}},
        logger=logging.getLogger(__name__),
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )


def _bundle_replay(
    tmp_path: Path,
    raw: pd.DataFrame,
    stocks: list[str],
    day: pd.Timestamp,
    model_info: dict,
    config: dict,
) -> pd.Series:
    model = _build_lasso_bundle_model(
        train_end=model_info["train_end"],
        weights={key: value for key, value in model_info["coefficients"].items() if value != 0},
        model_info=model_info,
        synthesis_config=config,
        parent_baseline={},
    )
    assert model is not None
    bundle_path = tmp_path / "lasso_model_bundle_test.json"
    bundle_path.write_text(json.dumps({"index": {"models": [model]}}), encoding="utf-8")
    runner = VectorBTBacktestRunner({}, bundle_path=str(bundle_path))
    runner.factor_db_conn = object()
    runner._factor_loader = SimpleNamespace(
        load_factors=lambda _day, codes, names: raw.reindex(index=codes, columns=names),
    )
    replay, _, _ = runner._compute_synthesis_score(day.strftime("%Y-%m-%d"), stocks)
    expected, _ = linear_signal(raw.reindex(stocks), model)
    pd.testing.assert_series_equal(replay, expected, check_exact=True)
    return replay


def test_blend_only_excludes_all_missing_dynamic_pool_stock(tmp_path: Path) -> None:
    day = pd.Timestamp("2025-01-08")
    stocks = ["A", "B", "C", "D"]
    index = pd.MultiIndex.from_product([[day], stocks], names=["date", "stock_code"])
    factors = pd.DataFrame({"f": [1.0, 2.0, 10.0, np.nan]}, index=index)
    config = {
        "blend_with_original_ratio": 1.0,
        "blend_weights": {"f": 1.0},
        "preprocess": {"f": "zscore"},
        "standardize": True,
        "postprocess_cs_standardize": False,
    }

    local, model = run_lasso_synthesis(
        _synthesizer(), factors, pd.Series(np.nan, index=index), "2025-01-01", "2025-01-07",
        config, daily_pools={day: stocks},
    )
    replay = _bundle_replay(tmp_path, factors.xs(day), stocks, day, model, config)

    assert model["cv_fallback_reason"] == "training_data_unavailable"
    assert rank_scores(replay)[:2] == ["C", "B"]
    assert rank_scores(local.xs(day))[:2] == rank_scores(replay)[:2]
    pd.testing.assert_series_equal(local.xs(day), replay, check_exact=True)


def test_blend_only_fills_partial_inputs_and_skips_missing_pool_members(tmp_path: Path) -> None:
    day = pd.Timestamp("2025-01-08")
    stocks = ["A", "B", "C", "D"]
    index = pd.MultiIndex.from_product([[day], stocks[:3]], names=["date", "stock_code"])
    factors = pd.DataFrame({"f": [-2.0, np.nan, np.nan], "g": [np.nan, 8.0, np.nan]}, index=index)
    config = {
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f": 2.0, "g": 1.0},
        "preprocess": {"ALL": "zscore"},
        "standardize": False,
    }
    local, model = run_lasso_synthesis(
        _synthesizer(), factors, pd.Series(np.nan, index=index), "2025-01-01", "2025-01-07",
        config, daily_pools={day: stocks},
    )
    replay = _bundle_replay(tmp_path, factors.xs(day), stocks, day, model, config)
    local = local.xs(day)

    assert local.to_dict() == {"A": -2.0, "B": 4.0}
    pd.testing.assert_series_equal(local, replay, check_exact=True)
    assert rank_scores(local)[:2] == rank_scores(replay)[:2] == ["B", "A"]


@pytest.mark.parametrize(
    ("ratio", "expected", "top_two"),
    [
        (0.0, {"A": 20.0, "B": -4.0, "F": -2.0}, ["A", "F"]),
        (0.5, {"A": 10.0, "B": -2.0, "C": 4.0, "D": 3.0, "F": 0.0}, ["A", "C"]),
        (1.0, {"A": 0.0, "B": 0.0, "C": 8.0, "D": 6.0, "F": 2.0}, ["C", "D"]),
    ],
)
def test_fitted_lasso_uses_active_weight_and_blend_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ratio: float,
    expected: dict[str, float], top_two: list[str],
) -> None:
    day = pd.Timestamp("2025-01-08")
    stocks = list("ABCDEFG")
    train_dates = pd.date_range("2025-01-01", "2025-01-06")
    names = ["date", "stock_code"]
    train_index = pd.MultiIndex.from_product([train_dates, stocks], names=names)
    predict_index = pd.MultiIndex.from_product([[day], stocks], names=names)
    columns = ["m1", "m2", "inactive", "b1", "b2"]
    train = pd.DataFrame(1.0, index=train_index, columns=columns)
    predict = pd.DataFrame(
        [
            [10, np.nan, 1, np.nan, np.nan],
            [np.nan, -4, 1, np.nan, np.nan],
            [np.nan, np.nan, 1, np.nan, 8],
            [np.nan, np.nan, 1, 6, np.nan],
            [np.nan, np.nan, 1, np.nan, np.nan],
            [np.nan, -2, 1, 2, np.nan],
            [100, 100, 1, 100, 100],
        ],
        index=predict_index, columns=columns, dtype=float,
    )
    def _fake_fit(self, dataset, sample_weight):
        self.feature_names = ["m1", "m2", "inactive"]
        self.model = SimpleNamespace(
            predict=lambda values: np.asarray(values, dtype=float) @ np.array([2.0, 1.0, 0.0])
        )
        return {"coefficients": {"m1": 2.0, "m2": 1.0, "inactive": 0.0}}

    monkeypatch.setattr(QlibLinearWrapper, "fit", _fake_fit)
    config = {
        "_training_factor_names": ["m1", "m2", "inactive"],
        "_label_exit_dates": {d: d + pd.Timedelta(days=1) for d in train_dates},
        "blend_with_original_ratio": ratio,
        "blend_weights": {"b1": 1.0, "b2": 1.0},
        "preprocess": {"ALL": "none"},
    }

    local, info = run_lasso_synthesis(
        _synthesizer(), pd.concat([train, predict]), pd.Series(1.0, index=train_index),
        "2025-01-01", "2025-01-07", config, daily_pools={day: stocks[:-1]},
    )
    replay = _bundle_replay(tmp_path, predict.xs(day), stocks[:-1], day, info, config)
    local = local.xs(day)

    assert local.to_dict() == expected
    pd.testing.assert_series_equal(local.rename(replay.name), replay, check_exact=True)
    assert rank_scores(local)[:2] == rank_scores(replay)[:2] == top_two


def test_blend_with_original_filters_all_missing_and_preserves_union() -> None:
    day = pd.Timestamp("2025-01-08")
    stocks = ["A", "B", "C", "D"]
    index = pd.MultiIndex.from_product([[day], stocks], names=["date", "stock_code"])
    factors = pd.DataFrame(
        {
            "f1": [1.0, 2.0, np.nan, np.nan],
            "f2": [np.nan, 4.0, 6.0, np.nan],
        },
        index=index,
    )
    logger = logging.getLogger(__name__)

    # Without active model predictions (all NaN), 100% blend excludes D while keeping partial A/B/C.
    pure_blend = _blend_with_original(
        pd.Series(np.nan, index=index),
        factors,
        {"f1": 1.0, "f2": 1.0},
        1.0,
        logger,
    )
    assert list(pure_blend.xs(day).index) == ["A", "B", "C"]
    assert "D" not in pure_blend.xs(day).index

    # With active model predictions, 100% blend retains model-eligible rows (D gets 0.0).
    model_union_at_one = _blend_with_original(
        pd.Series(0.0, index=index),
        factors,
        {"f1": 1.0, "f2": 1.0},
        1.0,
        logger,
    )
    assert list(model_union_at_one.xs(day).index) == ["A", "B", "C", "D"]
    assert model_union_at_one.xs(day).loc["D"] == 0.0

    # Partial blend uses union of valid model predictions and valid blend factors; D stays excluded.
    predictions = pd.Series([10.0, np.nan, np.nan, np.nan], index=index)
    mixed = _blend_with_original(
        predictions,
        pd.DataFrame({"f1": [np.nan, 2.0, 6.0, np.nan]}, index=index),
        {"f1": 1.0},
        0.5,
        logger,
    )
    assert list(mixed.xs(day).index) == ["A", "B", "C"]
    assert mixed.xs(day).loc["A"] == pytest.approx(5.0)
    assert mixed.xs(day).loc["B"] < mixed.xs(day).loc["C"]


def test_fitted_lasso_overlapping_blend_factor_uses_same_effective_preprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    day = pd.Timestamp("2025-01-08")
    stocks = list("ABCDEFG")
    train_dates = pd.date_range("2025-01-01", "2025-01-06")
    names = ["date", "stock_code"]
    train_index = pd.MultiIndex.from_product([train_dates, stocks], names=names)
    predict_index = pd.MultiIndex.from_product([[day], stocks], names=names)
    columns = ["m1", "m2", "inactive", "b1", "b2"]
    train = pd.DataFrame(1.0, index=train_index, columns=columns)
    predict = pd.DataFrame(
        [
            [10, np.nan, 1, np.nan, np.nan],
            [np.nan, -4, 1, np.nan, np.nan],
            [np.nan, np.nan, 1, np.nan, 8],
            [np.nan, np.nan, 1, 6, np.nan],
            [np.nan, np.nan, 1, np.nan, np.nan],
            [np.nan, -2, 1, 2, np.nan],
            [100, 100, 1, 100, 100],
        ],
        index=predict_index, columns=columns, dtype=float,
    )

    def _fake_fit(self, dataset, sample_weight):
        self.feature_names = ["m1", "m2", "inactive"]
        self.model = SimpleNamespace(
            predict=lambda values: np.asarray(values, dtype=float) @ np.array([2.0, 1.0, 0.0]),
            intercept_=0.0,
        )
        return {"coefficients": {"m1": 2.0, "m2": 1.0, "inactive": 0.0}}

    monkeypatch.setattr(QlibLinearWrapper, "fit", _fake_fit)
    config = {
        "_training_factor_names": ["m1", "m2", "inactive"],
        "_label_exit_dates": {d: d + pd.Timedelta(days=1) for d in train_dates},
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"m1": 1.0},
        "preprocess": {},
    }

    local, info = run_lasso_synthesis(
        _synthesizer(), pd.concat([train, predict]), pd.Series(1.0, index=train_index),
        "2025-01-01", "2025-01-07", config, daily_pools={day: stocks[:-1]},
    )
    replay = _bundle_replay(tmp_path, predict.xs(day), stocks[:-1], day, info, config)
    local = local.xs(day)

    assert local.to_dict() == {"A": 15.0, "B": -2.0, "F": -1.0}
    pd.testing.assert_series_equal(local.rename(replay.name), replay, check_exact=True)
    assert rank_scores(local)[:2] == rank_scores(replay)[:2] == ["A", "F"]


@pytest.mark.parametrize("postprocess_cs", [False, True])
def test_fitted_lasso_nonzero_intercept_matches_bundle_replay_with_disjoint_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, postprocess_cs: bool,
) -> None:
    day = pd.Timestamp("2025-01-08")
    stocks = list("ABCDEFG")
    train_dates = pd.date_range("2025-01-01", "2025-01-06")
    names = ["date", "stock_code"]
    train_index = pd.MultiIndex.from_product([train_dates, stocks], names=names)
    predict_index = pd.MultiIndex.from_product([[day], stocks], names=names)
    columns = ["m1", "m2", "inactive", "b1", "b2"]
    train = pd.DataFrame(1.0, index=train_index, columns=columns)
    predict = pd.DataFrame(
        [
            [3.5, np.nan, 1, np.nan, np.nan],
            [np.nan, -4, 1, np.nan, np.nan],
            [np.nan, np.nan, 1, np.nan, 8],
            [np.nan, np.nan, 1, 6, np.nan],
            [np.nan, np.nan, 1, np.nan, np.nan],
            [np.nan, -2, 1, 2, np.nan],
            [100, 100, 1, 100, 100],
        ],
        index=predict_index, columns=columns, dtype=float,
    )

    def _fake_fit(self, dataset, sample_weight):
        self.feature_names = ["m1", "m2", "inactive"]
        self.model = SimpleNamespace(
            predict=lambda values: np.asarray(values, dtype=float) @ np.array([2.0, 1.0, 0.0]) + 2.0
        )
        return {"coefficients": {"m1": 2.0, "m2": 1.0, "inactive": 0.0}}

    monkeypatch.setattr(QlibLinearWrapper, "fit", _fake_fit)
    config = {
        "_training_factor_names": ["m1", "m2", "inactive"],
        "_label_exit_dates": {d: d + pd.Timedelta(days=1) for d in train_dates},
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"b1": 1.0, "b2": 1.0},
        "preprocess": {"ALL": "none"},
        "postprocess_cs_standardize": postprocess_cs,
    }

    local, info = run_lasso_synthesis(
        _synthesizer(), pd.concat([train, predict]), pd.Series(1.0, index=train_index),
        "2025-01-01", "2025-01-07", config, daily_pools={day: stocks[:-1]},
    )
    replay = _bundle_replay(tmp_path, predict.xs(day), stocks[:-1], day, info, config)
    local = local.xs(day)

    assert info["intercept"] == pytest.approx(2.0)
    if not postprocess_cs:
        assert local.to_dict() == {"A": 4.5, "B": -1.0, "C": 4.0, "D": 3.0, "F": 1.0}
        assert rank_scores(local)[:2] == rank_scores(replay)[:2] == ["A", "C"]
    pd.testing.assert_series_equal(local.rename(replay.name), replay, check_exact=True)
    assert rank_scores(local) == rank_scores(replay)

    # Legacy bundle dict omitting "intercept" remains backward compatible (intercept=0.0).
    legacy_score, _ = linear_signal(
        predict.xs(day).reindex(stocks[:-1]),
        {
            "weights": {"m1": 2.0, "m2": 1.0},
            "standardize": True,
            "standardization_method": {"ALL": "none"},
            "postprocess_cs_standardize": False,
            "blend_with_original_ratio": 0.5,
            "blend_weights": {"b1": 1.0, "b2": 1.0},
        },
    )
    assert rank_scores(legacy_score)[:2] == ["C", "A"]


def test_real_qlib_fit_nonzero_intercept_and_distribution_prefilter_parity(
    tmp_path: Path,
) -> None:
    day = pd.Timestamp("2025-01-20")
    stocks = list("ABCDEF")
    train_dates = pd.bdate_range("2025-01-01", "2025-01-16")
    names = ["date", "stock_code"]
    train_index = pd.MultiIndex.from_product([train_dates, stocks], names=names)
    predict_index = pd.MultiIndex.from_product([[day], stocks], names=names)

    rng = np.random.default_rng(1471)
    train_m1 = rng.normal(0.0, 1.0, len(train_index))
    train = pd.DataFrame({"m1": train_m1, "b1": rng.normal(0.0, 1.0, len(train_index))}, index=train_index)
    # Positive mean label + target_cs_demean=False guarantees a non-zero fitted intercept.
    y = pd.Series(0.5 + 0.3 * train_m1, index=train_index, dtype=float)
    predict = pd.DataFrame(
        [
            [0.2, np.nan],
            [1.5, np.nan],
            [np.nan, 4.0],
            [np.nan, 1.0],
            [np.nan, np.nan],
            [-0.5, 2.0],
        ],
        index=predict_index,
        columns=["m1", "b1"],
        dtype=float,
    )
    config = {
        "_training_factor_names": ["m1"],
        "_label_exit_dates": {d: d + pd.Timedelta(days=1) for d in train_dates},
        "target_cs_demean": False,
        "lasso_alpha_range": [0.001],
        "l1_ratio_range": [1.0],
        "lasso_cv_folds": 2,
        "cv_n_jobs": 1,
        "random_state": 42,
        "distribution_prefilter": {"enabled": True, "min_samples_per_date": 4},
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"m1": 0.4, "b1": 0.6},
        "postprocess_cs_standardize": False,
    }

    local, info = run_lasso_synthesis(
        _synthesizer(),
        pd.concat([train, predict]),
        y,
        "2025-01-01",
        "2025-01-17",
        config,
        daily_pools={day: stocks},
    )
    replay = _bundle_replay(tmp_path, predict.xs(day), stocks, day, info, config)
    local = local.xs(day)

    assert abs(info["intercept"]) > 0.1
    assert "E" not in local.index and "E" not in replay.index
    assert list(local.index) == list(replay.index) == ["A", "B", "C", "D", "F"]
    pd.testing.assert_series_equal(local.rename(replay.name), replay, check_exact=False, atol=1e-12, rtol=0)
    assert rank_scores(local) == rank_scores(replay)


def test_overlapping_ts_preprocess_uses_same_history_mask_as_bundle_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[] TS standardization drops NaN per factor column, free of cross-column contamination."""
    train_dates = pd.date_range("2025-01-01", "2025-01-06")
    predict_day = pd.Timestamp("2025-01-08")
    stocks = ["A", "B", "C"]
    names = ["date", "stock_code"]
    train_index = pd.MultiIndex.from_product([train_dates, stocks], names=names)
    predict_index = pd.MultiIndex.from_product([[predict_day], stocks], names=names)

    train_m1 = np.repeat(np.arange(1.0, 7.0), len(stocks))
    train = pd.DataFrame({"m1": train_m1, "b1": 1.0}, index=train_index, dtype=float)
    train.loc[(pd.Timestamp("2025-01-06"), "A"), "m1"] = np.nan
    predict = pd.DataFrame(
        {"m1": [9.0, 7.0, np.nan], "b1": [np.nan, 2.0, 3.0]},
        index=predict_index,
        dtype=float,
    )
    panel = pd.concat([train, predict])

    def _fake_fit(self, dataset, sample_weight):
        self.feature_names = ["m1"]
        self.model = SimpleNamespace(
            predict=lambda values: np.asarray(values, dtype=float) @ np.array([1.0]),
            intercept_=0.0,
        )
        return {"coefficients": {"m1": 1.0}, "intercept": 0.0}

    monkeypatch.setattr(QlibLinearWrapper, "fit", _fake_fit)
    config = {
        "_training_factor_names": ["m1"],
        "_label_exit_dates": {d: d + pd.Timedelta(days=1) for d in train_dates},
        "data_quality": {"max_factor_missing_rate": 0.2},
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"m1": 1.0, "b1": 1.0},
        "preprocess": {"m1": "time_series_zscore", "b1": "none", "_ts_window": 2},
        "postprocess_cs_standardize": False,
    }

    local, info = run_lasso_synthesis(
        _synthesizer(),
        panel,
        pd.Series(1.0, index=train_index),
        "2025-01-01",
        "2025-01-07",
        config,
        daily_pools={predict_day: stocks},
    )
    model = _build_lasso_bundle_model(
        train_end=info["train_end"],
        weights={k: v for k, v in info["coefficients"].items() if v != 0},
        model_info=info,
        synthesis_config=config,
        parent_baseline={},
    )
    assert model is not None
    kernel_replay, proc_with_b1 = linear_signal(
        predict.xs(predict_day), model, history=panel, asof=predict_day,
    )
    local_day = local.xs(predict_day)

    # Stock A's m1 skips the 2025-01-06 NaN row independently of b1=1.0: (9 - 4.5) / 0.5 = 9.0.
    assert list(local_day.index) == list(kernel_replay.index) == ["A", "B", "C"]
    assert local_day.to_dict() == pytest.approx({"A": 9.0, "B": 4.0, "C": 1.5})
    pd.testing.assert_series_equal(local_day.rename(kernel_replay.name), kernel_replay, check_exact=True)
    assert rank_scores(local_day) == rank_scores(kernel_replay) == ["A", "B", "C"]

    # Dropping or mutating unrelated column b1 in history must not change m1 standardization.
    panel_no_b1 = panel[["m1"]].dropna(how="all")
    panel_mut_b1 = panel.copy()
    panel_mut_b1.loc[:, "b1"] = np.nan
    model_m1_only = {
        **model,
        "blend_with_original_ratio": 0.0,
        "blend_weights": {},
    }
    _, proc_m1_full = linear_signal(
        predict.xs(predict_day), model_m1_only, history=panel, asof=predict_day,
    )
    _, proc_no_b1 = linear_signal(
        predict.xs(predict_day)[["m1"]], model_m1_only, history=panel_no_b1, asof=predict_day,
    )
    _, proc_mut_b1 = linear_signal(
        predict.xs(predict_day), model, history=panel_mut_b1, asof=predict_day,
    )
    pd.testing.assert_series_equal(proc_with_b1["m1"], proc_mut_b1["m1"], check_exact=True)
    pd.testing.assert_series_equal(proc_m1_full["m1"], proc_no_b1["m1"], check_exact=True)


def test_lasso_ts_max_staleness_persists_bundle_and_enforces_staleness_parity(monkeypatch) -> None:
    """LASSO training, bundle emission, and linear_signal replay honor max_staleness overrides."""
    dates = pd.bdate_range("2025-01-01", periods=16)
    stocks = ["A", "B", "C"]
    train_dates, predict_day = dates[:15], dates[15]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame({"m1": np.arange(len(idx), dtype=float) + 1.0}, index=idx)
    panel.loc[pd.IndexSlice[dates[3:15], "A"], "m1"] = np.nan

    monkeypatch.setattr(QlibLinearWrapper, "fit", lambda self, dataset, sample_weight=None: (
        setattr(self, "feature_names", ["m1"])
        or setattr(self, "model", SimpleNamespace(predict=lambda v: np.asarray(v, dtype=float) @ np.array([1.0]), intercept_=0.0))
        or {"coefficients": {"m1": 1.0}, "intercept": 0.0}
    ))
    y_train = pd.Series(1.0, index=pd.MultiIndex.from_product([train_dates, stocks], names=["date", "stock_code"]))
    cfg = {
        "_training_factor_names": ["m1"], "_label_exit_dates": {d: d + pd.Timedelta(days=1) for d in train_dates},
        "data_quality": {"max_factor_missing_rate": 0.9}, "postprocess_cs_standardize": False,
        "preprocess": {"ALL": "none", "m1": "time_series_zscore", "_ts_window": 3, "_ts_min_periods": 2, "max_staleness": 5},
    }
    local, info = run_lasso_synthesis(_synthesizer(), panel, y_train, str(train_dates[0].date()), str(train_dates[-1].date()), cfg, daily_pools={predict_day: stocks})
    model = _build_lasso_bundle_model(train_end=info["train_end"], weights={"m1": 1.0}, model_info=info, synthesis_config=cfg, parent_baseline={})
    assert model["standardization_method"]["_ts_max_staleness"] == 5
    replay, _ = linear_signal(panel.loc[predict_day], model, history=panel, asof=predict_day)
    local_day = local.xs(predict_day)
    assert "A" not in local_day.index and "A" not in replay.index
    pd.testing.assert_series_equal(local_day.rename(replay.name), replay, check_exact=True)
    with pytest.raises(ValueError, match="max_staleness"):
        run_lasso_synthesis(_synthesizer(), panel, y_train, str(train_dates[0].date()), str(train_dates[-1].date()), {**cfg, "preprocess": {"m1": "time_series_zscore", "_ts_window": 4, "_ts_min_periods": 3, "max_staleness": 2}}, daily_pools={predict_day: stocks})


def test_i4_lasso_sparse_history_keeps_calendar_axis() -> None:
    from factor_synthesis.pipeline.lasso_method import _preprocess_lasso_panel
    from utils.strategy_kernel import linear_signal

    days = pd.bdate_range("2025-01-01", periods=65)
    hist = pd.DataFrame({"f": [1., 2., 3., 4.]}, index=pd.MultiIndex.from_product([days[[0, 1, 2, 64]], ["A"]], names=["date", "stock_code"]))
    raw, cfg = hist.loc[[days[-1]]], {"ALL": "time_series_zscore", "_ts_window": 3}
    with pytest.raises(ValueError, match="trading_dates"):
        _preprocess_lasso_panel(raw, ["f"], cfg, True, hist)
    hist.attrs["_ts_trading_dates"] = days
    local = _preprocess_lasso_panel(raw, ["f"], cfg, True, hist)
    replay, _ = linear_signal(raw.droplevel("date"), {"weights": {"f": 1.}, "standardization_method": cfg, "postprocess_cs_standardize": False}, history=hist, asof=days[-1])
    assert pd.isna(local.iloc[0, 0]) and replay.empty


@pytest.mark.slow
def test_hourly_lasso_two_window_diagnostics(tmp_path):
    from factor_synthesis.orchestration.rolling_runner import (
        RollingFitState, _emit_method_diagnostics_and_evidence,
    )
    from test_synthesis_slot_input import _crypto_slot, _inputs
    from test_vectorbt_slot_backtest import _make_24x7_hourly_slot

    stocks = ["BTC-USD", "ETH-USD", "SOL-USD"]
    slot = _crypto_slot(tmp_path, stocks)
    panel = _inputs(slot, "1h", stocks, end="2026-01-09")
    dates = panel.index.unique("date")
    synth = _synthesizer()
    synth.config["rolling_window"]["predict_window_days"] = 1
    synth._execution_metrics = {"synthesis_diagnostics": []}
    config = {
        "_label_exit_dates": dict(zip(dates, dates[1:])),
        "target_cs_demean": False, "lasso_cv_folds": 2, "cv_n_jobs": 1,
        "lasso_alpha_range": [0.001], "l1_ratio_range": [1.0],
    }
    state = RollingFitState()
    predictions = []
    for cutoff in (59, 83):
        scores, info = run_lasso_synthesis(
            synth, panel, panel.alpha * 0.01, dates[0].isoformat(), dates[cutoff].isoformat(), config,
        )
        assert info["qlib_adapter"]
        pd.testing.assert_index_equal(scores.index.unique("date"), dates[cutoff + 1:cutoff + 25])
        state.model_infos.append(info)
        predictions.append(scores)

    scores = pd.concat(predictions)
    execution_dir = tmp_path / "execution"
    execution_dir.mkdir()
    slot, close, open_ = _make_24x7_hourly_slot(
        execution_dir, start="2026-01-05", end="2026-01-10",
        symbols=tuple(stocks), allow_short=False,
    )
    wide = scores.unstack("stock_code").sort_index()
    close = close.loc[wide.index.min():wide.index.max()]
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1,
                            "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot, frequency="1h", return_series_output_dir=str(tmp_path),
        return_series_trial_id="hourly",
    )
    try:
        result = runner.run_backtest(wide, close, open_df=open_.reindex_like(close), rebalance_freq="bar")
    finally:
        runner.close()
    assert "error" not in result and result["trade_count"] > 0
    artifact = result["return_series_artifact"]
    returns = pd.read_csv(artifact["path"], parse_dates=["date"]).set_index("date")["net_return"]
    pd.testing.assert_index_equal(returns.index, wide.index)
    synth._vectorbt_result_summaries = [result]
    plan = SimpleNamespace(
        method="lasso", synthesis_name="hourly", synthesis_config=config,
        market_inputs_kwargs={"slot": slot, "frequency": "1h"}, diagnostics_output_dir=tmp_path,
    )
    _emit_method_diagnostics_and_evidence(synth, plan, state, "hourly", scores)
    result, = synth._execution_metrics["synthesis_diagnostics"]
    assert result["outer_fold_count"] == 2
    evidence = json.loads((tmp_path / "algorithm_model_evidence.json").read_text())
    windows = evidence["syntheses"]["hourly"]["windows"]
    assert [w["outer_fold"]["start"] for w in windows] == [t.isoformat() for t in dates[[60, 84]]]
    for fold, sample in zip(result["outer_folds"], (returns[:24], returns[24:])):
        assert fold["observations"] == 24
        assert (fold["start"], fold["end"]) == (sample.index[0].isoformat(), sample.index[-1].isoformat())
        assert np.isfinite([fold["annual_return"], fold["sharpe_ratio"], fold["max_drawdown"]]).all()
        assert fold["annual_return"] == pytest.approx((1 + sample).prod() ** 365 - 1)
        assert fold["sharpe_ratio"] == 0.0
        assert fold["max_drawdown"] == pytest.approx(0.0)


def test_hourly_blend_only_keeps_declared_utc_bounds():
    dates = pd.date_range("2025-01-02 10:00", periods=3, freq="h", tz="UTC")
    index = pd.MultiIndex.from_product([dates, list("ABC")], names=["date", "stock_code"])
    panel = pd.DataFrame({"f": [1.0, 2.0, 3.0] * 3}, index=index)
    synth = _synthesizer()
    start = dates[0]
    scores, info = run_lasso_synthesis(
        synth, panel, pd.Series(np.nan, index=index), "2024-12-01",
        (start - pd.Timedelta(nanoseconds=1)).isoformat(),
        {"blend_with_original_ratio": 1.0, "blend_weights": {"f": 1.0}},
    )
    assert info["blend_only"]
    assert info["validation_start"] == start.isoformat()
    assert info["validation_end"] == (start + pd.Timedelta(days=10)).isoformat()
    pd.testing.assert_index_equal(scores.index, index)


@pytest.mark.slow
def test_adjacent_hourly_folds_own_boundary_once(tmp_path):
    from factor_synthesis.orchestration.rolling_runner import _lasso_outer_fold_diagnostics
    from test_synthesis_slot_input import _crypto_slot, _inputs

    stocks = ["BTC-USD", "ETH-USD", "SOL-USD"]
    slot = _crypto_slot(tmp_path, stocks)
    panel = _inputs(slot, "1h", stocks, end="2026-01-09")
    synth = _synthesizer()
    synth.config["rolling_window"]["predict_window_days"] = 1
    config = {"blend_with_original_ratio": 1.0, "blend_weights": {"alpha": 1.0}}
    labels = pd.Series(np.nan, index=panel.index)
    first, last = [
        run_lasso_synthesis(synth, panel, labels, "2026-01-05", cutoff,
                            config, slot=slot, frequency="1h")
        for cutoff in ("2026-01-06", "2026-01-07")
    ]
    dates = first[0].index.unique("date").union(last[0].index.unique("date"))
    returns = pd.Series(0.0, index=dates, name="net_return")
    returns.loc[pd.Timestamp("2026-01-08", tz="UTC")] = -0.1
    path = tmp_path / "returns.csv"
    returns.to_csv(path, index_label="date")
    folds = _lasso_outer_fold_diagnostics([first[1], last[1]],
        [{"return_series_artifact": {"path": path}}], periods_per_year=8760)["outer_folds"]
    assert sum(fold["observations"] for fold in folds) == len(dates)
    assert [fold["observations"] for fold in folds] == [24, 25]
    assert folds[0]["end"] == dates[23].isoformat()
    assert folds[1]["end"] == dates[-1].isoformat()
    assert [fold["max_drawdown"] for fold in folds] == pytest.approx([0.0, -0.1])


def test_hourly_evidence_keeps_empty_first_fold(tmp_path):
    from factor_synthesis.orchestration.rolling_runner import (
        RollingFitState, _build_algorithm_model_evidence, _lasso_outer_fold_diagnostics,
        _record_supervised_window_outcome, plan_rolling_windows,
    )

    tasks = plan_rolling_windows(start_date="2026-01-06", end_date="2026-01-07",
        train_window_days=1, predict_window_days=1, step_size_days=1)
    starts = pd.date_range("2026-01-07", periods=2, freq="D", tz="UTC")
    state = RollingFitState()
    plan = SimpleNamespace(method="lasso", synthesis_config={})
    for task, start in zip(tasks, starts):
        info = dict(validation_start=start.isoformat(), validation_end=start.isoformat())
        _record_supervised_window_outcome(_synthesizer(), plan, task, state,
                                          pd.Series([1.0], index=[start]), info)
    path = tmp_path / "returns.csv"
    pd.Series([0.001], index=starts[1:], name="net_return").to_csv(path, index_label="date")
    diagnostics = _lasso_outer_fold_diagnostics(state.model_infos,
        [{"return_series_artifact": {"path": path}}], periods_per_year=8760)
    first, last = _build_algorithm_model_evidence(method="lasso", synthesis_name="hourly",
        model_infos=state.model_infos, diagnostics=diagnostics)["windows"]
    assert first["outer_fold"]["annual_return_status"] == "empty"
    assert first["outer_fold"]["observations"] is None
    assert last["outer_fold"]["observations"] == 1
    assert last["outer_fold"]["fold"] == 2
    assert diagnostics["worst_outer_fold"]["fold"] == 2


@pytest.mark.parametrize("prior", [[], [-0.001, 0.0005]], ids=["overflow-only", "finite-and-overflow"])
def test_single_hour_tail_has_strict_json_diagnostics(tmp_path, prior):
    from factor_synthesis.orchestration.rolling_runner import (
        RollingFitState, _emit_method_diagnostics_and_evidence,
    )
    from test_synthesis_slot_input import _crypto_slot

    values = [*prior, 0.10]
    dates = pd.date_range(end="2026-01-09", periods=len(values), freq="h", tz="UTC")
    path = tmp_path / "returns.csv"
    pd.DataFrame({"date": dates, "net_return": values}).to_csv(path, index=False)
    synth = _synthesizer()
    synth._execution_metrics = {"synthesis_diagnostics": []}
    synth._vectorbt_result_summaries = [{"return_series_artifact": {"path": path}}]
    slot = _crypto_slot(tmp_path, ["BTC-USD"])
    plan = SimpleNamespace(
        method="lasso", synthesis_name="tail", synthesis_config={},
        market_inputs_kwargs={"slot": slot, "frequency": "1h"}, diagnostics_output_dir=tmp_path,
    )
    starts = dates[[0, -1]] if prior else dates
    state = RollingFitState(model_infos=[{"validation_start": t.isoformat()} for t in starts])
    _emit_method_diagnostics_and_evidence(synth, plan, state, "tail", pd.Series(dtype=float))
    result, = synth._execution_metrics["synthesis_diagnostics"]
    tail = result["outer_folds"][-1]
    assert tail["observations"] == 1
    assert tail["annual_return"] is None
    assert tail["annual_return_status"] == "overflow"
    if prior:
        worst = result["worst_outer_fold"]
        assert worst["fold"] == 1
        assert worst["annual_return"] == pytest.approx(np.prod(1 + np.array(prior)) ** 4380 - 1)
        assert worst["sharpe_ratio"] == pytest.approx(np.sqrt(8760) * np.mean(prior) / np.std(prior, ddof=1))
    else:
        assert result["worst_outer_fold"] is None
    json.dumps(result, allow_nan=False)
    evidence = json.loads((tmp_path / "algorithm_model_evidence.json").read_text())
    json.dumps(evidence, allow_nan=False)


def _daily_diagnostics(tmp_path, *samples):
    from factor_synthesis.orchestration.rolling_runner import _lasso_outer_fold_diagnostics

    path = tmp_path / "daily.csv"
    values = np.concatenate(samples)
    dates = pd.date_range("2025-01-01", periods=len(values))
    pd.DataFrame({"date": dates, "net_return": values}).to_csv(path, index=False)
    starts = np.cumsum([0] + [len(sample) for sample in samples[:-1]])
    infos = [{"validation_start": str(dates[i].date())} for i in starts]
    summary = {"return_series_artifact": {"path": path}, "max_drawdown": np.nan,
               "annual_turnover": np.inf, "cost_rate": np.nan, "slippage": -np.inf}
    return _lasso_outer_fold_diagnostics(infos, [summary], periods_per_year=252), infos


@pytest.mark.parametrize("first,second,worst,drawdown", [
    ([-.5, -1.5, 0, 0, 0], [-.01] * 5, 1, -1.25),
    ([-1.], [-.99], 1, -1.),
    ([-1.5, -2.], [-.01], 1, -1.5),  # Positive ending NAV after crossing zero.
    ([-1.25], [-1.5], 2, -1.5),
    ([-1.5], [-1.5], 1, -1.5),
    ([-.99], [-1.], 2, -1.),
    ([1e6] * 52 + [-1.25], [1e6] * 52 + [-1.5], 2, -1.5),
    ([1e6] * 52 + [-1., -2.], [-1.5], 2, -1.5),
])
def test_bankrupt_outer_fold_evidence(tmp_path, first, second, worst, drawdown):
    from factor_synthesis.orchestration.rolling_runner import (
        _build_algorithm_model_evidence, _write_algorithm_model_evidence,
    )

    result, infos = _daily_diagnostics(tmp_path, first, second)
    selected = result["worst_outer_fold"]
    assert selected == result["outer_folds"][worst - 1]
    assert selected["max_drawdown"] == drawdown
    assert selected["annual_return"] is None
    assert selected["annual_return_status"] == "bankrupt"
    json.dumps(result, allow_nan=False)
    evidence = _build_algorithm_model_evidence(
        method="lasso", synthesis_name="m", model_infos=infos, diagnostics=result,
    )
    path = _write_algorithm_model_evidence(tmp_path, evidence)
    saved = json.loads(path.read_bytes())["syntheses"]["m"]
    assert saved["summary"]["outer"]["worst_outer_fold"] == selected
    for fold, window in zip(result["outer_folds"], saved["windows"], strict=True):
        assert {k: window["outer_fold"][k] for k in fold} == fold


@pytest.mark.parametrize("first,status", [
    ([1e6] * 52 + [-1.0], "bankrupt"),
    ([-.99] * 180, "ok"),
])
def test_fold_status_survives_nav_range(tmp_path, first, status):
    result, _ = _daily_diagnostics(tmp_path, first, [-.01] * 5)
    assert result["outer_folds"][0]["annual_return_status"] == status
    assert result["outer_folds"][0]["max_drawdown"] == pytest.approx(-1.0)
    assert result["worst_outer_fold"]["fold"] == 1
    json.dumps(result, allow_nan=False)


def test_outer_fold_status_and_prefix(tmp_path):
    samples = [[-.99], [-.01] * 5, [-.5, -1.5, 0, 0, 0]]
    normal, _ = _daily_diagnostics(tmp_path, *samples[:2])
    assert normal["worst_outer_fold"]["fold"] == 1
    assert normal["worst_outer_fold"]["annual_return"] == -1.
    assert normal["worst_outer_fold"]["annual_return_status"] == "ok"
    assert normal["outer_folds"][1]["annual_return"] == pytest.approx(.99 ** 252 - 1)
    prefix, _ = _daily_diagnostics(tmp_path, *samples)
    assert prefix["outer_folds"][:2] == normal["outer_folds"]
    for future in np.random.default_rng(3837).uniform(-1e6, 1e6, (20, 5)):
        extended, _ = _daily_diagnostics(tmp_path, *samples, future)
        assert extended["outer_folds"][:3] == prefix["outer_folds"]
        json.dumps(extended, allow_nan=False)


def _selection_panel():
    # Session 19 exits on the first validation session across the holiday.
    days = pd.bdate_range(end="2025-01-24", periods=20).append(
        pd.bdate_range("2025-02-05", periods=7)
    )
    keys = pd.MultiIndex.from_product([days, list("ABCDEF")], names=["date", "stock_code"])
    x = np.tile(np.arange(6.) - 2.5, len(days))
    other = np.tile([1., -2., 3., -3., 2., -1.], len(days))
    panel = pd.DataFrame({"early": x, "late": other}, index=keys)
    labels = pd.Series(x, index=keys).loc[days[:25]]
    config = {
        "_label_exit_dates": dict(zip(days, days[1:])),
        "lasso_alpha_range": [0.001], "lasso_cv_folds": 2, "cv_n_jobs": 1,
        "target_cs_demean": False, "postprocess_cs_standardize": False,
        "pre_selection": {"enabled": True, "metrics": {"min_abs_ic": .9}, "fallback_top_n": 1},
    }
    return days, panel, labels, config


def test_holdout_freezes_filter_distribution_and_ic(tmp_path, monkeypatch):
    from factor_synthesis.pipeline import lasso_method

    features = lasso_method._fit_lasso_features
    fit = QlibLinearWrapper.fit
    designs, holdouts = [], []

    def record_features(synth, raw, train, *args):
        result = features(synth, raw, train, *args)
        if len(train) == 19 * 6:
            designs.append(result)
        return result

    def record_fit(self, dataset, sample_weight):
        result = fit(self, dataset, sample_weight)
        if dataset.linear_selection is None:
            holdouts.append(result)
        return result

    monkeypatch.setattr(lasso_method, "_fit_lasso_features", record_features)
    monkeypatch.setattr(QlibLinearWrapper, "fit", record_fit)
    days, panel, labels, cfg = _selection_panel()
    cfg["distribution_prefilter"] = {"enabled": True, "min_samples_per_date": 4, "skew_normal_threshold": .2}
    cfg["data_quality"] = {"max_factor_missing_rate": .01}

    def run():
        return run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()),
                                   str(days[25].date()), cfg)

    before, reference = run()
    panel.loc[days[19], "early"] = np.nan
    panel.loc[(days[20:25], "F"), "late"] = 1e6
    panel.loc[(days[20:25], "E"), "early"] = np.nan
    labels.loc[days[19:25]] = -1e6
    after, actual = run()
    (train, rules, audit, diagnostics), changed = designs
    pd.testing.assert_frame_equal(train, changed[0], check_exact=True)
    assert changed[1:] == (rules, audit, diagnostics)
    assert rules["late"] == "rank_zscore"
    assert audit["missing_rate_by_factor"]["early"] == 0
    first, second = holdouts
    assert first["feature_names"] == second["feature_names"] == ["early"]
    assert first["coefficients"] == second["coefficients"]
    assert first["intercept"] == second["intercept"]
    assert actual["validation_r2"] == second["validation_r2"]
    assert actual["feature_names"] == ["late"]
    assert reference["feature_names"] == ["early"]
    assert actual["n_train_samples"] == reference["n_train_samples"] == 25 * 6
    assert actual["training_window_audit"]["missing_rate_by_factor"]["early"] == pytest.approx(11 / 150)
    assert not before.equals(after)
    replay = _bundle_replay(tmp_path, panel.xs(days[-1]), list("ABCDEF"), days[-1], actual, cfg)
    pd.testing.assert_series_equal(after.xs(days[-1]).rename(replay.name), replay, atol=1e-12)


@pytest.mark.parametrize("metric", ["r2", "topk_return"])
@pytest.mark.parametrize("model", ["lasso", "elasticnet", "ridge", "quantile_elasticnet"])
def test_cv_recovers_early_feature_after_late_missingness(metric, model):
    from sklearn.linear_model import ElasticNet, Lasso, Ridge
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    days, panel, labels, cfg = _selection_panel()
    cfg.update(model_type=model, param_search_metric=metric, l1_ratio_range=[.5],
               top_k_size=1, data_quality={"max_factor_missing_rate": .05})
    # The second training prefix and final fit drop early. Fold one must retain it.
    panel.loc[days[6:9], "early"] = np.nan
    labels.loc[days[6:25]] = panel.loc[days[6:25], "late"]
    _, info = run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()),
                                  str(days[25].date()), cfg)
    assert info["feature_names"] == ["late"]
    scores = []
    for name, tr, va in [("early", days[:5], days[6:12]), ("late", days[:11], days[12:19])]:
        train = panel.loc[tr, [name]].dropna()
        valid = panel.loc[va, [name]].dropna()
        estimator = {
            "lasso": Lasso(alpha=.001), "ridge": Ridge(alpha=.001),
            "elasticnet": ElasticNet(alpha=.001, l1_ratio=.5),
            "quantile_elasticnet": QuantileElasticNet(
                alpha=.001, l1_ratio=.5, quantile=.8, tol=1e-5 if metric == "topk_return" else 1e-4,
            ),
        }[model]
        estimator.fit(train.values, labels.loc[train.index].values)
        target = labels.loc[valid.index].values
        pred = estimator.predict(valid.values)
        if metric == "topk_return":
            scores.append(target[pred.argmax()])
        else:
            scores.append(1 - np.mean((pred - target) ** 2) / np.var(target))
    assert info["cv_score"] == pytest.approx(np.mean(scores), abs=1e-8)


@pytest.mark.parametrize("metric", ["mse", "r2", None])
@pytest.mark.parametrize("foldwise", [True, False], ids=["fold-designs", "ridgecv"])
def test_ridge_cv_metric_selects_by_fold_loss(tmp_path, metric, foldwise):
    days, panel, labels, cfg = _selection_panel()
    panel = panel[["early"]].copy()
    # Equally weighted folds disagree on shrinkage. R² magnifies the low-variance fold.
    labels.loc[days[6:12]] *= .1
    labels.loc[days[12:19]] *= 5
    cfg.update(model_type="ridge", lasso_alpha_range=[1., 1000.], n_alphas=2)
    if metric is not None:
        cfg["param_search_metric"] = metric
    if not foldwise:
        cfg.pop("pre_selection")

    def score(alpha):
        scores = []
        for train, valid in [(days[:5], days[6:12]), (days[:11], days[12:19])]:
            # Centered one-feature Ridge has a closed form and zero intercept.
            x = panel.loc[train, "early"].to_numpy()
            slope = (x @ labels.loc[train].to_numpy()) / (x @ x + alpha)
            y = labels.loc[valid].to_numpy()
            mse = np.mean((slope * panel.loc[valid, "early"].to_numpy() - y) ** 2)
            scores.append(1 - mse / np.var(y) if metric == "r2" else -mse)
        return np.mean(scores)

    expected = {a: score(a) for a in cfg["lasso_alpha_range"]}
    winner = max(expected, key=expected.get)
    assert winner == (1000. if metric == "r2" else 1.)
    args = (labels, str(days[0].date()), str(days[25].date()), cfg)
    prefix, info = run_lasso_synthesis(_synthesizer(), panel, *args)
    assert info["alpha"] == winner
    assert info["cv_metric"] == (metric or "mse")
    assert info["cv_score"] == pytest.approx(expected[winner])
    if metric != "r2":
        assert info["cv_score"] <= 0

    future = panel.loc[[days[-1]]].rename(index={days[-1]: days[-1] + pd.offsets.BDay()})
    extended, later = run_lasso_synthesis(_synthesizer(), pd.concat([panel, future * 1e6]), *args)
    for key in ("alpha", "cv_metric", "cv_score", "coefficients", "intercept"):
        assert later[key] == info[key]
    pd.testing.assert_series_equal(extended.loc[prefix.index], prefix, check_exact=True)
    replay = _bundle_replay(tmp_path, panel.xs(days[-1]), list("ABCDEF"), days[-1], info, cfg)
    pd.testing.assert_series_equal(prefix.xs(days[-1]).rename(replay.name), replay, atol=1e-12)


@pytest.mark.parametrize("selector", ["ic", "barra", "cluster"])
def test_early_fit_matches_truncated_panel_through_reentry(tmp_path, monkeypatch, selector):
    from sklearn.linear_model import Lasso
    from factor_synthesis.qlib_adapter import qlib_linear_model as linear

    days, panel, labels, cfg = _selection_panel()
    cfg.update(frequency="1d", param_search_metric="gt_score", top_k_size=1,
               eval_truncate_bottom_pct=.2, rerank_top_m=1)
    if selector == "barra":
        cfg.pop("pre_selection")
        group = tmp_path / "groups.json"
        group.write_text(json.dumps({
            "groups": {"test": {"factors": ["early", "late"]}},
            "default_strategy": {"method": "ic_ir", "min_abs_ic": .9, "top_n_per_group": 1},
            "cross_group_settings": {"min_total_factors": 1},
        }))
        cfg["barra_preselection"] = {"enabled": True, "config_path": str(group)}
    if selector == "cluster":
        cfg.pop("pre_selection")
        cfg["hierarchical_clustering"] = {
            "enabled": True, "selection_metric": "ic", "fallback_top_n": 1, "max_factors": 1,
        }
    # E leaves for two sessions and re-enters in the training prefix.
    panel = panel.drop([(days[1], "E"), (days[2], "E")])
    prefix = panel.loc[days[:5], ["early"]]
    expected = Lasso(alpha=.001).fit(prefix.values, labels.loc[prefix.index].values)
    observed = []
    fit = linear._fit_linear_estimator

    def record(model, x, y, **kwargs):
        result = fit(model, x, y, **kwargs)
        if len(y) == len(prefix):
            np.testing.assert_array_equal(x, prefix.values)
            observed.append(result.predict(x))
        return result

    monkeypatch.setattr(linear, "_fit_linear_estimator", record)
    for change in (False, True):
        if change:
            panel.loc[days[12:16], "early"] = np.nan
            panel.loc[days[12:19], "late"] *= 100
            labels.loc[days[12:19]] = -panel.loc[days[12:19], "late"]
        _, info = run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()),
                                      str(days[25].date()), cfg)
        assert np.isfinite(info["rerank_score"])
    assert len(observed) == 4  # First fold of native-objective CV and reranking in each run.
    for prediction in observed:
        np.testing.assert_array_equal(prediction, expected.predict(prefix.values))


def test_empty_early_fold_fails_without_recutting():
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    days, panel, labels, cfg = _selection_panel()
    panel.loc[days[:2], :] = np.nan
    cfg["data_quality"] = {"max_factor_missing_rate": .2}
    with pytest.raises(LabelIsolationError, match="no surviving features"):
        run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()), str(days[25].date()), cfg)


@pytest.mark.parametrize("use_cv", [True, False])
def test_nested_pair_search_does_not_inherit_final_support(monkeypatch, use_cv):
    days, panel, labels, cfg = _selection_panel()
    panel["anchor"] = 0.1 * panel["early"]
    panel.loc[days[16:19], "early"] = np.nan
    cfg.update(
        model_type="elasticnet", lasso_use_cv=use_cv, l1_ratio_range=[.5], top_k_size=1, cv_rebalance_stride=1,
        _training_factor_names=["early", "late"],
        target_residualization={"enabled": True, "baseline_factor": "anchor",
                                "weights": {"anchor": 1.}, "residualize_training_target": False},
        support_stability={"enabled": True, "aggregation": "equal_weight_bagging",
                           "complementary_pairs": 3, "block_trading_days": 2,
                           "nested_complementary_pairs": [1, 2, 3]},
    )
    if not use_cv:
        with pytest.raises(ValueError, match="lasso_use_cv|nested_complementary_pairs"):
            run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()),
                                str(days[25].date()), cfg)
        return
    members = QlibLinearWrapper._ordered_bagging_members
    observed = []

    def record(self, X, y, index, weights, **kwargs):
        result = members(self, X, y, index, weights, **kwargs)
        observed.append((index.unique(0), set(result["members"][0]["coefficients"])))
        return result

    monkeypatch.setattr(QlibLinearWrapper, "_ordered_bagging_members", record)
    _, info = run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()),
                                  str(days[25].date()), cfg)
    assert [names for _, names in observed] == [{"early"}, {"early"}, {"late"}]
    assert [len(dates) for dates, _ in observed] == [7, 15, 25]
    audit = info["nested_subagging_cv"]
    assert audit["folds"][1]["validation_start"] == str(days[16].date())
    assert audit["scores"] == {"1": 0., "2": 0., "3": 0.}


def test_oos_model_refits_full_eligible_window():
    from sklearn.linear_model import Lasso

    days, panel, labels, cfg = _selection_panel()
    labels.loc[days[20:25]] *= -1
    _, info = run_lasso_synthesis(
        _synthesizer(), panel, labels, str(days[0].date()), str(days[25].date()), cfg,
    )
    expected = Lasso(alpha=.001).fit(panel.loc[labels.index, ["early"]], labels)
    assert info["coefficients"]["early"] == pytest.approx(expected.coef_[0])

    assert info["n_train_samples"] == len(labels)
    diagnostic = Lasso(alpha=.001).fit(panel.loc[days[:19], ["early"]], labels.loc[days[:19]])
    assert info["validation_r2"] == pytest.approx(
        diagnostic.score(panel.loc[days[20:25], ["early"]], labels.loc[days[20:25]])
    )


@pytest.mark.parametrize("metric", ["r2", "topk_return"])
@pytest.mark.parametrize("model", ["lasso", "elasticnet", "ridge", "quantile_elasticnet"])
def test_fixed_design_refits_without_searching_again(model, metric, monkeypatch):
    from sklearn.linear_model import ElasticNet, Lasso, Ridge
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet

    days, panel, labels, cfg = _selection_panel()
    cfg.pop("pre_selection")
    cfg.update(model_type=model, param_search_metric=metric, l1_ratio_range=[.5],
               lasso_alpha_range=[.001, .1], top_k_size=1)
    labels.loc[days[20:25]] = 2 * panel.loc[days[20:25], "late"] + 1
    splits = QlibLinearWrapper._splits
    searches = []

    def record(self, index):
        searches.append(index.unique(0))
        return splits(self, index)

    monkeypatch.setattr(QlibLinearWrapper, "_splits", record)
    result, info = run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()),
                                       str(days[25].date()), cfg)
    assert len(searches) == 1 and searches[0].equals(days[:19])
    alpha, ratio = info["alpha"], info["l1_ratio"]
    expected = {
        "lasso": Lasso(alpha=alpha), "ridge": Ridge(alpha=alpha),
        "elasticnet": ElasticNet(alpha=alpha, l1_ratio=ratio),
        "quantile_elasticnet": QuantileElasticNet(
            alpha=alpha, l1_ratio=ratio, quantile=.8, tol=1e-5 if metric == "topk_return" else 1e-4,
        ),
    }[model].fit(panel.loc[labels.index].values, labels.values)
    np.testing.assert_allclose(list(info["coefficients"].values()), expected.coef_, atol=1e-10)
    assert info["intercept"] == pytest.approx(expected.intercept_)
    np.testing.assert_allclose(result.values, expected.predict(panel.loc[result.index].values), atol=1e-10)


def _objective_panel(model, metric, foldwise):
    days, panel, labels, cfg = _selection_panel()
    labels.loc[days[6:12]] *= .1
    labels.loc[days[12:19]] *= 5
    cfg.update(model_type=model, lasso_alpha_range=[.001, 2.7], n_alphas=2,
               l1_ratio_range=[.25, .75] if model == "quantile_elasticnet" else [.9])
    if metric:
        cfg["param_search_metric"] = metric
    if not foldwise:
        cfg.pop("pre_selection")
    return days, panel[["early"]].copy(), labels, cfg


def _run_objective(days, panel, labels, cfg):
    return run_lasso_synthesis(_synthesizer(), panel, labels, str(days[0].date()),
                               str(days[25].date()), cfg)


@pytest.mark.parametrize("model", ["lasso", "elasticnet"])
@pytest.mark.parametrize("foldwise", [True, False])
@pytest.mark.parametrize("metric", [None, "mse", "r2"])
def test_linear_objective_reversal(model, foldwise, metric):
    days, panel, labels, cfg = _objective_panel(model, metric, foldwise)
    _, info = _run_objective(days, panel, labels, cfg)
    assert info["cv_metric"] == (metric or "mse")
    assert info["alpha"] == pytest.approx(2.7 if metric == "r2" else .001)
    # Closed form for a centered, one-column design.
    ratio = .9 if model == "elasticnet" else 1.
    alpha = info["alpha"]
    scores = []
    for tr, va in [(days[:5], days[6:12]), (days[:11], days[12:19])]:
        x = panel.loc[tr, "early"]
        slope = max(0., (x * labels.loc[tr]).mean() - alpha * ratio) / (
            (x ** 2).mean() + alpha * (1 - ratio))
        truth = labels.loc[va].values
        mse = np.mean((panel.loc[va, "early"].values * slope - truth) ** 2)
        scores.append(1 - mse / np.var(truth) if metric == "r2" else -mse)
    assert info["cv_score"] == pytest.approx(np.mean(scores))


@pytest.mark.parametrize("foldwise", [True, False])
@pytest.mark.parametrize("metric", [None, "pinball_score", "mse", "r2", "topk_return"])
def test_quantile_objective_and_diagnostics(metric, foldwise):
    from factor_synthesis.qlib_adapter.quantile_elasticnet import QuantileElasticNet
    from sklearn.metrics import mean_pinball_loss, r2_score

    days, panel, labels, cfg = _objective_panel("quantile_elasticnet", metric, foldwise)
    cfg.update(quantile_tau=.8, top_k_size=1)
    _, info = _run_objective(days, panel, labels, cfg)
    assert info["cv_metric"] == (metric or "pinball_score")
    assert info["cv_candidate_count"] == 4
    assert info["l1_ratio_grid"] == [.25, .75]
    if metric == "topk_return":
        np.testing.assert_allclose(
            [(row["alpha"], row["l1_ratio"]) for row in info["cv_results"]],
            [(a, r) for a in cfg["lasso_alpha_range"] for r in cfg["l1_ratio_range"]],
        )
    else:
        assert info["cv_evaluated_candidate_count"] == 4
        expected = (2.7, .75) if metric == "r2" else (.001, .25)
        assert (info["alpha"], info["l1_ratio"]) == pytest.approx(expected)

    def predict(train, valid, alpha, ratio):
        estimator = QuantileElasticNet(alpha=alpha, l1_ratio=ratio, quantile=.8,
                                       tol=1e-5 if metric == "topk_return" else 1e-4)
        estimator.fit(panel.loc[train].values, labels.loc[train].values)
        return labels.loc[valid].values, estimator.predict(panel.loc[valid].values)

    alpha, ratio = info["alpha"], info["l1_ratio"]
    assert ratio in cfg["l1_ratio_range"]
    if metric != "topk_return":
        scores = []
        for tr, va in [(days[:5], days[6:12]), (days[:11], days[12:19])]:
            y, pred = predict(tr, va, alpha, ratio)
            scores.append({"mse": -np.mean((y - pred) ** 2), "r2": r2_score(y, pred),
                           "pinball_score": -mean_pinball_loss(y, pred, alpha=.8)}[info["cv_metric"]])
        assert info["cv_score"] == pytest.approx(np.mean(scores))
    for name, train, valid in [("train", days[:25], days[:25]),
                               ("validation", days[:19], days[20:25])]:
        y, pred = predict(train, valid, alpha, ratio)
        assert info[name + "_r2"] == pytest.approx(r2_score(y, pred))
        assert info[name + "_pinball"] == pytest.approx(-mean_pinball_loss(y, pred, alpha=.8))


@pytest.mark.parametrize("model", ["lasso", "elasticnet", "quantile_elasticnet"])
def test_linear_objective_reentry_and_bundle_prefix(tmp_path, model):
    days, panel, labels, cfg = _objective_panel(model, "r2", True)
    oos = pd.bdate_range(days[-1], periods=4)
    last = panel.loc[[days[-1]]]
    panel = pd.concat([panel, last.rename(index={days[-1]: oos[1]}),
                       -last.rename(index={days[-1]: oos[2]})])
    panel = panel.drop([(days[2], "E"), (days[3], "E"), (oos[1], "E")])
    panel.loc[(days[8], "A"), "early"] = np.nan
    prefix, info = _run_objective(days, panel, labels, cfg)
    future = last.rename(index={days[-1]: oos[3]})
    extended, later = _run_objective(days, pd.concat([panel, future * -1e6]), labels, cfg)
    pd.testing.assert_series_equal(extended.loc[prefix.index], prefix, check_exact=True)
    for key in ("alpha", "l1_ratio", "cv_metric", "cv_score", "coefficients", "intercept"):
        assert later[key] == info[key]
    assert prefix.groupby(level=0).size().tolist() == [6, 5, 6]
    assert [(day, "E") in prefix.index for day in oos[:3]] == [True, False, True]
    if info["n_selected"]:
        assert prefix.loc[oos[2], "E"] != prefix.loc[oos[0], "E"]
    else:
        np.testing.assert_allclose(prefix, info["intercept"], atol=1e-12)
    for day, scores in prefix.groupby(level=0):
        replay = _bundle_replay(tmp_path, panel.xs(day), list(panel.xs(day).index), day, info, cfg)
        pd.testing.assert_series_equal(scores.xs(day).rename(replay.name), replay, atol=1e-12)
    saved = json.loads((tmp_path / "lasso_model_bundle_test.json").read_text())
    selection = saved["index"]["models"][0]["selection"]
    assert selection["cv_metric"] == "r2"
    assert selection["cv_score"] == info["cv_score"]


@pytest.mark.parametrize("foldwise", [False, True])
@pytest.mark.parametrize("limit", [1, 2, 99])
def test_truncated_r2_shortlists_by_mse(foldwise, limit):
    days, panel, labels, cfg = _objective_panel("lasso", "r2", foldwise)
    cfg.update(eval_truncate_bottom_pct=.2, rerank_top_m=limit)
    _, info = _run_objective(days, panel, labels, cfg)
    assert info["cv_candidate_count"] == 2
    assert info["cv_evaluated_candidate_count"] == min(limit, 2)
    assert info["alpha"] == pytest.approx(.001 if limit == 1 else 2.7)
    if limit > 1:
        assert info["cv_score"] == pytest.approx(.462806, abs=1e-6)


def test_quantile_r2_intercept_only_winner_replays(tmp_path):
    days, panel, labels, cfg = _objective_panel("quantile_elasticnet", "r2", True)
    cfg["quantile_tau"] = .8
    local, info = _run_objective(days, panel, labels, cfg)
    assert (info["alpha"], info["l1_ratio"]) == pytest.approx((2.7, .75))
    assert info["n_selected"] == 0
    day = days[-1]
    replay = _bundle_replay(tmp_path, panel.xs(day), list("ABCDEF"), day, info, cfg)
    pd.testing.assert_series_equal(local.xs(day).rename(replay.name), replay, atol=1e-12)

    from factor_synthesis.orchestration import rolling_runner as runner

    synth = _synthesizer()
    synth.config["output_settings"] = {"weights_output_dir": str(tmp_path)}
    plan = SimpleNamespace(synthesis_name="q", factor_group="f", method="lasso",
                           synthesis_config=cfg, training_factor_names=list(panel))
    window = SimpleNamespace(train_start_str=info["train_start"], train_end_str=info["train_end"],
                             predict_start=day, predict_end=day)
    state = runner.RollingFitState(lasso_weight_rows=[])
    runner._record_supervised_window_outcome(synth, plan, window, state, local, info)
    runner._persist_lasso_outputs(synth, plan, state)
    index = json.loads((tmp_path / "lasso_model_bundle_q.json").read_bytes())["index"]
    assert index["expected_model_count"] == len(index["models"]) == 1
    model = index["models"][0]
    assert model["weights"] == {"early": 0.0} and model["blend_only"] is False
    assert model["intercept"] == pytest.approx(info["intercept"])
    scores, _ = linear_signal(panel.xs(day), model)
    assert len(scores) == 6
    pd.testing.assert_series_equal(local.xs(day).rename(scores.name), scores, atol=1e-12)


@pytest.mark.parametrize("foldwise", [False, True])
def test_ridge_keeps_native_r2_without_custom_cv(foldwise):
    days, panel, labels, cfg = _objective_panel("ridge", "r2", foldwise)
    cfg.update(lasso_use_cv=True, lasso_alpha_range=[1., 1000.])
    _, info = _run_objective(days, panel, labels, cfg)
    assert info["cv_metric"] == "r2"
    assert info["alpha"] == pytest.approx(1000.)
    assert info["cv_score"] == pytest.approx(.49980456213317026)
    assert (info["l1_ratio"], info["l1_ratio_grid"]) == (0., [0.])
    cfg["lasso_use_cv"] = False
    with pytest.raises(ValueError, match="alpha"):
        _run_objective(days, panel, labels, cfg)


def test_quantile_pinball_is_saved_as_fit_evidence(tmp_path):
    from factor_synthesis.orchestration.rolling_runner import (
        _build_algorithm_model_evidence, _write_algorithm_model_evidence,
    )

    days, panel, labels, cfg = _objective_panel("quantile_elasticnet", "pinball_score", True)
    _, info = _run_objective(days, panel, labels, cfg)
    evidence = _build_algorithm_model_evidence(
        method="lasso", synthesis_name="q", model_infos=[info],
        diagnostics={}, synthesis_config=cfg,
    )
    path = _write_algorithm_model_evidence(tmp_path, evidence)
    fit = json.loads(path.read_bytes())["syntheses"]["q"]["windows"][0]["fit"]
    for key in ("train_r2", "validation_r2", "train_pinball", "validation_pinball"):
        assert np.isfinite(info[key])
        assert fit[key] == pytest.approx(info[key])


def test_quantile_config_rejects_explicit_null_tau():
    from utils.config.schemas.synthesis import SynthesisMethodConfig

    cfg = dict(method="lasso", factor_group="all", model_type="quantile_elasticnet",
               param_search_metric="r2", quantile_tau=None)
    with pytest.raises(ValueError, match="quantile_tau"):
        SynthesisMethodConfig.model_validate(cfg, strict=True)
    with pytest.raises(ValueError, match="quantile_tau"):
        QlibLinearWrapper(cfg)
    del cfg["quantile_tau"]
    assert SynthesisMethodConfig.model_validate(cfg, strict=True).quantile_tau == .8
    assert QlibLinearWrapper(cfg).quantile_tau == .8


@pytest.mark.parametrize("ratio", [.5, 0., 1.])
def test_quantile_intercept_only_winner_matches_static_blend_replay(tmp_path, ratio):
    days, panel, labels, cfg = _objective_panel("quantile_elasticnet", "r2", True)
    cfg.update(quantile_tau=.8, blend_with_original_ratio=ratio,
               blend_weights={"early": 1.0})
    local, info = _run_objective(days, panel, labels, cfg)
    assert (info["alpha"], info["l1_ratio"]) == pytest.approx((2.7, .75))
    assert info["n_selected"] == 0
    day = days[-1]
    replay = _bundle_replay(tmp_path, panel.xs(day), list("ABCDEF"), day, info, cfg)
    pd.testing.assert_series_equal(local.xs(day).rename(replay.name), replay, atol=1e-12)
    model, = json.loads((tmp_path / "lasso_model_bundle_test.json").read_bytes())["index"]["models"]
    assert model["blend_only"] is (ratio > 0)
    assert ("intercept" in model) is (ratio == 0)
    expected = panel.xs(day)["early"] * ratio if ratio else info["intercept"]
    np.testing.assert_allclose(replay, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", ["lasso", "lightgbm"])
def test_hourly_search_calendar_and_prefix(method, tmp_path):
    from factor_synthesis.pipeline import run_lightgbm_synthesis
    from test_vectorbt_slot_backtest import _make_24x7_hourly_slot

    slot, prices, _ = _make_24x7_hourly_slot(tmp_path, symbols=tuple("ABCDEF"))
    dates = prices.index[:100]
    index = pd.MultiIndex.from_product([dates, list("ABCDEF")], names=["date", "stock_code"])
    x = pd.DataFrame({"alpha": np.tile(np.arange(6.), len(dates))}, index=index)
    y = x.alpha * .001 + np.repeat(np.tile([.01, -.01], 50), 6)
    cfg = dict(_label_exit_dates=dict(zip(dates, dates[6:])), target_period=6, top_k_size=1,
               target_cs_demean=False, cv_n_jobs=1)
    if method == "lasso":
        fit = run_lasso_synthesis
        cfg.update(param_search_metric="topk_sharpe", lasso_cv_folds=2, lasso_alpha_range=[.0001])
    else:
        fit = run_lightgbm_synthesis
        cfg.update(lgb_enable_param_search=True, lgb_param_search_metric="topk_sharpe",
                   lgb_search_cv_folds=2, lgb_search_n_candidates=1, lgb_n_jobs=1,
                   lgb_n_estimators=5, lgb_min_child_samples_grid=[2])

    def train(panel, labels):
        return fit(_synthesizer(), panel, labels, dates[0].isoformat(), dates[69].isoformat(),
                   cfg, slot=slot, frequency="1h")

    prefix, first = train(x.loc[:dates[84]], y.loc[:dates[84]])
    x.loc[dates[85]:] *= -1e6
    y.loc[dates[85]:] *= 1e6
    extended, other = train(x, y)
    assert len(prefix) and len(extended) > len(prefix)
    pd.testing.assert_series_equal(prefix, extended.loc[prefix.index], check_exact=True)
    if method == "lightgbm":
        search = first["param_search_info"]
        assert search == other["param_search_info"]
        assert search["periods_per_year"] == 8760 and search["effective_periods_per_year"] == 1460
    else:
        assert first["cv_score"] == other["cv_score"] and np.isfinite(first["cv_score"])
        _, daily = fit(_synthesizer(), x, y, dates[0].isoformat(), dates[69].isoformat(),
                       dict(cfg, periods_per_year=252), frequency="1h")
        assert daily["cv_score"] != 0
        assert first["cv_score"] == pytest.approx(daily["cv_score"] * np.sqrt(8760 / 252))


def test_skip_short_week_needs_resolved_calendar():
    from factor_synthesis.qlib_adapter.cv_metrics import resolve_label_annualization
    from utils.session_calendar import SessionCalendar
    from utils.stock_pool_schedule import generate_rebalance_dates, load_pool_policy, resolve_schedule

    schedule = dict(unit="week", session=5, short_period="skip", include_previous=False)
    root = dict(label_definition={"mode": "next_rebalance_open"},
                stock_pool=dict(use_dynamic_pools=True, schedule=schedule))
    with pytest.raises(ValueError, match="calendar"):
        resolve_label_annualization(root, {}, None, "1d")
    cal = SessionCalendar("short", "2026-01-05", "2026-02-01", custom_sessions={
        "timezone": "UTC", "weekdays": list(range(5)),
        "segments": [{"open": "09:00", "close": "16:00"}],
        "overrides": {"2026-01-14": None, "2026-01-28": None},
    })
    slot = SimpleNamespace(calendar=cal, market_db_profile=None)
    for rule, expected in [("skip", [9, 23]), ("last_session", [9, 16, 23, 30])]:
        schedule["short_period"] = rule
        spec = resolve_schedule(load_pool_policy(), schedule)
        dates = generate_rebalance_dates(cal, cal.start, cal.end, spec)
        assert dates.day.tolist() == expected
        rate = resolve_label_annualization(root, {}, slot, "1d")
        assert rate["effective_periods_per_year"] == 52 * len(dates) / 4
    schedule["short_period"] = "raise"
    with pytest.raises(ValueError, match="fewer than 5"):
        resolve_label_annualization(root, {}, slot, "1d")
    schedule.update(short_period="skip", interval=2, anchor="2026-01-05")
    assert resolve_label_annualization(root, {}, slot, "1d")["periods_per_year"] == 26
    schedule["anchor"] = "2026-01-12"
    with pytest.raises(ValueError, match="No eligible"):
        resolve_label_annualization(root, {}, slot, "1d")


def test_skip_short_month_uses_declared_coverage_and_holding_period():
    from factor_synthesis.qlib_adapter.cv_metrics import resolve_label_annualization
    from utils.session_calendar import SessionCalendar

    schedule = dict(unit="month", session=-2, short_period="skip")
    root = dict(label_definition={"mode": "next_rebalance_close"},
                stock_pool=dict(use_dynamic_pools=True, schedule=schedule),
                performance_evaluation={"top_k_strategy": {"holding_period": 2}})
    sessions = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-02-02", "2026-04-01", "2026-04-02"])
    cal = SessionCalendar.from_sessions(sessions, "2026-01-01", "2026-04-30")
    result = resolve_label_annualization(root, {}, None, "1d", cal)
    assert result == dict(periods_per_year=6, target_period=2, effective_periods_per_year=3)
    partial = SessionCalendar.from_sessions(sessions, "2026-01-02", "2026-04-30")
    with pytest.raises(ValueError, match="calendar"):
        resolve_label_annualization(root, {}, None, "1d", partial)
    schedule["months"] = [1, 3]
    assert resolve_label_annualization(root, {}, None, "1d", cal)["periods_per_year"] == 1
    schedule["session"] = 3
    with pytest.raises(ValueError):
        resolve_label_annualization(root, {}, None, "1d", cal)


@pytest.mark.parametrize("unit, end, closed_start, closed_end, expected, rate", [
    ("week", "2026-02-01", "2026-01-12", "2026-01-16", ["01-09", "01-23", "01-30"], 39),
    ("month", "2026-04-30", "2026-02-01", "2026-02-28", ["01-07", "03-06", "04-07"], 9),
])
def test_last_session_annualization_excludes_fully_closed_period(
    unit, end, closed_start, closed_end, expected, rate,
):
    from factor_synthesis.qlib_adapter.cv_metrics import resolve_label_annualization
    from utils.session_calendar import SessionCalendar
    from utils.stock_pool_schedule import generate_rebalance_dates, load_pool_policy, resolve_schedule

    start = "2026-01-05" if unit == "week" else "2026-01-01"
    sessions = pd.bdate_range(start, end).difference(pd.bdate_range(closed_start, closed_end))
    cal = SessionCalendar.from_sessions(sessions, start, end)
    schedule = dict(unit=unit, session=5, short_period="last_session", include_previous=False)
    root = dict(label_definition={"mode": "next_rebalance_open"},
                stock_pool=dict(use_dynamic_pools=True, schedule=schedule))
    dates = generate_rebalance_dates(cal, start, end, resolve_schedule(load_pool_policy(), schedule))
    assert dates.strftime("%m-%d").tolist() == expected
    result = resolve_label_annualization(root, {}, None, "1d", cal)
    assert result["effective_periods_per_year"] == rate
