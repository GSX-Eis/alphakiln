"""Equivalence tests for the warm-start + joblib CV grid scorer.

These guard the optimisation in ``QlibLinearWrapper._score_param_grid_cv`` that
replaced the legacy per-(alpha, l1, fold) cold-start loops in
``_rerank_top_alphas`` and ``_fit_with_custom_cv``.

Contract:
1. Serial cold-start (cv_warm_start=false, cv_n_jobs=1) must reproduce the exact
   per-pair CV scores of an independent reference implementation.
2. Parallel cold-start (cv_n_jobs>1) must equal serial cold-start bit-for-bit.
3. Warm-start (cv_warm_start=true) must select the SAME best (alpha, l1_ratio)
   and produce numerically-equivalent scores (convexity => same optimum up to
   solver tolerance), including with a non-trivial ``sample_weight``.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import ElasticNet

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

_mod = importlib.import_module("factor_synthesis.qlib_adapter.qlib_linear_model")
QlibLinearWrapper = _mod.QlibLinearWrapper
CVMetricEvaluator = importlib.import_module(
    "factor_synthesis.qlib_adapter.cv_metrics"
).CVMetricEvaluator

LOGGER = logging.getLogger("test_warmstart")


def test_deflated_sharpe_uses_shared_custom_cv():
    assert "deflated_sharpe" in QlibLinearWrapper.CUSTOM_CV_METRICS


def test_custom_cv_fails_closed_without_finite_scores(monkeypatch):
    X, y, index = _make_panel()
    wrapper = QlibLinearWrapper(
        {
            **_config(warm_start=False, n_jobs=1),
            "_label_exit_dates": {d: d + pd.Timedelta(days=1) for d in index.get_level_values(0).unique()},
            "model_type": "ridge",
            "param_search_metric": "deflated_sharpe",
            "lasso_alpha_range": [0.001, 0.01],
            "lasso_cv_folds": 3,
            "factor_count_grid": None,
        },
        logger=LOGGER,
    )
    monkeypatch.setattr(wrapper, "_score_param_grid_cv", lambda *args, **kwargs: {})

    with pytest.raises(ValueError, match="No finite deflated_sharpe CV scores"):
        wrapper._fit_with_custom_cv(X, y, index)


def test_refit_estimator_regularization_params_are_not_reported_as_defaults():
    model = ElasticNet(alpha=0.003, l1_ratio=0.7)
    read_param = _mod._fitted_regularization_param

    assert read_param(model, "alpha", 0.0) == 0.003
    assert read_param(model, "l1_ratio", 1.0) == 0.7


def _make_panel(n_dates: int = 40, n_stocks: int = 30, n_features: int = 6, seed: int = 7):
    """Synthetic panel with a MultiIndex (datetime, instrument) and a signal."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    stocks = [f"S{i:03d}" for i in range(n_stocks)]
    index = pd.MultiIndex.from_product([dates, stocks], names=["datetime", "instrument"])

    n = len(index)
    X = rng.normal(size=(n, n_features))
    true_beta = np.array([0.8, -0.5, 0.3, 0.0, 0.0, 0.1])[:n_features]
    y = X @ true_beta + rng.normal(scale=0.5, size=n)
    return X, y, index


def _config(warm_start: bool, n_jobs: int) -> dict:
    return {
        "model_type": "elasticnet",
        "lasso_max_iter": 20000,
        "positive": False,
        "random_state": 42,
        "l1_ratio_range": [0.3, 0.7],
        "param_search_metric": "ic",
        "top_k_size": 5,
        "target_period": 5,
        "cv_warm_start": warm_start,
        "cv_n_jobs": n_jobs,
        "cv_backend": "loky",
    }


def _score(config: dict, X, y, index, cv_splits, param_pairs):
    wrapper = QlibLinearWrapper(config, logger=LOGGER)
    wrapper.model_type = config["model_type"]
    evaluator = CVMetricEvaluator(
        config["param_search_metric"], config, LOGGER, n_trials=len(param_pairs)
    )
    return wrapper._score_param_grid_cv(
        X, y, index, None, cv_splits, param_pairs, evaluator
    )


def _reference_scores(config, X, y, index, cv_splits, param_pairs, sample_weight=None):
    """Independent cold-start reference (no warm start, no joblib)."""
    date_groups = index.get_level_values(0).values
    evaluator = CVMetricEvaluator(
        config["param_search_metric"], config, LOGGER, n_trials=len(param_pairs)
    )
    out: dict[tuple[float, float], float] = {}
    for alpha, l1 in param_pairs:
        scores = []
        for tr, va in cv_splits:
            model = ElasticNet(
                alpha=alpha, l1_ratio=l1, max_iter=config["lasso_max_iter"],
                tol=1e-4, positive=False, random_state=42,
            )
            sw = sample_weight[tr] if sample_weight is not None else None
            model.fit(X[tr], y[tr], sample_weight=sw)
            pred = model.predict(X[va])
            s = evaluator.evaluate(pred, y[va], date_groups[va])
            if not np.isnan(s) and s > float("-inf"):
                scores.append(s)
        if scores:
            out[(alpha, l1)] = float(np.mean(scores))
    return out


def _splits(index, n_splits: int = 4):
    dates = index.get_level_values(0)
    unique_dates = np.array(sorted(dates.unique()))
    folds = np.array_split(unique_dates, n_splits)
    splits = []
    for f in folds:
        val_mask = np.asarray(dates.isin(f))
        train_mask = ~val_mask
        splits.append((np.where(train_mask)[0], np.where(val_mask)[0]))
    return splits


def _best(scores: dict, param_pairs):
    best_key, best_val = None, -np.inf
    for pair in param_pairs:
        entry = scores.get(pair)
        if entry is None:
            continue
        val = entry["score"] if isinstance(entry, dict) else entry
        if val > best_val:
            best_val, best_key = val, pair
    return best_key


def test_cold_start_serial_matches_reference():
    X, y, index = _make_panel()
    cv_splits = _splits(index)
    param_pairs = [(a, l1) for a in [1e-3, 1e-2, 1e-1] for l1 in [0.3, 0.7]]

    cold = _score(_config(warm_start=False, n_jobs=1), X, y, index, cv_splits, param_pairs)
    ref = _reference_scores(
        _config(warm_start=False, n_jobs=1), X, y, index, cv_splits, param_pairs
    )

    assert set(cold.keys()) == set(ref.keys())
    for key in ref:
        np.testing.assert_allclose(cold[key]["score"], ref[key], rtol=1e-9, atol=1e-12)


def test_parallel_matches_serial_cold_start():
    X, y, index = _make_panel(seed=11)
    cv_splits = _splits(index)
    param_pairs = [(a, l1) for a in [1e-3, 1e-2, 1e-1] for l1 in [0.3, 0.7]]

    serial = _score(_config(warm_start=False, n_jobs=1), X, y, index, cv_splits, param_pairs)
    parallel = _score(_config(warm_start=False, n_jobs=4), X, y, index, cv_splits, param_pairs)

    assert set(serial.keys()) == set(parallel.keys())
    for key in serial:
        np.testing.assert_allclose(
            serial[key]["score"], parallel[key]["score"], rtol=1e-12, atol=1e-12
        )


def test_warm_start_selects_same_best_and_scores():
    X, y, index = _make_panel(seed=13)
    cv_splits = _splits(index)
    param_pairs = [(a, l1) for a in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1] for l1 in [0.3, 0.7]]

    cold = _score(_config(warm_start=False, n_jobs=1), X, y, index, cv_splits, param_pairs)
    warm = _score(_config(warm_start=True, n_jobs=1), X, y, index, cv_splits, param_pairs)

    assert _best(cold, param_pairs) == _best(warm, param_pairs)
    for key in cold:
        np.testing.assert_allclose(
            cold[key]["score"], warm[key]["score"], rtol=1e-4, atol=1e-5
        )


def test_warm_start_equivalence_with_sample_weight():
    X, y, index = _make_panel(seed=17)
    cv_splits = _splits(index)
    param_pairs = [(a, l1) for a in [1e-3, 1e-2, 1e-1] for l1 in [0.3, 0.7]]

    rng = np.random.default_rng(23)
    sample_weight = rng.uniform(0.5, 1.5, size=len(index))

    cfg_cold = _config(warm_start=False, n_jobs=1)
    cfg_warm = _config(warm_start=True, n_jobs=1)

    wrapper_cold = QlibLinearWrapper(cfg_cold, logger=LOGGER)
    wrapper_warm = QlibLinearWrapper(cfg_warm, logger=LOGGER)
    evaluator = CVMetricEvaluator(cfg_cold["param_search_metric"], cfg_cold, LOGGER,
                                  n_trials=len(param_pairs))

    cold = wrapper_cold._score_param_grid_cv(
        X, y, index, sample_weight, cv_splits, param_pairs, evaluator
    )
    warm = wrapper_warm._score_param_grid_cv(
        X, y, index, sample_weight, cv_splits, param_pairs, evaluator
    )
    ref = _reference_scores(cfg_cold, X, y, index, cv_splits, param_pairs, sample_weight)

    # Cold path reproduces the weighted reference exactly.
    for key in ref:
        np.testing.assert_allclose(cold[key]["score"], ref[key], rtol=1e-9, atol=1e-12)
    # Warm path selects the same best and stays within solver tolerance.
    assert _best(cold, param_pairs) == _best(warm, param_pairs)
    for key in cold:
        np.testing.assert_allclose(
            cold[key]["score"], warm[key]["score"], rtol=1e-4, atol=1e-5
        )


def test_nere3265_import_qlib_linear_model_preserves_global_rng_state():
    """NERE-3265 TD-P1-16: importing qlib_linear_model must not mutate global numpy/stdlib RNG state."""
    import random

    np.random.seed(98765)
    random.seed(98765)
    _ = np.random.rand(3), random.random()
    np_state_before = np.random.get_state()
    py_state_before = random.getstate()
    expected_np = np.random.rand(4)
    expected_py = [random.random() for _ in range(3)]

    np.random.set_state(np_state_before)
    random.setstate(py_state_before)
    # Execute the import without replacing the class already bound by the pipeline.
    reloaded = importlib.util.module_from_spec(_mod.__spec__)
    _mod.__spec__.loader.exec_module(reloaded)
    np_state_after = np.random.get_state()
    py_state_after = random.getstate()

    assert np_state_after[0] == np_state_before[0]
    np.testing.assert_array_equal(np_state_after[1], np_state_before[1])
    assert np_state_after[2:] == np_state_before[2:]
    assert py_state_after == py_state_before
    np.testing.assert_array_equal(np.random.rand(4), expected_np)
    assert [random.random() for _ in range(3)] == expected_py

    # Explicit set_random_seed remains callable and deterministic.
    reloaded.set_random_seed(7)
    a = (np.random.rand(), random.random())
    reloaded.set_random_seed(7)
    assert (np.random.rand(), random.random()) == a


def _rank_panel():
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    days = pd.bdate_range("2024-01-02", periods=18)
    keys = pd.MultiIndex.from_product([days, list("ABCDE")], names=["datetime", "instrument"])
    signal = np.tile(np.arange(5.), len(days))
    raw = pd.Series((signal - 2) / 100, index=keys)
    rank = raw.groupby(level=0).rank(pct=True) - 0.6
    data = FactorPilotDataset(
        pd.DataFrame({"x": signal}, index=keys), rank.to_frame("target"),
        {"train": (days[0], days[-1]), "valid": (days[-1], days[-1])},
    )
    data.raw_returns = raw.iloc[::-1].copy()
    cfg = {
        "frequency": "1d", "param_search_metric": "topk_return", "top_k_size": 1, "cv_n_jobs": 1,
        "lasso_cv_folds": 2, "lasso_alpha_range": [0.001], "l1_ratio_range": [0.5],
        "_label_exit_dates": dict(zip(days, days + pd.Timedelta(days=1))),
    }
    return data, cfg


@pytest.mark.parametrize("model", ["lasso", "ridge", "elasticnet", "quantile_elasticnet"])
def test_rank_cv_return_scale(model):
    data, cfg = _rank_panel()
    cfg["model_type"] = model
    first = QlibLinearWrapper(cfg).fit(data)
    data.raw_returns *= 10
    data.label_df["target"] = data.raw_returns.groupby(level=0).rank(pct=True) - 0.6
    scaled = QlibLinearWrapper(cfg).fit(data)
    ratio = {"ridge": 0., "lasso": 1.}.get(model, .5)
    assert (first["l1_ratio"], first["l1_ratio_grid"]) == (ratio, [ratio])
    assert first["cv_score"] == pytest.approx(0.02)
    assert scaled["cv_score"] == pytest.approx(0.20)
    assert scaled["coefficients"] == first["coefficients"]
    assert first["coefficients"]["x"] > 0


def test_rank_cv_tail_reverses_selection():
    data, cfg = _rank_panel()
    days = data.feature_df.index.levels[0]
    # E disappears twice, re-enters and suffers a tail loss on the final day.
    data.raw_returns = data.raw_returns.drop((days[7], "E"))
    data.raw_returns.loc[(days[12], "E")] = np.inf
    data.raw_returns.loc[(days[-1], "E")] = -0.9
    data.label_df.loc[days[-1], "target"] = [-0.2, 0., 0.2, 0.4, -0.4]
    cfg.update(lasso_alpha_range=[0.001, 10.], n_alphas=2,
               eval_truncate_bottom_pct=0.3, rerank_top_m=1)
    result = QlibLinearWrapper(cfg).fit(data)
    # Small alpha picks E (D when E is absent), all tied predictions pick A.
    assert result["alpha"] == pytest.approx(10.)
    assert result["cv_score"] == pytest.approx(-0.02)
    assert len(result["cv_results"]) == 2
    assert result["cv_results"][0]["score"] == pytest.approx((9 * .02 + 2 * .01 - .90) / 12)


@pytest.mark.parametrize("model", ["lasso", "elasticnet"])
def test_rank_cv_requires_raw_returns(model):
    data, cfg = _rank_panel()
    cfg["model_type"] = model
    data.raw_returns[:] = np.nan
    for metric in ("topk_return", "gt_score"):
        with pytest.raises(ValueError, match=f"No finite {metric}"):
            QlibLinearWrapper(dict(cfg, param_search_metric=metric, eval_truncate_bottom_pct=.2)).fit(data)
    del data.raw_returns
    with pytest.raises(ValueError, match="raw_returns"):
        QlibLinearWrapper(cfg).fit(data)


def test_rank_cv_net_dsr_charges_reentry_turnover():
    data, cfg = _rank_panel()
    cfg.update(param_search_metric="net_topk_dsr", cv_cost_rate=0.012)
    days = data.feature_df.index.levels[0]
    # Each validation fold holds E, D, D, E, E, E after removing unavailable keys.
    data.raw_returns = data.raw_returns.drop([(days[i], "E") for i in (7, 8, 13, 14)])
    result = QlibLinearWrapper(cfg).fit(data)
    net = pd.Series([.02, .01, .01, .02, .02, .02]) - .012 * np.array([1, 2, 0, 2, 0, 0])
    expected = CVMetricEvaluator("net_topk_dsr", cfg)._deflated_sharpe_from_returns(net)
    assert result["cv_score"] == pytest.approx(expected)


@pytest.mark.slow
def test_nested_elasticnet_uses_fold_candidates_before_late_missingness():
    from types import SimpleNamespace
    from factor_synthesis.pipeline.lasso_method import run_lasso_synthesis

    days = pd.bdate_range("2025-03-03", periods=27)
    idx = pd.MultiIndex.from_product([days, list("ABCDEFGHIJKL")], names=["date", "stock_code"])
    rng = np.random.default_rng(93)
    target = pd.Series(np.tile(np.arange(12.), len(days)), index=idx)
    panel = pd.DataFrame({f"f{i}": target + rng.normal(0, 1, len(idx)) for i in range(10)})
    panel["early"] = target
    cfg = {
        "_label_exit_dates": dict(zip(days, days[1:])), "cv_n_jobs": 1, "lasso_cv_folds": 2,
        "lasso_alpha_range": [.001], "l1_ratio_range": [.5], "model_type": "elasticnet",
        "param_search_metric": "topk_return", "top_k_size": 1,
        "hierarchical_clustering": {
            "enabled": True, "selection_metric": "ic", "parallel": {"enabled": False},
            "nested_distance_thresholds": [.2, .5, .8],
        },
    }
    synth = SimpleNamespace(logger=LOGGER, config={"rolling_window": {
        "min_train_samples": 2, "predict_window_days": 3,
    }})
    panel.loc[days[12:16], "early"] = np.nan
    _, info = run_lasso_synthesis(synth, panel, target.loc[days[:25]], str(days[0].date()),
                                  str(days[25].date()), cfg)
    audit = info["nested_hierarchical_cv"]
    assert "early" not in audit["outer_selected_features"]
    assert len(audit["folds"]) == 3
    for first, second in audit["folds"].values():
        assert first["selected_features"] == second["selected_features"] == ["early"]
        assert first["train_end"] == str(days[4].date())
        assert second["validation_start"] == str(days[12].date())
    assert info["cv_score"] == pytest.approx(11.)


@pytest.mark.parametrize("method", ["none", "return_magnitude"])
@pytest.mark.parametrize("mode", ["topk_return", "r2", "bagging"])
def test_half_life_on_each_fit(method, mode, monkeypatch):
    data, cfg = _rank_panel()
    cfg.update(sample_weight_method=method, sample_weight_half_life=3., sample_weight_decay=.1,
               sample_weight_config={"cross_sectional": False})
    keys = data.feature_df.index
    data.feature_df["x"] = np.arange(len(keys), dtype=float)
    if mode == "bagging":
        cfg.pop("param_search_metric")
        cfg.update(model_type="elasticnet", support_stability={
            "enabled": True, "aggregation": "equal_weight_bagging",
            "block_trading_days": 3, "complementary_pairs": 1,
        })
    else:
        cfg.update(param_search_metric=mode)
    data.raw_returns = data.raw_returns.drop(keys[4])
    seen = []
    fit = _mod._fit_linear_estimator

    def record(model, X, y, *, sample_weight):
        seen.append((keys[X[:, 0].astype(int)], sample_weight.copy()))
        return fit(model, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(_mod, "_fit_linear_estimator", record)
    QlibLinearWrapper(cfg).fit(data)
    if mode == "bagging":
        assert len(seen) == 2
        assert seen[0][0].append(seen[1][0]).sort_values().equals(keys)
    else:
        assert len({len(index) for index, _ in seen}) >= 3
    for index, actual in seen:
        days = index.get_level_values(0)
        expected = 2. ** (-(days.max() - days).days.to_numpy() / 3.)
        if method != "none":
            raw = data.raw_returns.reindex(index)
            expected *= (raw.clip(lower=0) + .01).fillna(0).values
        np.testing.assert_allclose(actual, expected / expected.mean(), rtol=1e-12)


def test_zero_weight_training_fold_fails():
    data, cfg = _rank_panel()
    cfg.update(sample_weight_method="return_magnitude", sample_weight_config={"epsilon": 0.})
    data.raw_returns.loc[data.raw_returns.index.get_level_values(0) < data.feature_df.index[-1][0]] = -.1
    with pytest.raises(ValueError, match="all zero"):
        QlibLinearWrapper(cfg).fit(data)


def test_stable_support_refit_weights_use_retained_features():
    from unittest.mock import patch
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    days = pd.date_range("2025-01-06", periods=4)
    keys = pd.MultiIndex.from_product([days, range(10)], names=["datetime", "instrument"])
    x = np.tile(np.arange(10.), 4)
    features = pd.DataFrame({"signal": x, "opposite": -x}, index=keys)
    labels = pd.DataFrame({"target": x}, index=keys)
    data = FactorPilotDataset(features, labels, {
        "train": (days[0], days[1]), "valid": (days[2], days[3]),
    })
    data.raw_returns = pd.Series(x * np.repeat([1, 1, -1, -1], 10) / 100, index=keys).iloc[::-1]
    config = dict(model_type="elasticnet", positive=True, lasso_alpha_range=[.001],
                  l1_ratio_range=[.5], sample_weight_ic_based=True, support_stability=dict(
                      enabled=True, block_trading_days=1, complementary_pairs=1,
                      support_target=1, minimum_support=1, maximum_support=1))
    with patch.object(_mod, "_fit_linear_estimator", wraps=_mod._fit_linear_estimator) as fit:
        info = QlibLinearWrapper(config).fit(data)
    assert info["feature_names"] == ["signal"]
    weights = fit.call_args.kwargs["sample_weight"]
    np.testing.assert_allclose(weights, np.repeat([11., 11., 1., 1.], 10) / 6)


@pytest.mark.parametrize("metric", ["ic", "topk_return"])
def test_nested_ic_weights_use_representatives(metric):
    from unittest.mock import patch
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    days = pd.date_range("2025-01-06", periods=6)
    keys = pd.MultiIndex.from_product([days, range(10)], names=["datetime", "instrument"])
    x = np.tile(np.arange(10.), len(days))
    # The full design has zero mean IC. Absolute correlation clusters all ten
    # features together, with the name tie-break selecting the positive f0.
    features = pd.DataFrame({f"f{i}": (-1)**i * x for i in range(10)}, index=keys)
    data = FactorPilotDataset(features, pd.DataFrame({"target": x}, index=keys), {
        "train": (days[0], days[-1]), "valid": (days[-1], days[-1]),
    })
    signs = (-1.) ** np.arange(len(days))
    data.raw_returns = pd.Series(x * signs.repeat(10) / 100, index=keys).iloc[::-1]
    cfg = dict(model_type="elasticnet", lasso_alpha_range=[.001], l1_ratio_range=[.5],
               param_search_metric=metric, top_k_size=1, lasso_cv_folds=2, cv_n_jobs=1,
               _label_exit_dates=dict(zip(days, days + pd.Timedelta(days=1))),
               sample_weight_ic_based=True, sample_weight_half_life=2,
               sample_weight_method="return_magnitude",
               hierarchical_clustering=dict(selection_metric="ic", bypass_global_cache=True,
                                            nested_distance_thresholds=[.2, .5, .8]))
    with patch.object(_mod, "_fit_linear_estimator", wraps=_mod._fit_linear_estimator) as fit:
        data.linear_selection = QlibLinearWrapper(cfg).fit(data)
        info = QlibLinearWrapper(cfg).fit(data)
    assert info["feature_names"] == ["f0"]
    # Three thresholds, two purged folds, then selection and frozen-choice refits.
    assert [len(call.args[1]) for call in fit.call_args_list] == [10, 30] * 3 + [60, 60]
    for call in fit.call_args_list:
        design = call.args[1]
        n = len(design) // 10
        np.testing.assert_array_equal(design, x[:len(design), None])
        magnitude = np.where(signs[:n, None] > 0, 1 + np.arange(10.), 1.)
        decay = 2. ** ((np.arange(n) - n + 1) / 2)
        expected = magnitude / magnitude.mean(axis=1, keepdims=True)
        expected *= (decay * np.where(signs[:n] > 0, 11., 1.))[:, None]
        np.testing.assert_allclose(call.kwargs["sample_weight"], expected.ravel() / expected.mean())


@pytest.mark.parametrize("model", ["lasso", "elasticnet"])
@pytest.mark.parametrize("foldwise", [False, True])
@pytest.mark.parametrize("metric", ["mse", "r2", "gt_score"])
def test_truncated_objective_parallel(model, foldwise, metric):
    data, cfg = _rank_panel()
    cfg.update(model_type=model, param_search_metric=metric, eval_truncate_bottom_pct=.2,
               lasso_alpha_range=[.001, 10.], n_alphas=2, rerank_top_m=2, cv_backend="threading")
    if foldwise:
        data.linear_fold_features = lambda tr, va: data.feature_df.iloc[np.r_[tr, va]].copy()
    serial, parallel = [QlibLinearWrapper(dict(cfg, lasso_n_jobs=j)).fit(data) for j in (1, 2)]
    for key in ("alpha", "l1_ratio", "cv_metric", "cv_score", "coefficients"):
        assert serial[key] == parallel[key]
    assert serial["cv_metric"] == serial["rerank_metric"] == metric
    assert serial["cv_score"] == serial["rerank_score"]
    assert serial["cv_evaluated_candidate_count"] == serial["cv_folds"] == 2
    assert serial["alpha"] == pytest.approx(.001)
    if metric == "gt_score":
        assert serial["cv_score"] > 0
    else:
        # Drop A each day. The response is exactly .2 * (x - 2).
        ratio = .5 if model == "elasticnet" else 1.
        slope = (.4 - .001 * ratio) / (2 + .001 * (1 - ratio))
        mse = np.mean(((slope - .2) * np.arange(-1, 3)) ** 2)
        assert serial["cv_score"] == pytest.approx(-mse if metric == "mse" else 1 - mse / .05)


@pytest.mark.parametrize("options", [
    *[{"rerank_top_m": m} for m in (True, 0, -1, 1.5)],
    *[{"model_type": model, "eval_truncate_bottom_pct": .2}
      for model in ("ridge", "quantile_elasticnet")],
    {"model_type": "elasticnet", "support_stability": {"enabled": True},
     "eval_truncate_bottom_pct": .2},
    {"model_type": "elasticnet", "support_stability": {"enabled": True},
     "param_search_metric": "r2"},
    {"param_search_metric": "pinball_score"},
    {"lasso_use_cv": False, "param_search_metric": "topk_return",
     "eval_truncate_bottom_pct": .3, "rerank_top_m": 2},
    {"lasso_use_cv": False, "param_search_metric": "ic"},
    {"lasso_use_cv": False, "param_search_metric": "r2"},
    {"lasso_use_cv": False, "eval_truncate_bottom_pct": .2},
    {"lasso_use_cv": False, "model_type": "quantile_elasticnet", "param_search_metric": "mse"},
])
def test_linear_objective_rejects_unsupported_options(options):
    from utils.config.schemas.synthesis import validate_synthesis_options

    for check in (validate_synthesis_options, QlibLinearWrapper):
        with pytest.raises(ValueError):
            check(options)


def test_truncated_objective_finite_folds_and_ties():
    data, cfg = _rank_panel()
    cfg.update(lasso_alpha_range=[10., 20.], n_alphas=2, eval_truncate_bottom_pct=.2,
               param_search_metric="gt_score", rerank_top_m=100)
    days = data.feature_df.index.levels[0]
    data.raw_returns.loc[days[6:12]] = np.nan
    result = QlibLinearWrapper(cfg).fit(data)
    assert result["cv_evaluated_candidate_count"] == 2
    assert result["cv_folds"] == 1 and result["alpha"] == pytest.approx(20.)
    assert np.isfinite(result["cv_score"])


def test_truncated_objective_undefined_r2():
    data, cfg = _rank_panel()
    cfg.update(eval_truncate_bottom_pct=.2, param_search_metric="r2")
    days = data.feature_df.index.levels[0]
    # Leave one validation observation in each fold. R² needs at least two.
    data.label_df.loc[days[6:], "target"] = np.nan
    for i in (6, 12):
        data.label_df.loc[(days[i], "A"), "target"] = -.4
    with pytest.raises(ValueError, match="No finite r2 reranking"):
        QlibLinearWrapper(cfg).fit(data)


def test_truncated_objective_constant_and_scaled_targets():
    rng = np.random.default_rng(3840)
    for scale in np.geomspace(1e-7, 1e7, 20):
        pred = rng.normal(size=12) * scale
        y = rng.normal(size=12) * scale
        dates = np.repeat([0, 1], 6)
        keep = pred >= np.repeat(np.sort(pred.reshape(2, 6))[:, 1], 6)
        mse = np.mean((pred[keep] - y[keep]) ** 2)
        for metric, score in (("mse", -mse), ("r2", 1 - mse / np.var(y[keep]))):
            evaluator = CVMetricEvaluator(metric, {"eval_truncate_bottom_pct": .2})
            assert evaluator.evaluate(pred, y, dates) == pytest.approx(score)
    evaluator = CVMetricEvaluator("r2", {})
    assert evaluator.evaluate(np.ones(3), np.ones(3), np.zeros(3)) == 1.
    assert evaluator.evaluate(np.zeros(3), np.ones(3), np.zeros(3)) == 0.


def test_fixed_lasso_prefix_and_replay():
    from sklearn.linear_model import Lasso
    from utils.config.schemas.synthesis import SynthesisMethodConfig

    cfg = dict(method="lasso", factor_group="f", model_type="lasso", lasso_use_cv=False, alpha=.05)
    assert SynthesisMethodConfig.model_validate(cfg).alpha == .05
    cfg["lasso_alpha_range"] = [.01, 1.]
    for cutoff in (8, 12):
        for shock in (False, True):
            data, _ = _rank_panel()
            days = data.feature_df.index.levels[0]
            data.segments["train"] = (days[0], days[cutoff])
            data.segments["valid"] = (days[cutoff], days[cutoff])
            data.linear_fold_features = lambda *_: pytest.fail("unexpected CV")
            if shock:
                data.feature_df.loc[days[cutoff + 1:]] = 1e6
                data.label_df.loc[days[cutoff + 1:]] = -1e6
            else:
                data.feature_df = data.feature_df.loc[:days[cutoff]]
                data.label_df = data.label_df.loc[:days[cutoff]]
            wrapper = QlibLinearWrapper(cfg)
            info = wrapper.fit(data)
            assert type(wrapper.model) is Lasso and wrapper.model.alpha == .05
            assert info["cv_folds"] == 0 and info["cv_score"] is None
            actual = wrapper.predict(data, "train")
            x = data.feature_df.loc[actual.index, "x"]
            np.testing.assert_allclose(actual, x * info["coefficients"]["x"] + info["intercept"], atol=1e-12)
            np.testing.assert_allclose(actual, (x - 2) * .175, atol=1e-12)
            if shock:
                pd.testing.assert_series_equal(actual, prefix)
            else:
                prefix = actual


@pytest.mark.parametrize("options", [{}, {"alpha": 0}, {"alpha": np.inf}, {"alpha": True},
                                     {"lasso_alpha_range": [.1, .2]}, {"alpha": -.1}])
def test_fixed_alpha_required(options):
    data, _ = _rank_panel()
    with pytest.raises(ValueError, match="alpha"):
        QlibLinearWrapper(dict(lasso_use_cv=False, **options)).fit(data)


@pytest.mark.parametrize("model", ["elasticnet", "quantile_elasticnet", "ridge"])
def test_fixed_singleton(model):
    data, _ = _rank_panel()
    cfg = dict(model_type=model, lasso_use_cv=False, lasso_alpha_range=[.01], l1_ratio_range=[.7])
    info = QlibLinearWrapper(cfg).fit(data)
    assert info["alpha"] == .01 and info["cv_folds"] == 0
    assert info["l1_ratio"] == (0. if model == "ridge" else .7)


@pytest.mark.parametrize("grid", [[10., 1.], [0], [-1, 2, 3], [np.nan], [np.inf], [], [[1]], "bad", .1])
def test_invalid_linear_grid(grid):
    with pytest.raises(ValueError, match="lasso_alpha_range"):
        _mod._resolve_alpha_grid({"lasso_alpha_range": grid}, LOGGER)


@pytest.mark.parametrize("ratios", [[.1, .9], [-.1], [1.1], [np.nan]])
def test_fixed_ratio_required(ratios):
    data, _ = _rank_panel()
    with pytest.raises(ValueError, match="l1_ratio"):
        QlibLinearWrapper(dict(model_type="elasticnet", lasso_use_cv=False, alpha=.01,
                               l1_ratio_range=ratios)).fit(data)


def test_shared_training_options():
    with pytest.raises(ValueError, match="lasso_alpha_range"):
        QlibLinearWrapper({"alpha_grid": [10., 20.]})
    with pytest.raises(ValueError, match="eval_truncate_bottom_pct"):
        _mod.validate_synthesis_options(dict(method="lightgbm", eval_truncate_bottom_pct=1.))


@pytest.mark.parametrize("model", ["ridge", "lasso", "elasticnet", "quantile_elasticnet"])
def test_weighted_fold_r2(model):
    from sklearn.metrics import r2_score
    from sklearn.linear_model import RidgeCV

    data, cfg = _rank_panel()
    cfg.update(model_type=model, param_search_metric="r2", lasso_alpha_range=[.001, 10.], n_alphas=2)
    wrapper = QlibLinearWrapper(cfg)
    wrapper.feature_names = ["x"]
    X, y, index = data.feature_df.values, data.label_df.values.ravel(), data.feature_df.index
    weights = np.ones(len(y))
    folds = []
    for train, valid in wrapper._splits(index):
        weights[valid[-1]] = .01
        y[valid[-1]] = -5.
        folds.append(_mod._Fold(X, y, index, weights, None, None, ["x"], train, valid))
    native = wrapper._fit_with_sklearn_cv(X, y, index, weights)
    if model == "ridge":
        assert isinstance(wrapper.model, RidgeCV)
    explicit = wrapper._fit_with_sklearn_cv(X, y, index, weights, folds=folds)
    scores = []
    for fold in folds:
        tr, va = fold.train, fold.valid
        wrapper.model.fit(X[tr], y[tr], sample_weight=weights[tr])
        scores.append(r2_score(y[va], wrapper.model.predict(X[va]), sample_weight=weights[va]))
    assert explicit["cv_score"] == pytest.approx(np.mean(scores), abs=1e-9)
    assert native["alpha"] == explicit["alpha"]
    assert native["cv_score"] == pytest.approx(explicit["cv_score"], abs=1e-9)
    if model == "quantile_elasticnet":
        pinball = QlibLinearWrapper(dict(cfg, param_search_metric="pinball_score"))
        pinball.feature_names = ["x"]
        info = pinball._fit_with_sklearn_cv(X, y, index, weights, folds=folds)
        assert np.isfinite(info["cv_score"]) and info["cv_score"] < 0


def test_support_seed_fallback_and_override():
    data, _ = _rank_panel()
    data.label_df["target"] *= np.repeat(np.arange(1., 19.), 5)

    def members(seed, **options):
        cfg = dict(model_type="elasticnet", random_state=seed, lasso_alpha_range=[.001],
                   support_stability=dict(enabled=True, aggregation="equal_weight_bagging",
                                          block_trading_days=2, complementary_pairs=2, **options))
        return QlibLinearWrapper(cfg).fit(data)["support_stability"]["members"]

    assert members(7) != members(31)
    assert members(7) == members(31, random_seed=7)
    assert members(None) == members(42)
    assert members(0) == members(None, random_seed=0) != members(42)


@pytest.mark.parametrize("grid", [None, [.2, 1.]])
def test_fixed_alpha_is_valid_in_selection_record(grid):
    from factor_synthesis.orchestration.bundle_emitter import build_lasso_selection_record

    data, _ = _rank_panel()
    cfg = dict(model_type="lasso", lasso_use_cv=False, alpha=.05)
    if grid is not None:
        cfg["lasso_alpha_range"] = grid
    record = build_lasso_selection_record(QlibLinearWrapper(cfg).fit(data), cfg)
    assert (record["alpha"], record["cv_folds"], record["alpha_invalid"]) == (.05, 0, False)
    assert record["alpha_grid_min"] == record["alpha_grid_max"] == .05


@pytest.mark.parametrize("grid", [[10., 1.], [0.], [np.nan], []])
def test_fixed_alpha_rejects_invalid_configured_range(grid):
    data, _ = _rank_panel()
    cfg = dict(model_type="lasso", lasso_use_cv=False, alpha=.05, lasso_alpha_range=grid)
    with pytest.raises(ValueError, match="lasso_alpha_range"):
        QlibLinearWrapper(cfg).fit(data)


@pytest.mark.parametrize("options", [{"enabled": False}, {}])
def test_fixed_fit_allows_disabled_nested_support_config(options):
    cfg = dict(model_type="elasticnet", lasso_use_cv=False, alpha=.05,
               l1_ratio_range=[.5])
    data, _ = _rank_panel()
    expected = QlibLinearWrapper(cfg).fit(data)
    data, _ = _rank_panel()
    cfg["support_stability"] = dict(options, nested_complementary_pairs=[1, 2, 3])
    actual = QlibLinearWrapper(cfg).fit(data)
    assert (actual["alpha"], actual["cv_folds"]) == (.05, 0)
    assert actual["coefficients"] == expected["coefficients"]
