from __future__ import annotations

import inspect
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from factor_synthesis.lgb_compat import lgb_eval_kwargs
from factor_synthesis.pipeline.lightgbm_method import _prepare_lgb_data
from factor_synthesis.qlib_adapter.custom_objectives import QlibCustomObjectives
from factor_synthesis.qlib_adapter.qlib_lgb_model import QlibLGBWrapper


def test_prepare_lgb_data_sorts_date_and_instrument() -> None:
    index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2024-01-03"), "000003.XSHE"),
            (pd.Timestamp("2024-01-02"), "000002.XSHE"),
            (pd.Timestamp("2024-01-02"), "000001.XSHE"),
            (pd.Timestamp("2024-01-03"), "000001.XSHE"),
        ],
        names=["date", "stock_code"],
    )
    features = pd.DataFrame({"factor": [3.0, 2.0, 1.0, 4.0]}, index=index)
    target = pd.Series([0.3, 0.2, 0.1, 0.4], index=index)

    sorted_features, sorted_target, groups = _prepare_lgb_data(
        features, target, {"objective": "regression"}
    )

    expected = index.sort_values()
    assert sorted_features.index.equals(expected)
    assert sorted_target.index.equals(expected)
    assert groups is None


def test_lgb_eval_kwargs_adapts_to_estimator_signature() -> None:
    X_val = np.array([[1.0], [2.0]])
    y_val = np.array([0.1, 0.2])

    class _EvalSetOnly:
        def fit(self, X, y, eval_set=None):
            return self

    class _EvalXY:
        def fit(self, X, y, *, eval_X=None, eval_y=None):
            return self

    assert lgb_eval_kwargs(_EvalSetOnly(), X_val, y_val) == {"eval_set": [(X_val, y_val)]}
    xy_kwargs = lgb_eval_kwargs(_EvalXY(), X_val, y_val)
    assert xy_kwargs["eval_X"] is X_val and xy_kwargs["eval_y"] is y_val

    class _SpySubclass(lgb.LGBMRegressor):
        def fit(self, X, y, *args, **kwargs):
            return self

    spy_kwargs = lgb_eval_kwargs(_SpySubclass(), X_val, y_val)
    if "eval_X" in inspect.signature(lgb.LGBMModel.fit).parameters:
        assert set(spy_kwargs) == {"eval_X", "eval_y"}
    else:
        assert spy_kwargs == {"eval_set": [(X_val, y_val)]}


@pytest.mark.parametrize("mode", ["native_regression", "native_lambdarank", "custom_sklearn"])
def test_qlib_lgb_wrapper_emits_no_deprecation_warning_and_matches_oracle(monkeypatch, mode: str) -> None:
    """(I1/I5): QlibLGBWrapper sklearn/native fit paths emit zero LGBMDeprecationWarning."""
    rng = np.random.default_rng(11)
    n_dates, n_stocks = 10, 6
    dates = pd.date_range("2024-01-02", periods=n_dates)
    idx = pd.MultiIndex.from_product(
        [dates, [f"S{i:02d}" for i in range(n_stocks)]],
        names=["datetime", "instrument"],
    )
    X_all = pd.DataFrame(rng.normal(size=(len(idx), 4)), index=idx, columns=["f0", "f1", "f2", "f3"])
    if mode == "native_lambdarank":
        y_all = pd.Series(np.tile(np.arange(n_stocks) % 5, n_dates), index=idx, dtype=float)
    else:
        y_all = pd.Series(0.5 * X_all["f0"] - 0.3 * X_all["f1"] + 0.1 * rng.normal(size=len(idx)), index=idx)

    split = 7
    tr_mask = idx.get_level_values("datetime") < dates[split]
    va_mask = ~tr_mask
    X_tr, y_tr = X_all.loc[tr_mask], y_all.loc[tr_mask]
    X_va, y_va = X_all.loc[va_mask], y_all.loc[va_mask]

    cfg = {
        "objective": "lambdarank" if mode == "native_lambdarank" else "regression",
        "lgb_n_estimators": 12,
        "lgb_early_stopping_rounds": 3,
        "lgb_min_child_samples": 2,
        "lgb_n_jobs": 1,
        "lgb_random_state": 42,
    }
    if mode == "custom_sklearn":
        cfg["lgb_custom_objective"] = "synthetic_mse"
        monkeypatch.setattr(
            QlibCustomObjectives,
            "get_lgb_objective",
            staticmethod(lambda _name: (lambda y_true, y_pred: (y_pred - y_true, np.ones_like(y_true)))),
        )
        monkeypatch.setattr(
            QlibCustomObjectives,
            "get_lgb_eval_metric",
            staticmethod(lambda _name: (lambda y_true, y_pred: ("mse", float(np.mean((y_pred - y_true) ** 2)), False))),
        )

    wrapper = QlibLGBWrapper(cfg)
    wrapper.feature_names = list(X_all.columns)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if mode == "custom_sklearn":
            info = wrapper._fit_with_custom_objective(X_tr, y_tr, X_va, y_va)
        else:
            info = wrapper._fit_with_native(X_tr, y_tr, X_va, y_va)

    dep_warnings = [
        w for w in caught
        if issubclass(w.category, lgb.basic.LGBMDeprecationWarning)
        or (
            issubclass(w.category, (DeprecationWarning, FutureWarning, UserWarning))
            and any(tok in str(w.message) for tok in ("eval_set", "early_stopping_rounds", "verbose"))
        )
    ]
    assert dep_warnings == []
    assert info["best_iteration"] >= 1
    assert set(info["feature_importance"]) == set(X_all.columns)
    preds = wrapper.model.predict(X_va.values)
    assert np.isfinite(preds).all()

    # I1 prefix invariance on prediction input: perturbing future test rows does not alter earlier rows.
    X_va_perturbed = X_va.copy()
    X_va_perturbed.loc[dates[-1]] = 999.0
    preds_perturbed = wrapper.model.predict(X_va_perturbed.values)
    early_count = (va_mask & (idx.get_level_values("datetime") < dates[-1])).sum()
    np.testing.assert_allclose(preds[:early_count], preds_perturbed[:early_count], atol=0.0, rtol=0.0)

    # I5 deterministic parity against reference LightGBM estimator using identical mapped params.
    expects_eval_xy = "eval_X" in inspect.signature(lgb.LGBMModel.fit).parameters
    ref_params = wrapper._map_config_to_native_params()
    with warnings.catch_warnings(record=True) as ref_caught:
        warnings.simplefilter("always")
        if mode == "native_lambdarank":
            ref_model = lgb.LGBMRanker(**ref_params)
            g_tr = X_tr.groupby(level="datetime").size().values
            g_va = X_va.groupby(level="datetime").size().values
            ref_model.fit(
                X_tr.values, y_tr.values, group=g_tr,
                eval_set=[(X_va.values, y_va.values)], eval_group=[g_va], eval_names=["valid"],
                callbacks=[lgb.early_stopping(3, first_metric_only=True)],
            )
        elif mode == "native_regression":
            ref_model = lgb.LGBMRegressor(**ref_params)
            ref_model.fit(
                X_tr.values, y_tr.values,
                eval_set=[(X_va.values, y_va.values)], eval_names=["valid"],
                callbacks=[lgb.early_stopping(3, first_metric_only=True)],
            )
        else:
            ref_params["objective"] = QlibCustomObjectives.get_lgb_objective("synthetic_mse")
            ref_model = lgb.LGBMRegressor(**ref_params)
            ref_model.fit(
                X_tr.values, y_tr.values,
                eval_set=[(X_va.values, y_va.values)], eval_names=["valid"],
                eval_metric=QlibCustomObjectives.get_lgb_eval_metric("ic"),
                callbacks=[lgb.early_stopping(3, first_metric_only=True)],
            )
    ref_dep = [w for w in ref_caught if issubclass(w.category, lgb.basic.LGBMDeprecationWarning)]
    assert bool(ref_dep) is expects_eval_xy
    assert info["best_iteration"] == (getattr(ref_model, "best_iteration_", 0) or ref_model.n_estimators)
    np.testing.assert_allclose(preds, ref_model.predict(X_va.values), atol=1e-10)
