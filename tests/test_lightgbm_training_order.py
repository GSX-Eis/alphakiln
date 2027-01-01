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


@pytest.mark.parametrize("scale", [0.25, 3.7, 10.0])
@pytest.mark.parametrize(
    "entry_mode",
    ["direct_global", "lgb_sharpe_ungrouped", "lgb_topk_grouped"],
)
def test_sharpe_surrogate_weight_scale_invariance(scale: float, entry_mode: str) -> None:
    """NERE-3571 (C1/C2): positive weight scaling scales grad & hess equally so Newton step is invariant."""
    if entry_mode == "lgb_topk_grouped":
        preds = np.array([-0.2, 0.4, 0.1, 0.8, -0.5, 0.3, -0.1, 0.6, 0.2, -0.4], dtype=float)
        labels = np.array([0.2, -0.1, 0.4, -0.3, 0.1, -0.2, 0.5, -0.4, 0.3, 0.0], dtype=float)
        groups = np.array([5, 5])
    else:
        preds = np.array([-0.2, 0.4, 0.1, 0.8], dtype=float)
        labels = np.array([0.2, -0.1, 0.4, -0.3], dtype=float)
        groups = None

    n = len(preds)
    w1 = np.ones(n, dtype=float)
    ws = np.full(n, scale, dtype=float)
    x = np.arange(n * 2, dtype=float).reshape(n, 2)
    ds_params = {"verbose": -1, "min_data_in_bin": 1}

    if entry_mode == "direct_global":
        g1, h1 = QlibCustomObjectives._global_sharpe_loss(preds, labels, w1)
        g2, h2 = QlibCustomObjectives._global_sharpe_loss(preds, labels, ws)
        effective_scale = scale
    elif entry_mode == "lgb_sharpe_ungrouped":
        obj = QlibCustomObjectives.get_lgb_objective("sharpe_surrogate")
        ds1 = lgb.Dataset(x, label=labels, weight=w1, params=ds_params).construct()
        ds2 = lgb.Dataset(x, label=labels, weight=ws, params=ds_params).construct()
        g1, h1 = obj(preds, ds1)
        g2, h2 = obj(preds, ds2)
        effective_scale = float(ds2.get_weight()[0])
    else:
        obj = QlibCustomObjectives.get_lgb_objective("topk_sharpe")
        ds1 = lgb.Dataset(x, label=labels, weight=w1, group=groups, params=ds_params).construct()
        ds2 = lgb.Dataset(x, label=labels, weight=ws, group=groups, params=ds_params).construct()
        g1, h1 = obj(preds, ds1)
        g2, h2 = obj(preds, ds2)
        effective_scale = float(ds2.get_weight()[0])

    assert np.isfinite(g1).all() and np.isfinite(h1).all() and (h1 > 0).all()
    assert np.isfinite(g2).all() and np.isfinite(h2).all() and (h2 > 0).all()
    np.testing.assert_allclose(g2, g1 * effective_scale, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(h2, h1 * effective_scale, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(-g1 / h1, -g2 / h2, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("constant", [False, True])
def test_topk_sharpe_mixed_group_weight_scale(constant: bool) -> None:
    """NERE-3571 (P1 #1): mixed Sharpe + Pearson fallback groups preserve weight-scale invariance."""
    p = np.array([-0.2, 0.4, 0.1, 0.8, -0.5, 0.3, -0.1, 0.6, 0.2])
    if constant:
        p = np.zeros_like(p)
    y = np.array([0.2, -0.1, 0.4, -0.3, 0.1, -0.2, 0.5, -0.4, 0.3])
    w = np.array([1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 4.0])
    x = np.arange(18.0).reshape(9, 2)
    obj = QlibCustomObjectives.get_lgb_objective("topk_sharpe")

    def call(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ds = lgb.Dataset(
            x,
            label=y,
            weight=weight,
            group=[5, 4],
            params={"verbosity": -1, "num_threads": 1, "min_data_in_bin": 1},
        ).construct()
        return obj(p, ds)

    g1, h1 = call(w)
    g10, h10 = call(10.0 * w)
    np.testing.assert_allclose(-g10.sum() / h10.sum(), -g1.sum() / h1.sum(), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(g10, 10.0 * g1, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(h10, 10.0 * h1, rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(g1[w == 0.0], 0.0)
    np.testing.assert_array_equal(h1[w == 0.0], 0.0)
    np.testing.assert_array_equal(g10[w == 0.0], 0.0)
    np.testing.assert_array_equal(h10[w == 0.0], 0.0)


@pytest.mark.parametrize(
    "case_id,preds,labels,weights,groups",
    [
        (
            "C3_global_zero_weight",
            np.array([-0.2, 0.4, 0.1, 0.8]),
            np.array([0.2, -0.1, 0.4, -0.3]),
            np.array([0.0, 1.0, 1.0, 1.0]),
            None,
        ),
        (
            "C3_single_sample_zero_weight",
            np.array([0.5]),
            np.array([0.1]),
            np.array([0.0]),
            None,
        ),
        (
            "C4_global_all_zero",
            np.array([-0.2, 0.4, 0.1, 0.8]),
            np.array([0.2, -0.1, 0.4, -0.3]),
            np.zeros(4),
            None,
        ),
        (
            "C3_grouped_mixed_sharpe_and_degenerate_pearson",
            np.array([-0.2, 0.4, 0.1, 0.8, -0.5, 0.5, 0.5, 0.5, 0.5]),
            np.array([0.2, -0.1, 0.4, -0.3, 0.1, 0.1, -0.2, 0.3, 0.0]),
            np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
            np.array([5, 4]),
        ),
        (
            "C4_grouped_all_zero_with_small_fallback",
            np.array([-0.2, 0.4, 0.1, 0.8, -0.5, 0.1, 0.2, 0.3]),
            np.array([0.2, -0.1, 0.4, -0.3, 0.1, 0.3, -0.1, 0.2]),
            np.zeros(8),
            np.array([5, 3]),
        ),
    ],
)
def test_sharpe_surrogate_zero_weight_contracts(
    case_id: str,
    preds: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray | None,
) -> None:
    """NERE-3571 (C3/C4): zero-weight samples emit zero grad & hess across global, n=1, and grouped paths."""
    x = np.arange(len(preds) * 2, dtype=float).reshape(len(preds), 2)
    ds = lgb.Dataset(
        x, label=labels, weight=weights, group=groups,
        params={"verbose": -1, "min_data_in_bin": 1},
    ).construct()
    g, h = QlibCustomObjectives.sharpe_surrogate_loss(preds, ds)

    assert np.isfinite(g).all() and np.isfinite(h).all(), case_id
    zero_mask = weights == 0.0
    pos_mask = weights > 0.0
    if zero_mask.any():
        np.testing.assert_array_equal(g[zero_mask], 0.0)
        np.testing.assert_array_equal(h[zero_mask], 0.0)
    if pos_mask.any():
        assert (h[pos_mask] > 0.0).all(), case_id


@pytest.mark.parametrize(
    "case_id,preds,labels,groups",
    [
        ("C5_global_n4", np.array([-0.2, 0.4, 0.1, 0.8]), np.array([0.2, -0.1, 0.4, -0.3]), None),
        ("C5_global_n1", np.array([0.3]), np.array([-0.1]), None),
        (
            "C5_grouped_sharpe_and_pearson",
            np.array([-0.2, 0.4, 0.1, 0.8, -0.5, 0.3, -0.1, 0.6, 0.2]),
            np.array([0.2, -0.1, 0.4, -0.3, 0.1, -0.2, 0.5, -0.4, 0.3]),
            np.array([5, 4]),
        ),
        (
            "C5_grouped_constant_pearson",
            np.zeros(9),
            np.array([0.2, -0.1, 0.4, -0.3, 0.1, -0.2, 0.5, -0.4, 0.3]),
            np.array([5, 4]),
        ),
    ],
)
def test_sharpe_surrogate_none_vs_unit_weights_parity(
    case_id: str,
    preds: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray | None,
) -> None:
    """NERE-3571 (C5): direct kernel weights=None and weights=np.ones(n) match pointwise."""
    weights = np.ones(len(preds), dtype=float)
    if groups is None:
        loss = QlibCustomObjectives._global_sharpe_loss
        args = (preds, labels)
    else:
        loss = QlibCustomObjectives._cross_sectional_sharpe_loss
        args = (preds, labels, groups)
    for unweighted, unit_weighted in zip(loss(*args, None), loss(*args, weights)):
        np.testing.assert_array_equal(unweighted, unit_weighted, err_msg=case_id)


def test_sharpe_and_pearson_weight_validation_and_degenerate_fallback() -> None:
    """NERE-3571: n=1 positive weight unit, invalid weight rejection, and degenerate Pearson zero-weight hess."""
    # n=1 positive weight preserves weight unit and rejects negative weight
    g1, h1 = QlibCustomObjectives._global_sharpe_loss(np.array([0.2]), np.array([0.1]), np.array([1.0]))
    g10, h10 = QlibCustomObjectives._global_sharpe_loss(np.array([0.2]), np.array([0.1]), np.array([10.0]))
    np.testing.assert_array_equal(g1, np.array([0.0]))
    np.testing.assert_array_equal(h1, np.array([1.0]))
    np.testing.assert_array_equal(g10, np.array([0.0]))
    np.testing.assert_array_equal(h10, np.array([10.0]))
    with pytest.raises(ValueError, match="weights must be a finite nonnegative vector"):
        QlibCustomObjectives._global_sharpe_loss(np.array([0.2]), np.array([0.1]), np.array([-1.0]))

    # Degenerate constant preds in _global_pearson_loss zero out zero-weight hess without breaking contracts
    p_const = np.full(4, 0.5)
    y = np.array([0.1, -0.2, 0.3, 0.0])
    gp, hp = QlibCustomObjectives._global_pearson_loss(p_const, y, np.array([0.0, 1.0, 1.0, 1.0]))
    np.testing.assert_array_equal(gp, np.zeros(4))
    np.testing.assert_array_equal(hp, np.array([0.0, 1.0, 1.0, 1.0]))

    with pytest.raises(ValueError, match="positive total weight"):
        QlibCustomObjectives._global_pearson_loss(p_const, y, np.zeros(4))
    with pytest.raises(ValueError, match="positive total weight"):
        QlibCustomObjectives._global_pearson_loss(p_const, y, np.array([-1.0, 1.0, 1.0, 1.0]))


@pytest.mark.parametrize(
    "case_id,preds,labels,scale,small_mode,zero_idx",
    [
        (
            "codex_b2_constant_float32_labels",
            [-0.2, 0.4, 0.1, 0.8, -0.5, 0.0, 0.1, 0.2],
            [0.2, -0.1, 0.4, -0.3, 0.1, 0.45, 0.45, 0.45],
            2.0,
            "degenerate",
            None,
        ),
        (
            "opus_b2_near_tied_float32_labels",
            [-0.7, 0.3, 1.2, 0.8, -0.1, 0.4, 0.1, -0.6],
            [0.8, -0.2, 0.3, 0.1, -0.4, 0.29999998, 0.3, 0.30000004],
            10.0,
            "nondegenerate",
            None,
        ),
        (
            "collinear_near_tied_float32_labels",
            [-0.2, 0.4, 0.1, 0.8, -0.5, 0.0, 0.1, 0.2],
            [0.2, -0.1, 0.4, -0.3, 0.1, 0.29999998, 0.3, 0.30000004],
            10.0,
            "affine",
            None,
        ),
        (
            "affine_exact_power2_near_tied_float32_labels",
            [-0.2, 0.4, 0.1, 0.8, -0.5, 0.0, 0.125, 0.25],
            [0.2, -0.1, 0.4, -0.3, 0.1, 0.29999998, 0.3, 0.30000004],
            10.0,
            "affine",
            None,
        ),
        (
            "regular_nonconstant_mixed_group",
            [-0.2, 0.4, 0.1, 0.8, -0.5, 0.0, 0.1, 0.2],
            [0.2, -0.1, 0.4, -0.3, 0.1, -0.2, 0.5, -0.4],
            10.0,
            "nondegenerate",
            None,
        ),
        (
            "regular_mixed_group_with_zero_weight",
            [-0.2, 0.4, 0.1, 0.8, -0.5, 0.0, 0.1, 0.2],
            [0.2, -0.1, 0.4, -0.3, 0.1, -0.2, 0.5, -0.4],
            10.0,
            "affine",
            5,
        ),
        (
            "constant_active_labels_with_zero_weight_outlier",
            [-0.2, 0.4, 0.1, 0.8, -0.5, 0.0, 0.1, 0.2],
            [0.2, -0.1, 0.4, -0.3, 0.1, 9.9, 0.45, 0.45],
            10.0,
            "degenerate",
            5,
        ),
    ],
)
def test_topk_sharpe_real_lgb_dataset_small_group_float64_scale_invariance(
    case_id: str,
    preds: list[float],
    labels: list[float],
    scale: float,
    small_mode: str,
    zero_idx: int | None,
) -> None:
    """NERE-3581 + NERE-3886: small group (g_size=3) uses Sharpe directly with float64 weight-scale invariance; Pearson keeps float64 parity."""
    x = np.arange(16.0).reshape(8, 2)
    p = np.array(preds, dtype=float)
    base_w = np.ones(8, dtype=float)
    if zero_idx is not None:
        base_w[zero_idx] = 0.0
    obj = QlibCustomObjectives.get_lgb_objective("topk_sharpe")

    def call(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ds = lgb.Dataset(
            x,
            label=labels,
            group=[5, 3],
            weight=w,
            params={"verbosity": -1, "num_threads": 1, "min_data_in_bin": 1},
        ).construct()
        return obj(p, ds)

    g1, h1 = call(base_w)
    gs, hs = call(scale * base_w)

    assert np.isfinite(g1).all() and np.isfinite(h1).all(), case_id
    assert np.isfinite(gs).all() and np.isfinite(hs).all(), case_id
    np.testing.assert_allclose(gs, scale * g1, rtol=1e-12, atol=1e-12, err_msg=case_id)
    np.testing.assert_allclose(hs, scale * h1, rtol=1e-12, atol=1e-12, err_msg=case_id)

    # Small group (size 3 >= 2) matches _global_sharpe_loss directly (no Pearson fallback).
    ds_ref = lgb.Dataset(
        x, label=labels, group=[5, 3], weight=base_w,
        params={"verbosity": -1, "num_threads": 1, "min_data_in_bin": 1},
    ).construct()
    ref_g_small, ref_h_small = QlibCustomObjectives._global_sharpe_loss(
        p[5:], ds_ref.get_label()[5:], base_w[5:]
    )
    np.testing.assert_allclose(g1[5:], ref_g_small, rtol=1e-12, atol=1e-12, err_msg=case_id)
    np.testing.assert_allclose(h1[5:], ref_h_small, rtol=1e-12, atol=1e-12, err_msg=case_id)

    # Also keep NERE-3581 float64 precision parity coverage for _global_pearson_loss on float32 labels.
    lbl_f32 = np.asarray(labels[5:], dtype=np.float32)
    w_small = base_w[5:]
    pos_small = w_small > 0.0
    gp1, hp1 = QlibCustomObjectives._global_pearson_loss(p[5:], lbl_f32, w_small)
    gp64, hp64 = QlibCustomObjectives._global_pearson_loss(p[5:], lbl_f32.astype(np.float64), w_small)
    assert np.isfinite(gp1).all() and np.isfinite(hp1).all(), case_id
    np.testing.assert_allclose(gp1, gp64, rtol=1e-12, atol=1e-12, err_msg=case_id)
    np.testing.assert_allclose(hp1, hp64, rtol=1e-12, atol=1e-12, err_msg=case_id)
    if small_mode == "degenerate":
        np.testing.assert_array_equal(gp1, 0.0)
    elif small_mode == "affine":
        np.testing.assert_allclose(gp1, 0.0, rtol=0.0, atol=1e-12, err_msg=case_id)
    else:
        assert np.max(np.abs(gp1[pos_small])) > 1e-3, case_id

    if zero_idx is not None:
        assert g1[zero_idx] == 0.0 and h1[zero_idx] == 0.0
        assert gs[zero_idx] == 0.0 and hs[zero_idx] == 0.0


def test_global_sharpe_loss_float32_inputs_match_float64_and_scale() -> None:
    """NERE-3581: _global_sharpe_loss promotes float32 preds/labels to float64 identically across weights."""
    p32 = np.array([-0.2, 0.4, 0.1, 0.8, -0.5], dtype=np.float32)
    y32 = np.array([0.2, -0.1, 0.4, -0.3, 0.1], dtype=np.float32)
    p64 = p32.astype(np.float64)
    y64 = y32.astype(np.float64)
    loss = QlibCustomObjectives._global_sharpe_loss

    g_none, h_none = loss(p32, y32, None)
    g_one, h_one = loss(p32, y32, np.ones(5, dtype=np.float64))
    g_ten, h_ten = loss(p32, y32, np.full(5, 10.0, dtype=np.float64))

    assert g_none.dtype == np.float64 and h_none.dtype == np.float64
    np.testing.assert_array_equal(g_none, g_one)
    np.testing.assert_array_equal(h_none, h_one)
    np.testing.assert_allclose(g_ten, 10.0 * g_none, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(h_ten, 10.0 * h_none, rtol=1e-12, atol=0.0)

    for weights, actual in (
        (None, (g_none, h_none)),
        (np.ones(5, dtype=np.float64), (g_one, h_one)),
        (np.full(5, 10.0, dtype=np.float64), (g_ten, h_ten)),
    ):
        expected = loss(p64, y64, weights)
        for observed, reference in zip(actual, expected):
            np.testing.assert_allclose(observed, reference, rtol=1e-12, atol=0.0)


def test_prepare_lgb_data_binning_drops_constant_cross_sections_and_preserves_prefix_i1() -> None:
    """NERE-3721 P1-6 (I1): ranking binning drops constant-return dates, recomputes groups, and preserves prefix invariance."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    stocks = [f"S{i:02d}" for i in range(5)]
    idx_2 = pd.MultiIndex.from_product([dates[:2], stocks], names=["date", "stock_code"])
    X_2 = pd.DataFrame({"f0": np.arange(len(idx_2), dtype=float)}, index=idx_2)
    y_2 = pd.Series([0.01] * 5 + [0.0, 1.0, 2.0, 3.0, 4.0], index=idx_2)

    cfg = {"objective": "lambdarank", "label_type": "binning"}
    X_clean, y_clean, groups = _prepare_lgb_data(X_2, y_2, cfg)

    assert len(X_clean) == 5
    assert len(y_clean) == 5
    assert y_clean.notna().all()
    assert groups is not None
    assert groups.tolist() == [5]
    assert int(groups.sum()) == len(X_clean) == len(y_clean)
    assert X_clean.index.get_level_values("date").unique().tolist() == [dates[1]]

    # All-constant panel yields empty features/labels and empty groups without NaNs.
    y_all_const = pd.Series([0.01] * len(idx_2), index=idx_2)
    X_empty, y_empty, g_empty = _prepare_lgb_data(X_2, y_all_const, cfg)
    assert len(X_empty) == 0 and len(y_empty) == 0 and y_empty.notna().all()
    assert g_empty is not None and g_empty.tolist() == []

    # I1 prefix invariance: future dates (varying, extreme, or constant) never alter earlier rows or groups.
    idx_3 = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    X_3 = pd.DataFrame({"f0": np.arange(len(idx_3), dtype=float)}, index=idx_3)
    for future_returns in ([10.0, 20.0, 30.0, 40.0, 50.0], [1e6, -1e6, 1e6, 0.0, 5e5], [0.01] * 5):
        y_3 = pd.Series([0.01] * 5 + [0.0, 1.0, 2.0, 3.0, 4.0] + future_returns, index=idx_3)
        X_full, y_full, g_full = _prepare_lgb_data(X_3, y_3, cfg)
        prefix_mask = X_full.index.get_level_values("date") <= dates[1]
        pd.testing.assert_frame_equal(X_full.loc[prefix_mask], X_clean)
        pd.testing.assert_series_equal(y_full.loc[prefix_mask], y_clean)
        assert g_full is not None and int(g_full[0]) == 5


@pytest.mark.parametrize(
    "case",
    [
        "all_constant_pipeline",
        "constant_valid_fold_pipeline",
        "constant_train_fold_pipeline",
        "constant_valid_fold_adapter",
        "partial_constant_pipeline",
    ],
)
def test_lightgbm_ranking_binning_constant_folds_graceful_empty_and_partial_fit(case: str) -> None:
    """NERE-3721 P1-6: emptied original train/valid folds return empty without re-splitting; partial constant days fit cleanly."""
    import logging
    from types import SimpleNamespace
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline.lightgbm_method import (
        _run_lightgbm_with_qlib_adapter,
        run_lightgbm_synthesis,
    )

    rng = np.random.default_rng(3721)
    dates = pd.bdate_range("2025-01-06", periods=10)
    stocks = [f"S{i:02d}" for i in range(5)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame(
        {"f0": rng.normal(size=len(idx)), "f1": rng.normal(size=len(idx))},
        index=idx,
    )
    train_dates = dates[:6]
    exit_map = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}

    base_cfg = {
        "objective": "lambdarank",
        "label_type": "binning",
        "lgb_validation_fraction": 0.2,
        "lgb_n_estimators": 8,
        "lgb_early_stopping_rounds": 3,
        "lgb_min_child_samples": 2,
        "lgb_n_jobs": 1,
        "lgb_random_state": 42,
        "preprocess": {"f0": "rank_zscore", "f1": "rank_zscore"},
        "standardize": True,
    }
    synth = SimpleNamespace(
        logger=logging.getLogger("test_nere3721_p1_6"),
        config={
            "rolling_window": {"predict_window_days": 4, "min_train_samples": 10},
            "factor_groups": {"all": {"factors": ["f0", "f1"]}},
        },
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )

    if case == "constant_valid_fold_adapter":
        train_idx = pd.MultiIndex.from_product([train_dates, stocks], names=["date", "stock_code"])
        pred_idx = pd.MultiIndex.from_product([dates[6:], stocks], names=["date", "stock_code"])
        X_tr = panel.loc[train_idx].copy()
        # Simulate an all-NaN validation fold (last 2 dates) directly into DataConverter -> QlibLGBWrapper adapter.
        y_tr = pd.Series(
            np.concatenate([np.tile(np.arange(5, dtype=float), 4), np.full(10, np.nan)]),
            index=train_idx,
        )
        cfg = {**base_cfg, "_label_exit_dates": exit_map}
        preds, info, model = _run_lightgbm_with_qlib_adapter(
            synth,
            X_tr,
            y_tr,
            panel.loc[pred_idx],
            str(train_dates[0].date()),
            str(train_dates[-1].date()),
            cfg,
            synth.logger,
        )
        assert preds.empty and info == {} and model is None
        return

    raw_returns = np.tile(np.array([0.0, 0.01, 0.02, 0.03, 0.04]), len(dates))
    labels = pd.Series(raw_returns, index=idx, name="fwd_ret")
    if case == "all_constant_pipeline":
        labels[:] = 0.01
    elif case == "constant_valid_fold_pipeline":
        # Outer purge leaves dates[0..4]; dates[4] is the sole validation day -> must not re-split onto dates[3].
        labels.loc[dates[4]] = 0.01
    elif case == "constant_train_fold_pipeline":
        # Outer purge leaves dates[0..4]; inner purge leaves dates[0..2] as train -> emptying train returns empty.
        labels.loc[dates[:3]] = 0.01
    else:
        # First training date is constant; remaining train + original valid fold stay non-empty.
        labels.loc[dates[0]] = 0.01
    labels = labels.loc[labels.index.get_level_values("date") < dates[-1]].copy()
    labels.attrs["label_exit_dates"] = exit_map

    preds, info = run_lightgbm_synthesis(
        synth,
        panel,
        labels,
        str(train_dates[0].date()),
        str(train_dates[-1].date()),
        base_cfg,
    )
    if case in {"all_constant_pipeline", "constant_valid_fold_pipeline", "constant_train_fold_pipeline"}:
        assert preds.empty and info == {}
    else:
        assert not preds.empty and np.isfinite(preds.to_numpy(dtype=float)).all()
        # Outer exit purge leaves 5 dates (25 rows); dropping the constant first day leaves 20 rows.
        assert info.get("n_train_samples") == 20
        assert info.get("best_iteration", 0) >= 1


@pytest.fixture
def search_panel():
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    dates = pd.bdate_range("2025-03-03", periods=12)
    keys = pd.MultiIndex.from_product([dates, list("ABCDEFGHIJ")], names=["datetime", "instrument"])
    # Interleave unequal date groups to expose positional mistakes in ranking.
    keys = keys.delete([1, 82, 83])
    keys = keys[np.random.default_rng(9).permutation(len(keys))]
    signal = np.array([ord(code) - ord("A") for code in keys.get_level_values("instrument")])
    features = pd.DataFrame({"noise": signal % 2, "alpha": signal}, index=keys, dtype=float)
    labels = pd.DataFrame({"y": signal // 2}, index=keys, dtype=float)
    dataset = FactorPilotDataset(features, labels, {
        "train": (dates[0], dates[6]), "valid": (dates[8], dates[9]), "test": (dates[10], dates[11]),
    })
    dataset.scoring_returns = labels.y * 0.01 - 0.02
    config = dict(
        frequency="1d", _label_exit_dates=dict(zip(dates[:7], dates[1:8])),
        lgb_enable_param_search=True, lgb_param_search_metric="topk_return", lgb_param_search_top_k=1,
        lgb_lr_grid=[0.2], lgb_max_depth_grid=[3], lgb_num_leaves_grid=[7],
        lgb_min_child_samples_grid=[100, 2], lgb_search_n_candidates=2,
        lgb_n_estimators=8, lgb_early_stopping_rounds=3, lgb_n_jobs=1,
        lgb_feature_fraction=1.0, lgb_bagging_freq=0, lgb_random_state=11,
    )
    return dataset, config


@pytest.mark.parametrize("objective", ["lambdarank", "regression_l1", "regression"])
def test_native_search_replays_winner(search_panel, monkeypatch, objective):
    """I5: capture real estimators and compare every prediction with the winning fit."""
    from functools import wraps

    dataset, config = search_panel
    fitted = []

    def observe(fit):
        @wraps(fit)
        def record(self, *args, **kwargs):
            result = fit(self, *args, **kwargs)
            fitted.append((self, kwargs))
            return result
        return record

    for cls in (lgb.LGBMRanker, lgb.LGBMRegressor):
        monkeypatch.setattr(cls, "fit", observe(cls.fit))
    wrapper = QlibLGBWrapper(dict(config, objective=objective))
    info = wrapper.fit(dataset)
    assert [m.objective_ for m, _ in fitted] == [objective] * 3
    assert [m.min_child_samples for m, _ in fitted] == [100, 2, 2]
    for model, options in fitted:
        if objective == "lambdarank":
            assert isinstance(model, lgb.LGBMRanker)
            np.testing.assert_array_equal(options["group"], [9] + [10] * 6)
            np.testing.assert_array_equal(options["eval_group"], [[8, 10]])
        else:
            assert isinstance(model, lgb.LGBMRegressor)
            assert model.get_params()["metric"] == ("mae" if objective == "regression_l1" else "rmse")
        assert "callbacks" in options
    best = info["param_search_info"]["top3_results"][0]
    assert best["val_score"] == pytest.approx(0.02)
    assert best["params"]["min_child_samples"] == 2
    assert best["params"] == info["lgb_params"]
    assert best["params"].items() <= wrapper.model.get_params().items()
    winner = fitted[1][0]
    assert winner.best_iteration_ == info["best_iteration"]
    test = dataset.prepare("test", col_set="feature")
    predictions = wrapper.predict(dataset)
    np.testing.assert_allclose(predictions, winner.predict(test.values), rtol=0, atol=1e-12)


def test_native_search_custom_loss(search_panel, monkeypatch):
    dataset, config = search_panel
    config.update(lgb_custom_objective="sharpe_surrogate", lgb_min_child_samples_grid=[2],
                  periods_per_year=8760, target_period=6)
    train = lgb.train
    boosters = []

    def observe(params, train_set, **options):
        data = lgb.Dataset(np.ones((6, 1)), label=[.011, 0., 0., -.009, 0., 0.], group=[3, 3])
        actual = options["feval"](np.tile([2., 1., 0.], 2), data)[1]
        assert actual == pytest.approx(.001 / (.01 + 1e-8) * np.sqrt(1460))
        model = train(params, train_set, **options)
        boosters.append(model)
        return model

    monkeypatch.setattr(lgb, "train", observe)
    wrapper = QlibLGBWrapper(config)
    info = wrapper.fit(dataset)
    assert info["param_search_info"]["top3_results"][0]["params"]["objective"] == "sharpe_surrogate"
    assert len(boosters) == 2
    test = dataset.prepare("test", col_set="feature")
    np.testing.assert_allclose(wrapper.predict(dataset), boosters[0].predict(test.values), atol=1e-12)

    def broken_loss(preds, data):
        raise TypeError("objective failed inside candidate")

    with monkeypatch.context() as patch:
        patch.setattr(QlibCustomObjectives, "get_lgb_objective", staticmethod(lambda name: broken_loss))
        failed = QlibLGBWrapper(config)
        with pytest.raises(TypeError, match="objective failed inside candidate"):
            failed.fit(dataset)
        assert failed.model is None
    with pytest.raises(ValueError, match="IC training cannot start"):
        QlibLGBWrapper(dict(config, lgb_custom_objective="pearson_ic")).fit(dataset)
    with pytest.raises(ValueError, match="ranking"):
        QlibLGBWrapper(dict(config, objective="lambdarank")).fit(dataset)


@pytest.mark.parametrize("constraints", [{"alpha": 1, "noise": -1}, [-1, 1]])
def test_native_linear_tree_reload(search_panel, tmp_path, constraints):
    dataset, config = search_panel
    # The first tree has constant leaves. Exercise linear fits in subsequent trees.
    config.pop("lgb_early_stopping_rounds")
    wrapper = QlibLGBWrapper(dict(config, objective="lambdarank", linear_tree=True,
                                  monotone_constraints=constraints))
    with pytest.warns(UserWarning, match="linear_tree=True.*linear leaves"):
        info = wrapper.fit(dataset)
    assert info["feature_names"] == ["noise", "alpha"]
    assert info["lgb_params"]["monotone_constraints"] == [-1, 1]
    assert info["lgb_params"]["linear_tree"] is True
    for trial in info["param_search_info"]["top3_results"]:
        assert trial["params"]["monotone_constraints"] == [-1, 1]
        assert trial["params"]["linear_tree"] is True
    path = tmp_path / "ranker.txt"
    wrapper.save_model(str(path))
    restored = lgb.Booster(model_file=str(path))
    assert restored.params["linear_tree"] and restored.num_trees() > 1
    assert restored.dump_model()["monotone_constraints"] == [-1, 1]
    test = dataset.prepare("test", col_set="feature")
    dataset.feature_df = dataset.feature_df[["alpha", "noise"]]
    actual = wrapper.predict(dataset)
    assert actual.index.equals(test.index) and np.ptp(actual.to_numpy()) > 0
    np.testing.assert_allclose(actual, restored.predict(test.values), rtol=0, atol=1e-12)


@pytest.mark.parametrize("key,value", [
    ("monotone_constraints", {"absent": 1}), ("monotone_constraints", [1]),
    ("monotone_constraints", {"alpha": 2}), ("monotone_constraints", [0, True]),
    ("lgb_min_child_samples_grid", []), ("lgb_min_child_samples_grid", [1, -2]),
    ("lgb_min_child_samples_grid", [False]),
    ("linear_tree", "false"),
])
def test_native_search_invalid_options(search_panel, key, value):
    dataset, config = search_panel
    with pytest.raises(ValueError, match=key):
        QlibLGBWrapper(dict(config, **{key: value})).fit(dataset)


@pytest.mark.parametrize("options", [
    {"lgb_min_child_samples_grid": [0]},
    {"lgb_min_child_samples_grid": None, "lgb_min_child_samples": 0},
])
def test_native_search_preserves_zero_leaf_minimum(search_panel, options):
    dataset, config = search_panel
    wrapper = QlibLGBWrapper(dict(config, **options))
    info = wrapper.fit(dataset)
    assert info["param_search_info"]["top3_results"][0]["params"]["min_child_samples"] == 0
    assert wrapper.model.booster_.params["min_child_samples"] == 0


def test_linear_tree_false_preserves_qlib_defaults(search_panel, monkeypatch, tmp_path, request):
    pytest.importorskip("qlib.contrib.model.gbdt")
    from qlib.workflow import R

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "tracking"))
    request.addfinalizer(lambda: R.end_exp())
    dataset, config = search_panel
    config.update(lgb_enable_param_search=False, lgb_learning_rate=0.2, lgb_min_child_samples=2)
    config.pop("lgb_bagging_freq")
    config.pop("lgb_early_stopping_rounds")
    implicit = QlibLGBWrapper(config)
    explicit = QlibLGBWrapper(dict(config, linear_tree=False))
    implicit.fit(dataset)
    explicit.fit(dataset)
    assert implicit.qlib_model is not None and explicit.qlib_model is not None
    pd.testing.assert_series_equal(implicit.predict(dataset), explicit.predict(dataset))


@pytest.mark.parametrize("objective", ["lambdarank", "regression_l1"])
def test_native_search_refits_with_prefix_invariance(search_panel, objective):
    """I1: future features, labels and returns cannot affect selection or refitting."""
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    dataset, config = search_panel
    cutoff = dataset.segments["test"][0]
    keep = dataset.feature_df.index.get_level_values("datetime") <= cutoff
    segments = dict(dataset.segments, test=(cutoff, cutoff))
    prefix = FactorPilotDataset(dataset.feature_df.loc[keep], dataset.label_df.loc[keep], segments)
    prefix.scoring_returns = dataset.scoring_returns.loc[keep]
    features, labels = dataset.feature_df.copy(), dataset.label_df.copy()
    features.loc[~keep], labels.loc[~keep] = 1e6, -1e6
    changed = FactorPilotDataset(features, labels, dataset.segments)
    changed.scoring_returns = dataset.scoring_returns.mask(~keep, -1e6)
    first = QlibLGBWrapper(dict(config, objective=objective))
    second = QlibLGBWrapper(dict(config, objective=objective))
    a, b = first.fit(prefix), second.fit(changed)
    assert a["param_search_info"] == b["param_search_info"]
    assert a["lgb_params"] == b["lgb_params"]
    assert a["lgb_params"]["min_child_samples"] == 2
    expected = first.predict(prefix)
    pd.testing.assert_series_equal(expected, second.predict(changed).reindex(expected.index), check_exact=True)


@pytest.fixture
def expanding_panel():
    import logging
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from types import SimpleNamespace
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    # 32 outer dates, 25 before validation and 24 after purging. Skip a long weekend.
    dates = pd.bdate_range("2025-03-03", periods=39).delete([4, 5])
    keys = pd.MultiIndex.from_product([dates, list("ABCDEFGHIJ")], names=["date", "stock_code"])
    signal = np.tile(np.arange(10.), len(dates))
    features = pd.DataFrame({"alpha": signal, "late": signal % 2}, index=keys)
    features.loc[dates[:2], "late"] = np.nan
    returns = pd.Series(signal + np.repeat(np.arange(len(dates)), 10) / 10, index=keys)
    returns = returns.iloc[:-10]
    returns.attrs["label_exit_dates"] = dict(zip(dates, dates[1:]))
    synth = SimpleNamespace(
        config={"rolling_window": {"predict_window_days": 10, "min_train_samples": 10}},
        logger=logging.getLogger("expanding_panel"),
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )

    def run(**options):
        config = dict(
            target_winsorize=True, target_winsorize_lower=.15, target_winsorize_upper=.85,
            target_cs_demean=False, data_quality={"max_factor_missing_rate": .2},
            frequency="1d", sample_weight_half_life=7, lgb_enable_param_search=True,
            lgb_search_strategy="adaptive_grid", lgb_search_n_candidates=2,
            lgb_min_child_samples_grid=[500, 2], lgb_lr_grid=[.2, .3],
            lgb_max_depth_grid=[3], lgb_num_leaves_grid=[7], lgb_n_estimators=5,
            lgb_feature_fraction=1., lgb_bagging_freq=0, lgb_n_jobs=1,
        )
        return run_lightgbm_synthesis(
            synth, features, returns, str(dates[0].date()), str(dates[32].date()), config | options,
        )

    return dates, features, returns, run


@pytest.mark.parametrize("k", [2, 5])
def test_expanding_search_purges_and_refits(expanding_panel, monkeypatch, k):
    """I1/I2/I5: compare real fits to independently truncated panels and loss scores."""
    dates, features, returns, run = expanding_panel
    fits = []
    fit = QlibLGBWrapper._fit_with_native

    def record(self, x, y, xv, yv, w, **kwargs):
        result = fit(self, x, y, xv, yv, w, **kwargs)
        fits.append((x, y, xv, yv, w, self.model))
        return result

    monkeypatch.setattr(QlibLGBWrapper, "_fit_with_native", record)
    predictions, info = run(lgb_search_cv_folds=k)
    assert len(fits) == k * 2 + 1
    search = info["param_search_info"]
    assert search["n_candidates"] == search["n_evaluated"] == 2
    assert search["metric"] == "mse" and search["n_folds"] == k
    assert search["top3_results"][0]["params"] == info["lgb_params"]
    assert info["lgb_params"]["min_child_samples"] == 2
    losses = {500: [], 2: []}
    width = 24 // (k + 1)
    for x, y, xv, yv, weights, model in fits:
        start = dates.get_loc(xv.index[0][0])
        stop = 32 if start == 25 else start + width
        train = features.loc[dates[:start - 1]]
        train = train.loc[:, train.isna().mean() <= .2].dropna()
        valid = features.loc[dates[start:stop], train.columns]
        for actual, expected in ((x, train), (xv, valid)):
            assert list(actual.index) == [(date, "SH" + code) for date, code in expected.index]
        np.testing.assert_array_equal(x, train)
        np.testing.assert_array_equal(xv, valid)
        bounds = returns.loc[train.index].quantile([.15, .85])
        np.testing.assert_allclose(y, returns.loc[train.index].clip(*bounds))
        np.testing.assert_allclose(yv, returns.loc[valid.index].clip(*bounds))
        age = (dates[start - 2] - train.index.get_level_values(0)).days.to_numpy()
        oracle = 2. ** (-age / 7)
        np.testing.assert_allclose(weights, oracle / oracle.mean())
        if start != 25:
            loss = np.mean((model.predict(xv.values) - yv.values) ** 2)
            losses[model.min_child_samples].append((start, loss))
    for row in search["top3_results"]:
        scores = sorted(losses[row["params"]["min_child_samples"]])
        assert [start for start, _ in scores] == list(range(width, 24, width))
        np.testing.assert_allclose(row["fold_scores"], [-loss for _, loss in scores])
        assert row["val_score"] == pytest.approx(-np.mean([loss for _, loss in scores]))
        assert np.isfinite(row["final_score"])
    assert fits[-1][2].index[0][0] == dates[25]
    np.testing.assert_allclose(predictions, fits[-1][-1].predict(features.loc[predictions.index].values))

    # Perturb future labels and missingness without changing the first training prefix.
    first = fits[1]
    fits.clear()
    returns.loc[dates[width]:] *= -1000
    features.loc[dates[width]:, "late"] = np.nan
    run(lgb_search_cv_folds=k)
    pd.testing.assert_frame_equal(fits[1][0], first[0])
    pd.testing.assert_series_equal(fits[1][1], first[1])
    np.testing.assert_array_equal(fits[1][4], first[4])
    np.testing.assert_allclose(fits[1][-1].predict(first[0].values), first[-1].predict(first[0].values))


@pytest.mark.parametrize("key,value", [
    ("lgb_search_strategy", "random"), ("lgb_param_search_metric", "unknown"),
    ("lgb_param_search_metric", None), ("lgb_backend", "qlib"),
    ("lgb_search_n_candidates", 0), ("lgb_search_n_candidates", True),
    ("lgb_search_cv_folds", 1), ("lgb_search_cv_folds", 2.5),
    ("lgb_max_overfitting_gap", np.nan), ("lgb_lr_grid", [np.inf]),
])
def test_expanding_search_rejects_invalid_options(expanding_panel, key, value):
    with pytest.raises(ValueError, match=key):
        expanding_panel[-1](**{key: value})


def test_expanding_search_requires_all_folds(expanding_panel):
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    with pytest.raises(LabelIsolationError, match="fold=1"):
        expanding_panel[-1](lgb_search_cv_folds=12)


@pytest.mark.parametrize("metric", ["mse", "rmse"])
def test_expanding_search_standalone_loss(search_panel, metric):
    dataset, config = search_panel
    wrapper = QlibLGBWrapper(dict(config, lgb_param_search_metric=metric, lgb_search_cv_folds=2))
    info = wrapper.fit(dataset)
    best = info["param_search_info"]["top3_results"][0]
    assert best["params"] == info["lgb_params"]
    assert best["params"]["min_child_samples"] == 2
    assert -1 < best["val_score"] < 0


def test_expanding_search_rejects_nonfinite_fold(search_panel):
    dataset, config = search_panel
    # The second validation block still has finite returns.
    dates = dataset.scoring_returns.index.get_level_values(0)
    dataset.scoring_returns.loc[dates.isin(pd.bdate_range("2025-03-05", periods=2))] = np.nan
    with pytest.raises(ValueError, match="finite"):
        QlibLGBWrapper(dict(config, lgb_search_cv_folds=2)).fit(dataset)


def test_expanding_search_excludes_early_stopping_set(expanding_panel):
    dates, features, returns, run = expanding_panel
    options = dict(lgb_search_cv_folds=2, lgb_param_search_metric="topk_return",
                   lgb_param_search_top_k=10, objective="lambdarank", label_type="rank_pct",
                   lgb_early_stopping_rounds=2)
    _, baseline = run(**options)
    returns.loc[dates[25]:] *= -1e6
    features.loc[dates[25]:, "alpha"] *= -1
    _, changed = run(**options)
    assert baseline["param_search_info"] == changed["param_search_info"]
    winner = baseline["param_search_info"]["top3_results"][0]
    assert winner["val_score"] == pytest.approx(4.5 + np.arange(8, 24).mean() / 10)


def test_expanding_search_freezes_planned_dates(expanding_panel, monkeypatch):
    """A missing validation date must not shift boundaries or change earlier IC selection."""
    dates, features, returns, run = expanding_panel
    features["late"] = features.alpha
    features.loc[dates[:8], "late"] = features.loc[dates[:8], "alpha"] % 2
    features.loc[dates[8]:, "alpha"] %= 2
    returns.loc[dates[8]] = np.nan
    train_days = []
    fit = QlibLGBWrapper._fit_with_native

    def record(self, x, y, xv, yv, w, **kwargs):
        train_days.append((x.index[-1][0], xv.index[0][0], list(x), kwargs["params"]["monotone_constraints"]))
        return fit(self, x, y, xv, yv, w, **kwargs)

    monkeypatch.setattr(QlibLGBWrapper, "_fit_with_native", record)
    run(lgb_search_cv_folds=2, lgb_search_n_candidates=1, lgb_min_child_samples_grid=[2],
        pre_selection={"enabled": True, "metrics": {"min_abs_ic": .9}, "fallback_top_n": 1},
        _training_factor_names=["alpha", "late"], monotone_constraints={"alpha": 1, "late": 0})
    assert train_days == [
        (dates[6], dates[9], ["alpha"], [1]),
        (dates[14], dates[16], ["alpha"], [1]),
        (dates[23], dates[25], ["late"], [0]),
    ]


def test_expanding_search_propagates_native_failure(expanding_panel):
    with pytest.raises(ValueError, match="ranking"):
        expanding_panel[-1](objective="lambdarank", label_type="rank_pct",
                            lgb_custom_objective="sharpe_surrogate", lgb_search_cv_folds=2)
    with pytest.raises(ValueError, match="IC training cannot start"):
        expanding_panel[-1](lgb_custom_objective="pearson_ic", lgb_search_cv_folds=2)


@pytest.mark.parametrize("day", [2, 8], ids=["train", "valid"])
def test_cv_cross_section_ignores_missing_future_return(expanding_panel, monkeypatch, day):
    dates, _, returns, run = expanding_panel
    returns.loc[(dates[day], "J")] = np.nan
    folds = []
    fit = QlibLGBWrapper._fit_with_native

    def record(self, x, y, xv, yv, w, **kwargs):
        folds.append((x, xv))
        assert x.index.equals(y.index) and len(w) == len(x)
        assert xv.index.equals(yv.index)
        return fit(self, x, y, xv, yv, w, **kwargs)

    monkeypatch.setattr(QlibLGBWrapper, "_fit_with_native", record)
    run(lgb_search_cv_folds=2, preprocess={"ALL": "rank"})
    frame = folds[0][0 if day == 2 else 1]
    assert (dates[day], "SHJ") not in frame.index
    assert frame.loc[(dates[day], "SHA"), "alpha"] == pytest.approx(0.1)


@pytest.mark.parametrize("start,stop", [(0, 7), (8, 16), (16, 24)])
def test_cv_rank_binning_empty_fold_returns_empty(expanding_panel, start, stop):
    dates, _, returns, run = expanding_panel
    returns.loc[dates[start:stop]] = 1.0
    predictions, info = run(
        lgb_search_cv_folds=2, objective="lambdarank", label_type="binning",
        target_winsorize=False,
    )
    assert predictions.empty and info == {}


def test_cv_empty_features_still_reject_fold(expanding_panel):
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    dates, features, _, run = expanding_panel
    features.loc[dates[8:16], "alpha"] = np.nan
    with pytest.raises(LabelIsolationError, match="fold=1"):
        run(lgb_search_cv_folds=2, objective="lambdarank", label_type="binning",
            target_winsorize=False, data_quality={"max_factor_missing_rate": .9})


@pytest.mark.parametrize("k", [2, 5])
def test_cv_projects_constraints_for_fold_local_interactions(expanding_panel, monkeypatch, k):
    _, _, _, run = expanding_panel
    directions = []
    fit = QlibLGBWrapper._fit_with_native

    def record(self, x, *args, **kwargs):
        result = fit(self, x, *args, **kwargs)
        directions.append((list(x), self.model.booster_.params["monotone_constraints"]))
        return result

    monkeypatch.setattr(QlibLGBWrapper, "_fit_with_native", record)
    options = dict(lgb_search_cv_folds=k, feature_interaction=True, _training_factor_names=["alpha", "late"])
    _, info = run(**options, monotone_constraints={"alpha_x_late": 1})
    assert info["param_search_info"]["n_folds"] == k
    assert info["lgb_params"]["monotone_constraints"] == [0, 0, 1]
    early = (["alpha"], [0])
    full = (["alpha", "late", "alpha_x_late"], [0, 0, 1])
    assert directions == [early] * (2 if k == 2 else 4) + [full] * (3 if k == 2 else 7)
    with pytest.raises(ValueError, match="unknown features"):
        run(**options, monotone_constraints={"alpha_x_typo": 1})


@pytest.mark.parametrize("objective", ["topk_sharpe", "sharpe_surrogate"])
@pytest.mark.parametrize("n_stocks", [2, 4])
def test_nere3886_small_cross_section_sharpe_trains_and_eval_rejects_constants(
    objective: str, n_stocks: int, caplog, tmp_path
) -> None:
    """NERE-3886 #1/H1 (I4/I5, D1=B): g_size>=2 trains multi-tree Sharpe; constant preds eval 0.0; degenerate warns+tags."""
    import logging
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    rng = np.random.default_rng(3886)
    dates = pd.bdate_range("2025-01-02", periods=20)
    keys = pd.MultiIndex.from_product(
        [dates, [f"S{i:02d}" for i in range(n_stocks)]],
        names=["datetime", "instrument"],
    )
    signal = np.tile(np.linspace(-1.0, 1.0, n_stocks), len(dates))
    features = pd.DataFrame(
        {"alpha": signal + rng.normal(0.0, 0.05, len(keys)), "noise": rng.normal(size=len(keys))},
        index=keys,
    )
    returns = pd.DataFrame(
        {"y": 0.02 * signal + np.repeat(rng.normal(0.002, 0.005, len(dates)), n_stocks)},
        index=keys,
    )

    # Constant initial preds still produce non-zero gradients for g_size >= 2, and zero grad for g_size < 2.
    obj_fn = QlibCustomObjectives.get_lgb_objective(objective)
    ds_small = lgb.Dataset(
        features.iloc[: n_stocks * 2].values,
        label=returns["y"].iloc[: n_stocks * 2].values,
        group=[n_stocks, n_stocks],
        params={"verbose": -1, "min_data_in_bin": 1},
    ).construct()
    g0, h0 = obj_fn(np.zeros(n_stocks * 2), ds_small)
    assert np.max(np.abs(g0)) > 1e-4 and (h0 > 0).all()

    g_singleton, h_singleton = QlibCustomObjectives._cross_sectional_sharpe_loss(
        np.array([0.0]), np.array([0.05]), np.array([1]), np.array([3.5])
    )
    np.testing.assert_array_equal(g_singleton, [0.0])
    np.testing.assert_array_equal(h_singleton, [3.5])

    # sharpe_eval_metric returns 0.0 for constant or all-zero predictions in both grouped and global modes.
    eval_fn = QlibCustomObjectives.get_lgb_eval_metric("sharpe", frequency="1d")
    ds_pos_grouped = lgb.Dataset(
        np.ones((n_stocks * 3, 2)),
        label=np.tile(np.linspace(0.01, 0.05, n_stocks), 3) + np.repeat([0.0, 0.02, 0.04], n_stocks),
        group=[n_stocks] * 3,
    )
    assert eval_fn(np.zeros(n_stocks * 3), ds_pos_grouped) == ("sharpe", 0.0, True)
    assert eval_fn(np.full(n_stocks * 3, 0.7), ds_pos_grouped) == ("sharpe", 0.0, True)
    ds_pos_global = lgb.Dataset(
        np.ones((n_stocks, 2)),
        label=np.linspace(0.01, 0.05, n_stocks),
        params={"verbose": -1, "min_data_in_bin": 1},
    ).construct()
    assert eval_fn(np.zeros(n_stocks), ds_pos_global) == ("sharpe", 0.0, True)
    assert eval_fn(np.full(n_stocks, -1.2), ds_pos_global) == ("sharpe", 0.0, True)

    dataset = FactorPilotDataset(
        features, returns,
        {"train": (dates[0], dates[11]), "valid": (dates[13], dates[16]), "test": (dates[17], dates[19])},
    )
    dataset.raw_returns = returns["y"]
    cfg = {
        "frequency": "1d",
        "_label_exit_dates": dict(zip(dates[:-1], dates[1:])),
        "lgb_custom_objective": objective,
        "lgb_learning_rate": 0.1,
        "lgb_n_estimators": 6,
        "lgb_min_child_samples": 2,
        "lgb_n_jobs": 1,
        "lgb_bagging_freq": 0,
        "lgb_feature_fraction": 1.0,
        "lgb_random_state": 42,
    }
    wrapper = QlibLGBWrapper(cfg)
    info = wrapper.fit(dataset)
    assert wrapper.model.num_trees() > 1
    assert any(t["num_leaves"] > 1 for t in wrapper.model.dump_model()["tree_info"])
    assert sum(info["feature_importance"].values()) > 0
    assert info["degenerate_model"] is False
    preds = wrapper.predict(dataset)
    assert np.isfinite(preds).all() and np.ptp(preds.to_numpy()) > 0.0

    # D1=B: forced degenerate single-leaf model logs WARNING, marks degenerate_model=True, reports num_trees(), does not raise.
    if n_stocks == 4 and objective == "topk_sharpe":
        zero_returns = pd.DataFrame({"y": np.zeros(len(keys))}, index=keys)
        degen_dataset = FactorPilotDataset(
            features, zero_returns,
            {"train": (dates[0], dates[11]), "valid": (dates[13], dates[16]), "test": (dates[17], dates[19])},
        )
        degen_dataset.raw_returns = zero_returns["y"]
        degen_cfg = dict(cfg, lgb_n_estimators=50, lgb_early_stopping_rounds=2)
        degen_logger = logging.getLogger("test_nere3886_degenerate")
        with caplog.at_level(logging.WARNING, logger="test_nere3886_degenerate"):
            degen_wrapper = QlibLGBWrapper(degen_cfg, logger=degen_logger)
            degen_info = degen_wrapper.fit(degen_dataset)
        assert degen_info["degenerate_model"] is True
        assert degen_info["best_iteration"] == degen_wrapper.model.num_trees()
        assert degen_info["best_iteration"] < 50
        assert any("Degenerate LightGBM model" in rec.message for rec in caplog.records)
        out_path = tmp_path / "degen.txt"
        degen_wrapper.save_model(str(out_path))
        assert out_path.is_file()
        assert np.isfinite(degen_wrapper.predict(degen_dataset)).all()


@pytest.mark.parametrize("objective", ["topk_sharpe", "sharpe_surrogate"])
def test_sharpe_groups_after_universe_reentry(objective):
    dates = pd.bdate_range("2025-01-02", periods=3)
    members = ["A", "B", "C", "D"]
    keys = [(day, stock) for day, pool in zip(dates, [members, ["B"], members])
            for stock in pool]
    groups = pd.Series([day for day, _ in keys]).value_counts(sort=False).to_numpy()
    labels = [.04, .02, -.01, -.03, 10000., -.05, .05, .02, -.02]
    pred = np.zeros(len(keys))
    dataset = lgb.Dataset(np.arange(len(keys), dtype=float)[:, None], label=labels,
                          group=groups, params={"num_threads": 1, "min_data_in_bin": 1,
                                                "verbosity": -1}).construct()
    grad, hess = QlibCustomObjectives.get_lgb_objective(objective)(pred, dataset)
    assert grad[4] == 0.0
    for group in (slice(0, 4), slice(5, 9)):
        expected = QlibCustomObjectives._global_sharpe_loss(
            pred[group], dataset.get_label()[group], None)
        np.testing.assert_allclose(grad[group], expected[0])
        np.testing.assert_allclose(hess[group], expected[1])
        assert np.max(np.abs(grad[group])) > 0.0


@pytest.mark.parametrize("objective", ["topk_sharpe", "sharpe_surrogate"])
def test_nere3886_sharpe_early_stopping_uses_aligned_raw_returns_and_prefix_i1(
    monkeypatch, objective: str
) -> None:
    """NERE-3886 #4 (I1/I5): Sharpe early stopping evaluates dvalid against raw_returns, not demeaned/ranked targets."""
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset
    from factor_synthesis.qlib_adapter.processors import TargetCSProcessor

    dates = pd.bdate_range("2025-02-03", periods=25)
    keys = pd.MultiIndex.from_product(
        [dates, [f"S{i:02d}" for i in range(6)]], names=["datetime", "instrument"])
    rng = np.random.default_rng(13)
    x = pd.DataFrame(rng.normal(size=(len(keys), 6)), index=keys)
    market = np.repeat(rng.normal(.005, .03, len(dates)), 6)
    raw = .02 * x[0] - .01 * x[1] + market + rng.normal(0., .02, len(keys))
    target = TargetCSProcessor(cs_demean=True, cs_rank=True)(raw.to_frame("label"))
    segments = {"train": (dates[0], dates[14]), "valid": (dates[16], dates[21]),
                "test": (dates[22], dates[24])}
    cfg = dict(frequency="1d", _label_exit_dates=dict(zip(dates[:-1], dates[1:])),
               lgb_custom_objective=objective, lgb_learning_rate=.15,
               lgb_n_estimators=12, lgb_early_stopping_rounds=3,
               lgb_min_child_samples=2, lgb_n_jobs=1, lgb_bagging_freq=2,
               lgb_feature_fraction=.7, lgb_bagging_fraction=.8, random_state=7)
    real_train = lgb.train

    def fit(features, labels, returns):
        dataset = FactorPilotDataset(features, labels, segments)
        dataset.raw_returns = returns
        expected = returns if returns is not None else labels.iloc[:, 0]
        valid_idx = dataset.prepare("valid", col_set="feature").index
        history = {}

        def observe_train(params, train_set, valid_sets, callbacks, **kwargs):
            np.testing.assert_allclose(
                valid_sets[0].get_label(), expected.reindex(valid_idx).to_numpy(), rtol=1e-6, atol=1e-6
            )
            # Record before early stopping discards the rounds after the best tree.
            return real_train(
                params, train_set, valid_sets=valid_sets,
                callbacks=[*callbacks, lgb.record_evaluation(history)], **kwargs
            )

        monkeypatch.setattr(lgb, "train", observe_train)
        wrapper = QlibLGBWrapper(cfg)
        best = wrapper.fit(dataset)["best_iteration"]
        scores = history["valid"]["sharpe"]
        assert len(scores) == best + cfg["lgb_early_stopping_rounds"]
        assert best == int(np.argmax(scores)) + 1
        return best, scores, wrapper.predict(dataset, segment="valid")

    future = keys.get_level_values("datetime") > dates[21]
    best, scores, predictions = fit(x[~future], target[~future], raw[~future])
    x.loc[future], target.loc[future], raw.loc[future] = 1e4, -1e5, 1e6
    perturbed_best, perturbed_scores, perturbed_predictions = fit(x, target, raw)
    assert (perturbed_best, perturbed_scores) == (best, scores)
    pd.testing.assert_series_equal(predictions, perturbed_predictions, check_exact=True)

    transformed_best, _, _ = fit(x, target, None)
    assert [best, transformed_best] == [3, 4]


@pytest.mark.parametrize("metric", ["mse", "rmse"])
def test_nere3886_lgb_mse_rmse_search_honors_bottom_truncation(metric: str) -> None:
    """NERE-3886 #5 (I1/I5): LightGBM mse/rmse param search delegates to CVMetricEvaluator and honors truncation."""
    from factor_synthesis.qlib_adapter.cv_metrics import CVMetricEvaluator
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    dates = pd.bdate_range("2025-03-03", periods=14)
    stocks = [f"S{i:02d}" for i in range(10)]
    keys = pd.MultiIndex.from_product([dates, stocks], names=["datetime", "instrument"])
    signal = np.tile(np.arange(10, dtype=float), len(dates))
    features = pd.DataFrame({"alpha": signal, "aux": (signal % 3).astype(float)}, index=keys)
    # Inject massive noise strictly into the bottom half of signals (0..4) while top half (5..9) is clean.
    y_vals = signal * 0.1
    y_vals = np.where(signal < 5.0, y_vals + np.where((np.arange(len(keys)) % 2) == 0, 50.0, -50.0), y_vals)
    labels = pd.DataFrame({"y": y_vals}, index=keys)
    dataset = FactorPilotDataset(
        features, labels,
        {"train": (dates[0], dates[7]), "valid": (dates[9], dates[11]), "test": (dates[12], dates[13])},
    )
    base_cfg = {
        "_label_exit_dates": dict(zip(dates[:-1], dates[1:])),
        "lgb_enable_param_search": True,
        "lgb_param_search_metric": metric,
        "lgb_lr_grid": [0.2],
        "lgb_max_depth_grid": [3],
        "lgb_num_leaves_grid": [7],
        "lgb_min_child_samples_grid": [2],
        "lgb_search_n_candidates": 1,
        "lgb_n_estimators": 8,
        "lgb_early_stopping_rounds": 3,
        "lgb_n_jobs": 1,
        "lgb_feature_fraction": 1.0,
        "lgb_bagging_freq": 0,
        "lgb_random_state": 42,
    }
    w0 = QlibLGBWrapper(dict(base_cfg, eval_truncate_bottom_pct=0.0))
    info0 = w0.fit(dataset)
    w5 = QlibLGBWrapper(dict(base_cfg, eval_truncate_bottom_pct=0.5))
    info5 = w5.fit(dataset)

    s0 = info0["param_search_info"]["best_val_score"]
    s5 = info5["param_search_info"]["best_val_score"]
    assert s5 > s0  # Removing noisy bottom half substantially improves (less negative) mse/rmse.

    X_val = dataset.prepare("valid", col_set="feature")
    y_val = dataset.prepare("valid", col_set="label").iloc[:, 0].to_numpy(dtype=float)
    eval5 = CVMetricEvaluator(metric, dict(base_cfg, eval_truncate_bottom_pct=0.5))
    expected_s5 = eval5.evaluate(
        w5.model.predict(X_val.values),
        y_val,
        X_val.index.get_level_values("datetime"),
        X_val.index.get_level_values("instrument"),
    )
    assert s5 == pytest.approx(expected_s5, abs=1e-12)


@pytest.mark.parametrize("metric", ["mse", "rmse", "ic", "top_k", "topk_return", "deflated_sharpe", "net_topk_dsr"])
@pytest.mark.parametrize(
    "freq_cfg",
    [
        {"frequency": "5m"},
        {"frequency": "1w"},
        {"frequency": "1d", "label_definition": {"mode": "next_rebalance_close"}},
    ],
)
def test_nere3886_non_annualized_metrics_accept_multifreq_and_scheduled_labels(
    search_panel, metric: str, freq_cfg: dict
) -> None:
    """NERE-3886 #6/H2 (I2): non-annualized metrics never trigger label_annualization; annualized metrics still enforce it."""
    dataset, config = search_panel
    cfg = dict(config)
    cfg.pop("frequency", None)
    cfg.update(
        lgb_param_search_metric=metric,
        lgb_min_child_samples_grid=[2],
        lgb_search_n_candidates=1,
        **freq_cfg,
    )
    info = QlibLGBWrapper(cfg).fit(dataset)
    search = info["param_search_info"]
    assert search["metric"] == metric and np.isfinite(search["best_final_score"])
    assert "effective_periods_per_year" not in search

    if metric == "mse":
        for ann_metric in ("sharpe", "topk_sharpe", "gt_score"):
            with pytest.raises(ValueError):
                QlibLGBWrapper(dict(cfg, lgb_param_search_metric=ann_metric)).fit(dataset)


def test_nere3886_random_state_propagation_bagging_freq_and_bundle_emitter(
    search_panel, monkeypatch, tmp_path, request
) -> None:
    """NERE-3886 #27/H6 (I5): random_state works on Qlib/Native/Sharpe, bagging_freq unified, conflicts fail, bundle records seed."""
    from types import SimpleNamespace
    from factor_synthesis.orchestration.bundle_emitter import record_bundle_synthesis
    from factor_synthesis.qlib_adapter.qlib_lgb_model import _resolve_lgb_random_state

    dataset, base_config = search_panel
    # Unit-check seed resolution and conflict detection.
    assert _resolve_lgb_random_state({}) == 42
    assert _resolve_lgb_random_state({"random_state": 999}) == 999
    assert _resolve_lgb_random_state({"lgb_random_state": 7}) == 7
    assert _resolve_lgb_random_state({"lgb_random_state": 7, "random_state": 7}) == 7
    assert _resolve_lgb_random_state({"lgb_random_state": None, "random_state": 13}) == 13
    with pytest.raises(ValueError, match="Conflicting"):
        _resolve_lgb_random_state({"lgb_random_state": 1, "random_state": 999})
    with pytest.raises(ValueError, match="Conflicting"):
        QlibLGBWrapper({"lgb_random_state": 1, "random_state": 999})

    # Verify Qlib and Native map bagging_freq identically (default 5, explicit 0 preserved).
    w_default = QlibLGBWrapper({"random_state": 123})
    assert w_default._map_config_to_qlib_params()["bagging_freq"] == 5
    assert w_default._map_config_to_native_params()["bagging_freq"] == 5
    assert w_default._map_config_to_qlib_params()["random_state"] == 123
    assert w_default._map_config_to_native_params()["random_state"] == 123
    w_zero = QlibLGBWrapper({"lgb_bagging_freq": 0, "random_state": 123})
    assert w_zero._map_config_to_qlib_params()["bagging_freq"] == 0
    assert w_zero._map_config_to_native_params()["bagging_freq"] == 0

    # End-to-end seed differentiation & determinism across Native, Sharpe, and Qlib paths.
    rng = np.random.default_rng(2727)
    dates = pd.bdate_range("2025-04-01", periods=25)
    stocks = [f"S{i:02d}" for i in range(12)]
    keys = pd.MultiIndex.from_product([dates, stocks], names=["datetime", "instrument"])
    X = pd.DataFrame(rng.normal(size=(len(keys), 6)), index=keys, columns=[f"f{i}" for i in range(6)])
    y = pd.DataFrame({"y": 0.03 * X["f0"] - 0.02 * X["f1"] + 0.05 * rng.normal(size=len(keys))}, index=keys)
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    seed_ds = FactorPilotDataset(
        X, y, {"train": (dates[0], dates[14]), "valid": (dates[16], dates[19]), "test": (dates[20], dates[24])}
    )
    seed_ds.raw_returns = y["y"]
    common = {
        "frequency": "1d",
        "_label_exit_dates": dict(zip(dates[:-1], dates[1:])),
        "lgb_enable_param_search": False,
        "lgb_learning_rate": 0.1,
        "lgb_n_estimators": 20,
        "lgb_min_child_samples": 3,
        "lgb_feature_fraction": 0.6,
        "lgb_bagging_fraction": 0.7,
        "lgb_n_jobs": 1,
    }
    paths = [
        ("native", {"objective": "regression_l1"}),
        ("sharpe", {"lgb_custom_objective": "sharpe_surrogate"}),
    ]
    try:
        from qlib.workflow import R
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "tracking"))
        request.addfinalizer(lambda: R.end_exp())
        paths.append(("qlib", {"objective": "regression"}))
    except ImportError:
        pass

    for path_name, extra in paths:
        w_a1 = QlibLGBWrapper({**common, **extra, "random_state": 1})
        w_a2 = QlibLGBWrapper({**common, **extra, "random_state": 1})
        w_b = QlibLGBWrapper({**common, **extra, "random_state": 999})
        w_a1.fit(seed_ds)
        w_a2.fit(seed_ds)
        w_b.fit(seed_ds)
        if path_name == "qlib":
            assert w_a1.qlib_model is not None and w_b.qlib_model is not None
        files = [tmp_path / f"{path_name}_{i}.txt" for i in range(3)]
        for wrapper, model_file in zip((w_a1, w_a2, w_b), files):
            wrapper.save_model(str(model_file))
        first, repeat, other = [model_file.read_bytes() for model_file in files]
        assert first == repeat
        assert first != other
        p_a1 = w_a1.predict(seed_ds)
        p_a2 = w_a2.predict(seed_ds)
        p_b = w_b.predict(seed_ds)
        pd.testing.assert_series_equal(p_a1, p_a2, check_exact=True)
        assert not np.allclose(p_a1.to_numpy(), p_b.to_numpy()), f"{path_name} ignored random_state"

    # bundle_emitter records resolved seed from random_state and rejects conflicts.
    synth = SimpleNamespace(config={})
    record_bundle_synthesis(
        synth,
        synthesis_name="lgb_seed_test",
        method="lightgbm",
        synthesis_config={"random_state": 999},
        training_factor_names=["f0"],
        factor_df=pd.DataFrame(),
        model_artifact_files=[],
    )
    assert synth._last_bundle_synthesis["random_seed"] == 999
    with pytest.raises(ValueError, match="Conflicting"):
        record_bundle_synthesis(
            synth,
            synthesis_name="lgb_seed_conflict",
            method="lightgbm",
            synthesis_config={"random_state": 999, "lgb_random_state": 1},
            training_factor_names=["f0"],
            factor_df=pd.DataFrame(),
            model_artifact_files=[],
        )
