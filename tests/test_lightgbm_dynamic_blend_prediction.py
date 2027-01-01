from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.core.factor_ops import apply_feature_preprocessing
from factor_synthesis.orchestration.bundle_emitter import build_lightgbm_bundle_payload
from factor_synthesis.pipeline import lightgbm_method
from factor_synthesis.pipeline.lasso_method import _blend_with_original
from factor_synthesis.pipeline.lightgbm_method import (
    _predict_lightgbm_in_sample,
    run_lightgbm_synthesis,
)
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from utils.strategy_kernel import standardize_composite_scores


class _RawModel:
    def __init__(self) -> None:
        self.seen_values = None

    def predict(self, values):
        self.seen_values = values.copy()
        return values[:, 0] * 2.0 + values[:, 1]


class _WrapperWithDatasetPredict:
    feature_names = ["b", "a"]

    def __init__(self) -> None:
        self.model = _RawModel()
        self.qlib_model = None

    def predict(self, dataset, segment="test"):
        raise AssertionError("Dataset-only wrapper predict should not be used here")


def test_predict_lightgbm_in_sample_uses_raw_model_with_feature_order() -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=2), ["000001", "000002"]],
        names=["date", "stock_code"],
    )
    X = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [10.0, 20.0, 30.0, 40.0],
        },
        index=index,
    )
    wrapper = _WrapperWithDatasetPredict()

    predictions = _predict_lightgbm_in_sample(wrapper, X)

    np.testing.assert_allclose(wrapper.model.seen_values, X[["b", "a"]].values)
    np.testing.assert_allclose(predictions.values, np.array([21.0, 42.0, 63.0, 84.0]))
    assert predictions.index.equals(index)


def _make_lgb_panel_and_labels(
    *,
    n_dates: int = 32,
    n_stocks: int = 12,
    seed: int = 17,
):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-06", periods=n_dates)
    stocks = [f"S{i:02d}" for i in range(n_stocks)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])

    f_alpha = rng.normal(0.0, 1.0, size=len(idx))
    f_beta = rng.normal(0.0, 1.0, size=len(idx))
    # Exponentially skewed prior factor to distinguish rank_zscore from raw zscore.
    f_prior = np.exp(rng.normal(0.0, 1.5, size=len(idx)))
    # Unstandardized O(100) factor positively tied to returns to expose double z-score bugs.
    f_raw_none = 100.0 + 300.0 * rng.uniform(0.0, 1.0, size=len(idx))

    panel = pd.DataFrame(
        {
            "f_alpha": f_alpha,
            "f_beta": f_beta,
            "f_prior": f_prior,
            "f_raw_none": f_raw_none,
        },
        index=idx,
    )
    # Continuous O(0.01) returns correlated with f_alpha and f_raw_none, anti-correlated with f_prior.
    raw_returns = (
        0.008 * np.tanh(f_alpha)
        + 0.006 * ((f_raw_none - 250.0) / 150.0)
        - 0.006 * np.tanh(np.log(f_prior))
        + rng.normal(0.0, 0.002, size=len(idx))
    )
    labels = pd.Series(raw_returns, index=idx, name="fwd_ret")
    # Drop final date from labels and attach causal exit map (T+1).
    labels = labels.loc[labels.index.get_level_values("date") < dates[-1]].copy()
    labels.attrs["label_exit_dates"] = {
        dates[i]: dates[i + 1] for i in range(len(dates) - 1)
    }

    train_start = dates[0].strftime("%Y-%m-%d")
    train_end = dates[-4].strftime("%Y-%m-%d")
    synth = SimpleNamespace(
        frequency="1d",
        logger=logging.getLogger("test_lightgbm_dynamic_blend"),
        config={
            "rolling_window": {"predict_window_days": 10, "min_train_samples": 20},
            "factor_groups": {
                "all": {"factors": ["f_alpha", "f_beta", "f_prior", "f_raw_none"]}
            },
        },
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )
    return synth, panel, labels, dates, stocks, train_start, train_end


def _replay_lgb_from_panel(
    panel: pd.DataFrame,
    model_info: dict,
    bundle_path: Path,
    predict_dates: pd.DatetimeIndex,
    stocks: list[str],
    daily_pools: dict[str, list[str]] | None = None,
) -> pd.Series:
    _, _, bundle = build_lightgbm_bundle_payload([model_info], "lgb", "all", "replay")
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    class _PanelLoader:
        def load_factors(self, date_str: str, req_stocks: list[str], factors: list[str]) -> pd.DataFrame:
            return panel.loc[pd.Timestamp(date_str)].reindex(index=req_stocks, columns=factors)

    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {}, "calendar_filters": {}}, bundle_path=str(bundle_path)
    )
    runner._factor_loader = _PanelLoader()
    saved = runner._load_bundle()["index"]["models"][0]
    assert saved["blend_with_original_ratio"] == model_info["blend_info"]["blend_ratio_used"]

    daily_scores = {}
    for day in predict_dates:
        day_str = day.strftime("%Y-%m-%d")
        day_stocks = daily_pools[day_str] if daily_pools is not None else stocks
        s, _, _ = runner._compute_lgb_prediction(day_str, day_stocks)
        daily_scores[day] = s
    return pd.concat(daily_scores, names=["date", "stock_code"])


@pytest.fixture
def _isolated_qlib_tracking(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "model-tracking"))
    yield
    from factor_synthesis.qlib_adapter.qlib_lgb_model import QLIB_LGB_AVAILABLE, _QLIB_INITIALIZED

    if QLIB_LGB_AVAILABLE and _QLIB_INITIALIZED:
        from qlib.workflow import R

        R.end_exp()


@pytest.mark.parametrize("preprocess_key", ["preprocessing", "preprocess", None, "skipped_prior", "all_skipped"])
def test_lightgbm_blend_and_replay_preserve_rank_zscore_and_prevent_scale_swamping(
    tmp_path, _isolated_qlib_tracking, preprocess_key: str | None
) -> None:
    """[I4/I5 C1+C2] Synthesis and VectorBT replay agree point-for-point on rank_zscore + pre-blend standardization."""
    synth, panel, labels, dates, stocks, train_start, train_end = _make_lgb_panel_and_labels()
    cfg = {
        "objective": "regression",
        "target_period": 1,
        "target_cs_demean": True,
        "_training_factor_names": ["f_alpha", "f_beta"],
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f_prior": 1.0},
        "lgb_n_estimators": 10,
        "lgb_min_child_samples": 4,
        "lgb_n_jobs": 1,
        "lgb_random_state": 42,
    }
    if preprocess_key is None:
        panel.attrs["winsorized_before_neutralization"] = True
        panel.attrs["neutralization_winsorize_percentile"] = 0.10
        cfg["_training_factor_names"].append("f_prior")
        expected_modes = {"ALL": "none", "f_prior": "residual_zscore", "_winsorize_percentile": 0.10}
        prior_mode = "residual_zscore"
    elif preprocess_key in ("skipped_prior", "all_skipped"):
        panel.attrs["winsorized_before_neutralization"] = ["f_alpha", "f_beta"] if preprocess_key == "skipped_prior" else []
        panel.attrs["neutralization_winsorize_percentile"] = 0.10
        expected_modes = {"ALL": "none", "f_prior": "zscore"}
        prior_mode = "zscore"
    else:
        cfg[preprocess_key] = {"ALL": "rank_zscore"}
        expected_modes = {"ALL": "rank_zscore"}
        prior_mode = "rank_zscore"
    scores, model_info = run_lightgbm_synthesis(
        synth, panel, labels, train_start, train_end, cfg, output_dir=str(tmp_path)
    )

    assert not scores.empty
    assert model_info["postprocess_cs_standardize"] is True
    assert model_info["preprocess_config"] == expected_modes
    assert model_info["standardization_method"] == expected_modes

    # Verify synthesis matches exact replay via VectorBTBacktestRunner (I5).
    predict_dates = scores.index.get_level_values("date").unique().sort_values()
    replayed = _replay_lgb_from_panel(
        panel, model_info, tmp_path / "bundle.json", predict_dates, stocks
    ).reindex(scores.index)
    np.testing.assert_allclose(scores.values, replayed.values, rtol=0, atol=1e-12)

    # Compare the blend with an explicitly configured model and prior.
    cfg_no_blend = {**cfg, "blend_with_original_ratio": 0.0, "postprocess_cs_standardize": False}
    if preprocess_key is None:
        cfg_no_blend["preprocess"] = {"ALL": "none", "f_prior": "residual_zscore"}
    raw_ml_scores, _ = run_lightgbm_synthesis(
        synth, panel, labels, train_start, train_end, cfg_no_blend, output_dir=str(tmp_path)
    )
    assert float(raw_ml_scores.std()) < 0.05  # O(0.01) return-scale predictions
    std_ml = raw_ml_scores.groupby(level="date").transform(standardize_composite_scores)
    if prior_mode == "zscore":
        # Blend z-score uses the kernel even on this six-stock cross-section.
        raw_prior = panel.loc[scores.index, "f_prior"]
        daily_prior = raw_prior.groupby(level="date")
        clipped = raw_prior.clip(daily_prior.transform("quantile", 0.025), daily_prior.transform("quantile", 0.975))
        grouped = clipped.groupby(level="date")
        prior = (clipped - grouped.transform("mean")) / grouped.transform("std")
    else:
        prior = apply_feature_preprocessing(
            panel.loc[scores.index, ["f_prior"]], {"ALL": prior_mode}
        )["f_prior"]
    expected = std_ml * 0.5 + prior * 0.5
    np.testing.assert_allclose(scores.values, expected.values, rtol=0, atol=1e-12)
    # Ensure blend is not swamped by f_prior (corr < 0.99).
    corr_with_prior = float(scores.corr(prior))
    assert corr_with_prior < 0.99


@pytest.mark.parametrize("n", [12, 6])
def test_skipped_blend_overlap(n, monkeypatch):
    from factor_synthesis.vectorbt_adapter.equity_runner import target_weights

    s, p, y, dates, stocks, a, b = _make_lgb_panel_and_labels(n_stocks=n)
    names = ["f_prior", "f_alpha"]
    p = p[names].copy()
    p["f_prior"] = np.tile([5000., *range(1, n)], len(dates))
    p.attrs.update(winsorized_before_neutralization=["f_alpha"], neutralization_winsorize_percentile=.1)
    cfg = dict(target_period=1, _training_factor_names=names, blend_weights={"f_prior": 1.},
               blend_with_original_ratio=.5, postprocess_cs_standardize=False,
               preprocess={"_winsorize_percentile": .1})
    def echo(**kw):
        train, pred = kw["X_final"].f_prior, kw["predict_factors"].f_prior
        np.testing.assert_allclose(train.iloc[:n], pred.iloc[:n], rtol=0, atol=1e-12)
        return pred, {"feature_names": names}, None
    monkeypatch.setattr(lightgbm_method, "_run_lightgbm_with_qlib_adapter", echo)
    out, info = run_lightgbm_synthesis(s, p, y, a, b, cfg)
    r = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
    r._factor_loader = SimpleNamespace(load_factors=lambda d, u, f: p.loc[pd.Timestamp(d)].reindex(index=u, columns=f))
    r._get_model_for_date = lambda d: info
    r._load_lgb_booster_for_date = lambda d: SimpleNamespace(predict=lambda X: X[:, 0])
    day = out.index[0][0]
    date_key = str(day.date())
    replay = r._compute_lgb_prediction(date_key, stocks)[0]
    np.testing.assert_allclose(out.loc[day], replay.reindex(stocks), rtol=0, atol=1e-12)
    raw = p.loc[day, "f_prior"]
    clipped = raw.clip(raw.quantile(.1), raw.quantile(.9))
    expected = (clipped - clipped.mean()) / clipped.std()
    np.testing.assert_allclose(out.loc[day], expected, rtol=0, atol=1e-12)

    matrix_inputs = []
    preprocess_matrix = target_weights.preprocess_cs_matrix

    def record_matrix(raw_mat, *args, **kwargs):
        matrix_inputs.append(raw_mat.shape)
        return preprocess_matrix(raw_mat, *args, **kwargs)

    monkeypatch.setattr(target_weights, "preprocess_cs_matrix", record_matrix)
    r._factor_loader._preloaded_factor_cache = object()
    vectorized = r._compute_lgb_prediction(date_key, stocks)[0]
    assert matrix_inputs == [(n, len(names))]
    np.testing.assert_allclose(out.loc[day], vectorized.reindex(stocks), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("objective", "label_type", "standardize"),
    [
        ("lambdarank", "rank_pct", True),
        ("lambdarank", "binning", True),
        ("lambdarank", "topk_vs_rest", True),
        ("lambdarank", "rank_pct", False),
        ("rank_xendcg", "rank_pct", True),
    ],
)
def test_lightgbm_dynamic_blend_uses_continuous_returns_and_preprocessed_prior(
    tmp_path, _isolated_qlib_tracking, monkeypatch, objective: str, label_type: str, standardize: bool
) -> None:
    """[I4/I5 B1+C1+C3] Ranking dynamic_blend uses continuous returns and exact blend-contract prior."""
    synth, panel, labels, dates, stocks, train_start, train_end = _make_lgb_panel_and_labels(
        n_dates=36, n_stocks=14, seed=23
    )

    captured: dict[str, pd.Series] = {}
    orig_compute_ratio = lightgbm_method.compute_dynamic_blend_ratio

    def _spy_compute_dynamic_blend_ratio(
        *, ml_predictions, prior_composite, forward_returns, config, logger=None
    ):
        captured["ml_predictions"] = ml_predictions.copy()
        captured["prior_composite"] = prior_composite.copy()
        captured["forward_returns"] = forward_returns.copy()
        return orig_compute_ratio(
            ml_predictions=ml_predictions,
            prior_composite=prior_composite,
            forward_returns=forward_returns,
            config=config,
            logger=logger,
        )

    monkeypatch.setattr(
        lightgbm_method, "compute_dynamic_blend_ratio", _spy_compute_dynamic_blend_ratio
    )

    preprocess_cfg = {"ALL": "rank_zscore", "f_raw_none": "none"}
    blend_weights = {"f_raw_none": 0.1, "f_prior": 0.9}
    cfg = {
        "objective": objective,
        "label_type": label_type,
        "label_top_k": 3,
        "target_period": 1,
        "standardize": standardize,
        "preprocess": preprocess_cfg,
        "_training_factor_names": ["f_alpha", "f_beta"],
        "blend_with_original_ratio": 0.4,
        "blend_weights": blend_weights,
        "dynamic_blend": {
            "enabled": True,
            "base_ratio": 0.5,
            "max_delta": 0.3,
            "lookback_window": 30,
            "min_samples": 10,
        },
        "lgb_n_estimators": 10,
        "lgb_min_child_samples": 4,
        "lgb_n_jobs": 1,
        "lgb_random_state": 42,
    }

    scores, model_info = run_lightgbm_synthesis(
        synth, panel, labels, train_start, train_end, cfg, output_dir=str(tmp_path)
    )

    assert not scores.empty
    assert model_info["blend_info"]["dynamic_blend_enabled"] is True
    assert model_info["postprocess_cs_standardize"] is True
    assert model_info["standardize"] is standardize

    # C3: forward_returns passed to compute_dynamic_blend_ratio must be raw continuous
    # returns aligned to y_final.index, never discretized integer {0..4} or {0, 1} labels.
    fwd = captured["forward_returns"]
    assert pd.api.types.is_float_dtype(fwd.dtype)
    expected_raw = labels.reindex(fwd.index)
    pd.testing.assert_series_equal(fwd, expected_raw, check_names=False, atol=1e-12)

    # B1+C1: prior_composite_train must match actual _blend_with_original semantics
    # (preserving f_raw_none="none" and standardize=False without re-zscoring).
    prior_seen = captured["prior_composite"]
    train_panel = panel.loc[panel.index.get_level_values("date") <= pd.Timestamp(train_end)]
    expected_prior_train = _blend_with_original(
        pd.Series(0.0, index=fwd.index, dtype=float),
        train_panel,
        blend_weights,
        1.0,
        logging.getLogger("expected_prior"),
        preprocess_config=preprocess_cfg,
        standardize=standardize,
        history=panel,
    )
    pd.testing.assert_series_equal(prior_seen, expected_prior_train, check_names=False, atol=1e-12)

    # Verify reported prior_ic matches daily Spearman RankIC of actual blend prior vs continuous fwd
    # over the configured lookback_window (30 days).
    expected_daily_ics = [
        expected_prior_train.xs(d, level="date").corr(fwd.xs(d, level="date"), method="spearman")
        for d in fwd.index.get_level_values("date").unique().sort_values()[-30:]
    ]
    assert model_info["blend_info"]["prior_ic"] == pytest.approx(float(np.mean(expected_daily_ics)), abs=1e-12)

    # I5: synthesis matches VectorBTBacktestRunner replay point-for-point.
    predict_dates = scores.index.get_level_values("date").unique().sort_values()
    replayed = _replay_lgb_from_panel(
        panel, model_info, tmp_path / "bundle.json", predict_dates, stocks
    ).reindex(scores.index)
    np.testing.assert_allclose(scores.values, replayed.values, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dynamic", [False, True])
def test_lightgbm_dynamic_pool_reentry_missing_and_prefix_causality(
    tmp_path, _isolated_qlib_tracking, dynamic
) -> None:
    """[I1/I4/I5 B2] Pool exit/re-entry, partial NaNs, and future mutation/truncation invariance."""
    synth, panel, labels, dates, stocks, train_start, _ = _make_lgb_panel_and_labels(
        n_dates=36, n_stocks=12, seed=41
    )
    train_end = dates[-6].strftime("%Y-%m-%d")
    pred_dates = dates[-5:]

    # S00 enters day 0, exits days 1..2, re-enters days 3..4; other stocks vary daily.
    daily_pools: dict[str, list[str]] = {}
    for i, day in enumerate(pred_dates):
        day_stocks = list(stocks)
        if i in (1, 2):
            day_stocks.remove("S00")
        if i == 0:
            day_stocks.remove("S02")
        if i == 4:
            day_stocks.remove("S03")
        daily_pools[day.strftime("%Y-%m-%d")] = day_stocks

    # Inject partial missingness on prior and feature columns during prediction.
    panel.loc[(pred_dates[2], "S01"), "f_prior"] = np.nan
    panel.loc[(pred_dates[1], "S04"), "f_alpha"] = np.nan

    cfg = {
        "objective": "regression",
        "target_period": 1,
        "target_cs_demean": True,
        "preprocess": {"ALL": "rank_zscore"},
        "_training_factor_names": ["f_alpha", "f_beta"],
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f_prior": 1.0},
        "lgb_n_estimators": 10,
        "lgb_min_child_samples": 4,
        "lgb_n_jobs": 1,
        "lgb_random_state": 42,
    }

    if dynamic:
        cfg["dynamic_blend"] = {"enabled": True, "correlation_aware": True}

    scores, model_info = run_lightgbm_synthesis(
        synth,
        panel,
        labels,
        train_start,
        train_end,
        cfg,
        output_dir=str(tmp_path / "base"),
        daily_pools=daily_pools,
    )
    assert [(d, "S00") in scores.index for d in pred_dates] == [True, False, False, True, True]
    assert (pred_dates[0], "S02") not in scores.index
    assert (pred_dates[4], "S03") not in scores.index

    blend = model_info["blend_info"]
    if dynamic:
        assert blend["dynamic_blend_enabled"] and blend["ml_ic"] > 0 > blend["prior_ic"]
        assert blend["raw_optimal_ratio"] == 0.0
        assert blend["blend_ratio_used"] == 0.25
    replayed = _replay_lgb_from_panel(
        panel,
        model_info,
        tmp_path / "bundle.json",
        pred_dates,
        stocks,
        daily_pools=daily_pools,
    )
    pd.testing.assert_index_equal(scores.index, replayed.index)
    pd.testing.assert_series_equal(scores, replayed, check_names=False, rtol=0, atol=1e-12)

    # I1 Prefix invariance: truncate vs mutate > cutoff T1 with fixed train_end.
    cutoff = pred_dates[2]
    panel_trunc = panel.loc[panel.index.get_level_values("date") <= cutoff].copy()
    labels_trunc = labels.loc[labels.index.get_level_values("date") <= cutoff].copy()
    labels_trunc.attrs["label_exit_dates"] = {
        k: v for k, v in labels.attrs["label_exit_dates"].items() if k <= cutoff
    }
    pools_trunc = {
        k: v for k, v in daily_pools.items() if pd.Timestamp(k) <= cutoff
    }
    scores_trunc, info_trunc = run_lightgbm_synthesis(
        synth,
        panel_trunc,
        labels_trunc,
        train_start,
        train_end,
        cfg,
        output_dir=str(tmp_path / "trunc"),
        daily_pools=pools_trunc,
    )

    panel_mut = panel.copy()
    future_mask = panel_mut.index.get_level_values("date") > cutoff
    panel_mut.loc[future_mask, :] *= -1000.0
    panel_mut.loc[(pred_dates[3], "S05"), "f_prior"] = np.nan
    labels_mut = labels.copy()
    labels_mut.loc[labels_mut.index.get_level_values("date") > cutoff] *= -1000.0
    pools_mut = dict(daily_pools)
    pools_mut[pred_dates[3].strftime("%Y-%m-%d")] = ["S05", "S06", "S07"]
    scores_mut, info_mut = run_lightgbm_synthesis(
        synth,
        panel_mut,
        labels_mut,
        train_start,
        train_end,
        cfg,
        output_dir=str(tmp_path / "mut"),
        daily_pools=pools_mut,
    )

    assert info_trunc["blend_info"] == info_mut["blend_info"] == blend
    base_prefix = scores.loc[scores.index.get_level_values("date") <= cutoff]
    mut_prefix = scores_mut.loc[scores_mut.index.get_level_values("date") <= cutoff]
    pd.testing.assert_series_equal(scores_trunc, base_prefix, check_names=False, rtol=0, atol=1e-12)
    pd.testing.assert_series_equal(mut_prefix, base_prefix, check_names=False, rtol=0, atol=1e-12)


def test_pit_lightgbm_postprocess_before_execution_pool(tmp_path, _isolated_qlib_tracking):
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR, SignalCrossSection

    synth, sample, labels, dates, stocks, start, end = _make_lgb_panel_and_labels()
    trade = dates[-3]
    panel = sample.drop((trade, stocks[-1])).copy()
    panel.attrs[SIGNAL_CROSS_SECTION_ATTR] = SignalCrossSection(
        sample, pd.Series(dates[1:], index=dates[:-1]),
    )
    config = {
        "target_period": 1, "preprocess": {"ALL": "rank_zscore"},
        "_training_factor_names": ["f_alpha", "f_beta"],
        "blend_with_original_ratio": 0.5, "blend_weights": {"f_prior": 1.0},
        "lgb_n_estimators": 10, "lgb_min_child_samples": 4, "lgb_n_jobs": 1,
        "lgb_random_state": 42,
    }
    expected, _ = run_lightgbm_synthesis(synth, sample, labels, start, end, config, output_dir=str(tmp_path))
    actual, _ = run_lightgbm_synthesis(synth, panel, labels, start, end, config, output_dir=str(tmp_path))
    assert (trade, stocks[-1]) in expected.index
    pd.testing.assert_series_equal(actual, expected.drop((trade, stocks[-1])), atol=1e-12, rtol=0)


@pytest.mark.parametrize("objective", ["lambdarank", "regression_l1"])
def test_rank_search_uses_unclipped_returns(tmp_path, monkeypatch, _isolated_qlib_tracking, objective):
    import yaml

    synth, panel, labels, dates, stocks, start, end = _make_lgb_panel_and_labels(n_stocks=5)
    panel["f_alpha"] = np.tile([5., 4., 3., 2., 1.], len(dates))
    labels[:] = np.tile([.04, .01, 0., -.01, -.03], len(dates) - 1)
    labels.loc[dates[22]:] -= .06
    labels.iloc[0] = .46  # Clipped for training only.
    preset = Path(__file__).resolve().parents[1] / "config/synthesis/presets/lightgbm.yaml"
    method = yaml.safe_load(preset.read_text(encoding="utf-8"))["synthesis_methods"]["default"]
    cfg = {
        "objective": objective, "label_type": "rank_pct", "target_cs_rank": True,
        "target_winsorize": True, "target_period": 1, "_training_factor_names": ["f_alpha"],
        "preprocess": {"ALL": "rank_zscore"},
        "lgb_enable_param_search": True, "lgb_param_search_metric": method["lgb_param_search_metric"],
        "lgb_param_search_top_k": 1, "lgb_search_n_candidates": 1,
        "lgb_n_estimators": 6, "lgb_min_child_samples": 2, "lgb_n_jobs": 1,
    }
    targets = []
    prepare = lightgbm_method._prepare_lgb_data

    def record_targets(*args, **kwargs):
        result = prepare(*args, **kwargs)
        targets.append(result[1].copy())
        return result

    monkeypatch.setattr(lightgbm_method, "_prepare_lgb_data", record_targets)
    for scale in (1, 10):
        if scale == 10:
            cfg["lgb_max_overfitting_gap"] = method["lgb_max_overfitting_gap"]
        scores, info = run_lightgbm_synthesis(
            synth, panel, labels * scale, start, end, dict(cfg), output_dir=str(tmp_path)
        )
        row = info["param_search_info"]["top3_results"][0]
        # 21 training dates, one purged date, then six validation dates.
        assert row["train_score"] == pytest.approx((.46 + 20 * .04) / 21 * scale)
        assert row["val_score"] == pytest.approx(-.02 * scale)
        assert row["gap"] == pytest.approx(.08 * scale)
        assert row["final_score"] == pytest.approx(-.06 * scale)
        assert not scores.empty
        replay = _replay_lgb_from_panel(
            panel, info, tmp_path / "bundle.json", scores.index.get_level_values("date").unique(), stocks,
        )
        np.testing.assert_allclose(scores, replay.reindex(scores.index), rtol=0, atol=1e-12)
    pd.testing.assert_series_equal(*targets, check_exact=True)
    assert targets[0].iloc[0] == pytest.approx(4 if objective == "lambdarank" else .4)
    assert method["lgb_max_overfitting_gap"] == 0.0


@pytest.mark.parametrize("search", [False, True], ids=["disabled", "enabled"])
def test_rank_scoring_returns_do_not_change_weights(search, _isolated_qlib_tracking):
    synth, panel, labels, dates, _, start, end = _make_lgb_panel_and_labels(n_stocks=5)
    panel["f_alpha"] = np.tile(np.arange(5.), len(dates))
    labels[:] = np.tile([-.05, -.04, -.03, -.02, -.01], len(dates) - 1)
    cfg = {
        "objective": "lambdarank", "label_type": "rank_pct", "target_period": 1,
        "preprocess": {"ALL": "rank_zscore"}, "_training_factor_names": ["f_alpha"],
        "lgb_enable_param_search": search, "lgb_n_estimators": 6,
        "lgb_min_child_samples": 2, "lgb_n_jobs": 1,
        "sample_weight_method": "return_magnitude", "sample_weight_config": {"epsilon": 0.0},
    }
    if search:
        cfg.update(lgb_param_search_metric="topk_return", lgb_param_search_top_k=5,
                   lgb_search_n_candidates=1)
    with pytest.raises(ValueError, match="all zero"):
        run_lightgbm_synthesis(synth, panel, labels, start, end, dict(cfg))
    cfg["sample_weight_config"] = {"epsilon": 0.01}
    scores, info = run_lightgbm_synthesis(synth, panel, labels, start, end, cfg)
    assert len(scores) == 15
    assert np.isfinite(scores).all()
    if search:
        row = info["param_search_info"]["top3_results"][0]
        np.testing.assert_allclose([row["train_score"], row["val_score"], row["final_score"]], -.03)
    else:
        assert "param_search_info" not in info


@pytest.mark.parametrize("seed", range(5))
def test_winsorize_frozen_train_keys(seed, tmp_path, monkeypatch, _isolated_qlib_tracking):
    synth, panel, labels, dates, stocks, start, end = _make_lgb_panel_and_labels(
        n_dates=16, n_stocks=5, seed=seed,
    )
    # Twelve outer dates. Two exits hit validation exactly, including a noncontiguous hole.
    labels.attrs["label_exit_dates"][dates[2]] = dates[9]
    labels.loc[dates[[2, 8]]] = 1e5
    panel.iloc[0, 0] = np.nan
    labels.iloc[0] = -1e5
    cfg = {
        "objective": "regression_l1", "target_cs_demean": False, "target_period": 1,
        "target_winsorize": True, "target_winsorize_lower": .2, "target_winsorize_upper": .8,
        "lgb_validation_fraction": .25, "_training_factor_names": ["f_alpha"],
        "lgb_n_estimators": 5, "lgb_early_stopping_rounds": 0, "lgb_min_child_samples": 2,
        "lgb_n_jobs": 1, "preprocess": {"ALL": "none"},
    }
    train = labels.loc[dates[[0, 1, 3, 4, 5, 6, 7]]].iloc[1:]
    bounds = np.quantile(train, [.2, .8])
    fit = lightgbm_method.QlibLGBWrapper.fit
    observed = {}

    def record_fit(model, dataset, **kwargs):
        for segment in ("train", "valid"):
            observed[segment] = dataset.prepare(segment, col_set="label")["LABEL0"]
        return fit(model, dataset, **kwargs)

    monkeypatch.setattr(lightgbm_method.QlibLGBWrapper, "fit", record_fit)
    baseline = None
    for value in (None, 1e6, -1e6, np.nan):
        changed = labels.loc[:dates[11]].copy() if value is None else labels.copy()
        if value is not None:
            changed.loc[dates[9]] = value
            changed.loc[dates[13]:] = value
        scores, info = run_lightgbm_synthesis(
            synth, panel, changed, start, end, cfg, output_dir=str(tmp_path),
        )
        valid = changed.loc[dates[9]:dates[11]].dropna()
        for segment, raw in (("train", train), ("valid", valid)):
            expected = raw.clip(*bounds).set_axis(
                lightgbm_method.DataConverter.convert_index_to_qlib_format(raw.index)
            )
            pd.testing.assert_series_equal(observed[segment], expected, check_exact=True, check_names=False)
        if baseline is None:
            baseline = scores
            replay = _replay_lgb_from_panel(
                panel, info, tmp_path / "bundle.json", dates[13:], stocks,
            )
            np.testing.assert_allclose(scores, replay.reindex(scores.index), rtol=0, atol=1e-12)
        else:
            pd.testing.assert_series_equal(scores, baseline, check_exact=True)


@pytest.mark.parametrize("case", ["missing_exit", "one_date", "empty_train", "empty_valid", "binning"])
def test_winsorize_split_failures(case):
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    synth, panel, labels, dates, _, start, end = _make_lgb_panel_and_labels(n_dates=16, n_stocks=5)
    cfg = {"target_winsorize": True, "target_period": 1, "lgb_validation_fraction": .25}
    if case == "binning":
        labels.loc[dates[9:12]] = 1e6
        cfg.update(objective="lambdarank", label_type="binning")
        scores, info = run_lightgbm_synthesis(synth, panel, labels, start, end, cfg)
        assert scores.empty and info == {}
        return
    if case == "missing_exit":
        del labels.attrs["label_exit_dates"][dates[2]]
    elif case == "one_date":
        # Filtering the sole feature would otherwise hide the impossible split.
        cfg["_training_factor_names"] = ["f_alpha"]
        panel.iloc[0, 0] = np.nan
        labels = labels.loc[:dates[0]]
    elif case == "empty_train":
        labels.attrs["label_exit_dates"].update(dict.fromkeys(dates[:9], dates[9]))
    else:
        labels.loc[dates[9:12]] = np.nan
    with pytest.raises(LabelIsolationError):
        run_lightgbm_synthesis(synth, panel, labels, start, end, cfg)


@pytest.mark.parametrize("gap_size", [5, 1], ids=["full-day", "single-key"])
def test_winsorize_ignores_validation_label_gaps(gap_size, monkeypatch, _isolated_qlib_tracking):
    synth, panel, labels, dates, stocks, start, end = _make_lgb_panel_and_labels(n_dates=16, n_stocks=5)
    labels.iloc[0] = 10.0
    panel.loc[[(dates[i], stocks[0]) for i in (0, 10, 11)], "f_beta"] = np.nan
    cfg = dict(target_winsorize=True, target_winsorize_lower=.2, target_winsorize_upper=.8,
               target_cs_demean=False, lgb_validation_fraction=.25, objective="regression_l1",
               preprocess={"ALL": "none"}, _training_factor_names=["f_alpha", "f_beta"],
               lgb_n_jobs=1, lgb_n_estimators=5, lgb_early_stopping_rounds=0)
    changed = labels.copy()
    changed.loc[[(dates[9], stock) for stock in stocks[:gap_size]]] = np.nan
    fitted = []
    fit = lightgbm_method.QlibLGBWrapper.fit

    def record(model, dataset, **kwargs):
        fitted.append(dataset.prepare("train", col_set="label")["LABEL0"].copy())
        return fit(model, dataset, **kwargs)

    monkeypatch.setattr(lightgbm_method.QlibLGBWrapper, "fit", record)
    for target in (labels, changed):
        scores, info = run_lightgbm_synthesis(synth, panel, target, start, end, cfg)
        assert not scores.empty
        assert info["training_window_audit"]["missing_rate_by_factor"]["f_beta"] == 3 / 60
    pd.testing.assert_series_equal(fitted[0], fitted[1], check_exact=True)
    # Eight training days minus the incomplete first key. The next day exits at validation.
    raw = labels.loc[:dates[7]].iloc[1:]
    expected = raw.clip(*np.quantile(raw, [.2, .8])).set_axis(
        lightgbm_method.DataConverter.convert_index_to_qlib_format(raw.index)
    )
    pd.testing.assert_series_equal(fitted[0], expected, check_exact=True, check_names=False)


@pytest.mark.parametrize("method", ["lasso", "lightgbm"])
@pytest.mark.parametrize("scale", [None, 0.1, 0.01, 100.0])
def test_training_icir_scale(method, scale, tmp_path, _isolated_qlib_tracking, monkeypatch):
    from factor_synthesis.pipeline import lasso_method, lightgbm_method

    module = lasso_method if method == "lasso" else lightgbm_method
    synth, panel, labels, _, _, start, end = _make_lgb_panel_and_labels()
    options = dict(enabled=True, use_icir=True, min_samples=10, lookback_window=25)
    if scale is not None:
        options["smoothing_scale"] = scale
    config = dict(method=method, target_period=1, _training_factor_names=["f_alpha", "f_beta"],
                  blend_with_original_ratio=0.4, blend_weights={"f_prior": 1.0},
                  dynamic_blend=options, lgb_n_estimators=8, lgb_n_jobs=1,
                  lgb_min_child_samples=4, alpha=0.0001, use_cv=False)
    compute = module.compute_dynamic_blend_ratio
    seen = []

    def capture(*args, **kwargs):
        seen.append(kwargs["config"].smoothing_scale)
        return compute(*args, **kwargs)

    monkeypatch.setattr(module, "compute_dynamic_blend_ratio", capture)
    if method == "lasso":
        _, info = module.run_lasso_synthesis(synth, panel, labels, start, end, config)
    else:
        _, info = module.run_lightgbm_synthesis(synth, panel, labels, start, end, config, output_dir=str(tmp_path))
    assert seen == [scale]
    blend = info["blend_info"]
    assert blend["dynamic_blend_enabled"]
    diff = blend["prior_ic"] / (blend["prior_ic_std"] + 1e-8) - blend["ml_ic"] / (blend["ml_ic_std"] + 1e-8)
    assert blend["blend_ratio_used"] == pytest.approx(0.5 + 0.3 * np.tanh(diff / (scale or 0.5)))
