# -*- coding: utf-8 -*-
"""
Test preprocessing utilities that use Qlib processors.
"""

from importlib.util import find_spec
import logging
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "tests"))

from calendar_test_support import seed_calendar
from factor_synthesis.pipeline.preprocessing import (
    apply_target_cs_preprocessing,
    bind_synthesis_panel,
    compute_sample_weights,
    preprocess_synthesis_features,
)
from market_db_samples import declare_market_db
from slots.jq_ashare_local import build_jq_ashare_local
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash


def create_test_data(n_dates: int = 30, n_stocks: int = 50) -> pd.DataFrame:
    """Create synthetic test data."""
    np.random.seed(42)
    
    dates = pd.date_range('2023-01-01', periods=n_dates, freq='D')
    stocks = [f"600{i:03d}.SH" for i in range(n_stocks)]
    
    index = pd.MultiIndex.from_product(
        [dates, stocks], 
        names=['date', 'stock_code']
    )
    
    return pd.DataFrame({
        'Factor1': np.random.randn(len(index)),
        'Factor2': np.random.randn(len(index)),
    }, index=index)


class TestApplyTargetCSPreprocessing(unittest.TestCase):
    """Test target preprocessing utility."""
    
    def test_demean(self):
        """Test cross-sectional demean."""
        df = create_test_data()
        y = df['Factor1']
        
        result = apply_target_cs_preprocessing(y, cs_demean=True, cs_rank=False, cs_standardize=False)
        
        # Each date should have mean ~0
        for date in result.index.get_level_values('date').unique():
            date_vals = result.xs(date, level='date')
            self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
    
    def test_rank(self):
        """Test rank then demean."""
        df = create_test_data()
        y = df['Factor1']
        
        result = apply_target_cs_preprocessing(y, cs_demean=True, cs_rank=True, cs_standardize=False)
        
        # Each date should have mean ~0
        for date in result.index.get_level_values('date').unique():
            date_vals = result.xs(date, level='date')
            self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
    
    def test_standardize(self):
        """Test standardization."""
        df = create_test_data()
        y = df['Factor1']
        
        result = apply_target_cs_preprocessing(y, cs_demean=True, cs_rank=False, cs_standardize=True)
        
        # Each date should have mean ~0 and std ~1
        for date in result.index.get_level_values('date').unique():
            date_vals = result.xs(date, level='date')
            self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
            self.assertAlmostEqual(date_vals.std(), 1, delta=0.1)

    def test_oos_prefix_invariance_no_future_leakage(self):
        """Cross-sectional and time-series preprocessing on prefix dates require history and resist truncation or future tampering."""
        dates, stocks = pd.bdate_range("2023-01-02", periods=6), ["600000.SH", "600001.SH", "600002.SH"]
        index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
        panel = pd.DataFrame({"Factor1": np.arange(len(index), dtype=float), "Factor2": np.cos(np.arange(len(index), dtype=float))}, index=index)
        panel.loc[(dates[4], "600001.SH"), "Factor2"] = np.nan
        cutoff, tampered = dates[4], panel.copy()
        d_idx = panel.index.get_level_values("date")
        tampered.loc[d_idx > cutoff, :] = 1e6
        y_orig = apply_target_cs_preprocessing(panel["Factor1"], cs_demean=True, cs_rank=False, cs_standardize=True)
        y_tamp = apply_target_cs_preprocessing(tampered["Factor1"], cs_demean=True, cs_rank=False, cs_standardize=True)
        pd.testing.assert_series_equal(y_orig.loc[d_idx <= cutoff], y_tamp.loc[d_idx <= cutoff])
        ts_cfg, stub, history = {"ALL": "time_series_zscore", "_ts_window": 3, "_ts_min_periods": 2}, SimpleNamespace(logger=logging.getLogger(__name__)), panel.loc[d_idx <= dates[2]]
        proc_orig = preprocess_synthesis_features(stub, panel.loc[d_idx > dates[2]], ts_cfg, history=history)
        proc_tamp = preprocess_synthesis_features(stub, tampered.loc[d_idx > dates[2]], ts_cfg, history=history)
        proc_trunc = preprocess_synthesis_features(stub, panel.loc[(d_idx > dates[2]) & (d_idx <= cutoff)], ts_cfg, history=history)
        day_mask = proc_orig.index.get_level_values("date") <= cutoff
        np.testing.assert_allclose(proc_orig.loc[dates[3], "Factor1"].to_numpy(), [np.sqrt(6.0)] * 3)
        assert pd.isna(proc_orig.loc[(dates[4], "600001.SH"), "Factor2"])
        pd.testing.assert_frame_equal(proc_orig.loc[day_mask], proc_tamp.loc[day_mask])
        pd.testing.assert_frame_equal(proc_orig.loc[day_mask], proc_trunc)


class TestComputeSampleWeights(unittest.TestCase):
    """Test sample weight computation."""
    
    def test_no_decay(self):
        """Test with no decay."""
        df = create_test_data()
        
        weights = compute_sample_weights(df, weight_decay=1.0, half_life=0.0)
        
        # No weights returned when decay=1
        self.assertIsNone(weights)
    
    def test_decay(self):
        """Test exponential decay."""
        df = create_test_data()
        
        weights = compute_sample_weights(df, weight_decay=0.99, half_life=0.0)
        
        # Weights should be non-negative
        self.assertTrue((weights >= 0).all())
        
        # More recent dates should have higher weights
        dates = df.index.get_level_values('date')
        max_date = dates.max()
        min_date = dates.min()
        
        recent_weight = weights[dates == max_date].mean()
        old_weight = weights[dates == min_date].mean()
        
        self.assertGreater(recent_weight, old_weight)
    
    def test_half_life(self):
        """Test half-life decay."""
        df = create_test_data(n_dates=60)
        
        weights = compute_sample_weights(df, weight_decay=1.0, half_life=30)
        
        # Weights should be non-negative
        self.assertTrue((weights >= 0).all())






class TestBindSynthesisPanel(unittest.TestCase):
    """Test bind_synthesis_panel handling of stub synthesizers and optional config."""

    def test_missing_or_none_synthesizer_config_and_none_config(self):
        panel = create_test_data(n_dates=3, n_stocks=3)
        for synth in (
            SimpleNamespace(),
            SimpleNamespace(config=None),
            SimpleNamespace(config="invalid"),
        ):
            bound_panel, bound_cfg = bind_synthesis_panel(synth, panel, None, {})
            self.assertIs(bound_panel, panel)
            self.assertEqual(bound_cfg, {})

    def test_panel_none_loads_real_store_with_safe_empty_synth_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp, conn = Path(tmpdir), duckdb.connect(str(Path(tmpdir) / "market.duckdb"), config={"threads": 1})
            store = MarketFactorValueStore(tmp / "store")
            try:
                declare_market_db(conn, "cn_equity"); seed_calendar(conn, "2023-01-01", "2023-01-10")
                slot = build_jq_ashare_local(conn, start="2023-01-03", end="2023-01-05")
                rows = slot.calendar.bar_grid("1d", "2023-01-03", "2023-01-05").merge(pd.DataFrame({"instrument_id": ["600000.SH", "600001.SH"]}), how="cross")
                ident, payload = compute_factor_identity_hash(
                    factor_id="Factor1", factor_class="tests.PreprocessFactor", source_sha256="a"*64, params={}, frequency="1d", session_view="ETH",
                    analysis_mode="cross_sectional", bucket_strategy="session", calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id,
                    slot_config_hash="b"*64, adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"fixture": "v1"}, slot_market_db_identity(slot)), code_version="synthetic")
                batch = rows.assign(factor_id="Factor1", factor_identity_hash=ident, frequency="1d", session_view="ETH", factor_value=np.arange(len(rows), dtype=float)+1.0,
                    source_build_id="fixture", calendar_hash=slot.calendar.calendar_hash, code_version="synthetic", created_at=pd.Timestamp("2023-01-06", tz="UTC"), batch_id="fixture")
                store.append_factor_values(batch, identity_record=build_identity_record(factor_identity_hash=ident, payload=payload, code_version_source="test"), calendar=slot.calendar)
                cfg = {"factor_names": ["Factor1"], "start_date": "2023-01-03", "end_date": "2023-01-05",
                       "factor_values_store": store.root, "factor_identities": {"Factor1": ident}, "cache_settings": {"use_parquet_cache": False}}
                expected = pd.DataFrame({"Factor1": [1.0, 2.0, 3.0, 4.0]}, index=pd.MultiIndex.from_product(
                    [pd.DatetimeIndex(["2023-01-04", "2023-01-05"]), ["600000.SH", "600001.SH"]], names=["date", "stock_code"]))
                for synth in (SimpleNamespace(), SimpleNamespace(config=None), SimpleNamespace(config="invalid")):
                    bound_panel, bound_cfg = bind_synthesis_panel(synth, None, cfg, {"slot": slot})
                    self.assertEqual(bound_cfg["factor_names"], ["Factor1"])
                    pd.testing.assert_frame_equal(bound_panel[["Factor1"]], expected, check_exact=True)
            finally:
                conn.close()

    def test_stub_synthesizer_callers_do_not_raise_attribute_error(self):
        import logging
        from factor_synthesis.pipeline.size_conditional_method import run_size_conditional_synthesis
        from factor_synthesis.pipeline.weighted_sum_method import run_weighted_sum_synthesis

        panel = create_test_data(n_dates=2, n_stocks=2)
        returns = panel["Factor1"]
        stub = SimpleNamespace(logger=logging.getLogger(__name__))
        with self.assertRaisesRegex(RuntimeError, "empty factor group"):
            run_weighted_sum_synthesis(stub, "ws_test", {}, panel)
        with self.assertRaises(ValueError):
            run_size_conditional_synthesis(
                stub, panel, returns, returns, "2023-01-01", "2023-01-02", {}
            )


# --- Consolidated from test_review_a285_weight_parameters.py (A285) ---
INVALID_WEIGHT_PARAMETERS = (
    [("return_magnitude", "cap", v) for v in (-0.1, -np.inf, np.nan)]
    + [("return_magnitude", "epsilon", v) for v in (-0.01, -np.inf, np.inf, np.nan)]
    + [("quantile", k, v) for k in ("top_pct", "bottom_pct")
       for v in (-0.1, 1.1, -np.inf, np.inf, np.nan)]
    + [("quantile", k, v) for k in ("top_weight", "mid_weight", "bottom_weight")
       for v in (-0.1, -np.inf, np.inf, np.nan)]
    + [("softmax", "temperature", np.nan)]
    + [("asymmetric_linear", k, v) for k in ("positive_scale", "negative_scale", "epsilon")
       for v in (-0.1, -np.inf, np.inf, np.nan)]
)

import pytest  # noqa: E402
from unittest.mock import patch  # noqa: E402
from pandas.testing import assert_series_equal  # noqa: E402
from factor_synthesis.pipeline import preprocessing as preprocessing_mod  # noqa: E402
from factor_synthesis.pipeline.sample_weighting import (  # noqa: E402
    _rank_array,
    compute_return_based_weights,
)


@pytest.mark.parametrize("method,key,value", INVALID_WEIGHT_PARAMETERS)
@pytest.mark.parametrize("cross_sectional", [True, False])
def test_active_parameters_rejected_even_on_singleton_dates(method, key, value, cross_sectional):
    # Every date has one row, so strategy-local checks would otherwise be bypassed.
    index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(["2026-01-02", "2026-01-05"]), ["A", "B"]],
        names=["date", "stock_code"],
    )
    config = {"sample_weight_method": method,
              "sample_weight_config": {key: value, "cross_sectional": cross_sectional}}
    with pytest.raises(ValueError, match=key):
        compute_return_based_weights(np.array([0.1, -0.2]), index, config)


@pytest.mark.parametrize("method", [None, "none", "time_decay", "unknown"])
def test_disabled_or_unknown_strategy_does_not_validate_unused_parameters(method):
    assert compute_return_based_weights(
        None, None, {"sample_weight_method": method,
                     "sample_weight_config": {"epsilon": np.nan, "cap": -1}}
    ) is None


@pytest.mark.parametrize("method,config", [
    ("return_magnitude", {"cap": 0.0, "epsilon": 0.0}),
    ("quantile", {"top_weight": 0.0, "mid_weight": 0.0, "bottom_weight": 0.0}),
    ("asymmetric_linear", {"positive_scale": 0.0, "negative_scale": 0.0, "epsilon": 0.0}),
])
@pytest.mark.parametrize("labels", [[-0.2, 0.0, 0.2], [np.inf, np.nan, 0.2]])
def test_legal_zero_weights_are_not_replaced(method, config, labels, caplog):
    index = pd.MultiIndex.from_product([[pd.Timestamp("2026-01-02")], ["A", "B", "C"]])
    with warnings.catch_warnings(), caplog.at_level(logging.INFO):
        warnings.simplefilter("error", RuntimeWarning)
        weights = compute_return_based_weights(
            np.array(labels), index,
            {"sample_weight_method": method, "sample_weight_config": config},
        )
    np.testing.assert_array_equal(weights, np.zeros(3))
    assert "n_eff=0.0 (" in caplog.text


# NERE-3412: missing labels must not change another sample's rank or scale.
@pytest.mark.parametrize("method,raw", [
    ("quantile", [.5, 1., 1., 5.]),
    ("softmax", np.exp([-.03, .01, .02, .05])),
    ("return_magnitude", [.01, .02, .03, .06]),
    ("asymmetric_linear", [.04, .04, .07, .16]),
])
def test_finite_label_weights_and_reentry(method, raw):
    cfg = {"sample_weight_method": method}
    index = pd.MultiIndex.from_product([[1, 2, 3], list("ABCDE")])
    y = np.array([-.03, .01, .02, .05, np.nan])
    prefix = compute_return_based_weights(y, index[:5], cfg)
    np.testing.assert_allclose(prefix[:4], raw / np.mean(raw))
    assert prefix[4] == 0.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        missing = np.full(5, np.nan)
        np.testing.assert_array_equal(compute_return_based_weights(missing, index[:5], cfg), 0.)
        for future in (y[::-1], [np.inf, -np.inf, np.nan, 1e6, -1e6]):
            panel = compute_return_based_weights(np.r_[y, missing, future], index, cfg)
            np.testing.assert_array_equal(panel[:5], prefix)
            np.testing.assert_array_equal(panel[5:10], 0.)
            np.testing.assert_allclose(panel[10:], compute_return_based_weights(
                np.asarray(future), index[10:], cfg))
            assert np.isfinite(panel).all()
            np.testing.assert_array_equal(panel[10:][~np.isfinite(future)], 0.)
        rng = np.random.default_rng(3412)
        for i in range(20):
            cfg["sample_weight_config"] = {"cross_sectional": bool(i % 2)}
            labels = rng.permutation(np.r_[rng.normal(size=12), np.nan, np.inf, -np.inf])
            valid = np.isfinite(labels)
            weights = compute_return_based_weights(labels, index, cfg)
            np.testing.assert_array_equal(weights[~valid], 0.)
            np.testing.assert_allclose(weights[valid], compute_return_based_weights(
                labels[valid], index[valid], cfg))


@pytest.mark.parametrize("method,label,options", [
    ("softmax", .05, {"temperature": 1e-310}),
    ("asymmetric_linear", 2., {"positive_scale": 1e308}),
    ("asymmetric_linear", -2., {"negative_scale": 1e308, "epsilon": 0.}),
    ("return_magnitude", 1e308, {"cap": np.inf, "epsilon": 1e308}),
])
@pytest.mark.parametrize("extra", [[], [np.nan, np.inf]])
def test_single_finite_label_has_unit_weight(method, label, options, extra):
    y = np.array([label, *extra])
    index = pd.MultiIndex.from_product([[1], range(len(y))])
    cfg = dict(sample_weight_method=method, sample_weight_config=options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        weights = compute_return_based_weights(y, index, cfg)
    np.testing.assert_array_equal(weights, [1.] + [0.] * len(extra))


@pytest.mark.parametrize("backend", ["native", "qlib"] if find_spec("qlib") else ["native"])
def test_weighted_lgb_roundtrip_with_nonfinite_labels(monkeypatch, tmp_path, request, backend):
    from lightgbm import Booster
    from factor_synthesis.qlib_adapter import qlib_lgb_model as lgb
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    if backend == "native":
        monkeypatch.setattr(lgb, "QLIB_LGB_AVAILABLE", False)
    else:
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "model-tracking"))
        from qlib.workflow import R
        request.addfinalizer(lambda: R.end_exp())

    dates = pd.date_range("2024-01-01", periods=7)
    idx = pd.MultiIndex.from_product([dates, list("ABCD")], names=["datetime", "instrument"])
    X = pd.DataFrame({"x": np.arange(len(idx)) % 4}, index=idx)
    y = X.astype(float).rename(columns={"x": "y"})
    y.iloc[[1, 5, 21], 0] = [np.nan, np.inf, -np.inf]
    segments = {"train": (dates[0], dates[3]), "valid": (dates[5], dates[5])}
    cfg = dict(_label_exit_dates=dict(zip(dates[:4], dates[1:5])),
               sample_weight_method="quantile", lgb_n_estimators=4,
               lgb_min_child_samples=2, lgb_n_jobs=1, lgb_bagging_freq=0)
    predictions = []
    for rows in (np.ones(len(y), dtype=bool), np.isfinite(y.y)):
        model = lgb.QlibLGBWrapper(cfg.copy())
        model.fit(FactorPilotDataset(X.loc[rows], y.loc[rows], segments))
        booster = model.qlib_model.model if backend == "qlib" else model.model.booster_
        actual = booster.predict(X, num_threads=1)
        assert np.isfinite(actual).all()
        reloaded = Booster(model_str=booster.model_to_string())
        np.testing.assert_allclose(actual, reloaded.predict(X, num_threads=1), rtol=0, atol=1e-12)
        predictions.append(actual)
    assert np.ptp(predictions[0]) > 0
    np.testing.assert_allclose(*predictions, rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", ["native", "qlib"])
def test_lgb_finite_label_and_weight_alignment(monkeypatch, backend):
    from factor_synthesis.qlib_adapter import qlib_lgb_model as lgb
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    dates = pd.date_range("2024-01-02", periods=3)
    index = pd.MultiIndex.from_product([dates[::2], list("ABCD")], names=["datetime", "instrument"])
    data = FactorPilotDataset(
        pd.DataFrame({"x": np.arange(8.)}, index=index),
        pd.DataFrame({"y": [1., np.nan, 2., 3., np.inf, 4., -np.inf, 5.]}, index=index),
        {"train": (dates[0], dates[0]), "valid": (dates[2], dates[2])},
    )
    data.raw_returns = pd.Series([.05, .1, np.nan, -.03], index=index[:4])
    monkeypatch.setattr(lgb, "QLIB_LGB_AVAILABLE", backend == "qlib")
    monkeypatch.setattr(lgb, "_ensure_qlib_initialized", lambda: True)
    model = lgb.QlibLGBWrapper({"_label_exit_dates": {dates[0]: dates[1]},
                                "sample_weight_method": "quantile"})

    def check(X, y, Xv, yv, weights):
        assert X.index.equals(y.index) and y.index.equals(index[[0, 2, 3]])
        assert Xv.index.equals(yv.index) and yv.index.equals(index[[5, 7]])
        np.testing.assert_array_equal(y, [1., 2., 3.])
        np.testing.assert_array_equal(yv, [4., 5.])
        np.testing.assert_allclose(weights, [20 / 11, 0., 2 / 11])
        return {"n": len(X)}

    def reprepare(dataset, weights):
        train, valid = dataset.prepare(["train", "valid"])
        assert weights.index.equals(train.index)
        return check(train.feature, train.label.y, valid.feature, valid.label.y, weights)

    monkeypatch.setattr(model, "_fit_with_native", check)
    monkeypatch.setattr(model, "_fit_with_qlib", reprepare)
    assert model.fit(data) == {"n": 3}
    assert data.feature_df.index.equals(index)
    data.raw_returns[:] = np.nan
    with pytest.raises(ValueError, match="weight"):
        model.fit(data)
    data.label_df.loc[index[4:], "y"] = np.nan
    with pytest.raises(ValueError, match="finite labels"):
        model.fit(data)


@pytest.mark.parametrize("buckets,expected", [
    ({"top_pct": 0., "bottom_pct": 0., "mid_weight": 0.}, [0., 0., 0., 0.]),
    ({"bottom_weight": 0.}, [0., 2., 0., 0.]),
    ({"bottom_pct": 0., "mid_weight": 0.}, [0., 2., 0., 0.]),
    ({"top_pct": 1., "bottom_pct": 0.}, [1., 1., 1., 0.]),
])
def test_quantile_singleton_uses_its_ranked_bucket(buckets, expected):
    dates = pd.MultiIndex.from_product([pd.to_datetime(["2026-01-05", "2026-01-06"]), ["A", "B"]])
    config = {"sample_weight_method": "quantile", "sample_weight_config": buckets}
    labels = np.array([.1, .2, .1, np.nan])
    np.testing.assert_array_equal(compute_return_based_weights(labels, dates, config), expected)


@pytest.mark.parametrize("missing", ["train", "valid"])
def test_lgb_rejects_nonfinite_series_labels(missing):
    from factor_synthesis.qlib_adapter.qlib_lgb_model import QlibLGBWrapper

    dates = pd.date_range("2024-01-02", periods=3)

    class Dataset:
        def prepare(self, segment, col_set):
            index = pd.MultiIndex.from_product([[dates[0 if segment == "train" else 2]], ["A"]])
            return pd.DataFrame({"label": [np.nan if segment == missing else 1.]}, index=index)

    model = QlibLGBWrapper({"_label_exit_dates": {dates[0]: dates[1]}})
    with pytest.raises(ValueError, match="finite labels"):
        model.fit(Dataset())


@pytest.mark.parametrize("method", ["return_magnitude", "quantile", "softmax", "asymmetric_linear"])
def test_inactive_strategy_parameters_are_ignored(method):
    index = pd.MultiIndex.from_product([[pd.Timestamp("2026-01-02")], ["A", "B", "C"]])
    y = np.array([-0.2, 0.0, 0.2])
    unused = {"return_magnitude": {"temperature": np.nan},
              "quantile": {"cap": -1.0, "epsilon": np.nan},
              "softmax": {"positive_scale": np.nan, "top_pct": np.nan},
              "asymmetric_linear": {"cap": np.nan, "temperature": np.nan}}
    expected = compute_return_based_weights(y, index, {"sample_weight_method": method})
    result = compute_return_based_weights(y, index, {"sample_weight_method": method,
                                                    "sample_weight_config": unused[method]})
    np.testing.assert_array_equal(result, expected)


# --- Consolidated from test_review_a288_average_rank.py (/ A288) ---
@pytest.mark.parametrize('values,expected', [
    ([2., 2., 1., 3.], [1.5, 1.5, 0., 3.]),
    ([0., 0., 0., 0.], [1.5] * 4),
    ([3., 1., 1., 3., 2.], [3.5, .5, .5, 3.5, 2.]),
])
def test_average_zero_based_ranks(values, expected):
    np.testing.assert_array_equal(_rank_array(np.array(values)), expected)


@pytest.mark.parametrize('cross_sectional', [False, True])
def test_identical_labels_have_uniform_weights(cross_sectional):
    idx = pd.MultiIndex.from_product([pd.to_datetime(['2025-01-02', '2025-01-03']), list('ABCD')])
    cfg = {'sample_weight_method': 'quantile', 'sample_weight_config': {'cross_sectional': cross_sectional}}
    np.testing.assert_array_equal(compute_return_based_weights(np.zeros(8), idx, cfg), np.ones(8))


@pytest.mark.parametrize('order', [[3, 2, 1, 0], [1, 0, 2, 3], [2, 0, 3, 1]])
def test_partial_ties_are_stock_permutation_invariant(order):
    y = np.array([1., 1., 2., 3.])
    idx = pd.MultiIndex.from_product([[pd.Timestamp('2025-01-02')], list('ABCD')])
    cfg = {'sample_weight_method': 'quantile', 'sample_weight_config': {'top_pct': .2, 'bottom_pct': .2}}
    got = compute_return_based_weights(y[order], idx[order], cfg)
    by_stock = pd.Series(got, index=idx[order]).sort_index()
    np.testing.assert_array_equal(by_stock.to_numpy(), [2 / 7, 2 / 7, 4 / 7, 20 / 7])


# --- Consolidated from test_review_c031_helper.py (C031) ---
@pytest.mark.parametrize('eps', [1e-8, .1])
@pytest.mark.parametrize('rank,standardize', [(False, True), (False, False), (True, True)])
def test_helper_forwards_eps_and_preserves_policy(eps, rank, standardize):
    import types

    calls = []

    class Processor:
        def __init__(self, *, cs_demean, cs_rank, cs_standardize, eps, fields_group):
            calls.append((cs_demean, cs_rank, cs_standardize, eps, fields_group))
            self.opts = (cs_demean, cs_rank, cs_standardize, eps)

        def __call__(self, df):
            # Use the existing fallback arithmetic as the independent helper oracle.
            series = df.LABEL0.rename_axis(index={'datetime': 'date'})
            result = preprocessing_mod._apply_target_cs_preprocessing_fallback(series, *self.opts, None)
            return result.rename_axis(index={'date': 'datetime'}).to_frame('LABEL0')

    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp('2025-01-02'), 'A'), (pd.Timestamp('2025-01-03'), 'A'), (pd.Timestamp('2025-01-03'), 'B')],
        names=['date', 'stock_code'],
    )
    y = pd.Series([.2, .1, .3], index=idx, name='label')
    stub = types.ModuleType('factor_synthesis.qlib_adapter.processors')
    stub.TargetCSProcessor = Processor
    with patch.dict(sys.modules, {'factor_synthesis.qlib_adapter.processors': stub}):
        r = preprocessing_mod.apply_target_cs_preprocessing(y, False, rank, standardize, eps)
    expected = preprocessing_mod._apply_target_cs_preprocessing_fallback(y, False, rank, standardize, eps, None).rename('LABEL0')
    if not (rank or standardize):
        expected = y
    assert_series_equal(r, expected, check_exact=True)
    if rank or standardize:
        assert calls == [(False, rank, standardize, eps, 'label')]
    else:
        assert calls == []


def test_ts_max_staleness_resolution_and_prefix_invariance():
    from factor_synthesis.pipeline.preprocessing import resolve_ts_preprocess_config

    resolved, uses_ts, win, min_p, stale = resolve_ts_preprocess_config({"ALL": "time_series_zscore", "_ts_window": 4, "_ts_min_periods": 2}, outer_cfg={"max_staleness": 6})
    assert uses_ts and (win, min_p, stale) == (4, 2, 6) and resolved["_ts_max_staleness"] == 6
    with pytest.raises(ValueError, match="Conflicting"):
        resolve_ts_preprocess_config({"ALL": "time_series_zscore", "_ts_max_staleness": 6}, outer_cfg={"max_staleness": 10})
    dates = pd.bdate_range("2025-01-02", periods=15)
    idx = pd.MultiIndex.from_product([dates, ["600000.SH", "600001.SH"]], names=["date", "stock_code"])
    panel = pd.DataFrame({"Factor1": np.arange(len(idx), dtype=float)}, index=idx)
    panel.loc[pd.IndexSlice[dates[2:10], "600000.SH"], "Factor1"] = np.nan
    stub = SimpleNamespace(logger=logging.getLogger(__name__))
    proc = preprocess_synthesis_features(stub, panel.loc[dates[10:]], {"ALL": "time_series_zscore", "_ts_window": 3, "_ts_min_periods": 2, "max_staleness": 6}, history=panel.loc[:dates[9]])
    assert pd.isna(proc.loc[(dates[10], "600000.SH"), "Factor1"]) and pd.notna(proc.loc[(dates[10], "600001.SH"), "Factor1"])
    tampered = panel.copy(); tampered.loc[pd.IndexSlice[dates[12]:, :], "Factor1"] = 1e6
    proc_tamp = preprocess_synthesis_features(stub, tampered.loc[dates[10:]], {"ALL": "time_series_zscore", "_ts_window": 3, "_ts_min_periods": 2, "max_staleness": 6}, history=tampered.loc[:dates[9]])
    pd.testing.assert_frame_equal(proc.loc[dates[10:11]], proc_tamp.loc[dates[10:11]])


def test_rolling_staleness_preprocessing_alias_warmup():
    from factor_synthesis.orchestration.rolling_runner import _resolve_data_window

    synth = SimpleNamespace(config={"rolling_window": {"train_window_days": 20}, "analysis_period": {"end_date": "2026-04-30"}}, _use_slot_feeds=lambda: False, logger=logging.getLogger())
    cfg = {"ALL": "time_series_rank", "_ts_window": 5, "max_staleness": 60}
    a = _resolve_data_window(synth, "lasso", {"preprocess": cfg}, ["f"], "2026-04-01")
    b = _resolve_data_window(synth, "lasso", {"preprocessing": cfg}, ["f"], "2026-04-01")
    assert a == b


def test_cb3_preprocess_expands_partial_history_calendar_and_session_map():
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline.preprocessing import _attach_ts_calendar_context
    from utils.session_calendar import SessionCalendar

    days = pd.bdate_range("2025-01-02", periods=65)
    cal = SessionCalendar.from_sessions(days, days[0], days[-1])
    history = pd.DataFrame(
        {"f": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_product([days[:3], ["600000.SH"]], names=["date", "stock_code"]),
    )
    _attach_ts_calendar_context(history, cal)
    assert len(history.attrs["_ts_trading_dates"]) == 3
    frame = pd.DataFrame(
        {"f": [4.0]},
        index=pd.MultiIndex.from_product([[days[64]], ["600000.SH"]], names=["date", "stock_code"]),
    )
    frame.attrs["_ts_trading_dates"] = history.attrs["_ts_trading_dates"]
    synth = SimpleNamespace(
        trading_calendar=cal,
        _use_slot_feeds=lambda: False,
        logger=logging.getLogger(__name__),
        _apply_feature_preprocessing=lambda f, c: f,
    )
    cfg = {"ALL": "time_series_zscore", "_ts_window": 3, "_ts_min_periods": 3}
    out = preprocess_synthesis_features(synth, frame, cfg, history=history)
    assert pd.isna(out.loc[(days[64], "600000.SH"), "f"])
    assert len(out.attrs["_ts_trading_dates"]) == 65

    # Without synthesizer calendar, direct factor_ops must fail closed rather than trust partial history calendar.
    no_cal_frame = pd.DataFrame(
        {"f": [4.0]},
        index=pd.MultiIndex.from_product([[days[64]], ["600000.SH"]], names=["date", "stock_code"]),
    )
    with pytest.raises(ValueError, match="confirmed trading_dates"):
        apply_feature_preprocessing(no_cal_frame, cfg, logging.getLogger(__name__), history=history)

    # UTC intraday: partial _ts_session_map + _ts_trading_dates on history must both expand to cover frame.
    utc_cal = SessionCalendar("XSHG", "2025-01-02", "2025-04-30")
    utc_grid = utc_cal.bar_grid("1h", "2025-01-02", "2025-04-30")
    utc_days = pd.DatetimeIndex(utc_grid.groupby("session_id")["timestamp_utc"].first().sort_index())[:65]
    utc_hist = pd.DataFrame(
        {"f": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_product([utc_days[:3], ["600000.SH"]], names=["date", "stock_code"]),
    )
    _attach_ts_calendar_context(utc_hist, utc_cal, frequency="1h")
    assert len(utc_hist.attrs["_ts_trading_dates"]) == 3
    assert utc_days[64].isoformat() not in utc_hist.attrs["_ts_session_map"]
    utc_frame = pd.DataFrame(
        {"f": [4.0]},
        index=pd.MultiIndex.from_product([[utc_days[64]], ["600000.SH"]], names=["date", "stock_code"]),
    )
    utc_synth = SimpleNamespace(
        trading_calendar=utc_cal,
        _use_slot_feeds=lambda: False,
        logger=logging.getLogger(__name__),
        _apply_feature_preprocessing=lambda f, c: f,
    )
    utc_out = preprocess_synthesis_features(utc_synth, utc_frame, cfg, history=utc_hist)
    assert pd.isna(utc_out.loc[(utc_days[64], "600000.SH"), "f"])
    assert len(utc_out.attrs["_ts_trading_dates"]) == 65
    assert utc_days[64].isoformat() in utc_out.attrs["_ts_session_map"]


@pytest.mark.parametrize("alias_key", ["preprocess", "preprocessing"])
@pytest.mark.parametrize("max_stale,expected_idx,override_data_start", [("unbounded", 0, None), (60, 18, 70)])
def test_cb4_backfill_weighted_sum_ts_honors_preprocessing_alias(alias_key, max_stale, expected_idx, override_data_start):
    from factor_synthesis.orchestration.rolling_runner import _backfill_weighted_sum_ts, _resolve_data_window
    from utils.session_calendar import SessionCalendar

    days = pd.bdate_range("2024-01-02", periods=120)
    cal = SessionCalendar.from_sessions(days, days[0], days[-1])
    start_d, end_d = str(days[80].date()), str(days[-1].date())
    cfg = {
        "method": "weighted_sum",
        "weights": {"f1": 1.0},
        alias_key: {
            "ALL": "time_series_zscore",
            "_ts_window": 5,
            "_ts_min_periods": 2,
            "max_staleness": max_stale,
        },
    }
    calls = []

    class StubSynth:
        config = {"analysis_period": {"end_date": end_d}, "stock_pool": {}}
        logger = logging.getLogger(__name__)

        def _use_slot_feeds(self):
            return True

        def _get_slot(self):
            return SimpleNamespace(calendar=cal)

        def load_factor_data(self, names, s, e, **kw):
            calls.append((s, e))
            return pd.DataFrame(
                {"f1": [1.0]},
                index=pd.MultiIndex.from_tuples([(days[80], "A")], names=["date", "stock_code"]),
            )

        def _apply_dynamic_stock_pool_filter(self, df, **kw):
            return df

    synth = StubSynth()
    _, ws_win, data_start, slot = _resolve_data_window(synth, "weighted_sum", cfg, ["f1"], start_d)
    if override_data_start is not None:
        data_start = str(days[override_data_start].date())
    frame = pd.DataFrame(
        {"f1": [10.0, 20.0]},
        index=pd.MultiIndex.from_product([[days[80], days[81]], ["A"]], names=["date", "stock_code"]),
    )
    _backfill_weighted_sum_ts(
        synth,
        frame,
        synthesis_config=cfg,
        all_factor_names=["f1"],
        all_pool_stocks={"A"},
        active_slot=slot,
        start_date=start_d,
        end_date=end_d,
        data_start_date=data_start,
        ws_ts_window=ws_win,
        market_factor_inputs=None,
        panel_date_alignment=None,
    )
    assert calls == [(str(days[expected_idx].date()), end_d)]


def test_cb4_backfill_weighted_sum_ts_rejects_conflicting_outer_staleness():
    from factor_synthesis.orchestration.rolling_runner import _backfill_weighted_sum_ts
    from utils.session_calendar import SessionCalendar

    days = pd.bdate_range("2024-01-02", periods=120)
    cal = SessionCalendar.from_sessions(days, days[0], days[-1])
    start_d, end_d = str(days[80].date()), str(days[-1].date())
    cfg = {
        "method": "weighted_sum",
        "weights": {"f1": 1.0},
        "max_staleness": 10,
        "preprocessing": {
            "ALL": "time_series_zscore",
            "_ts_window": 5,
            "_ts_min_periods": 2,
            "max_staleness": 60,
        },
    }
    frame = pd.DataFrame(
        {"f1": [10.0, 20.0]},
        index=pd.MultiIndex.from_product([[days[80], days[81]], ["A"]], names=["date", "stock_code"]),
    )
    with pytest.raises(ValueError, match="Conflicting time-series max_staleness"):
        _backfill_weighted_sum_ts(
            SimpleNamespace(logger=logging.getLogger(__name__)),
            frame,
            synthesis_config=cfg,
            all_factor_names=["f1"],
            all_pool_stocks={"A"},
            active_slot=SimpleNamespace(calendar=cal),
            start_date=start_d,
            end_date=end_d,
            data_start_date=start_d,
            ws_ts_window=5,
            market_factor_inputs=None,
            panel_date_alignment=None,
        )


@pytest.mark.parametrize("ts_method", ["time_series_zscore", "time_series_rank"])
@pytest.mark.parametrize("future_value", [99.0, -1e6])
def test_cb3_calendar_choice_is_prefix_invariant(ts_method, future_value):
    days = pd.bdate_range("2025-01-02", periods=100)

    def panel(ds, vs):
        return pd.DataFrame(
            {"f": vs},
            index=pd.MultiIndex.from_product([ds, ["A"]], names=["date", "stock_code"]),
        )

    h = panel(days[:3], [1.0, 2.0, 3.0])
    h.attrs["_ts_trading_dates"] = tuple(t.isoformat() for t in days[:3])
    full = panel(days[:3].append(days[99:]), [1.0, 2.0, 3.0, future_value])
    full.attrs.update(h.attrs)
    f = panel(days[64:65], [4.0])
    f.attrs["_ts_trading_dates"] = tuple(t.isoformat() for t in days[:65])
    cfg = {"ALL": ts_method, "_ts_window": 3, "_ts_min_periods": 3}
    synth = SimpleNamespace(logger=logging.getLogger(__name__))
    prefix = preprocess_synthesis_features(synth, f.copy(), cfg, history=h)
    extended = preprocess_synthesis_features(synth, f.copy(), cfg, history=full)
    assert pd.isna(prefix.iloc[0, 0])
    pd.testing.assert_frame_equal(prefix, extended)
    assert extended.attrs["_ts_trading_dates"] == f.attrs["_ts_trading_dates"]


def _make_nere2129_panel(dates, stocks, factor_names, *, db_id="cn_eq", seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame({name: rng.normal(size=len(idx)) for name in factor_names}, index=idx)
    panel.attrs = {
        "market_factor_inputs": {
            "identities": {name: f"{i:064x}" for i, name in enumerate(factor_names, start=1)},
            "shard_paths": ["synthetic_shard.parquet"],
            "factors": [{"factor_id": name, "factor_identity_hash": f"{i:064x}", "slot_id": "jq_ashare_local", "frequency": "1d", "db_id": db_id, "market_domain": "cn_equity"} for i, name in enumerate(factor_names, start=1)],
        },
        "panel_date_alignment": "trade_date_aligned",
        "_ts_trading_dates": tuple(d.isoformat() for d in dates),
    }
    return panel


@pytest.mark.parametrize("method", ["zscore", "rank_zscore", "binning", "time_series_zscore"])
def test_nere2129_c1_prefix_invariance_and_future_perturbation_with_attrs(method):
    """C1 (I1): Truncation and +1e6 future perturbation do not affect t <= T1 or attrs range."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing

    days = pd.bdate_range("2025-01-02", periods=25)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    full = _make_nere2129_panel(days, stocks, ["f1", "f2"], seed=19)
    full.iloc[3, 0] = np.nan

    t1 = days[14]
    trunc = full.loc[full.index.get_level_values("date") <= t1].copy()
    trunc.attrs = {**full.attrs, "_ts_trading_dates": tuple(d.isoformat() for d in days[:15])}

    perturbed = full.copy()
    perturbed.loc[perturbed.index.get_level_values("date") > t1, :] = 1e6

    cfg = {"ALL": method, "_ts_window": 4, "_ts_min_periods": 2}
    stub = SimpleNamespace(
        logger=logging.getLogger(__name__),
        _apply_feature_preprocessing=lambda frame, c: apply_feature_preprocessing(frame, c, logging.getLogger(__name__)),
    )
    out_trunc = preprocess_synthesis_features(stub, trunc, cfg, history=trunc)
    out_pert = preprocess_synthesis_features(stub, perturbed, cfg, history=perturbed)

    mask_le = out_pert.index.get_level_values("date") <= t1
    pd.testing.assert_frame_equal(out_trunc, out_pert.loc[mask_le])
    assert max(pd.Timestamp(s) for s in out_trunc.attrs["_ts_trading_dates"]) <= t1


@pytest.mark.parametrize("entrypoint", ["bind_panel", "apply_feature_preprocessing", "lasso_synthesis", "lightgbm_synthesis"])
def test_nere2129_c2_mixed_market_db_fail_closed(entrypoint):
    """C2: Mixed market_databases fail closed before any attrs stripping."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline.lasso_method import run_lasso_synthesis
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    days = pd.bdate_range("2025-01-02", periods=12)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    panel = _make_nere2129_panel(days, stocks, ["f1", "f2"], db_id="db_alpha")
    labels = pd.Series(0.01, index=panel.index, name="forward_return")
    labels.attrs = {
        "market_databases": [{"db_id": "db_beta", "market_domain": "cn_equity"}],
        "label_exit_dates": {d.strftime("%Y-%m-%d"): (d + pd.offsets.BDay(1)).strftime("%Y-%m-%d") for d in days},
    }
    synth = SimpleNamespace(config={"rolling_window": {"predict_window_days": 3, "min_train_samples": 4}}, logger=logging.getLogger(__name__))
    cfg = {"ALL": "zscore"}

    with pytest.raises(ValueError, match="multiple market databases"):
        if entrypoint == "bind_panel":
            bind_synthesis_panel(synth, panel, {"slot_id": "jq_ashare_local"}, {}, labels=labels)
        elif entrypoint == "apply_feature_preprocessing":
            other = _make_nere2129_panel(days, stocks, ["f1", "f2"], db_id="db_beta")
            apply_feature_preprocessing(panel, cfg, logging.getLogger(__name__), history=other)
        elif entrypoint == "lasso_synthesis":
            run_lasso_synthesis(synth, panel, labels, str(days[0].date()), str(days[7].date()), {"slot_id": "jq_ashare_local", "preprocess": cfg})
        else:
            run_lightgbm_synthesis(synth, panel, labels, str(days[0].date()), str(days[7].date()), {"slot_id": "jq_ashare_local", "preprocess": cfg})


def _make_nere2129_panel_and_labels(n_days: int, *, factors=("f1", "f2", "f3", "f4", "f5"), seed=23):
    from copy import deepcopy
    from utils.trading_calendar import TradingCalendar

    days = pd.bdate_range("2025-01-02", periods=n_days)
    stocks = [f"{i:06d}.XSHE" for i in range(1, 13)]
    panel = _make_nere2129_panel(days, stocks, list(factors), seed=seed)
    cal = TradingCalendar(days, str(days[0].date()), str(days[-1].date()), "SYN")
    panel.attrs["trading_calendar"] = cal
    labels = pd.Series(np.linspace(-0.02, 0.02, len(panel)), index=panel.index, name="forward_return")
    labels.attrs = {
        "label_exit_dates": {d.strftime("%Y-%m-%d"): (d + pd.offsets.BDay(1)).strftime("%Y-%m-%d") for d in days},
        "label_definition": {"mode": "close_to_close"},
    }
    return days, panel, labels, cal, deepcopy(panel.attrs), deepcopy(labels.attrs)


def test_nere2129_c3_preprocessing_attrs_and_deepcopy_bound(monkeypatch):
    """C3: Preprocessing keeps inputs unmutated, restores contract attrs, bounds deepcopy to O(1)."""
    import pandas.core.generic as pg
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline.lasso_method import _preprocess_lasso_panel

    factors = ["f1", "f2", "f3", "f4", "f5"]
    _, panel, labels, _, panel_attrs_snap, labels_attrs_snap = _make_nere2129_panel_and_labels(20, factors=factors)
    calls, orig_deepcopy = 0, pg.deepcopy

    def counted(val, memo=None):
        nonlocal calls
        calls += 1
        return orig_deepcopy(val, memo)

    monkeypatch.setattr(pg, "deepcopy", counted)
    prep_cfg = {"ALL": "zscore", "f1": "rank_zscore", "f2": "binning", "f3": "winsorize_zscore"}
    calls = 0
    prep_out = apply_feature_preprocessing(panel, prep_cfg, logging.getLogger(__name__))
    assert calls <= 2
    assert prep_out.attrs["market_factor_inputs"] == panel_attrs_snap["market_factor_inputs"]
    assert prep_out.attrs["panel_date_alignment"] == "trade_date_aligned"
    assert prep_out.attrs["_ts_trading_dates"] == panel_attrs_snap["_ts_trading_dates"]

    calls = 0
    _ = _preprocess_lasso_panel(panel, factors, prep_cfg, True, panel)
    assert calls <= 2

    calls = 0
    _ = apply_target_cs_preprocessing(labels, cs_demean=True, cs_standardize=True)
    _ = compute_sample_weights(panel, weight_decay=0.95)
    assert calls <= 2
    assert panel.attrs["market_factor_inputs"] == panel_attrs_snap["market_factor_inputs"]
    assert panel.attrs["panel_date_alignment"] == panel_attrs_snap["panel_date_alignment"]
    assert panel.attrs["_ts_trading_dates"] == panel_attrs_snap["_ts_trading_dates"]
    assert labels.attrs == labels_attrs_snap


@pytest.mark.parametrize("method", ["lasso", "lightgbm"])
def test_nere2129_c3_synthesis_attrs_and_parity(method, monkeypatch, tmp_path):
    """C3 (I5): Synthesis methods preserve input attrs and emit market_factor_inputs."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline.lasso_method import run_lasso_synthesis
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(tmp_path / "outputs"))
    factors = ["f1", "f2", "f3", "f4", "f5"]
    days, panel, labels, cal, panel_attrs_snap, labels_attrs_snap = _make_nere2129_panel_and_labels(30, factors=factors)
    prep_cfg = {"ALL": "zscore", "f1": "rank_zscore", "f2": "binning", "f3": "winsorize_zscore"}
    synth = SimpleNamespace(
        config={"rolling_window": {"predict_window_days": 5, "min_train_samples": 20}},
        logger=logging.getLogger(__name__),
        trading_calendar=cal,
        _use_slot_feeds=lambda: False,
        _apply_feature_preprocessing=lambda frame, c: apply_feature_preprocessing(frame, c, logging.getLogger(__name__)),
    )
    if method == "lasso":
        cfg = {
            "slot_id": "jq_ashare_local", "method": "lasso", "model_type": "elasticnet",
            "lasso_use_cv": False, "lasso_cv_folds": 3, "alpha": 0.001,
            "preprocess": prep_cfg, "_training_factor_names": factors,
        }
        comp, info = run_lasso_synthesis(synth, panel, labels, str(days[0].date()), str(days[24].date()), cfg)
    else:
        cfg = {
            "slot_id": "jq_ashare_local", "method": "lightgbm", "lgb_enable_param_search": False,
            "lgb_n_estimators": 10, "lgb_n_jobs": 1, "lgb_random_state": 42, "lgb_min_child_samples": 5,
            "preprocess": prep_cfg, "_training_factor_names": factors,
        }
        comp, info = run_lightgbm_synthesis(synth, panel, labels, str(days[0].date()), str(days[24].date()), cfg)
    assert not comp.empty
    assert [item["factor_id"] for item in info["market_factor_inputs"]] == factors
    assert panel.attrs["market_factor_inputs"] == panel_attrs_snap["market_factor_inputs"]
    assert panel.attrs["panel_date_alignment"] == panel_attrs_snap["panel_date_alignment"]
    assert panel.attrs["_ts_trading_dates"] == panel_attrs_snap["_ts_trading_dates"]
    assert labels.attrs == labels_attrs_snap


@pytest.mark.parametrize("entrypoint", ["bind_synthesis_panel", "run_lasso_synthesis", "run_lightgbm_synthesis"])
def test_nere2129_c4_label_exit_dates_conflict_rejected(entrypoint):
    """C4: Conflicting _label_exit_dates vs labels.attrs['label_exit_dates'] must fail."""
    from factor_synthesis.pipeline.lasso_method import run_lasso_synthesis
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    days = pd.bdate_range("2025-01-02", periods=10)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    panel = _make_nere2129_panel(days, stocks, ["f1", "f2"])
    labels = pd.Series(0.01, index=panel.index, name="forward_return")
    labels.attrs["label_exit_dates"] = {d.strftime("%Y-%m-%d"): (d + pd.offsets.BDay(1)).strftime("%Y-%m-%d") for d in days}
    bad_exits = {d.strftime("%Y-%m-%d"): (d + pd.Timedelta(days=2)).strftime("%Y-%m-%d") for d in days}
    cfg = {"slot_id": "jq_ashare_local", "_label_exit_dates": bad_exits, "preprocess": {"ALL": "zscore"}}
    synth = SimpleNamespace(config={"rolling_window": {"predict_window_days": 3, "min_train_samples": 4}}, logger=logging.getLogger(__name__))

    with pytest.raises(ValueError, match="Configured _label_exit_dates conflicts"):
        if entrypoint == "bind_synthesis_panel":
            bind_synthesis_panel(synth, panel, cfg, {}, labels=labels)
        elif entrypoint == "run_lasso_synthesis":
            run_lasso_synthesis(synth, panel, labels, str(days[0].date()), str(days[6].date()), cfg)
        else:
            run_lightgbm_synthesis(synth, panel, labels, str(days[0].date()), str(days[6].date()), cfg)


def test_rolling_filter_preserves_market_and_calendar_metadata():
    """B1: _load_filtered_factor_panel preserves market_databases and TS calendar attrs."""
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel

    days = pd.date_range("2025-01-02", periods=3)
    panel = pd.DataFrame({"f": range(6)}, index=pd.MultiIndex.from_product([days, ["A", "B"]], names=["date", "stock_code"]))
    panel.attrs = {"market_databases": [{"db_id": "x", "market_domain": "cn_equity"}], "_ts_trading_dates": tuple(d.isoformat() for d in days)}
    synth = SimpleNamespace(config={}, load_factor_data=lambda *a, **k: panel, _apply_dynamic_stock_pool_filter=lambda df, **k: df)
    result = _load_filtered_factor_panel(
        synth, method="lasso", synthesis_config={}, all_factor_names=["f"],
        start_date="2025-01-02", end_date="2025-01-04", data_start_date="2025-01-02",
        ws_ts_window=None, active_slot=None, pool_state={"stocks": None},
    )
    assert result.attrs == panel.attrs
    labels = pd.Series(0.01, index=result.index, name="y")
    labels.attrs = {"market_databases": [{"db_id": "y", "market_domain": "cn_equity"}]}
    with pytest.raises(ValueError, match="multiple market databases"):
        bind_synthesis_panel(synth, result, {"slot_id": "jq_ashare_local"}, {}, labels=labels)


@pytest.mark.parametrize("backfill_db", ["x", "y"])
def test_nere2129_b1_backfill_preserves_and_guards_market_metadata(backfill_db):
    """B1: _backfill_weighted_sum_ts merges compatible sources/calendars and rejects mixed DBs."""
    from utils.trading_calendar import TradingCalendar
    from factor_synthesis.orchestration.rolling_runner import _backfill_weighted_sum_ts

    all_days = pd.bdate_range("2025-01-02", periods=6)
    cal = TradingCalendar(all_days, str(all_days[0].date()), str(all_days[-1].date()), "SYN")
    frame = pd.DataFrame({"f": [4.0, 5.0, 6.0]}, index=pd.MultiIndex.from_product([all_days[3:], ["A"]], names=["date", "stock_code"]))
    frame.attrs = {"market_databases": [{"db_id": "x", "market_domain": "cn_equity"}], "_ts_trading_dates": tuple(d.isoformat() for d in all_days[3:])}
    backfill = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, index=pd.MultiIndex.from_product([all_days, ["A"]], names=["date", "stock_code"]))
    backfill.attrs = {"market_databases": [{"db_id": backfill_db, "market_domain": "cn_equity"}], "_ts_trading_dates": tuple(d.isoformat() for d in all_days)}
    slot = SimpleNamespace(calendar=cal, db_identity={"db_id": "x", "market_domain": "cn_equity"})
    synth = SimpleNamespace(config={"stock_pool": {}}, logger=logging.getLogger(__name__), load_factor_data=lambda *a, **k: backfill, _apply_dynamic_stock_pool_filter=lambda df, **k: df)
    kwargs = dict(
        synthesis_config={"weights": {"f": 1.0}}, all_factor_names=["f"], all_pool_stocks={"A"}, active_slot=slot,
        start_date=str(all_days[3].date()), end_date=str(all_days[-1].date()), data_start_date=str(all_days[3].date()),
        ws_ts_window=3, market_factor_inputs=None, panel_date_alignment=None,
    )
    if backfill_db != "x":
        with pytest.raises(ValueError, match="multiple market databases"):
            _backfill_weighted_sum_ts(synth, frame, **kwargs)
    else:
        out = _backfill_weighted_sum_ts(synth, frame, **kwargs)
        assert out.attrs["market_databases"] == [{"db_id": "x", "market_domain": "cn_equity"}]
        assert out.attrs["_ts_trading_dates"] == tuple(d.isoformat() for d in all_days)


def test_lasso_preserves_unconfirmed_raw_axis():
    """B2: _preprocess_lasso_panel preserves _ts_raw_dates unconfirmed semantics across gaps."""
    from factor_synthesis.pipeline.lasso_method import _preprocess_lasso_panel
    from utils.strategy_kernel import time_series_standardize_at_asof

    days = pd.bdate_range("2025-01-02", periods=8)
    idx = pd.MultiIndex.from_product([days[[0, 1, 7]], ["A"]], names=["date", "stock_code"])
    hist = pd.DataFrame({"f": [1.0, 2.0, 3.0]}, index=idx)
    hist.attrs["_ts_raw_dates"] = tuple(d.isoformat() for d in days)
    cfg = {"ALL": "time_series_zscore", "_ts_window": 2, "_ts_min_periods": 2, "_ts_max_staleness": 2}
    current = hist.iloc[-1:]
    expected = time_series_standardize_at_asof(
        current["f"].droplevel("date"), "f", "time_series_zscore", methods=cfg, history=hist, asof=days[-1],
    )
    assert pd.isna(expected.iloc[0])
    assert pd.isna(_preprocess_lasso_panel(current, ["f"], cfg, True, hist).iloc[0, 0])


def test_prefix_output_attrs_do_not_inherit_future_history_axis():
    """B3 (C1): Output attrs keep legal history prefix and clip _ts_trading_dates / _ts_session_map at as-of."""
    days = pd.bdate_range("2025-01-02", periods=5)
    idx = pd.MultiIndex.from_product([days, ["A"]], names=["date", "stock_code"])
    history = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
    history.attrs["_ts_trading_dates"] = tuple(d.isoformat() for d in days)
    history.attrs["_ts_session_map"] = {d.isoformat(): str(d.date()) for d in days}
    frame = history.iloc[1:3].copy()
    frame.attrs["_ts_trading_dates"] = tuple(d.isoformat() for d in days[:3])
    cfg = {"ALL": "time_series_zscore", "_ts_window": 2, "_ts_min_periods": 2}
    synth = SimpleNamespace(logger=logging.getLogger(__name__))
    out = preprocess_synthesis_features(synth, frame, cfg, history=history)
    assert out.attrs["_ts_trading_dates"] == tuple(d.isoformat() for d in days[:3])
    assert max(map(pd.Timestamp, out.attrs["_ts_trading_dates"])) == days[2]
    assert set(out.attrs["_ts_session_map"].keys()) == {d.isoformat() for d in days[:3]}
    assert frame.attrs["_ts_trading_dates"] == tuple(d.isoformat() for d in days[:3])


@pytest.mark.parametrize("mode", ["zscore", "raw_zscore", "winsorize_zscore", "binning", "rank", "rank_zscore", "gauss_rank", "time_series_zscore", "time_series_rank"])
@pytest.mark.parametrize("future_fill", [1e7, -1e7, np.nan])
def test_nere2130_c1_all_modes_prefix_invariance_and_future_perturbation(mode, future_fill):
    """C1 (I1): Truncation and extreme future perturbations never alter t <= T1 across all modes."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing

    days = pd.bdate_range("2025-01-02", periods=24)
    full = _make_nere2129_panel(days, [f"{i:06d}.XSHE" for i in range(1, 6)], ["f1", "f2"], seed=31)
    t1 = days[13]
    trunc = full.loc[full.index.get_level_values("date") <= t1].copy()
    trunc.attrs = {**full.attrs, "_ts_trading_dates": tuple(d.isoformat() for d in days[:14])}
    perturbed = full.copy()
    perturbed.loc[perturbed.index.get_level_values("date") > t1, :] = future_fill
    cfg = {"ALL": mode, "_ts_window": 4, "_ts_min_periods": 2}
    stub = SimpleNamespace(logger=logging.getLogger(__name__), _apply_feature_preprocessing=lambda frame, c: apply_feature_preprocessing(frame, c, logging.getLogger(__name__)))
    out_full = preprocess_synthesis_features(stub, full, cfg, history=full)
    out_trunc = preprocess_synthesis_features(stub, trunc, cfg, history=trunc)
    out_pert = preprocess_synthesis_features(stub, perturbed, cfg, history=perturbed)
    mask_le = out_full.index.get_level_values("date") <= t1
    np.testing.assert_allclose(out_trunc.to_numpy(), out_full.loc[mask_le].to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(out_trunc.to_numpy(), out_pert.loc[mask_le].to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)


def test_nere2130_c2_purged_rolling_train_oos_isolation():
    """C2 (I1): Purged train/OOS split keeps train outputs invariant to extreme OOS perturbations."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline.preprocessing import residualize_target_by_factor

    days = pd.bdate_range("2025-01-02", periods=24)
    full = _make_nere2129_panel(days, [f"{i:06d}.XSHE" for i in range(1, 13)], ["f1", "f2", "f3", "f4"], seed=47)
    labels = pd.Series(np.linspace(-0.05, 0.05, len(full)), index=full.index, name="y")
    train_end, oos_start = days[11], days[16]  # 4-day purge gap [12..15]
    d_idx = full.index.get_level_values("date")
    train_df, oos_df, train_y = full.loc[d_idx <= train_end], full.loc[d_idx >= oos_start], labels.loc[d_idx <= train_end]
    cfg = {"f1": "zscore", "f2": "binning", "f3": "rank_zscore", "f4": "time_series_zscore", "_ts_window": 4, "_ts_min_periods": 2}
    stub = SimpleNamespace(logger=logging.getLogger(__name__), _apply_feature_preprocessing=lambda frame, c: apply_feature_preprocessing(frame, c, logging.getLogger(__name__)))
    train_x_ref = preprocess_synthesis_features(stub, train_df, cfg, history=train_df)
    train_y_ref = apply_target_cs_preprocessing(train_y, cs_demean=True, cs_standardize=True)
    train_res_ref = residualize_target_by_factor(train_y, train_df["f1"], min_samples=10)

    full_pert = full.copy()
    full_pert.loc[d_idx >= oos_start, :] = full_pert.loc[d_idx >= oos_start, :] * 1000.0 + 1e7
    labels_pert = labels.copy()
    labels_pert.loc[d_idx >= oos_start] = 1e7

    np.testing.assert_allclose(preprocess_synthesis_features(stub, train_df, cfg, history=full_pert).to_numpy(), train_x_ref.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)
    oos_t0 = oos_start + pd.offsets.BDay(2)
    oos_sub = oos_df.loc[oos_df.index.get_level_values("date") <= oos_t0]
    oos_full_out = preprocess_synthesis_features(stub, oos_df, cfg, history=full.loc[d_idx <= oos_df.index.get_level_values("date").max()])
    oos_sub_out = preprocess_synthesis_features(stub, oos_sub, cfg, history=full.loc[d_idx <= oos_t0])
    np.testing.assert_allclose(oos_sub_out.to_numpy(), oos_full_out.loc[oos_sub.index].to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(residualize_target_by_factor(labels_pert, full_pert["f1"], min_samples=10).loc[train_y.index].to_numpy(), train_res_ref.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(apply_target_cs_preprocessing(labels_pert, cs_demean=True, cs_standardize=True).loc[train_y.index].to_numpy(), train_y_ref.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)


def test_residualize_small_cross_section_inf_baseline():
    """B6 (C3/C4): Inactive residualization branches demean target without inf*0 contamination and match OLS oracle."""
    from factor_synthesis.pipeline.preprocessing import residualize_target_by_factor

    idx = pd.MultiIndex.from_product([[pd.Timestamp("2025-01-02")], ["A", "B"]], names=["date", "stock_code"])
    np.testing.assert_allclose(residualize_target_by_factor(pd.Series([1.0, 3.0], index=idx), pd.Series([np.inf, 2.0], index=idx)), [-1.0, 1.0], atol=1e-10, rtol=1e-9)
    days = pd.bdate_range("2025-01-02", periods=2)
    idx2 = pd.MultiIndex.from_arrays([[days[0]] * 5 + [days[1]] * 16, list(range(5)) + list(range(16))], names=["date", "stock_code"])
    y2 = pd.Series([1e16, 1.0, -1e16, 1.0, 0.0] + list(np.linspace(-1.0, 1.0, 16)), index=idx2)
    x2 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] + list(np.arange(16, dtype=float)), index=idx2)
    res_all = residualize_target_by_factor(y2, x2, min_samples=10)
    np.testing.assert_allclose(res_all.loc[days[0]], residualize_target_by_factor(y2.loc[[days[0]]], x2.loc[[days[0]]], min_samples=10), atol=1e-10, rtol=1e-9)
    xd, yd = x2.loc[days[1]].to_numpy(), y2.loc[days[1]].to_numpy()
    cx, cy = xd - xd.mean(), yd - yd.mean()
    np.testing.assert_allclose(res_all.loc[days[1]], cy - (np.sum(cx * cy) / np.sum(cx * cx)) * cx, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize(
    ("top_pct", "bottom_pct", "valid"),
    [
        (0.6, 0.5, False),
        (0.8, 0.3, False),
        (0.5, 0.5, True),
        (0.2, 0.2, True),
    ],
)
def test_nere3288_quantile_weight_sum_bounds_schema_and_runtime(top_pct, bottom_pct, valid):
    """NERE-3288 C5: Schema and runtime both reject top_pct + bottom_pct > 1.0 while allowing == 1.0."""
    from pydantic import ValidationError
    from factor_synthesis.pipeline.sample_weighting import _quantile_weights
    from utils.config.schemas.synthesis import _SampleWeightConfig

    schema_payload = {
        "top_pct": top_pct,
        "bottom_pct": bottom_pct,
        "top_weight": 5.0,
        "mid_weight": 1.0,
        "bottom_weight": 0.5,
    }
    singleton_idx = pd.MultiIndex.from_arrays(
        [pd.to_datetime(["2026-01-02", "2026-01-05"]), ["A", "B"]],
        names=["date", "stock_code"],
    )
    panel_idx = pd.MultiIndex.from_product([[pd.Timestamp("2026-01-02")], ["A", "B", "C", "D"]])
    y4 = np.array([1.0, 2.0, 3.0, 4.0])

    if not valid:
        with pytest.raises(ValidationError, match="top_pct"):
            _SampleWeightConfig.model_validate(schema_payload)
        for cross_sectional in (True, False):
            cfg = {
                "sample_weight_method": "quantile",
                "sample_weight_config": {
                    "top_pct": top_pct,
                    "bottom_pct": bottom_pct,
                    "cross_sectional": cross_sectional,
                },
            }
            with pytest.raises(ValueError, match="top_pct"):
                compute_return_based_weights(np.array([0.1, -0.2]), singleton_idx, cfg)
        with pytest.raises(ValueError, match="top_pct"):
            _quantile_weights(y4, {"top_pct": top_pct, "bottom_pct": bottom_pct})
    else:
        parsed = _SampleWeightConfig.model_validate(schema_payload)
        assert parsed.top_pct + parsed.bottom_pct <= 1.0
        w_direct = _quantile_weights(y4, {"top_pct": top_pct, "bottom_pct": bottom_pct})
        assert np.all(np.isfinite(w_direct)) and len(w_direct) == 4
        if top_pct == 0.5 and bottom_pct == 0.5:
            np.testing.assert_array_equal(w_direct, np.array([0.5, 0.5, 5.0, 5.0]))
        w_full = compute_return_based_weights(
            y4,
            panel_idx,
            {"sample_weight_method": "quantile", "sample_weight_config": {"top_pct": top_pct, "bottom_pct": bottom_pct}},
        )
        assert w_full is not None and np.all(np.isfinite(w_full))


@pytest.fixture
def lgb_fold():
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing

    days, panel, labels, cal, *_ = _make_nere2129_panel_and_labels(16, factors=["price", "volume"])
    x = np.tile(np.arange(12), len(days))
    panel["price"] = 100.0 + x
    panel["volume"] = 1000.0 + (x * 5) % 12
    labels[:] = (x - 5.5) / 100
    # Twelve outer dates, validation starts at day 9. Days 2 and 8 both exit at 9.
    labels.attrs["label_exit_dates"][str(days[2].date())] = str(days[9].date())
    synth = SimpleNamespace(
        config={"rolling_window": {"predict_window_days": 10, "min_train_samples": 20}},
        logger=logging.getLogger(__name__), trading_calendar=cal,
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )
    cfg = dict(
        objective="regression_l1", lgb_validation_fraction=.25, target_cs_demean=False,
        lgb_n_estimators=6, lgb_min_child_samples=2, lgb_n_jobs=1,
        lgb_enable_param_search=False, lgb_early_stopping_rounds=0,
        distribution_prefilter={"enabled": True, "skew_event_threshold": .5},
    )
    return synth, days, panel, labels, cfg


@pytest.mark.parametrize("seed", range(20))
def test_lgb_fold_validation_invariance(lgb_fold, seed, monkeypatch):
    from factor_synthesis.pipeline import lightgbm_method as lgb

    synth, days, panel, labels, cfg = lgb_fold
    cfg.update(target_winsorize=bool(seed % 2), target_winsorize_lower=.2, target_winsorize_upper=.8)
    fitted = []
    fit = lgb.QlibLGBWrapper.fit

    def record(model, dataset, **kwargs):
        fitted.append(dataset.prepare("train", col_set=["feature", "label"]).copy())
        return fit(model, dataset, **kwargs)

    monkeypatch.setattr(lgb.QlibLGBWrapper, "fit", record)
    args = str(days[0].date()), str(days[12].date()), cfg
    baseline, reference = lgb.run_lightgbm_synthesis(synth, panel, labels.loc[:days[11]], *args)
    assert len(baseline) == 36 and baseline.nunique() > 1
    assert reference["feature_names"] == ["price", "volume"]
    rng = np.random.default_rng(seed)
    # Absent for one validation day, then re-enter with an extreme cross-section.
    panel.loc[days[9], "price"] = np.nan
    panel.loc[days[10], "price"] = rng.permutation(12).astype(float)
    panel.loc[days[9:12], "volume"] = np.tile([1e8] + [1.] * 11, 3)
    labels.loc[days[9:12]] = rng.normal(size=36) * 1e6
    if seed % 4 >= 2:
        labels.loc[days[10]] = np.nan
    scores, info = lgb.run_lightgbm_synthesis(synth, panel, labels, *args)
    assert info["feature_names"] == reference["feature_names"]
    assert info["preprocess_config"] == reference["preprocess_config"]
    assert info["preprocess_config"]["volume"] == "rank_zscore"
    pd.testing.assert_frame_equal(fitted[1], fitted[0], check_exact=True)
    train = labels.loc[days[[0, 1, 3, 4, 5, 6, 7]]]
    expected = train.clip(*np.quantile(train, [.2, .8])) if seed % 2 else train
    np.testing.assert_array_equal(fitted[1]["label"]["LABEL0"], expected)
    pd.testing.assert_series_equal(scores, baseline, check_exact=True)


@pytest.mark.parametrize("method", ["pre_selection", "barra_preselection", "hierarchical_clustering"])
def test_lgb_fold_exit_and_scale(lgb_fold, method, tmp_path, monkeypatch):
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis
    from factor_synthesis.preselection.barra_grouped_strategy import BarraGroupedPreSelector
    from factor_synthesis.preselection.hierarchical_clustering_strategy import HierarchicalClusteringStrategy
    from factor_synthesis.preselection.ic_ir_strategy import ICIRPreSelectionStrategy

    synth, days, panel, labels, cfg = lgb_fold
    if method == "barra_preselection":
        import json

        path = tmp_path / "groups.json"
        strategy = dict(method="ic_ir", min_abs_ic=.9, top_n_per_group=1)
        path.write_text(json.dumps({
            "groups": {"g": {"factors": ["price", "volume"], "strategy": strategy}},
            "cross_group_settings": {"min_total_factors": 1},
        }), encoding="utf-8")
        cfg[method] = dict(enabled=True, config_path=str(path))
        selector = BarraGroupedPreSelector
    elif method == "hierarchical_clustering":
        # Require real clustering instead of the small-universe fallback.
        for offset in range(1, 9):
            panel[f"shift{offset}"] = np.roll(panel["price"], offset)
        cfg[method] = dict(enabled=True, selection_metric="ic", n_clusters=1, strict_no_fallback=True,
                           min_metric_threshold=0., parallel={"enabled": False})
        selector = HierarchicalClusteringStrategy
    else:
        cfg[method] = dict(enabled=True, strategy="ic_ir", metrics={"min_abs_ic": .9})
        selector = ICIRPreSelectionStrategy

    labels.loc[days[[2, 8]]] *= -1
    train = labels.loc[days[[0, 1, 3, 4, 5, 6, 7]]]
    select = selector.select
    observed = []

    def verify(self, X, y):
        pd.testing.assert_index_equal(X.index, train.index)
        pd.testing.assert_series_equal(y, train, check_exact=True)
        observed.append(X)
        return select(self, X, y)

    monkeypatch.setattr(selector, "select", verify)
    args = str(days[0].date()), str(days[12].date()), cfg
    baseline, info = run_lightgbm_synthesis(synth, panel, labels, *args)
    assert info["feature_names"] == ["price"] and baseline.nunique() > 1
    panel["price"] *= 8
    panel["volume"] /= 8
    labels.loc[days[9:12]] *= -1e6
    scores, info = run_lightgbm_synthesis(synth, panel, labels, *args)
    assert info["feature_names"] == ["price"]
    pd.testing.assert_frame_equal(observed[0], observed[1], check_exact=True)
    pd.testing.assert_series_equal(scores, baseline, check_exact=True)


def test_lgb_fold_missing_threshold(lgb_fold):
    from factor_synthesis.pipeline.lasso_method import InsufficientSurvivingFactorsError
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    synth, days, panel, labels, cfg = lgb_fold
    panel.iloc[:5, 1] = np.nan  # 5/84 exceeds 5%, but 5/144 would pass.
    panel.loc[days[[2, 8]], "price"] = np.nan
    args = synth, panel, labels, str(days[0].date()), str(days[12].date()), cfg
    scores, info = run_lightgbm_synthesis(*args)
    assert scores.nunique() > 1 and info["feature_names"] == ["price"]
    audit = info["training_window_audit"]
    assert audit["inner_train_missing_rate_by_factor"] == {"price": 0., "volume": 5 / 84}
    assert audit["missing_rate_by_factor"] == {"price": 24 / 144, "volume": 5 / 144}
    assert audit["removed_factors"] == ["volume"]
    cfg["data_quality"] = {"min_surviving_factor_ratio": 1.}
    with pytest.raises(InsufficientSurvivingFactorsError) as exc:
        run_lightgbm_synthesis(*args)
    assert exc.value.audit["removed_factors"] == ["volume"]


def test_lgb_fold_single_day_blend_cannot_train(lgb_fold):
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    synth, days, panel, labels, cfg = lgb_fold
    synth.config["rolling_window"]["min_train_samples"] = 4
    cfg.update(blend_weights={"price": 1.}, blend_with_original_ratio=.5)
    with pytest.raises(LabelIsolationError, match="insufficient dates"):
        run_lightgbm_synthesis(synth, panel, labels.loc[:days[0]], str(days[0].date()), str(days[1].date()), cfg)


@pytest.mark.parametrize("winsorize", [False, True])
@pytest.mark.parametrize("missing_day", [9, 11])
def test_lgb_fold_omitted_validation_date(lgb_fold, missing_day, winsorize):
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    synth, days, panel, labels, cfg = lgb_fold
    cfg["target_winsorize"] = winsorize
    panel.loc[days[7], "price"] = np.nan
    nan_labels = labels.copy()
    nan_labels.loc[days[missing_day]] = np.nan
    omitted = nan_labels.dropna()
    args = str(days[0].date()), str(days[12].date()), cfg
    expected, reference = run_lightgbm_synthesis(synth, panel, nan_labels, *args)
    actual, info = run_lightgbm_synthesis(synth, panel, omitted, *args)
    assert len(actual) == 36 and actual.nunique() > 1
    assert reference["training_window_audit"] == info["training_window_audit"]
    assert reference["feature_names"] == info["feature_names"] == ["volume"]
    pd.testing.assert_series_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("minimum, expected", [(84, 36), (85, 0), (140, 0)])
def test_lgb_min_samples_independent_of_validation(lgb_fold, minimum, expected):
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    synth, days, panel, labels, cfg = lgb_fold
    synth.config["rolling_window"]["min_train_samples"] = minimum
    args = str(days[0].date()), str(days[12].date()), cfg
    before, _ = run_lightgbm_synthesis(synth, panel, labels, *args)
    panel.loc[days[9], "price"] = np.nan
    after, _ = run_lightgbm_synthesis(synth, panel, labels, *args)
    assert len(before) == expected
    pd.testing.assert_series_equal(after, before, check_exact=True)


@pytest.mark.parametrize("minimum", [13, 20])
def test_lgb_skips_insufficient_samples_before_inner_split(lgb_fold, minimum):
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    synth, days, panel, labels, cfg = lgb_fold
    synth.config["rolling_window"]["min_train_samples"] = minimum
    scores, info = run_lightgbm_synthesis(
        synth, panel, labels.loc[:days[0]],
        str(days[0].date()), str(days[1].date()), cfg,
    )
    assert scores.empty and info == {}


@pytest.mark.parametrize("cleaning", ["feature", "ranking"])
def test_lgb_min_samples_after_training_row_cleanup(lgb_fold, cleaning):
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis

    synth, days, panel, labels, cfg = lgb_fold
    synth.config["rolling_window"]["min_train_samples"] = 84
    if cleaning == "feature":
        panel.iloc[0, 0] = np.nan
        cfg["distribution_prefilter"]["enabled"] = False
    else:
        cfg.update(objective="lambdarank", label_type="binning")
        labels.loc[days[0]] = 0.
    scores, info = run_lightgbm_synthesis(
        synth, panel, labels, str(days[0].date()), str(days[12].date()), cfg,
    )
    assert scores.empty and info == {}


if __name__ == '__main__':
    unittest.main()


@pytest.mark.parametrize("backend", ["ranker", "native"] + (["qlib"] if find_spec("qlib") else []))
def test_fold_weights_reach_booster(backend, monkeypatch, tmp_path, request):
    """Compare actual LightGBM training datasets to a keyed, per-day oracle."""
    import lightgbm
    from factor_synthesis.qlib_adapter import qlib_lgb_model as lgb
    from factor_synthesis.qlib_adapter.data_converter import FactorPilotDataset

    if backend == "qlib":
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "tracking"))
        from qlib.workflow import R
        request.addfinalizer(lambda: R.end_exp())
    else:
        monkeypatch.setattr(lgb, "QLIB_LGB_AVAILABLE", False)

    dates = pd.date_range("2025-01-06", periods=8)
    keys = pd.MultiIndex.from_product([dates, list("ABCDEFGHIJ")], names=["datetime", "instrument"])
    features = pd.DataFrame({"x": np.arange(len(keys), dtype=float)}, index=keys)
    raw = pd.Series((features.x % 10) ** 2 / 1000, index=keys)
    raw.loc[[dates[2]]] *= -1
    ranks = raw.groupby(level=0).rank(pct=True).mul(4.99).astype(int)
    raw = raw.drop((dates[1], "J"))
    # The second date has only nine valid returns. J re-enters on the third.
    expected = pd.Series(0., index=keys[:40])
    for day in dates[:4]:
        ret = raw.loc[[day]]
        ic = np.corrcoef(features.loc[ret.index, "x"], ret)[0, 1] if len(ret) >= 10 else 0
        w = ret.clip(lower=0) + .01
        expected.loc[ret.index] = w / w.mean() * (1 + 10 * max(ic, 0)) * 2 ** (-(dates[3] - day).days / 2)
    expected /= expected.mean()

    seen = []
    init = lightgbm.Dataset.__init__

    def capture(self, data, *args, **kwargs):
        init(self, data, *args, **kwargs)
        if self.weight is not None:
            rows = np.asarray(data)[:, 0].astype(int)
            seen.append(pd.Series(np.asarray(self.weight).copy(), index=keys[rows]).sort_index())

    monkeypatch.setattr(lightgbm.Dataset, "__init__", capture)
    cfg = dict(_label_exit_dates=dict(zip(dates[:5], dates[1:6])),
               lgb_n_jobs=1, lgb_n_estimators=4, lgb_min_child_samples=2,
               sample_weight_ic_based=True, sample_weight_half_life=2,
               sample_weight_method="return_magnitude")
    if backend == "ranker":
        cfg.update(frequency="1d", objective="lambdarank", lgb_enable_param_search=True, lgb_search_n_candidates=1,
                   lgb_param_search_metric="topk_return", lgb_param_search_top_k=1)
    for n in (6, 8):
        frame = features.iloc[:10*n].sample(frac=1, random_state=n)
        data = FactorPilotDataset(frame, ranks.to_frame("label"), {
            "train": (dates[0], dates[4]), "valid": (dates[5], dates[n-1]),
        })
        data.raw_returns = raw.reindex(frame.index[::-1]).copy()
        if n == 8:
            data.raw_returns.loc[data.raw_returns.index.get_level_values(0) >= dates[4]] = 1e6
        model = lgb.QlibLGBWrapper(cfg)
        model.fit(data)
        if backend == "qlib":
            assert model.qlib_model.model.num_trees() > 0
        assert len(seen) == (2 if backend == "ranker" else 1)
        for weights in seen:
            pd.testing.assert_series_equal(weights, expected, atol=1e-9, rtol=1e-7)
        seen.clear()


def test_ic_and_tied_zero_weights_by_key():
    from factor_synthesis.pipeline.sample_weighting import training_weights

    dates = pd.date_range("2025-01-06", periods=3)
    index = pd.MultiIndex.from_product([dates, range(10)], names=["datetime", "instrument"])
    x = np.tile(np.arange(10.), 3)
    frame = pd.DataFrame({"signal": x, "constant": 1.}, index=index)
    raw = pd.Series(np.r_[x[:10], -x[:10], x[:10]], index=index)
    raw.iloc[19] = np.nan
    ic = np.repeat([11., 1., 11.], 10)
    ic[19] = 0.
    cfg = dict(sample_weight_ic_based=True)
    for seed in range(20):
        shuffled = frame.sample(frac=1, random_state=seed)
        weights = training_weights(shuffled, raw.iloc[::-1], cfg, logging.getLogger())
        actual = pd.Series(weights, index=shuffled.index).sort_index()
        np.testing.assert_allclose(actual, ic / ic.mean(), rtol=1e-12)

    tied = pd.Series([-.1, -.1, .01, .02], index=index[:4])
    cfg.update(sample_weight_method="quantile", sample_weight_half_life=2,
               sample_weight_config={"bottom_weight": 0., "mid_weight": 0.})
    weights = training_weights(frame.iloc[:4], tied, cfg, logging.getLogger())
    np.testing.assert_array_equal(weights, [0., 0., 0., 4.])
    with pytest.raises(ValueError, match="all zero"):
        training_weights(frame.iloc[:4], tied * 0, cfg, logging.getLogger())
