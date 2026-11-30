# -*- coding: utf-8 -*-
"""
Test preprocessing utilities that use Qlib processors.
"""

import logging
import os
import sys
import tempfile
import unittest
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
def test_legal_zero_weights_are_not_replaced(method, config):
    index = pd.MultiIndex.from_product([[pd.Timestamp("2026-01-02")], ["A", "B", "C"]])
    with np.errstate(invalid="ignore"):
        weights = compute_return_based_weights(
            np.array([-0.2, 0.0, 0.2]), index,
            {"sample_weight_method": method, "sample_weight_config": config},
        )
    np.testing.assert_array_equal(weights, np.zeros(3))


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


if __name__ == '__main__':
    unittest.main()

