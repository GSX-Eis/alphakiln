# -*- coding: utf-8 -*-
"""
Test suite for Qlib Data Handler integration.

Validates that:
1. Qlib processors produce the same output as manual Pandas preprocessing
2. Bin conversion creates valid Qlib data
3. Forward returns match current calculate_forward_returns logic
4. Sample weights are computed correctly
5. Post-processing blending matches current implementation
"""

import os
import sys
import tempfile
import unittest
from typing import Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from factor_synthesis.qlib_adapter.processors import (
    PerFactorPreprocessor,
    TargetCSProcessor,
    SampleWeightProcessor,
)


def create_test_data(n_dates: int = 50, n_stocks: int = 100, n_factors: int = 3) -> pd.DataFrame:
    """Create synthetic test data for validation."""
    np.random.seed(42)
    
    dates = pd.date_range('2023-01-01', periods=n_dates, freq='D')
    stocks = [f"SH60000{i:02d}" for i in range(n_stocks)]
    
    index = pd.MultiIndex.from_product(
        [dates, stocks], 
        names=['datetime', 'instrument']
    )
    
    data = {}
    for i in range(n_factors):
        data[f'Factor{i+1}'] = np.random.randn(len(index))
    
    # Add some NaN values
    df = pd.DataFrame(data, index=index)
    mask = np.random.random(df.shape) < 0.05
    df = df.mask(mask)
    
    return df




class TestPerFactorPreprocessor(unittest.TestCase):
    """Test per-factor preprocessing with different modes."""
    
    def test_zscore_mode(self):
        """Test Z-score preprocessing."""
        df = create_test_data(n_dates=10, n_stocks=100, n_factors=2)
        
        processor = PerFactorPreprocessor({"ALL": "raw_zscore"})
        result = processor(df)
        
        # Each date should have mean ~0 and std ~1
        for date in result.index.get_level_values('datetime').unique():
            for col in result.columns:
                date_vals = result.xs(date, level='datetime')[col].dropna()
                if len(date_vals) > 5:
                    self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
                    self.assertAlmostEqual(date_vals.std(), 1, delta=0.1)
    
    def test_rank_mode(self):
        """Test rank preprocessing."""
        df = create_test_data(n_dates=5, n_stocks=50, n_factors=1)
        
        processor = PerFactorPreprocessor({"ALL": "rank"})
        result = processor(df)
        
        # Ranks should be in [0, 1]
        self.assertTrue((result.dropna() >= 0).all().all())
        self.assertTrue((result.dropna() <= 1).all().all())
    
    def test_rank_zscore_mode(self):
        """Test rank then Z-score preprocessing."""
        df = create_test_data(n_dates=10, n_stocks=100, n_factors=1)
        
        processor = PerFactorPreprocessor({"ALL": "rank_zscore"})
        result = processor(df)
        
        # Check standardization
        for date in result.index.get_level_values('datetime').unique():
            date_vals = result.xs(date, level='datetime')['Factor1'].dropna()
            if len(date_vals) > 5:
                self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
    
    def test_per_factor_override(self):
        """Test per-factor preprocessing override."""
        df = create_test_data(n_dates=5, n_stocks=50, n_factors=2)
        
        config = {
            "ALL": "raw_zscore",
            "Factor1": "rank"  # Override for Factor1
        }
        
        processor = PerFactorPreprocessor(config)
        result = processor(df)
        
        # Factor1 should be ranked (in [0, 1])
        self.assertTrue((result['Factor1'].dropna() >= 0).all())
        self.assertTrue((result['Factor1'].dropna() <= 1).all())
        
        # Factor2 should be z-scored (mean ~0)
        for date in result.index.get_level_values('datetime').unique():
            date_vals = result.xs(date, level='datetime')['Factor2'].dropna()
            if len(date_vals) > 5:
                self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)


class TestTargetCSProcessor(unittest.TestCase):
    """Test target cross-sectional preprocessing."""
    
    def setUp(self):
        """Create test target data."""
        self.df = create_test_data(n_dates=20, n_stocks=100, n_factors=1)
        self.df.columns = ['LABEL0']
    
    def test_demean(self):
        """Test cross-sectional demean."""
        processor = TargetCSProcessor(cs_demean=True, cs_rank=False, cs_standardize=False)
        result = processor(self.df)
        
        # Each date should have mean ~0
        for date in result.index.get_level_values('datetime').unique():
            date_vals = result.xs(date, level='datetime')['LABEL0'].dropna()
            if len(date_vals) > 5:
                self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
    
    def test_rank(self):
        """Test cross-sectional rank then demean."""
        processor = TargetCSProcessor(cs_demean=True, cs_rank=True, cs_standardize=False)
        result = processor(self.df)
        
        # Each date should have mean ~0
        for date in result.index.get_level_values('datetime').unique():
            date_vals = result.xs(date, level='datetime')['LABEL0'].dropna()
            if len(date_vals) > 5:
                self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
    
    def test_standardize(self):
        """Test cross-sectional standardization."""
        processor = TargetCSProcessor(cs_demean=True, cs_rank=False, cs_standardize=True)
        result = processor(self.df)
        
        # Each date should have mean ~0 and std ~1
        for date in result.index.get_level_values('datetime').unique():
            date_vals = result.xs(date, level='datetime')['LABEL0'].dropna()
            if len(date_vals) > 5:
                self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)
                self.assertAlmostEqual(date_vals.std(), 1, delta=0.1)


class TestSampleWeightProcessor(unittest.TestCase):
    """Test sample weight computation."""
    
    def test_no_decay(self):
        """Test with no decay (decay=1.0)."""
        df = create_test_data(n_dates=30, n_stocks=10, n_factors=1)
        
        processor = SampleWeightProcessor(weight_decay=1.0, half_life=0.0)
        result = processor(df)
        
        # DataFrame should be unchanged
        pd.testing.assert_frame_equal(result, df)
        
        # Weights should all be 1.0
        weights = processor.get_sample_weights()
        np.testing.assert_array_almost_equal(weights, np.ones(len(df)))
    
    def test_exponential_decay(self):
        """Test exponential decay."""
        df = create_test_data(n_dates=30, n_stocks=10, n_factors=1)
        
        processor = SampleWeightProcessor(weight_decay=0.99, half_life=0.0)
        result = processor(df)
        
        weights = processor.get_sample_weights()
        
        # Weights should be non-negative
        self.assertTrue((weights >= 0).all())
        
        # More recent dates should have higher weights
        dates = df.index.get_level_values('datetime')
        max_date = dates.max()
        recent_mask = dates == max_date
        old_mask = dates == dates.min()
        
        self.assertTrue(weights[recent_mask].mean() > weights[old_mask].mean())
    
    def test_half_life_decay(self):
        """Test half-life decay."""
        df = create_test_data(n_dates=60, n_stocks=10, n_factors=1)
        
        half_life = 30  # 30 days
        processor = SampleWeightProcessor(weight_decay=1.0, half_life=half_life)
        result = processor(df)
        
        weights = processor.get_sample_weights()
        
        # Weights should be non-negative
        self.assertTrue((weights >= 0).all())
        
        # Weight at half_life days ago should be ~half of weight at max_date
        dates = df.index.get_level_values('datetime')
        max_date = dates.max()
        
        # Find weight ratio between max_date and max_date - half_life
        recent_weight = weights[dates == max_date].mean()
        target_date = max_date - pd.Timedelta(days=half_life)
        half_weights = weights[dates.date == target_date.date()]
        
        if len(half_weights) > 0:
            half_weight = half_weights.mean()
            # Ratio should be ~0.5 (with some normalization variance)
            ratio = half_weight / recent_weight
            self.assertAlmostEqual(ratio, 0.5, delta=0.1)








class TestProcessorIntegration(unittest.TestCase):
    """Integration tests for processor pipeline."""
    
    def test_full_pipeline(self):
        """Test full preprocessing pipeline."""
        df = create_test_data(n_dates=30, n_stocks=100, n_factors=3)
        
        # 1. Prepare the filled fixture for the remaining processors.
        df = df.groupby(level="instrument").ffill(limit=30)
        
        # 2. Feature preprocessing
        preprocess_config = {"ALL": "gauss_rank", "Factor1": "raw_zscore"}
        feature_processor = PerFactorPreprocessor(preprocess_config)
        df = feature_processor(df)
        
        # 3. Sample weights
        weight_processor = SampleWeightProcessor(weight_decay=0.995)
        df = weight_processor(df)
        weights = weight_processor.get_sample_weights()
        
        # Verify output shapes
        self.assertEqual(len(weights), len(df))
        
        # Verify Factor1 is z-scored
        for date in df.index.get_level_values('datetime').unique():
            date_vals = df.xs(date, level='datetime')['Factor1'].dropna()
            if len(date_vals) > 5:
                self.assertAlmostEqual(date_vals.mean(), 0, delta=1e-10)


class TestComparisonWithManual(unittest.TestCase):
    """Compare Qlib processors output with manual implementation."""
    
    def test_zscore_matches_manual(self):
        """Verify Z-score matches manual implementation."""
        df = create_test_data(n_dates=20, n_stocks=100, n_factors=1)
        
        # Manual implementation (from run_factor_synthesis.py)
        def manual_zscore(group):
            m, s = group.mean(), group.std()
            if s > 1e-8:
                return (group - m) / s
            return group - m
        
        expected = df['Factor1'].groupby(level='datetime').transform(manual_zscore)
        
        # Qlib processor
        processor = PerFactorPreprocessor({"ALL": "raw_zscore"})
        result = processor(df)['Factor1']
        
        # Compare
        np.testing.assert_array_almost_equal(
            result.dropna().values,
            expected.dropna().values,
            decimal=10
        )
    
    def test_target_demean_matches_manual(self):
        """Verify target demean matches manual implementation."""
        df = create_test_data(n_dates=20, n_stocks=100, n_factors=1)
        df.columns = ['LABEL0']
        
        # Manual implementation (from lasso_method.py)
        expected = df['LABEL0'] - df['LABEL0'].groupby(level='datetime').transform('mean')
        
        # Qlib processor
        processor = TargetCSProcessor(cs_demean=True, cs_rank=False, cs_standardize=False)
        result = processor(df)['LABEL0']
        
        # Compare
        np.testing.assert_array_almost_equal(
            result.dropna().values,
            expected.dropna().values,
            decimal=10
        )
    
    def test_sample_weight_decay_matches_manual(self):
        """Verify sample weight decay matches manual implementation."""
        df = create_test_data(n_dates=30, n_stocks=10, n_factors=1)
        decay = 0.99
        
        # Manual implementation (from lasso_method.py lines 380-385)
        dates = df.index.get_level_values('datetime')
        max_date = dates.max()
        days_diff = (max_date - dates).days.values.astype(float)
        expected_weights = np.power(decay, days_diff)
        expected_weights = expected_weights / expected_weights.mean()
        
        # Qlib processor
        processor = SampleWeightProcessor(weight_decay=decay)
        processor(df)
        result_weights = processor.get_sample_weights()
        
        # Compare
        np.testing.assert_array_almost_equal(
            result_weights,
            expected_weights,
            decimal=10
        )


def test_nere2130_qlib_processors_vectorized_parity_and_degenerate_cases():
    """C3/C4 (I4/I5): Vectorized PerFactorPreprocessor and TargetCSProcessor match _apply_mode and fallback."""
    rng = np.random.default_rng(2026)
    dates, stocks = pd.date_range("2025-01-02", periods=8), [f"S{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["datetime", "instrument"])
    df = pd.DataFrame({c: rng.normal(size=len(idx)) for c in ("f_raw", "f_rank", "f_rz", "f_gr", "f_none")}, index=idx)
    df.loc[dates[1]], df.loc[dates[2], stocks[1:]], df.loc[dates[3]] = np.nan, np.nan, 2.5
    df = df.sample(frac=1.0, random_state=3)

    cfg = {"ALL": "none", "f_raw": "raw_zscore", "f_rank": "rank", "f_rz": "rank_zscore", "f_gr": "gauss_rank"}
    proc = PerFactorPreprocessor(cfg)
    got = proc(df)
    for col, mode in cfg.items():
        if col != "ALL":
            expected = df[col].groupby(level="datetime", group_keys=False).transform(lambda s, m=mode: proc._apply_mode(s, m))
            np.testing.assert_allclose(got[col].to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)

    for cs_rank, cs_demean, cs_std in [(True, True, False), (False, True, True), (False, False, True)]:
        t_in = df[["f_raw"]].rename(columns={"f_raw": "LABEL0"})
        t_got = TargetCSProcessor(cs_demean=cs_demean, cs_rank=cs_rank, cs_standardize=cs_std, eps=0.05)(t_in)["LABEL0"]
        if cs_rank:
            rk = t_in["LABEL0"].groupby(level="datetime").rank(pct=True)
            t_exp = rk - rk.groupby(level="datetime").transform("mean")
        else:
            t_exp = t_in["LABEL0"] - t_in["LABEL0"].groupby(level="datetime").transform("mean") if cs_demean else t_in["LABEL0"].copy()
            if cs_std:
                t_exp = t_exp / t_exp.groupby(level="datetime").transform("std").replace(0, np.nan).fillna(0.05)
        np.testing.assert_allclose(t_got.to_numpy(), t_exp.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)


def test_target_standardize_old_contract():
    """B5 (C2/C3/C4): TargetCSProcessor preserves near-constant std precision and NaT eps fallback."""
    d = pd.Timestamp("2025-01-02")
    for dates, vals in [([d] * 3, [0.01, 0.01 + 1e-12, 0.01 + 2e-12]), ([pd.NaT, d], [2.0, 3.0])]:
        idx = pd.MultiIndex.from_arrays([dates, range(len(vals))], names=["datetime", "instrument"])
        y = pd.Series(vals, index=idx, name="y")
        ref = y / y.groupby(level="datetime").transform("std").replace(0, np.nan).fillna(0.5)
        got = TargetCSProcessor(cs_demean=False, cs_standardize=True, eps=0.5)(y.to_frame()).y
        np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-9, equal_nan=True)


@pytest.mark.parametrize("inf_val", [np.inf, -np.inf])
def test_gauss_rank_nat_and_single_inf_parity(inf_val: float):
    """CB-1 (I4/I5): gauss_rank maps NaT and +/-inf to NaN while preserving single finite value -> 0.0 across float64/float32/Float32."""
    d0, d1, d2, d3 = (
        pd.Timestamp("2025-01-02"),
        pd.Timestamp("2025-01-03"),
        pd.Timestamp("2025-01-04"),
        pd.Timestamp("2025-01-05"),
    )
    idx = pd.MultiIndex.from_arrays(
        [
            [pd.NaT, pd.NaT, pd.NaT, d0, d0, d1, d1, d2, d2, d2, d3, d3],
            ["S0", "S1", "S2", "S0", "S1", "S0", "S1", "S0", "S1", "S2", "S0", "S1"],
        ],
        names=["datetime", "instrument"],
    )
    vals = [1.5, inf_val, np.nan, inf_val, np.nan, np.nan, np.nan, 1.0, 3.0, 2.0, 1.5, np.nan]
    df64 = pd.DataFrame({"f": np.asarray(vals, dtype=np.float64)}, index=idx)
    df32 = pd.DataFrame({"f": np.asarray(vals, dtype=np.float32)}, index=idx)
    df_f32 = pd.DataFrame({"f": pd.Series(vals, index=idx, dtype="Float32")}, index=idx)

    proc = PerFactorPreprocessor({"ALL": "gauss_rank"})
    expected = df64["f"].groupby(level="datetime", group_keys=False).transform(lambda s: proc._apply_mode(s, "gauss_rank"))
    got64 = proc(df64)["f"]
    got32 = proc(df32)["f"]
    got_f32 = proc(df_f32)["f"]

    np.testing.assert_allclose(got64.to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(got32.to_numpy(dtype=np.float64), expected.to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(got_f32.to_numpy(dtype=np.float64, na_value=np.nan), expected.to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    assert got64.iloc[:3].isna().all()
    assert np.isnan(got64.loc[(d0, "S0")]) and np.isnan(got64.loc[(d0, "S1")])
    assert got64.loc[(d3, "S0")] == 0.0 and np.isnan(got64.loc[(d3, "S1")])


if __name__ == '__main__':
    unittest.main()

