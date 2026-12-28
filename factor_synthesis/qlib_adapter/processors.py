# -*- coding: utf-8 -*-
"""
Custom Qlib Processors for Factor Synthesis

This module provides custom Qlib Processor implementations for:
- Feature preprocessing (zscore, rank, rank_zscore, gauss_rank)
- Target preprocessing (cs_demean, cs_rank, cs_standardize)
- Sample weighting (time-decay, half-life)
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from scipy.stats import norm

from factor_synthesis.core.feature_preprocessor import (
    _bucketed_zscore_f64,
    _dispatch_native,
    _sanitize_f64_frame,
    restore_pandas_attrs,
    strip_pandas_attrs,
)
from utils.strategy_kernel import _cast_float64_if_narrow, _sanitize_nonfinite

try:
    from qlib.data.dataset.processor import Processor
    QLIB_AVAILABLE = True
except ImportError:
    QLIB_AVAILABLE = False
    # Fallback base class for testing without Qlib
    class Processor:
        def __init__(self, **kwargs):
            pass
        def __call__(self, df):
            return df


_QLIB_MODES = frozenset(("raw_zscore", "residual_zscore", "rank", "rank_zscore", "gauss_rank"))




class PerFactorPreprocessor(Processor):
    """
    Apply different preprocessing modes to different factors.
    
    Supports per-factor overrides from config like:
    {
        "ALL": "gauss_rank",
        "Factor1_small_cap_9_rules": "zscore"
    }
    
    Modes:
        - "raw_zscore": Cross-sectional Z-score normalization (no winsorization)
        - "rank": Cross-sectional percentile rank [0, 1]
        - "rank_zscore": Rank then Z-score
        - "gauss_rank": Gauss Rank (inverse normal transform)
        - "none" or missing: No transformation
    
    Note: "zscore" (with winsorization) is now handled by the Native path in factor_ops.py.
          Use "raw_zscore" for the original unwinsorized Z-score behavior.
    
    Reference: run_factor_synthesis.py lines 841-917 (_apply_feature_preprocessing)
    """
    
    GAUSS_RANK_VERSION = "valid-count-v2"

    def __init__(self, preprocess_config: Dict[str, str], fields_group: str = "feature"):
        self.preprocess_config = preprocess_config
        self.fields_group = fields_group
        self.default_mode = preprocess_config.get("ALL", "none")
    
    def _zscore(self, series: pd.Series) -> pd.Series:
        """Cross-sectional Z-score."""
        series, restore_dtype = _cast_float64_if_narrow(series)
        m = series.mean()
        s = series.std()
        out = (series - m) / s if pd.notna(s) and s > 1e-8 else series - m
        return out.astype(restore_dtype) if restore_dtype is not None else out
    
    def _rank(self, series: pd.Series) -> pd.Series:
        """Cross-sectional percentile rank."""
        return series.rank(method='average', pct=True)
    
    def _gauss_rank(self, series: pd.Series) -> pd.Series:
        """Gauss Rank v2: use non-missing ranks and preserve missing values."""
        n = int(series.count())
        if n < 2:
            result = pd.Series(0.0, index=series.index)
            return result.where(series.notna())
        ranks = series.rank(method='average', pct=True) * n / (n + 1)
        return pd.Series(norm.ppf(ranks), index=series.index)
    
    def _apply_mode(self, series: pd.Series, mode: Optional[str]) -> pd.Series:
        """Apply preprocessing mode to a series."""
        if mode in (None, "", "none"):
            return series
        series = _sanitize_nonfinite(series)
        if mode in ("raw_zscore", "residual_zscore"):
            return self._zscore(series)
        elif mode == "rank":
            return self._rank(series)
        elif mode == "rank_zscore":
            ranked = self._rank(series)
            return self._zscore(ranked)
        elif mode == "gauss_rank":
            return self._gauss_rank(series)
        raise ValueError(f"Unknown preprocessing mode: {mode!r}")
    
    def __call__(self, df: pd.DataFrame, *, sample: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Apply the modes on the complete signal sample and return the requested rows."""
        if df.empty or not self.preprocess_config:
            return df

        mode_cols: Dict[str, List[str]] = {}
        for col in df.columns:
            mode = self.preprocess_config.get(col, self.default_mode)
            if mode in (None, "", "none"):
                continue
            if mode not in _QLIB_MODES:
                raise ValueError(f"Unknown preprocessing mode: {mode!r}")
            mode_cols.setdefault(mode, []).append(col)

        if not mode_cols:
            return df

        orig_attrs = getattr(df, "attrs", None)
        result = strip_pandas_attrs(df).copy()
        source = result if sample is None else sample
        for mode, cols in mode_cols.items():
            if mode in ("raw_zscore", "residual_zscore"):
                f64_fn = lambda d: _bucketed_zscore_f64(d, date_level="datetime", strict_cutoff=True)
            elif mode == "rank":
                f64_fn = lambda d: _sanitize_f64_frame(d).groupby(level="datetime", sort=False).rank(method="average", pct=True)
            elif mode == "rank_zscore":
                f64_fn = lambda d: _bucketed_zscore_f64(_sanitize_f64_frame(d).groupby(level="datetime", sort=False).rank(method="average", pct=True), date_level="datetime", strict_cutoff=True)
            else:  # gauss_rank
                def f64_fn(d):
                    d = _sanitize_f64_frame(d)
                    g = d.groupby(level="datetime", sort=False)
                    cnt = g.transform("count")
                    scaled = g.rank(method="average", pct=True) * cnt / (cnt + 1.0)
                    fallback = pd.DataFrame(0.0, index=d.index, columns=d.columns).where(d.notna() & cnt.notna())
                    return pd.DataFrame(norm.ppf(scaled), index=d.index, columns=d.columns).where(cnt >= 2, fallback)
            out_sub = _dispatch_native(source[cols], f64_fn, lambda s, m=mode: self._apply_mode(s, m), date_level="datetime")
            for c in cols:
                result[c] = out_sub[c]
        return restore_pandas_attrs(result, orig_attrs)


class TargetCSProcessor(Processor):
    """
    Cross-sectional target preprocessing.
    
    Implements target_cs_demean, target_cs_rank, target_cs_standardize from config.
    Applied to labels during training (learn_processor).
    
    Logic:
        - If cs_rank=True: Apply rank transform then demean
        - Else:
            - If cs_demean=True: Subtract cross-sectional mean
            - If cs_standardize=True: Divide by cross-sectional std
    
    Reference: lasso_method.py lines 331-352, lightgbm_method.py lines 536-550
    """
    
    def __init__(
        self,
        cs_demean: bool = True,
        cs_rank: bool = False,
        cs_standardize: bool = False,
        fields_group: str = "label",
        eps: float = 1e-8,
    ):
        self.cs_demean = cs_demean
        self.cs_rank = cs_rank
        self.cs_standardize = cs_standardize
        self.fields_group = fields_group
        self.eps = eps
    
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or not (self.cs_rank or self.cs_demean or self.cs_standardize):
            return df

        orig_attrs = getattr(df, "attrs", None)
        plain = strip_pandas_attrs(df)
        g = plain.groupby(level="datetime", sort=False)
        if self.cs_rank:
            ranked = g.rank(pct=True)
            out = ranked - ranked.groupby(level="datetime", sort=False).transform("mean")
        else:
            out = plain - g.transform("mean") if self.cs_demean else plain.copy()
            if self.cs_standardize:
                std = out.groupby(level="datetime", sort=False).transform("std")
                out = out / std.replace(0, np.nan).fillna(self.eps)
        return restore_pandas_attrs(out, orig_attrs)


class SampleWeightProcessor(Processor):
    """
    Compute time-decay sample weights.
    
    This processor computes sample weights based on time decay but does NOT
    modify the input DataFrame. Weights are stored internally and accessed
    via get_sample_weights() after processing.
    
    Modes:
        1. Exponential decay: weight = decay ** days_from_max
        2. Half-life decay: weight = exp(-ln(2) * days / half_life)
    
    Reference: lasso_method.py lines 380-385, lightgbm_method.py lines 563-568
    """
    
    def __init__(
        self,
        weight_decay: float = 1.0,
        half_life: float = 0.0,
        fields_group: str = "feature"
    ):
        self.weight_decay = weight_decay
        self.half_life = half_life
        self.fields_group = fields_group
        self._sample_weights: Optional[np.ndarray] = None
    
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute weights from DataFrame index.
        
        Does NOT modify the DataFrame - only stores computed weights.
        """
        if df.empty:
            self._sample_weights = np.array([])
            return df
        
        # Get datetime from index
        dates = df.index.get_level_values('datetime')
        dates = pd.to_datetime(dates)
        max_date = dates.max()
        
        # Compute days difference
        days_diff = (max_date - dates).days.values.astype(float)
        
        if self.half_life > 0:
            # Half-life decay: weight = exp(-ln(2) * days / half_life)
            self._sample_weights = np.exp(-np.log(2) * days_diff / self.half_life)
        elif self.weight_decay < 1.0:
            # Exponential decay: weight = decay ** days
            self._sample_weights = np.power(self.weight_decay, days_diff)
        else:
            # No decay
            self._sample_weights = np.ones(len(df))
        
        # Normalize weights to mean 1
        if len(self._sample_weights) > 0:
            self._sample_weights = self._sample_weights / self._sample_weights.mean()
        
        return df  # Return unchanged
    
    def get_sample_weights(self) -> Optional[np.ndarray]:
        """Get computed sample weights (call after __call__)."""
        return self._sample_weights
