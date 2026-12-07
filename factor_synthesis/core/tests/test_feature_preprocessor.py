# -*- coding: utf-8 -*-
"""
Feature Preprocessor 单元测试

测试新增的预处理方法:
1. cross_sectional_binning
2. cross_sectional_winsorize_zscore
3. cross_sectional_rank_zscore
"""

from copy import deepcopy
import pytest
import numpy as np
import pandas as pd

from factor_synthesis.core.feature_preprocessor import (
    cross_sectional_standardize,
    cross_sectional_binning,
    cross_sectional_winsorize_zscore,
    cross_sectional_zscore,
)
from utils.trading_calendar import TradingCalendar


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def dates():
    """生成测试日期"""
    return pd.date_range('2023-01-01', periods=10, freq='D')


@pytest.fixture
def stocks():
    """生成测试股票代码"""
    return [f'{i:06d}.XSHE' for i in range(1, 51)]  # 50只股票


@pytest.fixture
def multiindex(dates, stocks):
    """生成 MultiIndex"""
    return pd.MultiIndex.from_product([dates, stocks], names=['date', 'stock_code'])


@pytest.fixture
def sample_data(multiindex):
    """生成测试数据"""
    np.random.seed(42)
    return pd.DataFrame({
        'factor1': np.random.randn(len(multiindex)),
        'factor2': np.random.randn(len(multiindex)) * 3 + 10,
    }, index=multiindex)


@pytest.fixture
def sample_series(multiindex):
    """生成测试 Series"""
    np.random.seed(42)
    return pd.Series(np.random.randn(len(multiindex)), index=multiindex)


# =============================================================================
# Test cross_sectional_binning
# =============================================================================

class TestCrossSectionalBinning:
    """测试横截面分箱"""
    
    def test_binning_output_range(self, sample_series):
        """分箱后值应在 [0, 1] 范围内"""
        # Act
        result = cross_sectional_binning(sample_series, n_bins=5)
        
        # Assert
        assert result.min() >= 0.0
        assert result.max() <= 1.0
    
    def test_binning_discrete_values(self, sample_series):
        """分箱后应只有离散值"""
        # Act
        result = cross_sectional_binning(sample_series, n_bins=5)
        
        # Assert
        unique_values = result.dropna().unique()
        # 5个分箱应产生 0, 0.25, 0.5, 0.75, 1.0 这样的值
        assert len(unique_values) <= 5
    
    def test_binning_dataframe(self, sample_data):
        """测试 DataFrame 输入"""
        # Act
        result = cross_sectional_binning(sample_data, n_bins=5)
        
        # Assert
        assert result.shape == sample_data.shape
        assert (result.min() >= 0).all()
        assert (result.max() <= 1).all()
    
    def test_binning_preserves_index(self, sample_series):
        """分箱应保持索引不变"""
        # Act
        result = cross_sectional_binning(sample_series, n_bins=5)
        
        # Assert
        assert result.index.equals(sample_series.index)
    
    def test_binning_cross_sectional(self, dates, stocks, multiindex):
        """分箱应按日期独立计算"""
        # Arrange
        # 每个日期内排序一致，但日期间不同
        values = []
        for date in dates:
            daily_vals = np.arange(len(stocks)).astype(float)
            values.extend(daily_vals)
        series = pd.Series(values, index=multiindex)
        
        # Act
        result = cross_sectional_binning(series, n_bins=5)
        
        # Assert
        # 每个日期的分箱结果应该相同（因为原始排序相同）
        for date in dates:
            date_result = result.xs(date, level='date')
            assert date_result.min() == 0.0
            assert date_result.max() == 1.0
    
    def test_binning_empty_series(self):
        """空 Series 应返回空结果"""
        # Arrange
        index = pd.MultiIndex.from_arrays([[], []], names=['date', 'stock_code'])
        series = pd.Series(dtype=float, index=index)
        
        # Act
        result = cross_sectional_binning(series)
        
        # Assert
        assert result.empty


# =============================================================================
# Test cross_sectional_winsorize_zscore
# =============================================================================

class TestCrossSectionalWinsorizeZscore:
    """测试横截面缩尾标准化"""
    
    def test_winsorize_zscore_mean_zero(self, sample_series):
        """缩尾标准化后每日均值应接近 0"""
        # Act
        result = cross_sectional_winsorize_zscore(sample_series, percentile=0.025)
        
        # Assert
        daily_means = result.groupby(level='date').mean()
        assert (daily_means.abs() < 1e-10).all()
    
    def test_winsorize_zscore_std_one(self, sample_series):
        """缩尾标准化后每日标准差应接近 1"""
        # Act
        result = cross_sectional_winsorize_zscore(sample_series, percentile=0.025)
        
        # Assert
        daily_stds = result.groupby(level='date').std()
        assert (daily_stds - 1.0).abs().max() < 0.1  # 允许小误差
    
    def test_winsorize_zscore_clips_extremes(self, multiindex):
        """缩尾应裁剪极端值"""
        # Arrange
        # 创建有极端值的数据
        np.random.seed(42)
        values = np.random.randn(len(multiindex))
        # 添加一些极端值
        extreme_idx = np.random.choice(len(values), 10, replace=False)
        values[extreme_idx] = 100  # 极大值
        series = pd.Series(values, index=multiindex)
        
        # Act
        result = cross_sectional_winsorize_zscore(series, percentile=0.05)
        
        # Assert
        # 结果应该没有极端的 z-score
        assert result.abs().max() < 10  # 即使原来有100的值
    
    def test_winsorize_zscore_dataframe(self, sample_data):
        """测试 DataFrame 输入"""
        # Act
        result = cross_sectional_winsorize_zscore(sample_data, percentile=0.025)
        
        # Assert
        assert result.shape == sample_data.shape
        for col in result.columns:
            daily_means = result[col].groupby(level='date').mean()
            assert (daily_means.abs() < 1e-10).all()
    
    def test_winsorize_zscore_preserves_index(self, sample_series):
        """应保持索引不变"""
        # Act
        result = cross_sectional_winsorize_zscore(sample_series)
        
        # Assert
        assert result.index.equals(sample_series.index)


# =============================================================================
# Test cross_sectional_rank_zscore
# =============================================================================



# =============================================================================
# Integration Tests
# =============================================================================

class TestPreprocessingIntegration:
    """集成测试"""
    
    def test_all_methods_same_index(self, sample_series):
        """所有方法应返回相同的索引"""
        # Act
        binning_result = cross_sectional_binning(sample_series)
        winz_result = cross_sectional_winsorize_zscore(sample_series)
        
        # Assert
        assert binning_result.index.equals(sample_series.index)
        assert winz_result.index.equals(sample_series.index)
    
    def test_methods_handle_nan(self, multiindex):
        """所有方法应能处理 NaN"""
        # Arrange
        np.random.seed(42)
        values = np.random.randn(len(multiindex))
        nan_idx = np.random.choice(len(values), 50, replace=False)
        values[nan_idx] = np.nan
        series = pd.Series(values, index=multiindex)
        
        # Act & Assert (不应抛出异常)
        cross_sectional_binning(series)
        cross_sectional_winsorize_zscore(series)


@pytest.mark.parametrize("fn", [cross_sectional_standardize, cross_sectional_binning, cross_sectional_winsorize_zscore, cross_sectional_zscore])
def test_nere2129_attrs_preserved_isolated_and_deepcopy_bounded(fn, monkeypatch):
    """C3: Heavy attrs stay intact, output keeps contract attrs, deepcopy stays O(1)."""
    import pandas.core.generic as pg

    dates = pd.bdate_range("2025-01-02", periods=20)
    idx = pd.MultiIndex.from_product([dates, [f"{i:06d}.XSHE" for i in range(1, 16)]], names=["date", "stock_code"])
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"f1": rng.normal(size=len(idx)), "f2": rng.normal(size=len(idx))}, index=idx)
    df.attrs = {
        "market_factor_inputs": {
            "identities": {"f1": "a" * 64, "f2": "b" * 64},
            "factors": [{"factor_id": "f1", "db_id": "cn_eq", "market_domain": "cn_equity"}, {"factor_id": "f2", "db_id": "cn_eq", "market_domain": "cn_equity"}],
        },
        "panel_date_alignment": "trade_date_aligned",
        "_ts_trading_dates": tuple(d.isoformat() for d in dates),
        "trading_calendar": TradingCalendar(dates, str(dates[0].date()), str(dates[-1].date()), "SYN"),
    }
    snap = deepcopy(df.attrs)
    calls, orig_deepcopy = 0, pg.deepcopy

    def counted(val, memo=None):
        nonlocal calls
        calls += 1
        return orig_deepcopy(val, memo)

    monkeypatch.setattr(pg, "deepcopy", counted)
    out = fn(df)

    assert calls <= 1
    assert df.attrs["panel_date_alignment"] == snap["panel_date_alignment"]
    assert df.attrs["market_factor_inputs"] == snap["market_factor_inputs"]
    assert df.attrs["_ts_trading_dates"] == snap["_ts_trading_dates"]
    assert out.attrs["market_factor_inputs"] == snap["market_factor_inputs"]
    assert out.attrs["market_factor_inputs"] is not df.attrs["market_factor_inputs"]
    assert out.attrs["panel_date_alignment"] == "trade_date_aligned"
    assert out.attrs["_ts_trading_dates"] == snap["_ts_trading_dates"]


@pytest.mark.parametrize("fn", [cross_sectional_standardize, cross_sectional_binning, cross_sectional_winsorize_zscore, cross_sectional_zscore])
def test_nere2129_cross_sectional_rejects_mixed_market_db(fn):
    """C2: Mixed market_databases metadata must fail closed before stripping attrs."""
    idx = pd.MultiIndex.from_product([pd.bdate_range("2025-01-02", periods=3), ["000001.XSHE", "000002.XSHE"]], names=["date", "stock_code"])
    df = pd.DataFrame({"f1": np.arange(len(idx), dtype=float)}, index=idx)
    df.attrs["market_databases"] = [{"db_id": "db_a", "market_domain": "cn_equity"}, {"db_id": "db_b", "market_domain": "cn_equity"}]
    with pytest.raises(ValueError, match="multiple market databases"):
        fn(df)


@pytest.mark.parametrize("mode", ["zscore", "winsorize_zscore", "raw_zscore", "rank", "rank_zscore", "gauss_rank", "binning"])
def test_nere2130_c4_vectorized_matches_reference_oracle(mode):
    """C4 (I5): Panel-vectorized preprocessing matches preprocess_series and daily binning oracle."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from utils.strategy_kernel import bin_series, preprocess_series

    rng = np.random.default_rng(20261204)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2025-01-02", periods=18), [f"{i:06d}.XSHE" for i in range(1, 21)]], names=["date", "stock_code"])
    vals = rng.normal(size=(len(idx), 2))
    vals[rng.random(vals.shape) < 0.1] = np.nan
    vals[0, 0], vals[1, 1], vals[60:72, 0] = 50.0, -50.0, 0.0
    df = pd.DataFrame(vals, index=idx, columns=["f1", "f2"]).sample(frac=1.0, random_state=7)
    out = apply_feature_preprocessing(df, {"ALL": mode, "_binning_n_bins": 5, "_winsorize_percentile": 0.025})
    min_s = 10 if mode in ("zscore", "winsorize_zscore") else 0
    for col in df.columns:
        expected = df[col].groupby(level="date", group_keys=False).apply(
            lambda s: (bin_series(s, 5) if len(s.dropna()) >= 10 else s.rank(pct=True)) if mode == "binning" else preprocess_series(s, mode, 0.025, min_s, zero_degenerate=False)
        )
        np.testing.assert_allclose(out[col].to_numpy(), expected.to_numpy(), rtol=1e-9, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("case", ["reentry", "all_nan_day", "below_min_samples", "constant_day", "inf_and_ties"])
def test_nere2130_c3_reentry_and_degenerate_cross_sections(case):
    """C3 (I4): Pool exit/re-entry and degenerate cross-sections match reference without inf leak."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from utils.strategy_kernel import bin_series, preprocess_series

    days = pd.bdate_range("2025-01-02", periods=16)
    stocks = [f"{i:06d}.XSHE" for i in range(1, 16)]
    idx = pd.MultiIndex.from_product([days, stocks], names=["date", "stock_code"])
    s = pd.Series(np.random.default_rng(99).normal(size=len(idx)), index=idx, name="f1")
    if case == "reentry":
        s = s.loc[~((s.index.get_level_values("stock_code") == "000001.XSHE") & s.index.get_level_values("date").isin(days[5:10]))]
    elif case == "all_nan_day":
        s.loc[days[3]] = np.nan
    elif case == "below_min_samples":
        s.loc[days[4], stocks[4:]] = np.nan
    elif case == "constant_day":
        s.loc[days[5]] = 3.14
    elif case == "inf_and_ties":
        s.loc[(days[6], stocks[0])], s.loc[(days[7], stocks[1])], s.loc[(days[8], stocks[2:10])] = np.inf, -np.inf, 0.0

    df = s.to_frame()
    for mode in ("zscore", "winsorize_zscore", "binning", "rank_zscore", "gauss_rank"):
        out = apply_feature_preprocessing(df, {"ALL": mode})["f1"]
        min_s = 10 if mode in ("zscore", "winsorize_zscore") else 0
        expected = df["f1"].groupby(level="date", group_keys=False).apply(
            lambda g: (bin_series(g, 5) if len(g.dropna()) >= 10 else g.rank(pct=True)) if mode == "binning" else preprocess_series(g, mode, 0.025, min_s, zero_degenerate=False)
        )
        np.testing.assert_allclose(out.to_numpy(), expected.to_numpy(), rtol=1e-9, atol=1e-10, equal_nan=True)
        if case == "all_nan_day":
            assert out.loc[days[3]].isna().all()


@pytest.mark.parametrize("n,k", [(10, 3), (91, 10)])
def test_qcut_exact_boundary(n, k):
    """B1 (I5/C4): Cross-sectional binning matches pd.qcut / bin_series boundaries across n_bins."""
    from utils.strategy_kernel import bin_series

    x = pd.Series(np.arange(n, dtype=float), index=pd.MultiIndex.from_product([[pd.Timestamp("2025-01-02")], range(n)], names=["date", "stock_code"]))
    np.testing.assert_allclose(cross_sectional_binning(x, n_bins=k), bin_series(x, k), atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("method", ["zscore", "winsorize_zscore"])
def test_native_exact_std_cutoff(method):
    """B2 (I5/C3/C4): Native winsorize Z-score preserves exact std < 1e-8 cutoff."""
    from factor_synthesis.core import feature_preprocessor as fp
    from utils.strategy_kernel import preprocess_series

    x = pd.Series([-1e-8, 0.0, 1e-8], index=pd.MultiIndex.from_product([[pd.Timestamp("2025-01-02")], range(3)], names=["date", "stock_code"]))
    np.testing.assert_allclose(getattr(fp, "cross_sectional_" + method)(x, percentile=0, min_samples=2), preprocess_series(x, method, 0, 2, False), atol=1e-10, rtol=1e-9)


def test_prefix_with_future_wider_pool():
    """B3 (I1/C1): Wider future cross-section never alters historical reduction."""
    idx = lambda day, n: pd.MultiIndex.from_product([[pd.Timestamp(day)], range(n)], names=["date", "stock_code"])
    x = pd.Series([1e16, 1.0, -1e16, 1.0, 0.0], index=idx("2025-01-02", 5))
    future = pd.Series(0.0, index=idx("2025-01-03", 16))
    np.testing.assert_allclose(cross_sectional_zscore(pd.concat([x, future])).loc[x.index], cross_sectional_zscore(x), atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("mode,dtype,base", [
    ("raw_zscore", "float32", 100.0), ("raw_zscore", "Float32", 100.0),
    ("raw_zscore", "float64", 1e6), ("zscore", "float64", 1e6),
    ("zscore", "float32", 100.0), ("zscore", "Float32", 100.0),
])
def test_low_precision_parity(mode, dtype, base):
    """B4 (I5/C4): Low-precision and shifted-scale inputs preserve exact reference parity."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from utils.strategy_kernel import preprocess_series

    x = pd.Series(np.linspace(base, base + 0.01, 10), index=pd.MultiIndex.from_product([[pd.Timestamp("2025-01-02")], range(10)], names=["date", "stock_code"]), dtype=dtype, name="f")
    np.testing.assert_allclose(apply_feature_preprocessing(x.to_frame(), {"ALL": mode})["f"].to_numpy(dtype=float), preprocess_series(x, mode, 0.025, 10, False).to_numpy(dtype=float), atol=1e-10, rtol=1e-9)


def test_standardize_mixed_dtype_nat_fill():
    """B7 (C3/C4): Mixed float64/float32/Float32 cross_sectional_standardize fills NaT date rows with 0."""
    d = pd.Timestamp("2025-01-02")
    idx = pd.MultiIndex.from_arrays([[d, d, pd.NaT], ["a", "b", "c"]], names=["date", "stock_code"])
    df = pd.DataFrame({"f64": np.array([1.0, 2.0, 3.0], dtype="float64"), "f32": np.array([1.0, 2.0, 3.0], dtype="float32"), "F32": pd.Series([1.0, 2.0, 3.0], index=idx, dtype="Float32")}, index=idx)
    ref = pd.DataFrame({c: df[c].groupby(level="date").transform(lambda s: (s - s.mean()) / s.std() if pd.notna(s.std()) and s.std() > 1e-8 else s - s.mean()).fillna(0) for c in df.columns}, index=idx)
    got = cross_sectional_standardize(df)
    np.testing.assert_allclose(got.to_numpy(dtype=float), ref.to_numpy(dtype=float), atol=1e-10, rtol=1e-9)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
