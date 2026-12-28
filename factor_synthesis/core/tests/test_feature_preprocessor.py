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
    df_nan = df.mask(df.isin([np.inf, -np.inf]))
    for mode in ("zscore", "winsorize_zscore", "binning", "rank_zscore", "gauss_rank"):
        out = apply_feature_preprocessing(df, {"ALL": mode})["f1"]
        min_s = 10 if mode in ("zscore", "winsorize_zscore") else 0
        expected = df["f1"].groupby(level="date", group_keys=False).apply(
            lambda g: (bin_series(g, 5) if len(g.dropna()) >= 10 else g.rank(pct=True)) if mode == "binning" else preprocess_series(g, mode, 0.025, min_s, zero_degenerate=False)
        )
        assert not np.isinf(out.to_numpy(dtype=float)).any()
        np.testing.assert_allclose(out.to_numpy(), expected.to_numpy(), rtol=1e-9, atol=1e-10, equal_nan=True)
        if case == "inf_and_ties":
            ref_nan = apply_feature_preprocessing(df_nan, {"ALL": mode})["f1"]
            np.testing.assert_allclose(out.to_numpy(), ref_nan.to_numpy(), rtol=1e-9, atol=1e-10, equal_nan=True)
            assert np.isnan(out.loc[(days[6], stocks[0])]) and np.isnan(out.loc[(days[7], stocks[1])])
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


@pytest.mark.parametrize("missing_val", [np.inf, np.nan], ids=["pos_inf", "nan"])
@pytest.mark.parametrize("dtype", ["float64", "float32", "Float32", "Float64", "object"])
def test_nere3550_ce1_standardize_inf_matches_nan_and_fills_zero(dtype, missing_val):
    """CE-1 (I4/I5): cross_sectional_standardize treats +/-inf as NaN, fills missing with 0.0, and keeps numeric output dtype."""
    d = pd.Timestamp("2025-01-02")
    idx = pd.MultiIndex.from_product([[d], ["S0", "S1", "S2", "S3", "S4"]], names=["date", "stock_code"])
    raw_in = pd.DataFrame({"f": pd.Series([1.0, 2.0, 3.0, 4.0, missing_val], index=idx, dtype=dtype)})
    raw_nan64 = pd.DataFrame({"f": pd.Series([1.0, 2.0, 3.0, 4.0, np.nan], index=idx, dtype="float64")})
    got_s = cross_sectional_standardize(raw_in)["f"]
    ref64 = cross_sectional_standardize(raw_nan64)["f"].to_numpy(dtype=np.float64)

    expected_dtype = np.dtype("float64") if dtype == "object" else pd.Series(dtype=dtype).dtype
    assert got_s.dtype == expected_dtype
    if dtype in ("float64", "float32", "object"):
        got_arr = got_s.to_numpy()
        assert np.isfinite(got_arr).all()
    else:
        got_arr = got_s.to_numpy(dtype=np.float32 if dtype == "Float32" else np.float64)
        assert np.isfinite(got_arr).all()
    assert got_arr[-1] == 0.0
    if dtype in ("float32", "Float32"):
        np.testing.assert_array_equal(got_arr.astype(np.float32), ref64.astype(np.float32))
    else:
        np.testing.assert_array_equal(got_arr, ref64)


@pytest.fixture(scope="module")
def _nere3550_backends():
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.qlib_adapter.processors import PerFactorPreprocessor
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_cs_matrix
    from utils.strategy_kernel import (
        SIGNAL_MIN_SAMPLES_ATTR,
        bin_series,
        linear_signal,
        preprocess_cross_section_series,
        preprocess_series,
        preprocess_signal_series,
    )

    return {
        "apply_feature_preprocessing": apply_feature_preprocessing,
        "PerFactorPreprocessor": PerFactorPreprocessor,
        "preprocess_cs_matrix": preprocess_cs_matrix,
        "SIGNAL_MIN_SAMPLES_ATTR": SIGNAL_MIN_SAMPLES_ATTR,
        "bin_series": bin_series,
        "linear_signal": linear_signal,
        "preprocess_cross_section_series": preprocess_cross_section_series,
        "preprocess_series": preprocess_series,
        "preprocess_signal_series": preprocess_signal_series,
    }


@pytest.mark.parametrize("vec", [
    list(range(1, 12)) + [np.inf],
    [-np.inf] + list(range(1, 11)) + [np.inf],
], ids=["single_pos_inf", "mixed_pos_neg_inf"])
@pytest.mark.parametrize("mode", [
    "zscore", "winsorize_zscore", "raw_zscore", "residual_zscore", "rank", "rank_zscore", "gauss_rank", "binning",
])
def test_nere3550_ce2_ce3_four_way_i5_parity_with_inf(vec, mode, _nere3550_backends):
    """CE-2/CE-3 (I5): All 4 cross-sectional preprocessing backends match bit-for-bit and treat +/-inf as NaN."""
    PerFactorPreprocessor = _nere3550_backends["PerFactorPreprocessor"]
    preprocess_cs_matrix = _nere3550_backends["preprocess_cs_matrix"]
    bin_series = _nere3550_backends["bin_series"]
    preprocess_cross_section_series = _nere3550_backends["preprocess_cross_section_series"]
    preprocess_series = _nere3550_backends["preprocess_series"]
    preprocess_signal_series = _nere3550_backends["preprocess_signal_series"]

    d = pd.Timestamp("2025-01-02")
    stocks = [f"S{i:02d}" for i in range(len(vec))]
    idx = pd.MultiIndex.from_product([[d], stocks], names=["date", "stock_code"])
    q_idx = pd.MultiIndex.from_product([[d], stocks], names=["datetime", "instrument"])
    arr_inf = np.asarray(vec, dtype=np.float64)
    arr_nan = np.where(np.isfinite(arr_inf), arr_inf, np.nan)
    cfg = {"ALL": mode, "_winsorize_percentile": 0.025, "_binning_n_bins": 5}

    # 1. strategy_kernel (zd=True and zd=False / bin_series)
    s_inf = pd.Series(arr_inf, index=stocks, name="f")
    s_nan = pd.Series(arr_nan, index=stocks, name="f")
    if mode == "binning":
        sk_true = bin_series(s_inf, 5).to_numpy(dtype=np.float64)
        sk_ref = bin_series(s_nan, 5).to_numpy(dtype=np.float64)
        sk_sig = preprocess_signal_series(s_inf, "binning", cfg).to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(sk_sig, sk_ref)
    else:
        sk_true = preprocess_series(s_inf, mode, 0.025, min_samples=2, zero_degenerate=True).to_numpy(dtype=np.float64)
        sk_false = preprocess_series(s_inf, mode, 0.025, min_samples=2, zero_degenerate=False).to_numpy(dtype=np.float64)
        sk_ref = preprocess_series(s_nan, mode, 0.025, min_samples=2, zero_degenerate=True).to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(sk_false, sk_ref)

    assert not np.isinf(sk_true).any()
    assert np.isnan(sk_true[~np.isfinite(arr_inf)]).all()
    assert np.isfinite(sk_true[np.isfinite(arr_inf)]).all()
    np.testing.assert_array_equal(sk_true, sk_ref)

    # 2. vectorized_scoring.preprocess_cs_matrix
    vs_out = preprocess_cs_matrix(arr_inf[:, None], ["f"], cfg, default_method=mode)[:, 0]
    np.testing.assert_array_equal(vs_out, sk_ref)
    # Also cross-check preprocess_cross_section_series
    pcs_out = preprocess_cross_section_series(s_inf, mode, cfg).to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(pcs_out, sk_ref)

    # 3. feature_preprocessor (f64 + f32 + Float32) for native methods
    if mode in ("zscore", "winsorize_zscore", "binning"):
        for dt in ("float64", "float32", "Float32"):
            df_in = pd.DataFrame({"f": pd.Series(arr_inf, index=idx, dtype=dt)})
            if mode == "zscore":
                fp_out = cross_sectional_zscore(df_in, percentile=0.025, min_samples=2)["f"]
            elif mode == "winsorize_zscore":
                fp_out = cross_sectional_winsorize_zscore(df_in, percentile=0.025, min_samples=2)["f"]
            else:
                fp_out = cross_sectional_binning(df_in, n_bins=5, min_samples=2)["f"]
            if mode in ("zscore", "winsorize_zscore") and dt in ("float32", "Float32"):
                assert fp_out.dtype == df_in["f"].dtype
                fp_arr = fp_out.to_numpy(dtype=np.float32, na_value=np.nan)
                assert not np.isinf(fp_arr).any()
                np.testing.assert_array_equal(fp_arr, sk_ref.astype(np.float32))
            else:
                fp_arr = fp_out.to_numpy(dtype=np.float64, na_value=np.nan)
                assert not np.isinf(fp_arr).any()
                np.testing.assert_array_equal(fp_arr, sk_ref)
            if mode == "binning":
                fin_vals = fp_arr[np.isfinite(arr_inf)]
                assert (fin_vals >= 0.0).all() and (fin_vals <= 1.0).all()

    # 4. Qlib PerFactorPreprocessor (f64 + f32 + Float32) for qlib modes
    if mode in ("raw_zscore", "residual_zscore", "rank", "rank_zscore", "gauss_rank"):
        proc = PerFactorPreprocessor({"ALL": mode})
        for dt in ("float64", "float32", "Float32"):
            q_df = pd.DataFrame({"f": pd.Series(arr_inf, index=q_idx, dtype=dt)})
            q_out = proc(q_df)["f"]
            if mode in ("raw_zscore", "residual_zscore") and dt in ("float32", "Float32"):
                assert q_out.dtype == q_df["f"].dtype
                q_arr = q_out.to_numpy(dtype=np.float32, na_value=np.nan)
                assert not np.isinf(q_arr).any()
                np.testing.assert_array_equal(q_arr, sk_ref.astype(np.float32))
            else:
                q_arr = q_out.to_numpy(dtype=np.float64, na_value=np.nan)
                assert not np.isinf(q_arr).any()
                np.testing.assert_array_equal(q_arr, sk_ref)


@pytest.mark.parametrize("case_name,vec", [
    ("single_finite_and_inf", [5.0, np.inf]),
    ("all_inf", [np.inf, -np.inf, np.inf]),
    ("constant_and_inf", [3.0, 3.0, np.inf]),
    ("nine_finite_one_inf", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, np.inf]),
])
@pytest.mark.parametrize("mode", [
    "zscore", "winsorize_zscore", "raw_zscore", "residual_zscore", "rank", "rank_zscore", "gauss_rank", "binning",
])
def test_nere3550_ce4_degenerate_inf_sections_and_linear_signal(case_name, vec, mode, _nere3550_backends):
    """CE-4 (I4/I5): Degenerate +/-inf sections match NaN replacement across all modes and linear_signal excludes all-inf stocks."""
    apply_feature_preprocessing = _nere3550_backends["apply_feature_preprocessing"]
    preprocess_cs_matrix = _nere3550_backends["preprocess_cs_matrix"]
    SIGNAL_MIN_SAMPLES_ATTR = _nere3550_backends["SIGNAL_MIN_SAMPLES_ATTR"]
    linear_signal = _nere3550_backends["linear_signal"]
    preprocess_cross_section_series = _nere3550_backends["preprocess_cross_section_series"]
    preprocess_signal_series = _nere3550_backends["preprocess_signal_series"]

    d = pd.Timestamp("2025-01-02")
    stocks = [f"S{i:02d}" for i in range(len(vec))]
    idx = pd.MultiIndex.from_product([[d], stocks], names=["date", "stock_code"])
    arr_inf = np.asarray(vec, dtype=np.float64)
    arr_nan = np.where(np.isfinite(arr_inf), arr_inf, np.nan)
    cfg = {"ALL": mode, "_winsorize_percentile": 0.025, "_binning_n_bins": 5}

    # Panel apply_feature_preprocessing (min_samples=10 for zscore/winsorize_zscore/binning)
    if mode != "residual_zscore":
        out_inf = apply_feature_preprocessing(pd.DataFrame({"f": arr_inf}, index=idx), cfg)["f"].to_numpy(dtype=float)
        out_nan = apply_feature_preprocessing(pd.DataFrame({"f": arr_nan}, index=idx), cfg)["f"].to_numpy(dtype=float)
        assert not np.isinf(out_inf).any()
        np.testing.assert_allclose(out_inf, out_nan, rtol=1e-12, atol=1e-12, equal_nan=True)

    # preprocess_signal_series with min_samples=10 (crucial for 9 finite + 1 inf)
    s_inf = pd.Series(arr_inf, index=stocks, name="f")
    s_nan = pd.Series(arr_nan, index=stocks, name="f")
    s_inf.attrs[SIGNAL_MIN_SAMPLES_ATTR] = 10
    s_nan.attrs[SIGNAL_MIN_SAMPLES_ATTR] = 10
    sig_inf = preprocess_signal_series(s_inf, mode, cfg).to_numpy(dtype=float)
    sig_nan = preprocess_signal_series(s_nan, mode, cfg).to_numpy(dtype=float)
    assert not np.isinf(sig_inf).any()
    np.testing.assert_allclose(sig_inf, sig_nan, rtol=1e-12, atol=1e-12, equal_nan=True)

    # preprocess_cs_matrix vs preprocess_cross_section_series
    vs_inf = preprocess_cs_matrix(arr_inf[:, None], ["f"], cfg, default_method=mode)[:, 0]
    vs_nan = preprocess_cs_matrix(arr_nan[:, None], ["f"], cfg, default_method=mode)[:, 0]
    pcs_nan = preprocess_cross_section_series(s_nan, mode, cfg).to_numpy(dtype=float)
    assert not np.isinf(vs_inf).any()
    np.testing.assert_allclose(vs_inf, vs_nan, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(vs_inf, pcs_nan, rtol=1e-12, atol=1e-12, equal_nan=True)

    # linear_signal excludes all-inf stocks and never leaks inf into score
    score, processed = linear_signal(
        pd.DataFrame({"f": arr_inf}, index=stocks),
        {"weights": {"f": 1.0}, "standardize": True, "standardization_method": cfg, "postprocess_cs_standardize": True},
    )
    finite_stocks = [stocks[i] for i, ok in enumerate(np.isfinite(arr_inf)) if ok]
    assert list(score.index) == finite_stocks
    assert np.isfinite(score.to_numpy(dtype=float)).all()
    for st in stocks:
        if st not in finite_stocks:
            assert np.isnan(processed.loc[st, "f"])


def test_nere3550_none_passthrough_and_n_bins_one(_nere3550_backends):
    """Verify method in (None, '', 'none') passes +/-inf through unchanged and n_bins=1 cleans +/-inf."""
    preprocess_cs_matrix = _nere3550_backends["preprocess_cs_matrix"]
    preprocess_cross_section_series = _nere3550_backends["preprocess_cross_section_series"]
    preprocess_series = _nere3550_backends["preprocess_series"]

    s = pd.Series([1.0, np.inf, -np.inf, np.nan], index=["A", "B", "C", "D"])
    for m in (None, "", "none"):
        out_s = preprocess_series(s, m)
        out_cs = preprocess_cross_section_series(s, m)
        assert np.isposinf(out_s.loc["B"]) and np.isneginf(out_s.loc["C"])
        assert np.isposinf(out_cs.loc["B"]) and np.isneginf(out_cs.loc["C"])
    vs_none = preprocess_cs_matrix(s.to_numpy(dtype=float)[:, None], ["f"], {"ALL": "none"}, default_method="none")[:, 0]
    assert np.isposinf(vs_none[1]) and np.isneginf(vs_none[2])

    d = pd.Timestamp("2025-01-02")
    idx = pd.MultiIndex.from_product([[d], ["A", "B", "C", "D"]], names=["date", "stock_code"])
    df = pd.DataFrame({"f": [1.0, 2.0, np.inf, -np.inf]}, index=idx)
    b1 = cross_sectional_binning(df, n_bins=1, min_samples=1)["f"].to_numpy(dtype=float)
    np.testing.assert_allclose(b1, [0.5, 1.0, np.nan, np.nan], rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("mode", ["zscore", "winsorize_zscore", "raw_zscore", "rank", "rank_zscore", "gauss_rank", "binning"])
def test_nere3550_ce6_scale_invariance_i7_and_future_inf_prefix_i1(mode, _nere3550_backends):
    """CE-6 (I7 + I1): Positive scaling invariance with +/-inf and prefix invariance when appending a future all-inf date."""
    apply_feature_preprocessing = _nere3550_backends["apply_feature_preprocessing"]
    preprocess_cs_matrix = _nere3550_backends["preprocess_cs_matrix"]

    days = pd.bdate_range("2025-01-02", periods=3)
    stocks = [f"S{i:02d}" for i in range(12)]
    idx_hist = pd.MultiIndex.from_product([days[:2], stocks], names=["date", "stock_code"])
    base_d0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, np.inf, -np.inf], dtype=float)
    base_d1 = np.array([-np.inf, 2.5, 1.5, 4.5, 3.5, 6.5, 5.5, 8.5, 7.5, 9.5, 10.5, np.inf], dtype=float)
    df_hist = pd.DataFrame({"f": np.concatenate([base_d0, base_d1])}, index=idx_hist)
    cfg = {"ALL": mode, "_winsorize_percentile": 0.025, "_binning_n_bins": 5}

    ref = apply_feature_preprocessing(df_hist, cfg)["f"].to_numpy(dtype=float)
    vs_ref = preprocess_cs_matrix(base_d0[:, None], ["f"], cfg, default_method=mode)[:, 0]
    assert not np.isinf(ref).any()

    # I7: positive scale invariance k in (0.01, 3.7, 100.0)
    for k in (0.01, 3.7, 100.0):
        scaled = apply_feature_preprocessing(df_hist * k, cfg)["f"].to_numpy(dtype=float)
        np.testing.assert_allclose(scaled, ref, rtol=1e-9, atol=1e-9, equal_nan=True)
        vs_scaled = preprocess_cs_matrix((base_d0 * k)[:, None], ["f"], cfg, default_method=mode)[:, 0]
        np.testing.assert_allclose(vs_scaled, vs_ref, rtol=1e-9, atol=1e-9, equal_nan=True)

    # I1: appending a future all-inf date never alters historical dates
    idx_fut = pd.MultiIndex.from_product([[days[2]], stocks], names=["date", "stock_code"])
    df_fut = pd.DataFrame({"f": np.where(np.arange(len(stocks)) % 2 == 0, np.inf, -np.inf)}, index=idx_fut)
    full = apply_feature_preprocessing(pd.concat([df_hist, df_fut]), cfg)["f"]
    np.testing.assert_allclose(full.loc[idx_hist].to_numpy(dtype=float), ref, rtol=0.0, atol=0.0, equal_nan=True)
    assert full.loc[idx_fut].isna().all()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
