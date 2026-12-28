"""
Feature Preprocessor Module

Cross-sectional preprocessing utilities for factor data.
Extracted from FactorSynthesizer for modularity and reuse.

Supported preprocessing methods:
- cross_sectional_standardize: 原始 Z-Score 标准化 (无去极值，用于 raw_zscore)
- cross_sectional_zscore: 标准 Z-Score (去极值 + Z-Score，遵循量化标准流程)
- cross_sectional_binning: 等频分箱 (适用于事件驱动型因子)
- cross_sectional_winsorize_zscore: 缩尾后 Z-Score (适用于边界情况)

Author: QuantationAI
Date: 2026-01-12
Updated: 2026-02-04 - Added binning and winsorize_zscore
Updated: 2026-02-11 - Added cross_sectional_zscore (winsorize + zscore)
"""

from utils.strategy_kernel import (
    DEFAULT_TS_MAX_STALENESS,
    TIME_SERIES_METHODS,
    _cast_float64_if_narrow,
    _sanitize_nonfinite,
    preprocess_series,
    resolve_ts_max_staleness,
    time_series_standardize,
    time_series_standardize_at_asof,
)
from copy import deepcopy
import logging
from typing import TypeVar, Union

import numpy as np
import pandas as pd

from utils.market_db.guards import require_single_market_db

logger = logging.getLogger(__name__)

_PandasObj = TypeVar("_PandasObj", pd.DataFrame, pd.Series)

SIGNAL_CROSS_SECTION_ATTR = "_signal_cross_section"


class SignalCrossSection:
    """Read-only signal sample indexed by the corresponding execution bar."""

    def __init__(self, frame: pd.DataFrame, trade_dates: pd.Series):
        self.frame = frame
        # Indexed by signal bar, with the next bar as the value.
        self.trade_dates = trade_dates

    def __deepcopy__(self, memo):
        # Pandas copies attrs even for a single column or date selection.
        return self

    def __eq__(self, other):
        return self is other or isinstance(other, SignalCrossSection) and self.frame.equals(other.frame)

    def at(self, date):
        try:
            return self.frame.xs(date, level="date")
        except KeyError:
            return self.frame.iloc[:0].droplevel("date")

    def restrict(self, frame):
        trade_dates = self.trade_dates[self.trade_dates.isin(frame.index.get_level_values("date"))]
        return SignalCrossSection(frame, trade_dates)


def signal_cross_section_sample(frame, context, columns):
    """Select complete signal-date groups for the requested rows and columns."""
    if context is None:
        return frame[columns]
    dates = frame.index.get_level_values("date").unique()
    sample = context.frame
    return sample.loc[sample.index.get_level_values("date").isin(dates), columns]


def standardize_signal_extras(values, mode, config, history, *, trading_dates=None, session_map=None):
    """Score omitted execution rows using their current observation and eligible history."""
    def at_date(group):
        return time_series_standardize_at_asof(
            group.droplevel("date"), values.name, mode, config, history=history, asof=group.name,
            trading_dates=trading_dates, session_map=session_map,
        ).to_numpy()

    return values.groupby(level="date", sort=False).transform(at_date)


def strip_pandas_attrs(obj: _PandasObj) -> _PandasObj:
    """Return a shallow view with empty attrs without mutating obj.attrs."""
    attrs = getattr(obj, "attrs", None)
    if not attrs:
        return obj
    obj.attrs = {}
    try:
        return obj.copy(deep=False)
    finally:
        obj.attrs = attrs


def restore_pandas_attrs(target: _PandasObj, attrs: dict | None) -> _PandasObj:
    """Attach an isolated deep clone of attrs onto target once at a boundary."""
    if attrs and hasattr(target, "attrs"):
        target.attrs = deepcopy(dict(attrs))
    return target


def _bucketed_mean_std(vals_2d: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact pandas-matching nanops mean/std bucketed by date length (no NaN padding)."""
    n_groups, n_cols = len(starts), vals_2d.shape[1]
    means = np.full((n_groups, n_cols), np.nan, dtype=np.float64)
    stds = np.full((n_groups, n_cols), np.nan, dtype=np.float64)
    buckets: dict[int, list[int]] = {}
    for d_idx, (st, en) in enumerate(zip(starts, ends)):
        buckets.setdefault(int(en - st), []).append(d_idx)
    for d_list in buckets.values():
        df_b = pd.DataFrame(np.ascontiguousarray(np.vstack([vals_2d[starts[d] : ends[d]].T for d in d_list])))
        idx = np.asarray(d_list, dtype=np.intp)
        means[idx] = df_b.mean(axis=1).to_numpy(dtype=np.float64).reshape(len(d_list), n_cols)
        stds[idx] = df_b.std(axis=1).to_numpy(dtype=np.float64).reshape(len(d_list), n_cols)
    return means, stds


def _zscore_from_mean_std(sub_s: np.ndarray, starts: np.ndarray, ends: np.ndarray, *, strict_cutoff: bool, fillna_zero: bool) -> np.ndarray:
    means, stds = _bucketed_mean_std(sub_s, starts, ends)
    row_group = np.repeat(np.arange(len(starts)), ends - starts)
    row_std = stds[row_group, :]
    diff = sub_s - means[row_group, :]
    use_std = ~np.isnan(row_std) & ((row_std > 1e-8) if strict_cutoff else (row_std >= 1e-8))
    out = np.where(use_std, diff / np.where(use_std, row_std, 1.0), diff)
    return np.where(np.isnan(out), 0.0, out) if fillna_zero else out


def _bucketed_zscore_f64(df: pd.DataFrame, *, date_level: Union[str, int] = "date", strict_cutoff: bool = True, fillna_zero: bool = False) -> pd.DataFrame:
    """Vectorized float64 cross-sectional Z-score matching Series.mean/std."""
    return _run_sorted_date_kernel(df, lambda s, st, en: _zscore_from_mean_std(s, st, en, strict_cutoff=strict_cutoff, fillna_zero=fillna_zero), date_level=date_level, fillna_unmapped=fillna_zero)


def _slice_date_spans(date_vals: pd.Index) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Factorize date keys and return (valid_key, sort_order, starts, ends)."""
    date_codes, _ = pd.factorize(date_vals, sort=False)
    valid_key = date_codes >= 0
    vc = date_codes[valid_key]
    if not len(vc):
        return valid_key, None, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    order = None if (len(vc) <= 1 or bool(np.all(vc[:-1] <= vc[1:]))) else np.argsort(vc, kind="mergesort")
    sc = vc if order is None else vc[order]
    changes = np.flatnonzero(sc[1:] != sc[:-1]) + 1
    return valid_key, order, np.concatenate(([0], changes)), np.concatenate((changes, [len(sc)]))


def _bucketed_percentiles(vals_2d: np.ndarray, starts: np.ndarray, ends: np.ndarray, qs_pct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact pandas-matching percentiles bucketed by valid count (zero NaN padding)."""
    n_groups, n_cols = len(starts), vals_2d.shape[1]
    cnts = np.zeros((n_groups, n_cols), dtype=np.intp)
    out_edges = np.full((n_groups, n_cols, len(qs_pct)), np.nan, dtype=np.float64)
    buckets: dict[int, tuple[list[tuple[int, int]], list[np.ndarray]]] = {}
    for c_idx in range(n_cols):
        col = vals_2d[:, c_idx]
        for d_idx in range(n_groups):
            clean = col[starts[d_idx]:ends[d_idx]]
            clean = clean[~np.isnan(clean)]
            nv = len(clean)
            cnts[d_idx, c_idx] = nv
            if nv > 0:
                entry = buckets.setdefault(nv, ([], []))
                entry[0].append((d_idx, c_idx))
                entry[1].append(clean)
    with np.errstate(invalid="ignore"):
        for coords, arrays in buckets.values():
            res = np.percentile(np.vstack(arrays), qs_pct, axis=1)
            for b_idx, (d_idx, c_idx) in enumerate(coords):
                out_edges[d_idx, c_idx, :] = res[:, b_idx]
    return cnts, out_edges


def _cut_edges_row(row: np.ndarray, row_edges: np.ndarray) -> np.ndarray:
    """Assign 1D quantile bin labels normalized to [0, 1] matching pd.qcut."""
    if np.isnan(row_edges).any():
        q_out = pd.qcut(pd.Series(row), q=len(row_edges) - 1, labels=False, duplicates="drop").to_numpy(dtype=np.float64)
    else:
        unique_edges = row_edges[np.concatenate(([True], np.diff(row_edges) > 0.0))]
        if len(unique_edges) <= 2:
            return np.empty(0, dtype=np.float64)
        ids = np.searchsorted(unique_edges, row, side="left")
        ids[row == unique_edges[0]] = 1
        na_mask = np.isnan(row) | (ids == len(unique_edges)) | (ids == 0)
        q_out = (ids - 1).astype(np.float64)
        q_out[na_mask] = np.nan
    fin = q_out[~np.isnan(q_out)]
    actual_bins = float(fin.max()) if len(fin) else 0.0
    return (q_out / actual_bins) if actual_bins > 0.0 else np.empty(0, dtype=np.float64)


def _sanitize_f64_frame(df: pd.DataFrame) -> pd.DataFrame:
    arr = df.to_numpy(dtype=np.float64)
    return pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan), index=df.index, columns=df.columns) if np.isinf(arr).any() else df


def _run_sorted_date_kernel(
    df: pd.DataFrame,
    fn,
    *,
    date_level: Union[str, int] = "date",
    fillna_unmapped: bool = False,
) -> pd.DataFrame:
    """Sort rows by date key once, run fn(sub_sorted, starts, ends) -> array, restore order."""
    valid_key, order, starts, ends = _slice_date_spans(df.index.get_level_values(date_level))
    arr = df.to_numpy(dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    if not len(starts):
        out_empty = np.zeros_like(arr) if fillna_unmapped else np.full_like(arr, np.nan)
        return pd.DataFrame(out_empty, index=df.index, columns=df.columns)
    sub = arr[valid_key]
    sub_s = sub if order is None else sub[order]
    out_s = fn(sub_s, starts, ends)
    if order is not None:
        out_v = np.empty_like(out_s)
        out_v[order] = out_s
    else:
        out_v = out_s
    if valid_key.all():
        out_arr = out_v
    else:
        out_arr = np.full(arr.shape, 0.0 if fillna_unmapped else np.nan, dtype=out_v.dtype)
        out_arr[valid_key] = out_v
    return pd.DataFrame(out_arr, index=df.index, columns=df.columns)


def _binning_f64(df: pd.DataFrame, n_bins: int, min_samples: int) -> pd.DataFrame:
    """Vectorized float64 cross-sectional equal-frequency binning."""
    if n_bins == 1:
        return _sanitize_f64_frame(df).groupby(level="date", sort=False).rank(pct=True)
    qs_pct = np.linspace(0.0, 1.0, n_bins + 1) * 100.0

    def _kernel(sub_s: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        cnts, edges = _bucketed_percentiles(sub_s, starts, ends, qs_pct)
        out_s = np.full_like(sub_s, np.nan)
        for c_idx in range(sub_s.shape[1]):
            col = sub_s[:, c_idx]
            for d_idx in range(len(starts)):
                nv = int(cnts[d_idx, c_idx])
                if nv == 0:
                    continue
                st, en = starts[d_idx], ends[d_idx]
                sl = col[st:en]
                cut = np.empty(0, dtype=np.float64)
                if nv >= min_samples and nv >= n_bins:
                    try:
                        cut = _cut_edges_row(sl, edges[d_idx, c_idx])
                    except (ValueError, TypeError):
                        pass
                out_s[st:en, c_idx] = cut if len(cut) else pd.Series(sl).rank(pct=True).to_numpy()
        return out_s

    return _run_sorted_date_kernel(df, _kernel)


def _winsorize_zscore_f64(df: pd.DataFrame, percentile: float, min_samples: int) -> pd.DataFrame:
    """Vectorized float64 cross-sectional winsorize + Z-score matching preprocess_series."""
    qs_pct = np.array([percentile * 100.0, (1.0 - percentile) * 100.0])

    def _kernel(sub_s: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        cnts, bounds = _bucketed_percentiles(sub_s, starts, ends, qs_pct)
        row_group = np.repeat(np.arange(len(starts)), ends - starts)
        lo, hi = bounds[row_group, :, 0], bounds[row_group, :, 1]
        valid_v = ~np.isnan(sub_s)
        clipped = np.where(valid_v & ~np.isnan(lo) & (sub_s < lo), lo, sub_s)
        clipped = np.where(valid_v & ~np.isnan(hi) & (clipped > hi), hi, clipped)
        z_out = _zscore_from_mean_std(clipped, starts, ends, strict_cutoff=False, fillna_zero=False)
        if min_samples <= 0 or not (cnts < min_samples).any():
            return z_out
        raw_means, _ = _bucketed_mean_std(sub_s, starts, ends)
        return np.where(cnts[row_group, :] >= min_samples, z_out, sub_s - raw_means[row_group, :])

    return _run_sorted_date_kernel(df, _kernel)


def _fillna_zero_compat(s: pd.Series) -> pd.Series:
    out = s.where(s.notna(), 0.0)
    return out.infer_objects(copy=False) if out.dtype == object else out


def _dispatch_native(
    data: _PandasObj, f64_fn, compat_fn, *, date_level: Union[str, int] = "date", fillna_zero: bool = False
) -> _PandasObj:
    """Apply float64 vectorized path while preserving exact precision on non-float64 dtypes."""
    orig_attrs = getattr(data, "attrs", None)
    plain = strip_pandas_attrs(data)
    if isinstance(plain, pd.DataFrame):
        f64_cols = [c for c in plain.columns if plain[c].dtype == np.float64]
        compat_cols = [c for c in plain.columns if plain[c].dtype != np.float64]
        if not compat_cols:
            return restore_pandas_attrs(f64_fn(plain), orig_attrs)
        parts = {c: f64_out[c] for f64_out in ([f64_fn(plain[f64_cols])] if f64_cols else []) for c in f64_cols}
        for c in compat_cols:
            col_out = plain[c].groupby(level=date_level, sort=False).transform(compat_fn)
            parts[c] = _fillna_zero_compat(col_out) if fillna_zero else col_out
        return restore_pandas_attrs(pd.DataFrame({c: parts[c] for c in plain.columns}, index=plain.index), orig_attrs)
    if plain.dtype == np.float64:
        col_name = plain.name if plain.name is not None else "__val__"
        out_s = f64_fn(plain.to_frame(col_name))[col_name]
        out_s.name = plain.name
        return restore_pandas_attrs(out_s, orig_attrs)
    out_compat = plain.groupby(level=date_level, sort=False).transform(compat_fn)
    return restore_pandas_attrs(_fillna_zero_compat(out_compat) if fillna_zero else out_compat, orig_attrs)


def _std_compat(s: pd.Series) -> pd.Series:
    s = _sanitize_nonfinite(s)
    s, restore_dtype = _cast_float64_if_narrow(s)
    diff, std = s - s.mean(), s.std()
    out = diff / std if pd.notna(std) and std > 1e-8 else diff
    return out.astype(restore_dtype) if restore_dtype is not None else out


def cross_sectional_standardize(df: pd.DataFrame) -> pd.DataFrame:
    """对索引为(date, stock_code)的特征做逐日横截面标准化 (Z-Score)。

    内部使用与 Qlib PerFactorPreprocessor 相同的逻辑。

    Args:
        df: 行索引为MultiIndex(date, stock_code)的DataFrame

    Returns:
        标准化后的DataFrame，NaN填充为0
    """
    require_single_market_db(df)
    try:
        if df.empty:
            return df
        return _dispatch_native(
            df, lambda d: _bucketed_zscore_f64(d, strict_cutoff=True, fillna_zero=True), _std_compat, fillna_zero=True
        )
    except Exception as e:
        logger.error(f"横截面标准化失败: {e}")
        raise


def cross_sectional_binning(
    data: Union[pd.DataFrame, pd.Series],
    n_bins: int = 5,
    min_samples: int = 10,
) -> Union[pd.DataFrame, pd.Series]:
    """
    横截面等频分箱：将连续因子转换为序数编码 [0, 1]

    适用于事件驱动型因子（高偏度/峰度），保留尾部信息，避免 rank 破坏稀疏信号。

    分箱逻辑:
    1. 对每个日期的截面数据进行等频分箱 (pd.qcut)
    2. 将分箱结果归一化到 [0, 1] 范围
    3. 若样本数不足或分箱失败，回退到百分位 rank

    Args:
        data: 因子数据
              - DataFrame: 行索引为 MultiIndex(date, stock_code)
              - Series: 索引为 MultiIndex(date, stock_code)
        n_bins: 分箱数量，默认 5
        min_samples: 每日最少样本数，低于此值使用 rank 替代

    Returns:
        分箱后的数据，格式与输入相同，值域 [0, 1]
    """
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if not isinstance(data, (pd.DataFrame, pd.Series)):
        raise TypeError("Expected a DataFrame or Series")
    require_single_market_db(data)

    def _bin_group(x: pd.Series) -> pd.Series:
        x = _sanitize_nonfinite(x)
        n_valid = len(x.dropna())
        if n_valid < min_samples or n_valid < n_bins:
            return x.rank(pct=True)
        try:
            binned = pd.qcut(x, q=n_bins, labels=False, duplicates="drop")
            actual_bins = binned.max()
            return binned / actual_bins if (actual_bins is not None and actual_bins > 0) else x.rank(pct=True)
        except (ValueError, TypeError):
            return x.rank(pct=True)

    try:
        if data.empty:
            return data
        n_bins_int = int(n_bins)
        return _dispatch_native(
            data,
            lambda df: _binning_f64(df, n_bins=n_bins_int, min_samples=min_samples),
            _bin_group,
        )
    except Exception as e:
        logger.error(f"横截面分箱失败: {e}")
        raise


def _run_winsorize_zscore(
    data: Union[pd.DataFrame, pd.Series],
    method: str,
    percentile: float,
    min_samples: int,
) -> Union[pd.DataFrame, pd.Series]:
    if not isinstance(data, (pd.DataFrame, pd.Series)):
        raise TypeError("Expected a DataFrame or Series")
    if not 0 <= percentile < 0.5:
        raise ValueError("invalid_winsorize_percentile")
    require_single_market_db(data)
    try:
        if data.empty:
            return data
        return _dispatch_native(
            data,
            lambda df: _winsorize_zscore_f64(df, percentile=percentile, min_samples=min_samples),
            lambda x: preprocess_series(x, method, percentile, min_samples, zero_degenerate=False),
        )
    except Exception as e:
        logger.error(f"横截面缩尾标准化 ({method}) 失败: {e}")
        raise


def cross_sectional_winsorize_zscore(
    data: Union[pd.DataFrame, pd.Series],
    percentile: float = 0.025,
    min_samples: int = 10,
) -> Union[pd.DataFrame, pd.Series]:
    """
    横截面 Winsorize + Z-Score：先缩尾再标准化

    Args:
        data: MultiIndex(date, stock_code) 的 DataFrame 或 Series
        percentile: 缩尾百分位，默认 0.025（双侧各 2.5%）
        min_samples: 每日最少样本数，低于此值返回去均值后的结果

    Returns:
        缩尾标准化后的数据，格式与输入相同
    """
    return _run_winsorize_zscore(data, "winsorize_zscore", percentile, min_samples)


def cross_sectional_zscore(
    data: Union[pd.DataFrame, pd.Series],
    percentile: float = 0.025,
    min_samples: int = 10,
) -> Union[pd.DataFrame, pd.Series]:
    """
    标准 Z-Score 预处理：去极值 + Z-Score 标准化（配置中 "zscore" 的默认实现）

    Args:
        data: MultiIndex(date, stock_code) 的 DataFrame 或 Series
        percentile: 缩尾百分位，默认 0.025（双侧各 2.5%）
        min_samples: 每日最少样本数，低于此值返回去均值后的结果

    Returns:
        去极值 + Z-Score 标准化后的数据，格式与输入相同
    """
    return _run_winsorize_zscore(data, "zscore", percentile, min_samples)
