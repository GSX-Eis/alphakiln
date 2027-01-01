"""Pure Python symbolic DSL runtime operators and intraday aggregation helpers."""

import numpy as np
import pandas as pd


def _as_series(value, index=None):
    if isinstance(value, pd.Series):
        return value
    if np.isscalar(value):
        return pd.Series(float(value), index=index)
    if value is None or value is pd.NA:
        return pd.Series(np.nan, index=index, dtype=float)
    return pd.Series(value, index=index)


def _is_scalar_value(value):
    return (
        np.isscalar(value)
        or value is None
        or value is pd.NA
        or (isinstance(value, np.ndarray) and value.ndim == 0)
    )


def _window(value):
    return max(1, int(round(float(value))))


def safe_div(a, b):
    if isinstance(b, pd.Series):
        denom = pd.to_numeric(b, errors="coerce").astype(float).replace(0.0, np.nan)
        return a / denom
    if np.isscalar(b) or b is None or b is pd.NA:
        denom = np.nan if pd.isna(b) else float(b)
        if not np.isfinite(denom) or denom == 0.0:
            if isinstance(a, pd.Series):
                return pd.Series(np.nan, index=a.index, dtype=float)
            if np.isscalar(a) or a is None or a is pd.NA:
                return np.nan
            return np.full(np.asarray(a).shape, np.nan, dtype=float)
        return a / denom
    denom = pd.to_numeric(pd.Series(b), errors="coerce").astype(float).replace(0.0, np.nan)
    if isinstance(a, pd.Series):
        return a / pd.Series(denom.to_numpy(dtype=float), index=a.index)
    return a / denom.to_numpy(dtype=float)


def neg(a):
    if isinstance(a, pd.Series):
        return -pd.to_numeric(a, errors="coerce").astype(float)
    if np.isscalar(a):
        return -float(a)
    return -np.asarray(a, dtype=float)


def log(a):
    if isinstance(a, pd.Series):
        return np.log(a.abs().clip(lower=1e-12))
    return np.log(max(abs(float(a)), 1e-12))


def sqrt(a):
    if isinstance(a, pd.Series):
        return np.sqrt(a.clip(lower=0))
    return np.sqrt(max(float(a), 0.0))


def exp(a):
    if isinstance(a, pd.Series):
        return np.exp(a.clip(lower=-50.0, upper=50.0))
    return np.exp(max(-50.0, min(50.0, float(a))))


def floor(a):
    return np.floor(a)


def inv(a):
    return safe_div(1.0, a)


def _element_extremum(a, b, op):
    a_scalar = np.isscalar(a) or a is None or a is pd.NA
    b_scalar = np.isscalar(b) or b is None or b is pd.NA
    if a_scalar and b_scalar:
        if pd.isna(a) or pd.isna(b):
            return np.nan
        return float(op(float(a), float(b)))
    if isinstance(a, pd.Series) or isinstance(b, pd.Series):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            left = pd.to_numeric(a, errors="coerce").astype(float)
            right = pd.to_numeric(b, errors="coerce").astype(float)
            if not left.index.equals(right.index):
                left, right = left.align(right)
            return op(left, right)
        series_arg, other = (a, b) if isinstance(a, pd.Series) else (b, a)
        left = pd.to_numeric(series_arg, errors="coerce").astype(float)
        if np.isscalar(other) or other is None or other is pd.NA:
            if pd.isna(other):
                return pd.Series(np.nan, index=left.index, dtype=float)
            return op(left, float(other))
        right = pd.to_numeric(pd.Series(other, index=left.index), errors="coerce").astype(float)
        return op(left, right)
    left = (
        (np.nan if pd.isna(a) else float(a))
        if a_scalar
        else pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(dtype=float)
    )
    right = (
        (np.nan if pd.isna(b) else float(b))
        if b_scalar
        else pd.to_numeric(pd.Series(b), errors="coerce").to_numpy(dtype=float)
    )
    return op(left, right)


def element_max(a, b):
    return _element_extremum(a, b, np.maximum)


def element_min(a, b):
    return _element_extremum(a, b, np.minimum)


def sign(a):
    return np.sign(a)


def power(a, b):
    """Signed power operator ``sign(a) * |a| ** float(b)``.

    Preserves the sign of negative bases across integer and fractional exponents.
    Returns ``np.nan`` when raising ``0.0`` to a negative exponent, matching
    ``pd.Series`` semantics across scalars and ``np.ndarray`` inputs.
    """
    exp = float(b)
    if isinstance(a, pd.Series):
        series = pd.to_numeric(a, errors="coerce").astype(float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.sign(series) * np.power(series.abs(), exp)
    if _is_scalar_value(a):
        if a is None or a is pd.NA:
            return np.nan
        val = float(a.item() if isinstance(a, np.ndarray) else a)
        if np.isnan(val) or np.isnan(exp) or (val == 0.0 and exp < 0.0):
            return np.nan
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return float(np.sign(val) * np.power(abs(val), exp))
    arr = np.asarray(a, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.sign(arr) * np.power(np.abs(arr), exp)


def pow(a, b):
    return power(a, b)


def clip(a, limit):
    bound = abs(float(limit))
    if isinstance(a, pd.Series):
        return a.clip(lower=-bound, upper=bound)
    return max(-bound, min(bound, float(a)))


def _resolve_cs_index(dates, in_pool):
    if isinstance(dates, pd.Series):
        return dates.index
    if isinstance(in_pool, pd.Series):
        return in_pool.index
    if dates is not None and hasattr(dates, "__len__"):
        return pd.RangeIndex(len(dates))
    return None


def _as_bool_series(values, index=None):
    series = values if isinstance(values, pd.Series) else pd.Series(values, index=index)
    if index is not None and not series.index.equals(index):
        series = series.reindex(index)
    return pd.Series(
        np.where(series.isna(), False, series),
        index=series.index,
        dtype=bool,
    )


def _apply_pool_mask(value, dates, in_pool):
    series = _as_series(value, index=_resolve_cs_index(dates, in_pool))
    series = pd.to_numeric(series, errors="coerce").astype(float)
    if in_pool is None:
        return series, None
    mask = _as_bool_series(in_pool, index=series.index)
    return series.where(mask), mask


def winsorize(a, limit, dates):
    if dates is None:
        raise ValueError("winsorize requires dates for cross-sectional grouping")
    if np.isscalar(a) or a is pd.NA:
        return a
    series = pd.to_numeric(
        a if isinstance(a, pd.Series) else pd.Series(a, index=_resolve_cs_index(dates, None)),
        errors="coerce",
    ).astype(float)
    q = min(max(float(limit), 0.0), 0.49)
    if not np.isfinite(q):
        return pd.Series(np.nan, index=series.index, dtype=float)
    if series.empty:
        return series
    # Compute quantiles strictly on finite values so +/-inf intermediate nodes
    # do not turn linear quantile interpolation into NaN for the entire date.
    finite = series.where(np.isfinite(series))
    grouped = finite.groupby(dates, sort=False)
    lo = grouped.transform("quantile", q)
    hi = grouped.transform("quantile", 1.0 - q)
    return series.clip(lower=lo, upper=hi).where(lo.notna() & hi.notna())


def _winsorize_in_pool(a, limit, dates, in_pool):
    if np.isscalar(a) or a is pd.NA:
        _, mask = _apply_pool_mask(a, dates, in_pool)
        if a is pd.NA or not np.isfinite(float(a)):
            return pd.Series(np.nan, index=mask.index, dtype=float)
        return pd.Series(float(a), index=mask.index, dtype=float).where(mask)
    series, mask = _apply_pool_mask(a, dates, in_pool)
    return winsorize(series, limit, dates).where(mask)


def cs_rank(a, dates, in_pool=None):
    series, mask = _apply_pool_mask(a, dates, in_pool)
    result = series.groupby(dates).rank(pct=True)
    return result.where(mask) if mask is not None else result


def cs_zscore(a, dates, in_pool=None):
    series, mask = _apply_pool_mask(a, dates, in_pool)
    grouped = series.groupby(dates)
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0, np.nan)
    result = (series - mean) / std
    return result.where(mask) if mask is not None else result


def cs_demean(a, dates, in_pool=None):
    series, mask = _apply_pool_mask(a, dates, in_pool)
    result = series - series.groupby(dates).transform("mean")
    return result.where(mask) if mask is not None else result


def cs_scale(a, dates, in_pool=None):
    series, mask = _apply_pool_mask(a, dates, in_pool)
    denom = series.abs().groupby(dates).transform("sum").replace(0, np.nan)
    result = series / denom
    return result.where(mask) if mask is not None else result


def cs_quantile(a, dates, in_pool=None):
    return cs_rank(a, dates, in_pool=in_pool)


def _cs_transform(a, dates, method, in_pool=None):
    series, mask = _apply_pool_mask(a, dates, in_pool)
    result = series.groupby(dates).transform(method)
    return result.where(mask) if mask is not None else result


def cs_mean(a, dates, in_pool=None):
    return _cs_transform(a, dates, "mean", in_pool=in_pool)


def cs_std(a, dates, in_pool=None):
    return _cs_transform(a, dates, "std", in_pool=in_pool)


def cs_skew(a, dates, in_pool=None):
    return _cs_transform(a, dates, "skew", in_pool=in_pool)


def cs_kurt(a, dates, in_pool=None):
    series, mask = _apply_pool_mask(a, dates, in_pool)
    result = series.groupby(dates).transform(lambda item: item.kurt())
    return result.where(mask) if mask is not None else result


def cs_max(a, dates, in_pool=None):
    return _cs_transform(a, dates, "max", in_pool=in_pool)


def cs_min(a, dates, in_pool=None):
    return _cs_transform(a, dates, "min", in_pool=in_pool)


def cs_median(a, dates, in_pool=None):
    return _cs_transform(a, dates, "median", in_pool=in_pool)


def cs_scale_to(a, target, dates, in_pool=None):
    return cs_scale(a, dates, in_pool=in_pool) * float(target)


def _rolling_unary(a, codes, window, func):
    w = _window(window)
    series, code_series = _series_for_codes(a, codes)
    return series.groupby(code_series, group_keys=False).transform(lambda item: func(item.rolling(w, min_periods=w)))


def _rolling_grouped_stat(a, codes, window, method):
    w = _window(window)
    series, code_series = _series_for_codes(a, codes)
    result = getattr(series.groupby(code_series, sort=False).rolling(w, min_periods=w), method)()
    return result.reset_index(level=0, drop=True).reindex(series.index)


def _rolling_full_window_transform(a, codes, window, transform):
    w = _window(window)
    raw_series, code_series = _series_for_codes(a, codes)
    series = pd.to_numeric(raw_series, errors="coerce").astype(float)
    out_values = np.full(len(series), np.nan, dtype=float)
    if series.empty:
        return pd.Series(out_values, index=series.index, dtype=float)

    all_values = series.to_numpy(dtype=float, copy=False)
    for positions in series.groupby(code_series, sort=False).indices.values():
        pos = np.asarray(positions, dtype=np.intp)
        if pos.size < w:
            continue
        values = np.ascontiguousarray(all_values[pos], dtype=float)
        windows = np.lib.stride_tricks.as_strided(
            values,
            shape=(values.size - w + 1, w),
            strides=(values.strides[0], values.strides[0]),
        )
        valid = ~np.isnan(windows).any(axis=1)
        if valid.any():
            out_values[pos[w - 1 :][valid]] = np.asarray(transform(windows[valid]), dtype=float)
    return pd.Series(out_values, index=series.index, dtype=float)


def delay(a, window, codes):
    series, code_series = _series_for_codes(a, codes)
    return series.groupby(code_series).shift(_window(window))


def delta(a, window, codes):
    series, code_series = _series_for_codes(a, codes)
    return series - delay(series, window, code_series)


def pct_change(a, window, codes):
    series, code_series = _series_for_codes(a, codes)
    lag = delay(series, window, code_series)
    return safe_div(series - lag, lag.abs())


def ts_pctchange(a, window, codes):
    return pct_change(a, window, codes)


def ts_mean(a, window, codes):
    return _rolling_grouped_stat(a, codes, window, "mean")


def ts_median(a, window, codes):
    return _rolling_grouped_stat(a, codes, window, "median")


def ts_sum(a, window, codes):
    return _rolling_grouped_stat(a, codes, window, "sum")


def ts_cumsum(a, window, codes):
    return ts_sum(a, window, codes)


def ts_product(a, window, codes):
    return _rolling_full_window_transform(a, codes, window, lambda windows: np.prod(windows, axis=1))


def prod(a, window, codes):
    return ts_product(a, window, codes)


def ts_std(a, window, codes):
    return _rolling_grouped_stat(a, codes, window, "std")


def ts_var(a, window, codes):
    return _rolling_grouped_stat(a, codes, window, "var")


def ts_quantile(a, window, quantile, codes):
    q = min(max(float(quantile), 0.0), 1.0)
    return _rolling_full_window_transform(a, codes, window, lambda windows: np.quantile(windows, q, axis=1))


def percentile(a, quantile, window, codes):
    return ts_quantile(a, window, quantile, codes)


def ts_mad(a, window, codes):
    return _rolling_full_window_transform(
        a,
        codes,
        window,
        lambda windows: np.median(
            np.abs(windows - np.median(windows, axis=1)[:, None]),
            axis=1,
        ),
    )


def ts_min(a, window, codes):
    return _rolling_unary(a, codes, window, lambda rolling: rolling.min())


def ts_max(a, window, codes):
    return _rolling_unary(a, codes, window, lambda rolling: rolling.max())


def ts_argmin(a, window, codes):
    return _rolling_full_window_transform(
        a,
        codes,
        window,
        lambda windows: np.argmin(windows, axis=1) + 1.0,
    )


def ts_argmax(a, window, codes):
    return _rolling_full_window_transform(
        a,
        codes,
        window,
        lambda windows: np.argmax(windows, axis=1) + 1.0,
    )


def highday(a, window, codes):
    return _rolling_full_window_transform(
        a,
        codes,
        window,
        lambda windows: windows.shape[1] - 1.0 - np.argmax(windows, axis=1),
    )


def lowday(a, window, codes):
    return _rolling_full_window_transform(
        a,
        codes,
        window,
        lambda windows: windows.shape[1] - 1.0 - np.argmin(windows, axis=1),
    )


def ts_rank(a, window, codes):
    def rank_last(windows):
        last = windows[:, [-1]]
        less = (windows < last).sum(axis=1)
        equal = (windows == last).sum(axis=1)
        return (less + (equal + 1.0) * 0.5) / windows.shape[1]

    return _rolling_full_window_transform(a, codes, window, rank_last)


def _window_zscore(windows):
    finite_rows = np.isfinite(windows).all(axis=1)
    out = np.full(windows.shape[0], np.nan, dtype=float)
    if not finite_rows.any() or windows.shape[1] < 2:
        return out
    win = windows[finite_rows]
    w_min = win.min(axis=1)
    w_max = win.max(axis=1)
    max_abs = np.max(np.abs(win), axis=1)
    _, exp_w = np.frexp(np.where(max_abs > 0.0, max_abs, 1.0))
    u = np.ldexp(win, -exp_w[:, None])
    ref = u[:, 0]
    shifted = u - ref[:, None]
    rel_mean = shifted.mean(axis=1)
    diff = shifted - rel_mean[:, None]
    u_std = np.sqrt(np.sum(diff * diff, axis=1) / float(win.shape[1] - 1))
    valid = (
        (w_max > w_min)
        & np.isfinite(u_std)
        & (u_std > 0.0)
        & (u_std > np.abs(ref + rel_mean) * 1e-12)
    )
    z = np.full(win.shape[0], np.nan, dtype=float)
    np.divide(diff[:, -1], u_std, out=z, where=valid)
    out[finite_rows] = z
    return out


def ts_zscore(a, window, codes):
    w = _window(window)
    series, code_series = _series_for_codes(a, codes)
    if w < 2 or series.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return _rolling_full_window_transform(series, code_series, w, _window_zscore)


def ts_iqr(a, window, codes):
    w = _window(window)
    series, code_series = _series_for_codes(a, codes)
    rolling = series.groupby(code_series, sort=False).rolling(w, min_periods=w)
    result = rolling.quantile(0.75) - rolling.quantile(0.25)
    return result.reset_index(level=0, drop=True).reindex(series.index)


def ts_cv(a, window, codes):
    mean = ts_mean(a, window, codes).replace(0, np.nan)
    return ts_std(a, window, codes) / mean.abs()


def _window_standardized_moments(windows, min_window):
    w = windows.shape[1]
    finite_rows = np.isfinite(windows).all(axis=1)
    out = np.full(windows.shape[0], np.nan, dtype=float)
    if not finite_rows.any() or w < min_window:
        return out, None, None
    win = windows[finite_rows]
    w_min = win.min(axis=1)
    w_max = win.max(axis=1)
    max_abs = np.max(np.abs(win), axis=1)
    u_max_abs, exp_w = np.frexp(np.where(max_abs > 0.0, max_abs, 1.0))
    u = np.ldexp(win, -exp_w[:, None])
    # Shift by window's first sample before centering to prevent large-offset cancellation.
    shifted = u - u[:, :1]
    diff = shifted - shifted.mean(axis=1, keepdims=True)
    u_std = np.sqrt(np.sum(diff * diff, axis=1) / float(w - 1))
    valid = (
        (w_max > w_min)
        & np.isfinite(u_std)
        & (u_std > 0.0)
        & (u_std > 1e-12 * u_max_abs)
    )
    if not valid.any():
        return out, None, None
    z = diff[valid] / u_std[valid, None]
    valid_idx = np.flatnonzero(finite_rows)[valid]
    return out, valid_idx, z


def _window_skew(windows):
    w = windows.shape[1]
    out, valid_idx, z = _window_standardized_moments(windows, 3)
    if valid_idx is None:
        return out
    scale = float(w) / float((w - 1) * (w - 2))
    vals = scale * np.sum(z * z * z, axis=1)
    out[valid_idx] = np.where(np.isfinite(vals), vals, np.nan)
    return out


def _window_kurt(windows):
    w = windows.shape[1]
    out, valid_idx, z = _window_standardized_moments(windows, 4)
    if valid_idx is None:
        return out
    z2 = z * z
    scale = float(w * (w + 1)) / float((w - 1) * (w - 2) * (w - 3))
    correction = float(3 * (w - 1) * (w - 1)) / float((w - 2) * (w - 3))
    vals = scale * np.sum(z2 * z2, axis=1) - correction
    out[valid_idx] = np.where(np.isfinite(vals), vals, np.nan)
    return out


def ts_skew(a, window, codes):
    w = _window(window)
    series, code_series = _series_for_codes(a, codes)
    if w < 3 or series.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return _rolling_full_window_transform(series, code_series, w, _window_skew)


def ts_kurt(a, window, codes):
    w = _window(window)
    series, code_series = _series_for_codes(a, codes)
    if w < 4 or series.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return _rolling_full_window_transform(series, code_series, w, _window_kurt)


def ts_autocorr(a, window, codes):
    w = _window(window)
    series, code_series = _series_for_codes(a, codes)
    if w < 3 or series.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    aligned_codes = (
        code_series
        if code_series.index.equals(series.index)
        else code_series.reindex(series.index)
    )
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    lag = numeric.groupby(aligned_codes, sort=False).shift(1)
    cross, var_a, var_b = _rolling_binary_moments(numeric, lag, aligned_codes, w - 1)
    denom = np.sqrt(var_a) * np.sqrt(var_b)
    valid_denom = np.isfinite(denom) & (denom > 0.0)
    corr = (cross / denom.where(valid_denom)).where(valid_denom)
    return corr.replace([np.inf, -np.inf], np.nan).clip(lower=-1.0, upper=1.0)


def ts_slope(a, window, codes):
    w = _window(window)
    if w < 2:
        return pd.Series(np.nan, index=pd.Series(a).index, dtype=float)
    x = np.arange(w, dtype=float)
    x = x - x.mean()
    denom = float(np.dot(x, x))

    def slope(windows):
        centered = windows - np.nanmean(windows, axis=1)[:, None]
        return centered @ x / denom

    return _rolling_full_window_transform(a, codes, w, slope)


def decay_linear(a, window, codes):
    w = _window(window)
    weights = np.arange(1, w + 1, dtype=float)
    weights = weights / weights.sum()
    return _rolling_full_window_transform(a, codes, w, lambda windows: windows @ weights)


def decaylinear(a, window, codes):
    return decay_linear(a, window, codes)


def wma(a, window, codes):
    w = _window(window)
    weights = 0.9 ** np.arange(w - 1, -1, -1, dtype=float)
    weights = weights / weights.sum()
    return _rolling_full_window_transform(a, codes, w, lambda windows: windows @ weights)


def _ewm_reset_on_nonfinite(series, code_series, w, alpha):
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    out_values = np.full(len(numeric), np.nan, dtype=float)
    if numeric.empty or not np.isfinite(alpha):
        return pd.Series(out_values, index=numeric.index, dtype=float)
    all_values = numeric.to_numpy(dtype=float, copy=False)
    for positions in numeric.groupby(code_series, sort=False).indices.values():
        pos = np.asarray(positions, dtype=np.intp)
        state = np.nan
        valid_count = 0
        for idx in pos:
            value = all_values[idx]
            if not np.isfinite(value):
                state = np.nan
                valid_count = 0
                continue
            state = value if valid_count == 0 else alpha * value + (1.0 - alpha) * state
            valid_count += 1
            if valid_count >= w:
                out_values[idx] = state
    return pd.Series(out_values, index=numeric.index, dtype=float)


def sma(a, window, modifier, codes):
    w = _window(window)
    alpha = min(max(float(modifier) / float(w), 1e-6), 1.0)
    series, code_series = _series_for_codes(a, codes)
    return _ewm_reset_on_nonfinite(series, code_series, w, alpha)


def ema(a, window, codes):
    w = _window(window)
    alpha = 2.0 / (w + 1.0)
    series, code_series = _series_for_codes(a, codes)
    return _ewm_reset_on_nonfinite(series, code_series, w, alpha)


def _series_for_codes(value, codes):
    if isinstance(codes, pd.Series):
        code_series = codes
    elif isinstance(value, pd.Series):
        code_series = pd.Series(codes, index=value.index)
    else:
        code_series = pd.Series(codes)
    series = _as_series(value, index=code_series.index)
    if (
        isinstance(value, pd.Series)
        and isinstance(codes, pd.Series)
        and not series.empty
        and not code_series.empty
        and not series.index.equals(code_series.index)
    ):
        if not series.index.isin(code_series.index).all() or not code_series.index.is_unique:
            raise ValueError("Misaligned Series indices between input and grouping codes")
        code_series = code_series.reindex(series.index)
    return series, code_series


def _binary_frame(a, b, codes):
    left, code_series = _series_for_codes(a, codes)
    if (
        isinstance(codes, pd.Series)
        and isinstance(a, pd.Series)
        and not codes.empty
        and not left.empty
        and not codes.index.isin(left.index).all()
    ):
        if not left.index.is_unique:
            raise ValueError("Misaligned Series indices between input and grouping codes")
        left = left.reindex(codes.index)
        code_series = codes
    right, _ = _series_for_codes(b, code_series)
    if not right.index.equals(code_series.index):
        if not right.index.is_unique:
            raise ValueError("Misaligned Series indices between input and grouping codes")
        right = right.reindex(code_series.index)
    return pd.DataFrame({"a": left, "b": right, "code": code_series})


def _compute_rolling_binary_moments(a, b, codes, window):
    w = _window(window)
    frame = _binary_frame(a, b, codes).replace([np.inf, -np.inf], np.nan)
    outputs = [np.full(len(frame), np.nan, dtype=float) for _ in range(5)]
    if w < 2 or frame.empty:
        return tuple(pd.Series(values, index=frame.index) for values in outputs)

    for positions in frame.groupby("code", sort=False).indices.values():
        if len(positions) < w:
            continue
        left = pd.to_numeric(frame["a"].iloc[positions], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(frame["b"].iloc[positions], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(left) & np.isfinite(right)
        win_valid = np.lib.stride_tricks.as_strided(
            valid,
            shape=(len(valid) - w + 1, w),
            strides=(valid.strides[0], valid.strides[0]),
        ).all(axis=1)
        if not win_valid.any():
            continue
        win_a = np.lib.stride_tricks.as_strided(
            left,
            shape=(len(left) - w + 1, w),
            strides=(left.strides[0], left.strides[0]),
        )[win_valid]
        win_b = np.lib.stride_tricks.as_strided(
            right,
            shape=(len(right) - w + 1, w),
            strides=(right.strides[0], right.strides[0]),
        )[win_valid]
        # Shift each window by its first sample before centering to avoid catastrophic cancellation.
        shifted_a = win_a - win_a[:, :1]
        shifted_b = win_b - win_b[:, :1]
        centered_a = shifted_a - shifted_a.mean(axis=1, keepdims=True)
        centered_b = shifted_b - shifted_b.mean(axis=1, keepdims=True)
        target = np.asarray(positions)[w - 1 :][win_valid]
        outputs[0][target] = (centered_a * centered_b).sum(axis=1)
        outputs[1][target] = (centered_a * centered_a).sum(axis=1)
        outputs[2][target] = (centered_b * centered_b).sum(axis=1)
        outputs[3][target] = centered_a[:, -1]
        outputs[4][target] = centered_b[:, -1]

    return tuple(pd.Series(values, index=frame.index) for values in outputs)


def _rolling_binary_moments(a, b, codes, window):
    return _compute_rolling_binary_moments(a, b, codes, window)[:3]


def ts_corr(a, b, window, codes):
    cross, var_a, var_b = _rolling_binary_moments(a, b, codes, window)
    denom = np.sqrt(var_a * var_b).replace(0, np.nan)
    return cross / denom


def ts_cov(a, b, window, codes):
    w = _window(window)
    if w < 2:
        return pd.Series(np.nan, index=pd.Series(a).index, dtype=float)
    cross, _, _ = _rolling_binary_moments(a, b, codes, w)
    return cross / float(w - 1)


def ts_covariance(a, b, window, codes):
    return ts_cov(a, b, window, codes)


def ts_beta(a, b, window, codes):
    cross, _, var_b = _rolling_binary_moments(a, b, codes, window)
    valid_var_b = np.isfinite(var_b) & (var_b >= 1e-12)
    return (cross / var_b).where(valid_var_b)


def ts_residual(a, b, window, codes):
    cross, _, var_b, centered_a_last, centered_b_last = _compute_rolling_binary_moments(
        a, b, codes, window
    )
    valid_var_b = np.isfinite(var_b) & (var_b >= 1e-12)
    beta = (cross / var_b).where(valid_var_b)
    residual = centered_a_last - beta * centered_b_last
    return residual.where(np.isfinite(residual))


def sequence(window, codes):
    w = _window(window)
    code_series = pd.Series(codes)
    counts = code_series.groupby(code_series, sort=False).cumcount().astype(float) + 1.0
    return np.minimum(counts, float(w))


def regbeta(a, b, window, codes):
    return ts_beta(a, b, window, codes)


def regresi(a, b, window, codes):
    return ts_residual(a, b, window, codes)


def rsi(a, window, codes):
    change = delta(a, 1, codes)
    gains = pd.Series(change).clip(lower=0.0)
    losses = -pd.Series(change).clip(upper=0.0)
    avg_gain = ts_mean(gains, window, codes)
    avg_loss = ts_mean(losses, window, codes)
    return 100.0 * safe_div(avg_gain, avg_gain + avg_loss)


def macd(a, short_window, long_window, codes):
    return ema(a, short_window, codes) - ema(a, long_window, codes)


def bb_middle(a, window, codes):
    return ts_mean(a, window, codes)


def bb_upper(a, window, codes):
    return ts_mean(a, window, codes) + 2.0 * ts_std(a, window, codes)


def bb_lower(a, window, codes):
    return ts_mean(a, window, codes) - 2.0 * ts_std(a, window, codes)


def _align_comparison(a, b):
    if isinstance(a, pd.Series) and isinstance(b, pd.Series) and not a.index.equals(b.index):
        if len(a) == len(b) and a.index.is_unique and b.index.is_unique and a.index.isin(b.index).all():
            return a, b.reindex(a.index)
        return a.align(b)
    return a, b


def gt(a, b):
    left, right = _align_comparison(a, b)
    return left > right


def ge(a, b):
    left, right = _align_comparison(a, b)
    return left >= right


def lt(a, b):
    left, right = _align_comparison(a, b)
    return left < right


def le(a, b):
    left, right = _align_comparison(a, b)
    return left <= right


def eq(a, b):
    left, right = _align_comparison(a, b)
    return left == right


def ne(a, b):
    left, right = _align_comparison(a, b)
    return left != right


def logical_and(a, b):
    left, right = _align_comparison(a, b)
    if isinstance(left, pd.Series) and left.dtype == object:
        left = _as_bool_series(left)
    if isinstance(right, pd.Series) and right.dtype == object:
        right = _as_bool_series(right)
    return np.logical_and(left, right)


def logical_or(a, b):
    left, right = _align_comparison(a, b)
    if isinstance(left, pd.Series) and left.dtype == object:
        left = _as_bool_series(left)
    if isinstance(right, pd.Series) and right.dtype == object:
        right = _as_bool_series(right)
    return np.logical_or(left, right)


def _align_where_branch(branch, index, *, require_overlap=False):
    if isinstance(branch, pd.Series) and index is not None and not branch.index.equals(index):
        if (
            require_overlap
            and len(index) > 0
            and not branch.empty
            and not index.isin(branch.index).any()
        ):
            raise ValueError(
                "Misaligned Series indices in where: condition and branch indices do not overlap"
            )
        return branch.reindex(index)
    return branch


def where(condition, when_true, when_false):
    condition_is_series = isinstance(condition, pd.Series)
    if condition_is_series:
        index = condition.index
        mask = _as_bool_series(condition)
    else:
        if isinstance(when_true, pd.Series):
            index = when_true.index
        elif isinstance(when_false, pd.Series):
            index = when_false.index
        else:
            index = None
        if np.isscalar(condition) or condition is None or condition is pd.NA:
            mask = False if pd.isna(condition) else bool(condition)
        else:
            mask = _as_bool_series(condition, index=index)
    true_val = _align_where_branch(when_true, index, require_overlap=condition_is_series)
    false_val = _align_where_branch(when_false, index, require_overlap=condition_is_series)
    return pd.Series(np.where(mask, true_val, false_val), index=index)


def _condition_mask(condition, index):
    if _is_scalar_value(condition):
        scalar = condition.item() if isinstance(condition, np.ndarray) else condition
        flag = False if pd.isna(scalar) else bool(scalar)
        if index is None:
            return flag
        return pd.Series(flag, index=index, dtype=bool)
    return _as_bool_series(condition, index=index)


def filter(a, condition):
    if isinstance(a, pd.Series):
        series = a
        mask = _condition_mask(condition, series.index)
        return series.where(mask, 0.0)
    if _is_scalar_value(a):
        if _is_scalar_value(condition):
            if not _condition_mask(condition, None):
                return 0.0
            scalar_a = a.item() if isinstance(a, np.ndarray) else a
            return np.nan if pd.isna(scalar_a) else float(scalar_a)
        mask = _condition_mask(
            condition, condition.index if isinstance(condition, pd.Series) else None
        )
        return _as_series(a, index=mask.index).where(mask, 0.0)
    index = condition.index if isinstance(condition, pd.Series) else None
    series = _as_series(a, index=index)
    mask = _condition_mask(condition, series.index)
    return series.where(mask, 0.0)


def count(condition, window, codes):
    cond_series, code_series = _series_for_codes(condition, codes)
    if (
        isinstance(codes, pd.Series)
        and isinstance(condition, pd.Series)
        and not codes.empty
        and not cond_series.empty
        and not codes.index.isin(cond_series.index).all()
    ):
        if not cond_series.index.is_unique:
            raise ValueError("Misaligned Series indices between input and grouping codes")
        code_series = codes
    mask = _condition_mask(cond_series, code_series.index)
    return ts_sum(mask.astype(float), window, code_series)


def sum_if(a, window, condition, codes):
    if isinstance(codes, pd.Series) and not isinstance(a, pd.Series):
        a = _as_series(a, index=codes.index)
    filtered = filter(a, condition)
    if not isinstance(filtered, pd.Series):
        filtered, code_series = _series_for_codes(filtered, codes)
    else:
        code_series = codes
    return ts_sum(filtered, window, code_series)


def sumif(a, window, condition, codes):
    return sum_if(a, window, condition, codes)


def _neutralize_frame(target, exposures, dates, in_pool=None):
    series, mask = _apply_pool_mask(target, dates, in_pool)
    if isinstance(dates, pd.Series):
        if not series.empty and dates.empty:
            raise ValueError("Misaligned Series indices between input and grouping codes")
        _, aligned_dates = _series_for_codes(series, dates)
    else:
        date_arr = np.asarray(dates)
        if date_arr.ndim != 1 or len(date_arr) != len(series):
            raise ValueError("dates length does not match target length")
        aligned_dates = pd.Series(dates, index=series.index)
    frame = pd.DataFrame({"target": series, "date": aligned_dates})
    exposure_names = []
    for idx, exposure in enumerate(exposures):
        name = f"x{idx}"
        if isinstance(exposure, pd.Series):
            if not series.empty and exposure.empty:
                raise ValueError("Misaligned Series indices between input and grouping codes")
            _, aligned_exposure = _series_for_codes(series, exposure)
        else:
            if _is_scalar_value(exposure):
                raise ValueError("Exposure must be a 1D sequence matching target length")
            exp_arr = np.asarray(exposure)
            if exp_arr.ndim != 1 or len(exp_arr) != len(series):
                raise ValueError("Exposure length does not match target length")
            aligned_exposure = pd.Series(exposure, index=series.index)
        frame[name] = aligned_exposure
        exposure_names.append(name)
    out = pd.Series(np.nan, index=series.index, dtype=float)
    for _, group in frame.replace([np.inf, -np.inf], np.nan).dropna().groupby("date", sort=False):
        if len(group) <= len(exposure_names) + 1:
            continue
        x = group[exposure_names].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(group)), x])
        y = group["target"].to_numpy(dtype=float)
        try:
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
            resid = y - x @ coef
        except np.linalg.LinAlgError:
            continue
        out.loc[group.index] = resid
    return out.where(mask) if mask is not None else out


def neutralize_size(a, features, dates, in_pool=None):
    exposure = features.get("fd_natural_log_of_market_cap")
    if exposure is None:
        exposure = features.get("fd_val_market_cap")
    if exposure is None:
        exposure = features.get("fd_cube_of_size")
    if exposure is None:
        series, mask = _apply_pool_mask(a, dates, in_pool)
        return series.where(mask) if mask is not None else series
    return _neutralize_frame(a, [exposure], dates, in_pool=in_pool)


def neutralize_styles(a, features, dates, in_pool=None):
    exposures = [
        features[name]
        for name in ("fd_natural_log_of_market_cap", "fd_val_market_cap", "fd_cube_of_size")
        if name in features
    ]
    if not exposures:
        series, mask = _apply_pool_mask(a, dates, in_pool)
        return series.where(mask) if mask is not None else series
    return _neutralize_frame(a, exposures, dates, in_pool=in_pool)


def _spec_get(spec, key, default=None):
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _safe_group_ratio(numerator, denominator):
    if hasattr(denominator, "replace"):
        num = pd.to_numeric(numerator, errors="coerce") if isinstance(numerator, pd.Series) else numerator
        den = pd.to_numeric(denominator, errors="coerce") if isinstance(denominator, pd.Series) else denominator
        den = den.replace([np.inf, -np.inf, 0.0], np.nan)
        return (num / den).replace([np.inf, -np.inf], np.nan)
    if not np.isfinite(numerator) or not np.isfinite(denominator) or float(denominator) == 0.0:
        return np.nan
    result = float(numerator) / float(denominator)
    return result if np.isfinite(result) else np.nan


def _group_vwap_series(work, field):
    if "volume" not in work.columns:
        return None
    vol = pd.to_numeric(work["volume"], errors="coerce").astype(float)
    if field == "money" and "money" in work.columns:
        money = pd.to_numeric(work["money"], errors="coerce").astype(float)
        valid = np.isfinite(money) & np.isfinite(vol) & (vol >= 0.0)
        num_raw = money
    elif field != "money" and field in work.columns:
        price = pd.to_numeric(work[field], errors="coerce").astype(float)
        valid = np.isfinite(price) & np.isfinite(vol) & (vol >= 0.0)
        num_raw = price * vol
    elif "money" in work.columns:
        money = pd.to_numeric(work["money"], errors="coerce").astype(float)
        valid = np.isfinite(money) & np.isfinite(vol) & (vol >= 0.0)
        num_raw = money
    else:
        return None
    keys = [work["trading_date"], work["code"]]
    num = num_raw.where(valid).groupby(keys, sort=True).sum(min_count=1)
    den = vol.where(valid).groupby(keys, sort=True).sum(min_count=1)
    return _safe_group_ratio(num, den)


def _aggregate_intraday_feature_series(work, grouped, spec):
    feature_name = _spec_get(spec, "name")
    field = _spec_get(spec, "field")
    aggregator = _spec_get(spec, "aggregator")
    if not feature_name or not field or not aggregator:
        return None

    if field not in work.columns and aggregator not in {"vwap", "realized_vol", "high_low_range", "close_vwap_gap"}:
        return None

    keys = [work["trading_date"], work["code"]]
    numeric = (
        pd.to_numeric(work[field], errors="coerce").astype(float)
        if field in work.columns
        else None
    )

    if aggregator in {"first", "last", "max", "min", "median", "mean", "std"}:
        series = getattr(numeric.groupby(keys, sort=True), aggregator)()
    elif aggregator == "sum":
        series = numeric.groupby(keys, sort=True).sum(min_count=1)
    elif aggregator == "range":
        grp = numeric.groupby(keys, sort=True)
        series = grp.max() - grp.min()
    elif aggregator in {"morning_mean", "afternoon_mean", "last_n_mean"}:
        pos_in_day = grouped.cumcount()
        day_len = grouped["code"].transform("size")
        if aggregator == "morning_mean":
            mask = pos_in_day < np.maximum(1, day_len // 2)
        elif aggregator == "afternoon_mean":
            mask = pos_in_day >= (day_len // 2)
        else:
            mask = pos_in_day >= (day_len - 6)
        series = numeric.where(mask).groupby(keys, sort=True).mean()
    elif aggregator == "vwap":
        series = _group_vwap_series(work, field)
        if series is None:
            return None
    elif aggregator == "realized_vol":
        if "close" not in work.columns:
            return None
        close_num = pd.to_numeric(work["close"], errors="coerce").astype(float)
        returns = close_num.groupby(keys, sort=True).pct_change(fill_method=None)
        series = returns.groupby(keys, sort=True).std()
    elif aggregator == "high_low_range":
        if not {"high", "low", "close"}.issubset(work.columns):
            return None
        high = pd.to_numeric(work["high"], errors="coerce").astype(float).groupby(keys, sort=True).max()
        low = pd.to_numeric(work["low"], errors="coerce").astype(float).groupby(keys, sort=True).min()
        close = pd.to_numeric(work["close"], errors="coerce").astype(float).groupby(keys, sort=True).last().abs()
        series = _safe_group_ratio(high - low, close)
    elif aggregator == "close_open_gap":
        if not {"open", "close"}.issubset(work.columns):
            return None
        open_first = pd.to_numeric(work["open"], errors="coerce").astype(float).groupby(keys, sort=True).first()
        close_last = pd.to_numeric(work["close"], errors="coerce").astype(float).groupby(keys, sort=True).last()
        series = _safe_group_ratio(close_last - open_first, open_first.abs())
    elif aggregator == "close_vwap_gap":
        if "close" not in work.columns:
            return None
        close_last = pd.to_numeric(work["close"], errors="coerce").astype(float).groupby(keys, sort=True).last()
        vwap = _group_vwap_series(work, field)
        if vwap is None:
            return None
        series = _safe_group_ratio(close_last - vwap, vwap.abs())
    elif aggregator in {"volume_imbalance", "money_imbalance"}:
        pos_in_day = grouped.cumcount()
        day_len = grouped["code"].transform("size")
        morning = numeric.where(pos_in_day < (day_len // 2)).groupby(keys, sort=True).sum(min_count=1)
        afternoon = numeric.where(pos_in_day >= (day_len // 2)).groupby(keys, sort=True).sum(min_count=1)
        total_abs = numeric.abs().groupby(keys, sort=True).sum(min_count=1)
        series = _safe_group_ratio(afternoon - morning, total_abs)
    elif aggregator in {"volume_concentration", "money_concentration"}:
        pos_in_day = grouped.cumcount()
        day_len = grouped["code"].transform("size")
        tail_sum = numeric.where(pos_in_day >= (day_len - 6)).groupby(keys, sort=True).sum(min_count=1)
        total_abs = numeric.abs().groupby(keys, sort=True).sum(min_count=1)
        series = _safe_group_ratio(tail_sum, total_abs)
    else:
        return None

    return series.astype(float).replace([np.inf, -np.inf], np.nan).rename(feature_name)
