"""Pure decision functions shared by local and generated cloud strategies."""

import numpy as np
import pandas as pd
from decimal import Decimal, ROUND_FLOOR


def _sanitize_nonfinite(series):
    inf_mask = series.isin([np.inf, -np.inf])
    if not bool(inf_mask.any()):
        return series
    if hasattr(series.dtype, "numpy_dtype") and pd.api.types.is_float_dtype(series.dtype):
        arr = series.to_numpy(dtype=series.dtype.numpy_dtype, na_value=np.nan)
        return pd.Series(
            np.where(np.isfinite(arr), arr, np.nan),
            index=series.index,
            name=series.name,
            dtype=series.dtype,
        )
    return series.mask(inf_mask)


def _cast_float64_if_narrow(series):
    dtype = series.dtype
    if not pd.api.types.is_float_dtype(dtype):
        return series, None
    np_dtype = getattr(dtype, "numpy_dtype", dtype)
    if getattr(np_dtype, "itemsize", 8) < 8:
        return series.astype(np.float64), dtype
    return series, None


def preprocess_series(
    series, method="zscore", percentile=0.025, min_samples=0, zero_degenerate=True
):
    if not 0 <= percentile < 0.5:
        raise ValueError("invalid_winsorize_percentile")
    if method in (None, "", "none") or series.empty:
        return series.copy()
    series = _sanitize_nonfinite(series)
    series, restore_dtype = _cast_float64_if_narrow(series)
    # BEGIN LOCAL REPLAY
    if method == "residual_zscore":
        std = series.std()
        centered = series - series.mean()
        out = centered / std if pd.notna(std) and std > 1e-8 else centered
        return out.astype(restore_dtype) if restore_dtype is not None else out
    # END LOCAL REPLAY
    if method == "rank":
        return series.rank(pct=True, method="average")
    if method == "rank_zscore":
        values = series.rank(pct=True, method="average")
        restore_dtype = None
    elif method in ("zscore", "winsorize_zscore"):
        if series.notna().sum() < min_samples:
            out = series - series.mean()
            return out.astype(restore_dtype) if restore_dtype is not None else out
        values = series.clip(
            lower=series.quantile(percentile), upper=series.quantile(1 - percentile)
        )
    elif method == "raw_zscore":
        values = series
    elif method == "gauss_rank":
        from scipy.stats import norm

        n = series.notna().sum()
        if n < 2:
            out = series * 0.0
            return out.astype(restore_dtype) if restore_dtype is not None else out
        return pd.Series(
            norm.ppf(series.rank(pct=True) * n / (n + 1)), index=series.index
        )
    else:
        raise ValueError("unsupported_preprocessing: " + str(method))
    mean, std = values.mean(), values.std()
    if pd.isna(std) or std == 0 or (not zero_degenerate and std < 1e-8):
        out = values.where(values.isna(), 0.0) if zero_degenerate else values - mean
    else:
        out = (values - mean) / std
    return out.astype(restore_dtype) if restore_dtype is not None else out


TIME_SERIES_METHODS = frozenset(["time_series_zscore", "time_series_rank"])
DEFAULT_TS_MAX_STALENESS = 30
_TS_MAX_STALENESS_KEYS = ("_ts_max_staleness", "ts_max_staleness", "max_staleness")
_TS_MAX_STALENESS_UNBOUNDED = frozenset(["none", "unbounded"])


def _parse_ts_max_staleness(value):
    from numbers import Integral
    err = "Time-series max_staleness must be a positive integer or 'none'/'unbounded'"
    if isinstance(value, str) and value.strip().lower() in _TS_MAX_STALENESS_UNBOUNDED:
        return "unbounded"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) <= 0:
        raise ValueError(err)
    return int(value)


def resolve_ts_max_staleness(methods=None):
    cfg = methods if hasattr(methods, "get") else {}
    vals = {_parse_ts_max_staleness(cfg[k]) for k in _TS_MAX_STALENESS_KEYS if k in cfg and cfg[k] is not None}
    if len(vals) > 1:
        raise ValueError("Conflicting time-series max_staleness settings")
    return next(iter(vals)) if vals else DEFAULT_TS_MAX_STALENESS


def _validate_ts_max_staleness(max_staleness, min_periods):
    parsed = DEFAULT_TS_MAX_STALENESS if max_staleness is None else _parse_ts_max_staleness(max_staleness)
    if parsed == "unbounded":
        return None
    if parsed < int(min_periods):
        raise ValueError("Time-series preprocessing requires max_staleness >= min_periods")
    return parsed


def resolve_preprocess_method(methods, name, default="zscore"):
    cfg = methods if hasattr(methods, "get") else {}
    sentinel = object()
    mode = cfg.get(name, sentinel)
    if mode is not sentinel:
        return "none" if mode in (None, "") else mode
    fallback = cfg.get("ALL", sentinel)
    if fallback is not sentinel:
        return "none" if fallback in (None, "") else fallback
    return default


def resolve_time_series_params(methods=None):
    cfg = methods if hasattr(methods, "get") else {}
    window = cfg.get("_ts_window", 20)
    if window is None:
        window = 20
    min_periods = cfg.get("_ts_min_periods", None)
    if min_periods is None:
        min_periods = window
    return window, min_periods


def _validate_time_series_params(method, window, min_periods, max_staleness=DEFAULT_TS_MAX_STALENESS):
    from numbers import Integral
    minimum = window if min_periods is None else min_periods
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) for n in (window, minimum)):
        raise ValueError("Time-series window and min_periods must be integers")
    if not 2 <= minimum <= window:
        raise ValueError("Time-series preprocessing requires 2 <= min_periods <= window")
    if method not in TIME_SERIES_METHODS:
        raise ValueError("Unknown time-series preprocessing method: " + str(method))
    _validate_ts_max_staleness(max_staleness, minimum)
    return int(window), int(minimum)


def _parse_session_scalar(value):
    ts = pd.Timestamp(value)
    return (ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts).normalize()


def _lookup_session_map(session_map, raw_ts):
    return session_map.get(raw_ts) or (session_map.get(raw_ts.isoformat()) if hasattr(raw_ts, "isoformat") else None)


def _to_session_dates(dates_index, session_map=None):
    idx = pd.Index(dates_index)
    if isinstance(idx, pd.MultiIndex):
        idx = idx.get_level_values("date" if "date" in idx.names else 0)
    if session_map:
        return pd.DatetimeIndex([pd.NaT if pd.isna(t) else _parse_session_scalar(_lookup_session_map(session_map, t) or t) for t in idx])
    if not isinstance(idx, pd.DatetimeIndex):
        if idx.dtype != object:
            return idx
        try:
            idx = pd.DatetimeIndex(idx)
        except (TypeError, ValueError):
            return idx
    return (idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx).normalize()


def _normalize_trading_dates(trading_dates, ref_dates, session_map=None):
    ref_s = _to_session_dates(ref_dates, session_map=session_map).dropna()
    if trading_dates is None:
        return ref_s.unique().sort_values()
    return _to_session_dates(trading_dates, session_map=session_map).dropna().union(ref_s).unique().sort_values()


def time_series_standardize(
    values, method, window=20, min_periods=None,
    max_staleness=DEFAULT_TS_MAX_STALENESS, trading_dates=None, session_map=None,
    _confirmed_dates=None,
):
    """Compare each observation with only its instrument's preceding observations."""
    window, minimum = _validate_time_series_params(
        method, window, min_periods, max_staleness=max_staleness
    )
    staleness_limit = _validate_ts_max_staleness(max_staleness, minimum)
    if not values.index.is_unique:
        raise ValueError("Time-series preprocessing requires unique date and instrument keys")
    if values.empty:
        return values.astype(float)

    if isinstance(values, pd.DataFrame):
        raw_dates = values.index
    elif isinstance(values.index, pd.MultiIndex):
        raw_dates = values.index.get_level_values("date" if "date" in values.index.names else 0)
    else:
        raw_dates = values.index
    if staleness_limit is not None:
        ref_s = _to_session_dates(raw_dates, session_map=session_map).dropna()
        if trading_dates is not None:
            td_s = _to_session_dates(trading_dates, session_map=session_map).dropna()
            date_axis = td_s.union(ref_s).unique().sort_values()
        else:
            td_s = None
            date_axis = ref_s.unique().sort_values()
    else:
        td_s = None
        date_axis = None
    confirmed = (trading_dates is not None) if _confirmed_dates is None else bool(_confirmed_dates)
    is_dt_axis = isinstance(date_axis, pd.DatetimeIndex) and len(date_axis) > 0
    axis_weekend_cum = np.maximum.accumulate(np.asarray(date_axis.weekday) >= 5) if is_dt_axis else None
    if confirmed and is_dt_axis and isinstance(td_s, pd.DatetimeIndex) and len(td_s) > 0:
        td_days = np.asarray(td_s).astype("datetime64[D]")
        td_min, td_max = td_days.min(), td_days.max()
    else:
        td_min, td_max = None, None

    def normalize_unbounded(valid, group_index):
        if method == "time_series_zscore":
            history = valid.shift(1).rolling(window, min_periods=minimum)
            std = history.std(ddof=0)
            out = ((valid - history.mean()) / std.where(std > 0)).mask(
                std.eq(0) & valid.notna(), 0.0
            )
            return out.reindex(group_index)

        def percentile(sample):
            current = sample[-1]
            history = sample[:-1]
            if np.isnan(current):
                return np.nan
            below = np.count_nonzero(history < current)
            ties = np.count_nonzero(history == current)
            return (below + 0.5 * ties) / np.count_nonzero(~np.isnan(history))

        return valid.rolling(window + 1, min_periods=minimum + 1).apply(
            percentile, raw=True
        ).reindex(group_index)

    def normalize(group):
        valid = group.dropna()
        if valid.empty:
            return pd.Series(np.nan, index=group.index, dtype=float)
        valid = valid.astype(float)
        if staleness_limit is None:
            return normalize_unbounded(valid, group.index)

        n_valid = len(valid)
        if n_valid <= minimum:
            return pd.Series(np.nan, index=group.index, dtype=float)
        valid_dates = valid.index.get_level_values("date" if "date" in valid.index.names else 0) if isinstance(valid.index, pd.MultiIndex) else valid.index
        valid_sess = _to_session_dates(valid_dates, session_map=session_map)
        pos = date_axis.searchsorted(valid_sess)
        d_arr = np.asarray(valid_sess).astype("datetime64[D]") if is_dt_axis else None
        vals = valid.to_numpy(dtype=float)
        out_arr = np.full(n_valid, np.nan, dtype=float)
        left = 0
        for i in range(n_valid):
            p = pos[i]
            while left < i and (p - pos[left]) > staleness_limit:
                left += 1
            start = max(0, left, i - window)
            if (i - start) < minimum:
                continue
            win_confirmed = bool(
                confirmed
                and td_min is not None
                and d_arr is not None
                and start < i
                and td_min <= d_arr[start]
                and d_arr[i] <= td_max
            )
            if not win_confirmed and is_dt_axis and start < i:
                u_gap = int((d_arr[i] - d_arr[start]).astype("timedelta64[D]").astype(int)) if axis_weekend_cum[p] else int(np.busday_count(d_arr[start], d_arr[i]))
                if u_gap > staleness_limit:
                    raise ValueError("Time-series standardization with finite max_staleness requires confirmed trading_dates when gaps cannot be bounded")
            win, cur = vals[start:i], vals[i]
            if method == "time_series_zscore":
                mean_val = float(np.mean(win))
                centered = win - mean_val
                var_val = float(np.mean(centered * centered))
                out_arr[i] = float((cur - mean_val) / np.sqrt(var_val)) if (var_val > 0.0 and not np.all(win == win[0])) else 0.0
            else:
                out_arr[i] = (np.count_nonzero(win < cur) + 0.5 * np.count_nonzero(win == cur)) / float(len(win))
        return pd.Series(out_arr, index=valid.index, dtype=float).reindex(group.index)

    cleaned = values.replace([np.inf, -np.inf], np.nan)
    if isinstance(cleaned, pd.DataFrame):
        ordered = cleaned.sort_index()
        return ordered.apply(normalize).reindex(values.index)
    if isinstance(cleaned.index, pd.MultiIndex):
        ordered = cleaned.sort_index(level="date")
        return ordered.groupby(level="stock_code", sort=False).transform(normalize).reindex(values.index)
    ordered = cleaned.sort_index()
    return normalize(ordered).reindex(values.index)


def _align_timestamp_to_index(ts, index):
    target = pd.Timestamp(ts)
    if hasattr(index, "tz") and index.tz is not None:
        if target.tzinfo is None:
            return target.tz_localize(index.tz)
        return target.tz_convert(index.tz)
    if target.tzinfo is not None:
        return target.tz_convert("UTC").tz_localize(None)
    return target


def _normalize_ts_history_panel(history, factor_names, stocks, asof=None):
    """Canonicalize MultiIndex or wide-dict history to sparse (date, stock_code) <= asof."""
    if isinstance(history, pd.DataFrame) and isinstance(history.index, pd.MultiIndex):
        active_cols = (
            [c for c in factor_names if c in history.columns]
            if factor_names is not None
            else list(history.columns)
        )
        date_level = "date" if "date" in history.index.names else 0
        stock_level = "stock_code" if "stock_code" in history.index.names else 1
        date_vals = pd.DatetimeIndex(history.index.get_level_values(date_level))
        stock_vals = history.index.get_level_values(stock_level)
        if asof is not None:
            asof_ts = _align_timestamp_to_index(asof, date_vals)
        else:
            if history.empty or not active_cols:
                return (
                    pd.DataFrame(
                        columns=active_cols,
                        index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]),
                        dtype=float,
                    ),
                    None,
                )
            has_obs = pd.DataFrame(
                {
                    c: np.isfinite(
                        np.asarray(pd.to_numeric(history[c], errors="coerce"), dtype=float)
                    )
                    for c in active_cols
                },
                index=history.index,
            ).any(axis=1)
            if not has_obs.any():
                return (
                    pd.DataFrame(
                        columns=active_cols,
                        index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]),
                        dtype=float,
                    ),
                    None,
                )
            asof_ts = date_vals[has_obs].max()
        keep_mask = (date_vals <= asof_ts) & stock_vals.isin(stocks)
        sub_idx = pd.MultiIndex.from_arrays(
            [date_vals[keep_mask], stock_vals[keep_mask]],
            names=["date", "stock_code"],
        )
        if not sub_idx.is_unique:
            raise ValueError(
                "Time-series preprocessing requires unique date and instrument keys"
            )
        if not len(sub_idx) or not active_cols:
            out_df = pd.DataFrame(columns=active_cols, index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]), dtype=float)
        else:
            sub = history.loc[keep_mask]
            out_df = pd.DataFrame({c: np.asarray(pd.to_numeric(sub[c], errors="coerce"), dtype=float) for c in active_cols}, index=sub_idx).dropna(how="all").sort_index()
        _copy_ts_axis_attrs(history, out_df, fallback_dates=date_vals[date_vals <= asof_ts])
        return out_df, asof_ts

    if hasattr(history, "get"):
        active_cols = (
            [c for c in factor_names if c in history]
            if factor_names is not None
            else sorted(k for k, v in history.items() if isinstance(v, pd.DataFrame))
        )
        parsed = {}
        for col_name in active_cols:
            wide = history[col_name]
            if not isinstance(wide, pd.DataFrame):
                raise ValueError("time_series_history_invalid: " + str(col_name))
            wide_idx = pd.DatetimeIndex(wide.index)
            if not wide_idx.is_unique:
                raise ValueError(
                    "Time-series preprocessing requires unique date and instrument keys"
                )
            parsed[col_name] = wide.set_axis(wide_idx, axis=0).sort_index()
        if asof is not None:
            ref_idx = next(
                (w.index for w in parsed.values() if not w.empty),
                next(
                    (w.index for w in parsed.values()),
                    pd.DatetimeIndex([]),
                ),
            )
            asof_ts = _align_timestamp_to_index(asof, ref_idx)
        else:
            max_dates = []
            for w in parsed.values():
                if w.empty:
                    continue
                numeric = w.apply(pd.to_numeric, errors="coerce")
                obs_mask = np.isfinite(np.asarray(numeric.values, dtype=float)).any(axis=1)
                if obs_mask.any():
                    max_dates.append(w.index[obs_mask].max())
            if not max_dates:
                return (
                    pd.DataFrame(
                        columns=active_cols,
                        index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]),
                        dtype=float,
                    ),
                    None,
                )
            asof_ts = max(max_dates)

        series_map = {}
        for col_name in active_cols:
            wide = parsed[col_name]
            col_asof = _align_timestamp_to_index(asof_ts, wide.index)
            wide = wide.loc[wide.index <= col_asof]
            if wide.empty:
                continue
            wide = wide.reindex(columns=stocks)
            numeric = wide.apply(pd.to_numeric, errors="coerce")
            arr = np.asarray(numeric.values, dtype=float)
            rows_i, cols_j = np.nonzero(~np.isnan(arr))
            if len(rows_i) == 0:
                continue
            idx = pd.MultiIndex.from_arrays(
                [wide.index.take(rows_i), wide.columns.take(cols_j)],
                names=["date", "stock_code"],
            )
            series_map[col_name] = pd.Series(arr[rows_i, cols_j], index=idx)

        if series_map:
            frame = pd.concat(series_map, axis=1).reindex(columns=active_cols).sort_index()
            frame.index = frame.index.set_names(["date", "stock_code"])
        else:
            frame = pd.DataFrame(columns=active_cols, index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]), dtype=float)
        wide_dates = None
        for w in parsed.values():
            w_sub = w.index[w.index <= _align_timestamp_to_index(asof_ts, w.index)]
            wide_dates = w_sub if wide_dates is None else wide_dates.union(w_sub)
        _copy_ts_axis_attrs(history, frame, fallback_dates=wide_dates)
        return frame, asof_ts

    raise ValueError("time_series_history_invalid: expected MultiIndex DataFrame or factor-panel mapping")


def _copy_ts_axis_attrs(src, dst, fallback_dates=None):
    attrs = getattr(src, "attrs", None) or {}
    for key in ("_ts_trading_dates", "_ts_session_map"):
        if attrs.get(key) is not None:
            dst.attrs[key] = attrs.get(key)
    if dst.attrs.get("_ts_trading_dates") is None:
        raw_dates = attrs.get("_ts_raw_dates")
        if raw_dates is not None and len(raw_dates):
            dst.attrs["_ts_raw_dates"] = tuple(raw_dates)
        elif fallback_dates is not None and len(fallback_dates):
            dst.attrs["_ts_raw_dates"] = tuple(t.isoformat() for t in pd.DatetimeIndex(fallback_dates).dropna().unique().sort_values())


def _extract_history_trading_dates(history, name, asof_ts, trading_dates=None, session_map=None):
    attrs = getattr(history, "attrs", None) or {}
    raw_td = trading_dates if trading_dates is not None else attrs.get("_ts_trading_dates")
    confirmed = raw_td is not None
    if raw_td is None:
        raw_td = attrs.get("_ts_raw_dates")
    if raw_td is None:
        if isinstance(history, pd.DataFrame) and isinstance(history.index, pd.MultiIndex):
            raw_td = history.index.get_level_values("date" if "date" in history.index.names else 0)
        elif hasattr(history, "get") and name in history and isinstance(history[name], pd.DataFrame):
            raw_td = history[name].index
        else:
            return None, confirmed
    sm = session_map if session_map is not None else attrs.get("_ts_session_map")
    td = _to_session_dates(raw_td, session_map=sm).dropna().unique().sort_values()
    if not len(td):
        return td, confirmed
    mapped_asof = _lookup_session_map(sm, asof_ts) if sm else None
    cutoff = _parse_session_scalar(mapped_asof or asof_ts) if isinstance(td, pd.DatetimeIndex) else _align_timestamp_to_index(asof_ts, td)
    return td[td <= cutoff], confirmed


def time_series_standardize_at_asof(
    raw_series,
    name,
    method,
    methods=None,
    history=None,
    asof=None,
    active_columns=None,
    trading_dates=None,
    session_map=None,
):
    """Evaluate causal time-series standardization at ``asof`` from strict prior history."""
    if history is None:
        raise ValueError(
            "time_series_history_required: " + str(name) + " (" + str(method) + ")"
        )
    window, min_periods = resolve_time_series_params(methods)
    max_staleness = resolve_ts_max_staleness(methods)
    _validate_time_series_params(method, window, min_periods, max_staleness=max_staleness)
    staleness_limit = _validate_ts_max_staleness(max_staleness, min_periods)
    if raw_series.empty:
        return raw_series.copy()
    if not raw_series.index.is_unique:
        raise ValueError("Time-series preprocessing requires unique instrument keys")
    current_vals = np.asarray(pd.to_numeric(raw_series, errors="coerce"), dtype=float)

    if isinstance(history, pd.DataFrame) and isinstance(history.index, pd.MultiIndex):
        if name not in history.columns:
            raise ValueError("model_features_missing: " + str(name))
    elif hasattr(history, "get"):
        if name not in history:
            raise ValueError(
                "time_series_history_required: " + str(name) + " (" + str(method) + ")"
            )
        if not isinstance(history[name], pd.DataFrame):
            raise ValueError("time_series_history_invalid: " + str(name))
    else:
        raise ValueError(
            "time_series_history_invalid: expected MultiIndex DataFrame or factor-panel mapping"
        )

    panel, asof_ts = _normalize_ts_history_panel(
        history, [name], raw_series.index, asof=asof
    )
    if asof_ts is None:
        return pd.Series(np.nan, index=raw_series.index, dtype=float)

    if not panel.empty and name in panel.columns:
        col = panel[name]
        col_dates = pd.DatetimeIndex(col.index.get_level_values("date"))
        asof_ts = _align_timestamp_to_index(asof_ts, col_dates)
        prior_col = col.loc[col_dates < asof_ts].replace([np.inf, -np.inf], np.nan).dropna()
    else:
        prior_col = pd.Series(
            dtype=float,
            index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]),
        )

    resolved_session_map = session_map if session_map is not None else (history.attrs.get("_ts_session_map") if hasattr(history, "attrs") else None)
    resolved_trading_dates, confirmed_dates = _extract_history_trading_dates(
        history, name, asof_ts, trading_dates=trading_dates, session_map=resolved_session_map,
    )
    current_idx = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex([asof_ts] * len(raw_series)), raw_series.index],
        names=["date", "stock_code"],
    )
    current_col = pd.Series(current_vals, index=current_idx)
    combined = current_col if prior_col.empty else pd.concat([prior_col, current_col])
    standardized = time_series_standardize(
        combined,
        method,
        window=window,
        min_periods=min_periods,
        max_staleness=max_staleness,
        trading_dates=resolved_trading_dates,
        session_map=resolved_session_map,
        _confirmed_dates=confirmed_dates,
    )
    return standardized.xs(asof_ts, level="date").reindex(raw_series.index)


def preprocess_cross_section_series(series, method, methods=None):
    cfg = methods if hasattr(methods, "get") else {}
    if method in (None, "", "none"):
        return series.copy()
    if method == "binning":
        return bin_series(series, cfg.get("_binning_n_bins", 5))
    percentile = (
        cfg.get("_winsorize_percentile", 0.025)
        if method in ("zscore", "winsorize_zscore")
        else 0.025
    )
    return preprocess_series(series, method, percentile)


# BEGIN LOCAL REPLAY
SIGNAL_MIN_SAMPLES_ATTR = "_signal_min_samples"


def preprocess_signal_series(series, method, methods, column=None):
    min_samples = series.attrs.get(SIGNAL_MIN_SAMPLES_ATTR, 0)
    if isinstance(min_samples, dict):
        min_samples = min_samples.get(series.name if column is None else column, 10)
    if method in ("zscore", "winsorize_zscore"):
        percentile = methods.get("_winsorize_percentile", 0.025)
        return preprocess_series(series, method, percentile, min_samples, zero_degenerate=False)
    if method == "raw_zscore":
        return preprocess_series(series, "residual_zscore")
    if method == "binning":
        cleaned = _sanitize_nonfinite(series)
        if cleaned.count() < min_samples:
            return cleaned.rank(pct=True)
        return preprocess_cross_section_series(cleaned, method, methods)
    return preprocess_cross_section_series(series, method, methods)
# END LOCAL REPLAY


def standardize_composite_scores(scores):
    valid = scores.dropna()
    if len(valid) > 1:
        standardized = (valid - valid.mean()) / (valid.std() + 1e-8)
        result = scores.copy()
        result.loc[valid.index] = standardized
        return result
    return scores


def valid_factor_mask(values, factor_names):
    cols = [name for name in factor_names if name in values.columns]
    if not cols:
        return pd.Series(False, index=values.index, dtype=bool)
    return values.reindex(columns=cols).notna().any(axis=1)


def model_for_date(models, asof, date_field="train_end", inclusive=False):
    key = str(asof)[:10]
    eligible = [
        m
        for m in models
        if str(m[date_field])[:10] < key
        or (inclusive and str(m[date_field])[:10] == key)
    ]
    return max(eligible, key=lambda m: str(m[date_field])) if eligible else None


def weighted_score(values, weights):
    unknown = set(weights) - set(values.columns)
    if unknown:
        raise ValueError("model_features_missing: " + ",".join(sorted(unknown)))
    w = pd.Series(weights, dtype=float).sort_index()
    if not np.isfinite(w.values).all():
        raise ValueError("model_weights_nonfinite")
    if w.empty or values.empty:
        return pd.Series(dtype=float, index=values.index[:0])
    valid = valid_factor_mask(values, w.index)
    if not valid.any():
        return pd.Series(dtype=float, index=values.index[:0])
    return (
        values.loc[valid]
        .reindex(columns=w.index)
        .fillna(0.0)
        .mul(w, axis=1)
        .sum(axis=1)
    )


def rank_scores(scores):
    frame = scores.dropna().rename("score").to_frame()
    frame.index = frame.index.rename(None)
    frame["stock"] = frame.index.astype(str)
    return frame.sort_values(
        ["score", "stock"], ascending=[False, True], kind="mergesort"
    ).index.tolist()


def selection_count(n_valid, top_k=None, top_pct=None):
    if n_valid <= 0:
        return 0
    count = (
        top_k
        if top_k is not None
        else (
            max(1, int((Decimal(str(n_valid)) * Decimal(str(top_pct)))
                       .to_integral_value(rounding=ROUND_FLOOR)))
            if top_pct is not None else 5
        )
    )
    if count < 0:
        raise ValueError("invalid_target_count")
    return min(int(count), n_valid)


def equal_target_weights(stocks, slots=None):
    unique = list(dict.fromkeys(stocks))
    denominator = len(unique) if slots is None else int(slots)
    if denominator < len(unique):
        raise ValueError("target_count_exceeds_slots")
    return {stock: 1.0 / denominator for stock in unique} if unique else {}


def bin_series(series, n_bins=5):
    series = _sanitize_nonfinite(series)
    if series.notna().sum() < n_bins:
        return series.rank(pct=True)
    bins = pd.qcut(series, q=n_bins, labels=False, duplicates="drop")
    return bins / bins.max() if bins.max() > 0 else series.rank(pct=True)


def linear_signal(
    raw, model, parent_scores=None, history=None, asof=None, trading_dates=None, session_map=None,
    # BEGIN LOCAL REPLAY
    signal_sample=None,
    # END LOCAL REPLAY
):
    """Frozen-model replay, using unified local/VectorBT synthesis semantics."""
    weights = model.get("weights", {}) if not model.get("blend_only", False) else {}
    blend = model.get("blend_weights", {})
    ratio = float(model.get("blend_with_original_ratio", 0.0))
    if not 0 <= ratio <= 1:
        raise ValueError("invalid_blend_ratio")
    if not weights and parent_scores is not None:
        if ratio <= 0:
            raise ValueError("parent-only bundle model requires a positive blend ratio")
        return parent_scores, None
    needed = set(weights) | (
        set(blend) if ratio > 0 and parent_scores is None else set()
    )
    missing = needed - set(raw.columns)
    if missing:
        raise ValueError("model_features_missing: " + ",".join(sorted(missing)))
    methods = model.get("standardization_method", {})
    # BEGIN LOCAL REPLAY
    trade_index = raw.index
    if signal_sample is not None and weights and model.get("postprocess_cs_standardize", True):
        raw = signal_sample[raw.columns]
    # Dated linear models replay fixed weights or Lasso's direct prediction transform.
    signal_transform = (
        preprocess_cross_section_series if model.get("train_end") is not None else preprocess_signal_series
    )
    # END LOCAL REPLAY
    pre_fill = pd.DataFrame(index=raw.index)
    standardize = model.get("standardize", True)
    needed_sorted = sorted(needed)
    for name in needed_sorted:
        method = resolve_preprocess_method(methods, name, default="zscore")
        if not standardize:
            values = raw[name]
        elif method in TIME_SERIES_METHODS:
            values = time_series_standardize_at_asof(
                raw[name],
                name,
                method,
                methods,
                history=history,
                asof=asof,
                active_columns=needed_sorted,
                trading_dates=trading_dates,
                session_map=session_map,
            )
        # BEGIN LOCAL REPLAY
        elif signal_sample is not None and method != "none":
            values = signal_transform(signal_sample[name], method, methods)
        # END LOCAL REPLAY
        else:
            values = preprocess_cross_section_series(raw[name], method, methods)
        pre_fill[name] = values
    valid_any = valid_factor_mask(pre_fill, needed)
    processed = pre_fill.copy()
    if valid_any.any():
        processed.loc[valid_any] = processed.loc[valid_any].fillna(0.0)
    if weights:
        score = weighted_score(pre_fill, weights)
        raw_intercept = model.get("intercept", 0.0)
        if isinstance(raw_intercept, bool):
            raise ValueError("model_intercept_nonfinite")
        intercept = float(0.0 if raw_intercept is None else raw_intercept)
        if not np.isfinite(intercept):
            raise ValueError("model_intercept_nonfinite")
        if intercept != 0.0:
            score = score + intercept
        if model.get("postprocess_cs_standardize", True):
            score = standardize_composite_scores(score)
    else:
        score = pd.Series(dtype=float, index=raw.index[:0])
    # BEGIN LOCAL REPLAY
    if signal_sample is not None:
        raw = raw.reindex(trade_index)
        pre_fill = pre_fill.reindex(trade_index)
        score = score.loc[score.index.isin(trade_index)]
        processed = processed.reindex(trade_index)
    # END LOCAL REPLAY
    if ratio > 0 and parent_scores is not None:
        parent = parent_scores.reindex(raw.index).dropna()
        if parent.empty:
            raise ValueError("parent baseline has no residual-score overlap")
        score = score.reindex(parent.index).fillna(0.0) * (1 - ratio) + parent * ratio
    elif ratio > 0 and blend:
        blend_score = weighted_score(pre_fill, blend)
        if weights:
            combined_idx = raw.index[
                valid_factor_mask(pre_fill, weights)
                | valid_factor_mask(pre_fill, blend)
            ]
            score = (
                score.reindex(combined_idx).fillna(0.0) * (1 - ratio)
                + blend_score.reindex(combined_idx).fillna(0.0) * ratio
            )
        else:
            score = blend_score * ratio
    return score, processed


def input_digest(frame):
    import hashlib

    values = frame.sort_values(["date", "code"], kind="mergesort").copy()
    values["date"] = pd.to_datetime(values.date).dt.strftime("%Y-%m-%d %H:%M:%S")
    observed_fields = [c for c in ("open", "high", "low", "close", "volume") if c in values]
    if observed_fields:
        empty = values[observed_fields].isna().all(axis=1)
        if "money" in values:
            empty &= values.money.isna() | values.money.eq(0)
        # Local storage uses zero turnover / placeholder factors for empty
        # paused bars; JQ returns NaN. Preserve raw evidence and canonicalize
        # only those empty bars, never observed prices or positive turnover.
        for column in ("money", "factor"):
            if column in values:
                values.loc[empty, column] = float("nan")
    # Adjustment coefficients have a provider-specific absolute base. Compare
    # their relative path at the request anchor; retained inputs keep raw bytes.
    if "factor" in values:
        factors = values["factor"].astype("float64")
        values["factor"] = factors / factors.groupby(values["code"]).transform("last")
    for column in values:
        if pd.api.types.is_numeric_dtype(values[column]):
            # Eight significant digits stay stricter than the 1e-6 comparison
            # tolerance while ignoring provider/PIT roundoff (~1e-12). This
            # canonicalizes evidence only; calculation frames remain unchanged.
            # Fixed scientific precision also avoids old Python's differing
            # removal of trailing zeros in general-format exponent notation.
            values[column] = values[column].map(
                lambda value: (
                    None
                    if pd.isna(value)
                    else (format(float(value), ".7e") if value else "0")
                )
            )
    return hashlib.sha256(
        values.reindex(sorted(values.columns), axis=1)
        .to_json(orient="split", index=False)
        .encode("utf-8")
    ).hexdigest()


def snapshot_records(fingerprint, day, stage, values):
    import json

    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if hasattr(value, "item"):
            return clean(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    items = sorted(values.items())
    for offset in range(0, len(items), 10):
        yield json.dumps(
            {
                "fingerprint": fingerprint,
                "date": str(day)[:10],
                "stage": stage,
                "key": "__batch__:%d" % (offset // 10),
                "value": {
                    str(key): clean(value) for key, value in items[offset : offset + 10]
                },
            },
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )


def signal_snapshot(
    fingerprint,
    day,
    factor_date,
    pool,
    raw,
    processed,
    scores,
    targets,
    input_hashes=None,
    target_slots=None,
    target_weights=None,
):
    stages = {
        "inputs": {"pool": sorted(pool), "asof": str(factor_date)[:10]},
        "factor": raw.to_dict("index"),
        "score": scores.to_dict(),
        "targets": {
            "weights": equal_target_weights(targets, target_slots) if target_weights is None else target_weights,
            "ranking": rank_scores(scores),
        },
    }
    if input_hashes is not None:
        stages["inputs"]["input_signatures"] = input_hashes
        stages["inputs"]["signature_rule"] = "pit_relative_empty_bars_8_significant_scientific"
    if processed is not None:
        stages["preprocess"] = processed.to_dict("index")
    for stage, values in stages.items():
        for line in snapshot_records(fingerprint, day, stage, values):
            yield line
