"""Pure vectorized panel normalization and cross-sectional/causal ops."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence, TypeVar

import numpy as np
import pandas as pd

from utils.numba_compat import njit, prange

if TYPE_CHECKING:
    from utils.factor_base import FactorBase
    from utils.slots.contracts import CalendarSlot
    pass  # Keep the block valid after the cloud inliner strips project imports.

FrameOrSeries = TypeVar("FrameOrSeries", pd.DataFrame, pd.Series)

DEFAULT_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "open": ("open", "open_price", "price_open", "adj_open"),
    "high": ("high", "high_price", "price_high", "adj_high"),
    "low": ("low", "low_price", "price_low", "adj_low"),
    "close": ("close", "close_price", "price_close", "adj_close"),
    "volume": ("volume", "vol", "trade_volume", "turnover_volume"),
    "money": ("money", "amt", "amount", "trade_amount", "turnover_amount", "turnover"),
}


def _as_datetime(series: pd.Series) -> pd.Series:
    """Parse datetime series with a fast path when already datetime64."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, format="mixed", errors="coerce")


def _to_float_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Coerce a wide panel to float64 with +/-inf replaced by NaN."""
    if panel.empty:
        return panel.astype(np.float64)
    if all(pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_bool_dtype(dt) for dt in panel.dtypes):
        arr = panel.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return pd.DataFrame(arr, index=panel.index, columns=panel.columns)
    return panel.apply(pd.to_numeric, errors="coerce").astype(np.float64).replace([np.inf, -np.inf], np.nan)


def _valid_scale(
    scale: FrameOrSeries,
    center: FrameOrSeries,
    epsilon: float | None,
) -> FrameOrSeries:
    """Mask zero or numerically degenerate dispersion in a scale-free manner by default."""
    if epsilon is not None:
        return scale.where(np.isfinite(scale) & (scale > epsilon))
    return scale.where(np.isfinite(scale) & (scale > 0.0) & (scale > center.abs() * 1e-12))


def _extract_valid_keys(
    data: pd.DataFrame,
    *,
    date_col: str = "date",
    code_col: str = "code",
    normalize_date: bool = True,
) -> pd.DataFrame | None:
    """Parse date/code keys (supporting stock_code alias) and filter invalid rows."""
    if date_col not in data.columns:
        return None
    code_src = (
        data[code_col]
        if code_col in data.columns
        else data["stock_code"]
        if code_col == "code" and "stock_code" in data.columns
        else None
    )
    if code_src is None:
        return None

    dates = _as_datetime(data[date_col])
    if normalize_date:
        dates = dates.dt.normalize()
    raw_code = code_src.where(code_src.notna(), np.nan)
    codes = raw_code.astype(str).str.strip().where(raw_code.notna(), "")
    valid = dates.notna() & codes.ne("") & codes.ne("nan") & codes.ne("None")
    return pd.DataFrame({date_col: dates.loc[valid], code_col: codes.loc[valid]}, index=data.index[valid])


def coalesce_numeric(data: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    """Return the first finite numeric column alias per row."""
    values = pd.Series(np.nan, index=data.index, dtype=np.float64)
    for column in candidates:
        if column not in data.columns:
            continue
        candidate = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        values = values.where(values.notna(), candidate.astype(np.float64))
    return values


def normalise_daily_panel(
    data: pd.DataFrame | None,
    *,
    field_aliases: Mapping[str, Sequence[str]] | None = None,
    positive_fields: Sequence[str] = ("open", "high", "low", "close"),
    non_negative_fields: Sequence[str] = ("volume", "money"),
    epsilon: float = 0.0,
) -> pd.DataFrame:
    """Normalise raw daily long-panel rows deterministically without forward/back fill."""
    if field_aliases is not None:
        aliases = dict(field_aliases)
    elif data is None or data.empty:
        aliases = {}
    else:
        aliases = {k: v for k, v in DEFAULT_FIELD_ALIASES.items() if any(c in data.columns for c in v)}

    columns = ["date", "code", *aliases.keys()]
    if data is None or data.empty:
        return pd.DataFrame(columns=columns)
    work = data.reset_index(drop=True)
    keys = _extract_valid_keys(work, normalize_date=True)
    if keys is None or keys.empty:
        return pd.DataFrame(columns=columns)

    sliced = work.loc[keys.index]
    pos_set, non_neg_set = set(positive_fields), set(non_negative_fields)
    for field, candidates in aliases.items():
        series = coalesce_numeric(sliced, candidates)
        if field in pos_set:
            series = series.where(series > epsilon)
        elif field in non_neg_set:
            series = series.where(series >= 0.0)
        keys[field] = series

    return keys.sort_values(["date", "code"], kind="mergesort").drop_duplicates(["date", "code"], keep="last").reset_index(drop=True)


def pivot_panel_field(
    panel: pd.DataFrame | None,
    value_col: str,
    *,
    date_col: str = "date",
    code_col: str = "code",
) -> pd.DataFrame:
    """Pivot a long panel into a sorted wide (date x code) float64 matrix."""
    if panel is None or panel.empty or value_col not in panel.columns:
        return pd.DataFrame()
    work_in = panel.reset_index(drop=True)
    keys = _extract_valid_keys(work_in, date_col=date_col, code_col=code_col, normalize_date=True)
    if keys is None or keys.empty:
        return pd.DataFrame()

    keys[value_col] = pd.to_numeric(work_in.loc[keys.index, value_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    work = keys.sort_values([date_col, code_col], kind="mergesort").drop_duplicates([date_col, code_col], keep="last")
    wide = work.pivot(index=date_col, columns=code_col, values=value_col).astype(np.float64)
    wide.index.name = "date"
    wide.columns.name = "code"
    return wide.sort_index(kind="mergesort").sort_index(axis=1, kind="mergesort")


def _calculate_observed_columns(core, fields, present, minimum, args):
    result = np.full((present.shape[1], present.shape[0]), np.nan)
    for column in prange(present.shape[1]):
        rows = np.flatnonzero(present[:, column])
        if len(rows) < minimum:
            continue
        if len(fields) == 1:
            values = core(fields[0][rows, column], *args)
        elif len(fields) == 2:
            values = core(fields[0][rows, column], fields[1][rows, column], *args)
        elif len(fields) == 3:
            values = core(fields[0][rows, column], fields[1][rows, column], fields[2][rows, column], *args)
        else:
            values = core(fields[0][rows, column], fields[1][rows, column],
                          fields[2][rows, column], fields[3][rows, column], *args)
        result[column, rows] = values
    return result.T


_parallel_observed_columns = njit(parallel=True)(_calculate_observed_columns)


def calculate_observed_panel(
    data, core, fields, minimum, *args, forward_fill=(), zero_invalid=(),
    date_slice=slice(None), finite_only=True,
):
    """Apply a daily legacy kernel to each stock's actual input rows in date order."""
    if not 1 <= len(fields) <= 4:
        raise ValueError("calculate_observed_panel requires 1 to 4 fields")
    if len(data) < minimum or not set(fields).issubset(data.columns):
        return pd.DataFrame()
    # Pivot the source positions once so every field uses the same deduplicated keys.
    observed = pivot_panel_field(data.assign(_row=np.arange(1, len(data) + 1)), "_row")
    if len(observed) < minimum or observed.empty:
        return pd.DataFrame()
    offsets = observed.fillna(0).to_numpy(dtype=np.intp)
    inputs = []
    for field in fields:
        source = pd.to_numeric(data[field], errors="coerce").astype(np.float64).values
        panel = np.concatenate(([np.nan], source))[offsets]
        if field in forward_fill:
            panel = pd.DataFrame(panel).ffill().to_numpy()
        elif field in zero_invalid:
            panel = np.where(np.isfinite(panel), panel, 0.0)
        inputs.append(np.asfortranarray(panel))
    run = _parallel_observed_columns if hasattr(core, "py_func") else _calculate_observed_columns
    values = run(core, tuple(inputs), np.asfortranarray(offsets != 0), minimum, args)
    if finite_only:
        values[~np.isfinite(values)] = np.nan
    result = pd.DataFrame(values, index=observed.index, columns=observed.columns)
    result = result.loc[date_slice].dropna(how="all").dropna(axis=1, how="all")
    return pd.DataFrame() if result.empty else result


def build_daily_wide_panel(
    data: pd.DataFrame,
    fields: Sequence[str],
    *,
    calendar: "CalendarSlot",
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    codes: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Align daily values and observed, unpaused bars to the declared slot axes."""
    dates = calendar.sessions(start_date, end_date).rename("date")
    columns = pd.Index(sorted(set(codes)), name="code", dtype=object)
    required = list(dict.fromkeys([*fields, "paused"]))
    if data.empty:
        values = pd.DataFrame(columns=required, index=pd.MultiIndex.from_arrays([[], []], names=["date", "code"]))
    else:
        work = data.reset_index(drop=True)
        keys = _extract_valid_keys(work)
        if keys is None:
            raise ValueError("Daily panel requires date and code columns")
        keys = keys.loc[keys["date"].isin(dates) & keys["code"].isin(columns)]
        keys = keys.drop_duplicates(["date", "code"], keep="last")
        values = work.loc[keys.index, required]
        values.index = pd.MultiIndex.from_arrays([keys["date"], keys["code"]], names=["date", "code"])

    def align(series: pd.Series) -> pd.DataFrame:
        return series.unstack("code").reindex(index=dates, columns=columns)

    panels = {field: align(pd.to_numeric(values[field])).astype(np.float64) for field in fields}
    paused = values["paused"]
    unpaused = pd.to_numeric(paused, errors="coerce").eq(0)
    if pd.api.types.is_string_dtype(paused.dtype):
        unpaused |= paused.astype("string").str.strip().str.lower().isin(("false", "f", "no", "n"))
    tradable = align(unpaused).eq(True).fillna(False).astype(bool)
    calendar_hash = calendar.calendar_hash
    for frame in (*panels.values(), tradable):
        frame.attrs["calendar_hash"] = calendar_hash
    return panels, tradable


def build_factor_daily_wide_panel(
    factor: FactorBase,
    data: pd.DataFrame,
    fields: Sequence[str],
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Project daily A-share calculation input and apply the factor's active stock pool."""
    if not factor._uses_legacy_panel_adapter or factor._frequency_route.frequency.kind != "session":
        raise ValueError("Daily wide panels require the daily A-share panel route")
    end = pd.Timestamp(end_date or factor.end_date)
    as_of = data.attrs.get("pit_as_of")
    if as_of is not None:
        end = min(end, pd.Timestamp(as_of).normalize())
    panels, tradable = build_daily_wide_panel(
        data, fields, calendar=factor.slot.calendar, start_date=start_date or factor.start_date,
        end_date=end, codes=factor.all_stocks,
    )
    if factor.stock_pools_by_period is None:
        mask = factor._apply_dynamic_pool_to_factor_df(tradable).eq(True)
    else:
        mask = pd.DataFrame(False, index=tradable.index, columns=tradable.columns)
        # The unfiltered evaluation route disables output filtering, not PIT membership.
        for first, end_exclusive, stocks in factor._parse_stock_pool_intervals(factor.stock_pools_by_period):
            left = tradable.index.searchsorted(first)
            right = len(tradable.index) if end_exclusive is None else tradable.index.searchsorted(end_exclusive)
            members = tradable.columns.get_indexer(tradable.columns.intersection(stocks))
            mask.iloc[left:right, members] = tradable.iloc[left:right, members]
    mask.attrs = tradable.attrs.copy()
    return panels, mask


def build_native_daily_wide_panel(factor: FactorBase, data: pd.DataFrame, fields: Sequence[str], *, start_date: str | pd.Timestamp | None = None, end_date: str | pd.Timestamp | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Project non-legacy MarketSlot daily input onto the declared calendar grid with explicit pool mask."""
    if getattr(factor, "slot", None) is None:
        raise ValueError("build_native_daily_wide_panel requires a bound MarketSlot")
    from utils.session_calendar import calendar_timezone

    as_of = data.attrs.get("pit_as_of")
    saved_attrs = data.attrs
    if saved_attrs:
        data.attrs = {}
        try:
            work = data.copy()
        finally:
            data.attrs = saved_attrs
    else:
        work = data.copy()
    work.attrs = {}
    if not work.empty:
        if "date" not in work.columns and "session_id" in work.columns:
            work["date"] = pd.to_datetime(work["session_id"])
        if "code" not in work.columns and "instrument_id" in work.columns:
            work["code"] = work["instrument_id"]
        if "paused" not in work.columns:
            work["paused"] = ~work["observed"].astype(bool) if "observed" in work.columns else False
        elif "observed" in work.columns:
            fill_val = True if pd.api.types.is_bool_dtype(work["paused"]) else 1
            work["paused"] = work["paused"].where(work["observed"].astype(bool), fill_val)
    end = pd.Timestamp(end_date or factor.end_date).normalize()
    if as_of is not None:
        as_of_ts = pd.Timestamp(as_of)
        if as_of_ts.tzinfo is not None:
            as_of_ts = as_of_ts.tz_convert(calendar_timezone(factor.slot.calendar)).tz_localize(None)
        end = min(end, as_of_ts.normalize())
    if not work.empty and "date" in work.columns and pd.notna(max_obs := pd.to_datetime(work["date"], errors="coerce").dropna().max()):
        end = min(end, pd.Timestamp(max_obs).normalize())
    codes = factor.all_stocks or (sorted(work["code"].dropna().astype(str).unique().tolist()) if not work.empty and "code" in work.columns else None)
    panels, tradable = build_daily_wide_panel(work, fields, calendar=factor.slot.calendar, start_date=start_date or factor.start_date, end_date=end, codes=codes)
    if not getattr(factor, "use_dynamic_pool", False):
        mask = tradable.eq(True)
    elif factor.stock_pools_by_period is None:
        mask = factor._apply_dynamic_pool_to_factor_df(tradable).eq(True)
    else:
        mask = pd.DataFrame(False, index=tradable.index, columns=tradable.columns)
        for first, end_exclusive, stocks in factor._parse_stock_pool_intervals(factor.stock_pools_by_period):
            left, right = tradable.index.searchsorted(first), len(tradable.index) if end_exclusive is None else tradable.index.searchsorted(end_exclusive)
            mask.iloc[left:right, tradable.columns.get_indexer(tradable.columns.intersection(stocks))] = tradable.iloc[left:right, tradable.columns.get_indexer(tradable.columns.intersection(stocks))]
    mask.attrs = tradable.attrs.copy()
    return panels, mask


def safe_div(numerator: FrameOrSeries, denominator: FrameOrSeries | float, *, epsilon: float = 0.0) -> FrameOrSeries:
    """Divide without zero-division or inf; masks non-finite/zero denominators (scale-free by default)."""
    num = numerator.replace([np.inf, -np.inf], np.nan)
    if np.isscalar(denominator):
        val = float(denominator)
        invalid = (not np.isfinite(val)) or (abs(val) <= epsilon if epsilon > 0.0 else val == 0.0)
        return num * np.nan if invalid else (num / val).replace([np.inf, -np.inf], np.nan)
    denom = denominator.replace([np.inf, -np.inf], np.nan)
    nz = (denom.abs() > epsilon) if epsilon > 0.0 else (denom != 0.0)
    return num.div(denom.where(np.isfinite(denom) & nz)).replace([np.inf, -np.inf], np.nan)


def cs_rank(panel: pd.DataFrame, *, pct: bool = True) -> pd.DataFrame:
    """Cross-sectional ascending average rank per date row, keeping NaNs intact."""
    work = _to_float_frame(panel)
    if work.empty:
        return work
    ranked = work.sort_index(axis=1, kind="mergesort").rank(
        axis=1, method="average", pct=pct, ascending=True, na_option="keep"
    )
    return ranked.reindex(columns=panel.columns)


def cs_zscore(
    panel: pd.DataFrame,
    *,
    robust: bool = False,
    winsor_limit: float | None = None,
    epsilon: float | None = None,
) -> pd.DataFrame:
    """Causal cross-sectional z-score (or median/MAD when robust=True) per date row."""
    if winsor_limit is not None and (not np.isfinite(winsor_limit) or winsor_limit < 0.0 or winsor_limit >= 0.5):
        raise ValueError("winsor_limit must satisfy 0.0 <= winsor_limit < 0.5")

    work = _to_float_frame(panel)
    if work.empty:
        return work
    if winsor_limit is not None and winsor_limit > 0.0:
        work = work.clip(lower=work.quantile(winsor_limit, axis=1), upper=work.quantile(1.0 - winsor_limit, axis=1), axis=0)

    row_non_const = work.max(axis=1, skipna=True) > work.min(axis=1, skipna=True)
    if robust:
        center = work.median(axis=1, skipna=True)
        scale = work.sub(center, axis=0).abs().median(axis=1, skipna=True) * 1.4826
    else:
        center = work.mean(axis=1, skipna=True)
        scale = work.std(axis=1, ddof=1, skipna=True)

    valid_scale = _valid_scale(scale.where(row_non_const), center, epsilon)
    return work.sub(center, axis=0).div(valid_scale, axis=0).where(work.notna()).replace([np.inf, -np.inf], np.nan)


def _window_zscore(win: np.ndarray, epsilon: float | None) -> np.ndarray:
    """Compute per-window z-scores via power-of-2 frexp/ldexp scaling and reference shifting."""
    w_min, w_max = win.min(axis=-1), win.max(axis=-1)
    max_abs = np.max(np.abs(win), axis=-1)
    _, exp_w = np.frexp(np.where(np.isfinite(max_abs) & (max_abs > 0.0), max_abs, 1.0))
    u = np.ldexp(win, -exp_w[..., None])
    ref = u[..., 0]
    shifted = u - ref[..., None]
    rel_mean = shifted.mean(axis=-1)
    diff = shifted - rel_mean[..., None]
    u_std = np.sqrt(np.sum(diff * diff, axis=-1) / (win.shape[-1] - 1))
    valid = (w_max > w_min) & np.isfinite(u_std) & (u_std > 0.0)
    if epsilon is not None:
        with np.errstate(over="ignore"):
            valid = valid & (u_std > np.ldexp(epsilon, -exp_w))
    else:
        valid = valid & (u_std > np.abs(ref + rel_mean) * 1e-12)
    out = np.full(u_std.shape, np.nan, dtype=np.float64)
    np.divide(diff[..., -1], u_std, out=out, where=valid)
    return out


def ts_zscore(
    panel: pd.DataFrame,
    window: int,
    *,
    min_periods: int | None = None,
    epsilon: float | None = None,
) -> pd.DataFrame:
    """Causal rolling time-series z-score ordered by index and reset across NaN gaps."""
    from numpy.lib.stride_tricks import sliding_window_view

    if window < 1:
        raise ValueError("window must be >= 1")
    eff_min = window if min_periods is None else int(min_periods)
    if eff_min < 1 or eff_min > window:
        raise ValueError("min_periods must satisfy 1 <= min_periods <= window")

    work = _to_float_frame(panel)
    if work.empty or window == 1:
        return work * np.nan if not work.empty else work

    order = None if work.index.is_monotonic_increasing else work.index.argsort(kind="mergesort")
    ordered = (work if order is None else work.iloc[order]).reset_index(drop=True)
    req_min = max(2, eff_min)
    arr = ordered.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = arr.shape
    if n_rows < req_min:
        return work * np.nan

    valid = np.isfinite(arr)
    if valid.all():
        run_len = np.broadcast_to(np.arange(1, n_rows + 1, dtype=np.intp)[:, None], (n_rows, n_cols))
    else:
        row_idx = np.arange(n_rows, dtype=np.intp)[:, None]
        run_len = row_idx - np.maximum.accumulate(np.where(valid, -1, row_idx), axis=0)

    out_arr = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows >= window:
        windows = sliding_window_view(arr, window_shape=window, axis=0)
        chunk_rows = max(1, 4_000_000 // max(1, n_cols * window))
        for r0 in range(0, n_rows - window + 1, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows - window + 1)
            dst = slice(r0 + window - 1, r1 + window - 1)
            np.copyto(out_arr[dst], _window_zscore(windows[r0:r1], epsilon), where=run_len[dst] >= window)

    for k in range(req_min, min(window, n_rows + 1)):
        rows, cols = np.nonzero(run_len == k)
        if rows.size:
            idx = rows[:, None] - np.arange(k - 1, -1, -1)[None, :]
            out_arr[rows, cols] = _window_zscore(arr[idx, cols[:, None]], epsilon)

    if order is None:
        return pd.DataFrame(out_arr, index=work.index, columns=work.columns)

    restored = np.empty(out_arr.shape, dtype=np.float64)
    restored[order] = out_arr
    return pd.DataFrame(restored, index=work.index, columns=work.columns)
