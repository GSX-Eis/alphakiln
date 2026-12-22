"""Single-factor 4-mode cross-sectional neutralization sharing factor_ops FWL kernels."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .factor_ops import neutralize_market_features, winsorize_neutralization_sample
from .pool_manager import INDUSTRY_FEATURE, MARKET_CAP_FEATURE

NEUTRALIZATION_MODES: tuple[str, ...] = ("raw", "industry", "market_cap", "both")
DEFAULT_SAMPLE_SCOPE = "pool_intersect_tradable"
_FACTOR_COL = "factor"


def validate_neutralization_modes(modes: Sequence[str] | None) -> tuple[str, ...]:
    """Validate requested neutralization modes and return them in canonical order."""
    if modes is None:
        return NEUTRALIZATION_MODES
    if not isinstance(modes, Sequence) or isinstance(modes, (str, bytes)):
        raise ValueError("neutralization modes must be a sequence of mode names")
    requested = list(modes)
    if not requested:
        raise ValueError("neutralization modes must not be empty")
    unknown = [m for m in requested if m not in NEUTRALIZATION_MODES]
    if unknown:
        raise ValueError(f"Unsupported neutralization modes {unknown!r}; allowed={NEUTRALIZATION_MODES}")
    req_set = set(requested)
    return tuple(m for m in NEUTRALIZATION_MODES if m in req_set)


def build_neutralization_metadata(
    mode: str, *, winsorize_method: str = "quantile", winsorize_percentile: float = 0.025,
    mad_n: float = 3.0, min_group: int | None = 5, industry_missing: str = "unknown",
    min_stocks: int = 100, sample_scope: str = DEFAULT_SAMPLE_SCOPE, exposure_revision: str | None = None,
) -> dict[str, Any]:
    """Build structured neutralization provenance metadata for bar_evaluation_runs."""
    if mode not in NEUTRALIZATION_MODES:
        raise ValueError(f"Unsupported neutralization mode {mode!r}; allowed={NEUTRALIZATION_MODES}")
    is_raw = mode == "raw"
    return {
        "mode": mode, "winsorize_method": None if is_raw else winsorize_method,
        "winsorize_percentile": float(winsorize_percentile) if (not is_raw and winsorize_method == "quantile") else None,
        "mad_n": float(mad_n) if (not is_raw and winsorize_method == "mad") else None,
        "min_group": None if is_raw else min_group, "industry_missing": None if is_raw else industry_missing,
        "min_stocks": None if is_raw else int(min_stocks), "sample_scope": sample_scope,
        "lag_exposures": False, "exposure_revision": exposure_revision,
    }


def _normalize_dates(index: pd.Index, name: str) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.to_datetime(index)).normalize()
    if dates.hasnans or dates.tz is not None:
        raise ValueError(f"{name} dates must be valid and timezone-naive")
    if not dates.is_unique:
        raise ValueError(f"{name} dates must be unique")
    return dates.as_unit("ns")


def _multiindex_mask_wide(keys: pd.MultiIndex, index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    arr = np.zeros((len(index), len(columns)), dtype=bool)
    if len(keys) and len(index) and len(columns):
        r_idx = index.get_indexer(pd.DatetimeIndex(pd.to_datetime(keys.get_level_values(0))).normalize().as_unit("ns"))
        c_idx = columns.get_indexer(keys.get_level_values(1))
        valid = (r_idx >= 0) & (c_idx >= 0)
        arr[r_idx[valid], c_idx[valid]] = True
    return pd.DataFrame(arr, index=index, columns=columns, dtype=bool)


def _build_sample_mask_wide(
    index: pd.DatetimeIndex, columns: pd.Index,
    pool_mask: pd.DataFrame | pd.MultiIndex | None, tradable_rows: pd.MultiIndex | None,
) -> pd.DataFrame:
    mask = pd.DataFrame(True, index=index, columns=columns, dtype=bool)
    if isinstance(pool_mask, pd.DataFrame):
        pool_norm = pool_mask.copy()
        pool_norm.index = _normalize_dates(pool_norm.index, "pool_mask")
        mask &= pool_norm.reindex(index=index, columns=columns, fill_value=False).fillna(False).astype(bool)
    elif isinstance(pool_mask, pd.MultiIndex):
        mask &= _multiindex_mask_wide(pool_mask, index, columns)
    elif pool_mask is not None:
        raise TypeError("pool_mask must be a DataFrame, MultiIndex, or None")
    if tradable_rows is not None:
        mask &= _multiindex_mask_wide(tradable_rows, index, columns)
    return mask


def _align_industry_snapshots(
    industry_wide: pd.DataFrame | None, dates: pd.DatetimeIndex, stocks: pd.Index,
) -> pd.DataFrame | None:
    """Align snapshot_close industry rows onto signal dates without cross-snapshot carry-forward."""
    if industry_wide is None or industry_wide.empty:
        return None
    snap = industry_wide.copy()
    snap.index = _normalize_dates(snap.index, "industry_wide")
    snap = snap.sort_index().reindex(columns=stocks)
    pos = np.searchsorted(snap.index.asi8, dates.asi8, side="right") - 1
    out = np.full((len(dates), len(stocks)), np.nan, dtype=object)
    valid = pos >= 0
    if valid.any():
        out[valid] = snap.to_numpy(dtype=object)[pos[valid]]
    return pd.DataFrame(out, index=dates, columns=stocks, dtype=object)


class _SignalDateCalendar:
    def __init__(self, dates: pd.DatetimeIndex) -> None:
        self._dates, self.calendar_id, self.timezone = pd.DatetimeIndex(sorted(dates.unique())), "signal_dates", "Asia/Shanghai"

    def bar_grid(self, frequency: Any, start: Any = None, end: Any = None, **_kwargs: Any) -> pd.DataFrame:
        del frequency
        sel = self._dates
        if start is not None:
            sel = sel[sel >= pd.Timestamp(start).normalize()]
        if end is not None:
            sel = sel[sel <= pd.Timestamp(end).normalize()]
        ts = sel.tz_localize(self.timezone).tz_convert("UTC") + pd.Timedelta(hours=15)
        return pd.DataFrame({"session_id": sel.strftime("%Y-%m-%d"), "timestamp_utc": ts.astype("datetime64[ns, UTC]")})


class _PreloadedAuxSlot:
    """Minimal read-only slot view serving preloaded daily exposures to factor_ops."""
    slot_id, bar_feed = "preloaded_neutralization", None

    def __init__(self, dates: pd.DatetimeIndex, cap_wide: pd.DataFrame | None, ind_wide: pd.DataFrame | None) -> None:
        self.calendar = _SignalDateCalendar(dates)
        self._frames = {MARKET_CAP_FEATURE: cap_wide, INDUSTRY_FEATURE: ind_wide}

    def read_aux_features(self, grid: pd.DataFrame, *, features: Sequence[str]) -> pd.DataFrame:
        if grid.empty or not features:
            return pd.DataFrame(columns=["session_id", "timestamp_utc", "instrument_id", "available_at_utc", *features])
        out = grid[["session_id", "timestamp_utc", "instrument_id"]].copy()
        out["available_at_utc"] = out["timestamp_utc"]
        grid_dates = pd.DatetimeIndex(pd.to_datetime(out["session_id"])).as_unit("ns")
        grid_insts = out["instrument_id"].to_numpy()
        for feat in features:
            wide = self._frames.get(feat)
            if wide is None or wide.empty:
                out[feat] = np.nan
                continue
            r_idx, c_idx = wide.index.get_indexer(grid_dates), wide.columns.get_indexer(grid_insts)
            valid = (r_idx >= 0) & (c_idx >= 0)
            vals = np.full(len(out), np.nan, dtype=(float if all(pd.api.types.is_numeric_dtype(dt) for dt in wide.dtypes) else object))
            if valid.any():
                vals[valid] = wide.to_numpy()[r_idx[valid], c_idx[valid]]
            out[feat] = vals
        return out


def generate_neutralized_variants(
    factor_df: pd.DataFrame, *, modes: Sequence[str] | None = None,
    pool_mask: pd.DataFrame | pd.MultiIndex | None = None, tradable_rows: pd.MultiIndex | None = None,
    market_cap_wide: pd.DataFrame | None = None, industry_wide: pd.DataFrame | None = None,
    winsorize_method: str = "quantile", winsorize_percentile: float = 0.025, mad_n: float = 3.0,
    min_group: int | None = 5, industry_missing: str = "unknown", min_stocks: int = 100, on_missing_aux: str = "skip",
) -> dict[str, pd.DataFrame]:
    """Generate aligned wide factor variants on a unified pool ∩ tradable sample grid."""
    requested = validate_neutralization_modes(modes)
    if factor_df.empty:
        return {m: factor_df.astype(float).copy() for m in requested}
    if tradable_rows is None:
        raise ValueError("tradable_rows must be provided for non-empty factor_df (pass an empty MultiIndex for zero tradable rows)")
    if industry_missing != "unknown":
        raise ValueError("single-factor neutralization requires industry_missing='unknown'")
    if not factor_df.columns.is_unique:
        raise ValueError("factor_df columns must be unique")
    orig_index, orig_columns = factor_df.index, factor_df.columns
    norm_dates = _normalize_dates(orig_index, "factor_df")
    values = factor_df.to_numpy(dtype=float, na_value=np.nan)
    sample_arr = _build_sample_mask_wide(norm_dates, orig_columns, pool_mask, tradable_rows).to_numpy(dtype=bool)
    raw_arr = np.where(sample_arr, values, np.nan)
    variants: dict[str, pd.DataFrame] = {}
    if "raw" in requested:
        variants["raw"] = pd.DataFrame(raw_arr.copy(), index=orig_index, columns=orig_columns, dtype=float)
    neu_modes = [m for m in requested if m != "raw"]
    if not neu_modes:
        return variants
    row_idx, col_idx = np.nonzero(sample_arr & ~np.isnan(raw_arr))
    if row_idx.size == 0:
        for mode in neu_modes:
            variants[mode] = pd.DataFrame(np.full(values.shape, np.nan), index=orig_index, columns=orig_columns, dtype=float)
        return {m: variants[m] for m in requested}
    long_panel = pd.DataFrame(
        {_FACTOR_COL: raw_arr[row_idx, col_idx]},
        index=pd.MultiIndex.from_arrays([norm_dates[row_idx], orig_columns[col_idx]], names=["date", "stock_code"]),
        dtype=float,
    )
    base_cfg: dict[str, Any] = {
        "winsorize_method": winsorize_method, "_winsorize_percentile": winsorize_percentile, "mad_n": mad_n,
        "min_group": min_group, "industry_missing": industry_missing, "min_stocks": min_stocks, "on_missing_aux": on_missing_aux,
    }
    winsorized = winsorize_neutralization_sample(long_panel, np.ones(len(long_panel), dtype=bool), base_cfg)
    cap_aligned = None
    if market_cap_wide is not None and not market_cap_wide.empty:
        cap_aligned = market_cap_wide.copy()
        cap_aligned.index = _normalize_dates(cap_aligned.index, "market_cap_wide")
        cap_aligned = cap_aligned.sort_index().reindex(index=norm_dates, columns=orig_columns).astype(float)
    ind_aligned = _align_industry_snapshots(industry_wide, norm_dates, orig_columns)
    if industry_wide is not None and any(m in ("industry", "both") for m in neu_modes):
        ind_arr = np.full(values.shape, np.nan, dtype=object) if ind_aligned is None else ind_aligned.to_numpy(dtype=object, copy=True)
        for d_pos in np.unique(row_idx):
            cols = col_idx[row_idx == d_pos]
            if pd.isna(ind_arr[d_pos, cols]).all(): ind_arr[d_pos, cols] = "__unknown__"
        ind_aligned = pd.DataFrame(ind_arr, index=norm_dates, columns=orig_columns, dtype=object)
    slot = _PreloadedAuxSlot(norm_dates, cap_aligned, ind_aligned)
    start_str, end_str = norm_dates.min().strftime("%Y-%m-%d"), norm_dates.max().strftime("%Y-%m-%d")
    cap_finite = (
        np.isfinite(cap_aligned.to_numpy(dtype=float, na_value=np.nan))
        if cap_aligned is not None
        else np.zeros(values.shape, dtype=bool)
    )
    for mode in neu_modes:
        cfg = {**base_cfg, "market_cap": mode in ("market_cap", "both"), "industry": mode in ("industry", "both")}
        neu_long = neutralize_market_features(
            winsorized, cfg, slot=slot, frequency="1d", start_date=start_str, end_date=end_str, lag_exposures=False,  # type: ignore[arg-type]
        )
        grid = np.full(values.shape, np.nan, dtype=float)
        grid[row_idx, col_idx] = neu_long[_FACTOR_COL].to_numpy(dtype=float, na_value=np.nan)
        if mode in ("market_cap", "both"):
            grid = np.where(cap_finite, grid, np.nan)
        variants[mode] = pd.DataFrame(grid, index=orig_index, columns=orig_columns, dtype=float)
    return {m: variants[m] for m in requested}
