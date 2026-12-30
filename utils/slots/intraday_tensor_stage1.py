"""Sparse-safe FP64 3D tensor view and reduction primitives for 5min->1d Stage-1."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from utils.slots.batch_bar_context import _is_utc_tz
from utils.slots.frame_helpers import _clone_slot_attrs, utc_ns

_NAT_NS = int(pd.NaT.value)
_REQUIRED_GRID_COLS = ("session_id", "instrument_id", "timestamp_utc", "observed")
_STAGE1_META_COLS = frozenset({"session_id", "instrument_id", "timestamp_utc", "observed"})
_TENSOR_NON_FIELD_COLS = frozenset({*_STAGE1_META_COLS, "is_complete", "frequency", "signal_available_at"})
_DEFAULT_MIN_DENSITY = 0.05
_DEFAULT_MAX_TENSOR_BYTES = 512 * 1024 * 1024
_DENSITY_CELL_THRESHOLD = 65_536


@runtime_checkable
class TensorStage1IntradayFactor(Protocol):
    def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame: ...
    def reduce_intraday_tensor(self, tensor_view: IntradayStage1TensorView) -> Mapping[str, np.ndarray] | pd.DataFrame: ...
    def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame: ...


def factor_supports_tensor_stage1(factor: Any) -> bool:
    """Return True iff factor explicitly opts into 3D FP64 tensor Stage-1 reduction."""
    return callable(getattr(factor, "reduce_intraday_tensor", None)) and bool(getattr(factor, "ENABLE_STAGE1_TENSOR", True))


def resolve_stage1_tensor_fields(factor: Any) -> tuple[str, ...] | None:
    """Resolve optional declared field tuple for tensor materialization (None = all numeric)."""
    raw = getattr(factor, "STAGE1_TENSOR_FIELDS", None)
    if raw is None:
        raw = getattr(factor, "stage1_tensor_fields", None)
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return ()
    items = tuple(raw)
    if not items or not all(isinstance(c, str) and c and c not in _TENSOR_NON_FIELD_COLS for c in items):
        return ()
    return tuple(dict.fromkeys(items))


def _ro_array(arr: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(arr)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(contiguous.shape)


def _ro_view(arr: np.ndarray) -> np.ndarray:
    """Return a distinct read-only zero-copy ndarray view isolating shape/strides metadata."""
    if not arr.flags.writeable:
        view = arr.view()
        view.setflags(write=False)
        return view
    return _ro_array(arr)


@dataclass(frozen=True)
class IntradayStage1TensorView:
    """Read-only sparse-safe FP64 3D view of shape (n_sessions, n_instruments, n_bars_per_session)."""

    sessions: tuple[str, ...]
    instruments: tuple[str, ...]
    session_bar_counts: np.ndarray
    timestamp_ns: np.ndarray
    in_grid_mask: np.ndarray
    observed_mask: np.ndarray
    in_pool_mask: np.ndarray
    valid_mask: np.ndarray
    session_in_grid_mask: np.ndarray
    session_valid_mask: np.ndarray
    fields: Mapping[str, np.ndarray]
    attrs: dict[str, Any]
    is_complete_mask: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int, int]: return (self.n_sessions, self.n_instruments, self.n_bars_per_session)
    @property
    def n_sessions(self) -> int: return len(self.sessions)
    @property
    def n_instruments(self) -> int: return len(self.instruments)
    @property
    def n_bars_per_session(self) -> int: return int(self.timestamp_ns.size // len(self.sessions)) if self.sessions else 0
    def has_field(self, name: str) -> bool: return name in self.fields
    def __getitem__(self, name: str) -> np.ndarray: return self.fields[name]

    def checkout(self, *, attrs: Mapping[str, Any] | None = None) -> IntradayStage1TensorView:
        src = self.attrs if attrs is None else attrs
        return replace(
            self,
            session_bar_counts=_ro_view(self.session_bar_counts),
            timestamp_ns=_ro_view(self.timestamp_ns),
            in_grid_mask=_ro_view(self.in_grid_mask),
            observed_mask=_ro_view(self.observed_mask),
            in_pool_mask=_ro_view(self.in_pool_mask),
            valid_mask=_ro_view(self.valid_mask),
            session_in_grid_mask=_ro_view(self.session_in_grid_mask),
            session_valid_mask=_ro_view(self.session_valid_mask),
            fields=MappingProxyType({name: _ro_view(arr) for name, arr in self.fields.items()}),
            attrs=_clone_slot_attrs(dict(src)) if src else {},
            is_complete_mask=(_ro_view(self.is_complete_mask) if self.is_complete_mask is not None else None),
        )


@dataclass(frozen=True)
class _CachedTensorBase:
    """Internal chunk-scoped base tensor + scatter index for K-factor zero-copy sharing."""

    base_view: IntradayStage1TensorView
    flat_idx: np.ndarray
    row_count: int

    def for_factor(self, *, pool_mask: np.ndarray | None, attrs: Mapping[str, Any] | None) -> IntradayStage1TensorView | None:
        if pool_mask is None:
            return self.base_view.checkout(attrs=attrs)
        pm = np.asarray(pool_mask, dtype=np.bool_)
        if pm.ndim != 1 or len(pm) != self.row_count:
            return None
        shape = self.base_view.shape
        in_pool_flat = np.zeros(int(shape[0] * shape[1] * shape[2]), dtype=np.bool_)
        in_pool_flat[self.flat_idx] = pm
        in_pool = _ro_array(in_pool_flat.reshape(shape))
        obs_eff = self.base_view.observed_mask & in_pool
        if np.array_equal(in_pool, self.base_view.in_pool_mask) and np.array_equal(obs_eff, self.base_view.observed_mask):
            return self.base_view.checkout(attrs=attrs)
        obs_ro = _ro_array(obs_eff)
        dropped = self.base_view.valid_mask & ~obs_ro
        if dropped.any():
            masked_fields = {}
            for name, arr in self.base_view.fields.items():
                buf = arr.copy()
                buf[dropped] = np.nan
                masked_fields[name] = _ro_array(buf)
            fields_map: Mapping[str, np.ndarray] = MappingProxyType(masked_fields)
        else:
            fields_map = MappingProxyType({name: _ro_view(arr) for name, arr in self.base_view.fields.items()})
        is_comp = _ro_array(self.base_view.is_complete_mask & in_pool) if self.base_view.is_complete_mask is not None else None
        return replace(
            self.base_view,
            session_bar_counts=_ro_view(self.base_view.session_bar_counts),
            timestamp_ns=_ro_view(self.base_view.timestamp_ns),
            in_grid_mask=_ro_view(self.base_view.in_grid_mask),
            observed_mask=obs_ro,
            in_pool_mask=in_pool,
            valid_mask=_ro_view(obs_ro),
            session_in_grid_mask=_ro_view(self.base_view.session_in_grid_mask),
            session_valid_mask=_ro_array(obs_ro.any(axis=2)),
            fields=fields_map,
            attrs=_clone_slot_attrs(dict(attrs)) if attrs else {},
            is_complete_mask=is_comp,
        )


def _column_to_float64(series: pd.Series) -> np.ndarray | None:
    dt = series.dtype
    if pd.api.types.is_bool_dtype(dt) or pd.api.types.is_complex_dtype(dt) or not pd.api.types.is_numeric_dtype(dt):
        return None
    try:
        return np.asarray(series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None


def _plan_session_bars(
    s_of_uniq: np.ndarray, uniq_ts: np.ndarray, inv: np.ndarray, n_sessions: int, *, grouped_by_session: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute per-session counts and bar indices without allocating any dense (S, B) buffer."""
    sess_counts = np.bincount(s_of_uniq, minlength=n_sessions).astype(np.int64)
    n_bars = int(sess_counts.max()) if len(sess_counts) else 0
    starts = np.zeros(n_sessions, dtype=np.int64)
    if n_sessions > 1:
        np.cumsum(sess_counts[:-1], out=starts[1:])
    ranks = np.arange(len(uniq_ts), dtype=np.int64) - np.repeat(starts, sess_counts)
    if grouped_by_session:
        b_of_uniq = ranks
    else:
        b_of_uniq = np.empty(len(uniq_ts), dtype=np.int64)
        b_of_uniq[np.argsort(s_of_uniq, kind="mergesort")] = ranks
    return b_of_uniq, b_of_uniq[inv], sess_counts, n_bars


def _build_tensor_base(
    bar_grid: pd.DataFrame, *, pool_mask: np.ndarray | None = None, fields: Sequence[str] | None = None,
    attrs: Mapping[str, Any] | None = None, min_density: float = _DEFAULT_MIN_DENSITY,
    max_tensor_bytes: int = _DEFAULT_MAX_TENSOR_BYTES,
) -> _CachedTensorBase | None:
    """Validate grid invariants and scatter bar_grid into read-only FP64 3D arrays; None = fail-closed."""
    if bar_grid.empty or not bar_grid.columns.is_unique or not set(_REQUIRED_GRID_COLS).issubset(bar_grid.columns):
        return None
    n_rows, obs_col = len(bar_grid), bar_grid["observed"]
    if obs_col.isna().any() or not pd.api.types.is_bool_dtype(obs_col.dtype):
        return None
    obs_raw = obs_col.to_numpy(dtype=np.bool_, copy=False)
    pm_arr: np.ndarray | None = None
    if pool_mask is not None:
        pm_arr = np.asarray(pool_mask, dtype=np.bool_)
        if pm_arr.ndim != 1 or len(pm_arr) != n_rows:
            return None
    ts_col = bar_grid["timestamp_utc"]
    if not isinstance(ts_col.dtype, pd.DatetimeTZDtype) or not _is_utc_tz(ts_col.dtype.tz):
        return None
    try:
        ts_ns = utc_ns(ts_col)
    except (TypeError, ValueError, OverflowError):
        return None
    if (ts_ns == _NAT_NS).any():
        return None

    s_codes, s_uniques = pd.factorize(bar_grid["session_id"], sort=False)
    i_codes, i_uniques = pd.factorize(bar_grid["instrument_id"], sort=False)
    if (s_codes < 0).any() or (i_codes < 0).any():
        return None
    sessions, instruments = tuple(str(s) for s in s_uniques), tuple(str(i) for i in i_uniques)
    if len(set(sessions)) != len(sessions) or len(set(instruments)) != len(instruments):
        return None
    n_sessions, n_instruments = len(sessions), len(instruments)

    selected_arrays: dict[str, np.ndarray] = {}
    if fields is not None:
        if not fields:
            return None
        for col in fields:
            if col not in bar_grid.columns or (col_arr := _column_to_float64(bar_grid[col])) is None:
                return None
            selected_arrays[col] = col_arr
    else:
        for col in bar_grid.columns:
            if col not in _TENSOR_NON_FIELD_COLS and (col_arr := _column_to_float64(bar_grid[col])) is not None:
                selected_arrays[col] = col_arr

    sess_min = np.full(n_sessions, np.iinfo(np.int64).max, dtype=np.int64)
    sess_max = np.full(n_sessions, np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(sess_min, s_codes, ts_ns)
    np.maximum.at(sess_max, s_codes, ts_ns)
    chrono = np.argsort(sess_min, kind="mergesort")
    if n_sessions <= 1 or bool(np.all(sess_max[chrono[:-1]] < sess_min[chrono[1:]])):
        uniq_ts, inv_ts = np.unique(ts_ns, return_inverse=True)
        s_of_uniq = np.empty(len(uniq_ts), dtype=np.int64)
        s_of_uniq[inv_ts] = s_codes
        b_of_uniq, b_codes, sess_counts, n_bars = _plan_session_bars(s_of_uniq, uniq_ts, inv_ts, n_sessions, grouped_by_session=False)
        ts_vals_uniq = uniq_ts
    else:
        it_pairs = np.empty(n_rows, dtype=[("i", np.int64), ("t", np.int64)])
        it_pairs["i"], it_pairs["t"] = i_codes, ts_ns
        if len(np.unique(it_pairs)) != n_rows:
            return None
        st_pairs = np.empty(n_rows, dtype=[("s", np.int64), ("t", np.int64)])
        st_pairs["s"], st_pairs["t"] = s_codes, ts_ns
        uniq_st, inv_st = np.unique(st_pairs, return_inverse=True)
        s_of_uniq, ts_vals_uniq = uniq_st["s"], uniq_st["t"]
        b_of_uniq, b_codes, sess_counts, n_bars = _plan_session_bars(s_of_uniq, ts_vals_uniq, inv_st, n_sessions, grouped_by_session=True)

    total_cells = int(n_sessions * n_instruments * n_bars)
    if total_cells <= 0 or (total_cells > _DENSITY_CELL_THRESHOLD and n_rows < total_cells * min_density):
        return None
    if total_cells * (len(selected_arrays) * 8 + 4) + int(n_sessions * n_bars * 8) > max_tensor_bytes:
        return None

    ts_grid = np.full((n_sessions, n_bars), _NAT_NS, dtype=np.int64)
    ts_grid[s_of_uniq, b_of_uniq] = ts_vals_uniq

    flat_idx = (s_codes.astype(np.int64, copy=False) * n_instruments + i_codes.astype(np.int64, copy=False)) * n_bars + b_codes
    in_grid_flat = np.zeros(total_cells, dtype=np.bool_)
    in_grid_flat[flat_idx] = True
    if int(in_grid_flat.sum()) != n_rows:
        return None

    if pm_arr is not None:
        in_pool_flat = np.zeros(total_cells, dtype=np.bool_)
        in_pool_flat[flat_idx] = pm_arr
        obs_eff_rows = obs_raw & pm_arr
    else:
        in_pool_flat, obs_eff_rows = in_grid_flat.copy(), obs_raw
    obs_flat = np.zeros(total_cells, dtype=np.bool_)
    obs_flat[flat_idx] = obs_eff_rows

    shape = (n_sessions, n_instruments, n_bars)
    in_grid_3d, obs_3d = _ro_array(in_grid_flat.reshape(shape)), _ro_array(obs_flat.reshape(shape))
    in_pool_3d, valid_3d = _ro_array(in_pool_flat.reshape(shape)), _ro_array((obs_flat & in_pool_flat).reshape(shape))
    is_comp_3d: np.ndarray | None = None
    if "is_complete" in bar_grid.columns:
        comp_rows = bar_grid["is_complete"].eq(True).to_numpy(dtype=np.bool_, na_value=False)
        comp_flat = np.zeros(total_cells, dtype=np.bool_)
        comp_flat[flat_idx] = comp_rows & pm_arr if pm_arr is not None else comp_rows
        is_comp_3d = _ro_array(comp_flat.reshape(shape))

    all_obs_eff = bool(obs_eff_rows.all())
    valid_flat_idx = flat_idx if all_obs_eff else flat_idx[obs_eff_rows]
    tensor_fields: dict[str, np.ndarray] = {}
    for col, col_arr in selected_arrays.items():
        buf = np.full(total_cells, np.nan, dtype=np.float64)
        buf[valid_flat_idx] = col_arr if all_obs_eff else col_arr[obs_eff_rows]
        tensor_fields[col] = _ro_array(buf.reshape(shape))

    view = IntradayStage1TensorView(
        sessions=sessions, instruments=instruments, session_bar_counts=_ro_array(sess_counts),
        timestamp_ns=_ro_array(ts_grid), in_grid_mask=in_grid_3d, observed_mask=obs_3d,
        in_pool_mask=in_pool_3d, valid_mask=valid_3d, session_in_grid_mask=_ro_array(in_grid_3d.any(axis=2)),
        session_valid_mask=_ro_array(valid_3d.any(axis=2)), fields=MappingProxyType(tensor_fields),
        attrs=_clone_slot_attrs(dict(attrs)) if attrs else {}, is_complete_mask=is_comp_3d,
    )
    return _CachedTensorBase(base_view=view, flat_idx=flat_idx, row_count=n_rows)


def build_intraday_stage1_tensor_view(
    bar_grid: pd.DataFrame, *, pool_mask: np.ndarray | None = None, fields: Sequence[str] | None = None,
    attrs: Mapping[str, Any] | None = None, min_density: float = _DEFAULT_MIN_DENSITY,
    max_tensor_bytes: int = _DEFAULT_MAX_TENSOR_BYTES,
) -> IntradayStage1TensorView | None:
    """Build a read-only FP64 3D tensor view for bar_grid, or return None (fail-closed)."""
    base = _build_tensor_base(bar_grid, pool_mask=pool_mask, fields=fields, attrs=attrs, min_density=min_density, max_tensor_bytes=max_tensor_bytes)
    return None if base is None else base.base_view


def tensor_stage1_output_to_frame(raw_out: Any, tensor_view: IntradayStage1TensorView) -> pd.DataFrame:
    """Validate and convert reduce_intraday_tensor output (FP64 mapping or DataFrame) to Stage-1 frame."""
    if isinstance(raw_out, pd.DataFrame):
        for col in raw_out.columns:
            if col in _STAGE1_META_COLS:
                continue
            dt = raw_out[col].dtype
            if dt != np.float64 and not isinstance(dt, pd.Float64Dtype):
                raise TypeError(f"reduce_intraday_tensor feature {col!r} must have dtype float64, got {dt}")
        return raw_out
    if not isinstance(raw_out, Mapping):
        raise TypeError(f"reduce_intraday_tensor must return Mapping[str, float64 ndarray] or DataFrame, got {type(raw_out).__name__}")
    if not raw_out:
        raise ValueError("reduce_intraday_tensor output must contain at least one feature array")
    expected_shape = (tensor_view.n_sessions, tensor_view.n_instruments)
    validated: dict[str, np.ndarray] = {}
    for name, values in raw_out.items():
        if not isinstance(name, str) or not name.strip() or name in _STAGE1_META_COLS:
            raise ValueError(f"Invalid reduce_intraday_tensor feature name: {name!r}")
        arr = np.asarray(values)
        if arr.shape != expected_shape:
            raise ValueError(f"reduce_intraday_tensor feature {name!r} must have shape {expected_shape}, got {arr.shape}")
        if arr.dtype != np.float64:
            raise TypeError(f"reduce_intraday_tensor feature {name!r} must have dtype float64, got {arr.dtype}")
        validated[name] = arr
    grid_mask = tensor_view.session_in_grid_mask
    if grid_mask.shape != expected_shape:
        grid_mask = grid_mask.reshape(expected_shape)
    s_idx, i_idx = np.nonzero(grid_mask)
    cols: dict[str, Any] = {
        "session_id": np.asarray(tensor_view.sessions, dtype=object)[s_idx],
        "instrument_id": np.asarray(tensor_view.instruments, dtype=object)[i_idx],
        **{name: arr[s_idx, i_idx] for name, arr in validated.items()},
    }
    return pd.DataFrame(cols)


def _require_fp64_3d(values: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(values, np.ndarray) or values.dtype != np.float64 or values.ndim != 3:
        raise TypeError("FP64 3D ndarray (n_sessions, n_instruments, n_bars) is required")
    mask = np.asarray(valid_mask, dtype=np.bool_)
    if mask.shape != values.shape:
        raise ValueError(f"valid_mask shape {mask.shape} must match values shape {values.shape}")
    return values, mask


def _is_constant_valid(vals: np.ndarray, eff: np.ndarray) -> np.ndarray:
    lo = np.where(eff, vals, np.inf).min(axis=2)
    hi = np.where(eff, vals, -np.inf).max(axis=2)
    return eff.any(axis=2) & np.isfinite(lo) & (lo == hi)


def _compensated_sum_axis2(vals: np.ndarray, eff: np.ndarray) -> np.ndarray:
    """Vectorized Kahan compensated FP64 sum along axis=2 (matches Pandas groupby.sum/mean)."""
    total = np.zeros(vals.shape[:2], dtype=np.float64)
    comp = np.zeros(vals.shape[:2], dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        for bar_idx in range(vals.shape[2]):
            active = eff[:, :, bar_idx]
            x = np.where(active, vals[:, :, bar_idx], 0.0)
            y = x - comp
            nxt = total + y
            # Match Pandas kahan_sum: only update compensation on active finite additions so true
            # +/-inf inputs keep comp=0 ([+inf, 1, 2] -> +inf) while finite overflow sets comp=+/-inf
            # ([1e308, 1e308, -1e308, ...] -> NaN).
            upd = active & np.isfinite(total) & np.isfinite(x)
            comp = np.where(upd, (nxt - total) - y, comp)
            total = np.where(active, nxt, total)
    return total


def masked_sum(values: np.ndarray, valid_mask: np.ndarray, *, min_count: int = 1) -> np.ndarray:
    vals, mask = _require_fp64_3d(values, valid_mask)
    eff = mask & ~np.isnan(vals)
    total = _compensated_sum_axis2(vals, eff)
    return np.where(eff.sum(axis=2, dtype=np.int64) >= min_count, total, np.nan).astype(np.float64, copy=False)


def masked_mean(values: np.ndarray, valid_mask: np.ndarray, *, min_count: int = 1) -> np.ndarray:
    vals, mask = _require_fp64_3d(values, valid_mask)
    eff = mask & ~np.isnan(vals)
    count = eff.sum(axis=2, dtype=np.int64)
    out = np.full(count.shape, np.nan, dtype=np.float64)
    ok = count >= min_count
    if ok.any():
        total = _compensated_sum_axis2(vals, eff)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[ok] = total[ok] / count[ok]
    return out


def masked_std(values: np.ndarray, valid_mask: np.ndarray, *, ddof: int = 1, min_count: int | None = None) -> np.ndarray:
    vals, mask = _require_fp64_3d(values, valid_mask)
    req = max(ddof + 1, 1) if min_count is None else max(int(min_count), ddof + 1)
    eff = mask & ~np.isnan(vals)
    count = eff.sum(axis=2, dtype=np.int64)
    all_fin = (~eff | np.isfinite(vals)).all(axis=2)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.where(eff, vals - masked_mean(vals, eff, min_count=1)[..., None], 0.0)
        scale = np.where(eff, np.abs(diff), 0.0).max(axis=2)
        out = np.full(count.shape, np.nan, dtype=np.float64)
        ok = (count >= req) & all_fin
        const = ok & _is_constant_valid(vals, eff)
        out[const] = 0.0
        nz = ok & ~const & np.isfinite(scale) & (scale > 0.0)
        if nz.any():
            safe_s = np.where(nz, scale, 1.0)[..., None]
            scaled = np.where(eff, diff / safe_s, 0.0)
            out[nz] = scale[nz] * np.sqrt((scaled * scaled).sum(axis=2, dtype=np.float64)[nz] / (count[nz] - ddof))
    return out


def masked_first(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    vals, mask = _require_fp64_3d(values, valid_mask)
    eff = mask & ~np.isnan(vals)
    gathered = np.take_along_axis(vals, np.argmax(eff, axis=2)[..., None], axis=2)[..., 0]
    return np.where(eff.any(axis=2), gathered, np.nan).astype(np.float64, copy=False)


def masked_last(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    vals, mask = _require_fp64_3d(values, valid_mask)
    eff = mask & ~np.isnan(vals)
    idx = vals.shape[2] - 1 - np.argmax(eff[..., ::-1], axis=2)
    gathered = np.take_along_axis(vals, idx[..., None], axis=2)[..., 0]
    return np.where(eff.any(axis=2), gathered, np.nan).astype(np.float64, copy=False)


def masked_corr(x: np.ndarray, y: np.ndarray, valid_mask: np.ndarray, *, min_periods: int = 2) -> np.ndarray:
    xv, mask = _require_fp64_3d(x, valid_mask)
    yv, _ = _require_fp64_3d(y, mask)
    eff = mask & ~np.isnan(xv) & ~np.isnan(yv)
    count = eff.sum(axis=2, dtype=np.int64)
    all_fin = (~eff | (np.isfinite(xv) & np.isfinite(yv))).all(axis=2)
    with np.errstate(invalid="ignore", over="ignore"):
        dx = np.where(eff, xv - masked_mean(xv, eff, min_count=1)[..., None], 0.0)
        dy = np.where(eff, yv - masked_mean(yv, eff, min_count=1)[..., None], 0.0)
        sx = np.where(eff, np.abs(dx), 0.0).max(axis=2)
        sy = np.where(eff, np.abs(dy), 0.0).max(axis=2)
        valid_pair = (
            (count >= max(2, int(min_periods))) & all_fin
            & np.isfinite(sx) & np.isfinite(sy) & (sx > 0.0) & (sy > 0.0)
            & ~(_is_constant_valid(xv, eff) | _is_constant_valid(yv, eff))
        )
        out = np.full(count.shape, np.nan, dtype=np.float64)
        if valid_pair.any():
            ux = np.where(eff, dx / np.where(valid_pair, sx, 1.0)[..., None], 0.0)
            uy = np.where(eff, dy / np.where(valid_pair, sy, 1.0)[..., None], 0.0)
            denom = np.sqrt((ux * ux).sum(axis=2, dtype=np.float64)) * np.sqrt((uy * uy).sum(axis=2, dtype=np.float64))
            ok = valid_pair & (denom > 0.0)
            out[ok] = np.clip((ux * uy).sum(axis=2, dtype=np.float64)[ok] / denom[ok], -1.0, 1.0)
    return out


__all__ = [
    "IntradayStage1TensorView", "TensorStage1IntradayFactor", "build_intraday_stage1_tensor_view",
    "factor_supports_tensor_stage1", "masked_corr", "masked_first", "masked_last",
    "masked_mean", "masked_std", "masked_sum", "resolve_stage1_tensor_fields", "tensor_stage1_output_to_frame",
]
