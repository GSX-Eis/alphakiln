"""Local factor-scaled price adjustment helpers (excluded from JoinQuant cloud bundles)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from utils.pit import (
    ADJUSTABLE_PRICE_FIELDS,
    PRICE_ADJUSTED_ATTR,
    PRICE_ADJUSTMENT_MODE_ATTR,
    PRICE_SCALE_ATTR,
    PriceScaleError,
    _prepare_factor_frame,
)


class PriceScale(str, Enum):
    """Explicit price adjustment scale carried by views and DataFrame attrs."""

    RAW = "raw"
    FORWARD_FACTOR = "forward_factor"
    BACKWARD_PIT = "backward_pit"
    ROLL_BACK_ADJUSTED = "roll_back_adjusted"

    @property
    def is_adjusted(self) -> bool:
        return self is not PriceScale.RAW


_LEGACY_MODE_TO_SCALE: dict[str, PriceScale] = {
    "raw": PriceScale.RAW,
    "unadjusted": PriceScale.RAW,
    "unadjusted_no_factor_column": PriceScale.RAW,
    "factor_multiplied": PriceScale.FORWARD_FACTOR,
    "forward_factor": PriceScale.FORWARD_FACTOR,
    "pit_factor_end": PriceScale.BACKWARD_PIT,
    "backward_pit": PriceScale.BACKWARD_PIT,
    "roll_back_adjusted": PriceScale.ROLL_BACK_ADJUSTED,
}

_SCALE_TO_LEGACY_MODE: dict[PriceScale, str] = {
    PriceScale.RAW: "unadjusted",
    PriceScale.FORWARD_FACTOR: "factor_multiplied",
    PriceScale.BACKWARD_PIT: "pit_factor_end",
    PriceScale.ROLL_BACK_ADJUSTED: "roll_back_adjusted",
}


def _coerce_scale(value: object) -> PriceScale:
    if isinstance(value, PriceScale):
        return value
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return PriceScale(normalized)
        except ValueError as exc:
            raise PriceScaleError(f"Unknown price_scale: {value!r}") from exc
    raise PriceScaleError(f"Invalid price_scale type: {value!r}")


def resolve_price_scale(
    frame_or_view: pd.DataFrame | pd.Series | SignalView | ExecutionView,
) -> PriceScale | None:
    """Resolve the explicit or legacy-compatible PriceScale of a frame or view."""
    if isinstance(frame_or_view, (SignalView, ExecutionView)):
        frame_scale = resolve_price_scale(frame_or_view.frame)
        if frame_scale is not None and frame_scale is not frame_or_view.scale:
            raise PriceScaleError(
                f"{type(frame_or_view).__name__} scale {frame_or_view.scale.value!r} "
                f"conflicts with frame scale {frame_scale.value!r}"
            )
        return frame_or_view.scale
    attrs = getattr(frame_or_view, "attrs", None)
    if not isinstance(attrs, dict):
        return None

    raw_scale = attrs.get(PRICE_SCALE_ATTR)
    raw_mode = attrs.get(PRICE_ADJUSTMENT_MODE_ATTR)
    has_adj_flag = PRICE_ADJUSTED_ATTR in attrs and attrs.get(PRICE_ADJUSTED_ATTR) is not None
    adj_flag = attrs.get(PRICE_ADJUSTED_ATTR)
    if has_adj_flag and not isinstance(adj_flag, (bool, np.bool_)):
        raise PriceScaleError(f"Invalid {PRICE_ADJUSTED_ATTR} flag: {adj_flag!r}")

    scale_from_attr = _coerce_scale(raw_scale) if raw_scale is not None else None
    scale_from_mode: PriceScale | None = None
    if raw_mode is not None:
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in _LEGACY_MODE_TO_SCALE:
            raise PriceScaleError(f"Unknown {PRICE_ADJUSTMENT_MODE_ATTR}: {raw_mode!r}")
        scale_from_mode = _LEGACY_MODE_TO_SCALE[raw_mode.strip().lower()]

    if scale_from_attr is not None and scale_from_mode is not None and scale_from_attr is not scale_from_mode:
        raise PriceScaleError(
            f"Conflicting {PRICE_SCALE_ATTR}={scale_from_attr.value!r} "
            f"and {PRICE_ADJUSTMENT_MODE_ATTR}={raw_mode!r}"
        )

    resolved = scale_from_attr if scale_from_attr is not None else scale_from_mode
    if has_adj_flag:
        flag_bool = bool(adj_flag)
        if resolved is not None:
            if resolved.is_adjusted != flag_bool:
                raise PriceScaleError(
                    f"Conflicting {PRICE_SCALE_ATTR}={resolved.value!r} "
                    f"and {PRICE_ADJUSTED_ATTR}={flag_bool!r}"
                )
            return resolved
        return PriceScale.FORWARD_FACTOR if flag_bool else PriceScale.RAW
    return resolved


def tag_price_scale(
    frame: pd.DataFrame | pd.Series,
    scale: PriceScale | str,
    *,
    mode: str | None = None,
    inplace: bool = True,
) -> pd.DataFrame | pd.Series:
    """Attach explicit PriceScale metadata alongside legacy adjustment attrs."""
    resolved = _coerce_scale(scale)
    legacy_mode = _SCALE_TO_LEGACY_MODE[resolved] if mode is None else mode
    if not isinstance(legacy_mode, str) or _LEGACY_MODE_TO_SCALE.get(legacy_mode.strip().lower()) is not resolved:
        raise PriceScaleError(
            f"Mode {legacy_mode!r} does not match price_scale {resolved.value!r}"
        )
    target = frame if inplace else frame.copy()
    if hasattr(target, "attrs"):
        target.attrs[PRICE_SCALE_ATTR] = resolved
        target.attrs[PRICE_ADJUSTED_ATTR] = resolved.is_adjusted
        target.attrs[PRICE_ADJUSTMENT_MODE_ATTR] = legacy_mode
    return target


def require_price_scale(
    frame_or_view: pd.DataFrame | pd.Series | SignalView | ExecutionView,
    expected: PriceScale | str | Sequence[PriceScale | str],
) -> PriceScale:
    """Fail-closed guard requiring an explicit PriceScale matching ``expected``."""
    allowed = (
        (_coerce_scale(expected),)
        if isinstance(expected, (PriceScale, str))
        else tuple(_coerce_scale(item) for item in expected)
    )
    if not allowed:
        raise PriceScaleError("expected must contain at least one PriceScale")
    actual = resolve_price_scale(frame_or_view)
    if actual is None:
        raise PriceScaleError(
            f"Missing explicit price_scale; expected {[scale.value for scale in allowed]}"
        )
    if actual not in allowed:
        raise PriceScaleError(
            f"Price scale mismatch: got {actual.value!r}, expected {[scale.value for scale in allowed]}"
        )
    return actual


@dataclass(frozen=True)
class SignalView:
    """Immutable view binding a signal/factor DataFrame to an explicit PriceScale."""

    frame: pd.DataFrame
    scale: PriceScale

    def __post_init__(self) -> None:
        if not isinstance(self.frame, pd.DataFrame):
            raise TypeError("SignalView.frame must be a pandas DataFrame")
        resolved = _coerce_scale(self.scale)
        object.__setattr__(self, "scale", resolved)
        inferred = resolve_price_scale(self.frame)
        if inferred is not None and inferred is not resolved:
            raise PriceScaleError(
                f"SignalView scale {resolved.value!r} conflicts with frame scale {inferred.value!r}"
            )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        expected: PriceScale | Sequence[PriceScale] | None = None,
    ) -> SignalView:
        scale = require_price_scale(frame, tuple(PriceScale) if expected is None else expected)
        return cls(frame=frame, scale=scale)


@dataclass(frozen=True)
class ExecutionView:
    """Immutable view binding an execution/microstructure DataFrame to RAW PriceScale."""

    frame: pd.DataFrame
    scale: PriceScale

    def __post_init__(self) -> None:
        if not isinstance(self.frame, pd.DataFrame):
            raise TypeError("ExecutionView.frame must be a pandas DataFrame")
        resolved = _coerce_scale(self.scale)
        object.__setattr__(self, "scale", resolved)
        if resolved is not PriceScale.RAW:
            raise PriceScaleError(
                f"ExecutionView requires raw price scale, got {resolved.value!r}"
            )
        inferred = resolve_price_scale(self.frame)
        if inferred is not None and inferred is not resolved:
            raise PriceScaleError(
                f"ExecutionView scale {resolved.value!r} conflicts with frame scale {inferred.value!r}"
            )

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> ExecutionView:
        require_price_scale(frame, PriceScale.RAW)
        return cls(frame=frame, scale=PriceScale.RAW)


def adjust_prices_by_factor(
    df: pd.DataFrame,
    factor_column: str = "factor",
    *,
    require_factor: bool = False,
) -> pd.DataFrame:
    """Scale raw prices by ``price * factor`` (and ``volume / factor``) without future anchors.

    Idempotent when ``df`` already carries an adjusted ``PriceScale`` or
    ``attrs['price_adjusted']`` so pre-adjusted inputs are never multiplied twice.
    """
    current_scale = resolve_price_scale(df)
    if df.empty or (current_scale is not None and current_scale.is_adjusted):
        return df
    has_adjustable = any(field in df.columns for field in (*ADJUSTABLE_PRICE_FIELDS, "volume"))
    if factor_column not in df.columns:
        if require_factor and has_adjustable:
            raise ValueError(f"pit_factor_column_missing: {factor_column!r}")
        return df
    result, _, _ = _prepare_factor_frame(df, factor_column)
    factors = result[factor_column]
    for field in ADJUSTABLE_PRICE_FIELDS:
        if field in result.columns:
            result[field] = result[field] * factors
    if "volume" in result.columns:
        result["volume"] = result["volume"] / factors
    tag_price_scale(result, PriceScale.FORWARD_FACTOR)
    return result


def _no_adjustment_instruments(grid: pd.DataFrame) -> set[str]:
    """Return instrument IDs whose metadata explicitly declares ``price_adjustment='none'``."""
    metadata = grid.attrs.get("instrument_metadata")
    if metadata is None:
        return set()
    records = metadata.to_dict("records") if isinstance(metadata, pd.DataFrame) else metadata
    return {
        record["instrument_id"]
        for record in records
        if isinstance(record, dict) and record.get("price_adjustment") == "none" and "instrument_id" in record
    }


def _apply_grid_adjustment(
    frame: pd.DataFrame,
    *,
    pit_enabled: bool,
    factor_column: str,
) -> pd.DataFrame:
    # Causal default scales contemporaneous prices by ``factor`` without future ``factor_end`` leakage.
    del pit_enabled
    return adjust_prices_by_factor(frame, factor_column=factor_column, require_factor=False)


def _adjust_grid_by_instrument_policy(
    grid: pd.DataFrame,
    *,
    factor_column: str,
    adjust_fn,
) -> pd.DataFrame:
    """Apply ``adjust_fn`` to grid instruments not declaring ``price_adjustment='none'``."""
    no_adjust_ids = _no_adjustment_instruments(grid)
    if not no_adjust_ids or "instrument_id" not in grid.columns:
        return adjust_fn(grid)
    adjust_mask = ~grid["instrument_id"].isin(no_adjust_ids)
    if not adjust_mask.any():
        return grid
    if adjust_mask.all():
        return adjust_fn(grid)
    row_positions = np.flatnonzero(adjust_mask.to_numpy(dtype=bool))
    sub = grid.iloc[row_positions].copy()
    sub.attrs = {}
    adjusted_part = adjust_fn(sub)
    if len(adjusted_part) != len(row_positions):
        raise ValueError(
            f"Adjusted partition length mismatch: expected {len(row_positions)}, got {len(adjusted_part)}"
        )
    result = grid.copy()
    adjusted_cols = [col for col in (*ADJUSTABLE_PRICE_FIELDS, "volume", factor_column) if col in result.columns]
    for col in adjusted_cols:
        if result[col].dtype != adjusted_part[col].dtype:
            result[col] = result[col].astype(adjusted_part[col].dtype)
        result.iloc[row_positions, result.columns.get_loc(col)] = adjusted_part[col].to_numpy()
    adjusted_scale = resolve_price_scale(adjusted_part)
    if adjusted_scale is not None and adjusted_scale.is_adjusted:
        tag_price_scale(
            result,
            adjusted_scale,
            mode=adjusted_part.attrs.get(PRICE_ADJUSTMENT_MODE_ATTR),
        )
    else:
        result.attrs[PRICE_ADJUSTED_ATTR] = False
    return result


def adjust_execution_grid_prices(grid: pd.DataFrame, *, price_type: str, pit_enabled: bool, factor_column: str = "factor", uses_factor_adjusted_pricing: bool | None = None, ashare_panel: bool = True, adjusted: bool = True) -> pd.DataFrame:
    """Adjust an execution Bar grid once when ``factor_column`` is present and unapplied."""
    enabled = ashare_panel if uses_factor_adjusted_pricing is None else uses_factor_adjusted_pricing
    current_scale = resolve_price_scale(grid)
    if not adjusted or price_type not in (*ADJUSTABLE_PRICE_FIELDS, "volume") or not enabled or grid.empty or factor_column not in grid.columns or (current_scale is not None and current_scale.is_adjusted):
        return grid
    return _adjust_grid_by_instrument_policy(grid, factor_column=factor_column, adjust_fn=lambda f: _apply_grid_adjustment(f, pit_enabled=pit_enabled, factor_column=factor_column))


def _apply_signal_pit_adjustment(frame: pd.DataFrame, *, factor_column: str) -> pd.DataFrame:
    """Apply true backward PIT adjustment to a Bar grid while preserving row index and order."""
    from utils.pit import apply_pit_adjustment

    work, orig_index = frame.copy(), frame.index
    rename_fwd = {k: v for k, v in (("instrument_id", "code"), ("timestamp_utc", "date")) if v not in work.columns and (k != "instrument_id" or "stock_code" not in work.columns) and k in work.columns}
    if rename_fwd: work = work.rename(columns=rename_fwd)
    work["_pit_orig_pos"] = np.arange(len(work), dtype=np.int64)
    work.attrs = {k: v for k, v in (getattr(frame, "attrs", {}) or {}).items() if k != "_sorted_by_code_date"}
    adjusted = apply_pit_adjustment(work, factor_column=factor_column)
    if adjusted is not work: adjusted = adjusted.sort_values("_pit_orig_pos", kind="mergesort"); adjusted.index = orig_index
    adjusted = adjusted.drop(columns=["_pit_orig_pos"]).rename(columns={v: k for k, v in rename_fwd.items()})
    if hasattr(adjusted, "attrs"):
        adjusted.attrs.pop("_sorted_by_code_date", None)
        if resolve_price_scale(adjusted) is PriceScale.BACKWARD_PIT: tag_price_scale(adjusted, PriceScale.BACKWARD_PIT)
    return adjusted


def adjust_signal_grid_prices(grid: pd.DataFrame, *, factor_column: str = "factor", pit_as_of: object = None) -> pd.DataFrame:
    """Adjust a signal Bar grid to ``PriceScale.BACKWARD_PIT`` anchored at slice end."""
    current_scale = resolve_price_scale(grid)
    if grid.empty or (current_scale is not None and current_scale.is_adjusted):
        return grid
    has_adjustable = any(col in grid.columns for col in (*ADJUSTABLE_PRICE_FIELDS, "volume"))
    if factor_column in grid.columns or has_adjustable:
        result = _adjust_grid_by_instrument_policy(
            grid, factor_column=factor_column, adjust_fn=lambda f: _apply_signal_pit_adjustment(f, factor_column=factor_column),
        )
    else:
        result = grid
    if pit_as_of is not None:
        result = grid.copy(deep=False) if result is grid else result
        result.attrs = {**(getattr(result, "attrs", {}) or {}), "pit_as_of": pit_as_of}
    return result


def collect_adjustment_attrs(parts: list[pd.DataFrame]) -> dict:
    """Propagate idempotent PriceScale metadata only when all non-empty parts agree."""
    nonempty = [part for part in parts if not part.empty]
    if not nonempty:
        return {}
    scales = [resolve_price_scale(part) for part in nonempty]
    unique_scales = set(scales)
    if len(unique_scales) > 1:
        if any(scale is not None and scale.is_adjusted for scale in scales):
            raise PriceScaleError(
                "Cannot merge parts with conflicting adjusted price scales: "
                f"{[scale.value if scale is not None else None for scale in scales]}"
            )
        return {}
    agreed = scales[0]
    if agreed is None:
        return {}
    attrs: dict = {
        PRICE_SCALE_ATTR: agreed,
        PRICE_ADJUSTED_ATTR: agreed.is_adjusted,
    }
    modes = {
        part.attrs.get(PRICE_ADJUSTMENT_MODE_ATTR)
        for part in nonempty
        if PRICE_ADJUSTMENT_MODE_ATTR in part.attrs
    }
    if len(modes) == 1:
        attrs[PRICE_ADJUSTMENT_MODE_ATTR] = next(iter(modes))
    elif agreed.is_adjusted:
        attrs[PRICE_ADJUSTMENT_MODE_ATTR] = _SCALE_TO_LEGACY_MODE[agreed]
    return attrs
