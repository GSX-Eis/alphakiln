"""Objective functions for symbolic factor mining."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .expression import ExpressionNode, expression_complexity

_MaskLike = pd.Series | np.ndarray | Sequence[bool] | None


def _coerce_bool_mask(mask: _MaskLike, length: int | None = None) -> np.ndarray:
    """Coerce an optional boolean mask to a contiguous 1D bool array."""
    if mask is None:
        if length is None:
            raise ValueError("length is required when mask is None")
        return np.ones(int(length), dtype=bool)
    series = pd.Series(mask).reset_index(drop=True)
    if length is not None and len(series) != int(length):
        raise ValueError(f"valid_mask length {len(series)} does not match expected {int(length)}")
    if series.dtype == np.dtype(bool):
        return series.to_numpy(dtype=bool, copy=False)
    if isinstance(series.dtype, pd.BooleanDtype):
        return series.fillna(False).to_numpy(dtype=bool)
    return series.astype("boolean").fillna(False).to_numpy(dtype=bool)


def panel_scoring_mask(panel: pd.DataFrame) -> np.ndarray | None:
    """Return ``in_pool & label_valid`` bool array when present, else ``None``."""
    has_in_pool, has_label_valid = "in_pool" in panel.columns, "label_valid" in panel.columns
    if not has_in_pool and not has_label_valid:
        return None
    n_rows = int(len(panel))
    mask = np.ones(n_rows, dtype=bool)
    if has_in_pool:
        mask &= _coerce_bool_mask(panel["in_pool"], n_rows)
    if has_label_valid:
        mask &= _coerce_bool_mask(panel["label_valid"], n_rows)
    return mask


def panel_signal_mask(panel: pd.DataFrame) -> np.ndarray | None:
    """Return ``in_pool`` bool array when present, else ``None`` (signal-time only)."""
    if "in_pool" not in panel.columns:
        return None
    return _coerce_bool_mask(panel["in_pool"], int(len(panel)))


def _resolve_signal_and_label_masks(
    n_rows: int,
    *,
    valid_mask: _MaskLike = None,
    signal_mask: _MaskLike = None,
    label_mask: _MaskLike = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve separate signal-time grouping and label-validity masks."""
    if signal_mask is not None:
        resolved_signal = _coerce_bool_mask(signal_mask, n_rows)
    elif valid_mask is not None:
        resolved_signal = _coerce_bool_mask(valid_mask, n_rows)
    else:
        resolved_signal = np.ones(n_rows, dtype=bool)

    if label_mask is not None:
        resolved_label = resolved_signal & _coerce_bool_mask(label_mask, n_rows)
    elif valid_mask is not None:
        resolved_label = resolved_signal & _coerce_bool_mask(valid_mask, n_rows)
    else:
        resolved_label = resolved_signal.copy()
    return resolved_signal, resolved_label


def anchor_matrix_from_panel(panel: pd.DataFrame) -> np.ndarray | None:
    """Extract the ``anchor__*`` columns as a row-aligned float matrix.

    Returns ``None`` when no anchor columns exist (marginal-aware search off),
    so callers keep their non-residualized behavior unchanged.
    """
    anchor_columns = sorted(column for column in panel.columns if str(column).startswith("anchor__"))
    if not anchor_columns:
        return None
    return np.asarray(panel[anchor_columns], dtype=float)


def _build_design_pinv(anchor_subset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([anchor_subset, np.ones(anchor_subset.shape[0], dtype=float)])
    design_pinv = np.linalg.pinv(design, rcond=np.finfo(float).eps * max(design.shape))
    return design, design_pinv


def _collapse_degenerate_residual(residual: np.ndarray, pred_subset: np.ndarray) -> np.ndarray:
    if residual.size == 0:
        return residual
    scale = max(1.0, float(np.ptp(pred_subset)), float(np.max(np.abs(pred_subset))))
    return np.zeros_like(residual) if float(np.ptp(residual)) <= 1e-12 * scale else residual


def _residualize_subset(
    pred_subset: np.ndarray, anchor_subset: np.ndarray, *, collapse_degenerate: bool = False
) -> np.ndarray:
    """Least-squares residual of ``pred_subset`` against anchors (+ intercept)."""
    design, design_pinv = _build_design_pinv(anchor_subset)
    residual = pred_subset - design @ (design_pinv @ pred_subset)
    return _collapse_degenerate_residual(residual, pred_subset) if collapse_degenerate else residual


def residualize_by_date(
    pred: pd.Series | np.ndarray,
    dates: pd.Series,
    anchors: np.ndarray,
    *,
    valid_mask: _MaskLike = None,
    collapse_degenerate: bool = False,
) -> pd.Series:
    """Per-date residual of ``pred`` against ``anchors`` (NaN where infeasible).

    Each cross-section residualizes against the anchors present on that date,
    matching the marginal-contribution gate; dates with too few overlapping
    rows for a well-posed regression yield NaN residuals (dropped downstream).
    """
    pred_values = _as_float_array(pred)
    anchor_values = np.asarray(anchors, dtype=float)
    residual = np.full(pred_values.shape, np.nan, dtype=float)
    mask_values = _coerce_bool_mask(valid_mask, pred_values.size)
    n_anchors = anchor_values.shape[1]
    date_series = pd.Series(dates).reset_index(drop=True)
    for _, index in pd.Series(np.arange(pred_values.size)).groupby(date_series, sort=False):
        positions = np.asarray(index, dtype=np.int64)
        group_pred = pred_values[positions]
        group_anchors = anchor_values[positions]
        finite = mask_values[positions] & np.isfinite(group_pred) & np.all(np.isfinite(group_anchors), axis=1)
        if int(finite.sum()) < max(3, n_anchors + 2):
            continue
        residual[positions[finite]] = _residualize_subset(
            group_pred[finite], group_anchors[finite], collapse_degenerate=collapse_degenerate
        )
    index = pred.index if isinstance(pred, pd.Series) else None
    return pd.Series(residual, index=index, dtype=float)


@dataclass(frozen=True)
class _ResidualizationGroup:
    positions: np.ndarray
    anchor_finite: np.ndarray
    min_rows: int
    design_pinv: np.ndarray | None


class ResidualizationContext:
    """Precomputed per-date anchor residualization for repeated predictions."""

    def __init__(self, dates: pd.Series, anchors: np.ndarray, *, valid_mask: _MaskLike = None) -> None:
        self.n_rows = int(len(dates))
        self.valid_mask = _coerce_bool_mask(valid_mask, self.n_rows)
        self.dates = pd.Series(dates).reset_index(drop=True)
        self.anchor_values = np.asarray(anchors, dtype=float)
        self.n_anchors = int(self.anchor_values.shape[1])
        self.groups = self._build_groups()

    def _build_groups(self) -> tuple[_ResidualizationGroup, ...]:
        groups = []
        min_rows = max(3, self.n_anchors + 2)
        grouped_positions = pd.Series(np.arange(self.n_rows)).groupby(
            self.dates, sort=False
        )
        for _, positions_series in grouped_positions:
            positions = np.asarray(positions_series, dtype=np.int64)
            group_anchors = self.anchor_values[positions]
            anchor_finite = self.valid_mask[positions] & np.all(np.isfinite(group_anchors), axis=1)
            design_pinv = None
            if int(anchor_finite.sum()) >= min_rows:
                design = np.column_stack(
                    [
                        group_anchors[anchor_finite],
                        np.ones(int(anchor_finite.sum()), dtype=float),
                    ]
                )
                design_pinv = np.linalg.pinv(
                    design, rcond=np.finfo(float).eps * max(design.shape)
                )
            groups.append(
                _ResidualizationGroup(
                    positions=positions,
                    anchor_finite=anchor_finite,
                    min_rows=min_rows,
                    design_pinv=design_pinv,
                )
            )
        return tuple(groups)

    def residualize(
        self, pred: pd.Series | np.ndarray, *, index: pd.Index | None = None
    ) -> pd.Series:
        pred_values = _as_float_array(pred)
        residual = np.full(pred_values.shape, np.nan, dtype=float)
        for group in self.groups:
            positions = group.positions
            group_pred = pred_values[positions]
            group_anchors = self.anchor_values[positions]
            finite = np.isfinite(group_pred) & group.anchor_finite
            if int(finite.sum()) < group.min_rows:
                continue
            pred_subset = group_pred[finite]
            anchor_subset = group_anchors[finite]
            if (
                group.design_pinv is not None
                and bool(np.array_equal(finite, group.anchor_finite))
            ):
                design = np.column_stack(
                    [
                        anchor_subset,
                        np.ones(anchor_subset.shape[0], dtype=float),
                    ]
                )
                beta = group.design_pinv @ pred_subset
                residual[positions[finite]] = pred_subset - design @ beta
            else:
                residual[positions[finite]] = _residualize_subset(
                    pred_subset, anchor_subset
                )
        return pd.Series(residual, index=index, dtype=float)


def _valid_scoring_frame(
    pred: pd.Series | np.ndarray, label: pd.Series | np.ndarray, dates: pd.Series | np.ndarray, valid_mask: _MaskLike = None
) -> pd.DataFrame:
    """Build a finite, positionally aligned ``(pred, label, date)`` frame restricted to ``valid_mask``."""
    pred_arr, label_arr = _as_float_array(pred), _as_float_array(label)
    date_series = pd.Series(dates).reset_index(drop=True)
    n_rows = len(date_series)
    if pred_arr.size != n_rows or label_arr.size != n_rows:
        raise ValueError(f"Input lengths mismatch: pred={pred_arr.size}, label={label_arr.size}, dates={n_rows}")
    finite_mask = _coerce_bool_mask(valid_mask, n_rows) & np.isfinite(pred_arr) & np.isfinite(label_arr) & date_series.notna().to_numpy(dtype=bool)
    return pd.DataFrame({"pred": pred_arr[finite_mask], "label": label_arr[finite_mask], "date": date_series.loc[finite_mask].reset_index(drop=True)})


def rank_ic_by_date(
    pred: pd.Series | np.ndarray, label: pd.Series | np.ndarray, dates: pd.Series, *, valid_mask: _MaskLike = None
) -> pd.Series:
    frame = _valid_scoring_frame(pred, label, dates, valid_mask=valid_mask)
    values = {}
    for date, group in frame.groupby("date"):
        if (
            len(group) < 3
            or group["pred"].nunique(dropna=True) < 2
            or group["label"].nunique(dropna=True) < 2
        ):
            continue
        corr, _ = spearmanr(
            group["pred"].to_numpy(dtype=float),
            group["label"].to_numpy(dtype=float),
        )
        if np.isfinite(corr):
            values[date] = float(corr)
    return pd.Series(values, dtype=float)


def rank_ic_stability_score(rank_ic_series: pd.Series) -> Dict[str, float]:
    if rank_ic_series.empty:
        return {
            "rank_ic_mean": 0.0,
            "rank_ic_std": 0.0,
            "rank_ic_ir": 0.0,
            "positive_ratio": 0.0,
            "n_dates": 0.0,
            "stability_score": -1.0,
        }
    mean = float(rank_ic_series.mean())
    std = float(rank_ic_series.std(ddof=1)) if len(rank_ic_series) > 1 else 0.0
    ir = mean / std if std > 1e-12 else 0.0
    positive_ratio = float((rank_ic_series > 0).mean())
    stability = abs(mean) * (0.5 + positive_ratio) + 0.05 * abs(ir)
    return {
        "rank_ic_mean": mean,
        "rank_ic_std": std,
        "rank_ic_ir": float(ir),
        "positive_ratio": positive_ratio,
        "n_dates": float(len(rank_ic_series)),
        "stability_score": float(stability),
    }


def _prepare_return_proxy_inputs(
    pred: pd.Series | np.ndarray,
    label: pd.Series | np.ndarray,
    dates: pd.Series | np.ndarray,
    *,
    valid_mask: _MaskLike = None,
    signal_mask: _MaskLike = None,
    label_mask: _MaskLike = None,
) -> tuple[np.ndarray, np.ndarray, pd.Series, np.ndarray, np.ndarray]:
    """Align arrays and separate signal-time grouping mask from label-validity mask."""
    pred_arr, label_arr = _as_float_array(pred), _as_float_array(label)
    date_series = pd.Series(dates).reset_index(drop=True)
    n_rows = len(date_series)
    if pred_arr.size != n_rows or label_arr.size != n_rows:
        raise ValueError(f"Input lengths mismatch: pred={pred_arr.size}, label={label_arr.size}, dates={n_rows}")
    sig_mask, lbl_mask = _resolve_signal_and_label_masks(
        n_rows, valid_mask=valid_mask, signal_mask=signal_mask, label_mask=label_mask
    )
    date_valid = date_series.notna().to_numpy(dtype=bool)
    signal_valid = sig_mask & np.isfinite(pred_arr) & date_valid
    label_valid = signal_valid & lbl_mask & np.isfinite(label_arr)
    return pred_arr, label_arr, date_series, signal_valid, label_valid


def long_short_return_by_date(
    pred: pd.Series | np.ndarray,
    label: pd.Series | np.ndarray,
    dates: pd.Series,
    *,
    quantiles: int = 5,
    min_group_size: int = 1,
    valid_mask: pd.Series | np.ndarray | Sequence[bool] | None = None,
    signal_mask: _MaskLike = None,
    label_mask: _MaskLike = None,
) -> pd.Series:
    pred_arr, label_arr, date_series, signal_valid, label_valid = _prepare_return_proxy_inputs(
        pred, label, dates, valid_mask=valid_mask, signal_mask=signal_mask, label_mask=label_mask
    )
    values: dict[object, float] = {}
    quantiles = max(2, int(quantiles))
    min_group_size = max(1, int(min_group_size))
    signal_positions = np.flatnonzero(signal_valid)
    for date, index in pd.Series(signal_positions).groupby(
        date_series.iloc[signal_positions].to_numpy(), sort=True
    ):
        pos = np.asarray(index, dtype=np.int64)
        value = _long_short_from_arrays(
            pred_arr[pos],
            label_arr[pos],
            quantiles=quantiles,
            min_group_size=min_group_size,
            label_valid=label_valid[pos],
        )
        if value is not None:
            values[date] = value
    return pd.Series(values, dtype=float)


def top_excess_return_by_date(
    pred: pd.Series | np.ndarray,
    label: pd.Series | np.ndarray,
    dates: pd.Series,
    *,
    quantiles: int = 5,
    min_group_size: int = 1,
    valid_mask: pd.Series | np.ndarray | Sequence[bool] | None = None,
    signal_mask: _MaskLike = None,
    label_mask: _MaskLike = None,
) -> tuple[pd.Series, pd.Series]:
    """Per-date long-only top-quantile excess return and bucket monotonicity.

    Buckets are fixed on the signal-time cross-section before applying
    ``label_mask`` / ``isfinite(label)`` inside each bucket so future label
    availability never alters historical quantile membership.
    """
    pred_arr, label_arr, date_series, signal_valid, label_valid = _prepare_return_proxy_inputs(
        pred, label, dates, valid_mask=valid_mask, signal_mask=signal_mask, label_mask=label_mask
    )
    excess_values: dict[object, float] = {}
    mono_values: dict[object, float] = {}
    quantiles = max(2, int(quantiles))
    min_group_size = max(1, int(min_group_size))
    signal_positions = np.flatnonzero(signal_valid)
    for date, index in pd.Series(signal_positions).groupby(
        date_series.iloc[signal_positions].to_numpy(), sort=True
    ):
        pos = np.asarray(index, dtype=np.int64)
        stats = _top_excess_from_arrays(
            pred_arr[pos],
            label_arr[pos],
            quantiles=quantiles,
            min_group_size=min_group_size,
            label_valid=label_valid[pos],
        )
        if stats is None:
            continue
        excess_values[date] = stats[0]
        mono_values[date] = stats[1]
    return (
        pd.Series(excess_values, dtype=float),
        pd.Series(mono_values, dtype=float),
    )


def return_proxy_mode(return_proxy_config: dict) -> str:
    """Resolve the return-proxy series semantics.

    ``top_excess`` (default) rewards the long-only top-quantile excess return
    that the post-rerank dual gate scores; ``long_short`` keeps the legacy
    top-minus-bottom spread for reproducing historical behavior.
    """
    mode = str(return_proxy_config.get("mode", "top_excess") or "top_excess")
    return mode if mode in {"top_excess", "long_short"} else "top_excess"


def return_proxy_score(
    return_series: pd.Series,
    return_proxy_config: dict,
    mono_series: pd.Series | None = None,
) -> Dict[str, float]:
    if return_series.empty:
        return {
            "return_proxy_mean": 0.0,
            "return_proxy_std": 0.0,
            "return_proxy_ir": 0.0,
            "return_proxy_win_rate": 0.0,
            "return_proxy_monotonicity": 0.0,
            "return_proxy_n_dates": 0.0,
            "return_proxy_score": 0.0,
        }
    mean = float(return_series.mean())
    std = float(return_series.std(ddof=1)) if len(return_series) > 1 else 0.0
    ir = mean / std if std > 1e-12 else 0.0
    win_rate = float((return_series > 0).mean())
    monotonicity = (
        float(mono_series.mean())
        if mono_series is not None and len(mono_series)
        else 0.0
    )
    score = (
        float(return_proxy_config.get("mean_weight", 1.0)) * mean
        + float(return_proxy_config.get("ir_weight", 0.05)) * ir
        + float(return_proxy_config.get("win_rate_weight", 0.02)) * (win_rate - 0.5)
        + float(return_proxy_config.get("monotonicity_weight", 0.0)) * monotonicity
    )
    return {
        "return_proxy_mean": mean,
        "return_proxy_std": std,
        "return_proxy_ir": float(ir),
        "return_proxy_win_rate": win_rate,
        "return_proxy_monotonicity": monotonicity,
        "return_proxy_n_dates": float(len(return_series)),
        "return_proxy_score": float(score),
    }


@dataclass(frozen=True)
class _AnchorProjection:
    mask: np.ndarray
    min_rows: int
    design_pinv: np.ndarray
    label_ranks: np.ndarray | None = None


@dataclass(frozen=True)
class _SignalGroup:
    positions: np.ndarray
    signal_mask: np.ndarray
    anchor_finite: np.ndarray | None = None
    anchor_projection: _AnchorProjection | None = None


@dataclass(frozen=True)
class _LabelGroup:
    label_values: np.ndarray
    label_finite: np.ndarray
    label_full_ranks: np.ndarray | None
    anchor_projection: _AnchorProjection | None = None


@dataclass(frozen=True)
class _LabelContext:
    name: str
    values: np.ndarray
    finite: np.ndarray
    groups: tuple[_LabelGroup, ...]


@dataclass(frozen=True)
class _PreparedLabelScore:
    name: str
    coverage: float
    rank_ic: np.ndarray
    returns: np.ndarray
    neg_returns: np.ndarray | None
    mono: np.ndarray | None = None
    neg_mono: np.ndarray | None = None


@dataclass(frozen=True)
class PreparedScore:
    labels: tuple[_PreparedLabelScore, ...]


class ScoringContext:
    """Precomputed date/label structures for repeated candidate scoring."""

    def __init__(
        self,
        dates: pd.Series,
        labels: pd.Series | pd.DataFrame,
        anchors: np.ndarray | None = None,
        *,
        valid_mask: _MaskLike = None,
        signal_mask: _MaskLike = None,
        label_mask: _MaskLike = None,
    ) -> None:
        self.n_rows = int(len(dates))
        self.signal_mask, self.label_mask = _resolve_signal_and_label_masks(
            self.n_rows, valid_mask=valid_mask, signal_mask=signal_mask, label_mask=label_mask
        )
        self.valid_mask = self.label_mask
        self.n_valid_rows = int(self.label_mask.sum())
        self.dates = pd.Series(dates).reset_index(drop=True)
        if anchors is None:
            self.anchor_matrix: np.ndarray | None = None
        else:
            anchor_array = np.asarray(anchors, dtype=float)
            self.anchor_matrix = anchor_array if anchor_array.shape[1] > 0 else None
        self.signal_groups = self._build_signal_groups(self.anchor_matrix)
        if isinstance(labels, pd.DataFrame):
            label_frame = labels.reset_index(drop=True)
        else:
            label_frame = pd.DataFrame({"label": pd.Series(labels).reset_index(drop=True)})
        label_contexts = []
        for column in label_frame.columns:
            label_values = _as_float_array(label_frame[column])
            label_contexts.append(
                _LabelContext(
                    name=str(column),
                    values=label_values,
                    finite=self.label_mask & np.isfinite(label_values),
                    groups=self._build_label_groups(label_values),
                )
            )
        self.labels = tuple(label_contexts)

    @classmethod
    def from_panel(cls, panel: pd.DataFrame, *, valid_mask: _MaskLike = None) -> "ScoringContext":
        label_columns = [column for column in panel.columns if str(column).startswith("label__")]
        labels = panel[label_columns] if label_columns else panel["label"]
        sig_mask = panel_signal_mask(panel)
        lbl_mask = panel_scoring_mask(panel)
        if valid_mask is not None:
            explicit_mask = _coerce_bool_mask(valid_mask, len(panel))
            sig_mask = explicit_mask if sig_mask is None else (sig_mask & explicit_mask)
            lbl_mask = explicit_mask if lbl_mask is None else (lbl_mask & explicit_mask)
        return cls(
            panel["date"],
            labels,
            anchors=anchor_matrix_from_panel(panel),
            signal_mask=sig_mask,
            label_mask=lbl_mask,
        )

    def _build_signal_groups(self, anchor_matrix: np.ndarray | None) -> tuple[_SignalGroup, ...]:
        groups = []
        grouped_positions = pd.Series(np.arange(self.n_rows)).groupby(self.dates, sort=True)
        for _, positions_series in grouped_positions:
            positions = np.asarray(positions_series, dtype=np.int64)
            group_signal = self.signal_mask[positions]
            anchor_finite = None
            anchor_projection = None
            if anchor_matrix is not None:
                group_anchors = anchor_matrix[positions]
                anchor_finite = group_signal & np.all(np.isfinite(group_anchors), axis=1)
                min_rows = max(3, group_anchors.shape[1] + 2)
                if int(anchor_finite.sum()) >= min_rows:
                    design = np.column_stack(
                        [group_anchors[anchor_finite], np.ones(int(anchor_finite.sum()), dtype=float)]
                    )
                    design_pinv = np.linalg.pinv(design, rcond=np.finfo(float).eps * max(design.shape))
                    anchor_projection = _AnchorProjection(
                        mask=anchor_finite, min_rows=min_rows, design_pinv=design_pinv
                    )
            groups.append(
                _SignalGroup(
                    positions=positions,
                    signal_mask=group_signal,
                    anchor_finite=anchor_finite,
                    anchor_projection=anchor_projection,
                )
            )
        return tuple(groups)

    def _build_label_groups(self, label_values: np.ndarray) -> tuple[_LabelGroup, ...]:
        groups = []
        for sig_group in self.signal_groups:
            positions = sig_group.positions
            group_values = label_values[positions]
            label_finite = self.label_mask[positions] & np.isfinite(group_values)
            full_ranks = None
            anchor_projection = None
            if label_finite.sum() >= 3 and np.unique(group_values[label_finite]).size >= 2:
                full_ranks = rankdata(group_values[label_finite], method="average").astype(float)
            if self.anchor_matrix is not None and sig_group.anchor_finite is not None:
                projection_mask = label_finite & sig_group.anchor_finite
                min_rows = max(3, self.anchor_matrix.shape[1] + 2)
                if int(projection_mask.sum()) >= min_rows:
                    projection_labels = group_values[projection_mask]
                    projection_ranks = (
                        rankdata(projection_labels, method="average").astype(float)
                        if np.unique(projection_labels).size >= 2
                        else None
                    )
                    _, design_pinv = _build_design_pinv(self.anchor_matrix[positions][projection_mask])
                    anchor_projection = _AnchorProjection(
                        mask=projection_mask,
                        min_rows=min_rows,
                        design_pinv=design_pinv,
                        label_ranks=projection_ranks,
                    )
            groups.append(
                _LabelGroup(
                    label_values=group_values,
                    label_finite=label_finite,
                    label_full_ranks=full_ranks,
                    anchor_projection=anchor_projection,
                )
            )
        return tuple(groups)


_BUCKET_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _as_float_array(values: pd.Series | np.ndarray) -> np.ndarray:
    if isinstance(values, pd.Series):
        try:
            return values.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError):
            return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)


def _pearson_from_ranks(left: np.ndarray, right: np.ndarray) -> float | None:
    left_centered = left - float(left.mean())
    right_centered = right - float(right.mean())
    denom = float(
        np.sqrt(
            np.dot(left_centered, left_centered)
            * np.dot(right_centered, right_centered)
        )
    )
    if denom <= 1e-12:
        return None
    value = float(np.dot(left_centered, right_centered) / denom)
    return value if np.isfinite(value) else None


def _bucket_labels(n_items: int, quantiles: int) -> np.ndarray:
    key = (int(n_items), int(quantiles))
    cached = _BUCKET_CACHE.get(key)
    if cached is not None:
        return cached
    labels = pd.qcut(
        np.arange(1, int(n_items) + 1, dtype=float),
        q=int(quantiles),
        labels=False,
        duplicates="drop",
    )
    result = np.asarray(labels, dtype=np.int64)
    _BUCKET_CACHE[key] = result
    return result


def _long_short_from_arrays(
    pred_values: np.ndarray,
    label_values: np.ndarray,
    *,
    quantiles: int,
    min_group_size: int,
    descending: bool = False,
    label_valid: np.ndarray | None = None,
) -> float | None:
    if pred_values.size < quantiles * min_group_size or np.unique(pred_values).size < 2:
        return None
    order = np.argsort(-pred_values if descending else pred_values, kind="mergesort")
    buckets = _bucket_labels(pred_values.size, quantiles)
    ordered_labels = label_values[order]
    ordered_valid = (
        np.isfinite(ordered_labels)
        if label_valid is None
        else (np.asarray(label_valid, dtype=bool)[order] & np.isfinite(ordered_labels))
    )
    top_mask = ordered_valid & (buckets == int(buckets.max()))
    bottom_mask = ordered_valid & (buckets == int(buckets.min()))
    if int(top_mask.sum()) < min_group_size or int(bottom_mask.sum()) < min_group_size:
        return None
    value = float(ordered_labels[top_mask].mean() - ordered_labels[bottom_mask].mean())
    return value if np.isfinite(value) else None


def _top_excess_from_arrays(
    pred_values: np.ndarray,
    label_values: np.ndarray,
    *,
    quantiles: int,
    min_group_size: int,
    descending: bool = False,
    label_valid: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """Long-only top-bucket excess and bucket monotonicity for one date group.

    Quantile buckets are assigned across all signal-valid ``pred_values`` first;
    ``label_valid`` (intersected with ``isfinite(label_values)``) is applied
    only when aggregating bucket means and cross-section mean.
    """
    if pred_values.size < quantiles * min_group_size or np.unique(pred_values).size < 2:
        return None
    order = np.argsort(-pred_values if descending else pred_values, kind="mergesort")
    buckets = _bucket_labels(pred_values.size, quantiles)
    ordered_labels = label_values[order]
    ordered_valid = (
        np.isfinite(ordered_labels)
        if label_valid is None
        else (np.asarray(label_valid, dtype=bool)[order] & np.isfinite(ordered_labels))
    )
    n_buckets = int(buckets.max()) + 1
    valid_buckets = buckets[ordered_valid]
    valid_labels = ordered_labels[ordered_valid]
    counts = np.bincount(valid_buckets, minlength=n_buckets)
    if counts[-1] < min_group_size:
        return None
    sums = np.bincount(valid_buckets, weights=valid_labels, minlength=n_buckets)
    bucket_means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    all_mean = float(valid_labels.mean())
    top_excess = float(bucket_means[-1] - all_mean)
    if not np.isfinite(top_excess):
        return None
    monotonicity = 0.0
    finite_buckets = np.isfinite(bucket_means)
    if int(finite_buckets.sum()) >= 2:
        mono = _pearson_from_ranks(
            rankdata(bucket_means[finite_buckets], method="average").astype(float),
            np.arange(1, int(finite_buckets.sum()) + 1, dtype=float),
        )
        if mono is not None:
            monotonicity = float(mono)
    return top_excess, monotonicity


def _residualize_with_projection(
    pred_subset: np.ndarray,
    anchor_subset: np.ndarray,
    projection: _AnchorProjection,
    *,
    collapse_degenerate: bool = False,
) -> np.ndarray:
    design = np.column_stack(
        [anchor_subset, np.ones(anchor_subset.shape[0], dtype=float)]
    )
    residual = pred_subset - design @ (projection.design_pinv @ pred_subset)
    return _collapse_degenerate_residual(residual, pred_subset) if collapse_degenerate else residual


def _residualize_group(
    pred_subset: np.ndarray,
    anchor_subset: np.ndarray,
    mask: np.ndarray,
    projection: _AnchorProjection | None,
    use_cache: bool,
    *,
    collapse_degenerate: bool = False,
) -> tuple[np.ndarray, bool]:
    cache_hit = bool(use_cache and projection is not None and np.array_equal(mask, projection.mask))
    if cache_hit:
        return (
            _residualize_with_projection(
                pred_subset, anchor_subset, projection, collapse_degenerate=collapse_degenerate
            ),
            True,
        )
    return _residualize_subset(pred_subset, anchor_subset, collapse_degenerate=collapse_degenerate), False


def prepare_score(
    pred: pd.Series | np.ndarray,
    context: ScoringContext,
    config: dict,
    *,
    include_negated: bool = False,
) -> PreparedScore:
    pred_values = _as_float_array(pred)
    pred_finite = np.isfinite(pred_values)
    objective_config = config.get("objective", {})
    use_anchor_projection_cache = not bool(
        config.get("_disable_anchor_projection_cache", False)
    )
    return_proxy_config = objective_config.get("return_proxy", {})
    return_proxy_enabled = bool(return_proxy_config.get("enabled", False))
    proxy_mode = return_proxy_mode(return_proxy_config)
    quantiles = max(2, int(return_proxy_config.get("quantiles", 5)))
    min_group_size = max(1, int(return_proxy_config.get("min_group_size", 1)))
    prepared_labels = []

    anchor_matrix = context.anchor_matrix
    group_signals: list[tuple[np.ndarray, np.ndarray]] = []
    min_anchor_rows = max(3, anchor_matrix.shape[1] + 2) if anchor_matrix is not None else 3
    if return_proxy_enabled:
        for sig_group in context.signal_groups:
            group_pred = pred_values[sig_group.positions]
            signal_pred_mask = sig_group.signal_mask & np.isfinite(group_pred)
            if anchor_matrix is not None and sig_group.anchor_finite is not None:
                signal_pred_mask = signal_pred_mask & sig_group.anchor_finite
                if int(signal_pred_mask.sum()) < min_anchor_rows:
                    group_signals.append((np.zeros(len(group_pred), dtype=bool), np.empty(0, dtype=float)))
                    continue
                res_subset, _ = _residualize_group(
                    group_pred[signal_pred_mask],
                    anchor_matrix[sig_group.positions][signal_pred_mask],
                    signal_pred_mask,
                    sig_group.anchor_projection,
                    use_anchor_projection_cache,
                    collapse_degenerate=True,
                )
                res_group_pred = np.full(len(group_pred), np.nan, dtype=float)
                res_group_pred[signal_pred_mask] = res_subset
                group_signals.append((signal_pred_mask, res_group_pred))
            else:
                group_signals.append((signal_pred_mask, group_pred))

    valid_denom = int(context.n_valid_rows)
    for label_context in context.labels:
        ic_pred_finite = np.zeros(context.n_rows, dtype=bool) if anchor_matrix is not None else pred_finite
        rank_ic_values, return_values, neg_return_values, mono_values, neg_mono_values = [], [], [], [], []

        for idx, (sig_group, group) in enumerate(zip(context.signal_groups, label_context.groups)):
            group_pred = pred_values[sig_group.positions]
            ic_mask = np.isfinite(group_pred) & group.label_finite
            pred_ic: np.ndarray | None = None
            cached_label_ranks: np.ndarray | None = None
            if anchor_matrix is not None and sig_group.anchor_finite is not None:
                ic_mask = ic_mask & sig_group.anchor_finite
                if int(ic_mask.sum()) >= min_anchor_rows:
                    pred_ic, cache_hit = _residualize_group(
                        group_pred[ic_mask],
                        anchor_matrix[sig_group.positions][ic_mask],
                        ic_mask,
                        group.anchor_projection,
                        use_anchor_projection_cache,
                    )
                    ic_pred_finite[sig_group.positions[ic_mask]] = np.isfinite(pred_ic)
                    if cache_hit and group.anchor_projection is not None:
                        cached_label_ranks = group.anchor_projection.label_ranks
            elif int(ic_mask.sum()) >= 3:
                pred_ic = group_pred[ic_mask]
                if bool(np.array_equal(ic_mask, group.label_finite)):
                    cached_label_ranks = group.label_full_ranks

            if pred_ic is not None:
                label_ic = group.label_values[ic_mask]
                if np.unique(pred_ic).size >= 2 and np.unique(label_ic).size >= 2:
                    pred_ranks = rankdata(pred_ic, method="average").astype(float)
                    label_ranks = (
                        cached_label_ranks
                        if cached_label_ranks is not None
                        else rankdata(label_ic, method="average").astype(float)
                    )
                    corr = _pearson_from_ranks(pred_ranks, label_ranks)
                    if corr is not None:
                        rank_ic_values.append(corr)

            if return_proxy_enabled:
                signal_pred_mask, res_group_pred = group_signals[idx]
                if int(signal_pred_mask.sum()) >= quantiles * min_group_size:
                    proxy_pred = res_group_pred[signal_pred_mask]
                    proxy_label = group.label_values[signal_pred_mask]
                    proxy_label_valid = group.label_finite[signal_pred_mask]
                    if proxy_mode == "long_short":
                        value = _long_short_from_arrays(
                            proxy_pred,
                            proxy_label,
                            quantiles=quantiles,
                            min_group_size=min_group_size,
                            descending=False,
                            label_valid=proxy_label_valid,
                        )
                        if value is not None:
                            return_values.append(value)
                        if include_negated:
                            neg_value = _long_short_from_arrays(
                                proxy_pred,
                                proxy_label,
                                quantiles=quantiles,
                                min_group_size=min_group_size,
                                descending=True,
                                label_valid=proxy_label_valid,
                            )
                            if neg_value is not None:
                                neg_return_values.append(neg_value)
                    else:
                        stats = _top_excess_from_arrays(
                            proxy_pred,
                            proxy_label,
                            quantiles=quantiles,
                            min_group_size=min_group_size,
                            descending=False,
                            label_valid=proxy_label_valid,
                        )
                        if stats is not None:
                            return_values.append(stats[0])
                            mono_values.append(stats[1])
                        if include_negated:
                            neg_stats = _top_excess_from_arrays(
                                proxy_pred,
                                proxy_label,
                                quantiles=quantiles,
                                min_group_size=min_group_size,
                                descending=True,
                                label_valid=proxy_label_valid,
                            )
                            if neg_stats is not None:
                                neg_return_values.append(neg_stats[0])
                                neg_mono_values.append(neg_stats[1])

        coverage = (
            float((ic_pred_finite & label_context.finite).sum() / valid_denom)
            if valid_denom > 0
            else 0.0
        )

        prepared_labels.append(
            _PreparedLabelScore(
                name=label_context.name,
                coverage=coverage,
                rank_ic=np.asarray(rank_ic_values, dtype=float),
                returns=np.asarray(return_values, dtype=float),
                neg_returns=np.asarray(neg_return_values, dtype=float)
                if include_negated
                else None,
                mono=np.asarray(mono_values, dtype=float),
                neg_mono=np.asarray(neg_mono_values, dtype=float)
                if include_negated
                else None,
            )
        )
    return PreparedScore(labels=tuple(prepared_labels))


def _rank_ic_stability_score_array(values: np.ndarray) -> Dict[str, float]:
    return rank_ic_stability_score(pd.Series(values, dtype=float))


def _apply_return_proxy_values(
    metrics: Dict[str, float],
    return_values: np.ndarray,
    objective_config: dict,
    mono_values: np.ndarray | None = None,
) -> Dict[str, float]:
    return_proxy_config = objective_config.get("return_proxy", {})
    adjusted = dict(metrics)
    if not return_proxy_config.get("enabled", False):
        return adjusted
    proxy_metrics = return_proxy_score(
        pd.Series(return_values, dtype=float),
        return_proxy_config,
        mono_series=pd.Series(mono_values, dtype=float)
        if mono_values is not None
        else None,
    )
    contribution = float(return_proxy_config.get("weight", 1.0)) * float(
        proxy_metrics["return_proxy_score"]
    )
    adjusted.update(proxy_metrics)
    adjusted["return_proxy_contribution"] = float(contribution)
    adjusted["stability_score"] = float(
        adjusted.get("stability_score", 0.0) + contribution
    )
    return adjusted


def summarize_prepared_score(
    prepared: PreparedScore,
    expr: ExpressionNode,
    config: dict,
    *,
    sign: int = 1,
) -> Dict[str, float]:
    objective_config = config.get("objective", {})
    stability_scores = []
    metrics: Dict[str, float] = {}
    multi_label = len(prepared.labels) > 1 or (
        prepared.labels and prepared.labels[0].name.startswith("label__")
    )

    for label_score in prepared.labels:
        rank_ic_values = label_score.rank_ic if sign >= 0 else -label_score.rank_ic
        horizon_metrics = _apply_objective_quality(
            _rank_ic_stability_score_array(rank_ic_values),
            label_score.coverage,
            objective_config,
        )
        if sign >= 0:
            return_values = label_score.returns
            mono_values = label_score.mono
        else:
            return_values = label_score.neg_returns
            mono_values = label_score.neg_mono
            if return_values is None:
                # Sign-flip fallback is only exact for the symmetric long-short
                # spread; the top-excess of the negated factor is the original
                # bottom-bucket excess, which needs the dedicated descending
                # pass (include_negated=True). Without it, contribute nothing
                # rather than a wrong value.
                if return_proxy_mode(objective_config.get("return_proxy", {})) == "long_short":
                    return_values = -label_score.returns
                else:
                    return_values = np.asarray([], dtype=float)
                mono_values = None
        horizon_metrics = _apply_return_proxy_values(
            horizon_metrics, return_values, objective_config, mono_values
        )
        stability_scores.append(float(horizon_metrics["stability_score"]))

        if multi_label:
            safe_name = str(label_score.name).replace("label__", "", 1)
            for key, value in horizon_metrics.items():
                metrics[f"{safe_name}_{key}"] = float(value)
        else:
            metrics.update(
                {key: float(value) for key, value in horizon_metrics.items()}
            )

    if multi_label:
        if stability_scores:
            values = np.asarray(stability_scores, dtype=float)
            std_penalty = float(
                config.get("label", {}).get("horizon_std_penalty", 0.25)
            )
            metrics["horizon_count"] = float(len(values))
            metrics["horizon_score_mean"] = float(values.mean())
            metrics["horizon_score_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
            metrics["stability_score"] = float(
                metrics["horizon_score_mean"]
                - std_penalty * metrics["horizon_score_std"]
            )
        else:
            metrics = rank_ic_stability_score(pd.Series(dtype=float))

    penalty = complexity_penalty(
        expr, float(objective_config.get("complexity_penalty", 0.0))
    )
    metrics["complexity_penalty"] = penalty
    metrics["score"] = float(metrics["stability_score"] - penalty)
    return metrics


def score_expression_fast(
    pred: pd.Series | np.ndarray,
    context: ScoringContext,
    expr: ExpressionNode,
    config: dict,
) -> Dict[str, float]:
    return summarize_prepared_score(prepare_score(pred, context, config), expr, config)


def _prediction_coverage(
    pred: pd.Series | np.ndarray,
    label: pd.Series | np.ndarray,
    *,
    valid_mask: pd.Series | np.ndarray | Sequence[bool] | None = None,
) -> float:
    pred_arr = _as_float_array(pred)
    label_arr = _as_float_array(label)
    if pred_arr.size != label_arr.size:
        raise ValueError(
            f"Input lengths mismatch: pred={pred_arr.size}, label={label_arr.size}"
        )
    mask = _coerce_bool_mask(valid_mask, pred_arr.size)
    denom = int(mask.sum())
    if denom <= 0:
        return 0.0
    return float((mask & np.isfinite(pred_arr) & np.isfinite(label_arr)).sum() / denom)


def _objective_quality_penalty(
    metrics: Dict[str, float], coverage: float, objective_config: dict
) -> float:
    penalty = 0.0

    min_coverage = objective_config.get("min_prediction_coverage")
    if min_coverage is not None:
        penalty += max(0.0, float(min_coverage) - float(coverage)) * float(
            objective_config.get("coverage_penalty_weight", 1.0)
        )

    min_n_dates = objective_config.get("min_n_dates")
    if min_n_dates is not None:
        target = max(1.0, float(min_n_dates))
        observed = float(metrics.get("n_dates", 0.0))
        penalty += max(0.0, (target - observed) / target) * float(
            objective_config.get("n_dates_penalty_weight", 1.0)
        )

    min_positive_ratio = objective_config.get("min_positive_ratio")
    if min_positive_ratio is not None:
        penalty += max(
            0.0, float(min_positive_ratio) - float(metrics.get("positive_ratio", 0.0))
        ) * float(objective_config.get("positive_ratio_penalty_weight", 1.0))

    min_sign_consistency = objective_config.get("min_sign_consistency")
    if min_sign_consistency is not None:
        positive_ratio = float(metrics.get("positive_ratio", 0.0))
        sign_consistency = max(positive_ratio, 1.0 - positive_ratio)
        penalty += max(0.0, float(min_sign_consistency) - sign_consistency) * float(
            objective_config.get("sign_consistency_penalty_weight", 1.0)
        )

    return float(penalty)


def _apply_objective_quality(
    metrics: Dict[str, float],
    coverage: float,
    objective_config: dict,
) -> Dict[str, float]:
    raw_stability = float(metrics.get("stability_score", 0.0))
    quality_penalty = _objective_quality_penalty(metrics, coverage, objective_config)
    adjusted = dict(metrics)
    adjusted["prediction_coverage"] = float(coverage)
    adjusted["raw_stability_score"] = raw_stability
    adjusted["quality_penalty"] = float(quality_penalty)
    adjusted["stability_score"] = float(raw_stability - quality_penalty)
    return adjusted


def _apply_return_proxy(
    metrics: Dict[str, float],
    pred: pd.Series | np.ndarray,
    label: pd.Series | np.ndarray,
    dates: pd.Series,
    objective_config: dict,
    *,
    valid_mask: pd.Series | np.ndarray | Sequence[bool] | None = None,
    signal_mask: _MaskLike = None,
    label_mask: _MaskLike = None,
) -> Dict[str, float]:
    return_proxy_config = objective_config.get("return_proxy", {})
    adjusted = dict(metrics)
    if not return_proxy_config.get("enabled", False):
        return adjusted

    mono: pd.Series | None = None
    if return_proxy_mode(return_proxy_config) == "long_short":
        returns = long_short_return_by_date(
            pred,
            label,
            dates,
            quantiles=int(return_proxy_config.get("quantiles", 5)),
            min_group_size=int(return_proxy_config.get("min_group_size", 1)),
            valid_mask=valid_mask,
            signal_mask=signal_mask,
            label_mask=label_mask,
        )
    else:
        returns, mono = top_excess_return_by_date(
            pred,
            label,
            dates,
            quantiles=int(return_proxy_config.get("quantiles", 5)),
            min_group_size=int(return_proxy_config.get("min_group_size", 1)),
            valid_mask=valid_mask,
            signal_mask=signal_mask,
            label_mask=label_mask,
        )
    proxy_metrics = return_proxy_score(returns, return_proxy_config, mono_series=mono)
    contribution = float(return_proxy_config.get("weight", 1.0)) * float(
        proxy_metrics["return_proxy_score"]
    )
    adjusted.update(proxy_metrics)
    adjusted["return_proxy_contribution"] = float(contribution)
    adjusted["stability_score"] = float(
        adjusted.get("stability_score", 0.0) + contribution
    )
    return adjusted


def complexity_penalty(expr: ExpressionNode, weight: float) -> float:
    return float(expression_complexity(expr) * weight)


def _score_single_label(
    pred: pd.Series | np.ndarray,
    label_series: pd.Series | np.ndarray,
    dates: pd.Series,
    objective_config: dict,
    *,
    anchors: np.ndarray | None = None,
    proxy_pred: pd.Series | np.ndarray | None = None,
    valid_mask: _MaskLike = None,
    signal_mask: _MaskLike = None,
    label_mask: _MaskLike = None,
) -> Dict[str, float]:
    resolved_signal, resolved_label = _resolve_signal_and_label_masks(
        len(dates), valid_mask=valid_mask, signal_mask=signal_mask, label_mask=label_mask
    )
    if anchors is not None:
        ic_valid = resolved_label & np.isfinite(_as_float_array(label_series))
        ic_pred: pd.Series | np.ndarray = residualize_by_date(pred, dates, anchors, valid_mask=ic_valid)
    else:
        ic_pred = pred
    rank_ic = rank_ic_by_date(ic_pred, label_series, dates, valid_mask=resolved_label)
    metrics = _apply_objective_quality(
        rank_ic_stability_score(rank_ic),
        _prediction_coverage(ic_pred, label_series, valid_mask=resolved_label),
        objective_config,
    )
    return _apply_return_proxy(
        metrics,
        pred if proxy_pred is None else proxy_pred,
        label_series,
        dates,
        objective_config,
        signal_mask=resolved_signal,
        label_mask=resolved_label,
    )


def score_expression(
    pred: pd.Series | np.ndarray,
    label: pd.Series | pd.DataFrame,
    dates: pd.Series,
    expr: ExpressionNode,
    config: dict,
    anchors: np.ndarray | None = None,
    *,
    valid_mask: _MaskLike = None,
    signal_mask: _MaskLike = None,
    label_mask: _MaskLike = None,
) -> Dict[str, float]:
    objective_config = config.get("objective", {})
    resolved_signal, resolved_label = _resolve_signal_and_label_masks(
        len(dates), valid_mask=valid_mask, signal_mask=signal_mask, label_mask=label_mask
    )
    proxy_enabled = bool(objective_config.get("return_proxy", {}).get("enabled", False))
    proxy_pred = (
        residualize_by_date(pred, dates, anchors, valid_mask=resolved_signal, collapse_degenerate=True)
        if (anchors is not None and proxy_enabled)
        else pred
    )
    if isinstance(label, pd.DataFrame):
        stability_scores = []
        metrics: Dict[str, float] = {}
        for column in label.columns:
            horizon_metrics = _score_single_label(
                pred,
                label[column],
                dates,
                objective_config,
                anchors=anchors,
                proxy_pred=proxy_pred,
                signal_mask=resolved_signal,
                label_mask=resolved_label,
            )
            stability_scores.append(float(horizon_metrics["stability_score"]))
            safe_name = str(column).replace("label__", "", 1)
            for key, value in horizon_metrics.items():
                metrics[f"{safe_name}_{key}"] = float(value)

        if stability_scores:
            values = np.asarray(stability_scores, dtype=float)
            std_penalty = float(
                config.get("label", {}).get("horizon_std_penalty", 0.25)
            )
            metrics["horizon_count"] = float(len(values))
            metrics["horizon_score_mean"] = float(values.mean())
            metrics["horizon_score_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
            metrics["stability_score"] = float(
                metrics["horizon_score_mean"]
                - std_penalty * metrics["horizon_score_std"]
            )
        else:
            metrics = rank_ic_stability_score(pd.Series(dtype=float))
    else:
        metrics = _score_single_label(
            pred,
            label,
            dates,
            objective_config,
            anchors=anchors,
            proxy_pred=proxy_pred,
            signal_mask=resolved_signal,
            label_mask=resolved_label,
        )
    penalty = complexity_penalty(
        expr, float(objective_config.get("complexity_penalty", 0.0))
    )
    metrics["complexity_penalty"] = penalty
    metrics["score"] = float(metrics["stability_score"] - penalty)
    return metrics
