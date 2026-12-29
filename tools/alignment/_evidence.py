"""Shared alignment correlation evidence rules within tools.alignment."""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats


def evaluate_paired_spearman(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    atol: float = 1e-6,
    round_decimals: Optional[int] = None,
) -> tuple[Optional[float], bool]:
    """Evaluate paired Spearman correlation on equal-length arrays.

    Returns ``(spearman, degenerate_mismatch)`` where:
    - values aligned within ``atol`` or identical constant cross-sections return ``(1.0, False)``;
    - constant-vs-varying, distinct constants, or non-finite correlations return ``(None, True)``;
    - valid finite correlations return ``(float(rho), False)``.
    """
    x_arr = np.asarray(x_vals, dtype=float)
    y_arr = np.asarray(y_vals, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.size == 0:
        raise ValueError("x_vals and y_vals must be non-empty arrays of identical shape")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        return None, True

    abs_diff = np.abs(x_arr - y_arr)
    if bool(np.all(abs_diff < atol)):
        return 1.0, False

    rx = np.round(x_arr, round_decimals) if round_decimals is not None else x_arr
    ry = np.round(y_arr, round_decimals) if round_decimals is not None else y_arr
    x_const = bool(np.ptp(rx) == 0.0)
    y_const = bool(np.ptp(ry) == 0.0)
    if (x_const or y_const) and np.array_equal(rx, ry):
        return 1.0, False
    if x_const or y_const:
        return None, True

    rho, _ = stats.spearmanr(rx, ry)
    if not np.isfinite(rho):
        return None, True
    return float(rho), False
