"""Scale-invariant Sharpe ratio helper with near-zero variance degeneracy detection."""

from __future__ import annotations

from math import frexp, isfinite

import numpy as np
import numpy.typing as npt

SHARPE_REL_STD_TOL = 1e-12


def compute_sharpe_ratio(
    values: npt.ArrayLike,
    ann_sqrt: float,
    *,
    rel_tol: float = SHARPE_REL_STD_TOL,
) -> float | None:
    """Return annualized Sharpe ratio, or ``None`` if sample is degenerate or non-finite."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size < 2 or not bool(np.all(np.isfinite(arr))) or bool(np.all(arr == arr[0])):
        return None
    if not isfinite(ann_sqrt) or ann_sqrt <= 0.0:
        return None
    max_abs = float(np.max(np.abs(arr)))
    if not isfinite(max_abs) or max_abs <= 0.0:
        return None
    # Power-of-two scaling prevents overflow/underflow while keeping IEEE-754 mantissas intact.
    _, exp = frexp(max_abs)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        scaled = np.ldexp(arr, -exp)
        max_abs_scaled = float(np.max(np.abs(scaled)))
        std_scaled = float((scaled - scaled[0]).std(ddof=1))
        if not isfinite(max_abs_scaled) or max_abs_scaled <= 0.0 or not isfinite(std_scaled):
            return None
        if (std_scaled / max_abs_scaled) <= rel_tol:
            return None
        mean_scaled = float(np.mean(scaled))
        if not isfinite(mean_scaled):
            return None
        out = (mean_scaled / std_scaled) * ann_sqrt
    return float(out) if isfinite(out) else None
