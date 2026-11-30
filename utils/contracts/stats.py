"""Pure Layer 1 statistical primitives."""
from __future__ import annotations

import numpy as np
from scipy import stats as scipy_stats


def newey_west_mean_test(values, max_lag: int) -> tuple[float | None, float | None]:
    """Return legacy Bartlett HAC diagnostics with an asymptotic normal p value.

    This mean test is uncalibrated. Finite outputs are descriptive diagnostics
    and significance interpretation is unavailable.

    The caller must supply ordered, consecutive, equally spaced observations.
    Missing values must not be dropped here, since that would compress time.
    """
    if isinstance(max_lag, (bool, np.bool_)) or not isinstance(max_lag, (int, np.integer)) or max_lag < 0:
        raise ValueError("max_lag must be a non-negative integer")
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not np.isfinite(data).all():
        raise ValueError("HAC observations must be a finite one-dimensional series")
    if data.size < 2 or np.all(data == data[0]):
        return None, None

    centered = data - data.mean()
    lag_count = min(max_lag, data.size - 1)
    long_run_variance = np.dot(centered, centered) / data.size
    for lag in range(1, lag_count + 1):
        weight = 1 - lag / (lag_count + 1)
        covariance = np.dot(centered[lag:], centered[:-lag]) / data.size
        long_run_variance += 2 * weight * covariance

    if long_run_variance <= 0:
        return None, None
    standard_error = np.sqrt(long_run_variance / data.size)
    t_stat = float(data.mean() / standard_error)
    p_value = float(2 * scipy_stats.norm.sf(abs(t_stat)))
    return t_stat, p_value
