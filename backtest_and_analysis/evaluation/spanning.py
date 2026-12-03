"""Spanning regression (alpha + Bartlett Newey-West HAC inference) evaluation primitive."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import t as student_t

from . import kernels
from .types import CalibrationStatus

BandwidthMethod = Literal["fixed", "nw94"]


@dataclass(frozen=True)
class SpanningRegressionResult:
    """Result of an OLS spanning regression with Bartlett Newey-West HAC inference.

    When ``annualization`` is provided, ``annualized_alpha = alpha * annualization``,
    ``annualized_appraisal_ratio = appraisal_ratio * sqrt(annualization)``, and
    ``target_sharpe`` / ``benchmark_sharpe`` are likewise scaled by
    ``sqrt(annualization)`` to stay on the same annualized scale.
    """

    betas: dict[str, float]
    beta_se: dict[str, float]
    beta_t_stats: dict[str, float]
    beta_p_values: dict[str, float]
    hac_lag: int
    bandwidth_method: BandwidthMethod
    n_total: int
    n_valid: int
    n_dropped: int
    alpha_level: float
    reason: str | None
    alpha: float = np.nan
    annualized_alpha: float = np.nan
    alpha_se: float = np.nan
    alpha_t_stat: float = np.nan
    alpha_p_value: float = np.nan
    alpha_ci_lower: float = np.nan
    alpha_ci_upper: float = np.nan
    r_squared: float = np.nan
    adj_r_squared: float = np.nan
    residual_std: float = np.nan
    appraisal_ratio: float = np.nan
    annualized_appraisal_ratio: float = np.nan
    target_sharpe: float = np.nan
    benchmark_sharpe: float = np.nan
    calibration_status: CalibrationStatus = "uncalibrated"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary with pure Python scalar values."""
        payload = asdict(self)
        for key, value in payload.items():
            if isinstance(value, dict):
                payload[key] = {str(k): float(v) for k, v in value.items()}
            elif isinstance(value, (np.floating, float)):
                payload[key] = float(value)
            elif isinstance(value, (np.integer, int)):
                payload[key] = int(value)
        return payload


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _validate_scalar_params(
    *, hac_lag: int | Literal["auto"], alpha: float, annualization: float | None,
) -> tuple[int | None, BandwidthMethod, float, float | None]:
    alpha_val = _finite_real(alpha, "alpha")
    if not (0.0 < alpha_val < 1.0) or not (0.0 < alpha_val / 2.0 < 0.5):
        raise ValueError("alpha must be between 0 and 1 with a representable alpha / 2")

    ann_val: float | None = None
    if annualization is not None:
        ann_val = _finite_real(annualization, "annualization")
        if ann_val <= 0.0:
            raise ValueError("annualization must be positive")

    if isinstance(hac_lag, str) and hac_lag == "auto":
        return None, "nw94", alpha_val, ann_val
    return kernels._positive_int(hac_lag, "hac_lag", minimum=0), "fixed", alpha_val, ann_val


def _is_scalar_na(item: Any) -> bool:
    if isinstance(item, (complex, np.complexfloating)):
        return False
    if item is None or item is pd.NA or item is pd.NaT:
        return True
    return pd.api.types.is_scalar(item) and bool(pd.isna(item))


def _scalar_to_float64(item: Any, name: str) -> float:
    if _is_scalar_na(item):
        return np.nan
    if isinstance(item, Real) and not isinstance(item, (bool, np.bool_, np.timedelta64)):
        try:
            return float(item)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain only real numeric values") from exc
    raise ValueError(f"{name} must contain only real numeric values")


def _object_to_float64(values: np.ndarray, name: str) -> np.ndarray:
    out = np.fromiter(
        (_scalar_to_float64(item, name) for item in values.flat),
        dtype=np.float64,
        count=values.size,
    )
    return out.reshape(values.shape)


def _series_to_float64(series: pd.Series, name: str) -> np.ndarray:
    dtype = series.dtype
    if (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
        or isinstance(dtype, (pd.CategoricalDtype, pd.PeriodDtype, pd.IntervalDtype, pd.StringDtype))
    ):
        raise ValueError(f"{name} must be real numeric")
    if pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype):
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    if pd.api.types.is_object_dtype(dtype):
        return _object_to_float64(series.to_numpy(), name)
    raise ValueError(f"{name} must be real numeric")


def _is_row_container(item: Any) -> bool:
    return isinstance(
        item,
        (np.ndarray, pd.Series, pd.Index, pd.api.extensions.ExtensionArray, Sequence),
    ) and not isinstance(item, (str, bytes, bytearray))


def _array_to_float64(arr_like: Any, *, name: str, allowed_ndims: tuple[int, ...]) -> np.ndarray:
    if isinstance(arr_like, (str, bytes, bytearray, pd.MultiIndex)):
        raise ValueError(f"{name} must be real numeric")
    if isinstance(arr_like, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        if 1 not in allowed_ndims:
            raise ValueError(f"{name} has unsupported dimensionality")
        series = arr_like if isinstance(arr_like, pd.Series) else pd.Series(arr_like)
        return _series_to_float64(series, name)
    if isinstance(arr_like, Sequence) and not isinstance(arr_like, (np.ndarray, memoryview)):
        if len(arr_like) == 0:
            if 1 not in allowed_ndims:
                raise ValueError(f"{name} has unsupported dimensionality")
            return np.empty(0, dtype=np.float64)
        if 2 in allowed_ndims and _is_row_container(arr_like[0]):
            rows = [_array_to_float64(row, name=name, allowed_ndims=(1,)) for row in arr_like]
            width = rows[0].shape[0]
            if any(row.shape[0] != width for row in rows):
                raise ValueError(f"{name} rows must have consistent length")
            return np.empty((len(rows), 0), dtype=np.float64) if width == 0 else np.stack(rows, axis=0)
        if 1 not in allowed_ndims:
            raise ValueError(f"{name} must be a 1-dimensional real numeric sequence")
        return np.fromiter(
            (_scalar_to_float64(item, name) for item in arr_like),
            dtype=np.float64,
            count=len(arr_like),
        )
    raw = np.asarray(arr_like)
    if raw.ndim not in allowed_ndims:
        shape_desc = "1-dimensional" if allowed_ndims == (1,) else "1D or 2D"
        raise ValueError(f"{name} must be a {shape_desc} real numeric sequence")
    if raw.dtype.kind == "O":
        return _object_to_float64(raw, name)
    if raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be real numeric")
    return np.asarray(raw, dtype=np.float64)


def _extract_target(target_returns: pd.Series | npt.ArrayLike) -> tuple[np.ndarray, pd.Index | None]:
    if isinstance(target_returns, pd.DataFrame):
        raise ValueError("target_returns must be 1-dimensional (pd.Series or 1D array-like)")
    if isinstance(target_returns, pd.Series):
        return _series_to_float64(target_returns, "target_returns"), target_returns.index
    return _array_to_float64(target_returns, name="target_returns", allowed_ndims=(1,)), None


def _extract_benchmark(
    benchmark_returns: pd.Series | pd.DataFrame | npt.ArrayLike,
) -> tuple[np.ndarray, pd.Index | None, list[str]]:
    if isinstance(benchmark_returns, pd.DataFrame):
        if benchmark_returns.shape[1] == 0:
            raise ValueError("benchmark_returns DataFrame must have at least one column")
        names = [str(col) for col in benchmark_returns.columns]
        if len(set(names)) != len(names):
            raise ValueError("benchmark_returns columns must have unique string names")
        cols = [
            _series_to_float64(benchmark_returns.iloc[:, idx], "benchmark_returns")
            for idx in range(benchmark_returns.shape[1])
        ]
        return np.column_stack(cols), benchmark_returns.index, names
    if isinstance(benchmark_returns, pd.Series):
        name = (
            str(benchmark_returns.name)
            if benchmark_returns.name is not None and str(benchmark_returns.name) != ""
            else "benchmark"
        )
        return _series_to_float64(benchmark_returns, "benchmark_returns")[:, None], benchmark_returns.index, [name]
    arr = _array_to_float64(benchmark_returns, name="benchmark_returns", allowed_ndims=(1, 2))
    if arr.ndim == 1:
        return arr[:, None], None, ["benchmark"]
    if arr.shape[1] == 0:
        raise ValueError("benchmark_returns must have at least one column")
    return arr, None, [f"benchmark_{i}" for i in range(arr.shape[1])]


def _is_strictly_monotonic(index: pd.Index) -> bool:
    return bool(index.is_monotonic_increasing and index.is_unique)


def _nw94_auto_lag(u_scaled: np.ndarray) -> int:
    """Select Bartlett HAC lag via Newey-West (1994) on aggregated scaled scores."""
    n = u_scaled.shape[0]
    max_lag = n - 1
    # Summing scaled scores preserves exact scale invariance under positive return rescaling.
    h = u_scaled.sum(axis=1)
    pilot = min(max_lag, max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
    gamma = np.array([float(np.dot(h[lag:], h[: n - lag])) / n for lag in range(pilot + 1)], dtype=np.float64)
    s0 = float(gamma[0] + 2.0 * gamma[1:].sum())
    s1 = float(2.0 * np.dot(np.arange(1, pilot + 1, dtype=np.float64), gamma[1:]))
    if not np.isfinite([s0, s1, gamma[0]]).all() or gamma[0] <= 0.0 or s0 <= 1e-12 * gamma[0]:
        return pilot
    bandwidth = 1.1447 * np.cbrt(n * (s1 / s0) ** 2)
    return pilot if not np.isfinite(bandwidth) else int(np.clip(np.floor(bandwidth), 0, max_lag))


def _sharpe(values: np.ndarray, ann_sqrt: float) -> float:
    max_abs = float(np.max(np.abs(values)))
    if not np.isfinite(max_abs) or max_abs <= 0.0:
        return np.nan
    scaled = values / max_abs
    std = float(np.std(scaled, ddof=1))
    return np.nan if (not np.isfinite(std) or std <= 0.0) else float((np.mean(scaled) / std) * ann_sqrt)


def evaluate_spanning_regression(
    target_returns: pd.Series | npt.ArrayLike,
    benchmark_returns: pd.Series | pd.DataFrame | npt.ArrayLike,
    *,
    hac_lag: int | Literal["auto"] = "auto",
    alpha: float = 0.05,
    annualization: float | None = None,
) -> SpanningRegressionResult:
    """Evaluate spanning regression alpha and factor exposures with Bartlett NW HAC inference.

    Runs OLS ``target_returns = alpha + B @ betas + e`` and computes Bartlett (1987)
    Newey-West HAC standard errors (asymptotic ``use_correction=False``) with Student-t
    inference (``df = n_valid - (k + 1)``). When ``annualization`` is provided,
    ``annualized_alpha = alpha * annualization`` and ``annualized_appraisal_ratio``,
    ``target_sharpe``, and single-benchmark ``benchmark_sharpe`` are scaled by
    ``sqrt(annualization)``. Always returns ``calibration_status="uncalibrated"``.
    """
    fixed_lag, bandwidth_method, alpha_level, ann_val = _validate_scalar_params(
        hac_lag=hac_lag, alpha=alpha, annualization=annualization,
    )
    reported_lag = 0 if fixed_lag is None else fixed_lag

    y_raw, target_idx = _extract_target(target_returns)
    b_raw, bench_idx, bench_names = _extract_benchmark(benchmark_returns)
    k = b_raw.shape[1]

    def fail(
        reason: str, *, lag_used: int = reported_lag, total: int = 0, valid: int = 0, dropped: int = 0,
    ) -> SpanningRegressionResult:
        nan_map = {name: np.nan for name in bench_names}
        return SpanningRegressionResult(
            betas=dict(nan_map), beta_se=dict(nan_map),
            beta_t_stats=dict(nan_map), beta_p_values=dict(nan_map),
            hac_lag=int(lag_used), bandwidth_method=bandwidth_method,
            n_total=int(total), n_valid=int(valid), n_dropped=int(dropped),
            alpha_level=alpha_level, reason=reason, calibration_status="uncalibrated",
        )

    if target_idx is not None and bench_idx is not None:
        if not (_is_strictly_monotonic(target_idx) and _is_strictly_monotonic(bench_idx)):
            return fail("non_monotonic_index")
        common = target_idx.intersection(bench_idx)
        y_aligned = y_raw[target_idx.get_indexer(common)]
        b_aligned = b_raw[bench_idx.get_indexer(common)]
    else:
        if len(y_raw) != b_raw.shape[0]:
            raise ValueError("target_returns and benchmark_returns must have the same number of observations")
        if (target_idx is not None and not _is_strictly_monotonic(target_idx)) or (
            bench_idx is not None and not _is_strictly_monotonic(bench_idx)
        ):
            return fail("non_monotonic_index")
        y_aligned, b_aligned = y_raw, b_raw

    n_total = int(len(y_aligned))
    valid_mask = np.isfinite(y_aligned) & np.all(np.isfinite(b_aligned), axis=1)
    n_valid = int(np.count_nonzero(valid_mask))
    n_dropped = n_total - n_valid
    counts = {"total": n_total, "valid": n_valid, "dropped": n_dropped}

    if n_valid <= k + 1:
        return fail("insufficient_sample", **counts)

    y_valid, b_valid = y_aligned[valid_mask], b_aligned[valid_mask]

    # Normalize each column into [-1, 1] before centering/rank/QR so extreme finite scales never overflow.
    mb = np.max(np.abs(b_valid), axis=0)
    if np.any(~np.isfinite(mb)) or np.any(mb <= 0.0):
        return fail("collinear_or_constant_benchmark", **counts)
    b_hat = b_valid / mb
    if np.any(np.ptp(b_hat, axis=0) == 0.0) or np.any(np.std(b_hat, axis=0) == 0.0):
        return fail("collinear_or_constant_benchmark", **counts)

    b_centered = b_hat - b_hat.mean(axis=0)
    b_norms = np.linalg.norm(b_centered, axis=0)
    if np.any(b_norms == 0.0):
        return fail("collinear_or_constant_benchmark", **counts)
    x_hat = np.column_stack([np.ones(n_valid, dtype=np.float64), b_hat])
    try:
        if np.linalg.matrix_rank(b_centered / b_norms) < k or np.linalg.matrix_rank(x_hat) < k + 1:
            return fail("collinear_or_constant_benchmark", **counts)
    except np.linalg.LinAlgError:
        return fail("collinear_or_constant_benchmark", **counts)

    if fixed_lag is not None and fixed_lag >= n_valid:
        return fail("insufficient_hac_lag_sample", **counts)

    my = float(np.max(np.abs(y_valid)))
    if not np.isfinite(my) or my <= 0.0:
        return fail("constant_target", **counts)
    y_hat = y_valid / my
    if np.ptp(y_hat) == 0.0:
        return fail("constant_target", **counts)
    y_shifted = y_hat - y_hat[0]
    tss_hat = float(np.sum((y_shifted - y_shifted.mean()) ** 2))
    if not np.isfinite(tss_hat) or tss_hat <= 0.0:
        return fail("constant_target", **counts)

    try:
        q_mat, r_mat = np.linalg.qr(x_hat, mode="reduced")
        r_diag = np.abs(np.diag(r_mat))
        if not np.all(np.isfinite(r_diag)) or np.max(r_diag) <= 0.0 or np.any(r_diag <= 1e-15 * np.max(r_diag)):
            return fail("collinear_or_constant_benchmark", **counts)
        r_inv = np.linalg.solve(r_mat, np.eye(k + 1, dtype=np.float64))
        qty = q_mat.T @ y_hat
        theta_hat = np.linalg.solve(r_mat, qty)
    except np.linalg.LinAlgError:
        return fail("collinear_or_constant_benchmark", **counts)

    if not np.all(np.isfinite(r_inv)) or not np.all(np.isfinite(theta_hat)):
        return fail("collinear_or_constant_benchmark", **counts)

    resid_hat = y_hat - q_mat @ qty
    sse_hat = float(resid_hat @ resid_hat)
    if not np.isfinite(sse_hat) or sse_hat <= 1e-24 * tss_hat:
        return fail("degenerate_hac_variance", **counts)

    rms_hat = np.sqrt(np.mean(b_hat ** 2, axis=0))
    u_norm = resid_hat[:, None] * np.column_stack([np.ones(n_valid, dtype=np.float64), b_hat / rms_hat])
    used_lag = _nw94_auto_lag(u_norm) if fixed_lag is None else fixed_lag

    # Compute Bartlett HAC in orthonormal Q-space, then map via R^{-1} without squaring cond(X).
    g_q = resid_hat[:, None] * q_mat
    s_q = g_q.T @ g_q
    for lag in range(1, used_lag + 1):
        cross = g_q[lag:].T @ g_q[:-lag]
        s_q += (1.0 - lag / (used_lag + 1)) * (cross + cross.T)

    v_hat = r_inv @ s_q @ r_inv.T
    diag_v_hat = np.diag(v_hat)
    df = n_valid - (k + 1)
    v_ols_hat_diag = (sse_hat / df) * np.sum(r_inv ** 2, axis=1)
    if not np.all(np.isfinite(diag_v_hat)) or np.any(diag_v_hat <= 0.0) or np.any(diag_v_hat <= 1e-24 * v_ols_hat_diag):
        return fail("degenerate_hac_variance", lag_used=used_lag, **counts)

    se_hat = np.sqrt(diag_v_hat)
    t_stats = theta_hat / se_hat
    p_values = 2.0 * student_t.sf(np.abs(t_stats), df)
    crit = float(student_t.isf(alpha_level / 2.0, df))

    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        scales = np.concatenate(([my], my / mb))
        theta = theta_hat * scales
        se = se_hat * scales
        ratios = theta / se
        alpha_hat, alpha_se = float(theta[0]), float(se[0])
        alpha_ci_lower = float((theta_hat[0] - crit * se_hat[0]) * my)
        alpha_ci_upper = float((theta_hat[0] + crit * se_hat[0]) * my)
        r_squared = float(1.0 - sse_hat / tss_hat)
        adj_r_squared = float(1.0 - (1.0 - r_squared) * (n_valid - 1) / df)
        residual_std_hat = float(np.sqrt(sse_hat / df))
        residual_std = float(residual_std_hat * my)
        appraisal_ratio = float(theta_hat[0] / residual_std_hat)

        ann_sqrt = float(np.sqrt(ann_val)) if ann_val is not None else 1.0
        annualized_alpha = float(alpha_hat * ann_val) if ann_val is not None else np.nan
        annualized_appraisal_ratio = float(appraisal_ratio * ann_sqrt) if ann_val is not None else np.nan

    core_values = [
        alpha_hat, alpha_se, t_stats[0], p_values[0], alpha_ci_lower, alpha_ci_upper,
        r_squared, adj_r_squared, residual_std, appraisal_ratio,
        *theta[1:], *se[1:], *t_stats[1:], *p_values[1:],
    ]
    if ann_val is not None:
        core_values.extend((annualized_alpha, annualized_appraisal_ratio))
    min_normal = float(np.finfo(np.float64).tiny)
    subnormal_collapse = (
        np.any(se < min_normal)
        or residual_std < min_normal
        or any(theta_hat[i] != 0.0 and abs(theta[i]) < min_normal for i in range(k + 1))
        or not np.all(np.isclose(ratios, t_stats, rtol=1e-9, atol=1e-12))
    )
    if not np.all(np.isfinite(core_values)) or subnormal_collapse:
        return fail("degenerate_hac_variance", lag_used=used_lag, **counts)

    return SpanningRegressionResult(
        alpha=alpha_hat,
        annualized_alpha=annualized_alpha,
        alpha_se=alpha_se,
        alpha_t_stat=float(t_stats[0]),
        alpha_p_value=float(p_values[0]),
        alpha_ci_lower=alpha_ci_lower,
        alpha_ci_upper=alpha_ci_upper,
        betas={name: float(val) for name, val in zip(bench_names, theta[1:], strict=True)},
        beta_se={name: float(val) for name, val in zip(bench_names, se[1:], strict=True)},
        beta_t_stats={name: float(val) for name, val in zip(bench_names, t_stats[1:], strict=True)},
        beta_p_values={name: float(val) for name, val in zip(bench_names, p_values[1:], strict=True)},
        r_squared=r_squared,
        adj_r_squared=adj_r_squared,
        residual_std=residual_std,
        appraisal_ratio=appraisal_ratio,
        annualized_appraisal_ratio=annualized_appraisal_ratio,
        target_sharpe=_sharpe(y_valid, ann_sqrt),
        benchmark_sharpe=_sharpe(b_valid[:, 0], ann_sqrt) if k == 1 else np.nan,
        hac_lag=int(used_lag),
        bandwidth_method=bandwidth_method,
        n_total=n_total,
        n_valid=n_valid,
        n_dropped=n_dropped,
        alpha_level=alpha_level,
        reason=None,
        calibration_status="uncalibrated",
    )
