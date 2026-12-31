# -*- coding: utf-8 -*-
"""
Return-based sample weighting for long-only factor synthesis.

Implements asymmetric sample weighting strategies that give higher weight
to top-return stocks, aligned with A-share's long-only constraint where
only positive-return stocks are actionable.

Strategies:
    - return_magnitude: w_i = clip(max(0, y_i), 0, cap) + epsilon
    - quantile: Cross-sectional quantile bucketing (recommended for A-share)
    - softmax: w_i = softmax(y_i / tau) per cross-section
    - asymmetric_linear: w_i = alpha * max(0, y_i) + beta * max(0, -y_i) + epsilon

Reference:
    Guo et al. (2025) "A Novel Loss Function for Deep Learning Based
    Daily Stock Trading System" (arXiv:2502.17493)
"""

from typing import Optional
import logging

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def compute_return_based_weights(
    y_values: np.ndarray,
    y_index: pd.MultiIndex,
    config: dict,
    log: Optional[logging.Logger] = None,
) -> Optional[np.ndarray]:
    """
    Compute return-based sample weights from forward returns.

    The weights are computed cross-sectionally (per date) by default so that
    the relative ranking within each date determines the weight, not the
    absolute magnitude across dates.

    Args:
        y_values: 1-D array of raw forward returns.
        y_index: MultiIndex aligned with y_values (level 0 = datetime).
        config: Synthesis config dict containing ``sample_weight_method``
                and ``sample_weight_config``.
        log: Optional logger.

    Returns:
        Non-finite labels get zero weight. Finite labels are normalised to
        mean 1 per date (globally if cross-sectional weighting is disabled).
        All-zero groups stay zero. Returns ``None``
        if method is ``"none"`` or not specified.
    """
    log = log or logger

    method = config.get("sample_weight_method", "none")
    if method == "none" or method is None:
        return None

    sw_cfg = config.get("sample_weight_config", {})
    cross_sectional = sw_cfg.get("cross_sectional", True)

    dispatch = {
        "return_magnitude": _return_magnitude_weights,
        "quantile": _quantile_weights,
        "softmax": _softmax_weights,
        "asymmetric_linear": _asymmetric_linear_weights,
    }

    fn = dispatch.get(method)
    if fn is None:
        log.warning(
            "[ReturnWeight] Unknown sample_weight_method='%s', skipping.",
            method,
        )
        return None

    # Validate even when every label is missing.
    if method == "return_magnitude":
        cap = sw_cfg.get("cap", 0.10)
        if np.isnan(cap) or cap < 0:
            raise ValueError("cap must be nonnegative and not NaN")
        epsilon = sw_cfg.get("epsilon", 0.01)
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be nonnegative and finite")
    elif method == "quantile":
        top_pct = sw_cfg.get("top_pct", 0.20)
        bottom_pct = sw_cfg.get("bottom_pct", 0.20)
        for key, value in (("top_pct", top_pct), ("bottom_pct", bottom_pct)):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be finite and between 0 and 1")
        if top_pct + bottom_pct > 1.0:
            raise ValueError(
                f"top_pct + bottom_pct must be <= 1.0, got {top_pct} + {bottom_pct}"
            )
        for key, default in (("top_weight", 5.0), ("mid_weight", 1.0), ("bottom_weight", 0.5)):
            value = sw_cfg.get(key, default)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be nonnegative and finite")
    elif method == "softmax":
        _softmax_temperature(sw_cfg)
    elif method == "asymmetric_linear":
        for key, default in (("positive_scale", 3.0), ("negative_scale", 1.0), ("epsilon", 0.01)):
            value = sw_cfg.get(key, default)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be nonnegative and finite")

    weights = np.zeros(len(y_values), dtype=float)
    if not len(weights):
        return weights

    finite = np.isfinite(y_values)
    if cross_sectional:
        dates = y_index.get_level_values(0)
        groups = (finite & (dates == dt) for dt in dates.unique())
    else:
        groups = (finite,)

    for mask in groups:
        labels = y_values[mask]
        if not len(labels):
            continue
        if len(labels) == 1:
            # A positive singleton normalizes to one. Check its sign without
            # forming a potentially overflowing product, sum or logit.
            label = labels[0]
            if method == "softmax":
                weights[mask] = 1.0
                continue
            if method == "asymmetric_linear":
                weights[mask] = (
                    sw_cfg.get("epsilon", 0.01) > 0
                    or (label > 0 and sw_cfg.get("positive_scale", 3.0) > 0)
                    or (label < 0 and sw_cfg.get("negative_scale", 1.0) > 0)
                )
                continue
            if method == "return_magnitude":
                weights[mask] = epsilon > 0 or (label > 0 and cap > 0)
                continue
        group_weights = fn(labels, sw_cfg)
        mean = group_weights.mean()
        weights[mask] = group_weights / mean if mean > 0 else group_weights

    denom = float((weights ** 2).sum())
    n_eff = float(weights.sum() ** 2 / denom) if denom > 0.0 else 0.0
    log.info(
        "[ReturnWeight] method=%s, n=%d, n_eff=%.1f (%.1f%%), "
        "w_min=%.4f, w_max=%.4f, w_std=%.4f",
        method,
        len(weights),
        n_eff,
        100.0 * n_eff / max(len(weights), 1),
        float(weights.min()),
        float(weights.max()),
        float(weights.std()),
    )

    return weights


# ---------------------------------------------------------------------------
# Internal strategy implementations
# ---------------------------------------------------------------------------

def _return_magnitude_weights(y: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Asymmetric return-magnitude weighting (adapted from arXiv:2502.17493).

    ``w_i = clip(max(0, y_i), 0, cap) + epsilon``

    Only positive-valued labels contribute meaningfully.
    """
    epsilon = cfg.get("epsilon", 0.01)
    cap = cfg.get("cap", 0.10)

    w = np.clip(np.maximum(0.0, y), 0.0, cap) + epsilon
    return w


def _quantile_weights(y: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Quantile-bucketed weighting (recommended for A-share long-only).

    Top ``top_pct`` stocks get ``top_weight``, bottom ``bottom_pct``
    get ``bottom_weight``, middle stocks get ``mid_weight``.
    """
    top_pct = cfg.get("top_pct", 0.20)
    bottom_pct = cfg.get("bottom_pct", 0.20)
    for key, value in (("top_pct", top_pct), ("bottom_pct", bottom_pct)):
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be finite and between 0 and 1")
    if top_pct + bottom_pct > 1.0:
        raise ValueError(
            f"top_pct + bottom_pct must be <= 1.0, got {top_pct} + {bottom_pct}"
        )
    top_weight = cfg.get("top_weight", 5.0)
    mid_weight = cfg.get("mid_weight", 1.0)
    bottom_weight = cfg.get("bottom_weight", 0.5)

    n = len(y)
    if n == 0:
        return np.array([], dtype=float)

    # Rank in ascending order (higher y = higher rank)
    ranks = _rank_array(y)  # 0-based ranks
    pct = ranks / max(n - 1, 1)  # percentile in [0, 1]

    weights = np.full(n, mid_weight, dtype=float)
    if top_pct > 0:
        weights[pct >= (1.0 - top_pct)] = top_weight
    if bottom_pct == 1:
        weights.fill(bottom_weight)
    else:
        weights[pct < bottom_pct] = bottom_weight

    return weights


def _softmax_temperature(cfg: dict) -> float:
    tau = cfg.get("temperature", 1.0)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("temperature must be positive and finite")
    return tau


def _softmax_weights(y: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Softmax weighting with temperature control.

    ``w_i = softmax(y_i / tau)`` — low tau concentrates weight on the best stocks.
    """
    tau = _softmax_temperature(cfg)

    z = y / tau
    # Numerical stability: subtract max before exp
    z = z - z.max()
    exp_z = np.exp(z)
    w = exp_z / exp_z.sum()

    # Scale so that mean = 1 (softmax sums to 1, multiply by n)
    w = w * len(y)
    return w


def _asymmetric_linear_weights(y: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Asymmetric linear weighting with separate scales for positive/negative.

    ``w_i = alpha * max(0, y_i) + beta * max(0, -y_i) + epsilon``
    """
    alpha = cfg.get("positive_scale", 3.0)
    beta = cfg.get("negative_scale", 1.0)
    epsilon = cfg.get("epsilon", 0.01)

    w = alpha * np.maximum(0.0, y) + beta * np.maximum(0.0, -y) + epsilon
    return w


# ---------------------------------------------------------------------------
# Combination helpers
# ---------------------------------------------------------------------------

def _ic_weights(features: pd.DataFrame, returns: np.ndarray) -> np.ndarray:
    """Upweight dates with positive mean factor IC across at least ten valid pairs."""
    weights = np.zeros(len(features))
    for rows in features.groupby(level=0, sort=False).indices.values():
        rows = rows[np.isfinite(returns[rows])]
        weights[rows] = 1.0
        if len(rows) < 10:
            continue
        x = features.iloc[rows]
        y = pd.Series(returns[rows], index=x.index)
        x = x.where(np.isfinite(x))
        x = x.loc[:, (x.count() >= 10) & (x.nunique() > 1)]
        if not x.empty and y.nunique() > 1:
            daily_ic = x.corrwith(y).mean()
            if np.isfinite(daily_ic):
                weights[rows] += 10 * max(0.0, daily_ic)
    return weights / weights.mean() if weights.any() else weights


def training_weights(
    features: pd.DataFrame, raw_returns: Optional[pd.Series], config: dict, log: logging.Logger,
) -> Optional[np.ndarray]:
    """Compute weights only after purging, feature selection and training-row filtering."""
    from .preprocessing import compute_sample_weights

    time = compute_sample_weights(
        features, weight_decay=float(config.get("sample_weight_decay", 1.0)),
        half_life=float(config.get("sample_weight_half_life", 0.0)), logger=log,
    )
    weights = None
    if config.get("sample_weight_method") not in (None, "none") or config.get("sample_weight_ic_based"):
        if raw_returns is None or not raw_returns.index.is_unique or not features.index.is_unique:
            raise ValueError("Sample weights require unique keyed raw_returns")
        values = raw_returns.reindex(features.index).to_numpy(dtype=float, na_value=np.nan)
        weights = compute_return_based_weights(values, features.index, config, log)
        if config.get("sample_weight_ic_based"):
            weights = combine_weights(_ic_weights(features, values), weights)

    combine = config.get("sample_weight_config", {}).get("combine_with_time_decay", True)
    weights = combine_weights(time, weights, combine=combine)
    if weights is not None and (
        not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any()
    ):
        raise ValueError("Sample weights must be finite, nonnegative and not all zero")
    return weights


def combine_weights(
    time_weights: Optional[np.ndarray],
    return_weights: Optional[np.ndarray],
    combine: bool = True,
) -> Optional[np.ndarray]:
    """
    Combine time-decay and return-based weights multiplicatively.

    If either is ``None`` the other is returned directly. The result
    is normalised to mean = 1.
    """
    if time_weights is None and return_weights is None:
        return None
    if time_weights is None:
        return return_weights
    if return_weights is None:
        return time_weights
    if not combine:
        # Prefer return-based weights when combine=False
        return return_weights

    combined = time_weights * return_weights
    c_mean = combined.mean()
    if c_mean > 0:
        combined = combined / c_mean
    return combined


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _rank_array(a: np.ndarray) -> np.ndarray:
    """Return 0-based ranks (ascending) with average tie-breaking."""
    temp = a.argsort()
    ranks = np.empty_like(temp, dtype=float)
    sorted_values = a[temp]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(a)]
    ranks[temp] = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    return ranks
