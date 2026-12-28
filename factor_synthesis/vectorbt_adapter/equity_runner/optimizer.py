"""Mean-variance portfolio optimizer and covariance estimator for equity backtests."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..slot_provider import (
    apply_magnitude_caps,
    extract_risk_attrs,
    same_contract_returns_from_prices,
    slice_causal_history,
    strict_returns_from_prices,
    validate_max_weight,
)


def parse_mvo_config(raw: Any) -> Dict[str, Any]:
    """Parse the optional mean-variance-optimizer block under ``weighting.mvo``."""
    mvo = dict(raw) if isinstance(raw, dict) else {}

    def _optional_limit(key: str, default: Optional[float]) -> Optional[float]:
        value = mvo.get(key, default)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    return {
        "risk_aversion": float(mvo.get("risk_aversion", 8.0)),
        "turnover_penalty": float(mvo.get("turnover_penalty", 0.05)),
        "cov_lookback_days": max(20, int(mvo.get("cov_lookback_days", 120))),
        "cov_min_obs": max(10, int(mvo.get("cov_min_obs", 40))),
        # Constrain-don't-neutralize: portfolio style/industry exposure may
        # deviate from the equal-weight basket by at most these limits.
        # None disables the corresponding constraint family.
        "style_dev_limit": _optional_limit("style_dev_limit", 0.5),
        "industry_dev_limit": _optional_limit("industry_dev_limit", 0.02),
        "maxiter": max(50, int(mvo.get("maxiter", 200))),
    }


def shrunk_covariance(
    selected: List[str],
    price_df: pd.DataFrame,
    as_of_date: Any,
    cfg: Dict[str, Any],
    *,
    returns_df: Optional[pd.DataFrame] = None,
    bars_per_year: float = 252.0,
    logger: Optional[logging.Logger] = None,
) -> Optional[np.ndarray]:
    """Annualized Ledoit-Wolf (identity-target) shrunk covariance of the basket."""
    annual_bars = float(bars_per_year)
    if not np.isfinite(annual_bars) or annual_bars <= 0.0:
        raise ValueError(
            f"bars_per_year must be finite and positive, got {bars_per_year!r}"
        )
    log = logger or logging.getLogger(__name__)
    attr_rets, concrete_df = extract_risk_attrs(price_df, returns_df)
    lookback = int(cfg["cov_lookback_days"])
    min_obs = int(cfg["cov_min_obs"])
    if lookback <= 0:
        return None
    if attr_rets is not None:
        cols = [s for s in selected if s in attr_rets.columns]
        if len(cols) != len(selected):
            return None
        sliced = slice_causal_history(attr_rets, as_of_date, logger=log)
        if sliced is None:
            return None
        rets = sliced[cols].tail(lookback).dropna(how="all")
    else:
        cols = [s for s in selected if s in price_df.columns]
        if len(cols) != len(selected):
            return None
        sliced = slice_causal_history(price_df, as_of_date, logger=log)
        if sliced is None:
            return None
        window = sliced[cols].tail(lookback + 1)
        rets = (
            same_contract_returns_from_prices(window, concrete_df).iloc[1:]
            if concrete_df is not None
            else strict_returns_from_prices(window).iloc[1:]
        ).dropna(how="all")
    if len(rets) < min_obs:
        return None
    x = rets.to_numpy(dtype=float)
    col_mean = np.nanmean(x, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    nan_mask = ~np.isfinite(x)
    if nan_mask.any():
        x[nan_mask] = np.take(col_mean, np.nonzero(nan_mask)[1])
    t, n = x.shape
    xc = x - x.mean(axis=0)
    sample = (xc.T @ xc) / max(t - 1, 1)
    mu = float(np.trace(sample)) / n
    target = mu * np.eye(n)
    d2 = float(np.sum((sample - target) ** 2))
    if d2 <= 1e-18:
        shrunk = sample
    else:
        b2 = 0.0
        for row in xc:
            outer = np.outer(row, row)
            b2 += float(np.sum((outer - sample) ** 2))
        b2 /= t * t
        delta = float(np.clip(b2 / d2, 0.0, 1.0))
        shrunk = delta * target + (1.0 - delta) * sample
    return shrunk * annual_bars


def mvo_exposure_constraints(
    selected: List[str],
    as_of_date: Any,
    w_eq: np.ndarray,
    cfg: Dict[str, Any],
    *,
    style_exposures_fn: Optional[Callable[[List[str], str], Optional[pd.DataFrame]]] = None,
    industry_groups_fn: Optional[Callable[[List[str], str], Dict[str, str]]] = None,
) -> List[Dict[str, Any]]:
    """Style/industry deviation constraints vs the equal-weight basket.

    For each style factor k: |(w - w_eq) @ X_k| <= style_dev_limit.
    For each industry j:     |(w - w_eq) @ G_j| <= industry_dev_limit.
    Missing exposure data degrades to "no constraint" rather than failing.
    """
    constraints: List[Dict[str, Any]] = []
    as_of_str = (
        str(pd.Timestamp(as_of_date).date())
        if not isinstance(as_of_date, str)
        else as_of_date
    )

    def _band(vector: np.ndarray, limit: float) -> None:
        base = float(w_eq @ vector)
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, v=vector, b=base, lim=limit: (
                    lim - float(w @ v) + b
                ),
                "jac": lambda w, v=vector: -v,
            }
        )
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, v=vector, b=base, lim=limit: (
                    lim + float(w @ v) - b
                ),
                "jac": lambda w, v=vector: v,
            }
        )

    style_limit = cfg["style_dev_limit"]
    if style_limit is not None and style_exposures_fn is not None:
        exposures = style_exposures_fn(selected, as_of_str)
        if exposures is not None:
            for column in exposures.columns:
                _band(exposures[column].to_numpy(dtype=float), float(style_limit))

    industry_limit = cfg["industry_dev_limit"]
    if industry_limit is not None and industry_groups_fn is not None:
        groups = industry_groups_fn(selected, as_of_str)
        if groups:
            for industry_code in sorted(set(groups.values())):
                indicator = np.array(
                    [
                        1.0 if groups.get(s) == industry_code else 0.0
                        for s in selected
                    ]
                )
                _band(indicator, float(industry_limit))
    return constraints


def mvo_weights(
    selected: List[str],
    score_series: pd.Series,
    price_df: pd.DataFrame,
    as_of_date: Any,
    prev_weights: Dict[str, float],
    cfg: Dict[str, Any],
    *,
    max_weight: Optional[float] = None,
    returns_df: Optional[pd.DataFrame] = None,
    bars_per_year: float = 252.0,
    style_exposures_fn: Optional[Callable[[List[str], str], Optional[pd.DataFrame]]] = None,
    industry_groups_fn: Optional[Callable[[List[str], str], Dict[str, str]]] = None,
    shrunk_covariance_fn: Optional[Callable[..., Optional[np.ndarray]]] = None,
    exposure_constraints_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    logger: Optional[logging.Logger] = None,
) -> Optional[Dict[str, float]]:
    """Solve max w'alpha - lambda*w'Sigma*w - c*sum|w - w_prev| over the basket.

    Long-only, fully invested (sum w = 1), per-name ``max_weight`` bound.
    Style/industry exposures are *constrained* relative to the equal-weight
    basket (not neutralized) so the small-cap alpha survives. Returns None
    when the optimizer cannot run (missing scipy, short history, solver
    failure); the caller falls back to signal weighting.
    """
    log = logger or logging.getLogger(__name__)
    cap = validate_max_weight(max_weight)
    n = len(selected)
    if n < 2:
        return None
    if cap is not None and cap * n < 1.0 - 1e-9:
        log.warning(
            f"[Overlay] MVO max_weight={cap} infeasible for full investment across "
            f"{n} names ({cap * n:.2f} < 1.0); falling back"
        )
        return None
    try:
        from scipy.optimize import minimize
    except ImportError:
        log.warning("[Overlay] MVO requires scipy; not installed")
        return None

    if shrunk_covariance_fn is not None:
        sigma = (
            shrunk_covariance_fn(
                selected, price_df, as_of_date, cfg, returns_df=returns_df
            )
            if returns_df is not None
            else shrunk_covariance_fn(selected, price_df, as_of_date, cfg)
        )
    else:
        sigma = (
            shrunk_covariance(
                selected,
                price_df,
                as_of_date,
                cfg,
                returns_df=returns_df,
                bars_per_year=bars_per_year,
                logger=log,
            )
            if returns_df is not None
            else shrunk_covariance(
                selected,
                price_df,
                as_of_date,
                cfg,
                bars_per_year=bars_per_year,
                logger=log,
            )
        )
    if sigma is None:
        return None

    # Alpha: cross-sectional z-score of the composite signal within the basket.
    scores = np.array(
        [float(score_series.get(s, np.nan)) for s in selected], dtype=float
    )
    if np.isnan(scores).any():
        fill = np.nanmedian(scores) if np.isfinite(np.nanmedian(scores)) else 0.0
        scores = np.where(np.isnan(scores), fill, scores)
    spread = float(scores.std())
    alpha = (scores - scores.mean()) / spread if spread > 1e-12 else np.zeros(n)

    prev = np.array(
        [float(prev_weights.get(s, 0.0)) for s in selected], dtype=float
    )
    w_eq = np.full(n, 1.0 / n)

    upper = min(1.0, cap) if cap is not None else 1.0
    bounds = [(0.0, upper)] * n
    constraints: List[Dict[str, Any]] = [
        {
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones(n),
        }
    ]
    if exposure_constraints_fn is not None:
        constraints.extend(exposure_constraints_fn(selected, as_of_date, w_eq, cfg))
    else:
        constraints.extend(
            mvo_exposure_constraints(
                selected,
                as_of_date,
                w_eq,
                cfg,
                style_exposures_fn=style_exposures_fn,
                industry_groups_fn=industry_groups_fn,
            )
        )

    lam = float(cfg["risk_aversion"])
    cost = float(cfg["turnover_penalty"])
    eps = 1e-6

    def objective(w: np.ndarray) -> float:
        delta = w - prev
        return float(
            -(w @ alpha)
            + lam * (w @ sigma @ w)
            + cost * np.sum(np.sqrt(delta**2 + eps**2))
        )

    def gradient(w: np.ndarray) -> np.ndarray:
        delta = w - prev
        return (
            -alpha
            + 2.0 * lam * (sigma @ w)
            + cost * delta / np.sqrt(delta**2 + eps**2)
        )

    result = minimize(
        objective,
        w_eq,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": int(cfg["maxiter"]), "ftol": 1e-10},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        log.debug(
            f"[Overlay] MVO solver failed at {as_of_date}: {result.message}"
        )
        return None
    weights = np.clip(result.x, 0.0, upper)
    weights[weights < 1e-12] = 0.0
    total = float(weights.sum())
    if total <= 0.0:
        return None
    weights = weights / total
    weight_map = {stock: float(w) for stock, w in zip(selected, weights)}
    if cap is not None and any(w > cap + 1e-12 for w in weight_map.values()):
        weight_map = apply_magnitude_caps(
            weight_map, {stock: cap for stock in selected}
        )
    return weight_map
