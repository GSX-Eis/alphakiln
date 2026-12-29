"""Prepared weekly TopK net utility helpers shared across synthesis stages."""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

TOP10_UTILITY_VERSION = "return_date_v2"


def prepare_top10_context(
    raw_returns: np.ndarray, index: pd.MultiIndex, *, top_k: int
) -> dict[str, Any]:
    """Prepare immutable weekly row groups for repeated TopK scoring."""
    values = np.asarray(raw_returns, dtype=float)
    if len(values) != len(index):
        raise ValueError("raw_returns and index lengths differ")
    dates = pd.DatetimeIndex(index.get_level_values(0))
    stocks = index.get_level_values(1).astype(str).to_numpy()
    stock_codes = np.unique(stocks)
    stock_ids = np.searchsorted(stock_codes, stocks)
    valid_return = np.isfinite(values)
    weeks = dates.to_period("W-SUN")

    rebalance_dates: list[np.datetime64] = []
    row_positions: list[np.ndarray] = []
    for week in weeks.unique().sort_values():
        week_positions = np.flatnonzero((weeks == week) & valid_return)
        if not len(week_positions):
            continue
        date = dates.to_numpy()[week_positions].min()
        positions = week_positions[dates.to_numpy()[week_positions] == date]
        rebalance_dates.append(np.datetime64(date))
        row_positions.append(positions)
    return {
        "rebalance_dates": np.asarray(rebalance_dates, dtype="datetime64[ns]"),
        "row_positions": tuple(row_positions),
        "stock_ids": stock_ids.astype(np.int32, copy=False),
        "returns": values,
        "row_count": len(index),
        "top_k": int(top_k),
    }


def filter_common_top10_context(
    context: Mapping[str, Any],
    *predictions: np.ndarray,
) -> dict[str, Any]:
    """Restrict a prepared context to weeks where all predictions have >= top_k finite scores."""
    row_count = int(context["row_count"])
    arrays = [np.asarray(prediction, dtype=float) for prediction in predictions]
    for array in arrays:
        if len(array) != row_count:
            raise ValueError("prediction and prepared context lengths differ")

    top_k = int(context["top_k"])
    rebalance_dates = np.asarray(context["rebalance_dates"], dtype="datetime64[ns]")
    row_positions = context["row_positions"]
    keep_indices = [
        idx
        for idx, positions in enumerate(row_positions)
        if all(
            int(np.count_nonzero(np.isfinite(array[positions]))) >= top_k
            for array in arrays
        )
    ]
    keep = np.asarray(keep_indices, dtype=np.intp)
    return {
        **context,
        "rebalance_dates": rebalance_dates[keep],
        "row_positions": tuple(row_positions[idx] for idx in keep_indices),
    }


def _topk_exact(scores: np.ndarray, stock_ids: np.ndarray, top_k: int) -> np.ndarray:
    """Argpartition TopK with the exact ``(-score, stock_code)`` cutoff rule."""
    if len(scores) < top_k:
        return np.empty(0, dtype=np.intp)
    threshold_index = len(scores) - top_k
    threshold = scores[np.argpartition(scores, threshold_index)[threshold_index]]
    above = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)
    remaining = top_k - len(above)
    if remaining:
        tied = tied[np.argsort(stock_ids[tied], kind="stable")[:remaining]]
    return np.concatenate((above, tied))


def _score_prepared_top10(
    prediction: np.ndarray, context: Mapping[str, Any], *, cost_rate: float
) -> tuple[float, pd.Series, float]:
    prediction = np.asarray(prediction, dtype=float)
    if len(prediction) != int(context["row_count"]):
        raise ValueError("prediction and prepared context lengths differ")
    top_k = int(context["top_k"])
    previous: Optional[np.ndarray] = None
    net_returns: dict[pd.Timestamp, float] = {}
    turnovers: list[float] = []
    for date, positions in zip(context["rebalance_dates"], context["row_positions"]):
        finite = np.isfinite(prediction[positions])
        eligible = positions[finite]
        if len(eligible) < top_k:
            continue
        selected_local = _topk_exact(
            prediction[eligible], context["stock_ids"][eligible], top_k
        )
        selected = eligible[selected_local]
        selected_stock_ids = context["stock_ids"][selected]
        turnover = (
            0.5
            if previous is None
            else 1.0
            - len(np.intersect1d(previous, selected_stock_ids, assume_unique=True))
            / top_k
        )
        gross = float(context["returns"][selected].mean())
        net_returns[pd.Timestamp(date)] = gross - cost_rate * turnover
        turnovers.append(turnover)
        previous = selected_stock_ids

    series = pd.Series(net_returns, name="inner_weekly_net_return").sort_index()
    standard_deviation = float(series.std(ddof=1)) if len(series) >= 2 else math.nan
    if (
        len(series) < 2
        or not math.isfinite(standard_deviation)
        or standard_deviation == 0
    ):
        return -math.inf, series, float(np.mean(turnovers)) if turnovers else math.nan
    sharpe = float(series.mean() / standard_deviation * math.sqrt(52.0))
    return sharpe, series, float(np.mean(turnovers))


def top10_net_utility(
    prediction: np.ndarray,
    raw_returns: np.ndarray,
    index: pd.MultiIndex,
    *,
    top_k: int,
    cost_rate: float,
    target_period: int,
    prepared_context: Optional[Mapping[str, Any]] = None,
) -> tuple[float, pd.Series, float]:
    """Compatibility wrapper for exact prepared weekly TopK utility."""
    del target_period  # The weekly rebalance cadence determines annualization.
    prediction = np.asarray(prediction, dtype=float)
    raw_returns = np.asarray(raw_returns, dtype=float)
    if prepared_context is None:
        prepared_context = prepare_top10_context(raw_returns, index, top_k=top_k)
    sharpe, weekly, turnover = _score_prepared_top10(
        prediction, prepared_context, cost_rate=cost_rate
    )
    weekly.attrs["top10_utility_version"] = TOP10_UTILITY_VERSION
    return sharpe, weekly, turnover


__all__ = [
    "TOP10_UTILITY_VERSION",
    "filter_common_top10_context",
    "prepare_top10_context",
    "top10_net_utility",
]
