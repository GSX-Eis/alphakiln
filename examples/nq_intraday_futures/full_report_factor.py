"""Strictly causal multi-timeframe FactorBase example for NQ 1m full-report evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest_and_analysis.evaluation.split import align_released_features
from utils.factor_base import FactorBase


def _aggregate_released_returns(
    frame: pd.DataFrame,
    signal_available_at: pd.DatetimeIndex,
    freq: str,
    col_name: str,
) -> np.ndarray:
    """Aggregate completed higher-timeframe returns and PIT-align them to 1m bars."""
    if frame.empty:
        return np.zeros(0, dtype=float)
    delta = pd.Timedelta(freq)
    max_bar_end = frame["timestamp_utc"].max() + pd.Timedelta(minutes=1)
    bucket_start = frame["timestamp_utc"].dt.floor(freq)
    grouped = (
        frame.assign(_bucket=bucket_start)
        .groupby("_bucket", sort=True, as_index=False)
        .agg(open=("open", "first"), close=("close", "last"))
    )
    grouped["high_tf_bar_end"] = grouped["_bucket"] + delta
    # Drop incomplete trailing buckets so truncating future bars never mutates historical features.
    completed = grouped.loc[grouped["high_tf_bar_end"] <= max_bar_end].copy()
    if completed.empty:
        return np.zeros(len(signal_available_at), dtype=float)
    completed["signal_available_at"] = completed["high_tf_bar_end"]
    completed[col_name] = np.where(
        completed["open"] > 0.0,
        (completed["close"] - completed["open"]) / completed["open"],
        np.nan,
    )
    aligned = align_released_features(
        completed[["high_tf_bar_end", "signal_available_at", col_name]],
        signal_available_at,
    )
    return aligned[col_name].to_numpy(dtype=float)


class NqMultiTimeframeMomentumFactor(FactorBase):
    """Causal 1m + PIT-aligned 5m/15m return blend for NQZ26 intraday bars."""

    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=pd.Series(dtype=float))

        parts: list[pd.DataFrame] = []
        for _, inst_df in data.groupby("instrument_id", sort=False):
            ordered = inst_df.sort_values("timestamp_utc").reset_index(drop=True)
            ordered["timestamp_utc"] = pd.to_datetime(ordered["timestamp_utc"], utc=True)
            available_at = pd.DatetimeIndex(ordered["timestamp_utc"] + pd.Timedelta(minutes=1))

            r_1m = np.where(
                ordered["open"].gt(0.0) & ordered["close"].notna(),
                (ordered["close"] - ordered["open"]) / ordered["open"],
                np.nan,
            )
            r_5m = _aggregate_released_returns(ordered, available_at, "5min", "ret_5m")
            r_15m = _aggregate_released_returns(ordered, available_at, "15min", "ret_15m")

            r_5m_safe = np.where(np.isfinite(r_5m), r_5m, 0.0)
            r_15m_safe = np.where(np.isfinite(r_15m), r_15m, 0.0)
            signal = np.where(
                np.isfinite(r_1m),
                0.50 * r_1m + 0.30 * r_5m_safe + 0.20 * r_15m_safe,
                np.nan,
            )
            parts.append(
                ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=signal)
            )
        return pd.concat(parts, ignore_index=True)
