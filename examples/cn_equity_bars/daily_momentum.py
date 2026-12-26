"""Synthetic example 1: native daily price/volume momentum factor on ``cn_equity_bars``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from factors._shared.panel_ops import build_native_daily_wide_panel
from utils.factor_base import FactorBase


class NativeDailyMomentumFactor(FactorBase):
    """Scale-invariant 2-session close momentum preserving calendar and out-of-pool gaps."""

    DATA_FREQUENCY = '1d'
    OUTPUT_FREQUENCY = '1d'
    CAUSAL_VECTORIZED = True
    WARMUP_SESSIONS = 0

    def _get_cache_inputs(self) -> dict[str, object]:
        return {'lookback_sessions': 2}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return pd.DataFrame(columns=['timestamp_utc', 'instrument_id', 'factor_value'])
        panels, tradable = build_native_daily_wide_panel(self, data, ['close', 'money'])
        close = panels['close'].where(tradable)
        # Require 3 consecutive tradable sessions so out-of-pool/halted gaps are never bridged.
        valid_run = tradable & tradable.shift(1, fill_value=False) & tradable.shift(2, fill_value=False)
        mom = np.log(close / close.shift(2)).where(valid_run).replace([np.inf, -np.inf], np.nan)
        day_to_ts = pd.Series(data['timestamp_utc'].to_numpy(), index=pd.to_datetime(data['session_id'].to_numpy()).normalize())
        day_to_ts = day_to_ts[~day_to_ts.index.duplicated(keep='first')]
        wide = mom.loc[mom.index.isin(day_to_ts.index)].copy()
        wide.index = pd.DatetimeIndex(pd.to_datetime(day_to_ts.reindex(wide.index), utc=True), name='timestamp_utc')
        return wide
