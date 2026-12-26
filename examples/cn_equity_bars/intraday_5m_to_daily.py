"""Synthetic example 2: 5min -> 1d cross-sectional intraday VWAP gap on ``cn_equity_bars``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.factor_base import FactorBase


class NativeIntradayVwapGapFactor(FactorBase):
    """Causal per-session 5m close-to-VWAP gap rolled up to daily cross-sectional output."""

    DATA_FREQUENCY = '5min'
    OUTPUT_FREQUENCY = '1d'
    CAUSAL_VECTORIZED = True
    WARMUP_SESSIONS = 0

    def _get_cache_inputs(self) -> dict[str, object]:
        return {'metric': 'intraday_close_vwap_gap'}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return pd.DataFrame(columns=['timestamp_utc', 'instrument_id', 'factor_value'])
        saved_attrs = data.attrs
        data.attrs = {}
        try:
            work = data.sort_values(['instrument_id', 'session_id', 'timestamp_utc'], kind='mergesort')
        finally:
            data.attrs = saved_attrs
        work.attrs = {}
        obs = work['observed'].astype(bool) if 'observed' in work.columns else pd.Series(True, index=work.index)
        close = pd.to_numeric(work['close'], errors='coerce').where(obs)
        raw_vol = pd.to_numeric(work['volume'], errors='coerce')
        raw_money = pd.to_numeric(work['money'], errors='coerce')
        vol_arr = raw_vol.to_numpy(dtype=float)
        money_arr = raw_money.to_numpy(dtype=float)
        valid = obs & np.isfinite(vol_arr) & (vol_arr > 0) & np.isfinite(money_arr) & (money_arr > 0)
        vol = raw_vol.where(valid, 0.0)
        money = raw_money.where(valid, 0.0)
        keys = [work['instrument_id'], work['session_id']]
        cum_money = money.groupby(keys, sort=False).cumsum()
        cum_vol = vol.groupby(keys, sort=False).cumsum()
        vwap = (cum_money / cum_vol.where(cum_vol > 0)).where(obs)
        gap = ((close - vwap) / vwap.where(vwap > 0)).replace([np.inf, -np.inf], np.nan)
        return pd.DataFrame({
            'timestamp_utc': work['timestamp_utc'].to_numpy(),
            'instrument_id': work['instrument_id'].to_numpy(),
            'factor_value': gap.to_numpy(dtype=float),
        })
