"""Synthetic example 3: valuation + multi-period PIT TTM earnings yield on ``cn_equity_bars``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from factors._shared.fundamental_ttm import compute_pit_ttm_panel
from utils.factor_base import FactorBase


class NativeEarningsYieldTTMFactor(FactorBase):
    """PIT earnings yield (net_profit_ttm / market_cap) backed by ``aux_features`` + ``fundamental_ttm``."""

    DATA_FREQUENCY = '1d'
    OUTPUT_FREQUENCY = '1d'
    CAUSAL_VECTORIZED = True
    WARMUP_SESSIONS = 0
    AUX_FEATURES: tuple[str, ...] = ('equity_valuation_1d.market_cap',)
    PIT_FINANCIAL_TABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
        ('fundamental_income_events', ('net_profit',)),
    )

    def _get_cache_inputs(self) -> dict[str, object]:
        events = getattr(self, '_slot_pit_financial_events', None) or {}
        return {'metric': 'pit_ep_ttm', **{f'pit_{k}': v for k, v in sorted(events.items())}}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty or 'equity_valuation_1d.market_cap' not in data.columns:
            return pd.DataFrame(columns=['timestamp_utc', 'instrument_id', 'factor_value'])
        events = (getattr(self, '_slot_pit_financial_events', None) or {}).get('fundamental_income_events', pd.DataFrame())
        ts_unique = pd.DatetimeIndex(sorted(pd.to_datetime(data['timestamp_utc'].to_numpy(), utc=True).unique()))
        instruments = sorted(data['instrument_id'].astype(str).unique().tolist())
        ttm_panel = compute_pit_ttm_panel(events, dates=ts_unique, instruments=instruments, value_col='net_profit')
        mcap_df = pd.DataFrame({
            'timestamp_utc': data['timestamp_utc'].to_numpy(),
            'instrument_id': data['instrument_id'].to_numpy(),
            'mcap': pd.to_numeric(data['equity_valuation_1d.market_cap'].to_numpy(), errors='coerce'),
        })
        mcap = mcap_df.pivot(index='timestamp_utc', columns='instrument_id', values='mcap').reindex(index=ts_unique, columns=instruments)
        ep = (ttm_panel / mcap.where(mcap > 0)).replace([np.inf, -np.inf], np.nan)
        ep.index.name = 'timestamp_utc'
        return ep
