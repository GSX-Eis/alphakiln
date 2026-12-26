"""Native A-share execution microstructure contract for ``cn_equity_bars``."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from utils.bars.catalog import identifier
from utils.price_adjustment import ExecutionView, PriceScale, PriceScaleError, SignalView, require_price_scale, resolve_price_scale
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import ExecutionProfile

from .native_schema import PROVIDER_KIND, assert_unique_join_keys, require_native_table, trade_date_sql_expr

_RAW_PRICE_FIELDS = frozenset({'open', 'high', 'low', 'close'})


class CnEquityMicrostructure:
    """Raw-price A-share limit/halt/ST/T+1/lot/fee microstructure with explicit capability flags."""

    provider_kind, supports_historical_revision, uses_factor_adjusted_pricing = PROVIDER_KIND, False, True
    # Explicit A-share execution capability attributes consumed by downstream backtest/synthesis (AK-3c).
    enforces_t_plus_one, t_plus_days, enforces_price_limits = True, 1, True
    enforces_halt_filter, enforces_st_filter, default_lot_size, allow_short = True, True, 100, False
    execution_price_scale, supports_daily_tradability_table = PriceScale.RAW, True

    def __init__(self, connection: duckdb.DuckDBPyConnection, calendar: SessionCalendar, *, commission_bps: float | None = None, sell_tax_bps: float | None = None, slippage_bps: float = 0.0, benchmark_instrument: str | None = None) -> None:
        self.has_explicit_fees = commission_bps is not None or sell_tax_bps is not None
        self.connection, self.calendar = connection, calendar
        self.execution_profile = ExecutionProfile('close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session', allow_short=False, commission_bps=0.0 if commission_bps is None else commission_bps, sell_tax_bps=0.0 if sell_tax_bps is None else sell_tax_bps, slippage_bps=slippage_bps, benchmark_instrument=benchmark_instrument)

    def is_st_on(self, session_id: str, instrument_id: str) -> bool:
        require_native_table(self.connection, 'equity_st_status_1d', required_columns=('instrument_id', 'trade_date', 'is_st'), field='is_st')
        row = self.connection.execute('SELECT CAST(is_st AS BOOLEAN) FROM main.equity_st_status_1d WHERE instrument_id=? AND CAST(trade_date AS DATE)=CAST(? AS DATE)', [instrument_id, str(session_id)]).fetchone()
        return bool(row is not None and row[0] is True)

    def _raw_daily_prices(self, instrument_id: str, days: list[str], field: str = 'close') -> dict[str, float]:
        if field not in _RAW_PRICE_FIELDS:
            raise ValueError(f'Unsupported execution_price_field: {field!r}')
        bcols = require_native_table(self.connection, 'market_bars_1d', required_columns=('instrument_id', 'timestamp_utc', field), field=field)
        td_sql = trade_date_sql_expr('timestamp_utc', bcols['timestamp_utc'])
        return {str(sid): (float(val) if val is not None else float('nan')) for sid, val in self.connection.execute(f'SELECT {td_sql}::VARCHAR, CAST({identifier(field)} AS DOUBLE) FROM main.market_bars_1d WHERE instrument_id=? AND {td_sql} IN (SELECT unnest(?)::DATE)', [instrument_id, days]).fetchall()}

    def tradability_mask(self, grid: pd.DataFrame | ExecutionView | SignalView, *, instrument_id: str, exclude_st: bool = True) -> pd.Series:
        """Enforce raw-price limits, halt, ST, and T+1 rules on ``grid`` for ``instrument_id``."""
        if isinstance(grid, SignalView):
            raise PriceScaleError('SignalView cannot be passed to tradability_mask; limit checks require RAW ExecutionView')
        if isinstance(grid, ExecutionView):
            explicit_scale, frame = require_price_scale(grid, PriceScale.RAW), grid.frame
        elif isinstance(grid, pd.DataFrame):
            explicit_scale, frame = resolve_price_scale(grid), grid
        else:
            raise TypeError('tradability_mask grid must be a DataFrame or ExecutionView')
        if frame.empty:
            return pd.Series(index=frame.index, dtype=bool)
        days = sorted({str(d) for d in frame['session_id']})
        lo_d, hi_d = pd.Timestamp(days[0]).date(), pd.Timestamp(days[-1]).date()
        require_native_table(self.connection, 'equity_daily_limits_and_halt', required_columns=('instrument_id', 'trade_date', 'paused', 'high_limit', 'low_limit'), field='paused')
        assert_unique_join_keys(self.connection, 'equity_daily_limits_and_halt', instruments=[instrument_id], start_date=lo_d, end_date=hi_d)
        lim = self.connection.execute('SELECT CAST(trade_date AS DATE)::VARCHAR AS sid, CAST(paused AS BOOLEAN) AS paused, CAST(high_limit AS DOUBLE) AS high_limit, CAST(low_limit AS DOUBLE) AS low_limit FROM main.equity_daily_limits_and_halt WHERE instrument_id=? AND CAST(trade_date AS DATE) IN (SELECT unnest(?)::DATE)', [instrument_id, days]).fetchdf().set_index('sid')
        sids = frame['session_id'].astype(str)
        pmap = lim['paused'].to_dict() if 'paused' in lim else {}
        halted = sids.map(lambda s: pmap.get(s) is not False).astype(bool)
        if 'paused' in frame.columns:
            p_num = pd.to_numeric(frame['paused'], errors='coerce')
            halted = halted | (p_num.notna() & p_num.ne(0)).fillna(False)
        if exclude_st:
            require_native_table(self.connection, 'equity_st_status_1d', required_columns=('instrument_id', 'trade_date', 'is_st'), field='is_st')
            assert_unique_join_keys(self.connection, 'equity_st_status_1d', instruments=[instrument_id], start_date=lo_d, end_date=hi_d)
            st_map = dict(self.connection.execute('SELECT CAST(trade_date AS DATE)::VARCHAR, CAST(is_st AS BOOLEAN) FROM main.equity_st_status_1d WHERE instrument_id=? AND CAST(trade_date AS DATE) IN (SELECT unnest(?)::DATE)', [instrument_id, days]).fetchall())
            is_st = sids.map(lambda s: st_map.get(s) is True).astype(bool)
        else:
            is_st = pd.Series(False, index=frame.index, dtype=bool)
        raw_col = 'raw_close' if 'raw_close' in frame.columns else ('execution_price' if 'execution_price' in frame.columns else None)
        if raw_col is not None:
            px = pd.to_numeric(frame[raw_col], errors='coerce')
        elif 'close' in frame.columns and explicit_scale is PriceScale.RAW:
            px = pd.to_numeric(frame['close'], errors='coerce')
        else:
            if explicit_scale is not None and explicit_scale.is_adjusted:
                raise PriceScaleError('Adjusted price frame rejected for raw limit check; pass raw_close or ExecutionView')
            px = sids.map(self._raw_daily_prices(instrument_id, days, field='close')).astype(float)
        hi_lim, lo_lim = pd.to_numeric(sids.map(lim['high_limit'].to_dict()), errors='coerce'), pd.to_numeric(sids.map(lim['low_limit'].to_dict()), errors='coerce')
        mask = np.isfinite(px) & px.gt(0) & np.isfinite(hi_lim) & np.isfinite(lo_lim) & ~halted
        if 'instrument_id' in frame.columns:
            mask &= frame['instrument_id'].eq(instrument_id)
        side = frame['side'] if 'side' in frame.columns else pd.Series('', index=frame.index)
        if not side.isin(('', 'buy', 'sell')).all():
            raise ValueError("side must be 'buy' or 'sell'")
        if 'entry_session_id' in frame.columns:
            entry = frame['entry_session_id']
            mask &= side.eq('buy') | entry.isna() | entry.astype(str).lt(sids)
        return (mask & (~is_st | side.eq('sell')) & (side.eq('sell') | px.lt(hi_lim)) & (side.eq('buy') | px.gt(lo_lim))).astype(bool)

    def daily_tradability_table(self, dates: Sequence[str], stocks: Sequence[str], *, execution_price_field: str = 'open') -> dict[str, Any]:
        """Batch-compute (T, N) raw-price A-share tradability matrices from native tables."""
        if execution_price_field not in ('open', 'close'):
            raise ValueError(f'Unsupported execution_price_field: {execution_price_field!r}')
        dlist, slist = list(dict.fromkeys(str(d) for d in dates)), list(dict.fromkeys(str(s) for s in stocks))
        t_len, n_len = len(dlist), len(slist)
        raw_px, hi_lim, lo_lim = (np.full((t_len, n_len), np.nan, dtype=np.float64) for _ in range(3))
        halted, st_hist = np.ones((t_len, n_len), dtype=bool), np.zeros((t_len, n_len), dtype=bool)
        d_idx, s_idx = {d: i for i, d in enumerate(dlist)}, {s: i for i, s in enumerate(slist)}
        if t_len > 0 and n_len > 0:
            bcols = require_native_table(self.connection, 'market_bars_1d', required_columns=('instrument_id', 'timestamp_utc', execution_price_field))
            require_native_table(self.connection, 'equity_daily_limits_and_halt', required_columns=('instrument_id', 'trade_date', 'paused', 'high_limit', 'low_limit'))
            require_native_table(self.connection, 'equity_st_status_1d', required_columns=('instrument_id', 'trade_date', 'is_st'))
            lo_d, hi_d = min(pd.Timestamp(d).date() for d in dlist), max(pd.Timestamp(d).date() for d in dlist)
            for tbl in ('equity_daily_limits_and_halt', 'equity_st_status_1d'):
                assert_unique_join_keys(self.connection, tbl, instruments=slist, start_date=lo_d, end_date=hi_d)
            td_sql = trade_date_sql_expr('timestamp_utc', bcols['timestamp_utc'])
            for sid, inst, val in self.connection.execute(f'SELECT {td_sql}::VARCHAR, instrument_id, CAST({identifier(execution_price_field)} AS DOUBLE) FROM main.market_bars_1d WHERE instrument_id IN (SELECT unnest(?)) AND {td_sql} IN (SELECT unnest(?)::DATE)', [slist, dlist]).fetchall():
                if sid in d_idx and inst in s_idx and val is not None:
                    raw_px[d_idx[sid], s_idx[inst]] = float(val)
            for sid, inst, p, hi, lo in self.connection.execute('SELECT CAST(trade_date AS DATE)::VARCHAR, instrument_id, CAST(paused AS BOOLEAN), CAST(high_limit AS DOUBLE), CAST(low_limit AS DOUBLE) FROM main.equity_daily_limits_and_halt WHERE instrument_id IN (SELECT unnest(?)) AND CAST(trade_date AS DATE) IN (SELECT unnest(?)::DATE)', [slist, dlist]).fetchall():
                if sid in d_idx and inst in s_idx:
                    di, si = d_idx[sid], s_idx[inst]
                    halted[di, si] = p is not False
                    if hi is not None: hi_lim[di, si] = float(hi)
                    if lo is not None: lo_lim[di, si] = float(lo)
            for sid, inst, flag in self.connection.execute('SELECT CAST(trade_date AS DATE)::VARCHAR, instrument_id, CAST(is_st AS BOOLEAN) FROM main.equity_st_status_1d WHERE instrument_id IN (SELECT unnest(?)) AND CAST(trade_date AS DATE) IN (SELECT unnest(?)::DATE)', [slist, dlist]).fetchall():
                if sid in d_idx and inst in s_idx and flag is True:
                    st_hist[d_idx[sid], s_idx[inst]] = True
        raw_valid, limits_ok = np.isfinite(raw_px) & (raw_px > 0.0), np.isfinite(hi_lim) & np.isfinite(lo_lim)
        valid = raw_valid & limits_ok
        hit_hi, hit_lo = np.zeros((t_len, n_len), dtype=bool), np.zeros((t_len, n_len), dtype=bool)
        np.greater_equal(raw_px, hi_lim, out=hit_hi, where=valid)
        np.less_equal(raw_px, lo_lim, out=hit_lo, where=valid)
        base_trade = valid & (~halted)
        buy_ok, sell_ok = base_trade & (~st_hist) & (~hit_hi), base_trade & (~hit_lo)
        return {'dates': dlist, 'stocks': slist, 'date_to_idx': d_idx, 'stock_to_idx': s_idx, 'buy_ok': buy_ok, 'sell_ok': sell_ok, 'both_ok': buy_ok & sell_ok, 'hold_ok': valid.copy(), 'non_st': ~st_hist, 'raw_px_valid': raw_valid, 'limits_ok': limits_ok, 'paused_known': ~halted | limits_ok, 'halted': halted, 'st_hist': st_hist, 'fallback_limits': {}}


__all__ = ['CnEquityMicrostructure']
