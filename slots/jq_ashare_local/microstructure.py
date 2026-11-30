"""A-share execution costs, trading status and sell eligibility."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from utils.bars.catalog import identifier, table_exists
from utils.price_adjustment import (
    ExecutionView,
    PriceScale,
    PriceScaleError,
    SignalView,
    require_price_scale,
    resolve_price_scale,
)
from utils.session_calendar import SessionCalendar
from utils.slots import ExecutionProfile

from .feed import PRICE_TABLES, table_columns
from .panel import TIMEZONE

_RAW_PRICE_FIELDS = ('open', 'high', 'low', 'close')


def _paused_flags(values: pd.Series) -> pd.Series:
    """Coerce boolean, numeric, or string-like paused flags without marking NaN halted."""
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False).astype(bool)
    numeric = pd.to_numeric(values, errors='coerce')
    halted = (numeric.notna() & numeric.ne(0)).fillna(False)
    if values.dtype == object or pd.api.types.is_string_dtype(values.dtype):
        text = values.where(numeric.isna() & values.notna()).astype(str).str.strip().str.lower()
        halted = halted | text.isin({'true', 't', 'yes', 'y'})
    return halted.astype(bool)


def _bar_key_timestamps(grid: pd.DataFrame) -> pd.Series | None:
    """Prefer bar_timestamp_utc over timestamp_utc when resolving bar identity without bar_frequency."""
    if 'bar_timestamp_utc' in grid and 'timestamp_utc' in grid:
        return pd.to_datetime(grid['bar_timestamp_utc'], utc=True).fillna(
            pd.to_datetime(grid['timestamp_utc'], utc=True)
        )
    if 'bar_timestamp_utc' in grid:
        return pd.to_datetime(grid['bar_timestamp_utc'], utc=True)
    if 'timestamp_utc' in grid:
        return pd.to_datetime(grid['timestamp_utc'], utc=True)
    return None


class AShareMicrostructure:
    def __init__(self, connection: duckdb.DuckDBPyConnection, calendar: SessionCalendar, *,
                 commission_bps: float | None = None, sell_tax_bps: float | None = None,
                 slippage_bps: float = 0.0,
                 benchmark_instrument: str | None = None) -> None:
        self.has_explicit_fees = commission_bps is not None or sell_tax_bps is not None
        self.connection = connection
        self.calendar = calendar
        self.execution_profile = ExecutionProfile(
            'close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session',
            allow_short=False,
            commission_bps=0.0 if commission_bps is None else commission_bps,
            sell_tax_bps=0.0 if sell_tax_bps is None else sell_tax_bps,
            slippage_bps=slippage_bps, benchmark_instrument=benchmark_instrument)

    @property
    def provider_kind(self) -> str:
        return 'jq_ashare_local'

    @property
    def supports_historical_revision(self) -> bool:
        return False

    @property
    def uses_factor_adjusted_pricing(self) -> bool:
        return True

    def _daily(self, table: str, fields: tuple[str, ...], instrument: str,
               days: list[str]) -> pd.DataFrame:
        if not table_exists(self.connection, table):
            return pd.DataFrame(columns=list(fields))
        present = table_columns(self.connection, table)
        selected = [field for field in fields if field in present]
        if not selected:
            return pd.DataFrame(columns=list(fields))
        columns = ', '.join(
            f"CAST({identifier(field)} AS {'BOOLEAN' if field in ('paused', 'is_st') else 'DOUBLE'}) "
            f"AS {identifier(field)}" for field in selected)

        rows = self.connection.execute(
            f'SELECT CAST(date AS DATE)::VARCHAR AS session_id, {columns} FROM {identifier(table)} '
            'WHERE stock_code=? AND CAST(date AS DATE) IN (SELECT unnest(?)::DATE)',
            [instrument, days]).fetchdf()
        return rows.set_index('session_id', verify_integrity=True).reindex(columns=list(fields))

    def _minute_price(self, timestamps: pd.Series, instrument: str, *, field: str = 'close') -> pd.Series:
        table = PRICE_TABLES['5min']
        if timestamps.isna().all() or not table_exists(self.connection, table):
            return pd.Series(float('nan'), index=timestamps.index)
        columns = table_columns(self.connection, table)
        if field not in columns:
            return pd.Series(float('nan'), index=timestamps.index)
        ts_utc = pd.to_datetime(timestamps, utc=True)
        labels = (ts_utc.dt.tz_convert(TIMEZONE).dt.tz_localize(None)
                  + pd.Timedelta(minutes=5))
        col = identifier(field)
        sql_type = 'BOOLEAN' if field in ('paused', 'is_st') else 'DOUBLE'
        date_expr = 'CAST(date AS TIMESTAMP)' if columns.get('date') == 'VARCHAR' else 'date'
        rows = self.connection.execute(
            f'SELECT CAST(date AS TIMESTAMP) AS date, CAST({col} AS {sql_type}) AS {col} '
            f'FROM {identifier(table)} WHERE stock_code=? AND {date_expr} IN (SELECT unnest(?)::TIMESTAMP)',
            [instrument, pd.DatetimeIndex(labels.dropna().drop_duplicates()).to_pydatetime().tolist()]).fetchdf()
        return labels.map(rows.set_index('date', verify_integrity=True)[field])

    def _fallback_raw_prices(
        self,
        grid: pd.DataFrame,
        *,
        instrument_id: str,
        days: list[str],
        prices: pd.DataFrame,
        price_adjusted: bool,
    ) -> pd.Series:
        has_field_col = 'execution_price_field' in grid
        if has_field_col:
            raw_fields = grid['execution_price_field']
            has_explicit_field = bool(raw_fields.notna().any() and raw_fields.fillna('').astype(str).ne('').any())
            fields = raw_fields.fillna('').astype(str).replace('', 'close')
        else:
            has_explicit_field = False
            fields = pd.Series('close', index=grid.index, dtype=object)

        invalid_fields = sorted(set(fields) - set(_RAW_PRICE_FIELDS))
        if invalid_fields:
            raise ValueError(f'Unsupported execution_price_field for raw fallback: {invalid_fields[0]!r}')

        if 'bar_frequency' in grid:
            freqs = grid['bar_frequency'].fillna('').astype(str)
            unique_freqs = set(freqs)
            unsupported = sorted(unique_freqs - {'1d', '5m', '5min'})
            if unsupported:
                raise ValueError(
                    f'Cannot unambiguously resolve raw execution price for frequency {unsupported[0]!r}; provide raw_close'
                )
            result = pd.Series(float('nan'), index=grid.index, dtype=float)
            for freq in unique_freqs:
                freq_mask = freqs.eq(freq)
                if freq == '1d':
                    for field in fields.loc[freq_mask].unique():
                        sub = freq_mask & fields.eq(field)
                        result.loc[sub] = grid.loc[sub, 'session_id'].map(prices[field])
                else:
                    if 'bar_timestamp_utc' not in grid:
                        raise ValueError('Cannot unambiguously resolve 5m raw execution price without bar_timestamp_utc')
                    bar_keys = pd.to_datetime(grid.loc[freq_mask, 'bar_timestamp_utc'], utc=True)
                    if price_adjusted:
                        valid_keys = self.calendar.bar_grid('5m', min(days), max(days)).timestamp_utc
                        if not bar_keys.isin(valid_keys).all():
                            raise ValueError('Off-grid 5m bar_timestamp_utc in raw execution price fallback')
                    for field in fields.loc[freq_mask].unique():
                        sub = freq_mask & fields.eq(field)
                        result.loc[sub] = self._minute_price(
                            pd.to_datetime(grid.loc[sub, 'bar_timestamp_utc'], utc=True), instrument_id, field=field
                        )
            return result

        key_ts = _bar_key_timestamps(grid)
        if key_ts is None:
            if price_adjusted and has_explicit_field and not fields.eq('close').all():
                raise ValueError(
                    'Ambiguous adjusted execution price fallback: supply raw_close or bar_frequency/bar_timestamp_utc'
                )
            return grid.session_id.map(prices.close)

        closes = self.calendar.bar_grid('1d', min(days), max(days)).set_index('session_id').timestamp_utc
        daily = key_ts.eq(grid.session_id.map(closes))
        if price_adjusted and has_explicit_field and not (daily & fields.eq('close')).all():
            raise ValueError(
                'Ambiguous adjusted execution price fallback: supply raw_close or bar_frequency/bar_timestamp_utc'
            )
        if price_adjusted and (~daily).any():
            valid_5m = self.calendar.bar_grid('5m', min(days), max(days)).timestamp_utc
            if not key_ts.loc[~daily].isin(valid_5m).all():
                raise ValueError(
                    'Ambiguous adjusted execution price timestamp; supply raw_close or bar_frequency/bar_timestamp_utc'
                )
        close = grid.session_id.map(prices.close).where(daily)
        minutes = self._minute_price(key_ts.where(~daily), instrument_id, field='close')
        return close.fillna(minutes)

    def is_st_on(self, session_id: str, instrument_id: str) -> bool:
        """Return True if ``historical_st_daily`` marks ``instrument_id`` as ST on ``session_id``."""
        st = self._daily('historical_st_daily', ('is_st',), instrument_id, [session_id]).is_st
        return bool(st.eq(True).any()) if not st.empty else False

    def tradability_mask(self, grid: pd.DataFrame | ExecutionView | SignalView, *, instrument_id: str,
                         exclude_st: bool = True) -> pd.Series:
        """Use optional side, observed close and entry_session_id for direction and T+1."""
        if isinstance(grid, SignalView):
            raise PriceScaleError(
                'SignalView cannot be passed to tradability_mask; limit checks require RAW ExecutionView'
            )
        if isinstance(grid, ExecutionView):
            explicit_scale: PriceScale | None = require_price_scale(grid, PriceScale.RAW)
            grid_frame = grid.frame
        else:
            if not isinstance(grid, pd.DataFrame):
                raise TypeError('tradability_mask grid must be a DataFrame or ExecutionView')
            grid_frame = grid
            explicit_scale = resolve_price_scale(grid_frame)

        if grid_frame.empty:
            return pd.Series(index=grid_frame.index, dtype=bool)
        days = list(grid_frame.session_id.unique())
        extra_daily = ()
        if (
            'bar_frequency' in grid_frame
            and 'execution_price_field' in grid_frame
            and grid_frame['bar_frequency'].eq('1d').any()
        ):
            req_fields = grid_frame['execution_price_field'].fillna('').astype(str).replace('', 'close')
            extra_daily = tuple(sorted((set(req_fields) & set(_RAW_PRICE_FIELDS)) - {'close'}))
        prices = self._daily(PRICE_TABLES['1d'], ('close', 'high_limit', 'low_limit', 'paused', *extra_daily),
                             instrument_id, days)
        paused = prices.paused
        for table in ('all_a_paused_daily', 'regime_all_a_paused_daily_v1'):
            flags = self._daily(table, ('paused',), instrument_id, days).paused
            if not flags.empty:
                paused = flags.combine_first(paused)
        st = self._daily('historical_st_daily', ('is_st',), instrument_id, days).is_st if exclude_st else pd.Series(dtype=object)

        halted = grid_frame.session_id.map(paused).eq(True).fillna(False)
        if 'paused' in grid_frame:
            halted = halted | _paused_flags(grid_frame['paused'])
        elif table_exists(self.connection, PRICE_TABLES['5min']):
            minute_mask: np.ndarray | None = None
            minute_ts: pd.Series | None = None
            if 'bar_frequency' in grid_frame:
                freqs = grid_frame['bar_frequency'].fillna('').astype(str)
                minute_mask = freqs.isin(('5m', '5min')).to_numpy(dtype=bool)
                if minute_mask.any():
                    ts_col = 'bar_timestamp_utc' if 'bar_timestamp_utc' in grid_frame else (
                        'timestamp_utc' if 'timestamp_utc' in grid_frame else None
                    )
                    if ts_col is not None:
                        minute_ts = grid_frame.loc[minute_mask, ts_col]
            else:
                key_ts = _bar_key_timestamps(grid_frame)
                if key_ts is not None:
                    closes = self.calendar.bar_grid('1d', min(days), max(days)).set_index('session_id').timestamp_utc
                    minute_mask = (~key_ts.eq(grid_frame.session_id.map(closes))).to_numpy(dtype=bool)
                    if minute_mask.any():
                        minute_ts = key_ts.loc[minute_mask]
            if minute_ts is not None and minute_mask is not None:
                minute_paused = self._minute_price(minute_ts, instrument_id, field='paused').eq(True).fillna(False)
                halted_arr = halted.to_numpy(dtype=bool).copy()
                halted_arr[minute_mask] |= minute_paused.to_numpy(dtype=bool)
                halted = pd.Series(halted_arr, index=grid_frame.index)
        special_treatment = grid_frame.session_id.map(st).eq(True).fillna(False) if exclude_st else False
        raw_col = 'raw_close' if 'raw_close' in grid_frame else (
            'execution_price' if 'execution_price' in grid_frame else None
        )
        is_explicit_raw = explicit_scale is PriceScale.RAW
        is_adjusted_scale = explicit_scale is not None and explicit_scale.is_adjusted
        observed_valid = pd.Series(True, index=grid_frame.index, dtype=bool)
        if 'close' in grid_frame:
            observed_close = pd.to_numeric(grid_frame.close, errors='coerce')
            observed_valid = (np.isfinite(observed_close) & observed_close.gt(0)).fillna(False)

        if raw_col is not None:
            close = grid_frame[raw_col]
        elif 'close' in grid_frame and is_explicit_raw:
            close = grid_frame.close
        else:
            # Never compare factor-adjusted or scale-unverified close against raw limits;
            # fall back strictly to DuckDB raw prices (or fail-closed when ambiguous).
            close = self._fallback_raw_prices(
                grid_frame,
                instrument_id=instrument_id,
                days=days,
                prices=prices,
                price_adjusted=is_adjusted_scale or ('close' in grid_frame),
            )
        close = pd.to_numeric(close, errors='coerce')
        valid_price = (np.isfinite(close) & close.gt(0)).fillna(False) & observed_valid
        mask = valid_price & ~(halted | special_treatment)
        if 'instrument_id' in grid_frame:
            mask &= grid_frame.instrument_id.eq(instrument_id)
        side = grid_frame.get('side', pd.Series('', index=grid_frame.index))
        if not side.isin(('', 'buy', 'sell')).all():
            raise ValueError("side must be 'buy' or 'sell'")
        if 'entry_session_id' in grid_frame:
            entry = grid_frame.entry_session_id
            mask &= side.eq('buy') | entry.isna() | entry.lt(grid_frame.session_id)
        mask &= side.eq('sell') | ~close.ge(grid_frame.session_id.map(prices.high_limit))
        mask &= side.eq('buy') | ~close.le(grid_frame.session_id.map(prices.low_limit))
        return mask.astype(bool)
