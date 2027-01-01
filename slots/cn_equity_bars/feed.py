"""Native A-share BarFeed joining ``market_bars_*`` with adjustment and limit/halt tables."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
import sys

import duckdb
import numpy as np
import pandas as pd

from utils.bars.catalog import identifier
from utils.bars.source import _bounds, _instrument_ids
from utils.pit import apply_pit_adjustment
from utils.price_adjustment import ExecutionView, PriceScale, SignalView, tag_price_scale
from utils.session_calendar import SessionCalendar
from utils.time_axis import Frequency

from .native_schema import (
    AUX_PRICE_COLS, BAR_KEYS, BAR_TABLES, MissingNativeFieldError, NATIVE_FACTOR_INVALID,
    NativeSchemaError, PROVIDER_KIND, TIMEZONE, assert_single_ref_date, assert_unique_join_keys,
    finite_ohlc_mask, halted_placeholder_mask, invalid_factor_mask, require_native_table,
    trade_date_sql_expr, utc_to_local_trade_date, validate_observed_factors,
)

_OUTPUT_FIELDS: tuple[str, ...] = ('open', 'high', 'low', 'close', 'volume', 'money', 'factor', 'pre_close', 'high_limit', 'low_limit', 'paused', 'is_complete')


def _finalize_weekly_completeness(frame: pd.DataFrame) -> pd.DataFrame:
    """Require source completeness AND finite OHLC on weekly bars."""
    base_complete = (
        frame['is_complete'].eq(True).to_numpy(dtype=bool, na_value=False)
        if 'is_complete' in frame.columns
        else np.ones(len(frame), dtype=bool)
    )
    frame['is_complete'] = base_complete & finite_ohlc_mask(frame).to_numpy(dtype=bool)
    return frame


def _empty_bars(cal: SessionCalendar) -> pd.DataFrame:
    df = pd.DataFrame({
        'instrument_id': pd.Series(dtype=object), 'timestamp_utc': pd.DatetimeIndex([], tz='UTC'),
        'session_id': pd.Series(dtype=object),
        **{f: pd.Series(dtype=bool if f == 'is_complete' else float) for f in _OUTPUT_FIELDS},
    })
    df.attrs.update(calendar_id=cal.calendar_id, calendar_hash=cal.calendar_hash)
    return df


class CnEquityBarFeed:
    """Read native ``market_bars_{1d,5min,15min,30min,60min,1w}`` without legacy tables."""

    provider_kind, supports_panel_fast_path, supports_prefix_pit_slice = PROVIDER_KIND, False, False

    @property
    def supports_raw_plus_dynamic_pit(self) -> bool:
        return self.adjustment == 'dynamic_pit' and self.frequency is not None and self.frequency.kind != 'week'

    def __init__(self, connection: duckdb.DuckDBPyConnection, calendar: SessionCalendar, *, adjustment: str = 'dynamic_pit', frequency: str | Frequency | None = None) -> None:
        if adjustment not in ('dynamic_pit', 'none'):
            raise ValueError(f'Unsupported adjustment policy for {PROVIDER_KIND}: {adjustment!r}')
        self.connection, self.calendar, self.adjustment = connection, calendar, adjustment
        self.frequency = self._parse_frequency(frequency) if frequency is not None else None

    @property
    def supports_historical_revision(self) -> bool:
        return self.adjustment == 'dynamic_pit'

    @property
    def uses_factor_adjusted_pricing(self) -> bool:
        return self.adjustment == 'dynamic_pit'

    @staticmethod
    def _parse_frequency(frequency: str | Frequency) -> Frequency:
        parsed = frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
        if parsed.canonical not in BAR_TABLES:
            raise ValueError(f'{PROVIDER_KIND} supports frequencies {sorted(BAR_TABLES)}, got {frequency!r}')
        return parsed

    def _query(self, ids: list[str], frequency: Frequency, start: pd.Timestamp, end: pd.Timestamp,
               *, split_week_daily: bool = False) -> pd.DataFrame:
        if start > end or not ids:
            return _empty_bars(self.calendar)
        assert_single_ref_date(self.connection)
        table = BAR_TABLES[frequency.canonical]
        bar_cols = require_native_table(self.connection, table, required_columns=('instrument_id', 'timestamp_utc', 'open', 'high', 'low', 'close', 'volume'))
        adj_cols = require_native_table(self.connection, 'equity_adjustment_factors_1d', required_columns=('instrument_id', 'trade_date', 'factor'))
        halt_cols = require_native_table(self.connection, 'equity_daily_limits_and_halt', required_columns=('instrument_id', 'trade_date', 'paused'))
        day_start, day_end = pd.Timestamp(utc_to_local_trade_date(start)), pd.Timestamp(utc_to_local_trade_date(end))
        grid = self.calendar.bar_grid(frequency, day_start, day_end)
        if grid.empty:
            return _empty_bars(self.calendar)
        td_expr = trade_date_sql_expr('b.timestamp_utc', bar_cols['timestamp_utc'])
        money_sql = 'CAST(b.money AS DOUBLE)' if 'money' in bar_cols else 'CAST(NULL AS DOUBLE)'
        comp_sql = 'CAST(b.is_complete AS BOOLEAN)' if 'is_complete' in bar_cols else 'CAST(TRUE AS BOOLEAN)'
        coarse, ts_map = frequency.kind in ('session', 'week'), {}
        if coarse:
            is_week = frequency.kind == 'week'
            for sid_raw, anchor in zip(grid['session_id'], grid['timestamp_utc']):
                sid = sys.intern(str(sid_raw))
                start_ts = (self.calendar._week_on(sid, 'ETH')[0].segments[0][0] if is_week
                            else self.calendar.session_on(sid).segments[0][0])
                ts_map[start_ts] = ts_map[anchor] = (sid, anchor)
            if is_week:
                where_b, params = 'b.timestamp_utc BETWEEN ? AND ?', [ids, min(ts_map).to_pydatetime(), max(ts_map).to_pydatetime()]
            else:
                utc_lo_ts = pd.Timestamp(day_start, tz=TIMEZONE).tz_convert('UTC')
                utc_hi_ts = (pd.Timestamp(day_end, tz=TIMEZONE) + pd.Timedelta(days=1)).tz_convert('UTC')
                ts_tz = 'WITH TIME ZONE' in bar_cols['timestamp_utc'].upper() or 'TIMESTAMPTZ' in bar_cols['timestamp_utc'].upper()
                utc_lo = (utc_lo_ts if ts_tz else utc_lo_ts.tz_localize(None)).to_pydatetime()
                utc_hi = (utc_hi_ts if ts_tz else utc_hi_ts.tz_localize(None)).to_pydatetime()
                where_b = f'b.timestamp_utc >= ? AND b.timestamp_utc < ? AND {td_expr} BETWEEN ? AND ?'
                params = [ids, utc_lo, utc_hi, day_start.date(), day_end.date()]
        else:
            where_b, params = 'b.timestamp_utc BETWEEN ? AND ?', [ids, start.to_pydatetime(), end.to_pydatetime()]
        # Never read b.factor (100% NULL in 20y DB); join equity_adjustment_factors_1d below.
        raw = self.connection.execute(f'SELECT b.instrument_id, b.timestamp_utc, CAST(b.open AS DOUBLE) AS open, CAST(b.high AS DOUBLE) AS high, CAST(b.low AS DOUBLE) AS low, CAST(b.close AS DOUBLE) AS close, CAST(b.volume AS DOUBLE) AS volume, {money_sql} AS money, {comp_sql} AS is_complete FROM main.{identifier(table)} b WHERE b.instrument_id IN (SELECT unnest(?)) AND {where_b} ORDER BY b.instrument_id, b.timestamp_utc', params).fetchdf()
        if raw.empty:
            return _empty_bars(self.calendar)
        uniq_inst = pd.unique(raw['instrument_id'])
        inst_intern = {s: sys.intern(s) for s in uniq_inst if isinstance(s, str)}
        if len(inst_intern) == len(uniq_inst) and raw['instrument_id'].dtype == object:
            raw['instrument_id'] = raw['instrument_id'].map(inst_intern)
        if raw['timestamp_utc'].dtype != 'datetime64[ns, UTC]':
            raw['timestamp_utc'] = pd.to_datetime(raw['timestamp_utc'], utc=True).dt.as_unit('ns')
        if coarse:
            mapped = raw['timestamp_utc'].map(ts_map)
            if mapped.isna().any():
                raise ValueError(f'{table} contains off-grid or non-calendar {frequency.canonical} timestamps')
            raw['session_id'] = [m[0] for m in mapped]
            raw['timestamp_utc'] = pd.DatetimeIndex([m[1] for m in mapped], tz='UTC').as_unit('ns')
        else:
            grid = grid.copy(deep=False)
            grid['session_id'] = [sys.intern(str(s)) for s in grid['session_id']]
            raw = raw.merge(grid, how='left', on='timestamp_utc', validate='many_to_one')
            if raw['session_id'].isna().any():
                raise ValueError(f'{table} contains off-grid intraday timestamps')
        if raw[list(BAR_KEYS)].isna().any().any() or raw.duplicated(list(BAR_KEYS)).any():
            raise ValueError(f'{table} contains off-grid or duplicate price rows')
        in_range = raw['timestamp_utc'].between(start, end)
        if not in_range.all():
            raw = raw.loc[in_range].reset_index(drop=True)
            if raw.empty:
                return _empty_bars(self.calendar)
        join_lo, join_hi = date.fromisoformat(raw['session_id'].min()), date.fromisoformat(raw['session_id'].max())
        for tbl in ('equity_adjustment_factors_1d', 'equity_daily_limits_and_halt'):
            assert_unique_join_keys(self.connection, tbl, instruments=ids, start_date=join_lo, end_date=join_hi)
        obs_ids = sorted(inst_intern) if inst_intern else ids
        adj_td = 'trade_date' if adj_cols['trade_date'].upper() == 'DATE' else 'CAST(trade_date AS DATE)'
        halt_td = 'l.trade_date' if halt_cols['trade_date'].upper() == 'DATE' else 'CAST(l.trade_date AS DATE)'
        opt = lambda c: f'CAST(l.{c} AS DOUBLE) AS {c}' if c in halt_cols else f'CAST(NULL AS DOUBLE) AS {c}'
        adj = self.connection.execute(f"SELECT instrument_id, strftime({adj_td}, '%Y-%m-%d') AS session_id, CAST(factor AS DOUBLE) AS factor FROM main.equity_adjustment_factors_1d WHERE instrument_id IN (SELECT unnest(?)) AND {adj_td} BETWEEN ? AND ?", [obs_ids, join_lo, join_hi]).fetchdf()
        halt = self.connection.execute(f"SELECT l.instrument_id, strftime({halt_td}, '%Y-%m-%d') AS session_id, {opt('pre_close')}, {opt('high_limit')}, {opt('low_limit')}, CAST(l.paused AS DOUBLE) AS paused FROM main.equity_daily_limits_and_halt l WHERE l.instrument_id IN (SELECT unnest(?)) AND {halt_td} BETWEEN ? AND ?", [obs_ids, join_lo, join_hi]).fetchdf()
        daily_meta = adj.merge(halt, on=['instrument_id', 'session_id'], how='outer',
                               validate='one_to_one', indicator=split_week_daily)
        result = raw.merge(daily_meta, on=['instrument_id', 'session_id'], how='left', validate='many_to_one')
        if split_week_daily:
            # A halt may have pre_close but no factor record. Explicit invalid factors still fail.
            unmatched = result.loc[result['_merge'].eq('right_only') & result['paused'].eq(1)]
            if not unmatched.empty:
                empty = halted_placeholder_mask(unmatched, allow_zero_volume=True)
                result = result.drop(index=unmatched.index[empty])
        result = result[[*BAR_KEYS, *_OUTPUT_FIELDS]]
        result['is_complete'] = result['is_complete'].eq(True).to_numpy(dtype=bool, na_value=False)
        weekly_placeholder: pd.Series | None = None
        if frequency.kind == 'week':
            candidate = halted_placeholder_mask(result, allow_zero_volume=True)
            if candidate.any():
                cand_ids = sorted(result.loc[candidate, 'instrument_id'].astype(str).unique().tolist())
                _, _, full_halts = self._weekly_halt_context(result.loc[candidate], cand_ids)
                keys = pd.MultiIndex.from_frame(result[['instrument_id', 'session_id']])
                weekly_placeholder = candidate & pd.Series(keys.isin(full_halts), index=result.index, dtype=bool)
            else:
                weekly_placeholder = pd.Series(False, index=result.index, dtype=bool)
        allow_halted = frequency.canonical == '5min' or (weekly_placeholder is not None and bool(weekly_placeholder.any()))
        validate_observed_factors(
            result,
            allow_halted_placeholders=allow_halted,
            halted_placeholder_rows=weekly_placeholder,
        )
        if frequency.canonical == '5min':
            placeholder = halted_placeholder_mask(result)
            if placeholder.any():
                result = result.loc[~placeholder].reset_index(drop=True)
        elif frequency.kind == 'week':
            if weekly_placeholder is not None and weekly_placeholder.any():
                result.loc[weekly_placeholder, ['volume', 'money']] = 0.0
                result.loc[weekly_placeholder, 'paused'] = 1.0
                result.loc[weekly_placeholder, 'is_complete'] = False
                no_factor = weekly_placeholder & invalid_factor_mask(result['factor'])
                if no_factor.any():
                    result.loc[no_factor, list(AUX_PRICE_COLS)] = np.nan
            _finalize_weekly_completeness(result)
        result.attrs.update(sources=[table, 'equity_adjustment_factors_1d', 'equity_daily_limits_and_halt'], calendar_id=self.calendar.calendar_id, calendar_hash=self.calendar.calendar_hash)
        return result

    def _weekly_halt_context(
        self, frame: pd.DataFrame, ids: list[str]
    ) -> tuple[dict[str, list[str]], set[tuple[str, str]], set[tuple[str, str]]]:
        """Resolve per-week open sessions, paused sessions, and confirmed full-week halts."""
        week_days = {
            sid: [s.session_date for s in self.calendar._week_on(sid, 'ETH')]
            for sid in frame['session_id'].unique()
        }
        all_days = [date.fromisoformat(d) for days in week_days.values() for d in days]
        if not all_days or not ids:
            return week_days, set(), set()
        lo, hi = min(all_days), max(all_days)
        assert_unique_join_keys(self.connection, 'equity_daily_limits_and_halt', instruments=ids, start_date=lo, end_date=hi)
        halted_days = set(self.connection.execute(
            'SELECT instrument_id, CAST(trade_date AS DATE)::VARCHAR FROM main.equity_daily_limits_and_halt '
            'WHERE instrument_id IN (SELECT unnest(?)) AND CAST(trade_date AS DATE) BETWEEN ? AND ? '
            'AND CAST(paused AS BOOLEAN)', [ids, lo, hi],
        ).fetchall())
        # A full halt requires confirmation on the anchor and every other open session.
        full_halts = {
            (inst, sid) for inst, sid in halted_days
            if sid in week_days and all((inst, d) in halted_days for d in week_days[sid])
        }
        return week_days, halted_days, full_halts

    def _adjust_weekly(self, raw: pd.DataFrame, ids: list[str], as_of: pd.Timestamp) -> pd.DataFrame:
        week_days, halted_days, full_halts = self._weekly_halt_context(raw, ids)
        day_to_week = {pd.Timestamp(d).date(): sid for sid, days in week_days.items() for d in days}
        if not day_to_week:
            return _finalize_weekly_completeness(self._adjust_pit_frame(raw))
        lo, hi = min(day_to_week), max(day_to_week)
        assert_unique_join_keys(self.connection, 'equity_adjustment_factors_1d', instruments=ids, start_date=lo, end_date=hi)
        wk_adj = self.connection.execute('SELECT instrument_id, CAST(trade_date AS DATE) AS td, CAST(factor AS DOUBLE) AS factor FROM main.equity_adjustment_factors_1d WHERE instrument_id IN (SELECT unnest(?)) AND CAST(trade_date AS DATE) BETWEEN ? AND ?', [ids, lo, hi]).fetchdf()
        wk_adj['week_sid'] = pd.to_datetime(wk_adj['td']).dt.date.map(day_to_week)
        wk_adj = wk_adj.dropna(subset=['week_sid'])
        split_pairs = {k for k, g in wk_adj.groupby(['instrument_id', 'week_sid']) if g['factor'].nunique(dropna=False) > 1}
        active_split_pairs = split_pairs - full_halts
        if not active_split_pairs and not full_halts:
            return _finalize_weekly_completeness(self._adjust_pit_frame(raw))
        out = raw.copy()
        if 'is_complete' in out.columns:
            out['is_complete'] = out['is_complete'].eq(True).to_numpy(dtype=bool, na_value=False)
        else:
            out['is_complete'] = True
        keys = pd.MultiIndex.from_frame(out[['instrument_id', 'session_id']])
        out['_full_week_halt'] = keys.isin(full_halts)
        halted = out['_full_week_halt']
        # Synthetic zeros would count as observations and require a PIT factor.
        out.loc[halted, ['open', 'high', 'low', 'close', 'volume', 'money']] = np.nan
        out.loc[halted, 'paused'] = 1.0
        out.loc[halted, 'is_complete'] = False
        if active_split_pairs:
            active_split_mask = keys.isin(active_split_pairs)
            if invalid_factor_mask(out.loc[active_split_mask, 'factor']).any():
                raise NativeSchemaError(NATIVE_FACTOR_INVALID, 'Weekly split reaggregation requires valid positive anchor factor')
            split_ids = sorted({inst for inst, _ in active_split_pairs})
            wk_open_utc = min(
                self.calendar.session_on(week_days[sid][0]).segments[0][0]
                for _, sid in active_split_pairs
                if week_days.get(sid)
            )
            daily = self._query(split_ids, Frequency.parse('1d'), wk_open_utc, as_of, split_week_daily=True)
            for idx, row in out.loc[active_split_mask].iterrows():
                key = (row['instrument_id'], row['session_id'])
                # Confirmed halts cover the calendar but contribute no daily observations.
                expected = [d for d in week_days[key[1]] if (key[0], d) not in halted_days]
                sub = daily.loc[(daily['instrument_id'] == key[0]) & (daily['session_id'].isin(expected))].sort_values('timestamp_utc')
                observed = set(sub['session_id'])
                missing = [d for d in expected if d not in observed]
                if missing:
                    raise MissingNativeFieldError('1d', table='market_bars_1d', reason=f'missing_daily_bars_for_intraweek_split:{key[0]}:{key[1]}:{",".join(missing)}')
                ratio = sub['factor'].to_numpy(dtype=float) / float(row['factor'])
                out.loc[idx, 'open'] = float(sub['open'].iloc[0] * ratio[0])
                out.loc[idx, 'high'] = float((sub['high'].to_numpy(dtype=float) * ratio).max())
                out.loc[idx, 'low'] = float((sub['low'].to_numpy(dtype=float) * ratio).min())
                out.loc[idx, 'close'] = float(sub['close'].iloc[-1] * ratio[-1])
                out.loc[idx, 'volume'] = float((sub['volume'].to_numpy(dtype=float) / ratio).sum())
                out.loc[idx, 'money'] = float(sub['money'].sum()) if sub['money'].notna().any() else np.nan
                row_complete = pd.notna(row['is_complete']) and bool(row['is_complete'])
                out.loc[idx, 'is_complete'] = bool(
                    row_complete and finite_ohlc_mask(sub).all() and sub['is_complete'].eq(True).all()
                )
        adjusted = self._adjust_pit_frame(
            out,
            allow_halted_placeholders=bool(halted.any()),
            halted_placeholder_rows=halted,
        )
        full_halt_out = adjusted.pop('_full_week_halt').astype(bool)
        adjusted.loc[full_halt_out, ['volume', 'money']] = 0.0
        adjusted = _finalize_weekly_completeness(adjusted)
        adjusted.loc[full_halt_out, 'is_complete'] = False
        return adjusted

    def read_execution_bars(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
        ids, (start, end) = _instrument_ids(instruments), _bounds(start_utc, end_utc)
        if start is None or end is None:
            raise ValueError('start_utc and end_utc are required')
        bars = self._query(ids, self._parse_frequency(frequency), start, end)
        tag_price_scale(bars, PriceScale.RAW)
        return bars

    def read_execution_view(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime) -> ExecutionView:
        return ExecutionView(self.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc), PriceScale.RAW)

    def read_raw_signal_bars(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime, as_of_utc: datetime) -> pd.DataFrame:
        ids, (start, end), (as_of, _) = _instrument_ids(instruments), _bounds(start_utc, end_utc), _bounds(as_of_utc, None)
        if start is None or end is None or as_of is None:
            raise ValueError('start_utc, end_utc and as_of_utc are required')
        parsed = self._parse_frequency(frequency)
        latest = as_of if parsed.kind in ('session', 'week') else as_of - parsed.duration
        raw = self._query(ids, parsed, start, min(end, latest))
        tag_price_scale(raw, PriceScale.RAW)
        return raw

    @staticmethod
    def _adjust_pit_frame(
        frame: pd.DataFrame,
        *,
        allow_halted_placeholders: bool = False,
        halted_placeholder_rows: pd.Series | None = None,
    ) -> pd.DataFrame:
        work = frame.copy()
        work.attrs = {}
        if allow_halted_placeholders and 'factor' in work.columns:
            if halted_placeholder_rows is None:
                placeholder_mask = halted_placeholder_mask(work)
            else:
                placeholder_mask = (
                    halted_placeholder_rows.reindex(work.index, fill_value=False).astype(bool)
                    & halted_placeholder_mask(work, allow_zero_volume=True)
                )
            mask = placeholder_mask & invalid_factor_mask(work['factor'])
            if mask.any():
                limit_cols = [c for c in AUX_PRICE_COLS if c in work.columns]
                if limit_cols:
                    work.loc[mask, limit_cols] = np.nan
        return apply_pit_adjustment(
            work.rename(columns={'instrument_id': 'code', 'timestamp_utc': 'date'}, copy=False)
        ).rename(columns={'code': 'instrument_id', 'date': 'timestamp_utc'}, copy=False)

    def _is_frequency_bars(self, bars: pd.DataFrame, saved_attrs: dict[str, object], canonical: str, *, require_all: bool = True) -> bool:
        if 'frequency' in bars.columns:
            matched = bars['frequency'].eq(canonical)
            return bool(matched.all() if require_all else matched.any())
        sources = saved_attrs.get('sources')
        if isinstance(sources, (list, tuple)) and sources:
            return sources[0] == BAR_TABLES[canonical]
        return self.frequency is not None and self.frequency.canonical == canonical

    def adjust_signal_bars(self, bars: pd.DataFrame, *, as_of_utc: datetime | pd.Timestamp | None = None, instruments: Sequence[str] | None = None) -> pd.DataFrame:
        scale = PriceScale.RAW if self.adjustment == 'none' else PriceScale.BACKWARD_PIT
        saved = dict(bars.attrs)
        if bars.empty or self.adjustment == 'none':
            out = bars.copy()
        else:
            work = bars
            if self._is_frequency_bars(work, saved, '1w', require_all=False):
                ids = _instrument_ids(instruments) if instruments else sorted(work['instrument_id'].astype(str).unique().tolist())
                latest = pd.Timestamp(as_of_utc).tz_convert('UTC') if as_of_utc is not None else pd.to_datetime(work['timestamp_utc'], utc=True).max()
                out = self._adjust_weekly(work, ids, latest)
            else:
                out = self._adjust_pit_frame(work, allow_halted_placeholders=self._is_frequency_bars(work, saved, '5min'))
        out.attrs = {**saved, **({'pit_as_of': as_of_utc} if as_of_utc is not None else {})}
        tag_price_scale(out, scale)
        return out

    def read_signal_bars(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime, as_of_utc: datetime) -> pd.DataFrame:
        ids, (start, end), (as_of, _) = _instrument_ids(instruments), _bounds(start_utc, end_utc), _bounds(as_of_utc, None)
        if start is None or end is None or as_of is None:
            raise ValueError('start_utc, end_utc and as_of_utc are required')
        parsed = self._parse_frequency(frequency)
        latest = as_of if parsed.kind in ('session', 'week') else as_of - parsed.duration
        raw = self._query(ids, parsed, start, latest)
        scale = PriceScale.RAW if self.adjustment == 'none' else PriceScale.BACKWARD_PIT
        if raw.empty or self.adjustment == 'none':
            result = raw.loc[raw['timestamp_utc'].le(end)].reset_index(drop=True)
        else:
            if parsed.kind == 'week':
                adjusted = self._adjust_weekly(raw, ids, latest)
            else:
                adjusted = self._adjust_pit_frame(raw, allow_halted_placeholders=parsed.canonical == '5min')
            result = adjusted.loc[adjusted['timestamp_utc'].le(end)].reset_index(drop=True)
        result.attrs.update(sources=raw.attrs.get('sources', []), calendar_id=self.calendar.calendar_id, calendar_hash=self.calendar.calendar_hash)
        tag_price_scale(result, scale)
        return result

    def read_signal_view(self, instruments: Sequence[str], frequency: str | Frequency, *, start_utc: datetime, end_utc: datetime, as_of_utc: datetime) -> SignalView:
        scale = PriceScale.RAW if self.adjustment == 'none' else PriceScale.BACKWARD_PIT
        return SignalView(self.read_signal_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc), scale)
