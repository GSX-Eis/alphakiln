"""Replay explicit Slot factors over session-effective pool memberships."""
import copy
from typing import Callable

import numpy as np
import pandas as pd

from utils.data_store import trusted_framework_db_read
from utils.session_calendar import pin_overrides_cache, resolve_calendar_identity
from utils.slots.contracts import ReplayPrefetchMode, resolve_replay_prefetch_mode


_BAR_KEYS = ['timestamp_utc', 'instrument_id']
_AVAILABLE = 'signal_available_at'


def utc_ns(series: pd.Series) -> np.ndarray:
    """Convert a datetime-like Series to int64 UTC nanoseconds."""
    utc = series.astype('datetime64[ns, UTC]') if isinstance(series.dtype, pd.DatetimeTZDtype) else pd.to_datetime(series, utc=True).dt.as_unit('ns')
    return utc.astype('int64').to_numpy()


@pin_overrides_cache()
@trusted_framework_db_read()
def slot_clock(self, bucket_strategy: Callable) -> pd.DataFrame:
    """Expected Bar keys with their completion times on the selected session clock."""
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    slot, frequency, view = self.slot, self._frequency_route.frequency, self.session_view
    provider_metadata = getattr(slot.universe, 'instrument_metadata', None)
    records = (provider_metadata(self.all_stocks).set_index('instrument_id', drop=False).to_dict('index')
               if provider_metadata is not None and self.all_stocks else {})
    has_for_instrument = hasattr(slot.calendar, 'for_instrument')
    base_grids: dict[tuple, pd.DataFrame] = {}
    frames, cal_cache = [], {}
    default_cal = (slot.calendar, resolve_calendar_identity(slot.calendar, cal_cache)) if self.all_stocks and (not records or not has_for_instrument) else None
    for instrument in dict.fromkeys(self.all_stocks):
        rec = records.get(instrument)
        cal, (clock, cal_key, _) = (
            (c := slot.calendar.for_instrument(rec), resolve_calendar_identity(c, cal_cache))
            if rec is not None and has_for_instrument
            else default_cal if default_cal is not None else (slot.calendar, resolve_calendar_identity(slot.calendar, cal_cache))
        )
        strategy = bucket_strategy(slot.bar_feed, frequency, instrument)
        grid = base_grids.get((cal_key, strategy))
        if grid is None:
            grid = cal.bar_grid(frequency, self.start_date, self.end_date, view=view, bucket_strategy=strategy)
            if _AVAILABLE not in grid:
                schedule = (BarSchedule(clock, frequency, view=view, bucket_strategy=strategy)
                            if isinstance(clock, SessionCalendar) and not grid.empty else None)
                ends = ([schedule.available_at(ts) for ts in grid.timestamp_utc] if schedule is not None
                        else [_protocol_bar_end(cal, frequency, view, strategy, ts) for ts in grid.timestamp_utc])
                grid = grid.assign(**{_AVAILABLE: pd.DatetimeIndex(ends, tz='UTC').as_unit('ns')})
            norm = {c: pd.to_datetime(grid[c], utc=True).dt.as_unit('ns') for c in ('timestamp_utc', _AVAILABLE) if grid[c].dtype != 'datetime64[ns, UTC]'}
            if norm: grid = grid.assign(**norm)
            base_grids[(cal_key, strategy)] = grid
        frames.append(grid.assign(instrument_id=instrument))
    if not frames:
        return pd.DataFrame({'timestamp_utc': pd.DatetimeIndex([], tz='UTC'), _AVAILABLE: pd.DatetimeIndex([], tz='UTC'), 'session_id': pd.Series(dtype=str), 'instrument_id': pd.Series(dtype=str)})
    return pd.concat(frames, ignore_index=True).sort_values(['instrument_id', 'timestamp_utc'])


def _protocol_bar_end(calendar, frequency, view, strategy, ts):
    """Find the completion boundary from CalendarSlot session segments."""
    session = calendar.session_at(ts, view, frequency=frequency)
    if frequency.kind != 'intraday':
        return session.segments[-1][1]
    remaining = frequency.duration
    for start, end in session.segments:
        left = max(start, ts)
        if left >= end:
            continue
        if strategy != 'session_clock' or remaining <= end - left:
            return min(left + remaining, end)
        remaining -= end - left
    return session.segments[-1][1]


def replay_slot_pools(self, calculate: Callable, to_panel: Callable,
                      window_bars: int, warmup_calendar_days: int, use_last_available: bool,
                      combine_duplicate_dates: bool, rebalance_only: bool) -> pd.DataFrame:
    pools = self._get_stock_pool_intervals()
    if not self.use_dynamic_pool or not pools:
        return self.get_factor_values(force_recalculate=True)

    start = pd.Timestamp(getattr(self, '_factor_start_date', self.start_date)).normalize()
    end = pd.Timestamp(getattr(self, '_factor_end_date', self.end_date)).normalize()
    original_start, original_stocks = self.start_date, self.all_stocks
    outputs = []
    try:
        self.use_dynamic_pool = False
        if warmup_calendar_days > 0:
            self.start_date = (pd.Timestamp(original_start) - pd.Timedelta(days=warmup_calendar_days)).strftime('%Y-%m-%d')
        for pool_start, pool_end, stocks in pools:
            if not stocks or pool_start > pd.Timestamp(self.end_date):
                continue
            if rebalance_only and pool_start <= start:
                continue
            first_day = max(pool_start, start)
            limit = end + pd.Timedelta(days=1) if pool_end is None else min(pool_end, end + pd.Timedelta(days=1))
            if not rebalance_only and first_day >= limit:
                continue
            self.all_stocks = list(dict.fromkeys(stocks))
            clock = self._slot_clock()
            session_days = pd.to_datetime(clock.session_id)
            prior = clock.loc[session_days.lt(first_day), 'timestamp_utc'].drop_duplicates().sort_values()
            if len(prior) < window_bars:
                continue
            window = clock.loc[clock.timestamp_utc.ge(prior.iloc[-window_bars])
                               & session_days.lt(first_day if rebalance_only else limit)]
            target_days = pd.to_datetime(window.session_id)
            if rebalance_only:
                in_range = target_days.between(start, end)
                targets = window.loc[in_range if use_last_available else
                                     in_range & window.timestamp_utc.eq(prior.iloc[-1])]
            else:
                targets = window.loc[target_days.ge(first_day)]

            values = calculate(self, window, targets=targets, force_recalculate=True)
            keyed = targets.merge(values, on=['timestamp_utc', 'instrument_id'], validate='one_to_one')
            if keyed.empty:
                continue
            panel = to_panel(self, keyed).replace([np.inf, -np.inf], np.nan).dropna(how='all')
            outputs.append(panel.tail(1) if rebalance_only else panel)
    finally:
        self.start_date, self.all_stocks = original_start, original_stocks
        self.use_dynamic_pool = True

    if not outputs: return pd.DataFrame()
    result = pd.concat(outputs)
    return result.groupby(level=0, sort=True).first() if combine_duplicate_dates else result.loc[~result.index.duplicated(keep='last')].sort_index()


@pin_overrides_cache()
@trusted_framework_db_read()
def read_slot_bars_batched(
    self, *, execution: bool, expected, as_of, bucket_strategy_fn: Callable,
    metadata_for_fn: Callable, raw_coverage_attrs_fn: Callable, adjust_signal: bool = True,
):
    """Read requested slot bars in batched parameter groups and align to the session clock."""
    from utils.contracts.bar_contracts import BAR_COLUMNS, PRICE_COLUMNS, validate_bar_frame
    from utils.price_adjustment import adjust_signal_grid_prices, collect_adjustment_attrs

    active = getattr(self, '_slot_input_window', None)
    if expected is None and active is not None:
        expected, as_of = active
    slot, frequency, view = self.slot, self._frequency_route.frequency, self.session_view
    provider_metadata = getattr(slot.universe, 'instrument_metadata', None)
    records = (provider_metadata(self.all_stocks).set_index('instrument_id', drop=False).to_dict('index')
               if provider_metadata is not None and self.all_stocks else {})
    grids, calendars, metadata = [], {}, []
    coverage = {'raw_coverage_by_instrument': {}, 'raw_coverage_by_key': {}}
    instruments = (list(dict.fromkeys(self.all_stocks)) if expected is None
                   else list(expected.instrument_id.unique()))
    expected_by_inst = {inst: grp[['timestamp_utc', 'session_id']] for inst, grp in expected.groupby('instrument_id', sort=False)} if expected is not None and not expected.empty else {}
    grid_cache, batch_groups, order_idx = {}, {}, 0
    cal_cache, cutoff_cache = {}, {}
    default_cal = (slot.calendar, *resolve_calendar_identity(slot.calendar, cal_cache)[1:]) if instruments and not records else None
    for instrument in instruments:
        record = records.get(instrument)
        if record is not None:
            calendar = slot.calendar.for_instrument(record)
            _, cal_key, _ = resolve_calendar_identity(calendar, cal_cache)
        else:
            calendar, cal_key, _ = default_cal if default_cal is not None else (slot.calendar, *resolve_calendar_identity(slot.calendar, cal_cache)[1:])
        calendars[instrument] = calendar
        strategy = bucket_strategy_fn(slot.bar_feed, frequency, instrument)
        if expected is None:
            scheduled = grid_cache.get((cal_key, view, strategy))
            if scheduled is None:
                scheduled = grid_cache[(cal_key, view, strategy)] = calendar.bar_grid(frequency, self.start_date, self.end_date, view=view, bucket_strategy=strategy)
        else: scheduled = expected_by_inst[instrument]
        if expected is None and view == 'RTH' and record is not None:
            bounds_grid = grid_cache.get((cal_key, 'ETH_BOUNDS', strategy))
            if bounds_grid is None:
                bounds_grid = grid_cache[(cal_key, 'ETH_BOUNDS', strategy)] = calendar.bar_grid(frequency, self.start_date, self.end_date, bucket_strategy=strategy)
        else: bounds_grid = scheduled
        grid = scheduled.assign(instrument_id=instrument); grids.append(grid)
        if bounds_grid.empty:
            if record is not None: metadata.append(record)
            continue
        start, end = bounds_grid.timestamp_utc.iloc[[0, -1]]
        cutoff = as_of
        if cutoff is None:
            session_view = 'ETH' if record is not None else view
            cutoff = cutoff_cache.get((id(calendar), end, session_view))
            if cutoff is None:
                cutoff = cutoff_cache[(id(calendar), end, session_view)] = max(end, calendar.session_at(end, session_view, frequency=frequency).segments[-1][1])
        metadata.append(record if record is not None else metadata_for_fn(slot, instrument, calendar, cutoff))
        batch_groups.setdefault((cal_key, start, end, cutoff, strategy), []).append((order_idx, instrument, grid, record))
        order_idx += 1

    _COV_KEYS = ('raw_coverage_by_instrument', 'raw_coverage_by_key', 'raw_coverage_start_utc', 'raw_coverage_end_utc')
    slice_probe = getattr(self, '_slot_slice_probe', None)
    ordered_parts = [None] * order_idx
    for (_, start, end, cutoff, _), items in batch_groups.items():
        batch_instruments = [inst for _, inst, _, _ in items]
        if execution: batch_part = slot.bar_feed.read_execution_bars(batch_instruments, frequency, start_utc=start, end_utc=end)
        elif not adjust_signal and hasattr(slot.bar_feed, 'read_raw_signal_bars'): batch_part = slot.bar_feed.read_raw_signal_bars(batch_instruments, frequency, start_utc=start, end_utc=end, as_of_utc=cutoff)
        else: batch_part = slot.bar_feed.read_signal_bars(batch_instruments, frequency, start_utc=start, end_utc=end, as_of_utc=cutoff)
        if (slice_probe is not None and any(k in batch_part.attrs for k in _COV_KEYS)
                and not _coverage_attrs_match_rows(batch_part, frequency.canonical, require_all=False)):
            slice_probe['non_reconstructible_coverage'] = True
        for name, value in [('frequency', frequency.canonical), ('source', slot.slot_id),
                            ('data_version', self.data_version or 'unversioned')]:
            if name not in batch_part:
                batch_part = batch_part.assign(**{name: value})
        batch_set = set(batch_instruments)
        if not batch_part.empty and not batch_part.instrument_id.isin(batch_set).all():
            raise ValueError('MarketSlot returned bars for an unrequested instrument')
        by_inst = ({inst: grp for inst, grp in batch_part.groupby('instrument_id', sort=False)}
                   if not batch_part.empty else {})
        empty_template = batch_part.iloc[:0]
        for idx, instrument, grid, record in items:
            part = by_inst.get(instrument, empty_template)
            if not part.empty:
                raw_start, raw_end = part.timestamp_utc.min(), part.timestamp_utc.max()
                coverage['raw_coverage_by_instrument'][instrument] = (raw_start, raw_end)
                coverage['raw_coverage_by_key'][(instrument, frequency.canonical)] = (raw_start, raw_end)
            if view == 'RTH' and record is None:
                filtered = part.loc[part.timestamp_utc.isin(grid.timestamp_utc)]
                if slice_probe is not None and len(filtered) < len(part):
                    slice_probe['non_reconstructible_coverage'] = True
                part = filtered
            part = part.assign(timestamp_utc=part.timestamp_utc.astype('datetime64[ns, UTC]'))
            part.attrs = dict(batch_part.attrs)
            ordered_parts[idx] = part
        for name in coverage: coverage[name].update(batch_part.attrs.get(name, {}))
    parts = ordered_parts
    bars = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=BAR_COLUMNS).astype({'timestamp_utc': 'datetime64[ns, UTC]', **dict.fromkeys((*PRICE_COLUMNS, 'volume'), float)})
    bars = validate_bar_frame(bars)
    if not bars.frequency.eq(frequency.canonical).all(): raise ValueError('market Bars do not match the requested frequency')
    if not execution and self.data_version is not None and not bars.data_version.eq(self.data_version).all(): raise ValueError('market Bars do not match the requested data_version')
    keys = _BAR_KEYS
    grid = pd.concat(grids, ignore_index=True) if grids else bars[keys].iloc[:0].assign(session_id=pd.Series(dtype=str))
    bars = bars.drop(columns='session_id', errors='ignore').merge(grid, on=keys, how='left', validate='one_to_one')
    if bars.session_id.isna().any():
        raise ValueError('bars contain timestamps outside the requested Session grid')
    aligned = grid.merge(bars.drop(columns='session_id'), on=keys, how='left', validate='one_to_one', indicator=True)
    aligned['observed'] = aligned.pop('_merge').eq('both')
    aligned['frequency'] = frequency.canonical
    hashes = {i: (cal_cache[id(c)][3] if id(c) in cal_cache and cal_cache[id(c)][3] is not None else c.calendar_hash) for i, c in calendars.items()}
    bars.attrs = dict(raw_coverage_attrs_fn(coverage), session_view=view, calendar_hash=hashes, instrument_metadata=metadata)
    bars.attrs.update(collect_adjustment_attrs(parts))
    pit_anchors = {p.attrs['pit_as_of'] for p in parts if 'pit_as_of' in p.attrs}
    if len(pit_anchors) == 1: bars.attrs['pit_as_of'] = next(iter(pit_anchors))
    aligned = aligned.sort_values(['instrument_id', 'timestamp_utc']).reset_index(drop=True)
    aligned.attrs = bars.attrs.copy()
    if not execution:
        if not aligned.empty and (aux_features := getattr(self, 'AUX_FEATURES', None)):
            aux_keys = aligned[['instrument_id', 'timestamp_utc', 'session_id']]
            aux_df = slot.read_aux_features(aux_keys, features=aux_features)
            aux_cols = [c for c in aux_features if c in aux_df.columns and c not in aligned.columns]
            if aux_cols:
                aligned = aligned.merge(
                    aux_df[['instrument_id', 'timestamp_utc', 'session_id', *aux_cols]],
                    on=['instrument_id', 'timestamp_utc', 'session_id'], how='left', validate='one_to_one',
                )
                aligned.attrs = bars.attrs.copy()
        if pit_tables := getattr(self, 'PIT_FINANCIAL_TABLES', None):
            reader = getattr(slot.aux_features, 'read_pit_financial_events', None)
            if callable(reader):
                pit_cutoff = as_of if as_of is not None else (aligned['timestamp_utc'].max() if not aligned.empty else None)
                self._slot_pit_financial_events = {
                    tbl: (pd.DataFrame(columns=['instrument_id', 'report_date', 'available_at_utc', *fields])
                          if aligned.empty or pit_cutoff is None
                          else reader(tbl, instruments, fields, as_of_utc=pit_cutoff, deduplicate=False))
                    for tbl, fields in pit_tables
                }
    if adjust_signal and not execution and getattr(self, 'pit_enabled', False) and callable(getattr(slot.bar_feed, 'read_factor_panel', None)):
        pit_cutoff = as_of if as_of is not None else (aligned['timestamp_utc'].max() if not aligned.empty else None)
        aligned = adjust_signal_grid_prices(aligned, factor_column=self.pit_factor_column, pit_as_of=pit_cutoff)
    return bars, aligned, calendars


_FLAT_ATOMS = (str, bytes, bool, int, float, pd.Timestamp, np.number, np.bool_, np.str_, np.bytes_, np.datetime64, np.timedelta64)
_HANDLED_ATTRS = {'raw_coverage_by_instrument', 'raw_coverage_by_key', 'raw_coverage_start_utc', 'raw_coverage_end_utc', 'session_view', 'calendar_hash', 'instrument_metadata', 'pit_as_of'}

def _copy_flat_dict(item: dict) -> dict:
    return dict(item) if isinstance(item, dict) and all(v is None or v is pd.NaT or isinstance(v, _FLAT_ATOMS) for v in item.values()) else copy.deepcopy(item)


def _clone_slot_attrs(attrs: dict) -> dict:
    return {k: (dict(v) if k in ('raw_coverage_by_instrument', 'raw_coverage_by_key') and isinstance(v, dict)
                else _copy_flat_dict(v) if k == 'calendar_hash' and isinstance(v, dict)
                else [_copy_flat_dict(x) for x in v] if k == 'instrument_metadata' and isinstance(v, list)
                else v if v is None or v is pd.NaT or isinstance(v, _FLAT_ATOMS) else copy.deepcopy(v))
            for k, v in attrs.items()}


def _slice_slot_attrs(
    full_attrs: dict, window_bars: pd.DataFrame | None, window_instruments: set[str],
    frequency_canonical: str, raw_coverage_attrs_fn: Callable | None = None,
) -> dict:
    """Build an isolated, cutoff-scoped copy of slot DataFrame attrs."""
    sliced: dict = {}
    if window_bars is not None and raw_coverage_attrs_fn is not None:
        cov: dict = {'raw_coverage_by_instrument': {}, 'raw_coverage_by_key': {}}
        if not window_bars.empty:
            insts, times = window_bars['instrument_id'].to_numpy(), window_bars['timestamp_utc']
            ts_ns = utc_ns(times)
            is_sorted = (ts_ns != pd.NaT.value).all() and (
                len(insts) <= 1 or ((insts[1:] > insts[:-1]) | ((insts[1:] == insts[:-1]) & (ts_ns[1:] >= ts_ns[:-1]))).all())
            if is_sorted:
                splits = np.flatnonzero(insts[1:] != insts[:-1])
                pairs = ((insts[s], (times.iloc[s], times.iloc[e])) for s, e in zip(np.concatenate(([0], splits + 1)), np.concatenate((splits, [len(insts) - 1]))))
            else:
                pairs = ((i, (s, e)) for i, s, e in window_bars.groupby('instrument_id', sort=False)['timestamp_utc'].agg(['min', 'max']).itertuples(name=None))
            for inst, pair in pairs:
                cov['raw_coverage_by_instrument'][inst] = cov['raw_coverage_by_key'][(inst, frequency_canonical)] = pair
        sliced.update(raw_coverage_attrs_fn(cov))
    if 'session_view' in full_attrs: sliced['session_view'] = full_attrs['session_view']
    if 'calendar_hash' in full_attrs: sliced['calendar_hash'] = {k: v for k, v in full_attrs['calendar_hash'].items() if k in window_instruments}
    if 'instrument_metadata' in full_attrs:
        sliced['instrument_metadata'] = [_copy_flat_dict(x) for x in full_attrs['instrument_metadata'] if x.get('instrument_id') in window_instruments]
    for k, v in full_attrs.items():
        if k not in _HANDLED_ATTRS: sliced[k] = copy.deepcopy(v)
    return sliced


def supports_prefix_pit_slice(factor, *, has_revision: bool) -> bool:
    """Return whether single-read in-memory prefix slicing preserves feed PIT semantics."""
    return resolve_replay_prefetch_mode(factor, has_revision=has_revision) is ReplayPrefetchMode.IMMUTABLE_SLICE


def _coverage_attrs_match_rows(frame: pd.DataFrame, frequency_canonical: str, *, require_all: bool = True) -> bool:
    """Return whether frame.attrs raw_coverage bounds match row extrema."""
    by_inst = ({i: (s, e) for i, s, e in frame.groupby('instrument_id', sort=False)['timestamp_utc'].agg(['min', 'max']).itertuples(name=None)} if not frame.empty else {})
    by_key, attrs = {(i, frequency_canonical): bounds for i, bounds in by_inst.items()}, frame.attrs
    if require_all: return attrs.get('raw_coverage_by_instrument', {}) == by_inst and attrs.get('raw_coverage_by_key', {}) == by_key
    for key, exp in (('raw_coverage_by_instrument', by_inst), ('raw_coverage_by_key', by_key)):
        if key in attrs and attrs[key] != exp: return False
    bounds = list(by_inst.values())
    exp_start, exp_end = min((a for a, _ in bounds if pd.notna(a)), default=pd.NaT), max((b for _, b in bounds if pd.notna(b)), default=pd.NaT)
    return all((key not in attrs) or (pd.isna(attrs[key]) and pd.isna(exp)) or attrs[key] == exp
               for key, exp in (('raw_coverage_start_utc', exp_start), ('raw_coverage_end_utc', exp_end)))


def slice_clock_pit_window(factor, window: pd.DataFrame) -> pd.DataFrame:
    """Clip a causal clock slice to the effective lookback window when PIT is enabled."""
    if not getattr(factor, 'pit_enabled', False): return window
    from utils.contracts.factor_contract import effective_pit_window
    pit_win = effective_pit_window(factor)
    if pit_win is None: return window
    slot = getattr(factor, 'slot', None)
    uses_adj = bool(getattr(slot, 'adjustment_policy', None) == 'dynamic_pit'
                    or getattr(slot, 'uses_factor_adjusted_pricing', False))
    if not uses_adj or window.empty or 'session_id' not in window.columns:
        return window
    sessions = sorted(window['session_id'].unique())
    return window if len(sessions) <= pit_win else window.loc[window['session_id'].isin(set(sessions[-pit_win:]))]


@trusted_framework_db_read()
def _apply_dynamic_pit_slice(self, slot, window_bars, raw, cutoff, expected_insts, window_instruments, *, has_no_adj: bool = True):
    adjust_bars = getattr(getattr(slot, 'bar_feed', None), 'adjust_signal_bars', None)
    pit_cutoff = cutoff if cutoff is not None else (raw['timestamp_utc'].max() if not raw.empty else None)
    if callable(adjust_bars):
        from utils.pit import ADJUSTABLE_PRICE_FIELDS
        from utils.price_adjustment import collect_adjustment_attrs
        window_bars = adjust_bars(window_bars, as_of_utc=pit_cutoff, instruments=list(expected_insts or window_instruments))
        scale_attrs = collect_adjustment_attrs([window_bars])
        if any(k in window_bars.attrs for k in ('price_scale', 'price_adjusted', 'price_adjustment_mode') if k not in scale_attrs):
            window_bars.attrs = dict(window_bars.attrs)
        sync = {**scale_attrs, **({'pit_as_of': window_bars.attrs['pit_as_of']} if 'pit_as_of' in window_bars.attrs else {})}
        for k in ('price_scale', 'price_adjusted', 'price_adjustment_mode', 'pit_as_of'):
            if k in sync: raw.attrs[k] = sync[k]
            else: raw.attrs.pop(k, None)
            if k != 'pit_as_of' and k not in scale_attrs: window_bars.attrs.pop(k, None)
        if (scale := scale_attrs.get('price_scale')) is not None and scale.is_adjusted and not raw.empty:
            adj_cols = [c for c in (*ADJUSTABLE_PRICE_FIELDS, 'volume', 'factor', 'money') if c in window_bars and c in raw]
            if adj_cols:
                raw_keys = pd.MultiIndex.from_frame(raw[_BAR_KEYS])
                wb_map = window_bars.set_index(_BAR_KEYS)[adj_cols]
                raw = raw.copy()
                for col in adj_cols:
                    raw[col] = wb_map[col].reindex(raw_keys).array
        return window_bars, raw
    if getattr(self, 'pit_enabled', False):
        from utils.price_adjustment import adjust_signal_grid_prices
        saved_attrs = raw.attrs
        keep_keys = ('price_scale', 'price_adjusted', 'price_adjustment_mode', *(('instrument_metadata',) if has_no_adj else ()))
        raw.attrs = {k: saved_attrs[k] for k in keep_keys if k in saved_attrs}
        try:
            raw = adjust_signal_grid_prices(raw, factor_column=getattr(self, 'pit_factor_column', 'factor'), pit_as_of=pit_cutoff)
            raw.attrs = {**saved_attrs, **raw.attrs}
        finally:
            if raw.attrs is not saved_attrs and not raw.attrs:
                raw.attrs = saved_attrs
    return window_bars, raw


def _dynamic_contract_calendars(slot, full_calendars: dict) -> dict:
    """Identify instruments whose metadata relies on time-varying resolve_active_contract."""
    if slot is None or not full_calendars: return {}
    provider_metadata = getattr(slot.universe, 'instrument_metadata', None)
    records = (provider_metadata(list(full_calendars)).set_index('instrument_id', drop=False).to_dict('index') if provider_metadata is not None else {})
    dynamic: dict = {}
    for inst, cal in full_calendars.items():
        if inst in records: continue
        try: slot.universe.instrument_spec(inst)
        except (KeyError, ValueError): dynamic[inst] = cal
    return dynamic


def _slice_pit_financial_events(pit_events: dict[str, pd.DataFrame], window_instruments: set[str], cutoff: pd.Timestamp | None, slot) -> dict[str, pd.DataFrame]:
    c_utc = (cutoff.tz_convert('UTC') if cutoff.tzinfo is not None else cutoff.tz_localize('UTC')) if cutoff is not None else None
    if c_utc is not None:
        from utils.session_calendar import calendar_timezone
        local_day = pd.Timestamp(c_utc.tz_convert(calendar_timezone(slot.calendar) if getattr(slot, 'calendar', None) is not None else 'UTC').date())
    else:
        local_day = None
    out: dict[str, pd.DataFrame] = {}
    for tbl, ev in pit_events.items():
        if ev.empty:
            out[tbl] = ev.copy()
            continue
        m = ev['instrument_id'].isin(window_instruments)
        if c_utc is not None:
            m &= pd.to_datetime(ev['available_at_utc'], utc=True) <= c_utc
            if 'report_date' in ev.columns:
                m &= pd.to_datetime(ev['report_date']).dt.normalize() <= local_day
        out[tbl] = ev.loc[m].reset_index(drop=True)
    return out


@trusted_framework_db_read()
def make_prefetched_bar_reader(
    full_window: pd.DataFrame, full_bars: pd.DataFrame, full_grid: pd.DataFrame, full_calendars: dict,
    frequency_canonical: str, *, slot=None, metadata_for_fn: Callable | None = None,
    fallback_reader: Callable, raw_coverage_attrs_fn: Callable, dynamic_pit: bool = False,
    pit_events: dict[str, pd.DataFrame] | None = None,
):
    """Return a read_slot_bars-compatible reader slicing immutable or dynamic-PIT bars in memory."""
    avail_map = full_window[[*_BAR_KEYS, _AVAILABLE]].drop_duplicates(subset=_BAR_KEYS)
    grid_avail_ns = utc_ns(full_grid[_BAR_KEYS].merge(avail_map, on=_BAR_KEYS, how='left', validate='one_to_one')[_AVAILABLE]) if not full_grid.empty else np.empty(0, dtype=np.int64)
    bars_avail_ns = utc_ns(full_bars[_BAR_KEYS].merge(avail_map, on=_BAR_KEYS, how='left', validate='one_to_one')[_AVAILABLE]) if not full_bars.empty else np.empty(0, dtype=np.int64)
    grid_keys = pd.MultiIndex.from_frame(full_grid[_BAR_KEYS]) if not full_grid.empty else None
    bars_keys = pd.MultiIndex.from_frame(full_bars[_BAR_KEYS]) if not full_bars.empty else None
    full_attrs = copy.deepcopy(full_bars.attrs)
    cached_grid, cached_bars = full_grid.copy(deep=False), full_bars.copy(deep=False)
    cached_grid_insts = cached_grid['instrument_id'].to_numpy()
    cached_grid.attrs, cached_bars.attrs = {}, {}
    dynamic_insts = _dynamic_contract_calendars(slot, full_calendars) if metadata_for_fn is not None else {}
    adjust_bars = getattr(getattr(slot, 'bar_feed', None), 'adjust_signal_bars', None)
    all_no_adj, has_no_adj = False, False
    if dynamic_pit and not callable(adjust_bars):
        from utils.price_adjustment import _no_adjustment_instruments
        no_adj = _no_adjustment_instruments(full_grid)
        has_no_adj = bool(no_adj)
        all_no_adj = (set(full_grid['instrument_id'].unique()) if not full_grid.empty else set()) <= no_adj

    @trusted_framework_db_read()
    def _reader(self, *, execution: bool = False, expected=None, as_of=None):
        if execution:
            return fallback_reader(self, execution=True, expected=expected, as_of=as_of)
        active = getattr(self, '_slot_input_window', None)
        if expected is None and active is not None:
            expected, as_of = active
        expected = full_window if expected is None else expected
        cutoff = (pd.Timestamp(as_of) if as_of is not None
                  else (pd.Timestamp(expected[_AVAILABLE].max()) if _AVAILABLE in expected and not expected.empty else None))
        if cutoff is not None:
            c_ns = int((cutoff.tz_convert('UTC') if cutoff.tzinfo is not None else cutoff.tz_localize('UTC')).value)
            grid_mask, bars_mask = grid_avail_ns <= c_ns, bars_avail_ns <= c_ns
        else:
            grid_mask, bars_mask = np.ones(len(cached_grid), dtype=bool), np.ones(len(cached_bars), dtype=bool)
        if dynamic_pit and getattr(self, 'pit_enabled', False):
            from utils.contracts.factor_contract import effective_pit_window
            if (pit_win := effective_pit_window(self)) is not None and 'session_id' in cached_grid.columns and grid_mask.any():
                sessions = sorted(cached_grid.loc[grid_mask, 'session_id'].unique())
                if len(sessions) > pit_win:
                    keep = set(sessions[-pit_win:])
                    grid_mask &= cached_grid['session_id'].isin(keep).to_numpy(dtype=bool)
                    if not cached_bars.empty and 'session_id' in cached_bars.columns: bars_mask &= cached_bars['session_id'].isin(keep).to_numpy(dtype=bool)
        expected_insts = set(pd.unique(expected['instrument_id'])) if not expected.empty else set()
        n_grid = int(grid_mask.sum())
        grid_insts = set(pd.unique(cached_grid_insts[grid_mask])) if n_grid else set()
        if len(expected) != n_grid or expected_insts != grid_insts:
            if expected.empty:
                grid_mask, bars_mask = np.zeros(len(cached_grid), dtype=bool), np.zeros(len(cached_bars), dtype=bool)
            else:
                exp_keys = pd.MultiIndex.from_frame(expected[_BAR_KEYS])
                if grid_keys is not None: grid_mask &= grid_keys.isin(exp_keys)
                if bars_keys is not None: bars_mask &= bars_keys.isin(exp_keys)
            window_instruments = set(pd.unique(cached_grid_insts[grid_mask])) if grid_mask.any() else set()
        else:
            window_instruments = grid_insts
        raw = cached_grid.iloc[np.flatnonzero(grid_mask)].reset_index(drop=True)
        window_bars = cached_bars.iloc[np.flatnonzero(bars_mask)].reset_index(drop=True)
        slice_attrs = _slice_slot_attrs(full_attrs, window_bars, window_instruments, frequency_canonical, raw_coverage_attrs_fn)
        if dynamic_insts and metadata_for_fn is not None and any(i in dynamic_insts for i in window_instruments):
            dyn_cutoff = cutoff if cutoff is not None else (pd.Timestamp(full_window[_AVAILABLE].max()) if not full_window.empty else pd.NaT)
            dyn_map = {i: copy.deepcopy(metadata_for_fn(slot, i, dynamic_insts[i], dyn_cutoff)) for i in window_instruments if i in dynamic_insts}
            slice_attrs['instrument_metadata'] = [dyn_map[x['instrument_id']] if x.get('instrument_id') in dyn_map else x
                                                  for x in slice_attrs.get('instrument_metadata', [])]
        window_bars.attrs, raw.attrs = _clone_slot_attrs(slice_attrs), slice_attrs
        if dynamic_pit and all_no_adj:
            if getattr(self, 'pit_enabled', False) and cutoff is not None: raw.attrs['pit_as_of'] = cutoff
        elif dynamic_pit:
            window_bars, raw = _apply_dynamic_pit_slice(self, slot, window_bars, raw, cutoff, expected_insts, window_instruments, has_no_adj=has_no_adj)
        if pit_events is not None:
            self._slot_pit_financial_events = _slice_pit_financial_events(pit_events, window_instruments, cutoff, slot)
        return window_bars, raw, {i: full_calendars[i] for i in full_calendars if i in window_instruments}

    return _reader

def build_prefetched_bar_reader(
    factor, full_window: pd.DataFrame, max_cutoff: pd.Timestamp, *, read_uncached_fn: Callable,
    metadata_for_fn: Callable, raw_coverage_attrs_fn: Callable, eager: bool = False,
    prefetch_mode: ReplayPrefetchMode | str | None = None,
):
    """Build an eager or lazy single-read in-memory bar slicer (or None if non-reconstructible)."""
    mode = ReplayPrefetchMode.IMMUTABLE_SLICE if prefetch_mode is None else ReplayPrefetchMode(prefetch_mode)
    if mode is ReplayPrefetchMode.PER_CUTOFF_QUERY:
        return None, None
    dynamic_pit = mode is ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT
    cached_reader, cached_full_grid, fallback_only = None, None, False

    def _init():
        nonlocal cached_reader, cached_full_grid, fallback_only
        if cached_reader is None and not fallback_only:
            probe: dict = {}
            saved_win = getattr(factor, '_slot_input_window', None)
            had_probe = '_slot_slice_probe' in getattr(factor, '__dict__', {})
            saved_probe = getattr(factor, '__dict__', {}).get('_slot_slice_probe')
            factor._slot_input_window, factor._slot_slice_probe = (full_window, max_cutoff), probe
            try:
                full_bars, full_grid, full_calendars = read_uncached_fn(factor, adjust_signal=False) if dynamic_pit else read_uncached_fn(factor)
            finally:
                if saved_win is None: factor.__dict__.pop('_slot_input_window', None)
                else: factor._slot_input_window = saved_win
                if had_probe: factor._slot_slice_probe = saved_probe
                else: factor.__dict__.pop('_slot_slice_probe', None)
            freq = factor._frequency_route.frequency.canonical
            if probe.get('non_reconstructible_coverage') or not _coverage_attrs_match_rows(full_bars, freq):
                fallback_only = True
                return None
            cached_full_grid = full_grid
            cached_reader = make_prefetched_bar_reader(
                full_window, full_bars, full_grid, full_calendars, freq,
                slot=factor.slot, metadata_for_fn=metadata_for_fn, fallback_reader=read_uncached_fn,
                raw_coverage_attrs_fn=raw_coverage_attrs_fn, dynamic_pit=dynamic_pit,
                pit_events=(dict(getattr(factor, '_slot_pit_financial_events', None) or {})
                            if getattr(factor, 'PIT_FINANCIAL_TABLES', None) else None),
            )
        return None if fallback_only else cached_reader

    @trusted_framework_db_read()
    def _reader(self, *, execution: bool = False, expected=None, as_of=None):
        if execution: return read_uncached_fn(self, execution=True, expected=expected, as_of=as_of)
        slicer = _init()
        return read_uncached_fn(self, execution=False, expected=expected, as_of=as_of) if slicer is None else slicer(self, execution=False, expected=expected, as_of=as_of)
    if eager and _init() is None: return None, None
    return _reader, cached_full_grid
