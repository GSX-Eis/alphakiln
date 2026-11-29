"""Replay explicit Slot factors over session-effective pool memberships."""
import copy
from typing import Callable

import numpy as np
import pandas as pd


_BAR_KEYS = ['timestamp_utc', 'instrument_id']
_AVAILABLE = 'signal_available_at'


def slot_clock(self, bucket_strategy: Callable) -> pd.DataFrame:
    """Expected Bar keys with their completion times on the selected session clock."""
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    slot, frequency, view = self.slot, self._frequency_route.frequency, self.session_view
    calendar = slot.calendar
    cal_key = getattr(calendar, 'calendar_hash', None) or id(calendar)
    clock = getattr(calendar, 'default', calendar)
    is_session_cal = isinstance(clock, SessionCalendar)
    base_grids: dict[tuple, pd.DataFrame] = {}
    frames = []
    for instrument in dict.fromkeys(self.all_stocks):
        strategy = bucket_strategy(slot.bar_feed, frequency, instrument)
        cache_key = (cal_key, strategy)
        grid = base_grids.get(cache_key)
        if grid is None:
            grid = calendar.bar_grid(frequency, self.start_date, self.end_date, view=view, bucket_strategy=strategy)
            if _AVAILABLE not in grid:
                if is_session_cal:
                    schedule = BarSchedule(clock, frequency, view=view, bucket_strategy=strategy)
                    ends = [schedule.available_at(ts) for ts in grid.timestamp_utc]
                else:
                    ends = [_protocol_bar_end(calendar, frequency, view, strategy, ts)
                            for ts in grid.timestamp_utc]
                grid = grid.assign(**{_AVAILABLE: pd.DatetimeIndex(ends, tz='UTC')})
            base_grids[cache_key] = grid
        frames.append(grid.assign(instrument_id=instrument))
    if not frames:
        return pd.DataFrame({'timestamp_utc': pd.DatetimeIndex([], tz='UTC'),
                             _AVAILABLE: pd.DatetimeIndex([], tz='UTC'),
                             'session_id': pd.Series(dtype=str), 'instrument_id': pd.Series(dtype=str)})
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
            limit = end + pd.Timedelta(days=1) if pool_end is None else min(
                pool_end, end + pd.Timedelta(days=1))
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

    if not outputs:
        return pd.DataFrame()
    result = pd.concat(outputs)
    if combine_duplicate_dates:
        return result.groupby(level=0, sort=True).first()
    return result.loc[~result.index.duplicated(keep='last')].sort_index()


def read_slot_bars_batched(
    self,
    *,
    execution: bool,
    expected,
    as_of,
    bucket_strategy_fn: Callable,
    metadata_for_fn: Callable,
    raw_coverage_attrs_fn: Callable,
):
    """Read requested slot bars in batched parameter groups and align to the session clock."""
    from backtest_and_analysis.time_series.contracts import BAR_COLUMNS, PRICE_COLUMNS, validate_bar_frame
    from utils.price_adjustment import collect_adjustment_attrs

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
    expected_by_inst = (
        {inst: grp[['timestamp_utc', 'session_id']] for inst, grp in expected.groupby('instrument_id', sort=False)}
        if expected is not None and not expected.empty else {}
    )
    grid_cache, batch_groups, order_idx = {}, {}, 0
    for instrument in instruments:
        record = records.get(instrument)
        calendar = slot.calendar.for_instrument(record) if record is not None else slot.calendar
        calendars[instrument] = calendar
        strategy = bucket_strategy_fn(slot.bar_feed, frequency, instrument)
        cal_key = getattr(calendar, 'calendar_hash', None) or id(calendar)
        if expected is None:
            scheduled = grid_cache.get((cal_key, view, strategy))
            if scheduled is None:
                scheduled = calendar.bar_grid(frequency, self.start_date, self.end_date, view=view, bucket_strategy=strategy)
                grid_cache[(cal_key, view, strategy)] = scheduled
        else:
            scheduled = expected_by_inst[instrument]
        if view == 'RTH' and record is not None:
            bounds_grid = grid_cache.get((cal_key, 'ETH_BOUNDS', strategy))
            if bounds_grid is None:
                bounds_grid = calendar.bar_grid(frequency, self.start_date, self.end_date, bucket_strategy=strategy)
                grid_cache[(cal_key, 'ETH_BOUNDS', strategy)] = bounds_grid
        else:
            bounds_grid = scheduled
        grid = scheduled.assign(instrument_id=instrument)
        grids.append(grid)
        if bounds_grid.empty:
            if record is not None:
                metadata.append(record)
            continue
        start, end = bounds_grid.timestamp_utc.iloc[[0, -1]]
        cutoff = as_of
        if cutoff is None:
            session = calendar.session_at(end, 'ETH' if record is not None else view, frequency=frequency)
            cutoff = max(end, session.segments[-1][1])
        metadata.append(record if record is not None else metadata_for_fn(slot, instrument, calendar, cutoff))
        batch_groups.setdefault((cal_key, start, end, cutoff, strategy), []).append((order_idx, instrument, grid, record))
        order_idx += 1

    _COV_KEYS = ('raw_coverage_by_instrument', 'raw_coverage_by_key', 'raw_coverage_start_utc', 'raw_coverage_end_utc')
    slice_probe = getattr(self, '_slot_slice_probe', None)
    ordered_parts = [None] * order_idx
    for (_, start, end, cutoff, _), items in batch_groups.items():
        batch_instruments = [inst for _, inst, _, _ in items]
        batch_part = (
            slot.bar_feed.read_execution_bars(batch_instruments, frequency, start_utc=start, end_utc=end)
            if execution else
            slot.bar_feed.read_signal_bars(batch_instruments, frequency, start_utc=start, end_utc=end, as_of_utc=cutoff)
        )
        if slice_probe is not None and any(k in batch_part.attrs for k in _COV_KEYS):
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
        for name in coverage:
            coverage[name].update(batch_part.attrs.get(name, {}))
    parts = ordered_parts
    bars = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=BAR_COLUMNS).astype({'timestamp_utc': 'datetime64[ns, UTC]', **dict.fromkeys((*PRICE_COLUMNS, 'volume'), float)})
    bars = validate_bar_frame(bars)
    if not bars.frequency.eq(frequency.canonical).all():
        raise ValueError('market Bars do not match the requested frequency')
    if not execution and self.data_version is not None and not bars.data_version.eq(self.data_version).all():
        raise ValueError('market Bars do not match the requested data_version')
    keys = _BAR_KEYS
    grid = pd.concat(grids, ignore_index=True) if grids else bars[keys].iloc[:0].assign(session_id=pd.Series(dtype=str))
    bars = bars.drop(columns='session_id', errors='ignore').merge(grid, on=keys, how='left', validate='one_to_one')
    if bars.session_id.isna().any():
        raise ValueError('bars contain timestamps outside the requested Session grid')
    aligned = grid.merge(bars.drop(columns='session_id'), on=keys, how='left', validate='one_to_one', indicator=True)
    aligned['observed'] = aligned.pop('_merge').eq('both')
    aligned['frequency'] = frequency.canonical
    hashes = {instrument: calendar.calendar_hash for instrument, calendar in calendars.items()}
    bars.attrs = dict(raw_coverage_attrs_fn(coverage), session_view=view, calendar_hash=hashes, instrument_metadata=metadata)
    bars.attrs.update(collect_adjustment_attrs(parts))
    aligned = aligned.sort_values(['instrument_id', 'timestamp_utc']).reset_index(drop=True)
    aligned.attrs = bars.attrs.copy()
    return bars, aligned, calendars


def _slice_slot_attrs(
    full_attrs: dict,
    window_bars: pd.DataFrame | None,
    window_instruments: set[str],
    frequency_canonical: str,
    raw_coverage_attrs_fn: Callable | None = None,
) -> dict:
    """Build an isolated, cutoff-scoped deep copy of slot DataFrame attrs."""
    sliced: dict = {}
    if window_bars is not None and raw_coverage_attrs_fn is not None:
        coverage = {'raw_coverage_by_instrument': {}, 'raw_coverage_by_key': {}}
        if not window_bars.empty:
            bounds = window_bars.groupby('instrument_id', sort=False)['timestamp_utc'].agg(['min', 'max'])
            for inst, raw_start, raw_end in bounds.itertuples(name=None):
                coverage['raw_coverage_by_instrument'][inst] = (raw_start, raw_end)
                coverage['raw_coverage_by_key'][(inst, frequency_canonical)] = (raw_start, raw_end)
        sliced.update(raw_coverage_attrs_fn(coverage))
    if 'session_view' in full_attrs:
        sliced['session_view'] = full_attrs['session_view']
    if 'calendar_hash' in full_attrs:
        sliced['calendar_hash'] = {k: v for k, v in full_attrs['calendar_hash'].items() if k in window_instruments}
    if 'instrument_metadata' in full_attrs:
        sliced['instrument_metadata'] = [
            copy.deepcopy(item) for item in full_attrs['instrument_metadata']
            if item.get('instrument_id') in window_instruments
        ]
    handled = {
        'raw_coverage_by_instrument', 'raw_coverage_by_key',
        'raw_coverage_start_utc', 'raw_coverage_end_utc',
        'session_view', 'calendar_hash', 'instrument_metadata',
    }
    for key, value in full_attrs.items():
        if key not in handled:
            sliced[key] = copy.deepcopy(value)
    return sliced


def supports_prefix_pit_slice(factor, *, has_revision: bool) -> bool:
    """Return whether single-read in-memory prefix slicing preserves feed PIT semantics."""
    feed = getattr(getattr(factor, 'slot', None), 'bar_feed', None)
    if has_revision or feed is None:
        return False
    opt_in = getattr(feed, 'pit_prefix_immutable', None)
    if opt_in is False:
        return False
    if opt_in is True:
        return 'pit_prefix_immutable' in getattr(feed, '__dict__', {}) or 'pit_prefix_immutable' in type(feed).__dict__
    from slots.declarative.slot import DeclarativeBarFeed, FrameSource
    from slots.futures.slot import _FuturesData

    return ((type(feed) is DeclarativeBarFeed and type(getattr(feed, 'source', None)) is FrameSource)
            or (type(feed) is _FuturesData and getattr(feed, 'adjustment', None) == 'none'))


def _coverage_matches_bars(full_bars: pd.DataFrame, frequency_canonical: str) -> bool:
    """Return whether full_bars.attrs raw_coverage bounds match full_bars row extrema."""
    by_inst = ({i: (s, e) for i, s, e in full_bars.groupby('instrument_id', sort=False)['timestamp_utc'].agg(['min', 'max']).itertuples(name=None)}
               if not full_bars.empty else {})
    by_key = {(i, frequency_canonical): bounds for i, bounds in by_inst.items()}
    return full_bars.attrs.get('raw_coverage_by_instrument', {}) == by_inst and full_bars.attrs.get('raw_coverage_by_key', {}) == by_key


def _dynamic_contract_calendars(slot, full_calendars: dict) -> dict:
    """Identify instruments whose metadata relies on time-varying resolve_active_contract."""
    if slot is None or not full_calendars:
        return {}
    provider_metadata = getattr(slot.universe, 'instrument_metadata', None)
    records = (provider_metadata(list(full_calendars)).set_index('instrument_id', drop=False).to_dict('index')
               if provider_metadata is not None else {})
    dynamic: dict = {}
    for inst, cal in full_calendars.items():
        if inst in records:
            continue
        try:
            slot.universe.instrument_spec(inst)
        except (KeyError, ValueError):
            dynamic[inst] = cal
    return dynamic


def make_prefetched_bar_reader(
    full_window: pd.DataFrame, full_bars: pd.DataFrame, full_grid: pd.DataFrame,
    full_calendars: dict, frequency_canonical: str, *,
    slot=None, metadata_for_fn: Callable | None = None,
    fallback_reader: Callable, raw_coverage_attrs_fn: Callable,
):
    """Return a read_slot_bars-compatible reader slicing immutable bars in memory."""
    avail_map = full_window[[*_BAR_KEYS, _AVAILABLE]].drop_duplicates(subset=_BAR_KEYS)
    grid_avail = (full_grid[_BAR_KEYS].merge(avail_map, on=_BAR_KEYS, how='left', validate='one_to_one')[_AVAILABLE]
                  if not full_grid.empty else pd.Series([], dtype='datetime64[ns, UTC]'))
    bars_avail = (full_bars[_BAR_KEYS].merge(avail_map, on=_BAR_KEYS, how='left', validate='one_to_one')[_AVAILABLE]
                  if not full_bars.empty else pd.Series([], dtype='datetime64[ns, UTC]'))
    grid_keys = pd.MultiIndex.from_frame(full_grid[_BAR_KEYS]) if not full_grid.empty else None
    bars_keys = pd.MultiIndex.from_frame(full_bars[_BAR_KEYS]) if not full_bars.empty else None
    full_attrs = copy.deepcopy(full_bars.attrs)
    cached_grid, cached_bars = full_grid.copy(deep=False), full_bars.copy(deep=False)
    cached_grid.attrs, cached_bars.attrs = {}, {}
    dynamic_insts = _dynamic_contract_calendars(slot, full_calendars) if metadata_for_fn is not None else {}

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
            grid_mask, bars_mask = grid_avail.le(cutoff).to_numpy(dtype=bool), bars_avail.le(cutoff).to_numpy(dtype=bool)
        else:
            grid_mask, bars_mask = np.ones(len(cached_grid), dtype=bool), np.ones(len(cached_bars), dtype=bool)
        expected_insts = set(expected['instrument_id'].unique()) if not expected.empty else set()
        grid_insts = set(cached_grid.loc[grid_mask, 'instrument_id'].unique()) if grid_mask.any() else set()
        if len(expected) != int(grid_mask.sum()) or expected_insts != grid_insts:
            if expected.empty:
                grid_mask, bars_mask = np.zeros(len(cached_grid), dtype=bool), np.zeros(len(cached_bars), dtype=bool)
            else:
                exp_keys = pd.MultiIndex.from_frame(expected[_BAR_KEYS])
                if grid_keys is not None: grid_mask &= grid_keys.isin(exp_keys)
                if bars_keys is not None: bars_mask &= bars_keys.isin(exp_keys)
        raw = cached_grid.iloc[np.flatnonzero(grid_mask)].reset_index(drop=True).copy(deep=True)
        window_bars = cached_bars.iloc[np.flatnonzero(bars_mask)].reset_index(drop=True).copy(deep=True)
        window_instruments = set(raw['instrument_id'].unique()) if not raw.empty else set()
        slice_attrs = _slice_slot_attrs(full_attrs, window_bars, window_instruments, frequency_canonical, raw_coverage_attrs_fn)
        if dynamic_insts and metadata_for_fn is not None and any(i in dynamic_insts for i in window_instruments):
            dyn_cutoff = cutoff if cutoff is not None else (pd.Timestamp(full_window[_AVAILABLE].max()) if not full_window.empty else pd.NaT)
            dyn_map = {i: copy.deepcopy(metadata_for_fn(slot, i, dynamic_insts[i], dyn_cutoff)) for i in window_instruments if i in dynamic_insts}
            slice_attrs['instrument_metadata'] = [dyn_map[x['instrument_id']] if x.get('instrument_id') in dyn_map else x
                                                  for x in slice_attrs.get('instrument_metadata', [])]
        window_bars.attrs, raw.attrs = copy.deepcopy(slice_attrs), slice_attrs
        return window_bars, raw, {i: full_calendars[i] for i in full_calendars if i in window_instruments}

    return _reader


def build_prefetched_bar_reader(
    factor, full_window: pd.DataFrame, max_cutoff: pd.Timestamp, *,
    read_uncached_fn: Callable, metadata_for_fn: Callable, raw_coverage_attrs_fn: Callable, eager: bool = False,
):
    """Build an eager or lazy single-read in-memory bar slicer (or None if non-reconstructible)."""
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
                full_bars, full_grid, full_calendars = read_uncached_fn(factor)
            finally:
                if saved_win is None: factor.__dict__.pop('_slot_input_window', None)
                else: factor._slot_input_window = saved_win
                if had_probe: factor._slot_slice_probe = saved_probe
                else: factor.__dict__.pop('_slot_slice_probe', None)
            freq = factor._frequency_route.frequency.canonical
            if probe.get('non_reconstructible_coverage') or not _coverage_matches_bars(full_bars, freq):
                fallback_only = True
                return None
            cached_full_grid = full_grid
            cached_reader = make_prefetched_bar_reader(
                full_window, full_bars, full_grid, full_calendars, freq,
                slot=factor.slot, metadata_for_fn=metadata_for_fn, fallback_reader=read_uncached_fn, raw_coverage_attrs_fn=raw_coverage_attrs_fn,
            )
        return None if fallback_only else cached_reader

    def _reader(self, *, execution: bool = False, expected=None, as_of=None):
        if execution:
            return read_uncached_fn(self, execution=True, expected=expected, as_of=as_of)
        slicer = _init()
        if slicer is None:
            return read_uncached_fn(self, execution=False, expected=expected, as_of=as_of)
        return slicer(self, execution=False, expected=expected, as_of=as_of)

    if eager and _init() is None:
        return None, None
    return _reader, cached_full_grid
