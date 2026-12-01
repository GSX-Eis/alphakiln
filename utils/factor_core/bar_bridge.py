"""Frequency routing and the Session-based Bar interface for FactorBase."""
from contextlib import contextmanager
import hashlib
from typing import Optional

import numpy as np
import pandas as pd

from utils.market_db.identity import slot_market_db_identity
from utils.data_revision import capture_factor_inputs, carry_factor_inputs, frame_digest, window_factor_input_fingerprint
from utils.price_adjustment import PRICE_ADJUSTED_ATTR, _no_adjustment_instruments, adjust_execution_grid_prices, adjust_signal_grid_prices, collect_adjustment_attrs
from utils.pit_replay import run_ashare_pit_bar_values


def initialize_frequency_route(
    self, data_frequency: str, analysis_mode: Optional[str], session_view: str, output_frequency: Optional[str],
    label_config: Optional[dict], data_version: Optional[str], session_calendar, source_revision: Optional[str],
    *, slot=None, legacy_panel: bool = False,
) -> None:
    from utils.time_axis.frequency import FactorFrequencyRoute, Frequency

    if isinstance(data_frequency, Frequency):
        data_frequency = data_frequency.raw
    self.data_frequency, self.analysis_mode, self.session_view = data_frequency, analysis_mode, session_view
    self.output_frequency = output_frequency or data_frequency
    self.label_config = dict(label_config or {})
    self.data_version, self.session_calendar, self.source_revision = data_version, session_calendar, source_revision
    route = FactorFrequencyRoute.resolve(data_frequency, analysis_mode)
    if slot is not None and (not legacy_panel or not route.frequency.is_valid):
        route = FactorFrequencyRoute.resolve(data_frequency, analysis_mode, slot=slot)
        if analysis_mode is None:
            route = FactorFrequencyRoute(route.frequency, False, False)
    self._frequency_route = route
    if analysis_mode is not None and analysis_mode not in ('time_series', 'cross_sectional'):
        raise ValueError('analysis_mode must be time_series or cross_sectional')
    if self._frequency_route.explicit_interface and analysis_mode is None:
        raise ValueError('analysis_mode must be explicit for the new Bar interface')
    if session_view not in ('ETH', 'RTH'):
        raise ValueError('session_view must be ETH or RTH')
    out_canonical = Frequency.parse(self.output_frequency).canonical
    if not self._frequency_route.bar_grid and slot is not None and out_canonical != self._frequency_route.frequency.canonical:
        raise ValueError('output_frequency without analysis_mode must match data_frequency')
    if self._frequency_route.bar_grid:
        if _session_rollup(self):
            if analysis_mode != 'cross_sectional':
                raise ValueError('daily Session output requires cross_sectional analysis_mode')
        elif out_canonical != self._frequency_route.frequency.canonical:
            raise ValueError('Bar output_frequency must match data_frequency or be daily/1d')


def _session_rollup(self) -> bool:
    return self._frequency_route.frequency.kind == 'intraday' and self.output_frequency in ('daily', '1d')


def _bucket_strategy(feed, frequency, instrument):
    strategy = getattr(feed, 'bucket_strategy', None)
    # Native futures publish the bucket choice in the physical catalog.
    if getattr(getattr(feed, 'calendar', None), 'is_domestic_futures', False) and strategy is None:
        catalog = getattr(feed, 'catalog', None)
        if catalog is not None:
            contracts = list(feed.specs) if instrument == feed.root else [instrument]
            strategies = set()
            for contract in contracts:
                try:
                    entry = catalog.resolve(frequency.canonical, contract, asset_class='futures')
                except LookupError:
                    continue
                strategies.add(entry.bucket_strategy)
            if len(strategies) != 1:
                raise ValueError(f'Expected one bucket strategy for {instrument} at {frequency.canonical}')
            strategy = strategies.pop()
    return strategy


def _metadata_for(slot, instrument, calendar, as_of) -> dict:
    from dataclasses import asdict

    try:
        spec = slot.universe.instrument_spec(instrument)
    except (KeyError, ValueError):
        contract = slot.universe.resolve_active_contract(instrument, as_of_utc=as_of)
        spec = slot.universe.instrument_spec(contract)
    meta = {**asdict(spec), 'instrument_id': instrument, 'point_value': spec.contract_multiplier,
            'contract_expiry': spec.expiry_date, 'timezone': getattr(calendar, 'timezone', None),
            'calendar_id': getattr(calendar, 'calendar_id', None),
            'rth_reference_calendar': getattr(calendar, 'rth_reference_calendar', None)}
    feed_meta = getattr(getattr(slot, 'bar_feed', None), 'metadata', None)
    if isinstance(feed_meta, pd.DataFrame) and {'instrument_id', 'price_adjustment'} <= set(feed_meta):
        matched = feed_meta.loc[feed_meta['instrument_id'].eq(instrument), 'price_adjustment']
        if not matched.empty:
            meta['price_adjustment'] = matched.iloc[0]
    return meta


_BAR_KEYS = ['timestamp_utc', 'instrument_id']
_AVAILABLE = 'signal_available_at'
_BAR_FACTOR_EVALUATOR = None


def _raw_coverage_attrs(coverage: dict) -> dict:
    bounds = [pair for axis in coverage.values() for pair in axis.values()]
    return dict(coverage, raw_coverage_start_utc=min((a for a, _ in bounds if pd.notna(a)), default=pd.NaT),
                raw_coverage_end_utc=max((b for _, b in bounds if pd.notna(b)), default=pd.NaT))


def _merge_raw_coverage(coverage: dict, attrs: dict) -> None:
    for name in ('raw_coverage_by_instrument', 'raw_coverage_by_key'):
        axis = coverage.setdefault(name, {})
        for key, (start, end) in attrs[name].items():
            prev_start, prev_end = axis.get(key, (pd.NaT, pd.NaT))
            axis[key] = (min((a for a in (prev_start, start) if pd.notna(a)), default=pd.NaT),
                         max((b for b in (prev_end, end) if pd.notna(b)), default=pd.NaT))


def _read_slot_bars_uncached(self, *, execution: bool = False, expected=None, as_of=None, adjust_signal: bool = True):
    """Read the requested slot directly via batched feed queries."""
    return self._slot_replay_module().read_slot_bars_batched(
        self, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal,
        bucket_strategy_fn=_bucket_strategy, metadata_for_fn=_metadata_for, raw_coverage_attrs_fn=_raw_coverage_attrs)


def _read_slot_bars(self, *, execution: bool = False, expected=None, as_of=None, adjust_signal: bool = True):
    """Read the requested slot, reusing an active PIT prefix slicer when bound."""
    reader = getattr(self, '_prefetched_slot_bar_reader', None)
    if reader is not None and not execution:
        return reader(self, execution=False, expected=expected, as_of=as_of)
    return _read_slot_bars_uncached(self, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal)


@contextmanager
def _using_prefetched_bars(self, reader):
    if reader is None:
        yield; return
    sentinel = object()
    prev = self.__dict__.get('_prefetched_slot_bar_reader', sentinel)
    self._prefetched_slot_bar_reader = reader
    try:
        yield
    finally:
        if prev is sentinel: self.__dict__.pop('_prefetched_slot_bar_reader', None)
        else: self._prefetched_slot_bar_reader = prev


def _remember_market_bars(self, bars, grid, calendars) -> None:
    metadata = pd.DataFrame(bars.attrs['instrument_metadata'])
    self.instrument_metadata, self.market_calendars = metadata, calendars
    self.calendar_hash = bars.attrs['calendar_hash']
    self.rth_reference_calendar = dict(zip(metadata.get('instrument_id', []), metadata.get('rth_reference_calendar', [])))
    self.market_bars, self.market_bar_grid = bars, grid


def _fetch_market_bars(self) -> pd.DataFrame:
    if not self._frequency_route.bar_grid:
        raise ValueError('market Bars require an explicit Bar analysis_mode')
    if self._ashare_panel:
        _remember_market_bars(self, *_read_slot_bars(self))
    else:
        causal_slot_values(self, self._slot_clock(), remember=True, calculate=False)
    return self.market_bar_grid


def _panel_dates(self, frame):
    if self._frequency_route.frequency.kind != 'intraday':
        return pd.to_datetime(frame.session_id)
    if self._ashare_panel:
        return frame.timestamp_utc.dt.tz_convert(self.slot.calendar.default.timezone).dt.tz_localize(None)
    return frame.timestamp_utc


def read_slot_panel(self, fields, table_name: str, price: bool) -> pd.DataFrame:
    """Expose slot reads through the established date/code factor panel keys."""
    if not isinstance(fields, (list, tuple)):
        raise ValueError('fields must be a list or tuple of column names')
    selected = list(dict.fromkeys(field for field in fields if field not in {'date', 'code', 'stock_code'}))
    window = getattr(self, '_slot_input_window', None)
    saved_attrs = None
    if price:
        frame, _, _ = _read_slot_bars(self)
        saved_attrs = dict(frame.attrs) if frame.attrs else None
    else:
        keys = ['instrument_id', 'timestamp_utc', 'session_id']
        grid = window[0] if window is not None else self._slot_clock()
        if self._ashare_panel and self._frequency_route.frequency.kind == 'intraday':
            grid = grid.assign(timestamp_utc=grid[_AVAILABLE])
        qualified = [field if table_name == 'factor_data' else f'{table_name}.{field}' for field in selected]
        frame = self.slot.read_aux_features(grid[keys], features=qualified).rename(columns=dict(zip(qualified, selected)))
    if self.use_dynamic_pool and self.dynamic_pool_mode in ('raw', 'both'):
        frame = frame.loc[_pool_mask(self, frame)]
    frame = frame.assign(date=_panel_dates(self, frame), code=frame.instrument_id)
    columns = ['date', 'code', *selected]
    out = frame.reindex(columns=columns) if frame.empty else frame[columns].sort_values(['code', 'date'], kind='stable', ignore_index=True)
    if saved_attrs is not None: out.attrs = saved_attrs
    return out


def _pool_mask(self, frame: pd.DataFrame) -> np.ndarray:
    members = {day: set(self.get_stock_pool_for_date(day)) for day in frame.session_id.unique()}
    return np.array([inst in members[day] for inst, day in zip(frame.instrument_id, frame.session_id)], dtype=bool)


def session_rolling(self, data: pd.DataFrame, column: str, window: int, **kwargs) -> pd.Series:
    """Roll the expected grid returned by _fetch_market_bars, preserving gaps."""
    from utils.contracts.factor_bridge import session_rolling
    return session_rolling(data, column, window, **kwargs)


def _window_cache_key(self, raw: pd.DataFrame, targets: pd.DataFrame | None, declared: dict | None) -> str | None:
    if not self.cache_dir:
        return None
    identity = raw.copy(deep=False)
    if targets is not None:
        identity.attrs['signal_keys'] = list(targets.itertuples(index=False, name=None))
    return self._get_cache_key(identity, captured_inputs={'declared_params': declared})


def _bar_window_values(self, raw, force_recalculate, targets=None):
    from utils.contracts.factor_bridge import bar_factor_frame

    pool_mask = _pool_mask(self, raw) if not self._ashare_panel and self.use_dynamic_pool else None
    calculation_grid = raw if pool_mask is None or self.dynamic_pool_mode == 'factor' else raw.loc[pool_mask]
    self.last_raw_data = calculation_grid
    declared = capture_factor_inputs(self)
    key = _window_cache_key(self, raw, targets, declared)
    if key and not force_recalculate:
        cached = self._load_from_cache(key)
        if cached is not None:
            values = bar_factor_frame(cached)
            if targets is not None:
                values = targets.merge(values, on=_BAR_KEYS, validate='one_to_one')
            return carry_factor_inputs(values, declared)
    expected = pd.DataFrame({col: raw[col].to_numpy() for col in _BAR_KEYS})
    values = (expected.iloc[:0].assign(factor_value=pd.Series(dtype=float))
              if calculation_grid.empty else bar_factor_frame(self.calculate_factor(calculation_grid)))
    values.attrs = {}
    checked = values.merge(expected, on=_BAR_KEYS, how='left', indicator=True)
    if (checked._merge.eq('left_only') & checked.factor_value.notna()).any():
        raise ValueError('factor output contains keys outside the Session grid')
    values = expected.merge(values, on=_BAR_KEYS, how='left', validate='one_to_one')
    values.loc[~raw.observed.to_numpy(), 'factor_value'] = np.nan
    if pool_mask is not None and self.dynamic_pool_mode in ('factor', 'both'):
        values.loc[~pool_mask, 'factor_value'] = np.nan
    if targets is not None:
        targets_clean = pd.DataFrame({col: targets[col].to_numpy() for col in _BAR_KEYS})
        values = targets_clean.merge(values, on=_BAR_KEYS, validate='one_to_one')
    if key:
        self._save_to_cache(_wide_bar_values(values), key)
    if self._ashare_panel and raw.attrs:
        values.attrs.update(raw.attrs)
    return carry_factor_inputs(values, declared)


def _wide_bar_values(values):
    wide = values.pivot(index='timestamp_utc', columns='instrument_id', values='factor_value')
    return wide.rename_axis(index='date')


def _calculate_panel_from_raw(self, raw: pd.DataFrame, targets: pd.DataFrame, force_recalculate, input_hash) -> pd.DataFrame:
    if input_hash is not None:
        input_hash.update(bytes.fromhex(frame_digest(raw)))
    self.last_raw_data = raw
    result = targets[_BAR_KEYS].copy()
    empty = result.iloc[:0].assign(factor_value=pd.Series(dtype=float))
    if raw.empty:
        return empty

    declared = capture_factor_inputs(self)
    key = _window_cache_key(self, raw, result, declared)
    cached = self._load_from_cache(key) if key and not force_recalculate else None
    if cached is None:
        if self.pit_enabled:
            raw = self._apply_pit_adjustment(raw)
        values = self._normalize_factor_dataframe(self.calculate_factor(raw), raw)
        if values.empty:
            return empty
    else:
        values = cached
    target_dates = _panel_dates(self, targets)
    panel = values.reindex(index=pd.DatetimeIndex(target_dates.unique()))
    result['factor_value'] = [panel.at[day, inst] if inst in panel.columns else np.nan
                              for day, inst in zip(target_dates, targets.instrument_id)]
    if key and cached is None:
        selected = result.assign(date=target_dates).pivot(index='date', columns='instrument_id', values='factor_value')
        self._save_to_cache(selected, key)
    return carry_factor_inputs(result, declared)


def _calculate_panel_window(self, targets, force_recalculate, input_hash) -> pd.DataFrame:
    raw = self._get_raw_data_for_factor()
    return _calculate_panel_from_raw(self, raw, targets, force_recalculate, input_hash)


def _pit_replay_slot_values(self, clock, targets, *, force_recalculate=False, remember=False,
                            calculate=True, read_slot_bars=None) -> pd.DataFrame:
    """Reference PIT Replay: re-read the history as known at each emitted Bar's availability."""
    bar = self._frequency_route.bar_grid
    values, diagonals, coverage, window_bars = [], [], {}, None
    has_input_fp = calculate and self.slot.slot_data_fingerprint in (None, slot_market_db_identity(self.slot))
    has_revision, _ = self._slot_execution_bindings()[4].slot_has_historical_revision(self)
    replay_mod = self._slot_replay_module()
    use_slice = replay_mod.supports_prefix_pit_slice(self, has_revision=has_revision) and not targets.empty
    immutable_sha256: str | None = None
    bar_reader, panel_prefetched = read_slot_bars or _read_slot_bars_uncached, None
    if use_slice:
        max_cutoff = targets[_AVAILABLE].max()
        full_window = clock.loc[clock[_AVAILABLE].le(max_cutoff)]
        if read_slot_bars is None:
            prefetched, full_grid = replay_mod.build_prefetched_bar_reader(
                self, full_window, max_cutoff, read_uncached_fn=_read_slot_bars_uncached,
                metadata_for_fn=_metadata_for, raw_coverage_attrs_fn=_raw_coverage_attrs, eager=bar)
            if bar:
                if prefetched is not None:
                    bar_reader = prefetched
                    if has_input_fp:
                        immutable_sha256 = frame_digest(full_grid)
            else:
                panel_prefetched = prefetched
        elif bar and has_input_fp:
            _, prefetched_grid, _ = bar_reader(self, expected=full_window, as_of=max_cutoff)
            immutable_sha256 = frame_digest(prefetched_grid)
        elif not bar:
            panel_prefetched = read_slot_bars

    input_hash = hashlib.sha256() if has_input_fp and immutable_sha256 is None else None
    with _using_prefetched_bars(self, panel_prefetched):
        for cutoff, target in targets.groupby(_AVAILABLE, sort=True):
            window = clock.loc[clock[_AVAILABLE].le(cutoff)]
            self._slot_input_window = (window, cutoff)
            try:
                if not bar:
                    values.append(_calculate_panel_window(self, target, force_recalculate, input_hash))
                else:
                    window_bars, raw, calendars = bar_reader(self)
                    take = pd.DataFrame({col: target[col].to_numpy() for col in _BAR_KEYS})
                    if remember:
                        raw_no_attrs = raw.copy(deep=False)
                        raw_no_attrs.attrs = {}
                        diagonals.append(take.merge(raw_no_attrs, on=_BAR_KEYS, validate='one_to_one'))
                        _merge_raw_coverage(coverage, window_bars.attrs)
                    if calculate:
                        if input_hash is not None:
                            input_hash.update(bytes.fromhex(frame_digest(raw)))
                        _remember_market_bars(self, window_bars, raw, calendars)
                        values.append(_bar_window_values(self, raw, force_recalculate, targets=take))
            finally:
                del self._slot_input_window
    if remember:
        if diagonals:
            grid = pd.concat(diagonals, ignore_index=True).sort_values(['instrument_id', 'timestamp_utc'])
            bars = grid.loc[grid.observed].drop(columns='observed').reset_index(drop=True)
            bars.attrs = {**window_bars.attrs, **_raw_coverage_attrs(coverage)}
            grid.attrs = bars.attrs.copy()
        else:
            bars, grid, calendars = bar_reader(self, expected=clock)
        _remember_market_bars(self, bars, grid.reset_index(drop=True), calendars)

    result = pd.concat(values, ignore_index=True) if values else targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
    provenance = window_factor_input_fingerprint(values)
    if immutable_sha256 is not None:
        provenance['factor_input_sha256'] = immutable_sha256
    elif input_hash is not None:
        provenance['factor_input_sha256'] = input_hash.hexdigest()
    result.attrs['factor_input_fingerprint'] = provenance
    return result


def causal_slot_values(self, clock, *, targets=None, force_recalculate=False, remember=False,
                       calculate=True, execution_mode: str | None = None, bindings: tuple | None = None) -> pd.DataFrame:
    """Compute causal Slot factor values using pre-read cache and tiered execution modes."""
    resolved = bindings if bindings is not None else self._slot_execution_bindings()
    return resolved[5].dispatch_causal_slot_values(
        self, clock, clock if targets is None else targets, bindings=resolved, read_slot_bars=_read_slot_bars,
        remember_market_bars=_remember_market_bars, pool_mask_fn=_pool_mask, panel_dates_fn=_panel_dates,
        pit_replay_fn=_pit_replay_slot_values, force_recalculate=force_recalculate, remember=remember,
        calculate=calculate, execution_mode=execution_mode)


def _get_market_factor_values(self, force_recalculate: bool = False) -> pd.DataFrame:
    from utils.contracts.factor_bridge import bar_factor_frame, incomplete_bar_keys, mask_incomplete_bars, session_daily_frame
    bar = self._frequency_route.bar_grid
    if self._ashare_panel and getattr(self, 'pit_enabled', False):
        values = run_ashare_pit_bar_values(self, force_recalculate, bar_keys=_BAR_KEYS, env={
            'read_slot_bars': _read_slot_bars, 'remember': _remember_market_bars, 'window_cache_key': _window_cache_key, 'wide_bar_values': _wide_bar_values, 'adjust_grid': adjust_signal_grid_prices, 'raw_coverage_attrs': _raw_coverage_attrs, 'bar_factor_frame': bar_factor_frame, 'frame_digest': frame_digest, 'slot_identity': slot_market_db_identity, 'capture_inputs': capture_factor_inputs, 'carry_inputs': carry_factor_inputs, 'bar_window_values': _bar_window_values, 'no_adj_ids': _no_adjustment_instruments})
    elif self._ashare_panel:
        raw = self._fetch_market_bars()
        digest = frame_digest(raw) if self.slot.slot_data_fingerprint in (None, slot_market_db_identity(self.slot)) else None
        values = _bar_window_values(self, raw, force_recalculate)
        if digest is not None: values.attrs['factor_input_fingerprint']['factor_input_sha256'] = digest
    else:
        clock = self._slot_clock()
        values = causal_slot_values(self, clock, force_recalculate=force_recalculate, remember=bar)
    if bar and _session_rollup(self):
        grid = self.market_bar_grid
        panel = session_daily_frame(mask_incomplete_bars(values, incomplete_bar_keys(grid)), grid)
    elif bar:
        panel = _wide_bar_values(values)
        panel.attrs['incomplete_bar_keys'] = incomplete_bar_keys(self.market_bar_grid)
    else:
        keyed = clock.merge(values, on=_BAR_KEYS, how='inner', validate='one_to_one')
        panel = panel_slot_values(self, keyed)
        if self.use_dynamic_pool and self.dynamic_pool_mode in ('factor', 'both'):
            panel = self._apply_dynamic_pool_to_factor_df(panel)
    panel.attrs.update(values.attrs)
    return panel


def panel_slot_values(self, keyed: pd.DataFrame) -> pd.DataFrame:
    if self._frequency_route.bar_grid and not _session_rollup(self):
        return _wide_bar_values(keyed)
    dates = _panel_dates(self, keyed)
    if _session_rollup(self):
        from utils.contracts.factor_bridge import session_daily_frame
        return session_daily_frame(keyed[[*_BAR_KEYS, 'factor_value']], keyed)
    return keyed.assign(date=dates).pivot(index='date', columns='instrument_id', values='factor_value').rename_axis(columns='code')


def get_bar_factor_frame(self, force_recalculate: bool = False) -> pd.DataFrame:
    """Return UTC factor keys with unavailable source-Bar values masked."""
    from utils.contracts.factor_bridge import bar_factor_frame, mask_incomplete_bars
    if not self._frequency_route.bar_grid or _session_rollup(self):
        raise ValueError('get_bar_factor_frame requires minute Bar output')
    panel = self._get_market_factor_values(force_recalculate)
    values = bar_factor_frame(panel)
    aligned = self.market_bar_grid[_BAR_KEYS].merge(values, on=_BAR_KEYS, how='left', validate='one_to_one')
    return mask_incomplete_bars(aligned, panel.attrs['incomplete_bar_keys']).sort_values(_BAR_KEYS).reset_index(drop=True)


def _uses_factor_adjusted_pricing(self) -> bool:
    slot = getattr(self, 'slot', None)
    return bool(self._ashare_panel or getattr(slot, 'adjustment_policy', None) == 'dynamic_pit' or getattr(slot, 'uses_factor_adjusted_pricing', False))


def _slot_factor_column(self) -> str:
    """Resolve factor column via Slot/feed contract on declarative slots; preserve legacy A-share override."""
    return self.pit_factor_column if self._ashare_panel else 'factor'


def _prepared_execution_grid(self, price_type: str, *, adjusted: bool = True) -> tuple[pd.DataFrame, dict]:
    _, grid, calendars = _read_slot_bars(self, execution=True)
    factor_column, use_slot_factor = _slot_factor_column(self), _uses_factor_adjusted_pricing(self)
    if adjusted and not self._ashare_panel and use_slot_factor and not grid.empty:
        from utils.price_adjustment import ADJUSTABLE_PRICE_FIELDS, _no_adjustment_instruments
        no_adj = _no_adjustment_instruments(grid)
        has_adj = bool((~grid['instrument_id'].isin(no_adj)).any()) if (no_adj and 'instrument_id' in grid.columns) else True
        if has_adj and factor_column not in grid.columns and price_type in (*ADJUSTABLE_PRICE_FIELDS, 'volume'):
            raise ValueError(f'pit_factor_column_missing: {factor_column!r}')
    grid = adjust_execution_grid_prices(grid, price_type=price_type, pit_enabled=self.pit_enabled, factor_column=factor_column, ashare_panel=use_slot_factor, adjusted=adjusted)
    attrs = dict(grid.attrs)
    price = grid[price_type].where(grid['is_complete'].eq(True)) if 'is_complete' in grid else grid[price_type]
    grid = grid.assign(**{price_type: price.where(_pool_mask(self, grid)) if self.use_dynamic_pool else price})
    grid.attrs = attrs
    return grid, calendars


def execution_panel(self, price_type: str, period: int | None = None, *, adjusted: bool = True) -> pd.DataFrame:
    """Compute moves on each instrument's full execution clock, including absent Bars."""
    grid, _ = _prepared_execution_grid(self, price_type, adjusted=adjusted)
    values = grid.assign(factor_value=grid[price_type])
    if period is not None and not _session_rollup(self):
        values['factor_value'] = grid[price_type].groupby(grid.instrument_id, sort=False).shift(-period) / grid[price_type] - 1
    wide = panel_slot_values(self, values)
    result = wide.shift(-period) / wide - 1 if period is not None and _session_rollup(self) else wide
    result.attrs[PRICE_ADJUSTED_ATTR] = bool(grid.attrs.get(PRICE_ADJUSTED_ATTR, False))
    return result


def get_session_daily_pricing(self, *, adjusted: bool = True) -> pd.Series:
    """Return MultiIndex(asset, date) prices bound to the Session calendar."""
    from utils.contracts.factor_bridge import session_daily_pricing
    if not self._frequency_route.bar_grid:
        raise ValueError('Session pricing requires minute Bar input')
    grid, calendars = _prepared_execution_grid(self, 'close', adjusted=adjusted)
    return session_daily_pricing(grid, calendars, adjusted=adjusted, pit_enabled=self.pit_enabled, factor_column=_slot_factor_column(self), ashare_panel=_uses_factor_adjusted_pricing(self))


def register_bar_factor_evaluator(callback) -> None:
    """Register the callback used by FactorBase.evaluate_bar_factor."""
    global _BAR_FACTOR_EVALUATOR
    _BAR_FACTOR_EVALUATOR = callback


def evaluate_bar_factor(self, **evaluator_options):
    """Label and evaluate using the same read snapshot and explicit mode."""
    if _BAR_FACTOR_EVALUATOR is None:
        import importlib
        mod = importlib.import_module('backtest_and_analysis.time_series.evaluator')
        if _BAR_FACTOR_EVALUATOR is None: register_bar_factor_evaluator(mod._evaluate_bar_factor_snapshot)
    factors = self.get_bar_factor_frame()
    if self._ashare_panel:
        execution = self.market_bars
        bars = execution.drop(columns='factor_value', errors='ignore').merge(factors, on=_BAR_KEYS, how='left', validate='many_to_one')
        bars.attrs = dict(execution.attrs)
        return _BAR_FACTOR_EVALUATOR(self, bars, factors=None, **evaluator_options)
    factors = factors.merge(self.market_bars[_BAR_KEYS], on=_BAR_KEYS, validate='one_to_one')
    execution, grid, _ = _read_slot_bars(self, execution=True)
    for name, missing in [('volume', 0), ('source', self.slot_id), ('data_version', 'unversioned')]:
        grid[name] = grid[name].fillna(missing)
    grid['is_complete'] = grid.observed & grid.get('is_complete', grid.observed).eq(True)
    grid.attrs = execution.attrs.copy()
    return _BAR_FACTOR_EVALUATOR(self, grid, factors=factors, **evaluator_options)
