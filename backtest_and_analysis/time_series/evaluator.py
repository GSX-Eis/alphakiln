"""Explicit time-series and same-timestamp cross-sectional Bar evaluation.

IC uses average ranks. Full-sample time-series quantiles are descriptive;
overlapping returns never imply unadjusted statistical significance.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from backtest_and_analysis.evaluation import (
    EvaluationEngine, IntervalUsability, evaluate_interval_usability,
)
from backtest_and_analysis.evaluation.cross_section import (
    _adaptive_usability_inputs,
    _resolved_usability_horizon,
    _usability_sizes,
)
from backtest_and_analysis.evaluation.engine import DescriptiveSample, _validate_hac_lag
from backtest_and_analysis.evaluation.kernels import _validate_direction
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.portfolio_metrics import (
    _resolve_horizon_1, aggregate_time_series_portfolio_metrics,
    compute_cross_section_portfolio_metrics, compute_time_series_portfolio_metrics,
)
from backtest_and_analysis.evaluation.quantiles import Standardization, _validate_standardization, fit_quantiles
from backtest_and_analysis.evaluation.split import SplitConfig, SplitEvaluation
from backtest_and_analysis.evaluation.time_series import (
    _validate_block_length_for_horizon, _validate_bootstrap_options,
)
from backtest_and_analysis.evaluation.types import (
    CrossSectionResult, PortfolioMetrics, ReturnUnit, TimeSeriesResult,
)

from utils.market_db.guards import require_single_market_db
from utils.market_db.identity import slot_market_db_identity

from .contracts import (
    EXCLUSION_PRIORITY, ContractValidationError, DuplicateKeyError,
    _duration, _frame_columns, _mask_unavailable_factor_values, _numeric_column, _text_column,
    _validate_aligned_factor_frame, validate_bar_frame,
)
from .inference import (
    BarTrialFamily, _SelectionWindow, _SlotEvaluationGrid, _bar_panel, _record_trials, _selection_window,
    build_bar_splits, reconcile_cs_session_dates,
)
from .labels import BarReturnLabeler, LABEL_COLUMNS, _grid, _normalize_bar_horizons

if TYPE_CHECKING:
    from utils.session_calendar import SessionCalendar
    from utils.slots import ExecutionProfile, MarketSlot


RESULT_SCHEMA_VERSION = 'bar_evaluation.v2'
SLOT_RETURN_COLUMNS = ('entry_return_price', 'exit_return_price')
LABEL_KEY = ['instrument_id', 'frequency', 'horizon_bars', 'signal_timestamp']
EXCLUSION_COLUMNS = [reason.value for reason in EXCLUSION_PRIORITY]
_PARALLEL_LABEL_ROWS = 1_000_000
COUNT_COLUMNS = ['total_count', 'valid_count', 'excluded_count', 'exclusion_counts',
                 'nonzero_exclusion_counts']
QUANTILE_META = ['requested_quantiles', 'actual_quantiles', 'quantile_status',
                 'quantile_scope', 'descriptive_only']
QUANTILE_VALUES = ['mean_return_pct', 'median_return_pct', 'positive_ratio']
TS_QUANTILE_COLUMNS = ['instrument_id', 'frequency', 'horizon_bars', 'quantile',
                       *QUANTILE_META, 'sample_count', *QUANTILE_VALUES]
CS_QUANTILE_COLUMNS = ['frequency', 'horizon_bars', 'quantile', 'requested_quantiles',
                       'min_actual_quantiles', 'max_actual_quantiles', 'quantile_status',
                       'quantile_scope', 'descriptive_only', 'cross_section_count',
                       'total_sample_count', *QUANTILE_VALUES]
TS_IC_COLUMNS = ['scope', 'instrument_id', 'frequency', 'horizon_bars', *COUNT_COLUMNS,
                 'spearman_ic', 'ic_status', 'non_overlapping_ic', 'non_overlapping_count',
                 'non_overlapping_status', *QUANTILE_META, 'mean_spearman_ic',
                 'median_spearman_ic', 'mean_non_overlapping_ic', 'median_non_overlapping_ic',
                 'instrument_count', 'valid_instrument_count', 'valid_non_overlapping_instrument_count']
CS_IC_COLUMNS = ['frequency', 'horizon_bars', *COUNT_COLUMNS, 'mean_ic', 'median_ic',
                 'std_ic', 'icir', 'positive_ic_ratio', 'total_cross_sections',
                 'valid_cross_sections', 'excluded_cross_sections',
                 'insufficient_cross_section_count', 'constant_factor_cross_section_count',
                 'constant_return_cross_section_count', 'mean_valid_instruments',
                 'median_valid_instruments', 'ic_status']
CS_COLUMNS = ['frequency', 'horizon_bars', 'signal_timestamp', *COUNT_COLUMNS,
              'valid_instruments', 'spearman_ic', 'cs_status', *QUANTILE_META]


ICInferenceKey = tuple[str, int, str | None]


@dataclass
class EvaluationResult:
    """Standard Bar tables and optional calendar-grid inference from one evaluation."""
    analysis_mode: str
    per_bar_labels: pd.DataFrame
    ic_by_horizon: pd.DataFrame
    quantile_stats: pd.DataFrame
    exclusion_summary: dict[str, Any]
    cross_sections: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=CS_COLUMNS))
    data_identity: dict[str, Any] = field(default_factory=dict)
    calendar_identity: dict[str, Any] = field(default_factory=dict)
    ic_inference: dict[ICInferenceKey, IntervalUsability] = field(default_factory=dict)
    splits: dict[str, dict[str, Any]] = field(default_factory=dict)
    trial_ledger: dict[str, Any] | None = None
    portfolio_metrics: list[dict[str, Any]] = field(default_factory=list)


def _mode(value: str | None, expected: str | None = None) -> str:
    if not isinstance(value, str) or value not in ('time_series', 'cross_sectional') or (
            expected is not None and value != expected):
        raise ContractValidationError('analysis_mode must explicitly specify '
                                      + (expected or 'time_series or cross_sectional'))
    return value


def _integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 2:
        raise ContractValidationError(f'{name} must be an integer >= 2')
    return int(value)


@dataclass(frozen=True)
class _LabelGroup:
    frequency: str
    horizon: int
    times: pd.DatetimeIndex
    instruments: np.ndarray
    assets: pd.Index
    factor: np.ndarray
    returns: np.ndarray
    reasons: np.ndarray


@dataclass(frozen=True)
class _PreparedLabels:
    frame: pd.DataFrame
    assets: pd.Index
    frequencies: pd.Index
    order: np.ndarray | None
    times: pd.DatetimeIndex
    keys: tuple[np.ndarray, np.ndarray, np.ndarray]
    factor: np.ndarray
    returns: np.ndarray
    reasons: np.ndarray

    def canonical_frame(self) -> pd.DataFrame:
        columns = (*LABEL_COLUMNS, 'factor_value', *[name for name in SLOT_RETURN_COLUMNS if name in self.frame])
        frame = self.frame
        if tuple(frame.columns) != columns:
            frame = frame.loc[:, list(columns)]
        frame = frame.copy() if self.order is None else frame.take(self.order)
        frame.index = pd.RangeIndex(len(frame))
        return frame

    def groups(self, *, by_instrument: bool = False) -> Iterator[_LabelGroup]:
        instruments, frequencies, horizons = self.keys
        if not len(horizons):
            return
        changes = np.flatnonzero((instruments[1:] != instruments[:-1])
                                 | (frequencies[1:] != frequencies[:-1])
                                 | (horizons[1:] != horizons[:-1])) + 1
        boundaries = np.r_[0, changes, len(horizons)]
        spans: dict[tuple[int, int, int], list[slice]] = {}
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            key = (int(frequencies[start]), int(horizons[start]), int(instruments[start]) if by_instrument else -1)
            spans.setdefault(key, []).append(slice(start, end))
        for (frequency, horizon, _), pieces in sorted(spans.items()):
            if len(spans) == 1:
                take = slice(None)
            elif len(pieces) == 1:
                take = pieces[0]
            else:
                take = np.concatenate([np.arange(piece.start, piece.stop) for piece in pieces])
            yield _LabelGroup(self.frequencies[frequency], horizon, self.times[take],
                              instruments[take], self.assets, self.factor[take],
                              self.returns[take], self.reasons[take])

    def identity(self) -> dict[str, Any]:
        return dict(instruments=sorted(self.assets.tolist()), frequencies=sorted(self.frequencies.tolist()),
                    sources=[], data_versions=[], raw_coverage_start_utc=None,
                    raw_coverage_end_utc=None)


def _contract_codes(column: pd.Series, allowed: list[str], message: str) -> np.ndarray:
    try:
        codes, values = pd.factorize(column.to_numpy(copy=False), size_hint=len(allowed))
        lookup = pd.Index(allowed).get_indexer(values)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(message) from exc
    if (lookup < 0).any():
        raise ContractValidationError(message)
    # A missing input has code -1 and indexes the last element.
    return np.r_[lookup.astype(np.int8), np.int8(-1)][codes]


def _canonical_order(keys: tuple[np.ndarray, ...]) -> np.ndarray | None:
    # Ignore constant keys when ordering; an interleaved timestamp × horizon
    # rectangle can be transposed without sorting millions of equal keys.
    active = tuple(key for key in keys if len(key) and not np.all(key == key[0]))
    size = len(keys[0])
    if not active:
        if size > 1:
            raise DuplicateKeyError(f'duplicate label keys: {LABEL_KEY}')
        return None
    if len(active) == 2 and active[0] is keys[2]:
        horizons, timestamps = active
        stride = int(np.argmax(timestamps != timestamps[0]))
        if 1 < stride < size and size % stride == 0:
            grid = timestamps.reshape(-1, stride)
            pattern = horizons[:stride]
            if (np.all(grid[:, 1:] == grid[:, :1]) and np.all(grid[1:, 0] > grid[:-1, 0])
                    and np.all(pattern[1:] > pattern[:-1])
                    and np.all(horizons.reshape(-1, stride) == pattern)):
                return np.arange(size).reshape(-1, stride).T.ravel()
    same = np.ones(max(0, size - 1), dtype=bool)
    descending = np.zeros_like(same)
    for key in active:
        descending |= same & (key[1:] < key[:-1])
        same &= key[1:] == key[:-1]
    if same.any():
        raise DuplicateKeyError(f'duplicate label keys: {LABEL_KEY}')
    if not descending.any():
        return None
    order = np.lexsort(active[::-1])
    same.fill(True)
    for key in active:
        ordered = key[order]
        same &= ordered[1:] == ordered[:-1]
    if same.any():
        raise DuplicateKeyError(f'duplicate label keys: {LABEL_KEY}')
    return order


def _attach_factor_values(labels: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    values = _validate_aligned_factor_frame(factors)[['timestamp_utc', 'instrument_id', 'factor_value']]
    fv = values['factor_value']
    if isinstance(fv.dtype, np.dtype) and fv.dtype.kind in 'iu':
        # Preserve exact integer values across left-join unmatched keys (avoid float64 promotion).
        values = values.assign(
            factor_value=pd.arrays.IntegerArray(fv.to_numpy(), np.zeros(len(fv), dtype=bool)),
        )
    return labels.reset_index(drop=True).drop(columns='factor_value', errors='ignore').merge(
        values.rename(columns={'timestamp_utc': 'signal_timestamp'}),
        on=['signal_timestamp', 'instrument_id'], how='left', validate='many_to_one')


def _prepare(labels: pd.DataFrame, factors: pd.DataFrame | None, *, minimum_offset: int = 1) -> _PreparedLabels:
    _frame_columns(labels, LABEL_COLUMNS)
    frame = labels
    for name in ('signal_timestamp', 'signal_available_at'):
        times = frame[name]
        if (not isinstance(times.dtype, pd.DatetimeTZDtype)
                or str(times.dt.tz) not in ('UTC', 'Etc/UTC') or times.isna().any()):
            raise ContractValidationError(f'{name} must have UTC datetime dtype and no NaT')
    text_keys = []
    for name in ('instrument_id', 'frequency'):
        try:
            codes, values = pd.factorize(frame[name].to_numpy(copy=False), sort=True, size_hint=64)
        except (TypeError, ValueError) as exc:
            raise ContractValidationError(f'{name} must contain nonempty strings') from exc
        if (codes < 0).any():
            raise ContractValidationError(f'{name} must contain nonempty strings')
        _text_column(pd.Series(values, name=name))
        if len(values) == 1:
            codes = np.broadcast_to(np.int8(0), codes.shape)
        text_keys.append((codes, pd.Index(values, name=name)))
    if factors is not None:
        frame = _attach_factor_values(frame, factors)
    _frame_columns(frame, ('factor_value',))
    # The labeler's empty contract table has object value columns; normalize only empties.
    if frame.empty:
        frame = frame.copy()
        for name in ('factor_value', 'return_pct'):
            frame[name] = frame[name].astype('float64')
    times = pd.DatetimeIndex(frame.signal_timestamp).as_unit('ns')
    (instrument_codes, assets), (frequency_codes, frequencies) = text_keys
    for frequency in frequencies:
        _duration(frequency)
    for name in ('horizon_bars', 'entry_offset_bars'):
        column = frame[name]
        minimum = minimum_offset if name == 'entry_offset_bars' else 1
        if pd.api.types.is_integer_dtype(column.dtype):
            invalid = column.hasnans or (not column.empty and column.min() < minimum)
        else:
            invalid = any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v < minimum
                          for v in column)
        if invalid:
            raise ContractValidationError(f'{name} must contain '+
                                          ('positive integers' if minimum else 'nonnegative integers'))
    horizons = frame.horizon_bars.to_numpy()
    keys = (instrument_codes, frequency_codes, horizons, times.asi8)
    order = _canonical_order(keys)
    status_codes = _contract_codes(frame.status, ['excluded', 'valid'], 'status must be valid or excluded')
    if (status_codes < 0).any():
        raise ContractValidationError('status must be valid or excluded')
    valid = status_codes == 1
    reason_codes = _contract_codes(
        frame.exclusion_reason, EXCLUSION_COLUMNS, 'status and exclusion_reason disagree',
    )
    if np.any(valid != (reason_codes < 0)):
        raise ContractValidationError('status and exclusion_reason disagree')
    values = _numeric_column(frame.factor_value)
    returns = _numeric_column(frame.return_pct)
    if np.isinf(values).any() or np.any(valid & ~np.isfinite(values)):
        raise ContractValidationError('valid labels require finite factor_value; excluded may have NaN')
    if np.any(valid & ~np.isfinite(returns)):
        raise ContractValidationError('valid labels require finite return_pct')
    dtype = frame.factor_value.dtype
    if pd.api.types.is_integer_dtype(dtype) and len(frame):
        native = frame.factor_value.to_numpy(dtype=getattr(dtype, 'numpy_dtype', dtype), na_value=0)
        if int(native.min()) < -(2**53) or int(native.max()) > 2**53:
            values = native
    if order is not None:
        if len(assets) > 1:
            instrument_codes = instrument_codes[order]
        if len(frequencies) > 1:
            frequency_codes = frequency_codes[order]
        times, horizons = times.take(order), horizons[order]
        reason_codes, values, returns = reason_codes[order], values[order], returns[order]
    return _PreparedLabels(frame, assets, frequencies, order, times, (instrument_codes, frequency_codes, horizons),
                           values, returns, reason_codes)


def _counts(reasons: np.ndarray) -> dict[str, Any]:
    counts = dict(zip(EXCLUSION_COLUMNS, np.bincount(reasons[reasons >= 0],
                                                     minlength=len(EXCLUSION_COLUMNS)).tolist(), strict=True))
    return _count_summary(len(reasons), counts)


def _count_summary(total: int, counts: dict[str, int]) -> dict[str, Any]:
    excluded = sum(counts.values())
    return dict(total_count=total, valid_count=total - excluded, excluded_count=excluded,
                exclusion_counts=counts, nonzero_exclusion_counts={k: v for k, v in counts.items() if v})


@dataclass(frozen=True)
class _ObservedLabels:
    panel: EvaluationPanel
    observed: np.ndarray
    row_codes: np.ndarray
    asset_codes: np.ndarray


def _observed_panel(group: _LabelGroup) -> _ObservedLabels:
    times = group.times
    starts = np.r_[0, np.flatnonzero(group.instruments[1:] != group.instruments[:-1]) + 1]
    assets = group.assets.take(group.instruments[starts])
    widths = np.diff(starts, append=len(times))
    width = widths[0]
    dense = len(assets) == 1 or (
        np.all(widths == width) and np.all(times.asi8.reshape(-1, width) == times.asi8[:width])
    )
    if len(assets) == 1:
        row = np.arange(width, dtype=np.int32 if width <= np.iinfo(np.int32).max else np.int64)
        col = np.broadcast_to(np.int8(0), row.shape)
    else:
        col = np.repeat(np.arange(len(assets)), widths)
        if dense:
            row = np.tile(np.arange(width), len(assets))
            times = times[:width]
        else:
            row, times = times.factorize(sort=True)
    index = pd.MultiIndex(levels=[times, assets], codes=[row, col],
                          names=['signal_timestamp', 'instrument_id'], verify_integrity=False)
    shape = (len(times), len(assets))
    valid = group.reasons < 0
    values = group.factor
    if dense:
        paired = np.ascontiguousarray(valid.reshape(len(assets), -1).T)
        factor = np.ascontiguousarray(values.reshape(len(assets), -1).T)
        returns = np.ascontiguousarray(group.returns.reshape(len(assets), -1).T)
        observed = np.ones(shape, dtype=bool)
    else:
        factor = np.full(shape, np.nan if values.dtype.kind not in 'iu' else 0, dtype=values.dtype)
        returns = np.full(shape, np.nan)
        factor[row, col] = values
        returns[row, col] = group.returns
        observed = np.zeros(shape, dtype=bool)
        observed[row, col] = True
        paired = np.zeros(shape, dtype=bool)
        paired[row, col] = valid
        returns[~paired] = np.nan
    panel = EvaluationPanel(
        times, assets, factor, {group.horizon: returns}, {group.horizon: paired},
        index, pd.Index(['factor', group.horizon]),
    )
    return _ObservedLabels(panel, observed, row, col)


def _scheduled_group_slices(
    group: _LabelGroup, observed: _ObservedLabels, calendar_identity: Mapping[str, Any] | None,
    *, declared_calendars: Mapping[str | None, SessionCalendar] | None = None, by_availability: bool,
) -> tuple[dict[str | None, SessionCalendar], list[tuple[str, pd.DatetimeIndex, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    times, assets = group.times, observed.panel.assets
    calendars = _calendars_from_identity(calendar_identity, declared_calendars=declared_calendars) if calendar_identity and not times.empty else {}
    view = calendar_identity.get('view', 'ETH') if calendar_identity else 'ETH'
    bucket_strategy = calendar_identity.get('bucket_strategy') if calendar_identity else None
    starts = np.r_[0, np.flatnonzero(group.instruments[1:] != group.instruments[:-1]) + 1]
    widths = np.diff(starts, append=len(times))
    slices = []
    for col, asset in enumerate(assets):
        s = slice(int(starts[col]), int(starts[col] + widths[col]))
        sig_times, factor_c, ret_c, reason_c = times[s], group.factor[s], group.returns[s], group.reasons[s]
        elig_c = np.isfinite(factor_c) & (reason_c != 0)  # EXCLUSION_PRIORITY[0] is FACTOR_MISSING.
        valid_c = (reason_c < 0) & np.isfinite(ret_c)
        cal = calendars.get(asset, calendars.get(None)) if calendars else None
        axis, owners = sig_times, None
        if cal is not None and not sig_times.empty:
            from utils.time_axis import Frequency

            first, last = sig_times.min(), sig_times.max()
            grid_end = last
            if Frequency.parse(group.frequency).kind == 'week':
                try:
                    owner_sess = cal.session_at(last, view)
                except ValueError:
                    owner_sess = None
                owner_day = (
                    owner_sess.session_date
                    if owner_sess is not None
                    else last.tz_convert(cal.timezone).strftime('%Y-%m-%d')
                )
                week = cal._week_on(owner_day, view)
                if week and week[-1].segments:
                    grid_end = max(last, week[-1].segments[-1][0])
            try:
                g_starts, g_ends, g_owners = _grid(cal, group.frequency, first, grid_end, view, bucket_strategy)
                keep = (g_starts >= first) & (g_starts <= last)
                g_starts, g_ends, g_owners = g_starts[keep], g_ends[keep], g_owners[keep]
                pos = g_starts.get_indexer(sig_times)
            except (KeyError, ValueError):
                pos = np.empty(0, dtype=np.intp)
            if len(pos) == len(sig_times) and (pos >= 0).all():
                axis = g_ends if by_availability else g_starts
                owners = np.asarray(g_owners, dtype=object)
                n = len(axis)
                fac_out = np.full(n, np.nan if factor_c.dtype.kind not in 'iu' else 0, dtype=factor_c.dtype)
                ret_out = np.full(n, np.nan, dtype=np.float64)
                val_out = np.zeros(n, dtype=bool)
                elig_out = np.zeros(n, dtype=bool)
                fac_out[pos], ret_out[pos], val_out[pos], elig_out[pos] = factor_c, ret_c, valid_c, elig_c
                slices.append((asset, axis, owners, fac_out, ret_out, val_out, elig_out))
                continue
        slices.append((asset, axis, owners, factor_c, ret_c, valid_c, elig_c))
    return calendars, slices


def _portfolio_annual_trading_days(
    calendars: Mapping[str | None, object],
    assets: Iterable[str],
    frequency: str = '1d',
) -> float | None:
    from utils.session_calendar import calendar_annual_periods
    from utils.time_axis import Frequency

    parsed = Frequency.parse(frequency)
    if parsed.kind == 'month':
        raise ValueError(f'Unsupported frequency for portfolio annualization: {frequency!r}')
    if parsed.is_valid:
        eff_freq: str | Frequency = parsed
    else:
        try:
            Frequency.contract_duration(frequency)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Unsupported frequency for portfolio annualization: {frequency!r}') from exc
        eff_freq = '1d'
    if None in calendars:
        return calendar_annual_periods(calendars[None], eff_freq)
    bases = {calendar_annual_periods(calendars.get(asset), eff_freq) for asset in assets}
    # Keep the portfolio default for mixed bases, independently of session-date conflicts.
    return next(iter(bases)) if len(bases) == 1 else None


def _scheduled_cs_portfolio(
    group: _LabelGroup, observed: _ObservedLabels, calendar_identity: Mapping[str, Any] | None,
    *, declared_calendars: Mapping[str | None, SessionCalendar] | None = None,
) -> PortfolioMetrics:
    assets = observed.panel.assets
    calendars, slices = _scheduled_group_slices(
        group, observed, calendar_identity, declared_calendars=declared_calendars, by_availability=True,
    )
    grid = pd.DatetimeIndex([], tz='UTC')
    per_asset_owners: list[tuple[pd.DatetimeIndex, np.ndarray | None]] = []
    for _, axis, owners, *_ in slices:
        grid = axis if grid.empty else (grid if axis.equals(grid) else grid.union(axis))
        per_asset_owners.append((axis, owners))
    shape = (len(grid), len(assets))
    fac_cols: list[np.ndarray] = []
    ret_mat, val_mat, elig_mat = np.full(shape, np.nan), np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    for col, (_, axis, _, fac, ret, val, elig) in enumerate(slices):
        aligned = axis.equals(grid)
        rows = slice(None) if aligned else grid.get_indexer(axis)
        col_arr = np.full(len(grid), np.nan if fac.dtype.kind not in 'iu' else 0, dtype=fac.dtype)
        col_arr[rows] = fac
        fac_cols.append(col_arr)
        ret_mat[rows, col], val_mat[rows, col], elig_mat[rows, col] = ret, val, elig
    has_h1 = group.horizon == 1
    returns = {1: ret_mat} if has_h1 else {}
    valid = {1: val_mat} if has_h1 else {}
    panel = EvaluationPanel(
        grid, assets, np.column_stack(fac_cols) if fac_cols else np.empty((0, 0)), returns, valid,
        pd.MultiIndex.from_product([grid, assets]), pd.Index(['factor', *returns]),
    )
    session_dates, session_calendar_conflict = reconcile_cs_session_dates(
        grid, per_asset_owners, declared=bool(calendar_identity),
    )
    return compute_cross_section_portfolio_metrics(
        panel, eligible=elig_mat, direction=1, return_unit='percent',
        session_dates=session_dates, session_calendar_conflict=session_calendar_conflict,
        annual_trading_days=_portfolio_annual_trading_days(calendars, assets, frequency=group.frequency),
    )


def _scheduled_ts_portfolio_rows(
    group: _LabelGroup, observed: _ObservedLabels, calendar_identity: Mapping[str, Any] | None,
    *, declared_calendars: Mapping[str | None, SessionCalendar] | None = None,
) -> list[dict[str, Any]]:
    calendars, slices = _scheduled_group_slices(
        group, observed, calendar_identity, declared_calendars=declared_calendars, by_availability=False,
    )
    has_h1 = group.horizon == 1
    records: list[tuple[str, PortfolioMetrics, pd.DatetimeIndex, np.ndarray, set[str], np.ndarray, np.ndarray]] = []
    for asset, axis, owners, fac, ret, val, elig in sorted(slices, key=lambda item: str(item[0])):
        returns = {1: ret[:, None]} if has_h1 else {}
        valid = {1: val[:, None]} if has_h1 else {}
        panel_a = EvaluationPanel(
            axis, pd.Index([asset]), fac[:, None], returns, valid,
            pd.MultiIndex.from_product([axis, [asset]]), pd.Index(['factor', *returns]),
        )
        ts_a = compute_time_series_portfolio_metrics(
            panel_a, eligible=elig[:, None], directional_signal=panel_a.factor, direction=1,
            expected_grid=np.ones((len(axis), 1), dtype=bool), return_unit='percent', session_dates=owners,
            annual_trading_days=_portfolio_annual_trading_days(calendars, (asset,), frequency=group.frequency),
        )
        inst_pm = ts_a.instruments[asset]
        dates_arr = owners if owners is not None else axis.strftime('%Y-%m-%d').to_numpy(dtype=object)
        pnl_dates = {str(d) for d in dates_arr[val & elig]} if has_h1 else set()
        if inst_pm.count_series is not None and inst_pm.count_series.granularity == 'period':
            long_arr = np.asarray(inst_pm.count_series.long_count, dtype=np.intp)
            short_arr = np.asarray(inst_pm.count_series.short_count, dtype=np.intp)
        else:
            long_arr, short_arr = ((fac > 0) & elig).astype(np.intp), ((fac < 0) & elig).astype(np.intp)
        records.append((asset, inst_pm, axis, dates_arr, pnl_dates, long_arr, short_arr))
    return [{'split': 'full', 'frequency': group.frequency, **r[1].to_dict()} for r in records] + [
        {'split': 'full', 'frequency': group.frequency, **_merge_ts_portfolio_summary(records).to_dict()}
    ]


def _portfolio_horizons_by_frequency(groups: Iterable[_LabelGroup]) -> dict[str, int]:
    by_freq: dict[str, list[int]] = {}
    for group in groups:
        by_freq.setdefault(group.frequency, []).append(group.horizon)
    return {freq: (1 if 1 in horizons else horizons[0]) for freq, horizons in by_freq.items()}


_TableStatistics = tuple[_LabelGroup, _ObservedLabels, TimeSeriesResult | CrossSectionResult]


def _quantile_meta(count: int, n_bins: int, occupied: int, requested: int, constant: bool) -> dict[str, Any]:
    actual = max(occupied, int(n_bins == 1)) if count >= 2 else 0
    if count < 2:
        status = 'insufficient_samples'
    elif n_bins == 0 and constant:
        status = 'constant_factor'
    elif actual < 2:
        status = 'unable_to_form_quantiles'
    else:
        status = 'reduced_quantiles' if actual < requested else 'ok'
    return dict(requested_quantiles=requested, actual_quantiles=actual, quantile_status=status,
                quantile_scope='full_sample_descriptive_only', descriptive_only=True)


def _data_identity(bars: pd.DataFrame | None, labels: pd.DataFrame) -> dict[str, Any]:
    frame = bars if bars is not None else labels
    return dict(instruments=sorted(frame.instrument_id.unique().tolist()),
                frequencies=sorted(frame.frequency.unique().tolist()),
                sources=sorted(frame.source.unique().tolist()) if 'source' in frame else [],
                data_versions=sorted(frame.data_version.unique().tolist()) if 'data_version' in frame else [],
                raw_coverage_start_utc=(bars.attrs.get('raw_coverage_start_utc', bars.timestamp_utc.min())
                                        if bars is not None else None),
                raw_coverage_end_utc=(bars.attrs.get('raw_coverage_end_utc', bars.timestamp_utc.max())
                                      if bars is not None else None))


class TimeSeriesEvaluator:
    """Compute each instrument/frequency/horizon independently, then aggregate ICs."""

    def __init__(self, *, analysis_mode: str | None = None, min_ic_samples: int = 3,
                 n_quantiles: int = 5) -> None:
        self.analysis_mode = _mode(analysis_mode, 'time_series')
        self.min_ic_samples = _integer(min_ic_samples, 'min_ic_samples')
        self.n_quantiles = _integer(n_quantiles, 'n_quantiles')

    def evaluate(self, per_bar_labels: pd.DataFrame,
                 factors: pd.DataFrame | None = None) -> EvaluationResult:
        return self._evaluate_with_calendars(per_bar_labels, factors)

    def _evaluate_with_calendars(
        self,
        per_bar_labels: pd.DataFrame,
        factors: pd.DataFrame | None = None,
        *,
        declared_calendars: Mapping[str | None, SessionCalendar] | None = None,
    ) -> EvaluationResult:
        prepared = _prepare(per_bar_labels, factors)
        return self._result(
            prepared,
            dict(per_bar_labels.attrs.get('calendar_identity', {})),
            declared_calendars=declared_calendars,
        )

    def _result(self, prepared: _PreparedLabels, calendar_identity: dict[str, Any],
                tables: Iterable[_TableStatistics] | None = None,
                *, declared_calendars: Mapping[str | None, SessionCalendar] | None = None) -> EvaluationResult:
        rows, quantiles, portfolio_rows = [], [], []
        ic_inference = {}
        groups = list(prepared.groups()) if tables is None else []
        if tables is not None:
            evaluated = [(*self._group_rows(*table), []) for table in tables]
            canonical_frame = prepared.canonical_frame()
        else:
            portfolio_horizons = _portfolio_horizons_by_frequency(groups)
            tasks = [(group, group.horizon == portfolio_horizons[group.frequency]) for group in groups]
            run = lambda item: self._evaluate_group(
                item[0], calendar_identity=calendar_identity,
                declared_calendars=declared_calendars, compute_portfolio=item[1],
            )
            if len(groups) > 1 and len(prepared.frame) >= _PARALLEL_LABEL_ROWS:
                with ThreadPoolExecutor(max_workers=min(4, len(groups))) as executor:
                    pending = executor.map(run, tasks)
                    # The table can be materialized while independent array kernels run.
                    canonical_frame = prepared.canonical_frame()
                    evaluated = list(pending)
            else:
                evaluated = [run(item) for item in tasks]
                canonical_frame = prepared.canonical_frame()
        for group_rows, group_quantiles, inference, pm_rows in evaluated:
            rows.extend(group_rows)
            quantiles.extend(group_quantiles)
            ic_inference.update(inference)
            portfolio_rows.extend(pm_rows)
        rows.sort(key=lambda row: (row['instrument_id'], row['frequency'], row['horizon_bars']))
        quantiles.sort(key=lambda row: (row['instrument_id'], row['frequency'], row['horizon_bars'], row['quantile']))
        details = pd.DataFrame(rows, columns=TS_IC_COLUMNS)
        for (frequency, horizon), group in details.groupby(['frequency', 'horizon_bars'], sort=True):
            full = group.spearman_ic.dropna()
            sampled = group.non_overlapping_ic.dropna()
            counts = _count_summary(int(group.total_count.sum()), {
                name: sum(counts[name] for counts in group.exclusion_counts) for name in EXCLUSION_COLUMNS
            })
            rows.append(dict(scope='multi_instrument_summary', instrument_id='__ALL__',
                             frequency=frequency, horizon_bars=int(horizon), **counts,
                             mean_spearman_ic=float(full.mean()), median_spearman_ic=float(full.median()),
                             mean_non_overlapping_ic=float(sampled.mean()),
                             median_non_overlapping_ic=float(sampled.median()),
                             instrument_count=len(group), valid_instrument_count=len(full),
                             valid_non_overlapping_instrument_count=len(sampled),
                             ic_status='ok' if len(full) else 'no_valid_instruments'))
        return EvaluationResult(self.analysis_mode, canonical_frame, pd.DataFrame(rows, columns=TS_IC_COLUMNS),
                                pd.DataFrame(quantiles, columns=TS_QUANTILE_COLUMNS), _counts(prepared.reasons),
                                data_identity=prepared.identity(),
                                calendar_identity=calendar_identity,
                                ic_inference=ic_inference,
                                portfolio_metrics=portfolio_rows)

    def _evaluate_group(
        self, group: _LabelGroup, *, calendar_identity: Mapping[str, Any] | None = None,
        declared_calendars: Mapping[str | None, SessionCalendar] | None = None, compute_portfolio: bool = False,
    ) -> tuple[list[dict], list[dict], dict[ICInferenceKey, IntervalUsability], list[dict[str, Any]]]:
        observed = _observed_panel(group)
        panel = observed.panel
        statistics = EvaluationEngine('time_series', frequency='bar').evaluate(
            panel, expected_grid=observed.observed, signal_valid=panel.valid[group.horizon],
            min_samples=self.min_ic_samples, n_quantiles=self.n_quantiles, block_length=group.horizon,
            all_non_overlapping_phases=False, return_diagnostics=False, portfolio_diagnostics=False,
        ).splits['full'].statistics
        pm_rows: list[dict[str, Any]] = []
        if compute_portfolio:
            pm_rows = _scheduled_ts_portfolio_rows(
                group, observed, calendar_identity, declared_calendars=declared_calendars,
            )
        return *self._group_rows(group, observed, statistics), pm_rows

    def _group_rows(self, group: _LabelGroup, observed: _ObservedLabels, statistics: TimeSeriesResult) -> tuple[
        list[dict], list[dict], dict[ICInferenceKey, IntervalUsability],
    ]:
        rows, quantiles, ic_inference = [], [], {}
        horizon = group.horizon
        panel, asset_codes = observed.panel, observed.asset_codes
        offsets = np.r_[0, np.flatnonzero(asset_codes[1:] != asset_codes[:-1]) + 1, len(asset_codes)]
        for column, instrument in enumerate(panel.assets):
            identity = dict(instrument_id=instrument, frequency=group.frequency, horizon_bars=horizon)
            instrument_stats = statistics.horizons[horizon].instruments[instrument]
            ic = instrument_stats.ic
            ic_inference[group.frequency, horizon, instrument] = evaluate_interval_usability(
                instrument_stats.bootstrap, point_estimate=ic.values[0], point_reason=ic.reasons[0],
            )
            phase = instrument_stats.non_overlapping_ic[0]
            buckets = [(bucket, stats) for bucket, stats in instrument_stats.returns_by_bucket.items()
                       if stats.n_samples]
            n_bins = statistics.quantiles.n_bins[column]
            asset_slice = slice(offsets[column], offsets[column + 1])
            constant = False
            if n_bins == 0 and ic.counts[0] >= 2:
                values = group.factor[asset_slice][group.reasons[asset_slice] < 0]
                constant = bool(np.all(values == values[0]))
            meta = _quantile_meta(ic.counts[0], n_bins, len(buckets), self.n_quantiles, constant)
            asset_counts = _counts(group.reasons[asset_slice])
            rows.append(dict(scope='per_instrument', **identity, **asset_counts,
                             spearman_ic=ic.values[0], ic_status=ic.reasons[0] or 'ok',
                             non_overlapping_ic=phase.values[0], non_overlapping_count=int(phase.counts[0]),
                             non_overlapping_status=phase.reasons[0] or 'ok', **meta))
            if meta['actual_quantiles'] >= 2:
                for number, (bucket, stats) in enumerate(buckets, 1):
                    members = statistics.quantiles.labels[:, column] == bucket
                    returns = panel.returns[horizon][members, column]
                    quantiles.append(dict(**identity, **meta, quantile=number, sample_count=stats.n_samples,
                                          mean_return_pct=stats.mean, median_return_pct=stats.p50,
                                          positive_ratio=float((returns > 0).mean())))
        return rows, quantiles, ic_inference


def _union_utc_grid(parts: list[pd.DatetimeIndex]) -> pd.DatetimeIndex:
    if len(parts) == 1:
        grid = parts[0].as_unit('ns')
        return grid if grid.is_monotonic_increasing and grid.is_unique else grid.sort_values().unique()
    merged = parts[0]
    for extra in parts[1:]:
        merged = merged.union(extra)
    return merged.as_unit('ns')


def _matching_declared_calendar(
    declared: SessionCalendar | None,
    *,
    name: str,
    digest: str,
    options: Mapping[str, Any],
) -> SessionCalendar | None:
    if (
        declared is None
        or declared.calendar_id != name
        or declared.calendar_hash != digest
        or 'daily_anchor' in options
        or 'custom_sessions' in options
        or declared.start.date().isoformat() != options['start_date']
        or declared.end.date().isoformat() != options['end_date']
        or declared.rth_reference_calendar != options['rth_reference_calendar']
    ):
        return None
    return declared


def _calendars_from_identity(
    identity: Mapping[str, Any],
    *,
    declared_calendars: Mapping[str | None, SessionCalendar] | None = None,
) -> dict[str | None, SessionCalendar]:
    from utils.session_calendar import SessionCalendar, VERIFIED_XSHG

    raw_calendars = identity.get('calendars')
    if raw_calendars is not None:
        if not isinstance(raw_calendars, Mapping) or not raw_calendars:
            return {}
        if any(
            not isinstance(spec, Mapping)
            or not isinstance(spec.get('calendar_id'), str)
            or not isinstance(spec.get('calendar_hash'), str)
            for spec in raw_calendars.values()
        ):
            return {}
        if _calendar_mapping_hash(raw_calendars) != identity.get('calendar_hash'):
            return {}
        specs: Mapping[str | None, Mapping[str, Any]] = raw_calendars
    else:
        specs = {None: identity}

    allowed = {'start_date', 'end_date', 'rth_reference_calendar', 'daily_anchor', 'custom_sessions'}
    required = {'start_date', 'end_date', 'rth_reference_calendar'}
    calendars: dict[str | None, SessionCalendar] = {}
    for instrument, spec in specs.items():
        name = spec.get('calendar_id')
        digest = spec.get('calendar_hash')
        options = spec.get('schedule')
        if (
            not isinstance(name, str) or not name.strip()
            or not isinstance(digest, str)
            or not isinstance(options, Mapping)
            or not (required <= options.keys())
            or bool(options.keys() - allowed)
        ):
            return {}
        calendar = (
            _matching_declared_calendar(
                declared_calendars.get(instrument),
                name=name,
                digest=digest,
                options=options,
            )
            if declared_calendars is not None
            else None
        )
        if calendar is None:
            try:
                calendar = (
                    SessionCalendar.from_pmc(options['start_date'], options['end_date'])
                    if name == VERIFIED_XSHG
                    else SessionCalendar(name, **options)
                )
            except (KeyError, OSError, RuntimeError, TypeError, ValueError):
                return {}
            if calendar.calendar_hash != digest:
                return {}
        calendars[instrument] = calendar
    return calendars


def _reconstruct_declared_bar_grid(
    group: _LabelGroup, observed: _ObservedLabels, calendar_identity: Mapping[str, Any] | None,
    *, declared_calendars: Mapping[str | None, SessionCalendar] | None = None,
) -> tuple[pd.DatetimeIndex | None, bool]:
    """Reconstruct declared Bar grid from calendar_identity; return (None, False) if unverifiable."""
    if not calendar_identity:
        return None, True
    view = calendar_identity.get('view')
    if view not in ('ETH', 'RTH'):
        return None, False
    bucket_strategy = calendar_identity.get('bucket_strategy')
    if bucket_strategy is not None and (not isinstance(bucket_strategy, str) or not bucket_strategy.strip()):
        return None, False
    observed_times = observed.panel.datetimes
    if observed_times.empty:
        return None, False

    from utils.time_axis import BarSchedule, Frequency
    from utils.time_axis.schedule import _daily_session_arrays

    calendars = _calendars_from_identity(calendar_identity, declared_calendars=declared_calendars)
    if not calendars:
        return None, False
    asset_cals = [calendars.get(asset, calendars.get(None)) for asset in observed.panel.assets]
    if any(cal is None for cal in asset_cals):
        return None, False
    unique_cals = list({id(cal): cal for cal in asset_cals}.values())
    try:
        parsed = Frequency.parse(group.frequency)
    except ValueError:
        return None, False
    if not parsed.is_valid:
        return None, False

    if parsed.kind == 'session':
        anchor_parts, open_parts, close_parts = [], [], []
        for cal in unique_cals:
            days = cal.sessions(cal.start, cal.end).strftime('%Y-%m-%d')
            try:
                _, opens, closes, anchors = _daily_session_arrays(cal, view, days, include_anchors=True)
            except (ValueError, KeyError):
                return None, False
            if anchors is not None and len(anchors):
                anchor_parts.append(anchors)
                open_parts.append(opens)
                close_parts.append(closes)
        candidates = [
            _union_utc_grid(parts) for parts in (anchor_parts, open_parts, close_parts) if parts
        ]
    elif parsed.kind == 'week':
        anchor_parts, open_parts, close_parts = [], [], []
        strat = bucket_strategy
        for cal in unique_cals:
            try:
                schedule = BarSchedule(cal, parsed, view=view, bucket_strategy=strat)
            except ValueError:
                return None, False
            anchors, opens, closes = [], [], []
            for day in cal.sessions(cal.start, cal.end):
                session = cal.session_on(day.strftime('%Y-%m-%d'), view)
                slots = schedule.for_session(session) if session is not None else None
                if slots is not None and not slots.empty:
                    try:
                        anchors.append(cal._session_anchor(session))
                    except ValueError:
                        pass
                    opens.append(slots.start_utc.iloc[0])
                    closes.append(slots.end_utc.iloc[0])
            if anchors:
                anchor_parts.append(pd.DatetimeIndex(anchors, tz='UTC'))
            if opens:
                open_parts.append(pd.DatetimeIndex(opens, tz='UTC'))
                close_parts.append(pd.DatetimeIndex(closes, tz='UTC'))
        candidates = [
            _union_utc_grid(parts) for parts in (anchor_parts, open_parts, close_parts) if parts
        ]
    else:
        start_parts, end_parts = [], []
        for cal in unique_cals:
            try:
                slots = BarSchedule(cal, parsed, view=view, bucket_strategy=bucket_strategy).session_slots()
            except ValueError:
                return None, False
            if not slots.empty:
                start_parts.append(pd.DatetimeIndex(slots.start_utc))
                end_parts.append(pd.DatetimeIndex(slots.end_utc))
        candidates = [_union_utc_grid(parts) for parts in (start_parts, end_parts) if parts]

    for grid in candidates:
        if len(grid) and observed_times.isin(grid).all():
            return grid, True
    return None, False


class BarCrossSectionalEvaluator:
    """Rank instruments within each timestamp, then aggregate equally over time."""

    def __init__(self, *, analysis_mode: str | None = None, n_quantiles: int = 5,
                 min_cross_section_size: int = 3) -> None:
        self.analysis_mode = _mode(analysis_mode, 'cross_sectional')
        self.n_quantiles = _integer(n_quantiles, 'n_quantiles')
        self.min_cross_section_size = _integer(min_cross_section_size, 'min_cross_section_size')

    def evaluate(self, per_bar_labels: pd.DataFrame,
                 factors: pd.DataFrame | None = None) -> EvaluationResult:
        return self._evaluate_with_calendars(per_bar_labels, factors)

    def _evaluate_with_calendars(
        self,
        per_bar_labels: pd.DataFrame,
        factors: pd.DataFrame | None = None,
        *,
        declared_calendars: Mapping[str | None, SessionCalendar] | None = None,
    ) -> EvaluationResult:
        require_single_market_db(per_bar_labels, factors)
        prepared = _prepare(per_bar_labels, factors)
        calendar_identity = dict(per_bar_labels.attrs.get('calendar_identity', {}))
        sizes_by_key: dict[tuple[str, int], np.ndarray] = {}
        portfolio_rows: list[dict[str, Any]] = []
        tables = list(self._evaluate_groups(
            prepared,
            calendar_identity=calendar_identity,
            sizes_by_key=sizes_by_key,
            declared_calendars=declared_calendars,
            portfolio_rows=portfolio_rows,
        ))
        return self._result(
            prepared, calendar_identity, tables,
            sizes_by_key=sizes_by_key, portfolio_metrics=portfolio_rows,
        )

    def _evaluate_groups(
        self,
        prepared: _PreparedLabels,
        *,
        calendar_identity: Mapping[str, Any] | None = None,
        sizes_by_key: dict[tuple[str, int], np.ndarray] | None = None,
        declared_calendars: Mapping[str | None, SessionCalendar] | None = None,
        portfolio_rows: list[dict[str, Any]] | None = None,
    ) -> Iterator[_TableStatistics]:
        engine = EvaluationEngine('cross_sectional', frequency='bar')
        groups = list(prepared.groups())
        portfolio_horizons = _portfolio_horizons_by_frequency(groups)
        for group in groups:
            observed = _observed_panel(group)
            panel = observed.panel
            statistics = engine.evaluate(
                panel, signal_valid=panel.valid[group.horizon],
                min_samples=self.min_cross_section_size, n_quantiles=self.n_quantiles, hac_lag=0,
                signal_diagnostics=False, return_diagnostics=False, portfolio_diagnostics=False,
            ).splits['full'].statistics
            if portfolio_rows is not None and group.horizon == portfolio_horizons[group.frequency]:
                cs_pm = _scheduled_cs_portfolio(
                    group, observed, calendar_identity, declared_calendars=declared_calendars,
                )
                portfolio_rows.append({'split': 'full', 'frequency': group.frequency, **cs_pm.to_dict()})
            horizon_res = statistics.horizons[group.horizon]
            expected_times, grid_verified = _reconstruct_declared_bar_grid(
                group, observed, calendar_identity, declared_calendars=declared_calendars,
            )
            if grid_verified:
                if expected_times is not None:
                    positions = expected_times.get_indexer(observed.panel.datetimes)
                    ic_vals = np.full(len(expected_times), np.nan, dtype=np.float64)
                    counts = np.zeros(len(expected_times), dtype=np.intp)
                    ic_vals[positions] = horizon_res.ic.values
                    counts[positions] = horizon_res.ic.counts
                    aligned_arrays = (ic_vals, counts)
                else:
                    aligned_arrays = None
                hac, sizes = _adaptive_usability_inputs(
                    horizon_res, group.horizon, 'bar', aligned_arrays=aligned_arrays,
                )
                if hac is not horizon_res.hac:
                    statistics = replace(statistics, horizons={
                        **statistics.horizons,
                        group.horizon: replace(horizon_res, hac=hac),
                    })
                    if sizes_by_key is not None:
                        sizes_by_key[group.frequency, group.horizon] = sizes
            yield group, observed, statistics

    def _result(self, prepared: _PreparedLabels, calendar_identity: dict[str, Any],
                tables: Iterable[_TableStatistics], *,
                sizes_by_key: Mapping[tuple[str, int], np.ndarray] | None = None,
                portfolio_metrics: list[dict[str, Any]] | None = None) -> EvaluationResult:
        sections, rows, aggregates = [], [], []
        ic_inference = {}
        for group, observed, statistics in tables:
            frequency, horizon = group.frequency, group.horizon
            panel, row_codes = observed.panel, observed.row_codes
            result = statistics.horizons[horizon]
            counts = result.ic.counts
            reasons = pd.Series(result.ic.reasons, index=panel.datetimes)
            cs_status = reasons.fillna("ok").replace({"insufficient_samples": "insufficient_cross_section"})
            statuses = cs_status.value_counts()
            n_bins = statistics.quantiles.n_bins
            occupied = result.bucket_counts > 0
            enough = counts >= self.min_cross_section_size
            actual = np.where(enough, np.maximum(occupied.sum(axis=1), n_bins == 1), 0)
            quantile_status = np.select(
                [~enough, (n_bins == 0) & reasons.eq("constant_factor"), actual < 2,
                 actual < self.n_quantiles],
                ["insufficient_samples", "constant_factor", "unable_to_form_quantiles", "reduced_quantiles"],
                default="ok",
            )
            total = np.bincount(row_codes, minlength=len(panel.datetimes))
            excluded = group.reasons >= 0
            reason_codes = group.reasons[excluded]
            by_reason = pd.DataFrame(
                np.bincount(row_codes[excluded] * len(EXCLUSION_COLUMNS) + reason_codes,
                            minlength=len(total) * len(EXCLUSION_COLUMNS)).reshape(len(total), -1),
                columns=EXCLUSION_COLUMNS,
            ).to_dict("records")
            sections.append(pd.DataFrame({
                "frequency": frequency, "horizon_bars": horizon, "signal_timestamp": panel.datetimes,
                "total_count": total, "valid_count": counts, "excluded_count": total - counts,
                "exclusion_counts": by_reason,
                "nonzero_exclusion_counts": [{k: v for k, v in row.items() if v} for row in by_reason],
                "valid_instruments": counts, "spearman_ic": result.ic.values, "cs_status": cs_status.to_numpy(),
                "requested_quantiles": self.n_quantiles, "actual_quantiles": actual,
                "quantile_status": quantile_status, "quantile_scope": "cross_sectional_time_aggregated",
                "descriptive_only": False,
            }, columns=CS_COLUMNS))
            # Group corresponding occupied buckets directly on the time axis.
            bucket_numbers = np.where(occupied & (actual >= 2)[:, None], occupied.cumsum(axis=1), 0)
            for number in range(1, int(bucket_numbers.max(initial=0)) + 1):
                row, bucket = np.nonzero(bucket_numbers == number)
                returns = pd.Series(result.bucket_returns[row, bucket], copy=False)
                quantile_counts = actual[row]
                aggregates.append(dict(
                    frequency=frequency, horizon_bars=horizon, quantile=number,
                    cross_section_count=len(row), total_sample_count=int(result.bucket_counts[row, bucket].sum()),
                    mean_return_pct=float(returns.mean()), median_return_pct=float(returns.median()),
                    positive_ratio=float((returns > 0).mean()), requested_quantiles=self.n_quantiles,
                    min_actual_quantiles=int(quantile_counts.min()), max_actual_quantiles=int(quantile_counts.max()),
                    quantile_scope='cross_sectional_time_aggregated', descriptive_only=False,
                    quantile_status='ok' if np.all(quantile_counts == self.n_quantiles) else 'reduced_quantiles',
                ))
            summary = result.ic_summary
            sizes = (
                sizes_by_key[frequency, horizon]
                if sizes_by_key is not None and (frequency, horizon) in sizes_by_key
                else _usability_sizes(result.ic, result.hac)
            )
            ic_inference[frequency, horizon, None] = evaluate_interval_usability(
                result.hac,
                point_estimate=summary.mean,
                point_reason=None if np.isfinite(summary.mean) else summary.reason,
                horizon=_resolved_usability_horizon(horizon, "bar"),
                cross_section_sizes=sizes,
                ic_method=statistics.ic_method,
            )
            status = ('ok' if summary.n_valid else
                      statuses.index[0] if len(statuses) == 1 else 'no_valid_cross_sections')
            rows.append(dict(frequency=frequency, horizon_bars=horizon, **_counts(group.reasons),
                             mean_ic=summary.mean, median_ic=summary.median, std_ic=summary.sample_std,
                             icir=summary.icir, positive_ic_ratio=summary.positive_fraction,
                             total_cross_sections=len(counts), valid_cross_sections=summary.n_valid,
                             excluded_cross_sections=len(counts) - summary.n_valid,
                             insufficient_cross_section_count=int(statuses.get('insufficient_cross_section', 0)),
                             constant_factor_cross_section_count=int(statuses.get('constant_factor', 0)),
                             constant_return_cross_section_count=int(statuses.get('constant_return', 0)),
                             mean_valid_instruments=float(counts.mean()),
                             median_valid_instruments=float(np.median(counts)), ic_status=status))
        section_frame = pd.concat(sections, ignore_index=True) if sections else pd.DataFrame(columns=CS_COLUMNS)
        return EvaluationResult(self.analysis_mode, prepared.canonical_frame(), pd.DataFrame(rows, columns=CS_IC_COLUMNS),
                                pd.DataFrame(aggregates, columns=CS_QUANTILE_COLUMNS), _counts(prepared.reasons),
                                cross_sections=section_frame, data_identity=prepared.identity(),
                                calendar_identity=calendar_identity,
                                ic_inference=ic_inference,
                                portfolio_metrics=list(portfolio_metrics or []))


def _merge_ts_portfolio_summary(
    records: list[tuple[str, PortfolioMetrics, pd.DatetimeIndex, np.ndarray, set[str], np.ndarray, np.ndarray]],
) -> PortfolioMetrics:
    inst_map = {inst_id: pm for inst_id, pm, *_ in records}
    all_pnl_dates = {d for _, _, _, _, pnl_dates, _, _ in records for d in pnl_dates}
    has_h1 = records[0][1].status != 'horizon_1_not_present'
    union_times = records[0][2]
    session_series = pd.Series(records[0][3], index=records[0][2], dtype=object)
    conflict = False
    for _, _, times, dates, *_ in records[1:]:
        if not times.equals(union_times):
            union_times = union_times.union(times)
        part = pd.Series(dates, index=times, dtype=object)
        common = session_series.index.intersection(part.index)
        if not common.empty and not session_series.loc[common].equals(part.loc[common]):
            conflict = True
        session_series = session_series.combine_first(part)
    union_dates = session_series.reindex(union_times).to_numpy(dtype=object) if (len(union_times) and not conflict) else np.empty(0, dtype=object)
    if conflict or (len(union_dates) > 1 and np.any(union_dates[:-1] > union_dates[1:])):
        # Multi-calendar summary preserves per-instrument calendar owners for PnL/yearly
        # and compresses overlapping-timestamp daily_mean counts by UTC date.
        union_dates = union_times.strftime('%Y-%m-%d').to_numpy(dtype=object)
    total_long, total_short = np.zeros(len(union_times), dtype=np.intp), np.zeros(len(union_times), dtype=np.intp)
    for _, _, times, _, _, long_arr, short_arr in records:
        if len(times):
            pos = slice(None) if times.equals(union_times) else union_times.get_indexer(times)
            total_long[pos] += long_arr
            total_short[pos] += short_arr
    return aggregate_time_series_portfolio_metrics(
        inst_map, all_pnl_dates=all_pnl_dates, long_count=total_long, short_count=total_short,
        datetimes=union_times, session_dates=union_dates, has_horizon_1=has_h1,
    ).summary


def _evaluate_bar_groups(
    prepared: _PreparedLabels, evaluator: TimeSeriesEvaluator | BarCrossSectionalEvaluator, *,
    labeler: BarReturnLabeler | _SlotEvaluationGrid, window: _SelectionWindow, options: dict[str, Any],
    family: BarTrialFamily | None, factor_id: str, publish_turnover: bool = False,
    return_unit: ReturnUnit = 'percent',
) -> EvaluationResult:
    selection_split, split = window
    if family is not None:
        family._validate_evaluation_window(window)
    if split is not None and prepared.frame.empty:
        raise ContractValidationError('Both train and oos require at least one scheduled signal')

    mode = evaluator.analysis_mode
    time_series = mode == 'time_series'
    engine = EvaluationEngine(mode, 'bar')
    calendars = labeler.calendar if isinstance(labeler.calendar, Mapping) else {None: labeler.calendar}
    groups: dict[tuple[str, str | None], list[_LabelGroup]] = {}
    for group in prepared.groups(by_instrument=time_series):
        instrument = group.assets[group.instruments[0]] if time_series else None
        groups.setdefault((group.frequency, instrument), []).append(group)
    tables: list[_TableStatistics] = []
    cs_portfolio_rows: list[dict[str, Any]] = []
    ts_portfolio_records: dict[tuple[str, str], list[tuple[str, PortfolioMetrics, pd.DatetimeIndex, np.ndarray, set[str], np.ndarray, np.ndarray]]] = {}

    def evaluate_groups() -> Iterator[tuple[str, str | None, dict[str, SplitEvaluation]]]:
        keys = ['frequency', 'instrument_id'] if time_series else 'frequency'
        for key, labels in prepared.frame.groupby(keys):
            frequency, instrument = key if time_series else (key, None)
            (
                panel, expected, signal_valid, clock, entries, exits,
                session_dates, session_calendar_conflict, session_dates_resolver,
            ) = _bar_panel(
                labels, labeler, frequency, scheduled_exits=split is not None, by_availability=not time_series,
            )
            observed = [(group, _observed_panel(group)) for group in groups[frequency, instrument]]
            # Start-time sections and close-time sections share point IC only when
            # the clocks define a one-to-one mapping, including truncated session Bars.
            close_by_start = None
            if not time_series:
                clocks = labels[['signal_timestamp', 'signal_available_at']].drop_duplicates()
                if clocks.signal_timestamp.is_unique and clocks.signal_available_at.is_unique:
                    close_by_start = clocks.set_index('signal_timestamp').signal_available_at
            samples = {
                group.horizon: DescriptiveSample(
                    table.panel, table.observed,
                    None if close_by_start is None else pd.DatetimeIndex(
                        close_by_start.reindex(table.panel.datetimes)),
                )
                for group, table in observed
            }
            if split is not None and not time_series and None not in calendars:
                annualization = dict(
                    annual_trading_days_resolver=partial(
                        _portfolio_annual_trading_days, calendars, frequency=frequency,
                    )
                )
            else:
                annualization = dict(
                    annual_trading_days=_portfolio_annual_trading_days(
                        calendars, panel.assets, frequency=frequency,
                    )
                )
            evaluation = engine.evaluate(
                panel, split=split, expected_grid=expected, signal_valid=signal_valid,
                signal_available_at=clock, entry_timestamps=entries, exit_timestamps=exits,
                descriptive_samples=samples, return_unit=return_unit, session_dates=session_dates,
                **annualization,
                **({
                    'session_calendar_conflict': session_calendar_conflict,
                    'session_dates_resolver': session_dates_resolver,
                } if not time_series else {}),
                **options,
            )
            tables.extend((group, table, evaluation.descriptive[group.horizon]) for group, table in observed)
            h1 = _resolve_horizon_1(panel.returns)
            train_fit = None
            if time_series and split is not None and options.get('standardization') is not None:
                train_idx = panel.datetimes.get_indexer(evaluation.splits['train'].statistics.datetimes)
                train_elig = expected[train_idx] & signal_valid[train_idx] & np.isfinite(panel.factor[train_idx])
                train_fit = fit_quantiles(panel.factor[train_idx], panel.assets, train_elig, n_quantiles=options['n_quantiles'], direction=options['direction'], standardization=options['standardization'])
            for split_name, split_eval in evaluation.splits.items():
                pm = split_eval.statistics.portfolio_metrics
                if pm is None:
                    continue
                if not time_series:
                    cs_portfolio_rows.append({'split': split_name, 'frequency': frequency, **pm.to_dict()})
                    continue
                inst_pm, split_times = pm.instruments[instrument], split_eval.statistics.datetimes
                split_rows = slice(None) if len(split_times) == len(panel.datetimes) else panel.datetimes.get_indexer(split_times)
                split_dates = session_dates[split_rows]
                valid_pnl_dates = {str(d) for d in split_dates[split_eval.valid[h1][:, 0]]} if h1 is not None else set()
                if inst_pm.count_series is not None and inst_pm.count_series.granularity == 'period':
                    long_arr, short_arr = np.asarray(inst_pm.count_series.long_count, dtype=np.intp), np.asarray(inst_pm.count_series.short_count, dtype=np.intp)
                elif not len(split_times):
                    long_arr = short_arr = np.empty(0, dtype=np.intp)
                else:
                    elig_s = expected[split_rows, 0] & signal_valid[split_rows, 0] & np.isfinite(panel.factor[split_rows, 0])
                    sig = (panel.factor[split_rows, 0] if train_fit is None else train_fit.directional_signal(panel.factor[split_rows])[:, 0]) * options.get('direction', 1)
                    long_arr, short_arr = ((sig > 0) & elig_s).astype(np.intp), ((sig < 0) & elig_s).astype(np.intp)
                ts_portfolio_records.setdefault((split_name, frequency), []).append((instrument, inst_pm, split_times, split_dates, valid_pnl_dates, long_arr, short_arr))
            yield frequency, instrument, evaluation.splits

    reports = build_bar_splits(
        evaluate_groups(), horizons=labeler.horizons, mode=mode, split=split, publish_turnover=publish_turnover,
    )
    result = evaluator._result(prepared, dict(prepared.frame.attrs.get('calendar_identity', {})), tables)
    result.splits = reports
    split_order = {'full': 0, 'train': 1, 'oos': 2}
    if not time_series:
        result.portfolio_metrics = sorted(cs_portfolio_rows, key=lambda row: (split_order[row['split']], row['frequency']))
    else:
        for split_name, frequency in sorted(ts_portfolio_records, key=lambda k: (split_order[k[0]], k[1])):
            records = sorted(ts_portfolio_records[split_name, frequency], key=lambda item: str(item[0]))
            result.portfolio_metrics.extend({'split': split_name, 'frequency': frequency, **inst_pm.to_dict()} for _, inst_pm, *_ in records)
            result.portfolio_metrics.append({'split': split_name, 'frequency': frequency, **_merge_ts_portfolio_summary(records).to_dict()})
    if family is not None:
        _record_trials(family, reports[selection_split]['horizons'],
                       keys=tuple((factor_id, h) for h in labeler.horizons), mode=mode, window=window)
        result.trial_ledger = family.report()
    return result


def _calendar_spec(calendar: SessionCalendar) -> dict[str, Any]:
    return dict(
        calendar_id=calendar.calendar_id, calendar_hash=calendar.calendar_hash,
        schedule=dict(start_date=calendar.start.date().isoformat(), end_date=calendar.end.date().isoformat(),
                      rth_reference_calendar=calendar.rth_reference_calendar),
    )


def _calendar_mapping_hash(calendars: Mapping[str, Mapping[str, Any]]) -> str:
    hashes = {spec['calendar_hash'] for spec in calendars.values()}
    if len(hashes) == 1:
        return next(iter(hashes))
    identities = {key: {name: spec[name] for name in ('calendar_id', 'calendar_hash')}
                  for key, spec in calendars.items()}
    return hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()


def _prepare_bar_evaluation(
    labeler: BarReturnLabeler | _SlotEvaluationGrid | None, *, analysis_mode: str | None, n_quantiles: int,
    min_ic_samples: int, min_cross_section_size: int,
    split: SplitConfig | Mapping[str, str | pd.Timestamp] | None = None,
    bootstrap: Mapping[str, Any] | None = None, hac_lag: int | Literal['auto'] | None = None,
    direction: int | None = None, standardization: Standardization | None = None,
    calibration_scenario: str | None = None, trial_selection: Mapping[str, Any] | None = None,
    factor_id: str = 'factor_value', trial_family: BarTrialFamily | None = None,
    diagnostics: bool = False,
) -> tuple[TimeSeriesEvaluator | BarCrossSectionalEvaluator, _SelectionWindow, BarTrialFamily | None]:
    mode = _mode(analysis_mode)
    evaluator = (TimeSeriesEvaluator(analysis_mode=mode, n_quantiles=n_quantiles,
                                     min_ic_samples=min_ic_samples) if mode == 'time_series' else
                 BarCrossSectionalEvaluator(analysis_mode=mode, n_quantiles=n_quantiles,
                                             min_cross_section_size=min_cross_section_size))
    if not isinstance(diagnostics, bool) or (diagnostics and mode != 'time_series'):
        raise ContractValidationError('diagnostics must be a boolean and requires time_series when enabled')
    for name, value, supported in (
        ('bootstrap', bootstrap, {'block_length', 'n_boot', 'seed', 'min_valid_replicates', 'alpha', 'p_value'}),
        ('trial_selection', trial_selection, {'method', 'alpha'}),
    ):
        if value is not None and (not isinstance(value, Mapping) or value.keys() - supported):
            raise ContractValidationError(f'{name} must be a mapping with keys from {sorted(supported)}')
    if bootstrap is not None and mode != 'time_series':
        raise ContractValidationError('bootstrap requires time_series analysis')
    if hac_lag is not None and mode != 'cross_sectional':
        raise ContractValidationError('hac_lag requires cross_sectional analysis')
    if standardization is not None and (mode != 'time_series' or split is None):
        raise ContractValidationError('standardization requires a time_series train/oos split')
    if isinstance(split, Mapping):
        split = SplitConfig(**split)
    if split is not None and not isinstance(split, SplitConfig):
        raise ContractValidationError('split must specify train_end and oos_start')
    window = _selection_window(split)
    _validate_standardization(standardization)
    if direction is not None:
        _validate_direction(direction)
    if bootstrap is not None:
        block_length, _, _, _ = _validate_bootstrap_options(**bootstrap)
        for horizon in labeler.horizons:
            _validate_block_length_for_horizon(block_length, horizon)
    if hac_lag is not None:
        _validate_hac_lag(hac_lag)
    if trial_family is not None:
        if not isinstance(trial_family, BarTrialFamily):
            raise ContractValidationError('trial_family must be a BarTrialFamily')
        if trial_selection is not None:
            raise ContractValidationError('Configure method and alpha on trial_family for a shared selection')
        trial_family._validate_registration((factor_id, h) for h in labeler.horizons)
    family = trial_family
    uses_inference = any(value is not None for value in (
        split, bootstrap, hac_lag, direction, standardization, calibration_scenario, trial_selection,
    ))
    if family is None and (uses_inference or (isinstance(labeler, _SlotEvaluationGrid) and mode == 'cross_sectional')):
        family = BarTrialFamily(((factor_id, h) for h in labeler.horizons), **(trial_selection or {}))
    return evaluator, window, family


def evaluate_bars(bars: pd.DataFrame, factors: pd.DataFrame | None = None,
                  labeler: BarReturnLabeler | None = None, *, analysis_mode: str | None = None,
                  n_quantiles: int = 5, min_ic_samples: int = 3,
                  min_cross_section_size: int = 3,
                  split: SplitConfig | Mapping[str, str | pd.Timestamp] | None = None,
                  bootstrap: Mapping[str, Any] | None = None,
                  hac_lag: int | Literal['auto'] | None = None, direction: int | None = None,
                  standardization: Standardization | None = None,
                  calibration_scenario: str | None = None,
                  trial_selection: Mapping[str, Any] | None = None,
                  factor_id: str = 'factor_value',
                  trial_family: BarTrialFamily | None = None,
                  diagnostics: bool = False) -> EvaluationResult:
    """Label and evaluate raw Bars; preserve raw coverage and calendar provenance.

    For precomputed labels use the matching evaluator's ``evaluate`` method.
    ``analysis_mode`` is mandatory even for a one-instrument input. Inference
    options or diagnostics add calendar-grid reports alongside the descriptive
    tables. Split selection uses training evidence. Calendar-grid inference
    defaults to automatic HAC lags or Bootstrap block lengths by horizon.
    Pass an integer to use a fixed window.
    Pass a preregistered trial_family to record this factor's configured horizons
    in a shared selection. The first successful evaluation binds the family's
    selection window. Each result carries a snapshot of family progress. Enable
    diagnostics to retain time-series statistics when no inference options are set.
    """
    _mode(analysis_mode)
    if analysis_mode == 'cross_sectional':
        require_single_market_db(bars, factors)
    if not isinstance(labeler, BarReturnLabeler):
        raise ContractValidationError('labeler must be a BarReturnLabeler')
    frame = validate_bar_frame(bars)
    labeling = labeler
    if split is not None and not labeler.include_scheduled_exit:
        labeling = copy(labeler)
        labeling.include_scheduled_exit = True
    labels = labeling.label(frame, factors)
    if factors is None:
        values = frame[['timestamp_utc', 'instrument_id', 'frequency', 'factor_value']].rename(
            columns={'timestamp_utc': 'signal_timestamp'})
        if 'is_complete' in frame:
            incomplete = ~frame.is_complete.eq(True).to_numpy(dtype=bool, na_value=False)
            values['factor_value'] = _mask_unavailable_factor_values(values.factor_value, incomplete)
        labels = labels.merge(values, on=['signal_timestamp', 'instrument_id', 'frequency'],
                              how='left', validate='many_to_one')
    if isinstance(labeler.calendar, Mapping):
        calendars = {key: _calendar_spec(cal) for key, cal in sorted(labeler.calendar.items())}
        calendar_identity = dict(calendar_id='per_instrument', calendar_hash=_calendar_mapping_hash(calendars),
                                 calendars=calendars)
    else:
        calendar_identity = _calendar_spec(labeler.calendar)
    calendar_identity.update(view=labeler.view, boundary_policy=labeler.boundary_policy,
                             bucket_strategy=labeler.bucket_strategy)
    if 'calendar_identity' not in labels.attrs:
        labels.attrs['calendar_identity'] = calendar_identity
    result = _evaluate_labels(
        labels, factors, labeler, analysis_mode=analysis_mode, n_quantiles=n_quantiles,
        min_ic_samples=min_ic_samples, min_cross_section_size=min_cross_section_size,
        split=split, bootstrap=bootstrap, hac_lag=hac_lag, direction=direction,
        standardization=standardization, calibration_scenario=calibration_scenario,
        trial_selection=trial_selection, factor_id=factor_id, trial_family=trial_family, diagnostics=diagnostics,
    )
    result.data_identity = _data_identity(frame, labels)
    result.calendar_identity = calendar_identity
    return result


_REBIND_NULL_TS_COLS = ('entry_timestamp', 'exit_bar_timestamp', 'exit_timestamp')
_REBIND_NULL_FLOAT_COLS = (
    'entry_price', 'exit_price', 'price_change_points', 'return_pct',
    'forward_return', 'entry_return_price', 'exit_return_price',
)


def _assert_no_stale_factor_missing(labels: pd.DataFrame, factors: pd.DataFrame) -> None:
    """Reject reusing labels that marked a now-finite factor key as factor_missing."""
    if labels.empty or factors.empty or 'exclusion_reason' not in labels.columns:
        return
    fm_mask = labels['exclusion_reason'].eq(EXCLUSION_COLUMNS[0]).to_numpy(dtype=bool, na_value=False)
    if not fm_mask.any():
        return
    values = _validate_aligned_factor_frame(factors)[['timestamp_utc', 'instrument_id', 'factor_value']]
    fv = _numeric_column(values['factor_value'])
    finite_keys = values.loc[np.isfinite(fv), ['timestamp_utc', 'instrument_id']].rename(
        columns={'timestamp_utc': 'signal_timestamp'},
    )
    if finite_keys.empty:
        return
    fm_keys = labels.loc[fm_mask, ['signal_timestamp', 'instrument_id']].drop_duplicates()
    conflict = fm_keys.merge(finite_keys.drop_duplicates(), on=['signal_timestamp', 'instrument_id'], how='inner')
    if not conflict.empty:
        sample = conflict.iloc[0]
        raise ContractValidationError(
            f'precomputed_labels has stale factor_missing exclusion for finite factor key '
            f'({sample["signal_timestamp"]}, {sample["instrument_id"]!r})'
        )


def _verify_label_content_integrity(labels: pd.DataFrame, *, factors: pd.DataFrame | None = None) -> None:
    """Verify frozen label content digest (or rebound digest) against tampering."""
    from backtest_and_analysis.evaluation.labels import label_content_digest
    from utils.data_revision import frame_digest

    contract = labels.attrs.get('_label_contract')
    if not isinstance(contract, Mapping) or not contract.get('labels_content_sha256'):
        raise ContractValidationError('precomputed_labels missing labels_content_sha256 provenance')
    rebound = labels.attrs.get('_rebound_factor_missing')
    actual_sha = label_content_digest(labels)
    if rebound is not None:
        if not isinstance(rebound, Mapping) or actual_sha != rebound.get('masked_sha256'):
            raise ContractValidationError('precomputed_labels content digest mismatch after rebind')
        if factors is not None and frame_digest(factors) != rebound.get('factor_values_sha256'):
            raise ContractValidationError('precomputed_labels rebound factor_values_sha256 mismatch')
    elif actual_sha != contract['labels_content_sha256']:
        raise ContractValidationError('precomputed_labels content digest mismatch: labels_content_sha256 differs')


def rebind_labels_for_factor(base_labels: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Rebind precomputed Slot labels to a subset/neutralized factor without re-reading bars."""
    from backtest_and_analysis.evaluation.labels import label_content_digest
    from utils.data_revision import frame_digest

    contract = base_labels.attrs.get('_label_contract')
    if isinstance(contract, Mapping) and contract.get('labels_content_sha256'):
        _verify_label_content_integrity(base_labels)
    _assert_no_stale_factor_missing(base_labels, factors)
    values = _validate_aligned_factor_frame(factors)[['timestamp_utc', 'instrument_id', 'factor_value']]
    merged = base_labels[['signal_timestamp', 'instrument_id']].merge(
        values.rename(columns={'timestamp_utc': 'signal_timestamp'}),
        on=['signal_timestamp', 'instrument_id'], how='left', validate='many_to_one',
    )
    fv = _numeric_column(merged['factor_value'])
    missing = ~np.isfinite(fv)
    out = base_labels.copy()
    if missing.any():
        status = out['status'].to_numpy(copy=True)
        reason = out['exclusion_reason'].to_numpy(copy=True)
        status[missing] = 'excluded'
        reason[missing] = EXCLUSION_COLUMNS[0]
        out['status'] = status
        out['exclusion_reason'] = reason
        for col in _REBIND_NULL_TS_COLS:
            if col in out.columns:
                out.loc[missing, col] = pd.NaT
        for col in _REBIND_NULL_FLOAT_COLS:
            if col in out.columns:
                out.loc[missing, col] = np.nan
    out.attrs = base_labels.attrs.copy()
    if isinstance(contract, Mapping) and contract.get('labels_content_sha256'):
        out.attrs['_rebound_factor_missing'] = {
            'masked_sha256': label_content_digest(out),
            'factor_values_sha256': frame_digest(factors),
        }
    return out


def _validate_precomputed_labels_contract(
    labels: pd.DataFrame, *, slot: MarketSlot, view: str, frequency: str, start_date: str, end_date: str,
    instruments: Sequence[str], horizons: tuple[int, ...], entry_offset_bars: int,
    bucket_strategy: str | None, profile: ExecutionProfile, apply_tradability_mask: bool,
    factors: pd.DataFrame | None = None,
) -> None:
    if labels.empty:
        raise ValueError('precomputed_labels must not be empty')
    if apply_tradability_mask:
        raise ValueError(
            'precomputed_labels cannot be reused when apply_tradability_mask=True: '
            'tradability snapshot is unverifiable'
        )
    req = {'frequency', 'horizon_bars', 'entry_offset_bars', 'instrument_id', 'signal_timestamp', 'return_unit'}
    if missing := sorted(req - set(labels.columns)):
        raise ValueError(f'precomputed_labels missing required columns: {missing}')
    for col in sorted(req):
        if labels[col].isna().any():
            raise ValueError(f'precomputed_labels {col} contains missing values')
    if not set(labels['frequency'].unique()) <= {frequency}:
        raise ValueError(f'precomputed_labels frequency mismatch: expected {frequency!r}')
    if set(labels['horizon_bars'].astype(int).unique()) != set(horizons):
        raise ValueError(f'precomputed_labels horizons mismatch: expected {horizons!r}')
    if not (labels['entry_offset_bars'].astype(int) == int(entry_offset_bars)).all():
        raise ValueError(f'precomputed_labels entry_offset_bars mismatch: expected {entry_offset_bars}')
    if not set(labels['instrument_id'].unique()) <= set(instruments):
        raise ValueError('precomputed_labels instruments mismatch')
    if not (labels['return_unit'].notna() & labels['return_unit'].eq(profile.return_unit)).all():
        raise ValueError(f'precomputed_labels return_unit mismatch: expected {profile.return_unit!r}')
    expected_sha = labels.attrs.get('execution_bars_sha256')
    if not expected_sha:
        raise ValueError('precomputed_labels missing execution_bars_sha256 provenance')
    contract = labels.attrs.get('_label_contract')
    if not isinstance(contract, Mapping):
        raise ValueError('precomputed_labels missing _label_contract provenance')
    expected_start = pd.Timestamp(start_date).date().isoformat()
    expected_end = pd.Timestamp(end_date).date().isoformat()
    if contract.get('start_date') != expected_start or contract.get('end_date') != expected_end:
        raise ValueError(
            f'precomputed_labels window mismatch (start_date/end_date): '
            f'got ({contract.get("start_date")!r}, {contract.get("end_date")!r}), '
            f'expected ({expected_start!r}, {expected_end!r})'
        )
    expected_contract = {
        'slot_id': slot.slot_id,
        'slot_config_hash': slot.slot_config_hash,
        'slot_data_fingerprint': slot.slot_data_fingerprint,
        'view': view,
        'frequency': frequency,
        'instruments': tuple(sorted(instruments)),
        'horizons': tuple(int(h) for h in horizons),
        'entry_offset_bars': int(entry_offset_bars),
        'bucket_strategy': bucket_strategy,
        'profile': profile,
        'apply_tradability_mask': bool(apply_tradability_mask),
    }
    for key, expected in expected_contract.items():
        if key not in contract or contract[key] != expected:
            raise ValueError(f'precomputed_labels {key} mismatch: got {contract.get(key)!r}, expected {expected!r}')
    from backtest_and_analysis.evaluation.labels import (
        FrozenExecutionBarFeed, UnifiedReturnLabeler, _LabelAxis, _execution_bars_digest, _slot_grid,
    )
    from utils.time_axis import Frequency

    parsed = Frequency.parse(frequency)
    grid, requested_count = _slot_grid(
        slot.calendar, parsed, start_date, end_date,
        view=view, bucket_strategy=bucket_strategy, lookahead_bars=0,
    )
    if not requested_count:
        raise ValueError('precomputed_labels window has no scheduled bars')
    axis = _LabelAxis.from_slot_grid(slot.calendar, grid, parsed, view, bucket_strategy)
    price_keys = axis.keys[:requested_count]
    start_utc, end_utc = price_keys.min(), price_keys.max()
    is_trusted_frozen = (
        type(slot.bar_feed) is FrozenExecutionBarFeed
        and 'read_execution_bars' not in slot.bar_feed.__dict__
        and slot.bar_feed.matches(
            instruments=instruments, frequency=parsed.canonical,
            start_utc=start_utc, end_utc=end_utc, view=view, bucket_strategy=bucket_strategy,
        )
    )
    if is_trusted_frozen:
        actual_sha = slot.bar_feed.execution_bars_sha256
    else:
        bars = slot.bar_feed.read_execution_bars(instruments, parsed, start_utc=start_utc, end_utc=end_utc)
        bars = UnifiedReturnLabeler._validate_execution_bars(bars, instruments, parsed)
        actual_sha = _execution_bars_digest(bars)
    if actual_sha != expected_sha:
        raise ValueError('precomputed_labels snapshot/fingerprint mismatch: execution_bars_sha256 differs')
    _verify_label_content_integrity(labels, factors=factors)
    if factors is not None:
        _assert_no_stale_factor_missing(labels, factors)


def _prepare_slot_evaluation(
    slot: MarketSlot, *, frequency: str, instruments: Sequence[str] | None,
    horizons: Sequence[int] | int, entry_offset_bars: int | None = None,
    bucket_strategy: str | None = None, profile: ExecutionProfile | None = None,
    apply_tradability_mask: bool = False,
):
    from backtest_and_analysis.evaluation.labels import FrozenExecutionBarFeed, UnifiedReturnLabeler
    from utils.time_axis import Frequency

    if slot.slot_config_hash is None:
        raise ContractValidationError('Slot evaluation requires a frozen slot_config_hash')
    parsed = Frequency.parse(frequency)
    if not parsed.is_valid:
        raise ContractValidationError('Slot evaluation requires a valid frequency')
    is_frozen = isinstance(slot.bar_feed, FrozenExecutionBarFeed)
    underlying_feed = slot.bar_feed.wrapped_feed if is_frozen else slot.bar_feed
    legacy_daily_eval = parsed.canonical == '1d' and bool(
        getattr(underlying_feed, 'uses_legacy_daily_evaluation_conventions', False)
    )
    if legacy_daily_eval and not is_frozen and callable(getattr(slot.bar_feed, 'daily_evaluation_feed', None)):
        slot = replace(slot, bar_feed=slot.bar_feed.daily_evaluation_feed())
    labeler = UnifiedReturnLabeler.from_slot(slot, profile=profile, apply_tradability_mask=apply_tradability_mask)
    profile = labeler.profile
    minimum_offset = max(profile.min_entry_offset_bars, int(profile.entry_price_field == 'open'))
    if entry_offset_bars is None:
        entry_offset_bars = max(1, minimum_offset) if legacy_daily_eval else minimum_offset
        labeler.scheduler(entry_offset_bars)
    else:
        entry_offset_bars = labeler.scheduler(entry_offset_bars).resolved_entry_offset_bars
        if entry_offset_bars < minimum_offset:
            raise ContractValidationError(f'entry_offset_bars must be >= {minimum_offset}')
    periods = _normalize_bar_horizons(horizons)
    strategy = (
        labeler.resolve_bucket_strategy(parsed, instruments, bucket_strategy)
        if instruments is not None
        else bucket_strategy
    )
    view = getattr(slot.bar_feed, 'view', 'ETH')
    grid = _SlotEvaluationGrid(slot.calendar, view, strategy, periods)
    return slot, parsed, legacy_daily_eval, labeler, profile, minimum_offset, entry_offset_bars, periods, strategy, view, grid


def evaluate_slot(
    slot: MarketSlot, factors: pd.DataFrame, *, frequency: str, start_date: str, end_date: str,
    instruments: Sequence[str], horizons: Sequence[int] | int, entry_offset_bars: int | None = None,
    bucket_strategy: str | None = None, profile: ExecutionProfile | None = None,
    apply_tradability_mask: bool = False, precomputed_labels: pd.DataFrame | None = None,
    **options: Any,
) -> EvaluationResult:
    """Evaluate committed signal values against a Slot's execution bars and clock."""
    from utils.data_revision import frame_digest

    market_db = slot_market_db_identity(slot)
    if options.get('analysis_mode') == 'cross_sectional':
        require_single_market_db(factors, market_db)
    slot, parsed, legacy_daily_eval, labeler, profile, minimum_offset, entry_offset_bars, periods, strategy, view, grid = (
        _prepare_slot_evaluation(
            slot, frequency=frequency, instruments=instruments, horizons=horizons,
            entry_offset_bars=entry_offset_bars, bucket_strategy=bucket_strategy,
            profile=profile, apply_tradability_mask=apply_tradability_mask,
        )
    )
    if precomputed_labels is None:
        labels = labeler.label(
            instruments, parsed, start_date=start_date, end_date=end_date, horizons=periods,
            entry_offset_bars=entry_offset_bars, factors=factors, bucket_strategy=strategy, capture_data_identity=True,
        )
    else:
        _validate_precomputed_labels_contract(
            precomputed_labels, slot=slot, view=view, frequency=parsed.canonical, start_date=start_date,
            end_date=end_date, instruments=instruments, horizons=periods,
            entry_offset_bars=entry_offset_bars, bucket_strategy=strategy,
            profile=profile, apply_tradability_mask=bool(apply_tradability_mask),
            factors=factors,
        )
        labels = precomputed_labels
    keys = ['timestamp_utc', 'instrument_id']
    observed = labels[['signal_timestamp', 'instrument_id']].rename(columns={'signal_timestamp': 'timestamp_utc'})
    if labels.empty or not pd.MultiIndex.from_frame(factors[keys]).isin(pd.MultiIndex.from_frame(observed)).all():
        raise ContractValidationError('Factor values must match the requested Slot signal grid')
    result = _evaluate_labels(
        labels.rename(columns={'forward_return': 'return_pct'}), factors, grid,
        minimum_offset=minimum_offset, publish_turnover=legacy_daily_eval and options.get('analysis_mode') == 'cross_sectional',
        return_unit=profile.return_unit,
        **options,
    )
    provenance = labels.attrs
    fingerprint = {
        **market_db,
        'execution_bars_sha256': provenance['execution_bars_sha256'],
        'factor_values_sha256': frame_digest(factors),
        **({'registered': slot.slot_data_fingerprint} if slot.slot_data_fingerprint is not None else {}),
    }
    result.data_identity = dict(
        instruments=sorted(instruments), frequencies=[parsed.canonical], slot_id=slot.slot_id,
        slot_config_hash=slot.slot_config_hash, slot_data_fingerprint=fingerprint,
        return_unit=profile.return_unit,
        **market_db,
        **{key: value for key, value in provenance.items() if key != 'execution_bars_sha256' and not key.startswith('_')},
    )
    result.calendar_identity = _calendar_spec(slot.calendar) | dict(
        view=view, boundary_policy=profile.boundary_policy, bucket_strategy=strategy,
    )
    return result


def _evaluate_labels(
    labels: pd.DataFrame, factors: pd.DataFrame | None, labeler: BarReturnLabeler | _SlotEvaluationGrid, *,
    analysis_mode: str | None = None, n_quantiles: int = 5, min_ic_samples: int = 3,
    min_cross_section_size: int = 3, split: SplitConfig | Mapping[str, str | pd.Timestamp] | None = None,
    bootstrap: Mapping[str, Any] | None = None, hac_lag: int | Literal['auto'] | None = None,
    direction: int | None = None, standardization: Standardization | None = None,
    calibration_scenario: str | None = None, trial_selection: Mapping[str, Any] | None = None,
    factor_id: str = 'factor_value', trial_family: BarTrialFamily | None = None, diagnostics: bool = False,
    minimum_offset: int = 1, publish_turnover: bool = False, return_unit: ReturnUnit = 'percent',
) -> EvaluationResult:
    evaluator, window, family = _prepare_bar_evaluation(
        labeler, analysis_mode=analysis_mode, n_quantiles=n_quantiles, min_ic_samples=min_ic_samples,
        min_cross_section_size=min_cross_section_size, split=split, bootstrap=bootstrap,
        hac_lag=hac_lag, direction=direction, standardization=standardization,
        calibration_scenario=calibration_scenario, trial_selection=trial_selection,
        factor_id=factor_id, trial_family=trial_family, diagnostics=diagnostics,
    )
    mode = evaluator.analysis_mode
    _, split = window
    if family is not None or diagnostics or isinstance(labeler, _SlotEvaluationGrid):
        options = dict(n_quantiles=n_quantiles, direction=1 if direction is None else direction,
                       standardization=standardization, calibration_scenario=calibration_scenario)
        if mode == 'time_series':
            options.update(min_samples=min_ic_samples, **(bootstrap or {}))
        else:
            options.update(min_samples=min_cross_section_size, hac_lag=hac_lag,
                           signal_diagnostics=publish_turnover)
        result = _evaluate_bar_groups(
            _prepare(labels, factors, minimum_offset=minimum_offset), evaluator, labeler=labeler, window=window, family=family,
            factor_id=factor_id, options=options, publish_turnover=publish_turnover, return_unit=return_unit,
        )
    else:
        if isinstance(labeler, BarReturnLabeler):
            declared_calendars = (
                dict(labeler.calendar)
                if isinstance(labeler.calendar, Mapping)
                else {None: labeler.calendar}
            )
            result = evaluator._evaluate_with_calendars(
                labels, factors, declared_calendars=declared_calendars,
            )
        else:
            result = evaluator.evaluate(labels, factors)
    return result


PreparedLabels = _PreparedLabels
prepare_labels = _prepare
count_label_exclusions = _counts
observed_label_panel = _observed_panel
calendar_mapping_hash = _calendar_mapping_hash


def _evaluate_bar_factor_snapshot(factor, bars: pd.DataFrame, *, factors: pd.DataFrame | None = None, **evaluator_options):
    labeler = BarReturnLabeler(
        factor.market_calendars, view=factor.session_view,
        factor_keys_only=factors is not None, **factor.label_config,
    )
    return evaluate_bars(bars, factors=factors, labeler=labeler, analysis_mode=factor.analysis_mode, **evaluator_options)


def evaluate_bar_factor(factor, **evaluator_options) -> EvaluationResult:
    """Label and evaluate a Bar factor using the same read snapshot and explicit mode."""
    from utils.factor_core.bar_bridge import prepare_bar_factor_snapshot

    bars, factors = prepare_bar_factor_snapshot(factor)
    return _evaluate_bar_factor_snapshot(factor, bars, factors=factors, **evaluator_options)
