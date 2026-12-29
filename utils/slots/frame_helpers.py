"""Low-level DataFrame, attrs, clock-window, and rebalance-pool spec helpers for slots."""
from __future__ import annotations

import copy
import enum
from typing import Any, Callable

import numpy as np
import pandas as pd

_FLAT_ATOMS = (str, bytes, bool, int, float, enum.Enum, pd.Timestamp, np.number, np.bool_, np.str_, np.bytes_, np.datetime64, np.timedelta64)
_HANDLED_ATTRS = {'raw_coverage_by_instrument', 'raw_coverage_by_key', 'raw_coverage_start_utc', 'raw_coverage_end_utc', 'session_view', 'calendar_hash', 'instrument_metadata', 'pit_as_of'}
_REBALANCE_POOL_INT_MIN = {"window_bars": 1, "warmup_calendar_days": 0}
_REBALANCE_POOL_BOOL_KEYS = frozenset({"use_last_available", "combine_duplicate_dates", "rebalance_only"})
_REBALANCE_POOL_ALLOWED_KEYS = frozenset(_REBALANCE_POOL_INT_MIN) | _REBALANCE_POOL_BOOL_KEYS
REBALANCE_POOL_SPEC_HOOK_ERRORS = (
    TypeError, ValueError, AttributeError, LookupError, ArithmeticError, RuntimeError, ImportError, OSError, AssertionError,
)


def utc_ns(series: pd.Series) -> np.ndarray:
    """Convert a datetime-like Series to int64 UTC nanoseconds."""
    utc = series.astype('datetime64[ns, UTC]') if isinstance(series.dtype, pd.DatetimeTZDtype) else pd.to_datetime(series, utc=True).dt.as_unit('ns')
    return utc.astype('int64').to_numpy()


def _copy_flat_dict(item: dict) -> dict:
    return dict(item) if isinstance(item, dict) and all(v is None or v is pd.NaT or isinstance(v, _FLAT_ATOMS) for v in item.values()) else copy.deepcopy(item)


def _clone_slot_attrs(attrs: dict) -> dict:
    return {k: (dict(v) if k in ('raw_coverage_by_instrument', 'raw_coverage_by_key') and isinstance(v, dict)
                else _copy_flat_dict(v) if k == 'calendar_hash' and isinstance(v, dict)
                else [_copy_flat_dict(x) for x in v] if k == 'instrument_metadata' and isinstance(v, list)
                else list(v) if isinstance(v, list) and all(x is None or x is pd.NaT or isinstance(x, _FLAT_ATOMS) for x in v)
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


def validate_rebalance_pool_spec(spec: Any) -> dict[str, Any]:
    """Validate declarative rebalance-pool replay spec and preserve only declared keys."""
    if not isinstance(spec, dict):
        raise ValueError(f"_get_rebalance_pool_spec must return dict or None, got {type(spec).__name__}")
    if any(not isinstance(k, str) for k in spec):
        raise ValueError("_get_rebalance_pool_spec keys must be strings")
    unknown = set(spec) - _REBALANCE_POOL_ALLOWED_KEYS
    if unknown:
        raise ValueError(f"_get_rebalance_pool_spec contains unsupported keys: {sorted(unknown)}")
    if "window_bars" not in spec:
        raise ValueError("_get_rebalance_pool_spec requires 'window_bars'")

    validated: dict[str, Any] = {}
    for key, value in spec.items():
        if callable(value):
            raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be a scalar, not callable")
        if key in _REBALANCE_POOL_INT_MIN:
            min_val = _REBALANCE_POOL_INT_MIN[key]
            if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be an integer >= {min_val}, got {value!r}")
            try:
                int_val = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be an integer >= {min_val}, got {value!r}") from exc
            if int_val < min_val:
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be an integer >= {min_val}, got {value!r}")
            validated[key] = int_val
        else:
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be a bool, got {value!r}")
            validated[key] = bool(value)
    return validated
