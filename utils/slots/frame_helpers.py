"""Low-level DataFrame, attrs, clock-window, and rebalance-pool spec helpers for slots."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
import copy
from datetime import datetime
import enum
import hashlib
import math
from numbers import Integral, Real
import struct
from typing import Any, Callable

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_float_dtype, is_numeric_dtype

from utils.contracts.bar_contracts import ContractValidationError, _mask_unavailable_factor_values, _validate_aligned_factor_frame
from utils.data_revision import capture_factor_inputs, carry_factor_inputs, frame_digest, window_factor_input_fingerprint
from utils.market_db.identity import slot_market_db_identity

_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_AVAILABLE = "signal_available_at"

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


def _copy_cov_dict(item: dict) -> dict:
    if all(isinstance(v, tuple) and all(x is None or x is pd.NaT or isinstance(x, _FLAT_ATOMS) for x in v) for v in item.values()):
        return dict(item)
    return copy.deepcopy(item)


def _clone_slot_attrs(attrs: dict) -> dict:
    return {k: (_copy_cov_dict(v) if k in ('raw_coverage_by_instrument', 'raw_coverage_by_key') and isinstance(v, dict)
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


def _session_rollup(factor: Any) -> bool:
    freq = getattr(getattr(factor, '_frequency_route', None), 'frequency', None)
    return freq is not None and freq.kind == 'intraday' and getattr(factor, 'output_frequency', None) in ('daily', '1d')


def _bucket_strategy(feed: Any, frequency: Any, instrument: Any, *, allow_missing: bool = False):
    strategy = getattr(feed, 'bucket_strategy', None)
    if getattr(getattr(feed, 'calendar', None), 'is_domestic_futures', False) and strategy is None:
        if (catalog := getattr(feed, 'catalog', None)) is not None:
            contracts = list(feed.specs) if instrument == feed.root else [instrument]
            strategies = set()
            for contract in contracts:
                try: strategies.add(catalog.resolve(frequency.canonical, contract, asset_class='futures').bucket_strategy)
                except LookupError: continue
            if not strategies and allow_missing: return None
            if len(strategies) != 1:
                raise ValueError(f'Expected one bucket strategy for {instrument} at {frequency.canonical}')
            strategy = strategies.pop()
    return strategy


def _metadata_for(slot: Any, instrument: Any, calendar: Any, as_of: Any) -> dict:
    from dataclasses import asdict
    from datetime import date as _date

    try:
        spec = slot.universe.instrument_spec(instrument)
    except (KeyError, ValueError):
        contract = slot.universe.resolve_active_contract(instrument, as_of_utc=as_of)
        spec = slot.universe.instrument_spec(contract)
    spec_dict = {k: v.isoformat() if isinstance(v, _date) else v for k, v in asdict(spec).items()}
    meta = {**spec_dict, 'instrument_id': instrument, 'point_value': spec.contract_multiplier,
            'contract_expiry': spec_dict.get('expiry_date'), 'timezone': getattr(calendar, 'timezone', None),
            'calendar_id': getattr(calendar, 'calendar_id', None),
            'rth_reference_calendar': getattr(calendar, 'rth_reference_calendar', None)}
    feed_meta = getattr(getattr(slot, 'bar_feed', None), 'metadata', None)
    if isinstance(feed_meta, pd.DataFrame) and {'instrument_id', 'price_adjustment'} <= set(feed_meta):
        matched = feed_meta.loc[feed_meta['instrument_id'].eq(instrument), 'price_adjustment']
        if not matched.empty:
            meta['price_adjustment'] = matched.iloc[0]
    return meta


def _raw_coverage_attrs(coverage: dict) -> dict:
    bounds = [pair for axis in coverage.values() for pair in axis.values()]
    return dict(coverage, raw_coverage_start_utc=min((a for a, _ in bounds if pd.notna(a)), default=pd.NaT),
                raw_coverage_end_utc=max((b for _, b in bounds if pd.notna(b)), default=pd.NaT))


def _merge_raw_coverage(coverage: dict, attrs: dict) -> None:
    for name in ('raw_coverage_by_instrument', 'raw_coverage_by_key'):
        axis = coverage.setdefault(name, {})
        for key, (start, end) in attrs[name].items():
            ps, pe = axis.get(key, (pd.NaT, pd.NaT))
            axis[key] = (min((a for a in (ps, start) if pd.notna(a)), default=pd.NaT), max((b for b in (pe, end) if pd.notna(b)), default=pd.NaT))


def _uses_factor_adjusted_pricing(factor: Any) -> bool:
    slot = getattr(factor, 'slot', None)
    return bool(getattr(slot, 'adjustment_policy', None) == 'dynamic_pit' or getattr(slot, 'uses_factor_adjusted_pricing', False))


def _slot_factor_column(factor: Any) -> str:
    """Resolve factor column via Slot/feed contract; preserve custom overrides when feed allows."""
    feed = getattr(getattr(factor, 'slot', None), 'bar_feed', None)
    return factor.pit_factor_column if getattr(feed, 'allows_custom_pit_factor_column', False) else 'factor'


def _pool_mask(self, frame: pd.DataFrame) -> np.ndarray:
    members = {day: set(self.get_stock_pool_for_date(day)) for day in frame.session_id.unique()}
    return np.array([inst in members[day] for inst, day in zip(frame.instrument_id, frame.session_id)], dtype=bool)


def _window_cache_key(self, raw: pd.DataFrame, targets: pd.DataFrame | None, declared: dict | None) -> str | None:
    if not self.cache_dir: return None
    identity = raw.copy(deep=False)
    if targets is not None: identity.attrs['signal_keys'] = list(targets.itertuples(index=False, name=None))
    return self._get_cache_key(identity, captured_inputs={'declared_params': declared})


def _wide_bar_values(values):
    wide = values.pivot(index='timestamp_utc', columns='instrument_id', values='factor_value')
    return wide.rename_axis(index='date')


def _bar_window_values(self, raw, force_recalculate, targets=None):
    from utils.contracts.factor_bridge import bar_factor_frame, mask_bar_grid_out_of_pool

    pool_mask = _pool_mask(self, raw) if self.use_dynamic_pool else None
    mask_input = pool_mask is not None and self.dynamic_pool_mode != 'factor'
    calculation_grid = mask_bar_grid_out_of_pool(raw, pool_mask) if mask_input else raw
    self.last_raw_data = calculation_grid
    declared = capture_factor_inputs(self)
    skip_panel_cache = getattr(self, '_panel_cache_disabled', False) and not self._frequency_route.bar_grid
    key = None if skip_panel_cache else _window_cache_key(self, raw, targets, declared)
    if key and not force_recalculate and (cached := self._load_from_cache(key)) is not None:
        values = bar_factor_frame(cached)
        if targets is not None: values = targets.merge(values, on=_BAR_KEYS, validate='one_to_one')
        return carry_factor_inputs(values, declared)
    raw_out = None if (calculation_grid.empty or (mask_input and not pool_mask.any())) else self.calculate_factor(calculation_grid)
    bfn = getattr(self, '_slot_execution_bindings', None)
    align_fn = b5.align_validated_bar_values if (callable(bfn) and (b5 := bfn()[5]) is not None) else align_validated_bar_values
    if raw_out is not None and key is None and (aligned := align_fn(
            raw, raw_out, pool_mask, self.dynamic_pool_mode, targets)) is not None:
        return carry_factor_inputs(aligned, declared)
    expected = raw[_BAR_KEYS].reset_index(drop=True); expected.attrs = {}
    values = expected.iloc[:0].assign(factor_value=pd.Series(dtype=float)) if raw_out is None else bar_factor_frame(raw_out)
    values.attrs = {}
    checked = values.merge(expected, on=_BAR_KEYS, how='left', indicator=True)
    if (checked._merge.eq('left_only') & checked.factor_value.notna()).any(): raise ValueError('factor output contains keys outside the Session grid')
    values = expected.merge(values, on=_BAR_KEYS, how='left', validate='one_to_one')
    unavail = ~raw.observed.to_numpy() | (~pool_mask if pool_mask is not None else False)
    values['factor_value'] = _mask_unavailable_factor_values(values['factor_value'], unavail)
    if targets is not None: values = targets[_BAR_KEYS].reset_index(drop=True).merge(values, on=_BAR_KEYS, validate='one_to_one')
    if key: self._save_to_cache(_wide_bar_values(values), key)
    if raw.attrs and targets is None: values.attrs.update(raw.attrs)
    return carry_factor_inputs(values, declared)


def _replay_value_hash(val: Any) -> bytes:
    h, pack = hashlib.sha256(), lambda tag, d: hashlib.sha256(tag + struct.pack("!Q", len(d)) + d).digest()
    if val is None: return hashlib.sha256(b"N").digest()
    if isinstance(val, (bool, np.bool_)): return hashlib.sha256(b"B\x01" if val else b"B\x00").digest()
    if isinstance(val, (Integral, np.integer)): return pack(b"I", str(int(val)).encode("ascii"))
    if isinstance(val, (Real, np.floating)): return hashlib.sha256(b"Fn" if math.isnan(fv := float(val)) else b"Ff" + struct.pack("!d", 0.0 if fv == 0.0 else fv)).digest()
    if isinstance(val, str): return pack(b"S", val.encode("utf-8"))
    if isinstance(val, (bytes, bytearray)): return pack(b"Y", bytes(val))
    if isinstance(val, (pd.Timestamp, datetime)):
        if pd.isna(val): return hashlib.sha256(b"Tn").digest()
        ts = val if isinstance(val, pd.Timestamp) else pd.Timestamp(val)
        return pack(b"T" + (b"\x01" if ts.tzinfo is not None else b"\x00") + struct.pack("!q", int(ts.value)), (str(ts.tzinfo) if ts.tzinfo is not None else "naive").encode("utf-8"))
    if isinstance(val, Mapping):
        h.update(b"D" + struct.pack("!Q", len(val)))
        for kh, vh in sorted((_replay_value_hash(k), _replay_value_hash(v)) for k, v in val.items()): h.update(kh + vh)
        return h.digest()
    if isinstance(val, (list, tuple)):
        h.update((b"L" if isinstance(val, list) else b"P") + struct.pack("!Q", len(val)))
        for item in val: h.update(_replay_value_hash(item))
        return h.digest()
    if isinstance(val, (set, frozenset)):
        h.update((b"E" if isinstance(val, set) else b"F") + struct.pack("!Q", len(val)))
        for eh in sorted(_replay_value_hash(item) for item in val): h.update(eh)
        return h.digest()
    if isinstance(val, pd.DataFrame):
        body = val._consolidate(); body.attrs = {}
        return hashlib.sha256(b"M" + bytes.fromhex(frame_digest(body)) + _replay_value_hash(dict(val.attrs))).digest()
    if isinstance(val, np.ndarray):
        h.update(pack(b"A", str(val.dtype).encode("utf-8")) + struct.pack("!Q", val.ndim) + b"".join(struct.pack("!Q", s) for s in val.shape))
        h.update(_replay_value_hash(val.tolist()) if val.dtype == object else val.tobytes()); return h.digest()
    return pack(b"X", f"{type(val).__qualname__}:{val!r}".encode("utf-8"))


def replay_input_digest(raw: pd.DataFrame) -> str:
    """Hash consolidated frame body and deterministically typed attrs without object-alias sensitivity."""
    saved_attrs = raw.attrs
    if saved_attrs:
        raw.attrs = {}
        try: body = raw._consolidate()
        finally: raw.attrs = saved_attrs
    else: body = raw._consolidate()
    body.attrs = {}
    return hashlib.sha256(bytes.fromhex(frame_digest(body)) + _replay_value_hash(dict(saved_attrs))).hexdigest()


def align_validated_bar_values(raw: pd.DataFrame, raw_out: Any, pool_mask, dynamic_pool_mode: str, targets) -> pd.DataFrame | None:
    """Fast key-matched validation and slice WITHOUT melt/sort overhead when keys match raw."""
    if not isinstance(raw_out, pd.DataFrame) or not raw_out.columns.is_unique or not {"timestamp_utc", "instrument_id", "factor_value"} <= set(raw_out.columns) or len(raw_out) != len(raw):
        return None
    raw_attrs, out_attrs = raw.attrs, raw_out.attrs
    if raw_attrs: raw.attrs = {}
    if out_attrs: raw_out.attrs = {}
    try:
        return _align_validated_bar_values_body(raw, raw_attrs, raw_out, pool_mask, dynamic_pool_mode, targets)
    finally:
        if raw_attrs: raw.attrs = raw_attrs
        if out_attrs: raw_out.attrs = out_attrs


def _align_validated_bar_values_body(raw: pd.DataFrame, raw_attrs: dict, raw_out: pd.DataFrame, pool_mask, dynamic_pool_mode: str, targets) -> pd.DataFrame | None:
    if {"signal_available_at", "signal_available_at_utc", "available_at", "available_at_utc", "published_at", "published_at_utc", "high_tf_bar_end"} & set(raw_out.columns):
        _validate_aligned_factor_frame(raw_out)
    ts = raw_out["timestamp_utc"]
    if not isinstance(ts.dtype, pd.DatetimeTZDtype) or str(ts.dt.tz) not in ("UTC", "Etc/UTC"):
        raise ContractValidationError("timestamp_utc must have a UTC datetime dtype and no NaT")
    r_inst, o_inst = raw["instrument_id"].to_numpy(), raw_out["instrument_id"].to_numpy()
    r_ts_ns, o_ts_ns = utc_ns(raw["timestamp_utc"]), utc_ns(ts)
    if (r_ts_ns == int(pd.NaT.value)).any() or not (np.array_equal(o_ts_ns, r_ts_ns) and np.array_equal(o_inst, r_inst)): return None
    if not r_inst.size or (r_inst[1:] == r_inst[:-1]).all():
        if r_inst.size and (not isinstance(r_inst[0], str) or not r_inst[0].strip() or not (r_ts_ns[1:] > r_ts_ns[:-1]).all()): return None
    elif any(not isinstance(v, str) or not v.strip() for v in pd.unique(r_inst)) or (not ((r_inst[1:] > r_inst[:-1]) | ((r_inst[1:] == r_inst[:-1]) & (r_ts_ns[1:] > r_ts_ns[:-1]))).all() and pd.MultiIndex.from_arrays([r_ts_ns, r_inst]).has_duplicates): return None
    fv_col = raw_out["factor_value"]
    if not is_numeric_dtype(fv_col.dtype) or is_bool_dtype(fv_col.dtype) or is_complex_dtype(fv_col.dtype):
        raise ContractValidationError("factor_value must contain real numbers")
    if not is_float_dtype(fv_col.dtype):
        return None
    fv = fv_col.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if np.isinf(fv).any(): raise ContractValidationError("factor_value must not be infinite (NaN is allowed)")
    fv[~raw.observed.to_numpy()] = np.nan
    if pool_mask is not None: fv[~pool_mask] = np.nan
    if targets is not None and len(targets) and ((t_ts_ns := utc_ns(targets["timestamp_utc"])) == t_ts_ns[0]).all():
        pos, t_inst = np.flatnonzero(r_ts_ns == int(t_ts_ns[0])), targets["instrument_id"].to_numpy()
        if len(t_inst) == 1:
            matches = pos[r_inst[pos] == t_inst[0]]
            if len(matches) != 1: raise ValueError("target key mismatch")
            return pd.DataFrame({"timestamp_utc": targets["timestamp_utc"].array[:1], "instrument_id": [t_inst[0]], "factor_value": [float(fv[matches[0]])]})
        if len(by_inst := dict(zip(r_inst[pos], pos))) == len(pos) and len(set(t_inst)) == len(t_inst) and all(i in by_inst for i in t_inst):
            return pd.DataFrame({"timestamp_utc": targets["timestamp_utc"].array, "instrument_id": t_inst, "factor_value": np.array([fv[by_inst[i]] for i in t_inst], dtype=float)})
    out = pd.DataFrame({"timestamp_utc": raw["timestamp_utc"].array, "instrument_id": r_inst, "factor_value": fv})
    if targets is not None: return targets[_BAR_KEYS].reset_index(drop=True).merge(out, on=_BAR_KEYS, validate="one_to_one")
    if raw_attrs: out.attrs.update(raw_attrs)
    return out


def _bar_factor_change_break_cutoffs(factor: Any, full_window: pd.DataFrame, full_grid: pd.DataFrame) -> tuple[list[int], bool]:
    """Return sorted UTC-ns cutoffs where any observed adjusted instrument changes its factor."""
    from utils.pit import ADJUSTABLE_PRICE_FIELDS, _coerce_positive_factors
    from utils.price_adjustment import _no_adjustment_instruments

    if full_grid.empty: return [], True
    factor_col = _slot_factor_column(factor)
    if factor_col not in full_grid.columns:
        return [], (not any(c in full_grid.columns for c in (*ADJUSTABLE_PRICE_FIELDS, "volume")))
    observed, no_adj = full_grid["observed"].to_numpy(dtype=bool), _no_adjustment_instruments(full_grid)
    adj_obs = observed & (~full_grid["instrument_id"].isin(no_adj).to_numpy(dtype=bool) if no_adj else True)
    numeric_f, invalid_f = _coerce_positive_factors(full_grid[factor_col])
    if (invalid_f & adj_obs).any(): return [], False
    valid = adj_obs & ~invalid_f
    if not valid.any(): return [], True
    f_df = pd.DataFrame({
        "instrument_id": full_grid.loc[valid, "instrument_id"].to_numpy(),
        "timestamp_utc": full_grid.loc[valid, "timestamp_utc"].to_numpy(),
        "_f": numeric_f.loc[valid].to_numpy(dtype=float),
    }).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
    prev_f = f_df.groupby("instrument_id", sort=False, observed=True)["_f"].shift(1)
    changed = f_df.loc[prev_f.notna() & (f_df["_f"] != prev_f), _BAR_KEYS]
    if changed.empty: return [], True
    matched = changed.merge(full_window[[*_BAR_KEYS, _AVAILABLE]].drop_duplicates(subset=_BAR_KEYS), on=_BAR_KEYS, how="left", validate="one_to_one")
    return ([], False) if matched[_AVAILABLE].isna().any() else (sorted({int(v) for v in utc_ns(matched[_AVAILABLE])}), True)


def _resolve_bound_module(factor: Any, attr: str, fallback_cls: type | None = None, *, required: bool = True) -> Any:
    if callable(fn := getattr(factor, attr, None)): return fn()
    if fallback_cls is None and callable(bfn := getattr(factor, "_slot_execution_bindings", None)): fallback_cls = bfn()[0]
    if callable(cls_fn := getattr(fallback_cls, attr, None) if fallback_cls is not None else None): return cls_fn()
    if not required: return None
    raise RuntimeError(f"Factor does not expose {attr}")


def _default_read_slot_bars_uncached(factor: Any, *, execution: bool = False, expected=None, as_of=None, adjust_signal: bool = True):
    from utils.data_store import trusted_framework_db_read
    with trusted_framework_db_read():
        return factor._slot_replay_module().read_slot_bars_batched(
            factor, execution=execution, expected=expected, as_of=as_of, adjust_signal=adjust_signal,
            bucket_strategy_fn=_bucket_strategy, metadata_for_fn=_metadata_for, raw_coverage_attrs_fn=_raw_coverage_attrs)


def run_same_anchor_bar_slot(
    self, clock: pd.DataFrame, targets: pd.DataFrame, *,
    remember_market_bars: Callable, pit_replay_fn: Callable, force_recalculate: bool = False, remember: bool = False,
    bar_bridge_mod: Any = None,
) -> tuple[str, pd.DataFrame]:
    """Fold consecutive dynamic_pit bar_grid cutoffs between adjustment-factor change dates."""
    from utils.slots.contracts import ReplayPrefetchMode

    fallback = lambda: ("pit_replay", pit_replay_fn(self, clock, targets, force_recalculate=force_recalculate, remember=remember, calculate=True))
    if targets.empty: return fallback()
    bar_bridge = bar_bridge_mod if bar_bridge_mod is not None else _resolve_bound_module(self, "_bar_bridge_module", required=False)
    replay_mod = self._slot_replay_module()
    read_uncached = bar_bridge._read_slot_bars_uncached if bar_bridge is not None else _default_read_slot_bars_uncached
    max_cutoff = targets[_AVAILABLE].max()
    full_window = clock.loc[clock[_AVAILABLE].le(max_cutoff)]
    prefetched, full_grid = replay_mod.build_prefetched_bar_reader(
        self, full_window, max_cutoff, read_uncached_fn=read_uncached,
        metadata_for_fn=_metadata_for, raw_coverage_attrs_fn=_raw_coverage_attrs,
        eager=True, prefetch_mode=ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT,
    )
    if prefetched is None or full_grid is None: return fallback()
    sorted_breaks, ok = _bar_factor_change_break_cutoffs(self, full_window, full_grid)
    if not ok: return fallback()
    target_groups = {cutoff: grp for cutoff, grp in targets.groupby(_AVAILABLE, sort=True)}
    segments, prev_ns = [], None
    for cutoff in target_groups:
        c_ns = int((cutoff.tz_convert("UTC") if cutoff.tzinfo is not None else cutoff.tz_localize("UTC")).value)
        if not segments or (prev_ns is not None and bisect_right(sorted_breaks, prev_ns) != bisect_right(sorted_breaks, c_ns)):
            segments.append([cutoff])
        else:
            segments[-1].append(cutoff)
        prev_ns = c_ns
    if all(len(seg) == 1 for seg in segments): return fallback()

    bar_window_values = bar_bridge._bar_window_values if bar_bridge is not None else _bar_window_values
    values, diagonals, coverage, window_bars = [], [], {}, None
    has_input_fp = self.slot.slot_data_fingerprint in (None, slot_market_db_identity(self.slot))
    input_hash = hashlib.sha256() if has_input_fp else None
    clock_avail_ns = replay_mod.utc_ns(clock[_AVAILABLE]) if not clock.empty else np.empty(0, dtype=np.int64)
    expand_session = (
        _session_rollup(self) and len(targets) < len(clock)
        and "session_id" in targets.columns and "session_id" in clock.columns
        and not targets.duplicated(["instrument_id", "session_id"]).any()
    )
    for seg in segments:
        anchor = seg[-1]
        a_ns = int((anchor.tz_convert("UTC") if anchor.tzinfo is not None else anchor.tz_localize("UTC")).value)
        window = clock.iloc[np.flatnonzero(clock_avail_ns <= a_ns)]
        seg_targets = target_groups[seg[0]] if len(seg) == 1 else pd.concat([target_groups[c] for c in seg], ignore_index=True)
        take = pd.DataFrame({col: seg_targets[col].to_numpy() for col in _BAR_KEYS})
        self._slot_input_window = (window, anchor)
        try:
            window_bars, raw, calendars = prefetched(self)
            if remember:
                ra = raw.attrs
                raw.attrs = {}
                try: raw_no = raw.copy(deep=False)
                finally: raw.attrs = ra
                rem_keys = (clock.merge(seg_targets[["instrument_id", "session_id"]].drop_duplicates(), on=["instrument_id", "session_id"], how="inner")[_BAR_KEYS] if expand_session else take)
                d_row = rem_keys.merge(raw_no, on=_BAR_KEYS, validate="one_to_one")
                d_row.attrs = {}
                diagonals.append(d_row)
                _merge_raw_coverage(coverage, window_bars.attrs)
            if input_hash is not None: input_hash.update(bytes.fromhex(replay_input_digest(raw)))
            remember_market_bars(self, window_bars, raw, calendars)
            values.append(bar_window_values(self, raw, force_recalculate, targets=take))
        finally:
            del self._slot_input_window
    if remember:
        if diagonals:
            grid = pd.concat(diagonals, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"])
            bars = grid.loc[grid.observed].drop(columns="observed").reset_index(drop=True)
            bars.attrs = {**window_bars.attrs, **_raw_coverage_attrs(coverage)}
            grid.attrs = bars.attrs.copy()
        else:
            bars, grid, calendars = prefetched(self, expected=clock)
        remember_market_bars(self, bars, grid.reset_index(drop=True), calendars)
    result = pd.concat(values, ignore_index=True) if values else targets.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
    provenance = window_factor_input_fingerprint(values)
    if input_hash is not None: provenance["factor_input_sha256"] = input_hash.hexdigest()
    result.attrs["factor_input_fingerprint"] = provenance
    return "same_anchor_pit_replay", result
