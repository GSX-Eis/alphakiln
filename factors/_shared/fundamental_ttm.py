"""Pure PIT multi-period financial TTM computation and O(E+T) event scan engine."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone as dt_timezone
import heapq
import math

import numpy as np
import pandas as pd

from utils.slots.contracts import CalendarSlot
from utils.slots.pit_manifest import compute_pit_available_at_utc, restore_pit_report_history

_VALID_PERIOD_KINDS = frozenset({'ytd_cumulative', 'point'})
_VALID_SCAN_OPERATIONS = frozenset({'single_quarter', 'cumulative', 'yoy', 'ttm'})
_UTC_TZ_KEYS = frozenset({'UTC', 'ETC/UTC', 'GMT', 'ETC/GMT', 'UTC+00:00'})
_QUARTER_END_PREV: dict[tuple[int, int], tuple[int, int] | None] = {
    (3, 31): None,
    (6, 30): (3, 31),
    (9, 30): (6, 30),
    (12, 31): (9, 30),
}
_QUARTER_END_NEXT: dict[tuple[int, int], tuple[int, int] | None] = {
    (3, 31): (6, 30),
    (6, 30): (9, 30),
    (9, 30): (12, 31),
    (12, 31): None,
}
_PeriodKey = tuple[int, int, int]


def _parse_utc_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        parsed = values.dt.tz_localize('UTC') if values.dt.tz is None else values.dt.tz_convert('UTC')
        return parsed.astype('datetime64[ns, UTC]')
    return pd.to_datetime(values, format='mixed', utc=True, errors='coerce').astype('datetime64[ns, UTC]')


def _parse_report_dates(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        return values.dt.normalize()
    return pd.to_datetime(values, format='mixed', errors='coerce').dt.normalize()


def _is_utc_tz(tz: object) -> bool:
    if tz is None:
        return False
    if tz is dt_timezone.utc:
        return True
    key = getattr(tz, 'key', None) or getattr(tz, 'zone', None)
    if key is not None:
        return str(key).upper() in _UTC_TZ_KEYS
    ref_winter, ref_summer = datetime(2025, 1, 1), datetime(2025, 7, 1)
    return (
        tz.utcoffset(ref_winter) == timedelta(0)
        and tz.utcoffset(ref_summer) == timedelta(0)
        and tz.dst(ref_winter) in (None, timedelta(0))
        and tz.dst(ref_summer) in (None, timedelta(0))
    )


def _ensure_available(
    events: pd.DataFrame,
    *,
    available_col: str,
    pub_col: str,
    announced_col: str,
    timezone: str,
    parse_mixed: bool = False,
) -> pd.DataFrame:
    out = events.copy()
    if available_col in out.columns:
        out[available_col] = (
            _parse_utc_series(out[available_col])
            if parse_mixed
            else pd.to_datetime(out[available_col], utc=True, errors='coerce').astype('datetime64[ns, UTC]')
        )
        return out
    if pub_col not in out.columns:
        raise ValueError(f'events must contain {available_col!r} or {pub_col!r}')
    out[available_col] = compute_pit_available_at_utc(out[pub_col], clock_kind='published', timezone=timezone, precise_utc=out[announced_col] if announced_col in out.columns else None)
    return out


def _validate_operation(operation: str) -> None:
    if operation not in _VALID_SCAN_OPERATIONS:
        raise ValueError(f'Unsupported operation {operation!r}; expected one of {sorted(_VALID_SCAN_OPERATIONS)}')


def _validate_single_instrument(events: pd.DataFrame, key_col: str) -> None:
    if key_col in events.columns and not events.empty:
        n_keys = events[key_col].dropna().astype(str).nunique()
        if n_keys > 1:
            raise ValueError(f'scan requires single-instrument events; found {n_keys} distinct {key_col!r} values')


def _normalize_cutoffs(cutoffs: Sequence[pd.Timestamp | datetime] | pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, np.ndarray]:
    orig_name = getattr(cutoffs, 'name', None)
    idx_name = orig_name if orig_name is not None else 'timestamp_utc'
    if isinstance(cutoffs, pd.DatetimeIndex):
        if len(cutoffs) == 0:
            if cutoffs.tz is not None and not _is_utc_tz(cutoffs.tz):
                raise ValueError('cutoffs must be timezone-aware UTC timestamps')
            empty_idx = pd.DatetimeIndex([], tz='UTC', name=idx_name).astype('datetime64[ns, UTC]')
            return empty_idx, empty_idx.asi8
        if not _is_utc_tz(cutoffs.tz):
            raise ValueError('cutoffs must be timezone-aware UTC timestamps')
        if cutoffs.isna().any():
            raise ValueError('cutoffs must not contain NaT')
        utc_idx = cutoffs.tz_convert('UTC').astype('datetime64[ns, UTC]').rename(idx_name)
        return utc_idx, utc_idx.asi8
    items = list(cutoffs)
    if not items:
        empty_idx = pd.DatetimeIndex([], tz='UTC', name=idx_name).astype('datetime64[ns, UTC]')
        return empty_idx, empty_idx.asi8
    converted: list[pd.Timestamp] = []
    for raw in items:
        ts = pd.Timestamp(raw)
        if pd.isna(ts) or not _is_utc_tz(ts.tzinfo):
            raise ValueError('cutoffs must be timezone-aware UTC timestamps')
        converted.append(ts.tz_convert('UTC'))
    utc_idx = pd.DatetimeIndex(converted, name=idx_name).astype('datetime64[ns, UTC]')
    return utc_idx, utc_idx.asi8


def _compute_single_quarter(valid_values: dict[_PeriodKey, float], period: _PeriodKey) -> float | None:
    if period not in valid_values or (md := (period[1], period[2])) not in _QUARTER_END_PREV:
        return None
    prev_md = _QUARTER_END_PREV[md]
    if prev_md is None:
        return valid_values[period]
    prev_p = (period[0], prev_md[0], prev_md[1])
    if prev_p not in valid_values:
        return None
    val = valid_values[period] - valid_values[prev_p]
    return val if math.isfinite(val) else None


def _compute_yoy_from_sq(sq_cur: float | None, sq_prev: float | None) -> float | None:
    if sq_cur is None or sq_prev is None or (denom := abs(sq_prev)) == 0.0:
        return None
    val = (sq_cur - sq_prev) / denom
    return val if math.isfinite(val) else None


def _compute_ttm(valid_values: dict[_PeriodKey, float], period: _PeriodKey) -> float | None:
    if period not in valid_values:
        return None
    y, m, d = period
    if (m, d) == (12, 31):
        return valid_values[period]
    if (m, d) not in _QUARTER_END_PREV:
        return None
    pfy, psame = (y - 1, 12, 31), (y - 1, m, d)
    if pfy not in valid_values or psame not in valid_values:
        return None
    val = valid_values[period] + valid_values[pfy] - valid_values[psame]
    return val if math.isfinite(val) else None


def _eval_period_operation(valid_values: dict[_PeriodKey, float], latest: _PeriodKey, operation: str) -> float:
    if operation == 'cumulative':
        return valid_values[latest]
    if operation == 'single_quarter':
        res = _compute_single_quarter(valid_values, latest)
    elif operation == 'yoy':
        res = _compute_yoy_from_sq(
            _compute_single_quarter(valid_values, latest),
            _compute_single_quarter(valid_values, (latest[0] - 1, latest[1], latest[2])),
        )
    else:
        res = _compute_ttm(valid_values, latest)
    return math.nan if res is None else res


class _PitScanState:
    """Per-instrument O(P) incremental state with O(1) scalar frontier and lazy deferred max-heap fallback on NaN rollback."""

    def __init__(self, operation: str) -> None:
        self.operation = operation
        self.valid_values: dict[_PeriodKey, float] = {}
        self.latest_rev: dict[_PeriodKey, tuple[tuple[object, ...], float]] = {}
        self.latest: _PeriodKey | None = None
        self.latest_dirty: bool = False
        self.max_heap: list[_PeriodKey] | None = None
        self.in_heap: set[_PeriodKey] = set()
        self.pending_heap: list[_PeriodKey] = []
        self.sq_cache: dict[_PeriodKey, float] = {}
        self.yoy_cache: dict[_PeriodKey, float] = {}
        self.ttm_cache: dict[_PeriodKey, float] = {}

    def _refresh_sq_and_yoy(self, period: _PeriodKey) -> None:
        if (md := (period[1], period[2])) not in _QUARTER_END_NEXT:
            return
        nxt_md = _QUARTER_END_NEXT[md]
        affected_sq = (period, (period[0], nxt_md[0], nxt_md[1])) if nxt_md is not None else (period,)
        for q in affected_sq:
            sq_val = _compute_single_quarter(self.valid_values, q)
            if sq_val is None:
                self.sq_cache.pop(q, None)
            else:
                self.sq_cache[q] = sq_val
        if self.operation != 'yoy':
            return
        for q in affected_sq:
            for target in (q, (q[0] + 1, q[1], q[2])):
                yoy_val = _compute_yoy_from_sq(self.sq_cache.get(target), self.sq_cache.get((target[0] - 1, target[1], target[2])))
                if yoy_val is None:
                    self.yoy_cache.pop(target, None)
                else:
                    self.yoy_cache[target] = yoy_val

    def _refresh_ttm(self, period: _PeriodKey) -> None:
        y, m, d = period
        if (m, d) == (12, 31):
            affected: tuple[_PeriodKey, ...] = (period, (y + 1, 3, 31), (y + 1, 6, 30), (y + 1, 9, 30))
        elif (m, d) in _QUARTER_END_PREV:
            affected = (period, (y + 1, m, d))
        else:
            return
        for target in affected:
            ttm_val = _compute_ttm(self.valid_values, target)
            if ttm_val is None:
                self.ttm_cache.pop(target, None)
            else:
                self.ttm_cache[target] = ttm_val

    def apply(self, period: _PeriodKey, rev_key: tuple[object, ...], val: float) -> None:
        prev = self.latest_rev.get(period)
        if prev is not None and prev[0] == rev_key:
            if not ((math.isnan(prev[1]) and math.isnan(val)) or prev[1] == val):
                raise ValueError(
                    f'Ambiguous PIT revision for report_date {period[0]:04d}-{period[1]:02d}-{period[2]:02d}: '
                    'conflicting values share identical revision key'
                )
            return
        self.latest_rev[period] = (rev_key, val)
        if math.isfinite(val):
            self.valid_values[period] = val
            if not self.latest_dirty and (self.latest is None or period > self.latest):
                self.latest = period
            if self.max_heap is not None and period not in self.in_heap:
                self.in_heap.add(period)
                self.pending_heap.append(period)
        else:
            self.valid_values.pop(period, None)
            if period == self.latest:
                self.latest = None
                self.latest_dirty = True
        if self.operation in ('single_quarter', 'yoy'):
            self._refresh_sq_and_yoy(period)
        elif self.operation == 'ttm':
            self._refresh_ttm(period)

    def current_value(self) -> float:
        if self.latest_dirty:
            if not self.valid_values:
                self.latest = None
                self.max_heap = None
                self.in_heap.clear()
                self.pending_heap.clear()
            else:
                if self.max_heap is None:
                    self.max_heap = [(-y, -m, -d) for y, m, d in self.valid_values]
                    heapq.heapify(self.max_heap)
                    self.in_heap = set(self.valid_values)
                    self.pending_heap.clear()
                elif self.pending_heap:
                    for p in self.pending_heap:
                        if p in self.valid_values:
                            heapq.heappush(self.max_heap, (-p[0], -p[1], -p[2]))
                        else:
                            self.in_heap.discard(p)
                    self.pending_heap.clear()
                while self.max_heap:
                    ny, nm, nd = self.max_heap[0]
                    cand = (-ny, -nm, -nd)
                    if cand in self.valid_values:
                        self.latest = cand
                        break
                    heapq.heappop(self.max_heap)
                    self.in_heap.discard(cand)
            self.latest_dirty = False
        if self.latest is None:
            return math.nan
        if self.operation == 'cumulative':
            return self.valid_values[self.latest]
        if self.operation == 'single_quarter':
            return self.sq_cache.get(self.latest, math.nan)
        if self.operation == 'yoy':
            return self.yoy_cache.get(self.latest, math.nan)
        return self.ttm_cache.get(self.latest, math.nan)


def _events_are_ordered(eff_ns: np.ndarray, avail_ns: np.ndarray, rev_cols: list[list[object]]) -> bool:
    n = len(eff_ns)
    if n <= 1:
        return True
    if bool(np.all(eff_ns[:-1] < eff_ns[1:])):
        return True
    if not bool(np.all(eff_ns[:-1] <= eff_ns[1:])):
        return False
    tied = np.flatnonzero(eff_ns[:-1] == eff_ns[1:])
    for i in tied.tolist():
        if avail_ns[i] > avail_ns[i + 1]:
            return False
        if avail_ns[i] < avail_ns[i + 1]:
            continue
        for col in rev_cols:
            a, b = col[i], col[i + 1]
            if a is None and b is None:
                continue
            if a is None:
                break
            if b is None:
                return False
            if a == b:
                continue
            try:
                if a < b:
                    break
                return False
            except TypeError:
                return False
    return True


def scan(
    events: pd.DataFrame,
    cutoffs: Sequence[pd.Timestamp | datetime] | pd.DatetimeIndex,
    value_col: str,
    operation: str,
    *,
    report_col: str = 'report_date',
    available_col: str = 'available_at_utc',
    pub_col: str = 'pub_date',
    announced_col: str = 'announced_at_utc',
    key_col: str = 'instrument_id',
    revision_columns: Sequence[str] = ('pub_date', 'announced_at_utc', 'data_version', 'source'),
    timezone: str = 'Asia/Shanghai',
) -> pd.Series:
    """Single-instrument PIT financial event scanner supporting single_quarter, cumulative, yoy, and ttm.

    Complexity (with ``P`` distinct report periods):
    - Ordered events and ordered cutoffs: ``O(E + T)`` on the regular path and after recovery from
      occasional ``NaN`` rollbacks (lazy deferred heap flush).
    - Adversarial repeated ``NaN`` rollbacks of the current latest period: amortized ``O(E log P + T)``.
    - Unsorted events or cutoffs: ``O(E log E + T log T)``.
    """
    _validate_operation(operation)
    cutoff_idx, cutoff_ns = _normalize_cutoffs(cutoffs)
    _validate_single_instrument(events, key_col)
    series_name, n_cutoffs = f'{value_col}_{operation}', len(cutoff_ns)
    if n_cutoffs == 0:
        return pd.Series([], index=cutoff_idx, dtype=float, name=series_name)
    if events.empty or value_col not in events.columns:
        return pd.Series(np.nan, index=cutoff_idx, dtype=float, name=series_name)
    if report_col not in events.columns:
        raise ValueError(f'events must contain {report_col!r}')

    prep = _ensure_available(
        events, available_col=available_col, pub_col=pub_col, announced_col=announced_col, timezone=timezone, parse_mixed=True,
    )
    avail = prep[available_col]
    report_dt = _parse_report_dates(prep[report_col])
    valid_pos = np.flatnonzero((avail.notna() & report_dt.notna()).to_numpy())
    if len(valid_pos) == 0:
        return pd.Series(np.nan, index=cutoff_idx, dtype=float, name=series_name)

    rep_valid = report_dt.iloc[valid_pos]
    avail_ns_valid = avail.iloc[valid_pos].astype('datetime64[ns, UTC]').array.asi8
    rep_start_ns_valid = (
        rep_valid.dt.tz_localize(timezone, nonexistent='shift_forward', ambiguous=np.ones(len(rep_valid), dtype=bool))
        .dt.tz_convert('UTC')
        .astype('datetime64[ns, UTC]')
        .array.asi8
    )
    eff_vis_ns_valid = np.maximum(avail_ns_valid, rep_start_ns_valid)

    if n_cutoffs <= 1 or bool(np.all(cutoff_ns[:-1] <= cutoff_ns[1:])):
        scan_cutoffs, order = cutoff_ns, None
    else:
        order = np.argsort(cutoff_ns, kind='mergesort')
        scan_cutoffs = cutoff_ns[order]
    in_scope = eff_vis_ns_valid <= int(scan_cutoffs[-1])
    if not np.any(in_scope):
        return pd.Series(np.nan, index=cutoff_idx, dtype=float, name=series_name)

    keep_pos = valid_pos[in_scope]
    rep_in_scope = rep_valid.iloc[in_scope]
    eff_in_scope = eff_vis_ns_valid[in_scope]
    avail_in_scope = avail_ns_valid[in_scope]
    present_rev = [c for c in dict.fromkeys(revision_columns) if c in prep.columns and c not in (report_col, available_col, value_col)]
    rev_raw = [prep[c].iloc[keep_pos].reset_index(drop=True) for c in present_rev]
    rev_norm = [[None if pd.isna(v) else v for v in s.tolist()] for s in rev_raw]

    if _events_are_ordered(eff_in_scope, avail_in_scope, rev_norm):
        eff_list: list[int] = eff_in_scope.tolist()
        avail_list: list[int] = avail_in_scope.tolist()
        periods: list[_PeriodKey] = list(
            zip(rep_in_scope.dt.year.tolist(), rep_in_scope.dt.month.tolist(), rep_in_scope.dt.day.tolist())
        )
        vals: list[float] = pd.to_numeric(prep[value_col].iloc[keep_pos], errors='coerce').to_numpy(dtype=float).tolist()
        rev_cols_norm = rev_norm
    else:
        eff_col, avail_ns_col = '__pit_eff_vis_ns__', '__pit_avail_ns__'
        work = pd.DataFrame(
            {
                eff_col: eff_in_scope,
                avail_ns_col: avail_in_scope,
                '__pit_y__': rep_in_scope.dt.year.to_numpy(dtype=np.int64),
                '__pit_m__': rep_in_scope.dt.month.to_numpy(dtype=np.int64),
                '__pit_d__': rep_in_scope.dt.day.to_numpy(dtype=np.int64),
                '__pit_v__': pd.to_numeric(prep[value_col].iloc[keep_pos], errors='coerce').to_numpy(dtype=float),
                **{c: s for c, s in zip(present_rev, rev_raw)},
            }
        ).sort_values([eff_col, avail_ns_col, *present_rev], kind='mergesort', na_position='first')
        eff_list = work[eff_col].tolist()
        avail_list = work[avail_ns_col].tolist()
        periods = list(zip(work['__pit_y__'].tolist(), work['__pit_m__'].tolist(), work['__pit_d__'].tolist()))
        vals = work['__pit_v__'].tolist()
        rev_cols_norm = [[None if pd.isna(v) else v for v in work[c].tolist()] for c in present_rev]

    if rev_cols_norm:
        rev_keys: list[tuple[object, ...]] = list(zip(avail_list, *rev_cols_norm))
    else:
        rev_keys = [(a,) for a in avail_list]

    state = _PitScanState(operation)
    n_events, ev_idx, cur_out = len(eff_list), 0, math.nan
    scanned = np.empty(n_cutoffs, dtype=float)
    for t_idx, c_ns in enumerate(scan_cutoffs.tolist()):
        advanced = False
        while ev_idx < n_events and eff_list[ev_idx] <= c_ns:
            state.apply(periods[ev_idx], rev_keys[ev_idx], vals[ev_idx])
            ev_idx += 1
            advanced = True
        if advanced:
            cur_out = state.current_value()
        scanned[t_idx] = cur_out

    if order is not None:
        out = np.empty(n_cutoffs, dtype=float)
        out[order] = scanned
    else:
        out = scanned
    return pd.Series(out, index=cutoff_idx, dtype=float, name=series_name)


def scan_reference_as_of(
    events: pd.DataFrame,
    *,
    as_of_utc: datetime | pd.Timestamp,
    value_col: str,
    operation: str,
    report_col: str = 'report_date',
    available_col: str = 'available_at_utc',
    pub_col: str = 'pub_date',
    announced_col: str = 'announced_at_utc',
    key_col: str = 'instrument_id',
    revision_columns: Sequence[str] = ('pub_date', 'announced_at_utc', 'data_version', 'source'),
    timezone: str = 'Asia/Shanghai',
) -> float:
    """Single-cutoff reference evaluator built directly on ``restore_pit_report_history``."""
    _validate_operation(operation)
    cutoff = pd.Timestamp(as_of_utc)
    if pd.isna(cutoff) or not _is_utc_tz(cutoff.tzinfo):
        raise ValueError('as_of_utc must be timezone-aware UTC')
    _validate_single_instrument(events, key_col)
    if events.empty or value_col not in events.columns:
        return math.nan
    if report_col not in events.columns:
        raise ValueError(f'events must contain {report_col!r}')
    prep = _ensure_available(
        events, available_col=available_col, pub_col=pub_col, announced_col=announced_col, timezone=timezone, parse_mixed=True,
    )
    present_rev = [c for c in dict.fromkeys(revision_columns) if c in prep.columns and c not in (report_col, available_col, value_col)]
    internal_key = '__pit_scan_key__'
    slim = prep[[report_col, available_col, *present_rev, value_col]].reset_index(drop=True)
    slim[report_col] = _parse_report_dates(slim[report_col])
    slim[internal_key] = '__single__'
    slim[value_col] = pd.to_numeric(slim[value_col], errors='coerce').astype(float)
    restored = restore_pit_report_history(
        slim, as_of_utc=cutoff, key_col=internal_key, report_col=report_col,
        available_col=available_col, revision_columns=present_rev, timezone=timezone,
    )
    if restored.empty:
        return math.nan
    valid_values: dict[_PeriodKey, float] = {}
    for rd, val in zip(restored[report_col], restored[value_col]):
        if pd.notna(rd) and pd.notna(val) and math.isfinite(float(val)):
            ts = pd.Timestamp(rd)
            valid_values[(ts.year, ts.month, ts.day)] = float(val)
    return math.nan if not valid_values else _eval_period_operation(valid_values, max(valid_values), operation)


def compute_pit_ttm_as_of(events: pd.DataFrame, *, value_col: str, as_of_utc: datetime | pd.Timestamp, instruments: Sequence[str] | None = None, report_col: str = 'report_date', available_col: str = 'available_at_utc', pub_col: str = 'pub_date', announced_col: str = 'announced_at_utc', key_col: str = 'instrument_id', revision_columns: Sequence[str] = ('pub_date', 'announced_at_utc', 'data_version', 'source'), timezone: str = 'Asia/Shanghai', period_kind: str = 'ytd_cumulative') -> pd.Series:
    """Compute strictly PIT TTM (or point-in-time balance) values per instrument as of ``as_of_utc``."""
    if period_kind not in _VALID_PERIOD_KINDS:
        raise ValueError(f'Unsupported period_kind {period_kind!r}')
    if pd.Timestamp(as_of_utc).tzinfo is None:
        raise ValueError('as_of_utc must be timezone-aware UTC')
    idx = pd.Index(sorted(set(instruments)), name=key_col, dtype=object) if instruments is not None else None
    empty = lambda: pd.Series(np.nan, index=idx if idx is not None else pd.Index([], name=key_col, dtype=object), dtype=float, name=f'{value_col}_ttm')
    if events.empty or value_col not in events.columns:
        return empty()
    prep = _ensure_available(events, available_col=available_col, pub_col=pub_col, announced_col=announced_col, timezone=timezone)
    restored = restore_pit_report_history(prep, as_of_utc=as_of_utc, key_col=key_col, report_col=report_col, available_col=available_col, revision_columns=revision_columns, timezone=timezone)
    if restored.empty:
        return empty()
    restored[value_col] = pd.to_numeric(restored[value_col], errors='coerce')
    results: dict[str, float] = {}
    for inst, grp in restored.groupby(key_col, sort=False):
        by_p = {pd.Timestamp(rd).normalize(): float(v) for rd, v in zip(grp[report_col], grp[value_col]) if pd.notna(rd) and pd.notna(v) and np.isfinite(v)}
        if not by_p:
            continue
        latest = max(by_p)
        if period_kind == 'point' or latest.month == 12:
            results[str(inst)] = by_p[latest]
        elif latest.month in (3, 6, 9):
            pfy, psame = pd.Timestamp(latest.year - 1, 12, 31), pd.Timestamp(latest.year - 1, latest.month, latest.day)
            if pfy in by_p and psame in by_p:
                results[str(inst)] = by_p[latest] + by_p[pfy] - by_p[psame]
    series = pd.Series(results, dtype=float, name=f'{value_col}_ttm').rename_axis(key_col)
    return series.reindex(idx) if idx is not None else series.sort_index()


def compute_pit_ttm_panel(events: pd.DataFrame, *, dates: Sequence[pd.Timestamp] | pd.DatetimeIndex, instruments: Sequence[str], value_col: str, calendar: CalendarSlot | None = None, timezone: str = 'Asia/Shanghai', period_kind: str = 'ytd_cumulative', report_col: str = 'report_date', available_col: str = 'available_at_utc', pub_col: str = 'pub_date', announced_col: str = 'announced_at_utc', key_col: str = 'instrument_id', revision_columns: Sequence[str] = ('pub_date', 'announced_at_utc', 'data_version', 'source')) -> pd.DataFrame:
    """Compute a wide ``(date x instrument)`` PIT TTM panel with strict per-cutoff causality."""
    if period_kind not in _VALID_PERIOD_KINDS:
        raise ValueError(f'Unsupported period_kind {period_kind!r}')
    date_index, cols = pd.DatetimeIndex(dates), pd.Index(sorted(set(instruments)), name='code', dtype=object)
    if date_index.empty or cols.empty:
        return pd.DataFrame(index=date_index.rename('date'), columns=cols, dtype=float)
    prep = _ensure_available(events, available_col=available_col, pub_col=pub_col, announced_col=announced_col, timezone=timezone) if not events.empty else events
    if date_index.tz is not None:
        cutoffs = [ts.tz_convert('UTC') for ts in date_index]
    elif calendar is not None:
        lo_d, hi_d = max(date_index.min().normalize(), pd.Timestamp(calendar.start)), min(date_index.max().normalize(), pd.Timestamp(calendar.end))
        grid = calendar.bar_grid('1d', lo_d, hi_d) if lo_d <= hi_d else pd.DataFrame(columns=['session_id', 'timestamp_utc'])
        cmap = dict(zip(pd.to_datetime(grid['session_id']).dt.normalize(), pd.to_datetime(grid['timestamp_utc'], utc=True)))
        cutoffs = [cmap.get(ts.normalize(), (ts.normalize() + pd.Timedelta(hours=15)).tz_localize(timezone).tz_convert('UTC')) for ts in date_index]
    else:
        cutoffs = [(ts.normalize() + pd.Timedelta(hours=15)).tz_localize(timezone).tz_convert('UTC') for ts in date_index]
    rows = [compute_pit_ttm_as_of(prep, value_col=value_col, as_of_utc=c, instruments=cols, report_col=report_col, available_col=available_col, pub_col=pub_col, announced_col=announced_col, key_col=key_col, revision_columns=revision_columns, timezone=timezone, period_kind=period_kind) for c in cutoffs]
    return pd.DataFrame(rows, index=date_index.rename('date'), columns=cols, dtype=float)


__all__ = ['compute_pit_ttm_as_of', 'compute_pit_ttm_panel', 'scan', 'scan_reference_as_of']
