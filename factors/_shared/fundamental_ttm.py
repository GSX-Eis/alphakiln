"""Pure PIT multi-period financial TTM computation built on ``utils.slots.pit_manifest``."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import pandas as pd

from utils.slots.contracts import CalendarSlot
from utils.slots.pit_manifest import compute_pit_available_at_utc, restore_pit_report_history

_VALID_PERIOD_KINDS = frozenset({'ytd_cumulative', 'point'})


def _ensure_available(events: pd.DataFrame, *, available_col: str, pub_col: str, announced_col: str, timezone: str) -> pd.DataFrame:
    out = events.copy()
    if available_col in out.columns:
        out[available_col] = pd.to_datetime(out[available_col], utc=True, errors='coerce').astype('datetime64[ns, UTC]')
        return out
    if pub_col not in out.columns:
        raise ValueError(f'events must contain {available_col!r} or {pub_col!r}')
    out[available_col] = compute_pit_available_at_utc(out[pub_col], clock_kind='published', timezone=timezone, precise_utc=out[announced_col] if announced_col in out.columns else None)
    return out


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


__all__ = ['compute_pit_ttm_as_of', 'compute_pit_ttm_panel']
