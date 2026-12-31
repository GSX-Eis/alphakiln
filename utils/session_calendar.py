"""PMC session snapshots, corrected by versioned evidence; never infer from prices."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, time
from functools import cached_property, lru_cache
import hashlib
import json
from numbers import Integral
from pathlib import Path
import re
from types import MappingProxyType
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import exchange_calendars
import numpy as np
import pandas as pd
import pandas_market_calendars as pmc

from utils.contracts.bar_contracts import _utc
from utils.time_axis import BarSchedule, Frequency

View = Literal['ETH', 'RTH']
Segment = tuple[pd.Timestamp, pd.Timestamp]
DEFAULT_OVERRIDES = Path(__file__).resolve().parents[1] / 'config/markets/_shared/calendar_overrides.yaml'
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/markets/cn_equity/calendar.yaml'
VERIFIED_XSHG = 'LOCAL_A_SHARE_XSHG_CROSSCHECKED'
CALENDAR_EDGE_PADDING = pd.Timedelta(days=14)
UTC_24X7 = 'UTC_24X7'
BINANCE_UTC = 'BINANCE_UTC'
# Exact 24/7 UTC half-open [00:00, next 00:00) schedule matching legacy crypto_binance_spot_v1.
_UTC_24X7_SESSIONS: Mapping[str, object] = MappingProxyType({
    'timezone': 'UTC',
    'weekdays': (0, 1, 2, 3, 4, 5, 6),
    'segments': (MappingProxyType({'open': '00:00', 'close': '00:00', 'open_day_offset': 0, 'close_day_offset': 1}),),
})
BUILTIN_CALENDARS: Mapping[str, Mapping[str, object]] = MappingProxyType({
    UTC_24X7: _UTC_24X7_SESSIONS,
    BINANCE_UTC: _UTC_24X7_SESSIONS,
})
BUILTIN_CALENDAR_IDS: frozenset[str] = frozenset(BUILTIN_CALENDARS)
_CALENDAR_ALIASES: Mapping[str, str] = MappingProxyType({
    'NQ': 'CME Globex Equity',
    'ES': 'CME Globex Equity',
    'CME': 'CME Globex Equity',
    'CMEGlobex_Equity': 'CME Globex Equity',
})
_PMC_CALENDAR_NAMES: frozenset[str] = frozenset(pmc.get_calendar_names())


_OVERRIDES_CACHE: ContextVar[dict[str, tuple[tuple[str, int, int, str], bytes]] | None] = ContextVar(
    'session_calendar_overrides_cache', default=None
)
_PINNED_DEFAULT_OVERRIDES: ContextVar[Path | None] = ContextVar(
    'session_calendar_pinned_default_overrides', default=None
)
_PINNED_TZ_CACHE: ContextVar[dict[int, tuple[object, str]] | None] = ContextVar(
    'session_calendar_pinned_tz_cache', default=None
)


@contextmanager
def pin_default_overrides(overrides_path: str | Path) -> Iterator[None]:
    """Pin DEFAULT_OVERRIDES resolution for this execution context."""
    token = _PINNED_DEFAULT_OVERRIDES.set(Path(overrides_path))
    try:
        yield
    finally:
        _PINNED_DEFAULT_OVERRIDES.reset(token)


@contextmanager
def pin_overrides_cache() -> Iterator[None]:
    """Pin overrides_cache_key() and calendar timezone lookups within the active context."""
    if _OVERRIDES_CACHE.get() is not None:
        yield
        return
    ovr_token = _OVERRIDES_CACHE.set({})
    tz_token = _PINNED_TZ_CACHE.set({})
    try:
        yield
    finally:
        _PINNED_TZ_CACHE.reset(tz_token)
        _OVERRIDES_CACHE.reset(ovr_token)


_WEEKMASK_WEEKDAYS: Mapping[str, int] = MappingProxyType({
    'Mon': 0, 'Tue': 1, 'Wed': 2, 'Thu': 3, 'Fri': 4, 'Sat': 5, 'Sun': 6,
})


def _annual_sessions_from_weekdays(active_weekdays: set[int]) -> float:
    n = len(active_weekdays)
    if n == 7:
        return 365.0
    if n == 5 or n == 0:
        return 252.0
    return 365.0 * n / 7.0


def _pmc_annual_sessions_basis(calendar: object, padded_eth: Mapping[str, Session]) -> float:
    raw = getattr(calendar, 'weekmask', None)
    if isinstance(raw, str):
        days = {_WEEKMASK_WEEKDAYS[tok] for tok in raw.split() if tok in _WEEKMASK_WEEKDAYS}
        if days:
            return _annual_sessions_from_weekdays(days)
    active_days = pd.DatetimeIndex([day for day, sess in padded_eth.items() if sess.segments])
    return _annual_sessions_from_weekdays(set(active_days.weekday.tolist()))


def _validate_annual_sessions_basis(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'annual_sessions_basis must be a finite positive number, got {value!r}')
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f'annual_sessions_basis must be a finite positive number, got {value!r}')
    return val


@lru_cache(maxsize=64)
def _standard_calendar_annual_sessions(calendar_id: str) -> float | None:
    """Return declarative annual sessions for known builtin or PMC calendar IDs, else None."""
    if not isinstance(calendar_id, str) or not calendar_id:
        return None
    if calendar_id in BUILTIN_CALENDARS:
        weekdays = set(BUILTIN_CALENDARS[calendar_id].get('weekdays', ()))
        return _annual_sessions_from_weekdays(weekdays) if weekdays else None
    resolved = 'XSHG' if calendar_id == VERIFIED_XSHG else _CALENDAR_ALIASES.get(calendar_id, calendar_id)
    if resolved not in _PMC_CALENDAR_NAMES:
        return None
    try:
        cal = pmc.get_calendar(resolved)
    except (KeyError, ValueError, RuntimeError):
        return None
    raw = getattr(cal, 'weekmask', None)
    if isinstance(raw, str):
        days = {_WEEKMASK_WEEKDAYS[tok] for tok in raw.split() if tok in _WEEKMASK_WEEKDAYS}
        if days:
            return _annual_sessions_from_weekdays(days)
    return None


def _annual_sessions_from_explicit_dates(
    session_dates: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    use_intervals: bool = False,
) -> float:
    """Freeze static session basis for explicit dates-only calendars from full declared span."""
    if len(session_dates) == 0:
        return 252.0
    active_weekdays = set(session_dates.weekday.tolist())
    span_days = int((end - start).days) + 1
    short_fallback = (
        365.0
        if len(active_weekdays) == 7
        else (365.0 * 6.0 / 7.0 if len(active_weekdays) == 6 else 252.0)
    )
    if span_days <= 6:
        # Sub-week explicit windows cannot distinguish holidays/weekends from true sparse schedules.
        return short_fallback
    if use_intervals and len(session_dates) >= 2 and (interval_days := int((end - start).days)) > 0:
        raw = 365.0 * (len(session_dates) - 1) / float(interval_days)
    else:
        raw = 365.0 * len(session_dates) / float(span_days)
    empirical = min(_annual_sessions_from_weekdays(active_weekdays), raw)
    if span_days >= 13:
        return empirical
    if empirical == short_fallback:
        return short_fallback
    # Blend log-linearly across 7..12 days so relative step ratios stay smooth at both 6->7d and 12->13d.
    t = (span_days - 6) / 7.0
    return short_fallback * ((empirical / short_fallback) ** t)


def _declared_custom_dates(spec: Mapping[str, object]) -> pd.DatetimeIndex:
    dates = {_date(day) for day in spec.get('dates', ())}
    for day_str, val in (spec.get('overrides') or {}).items():
        day = _date(day_str)
        if val is None:
            dates.discard(day)
        else:
            dates.add(day)
    return pd.DatetimeIndex(sorted(dates), dtype='datetime64[ns]')


def _segment_anchored_bar_count(durations_ns: Iterable[int], width_ns: int) -> int:
    total = 0
    for seg_ns in durations_ns:
        if seg_ns > 0:
            total += 1 if width_ns >= seg_ns else (seg_ns + width_ns - 1) // width_ns
    return total


def _regular_bars_per_session(cal: object, parsed: Frequency) -> int:
    """Derive regular-session intraday bar count from declared template or padded schedule."""
    BarSchedule(cal, parsed, view='ETH')  # Enforce schedule/domestic-futures preconditions fail-closed.
    width_ns = int(parsed.duration.value)
    template = getattr(cal, '_regular_session_template', None)
    if template:
        durations = (
            (right - left) * 86_400_000_000_000
            + ((closing.hour * 3600 + closing.minute * 60 + closing.second)
               - (opening.hour * 3600 + opening.minute * 60 + opening.second)) * 1_000_000_000
            for opening, closing, left, right in template
        )
        bars = _segment_anchored_bar_count(durations, width_ns)
        if bars > 0:
            return bars
    padded = getattr(cal, '_padded_sessions', None)
    eth_sessions = list(padded['ETH'].values()) if isinstance(padded, dict) and 'ETH' in padded else []
    counts = [
        n for sess in eth_sessions
        if getattr(sess, 'segments', ())
        and (n := _segment_anchored_bar_count((int((b - a).value) for a, b in sess.segments), width_ns)) > 0
    ]
    if not counts:
        raise ValueError(f'Cannot determine bars per session for {parsed.canonical!r} from calendar')
    return max(Counter(counts).items(), key=lambda kv: (kv[1], kv[0]))[0]


def _calendar_base_annual_sessions(cal: object | None) -> float:
    if cal is None:
        return 252.0
    basis = getattr(cal, '_annual_sessions_basis', None)
    if isinstance(basis, (int, float, np.integer, np.floating)) and not isinstance(basis, (bool, np.bool_)):
        val = float(basis)
        if np.isfinite(val) and val > 0.0:
            return val
    padded = getattr(cal, '_padded_sessions', None)
    if isinstance(padded, dict) and 'ETH' in padded and padded['ETH']:
        active_days = pd.DatetimeIndex(
            [day for day, sess in padded['ETH'].items() if getattr(sess, 'segments', ())]
        )
        return _annual_sessions_from_weekdays(set(active_days.weekday.tolist()))
    cal_id = getattr(cal, 'calendar_id', None)
    if isinstance(cal_id, str) and (standard_basis := _standard_calendar_annual_sessions(cal_id)) is not None:
        return standard_basis
    sessions_fn = getattr(cal, 'sessions', None)
    if callable(sessions_fn):
        try:
            sess = sessions_fn()
        except (AttributeError, TypeError, ValueError):
            return 252.0
        if len(sess) == 0:
            return 252.0
        idx = pd.DatetimeIndex(sess)
        start = getattr(cal, 'start', idx.min())
        end = getattr(cal, 'end', idx.max())
        return _annual_sessions_from_explicit_dates(idx, pd.Timestamp(start), pd.Timestamp(end))
    return 252.0


def calendar_annual_periods(
    cal: object | None,
    frequency: str | Frequency = '1d',
    *,
    series_unit: Literal['session', 'period'] = 'session',
) -> float:
    """Derive static annualized period count from a declared calendar and frequency.

    Strictly static (invariant to evaluation slice length / I1):
    - ``1w`` (week): always ``52.0``.
    - ``1d`` or intraday with ``series_unit='session'``: ``365.0`` (7-day),
      ``252.0`` (5-day), ``365.0 * len(weekdays) / 7.0`` (1-4 or 6 weekdays),
      or frozen full-coverage density for explicit dates-only calendars.
    - intraday with ``series_unit='period'``: sessions/year * regular bars/session.
    - unsupported frequencies (e.g. ``1M``) fail closed with ``ValueError``.
    """
    if series_unit not in ('session', 'period'):
        raise ValueError(f"series_unit must be 'session' or 'period', got {series_unit!r}")
    parsed = frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
    if not parsed.is_valid:
        raise ValueError(f'Invalid frequency: {frequency!r}')
    if parsed.kind == 'week':
        return 52.0
    sessions_per_year = _calendar_base_annual_sessions(cal)
    if parsed.kind == 'session' or series_unit == 'session':
        return sessions_per_year
    if cal is None or not hasattr(cal, '_intervals'):
        raise ValueError(
            f'Intraday period annualization for {parsed.canonical!r} requires a SessionCalendar with a clock'
        )
    regular_bars = _regular_bars_per_session(cal, parsed)
    return float(sessions_per_year * regular_bars)


def calendar_annual_sessions(cal: object | None) -> float:
    """Derive annualized session count from a calendar's declared schedule."""
    return calendar_annual_periods(cal, '1d')


def calendar_timezone(calendar) -> str:
    """Return calendar timezone while reusing pinned context lookups when active."""
    tz_cache = _PINNED_TZ_CACHE.get()
    cal_id = id(calendar)
    if tz_cache is not None and cal_id in tz_cache:
        return tz_cache[cal_id][1]
    tz = getattr(calendar, 'timezone', None) or getattr(getattr(calendar, 'override', None), 'timezone', None)
    if tz is None:
        tz = calendar.default.timezone
    if tz_cache is not None:
        tz_cache[cal_id] = (calendar, tz)
    return tz


def resolve_calendar_identity(
    calendar, cache: dict[int, tuple[object, object, object, object | None]],
) -> tuple[object, object, object | None]:
    """Resolve a calendar's underlying clock, cache key, and hash once per unique object."""
    cal_id = id(calendar)
    cached = cache.get(cal_id)
    if cached is None:
        cal_hash = getattr(calendar, 'calendar_hash', None)
        clock = getattr(calendar, 'default', calendar)
        cached = (calendar, clock, cal_hash or cal_id, cal_hash)
        cache[cal_id] = cached
    return cached[1], cached[2], cached[3]


def _load_overrides_yaml(resolved: Path) -> tuple[dict[str, object], bytes]:
    from utils.config import ConfigError
    from utils.config.schemas.markets import CalendarOverridesConfig, load_market_yaml
    try:
        spec = load_market_yaml(resolved)
    except ConfigError as exc:
        raise ValueError(f'Invalid calendar overrides YAML ({exc})') from exc
    CalendarOverridesConfig.model_validate(spec)
    # Serialize YAML overrides as canonical indent=2 JSON bytes for deterministic overrides_sha256 in calendar_hash.
    return spec, (json.dumps(spec, indent=2) + '\n').encode('utf-8')


def _overrides_snapshot(overrides_path: str | Path | None = None) -> tuple[tuple[str, int, int, str], bytes]:
    default_target = _PINNED_DEFAULT_OVERRIDES.get() or DEFAULT_OVERRIDES
    target = Path(default_target if overrides_path is None else overrides_path)
    cache = _OVERRIDES_CACHE.get()
    fmt = 'yaml' if target.suffix.lower() in ('.yaml', '.yml') else 'json'
    cache_id = f'{fmt}:{target}' if cache is not None else None
    if cache is not None and cache_id in cache:
        return cache[cache_id]
    resolved = target.resolve()
    resolved_str = str(resolved)
    resolved_cache_id = f'{fmt}:{resolved_str}'
    if cache is not None and resolved_cache_id in cache:
        entry = cache[resolved_cache_id]
        cache[cache_id] = entry
        return entry
    stat = resolved.stat()
    raw = _load_overrides_yaml(resolved)[1] if fmt == 'yaml' else resolved.read_bytes()
    key = resolved_str, stat.st_mtime_ns, stat.st_size, hashlib.sha256(raw).hexdigest()
    entry = (key, raw)
    if cache is not None and cache_id is not None:
        cache[cache_id] = entry
        cache[resolved_cache_id] = entry
    return entry


def overrides_cache_key(overrides_path: str | Path | None = None) -> tuple[str, int, int, str]:
    """Return path, stat, and content digest so cached calendars invalidate on override edits."""
    return _overrides_snapshot(overrides_path)[0]


def _load_mapping_file(path: str | Path) -> dict[str, object]:
    target = Path(path)
    if target.suffix.lower() in ('.yaml', '.yml'):
        from utils.config.schemas.markets import TradingCalendarConfig, load_market_yaml
        return TradingCalendarConfig.model_validate(load_market_yaml(target)).model_dump()
    return json.loads(target.read_text(encoding='utf-8'))


def _load_overrides(overrides_path: str | Path | None) -> tuple[dict[str, object], bytes]:
    default_target = _PINNED_DEFAULT_OVERRIDES.get() or DEFAULT_OVERRIDES
    resolved = Path(default_target if overrides_path is None else overrides_path)
    if _OVERRIDES_CACHE.get() is not None:
        digest_raw = _overrides_snapshot(resolved)[1]
        spec = json.loads(digest_raw)
    elif resolved.suffix.lower() in ('.yaml', '.yml'):
        spec, digest_raw = _load_overrides_yaml(resolved)
    else:
        digest_raw = resolved.read_bytes()
        spec = json.loads(digest_raw)
    if not isinstance(spec, dict) or spec.get('schema_version') != 1 or not isinstance(spec.get('calendars'), dict):
        raise ValueError('Calendar overrides require schema_version 1 and calendars')
    return spec, digest_raw


class CalendarCoverageError(ValueError):
    """Requested dates/history are outside the declared calendar coverage."""


def _date(value: str | pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(value)
    if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
        raise ValueError('Session date must be a finite, normalized, timezone-naive date')
    return day


def _day(value: str | pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(value)
    if pd.isna(day) or day.tzinfo is not None:
        raise ValueError('Calendar dates must be finite, timezone-naive local market dates')
    return day.normalize()


@dataclass(frozen=True)
class Session:
    session_date: str
    segments: tuple[Segment, ...]


def _segments(row: pd.Series, open_close_map: dict) -> tuple[Segment, ...]:
    opening, closing = row['market_open'], row['market_close']
    cuts = []
    pending = None
    for name in row.index:
        if name in ('market_open', 'market_close'):
            continue
        is_open = open_close_map.get(name)
        if name.startswith('interruption_start_'):
            is_open = False
        elif name.startswith('interruption_end_'):
            is_open = True
        if is_open is False:
            if pending is not None:
                raise ValueError('Unpaired PMC session boundary')
            pending = name
        elif is_open is True:
            if pending is None:
                raise ValueError('Unpaired PMC session boundary')
            if pd.notna(row[pending]) or pd.notna(row[name]):
                cuts.append((row[pending], row[name]))
            pending = None
    if pending is not None:
        raise ValueError('Unpaired PMC session boundary')
    segments = [(opening, closing)]
    for left, right in cuts:
        if pd.isna(left) or pd.isna(right) or right < left:
            raise ValueError('Invalid PMC interruption')
        if left == right:
            continue
        segments = [(a, b) for start, end in segments
                    for a, b in ((start, min(end, left)), (max(start, right), end)) if a < b]
    return tuple(segments)


def _schedule(name: str, start: pd.Timestamp, end: pd.Timestamp,
              overrides: dict) -> tuple[dict[str, tuple[Segment, ...]], str]:
    calendar = pmc.get_calendar(name)
    if calendar.name == 'XSGO' and 'market_close' not in calendar.market_times:
        # PMC's mirror omits XSGO's dynamic close_times property.
        frame = exchange_calendars.get_calendar('XSGO', start=start, end=end).schedule.rename(
            columns={'open': 'market_open', 'close': 'market_close'})
    else:
        frame = calendar.schedule(start, end, interruptions=True)
        # PMC extends discontinued boundaries using their last historical time.
        for boundary, cutoff in calendar.discontinued_market_times.items():
            if boundary in frame.columns:
                frame.loc[frame.index >= pd.Timestamp(cutoff), boundary] = pd.NaT
    sessions = {day.strftime('%Y-%m-%d'): _segments(row, calendar.open_close_map)
                for day, row in frame.iterrows()}
    corrections = overrides.get(name, {})
    for kind in ('remove_sessions', 'add_sessions', 'special_sessions'):
        entries = corrections.get(kind, [])
        seen = set()
        for entry in entries:
            day = _date(entry['session_date']).strftime('%Y-%m-%d')
            if day in seen or not isinstance(entry.get('source'), str) or not entry['source'].strip():
                raise ValueError('Each calendar correction needs a unique date and verification source')
            seen.add(day)
            if not start <= pd.Timestamp(day) <= end:
                continue
            if kind == 'remove_sessions':
                sessions.pop(day, None)
                continue
            segments = []
            for left, right in entry['segments']:
                a, b = pd.Timestamp(left), pd.Timestamp(right)
                _utc(a, 'segment_open_utc')
                _utc(b, 'segment_close_utc')
                if a >= b or (segments and a < segments[-1][1]):
                    raise ValueError('Correction segments must be ordered, disjoint and nonempty')
                segments.append((a, b))
            if not segments:
                raise ValueError('Open sessions require segments')
            sessions[day] = tuple(segments)
    return dict(sorted(sessions.items())), str(calendar.tz)


def _wall_time(value: str) -> time:
    if isinstance(value, str):
        try:
            parsed = time.fromisoformat(value)
            if value in (parsed.isoformat(timespec='minutes'), parsed.isoformat(timespec='seconds')):
                return parsed
        except ValueError:
            pass
    raise ValueError('Local times must be HH:MM or HH:MM:SS')


def _local_instant(day: pd.Timestamp, clock: time, timezone: ZoneInfo) -> pd.Timestamp:
    local = pd.Timestamp(datetime.combine(day, clock))
    localized = local.tz_localize(timezone, ambiguous='NaT', nonexistent='NaT')
    if pd.isna(localized):
        raise ValueError(f'Ambiguous or nonexistent local session time: {local} in {timezone}')
    return localized.tz_convert('UTC').as_unit('ns')


def _session_template(value: object) -> tuple[tuple[time, time, int, int], ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError('An open custom session requires segments')
    segments = []
    for item in value:
        if (not isinstance(item, Mapping) or not {'open', 'close'} <= item.keys()
                or item.keys() - {'open', 'close', 'open_day_offset', 'close_day_offset'}):
            raise ValueError('Custom segments require open and close local times')
        opening, closing = _wall_time(item['open']), _wall_time(item['close'])
        left = item.get('open_day_offset', -1 if closing <= opening else 0)
        right = item.get('close_day_offset', 0)
        if any(type(offset) is not int or offset not in (-1, 0, 1) for offset in (left, right)):
            raise ValueError('Custom segment day offsets must be -1, 0 or 1')
        if (left, opening) >= (right, closing):
            raise ValueError('Custom segment open must precede close')
        if segments and (left, opening) < (segments[-1][3], segments[-1][1]):
            raise ValueError('Custom segments must be ordered and disjoint')
        segments.append((opening, closing, left, right))
    return tuple(segments)


def _custom_schedule(spec: Mapping[str, object], start: pd.Timestamp, end: pd.Timestamp
                     ) -> tuple[dict[str, tuple[Segment, ...]], str]:
    if (not isinstance(spec, Mapping) or not {'timezone', 'segments'} <= spec.keys()
            or spec.keys() - {'timezone', 'segments', 'weekdays', 'dates', 'overrides'}):
        raise ValueError('custom_sessions requires timezone, segments and weekdays or dates')
    try:
        timezone = ZoneInfo(spec['timezone'])
    except (TypeError, ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError('custom_sessions requires an IANA timezone') from exc
    weekdays, dates = spec.get('weekdays', ()), spec.get('dates', ())
    if not isinstance(weekdays, (list, tuple)) or any(type(n) is not int or n not in range(7) for n in weekdays):
        raise ValueError('Custom weekdays must be integers 0 (Monday) through 6 (Sunday)')
    if not isinstance(dates, (list, tuple)) or any(not isinstance(day, str) for day in dates):
        raise ValueError('Custom dates must be a list of date strings')
    if not weekdays and not dates:
        raise ValueError('Declare custom weekdays or dates')
    dates = {_date(day) for day in dates}
    default = _session_template(spec['segments'])
    raw_overrides = spec.get('overrides', {})
    if not isinstance(raw_overrides, Mapping) or any(not isinstance(day, str) for day in raw_overrides):
        raise ValueError('Custom overrides must map dates to segments or null (closed)')
    overrides = {_date(day): () if value is None else _session_template(value)
                 for day, value in raw_overrides.items()}
    if len(overrides) != len(raw_overrides):
        raise ValueError('Custom overrides contain duplicate session dates')
    result = {}
    for day in pd.date_range(start, end):
        template = overrides.get(day, default if day.weekday() in weekdays or day in dates else ())
        if template:
            segments = tuple((_local_instant(day + pd.Timedelta(days=left), opening, timezone),
                              _local_instant(day + pd.Timedelta(days=right), closing, timezone))
                             for opening, closing, left, right in template)
            result[day.strftime('%Y-%m-%d')] = segments
    return result, timezone.key


@dataclass(frozen=True)
class _CalendarHashContext:
    calendar_key: str
    reference_key: str
    timezone: str
    overrides_sha256: str
    sessions: dict[View, dict[str, Session]]
    daily_anchor: str = 'close'
    custom_eth: dict[str, tuple[Segment, ...]] | None = None


def _compute_calendar_hash_from_context(
    ctx: _CalendarHashContext, start: pd.Timestamp, end: pd.Timestamp,
) -> str:
    payload = {
        'calendar': ctx.calendar_key,
        'reference': ctx.reference_key,
        'start': str(start),
        'end': str(end),
        'timezone': ctx.timezone,
        'overrides_sha256': ctx.overrides_sha256,
        'sessions': {
            v: [(item.session_date, [(a.isoformat(), b.isoformat()) for a, b in item.segments])
                for item in days.values()]
            for v, days in ctx.sessions.items()
        },
    }
    if ctx.daily_anchor != 'close':
        payload['daily_anchor'] = ctx.daily_anchor
    if ctx.custom_eth is not None:
        payload['custom_sessions'] = [
            (day, [(a.isoformat(), b.isoformat()) for a, b in segments])
            for day, segments in ctx.custom_eth.items()
        ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _slice_hash_context(
    ctx: _CalendarHashContext, start: pd.Timestamp, end: pd.Timestamp,
) -> _CalendarHashContext:
    sub_sessions = {
        v: {day: item for day, item in days.items() if start <= pd.Timestamp(day) <= end}
        for v, days in ctx.sessions.items()
    }
    sub_custom_eth = (
        {
            day: segments
            for day, segments in ctx.custom_eth.items()
            if start - CALENDAR_EDGE_PADDING <= pd.Timestamp(day) <= end + CALENDAR_EDGE_PADDING
        }
        if ctx.custom_eth is not None
        else None
    )
    return _CalendarHashContext(
        calendar_key=ctx.calendar_key,
        reference_key=ctx.reference_key,
        timezone=ctx.timezone,
        overrides_sha256=ctx.overrides_sha256,
        sessions=sub_sessions,
        daily_anchor=ctx.daily_anchor,
        custom_eth=sub_custom_eth,
    )


def _compute_calendar_hash(
    calendar_key: str,
    reference_key: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    timezone: str,
    overrides_raw: bytes,
    sessions: dict[View, dict[str, Session]],
    *,
    daily_anchor: str = 'close',
    custom_eth: dict[str, tuple[Segment, ...]] | None = None,
) -> str:
    ctx = _CalendarHashContext(
        calendar_key=calendar_key,
        reference_key=reference_key,
        timezone=timezone,
        overrides_sha256=hashlib.sha256(overrides_raw).hexdigest(),
        sessions=sessions,
        daily_anchor=daily_anchor,
        custom_eth=custom_eth,
    )
    return _compute_calendar_hash_from_context(ctx, start, end)


class SessionCalendar:
    """Declared session-date coverage and UTC segments for ETH and derived RTH.

    NQ/ES resolve to CME Globex Equity with an NYSE RTH reference.
    Callers declare the calendar and coverage explicitly.
    """

    def __init__(self, calendar_id: str, start_date: str | pd.Timestamp | None = None,
                 end_date: str | pd.Timestamp | None = None, *, rth_reference_calendar: str | None = None,
                 overrides_path: str | Path | None = None,
                 custom_sessions: Mapping[str, object] | None = None, daily_anchor: str = 'close') -> None:
        effective_custom = custom_sessions
        if effective_custom is None and calendar_id in BUILTIN_CALENDARS:
            effective_custom = BUILTIN_CALENDARS[calendar_id]
        self.calendar_id = _CALENDAR_ALIASES.get(calendar_id, calendar_id) if effective_custom is None else calendar_id
        calendar = pmc.get_calendar(self.calendar_id) if effective_custom is None else None
        self.is_domestic_futures = calendar is not None and calendar.__class__.__module__.endswith('.china_futures')
        if start_date is None or end_date is None:
            raise ValueError('Declare start_date and end_date for calendar coverage')
        self.start, self.end = _date(start_date), _date(end_date)
        if self.start > self.end:
            raise ValueError('Calendar start must not follow end')
        default_reference = self.calendar_id
        if calendar is not None and self.calendar_id in ('CME Globex Equity', 'CME_Equity'):
            default_reference = 'NYSE'
        elif self.is_domestic_futures and not calendar.name.startswith(('CFFEX', 'GFEX')):
            default_reference = calendar.name.split('_')[0] + '_Day'
        self.rth_reference_calendar = rth_reference_calendar or default_reference
        spec, raw = _load_overrides(overrides_path)
        overrides = spec['calendars']
        # Padding identifies uncovered overnight owners and incomplete weeks.
        left, right = self.start - CALENDAR_EDGE_PADDING, self.end + CALENDAR_EDGE_PADDING
        if effective_custom is None:
            eth, self.timezone = _schedule(self.calendar_id, left, right, overrides)
        else:
            eth, self.timezone = _custom_schedule(effective_custom, left, right)
        reference = eth
        if self.rth_reference_calendar != self.calendar_id:
            if self.rth_reference_calendar in BUILTIN_CALENDARS:
                reference, _ = _custom_schedule(BUILTIN_CALENDARS[self.rth_reference_calendar], left, right)
            else:
                reference, _ = _schedule(self.rth_reference_calendar, left, right, overrides)
        self._set_schedule(eth, reference, daily_anchor)
        if effective_custom is not None:
            self._regular_session_template = _session_template(effective_custom['segments'])
            declared_weekdays = set(effective_custom.get('weekdays', ()))
            if declared_weekdays:
                self._annual_sessions_basis = _annual_sessions_from_weekdays(declared_weekdays)
            else:
                declared_dates = _declared_custom_dates(effective_custom)
                self._annual_sessions_basis = (
                    _annual_sessions_from_explicit_dates(
                        declared_dates, declared_dates[0], declared_dates[-1], use_intervals=True,
                    )
                    if len(declared_dates)
                    else 252.0
                )
        else:
            self._annual_sessions_basis = _pmc_annual_sessions_basis(calendar, self._padded_sessions['ETH'])
        self._hash_context = _CalendarHashContext(
            calendar_key=self.calendar_id,
            reference_key=self.rth_reference_calendar,
            timezone=self.timezone,
            overrides_sha256=hashlib.sha256(raw).hexdigest(),
            sessions=self._sessions,
            daily_anchor=daily_anchor,
            custom_eth=eth if effective_custom is not None else None,
        )
        self._calendar_hash = _compute_calendar_hash_from_context(self._hash_context, self.start, self.end)

    def _set_schedule(self, eth: dict[str, tuple[Segment, ...]], reference: dict[str, tuple[Segment, ...]],
                      daily_anchor: str) -> None:
        self._daily_anchor = daily_anchor if daily_anchor in ('open', 'close') else _wall_time(daily_anchor)
        reference_segments = sorted(s for segments in reference.values() for s in segments)
        reference_ends = [b for _, b in reference_segments]
        reference_opens = [a for a, _ in reference_segments]
        rth = {}
        for day, segments in eth.items():
            rth[day] = tuple((max(a, c), min(b, d)) for a, b in segments
                             for c, d in reference_segments[bisect_right(reference_ends, a):
                                                            bisect_left(reference_opens, b)]
                             if max(a, c) < min(b, d))
        self._sessions: dict[View, dict[str, Session]] = {}
        self._padded_sessions: dict[View, dict[str, Session]] = {}
        self._intervals: dict[View, list[tuple[pd.Timestamp, pd.Timestamp, Session]]] = {}
        self._opens: dict[View, list[pd.Timestamp]] = {}
        for view, schedule in (('ETH', eth), ('RTH', rth)):
            padded = {day: Session(day, segments) for day, segments in schedule.items()}
            self._padded_sessions[view] = padded
            self._sessions[view] = {day: item for day, item in padded.items()
                                    if self.start <= pd.Timestamp(day) <= self.end}
            intervals = sorted(((a, b, item) for item in padded.values() for a, b in item.segments),
                               key=lambda interval: interval[:2])
            if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
                raise ValueError('Calendar sessions must not overlap')
            self._intervals[view] = intervals
            self._opens[view] = [a for a, _, _ in intervals]
        self._set_dates(self._sessions['ETH'], self.start, self.end, self.calendar_id, allow_empty=True)

    def _set_dates(self, sessions: Iterable[str | pd.Timestamp], start: str | pd.Timestamp,
                   end: str | pd.Timestamp, calendar_id: str, *, allow_empty: bool = False,
                   annual_sessions_basis: float | None = None) -> None:
        self.start, self.end = _day(start), _day(end)
        days = pd.DatetimeIndex([_day(day) for day in sessions], dtype='datetime64[ns]')
        if (self.start > self.end or (days.empty and not allow_empty)
                or days.has_duplicates or not days.is_monotonic_increasing):
            raise ValueError('Calendar needs nonempty, sorted, distinct sessions and ordered coverage')
        if days.min() < self.start or days.max() > self.end:
            raise ValueError('Sessions extend outside declared coverage')
        self._session_dates = days
        self.calendar_id = calendar_id
        if annual_sessions_basis is not None:
            self._annual_sessions_basis = _validate_annual_sessions_basis(annual_sessions_basis)
        elif not hasattr(self, '_annual_sessions_basis'):
            standard_basis = _standard_calendar_annual_sessions(calendar_id)
            self._annual_sessions_basis = (
                standard_basis
                if standard_basis is not None
                else _annual_sessions_from_explicit_dates(days, self.start, self.end)
            )
        self.fingerprint = hashlib.sha256(json.dumps([
            calendar_id, str(self.start), str(self.end), days.strftime('%Y-%m-%d').tolist()
        ]).encode()).hexdigest()

    @classmethod
    def from_sessions(cls, sessions: Iterable[str | pd.Timestamp], start: str | pd.Timestamp,
                      end: str | pd.Timestamp, calendar_id: str = 'explicit', *,
                      annual_sessions_basis: float | None = None) -> SessionCalendar:
        """Build a verified date snapshot when no trading clock was supplied."""
        calendar = cls.__new__(cls)
        calendar._set_dates(sessions, start, end, calendar_id, annual_sessions_basis=annual_sessions_basis)
        return calendar

    @classmethod
    def from_pmc(cls, start: str | pd.Timestamp = '2016-01-04', end: str | pd.Timestamp = '2026-09-30', *,
                 calendar_id: str = VERIFIED_XSHG, template_calendar: str = 'XSHG',
                 overrides_path: str | Path | None = None) -> SessionCalendar:
        """Build the cross-checked XSHG dates and their session clock."""
        options = {} if overrides_path is None else {'overrides_path': overrides_path}
        calendar = cls(template_calendar, start, end, **options)
        calendar._set_dates(calendar._session_dates, calendar.start, calendar.end, calendar_id)
        return calendar

    @classmethod
    def from_verified_sessions(
        cls,
        sessions: Iterable[str | pd.Timestamp],
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        *,
        calendar_id: str = VERIFIED_XSHG,
        template_calendar: str = 'XSHG',
        overrides_path: str | Path | None = None,
    ) -> SessionCalendar:
        """Build a SessionCalendar clock restricted to verified DB sessions and coverage bounds."""
        start_day, end_day = _day(start), _day(end)
        verified_days = pd.DatetimeIndex([_day(day) for day in sessions], dtype='datetime64[ns]')
        if (
            start_day > end_day
            or verified_days.empty
            or verified_days.has_duplicates
            or not verified_days.is_monotonic_increasing
            or verified_days.min() < start_day
            or verified_days.max() > end_day
        ):
            raise ValueError('Verified sessions must be nonempty, sorted, distinct, and within coverage bounds')

        spec, raw = _load_overrides(overrides_path)
        left, right = start_day - CALENDAR_EDGE_PADDING, end_day + CALENDAR_EDGE_PADDING
        eth, tz_name = _schedule(template_calendar, left, right, spec['calendars'])

        verified_strs = set(verified_days.strftime('%Y-%m-%d'))
        covered_strs = set(pd.date_range(start_day, end_day).strftime('%Y-%m-%d'))
        for day_str in list(eth):
            if day_str in covered_strs and day_str not in verified_strs:
                eth.pop(day_str, None)
        tz_info = ZoneInfo(tz_name)
        for day in verified_days:
            day_str = day.strftime('%Y-%m-%d')
            if day_str not in eth or not eth[day_str]:
                if template_calendar == 'XSHG':
                    eth[day_str] = (
                        (_local_instant(day, time(9, 30), tz_info), _local_instant(day, time(11, 30), tz_info)),
                        (_local_instant(day, time(13, 0), tz_info), _local_instant(day, time(15, 0), tz_info)),
                    )
                else:
                    raise ValueError(f'Verified session {day_str} missing clock segments for {template_calendar!r}')
        eth = dict(sorted(eth.items()))

        calendar = cls.__new__(cls)
        calendar.calendar_id = calendar_id
        calendar.rth_reference_calendar = calendar_id
        calendar.timezone = tz_name
        calendar.is_domestic_futures = False
        calendar.start, calendar.end = start_day, end_day
        calendar._set_schedule(eth, eth, 'close')
        calendar._set_dates(verified_days, start_day, end_day, calendar_id)
        calendar._annual_sessions_basis = _pmc_annual_sessions_basis(
            pmc.get_calendar(template_calendar), calendar._padded_sessions['ETH'],
        )
        hash_calendar = template_calendar if calendar_id in (VERIFIED_XSHG, template_calendar) else calendar_id
        calendar._hash_context = _CalendarHashContext(
            calendar_key=hash_calendar,
            reference_key=hash_calendar,
            timezone=tz_name,
            overrides_sha256=hashlib.sha256(raw).hexdigest(),
            sessions=calendar._sessions,
        )
        calendar._calendar_hash = _compute_calendar_hash_from_context(calendar._hash_context, start_day, end_day)
        return calendar

    def _require_clock(self) -> None:
        if not hasattr(self, '_intervals'):
            raise ValueError('Calendar contains verified dates only. Supply a session clock for UTC queries.')

    def validate_coverage(self, start: str | pd.Timestamp,
                          end: str | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        start, end = _day(start), _day(end)
        if start > end:
            raise ValueError('Calendar start must not follow end')
        if start < self.start or end > self.end:
            raise CalendarCoverageError(
                f'Calendar {self.calendar_id} covers {self.start.date()}..{self.end.date()}; '
                f'requested {start.date()}..{end.date()}. Import verified coverage first.'
            )
        return start, end

    def sessions(self, start: str | pd.Timestamp | None = None,
                 end: str | pd.Timestamp | None = None) -> pd.DatetimeIndex:
        start, end = self.validate_coverage(
            self.start if start is None else start, self.end if end is None else end)
        return self._session_dates[(self._session_dates >= start) & (self._session_dates <= end)].copy()

    def _window(self, anchor: str | pd.Timestamp, count: int,
                include_anchor: bool, previous: bool) -> pd.DatetimeIndex:
        if not isinstance(include_anchor, bool):
            raise ValueError('include_anchor must be a boolean')
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError('Session count must be a non-negative integer')
        anchor, _ = self.validate_coverage(anchor, anchor)
        if count == 0:
            return self._session_dates[:0].copy()
        if previous:
            stop = self._session_dates.searchsorted(anchor, side='right' if include_anchor else 'left')
            result = self._session_dates[max(0, stop-count):stop]
        else:
            start = self._session_dates.searchsorted(anchor, side='left' if include_anchor else 'right')
            result = self._session_dates[start:start+count]
        if len(result) != count:
            raise CalendarCoverageError(f'Calendar has fewer than {count} sessions '
                                        f'{"before" if previous else "after"} {anchor.date()}')
        return result.copy()

    def previous_sessions(self, anchor: str | pd.Timestamp, count: int, *,
                          include_anchor: bool = False) -> pd.DatetimeIndex:
        return self._window(anchor, count, include_anchor, True)

    def next_sessions(self, anchor: str | pd.Timestamp, count: int, *,
                      include_anchor: bool = False) -> pd.DatetimeIndex:
        return self._window(anchor, count, include_anchor, False)

    def align(self, frame: pd.DataFrame | pd.Series, start: str | pd.Timestamp | None = None,
              end: str | pd.Timestamp | None = None) -> pd.DataFrame | pd.Series:
        """Restore missing market rows as NaN; reject non-session observations."""
        if frame.empty:
            return frame.copy()
        dates = pd.DatetimeIndex(frame.index)
        if dates.tz is not None or dates.hasnans or not dates.equals(dates.normalize()) or dates.has_duplicates:
            raise ValueError('Daily panel index must contain distinct normalized local dates')
        sessions = self.sessions(dates.min() if start is None else start,
                                 dates.max() if end is None else end)
        if not dates.isin(self._session_dates).all():
            raise ValueError('Panel contains observations on non-session dates')
        frame = frame.set_axis(dates, axis=0, copy=False)
        return frame.reindex(sessions.rename(frame.index.name))

    @property
    def calendar_hash(self) -> str:
        if hasattr(self, '_calendar_hash'):
            return self._calendar_hash
        self._require_clock()
        return self._calendar_hash

    def verify_pmc_consistency(
        self,
        *,
        template_calendar: str = 'XSHG',
        overrides_path: str | Path | None = None,
        expected_calendar_hash: str | None = None,
    ) -> SessionCalendar:
        """Verify session dates and calendar_hash match PMC + overrides."""
        pmc_calendar = SessionCalendar.from_pmc(
            self.start,
            self.end,
            calendar_id=self.calendar_id,
            template_calendar=template_calendar,
            overrides_path=overrides_path,
        )
        actual_dates = set(self._session_dates.strftime('%Y-%m-%d'))
        expected_dates = set(pmc_calendar.sessions().strftime('%Y-%m-%d'))
        if actual_dates != expected_dates:
            extra_open = sorted(actual_dates - expected_dates)[:10]
            missing_open = sorted(expected_dates - actual_dates)[:10]
            raise ValueError(
                f'Trading calendar {self.calendar_id} ({self.start.date()}..{self.end.date()}) '
                f'conflicts with PMC {template_calendar}+overrides: '
                f'extra_open={extra_open}, missing_open={missing_open}'
            )
        if expected_calendar_hash is not None and expected_calendar_hash != pmc_calendar.calendar_hash:
            raise ValueError(
                f'Trading calendar {self.calendar_id} calendar_hash mismatch: '
                f'expected {expected_calendar_hash}, got {pmc_calendar.calendar_hash}'
            )
        if hasattr(self, '_calendar_hash') and self._calendar_hash != pmc_calendar.calendar_hash:
            raise ValueError(
                f'Trading calendar {self.calendar_id} calendar_hash mismatch: '
                f'{self._calendar_hash} != {pmc_calendar.calendar_hash}'
            )
        self._calendar_hash = pmc_calendar.calendar_hash
        self._hash_context = pmc_calendar._hash_context
        self._closed_edge_dates = pmc_calendar._edge_closures(self.start, self.end)
        return pmc_calendar

    def _edge_closures(self, start: pd.Timestamp, end: pd.Timestamp) -> frozenset[pd.Timestamp]:
        """Keep only proven closures within the schedule padding of a date snapshot."""
        before = pd.date_range(end=start, periods=CALENDAR_EDGE_PADDING.days + 1)[:-1]
        after = pd.date_range(start=end, periods=CALENDAR_EDGE_PADDING.days + 1)[1:]
        edges = before.append(after)
        if hasattr(self, '_padded_sessions'):
            schedule = self._padded_sessions['ETH']
            return frozenset(day for day in edges if not getattr(schedule.get(str(day.date())), 'segments', ()))

        # Nested slices inherit edge evidence and any closed days inside the parent.
        known = getattr(self, '_closed_edge_dates', ())
        return frozenset(day for day in edges if day in known or (
            self.start <= day <= self.end and day not in self._session_dates
        ))

    def _view(self, view: View) -> None:
        if view not in ('ETH', 'RTH'):
            raise ValueError('view must be ETH or RTH')
        self._require_clock()

    def _validate_date(self, day: pd.Timestamp) -> None:
        if not self.start <= day <= self.end:
            raise CalendarCoverageError(f'Calendar covers {self.start.date()}..{self.end.date()}; requested {day.date()}')

    def session_at(self, ts_utc: datetime, view: View = 'ETH', *,
                   frequency: str | Frequency | None = None) -> Session | None:
        """Resolve interval ownership or an exact daily/weekly grid anchor."""
        _utc(ts_utc, 'ts_utc')
        self._view(view)
        ts = pd.Timestamp(ts_utc)
        if frequency is not None:
            freq = frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
            if not freq.is_valid:
                raise ValueError(f'Invalid frequency: {freq.raw!r}')
            if freq.kind in ('session', 'week'):
                item = self._session_at_anchor(ts, view)
                if item is None:
                    # Retain coverage errors for queries outside the grid's declared scope.
                    self.session_at(ts, view)
                elif freq.kind == 'week':
                    week = self._week_on(item.session_date, view)
                    if not week or item != week[-1]:
                        return None
                return item
        # Use ETH ownership even for RTH queries in the overnight edge of coverage.
        intervals = self._intervals['ETH']
        pos = bisect_right(self._opens['ETH'], ts) - 1
        owner = intervals[pos][2] if pos >= 0 and ts < intervals[pos][1] else None
        day = pd.Timestamp(owner.session_date) if owner else ts.tz_convert(self.timezone).tz_localize(None).normalize()
        self._validate_date(day)
        intervals = self._intervals[view]
        pos = bisect_right(self._opens[view], ts) - 1
        return intervals[pos][2] if pos >= 0 and ts < intervals[pos][1] else None

    @cached_property
    def _eth_session_index(self) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, np.ndarray, np.ndarray]:
        intervals = self._intervals['ETH']
        opens = pd.DatetimeIndex(self._opens['ETH'], tz='UTC')
        closes = pd.DatetimeIndex([close for _, close, _ in intervals], tz='UTC')
        labels = np.array([session.session_date for _, _, session in intervals], dtype=object)
        covered = np.array([label in self._sessions['ETH'] for label in labels], dtype=bool)
        return opens, closes, labels, covered

    def session_dates_at(self, timestamps: pd.DatetimeIndex) -> pd.Index:
        """Resolve ETH ownership in input order for validated UTC Bar starts."""
        self._view('ETH')
        opens, closes, labels, covered = self._eth_session_index
        dates = np.full(len(timestamps), None, dtype=object)
        owned = np.zeros(len(timestamps), dtype=bool)
        outside = owned.copy()
        if len(opens):
            positions = opens.searchsorted(timestamps, side='right') - 1
            owned = (positions >= 0) & (timestamps < closes.take(positions))
            dates[owned] = labels[positions[owned]]
            outside = owned & ~covered[positions]
        local_days = timestamps[~owned].tz_convert(self.timezone).tz_localize(None).normalize()
        outside[~owned] = (local_days < self.start) | (local_days > self.end)
        if outside.any():
            # Keep the scalar coverage error and report the first offending timestamp.
            self.session_at(timestamps[outside.argmax()])
        return pd.Index(dates, dtype=object)

    def _session_at_anchor(self, ts: pd.Timestamp, view: View) -> Session | None:
        if isinstance(self._daily_anchor, time):
            item = self._sessions[view].get(ts.tz_convert(self.timezone).strftime('%Y-%m-%d'))
        else:
            # At a shared boundary, the close belongs to the previous interval.
            seek = bisect_left if self._daily_anchor == 'close' else bisect_right
            pos = seek(self._opens[view], ts) - 1
            item = self._intervals[view][pos][2] if pos >= 0 else None
        if item is None or not item.segments or item.session_date not in self._sessions[view]:
            return None
        try:
            return item if self._session_anchor(item) == ts else None
        except ValueError:
            # The declared wall time may be outside this Session or invalid under DST.
            return None

    def _session_anchor(self, session: Session) -> pd.Timestamp:
        if self._daily_anchor == 'close':
            return session.segments[-1][1]
        if self._daily_anchor == 'open':
            return session.segments[0][0]
        anchor = _local_instant(pd.Timestamp(session.session_date), self._daily_anchor, ZoneInfo(self.timezone))
        if not (any(left <= anchor < right for left, right in session.segments)
                or anchor == session.segments[-1][1]):
            raise ValueError(f'Daily anchor is outside the trading session {session.session_date}')
        return anchor

    def _padded_week(self, day: pd.Timestamp, view: View) -> list[Session]:
        monday = day - pd.Timedelta(days=day.weekday())
        schedule = self._padded_sessions[view]
        return [schedule[label] for label in pd.date_range(monday, periods=7).strftime('%Y-%m-%d')
                if label in schedule and schedule[label].segments]

    def weekly_grid_stop_utc(self, view: View = 'ETH') -> pd.Timestamp | None:
        """Exclusive UTC bound for completed weeks, or None if unproven."""
        self._view(view)
        # The padding covers the rest of this week and the entire following week.
        for day in (self.end, self.end + pd.Timedelta(weeks=1)):
            week = self._padded_week(day, view)
            if week and week[-1].session_date > self.end.date().isoformat():
                try:
                    return self._session_anchor(week[-1])
                except ValueError:
                    # An out-of-range early close can exclude the fixed wall time.
                    return None
        # No additional weekly close in either week, even across timezone offsets.
        return (self.end + pd.Timedelta(days=1)).tz_localize('UTC')

    def _week_on(self, session_id: str, view: View) -> list[Session]:
        week = self._padded_week(pd.Timestamp(session_id), view)
        if any(item.session_date not in self._sessions[view] for item in week):
            return []
        return week

    def bar_grid(self, frequency: str | Frequency, start: str | pd.Timestamp | None = None,
                 end: str | pd.Timestamp | None = None, *, view: View = 'ETH',
                 bucket_strategy: str | None = None) -> pd.DataFrame:
        """Return UTC grid keys within the inclusive range of session labels."""
        parsed = frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
        if parsed.kind == 'session' and bucket_strategy is None:
            bucket_strategy = 'session'
        return BarSchedule(self, parsed, view=view, bucket_strategy=bucket_strategy).grid(start, end)

    def expected_bar_opens(self, session: Session | str, frequency: str,
                           view: View = 'ETH', *, bucket_strategy: str | None = None) -> pd.DatetimeIndex:
        slots = BarSchedule(self, frequency, view=view, bucket_strategy=bucket_strategy).for_session(session)
        return pd.DatetimeIndex(slots.start_utc)

    def session_on(self, session: Session | str, view: View = 'ETH') -> Session | None:
        """Return the selected view's segments on a covered session date."""
        self._view(view)
        day = _date(session.session_date if isinstance(session, Session) else session)
        self._validate_date(day)
        return self._sessions[view].get(day.strftime('%Y-%m-%d'))

    def expected_bar_opens_in_range(self, start_utc: datetime, end_utc: datetime,
                                    frequency: str, view: View = 'ETH', *,
                                    bucket_strategy: str | None = None) -> pd.DatetimeIndex:
        _utc(start_utc, 'start_utc')
        _utc(end_utc, 'end_utc')
        self._view(view)
        schedule = BarSchedule(self, frequency, view=view, bucket_strategy=bucket_strategy)
        start, end = pd.Timestamp(start_utc), pd.Timestamp(end_utc)
        if start > end:
            raise ValueError('Range start must not follow end')
        self.session_at(start)
        if start < end:
            self.session_at(end - pd.Timedelta(1, 'ns'))
        result = pd.DatetimeIndex([], tz='UTC')
        for session in self._sessions[view].values():
            if schedule.frequency.kind == 'week' or any(a < end and b > start for a, b in session.segments):
                grid = pd.DatetimeIndex(schedule.for_session(session).start_utc)
                result = result.append(grid[(grid >= start) & (grid < end)])
        return result


class TradingCalendar(SessionCalendar):
    """Legacy date-only constructor and PMC snapshot entry point."""

    def __init__(self, sessions: Iterable[str | pd.Timestamp], start: str | pd.Timestamp,
                 end: str | pd.Timestamp, calendar_id: str = 'explicit', *,
                 annual_sessions_basis: float | None = None) -> None:
        self._set_dates(sessions, start, end, calendar_id, annual_sessions_basis=annual_sessions_basis)

    @classmethod
    def from_calendar(
        cls,
        calendar: SessionCalendar,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> TradingCalendar:
        """Convert or slice a SessionCalendar into a TradingCalendar, preserving annual basis and hash."""
        parent_start, parent_end = _day(calendar.start), _day(calendar.end)
        sub_start = parent_start if start is None else _day(start)
        sub_end = parent_end if end is None else _day(end)
        converted = cls(
            calendar.sessions(sub_start, sub_end),
            sub_start,
            sub_end,
            calendar_id=calendar.calendar_id,
            annual_sessions_basis=_calendar_base_annual_sessions(calendar),
        )
        converted._closed_edge_dates = calendar._edge_closures(sub_start, sub_end)
        parent_hash = (
            calendar._calendar_hash
            if hasattr(calendar, '_calendar_hash')
            else (calendar.calendar_hash if hasattr(calendar, '_intervals') else None)
        )
        ctx = getattr(calendar, '_hash_context', None)
        if parent_hash is not None:
            converted._source_calendar_hash = parent_hash
        if (sub_start, sub_end) == (parent_start, parent_end):
            if parent_hash is not None:
                converted._calendar_hash = parent_hash
            if ctx is not None:
                converted._hash_context = ctx
        elif isinstance(ctx, _CalendarHashContext):
            sub_ctx = _slice_hash_context(ctx, sub_start, sub_end)
            converted._hash_context = sub_ctx
            converted._calendar_hash = _compute_calendar_hash_from_context(sub_ctx, sub_start, sub_end)
        return converted

    def __setstate__(self, state: dict) -> None:
        # Price panels can carry pickled calendars in their pandas attrs.
        if '_sessions' in state:
            state['_session_dates'] = state.pop('_sessions')
        self.__dict__.update(state)

    @classmethod
    def from_pmc(cls, start: str = '2016-01-04', end: str = '2026-09-30', *,
                 calendar_id: str = VERIFIED_XSHG,
                 overrides_path: str | Path | None = None) -> TradingCalendar:
        core = SessionCalendar.from_pmc(start, end, calendar_id=calendar_id, overrides_path=overrides_path)
        return cls.from_calendar(core)


_SNAPSHOT_VIEW_RE = re.compile(
    r'FROM\s+(?:"((?:[^"]|"")+)"\.)?(input_versions\.snapshot_[0-9a-f]+)\b',
    re.IGNORECASE,
)


def _resolve_relation_provenance(
    connection, current_catalog: str, target: str, *, pinned_version: str | None = None,
) -> tuple[str | None, bool]:
    from utils.data_store import quote

    schema, name = target.split('.', 1) if '.' in target else ('main', target)
    src_catalog = current_catalog
    physical_table: str | None = None
    view_row = connection.execute(
        "SELECT sql FROM duckdb_views() "
        "WHERE NOT internal AND database_name = ? AND schema_name = ? AND view_name = ?",
        [src_catalog, schema, name],
    ).fetchone()
    if view_row and view_row[0]:
        match = _SNAPSHOT_VIEW_RE.search(view_row[0])
        if match:
            if match.group(1):
                src_catalog = match.group(1).replace('""', '"')
            physical_table = match.group(2)
            schema, name = physical_table.split('.', 1)

    table_row = connection.execute(
        "SELECT comment FROM duckdb_tables() "
        "WHERE NOT internal AND database_name = ? AND schema_name = ? AND table_name = ?",
        [src_catalog, schema, name],
    ).fetchone()
    is_synthetic = bool(table_row and table_row[0] == 'synthetic_test_fixture')

    meta_tables = {
        row[0]
        for row in connection.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_catalog = ? AND table_schema = 'meta' "
            "AND table_name IN ('input_batches', 'input_heads', 'datasets')",
            [src_catalog],
        ).fetchall()
    }
    if not {'input_batches', 'datasets'} <= meta_tables:
        return None, is_synthetic
    prefix = quote(src_catalog)
    if physical_table is not None:
        row = connection.execute(
            f"SELECT b.metadata_json "
            f"FROM {prefix}.meta.datasets d "
            f"JOIN {prefix}.meta.input_batches b ON b.batch_id = d.dataset_id AND b.target_table = d.target_table "
            f"WHERE d.target_table = ? AND d.physical_table = ?",
            [target, physical_table],
        ).fetchone()
    elif pinned_version is not None:
        row = connection.execute(
            f"SELECT b.metadata_json "
            f"FROM {prefix}.meta.datasets d "
            f"JOIN {prefix}.meta.input_batches b ON b.batch_id = d.dataset_id AND b.target_table = d.target_table "
            f"WHERE d.target_table = ? AND d.version = ?",
            [target, pinned_version],
        ).fetchone()
    elif 'input_heads' in meta_tables:
        row = connection.execute(
            f"SELECT b.metadata_json "
            f"FROM {prefix}.meta.input_heads h "
            f"JOIN {prefix}.meta.datasets d ON d.target_table = h.target_table AND d.version = h.version "
            f"JOIN {prefix}.meta.input_batches b ON b.batch_id = d.dataset_id AND b.target_table = d.target_table "
            f"WHERE h.target_table = ?",
            [target],
        ).fetchone()
    else:
        row = None
    if row and row[0]:
        cal_hash = json.loads(row[0]).get('calendar_hash')
        if isinstance(cal_hash, str) and cal_hash:
            return cal_hash, is_synthetic
    return None, is_synthetic


def load_trading_calendar(connection=None, *, duckdb_path=None, bindings=None,
                          config_path: str | Path | None = None,
                          require_bound_view: bool = False,
                          verify_pmc: bool | None = None,
                          overrides_path: str | Path | None = None,
                          template_calendar: str = 'XSHG') -> TradingCalendar:
    """Read the configured calendar table without deriving dates from prices.

    A supplied connection is borrowed; its creator is responsible for version
    binding. Extra duckdb_path/bindings and environment bindings are not resolved
    in this mode. Otherwise, connect_input opens and binds an owned connection
    using an explicit path or bound input_db, and this function closes it.
    For a frozen input connection, require_bound_view confines lookup to the
    current catalog where connect_input creates the exact version views.

    Coverage is inferred from the first and last stored dates. Interior gaps
    raise; missing edge rows may shrink coverage without a load-time error.
    The original import receipt's coverage boundaries are not checked here.
    Standard calendars (VERIFIED_XSHG / 'XSHG') and published inputs with
    calendar_hash verify fail-closed against PMC + calendar_overrides.json by
    default, unless explicitly marked as a synthetic_test_fixture or opted out
    with verify_pmc=False.
    """
    from contextlib import ExitStack
    from utils.data_store import _trusted_calendar_db_read, binding_contract, connect_input, quote, table_name, trusted_framework_db_read
    spec = _load_mapping_file(config_path or DEFAULT_CONFIG)
    if set(spec) != {'table', 'calendar_id'} or not all(isinstance(v, str) and v for v in spec.values()):
        raise ValueError('Calendar config requires table and calendar_id')
    target = spec['table'] if '.' in spec['table'] else 'main.' + spec['table']
    owned, pinned_version, cal_stack = connection is None, None, ExitStack()
    try:
        if owned or config_path is None:
            cal_stack.enter_context(_trusted_calendar_db_read() if config_path is None else trusted_framework_db_read())
        if owned:
            contract = binding_contract(bindings)
            path = duckdb_path or contract.get('input_db')
            if not path:
                raise ValueError('Supply a calendar connection, duckdb_path, or bound input_db')
            ref = contract.get('inputs', {}).get(spec['table']) or contract.get('inputs', {}).get(target)
            if isinstance(ref, Mapping):
                pinned_version = ref.get('version')
            connection = connect_input(path, bindings=contract)
        table = table_name(spec["table"])
        current_catalog = connection.execute('SELECT current_database()').fetchone()[0]
        if require_bound_view:
            table = f'{quote(current_catalog)}.{table}'
        rows = connection.execute(
            f'SELECT date, is_open FROM {table} '
            'WHERE calendar_id = ? ORDER BY date', [spec['calendar_id']]).fetchdf()
        published_hash, is_synthetic = _resolve_relation_provenance(
            connection, current_catalog, target, pinned_version=pinned_version,
        )
    finally:
        if owned and connection is not None:
            connection.close()
        cal_stack.close()
    if rows.empty or rows.isna().any().any():
        raise ValueError('Verified calendar is empty or contains null values')
    dates = pd.DatetimeIndex(pd.to_datetime(rows.date)).as_unit('ns')
    expected = pd.date_range(dates.min(), dates.max())
    if not dates.equals(dates.normalize()) or not dates.equals(expected) or rows.is_open.dtype != bool:
        raise ValueError('Calendar must contain one DATE/BOOLEAN row per covered natural date')
    calendar = TradingCalendar(dates[rows.is_open.to_numpy()], dates.min(), dates.max(), spec['calendar_id'])
    calendar._is_synthetic_fixture = is_synthetic
    is_standard = spec['calendar_id'] in (VERIFIED_XSHG, 'XSHG')
    should_verify = (
        verify_pmc is True
        or (verify_pmc is None and (published_hash is not None or (is_standard and not is_synthetic)))
    )
    if should_verify:
        calendar.verify_pmc_consistency(
            template_calendar=template_calendar,
            overrides_path=overrides_path,
            expected_calendar_hash=published_hash,
        )
    return calendar
