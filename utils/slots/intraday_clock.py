"""Lazy session-chunked intraday clock construction to avoid eager full-history grids."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
import sys
from typing import Any

import numpy as np
import pandas as pd

from utils.data_store import trusted_framework_db_read
from utils.session_calendar import SessionCalendar, pin_overrides_cache, resolve_calendar_identity
from utils.time_axis import BarSchedule

_AVAILABLE = "signal_available_at"
_PROBE_CHUNK_SESSIONS = 20


@dataclass(frozen=True)
class _CalendarGroup:
    calendar: Any
    clock: Any
    cal_key: Any
    cal_hash: str | None
    bucket_strategy: str | None
    instruments: tuple[str, ...]
    sessions: tuple[str, ...]


@dataclass(frozen=True)
class IntradaySessionSchedule:
    """Lightweight session-level intraday schedule supporting lazy per-chunk clock expansion."""

    frequency: Any
    view: str
    start_date: Any
    end_date: Any
    sessions: tuple[str, ...]
    daily_targets: pd.DataFrame
    session_available_at: dict[str, pd.Timestamp]
    signature: str
    groups: tuple[_CalendarGroup, ...]


def _empty_clock() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
        "session_id": pd.Series(dtype=object),
        _AVAILABLE: pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
        "instrument_id": pd.Series(dtype=object),
    })


def _protocol_bar_end(calendar: Any, frequency: Any, view: str, strategy: str | None, ts: pd.Timestamp) -> pd.Timestamp:
    """Find the completion boundary from CalendarSlot session segments."""
    session = calendar.session_at(ts, view, frequency=frequency)
    if frequency.kind != "intraday":
        return session.segments[-1][1]
    remaining = frequency.duration
    for start, end in session.segments:
        left = max(start, ts)
        if left >= end:
            continue
        if strategy != "session_clock" or remaining <= end - left:
            return min(left + remaining, end)
        remaining -= end - left
    return session.segments[-1][1]


def _uses_standard_session_calendar_grid(cal: Any, clock: Any) -> bool:
    if not isinstance(clock, SessionCalendar):
        return False
    if type(cal) is SessionCalendar or type(cal).bar_grid is SessionCalendar.bar_grid:
        return True
    return (
        getattr(cal, "default", None) is clock
        and type(cal).__module__ == "utils.factor_core.slot_binding"
        and type(cal).__name__ == "AShareFactorCalendar"
    )


def _group_bar_grid(cal: Any, clock: Any, frequency: Any, start: Any, end: Any, view: str, strategy: str | None) -> pd.DataFrame:
    grid = cal.bar_grid(frequency, start, end, view=view, bucket_strategy=strategy)
    if _AVAILABLE not in grid:
        bar_sched = BarSchedule(clock, frequency, view=view, bucket_strategy=strategy) if isinstance(clock, SessionCalendar) and not grid.empty else None
        ends = ([bar_sched.available_at(ts) for ts in grid.timestamp_utc] if bar_sched is not None
                else [_protocol_bar_end(cal, frequency, view, strategy, ts) for ts in grid.timestamp_utc])
        grid = grid.assign(**{_AVAILABLE: pd.DatetimeIndex(ends, tz="UTC").as_unit("ns")})
    norm = {c: pd.to_datetime(grid[c], utc=True).dt.as_unit("ns") for c in ("timestamp_utc", _AVAILABLE) if grid[c].dtype != "datetime64[ns, UTC]"}
    return grid.assign(**norm) if norm else grid


def _last_intraday_bar_for_segments(segments: Sequence[tuple[pd.Timestamp, pd.Timestamp]], width_ns: int, bucket_strategy: str) -> tuple[int, int]:
    if bucket_strategy == "segment_anchored":
        a, b = segments[-1]
        a_ns, b_ns = int(a.as_unit("ns").value), int(b.as_unit("ns").value)
        span = b_ns - a_ns
        return (a_ns if width_ns >= span else a_ns + ((span - 1) // width_ns) * width_ns), b_ns
    lengths = [int(b.as_unit("ns").value) - int(a.as_unit("ns").value) for a, b in segments]
    last_left = ((sum(lengths) - 1) // width_ns) * width_ns
    acc = 0
    for (a, _), seg_len in zip(segments, lengths):
        if last_left < acc + seg_len:
            last_start = int(a.as_unit("ns").value) + (last_left - acc)
            break
        acc += seg_len
    else:
        last_start = int(segments[-1][0].as_unit("ns").value)
    return last_start, int(segments[-1][1].as_unit("ns").value)


def _summarize_group_daily(cal: Any, clock: Any, frequency: Any, start_date: Any, end_date: Any, view: str, strategy: str | None) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return per-session (session_ids, last_ts_ns, last_avail_ns, max_avail_ns) sorted by time."""
    if _uses_standard_session_calendar_grid(cal, clock) and getattr(frequency, "kind", None) == "intraday":
        bar_sched = BarSchedule(clock, frequency, view=view, bucket_strategy=strategy)
        width_ns = int(bar_sched.frequency.duration.as_unit("ns").value)
        sids, ts_vals, av_vals = [], [], []
        for day in clock.sessions(start_date, end_date):
            session = clock.session_on(day, view)
            if session is None or not session.segments:
                continue
            last_ts, last_av = _last_intraday_bar_for_segments(session.segments, width_ns, bar_sched.bucket_strategy)
            sids.append(sys.intern(str(session.session_date)))
            ts_vals.append(last_ts)
            av_vals.append(last_av)
        ts_arr, av_arr = np.asarray(ts_vals, dtype=np.int64), np.asarray(av_vals, dtype=np.int64)
        return sids, ts_arr, av_arr, av_arr

    s_list = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal.sessions(start_date, end_date)]
    windows = ([(s_list[i], s_list[min(len(s_list), i + _PROBE_CHUNK_SESSIONS) - 1], set(s_list[i : i + _PROBE_CHUNK_SESSIONS]))
                for i in range(0, len(s_list), _PROBE_CHUNK_SESSIONS)] if s_list else [(start_date, end_date, None)])
    per_sess: dict[str, tuple[int, int, int]] = {}
    for c_start, c_end, allow_set in windows:
        grid = _group_bar_grid(cal, clock, frequency, c_start, c_end, view, strategy)
        if grid.empty:
            continue
        s_col = grid["session_id"].astype(str)
        if allow_set is not None and not (mask := s_col.isin(allow_set)).all():
            grid, s_col = grid.loc[mask], s_col.loc[mask]
            if grid.empty:
                continue
        ordered = grid.assign(_sid=s_col).sort_values("timestamp_utc", kind="mergesort")
        ts_ns, av_ns = ordered["timestamp_utc"].astype("int64").to_numpy(), ordered[_AVAILABLE].astype("int64").to_numpy()
        for sid_val, pos in ordered.groupby("_sid", sort=False).indices.items():
            last_i, sid_str = int(pos[-1]), sys.intern(str(sid_val))
            cur_ts, cur_av, cur_max = int(ts_ns[last_i]), int(av_ns[last_i]), int(av_ns[pos].max())
            prev = per_sess.get(sid_str)
            if prev is None or cur_ts >= prev[0]:
                per_sess[sid_str] = (cur_ts, cur_av, cur_max if prev is None else max(prev[2], cur_max))
            else:
                per_sess[sid_str] = (prev[0], prev[1], max(prev[2], cur_max))
    items = sorted(per_sess.items(), key=lambda kv: (kv[1][0], kv[0]))
    return ([k for k, _ in items], np.asarray([v[0] for _, v in items], dtype=np.int64),
            np.asarray([v[1] for _, v in items], dtype=np.int64), np.asarray([v[2] for _, v in items], dtype=np.int64))


def _expand_group_arrays(active_groups: list[tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Expand per-calendar (ts_ns, av_ns, sid_arr) to a sorted ['instrument_id', 'timestamp_utc'] clock."""
    if not active_groups:
        return _empty_clock()
    if len(active_groups) == 1:
        instruments, ts_ns, av_ns, sid_arr = active_groups[0]
        sorted_insts = sorted(instruments)
        n_rows, n_inst = len(ts_ns), len(sorted_insts)
        return pd.DataFrame({
            "timestamp_utc": pd.DatetimeIndex(np.tile(ts_ns, n_inst), tz="UTC").as_unit("ns"),
            "session_id": np.tile(sid_arr, n_inst),
            _AVAILABLE: pd.DatetimeIndex(np.tile(av_ns, n_inst), tz="UTC").as_unit("ns"),
            "instrument_id": np.repeat(np.asarray(sorted_insts, dtype=object), n_rows),
        }, copy=False)
    by_inst = {inst: (ts_ns, av_ns, sid_arr) for instruments, ts_ns, av_ns, sid_arr in active_groups for inst in instruments}
    ts_parts, av_parts, sid_parts, inst_parts = [], [], [], []
    for inst in sorted(by_inst):
        ts_ns, av_ns, sid_arr = by_inst[inst]
        ts_parts.append(ts_ns); av_parts.append(av_ns); sid_parts.append(sid_arr)
        inst_parts.append(np.full(len(ts_ns), inst, dtype=object))
    return pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex(np.concatenate(ts_parts), tz="UTC").as_unit("ns"),
        "session_id": np.concatenate(sid_parts),
        _AVAILABLE: pd.DatetimeIndex(np.concatenate(av_parts), tz="UTC").as_unit("ns"),
        "instrument_id": np.concatenate(inst_parts),
    }, copy=False)


@pin_overrides_cache()
@trusted_framework_db_read()
def build_intraday_session_schedule(factor: Any, bucket_strategy_fn: Callable) -> IntradaySessionSchedule:
    """Build lightweight session schedule and daily target keys without materializing full intraday grids."""
    slot, frequency, view = factor.slot, factor._frequency_route.frequency, factor.session_view
    all_stocks = list(dict.fromkeys(factor.all_stocks)) if factor.all_stocks else []
    provider_metadata = getattr(slot.universe, "instrument_metadata", None)
    records = (provider_metadata(factor.all_stocks).set_index("instrument_id", drop=False).to_dict("index")
               if provider_metadata is not None and factor.all_stocks else {})
    has_for_inst, cal_cache = hasattr(slot.calendar, "for_instrument"), {}
    default_cal = (slot.calendar, resolve_calendar_identity(slot.calendar, cal_cache)) if all_stocks and (not records or not has_for_inst) else None
    grouped: dict[tuple[Any, Any], tuple[Any, Any, Any, str | None, str | None, list[str]]] = {}
    for instrument in all_stocks:
        rec = records.get(instrument)
        cal, (clock, cal_key, cal_hash) = (
            (c := slot.calendar.for_instrument(rec), resolve_calendar_identity(c, cal_cache))
            if rec is not None and has_for_inst
            else default_cal if default_cal is not None else (slot.calendar, resolve_calendar_identity(slot.calendar, cal_cache))
        )
        strategy, inst_intern = bucket_strategy_fn(slot.bar_feed, frequency, instrument), sys.intern(str(instrument))
        if (entry := grouped.get((cal_key, strategy))) is None:
            grouped[(cal_key, strategy)] = (cal, clock, cal_key, cal_hash if isinstance(cal_hash, str) else None, strategy, [inst_intern])
        else:
            entry[5].append(inst_intern)

    groups, active_daily, sess_max_ns, sig_groups = [], [], {}, []
    for cal, clock, cal_key, cal_hash, strategy, inst_list in grouped.values():
        g_sids, g_ts, g_av, g_max = _summarize_group_daily(cal, clock, frequency, factor.start_date, factor.end_date, view, strategy)
        inst_tuple = tuple(inst_list)
        groups.append(_CalendarGroup(cal, clock, cal_key, cal_hash, strategy, inst_tuple, tuple(g_sids)))
        if g_sids:
            active_daily.append((inst_tuple, g_ts, g_av, np.asarray(g_sids, dtype=object)))
            for sid, m_ns in zip(g_sids, g_max):
                if sid not in sess_max_ns or int(m_ns) > sess_max_ns[sid]:
                    sess_max_ns[sid] = int(m_ns)
        sig_groups.append({
            "cal_hash": cal_hash or f"{getattr(cal, 'calendar_id', type(cal).__qualname__)}:{getattr(cal, 'timezone', '')}",
            "bucket_strategy": strategy,
            "instruments": sorted(inst_tuple),
            "sessions": [[s, int(t), int(a), int(m)] for s, t, a, m in zip(g_sids, g_ts, g_av, g_max)],
        })

    sessions = tuple(sorted(sess_max_ns))
    sig_groups.sort(key=lambda item: (str(item["cal_hash"]), str(item["bucket_strategy"]), item["instruments"]))
    sig_payload = {"v": 1, "frequency": getattr(frequency, "canonical", str(frequency)), "view": view,
                   "start_date": str(factor.start_date), "end_date": str(factor.end_date), "groups": sig_groups}
    signature = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    return IntradaySessionSchedule(
        frequency=frequency, view=view, start_date=factor.start_date, end_date=factor.end_date,
        sessions=sessions, daily_targets=_expand_group_arrays(active_daily),
        session_available_at={s: pd.Timestamp(sess_max_ns[s], unit="ns", tz="UTC") for s in sessions},
        signature=signature, groups=tuple(groups),
    )


@pin_overrides_cache()
@trusted_framework_db_read()
def build_chunk_clock(factor: Any, schedule: IntradaySessionSchedule, read_sessions: Sequence[str], bucket_strategy_fn: Callable | None = None) -> pd.DataFrame:
    """Materialize the intraday bar clock strictly for the requested read_sessions."""
    del factor, bucket_strategy_fn
    if not read_sessions or not schedule.groups:
        return _empty_clock()
    read_set = {str(s) for s in read_sessions}
    active_grids: list[tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]] = []
    for group in schedule.groups:
        group_read = [s for s in group.sessions if s in read_set]
        if not group_read:
            continue
        grid = _group_bar_grid(group.calendar, group.clock, schedule.frequency, group_read[0], group_read[-1], schedule.view, group.bucket_strategy)
        if grid.empty:
            continue
        s_col = grid["session_id"].astype(str)
        if not (mask := s_col.isin(read_set)).all():
            grid, s_col = grid.loc[mask], s_col.loc[mask]
            if grid.empty:
                continue
        ts_ns, av_ns = grid["timestamp_utc"].astype("int64").to_numpy(), grid[_AVAILABLE].astype("int64").to_numpy()
        sid_arr = np.asarray([sys.intern(s) for s in s_col], dtype=object)
        if len(ts_ns) > 1 and not (ts_ns[1:] >= ts_ns[:-1]).all():
            order = np.argsort(ts_ns, kind="mergesort")
            ts_ns, av_ns, sid_arr = ts_ns[order], av_ns[order], sid_arr[order]
        active_grids.append((group.instruments, ts_ns, av_ns, sid_arr))
    return _expand_group_arrays(active_grids)


def iter_lazy_intraday_session_chunks(
    factor: Any, schedule: IntradaySessionSchedule, chunk_sessions: int, *,
    overlap_sessions: int = 0, bucket_strategy_fn: Callable | None = None,
) -> Iterator[tuple[list[str], pd.DataFrame]]:
    """Yield (target_sessions, chunk_clock) lazily per chunk_sessions with optional overlap warmup."""
    if isinstance(chunk_sessions, (bool, np.bool_)) or not isinstance(chunk_sessions, Integral) or int(chunk_sessions) < 1:
        raise ValueError(f"chunk_sessions must be an integer >= 1, got {chunk_sessions!r}")
    if isinstance(overlap_sessions, (bool, np.bool_)) or not isinstance(overlap_sessions, Integral) or int(overlap_sessions) < 0:
        raise ValueError(f"overlap_sessions must be an integer >= 0, got {overlap_sessions!r}")
    cs, ov, sessions = int(chunk_sessions), int(overlap_sessions), schedule.sessions
    for start in range(0, len(sessions), cs):
        end = min(len(sessions), start + cs)
        read_start = max(0, start - ov) if ov > 0 else start
        yield list(sessions[start:end]), build_chunk_clock(factor, schedule, sessions[read_start:end], bucket_strategy_fn)
