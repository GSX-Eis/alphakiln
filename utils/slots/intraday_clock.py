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

DEFAULT_INTRADAY_CHUNK_SESSIONS = 20
_AVAILABLE = "signal_available_at"
_PROBE_CHUNK_SESSIONS = 20
_NAT_NS = int(pd.NaT.value)


def resolve_intraday_chunk_sessions(factor: Any) -> int:
    raw = next((v for a in ("intraday_chunk_sessions", "chunk_sessions", "CHUNK_SESSIONS") if (v := getattr(factor, a, None)) is not None), None)
    if raw is None:
        return DEFAULT_INTRADAY_CHUNK_SESSIONS
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Integral) or int(raw) <= 0:
        raise ValueError(f"chunk_sessions must be an integer >= 1, got {raw!r}")
    return int(raw)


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
    session_min_available_at: dict[str, pd.Timestamp]
    has_nat_available_at: bool = False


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
    clock_dict = getattr(clock, "__dict__", ())
    if "bar_grid" in clock_dict or "session_on" in clock_dict or getattr(type(clock), "bar_grid", None) is not SessionCalendar.bar_grid:
        return False
    if "bar_grid" in getattr(cal, "__dict__", ()):
        return False
    if cal is clock and getattr(type(cal), "bar_grid", None) is SessionCalendar.bar_grid:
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


def _session_intraday_bar_bounds(segments: Sequence[tuple[pd.Timestamp, pd.Timestamp]], width_ns: int, bucket_strategy: str) -> tuple[int, int, int]:
    """Return (first_avail_ns, last_start_ns, last_avail_ns) for a SessionCalendar session."""
    if bucket_strategy == "segment_anchored":
        a0, b0 = segments[0]
        first_av = min(int(a0.as_unit("ns").value) + width_ns, int(b0.as_unit("ns").value))
        a, b = segments[-1]
        a_ns, b_ns = int(a.as_unit("ns").value), int(b.as_unit("ns").value)
        span = b_ns - a_ns
        return first_av, (a_ns if width_ns >= span else a_ns + ((span - 1) // width_ns) * width_ns), b_ns
    lengths = [int(b.as_unit("ns").value) - int(a.as_unit("ns").value) for a, b in segments]
    last_avail = int(segments[-1][1].as_unit("ns").value)
    rem, first_av = width_ns, last_avail
    for (sa, _), seg_len in zip(segments, lengths):
        if rem <= seg_len:
            first_av = int(sa.as_unit("ns").value) + rem
            break
        rem -= seg_len
    last_left, acc = ((sum(lengths) - 1) // width_ns) * width_ns, 0
    for (a, _), seg_len in zip(segments, lengths):
        if last_left < acc + seg_len:
            last_start = int(a.as_unit("ns").value) + (last_left - acc)
            break
        acc += seg_len
    else:
        last_start = int(segments[-1][0].as_unit("ns").value)
    return first_av, last_start, last_avail


def _merge_opt_bound(prev: int, cur: int, *, take_min: bool) -> int:
    if prev == _NAT_NS:
        return cur
    if cur == _NAT_NS:
        return prev
    return min(prev, cur) if take_min else max(prev, cur)


def _summarize_group_daily(cal: Any, clock: Any, frequency: Any, start_date: Any, end_date: Any, view: str, strategy: str | None) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return (session_ids, last_ts_ns, last_avail_ns, min_avail_ns, max_avail_ns, has_nat) sorted by time."""
    if _uses_standard_session_calendar_grid(cal, clock) and getattr(frequency, "kind", None) == "intraday":
        bar_sched = BarSchedule(clock, frequency, view=view, bucket_strategy=strategy)
        width_ns = int(bar_sched.frequency.duration.as_unit("ns").value)
        sids, ts_vals, min_vals, av_vals = [], [], [], []
        for day in clock.sessions(start_date, end_date):
            session = clock.session_on(day, view)
            if session is None or not session.segments:
                continue
            first_av, last_ts, last_av = _session_intraday_bar_bounds(session.segments, width_ns, bar_sched.bucket_strategy)
            sids.append(sys.intern(str(session.session_date)))
            ts_vals.append(last_ts); min_vals.append(first_av); av_vals.append(last_av)
        return sids, np.asarray(ts_vals, dtype=np.int64), np.asarray(av_vals, dtype=np.int64), np.asarray(min_vals, dtype=np.int64), np.asarray(av_vals, dtype=np.int64), False

    s_list = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal.sessions(start_date, end_date)]
    windows = ([(s_list[i], s_list[min(len(s_list), i + _PROBE_CHUNK_SESSIONS) - 1], set(s_list[i : i + _PROBE_CHUNK_SESSIONS]))
                for i in range(0, len(s_list), _PROBE_CHUNK_SESSIONS)] if s_list else [(start_date, end_date, None)])
    per_sess: dict[str, tuple[int, int, int, int]] = {}
    has_nat = False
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
            pos_av = av_ns[pos]
            valid_av = pos_av[pos_av != _NAT_NS]
            if len(valid_av) < len(pos_av):
                has_nat = True
            cur_min = int(valid_av.min()) if len(valid_av) else _NAT_NS
            cur_max = int(valid_av.max()) if len(valid_av) else _NAT_NS
            cur_ts, cur_av = int(ts_ns[last_i]), int(av_ns[last_i])
            if (prev := per_sess.get(sid_str)) is None:
                per_sess[sid_str] = (cur_ts, cur_av, cur_min, cur_max)
            else:
                p_ts, p_av, p_min, p_max = prev
                m_min, m_max = _merge_opt_bound(p_min, cur_min, take_min=True), _merge_opt_bound(p_max, cur_max, take_min=False)
                per_sess[sid_str] = (cur_ts, cur_av, m_min, m_max) if cur_ts >= p_ts else (p_ts, p_av, m_min, m_max)
    items = sorted(per_sess.items(), key=lambda kv: (kv[1][0], kv[0]))
    return ([k for k, _ in items], np.asarray([v[0] for _, v in items], dtype=np.int64),
            np.asarray([v[1] for _, v in items], dtype=np.int64), np.asarray([v[2] for _, v in items], dtype=np.int64),
            np.asarray([v[3] for _, v in items], dtype=np.int64), has_nat)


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

    groups, active_daily, sess_min_ns, sess_max_ns, sig_groups, any_nat = [], [], {}, {}, [], False
    for cal, clock, cal_key, cal_hash, strategy, inst_list in grouped.values():
        g_sids, g_ts, g_av, g_min, g_max, g_nat = _summarize_group_daily(cal, clock, frequency, factor.start_date, factor.end_date, view, strategy)
        any_nat = any_nat or g_nat
        inst_tuple = tuple(inst_list)
        groups.append(_CalendarGroup(cal, clock, cal_key, cal_hash, strategy, inst_tuple, tuple(g_sids)))
        if g_sids:
            active_daily.append((inst_tuple, g_ts, g_av, np.asarray(g_sids, dtype=object)))
            for sid, mn_ns, mx_ns in zip(g_sids, g_min, g_max):
                sess_min_ns[sid] = _merge_opt_bound(sess_min_ns.get(sid, _NAT_NS), int(mn_ns), take_min=True)
                sess_max_ns[sid] = _merge_opt_bound(sess_max_ns.get(sid, _NAT_NS), int(mx_ns), take_min=False)
        sig_groups.append({
            "cal_hash": cal_hash or f"{getattr(cal, 'calendar_id', type(cal).__qualname__)}:{getattr(cal, 'timezone', '')}",
            "bucket_strategy": strategy,
            "instruments": sorted(inst_tuple),
            "sessions": [[s, int(t), int(a), int(mn), int(mx)] for s, t, a, mn, mx in zip(g_sids, g_ts, g_av, g_min, g_max)],
        })

    sessions = tuple(sorted(sess_max_ns))
    sig_groups.sort(key=lambda item: (str(item["cal_hash"]), str(item["bucket_strategy"]), item["instruments"]))
    sig_payload = {"v": 1, "frequency": getattr(frequency, "canonical", str(frequency)), "view": view,
                   "start_date": str(factor.start_date), "end_date": str(factor.end_date), "has_nat": any_nat, "groups": sig_groups}
    signature = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    return IntradaySessionSchedule(
        frequency=frequency, view=view, start_date=factor.start_date, end_date=factor.end_date,
        sessions=sessions, daily_targets=_expand_group_arrays(active_daily),
        session_available_at={s: (pd.NaT if sess_max_ns[s] == _NAT_NS else pd.Timestamp(sess_max_ns[s], unit="ns", tz="UTC")) for s in sessions},
        signature=signature, groups=tuple(groups),
        session_min_available_at={s: (pd.NaT if sess_min_ns[s] == _NAT_NS else pd.Timestamp(sess_min_ns[s], unit="ns", tz="UTC")) for s in sessions},
        has_nat_available_at=any_nat,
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
