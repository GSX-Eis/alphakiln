"""Batch bar prefetching and causal in-memory indexing for futures execution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
import inspect
import logging
import math
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import pandas as pd

from utils.slots.contracts import MarketSlot
from utils.time_axis import Frequency

_SESSION_ERR_RE = re.compile(r"\bSession=(\d{4}-\d{2}-\d{2})\b")


def valid_positive(value: Any) -> Optional[float]:
    """Return ``float(value)`` when finite and strictly positive, else ``None``."""
    if value is None or pd.isna(value):
        return None
    val = float(value)
    return val if math.isfinite(val) and val > 0.0 else None


def _norm_utc_ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return (ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")).as_unit("ns")


def resolve_bar_utc_index(
    slot: MarketSlot,
    index: pd.DatetimeIndex,
    frequency: str | Frequency,
) -> Tuple[pd.DatetimeIndex, Optional[Dict[pd.Timestamp, pd.Timestamp]]]:
    """Map backtest bar index onto UTC bar timestamps and optional session->UTC lookup."""
    freq_obj = frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
    idx = pd.DatetimeIndex(index)
    if idx.empty:
        return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC"), None
    daily_naive = bool(freq_obj.canonical == "1d" and idx.tz is None and idx.equals(idx.normalize()))
    if not daily_naive:
        utc_idx = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).as_unit("ns")
        return utc_idx, None

    grid = slot.calendar.bar_grid(
        freq_obj.canonical or "1d", idx.min().strftime("%Y-%m-%d"), idx.max().strftime("%Y-%m-%d")
    )
    session_to_utc: Dict[pd.Timestamp, pd.Timestamp] = {}
    if not grid.empty:
        for row in grid.itertuples(index=False):
            session_to_utc[pd.Timestamp(row.session_id).normalize()] = (
                pd.Timestamp(row.timestamp_utc).tz_convert("UTC").as_unit("ns")
            )
    mapped: List[pd.Timestamp] = []
    for d in idx:
        norm = pd.Timestamp(d).normalize()
        ts = session_to_utc.get(norm)
        if ts is None:
            ts = norm.tz_localize("UTC").as_unit("ns")
        mapped.append(ts)
    return pd.DatetimeIndex(mapped, tz="UTC").as_unit("ns"), session_to_utc


def resolver_accepts_session_date(resolver: Any) -> bool:
    """Return True if ``resolver`` accepts a ``session_date`` keyword argument."""
    try:
        params = inspect.signature(resolver).parameters
    except (TypeError, ValueError):
        return False
    return "session_date" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def try_resolve_active(
    slot: MarketSlot,
    instrument_id: str,
    as_of_utc: datetime,
    *,
    session_date: Optional[str] = None,
    accepts_session_date: Optional[bool] = None,
) -> Optional[str]:
    """Resolve active concrete contract via ``slot.universe``, returning ``None`` on error."""
    resolver = slot.universe.resolve_active_contract
    use_session_date = session_date is not None and (
        accepts_session_date if accepts_session_date is not None else resolver_accepts_session_date(resolver)
    )
    try:
        if use_session_date:
            return resolver(instrument_id, as_of_utc=as_of_utc, session_date=session_date)
        return resolver(instrument_id, as_of_utc=as_of_utc)
    except Exception:
        return None


@dataclass
class PrefetchedFuturesBars:
    """In-memory bar index built once per simulation to eliminate N x S bar queries."""

    bar_utc_index: pd.DatetimeIndex
    session_to_utc: Optional[Dict[pd.Timestamp, pd.Timestamp]]
    active_contract: Dict[Tuple[int, str], str]
    concrete_open: Dict[Tuple[int, str], Optional[float]]
    concrete_close: Dict[Tuple[int, str], Optional[float]]
    session_ids: Dict[Tuple[int, str], str]
    query_count: int = 0
    roll_close_errors: Dict[Tuple[int, str, str], Exception] = field(default_factory=dict)
    _slot: Optional[MarketSlot] = None
    _freq_obj: Optional[Frequency] = None
    _utc_to_pos: Dict[pd.Timestamp, int] = field(default_factory=dict)
    _contract_bar_cache: Dict[Tuple[int, str], Optional[Dict[str, Any]]] = field(default_factory=dict)
    _raw_utc_bar_cache: Dict[Tuple[pd.Timestamp, str], Dict[str, Any]] = field(default_factory=dict)
    _covered_keys: Set[Tuple[int, str]] = field(default_factory=set)
    _bar_errors: Dict[Tuple[int, str], Exception] = field(default_factory=dict)
    _roll_close_cache: Dict[Tuple[int, str, str], Optional[float]] = field(default_factory=dict)
    _consumed_bar_rows: Dict[Tuple[str, str], Tuple[Any, ...]] = field(default_factory=dict)
    _logger: logging.Logger = field(default_factory=lambda: logging.getLogger(__name__))

    def record_consumed_bars(self, bars_df: Optional[pd.DataFrame]) -> None:
        """Record a read-only OHLCV digest of physical bars returned by ``read_execution_bars``."""
        if bars_df is None or bars_df.empty:
            return
        cols = set(bars_df.columns)
        for rec in bars_df.to_dict(orient="records"):
            inst_key = str(rec.get("concrete_instrument_id") or rec.get("instrument_id") or "")
            ts_key = str(int(_norm_utc_ts(rec["timestamp_utc"]).value)) if ("timestamp_utc" in cols and pd.notna(rec.get("timestamp_utc"))) else str(rec.get("session_id", ""))
            vals = tuple(
                (0.0 if (v := float(rec[c])) == 0.0 else v) if (c in cols and pd.notna(rec.get(c))) else None
                for c in ("open", "high", "low", "close", "volume")
            )
            self._consumed_bar_rows[(inst_key, ts_key)] = vals

    def consumed_bars_sha256(self) -> str:
        """Return deterministic SHA-256 over all sorted physical execution bars consumed."""
        h = hashlib.sha256()
        for key, vals in sorted(self._consumed_bar_rows.items()):
            h.update(f"{key[0]}|{key[1]}|{vals!r}\n".encode("utf-8"))
        return h.hexdigest()

    def exec_price(self, pos: int, inst: str, *, use_open: bool) -> Optional[float]:
        """Return pre-indexed physical execution price for ``(pos, inst)``."""
        return self.concrete_open[(pos, inst)] if use_open else self.concrete_close[(pos, inst)]

    def _index_contract_frame(
        self,
        bars_df: Optional[pd.DataFrame],
        *,
        target_pos: Optional[int] = None,
        exec_ts_hint: Optional[pd.Timestamp] = None,
    ) -> Optional[Dict[str, Any]]:
        """Match and index ``bars_df`` rows using one unified session/raw-timestamp contract."""
        if bars_df is None or bars_df.empty:
            return None
        has_sid, has_ts = "session_id" in bars_df.columns, "timestamp_utc" in bars_df.columns
        has_cid, has_inst = "concrete_instrument_id" in bars_df.columns, "instrument_id" in bars_df.columns
        exact_match: Optional[Dict[str, Any]] = None
        hint_match: Optional[Dict[str, Any]] = None
        for rec in bars_df.to_dict(orient="records"):
            keys = [str(rec["instrument_id"])] if (has_inst and pd.notna(rec.get("instrument_id"))) else []
            if has_cid and pd.notna(rec.get("concrete_instrument_id")):
                cid_str = str(rec["concrete_instrument_id"])
                if cid_str not in keys:
                    keys.append(cid_str)
            if not keys:
                continue
            has_auth_sid = bool(self.session_to_utc is not None and has_sid and pd.notna(rec.get("session_id")))
            pos: Optional[int] = None
            raw_ts: Optional[pd.Timestamp] = None
            if has_auth_sid:
                mapped = self.session_to_utc.get(pd.Timestamp(rec["session_id"]).normalize())  # type: ignore[union-attr]
                if mapped is not None:
                    pos = self._utc_to_pos.get(mapped)
            elif has_ts and pd.notna(rec.get("timestamp_utc")):
                raw_ts = _norm_utc_ts(rec["timestamp_utc"])
                pos = self._utc_to_pos.get(raw_ts)
            if target_pos is not None:
                if pos == target_pos:
                    exact_match = rec
                elif not has_auth_sid and exec_ts_hint is not None and raw_ts == exec_ts_hint:
                    hint_match = rec
                continue
            for key_id in keys:
                if pos is not None:
                    self._contract_bar_cache[(pos, key_id)] = rec
                if not has_auth_sid and raw_ts is not None:
                    self._raw_utc_bar_cache[(raw_ts, key_id)] = rec
        return exact_match if exact_match is not None else hint_match

    def _read_single_bar(
        self, pos: int, contract_id: str, *, error_field: Optional[str] = None, exec_ts_hint: Optional[pd.Timestamp] = None
    ) -> Optional[Dict[str, Any]]:
        key = (pos, contract_id)
        if key in self._contract_bar_cache:
            return self._contract_bar_cache[key]
        if self._slot is None or self._freq_obj is None:
            self._contract_bar_cache[key] = None
            return None
        bar_ts = self.bar_utc_index[pos]
        start_dt = (min(bar_ts, exec_ts_hint) if exec_ts_hint is not None else bar_ts).to_pydatetime()
        end_dt = (max(bar_ts, exec_ts_hint) if exec_ts_hint is not None else bar_ts).to_pydatetime()
        try:
            self.query_count += 1
            bars_df = self._slot.bar_feed.read_execution_bars([contract_id], self._freq_obj, start_utc=start_dt, end_utc=end_dt)
            self.record_consumed_bars(bars_df)
            matched_rec = self._index_contract_frame(bars_df, target_pos=pos, exec_ts_hint=exec_ts_hint)
        except Exception as exc:
            if error_field is not None:
                self.roll_close_errors[(pos, contract_id, error_field)] = exc
            self._logger.debug(f"[FuturesExec] Could not read bar for {contract_id} at {bar_ts}: {exc}")
            return None
        self._contract_bar_cache[key] = matched_rec
        return matched_rec

    def get_contract_bar(
        self, pos: int, contract_id: str, *, error_field: Optional[str] = None, exec_ts_hint: Optional[pd.Timestamp] = None
    ) -> Optional[Dict[str, Any]]:
        """Look up a concrete contract bar from the batch cache (with safe fallback)."""
        key = (pos, contract_id)
        if (rec := self._contract_bar_cache.get(key)) is not None:
            return rec
        if key in self._bar_errors:
            exc = self._bar_errors[key]
            if error_field is not None:
                self.roll_close_errors[(pos, contract_id, error_field)] = exc
            self._logger.debug(f"[FuturesExec] Could not read bar for {contract_id} at {self.bar_utc_index[pos]}: {exc}")
            return None
        if key in self._covered_keys:
            return self._raw_utc_bar_cache.get((exec_ts_hint, contract_id)) if exec_ts_hint is not None else None
        return self._read_single_bar(pos, contract_id, error_field=error_field, exec_ts_hint=exec_ts_hint)

    def resolve_roll_close_price(
        self, pos: int, contract_id: str, *, use_open: bool, field_override: Optional[str] = None
    ) -> Optional[float]:
        """Resolve execution/mark price for an outgoing contract ``contract_id`` at ``pos``."""
        field_name = field_override or ("open" if use_open else "close")
        key = (pos, contract_id, field_name)
        if key in self._roll_close_cache:
            return self._roll_close_cache[key]
        price_val: Optional[float] = None
        if self._slot is not None:
            bar_rec = self.get_contract_bar(pos, contract_id, error_field=field_name)
            if bar_rec is not None and field_name in bar_rec:
                price_val = valid_positive(bar_rec[field_name])
        self._roll_close_cache[key] = price_val
        return price_val


class FuturesBarPrefetcher:
    """Batch-prefetches physical futures bars and resolves active concrete contracts."""

    def __init__(
        self,
        *,
        slot: Optional[MarketSlot],
        all_dates: pd.DatetimeIndex,
        instruments: Sequence[str],
        frequency: Frequency,
        use_open: bool,
        validator_cls: Callable[..., Any],
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._slot = slot
        self._all_dates = all_dates
        self._instruments = [str(inst) for inst in instruments]
        self._freq_obj = frequency
        self._use_open = bool(use_open)
        self._validator_cls = validator_cls
        self._logger = logger or logging.getLogger(__name__)

    def _expiry_capped_end_pos(
        self, *, contract_id: str, start_pos: int, inst: str, session_ids: Dict[Tuple[int, str], str]
    ) -> int:
        max_pos = len(self._all_dates) - 1
        try:
            expiry = self._slot.universe.instrument_spec(contract_id).expiry_date if self._slot is not None else None
        except Exception:
            expiry = None
        if expiry is None:
            return max_pos
        capped = start_pos
        for pos in range(start_pos, max_pos + 1):
            raw_sid = session_ids.get((pos, inst))
            s_date = pd.Timestamp(str(raw_sid)).date() if (raw_sid is not None and str(raw_sid).strip()) else pd.Timestamp(self._all_dates[pos]).date()
            if s_date <= expiry:
                capped = pos
            else:
                break
        return capped

    def prefetch(
        self, *, price_aligned: pd.DataFrame, open_aligned: Optional[pd.DataFrame]
    ) -> Tuple[PrefetchedFuturesBars, Any]:
        """Load execution bars in O(1)/O(k log N) batches and return ``(prefetched, validator)``."""
        default_field = "open" if self._use_open else "close"
        slot, all_dates, instruments, freq_obj = self._slot, self._all_dates, self._instruments, self._freq_obj
        if slot is not None:
            bar_utc_index, session_to_utc = resolve_bar_utc_index(slot, all_dates, freq_obj)
            exec_bars = slot.bar_feed.read_execution_bars(
                instruments, freq_obj, start_utc=bar_utc_index.min().to_pydatetime(), end_utc=bar_utc_index.max().to_pydatetime()
            )
            query_count = 1
        else:
            bar_utc_index = (all_dates.tz_localize("UTC") if all_dates.tz is None else all_dates.tz_convert("UTC")).as_unit("ns")
            session_to_utc, exec_bars, query_count = None, pd.DataFrame(), 0

        utc_to_pos = {ts: i for i, ts in enumerate(bar_utc_index)}
        bar_row_lookup: Dict[Tuple[int, str], Dict[str, Any]] = {}
        if exec_bars is not None and not exec_bars.empty:
            has_sid = "session_id" in exec_bars.columns
            for rec in exec_bars.to_dict(orient="records"):
                pos: Optional[int] = None
                if session_to_utc is not None and has_sid and pd.notna(rec.get("session_id")):
                    mapped = session_to_utc.get(pd.Timestamp(rec["session_id"]).normalize())
                    if mapped is not None:
                        pos = utc_to_pos.get(mapped)
                elif "timestamp_utc" in rec and pd.notna(rec.get("timestamp_utc")):
                    pos = utc_to_pos.get(_norm_utc_ts(rec["timestamp_utc"]))
                if pos is not None and (inst_key := str(rec.get("instrument_id", ""))):
                    bar_row_lookup[(pos, inst_key)] = rec

        session_ids: Dict[Tuple[int, str], str] = {}
        fallback_sess_cache: Dict[int, str] = {}
        sid_to_positions: Dict[str, Set[int]] = {}
        for pos, bar_ts in enumerate(bar_utc_index):
            dt, bar_py_dt = all_dates[pos], bar_ts.to_pydatetime()
            for inst in instruments:
                rec = bar_row_lookup.get((pos, inst))
                if rec is not None and pd.notna(rec.get("session_id")):
                    sid = str(rec["session_id"])
                elif freq_obj.kind == "session" and dt.tzinfo is None:
                    sid = pd.Timestamp(dt).strftime("%Y-%m-%d")
                elif slot is not None:
                    if pos not in fallback_sess_cache:
                        try:
                            sess_obj = slot.calendar.session_at(bar_py_dt, frequency=freq_obj) or slot.calendar.session_at(bar_py_dt)
                        except Exception:
                            sess_obj = None
                        fallback_sess_cache[pos] = str(sess_obj.session_date) if sess_obj is not None else pd.Timestamp(bar_ts).strftime("%Y-%m-%d")
                    sid = fallback_sess_cache[pos]
                else:
                    sid = pd.Timestamp(bar_ts).strftime("%Y-%m-%d")
                session_ids[(pos, inst)] = sid
                sid_to_positions.setdefault(sid, set()).add(pos)
            sid_to_positions.setdefault(pd.Timestamp(dt).strftime("%Y-%m-%d"), set()).add(pos)

        validator = self._validator_cls(
            slot=slot, bar_utc_index=bar_utc_index, session_ids=session_ids, frequency=freq_obj, default_execution_price_field=default_field
        )
        active_contract: Dict[Tuple[int, str], str] = {}
        concrete_open: Dict[Tuple[int, str], Optional[float]] = {}
        concrete_close: Dict[Tuple[int, str], Optional[float]] = {}
        prefetched = PrefetchedFuturesBars(
            bar_utc_index=bar_utc_index, session_to_utc=session_to_utc, active_contract=active_contract,
            concrete_open=concrete_open, concrete_close=concrete_close, session_ids=session_ids,
            query_count=query_count, _slot=slot, _freq_obj=freq_obj, _utc_to_pos=utc_to_pos, _logger=self._logger,
        )
        prefetched.record_consumed_bars(exec_bars)
        if slot is None:
            for pos, dt in enumerate(all_dates):
                for inst in instruments:
                    active_contract[(pos, inst)] = inst
                    c_px = valid_positive(price_aligned.loc[dt, inst]) if inst in price_aligned.columns else None
                    o_px = valid_positive(open_aligned.loc[dt, inst]) if (open_aligned is not None and inst in open_aligned.columns) else None
                    concrete_close[(pos, inst)], concrete_open[(pos, inst)] = c_px, (o_px if o_px is not None else c_px)
            return prefetched, validator

        accepts_sid = resolver_accepts_session_date(slot.universe.resolve_active_contract)
        binding_missing_flags: Dict[Tuple[int, str], bool] = {}
        exec_ts_lookup: Dict[Tuple[int, str], pd.Timestamp] = {}
        needed_pos_ranges: Dict[str, Tuple[int, int]] = {}
        pos_bounds: Dict[Tuple[int, str], Tuple[pd.Timestamp, pd.Timestamp]] = {}

        def _record_span(cid: str, lo: int, hi: int) -> None:
            prev = needed_pos_ranges.get(cid)
            needed_pos_ranges[cid] = (min(prev[0], lo), max(prev[1], hi)) if prev else (lo, hi)

        for pos, bar_ts in enumerate(bar_utc_index):
            for inst in instruments:
                rec = bar_row_lookup.get((pos, inst))
                rec_cid = str(rec["concrete_instrument_id"]) if (rec is not None and pd.notna(rec.get("concrete_instrument_id"))) else None
                exec_ts, exec_session_id = validator._resolve_execution_context(bar_idx=pos, inst=inst, execution_price_field=default_field)
                exec_ts_lookup[(pos, inst)] = exec_ts
                resolved_exec = try_resolve_active(slot, inst, exec_ts.to_pydatetime(), session_date=exec_session_id, accepts_session_date=accepts_sid)
                binding_missing = resolved_exec is None or str(resolved_exec).strip() == ""
                binding_missing_flags[(pos, inst)] = binding_missing
                if binding_missing:
                    c_id = active_contract[(pos - 1, inst)] if pos > 0 else inst
                elif rec_cid is not None:
                    c_id = resolved_exec if (resolved_exec is not None and resolved_exec != inst and resolved_exec != rec_cid) else rec_cid
                else:
                    c_id = resolved_exec if resolved_exec is not None else (active_contract[(pos - 1, inst)] if pos > 0 else inst)
                active_contract[(pos, inst)] = c_id
                if not binding_missing and c_id != inst and not (rec is not None and rec_cid == c_id):
                    _record_span(c_id, pos, pos)
                    t_lo, t_hi = min(bar_ts, exec_ts), max(bar_ts, exec_ts)
                    prev_b = pos_bounds.get((pos, c_id))
                    pos_bounds[(pos, c_id)] = (min(prev_b[0], t_lo), max(prev_b[1], t_hi)) if prev_b else (t_lo, t_hi)
                if pos > 0 and (prev_cid := active_contract[(pos - 1, inst)]) != c_id:
                    _record_span(prev_cid, pos, self._expiry_capped_end_pos(contract_id=prev_cid, start_pos=pos, inst=inst, session_ids=session_ids))

        def _range_ts(cids: Sequence[str], lo: int, hi: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
            t0, t1 = bar_utc_index[lo], bar_utc_index[hi]
            for cid in cids:
                for p in range(lo, hi + 1):
                    if (pb := pos_bounds.get((p, cid))) is not None:
                        t0, t1 = min(t0, pb[0]), max(t1, pb[1])
            return t0, t1

        def _try_batch(cids: Sequence[str], span_map: Dict[str, Tuple[int, int]]) -> bool:
            g_lo, g_hi = min(span_map[c][0] for c in cids), max(span_map[c][1] for c in cids)
            t0, t1 = _range_ts(cids, g_lo, g_hi)
            try:
                prefetched.query_count += 1
                df = slot.bar_feed.read_execution_bars(list(cids), freq_obj, start_utc=t0.to_pydatetime(), end_utc=t1.to_pydatetime())
                prefetched.record_consumed_bars(df)
                prefetched._index_contract_frame(df)
                for c in cids:
                    lo_c, hi_c = span_map[c]
                    prefetched._covered_keys.update((p, c) for p in range(lo_c, hi_c + 1))
                return True
            except Exception:
                return False

        def _fetch_contract_range(cid: str, lo: int, hi: int) -> None:
            if lo > hi:
                return
            t0, t1 = _range_ts([cid], lo, hi)
            try:
                prefetched.query_count += 1
                df = slot.bar_feed.read_execution_bars([cid], freq_obj, start_utc=t0.to_pydatetime(), end_utc=t1.to_pydatetime())
                prefetched.record_consumed_bars(df)
                prefetched._index_contract_frame(df)
                prefetched._covered_keys.update((p, cid) for p in range(lo, hi + 1))
            except Exception as exc:
                if lo == hi:
                    prefetched._bar_errors[(lo, cid)] = exc
                    prefetched._covered_keys.add((lo, cid))
                    return
                match = _SESSION_ERR_RE.search(str(exc)) if freq_obj.kind == "session" else None
                candidates = (
                    [p for p in sid_to_positions.get(match.group(1), ()) if lo <= p <= hi]
                    if match is not None
                    else []
                )
                if len(candidates) == 1:
                    bad_pos = candidates[0]
                    prefetched._bar_errors[(bad_pos, cid)] = exc
                    prefetched._covered_keys.add((bad_pos, cid))
                    _fetch_contract_range(cid, lo, bad_pos - 1)
                    _fetch_contract_range(cid, bad_pos + 1, hi)
                else:
                    mid = (lo + hi) // 2
                    _fetch_contract_range(cid, lo, mid)
                    _fetch_contract_range(cid, mid + 1, hi)

        if needed_pos_ranges:
            all_cids = list(needed_pos_ranges.keys())
            if not (len(all_cids) > 1 and _try_batch(all_cids, needed_pos_ranges)):
                window_groups: Dict[Tuple[int, int], List[str]] = {}
                for cid, span in needed_pos_ranges.items():
                    window_groups.setdefault(span, []).append(cid)
                for span, group_cids in window_groups.items():
                    if len(group_cids) > 1 and _try_batch(group_cids, needed_pos_ranges):
                        continue
                    for cid in group_cids:
                        _fetch_contract_range(cid, span[0], span[1])

        for pos in range(len(bar_utc_index)):
            for inst in instruments:
                rec = bar_row_lookup.get((pos, inst))
                rec_cid = str(rec["concrete_instrument_id"]) if (rec is not None and pd.notna(rec.get("concrete_instrument_id"))) else None
                c_id = active_contract[(pos, inst)]
                c_rec: Optional[Dict[str, Any]] = None
                if not binding_missing_flags[(pos, inst)]:
                    if rec is not None and rec_cid == c_id:
                        c_rec = rec
                    elif c_id != inst:
                        c_rec = prefetched.get_contract_bar(pos, c_id, exec_ts_hint=exec_ts_lookup[(pos, inst)])
                    elif rec is not None and rec_cid is None:
                        c_rec = rec
                concrete_close[(pos, inst)] = valid_positive(c_rec.get("close")) if c_rec is not None else None
                concrete_open[(pos, inst)] = valid_positive(c_rec.get("open")) if c_rec is not None else None

        return prefetched, validator
