"""Synthesis inputs and composite outputs for Scheme B and frozen DuckDB bindings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.market_db.guards import require_single_market_db
from utils.market_db.identity import market_db_identity, slot_market_db_identity
from utils.duckdb_results_writer import DuckDBResultsWriter, connect_read_only_with_retry
from utils.analysis_results_guard import _duckdb_tables
from utils.market_factor import MarketFactorValueStore, save_factor_values, validate_sha256_hex
from utils.market_factor.reader import read_factor_values as read_market_plan
from utils.market_factor.schema import FactorReadPlan
from utils.slots import MarketSlot
from utils.time_axis import Frequency

if TYPE_CHECKING:
    from utils.factor_base import FactorBase


DEFAULT_SLOT_ID = "jq_ashare_local"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SESSION_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _path_stamp(path: Path) -> Optional[Tuple[int, int]]:
    try:
        stat = path.stat()
        return int(stat.st_mtime_ns), int(stat.st_size)
    except OSError:
        return None


def _store_stamp(
    store: MarketFactorValueStore,
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    return _path_stamp(store.identities_path), _path_stamp(store.batches_path)


def _normalize_bound_ts(value: Any, *, is_utc: bool) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if is_utc:
        utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return utc.as_unit("ns")
    return ts.normalize().as_unit("ns")


def _normalize_dt_index(values: Any, *, is_utc: bool) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(values)
    idx = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")) if is_utc else idx.normalize()
    idx = idx.as_unit("ns")
    idx.freq = None
    return idx
def _is_utc_index_frequency(frequency: str) -> bool:
    return Frequency.parse(frequency).canonical != "1d"


def _is_session_range(frequency: str, start: Any, end: Any) -> bool:
    return isinstance(start, str) and bool(_SESSION_DATE_RE.fullmatch(start.strip())) and isinstance(end, str) and bool(_SESSION_DATE_RE.fullmatch(end.strip()))


def _bounds_kind(start: Any, end: Any) -> str:
    return "session" if _is_session_range("", start, end) else "utc"


@dataclass(frozen=True)
class _CachedPanelEntry:
    store_root: str; slot_id: str; frequency: str; session_view: Optional[str]; resolved_session_views: frozenset[str]
    market_db: Dict[str, str]; factor_identities: Dict[str, str]; hash_to_factor_ids: Dict[str, str]
    ambiguous_if_unpinned: frozenset[str]; covered_factors: frozenset[str]; bounds_kind: str
    covered_start_ts: pd.Timestamp; covered_end_ts: pd.Timestamp; is_utc_axis: bool
    covered_instruments: Optional[frozenset[str]]; store_stamp: Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]
    market_factor_inputs: Optional[Dict[str, Any]]; dates: pd.DatetimeIndex; bar_sessions: Optional[pd.DatetimeIndex]
    date_pos: Dict[pd.Timestamp, int]; stocks: pd.Index; stock_pos: Dict[str, int]
    arrays: Dict[str, np.ndarray]; present: Dict[str, np.ndarray]


class PreloadedFactorPanelCache:
    """Single-run read-only wide panel cache shared across synthesis and backtest."""

    def __init__(self, *, max_entries: Optional[int] = None) -> None:
        self._entries: List[_CachedPanelEntry] = []
        self._max_entries = max_entries
        self._neutralized: tuple[str, pd.DataFrame] | None = None

    def clear(self) -> None:
        self._entries.clear()
        self._neutralized = None

    def get_neutralized(self, key: str) -> pd.DataFrame | None:
        if self._neutralized is not None and self._neutralized[0] == key:
            return self._neutralized[1].copy()
        return None

    def put_neutralized(self, key: str, frame: pd.DataFrame) -> None:
        self._neutralized = (key, frame.copy())

    def _prune_stale(self, store_root: str, stamp: Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]) -> None:
        self._entries = [e for e in self._entries if not (e.store_root == store_root and e.store_stamp != stamp)]

    def put_long_frame(
        self, *, store: MarketFactorValueStore, slot_id: str, frequency: str, session_view: Optional[str],
        market_db: Mapping[str, str], factor_identities: Mapping[str, str], ambiguous_if_unpinned: frozenset[str],
        covered_factors: Sequence[str], start_date: Any, end_date: Any, is_utc_axis: bool,
        instruments: Optional[Sequence[str]], frame: pd.DataFrame, metadata: Optional[Mapping[str, Any]] = None,
        resolved_session_views: Optional[Sequence[str]] = None, bounds_kind: Optional[str] = None,
        bar_sessions: Optional[Mapping[pd.Timestamp, pd.Timestamp]] = None,
        expected_store_stamp: Optional[Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]] = None,
    ) -> Optional[pd.DataFrame]:
        b_kind = bounds_kind or _bounds_kind(start_date, end_date)
        start_ts, end_ts = _normalize_bound_ts(start_date, is_utc=(b_kind == "utc")), _normalize_bound_ts(end_date, is_utc=(b_kind == "utc"))
        mdb, identities = (dict(market_db_identity(market_db)) if market_db else {}), dict(factor_identities)
        meta_copy = {"identities": dict(metadata.get("identities", {})), "shard_paths": list(metadata.get("shard_paths", [])), "factors": [dict(i) for i in metadata.get("factors", [])]} if metadata else None
        wide_multi: Optional[pd.DataFrame] = None
        if frame.empty:
            dates = pd.DatetimeIndex([], name="date").tz_localize("UTC") if is_utc_axis else pd.DatetimeIndex([], name="date")
            stocks, arrays, present = pd.Index([], name="stock_code"), {}, {}
            sess_idx: Optional[pd.DatetimeIndex] = pd.DatetimeIndex([], name="date") if b_kind == "session" else None
        else:
            work = frame
            if not pd.api.types.is_datetime64_any_dtype(work["date"]):
                work = work.assign(date=pd.to_datetime(work["date"], utc=is_utc_axis))
            elif is_utc_axis and getattr(work["date"].dt, "tz", None) is None:
                work = work.assign(date=work["date"].dt.tz_localize("UTC"))
            pivot_fn = work.pivot_table if work.duplicated(["date", "stock_code", "factor_name"]).any() else work.pivot
            wide_multi = pivot_fn(index="date", columns=["factor_name", "stock_code"], values="factor_value").sort_index().sort_index(axis=1)
            dates = _normalize_dt_index(wide_multi.index, is_utc=is_utc_axis)
            wide_multi.index = dates
            wide_multi.index.name = "date"
            stocks = wide_multi.columns.get_level_values("stock_code").unique().sort_values()
            norm_dates = _normalize_dt_index(work["date"], is_utc=is_utc_axis)
            d_idx, s_idx = dates.get_indexer(norm_dates), stocks.get_indexer(work["stock_code"].astype(str))
            f_vals = work["factor_name"].astype(str)
            arrays, present = {}, {}
            for fname in wide_multi.columns.get_level_values("factor_name").unique():
                arr = wide_multi[fname].reindex(index=dates, columns=stocks).to_numpy(dtype=np.float64, copy=True)
                arr.setflags(write=False)
                arrays[str(fname)] = arr
                sel = (f_vals == str(fname)).to_numpy()
                pmask = np.zeros((len(dates), len(stocks)), dtype=bool)
                pmask[d_idx[sel], s_idx[sel]] = True
                pmask.setflags(write=False)
                present[str(fname)] = pmask
            sess_idx = dates if (b_kind == "session" and not is_utc_axis) else (
                pd.DatetimeIndex([bar_sessions[ts] for ts in dates], name="date").normalize().as_unit("ns")
                if b_kind == "session" and bar_sessions and all(ts in bar_sessions for ts in dates) else None
            )
        store_root, post_stamp = str(store.root), _store_stamp(store)
        self._prune_stale(store_root, post_stamp)
        if (expected_store_stamp is not None and post_stamp != expected_store_stamp) or (b_kind == "session" and is_utc_axis and not frame.empty and sess_idx is None):
            return wide_multi
        if self._max_entries and len(self._entries) >= self._max_entries:
            self._entries = self._entries[-(self._max_entries - 1):] if self._max_entries > 1 else []
        self._entries.append(_CachedPanelEntry(
            store_root=store_root, slot_id=slot_id, frequency=frequency, session_view=session_view, resolved_session_views=frozenset(resolved_session_views or ()),
            market_db=mdb, factor_identities=identities, hash_to_factor_ids={h: f for f, h in identities.items()}, ambiguous_if_unpinned=ambiguous_if_unpinned,
            covered_factors=frozenset(str(f) for f in covered_factors), bounds_kind=b_kind, covered_start_ts=start_ts, covered_end_ts=end_ts, is_utc_axis=is_utc_axis,
            store_stamp=post_stamp, market_factor_inputs=meta_copy, covered_instruments=frozenset(str(s) for s in instruments) if instruments is not None else None,
            dates=dates, bar_sessions=sess_idx, date_pos={ts: idx for idx, ts in enumerate(dates)}, stocks=stocks, stock_pos={str(s): idx for idx, s in enumerate(stocks)}, arrays=arrays, present=present,
        ))
        return wide_multi

    def match(self, *, store: MarketFactorValueStore, slot_id: Optional[str], frequency: str, session_view: Optional[str],
              market_db: Mapping[str, str], pinned_identities: Mapping[str, str], factor_names: Sequence[str],
              start_date: Any, end_date: Any, is_utc_axis: bool, instruments: Optional[Sequence[str]], bounds_kind: Optional[str] = None) -> Optional[_CachedPanelEntry]:
        if not self._entries or start_date is None or end_date is None:
            return None
        store_root, stamp = str(store.root), _store_stamp(store)
        self._prune_stale(store_root, stamp)
        if not self._entries:
            return None
        b_kind = bounds_kind or _bounds_kind(start_date, end_date)
        mdb = dict(market_db_identity(market_db)) if market_db else {}
        start_ts, end_ts = _normalize_bound_ts(start_date, is_utc=(b_kind == "utc")), _normalize_bound_ts(end_date, is_utc=(b_kind == "utc"))
        req_insts = frozenset(str(s) for s in instruments) if instruments is not None else None
        req_factors = list(dict.fromkeys(str(f) for f in factor_names))
        for entry in reversed(self._entries):
            if (entry.store_root != store_root or entry.store_stamp != stamp or entry.slot_id != slot_id
                    or entry.frequency != frequency or entry.market_db != mdb or entry.is_utc_axis != is_utc_axis
                    or entry.bounds_kind != b_kind or start_ts < entry.covered_start_ts or end_ts > entry.covered_end_ts):
                continue
            if session_view is None and entry.session_view is not None:
                continue
            if session_view is not None and entry.session_view != session_view and not (entry.session_view is None and entry.resolved_session_views == frozenset({session_view})):
                continue
            if req_insts is None and entry.covered_instruments is not None:
                continue
            if req_insts is not None and entry.covered_instruments is not None and not req_insts <= entry.covered_instruments:
                continue
            if all((entry.factor_identities.get(n) == pinned_identities[n] if n in pinned_identities
                    else n in entry.hash_to_factor_ids if _SHA256_RE.fullmatch(n)
                    else (n in entry.covered_factors and n not in entry.ambiguous_if_unpinned)) for n in req_factors):
                return entry
        return None

    @staticmethod
    def _resolve_source_names(entry: _CachedPanelEntry, factor_names: Sequence[str]) -> List[Tuple[str, str]]:
        return [(req, entry.hash_to_factor_ids.get(req, req) if (req not in entry.covered_factors and _SHA256_RE.fullmatch(req)) else req) for req in factor_names]

    @staticmethod
    def _col_map(entry: _CachedPanelEntry, stock_list: Sequence[str]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        pairs = [(dst, src) for dst, s in enumerate(stock_list) if (src := entry.stock_pos.get(s, -1)) >= 0]
        return (np.fromiter((p[0] for p in pairs), dtype=np.intp), np.fromiter((p[1] for p in pairs), dtype=np.intp)) if pairs else (None, None)

    def slice_date(self, entry: _CachedPanelEntry, date_ts: pd.Timestamp, stock_list: Sequence[str], factor_names: Sequence[str]) -> pd.DataFrame:
        out = np.full((len(stock_list), len(factor_names)), np.nan, dtype=np.float64)
        row_idx = entry.date_pos.get(date_ts)
        dst_idx, src_idx = self._col_map(entry, stock_list) if (row_idx is not None and stock_list and factor_names) else (None, None)
        if row_idx is not None and dst_idx is not None:
            for j, (_, src_name) in enumerate(self._resolve_source_names(entry, factor_names)):
                if (arr := entry.arrays.get(src_name)) is not None:
                    out[dst_idx, j] = arr[row_idx, src_idx]
        return pd.DataFrame(out, index=list(stock_list), columns=list(factor_names))

    @staticmethod
    def _date_mask(entry: _CachedPanelEntry, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> np.ndarray:
        axis = entry.bar_sessions if entry.bounds_kind == "session" else entry.dates
        return np.asarray((axis >= start_ts) & (axis <= end_ts), dtype=bool)

    def slice_panel(self, entry: _CachedPanelEntry, start_ts: pd.Timestamp, end_ts: pd.Timestamp, stock_list: Sequence[str],
                    factor_names: Sequence[str], *, preserve_stock_columns: bool = True, index_name: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        if not factor_names:
            return {}
        date_mask = self._date_mask(entry, start_ts, end_ts)
        sub_dates = entry.dates[date_mask]
        if index_name is not None:
            sub_dates = sub_dates.rename(index_name)
        raw_stocks = list(stock_list) if stock_list else ([] if preserve_stock_columns else [str(s) for s in entry.stocks])
        target_stocks = raw_stocks if preserve_stock_columns else sorted(dict.fromkeys(raw_stocks))
        dst_idx, src_idx = self._col_map(entry, target_stocks) if (len(sub_dates) and target_stocks) else (None, None)
        col_name = "instrument_id" if preserve_stock_columns else "stock_code"
        cols = pd.Index(target_stocks, name=col_name)
        empty_panel = (
            pd.DataFrame(columns=list(target_stocks), dtype=np.float64)
            if preserve_stock_columns
            else pd.DataFrame(index=sub_dates[0:0], columns=pd.Index([], name="stock_code"), dtype=np.float64)
        )
        panels: Dict[str, pd.DataFrame] = {}
        for req_name, src_name in self._resolve_source_names(entry, factor_names):
            arr, pmask = entry.arrays.get(src_name), entry.present.get(src_name)
            if arr is None or pmask is None or dst_idx is None or len(sub_dates) == 0:
                panels[req_name] = empty_panel.copy()
                continue
            sub_arr = np.full((len(sub_dates), len(target_stocks)), np.nan, dtype=np.float64)
            sub_arr[:, dst_idx] = arr[date_mask][:, src_idx]
            sub_pres = np.zeros((len(sub_dates), len(target_stocks)), dtype=bool)
            sub_pres[:, dst_idx] = pmask[date_mask][:, src_idx]
            row_mask = sub_pres.any(axis=1)
            if not row_mask.any():
                panels[req_name] = empty_panel.copy()
            elif preserve_stock_columns:
                panels[req_name] = pd.DataFrame(sub_arr[row_mask], index=sub_dates[row_mask], columns=cols)
            else:
                col_mask = sub_pres[row_mask].any(axis=0)
                panels[req_name] = pd.DataFrame(sub_arr[np.ix_(row_mask, col_mask)], index=sub_dates[row_mask], columns=cols[col_mask])
        return panels

    def _slice_window(self, entry: _CachedPanelEntry, start_ts: pd.Timestamp, end_ts: pd.Timestamp, instruments: Optional[Sequence[str]], factor_names: Sequence[str]):
        if entry.dates.empty or not factor_names:
            return None
        date_mask = self._date_mask(entry, start_ts, end_ts)
        sub_dates = entry.dates[date_mask]
        cand_stocks = [s for s in sorted(set(instruments)) if s in entry.stock_pos] if instruments is not None else [str(s) for s in entry.stocks]
        if len(sub_dates) == 0 or not cand_stocks:
            return None
        return date_mask, sub_dates, cand_stocks, np.fromiter((entry.stock_pos[s] for s in cand_stocks), dtype=np.intp)

    def slice_wide_panel(self, entry: _CachedPanelEntry, start_ts: pd.Timestamp, end_ts: pd.Timestamp,
                         instruments: Optional[Sequence[str]], factor_names: Sequence[str]) -> pd.DataFrame:
        win = self._slice_window(entry, start_ts, end_ts, instruments, factor_names)
        if win is None:
            return pd.DataFrame()
        date_mask, sub_dates, cand_stocks, col_idx = win
        any_col, any_row, per_factor = np.zeros(len(cand_stocks), dtype=bool), np.zeros(len(sub_dates), dtype=bool), {}
        for fname in factor_names:
            arr, pmask = entry.arrays.get(fname), entry.present.get(fname)
            if arr is not None and pmask is not None:
                sub_pres = pmask[date_mask][:, col_idx]
                per_factor[fname] = (arr[date_mask][:, col_idx], sub_pres)
                any_col |= sub_pres.any(axis=0)
                any_row |= sub_pres.any(axis=1)
        kept_idx, kept_rows = np.flatnonzero(any_col), np.flatnonzero(any_row)
        if len(kept_idx) == 0 or len(kept_rows) == 0:
            return pd.DataFrame()
        kept_stocks, n_kept = [cand_stocks[i] for i in kept_idx], len(kept_idx)
        data = np.full((len(kept_rows), len(factor_names) * n_kept), np.nan, dtype=np.float64)
        for j, fname in enumerate(factor_names):
            if (pair := per_factor.get(fname)) is not None:
                data[:, j * n_kept : (j + 1) * n_kept] = pair[0][np.ix_(kept_rows, kept_idx)]
        return pd.DataFrame(data, index=sub_dates[kept_rows], columns=pd.MultiIndex.from_product([list(factor_names), kept_stocks], names=[None, "stock_code"]))

    def slice_long_frame(self, entry: _CachedPanelEntry, start_ts: pd.Timestamp, end_ts: pd.Timestamp,
                         instruments: Optional[Sequence[str]], factor_names: Sequence[str]) -> pd.DataFrame:
        win = self._slice_window(entry, start_ts, end_ts, instruments, factor_names)
        if win is None:
            return pd.DataFrame(columns=["date", "stock_code", "factor_name", "factor_value"])
        date_mask, sub_dates, cand_stocks, col_idx = win
        chunks, stock_arr = [], np.asarray(cand_stocks, dtype=object)
        for fname in factor_names:
            arr, pmask = entry.arrays.get(fname), entry.present.get(fname)
            if arr is None or pmask is None:
                continue
            r_idx, c_idx = np.nonzero(pmask[date_mask][:, col_idx])
            if len(r_idx):
                sub_vals = arr[date_mask][:, col_idx]
                chunks.append(pd.DataFrame({
                    "date": sub_dates.take(r_idx), "stock_code": stock_arr[c_idx],
                    "factor_name": str(fname), "factor_value": sub_vals[r_idx, c_idx],
                }))
        if not chunks:
            return pd.DataFrame(columns=["date", "stock_code", "factor_name", "factor_value"])
        out = pd.concat(chunks, ignore_index=True)
        return out.sort_values(["date", "stock_code", "factor_name"], kind="mergesort").reset_index(drop=True)

    @staticmethod
    def slice_market_factor_inputs(entry: _CachedPanelEntry, factor_names: Sequence[str]) -> Optional[Dict[str, Any]]:
        meta = entry.market_factor_inputs
        if not meta:
            return None
        req_set = set(factor_names)
        return {
            "identities": {k: v for k, v in meta.get("identities", {}).items() if k in req_set},
            "shard_paths": list(meta.get("shard_paths", [])),
            "factors": [dict(item) for item in meta.get("factors", []) if item.get("factor_id") in req_set],
        }


def resolve_market_input(
    slot: MarketSlot | None, slot_id: str | None, frequency: str,
) -> tuple[str, str]:
    if slot is not None and not isinstance(slot, MarketSlot):
        raise TypeError("slot must be a MarketSlot")
    if slot_id is not None and (not isinstance(slot_id, str) or not slot_id.strip()):
        raise ValueError("slot_id must be a nonempty string")
    if slot is not None and slot_id is not None and slot.slot_id != slot_id:
        raise ValueError(f"slot_id {slot_id!r} does not match MarketSlot {slot.slot_id!r}")
    parsed = Frequency.parse(frequency)
    if parsed.canonical is None:
        raise ValueError(f"Invalid synthesis frequency: {frequency!r}")
    return slot.slot_id if slot is not None else slot_id or DEFAULT_SLOT_ID, parsed.canonical


def _committed_identities(
    store: MarketFactorValueStore,
    slot_id: str,
    frequency: str,
    market_db: Mapping[str, str],
    *,
    registered_out: dict[str, set[str]] | None = None,
) -> dict[str, list[str]]:
    """Resolve committed candidate identity hashes from committed batches only."""
    identities, batches = store._load_committed_state()
    if registered_out is not None:
        for fhash, record in identities.items():
            rec_freq = record.get("output_frequency") or record.get("frequency")
            if rec_freq != frequency or record.get("slot_id") != slot_id:
                continue
            rec_mdb = market_db_identity(record) or market_db_identity(record.get("slot_data_fingerprint"))
            if market_db and rec_mdb != market_db:
                continue
            registered_out.setdefault(str(record["factor_id"]), set()).add(str(fhash))
    by_factor: dict[str, set[str]] = {}
    for batch in batches:
        fhash = str(batch["factor_identity_hash"])
        if str(batch["frequency"]) != frequency:
            continue
        record = identities.get(fhash, {})
        if record.get("slot_id") != slot_id:
            continue
        if market_db and market_db_identity(record) != market_db:
            continue
        if not batch.get("shards"):
            continue
        by_factor.setdefault(str(batch["factor_id"]), set()).add(fhash)
    return {name: sorted(hashes) for name, hashes in by_factor.items()}


def plan_market_factor_values(
    store: MarketFactorValueStore,
    factor_names: Sequence[str],
    factor_identities: Mapping[str, str],
    start_date: str,
    end_date: str,
    instruments: list[str] | None,
    *,
    slot_id: str | None = None,
    frequency: str = "1d",
    slot: MarketSlot | None = None,
    ambiguous_out: Optional[set[str]] = None,
) -> tuple[dict[str, str], FactorReadPlan | None]:
    """Pin committed shards for one slot and output frequency."""
    if not isinstance(factor_identities, Mapping):
        raise TypeError("factor_identities must map factor names to full identity hashes")
    slot_id, frequency = resolve_market_input(slot, slot_id, frequency)
    registered: dict[str, set[str]] | None = {} if ambiguous_out is not None else None
    committed = _committed_identities(
        store, slot_id, frequency, slot_market_db_identity(slot), registered_out=registered,
    )
    selected: dict[str, str] = {}
    for name in dict.fromkeys(factor_names):
        pinned = factor_identities.get(name)
        hashes = committed.get(name, [])
        if ambiguous_out is not None and (
            len(hashes) > 1 or len((registered or {}).get(name, ())) > 1
        ):
            ambiguous_out.add(str(name))
        if not hashes and pinned is None:
            continue
        if pinned is not None:
            pinned_hash = validate_sha256_hex(pinned, f"factor_identities[{name!r}]")
            hashes = [item for item in hashes if item == pinned_hash]
        if len(hashes) != 1:
            raise ValueError(
                f"Select one Scheme B identity for {name!r} in {slot_id}/{frequency} "
                f"with factor_identities. Matching hashes: {hashes}"
            )
        selected[name] = hashes[0]
    plan = store.plan_read(
        factor_identity_hash=list(selected.values()), frequency=frequency, slot_id=slot_id,
        session_start=start_date, session_end=end_date, instruments=instruments,
    ) if selected else None
    if plan is not None:
        require_single_market_db(list(plan.market_databases.values()))
    return selected, plan


def plan_daily_market_values(
    store: MarketFactorValueStore,
    factor_names: Sequence[str],
    factor_identities: Mapping[str, str],
    start_date: str,
    end_date: str,
    instruments: list[str] | None,
    *,
    slot_id: str = DEFAULT_SLOT_ID,
) -> tuple[dict[str, str], FactorReadPlan | None]:
    return plan_market_factor_values(
        store, factor_names, factor_identities, start_date, end_date, instruments, slot_id=slot_id,
    )


def read_market_factor_values(
    plan: FactorReadPlan, frequency: str, *, return_sessions: bool = False,
) -> Any:
    rows = read_market_plan(plan, None)
    dates = pd.to_datetime(rows.session_id) if frequency == "1d" else rows.timestamp_utc
    frame = rows.assign(date=dates, stock_code=rows.instrument_id, factor_name=rows.factor_id)
    keys = ["date", "stock_code", "factor_name"]
    if frame.duplicated(keys).any():
        raise ValueError("Scheme B factor rows contain duplicate synthesis keys")
    out = frame[[*keys, "factor_value"]].sort_values(keys)
    if not return_sessions:
        return out
    sess_map = (
        dict(zip(pd.DatetimeIndex(pd.to_datetime(rows.timestamp_utc, utc=True)).as_unit("ns"), pd.DatetimeIndex(pd.to_datetime(rows.session_id)).normalize().as_unit("ns")))
        if frequency != "1d" and not rows.empty
        else {}
    )
    return out, sess_map


def read_daily_market_values(plan: FactorReadPlan) -> pd.DataFrame:
    return read_market_factor_values(plan, "1d")


def market_factor_inputs(
    identities: Mapping[str, str], plan: FactorReadPlan, slot_id: str, frequency: str,
) -> dict:
    return {
        "identities": dict(identities),
        "shard_paths": [str(path) for path in plan.shard_paths],
        "factors": [
            {"factor_id": name, "factor_identity_hash": identity, "slot_id": slot_id, "frequency": frequency,
             **plan.market_databases.get(identity, {})}
            for name, identity in identities.items()
        ],
    }


class FactorReader:
    """Resolve each Scheme B input by its unique or pinned identity."""

    def __init__(
        self,
        database_path: str,
        results_database_path: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        data_bindings: Optional[dict] = None,
        publication_metadata: Optional[dict] = None,
        *,
        factor_values_store: MarketFactorValueStore | str | Path | None = None,
        slot: MarketSlot | None = None,
        slot_id: str | None = None,
        frequency: str = "1d",
        factor_identities: Mapping[str, str] | None = None,
        panel_cache: Optional[PreloadedFactorPanelCache] = None,
    ) -> None:
        from utils.data_store import binding_contract, output_context, resolve_connection_binding

        self.data_bindings = binding_contract(data_bindings)
        if self.data_bindings and not self.data_bindings.get("output_db"):
            raise ValueError("Bound factor reads require output_db")
        self.publication_metadata = output_context(publication_metadata)
        self.logger = logger or logging.getLogger(__name__)
        self.database_path = database_path
        self.results_database_path = results_database_path or database_path
        self._read_bindings: dict[bool, dict] = {}
        for results, path in ((False, self.database_path), (True, self.results_database_path)):
            selected = self.data_bindings
            if selected:
                requested = str(Path(path).expanduser().resolve())
                path, selected = resolve_connection_binding(requested, selected, allow_labels=True)
                if Path(path).resolve() != Path(self.data_bindings["output_db"]).resolve():
                    raise ValueError("FactorReader source must select the output store")
            if results:
                self.results_database_path = path
            else:
                self.database_path = path
            self._read_bindings[results] = selected

        # Reads must be side-effect free.  Create a writer only at an explicit
        # save operation, after the caller has chosen an output store.
        self._writer: Optional[DuckDBResultsWriter] = None
        if self.data_bindings and (factor_values_store is not None or factor_identities):
            raise ValueError("Frozen factor bindings already select their input artifacts")
        self.slot = slot
        self.slot_id, self.frequency = resolve_market_input(slot, slot_id, frequency)
        if self.data_bindings and (self.slot_id != DEFAULT_SLOT_ID or self.frequency != "1d"):
            raise ValueError("Frozen DuckDB factor bindings use the jq_ashare_local daily contract")
        self._factor_identities = {
            name: validate_sha256_hex(identity, f"factor_identities[{name!r}]")
            for name, identity in (factor_identities or {}).items()
        }
        self._slot = slot
        self._market_store = None
        if not self.data_bindings:
            if isinstance(factor_values_store, MarketFactorValueStore):
                self._market_store = factor_values_store
            elif factor_values_store is not None:
                self._market_store = MarketFactorValueStore(factor_values_store)
            else:
                self._market_store = MarketFactorValueStore.beside_results_database(self.database_path)
        self._market_output = (
            self._market_store if factor_values_store is not None or self.results_database_path == self.database_path
            else MarketFactorValueStore.beside_results_database(self.results_database_path)
        )
        self._panel_cache: Optional[PreloadedFactorPanelCache] = panel_cache
        if self.data_bindings:
            with self.get_connection() as conn:
                if "factor_values" not in _duckdb_tables(conn):
                    raise ValueError("Frozen DuckDB factor store has no bound factor_values table")

    def clear_cache(self) -> None:
        if self._panel_cache is not None:
            self._panel_cache.clear()

    @contextmanager
    def panel_cache_scope(self, *, max_entries: int = 1):
        prev = self._panel_cache
        scoped = PreloadedFactorPanelCache(max_entries=max_entries)
        self._panel_cache = scoped
        try:
            yield scoped
        finally:
            scoped.clear()
            self._panel_cache = prev

    def _match_panel_cache(self, factor_names: Sequence[str], start_date: str, end_date: str, stock_pool: list[str] | None) -> Optional[_CachedPanelEntry]:
        if self._market_store is None or self._panel_cache is None:
            return None
        return self._panel_cache.match(
            store=self._market_store, slot_id=self.slot_id, frequency=self.frequency, session_view=None,
            market_db=slot_market_db_identity(self._slot), pinned_identities=self._factor_identities,
            factor_names=factor_names, start_date=start_date, end_date=end_date,
            is_utc_axis=_is_utc_index_frequency(self.frequency), bounds_kind=_bounds_kind(start_date, end_date),
            instruments=stock_pool or None,
        )

    def _populate_panel_cache(self, factor_names: Sequence[str], start_date: str, end_date: str, stock_pool: list[str] | None) -> Tuple[pd.DataFrame, Optional[_CachedPanelEntry]]:
        ambiguous: set[str] = set()
        pre_stamp = _store_stamp(self._market_store)
        selected, plan = plan_market_factor_values(
            self._market_store, factor_names, self._factor_identities, start_date, end_date, stock_pool or None,
            slot_id=self.slot_id, frequency=self.frequency, slot=self._slot, ambiguous_out=ambiguous,
        )
        is_utc, b_kind = _is_utc_index_frequency(self.frequency), _bounds_kind(start_date, end_date)
        frame, sess_map = read_market_factor_values(plan, self.frequency, return_sessions=True) if plan is not None else (pd.DataFrame(columns=["date", "stock_code", "factor_name", "factor_value"]), {})
        meta = market_factor_inputs(selected, plan, self.slot_id, self.frequency) if plan is not None else None
        if meta is not None:
            frame.attrs["market_factor_inputs"] = meta
        entry: Optional[_CachedPanelEntry] = None
        if self._panel_cache is not None:
            prev_last = self._panel_cache._entries[-1] if self._panel_cache._entries else None
            self._panel_cache.put_long_frame(
                store=self._market_store, slot_id=self.slot_id, frequency=self.frequency, session_view=None,
                market_db=slot_market_db_identity(self._slot), factor_identities=selected,
                ambiguous_if_unpinned=frozenset(ambiguous), covered_factors=factor_names, start_date=start_date,
                end_date=end_date, is_utc_axis=is_utc, bounds_kind=b_kind, bar_sessions=sess_map,
                expected_store_stamp=pre_stamp, instruments=stock_pool or None, frame=frame, metadata=meta,
            )
            cur_last = self._panel_cache._entries[-1] if self._panel_cache._entries else None
            if plan is not None and cur_last is not None and cur_last is not prev_last:
                entry = cur_last
        return frame, entry

    def _market_values(self, factor_names: Sequence[str], start_date: str, end_date: str, stock_pool: list[str] | None) -> pd.DataFrame:
        if (cached := self._match_panel_cache(factor_names, start_date, end_date, stock_pool)) is not None and self._panel_cache is not None:
            b_utc = cached.bounds_kind == "utc"
            frame = self._panel_cache.slice_long_frame(cached, _normalize_bound_ts(start_date, is_utc=b_utc), _normalize_bound_ts(end_date, is_utc=b_utc), stock_pool or None, factor_names)
            if (meta := self._panel_cache.slice_market_factor_inputs(cached, factor_names)) is not None:
                frame.attrs["market_factor_inputs"] = meta
            return frame
        return self._populate_panel_cache(factor_names, start_date, end_date, stock_pool)[0]

    def with_market_input(
        self, *, slot: MarketSlot | None, slot_id: str | None, frequency: str | None,
        factor_values_store: MarketFactorValueStore | str | Path | None,
        factor_identities: Mapping[str, str] | None,
    ) -> FactorReader:
        selected_slot = slot if slot is not None else self.slot
        return FactorReader(
            self.database_path, self.results_database_path, self.logger, self.data_bindings, self.publication_metadata,
            slot=selected_slot,
            slot_id=slot_id if slot_id is not None else self.slot_id if selected_slot is None else None,
            frequency=self.frequency if frequency is None else frequency,
            factor_values_store=self._market_store if factor_values_store is None else factor_values_store,
            factor_identities=self._factor_identities if factor_identities is None else factor_identities,
        )

    @contextmanager
    def get_connection(self, results_db: bool = False):
        path = self.results_database_path if results_db else self.database_path
        bindings = self._read_bindings[results_db]
        if bindings:
            from utils.data_store import connect_output

            with connect_output(path, bindings=bindings, allow_labels=True) as conn:
                yield conn
            return
        conn = connect_read_only_with_retry(path, bindings=bindings)
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _fetchdf(conn: Any, query: str, params: list[Any]) -> pd.DataFrame:
        return conn.execute(query, params).fetchdf()

    def get_available_factors(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> List[str]:
        if self._market_store is not None:
            committed = _committed_identities(
                self._market_store, self.slot_id, self.frequency, slot_market_db_identity(self._slot),
            )
            if not committed:
                return []
            if start_date or end_date:
                hashes = [item for group in committed.values() for item in group]
                rows = self._market_store.read_factor_values(
                    factor_identity_hash=hashes, slot_id=self.slot_id,
                    frequency=self.frequency, session_start=start_date, session_end=end_date,
                )
                return sorted(rows.factor_id.unique())
            return sorted(committed)
        clauses, params = ["1=1"], []
        if start_date:
            clauses.append("date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("date <= ?")
            params.append(end_date)
        with self.get_connection() as conn:
            query = "SELECT DISTINCT factor_name FROM factor_values WHERE " + " AND ".join(clauses)
            return sorted(self._fetchdf(conn, query, params)["factor_name"])

    def get_factor_values(
        self,
        factor_name: str,
        start_date: str,
        end_date: str,
        stock_pool: Optional[List[str]] = None,
        pivot_format: bool = True,
    ) -> pd.DataFrame:
        if self._market_store is not None:
            if pivot_format:
                return self.get_multiple_factors([factor_name], start_date, end_date, stock_pool)[factor_name]
            return self._market_values([factor_name], start_date, end_date, stock_pool).drop(columns="factor_name")
        query = """
            SELECT date, stock_code, factor_value FROM factor_values
            WHERE factor_name = ? AND date >= ? AND date <= ?
        """
        params: list[Any] = [factor_name, start_date, end_date]
        if stock_pool:
            query += " AND stock_code = ANY(?)"; params.append(stock_pool)
        query += " ORDER BY date, stock_code"
        with self.get_connection() as conn:
            frame = self._fetchdf(conn, query, params)
        if frame.empty:
            return pd.DataFrame()
        frame["date"] = pd.to_datetime(frame["date"])
        return frame.pivot(index="date", columns="stock_code", values="factor_value") if pivot_format else frame

    def get_multiple_factors(
        self,
        factor_names: List[str],
        start_date: str,
        end_date: str,
        stock_pool: Optional[List[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        if not factor_names:
            return {}
        if self._market_store is not None:
            cached = self._match_panel_cache(factor_names, start_date, end_date, stock_pool)
            if cached is not None and self._panel_cache is not None:
                b_utc = cached.bounds_kind == "utc"
                panels = self._panel_cache.slice_panel(
                    cached,
                    _normalize_bound_ts(start_date, is_utc=b_utc),
                    _normalize_bound_ts(end_date, is_utc=b_utc),
                    stock_pool or [],
                    factor_names,
                    preserve_stock_columns=False,
                )
                for name, panel in panels.items():
                    meta = self._panel_cache.slice_market_factor_inputs(cached, [name])
                    if meta and name in meta.get("identities", {}):
                        panel.attrs["market_factor_inputs"] = meta
                return panels
            frame, _ = self._populate_panel_cache(factor_names, start_date, end_date, stock_pool)
            panels = {}
            metadata = frame.attrs.get("market_factor_inputs")
            grouped = (
                {str(fname): grp for fname, grp in frame.groupby("factor_name", sort=False)}
                if not frame.empty
                else {}
            )
            empty_pivot = frame.iloc[0:0].pivot(index="date", columns="stock_code", values="factor_value")
            for name in factor_names:
                rows = grouped.get(name)
                panel = (
                    rows.pivot(index="date", columns="stock_code", values="factor_value")
                    if rows is not None
                    else empty_pivot.copy()
                )
                if metadata and name in metadata["identities"]:
                    panel.attrs["market_factor_inputs"] = {
                        "identities": {name: metadata["identities"][name]},
                        "shard_paths": list(metadata["shard_paths"]),
                        "factors": [dict(factor) for factor in metadata["factors"] if factor["factor_id"] == name],
                    }
                panels[name] = panel
            return panels
        query = """
            SELECT date, stock_code, factor_name, factor_value FROM factor_values
            WHERE factor_name = ANY(?) AND date >= ? AND date <= ?
        """
        params: list[Any] = [factor_names, start_date, end_date]
        if stock_pool:
            query += " AND stock_code = ANY(?)"; params.append(stock_pool)
        query += " ORDER BY factor_name, date, stock_code"
        with self.get_connection() as conn:
            frame = self._fetchdf(conn, query, params)
        if not frame.empty:
            frame["date"] = pd.to_datetime(frame["date"])
        return {
            name: (frame.loc[frame["factor_name"] == name].pivot(index="date", columns="stock_code", values="factor_value")
                   if not frame.empty and (frame["factor_name"] == name).any() else pd.DataFrame())
            for name in factor_names
        }

    def save_composite_factor(
        self,
        composite_factor_df: pd.DataFrame,
        factor_name: str,
        overwrite: bool = True,
        batch_size: int = 1000,
        *,
        factor: FactorBase | None = None,
    ) -> bool:
        del batch_size
        if composite_factor_df.empty:
            return False
        if not overwrite and self.data_bindings:
            with self.get_connection(results_db=True) as conn:
                exists = "factor_values" in _duckdb_tables(conn) and conn.execute(
                    "SELECT 1 FROM factor_values WHERE factor_name = ? LIMIT 1", [factor_name],
                ).fetchone()
            if exists:
                raise ValueError(f"Factor already exists and overwrite=False: {factor_name}")
        if not self.publication_metadata:
            if factor is None:
                raise ValueError("Supply the composite FactorBase or use the harness write-factor-values command")
            store = self._market_output or MarketFactorValueStore.beside_results_database(self.results_database_path)
            if not overwrite and factor_name in _committed_identities(
                store, self.slot_id, self.frequency, slot_market_db_identity(factor.slot),
            ):
                raise ValueError(f"Factor already exists and overwrite=False: {factor_name}")
            receipt = save_factor_values(factor, store, factor_id=factor_name, factor_values=composite_factor_df)
            return receipt.inserted + receipt.skipped > 0
        if self._writer is None:
            self._writer = DuckDBResultsWriter(
                self.results_database_path,
                publication_metadata=self.publication_metadata,
                data_bindings=self.data_bindings,
            )
        return self._writer.publish_factor_values(composite_factor_df, factor_name) > 0

    def check_data_quality(self, factor_name: str, start_date: str, end_date: str, stock_pool: Optional[List[str]] = None) -> Dict[str, Any]:
        frame = self.get_factor_values(factor_name, start_date, end_date, stock_pool)
        if frame.empty:
            return {"error": "No data available"}
        values = frame.to_numpy().ravel(); valid = values[~pd.isna(values)]
        total = frame.size; non_null = int(frame.count().sum())
        mean, std = (float(np.mean(valid)), float(np.std(valid))) if len(valid) else (0.0, 0.0)
        outlier_ratio = float(np.mean(np.abs(valid - mean) > 3 * std)) if len(valid) and std else 0.0
        return {
            "data_shape": frame.shape, "total_cells": total, "non_null_cells": non_null,
            "null_cells": total - non_null, "coverage_ratio": non_null / total if total else 0,
            "outlier_ratio": outlier_ratio,
            "value_stats": {"mean": mean, "std": std, "min": float(np.min(valid)) if len(valid) else None, "max": float(np.max(valid)) if len(valid) else None},
        }
