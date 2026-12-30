"""Tier 2 (`flow` schema) declarative specs, window planner, and standalone JoinQuant extractor."""
import argparse, hashlib, importlib, json
from bisect import bisect_right
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig
    from data_pipeline.loaders.cn_equity_gapfill_specs import DatasetTableSpec, register_table_spec
except ImportError:  # Standalone remote execution inside JoinQuant Research without alphakiln installed.
    ChunkSpec = WindowConfig = DatasetTableSpec = register_table_spec = None  # type: ignore[assignment]

MONEY_FLOW_DATASET = "flow.equity_money_flow_1d"
MARGIN_TRADING_DATASET = "flow.equity_margin_trading_1d"
NORTHBOUND_DATASET = "flow.equity_northbound_holding_1d"
BILLBOARD_DATASET = "flow.event_billboard_daily"

NORTHBOUND_LINK_IDS: Tuple[int, ...] = (310001, 310002)
NORTHBOUND_QUARTERLY_CUTOFF = date(2024, 8, 17)
NORTHBOUND_DISCLOSURE_OPEN_DAY_OFFSET = 5
# Official SSE/SZSE/HKEX northbound closures erroneously marked open (312001) in upstream Oct 2024 calendar.
NORTHBOUND_KNOWN_CLOSED_DATES: FrozenSet[date] = frozenset({
    date(2024, 10, 1), date(2024, 10, 2), date(2024, 10, 3), date(2024, 10, 4),
    date(2024, 10, 5), date(2024, 10, 6), date(2024, 10, 7), date(2024, 10, 11),
})
LINK_CALENDAR_OPEN_TYPE_IDS: FrozenSet[int] = frozenset({312001, 312004, 312005})
LINK_CALENDAR_CLOSED_TYPE_IDS: FrozenSet[int] = frozenset({312002, 312003})
DEFAULT_ORM_PAGE_SIZE = 5000
DEFAULT_LINK_CALENDAR_LOOKAHEAD_DAYS = 45
DEFAULT_REMOTE_EXTRACTOR, DEFAULT_SOURCE, DEFAULT_DATA_VERSION = "jq_gapfill_tier2.py", "joinquant", "v1"

_RATE_LIMIT_KEYWORDS = ("rate limit", "ratelimit", "too many requests", "quota", "429", "频繁", "上限", "限流", "超限")
_BISECT_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, LookupError, TimeoutError, ConnectionError)
_SUSPECT_ROW_CAPS: FrozenSet[int] = frozenset({5000, 10000})
_LINEAGE_COLS: Tuple[Tuple[str, str], ...] = (("source", "VARCHAR"), ("data_version", "VARCHAR"))
_ARROW_TYPES: Dict[str, pa.DataType] = {"VARCHAR": pa.string(), "DATE": pa.date32(), "INTEGER": pa.int32(), "DOUBLE": pa.float64()}


class _TableDef(NamedTuple):
    dataset: str
    table: str
    task_prefix: str
    earliest_date: date
    stock_batch_size: Optional[int]
    columns: Tuple[Tuple[str, str], ...]
    primary_key: Tuple[str, ...]
    sort_keys: Tuple[str, ...]
    pit_clock_column: str
    not_null_columns: Tuple[str, ...]


def _dbl(*names: str) -> Tuple[Tuple[str, str], ...]:
    return tuple((n, "DOUBLE") for n in names)


_TABLE_DEFS: Tuple[_TableDef, ...] = (
    _TableDef(
        MONEY_FLOW_DATASET, "equity_money_flow_1d", "ak_t2_mf_", date(2010, 1, 4), 500,
        (("instrument_id", "VARCHAR"), ("trade_date", "DATE"),
         *_dbl("change_pct", "net_amount_main", "net_pct_main", "net_amount_xl", "net_pct_xl",
               "net_amount_l", "net_pct_l", "net_amount_m", "net_pct_m", "net_amount_s", "net_pct_s"),
         *_LINEAGE_COLS),
        ("instrument_id", "trade_date"), ("trade_date", "instrument_id"), "trade_date", ("source", "data_version"),
    ),
    _TableDef(
        MARGIN_TRADING_DATASET, "equity_margin_trading_1d", "ak_t2_mtss_", date(2010, 3, 31), 1000,
        (("instrument_id", "VARCHAR"), ("trade_date", "DATE"),
         *_dbl("fin_value", "fin_buy_value", "fin_refund_value", "sec_value",
               "sec_sell_value", "sec_refund_value", "fin_sec_value"),
         *_LINEAGE_COLS),
        ("instrument_id", "trade_date"), ("trade_date", "instrument_id"), "trade_date", ("source", "data_version"),
    ),
    _TableDef(
        NORTHBOUND_DATASET, "equity_northbound_holding_1d", "ak_t2_nb_", date(2017, 3, 17), None,
        (("instrument_id", "VARCHAR"), ("trade_date", "DATE"), ("pub_date", "DATE"),
         ("pub_date_source", "VARCHAR"), ("link_id", "INTEGER"),
         *_dbl("share_number", "share_ratio", "market_cap", "change_shares", "change_ratio"),
         ("disclosure_freq", "VARCHAR"), *_LINEAGE_COLS),
        ("instrument_id", "trade_date"), ("pub_date", "trade_date", "instrument_id"), "pub_date",
        ("pub_date_source", "link_id", "disclosure_freq", "source", "data_version"),
    ),
    _TableDef(
        BILLBOARD_DATASET, "event_billboard_daily", "ak_t2_bb_", date(2005, 1, 4), None,
        (("trade_date", "DATE"), ("instrument_id", "VARCHAR"), ("abnormal_code", "VARCHAR"),
         ("direction", "VARCHAR"), ("rank", "INTEGER"), ("sales_depart_name", "VARCHAR"), ("abnormal_name", "VARCHAR"),
         *_dbl("buy_value", "buy_rate", "sell_value", "sell_rate", "total_value", "net_value", "amount"),
         *_LINEAGE_COLS),
        ("trade_date", "instrument_id", "abnormal_code", "direction", "rank", "sales_depart_name"),
        ("trade_date", "instrument_id"), "trade_date", ("source", "data_version"),
    ),
)
_TABLE_DEF_BY_DATASET: Dict[str, _TableDef] = {d.dataset: d for d in _TABLE_DEFS}

TIER2_TABLE_SPECS: Tuple[Any, ...] = (
    tuple(
        DatasetTableSpec(d.dataset, "flow", d.table, d.columns, d.primary_key, d.sort_keys,
                         pit_clock_column=d.pit_clock_column, not_null_columns=d.not_null_columns)
        for d in _TABLE_DEFS
    ) if DatasetTableSpec is not None else ()
)


def register_tier2_specs(*, overwrite: bool = False) -> Tuple[Any, ...]:
    """Register all 4 Tier 2 (`flow.*`) specs in the shared gapfill spec registry."""
    if register_table_spec is None:
        raise RuntimeError("cn_equity_gapfill_specs is unavailable in standalone remote mode")
    return tuple(register_table_spec(spec, overwrite=overwrite) for spec in TIER2_TABLE_SPECS)


def _parse_date(val: Any) -> Optional[date]:
    if val is None or val is pd.NaT:
        return None
    pd_na = getattr(pd, "NA", None)
    if pd_na is not None and val is pd_na:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    try:
        ts = pd.Timestamp(val)
    except (ValueError, TypeError):
        return None
    return None if pd.isna(ts) else ts.date()


def _clean_str(val: Any) -> str:
    return "" if (val is None or pd.isna(val)) else str(val).strip()


def _opt_float(val: Any) -> Optional[float]:
    return None if (val is None or pd.isna(val)) else float(val)


def _quarantine(meta: Dict[str, Any], reason: str) -> None:
    meta["quarantined_rows"] += 1
    meta["quarantine_reasons"][reason] = meta["quarantine_reasons"].get(reason, 0) + 1


def _is_quarter_end(d: date) -> bool:
    return (d.month, d.day) in ((3, 31), (6, 30), (9, 30), (12, 31))


def _iter_quarters(start: date, end: date) -> List[Tuple[str, date, date]]:
    out: List[Tuple[str, date, date]] = []
    if start > end:
        return out
    y, q = start.year, (start.month - 1) // 3 + 1
    while True:
        q_start = date(y, (q - 1) * 3 + 1, 1)
        ny, nq = (y + 1, 1) if q == 4 else (y, q + 1)
        q_end = date(ny, (nq - 1) * 3 + 1, 1) - timedelta(days=1)
        if max(start, q_start) <= min(end, q_end):
            out.append((f"{y}Q{q}", max(start, q_start), min(end, q_end)))
        if q_end >= end:
            return out
        y, q = ny, nq


def build_tier2_window_configs(
    *, work_dir: Union[Path, str], start_date: Union[date, str] = date(2005, 1, 4), end_date: Union[date, str] = date(2026, 12, 14),
    securities: Optional[Sequence[str]] = None, datasets: Optional[Sequence[str]] = None,
    remote_extractor: Optional[str] = None, rolling_notebook: Optional[str] = None,
    protected_remote_names: FrozenSet[str] = frozenset(), source: str = DEFAULT_SOURCE,
    data_version: str = DEFAULT_DATA_VERSION, orm_page_size: int = DEFAULT_ORM_PAGE_SIZE,
) -> Dict[str, Any]:
    """Build deterministic quarterly `WindowConfig` plans for Tier 2 (`flow.*`) datasets."""
    if WindowConfig is None or ChunkSpec is None:
        raise RuntimeError("jq_window_orchestrator is unavailable in standalone remote mode")
    req_start, req_end = _parse_date(start_date), _parse_date(end_date)
    if req_start is None or req_end is None or req_start > req_end or isinstance(orm_page_size, bool) or orm_page_size < 1:
        raise ValueError(f"Invalid planner inputs: {start_date!r}..{end_date!r}, orm_page_size={orm_page_size!r}")
    effective_page_size = min(orm_page_size, DEFAULT_ORM_PAGE_SIZE)
    selected = tuple(datasets) if datasets is not None else tuple(_TABLE_DEF_BY_DATASET)
    unknown = [ds for ds in selected if ds not in _TABLE_DEF_BY_DATASET]
    if unknown:
        raise ValueError(f"Unknown Tier 2 datasets: {unknown}")
    norm_stocks = tuple(dict.fromkeys(str(s).strip() for s in securities if str(s).strip())) if securities is not None else None

    plans: Dict[str, Any] = {}
    for ds in selected:
        tdef = _TABLE_DEF_BY_DATASET[ds]
        exp_cols = tuple(c for c, _ in tdef.columns)
        resolved_extractor = f"{tdef.task_prefix}{DEFAULT_REMOTE_EXTRACTOR}" if remote_extractor is None else remote_extractor
        chunks: List[Any] = []
        for q_label, q_start, q_end in _iter_quarters(max(req_start, tdef.earliest_date), req_end):
            if ds == NORTHBOUND_DATASET and q_start > NORTHBOUND_QUARTERLY_CUTOFF and not _is_quarter_end(q_end):
                continue
            base = {"dataset": ds, "start_date": q_start.isoformat(), "end_date": q_end.isoformat(),
                    "output_prefix": tdef.task_prefix, "source": source, "data_version": data_version}
            if tdef.stock_batch_size is not None and norm_stocks is not None:
                for b_idx in range(0, len(norm_stocks), tdef.stock_batch_size):
                    cid = f"{q_label}_b{b_idx // tdef.stock_batch_size:03d}"
                    chunks.append(ChunkSpec(cid, {**base, "chunk_id": cid, "securities": list(norm_stocks[b_idx : b_idx + tdef.stock_batch_size])}, exp_cols))
            else:
                cfg = {**base, "chunk_id": q_label}
                if tdef.stock_batch_size is not None:
                    cfg["stock_batch_size"] = tdef.stock_batch_size
                if ds == NORTHBOUND_DATASET:
                    cfg.update({"page_size": effective_page_size, "link_calendar_lookahead_days": DEFAULT_LINK_CALENDAR_LOOKAHEAD_DAYS})
                chunks.append(ChunkSpec(q_label, cfg, exp_cols))
        plans[ds] = WindowConfig(
            dataset=ds, task_prefix=tdef.task_prefix, remote_extractor=resolved_extractor, work_dir=Path(work_dir),
            chunks=tuple(chunks), rolling_notebook=rolling_notebook,
            protected_remote_names=protected_remote_names, expected_columns=exp_cols,
        )
    return plans


def _is_rate_limit_error(exc: BaseException) -> bool:
    return getattr(exc, "http_status", None) == 429 or any(k in str(exc).lower() for k in _RATE_LIMIT_KEYWORDS)


def _bisect_fetch(
    fetch_fn: Callable[[date, date, Optional[Tuple[str, ...]]], Optional[pd.DataFrame]],
    start: date, end: date, stocks: Optional[Tuple[str, ...]], *, stats: Dict[str, int],
    suspect_row_caps: FrozenSet[int] = _SUSPECT_ROW_CAPS,
) -> List[pd.DataFrame]:
    """Call a JoinQuant function API and recursively bisect dates or stocks on error/cap anomaly."""
    can_d, can_s = start < end, stocks is not None and len(stocks) > 1

    def _split() -> List[pd.DataFrame]:
        if can_d and (not can_s or (end - start).days >= len(stocks or ())):
            mid = start + timedelta(days=(end - start).days // 2)
            return _bisect_fetch(fetch_fn, start, mid, stocks, stats=stats, suspect_row_caps=suspect_row_caps) + _bisect_fetch(
                fetch_fn, mid + timedelta(days=1), end, stocks, stats=stats, suspect_row_caps=suspect_row_caps)
        assert stocks is not None
        mid_i = len(stocks) // 2
        return _bisect_fetch(fetch_fn, start, end, stocks[:mid_i], stats=stats, suspect_row_caps=suspect_row_caps) + _bisect_fetch(
            fetch_fn, start, end, stocks[mid_i:], stats=stats, suspect_row_caps=suspect_row_caps)

    stats["api_calls"] += 1
    try:
        df = fetch_fn(start, end, stocks)
    except _BISECT_ERRORS as exc:
        if _is_rate_limit_error(exc) or not (can_d or can_s):
            raise
        return _split()
    if df is None or len(df) == 0:
        return []
    stats["api_raw_rows"] += int(len(df))
    return _split() if (len(df) in suspect_row_caps and (can_d or can_s)) else [df]


def paginate_orm_by_id(
    jq_api: Any, table: Any, base_filters: Sequence[Any], *, page_size: int = DEFAULT_ORM_PAGE_SIZE, stats: Optional[Dict[str, int]] = None
) -> pd.DataFrame:
    """Losslessly paginate a JoinQuant ORM table using `id > last_id ORDER BY id ASC LIMIT page_size`."""
    if isinstance(page_size, bool) or page_size < 1:
        raise ValueError(f"page_size must be >= 1: {page_size!r}")
    effective_page_size = min(page_size, DEFAULT_ORM_PAGE_SIZE)
    frames: List[pd.DataFrame] = []
    last_id: Optional[int] = None
    seen_ids: Set[int] = set()
    while True:
        filters = [*base_filters, *((table.id > last_id,) if last_id is not None else ())]
        if stats is not None:
            stats["api_calls"] += 1
        page = jq_api.finance.run_query(jq_api.query(table).filter(*filters).order_by(table.id.asc()).limit(effective_page_size))
        if page is None or len(page) == 0:
            break
        if "id" not in page.columns:
            raise ValueError("ORM pagination result missing required 'id' column")
        if stats is not None:
            stats["api_raw_rows"] += int(len(page))
        ids = [int(v) for v in page["id"].tolist()]
        if (last_id is not None and min(ids) <= last_id) or any(i in seen_ids for i in ids):
            raise RuntimeError(f"Non-advancing or duplicate ORM cursor id (last_id={last_id})")
        seen_ids.update(ids)
        frames.append(page)
        last_id = max(ids)
        if len(page) < effective_page_size:
            break
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _parse_open_link_days(calendar_df: pd.DataFrame) -> Tuple[Dict[int, List[date]], Optional[List[date]]]:
    """Extract sorted northbound open trading days per link_id (310001/310002), fail-closed on conflicts."""
    if calendar_df is None or len(calendar_df) == 0:
        return {}, None
    has_link, has_open, has_tid, has_type = ("link_id" in calendar_df.columns, "is_open" in calendar_df.columns,
                                             "type_id" in calendar_df.columns, "type" in calendar_df.columns)
    day_col = "day" if "day" in calendar_df.columns else ("trade_date" if "trade_date" in calendar_df.columns else None)
    if day_col is None:
        raise ValueError("STK_EXCHANGE_LINK_CALENDAR missing 'day'/'trade_date' column")
    state: Dict[Tuple[Optional[int], date], bool] = {}
    for row in calendar_df.to_dict("records"):
        link_key: Optional[int] = None
        if has_link:
            raw_link = row.get("link_id")
            if raw_link is None or pd.isna(raw_link):
                continue
            link_key = int(raw_link)
            if link_key not in NORTHBOUND_LINK_IDS:
                continue
        d = _parse_date(row.get(day_col))
        if d is None:
            continue
        if has_open:
            is_open = False if (row.get("is_open") is None or pd.isna(row.get("is_open"))) else bool(row["is_open"])
        elif has_tid:
            tid = None if (row.get("type_id") is None or pd.isna(row.get("type_id"))) else int(row["type_id"])
            is_open = tid in LINK_CALENDAR_OPEN_TYPE_IDS and tid not in LINK_CALENDAR_CLOSED_TYPE_IDS
        elif has_type:
            txt = _clean_str(row.get("type"))
            is_open = any(t in txt for t in ("正常交易日", "上午休市", "下午休市")) and "全天休市" not in txt and "周末" not in txt
        else:
            is_open = True
        key = (link_key, d)
        if key in state and state[key] != is_open:
            raise ValueError(f"Conflicting link calendar open status for {key}")
        state[key] = is_open
    if not has_link:
        return {}, sorted(d for (_, d), opn in state.items() if opn)
    by_link: Dict[int, List[date]] = {lid: [] for lid in NORTHBOUND_LINK_IDS}
    for (lid, d), opn in state.items():
        if opn and lid in by_link:
            by_link[lid].append(d)
    return {lid: sorted(days) for lid, days in by_link.items()}, None


def normalize_northbound_holdings(
    raw_df: pd.DataFrame, calendar_df: Optional[pd.DataFrame], *, source: str = DEFAULT_SOURCE,
    data_version: str = DEFAULT_DATA_VERSION, start_date: Optional[date] = None, end_date: Optional[date] = None,
    a_share_open_days: Optional[Sequence[Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply I1 northbound filter (310001/310002), 5th-open-day quarterly pub_date, and fail-closed quarantine."""
    cols = [c for c, _ in _TABLE_DEF_BY_DATASET[NORTHBOUND_DATASET].columns]
    meta: Dict[str, Any] = {"quarantined_rows": 0, "quarantine_reasons": {}, "filtered_rows": 0}
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame(columns=cols), meta
    by_link, shared_days = _parse_open_link_days(calendar_df) if calendar_df is not None else ({}, None)
    a_share_set: Optional[Set[date]] = (
        {d for d in (_parse_date(v) for v in a_share_open_days) if d is not None}
        if a_share_open_days is not None else None
    )
    if shared_days is not None:
        shared_days = [
            d for d in shared_days
            if d not in NORTHBOUND_KNOWN_CLOSED_DATES and (a_share_set is None or d in a_share_set)
        ]
    by_link = {
        lid: [
            d for d in days
            if d not in NORTHBOUND_KNOWN_CLOSED_DATES and (a_share_set is None or d in a_share_set)
        ]
        for lid, days in by_link.items()
    }
    work = raw_df.sort_values("id", kind="mergesort") if "id" in raw_df.columns else raw_df
    deduped: Dict[Tuple[str, date], Dict[str, Any]] = {}
    for row in work.to_dict("records"):
        if row.get("link_id") is None or pd.isna(row.get("link_id")):
            _quarantine(meta, "missing_link_id")
            continue
        link_id = int(row["link_id"])
        if link_id not in NORTHBOUND_LINK_IDS:
            meta["filtered_rows"] += 1
            continue
        inst = _clean_str(row.get("code") if "code" in row else row.get("instrument_id"))
        td = _parse_date(row.get("day") if "day" in row else row.get("trade_date"))
        if not inst or td is None:
            _quarantine(meta, "missing_primary_key")
            continue
        if (start_date is not None and td < start_date) or (end_date is not None and td > end_date):
            meta["filtered_rows"] += 1
            continue
        if td <= NORTHBOUND_QUARTERLY_CUTOFF:
            pub_date, pub_source, freq = td, "daily_eod", "daily"
        else:
            if not _is_quarter_end(td):
                _quarantine(meta, "non_quarter_end_northbound_snapshot")
                continue
            open_days = shared_days if shared_days is not None else by_link.get(link_id, [])
            target_idx = bisect_right(open_days, td) + NORTHBOUND_DISCLOSURE_OPEN_DAY_OFFSET - 1
            if target_idx >= len(open_days):
                _quarantine(meta, "unverifiable_northbound_pub_date")
                continue
            pub_date, pub_source, freq = open_days[target_idx], "exchange_link_5th_open_day", "quarterly"
        deduped[(inst, td)] = {
            "instrument_id": inst, "trade_date": td, "pub_date": pub_date, "pub_date_source": pub_source,
            "link_id": link_id, "disclosure_freq": freq, "source": source, "data_version": data_version,
            **{k: _opt_float(row.get(k)) for k in ("share_number", "share_ratio", "market_cap", "change_shares", "change_ratio")},
        }
    return pd.DataFrame(sorted(deduped.values(), key=lambda r: (r["pub_date"], r["trade_date"], r["instrument_id"])), columns=cols), meta


def _finalize_frame(
    dataset: str, raw_frames: List[pd.DataFrame], *, start_date: date, end_date: date, source: str, data_version: str
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    tdef = _TABLE_DEF_BY_DATASET[dataset]
    cols = [c for c, _ in tdef.columns]
    meta: Dict[str, Any] = {"quarantined_rows": 0, "quarantine_reasons": {}, "filtered_rows": 0}
    if not raw_frames:
        return pd.DataFrame(columns=cols), meta
    df = pd.concat(raw_frames, ignore_index=True)
    if df.empty:
        return pd.DataFrame(columns=cols), meta
    inst_col = next((c for c in ("sec_code", "code", "instrument_id") if c in df.columns), None)
    date_col = next((c for c in ("date", "day", "trade_date") if c in df.columns), None)
    if inst_col is None or date_col is None:
        raise ValueError(f"{dataset} upstream frame missing code/date columns: {list(df.columns)}")
    numeric_cols = [c for c, dt in tdef.columns if dt == "DOUBLE"]
    sort_cols = list(dict.fromkeys((*tdef.sort_keys, *tdef.primary_key)))
    deduped: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for row in df.to_dict("records"):
        inst, td = _clean_str(row.get(inst_col)), _parse_date(row.get(date_col))
        if not inst or td is None:
            _quarantine(meta, "missing_primary_key")
            continue
        if td < start_date or td > end_date:
            meta["filtered_rows"] += 1
            continue
        rec: Dict[str, Any] = {"instrument_id": inst, "trade_date": td, "source": source, "data_version": data_version}
        if dataset == BILLBOARD_DATASET:
            raw_ab = row.get("abnormal_code")
            ab_code = "" if (raw_ab is None or pd.isna(raw_ab)) else (str(int(raw_ab)) if (isinstance(raw_ab, float) and raw_ab.is_integer()) else str(raw_ab).strip())
            direction, raw_rank = _clean_str(row.get("direction")).upper(), row.get("rank")
            rank_val = (0 if direction == "ALL" else None) if (raw_rank is None or pd.isna(raw_rank)) else (None if (isinstance(raw_rank, float) and not raw_rank.is_integer()) else int(raw_rank))
            if not ab_code or not direction or rank_val is None:
                _quarantine(meta, "missing_billboard_pk")
                continue
            raw_dept, raw_abn = row.get("sales_depart_name"), row.get("abnormal_name")
            rec.update({"abnormal_code": ab_code, "direction": direction, "rank": rank_val,
                        "sales_depart_name": _clean_str(raw_dept),
                        "abnormal_name": None if (raw_abn is None or pd.isna(raw_abn)) else str(raw_abn).strip()})
        for col in numeric_cols:
            rec[col] = _opt_float(row.get(col))
        deduped[tuple(rec[k] for k in tdef.primary_key)] = rec
    return pd.DataFrame(sorted(deduped.values(), key=lambda r: tuple(r[k] for k in sort_cols)), columns=cols), meta


class _JqApiProxy:
    """Resolve JoinQuant APIs across ``jqdata`` with fallback to ``jqdata.apis``."""

    def __init__(self, primary: Any, fallback: Any = None) -> None:
        self._primary, self._fallback = primary, fallback

    def __getattr__(self, name: str) -> Any:
        for mod in (self._primary, self._fallback):
            if mod is not None:
                try:
                    return getattr(mod, name)
                except AttributeError:
                    pass
        raise AttributeError(f"module 'jqdata' (and 'jqdata.apis') has no attribute {name!r}")


def _load_live_jq_api() -> Any:
    import jqdata  # type: ignore[import-not-found]
    try:
        jq_apis: Any = importlib.import_module("jqdata.apis")
    except ImportError:
        jq_apis = None
    return _JqApiProxy(jqdata, jq_apis)


def extract_tier2_chunk(config: Dict[str, Any], *, jq_api: Any = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Extract, normalize, and validate one Tier 2 chunk using an injected or live `jqdata` API."""
    if jq_api is None:
        jq_api = _load_live_jq_api()
    dataset = str(config["dataset"])
    if dataset not in _TABLE_DEF_BY_DATASET:
        raise ValueError(f"Unsupported Tier 2 dataset: {dataset!r}")
    start_d, end_d = _parse_date(config["start_date"]), _parse_date(config["end_date"])
    if start_d is None or end_d is None or start_d > end_d:
        raise ValueError(f"Invalid chunk date range: {config.get('start_date')!r}..{config.get('end_date')!r}")
    source, data_version = str(config.get("source") or DEFAULT_SOURCE), str(config.get("data_version") or DEFAULT_DATA_VERSION)
    stats: Dict[str, int] = {"api_calls": 0, "api_raw_rows": 0}

    if dataset == NORTHBOUND_DATASET:
        raw_ps = config.get("page_size")
        page_size = DEFAULT_ORM_PAGE_SIZE if raw_ps is None else raw_ps
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
            raise ValueError(f"Invalid page_size: {raw_ps!r}")
        page_size = min(page_size, DEFAULT_ORM_PAGE_SIZE)
        hold_tbl = jq_api.finance.STK_HK_HOLD_INFO
        raw_df = paginate_orm_by_id(
            jq_api, hold_tbl, (hold_tbl.day >= start_d.isoformat(), hold_tbl.day <= end_d.isoformat(), hold_tbl.link_id.in_(list(NORTHBOUND_LINK_IDS))),
            page_size=page_size, stats=stats,
        )
        cal_df: Optional[pd.DataFrame] = None
        a_share_open_days: Optional[List[date]] = None
        if end_d > NORTHBOUND_QUARTERLY_CUTOFF:
            cal_tbl = jq_api.finance.STK_EXCHANGE_LINK_CALENDAR
            raw_la = config.get("link_calendar_lookahead_days")
            lookahead = DEFAULT_LINK_CALENDAR_LOOKAHEAD_DAYS if raw_la is None else raw_la
            if isinstance(lookahead, bool) or not isinstance(lookahead, int) or lookahead < 0:
                raise ValueError(f"Invalid link_calendar_lookahead_days: {raw_la!r}")
            cal_start = max(start_d, NORTHBOUND_QUARTERLY_CUTOFF + timedelta(days=1))
            cal_df = paginate_orm_by_id(
                jq_api, cal_tbl, (cal_tbl.day >= cal_start.isoformat(), cal_tbl.day <= (end_d + timedelta(days=lookahead)).isoformat(), cal_tbl.link_id.in_(list(NORTHBOUND_LINK_IDS))),
                page_size=page_size, stats=stats,
            )
            stats["api_calls"] += 1
            raw_trade_days = jq_api.get_all_trade_days()
            if raw_trade_days is None:
                a_share_open_days = []
            else:
                raw_trade_list = list(raw_trade_days)
                if raw_trade_list:
                    stats["api_raw_rows"] += len(raw_trade_list)
                a_share_open_days = [d for d in (_parse_date(v) for v in raw_trade_list) if d is not None]
        out_df, meta = normalize_northbound_holdings(
            raw_df, cal_df, source=source, data_version=data_version, start_date=start_d, end_date=end_d,
            a_share_open_days=a_share_open_days,
        )
        return out_df, {**stats, **meta}

    if dataset == BILLBOARD_DATASET:
        frames = _bisect_fetch(lambda s, e, _st: jq_api.get_billboard_list(None, start_date=s.isoformat(), end_date=e.isoformat()), start_d, end_d, None, stats=stats)
        out_df, meta = _finalize_frame(dataset, frames, start_date=start_d, end_date=end_d, source=source, data_version=data_version)
        return out_df, {**stats, **meta}

    raw_secs = config.get("securities")
    if raw_secs is not None:
        sec_batches = [tuple(str(s).strip() for s in raw_secs if str(s).strip())]
    else:
        stats["api_calls"] += 1
        sec_df = jq_api.get_all_securities(types=["stock"], date=None)
        stats["api_raw_rows"] += 0 if sec_df is None else int(len(sec_df))
        all_secs_set: Set[str] = set()
        if sec_df is not None and len(sec_df) > 0:
            for code, row in sec_df.iterrows():
                s_dt = _parse_date(row.get("start_date"))
                e_dt = _parse_date(row.get("end_date"))
                if (s_dt is None or s_dt <= end_d) and (e_dt is None or e_dt >= start_d):
                    all_secs_set.add(str(code).strip())
        all_secs = tuple(sorted(all_secs_set))
        raw_bs = config.get("stock_batch_size")
        bsize = _TABLE_DEF_BY_DATASET[dataset].stock_batch_size if raw_bs is None else raw_bs
        if isinstance(bsize, bool) or not isinstance(bsize, int) or bsize < 1:
            raise ValueError(f"Invalid stock_batch_size: {raw_bs!r}")
        sec_batches = [all_secs[i : i + bsize] for i in range(0, len(all_secs), bsize)]
    api_fn = jq_api.get_money_flow if dataset == MONEY_FLOW_DATASET else jq_api.get_mtss
    frames = [
        f for batch in sec_batches if batch
        for f in _bisect_fetch(lambda s, e, st: api_fn(list(st or ()), start_date=s.isoformat(), end_date=e.isoformat()), start_d, end_d, batch, stats=stats)
    ]
    out_df, meta = _finalize_frame(dataset, frames, start_date=start_d, end_date=end_d, source=source, data_version=data_version)
    return out_df, {**stats, **meta}


def _assert_targets_absent(*paths: Path) -> None:
    """Fail closed if any target output artifact already exists (never overwrite pre-existing files)."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {path}")


def run_remote_chunk(config_path: Union[Path, str], *, output_dir: Optional[Union[Path, str]] = None, jq_api: Any = None) -> Dict[str, Any]:
    """Execute one Tier 2 chunk config and fail-closed emit `<prefix><chunk_id>.parquet` + `.result.json`."""
    cfg_file = Path(config_path)
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Chunk config must be a JSON object: {cfg_file}")
    config_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    chunk_id, dataset, prefix = str(cfg["chunk_id"]), str(cfg["dataset"]), str(cfg.get("output_prefix") or "")
    out_root = Path(output_dir) if output_dir is not None else cfg_file.parent
    pq_path, res_path = out_root / f"{prefix}{chunk_id}.parquet", out_root / f"{prefix}{chunk_id}.result.json"
    _assert_targets_absent(pq_path, res_path)

    df, meta = extract_tier2_chunk(cfg, jq_api=jq_api)
    _assert_targets_absent(pq_path, res_path)
    cols = _TABLE_DEF_BY_DATASET[dataset].columns
    table = pa.Table.from_arrays(
        [pa.array(df[c].tolist() if c in df.columns else [], type=_ARROW_TYPES[t], from_pandas=True) for c, t in cols],
        schema=pa.schema([(c, _ARROW_TYPES[t]) for c, t in cols]),
    )
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    pq_bytes = sink.getvalue().to_pybytes()
    sidecar = {
        "chunk_id": chunk_id, "dataset": dataset, "config_sha256": config_sha,
        "sha256": hashlib.sha256(pq_bytes).hexdigest(), "rows": int(table.num_rows),
        "api_calls": int(meta["api_calls"]), "api_raw_rows": int(meta["api_raw_rows"]),
        "quarantined_rows": int(meta["quarantined_rows"]), "quarantine_reasons": dict(meta["quarantine_reasons"]),
        "filtered_rows": int(meta["filtered_rows"]),
    }
    sidecar_text = json.dumps(sidecar, sort_keys=True, ensure_ascii=False, indent=2)
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []
    committed = False
    try:
        with pq_path.open("xb") as pq_handle:
            created.append(pq_path)
            pq_handle.write(pq_bytes)
        with res_path.open("x", encoding="utf-8") as res_handle:
            created.append(res_path)
            res_handle.write(sidecar_text)
        committed = True
        return sidecar
    finally:
        if not committed:
            for partial in reversed(created):
                if partial.exists():
                    partial.unlink()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone Tier 2 (flow.*) JoinQuant chunk extractor.")
    parser.add_argument("--config", required=True, type=Path, help="Path to chunk config JSON.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to config parent).")
    args = parser.parse_args(argv)
    print(json.dumps(run_remote_chunk(args.config, output_dir=args.output_dir), sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
