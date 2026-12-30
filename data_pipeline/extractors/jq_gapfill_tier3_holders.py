"""Tier 3B (corp schema) shareholder & mutual fund specs, chunk planning, and self-contained JQ extractor."""

import argparse
from datetime import date, datetime, timedelta
import errno, hashlib, json, math, os, re, shutil, tempfile
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig
    from data_pipeline.loaders.cn_equity_gapfill_specs import DatasetTableSpec, register_table_spec
except ImportError:
    ChunkSpec = WindowConfig = DatasetTableSpec = register_table_spec = None  # type: ignore[assignment]

DEFAULT_PAGE_SIZE, DEFAULT_END_DATE, MIN_VALID_DATE = 5000, date(2026, 12, 14), date(1990, 1, 1)
_VALID_A_SHARE_SUFFIX_RE, _SIX_DIGIT_RE = re.compile(r"^(\d{6})\.(XSHG|XSHE|XBEJ)$"), re.compile(r"^\d{6}$")
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_INT_STR_COLS = frozenset({"change_reason_id"})
_ARROW_TYPES: Dict[str, pa.DataType] = {
    "VARCHAR": pa.string(), "DATE": pa.date32(), "BIGINT": pa.int64(),
    "INTEGER": pa.int32(), "DOUBLE": pa.float64(), "BOOLEAN": pa.bool_(),
}
FetchPageFn = Callable[[str, str, str, str, int, int], pd.DataFrame]
FetchNullPitPageFn = Callable[[str, str, str, str, str, int, int], pd.DataFrame]


def _def(
    table: str, cols: str, pk: Tuple[str, ...], sort: Tuple[str, ...], start: date, unit: str, prefix: str,
    aliases: Dict[str, Tuple[str, ...]], *, jq_table: Optional[str] = None, jq_scope_tables: Optional[Dict[str, str]] = None,
    pit_col: str = "pub_date", jq_date_col: str = "pub_date", null_pit_window_col: Optional[str] = None,
    extra_not_null: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    return {
        "schema": "corp", "table": table,
        "columns": tuple((c.strip(), t.strip()) for c, t in (p.split(":") for p in cols.split(","))),
        "primary_key": pk, "sort_keys": sort, "pit_clock_column": pit_col,
        "not_null_columns": (*extra_not_null, "source", "data_version"), "default_start": start,
        "chunk_unit": unit, "jq_table": jq_table, "jq_scope_tables": jq_scope_tables,
        "jq_date_col": jq_date_col, "null_pit_window_col": null_pit_window_col,
        "task_prefix": prefix, "aliases": aliases,
    }


_DATASET_DEFS: Dict[str, Dict[str, Any]] = {
    "corp.shareholder_count_events": _def(
        "shareholder_count_events",
        "instrument_id:VARCHAR,source_record_id:BIGINT,pub_date:DATE,end_date:DATE,share_holders:DOUBLE,a_share_holders:DOUBLE,b_share_holders:DOUBLE,h_share_holders:DOUBLE,source:VARCHAR,data_version:VARCHAR",
        ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"),
        date(2005, 1, 1), "2y", "ak_t3_sh_cnt_",
        {"instrument_id": ("code", "instrument_id"), "source_record_id": ("id", "source_record_id")},
        jq_table="STK_HOLDER_NUM", null_pit_window_col="end_date",
    ),
    "corp.shareholder_top10_events": _def(
        "shareholder_top10_events",
        "instrument_id:VARCHAR,source_record_id:BIGINT,pub_date:DATE,holder_scope:VARCHAR,holder_rank:INTEGER,end_date:DATE,change_reason_id:VARCHAR,change_reason:VARCHAR,shareholder_name:VARCHAR,shareholder_class_id:INTEGER,shareholder_class:VARCHAR,share_number:DOUBLE,share_ratio:DOUBLE,sharesnature:VARCHAR,share_pledge:DOUBLE,share_freeze:DOUBLE,source:VARCHAR,data_version:VARCHAR",
        ("instrument_id", "source_record_id", "pub_date", "holder_scope", "holder_rank"), ("pub_date", "instrument_id", "holder_scope"),
        date(2005, 1, 1), "1y_scope", "ak_t3_sh_top10_",
        {"instrument_id": ("code", "instrument_id"), "source_record_id": ("id", "source_record_id"), "holder_rank": ("shareholder_rank", "holder_rank")},
        jq_scope_tables={"total": "STK_SHAREHOLDER_TOP10", "floating": "STK_SHAREHOLDER_FLOATING_TOP10"},
        null_pit_window_col="end_date",
    ),
    "corp.shareholder_change_events": _def(
        "shareholder_change_events",
        "instrument_id:VARCHAR,source_record_id:BIGINT,pub_date:DATE,end_date:DATE,change_type:INTEGER,shareholder_name:VARCHAR,change_number:DOUBLE,change_ratio:DOUBLE,price_ceiling:DOUBLE,after_change_ratio:DOUBLE,source:VARCHAR,data_version:VARCHAR",
        ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"),
        date(2009, 1, 1), "2y", "ak_t3_sh_chg_",
        {"instrument_id": ("code", "instrument_id"), "source_record_id": ("id", "source_record_id"), "change_type": ("type", "change_type")},
        jq_table="STK_SHAREHOLDERS_SHARE_CHANGE", null_pit_window_col="end_date",
    ),
    "corp.fund_holding_events": _def(
        "fund_holding_events",
        "fund_code:VARCHAR,instrument_id:VARCHAR,raw_symbol:VARCHAR,is_a_share:BOOLEAN,source_record_id:BIGINT,report_end_date:DATE,pub_date:DATE,report_type_id:INTEGER,report_type:VARCHAR,rank:INTEGER,shares:DOUBLE,market_cap:DOUBLE,proportion:DOUBLE,source:VARCHAR,data_version:VARCHAR",
        ("fund_code", "instrument_id", "report_end_date", "pub_date", "report_type_id", "source_record_id"), ("pub_date", "instrument_id", "fund_code"),
        date(2005, 1, 1), "1q_peak_split", "ak_t3_fund_hld_",
        {"fund_code": ("code", "fund_code"), "source_record_id": ("id", "source_record_id"), "report_end_date": ("period_end", "report_end_date")},
        jq_table="FUND_PORTFOLIO_STOCK", null_pit_window_col="period_end", extra_not_null=("raw_symbol", "is_a_share"),
    ),
    "corp.fund_share_1d": _def(
        "fund_share_1d",
        "fund_code:VARCHAR,trade_date:DATE,fund_name:VARCHAR,exchange_code:VARCHAR,shares:DOUBLE,source:VARCHAR,data_version:VARCHAR",
        ("fund_code", "trade_date"), ("trade_date", "fund_code"), date(2007, 8, 20), "1y", "ak_t3_fund_shr_",
        {"fund_code": ("code", "fund_code"), "trade_date": ("date", "trade_date"), "fund_name": ("name", "fund_name")},
        jq_table="FUND_SHARE_DAILY", pit_col="trade_date", jq_date_col="date",
    ),
}

TIER3_HOLDERS_TABLE_SPECS: Tuple[Any, ...] = (
    tuple(
        DatasetTableSpec(
            dataset=ds, schema=m["schema"], table=m["table"], columns=m["columns"], primary_key=m["primary_key"],
            sort_keys=m["sort_keys"], pit_clock_column=m["pit_clock_column"], not_null_columns=m["not_null_columns"],
        )
        for ds, m in _DATASET_DEFS.items()
    )
    if DatasetTableSpec is not None else ()
)


def register_tier3_holders_specs(*, overwrite: bool = False) -> Tuple[Any, ...]:
    """Register all 5 Tier 3B corp shareholder/fund DatasetTableSpec entries idempotently."""
    if register_table_spec is None:
        raise RuntimeError("data_pipeline.loaders.cn_equity_gapfill_specs is unavailable in standalone mode")
    return tuple(register_table_spec(spec, overwrite=overwrite) for spec in TIER3_HOLDERS_TABLE_SPECS)


def _is_missing(val: Any) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _parse_iso_date(text: str) -> date:
    if _ISO_DATE_RE.fullmatch(text) is None:
        raise ValueError(f"Invalid ISO date string: {text!r}")
    return date(int(text[:4]), int(text[5:7]), int(text[8:10]))


def _parse_date(val: Any) -> Optional[date]:
    if _is_missing(val) or isinstance(val, (bool, int, float)):
        return None
    if isinstance(val, (datetime, date)):
        return val.date() if isinstance(val, datetime) else val
    text = str(val).strip()
    if not text or text.lower() in {"nat", "none", "nan"}:
        return None
    try:
        return _parse_iso_date(text[:10]) if len(text) >= 10 and text[4] == "-" and text[7] == "-" else pd.Timestamp(text).date()
    except (ValueError, TypeError):
        return None


def _parse_float(val: Any) -> Optional[float]:
    if _is_missing(val) or isinstance(val, bool):
        return None
    try:
        fval = float(val)
        return fval if math.isfinite(fval) else None
    except (ValueError, TypeError):
        return None


def _parse_int(val: Any) -> Optional[int]:
    if _is_missing(val) or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        try:
            return int(val.strip())
        except ValueError:
            pass
    fval = _parse_float(val)
    return int(fval) if fval is not None and fval.is_integer() else None


def _parse_str(val: Any, *, clean_int_float: bool = False) -> Optional[str]:
    if _is_missing(val):
        return None
    if clean_int_float and isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return str(int(val))
    return str(val).strip() or None


def _build_master_lookup(codes: Iterable[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    exact, bare_hits = {}, {}
    for raw in codes:
        text = _parse_str(raw)
        if not text:
            continue
        upper = text.upper()
        exact[upper] = upper
        head = upper.split(".", 1)[0]
        if "." in upper and _SIX_DIGIT_RE.fullmatch(head):
            bare_hits.setdefault(head, set()).add(upper)
    return exact, {k: next(iter(v)) for k, v in bare_hits.items() if len(v) == 1}


def _normalize_symbol_with_index(raw_symbol: Any, master_index: Optional[Tuple[Dict[str, str], Dict[str, str]]]) -> Tuple[str, str, bool]:
    raw = _parse_str(raw_symbol, clean_int_float=True)
    if raw is None:
        raise ValueError("raw_symbol must be a non-empty string")
    upper = raw.upper()
    if master_index is not None:
        exact, bare = master_index
        return (exact[upper], raw, True) if upper in exact else (bare[raw], raw, True) if raw in bare else (raw, raw, False)
    match = _VALID_A_SHARE_SUFFIX_RE.fullmatch(upper)
    if match is not None:
        return f"{match.group(1)}.{match.group(2)}", raw, True
    if _SIX_DIGIT_RE.fullmatch(raw):
        suffix = "XSHG" if raw.startswith("6") else "XSHE" if raw.startswith(("0", "3")) else "XBEJ" if raw.startswith(("4", "8", "92")) else None
        if suffix is not None:
            return f"{raw}.{suffix}", raw, True
    return raw, raw, False


def normalize_fund_holding_symbol(raw_symbol: Any, security_master_codes: Optional[Iterable[str]] = None) -> Tuple[str, str, bool]:
    """Normalize FUND_PORTFOLIO_STOCK symbol into ``(instrument_id, raw_symbol, is_a_share)``."""
    return _normalize_symbol_with_index(raw_symbol, _build_master_lookup(security_master_codes) if security_master_codes is not None else None)


def _plan_date_windows(start: date, end: date, unit: str) -> List[Tuple[date, date]]:
    if start > end:
        raise ValueError(f"start_date ({start}) must be <= end_date ({end})")
    windows, cur = [], start
    while cur <= end:
        if unit == "2y":
            span_end = min(date(cur.year + 1, 12, 31), end)
        elif unit in ("1y", "1y_scope"):
            span_end = min(date(cur.year, 12, 31), end)
        elif unit in ("1q", "1q_peak_split"):
            qm = ((cur.month - 1) // 3 + 1) * 3
            span_end = min(date(cur.year + (1 if qm == 12 else 0), 1 if qm == 12 else qm + 1, 1) - timedelta(days=1), end)
            if unit == "1q_peak_split" and cur.year >= 2021 and qm in (3, 9):
                cut = date(cur.year, 3 if qm == 3 else 8, 29)
                if cur <= cut < span_end:
                    windows.append((cur, cut))
                    windows.append((cut + timedelta(days=1), span_end))
                    cur = span_end + timedelta(days=1)
                    continue
        else:
            raise ValueError(f"Unsupported chunk_unit: {unit!r}")
        windows.append((cur, span_end))
        cur = span_end + timedelta(days=1)
    return windows


def _get_meta(dataset: str) -> Dict[str, Any]:
    if dataset not in _DATASET_DEFS:
        raise KeyError(f"Unsupported Tier 3B dataset: {dataset!r}; expected {sorted(_DATASET_DEFS)}")
    return _DATASET_DEFS[dataset]


def _validate_page_size(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not (1 <= raw <= DEFAULT_PAGE_SIZE):
        raise ValueError(f"page_size must be an int in [1, {DEFAULT_PAGE_SIZE}], got {raw!r}")
    return raw


def plan_tier3_holders_chunks(
    dataset: str, *, start_date: Optional[Union[date, str]] = None, end_date: Optional[Union[date, str]] = None,
    data_version: str = "v1", page_size: int = DEFAULT_PAGE_SIZE,
    holder_scopes: Sequence[str] = ("total", "floating"), security_master_codes: Optional[Iterable[str]] = None,
) -> Tuple[Any, ...]:
    """Plan deterministic, PK-disjoint ChunkSpec entries for one Tier 3B corp dataset."""
    if ChunkSpec is None:
        raise RuntimeError("data_pipeline.extractors.jq_window_orchestrator is unavailable in standalone mode")
    ps, meta = _validate_page_size(page_size), _get_meta(dataset)
    start = _parse_date(start_date) if start_date is not None else meta["default_start"]
    end = _parse_date(end_date) if end_date is not None else DEFAULT_END_DATE
    if start is None or end is None:
        raise ValueError(f"Invalid start_date/end_date: {start_date!r}, {end_date!r}")
    expected_cols = tuple(c for c, _ in meta["columns"])
    master_list = sorted({c.strip().upper() for c in security_master_codes if str(c).strip()}) if security_master_codes is not None else None
    scopes = tuple(holder_scopes) if meta["chunk_unit"] == "1y_scope" else (None,)
    if meta["chunk_unit"] == "1y_scope" and (not scopes or len(set(scopes)) != len(scopes) or any(s not in meta["jq_scope_tables"] for s in scopes)):
        raise ValueError(f"Invalid or duplicate holder_scopes: {scopes!r}")
    chunks = []
    for ws, we in _plan_date_windows(start, end, meta["chunk_unit"]):
        base_id = f"{ws.strftime('%Y%m%d')}_{we.strftime('%Y%m%d')}"
        for scope in scopes:
            cid = f"{base_id}_{scope}" if scope else base_id
            cfg: Dict[str, Any] = {"chunk_id": cid, "dataset": dataset, "start_date": ws.isoformat(), "end_date": we.isoformat(), "data_version": data_version, "page_size": ps}
            if scope is not None:
                cfg["holder_scope"] = scope
            if dataset == "corp.fund_holding_events" and master_list is not None:
                cfg["security_master_codes"] = master_list
            chunks.append(ChunkSpec(chunk_id=cid, config=cfg, expected_columns=expected_cols))
    return tuple(chunks)


def build_tier3_holders_window_config(
    dataset: str, *, work_dir: Union[Path, str], task_prefix: Optional[str] = None,
    remote_extractor: str = "jq_gapfill_tier3_holders.py", rolling_notebook: Optional[str] = None,
    protected_remote_names: FrozenSet[str] = frozenset(), **plan_kwargs: Any,
) -> Any:
    """Build a WindowConfig wired for jq_window_orchestrator.run_window."""
    if WindowConfig is None:
        raise RuntimeError("data_pipeline.extractors.jq_window_orchestrator is unavailable in standalone mode")
    meta = _get_meta(dataset)
    return WindowConfig(
        dataset=dataset, task_prefix=task_prefix or meta["task_prefix"], remote_extractor=remote_extractor,
        work_dir=Path(work_dir), chunks=plan_tier3_holders_chunks(dataset, **plan_kwargs),
        rolling_notebook=rolling_notebook, protected_remote_names=protected_remote_names,
        expected_columns=tuple(c for c, _ in meta["columns"]),
    )


def _default_jq_fetch_page(table_name: str, date_col: str, start_date: str, end_date: str, last_id: int, page_size: int) -> pd.DataFrame:
    from jqdata import finance, query  # type: ignore[import-not-found]
    model = getattr(finance, table_name)
    date_attr = getattr(model, date_col)
    res = finance.run_query(query(model).filter(date_attr >= start_date, date_attr <= end_date, model.id > last_id).order_by(model.id.asc()).limit(page_size))
    return res if isinstance(res, pd.DataFrame) else pd.DataFrame()


def _default_jq_fetch_null_pit_page(
    table_name: str, date_col: str, window_col: str, start_date: str, end_date: str, last_id: int, page_size: int
) -> pd.DataFrame:
    """Query rows with NULL pub_date attributed deterministically to the unique window containing window_col."""
    from jqdata import finance, query  # type: ignore[import-not-found]
    model = getattr(finance, table_name)
    date_attr, win_attr = getattr(model, date_col), getattr(model, window_col)
    res = finance.run_query(
        query(model).filter(date_attr.is_(None), win_attr >= start_date, win_attr <= end_date, model.id > last_id)
        .order_by(model.id.asc()).limit(page_size)
    )
    return res if isinstance(res, pd.DataFrame) else pd.DataFrame()


def _iter_window_pages(
    fetch_page: FetchPageFn, *, table_name: str, date_col: str, start_date: str, end_date: str, page_size: int
) -> Iterator[List[Dict[str, Any]]]:
    """Yield validated pages strictly within one time window starting at local last_id = 0."""
    last_id = 0
    while True:
        frame = fetch_page(table_name, date_col, start_date, end_date, last_id, page_size)
        if frame is None or len(frame) == 0:
            yield []
            break
        batch = frame.to_dict(orient="records")
        ids: List[int] = []
        for row in batch:
            rec_id = _parse_int(row.get("id") if "id" in row else row.get("source_record_id"))
            if rec_id is None:
                raise ValueError(f"Missing or non-integer pagination id in {table_name}")
            if rec_id <= last_id:
                raise RuntimeError(f"Cursor did not advance in {table_name}: id={rec_id} <= last_id={last_id}")
            ids.append(rec_id)
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"Duplicate pagination id in {table_name} page after last_id={last_id}")
        last_id = max(ids)
        yield batch
        if len(batch) < page_size:
            break


def _build_schema(meta: Mapping[str, Any]) -> pa.Schema:
    return pa.schema([pa.field(col, _ARROW_TYPES[dtype]) for col, dtype in meta["columns"]])


def _rows_to_table(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any], schema: pa.Schema) -> pa.Table:
    return pa.Table.from_arrays(
        [pa.array([r[col] for r in rows], type=_ARROW_TYPES[dtype]) for col, dtype in meta["columns"]],
        schema=schema,
    )


def _pick(row: Mapping[str, Any], *keys: str) -> Any:
    return next((row[k] for k in keys if k in row and not _is_missing(row[k])), None)


def _normalize_record(
    dataset: str, meta: Mapping[str, Any], row: Mapping[str, Any], *, source: str, data_version: str,
    holder_scope: Optional[str], master_index: Optional[Tuple[Dict[str, str], Dict[str, str]]], reasons: Dict[str, int],
) -> Optional[Dict[str, Any]]:
    aliases, pit_col = meta["aliases"], meta["pit_clock_column"]
    pit_dt = _parse_date(_pick(row, *aliases.get(pit_col, (pit_col,))))
    if pit_dt is None or pit_dt < MIN_VALID_DATE:
        reason = f"missing_{pit_col}" if pit_dt is None else f"sentinel_{pit_col}"
        reasons[reason] = reasons.get(reason, 0) + 1
        return None
    out: Dict[str, Any] = {pit_col: pit_dt, "source": source, "data_version": data_version}
    if holder_scope is not None:
        out["holder_scope"] = holder_scope
    if dataset == "corp.fund_holding_events":
        raw_sym = _parse_str(_pick(row, "symbol", "raw_symbol"), clean_int_float=True)
        if raw_sym is None:
            reasons["missing_required_key"] = reasons.get("missing_required_key", 0) + 1
            return None
        out["instrument_id"], out["raw_symbol"], out["is_a_share"] = _normalize_symbol_with_index(raw_sym, master_index)
    for col, dtype in meta["columns"]:
        if col in out:
            continue
        raw_val = _pick(row, *aliases.get(col, (col,)))
        out[col] = (
            _parse_date(raw_val) if dtype == "DATE" else _parse_int(raw_val) if dtype in ("BIGINT", "INTEGER")
            else _parse_float(raw_val) if dtype == "DOUBLE" else _parse_str(raw_val, clean_int_float=(col in _INT_STR_COLS))
        )
    if any(out.get(col) is None for col in (set(meta["primary_key"]) | set(meta["not_null_columns"]) | {pit_col})):
        reasons["missing_required_key"] = reasons.get("missing_required_key", 0) + 1
        return None
    return out


def _stream_chunk(
    config: Mapping[str, Any], *, on_page: Callable[[List[Dict[str, Any]]], None],
    fetch_page: Optional[FetchPageFn] = None, fetch_null_pit_page: Optional[FetchNullPitPageFn] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    dataset = str(config["dataset"]).strip()
    meta = _get_meta(dataset)
    start_dt, end_dt = _parse_date(config["start_date"]), _parse_date(config["end_date"])
    if start_dt is None or end_dt is None or start_dt > end_dt:
        raise ValueError(f"Invalid window bounds: start_date={config.get('start_date')!r}, end_date={config.get('end_date')!r}")
    page_size = _validate_page_size(config.get("page_size", DEFAULT_PAGE_SIZE))
    data_version, fetcher = str(config.get("data_version") or "v1"), (fetch_page or _default_jq_fetch_page)
    null_win_col: Optional[str] = meta["null_pit_window_col"]
    null_fetcher = fetch_null_pit_page if fetch_null_pit_page is not None else (_default_jq_fetch_null_pit_page if fetch_page is None and null_win_col is not None else None)
    master_index = _build_master_lookup(config["security_master_codes"]) if config.get("security_master_codes") is not None else None
    if meta["jq_scope_tables"] is not None:
        scopes: Tuple[str, ...] = (
            (str(config["holder_scope"]),) if config.get("holder_scope") is not None
            else tuple(str(s) for s in config["holder_scopes"]) if "holder_scopes" in config and config["holder_scopes"] is not None
            else ("total", "floating")
        )
        if not scopes or len(set(scopes)) != len(scopes) or any(s not in meta["jq_scope_tables"] for s in scopes):
            raise ValueError(f"Invalid or duplicate holder_scope(s): {scopes!r}")
        targets = [(meta["jq_scope_tables"][sc], sc) for sc in scopes]
    else:
        targets = [(meta["jq_table"], None)]
    quarantine_reasons: Dict[str, int] = {}
    total_rows, total_calls, total_raw = 0, 0, 0
    pit_col, pit_aliases = meta["pit_clock_column"], meta["aliases"].get(meta["pit_clock_column"], (meta["pit_clock_column"],))
    for table_name, scope in targets:
        source = str(config.get("source") or f"joinquant:finance.{table_name}")
        seen_null_ids: Set[int] = set()
        for batch in _iter_window_pages(
            fetcher, table_name=table_name, date_col=meta["jq_date_col"],
            start_date=start_dt.isoformat(), end_date=end_dt.isoformat(), page_size=page_size,
        ):
            total_calls += 1
            if not batch:
                continue
            total_raw += len(batch)
            page_rows: List[Dict[str, Any]] = []
            for row in batch:
                norm = _normalize_record(dataset, meta, row, source=source, data_version=data_version, holder_scope=scope, master_index=master_index, reasons=quarantine_reasons)
                if norm is not None:
                    page_rows.append(norm)
                elif _parse_date(_pick(row, *pit_aliases)) is None:
                    rid = _parse_int(row.get("id") if "id" in row else row.get("source_record_id"))
                    if rid is not None:
                        seen_null_ids.add(rid)
            if page_rows:
                total_rows += len(page_rows)
                on_page(page_rows)
        if null_fetcher is not None and null_win_col is not None:
            for q_batch in _iter_window_pages(
                lambda tbl, _dc, s, e, lid, ps: null_fetcher(tbl, meta["jq_date_col"], null_win_col, s, e, lid, ps),
                table_name=table_name, date_col=null_win_col, start_date=start_dt.isoformat(), end_date=end_dt.isoformat(), page_size=page_size,
            ):
                total_calls += 1
                if not q_batch:
                    continue
                total_raw += len(q_batch)
                for row in q_batch:
                    if _parse_date(_pick(row, *pit_aliases)) is not None:
                        raise RuntimeError(f"Non-null {pit_col} returned by NULL-PIT quarantine query for {table_name}")
                    rid = _parse_int(row.get("id") if "id" in row else row.get("source_record_id"))
                    if rid is not None and rid in seen_null_ids:
                        continue
                    if rid is not None:
                        seen_null_ids.add(rid)
                    quarantine_reasons[f"missing_{pit_col}"] = quarantine_reasons.get(f"missing_{pit_col}", 0) + 1
    return meta, {"rows": total_rows, "api_calls": total_calls, "api_raw_rows": total_raw, "quarantined_rows": int(sum(quarantine_reasons.values())), "quarantine_reasons": dict(sorted(quarantine_reasons.items()))}


def extract_chunk_rows(
    config: Mapping[str, Any], *, fetch_page: Optional[FetchPageFn] = None,
    fetch_null_pit_page: Optional[FetchNullPitPageFn] = None,
) -> Tuple[pa.Table, Dict[str, Any]]:
    """Extract and normalize one Tier 3B chunk strictly using window-local id cursor pagination."""
    out_rows: List[Dict[str, Any]] = []
    meta, stats = _stream_chunk(config, on_page=out_rows.extend, fetch_page=fetch_page, fetch_null_pit_page=fetch_null_pit_page)
    sort_order = tuple(dict.fromkeys((*meta["sort_keys"], *meta["primary_key"])))
    if out_rows:
        out_rows.sort(key=lambda r: tuple((r[k] is None, r[k]) for k in sort_order))
    return _rows_to_table(out_rows, meta, _build_schema(meta)), stats


def _assert_targets_absent(*paths: Path) -> None:
    """Fail closed if any target output artifact already exists (never overwrite pre-existing files)."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {path}")


def _publish_file_exclusive(src: Path, dst: Path, created: List[Path]) -> None:
    _assert_targets_absent(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(src), str(dst))
        created.append(dst)
        return
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {dst}") from exc
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1)):
            raise
    with src.open("rb") as src_h, dst.open("xb") as dst_h:
        created.append(dst)
        shutil.copyfileobj(src_h, dst_h, length=1024 * 1024)


def run_remote_extraction(
    config_path: Union[Path, str], *, parquet_path: Optional[Union[Path, str]] = None,
    result_path: Optional[Union[Path, str]] = None, fetch_page: Optional[FetchPageFn] = None,
    fetch_null_pit_page: Optional[FetchNullPitPageFn] = None,
) -> Dict[str, Any]:
    """Self-contained remote chunk extraction entrypoint streaming pages to Parquet and .result.json fail-closed."""
    cfg_path = Path(config_path)
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Chunk config JSON must be an object")
    meta = _get_meta(str(config["dataset"]).strip())
    schema = _build_schema(meta)
    stem = cfg_path.name[:-len(".config.json")] if cfg_path.name.endswith(".config.json") else cfg_path.stem
    pq_path = Path(parquet_path) if parquet_path is not None else cfg_path.with_name(f"{stem}.parquet")
    res_path = Path(result_path) if result_path is not None else cfg_path.with_name(f"{stem}.result.json")
    _assert_targets_absent(pq_path, res_path)
    stage_dir = Path(tempfile.mkdtemp(prefix="ak_t3_stage_"))
    stage_pq = stage_dir / f"{stem}.parquet"
    stage_res = stage_dir / f"{stem}.result.json"
    created: List[Path] = []
    committed = False
    try:
        writer = pq.ParquetWriter(str(stage_pq), schema)
        wrote_any = False
        try:
            def _write_page(page_rows: List[Dict[str, Any]]) -> None:
                nonlocal wrote_any
                writer.write_table(_rows_to_table(page_rows, meta, schema))
                wrote_any = True

            _, stats = _stream_chunk(config, on_page=_write_page, fetch_page=fetch_page, fetch_null_pit_page=fetch_null_pit_page)
            if not wrote_any:
                writer.write_table(_rows_to_table([], meta, schema))
        finally:
            writer.close()
        h = hashlib.sha256()
        with stage_pq.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(block)
        cfg_bytes = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        sidecar = {
            "chunk_id": str(config.get("chunk_id") or stem), "dataset": str(config["dataset"]),
            "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(), "sha256": h.hexdigest(),
            "rows": stats["rows"], "api_calls": stats["api_calls"], "api_raw_rows": stats["api_raw_rows"],
            "quarantined_rows": stats["quarantined_rows"], "quarantine_reasons": stats["quarantine_reasons"],
            "start_date": str(config["start_date"]), "end_date": str(config["end_date"]),
        }
        stage_res.write_text(json.dumps(sidecar, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        _assert_targets_absent(pq_path, res_path)
        _publish_file_exclusive(stage_pq, pq_path, created)
        _publish_file_exclusive(stage_res, res_path, created)
        committed = True
        return sidecar
    finally:
        if not committed:
            for partial in reversed(created):
                if partial.exists():
                    partial.unlink()
        shutil.rmtree(str(stage_dir), ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for isolated JoinQuant Research execution."""
    parser = argparse.ArgumentParser(description="Self-contained Tier 3B (corp holders/funds) JoinQuant extractor.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--parquet-out", default=None)
    parser.add_argument("--result-out", default=None)
    args = parser.parse_args(argv)
    print(json.dumps(run_remote_extraction(args.config, parquet_path=args.parquet_out, result_path=args.result_out), sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
