"""Declarative specs, chunk planner, and standalone JoinQuant extractor for Tier 3A corp tables."""
import argparse
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec
    from data_pipeline.loaders.cn_equity_gapfill_specs import DatasetTableSpec, register_table_spec
except ImportError:  # Standalone remote execution without repository on PYTHONPATH
    ChunkSpec = None  # type: ignore[assignment,misc]
    DatasetTableSpec = None  # type: ignore[assignment,misc]
    register_table_spec = None  # type: ignore[assignment]

DEFAULT_PAGE_SIZE = 5000
MAX_PAGE_SIZE = DEFAULT_PAGE_SIZE
DEFAULT_SOURCE = "jq_finance"
DEFAULT_DATA_VERSION = "v1"
DEFAULT_END_DATE = "2026-12-14"
MIN_VALID_PUB_DATE = date(1990, 1, 1)
SENTINEL_MAX_DATE = "1989-12-31"

DIVIDEND_STAGES: Tuple[Tuple[str, str, str], ...] = (
    ("board_plan", "board_plan_pub_date", "board_plan"),
    ("shareholders_plan", "shareholders_plan_pub_date", "shareholders_approved"),
    ("implementation", "implementation_pub_date", "implemented"),
    ("cancel", "bonus_cancel_pub_date", "cancelled"),
)
_DIVIDEND_EXTRA_KEYS: Dict[str, Tuple[str, ...]] = {
    "board_plan": ("board_plan_bonusnote",),
    "shareholders_plan": ("board_plan_bonusnote", "shareholders_plan_bonusnote"),
    "implementation": ("board_plan_bonusnote", "shareholders_plan_bonusnote", "implementation_bonusnote"),
    "cancel": ("board_plan_bonusnote", "shareholders_plan_bonusnote", "bonus_cancel_bonusnote"),
}
_PA_TYPES: Dict[str, pa.DataType] = {"VARCHAR": pa.string(), "BIGINT": pa.int64(), "DATE": pa.date32(), "DOUBLE": pa.float64()}
_ISO_DATE_PREFIX_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})(?:$|[ T])")
_PER10_RE = re.compile(r"(?:(?<![0-9])每\s*10\s*股|(?<![0-9])10\s*(?:股|(?=[派送转])))")
_CASH_RMB_RE = re.compile(r"派(?:发|息|现)?(?:现金(?:红利|股利)?)?(?:人民币)?\s*(\d+(?:\.\d+)?)\s*(?:元|人民币)")
_BONUS_SHARE_RE = re.compile(r"送(?:红股|股)?\s*(\d+(?:\.\d+)?)(?:\s*股)?")
_TRANSFER_SHARE_RE = re.compile(r"转(?:增)?(?:股)?\s*(\d+(?:\.\d+)?)(?:\s*股)?")
_ID_STR_COLS: FrozenSet[str] = frozenset({"change_reason_id", "limited_reason_id", "is_buy_back"})
_COL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "share_trade": ("share_trade_total", "share_trade"),
    "expected_unlock_date": ("expected_unlimited_date", "expected_unlock_date"),
    "expected_num": ("expected_unlimited_number", "expected_num"),
    "expected_ratio": ("expected_unlimited_ratio", "expected_ratio"),
    "actual_unlock_date": ("actual_unlimited_date", "day", "actual_unlock_date"),
    "actual_num": ("actual_unlimited_number", "actual_num"),
    "actual_ratio": ("actual_unlimited_ratio", "actual_ratio"),
    "actual_trade_num": ("actual_trade_number", "actual_trade_num"),
}
_STANDARD_SOURCES: Dict[str, Tuple[Tuple[str, Optional[str]], ...]] = {
    "corp.corporate_capital_change_events": (("STK_CAPITAL_CHANGE", None),),
    "corp.corporate_unlock_events": (("STK_LIMITED_SHARES_LIST", "list"), ("STK_LIMITED_SHARES_UNLIMIT", "unlimit")),
    "corp.corporate_pledge_events": (("STK_SHARES_PLEDGE", None),),
    "corp.corporate_freeze_events": (("STK_SHARES_FROZEN", None),),
}
_LINEAGE: Tuple[Tuple[str, str], ...] = (("source", "VARCHAR"), ("data_version", "VARCHAR"))
_PREFIX: Tuple[Tuple[str, str], ...] = (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"))

# Contract SSOT aligned with docs/CN_EQUITY_20Y_GAPFILL_CONTRACT.md §4.3 & §6.2.
_TABLE_DEFS: Dict[str, Dict[str, Any]] = {
    "corp.corporate_dividend_events": {
        "table": "corporate_dividend_events", "default_start": "2005-01-01", "window_years": 2,
        "primary_key": ("instrument_id", "source_record_id", "lifecycle_stage"),
        "not_null_columns": ("stage_progress", "source", "data_version"),
        "columns": (
            ("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("lifecycle_stage", "VARCHAR"),
            ("pub_date", "DATE"), ("report_date", "DATE"), ("bonus_type", "VARCHAR"), ("stage_progress", "VARCHAR"),
            ("cash_dividend_per_10", "DOUBLE"), ("bonus_share_per_10", "DOUBLE"), ("transfer_share_per_10", "DOUBLE"),
            ("bonus_amount_rmb", "DOUBLE"), ("board_plan_pub_date", "DATE"), ("shareholders_plan_pub_date", "DATE"),
            ("implementation_pub_date", "DATE"), ("bonus_cancel_pub_date", "DATE"), ("registration_date", "DATE"),
            ("ex_dividend_date", "DATE"), ("bonus_date", "DATE"), ("extra_json", "VARCHAR"), *_LINEAGE,
        ),
    },
    "corp.corporate_capital_change_events": {
        "table": "corporate_capital_change_events", "default_start": "2005-01-01", "window_years": 2,
        "primary_key": ("instrument_id", "source_record_id", "pub_date"), "not_null_columns": ("source", "data_version"),
        "columns": (
            *_PREFIX, ("change_date", "DATE"), ("change_reason_id", "VARCHAR"), ("change_reason", "VARCHAR"),
            ("share_total", "DOUBLE"), ("share_non_trade", "DOUBLE"), ("share_limited", "DOUBLE"),
            ("share_trade", "DOUBLE"), ("share_rmb", "DOUBLE"), ("share_b", "DOUBLE"),
            ("share_h", "DOUBLE"), ("share_management", "DOUBLE"), *_LINEAGE,
        ),
    },
    "corp.corporate_unlock_events": {
        "table": "corporate_unlock_events", "default_start": "2007-01-01", "window_years": 2,
        "primary_key": ("instrument_id", "source_record_id", "pub_date", "record_kind"), "not_null_columns": ("source", "data_version"),
        "columns": (
            *_PREFIX, ("record_kind", "VARCHAR"), ("shareholder_name", "VARCHAR"), ("expected_unlock_date", "DATE"),
            ("expected_num", "DOUBLE"), ("expected_ratio", "DOUBLE"), ("actual_unlock_date", "DATE"),
            ("actual_num", "DOUBLE"), ("actual_ratio", "DOUBLE"), ("actual_trade_num", "DOUBLE"),
            ("limited_reason_id", "VARCHAR"), ("limited_reason", "VARCHAR"), ("trade_condition", "VARCHAR"), *_LINEAGE,
        ),
    },
    "corp.corporate_pledge_events": {
        "table": "corporate_pledge_events", "default_start": "2005-01-01", "window_years": 2,
        "primary_key": ("instrument_id", "source_record_id", "pub_date"), "not_null_columns": ("source", "data_version"),
        "columns": (
            *_PREFIX, ("pledgor", "VARCHAR"), ("pledgee", "VARCHAR"), ("pledge_item", "VARCHAR"),
            ("pledge_nature", "VARCHAR"), ("pledge_number", "DOUBLE"), ("pledge_total_ratio", "DOUBLE"),
            ("start_date", "DATE"), ("end_date", "DATE"), ("unpledged_date", "DATE"),
            ("unpledged_number", "DOUBLE"), ("is_buy_back", "VARCHAR"), *_LINEAGE,
        ),
    },
    "corp.corporate_freeze_events": {
        "table": "corporate_freeze_events", "default_start": "2005-01-01", "window_years": 5,
        "primary_key": ("instrument_id", "source_record_id", "pub_date"), "not_null_columns": ("source", "data_version"),
        "columns": (
            *_PREFIX, ("frozen_person", "VARCHAR"), ("frozen_reason", "VARCHAR"), ("frozen_share_nature", "VARCHAR"),
            ("frozen_number", "DOUBLE"), ("frozen_total_ratio", "DOUBLE"), ("freeze_applicant", "VARCHAR"),
            ("freeze_executor", "VARCHAR"), ("start_date", "DATE"), ("end_date", "DATE"),
            ("unfrozen_date", "DATE"), ("unfrozen_number", "DOUBLE"), *_LINEAGE,
        ),
    },
}

TIER3_CORP_DATASETS: Tuple[str, ...] = tuple(_TABLE_DEFS)
TIER3_CORP_TABLE_SPECS: Tuple[Any, ...] = (
    tuple(
        DatasetTableSpec(
            dataset=ds, schema="corp", table=cfg["table"], columns=cfg["columns"],
            primary_key=cfg["primary_key"], sort_keys=("pub_date", "instrument_id"),
            pit_clock_column="pub_date", not_null_columns=cfg["not_null_columns"],
        )
        for ds, cfg in _TABLE_DEFS.items()
    )
    if DatasetTableSpec is not None
    else ()
)
QueryPageFn = Callable[[str, str, Optional[str], Optional[str], int, int], pd.DataFrame]


def register_tier3_corp_specs(*, overwrite: bool = False) -> Tuple[Any, ...]:
    """Register all 5 Tier 3A corp ``DatasetTableSpec`` definitions via ``register_table_spec``."""
    if register_table_spec is None or not TIER3_CORP_TABLE_SPECS:
        raise RuntimeError("register_tier3_corp_specs requires the repository data_pipeline package")
    return tuple(register_table_spec(spec, overwrite=overwrite) for spec in TIER3_CORP_TABLE_SPECS)


def _is_null(val: Any) -> bool:
    if val is None or val is pd.NaT:
        return True
    if isinstance(val, float):
        return math.isnan(val)
    if isinstance(val, (str, bytes, date, datetime, int, bool)):
        return False
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, bool) or hasattr(res, "item") else False
    except (TypeError, ValueError):
        return False


def _parse_date(val: Any) -> Optional[date]:
    if _is_null(val) or isinstance(val, bool):
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    text = str(val).strip()
    if not text or text.lower() in {"nan", "nat", "none", "null"}:
        return None
    iso_match = _ISO_DATE_PREFIX_RE.match(text)
    if iso_match is not None:
        try:
            return date(int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3)))
        except ValueError:
            pass
    try:
        ts = pd.Timestamp(text)
        return None if pd.isna(ts) else ts.date()
    except (ValueError, TypeError):
        return None


def _parse_pub_date(val: Any) -> Tuple[Optional[date], Optional[str]]:
    parsed = _parse_date(val)
    if parsed is None:
        return None, "missing_pub_date"
    return (None, "sentinel_pub_date") if parsed < MIN_VALID_PUB_DATE else (parsed, None)


def _parse_int(val: Any) -> Optional[int]:
    if _is_null(val) or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            val = text
    try:
        num = float(val)
        return int(num) if math.isfinite(num) and num.is_integer() else None
    except (TypeError, ValueError):
        return None


def _parse_float(val: Any) -> Optional[float]:
    if _is_null(val) or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _parse_str(val: Any, *, id_str: bool = False) -> Optional[str]:
    if _is_null(val) or (id_str and isinstance(val, bool)):
        return None
    if id_str and isinstance(val, (int, float)):
        return str(int(val)) if isinstance(val, int) or (math.isfinite(val) and val.is_integer()) else None
    return str(val).strip() or None


def _validate_page_size(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not (1 <= raw <= MAX_PAGE_SIZE):
        raise ValueError(f"page_size must be an integer in [1, {MAX_PAGE_SIZE}], got {raw!r}")
    return raw


def _resolve_dataset(dataset: Any) -> str:
    key = dataset.strip() if isinstance(dataset, str) else ""
    if key in _TABLE_DEFS:
        return key
    if f"corp.{key}" in _TABLE_DEFS:
        return f"corp.{key}"
    raise ValueError(f"Unsupported Tier 3A corp dataset: {dataset!r}")


def plan_tier3_corp_chunks(
    dataset: str, *, start_date: Optional[Union[str, date]] = None, end_date: Union[str, date] = DEFAULT_END_DATE,
    window_years: Optional[int] = None, page_size: int = DEFAULT_PAGE_SIZE,
    source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION,
) -> Tuple[Any, ...]:
    """Plan contiguous, PK-disjoint calendar-year extraction chunks for one Tier 3A corp table."""
    if ChunkSpec is None:
        raise RuntimeError("plan_tier3_corp_chunks requires the repository data_pipeline package")
    ds = _resolve_dataset(dataset)
    meta = _TABLE_DEFS[ds]
    raw_step = meta["window_years"] if window_years is None else window_years
    if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 1:
        raise ValueError(f"window_years must be a positive integer, got {raw_step!r}")
    valid_ps = _validate_page_size(page_size)
    start_d, end_d = _parse_date(meta["default_start"] if start_date is None else start_date), _parse_date(end_date)
    if start_d is None or end_d is None or start_d > end_d:
        raise ValueError(f"Invalid date range: start={start_date!r}, end={end_date!r}")
    step, expected_cols, chunks, cur = raw_step, tuple(c for c, _ in meta["columns"]), [], start_d
    while cur <= end_d:
        win_end = min(end_d, date(cur.year + step - 1, 12, 31))
        chunk_id = f"{cur:%Y%m%d}_{win_end:%Y%m%d}"
        cfg = {
            "dataset": ds, "chunk_id": chunk_id, "start_date": cur.isoformat(), "end_date": win_end.isoformat(),
            "page_size": valid_ps, "source": source, "data_version": data_version,
            "audit_invalid_pub_date": len(chunks) == 0,
        }
        chunks.append(ChunkSpec(chunk_id=chunk_id, config=cfg, expected_columns=expected_cols))
        cur = date(win_end.year + 1, 1, 1)
    return tuple(chunks)


def _default_jq_query_page(table_name: str, date_col: str, start_date: Optional[str], end_date: Optional[str], last_id: int, page_size: int) -> pd.DataFrame:
    from jqdata import finance, query as jq_query  # Imported lazily for offline unit testing

    valid_ps = _validate_page_size(page_size)
    model = getattr(finance, table_name)
    col = getattr(model, date_col)
    if start_date is None and end_date is None:
        q = jq_query(model).filter(col.is_(None), model.id > last_id)
    elif start_date is None:
        q = jq_query(model).filter(col <= end_date, model.id > last_id)
    else:
        q = jq_query(model).filter(col >= start_date, col <= end_date, model.id > last_id)
    df = finance.run_query(q.order_by(model.id.asc()).limit(valid_ps))
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


def _paginate_orm(query_page: QueryPageFn, table_name: str, date_col: str, start_s: Optional[str], end_s: Optional[str], page_size: int) -> Tuple[List[Dict[str, Any]], int, int]:
    valid_ps = _validate_page_size(page_size)
    rows: List[Dict[str, Any]] = []
    last_id, api_calls, api_raw_rows = -1, 0, 0
    while True:
        page = query_page(table_name, date_col, start_s, end_s, last_id, valid_ps)
        api_calls += 1
        if page is None or page.empty:
            break
        records = page.to_dict(orient="records")
        api_raw_rows += len(records)
        ids: List[int] = []
        for rec in records:
            rid = _parse_int(rec.get("id"))
            if rid is not None:
                ids.append(rid)
        max_id = max(ids) if ids else None
        if max_id is None or max_id <= last_id:
            raise ValueError(f"Invalid or non-advancing ORM id cursor in {table_name} (last_id={last_id})")
        rows.extend(records)
        last_id = max_id
        if len(records) < valid_ps:
            break
    return rows, api_calls, api_raw_rows


def _parse_bonusnote_ratios(note: Optional[str]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Extract verifiable per-10-share (cash_rmb, bonus_share, transfer_share) from a stage bonus note."""
    if not note:
        return None, None, None
    if "不分配" in note and "不转增" in note:
        return 0.0, 0.0, 0.0
    match = _PER10_RE.search(note)
    if match is None:
        return None, None, None
    body = note[match.end() :]
    m_cash = _CASH_RMB_RE.search(body)
    m_bonus = _BONUS_SHARE_RE.search(body)
    m_transfer = _TRANSFER_SHARE_RE.search(body)
    cash = _parse_float(m_cash.group(1)) if m_cash else None
    bonus = _parse_float(m_bonus.group(1)) if m_bonus else None
    transfer = _parse_float(m_transfer.group(1)) if m_transfer else None
    return cash, bonus, transfer


def _project_dividend_row(
    raw: Mapping[str, Any], *, stage: str, stage_progress: str, pub_date: date,
    inst: str, rec_id: int, source: str, data_version: str,
) -> Dict[str, Any]:
    bp_raw, sp_raw = _parse_date(raw.get("board_plan_pub_date")), _parse_date(raw.get("shareholders_plan_pub_date"))
    bp_ok = bp_raw if (bp_raw is not None and MIN_VALID_PUB_DATE <= bp_raw <= pub_date) else None
    sp_ok = sp_raw if (sp_raw is not None and MIN_VALID_PUB_DATE <= sp_raw <= pub_date) else None
    is_impl = stage == "implementation"
    note_visible = {"board_plan_bonusnote": stage == "board_plan" or bp_ok is not None, "shareholders_plan_bonusnote": stage == "shareholders_plan" or sp_ok is not None}
    extra: Dict[str, str] = {}
    for k in _DIVIDEND_EXTRA_KEYS[stage]:
        if note_visible.get(k, True):
            v = _parse_str(raw.get(k))
            if v is not None:
                extra[k] = v
    if is_impl:
        cash, bonus, transfer = _parse_float(raw.get("bonus_ratio_rmb")), _parse_float(raw.get("dividend_ratio")), _parse_float(raw.get("transfer_ratio"))
    elif stage == "board_plan":
        cash, bonus, transfer = _parse_bonusnote_ratios(_parse_str(raw.get("board_plan_bonusnote")))
    elif stage == "shareholders_plan":
        cash, bonus, transfer = _parse_bonusnote_ratios(_parse_str(raw.get("shareholders_plan_bonusnote")))
    else:
        cash = bonus = transfer = None
    return {
        "instrument_id": inst, "source_record_id": rec_id, "lifecycle_stage": stage, "pub_date": pub_date,
        "report_date": _parse_date(raw.get("report_date")), "bonus_type": _parse_str(raw.get("bonus_type")),
        "stage_progress": stage_progress,
        "cash_dividend_per_10": cash, "bonus_share_per_10": bonus, "transfer_share_per_10": transfer,
        "bonus_amount_rmb": _parse_float(raw.get("bonus_amount_rmb")) if is_impl else None,
        "board_plan_pub_date": pub_date if stage == "board_plan" else bp_ok,
        "shareholders_plan_pub_date": None if stage == "board_plan" else (pub_date if stage == "shareholders_plan" else sp_ok),
        "implementation_pub_date": pub_date if is_impl else None,
        "bonus_cancel_pub_date": pub_date if stage == "cancel" else None,
        "registration_date": _parse_date(raw.get("a_registration_date")) if is_impl else None,
        "ex_dividend_date": _parse_date(raw.get("a_xr_date")) if is_impl else None,
        "bonus_date": _parse_date(raw.get("a_bonus_date")) if is_impl else None,
        "extra_json": json.dumps(extra, ensure_ascii=False, sort_keys=True) if extra else None,
        "source": source, "data_version": data_version,
    }


def _map_standard_row(
    dataset: str, raw: Mapping[str, Any], *, inst: str, rec_id: int, pub_date: date,
    source: str, data_version: str, record_kind: Optional[str] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"instrument_id": inst, "source_record_id": rec_id, "pub_date": pub_date, "source": source, "data_version": data_version}
    if record_kind is not None:
        out["record_kind"] = record_kind
    for col, dtype in _TABLE_DEFS[dataset]["columns"]:
        if col in out:
            continue
        val = next((raw[k] for k in _COL_ALIASES.get(col, (col,)) if k in raw and not _is_null(raw[k])), None)
        out[col] = _parse_date(val) if dtype == "DATE" else _parse_float(val) if dtype == "DOUBLE" else _parse_int(val) if dtype == "BIGINT" else _parse_str(val, id_str=col in _ID_STR_COLS)
    return out


def extract_tier3_corp_table(config: Mapping[str, Any], *, query_page: Optional[QueryPageFn] = None) -> Tuple[pa.Table, Dict[str, Any]]:
    """Extract, stage-project, quarantine invalid PIT rows, and build a typed Arrow table."""
    ds = _resolve_dataset(config.get("dataset"))
    start_d, end_d = _parse_date(config.get("start_date")), _parse_date(config.get("end_date"))
    if start_d is None or end_d is None or start_d > end_d:
        raise ValueError(f"Invalid chunk date range in config: {config.get('start_date')!r}..{config.get('end_date')!r}")
    page_size = _validate_page_size(config.get("page_size", DEFAULT_PAGE_SIZE))
    start_s, end_s = start_d.isoformat(), end_d.isoformat()
    audit_invalid = bool(config.get("audit_invalid_pub_date", True))
    source, data_version = str(config.get("source") or DEFAULT_SOURCE), str(config.get("data_version") or DEFAULT_DATA_VERSION)
    fetcher, meta = query_page or _default_jq_query_page, _TABLE_DEFS[ds]
    pk_cols: Tuple[str, ...] = meta["primary_key"]
    dedup: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    api_calls = api_raw_rows = quarantined = 0
    quarantine_reasons: Dict[str, int] = {}
    quarantined_seen: Set[Tuple[str, str, int]] = set()

    def _record_quarantine(jq_table: str, date_col: str, rec_id: Optional[int], reason: str) -> None:
        nonlocal quarantined
        if rec_id is not None:
            q_key = (jq_table, date_col, rec_id)
            if q_key in quarantined_seen:
                return
            quarantined_seen.add(q_key)
        quarantined += 1
        quarantine_reasons[reason] = quarantine_reasons.get(reason, 0) + 1

    def _ingest(
        jq_table: str, raw_rows: Sequence[Mapping[str, Any]], date_col: str,
        *, div_stage: Optional[Tuple[str, str]] = None, record_kind: Optional[str] = None, audit_only: bool = False,
    ) -> None:
        for raw in raw_rows:
            rec_id = _parse_int(raw.get("id"))
            pub_d, q_reason = _parse_pub_date(raw.get(date_col))
            if pub_d is None:
                _record_quarantine(jq_table, date_col, rec_id, q_reason or "invalid_pub_date")
                continue
            if audit_only or not (start_d <= pub_d <= end_d):
                continue
            raw_code = _parse_str(raw.get("code"))
            inst = raw_code.upper() if raw_code else None
            if inst is None or rec_id is None:
                _record_quarantine(jq_table, date_col, rec_id, "invalid_key")
                continue
            mapped = (
                _project_dividend_row(raw, stage=div_stage[0], stage_progress=div_stage[1], pub_date=pub_d, inst=inst, rec_id=rec_id, source=source, data_version=data_version)
                if div_stage is not None
                else _map_standard_row(ds, raw, inst=inst, rec_id=rec_id, pub_date=pub_d, source=source, data_version=data_version, record_kind=record_kind)
            )
            dedup[tuple(mapped[c] for c in pk_cols)] = mapped

    if ds == "corp.corporate_dividend_events":
        for stage, date_col, progress in DIVIDEND_STAGES:
            raw_rows, calls, n_raw = _paginate_orm(fetcher, "STK_XR_XD", date_col, start_s, end_s, page_size)
            api_calls, api_raw_rows = api_calls + calls, api_raw_rows + n_raw
            _ingest("STK_XR_XD", raw_rows, date_col, div_stage=(stage, progress))
            if audit_invalid:
                sent_rows, s_calls, s_raw = _paginate_orm(fetcher, "STK_XR_XD", date_col, None, SENTINEL_MAX_DATE, page_size)
                api_calls, api_raw_rows = api_calls + s_calls, api_raw_rows + s_raw
                _ingest("STK_XR_XD", sent_rows, date_col, audit_only=True)
        if audit_invalid:
            null_rows, n_calls, n_raw = _paginate_orm(fetcher, "STK_XR_XD", "board_plan_pub_date", None, None, page_size)
            api_calls, api_raw_rows = api_calls + n_calls, api_raw_rows + n_raw
            for raw in null_rows:
                if all(_parse_date(raw.get(col)) is None for _, col, _ in DIVIDEND_STAGES):
                    _record_quarantine("STK_XR_XD", "all_stage_pub_dates", _parse_int(raw.get("id")), "missing_pub_date")
    else:
        for jq_table, kind in _STANDARD_SOURCES[ds]:
            raw_rows, calls, n_raw = _paginate_orm(fetcher, jq_table, "pub_date", start_s, end_s, page_size)
            api_calls, api_raw_rows = api_calls + calls, api_raw_rows + n_raw
            _ingest(jq_table, raw_rows, "pub_date", record_kind=kind)
            if audit_invalid:
                for a_start, a_end in ((None, None), (None, SENTINEL_MAX_DATE)):
                    bad_rows, a_calls, a_raw = _paginate_orm(fetcher, jq_table, "pub_date", a_start, a_end, page_size)
                    api_calls, api_raw_rows = api_calls + a_calls, api_raw_rows + a_raw
                    _ingest(jq_table, bad_rows, "pub_date", audit_only=True)

    columns: Tuple[Tuple[str, str], ...] = meta["columns"]
    sort_cols = tuple(dict.fromkeys(("pub_date", "instrument_id", *pk_cols)))
    ordered = sorted(dedup.values(), key=lambda r: tuple(r[c] for c in sort_cols))
    schema = pa.schema([pa.field(c, _PA_TYPES[t]) for c, t in columns])
    table = pa.Table.from_arrays([pa.array([row[c] for row in ordered], type=_PA_TYPES[t]) for c, t in columns], schema=schema)
    return table, {"dataset": ds, "rows": int(table.num_rows), "api_calls": api_calls, "api_raw_rows": api_raw_rows, "quarantined_rows": quarantined, "quarantine_reasons": quarantine_reasons}


def _assert_targets_absent(*paths: Path) -> None:
    """Fail closed if any target output artifact already exists (never overwrite pre-existing files)."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {path}")


def extract_chunk_to_files(
    config_path: Union[Path, str], *, output_parquet: Optional[Union[Path, str]] = None,
    output_result: Optional[Union[Path, str]] = None, query_page: Optional[QueryPageFn] = None,
) -> Dict[str, Any]:
    """Run one config-driven Tier 3A corp chunk and write Parquet + ``.result.json`` sidecar fail-closed."""
    cfg_path = Path(config_path)
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("chunk_id"), str) or not config["chunk_id"].strip():
        raise ValueError(f"Chunk config must be a JSON object with non-empty string 'chunk_id': {cfg_path}")
    chunk_id = config["chunk_id"].strip()
    stem = cfg_path.name[: -len(".config.json")] if cfg_path.name.endswith(".config.json") else f"{config.get('task_prefix') or ''}{chunk_id}"
    pq_path = Path(output_parquet) if output_parquet is not None else cfg_path.parent / f"{stem}.parquet"
    res_path = Path(output_result) if output_result is not None else cfg_path.parent / f"{stem}.result.json"
    _assert_targets_absent(pq_path, res_path)
    table, stats = extract_tier3_corp_table(config, query_page=query_page)
    _assert_targets_absent(pq_path, res_path)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    pq_bytes = sink.getvalue().to_pybytes()
    cfg_sha256 = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    sidecar: Dict[str, Any] = {"chunk_id": chunk_id, "config_sha256": cfg_sha256, "sha256": hashlib.sha256(pq_bytes).hexdigest(), **stats}
    sidecar_text = json.dumps(sidecar, ensure_ascii=False, sort_keys=True)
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
    """Standalone remote CLI entry point for JoinQuant Research single-kernel extraction."""
    parser = argparse.ArgumentParser(description="Standalone JoinQuant Tier 3A corp action chunk extractor.")
    parser.add_argument("--config", required=True, type=Path, help="Path to chunk .config.json file.")
    parser.add_argument("--output-parquet", type=Path, default=None, help="Optional output Parquet path.")
    parser.add_argument("--output-result", type=Path, default=None, help="Optional output .result.json path.")
    args = parser.parse_args(argv)
    print(json.dumps(extract_chunk_to_files(args.config, output_parquet=args.output_parquet, output_result=args.output_result), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
