"""Tier 4 native (alt schema, 6 non-macro tables) gapfill specs, chunk planner, and standalone JoinQuant extractor."""

import argparse, calendar, errno, hashlib, importlib, json, os, re, shutil, tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

try:
    from typing import Protocol  # type: ignore[attr-defined]
except ImportError:  # Python < 3.8 standalone JoinQuant runtime
    Protocol = object  # type: ignore[assignment,misc]

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig
    from data_pipeline.loaders.cn_equity_gapfill_specs import DatasetTableSpec, register_table_spec
except ImportError:  # Standalone JoinQuant Research runtime without repo package.
    ChunkSpec = WindowConfig = DatasetTableSpec = register_table_spec = None  # type: ignore[assignment]

SENTINEL_MIN_PUB_DATE = date(1990, 1, 1)
MAX_ORM_PAGE_SIZE = DEFAULT_PAGE_SIZE = 5000
DEFAULT_SOURCE, DEFAULT_DATA_VERSION = "jq_native", "cn_equity_20y_gapfill_v1"
REMOTE_EXTRACTOR_NAME = "jq_gapfill_tier4.py"
ALLOWED_OPTION_EXCHANGES: Tuple[str, ...] = ("XSHG", "XSHE", "CCFX")
INDEX_FUTURES_ROOTS: Tuple[str, ...] = ("IF", "IH", "IC", "IM")
INDEX_FUTURES_START: Dict[str, date] = {"IF": date(2010, 4, 16), "IH": date(2015, 4, 16), "IC": date(2015, 4, 16), "IM": date(2022, 7, 22)}
_FUTURES_CODE_RE = re.compile(r"^([A-Z]+)(\d+)\.([A-Z]+)$")
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_ARROW_TYPES: Dict[str, pa.DataType] = {
    "VARCHAR": pa.string(), "BIGINT": pa.int64(), "INTEGER": pa.int32(),
    "DOUBLE": pa.float64(), "BOOLEAN": pa.bool_(), "DATE": pa.date32(),
}
_PUB_DATE_CHECKS: Tuple[str, ...] = ("pub_date >= DATE '1990-01-01'",)


def _spec_def(table: str, columns: Tuple[Tuple[str, str], ...], pk: Tuple[str, ...], sort: Tuple[str, ...], pit: Optional[str], nn: Tuple[str, ...], checks: Tuple[str, ...] = ()) -> Dict[str, Any]:
    return {"dataset": f"alt.{table}", "schema": "alt", "table": table, "columns": columns, "primary_key": pk, "sort_keys": sort, "pit_clock_column": pit, "not_null_columns": nn, "check_constraints": checks}


_TIER4_SPEC_DEFS: Tuple[Dict[str, Any], ...] = (
    _spec_def("event_earnings_forecast", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("report_date", "DATE"), ("report_type_id", "INTEGER"), ("report_type", "VARCHAR"), ("forecast_type_id", "INTEGER"), ("forecast_type", "VARCHAR"), ("profit_min", "DOUBLE"), ("profit_max", "DOUBLE"), ("profit_last", "DOUBLE"), ("change_min", "DOUBLE"), ("change_max", "DOUBLE"), ("content", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("event_audit_opinion", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("report_date", "DATE"), ("report_type", "INTEGER"), ("opinion_type_id", "INTEGER"), ("opinion_type", "VARCHAR"), ("accounting_firm", "VARCHAR"), ("accountant", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("event_management_appointment", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("person_id", "VARCHAR"), ("person_name", "VARCHAR"), ("title_class_id", "VARCHAR"), ("title_class", "VARCHAR"), ("title", "VARCHAR"), ("start_date", "DATE"), ("leave_date", "DATE"), ("leave_reason", "VARCHAR"), ("on_job", "VARCHAR"), ("extra_json", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("event_employee_info", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("end_date", "DATE"), ("employee", "DOUBLE"), ("retirement", "DOUBLE"), ("graduate_rate", "DOUBLE"), ("college_rate", "DOUBLE"), ("middle_rate", "DOUBLE"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("derivatives_index_futures_1d", (("contract_id", "VARCHAR"), ("trade_date", "DATE"), ("product_root", "VARCHAR"), ("exchange_code", "VARCHAR"), ("is_continuous", "BOOLEAN"), ("open", "DOUBLE"), ("high", "DOUBLE"), ("low", "DOUBLE"), ("close", "DOUBLE"), ("volume", "DOUBLE"), ("money", "DOUBLE"), ("open_interest", "DOUBLE"), ("list_date", "DATE"), ("expire_date", "DATE"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("contract_id", "trade_date"), ("trade_date", "contract_id"), None, ("product_root", "exchange_code", "is_continuous", "source", "data_version")),
    _spec_def("derivatives_option_daily_1d", (("contract_id", "VARCHAR"), ("trade_date", "DATE"), ("exchange_code", "VARCHAR"), ("underlying_symbol", "VARCHAR"), ("contract_type", "VARCHAR"), ("exercise_price", "DOUBLE"), ("contract_unit", "DOUBLE"), ("list_date", "DATE"), ("expire_date", "DATE"), ("pre_settle", "DOUBLE"), ("pre_close", "DOUBLE"), ("open", "DOUBLE"), ("high", "DOUBLE"), ("low", "DOUBLE"), ("close", "DOUBLE"), ("settle_price", "DOUBLE"), ("volume", "DOUBLE"), ("money", "DOUBLE"), ("open_interest", "DOUBLE"), ("is_adjust", "INTEGER"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("contract_id", "trade_date"), ("trade_date", "contract_id"), None, ("exchange_code", "source", "data_version")),
)
_SPEC_DEF_BY_DATASET: Dict[str, Dict[str, Any]] = {d["dataset"]: d for d in _TIER4_SPEC_DEFS}

if DatasetTableSpec is not None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _CheckedDatasetTableSpec(DatasetTableSpec):
        """``DatasetTableSpec`` extension enforcing DuckDB table-level ``CHECK`` invariants on load."""

        check_constraints: Tuple[str, ...] = ()

        def create_table_sql(self, *, table_override: Optional[str] = None) -> str:
            sql = super().create_table_sql(table_override=table_override)
            return sql if not self.check_constraints else f"{sql[:-1]}, {', '.join(f'CHECK ({e})' for e in self.check_constraints)})"

    TIER4_TABLE_SPECS: Tuple[Any, ...] = tuple(
        _CheckedDatasetTableSpec(**d) if d["check_constraints"] else DatasetTableSpec(**{k: v for k, v in d.items() if k != "check_constraints"})
        for d in _TIER4_SPEC_DEFS
    )
else:
    TIER4_TABLE_SPECS = ()

_TASK_PREFIXES: Dict[str, str] = {
    "alt.event_earnings_forecast": "ak_t4_ef_", "alt.event_audit_opinion": "ak_t4_ao_",
    "alt.event_management_appointment": "ak_t4_ma_", "alt.event_employee_info": "ak_t4_ei_",
    "alt.derivatives_index_futures_1d": "ak_t4_fut_", "alt.derivatives_option_daily_1d": "ak_t4_opt_",
}
_STK_MAPS: Dict[str, Tuple[str, Tuple[Tuple[str, str, str], ...], bool]] = {
    "alt.event_earnings_forecast": ("STK_FIN_FORCAST", (("report_date", "end_date", "date"), ("report_type_id", "report_type_id", "int"), ("report_type", "report_type", "str"), ("forecast_type_id", "type_id", "int"), ("forecast_type", "type", "str"), ("profit_min", "profit_min", "float"), ("profit_max", "profit_max", "float"), ("profit_last", "profit_last", "float"), ("change_min", "profit_ratio_min", "float"), ("change_max", "profit_ratio_max", "float"), ("content", "content", "str")), False),
    "alt.event_audit_opinion": ("STK_AUDIT_OPINION", (("report_date", "end_date", "date"), ("report_type", "report_type", "int"), ("opinion_type_id", "opinion_type_id", "int"), ("opinion_type", "opinion_type", "str"), ("accounting_firm", "accounting_firm", "str"), ("accountant", "accountant", "str")), False),
    "alt.event_management_appointment": ("STK_MANAGEMENT_INFO", (("person_id", "person_id", "str"), ("person_name", "name", "str"), ("title_class_id", "title_class_id", "str"), ("title_class", "title_class", "str"), ("title", "title", "str"), ("start_date", "start_date", "date"), ("leave_date", "leave_date", "date"), ("leave_reason", "leave_reason", "str"), ("on_job", "on_job", "str")), True),
    "alt.event_employee_info": ("STK_EMPLOYEE_INFO", (("end_date", "end_date", "date"), ("employee", "employee", "float"), ("retirement", "retirement", "float"), ("graduate_rate", "graduate_rate", "float"), ("college_rate", "college_rate", "float"), ("middle_rate", "middle_rate", "float")), False),
}


def register_tier4_specs(*, overwrite: bool = False) -> Tuple[Any, ...]:
    """Register the 6 converged Tier 4 native ``alt.*`` specs into the shared gapfill registry."""
    if register_table_spec is None:
        raise RuntimeError("cn_equity_gapfill_specs is unavailable in standalone mode")
    return tuple(register_table_spec(spec, overwrite=overwrite) for spec in TIER4_TABLE_SPECS)


class JqTier4Backend(Protocol):
    def query_orm(self, namespace: str, table_name: str, *, date_col: Optional[str], start_date: Optional[str], end_date: Optional[str], last_id: int, page_size: int, in_filters: Optional[Mapping[str, Tuple[Any, ...]]] = None, invalid_pub_date_lt: Optional[str] = None) -> pd.DataFrame: ...
    def get_all_securities(self, types: Sequence[str], date: Optional[str] = None) -> pd.DataFrame: ...
    def get_price(self, security: Sequence[str], *, start_date: str, end_date: str, frequency: str, fields: Sequence[str], fq: Optional[str] = None, panel: bool = False) -> pd.DataFrame: ...


def _resolve_jq_attr(name: str) -> Any:
    loaded = False
    for mod_name in ("jqdata", "jqdata.apis"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        loaded = True
        try:
            return getattr(mod, name)
        except AttributeError:
            pass
    if not loaded:
        raise ImportError(f"Unable to import 'jqdata' or 'jqdata.apis' for {name!r}")
    raise AttributeError(f"module 'jqdata' (and 'jqdata.apis') has no attribute {name!r}")


class _LiveJqBackend:
    """Lazy JoinQuant Research runtime adapter (imported only during live remote execution)."""

    def query_orm(self, namespace: str, table_name: str, *, date_col: Optional[str], start_date: Optional[str], end_date: Optional[str], last_id: int, page_size: int, in_filters: Optional[Mapping[str, Tuple[Any, ...]]] = None, invalid_pub_date_lt: Optional[str] = None) -> pd.DataFrame:
        import jqdata  # type: ignore[import-not-found]
        ns = getattr(jqdata, namespace)
        model = getattr(ns, table_name)
        q = jqdata.query(model)
        if invalid_pub_date_lt is not None:
            q = q.filter(model.pub_date.is_(None) | (model.pub_date < invalid_pub_date_lt))
        elif date_col and start_date and end_date:
            col = getattr(model, date_col)
            q = q.filter(col >= start_date, col <= end_date)
        for field_name, allowed in (in_filters or {}).items():
            q = q.filter(getattr(model, field_name).in_(list(allowed)))
        return ns.run_query(q.filter(model.id > last_id).order_by(model.id.asc()).limit(page_size))

    def get_all_securities(self, types: Sequence[str], date: Optional[str] = None) -> pd.DataFrame:
        return _resolve_jq_attr("get_all_securities")(types=list(types), date=date)

    def get_price(self, security: Sequence[str], *, start_date: str, end_date: str, frequency: str, fields: Sequence[str], fq: Optional[str] = None, panel: bool = False) -> pd.DataFrame:
        return _resolve_jq_attr("get_price")(list(security), start_date=start_date, end_date=end_date, frequency=frequency, fields=list(fields), fq=fq, panel=panel)


class _Stats:
    __slots__ = ("api_calls", "api_raw_rows", "quarantined_rows")

    def __init__(self, api_calls: int = 0, api_raw_rows: int = 0, quarantined_rows: int = 0) -> None:
        self.api_calls = api_calls
        self.api_raw_rows = api_raw_rows
        self.quarantined_rows = quarantined_rows


def _is_null(val: Any) -> bool:
    return val is None or (not isinstance(val, (list, dict, tuple)) and bool(pd.isna(val)))


def _effective_page_size(page_size: int) -> int:
    if isinstance(page_size, bool) or int(page_size) < 1:
        raise ValueError(f"page_size must be a positive integer: {page_size!r}")
    return min(int(page_size), MAX_ORM_PAGE_SIZE)


def _parse_iso_date(text: str) -> date:
    if _ISO_DATE_RE.fullmatch(text) is None:
        raise ValueError(f"Invalid ISO date string: {text!r}")
    return date(int(text[:4]), int(text[5:7]), int(text[8:10]))


def _parse_date(val: Any) -> Optional[date]:
    if _is_null(val):
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if not s:
        return None
    try:
        return pd.Timestamp(s).date()
    except (ValueError, TypeError):
        return None


def _parse_str(val: Any) -> Optional[str]:
    return None if _is_null(val) else (str(int(val)) if isinstance(val, float) and val.is_integer() else (str(val).strip() or None))


def _parse_int(val: Any) -> Optional[int]:
    if _is_null(val) or isinstance(val, bool):
        return None
    try:
        return int(float(val)) if isinstance(val, str) else int(val)
    except (ValueError, TypeError):
        return None


def _parse_float(val: Any) -> Optional[float]:
    if _is_null(val) or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return None if pd.isna(f) else f
    except (ValueError, TypeError):
        return None


_PARSERS = {"date": _parse_date, "str": _parse_str, "int": _parse_int, "float": _parse_float}


def _json_extras(row: Mapping[str, Any], excluded: FrozenSet[str]) -> Optional[str]:
    extras = {str(k): (v.isoformat() if isinstance(v, (date, datetime)) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items() if k not in excluded and not _is_null(v)}
    return json.dumps(extras, sort_keys=True, ensure_ascii=False) if extras else None


def _pick_float(row: Mapping[str, Any], candidates: Sequence[str]) -> Optional[float]:
    for col in candidates:
        if col in row:
            val = _parse_float(row[col])
            if val is not None:
                return val
    return None


def _paginate_orm(backend: JqTier4Backend, stats: _Stats, namespace: str, table_name: str, *, date_col: Optional[str], start_date: Optional[str], end_date: Optional[str], page_size: int = DEFAULT_PAGE_SIZE, in_filters: Optional[Mapping[str, Tuple[Any, ...]]] = None, invalid_pub_date_lt: Optional[str] = None) -> pd.DataFrame:
    """Window-local pagination resetting ``last_id = 0`` and clamping ``page_size <= 5000``."""
    eff_size, pages, last_id = _effective_page_size(page_size), [], 0
    while True:
        page = backend.query_orm(namespace, table_name, date_col=date_col, start_date=start_date, end_date=end_date, last_id=last_id, page_size=eff_size, in_filters=in_filters, invalid_pub_date_lt=invalid_pub_date_lt)
        stats.api_calls += 1
        if page is None or page.empty:
            break
        stats.api_raw_rows += len(page)
        pages.append(page)
        if "id" not in page.columns:
            break
        max_id = _parse_int(page["id"].max())
        if max_id is None or max_id <= last_id:
            raise ValueError(f"Non-advancing ORM id cursor on {namespace}.{table_name}: last_id={last_id}, max_id={max_id}")
        last_id = max_id
        if len(page) < eff_size:
            break
    return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()


def _extract_stk_event(dataset: str, backend: JqTier4Backend, cfg: Mapping[str, Any], stats: _Stats) -> List[Dict[str, Any]]:
    jq_tbl, col_map, keep_extras = _STK_MAPS[dataset]
    page_size = int(cfg.get("page_size", DEFAULT_PAGE_SIZE))
    raw = _paginate_orm(backend, stats, "finance", jq_tbl, date_col="pub_date", start_date=str(cfg["start_date"]), end_date=str(cfg["end_date"]), page_size=page_size)
    src, ver = str(cfg.get("source", DEFAULT_SOURCE)), str(cfg.get("data_version", DEFAULT_DATA_VERSION))
    excluded, out, quarantined_ids = frozenset({"code", "id", "pub_date", *(s for _, s, _ in col_map)}), [], set()
    for row in raw.to_dict("records"):
        inst, rid, pub = _parse_str(row.get("code")), _parse_int(row.get("id")), _parse_date(row.get("pub_date"))
        if inst is None or rid is None or pub is None or pub < SENTINEL_MIN_PUB_DATE:
            stats.quarantined_rows += 1
            if rid is not None: quarantined_ids.add(rid)
            continue
        rec: Dict[str, Any] = {"instrument_id": inst, "source_record_id": rid, "pub_date": pub, "source": src, "data_version": ver, **{dst: _PARSERS[kind](row.get(src_col)) for dst, src_col, kind in col_map}}
        if keep_extras:
            rec["extra_json"] = _json_extras(row, excluded)
        out.append(rec)
    if bool(cfg.get("audit_invalid_pub_dates", dataset == "alt.event_employee_info")):
        bad = _paginate_orm(backend, stats, "finance", jq_tbl, date_col=None, start_date=None, end_date=None, page_size=page_size, invalid_pub_date_lt=SENTINEL_MIN_PUB_DATE.isoformat())
        for row in bad.to_dict("records"):
            rid, pub = _parse_int(row.get("id")), _parse_date(row.get("pub_date"))
            if (pub is None or pub < SENTINEL_MIN_PUB_DATE) and (rid is None or rid not in quarantined_ids):
                stats.quarantined_rows += 1
                if rid is not None: quarantined_ids.add(rid)
    return out


def _futures_date_index(index: pd.Index) -> bool:
    if isinstance(index, pd.DatetimeIndex):
        return True
    if isinstance(index, (pd.RangeIndex, pd.MultiIndex)):
        return False
    # Timestamp alone fills missing months and days, so require a complete date first.
    found = False
    for value in index:
        if _is_null(value):
            continue
        if not isinstance(value, date):
            if not (isinstance(value, str) or pd.api.types.is_integer(value)):
                return False
            if not re.fullmatch(r"\d{8}|\d{4}([./-])\d{1,2}\1\d{1,2}(?:[ T].+)?", str(value).strip()):
                return False
            if _parse_date(value) is None:
                return False
        found = True
    return found


def _extract_index_futures(backend: JqTier4Backend, cfg: Mapping[str, Any], stats: _Stats) -> List[Dict[str, Any]]:
    start_d, end_d = _parse_iso_date(str(cfg["start_date"])), _parse_iso_date(str(cfg["end_date"]))
    roots = {str(cfg["product_root"]).upper()} if cfg.get("product_root") else set(cfg.get("product_roots") or INDEX_FUTURES_ROOTS)
    src, ver = str(cfg.get("source", DEFAULT_SOURCE)), str(cfg.get("data_version", DEFAULT_DATA_VERSION))
    sec_df = backend.get_all_securities(["futures"], date=None)
    stats.api_calls, stats.api_raw_rows = stats.api_calls + 1, stats.api_raw_rows + (0 if sec_df is None else len(sec_df))
    meta: Dict[str, Tuple[str, str, bool, Optional[date], Optional[date]]] = {}
    if sec_df is not None and not sec_df.empty:
        frame = sec_df.reset_index().rename(columns={sec_df.index.name or "index": "code"}) if "code" not in sec_df.columns else sec_df
        for r in frame.to_dict("records"):
            cid = _parse_str(r.get("code"))
            m = _FUTURES_CODE_RE.match(cid) if cid else None
            if m is None or m.group(3) != "CCFX" or m.group(1) not in roots:
                continue
            ld, ed = _parse_date(r.get("start_date")), _parse_date(r.get("end_date"))
            ed = None if ed is not None and ed >= date(2100, 1, 1) else ed
            if not ((ld is not None and ld > end_d) or (ed is not None and ed < start_d)):
                meta[cid] = (m.group(1), m.group(3), m.group(2) in {"8888", "9999"}, ld, ed)
    if not meta: return []
    contracts, fields = sorted(meta), ("open", "high", "low", "close", "volume", "money", "open_interest")
    px = backend.get_price(contracts, start_date=start_d.isoformat(), end_date=end_d.isoformat(), frequency="daily", fields=fields, fq=None, panel=False)
    stats.api_calls += 1
    if px is None or px.empty: return []
    stats.api_raw_rows += len(px)
    time_col = next((c for c in ("time", "date", "trade_date") if c in px.columns), None)
    if time_col is None:
        if not _futures_date_index(px.index):
            raise ValueError(
                f"Index futures price frame missing date column or date index "
                f"(columns={list(px.columns)!r}, index={type(px.index).__name__})"
            )
        time_col = "time"
        px = px.assign(time=px.index)
    if "code" not in px.columns and len(contracts) == 1:
        px = px.copy()
        px["code"] = contracts[0]
    out: List[Dict[str, Any]] = []
    for r in px.to_dict("records"):
        cid, td = _parse_str(r.get("code")), _parse_date(r.get(time_col))
        if cid not in meta or td is None or td < start_d or td > end_d:
            continue
        root, exch, is_cont, ld, ed = meta[cid]
        if (ld is not None and td < ld) or (ed is not None and td > ed):
            continue
        vals = {f: _parse_float(r.get(f)) for f in fields}
        if all(vals[k] is None for k in ("open", "high", "low", "close")):
            continue
        out.append({"contract_id": cid, "trade_date": td, "product_root": root, "exchange_code": exch, "is_continuous": is_cont, **vals, "list_date": ld, "expire_date": ed, "source": src, "data_version": ver})
    return out


def _extract_option_daily(backend: JqTier4Backend, cfg: Mapping[str, Any], stats: _Stats) -> List[Dict[str, Any]]:
    start_s, end_s, page_size = str(cfg["start_date"]), str(cfg["end_date"]), int(cfg.get("page_size", DEFAULT_PAGE_SIZE))
    src, ver, allowed_set = str(cfg.get("source", DEFAULT_SOURCE)), str(cfg.get("data_version", DEFAULT_DATA_VERSION)), set(ALLOWED_OPTION_EXCHANGES)
    px_df = _paginate_orm(backend, stats, "opt", "OPT_DAILY_PRICE", date_col="date", start_date=start_s, end_date=end_s, page_size=page_size, in_filters={"exchange_code": ALLOWED_OPTION_EXCHANGES})
    if px_df.empty: return []
    info_df = _paginate_orm(backend, stats, "opt", "OPT_CONTRACT_INFO", date_col=None, start_date=None, end_date=None, page_size=page_size, in_filters={"exchange_code": ALLOWED_OPTION_EXCHANGES})
    info_by_code: Dict[str, Dict[str, Any]] = {}
    for r in info_df.to_dict("records"):
        code = _parse_str(r.get("code"))
        if code and _parse_str(r.get("exchange_code")) in allowed_set:
            info_by_code[code] = r
    out: List[Dict[str, Any]] = []
    for r in px_df.to_dict("records"):
        cid, td, exch = _parse_str(r.get("code")), _parse_date(r.get("date")), _parse_str(r.get("exchange_code"))
        if cid is None or td is None or exch not in allowed_set: continue
        meta = info_by_code.get(cid, {})
        is_adj = _parse_int(meta.get("is_adjust"))
        out.append({"contract_id": cid, "trade_date": td, "exchange_code": exch, "underlying_symbol": _parse_str(meta.get("underlying_symbol")), "contract_type": _parse_str(meta.get("contract_type")), "exercise_price": _parse_float(meta.get("exercise_price")), "contract_unit": _parse_float(meta.get("contract_unit")), "list_date": _parse_date(meta.get("list_date")), "expire_date": _parse_date(meta.get("expire_date")), "pre_settle": _parse_float(r.get("pre_settle")), "pre_close": _parse_float(r.get("pre_close")), "open": _parse_float(r.get("open")), "high": _parse_float(r.get("high")), "low": _parse_float(r.get("low")), "close": _parse_float(r.get("close")), "settle_price": _parse_float(r.get("settle_price")), "volume": _parse_float(r.get("volume")), "money": _parse_float(r.get("money")), "open_interest": _pick_float(r, ("position", "open_interest")), "is_adjust": is_adj if is_adj is not None else _parse_int(r.get("is_adjust")), "source": src, "data_version": ver})
    return out


def _rows_to_arrow_table(dataset: str, rows: List[Dict[str, Any]]) -> pa.Table:
    spec_def = _SPEC_DEF_BY_DATASET[dataset]
    pk_cols, sort_cols = spec_def["primary_key"], spec_def["sort_keys"]
    nn_cols, seen_pk = tuple(dict.fromkeys((*pk_cols, *spec_def["not_null_columns"]))), set()
    for row in rows:
        bad = [c for c in nn_cols if row.get(c) is None]
        if bad:
            raise ValueError(f"NULL mandatory columns {bad} in {dataset}")
        pk = tuple(row[c] for c in pk_cols)
        if pk in seen_pk:
            raise ValueError(f"Duplicate primary key in {dataset}: {pk!r}")
        seen_pk.add(pk)
    order_cols = tuple(dict.fromkeys((*sort_cols, *pk_cols)))
    rows_sorted = sorted(rows, key=lambda r: tuple(r[c] for c in order_cols))
    schema = pa.schema([pa.field(col, _ARROW_TYPES[dtype]) for col, dtype in spec_def["columns"]])
    return pa.Table.from_arrays([pa.array([r.get(col) for r in rows_sorted], type=_ARROW_TYPES[dtype]) for col, dtype in spec_def["columns"]], schema=schema)


def extract_chunk(cfg: Mapping[str, Any], *, backend: Optional[JqTier4Backend] = None) -> Tuple[pa.Table, Dict[str, Any]]:
    """Extract, normalize, and PIT-validate one Tier 4 chunk into a typed Arrow table + audit counters."""
    dataset = str(cfg["dataset"])
    if dataset not in _SPEC_DEF_BY_DATASET:
        raise ValueError(f"Unsupported Tier 4 dataset: {dataset!r}")
    client, stats = backend or _LiveJqBackend(), _Stats()
    if dataset == "alt.derivatives_index_futures_1d": rows = _extract_index_futures(client, cfg, stats)
    elif dataset == "alt.derivatives_option_daily_1d": rows = _extract_option_daily(client, cfg, stats)
    else: rows = _extract_stk_event(dataset, client, cfg, stats)
    table = _rows_to_arrow_table(dataset, rows)
    return table, {"rows": int(table.num_rows), "api_calls": stats.api_calls, "api_raw_rows": stats.api_raw_rows, "quarantined_rows": stats.quarantined_rows}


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


def run_remote_chunk(config_path: Union[Path, str], *, backend: Optional[JqTier4Backend] = None) -> Dict[str, Any]:
    """Self-contained JoinQuant remote entry point: write Parquet + ``.result.json`` sidecar fail-closed."""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    chunk_id, task_prefix = str(cfg["chunk_id"]), str(cfg.get("task_prefix", ""))
    canonical_cfg = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_dir = Path(cfg["output_dir"]) if cfg.get("output_dir") else cfg_path.parent
    pq_path, res_path = out_dir / f"{task_prefix}{chunk_id}.parquet", out_dir / f"{task_prefix}{chunk_id}.result.json"
    _assert_targets_absent(pq_path, res_path)
    table, meta = extract_chunk(cfg, backend=backend)
    _assert_targets_absent(pq_path, res_path)
    stage_dir = Path(tempfile.mkdtemp(prefix="ak_t4_stage_"))
    stage_pq, stage_res = stage_dir / pq_path.name, stage_dir / res_path.name
    created: List[Path] = []
    committed = False
    try:
        pq.write_table(table, str(stage_pq))
        sidecar = {"dataset": str(cfg["dataset"]), "chunk_id": chunk_id, "config_sha256": hashlib.sha256(canonical_cfg).hexdigest(), "sha256": hashlib.sha256(stage_pq.read_bytes()).hexdigest(), "parquet_file": pq_path.name, **meta}
        stage_res.write_text(json.dumps(sidecar, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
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


def _year_windows(start_d: date, end_d: date, step: int) -> List[Tuple[str, date, date]]:
    return [(f"{yr}" if step == 1 else f"{yr}_{min(yr + step - 1, end_d.year)}", max(start_d, date(yr, 1, 1)), min(end_d, date(yr + step - 1, 12, 31))) for yr in range(start_d.year, end_d.year + 1, step)]


def _month_windows(start_d: date, end_d: date) -> List[Tuple[str, date, date]]:
    out, yr, mo = [], start_d.year, start_d.month
    while (yr, mo) <= (end_d.year, end_d.month):
        out.append((f"{yr:04d}_{mo:02d}", max(start_d, date(yr, mo, 1)), min(end_d, date(yr, mo, calendar.monthrange(yr, mo)[1]))))
        yr, mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
    return out


def build_tier4_window_configs(work_dir: Union[Path, str], *, end_date: date = date(2026, 12, 14), datasets: Optional[Sequence[str]] = None, source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION, page_size: int = DEFAULT_PAGE_SIZE) -> Dict[str, Any]:
    """Build ``WindowConfig`` plans aligned with Contract §6.2 for the 6 converged Tier 4 ``alt.*`` tables."""
    if WindowConfig is None or ChunkSpec is None:
        raise RuntimeError("jq_window_orchestrator is unavailable in standalone mode")
    eff_page_size, selected, configs = _effective_page_size(page_size), tuple(datasets) if datasets is not None else tuple(_SPEC_DEF_BY_DATASET), {}
    for ds in selected:
        if ds not in _SPEC_DEF_BY_DATASET:
            raise ValueError(f"Unknown Tier 4 dataset: {ds!r}")
        prefix, exp_cols, chunks = _TASK_PREFIXES[ds], tuple(c for c, _ in _SPEC_DEF_BY_DATASET[ds]["columns"]), []
        def _add(cid: str, ws: date, we: date, **extra: Any) -> None:
            chunks.append(ChunkSpec(cid, {"dataset": ds, "chunk_id": cid, "task_prefix": prefix, "start_date": ws.isoformat(), "end_date": we.isoformat(), "source": source, "data_version": data_version, **extra}, exp_cols))
        if ds in _STK_MAPS:
            s_d, step = (date(2006, 1, 1) if ds == "alt.event_employee_info" else date(2005, 1, 1)), (1 if ds == "alt.event_management_appointment" else 2)
            for idx, (cid, ws, we) in enumerate(_year_windows(s_d, end_date, step)):
                _add(cid, ws, we, page_size=eff_page_size, **({"audit_invalid_pub_dates": idx == 0} if ds == "alt.event_employee_info" else {}))
        elif ds == "alt.derivatives_index_futures_1d":
            for root in INDEX_FUTURES_ROOTS:
                for cid, ws, we in _year_windows(INDEX_FUTURES_START[root], end_date, 1):
                    _add(f"{root.lower()}_{cid}", ws, we, product_root=root)
        else:
            for cid, ws, we in _month_windows(date(2015, 2, 9), end_date):
                _add(cid, ws, we, page_size=eff_page_size)
        configs[ds] = WindowConfig(dataset=ds, task_prefix=prefix, remote_extractor=REMOTE_EXTRACTOR_NAME, work_dir=Path(work_dir), chunks=tuple(chunks), expected_columns=exp_cols)
    return configs


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone remote CLI: ``python3 jq_gapfill_tier4.py --config <chunk.config.json>``."""
    parser = argparse.ArgumentParser(description="Standalone JoinQuant Tier 4 chunk extractor.")
    parser.add_argument("--config", type=Path, required=True)
    print(json.dumps(run_remote_chunk(parser.parse_args(argv).config), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
