"""Tier 4 native (alt schema, 7 tables) gapfill specs, chunk planner, and standalone JoinQuant extractor."""
from __future__ import annotations

import argparse, calendar, hashlib, json, re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig
    from data_pipeline.loaders.cn_equity_gapfill_specs import DatasetTableSpec, register_table_spec
except ImportError:  # Standalone JoinQuant Research runtime without repo package.
    ChunkSpec = WindowConfig = DatasetTableSpec = register_table_spec = None  # type: ignore[assignment]

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
SENTINEL_MIN_PUB_DATE = date(1990, 1, 1)
MAX_ORM_PAGE_SIZE = DEFAULT_PAGE_SIZE = 5000
DEFAULT_SOURCE, DEFAULT_DATA_VERSION = "jq_native", "cn_equity_20y_gapfill_v1"
REMOTE_EXTRACTOR_NAME = "jq_gapfill_tier4.py"
ALLOWED_OPTION_EXCHANGES: tuple[str, ...] = ("XSHG", "XSHE", "CCFX")
INDEX_FUTURES_ROOTS: tuple[str, ...] = ("IF", "IH", "IC", "IM")
INDEX_FUTURES_START: dict[str, date] = {"IF": date(2010, 4, 16), "IH": date(2015, 4, 16), "IC": date(2015, 4, 16), "IM": date(2022, 7, 22)}
MACRO_SOURCE_TABLES: tuple[str, ...] = (
    "MAC_LEND_RATE", "MAC_STATS_REPORT_CALENDAR", "MAC_CPI_MONTH", "MAC_MONEY_SUPPLY_MONTH",
    "MAC_FIXED_INVESTMENT", "MAC_INDUSTRY_ESTATE_INVEST_MONTH", "MAC_SOCIAL_SCALE_FINANCE_MONTH",
)
MACRO_MONTHLY_TABLES: frozenset[str] = frozenset(MACRO_SOURCE_TABLES[2:])
MACRO_CALENDAR_KEYWORDS: dict[str, tuple[str, ...]] = {
    "MAC_CPI_MONTH": ("居民消费价格", "cpi"),
    "MAC_MONEY_SUPPLY_MONTH": ("货币供应", "金融统计数据", "m0", "m1", "m2", "money_supply"),
    "MAC_FIXED_INVESTMENT": ("固定资产投资", "国民经济运行", "fixed_investment", "fixed_assets"),
    "MAC_INDUSTRY_ESTATE_INVEST_MONTH": ("房地产开发", "商品房销售", "estate_invest", "real_estate"),
    "MAC_SOCIAL_SCALE_FINANCE_MONTH": ("社会融资规模", "金融统计数据", "social_scale", "social_finance"),
}
MACRO_MONTHLY_INDICATORS: dict[str, tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]] = {
    "MAC_CPI_MONTH": (("cpi_month", ("cpi", "value"), ("cpi_yoy", "yoy", "cpi_same"), ("cpi_mom", "mom", "cpi_ring")),),
    "MAC_MONEY_SUPPLY_MONTH": (("m0", ("m0",), ("m0_yoy",), ("m0_mom",)), ("m1", ("m1",), ("m1_yoy",), ("m1_mom",)), ("m2", ("m2",), ("m2_yoy",), ("m2_mom",))),
    "MAC_FIXED_INVESTMENT": (
        ("fixed_assets_investment", ("fixed_assets_investment", "expand_acc", "fixed_investment"), ("fixed_assets_investment_yoy", "expand_yoy", "yoy"), ("fixed_assets_investment_mom", "mom")),
        ("real_estate", ("real_estate", "real_estate_invest"), ("real_estate_yoy",), ("real_estate_mom",)),
    ),
    "MAC_INDUSTRY_ESTATE_INVEST_MONTH": (
        ("invest", ("invest", "estate_invest", "invest_acc"), ("invest_yoy", "yoy"), ("invest_mom", "mom")),
        ("land_purchase", ("land_purchase", "land_purchase_fee", "land_purchase_area"), ("land_purchase_yoy",), ("land_purchase_mom",)),
    ),
    "MAC_SOCIAL_SCALE_FINANCE_MONTH": (
        ("social_finance_scale", ("social_finance_scale", "total"), ("social_finance_scale_yoy", "yoy"), ("social_finance_scale_mom", "mom")),
        ("rmb_loan", ("rmb_loan", "renminbi_loan"), ("rmb_loan_yoy",), ("rmb_loan_mom",)),
        ("trust_loan", ("trust_loan",), ("trust_loan_yoy",), ("trust_loan_mom",)),
        ("corporate_bond_scale", ("corporate_bond_scale", "corporate_bond"), ("corporate_bond_scale_yoy",), ("corporate_bond_scale_mom",)),
        ("local_government_special_bonds", ("local_government_special_bonds",), ("local_government_special_bonds_yoy",), ("local_government_special_bonds_mom",)),
    ),
}
_FUTURES_CODE_RE = re.compile(r"^([A-Z]+)(\d+)\.([A-Z]+)$")
_STAT_MONTH_RE = re.compile(r"^(\d{4})-(\d{1,2})(?:-\d{1,2})?$")
_CN_YM_RE = re.compile(r"(20\d{2})\s*年\s*(?:1\s*[-—至]\s*)?(\d{1,2})\s*月")
_ARROW_TYPES: dict[str, pa.DataType] = {
    "VARCHAR": pa.string(), "BIGINT": pa.int64(), "INTEGER": pa.int32(),
    "DOUBLE": pa.float64(), "BOOLEAN": pa.bool_(), "DATE": pa.date32(), "TIMESTAMPTZ": pa.timestamp("us", tz="UTC"),
}
_MACRO_CHECKS: tuple[str, ...] = (
    "pub_date_source IN ('native_day', 'official_calendar')",
    "pub_date_source != 'official_calendar' OR announced_at_utc IS NOT NULL",
    "pub_date_source != 'native_day' OR announced_at_utc IS NULL",
    "pub_date >= DATE '1990-01-01'",
)
_PUB_DATE_CHECKS: tuple[str, ...] = ("pub_date >= DATE '1990-01-01'",)


def _spec_def(table: str, columns: tuple[tuple[str, str], ...], pk: tuple[str, ...], sort: tuple[str, ...], pit: str | None, nn: tuple[str, ...], checks: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"dataset": f"alt.{table}", "schema": "alt", "table": table, "columns": columns, "primary_key": pk, "sort_keys": sort, "pit_clock_column": pit, "not_null_columns": nn, "check_constraints": checks}


_TIER4_SPEC_DEFS: tuple[dict[str, Any], ...] = (
    _spec_def("event_earnings_forecast", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("report_date", "DATE"), ("report_type_id", "INTEGER"), ("report_type", "VARCHAR"), ("forecast_type_id", "INTEGER"), ("forecast_type", "VARCHAR"), ("profit_min", "DOUBLE"), ("profit_max", "DOUBLE"), ("profit_last", "DOUBLE"), ("change_min", "DOUBLE"), ("change_max", "DOUBLE"), ("content", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("event_audit_opinion", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("report_date", "DATE"), ("report_type", "INTEGER"), ("opinion_type_id", "INTEGER"), ("opinion_type", "VARCHAR"), ("accounting_firm", "VARCHAR"), ("accountant", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("event_management_appointment", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("person_id", "VARCHAR"), ("person_name", "VARCHAR"), ("title_class_id", "VARCHAR"), ("title_class", "VARCHAR"), ("title", "VARCHAR"), ("start_date", "DATE"), ("leave_date", "DATE"), ("leave_reason", "VARCHAR"), ("on_job", "VARCHAR"), ("extra_json", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("event_employee_info", (("instrument_id", "VARCHAR"), ("source_record_id", "BIGINT"), ("pub_date", "DATE"), ("end_date", "DATE"), ("employee", "DOUBLE"), ("retirement", "DOUBLE"), ("graduate_rate", "DOUBLE"), ("college_rate", "DOUBLE"), ("middle_rate", "DOUBLE"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"), "pub_date", ("source", "data_version"), _PUB_DATE_CHECKS),
    _spec_def("macro_indicator_events", (("indicator_id", "VARCHAR"), ("source_table", "VARCHAR"), ("source_record_id", "BIGINT"), ("event_date", "DATE"), ("pub_date", "DATE"), ("announced_at_utc", "TIMESTAMPTZ"), ("pub_date_source", "VARCHAR"), ("area_code", "VARCHAR"), ("term_id", "VARCHAR"), ("currency_id", "VARCHAR"), ("value", "DOUBLE"), ("yoy", "DOUBLE"), ("mom", "DOUBLE"), ("extra_json", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("source_table", "source_record_id", "indicator_id", "pub_date"), ("pub_date", "indicator_id"), "pub_date", ("event_date", "pub_date_source", "source", "data_version"), _MACRO_CHECKS),
    _spec_def("derivatives_index_futures_1d", (("contract_id", "VARCHAR"), ("trade_date", "DATE"), ("product_root", "VARCHAR"), ("exchange_code", "VARCHAR"), ("is_continuous", "BOOLEAN"), ("open", "DOUBLE"), ("high", "DOUBLE"), ("low", "DOUBLE"), ("close", "DOUBLE"), ("volume", "DOUBLE"), ("money", "DOUBLE"), ("open_interest", "DOUBLE"), ("list_date", "DATE"), ("expire_date", "DATE"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("contract_id", "trade_date"), ("trade_date", "contract_id"), None, ("product_root", "exchange_code", "is_continuous", "source", "data_version")),
    _spec_def("derivatives_option_daily_1d", (("contract_id", "VARCHAR"), ("trade_date", "DATE"), ("exchange_code", "VARCHAR"), ("underlying_symbol", "VARCHAR"), ("contract_type", "VARCHAR"), ("exercise_price", "DOUBLE"), ("contract_unit", "DOUBLE"), ("list_date", "DATE"), ("expire_date", "DATE"), ("pre_settle", "DOUBLE"), ("pre_close", "DOUBLE"), ("open", "DOUBLE"), ("high", "DOUBLE"), ("low", "DOUBLE"), ("close", "DOUBLE"), ("settle_price", "DOUBLE"), ("volume", "DOUBLE"), ("money", "DOUBLE"), ("open_interest", "DOUBLE"), ("is_adjust", "INTEGER"), ("source", "VARCHAR"), ("data_version", "VARCHAR")), ("contract_id", "trade_date"), ("trade_date", "contract_id"), None, ("exchange_code", "source", "data_version")),
)
_SPEC_DEF_BY_DATASET: dict[str, dict[str, Any]] = {d["dataset"]: d for d in _TIER4_SPEC_DEFS}

if DatasetTableSpec is not None:
    @dataclass(frozen=True)
    class _CheckedDatasetTableSpec(DatasetTableSpec):
        """``DatasetTableSpec`` extension enforcing DuckDB table-level ``CHECK`` invariants on load."""

        check_constraints: tuple[str, ...] = ()

        def create_table_sql(self, *, table_override: str | None = None) -> str:
            sql = super().create_table_sql(table_override=table_override)
            return sql if not self.check_constraints else f"{sql[:-1]}, {', '.join(f'CHECK ({e})' for e in self.check_constraints)})"

    TIER4_TABLE_SPECS: tuple[Any, ...] = tuple(
        _CheckedDatasetTableSpec(**d) if d["check_constraints"] else DatasetTableSpec(**{k: v for k, v in d.items() if k != "check_constraints"})
        for d in _TIER4_SPEC_DEFS
    )
else:
    TIER4_TABLE_SPECS = ()

_TASK_PREFIXES: dict[str, str] = {
    "alt.event_earnings_forecast": "ak_t4_ef_", "alt.event_audit_opinion": "ak_t4_ao_",
    "alt.event_management_appointment": "ak_t4_ma_", "alt.event_employee_info": "ak_t4_ei_",
    "alt.macro_indicator_events": "ak_t4_mac_", "alt.derivatives_index_futures_1d": "ak_t4_fut_",
    "alt.derivatives_option_daily_1d": "ak_t4_opt_",
}
_STK_MAPS: dict[str, tuple[str, tuple[tuple[str, str, str], ...], bool]] = {
    "alt.event_earnings_forecast": ("STK_FIN_FORCAST", (("report_date", "end_date", "date"), ("report_type_id", "report_type_id", "int"), ("report_type", "report_type", "str"), ("forecast_type_id", "type_id", "int"), ("forecast_type", "type", "str"), ("profit_min", "profit_min", "float"), ("profit_max", "profit_max", "float"), ("profit_last", "profit_last", "float"), ("change_min", "profit_ratio_min", "float"), ("change_max", "profit_ratio_max", "float"), ("content", "content", "str")), False),
    "alt.event_audit_opinion": ("STK_AUDIT_OPINION", (("report_date", "end_date", "date"), ("report_type", "report_type", "int"), ("opinion_type_id", "opinion_type_id", "int"), ("opinion_type", "opinion_type", "str"), ("accounting_firm", "accounting_firm", "str"), ("accountant", "accountant", "str")), False),
    "alt.event_management_appointment": ("STK_MANAGEMENT_INFO", (("person_id", "person_id", "str"), ("person_name", "name", "str"), ("title_class_id", "title_class_id", "str"), ("title_class", "title_class", "str"), ("title", "title", "str"), ("start_date", "start_date", "date"), ("leave_date", "leave_date", "date"), ("leave_reason", "leave_reason", "str"), ("on_job", "on_job", "str")), True),
    "alt.event_employee_info": ("STK_EMPLOYEE_INFO", (("end_date", "end_date", "date"), ("employee", "employee", "float"), ("retirement", "retirement", "float"), ("graduate_rate", "graduate_rate", "float"), ("college_rate", "college_rate", "float"), ("middle_rate", "middle_rate", "float")), False),
}


def register_tier4_specs(*, overwrite: bool = False) -> tuple[Any, ...]:
    """Register all 7 Tier 4 native ``alt.*`` specs into the shared gapfill registry."""
    if register_table_spec is None:
        raise RuntimeError("cn_equity_gapfill_specs is unavailable in standalone mode")
    return tuple(register_table_spec(spec, overwrite=overwrite) for spec in TIER4_TABLE_SPECS)


class JqTier4Backend(Protocol):
    def query_orm(self, namespace: str, table_name: str, *, date_col: str | None, start_date: str | None, end_date: str | None, last_id: int, page_size: int, in_filters: Mapping[str, tuple[Any, ...]] | None = None, invalid_pub_date_lt: str | None = None) -> pd.DataFrame: ...
    def get_all_securities(self, types: Sequence[str], date: str | None = None) -> pd.DataFrame: ...
    def get_price(self, security: Sequence[str], *, start_date: str, end_date: str, frequency: str, fields: Sequence[str], fq: str | None = None, panel: bool = False) -> pd.DataFrame: ...


class _LiveJqBackend:
    """Lazy JoinQuant Research runtime adapter (imported only during live remote execution)."""

    def query_orm(self, namespace: str, table_name: str, *, date_col: str | None, start_date: str | None, end_date: str | None, last_id: int, page_size: int, in_filters: Mapping[str, tuple[Any, ...]] | None = None, invalid_pub_date_lt: str | None = None) -> pd.DataFrame:
        import jqdata  # type: ignore[import-not-found]
        ns = getattr(jqdata, namespace)
        model = getattr(ns, table_name)
        q = jqdata.query(model)
        if invalid_pub_date_lt is not None:
            q = q.filter(model.pub_date.is_(None) | (model.pub_date < invalid_pub_date_lt))
        elif date_col and start_date and end_date:
            col = getattr(model, date_col)
            if date_col == "stat_month":
                q = q.filter(col >= start_date[:7], col <= end_date[:7])
            elif date_col == "report_date":
                next_day = (date.fromisoformat(end_date) + timedelta(days=1)).isoformat()
                q = q.filter(col >= f"{start_date} 00:00:00", col < f"{next_day} 00:00:00")
            else:
                q = q.filter(col >= start_date, col <= end_date)
        for field_name, allowed in (in_filters or {}).items():
            q = q.filter(getattr(model, field_name).in_(list(allowed)))
        return ns.run_query(q.filter(model.id > last_id).order_by(model.id.asc()).limit(page_size))

    def get_all_securities(self, types: Sequence[str], date: str | None = None) -> pd.DataFrame:
        import jqdata  # type: ignore[import-not-found]
        return jqdata.get_all_securities(types=list(types), date=date)

    def get_price(self, security: Sequence[str], *, start_date: str, end_date: str, frequency: str, fields: Sequence[str], fq: str | None = None, panel: bool = False) -> pd.DataFrame:
        import jqdata  # type: ignore[import-not-found]
        return jqdata.get_price(list(security), start_date=start_date, end_date=end_date, frequency=frequency, fields=list(fields), fq=fq, panel=panel)


@dataclass
class _Stats:
    api_calls: int = 0
    api_raw_rows: int = 0
    quarantined_rows: int = 0


def _is_null(val: Any) -> bool: return val is None or (not isinstance(val, (list, dict, tuple)) and bool(pd.isna(val)))
def _effective_page_size(page_size: int) -> int:
    if isinstance(page_size, bool) or int(page_size) < 1:
        raise ValueError(f"page_size must be a positive integer: {page_size!r}")
    return min(int(page_size), MAX_ORM_PAGE_SIZE)

def _parse_date(val: Any) -> date | None:
    if _is_null(val): return None
    if isinstance(val, datetime): return val.date()
    if isinstance(val, date): return val
    try: return pd.Timestamp(s).date() if (s := str(val).strip()) else None
    except (ValueError, TypeError): return None

def _parse_str(val: Any) -> str | None:
    return None if _is_null(val) else (str(int(val)) if isinstance(val, float) and val.is_integer() else (str(val).strip() or None))

def _parse_int(val: Any) -> int | None:
    if _is_null(val) or isinstance(val, bool): return None
    try: return int(float(val)) if isinstance(val, str) else int(val)
    except (ValueError, TypeError): return None

def _parse_float(val: Any) -> float | None:
    if _is_null(val) or isinstance(val, bool): return None
    try: return None if pd.isna(f := float(val)) else f
    except (ValueError, TypeError): return None

_PARSERS = {"date": _parse_date, "str": _parse_str, "int": _parse_int, "float": _parse_float}

def _stat_month_to_end_date(val: Any) -> tuple[str, date] | None:
    if not (text := _parse_str(val)) or not (m := _STAT_MONTH_RE.match(text)): return None
    yr, mo = int(m.group(1)), int(m.group(2))
    return (f"{yr:04d}-{mo:02d}", date(yr, mo, calendar.monthrange(yr, mo)[1])) if (1900 <= yr <= 2100 and 1 <= mo <= 12) else None


def _parse_shanghai_release_utc(report_date: Any, release_time: Any = None) -> tuple[date, datetime] | None:
    """Parse an official Asia/Shanghai release timestamp into ``(shanghai_date, utc_dt)``; fail closed if time-less."""
    if _is_null(report_date):
        return None
    if isinstance(report_date, datetime):
        dt = report_date.replace(tzinfo=SHANGHAI_TZ) if report_date.tzinfo is None else report_date
    else:
        text = report_date.isoformat() if isinstance(report_date, date) else str(report_date).strip()
        if not text:
            return None
        if ":" not in text:
            if not (t_str := _parse_str(release_time)) or ":" not in t_str:
                return None
            text = f"{text} {t_str}"
        try:
            dt = pd.Timestamp(text).to_pydatetime()
        except (ValueError, TypeError):
            return None
        dt = dt.replace(tzinfo=SHANGHAI_TZ) if dt.tzinfo is None else dt
    return dt.astimezone(SHANGHAI_TZ).date(), dt.astimezone(timezone.utc)


def _json_extras(row: Mapping[str, Any], excluded: frozenset[str]) -> str | None:
    extras = {str(k): (v.isoformat() if isinstance(v, (date, datetime)) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items() if k not in excluded and not _is_null(v)}
    return json.dumps(extras, sort_keys=True, ensure_ascii=False) if extras else None


def _pick_float(row: Mapping[str, Any], candidates: Sequence[str]) -> float | None:
    return next((val for col in candidates if col in row and (val := _parse_float(row[col])) is not None), None)


def _pick_str(row: Mapping[str, Any], candidates: Sequence[str]) -> str | None:
    return next((val for col in candidates if col in row and (val := _parse_str(row[col])) is not None), None)


def _paginate_orm(backend: JqTier4Backend, stats: _Stats, namespace: str, table_name: str, *, date_col: str | None, start_date: str | None, end_date: str | None, page_size: int = DEFAULT_PAGE_SIZE, in_filters: Mapping[str, tuple[Any, ...]] | None = None, invalid_pub_date_lt: str | None = None) -> pd.DataFrame:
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


def validate_macro_pit_rows(rows: Sequence[Mapping[str, Any]] | pd.DataFrame) -> None:
    """Fail-closed I1 check: ``official_calendar`` rows MUST carry timezone-aware ``announced_at_utc``."""
    for idx, row in enumerate(rows.to_dict("records") if isinstance(rows, pd.DataFrame) else rows):
        src, ann, pub = row.get("pub_date_source"), row.get("announced_at_utc"), _parse_date(row.get("pub_date"))
        if pub is None or pub < SENTINEL_MIN_PUB_DATE:
            raise ValueError(f"I1 macro PIT violation at row {idx}: invalid pub_date={row.get('pub_date')!r}")
        if src == "official_calendar":
            if _is_null(ann):
                raise ValueError(f"I1 macro PIT violation at row {idx}: official_calendar requires announced_at_utc")
            try:
                ann_dt = pd.Timestamp(ann).to_pydatetime() if isinstance(ann, str) else ann
            except (ValueError, TypeError) as exc:
                raise ValueError(f"I1 macro PIT violation at row {idx}: unparseable announced_at_utc={ann!r}") from exc
            if not isinstance(ann_dt, datetime) or ann_dt.tzinfo is None or ann_dt.utcoffset() is None:
                raise ValueError(f"I1 macro PIT violation at row {idx}: announced_at_utc must be timezone-aware")
        elif src == "native_day":
            if not _is_null(ann):
                raise ValueError(f"I1 macro PIT violation at row {idx}: native_day must have announced_at_utc=None")
        else:
            raise ValueError(f"I1 macro PIT violation at row {idx}: unsupported pub_date_source={src!r}")


def _extract_calendar_proofs(row: Mapping[str, Any]) -> dict[str, tuple[str | None, float | None]]:
    """Extract verifiable ``{indicator_id: (release_version, published_value)}`` bindings from a calendar row."""
    proofs: dict[str, tuple[str | None, float | None]] = {}
    ver, raw_pv = _pick_str(row, ("release_version", "value_version")), row.get("published_values")
    if isinstance(raw_pv, str) and raw_pv.strip():
        try: raw_pv = json.loads(raw_pv)
        except json.JSONDecodeError: raw_pv = None
    if isinstance(raw_pv, Mapping):
        proofs.update({ind: (ver, fv) for k, v in raw_pv.items() if (ind := _parse_str(k)) and (fv := _parse_float(v)) is not None})
    raw_inds = row.get("indicators") if not _is_null(row.get("indicators")) else row.get("indicator_id")
    ind_list = [s.strip() for s in raw_inds.split(",") if s.strip()] if isinstance(raw_inds, str) else ([s for x in raw_inds if (s := _parse_str(x))] if isinstance(raw_inds, Sequence) and not isinstance(raw_inds, (bytes, bytearray)) else [])
    pub_val = _pick_float(row, ("published_value", "value"))
    for ind in ind_list:
        if ind not in proofs and (ver is not None or pub_val is not None):
            proofs[ind] = (ver, pub_val)
    return proofs


def build_macro_calendar_index(calendar_df: pd.DataFrame) -> dict[tuple[str, str, str], tuple[date, datetime, str | None, float | None] | None]:
    """Index strictly verifiable ``MAC_STATS_REPORT_CALENDAR`` releases by ``(source_table, stat_month, indicator_id)``."""
    index: dict[tuple[str, str, str], tuple[date, datetime, str | None, float | None] | None] = {}
    if calendar_df is None or calendar_df.empty:
        return index
    for row in calendar_df.to_dict("records"):
        parsed = _parse_shanghai_release_utc(row.get("report_date"), _pick_str(row, ("release_time", "report_time")))
        if parsed is None or parsed[0] < SENTINEL_MIN_PUB_DATE:
            continue
        pub_d, ann_utc = parsed
        explicit_table = _parse_str(row.get("source_table"))
        text = " ".join(filter(None, (_parse_str(row.get(k)) for k in ("title", "report_name", "indicator_name", "content", "source_table")))).lower()
        targets = [explicit_table] if explicit_table in MACRO_MONTHLY_TABLES else [t for t, kws in MACRO_CALENDAR_KEYWORDS.items() if any(kw in text for kw in kws)]
        sm_parsed = _stat_month_to_end_date(row.get("stat_month")) or (_stat_month_to_end_date(f"{int(m.group(1)):04d}-{int(m.group(2)):02d}") if (m := _CN_YM_RE.search(text)) else None)
        proofs = _extract_calendar_proofs(row)
        if not targets or sm_parsed is None or pub_d < sm_parsed[1] or not proofs:
            continue
        for tbl in targets:
            valid_inds = {spec[0] for spec in MACRO_MONTHLY_INDICATORS[tbl]}
            for ind_id, (ver, pval) in proofs.items():
                if ind_id in valid_inds:
                    key, entry = (tbl, sm_parsed[0], ind_id), (pub_d, ann_utc, ver, pval)
                    index[key] = entry if key not in index or index[key] == entry else None
    return index


def _extract_stk_event(dataset: str, backend: JqTier4Backend, cfg: Mapping[str, Any], stats: _Stats) -> list[dict[str, Any]]:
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
        rec: dict[str, Any] = {"instrument_id": inst, "source_record_id": rid, "pub_date": pub, "source": src, "data_version": ver, **{dst: _PARSERS[kind](row.get(src_col)) for dst, src_col, kind in col_map}}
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


def _macro_row(ind_id: str, tbl: str, rid: int, ev_d: date, pub_d: date, ann_utc: datetime | None, pub_src: str, src: str, ver: str, *, area: str | None = None, term: str | None = None, curr: str | None = None, val: float | None = None, yoy: float | None = None, mom: float | None = None, extra: str | None = None) -> dict[str, Any]:
    return {"indicator_id": ind_id, "source_table": tbl, "source_record_id": rid, "event_date": ev_d, "pub_date": pub_d, "announced_at_utc": ann_utc, "pub_date_source": pub_src, "area_code": area, "term_id": term, "currency_id": curr, "value": val, "yoy": yoy, "mom": mom, "extra_json": extra, "source": src, "data_version": ver}


def _extract_macro(backend: JqTier4Backend, cfg: Mapping[str, Any], stats: _Stats) -> list[dict[str, Any]]:
    start_s, end_s, page_size = str(cfg["start_date"]), str(cfg["end_date"]), int(cfg.get("page_size", DEFAULT_PAGE_SIZE))
    src, ver = str(cfg.get("source", DEFAULT_SOURCE)), str(cfg.get("data_version", DEFAULT_DATA_VERSION))
    tables = (str(cfg["source_table"]),) if cfg.get("source_table") else tuple(cfg.get("source_tables") or MACRO_SOURCE_TABLES)
    if unknown := [t for t in tables if t not in MACRO_SOURCE_TABLES]:
        raise ValueError(f"Unknown macro source tables: {unknown}")
    cal_index: dict[tuple[str, str, str], tuple[date, datetime, str | None, float | None] | None] = {}
    if any(t in MACRO_MONTHLY_TABLES for t in tables):
        cal_end = (date.fromisoformat(end_s) + timedelta(days=90)).isoformat()
        cal_index = build_macro_calendar_index(_paginate_orm(backend, stats, "macro", "MAC_STATS_REPORT_CALENDAR", date_col="report_date", start_date=start_s, end_date=cal_end, page_size=page_size))
    out: list[dict[str, Any]] = []
    for tbl in tables:
        if tbl == "MAC_LEND_RATE":
            raw = _paginate_orm(backend, stats, "macro", tbl, date_col="day", start_date=start_s, end_date=end_s, page_size=page_size)
            core = frozenset({"id", "day", "area_code", "term_id", "term", "currency_id", "currency", "interest_rate", "rate"})
            for r in raw.to_dict("records"):
                rid, day = _parse_int(r.get("id")), _parse_date(r.get("day"))
                if rid is None or day is None or day < SENTINEL_MIN_PUB_DATE: stats.quarantined_rows += 1; continue
                out.append(_macro_row("interest_rate", tbl, rid, day, day, None, "native_day", src, ver, area=_parse_str(r.get("area_code")), term=_pick_str(r, ("term_id", "term")), curr=_pick_str(r, ("currency_id", "currency")), val=_pick_float(r, ("interest_rate", "rate")), extra=_json_extras(r, core)))
        elif tbl == "MAC_STATS_REPORT_CALENDAR":
            raw = _paginate_orm(backend, stats, "macro", tbl, date_col="report_date", start_date=start_s, end_date=end_s, page_size=page_size)
            core = frozenset({"id", "report_date", "release_time", "report_time", "area_code"})
            for r in raw.to_dict("records"):
                rid, parsed = _parse_int(r.get("id")), _parse_shanghai_release_utc(r.get("report_date"), _pick_str(r, ("release_time", "report_time")))
                if rid is None or parsed is None or parsed[0] < SENTINEL_MIN_PUB_DATE: stats.quarantined_rows += 1; continue
                sm = _stat_month_to_end_date(r.get("stat_month"))
                ev_d = sm[1] if sm is not None else (_parse_date(r.get("event_date")) or parsed[0])
                out.append(_macro_row("report_calendar", tbl, rid, ev_d, parsed[0], parsed[1], "official_calendar", src, ver, area=_parse_str(r.get("area_code")), extra=_json_extras(r, core)))
        else:
            raw = _paginate_orm(backend, stats, "macro", tbl, date_col="stat_month", start_date=start_s, end_date=end_s, page_size=page_size)
            ind_specs = MACRO_MONTHLY_INDICATORS[tbl]
            used = frozenset({"id", "stat_month", "area_code", "release_version", "value_version"} | {c for _, vc, yc, mc in ind_specs for c in (*vc, *yc, *mc)})
            for r in raw.to_dict("records"):
                rid, sm = _parse_int(r.get("id")), _stat_month_to_end_date(r.get("stat_month"))
                if rid is None or sm is None: stats.quarantined_rows += 1; continue
                row_ver, extra, area = _pick_str(r, ("release_version", "value_version")), _json_extras(r, used), _parse_str(r.get("area_code"))
                emitted = unverified = 0
                for ind_id, v_cols, y_cols, m_cols in ind_specs:
                    val, yoy, mom = _pick_float(r, v_cols), _pick_float(r, y_cols), _pick_float(r, m_cols)
                    if val is None and yoy is None and mom is None: continue
                    entry = cal_index.get((tbl, sm[0], ind_id))
                    if entry is None: unverified += 1; continue
                    pub_d, ann_utc, exp_ver, exp_val = entry
                    if (exp_ver is not None and row_ver != exp_ver) or (exp_val is not None and (val is None or abs(val - exp_val) > 1e-9 + 1e-7 * abs(exp_val))):
                        unverified += 1; continue
                    out.append(_macro_row(ind_id, tbl, rid, sm[1], pub_d, ann_utc, "official_calendar", src, ver, area=area, val=val, yoy=yoy, mom=mom, extra=extra))
                    emitted += 1
                if unverified: stats.quarantined_rows += 1 if emitted == 0 else unverified
    validate_macro_pit_rows(out)
    return out


def _extract_index_futures(backend: JqTier4Backend, cfg: Mapping[str, Any], stats: _Stats) -> list[dict[str, Any]]:
    start_d, end_d = date.fromisoformat(str(cfg["start_date"])), date.fromisoformat(str(cfg["end_date"]))
    roots = {str(cfg["product_root"]).upper()} if cfg.get("product_root") else set(cfg.get("product_roots") or INDEX_FUTURES_ROOTS)
    src, ver = str(cfg.get("source", DEFAULT_SOURCE)), str(cfg.get("data_version", DEFAULT_DATA_VERSION))
    sec_df = backend.get_all_securities(["futures"], date=None)
    stats.api_calls, stats.api_raw_rows = stats.api_calls + 1, stats.api_raw_rows + (0 if sec_df is None else len(sec_df))
    meta: dict[str, tuple[str, str, bool, date | None, date | None]] = {}
    if sec_df is not None and not sec_df.empty:
        frame = sec_df.reset_index().rename(columns={sec_df.index.name or "index": "code"}) if "code" not in sec_df.columns else sec_df
        for r in frame.to_dict("records"):
            cid = _parse_str(r.get("code"))
            if not cid or not (m := _FUTURES_CODE_RE.match(cid)) or m.group(3) != "CCFX" or m.group(1) not in roots: continue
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
    if "code" not in px.columns:
        if not any(c in px.columns for c in ("time", "date", "trade_date")):
            px = px.reset_index().rename(columns={px.index.name or "index": "time"})
        if len(contracts) == 1: px["code"] = contracts[0]
    time_col = next((c for c in ("time", "date", "trade_date") if c in px.columns), px.columns[0])
    out: list[dict[str, Any]] = []
    for r in px.to_dict("records"):
        cid, td = _parse_str(r.get("code")), _parse_date(r.get(time_col))
        if cid not in meta or td is None: continue
        vals = {f: _parse_float(r.get(f)) for f in fields}
        if any(v is not None for v in vals.values()):
            root, exch, is_cont, ld, ed = meta[cid]
            out.append({"contract_id": cid, "trade_date": td, "product_root": root, "exchange_code": exch, "is_continuous": is_cont, **vals, "list_date": ld, "expire_date": ed, "source": src, "data_version": ver})
    return out


def _extract_option_daily(backend: JqTier4Backend, cfg: Mapping[str, Any], stats: _Stats) -> list[dict[str, Any]]:
    start_s, end_s, page_size = str(cfg["start_date"]), str(cfg["end_date"]), int(cfg.get("page_size", DEFAULT_PAGE_SIZE))
    src, ver, allowed_set = str(cfg.get("source", DEFAULT_SOURCE)), str(cfg.get("data_version", DEFAULT_DATA_VERSION)), set(ALLOWED_OPTION_EXCHANGES)
    px_df = _paginate_orm(backend, stats, "opt", "OPT_DAILY_PRICE", date_col="date", start_date=start_s, end_date=end_s, page_size=page_size, in_filters={"exchange_code": ALLOWED_OPTION_EXCHANGES})
    if px_df.empty: return []
    info_df = _paginate_orm(backend, stats, "opt", "OPT_CONTRACT_INFO", date_col=None, start_date=None, end_date=None, page_size=page_size, in_filters={"exchange_code": ALLOWED_OPTION_EXCHANGES})
    info_by_code = {code: r for r in info_df.to_dict("records") if (code := _parse_str(r.get("code"))) and _parse_str(r.get("exchange_code")) in allowed_set}
    out: list[dict[str, Any]] = []
    for r in px_df.to_dict("records"):
        cid, td, exch = _parse_str(r.get("code")), _parse_date(r.get("date")), _parse_str(r.get("exchange_code"))
        if cid is None or td is None or exch not in allowed_set: continue
        meta = info_by_code.get(cid, {})
        is_adj = _parse_int(meta.get("is_adjust"))
        out.append({"contract_id": cid, "trade_date": td, "exchange_code": exch, "underlying_symbol": _parse_str(meta.get("underlying_symbol")), "contract_type": _parse_str(meta.get("contract_type")), "exercise_price": _parse_float(meta.get("exercise_price")), "contract_unit": _parse_float(meta.get("contract_unit")), "list_date": _parse_date(meta.get("list_date")), "expire_date": _parse_date(meta.get("expire_date")), "pre_settle": _parse_float(r.get("pre_settle")), "pre_close": _parse_float(r.get("pre_close")), "open": _parse_float(r.get("open")), "high": _parse_float(r.get("high")), "low": _parse_float(r.get("low")), "close": _parse_float(r.get("close")), "settle_price": _parse_float(r.get("settle_price")), "volume": _parse_float(r.get("volume")), "money": _parse_float(r.get("money")), "open_interest": _pick_float(r, ("position", "open_interest")), "is_adjust": is_adj if is_adj is not None else _parse_int(r.get("is_adjust")), "source": src, "data_version": ver})
    return out


def _rows_to_arrow_table(dataset: str, rows: list[dict[str, Any]]) -> pa.Table:
    spec_def = _SPEC_DEF_BY_DATASET[dataset]
    pk_cols, sort_cols = spec_def["primary_key"], spec_def["sort_keys"]
    nn_cols, seen_pk = tuple(dict.fromkeys((*pk_cols, *spec_def["not_null_columns"]))), set()
    for row in rows:
        if bad := [c for c in nn_cols if row.get(c) is None]:
            raise ValueError(f"NULL mandatory columns {bad} in {dataset}")
        pk = tuple(row[c] for c in pk_cols)
        if pk in seen_pk:
            raise ValueError(f"Duplicate primary key in {dataset}: {pk!r}")
        seen_pk.add(pk)
    order_cols = tuple(dict.fromkeys((*sort_cols, *pk_cols)))
    rows_sorted = sorted(rows, key=lambda r: tuple(r[c] for c in order_cols))
    schema = pa.schema([pa.field(col, _ARROW_TYPES[dtype]) for col, dtype in spec_def["columns"]])
    return pa.Table.from_arrays([pa.array([r.get(col) for r in rows_sorted], type=_ARROW_TYPES[dtype]) for col, dtype in spec_def["columns"]], schema=schema)


def extract_chunk(cfg: Mapping[str, Any], *, backend: JqTier4Backend | None = None) -> tuple[pa.Table, dict[str, Any]]:
    """Extract, normalize, and PIT-validate one Tier 4 chunk into a typed Arrow table + audit counters."""
    dataset = str(cfg["dataset"])
    if dataset not in _SPEC_DEF_BY_DATASET:
        raise ValueError(f"Unsupported Tier 4 dataset: {dataset!r}")
    client, stats = backend or _LiveJqBackend(), _Stats()
    if dataset == "alt.macro_indicator_events": rows = _extract_macro(client, cfg, stats)
    elif dataset == "alt.derivatives_index_futures_1d": rows = _extract_index_futures(client, cfg, stats)
    elif dataset == "alt.derivatives_option_daily_1d": rows = _extract_option_daily(client, cfg, stats)
    else: rows = _extract_stk_event(dataset, client, cfg, stats)
    table = _rows_to_arrow_table(dataset, rows)
    return table, {"rows": int(table.num_rows), "api_calls": stats.api_calls, "api_raw_rows": stats.api_raw_rows, "quarantined_rows": stats.quarantined_rows}


def run_remote_chunk(config_path: Path, *, backend: JqTier4Backend | None = None) -> dict[str, Any]:
    """Self-contained JoinQuant remote entry point: write Parquet + ``.result.json`` sidecar."""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    chunk_id, task_prefix = str(cfg["chunk_id"]), str(cfg.get("task_prefix", ""))
    canonical_cfg = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_dir = Path(cfg["output_dir"]) if cfg.get("output_dir") else cfg_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path, res_path = out_dir / f"{task_prefix}{chunk_id}.parquet", out_dir / f"{task_prefix}{chunk_id}.result.json"
    table, meta = extract_chunk(cfg, backend=backend)
    pq.write_table(table, pq_path)
    sidecar = {"dataset": str(cfg["dataset"]), "chunk_id": chunk_id, "config_sha256": hashlib.sha256(canonical_cfg).hexdigest(), "sha256": hashlib.sha256(pq_path.read_bytes()).hexdigest(), "parquet_file": pq_path.name, **meta}
    res_path.write_text(json.dumps(sidecar, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return sidecar


def _year_windows(start_d: date, end_d: date, step: int) -> list[tuple[str, date, date]]:
    return [(f"{yr}" if step == 1 else f"{yr}_{min(yr + step - 1, end_d.year)}", max(start_d, date(yr, 1, 1)), min(end_d, date(yr + step - 1, 12, 31))) for yr in range(start_d.year, end_d.year + 1, step)]


def _month_windows(start_d: date, end_d: date) -> list[tuple[str, date, date]]:
    out, yr, mo = [], start_d.year, start_d.month
    while (yr, mo) <= (end_d.year, end_d.month):
        out.append((f"{yr:04d}_{mo:02d}", max(start_d, date(yr, mo, 1)), min(end_d, date(yr, mo, calendar.monthrange(yr, mo)[1]))))
        yr, mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
    return out


def build_tier4_window_configs(work_dir: Path, *, end_date: date = date(2026, 12, 14), datasets: Sequence[str] | None = None, source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION, page_size: int = DEFAULT_PAGE_SIZE) -> dict[str, Any]:
    """Build ``WindowConfig`` plans aligned with Contract §6.2 for Tier 4 native ``alt.*`` tables."""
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
        elif ds == "alt.macro_indicator_events":
            for tbl in MACRO_SOURCE_TABLES:
                slug, s_d = tbl.lower().removeprefix("mac_"), (date(2005, 1, 1) if tbl == "MAC_LEND_RATE" else date(2007, 1, 1))
                for cid, ws, we in _year_windows(s_d, end_date, 1):
                    _add(f"{slug}_{cid}", ws, we, source_table=tbl, page_size=eff_page_size)
        elif ds == "alt.derivatives_index_futures_1d":
            for root in INDEX_FUTURES_ROOTS:
                for cid, ws, we in _year_windows(INDEX_FUTURES_START[root], end_date, 1):
                    _add(f"{root.lower()}_{cid}", ws, we, product_root=root)
        else:
            for cid, ws, we in _month_windows(date(2015, 2, 9), end_date):
                _add(cid, ws, we, page_size=eff_page_size)
        configs[ds] = WindowConfig(dataset=ds, task_prefix=prefix, remote_extractor=REMOTE_EXTRACTOR_NAME, work_dir=Path(work_dir), chunks=tuple(chunks), expected_columns=exp_cols)
    return configs


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone remote CLI: ``python3 jq_gapfill_tier4.py --config <chunk.config.json>``."""
    parser = argparse.ArgumentParser(description="Standalone JoinQuant Tier 4 chunk extractor.")
    parser.add_argument("--config", type=Path, required=True)
    print(json.dumps(run_remote_chunk(parser.parse_args(argv).config), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
