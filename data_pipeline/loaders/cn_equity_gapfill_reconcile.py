"""Declarative read-only overlap reconciler for CN equity 20-year gap-fill DuckDB tables."""
from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from data_pipeline.loaders.cn_equity_gapfill_specs import normalize_table_ref
from utils.bars.catalog import identifier
from utils.data_store import connect_read_only

ColMapping = str | tuple[str, str]
NORTHBOUND_QUARTERLY_CUTOFF = "2024-08-17"
NORTHBOUND_VERIFIED_QUARTERLY_PUB_DATES: Mapping[str, str] = MappingProxyType({
    "2024-09-30": "2024-10-15",
    "2024-12-31": "2025-01-08",
    "2025-03-31": "2025-04-08",
    "2025-06-30": "2025-07-08",
    "2025-09-30": "2025-10-15",
    "2025-12-31": "2026-01-09",
    "2026-03-31": "2026-04-10",
    "2026-06-30": "2026-07-08",
    "2026-09-30": "2026-10-14",
})
_ASCII_WS = " \t\n\r\x0b\x0c"
_ASCII_WS_SQL = "' ' || chr(9) || chr(10) || chr(11) || chr(12) || chr(13)"
_TRIM_WS = _ASCII_WS + "\u3000"
_TRIM_WS_SQL = _ASCII_WS_SQL + " || chr(12288)"
_OPTION_SOURCE_FILTER = "LOWER(CAST(\"source_table\" AS VARCHAR)) LIKE '%opt%' AND LOWER(CAST(\"source_table\" AS VARCHAR)) NOT LIKE '%future%'"
_OPTION_JSON_QUOTE_SOURCE_FILTER = "LOWER(TRIM(CAST(\"source_table\" AS VARCHAR))) = 'jy.opt_dailyquote'"
_FUTURES_SOURCE_FILTER = "LOWER(CAST(\"source_table\" AS VARCHAR)) LIKE '%sif_financefuturequote%'"
_MACRO_ALLOWED_SOURCE_SQL = (
    "CASE WHEN UPPER(TRIM(CAST(\"source_table\" AS VARCHAR))) IN ('MACRO.MAC_LEND_RATE', 'MAC_LEND_RATE') THEN 'macro.MAC_LEND_RATE' "
    "WHEN UPPER(TRIM(CAST(\"source_table\" AS VARCHAR))) IN ('MACRO.MAC_STATS_REPORT_CALENDAR', 'MAC_STATS_REPORT_CALENDAR') THEN 'macro.MAC_STATS_REPORT_CALENDAR' END"
)
_MACRO_CAL_DT_RE = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]{1,6})?)?(Z|[+-][0-9]{2}:?[0-9]{2})?$"
_MACRO_CAL_TZ_RE = r"(Z|[+-][0-9]{2}:?[0-9]{2})$"
_INDEX_FUTURES_JSON_VALS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "money", "open_interest")
_OPTION_JSON_QUOTE_COLS: tuple[tuple[str, str], ...] = (
    ("open", "OpenPrice"),
    ("high", "HighPrice"),
    ("low", "LowPrice"),
    ("close", "ClosePrice"),
    ("settle_price", "SettlePrice"),
    ("volume", "Volume"),
    ("open_interest", "OpenInterest"),
)
_DIVIDEND_I1_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("board_plan", "dividend_board_plan_future_field_leak",
     ("shareholders_plan_pub_date", "implementation_pub_date", "bonus_cancel_pub_date", "registration_date", "ex_dividend_date", "bonus_date", "bonus_amount_rmb")),
    ("shareholders_plan", "dividend_shareholders_plan_future_field_leak",
     ("implementation_pub_date", "bonus_cancel_pub_date", "registration_date", "ex_dividend_date", "bonus_date", "bonus_amount_rmb")),
    ("cancel", "dividend_cancel_execution_field_leak",
     ("implementation_pub_date", "registration_date", "ex_dividend_date", "bonus_date", "bonus_amount_rmb")),
)
JQ_FACTOR_56_COLUMNS: tuple[str, ...] = tuple(
    "ACCA DEGM DSRI GMI LVGI MAC120 OperatingCycle PEG SGI VOL10 book_to_price_ratio cash_earnings_to_price_ratio "
    "cash_flow_to_price_ratio cash_rate_of_sales cfo_to_ev cube_of_size current_ratio debt_to_asset_ratio "
    "earnings_to_price_ratio earnings_yield eps_ttm equity_to_asset_ratio financing_cash_growth_rate fixed_asset_ratio "
    "goods_service_cash_to_operating_revenue_ttm gross_income_ratio margin_stability net_asset_per_share "
    "net_operate_cash_flow_per_share net_operate_cash_flow_to_asset net_operate_cash_flow_to_total_liability "
    "net_operate_cash_flow_ttm net_operate_cashflow_growth_rate net_operating_cash_flow_coverage net_profit_growth_rate "
    "net_profit_ratio net_profit_to_total_operate_revenue_ttm np_parent_company_owners_growth_rate "
    "operating_profit_growth_rate operating_profit_to_operating_revenue operating_revenue_growth_rate "
    "operating_revenue_per_share_ttm predicted_earnings_to_price_ratio quick_ratio roa_ttm roe_ttm roic_ttm "
    "sales_to_price_ratio sharpe_ratio_120 sharpe_ratio_20 sharpe_ratio_60 total_asset_growth_rate "
    "total_asset_turnover_rate total_profit_growth_rate natural_log_of_market_cap net_asset_growth_rate".split()
)


def _col_pair(item: ColMapping) -> tuple[str, str]:
    pair = (item, item) if isinstance(item, str) else item
    if len(pair) != 2:
        raise ValueError(f"Column mapping must be str or (target_col, legacy_col): {item!r}")
    identifier(pair[0])
    identifier(pair[1])
    return pair[0], pair[1]


def _sql_ref(ref: str) -> str:
    schema, table = normalize_table_ref(ref)
    return f"{identifier(schema)}.{identifier(table)}"


def _table_col_types(conn: duckdb.DuckDBPyConnection, ref: str) -> dict[str, str]:
    schema, table = normalize_table_ref(ref)
    rows = conn.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_catalog = current_database() AND table_schema = ? AND table_name = ?",
        [schema, table],
    ).fetchall()
    return {str(name).lower(): str(dtype).upper() for name, dtype in rows}


def _norm_str_sql(expr: str) -> str:
    return f"CASE WHEN {expr} IS NULL THEN NULL ELSE TRIM(CAST({expr} AS VARCHAR), {_TRIM_WS_SQL}) END"


def _nonempty_str_sql(expr: str) -> str:
    return f"NULLIF({_norm_str_sql(expr)}, '')"


def _key_sql(col: str, date_col: str | None, col_types: Mapping[str, str], *, coalesce_empty: bool = False) -> str:
    quoted = identifier(col)
    if col == date_col or col_types.get(col.lower(), "").startswith(("DATE", "TIMESTAMP")):
        expr = f"CAST({quoted} AS DATE)"
        return f"COALESCE(CAST({expr} AS VARCHAR), '')" if coalesce_empty else expr
    expr = _norm_str_sql(quoted)
    return f"COALESCE({expr}, '')" if coalesce_empty else expr


def _norm_key(val: Any) -> Any:
    """Convert SQL-normalized key scalars for pandas merge without extra whitespace stripping."""
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return None
    if isinstance(val, (pd.Timestamp, datetime)):
        return val.date().isoformat()
    return val.isoformat() if isinstance(val, date) else str(val)


def _norm_val(val: Any, *, sentinel_date_null: bool = False) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return None
    if isinstance(val, (pd.Timestamp, datetime, date)):
        d = val.date() if isinstance(val, (pd.Timestamp, datetime)) else val
        return None if (sentinel_date_null and d.year >= 2100) else d.isoformat()
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return str(int(val)) if float(val).is_integer() else float(val)
    if isinstance(val, str):
        text = val.strip(_TRIM_WS)
        return None if (sentinel_date_null and len(text) >= 10 and text[:4].isdigit() and int(text[:4]) >= 2100) else text
    return val


def _parse_bool(val: Any) -> bool | None:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)) and val in (0, 1):
        return bool(val)
    if isinstance(val, (float, np.floating)):
        if val == 0.0:
            return False
        if val == 1.0:
            return True
        return None
    if isinstance(val, str) and (low := val.strip(_TRIM_WS).lower()) in ("true", "1", "t", "yes", "false", "0", "f", "no"):
        return low in ("true", "1", "t", "yes")
    return None


@dataclass(frozen=True)
class ReconcileSpec:
    """Declarative read-only overlap reconciliation rule for one gap-fill table."""

    target_table: str
    legacy_table: str
    overlap_start: str | None
    overlap_end: str | None
    join_keys: tuple[ColMapping, ...]
    value_columns: tuple[ColMapping, ...] = ()
    bool_columns: tuple[ColMapping, ...] = ()
    min_recall: float = 0.995
    rtol: float = 1e-4
    atol: float = 1e-6
    require_unique_keys: bool = True
    exact_columns: tuple[ColMapping, ...] = ()
    date_column: ColMapping | None = None
    min_within_tol_ratio: float = 0.995
    min_bool_match_ratio: float = 0.9999
    min_exact_match_ratio: float = 0.995
    special_check: str | None = None
    sample_dates: int | None = None
    sample_instruments: int | None = None
    name: str | None = None
    secondary_legacy_table: str | None = None
    require_exact_key_set: bool = False
    strict_null_parity: bool = False
    column_rtols: tuple[tuple[str, float], ...] = ()
    column_min_ratios: tuple[tuple[str, float], ...] = ()
    coalesce_empty_key_columns: tuple[str, ...] = ()
    target_eq_filters: tuple[tuple[str, str], ...] = ()
    legacy_not_null_filters: tuple[str, ...] = ()
    legacy_eq_filters: tuple[tuple[str, str], ...] = ()
    penalize_target_null_when_legacy_non_null: bool = False

    def __post_init__(self) -> None:
        normalize_table_ref(self.target_table)
        normalize_table_ref(self.legacy_table)
        if self.secondary_legacy_table:
            normalize_table_ref(self.secondary_legacy_table)
        if not self.join_keys:
            raise ValueError("ReconcileSpec requires non-empty join_keys")
        for group in (self.join_keys, self.value_columns, self.bool_columns, self.exact_columns):
            for item in group:
                _col_pair(item)
        target_join_keys = {_col_pair(item)[0] for item in self.join_keys}
        for col in self.coalesce_empty_key_columns:
            if not isinstance(col, str) or col not in target_join_keys:
                raise ValueError(f"Invalid coalesce_empty_key_columns entry {col!r}: not in target join_keys")
        for fname, filters in (("target_eq_filters", self.target_eq_filters), ("legacy_eq_filters", self.legacy_eq_filters)):
            if not isinstance(filters, tuple):
                raise ValueError(f"Invalid {fname}: expected tuple of (col, value) pairs")
            for item in filters:
                if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str) or not isinstance(item[1], str):
                    raise ValueError(f"Invalid {fname} entry: {item!r}")
                identifier(item[0])
        for col in self.legacy_not_null_filters:
            if not isinstance(col, str):
                raise ValueError(f"Invalid legacy_not_null_filters entry: {col!r}")
            identifier(col)
        if self.date_column is not None:
            _col_pair(self.date_column)
        ratios = (self.min_recall, self.min_within_tol_ratio, self.min_bool_match_ratio, self.min_exact_match_ratio)
        if any(not (0.0 <= r <= 1.0) for r in ratios) or self.rtol < 0.0 or self.atol < 0.0:
            raise ValueError("Invalid ReconcileSpec tolerance or ratio bounds")

    @property
    def label(self) -> str:
        return self.name or self.target_table

    def resolved_date_pair(self) -> tuple[str, str] | None:
        if self.date_column is not None:
            return _col_pair(self.date_column)
        if self.overlap_start is None and self.overlap_end is None:
            return None
        for item in self.join_keys:
            t_col, l_col = _col_pair(item)
            if "date" in t_col.lower() or "date" in l_col.lower():
                return t_col, l_col
        raise ValueError(f"Spec {self.label!r} sets overlap dates without a resolvable date_column")


@dataclass(frozen=True)
class ReconcileReport:
    """Structured JSON-serializable reconciliation result for one spec."""

    spec_name: str
    target_table: str
    legacy_table: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    target_rows: int = 0
    legacy_rows: int = 0
    target_distinct_keys: int = 0
    legacy_distinct_keys: int = 0
    matched_keys: int = 0
    key_recall: float = 0.0
    value_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    bool_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    exact_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    special_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _where_sql(
    col: str | None, start: str | None, end: str | None, extras: Sequence[str] = (), extra_params: Sequence[Any] = (),
) -> tuple[str, list[Any]]:
    clauses, params = list(extras), list(extra_params)
    if col is not None:
        for op, bound in ((">=", start), ("<=", end)):
            if bound is not None:
                clauses.append(f"CAST({identifier(col)} AS DATE) {op} CAST(? AS DATE)")
                params.append(bound)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), params


def _domain_extras(special: str | None, cols: Mapping[str, str], *, include_dividend_stage: bool) -> list[str]:
    rules = (
        (special == "fund_a_share" and "is_a_share" in cols, "is_a_share = TRUE"),
        (special == "index_futures", 'REGEXP_MATCHES(UPPER(CAST("contract_id" AS VARCHAR)), \'^(IF|IH|IC|IM)\')'),
        (special == "option_daily" and "exchange_code" in cols, 'UPPER("exchange_code") IN (\'XSHG\',\'XSHE\',\'CCFX\')'),
        (include_dividend_stage and special == "dividend_i1" and "lifecycle_stage" in cols, '"lifecycle_stage" = \'implementation\''),
    )
    return [expr for active, expr in rules if active]


def _date_col_sql(expr: str, dtype: str) -> str:
    return f"CAST({expr} AS DATE)" if dtype.startswith(("DATE", "TIMESTAMP")) else f"CAST({_nonempty_str_sql(expr)} AS DATE)"


def _legacy_lifecycle_clause(
    legacy_conn: duckdb.DuckDBPyConnection, l_types: Mapping[str, str], l_inst_col: str | None, l_date_col: str | None,
) -> str | None:
    if l_inst_col is None or l_date_col is None or l_inst_col.lower() not in l_types or l_date_col.lower() not in l_types:
        return None
    sm_types = _table_col_types(legacy_conn, "main.security_master")
    if not {"stock_code", "start_date", "end_date"} <= set(sm_types):
        return None
    sm_code = _norm_str_sql('_sm."stock_code"')
    l_code = _norm_str_sql(f"_l.{identifier(l_inst_col)}")
    l_dt = _date_col_sql(f"_l.{identifier(l_date_col)}", l_types[l_date_col.lower()])
    sm_start = _date_col_sql('_sm."start_date"', sm_types["start_date"])
    sm_end = _date_col_sql('_sm."end_date"', sm_types["end_date"])
    return (
        'EXISTS (SELECT 1 FROM "main"."security_master" AS _sm '
        f"WHERE {sm_code} = {l_code} "
        f"AND {l_dt} >= {sm_start} "
        f"AND ({sm_end} IS NULL OR {sm_end} >= DATE '2100-01-01' OR {l_dt} <= {sm_end}))"
    )


def _project_branch(
    table_sql: str, src_types: Mapping[str, str], other_types: Mapping[str, str], proj_cols: Sequence[str],
    val_cols: set[str], bool_cols: set[str], *, synth_dividend_stage: bool, where_clause: str = "",
) -> str:
    exprs: list[str] = []
    for col in proj_cols:
        if col.lower() in src_types:
            exprs.append(identifier(col))
        elif synth_dividend_stage and col == "lifecycle_stage":
            exprs.append("'implementation'::VARCHAR AS \"lifecycle_stage\"")
        else:
            dtype = other_types.get(col.lower()) or ("DOUBLE" if col in val_cols else ("BOOLEAN" if col in bool_cols else "VARCHAR"))
            exprs.append(f"NULL::{dtype} AS {identifier(col)}")
    return f"SELECT {', '.join(exprs)} FROM {table_sql}" + (f" WHERE {where_clause}" if where_clause else "")


def _is_str_col(col: str, types: Mapping[str, str]) -> bool:
    cl = col.lower()
    return cl in ("trading_code", "contract_id", "exchange_code") or "CHAR" in types.get(cl, "") or "TEXT" in types.get(cl, "")


def _build_option_json_legacy_from(
    p_sub: str, p_types: Mapping[str, str], sec: str, s_types: Mapping[str, str],
) -> tuple[str, dict[str, str]]:
    """Project option daily quotes and contract metadata from legacy ``details_json`` via ``InnerCode``."""
    p_vals = ", ".join(
        f'TRY_CAST(json_extract_string("details_json", \'$.{jk}\') AS DOUBLE) AS {identifier(col)}'
        for col, jk in _OPTION_JSON_QUOTE_COLS
    )
    p_val_names = ", ".join(identifier(col) for col, _ in _OPTION_JSON_QUOTE_COLS)
    p_run_sel = ', "run_id"' if "run_id" in p_types else ""
    p_qualify = ' QUALIFY "run_id" IS NOT DISTINCT FROM MAX("run_id") OVER (PARTITION BY "_inner_code", "event_date")' if "run_id" in p_types else ""
    inner_expr = _nonempty_str_sql('json_extract_string("details_json", \'$.InnerCode\')')
    p_sql = (
        f'(SELECT "_inner_code", "event_date", {p_val_names} FROM ('
        f'SELECT {inner_expr} AS "_inner_code", CAST("event_date" AS DATE) AS "event_date", {p_vals}{p_run_sel} '
        f'FROM {p_sub} _op_src) _op0{p_qualify}) p'
    )
    c_run_sel = ', "run_id"' if "run_id" in s_types else ""
    c_qualify = ' QUALIFY "run_id" IS NOT DISTINCT FROM MAX("run_id") OVER (PARTITION BY "_inner_code")' if "run_id" in s_types else ""
    c_ex = _nonempty_str_sql('json_extract_string("details_json", \'$.Exchange\')')
    c_cc = _nonempty_str_sql('json_extract_string("details_json", \'$.ContractCode\')')
    c_tc = _nonempty_str_sql('json_extract_string("details_json", \'$.TradingCode\')')
    c_sql = (
        '(SELECT "_inner_code", ANY_VALUE("_ex") AS "_ex", ANY_VALUE("_cc") AS "_cc", '
        'ANY_VALUE("_tc") AS "_tc", ANY_VALUE("exercise_price") AS "exercise_price" FROM ('
        'SELECT "_inner_code", "_ex", "_cc", "_tc", "exercise_price" FROM ('
        f'SELECT {inner_expr} AS "_inner_code", {c_ex} AS "_ex", {c_cc} AS "_cc", {c_tc} AS "_tc", '
        f'TRY_CAST(json_extract_string("details_json", \'$.StrikePrice\') AS DOUBLE) AS "exercise_price"{c_run_sel} '
        f'FROM {sec}) _oc0 WHERE "_inner_code" IS NOT NULL{c_qualify}) _oc1 GROUP BY "_inner_code") c'
    )
    cid_case = (
        'CASE c."_ex" '
        "WHEN '83' THEN CASE WHEN c.\"_cc\" IS NOT NULL THEN c.\"_cc\" || '.XSHG' END "
        "WHEN '90' THEN CASE WHEN c.\"_cc\" IS NOT NULL THEN c.\"_cc\" || '.XSHE' END "
        "WHEN '51' THEN CASE WHEN c.\"_tc\" IS NOT NULL THEN c.\"_tc\" || '.CCFX' END "
        'END AS "contract_id"'
    )
    ex_case = 'CASE c."_ex" WHEN \'83\' THEN \'XSHG\' WHEN \'90\' THEN \'XSHE\' WHEN \'51\' THEN \'CCFX\' END AS "exchange_code"'
    p_cols = ", ".join(f"p.{identifier(col)}" for col, _ in _OPTION_JSON_QUOTE_COLS)
    sql = f'(SELECT {cid_case}, {ex_case}, p."event_date", {p_cols}, c."exercise_price" FROM {p_sql} LEFT JOIN {c_sql} ON p."_inner_code" = c."_inner_code") AS _lsrc'
    eff_types = {"contract_id": "VARCHAR", "exchange_code": "VARCHAR", "event_date": "DATE", **{col: "DOUBLE" for col, _ in _OPTION_JSON_QUOTE_COLS}, "exercise_price": "DOUBLE"}
    return sql, eff_types


def _build_option_legacy_from(
    prim: str, p_types: dict[str, str], sec: str | None, s_types: dict[str, str], l_cols: Sequence[str],
    val_cols: Collection[str] = (),
) -> tuple[str, dict[str, str]]:
    if "details_json" in p_types and "contract_id" not in p_types and "code" not in p_types and sec is not None and "details_json" in s_types:
        p_json_sub = f"(SELECT * FROM {prim} WHERE {_OPTION_JSON_QUOTE_SOURCE_FILTER})" if "source_table" in p_types else prim
        return _build_option_json_legacy_from(p_json_sub, p_types, sec, s_types)
    p_sub = f"(SELECT * FROM {prim} WHERE {_OPTION_SOURCE_FILTER})" if "source_table" in p_types else prim
    p_standalone = f"{p_sub} AS _pbase" if "source_table" in p_types else prim
    use_code = "code" in p_types and "code" in s_types
    cid_m_key = "trading_code" if "trading_code" in s_types else ("contract_id" if "contract_id" in s_types else None)
    use_cid = "contract_id" in p_types and cid_m_key is not None
    out_cols = list(dict.fromkeys((*l_cols, *(("exchange_code",) if "exchange_code" in (p_types | s_types) else ()))))
    meta_cols = [c for c in dict.fromkeys((*out_cols, "trading_code", "exchange_code")) if c.lower() in s_types]
    if sec is None or not s_types or not (use_code or use_cid) or not meta_cols:
        _reject_bool_value_cols(set(val_cols), p_types)
        return p_standalone, dict(p_types)
    out_col_names = {o.lower() for o in out_cols}
    _reject_bool_value_cols({c for c in val_cols if c.lower() in out_col_names}, p_types, s_types)
    meta_aggs = ", ".join(f"ANY_VALUE({_nonempty_str_sql(identifier(c)) if _is_str_col(c, s_types) else identifier(c)}) AS {identifier(c)}" for c in meta_cols)
    joins, aliases = [], []
    if use_code:
        k, p_code = _nonempty_str_sql('"code"'), _nonempty_str_sql('p."code"')
        joins.append(f'LEFT JOIN (SELECT {k} AS "_m_key", {meta_aggs} FROM {sec} WHERE {k} IS NOT NULL GROUP BY 1) mc ON {p_code} = mc."_m_key"')
        aliases.append("mc")
    if use_cid and cid_m_key is not None:
        k, p_cid = _nonempty_str_sql(identifier(cid_m_key)), _nonempty_str_sql('p."contract_id"')
        guard = ' AND mc."_m_key" IS NULL' if use_code else ""
        joins.append(f'LEFT JOIN (SELECT {k} AS "_m_key", {meta_aggs} FROM {sec} WHERE {k} IS NOT NULL GROUP BY 1) mt ON {p_cid} = mt."_m_key"{guard}')
        aliases.append("mt")
    select_exprs: list[str] = []
    for col in out_cols:
        cl = col.lower()
        if cl == "contract_id":
            cands = [*((_nonempty_str_sql('p."contract_id"'),) if "contract_id" in p_types else ()), *(f'{a}."trading_code"' for a in aliases if "trading_code" in s_types), *(f'{a}."contract_id"' for a in aliases if "contract_id" in s_types), *((_nonempty_str_sql('p."code"'),) if "code" in p_types else ())]
        else:
            p_expr = [_nonempty_str_sql(f"p.{identifier(col)}") if _is_str_col(col, p_types) else f"p.{identifier(col)}"] if cl in p_types else []
            cands = [*p_expr, *([f"{a}.{identifier(col)}" for a in aliases] if cl in s_types else [])]
        if cands:
            select_exprs.append((f"COALESCE({', '.join(cands)})" if len(cands) > 1 else cands[0]) + f" AS {identifier(col)}")
    return f"(SELECT {', '.join(select_exprs)} FROM {p_sub} p {' '.join(joins)}) AS _lsrc", {**s_types, **p_types, "contract_id": "VARCHAR"}


def _sql_coalesce(cands: Sequence[str], fallback: str) -> str:
    return f"COALESCE({', '.join(cands)})" if len(cands) > 1 else (cands[0] if cands else fallback)


def _build_macro_legacy_from(prim: str, p_types: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    """Project eligible Option-A macro rows from legacy JSON, latest-``run_id`` deduplicated."""
    j = "details_json" in p_types
    rid_expr = _sql_coalesce([*(('TRY_CAST("source_record_id" AS BIGINT)',) if "source_record_id" in p_types else ()), *(("TRY_CAST(json_extract_string(\"details_json\", '$.id') AS BIGINT)",) if j else ())], "CAST(NULL AS BIGINT)")
    fallback_d = _sql_coalesce([*(('TRY_CAST(SUBSTR(TRIM(CAST("event_date" AS VARCHAR)), 1, 10) AS DATE)',) if "event_date" in p_types else ()), *(('TRY_CAST(SUBSTR(TRIM(CAST("availability_date" AS VARCHAR)), 1, 10) AS DATE)',) if "availability_date" in p_types else ()), *(('TRY_CAST(SUBSTR(TRIM(CAST("pub_date" AS VARCHAR)), 1, 10) AS DATE)',) if "pub_date" in p_types else ())], "CAST(NULL AS DATE)")
    lend_d = _sql_coalesce([*(("TRY_CAST(SUBSTR(TRIM(json_extract_string(\"details_json\", '$.day')), 1, 10) AS DATE)",) if j else ()), fallback_d], "CAST(NULL AS DATE)")
    if j:
        raw_rd = "TRIM(json_extract_string(\"details_json\", '$.report_date'))"
        cal_d = (
            f"CASE WHEN REGEXP_MATCHES({raw_rd}, '{_MACRO_CAL_DT_RE}') THEN "
            f"(CASE WHEN REGEXP_MATCHES({raw_rd}, '{_MACRO_CAL_TZ_RE}') "
            f"THEN CAST((TRY_CAST({raw_rd} AS TIMESTAMPTZ) AT TIME ZONE 'UTC') + INTERVAL 8 HOUR AS DATE) "
            f"ELSE TRY_CAST(SUBSTR({raw_rd}, 1, 10) AS DATE) END) ELSE NULL END"
        )
    else:
        cal_d = fallback_d
    day_expr = f"CASE WHEN {_MACRO_ALLOWED_SOURCE_SQL} = 'macro.MAC_LEND_RATE' THEN {lend_d} ELSE {cal_d} END"
    val_expr = _sql_coalesce([*(("TRY_CAST(json_extract_string(\"details_json\", '$.interest_rate') AS DOUBLE)",) if j else ()), *(('TRY_CAST("value" AS DOUBLE)',) if "value" in p_types else ())], "CAST(NULL AS DOUBLE)")
    run_sel = ', "run_id"' if "run_id" in p_types else ""
    qualify = ' QUALIFY "run_id" IS NOT DISTINCT FROM MAX("run_id") OVER (PARTITION BY "source_table", "source_record_id", "indicator_id")' if "run_id" in p_types else ""
    sql = (
        f'(SELECT "source_table", "source_record_id", "indicator_id", "event_date", "pub_date", "value" FROM ('
        f'SELECT "source_table", "source_record_id", "indicator_id", "event_date", "pub_date", "value" FROM ('
        f'SELECT {_MACRO_ALLOWED_SOURCE_SQL} AS "source_table", {rid_expr} AS "source_record_id", '
        f"CASE WHEN {_MACRO_ALLOWED_SOURCE_SQL} = 'macro.MAC_LEND_RATE' THEN 'interest_rate' ELSE 'report_calendar' END AS \"indicator_id\", "
        f'{day_expr} AS "event_date", {day_expr} AS "pub_date", {val_expr} AS "value"{run_sel} '
        f'FROM {prim} WHERE {_MACRO_ALLOWED_SOURCE_SQL} IS NOT NULL) _m0{qualify}) _m1 '
        f'WHERE "pub_date" IS NOT NULL AND "pub_date" >= DATE \'1990-01-01\') AS _lsrc'
    )
    return sql, {"source_table": "VARCHAR", "source_record_id": "BIGINT", "indicator_id": "VARCHAR", "event_date": "DATE", "pub_date": "DATE", "value": "DOUBLE"}


def _build_index_futures_json_legacy_from(prim: str, p_types: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    """Project index futures daily quotes from legacy ``details_json``, latest-``run_id`` deduplicated."""
    val_sel = ", ".join(
        f'TRY_CAST(json_extract_string("details_json", \'$.{c}\') AS DOUBLE) AS {identifier(c)}'
        for c in _INDEX_FUTURES_JSON_VALS
    )
    out_cols = '"contract_id", "event_date", ' + ", ".join(identifier(c) for c in _INDEX_FUTURES_JSON_VALS)
    run_sel = ', "run_id"' if "run_id" in p_types else ""
    qualify = ' QUALIFY "run_id" IS NOT DISTINCT FROM MAX("run_id") OVER (PARTITION BY "contract_id", "event_date")' if "run_id" in p_types else ""
    cid_expr = _nonempty_str_sql('json_extract_string("details_json", \'$.code\')')
    sql = (
        f'(SELECT {out_cols} FROM ('
        f'SELECT {cid_expr} AS "contract_id", CAST("event_date" AS DATE) AS "event_date", {val_sel}{run_sel} '
        f'FROM {prim}) _f0{qualify}) AS _lsrc'
    )
    return sql, {"contract_id": "VARCHAR", "event_date": "DATE", **{c: "DOUBLE" for c in _INDEX_FUTURES_JSON_VALS}}


def _reject_bool_value_cols(val_cols: set[str], *type_maps: Mapping[str, str]) -> None:
    for col in sorted(val_cols):
        if any(tm.get(col.lower()) == "BOOLEAN" for tm in type_maps):
            raise ValueError(f"Boolean dtype not allowed in numeric column: {col!r}")


def _build_legacy_from(
    legacy_conn: duckdb.DuckDBPyConnection, spec: ReconcileSpec, l_cols: Sequence[str],
    required_keys: set[str], val_cols: set[str], bool_cols: set[str],
) -> tuple[str, list[str], dict[str, str], tuple[str, ...], frozenset[str]]:
    prim, p_types = _sql_ref(spec.legacy_table), _table_col_types(legacy_conn, spec.legacy_table)
    sec = _sql_ref(spec.secondary_legacy_table) if spec.secondary_legacy_table else None
    s_types = _table_col_types(legacy_conn, spec.secondary_legacy_table) if spec.secondary_legacy_table else {}
    if spec.special_check == "macro_i1":
        _reject_bool_value_cols(val_cols, p_types)
        from_sql, eff_types = _build_macro_legacy_from(prim, p_types)
        return from_sql, [], eff_types, (), frozenset()
    if spec.special_check == "option_daily":
        from_sql, eff_types = _build_option_legacy_from(prim, p_types, sec, s_types, l_cols, val_cols)
        return from_sql, _domain_extras(spec.special_check, eff_types, include_dividend_stage=True), eff_types, (), frozenset()
    if spec.special_check == "index_futures" and "details_json" in p_types and "contract_id" not in p_types:
        from_sql, eff_types = _build_index_futures_json_legacy_from(prim, p_types)
        return from_sql, _domain_extras(spec.special_check, eff_types, include_dividend_stage=True), eff_types, (), frozenset({"open_interest"})
    is_div = spec.special_check == "dividend_i1"
    req_check = {c.lower() for c in required_keys} - ({"lifecycle_stage"} if is_div else set())
    if sec is not None and s_types and req_check <= set(p_types) and req_check <= set(s_types):
        _reject_bool_value_cols(val_cols, p_types, s_types)
        p_sql = _project_branch(prim, p_types, s_types, l_cols, val_cols, bool_cols, synth_dividend_stage=is_div)
        sec_where = _FUTURES_SOURCE_FILTER if (spec.special_check == "index_futures" and "source_table" in s_types) else ""
        s_sql = _project_branch(sec, s_types, p_types, l_cols, val_cols, bool_cols, synth_dividend_stage=is_div, where_clause=sec_where)
        eff_types = {**s_types, **p_types, **({"lifecycle_stage": "VARCHAR"} if is_div else {})}
        per_src = (f"({p_sql}) AS _lp", f"({s_sql}) AS _ls")
        return f"({p_sql} UNION {s_sql}) AS _lsrc", _domain_extras(spec.special_check, eff_types, include_dividend_stage=True), eff_types, per_src, frozenset()
    _reject_bool_value_cols(val_cols, p_types)
    eff_types = dict(p_types)
    if is_div and "lifecycle_stage" not in eff_types:
        prim = f"(SELECT *, 'implementation'::VARCHAR AS \"lifecycle_stage\" FROM {prim}) AS _dp"
        eff_types["lifecycle_stage"] = "VARCHAR"
    return prim, _domain_extras(spec.special_check, eff_types, include_dividend_stage=True), eff_types, (), frozenset()


def _count_total_and_distinct(
    conn: duckdb.DuckDBPyConnection, from_sql: str, key_cols: Sequence[str], date_col: str | None,
    col_types: Mapping[str, str], where_sql: str, params: list[Any], *, coalesce_cols: set[str] | frozenset[str] = frozenset(),
) -> tuple[int, int]:
    exprs = ", ".join(_key_sql(col, date_col, col_types, coalesce_empty=(col in coalesce_cols)) for col in key_cols)
    row = conn.execute(
        f"SELECT (SELECT COUNT(*) FROM {from_sql}{where_sql}), (SELECT COUNT(*) FROM (SELECT DISTINCT {exprs} FROM {from_sql}{where_sql}) AS _d)",
        [*params, *params],
    ).fetchone()
    return int(row[0]), int(row[1])


def _numeric_quality(
    conn: duckdb.DuckDBPyConnection, from_sql: str, columns: Sequence[str], where_sql: str, params: list[Any],
) -> dict[str, dict[str, int]]:
    """Count source values in the filtered overlap before sampling, deduplication or pandas conversion."""
    # Bind the effective projection (including UNION coercions) without reading rows.
    source = conn.sql(f"SELECT * FROM {from_sql}")
    types = {name.lower(): str(dtype) for name, dtype in zip(source.columns, source.types, strict=True)}
    columns = [col for col in columns if col.lower() in types]
    if not columns:
        return {}
    counts = []
    for col in columns:
        raw = identifier(col)
        numeric = _norm_str_sql(raw) if _is_str_col(col, types) else raw
        value = f"TRY_CAST({numeric} AS DOUBLE)"
        counts.append(
            f"struct_pack(sql_null := count(*) FILTER (WHERE {raw} IS NULL), "
            f"nan := count(*) FILTER (WHERE isnan({value})), "
            f"pos_inf := count(*) FILTER (WHERE {value} = 'inf'::DOUBLE), "
            f"neg_inf := count(*) FILTER (WHERE {value} = '-inf'::DOUBLE))"
        )
    row = conn.execute(f"SELECT {', '.join(counts)} FROM {from_sql}{where_sql}", params).fetchone()
    return dict(zip(columns, row, strict=True))


def _fetch_frame(
    conn: duckdb.DuckDBPyConnection, from_sql: str, col_aliases: Sequence[tuple[str, str]], key_set: set[str],
    date_col: str | None, col_types: Mapping[str, str], where_sql: str, params: list[Any], *, coalesce_cols: set[str] | frozenset[str] = frozenset(),
) -> pd.DataFrame:
    selects = [f"{(_key_sql(src, date_col, col_types, coalesce_empty=(src in coalesce_cols)) if src in key_set else identifier(src))} AS {identifier(alias)}" for alias, src in col_aliases]
    return conn.execute(f"SELECT {', '.join(selects)} FROM {from_sql}{where_sql}", params).fetchdf()


def check_northbound_quarterly_invariants(
    target_conn: duckdb.DuckDBPyConnection, target_table: str = "flow.equity_northbound_holding_1d",
) -> tuple[list[str], dict[str, Any]]:
    """Enforce Section 7 northbound post-2024-08-17 quarter-end, ``pub_date > trade_date``, and A-share calendar invariants."""
    q_tbl, cols, d = _sql_ref(target_table), _table_col_types(target_conn, target_table), 'CAST("trade_date" AS DATE)'
    if "pub_date" not in cols:
        return ["northbound_missing_pub_date_column"], {"missing_pub_date_column": True}
    non_qe = int(target_conn.execute(
        f"SELECT COUNT(*) FROM {q_tbl} WHERE {d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}' "
        f"AND NOT ((MONTH({d})=3 AND DAY({d})=31) OR (MONTH({d})=6 AND DAY({d})=30) OR (MONTH({d})=9 AND DAY({d})=30) OR (MONTH({d})=12 AND DAY({d})=31))"
    ).fetchone()[0])
    freq_pred = f"({d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}' OR \"disclosure_freq\" = 'quarterly')" if "disclosure_freq" in cols else f"({d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}')"
    bad_pub = int(target_conn.execute(f"SELECT COUNT(*) FROM {q_tbl} WHERE {freq_pred} AND (\"pub_date\" IS NULL OR CAST(\"pub_date\" AS DATE) <= {d})").fetchone()[0])
    bad_freq = int(target_conn.execute(f"SELECT COUNT(*) FROM {q_tbl} WHERE {d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}' AND (\"disclosure_freq\" IS NULL OR \"disclosure_freq\" != 'quarterly')").fetchone()[0]) if "disclosure_freq" in cols else 0
    if NORTHBOUND_VERIFIED_QUARTERLY_PUB_DATES:
        verified_placeholders = ", ".join("(CAST(? AS DATE), CAST(? AS DATE))" for _ in NORTHBOUND_VERIFIED_QUARTERLY_PUB_DATES)
        verified_params = [val for pair in NORTHBOUND_VERIFIED_QUARTERLY_PUB_DATES.items() for val in pair]
        bad_verified = int(target_conn.execute(
            f"WITH _verified(td, expected_pub) AS (VALUES {verified_placeholders}) "
            f"SELECT COUNT(*) FROM {q_tbl} JOIN _verified ON {d} = _verified.td "
            f"WHERE {freq_pred} AND (\"pub_date\" IS NULL OR CAST(\"pub_date\" AS DATE) != _verified.expected_pub)",
            verified_params,
        ).fetchone()[0])
    else:
        bad_verified = 0
    checks: list[tuple[str, int]] = [
        ("northbound_non_quarter_end_after_20240817", non_qe),
        ("northbound_quarterly_pub_date_not_after_trade_date", bad_pub),
        ("northbound_post_cutoff_non_quarterly_freq", bad_freq),
        ("northbound_quarterly_pub_date_mismatch_verified_calendar", bad_verified),
    ]
    metrics: dict[str, Any] = {
        "non_quarter_end_after_20240817": non_qe,
        "quarterly_pub_date_le_trade_date": bad_pub,
        "post_cutoff_non_quarterly_freq": bad_freq,
        "quarterly_pub_date_mismatch_verified_calendar": bad_verified,
    }
    cal_cols = _table_col_types(target_conn, "main.ref_trading_calendar")
    if {"trade_date", "is_open"} <= set(cal_cols):
        cal_id_pred = ' AND "calendar_id" = \'XSHG\'' if "calendar_id" in cal_cols else ""
        row = target_conn.execute(
            f'WITH _open_days AS ('
            f' SELECT DISTINCT CAST("trade_date" AS DATE) AS d FROM "main"."ref_trading_calendar"'
            f' WHERE "is_open" = TRUE AND "trade_date" IS NOT NULL{cal_id_pred}'
            f'), _q_pairs AS ('
            f' SELECT {d} AS td, CAST("pub_date" AS DATE) AS pd, COUNT(*) AS n FROM {q_tbl}'
            f' WHERE {freq_pred} AND "pub_date" IS NOT NULL AND CAST("pub_date" AS DATE) > {d} GROUP BY 1, 2'
            f') SELECT'
            f' COALESCE(SUM(CASE WHEN NOT EXISTS (SELECT 1 FROM _open_days o WHERE o.d = q.pd) THEN q.n ELSE 0 END), 0),'
            f' COALESCE(SUM(CASE WHEN (SELECT COUNT(*) FROM _open_days o WHERE o.d > q.td AND o.d <= q.pd) < 5 THEN q.n ELSE 0 END), 0)'
            f' FROM _q_pairs q'
        ).fetchone()
        bad_not_open, bad_lt5 = int(row[0]), int(row[1])
        checks.extend((
            ("northbound_quarterly_pub_date_not_a_share_open_day", bad_not_open),
            ("northbound_quarterly_pub_date_fewer_than_5_open_days", bad_lt5),
        ))
        metrics.update({
            "calendar_checked": True,
            "quarterly_pub_date_not_a_share_open_day": bad_not_open,
            "quarterly_pub_date_fewer_than_5_open_days": bad_lt5,
        })
    else:
        metrics["calendar_checked"] = False
    return [c for c, n in checks if n > 0], metrics


def _check_macro_i1(target_conn: duckdb.DuckDBPyConnection, target_table: str) -> tuple[list[str], dict[str, Any]]:
    """Enforce Option-A strict-I1 macro invariants across the full target table."""
    q_tbl, cols = _sql_ref(target_table), _table_col_types(target_conn, target_table)
    if not {"source_table", "pub_date", "pub_date_source", "announced_at_utc"} <= set(cols):
        return ["macro_missing_pit_columns"], {"missing_pit_columns": True}
    row = target_conn.execute(
        f"SELECT "
        f"COALESCE(SUM(CASE WHEN \"source_table\" IS NULL OR \"source_table\" NOT IN ('macro.MAC_LEND_RATE', 'macro.MAC_STATS_REPORT_CALENDAR') THEN 1 ELSE 0 END), 0), "
        f"COALESCE(SUM(CASE WHEN \"pub_date_source\" = 'official_calendar' AND \"announced_at_utc\" IS NULL THEN 1 ELSE 0 END), 0), "
        f"COALESCE(SUM(CASE WHEN \"pub_date_source\" = 'native_day' AND \"announced_at_utc\" IS NOT NULL THEN 1 ELSE 0 END), 0), "
        f"COALESCE(SUM(CASE WHEN \"pub_date\" IS NULL OR CAST(\"pub_date\" AS DATE) < DATE '1990-01-01' THEN 1 ELSE 0 END), 0), "
        f"COALESCE(SUM(CASE WHEN \"pub_date_source\" IS NULL OR \"pub_date_source\" NOT IN ('native_day', 'official_calendar') "
        f"OR (\"source_table\" = 'macro.MAC_LEND_RATE' AND \"pub_date_source\" != 'native_day') "
        f"OR (\"source_table\" = 'macro.MAC_STATS_REPORT_CALENDAR' AND \"pub_date_source\" != 'official_calendar') THEN 1 ELSE 0 END), 0) "
        f"FROM {q_tbl}"
    ).fetchone()
    checks = (
        ("macro_disallowed_source_table", "disallowed_source_table_rows", int(row[0])),
        ("macro_calendar_missing_announced_at_utc", "calendar_missing_utc_rows", int(row[1])),
        ("macro_native_day_unexpected_announced_at_utc", "native_day_nonnull_utc_rows", int(row[2])),
        ("macro_sentinel_or_null_pub_date", "sentinel_or_null_pub_date_rows", int(row[3])),
        ("macro_invalid_pub_date_source", "invalid_pub_date_source_rows", int(row[4])),
    )
    return [code for code, _, n in checks if n > 0], {metric: n for _, metric, n in checks}


def _check_dividend_i1(target_conn: duckdb.DuckDBPyConnection, target_table: str) -> tuple[list[str], dict[str, Any]]:
    """Scan the full target dividend table (unbounded by legacy overlap dates) for future-stage field leaks."""
    q_tbl, cols = _sql_ref(target_table), _table_col_types(target_conn, target_table)
    if "lifecycle_stage" not in cols:
        return [], {}
    reasons, metrics = [], {}
    for stage, code, forbidden in _DIVIDEND_I1_RULES:
        if not (present := [col for col in forbidden if col in cols]):
            continue
        leak_pred = f"\"lifecycle_stage\" = '{stage}' AND (" + " OR ".join(f"{identifier(c)} IS NOT NULL" for c in present) + ")"
        leaks = int(target_conn.execute(f"SELECT COUNT(*) FROM {q_tbl} WHERE {leak_pred}").fetchone()[0])
        metrics[f"{stage}_future_leaks"] = leaks
        if leaks > 0:
            reasons.append(code)
    return reasons, metrics


def _sample_factor_where(
    legacy_conn: duckdb.DuckDBPyConnection, l_from: str, l_types: Mapping[str, str], t_types: Mapping[str, str],
    spec: ReconcileSpec, date_pair: tuple[str, str], inst_pair: tuple[str, str],
    t_where: str, t_params: list[Any], l_where: str, l_params: list[Any],
) -> tuple[str, list[Any], str, list[Any]]:
    (d_t, d_l), (i_t, i_l) = date_pair, inst_pair
    coalesce_inst = i_t in spec.coalesce_empty_key_columns
    all_dates = [r[0] for r in legacy_conn.execute(f"SELECT DISTINCT CAST({identifier(d_l)} AS DATE) AS d FROM {l_from}{l_where} ORDER BY d", l_params).fetchall() if r[0] is not None]
    all_insts = [str(r[0]) for r in legacy_conn.execute(f"SELECT DISTINCT {_key_sql(i_l, None, l_types, coalesce_empty=coalesce_inst)} AS s FROM {l_from}{l_where} ORDER BY s", l_params).fetchall() if r[0] is not None]
    n_d, n_i = min(spec.sample_dates or len(all_dates), len(all_dates)), min(spec.sample_instruments or len(all_insts), len(all_insts))
    picked_dates = list(dict.fromkeys(all_dates[int(idx)] for idx in np.linspace(0, len(all_dates) - 1, n_d))) if n_d else []
    picked_insts = all_insts[:n_i]
    if not picked_dates and not picked_insts:
        return t_where, t_params, l_where, l_params

    def _augment(base_w: str, base_p: list[Any], d_col: str, i_col: str, types: Mapping[str, str]) -> tuple[str, list[Any]]:
        parts, ps = [], []
        if picked_dates:
            parts.append(f"CAST({identifier(d_col)} AS DATE) IN ({','.join('CAST(? AS DATE)' for _ in picked_dates)})")
            ps.extend(x.isoformat() if hasattr(x, "isoformat") else str(x) for x in picked_dates)
        if picked_insts:
            parts.append(f"{_key_sql(i_col, None, types, coalesce_empty=coalesce_inst)} IN ({','.join('?' for _ in picked_insts)})")
            ps.extend(picked_insts)
        extra = f"({' OR '.join(parts)})"
        return (f"{base_w} AND {extra}" if base_w else f" WHERE {extra}"), [*base_p, *ps]

    return (*_augment(t_where, t_params, d_t, i_t, t_types), *_augment(l_where, l_params, d_l, i_l, l_types))


def _compare_numeric(
    st_raw: pd.Series,
    sl_raw: pd.Series,
    *,
    rtol: float,
    atol: float,
    strict_null: bool,
    penalize_target_null_when_legacy_non_null: bool = False,
) -> dict[str, Any]:
    st, sl = _parse_numeric_series(st_raw), _parse_numeric_series(sl_raw)
    nt, nl = pd.notna(st), pd.notna(sl)
    both, n_both, n_any = nt & nl, int((nt & nl).sum()), int((nt | nl).sum())
    n_legacy_non_null_target_null = int((nl & ~nt).sum())
    n_legacy_null_target_non_null = int((~nl & nt).sum())
    if strict_null:
        denom = n_any
    elif penalize_target_null_when_legacy_non_null:
        denom = n_both + n_legacy_non_null_target_null
    else:
        denom = n_both
    if n_both == 0:
        if strict_null:
            ratio = 0.0 if n_any > 0 else 1.0
        elif penalize_target_null_when_legacy_non_null:
            ratio = 0.0 if n_legacy_non_null_target_null > 0 else 1.0
        else:
            ratio = 0.0 if n_any > 0 else 1.0
        max_diff = 0.0
    else:
        a, b = st[both].to_numpy(dtype=np.float64), sl[both].to_numpy(dtype=np.float64)
        finite = np.isfinite(a) & np.isfinite(b)
        nonfinite = ~finite
        finite_diffs = np.abs(a[finite] - b[finite])
        finite_within = finite_diffs <= (atol + rtol * np.abs(b[finite]))
        nonfinite_eq = a[nonfinite] == b[nonfinite]
        ratio = float((int(np.sum(finite_within)) + int(np.sum(nonfinite_eq))) / denom)
        if bool(nonfinite.any()) and not bool(np.all(nonfinite_eq)):
            max_diff = float("inf")
        else:
            max_diff = float(np.max(finite_diffs)) if len(finite_diffs) > 0 else 0.0
    return {
        "compared": denom,
        "within_tol_ratio": ratio,
        "max_abs_diff": max_diff,
        "legacy_non_null_target_null_count": n_legacy_non_null_target_null,
        "legacy_null_target_non_null_count": n_legacy_null_target_non_null,
    }


def _check_macro_per_source(
    legacy_conn: duckdb.DuckDBPyConnection, l_from: str, l_where: str, l_params: list[Any], merged: pd.DataFrame, spec: ReconcileSpec,
) -> tuple[list[str], dict[str, Any]]:
    """Enforce Section 7 per-source-table recall, date match, and lend-rate strict-NULL numeric parity."""
    counts = legacy_conn.execute(f'SELECT "source_table", COUNT(*) FROM {l_from}{l_where} GROUP BY 1', l_params).fetchall()
    reasons: list[str] = []
    by_src: dict[str, Any] = {}
    for src_tbl, l_cnt_raw in counts:
        l_cnt = int(l_cnt_raw)
        if not src_tbl or l_cnt <= 0:
            continue
        sub = merged.loc[merged["source_table"] == str(src_tbl)]
        matched_n = int(len(sub))
        rec_ratio = matched_n / l_cnt
        entry: dict[str, Any] = {"legacy_keys": l_cnt, "matched_keys": matched_n, "key_recall": rec_ratio}
        if rec_ratio < spec.min_recall:
            reasons.append(f"macro_source_recall_below_threshold:{src_tbl}")
        if matched_n > 0:
            for col in ("event_date", "pub_date"):
                if f"{col}_t" in sub.columns:
                    em = _compare_discrete(sub[f"{col}_t"], sub[f"{col}_l"], is_bool=False, strict_null=True)
                    entry[col] = em
                    if em["match_ratio"] < spec.min_exact_match_ratio:
                        reasons.append(f"macro_source_exact_mismatch:{src_tbl}:{col}")
            if str(src_tbl) == "macro.MAC_LEND_RATE" and "value_t" in sub.columns:
                vm = _compare_numeric(sub["value_t"], sub["value_l"], rtol=spec.rtol, atol=spec.atol, strict_null=True)
                entry["value"] = vm
                if vm["within_tol_ratio"] < spec.min_within_tol_ratio:
                    reasons.append(f"macro_source_value_drift:{src_tbl}:value")
        by_src[str(src_tbl)] = entry
    return reasons, {"by_source_table": by_src}


def _compare_discrete(st: pd.Series, sl: pd.Series, *, is_bool: bool, strict_null: bool = False, sentinel_date_null: bool = False) -> dict[str, Any]:
    if sentinel_date_null:
        st, sl = st.astype(object).map(lambda x: _norm_val(x, sentinel_date_null=True)), sl.astype(object).map(lambda x: _norm_val(x, sentinel_date_null=True))
    nt, nl = pd.notna(st), pd.notna(sl)
    both, n_both, n_any = nt & nl, int((nt & nl).sum()), int((nt | nl).sum())
    if n_any == 0:
        return {"compared": 0, "match_ratio": 1.0}
    if n_both == 0:
        return {"compared": n_any if strict_null else 0, "match_ratio": 0.0}
    matches = sum((a := _parse_bool(x)) is not None and a == _parse_bool(y) for x, y in zip(st[both], sl[both])) if is_bool else sum(_norm_val(x) == _norm_val(y) for x, y in zip(st[both], sl[both]))
    denom = n_any if strict_null else n_both
    return {"compared": denom, "match_ratio": float(matches / denom)}


_NUMERIC_MISSING_TOKENS = frozenset({"", "nan", "none", "null", "na", "n/a", "nat"})


def _clean_numeric_scalar(val: Any) -> Any:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Boolean value not allowed in numeric column: {val!r}")
    if isinstance(val, str):
        text = val.strip(_TRIM_WS)
        return None if text.lower() in _NUMERIC_MISSING_TOKENS else text
    return None if (val is None or pd.isna(val)) else val


def _parse_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        raise ValueError("Boolean dtype not allowed in numeric column")
    if len(series) == 0:
        return pd.Series([], index=series.index, dtype="float64")
    if pd.api.types.is_numeric_dtype(series):
        return series
    return pd.to_numeric(series.astype(object).map(_clean_numeric_scalar), errors="raise")


def _sort_key_series(series: pd.Series, col: str, val_cols: set[str], bool_cols: set[str]) -> pd.Series:
    if col in val_cols:
        return _parse_numeric_series(series)
    if col in bool_cols:
        return series.astype(object).map(lambda x: None if (b := _parse_bool(x)) is None else ("1" if b else "0"))
    sentinel = col == "delist_date"
    return series.astype(object).map(lambda x: None if (v := _norm_val(x, sentinel_date_null=sentinel)) is None else str(v))


def _dedup_deterministic(
    df: pd.DataFrame, key_names: Sequence[str], compare_cols: Sequence[str], val_cols: set[str], bool_cols: set[str],
) -> pd.DataFrame:
    cols = [c for c in compare_cols if c in df.columns]
    if cols and len(df) > 1:
        sort_df = pd.DataFrame(
            {f"_s{i}": _sort_key_series(df[c], c, val_cols, bool_cols) for i, c in enumerate(cols)},
            index=df.index,
        )
        df = df.loc[sort_df.sort_values(list(sort_df.columns), ascending=True, na_position="first", kind="mergesort").index]
    return df.drop_duplicates(subset=key_names, keep="last")


def reconcile_table(target_conn: duckdb.DuckDBPyConnection, legacy_conn: duckdb.DuckDBPyConnection, spec: ReconcileSpec) -> ReconcileReport:
    """Run read-only pre-join uniqueness, full-window recall, tolerance, and special-invariant checks."""
    key_pairs, val_pairs, bool_pairs, exact_pairs = (tuple(_col_pair(c) for c in g) for g in (spec.join_keys, spec.value_columns, spec.bool_columns, spec.exact_columns))
    t_types, date_pair = _table_col_types(target_conn, spec.target_table), spec.resolved_date_pair()
    _reject_bool_value_cols({p[0] for p in val_pairs}, t_types)
    t_date, l_date = date_pair if date_pair else (None, None)
    all_pairs = list(dict.fromkeys((*key_pairs, *val_pairs, *bool_pairs, *exact_pairs)))
    t_from = _sql_ref(spec.target_table)
    l_proj_cols = list(dict.fromkeys((*(p[1] for p in all_pairs), *spec.legacy_not_null_filters, *(col for col, _ in spec.legacy_eq_filters))))
    l_from, l_extras, l_types, per_src_froms, legacy_optional_cols = _build_legacy_from(legacy_conn, spec, l_proj_cols, {p[1] for p in key_pairs} | ({l_date} if l_date else set()), {p[1] for p in val_pairs}, {p[1] for p in bool_pairs})
    if spec.legacy_not_null_filters:
        l_extras = [*l_extras, *(f"{identifier(col)} IS NOT NULL" for col in spec.legacy_not_null_filters)]
    l_eq_params: list[Any] = []
    for col, val in spec.legacy_eq_filters:
        l_extras = [*l_extras, f"{identifier(col)} = ?"]
        l_eq_params.append(val)
    lifecycle_metrics: dict[str, Any] = {}
    l_unfiltered_total: int | None = None
    if spec.special_check == "legacy_active_lifecycle":
        l_inst = next((p[1] for p in key_pairs if p[1] != l_date), None)
        lc_clause = _legacy_lifecycle_clause(legacy_conn, l_types, l_inst, l_date)
        if lc_clause is not None:
            l_from = f"(SELECT * FROM {l_from}) AS _l" if " AS " in l_from else f"{l_from} AS _l"
            base_where, base_params = _where_sql(l_date, spec.overlap_start, spec.overlap_end, l_extras, l_eq_params)
            l_unfiltered_total = int(legacy_conn.execute(f"SELECT COUNT(*) FROM {l_from}{base_where}", base_params).fetchone()[0])
            l_extras = [*l_extras, lc_clause]
            lifecycle_metrics["legacy_lifecycle_filtered"] = True
        else:
            lifecycle_metrics = {"legacy_lifecycle_filtered": False, "legacy_excluded_out_of_lifecycle_rows": 0}
    coalesce_t = set(spec.coalesce_empty_key_columns)
    coalesce_l = {p[1] for p in key_pairs if p[0] in coalesce_t}
    t_extras = _domain_extras(spec.special_check, t_types, include_dividend_stage=True)
    t_eq_params: list[Any] = []
    for col, val in spec.target_eq_filters:
        t_extras.append(f"{identifier(col)} = ?")
        t_eq_params.append(val)
    t_where, t_params = _where_sql(t_date, spec.overlap_start, spec.overlap_end, t_extras, t_eq_params)
    l_where, l_params = _where_sql(l_date, spec.overlap_start, spec.overlap_end, l_extras, l_eq_params)
    t_total, t_distinct = _count_total_and_distinct(target_conn, t_from, [p[0] for p in key_pairs], t_date, t_types, t_where, t_params, coalesce_cols=coalesce_t)
    l_total, l_distinct = _count_total_and_distinct(legacy_conn, l_from, [p[1] for p in key_pairs], l_date, l_types, l_where, l_params, coalesce_cols=coalesce_l)
    if l_unfiltered_total is not None:
        lifecycle_metrics["legacy_excluded_out_of_lifecycle_rows"] = l_unfiltered_total - l_total
    src_dups = sum(
        s_tot - s_dist
        for s_tot, s_dist in (_count_total_and_distinct(legacy_conn, sf, [p[1] for p in key_pairs], l_date, l_types, l_where, l_params, coalesce_cols=coalesce_l) for sf in per_src_froms)
    ) if spec.require_unique_keys and per_src_froms else 0

    run_nb = spec.special_check == "northbound_quarterly" or (spec.special_check is None and normalize_table_ref(spec.target_table)[1] == "equity_northbound_holding_1d")
    reasons, special_metrics = check_northbound_quarterly_invariants(target_conn, spec.target_table) if run_nb else ([], {})
    if val_pairs:
        special_metrics["numeric_quality"] = {
            "target": _numeric_quality(target_conn, t_from, [t for t, _ in val_pairs], t_where, t_params),
            "legacy": _numeric_quality(legacy_conn, l_from, [l for _, l in val_pairs], l_where, l_params),
        }
    if lifecycle_metrics:
        special_metrics.update(lifecycle_metrics)
    if spec.special_check == "dividend_i1":
        d_reasons, d_metrics = _check_dividend_i1(target_conn, spec.target_table)
        reasons.extend(d_reasons)
        special_metrics.update(d_metrics)
    if spec.special_check == "macro_i1":
        m_reasons, m_metrics = _check_macro_i1(target_conn, spec.target_table)
        reasons.extend(m_reasons)
        special_metrics.update(m_metrics)
    t_dups, l_dups = t_total - t_distinct, (l_total - l_distinct) + src_dups
    if spec.require_unique_keys and (t_dups > 0 or l_dups > 0):
        reasons.append("duplicate_join_keys")
        special_metrics.update({"target_duplicate_rows": t_dups, "legacy_duplicate_rows": l_dups})
        return ReconcileReport(spec.label, spec.target_table, spec.legacy_table, False, reasons, t_total, l_total + src_dups, t_distinct, l_distinct, special_metrics=special_metrics)
    if l_distinct == 0:
        reasons.append("empty_overlap")
        return ReconcileReport(spec.label, spec.target_table, spec.legacy_table, False, reasons, t_total, l_total, t_distinct, l_distinct, special_metrics=special_metrics)

    key_names, t_key_set, l_key_set = [p[0] for p in key_pairs], {p[0] for p in key_pairs}, {p[1] for p in key_pairs}
    val_col_set, bool_col_set = {p[0] for p in val_pairs}, {p[0] for p in bool_pairs}
    compare_cols = [c for c in dict.fromkeys(p[0] for p in (*val_pairs, *bool_pairs, *exact_pairs)) if c not in t_key_set]

    def _load_merge(pairs: Sequence[tuple[str, str]], tw: str, tp: list[Any], lw: str, lp: list[Any]) -> pd.DataFrame:
        td = _fetch_frame(target_conn, t_from, [(p[0], p[0]) for p in pairs], t_key_set, t_date, t_types, tw, tp, coalesce_cols=coalesce_t)
        ld = _fetch_frame(legacy_conn, l_from, [(p[0], p[1]) for p in pairs], l_key_set, l_date, l_types, lw, lp, coalesce_cols=coalesce_l)
        for k in key_names:
            td[k], ld[k] = td[k].astype(object).map(_norm_key), ld[k].astype(object).map(_norm_key)
        td, ld = td.dropna(subset=key_names), ld.dropna(subset=key_names)
        if not spec.require_unique_keys:
            td = _dedup_deterministic(td, key_names, compare_cols, val_col_set, bool_col_set)
            ld = _dedup_deterministic(ld, key_names, compare_cols, val_col_set, bool_col_set)
        return pd.merge(td, ld, on=key_names, how="inner", suffixes=("_t", "_l"))

    if (spec.sample_dates or spec.sample_instruments) and date_pair is not None and len(key_pairs) >= 2:
        matched = int(len(_load_merge(key_pairs, t_where, t_params, l_where, l_params)))
        inst_pair = next((p for p in key_pairs if p != date_pair), key_pairs[0])
        merged = _load_merge(all_pairs, *_sample_factor_where(legacy_conn, l_from, l_types, t_types, spec, date_pair, inst_pair, t_where, t_params, l_where, l_params))
    else:
        merged = _load_merge(all_pairs, t_where, t_params, l_where, l_params)
        matched = int(len(merged))

    recall = matched / l_distinct
    if recall < spec.min_recall:
        reasons.append("recall_below_threshold")
    if spec.require_exact_key_set and t_distinct != matched:
        reasons.append("extra_target_keys")

    def _pair(col: str) -> tuple[pd.Series, pd.Series]:
        return (merged[f"{col}_t"], merged[f"{col}_l"]) if f"{col}_t" in merged.columns else (merged[col], merged[col])

    col_rtols, col_mins, val_metrics = dict(spec.column_rtols), dict(spec.column_min_ratios), {}
    for col, _ in val_pairs:
        st_col, sl_col = _pair(col)
        m = _compare_numeric(
            st_col,
            sl_col,
            rtol=col_rtols.get(col, spec.rtol),
            atol=spec.atol,
            strict_null=spec.strict_null_parity,
            penalize_target_null_when_legacy_non_null=spec.penalize_target_null_when_legacy_non_null,
        )
        val_metrics[col] = m
        if col in legacy_optional_cols and m["compared"] == 0 and not pd.notna(_parse_numeric_series(sl_col)).any():
            continue
        if m["within_tol_ratio"] < col_mins.get(col, spec.min_within_tol_ratio):
            reasons.append(f"value_drift:{col}")

    bool_metrics = {c: _compare_discrete(*_pair(c), is_bool=True, strict_null=spec.strict_null_parity) for c, _ in bool_pairs}
    exact_metrics = {c: _compare_discrete(*_pair(c), is_bool=False, strict_null=spec.strict_null_parity, sentinel_date_null=(c == "delist_date")) for c, _ in exact_pairs}
    reasons.extend(f"bool_mismatch:{c}" for c, m in bool_metrics.items() if m["match_ratio"] < col_mins.get(c, spec.min_bool_match_ratio))
    reasons.extend(f"exact_mismatch:{c}" for c, m in exact_metrics.items() if m["match_ratio"] < col_mins.get(c, spec.min_exact_match_ratio))
    if spec.special_check == "macro_i1":
        ms_reasons, ms_metrics = _check_macro_per_source(legacy_conn, l_from, l_where, l_params, merged, spec)
        reasons.extend(ms_reasons)
        special_metrics.update(ms_metrics)
    return ReconcileReport(spec.label, spec.target_table, spec.legacy_table, not reasons, reasons, t_total, l_total, t_distinct, l_distinct, matched, recall, val_metrics, bool_metrics, exact_metrics, special_metrics)


_IK = (("instrument_id", "stock_code"), ("trade_date", "date"))
# 26 finalized native tables -> 27 presets (industry split pre/post 2021-12-13; macro Option A 2 allowed sources).
DEFAULT_RECONCILE_SPECS: tuple[ReconcileSpec, ...] = (
    ReconcileSpec("main.ref_security_master", "main.security_master", None, "2026-09-30", (("instrument_id", "stock_code"),), exact_columns=(("list_date", "start_date"), ("delist_date", "end_date"), "display_name"), date_column=("list_date", "start_date"), min_recall=1.0, min_exact_match_ratio=0.995, column_min_ratios=(("list_date", 1.0), ("display_name", 0.0))),
    ReconcileSpec("main.ref_trading_calendar", "main.trading_calendar", "2016-01-04", "2026-09-30", (("trade_date", "date"),), bool_columns=("is_open",), min_recall=1.0, min_bool_match_ratio=1.0, require_exact_key_set=True, strict_null_parity=True),
    ReconcileSpec("main.equity_st_status_1d", "main.historical_st_daily", "2016-01-04", "2026-09-30", _IK, bool_columns=("is_st",), min_recall=0.999, min_bool_match_ratio=0.9999, special_check="legacy_active_lifecycle"),
    ReconcileSpec("main.equity_industry_membership_1d", "main.industry_membership", "2016-01-04", "2021-12-10", _IK, exact_columns=("sw_l1_code", "sw_l2_code", "zjw_code"), min_recall=0.995, min_exact_match_ratio=0.995, special_check="legacy_active_lifecycle", name="main.equity_industry_membership_1d:pre_20211213"),
    ReconcileSpec("main.equity_industry_membership_1d", "main.industry_membership", "2021-12-13", "2026-09-30", _IK, exact_columns=("zjw_code",), min_recall=0.995, min_exact_match_ratio=0.995, special_check="legacy_active_lifecycle", name="main.equity_industry_membership_1d:post_20211213"),
    ReconcileSpec("flow.equity_money_flow_1d", "main.money_flow_daily", "2016-01-04", "2026-09-30", _IK, value_columns=("change_pct", "net_amount_main", "net_pct_main", "net_amount_xl", "net_pct_xl", "net_amount_l", "net_pct_l", "net_amount_m", "net_pct_m", "net_amount_s", "net_pct_s"), min_recall=0.999, rtol=1e-5, atol=1e-4, min_within_tol_ratio=0.999, penalize_target_null_when_legacy_non_null=True),
    ReconcileSpec("flow.equity_margin_trading_1d", "main.margin_trading_daily", "2016-01-04", "2026-09-29", _IK, value_columns=("fin_value", "fin_buy_value", "fin_refund_value", "sec_value", "sec_sell_value", "sec_refund_value", "fin_sec_value"), min_recall=0.999, rtol=1e-5, atol=1e-2, min_within_tol_ratio=0.999),
    ReconcileSpec("flow.equity_northbound_holding_1d", "main.northbound_holding_daily", "2019-01-02", "2026-06-30", _IK, value_columns=("share_number", "share_ratio"), min_recall=0.995, rtol=1e-5, atol=1e-4, special_check="northbound_quarterly"),
    ReconcileSpec("flow.event_billboard_daily", "main.billboard_events", "2016-01-04", "2026-09-30", (("trade_date", "date"), ("instrument_id", "stock_code"), "abnormal_code", "direction", "rank", "sales_depart_name"), value_columns=("buy_value", "sell_value", "total_value", "net_value", "amount"), min_recall=0.995, rtol=1e-5, atol=1e-2, coalesce_empty_key_columns=("sales_depart_name",)),
    ReconcileSpec("corp.corporate_dividend_events", "main.dividend_plan_lifecycle_events", "2016-01-01", "2026-06-30", (("instrument_id", "stock_code"), ("source_record_id", "source_id")), value_columns=(("cash_dividend_per_10", "bonus_ratio_rmb"), ("bonus_share_per_10", "dividend_ratio"), ("transfer_share_per_10", "transfer_ratio")), exact_columns=("ex_dividend_date",), date_column="report_date", min_recall=0.99, rtol=1e-4, atol=1e-6, special_check="dividend_i1", legacy_not_null_filters=("implementation_pub_date",)),
    ReconcileSpec("corp.corporate_capital_change_events", "main.capital_change_events", "2016-01-01", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "change_date"), value_columns=("share_total", "share_non_trade", "share_limited", ("share_trade", "share_trade_total")), min_recall=0.99, rtol=1e-4, atol=1e-6, date_column="pub_date"),
    ReconcileSpec("corp.corporate_unlock_events", "main.limited_share_unlock_events", "2016-01-04", "2026-09-30", (("instrument_id", "stock_code"), ("source_record_id", "source_id"), "pub_date"), value_columns=(("expected_num", "expected_unlimited_number"), ("actual_num", "actual_unlimited_number"), ("actual_ratio", "actual_unlimited_ratio")), min_recall=0.99, rtol=1e-4, atol=1e-6, date_column="pub_date", target_eq_filters=(("record_kind", "list"),)),
    ReconcileSpec("corp.corporate_pledge_events", "main.shares_pledge_events", "2016-01-04", "2026-09-30", (("instrument_id", "stock_code"), ("source_record_id", "source_id"), "pub_date"), value_columns=("pledge_number", "pledge_total_ratio", "unpledged_number"), min_recall=0.99, rtol=1e-4, atol=1e-6, date_column="pub_date", legacy_not_null_filters=("source_id",)),
    ReconcileSpec("corp.corporate_freeze_events", "main.shares_frozen_events", "2016-01-04", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "frozen_person", "start_date"), value_columns=("frozen_number", "frozen_total_ratio", "unfrozen_number"), min_recall=0.99, rtol=1e-4, atol=1e-6, require_unique_keys=False, date_column="pub_date", coalesce_empty_key_columns=("start_date",)),
    ReconcileSpec("corp.shareholder_count_events", "main.holder_num", "2016-01-04", "2026-09-29", (("instrument_id", "stock_code"), "pub_date", "end_date"), value_columns=("share_holders", "a_share_holders", "b_share_holders", "h_share_holders"), min_recall=0.995, rtol=1e-5, atol=1e-6, date_column="pub_date"),
    ReconcileSpec("corp.shareholder_top10_events", "main.shareholder_top10_events", "2016-01-01", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "end_date", "holder_scope", "shareholder_name"), value_columns=("share_number", "share_ratio"), min_recall=0.99, rtol=1e-4, atol=1e-6, require_unique_keys=False, date_column="pub_date", legacy_not_null_filters=("holder_rank",)),
    ReconcileSpec("corp.shareholder_change_events", "main.shareholder_share_change_events", "2019-01-02", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "end_date", "shareholder_name"), value_columns=("change_number", "change_ratio", "price_ceiling", "after_change_ratio"), exact_columns=(("change_type", "type"),), min_recall=0.99, rtol=1e-4, atol=1e-6, require_unique_keys=False, date_column="pub_date"),
    ReconcileSpec("corp.fund_holding_events", "main.fund_portfolio_stock_events", "2016-01-20", "2026-08-31", ("fund_code", ("instrument_id", "stock_code"), "report_end_date", "pub_date", "report_type_id", "source_record_id"), value_columns=("rank", "shares", "market_cap", "proportion"), min_recall=0.99, rtol=1e-4, atol=1e-6, date_column="pub_date", special_check="fund_a_share"),
    ReconcileSpec("corp.fund_share_1d", "main.regime_all_a_fund_share_daily_events", "2016-01-04", "2026-09-30", ("fund_code", ("trade_date", "observation_date")), value_columns=("shares",), exact_columns=("exchange_code",), min_recall=0.995, rtol=1e-5, atol=1e-6),
    ReconcileSpec("alt.event_earnings_forecast", "main.earnings_forecast_events", "2016-01-01", "2026-09-29", (("instrument_id", "stock_code"), "pub_date", "report_date"), value_columns=("profit_min", "profit_max", "profit_last", "change_min", "change_max"), exact_columns=(("forecast_type_id", "forecast_type"),), min_recall=0.99, rtol=1e-4, atol=1e-6, date_column="pub_date"),
    ReconcileSpec("alt.event_audit_opinion", "main.audit_opinion_events", "2016-01-04", "2026-08-31", (("instrument_id", "stock_code"), "source_record_id", "pub_date"), exact_columns=("report_date", "report_type", "opinion_type_id", "opinion_type", "accounting_firm"), min_recall=0.995, min_exact_match_ratio=0.995, date_column="pub_date", column_min_ratios=(("opinion_type_id", 0.999),)),
    ReconcileSpec("alt.event_management_appointment", "main.management_appointment_events", "2025-01-01", "2026-09-30", (("instrument_id", "stock_code"), ("source_record_id", "source_id"), "pub_date"), exact_columns=("person_id", "person_name", "title_class_id", "title", "start_date", "leave_date", "on_job"), min_recall=0.99, min_exact_match_ratio=0.995, date_column="pub_date", target_eq_filters=(("on_job", "0"),), legacy_eq_filters=(("on_job", "0"),)),
    ReconcileSpec("alt.event_employee_info", "main.employee_info_events", "2016-01-16", "2026-09-24", (("instrument_id", "stock_code"), "pub_date", "end_date"), value_columns=("employee", "retirement", "graduate_rate", "college_rate", "middle_rate"), min_recall=0.995, rtol=1e-4, atol=1e-6, date_column="pub_date"),
    ReconcileSpec("alt.macro_indicator_events", "main.regime_factor1_macro_events", "2016-01-09", "2026-09-30", ("source_table", "source_record_id", "indicator_id"), value_columns=("value",), exact_columns=("event_date", "pub_date"), min_recall=0.995, rtol=1e-5, atol=1e-6, min_exact_match_ratio=0.995, date_column="pub_date", special_check="macro_i1", strict_null_parity=True),
    ReconcileSpec("alt.derivatives_index_futures_1d", "main.regime_factor1_index_futures_daily", "2016-01-04", "2026-09-30", ("contract_id", ("trade_date", "event_date")), value_columns=("open", "high", "low", "close", "volume", "money", "open_interest"), min_recall=0.995, rtol=1e-4, atol=1e-4, secondary_legacy_table="main.regime_factor1_derivatives_daily", special_check="index_futures", column_rtols=(("volume", 1e-3), ("open_interest", 1e-3))),
    ReconcileSpec("alt.derivatives_option_daily_1d", "main.regime_factor1_derivatives_daily", "2016-01-04", "2026-09-30", ("contract_id", ("trade_date", "event_date")), value_columns=("open", "high", "low", "close", "settle_price", "volume", "open_interest", "exercise_price"), min_recall=0.99, rtol=1e-4, atol=1e-4, secondary_legacy_table="main.regime_factor1_option_contract_events", special_check="option_daily"),
    ReconcileSpec("alt.equity_jq_factor_data_1d", "main.factor_data", "2016-01-04", "2026-09-30", _IK, value_columns=JQ_FACTOR_56_COLUMNS, min_recall=0.995, rtol=1e-4, atol=1e-6, min_within_tol_ratio=0.995, special_check="legacy_active_lifecycle", sample_dates=10, sample_instruments=50),
)


def select_specs(names: Sequence[str] | None = None) -> tuple[ReconcileSpec, ...]:
    """Select preset specs by label or target table; fail closed on any unknown entry."""
    if not names:
        return DEFAULT_RECONCILE_SPECS
    selected, missing = [], []
    for raw in names:
        key = raw.strip().lower()
        matches = [s for s in DEFAULT_RECONCILE_SPECS if key and (s.label.lower() == key or s.target_table.lower() == key)]
        if not matches:
            missing.append(raw)
        else:
            selected.extend(m for m in matches if m not in selected)
    if missing or not selected:
        raise KeyError(f"Unknown reconcile spec(s): {missing or list(names)}")
    return tuple(selected)


def _assert_output_not_input(output_path: Path, inputs: Sequence[Path]) -> None:
    out_res = output_path.expanduser().resolve(strict=False)
    for inp in inputs:
        if out_res == inp.expanduser().resolve(strict=False) or (output_path.exists() and inp.exists() and os.path.samefile(output_path, inp)):
            raise ValueError(f"Refusing to overwrite input DuckDB with --output-json: {output_path}")


def reconcile_duckdb_files(target_db: str | Path, legacy_db: str | Path, specs: Sequence[ReconcileSpec] = DEFAULT_RECONCILE_SPECS) -> dict[str, Any]:
    """Open both DuckDB databases strictly read-only via ``connect_read_only`` and run all specs."""
    with connect_read_only(target_db, bindings={}) as target_conn, connect_read_only(legacy_db, bindings={}) as legacy_conn:
        reports = [reconcile_table(target_conn, legacy_conn, spec).to_dict() for spec in specs]
    return {"passed": all(r["passed"] for r in reports), "total_specs": len(reports), "passed_specs": sum(1 for r in reports if r["passed"]), "failed_specs": [r["spec_name"] for r in reports if not r["passed"]], "reports": reports}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point ``reconcile-gapfill-duckdb``."""
    parser = argparse.ArgumentParser(prog="reconcile-gapfill-duckdb")
    parser.add_argument("--target-db", required=True, type=Path)
    parser.add_argument("--legacy-db", required=True, type=Path)
    parser.add_argument("--table", action="append", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.output_json is not None:
            _assert_output_not_input(args.output_json, (args.target_db, args.legacy_db))
        summary = reconcile_duckdb_files(args.target_db, args.legacy_db, select_specs(args.table))
    except (duckdb.Error, ValueError, KeyError, OSError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
