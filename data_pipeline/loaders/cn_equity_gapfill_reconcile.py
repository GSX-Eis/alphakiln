"""Declarative read-only overlap reconciler for CN equity 20-year gap-fill DuckDB tables."""
from __future__ import annotations

import argparse, json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb, numpy as np, pandas as pd

from data_pipeline.loaders.cn_equity_gapfill_specs import normalize_table_ref
from utils.bars.catalog import identifier
from utils.data_store import connect_read_only

ColMapping = str | tuple[str, str]
NORTHBOUND_QUARTERLY_CUTOFF = "2024-08-17"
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
    if len(pair) != 2: raise ValueError(f"Column mapping must be str or (target_col, legacy_col): {item!r}")
    identifier(pair[0]); identifier(pair[1])
    return pair[0], pair[1]

def _sql_ref(ref: str) -> str:
    schema, table = normalize_table_ref(ref)
    return f"{identifier(schema)}.{identifier(table)}"

def _norm_val(val: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val): return None
    if isinstance(val, (pd.Timestamp, datetime)): return val.date().isoformat()
    return val.isoformat() if isinstance(val, date) else (val.strip() if isinstance(val, str) else val)

def _parse_bool(val: Any) -> bool | None:
    if isinstance(val, (bool, np.bool_)): return bool(val)
    if isinstance(val, (int, np.integer)) and val in (0, 1): return bool(val)
    if isinstance(val, str) and (low := val.strip().lower()) in ("true", "1", "t", "yes", "false", "0", "f", "no"): return low in ("true", "1", "t", "yes")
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

    def __post_init__(self) -> None:
        normalize_table_ref(self.target_table); normalize_table_ref(self.legacy_table)
        if not self.join_keys: raise ValueError("ReconcileSpec requires non-empty join_keys")
        for g in (self.join_keys, self.value_columns, self.bool_columns, self.exact_columns):
            for item in g: _col_pair(item)
        if self.date_column is not None: _col_pair(self.date_column)
        if any(not (0.0 <= r <= 1.0) for r in (self.min_recall, self.min_within_tol_ratio, self.min_bool_match_ratio, self.min_exact_match_ratio)) or self.rtol < 0.0 or self.atol < 0.0:
            raise ValueError("Invalid ReconcileSpec tolerance or ratio bounds")

    @property
    def label(self) -> str: return self.name or self.target_table

    def resolved_date_pair(self) -> tuple[str, str] | None:
        if self.date_column is not None: return _col_pair(self.date_column)
        if self.overlap_start is None and self.overlap_end is None: return None
        for item in self.join_keys:
            t_col, l_col = _col_pair(item)
            if "date" in t_col.lower() or "date" in l_col.lower(): return t_col, l_col
        raise ValueError(f"Spec {self.label!r} sets overlap dates without a resolvable date_column")

@dataclass(frozen=True)
class ReconcileReport:
    """Structured JSON-serializable reconciliation result for one spec."""
    spec_name: str; target_table: str; legacy_table: str; passed: bool
    reasons: list[str] = field(default_factory=list)
    target_rows: int = 0; legacy_rows: int = 0; target_distinct_keys: int = 0; legacy_distinct_keys: int = 0; matched_keys: int = 0; key_recall: float = 0.0
    value_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    bool_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    exact_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    special_metrics: dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> dict[str, Any]: return asdict(self)

def _date_where(col: str | None, start: str | None, end: str | None) -> tuple[str, list[Any]]:
    if col is None or (start is None and end is None): return "", []
    clauses, params = [], []
    for op, bound in ((">=", start), ("<=", end)):
        if bound is not None: clauses.append(f"CAST({identifier(col)} AS DATE) {op} CAST(? AS DATE)"); params.append(bound)
    return " WHERE " + " AND ".join(clauses), params

def _count_total_and_distinct(conn: duckdb.DuckDBPyConnection, table_ref: str, key_cols: Sequence[str], date_col: str | None, where_sql: str, params: list[Any]) -> tuple[int, int]:
    q_tbl = _sql_ref(table_ref)
    exprs = ", ".join(f"CAST({identifier(c)} AS DATE)" if c == date_col else identifier(c) for c in key_cols)
    row = conn.execute(f"SELECT (SELECT COUNT(*) FROM {q_tbl}{where_sql}), (SELECT COUNT(*) FROM (SELECT DISTINCT {exprs} FROM {q_tbl}{where_sql}) AS _d)", [*params, *params]).fetchone()
    return int(row[0]), int(row[1])

def _fetch_frame(conn: duckdb.DuckDBPyConnection, table_ref: str, col_aliases: Sequence[tuple[str, str]], date_col: str | None, where_sql: str, params: list[Any]) -> pd.DataFrame:
    sel = ", ".join(f"{(f'CAST({identifier(src)} AS DATE)' if src == date_col else identifier(src))} AS {identifier(alias)}" for alias, src in col_aliases)
    return conn.execute(f"SELECT {sel} FROM {_sql_ref(table_ref)}{where_sql}", params).fetchdf()

def check_northbound_quarterly_invariants(target_conn: duckdb.DuckDBPyConnection, target_table: str = "flow.equity_northbound_holding_1d") -> tuple[list[str], dict[str, Any]]:
    """Enforce Section 7 northbound post-2024-08-17 quarter-end and ``pub_date > trade_date`` invariants."""
    q_tbl, (schema, tbl) = _sql_ref(target_table), normalize_table_ref(target_table)
    cols = {str(r[0]).lower() for r in target_conn.execute("SELECT column_name FROM information_schema.columns WHERE table_catalog = current_database() AND table_schema = ? AND table_name = ?", [schema, tbl]).fetchall()}
    if "pub_date" not in cols: return ["northbound_missing_pub_date_column"], {"missing_pub_date_column": True}
    d = "CAST(trade_date AS DATE)"
    non_qe = int(target_conn.execute(f"SELECT COUNT(*) FROM {q_tbl} WHERE {d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}' AND NOT ((MONTH({d})=3 AND DAY({d})=31) OR (MONTH({d})=6 AND DAY({d})=30) OR (MONTH({d})=9 AND DAY({d})=30) OR (MONTH({d})=12 AND DAY({d})=31))").fetchone()[0])
    freq_pred = f"({d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}' OR disclosure_freq = 'quarterly')" if "disclosure_freq" in cols else f"({d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}')"
    bad_pub = int(target_conn.execute(f"SELECT COUNT(*) FROM {q_tbl} WHERE {freq_pred} AND (pub_date IS NULL OR CAST(pub_date AS DATE) <= {d})").fetchone()[0])
    bad_freq = int(target_conn.execute(f"SELECT COUNT(*) FROM {q_tbl} WHERE {d} > DATE '{NORTHBOUND_QUARTERLY_CUTOFF}' AND (disclosure_freq IS NULL OR disclosure_freq != 'quarterly')").fetchone()[0]) if "disclosure_freq" in cols else 0
    reasons = [r for r, c in (("northbound_non_quarter_end_after_20240817", non_qe), ("northbound_quarterly_pub_date_not_after_trade_date", bad_pub), ("northbound_post_cutoff_non_quarterly_freq", bad_freq)) if c > 0]
    return reasons, {"non_quarter_end_after_20240817": non_qe, "quarterly_pub_date_le_trade_date": bad_pub, "post_cutoff_non_quarterly_freq": bad_freq}

def _sample_factor_where(legacy_conn: duckdb.DuckDBPyConnection, spec: ReconcileSpec, date_pair: tuple[str, str], inst_pair: tuple[str, str], t_where: str, t_params: list[Any], l_where: str, l_params: list[Any]) -> tuple[str, list[Any], str, list[Any]]:
    q_leg, (d_t, d_l), (i_t, i_l) = _sql_ref(spec.legacy_table), date_pair, inst_pair
    all_dates = [r[0] for r in legacy_conn.execute(f"SELECT DISTINCT CAST({identifier(d_l)} AS DATE) AS d FROM {q_leg}{l_where} ORDER BY d", l_params).fetchall() if r[0] is not None]
    all_insts = [str(r[0]) for r in legacy_conn.execute(f"SELECT DISTINCT {identifier(i_l)} AS s FROM {q_leg}{l_where} ORDER BY s", l_params).fetchall() if r[0] is not None]
    n_d, n_i = min(spec.sample_dates or len(all_dates), len(all_dates)), min(spec.sample_instruments or len(all_insts), len(all_insts))
    picked_dates = list(dict.fromkeys(all_dates[int(idx)] for idx in np.linspace(0, len(all_dates) - 1, n_d))) if n_d else []
    picked_insts = all_insts[:n_i]
    if not picked_dates and not picked_insts: return t_where, t_params, l_where, l_params
    def _augment(base_w: str, base_p: list[Any], d_col: str, i_col: str) -> tuple[str, list[Any]]:
        parts, ps = [], []
        if picked_dates: parts.append(f"CAST({identifier(d_col)} AS DATE) IN ({','.join('CAST(? AS DATE)' for _ in picked_dates)})"); ps.extend(x.isoformat() if hasattr(x, "isoformat") else str(x) for x in picked_dates)
        if picked_insts: parts.append(f"{identifier(i_col)} IN ({','.join('?' for _ in picked_insts)})"); ps.extend(picked_insts)
        extra = f"({' OR '.join(parts)})"
        return (f"{base_w} AND {extra}" if base_w else f" WHERE {extra}"), [*base_p, *ps]
    return (*_augment(t_where, t_params, d_t, i_t), *_augment(l_where, l_params, d_l, i_l))

def _compare_discrete(st: pd.Series, sl: pd.Series, *, is_bool: bool) -> dict[str, Any]:
    nt, nl = pd.notna(st), pd.notna(sl)
    both, n_both = nt & nl, int((nt & nl).sum())
    if n_both == 0: return {"compared": 0, "match_ratio": 0.0 if bool((nt | nl).any()) else 1.0}
    matches = sum((a := _parse_bool(x)) is not None and a == _parse_bool(y) for x, y in zip(st[both], sl[both])) if is_bool else sum(_norm_val(x) == _norm_val(y) for x, y in zip(st[both], sl[both]))
    return {"compared": n_both, "match_ratio": float(matches / n_both)}

def reconcile_table(target_conn: duckdb.DuckDBPyConnection, legacy_conn: duckdb.DuckDBPyConnection, spec: ReconcileSpec) -> ReconcileReport:
    """Run read-only pre-join uniqueness, recall, numeric/bool/exact tolerance, and special checks."""
    key_pairs, val_pairs, bool_pairs, exact_pairs = (tuple(_col_pair(c) for c in g) for g in (spec.join_keys, spec.value_columns, spec.bool_columns, spec.exact_columns))
    date_pair = spec.resolved_date_pair()
    t_date, l_date = date_pair if date_pair else (None, None)
    t_where, t_params = _date_where(t_date, spec.overlap_start, spec.overlap_end)
    l_where, l_params = _date_where(l_date, spec.overlap_start, spec.overlap_end)
    if (spec.sample_dates or spec.sample_instruments) and date_pair is not None and len(key_pairs) >= 2:
        inst_pair = next((p for p in key_pairs if p != date_pair), key_pairs[0])
        t_where, t_params, l_where, l_params = _sample_factor_where(legacy_conn, spec, date_pair, inst_pair, t_where, t_params, l_where, l_params)
    t_total, t_distinct = _count_total_and_distinct(target_conn, spec.target_table, [p[0] for p in key_pairs], t_date, t_where, t_params)
    l_total, l_distinct = _count_total_and_distinct(legacy_conn, spec.legacy_table, [p[1] for p in key_pairs], l_date, l_where, l_params)
    run_nb = spec.special_check == "northbound_quarterly" or (spec.special_check is None and normalize_table_ref(spec.target_table)[1] == "equity_northbound_holding_1d")
    reasons, special_metrics = check_northbound_quarterly_invariants(target_conn, spec.target_table) if run_nb else ([], {})
    if spec.require_unique_keys and (t_total != t_distinct or l_total != l_distinct):
        reasons.append("duplicate_join_keys"); special_metrics.update({"target_duplicate_rows": t_total - t_distinct, "legacy_duplicate_rows": l_total - l_distinct})
        return ReconcileReport(spec.label, spec.target_table, spec.legacy_table, False, reasons, t_total, l_total, t_distinct, l_distinct, special_metrics=special_metrics)
    if l_distinct == 0:
        reasons.append("empty_overlap")
        return ReconcileReport(spec.label, spec.target_table, spec.legacy_table, False, reasons, t_total, l_total, t_distinct, l_distinct, special_metrics=special_metrics)
    all_pairs = list(dict.fromkeys((*key_pairs, *val_pairs, *bool_pairs, *exact_pairs)))
    t_df = _fetch_frame(target_conn, spec.target_table, [(p[0], p[0]) for p in all_pairs], t_date, t_where, t_params)
    l_df = _fetch_frame(legacy_conn, spec.legacy_table, [(p[0], p[1]) for p in all_pairs], l_date, l_where, l_params)
    key_names = [p[0] for p in key_pairs]
    for k in key_names: t_df[k], l_df[k] = t_df[k].astype(object).map(_norm_val), l_df[k].astype(object).map(_norm_val)
    if not spec.require_unique_keys:
        t_df, l_df = t_df.drop_duplicates(subset=key_names, keep="last"), l_df.drop_duplicates(subset=key_names, keep="last")
    merged = pd.merge(t_df, l_df, on=key_names, how="inner", suffixes=("_t", "_l"))
    matched, recall = int(len(merged)), len(merged) / l_distinct
    if recall < spec.min_recall: reasons.append("recall_below_threshold")
    _pair = lambda col: (merged[f"{col}_t"], merged[f"{col}_l"]) if f"{col}_t" in merged.columns else (merged[col], merged[col])
    val_metrics: dict[str, dict[str, Any]] = {}
    for col, _ in val_pairs:
        st, sl = _pair(col); nt, nl = pd.notna(st), pd.notna(sl); both, n_both = nt & nl, int((nt & nl).sum())
        if n_both == 0:
            ratio, max_diff = (0.0 if bool((nt | nl).any()) else 1.0), 0.0
        else:
            a, b = st[both].to_numpy(dtype=np.float64), sl[both].to_numpy(dtype=np.float64)
            finite = np.isfinite(a) & np.isfinite(b)
            ratio = float(np.mean(np.where(finite, np.abs(a - b) <= (spec.atol + spec.rtol * np.abs(b)), a == b)))
            max_diff = float(np.max(np.abs(a[finite] - b[finite]))) if bool(finite.any()) else 0.0
        val_metrics[col] = {"compared": n_both, "within_tol_ratio": ratio, "max_abs_diff": max_diff}
        if ratio < spec.min_within_tol_ratio: reasons.append(f"value_drift:{col}")
    bool_metrics = {c: _compare_discrete(*_pair(c), is_bool=True) for c, _ in bool_pairs}
    exact_metrics = {c: _compare_discrete(*_pair(c), is_bool=False) for c, _ in exact_pairs}
    reasons.extend(f"bool_mismatch:{c}" for c, m in bool_metrics.items() if m["match_ratio"] < spec.min_bool_match_ratio)
    reasons.extend(f"exact_mismatch:{c}" for c, m in exact_metrics.items() if m["match_ratio"] < spec.min_exact_match_ratio)
    return ReconcileReport(spec.label, spec.target_table, spec.legacy_table, not reasons, reasons, t_total, l_total, t_distinct, l_distinct, matched, recall, val_metrics, bool_metrics, exact_metrics, special_metrics)

_IK = (("instrument_id", "stock_code"), ("trade_date", "date"))
DEFAULT_RECONCILE_SPECS: tuple[ReconcileSpec, ...] = (
    ReconcileSpec("main.ref_security_master", "main.security_master", None, None, (("instrument_id", "stock_code"),), exact_columns=(("list_date", "start_date"),), min_recall=1.0, min_exact_match_ratio=1.0),
    ReconcileSpec("main.ref_trading_calendar", "main.trading_calendar", "2016-01-04", "2026-09-30", ("calendar_id", ("trade_date", "date")), bool_columns=("is_open",), min_recall=1.0, min_bool_match_ratio=1.0),
    ReconcileSpec("main.equity_st_status_1d", "main.historical_st_daily", "2016-01-04", "2026-09-30", _IK, bool_columns=("is_st",), min_recall=0.999, min_bool_match_ratio=0.9999),
    ReconcileSpec("main.equity_industry_membership_1d", "main.industry_membership", "2016-01-04", "2021-12-10", _IK, exact_columns=("sw_l1_code", "sw_l2_code", "zjw_code"), min_recall=0.995, min_exact_match_ratio=0.995, name="main.equity_industry_membership_1d:pre_20211213"),
    ReconcileSpec("main.equity_industry_membership_1d", "main.industry_membership", "2021-12-13", "2026-09-30", _IK, exact_columns=("zjw_code",), min_recall=0.995, min_exact_match_ratio=0.995, name="main.equity_industry_membership_1d:post_20211213"),
    ReconcileSpec("flow.equity_money_flow_1d", "main.money_flow_daily", "2016-01-04", "2026-09-30", _IK, value_columns=("change_pct", "net_amount_main", "net_pct_main", "net_amount_xl", "net_pct_xl", "net_amount_l", "net_pct_l", "net_amount_m", "net_pct_m", "net_amount_s", "net_pct_s"), min_recall=0.999, rtol=1e-5, atol=1e-4, min_within_tol_ratio=0.999),
    ReconcileSpec("flow.equity_margin_trading_1d", "main.margin_trading_daily", "2016-01-04", "2026-09-29", _IK, value_columns=("fin_value", "fin_buy_value", "fin_refund_value", "sec_value", "sec_sell_value", "sec_refund_value", "fin_sec_value"), min_recall=0.999, rtol=1e-5, atol=1e-2, min_within_tol_ratio=0.999),
    ReconcileSpec("flow.equity_northbound_holding_1d", "main.northbound_holding_daily", "2019-01-02", "2026-06-30", _IK, value_columns=("share_number", "share_ratio"), min_recall=0.995, rtol=1e-5, atol=1e-4, special_check="northbound_quarterly"),
    ReconcileSpec("flow.event_billboard_daily", "main.billboard_events", "2016-01-04", "2026-09-30", (("trade_date", "date"), ("instrument_id", "stock_code"), "abnormal_code", "direction", "rank", "sales_depart_name"), value_columns=("buy_value", "sell_value", "total_value", "net_value", "amount"), min_recall=0.995, rtol=1e-5, atol=1e-2),
    ReconcileSpec("corp.corporate_dividend_events", "main.dividend_events", "2016-01-01", "2026-06-30", (("instrument_id", "stock_code"), "report_date", "lifecycle_stage"), value_columns=(("cash_dividend_per_10", "bonus_ratio_rmb"), ("bonus_share_per_10", "dividend_ratio"), ("transfer_share_per_10", "transfer_ratio")), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("corp.corporate_capital_change_events", "main.capital_change_events", "2016-01-01", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "change_date"), value_columns=("share_total", "share_non_trade", "share_limited", ("share_trade", "share_trade_total")), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("corp.corporate_unlock_events", "main.limited_share_unlock_events", "2016-01-04", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "shareholder_name", ("expected_unlock_date", "expected_unlimited_date")), value_columns=(("expected_num", "expected_unlimited_number"), ("actual_num", "actual_unlimited_number"), ("actual_ratio", "actual_unlimited_ratio")), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("corp.corporate_pledge_events", "main.shares_pledge_events", "2016-01-04", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "pledgor", "start_date"), value_columns=("pledge_number", "pledge_total_ratio", "unpledged_number"), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("corp.corporate_freeze_events", "main.shares_frozen_events", "2016-01-04", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "frozen_person", "start_date"), value_columns=("frozen_number", "frozen_total_ratio", "unfrozen_number"), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("corp.shareholder_count_events", "main.holder_num", "2016-01-04", "2026-09-29", (("instrument_id", "stock_code"), "pub_date", "end_date"), value_columns=("share_holders", "a_share_holders", "b_share_holders", "h_share_holders"), min_recall=0.995, rtol=1e-5, atol=1e-6),
    ReconcileSpec("corp.shareholder_top10_events", "main.shareholder_top10_events", "2016-01-01", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "end_date", "holder_scope", "holder_rank"), value_columns=("share_number", "share_ratio"), exact_columns=("shareholder_name",), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("corp.shareholder_change_events", "main.shareholder_share_change_events", "2019-01-02", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "end_date", "shareholder_name"), value_columns=("change_number", "change_ratio", "price_ceiling", "after_change_ratio"), exact_columns=(("change_type", "type"),), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("corp.fund_holding_events", "main.fund_portfolio_stock_events", "2016-01-20", "2026-08-31", ("fund_code", ("instrument_id", "stock_code"), "report_end_date", "pub_date", "report_type_id"), value_columns=("rank", "shares", "market_cap", "proportion"), min_recall=0.99, rtol=1e-4, atol=1e-6, date_column="pub_date"),
    ReconcileSpec("corp.fund_share_1d", "main.regime_all_a_fund_share_daily_events", "2016-01-04", "2026-09-30", ("fund_code", ("trade_date", "observation_date")), value_columns=("shares",), exact_columns=("exchange_code",), min_recall=0.995, rtol=1e-5, atol=1e-6),
    ReconcileSpec("alt.event_earnings_forecast", "main.earnings_forecast_events", "2016-01-01", "2026-09-29", (("instrument_id", "stock_code"), "pub_date", "report_date"), value_columns=("profit_min", "profit_max", "profit_last", "change_min", "change_max"), exact_columns=(("forecast_type_id", "forecast_type"),), min_recall=0.99, rtol=1e-4, atol=1e-6),
    ReconcileSpec("alt.event_audit_opinion", "main.audit_opinion_events", "2016-01-04", "2026-08-31", (("instrument_id", "stock_code"), "pub_date", "report_date", "report_type"), exact_columns=("opinion_type_id", "opinion_type", "accounting_firm"), min_recall=0.995, min_exact_match_ratio=0.999),
    ReconcileSpec("alt.event_management_appointment", "main.management_appointment_events", "2016-02-24", "2026-09-30", (("instrument_id", "stock_code"), "pub_date", "person_id", "title"), exact_columns=("person_name", "title_class_id", "start_date", "leave_date", "on_job"), min_recall=0.99, min_exact_match_ratio=0.995),
    ReconcileSpec("alt.event_employee_info", "main.employee_info_events", "2016-01-16", "2026-09-24", (("instrument_id", "stock_code"), "pub_date", "end_date"), value_columns=("employee", "retirement", "graduate_rate", "college_rate", "middle_rate"), min_recall=0.995, rtol=1e-4, atol=1e-6),
    ReconcileSpec("alt.macro_indicator_events", "main.regime_factor1_macro_events", "2016-01-09", "2026-09-30", ("source_table", "source_record_id", "indicator_id"), value_columns=("value", "yoy", "mom"), exact_columns=("event_date",), min_recall=0.99, rtol=1e-5, atol=1e-6, require_unique_keys=True, date_column=("pub_date", "availability_date")),
    ReconcileSpec("alt.derivatives_index_futures_1d", "main.regime_factor1_index_futures_daily", "2016-01-04", "2026-09-30", ("contract_id", ("trade_date", "event_date")), value_columns=("open", "high", "low", "close", "volume", "money", "open_interest"), min_recall=0.995, rtol=1e-3, atol=1e-4),
    ReconcileSpec("alt.derivatives_option_daily_1d", "main.regime_factor1_derivatives_daily", "2016-01-04", "2026-09-30", ("contract_id", ("trade_date", "event_date")), value_columns=("open", "high", "low", "close", "settle_price", "volume", "open_interest", "exercise_price"), min_recall=0.99, rtol=1e-4, atol=1e-4),
    ReconcileSpec("alt.equity_jq_factor_data_1d", "main.factor_data", "2016-01-04", "2026-09-30", _IK, value_columns=JQ_FACTOR_56_COLUMNS, min_recall=0.995, rtol=1e-4, atol=1e-6, min_within_tol_ratio=0.995, sample_dates=10, sample_instruments=50),
)

def select_specs(names: Sequence[str] | None = None) -> tuple[ReconcileSpec, ...]:
    if not names: return DEFAULT_RECONCILE_SPECS
    wanted = {n.strip().lower() for n in names if n.strip()}
    if not (selected := tuple(s for s in DEFAULT_RECONCILE_SPECS if s.label.lower() in wanted or s.target_table.lower() in wanted)):
        raise KeyError(f"No matching reconcile specs for: {sorted(wanted)}")
    return selected

def reconcile_duckdb_files(target_db: str | Path, legacy_db: str | Path, specs: Sequence[ReconcileSpec] = DEFAULT_RECONCILE_SPECS) -> dict[str, Any]:
    """Open both DuckDB databases strictly read-only via ``connect_read_only`` and run all specs."""
    with connect_read_only(target_db, bindings={}) as target_conn, connect_read_only(legacy_db, bindings={}) as legacy_conn:
        reports = [reconcile_table(target_conn, legacy_conn, spec).to_dict() for spec in specs]
    return {"passed": all(r["passed"] for r in reports), "total_specs": len(reports), "passed_specs": sum(1 for r in reports if r["passed"]), "failed_specs": [r["spec_name"] for r in reports if not r["passed"]], "reports": reports}

def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point ``reconcile-gapfill-duckdb``."""
    parser = argparse.ArgumentParser(prog="reconcile-gapfill-duckdb")
    parser.add_argument("--target-db", required=True, type=Path); parser.add_argument("--legacy-db", required=True, type=Path)
    parser.add_argument("--table", action="append", default=None); parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        summary = reconcile_duckdb_files(args.target_db, args.legacy_db, select_specs(args.table))
    except (duckdb.Error, ValueError, KeyError, OSError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False)); return 2
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True); args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if summary["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
