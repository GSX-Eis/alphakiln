"""Spec-First, I1 PIT, pagination, bisection, idempotency, and standalone tests for Tier 2 (NERE-3663)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import pytest

from data_pipeline.extractors import jq_gapfill_tier2 as tier2
from data_pipeline.extractors.jq_gapfill_tier2 import (
    BILLBOARD_DATASET,
    MARGIN_TRADING_DATASET,
    MONEY_FLOW_DATASET,
    NORTHBOUND_DATASET,
    TIER2_TABLE_SPECS,
    build_tier2_window_configs,
    extract_tier2_chunk,
    normalize_northbound_holdings,
    paginate_orm_by_id,
    register_tier2_specs,
    run_remote_chunk,
)
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, verify_local_chunk
from data_pipeline.loaders import cn_equity_gapfill_specs as specs_mod
from data_pipeline.loaders.cn_equity_gapfill_loader import ChunkInput, compute_file_sha256, load_chunks
from data_pipeline.loaders.cn_equity_gapfill_specs import TIER1_TABLE_SPECS, get_table_spec

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_spec_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(specs_mod, "_REGISTRY", {spec.dataset: spec for spec in TIER1_TABLE_SPECS})


# ---------------------------------------------------------------------------
# Minimal in-memory Fake JoinQuant ORM & Function API (zero network)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Expr:
    col: str
    op: str
    val: Any


class _Col:
    def __init__(self, name: str) -> None:
        self.name = name

    def __ge__(self, other: Any) -> _Expr: return _Expr(self.name, ">=", other)
    def __le__(self, other: Any) -> _Expr: return _Expr(self.name, "<=", other)
    def __gt__(self, other: Any) -> _Expr: return _Expr(self.name, ">", other)
    def in_(self, values: list[Any]) -> _Expr: return _Expr(self.name, "in", set(values))
    def asc(self) -> tuple[str, bool]: return (self.name, True)


class _FakeTable:
    def __init__(self, name: str, df: pd.DataFrame) -> None:
        self._name = name
        self._df = df.copy()
        for col in ("id", "day", "link_id", "code", "type_id"):
            setattr(self, col, _Col(col))


class _FakeQuery:
    def __init__(self, table: _FakeTable) -> None:
        self.table = table
        self.filters: list[_Expr] = []
        self.order: tuple[str, bool] | None = None
        self.limit_n: int | None = None

    def filter(self, *exprs: _Expr) -> _FakeQuery:
        self.filters.extend(exprs)
        return self

    def order_by(self, order: tuple[str, bool]) -> _FakeQuery:
        self.order = order
        return self

    def limit(self, n: int) -> _FakeQuery:
        self.limit_n = int(n)
        return self


class _FakeFinance:
    def __init__(self, hold_df: pd.DataFrame, cal_df: pd.DataFrame, *, server_cap: int = 5000) -> None:
        self.STK_HK_HOLD_INFO = _FakeTable("STK_HK_HOLD_INFO", hold_df)
        self.STK_EXCHANGE_LINK_CALENDAR = _FakeTable("STK_EXCHANGE_LINK_CALENDAR", cal_df)
        self.server_cap = server_cap
        self.query_count = 0

    def run_query(self, q: _FakeQuery) -> pd.DataFrame:
        self.query_count += 1
        df = q.table._df.copy()
        for expr in q.filters:
            if expr.op == ">=":
                df = df[df[expr.col].astype(str) >= str(expr.val)]
            elif expr.op == "<=":
                df = df[df[expr.col].astype(str) <= str(expr.val)]
            elif expr.op == ">":
                df = df[df[expr.col] > expr.val]
            elif expr.op == "in":
                df = df[df[expr.col].isin(expr.val)]
        if q.order is not None:
            col, asc = q.order
            df = df.sort_values(col, ascending=asc, kind="mergesort")
        cap = min(q.limit_n or self.server_cap, self.server_cap)
        return df.head(cap).reset_index(drop=True)


_UNSET: Any = object()


def _make_jq_api(
    *,
    hold_df: pd.DataFrame | None = None,
    cal_df: pd.DataFrame | None = None,
    money_flow_fn: Any = None,
    mtss_fn: Any = None,
    billboard_fn: Any = None,
    securities_df: pd.DataFrame | None = None,
    trade_days: Any = _UNSET,
) -> SimpleNamespace:
    fin = _FakeFinance(
        hold_df if hold_df is not None else pd.DataFrame(columns=["id", "day", "link_id", "code", "share_number", "share_ratio"]),
        cal_df if cal_df is not None else pd.DataFrame(columns=["id", "day", "link_id", "type_id"]),
    )
    if trade_days is _UNSET:
        if cal_df is not None and len(cal_df) > 0 and "day" in cal_df.columns:
            if "type_id" in cal_df.columns:
                derived = sorted({d for d in cal_df.loc[cal_df["type_id"].isin(tier2.LINK_CALENDAR_OPEN_TYPE_IDS), "day"].tolist()})
            else:
                derived = sorted(set(cal_df["day"].tolist()))
            get_trade_days_fn = lambda: derived
        else:
            get_trade_days_fn = lambda: []
    elif callable(trade_days):
        get_trade_days_fn = trade_days
    else:
        get_trade_days_fn = lambda: trade_days
    return SimpleNamespace(
        finance=fin,
        query=lambda tbl: _FakeQuery(tbl),
        get_money_flow=money_flow_fn or (lambda *a, **kw: pd.DataFrame()),
        get_mtss=mtss_fn or (lambda *a, **kw: pd.DataFrame()),
        get_billboard_list=billboard_fn or (lambda *a, **kw: pd.DataFrame()),
        get_all_securities=lambda types=None, date=None: (
            securities_df if securities_df is not None else pd.DataFrame(columns=["start_date", "end_date"])
        ),
        get_all_trade_days=get_trade_days_fn,
    )


def _synthetic_link_calendar(start: date, end: date, *, closed: set[date], links: tuple[int, ...] = (310001, 310002)) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rid = 1
    d = start
    while d <= end:
        for lid in links:
            if d.weekday() >= 5:
                tid, tname = 312002, "周末"
            elif d in closed:
                tid, tname = 312003, "全天休市"
            else:
                tid, tname = 312001, "正常交易日"
            rows.append({"id": rid, "day": d.isoformat(), "link_id": lid, "type_id": tid, "type": tname})
            rid += 1
        d += timedelta(days=1)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Contract Alignment & Window Planning
# ---------------------------------------------------------------------------
def test_tier2_specs_registration_and_window_planner(tmp_path: Path) -> None:
    specs = register_tier2_specs()
    assert len(specs) == 4
    assert {s.qualified_name for s in specs} == {
        MONEY_FLOW_DATASET, MARGIN_TRADING_DATASET, NORTHBOUND_DATASET, BILLBOARD_DATASET,
    }
    nb_spec = get_table_spec(NORTHBOUND_DATASET)
    assert nb_spec.pit_clock_column == "pub_date"
    assert nb_spec.sort_keys == ("pub_date", "trade_date", "instrument_id")
    assert set(nb_spec.effective_not_null_columns) >= {
        "instrument_id", "trade_date", "pub_date", "pub_date_source", "link_id", "disclosure_freq", "source", "data_version",
    }
    bb_spec = get_table_spec(BILLBOARD_DATASET)
    assert bb_spec.primary_key == ("trade_date", "instrument_id", "abnormal_code", "direction", "rank", "sales_depart_name")
    assert bb_spec.sort_keys == ("trade_date", "instrument_id")

    # Idempotent re-registration succeeds; stock batching splits 1,200 stocks into 3x500 (mf) and 2x1,000 (mtss).
    assert register_tier2_specs() == TIER2_TABLE_SPECS
    stocks = [f"{i:06d}.XSHE" for i in range(1, 1201)]
    plans = build_tier2_window_configs(work_dir=tmp_path, start_date="2009-12-01", end_date="2010-06-30", securities=stocks)
    assert len(plans[MONEY_FLOW_DATASET].chunks) == 2 * 3  # 2010Q1, 2010Q2 x 3 batches of 500
    assert plans[MONEY_FLOW_DATASET].chunks[0].config["start_date"] == "2010-01-04"
    assert len(plans[MARGIN_TRADING_DATASET].chunks) == 2 * 2  # 2010Q1 (clamped 03-31), 2010Q2 x 2 batches of 1000
    assert plans[MARGIN_TRADING_DATASET].chunks[0].config["start_date"] == "2010-03-31"
    assert len(plans[NORTHBOUND_DATASET].chunks) == 0  # earliest 2017-03-17 > 2010-06-30
    assert [c.chunk_id for c in plans[BILLBOARD_DATASET].chunks] == ["2009Q4", "2010Q1", "2010Q2"]


# ---------------------------------------------------------------------------
# Spec-First #1: I1 Northbound quarterly 5th-open-day pub_date & no ffill
# ---------------------------------------------------------------------------
def test_ce1_northbound_quarterly_5th_open_day_and_southbound_filter() -> None:
    # Closed holidays in Oct 2024: Oct 1-7 (National Day) and Oct 11 (Chung Yeung).
    # Open days strictly after 2024-09-30: Oct 8 (#1), Oct 9 (#2), Oct 10 (#3), Oct 14 (#4), Oct 15 (#5).
    closed = {date(2024, 10, d) for d in range(1, 8)} | {date(2024, 10, 11)}
    cal_df = _synthetic_link_calendar(date(2024, 8, 18), date(2024, 10, 20), closed=closed)
    # Also inject a southbound link_id=310003 calendar row that must be ignored.
    cal_df = pd.concat([cal_df, pd.DataFrame([{"id": 99999, "day": "2024-10-01", "link_id": 310003, "type_id": 312001, "type": "正常交易日"}])], ignore_index=True)

    hold_df = pd.DataFrame([
        {"id": 10, "day": "2024-08-16", "link_id": 310001, "code": "600519.XSHG", "share_number": 100.0, "share_ratio": 1.1},
        {"id": 11, "day": "2024-08-17", "link_id": 310002, "code": "000001.XSHE", "share_number": 200.0, "share_ratio": 2.2},
        {"id": 12, "day": "2024-09-30", "link_id": 310001, "code": "600519.XSHG", "share_number": 120.0, "share_ratio": 1.3},
        {"id": 13, "day": "2024-09-30", "link_id": 310005, "code": "00700.XHKG", "share_number": 999.0, "share_ratio": 9.9},
    ])

    out_df, meta = normalize_northbound_holdings(hold_df, cal_df, start_date=date(2024, 7, 1), end_date=date(2024, 9, 30))
    assert meta["filtered_rows"] == 1  # link_id=310005 excluded
    assert meta["quarantined_rows"] == 0
    assert len(out_df) == 3  # no synthetic intermediate forward-filled rows created
    assert (out_df["link_id"].isin([310001, 310002])).all()

    by_key = {(r["instrument_id"], r["trade_date"]): r for r in out_df.to_dict("records")}
    r_daily = by_key[("600519.XSHG", date(2024, 8, 16))]
    assert r_daily["disclosure_freq"] == "daily" and r_daily["pub_date"] == date(2024, 8, 16) and r_daily["pub_date_source"] == "daily_eod"

    r_trans = by_key[("000001.XSHE", date(2024, 8, 17))]
    assert r_trans["disclosure_freq"] == "daily" and r_trans["pub_date"] == date(2024, 8, 17) and r_trans["pub_date_source"] == "daily_eod"

    r_qtr = by_key[("600519.XSHG", date(2024, 9, 30))]
    assert r_qtr["disclosure_freq"] == "quarterly"
    assert r_qtr["pub_date"] == date(2024, 10, 15)
    assert r_qtr["pub_date"] > r_qtr["trade_date"]
    assert r_qtr["pub_date_source"] == "exchange_link_5th_open_day"

    # I1 Prefix Invariance: perturbing future snapshot (2024-12-31) never alters rows with pub_date <= 2024-10-15.
    future_cal = _synthetic_link_calendar(date(2024, 8, 18), date(2025, 1, 20), closed=closed)
    perturbed = pd.concat([
        hold_df,
        pd.DataFrame([{"id": 99, "day": "2024-12-31", "link_id": 310001, "code": "600519.XSHG", "share_number": 9.9e9, "share_ratio": 99.0}]),
    ], ignore_index=True)
    out_future, _ = normalize_northbound_holdings(perturbed, future_cal)
    pd.testing.assert_frame_equal(
        out_future[out_future["pub_date"] <= date(2024, 10, 15)].reset_index(drop=True),
        out_df.reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Spec-First #2: I1 Fail-closed quarantine when < 5 open link days remain
# ---------------------------------------------------------------------------
def test_ce2_northbound_unverifiable_pub_date_quarantined_fail_closed(tmp_path: Path) -> None:
    # Only 4 open days strictly after 2024-09-30 (Oct 8, 9, 10, 14) -> cannot verify 5th open day.
    closed = {date(2024, 10, d) for d in range(1, 8)} | {date(2024, 10, 11)}
    short_cal = _synthetic_link_calendar(date(2024, 8, 18), date(2024, 10, 14), closed=closed)
    hold_df = pd.DataFrame([
        {"id": 1, "day": "2024-08-16", "link_id": 310001, "code": "600519.XSHG", "share_number": 100.0, "share_ratio": 1.0},
        {"id": 2, "day": "2024-09-30", "link_id": 310001, "code": "600519.XSHG", "share_number": 120.0, "share_ratio": 1.2},
        {"id": 3, "day": "2024-09-30", "link_id": 310002, "code": "000001.XSHE", "share_number": 220.0, "share_ratio": 2.2},
    ])
    jq_api = _make_jq_api(hold_df=hold_df, cal_df=short_cal)
    cfg = {
        "dataset": NORTHBOUND_DATASET, "chunk_id": "2024Q3",
        "start_date": "2024-07-01", "end_date": "2024-09-30",
        "output_prefix": "ak_t2_nb_", "page_size": 5000,
    }
    cfg_path = tmp_path / "ak_t2_nb_2024Q3.config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    sidecar = run_remote_chunk(cfg_path, jq_api=jq_api)
    assert sidecar["rows"] == 1
    assert sidecar["quarantined_rows"] == 2
    assert sidecar["quarantine_reasons"] == {"unverifiable_northbound_pub_date": 2}
    written = pq.read_table(tmp_path / "ak_t2_nb_2024Q3.parquet").to_pandas()
    assert len(written) == 1
    assert written["trade_date"].iloc[0] == date(2024, 8, 16)
    assert written["pub_date"].iloc[0] == date(2024, 8, 16)


# ---------------------------------------------------------------------------
# Spec-First #3: ORM cursor pagination with non-monotonic IDs (small & 12,345 rows)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("total_rows", "page_size", "expected_pages"),
    [
        (13, 5, 3),
        (10, 5, 3),       # exact multiple of page_size triggers terminating empty page
        (12_345, 5000, 3),  # full production 5,000-row cap verification
    ],
    ids=["13_rows_p5", "exact_multiple_10_p5", "12345_rows_p5000"],
)
def test_ce3_orm_id_cursor_pagination_non_monotonic(total_rows: int, page_size: int, expected_pages: int) -> None:
    # Construct deliberately non-monotonic (day, id) order where later days can have smaller ids.
    ids = [(i * 7919) % (total_rows * 10) + i * 10 + 1 for i in range(total_rows)]
    base_day = date(2024, 1, 2)
    days = [(base_day + timedelta(days=(total_rows - i) % 30)).isoformat() for i in range(total_rows)]
    hold_df = pd.DataFrame({
        "id": ids,
        "day": days,
        "link_id": [310001] * total_rows,
        "code": [f"{(i % 900) + 100:06d}.XSHG" for i in range(total_rows)],
        "share_number": [float(i) for i in range(total_rows)],
        "share_ratio": [0.5] * total_rows,
    })
    jq_api = _make_jq_api(hold_df=hold_df)
    stats = {"api_calls": 0, "api_raw_rows": 0}
    tbl = jq_api.finance.STK_HK_HOLD_INFO
    out = paginate_orm_by_id(jq_api, tbl, (tbl.link_id.in_([310001, 310002]),), page_size=page_size, stats=stats)

    assert len(out) == total_rows
    assert set(out["id"].tolist()) == set(ids)
    assert out["id"].is_monotonic_increasing
    assert stats["api_calls"] == expected_pages
    assert stats["api_raw_rows"] == total_rows


# ---------------------------------------------------------------------------
# Spec-First #4: Recursive bisection for money_flow / mtss / billboard + 429 pass-through
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dataset", "api_attr", "max_span_days", "max_stocks"),
    [
        (MONEY_FLOW_DATASET, "get_money_flow", 15, 2),
        (MARGIN_TRADING_DATASET, "get_mtss", 15, 2),
        (BILLBOARD_DATASET, "get_billboard_list", 15, None),
    ],
    ids=["money_flow", "margin_trading", "billboard"],
)
def test_ce4_function_api_recursive_bisection_matches_oracle(
    dataset: str, api_attr: str, max_span_days: int, max_stocks: int | None
) -> None:
    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600519.XSHG"]
    dates = [date(2024, 4, 1) + timedelta(days=i * 7) for i in range(6)]

    if dataset == MONEY_FLOW_DATASET:
        oracle_raw = pd.DataFrame([
            {"date": d.isoformat(), "sec_code": s, "change_pct": 1.5, "net_amount_main": float(idx), "net_pct_main": 0.2,
             "net_amount_xl": 1.0, "net_pct_xl": 0.1, "net_amount_l": 2.0, "net_pct_l": 0.1,
             "net_amount_m": -1.0, "net_pct_m": -0.1, "net_amount_s": -2.0, "net_pct_s": -0.1}
            for idx, (d, s) in enumerate((d, s) for d in dates for s in stocks)
        ])
    elif dataset == MARGIN_TRADING_DATASET:
        oracle_raw = pd.DataFrame([
            {"date": d.isoformat(), "sec_code": s, "fin_value": 1000.0 + idx, "fin_buy_value": 100.0,
             "fin_refund_value": 50.0, "sec_value": 200.0, "sec_sell_value": 20.0, "sec_refund_value": 10.0,
             "fin_sec_value": 1200.0 + idx}
            for idx, (d, s) in enumerate((d, s) for d in dates for s in stocks)
        ])
    else:
        oracle_raw = pd.DataFrame([
            {"day": d.isoformat(), "code": s, "abnormal_code": 106001, "abnormal_name": "涨幅偏离",
             "direction": "All" if idx % 2 == 0 else "BUY", "rank": 0 if idx % 2 == 0 else 1,
             "sales_depart_name": None if idx % 2 == 0 else " 机构专用 ", "buy_value": 500.0 + idx,
             "buy_rate": 10.0, "sell_value": 100.0, "sell_rate": 2.0, "total_value": 600.0 + idx,
             "net_value": 400.0 + idx, "amount": 5000.0}
            for idx, (d, s) in enumerate((d, s) for d in dates for s in stocks[:2])
        ])

    def _flaky_api(sec_arg: Any, *, start_date: str, end_date: str) -> pd.DataFrame:
        s_d, e_d = date.fromisoformat(start_date), date.fromisoformat(end_date)
        if (e_d - s_d).days > max_span_days or (max_stocks is not None and sec_arg is not None and len(sec_arg) > max_stocks):
            raise RuntimeError("simulated oversized window error")
        dcol = "day" if dataset == BILLBOARD_DATASET else "date"
        scol = "code" if dataset == BILLBOARD_DATASET else "sec_code"
        sub = oracle_raw[(oracle_raw[dcol] >= start_date) & (oracle_raw[dcol] <= end_date)]
        if sec_arg is not None:
            sub = sub[sub[scol].isin(sec_arg)]
        return sub.reset_index(drop=True)

    def _direct_api(sec_arg: Any, *, start_date: str, end_date: str) -> pd.DataFrame:
        return oracle_raw.copy()

    cfg: dict[str, Any] = {
        "dataset": dataset, "chunk_id": "2024Q2", "start_date": "2024-04-01", "end_date": "2024-06-30",
    }
    if dataset != BILLBOARD_DATASET:
        cfg["securities"] = stocks

    kw_key = {"get_money_flow": "money_flow_fn", "get_mtss": "mtss_fn", "get_billboard_list": "billboard_fn"}[api_attr]
    bisected_df, bisected_meta = extract_tier2_chunk(cfg, jq_api=_make_jq_api(**{kw_key: _flaky_api}))
    oracle_df, _ = extract_tier2_chunk(cfg, jq_api=_make_jq_api(**{kw_key: _direct_api}))

    assert bisected_meta["api_calls"] > 1
    pd.testing.assert_frame_equal(bisected_df, oracle_df)


def test_rate_limit_429_propagates_without_bisecting() -> None:
    calls = 0

    def _rl_api(*args: Any, **kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise RuntimeError("HTTP 429 Too Many Requests: quota exceeded")

    cfg = {
        "dataset": MONEY_FLOW_DATASET, "chunk_id": "2024Q2",
        "start_date": "2024-04-01", "end_date": "2024-06-30",
        "securities": ["000001.XSHE", "600519.XSHG"],
    }
    with pytest.raises(RuntimeError, match="429"):
        extract_tier2_chunk(cfg, jq_api=_make_jq_api(money_flow_fn=_rl_api))
    assert calls == 1  # never retried/bisected on rate limit


# ---------------------------------------------------------------------------
# Spec-First #5: flow.* 4-table DuckDB idempotency (second load inserted_rows == 0)
# ---------------------------------------------------------------------------
def test_ce5_flow_schema_four_tables_duckdb_idempotent_load(tmp_path: Path) -> None:
    register_tier2_specs()
    closed = {date(2024, 10, d) for d in range(1, 8)} | {date(2024, 10, 11)}
    cal_df = _synthetic_link_calendar(date(2024, 8, 18), date(2024, 10, 20), closed=closed)
    jq_api = _make_jq_api(
        hold_df=pd.DataFrame([
            {"id": 1, "day": "2024-08-16", "link_id": 310001, "code": "600519.XSHG", "share_number": 100.0, "share_ratio": 1.1},
            {"id": 2, "day": "2024-09-30", "link_id": 310001, "code": "600519.XSHG", "share_number": 120.0, "share_ratio": 1.3},
        ]),
        cal_df=cal_df,
        money_flow_fn=lambda secs, *, start_date, end_date: pd.DataFrame([
            {"date": "2024-08-16", "sec_code": "600519.XSHG", "change_pct": 1.2, "net_amount_main": 10.0, "net_pct_main": 0.5,
             "net_amount_xl": 5.0, "net_pct_xl": 0.2, "net_amount_l": 5.0, "net_pct_l": 0.3,
             "net_amount_m": -4.0, "net_pct_m": -0.2, "net_amount_s": -6.0, "net_pct_s": -0.3},
        ]),
        mtss_fn=lambda secs, *, start_date, end_date: pd.DataFrame([
            {"date": "2024-08-16", "sec_code": "600519.XSHG", "fin_value": 1000.0, "fin_buy_value": 100.0,
             "fin_refund_value": 80.0, "sec_value": 50.0, "sec_sell_value": 10.0, "sec_refund_value": 5.0, "fin_sec_value": 1050.0},
        ]),
        billboard_fn=lambda _s, *, start_date, end_date: pd.DataFrame([
            {"day": "2024-08-16", "code": "600519.XSHG", "abnormal_code": "106001", "abnormal_name": "涨幅偏离",
             "direction": "ALL", "rank": 0, "sales_depart_name": None, "buy_value": 500.0, "buy_rate": 5.0,
             "sell_value": 200.0, "sell_rate": 2.0, "total_value": 700.0, "net_value": 300.0, "amount": 10000.0},
        ]),
    )

    plans = build_tier2_window_configs(
        work_dir=tmp_path / "work", start_date="2024-07-01", end_date="2024-09-30", securities=["600519.XSHG"]
    )
    conn = duckdb.connect(":memory:")
    try:
        for ds, win_cfg in plans.items():
            assert len(win_cfg.chunks) == 1
            chunk = win_cfg.chunks[0]
            cfg_path = tmp_path / f"{win_cfg.task_prefix}{chunk.chunk_id}.config.json"
            cfg_path.write_bytes(chunk.canonical_config_bytes())
            sidecar = run_remote_chunk(cfg_path, output_dir=tmp_path, jq_api=jq_api)
            pq_path = tmp_path / f"{win_cfg.task_prefix}{chunk.chunk_id}.parquet"
            res_path = tmp_path / f"{win_cfg.task_prefix}{chunk.chunk_id}.result.json"
            verify_local_chunk(pq_path, res_path, chunk, default_expected_columns=win_cfg.expected_columns)

            ci = ChunkInput(chunk.chunk_id, pq_path, compute_file_sha256(pq_path), expected_rows=sidecar["rows"])
            r1 = load_chunks(conn, ds, [ci])
            r2 = load_chunks(conn, ds, [ci])
            assert r1.inserted_rows == sidecar["rows"] and r1.loaded_chunks == 1
            assert r2.inserted_rows == 0 and r2.skipped_chunks == 1 and r2.total_rows == sidecar["rows"]

        tables = {
            f"{s}.{t}"
            for s, t in conn.execute("SELECT table_schema, table_name FROM information_schema.tables WHERE table_schema = 'flow'").fetchall()
        }
        assert tables == {MONEY_FLOW_DATASET, MARGIN_TRADING_DATASET, NORTHBOUND_DATASET, BILLBOARD_DATASET}
        # Confirm NULL optional float columns in northbound landed as true SQL NULL (not IEEE NaN).
        nb_nulls = conn.execute("SELECT count(*) FROM flow.equity_northbound_holding_1d WHERE market_cap IS NULL").fetchone()[0]
        assert nb_nulls == 2
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Spec-First #6: Isolated PYTHONPATH standalone remote execution + verify_local_chunk
# ---------------------------------------------------------------------------
def test_ce6_standalone_remote_execution_without_alphakiln_package(tmp_path: Path) -> None:
    stub_dir = tmp_path / "jq_env"
    stub_dir.mkdir()
    (stub_dir / "jqdata.py").write_text(
        "import pandas as pd\n"
        "def get_money_flow(secs, start_date=None, end_date=None, fields=None):\n"
        "    return pd.DataFrame([{\n"
        "        'date': '2024-08-16', 'sec_code': secs[0], 'change_pct': 0.5,\n"
        "        'net_amount_main': 12.5, 'net_pct_main': 0.1, 'net_amount_xl': 6.0, 'net_pct_xl': 0.05,\n"
        "        'net_amount_l': 6.5, 'net_pct_l': 0.05, 'net_amount_m': -5.0, 'net_pct_m': -0.04,\n"
        "        'net_amount_s': -7.5, 'net_pct_s': -0.06,\n"
        "    }])\n",
        encoding="utf-8",
    )
    script_copy = tmp_path / "remote_cwd" / "jq_gapfill_tier2.py"
    script_copy.parent.mkdir()
    script_copy.write_text((ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier2.py").read_text(encoding="utf-8"), encoding="utf-8")

    cfg = {
        "dataset": MONEY_FLOW_DATASET, "chunk_id": "2024Q3_b000",
        "start_date": "2024-07-01", "end_date": "2024-09-30",
        "securities": ["600519.XSHG"], "output_prefix": "ak_t2_mf_",
        "source": "joinquant", "data_version": "v1",
    }
    chunk = ChunkSpec(
        chunk_id="2024Q3_b000",
        config=cfg,
        expected_columns=tuple(c for c, _ in tier2._TABLE_DEF_BY_DATASET[MONEY_FLOW_DATASET].columns),
    )
    cfg_path = script_copy.parent / "ak_t2_mf_2024Q3_b000.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(stub_dir)
    proc = subprocess.run(
        [sys.executable, str(script_copy), "--config", str(cfg_path)],
        cwd=str(script_copy.parent),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    pq_path = script_copy.parent / "ak_t2_mf_2024Q3_b000.parquet"
    res_path = script_copy.parent / "ak_t2_mf_2024Q3_b000.result.json"
    sidecar, row_count = verify_local_chunk(pq_path, res_path, chunk, default_expected_columns=chunk.expected_columns)
    assert row_count == 1
    assert sidecar["api_calls"] == 1 and sidecar["api_raw_rows"] == 1 and sidecar["quarantined_rows"] == 0


def test_extra_boundaries_per_link_quarantine_calendar_conflict_and_cursor_guard() -> None:
    # Per-link isolation: 310001 has 5 open days after 2024-09-30, 310002 has only 4 -> only 310002 quarantined.
    closed = {date(2024, 10, d) for d in range(1, 8)} | {date(2024, 10, 11)}
    cal_sh = _synthetic_link_calendar(date(2024, 8, 18), date(2024, 10, 15), closed=closed, links=(310001,))
    cal_sz = _synthetic_link_calendar(date(2024, 8, 18), date(2024, 10, 14), closed=closed, links=(310002,))
    cal_df = pd.concat([cal_sh, cal_sz], ignore_index=True)
    hold_df = pd.DataFrame([
        {"id": 1, "day": "2024-09-30", "link_id": 310001, "code": "600519.XSHG", "share_number": 100.0, "share_ratio": 1.0},
        {"id": 2, "day": "2024-09-30", "link_id": 310002, "code": "000001.XSHE", "share_number": 200.0, "share_ratio": 2.0},
    ])
    out, meta = normalize_northbound_holdings(hold_df, cal_df)
    assert len(out) == 1 and out["instrument_id"].iloc[0] == "600519.XSHG" and out["pub_date"].iloc[0] == date(2024, 10, 15)
    assert meta["quarantined_rows"] == 1 and meta["quarantine_reasons"] == {"unverifiable_northbound_pub_date": 1}

    # Conflicting calendar open/closed state on the same (link_id, day) fails closed.
    conflict_cal = pd.DataFrame([
        {"id": 1, "day": "2024-10-08", "link_id": 310001, "type_id": 312001},
        {"id": 2, "day": "2024-10-08", "link_id": 310001, "type_id": 312003},
    ])
    with pytest.raises(ValueError, match="Conflicting link calendar"):
        normalize_northbound_holdings(hold_df, conflict_cal)

    # Non-advancing ORM cursor fails closed instead of looping forever.
    class _BrokenFinance:
        STK_HK_HOLD_INFO = _FakeTable("STK_HK_HOLD_INFO", pd.DataFrame())
        def run_query(self, q: Any) -> pd.DataFrame:
            return pd.DataFrame([{"id": 5}, {"id": 6}])

    bad_api = SimpleNamespace(finance=_BrokenFinance(), query=lambda tbl: _FakeQuery(tbl))
    with pytest.raises(RuntimeError, match="Non-advancing or duplicate ORM cursor"):
        paginate_orm_by_id(bad_api, bad_api.finance.STK_HK_HOLD_INFO, (), page_size=2)

    # NaN instrument/direction/abnormal_code rows are quarantined instead of turning into literal 'nan'/'NAN'.
    nan_bb_api = _make_jq_api(
        billboard_fn=lambda _s, *, start_date, end_date: pd.DataFrame([
            {"day": "2024-08-16", "code": float("nan"), "abnormal_code": "106001", "direction": "BUY", "rank": 1, "sales_depart_name": "A"},
            {"day": "2024-08-16", "code": "600519.XSHG", "abnormal_code": "106001", "direction": float("nan"), "rank": 1, "sales_depart_name": "A"},
            {"day": "2024-08-16", "code": "600519.XSHG", "abnormal_code": "106001", "direction": "BUY", "rank": 1, "sales_depart_name": "Valid"},
        ])
    )
    bb_df, bb_meta = extract_tier2_chunk(
        {"dataset": BILLBOARD_DATASET, "chunk_id": "2024Q3", "start_date": "2024-08-01", "end_date": "2024-08-31"},
        jq_api=nan_bb_api,
    )
    assert len(bb_df) == 1 and bb_df["sales_depart_name"].iloc[0] == "Valid"
    assert bb_meta["quarantined_rows"] == 2

    # Invalid explicit page_size=0 fails closed instead of silently falling back to default 5000.
    with pytest.raises(ValueError, match="Invalid page_size"):
        extract_tier2_chunk(
            {"dataset": NORTHBOUND_DATASET, "chunk_id": "2024Q3", "start_date": "2024-08-01", "end_date": "2024-08-31", "page_size": 0},
            jq_api=_make_jq_api(),
        )


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 Regressions (NERE-3663)
# ---------------------------------------------------------------------------
def test_northbound_partial_quarter_plan_only_emits_snapshot_windows(tmp_path: Path) -> None:
    """Gate 1 R1 P0-1: skip post-cutoff partial quarters lacking a quarter-end snapshot date."""
    plan = build_tier2_window_configs(
        work_dir=tmp_path, start_date="2026-07-01", end_date="2026-12-14",
        datasets=[NORTHBOUND_DATASET],
    )[NORTHBOUND_DATASET]
    last = plan.chunks[-1]
    holdings = pd.DataFrame([{"id": 1, "link_id": 310001, "day": "2026-09-30", "code": "000001.XSHE"}])
    calendar = _synthetic_link_calendar(date(2026, 9, 30), date(2026, 10, 20), closed=set())
    config = tmp_path / "chunk.json"
    config.write_bytes(last.canonical_config_bytes())
    run_remote_chunk(config, jq_api=_make_jq_api(hold_df=holdings, cal_df=calendar))
    parquet, sidecar, _ = plan.remote_names_for(last.chunk_id)
    _, n = verify_local_chunk(tmp_path / parquet, tmp_path / sidecar, last)
    assert [chunk.chunk_id for chunk in plan.chunks] == ["2026Q3"]
    assert n == 1


def test_northbound_non_quarter_end_does_not_enter_parquet(tmp_path: Path) -> None:
    """Gate 1 R1 P0-2: post-2024-08-17 non-quarter-end rows are quarantined and excluded from Parquet."""
    plan = build_tier2_window_configs(
        work_dir=tmp_path, start_date="2024-09-01", end_date="2024-09-30",
        datasets=[NORTHBOUND_DATASET],
    )[NORTHBOUND_DATASET]
    holds = pd.DataFrame([
        {"id": i, "day": day, "link_id": 310001, "code": "000001.XSHE"}
        for i, day in enumerate(("2024-09-27", "2024-09-30"), 1)
    ])
    holiday = {date(2024, 10, 1) + timedelta(days=i) for i in range(7)}
    cal = _synthetic_link_calendar(date(2024, 9, 27), date(2024, 10, 20), closed=holiday)
    cfg = tmp_path / "chunk.json"
    cfg.write_bytes(plan.chunks[0].canonical_config_bytes())
    meta = run_remote_chunk(cfg, jq_api=_make_jq_api(hold_df=holds, cal_df=cal))
    assert meta["rows"] == 1
    assert meta["quarantined_rows"] == 1
    assert meta["quarantine_reasons"] == {"non_quarter_end_northbound_snapshot": 1}
    parquet, _, _ = plan.remote_names_for(plan.chunks[0].chunk_id)
    assert pq.read_table(tmp_path / parquet)["trade_date"].to_pylist() == [date(2024, 9, 30)]


def test_northbound_page_size_override_respects_server_cap(tmp_path: Path) -> None:
    """Gate 1 R1 P1-1: orm_page_size > 5,000 clamps to JQ server cap and paginates losslessly."""
    plan = build_tier2_window_configs(
        work_dir=tmp_path, start_date="2024-01-02", end_date="2024-01-02",
        datasets=[NORTHBOUND_DATASET], orm_page_size=6000,
    )[NORTHBOUND_DATASET]
    holds = pd.DataFrame([
        {"id": i, "day": "2024-01-02", "link_id": 310001, "code": f"{i:06d}.XSHE"}
        for i in range(1, 5002)
    ])
    frame, _ = extract_tier2_chunk(plan.chunks[0].config, jq_api=_make_jq_api(hold_df=holds))
    assert len(frame) == 5001


def test_tier2_default_uploaded_extractor_is_cleaned(tmp_path: Path) -> None:
    """Gate 1 R1 P1-2: default remote_extractor carries dataset task_prefix and is cleaned on window close."""
    from data_pipeline.extractors.jq_transport import RemoteRunResult
    from data_pipeline.extractors.jq_window_orchestrator import run_window
    from tests.test_jq_window_orchestrator import FakeRemoteTransport

    plan = build_tier2_window_configs(
        work_dir=tmp_path, start_date="2024-01-02", end_date="2024-01-02",
        datasets=[BILLBOARD_DATASET],
    )[BILLBOARD_DATASET]
    assert plan.remote_extractor.startswith(plan.task_prefix)
    jq = _make_jq_api(billboard_fn=lambda *args, **kw: pd.DataFrame([{
        "day": "2024-01-02", "code": "000001.XSHE", "abnormal_code": "1",
        "direction": "ALL", "rank": 0,
    }]))

    def run(transport: Any, _extractor: str, config: str, _count: int) -> RemoteRunResult:
        path = tmp_path / config
        path.write_bytes(transport.files[config])
        run_remote_chunk(path, jq_api=jq)
        for name in plan.remote_names_for(plan.chunks[0].chunk_id)[:2]:
            transport.files[name] = (tmp_path / name).read_bytes()
        return RemoteRunResult(ok=True)

    remote = FakeRemoteTransport(task_prefix=plan.task_prefix, initial_files={plan.remote_extractor: b"py"}, run_hook=run)
    assert run_window(plan, remote).ok
    assert remote.list_remote() == []


# ---------------------------------------------------------------------------
# NERE-3678 C1–C3: jqdata / jqdata.apis split & flat namespace compatibility
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["split", "both_prefer_jqdata", "flat"])
@pytest.mark.parametrize(
    "dataset",
    [MONEY_FLOW_DATASET, MARGIN_TRADING_DATASET, NORTHBOUND_DATASET, BILLBOARD_DATASET],
)
def test_jqdata_namespace_fallback_live_tier2(
    monkeypatch: pytest.MonkeyPatch, layout: str, dataset: str
) -> None:
    """NERE-3678 C1/C2 + R1 P1-1: Tier-2 live path locks jqdata -> jqdata.apis priority and flat fallback."""
    import types

    stub = _make_jq_api(
        hold_df=pd.DataFrame([{"id": 1, "day": "2024-08-16", "link_id": 310001, "code": "600519.XSHG", "share_number": 100.0, "share_ratio": 1.1}]),
        securities_df=pd.DataFrame({"start_date": ["2010-01-04"], "end_date": ["2200-01-01"]}, index=["600519.XSHG"]),
        money_flow_fn=lambda secs, *, start_date, end_date: pd.DataFrame([
            {"date": "2024-08-16", "sec_code": secs[0], "change_pct": 1.0, "net_amount_main": 10.0, "net_pct_main": 0.5,
             "net_amount_xl": 5.0, "net_pct_xl": 0.2, "net_amount_l": 5.0, "net_pct_l": 0.3,
             "net_amount_m": -4.0, "net_pct_m": -0.2, "net_amount_s": -6.0, "net_pct_s": -0.3},
        ]),
        mtss_fn=lambda secs, *, start_date, end_date: pd.DataFrame([
            {"date": "2024-08-16", "sec_code": secs[0], "fin_value": 1000.0, "fin_buy_value": 100.0,
             "fin_refund_value": 80.0, "sec_value": 50.0, "sec_sell_value": 10.0, "sec_refund_value": 5.0, "fin_sec_value": 1050.0},
        ]),
        billboard_fn=lambda _s, *, start_date, end_date: pd.DataFrame([
            {"day": "2024-08-16", "code": "600519.XSHG", "abnormal_code": "106001", "abnormal_name": "涨幅偏离",
             "direction": "ALL", "rank": 0, "sales_depart_name": None, "buy_value": 500.0, "buy_rate": 5.0,
             "sell_value": 200.0, "sell_rate": 2.0, "total_value": 700.0, "net_value": 300.0, "amount": 10000.0},
        ]),
    )

    def _poison_apis(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("jqdata.apis must not shadow an API already exported by jqdata")

    jq_mod = types.ModuleType("jqdata")
    jq_mod.finance = stub.finance  # type: ignore[attr-defined]
    jq_mod.query = stub.query  # type: ignore[attr-defined]
    jq_mod.get_money_flow = stub.get_money_flow  # type: ignore[attr-defined]
    jq_mod.get_mtss = stub.get_mtss  # type: ignore[attr-defined]
    if layout == "split":
        apis_mod = types.ModuleType("jqdata.apis")
        apis_mod.get_all_securities = stub.get_all_securities  # type: ignore[attr-defined]
        apis_mod.get_billboard_list = stub.get_billboard_list  # type: ignore[attr-defined]
        apis_mod.get_money_flow = _poison_apis  # type: ignore[attr-defined]
        apis_mod.get_mtss = _poison_apis  # type: ignore[attr-defined]
        apis_mod.query = _poison_apis  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
    elif layout == "both_prefer_jqdata":
        jq_mod.get_all_securities = stub.get_all_securities  # type: ignore[attr-defined]
        jq_mod.get_billboard_list = stub.get_billboard_list  # type: ignore[attr-defined]
        apis_mod = types.ModuleType("jqdata.apis")
        for attr in ("get_all_securities", "get_billboard_list", "get_money_flow", "get_mtss", "query"):
            setattr(apis_mod, attr, _poison_apis)
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
    else:
        jq_mod.get_all_securities = stub.get_all_securities  # type: ignore[attr-defined]
        jq_mod.get_billboard_list = stub.get_billboard_list  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)

    cfg = {"dataset": dataset, "chunk_id": "2024Q3", "start_date": "2024-08-16", "end_date": "2024-08-16"}
    out_df, meta = extract_tier2_chunk(cfg, jq_api=None)
    assert len(out_df) == 1 and meta["api_calls"] >= 1


@pytest.mark.parametrize("layout", ["split", "flat"])
def test_jqdata_namespace_missing_attr_fails_closed_tier2(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """NERE-3678 C3: missing attribute across jqdata and jqdata.apis raises AttributeError (never None)."""
    import types

    monkeypatch.setitem(sys.modules, "jqdata", types.ModuleType("jqdata"))
    if layout == "split":
        monkeypatch.setitem(sys.modules, "jqdata.apis", types.ModuleType("jqdata.apis"))
    else:
        monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)

    proxy = tier2._load_live_jq_api()
    with pytest.raises(AttributeError, match="nonexistent_api"):
        getattr(proxy, "nonexistent_api")


# ---------------------------------------------------------------------------
# NERE-3695 C1–C2: I1 Northbound link calendar intersected with A-share trade days
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("chunk_id", "start_s", "end_s", "snap_day", "link_closed", "a_share_days", "expected_pub"),
    [
        (
            "2024Q3",
            "2024-07-01",
            "2024-09-30",
            "2024-09-30",
            set(),  # Upstream bug: Oct 1-7 and Oct 11 erroneously marked 312001 (open)
            [
                date(2024, 10, 8), date(2024, 10, 9), date(2024, 10, 10), date(2024, 10, 11),
                date(2024, 10, 14), date(2024, 10, 15), date(2024, 10, 16), date(2024, 10, 17), date(2024, 10, 18),
            ],
            date(2024, 10, 15),
        ),
        (
            "2024Q3",
            "2024-07-01",
            "2024-09-30",
            "2024-09-30",
            {date(2024, 10, 11)},  # Upstream bug: Oct 1-7 erroneously open, Oct 11 closed (Chung Yeung)
            [
                date(2024, 10, 8), date(2024, 10, 9), date(2024, 10, 10), date(2024, 10, 11),
                date(2024, 10, 14), date(2024, 10, 15), date(2024, 10, 16), date(2024, 10, 17), date(2024, 10, 18),
            ],
            date(2024, 10, 15),
        ),
        (
            "2025Q2",
            "2025-04-01",
            "2025-06-30",
            "2025-06-30",
            {date(2025, 7, 1)},  # HK-only holiday: A-share open on Jul 1, link calendar closed
            [
                date(2025, 7, 1), date(2025, 7, 2), date(2025, 7, 3), date(2025, 7, 4),
                date(2025, 7, 7), date(2025, 7, 8), date(2025, 7, 9),
            ],
            date(2025, 7, 8),
        ),
    ],
    ids=["2024q3_oct11_open", "2024q3_oct11_closed", "2025q2_hk_only_holiday"],
)
def test_nere3695_c1_northbound_intersects_a_share_trade_days(
    chunk_id: str,
    start_s: str,
    end_s: str,
    snap_day: str,
    link_closed: set[date],
    a_share_days: list[date],
    expected_pub: date,
) -> None:
    """NERE-3695 C1: polluted link calendar (Oct 1-7 marked open) is intersected with A-share trade days."""
    import numpy as np

    snap_d = date.fromisoformat(snap_day)
    cal_df = _synthetic_link_calendar(snap_d, snap_d + timedelta(days=25), closed=link_closed)
    hold_df = pd.DataFrame([
        {"id": 1, "day": snap_day, "link_id": 310001, "code": "600519.XSHG", "share_number": 120.0, "share_ratio": 1.3},
        {"id": 2, "day": snap_day, "link_id": 310002, "code": "000001.XSHE", "share_number": 220.0, "share_ratio": 2.3},
    ])
    jq_api = _make_jq_api(hold_df=hold_df, cal_df=cal_df, trade_days=np.array(a_share_days, dtype=object))
    cfg = {"dataset": NORTHBOUND_DATASET, "chunk_id": chunk_id, "start_date": start_s, "end_date": end_s}

    out_df, meta = extract_tier2_chunk(cfg, jq_api=jq_api)
    assert len(out_df) == 2
    assert meta["quarantined_rows"] == 0
    assert meta["api_calls"] == 3  # hold + link_calendar + get_all_trade_days
    assert set(out_df["pub_date"].tolist()) == {expected_pub}
    assert date(2024, 10, 7) not in set(out_df["pub_date"].tolist())

    # Also confirm pure daily window (end_d <= 2024-08-17) does NOT call get_all_trade_days().
    def _forbid_trade_days() -> Any:
        raise AssertionError("get_all_trade_days must not be called for pure daily windows")

    daily_hold = pd.DataFrame([
        {"id": 1, "day": "2024-08-16", "link_id": 310001, "code": "600519.XSHG", "share_number": 100.0, "share_ratio": 1.0},
    ])
    daily_api = _make_jq_api(hold_df=daily_hold, trade_days=_forbid_trade_days)
    daily_out, daily_meta = extract_tier2_chunk(
        {"dataset": NORTHBOUND_DATASET, "chunk_id": "2024Q3_daily", "start_date": "2024-07-01", "end_date": "2024-08-17"},
        jq_api=daily_api,
    )
    assert len(daily_out) == 1 and daily_meta["api_calls"] == 1


@pytest.mark.parametrize(
    "bad_trade_days",
    [
        [],
        None,
        [date(2024, 10, 8), date(2024, 10, 9), date(2024, 10, 10)],
    ],
    ids=["empty_list", "none_return", "truncated_fewer_than_5"],
)
def test_nere3695_c2_northbound_missing_or_short_a_share_calendar_fails_closed(bad_trade_days: Any) -> None:
    """NERE-3695 C2: empty/None/truncated get_all_trade_days quarantines quarterly rows while keeping daily rows."""
    # Polluted link calendar has >= 10 open days after 2024-09-30; must NOT silently fall back to it.
    cal_df = _synthetic_link_calendar(date(2024, 8, 18), date(2024, 10, 25), closed=set())
    hold_df = pd.DataFrame([
        {"id": 1, "day": "2024-08-16", "link_id": 310001, "code": "600519.XSHG", "share_number": 100.0, "share_ratio": 1.0},
        {"id": 2, "day": "2024-09-30", "link_id": 310001, "code": "600519.XSHG", "share_number": 120.0, "share_ratio": 1.2},
        {"id": 3, "day": "2024-09-30", "link_id": 310002, "code": "000001.XSHE", "share_number": 220.0, "share_ratio": 2.2},
    ])
    jq_api = _make_jq_api(hold_df=hold_df, cal_df=cal_df, trade_days=bad_trade_days)
    cfg = {"dataset": NORTHBOUND_DATASET, "chunk_id": "2024Q3", "start_date": "2024-07-01", "end_date": "2024-09-30"}

    out_df, meta = extract_tier2_chunk(cfg, jq_api=jq_api)
    assert len(out_df) == 1
    assert out_df["trade_date"].iloc[0] == date(2024, 8, 16)
    assert out_df["pub_date"].iloc[0] == date(2024, 8, 16)
    assert meta["quarantined_rows"] == 2
    assert meta["quarantine_reasons"] == {"unverifiable_northbound_pub_date": 2}


# ---------------------------------------------------------------------------
# NERE-3696 C1–C2: I1 Northbound 2024Q3 HK Chung Yeung (2024-10-11) exclusion
# ---------------------------------------------------------------------------
def test_northbound_q3_2024_excludes_chung_yeung() -> None:
    """NERE-3696 C1: verbatim Reviewer regression excluding 2024-10-11 HK Chung Yeung closure."""
    days = [date(2024, 10, day) for day in (8, 9, 10, 11, 14, 15)]
    holdings = pd.DataFrame([{
        "day": "2024-09-30", "link_id": 310001, "code": "600000.XSHG",
    }])
    upstream = pd.DataFrame({"day": days, "link_id": 310001, "type_id": 312001})
    actual, _ = normalize_northbound_holdings(holdings, upstream, a_share_open_days=days)
    assert actual["pub_date"].tolist() == [date(2024, 10, 15)]


@pytest.mark.parametrize(
    ("days", "with_link_id", "pass_a_share", "expected_pub", "expected_quarantine"),
    [
        (
            [date(2024, 10, d) for d in (8, 9, 10, 11, 14)],
            True,
            True,
            [],
            {"unverifiable_northbound_pub_date": 1},
        ),
        (
            [date(2024, 10, d) for d in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14)],
            True,
            False,
            [],
            {"unverifiable_northbound_pub_date": 1},
        ),
        (
            [date(2024, 10, d) for d in (8, 9, 10, 11, 14)],
            False,
            True,
            [],
            {"unverifiable_northbound_pub_date": 1},
        ),
        (
            [date(2024, 10, d) for d in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15)],
            False,
            False,
            [date(2024, 10, 15)],
            {},
        ),
    ],
    ids=[
        "c2_4_real_open_days_by_link",
        "c2_polluted_oct1_7_and_11_without_a_share_arg",
        "c2_4_real_open_days_shared_calendar",
        "c1_shared_calendar_excludes_known_closed_dates",
    ],
)
def test_nere3696_c2_northbound_known_closed_dates_fail_closed(
    days: list[date],
    with_link_id: bool,
    pass_a_share: bool,
    expected_pub: list[date],
    expected_quarantine: dict[str, int],
) -> None:
    """NERE-3696 C2: fewer than 5 real open days after excluding known closed dates quarantines fail-closed."""
    holdings = pd.DataFrame([{"day": "2024-09-30", "link_id": 310001, "code": "600000.XSHG"}])
    upstream_data: dict[str, Any] = {"day": days, "type_id": 312001}
    if with_link_id:
        upstream_data["link_id"] = 310001
    upstream = pd.DataFrame(upstream_data)
    actual, meta = normalize_northbound_holdings(
        holdings,
        upstream,
        a_share_open_days=days if pass_a_share else None,
    )
    assert actual["pub_date"].tolist() == expected_pub
    assert meta["quarantine_reasons"] == expected_quarantine




