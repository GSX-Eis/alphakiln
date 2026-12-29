"""Spec-First, I1 PIT invariant, and idempotent DuckDB tests for Tier 4 native gapfill (NERE-3661)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.extractors import jq_gapfill_tier4 as t4
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, verify_local_chunk
from data_pipeline.loaders import cn_equity_gapfill_specs as specs_mod
from data_pipeline.loaders.cn_equity_gapfill_loader import ChunkInput, compute_file_sha256, load_chunks
from data_pipeline.loaders.cn_equity_gapfill_specs import TIER1_TABLE_SPECS, get_table_spec

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_spec_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(specs_mod, "_REGISTRY", {spec.dataset: spec for spec in TIER1_TABLE_SPECS})


class FakeTier4Backend:
    """In-memory synthetic JoinQuant backend with strict date filtering and call recording."""

    def __init__(
        self,
        *,
        orm_tables: Mapping[tuple[str, str], pd.DataFrame] | None = None,
        futures_securities: pd.DataFrame | None = None,
        futures_prices: pd.DataFrame | None = None,
        ignore_in_filters: bool = False,
        pass_through_invalid_pub_dates: bool = False,
    ) -> None:
        self.orm_tables = {k: v.copy() for k, v in (orm_tables or {}).items()}
        self.futures_securities = pd.DataFrame() if futures_securities is None else futures_securities.copy()
        self.futures_prices = pd.DataFrame() if futures_prices is None else futures_prices.copy()
        self.ignore_in_filters = ignore_in_filters
        self.pass_through_invalid_pub_dates = pass_through_invalid_pub_dates
        self.orm_calls: list[dict[str, Any]] = []
        self.price_calls: list[dict[str, Any]] = []

    def query_orm(
        self, namespace: str, table_name: str, *, date_col: str | None, start_date: str | None, end_date: str | None,
        last_id: int, page_size: int, in_filters: Mapping[str, tuple[Any, ...]] | None = None,
        invalid_pub_date_lt: str | None = None,
    ) -> pd.DataFrame:
        self.orm_calls.append({
            "namespace": namespace, "table_name": table_name, "date_col": date_col,
            "start_date": start_date, "end_date": end_date, "last_id": last_id,
            "page_size": page_size, "in_filters": dict(in_filters or {}),
            "invalid_pub_date_lt": invalid_pub_date_lt,
        })
        df = self.orm_tables.get((namespace, table_name), pd.DataFrame()).copy()
        if df.empty:
            return df
        if invalid_pub_date_lt is not None and "pub_date" in df.columns:
            col_s = df["pub_date"].astype("string")
            df = df.loc[col_s.isna() | (col_s.str.slice(0, 10) < invalid_pub_date_lt)]
        elif date_col and start_date and end_date and date_col in df.columns:
            col_s = df[date_col].astype("string")
            if date_col == "stat_month":
                mask = (col_s.str.slice(0, 7) >= start_date[:7]) & (col_s.str.slice(0, 7) <= end_date[:7])
            else:
                d_str = col_s.str.slice(0, 10)
                mask = (d_str >= start_date) & (d_str <= end_date)
                if self.pass_through_invalid_pub_dates:
                    mask = col_s.isna() | (d_str < "1990-01-01") | mask
            df = df.loc[mask.fillna(False)]
        if in_filters and not self.ignore_in_filters:
            for field, allowed in in_filters.items():
                if field in df.columns:
                    df = df.loc[df[field].isin(list(allowed))]
        if "id" in df.columns:
            df = df.loc[df["id"] > last_id].sort_values("id", ascending=True).head(page_size)
        return df.reset_index(drop=True)

    def get_all_securities(self, types: Sequence[str], date: str | None = None) -> pd.DataFrame:
        return self.futures_securities.copy()

    def get_price(
        self, security: Sequence[str], *, start_date: str, end_date: str, frequency: str, fields: Sequence[str], fq: str | None = None, panel: bool = False,
    ) -> pd.DataFrame:
        self.price_calls.append({"security": list(security), "start_date": start_date, "end_date": end_date, "fields": list(fields)})
        if self.futures_prices.empty:
            return self.futures_prices.copy()
        df = self.futures_prices.copy()
        if "code" in df.columns:
            return df.loc[df["code"].isin(list(security))].reset_index(drop=True)
        return df


def _sample_macro_tables() -> dict[tuple[str, str], pd.DataFrame]:
    return {
        ("macro", "MAC_LEND_RATE"): pd.DataFrame([
            {"id": 1, "day": "2022-10-24", "area_code": "CN", "term_id": "1D", "currency_id": "CNY", "interest_rate": 1.85},
        ]),
        ("macro", "MAC_STATS_REPORT_CALENDAR"): pd.DataFrame([
            {
                "id": 10, "report_date": "2022-10-24 09:30:00+08:00", "title": "2022年1-9月份全国固定资产投资",
                "source_table": "MAC_FIXED_INVESTMENT", "stat_month": "2022-09",
                "published_values": {"fixed_assets_investment": 421412.0, "real_estate": 103559.0},
            },
            {
                "id": 11, "report_date": "2022-10-14 09:30:00", "title": "2022年9月份居民消费价格指数CPI",
                "indicator_id": "cpi_month", "published_value": 102.8,
            },
            {
                "id": 12, "report_date": "2022-10-11 16:00:00+08:00", "title": "2022年9月金融统计数据报告",
                "indicators": ["m0", "m1", "m2", "social_finance_scale", "rmb_loan", "trust_loan", "corporate_bond_scale", "local_government_special_bonds"],
                "release_version": "2022-09-initial",
            },
            {
                "id": 13, "report_date": "2022-10-24 09:30:00", "title": "2022年1-9月份全国房地产开发投资",
                "published_values": {"invest": 103559.0, "land_purchase": 6449.0},
            },
        ]),
        ("macro", "MAC_CPI_MONTH"): pd.DataFrame([
            {"id": 20, "stat_month": "2022-09", "area_code": "CN", "cpi": 102.8, "cpi_yoy": 2.8, "cpi_mom": 0.3},
        ]),
        ("macro", "MAC_MONEY_SUPPLY_MONTH"): pd.DataFrame([
            {"id": 30, "stat_month": "2022-09", "release_version": "2022-09-initial", "m0": 9.87, "m0_yoy": 13.6, "m1": 66.45, "m1_yoy": 6.4, "m2": 262.66, "m2_yoy": 12.1},
        ]),
        ("macro", "MAC_FIXED_INVESTMENT"): pd.DataFrame([
            {"id": 40, "stat_month": "2022-09", "fixed_assets_investment": 421412.0, "fixed_assets_investment_yoy": 5.9, "real_estate": 103559.0, "real_estate_yoy": -8.0},
            {"id": 41, "stat_month": "2022-10", "fixed_assets_investment": 471459.0, "fixed_assets_investment_yoy": 5.8, "real_estate": 113945.0, "real_estate_yoy": -8.8},
        ]),
        ("macro", "MAC_INDUSTRY_ESTATE_INVEST_MONTH"): pd.DataFrame([
            {"id": 50, "stat_month": "2022-09", "invest": 103559.0, "invest_yoy": -8.0, "land_purchase": 6449.0, "land_purchase_yoy": -53.0},
        ]),
        ("macro", "MAC_SOCIAL_SCALE_FINANCE_MONTH"): pd.DataFrame([
            {
                "id": 60, "stat_month": "2022-09", "release_version": "2022-09-initial",
                "social_finance_scale": 35300.0, "rmb_loan": 25700.0, "trust_loan": -191.0,
                "corporate_bond_scale": 876.0, "local_government_special_bonds": 5525.0,
            },
        ]),
    }


# ---------------------------------------------------------------------------
# Spec-First #1 & R1 P0 #1: I1 macro official timestamp, zero guessing & version proof
# ---------------------------------------------------------------------------
def test_ce1_i1_macro_official_timestamp_quarantine_and_all_15_indicators() -> None:
    backend = FakeTier4Backend(orm_tables=_sample_macro_tables())
    table, meta = t4.extract_chunk(
        {"dataset": "alt.macro_indicator_events", "chunk_id": "mac_2022", "start_date": "2022-01-01", "end_date": "2022-12-31"},
        backend=backend,
    )
    rows = table.to_pylist()
    assert meta["quarantined_rows"] == 1  # MAC_FIXED_INVESTMENT 2022-10 has no calendar match.

    fixed_rows = [r for r in rows if r["source_table"] == "MAC_FIXED_INVESTMENT"]
    assert {r["indicator_id"] for r in fixed_rows} == {"fixed_assets_investment", "real_estate"}
    assert all(r["source_record_id"] == 40 for r in fixed_rows)  # id=41 strictly excluded (zero +20d guess).
    for r in fixed_rows:
        assert r["pub_date"] == date(2022, 10, 24)
        assert r["pub_date_source"] == "official_calendar"
        assert r["announced_at_utc"] == datetime(2022, 10, 24, 1, 30, tzinfo=timezone.utc)
        assert r["event_date"] == date(2022, 9, 30)

    lend_rows = [r for r in rows if r["source_table"] == "MAC_LEND_RATE"]
    assert len(lend_rows) == 1
    assert lend_rows[0]["pub_date"] == date(2022, 10, 24)
    assert lend_rows[0]["announced_at_utc"] is None
    assert lend_rows[0]["pub_date_source"] == "native_day"

    expected_indicators = {
        "interest_rate", "report_calendar", "cpi_month", "m0", "m1", "m2",
        "fixed_assets_investment", "real_estate", "invest", "land_purchase",
        "social_finance_scale", "rmb_loan", "trust_loan", "corporate_bond_scale", "local_government_special_bonds",
    }
    assert {r["indicator_id"] for r in rows} == expected_indicators
    pks = [(r["source_table"], r["source_record_id"], r["indicator_id"], r["pub_date"]) for r in rows]
    assert len(pks) == len(set(pks))


@pytest.mark.parametrize("month,values", [(None, [100.0]), ("2022-09", [100.0, 999.0])])
def test_macro_quarantines_unverified_period_or_value_version(month: str | None, values: list[float]) -> None:
    """R1 P0 #1 regression: unverified stat_month or unversioned snapshot value must be quarantined."""
    source = "MAC_FIXED_INVESTMENT"
    cfg = {"dataset": "alt.macro_indicator_events", "source_table": source, "start_date": "2022-01-01", "end_date": "2022-12-31"}
    calendar = pd.DataFrame([{"id": 10, "source_table": source, "stat_month": month, "report_date": "2022-10-24 09:30:00+08:00"}])
    for value in values:
        monthly = pd.DataFrame([{"id": 40, "stat_month": "2022-09", "fixed_assets_investment": value}])
        backend = FakeTier4Backend(orm_tables={("macro", "MAC_STATS_REPORT_CALENDAR"): calendar, ("macro", source): monthly})
        table, meta = t4.extract_chunk(cfg, backend=backend)
        assert (table.num_rows, meta["quarantined_rows"]) == (0, 1)


@pytest.mark.parametrize(
    ("value", "expected_rows", "expected_quarantined"),
    [(100.0, 1, 0), (999.0, 0, 1)],
)
def test_macro_detects_posthoc_value_revision_against_published_snapshot(value: float, expected_rows: int, expected_quarantined: int) -> None:
    source = "MAC_FIXED_INVESTMENT"
    calendar = pd.DataFrame([{
        "id": 10, "source_table": source, "stat_month": "2022-09",
        "report_date": "2022-10-24 09:30:00+08:00", "published_values": {"fixed_assets_investment": 100.0},
    }])
    monthly = pd.DataFrame([{"id": 40, "stat_month": "2022-09", "fixed_assets_investment": value}])
    table, meta = t4.extract_chunk(
        {"dataset": "alt.macro_indicator_events", "source_table": source, "start_date": "2022-01-01", "end_date": "2022-12-31"},
        backend=FakeTier4Backend(orm_tables={("macro", "MAC_STATS_REPORT_CALENDAR"): calendar, ("macro", source): monthly}),
    )
    assert (table.num_rows, meta["quarantined_rows"]) == (expected_rows, expected_quarantined)


@pytest.mark.parametrize(
    ("bad_row", "match"),
    [
        ({"pub_date": date(2022, 10, 24), "pub_date_source": "official_calendar", "announced_at_utc": None}, "official_calendar requires announced_at_utc"),
        ({"pub_date": date(2022, 10, 24), "pub_date_source": "official_calendar", "announced_at_utc": datetime(2022, 10, 24, 9, 30)}, "timezone-aware"),
        ({"pub_date": date(2022, 10, 24), "pub_date_source": "native_day", "announced_at_utc": datetime(2022, 10, 24, 1, 30, tzinfo=timezone.utc)}, "native_day must have announced_at_utc=None"),
        ({"pub_date": date(2022, 10, 24), "pub_date_source": "heuristic_lag", "announced_at_utc": None}, "unsupported pub_date_source"),
        ({"pub_date": date(1900, 1, 1), "pub_date_source": "native_day", "announced_at_utc": None}, "invalid pub_date"),
    ],
)
def test_ce1_i1_validate_macro_pit_rows_fail_closed(bad_row: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        t4.validate_macro_pit_rows([bad_row])


def test_loader_rejects_official_calendar_without_timestamp(tmp_path: Path) -> None:
    """R1 P0 #2 regression: DuckDB DDL CHECK rejects official_calendar with NULL announced_at_utc."""
    dataset = "alt.macro_indicator_events"
    t4.register_tier4_specs()
    empty, _ = t4.extract_chunk({"dataset": dataset, "start_date": "2022-01-01", "end_date": "2022-12-31"}, backend=FakeTier4Backend())
    day = date(2022, 10, 24)
    path = tmp_path / "invalid.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "indicator_id": "report_calendar", "source_table": "MAC_STATS_REPORT_CALENDAR",
        "source_record_id": 1, "event_date": day, "pub_date": day,
        "pub_date_source": "official_calendar", "announced_at_utc": None,
        "source": "synthetic", "data_version": "v1",
    }], schema=empty.schema), path)
    chunk = ChunkInput("invalid", path, compute_file_sha256(path), expected_rows=1)
    with duckdb.connect(":memory:") as conn:
        with pytest.raises((ValueError, duckdb.ConstraintException)):
            load_chunks(conn, dataset, [chunk])


def test_ce1_i1_macro_prefix_invariance_and_ambiguous_or_timeless_calendar_quarantine() -> None:
    base_tables = _sample_macro_tables()
    mutated_tables = {k: v.copy() for k, v in base_tables.items()}
    mutated_tables[("macro", "MAC_STATS_REPORT_CALENDAR")] = pd.concat([
        mutated_tables[("macro", "MAC_STATS_REPORT_CALENDAR")],
        pd.DataFrame([
            {"id": 99, "report_date": "2022-11-15 10:00:00+08:00", "title": "2022年1-10月份全国固定资产投资", "published_values": {"fixed_assets_investment": 471459.0}},
            {"id": 100, "report_date": "2022-11-20", "title": "2022年10月份居民消费价格指数CPI", "indicator_id": "cpi_month", "published_value": 102.1},
        ]),
    ], ignore_index=True)
    mutated_tables[("macro", "MAC_FIXED_INVESTMENT")] = pd.concat([
        mutated_tables[("macro", "MAC_FIXED_INVESTMENT")],
        pd.DataFrame([{"id": 999, "stat_month": "2022-11", "fixed_assets_investment": 1e9, "real_estate": -1e9}]),
    ], ignore_index=True)

    t_base, _ = t4.extract_chunk(
        {"dataset": "alt.macro_indicator_events", "chunk_id": "m_base", "start_date": "2022-01-01", "end_date": "2022-10-31", "source_table": "MAC_FIXED_INVESTMENT"},
        backend=FakeTier4Backend(orm_tables=base_tables),
    )
    t_mut, _ = t4.extract_chunk(
        {"dataset": "alt.macro_indicator_events", "chunk_id": "m_mut", "start_date": "2022-01-01", "end_date": "2022-12-31", "source_table": "MAC_FIXED_INVESTMENT"},
        backend=FakeTier4Backend(orm_tables=mutated_tables),
    )
    cutoff = date(2022, 10, 31)
    assert [r for r in t_base.to_pylist() if r["pub_date"] <= cutoff] == [r for r in t_mut.to_pylist() if r["pub_date"] <= cutoff]

    conflict_cal = pd.DataFrame([
        {"id": 1, "report_date": "2022-10-24 09:30:00+08:00", "source_table": "MAC_FIXED_INVESTMENT", "stat_month": "2022-09", "published_values": {"fixed_assets_investment": 100.0}},
        {"id": 2, "report_date": "2022-10-25 09:30:00+08:00", "source_table": "MAC_FIXED_INVESTMENT", "stat_month": "2022-09", "published_values": {"fixed_assets_investment": 100.0}},
    ])
    idx = t4.build_macro_calendar_index(conflict_cal)
    assert idx[("MAC_FIXED_INVESTMENT", "2022-09", "fixed_assets_investment")] is None

    early_cal = pd.DataFrame([{"id": 7, "report_date": "2022-10-24 01:30:00+08:00", "title": "Early release"}])
    t_early, _ = t4.extract_chunk(
        {"dataset": "alt.macro_indicator_events", "chunk_id": "early", "start_date": "2022-10-01", "end_date": "2022-10-31", "source_table": "MAC_STATS_REPORT_CALENDAR"},
        backend=FakeTier4Backend(orm_tables={("macro", "MAC_STATS_REPORT_CALENDAR"): early_cal}),
    )
    r_early = t_early.to_pylist()[0]
    assert r_early["pub_date"] == date(2022, 10, 24)
    assert r_early["announced_at_utc"] == datetime(2022, 10, 23, 17, 30, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Spec-First #2 & R1 P1 #1: I1 sentinel/NULL pub_date quarantine under strict remote date filter
# ---------------------------------------------------------------------------
def test_employee_quarantine_survives_remote_date_filter(tmp_path: Path) -> None:
    """R1 P1 #1 regression: employee sentinel/NULL pub_dates are audited under strict date filter and counted once per plan."""
    class DateBoundBackend(FakeTier4Backend):
        def query_orm(self, namespace: str, table_name: str, **kwargs: Any) -> pd.DataFrame:
            rows = super().query_orm(namespace, table_name, **kwargs)
            if rows.empty or not kwargs["date_col"] or not kwargs["start_date"]:
                return rows
            dates = rows[kwargs["date_col"]].astype("string")
            return rows.loc[dates.between(kwargs["start_date"], kwargs["end_date"]).fillna(False)]

    rows = pd.DataFrame([
        {"id": i, "code": "000001.XSHE", "pub_date": day}
        for i, day in enumerate(("1900-01-01", None, "2024-03-15"), 1)
    ])
    backend = DateBoundBackend(orm_tables={("finance", "STK_EMPLOYEE_INFO"): rows})
    table, meta = t4.extract_chunk(
        {"dataset": "alt.event_employee_info", "start_date": "2024-01-01", "end_date": "2024-12-31"},
        backend=backend,
    )
    assert [row["pub_date"] for row in table.to_pylist()] == [date(2024, 3, 15)]
    assert meta["quarantined_rows"] == 2
    assert any(c["invalid_pub_date_lt"] == "1990-01-01" for c in backend.orm_calls)

    # Full planned batch audits invalid employee pub_dates exactly once (chunk 0 only).
    plan = t4.build_tier4_window_configs(tmp_path / "work", end_date=date(2009, 12, 31), datasets=("alt.event_employee_info",))["alt.event_employee_info"]
    assert [c.config["audit_invalid_pub_dates"] for c in plan.chunks] == [True, False]
    plan_backend = DateBoundBackend(orm_tables={("finance", "STK_EMPLOYEE_INFO"): pd.DataFrame([
        {"id": 1, "code": "000001.XSHE", "pub_date": "1900-01-01"},
        {"id": 2, "code": "000001.XSHE", "pub_date": None},
        {"id": 3, "code": "000001.XSHE", "pub_date": "2006-06-30"},
        {"id": 4, "code": "000001.XSHE", "pub_date": "2008-06-30"},
    ])})
    total_q = sum(t4.extract_chunk(c.config, backend=plan_backend)[1]["quarantined_rows"] for c in plan.chunks)
    assert total_q == 2


@pytest.mark.parametrize(
    ("dataset", "table_name"),
    [
        ("alt.event_employee_info", "STK_EMPLOYEE_INFO"),
        ("alt.event_earnings_forecast", "STK_FIN_FORCAST"),
        ("alt.event_audit_opinion", "STK_AUDIT_OPINION"),
        ("alt.event_management_appointment", "STK_MANAGEMENT_INFO"),
    ],
)
def test_ce2_i1_sentinel_and_null_pub_date_quarantined(dataset: str, table_name: str) -> None:
    df = pd.DataFrame([
        {"id": 1, "code": "000001.XSHE", "pub_date": "1900-01-01", "end_date": "2023-12-31", "employee": 1000.0},
        {"id": 2, "code": "000001.XSHE", "pub_date": None, "end_date": "2023-12-31", "employee": 1100.0},
        {"id": 3, "code": "000001.XSHE", "pub_date": "2024-03-15", "end_date": "2023-12-31", "employee": 1200.0},
    ])
    table, meta = t4.extract_chunk(
        {"dataset": dataset, "chunk_id": "2024", "start_date": "2024-01-01", "end_date": "2024-12-31"},
        backend=FakeTier4Backend(orm_tables={("finance", table_name): df}, pass_through_invalid_pub_dates=True),
    )
    assert meta["quarantined_rows"] == 2
    assert meta["rows"] == 1
    assert [r["pub_date"] for r in table.to_pylist()] == [date(2024, 3, 15)]


def test_ce2_all_quarantined_employee_chunk_emits_typed_empty_table() -> None:
    df = pd.DataFrame([
        {"id": 1, "code": "000001.XSHE", "pub_date": "1900-01-01", "employee": 100.0},
        {"id": 2, "code": "000001.XSHE", "pub_date": None, "employee": 200.0},
    ])
    table, meta = t4.extract_chunk(
        {"dataset": "alt.event_employee_info", "chunk_id": "empty_q", "start_date": "2024-01-01", "end_date": "2024-12-31"},
        backend=FakeTier4Backend(orm_tables={("finance", "STK_EMPLOYEE_INFO"): df}),
    )
    assert table.num_rows == 0 and meta["rows"] == 0 and meta["quarantined_rows"] == 2
    assert table.column_names == [c for c, _ in t4._SPEC_DEF_BY_DATASET["alt.event_employee_info"]["columns"]]


# ---------------------------------------------------------------------------
# Spec-First #3: Option exchange pushdown & commodity exclusion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ignore_in_filters", [False, True])
def test_ce3_option_daily_excludes_commodities_and_joins_contract_info(ignore_in_filters: bool) -> None:
    px_df = pd.DataFrame([
        {"id": 1, "code": "10005001.XSHG", "date": "2024-06-03", "exchange_code": "XSHG", "pre_settle": 0.12, "pre_close": 0.11, "open": 0.12, "high": 0.14, "low": 0.11, "close": 0.13, "settle_price": 0.13, "volume": 500.0, "money": 65000.0, "position": 1200.0},
        {"id": 2, "code": "90001001.XSHE", "date": "2024-06-03", "exchange_code": "XSHE", "close": 0.25, "volume": 300.0, "position": 800.0},
        {"id": 3, "code": "IO2406-C-3600.CCFX", "date": "2024-06-03", "exchange_code": "CCFX", "close": 45.2, "volume": 100.0, "position": 400.0},
        {"id": 4, "code": "CU2407C70000.XSGE", "date": "2024-06-03", "exchange_code": "XSGE", "close": 900.0, "volume": 50.0, "position": 200.0},
        {"id": 5, "code": "M2409-C-3200.XDCE", "date": "2024-06-03", "exchange_code": "XDCE", "close": 80.0, "volume": 40.0, "position": 150.0},
    ])
    info_df = pd.DataFrame([
        {"id": 10, "code": "10005001.XSHG", "exchange_code": "XSHG", "underlying_symbol": "510050.XSHG", "contract_type": "CO", "exercise_price": 2.5, "contract_unit": 10000.0, "list_date": "2024-01-02", "expire_date": "2024-06-26", "is_adjust": 0},
        {"id": 11, "code": "90001001.XSHE", "exchange_code": "XSHE", "underlying_symbol": "159919.XSHE", "contract_type": "PO", "exercise_price": 3.5, "contract_unit": 10000.0, "list_date": "2024-01-02", "expire_date": "2024-06-26", "is_adjust": 1},
        {"id": 12, "code": "IO2406-C-3600.CCFX", "exchange_code": "CCFX", "underlying_symbol": "000300.XSHG", "contract_type": "CO", "exercise_price": 3600.0, "contract_unit": 100.0, "list_date": "2024-01-02", "expire_date": "2024-06-21", "is_adjust": 0},
        {"id": 13, "code": "CU2407C70000.XSGE", "exchange_code": "XSGE", "underlying_symbol": "CU2407.XSGE", "contract_type": "CO", "exercise_price": 70000.0, "contract_unit": 5.0, "is_adjust": 0},
    ])
    backend = FakeTier4Backend(
        orm_tables={("opt", "OPT_DAILY_PRICE"): px_df, ("opt", "OPT_CONTRACT_INFO"): info_df},
        ignore_in_filters=ignore_in_filters,
    )
    table, meta = t4.extract_chunk(
        {"dataset": "alt.derivatives_option_daily_1d", "chunk_id": "2024_06", "start_date": "2024-06-01", "end_date": "2024-06-30", "page_size": 2},
        backend=backend,
    )
    price_calls = [c for c in backend.orm_calls if c["table_name"] == "OPT_DAILY_PRICE"]
    assert price_calls and all(c["in_filters"] == {"exchange_code": ("XSHG", "XSHE", "CCFX")} for c in price_calls)
    assert meta["rows"] == 3
    by_code = {r["contract_id"]: r for r in table.to_pylist()}
    assert set(by_code) == {"10005001.XSHG", "90001001.XSHE", "IO2406-C-3600.CCFX"}
    assert by_code["10005001.XSHG"]["underlying_symbol"] == "510050.XSHG"
    assert by_code["10005001.XSHG"]["contract_type"] == "CO"
    assert by_code["10005001.XSHG"]["open_interest"] == pytest.approx(1200.0)
    assert by_code["90001001.XSHE"]["is_adjust"] == 1
    assert by_code["IO2406-C-3600.CCFX"]["exercise_price"] == pytest.approx(3600.0)


# ---------------------------------------------------------------------------
# Spec-First #4 & R1 P1 #2: Index futures, non-monotonic ID & 5,000-row page cap
# ---------------------------------------------------------------------------
def test_source_page_cap_does_not_drop_last_id(tmp_path: Path) -> None:
    """R1 P1 #2 regression: page_size > 5000 clamps to source cap 5000 so last id is never dropped."""
    class CappedBackend(FakeTier4Backend):
        def query_orm(self, namespace: str, table_name: str, **kwargs: Any) -> pd.DataFrame:
            kwargs["page_size"] = min(kwargs["page_size"], 5000)
            return super().query_orm(namespace, table_name, **kwargs)

    rows = pd.DataFrame({"id": range(1, 5002), "code": "000001.XSHE", "pub_date": "2024-03-15"})
    backend = CappedBackend(orm_tables={("finance", "STK_MANAGEMENT_INFO"): rows})
    table, _ = t4.extract_chunk(
        {"dataset": "alt.event_management_appointment", "start_date": "2024-01-01", "end_date": "2024-12-31", "page_size": 5001},
        backend=backend,
    )
    assert table["source_record_id"].to_pylist() == list(range(1, 5002))
    assert [c["page_size"] for c in backend.orm_calls] == [5000, 5000]
    planned = t4.build_tier4_window_configs(tmp_path / "w", end_date=date(2005, 12, 31), datasets=("alt.event_management_appointment",), page_size=9999)
    assert planned["alt.event_management_appointment"].chunks[0].config["page_size"] == 5000


def test_ce4_index_futures_and_non_monotonic_cross_window_pagination() -> None:
    sec_df = pd.DataFrame(
        [
            {"start_date": "2010-04-16", "end_date": "2200-01-01"},
            {"start_date": "2024-01-02", "end_date": "2024-06-21"},
            {"start_date": "2022-07-22", "end_date": "2200-01-01"},
            {"start_date": "2024-03-01", "end_date": "2024-09-20"},
            {"start_date": "2024-01-02", "end_date": "2024-05-15"},
        ],
        index=pd.Index(["IF9999.CCFX", "IF2406.CCFX", "IM9999.CCFX", "IM2409.CCFX", "RB2405.XSGE"], name="symbol"),
    )
    px_df = pd.DataFrame([
        {"time": "2024-06-03", "code": "IF9999.CCFX", "open": 3580.0, "high": 3610.0, "low": 3570.0, "close": 3600.0, "volume": 80000.0, "money": 8.6e10, "open_interest": 120000.0},
        {"time": "2024-06-03", "code": "IF2406.CCFX", "open": 3575.0, "high": 3605.0, "low": 3568.0, "close": 3598.0, "volume": 65000.0, "money": 7.0e10, "open_interest": 95000.0},
        {"time": "2024-06-03", "code": "IM9999.CCFX", "open": 5200.0, "high": 5250.0, "low": 5190.0, "close": 5240.0, "volume": 50000.0, "money": 5.2e10, "open_interest": 78000.0},
        {"time": "2024-06-03", "code": "IM2409.CCFX", "open": 5150.0, "high": 5190.0, "low": 5140.0, "close": 5180.0, "volume": 20000.0, "money": 2.0e10, "open_interest": 41000.0},
        {"time": "2024-06-04", "code": "IF2406.CCFX", "open": None, "high": None, "low": None, "close": None, "volume": None, "money": None, "open_interest": None},
    ])
    fut_backend = FakeTier4Backend(futures_securities=sec_df, futures_prices=px_df)
    fut_table, _ = t4.extract_chunk(
        {"dataset": "alt.derivatives_index_futures_1d", "chunk_id": "if_im_2024", "start_date": "2024-01-01", "end_date": "2024-12-31", "product_roots": ["IF", "IM"]},
        backend=fut_backend,
    )
    fut_by_cid = {r["contract_id"]: r for r in fut_table.to_pylist()}
    assert set(fut_by_cid) == {"IF9999.CCFX", "IF2406.CCFX", "IM9999.CCFX", "IM2409.CCFX"}
    assert fut_by_cid["IF9999.CCFX"]["is_continuous"] is True and fut_by_cid["IF9999.CCFX"]["expire_date"] is None
    assert fut_by_cid["IF2406.CCFX"]["is_continuous"] is False and fut_by_cid["IF2406.CCFX"]["product_root"] == "IF"
    assert fut_by_cid["IM9999.CCFX"]["is_continuous"] is True and fut_by_cid["IM9999.CCFX"]["product_root"] == "IM"
    assert fut_by_cid["IM2409.CCFX"]["is_continuous"] is False and fut_by_cid["IM2409.CCFX"]["open_interest"] == pytest.approx(41000.0)

    mgmt_df = pd.DataFrame([
        {"id": 9000, "code": "000001.XSHE", "pub_date": "2021-06-01", "person_id": 101, "name": "Alice", "title": "CFO", "gender": "F"},
        {"id": 50, "code": "000001.XSHE", "pub_date": "2022-02-01", "person_id": 102, "name": "Bob", "title": "CEO", "gender": "M"},
        {"id": 100, "code": "600000.XSHG", "pub_date": "2022-04-01", "person_id": 103, "name": "Carol", "title": "Director"},
        {"id": 150, "code": "600000.XSHG", "pub_date": "2022-07-01", "person_id": 104, "name": "Dave", "title": "Chair"},
    ])
    mgmt_backend = FakeTier4Backend(orm_tables={("finance", "STK_MANAGEMENT_INFO"): mgmt_df})
    t_2021, _ = t4.extract_chunk(
        {"dataset": "alt.event_management_appointment", "chunk_id": "2021", "start_date": "2021-01-01", "end_date": "2021-12-31", "page_size": 2},
        backend=mgmt_backend,
    )
    t_2022, _ = t4.extract_chunk(
        {"dataset": "alt.event_management_appointment", "chunk_id": "2022", "start_date": "2022-01-01", "end_date": "2022-12-31", "page_size": 2},
        backend=mgmt_backend,
    )
    assert [r["source_record_id"] for r in t_2021.to_pylist()] == [9000]
    assert sorted(r["source_record_id"] for r in t_2022.to_pylist()) == [50, 100, 150]
    assert json.loads(t_2021.to_pylist()[0]["extra_json"]) == {"gender": "F"}
    assert [c["last_id"] for c in mgmt_backend.orm_calls] == [0, 0, 100]

    single_sec = pd.DataFrame([{"start_date": "2010-04-16", "end_date": "2200-01-01"}], index=pd.Index(["IF8888.CCFX"]))
    single_px = pd.DataFrame(
        [{"open": 3500.0, "high": 3520.0, "low": 3490.0, "close": 3510.0, "volume": 1000.0, "money": 1e9, "open_interest": 5000.0}],
        index=pd.DatetimeIndex(["2024-06-03"]),
    )
    t_single, _ = t4.extract_chunk(
        {"dataset": "alt.derivatives_index_futures_1d", "chunk_id": "if8888", "start_date": "2024-06-01", "end_date": "2024-06-30", "product_root": "IF"},
        backend=FakeTier4Backend(futures_securities=single_sec, futures_prices=single_px),
    )
    r_single = t_single.to_pylist()[0]
    assert r_single["contract_id"] == "IF8888.CCFX" and r_single["is_continuous"] is True

    class _StuckBackend(FakeTier4Backend):
        def query_orm(self, namespace: str, table_name: str, *, date_col: str | None, start_date: str | None, end_date: str | None, last_id: int, page_size: int, in_filters: Mapping[str, tuple[Any, ...]] | None = None, invalid_pub_date_lt: str | None = None) -> pd.DataFrame:
            return pd.DataFrame([{"id": 5, "code": "000001.XSHE", "pub_date": "2024-01-02"}])

    with pytest.raises(ValueError, match="Non-advancing ORM id cursor"):
        t4.extract_chunk(
            {"dataset": "alt.event_employee_info", "chunk_id": "stuck", "start_date": "2024-01-01", "end_date": "2024-12-31", "page_size": 1},
            backend=_StuckBackend(),
        )


# ---------------------------------------------------------------------------
# Spec-First #5: Multi-schema alt.* registration, planning & idempotent load
# ---------------------------------------------------------------------------
def test_ce5_all_7_alt_tables_idempotent_duckdb_load(tmp_path: Path) -> None:
    registered = t4.register_tier4_specs()
    assert len(registered) == 7
    assert {s.qualified_name for s in registered} == {
        "alt.event_earnings_forecast", "alt.event_audit_opinion", "alt.event_management_appointment",
        "alt.event_employee_info", "alt.macro_indicator_events", "alt.derivatives_index_futures_1d",
        "alt.derivatives_option_daily_1d",
    }
    plans = t4.build_tier4_window_configs(tmp_path / "work")
    assert set(plans) == {s.dataset for s in registered}
    assert all(len(w.chunks) > 0 for w in plans.values())

    orm_tables = _sample_macro_tables() | {
        ("finance", "STK_FIN_FORCAST"): pd.DataFrame([{"id": 1, "code": "000001.XSHE", "pub_date": "2024-01-20", "end_date": "2023-12-31", "type_id": 1, "type": "pre_increase", "profit_min": 1e8, "profit_max": 1.2e8, "profit_last": 8e7, "profit_ratio_min": 25.0, "profit_ratio_max": 50.0}]),
        ("finance", "STK_AUDIT_OPINION"): pd.DataFrame([{"id": 2, "code": "000001.XSHE", "pub_date": "2024-04-20", "end_date": "2023-12-31", "report_type": 0, "opinion_type_id": 1, "opinion_type": "standard", "accounting_firm": "FirmA", "accountant": "CPA1"}]),
        ("finance", "STK_MANAGEMENT_INFO"): pd.DataFrame([{"id": 3, "code": "000001.XSHE", "pub_date": "2024-03-01", "person_id": "P1", "name": "Alice", "title": "CEO", "on_job": "1"}]),
        ("finance", "STK_EMPLOYEE_INFO"): pd.DataFrame([{"id": 4, "code": "000001.XSHE", "pub_date": "2024-04-20", "end_date": "2023-12-31", "employee": 5000.0, "retirement": 100.0, "graduate_rate": 0.2, "college_rate": 0.6, "middle_rate": 0.2}]),
        ("opt", "OPT_DAILY_PRICE"): pd.DataFrame([{"id": 5, "code": "10005001.XSHG", "date": "2024-06-03", "exchange_code": "XSHG", "close": 0.13, "volume": 500.0, "position": 1200.0}]),
        ("opt", "OPT_CONTRACT_INFO"): pd.DataFrame([{"id": 6, "code": "10005001.XSHG", "exchange_code": "XSHG", "underlying_symbol": "510050.XSHG", "contract_type": "CO", "exercise_price": 2.5, "contract_unit": 10000.0, "is_adjust": 0}]),
    }
    sec_df = pd.DataFrame([{"start_date": "2024-01-02", "end_date": "2024-06-21"}], index=pd.Index(["IF2406.CCFX"], name="code"))
    px_df = pd.DataFrame([{"time": "2024-06-03", "code": "IF2406.CCFX", "open": 3575.0, "high": 3605.0, "low": 3568.0, "close": 3598.0, "volume": 65000.0, "money": 7.0e10, "open_interest": 95000.0}])
    backend = FakeTier4Backend(orm_tables=orm_tables, futures_securities=sec_df, futures_prices=px_df)

    conn = duckdb.connect(":memory:")
    try:
        for spec in registered:
            start_s, end_s = ("2022-01-01", "2022-12-31") if spec.dataset == "alt.macro_indicator_events" else ("2024-01-01", "2024-12-31")
            cfg = {"dataset": spec.dataset, "chunk_id": "c1", "task_prefix": f"{spec.table}_", "start_date": start_s, "end_date": end_s}
            cfg_path = tmp_path / f"{spec.table}_c1.config.json"
            cfg_path.write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
            sidecar = t4.run_remote_chunk(cfg_path, backend=backend)
            pq_path = tmp_path / sidecar["parquet_file"]
            chunk = ChunkInput("c1", pq_path, compute_file_sha256(pq_path), expected_rows=sidecar["rows"])

            r1 = load_chunks(conn, get_table_spec(spec.dataset), [chunk])
            r2 = load_chunks(conn, get_table_spec(spec.dataset), [chunk])
            assert r1.inserted_rows == sidecar["rows"] > 0 and r1.loaded_chunks == 1
            assert r2.inserted_rows == 0 and r2.skipped_chunks == 1 and r2.total_rows == r1.total_rows

        ann_val = conn.execute(
            "SELECT announced_at_utc AT TIME ZONE 'UTC' FROM alt.macro_indicator_events "
            "WHERE source_table = 'MAC_FIXED_INVESTMENT' AND indicator_id = 'fixed_assets_investment'"
        ).fetchone()[0]
        assert ann_val == datetime(2022, 10, 24, 1, 30, 0)

        # Verify all-NULL announced_at_utc (MAC_LEND_RATE-only chunk) loads cleanly into TIMESTAMPTZ.
        lend_cfg = {"dataset": "alt.macro_indicator_events", "chunk_id": "lend_only", "task_prefix": "lend_", "source_table": "MAC_LEND_RATE", "start_date": "2023-01-01", "end_date": "2023-12-31"}
        lend_cfg_path = tmp_path / "lend_only.config.json"
        lend_cfg_path.write_text(json.dumps(lend_cfg, sort_keys=True), encoding="utf-8")
        lend_backend = FakeTier4Backend(orm_tables={("macro", "MAC_LEND_RATE"): pd.DataFrame([{"id": 999, "day": "2023-06-01", "term_id": "7D", "currency_id": "CNY", "interest_rate": 2.05}])})
        lend_sc = t4.run_remote_chunk(lend_cfg_path, backend=lend_backend)
        lend_pq = tmp_path / lend_sc["parquet_file"]
        r_lend = load_chunks(conn, get_table_spec("alt.macro_indicator_events"), [ChunkInput("lend_only", lend_pq, compute_file_sha256(lend_pq), expected_rows=1)])
        assert r_lend.inserted_rows == 1
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Spec-First #6: Standalone remote execution in isolated PYTHONPATH
# ---------------------------------------------------------------------------
def test_ce6_standalone_isolated_pythonpath_passes_verify_local_chunk(tmp_path: Path) -> None:
    iso_dir = tmp_path / "isolated_remote"
    iso_dir.mkdir()
    script_copy = iso_dir / "jq_gapfill_tier4.py"
    shutil.copy2(ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier4.py", script_copy)

    (iso_dir / "jqdata.py").write_text(
        "import pandas as pd\n"
        "class _Pred:\n"
        "    def __init__(self, kind): self.kind = kind\n"
        "    def __or__(self, o): return _Pred('invalid_pub')\n"
        "class _Col:\n"
        "    def __ge__(self, o): return _Pred('date')\n"
        "    def __le__(self, o): return _Pred('date')\n"
        "    def __lt__(self, o): return _Pred('invalid_pub')\n"
        "    def __gt__(self, o): return _Pred('id')\n"
        "    def is_(self, o): return _Pred('invalid_pub')\n"
        "    def asc(self): return self\n"
        "    def in_(self, v): return _Pred('in')\n"
        "class _Model:\n"
        "    id = _Col()\n"
        "    pub_date = _Col()\n"
        "class _Query:\n"
        "    def __init__(self): self.invalid = False\n"
        "    def filter(self, *a):\n"
        "        if any(getattr(x, 'kind', '') == 'invalid_pub' for x in a): self.invalid = True\n"
        "        return self\n"
        "    def order_by(self, *a): return self\n"
        "    def limit(self, n): return self\n"
        "def query(m): return _Query()\n"
        "class _Finance:\n"
        "    STK_EMPLOYEE_INFO = _Model\n"
        "    @staticmethod\n"
        "    def run_query(q):\n"
        "        if q.invalid:\n"
        "            return pd.DataFrame([{'id': 1, 'code': '000001.XSHE', 'pub_date': '1900-01-01', 'end_date': '2023-12-31', 'employee': 1.0}])\n"
        "        return pd.DataFrame([{'id': 2, 'code': '000001.XSHE', 'pub_date': '2024-04-01', 'end_date': '2023-12-31', 'employee': 4200.0}])\n"
        "finance = _Finance()\n",
        encoding="utf-8",
    )

    cfg = {
        "dataset": "alt.event_employee_info", "chunk_id": "2024_2025", "task_prefix": "ak_t4_ei_",
        "start_date": "2024-01-01", "end_date": "2025-12-31", "source": "jq_native", "data_version": "v1", "page_size": 5000,
    }
    cfg_path = iso_dir / "ak_t4_ei_2024_2025.config.json"
    cfg_path.write_text(json.dumps(cfg, sort_keys=True, separators=(",", ":")), encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(iso_dir)
    proc = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path = [{str(iso_dir)!r}] + [p for p in sys.path if {str(ROOT)!r} not in p]; import jq_gapfill_tier4 as m; assert 'data_pipeline' not in sys.modules; raise SystemExit(m.main(['--config', {str(cfg_path)!r}]))"],
        cwd=iso_dir, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["rows"] == 1 and payload["quarantined_rows"] == 1

    pq_path = iso_dir / "ak_t4_ei_2024_2025.parquet"
    res_path = iso_dir / "ak_t4_ei_2024_2025.result.json"
    exp_cols = tuple(c for c, _ in t4._SPEC_DEF_BY_DATASET["alt.event_employee_info"]["columns"])
    sidecar, row_count = verify_local_chunk(pq_path, res_path, ChunkSpec("2024_2025", cfg, exp_cols))
    assert row_count == 1 and sidecar["quarantined_rows"] == 1
    assert pq.read_table(pq_path).to_pylist()[0]["employee"] == pytest.approx(4200.0)
