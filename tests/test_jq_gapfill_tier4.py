"""Spec-First, I1 PIT invariant, and idempotent DuckDB tests for Tier 4 native gapfill (NERE-3661)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _jq_gapfill_isolation import run_isolated_extractor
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


# ---------------------------------------------------------------------------
# Spec-First #2 & R1 P1 #1: I1 sentinel/NULL pub_date quarantine & DDL CHECK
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


def test_loader_rejects_employee_sentinel_pub_date_via_ddl_check(tmp_path: Path) -> None:
    """DDL CHECK (pub_date >= DATE '1990-01-01') rejects forged sentinel pub_date on load_chunks."""
    dataset = "alt.event_employee_info"
    t4.register_tier4_specs()
    empty, _ = t4.extract_chunk({"dataset": dataset, "start_date": "2024-01-01", "end_date": "2024-12-31"}, backend=FakeTier4Backend())
    path = tmp_path / "sentinel.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "instrument_id": "000001.XSHE", "source_record_id": 1, "pub_date": date(1900, 1, 1),
        "end_date": date(2023, 12, 31), "employee": 100.0, "source": "synthetic", "data_version": "v1",
    }], schema=empty.schema), path)
    chunk = ChunkInput("sentinel", path, compute_file_sha256(path), expected_rows=1)
    with duckdb.connect(":memory:") as conn:
        with pytest.raises((ValueError, duckdb.ConstraintException)):
            load_chunks(conn, dataset, [chunk])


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
# Spec-First #5: Multi-schema alt.* registration, planning & idempotent load (6 tables)
# ---------------------------------------------------------------------------
def test_ce5_all_6_alt_tables_idempotent_duckdb_load(tmp_path: Path) -> None:
    registered = t4.register_tier4_specs()
    assert len(registered) == 6
    assert {s.qualified_name for s in registered} == {
        "alt.event_earnings_forecast", "alt.event_audit_opinion", "alt.event_management_appointment",
        "alt.event_employee_info", "alt.derivatives_index_futures_1d", "alt.derivatives_option_daily_1d",
    }
    plans = t4.build_tier4_window_configs(tmp_path / "work")
    assert set(plans) == {s.dataset for s in registered}
    assert all(len(w.chunks) > 0 for w in plans.values())

    orm_tables = {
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

    with duckdb.connect(":memory:") as conn:
        for spec in registered:
            cfg = {"dataset": spec.dataset, "chunk_id": "c1", "task_prefix": f"{spec.table}_", "start_date": "2024-01-01", "end_date": "2024-12-31"}
            cfg_path = tmp_path / f"{spec.table}_c1.config.json"
            cfg_path.write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
            sidecar = t4.run_remote_chunk(cfg_path, backend=backend)
            pq_path = tmp_path / sidecar["parquet_file"]
            chunk = ChunkInput("c1", pq_path, compute_file_sha256(pq_path), expected_rows=sidecar["rows"])

            r1 = load_chunks(conn, get_table_spec(spec.dataset), [chunk])
            r2 = load_chunks(conn, get_table_spec(spec.dataset), [chunk])
            assert r1.inserted_rows == sidecar["rows"] > 0 and r1.loaded_chunks == 1
            assert r2.inserted_rows == 0 and r2.skipped_chunks == 1 and r2.total_rows == r1.total_rows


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

    proc = run_isolated_extractor(
        script_copy,
        ["--config", str(cfg_path)],
        cwd=iso_dir,
        repo_root=ROOT,
        extra_sys_paths=[iso_dir],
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


def test_run_remote_chunk_passes_str_path_to_pyarrow_write_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3677: pyarrow 2.0.0 compatibility requires str path in pq.write_table."""
    seen_targets: list[Any] = []
    orig_write_table = pq.write_table

    def _spy_write_table(table: Any, where: Any, *args: Any, **kwargs: Any) -> Any:
        seen_targets.append(where)
        return orig_write_table(table, where, *args, **kwargs)

    monkeypatch.setattr(pq, "write_table", _spy_write_table)
    cfg = {"dataset": "alt.event_employee_info", "chunk_id": "str_check", "start_date": "2024-01-01", "end_date": "2024-12-31"}
    cfg_path = tmp_path / "str_check.config.json"
    cfg_path.write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
    backend = FakeTier4Backend(orm_tables={("finance", "STK_EMPLOYEE_INFO"): pd.DataFrame([{"id": 1, "code": "000001.XSHE", "pub_date": "2024-04-20", "employee": 100.0}])})
    t4.run_remote_chunk(cfg_path, backend=backend)
    assert seen_targets and all(isinstance(target, str) for target in seen_targets)


# ---------------------------------------------------------------------------
# NERE-3678 C1–C3: jqdata / jqdata.apis split & flat namespace compatibility
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["split", "both_prefer_jqdata", "flat"])
def test_jqdata_namespace_fallback_live_tier4(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """NERE-3678 C1/C2 + R1 P1-1: _LiveJqBackend locks jqdata -> jqdata.apis priority and flat fallback."""
    import types

    sec_df = pd.DataFrame(
        [{"start_date": "2024-01-02", "end_date": "2024-06-21"}],
        index=pd.Index(["IF2406.CCFX"], name="code"),
    )
    px_df = pd.DataFrame([{
        "time": "2024-06-03", "code": "IF2406.CCFX",
        "open": 3575.0, "high": 3605.0, "low": 3568.0, "close": 3598.0,
        "volume": 65000.0, "money": 7.0e10, "open_interest": 95000.0,
    }])

    def _get_all_securities(types: list[str], date: Any = None) -> pd.DataFrame:
        assert types == ["futures"] and date is None
        return sec_df.copy()

    def _get_price(security: list[str], **kwargs: Any) -> pd.DataFrame:
        assert security == ["IF2406.CCFX"]
        return px_df.copy()

    def _poison_apis(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("jqdata.apis must not shadow an API already exported by jqdata")

    jq_mod = types.ModuleType("jqdata")
    if layout == "split":
        apis_mod = types.ModuleType("jqdata.apis")
        apis_mod.get_all_securities = _get_all_securities  # type: ignore[attr-defined]
        apis_mod.get_price = _get_price  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
    elif layout == "both_prefer_jqdata":
        jq_mod.get_all_securities = _get_all_securities  # type: ignore[attr-defined]
        jq_mod.get_price = _get_price  # type: ignore[attr-defined]
        apis_mod = types.ModuleType("jqdata.apis")
        apis_mod.get_all_securities = _poison_apis  # type: ignore[attr-defined]
        apis_mod.get_price = _poison_apis  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
    else:
        jq_mod.get_all_securities = _get_all_securities  # type: ignore[attr-defined]
        jq_mod.get_price = _get_price  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)

    table, meta = t4.extract_chunk(
        {"dataset": "alt.derivatives_index_futures_1d", "chunk_id": "if_2024", "start_date": "2024-06-01", "end_date": "2024-06-30", "product_root": "IF"},
        backend=None,
    )
    assert meta["rows"] == 1
    assert table.to_pylist()[0]["contract_id"] == "IF2406.CCFX"


@pytest.mark.parametrize("layout", ["split", "flat"])
def test_jqdata_namespace_missing_attr_fails_closed_tier4(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """NERE-3678 C3: missing attribute across jqdata and jqdata.apis raises AttributeError (never None)."""
    import types

    monkeypatch.setitem(sys.modules, "jqdata", types.ModuleType("jqdata"))
    if layout == "split":
        monkeypatch.setitem(sys.modules, "jqdata.apis", types.ModuleType("jqdata.apis"))
    else:
        monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)

    live = t4._LiveJqBackend()
    with pytest.raises(AttributeError, match="get_all_securities"):
        live.get_all_securities(["futures"])
    with pytest.raises(AttributeError, match="get_price"):
        live.get_price(["IF2406.CCFX"], start_date="2024-06-01", end_date="2024-06-03", frequency="daily", fields=["close"])


# ---------------------------------------------------------------------------
# NERE-3756 CB6: Index futures contract lifetime & OHLC-NULL placeholder guard
# ---------------------------------------------------------------------------
def test_nere3756_cb6_index_futures_filters_outside_lifetime_and_ohlc_null_placeholders() -> None:
    """NERE-3756 CB6: drop pre-list/post-expire/out-of-window/all-OHLC-NULL rows while keeping valid volume=0 rows."""
    code = "IF2001.CCFX"
    meta = pd.DataFrame([{"code": code, "start_date": "2020-01-06", "end_date": "2020-01-17"}])
    prices = pd.DataFrame([
        # Pre-listing placeholder (OHLC=NaN, volume=0.0) -> dropped.
        {"code": code, "time": "2020-01-03", "open": None, "high": None, "low": None, "close": None, "volume": 0.0, "money": 0.0, "open_interest": 0.0},
        # In-lifetime all-OHLC-NULL placeholder (volume=0.0) -> dropped.
        {"code": code, "time": "2020-01-06", "open": float("nan"), "high": float("nan"), "low": float("nan"), "close": float("nan"), "volume": 0.0, "money": 0.0, "open_interest": 0.0},
        # In-lifetime valid price with zero volume -> kept.
        {"code": code, "time": "2020-01-07", "open": 4100.0, "high": 4105.0, "low": 4095.0, "close": 4102.0, "volume": 0.0, "money": 0.0, "open_interest": 120.0},
        # In-lifetime expire_date boundary -> kept.
        {"code": code, "time": "2020-01-17", "open": 4150.0, "high": 4160.0, "low": 4140.0, "close": 4155.0, "volume": 10.0, "money": 1.2e7, "open_interest": 0.0},
        # Post-expiry row even with non-null OHLC -> dropped.
        {"code": code, "time": "2020-01-20", "open": 4155.0, "high": 4155.0, "low": 4155.0, "close": 4155.0, "volume": 0.0, "money": 0.0, "open_interest": 0.0},
    ])
    backend = FakeTier4Backend(futures_securities=meta, futures_prices=prices)
    table, meta_out = t4.extract_chunk(
        {"dataset": "alt.derivatives_index_futures_1d", "start_date": "2020-01-01", "end_date": "2020-01-31", "product_root": "IF"},
        backend=backend,
    )
    rows = table.to_pylist()
    assert meta_out["rows"] == 2
    assert [r["trade_date"] for r in rows] == [date(2020, 1, 7), date(2020, 1, 17)]
    assert rows[0]["volume"] == pytest.approx(0.0) and rows[0]["close"] == pytest.approx(4102.0)

    # Also enforce query [start_date, end_date] clamp when upstream returns in-lifetime dates outside the chunk window.
    clamped, _ = t4.extract_chunk(
        {"dataset": "alt.derivatives_index_futures_1d", "start_date": "2020-01-07", "end_date": "2020-01-10", "product_root": "IF"},
        backend=backend,
    )
    assert clamped["trade_date"].to_pylist() == [date(2020, 1, 7)]


# ---------------------------------------------------------------------------
# NERE-3756 CB10: Fail-closed no-overwrite guard across all 6 Tier 1-4 extractors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("extractor_name", ["tier1", "tier2", "tier3_corp", "tier3_holders", "tier4", "tier4_macro"])
@pytest.mark.parametrize("existing_kind", ["parquet_only", "result_only", "dangling_symlink"])
def test_nere3756_cb10_all_six_extractors_fail_closed_on_existing_targets(
    tmp_path: Path, extractor_name: str, existing_kind: str
) -> None:
    """NERE-3756 CB10: all 6 Tier 1-4 extractors fail closed with FileExistsError and preserve existing artifacts byte-for-byte."""
    from data_pipeline.extractors import (
        jq_gapfill_tier1 as t1,
        jq_gapfill_tier2 as t2,
        jq_gapfill_tier3_corp as t3a,
        jq_gapfill_tier3_holders as t3b,
        jq_gapfill_tier4_macro as t4m,
    )

    work = tmp_path / f"{extractor_name}_{existing_kind}"
    work.mkdir()
    pq_path = work / "chunk.parquet"
    res_path = work / "chunk.result.json"
    orig_pq = b"PREEXISTING_PARQUET_SENTINEL"
    orig_res = b'{"preexisting":true}\n'
    if existing_kind == "parquet_only":
        pq_path.write_bytes(orig_pq)
    elif existing_kind == "result_only":
        res_path.write_bytes(orig_res)
    else:
        pq_path.symlink_to(work / "missing_target.parquet")

    called = {"n": 0}

    def _poison(*_a: Any, **_kw: Any) -> Any:
        called["n"] += 1
        raise AssertionError("Extractor must fail closed before calling upstream API")

    class _PoisonApi:
        def __getattr__(self, _name: str) -> Any:
            return _poison

    cfg_path = work / "chunk.config.json"
    if extractor_name == "tier1":
        cfg_path.write_text(json.dumps({"dataset": "ref_security_master", "chunk_id": "chunk"}), encoding="utf-8")
        with pytest.raises(FileExistsError):
            t1.run_remote_chunk(cfg_path, jq_api=_PoisonApi())
    elif extractor_name == "tier2":
        cfg_path.write_text(json.dumps({"dataset": t2.BILLBOARD_DATASET, "chunk_id": "chunk", "start_date": "2024-01-02", "end_date": "2024-01-02"}), encoding="utf-8")
        with pytest.raises(FileExistsError):
            t2.run_remote_chunk(cfg_path, jq_api=_PoisonApi())
    elif extractor_name == "tier3_corp":
        cfg_path.write_text(json.dumps({"dataset": "corp.corporate_capital_change_events", "chunk_id": "chunk", "start_date": "2024-01-01", "end_date": "2024-12-31"}), encoding="utf-8")
        with pytest.raises(FileExistsError):
            t3a.extract_chunk_to_files(cfg_path, query_page=_poison)
    elif extractor_name == "tier3_holders":
        cfg_path.write_text(json.dumps({"dataset": "corp.shareholder_count_events", "chunk_id": "chunk", "start_date": "2024-01-01", "end_date": "2024-12-31"}), encoding="utf-8")
        with pytest.raises(FileExistsError):
            t3b.run_remote_extraction(cfg_path, fetch_page=_poison)
    elif extractor_name == "tier4":
        cfg_path.write_text(json.dumps({"dataset": "alt.event_employee_info", "chunk_id": "chunk", "start_date": "2024-01-01", "end_date": "2024-12-31"}), encoding="utf-8")
        with pytest.raises(FileExistsError):
            t4.run_remote_chunk(cfg_path, backend=_PoisonApi())  # type: ignore[arg-type]
    else:
        cfg_path.write_text(json.dumps({"dataset": t4m.MACRO_DATASET, "chunk_id": "chunk", "source_table": "macro.MAC_LEND_RATE", "start_date": "2024-01-01", "end_date": "2024-12-31"}), encoding="utf-8")
        with pytest.raises(FileExistsError):
            t4m.run_remote_chunk(cfg_path, backend=_PoisonApi())  # type: ignore[arg-type]

    assert called["n"] == 0
    if existing_kind == "parquet_only":
        assert pq_path.read_bytes() == orig_pq and not res_path.exists()
    elif existing_kind == "result_only":
        assert res_path.read_bytes() == orig_res and not pq_path.exists()
    else:
        assert pq_path.is_symlink() and not res_path.exists()


def test_nere3756_cb10_mid_run_appearing_target_fails_closed_without_stray_artifacts(tmp_path: Path) -> None:
    """NERE-3756 CB10: if target file appears mid-extraction (TOCTOU), commit fails closed and leaves zero partial artifacts."""
    cfg_path = tmp_path / "toctou.config.json"
    cfg_path.write_text(
        json.dumps({"dataset": "alt.event_employee_info", "chunk_id": "toctou", "start_date": "2024-01-01", "end_date": "2024-12-31"}),
        encoding="utf-8",
    )
    pq_path, res_path = tmp_path / "toctou.parquet", tmp_path / "toctou.result.json"

    class _RaceBackend(FakeTier4Backend):
        def query_orm(self, namespace: str, table_name: str, **kwargs: Any) -> pd.DataFrame:
            res_path.write_bytes(b'{"raced":true}\n')
            return super().query_orm(namespace, table_name, **kwargs)

    backend = _RaceBackend(orm_tables={("finance", "STK_EMPLOYEE_INFO"): pd.DataFrame([{"id": 1, "code": "000001.XSHE", "pub_date": "2024-04-20", "employee": 10.0}])})
    with pytest.raises(FileExistsError):
        t4.run_remote_chunk(cfg_path, backend=backend)
    assert res_path.read_bytes() == b'{"raced":true}\n'
    assert not pq_path.exists()
    assert not list(tmp_path.glob("*.tmp*"))


# ---------------------------------------------------------------------------
# NERE-3772 P1-3 (C1/C2, I2): Index futures date-index extraction & fail-closed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "layout",
    [
        "datetime_index_with_code",
        "str_date_index_with_code",
        "compact_and_slash_dates",
        "datetime_index_no_code_single_contract",
        "int_yyyymmdd_index_no_code_single_contract",
        "int_yyyymmdd_index_with_code",
        "explicit_time_and_code",
        "datetime_index_named_code_with_code_col",
    ],
)
def test_nere3772_p1_3_c1_index_futures_date_index_and_code_layouts(layout: str) -> None:
    """NERE-3772 C1 (I2): decouple date-index extraction from code backfill across cross-holiday/weekend dates."""
    code = "IF2603.CCFX"
    days = ["2025-12-31", "2026-01-05"]  # Crosses New Year holiday + weekend
    int_days = [20251231, 20260105]
    sec = pd.DataFrame([{"start_date": "2025-07-01", "end_date": "2026-03-20"}], index=pd.Index([code], name="code"))

    if layout == "datetime_index_with_code":
        px = pd.DataFrame(
            {"code": [code, code], "open": [4000.0, 4010.0], "close": [4005.0, 4020.0]},
            index=pd.DatetimeIndex(days),
        )
    elif layout in ("str_date_index_with_code", "compact_and_slash_dates"):
        px = pd.DataFrame(
            {"code": [code, code], "open": [4000.0, 4010.0], "close": [4005.0, 4020.0]},
            index=pd.Index(days if layout == "str_date_index_with_code" else ["20251231", "2026/01/05"]),
        )
    elif layout == "datetime_index_no_code_single_contract":
        px = pd.DataFrame(
            {"open": [4000.0, 4010.0], "close": [4005.0, 4020.0]},
            index=pd.DatetimeIndex(days),
        )
    elif layout == "int_yyyymmdd_index_no_code_single_contract":
        px = pd.DataFrame(
            {"open": [4000.0, 4010.0], "close": [4005.0, 4020.0]},
            index=pd.Index(int_days),
        )
    elif layout == "int_yyyymmdd_index_with_code":
        px = pd.DataFrame(
            {"code": [code, code], "open": [4000.0, 4010.0], "close": [4005.0, 4020.0]},
            index=pd.Index(int_days),
        )
    elif layout == "datetime_index_named_code_with_code_col":
        px = pd.DataFrame(
            {"code": [code, code], "open": [4000.0, 4010.0], "close": [4005.0, 4020.0]},
            index=pd.DatetimeIndex(days, name="code"),
        )
    else:
        px = pd.DataFrame(
            {"time": days, "code": [code, code], "open": [4000.0, 4010.0], "close": [4005.0, 4020.0]}
        )

    orig_cols, orig_index = list(px.columns), px.index.copy()

    class _PreserveIndexBackend(FakeTier4Backend):
        def get_price(self, security: Sequence[str], **kwargs: Any) -> pd.DataFrame:
            return px

    table, meta = t4.extract_chunk(
        {"dataset": "alt.derivatives_index_futures_1d", "start_date": "2025-12-31", "end_date": "2026-01-06", "product_root": "IF"},
        backend=_PreserveIndexBackend(futures_securities=sec, futures_prices=px),
    )
    rows = table.to_pylist()
    assert meta["rows"] == 2
    assert meta["quarantined_rows"] == 0
    assert [r["contract_id"] for r in rows] == [code, code]
    assert [r["trade_date"] for r in rows] == [date(2025, 12, 31), date(2026, 1, 5)]
    assert [r["close"] for r in rows] == [pytest.approx(4005.0), pytest.approx(4020.0)]
    # Caller's price frame must never be mutated in-place.
    assert list(px.columns) == orig_cols
    assert px.index.equals(orig_index)


@pytest.mark.parametrize(
    "bad_index",
    [
        # NERE-3779: neither a name nor a valid first value certifies the index.
        pytest.param(pd.RangeIndex(2, name="time"), id="range_time"),
        pytest.param(pd.RangeIndex(2, name="date"), id="range_date"),
        pytest.param(pd.Index([2025, 2026], name="time"), id="named_years"),
        pytest.param(pd.Index(["2025", "2026"]), id="years"),
        pytest.param(pd.Index(["2026-01", "2026-02"]), id="months"),
        pytest.param(pd.Index(["2025-12-31", "2026-02-30"]), id="invalid_second_date"),
        pytest.param(pd.Index([20251231, 2026]), id="short_second_integer"),
        pytest.param(pd.MultiIndex.from_tuples([(2025, 12), (2026, 1)]), id="multi"),
        pytest.param(pd.RangeIndex(0, 2), id="range_0_2"),
        pytest.param(pd.RangeIndex(2024, 2026), id="range_year_like_2024_2026"),
        pytest.param(pd.Index([2024, 2025]), id="int_year_like_2024_2025"),
        pytest.param(pd.Index(["not-a-date", "bad-date"]), id="non_date_strings"),
    ],
)
def test_nere3772_p1_3_c2_index_futures_missing_date_fails_closed(bad_index: pd.Index) -> None:
    """NERE-3772 C2 (I2): fail closed with ValueError when neither date column nor date index is present."""
    code = "IF2603.CCFX"
    sec = pd.DataFrame([{"start_date": "2025-07-01", "end_date": "2026-03-20"}], index=pd.Index([code], name="code"))
    px = pd.DataFrame(
        {"code": [code, code], "open": [4000.0, 4010.0], "close": [4005.0, 4020.0]},
        index=bad_index,
    )

    class _PreserveIndexBackend(FakeTier4Backend):
        def get_price(self, security: Sequence[str], **kwargs: Any) -> pd.DataFrame:
            return px

    with pytest.raises(ValueError, match="missing date"):
        t4.extract_chunk(
            {"dataset": "alt.derivatives_index_futures_1d", "start_date": "2025-12-31", "end_date": "2026-01-06", "product_root": "IF"},
            backend=_PreserveIndexBackend(futures_securities=sec, futures_prices=px),
        )
