"""Spec-First C1-C7, I1/I2 invariant, and DuckDB CHECK tests for Tier 4 macro (NERE-3668)."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.extractors import jq_gapfill_tier4_macro as mac
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, verify_local_chunk
from data_pipeline.loaders import cn_equity_gapfill_specs as specs_mod
from data_pipeline.loaders.cn_equity_gapfill_loader import ChunkInput, compute_file_sha256, load_chunks
from data_pipeline.loaders.cn_equity_gapfill_specs import TIER1_TABLE_SPECS, get_table_spec

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_spec_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(specs_mod, "_REGISTRY", {spec.dataset: spec for spec in TIER1_TABLE_SPECS})


class FakeMacroBackend:
    """In-memory synthetic JoinQuant macro backend supporting inclusive/half-open bounds and id cursor paging."""

    def __init__(
        self,
        tables: Mapping[str, pd.DataFrame] | None = None,
        *,
        pass_through_invalid_dates: bool = False,
        cap_page_size: int | None = None,
    ) -> None:
        self.tables = {k: v.copy() for k, v in (tables or {}).items()}
        self.pass_through_invalid_dates = pass_through_invalid_dates
        self.cap_page_size = cap_page_size
        self.calls: list[dict[str, Any]] = []

    def query_orm(
        self,
        table_name: str,
        *,
        date_col: str,
        start_bound: str,
        end_bound: str,
        end_exclusive: bool,
        last_id: int,
        page_size: int,
    ) -> pd.DataFrame:
        self.calls.append({
            "table_name": table_name,
            "date_col": date_col,
            "start_bound": start_bound,
            "end_bound": end_bound,
            "end_exclusive": end_exclusive,
            "last_id": last_id,
            "page_size": page_size,
        })
        df = self.tables.get(table_name, pd.DataFrame()).copy()
        if df.empty:
            return df
        eff_limit = min(page_size, self.cap_page_size) if self.cap_page_size is not None else page_size
        if date_col in df.columns:
            raw_s = df[date_col].astype("string")
            if end_exclusive:
                norm_s = raw_s.map(lambda v: v if pd.isna(v) else (v if len(str(v)) > 10 else f"{v} 00:00:00"))
                mask = (norm_s >= start_bound) & (norm_s < end_bound)
            else:
                d_s = raw_s.str.slice(0, 10)
                mask = (d_s >= start_bound) & (d_s <= end_bound)
            if self.pass_through_invalid_dates:
                mask = raw_s.isna() | (raw_s.str.slice(0, 10) < "1990-01-01") | mask
            df = df.loc[mask.fillna(False)]
        if "id" in df.columns:
            id_num = pd.to_numeric(df["id"], errors="coerce")
            df = df.loc[id_num.isna() | (id_num > last_id)].copy()
            df["_sort_id"] = pd.to_numeric(df["id"], errors="coerce").fillna(-1)
            df = df.sort_values("_sort_id", ascending=True).drop(columns=["_sort_id"]).head(eff_limit)
        return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# C1: 5 unversioned monthly tables rejected fail-closed (independent frozen list)
# ---------------------------------------------------------------------------
_FROZEN_QUARANTINED_MONTHLY_TABLES: tuple[str, ...] = (
    "macro.MAC_CPI_MONTH",
    "macro.MAC_MONEY_SUPPLY_MONTH",
    "macro.MAC_FIXED_INVESTMENT",
    "macro.MAC_INDUSTRY_ESTATE_INVEST_MONTH",
    "macro.MAC_SOCIAL_SCALE_FINANCE_MONTH",
)


def test_c1_monthly_quarantine_inventory() -> None:
    """Gate 1 R1 P1-3: independently lock all 5 quarantined unversioned monthly table names."""
    assert set(mac.QUARANTINED_UNVERSIONED_MONTHLY_TABLES) == set(_FROZEN_QUARANTINED_MONTHLY_TABLES)


@pytest.mark.parametrize(
    "raw_table",
    [
        *_FROZEN_QUARANTINED_MONTHLY_TABLES,
        *(t.split(".", 1)[1] for t in _FROZEN_QUARANTINED_MONTHLY_TABLES),
    ],
)
def test_c1_unversioned_monthly_tables_rejected_fail_closed(tmp_path: Path, raw_table: str) -> None:
    backend = FakeMacroBackend()
    with pytest.raises(ValueError, match="quarantined fail-closed"):
        mac.extract_chunk(
            {
                "dataset": mac.MACRO_DATASET,
                "source_table": raw_table,
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
            },
            backend=backend,
        )
    with pytest.raises(ValueError, match="quarantined fail-closed"):
        mac.build_tier4_macro_window_configs(tmp_path / "work", source_tables=[raw_table])
    assert backend.calls == []


# ---------------------------------------------------------------------------
# C2: MAC_LEND_RATE real 7-column mapping + NULL/sentinel quarantine
# ---------------------------------------------------------------------------
def test_c2_lend_rate_real_columns_and_quarantine() -> None:
    df = pd.DataFrame([
        {
            "id": 101,
            "day": "2024-01-02",
            "market_id": 1,
            "term_id": "O/N",
            "currency_id": "CNY",
            "currency_name": "RMB",
            "interest_rate": 1.85,
        },
        {
            "id": 102,
            "day": None,
            "market_id": 1,
            "term_id": "1W",
            "currency_id": "CNY",
            "currency_name": "RMB",
            "interest_rate": 2.01,
        },
        {
            "id": 103,
            "day": "1989-12-31",
            "market_id": 2,
            "term_id": "1M",
            "currency_id": "CNY",
            "currency_name": None,
            "interest_rate": 2.30,
        },
    ])
    backend = FakeMacroBackend({"MAC_LEND_RATE": df}, pass_through_invalid_dates=True)
    table, meta = mac.extract_chunk(
        {
            "dataset": mac.MACRO_DATASET,
            "source_table": "macro.MAC_LEND_RATE",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        },
        backend=backend,
    )
    assert meta["rows"] == 1
    assert meta["quarantined_rows"] == 2
    assert table.schema.field("announced_at_utc").type == pa.timestamp("us", tz="UTC")
    row = table.to_pylist()[0]
    assert row["indicator_id"] == "interest_rate"
    assert row["source_table"] == "macro.MAC_LEND_RATE"
    assert row["source_record_id"] == 101
    assert row["area_code"] == "1"
    assert row["term_id"] == "O/N"
    assert row["currency_id"] == "CNY"
    assert row["value"] == pytest.approx(1.85)
    assert row["pub_date"] == date(2024, 1, 2)
    assert row["event_date"] == date(2024, 1, 2)
    assert row["announced_at_utc"] is None
    assert row["pub_date_source"] == "native_day"
    assert json.loads(row["extra_json"]) == {"currency_name": "RMB"}

    # Final partial page containing only NULL-id rows quarantines cleanly instead of failing cursor check.
    null_id_df = pd.DataFrame([{"id": None, "day": "2024-01-02", "interest_rate": 1.85}])
    t_null, m_null = mac.extract_chunk(
        {"dataset": mac.MACRO_DATASET, "source_table": "macro.MAC_LEND_RATE", "start_date": "2024-01-01", "end_date": "2024-12-31"},
        backend=FakeMacroBackend({"MAC_LEND_RATE": null_id_df}),
    )
    assert t_null.num_rows == 0 and m_null["quarantined_rows"] == 1


# ---------------------------------------------------------------------------
# C3: MAC_STATS_REPORT_CALENDAR UTC+8->UTC, midnight cross-day, timeless quarantine, year-end half-open bound
# ---------------------------------------------------------------------------
def test_c3_report_calendar_timezone_cross_day_timeless_quarantine_and_half_open_bound() -> None:
    df = pd.DataFrame([
        {"id": 9693, "report_date": "2022-10-18 10:00:00", "content": "Fixed Asset Investment Monthly"},
        {"id": 10001, "report_date": "2024-01-01 00:30:00", "content": "New Year Early Release"},
        {"id": 10002, "report_date": "2024-12-31 09:30:00", "content": "Year-End PMI Release"},
        {"id": 10003, "report_date": "2024-05-01", "content": "Timeless Date Only"},
        {"id": 10004, "report_date": "2025-01-01 00:00:00", "content": "Next Year Boundary"},
    ])
    backend_2022 = FakeMacroBackend({"MAC_STATS_REPORT_CALENDAR": df})
    t_2022, m_2022 = mac.extract_chunk(
        {
            "dataset": mac.MACRO_DATASET,
            "source_table": "macro.MAC_STATS_REPORT_CALENDAR",
            "start_date": "2022-01-01",
            "end_date": "2022-12-31",
        },
        backend=backend_2022,
    )
    assert m_2022["rows"] == 1 and m_2022["quarantined_rows"] == 0
    r22 = t_2022.to_pylist()[0]
    assert r22["indicator_id"] == "report_calendar"
    assert r22["pub_date"] == date(2022, 10, 18)
    assert r22["event_date"] == date(2022, 10, 18)
    assert r22["announced_at_utc"] == datetime(2022, 10, 18, 2, 0, 0, tzinfo=timezone.utc)
    assert r22["pub_date_source"] == "official_calendar"
    assert json.loads(r22["extra_json"]) == {
        "content": "Fixed Asset Investment Monthly",
        "event_kind": "nbs_scheduled_release_calendar",
    }

    backend_2024 = FakeMacroBackend({"MAC_STATS_REPORT_CALENDAR": df})
    t_2024, m_2024 = mac.extract_chunk(
        {
            "dataset": mac.MACRO_DATASET,
            "source_table": "macro.MAC_STATS_REPORT_CALENDAR",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        },
        backend=backend_2024,
    )
    # Verify half-open upper bound < 2025-01-01 00:00:00 includes 2024-12-31 09:30:00 and excludes 2025-01-01 00:00:00.
    assert backend_2024.calls[0]["start_bound"] == "2024-01-01 00:00:00"
    assert backend_2024.calls[0]["end_bound"] == "2025-01-01 00:00:00"
    assert backend_2024.calls[0]["end_exclusive"] is True
    assert m_2024["rows"] == 2
    assert m_2024["quarantined_rows"] == 1
    by_id = {r["source_record_id"]: r for r in t_2024.to_pylist()}
    assert set(by_id) == {10001, 10002}
    # Midnight cross-day: 2024-01-01 00:30+08:00 -> pub_date 2024-01-01, UTC 2023-12-31T16:30:00Z.
    assert by_id[10001]["pub_date"] == date(2024, 1, 1)
    assert by_id[10001]["announced_at_utc"] == datetime(2023, 12, 31, 16, 30, 0, tzinfo=timezone.utc)
    # Year-end 2024-12-31 09:30+08:00 -> UTC 2024-12-31T01:30:00Z.
    assert by_id[10002]["pub_date"] == date(2024, 12, 31)
    assert by_id[10002]["announced_at_utc"] == datetime(2024, 12, 31, 1, 30, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# C4: 5,000-row cap pagination (id > last_id), unsorted IDs, non-advancing cursor, duplicate PK fail-closed
# ---------------------------------------------------------------------------
def test_c4_pagination_sorting_cap_and_duplicate_pk_fail_closed(tmp_path: Path) -> None:
    # Larger IDs intentionally carry earlier days so paging order (id ASC) differs from output sort order (pub_date ASC).
    df = pd.DataFrame([
        {"id": 50, "day": "2024-01-10", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "interest_rate": 1.5},
        {"id": 10, "day": "2024-05-01", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "interest_rate": 1.1},
        {"id": 40, "day": "2024-02-01", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "interest_rate": 1.4},
        {"id": 20, "day": "2024-04-01", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "interest_rate": 1.2},
        {"id": 30, "day": "2024-03-01", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "interest_rate": 1.3},
    ])
    backend = FakeMacroBackend({"MAC_LEND_RATE": df})
    table, meta = mac.extract_chunk(
        {
            "dataset": mac.MACRO_DATASET,
            "source_table": "macro.MAC_LEND_RATE",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "page_size": 2,
        },
        backend=backend,
    )
    assert meta["rows"] == 5 and meta["api_calls"] == 3
    assert [c["last_id"] for c in backend.calls] == [0, 20, 40]
    rows = table.to_pylist()
    assert [r["source_record_id"] for r in rows] == [50, 40, 30, 20, 10]
    assert [(r["pub_date"], r["indicator_id"]) for r in rows] == sorted(
        (r["pub_date"], r["indicator_id"]) for r in rows
    )

    # 5,000-row cap clamp in both extractor and planner prevents losing row 5001.
    big_df = pd.DataFrame({
        "id": range(1, 5002),
        "day": ["2024-06-01"] * 5001,
        "market_id": [1] * 5001,
        "term_id": ["O/N"] * 5001,
        "currency_id": ["CNY"] * 5001,
        "interest_rate": [1.8] * 5001,
    })
    capped_backend = FakeMacroBackend({"MAC_LEND_RATE": big_df}, cap_page_size=5000)
    t_big, m_big = mac.extract_chunk(
        {
            "dataset": mac.MACRO_DATASET,
            "source_table": "macro.MAC_LEND_RATE",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "page_size": 9999,
        },
        backend=capped_backend,
    )
    assert m_big["rows"] == 5001
    assert [c["page_size"] for c in capped_backend.calls] == [5000, 5000]
    plans = mac.build_tier4_macro_window_configs(tmp_path / "w", end_date=date(2007, 12, 31), page_size=9999)
    assert all(c.config["page_size"] == 5000 for c in plans[mac.MACRO_DATASET].chunks)

    # Duplicate PK from source must fail closed.
    dup_df = pd.DataFrame([
        {"id": 7, "day": "2024-01-02", "interest_rate": 1.8},
        {"id": 7, "day": "2024-01-02", "interest_rate": 1.9},
    ])
    with pytest.raises(ValueError, match="Duplicate primary key"):
        mac.extract_chunk(
            {
                "dataset": mac.MACRO_DATASET,
                "source_table": "macro.MAC_LEND_RATE",
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
            },
            backend=FakeMacroBackend({"MAC_LEND_RATE": dup_df}),
        )

    # Stuck non-advancing cursor fails closed.
    class _StuckBackend(FakeMacroBackend):
        def query_orm(self, table_name: str, **kwargs: Any) -> pd.DataFrame:
            return pd.DataFrame([{"id": 5, "day": "2024-01-02", "interest_rate": 1.8}])

    with pytest.raises(ValueError, match="Non-advancing ORM id cursor"):
        mac.extract_chunk(
            {
                "dataset": mac.MACRO_DATASET,
                "source_table": "macro.MAC_LEND_RATE",
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
                "page_size": 1,
            },
            backend=_StuckBackend(),
        )


def test_c4_page_ids_and_output_dates_have_distinct_orders() -> None:
    """Gate 1 R1 P1-3: id-cursor pagination order and (pub_date, indicator_id) output order are independently verified."""
    raw = pd.DataFrame([
        {"id": 2, "day": "2024-01-02", "interest_rate": 1.5},
        {"id": 1, "day": "2024-01-03", "interest_rate": 2.0},
    ])
    backend = FakeMacroBackend({"MAC_LEND_RATE": raw})
    table, _ = mac.extract_chunk(
        {"source_table": "MAC_LEND_RATE", "page_size": 1, "start_date": "2024-01-01", "end_date": "2024-01-31"},
        backend=backend,
    )
    assert [call["last_id"] for call in backend.calls] == [0, 1, 2]
    assert [row["source_record_id"] for row in table.to_pylist()] == [2, 1]


# ---------------------------------------------------------------------------
# C5: Real DuckDB Loader CHECK constraints & idempotent double load
# ---------------------------------------------------------------------------
def test_c5_duckdb_loader_idempotent_and_check_constraints(tmp_path: Path) -> None:
    registered = mac.register_tier4_macro_specs()
    assert len(registered) == 1
    spec = get_table_spec(mac.MACRO_DATASET)
    assert spec == mac.TIER4_MACRO_TABLE_SPEC

    backend = FakeMacroBackend({
        "MAC_LEND_RATE": pd.DataFrame([
            {"id": 1, "day": "2024-03-01", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "currency_name": "RMB", "interest_rate": 1.75},
        ]),
        "MAC_STATS_REPORT_CALENDAR": pd.DataFrame([
            {"id": 2, "report_date": "2024-03-09 09:30:00", "content": "CPI Monthly Report"},
        ]),
    })
    cfg = {
        "dataset": mac.MACRO_DATASET,
        "chunk_id": "valid_2024",
        "task_prefix": mac.TASK_PREFIX,
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
    }
    cfg_path = tmp_path / "ak_t4_mac_valid_2024.config.json"
    cfg_path.write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
    sidecar = mac.run_remote_chunk(cfg_path, backend=backend)
    pq_path = tmp_path / sidecar["parquet_file"]
    valid_chunk = ChunkInput("valid_2024", pq_path, compute_file_sha256(pq_path), expected_rows=2)

    with duckdb.connect(":memory:") as conn:
        r1 = load_chunks(conn, mac.MACRO_DATASET, [valid_chunk])
        r2 = load_chunks(conn, mac.MACRO_DATASET, [valid_chunk])
        assert (r1.inserted_rows, r1.loaded_chunks, r1.skipped_chunks, r1.total_rows) == (2, 1, 0, 2)
        assert (r2.inserted_rows, r2.loaded_chunks, r2.skipped_chunks, r2.total_rows) == (0, 0, 1, 2)

    # 3+ violating Parquets must all fail closed on DuckDB CHECK constraints.
    base_schema = pq.read_table(str(pq_path)).schema
    bad_rows: list[tuple[str, dict[str, Any]]] = [
        (
            "calendar_null_utc",
            {
                "indicator_id": "report_calendar",
                "source_table": "macro.MAC_STATS_REPORT_CALENDAR",
                "source_record_id": 10,
                "event_date": date(2024, 3, 9),
                "pub_date": date(2024, 3, 9),
                "announced_at_utc": None,
                "pub_date_source": "official_calendar",
                "area_code": None, "term_id": None, "currency_id": None,
                "value": None, "yoy": None, "mom": None, "extra_json": None,
                "source": "jq_native", "data_version": "v1",
            },
        ),
        (
            "lend_rate_nonnull_utc",
            {
                "indicator_id": "interest_rate",
                "source_table": "macro.MAC_LEND_RATE",
                "source_record_id": 11,
                "event_date": date(2024, 3, 1),
                "pub_date": date(2024, 3, 1),
                "announced_at_utc": datetime(2024, 3, 1, 7, 0, 0, tzinfo=timezone.utc),
                "pub_date_source": "native_day",
                "area_code": "1", "term_id": "O/N", "currency_id": "CNY",
                "value": 1.8, "yoy": None, "mom": None, "extra_json": None,
                "source": "jq_native", "data_version": "v1",
            },
        ),
        (
            "quarantined_cpi_month",
            {
                "indicator_id": "cpi_month",
                "source_table": "macro.MAC_CPI_MONTH",
                "source_record_id": 12,
                "event_date": date(2024, 2, 29),
                "pub_date": date(2024, 3, 9),
                "announced_at_utc": datetime(2024, 3, 9, 1, 30, 0, tzinfo=timezone.utc),
                "pub_date_source": "official_calendar",
                "area_code": "CN", "term_id": None, "currency_id": None,
                "value": 100.7, "yoy": 0.7, "mom": 1.0, "extra_json": None,
                "source": "jq_native", "data_version": "v1",
            },
        ),
        (
            "sentinel_pub_date",
            {
                "indicator_id": "interest_rate",
                "source_table": "macro.MAC_LEND_RATE",
                "source_record_id": 13,
                "event_date": date(1989, 12, 31),
                "pub_date": date(1989, 12, 31),
                "announced_at_utc": None,
                "pub_date_source": "native_day",
                "area_code": "1", "term_id": "O/N", "currency_id": "CNY",
                "value": 1.8, "yoy": None, "mom": None, "extra_json": None,
                "source": "jq_native", "data_version": "v1",
            },
        ),
    ]
    for label, payload in bad_rows:
        bad_pq = tmp_path / f"{label}.parquet"
        pq.write_table(pa.Table.from_pylist([payload], schema=base_schema), str(bad_pq))
        bad_chunk = ChunkInput(label, bad_pq, compute_file_sha256(bad_pq), expected_rows=1)
        with duckdb.connect(":memory:") as conn:
            with pytest.raises((ValueError, duckdb.ConstraintException)):
                load_chunks(conn, mac.MACRO_DATASET, [bad_chunk])


# ---------------------------------------------------------------------------
# C6: I1 Prefix Invariance across truncation and future extreme perturbation
# ---------------------------------------------------------------------------
def test_c6_i1_prefix_invariance_truncation_and_future_perturbation() -> None:
    lend_base = pd.DataFrame([
        {"id": 1, "day": "2024-01-15", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "currency_name": "RMB", "interest_rate": 1.72},
        {"id": 2, "day": "2024-03-29", "market_id": 1, "term_id": "1W", "currency_id": "CNY", "currency_name": "RMB", "interest_rate": 1.95},
        {"id": 3, "day": "2024-04-15", "market_id": 1, "term_id": "O/N", "currency_id": "CNY", "currency_name": "RMB", "interest_rate": 1.81},
        {"id": 4, "day": "2024-06-28", "market_id": 1, "term_id": "1W", "currency_id": "CNY", "currency_name": "RMB", "interest_rate": 2.05},
    ])
    cal_base = pd.DataFrame([
        {"id": 11, "report_date": "2024-01-17 10:00:00", "content": "GDP Q4 Release"},
        {"id": 12, "report_date": "2024-03-31 09:30:00", "content": "PMI March Release"},
        {"id": 13, "report_date": "2024-04-16 10:00:00", "content": "GDP Q1 Release"},
        {"id": 14, "report_date": "2024-06-17 10:00:00", "content": "May Activity Release"},
    ])
    lend_perturbed = lend_base.copy()
    lend_perturbed.loc[lend_perturbed["day"] > "2024-03-31", "interest_rate"] = 1e9
    lend_perturbed = pd.concat(
        [lend_perturbed, pd.DataFrame([{"id": 99, "day": "2024-05-20", "market_id": 9, "term_id": "1Y", "currency_id": "USD", "currency_name": "EXTREME", "interest_rate": -9999.0}])],
        ignore_index=True,
    )
    cal_perturbed = cal_base.copy()
    cal_perturbed.loc[cal_perturbed["report_date"] > "2024-03-31 23:59:59", "content"] = "EXTREME_FUTURE_MUTATION"

    t_trunc, _ = mac.extract_chunk(
        {"dataset": mac.MACRO_DATASET, "start_date": "2024-01-01", "end_date": "2024-03-31"},
        backend=FakeMacroBackend({"MAC_LEND_RATE": lend_base, "MAC_STATS_REPORT_CALENDAR": cal_base}),
    )
    t_full, _ = mac.extract_chunk(
        {"dataset": mac.MACRO_DATASET, "start_date": "2024-01-01", "end_date": "2024-06-30"},
        backend=FakeMacroBackend({"MAC_LEND_RATE": lend_perturbed, "MAC_STATS_REPORT_CALENDAR": cal_perturbed}),
    )
    cutoff = date(2024, 3, 31)
    prefix_rows = [r for r in t_full.to_pylist() if r["pub_date"] <= cutoff]
    assert len(prefix_rows) == 4
    assert t_trunc.to_pylist() == prefix_rows


# ---------------------------------------------------------------------------
# C7: Standalone isolated PYTHONPATH execution, pyarrow 2.0.0 str path, jqdata/jqdata.apis compat
# ---------------------------------------------------------------------------
def test_c7_standalone_isolated_pythonpath_and_verify_local_chunk(tmp_path: Path) -> None:
    iso_dir = tmp_path / "isolated_remote"
    iso_dir.mkdir()
    script_copy = iso_dir / "jq_gapfill_tier4_macro.py"
    shutil.copy2(ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier4_macro.py", script_copy)

    (iso_dir / "jqdata.py").write_text(
        "import pandas as pd\n"
        "class _Col:\n"
        "    def __ge__(self, o): return ('ge', o)\n"
        "    def __le__(self, o): return ('le', o)\n"
        "    def __lt__(self, o): return ('lt', o)\n"
        "    def __gt__(self, o): return ('gt', o)\n"
        "    def asc(self): return self\n"
        "class _Model:\n"
        "    id = _Col()\n"
        "    day = _Col()\n"
        "    report_date = _Col()\n"
        "class _Query:\n"
        "    def __init__(self, m): self.m = m\n"
        "    def filter(self, *a): return self\n"
        "    def order_by(self, *a): return self\n"
        "    def limit(self, n): return self\n"
        "def query(m): return _Query(m)\n"
        "class _Macro:\n"
        "    MAC_STATS_REPORT_CALENDAR = _Model\n"
        "    @staticmethod\n"
        "    def run_query(q):\n"
        "        return pd.DataFrame([\n"
        "            {'id': 501, 'report_date': '2024-12-31 09:30:00', 'content': 'PMI'},\n"
        "            {'id': 502, 'report_date': '2024-05-01', 'content': 'Timeless'},\n"
        "        ])\n"
        "macro = _Macro()\n",
        encoding="utf-8",
    )

    cfg = {
        "dataset": mac.MACRO_DATASET,
        "chunk_id": "report_calendar_2024",
        "task_prefix": mac.TASK_PREFIX,
        "source_table": "macro.MAC_STATS_REPORT_CALENDAR",
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "source": "jq_native",
        "data_version": "cn_equity_20y_gapfill_v1",
        "page_size": 5000,
    }
    cfg_path = iso_dir / "ak_t4_mac_report_calendar_2024.config.json"
    cfg_path.write_text(json.dumps(cfg, sort_keys=True, separators=(",", ":")), encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(iso_dir)
    py36_bin = os.environ.get("JQ_PY36_PYTHON")
    if py36_bin:
        launcher = "\n".join([
            "import sys, pandas, pyarrow",
            "assert sys.version_info[:3] == (3, 6, 15), sys.version_info",
            "assert pandas.__version__ == '0.23.4', pandas.__version__",
            "assert pyarrow.__version__ == '2.0.0', pyarrow.__version__",
            "import jq_gapfill_tier4_macro as m",
            "code = m.main(['--config', sys.argv[1]])",
            "assert 'data_pipeline' not in sys.modules",
            "raise SystemExit(code)",
        ])
        cmd = [py36_bin, "-c", launcher, str(cfg_path)]
    else:
        launcher = (
            f"import sys; sys.path = [{str(iso_dir)!r}] + [p for p in sys.path if {str(ROOT)!r} not in p]; "
            f"import jq_gapfill_tier4_macro as m; assert 'data_pipeline' not in sys.modules; "
            f"raise SystemExit(m.main(['--config', sys.argv[1]]))"
        )
        cmd = [sys.executable, "-c", launcher, str(cfg_path)]
    proc = subprocess.run(
        cmd,
        cwd=iso_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["rows"] == 1 and payload["quarantined_rows"] == 1

    pq_path = iso_dir / "ak_t4_mac_report_calendar_2024.parquet"
    res_path = iso_dir / "ak_t4_mac_report_calendar_2024.result.json"
    exp_cols = tuple(c for c, _ in mac._MACRO_COLUMNS)
    sidecar, row_count = verify_local_chunk(pq_path, res_path, ChunkSpec("report_calendar_2024", cfg, exp_cols))
    assert row_count == 1 and sidecar["quarantined_rows"] == 1


@pytest.mark.parametrize("layout", ["split", "flat"])
def test_c7_live_backend_jqdata_and_apis_compat_and_pyarrow_str_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    class _Col:
        def __ge__(self, o: Any) -> tuple[str, Any]: return ("ge", o)
        def __le__(self, o: Any) -> tuple[str, Any]: return ("le", o)
        def __lt__(self, o: Any) -> tuple[str, Any]: return ("lt", o)
        def __gt__(self, o: Any) -> tuple[str, Any]: return ("gt", o)
        def asc(self) -> Any: return self

    class _Model:
        id = _Col()
        day = _Col()

    class _Query:
        def filter(self, *a: Any) -> "_Query": return self
        def order_by(self, *a: Any) -> "_Query": return self
        def limit(self, n: int) -> "_Query": return self

    class _MacroNs:
        MAC_LEND_RATE = _Model

        @staticmethod
        def run_query(q: Any) -> pd.DataFrame:
            return pd.DataFrame([{"id": 1, "day": "2024-02-01", "market_id": 1, "interest_rate": 1.9}])

    jq_mod = types.ModuleType("jqdata")
    if layout == "split":
        apis_mod = types.ModuleType("jqdata.apis")
        apis_mod.macro = _MacroNs()  # type: ignore[attr-defined]
        apis_mod.query = lambda m: _Query()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
    else:
        jq_mod.macro = _MacroNs()  # type: ignore[attr-defined]
        jq_mod.query = lambda m: _Query()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)

    seen_targets: list[Any] = []
    orig_write = pq.write_table

    def _spy(table: Any, where: Any, *args: Any, **kwargs: Any) -> Any:
        seen_targets.append(where)
        return orig_write(table, where, *args, **kwargs)

    monkeypatch.setattr(pq, "write_table", _spy)
    cfg_path = tmp_path / f"{layout}.config.json"
    cfg_path.write_text(
        json.dumps({
            "dataset": mac.MACRO_DATASET,
            "chunk_id": layout,
            "source_table": "macro.MAC_LEND_RATE",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }),
        encoding="utf-8",
    )
    sidecar = mac.run_remote_chunk(cfg_path, backend=None)
    assert sidecar["rows"] == 1
    assert seen_targets and all(isinstance(target, str) for target in seen_targets)
