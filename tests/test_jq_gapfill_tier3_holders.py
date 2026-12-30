"""Spec-First, I1 invariant, and end-to-end offline tests for Tier 3B corp holders & funds extractor (NERE-3662)."""
from __future__ import annotations

from datetime import date
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import pytest

from _jq_gapfill_isolation import run_isolated_extractor
from data_pipeline.extractors.jq_gapfill_tier3_holders import (
    TIER3_HOLDERS_TABLE_SPECS,
    build_tier3_holders_window_config,
    extract_chunk_rows,
    normalize_fund_holding_symbol,
    plan_tier3_holders_chunks,
    register_tier3_holders_specs,
    run_remote_extraction,
)
from data_pipeline.extractors.jq_transport import RemoteRunResult, TransportError
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, run_window, verify_local_chunk
from data_pipeline.loaders import cn_equity_gapfill_specs as specs_mod
from data_pipeline.loaders.cn_equity_gapfill_loader import ChunkInput, compute_file_sha256, load_chunks
from data_pipeline.loaders.cn_equity_gapfill_specs import TIER1_TABLE_SPECS, get_table_spec, list_table_specs

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR_PATH = ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier3_holders.py"


@pytest.fixture(autouse=True)
def _isolated_spec_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the global gapfill spec registry isolated across tests."""
    monkeypatch.setattr(specs_mod, "_REGISTRY", {spec.dataset: spec for spec in TIER1_TABLE_SPECS})


def _in_memory_fetcher(
    tables: dict[str, list[dict[str, Any]]],
    call_log: list[tuple[str, str, str, str, int, int]] | None = None,
):
    """Simulate JoinQuant ORM WHERE <date_col> BETWEEN :start AND :end AND id > :last_id ORDER BY id ASC LIMIT :page_size."""

    def _fetch(table_name: str, date_col: str, start_date: str, end_date: str, last_id: int, page_size: int) -> pd.DataFrame:
        if call_log is not None:
            call_log.append((table_name, date_col, start_date, end_date, last_id, page_size))
        rows = tables.get(table_name, [])
        matched = []
        for row in rows:
            dt = row.get(date_col)
            in_range = True if dt is None else (start_date <= str(dt)[:10] <= end_date)
            if in_range and int(row["id"]) > last_id:
                matched.append(row)
        matched.sort(key=lambda r: int(r["id"]))
        return pd.DataFrame(matched[:page_size])

    return _fetch


# ---------------------------------------------------------------------------
# Contract Alignment: 5 Tier 3B corp.* specs registration & exact DDL match
# ---------------------------------------------------------------------------
def test_tier3_holders_specs_registration_and_contract_alignment() -> None:
    assert len(TIER3_HOLDERS_TABLE_SPECS) == 5
    registered = register_tier3_holders_specs()
    assert registered == TIER3_HOLDERS_TABLE_SPECS
    # Second registration must be strictly idempotent.
    assert register_tier3_holders_specs() == TIER3_HOLDERS_TABLE_SPECS

    expected = {
        "corp.shareholder_count_events": (
            ("instrument_id", "source_record_id", "pub_date"),
            ("pub_date", "instrument_id"),
            "pub_date",
        ),
        "corp.shareholder_top10_events": (
            ("instrument_id", "source_record_id", "pub_date", "holder_scope", "holder_rank"),
            ("pub_date", "instrument_id", "holder_scope"),
            "pub_date",
        ),
        "corp.shareholder_change_events": (
            ("instrument_id", "source_record_id", "pub_date"),
            ("pub_date", "instrument_id"),
            "pub_date",
        ),
        "corp.fund_holding_events": (
            ("fund_code", "instrument_id", "report_end_date", "pub_date", "report_type_id", "source_record_id"),
            ("pub_date", "instrument_id", "fund_code"),
            "pub_date",
        ),
        "corp.fund_share_1d": (
            ("fund_code", "trade_date"),
            ("trade_date", "fund_code"),
            "trade_date",
        ),
    }
    all_specs = list_table_specs()
    for ds, (pk, sort_keys, pit_col) in expected.items():
        spec = get_table_spec(ds)
        assert ds in all_specs
        assert spec.schema == "corp"
        assert spec.qualified_name == ds
        assert spec.primary_key == pk
        assert spec.sort_keys == sort_keys
        assert spec.pit_clock_column == pit_col
        assert {"source", "data_version"} <= set(spec.effective_not_null_columns)


# ---------------------------------------------------------------------------
# Spec-First #1: Non-monotonic ID strictly resets last_id=0 per window
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dataset", "jq_table", "row_2006", "row_2007", "extra_cfg"),
    [
        (
            "corp.shareholder_count_events",
            "STK_HOLDER_NUM",
            {"id": 9000, "code": "000001.XSHE", "pub_date": "2006-08-15", "end_date": "2006-06-30", "share_holders": 120000.0},
            {"id": 100, "code": "000001.XSHE", "pub_date": "2007-04-20", "end_date": "2007-03-31", "share_holders": 135000.0},
            {},
        ),
        (
            "corp.shareholder_top10_events",
            "STK_SHAREHOLDER_FLOATING_TOP10",
            {"id": 9000, "code": "600519.XSHG", "pub_date": "2006-10-25", "shareholder_rank": 1, "shareholder_name": "HolderA"},
            {"id": 100, "code": "600519.XSHG", "pub_date": "2007-04-28", "shareholder_rank": 1, "shareholder_name": "HolderB"},
            {"holder_scope": "floating"},
        ),
        (
            "corp.fund_holding_events",
            "FUND_PORTFOLIO_STOCK",
            {"id": 9000, "code": "000001.OF", "symbol": "600519", "period_end": "2006-09-30", "pub_date": "2006-10-25", "report_type_id": 403003, "rank": 1},
            {"id": 100, "code": "000001.OF", "symbol": "000001", "period_end": "2007-03-31", "pub_date": "2007-04-20", "report_type_id": 403001, "rank": 1},
            {},
        ),
    ],
)
def test_ce1_non_monotonic_id_resets_cursor_per_window(
    dataset: str,
    jq_table: str,
    row_2006: dict[str, Any],
    row_2007: dict[str, Any],
    extra_cfg: dict[str, Any],
) -> None:
    calls: list[tuple[str, str, str, str, int, int]] = []
    fetcher = _in_memory_fetcher({jq_table: [row_2006, row_2007]}, call_log=calls)

    t1, s1 = extract_chunk_rows(
        {"dataset": dataset, "start_date": "2006-01-01", "end_date": "2006-12-31", "page_size": 5000, **extra_cfg},
        fetch_page=fetcher,
    )
    t2, s2 = extract_chunk_rows(
        {"dataset": dataset, "start_date": "2007-01-01", "end_date": "2007-12-31", "page_size": 5000, **extra_cfg},
        fetch_page=fetcher,
    )

    assert s1["rows"] == 1 and t1.to_pydict()["source_record_id"] == [9000]
    assert s2["rows"] == 1 and t2.to_pydict()["source_record_id"] == [100]
    # Both windows MUST begin with last_id == 0 (never carry 9000 into 2007).
    assert calls[0][4] == 0
    assert calls[1][4] == 0


def test_ce1_multipage_exact_multiple_and_stuck_cursor_fail_closed() -> None:
    rows = [
        {"id": 10, "code": "000001.XSHE", "pub_date": "2024-03-01", "share_holders": 100.0},
        {"id": 20, "code": "000001.XSHE", "pub_date": "2024-03-02", "share_holders": 200.0},
        {"id": 30, "code": "000001.XSHE", "pub_date": "2024-03-03", "share_holders": 300.0},
        {"id": 40, "code": "000001.XSHE", "pub_date": "2024-03-04", "share_holders": 400.0},
    ]
    calls: list[tuple[str, str, str, str, int, int]] = []
    tbl, stats = extract_chunk_rows(
        {"dataset": "corp.shareholder_count_events", "start_date": "2024-01-01", "end_date": "2024-12-31", "page_size": 2},
        fetch_page=_in_memory_fetcher({"STK_HOLDER_NUM": rows}, call_log=calls),
    )
    assert stats["rows"] == 4
    assert stats["api_calls"] == 3  # 2 + 2 + 0 terminal page
    assert [c[4] for c in calls] == [0, 20, 40]
    assert tbl.to_pydict()["source_record_id"] == [10, 20, 30, 40]

    def _stuck_fetch(*_args: Any) -> pd.DataFrame:
        return pd.DataFrame([{"id": 10, "code": "000001.XSHE", "pub_date": "2024-03-01"}])

    with pytest.raises(RuntimeError, match="Cursor did not advance"):
        extract_chunk_rows(
            {"dataset": "corp.shareholder_count_events", "start_date": "2024-01-01", "end_date": "2024-12-31", "page_size": 1},
            fetch_page=_stuck_fetch,
        )


# ---------------------------------------------------------------------------
# Spec-First #2: I1 null/sentinel pub_date quarantine (never backfill end_date)
# ---------------------------------------------------------------------------
def test_ce2_i1_null_and_sentinel_pub_date_quarantined_never_backfilled() -> None:
    raw = [
        {"id": 1, "code": "000001.XSHE", "pub_date": "2008-04-15", "end_date": "2008-03-31", "share_holders": 50000.0},
        {"id": 2, "code": "000002.XSHE", "pub_date": None, "end_date": "2008-03-31", "share_holders": 30000.0},
        {"id": 3, "code": "600000.XSHG", "pub_date": pd.NaT, "end_date": "2008-03-31", "share_holders": 40000.0},
        {"id": 4, "code": "600519.XSHG", "pub_date": "1900-01-01", "end_date": "2008-03-31", "share_holders": 20000.0},
    ]

    def _raw_fetch(_table: str, _dc: str, _s: str, _e: str, last_id: int, page_size: int) -> pd.DataFrame:
        return pd.DataFrame([r for r in raw if r["id"] > last_id][:page_size])

    tbl, stats = extract_chunk_rows(
        {"dataset": "corp.shareholder_count_events", "start_date": "2008-01-01", "end_date": "2008-12-31"},
        fetch_page=_raw_fetch,
    )
    assert stats["api_raw_rows"] == 4
    assert stats["rows"] == 1
    assert stats["quarantined_rows"] == 3
    assert stats["quarantine_reasons"] == {"missing_pub_date": 2, "sentinel_pub_date": 1}
    d = tbl.to_pydict()
    assert d["instrument_id"] == ["000001.XSHE"]
    assert d["pub_date"] == [date(2008, 4, 15)]
    assert date(2008, 3, 31) not in d["pub_date"]


def test_ce2_default_query_counts_missing_pub_date_and_cross_window_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 1 R1 P1-1: default ORM query quarantines pub_date IS NULL via end_date deterministically once across windows."""
    rows = pd.DataFrame({
        "id": [1, 2, 3],
        "code": ["600001.XSHG"] * 3,
        "pub_date": ["2008-04-15", None, None],
        "end_date": ["2008-03-31", "2008-03-31", "2009-03-31"],
    })

    class Id:
        def __gt__(self, value: int):
            return rows.id > value
        def asc(self) -> str:
            return "id"

    class Query:
        def filter(self, *masks):
            self.selection = rows.loc[pd.concat(masks, axis=1).all(axis=1)]
            return self
        def order_by(self, _):
            return self
        def limit(self, size: int):
            return self.selection.iloc[:size]

    class DateColumn(pd.Series):
        def is_(self, value):
            return self.isna() if value is None else self.eq(value)

    model = SimpleNamespace(id=Id(), pub_date=DateColumn(rows.pub_date), end_date=rows.end_date)
    finance = SimpleNamespace(STK_HOLDER_NUM=model, run_query=lambda q: q)
    monkeypatch.setitem(sys.modules, "jqdata", SimpleNamespace(finance=finance, query=lambda _: Query()))

    t_2007, s_2007 = extract_chunk_rows(
        {"dataset": "corp.shareholder_count_events", "start_date": "2007-01-01", "end_date": "2007-12-31"}
    )
    t_2008, s_2008 = extract_chunk_rows(
        {"dataset": "corp.shareholder_count_events", "start_date": "2008-01-01", "end_date": "2008-12-31"}
    )
    t_2009, s_2009 = extract_chunk_rows(
        {"dataset": "corp.shareholder_count_events", "start_date": "2009-01-01", "end_date": "2009-12-31", "page_size": 1}
    )

    assert t_2007.num_rows == 0 and s_2007["quarantined_rows"] == 0
    assert t_2008["source_record_id"].to_pylist() == [1]
    assert t_2008["pub_date"].to_pylist() == [date(2008, 4, 15)]
    assert s_2008["quarantined_rows"] == 1
    assert s_2008["quarantine_reasons"]["missing_pub_date"] == 1
    assert t_2009.num_rows == 0
    assert s_2009["quarantined_rows"] == 1
    assert s_2009["quarantine_reasons"]["missing_pub_date"] == 1
    # Sum across all contiguous windows counts each NULL pub_date row strictly once (ids 2 and 3).
    assert s_2007["quarantined_rows"] + s_2008["quarantined_rows"] + s_2009["quarantined_rows"] == 2


def test_i1_prefix_invariance_under_future_truncation_and_perturbation() -> None:
    """I1 Prefix Invariance: truncating or mutating future rows (pub_date > T1) leaves all pub_date <= T1 outputs identical."""
    cutoff = date(2024, 6, 30)
    prefix_rows = [
        {"id": 11, "code": "000001.XSHE", "pub_date": "2024-04-10", "end_date": "2024-03-31", "share_holders": 100.0},
        {"id": 12, "code": "600519.XSHG", "pub_date": "2024-06-28", "end_date": "2024-06-20", "share_holders": 200.0},
    ]
    future_a = [{"id": 13, "code": "000001.XSHE", "pub_date": "2024-08-15", "end_date": "2024-06-30", "share_holders": 300.0}]
    future_b = [
        {"id": 13, "code": "000001.XSHE", "pub_date": "2024-08-15", "end_date": "2024-06-30", "share_holders": 9e9},
        {"id": 14, "code": "600519.XSHG", "pub_date": None, "end_date": "2024-09-30", "share_holders": float("nan")},
    ]
    cfg = {"dataset": "corp.shareholder_count_events", "start_date": "2024-01-01", "end_date": "2024-12-31"}
    t_trunc, _ = extract_chunk_rows(
        {"dataset": "corp.shareholder_count_events", "start_date": "2024-01-01", "end_date": cutoff.isoformat()},
        fetch_page=_in_memory_fetcher({"STK_HOLDER_NUM": prefix_rows}),
    )
    t_a, _ = extract_chunk_rows(cfg, fetch_page=_in_memory_fetcher({"STK_HOLDER_NUM": prefix_rows + future_a}))
    t_b, _ = extract_chunk_rows(cfg, fetch_page=_in_memory_fetcher({"STK_HOLDER_NUM": prefix_rows + future_b}))

    df_trunc = t_trunc.to_pandas()
    df_a = t_a.to_pandas().loc[lambda d: d["pub_date"] <= cutoff].reset_index(drop=True)
    df_b = t_b.to_pandas().loc[lambda d: d["pub_date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(df_trunc, df_a)
    pd.testing.assert_frame_equal(df_trunc, df_b)


# ---------------------------------------------------------------------------
# Spec-First #3: Top10 total & floating dual-scope coexistence without PK clash
# ---------------------------------------------------------------------------
def test_ce3_top10_dual_scope_coexists_without_pk_collision(tmp_path: Path) -> None:
    register_tier3_holders_specs()
    # Deliberately identical (instrument_id, source_record_id, pub_date, holder_rank) across the two JQ tables.
    tables = {
        "STK_SHAREHOLDER_TOP10": [
            {
                "id": 500, "code": "600519.XSHG", "pub_date": "2024-04-03", "end_date": "2023-12-31",
                "shareholder_rank": 1, "change_reason_id": 301001.0, "shareholder_name": "Kweichow Group",
                "shareholder_class_id": 307001, "share_number": 678291955.0, "share_ratio": 54.0,
                "sharesnature": "A", "share_pledge": 0.0, "share_freeze": 0.0,
            },
        ],
        "STK_SHAREHOLDER_FLOATING_TOP10": [
            {
                "id": 500, "code": "600519.XSHG", "pub_date": "2024-04-03", "end_date": "2023-12-31",
                "shareholder_rank": 1, "shareholder_name": "Kweichow Group",
                "shareholder_class_id": 307001, "share_number": 678291955.0, "share_ratio": 54.0,
            },
        ],
    }
    fetcher = _in_memory_fetcher(tables)
    chunks = plan_tier3_holders_chunks("corp.shareholder_top10_events", start_date="2024-01-01", end_date="2024-12-31")
    assert [c.chunk_id for c in chunks] == ["20240101_20241231_total", "20240101_20241231_floating"]

    inputs: list[ChunkInput] = []
    for ch in chunks:
        cfg_p = tmp_path / f"{ch.chunk_id}.config.json"
        cfg_p.write_bytes(ch.canonical_config_bytes())
        sc = run_remote_extraction(cfg_p, fetch_page=fetcher)
        pq_p, res_p = tmp_path / f"{ch.chunk_id}.parquet", tmp_path / f"{ch.chunk_id}.result.json"
        verify_local_chunk(pq_p, res_p, ch)
        inputs.append(ChunkInput(ch.chunk_id, pq_p, sc["sha256"], sc["rows"]))

    with duckdb.connect(str(tmp_path / "top10.duckdb")) as conn:
        rep = load_chunks(conn, "corp.shareholder_top10_events", inputs)
        assert rep.inserted_rows == 2 and rep.total_rows == 2
        rows = conn.execute(
            "SELECT instrument_id, source_record_id, holder_scope, holder_rank, change_reason_id "
            "FROM corp.shareholder_top10_events ORDER BY pub_date, instrument_id, holder_scope"
        ).fetchall()
        assert rows == [
            ("600519.XSHG", 500, "floating", 1, None),
            ("600519.XSHG", 500, "total", 1, "301001"),
        ]

    # Single combined chunk containing both scopes MUST sort by (pub_date, instrument_id, holder_scope).
    combined_tbl, combined_stats = extract_chunk_rows(
        {"dataset": "corp.shareholder_top10_events", "start_date": "2024-01-01", "end_date": "2024-12-31"},
        fetch_page=fetcher,
    )
    assert combined_stats["rows"] == 2
    assert combined_tbl.to_pydict()["holder_scope"] == ["floating", "total"]


# ---------------------------------------------------------------------------
# Spec-First #4: Fund holding symbol normalization (prefix rules & master priority)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw_symbol", "expected_inst", "expected_raw", "expected_is_a"),
    [
        ("600519", "600519.XSHG", "600519", True),
        ("000001", "000001.XSHE", "000001", True),
        ("300750", "300750.XSHE", "300750", True),
        ("430047", "430047.XBEJ", "430047", True),
        ("830799", "830799.XBEJ", "830799", True),
        ("920001", "920001.XBEJ", "920001", True),
        ("600519.XSHG", "600519.XSHG", "600519.XSHG", True),
        ("000001.xshe", "000001.XSHE", "000001.xshe", True),
        ("00700", "00700", "00700", False),
        ("110059", "110059", "110059", False),
        ("AAPL", "AAPL", "AAPL", False),
    ],
)
def test_ce4_fund_holding_symbol_rule_normalization(
    raw_symbol: str, expected_inst: str, expected_raw: str, expected_is_a: bool
) -> None:
    assert normalize_fund_holding_symbol(raw_symbol) == (expected_inst, expected_raw, expected_is_a)


def test_ce4_fund_holding_extraction_and_security_master_codes_priority() -> None:
    raw = [
        {"id": 1, "code": "000001.OF", "symbol": "600519", "period_end": "2024-06-30", "pub_date": "2024-07-19", "report_type_id": 403002, "rank": 1, "shares": 100.0},
        {"id": 2, "code": "000001.OF", "symbol": "000001", "period_end": "2024-06-30", "pub_date": "2024-07-19", "report_type_id": 403002, "rank": 2, "shares": 200.0},
        {"id": 3, "code": "000001.OF", "symbol": "300750", "period_end": "2024-06-30", "pub_date": "2024-07-19", "report_type_id": 403002, "rank": 3, "shares": 300.0},
        {"id": 4, "code": "000001.OF", "symbol": "830799", "period_end": "2024-06-30", "pub_date": "2024-07-19", "report_type_id": 403002, "rank": 4, "shares": 400.0},
        {"id": 5, "code": "000001.OF", "symbol": "920001", "period_end": "2024-06-30", "pub_date": "2024-07-19", "report_type_id": 403002, "rank": 5, "shares": 500.0},
        {"id": 6, "code": "000001.OF", "symbol": "00700", "period_end": "2024-06-30", "pub_date": "2024-07-19", "report_type_id": 403002, "rank": 6, "shares": 600.0},
        {"id": 7, "code": "000001.OF", "symbol": "019666", "period_end": "2024-06-30", "pub_date": "2024-07-19", "report_type_id": 403002, "rank": 7, "shares": 700.0},
    ]
    fetcher = _in_memory_fetcher({"FUND_PORTFOLIO_STOCK": raw})

    # Rule-based mode (no security_master_codes)
    tbl_rule, stats_rule = extract_chunk_rows(
        {"dataset": "corp.fund_holding_events", "start_date": "2024-07-01", "end_date": "2024-09-30"},
        fetch_page=fetcher,
    )
    assert stats_rule["rows"] == 7 and stats_rule["quarantined_rows"] == 0
    by_raw = {r["raw_symbol"]: (r["instrument_id"], r["is_a_share"]) for r in tbl_rule.to_pylist()}
    assert by_raw["600519"] == ("600519.XSHG", True)
    assert by_raw["000001"] == ("000001.XSHE", True)
    assert by_raw["300750"] == ("300750.XSHE", True)
    assert by_raw["830799"] == ("830799.XBEJ", True)
    assert by_raw["920001"] == ("920001.XBEJ", True)
    assert by_raw["00700"] == ("00700", False)

    # Authoritative security_master_codes mode prevents 6-digit treasury bond 019666 from being misclassified as A-share.
    tbl_master, _ = extract_chunk_rows(
        {
            "dataset": "corp.fund_holding_events",
            "start_date": "2024-07-01",
            "end_date": "2024-09-30",
            "security_master_codes": ["600519.XSHG", "000001.XSHE", "300750.XSHE", "830799.XBEJ", "920001.XBEJ"],
        },
        fetch_page=fetcher,
    )
    by_raw_m = {r["raw_symbol"]: (r["instrument_id"], r["is_a_share"]) for r in tbl_master.to_pylist()}
    assert by_raw_m["600519"] == ("600519.XSHG", True)
    assert by_raw_m["019666"] == ("019666", False)
    assert by_raw_m["00700"] == ("00700", False)


# ---------------------------------------------------------------------------
# Spec-First #5: All 5 corp.* tables idempotent DuckDB ingestion (2nd load == 0)
# ---------------------------------------------------------------------------
def test_ce5_all_five_corp_tables_idempotent_duckdb_load(tmp_path: Path) -> None:
    register_tier3_holders_specs()
    fixture_tables = {
        "STK_HOLDER_NUM": [
            {"id": 2, "code": "600519.XSHG", "pub_date": "2024-04-20", "end_date": "2024-03-31", "share_holders": 160000.0, "a_share_holders": 160000.0},
            {"id": 1, "code": "000001.XSHE", "pub_date": "2024-04-10", "end_date": "2024-03-31", "share_holders": 500000.0, "a_share_holders": 500000.0},
        ],
        "STK_SHAREHOLDER_TOP10": [
            {"id": 10, "code": "000001.XSHE", "pub_date": "2024-04-10", "end_date": "2024-03-31", "shareholder_rank": 1, "shareholder_name": "PingAn", "share_number": 9600000000.0, "share_ratio": 49.56},
        ],
        "STK_SHAREHOLDER_FLOATING_TOP10": [
            {"id": 10, "code": "000001.XSHE", "pub_date": "2024-04-10", "end_date": "2024-03-31", "shareholder_rank": 1, "shareholder_name": "PingAn", "share_number": 9600000000.0, "share_ratio": 49.56},
        ],
        "STK_SHAREHOLDERS_SHARE_CHANGE": [
            {"id": 21, "code": "300750.XSHE", "pub_date": "2024-05-08", "end_date": "2024-05-07", "type": 1, "shareholder_name": "HolderX", "change_number": 100000.0, "change_ratio": 0.05, "price_ceiling": 210.0, "after_change_ratio": 5.12},
        ],
        "FUND_PORTFOLIO_STOCK": [
            {"id": 31, "code": "110011.OF", "symbol": "600519", "period_end": "2024-03-31", "pub_date": "2024-04-22", "report_type_id": 403001, "report_type": "Q1", "rank": 1, "shares": 500000.0, "market_cap": 850000000.0, "proportion": 9.8},
            {"id": 32, "code": "110011.OF", "symbol": "00700", "period_end": "2024-03-31", "pub_date": "2024-04-22", "report_type_id": 403001, "report_type": "Q1", "rank": 2, "shares": 300000.0, "market_cap": 100000000.0, "proportion": 4.2},
        ],
        "FUND_SHARE_DAILY": [
            {"id": 42, "code": "510300.XSHG", "date": "2024-04-11", "name": "CSI300ETF", "exchange_code": "XSHG", "shares": 40000000000.0},
            {"id": 41, "code": "159919.XSHE", "date": "2024-04-10", "name": "CSI300ETF_SZ", "exchange_code": "XSHE", "shares": 25000000000.0},
        ],
    }
    fetcher = _in_memory_fetcher(fixture_tables)
    expected_counts = {
        "corp.shareholder_count_events": 2,
        "corp.shareholder_top10_events": 2,
        "corp.shareholder_change_events": 1,
        "corp.fund_holding_events": 2,
        "corp.fund_share_1d": 2,
    }
    with duckdb.connect(str(tmp_path / "corp_5tables.duckdb")) as conn:
        for ds, exp_rows in expected_counts.items():
            planned = plan_tier3_holders_chunks(ds, start_date="2024-04-01", end_date="2024-06-30")
            chunk_inputs: list[ChunkInput] = []
            for ch in planned:
                cfg_path = tmp_path / ds.replace(".", "_") / f"{ch.chunk_id}.config.json"
                cfg_path.parent.mkdir(parents=True, exist_ok=True)
                cfg_path.write_bytes(ch.canonical_config_bytes())
                sc = run_remote_extraction(cfg_path, fetch_page=fetcher)
                pq_path = cfg_path.with_name(f"{ch.chunk_id}.parquet")
                res_path = cfg_path.with_name(f"{ch.chunk_id}.result.json")
                verify_local_chunk(pq_path, res_path, ch)
                chunk_inputs.append(ChunkInput(ch.chunk_id, pq_path, compute_file_sha256(pq_path), sc["rows"]))

            r1 = load_chunks(conn, ds, chunk_inputs)
            assert r1.inserted_rows == exp_rows
            assert r1.total_rows == exp_rows
            assert r1.loaded_chunks == len(chunk_inputs)

            r2 = load_chunks(conn, ds, chunk_inputs)
            assert r2.inserted_rows == 0
            assert r2.loaded_chunks == 0
            assert r2.skipped_chunks == len(chunk_inputs)
            assert r2.total_rows == exp_rows

        # Verify Zone-Map physical sort order on corp.fund_share_1d (trade_date, fund_code).
        fs_rows = conn.execute("SELECT fund_code, trade_date FROM corp.fund_share_1d").fetchall()
        assert fs_rows == [("159919.XSHE", date(2024, 4, 10)), ("510300.XSHG", date(2024, 4, 11))]


# ---------------------------------------------------------------------------
# Spec-First #6: Self-contained remote CLI execution under isolated PYTHONPATH
# ---------------------------------------------------------------------------
def test_ce6_isolated_pythonpath_remote_cli_passes_verify_local_chunk(tmp_path: Path) -> None:
    iso_dir = tmp_path / "isolated_remote"
    iso_dir.mkdir(parents=True, exist_ok=True)
    copied_script = iso_dir / "jq_gapfill_tier3_holders.py"
    shutil.copy2(EXTRACTOR_PATH, copied_script)

    # Minimal standalone jqdata stub proving zero repo-internal imports are needed.
    (iso_dir / "jqdata.py").write_text(
        """
import pandas as pd

class _Col:
    def __init__(self, name): self.name = name
    def __ge__(self, v): return ("ge", self.name, v)
    def __le__(self, v): return ("le", self.name, v)
    def __gt__(self, v): return ("gt", self.name, v)
    def is_(self, v): return ("is", self.name, v)
    def asc(self): return ("asc", self.name)

class _Model:
    def __init__(self, table): self._table = table
    def __getattr__(self, name): return _Col(name)

class _Query:
    def __init__(self, model):
        self.table = model._table
        self.preds = []
        self.lim = 5000
    def filter(self, *preds):
        self.preds.extend(preds)
        return self
    def order_by(self, *_args): return self
    def limit(self, n):
        self.lim = n
        return self

def query(model): return _Query(model)

class _Finance:
    FUND_PORTFOLIO_STOCK = _Model("FUND_PORTFOLIO_STOCK")
    _ROWS = [
        {"id": 101, "code": "000001.OF", "symbol": "600519", "period_end": "2024-06-30", "pub_date": "2024-07-20", "report_type_id": 403002, "rank": 1, "shares": 100.0},
        {"id": 102, "code": "000001.OF", "symbol": "00700", "period_end": "2024-06-30", "pub_date": "2024-07-20", "report_type_id": 403002, "rank": 2, "shares": 200.0},
        {"id": 103, "code": "000001.OF", "symbol": "000001", "period_end": "2024-07-31", "pub_date": None, "report_type_id": 403002, "rank": 3, "shares": 50.0},
    ]
    def run_query(self, q):
        def _ok(r):
            for op, col, val in q.preds:
                rv = r.get(col)
                if op == "gt" and not (rv is not None and int(rv) > int(val)): return False
                if op == "ge" and not (rv is not None and str(rv) >= str(val)): return False
                if op == "le" and not (rv is not None and str(rv) <= str(val)): return False
                if op == "is" and ((val is None and rv is not None) or (val is not None and rv != val)): return False
            return True
        matched = [r for r in self._ROWS if _ok(r)]
        return pd.DataFrame(matched[:q.lim])

finance = _Finance()
""",
        encoding="utf-8",
    )

    chunk = plan_tier3_holders_chunks("corp.fund_holding_events", start_date="2024-07-01", end_date="2024-09-30")[0]
    cfg_path = iso_dir / f"ak_t3_fund_hld_{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())

    proc = run_isolated_extractor(
        copied_script,
        ["--config", str(cfg_path)],
        cwd=iso_dir,
        repo_root=ROOT,
        extra_sys_paths=[iso_dir],
    )
    assert proc.returncode == 0, f"isolated remote run failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["rows"] == 2 and payload["quarantined_rows"] == 1
    assert payload["quarantine_reasons"] == {"missing_pub_date": 1}

    pq_path = iso_dir / f"ak_t3_fund_hld_{chunk.chunk_id}.parquet"
    res_path = iso_dir / f"ak_t3_fund_hld_{chunk.chunk_id}.result.json"
    sidecar, row_count = verify_local_chunk(pq_path, res_path, chunk)
    assert row_count == 2 and sidecar["chunk_id"] == chunk.chunk_id
    tbl = pq.read_table(pq_path).to_pylist()
    assert {(r["raw_symbol"], r["instrument_id"], r["is_a_share"]) for r in tbl} == {
        ("600519", "600519.XSHG", True),
        ("00700", "00700", False),
    }


def test_ce6_standalone_cli_python38_runtime_safety(tmp_path: Path) -> None:
    """Gate 1 R1 P1-2: standalone CLI must not evaluate PEP 585 collections.abc subscripts at module import (Py3.8)."""
    source = EXTRACTOR_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(EXTRACTOR_PATH))
    # Ensure collections.abc is not imported and subscripted at runtime (PEP 585 fails on Python 3.8).
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "collections.abc":
            raise AssertionError("Use typing.* instead of collections.abc.* for Python 3.8 runtime alias compatibility")
        if isinstance(node, ast.Attribute) and node.attr in {"removesuffix", "removeprefix", "file_digest"}:
            raise AssertionError(f"Avoid Python 3.9+/3.11+ attribute {node.attr!r} in standalone remote extractor")

    run_dir = tmp_path / "py38_cli_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    script = run_dir / EXTRACTOR_PATH.name
    shutil.copyfile(EXTRACTOR_PATH, script)
    py_exe = shutil.which("python3.8") or sys.executable
    completed = run_isolated_extractor(
        script,
        ["--help"],
        cwd=run_dir,
        repo_root=ROOT,
        extra_sys_paths=[],
        python_executable=py_exe,
        extra_python_args=("-I",),
    )
    assert completed.returncode == 0, f"stderr={completed.stderr}\nstdout={completed.stdout}"
    assert "--config" in completed.stdout


def test_ce6_help_isolates_site_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3749 R1 P1-1: standalone CLI --help test must block repo packages installed in site-packages."""
    import venv

    builder = venv.EnvBuilder(with_pip=False)
    env_dir = tmp_path / "venv"
    builder.create(env_dir)
    executable = builder.ensure_directories(env_dir).env_exe
    site_packages = Path(
        subprocess.check_output(
            [executable, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    (site_packages / "data_pipeline.py").touch()
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from importlib.util import find_spec\n"
        "assert find_spec('data_pipeline') is None\n"
        "print('--config')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "EXTRACTOR_PATH", probe)
    monkeypatch.setattr(shutil, "which", lambda _: executable)
    test_ce6_standalone_cli_python38_runtime_safety(tmp_path)


# ---------------------------------------------------------------------------
# End-to-End Orchestrator Wiring & Planning Validation
# ---------------------------------------------------------------------------
def test_window_config_and_orchestrator_end_to_end(tmp_path: Path) -> None:
    cfg = build_tier3_holders_window_config(
        "corp.shareholder_change_events",
        work_dir=tmp_path / "work",
        start_date="2023-01-01",
        end_date="2025-12-31",
    )
    assert [c.chunk_id for c in cfg.chunks] == ["20230101_20241231", "20250101_20251231"]

    rows = [
        {"id": 500, "code": "000001.XSHE", "pub_date": "2024-03-10", "type": 1, "shareholder_name": "A"},
        {"id": 10, "code": "600519.XSHG", "pub_date": "2025-02-10", "type": 2, "shareholder_name": "B"},
    ]
    fetcher = _in_memory_fetcher({"STK_SHAREHOLDERS_SHARE_CHANGE": rows})
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir(parents=True, exist_ok=True)

    class _LocalFakeTransport:
        def list_remote(self) -> list[str]:
            return sorted(p.name for p in remote_dir.iterdir() if p.is_file())
        def upload_bytes(self, remote_name: str, data: bytes) -> None:
            (remote_dir / remote_name).write_bytes(data)
        def run_extractor(self, _ext: str, remote_config: str, *, notebook_name: str | None = None) -> RemoteRunResult:
            run_remote_extraction(remote_dir / remote_config, fetch_page=fetcher)
            return RemoteRunResult(ok=True, http_status=200)
        def download_file(self, remote_name: str, dest: Path) -> None:
            src = remote_dir / remote_name
            if not src.is_file():
                raise TransportError(f"missing {remote_name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        def delete_remote(self, remote_name: str) -> None:
            (remote_dir / remote_name).unlink()

    res = run_window(cfg, _LocalFakeTransport())
    assert res.ok is True
    assert res.completed_chunks == ["20230101_20241231", "20250101_20251231"]
    assert res.remote_residuals == []


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"dataset": "corp.unknown_table"}, KeyError),
        ({"dataset": "corp.fund_share_1d", "start_date": "2025-01-01", "end_date": "2024-01-01"}, ValueError),
        ({"dataset": "corp.fund_share_1d", "page_size": 5001}, ValueError),
        ({"dataset": "corp.fund_share_1d", "page_size": True}, ValueError),
        ({"dataset": "corp.shareholder_top10_events", "holder_scopes": ("bad",)}, ValueError),
        ({"dataset": "corp.shareholder_top10_events", "holder_scopes": ("total", "total")}, ValueError),
    ],
)
def test_planner_rejects_invalid_inputs_fail_closed(kwargs: dict[str, Any], exc_type: type[Exception]) -> None:
    with pytest.raises(exc_type):
        plan_tier3_holders_chunks(**kwargs)


def test_nere3697_c1_streaming_parquet_writer_multipage_and_empty_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3697 C1: run_remote_extraction streams page-by-page via pq.ParquetWriter(str), handles 0-row windows."""
    seen_targets: list[Any] = []
    batch_sizes: list[int] = []
    closed_count = 0
    orig_writer_cls = pq.ParquetWriter

    class _SpyParquetWriter:
        def __init__(self, where: Any, schema: Any, *args: Any, **kwargs: Any) -> None:
            seen_targets.append(where)
            self._inner = orig_writer_cls(where, schema, *args, **kwargs)

        def write_table(self, table: Any, *args: Any, **kwargs: Any) -> Any:
            batch_sizes.append(int(table.num_rows))
            return self._inner.write_table(table, *args, **kwargs)

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1
            self._inner.close()

    monkeypatch.setattr(pq, "ParquetWriter", _SpyParquetWriter)

    # 5 raw rows with page_size=2 (includes 1 NULL pub_date quarantined row -> 4 valid rows across 3 pages).
    rows = [
        {"id": 10, "code": "000001.OF", "symbol": "600519", "period_end": "2024-03-31", "pub_date": "2024-04-20", "report_type_id": 403001, "rank": 1, "shares": 100.0},
        {"id": 20, "code": "000001.OF", "symbol": "000001", "period_end": "2024-03-31", "pub_date": "2024-04-21", "report_type_id": 403001, "rank": 2, "shares": 200.0},
        {"id": 30, "code": "000001.OF", "symbol": "300750", "period_end": "2024-03-31", "pub_date": None, "report_type_id": 403001, "rank": 3, "shares": 300.0},
        {"id": 40, "code": "000001.OF", "symbol": "00700", "period_end": "2024-03-31", "pub_date": "2024-04-22", "report_type_id": 403001, "rank": 4, "shares": 400.0},
        {"id": 50, "code": "000001.OF", "symbol": "600000", "period_end": "2024-03-31", "pub_date": "2024-04-23", "report_type_id": 403001, "rank": 5, "shares": 500.0},
    ]
    null_rows = [
        {"id": 30, "code": "000001.OF", "symbol": "300750", "period_end": "2024-04-15", "pub_date": None, "report_type_id": 403001},
        {"id": 60, "code": "000001.OF", "symbol": "600001", "period_end": "2024-04-16", "pub_date": None, "report_type_id": 403001},
    ]

    def _null_fetch(_tbl: str, _dc: str, _wc: str, _s: str, _e: str, last_id: int, page_size: int) -> pd.DataFrame:
        return pd.DataFrame([r for r in null_rows if int(r["id"]) > last_id][:page_size])

    chunk = plan_tier3_holders_chunks(
        "corp.fund_holding_events", start_date="2024-04-01", end_date="2024-06-30", page_size=2
    )[0]
    cfg_path = tmp_path / f"{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())
    fetcher = _in_memory_fetcher({"FUND_PORTFOLIO_STOCK": rows})

    sidecar = run_remote_extraction(cfg_path, fetch_page=fetcher, fetch_null_pit_page=_null_fetch)
    ref_table, ref_stats = extract_chunk_rows(chunk.config, fetch_page=fetcher, fetch_null_pit_page=_null_fetch)

    assert seen_targets and all(isinstance(target, str) for target in seen_targets)
    assert len(batch_sizes) == 3 and all(1 <= n <= 2 for n in batch_sizes) and sum(batch_sizes) == 4
    assert closed_count == 1
    for key in ("rows", "api_calls", "api_raw_rows", "quarantined_rows", "quarantine_reasons"):
        assert sidecar[key] == ref_stats[key]
    pq_path = tmp_path / f"{chunk.chunk_id}.parquet"
    res_path = tmp_path / f"{chunk.chunk_id}.result.json"
    verified_sidecar, row_count = verify_local_chunk(pq_path, res_path, chunk)
    assert row_count == 4 and verified_sidecar["rows"] == 4
    disk_df = pq.read_table(pq_path).to_pandas().sort_values(["pub_date", "instrument_id", "fund_code", "source_record_id"]).reset_index(drop=True)
    ref_df = ref_table.to_pandas().sort_values(["pub_date", "instrument_id", "fund_code", "source_record_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(disk_df, ref_df)

    # 0-row window must still produce a valid Parquet with exact schema.
    seen_targets.clear()
    batch_sizes.clear()
    empty_cfg = tmp_path / "empty_window.config.json"
    empty_cfg.write_text(
        json.dumps({"chunk_id": "empty_window", "dataset": "corp.fund_holding_events", "start_date": "2024-04-01", "end_date": "2024-06-30", "page_size": 2}),
        encoding="utf-8",
    )
    empty_sidecar = run_remote_extraction(empty_cfg, fetch_page=_in_memory_fetcher({"FUND_PORTFOLIO_STOCK": []}))
    empty_pq = tmp_path / "empty_window.parquet"
    empty_tbl = pq.read_table(empty_pq)
    assert seen_targets and all(isinstance(target, str) for target in seen_targets)
    assert batch_sizes == [0]
    assert empty_sidecar["rows"] == 0 and empty_sidecar["api_calls"] == 1
    assert empty_tbl.num_rows == 0
    assert empty_tbl.schema == ref_table.schema


def test_nere3697_c2_fund_holding_peak_split_preserves_first_50_and_totals_100() -> None:
    """NERE-3697 C2: fund_holding peak split keeps 2005Q1..2017Q2 byte-identical and splits 2021+ Q1/Q3 into 100 contiguous chunks."""
    import hashlib
    from datetime import timedelta

    chunks = plan_tier3_holders_chunks("corp.fund_holding_events", start_date="2005-01-01", end_date="2026-12-14")
    assert len(chunks) == 100

    # 1) First 50 chunks (2005Q1..2017Q2) must match legacy 1q chunk_id & config_sha256 byte-for-byte.
    legacy_50_bounds: list[tuple[date, date]] = []
    cur = date(2005, 1, 1)
    while cur <= date(2017, 6, 30):
        qm = ((cur.month - 1) // 3 + 1) * 3
        span_end = date(cur.year + (1 if qm == 12 else 0), 1 if qm == 12 else qm + 1, 1) - timedelta(days=1)
        legacy_50_bounds.append((cur, span_end))
        cur = span_end + timedelta(days=1)
    assert len(legacy_50_bounds) == 50
    for idx, (ws, we) in enumerate(legacy_50_bounds):
        expected_cid = f"{ws.strftime('%Y%m%d')}_{we.strftime('%Y%m%d')}"
        expected_cfg = {
            "chunk_id": expected_cid, "dataset": "corp.fund_holding_events",
            "start_date": ws.isoformat(), "end_date": we.isoformat(),
            "data_version": "v1", "page_size": 5000,
        }
        expected_sha = hashlib.sha256(
            json.dumps(expected_cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        assert chunks[idx].chunk_id == expected_cid
        assert chunks[idx].config_sha256() == expected_sha

    # 2) 2017Q3..2020Q4 remains 14 full quarterly chunks.
    mid_chunks = chunks[50:64]
    assert len(mid_chunks) == 14
    assert mid_chunks[0].chunk_id == "20170701_20170930"
    assert mid_chunks[-1].chunk_id == "20201001_20201231"

    # 3) 2021..2026 has exactly 6 chunks per year (Q1 split at 03-29, Q3 split at 08-29).
    peak_chunks = chunks[64:]
    assert len(peak_chunks) == 36
    for yr_idx, year in enumerate(range(2021, 2027)):
        yr_ids = [c.chunk_id for c in peak_chunks[yr_idx * 6 : (yr_idx + 1) * 6]]
        q4_end = "1214" if year == 2026 else "1231"
        assert yr_ids == [
            f"{year}0101_{year}0329", f"{year}0330_{year}0331", f"{year}0401_{year}0630",
            f"{year}0701_{year}0829", f"{year}0830_{year}0930", f"{year}1001_{year}{q4_end}",
        ]

    # 4) Global continuity: strictly contiguous, zero overlap, zero gaps.
    assert chunks[0].config["start_date"] == "2005-01-01"
    assert chunks[-1].config["end_date"] == "2026-12-14"
    for prev_ch, next_ch in zip(chunks, chunks[1:]):
        prev_end = date.fromisoformat(prev_ch.config["end_date"])
        next_start = date.fromisoformat(next_ch.config["start_date"])
        assert next_start == prev_end + timedelta(days=1)

    # 5) Partial window boundary guards: split only when qs <= cut < qe.
    assert [c.chunk_id for c in plan_tier3_holders_chunks("corp.fund_holding_events", start_date="2024-03-30", end_date="2024-03-31")] == ["20240330_20240331"]
    assert [c.chunk_id for c in plan_tier3_holders_chunks("corp.fund_holding_events", start_date="2024-01-01", end_date="2024-03-29")] == ["20240101_20240329"]
    assert [c.chunk_id for c in plan_tier3_holders_chunks("corp.fund_holding_events", start_date="2024-03-29", end_date="2024-03-30")] == ["20240329_20240329", "20240330_20240330"]


def test_nere3697_r1_p0_1_interrupted_stream_and_failed_rerun_preserve_resume_contract(tmp_path: Path) -> None:
    """Gate 1 R1 P0-1 & NERE-3756 CB10: hard exit mid-stream publishes no partial Parquet; run_window retries cleanly; existing verified files fail closed."""
    crash_script = """
import os, sys
import pandas as pd
from data_pipeline.extractors.jq_gapfill_tier3_holders import run_remote_extraction
def page(table, col, start, end, last_id, size):
    if last_id:
        os._exit(71)
    return pd.DataFrame([dict(id=1, code="F1", symbol="600000", period_end="2021-03-28",
                              pub_date="2021-03-29", report_type_id=403001)])
run_remote_extraction(sys.argv[1], fetch_page=page)
"""

    # 1) Hard exit mid-stream leaves neither parquet nor sidecar, and orchestrator retry succeeds without resume_partial_remote_artifacts.
    wcfg = build_tier3_holders_window_config(
        "corp.fund_holding_events", work_dir=tmp_path / "work", start_date="2021-03-29", end_date="2021-03-29", page_size=1
    )
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir(parents=True, exist_ok=True)
    ok_rows = [
        {"id": 1, "code": "F1", "symbol": "600000", "period_end": "2021-03-28", "pub_date": "2021-03-29", "report_type_id": 403001},
        {"id": 2, "code": "F1", "symbol": "000001", "period_end": "2021-03-28", "pub_date": "2021-03-29", "report_type_id": 403001},
    ]
    attempts = {"count": 0}

    class _CrashThenRecoverTransport:
        def list_remote(self) -> list[str]:
            return sorted(p.name for p in remote_dir.iterdir() if p.is_file())
        def upload_bytes(self, remote_name: str, data: bytes) -> None:
            (remote_dir / remote_name).write_bytes(data)
        def run_extractor(self, _ext: str, remote_config: str, *, notebook_name: str | None = None) -> RemoteRunResult:
            attempts["count"] += 1
            if attempts["count"] == 1:
                p = subprocess.run([sys.executable, "-c", crash_script, str(remote_dir / remote_config)], cwd=str(ROOT), timeout=5)
                assert p.returncode == 71
                assert sorted(x.name for x in remote_dir.iterdir()) == [remote_config]
                return RemoteRunResult(ok=False, http_status=500, error="kernel died")
            run_remote_extraction(remote_dir / remote_config, fetch_page=_in_memory_fetcher({"FUND_PORTFOLIO_STOCK": ok_rows}))
            return RemoteRunResult(ok=True, http_status=200)
        def download_file(self, remote_name: str, dest: Path) -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(remote_dir / remote_name, dest)
        def delete_remote(self, remote_name: str) -> None:
            (remote_dir / remote_name).unlink()

    res = run_window(wcfg, _CrashThenRecoverTransport())
    assert res.ok is True
    assert attempts["count"] == 2
    assert res.completed_chunks == ["20210329_20210329"]
    assert res.remote_residuals == []

    # 2) NERE-3756 CB10: rerun against an existing verified output path fails closed with FileExistsError (0 API calls) and preserves bytes intact.
    rerun_dir = tmp_path / "rerun_preserve"
    rerun_dir.mkdir(parents=True, exist_ok=True)
    rerun_cfg = rerun_dir / "verified.config.json"
    rerun_cfg.write_text(
        json.dumps(dict(chunk_id="verified", dataset="corp.fund_holding_events", start_date="2021-03-29", end_date="2021-03-29", page_size=1)),
        encoding="utf-8",
    )
    run_remote_extraction(rerun_cfg, fetch_page=_in_memory_fetcher({"FUND_PORTFOLIO_STOCK": ok_rows}))
    pq_file, res_file = rerun_dir / "verified.parquet", rerun_dir / "verified.result.json"
    orig_pq, orig_res = pq_file.read_bytes(), res_file.read_bytes()
    fetch_calls = 0

    def _fail_page2(_t: str, _dc: str, _s: str, _e: str, last_id: int, _ps: int) -> pd.DataFrame:
        nonlocal fetch_calls
        fetch_calls += 1
        if last_id:
            raise RuntimeError("transient query failure")
        return pd.DataFrame([ok_rows[0]])

    with pytest.raises(FileExistsError):
        run_remote_extraction(rerun_cfg, fetch_page=_fail_page2)
    assert fetch_calls == 0
    assert pq_file.read_bytes() == orig_pq
    assert res_file.read_bytes() == orig_res

    # 3) Mid-stream RuntimeError on a fresh path leaves zero partial outputs.
    fresh_cfg = rerun_dir / "fresh_fail.config.json"
    fresh_cfg.write_text(
        json.dumps(dict(chunk_id="fresh_fail", dataset="corp.fund_holding_events", start_date="2021-03-29", end_date="2021-03-29", page_size=1)),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="transient query failure"):
        run_remote_extraction(fresh_cfg, fetch_page=_fail_page2)
    assert not (rerun_dir / "fresh_fail.parquet").exists()
    assert not (rerun_dir / "fresh_fail.result.json").exists()
