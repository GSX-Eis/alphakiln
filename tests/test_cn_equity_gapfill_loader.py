"""Spec-First, I1/I2 invariant, and transaction tests for CN equity gapfill DuckDB loader (NERE-3651)."""
from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys

import duckdb
import pandas as pd
import pytest
import yaml

from data_pipeline.loaders import cn_equity_gapfill_loader as loader_mod
from data_pipeline.loaders import cn_equity_gapfill_specs as specs_mod
from data_pipeline.loaders.cn_equity_gapfill_loader import (
    ChunkInput,
    compute_file_sha256,
    load_chunks,
    load_gapfill_duckdb,
    main as cli_main,
    upgrade_trading_calendar,
)
from data_pipeline.loaders.cn_equity_gapfill_specs import (
    ALLOWED_SCHEMAS,
    PROTECTED_CORE_TABLES,
    TIER1_TABLE_SPECS,
    DatasetTableSpec,
    assert_not_protected_target,
    get_table_spec,
    list_table_specs,
    register_table_spec,
)
from slots.cn_equity_bars.calendar import load_cn_equity_calendar
from slots.cn_equity_bars.native_schema import CORE_TABLES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_spec_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep global spec registry isolated across tests."""
    monkeypatch.setattr(specs_mod, "_REGISTRY", {spec.dataset: spec for spec in TIER1_TABLE_SPECS})


def _write_chunk(path: Path, df: pd.DataFrame, *, chunk_id: str, expected_rows: int | None = None) -> ChunkInput:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return ChunkInput(chunk_id=chunk_id, parquet_path=path, sha256=compute_file_sha256(path), expected_rows=expected_rows)


def _calendar_df(start: date, end: date, closed: set[date], *, source: str = "jq_verified", cal_id: str = "XSHG") -> pd.DataFrame:
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    open_days = [d for d in days if d not in closed]
    rows = []
    for d in days:
        prev_d = next((x for x in reversed(open_days) if x < d), None)
        next_d = next((x for x in open_days if x > d), None)
        rows.append((cal_id, d, d not in closed, prev_d, next_d, source))
    return pd.DataFrame(rows, columns=["calendar_id", "trade_date", "is_open", "prev_trade_date", "next_trade_date", "source"])


def _st_df(rows: list[tuple[str, date, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(inst, td, st, "synthetic", "v1") for inst, td, st in rows],
        columns=["instrument_id", "trade_date", "is_st", "source", "data_version"],
    )


def _dividend_spec() -> DatasetTableSpec:
    return DatasetTableSpec(
        dataset="corporate_dividend_events",
        schema="corp",
        table="corporate_dividend_events",
        columns=(
            ("instrument_id", "VARCHAR"),
            ("source_record_id", "VARCHAR"),
            ("pub_date", "DATE"),
            ("report_date", "DATE"),
            ("cash_dividend_per_10", "DOUBLE"),
            ("source", "VARCHAR"),
            ("data_version", "VARCHAR"),
        ),
        primary_key=("instrument_id", "source_record_id", "pub_date"),
        sort_keys=("pub_date", "instrument_id"),
        pit_clock_column="pub_date",
        not_null_columns=("source", "data_version"),
    )


# ---------------------------------------------------------------------------
# Tier 1 contract alignment with native_capability.yaml & CORE_TABLES
# ---------------------------------------------------------------------------
def test_tier1_specs_align_with_native_capability_and_protected_core_tables() -> None:
    assert len(PROTECTED_CORE_TABLES) == 15
    assert PROTECTED_CORE_TABLES == frozenset(name.lower() for name in CORE_TABLES)
    assert ALLOWED_SCHEMAS == frozenset({"main", "flow", "corp", "alt"})

    cap = yaml.safe_load((ROOT / "tools" / "factor_audit" / "native_capability.yaml").read_text(encoding="utf-8"))
    for spec in TIER1_TABLE_SPECS:
        assert spec.qualified_name in cap["tables"]
        assert [c for c, _ in spec.columns] == cap["tables"][spec.qualified_name]
        assert get_table_spec(spec.dataset) == spec
        assert get_table_spec(spec.qualified_name) == spec
    assert {"list_date", "exchange", "board", "security_type", "source", "data_version"} <= set(
        get_table_spec("ref_security_master").effective_not_null_columns
    )
    assert {"sw_version", "source", "data_version"} <= set(
        get_table_spec("equity_industry_membership_1d").effective_not_null_columns
    )
    assert {s.dataset for s in TIER1_TABLE_SPECS} <= set(list_table_specs())
    assert len(list_table_specs()) == 26


# ---------------------------------------------------------------------------
# Spec-First #1: Fail-closed protection lock on all 15 existing core tables
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "target",
    [
        "main.market_bars_5min",
        "market_bars_5min",
        "MAIN.MARKET_BARS_5MIN",
        "equity_valuation_1d",
        "main.equity_valuation_1d",
        "fundamental_balance_events",
        "MAIN.Fundamental_Balance_Events",
        *[f"main.{t}" for t in CORE_TABLES],
    ],
)
def test_ce1_protected_15_core_tables_fail_closed(tmp_path: Path, target: str) -> None:
    db_path = tmp_path / "core_lock.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE main.market_bars_5min (instrument_id VARCHAR, close DOUBLE)")
        conn.execute("INSERT INTO main.market_bars_5min VALUES ('000001.XSHE', 10.5)")
        conn.execute("CREATE TABLE main.equity_valuation_1d (instrument_id VARCHAR, pe_ratio DOUBLE)")
        conn.execute("INSERT INTO main.equity_valuation_1d VALUES ('000001.XSHE', 12.0)")
        conn.execute("CREATE TABLE main.fundamental_balance_events (instrument_id VARCHAR, total_assets DOUBLE)")
        conn.execute("INSERT INTO main.fundamental_balance_events VALUES ('000001.XSHE', 999.0)")

        with pytest.raises(ValueError, match="protected core table"):
            assert_not_protected_target(target)
        with pytest.raises(ValueError, match="protected core table"):
            get_table_spec(target)
        bare_name = target.split(".")[-1]
        with pytest.raises(ValueError, match="protected core table"):
            DatasetTableSpec(
                dataset="bad",
                schema="main",
                table=bare_name,
                columns=(("instrument_id", "VARCHAR"),),
                primary_key=("instrument_id",),
                sort_keys=("instrument_id",),
            )
        with pytest.raises(ValueError, match="protected core table"):
            load_chunks(conn, target, [])

        assert conn.execute("SELECT * FROM main.market_bars_5min").fetchall() == [("000001.XSHE", 10.5)]
        assert conn.execute("SELECT * FROM main.equity_valuation_1d").fetchall() == [("000001.XSHE", 12.0)]
        assert conn.execute("SELECT * FROM main.fundamental_balance_events").fetchall() == [("000001.XSHE", 999.0)]


@pytest.mark.parametrize("bad_schema", ["meta", "pg_catalog", "temp", "public", "main; DROP TABLE x"])
def test_non_whitelisted_schema_rejected(bad_schema: str) -> None:
    with pytest.raises(ValueError):
        DatasetTableSpec(
            dataset="bad_schema",
            schema=bad_schema,
            table="some_table",
            columns=(("id", "VARCHAR"),),
            primary_key=("id",),
            sort_keys=("id",),
        )


# ---------------------------------------------------------------------------
# Spec-First #2: Idempotent chunk loading + Zone-Map sort order
# ---------------------------------------------------------------------------
def test_ce2_idempotent_load_and_zone_map_sort(tmp_path: Path) -> None:
    # Intentionally unsorted input to verify Zone Map ordering by (trade_date, instrument_id).
    df = _st_df([
        ("600000.XSHG", date(2026, 1, 6), False),
        ("000001.XSHE", date(2026, 1, 5), False),
        ("000002.XSHE", date(2026, 1, 5), True),
        ("000001.XSHE", date(2026, 1, 6), False),
    ])
    chunk = _write_chunk(tmp_path / "st_01.parquet", df, chunk_id="2026Q1", expected_rows=4)

    with duckdb.connect(str(tmp_path / "idempotent.duckdb")) as conn:
        r1 = load_chunks(conn, "equity_st_status_1d", [chunk])
        assert (r1.inserted_rows, r1.loaded_chunks, r1.skipped_chunks, r1.total_rows) == (4, 1, 0, 4)

        r2 = load_chunks(conn, "equity_st_status_1d", [chunk])
        assert (r2.inserted_rows, r2.loaded_chunks, r2.skipped_chunks, r2.total_rows) == (0, 0, 1, 4)

        stored = conn.execute("SELECT instrument_id, trade_date, is_st FROM main.equity_st_status_1d").fetchall()
        assert stored == [
            ("000001.XSHE", date(2026, 1, 5), False),
            ("000002.XSHE", date(2026, 1, 5), True),
            ("000001.XSHE", date(2026, 1, 6), False),
            ("600000.XSHG", date(2026, 1, 6), False),
        ]
        meta_rows = conn.execute("SELECT dataset, chunk_id, sha256, row_count FROM meta.imported_chunks").fetchall()
        assert meta_rows == [("equity_st_status_1d", "2026Q1", chunk.sha256, 4)]


# ---------------------------------------------------------------------------
# Spec-First #3: SHA-256 drift fail-closed (no silent overwrite or duplication)
# ---------------------------------------------------------------------------
def test_ce3_sha256_drift_and_manifest_mismatch_fail_closed(tmp_path: Path) -> None:
    p1 = tmp_path / "st_v1.parquet"
    c1 = _write_chunk(p1, _st_df([("000001.XSHE", date(2026, 1, 5), False)]), chunk_id="2026Q1")

    p2 = tmp_path / "st_v2.parquet"
    c2 = _write_chunk(p2, _st_df([("000001.XSHE", date(2026, 1, 5), True)]), chunk_id="2026Q1")
    assert c1.sha256 != c2.sha256

    with duckdb.connect(str(tmp_path / "drift.duckdb")) as conn:
        load_chunks(conn, "equity_st_status_1d", [c1])
        with pytest.raises(ValueError, match="SHA-256 drift"):
            load_chunks(conn, "equity_st_status_1d", [c2])

        # Original table and meta.imported_chunks remain completely untouched.
        assert conn.execute("SELECT instrument_id, is_st FROM main.equity_st_status_1d").fetchall() == [("000001.XSHE", False)]
        assert conn.execute("SELECT sha256, row_count FROM meta.imported_chunks WHERE chunk_id='2026Q1'").fetchall() == [
            (c1.sha256, 1)
        ]

        # Manifest SHA mismatch against real Parquet bytes also fails closed.
        bad_manifest_chunk = ChunkInput(chunk_id="2026Q2", parquet_path=p2, sha256="0" * 64)
        with pytest.raises(ValueError, match="Parquet SHA-256 mismatch"):
            load_chunks(conn, "equity_st_status_1d", [bad_manifest_chunk])
        assert conn.execute("SELECT count(*) FROM main.equity_st_status_1d").fetchone()[0] == 1


# ---------------------------------------------------------------------------
# Spec-First #4: Atomic transaction rollback on chunk 2 failures
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "failure_kind",
    [
        "cross_chunk_pk_conflict",
        "single_batch_chunk2_pk_conflict",
        "intra_chunk_dup_pk",
        "missing_required_col",
        "null_pk",
        "mid_txn_meta_failure",
    ],
)
def test_ce4_chunk2_atomic_rollback_preserves_chunk1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_kind: str
) -> None:
    c1 = _write_chunk(
        tmp_path / "c1.parquet",
        _st_df([("000001.XSHE", date(2026, 1, 5), False), ("000002.XSHE", date(2026, 1, 5), True)]),
        chunk_id="chunk_1",
    )
    if failure_kind in ("cross_chunk_pk_conflict", "single_batch_chunk2_pk_conflict"):
        df2 = _st_df([("600000.XSHG", date(2026, 1, 6), False), ("000001.XSHE", date(2026, 1, 5), True)])
    elif failure_kind == "intra_chunk_dup_pk":
        df2 = _st_df([("600000.XSHG", date(2026, 1, 6), False), ("600000.XSHG", date(2026, 1, 6), True)])
    elif failure_kind == "missing_required_col":
        df2 = pd.DataFrame([("600000.XSHG", date(2026, 1, 6), "synthetic", "v1")], columns=["instrument_id", "trade_date", "source", "data_version"])
    elif failure_kind == "null_pk":
        df2 = pd.DataFrame([(None, date(2026, 1, 6), False, "synthetic", "v1")], columns=["instrument_id", "trade_date", "is_st", "source", "data_version"])
    else:
        df2 = _st_df([("600000.XSHG", date(2026, 1, 6), False)])
    c2 = _write_chunk(tmp_path / "c2.parquet", df2, chunk_id="chunk_2")

    with duckdb.connect(str(tmp_path / f"rb_{failure_kind}.duckdb")) as conn:
        if failure_kind == "single_batch_chunk2_pk_conflict":
            with pytest.raises(ValueError, match="Primary key collision"):
                load_chunks(conn, "equity_st_status_1d", [c1, c2])
        else:
            r1 = load_chunks(conn, "equity_st_status_1d", [c1])
            assert r1.total_rows == 2

            if failure_kind == "mid_txn_meta_failure":
                def _boom(*args, **kwargs):
                    raise RuntimeError("simulated crash after table insert")
                monkeypatch.setattr(loader_mod, "_record_chunk_and_meta", _boom)

            with pytest.raises((ValueError, RuntimeError)):
                load_chunks(conn, "equity_st_status_1d", [c2])

        # Chunk 2 has zero dirty rows and zero meta record; Chunk 1 is completely intact.
        assert conn.execute("SELECT instrument_id, trade_date, is_st FROM main.equity_st_status_1d ORDER BY 1, 2").fetchall() == [
            ("000001.XSHE", date(2026, 1, 5), False),
            ("000002.XSHE", date(2026, 1, 5), True),
        ]
        assert conn.execute("SELECT chunk_id FROM meta.imported_chunks").fetchall() == [("chunk_1",)]


# ---------------------------------------------------------------------------
# Spec-First #5: I1 PIT guard (pub_date IS NULL rejected; multi-revision coexists)
# ---------------------------------------------------------------------------
def test_ce5_i1_pit_null_rejected_and_multi_revision_coexists(tmp_path: Path) -> None:
    spec = register_table_spec(_dividend_spec())
    cols = [c for c, _ in spec.columns]

    bad_df = pd.DataFrame(
        [
            ("000001.XSHE", "rec_1", date(2025, 3, 20), date(2024, 12, 31), 2.5, "jq", "v1"),
            ("000002.XSHE", "rec_2", None, date(2024, 12, 31), 1.0, "jq", "v1"),
        ],
        columns=cols,
    )
    bad_chunk = _write_chunk(tmp_path / "div_bad.parquet", bad_df, chunk_id="div_bad")

    rev_df = pd.DataFrame(
        [
            ("000001.XSHE", "rec_rev2", date(2025, 4, 15), date(2024, 12, 31), 3.0, "jq", "v1"),
            ("000001.XSHE", "rec_rev1", date(2025, 3, 20), date(2024, 12, 31), 2.5, "jq", "v1"),
        ],
        columns=cols,
    )
    rev_chunk = _write_chunk(tmp_path / "div_revs.parquet", rev_df, chunk_id="div_2025")

    future_df = pd.DataFrame(
        [("000001.XSHE", "rec_rev3", date(2025, 6, 1), date(2024, 12, 31), 3.5, "jq", "v1")],
        columns=cols,
    )
    future_chunk = _write_chunk(tmp_path / "div_future.parquet", future_df, chunk_id="div_2025_h2")

    with duckdb.connect(str(tmp_path / "pit.duckdb")) as conn:
        with pytest.raises(ValueError, match="I1 PIT violation"):
            load_chunks(conn, spec, [bad_chunk])
        assert conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema='corp' AND table_name='corporate_dividend_events'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='imported_chunks'"
        ).fetchone()[0] == 0

        r = load_chunks(conn, spec, [rev_chunk])
        assert (r.inserted_rows, r.total_rows) == (2, 2)
        stored = conn.execute(
            "SELECT instrument_id, source_record_id, pub_date, cash_dividend_per_10 FROM corp.corporate_dividend_events"
        ).fetchall()
        assert stored == [
            ("000001.XSHE", "rec_rev1", date(2025, 3, 20), 2.5),
            ("000001.XSHE", "rec_rev2", date(2025, 4, 15), 3.0),
        ]

        # I1 Prefix invariance: adding a future pub_date > T1 chunk leaves pub_date <= T1 unchanged.
        prefix_before = conn.execute(
            "SELECT * FROM corp.corporate_dividend_events WHERE pub_date <= DATE '2025-04-15' ORDER BY pub_date, source_record_id"
        ).fetchall()
        load_chunks(conn, spec, [future_chunk])
        prefix_after = conn.execute(
            "SELECT * FROM corp.corporate_dividend_events WHERE pub_date <= DATE '2025-04-15' ORDER BY pub_date, source_record_id"
        ).fetchall()
        assert prefix_before == prefix_after


# ---------------------------------------------------------------------------
# Spec-First #6: I2 lossless 3-col -> 6-col ref_trading_calendar upgrade
# ---------------------------------------------------------------------------
def test_ce6_i2_calendar_lossless_upgrade_and_guards(tmp_path: Path) -> None:
    closed = {date(2026, 1, 1), date(2026, 1, 3), date(2026, 1, 4), date(2026, 1, 7), date(2026, 1, 10), date(2026, 1, 11)}
    old_df = _calendar_df(date(2026, 1, 5), date(2026, 1, 16), closed)[["calendar_id", "trade_date", "is_open"]]

    full_df = _calendar_df(date(2025, 12, 29), date(2026, 1, 16), closed)
    full_chunk = _write_chunk(tmp_path / "cal_full.parquet", full_df, chunk_id="cal_2025_2026")

    gap_df = full_df.loc[full_df["trade_date"] != date(2026, 1, 4)].reset_index(drop=True)
    gap_chunk = _write_chunk(tmp_path / "cal_gap.parquet", gap_df, chunk_id="cal_gap")

    flip_df = full_df.copy()
    flip_df.loc[flip_df["trade_date"] == date(2026, 1, 7), "is_open"] = True
    # Recompute neighbors so only the overlap flip triggers failure.
    flip_closed = closed - {date(2026, 1, 7)}
    flip_df = _calendar_df(date(2025, 12, 29), date(2026, 1, 16), flip_closed)
    flip_chunk = _write_chunk(tmp_path / "cal_flip.parquet", flip_df, chunk_id="cal_flip")

    bad_order_df = full_df.copy()
    bad_order_df.loc[bad_order_df["trade_date"] == date(2026, 1, 6), "prev_trade_date"] = date(2026, 1, 6)
    bad_order_chunk = _write_chunk(tmp_path / "cal_bad_order.parquet", bad_order_df, chunk_id="cal_order")

    with duckdb.connect(str(tmp_path / "cal_upgrade.duckdb")) as conn:
        conn.execute("CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)")
        conn.register("_old_cal", old_df)
        conn.execute("INSERT INTO main.ref_trading_calendar SELECT * FROM _old_cal")
        conn.unregister("_old_cal")

        # Missing day rejected; 3-col table preserved untouched.
        with pytest.raises(ValueError, match="I2 calendar gap"):
            upgrade_trading_calendar(conn, gap_chunk, expected_start_date=date(2025, 12, 29))
        # Overlap is_open flip rejected; 3-col table preserved untouched.
        with pytest.raises(ValueError, match="overlap conflict"):
            upgrade_trading_calendar(conn, flip_chunk, expected_start_date=date(2025, 12, 29))
        # Invalid prev_trade_date >= trade_date rejected.
        with pytest.raises(ValueError, match="order violation"):
            upgrade_trading_calendar(conn, bad_order_chunk, expected_start_date=date(2025, 12, 29))
        assert [r[0] for r in conn.execute("DESCRIBE main.ref_trading_calendar").fetchall()] == [
            "calendar_id", "trade_date", "is_open"
        ]
        assert conn.execute("SELECT count(*) FROM main.ref_trading_calendar").fetchone()[0] == len(old_df)

        # Valid wider 6-col upgrade succeeds losslessly (only net-new dates counted in inserted_rows).
        rep = upgrade_trading_calendar(conn, full_chunk, expected_start_date=date(2025, 12, 29))
        assert (rep.inserted_rows, rep.loaded_chunks, rep.skipped_chunks, rep.total_rows) == (
            len(full_df) - len(old_df), 1, 0, len(full_df)
        )
        assert conn.execute(
            "SELECT row_count FROM meta.imported_chunks WHERE dataset='ref_trading_calendar' AND chunk_id='cal_2025_2026'"
        ).fetchone() == (len(full_df),)
        assert [r[0] for r in conn.execute("DESCRIBE main.ref_trading_calendar").fetchall()] == [
            "calendar_id", "trade_date", "is_open", "prev_trade_date", "next_trade_date", "source"
        ]
        # Verify prev_trade_date < trade_date < next_trade_date across all upgraded rows.
        bad_links = conn.execute(
            "SELECT count(*) FROM main.ref_trading_calendar "
            "WHERE (prev_trade_date IS NOT NULL AND prev_trade_date >= trade_date) "
            "   OR (next_trade_date IS NOT NULL AND trade_date >= next_trade_date)"
        ).fetchone()[0]
        assert bad_links == 0

        # Native slots/cn_equity_bars/calendar.py loader reads upgraded table cleanly.
        cal = load_cn_equity_calendar(conn, start="2025-12-29", end="2026-01-16", calendar_id="XSHG")
        expected_open = {d.isoformat() for d in full_df.loc[full_df["is_open"], "trade_date"]}
        assert {d.strftime("%Y-%m-%d") for d in cal.sessions()} == expected_open

        # Re-running same upgrade chunk is idempotent.
        rep2 = upgrade_trading_calendar(conn, full_chunk, expected_start_date=date(2025, 12, 29))
        assert (rep2.inserted_rows, rep2.loaded_chunks, rep2.skipped_chunks, rep2.total_rows) == (0, 0, 1, len(full_df))


# ---------------------------------------------------------------------------
# Spec-First #7: Multi-schema (flow/corp/alt) + existing meta.imported_chunks preservation
# ---------------------------------------------------------------------------
def test_ce7_multi_schema_isolation_and_existing_meta_preserved(tmp_path: Path) -> None:
    flow_spec = register_table_spec(
        DatasetTableSpec(
            "equity_money_flow_1d", "flow", "equity_money_flow_1d",
            (("instrument_id", "VARCHAR"), ("trade_date", "DATE"), ("net_amount_main", "DOUBLE"), ("source", "VARCHAR"), ("data_version", "VARCHAR")),
            ("instrument_id", "trade_date"), ("trade_date", "instrument_id"), not_null_columns=("source", "data_version"),
        )
    )
    corp_spec = register_table_spec(_dividend_spec())
    alt_spec = register_table_spec(
        DatasetTableSpec(
            "event_earnings_forecast", "alt", "event_earnings_forecast",
            (("instrument_id", "VARCHAR"), ("source_record_id", "VARCHAR"), ("pub_date", "DATE"), ("profit_min", "DOUBLE"), ("source", "VARCHAR"), ("data_version", "VARCHAR")),
            ("instrument_id", "source_record_id", "pub_date"), ("pub_date", "instrument_id"),
            pit_clock_column="pub_date", not_null_columns=("source", "data_version"),
        )
    )

    flow_chunk = _write_chunk(
        tmp_path / "flow.parquet",
        pd.DataFrame([("000001.XSHE", date(2026, 1, 5), 1234.5, "jq", "v1")], columns=[c for c, _ in flow_spec.columns]),
        chunk_id="flow_2026",
    )
    corp_chunk = _write_chunk(
        tmp_path / "corp.parquet",
        pd.DataFrame([("000001.XSHE", "r1", date(2026, 1, 5), date(2025, 12, 31), 2.0, "jq", "v1")], columns=[c for c, _ in corp_spec.columns]),
        chunk_id="corp_2026",
    )
    alt_chunk = _write_chunk(
        tmp_path / "alt.parquet",
        pd.DataFrame([("000001.XSHE", "e1", date(2026, 1, 6), 500.0, "jq", "v1")], columns=[c for c, _ in alt_spec.columns]),
        chunk_id="alt_2026",
    )

    with duckdb.connect(str(tmp_path / "schemas.duckdb")) as conn:
        conn.execute("CREATE SCHEMA meta")
        conn.execute(
            "CREATE TABLE meta.imported_chunks ("
            "dataset VARCHAR, chunk_id VARCHAR, sha256 VARCHAR, row_count BIGINT, repair_input_sha256 VARCHAR)"
        )
        legacy_rows = [
            ("market_bars_5min", "2007Q1", "a" * 64, 50000, None),
            ("equity_valuation_1d", "2007", "b" * 64, 12000, "c" * 64),
        ]
        conn.executemany("INSERT INTO meta.imported_chunks VALUES (?, ?, ?, ?, ?)", legacy_rows)
        # Also verify compatibility with pre-existing KV-style meta.dataset_meta.
        conn.execute("CREATE TABLE meta.dataset_meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
        conn.execute("INSERT INTO meta.dataset_meta VALUES ('core_build', 'v1')")

        assert load_chunks(conn, flow_spec, [flow_chunk]).total_rows == 1
        assert load_chunks(conn, corp_spec, [corp_chunk]).total_rows == 1
        assert load_chunks(conn, alt_spec, [alt_chunk]).total_rows == 1

        schemas = {r[0] for r in conn.execute("SELECT schema_name FROM information_schema.schemata").fetchall()}
        assert {"main", "flow", "corp", "alt", "meta"} <= schemas
        assert conn.execute("SELECT count(*) FROM flow.equity_money_flow_1d").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM corp.corporate_dividend_events").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM alt.event_earnings_forecast").fetchone()[0] == 1

        preserved = conn.execute(
            "SELECT dataset, chunk_id, sha256, row_count, repair_input_sha256 FROM meta.imported_chunks "
            "WHERE dataset IN ('market_bars_5min', 'equity_valuation_1d') ORDER BY dataset"
        ).fetchall()
        assert preserved == sorted(legacy_rows, key=lambda r: r[0])
        assert conn.execute("SELECT value FROM meta.dataset_meta WHERE key='core_build'").fetchone() == ("v1",)


# ---------------------------------------------------------------------------
# Managed write lock & CLI load-gapfill-duckdb end-to-end
# ---------------------------------------------------------------------------
def test_cli_and_managed_write_lock_manifest_and_single_parquet(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "cli_target.duckdb"
    pq = tmp_path / "sec_master.parquet"
    df = pd.DataFrame(
        [("000001.XSHE", "BankA", "BA", date(2005, 1, 4), None, "XSHE", "main", "stock", "jq", "v1")],
        columns=[c for c, _ in get_table_spec("ref_security_master").columns],
    )
    chunk = _write_chunk(pq, df, chunk_id="master_full", expected_rows=1)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"chunks": [{"chunk_id": chunk.chunk_id, "parquet_path": pq.name, "sha256": chunk.sha256, "expected_rows": 1}]}),
        encoding="utf-8",
    )

    rc1 = cli_main(["--db", str(db_path), "--dataset", "ref_security_master", "--manifest", str(manifest_path)])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1 == {
        "dataset": "ref_security_master",
        "target_table": "main.ref_security_master",
        "inserted_rows": 1,
        "loaded_chunks": 1,
        "skipped_chunks": 0,
        "total_rows": 1,
    }

    # Re-run via --parquet flags: idempotent skip.
    rc2 = cli_main([
        "--db", str(db_path), "--dataset", "ref_security_master",
        "--parquet", str(pq), "--chunk-id", chunk.chunk_id, "--sha256", chunk.sha256,
    ])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert (out2["inserted_rows"], out2["skipped_chunks"], out2["total_rows"]) == (0, 1, 1)

    # Also verify load_gapfill_duckdb rejects protected core tables via managed path.
    with pytest.raises(ValueError, match="protected core table"):
        load_gapfill_duckdb(db_path, "main.market_bars_1d", [chunk])


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 regression tests (NERE-3651)
# ---------------------------------------------------------------------------
def test_calendar_upgrade_preserves_existing_staging_name(tmp_path: Path) -> None:
    """Gate 1 R1 P0-1: calendar upgrade uses transaction-unique staging table and preserves pre-existing names."""
    start, end = date(2026, 1, 5), date(2026, 1, 6)
    chunk = _write_chunk(tmp_path / "cal.parquet", _calendar_df(start, end, set()), chunk_id="cal")
    with duckdb.connect() as conn:
        conn.execute("CREATE TABLE main._ref_trading_calendar_upgrade_tmp AS SELECT 123 AS marker")
        assert upgrade_trading_calendar(conn, chunk, expected_start_date=start).total_rows == 2
        assert conn.execute("SELECT marker FROM main._ref_trading_calendar_upgrade_tmp").fetchall() == [(123,)]


def test_calendar_overlap_counts_only_new_dates(tmp_path: Path) -> None:
    """Gate 1 R1 P1-1: calendar upgrade reports net-new dates in inserted_rows and chunk rows in meta."""
    start, end = date(2026, 1, 5), date(2026, 1, 6)
    chunk = _write_chunk(tmp_path / "cal.parquet", _calendar_df(start, end, set()), chunk_id="cal")
    with duckdb.connect() as conn:
        conn.execute(
            "CREATE TABLE main.ref_trading_calendar AS SELECT "
            "'XSHG' AS calendar_id, DATE '2026-01-05' AS trade_date, true AS is_open"
        )
        report = upgrade_trading_calendar(conn, chunk, expected_start_date=start)
        assert (report.inserted_rows, report.total_rows) == (1, 2)
        assert conn.execute("SELECT row_count FROM meta.imported_chunks WHERE chunk_id='cal'").fetchone() == (2,)


def test_calendar_import_accepts_all_closed_extension(tmp_path: Path) -> None:
    """Gate 1 R1 P1-2: contiguous all-closed holiday/weekend extension is accepted when merged calendar has open days."""
    d5, d6, d7, d8, d9 = (date(2026, 1, day) for day in range(5, 10))
    base = _write_chunk(tmp_path / "base.parquet", _calendar_df(d5, d6, set()), chunk_id="base")
    closed = _calendar_df(d7, d8, {d7, d8})
    closed["prev_trade_date"], closed["next_trade_date"] = d6, d9
    chunk = _write_chunk(tmp_path / "closed.parquet", closed, chunk_id="closed")
    with duckdb.connect() as conn:
        upgrade_trading_calendar(conn, base, expected_start_date=d5)
        rep = upgrade_trading_calendar(conn, chunk, expected_start_date=d5)
        assert (rep.inserted_rows, rep.total_rows) == (2, 4)
        assert conn.execute(
            "SELECT is_open FROM main.ref_trading_calendar WHERE trade_date >= DATE '2026-01-07' ORDER BY trade_date"
        ).fetchall() == [(False,), (False,)]

    # Standalone all-closed calendar with no open days anywhere still fails closed on merged check.
    with duckdb.connect() as empty_conn, pytest.raises(ValueError, match="no open trading days"):
        upgrade_trading_calendar(empty_conn, chunk, expected_start_date=d7)


@pytest.mark.parametrize("mode", ["registered_overwrite", "direct_spec", "kv_dataset_meta", "missing_target_no_dataset_meta"])
def test_registered_dataset_retarget_cannot_skip_missing_table(tmp_path: Path, mode: str) -> None:
    """Gate 1 R1 P1-3: retargeting an already-imported dataset fails closed instead of skipping missing target."""
    from dataclasses import replace

    base = get_table_spec("equity_st_status_1d")
    original = register_table_spec(replace(base, dataset="review_st", schema="flow", table="original"))
    chunk = _write_chunk(tmp_path / "st.parquet", _st_df([("TEST", date(2026, 1, 5), True)]), chunk_id="one")
    with duckdb.connect() as conn:
        if mode == "kv_dataset_meta":
            conn.execute("CREATE SCHEMA meta")
            conn.execute("CREATE TABLE meta.dataset_meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
        assert load_chunks(conn, original.dataset, [chunk]).inserted_rows == 1
        if mode == "missing_target_no_dataset_meta":
            conn.execute("DELETE FROM meta.dataset_meta")
        with pytest.raises(ValueError, match="target drift|does not exist"):
            if mode == "direct_spec":
                load_chunks(conn, replace(original, table="renamed"), [chunk])
            else:
                target = register_table_spec(replace(original, table="renamed"), overwrite=True)
                load_chunks(conn, target.dataset, [chunk])


# ---------------------------------------------------------------------------
# NERE-3755 Gate 2 fixes: CB1 cold-start auto-registration & CB7 calendar start boundary
# ---------------------------------------------------------------------------
def test_nere3755_cb1_cold_start_auto_registers_all_26_specs() -> None:
    """NERE-3755 CB1: clean subprocess resolves all 26 specs and preserves _CheckedDatasetTableSpec CHECK constraints."""
    script = (
        "import json\n"
        "from data_pipeline.loaders.cn_equity_gapfill_specs import get_table_spec, list_table_specs\n"
        "specs = list_table_specs()\n"
        "assert len(specs) == 26, len(specs)\n"
        "mf = get_table_spec('flow.equity_money_flow_1d')\n"
        "fac = get_table_spec('alt.equity_jq_factor_data_1d')\n"
        "mac = get_table_spec('alt.macro_indicator_events')\n"
        "emp = get_table_spec('alt.event_employee_info')\n"
        "assert mf.qualified_name == 'flow.equity_money_flow_1d'\n"
        "assert fac.qualified_name == 'alt.equity_jq_factor_data_1d'\n"
        "mac_sql = mac.create_table_sql()\n"
        "assert 'CHECK (' in mac_sql and \"'macro.MAC_LEND_RATE'\" in mac_sql, mac_sql\n"
        "assert \"pub_date >= DATE '1990-01-01'\" in emp.create_table_sql()\n"
        "print(json.dumps({'count': len(specs), 'mf': mf.qualified_name, 'fac': fac.qualified_name}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload == {
        "count": 26,
        "mf": "flow.equity_money_flow_1d",
        "fac": "alt.equity_jq_factor_data_1d",
    }


def test_nere3755_cb1_money_flow_cli_from_cold_process(tmp_path: Path) -> None:
    """NERE-3755 CB1 (Gate 1 R1 P1-2): cold `python -m` CLI directly loads Tier 2 Parquet without pre-calling list_table_specs."""
    dataset = "flow.equity_money_flow_1d"
    spec = get_table_spec(dataset)
    path = tmp_path / "flow.parquet"
    values = {
        "instrument_id": "'000001.XSHE'",
        "trade_date": "DATE '2025-01-02'",
        "source": "'fixture'",
        "data_version": "'v1'",
    }
    fields = ", ".join(f"CAST({values.get(c, 'NULL')} AS {t}) AS {c}" for c, t in spec.columns)
    with duckdb.connect() as conn:
        conn.execute(f"COPY (SELECT {fields}) TO ? (FORMAT PARQUET)", [str(path)])
    db_path = tmp_path / "cold.duckdb"
    sha = compute_file_sha256(path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "data_pipeline.loaders.cn_equity_gapfill_loader",
            "--dataset",
            dataset,
            "--db",
            str(db_path),
            "--parquet",
            str(path),
            "--chunk-id",
            "flow",
            "--sha256",
            sha,
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert (report["target_table"], report["inserted_rows"]) == (dataset, 1)
    # Verify persisted row and idempotent replay without spawning a second heavy subprocess.
    rep2 = load_gapfill_duckdb(db_path, dataset, [ChunkInput("flow", path, sha)])
    assert (rep2.inserted_rows, rep2.skipped_chunks, rep2.total_rows) == (0, 1, 1)


def test_nere3755_cb1_isolated_registry_preserves_custom_spec_without_clash() -> None:
    """NERE-3755 CB1: auto-registration skips custom synthetic specs already registered in isolated test registries."""
    custom = register_table_spec(_dividend_spec())
    all_specs = list_table_specs()
    assert all_specs[custom.dataset] == custom
    assert get_table_spec("corp.corporate_dividend_events") == custom
    assert get_table_spec("flow.equity_money_flow_1d").qualified_name == "flow.equity_money_flow_1d"
    assert "CHECK (" in get_table_spec("alt.macro_indicator_events").create_table_sql()


@pytest.mark.parametrize("seed_legacy", [False, True], ids=["empty_db", "legacy_3col_db"])
def test_nere3755_cb7_calendar_upgrade_rejects_missing_contract_start_date(
    tmp_path: Path, seed_legacy: bool
) -> None:
    """NERE-3755 CB7: default upgrade_trading_calendar rejects calendars starting after 2005-01-01 without modifying DB."""
    short_df = _calendar_df(date(2005, 1, 2), date(2005, 1, 10), {date(2005, 1, 2), date(2005, 1, 3), date(2005, 1, 8), date(2005, 1, 9)})
    short_chunk = _write_chunk(tmp_path / "cal_short.parquet", short_df, chunk_id="cal_short")

    with duckdb.connect(str(tmp_path / f"cb7_{seed_legacy}.duckdb")) as conn:
        if seed_legacy:
            legacy_df = short_df.loc[short_df["trade_date"] >= date(2005, 1, 5), ["calendar_id", "trade_date", "is_open"]]
            conn.execute("CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)")
            conn.register("_legacy", legacy_df)
            conn.execute("INSERT INTO main.ref_trading_calendar SELECT * FROM _legacy")
            conn.unregister("_legacy")
            before_rows = conn.execute("SELECT * FROM main.ref_trading_calendar ORDER BY trade_date").fetchall()

        with pytest.raises(ValueError, match="2005-01-01"):
            upgrade_trading_calendar(conn, short_chunk)

        if seed_legacy:
            assert [r[0] for r in conn.execute("DESCRIBE main.ref_trading_calendar").fetchall()] == [
                "calendar_id", "trade_date", "is_open"
            ]
            assert conn.execute("SELECT * FROM main.ref_trading_calendar ORDER BY trade_date").fetchall() == before_rows
        else:
            assert conn.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_schema='main' AND table_name='ref_trading_calendar'"
            ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='imported_chunks'"
        ).fetchone()[0] == 0


def test_nere3755_cb7_calendar_upgrade_accepts_contract_start_extension_and_wider_existing(tmp_path: Path) -> None:
    """NERE-3755 CB7: valid 2005-01-01 upgrade, future incremental extension, and wider pre-existing non-shrink all pass."""
    closed = {date(2005, 1, 1), date(2005, 1, 2), date(2005, 1, 3), date(2005, 1, 8), date(2005, 1, 9), date(2005, 1, 15)}
    full_15 = _calendar_df(date(2005, 1, 1), date(2005, 1, 15), closed)
    base_chunk = _write_chunk(tmp_path / "base.parquet", full_15.loc[full_15["trade_date"] <= date(2005, 1, 10)], chunk_id="cal_base")
    ext_chunk = _write_chunk(tmp_path / "ext.parquet", full_15.loc[full_15["trade_date"] >= date(2005, 1, 11)], chunk_id="cal_ext")

    with duckdb.connect(str(tmp_path / "cb7_ok.duckdb")) as conn:
        # Pre-existing wider start date (2004-12-31) must be preserved non-shrinkingly.
        conn.execute(
            "CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN); "
            "INSERT INTO main.ref_trading_calendar VALUES ('XSHG', '2004-12-31', true), ('XSHG', '2005-01-01', false)"
        )
        r1 = upgrade_trading_calendar(conn, base_chunk)
        assert (r1.inserted_rows, r1.total_rows) == (9, 11)
        assert conn.execute("SELECT MIN(trade_date), MAX(trade_date) FROM main.ref_trading_calendar").fetchone() == (
            date(2004, 12, 31), date(2005, 1, 10)
        )
        # Subsequent incremental extension chunk passes default expected_start_date=2005-01-01 because merged min <= 2005-01-01.
        r2 = upgrade_trading_calendar(conn, ext_chunk)
        assert (r2.inserted_rows, r2.total_rows) == (5, 16)
        assert conn.execute("SELECT MIN(trade_date), MAX(trade_date) FROM main.ref_trading_calendar").fetchone() == (
            date(2004, 12, 31), date(2005, 1, 15)
        )


@pytest.mark.parametrize("skip_layer", ["outer_skip", "in_txn_skip"])
def test_nere3755_cb7_calendar_upgrade_validates_start_on_chunk_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_layer: str
) -> None:
    """NERE-3755 CB7 (Gate 1 R1 P1-1): replaying same chunk SHA enforces start boundary on both outer and in-txn skip paths."""
    start, end = date(2005, 1, 2), date(2005, 1, 3)
    chunk = _write_chunk(tmp_path / "short.parquet", _calendar_df(start, end, set()), chunk_id="short")
    with duckdb.connect() as conn:
        assert load_chunks(conn, "ref_trading_calendar", [chunk]).inserted_rows == 2
        if skip_layer == "in_txn_skip":
            real_lookup = loader_mod._lookup_chunk_sha
            calls = {"n": 0}

            def _miss_once(*args, **kwargs):
                calls["n"] += 1
                return None if calls["n"] == 1 else real_lookup(*args, **kwargs)

            monkeypatch.setattr(loader_mod, "_lookup_chunk_sha", _miss_once)
        with pytest.raises(ValueError, match="2005-01-01"):
            upgrade_trading_calendar(conn, chunk)
        assert conn.execute("SELECT min(trade_date) FROM main.ref_trading_calendar").fetchone() == (start,)
        assert conn.execute("SELECT count(*) FROM meta.imported_chunks").fetchone() == (1,)

        # Valid start boundary still skips with zero writes on replay.
        ok_rep = upgrade_trading_calendar(conn, chunk, expected_start_date=start)
        assert (ok_rep.inserted_rows, ok_rep.skipped_chunks, ok_rep.total_rows) == (0, 1, 2)


def _sql_chunk(conn: duckdb.DuckDBPyConnection, path: Path, query: str) -> ChunkInput:
    # Preserve IEEE NaN and infinite clocks without a pandas round trip.
    conn.sql(query).write_parquet(str(path))
    return ChunkInput(path.stem, path, compute_file_sha256(path))


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("amount", "'NaN'::DOUBLE"),
        ("amount", "'inf'::DOUBLE"),
        ("amount", "'-inf'::DOUBLE"),
        ("pub_time", "'-infinity'::TIMESTAMPTZ"),
        ("trade_date", "'infinity'::DATE"),
        ("end_date", "'-infinity'::DATE"),
    ],
)
def test_nonfinite_batch_preserves_prefix(tmp_path: Path, column: str, bad: str) -> None:
    spec = DatasetTableSpec(
        "events", "alt", "events",
        (("trade_date", "DATE"), ("pub_time", "TIMESTAMPTZ"), ("amount", "DOUBLE"), ("end_date", "DATE")),
        ("trade_date",), ("trade_date",), pit_clock_column="pub_time",
    )
    with duckdb.connect() as conn:
        def event(day: str) -> str:
            return (f"SELECT DATE '{day}' AS trade_date, TIMESTAMPTZ '{day} 09:00:00+08' AS pub_time, "
                    "NULL::DOUBLE AS amount, NULL::DATE AS end_date")

        first = _sql_chunk(conn, tmp_path / "first.parquet", event("2025-01-03"))
        load_chunks(conn, spec, [first])
        monday = _sql_chunk(conn, tmp_path / "monday.parquet", event("2025-01-06"))
        tail = _sql_chunk(conn, tmp_path / "tail.parquet",
                          f"SELECT * REPLACE ({bad} AS {column}) FROM ({event('2025-01-07')})")
        with pytest.raises(ValueError, match=column):
            load_chunks(conn, spec, [monday, tail])
        assert conn.execute("SELECT trade_date, amount, end_date FROM alt.events").fetchall() == [
            (date(2025, 1, 3), None, None)
        ]
        assert conn.execute("SELECT chunk_id FROM meta.imported_chunks").fetchall() == [("first",)]
        assert conn.execute("SELECT row_count, chunk_count FROM meta.dataset_meta").fetchone() == (1, 1)
        assert load_chunks(conn, spec, [first, monday]).skipped_chunks == 1
        assert conn.execute("SELECT trade_date FROM alt.events ORDER BY 1").fetchall() == [
            (date(2025, 1, 3),), (date(2025, 1, 6),)
        ]


@pytest.mark.parametrize("column", ["trade_date", "prev_trade_date", "next_trade_date"])
def test_calendar_rejects_infinite_dates(tmp_path: Path, column: str) -> None:
    with duckdb.connect() as conn:
        token = "-infinity" if column == "prev_trade_date" else "infinity"
        chunk = _sql_chunk(conn, tmp_path / "calendar.parquet", f"""
            SELECT * REPLACE (DATE '{token}' AS {column}) FROM (
                SELECT 'XSHG' AS calendar_id, DATE '2025-01-03' AS trade_date, true AS is_open,
                       NULL::DATE AS prev_trade_date, NULL::DATE AS next_trade_date, 'fixture' AS source
            )
        """)
        with pytest.raises(ValueError, match=column):
            load_chunks(conn, "ref_trading_calendar", [chunk])
        assert not conn.execute("SHOW TABLES").fetchall()


def test_calendar_rejects_infinite_existing_neighbor(tmp_path: Path) -> None:
    with duckdb.connect() as conn:
        conn.execute("""
            CREATE TABLE ref_trading_calendar AS
            SELECT 'XSHG' AS calendar_id, DATE '2025-01-03' AS trade_date, true AS is_open,
                   DATE '-infinity' AS prev_trade_date, NULL::DATE AS next_trade_date, 'fixture' AS source
        """)
        day = date(2025, 1, 4)
        extension = _write_chunk(tmp_path / "sat.parquet", _calendar_df(day, day, {day}), chunk_id="sat")
        with pytest.raises(ValueError, match="non-finite"):
            load_chunks(conn, "ref_trading_calendar", [extension])
        assert conn.execute("SELECT isinf(prev_trade_date) FROM ref_trading_calendar").fetchall() == [(True,)]


def test_factor_nan_is_sql_null_but_infinity_is_invalid(tmp_path: Path) -> None:
    spec = get_table_spec("alt.equity_jq_factor_data_1d")
    values = [c for c, dtype in spec.columns if dtype == "DOUBLE"]
    with duckdb.connect() as conn:
        def factors(name: str, token: str) -> ChunkInput:
            cols = ", ".join(f"""'{token}'::DOUBLE AS "{c}" """ for c in values)
            return _sql_chunk(conn, tmp_path / f"{name}.parquet",
                              f"SELECT '{name}' AS instrument_id, DATE '2025-01-03' AS trade_date, "
                              f"{cols}, 'fixture' AS source, '1' AS data_version")

        load_chunks(conn, spec, [factors("missing", "NaN")])
        assert conn.execute(f'SELECT "{values[0]}", "{values[-1]}" FROM {spec.sql_table}').fetchone() == (None, None)
        with pytest.raises(ValueError, match="non-finite"):
            load_chunks(conn, spec, [factors("bad", "inf")])


@pytest.mark.parametrize("dtype", ["BOOLEAN", "BIGINT"])
def test_nonfinite_raw_value_rolls_back_batch(tmp_path, dtype):
    spec = DatasetTableSpec(
        "events", "alt", "events", (("trade_date", "DATE"), ("qty", dtype)),
        ("trade_date",), ("trade_date",),
    )
    with duckdb.connect() as conn:
        def chunk(name, day, qty):
            return _sql_chunk(conn, tmp_path / f"{name}.parquet", (
                f"SELECT DATE '{day}' AS trade_date, {qty} AS qty"
            ))

        load_chunks(conn, spec, [chunk("prefix", "2025-01-03", "1")])
        monday = chunk("monday", "2025-01-06", "1")
        bad = chunk("bad", "2025-01-07", "'NaN'::DOUBLE")
        with pytest.raises((ValueError, duckdb.ConversionException)):
            load_chunks(conn, spec, [monday, bad])
        assert conn.sql("SELECT trade_date FROM alt.events").fetchall() == [(date(2025, 1, 3),)]
        assert conn.sql("SELECT chunk_id FROM meta.imported_chunks").fetchall() == [("prefix",)]
