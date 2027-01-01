#!/usr/bin/env python3
"""Import dividend versions and derive the compatible event snapshot atomically."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_pipeline.loaders._path_defaults import (
    guarded_write_session,
    resolve_loader_write_db_path,
)
from data_pipeline.loaders._transactions import import_transaction
from data_pipeline.loaders.schema_registry import (
    DIVIDEND_CLOCK_COLUMNS,
    DIVIDEND_COLUMNS,
    DIVIDEND_REQUIRED_COLUMNS,
    get_table_ddl,
)


_COLUMNS = ", ".join(DIVIDEND_COLUMNS)
_EVENT = "stock_code, report_date, a_ex_dividend_date"
_CLOCK_FILTER = " OR ".join(f"{col} IS NOT NULL" for col in sorted(DIVIDEND_CLOCK_COLUMNS))
_EVENT_IDENTITY_KEY = """
    sha256(to_json([stock_code, strftime(report_date, '%Y-%m-%d'),
                    strftime(a_ex_dividend_date, '%Y-%m-%d'),
                    strftime(implementation_pub_date, '%Y-%m-%d'),
                    strftime(bonus_cancel_pub_date, '%Y-%m-%d'),
                    nullif(trim(bonus_type), '')]))
"""
_VERSION_KEY = f"""
    CASE WHEN board_plan_pub_date IS NULL AND shareholders_plan_pub_date IS NULL
              AND board_plan_bonusnote IS NULL AND shareholders_plan_bonusnote IS NULL
         THEN {_EVENT_IDENTITY_KEY}
         ELSE sha256(to_json(row({_EVENT_IDENTITY_KEY}, board_plan_pub_date, board_plan_bonusnote,
                                 shareholders_plan_pub_date, shareholders_plan_bonusnote, plan_progress,
                                 bonus_ratio_rmb, dividend_ratio, transfer_ratio, bonus_amount_rmb)))
    END
"""


def _ensure_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(get_table_ddl("dividend_events"))
    for name, dtype in DIVIDEND_COLUMNS.items():
        con.execute(f"ALTER TABLE dividend_events ADD COLUMN IF NOT EXISTS {name} {dtype}")
    con.execute(get_table_ddl("dividend_events_history"))
    for name, dtype in DIVIDEND_COLUMNS.items():
        con.execute(f"ALTER TABLE dividend_events_history ADD COLUMN IF NOT EXISTS {name} {dtype}")
    con.execute(f"""
        CREATE INDEX IF NOT EXISTS idx_dividend_events_history_event_key
        ON dividend_events_history ({_EVENT})
    """)
    # CSV versions can also lack IDs. Only snapshot copies qualify for later repair.
    con.execute("CREATE SCHEMA IF NOT EXISTS meta")
    con.execute("CREATE TABLE IF NOT EXISTS meta.dividend_snapshot_backfill (version_key VARCHAR PRIMARY KEY)")
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.dividend_plan_migration (
            legacy_history_gap BOOLEAN,
            progress_key BOOLEAN DEFAULT false,
            event_type_key BOOLEAN DEFAULT false
        )
    """)
    mig_cols = {row[0] for row in con.execute("DESCRIBE meta.dividend_plan_migration").fetchall()}
    if "event_type_key" not in mig_cols:
        con.execute("ALTER TABLE meta.dividend_plan_migration ADD COLUMN event_type_key BOOLEAN DEFAULT false")
    if not con.execute("SELECT 1 FROM meta.dividend_plan_migration").fetchone():
        con.execute("""
            INSERT INTO meta.dividend_plan_migration (legacy_history_gap)
            SELECT EXISTS (FROM dividend_events_history) OR EXISTS (FROM dividend_events)
        """)
    rekeyed = con.execute("SELECT coalesce(event_type_key, false) FROM meta.dividend_plan_migration").fetchone()[0]
    if not rekeyed:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE _div_rekey AS
            SELECT version_key, {_VERSION_KEY} AS new_key FROM dividend_events_history
            WHERE version_key <> {_VERSION_KEY}
        """)
        for table in ("dividend_events_history", "meta.dividend_snapshot_backfill"):
            con.execute(f"""
                UPDATE {table} AS t SET version_key = r.new_key
                FROM _div_rekey r WHERE r.version_key = t.version_key
            """)
        set_clause = "progress_key = true, event_type_key = true" if "progress_key" in mig_cols else "event_type_key = true"
        con.execute(f"UPDATE meta.dividend_plan_migration SET {set_clause}")
    if not con.execute("SELECT 1 FROM dividend_events_history LIMIT 1").fetchone():
        con.execute(f"""
            INSERT INTO dividend_events_history BY NAME
            SELECT {_COLUMNS}, NULL::BIGINT AS source_record_id, {_VERSION_KEY} AS version_key
            FROM dividend_events
        """)
        con.execute("DELETE FROM meta.dividend_snapshot_backfill")
        con.execute("""
            INSERT INTO meta.dividend_snapshot_backfill
            SELECT version_key FROM dividend_events_history
        """)


def _append_versions(con: duckdb.DuckDBPyConnection, csv_path: str | Path) -> None:
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _div_raw AS
        SELECT * FROM read_csv_auto(?, header=true, union_by_name=true)
    """, [str(csv_path)])
    raw_types = {name: dtype for name, dtype, *_ in con.execute("DESCRIBE _div_raw").fetchall()}
    raw_cols = raw_types.keys()
    missing_required = sorted(DIVIDEND_REQUIRED_COLUMNS - raw_cols)
    if missing_required:
        raise ValueError(f"Dividend CSV missing required identity columns: {missing_required}")
    if not (raw_cols & DIVIDEND_CLOCK_COLUMNS):
        raise ValueError(
            "Dividend CSV must include at least one stage or ex-dividend clock column: "
            f"{sorted(DIVIDEND_CLOCK_COLUMNS)}"
        )

    # Auto-detection can read a clock as DATE, DOUBLE or VARCHAR across partitions.
    invalid = []
    for name, dtype in {**DIVIDEND_COLUMNS, "source_record_id": "BIGINT"}.items():
        if name in raw_cols and dtype != "VARCHAR":
            invalid.append(f"NOT isfinite(TRY_CAST({name} AS DOUBLE))")
            if dtype == "DATE" or raw_types[name].startswith(("DATE", "TIMESTAMP")):
                invalid.append(f"NOT isfinite(TRY_CAST({name} AS DATE))")
    if con.execute(f"SELECT 1 FROM _div_raw WHERE {' OR '.join(invalid)} LIMIT 1").fetchone():
        raise ValueError("Dividend CSV contains a non-finite number or date")

    # Derive all optional columns from DIVIDEND_COLUMNS single source of truth.
    casts = ", ".join(
        (
            "NULLIF(TRIM(TRY_CAST(stock_code AS VARCHAR), "
            "' ' || chr(9) || chr(10) || chr(11) || chr(12) || chr(13) || chr(12288)), '') AS stock_code"
            if name == "stock_code"
            else f"TRY_CAST({name} AS {dtype}) AS {name}"
        )
        if name in raw_cols
        else f"NULL::{dtype} AS {name}"
        for name, dtype in DIVIDEND_COLUMNS.items()
    )
    src_id_expr = (
        "TRY_CAST(source_record_id AS BIGINT) AS source_record_id"
        if "source_record_id" in raw_cols
        else "NULL::BIGINT AS source_record_id"
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _div_batch AS
        WITH normalized AS (
            SELECT {casts}, {src_id_expr} FROM _div_raw
        )
        SELECT {_COLUMNS}, max(source_record_id) AS source_record_id, {_VERSION_KEY} AS version_key
        FROM normalized
        WHERE stock_code IS NOT NULL AND report_date IS NOT NULL
          AND ({_CLOCK_FILTER})
        GROUP BY ALL
    """)

    # UNION compares NULLs as equal. Two different payloads for one key are ambiguous.
    conflict = con.execute(f"""
        WITH payloads AS (
            SELECT version_key, {_COLUMNS} FROM _div_batch
            UNION
            SELECT version_key, {_COLUMNS} FROM dividend_events_history
            SEMI JOIN _div_batch USING (version_key)
        )
        SELECT version_key FROM payloads GROUP BY version_key HAVING count(*) > 1 LIMIT 1
    """).fetchone()
    if conflict:
        raise ValueError(f"Conflicting dividend payloads for version_key {conflict[0]}")
    con.execute("""
        UPDATE dividend_events_history AS h
        SET source_record_id = b.source_record_id
        FROM _div_batch AS b
        SEMI JOIN meta.dividend_snapshot_backfill USING (version_key)
        WHERE h.version_key = b.version_key
          AND h.source_record_id IS NULL AND b.source_record_id IS NOT NULL
    """)
    con.execute("""
        INSERT INTO dividend_events_history BY NAME
        SELECT * FROM _div_batch ANTI JOIN dividend_events_history USING (version_key)
    """)


def import_dividend_events(db_path: str | Path, csv_path: str | Path) -> tuple[int, int, int, int]:
    """Import one CSV or partition glob and return snapshot counts for the CLI."""
    with guarded_write_session(db_path) as session, import_transaction(session.conn) as con:
        _ensure_tables(con)
        before = con.execute("SELECT count(*) FROM dividend_events").fetchone()[0]
        _append_versions(con, csv_path)
        staged = con.execute(f"""
            INSERT OR REPLACE INTO dividend_events BY NAME
            SELECT {_COLUMNS} FROM dividend_events_history
            SEMI JOIN _div_batch USING ({_EVENT})
            QUALIFY row_number() OVER (
                PARTITION BY {_EVENT}
                ORDER BY GREATEST(
                             implementation_pub_date,
                             bonus_cancel_pub_date,
                             shareholders_plan_pub_date,
                             board_plan_pub_date
                         ) DESC NULLS LAST,
                         CASE
                             WHEN bonus_cancel_pub_date IS NOT NULL THEN 4
                             WHEN implementation_pub_date IS NOT NULL THEN 3
                             WHEN shareholders_plan_pub_date IS NOT NULL THEN 2
                             WHEN board_plan_pub_date IS NOT NULL THEN 1
                             ELSE 0
                         END DESC,
                         source_record_id DESC NULLS LAST,
                         version_key DESC
            ) = 1
        """).fetchone()[0]
        after, stocks = con.execute(
            "SELECT count(*), count(DISTINCT stock_code) FROM dividend_events"
        ).fetchone()
    return staged, before, after, stocks


def main() -> int:
    ap = argparse.ArgumentParser(description="导入除权除息事件 (append/upsert)")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="单个 dividend_events CSV 路径")
    source.add_argument("--source", help="包含 dividend_events_*.csv 分区的目录")
    ap.add_argument("--db", default=None, help="目标 DuckDB 路径")
    args = ap.parse_args()
    db_path = args.db or resolve_loader_write_db_path()

    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.is_file():
            raise SystemExit(f"[ERROR] CSV 不存在: {csv_path}")
    else:
        source_dir = Path(args.source)
        files = sorted(source_dir.glob("dividend_events_*.csv"))
        if not files:
            raise SystemExit(f"[ERROR] 未找到分区: {source_dir}/dividend_events_*.csv")
        csv_path = source_dir / "dividend_events_*.csv"

    staged, before, after, stocks = import_dividend_events(db_path, csv_path)
    print(
        f"[OK] dividend_events: staged={staged} before={before} "
        f"after={after} (+{after - before}) distinct_stocks={stocks}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
