#!/usr/bin/env python3
"""Upsert validated supplemental industry partitions without replacing data with nulls."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_pipeline.loaders._path_defaults import (
    guarded_write_session,
    resolve_loader_write_db_path,
)
from data_pipeline.loaders._transactions import import_transaction
from data_pipeline.loaders.schema_registry import get_table_ddl


DEFAULT_DB = resolve_loader_write_db_path()
INDUSTRY_VALUE_COLUMNS = (
    "sw_l1_code",
    "sw_l1_name",
    "sw_l2_code",
    "sw_l2_name",
    "zjw_code",
    "zjw_name",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--db", default=None)
    args = parser.parse_args()
    db_path = args.db or resolve_loader_write_db_path()
    source = Path(args.source)
    files = sorted(source.glob("industry_membership_*.csv*"))
    if not files:
        raise SystemExit(f"[ERROR] 未找到分区: {source}/industry_membership_*.csv*")
    source_sql = str(source / "industry_membership_*.csv*").replace("'", "''")

    with guarded_write_session(db_path) as session, import_transaction(session.conn):
        conn = session.conn
        conn.execute(get_table_ddl("industry_membership"))
        before = conn.execute("SELECT COUNT(*) FROM industry_membership").fetchone()[0]
        conn.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _industry_raw AS
            SELECT *
            FROM read_csv_auto('{source_sql}', header=true, union_by_name=true)
            """
        )
        raw_cols = {row[0].lower() for row in conn.execute("DESCRIBE _industry_raw").fetchall()}
        value_select_sql = ",\n                ".join(
            f"NULLIF(TRIM(CAST({col} AS VARCHAR)), '') AS {col}"
            if col.lower() in raw_cols
            else f"CAST(NULL AS VARCHAR) AS {col}"
            for col in INDUSTRY_VALUE_COLUMNS
        )
        col_list = ", ".join(INDUSTRY_VALUE_COLUMNS)
        conn.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _industry_stage_raw AS
            SELECT * FROM (
                SELECT
                    TRY_CAST(date AS DATE) AS date,
                    NULLIF(TRIM(CAST(stock_code AS VARCHAR)), '') AS stock_code,
                    {value_select_sql}
                FROM _industry_raw
            )
            WHERE date IS NOT NULL
              AND stock_code IS NOT NULL
              AND COALESCE({col_list}) IS NOT NULL
            """
        )
        conflict_predicates = " OR ".join(
            f"COUNT(DISTINCT {col}) > 1" for col in INDUSTRY_VALUE_COLUMNS
        )
        conflicts = conn.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT date, stock_code
                FROM _industry_stage_raw
                GROUP BY date, stock_code
                HAVING {conflict_predicates}
            )
            """
        ).fetchone()[0]
        if conflicts:
            raise ValueError(
                f"Conflicting industry membership values for {conflicts} (date, stock_code) key(s)"
            )
        merged_select_sql = ",\n                ".join(
            f"MAX({col}) AS {col}" for col in INDUSTRY_VALUE_COLUMNS
        )
        conn.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _industry_stage AS
            SELECT
                date,
                stock_code,
                {merged_select_sql}
            FROM _industry_stage_raw
            GROUP BY date, stock_code
            """
        )
        staged = conn.execute("SELECT COUNT(*) FROM _industry_stage").fetchone()[0]
        update_set_sql = ",\n                ".join(
            f"{col} = COALESCE(EXCLUDED.{col}, industry_membership.{col})"
            for col in INDUSTRY_VALUE_COLUMNS
        )
        conn.execute(
            f"""
            INSERT INTO industry_membership (date, stock_code, {col_list})
            SELECT date, stock_code, {col_list}
            FROM _industry_stage
            WHERE COALESCE(sw_l1_code, sw_l2_code, zjw_code) IS NOT NULL
               OR EXISTS (
                   SELECT 1 FROM industry_membership AS existing
                   WHERE existing.date = _industry_stage.date
                     AND existing.stock_code = _industry_stage.stock_code
               )
            ON CONFLICT (date, stock_code) DO UPDATE SET
                {update_set_sql}
            """
        )
        after = conn.execute("SELECT COUNT(*) FROM industry_membership").fetchone()[0]
        print(
            f"[OK] industry_membership supplemental: staged={staged} "
            f"before={before} after={after} (+{after - before})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
