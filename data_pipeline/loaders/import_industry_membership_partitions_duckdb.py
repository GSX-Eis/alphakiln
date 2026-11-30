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
            CREATE OR REPLACE TEMP TABLE _industry_stage AS
            SELECT DISTINCT
                TRY_CAST(date AS DATE) AS date,
                CAST(stock_code AS VARCHAR) AS stock_code,
                CAST(sw_l1_code AS VARCHAR) AS sw_l1_code,
                CAST(sw_l1_name AS VARCHAR) AS sw_l1_name,
                CAST(sw_l2_code AS VARCHAR) AS sw_l2_code,
                CAST(sw_l2_name AS VARCHAR) AS sw_l2_name,
                CAST(zjw_code AS VARCHAR) AS zjw_code,
                CAST(zjw_name AS VARCHAR) AS zjw_name
            FROM read_csv_auto('{source_sql}', header=true, union_by_name=true)
            WHERE TRY_CAST(date AS DATE) IS NOT NULL
              AND stock_code IS NOT NULL
              AND COALESCE(
                    CAST(sw_l1_code AS VARCHAR),
                    CAST(sw_l2_code AS VARCHAR),
                    CAST(zjw_code AS VARCHAR)
                  ) IS NOT NULL
            """
        )
        staged = conn.execute("SELECT COUNT(*) FROM _industry_stage").fetchone()[0]
        conn.execute(
            """
            INSERT OR REPLACE INTO industry_membership
            SELECT date, stock_code, sw_l1_code, sw_l1_name,
                   sw_l2_code, sw_l2_name, zjw_code, zjw_name
            FROM _industry_stage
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
