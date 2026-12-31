#!/usr/bin/env python3
"""
price_data_to_duckdb.py - Import price data to DuckDB + Parquet

This script imports price data from CSV files to DuckDB database with optional
Parquet export. It mirrors the interface of price_data_to_database.py but uses
DuckDB as the backend for improved analytical query performance.

Usage:
    python data_pipeline/loaders/price_data_to_duckdb.py
    
    # Or with custom paths:
    python data_pipeline/loaders/price_data_to_duckdb.py --db-path data/duckdb/factor_database.duckdb --data-dir /path/to/price_data/
    
    # Export to Parquet as well:
    python data_pipeline/loaders/price_data_to_duckdb.py --export-parquet

Features:
    - 10-50x faster imports compared to SQLite
    - Automatic partitioning for Parquet export
    - Resume support for interrupted imports
    - Parallel CSV reading
"""

import argparse
import csv
import os
import time
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from datetime import datetime

from data_pipeline.loaders._path_defaults import (
    guard_loader_write_target,
    resolve_loader_memory_limit,
    resolve_loader_write_db_path,
    resolve_source_path,
)
from data_pipeline.loaders._transactions import advance_revision, atomic_import
from data_pipeline.loaders.schema_registry import get_table_ddl
from utils.data_revision import published_parquet, reset_parquet_dataset
from utils.duckdb_lock import acquire_exclusive_write_conn

try:
    import duckdb
    DUCKDB_AVAILABLE = True
except ImportError:
    DUCKDB_AVAILABLE = False
    print("Error: duckdb not installed. Install with: pip install duckdb")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not available, using pure DuckDB mode")


# Default paths (can be overridden via command line)
DEFAULT_DB_PATH = resolve_loader_write_db_path('factor_database.duckdb')
DEFAULT_PARQUET_DIR = './data/duckdb/parquet'
DEFAULT_DATA_DIR = str(resolve_source_path('price_data'))
DEFAULT_DATA_DIR_5M = os.path.join(DEFAULT_DATA_DIR, '5m')
DEFAULT_DATA_DIR_DAILY = os.path.join(DEFAULT_DATA_DIR, 'daily')
BACKUP_DIR = './backups/'
BULK_BATCH_SIZE = 32
REQUIRED_PRICE_COLUMNS = {"date", "open", "close", "high", "low", "volume", "money"}


def _sql_string(value: str) -> str:
    """Return a single-quoted SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def _sql_path_list(paths: List[str]) -> str:
    return "[" + ", ".join(_sql_string(path) for path in paths) + "]"


class DuckDBPriceImporter:
    """Import price data to DuckDB with optional Parquet export"""
    
    def __init__(
        self,
        db_path: Optional[str] = None,
        parquet_dir: str = DEFAULT_PARQUET_DIR,
        export_parquet: bool = False,
        memory_limit: Optional[str] = None,
    ):
        """
        Initialize the importer.
        
        Args:
            db_path: Path to DuckDB database file
            parquet_dir: Directory for Parquet exports
            export_parquet: Whether to also export to Parquet
        """
        resolved_db = (
            db_path
            if db_path is not None
            else resolve_loader_write_db_path('factor_database.duckdb')
        )
        self.db_path = Path(resolved_db)
        self.parquet_dir = Path(parquet_dir)
        self.export_parquet = export_parquet
        self.memory_limit = resolve_loader_memory_limit(memory_limit)
        self.conn = None
        self._write_stack: Optional[ExitStack] = None
        self.import_failed = False
        
        # Ensure directories exist
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if export_parquet:
            self.parquet_dir.mkdir(parents=True, exist_ok=True)
            
    def connect(self) -> duckdb.DuckDBPyConnection:
        """Create and configure database connection"""
        self.close()
        stack = ExitStack()
        try:
            guard_loader_write_target(self.db_path)
            session = stack.enter_context(acquire_exclusive_write_conn(self.db_path))
            self._write_stack = stack
            self.conn = session.conn
            guard_loader_write_target(self.db_path, conn=self.conn)
            # Optimize for bulk loading
            self.conn.execute("SET threads TO 4")
            self.conn.execute("SET memory_limit = ?", [self.memory_limit])
            self.conn.execute("SET preserve_insertion_order = false")
        except BaseException:
            self.close()
            raise
        return self.conn
        
    def close(self):
        """Close database connection"""
        self.conn = None
        if self._write_stack is not None:
            stack = self._write_stack
            self._write_stack = None
            stack.close()
            
    def init_tables(self):
        """Initialize database tables"""
        if not self.conn:
            self.connect()

        self.conn.execute("BEGIN TRANSACTION")
        try:
            existing = {
                row[0].lower()
                for row in self.conn.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_catalog = current_database() AND table_schema = current_schema()"
                ).fetchall()
            }
            created = any(
                table not in existing
                for table in ("price_data_5m", "price_data_daily", "import_progress")
            )

            # 5-minute data table (with factor column for PIT adjustment)
            self.conn.execute(get_table_ddl("price_data_5m"))

            # Daily data table (with extended fields including factor for PIT adjustment)
            self.conn.execute(get_table_ddl("price_data_daily"))

            # Migrate existing tables: add factor column if it doesn't exist
            migrated = self._migrate_add_factor_column('price_data_daily')
            migrated = self._migrate_add_factor_column('price_data_5m') or migrated

            # Import progress tracking table
            self.conn.execute(get_table_ddl("import_progress"))

            if created or migrated:
                advance_revision(self.conn)
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise

        print("Tables initialized successfully")

    def _migrate_add_factor_column(self, table_name: str) -> bool:
        """
        Add factor column to existing table if it doesn't exist.

        This migration supports PIT (Point-in-Time) dynamic adjustment by storing
        adjustment factors alongside price data.

        Args:
            table_name: Name of the table to migrate

        Returns:
            True if the factor column was added, False if already present.
        """
        # DESCRIBE resolves the same catalog/schema and identifier as ALTER TABLE.
        # DuckDB identifiers are case-insensitive, including an existing `Factor`.
        columns = self.conn.execute(f"DESCRIBE {table_name}").fetchall()
        if not any(column[0].lower() == "factor" for column in columns):
            self.conn.execute(f"ALTER TABLE {table_name} ADD COLUMN factor DOUBLE")
            print(f"Migration: Added 'factor' column to {table_name} table")
            return True
        return False

    def create_indices(self):
        """Create indices for faster queries"""
        print("Creating indices...")
        
        # DuckDB automatically creates indices for PRIMARY KEY
        # Add additional indices for common query patterns
        try:
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_price_5m_date 
                ON price_data_5m(date)
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_price_daily_date 
                ON price_data_daily(date)
            """)
            print("Indices created successfully")
        except Exception as e:
            print(f"Warning: Index creation issue: {e}")
            
    def get_imported_files(self) -> set:
        """Return set of already imported files"""
        result = self.conn.execute("""
            SELECT file_name FROM import_progress WHERE imported = 1
        """).fetchall()
        return {row[0] for row in result}
            
    def mark_file_imported(self, file_name: str, record_count: int):
        """Mark a file as successfully imported"""
        self.conn.execute("""
            INSERT OR REPLACE INTO import_progress
            (file_name, imported, record_count, import_date)
            VALUES (?, 1, ?, CURRENT_TIMESTAMP)
        """, [file_name, record_count])
            
    def import_csv_file(
        self, 
        filepath: str, 
        table_name: str,
        freq_type: str
    ) -> int:
        """
        Import a single CSV file to DuckDB.

        The caller must explicitly open and commit/roll back a transaction.
        Advances meta.cache_revision inside the caller's transaction after a
        successful import so commit/rollback keeps data and generation aligned.
        
        Args:
            filepath: Path to CSV file
            table_name: Target table name
            freq_type: '5m' or 'daily'
            
        Returns:
            Number of rows imported
        """
        code = os.path.splitext(os.path.basename(filepath))[0]
        _, counts = self._bulk_import_batch([filepath], table_name, freq_type)
        advance_revision(self.conn)
        return counts.get(code, 0)

    def _csv_header_columns(self, filepath: str) -> set:
        try:
            with open(filepath, newline="", encoding="utf-8-sig") as f:
                header = next(csv.reader(f))
        except Exception:
            return set()
        duplicates = sorted(name for name, count in Counter(header).items() if name and count > 1)
        if duplicates:
            raise ValueError(
                f"{os.path.basename(filepath)} duplicate column(s): {', '.join(duplicates)}"
            )
        return {col.strip() for col in header if col.strip()}

    def _validate_csv_headers(self, filepaths: List[str]) -> Dict[str, set]:
        """Validate each source independently before a union-by-name batch read."""
        headers = {filepath: self._csv_header_columns(filepath) for filepath in filepaths}
        invalid = []
        for filepath, columns in headers.items():
            missing = sorted(REQUIRED_PRICE_COLUMNS - columns)
            if missing:
                invalid.append(f"{os.path.basename(filepath)} missing {', '.join(missing)}")
        if invalid:
            raise ValueError("Invalid price CSV header(s): " + "; ".join(invalid))
        return headers

    def _bulk_import_batch(
        self,
        filepaths: List[str],
        table_name: str,
        freq_type: str,
    ) -> Tuple[int, Dict[str, int]]:
        """Import a batch of CSV files through one DuckDB staging table."""
        if not filepaths:
            return 0, {}

        headers = self._validate_csv_headers(filepaths)
        headers_lower = {
            filepath: {col.lower() for col in columns}
            for filepath, columns in headers.items()
        }
        all_columns = set().union(*headers_lower.values())
        expected_codes = {os.path.splitext(os.path.basename(filepath))[0] for filepath in filepaths}

        stock_code_expr = "regexp_extract(filename, '([^/]+)\\.csv$', 1, 'i')"
        codes_without_factor = sorted(
            os.path.splitext(os.path.basename(filepath))[0]
            for filepath, columns in headers_lower.items()
            if "factor" not in columns
        )
        if "factor" not in all_columns:
            factor_expr = "1.0"
        elif not codes_without_factor:
            factor_expr = "CAST(factor AS DOUBLE)"
        else:
            no_factor_codes_sql = ", ".join(_sql_string(code) for code in codes_without_factor)
            factor_expr = (
                f"CASE WHEN {stock_code_expr} IN ({no_factor_codes_sql}) "
                "THEN 1.0 ELSE CAST(factor AS DOUBLE) END"
            )
        # DuckDB compares NaNs as equal. Normalize missing factors before deduplication.
        if "factor" in all_columns:
            factor_expr = f"NULLIF({factor_expr}, 'NaN'::DOUBLE)"
        paths_sql = _sql_path_list(filepaths)

        if freq_type == "5m":
            self.conn.execute(f"""
                CREATE OR REPLACE TEMPORARY TABLE _price_stage_raw AS
                SELECT
                    {stock_code_expr} AS stock_code,
                    CAST(date AS TIMESTAMP) AS date,
                    CAST(open AS DOUBLE) AS open,
                    CAST(close AS DOUBLE) AS close,
                    CAST(high AS DOUBLE) AS high,
                    CAST(low AS DOUBLE) AS low,
                    CAST(volume AS BIGINT) AS volume,
                    CAST(money AS DOUBLE) AS money,
                    {factor_expr} AS factor
                FROM read_csv({paths_sql},
                    header=true,
                    auto_detect=true,
                    union_by_name=true,
                    ignore_errors=false,
                    filename=true
                )
                WHERE date IS NOT NULL
            """)
        else:
            paused_expr = (
                "CAST(paused AS INTEGER)"
                if "paused" in all_columns
                else "NULL"
            )
            high_limit_expr = (
                "CAST(high_limit AS DOUBLE)"
                if "high_limit" in all_columns
                else "NULL"
            )
            low_limit_expr = (
                "CAST(low_limit AS DOUBLE)"
                if "low_limit" in all_columns
                else "NULL"
            )
            pre_close_expr = (
                "CAST(pre_close AS DOUBLE)"
                if "pre_close" in all_columns
                else "NULL"
            )
            self.conn.execute(f"""
                CREATE OR REPLACE TEMPORARY TABLE _price_stage_raw AS
                SELECT
                    {stock_code_expr} AS stock_code,
                    CAST(date AS DATE) AS date,
                    CAST(open AS DOUBLE) AS open,
                    CAST(close AS DOUBLE) AS close,
                    CAST(high AS DOUBLE) AS high,
                    CAST(low AS DOUBLE) AS low,
                    CAST(volume AS DOUBLE) AS volume,
                    CAST(money AS DOUBLE) AS money,
                    {paused_expr} AS paused,
                    {high_limit_expr} AS high_limit,
                    {low_limit_expr} AS low_limit,
                    {pre_close_expr} AS pre_close,
                    {factor_expr} AS factor
                FROM read_csv({paths_sql},
                    header=true,
                    auto_detect=true,
                    union_by_name=true,
                    ignore_errors=false,
                    filename=true
                )
                WHERE date IS NOT NULL
            """)

        payload_cols = ["open", "close", "high", "low", "volume", "money"]
        if freq_type != "5m":
            payload_cols.extend(["paused", "high_limit", "low_limit", "pre_close"])
        payload_cols.append("factor")

        # SQL NULL stays unknown, while IEEE NaN and either infinity fail the batch.
        invalid = " OR ".join(f"NOT isfinite({col})" for col in payload_cols)
        bad_key = self.conn.execute(f"""
            SELECT stock_code, date FROM _price_stage_raw
            WHERE {invalid}
            LIMIT 1
        """).fetchone()
        if bad_key:
            raise ValueError(f"Non-finite price payload for {bad_key[0]} at {bad_key[1]}")

        payload_expr = "struct_pack(" + ", ".join(
            f"{col} := {col}" for col in payload_cols
        ) + ")"
        conflicts = self.conn.execute(f"""
            SELECT COUNT(*) FROM (
                SELECT stock_code, date
                FROM _price_stage_raw
                GROUP BY stock_code, date
                HAVING COUNT(DISTINCT {payload_expr}) > 1
            )
        """).fetchone()[0]
        if conflicts:
            raise ValueError(
                f"Conflicting price payloads for {conflicts} duplicate (stock_code, date) key(s)"
            )

        self.conn.execute("""
            CREATE OR REPLACE TEMPORARY TABLE _price_stage AS
            SELECT * EXCLUDE (rn)
            FROM (
                SELECT *,
                    row_number() OVER (
                        PARTITION BY stock_code, date
                        ORDER BY stock_code
                    ) AS rn
                FROM _price_stage_raw
            )
            WHERE rn = 1
        """)

        counts = dict(self.conn.execute("""
            SELECT stock_code, COUNT(*)::INTEGER
            FROM _price_stage
            GROUP BY stock_code
        """).fetchall())
        missing_records = sorted(expected_codes - counts.keys())
        if missing_records:
            raise ValueError(
                "Price CSV files produced no valid records: " + ", ".join(missing_records)
            )
        total_records = sum(counts.values())

        self.conn.execute(f"""
            DELETE FROM {table_name}
            USING _price_stage
            WHERE {table_name}.stock_code = _price_stage.stock_code
              AND {table_name}.date = _price_stage.date
        """)
        target_columns = "stock_code, date, open, close, high, low, volume, money"
        if freq_type != "5m":
            target_columns += ", paused, high_limit, low_limit, pre_close"
        target_columns += ", factor"
        self.conn.execute(f"""
            INSERT INTO {table_name} ({target_columns})
            SELECT * FROM _price_stage
        """)
        return total_records, counts
            
    @atomic_import
    def import_directory(
        self,
        freq_type: str,
        directory: str,
        table_name: str
    ) -> Tuple[int, int, int]:
        """
        Import all CSV files from a directory.
        
        Args:
            freq_type: '5m' or 'daily'
            directory: Source directory path
            table_name: Target table name
            
        Returns:
            Tuple of (total_files, successful_files, total_records)
        """
        if not os.path.isdir(directory):
            print(f"Directory {directory} does not exist, skipping.")
            return 0, 0, 0
            
        print(f"\n{'='*60}")
        print(f"Processing {freq_type} data from {directory}")
        print(f"{'='*60}")
        
        imported_files = self.get_imported_files()
        
        total_files = 0
        successful_files = 0
        total_records = 0
        start_time = time.time()
        
        csv_files = sorted([
            f for f in os.listdir(directory)
            if f.lower().endswith('.csv') 
            and not f.startswith('.') 
            and not f.startswith('~')
        ])
        
        duplicate_codes = sorted(
            code for code, count in Counter(
                os.path.splitext(name)[0] for name in csv_files
            ).items() if count > 1
        )
        if duplicate_codes:
            raise ValueError(
                "Ambiguous CSV filenames for stock code(s): " + ", ".join(duplicate_codes)
            )

        pending_files = []
        for i, fname in enumerate(csv_files):
            total_files += 1
            file_key = f"{freq_type}/{fname}"
            
            # Skip already imported files
            if file_key in imported_files:
                if (i + 1) % 100 == 0:
                    print(f"Skipped {i + 1} already imported files...")
                continue

            pending_files.append(fname)

        self._validate_csv_headers([
            os.path.join(directory, fname) for fname in pending_files
        ])

        for start in range(0, len(pending_files), BULK_BATCH_SIZE):
            batch_names = pending_files[start:start + BULK_BATCH_SIZE]
            batch_paths = [os.path.join(directory, fname) for fname in batch_names]
            try:
                records, counts = self._bulk_import_batch(
                    batch_paths, table_name, freq_type
                )
                if records > 0:
                    total_records += records
                    for fname in batch_names:
                        stock_code = os.path.splitext(fname)[0]
                        record_count = counts.get(stock_code, 0)
                        if record_count > 0:
                            successful_files += 1
                            self.mark_file_imported(
                                f"{freq_type}/{fname}", record_count
                            )

                processed = min(start + len(batch_names), len(pending_files))
                elapsed = time.time() - start_time
                rate = total_records / max(1, elapsed)
                print(f"Progress: {processed}/{len(pending_files)} pending files "
                      f"({len(csv_files)} total), {total_records:,} records, "
                      f"{rate:.0f} records/sec")
                          
            except KeyboardInterrupt:
                print("\nInterrupted. Database changes will be rolled back.")
                raise
            except Exception as e:
                print(f"Error processing batch starting at {batch_names[0]}: {e}")
                self.import_failed = True
                break
                
        return total_files, successful_files, total_records
        
    @published_parquet
    def export_to_parquet(self, table_name: str, partition_by: List[str] = None):
        """
        Export a table to Parquet format with optional partitioning.
        
        Args:
            table_name: Table to export
            partition_by: Columns to partition by (e.g., ['year', 'month'])
        """
        if not self.export_parquet:
            return
            
        print(f"\nExporting {table_name} to Parquet...")
        
        output_path = self.parquet_dir / table_name
        output_path.mkdir(parents=True, exist_ok=True)
        reset_parquet_dataset(output_path)
        output_sql = str(output_path).replace("'", "''")
        
        try:
            if partition_by:
                partition_cols = ", ".join(partition_by)
                
                # Add partition columns
                self.conn.execute(f"""
                    COPY (
                        SELECT *,
                            EXTRACT(YEAR FROM date)::INTEGER as year,
                            EXTRACT(MONTH FROM date)::INTEGER as month
                        FROM {table_name}
                    )
                    TO '{output_sql}'
                    (FORMAT PARQUET, PARTITION_BY ({partition_cols}), 
                     COMPRESSION ZSTD, OVERWRITE_OR_IGNORE)
                """)
            else:
                self.conn.execute(f"""
                    COPY {table_name}
                    TO '{output_sql}/data.parquet'
                    (FORMAT PARQUET, COMPRESSION ZSTD)
                """)
                
            print(f"Exported to {output_path}")
            
        except Exception as e:
            print(f"Error exporting {table_name} to Parquet: {e}")
            raise
            
    def run_import(
        self,
        data_dir_5m: Optional[str] = None,
        data_dir_daily: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run the full import process.
        
        Args:
            data_dir_5m: Directory containing 5-minute CSV files
            data_dir_daily: Directory containing daily CSV files
            
        Returns:
            Dictionary with import statistics
        """
        start_time = time.time()
        default_root = resolve_source_path('price_data')
        data_dir_5m = data_dir_5m if data_dir_5m is not None else str(default_root / '5m')
        data_dir_daily = data_dir_daily if data_dir_daily is not None else str(default_root / 'daily')
        
        source_dirs = [Path(data_dir_daily), Path(data_dir_5m)]
        if not any(path.is_dir() for path in source_dirs):
            raise FileNotFoundError("No price input directory exists: " + ", ".join(map(str, source_dirs)))
        if not any(
            path.is_dir() and any(
                child.is_file() and child.suffix.lower() == ".csv" and not child.name.startswith((".", "~"))
                for child in path.iterdir()
            )
            for path in source_dirs
        ):
            raise ValueError("No price CSV files found in configured input directories")

        try:
            self.connect()
            self.init_tables()
        
            stats = {
                'daily': {'total': 0, 'success': 0, 'records': 0},
                '5m': {'total': 0, 'success': 0, 'records': 0},
            }
        
            # Import daily data first (smaller)
            total, success, records = self.import_directory(
                'daily', data_dir_daily, 'price_data_daily'
            )
            stats['daily'] = {'total': total, 'success': success, 'records': records}
        
            # Import 5-minute data
            total, success, records = self.import_directory(
                '5m', data_dir_5m, 'price_data_5m'
            )
            stats['5m'] = {'total': total, 'success': success, 'records': records}

            if self.import_failed:
                raise RuntimeError("One or more price import batches failed")
        
            # Create indices
            self.create_indices()
        
            # Export to Parquet if enabled
            if self.export_parquet:
                self.export_to_parquet('price_data_daily', ['year', 'month'])
                self.export_to_parquet('price_data_5m', ['year', 'month'])
            
            elapsed = time.time() - start_time

            # Print summary
            print("\n" + "="*60)
            print("Import Summary")
            print("="*60)
            print(f"Daily data: {stats['daily']['success']}/{stats['daily']['total']} files, "
                  f"{stats['daily']['records']:,} records")
            print(f"5m data:    {stats['5m']['success']}/{stats['5m']['total']} files, "
                  f"{stats['5m']['records']:,} records")
            print(f"Total time: {elapsed:.1f}s")
            print(f"Database:   {self.db_path}")
            if self.export_parquet:
                print(f"Parquet:    {self.parquet_dir}")
            
            return stats
        finally:
            self.close()


def main():
    parser = argparse.ArgumentParser(
        description="Import price data to DuckDB database"
    )
    parser.add_argument(
        "--db-path", "--db",
        type=str,
        default=None,
        help=f"Path to DuckDB database file (default: {DEFAULT_DB_PATH})"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=f"Root directory containing price data (default: {DEFAULT_DATA_DIR})"
    )
    parser.add_argument(
        "--export-parquet",
        action="store_true",
        help="Also export data to Parquet format"
    )
    parser.add_argument(
        "--parquet-dir",
        type=str,
        default=DEFAULT_PARQUET_DIR,
        help=f"Directory for Parquet exports (default: {DEFAULT_PARQUET_DIR})"
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default=None,
        help="DuckDB memory_limit (overrides ALPHAKILN_DUCKDB_MEMORY_LIMIT)"
    )
    
    args = parser.parse_args()
    
    if not DUCKDB_AVAILABLE:
        print("Error: duckdb is required. Install with: pip install duckdb")
        return 1

    data_dir = args.data_dir or str(resolve_source_path("price_data"))
    data_dir_5m = os.path.join(data_dir, '5m')
    data_dir_daily = os.path.join(data_dir, 'daily')
    
    importer = DuckDBPriceImporter(
        db_path=args.db_path,
        parquet_dir=args.parquet_dir,
        export_parquet=args.export_parquet,
        memory_limit=args.memory_limit,
    )
    
    try:
        importer.run_import(
            data_dir_5m=data_dir_5m,
            data_dir_daily=data_dir_daily
        )
        return 0
    except KeyboardInterrupt:
        print("\nImport interrupted. Progress has been saved.")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
