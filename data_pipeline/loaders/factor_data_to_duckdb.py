#!/usr/bin/env python3
"""
factor_data_to_duckdb.py - Import factor data to DuckDB + Parquet

This script imports factor data from CSV files to DuckDB database with optional
Parquet export. It mirrors the interface of factor_data_to_database.py but uses
DuckDB as the backend for improved analytical query performance.

Usage:
    python data_pipeline/loaders/factor_data_to_duckdb.py
    
    # Or with custom paths:
    python data_pipeline/loaders/factor_data_to_duckdb.py --db-path data/duckdb/factor_database.duckdb --csv-dir /path/to/stock_data/
    
    # Export to Parquet as well:
    python data_pipeline/loaders/factor_data_to_duckdb.py --export-parquet

Features:
    - Handles mixed numeric and text columns automatically
    - Deduplicates data by (stock_code, date)
    - Supports partitioned Parquet export
    - Much faster than SQLite for large datasets
"""

import os
import argparse
import csv
import re
from datetime import datetime
from collections import Counter
from contextlib import ExitStack
import glob
import time
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase
from typing import List, Optional, Dict, Any, Tuple

from data_pipeline.loaders._path_defaults import (
    guard_loader_write_target,
    resolve_loader_memory_limit,
    resolve_loader_write_db_path,
    resolve_source_path,
)
from data_pipeline.loaders._transactions import atomic_import
from data_pipeline.loaders.schema_registry import build_factor_data_ddl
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
    import numpy as np
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas/numpy not available")


# Default paths
DEFAULT_DB_PATH = resolve_loader_write_db_path('factor_database.duckdb')
DEFAULT_PARQUET_DIR = './data/duckdb/parquet'
DEFAULT_CSV_DIR = str(resolve_source_path('stock_data'))
BULK_BATCH_SIZE = 32
REQUIRED_FACTOR_COLUMNS = {"date"}
RESERVED_FACTOR_COLUMNS = {"code", "stock_code", "filename", "rn"}
# DuckDB trims Unicode space separators (Zs) from CSV headers, but not tabs.
_CSV_SPACES = " \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_ASCII_LOWER = str.maketrans(ascii_uppercase, ascii_lowercase)
DATE_FORMATS = (
    ('\\d{4}-\\d{2}-\\d{2}', '%Y-%m-%d'),
    ('\\d{4}/\\d{2}/\\d{2}', '%Y/%m/%d'),
    ('\\d{8}', '%Y%m%d'),
    ('\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}:\\d{2}', '%Y-%m-%d %H:%M:%S'),
    ('\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}:\\d{2}\\.\\d{1,6}', '%Y-%m-%d %H:%M:%S.%f'),
    ('\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}', '%Y-%m-%dT%H:%M:%S'),
    ('\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}\\.\\d{1,6}', '%Y-%m-%dT%H:%M:%S.%f'),
)


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_path_list(paths: List[str]) -> str:
    return "[" + ", ".join(_sql_string(path) for path in paths) + "]"


def _column_key(name: str) -> str:
    """DuckDB identifiers compare case-insensitively only for ASCII letters."""
    return name.translate(_ASCII_LOWER)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _factor_projection(name: str, dtype: str) -> str:
    """Normalize missing values before comparing source payloads."""
    col = _quote_ident(name)
    message = _sql_string(f"infinite factor value in {name}")
    if dtype == "DATE" or dtype.startswith("TIMESTAMP"):
        # DuckDB can infer an all-infinity CSV column as a date.
        return f"CASE WHEN isinf({col}) THEN error({message}) ELSE {col} END AS {col}"
    if dtype not in {"DOUBLE", "FLOAT", "VARCHAR"}:
        return col

    number = f"TRY_CAST({col} AS DOUBLE)" if dtype == "VARCHAR" else col
    missing = f"isnan({number})"
    if dtype == "VARCHAR":
        missing += f" OR upper(trim({col})) IN ('', 'NULL')"
    return (
        f"CASE WHEN isinf({number}) THEN error({message}) "
        f"WHEN {missing} THEN NULL ELSE {col} END AS {col}"
    )


class DuckDBFactorImporter:
    """Import factor data from CSV files to DuckDB"""
    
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
            
    def _detect_schema_from_csvs(self, csv_files: List[str]) -> Dict[str, str]:
        """
        Detect schema by sampling CSV files.
        
        Args:
            csv_files: List of CSV file paths
            
        Returns:
            Dict mapping column names to DuckDB types
        """
        if not PANDAS_AVAILABLE:
            return {}
            
        # Sample up to 10 files
        sample_files = csv_files[:10]
        all_columns = {}
        numeric_columns = set()
        
        for filepath in sample_files:
            try:
                df = pd.read_csv(filepath, nrows=100)
                
                for col in df.columns:
                    name = col.strip(_CSV_SPACES)
                    key = _column_key(name)
                    all_columns.setdefault(key, name)
                    if df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                        numeric_columns.add(key)
            except Exception:
                continue
                
        # Build schema
        schema = {}
        for key, col in all_columns.items():
            if key == "date":
                continue
            if key in numeric_columns:
                schema[col] = 'DOUBLE'
            else:
                schema[col] = 'VARCHAR'
                
        return schema
        
    def init_factor_table(self, schema: Dict[str, str] = None):
        """
        Initialize factor_data table.
        
        Args:
            schema: Optional schema dict (column -> type)
        """
        if not self.conn:
            self.connect()
            
        # Check if table exists
        result = self.conn.execute("""
            SELECT COUNT(*) FROM information_schema.tables 
            WHERE table_name = 'factor_data'
              AND table_catalog = current_database()
              AND table_schema = current_schema()
        """).fetchone()
        
        if result[0] > 0:
            print("factor_data table already exists")
            return
            
        # Build CREATE TABLE statement
        self.conn.execute(build_factor_data_ddl(schema))
            
        print("factor_data table initialized")

    def _validate_csv_headers(self, csv_files: List[str]) -> Dict[str, set[str]]:
        """Keep each file's declared columns before union_by_name fills gaps."""
        headers = {}
        invalid = []
        for filepath in csv_files:
            try:
                with open(filepath, newline="", encoding="utf-8-sig") as handle:
                    header = next(csv.reader(handle), [])
                    columns = [_column_key(column.strip(_CSV_SPACES)) for column in header]
            except (OSError, UnicodeDecodeError, csv.Error) as exc:
                invalid.append(f"{os.path.basename(filepath)} unreadable ({exc})")
                continue
            # Reject ambiguous identities before pandas and DuckDB rename them differently.
            duplicates = sorted(name for name, count in Counter(columns).items() if name and count > 1)
            if duplicates:
                invalid.append(f"{os.path.basename(filepath)} duplicate column(s): {', '.join(duplicates)}")
            if not columns or any(not name.strip() for name in columns):
                invalid.append(f"{os.path.basename(filepath)} empty column name")
            reserved = sorted(RESERVED_FACTOR_COLUMNS.intersection(columns))
            if reserved:
                invalid.append(f"{os.path.basename(filepath)} reserved column(s): {', '.join(reserved)}")
            headers[filepath] = set(columns)
            missing = sorted(REQUIRED_FACTOR_COLUMNS - headers[filepath])
            if missing:
                invalid.append(
                    f"{os.path.basename(filepath)} missing {', '.join(missing)}"
                )
        if invalid:
            raise ValueError("Invalid factor CSV header(s): " + "; ".join(invalid))
        return headers
        
    @atomic_import
    def import_csv_files(self, csv_dir: str) -> Tuple[int, int, int]:
        """
        Import all CSV files from directory to factor_data table.
        
        This uses DuckDB's native CSV reading and handles schema evolution
        automatically.
        
        Args:
            csv_dir: Directory containing CSV files (one per stock)
            
        Returns:
            Tuple of (total_files, successful_files, total_records)
        """
        if not self.conn:
            self.connect()
            
        if not os.path.isdir(csv_dir):
            raise FileNotFoundError(f"Factor CSV directory not found: {csv_dir}")
        csv_files = sorted(
            path for path in glob.glob(os.path.join(csv_dir, "*.csv"))
            if not os.path.basename(path).startswith((".", "~"))
        )
        if not csv_files:
            raise ValueError(f"No factor CSV files found in {csv_dir}")
        headers = self._validate_csv_headers(csv_files)
        # Validate raw text without changing DuckDB's existing inferred/stored values.
        valid_dates = set()
        for filepath in csv_files:
            with open(filepath, newline="", encoding="utf-8-sig") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                date_column = next(
                    i for i, name in enumerate(header) if _column_key(name.strip(_CSV_SPACES)) == "date"
                )
                for row_number, row in enumerate(reader, start=2):
                    value = row[date_column].strip() if len(row) > date_column else ""
                    if not value or value in valid_dates:
                        continue
                    for pattern, date_format in DATE_FORMATS:
                        if re.fullmatch(pattern, value):
                            try:
                                datetime.strptime(value, date_format)
                            except ValueError:
                                continue
                            valid_dates.add(value)
                            break
                    else:
                        raise ValueError(
                            f"Invalid nonempty date in {os.path.basename(filepath)} row {row_number}"
                        )
            
        print(f"\n{'='*60}")
        print(f"Importing {len(csv_files)} CSV files from {csv_dir}")
        print(f"{'='*60}")
        
        # Detect schema from sample files
        print("Detecting schema from sample files...")
        schema = self._detect_schema_from_csvs(csv_files)
        print(f"Detected {len(schema)} columns")
        
        # Initialize table with detected schema
        self.init_factor_table(schema)
        
        total_files = 0
        successful_files = 0
        total_records = 0
        start_time = time.time()
        
        visible_csv_files = csv_files
        total_files = len(csv_files)

        for start in range(0, len(visible_csv_files), BULK_BATCH_SIZE):
            batch = visible_csv_files[start:start + BULK_BATCH_SIZE]
            try:
                paths_sql = _sql_path_list(batch)
                self.conn.execute(f"""
                    CREATE OR REPLACE TEMPORARY TABLE _factor_raw AS
                    SELECT *
                    FROM read_csv({paths_sql},
                        header=true,
                        delim=',',
                        auto_detect=true,
                        union_by_name=true,
                        filename=true,
                        ignore_errors=false
                    )
                """)

                raw_types = {
                    row[0]: row[1] for row in self.conn.execute("DESCRIBE _factor_raw").fetchall()
                }
                declared = set().union(*(headers[path] for path in batch))
                if {_column_key(col) for col in raw_types} != declared | {"filename"}:
                    raise ValueError("DuckDB projection does not match factor CSV headers")
                factor_cols = [col for col in raw_types if _column_key(col) not in {"date", "filename"}]
                select_cols = ",\n                        ".join(
                    _factor_projection(col, raw_types[col]) for col in factor_cols
                )
                trailing_cols = ",\n                        " + select_cols if select_cols else ""
                # Materialize every factor projection before discarding undated rows.
                self.conn.execute(f"""
                    CREATE OR REPLACE TEMPORARY TABLE _factor_stage_raw AS
                    SELECT
                        regexp_extract(filename, '([^/]+)\\.csv$', 1) AS stock_code,
                        CAST(date AS VARCHAR) AS date
                        {trailing_cols}
                    FROM _factor_raw
                """)
                dropped = self.conn.execute("""
                    DELETE FROM _factor_stage_raw WHERE date IS NULL OR TRIM(date) = ''
                """).fetchone()[0]
                if dropped:
                    print(f"Dropped {dropped} rows with missing or empty date")
                if factor_cols:
                    payload = "struct_pack(" + ", ".join(
                        f"{_quote_ident(col)} := {_quote_ident(col)}" for col in factor_cols
                    ) + ")"
                    conflicts = self.conn.execute(f"""
                        SELECT count(*) FROM (
                            SELECT stock_code, date FROM _factor_stage_raw
                            GROUP BY stock_code, date
                            HAVING count(DISTINCT {payload}) > 1
                        )
                    """).fetchone()[0]
                    if conflicts:
                        raise ValueError(f"Conflicting factor payloads for {conflicts} duplicate keys")
                self.conn.execute("""
                    CREATE OR REPLACE TEMPORARY TABLE _factor_stage AS
                    SELECT * EXCLUDE (rn)
                    FROM (
                        SELECT *,
                            row_number() OVER (
                                PARTITION BY stock_code, date
                                ORDER BY stock_code
                            ) AS rn
                        FROM _factor_stage_raw
                    )
                    WHERE rn = 1
                """)

                expected_codes = {
                    os.path.splitext(os.path.basename(filepath))[0] for filepath in batch
                }
                imported_codes = {
                    row[0] for row in self.conn.execute(
                        "SELECT DISTINCT stock_code FROM _factor_stage"
                    ).fetchall()
                }
                missing_records = sorted(expected_codes - imported_codes)
                if missing_records:
                    raise ValueError(
                        "Factor CSV files produced no valid records: "
                        + ", ".join(missing_records)
                    )

                duplicates = self.conn.execute("""
                    SELECT stock_code, date, count(*)
                    FROM factor_data SEMI JOIN _factor_stage USING (stock_code, date)
                    GROUP BY stock_code, date HAVING count(*) > 1
                    ORDER BY stock_code, date LIMIT 5
                """).fetchall()
                if duplicates:
                    raise ValueError(f"Historical duplicate factor keys (stock_code, date, count): {duplicates}")

                existing_cols = {
                    _column_key(row[0]) for row in self.conn.execute("DESCRIBE factor_data").fetchall()
                }
                # Add new columns to factor_data if needed
                for col in factor_cols:
                    if _column_key(col) not in existing_cols:
                        raw_type = raw_types.get(col, "VARCHAR").upper()
                        dtype = (
                            "DOUBLE"
                            if any(token in raw_type for token in (
                                "INT", "DOUBLE", "FLOAT", "DECIMAL", "HUGEINT"
                            ))
                            else "VARCHAR"
                        )
                        self.conn.execute(
                            f"ALTER TABLE factor_data ADD COLUMN {_quote_ident(col)} {dtype}"
                        )

                # Only explicit NULL clears a value. Absent columns retain their prior values.
                target_cols = [row[0] for row in self.conn.execute("DESCRIBE factor_data").fetchall()]
                for filepath in batch:
                    file_factors = [col for col in factor_cols if _column_key(col) in headers[filepath]]
                    insert_cols = ["stock_code", "date", *file_factors]
                    present_columns = {_column_key(col) for col in insert_cols}
                    missing_cols = [col for col in target_cols if _column_key(col) not in present_columns]
                    code = os.path.splitext(os.path.basename(filepath))[0]
                    # Snapshot absent values before replacing the validated keys.
                    projection = ", ".join(
                        f"s.{_quote_ident(col)}" for col in insert_cols
                    )
                    join = ""
                    if missing_cols:
                        projection += ", " + ", ".join(
                            f"previous.{_quote_ident(col)}" for col in missing_cols
                        )
                        join = ("LEFT JOIN factor_data previous "
                                "ON previous.stock_code = s.stock_code AND previous.date = s.date")
                    cols_str = ", ".join(_quote_ident(col) for col in insert_cols + missing_cols)
                    self.conn.execute(f"""
                        CREATE OR REPLACE TEMPORARY TABLE _factor_replacement AS
                        SELECT {projection} FROM _factor_stage s {join}
                        WHERE s.stock_code = ?
                    """, [code])
                    self.conn.execute("""
                        DELETE FROM factor_data USING _factor_replacement
                        WHERE factor_data.stock_code = _factor_replacement.stock_code
                          AND factor_data.date = _factor_replacement.date
                    """)
                    self.conn.execute(f"""
                        INSERT INTO factor_data ({cols_str})
                        SELECT {cols_str} FROM _factor_replacement
                    """)

                # Get row count
                count_result = self.conn.execute("""
                    SELECT COUNT(*) FROM _factor_stage
                """).fetchone()
                records = count_result[0] if count_result else 0
                
                total_records += records
                successful_files += len(batch)

                processed = min(start + len(batch), len(visible_csv_files))
                elapsed = time.time() - start_time
                rate = total_records / max(1, elapsed)
                print(f"Progress: {processed}/{len(visible_csv_files)} files, "
                      f"{total_records:,} records, "
                      f"{rate:.0f} records/sec")
                          
            except KeyboardInterrupt:
                print("\nInterrupted. Database changes will be rolled back.")
                raise
            except Exception as e:
                print(f"Error processing batch starting at "
                      f"{os.path.basename(batch[0])}: {e}")
                self.import_failed = True
                raise
                
        elapsed = time.time() - start_time
        print(f"\nImported {successful_files}/{total_files} files, "
              f"{total_records:,} records in {elapsed:.1f}s")
              
        return total_files, successful_files, total_records
        
    def create_indices(self):
        """Create indices for faster queries"""
        print("Creating indices...")
        
        try:
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_factor_date 
                ON factor_data(date)
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_factor_stock 
                ON factor_data(stock_code)
            """)
            print("Indices created successfully")
        except Exception as e:
            print(f"Warning: Index creation issue: {e}")
            
    @published_parquet(dataset='factor_data')
    def export_to_parquet(self):
        """Export factor_data to Parquet format"""
        if not self.export_parquet:
            return
            
        print("\nExporting factor_data to Parquet...")
        
        output_path = self.parquet_dir / "factor_data"
        output_path.mkdir(parents=True, exist_ok=True)
        reset_parquet_dataset(output_path)
        output_sql = str(output_path).replace("'", "''")
        
        try:
            self.conn.execute(f"""
                COPY (
                    SELECT *,
                        CAST(EXTRACT(YEAR FROM TRY_CAST(date AS DATE)) AS INTEGER) as year,
                        CAST(EXTRACT(MONTH FROM TRY_CAST(date AS DATE)) AS INTEGER) as month
                    FROM factor_data
                    WHERE date IS NOT NULL
                )
                TO '{output_sql}'
                (FORMAT PARQUET, PARTITION_BY (year, month), 
                 COMPRESSION ZSTD, OVERWRITE_OR_IGNORE)
            """)
            print(f"Exported to {output_path}")
        except Exception as e:
            print(f"Error exporting to Parquet: {e}")
            raise
            
    def run_import(self, csv_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the full import process.
        
        Args:
            csv_dir: Directory containing CSV files
            
        Returns:
            Dictionary with import statistics
        """
        resolved_csv_dir = csv_dir if csv_dir is not None else str(resolve_source_path('stock_data'))
        source_dir = Path(resolved_csv_dir)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Factor CSV directory not found: {source_dir}")
        if not any(
            path.is_file() and path.suffix == ".csv"
            and not path.name.startswith((".", "~"))
            for path in source_dir.iterdir()
        ):
            raise ValueError(f"No factor CSV files found in {source_dir}")

        try:
            self.connect()

            total, success, records = self.import_csv_files(resolved_csv_dir)

            if self.import_failed:
                raise RuntimeError("One or more factor import batches failed")

            self.create_indices()

            if self.export_parquet:
                self.export_to_parquet()

            stats = {
                'total_files': total,
                'successful_files': success,
                'total_records': records,
                'database': str(self.db_path)
            }

            print("\n" + "="*60)
            print("Import Summary")
            print("="*60)
            print(f"Files:    {success}/{total}")
            print(f"Records:  {records:,}")
            print(f"Database: {self.db_path}")
            if self.export_parquet:
                print(f"Parquet:  {self.parquet_dir}")

            return stats
        finally:
            self.close()


def main():
    parser = argparse.ArgumentParser(
        description="Import factor data to DuckDB database"
    )
    parser.add_argument(
        "--db-path", "--db",
        type=str,
        default=None,
        help=f"Path to DuckDB database file (default: {DEFAULT_DB_PATH})"
    )
    parser.add_argument(
        "--csv-dir",
        type=str,
        default=None,
        help=f"Directory containing CSV files (default: {DEFAULT_CSV_DIR})"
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

    csv_dir = args.csv_dir or str(resolve_source_path("stock_data"))
    importer = DuckDBFactorImporter(
        db_path=args.db_path,
        parquet_dir=args.parquet_dir,
        export_parquet=args.export_parquet,
        memory_limit=args.memory_limit,
    )
    
    try:
        importer.run_import(csv_dir=csv_dir)
        return 0
    except KeyboardInterrupt:
        print("\nImport interrupted.")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
