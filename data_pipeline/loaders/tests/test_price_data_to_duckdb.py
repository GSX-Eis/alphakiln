"""
Unit tests for price_data_to_duckdb.py schema migration.

Tests:
- Factor column is created in new tables
- Factor column is added to existing tables via migration
- Existing data is preserved after migration
- Factor values are correctly imported from CSV

Requirements: 2.1, 2.4
"""

import tempfile
from pathlib import Path
from typing import Generator

import duckdb
import pytest

from data_pipeline.loaders.price_data_to_duckdb import DuckDBPriceImporter


@pytest.mark.parametrize("frequency", ["daily", "5m"])
@pytest.mark.parametrize("mode", ["single", "bulk"])
def test_import_preserves_unknown_and_zero_money(tmp_path, frequency, mode):
    csv_path = tmp_path / "000001.XSHE.csv"
    time_suffix = " 09:35:00" if frequency == "5m" else ""
    csv_path.write_text(
        "date,open,close,high,low,volume,money,paused,high_limit,low_limit,pre_close,factor\n"
        + "".join(
            f"2019-01-0{day}{time_suffix},10,10,11,9,100,{money},0,11,9,10,1\n"
            for day, money in enumerate(["", "0", "25"], start=2)
        )
    )
    table = "price_data_daily" if frequency == "daily" else "price_data_5m"
    importer = DuckDBPriceImporter(db_path=str(tmp_path / "money.duckdb"))
    try:
        importer.connect()
        importer.init_tables()
        if mode == "single":
            count = importer.import_csv_file(str(csv_path), table, frequency)
        else:
            count, _ = importer._bulk_import_batch([str(csv_path)], table, frequency)
        assert count == 3
        assert importer.conn.execute(
            f"SELECT money FROM {table} ORDER BY date"
        ).fetchall() == [(None,), (0.0,), (25.0,)]
    finally:
        importer.close()


@pytest.mark.parametrize("freq", ["daily", "5m"])
def test_nullable_factor_and_resumption_at_scale(tmp_path, freq):
    """NERE-3799 (I2/I4/I7): preserve the suspension and Monday resumption at every scale."""
    table = f"price_data_{freq}"
    days = ["2024-01-04", "2024-01-05", "2024-01-08"]
    stamps = [d + " 09:35:00" if freq == "5m" else d for d in days]
    scales = [n / 100 for n in range(1, 11)] + list(range(1, 11))
    for i, k in enumerate(scales):
        rows = ["date,open,close,high,low,volume,money,paused,factor"]
        for stamp, price, volume, factor in zip(stamps, (10, 10, 12), (2520, 0, 2520), ("2", "NaN", "")):
            p = price * k
            rows.append(f"{stamp},{p},{p},{p},{p},{round(volume / k)},{price * volume},{int(not volume)},{factor}")
        (tmp_path / f"A{i}.csv").write_text("\n".join(rows) + "\n")

    importer = DuckDBPriceImporter(str(tmp_path / "price.duckdb"))
    try:
        importer.init_tables()
        assert importer.import_directory(freq, str(tmp_path), table) == (20, 20, 60)
        for i, k in enumerate(scales):
            rows = importer.conn.execute(
                f"SELECT date, open, close, high, low, volume, money, factor FROM {table} "
                "WHERE stock_code = ? ORDER BY date", [f"A{i}"]
            ).fetchall()
            assert [str(row[0]) for row in rows] == stamps
            assert [row[7] for row in rows] == [2.0, None, None]
            for row, price, volume in zip(rows, (10, 10, 12), (2520, 0, 2520)):
                assert row[1:5] == pytest.approx([price * k] * 4)
                assert row[5] * k == pytest.approx(volume)
                assert row[6] == price * volume
        if freq == "daily":
            assert importer.conn.execute(
                "SELECT date::VARCHAR, paused, count(*) FROM price_data_daily GROUP BY ALL ORDER BY 1"
            ).fetchall() == list(zip(days, (0, 1, 0), (20, 20, 20)))
    finally:
        importer.close()


@pytest.mark.parametrize("field", ["high_limit", "low_limit", "pre_close"])
def test_nonfinite_daily_price_extension(tmp_path, field):
    path = tmp_path / "A.csv"
    path.write_text(
        f"date,open,close,high,low,volume,money,{field}\n"
        "2024-01-05,10,10,11,9,100,1000,\n"
        "2024-01-08,10,10,11,9,100,1000,NaN\n"
    )
    importer = DuckDBPriceImporter(str(tmp_path / "price.duckdb"))
    try:
        importer.init_tables()
        importer.conn.execute("BEGIN")
        with pytest.raises(ValueError, match="Non-finite"):
            importer.import_csv_file(str(path), "price_data_daily", "daily")
        importer.conn.execute("ROLLBACK")
        assert importer.conn.execute("SELECT count(*) FROM price_data_daily").fetchone() == (0,)
    finally:
        importer.close()


@pytest.fixture
def temp_db_path() -> Generator[Path, None, None]:
    """Create a temporary database file path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "test_factor.duckdb"


@pytest.fixture
def temp_csv_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for CSV files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


class TestFactorColumnCreation:
    """Test that factor column is created in new tables."""

    def test_new_table_has_factor_column(self, temp_db_path: Path) -> None:
        """Verify factor column exists in newly created price_data_daily table."""
        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()
        importer.init_tables()

        # Check column exists
        result = importer.conn.execute("""
            SELECT column_name, data_type
            FROM information_schema.columns 
            WHERE table_name = 'price_data_daily' 
            AND column_name = 'factor'
        """).fetchone()

        assert result is not None, "factor column should exist in price_data_daily"
        assert result[0] == "factor"
        assert result[1].upper() == "DOUBLE"

        importer.close()

    def test_factor_column_is_nullable(self, temp_db_path: Path) -> None:
        """Verify factor column allows NULL values for backward compatibility."""
        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()
        importer.init_tables()

        # Insert a row without factor (should use default 1.0 from import logic)
        importer.conn.execute("""
            INSERT INTO price_data_daily 
            (stock_code, date, open, close, high, low, volume, money, paused, 
             high_limit, low_limit, pre_close, factor)
            VALUES ('000001.XSHE', '2024-01-01', 10.0, 10.5, 11.0, 9.5, 
                    1000000, 10500000, 0, 11.55, 9.45, 10.0, NULL)
        """)

        result = importer.conn.execute("""
            SELECT factor FROM price_data_daily WHERE stock_code = '000001.XSHE'
        """).fetchone()

        # NULL is allowed
        assert result[0] is None

        importer.close()


class TestSchemaMigration:
    """Test migration of existing tables to add factor column."""

    def test_migration_adds_factor_to_existing_table(self, temp_db_path: Path) -> None:
        """Verify migration adds factor column to existing table without it."""
        # Step 1: Create old schema without factor column
        conn = duckdb.connect(str(temp_db_path))
        conn.execute("""
            CREATE TABLE price_data_daily (
                stock_code VARCHAR,
                date DATE,
                open DOUBLE,
                close DOUBLE,
                high DOUBLE,
                low DOUBLE,
                volume DOUBLE,
                money DOUBLE,
                paused INTEGER,
                high_limit DOUBLE,
                low_limit DOUBLE,
                pre_close DOUBLE,
                PRIMARY KEY (stock_code, date)
            )
        """)

        # Insert test data
        conn.execute("""
            INSERT INTO price_data_daily VALUES 
            ('000001.XSHE', '2024-01-01', 10.0, 10.5, 11.0, 9.5, 
             1000000, 10500000, 0, 11.55, 9.45, 10.0)
        """)
        conn.close()

        # Step 2: Run importer which should trigger migration
        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()
        importer.init_tables()

        # Step 3: Verify factor column was added
        result = importer.conn.execute("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'price_data_daily' 
            AND column_name = 'factor'
        """).fetchone()

        assert result is not None, "factor column should be added by migration"

        importer.close()

    def test_migration_preserves_existing_data(self, temp_db_path: Path) -> None:
        """Verify existing data is preserved after migration adds factor column."""
        # Step 1: Create old schema and insert data
        conn = duckdb.connect(str(temp_db_path))
        conn.execute("""
            CREATE TABLE price_data_daily (
                stock_code VARCHAR,
                date DATE,
                open DOUBLE,
                close DOUBLE,
                high DOUBLE,
                low DOUBLE,
                volume DOUBLE,
                money DOUBLE,
                paused INTEGER,
                high_limit DOUBLE,
                low_limit DOUBLE,
                pre_close DOUBLE,
                PRIMARY KEY (stock_code, date)
            )
        """)

        # Insert multiple test records
        test_data = [
            ("000001.XSHE", "2024-01-01", 10.0, 10.5, 11.0, 9.5, 1000000, 10500000, 0, 11.55, 9.45, 10.0),
            ("000002.XSHE", "2024-01-01", 20.0, 21.0, 22.0, 19.0, 2000000, 42000000, 0, 23.1, 18.9, 20.0),
            ("000001.XSHE", "2024-01-02", 10.5, 11.0, 11.5, 10.0, 1100000, 12100000, 0, 12.1, 9.9, 10.5),
        ]

        for row in test_data:
            conn.execute(
                "INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
        conn.close()

        # Step 2: Run migration
        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()
        importer.init_tables()

        # Step 3: Verify all data is preserved
        result = importer.conn.execute("""
            SELECT COUNT(*) FROM price_data_daily
        """).fetchone()
        assert result[0] == 3, "All 3 records should be preserved"

        # Verify specific values
        result = importer.conn.execute("""
            SELECT stock_code, date, close 
            FROM price_data_daily 
            ORDER BY stock_code, date
        """).fetchall()

        assert len(result) == 3
        assert result[0][0] == "000001.XSHE"
        assert result[0][2] == 10.5
        assert result[1][0] == "000001.XSHE"
        assert result[1][2] == 11.0
        assert result[2][0] == "000002.XSHE"
        assert result[2][2] == 21.0

        importer.close()

    def test_migration_is_idempotent(self, temp_db_path: Path) -> None:
        """Verify running migration multiple times doesn't cause errors."""
        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()

        # Run init_tables multiple times
        importer.init_tables()
        importer.init_tables()
        importer.init_tables()

        # Should still work correctly
        result = importer.conn.execute("""
            SELECT COUNT(*) 
            FROM information_schema.columns 
            WHERE table_name = 'price_data_daily' 
            AND column_name = 'factor'
        """).fetchone()

        assert result[0] == 1, "Should have exactly one factor column"

        importer.close()


class TestFactorImport:
    """Test that factor values are correctly imported from CSV."""

    def test_import_csv_with_factor(
        self, temp_db_path: Path, temp_csv_dir: Path
    ) -> None:
        """Verify factor values are imported from CSV files."""
        # Create test CSV with factor column
        csv_content = """date,open,close,high,low,volume,money,paused,high_limit,low_limit,pre_close,factor
2024-01-01,10.0,10.5,11.0,9.5,1000000,10500000,0,11.55,9.45,10.0,1.5
2024-01-02,10.5,11.0,11.5,10.0,1100000,12100000,0,12.1,9.9,10.5,1.5
2024-01-03,11.0,10.8,11.2,10.5,900000,9720000,0,12.1,9.9,11.0,1.5
"""
        csv_path = temp_csv_dir / "000001.XSHE.csv"
        csv_path.write_text(csv_content)

        # Import
        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()
        importer.init_tables()

        records = importer.import_csv_file(str(csv_path), "price_data_daily", "daily")

        assert records == 3, "Should import 3 records"

        # Verify factor values
        result = importer.conn.execute("""
            SELECT date, factor FROM price_data_daily 
            WHERE stock_code = '000001.XSHE'
            ORDER BY date
        """).fetchall()

        assert len(result) == 3
        for row in result:
            assert row[1] == 1.5, f"Factor should be 1.5, got {row[1]}"

        importer.close()

    def test_import_csv_without_factor_uses_default(
        self, temp_db_path: Path, temp_csv_dir: Path
    ) -> None:
        """Verify missing factor column defaults to 1.0."""
        # Create test CSV without factor column
        csv_content = """date,open,close,high,low,volume,money,paused,high_limit,low_limit,pre_close
2024-01-01,10.0,10.5,11.0,9.5,1000000,10500000,0,11.55,9.45,10.0
2024-01-02,10.5,11.0,11.5,10.0,1100000,12100000,0,12.1,9.9,10.5
"""
        csv_path = temp_csv_dir / "000002.XSHE.csv"
        csv_path.write_text(csv_content)

        # Import
        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()
        importer.init_tables()

        records = importer.import_csv_file(str(csv_path), "price_data_daily", "daily")

        assert records == 2, "Should import 2 records"

        # Verify factor defaults to 1.0
        result = importer.conn.execute("""
            SELECT date, factor FROM price_data_daily 
            WHERE stock_code = '000002.XSHE'
            ORDER BY date
        """).fetchall()

        assert len(result) == 2
        for row in result:
            assert row[1] == 1.0, f"Factor should default to 1.0, got {row[1]}"

        importer.close()

    def test_import_csv_with_null_factor_preserves_null(
        self, temp_db_path: Path, temp_csv_dir: Path
    ) -> None:
        """NERE-3773 (C2, I7): Explicit factor column empty cells stay NULL and fail PIT closed."""
        from utils.pit import apply_pit_adjustment

        initial_csv = (
            "date,open,close,high,low,volume,money,paused,high_limit,low_limit,pre_close,factor\n"
            "2024-01-01,10.0,10.0,11.0,9.5,1000000,10000000,0,11.55,9.45,10.0,2.0\n"
            "2024-01-02,10.0,10.0,11.0,9.5,1000000,10000000,0,11.55,9.45,10.0,2.0\n"
            "2024-01-03,10.0,10.0,11.0,9.5,1000000,10000000,0,11.55,9.45,10.0,2.0\n"
        )
        reimport_csv = (
            "date,open,close,high,low,volume,money,paused,high_limit,low_limit,pre_close,factor\n"
            "2024-01-01,10.0,10.0,11.0,9.5,1000000,10000000,0,11.55,9.45,10.0,2.0\n"
            "2024-01-02,10.0,10.0,11.0,9.5,1000000,10000000,0,11.55,9.45,10.0,\n"
            "2024-01-03,10.0,10.0,11.0,9.5,1000000,10000000,0,11.55,9.45,10.0,2.0\n"
        )
        csv_path = temp_csv_dir / "000003.XSHE.csv"
        csv_path.write_text(initial_csv, encoding="utf-8")

        importer = DuckDBPriceImporter(db_path=str(temp_db_path))
        importer.connect()
        try:
            importer.init_tables()
            assert importer.import_csv_file(str(csv_path), "price_data_daily", "daily") == 3
            csv_path.write_text(reimport_csv, encoding="utf-8")
            assert importer.import_csv_file(str(csv_path), "price_data_daily", "daily") == 3

            result = importer.conn.execute("""
                SELECT date, factor FROM price_data_daily
                WHERE stock_code = '000003.XSHE'
                ORDER BY date
            """).fetchall()
            assert [row[1] for row in result] == [2.0, None, 2.0]

            df = importer.conn.execute("""
                SELECT date, stock_code AS code, open, close, high, low, volume, money, factor
                FROM price_data_daily
                WHERE stock_code = '000003.XSHE'
                ORDER BY date
            """).df()
            with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
                apply_pit_adjustment(df)
        finally:
            importer.close()


@pytest.mark.parametrize("frequency", ["daily", "5m"])
@pytest.mark.parametrize("case", ["conflict_forward", "conflict_reverse", "identical_null_factor"])
def test_price_duplicate_conflict_raises_and_identical_dedups_nere3773(
    tmp_path: Path, frequency: str, case: str
) -> None:
    """NERE-3773 (C1, I2/I7): Conflicting duplicate (stock_code, date) fails closed; identical rows dedup."""
    table = "price_data_daily" if frequency == "daily" else "price_data_5m"
    ts = "2024-01-02" if frequency == "daily" else "2024-01-02 09:35:00"
    if frequency == "daily":
        header = "date,open,close,high,low,volume,money,paused,high_limit,low_limit,pre_close,factor\n"
        row_a = f"{ts},10,10.5,11,9.5,100,1050,0,11,9,10,\n"
        row_b = f"{ts},20,21.0,22,19.0,200,4200,0,22,18,20,2.0\n"
    else:
        header = "date,open,close,high,low,volume,money,factor\n"
        row_a = f"{ts},10,10.5,11,9.5,100,1050,\n"
        row_b = f"{ts},20,21.0,22,19.0,200,4200,2.0\n"

    rows = {
        "conflict_forward": [row_a, row_b],
        "conflict_reverse": [row_b, row_a],
        "identical_null_factor": [row_a, row_a],
    }[case]
    csv_path = tmp_path / "000001.XSHE.csv"
    csv_path.write_text(header + "".join(rows), encoding="utf-8")

    importer = DuckDBPriceImporter(db_path=str(tmp_path / f"dup_{frequency}_{case}.duckdb"))
    importer.connect()
    try:
        importer.init_tables()
        if case.startswith("conflict"):
            importer.conn.execute("BEGIN TRANSACTION")
            with pytest.raises(ValueError, match="Conflicting price payloads"):
                importer.import_csv_file(str(csv_path), table, frequency)
            importer.conn.execute("ROLLBACK")
            assert importer.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)
        else:
            assert importer.import_csv_file(str(csv_path), table, frequency) == 1
            assert importer.conn.execute(
                f"SELECT open, close, factor FROM {table}"
            ).fetchall() == [(10.0, 10.5, None)]
    finally:
        importer.close()


@pytest.mark.parametrize("frequency", ["daily", "5m"])
def test_price_mixed_batch_factor_semantics_nere3773(tmp_path: Path, frequency: str) -> None:
    """NERE-3773 (C2, I7): Mixed batch keeps 1.0 for no-factor CSV, NULL for blank cell, and explicit value."""
    from utils.pit import apply_pit_adjustment

    table = "price_data_daily" if frequency == "daily" else "price_data_5m"
    ts = ["2024-01-02", "2024-01-03", "2024-01-04"] if frequency == "daily" else [
        "2024-01-02 09:35:00",
        "2024-01-02 09:40:00",
        "2024-01-02 09:45:00",
    ]
    src_dir = tmp_path / frequency
    src_dir.mkdir()
    (src_dir / "000001.XSHE.csv").write_text(
        "date,open,close,high,low,volume,money\n"
        + "".join(f"{t},10,10,11,9,100,1000\n" for t in ts),
        encoding="utf-8",
    )
    (src_dir / "000002.XSHE.csv").write_text(
        "date,open,close,high,low,volume,money,factor\n"
        f"{ts[0]},10,10,11,9,100,1000,2.0\n"
        f"{ts[1]},10,10,11,9,100,1000,\n"
        f"{ts[2]},10,10,11,9,100,1000,2.0\n",
        encoding="utf-8",
    )
    (src_dir / "000003.XSHE.csv").write_text(
        "date,open,close,high,low,volume,money,factor\n"
        + "".join(f"{t},10,10,11,9,100,1000,2.0\n" for t in ts),
        encoding="utf-8",
    )

    importer = DuckDBPriceImporter(db_path=str(tmp_path / f"mixed_{frequency}.duckdb"))
    importer.connect()
    try:
        importer.init_tables()
        total_files, success_files, total_records = importer.import_directory(
            frequency, str(src_dir), table
        )
        assert (total_files, success_files, total_records) == (3, 3, 9)
        for code, expected in [
            ("000001.XSHE", [1.0, 1.0, 1.0]),
            ("000002.XSHE", [2.0, None, 2.0]),
            ("000003.XSHE", [2.0, 2.0, 2.0]),
        ]:
            rows = importer.conn.execute(
                f"SELECT factor FROM {table} WHERE stock_code = ? ORDER BY date",
                [code],
            ).fetchall()
            assert [row[0] for row in rows] == expected

        df_missing = importer.conn.execute(
            f"SELECT date, stock_code AS code, open, close, high, low, volume, money, factor "
            f"FROM {table} WHERE stock_code = '000002.XSHE' ORDER BY date"
        ).df()
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            apply_pit_adjustment(df_missing)
    finally:
        importer.close()


@pytest.mark.parametrize("freq", ["daily", "5m"])
def test_mixed_price_factor_header_case_nere3773(tmp_path: Path, freq: str) -> None:
    """NERE-3773 R1 P0 (C2/I7): Case-insensitive factor header detection in mixed batches."""
    from utils.pit import apply_pit_adjustment

    dates = ["2024-01-02", "2024-01-03"]
    if freq == "5m":
        dates = [f"{day} 09:35:00" for day in dates]
    header = "date,open,close,high,low,volume,money"
    a, b = [f"{day},10,10,11,9,100,1000" for day in dates]
    (tmp_path / "A.csv").write_text(f"{header},FACTOR\n{a},2\n{b},4\n", encoding="utf-8")
    (tmp_path / "B.csv").write_text(f"{header},factor\n{a},3\n", encoding="utf-8")
    (tmp_path / "C.csv").write_text(f"{header}\n{a}\n", encoding="utf-8")
    importer = DuckDBPriceImporter(db_path=str(tmp_path / "price.duckdb"))
    table = f"price_data_{freq}"
    try:
        importer.init_tables()
        assert importer.import_directory(freq, str(tmp_path), table) == (3, 3, 4)
        df_a = importer.conn.execute(
            f"SELECT * FROM {table} WHERE stock_code = 'A' ORDER BY date"
        ).df()
        assert df_a["factor"].tolist() == [2.0, 4.0]
        assert apply_pit_adjustment(df_a)["close"].tolist() == [5.0, 10.0]
        assert importer.conn.execute(
            f"SELECT stock_code, factor FROM {table} WHERE stock_code IN ('B', 'C') ORDER BY stock_code"
        ).fetchall() == [("B", 3.0), ("C", 1.0)]
    finally:
        importer.close()


@pytest.mark.parametrize("freq", ["daily", "5m"])
def test_imported_pit_return_scale_nere3773(tmp_path: Path, freq: str) -> None:
    """NERE-3773 R1 P1 (I7): Imported PIT returns stay scale-invariant across (k*P, V/k)."""
    from utils.pit import apply_pit_adjustment

    times = ["2024-01-02", "2024-01-03"]
    if freq == "5m":
        times = [f"{day} 09:35:00" for day in times]
    for k in (1.0, 3.7):
        src = tmp_path / f"scale_{k}"
        src.mkdir()
        header = "date,open,close,high,low,volume,money,factor\n"
        rows = [
            f"{ts},{10 * k},{10 * k},{11 * k},{9 * k},{round(370 / k)},3700,{factor}\n"
            for ts, factor in zip(times, (2, 4))
        ]
        (src / "A.csv").write_text(header + "".join(rows), encoding="utf-8")
        importer = DuckDBPriceImporter(db_path=str(src / "price.duckdb"))
        try:
            importer.init_tables()
            table = f"price_data_{freq}"
            assert importer.import_directory(freq, str(src), table) == (1, 1, 2)
            df = importer.conn.execute(f"SELECT * FROM {table} ORDER BY date").df()
            assert apply_pit_adjustment(df)["close"].pct_change().iloc[-1] == pytest.approx(
                1.0, abs=1e-12
            )
        finally:
            importer.close()


@pytest.mark.parametrize(
    ("bindings", "env_db", "expected_suffix"),
    [
        (None, None, "data/duckdb/factor_database_rebuild_2016_2025.duckdb"),
        ("{}", None, "data/duckdb/factor_database_rebuild_2016_2025.duckdb"),
        ("null", None, "data/duckdb/factor_database_rebuild_2016_2025.duckdb"),
        (None, "/env/input_override.duckdb", "/env/input_override.duckdb"),
        ('{"input_db": "/bound/input.duckdb"}', "/env/input_override.duckdb", "/bound/input.duckdb"),
    ],
)
def test_loader_and_config_path_defaults_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bindings: str | None,
    env_db: str | None,
    expected_suffix: str,
) -> None:
    """Path defaults resolve deterministically across bindings, env vars, and relative fallback."""
    from backtest_and_analysis import config as analysis_config
    from data_pipeline.loaders import _path_defaults
    from factor_mining.symbolic import data_loader as symbolic_loader

    for var in (
        "QUANT_DATA_BINDINGS",
        "QUANTATION_LOADER_DB_PATH",
        "QUANTATION_INPUT_DUCKDB_PATH",
        "QUANTATION_DATA_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)
    if bindings is not None:
        monkeypatch.setenv("QUANT_DATA_BINDINGS", bindings)
    if env_db is not None:
        monkeypatch.setenv("QUANTATION_INPUT_DUCKDB_PATH", env_db)

    resolved_loader_db = _path_defaults.resolve_input_duckdb_path()
    resolved_analysis_db = analysis_config.resolve_input_duckdb_path()
    if expected_suffix.startswith("/"):
        assert resolved_loader_db == expected_suffix
        assert resolved_analysis_db == expected_suffix
    else:
        assert resolved_loader_db == str(_path_defaults.PROJECT_ROOT / expected_suffix)
        assert resolved_analysis_db == str(_path_defaults.PROJECT_ROOT / "data/duckdb/input.duckdb")

    custom_root = tmp_path / "custom_root"
    monkeypatch.setenv("QUANTATION_DATA_ROOT", str(custom_root))
    assert _path_defaults.resolve_data_root() == custom_root
    assert _path_defaults.resolve_source_path("price_data") == custom_root / "price_data"
    assert analysis_config.CONFIG["factor_dir"] == str(_path_defaults.PROJECT_ROOT / "factors")
    for path_val in (
        analysis_config.CONFIG["factor_dir"],
        analysis_config.CONFIG["duckdb_path"],
        symbolic_loader._DUCKDB_TEMP_DIR,
    ):
        assert ("/" + "Volumes/") not in path_val
        assert ("/" + "Users/") not in path_val


def test_portfolio_loader_cli_honors_env_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit CLI --db/--source take precedence over QUANTATION_DATA_ROOT and bindings."""
    from contextlib import contextmanager
    import sys
    from types import SimpleNamespace
    from data_pipeline.loaders import portfolio_data_to_duckdb as portfolio

    monkeypatch.setenv("QUANTATION_DATA_ROOT", str(tmp_path / "env_root"))
    monkeypatch.setenv("QUANTATION_INPUT_DUCKDB_PATH", str(tmp_path / "env.duckdb"))
    for var in ("QUANT_DATA_BINDINGS", "QUANTATION_LOADER_DB_PATH", "QUANT_INPUT_BATCH_STAGING"):
        monkeypatch.delenv(var, raising=False)

    seen_dbs: list[str] = []
    seen_sources: list[Path] = []

    class _DummyConn:
        def execute(self, *_a, **_kw):
            return self

        def fetchone(self):
            return (0,)

        def close(self) -> None:
            pass

    @contextmanager
    def _fake_write_conn(db_arg: Path | str):
        seen_dbs.append(str(db_arg))
        yield SimpleNamespace(conn=_DummyConn())

    monkeypatch.setattr(portfolio, "acquire_exclusive_write_conn", _fake_write_conn)
    monkeypatch.setattr(
        portfolio,
        "import_dataset",
        lambda _conn, _spec, src, *, replace=False: seen_sources.append(src),
    )

    monkeypatch.setattr(sys, "argv", ["loader", "--dataset", "valuation"])
    assert portfolio.main() == 0
    assert seen_dbs[-1] == str(tmp_path / "env.duckdb")
    assert seen_sources[-1] == tmp_path / "env_root" / "valuation"

    explicit_db = tmp_path / "explicit.duckdb"
    explicit_src = tmp_path / "explicit_val"
    monkeypatch.setattr(
        sys,
        "argv",
        ["loader", "--dataset", "valuation", "--db", str(explicit_db), "--source", str(explicit_src)],
    )
    assert portfolio.main() == 0
    assert seen_dbs[-1] == str(explicit_db)
    assert seen_sources[-1] == explicit_src


@pytest.mark.parametrize(
    "table_name,expected_pk",
    [
        ("price_data_daily", ["stock_code", "date"]),
        ("price_data_5m", ["stock_code", "date"]),
        ("import_progress", ["file_name"]),
        ("factor_data", ["stock_code", "date"]),
        ("index_constituents", ["date", "stock_code", "index_code"]),
        ("industry_membership", ["date", "stock_code"]),
        ("dividend_events", ["stock_code", "report_date", "a_ex_dividend_date"]),
        ("dividend_events_history", ["version_key"]),
        ("regime_all_a_paused_daily_v1", ["date", "stock_code"]),
        ("security_master", ["stock_code"]),
        ("historical_st_daily", ["stock_code", "date"]),
        ("valuation_daily", ["stock_code", "date"]),
        ("style_factor_exposure", ["stock_code", "date"]),
        ("market_bars", ["instrument_id", "timestamp_utc", "frequency"]),
    ],
)
def test_schema_registry_creates_expected_primary_keys_and_shared_industry_schema(
    tmp_path: Path, table_name: str, expected_pk: list[str]
) -> None:
    """schema_registry DDLs execute cleanly and unify shared table definitions."""
    from data_pipeline.loaders import portfolio_data_to_duckdb as portfolio
    from data_pipeline.loaders.schema_registry import build_factor_data_ddl, get_table_ddl

    db = tmp_path / "schema_check.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute(get_table_ddl(table_name))
        pk_cols = [
            row[0]
            for row in conn.execute(f"DESCRIBE {table_name}").fetchall()
            if row[3] == "PRI"
        ]
        assert pk_cols == expected_pk
        assert (
            portfolio.DATASETS["industry"].create_sql.strip()
            == get_table_ddl("industry_membership").strip()
        )
        assert '"alpha" DOUBLE' in build_factor_data_ddl({"alpha": "DOUBLE", "date": "VARCHAR"})
    with pytest.raises(KeyError):
        get_table_ddl("nonexistent_table")


@pytest.mark.parametrize("mode", ["env", "loader_env", "binding"])
def test_importer_db_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str) -> None:
    """Write-path importers honor loader/input env vars and never bind QUANT_DATA_BINDINGS input_db."""
    import json
    from data_pipeline.loaders.factor_data_to_duckdb import DuckDBFactorImporter

    monkeypatch.chdir(tmp_path)
    for var in ("QUANT_DATA_BINDINGS", "QUANTATION_LOADER_DB_PATH", "QUANTATION_INPUT_DUCKDB_PATH"):
        monkeypatch.delenv(var, raising=False)
    expected = tmp_path / "env.duckdb"
    monkeypatch.setenv("QUANTATION_INPUT_DUCKDB_PATH", str(expected))
    if mode == "loader_env":
        expected = tmp_path / "loader.duckdb"
        monkeypatch.setenv("QUANTATION_LOADER_DB_PATH", str(expected))
    elif mode == "binding":
        monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"input_db": str(tmp_path / "bound.duckdb")}))
    for cls in (DuckDBPriceImporter, DuckDBFactorImporter):
        assert cls().db_path == expected
        assert cls(str(tmp_path / "explicit.duckdb")).db_path == tmp_path / "explicit.duckdb"


def test_importer_cli_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """CLI main() resolves both db_path and source dirs under QUANTATION_DATA_ROOT."""
    import sys
    from data_pipeline.loaders import factor_data_to_duckdb as factor
    from data_pipeline.loaders import price_data_to_duckdb as price

    monkeypatch.chdir(tmp_path)
    for var in ("QUANT_DATA_BINDINGS", "QUANTATION_LOADER_DB_PATH", "QUANTATION_INPUT_DUCKDB_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("QUANTATION_DATA_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(sys, "argv", ["loader"])
    for mod, cls in ((price, price.DuckDBPriceImporter), (factor, factor.DuckDBFactorImporter)):
        seen: list[Path] = []
        monkeypatch.setattr(cls, "run_import", lambda self, **kw: seen.append(self.db_path))
        assert mod.main() == 0
        assert seen == [tmp_path / "root/duckdb/factor_database.duckdb"]


def test_resolve_loader_write_db_path_ignores_bindings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Write path resolution ignores QUANT_DATA_BINDINGS and honors loader env precedence."""
    from data_pipeline.loaders import _path_defaults

    for var in (
        "QUANT_DATA_BINDINGS",
        "QUANTATION_LOADER_DB_PATH",
        "QUANTATION_INPUT_DUCKDB_PATH",
        "QUANTATION_DATA_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("QUANT_DATA_BINDINGS", '{"input_db": "/frozen/input.duckdb"}')
    resolved_default = _path_defaults.resolve_loader_write_db_path()
    assert resolved_default != "/frozen/input.duckdb"
    assert resolved_default == str(
        _path_defaults.PROJECT_ROOT / "data/duckdb/factor_database_rebuild_2016_2025.duckdb"
    )
    assert _path_defaults.resolve_loader_write_db_path("factor_database.duckdb") == str(
        _path_defaults.PROJECT_ROOT / "data/duckdb/factor_database.duckdb"
    )

    input_override = str(tmp_path / "input_override.duckdb")
    monkeypatch.setenv("QUANTATION_INPUT_DUCKDB_PATH", input_override)
    assert _path_defaults.resolve_loader_write_db_path() == input_override

    loader_override = str(tmp_path / "loader_override.duckdb")
    monkeypatch.setenv("QUANTATION_LOADER_DB_PATH", loader_override)
    assert _path_defaults.resolve_loader_write_db_path() == loader_override


@pytest.mark.parametrize("bound_key", ["input_db", "output_db"])
def test_guard_loader_write_target_blocks_bound_frozen_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bound_key: str
) -> None:
    """Direct loaders refuse writes to bound input_db/output_db and leave the store untouched."""
    import json
    import sys
    from data_pipeline.loaders import import_all_a_paused_daily_duckdb as paused_loader
    from data_pipeline.loaders import portfolio_data_to_duckdb as portfolio
    from data_pipeline.loaders._path_defaults import guard_loader_write_target
    from data_pipeline.loaders.factor_data_to_duckdb import DuckDBFactorImporter

    frozen_db = tmp_path / f"frozen_{bound_key}.duckdb"
    with duckdb.connect(str(frozen_db)) as conn:
        conn.execute("CREATE TABLE sentinel(x INTEGER)")
        conn.execute("INSERT INTO sentinel VALUES (42)")

    paused_src = tmp_path / "paused_src"
    paused_src.mkdir()
    (paused_src / "paused_daily_2024.csv").write_text(
        "run_id,partition_year,date,stock_code,paused,source_snapshot_date\n"
        "r1,2024,2024-01-02,000001.XSHE,1,2024-01-03\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("QUANT_INPUT_BATCH_STAGING", raising=False)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({bound_key: str(frozen_db)}))

    with pytest.raises(ValueError, match="Refusing direct loader write to bound frozen store"):
        guard_loader_write_target(frozen_db)

    for cls in (DuckDBPriceImporter, DuckDBFactorImporter):
        importer = cls(db_path=str(frozen_db))
        with pytest.raises(ValueError, match="Refusing direct loader write to bound frozen store"):
            importer.connect()
        assert importer.conn is None

    monkeypatch.setattr(sys, "argv", ["portfolio", "--dataset", "valuation", "--db", str(frozen_db)])
    with pytest.raises(ValueError, match="Refusing direct loader write to bound frozen store"):
        portfolio.main()

    monkeypatch.setattr(sys, "argv", ["paused", "--source", str(paused_src), "--db", str(frozen_db)])
    with pytest.raises(ValueError, match="Refusing direct loader write to bound frozen store"):
        paused_loader.main()

    # Without --db, loader writes to QUANTATION_LOADER_DB_PATH instead of bound frozen_db.
    local_stage = tmp_path / "local_stage.duckdb"
    monkeypatch.setenv("QUANTATION_LOADER_DB_PATH", str(local_stage))
    monkeypatch.setattr(sys, "argv", ["paused", "--source", str(paused_src)])
    assert paused_loader.main() == 0

    with duckdb.connect(str(local_stage), read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM regime_all_a_paused_daily_v1").fetchone() == (1,)
    with duckdb.connect(str(frozen_db), read_only=True) as conn:
        assert conn.execute("SHOW TABLES").fetchall() == [("sentinel",)]
        assert conn.execute("SELECT x FROM sentinel").fetchall() == [(42,)]


def test_guard_loader_write_target_blocks_versioned_store_and_allows_staging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Versioned meta.datasets stores fail closed unless QUANT_INPUT_BATCH_STAGING=1."""
    import json
    import sys
    from data_pipeline.loaders import import_all_a_paused_daily_duckdb as paused_loader
    from data_pipeline.loaders import portfolio_data_to_duckdb as portfolio
    from utils import file_lock
    from utils.data_store import DataRef, migrate_table, read_reference

    for var in (
        "QUANT_DATA_BINDINGS",
        "QUANT_INPUT_BATCH_STAGING",
        "QUANT_INPUT_PARENT_BINDINGS",
        "QUANTATION_LOADER_DB_PATH",
    ):
        monkeypatch.delenv(var, raising=False)

    versioned_db = tmp_path / "versioned.duckdb"
    with duckdb.connect(str(versioned_db)) as conn:
        conn.execute("CREATE SCHEMA meta")
        conn.execute("CREATE TABLE meta.datasets (dataset_id VARCHAR PRIMARY KEY)")
        conn.execute("INSERT INTO meta.datasets VALUES ('ds-1')")

    paused_src = tmp_path / "paused_src"
    paused_src.mkdir()
    (paused_src / "paused_daily_2024.csv").write_text(
        "run_id,partition_year,date,stock_code,paused,source_snapshot_date\n"
        "r1,2024,2024-01-02,000001.XSHE,1,2024-01-03\n",
        encoding="utf-8",
    )

    importer = DuckDBPriceImporter(db_path=str(versioned_db))
    with pytest.raises(ValueError, match="Versioned stores require the harness staging publisher"):
        importer.connect()
    assert importer.conn is None

    monkeypatch.setattr(sys, "argv", ["portfolio", "--dataset", "valuation", "--db", str(versioned_db)])
    with pytest.raises(ValueError, match="Versioned stores require the harness staging publisher"):
        portfolio.main()

    monkeypatch.setattr(sys, "argv", ["paused", "--source", str(paused_src), "--db", str(versioned_db)])
    with pytest.raises(ValueError, match="Versioned stores require the harness staging publisher"):
        paused_loader.main()

    with Path(f"{versioned_db}.write.lock").open("a+", encoding="utf-8") as probe:
        file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
        file_lock.flock(probe.fileno(), file_lock.LOCK_UN)

    # Unversioned tmp_path database succeeds normally without staging mode.
    unversioned_db = tmp_path / "unversioned.duckdb"
    monkeypatch.setattr(sys, "argv", ["paused", "--source", str(paused_src), "--db", str(unversioned_db)])
    assert paused_loader.main() == 0
    with duckdb.connect(str(unversioned_db), read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM regime_all_a_paused_daily_v1").fetchone() == (1,)

    # Controlled staging path: a pre-versioned staging target (with meta.datasets) is blocked
    # without QUANT_INPUT_BATCH_STAGING=1, and succeeds with seeded parent + new rows + intact meta.
    seed_src_db = tmp_path / "pledge_seed_source.duckdb"
    parent_db = tmp_path / "parent_frozen.duckdb"
    with duckdb.connect(str(seed_src_db)) as conn:
        conn.execute(portfolio.DATASETS["shares_pledge"].create_sql)
        conn.execute(
            "INSERT INTO shares_pledge_events VALUES "
            "('000001.XSHE', DATE '2024-01-02', 'HolderA', 'BankA', 'item', 'nature', "
            "100.0, 0.1, DATE '2024-01-02', DATE '2025-01-02', NULL, NULL, '否')"
        )
    parent_ref = migrate_table(seed_src_db, parent_db, "shares_pledge_events", role="input", execute=True)["ref"]

    pledge_src = tmp_path / "pledge_src"
    pledge_src.mkdir()
    (pledge_src / "shares_pledge_2024.csv").write_text(
        "stock_code,pub_date,pledgor,pledgee,pledge_item,pledge_nature,pledge_number,"
        "pledge_total_ratio,start_date,end_date,unpledged_date,unpledged_number,is_buy_back\n"
        "000001.XSHE,2024-01-02,HolderA,BankA,item,nature,100.0,0.1,2024-01-02,2025-01-02,,,否\n"
        "000002.XSHE,2024-01-05,HolderB,BankB,item,nature,200.0,0.2,2024-01-05,2025-01-05,,,否\n",
        encoding="utf-8",
    )

    staging_db = tmp_path / "staging.duckdb"
    with duckdb.connect(str(staging_db)) as conn:
        conn.execute("CREATE SCHEMA meta")
        conn.execute("CREATE TABLE meta.datasets (dataset_id VARCHAR PRIMARY KEY)")
        conn.execute("INSERT INTO meta.datasets VALUES ('staging-ds-1')")

    monkeypatch.setattr(
        sys,
        "argv",
        ["portfolio", "--dataset", "shares_pledge", "--source", str(pledge_src), "--db", str(staging_db)],
    )
    with pytest.raises(ValueError, match="Versioned stores require the harness staging publisher"):
        portfolio.main()

    monkeypatch.setenv("QUANT_INPUT_BATCH_STAGING", "1")
    monkeypatch.setenv(
        "QUANT_INPUT_PARENT_BINDINGS",
        json.dumps({"input_db": str(parent_db), "inputs": {"shares_pledge_events": parent_ref}}),
    )
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"input_db": str(parent_db)}))
    assert portfolio.main() == 0

    with duckdb.connect(str(staging_db), read_only=True) as conn:
        assert conn.execute(
            "SELECT stock_code FROM shares_pledge_events ORDER BY stock_code"
        ).fetchall() == [("000001.XSHE",), ("000002.XSHE",)]
        assert conn.execute("SELECT dataset_id FROM meta.datasets ORDER BY 1").fetchall() == [
            ("staging-ds-1",)
        ]
    assert read_reference(parent_db, DataRef(**parent_ref))["stock_code"].tolist() == ["000001.XSHE"]

    monkeypatch.setattr(sys, "argv", ["paused", "--source", str(paused_src), "--db", str(versioned_db)])
    assert paused_loader.main() == 0
    with duckdb.connect(str(versioned_db), read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM regime_all_a_paused_daily_v1").fetchone() == (1,)
        assert conn.execute("SELECT dataset_id FROM meta.datasets ORDER BY 1").fetchall() == [("ds-1",)]


def test_check_data_integrity_ignores_unrelated_bindings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DataIntegrityChecker opens explicit physical DuckDB stores with bindings={}."""
    import json
    from data_pipeline.loaders.check_data_integrity import DataIntegrityChecker

    phys_db = tmp_path / "physical.duckdb"
    with duckdb.connect(str(phys_db)) as conn:
        conn.execute("CREATE TABLE sample_table (date DATE, stock_code VARCHAR)")
        conn.execute("INSERT INTO sample_table VALUES ('2024-01-02', '000001.XSHE')")

    other_frozen = tmp_path / "other_frozen.duckdb"
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"input_db": str(other_frozen)}))

    checker = DataIntegrityChecker(db_path=str(phys_db))
    checker.connect()
    try:
        stats = checker.check_table_stats()
    finally:
        checker.close()

    assert stats["sample_table"]["row_count"] == 1
    assert stats["sample_table"]["stock_count"] == 1
