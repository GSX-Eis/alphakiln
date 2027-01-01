"""Regression coverage for atomic price and factor CSV imports."""

import json
import sys
from pathlib import Path

import duckdb
import pytest


from data_pipeline.loaders.factor_data_to_duckdb import (
    DuckDBFactorImporter,
    main as factor_main,
)
from data_pipeline.loaders.price_data_to_duckdb import (
    DuckDBPriceImporter,
    main as price_main,
)


PRICE_HEADER = "date,open,close,high,low,volume,money\n"
PRICE_ROW = "2024-01-02,10,10,11,9,100,1000\n"


def _write_price_csv(path: Path, *, valid: bool) -> None:
    if valid:
        path.write_text(PRICE_HEADER + PRICE_ROW, encoding="utf-8")
    else:
        path.write_text(
            "date,open,close,high,low,volume\n2024-01-02,10,10,11,9,100\n",
            encoding="utf-8",
        )


def _write_factor_csv(path: Path, *, valid: bool) -> None:
    if valid:
        path.write_text("date,alpha\n2024-01-02,1.25\n", encoding="utf-8")
    else:
        path.write_text("alpha\n1.25\n", encoding="utf-8")


def _write_price_type_error(path: Path) -> None:
    path.write_text(
        PRICE_HEADER + "2024-01-02,not-a-number,10,11,9,100,1000\n",
        encoding="utf-8",
    )


def _write_factor_type_error(path: Path) -> None:
    path.write_text("date,alpha\n2024-01-02,not-a-number\n", encoding="utf-8")


def test_price_header_validation_rolls_back_all_batches_and_resumes(tmp_path: Path) -> None:
    """A malformed 33rd+ file cannot be masked by union_by_name or progress rows."""
    source = tmp_path / "price" / "daily"
    source.mkdir(parents=True)
    for number in range(1, 34):
        _write_price_csv(source / f"{number:06d}.XSHE.csv", valid=True)
    bad = source / "ZZ_BAD.csv"
    _write_price_csv(bad, valid=False)
    database = tmp_path / "price.duckdb"

    failed = DuckDBPriceImporter(db_path=str(database))
    with pytest.raises(ValueError, match="ZZ_BAD.csv missing money"):
        failed.run_import(data_dir_daily=str(source), data_dir_5m=str(tmp_path / "price" / "5m"))
    failed.close()

    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute("SELECT COUNT(*) FROM price_data_daily").fetchone() == (0,)
        assert connection.execute("SELECT COUNT(*) FROM import_progress").fetchone() == (0,)

    _write_price_csv(bad, valid=True)
    repaired = DuckDBPriceImporter(db_path=str(database))
    stats = repaired.run_import(
        data_dir_daily=str(source), data_dir_5m=str(tmp_path / "price" / "5m")
    )
    assert stats["daily"] == {"total": 34, "success": 34, "records": 34}
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute("SELECT COUNT(*) FROM price_data_daily").fetchone() == (34,)
        assert connection.execute("SELECT COUNT(*) FROM import_progress").fetchone() == (34,)


def test_factor_header_validation_rolls_back_all_batches_and_resumes(tmp_path: Path) -> None:
    """Every factor CSV must carry its own date column across a 32-file boundary."""
    source = tmp_path / "factor"
    source.mkdir()
    for number in range(1, 34):
        _write_factor_csv(source / f"{number:06d}.XSHE.csv", valid=True)
    bad = source / "ZZ_BAD.csv"
    _write_factor_csv(bad, valid=False)
    database = tmp_path / "factor.duckdb"

    failed = DuckDBFactorImporter(db_path=str(database))
    with pytest.raises(ValueError, match="ZZ_BAD.csv missing date"):
        failed.run_import(str(source))
    failed.close()

    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'factor_data'"
        ).fetchone() == (0,)

    _write_factor_csv(bad, valid=True)
    repaired = DuckDBFactorImporter(db_path=str(database))
    stats = repaired.run_import(str(source))
    assert stats["total_files"] == 34
    assert stats["successful_files"] == 34
    assert stats["total_records"] == 34
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute("SELECT COUNT(*) FROM factor_data").fetchone() == (34,)


def test_price_late_type_error_rolls_back_batches_and_progress(tmp_path: Path) -> None:
    """A bad 34th record rolls back earlier batch data and recovery state."""
    database = tmp_path / "price.duckdb"
    baseline_source = tmp_path / "baseline-price" / "daily"
    baseline_source.mkdir(parents=True)
    _write_price_csv(baseline_source / "EXISTING.XSHE.csv", valid=True)
    DuckDBPriceImporter(db_path=str(database)).run_import(
        data_dir_daily=str(baseline_source), data_dir_5m=str(tmp_path / "baseline-price" / "5m")
    )

    source = tmp_path / "bad-price" / "daily"
    source.mkdir(parents=True)
    for number in range(1, 34):
        _write_price_csv(source / f"{number:06d}.XSHE.csv", valid=True)
    _write_price_type_error(source / "ZZ_BAD.csv")

    failed = DuckDBPriceImporter(db_path=str(database))
    with pytest.raises(RuntimeError, match="rolled back"):
        failed.run_import(data_dir_daily=str(source), data_dir_5m=str(tmp_path / "bad-price" / "5m"))
    from utils import file_lock

    assert failed.conn is None
    with Path(f"{database}.write.lock").open("a+", encoding="utf-8") as probe:
        file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
        file_lock.flock(probe.fileno(), file_lock.LOCK_UN)

    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            "SELECT stock_code FROM price_data_daily ORDER BY stock_code"
        ).fetchall() == [("EXISTING.XSHE",)]
        assert connection.execute(
            "SELECT file_name FROM import_progress ORDER BY file_name"
        ).fetchall() == [("daily/EXISTING.XSHE.csv",)]


def test_factor_late_type_error_rolls_back_batches(tmp_path: Path) -> None:
    """A bad 34th factor value cannot leave the first 32 rows committed."""
    database = tmp_path / "factor.duckdb"
    baseline_source = tmp_path / "baseline-factor"
    baseline_source.mkdir()
    _write_factor_csv(baseline_source / "EXISTING.XSHE.csv", valid=True)
    DuckDBFactorImporter(db_path=str(database)).run_import(str(baseline_source))

    source = tmp_path / "bad-factor"
    source.mkdir()
    for number in range(1, 34):
        _write_factor_csv(source / f"{number:06d}.XSHE.csv", valid=True)
    _write_factor_type_error(source / "ZZ_BAD.csv")

    failed = DuckDBFactorImporter(db_path=str(database))
    with pytest.raises(Exception, match="not-a-number|Conversion Error"):
        failed.run_import(str(source))
    from utils import file_lock

    assert failed.conn is None
    with Path(f"{database}.write.lock").open("a+", encoding="utf-8") as probe:
        file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
        file_lock.flock(probe.fileno(), file_lock.LOCK_UN)

    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            "SELECT stock_code, alpha FROM factor_data ORDER BY stock_code"
        ).fetchall() == [("EXISTING.XSHE", 1.25)]


def test_price_import_accepts_a_source_path_containing_an_apostrophe(tmp_path: Path) -> None:
    """Batch CSV paths are SQL-escaped before they reach DuckDB's reader."""
    source = tmp_path / "owner's-price" / "daily"
    source.mkdir(parents=True)
    _write_price_csv(source / "000001.XSHE.csv", valid=True)
    database = tmp_path / "quoted-path.duckdb"

    importer = DuckDBPriceImporter(db_path=str(database))
    stats = importer.run_import(
        data_dir_daily=str(source), data_dir_5m=str(tmp_path / "owner's-price" / "5m")
    )
    assert stats["daily"] == {"total": 1, "success": 1, "records": 1}
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute("SELECT COUNT(*) FROM price_data_daily").fetchone() == (1,)


def test_factor_import_quotes_source_factor_column_names(tmp_path: Path) -> None:
    """Source factor labels remain valid identifiers in CREATE and INSERT SQL."""
    source = tmp_path / "factor-columns"
    source.mkdir()
    (source / "000001.XSHE.csv").write_text(
        'date,alpha"score\n2024-01-02,1.25\n', encoding="utf-8"
    )
    database = tmp_path / "factor-columns.duckdb"

    importer = DuckDBFactorImporter(db_path=str(database))
    stats = importer.run_import(str(source))
    assert stats["total_records"] == 1
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            'SELECT "alpha""score" FROM factor_data'
        ).fetchone() == (1.25,)


@pytest.mark.parametrize("missing", [True, False])
def test_price_cli_rejects_missing_and_empty_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    """The command must not report success when neither frequency has input files."""
    source = tmp_path / "missing" if missing else tmp_path / "empty"
    if not missing:
        (source / "daily").mkdir(parents=True)
        (source / "5m").mkdir()
    database = tmp_path / "price-empty.duckdb"
    monkeypatch.setattr(
        sys,
        "argv",
        ["price-import", "--db", str(database), "--data-dir", str(source)],
    )

    assert price_main() == 1
    assert not database.exists()


@pytest.mark.parametrize("missing", [True, False])
def test_factor_cli_rejects_missing_and_empty_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    """Empty factor directories fail before a database or success summary is created."""
    source = tmp_path / "missing" if missing else tmp_path / "empty"
    if not missing:
        source.mkdir()
    database = tmp_path / "factor-empty.duckdb"
    monkeypatch.setattr(
        sys,
        "argv",
        ["factor-import", "--db", str(database), "--csv-dir", str(source)],
    )

    assert factor_main() == 1
    assert not database.exists()


@pytest.mark.parametrize("kind", ["price", "factor"])
def test_same_importer_can_retry_after_a_failed_operation(tmp_path, kind):
    source = tmp_path / kind
    source.mkdir()
    csv = source / "DEMO.csv"
    if kind == "price":
        importer = DuckDBPriceImporter(str(tmp_path / "retry.duckdb"))
        importer.connect()
        importer.init_tables()
        invoke = lambda: importer.import_directory("daily", str(source), "price_data_daily")
        csv.write_text(PRICE_HEADER + PRICE_ROW.replace(",1000", ",bad-number"))
        valid = PRICE_HEADER + PRICE_ROW
    else:
        importer = DuckDBFactorImporter(str(tmp_path / "retry.duckdb"))
        importer.connect()
        importer.conn.execute("CREATE TABLE factor_data (stock_code VARCHAR, date VARCHAR, alpha DOUBLE)")
        invoke = lambda: importer.import_csv_files(str(source))
        csv.write_text("date,alpha\n2024-01-02,bad-number\n")
        valid = "date,alpha\n2024-01-02,1.25\n"
    try:
        with pytest.raises((RuntimeError, duckdb.Error)):
            invoke()
        csv.write_text(valid)
        assert invoke()[2] == 1
        assert importer.import_failed is False
    finally:
        importer.close()


@pytest.mark.parametrize("failure", ["invalid_header", "interrupted", "export", "connect"])
def test_factor_run_import_closes_owned_connection_on_failure(tmp_path, monkeypatch, failure):
    source = tmp_path / "source"
    source.mkdir()
    csv = source / "A.csv"
    csv.write_text("date,alpha\n2024-01-02,1.25\n")
    parquet = tmp_path / "parquet"
    importer = DuckDBFactorImporter(str(tmp_path / "run.duckdb"), str(parquet), failure == "export")
    opened = []
    connect = importer.connect

    def track_connect():
        conn = connect()
        opened.append(conn)
        if failure == "connect":
            raise RuntimeError("synthetic configuration failure after connect")
        return conn

    monkeypatch.setattr(importer, "connect", track_connect)
    expected = RuntimeError
    if failure == "invalid_header":
        csv.write_text("alpha\n1.25\n")
        expected = ValueError
    elif failure == "interrupted":
        def interrupt(_):
            raise KeyboardInterrupt()
        monkeypatch.setattr(importer, "_validate_csv_headers", interrupt)
        expected = KeyboardInterrupt
    elif failure == "export":
        (parquet / "factor_data").write_text("an existing file blocks directory creation")
        expected = FileExistsError
    try:
        with pytest.raises(expected):
            importer.run_import(str(source))
        assert importer.conn is None
        assert len(opened) == 1
        with pytest.raises(duckdb.ConnectionException, match="closed"):
            opened[0].execute("SELECT 1")
        with duckdb.connect(str(importer.db_path), read_only=True) as check:
            if failure == "export":
                # The CSV commit precedes export; cleanup must not undo committed data.
                assert check.execute("SELECT alpha FROM factor_data").fetchall() == [(1.25,)]
            else:
                assert check.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall() == []
    finally:
        importer.close()


@pytest.mark.parametrize("duplicate", ["date", "alpha", 'alpha"score'])
@pytest.mark.parametrize("existing", [False, True])
def test_factor_rejects_duplicate_source_headers_before_schema_changes(tmp_path, duplicate, existing):
    import csv
    from utils.data_revision import advance_revision, connection_revision

    source = tmp_path / "duplicate-header"
    source.mkdir()
    columns = ["date", "alpha", duplicate]
    if duplicate == 'alpha"score':
        columns = ["date", duplicate, duplicate]
    with (source / "A.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerow(["2024-01-02", 1, "2024-01-03" if duplicate == "date" else 2])

    importer = DuckDBFactorImporter(str(tmp_path / "duplicate.duckdb"))
    importer.connect()
    try:
        if existing:
            importer.conn.execute("CREATE TABLE factor_data(stock_code VARCHAR,date VARCHAR,alpha DOUBLE)")
            importer.conn.execute("INSERT INTO factor_data VALUES ('OLD','2024-01-01',9)")
            advance_revision(importer.conn)
        before = connection_revision(importer.conn)
        with pytest.raises(ValueError, match="A.csv duplicate column"):
            importer.import_csv_files(str(source))
        assert connection_revision(importer.conn) == before
        if existing:
            assert importer.conn.execute("SELECT * FROM factor_data").fetchall() == [("OLD", "2024-01-01", 9.)]
            assert [r[0] for r in importer.conn.execute("DESCRIBE factor_data").fetchall()] == ["stock_code", "date", "alpha"]
        else:
            assert importer.conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall() == []
    finally:
        importer.close()


@pytest.mark.parametrize("importer_kind", ["price", "factor"])
def test_loader_write_lock_coordinates_concurrent_writers_and_releases_on_error(
    tmp_path: Path, importer_kind: str
) -> None:
    """2D2-CE1/CE2: loaders block on <db>.write.lock, release on close/error, and stay atomic."""
    import threading
    import time
    from utils import file_lock

    database = tmp_path / f"{importer_kind}.duckdb"
    lock_path = Path(f"{database}.write.lock")
    source = tmp_path / f"{importer_kind}_src"
    if importer_kind == "price":
        daily = source / "daily"
        daily.mkdir(parents=True)
        _write_price_csv(daily / "000001.XSHE.csv", valid=True)
        importer = DuckDBPriceImporter(db_path=str(database))
    else:
        source.mkdir()
        _write_factor_csv(source / "000001.XSHE.csv", valid=True)
        importer = DuckDBFactorImporter(db_path=str(database))

    # 2D2-CE1: hold <db>.write.lock briefly in another file descriptor; loader waits instead of racing.
    events: list[str] = []
    ready = threading.Event()

    def _hold_lock() -> None:
        with lock_path.open("a+", encoding="utf-8") as handle:
            file_lock.flock(handle.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
            events.append("locked")
            ready.set()
            time.sleep(0.08)
            events.append("unlocking")
            file_lock.flock(handle.fileno(), file_lock.LOCK_UN)

    holder = threading.Thread(target=_hold_lock)
    holder.start()
    ready.wait(timeout=2.0)
    try:
        importer.connect()
        events.append("connected")
        # While importer is connected, a non-blocking lock attempt must see it held.
        with lock_path.open("a+", encoding="utf-8") as probe:
            with pytest.raises(BlockingIOError):
                file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
    finally:
        importer.close()
        holder.join(timeout=2.0)

    assert events == ["locked", "unlocking", "connected"]
    with lock_path.open("a+", encoding="utf-8") as probe:
        file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
        file_lock.flock(probe.fileno(), file_lock.LOCK_UN)

    # 2D2-CE2: failure inside run_import rolls back data and releases .write.lock cleanly.
    if importer_kind == "price":
        _write_price_csv(source / "daily" / "ZZ_BAD.csv", valid=False)
        failing = DuckDBPriceImporter(db_path=str(database))
        with pytest.raises(ValueError, match="ZZ_BAD.csv"):
            failing.run_import(data_dir_daily=str(source / "daily"), data_dir_5m=str(source / "5m"))
    else:
        _write_factor_csv(source / "ZZ_BAD.csv", valid=False)
        failing = DuckDBFactorImporter(db_path=str(database))
        with pytest.raises(ValueError, match="ZZ_BAD.csv"):
            failing.run_import(str(source))
    assert failing.conn is None
    with lock_path.open("a+", encoding="utf-8") as probe:
        file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
        file_lock.flock(probe.fileno(), file_lock.LOCK_UN)


def test_integrity_checker_direct_cli_without_pythonpath() -> None:
    """check_data_integrity.py starts directly without PYTHONPATH."""
    import os
    import subprocess

    script = Path(__file__).resolve().parents[1] / "check_data_integrity.py"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=script.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--db-path" in completed.stdout


@pytest.mark.parametrize(
    "table, column, value, counts, exit_code",
    [
        pytest.param("price_data_daily", "open", "NaN", (1, 0, 0), 1, id="resume-nan"),
        pytest.param("price_data_daily", "volume", "Inf", (0, 1, 0), 1, id="volume-inf"),
        pytest.param("price_data_daily", "low", "-Inf", (0, 0, 1), 1, id="low-neg-inf"),
        pytest.param("price_data_5m", "money", "-Inf", (0, 0, 1), 1, id="5m-money"),
        pytest.param("factor_data", 'a"b', "Inf", (0, 1, 0), 1, id="quoted-factor"),
        pytest.param("factor_data", "val_pe_ratio", "-Inf", (0, 0, 1), 1, id="factor-neg-inf"),
        pytest.param("factor_data", "val_pe_ratio", "NaN", (1, 0, 0), 0, id="factor-nan"),
        pytest.param("factor_data", "val_pe_ratio", None, (0, 0, 0), 0, id="healthy"),
    ],
)
def test_integrity_ieee_cli(
    tmp_path, monkeypatch, capsys, table, column, value, counts, exit_code
):
    """Only the resumed session changes across the weekend and suspension."""
    from data_pipeline.loaders.check_data_integrity import main

    db = tmp_path / "integrity.duckdb"
    report = tmp_path / "report.txt"
    with duckdb.connect(str(db)) as conn:
        conn.execute("""
            CREATE TABLE price_data_daily(
                stock_code VARCHAR, date DATE, open DOUBLE, close DOUBLE, high DOUBLE,
                low DOUBLE, volume DOUBLE, money DOUBLE, paused INT, factor DOUBLE
            );
            INSERT INTO price_data_daily VALUES
                ('A', '2024-01-05', 10, 10, 11, 9, 100, 1000, 0, 1),
                ('A', '2024-01-08', NULL, 'NaN', NULL, NULL, 0, 0, 1, NULL),
                ('A', '2024-01-09', 11, 10, 11, 9, 100, 1000, NULL, 1);
            CREATE TABLE price_data_5m AS
                SELECT stock_code, date::TIMESTAMP AS date, money
                FROM price_data_daily WHERE paused IS DISTINCT FROM 1;
            CREATE TABLE index_constituents AS SELECT stock_code, date FROM price_data_daily;
            CREATE TABLE factor_data AS
                SELECT stock_code, date, open AS val_pe_ratio, 1::FLOAT AS alpha,
                       'NaN' AS roe_ttm FROM price_data_daily
        """)
        if column == 'a"b':
            conn.execute('ALTER TABLE factor_data RENAME alpha TO "a""b"')
        if value:
            name = column.replace('"', '""')
            conn.execute(f"""UPDATE {table} SET "{name}" = '{value}'::DOUBLE
                             WHERE date = '2024-01-09'""")

    monkeypatch.setattr(sys, "argv", ["check", "--db-path", str(db), "--json",
                                      "--output-report", str(report)])
    assert main() == exit_code
    result = json.loads(capsys.readouterr().out)
    text = report.read_text(encoding="utf-8")
    quality = result["data_quality"]
    assert quality["negative_prices"] == quality["high_less_than_low"] == 0
    assert quality["paused_records"] == 1
    assert quality["price_data_daily"]["close"]["nan_count"] == 1
    assert quality["price_data_daily"]["close"]["active_nan_count"] == 0
    if column != "val_pe_ratio" or value is None:
        assert quality["val_pe_ratio_extreme_values"] == 0
    assert result["date_coverage"]["price_data_daily"]["date_count"] == 3
    assert result["null_rates"]["val_pe_ratio"]["null_rate"] == 0.3333
    assert result["null_rates"]["roe_ttm"]["nan_count"] == 0
    stats = result["null_rates"][column] if table == "factor_data" else quality[table][column]
    nulls = int(column in {"open", "low", "val_pe_ratio"})
    assert stats["null_count"] == nulls
    assert (stats["nan_count"], stats["pos_inf_count"], stats["neg_inf_count"]) == counts
    assert f"{table}.{column}: NULL={nulls}, NaN={counts[0]}, +Inf={counts[1]}, -Inf={counts[2]}" in text
    assert len(result["errors"]) == exit_code
    assert all(error in text and f"{table}.{column}" in error for error in result["errors"])


@pytest.mark.parametrize(
    "volume,money,expected",
    [
        pytest.param(100, 1000, 1, id="observed"),
        pytest.param(100, 0, 1, id="volume-only"),
        pytest.param(0, 1000, 1, id="money-only"),
        pytest.param(0, 0, 0, id="placeholder"),
    ],
)
def test_integrity_observed_bar_nan_with_paused_flag(volume, money, expected):
    from data_pipeline.loaders.check_data_integrity import DataIntegrityChecker

    checker = DataIntegrityChecker()
    with duckdb.connect() as conn:
        checker.conn = conn
        conn.execute(f"""
            CREATE TABLE price_data_daily AS SELECT 10.0 AS open,
                'NaN'::DOUBLE AS close, 11.0 AS high, 9.0 AS low,
                {volume}.0 AS volume, {money}.0 AS money, 1 AS paused;
            CREATE TABLE factor_data AS SELECT 1.0 AS alpha;
        """)
        quality = checker.check_data_quality()
        close = quality["price_data_daily"]["close"]
        assert close["nan_count"] == 1
        assert close["active_nan_count"] == expected
        assert len(checker.errors) == expected
        assert all("price_data_daily.close" in error for error in checker.errors)


@pytest.mark.parametrize(
    "value,key,label",
    [("Inf", "pos_inf_count", "+Inf"), ("-Inf", "neg_inf_count", "-Inf")],
    ids=["positive", "negative"],
)
def test_integrity_keeps_inf_counts_when_variance_overflows(value, key, label):
    from data_pipeline.loaders.check_data_integrity import DataIntegrityChecker

    checker = DataIntegrityChecker()
    with duckdb.connect() as conn:
        checker.conn = conn
        conn.execute(f"""
            CREATE TABLE factor_data(val_pe_ratio DOUBLE, other_factor DOUBLE, val_pb_ratio DOUBLE);
            INSERT INTO factor_data VALUES
                (1e200, 1, 2), (-1e200, '{value}'::DOUBLE, 3), (-1e200, 1, 4);
        """)
        rates = checker.check_null_rates()
        assert rates["other_factor"][key] == 1
        assert any("factor_data.other_factor" in error for error in checker.errors)
        assert rates["val_pe_ratio"]["sample_variance"] is None
        assert rates["val_pb_ratio"]["sample_variance"] == 1
        report = checker.generate_report()
        assert "factor_data.val_pe_ratio: sample_variance unavailable" in report
        assert any("factor_data.other_factor:" in line and f"{label}=1" in line
                   for line in report.splitlines())


def test_integrity_finite_sample_variance():
    from data_pipeline.loaders.check_data_integrity import DataIntegrityChecker

    checker = DataIntegrityChecker()
    with duckdb.connect() as conn:
        checker.conn = conn
        conn.execute("""
            CREATE TABLE price_data_daily AS
                SELECT 1 AS open, 1 AS close, 1 AS high, 1 AS low, 1 AS volume, 0 AS paused;
            CREATE TABLE factor_data(val_pe_ratio DOUBLE, val_pb_ratio DOUBLE);
            INSERT INTO factor_data VALUES
                (2, 1), (4, NULL), (NULL, NULL), ('NaN', NULL), ('Inf', NULL), ('-Inf', NULL)
        """)
        rates = checker.check_null_rates()
        stats = rates["val_pe_ratio"]
        assert [stats[key] for key in ("null_count", "nan_count", "pos_inf_count", "neg_inf_count")] == [1] * 4
        assert stats["mean"] == 3
        assert stats["sample_variance"] == 2
        assert rates["val_pb_ratio"]["sample_variance"] is None
        quality = checker.check_data_quality()
        assert quality["val_pe_ratio_extreme_values"] == 0
        assert "val_pb_ratio_extreme_values" not in quality
        assert "sample_variance=2.0" in checker.generate_report()




@pytest.mark.parametrize("with_missing_factor_col", [True, False])
def test_price_init_schema_change_never_keeps_old_revision(tmp_path: Path, with_missing_factor_col: bool) -> None:
    """Blocker 1: init_tables schema migrations advance cache_revision atomically; no-op failures keep old revision."""
    from utils.data_revision import advance_revision, database_revision

    db = tmp_path / "price.duckdb"
    daily = tmp_path / "daily"
    daily.mkdir()
    if with_missing_factor_col:
        with duckdb.connect(str(db)) as c:
            c.execute("CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, close DOUBLE)")
            c.execute("INSERT INTO price_data_daily VALUES ('2024-01-02','A',10)")
            advance_revision(c)
    else:
        init_imp = DuckDBPriceImporter(str(db))
        init_imp.connect()
        init_imp.init_tables()
        init_imp.close()
    before = database_revision(db)
    _write_price_csv(daily / "A.csv", valid=False)
    with pytest.raises(ValueError, match="missing money"):
        DuckDBPriceImporter(str(db)).run_import(
            data_dir_daily=str(daily), data_dir_5m=str(tmp_path / "5m")
        )
    with duckdb.connect(str(db), read_only=True) as c:
        added = c.execute(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_name='price_data_daily' AND column_name='factor'"
        ).fetchone()[0]
    if with_missing_factor_col:
        assert not added or database_revision(db) != before
    else:
        assert added == 1 and database_revision(db) == before




def test_ce5_public_market_view_transitions_advance_existing_revision_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec-First CE-5: PublicMarket view invalidation and publication advance existing revision."""
    import json
    from contextlib import nullcontext
    from data_pipeline.extractors.public_markets import common as pm_common
    from utils.data_revision import advance_revision, database_revision

    db = tmp_path / "market.duckdb"
    with duckdb.connect(str(db)) as c:
        c.execute(
            "CREATE TABLE market_bars_1d(instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, is_complete BOOLEAN)"
        )
        c.execute(
            "INSERT INTO market_bars_1d VALUES ('000300.XSHG', TIMESTAMPTZ '2024-11-01 01:30:00Z', 100, 102, 99, 101, 4, TRUE)"
        )
        c.execute("CREATE VIEW public_bars_1d AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume FROM market_bars_1d")
        advance_revision(c)
    rev0 = database_revision(db)

    snap = pm_common.Snapshot(tmp_path)
    market = pm_common.PublicMarket("cn_index_akshare_v1", tmp_path, db, snap, "v1")
    monkeypatch.setattr(
        pm_common.subprocess,
        "run",
        lambda *a, **kw: pm_common.subprocess.CompletedProcess(
            a[0], 0, stdout=json.dumps({"exit_code": 0, "metrics": {"db_id": market.db_id, "profile_hash": market.profile.profile_hash}}), stderr=""
        ),
    )
    monkeypatch.setattr(pm_common, "open_research_slot", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(pm_common, "load_slot_config", lambda *a, **kw: type("Cfg", (), {"as_dict": lambda self: {"bar_feed": {"options": {"table": "public_bars_1d"}}}})())

    # 1. View invalidation inside harness('import-bars', ...) drops views and advances revision.
    market.harness("import-bars", "--db", str(db))
    rev1 = database_revision(db)
    assert rev1 != rev0
    with duckdb.connect(str(db), read_only=True) as c:
        assert market._published_views(c) == []

    # 2. View publication inside finish() creates views and advances revision.
    market.finish()
    rev2 = database_revision(db)
    assert rev2 != rev1
    with duckdb.connect(str(db), read_only=True) as c:
        assert "public_bars_1d" in market._published_views(c)
        assert c.execute("SELECT close FROM public_bars_1d").fetchall() == [(101.0,)]

    # 3. Failure during view publication rolls back view creation and preserves revision.
    monkeypatch.setattr(market, "_database_snapshot_id", lambda _: (_ for _ in ()).throw(RuntimeError("snap fail")))
    with pytest.raises(RuntimeError, match="snap fail"):
        market.finish()
    assert database_revision(db) == rev2


@pytest.mark.parametrize("freq", ["daily", "5m"])
def test_price_import_csv_file_advances_revision_in_caller_transaction(
    tmp_path: Path, freq: str
) -> None:
    """Spec-First CE-1 (/ CB-5): import_csv_file advances revision on COMMIT and rolls back on ROLLBACK."""
    from utils.data_revision import connection_revision, database_revision

    db = tmp_path / f"price_single_{freq}.duckdb"
    table = f"price_data_{freq}"
    ts = "2024-01-02" if freq == "daily" else "2024-01-02 09:35:00"
    csv_path = tmp_path / "DEMO.csv"
    csv_path.write_text(
        f"{PRICE_HEADER}{ts},10,10,11,9,100,1000\n", encoding="utf-8"
    )

    importer = DuckDBPriceImporter(db_path=str(db))
    importer.init_tables()
    try:
        rev0 = connection_revision(importer.conn)
        assert isinstance(rev0[0][2], str) and rev0[0][2]

        importer.conn.execute("BEGIN")
        assert importer.import_csv_file(str(csv_path), table, freq) == 1
        importer.conn.execute("COMMIT")
        rev1 = connection_revision(importer.conn)
        assert isinstance(rev1[0][2], str) and rev1[0][2]
        assert rev1 != rev0
        assert importer.conn.execute(
            f"SELECT close FROM {table} WHERE stock_code = 'DEMO'"
        ).fetchall() == [(10.0,)]

        csv_path.write_text(
            f"{PRICE_HEADER}{ts},10,25,26,9,100,2500\n", encoding="utf-8"
        )
        importer.conn.execute("BEGIN")
        assert importer.import_csv_file(str(csv_path), table, freq) == 1
        importer.conn.execute("ROLLBACK")
        rev2 = connection_revision(importer.conn)
        assert rev2 == rev1
        assert importer.conn.execute(
            f"SELECT close FROM {table} WHERE stock_code = 'DEMO'"
        ).fetchall() == [(10.0,)]
    finally:
        importer.close()

    assert database_revision(db) == [list(row) for row in rev1]


_SHA64_A = "a" * 64
_SHA64_B = "b" * 64
_SHA64_C = "c" * 64
_REGIME_EVENT_FIXTURES = {
    "cninfo_equity_incentive_drafts": (
        "import_cninfo_equity_incentive_drafts_duckdb",
        "events.csv",
        "announcement_id,issuer_stock_code,announcement_timestamp_ms,title,initial_plan_flag,board_approval_verified,board_approval_excerpt_sha256,official_url,content_path,content_sha256",
        [
            f"ann-1,000001.XSHE,1704153600000,Plan T0,true,true,{_SHA64_A},https://static.cninfo.com.cn/a.pdf,p/a.pdf,{_SHA64_A}",
            f"ann-2,000002.XSHE,1704240000000,Plan T1,true,true,{_SHA64_B},https://static.cninfo.com.cn/b.pdf,p/b.pdf,{_SHA64_B}",
            f"ann-3,000003.XSHE,1704499200000,Plan T2,true,true,{_SHA64_C},https://static.cninfo.com.cn/c.pdf,p/c.pdf,{_SHA64_C}",
        ],
        f"ann-3,000003.XSHE,1704499200000,MUTATED FUTURE,true,true,{_SHA64_A},https://static.cninfo.com.cn/c2.pdf,p/c2.pdf,{_SHA64_A}",
        f"ann-bad,BADCODE,1704153600000,Bad,true,true,{_SHA64_A},https://static.cninfo.com.cn/x.pdf,p/x.pdf,{_SHA64_A}",
        "2024-01-04 00:00:00",
    ),
    "cninfo_financial_controller_appointments": (
        "import_cninfo_financial_controller_appointments_duckdb",
        "events.csv",
        "announcement_id,issuer_stock_code,announcement_timestamp_ms,title,appointment_verified,appointment_excerpt_sha256,official_url,content_path,content_sha256",
        [
            f"fc-1,000001.XSHE,1704153600000,CFO T0,true,{_SHA64_A},https://static.cninfo.com.cn/a.pdf,p/a.pdf,{_SHA64_A}",
            f"fc-2,000002.XSHE,1704240000000,CFO T1,true,{_SHA64_B},https://static.cninfo.com.cn/b.pdf,p/b.pdf,{_SHA64_B}",
            f"fc-3,000003.XSHE,1704499200000,CFO T2,true,{_SHA64_C},https://static.cninfo.com.cn/c.pdf,p/c.pdf,{_SHA64_C}",
        ],
        f"fc-3,000003.XSHE,1704499200000,MUTATED FUTURE,true,{_SHA64_A},https://static.cninfo.com.cn/c2.pdf,p/c2.pdf,{_SHA64_A}",
        f"fc-bad,000001.XSHE,1704153600000,Bad,false,{_SHA64_A},https://static.cninfo.com.cn/x.pdf,p/x.pdf,{_SHA64_A}",
        "2024-01-04 00:00:00",
    ),
    "cninfo_material_litigation": (
        "import_cninfo_material_litigation_events_duckdb",
        "events.csv",
        "announcement_id,issuer_stock_code,announcement_timestamp_ms,title,case_id,initial_case_flag,official_url,content_path,content_sha256",
        [
            f"lit-1,000001.XSHE,1704153600000,Lit T0,CASE-1,true,https://static.cninfo.com.cn/a.pdf,p/a.pdf,{_SHA64_A}",
            f"lit-2,000002.XSHE,1704240000000,Lit T1,CASE-2,true,https://static.cninfo.com.cn/b.pdf,p/b.pdf,{_SHA64_B}",
            f"lit-3,000003.XSHE,1704499200000,Lit T2,CASE-3,true,https://static.cninfo.com.cn/c.pdf,p/c.pdf,{_SHA64_C}",
        ],
        f"lit-3,000003.XSHE,1704499200000,MUTATED FUTURE,CASE-3X,true,https://static.cninfo.com.cn/c2.pdf,p/c2.pdf,{_SHA64_A}",
        f"lit-bad,000001.XSHE,1704153600000,Bad,,true,https://static.cninfo.com.cn/x.pdf,p/x.pdf,{_SHA64_A}",
        "2024-01-04 00:00:00",
    ),
    "csrc_issuer_penalty": (
        "import_csrc_issuer_penalty_events_duckdb",
        "issuer_penalty_events.csv",
        "publication_timestamp,publication_date,decision_document_date,decision_number,issuer_stock_code,issuer_alias,subject_role,final_decision_category,title,official_url,content_sha256",
        [
            f"2024-01-02 09:00:00,2024-01-02,2024-01-01,DEC-1,000001.XSHE,AliasA,listed_issuer,fine,Pen T0,https://www.csrc.gov.cn/a,{_SHA64_A}",
            f"2024-01-03 09:00:00,2024-01-03,2024-01-02,DEC-2,000002.XSHE,AliasB,listed_issuer,fine,Pen T1,https://www.csrc.gov.cn/b,{_SHA64_B}",
            f"2024-01-04 09:00:00,2024-01-04,2024-01-03,DEC-3,000003.XSHE,AliasC,listed_issuer,fine,Pen T2,https://www.csrc.gov.cn/c,{_SHA64_C}",
        ],
        f"2024-01-04 09:00:00,2024-01-04,2024-01-03,DEC-3X,000003.XSHE,MUTATED,listed_issuer,fine,MUTATED FUTURE,https://www.csrc.gov.cn/c2,{_SHA64_A}",
        f"2024-01-02 09:00:00,2024-01-02,2024-01-01,DEC-X,000001.XSHE,Bad,individual,fine,Bad,https://www.csrc.gov.cn/x,{_SHA64_A}",
        "2024-01-03 09:00:00",
    ),
    "exchange_final_discipline": (
        "import_exchange_final_discipline_events_duckdb",
        "events.csv",
        "exchange,decision_id,issuer_stock_code,issuer_role,sanction_type,publication_timestamp,publication_precision,title,official_url,content_path,content_sha256",
        [
            f"SSE,D-1,600001.XSHG,listed_issuer,公开谴责,2024-01-02 10:00:00,second,Ex T0,https://sse.example/a,p/a,{_SHA64_A}",
            f"SZSE,D-2,000002.XSHE,listed_issuer,通报批评,2024-01-03 10:00:00,second,Ex T1,https://szse.example/b,p/b,{_SHA64_B}",
            f"SSE,D-3,600003.XSHG,listed_issuer,公开谴责,2024-01-04 10:00:00,second,Ex T2,https://sse.example/c,p/c,{_SHA64_C}",
        ],
        f"SSE,D-3,600003.XSHG,listed_issuer,通报批评,2024-01-04 10:00:00,second,MUTATED FUTURE,https://sse.example/c2,p/c2,{_SHA64_A}",
        f"BSE,D-BAD,600001.XSHG,listed_issuer,公开谴责,2024-01-02 10:00:00,second,Bad,https://bse.example/x,p/x,{_SHA64_A}",
        "2024-01-03 10:00:00",
    ),
}


@pytest.mark.parametrize("spec_key", sorted(_REGIME_EVENT_FIXTURES))
def test_regime_event_importers_table_driven_pit_prefix_invariance_nere3274(tmp_path: Path, spec_key: str) -> None:
    """NERE-3274 (I1): All 5 table-driven event importers preserve exact PIT historical prefixes
    under truncation and future-event perturbation, and reject invalid/duplicate rows."""
    import importlib
    from data_pipeline.loaders._regime_events import REGIME_EVENT_SPECS, import_regime_events

    mod_name, csv_name, header, rows, mutated_future, bad_row, cutoff = _REGIME_EVENT_FIXTURES[spec_key]
    spec = REGIME_EVENT_SPECS[spec_key]
    mod = importlib.import_module(f"data_pipeline.loaders.{mod_name}")

    def _run_variant(tag: str, variant_rows: list[str], *, via_cli: bool = False) -> list[tuple]:
        src = tmp_path / f"{spec_key}_{tag}_src"
        src.mkdir()
        (src / csv_name).write_text("\n".join([header, *variant_rows]) + "\n", encoding="utf-8")
        db = tmp_path / f"{spec_key}_{tag}.duckdb"
        if via_cli:
            assert mod.main(["--source", str(src), "--db", str(db), "--memory-limit", "512MB"]) == 0
        else:
            res = import_regime_events(spec_key, src, db, memory_limit="512MB")
            assert res["staged"] == len(variant_rows) and res["after"] == len(variant_rows)
        order_by = ", ".join(spec.pk_columns)
        with duckdb.connect(str(db), read_only=True) as conn:
            return conn.execute(
                f"SELECT * FROM {spec.table_name} WHERE {spec.pit_timestamp_column} <= CAST(? AS TIMESTAMP) ORDER BY {order_by}",
                [cutoff],
            ).fetchall()

    prefix_truncated = _run_variant("trunc", rows[:2], via_cli=True)
    prefix_full = _run_variant("full", rows)
    prefix_perturbed = _run_variant("perturbed", [*rows[:2], mutated_future])
    assert len(prefix_truncated) == 2
    assert prefix_full == prefix_truncated
    assert prefix_perturbed == prefix_truncated

    # Invalid rows and duplicate keys both fail atomically.
    for fail_tag, bad_rows in [("bad", [bad_row]), ("dup", [rows[0], rows[0]])]:
        src = tmp_path / f"{spec_key}_{fail_tag}_src"
        src.mkdir()
        (src / csv_name).write_text("\n".join([header, *bad_rows]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=spec.error_label):
            import_regime_events(spec_key, src, tmp_path / f"{spec_key}_{fail_tag}.duckdb")


def test_loader_memory_limit_parameterized_no_hardcoded_8gb_nere3274(tmp_path: Path, monkeypatch) -> None:
    """NERE-3274: DuckDB loader memory_limit resolves via CLI/env/default and applies cleanly."""
    from data_pipeline.loaders._path_defaults import DEFAULT_LOADER_MEMORY_LIMIT, resolve_loader_memory_limit
    from data_pipeline.loaders.factor_data_to_duckdb import DuckDBFactorImporter
    from data_pipeline.loaders.price_data_to_duckdb import DuckDBPriceImporter

    monkeypatch.delenv("ALPHAKILN_DUCKDB_MEMORY_LIMIT", raising=False)
    monkeypatch.delenv("QUANT_DATA_STORE_MEMORY_LIMIT", raising=False)
    assert resolve_loader_memory_limit() == DEFAULT_LOADER_MEMORY_LIMIT
    monkeypatch.setenv("ALPHAKILN_DUCKDB_MEMORY_LIMIT", "1GB")
    assert resolve_loader_memory_limit() == "1GB"
    assert resolve_loader_memory_limit("512MB") == "512MB"
    with pytest.raises(ValueError, match="Invalid DuckDB memory_limit"):
        resolve_loader_memory_limit("8GB; DROP TABLE x")

    for cls, name in [(DuckDBPriceImporter, "price.duckdb"), (DuckDBFactorImporter, "factor.duckdb")]:
        imp = cls(db_path=str(tmp_path / name), export_parquet=False, memory_limit="512MB")
        try:
            conn = imp.connect()
            reported = conn.execute("SELECT current_setting('memory_limit')").fetchone()[0].replace(" ", "")
            assert reported == "488.2MiB"
        finally:
            imp.close()


@pytest.mark.parametrize(
    ("stock_code", "raw_paused"),
    [
        ("000001.XSHE", ""),
        ("000001.XSHE", "invalid"),
        ("000001.XSHE", "0.4"),
        ("000001.XSHE", "1.4"),
        ("000001.XSHE", "2"),
        ("000001.XSHE", "-1"),
        ("", "1"),
        ("   ", "0"),
    ],
)
def test_paused_loader_rejects_invalid_and_rolls_back_nere3773(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stock_code: str, raw_paused: str
) -> None:
    """NERE-3773 (C3, I2/I4): Paused loader rejects empty, non-binary, float, and blank stock_code rows."""
    from data_pipeline.loaders import import_all_a_paused_daily_duckdb as paused_loader

    src = tmp_path / "paused_bad"
    src.mkdir()
    (src / "paused_daily_2024.csv").write_text(
        "run_id,partition_year,date,stock_code,paused,source_snapshot_date\n"
        f"r1,2024,2024-01-02,{stock_code},{raw_paused},2024-01-03\n",
        encoding="utf-8",
    )
    db = tmp_path / "paused.duckdb"
    monkeypatch.setattr(sys, "argv", ["paused", "--source", str(src), "--db", str(db)])
    with pytest.raises(ValueError, match="invalid paused staging rows: bad=1"):
        paused_loader.main()
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'regime_all_a_paused_daily_v1'"
        ).fetchone() == (0,)


def test_paused_loader_accepts_binary_flags_nere3773(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3773 (C3, I2/I4): Valid 0/1 paused rows persist cleanly as UTINYINT."""
    from data_pipeline.loaders import import_all_a_paused_daily_duckdb as paused_loader

    src = tmp_path / "paused_ok"
    src.mkdir()
    (src / "paused_daily_2024.csv").write_text(
        "run_id,partition_year,date,stock_code,paused,source_snapshot_date\n"
        "r1,2024,2024-01-02,000001.XSHE,0,2024-01-03\n"
        "r1,2024,2024-01-03,000001.XSHE,1,2024-01-04\n",
        encoding="utf-8",
    )
    db = tmp_path / "paused_ok.duckdb"
    monkeypatch.setattr(sys, "argv", ["paused", "--source", str(src), "--db", str(db)])
    assert paused_loader.main() == 0
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT date, paused FROM regime_all_a_paused_daily_v1 ORDER BY date"
        ).fetchall() == [(conn.execute("SELECT DATE '2024-01-02'").fetchone()[0], 0), (conn.execute("SELECT DATE '2024-01-03'").fetchone()[0], 1)]
        col_types = {row[0]: row[1] for row in conn.execute("DESCRIBE regime_all_a_paused_daily_v1").fetchall()}
        assert col_types["paused"] == "UTINYINT"


_REGIME_NULL_CASES = [
    ("cninfo_equity_incentive_drafts", col, "")
    for col in (
        "announcement_id",
        "issuer_stock_code",
        "announcement_timestamp_ms",
        "initial_plan_flag",
        "board_approval_verified",
        "board_approval_excerpt_sha256",
        "official_url",
        "content_sha256",
    )
] + [
    ("cninfo_equity_incentive_drafts", "announcement_id", "   "),
] + [
    ("cninfo_financial_controller_appointments", col, "")
    for col in (
        "announcement_id",
        "issuer_stock_code",
        "announcement_timestamp_ms",
        "appointment_verified",
        "appointment_excerpt_sha256",
        "official_url",
        "content_sha256",
    )
] + [
    ("cninfo_material_litigation", col, "")
    for col in (
        "announcement_id",
        "issuer_stock_code",
        "announcement_timestamp_ms",
        "case_id",
        "initial_case_flag",
        "official_url",
        "content_sha256",
    )
] + [
    ("cninfo_material_litigation", "case_id", "   "),
] + [
    ("csrc_issuer_penalty", col, "")
    for col in (
        "publication_timestamp",
        "publication_date",
        "issuer_stock_code",
        "subject_role",
        "official_url",
        "content_sha256",
    )
] + [
    ("exchange_final_discipline", col, "")
    for col in (
        "exchange",
        "decision_id",
        "issuer_stock_code",
        "issuer_role",
        "sanction_type",
        "publication_timestamp",
        "content_sha256",
    )
] + [
    ("exchange_final_discipline", "decision_id", "   "),
]


@pytest.mark.parametrize(("spec_key", "blank_column", "bad_value"), _REGIME_NULL_CASES)
def test_regime_events_null_required_columns_rejected_nere3773(
    tmp_path: Path, spec_key: str, blank_column: str, bad_value: str
) -> None:
    """NERE-3773 (C4, I1/I2): Every validated column across all 5 regime tables fails closed on NULL/blank."""
    from data_pipeline.loaders._regime_events import REGIME_EVENT_SPECS, import_regime_events

    _, csv_name, header, rows, _, _, _ = _REGIME_EVENT_FIXTURES[spec_key]
    spec = REGIME_EVENT_SPECS[spec_key]
    cols = header.split(",")
    vals = rows[0].split(",")
    idx = cols.index(blank_column)
    vals[idx] = bad_value

    tag = "ws" if bad_value else "null"
    src = tmp_path / f"{spec_key}_{blank_column}_{tag}"
    src.mkdir()
    (src / csv_name).write_text("\n".join([header, ",".join(vals)]) + "\n", encoding="utf-8")
    db = tmp_path / f"{spec_key}_{blank_column}_{tag}.duckdb"

    with pytest.raises(ValueError, match=f"{spec.error_label}: bad=1"):
        import_regime_events(spec_key, src, db)
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            f"SELECT COUNT(*) FROM information_schema.tables WHERE table_name = '{spec.table_name}'"
        ).fetchone() == (0,)


def test_industry_membership_partitions_coalesce_merge_and_conflict_nere3773(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3773 (C5, I2/I4): Supplemental partitions preserve non-nulls, merge complements, reject conflicts."""
    from data_pipeline.loaders import import_industry_membership_partitions_duckdb as ind_loader

    db = tmp_path / "industry.duckdb"
    hdr = "date,stock_code,sw_l1_code,sw_l1_name,sw_l2_code,sw_l2_name,zjw_code,zjw_name\n"

    # 1. Seed full 6-column row.
    src_full = tmp_path / "full"
    src_full.mkdir()
    (src_full / "industry_membership_2024.csv").write_text(
        hdr + "2024-01-02,000001.XSHE,L1,One,L2,Two,C,Three\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["ind", "--source", str(src_full), "--db", str(db)])
    assert ind_loader.main() == 0

    # 2. Supplemental partition with only (L1b, OneB) and empty remaining 4 columns preserves existing non-nulls.
    src_supp = tmp_path / "supp"
    src_supp.mkdir()
    (src_supp / "industry_membership_2024.csv").write_text(
        hdr + "2024-01-02,000001.XSHE,L1b,OneB, , , ,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["ind", "--source", str(src_supp), "--db", str(db)])
    assert ind_loader.main() == 0
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT sw_l1_code, sw_l1_name, sw_l2_code, sw_l2_name, zjw_code, zjw_name "
            "FROM industry_membership WHERE stock_code = '000001.XSHE'"
        ).fetchall() == [("L1b", "OneB", "L2", "Two", "C", "Three")]

    # 3. Same-batch complementary partitions merge into one complete row.
    src_merge = tmp_path / "merge"
    src_merge.mkdir()
    (src_merge / "industry_membership_part1.csv").write_text(
        "date,stock_code,sw_l1_code,sw_l1_name\n"
        "2024-01-03,000002.XSHE,L1m,OneM\n",
        encoding="utf-8",
    )
    (src_merge / "industry_membership_part2.csv").write_text(
        "date,stock_code,sw_l2_code,sw_l2_name,zjw_code,zjw_name\n"
        "2024-01-03,000002.XSHE,L2m,TwoM,Cm,ThreeM\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["ind", "--source", str(src_merge), "--db", str(db)])
    assert ind_loader.main() == 0
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT sw_l1_code, sw_l1_name, sw_l2_code, sw_l2_name, zjw_code, zjw_name "
            "FROM industry_membership WHERE stock_code = '000002.XSHE'"
        ).fetchall() == [("L1m", "OneM", "L2m", "TwoM", "Cm", "ThreeM")]

    # 4. Same-batch conflicting non-null values raise ValueError and roll back cleanly.
    src_conflict = tmp_path / "conflict"
    src_conflict.mkdir()
    (src_conflict / "industry_membership_part1.csv").write_text(
        hdr + "2024-01-02,000001.XSHE,L1x,OneX,,,,\n",
        encoding="utf-8",
    )
    (src_conflict / "industry_membership_part2.csv").write_text(
        hdr + "2024-01-02,000001.XSHE,L1y,OneY,,,,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["ind", "--source", str(src_conflict), "--db", str(db)])
    with pytest.raises(ValueError, match="Conflicting industry membership values"):
        ind_loader.main()
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT sw_l1_code, sw_l1_name, sw_l2_code, sw_l2_name, zjw_code, zjw_name "
            "FROM industry_membership WHERE stock_code = '000001.XSHE'"
        ).fetchall() == [("L1b", "OneB", "L2", "Two", "C", "Three")]


@pytest.mark.parametrize(
    ("header", "row", "code"),
    [
        ("sw_l1_name", "New", "L1"),
        ("SW_L1_CODE,SW_L1_NAME,sw_l2_code", "L1b,New,L2", "L1b"),
    ],
)
def test_industry_sparse_or_uppercase_patch_nere3773(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str, row: str, code: str
) -> None:
    """NERE-3773 R1 P1 (C5): Name-only patches and uppercase headers upsert without data loss."""
    from data_pipeline.loaders import import_industry_membership_partitions_duckdb as loader

    db = tmp_path / "industry.duckdb"
    src = tmp_path / "industry_membership_a.csv"
    monkeypatch.setattr(sys, "argv", ["loader", "--source", str(tmp_path), "--db", str(db)])
    src.write_text(
        "date,stock_code,sw_l1_code,sw_l1_name,sw_l2_code\n2024-01-02,A,L1,Old,L2\n",
        encoding="utf-8",
    )
    assert loader.main() == 0
    src.write_text(f"date,stock_code,{header}\n2024-01-02,A,{row}\n", encoding="utf-8")
    assert loader.main() == 0
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT sw_l1_code, sw_l1_name, sw_l2_code FROM industry_membership"
        ).fetchall() == [(code, "New", "L2")]


@pytest.mark.parametrize(
    ("module", "table", "file", "header", "row"),
    [
        (
            "import_all_a_paused_daily_duckdb",
            "regime_all_a_paused_daily_v1",
            "paused_daily_a.csv",
            "run_id,partition_year,date,stock_code,paused,source_snapshot_date",
            "r,2024,31/01/2024,A,0,31/01/2024",
        ),
        (
            "import_industry_membership_partitions_duckdb",
            "industry_membership",
            "industry_membership_a.csv",
            "date,stock_code,sw_l1_code,sw_l1_name,sw_l2_code,sw_l2_name,zjw_code,zjw_name",
            "31/01/2024,A,L1,One,L2,Two,C,Three",
        ),
    ],
)
def test_loader_preserves_csv_date_inference_nere3773(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: str,
    table: str,
    file: str,
    header: str,
    row: str,
) -> None:
    """NERE-3773 R1 P1 (I2): Paused and industry loaders preserve DuckDB CSV date inference."""
    import importlib

    db = tmp_path / "out.duckdb"
    (tmp_path / file).write_text(f"{header}\n{row}\n", encoding="utf-8")
    loader = importlib.import_module(f"data_pipeline.loaders.{module}")
    monkeypatch.setattr(sys, "argv", [module, "--source", str(tmp_path), "--db", str(db)])
    assert loader.main() == 0
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(f"SELECT CAST(date AS VARCHAR) FROM {table}").fetchall() == [
            ("2024-01-31",)
        ]


def test_imported_pause_masks_only_halt_session_nere3773(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3773 R1 P1 (I4): Imported pause flags mask halt sessions and survive rejected bad patches."""
    import pandas as pd
    from data_pipeline.loaders import import_all_a_paused_daily_duckdb as loader
    from utils.jq_ashare_local.microstructure import AShareMicrostructure
    from utils.session_calendar import SessionCalendar

    days = ["2024-01-05", "2024-01-08", "2024-01-09"]
    db = tmp_path / "paused.duckdb"
    src = tmp_path / "paused_daily_a.csv"
    header = "run_id,partition_year,date,stock_code,paused,source_snapshot_date\n"
    src.write_text(
        header + "".join(f"r,2024,{d},A,{f},{d}\n" for d, f in zip(days, (0, 1, 0))),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["loader", "--source", str(tmp_path), "--db", str(db)])
    assert loader.main() == 0
    src.write_text(header + f"r,2024,{days[1]},A,0.4,{days[1]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad=1"):
        loader.main()
    grid = pd.DataFrame({"session_id": days, "raw_close": [10.0, 10.0, 10.0]})
    calendar = SessionCalendar.from_sessions(days, days[0], days[-1])
    with duckdb.connect(str(db), read_only=True) as conn:
        # D7=A: missing RAW daily price limits fail closed.
        missing_limits_mask = AShareMicrostructure(conn, calendar).tradability_mask(
            grid, instrument_id="A", exclude_st=False
        )
        assert missing_limits_mask.tolist() == [False, False, False]
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, "
            "close DOUBLE, high_limit DOUBLE, low_limit DOUBLE)"
        )
        conn.executemany(
            "INSERT INTO price_data_daily VALUES (?, 'A', 10.0, 11.0, 9.0)",
            [(d,) for d in days],
        )
    with duckdb.connect(str(db), read_only=True) as conn:
        mask = AShareMicrostructure(conn, calendar).tradability_mask(
            grid, instrument_id="A", exclude_st=False
        )
        assert mask.tolist() == [True, False, True]


def test_industry_name_only_new_key_preserves_snapshot_nere3779(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from data_pipeline.loaders import import_industry_membership_partitions_duckdb as loader
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures
    from utils.session_calendar import SessionCalendar

    db = tmp_path / "industry.duckdb"
    src = tmp_path / "industry_membership_a.csv"
    monkeypatch.setattr(sys, "argv", ["loader", "--source", str(tmp_path), "--db", str(db)])
    header = "date,stock_code,sw_l1_code,sw_l1_name,sw_l2_code,sw_l2_name,zjw_code,zjw_name\n"
    src.write_text(header + "2024-01-05,A,L1,Old,L2,Other,C,Third\n", encoding="utf-8")
    assert loader.main() == 0
    src.write_text(header + "2024-01-08,B,,NameWithoutCode,,,,\n", encoding="utf-8")
    assert loader.main() == 0

    cal = SessionCalendar("XSHG", "2024-01-05", "2024-01-08")
    grid = cal.bar_grid("1d").assign(instrument_id="A")
    feature = "industry_membership.sw_l1_code"
    with duckdb.connect(str(db), read_only=True) as conn:
        result = AShareAuxFeatures(conn, cal).read_aux_features(grid, features=[feature])
        assert result.sort_values("timestamp_utc")[feature].tolist() == ["L1", "L1"]
        assert conn.execute("SELECT stock_code FROM industry_membership").fetchall() == [("A",)]

    src.write_text(
        "date,stock_code,sw_l1_name\n2024-01-05,A,New\n2024-01-08,B,NameWithoutCode\n",
        encoding="utf-8",
    )
    (tmp_path / "industry_membership_b.csv").write_text(
        "date,stock_code,sw_l1_code\n2024-01-08,B,L3\n", encoding="utf-8",
    )
    assert loader.main() == 0
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT stock_code, sw_l1_code, sw_l1_name FROM industry_membership ORDER BY date"
        ).fetchall() == [("A", "L1", "New"), ("B", "L3", "NameWithoutCode")]
        result = AShareAuxFeatures(conn, cal).read_aux_features(grid, features=[feature])
        assert result.session_id.tolist() == ["2024-01-05"]
