import duckdb
import pytest
import data_pipeline.loaders.factor_data_to_duckdb as module
from utils.data_revision import advance_revision, connection_revision

@pytest.mark.parametrize('bad',['garbage','2024-02-30','01/02/2024','2024-1-2','2024-01-02 extra'])
def test_nonempty_invalid_dates_rollback(tmp_path,bad):
    src=tmp_path/'csv';src.mkdir();(src/'A.csv').write_text(f'date,alpha\n2024-01-02,1\n{bad},2\n')
    imp=module.DuckDBFactorImporter(str(tmp_path/'test.duckdb'));imp.connect()
    try:
        imp.init_factor_table({'date':'VARCHAR','alpha':'DOUBLE'})
        imp.conn.execute("INSERT INTO factor_data VALUES ('A','2024-01-02',9)")
        with pytest.raises(ValueError,match='date'):imp.import_csv_files(str(src))
        assert imp.conn.execute('SELECT * FROM factor_data').fetchall()==[('A','2024-01-02',9.)]
    finally:imp.close()

def test_missing_dates_are_counted_without_return_change(tmp_path,capsys):
    src=tmp_path/'csv';src.mkdir();(src/'A.csv').write_text('date,alpha\n2024-01-02,1\n,2\n   ,3\n')
    imp=module.DuckDBFactorImporter(str(tmp_path/'test.duckdb'))
    try:
        assert imp.import_csv_files(str(src))==(1,1,1)
        assert 'Dropped 2 rows with missing or empty date' in capsys.readouterr().out
    finally:imp.close()

@pytest.mark.parametrize('values',['1\n2024-01-02,2','\n2024-01-02,2','nan\n2024-01-02,2'])
def test_conflicting_duplicate_rolls_back_prior_batch(tmp_path,monkeypatch,values):
    src=tmp_path/'csv';src.mkdir()
    (src/'A.csv').write_text('date,alpha\n2024-01-02,2\n')
    (src/'B.csv').write_text('date,alpha\n2024-01-02,'+values+'\n')
    monkeypatch.setattr(module,'BULK_BATCH_SIZE',1)
    imp=module.DuckDBFactorImporter(str(tmp_path/'test.duckdb'));imp.connect()
    try:
        imp.init_factor_table({'date':'VARCHAR','alpha':'DOUBLE'})
        imp.conn.execute("INSERT INTO factor_data VALUES ('A','2024-01-02',9)")
        with pytest.raises(ValueError,match='Conflicting'):imp.import_csv_files(str(src))
        assert imp.conn.execute('SELECT * FROM factor_data').fetchall()==[('A','2024-01-02',9.)]
    finally:imp.close()

@pytest.mark.parametrize('value',['1','','nan'])
def test_identical_payload_still_deduplicates(tmp_path,value):
    src=tmp_path/'csv';src.mkdir();(src/'A.csv').write_text(f'date,alpha\n2024-01-02,{value}\n2024-01-02,{value}\n')
    imp=module.DuckDBFactorImporter(str(tmp_path/'test.duckdb'))
    try:
        assert imp.import_csv_files(str(src))==(1,1,1)
    finally:imp.close()


@pytest.fixture
def factor_import(tmp_path):
    source = tmp_path / "csv"
    source.mkdir()
    importer = module.DuckDBFactorImporter(str(tmp_path / "test.duckdb"))
    importer.connect()
    try:
        yield importer, source
    finally:
        importer.close()


def test_touched_duplicate_rolls_back_directory(factor_import, monkeypatch, capsys):
    importer, source = factor_import
    conn = importer.conn
    monkeypatch.setattr(module, "BULK_BATCH_SIZE", 1)
    conn.execute("CREATE TABLE factor_data(stock_code VARCHAR, date VARCHAR, alpha DOUBLE, prior DOUBLE)")
    conn.execute("""
        INSERT INTO factor_data VALUES
            ('B','2024-04-02',7,11), ('B','2024-04-02',8,22),
            ('B','2024-04-03',3,4), ('B','2024-04-03',3,4),
            ('C','2024-04-02',5,6), ('C','2024-04-02',5,6)
    """)
    advance_revision(conn)
    before = connection_revision(conn)
    original = conn.execute("SELECT * FROM factor_data ORDER BY ALL").fetchall()
    (source / "A.csv").write_text("date,extra\n2024-04-03,1\n")
    (source / "B.csv").write_text("date,alpha\n2024-04-02,9\n")
    with pytest.raises(ValueError, match="duplicate.*B.*2024-04-02") as error:
        importer.import_csv_files(str(source))
    assert "2024-04-03" not in str(error.value) and "'C'" not in str(error.value)
    output = capsys.readouterr().out
    assert "Progress: 1/2" in output and "Imported " not in output
    assert conn.execute("SELECT * FROM factor_data ORDER BY ALL").fetchall() == original
    assert [r[0] for r in conn.execute("DESCRIBE factor_data").fetchall()] == [
        "stock_code", "date", "alpha", "prior"
    ]
    assert connection_revision(conn) == before

    # Retry with only new keys. Neither the same date nor the same code alone conflicts.
    (source / "B.csv").write_text("date,alpha\n2024-04-08,9\n")
    assert importer.import_csv_files(str(source)) == (2, 2, 2)
    assert connection_revision(conn) != before
    assert conn.execute("SELECT * FROM factor_data ORDER BY ALL").fetchall() == [
        ("A", "2024-04-03", None, None, 1),
        *(row + (None,) for row in original[:4]),
        ("B", "2024-04-08", 9, None, None),
        *(row + (None,) for row in original[4:]),
    ]


@pytest.mark.parametrize("batch_size", [1, 32])
def test_real_column_headers_and_sparse_updates(factor_import, monkeypatch, batch_size):
    importer, source = factor_import
    monkeypatch.setattr(module, "BULK_BATCH_SIZE", batch_size)
    a, b = source / "A.csv", source / "B.csv"
    a.write_text("date,column_alpha,column0,pe_ratio\n2024-04-03,1.5,3.5,8\n2024-04-08,2.5,4.5,7\n")
    b.write_text("date,column_alpha,column0,pe_ratio\n2024-04-03,5,6,7\n")
    query = "SELECT stock_code, date, column_alpha, column0, pe_ratio FROM factor_data ORDER BY ALL"
    assert importer.import_csv_files(str(source)) == (2, 2, 3)
    assert importer.conn.execute(query).fetchall() == [
        ("A", "2024-04-03", 1.5, 3.5, 8),
        ("A", "2024-04-08", 2.5, 4.5, 7),
        ("B", "2024-04-03", 5, 6, 7),
    ]
    a.write_text("date,column0\n2024-04-08,\n")
    b.write_text("date,COLUMN_ALPHA,pe_ratio\n2024-04-03,NaN,0\n")
    assert importer.import_csv_files(str(source)) == (2, 2, 2)
    assert importer.conn.execute(query).fetchall() == [
        ("A", "2024-04-03", 1.5, 3.5, 8),
        ("A", "2024-04-08", 2.5, None, 7),
        ("B", "2024-04-03", None, 6, 0),
    ]


@pytest.mark.parametrize("header", [
    "", "  ", "COLUMN0", " column0 ", "stock_code", "Code", "FILENAME", "rn",
])
def test_invalid_factor_headers(factor_import, header):
    importer, source = factor_import
    (source / "A.csv").write_text(f'date,column0,"{header}"\n2024-04-08,1,2\n')
    with pytest.raises(ValueError, match="Invalid factor CSV header.*A.csv"):
        importer.import_csv_files(str(source))
    assert importer.conn.execute("SHOW TABLES").fetchall() == []


@pytest.mark.parametrize("values", ["Inf", "-Infinity", "1\n2024-04-08,+inf", "text\n2024-04-08,-Inf"])
def test_infinite_factor_rolls_back(factor_import, monkeypatch, values):
    importer, source = factor_import
    monkeypatch.setattr(module, "BULK_BATCH_SIZE", 1)
    (source / "A.csv").write_text("date,alpha\n2024-04-03,0\n")
    (source / "B.csv").write_text(f"date,beta\n2024-04-03,{values}\n")
    with pytest.raises((ValueError, duckdb.InvalidInputException), match="infinite.*beta"):
        importer.import_csv_files(str(source))
    assert importer.conn.execute("SHOW TABLES").fetchall() == []


def test_missing_factor_payloads_match_before_deduplication(factor_import):
    importer, source = factor_import
    (source / "A.csv").write_text(
        "date,alpha,label\n2024-04-03,nan,NaN\n2024-04-03,,\n"
        "2024-04-03,NULL,  \n2024-04-08,1,ok\n"
    )
    assert importer.import_csv_files(str(source)) == (1, 1, 2)
    assert importer.conn.execute("SELECT date,alpha,label FROM factor_data ORDER BY date").fetchall() == [
        ("2024-04-03", None, None), ("2024-04-08", 1, "ok")
    ]


@pytest.mark.parametrize("header,body,projection,expected", [
    (" date ,column_alpha", "1", '"column_alpha"', (1,)),
    ("date, alpha ", "2", '"alpha"', (2,)),
    ("date,Ä,ä", "3,4", '"Ä", "ä"', (3, 4)),
])
def test_valid_factor_header_names(factor_import, header, body, projection, expected):
    importer, source = factor_import
    (source / "A.csv").write_text(
        f"{header}\n2024-04-03,{body}\n", encoding="utf-8"
    )
    assert importer.import_csv_files(str(source)) == (1, 1, 1)
    assert importer.conn.execute(
        f"SELECT date, {projection} FROM factor_data"
    ).fetchall() == [("2024-04-03", *expected)]


def test_distinct_unicode_headers_across_files(factor_import):
    importer, source = factor_import
    (source / "A.csv").write_text("date,Ä\n2024-04-03,1\n", encoding="utf-8")
    (source / "B.csv").write_text("date,ä\n2024-04-08,2\n", encoding="utf-8")
    assert importer.import_csv_files(str(source)) == (2, 2, 2)
    assert importer.conn.execute(
        'SELECT stock_code, "Ä", "ä" FROM factor_data ORDER BY stock_code'
    ).fetchall() == [("A", 1, None), ("B", None, 2)]


def test_infinite_factor_without_date_rolls_back(factor_import):
    importer, source = factor_import
    (source / "A.csv").write_text("date,alpha\n2024-04-03,1\n,+Inf\n")
    with pytest.raises((ValueError, duckdb.InvalidInputException), match="infinite.*alpha"):
        importer.import_csv_files(str(source))
    assert importer.conn.execute("SHOW TABLES").fetchall() == []
