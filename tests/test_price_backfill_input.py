import csv
import hashlib
import json

import duckdb
import pytest

from data_pipeline.loaders.import_price_backfill_duckdb import (
    import_partition,
    RAW_FIELDS,
)
from data_pipeline.loaders.schema_registry import get_table_ddl
from utils.data_store import DataRef, migrate_table, read_reference
from utils.input_store import publish_input_batch


def test_monthly_backfill_keeps_checks_and_resumes_only_its_own_staging(
    tmp_path, monkeypatch
):
    source, live, staging = (
        tmp_path / name for name in ("old.duckdb", "input.duckdb", "staging.duckdb")
    )
    columns = [
        "stock_code",
        "date",
        "open",
        "close",
        "high",
        "low",
        "volume",
        "money",
        "factor",
    ]
    with duckdb.connect(str(source)) as conn:
        conn.execute(
            "CREATE TABLE price_data_5m(stock_code VARCHAR, date TIMESTAMP, open DOUBLE, close DOUBLE, high DOUBLE, low DOUBLE, volume BIGINT, money DOUBLE, factor DOUBLE, PRIMARY KEY(stock_code,date))"
        )
        conn.execute(
            "INSERT INTO price_data_5m VALUES ('a','2019-01-02 10:00:00',10,10,10,10,100,1000,1),('b','2019-01-03 10:00:00',NULL,12,12,12,100,1000,1),('outside','2019-02-01 10:00:00',20,20,20,20,100,1000,1)"
        )
    original = migrate_table(source, live, "price_data_5m", role="input", execute=True)[
        "ref"
    ]
    source.unlink()
    bindings = {"input_db": str(live), "inputs": {"price_data_5m": original}}
    monkeypatch.setenv("QUANT_INPUT_PARENT_BINDINGS", json.dumps(bindings))
    monkeypatch.setenv("QUANT_INPUT_BATCH_STAGING", "1")
    partition = tmp_path / "csv" / "2019-01"
    partition.mkdir(parents=True)
    data = partition / "prices.csv"
    with data.open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(
            [
                ["a", "2019-01-02 10:00:00", 11, 11, 11, 11, 100, 1000, 2],
                ["b", "2019-01-03 10:00:00", 12, 12, 12, 12, 100, 1000, 2],
                ["c", "2019-01-04 10:00:00", 13, 13, 13, 13, 100, 1000, 2],
            ]
        )
    manifest = {
        "rows": 3,
        "sha256": {"prices.csv": hashlib.sha256(data.read_bytes()).hexdigest()},
    }
    (partition / "manifest.json").write_text(json.dumps(manifest))
    # Legacy success is unrelated to the new database and must never skip this batch.
    (partition / "imported.json").write_text('{"legacy": true}')
    with pytest.raises(ValueError, match="existing/source conflicts"):
        import_partition(staging, partition, defer_factors=True)
    with duckdb.connect(str(staging), read_only=True) as conn:
        assert "price_data_5m" not in {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    (partition / "replace_conflicts.json").write_text(
        json.dumps({"partition": "2019-01", "replace_fields": RAW_FIELDS})
    )
    result = import_partition(staging, partition, defer_factors=True)
    assert (
        result["inserted"]
        == result["repaired"]
        == result["replaced_conflict_rows"]
        == 1
    )
    assert import_partition(staging, partition, defer_factors=True) == result
    assert (partition / "imported.json").read_text() == '{"legacy": true}'
    assert not (partition / "existing_conflicts_before_replace.parquet").exists()
    with duckdb.connect(str(staging), read_only=True) as conn:
        assert conn.execute(
            "SELECT stock_code, open, factor FROM price_data_5m ORDER BY stock_code"
        ).fetchall() == [("a", 11, 1), ("b", 12, 1), ("c", 13, 2)]
    published = publish_input_batch(
        live,
        staging,
        tables=["price_data_5m"],
        metadata={
            "source": str(partition),
            "source_hash": manifest["sha256"]["prices.csv"],
            "loader_hash": "loader",
        },
        parents=bindings["inputs"],
    )["results"][0]
    assert published["changed_rows"] == 3 and published["audit"]["rows"] == 4
    assert read_reference(live, DataRef(**original)).sort_values("stock_code")[
        "close"
    ].tolist() == [10, 12, 20]
    assert read_reference(live, DataRef(**published["ref"])).sort_values("stock_code")[
        "close"
    ].tolist() == [11, 12, 13, 20]
    # A receipt left behind after losing a partition's staged rows cannot report success.
    with duckdb.connect(str(staging)) as conn:
        conn.execute("DELETE FROM price_data_5m WHERE stock_code='c'")
    with pytest.raises(ValueError, match="staging no longer matches"):
        import_partition(staging, partition, defer_factors=True)


@pytest.fixture(params=["standard", "legacy"])
def monthly(tmp_path, request):
    db = tmp_path / "test.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute(get_table_ddl("price_data_5m"))
    directory = tmp_path / "2019-01"
    directory.mkdir()

    def write(rows):
        data = directory / "prices.csv"
        columns = ["stock_code", "date", *RAW_FIELDS, "factor", "paused"]
        with data.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        hashes = {"prices.csv": hashlib.sha256(data.read_bytes()).hexdigest()}
        manifest = {"rows": len(rows), "sha256": hashes}
        if request.param == "standard":
            manifest["partition"] = directory.name
            config = {
                "partition": directory.name,
                "run_id": "synthetic",
                "entries": [
                    {
                        "stock_code": "a",
                        "start": "2019-01-01",
                        "end": "2019-01-31",
                        "expected_rows": len(rows),
                    }
                ],
            }
            config_file = directory / "config.json"
            config_file.write_text(json.dumps(config))
            hashes["config.json"] = hashlib.sha256(config_file.read_bytes()).hexdigest()
            result = dict(
                partition=directory.name,
                run_id="synthetic",
                fields=columns,
                config_sha256=hashes["config.json"],
                rows=len(rows),
                availability=[{"stock_code": "a"}],
            )
            result_file = directory / "result.json"
            result_file.write_text(json.dumps(result))
            hashes["result.json"] = hashlib.sha256(result_file.read_bytes()).hexdigest()
        (directory / "manifest.json").write_text(json.dumps(manifest))
        return directory

    return db, write


def _bar(date, **values):
    fields = dict(open=10, close=10, high=10, low=10, volume=100, money=1000, factor=1, paused=0)
    fields.update(values)
    return ["a", date, *fields.values()]


def test_missing_adjustment_factor_is_sql_null(monthly):
    db, write = monthly
    part = write([
        _bar("2019-01-04 15:00"),
        _bar("2019-01-07 09:35", factor="NaN"),
    ])
    assert import_partition(db, part)["inserted"] == 2
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute(
            "SELECT factor, factor IS NULL FROM price_data_5m ORDER BY date"
        ).fetchall() == [(1.0, False), (None, True)]


@pytest.mark.parametrize(
    "bad",
    [
        {"open": "NaN", "volume": -5, "money": -1},
        {"close": "+Inf"},
        {"money": "-Inf"},
        {"money": -1},
        {"volume": -0.1},
        {"volume": "NaN"},
        {"low": -1},
        {"high": 0},
        {"factor": "Inf"},
        {"factor": "-Inf"},
        {"factor": -1},
        {"high": "invalid"},
        {"volume": 1.5},
        {"money": "NaN"},
    ],
)
def test_invalid_backfill_is_atomic(monthly, bad):
    db, write = monthly
    part = write([_bar("2019-01-04 15:00"), _bar("2019-01-07 09:35", **bad)])
    with pytest.raises(ValueError, match="Invalid monthly"):
        import_partition(db, part, defer_factors=True)
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute("SELECT * FROM price_data_5m").fetchall() == []
    assert not (part / "imported.json").exists()


@pytest.mark.parametrize("missing", ["open", "volume", "money"])
def test_unrepairable_backfill_rolls_back(monthly, missing):
    db, write = monthly
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            """INSERT INTO price_data_5m VALUES
            ('a','2019-01-07 09:35','NaN',10,10,10,-5,-1,1)"""
        )
    part = write([_bar("2019-01-04 15:00"), _bar("2019-01-07 09:35", **{missing: None})])
    with pytest.raises(ValueError, match="repair"):
        import_partition(db, part)
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute("SELECT isnan(open),volume,money FROM price_data_5m").fetchall() == [
            (True, -5, -1)
        ]
    assert not (part / "imported.json").exists()


@pytest.mark.parametrize("defer_factors,source_factor", [(True, 1), (False, "NaN")])
def test_backfill_cannot_leave_corrupt_factor(monthly, defer_factors, source_factor):
    db, write = monthly
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            """INSERT INTO price_data_5m VALUES
            ('a','2019-01-07 09:35',10,10,10,10,100,1000,'Inf')"""
        )
    part = write([_bar("2019-01-04 15:00"), _bar("2019-01-07 09:35", factor=source_factor)])
    with pytest.raises(ValueError, match="repair"):
        import_partition(db, part, defer_factors=defer_factors)
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute("SELECT factor FROM price_data_5m").fetchall() == [(float("inf"),)]
    assert not (part / "imported.json").exists()


def test_backfill_repairs_only_invalid_fields_across_pause(monthly):
    db, write = monthly
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            """INSERT INTO price_data_5m VALUES
            ('a','2019-01-08 09:35','NaN','Inf',10,10,-5,-1,'Inf')"""
        )
    part = write(
        [
            _bar("2019-01-04 15:00"),
            _bar(
                "2019-01-07 09:35",
                open=None,
                close=None,
                high=None,
                low=None,
                volume=0,
                money=0,
                factor=None,
                paused=1,
            ),
            _bar("2019-01-08 09:35", high=None),
        ]
    )
    result = import_partition(db, part)
    assert (result["inserted"], result["repaired"], result["replaced_conflict_rows"]) == (2, 1, 0)
    assert import_partition(db, part) == result
    with duckdb.connect(str(db), read_only=True) as conn:
        assert (
            conn.execute(
                """SELECT strftime(date,'%d %H:%M'),open,close,high,volume,money,factor
            FROM price_data_5m ORDER BY date"""
            ).fetchall()
            == [
                ("04 15:00", 10, 10, 10, 100, 1000, 1),
                ("07 09:35", None, None, None, 0, 0, None),
                ("08 09:35", 10, 10, 10, 100, 1000, 1),
            ]
        )


@pytest.mark.parametrize("duplicate", ["source", "target"])
def test_backfill_rejects_duplicate_keys(monthly, duplicate):
    db, write = monthly
    rows = [_bar("2019-01-04 15:00")]
    with duckdb.connect(str(db)) as conn:
        if duplicate == "target":
            conn.execute("CREATE OR REPLACE TABLE price_data_5m AS SELECT * FROM price_data_5m")
            conn.execute(
                """INSERT INTO price_data_5m SELECT 'a','2019-01-04 15:00',
                         10,10,10,10,100,1000,1 FROM range(2)"""
            )
        else:
            rows.append(_bar("2019-01-04 15:00:00"))
    part = write(rows)
    with pytest.raises(ValueError, match="duplicat"):
        import_partition(db, part)
    assert not (part / "imported.json").exists()
    with duckdb.connect(str(db), read_only=True) as conn:
        assert conn.execute("SELECT count(*) FROM price_data_5m").fetchone()[0] == (
            2 if duplicate == "target" else 0
        )


@pytest.mark.parametrize("k", [0.25, 1, 4])
def test_factor_overlap_and_replay(monthly, k):
    db, write = monthly
    price, volume = 10 * k, int(100 / k)
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            """INSERT INTO price_data_5m
            SELECT 'a', start_time + i * interval '5 minutes', ?, ?, ?, ?, ?, 1000, 2
            FROM (VALUES (timestamp '2019-01-04 09:35'), (timestamp '2019-01-04 13:05'))
            AS t(start_time) CROSS JOIN range(24) AS r(i)""",
            [price] * 4 + [volume],
        )
        dates = [
            row[0]
            for row in conn.execute("SELECT date FROM price_data_5m ORDER BY date").fetchall()
        ]
    scaled = dict(open=price, close=price, high=price, low=price, volume=volume)
    rows = [_bar(date, **scaled) for date in dates]
    rows.append(_bar("2019-01-07 09:35", **scaled, factor=1.5))
    # Even a finite new factor can overflow after aligning the reference date.
    part = write([*rows[:-1], _bar("2019-01-07 09:35", factor=1e308)])
    with pytest.raises(ValueError, match="normalized factor"):
        import_partition(db, part)
    assert not (part / "imported.json").exists()
    part = write(rows)
    result = import_partition(db, part)
    assert result["inserted"] == 1
    assert result["factor_overlap_normalizations"] == [
        dict(stock_code="a", scale=2, overlap_rows=48, ratio_min=2, ratio_max=2)
    ]
    assert import_partition(db, part) == result
    with duckdb.connect(str(db), read_only=True) as conn:
        assert (
            conn.execute(
                """SELECT factor, close*volume, money FROM price_data_5m
                            ORDER BY date"""
            ).fetchall()
            == [(2, 1000, 1000)] * 48 + [(3, 1000, 1000)]
        )
