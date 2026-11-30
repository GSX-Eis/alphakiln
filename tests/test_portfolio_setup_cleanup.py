"""A failed connection setup must release the acquired database handle and write lock."""
import sys

import duckdb
import pytest

from data_pipeline.loaders import portfolio_data_to_duckdb as loader
from utils import duckdb_results_writer, file_lock


@pytest.mark.parametrize("statement", ["SET threads TO 4", "SET memory_limit = '4GB'"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_setup_failure_closes_connection_and_preserves_exception(monkeypatch, tmp_path, statement, error_type):
    db_path = tmp_path / "input.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("CREATE TABLE sentinel AS SELECT 42 AS value")
    failure = error_type("setup interrupted")
    close_calls = []
    imported = []

    class FailingSetup:
        def execute(self, sql, *args, **kwargs):
            if sql == statement:
                raise failure
            return conn.execute(sql, *args, **kwargs)

        def close(self):
            close_calls.append(True)
            conn.close()

    monkeypatch.setattr(duckdb_results_writer.duckdb, "connect", lambda *a, **k: FailingSetup())
    monkeypatch.setattr(loader, "import_dataset", lambda *a, **k: imported.append(True))
    monkeypatch.setattr(sys, "argv", ["loader", "--dataset", "security_master", "--db", str(db_path)])
    try:
        with pytest.raises(error_type) as caught:
            loader.main()
        assert caught.value is failure
        assert imported == []
        assert close_calls == [True]
        with pytest.raises(duckdb.ConnectionException):
            conn.execute("SELECT * FROM sentinel")
        with open(f"{db_path}.write.lock", "a+", encoding="utf-8") as lock_file:
            file_lock.flock(lock_file.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
            file_lock.flock(lock_file.fileno(), file_lock.LOCK_UN)
    finally:
        conn.close()
