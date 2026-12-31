import hashlib
import json

import duckdb
import pandas as pd
import pytest

from data_pipeline.loaders.import_regime_history_duckdb import load_history
from utils.data_store import DataRef, migrate_table, read_reference
from utils.input_store import publish_input_batch


def download(root, kind, columns, rows):
    for year in ([2016, 2017] if kind == 'analyst' else range(2016, 2026)):
        frame = pd.DataFrame(rows if year == (2016 if kind == 'analyst' else 2019) else [], columns=columns)
        path = root / f'{kind}_{year}.csv.gz'
        frame.to_csv(path, index=False)
        path.with_suffix('.manifest.json').write_text(json.dumps({
            'validated': True, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        }))


@pytest.mark.parametrize('kind', ['analyst', 'billboard'])
def test_history_preserves_parent_checks_and_retries(tmp_path, monkeypatch, kind):
    source, live, stage = (tmp_path / name for name in ('old.duckdb', 'input.duckdb', 'stage.duckdb'))
    downloads = tmp_path / 'downloads'
    downloads.mkdir()
    table = 'regime_all_a_analyst_consensus_daily' if kind == 'analyst' else 'billboard_events'
    with duckdb.connect(str(source)) as conn:
        if kind == 'analyst':
            conn.execute(f'CREATE TABLE {table}(stock_code VARCHAR, asof_date DATE, forecast_year_level INTEGER, source_id BIGINT, value DOUBLE, PRIMARY KEY(stock_code,asof_date,forecast_year_level))')
            conn.execute(f"INSERT INTO {table} VALUES ('a','2016-01-04',1,1,10),('b','2018-01-02',1,2,20)")
        else:
            conn.execute(f'CREATE TABLE {table}(stock_code VARCHAR,date DATE,direction VARCHAR,rank INTEGER,abnormal_code VARCHAR,sales_depart_name VARCHAR,buy_value DOUBLE,sell_value DOUBLE,amount DOUBLE,buy_rate DOUBLE,sell_rate DOUBLE)')
            conn.execute(f"INSERT INTO {table} VALUES ('a','2019-01-02','buy',1,'x','d',1,1,10,10,10),('a','2019-01-02','buy',2,'x','old',2,1,10,20,10),('a','2015-01-02','buy',1,'x','d',1,1,10,10,10),('a','2026-01-02','buy',1,'x','d',1,1,10,10,10),('unknown',NULL,'buy',1,'x','d',1,1,10,10,10)")
        columns = [row[0] for row in conn.execute(f'DESCRIBE {table}').fetchall()]
    original = migrate_table(source, live, table, role='input', execute=True)['ref']
    source.unlink()
    bindings = {'input_db': str(live), 'inputs': {table: original}}
    monkeypatch.setenv('QUANT_INPUT_PARENT_BINDINGS', json.dumps(bindings))
    monkeypatch.setenv('QUANT_INPUT_BATCH_STAGING', '1')
    monkeypatch.setenv('QUANT_INPUT_BATCH_REPLACE', '1' if kind == 'billboard' else '0')
    rows = ([['a', '2016-01-04', 1, 1, 10], ['c', '2016-01-05', 1, 3, 30], ['c', '2016-01-05', 1, 4, 40]]
            if kind == 'analyst' else [['a', '2019-01-02', 'buy', 1, 'x', 'd', 3, 2, 10, 999, 999]])
    download(downloads, kind, columns, rows)
    report = load_history(kind, stage, downloads)
    assert report['parent_ref'] == original and report['staging_only']
    assert report['snapshot_path'] is None
    with duckdb.connect(str(stage)) as conn:
        if kind == 'analyst':
            assert conn.execute(f'SELECT stock_code,value FROM {table} ORDER BY 1').fetchall() == [('a', 10), ('c', 40)]
        else:
            assert conn.execute(f'SELECT buy_rate,sell_rate FROM {table} WHERE date=\'2019-01-02\'').fetchall() == [(30, 20)]
    args = dict(tables=[table], metadata={'source': str(downloads), 'source_hash': 'one', 'loader_hash': 'history'}, parents=bindings['inputs'], replace=kind == 'billboard')
    result = publish_input_batch(live, stage, **args)
    assert publish_input_batch(live, stage, **args) == result
    before = read_reference(live, DataRef(**original))
    after = read_reference(live, DataRef(**result['results'][0]['ref']))
    if kind == 'analyst':
        assert before.sort_values('stock_code').value.tolist() == [10, 20]
        assert after.sort_values('stock_code').value.tolist() == [10, 20, 40]
        rows[0][-1] = 99
        download(downloads, kind, columns, rows)
        with pytest.raises(AssertionError, match='conflicting existing natural keys'):
            load_history(kind, tmp_path / 'conflict.duckdb', downloads)
        monkeypatch.setenv('QUANT_INPUT_BATCH_REPLACE', '1')
        with pytest.raises(ValueError, match='upsert publication'):
            load_history(kind, tmp_path / 'wrong-mode.duckdb', downloads)
    else:
        assert len(before) == 5 and len(after) == 4  # obsolete rank removed, outside/null dates retained
        pd.testing.assert_frame_equal(before[before.date.isna()].reset_index(drop=True), after[after.date.isna()].reset_index(drop=True))
        rows[0][0] = 'missing-old-day'
        download(downloads, kind, columns, rows)
        with pytest.raises(AssertionError, match='old event-days absent'):
            load_history(kind, tmp_path / 'conflict.duckdb', downloads)
        monkeypatch.setenv('QUANT_INPUT_BATCH_REPLACE', '0')
        with pytest.raises(ValueError, match='snapshot publication'):
            load_history(kind, tmp_path / 'wrong-mode.duckdb', downloads)
    pd.testing.assert_frame_equal(after, read_reference(live, DataRef(**result['results'][0]['ref'])))
    assert not source.exists()


@pytest.mark.parametrize('field,bad', [
    ('value', 'NaN'), ('value', '-inf'), ('asof_date', 'inf'), ('published', '-infinity'),
])
def test_nonfinite_analyst_before_dedup(tmp_path, field, bad):
    db = tmp_path / 'analyst.duckdb'
    table = 'regime_all_a_analyst_consensus_daily'
    columns = ['stock_code', 'asof_date', 'forecast_year_level', 'source_id', 'value', 'published']
    with duckdb.connect(str(db)) as conn:
        conn.execute(f'CREATE TABLE {table}(stock_code VARCHAR, asof_date DATE, forecast_year_level INTEGER, '
                     'source_id BIGINT, value DOUBLE, published TIMESTAMP)')
    valid = ['A', '2016-01-04', 1, 2, None, None]
    invalid = ['A', '2016-01-04', 1, 1, 42, None]
    invalid[columns.index(field)] = bad
    download(tmp_path, 'analyst', columns, [valid, invalid])
    with pytest.raises(ValueError, match='non-finite'):
        load_history('analyst', db, tmp_path)
    with duckdb.connect(str(db)) as conn:
        assert conn.execute(f'SELECT * FROM {table}').fetchall() == []
    download(tmp_path, 'analyst', columns, [valid])
    load_history('analyst', db, tmp_path)
    with duckdb.connect(str(db)) as conn:
        assert conn.execute(f'SELECT source_id,value,published FROM {table}').fetchall() == [(2, None, None)]


@pytest.mark.parametrize('buy_value,buy_rate', [(1e308, None), (1, 'Inf')], ids=['overflow', 'source'])
def test_nonfinite_billboard_rate_prevents_replacement(tmp_path, buy_value, buy_rate):
    db = tmp_path / 'billboard.duckdb'
    with duckdb.connect(str(db)) as conn:
        conn.execute('CREATE TABLE billboard_events(stock_code VARCHAR,date DATE,direction VARCHAR,rank INTEGER,'
                     'abnormal_code VARCHAR,sales_depart_name VARCHAR,buy_value DOUBLE,sell_value DOUBLE,'
                     'amount DOUBLE,buy_rate DOUBLE,sell_rate DOUBLE)')
        conn.execute("INSERT INTO billboard_events VALUES ('A','2019-01-02','buy',1,'x','d',1,1,10,10,10)")
        columns = [row[0] for row in conn.execute('DESCRIBE billboard_events').fetchall()]
    download(tmp_path, 'billboard', columns, [
        ['A', '2019-01-02', 'buy', 1, 'x', 'd', 2, 1, 10, 20, 10],
        ['B', '2019-01-02', 'buy', 2, 'y', 'd', buy_value, 1, 1, buy_rate, None],
    ])
    with pytest.raises(ValueError, match='non-finite'):
        load_history('billboard', db, tmp_path)
    with duckdb.connect(str(db)) as conn:
        assert conn.execute('SELECT stock_code,buy_rate FROM billboard_events').fetchall() == [('A', 10)]


@pytest.mark.parametrize('key,clock,bad', [
    ('cninfo_material_litigation', 'announcement_timestamp_ms', 'inf'),
    ('cninfo_material_litigation', 'announcement_timestamp_ms', 'NaN'),
    ('csrc_issuer_penalty', 'publication_timestamp', '-inf'),
    ('csrc_issuer_penalty', 'publication_date', 'infinity'),
    ('csrc_issuer_penalty', 'decision_document_date', '-inf'),
    ('csrc_issuer_penalty', 'decision_document_date', '+Inf'),
    ('exchange_final_discipline', 'publication_timestamp', 'inf'),
])
def test_nonfinite_event_clock_rolls_back(tmp_path, key, clock, bad):
    from data_pipeline.loaders._regime_events import REGIME_EVENT_SPECS, import_regime_events
    from data_pipeline.loaders.tests.test_import_batch_validation import _REGIME_EVENT_FIXTURES

    _, filename, header, rows, *_ = _REGIME_EVENT_FIXTURES[key]
    db = tmp_path / 'events.duckdb'
    source = tmp_path / filename
    source.write_text(f'{header}\n{rows[0]}\n', encoding='utf-8')
    import_regime_events(key, tmp_path, db)
    invalid = rows[2].split(',')
    invalid[header.split(',').index(clock)] = bad
    source.write_text('\n'.join([header, rows[1], ','.join(invalid)]) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid'):
        import_regime_events(key, tmp_path, db)
    with duckdb.connect(str(db)) as conn:
        spec = REGIME_EVENT_SPECS[key]
        assert conn.execute(f'SELECT title FROM {spec.table_name}').fetchall() == [
            (rows[0].split(',')[header.split(',').index('title')],)]


@pytest.mark.parametrize("rate,bad", [("buy_rate", "Inf"), ("sell_rate", "-Inf"), ("buy_rate", "NaN")])
def test_billboard_rejects_nonfinite_rate_in_later_partition(tmp_path, rate, bad):
    db = tmp_path / "billboard.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE billboard_events(stock_code VARCHAR,date DATE,direction VARCHAR,"
                     "rank INTEGER,abnormal_code VARCHAR,sales_depart_name VARCHAR,buy_value DOUBLE,"
                     "sell_value DOUBLE,amount DOUBLE,buy_rate DOUBLE,sell_rate DOUBLE)")
        conn.execute("INSERT INTO billboard_events VALUES ('A','2019-01-02','buy',1,'x','d',1,1,10,10,10)")
        cols = [row[0] for row in conn.execute("DESCRIBE billboard_events").fetchall()]
    download(tmp_path, "billboard", cols[:-2], [])
    def partition(year, fields, row):
        path = tmp_path / f"billboard_{year}.csv.gz"
        pd.DataFrame([row], columns=fields).to_csv(path, index=False)
        path.with_suffix(".manifest.json").write_text(json.dumps({
            "validated": True, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }))

    partition(2018, cols[:-2], ["B", "2018-01-02", "buy", 1, "x", "d", 2, 1, 10])
    current = ["A", "2019-01-02", "buy", 1, "x", "d", 3, 1, 10]
    partition(2019, cols[:-2] + [rate], [*current, bad])
    with pytest.raises(ValueError, match="non-finite"):
        load_history("billboard", db, tmp_path)
    with duckdb.connect(str(db)) as conn:
        assert conn.execute("SELECT buy_value,buy_rate FROM billboard_events").fetchall() == [(1, 10)]

    partition(2019, cols, [*current, 20, None])
    load_history("billboard", db, tmp_path)
    with duckdb.connect(str(db)) as conn:
        assert conn.execute(
            "SELECT stock_code,buy_rate,sell_rate FROM billboard_events ORDER BY 1"
        ).fetchall() == [("A", 30, 10), ("B", 20, 10)]
