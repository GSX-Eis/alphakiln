"""Tests for the cross-trial factor-read cache in FactorLoader.

The cache lets a multi-trial backtest sweep (e.g. a top_pct grid) reuse the
identical per-date raw factor reads instead of re-hitting DuckDB every trial.

Contract:
1. A cache hit returns data equal to a fresh (uncached) query.
2. Cache hits do not issue new DB queries (verified via a query counter).
3. Mutating a returned frame never corrupts the cached entry.
4. With no shared cache (default), behaviour is unchanged (no caching).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

duckdb = pytest.importorskip("duckdb")

FactorLoader = importlib.import_module(
    "factor_synthesis.vectorbt_adapter.factor_loader"
).FactorLoader


def _make_conn():
    conn = duckdb.connect(":memory:")
    conn.execute(
        "CREATE TABLE factor_values ("
        "date VARCHAR, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE)"
    )
    rows = []
    rng = np.random.default_rng(0)
    for date in ("2024-01-02", "2024-01-03"):
        for stock in ("S1", "S2", "S3"):
            for fname in ("facA", "facB"):
                rows.append((date, stock, fname, float(rng.normal())))
    conn.executemany(
        "INSERT INTO factor_values VALUES (?, ?, ?, ?)", rows
    )
    return conn


class _CountingConn:
    """Wrap a duckdb connection to count execute() calls."""

    def __init__(self, conn):
        self._conn = conn
        self.execute_count = 0

    def execute(self, *args, **kwargs):
        if str(args[0]).lstrip().upper().startswith("SELECT DATE, STOCK_CODE, FACTOR_NAME, FACTOR_VALUE"):
            self.execute_count += 1
        return self._conn.execute(*args, **kwargs)


def test_cache_hit_matches_fresh_query():
    conn = _make_conn()
    shared: dict = {}
    loader = FactorLoader(existing_conn=conn, shared_cache=shared)

    first = loader.load_factors("2024-01-02", ["S1", "S2", "S3"], ["facA", "facB"])
    second = loader.load_factors("2024-01-02", ["S1", "S2", "S3"], ["facA", "facB"])

    pd.testing.assert_frame_equal(first, second)
    assert len(shared) == 1


def test_cache_avoids_second_db_query():
    counting = _CountingConn(_make_conn())
    shared: dict = {}
    loader = FactorLoader(existing_conn=counting, shared_cache=shared)

    loader.load_factors("2024-01-02", ["S1", "S2"], ["facA"])
    count_after_first = counting.execute_count
    loader.load_factors("2024-01-02", ["S1", "S2"], ["facA"])

    assert counting.execute_count == count_after_first  # no new query on hit


def test_mutation_does_not_corrupt_cache():
    conn = _make_conn()
    shared: dict = {}
    loader = FactorLoader(existing_conn=conn, shared_cache=shared)

    first = loader.load_factors("2024-01-02", ["S1", "S2"], ["facA"])
    first.iloc[0, 0] = 999.0  # mutate the returned frame

    second = loader.load_factors("2024-01-02", ["S1", "S2"], ["facA"])
    assert second.iloc[0, 0] != 999.0


def test_disabled_cache_is_default():
    conn = _make_conn()
    loader = FactorLoader(existing_conn=conn)  # no shared_cache

    out = loader.load_factors("2024-01-02", ["S1", "S2"], ["facA"])
    assert not out.empty
    assert loader._load_cache is None


def test_cross_loader_sharing():
    """Two loaders sharing a cache reuse each other's reads (sweep scenario)."""
    counting = _CountingConn(_make_conn())
    shared: dict = {}
    loader_a = FactorLoader(existing_conn=counting, shared_cache=shared)
    loader_b = FactorLoader(existing_conn=counting, shared_cache=shared)

    loader_a.load_factors("2024-01-03", ["S1", "S2", "S3"], ["facA", "facB"])
    count_after_a = counting.execute_count
    # Second loader, identical query -> served from shared cache, no new query.
    loader_b.load_factors("2024-01-03", ["S1", "S2", "S3"], ["facA", "facB"])

    assert counting.execute_count == count_after_a


def test_prefetch_preserves_exact_pool_missing_data_and_fallback():
    counting = _CountingConn(_make_conn())
    fresh = FactorLoader(existing_conn=counting)
    batched = FactorLoader(existing_conn=counting)
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    stocks = ["S3", "S1", "missing"]
    factors = ["facB", "facA", "missing"]
    expected = [fresh.load_factors(date, stocks, factors) for date in dates]
    batched.prefetch(dates, stocks, factors)
    after_batch = counting.execute_count
    for date, baseline in zip(dates, expected):
        actual = batched.load_factors(date, stocks, factors)
        pd.testing.assert_frame_equal(actual, baseline)
        actual.iloc[0, 0] = 999
        pd.testing.assert_frame_equal(batched.load_factors(date, stocks, factors), baseline)
    pd.testing.assert_frame_equal(
        batched.load_factors(dates[0], ["S1"], ["facA"]),
        expected[0].loc[["S1"], ["facA"]],
    )
    assert counting.execute_count == after_batch
    # A pool or date outside the batch still uses the ordinary query path.
    pd.testing.assert_frame_equal(
        batched.load_factors(dates[0], ["S2"], ["facA"]),
        fresh.load_factors(dates[0], ["S2"], ["facA"]),
    )
    assert counting.execute_count == after_batch + 2
    batched.prefetch(["2023-12-31"], stocks, factors)
    pd.testing.assert_frame_equal(
        batched.load_factors("2023-12-31", stocks, factors),
        fresh.load_factors("2023-12-31", stocks, factors),
    )

def test_shared_factor_cache_and_prefetch_expire_on_import():
    from data_pipeline.loaders._transactions import import_transaction
    with duckdb.connect() as conn:
        conn.execute("CREATE TABLE factor_values AS SELECT '2024-01-31' AS date, 'A' stock_code, 'f' factor_name, 10. AS factor_value")
        shared = {}
        first = FactorLoader(existing_conn=conn, shared_cache=shared)
        second = FactorLoader(existing_conn=conn, shared_cache=shared)
        first.prefetch(['2024-01-31'], ['A'], ['f'])
        assert first.load_factors('2024-01-31', ['A'], ['f']).iloc[0, 0] == 10
        assert second.load_factors('2024-01-31', ['A'], ['f']).iloc[0, 0] == 10
        with import_transaction(conn):
            conn.execute('UPDATE factor_values SET factor_value=20')
        assert second.load_factors('2024-01-31', ['A'], ['f']).iloc[0, 0] == 20
        assert first.load_factors('2024-01-31', ['A'], ['f']).iloc[0, 0] == 20


def test_shared_cache_isolates_memory_tables_with_same_attached_file(tmp_path):
    path = tmp_path / 'shared.duckdb'
    with duckdb.connect(str(path)) as disk:
        disk.execute('CREATE TABLE unrelated(i INTEGER)')
    first, second = _make_conn(), _make_conn()
    try:
        for conn, value in [(first, 10), (second, 99)]:
            conn.execute('UPDATE factor_values SET factor_value=?', [value])
            conn.execute("ATTACH '" + str(path).replace("'", "''") + "' AS shared (READ_ONLY)")
        shared = {}
        loaders = [FactorLoader(existing_conn=c, shared_cache=shared) for c in (first, second)]
        assert loaders[0].load_factors('2024-01-02', ['S1'], ['facA']).iloc[0, 0] == 10
        assert loaders[1].load_factors('2024-01-02', ['S1'], ['facA']).iloc[0, 0] == 99
    finally:
        first.close()
        second.close()


def test_shared_cache_isolates_different_connect_input_versions(tmp_path):
    from utils.data_store import connect_input, migrate_table
    source, destination = tmp_path / 'source.duckdb', tmp_path / 'input.duckdb'
    with duckdb.connect(str(source)) as conn:
        conn.execute("CREATE TABLE factor_values AS SELECT DATE '2024-01-02' AS date, 'S1' stock_code, 'facA' factor_name, 10.0 AS factor_value")
    old = migrate_table(source, destination, 'factor_values', role='input', execute=True)['ref']
    with duckdb.connect(str(source)) as conn:
        conn.execute('UPDATE factor_values SET factor_value=99')
    new = migrate_table(source, destination, 'factor_values', role='input', execute=True)['ref']
    assert old['version'] != new['version']
    with connect_input(destination, bindings={'input_db':str(destination), 'inputs':{'factor_values':old}}) as first:
        with connect_input(destination, bindings={'input_db':str(destination), 'inputs':{'factor_values':new}}) as second:
            shared = {}
            loaders = [FactorLoader(existing_conn=c, shared_cache=shared) for c in (first, second)]
            assert loaders[0].load_factors('2024-01-02', ['S1'], ['facA']).iloc[0, 0] == 10
            assert loaders[1].load_factors('2024-01-02', ['S1'], ['facA']).iloc[0, 0] == 99


def test_factor_loader_rejects_missing_relation_and_recovers():
    import pytest
    with duckdb.connect() as conn:
        shared = {}
        loader = FactorLoader(existing_conn=conn, shared_cache=shared)
        with pytest.raises(duckdb.CatalogException):
            loader.load_factors('2024-01-02', ['A'], ['f'])
        assert shared == {}
        conn.execute("CREATE TABLE factor_values AS SELECT DATE '2024-01-02' AS date, 'A' stock_code, 'f' factor_name, 10.0 AS factor_value")
        assert loader.load_factors('2024-01-02', ['A'], ['f']).iloc[0, 0] == 10


def test_factor_loader_rejects_duplicate_keys_and_clears_prefetch():
    import pytest
    with duckdb.connect() as conn:
        conn.execute("CREATE TABLE factor_values AS SELECT DATE '2024-01-02' AS date, 'A' stock_code, 'f' factor_name, 10.0 AS factor_value")
        conn.execute("INSERT INTO factor_values VALUES ('2024-01-02','A','f',11), ('2024-01-02','B','f',20)")
        shared = {}
        loader = FactorLoader(existing_conn=conn, shared_cache=shared)
        loader.prefetch(['2024-01-02'], ['A', 'B'], ['f'])
        with pytest.raises(ValueError, match='duplicate'):
            loader.load_factors('2024-01-02', ['A', 'B'], ['f'])
        assert shared == {} and loader._prefetched == {} and loader._prefetch_dates == set()
        conn.execute('DELETE FROM factor_values WHERE factor_value=11')
        actual = loader.load_factors('2024-01-02', ['A', 'B'], ['f'])
        assert actual['f'].tolist() == [10, 20]


# --- Consolidated from test_a220_approved_contracts.py (A220) ---
@pytest.mark.parametrize('stock,factor', [("owner's", 'alpha'), ('A', "owner's_factor"), ("o'ne", "f'one")])
def test_daily_loader_quotes_are_values(stock, factor):
    with duckdb.connect() as c:
        c.execute('CREATE TABLE factor_values(date DATE,stock_code VARCHAR,factor_name VARCHAR,factor_value DOUBLE)')
        c.execute('INSERT INTO factor_values VALUES (?,?,?,?)', ['2024-01-02', stock, factor, 42.])
        loader = FactorLoader(existing_conn=c, shared_cache={})
        direct = loader.load_factors('2024-01-02', [stock], [factor])
        assert direct.iloc[0, 0] == 42.
        loader.clear_cache()
        loader.prefetch(['2024-01-02'], [stock], [factor])
        pd.testing.assert_frame_equal(direct, loader.load_factors('2024-01-02', [stock], [factor]), check_exact=True)


def _make_cache_slot(db_path: Path, stocks: list[str], cal_start: str, cal_end: str):
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local
    from utils.market_db.identity import slot_market_db_identity

    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-25")
        days = conn.execute("SELECT DISTINCT date::DATE FROM trading_calendar WHERE date BETWEEN ? AND ? ORDER BY 1", [cal_start, cal_end]).fetchall()
        conn.execute("CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, factor DOUBLE)")
        for d in days:
            conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, 10, 10, 10, 10, 100, 1)", [(d[0], s) for s in stocks])
        slot = build_jq_ashare_local(conn, start=str(days[0][0]), end=str(days[-1][0]))
    return slot, slot_market_db_identity(slot), [str(d[0]) for d in days]


def _seed_panel_cache_env(tmp_path: Path, name: str, *, perturb_after: int | None = None):
    from factor_synthesis.factor_reader import FactorReader
    from utils.market_db.identity import bind_market_db_fingerprint
    from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash

    db_path, store, stocks, factors = tmp_path / f"{name}.duckdb", MarketFactorValueStore(tmp_path / f"{name}_store"), ["S1", "S2", "S3"], ["f1", "f2"]
    slot, mdb, dates = _make_cache_slot(db_path, stocks, "2024-01-02", "2024-01-22")
    rows = slot.calendar.bar_grid("1d", dates[0], dates[-1]).merge(pd.DataFrame({"instrument_id": stocks}), how="cross")
    idents = {}
    for fi, f in enumerate(factors):
        ident, payload = compute_factor_identity_hash(factor_id=f, factor_class="tests.CacheAlpha", source_sha256="a" * 64, params={}, frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session", calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id, slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"v": 1}, mdb), code_version="synthetic")
        vals = np.arange(len(rows), dtype=float) + fi * 100.0
        vals[rows["session_id"].isin(dates[5:8]) & rows["instrument_id"].eq("S2")] = np.nan
        if perturb_after is not None:
            vals[rows["session_id"] > dates[perturb_after]] = 1e6
        store.append_factor_values(rows.assign(factor_id=f, factor_identity_hash=ident, frequency="1d", session_view="ETH", factor_value=vals, source_build_id="fx", calendar_hash=slot.calendar.calendar_hash, code_version="synthetic", created_at=pd.Timestamp("2024-01-25", tz="UTC"), batch_id="fx"), identity_record=build_identity_record(factor_identity_hash=ident, payload=payload, code_version_source="test"), calendar=slot.calendar)
        idents[f] = ident
    return store, slot, mdb, idents, dates, stocks, factors, FactorReader(str(db_path), factor_values_store=store, slot=slot, factor_identities=idents)


def test_preloaded_panel_cache_causality_isolation_and_reader_batch(tmp_path: Path, monkeypatch):
    store_a, slot_a, mdb_a, id_a, dates, stocks, factors, reader_a = _seed_panel_cache_env(tmp_path, "a")
    store_b, slot_b, mdb_b, id_b, _, _, _, reader_b = _seed_panel_cache_env(tmp_path, "b", perturb_after=9)
    full_a = reader_a.get_multiple_factors(factors, dates[0], dates[-1], stock_pool=stocks)
    _ = reader_a.get_multiple_factors(["f1"], dates[0], dates[5], stock_pool=stocks)
    assert reader_a._panel_cache is None
    direct_la = FactorLoader(factor_values_store=store_a, slot_id=slot_a.slot_id, frequency="1d", factor_identities=id_a, market_db=mdb_a)
    direct_df = direct_la.load_factors(dates[9], stocks, factors)
    direct_pan = direct_la.load_factor_panel(dates[0], dates[9], stocks, factors)
    with reader_a.panel_cache_scope() as cache_a, reader_b.panel_cache_scope() as cache_b:
        reader_a.get_multiple_factors(factors, dates[0], dates[-1], stock_pool=stocks)
        reader_b.get_multiple_factors(factors, dates[0], dates[5], stock_pool=stocks)
        reader_b.get_multiple_factors(factors, dates[0], dates[-1], stock_pool=stocks)
        assert cache_b._max_entries == 1 and len(cache_b._entries) == 1
        calls = {"read": 0, "ident": 0}
        monkeypatch.setattr(store_a, "read_factor_values", lambda *a, **k: (calls.__setitem__("read", calls["read"] + 1), None)[1])
        monkeypatch.setattr(store_a, "list_identities", lambda *a, **k: (calls.__setitem__("ident", calls["ident"] + 1), {})[1])
        pd.testing.assert_frame_equal(reader_a.get_multiple_factors(factors, dates[0], dates[9], stock_pool=stocks)["f1"], full_a["f1"].loc[:dates[9]], check_exact=True, check_freq=False)
        la = FactorLoader(factor_values_store=store_a, slot_id=slot_a.slot_id, frequency="1d", factor_identities=id_a, market_db=mdb_a, preloaded_factor_cache=cache_a)
        lb = FactorLoader(factor_values_store=store_b, slot_id=slot_b.slot_id, frequency="1d", factor_identities=id_b, market_db=mdb_b, preloaded_factor_cache=cache_b)
        la.prefetch(dates[:10], stocks, factors)
        df_a, pan_a = la.load_factors(dates[9], stocks, factors), la.load_factor_panel(dates[0], dates[9], stocks, factors)
        assert calls == {"read": 0, "ident": 0}
        pd.testing.assert_frame_equal(df_a, direct_df, check_exact=True)
        pd.testing.assert_frame_equal(pan_a["f1"], direct_pan["f1"], check_exact=True, check_freq=False)
        pd.testing.assert_frame_equal(df_a, lb.load_factors(dates[9], stocks, factors), check_exact=True)
        pd.testing.assert_frame_equal(pan_a["f1"], lb.load_factor_panel(dates[0], dates[9], stocks, factors)["f1"], check_exact=True)
        assert pan_a["f1"].loc[dates[5]:dates[7], "S2"].isna().all() and np.isfinite(pan_a["f1"].loc[dates[8]:dates[9], "S2"]).all()
        df_a.iloc[:, :] = -999.0
        pd.testing.assert_frame_equal(la.load_factors(dates[9], stocks, factors), direct_df, check_exact=True)
    assert reader_a._panel_cache is None and reader_b._panel_cache is None


@pytest.mark.parametrize("mismatch", ["identity_hash", "slot_id", "frequency", "market_db", "missing_factor", "out_of_range_date", "uncached_stock"])
def test_preloaded_panel_cache_mismatch_fail_closed_or_fallback(tmp_path: Path, monkeypatch, mismatch: str):
    store, slot, mdb, idents, dates, _, _, reader = _seed_panel_cache_env(tmp_path, f"mm_{mismatch}")
    with reader.panel_cache_scope() as cache:
        reader.get_multiple_factors(["f1"], dates[0], dates[8], stock_pool=["S1", "S2"])
        orig_read, orig_ident, calls = store.read_factor_values, store.list_identities, {"read": 0, "ident": 0}
        monkeypatch.setattr(store, "read_factor_values", lambda *a, **k: (calls.__setitem__("read", calls["read"] + 1), orig_read(*a, **k))[1])
        monkeypatch.setattr(store, "list_identities", lambda *a, **k: (calls.__setitem__("ident", calls["ident"] + 1), orig_ident(*a, **k))[1])
        kw = dict(factor_values_store=store, slot_id=slot.slot_id, frequency="1d", factor_identities={"f1": idents["f1"]}, market_db=mdb, preloaded_factor_cache=cache)
        q_date, q_stocks, q_factors = dates[8], ["S1", "S2"], ["f1"]
        overrides = {
            "identity_hash": ({"factor_identities": {"f1": "deadbeef" * 8}}, q_date, q_stocks, q_factors),
            "slot_id": ({"slot_id": "other_slot"}, q_date, q_stocks, q_factors), "frequency": ({"frequency": "1h"}, q_date, q_stocks, q_factors),
            "market_db": ({"market_db": {**mdb, "profile_hash": "0" * 64}}, q_date, q_stocks, q_factors), "missing_factor": ({"factor_identities": idents}, q_date, q_stocks, ["f1", "f2"]),
            "out_of_range_date": ({}, dates[11], q_stocks, q_factors), "uncached_stock": ({}, q_date, ["S1", "S3"], q_factors),
        }
        extra, q_date, q_stocks, q_factors = overrides[mismatch]
        loader = FactorLoader(**{**kw, **extra})
        assert loader._match_preloaded(q_date, q_date, q_stocks, q_factors, is_utc=False, bounds_kind="session") is None
        if mismatch in {"identity_hash", "slot_id", "frequency", "market_db"}:
            with pytest.raises(ValueError):
                loader.load_factors(q_date, q_stocks, q_factors)
            assert calls["ident"] >= 1
        else:
            assert not loader.load_factors(q_date, q_stocks, q_factors).empty and calls["read"] >= 1


def test_preloaded_explicit_null_rows(tmp_path: Path):
    from factor_synthesis.factor_reader import PreloadedFactorPanelCache, FactorReader
    from utils.market_factor import MarketFactorValueStore
    d = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    raw = pd.DataFrame(dict(date=d.repeat(2), stock_code=["A", "B"] * 3, factor_name="f", factor_value=[1., 2., np.nan, np.nan, 3., 4.]))
    c = PreloadedFactorPanelCache()
    c.put_long_frame(store=MarketFactorValueStore(tmp_path / "s"), slot_id="s", frequency="1d", session_view=None, market_db={}, factor_identities={"f": "a" * 64}, ambiguous_if_unpinned=frozenset(), covered_factors=["f"], start_date=str(d[0].date()), end_date=str(d[-1].date()), is_utc_axis=False, instruments=["A", "B"], frame=raw)
    e = c._entries[-1]
    expected = raw.pivot(index="date", columns="stock_code", values="factor_value")
    pd.testing.assert_frame_equal(c.slice_panel(e, d[0], d[-1], ["A", "B"], ["f"], preserve_stock_columns=False)["f"], expected)
    pd.testing.assert_frame_equal(c.slice_panel(e, d[0], d[-1], ["B", "A"], ["f"], preserve_stock_columns=False)["f"], expected)
    assert len(c.slice_long_frame(e, d[0], d[-1], ["A", "B"], ["f"])) == len(raw)


@pytest.mark.parametrize("frequency,cal_s,cal_e", [("1h", "2024-01-02", "2024-01-03"), ("1w", "2024-01-02", "2024-01-12")])
def test_preloaded_session_bounds_and_generation_race(tmp_path: Path, monkeypatch, frequency: str, cal_s: str, cal_e: str):
    import factor_synthesis.factor_reader as fr
    from utils.market_db.identity import bind_market_db_fingerprint
    from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash

    slot, mdb, _ = _make_cache_slot(tmp_path / "sb.duckdb", ["A", "B"], cal_s, cal_e)
    grid = slot.calendar.bar_grid(frequency, cal_s, cal_e)
    store, ts = MarketFactorValueStore(tmp_path / "st"), pd.DatetimeIndex(grid["timestamp_utc"])
    s, e, last_sid = str(grid["session_id"].iloc[0]), str(grid["session_id"].iloc[-1]), str(grid["session_id"].iloc[-1])
    ident, pl = compute_factor_identity_hash(factor_id="f", factor_class="t.A", source_sha256="a" * 64, params={}, frequency=frequency, session_view="ETH", analysis_mode="time_series", bucket_strategy="segment_anchored", calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id, slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"v": 1}, mdb), code_version="syn")
    batch = grid.assign(instrument_id="A", factor_id="f", factor_identity_hash=ident, frequency=fr.Frequency.parse(frequency).canonical, session_view="ETH", factor_value=np.arange(len(grid), dtype=float), source_build_id="fx", calendar_hash=slot.calendar.calendar_hash, code_version="syn", created_at=ts[-1], batch_id="fx")
    store.append_factor_values(batch, identity_record=build_identity_record(factor_identity_hash=ident, payload=pl, code_version_source="test"), calendar=slot.calendar)
    rd = fr.FactorReader(str(tmp_path / "sb.duckdb"), factor_values_store=store, slot=slot, frequency=frequency, factor_identities={"f": ident})
    cold = rd.get_multiple_factors(["f"], s, e, stock_pool=["A"])["f"]
    assert cold.index.equals(ts) and (ts.hour != 0).any()
    with rd.panel_cache_scope():
        warm_full = rd.get_multiple_factors(["f"], s, e, stock_pool=["A"])["f"]
        sub = rd.get_multiple_factors(["f"], last_sid, last_sid, stock_pool=["A"])["f"]
        pd.testing.assert_frame_equal(warm_full, cold, check_exact=True, check_freq=False)
        pd.testing.assert_frame_equal(sub, cold.loc[grid["session_id"].eq(last_sid).to_numpy()], check_exact=True, check_freq=False)
    orig_read = fr.read_market_factor_values
    def _race_read(plan, freq, **kw):
        res = orig_read(plan, freq, **kw)
        store.append_factor_values(batch.iloc[[-1]].assign(instrument_id="B", factor_value=99.0, batch_id="fx2"), identity_record=build_identity_record(factor_identity_hash=ident, payload=pl, code_version_source="test"), calendar=slot.calendar)
        return res
    with rd.panel_cache_scope() as pc, monkeypatch.context() as mp:
        mp.setattr(fr, "read_market_factor_values", _race_read)
        rd.get_multiple_factors(["f"], s, e, stock_pool=["A", "B"])
        assert not pc._entries
        mp.undo()
        assert "B" in rd.get_multiple_factors(["f"], s, e, stock_pool=["A", "B"])["f"].columns


def test_preloaded_no_rows_axis_parity(tmp_path: Path):
    store, slot, mdb, ids, days, stocks, _, reader = _seed_panel_cache_env(tmp_path, "axis")
    q, f, a, b = ["UNOBSERVED"], ["f1"], days[0], days[1]
    kw = dict(factor_values_store=store, slot_id=slot.slot_id, frequency="1d", factor_identities=ids, market_db=mdb)
    cold_r = reader.get_multiple_factors(f, a, b, stock_pool=q)["f1"]
    cold_l = FactorLoader(**kw).load_factor_panel(a, b, q, f)["f1"]
    with reader.panel_cache_scope() as cache:
        reader.get_multiple_factors(f, days[0], days[-1], stock_pool=stocks + q)
        hot_r = reader.get_multiple_factors(f, a, b, stock_pool=q)["f1"]
        loader = FactorLoader(**kw, preloaded_factor_cache=cache)
        assert loader._match_preloaded(a, b, q, f, is_utc=False, bounds_kind="session")
        hot_l = loader.load_factor_panel(a, b, q, f)["f1"]
        pd.testing.assert_frame_equal(hot_r, cold_r, check_exact=True)
        pd.testing.assert_frame_equal(hot_l, cold_l, check_exact=True)


def test_sparse_synthesis_panel_axis_parity(tmp_path: Path):
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    from factor_synthesis.factor_reader import PreloadedFactorPanelCache
    from utils.market_factor import MarketFactorValueStore

    d = pd.date_range("2024-01-02", periods=4)
    raw = pd.DataFrame(dict(date=[d[0], d[1], d[2], d[2]], stock_code=["B", "A", "B", "A"], factor_name="f", factor_value=[1., 2., 3., 4.]))
    c = PreloadedFactorPanelCache()
    w = c.put_long_frame(
        store=MarketFactorValueStore(tmp_path / "s"), slot_id="s", frequency="1d", session_view=None, market_db={},
        factor_identities={"f": "a" * 64}, ambiguous_if_unpinned=frozenset(), covered_factors=["f"],
        start_date=str(d[0].date()), end_date=str(d[-1].date()), is_utc_axis=False, instruments=["A", "B"], frame=raw,
    )
    w.columns = w.columns.set_names([None, "stock_code"])
    args = (["f"], str(d[0].date()), str(d[-1].date()))
    expected = process_raw_factor_df(raw, *args, grid=d)
    actual = process_raw_factor_df(pd.DataFrame(), *args, grid=d, wide_panel=w)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_preloaded_cache_marks_uncommitted_registered_identity_ambiguous(tmp_path: Path, monkeypatch):
    """CB-3 (I5): uncommitted registered identity keeps hot/cold unpinned FactorLoader fail-closed parity."""
    import json
    from utils.market_db.identity import bind_market_db_fingerprint
    from utils.market_factor import build_identity_record, compute_factor_identity_hash

    store, slot, mdb, idents, dates, stocks, factors, reader = _seed_panel_cache_env(tmp_path, "uncommitted_ident")
    uncommitted_hash, payload = compute_factor_identity_hash(
        factor_id="f1", factor_class="tests.CacheAlpha", source_sha256="c" * 64, params={"aborted": True},
        frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session",
        calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id, slot_config_hash="b" * 64,
        adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"v": 1}, mdb), code_version="synthetic",
    )
    uncommitted_rec = build_identity_record(factor_identity_hash=uncommitted_hash, payload=payload, code_version_source="test")
    with store.identities_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(uncommitted_rec, sort_keys=True) + "\n")

    cold_unpinned = FactorLoader(factor_values_store=store, slot_id=slot.slot_id, frequency="1d", market_db=mdb)
    with pytest.raises(ValueError, match="Select one Scheme B identity"):
        cold_unpinned.load_factors(dates[9], stocks, ["f1"])

    cold_pinned = FactorLoader(factor_values_store=store, slot_id=slot.slot_id, frequency="1d", factor_identities={"f1": idents["f1"]}, market_db=mdb)
    expected = cold_pinned.load_factors(dates[9], stocks, ["f1"])

    with reader.panel_cache_scope() as cache:
        reader.get_multiple_factors(factors, dates[0], dates[-1], stock_pool=stocks)
        assert "f1" in cache._entries[-1].ambiguous_if_unpinned
        assert "f2" not in cache._entries[-1].ambiguous_if_unpinned

        calls = {"read": 0, "ident": 0}
        orig_read, orig_ident = store.read_factor_values, store.list_identities
        monkeypatch.setattr(store, "read_factor_values", lambda *a, **k: (calls.__setitem__("read", calls["read"] + 1), orig_read(*a, **k))[1])
        monkeypatch.setattr(store, "list_identities", lambda *a, **k: (calls.__setitem__("ident", calls["ident"] + 1), orig_ident(*a, **k))[1])

        hot_unpinned = FactorLoader(factor_values_store=store, slot_id=slot.slot_id, frequency="1d", market_db=mdb, preloaded_factor_cache=cache)
        with pytest.raises(ValueError, match="Select one Scheme B identity"):
            hot_unpinned.load_factors(dates[9], stocks, ["f1"])
        assert calls["ident"] >= 1

        calls["read"], calls["ident"] = 0, 0
        hot_pinned = FactorLoader(factor_values_store=store, slot_id=slot.slot_id, frequency="1d", factor_identities={"f1": idents["f1"]}, market_db=mdb, preloaded_factor_cache=cache)
        actual = hot_pinned.load_factors(dates[9], stocks, ["f1"])
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        assert calls == {"read": 0, "ident": 0}
