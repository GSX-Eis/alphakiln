"""Synthetic cross-snapshot dividend imports and disclosure-date cutoffs."""
import csv
from datetime import date, timedelta
import hashlib
import sys

import duckdb
import pandas as pd
import pytest

from data_pipeline.loaders import import_dividend_events_duckdb as loader
from data_pipeline.loaders.schema_registry import get_table_ddl

T0, T1, T2 = (date(2026, 1, day) for day in (5, 10, 12))
EVENT = dict(
    stock_code="S00", report_date="2025-12-31", a_ex_dividend_date="2026-02-01",
    company_name="Example", bonus_type="cash", plan_progress=None,
    a_registration_date=None, a_bonus_date=None, bonus_ratio_rmb=None,
    dividend_ratio=None, transfer_ratio=None, bonus_amount_rmb=1.0,
    implementation_pub_date=T0, source_record_id=100, bonus_cancel_pub_date=None,
)
REVISION = dict(EVENT, implementation_pub_date=T2, bonus_amount_rmb=1.5, source_record_id=101)


def write_csv(path, *rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def db(tmp_path):
    return tmp_path / "market.duckdb"


def load(db, *rows):
    loader.import_dividend_events(db, write_csv(db.with_suffix(".csv"), *rows))


@pytest.fixture
def conn(db):
    # Keep one observer open across commits to avoid reopening the store for every assertion.
    with duckdb.connect(str(db)) as connection:
        yield connection


def read(conn, cutoff):
    from utils.jq_ashare_local import read_dividend_events_asof

    return read_dividend_events_asof(conn, cutoff)


def query(conn, sql):
    return conn.execute(sql).fetchall()


@pytest.mark.parametrize("future", [1.5, 1_000_000.0])
def test_history_prefix_invariance(db, conn, future):
    original = [dict(EVENT, stock_code=f"S{i:02}", bonus_amount_rmb=i + 1.0) for i in range(20)]
    load(db, *original)
    prefix = {day: read(conn, day).frame for day in (T0 + timedelta(days=1), T1)}
    assert prefix[T1].bonus_amount_rmb.tolist() == list(range(1, 21))

    load(db, *(dict(row, implementation_pub_date=T2, bonus_amount_rmb=future + i)
               for i, row in enumerate(original)))
    for day, before in prefix.items():
        after = read(conn, day).frame
        pd.testing.assert_frame_equal(before, after, check_exact=True)
        assert after.groupby(after.report_date.dt.year).bonus_amount_rmb.sum().to_dict() == {2025: 210}
    result = read(conn, T2 + timedelta(days=1))
    assert (result.source_table, result.history_coverage) == ("dividend_events_history", "recorded_versions")
    assert result.frame.bonus_amount_rmb.tolist() == [future + i for i in range(20)]
    assert result.frame.stock_code.is_unique


@pytest.mark.parametrize("same_batch", [True, False])
@pytest.mark.parametrize("change", [{"bonus_amount_rmb": 1.5}, {"plan_progress": "complete"}])
def test_conflicting_payload_rolls_back(db, conn, same_batch, change):
    load(db, EVENT)
    first = dict(EVENT, stock_code="NEW") if same_batch else EVENT
    conflict = dict(first, source_record_id=101, **change)
    generation = query(conn, "SELECT generation FROM meta.cache_revision")
    batch = [REVISION, first, conflict] if same_batch else [REVISION, conflict]
    with pytest.raises(ValueError, match="version_key"):
        load(db, *batch)
    assert query(conn, "SELECT source_record_id FROM dividend_events_history") == [(100,)]
    assert query(conn, "SELECT bonus_amount_rmb FROM dividend_events") == [(1.0,)]
    assert query(conn, "SELECT generation FROM meta.cache_revision") == generation
    assert read(conn, T1).frame.bonus_amount_rmb.tolist() == [1.0]


def test_nullable_versions_and_invalid_event_keys(db, conn):
    rows = [
        dict(EVENT, implementation_pub_date=None),
        dict(EVENT, source_record_id=None),
        dict(EVENT, stock_code="B", implementation_pub_date=None, source_record_id=None),
        dict(EVENT, stock_code=None),
        dict(EVENT, report_date=None),
        dict(EVENT, a_ex_dividend_date=None, implementation_pub_date=None),
    ]
    for _ in range(2):
        load(db, *rows)
        assert query(conn, "SELECT stock_code, implementation_pub_date, source_record_id "
                         "FROM dividend_events_history ORDER BY 1, 2 NULLS LAST") == [
            ("B", None, None), ("S00", T0, None), ("S00", None, 100)]
    key = hashlib.sha256(b'["S00","2025-12-31","2026-02-01",null,null,"cash"]').hexdigest()
    assert query(conn, "SELECT version_key FROM dividend_events_history WHERE source_record_id=100") == [(key,)]
    assert read(conn, T1).frame.stock_code.tolist() == ["S00"]


def test_reimport_old_csv_keeps_latest_snapshot(db, monkeypatch, capsys):
    path = db.with_suffix(".csv")
    monkeypatch.setattr(sys, "argv", ["loader", "--db", str(db), "--csv", str(path)])
    for row in (EVENT, REVISION, EVENT):
        write_csv(path, row)
        assert loader.main() == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "[OK] dividend_events: staged=1 before=1 after=1 (+0) distinct_stocks=1"
    )
    with duckdb.connect(str(db), read_only=True) as conn:
        assert query(conn, "SELECT bonus_amount_rmb FROM dividend_events") == [(1.5,)]
        assert query(conn, "SELECT COUNT(*) FROM dividend_events_history") == [(2,)]


def seed_snapshot(conn):
    conn.execute(get_table_ddl("dividend_events"))
    conn.execute("""
        INSERT INTO dividend_events (stock_code, company_name, report_date, a_ex_dividend_date,
                                     bonus_type, implementation_pub_date, bonus_amount_rmb)
        VALUES ('S00', 'Example', '2025-12-31', '2026-02-01', 'cash', '2026-01-05', 1)
    """)


def test_snapshot_fallback_and_atomic_migration_retry(db, conn):
    seed_snapshot(conn)
    conn.execute("ALTER TABLE dividend_events DROP COLUMN bonus_cancel_pub_date")
    fallback = read(conn, T1)
    assert (fallback.source_table, fallback.history_coverage) == ("dividend_events", "snapshot_fallback")
    assert fallback.frame.bonus_amount_rmb.tolist() == [1.0]
    assert read(conn, date(2026, 1, 4)).frame.empty
    with pytest.raises(ValueError, match="version_key"):
        load(db, dict(EVENT, bonus_amount_rmb=9), REVISION)
    assert query(conn, "SHOW TABLES") == [("dividend_events",)]
    assert "bonus_cancel_pub_date" not in {row[0] for row in query(conn, "DESCRIBE dividend_events")}
    assert query(conn, "SELECT bonus_amount_rmb FROM dividend_events") == [(1.0,)]
    load(db, EVENT, REVISION)
    assert query(conn, "SELECT source_record_id, bonus_amount_rmb FROM dividend_events_history "
                     "ORDER BY implementation_pub_date") == [(100, 1.0), (101, 1.5)]
    assert query(conn, "SELECT bonus_amount_rmb FROM dividend_events") == [(1.5,)]
    assert read(conn, T1).frame.bonus_amount_rmb.tolist() == [1.0]


@pytest.mark.parametrize("split", [False, True], ids=["same-batch", "split-batch"])
def test_migrated_snapshot_matches_fresh_import(db, conn, split):
    paid = dict(EVENT, source_record_id=101)
    cancelled = dict(EVENT, source_record_id=99, bonus_cancel_pub_date=T2, bonus_amount_rmb=0.0)
    seed_snapshot(conn)
    if split:
        load(db, paid)
        prefix = read(conn, T1).frame
        load(db, cancelled)
        pd.testing.assert_frame_equal(read(conn, T1).frame, prefix, check_exact=True)
    else:
        load(db, paid, cancelled)

    fresh_db = db.with_name("fresh.duckdb")
    load(fresh_db, paid, cancelled)
    with duckdb.connect(str(fresh_db), read_only=True) as fresh:
        snapshot = "SELECT bonus_amount_rmb, bonus_cancel_pub_date FROM dividend_events"
        assert query(conn, snapshot) == query(fresh, snapshot) == [(0.0, T2)]
        history = "SELECT * FROM dividend_events_history ORDER BY version_key"
        assert query(conn, history) == query(fresh, history)
        for day, amount in [(T1, 1.0), (T2 + timedelta(days=1), 0.0)]:
            actual = read(conn, day).frame
            assert actual.bonus_amount_rmb.tolist() == [amount]
            pd.testing.assert_frame_equal(actual, read(fresh, day).frame, check_exact=True)


def test_replay_only_fills_missing_source_id(db, conn):
    seed_snapshot(conn)
    for supplied, expected in [(None, None), (100, 100), (200, 100)]:
        load(db, dict(EVENT, source_record_id=supplied))
        assert query(conn, "SELECT source_record_id FROM dividend_events_history") == [(expected,)]


@pytest.mark.parametrize("with_backfill", [False, True], ids=["fresh", "same-event-backfill"])
def test_csv_version_with_missing_id_does_not_change_on_replay(db, conn, with_backfill):
    if with_backfill:
        seed_snapshot(conn)
        conn.execute("UPDATE dividend_events SET implementation_pub_date = DATE '2026-01-04'")
    paid = dict(EVENT, source_record_id=None)
    cancelled = dict(EVENT, source_record_id=99, bonus_cancel_pub_date=T2,
                     bonus_amount_rmb=0.0)
    load(db, paid, cancelled)
    snapshot = "SELECT bonus_amount_rmb, bonus_cancel_pub_date FROM dividend_events"
    assert query(conn, snapshot) == [(0.0, T2)]
    prefix = read(conn, T1).frame
    assert prefix.source_record_id.isna().all()

    load(db, dict(paid, source_record_id=101))

    assert query(conn, snapshot) == [(0.0, T2)]
    pd.testing.assert_frame_equal(read(conn, T1).frame, prefix, check_exact=True)


def test_cancellation_and_snapshot_order(db, monkeypatch):
    paid = dict(EVENT, source_record_id=101, bonus_amount_rmb=1.5)
    cancelled = dict(EVENT, bonus_cancel_pub_date=T2, source_record_id=99, bonus_amount_rmb=0.0)
    write_csv(db.parent / "dividend_events_a.csv", paid, dict(paid, source_record_id=None))
    write_csv(db.parent / "dividend_events_b.csv", cancelled, dict(paid, source_record_id=98))
    monkeypatch.setattr(sys, "argv", ["loader", "--source", str(db.parent), "--db", str(db)])
    assert loader.main() == 0
    with duckdb.connect(str(db), read_only=True) as conn:
        assert query(conn, "SELECT source_record_id FROM dividend_events_history ORDER BY 1") == [(99,), (101,)]
        assert query(conn, "SELECT bonus_amount_rmb, bonus_cancel_pub_date FROM dividend_events") == [(0.0, T2)]
        assert read(conn, T1).frame.bonus_amount_rmb.tolist() == [1.5]
        assert read(conn, T2 + timedelta(days=1)).frame.bonus_amount_rmb.tolist() == [0.0]


def test_cancellation_clock_and_tie_break(db, conn):
    load(db, REVISION, dict(EVENT, bonus_cancel_pub_date=T2, bonus_amount_rmb=0),
         dict(EVENT, stock_code="B", implementation_pub_date=None, bonus_cancel_pub_date=T2),
         dict(EVENT, stock_code="C", implementation_pub_date=T2, bonus_cancel_pub_date=T0))
    # C disclosed its cancellation first. The implementation is still private.
    early = read(conn, T1).frame
    assert early.stock_code.tolist() == ["C"]
    assert early.implementation_pub_date.isna().all()
    visible = read(conn, T2 + timedelta(days=1)).frame
    assert visible.stock_code.tolist() == ["B", "C", "S00"]
    assert visible.bonus_amount_rmb.tolist() == [1, 1, 0]
    assert visible.effective_pub_date.dt.date.tolist() == [T2] * 3


@pytest.mark.parametrize("report,ex_date,implementation", [
    ("31/12/2025", "15/02/2026", "15/01/2026"),
    ("2025-12-31", "2026-02-15", "2026-01-15"),
])
def test_import_preserves_legacy_csv_date_format(db, conn, report, ex_date, implementation):
    load(db, dict(EVENT, report_date=report, a_ex_dividend_date=ex_date,
                  implementation_pub_date=implementation))
    expected = [(date(2025, 12, 31), date(2026, 2, 15), date(2026, 1, 15))]
    columns = "report_date, a_ex_dividend_date, implementation_pub_date"
    assert query(conn, f"SELECT {columns} FROM dividend_events") == expected
    assert query(conn, f"SELECT {columns} FROM dividend_events_history") == expected
    key = hashlib.sha256(b'["S00","2025-12-31","2026-02-15","2026-01-15",null,"cash"]').hexdigest()
    assert query(conn, "SELECT version_key FROM dividend_events_history") == [(key,)]


@pytest.mark.parametrize("setup,namespace", [
    ("ATTACH ':memory:' AS research", "research.main"),
    ("CREATE SCHEMA research", "research"),
])
def test_snapshot_fallback_with_history_in_another_catalog(conn, setup, namespace):
    conn.execute(get_table_ddl("dividend_events"))
    conn.execute("""
        INSERT INTO dividend_events
            (stock_code, report_date, a_ex_dividend_date, implementation_pub_date, bonus_amount_rmb)
        VALUES ('S00', DATE '2025-12-31', DATE '2026-02-01', DATE '2026-01-05', 1)
    """)
    conn.execute(setup)
    conn.execute(get_table_ddl("dividend_events_history").replace(
        "EXISTS dividend_events_history", f"EXISTS {namespace}.dividend_events_history",
    ))
    result = read(conn, T1)
    assert (result.source_table, result.history_coverage) == ("dividend_events", "snapshot_fallback")
    assert result.frame.bonus_amount_rmb.tolist() == [1.0]


@pytest.mark.parametrize("with_ex", [False, True])
def test_proposal_stages_and_cancellation(db, conn, with_ex):
    proposal = dict(EVENT, implementation_pub_date=None, board_plan_pub_date=T0,
                    shareholders_plan_pub_date=None, board_plan_bonusnote="first")
    if not with_ex:
        del proposal["a_ex_dividend_date"]
    load(db, proposal)
    assert read(conn, T0).frame.empty
    prefix = read(conn, T0 + timedelta(days=1)).frame
    assert prefix.bonus_amount_rmb.tolist() == [1]
    proposal.setdefault("a_ex_dividend_date", None)
    approved = dict(proposal, shareholders_plan_pub_date=T1, bonus_amount_rmb=2)
    paid = dict(approved, a_ex_dividend_date=EVENT["a_ex_dividend_date"],
                implementation_pub_date=T2, bonus_amount_rmb=3)
    cancel = T2 + timedelta(days=2)
    load(db, approved, paid, dict(paid, bonus_cancel_pub_date=cancel, bonus_amount_rmb=0))
    pd.testing.assert_frame_equal(read(conn, T1).frame, prefix, check_exact=True)
    for day, amount, disclosed in [(T2, 2, T1), (cancel, 3, T2), (cancel + timedelta(days=1), 0, cancel)]:
        row = read(conn, day).frame
        assert row.bonus_amount_rmb.tolist() == [amount]
        assert row.effective_pub_date.dt.date.tolist() == [disclosed]
        assert row.bonus_cancel_pub_date.notna().tolist() == [day > cancel]


@pytest.mark.parametrize("change", [
    dict(board_plan_bonusnote="updated"), dict(bonus_ratio_rmb=5), dict(plan_progress="revised"),
])
def test_proposal_payloads_do_not_collide(db, conn, change):
    first = dict(REVISION, board_plan_pub_date=T0, board_plan_bonusnote="first")
    if "plan_progress" in change:
        first["plan_progress"] = "proposed"
        load(db, first)
        load(db, dict(first, source_record_id=102, **change))
        assert query(conn, "SELECT plan_progress FROM dividend_events_history "
                           "ORDER BY source_record_id") == [("proposed",), ("revised",)]
    else:
        load(db, first, dict(first, source_record_id=102, **change))
    assert query(conn, "SELECT count(DISTINCT version_key) FROM dividend_events_history") == [(2,)]
    visible = read(conn, T1).frame
    assert visible.effective_pub_date.dt.date.tolist() == [T0]
    assert visible.implementation_pub_date.isna().all()
    if "plan_progress" in change:
        assert visible.plan_progress.isna().all()
        visible = read(conn, T2 + timedelta(days=1)).frame
    assert visible[next(iter(change))].tolist() == list(change.values())


@pytest.mark.parametrize("previous_migration", [False, True])
def test_legacy_proposal_key_preserves_backfill(db, conn, previous_migration):
    seed_snapshot(conn)
    conn.execute("UPDATE dividend_events SET board_plan_pub_date = DATE '2026-01-01'")
    conn.execute(get_table_ddl("dividend_events_history"))
    old = hashlib.sha256(b'["S00","2025-12-31","2026-02-01","2026-01-05",null]').hexdigest()
    conn.execute("CREATE SCHEMA IF NOT EXISTS meta")
    if previous_migration:
        conn.execute("CREATE TABLE meta.dividend_plan_migration AS SELECT true AS legacy_history_gap")
        old = conn.execute("""
            SELECT sha256(to_json(row(?, board_plan_pub_date, board_plan_bonusnote,
                   shareholders_plan_pub_date, shareholders_plan_bonusnote, bonus_ratio_rmb,
                   dividend_ratio, transfer_ratio, bonus_amount_rmb))) FROM dividend_events
        """, [old]).fetchone()[0]
    conn.execute("INSERT INTO dividend_events_history SELECT *, NULL, ? FROM dividend_events", [old])
    conn.execute("CREATE TABLE meta.dividend_snapshot_backfill (version_key VARCHAR PRIMARY KEY)")
    conn.execute("INSERT INTO meta.dividend_snapshot_backfill VALUES (?)", [old])
    row = dict(EVENT, board_plan_pub_date="2026-01-01")
    load(db, row)
    load(db, dict(row, source_record_id=200))
    assert query(conn, "SELECT source_record_id FROM dividend_events_history") == [(100,)]
    assert query(conn, "SELECT count(*) FROM dividend_events_history "
                       "JOIN meta.dividend_snapshot_backfill USING(version_key)") == [(1,)]
    assert read(conn, T1).history_coverage == "legacy_history_gap"


@pytest.mark.parametrize("future_ex", ["2026-02-15", "2026-01-20"])
def test_future_implementation_does_not_reassign_past_proposals(db, conn, future_ex):
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures

    dated = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=None,
                 bonus_amount_rmb=10, bonus_ratio_rmb=10)
    pending = dict(dated, a_ex_dividend_date=None, bonus_amount_rmb=15,
                   bonus_ratio_rmb=15, source_record_id=101)
    load(db, dated, pending)
    grid = pd.DataFrame({"instrument_id": ["S00"], "session_id": [T1.isoformat()],
                         "timestamp_utc": pd.to_datetime([T1], utc=True)})
    aux = AShareAuxFeatures(conn, None)
    feature = "dividend_events.bonus_ratio_rmb"
    before = read(conn, T1).frame
    aux_before = aux.read_aux_features(grid, features=[feature])
    assert before.bonus_amount_rmb.tolist() == aux_before[feature].tolist() == [15]
    load(db, dict(EVENT, a_ex_dividend_date=future_ex, implementation_pub_date=T2,
                  bonus_amount_rmb=1e6, bonus_ratio_rmb=1e6, source_record_id=102))
    pd.testing.assert_frame_equal(read(conn, T1).frame, before, check_exact=True)
    pd.testing.assert_frame_equal(
        aux.read_aux_features(grid, features=[feature]), aux_before, check_exact=True)
    days = [T1, T2, T2 + timedelta(days=1)]
    mixed = pd.DataFrame({"instrument_id": "S00", "session_id": [d.isoformat() for d in days],
                          "timestamp_utc": pd.to_datetime(days, utc=True)})
    assert aux.read_aux_features(mixed, features=[feature])[feature].tolist() == [15, 15, 1e6]
    assert sorted(read(conn, days[-1]).frame.bonus_amount_rmb) == [15, 1e6]


@pytest.mark.parametrize("second_implementation", [T2, T2 + timedelta(days=1)])
def test_dated_proposals_remain_separate_before_implementation(db, conn, second_implementation):
    first = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=T2,
                 bonus_amount_rmb=10)
    second = dict(first, a_ex_dividend_date="2026-02-15", implementation_pub_date=second_implementation,
                  bonus_amount_rmb=15, source_record_id=101)
    load(db, first, second)
    # Without distinct bonus_type or event_id, undisclosed future ex-dates cannot split same-day proposals (I1).
    visible_res = read(conn, T1)
    assert visible_res.history_coverage == "combined_stage_gap"
    visible = visible_res.frame
    assert visible.a_ex_dividend_date.isna().all()
    assert visible.bonus_amount_rmb.tolist() == ([15] if second_implementation == T2 else [10])
    pd.testing.assert_frame_equal(read(conn, T2).frame, visible, check_exact=True)
    final = read(conn, second_implementation + timedelta(days=1)).frame
    assert sorted(final.bonus_amount_rmb) == [10, 15]
    assert final.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1), date(2026, 2, 15)]

    # Explicit bonus_type separates same-board combined proposals causally before implementation.
    typed_db = db.with_name(f"typed_{second_implementation.isoformat()}.duckdb")
    load(typed_db, dict(first, bonus_type="中期分红"), dict(second, bonus_type="年度分红"))
    with duckdb.connect(str(typed_db), read_only=True) as tcon:
        tvis = read(tcon, T1).frame
        assert tvis.a_ex_dividend_date.isna().all()
        assert sorted(tvis.bonus_amount_rmb) == [10, 15]
        tafter = read(tcon, T2 + timedelta(days=1)).frame
        assert sorted(tafter.bonus_amount_rmb) == [10, 15]
        assert tafter.a_ex_dividend_date.count() == (2 if second_implementation == T2 else 1)

    # Explicit event_id also separates same-board combined proposals causally before implementation.
    conn.execute("ALTER TABLE dividend_events_history ADD COLUMN event_id VARCHAR")
    conn.execute("UPDATE dividend_events_history SET event_id = 'E1' WHERE source_record_id = 100")
    conn.execute("UPDATE dividend_events_history SET event_id = 'E2' WHERE source_record_id = 101")
    evis = read(conn, T1).frame
    assert evis.a_ex_dividend_date.isna().all()
    assert sorted(evis.bonus_amount_rmb) == [10, 15]


@pytest.mark.parametrize("ex_date,amount", [("2026-02-15", 10), ("2026-01-20", 1e6)])
def test_future_implementation_keeps_assignment(db, conn, ex_date, amount):
    plan = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=None,
                a_ex_dividend_date=None, bonus_amount_rmb=10)
    first = dict(EVENT, implementation_pub_date=T1, bonus_amount_rmb=20, source_record_id=101)
    load(db, plan, first)
    before = {day: read(conn, day).frame for day in (T0, T1, T2)}
    assert before[T1].bonus_amount_rmb.tolist() == [10]
    assert before[T2].bonus_amount_rmb.tolist() == [20]
    load(db, dict(plan, implementation_pub_date=T2, a_ex_dividend_date=ex_date,
                  source_record_id=102, bonus_amount_rmb=amount))
    for day, frame in before.items():
        pd.testing.assert_frame_equal(frame, read(conn, day).frame, check_exact=True)
    assert sorted(read(conn, T2 + timedelta(days=1)).frame.bonus_amount_rmb) == sorted([20, amount])


@pytest.mark.parametrize("future", [30, 1e6])
def test_later_shareholder_disclosure_preserves_board_prefix(db, conn, future):
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures

    original = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=date(2026, 1, 20),
                    bonus_amount_rmb=10, bonus_ratio_rmb=10)
    load(db, original)
    days = [T1, T2, T2 + timedelta(days=1)]
    grid = pd.DataFrame({"instrument_id": "S00", "session_id": [str(d) for d in days],
                         "timestamp_utc": pd.to_datetime(days, utc=True)})
    aux = AShareAuxFeatures(conn, None)
    key = "dividend_events.bonus_ratio_rmb"
    result = read(conn, T1)
    before = result.frame
    assert before.bonus_amount_rmb.tolist() == [10]
    assert aux.read_aux_features(grid, features=[key])[key].tolist() == [10] * 3
    load(db, dict(original, implementation_pub_date=None, shareholders_plan_pub_date=T2,
                  source_record_id=101, bonus_amount_rmb=future, bonus_ratio_rmb=future))
    for day in days[:2]:
        pd.testing.assert_frame_equal(before, read(conn, day).frame, check_exact=True)
    assert result.history_coverage == "combined_stage_gap"
    assert read(conn, days[-1]).frame.bonus_amount_rmb.tolist() == [future]
    assert aux.read_aux_features(grid, features=[key])[key].tolist() == [10, 10, future]


@pytest.mark.parametrize("shareholder", [False, True])
@pytest.mark.parametrize("order", ["combined", "forward", "reverse"])
def test_combined_batch_preserves_board_prefix(db, conn, shareholder, order):
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures

    original = dict(EVENT, board_plan_pub_date=T0, shareholders_plan_pub_date=None,
                    implementation_pub_date=date(2026, 1, 20) if shareholder else T1,
                    bonus_amount_rmb=10, bonus_ratio_rmb=10)
    correction = dict(original, source_record_id=101, bonus_amount_rmb=30,
                      bonus_ratio_rmb=30, shareholders_plan_pub_date=T2 if shareholder else None,
                      implementation_pub_date=None if shareholder else T2)
    if order == "combined":
        load(db, original, correction)
    else:
        for row in ((original, correction) if order == "forward" else (correction, original)):
            load(db, row)
    days = [T1, T2, T2 + timedelta(days=1)]
    grid = pd.DataFrame({"instrument_id": "S00", "session_id": [str(day) for day in days],
                         "timestamp_utc": pd.to_datetime(days, utc=True)})
    key = "dividend_events.bonus_ratio_rmb"
    amount = [read(conn, day).frame.bonus_amount_rmb.tolist() for day in days]
    feature = AShareAuxFeatures(conn, None).read_aux_features(grid, features=[key])[key].tolist()
    assert (amount, feature) == ([[10], [10], [30]], [10, 10, 30])


@pytest.mark.parametrize("bonus_types", [
    pytest.param(("中期分红", "年度分红"), id="typed-interim-annual"),
    pytest.param((None, None), id="null-bonus-type"),
])
@pytest.mark.parametrize("carry_board_anchor", [True, False], ids=["anchored-impl", "unanchored-impl"])
def test_nere3478_same_report_multi_dividend_and_prefix_invariance(db, conn, bonus_types, carry_board_anchor):
    """Spec-First CE1-CE3 (I1): interim + annual payouts on one report_date stay isolated without double-counting."""
    interim_type, annual_type = bonus_types
    base = dict(
        EVENT, stock_code="000002.XSHE", report_date="2023-12-31",
        board_plan_pub_date=None, shareholders_plan_pub_date=None,
        implementation_pub_date=None, bonus_cancel_pub_date=None,
        a_ex_dividend_date=None, bonus_amount_rmb=1.0,
    )
    interim = dict(
        base, bonus_type=interim_type, implementation_pub_date=date(2023, 9, 10),
        a_ex_dividend_date="2023-09-18", bonus_ratio_rmb=1.0, bonus_amount_rmb=1.0, source_record_id=201,
    )
    annual_plan = dict(
        base, bonus_type=annual_type, board_plan_pub_date=date(2024, 3, 20),
        bonus_ratio_rmb=3.0, bonus_amount_rmb=3.0, source_record_id=202,
    )
    annual_impl = dict(
        base, bonus_type=annual_type,
        board_plan_pub_date=date(2024, 3, 20) if carry_board_anchor else None,
        implementation_pub_date=date(2024, 5, 15), a_ex_dividend_date="2024-05-22",
        bonus_ratio_rmb=3.0, bonus_amount_rmb=3.0, source_record_id=203,
    )

    load(db, interim, annual_plan)
    asof_plan = date(2024, 3, 21)
    before_plan = read(conn, asof_plan)
    assert before_plan.history_coverage == "recorded_versions"
    assert sorted(before_plan.frame.bonus_ratio_rmb.tolist()) == [1.0, 3.0]
    assert before_plan.frame.bonus_ratio_rmb.sum() == pytest.approx(4.0)

    # I1 prefix invariance: appending future implementation does not alter 2024-03-21 view.
    load(db, annual_impl)
    pd.testing.assert_frame_equal(read(conn, asof_plan).frame, before_plan.frame, check_exact=True)
    after_impl = read(conn, date(2024, 5, 16))
    assert after_impl.history_coverage == "recorded_versions"
    assert sorted(after_impl.frame.bonus_ratio_rmb.tolist()) == [1.0, 3.0]
    assert after_impl.frame.bonus_ratio_rmb.sum() == pytest.approx(4.0)

    # I1 prefix invariance under future value mutation (1e6).
    future_mut = dict(
        base, bonus_type=annual_type, implementation_pub_date=date(2024, 6, 1),
        a_ex_dividend_date="2024-05-22", bonus_ratio_rmb=1e6, bonus_amount_rmb=1e6, source_record_id=204,
    )
    load(db, future_mut)
    pd.testing.assert_frame_equal(read(conn, asof_plan).frame, before_plan.frame, check_exact=True)
    pd.testing.assert_frame_equal(read(conn, date(2024, 5, 16)).frame, after_impl.frame, check_exact=True)


@pytest.mark.parametrize("bonus_types", [
    pytest.param(("中期分红", "年度分红"), id="typed"),
    pytest.param((None, None), id="null-type"),
])
def test_nere3478_single_event_cancellation_isolates_prior_implemented_dividend(db, conn, bonus_types):
    """Spec-First CE4: cancelling annual plan closes only annual event while interim remains visible."""
    interim_type, annual_type = bonus_types
    base = dict(
        EVENT, stock_code="000002.XSHE", report_date="2023-12-31",
        board_plan_pub_date=None, shareholders_plan_pub_date=None,
        implementation_pub_date=None, bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    interim = dict(
        base, bonus_type=interim_type, implementation_pub_date=date(2023, 9, 10),
        a_ex_dividend_date="2023-09-18", bonus_ratio_rmb=1.0, bonus_amount_rmb=1.0, source_record_id=301,
    )
    annual_plan = dict(
        base, bonus_type=annual_type, board_plan_pub_date=date(2024, 3, 20),
        bonus_ratio_rmb=3.0, bonus_amount_rmb=3.0, source_record_id=302,
    )
    annual_cancel = dict(
        base, bonus_type=annual_type, board_plan_pub_date=date(2024, 3, 20),
        bonus_cancel_pub_date=date(2024, 4, 10), bonus_ratio_rmb=0.0, bonus_amount_rmb=0.0, source_record_id=303,
    )
    load(db, interim, annual_plan, annual_cancel)
    after_cancel = read(conn, date(2024, 4, 11)).frame
    active = after_cancel.loc[after_cancel.bonus_cancel_pub_date.isna()]
    cancelled = after_cancel.loc[after_cancel.bonus_cancel_pub_date.notna()]
    assert active.bonus_ratio_rmb.tolist() == [1.0]
    assert len(cancelled) == 1
    assert cancelled.bonus_cancel_pub_date.dt.date.tolist() == [date(2024, 4, 10)]


def test_nere3478_ambiguous_concurrent_proposals_and_explicit_event_id(db, conn):
    """Spec-First CE5: two concurrent unanchored open proposals + unanchored impl flag ambiguous_event_link without double-counting."""
    base = dict(
        EVENT, stock_code="000002.XSHE", report_date="2023-12-31", bonus_type=None,
        board_plan_pub_date=None, shareholders_plan_pub_date=None,
        implementation_pub_date=None, bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    prop_a = dict(base, board_plan_pub_date=date(2024, 3, 10), bonus_ratio_rmb=1.0, bonus_amount_rmb=1.0, source_record_id=401)
    prop_b = dict(base, board_plan_pub_date=date(2024, 3, 20), bonus_ratio_rmb=2.0, bonus_amount_rmb=2.0, source_record_id=402)
    impl_c = dict(
        base, implementation_pub_date=date(2024, 5, 15), a_ex_dividend_date="2024-05-22",
        bonus_ratio_rmb=2.0, bonus_amount_rmb=2.0, source_record_id=403,
    )
    load(db, prop_a, prop_b)
    before = read(conn, date(2024, 3, 21))
    assert before.history_coverage == "recorded_versions"
    assert sorted(before.frame.bonus_ratio_rmb.tolist()) == [1.0, 2.0]

    load(db, impl_c)
    pd.testing.assert_frame_equal(read(conn, date(2024, 3, 21)).frame, before.frame, check_exact=True)
    after = read(conn, date(2024, 5, 16))
    assert after.history_coverage == "ambiguous_event_link"
    assert after.frame.bonus_ratio_rmb.tolist() == [2.0]

    # Explicit event_id resolves Layer-1 identity deterministically with zero ambiguity.
    conn.execute("ALTER TABLE dividend_events_history ADD COLUMN event_id VARCHAR")
    conn.execute("UPDATE dividend_events_history SET event_id = 'E1' WHERE source_record_id = 401")
    conn.execute("UPDATE dividend_events_history SET event_id = 'E2' WHERE source_record_id IN (402, 403)")
    resolved = read(conn, date(2024, 5, 16))
    assert resolved.history_coverage == "recorded_versions"
    assert sorted(resolved.frame.bonus_ratio_rmb.tolist()) == [1.0, 2.0]


def test_nere3478_csv_optional_columns_validation_bonus_type_key_and_impl_only(db, conn):
    """Spec-First CE6: single-source CSV column completion, required/clock validation, bonus_type version_key, impl-only row."""
    # 1. CSV omitting optional columns (company_name, a_registration_date, bonus_type, etc.) succeeds.
    minimal_rows = [
        {"stock_code": "000002.XSHE", "report_date": "2023-12-31", "implementation_pub_date": "2024-05-15", "bonus_ratio_rmb": 3.0},
    ]
    load(db, *minimal_rows)
    res = read(conn, date(2024, 5, 16))
    assert res.frame.stock_code.tolist() == ["000002.XSHE"]
    assert res.frame.bonus_ratio_rmb.tolist() == [3.0]
    assert res.frame.company_name.isna().all()

    # 2. Missing required identity columns or all clock columns raises explicit ValueError.
    for bad_row, match in [
        ({"report_date": "2023-12-31", "implementation_pub_date": "2024-05-15"}, "stock_code"),
        ({"stock_code": "000002.XSHE", "implementation_pub_date": "2024-05-15"}, "report_date"),
        ({"stock_code": "000002.XSHE", "report_date": "2023-12-31", "bonus_ratio_rmb": 1.0}, "clock"),
    ]:
        with pytest.raises(ValueError, match=match):
            load(db, bad_row)

    # 3. Same ex-date and implementation_pub_date with distinct bonus_type never collides and replays idempotently.
    same_day_a = dict(
        EVENT, stock_code="000001.XSHE", report_date="2023-12-31",
        a_ex_dividend_date="2024-05-22", implementation_pub_date=date(2024, 5, 15),
        bonus_type="中期分红", bonus_amount_rmb=1.0, source_record_id=501,
    )
    same_day_b = dict(
        same_day_a, bonus_type="特别分红", bonus_amount_rmb=2.0, source_record_id=502,
    )
    load(db, same_day_a, same_day_b)
    count_once = query(conn, "SELECT count(*) FROM dividend_events_history WHERE stock_code = '000001.XSHE'")[0][0]
    load(db, same_day_a, same_day_b)
    count_twice = query(conn, "SELECT count(*) FROM dividend_events_history WHERE stock_code = '000001.XSHE'")[0][0]
    assert count_once == count_twice == 2
    assert sorted(read(conn, date(2024, 5, 16)).frame.query("stock_code == '000001.XSHE'").bonus_amount_rmb.tolist()) == [1.0, 2.0]

    # 4. Existing DB with progress_key=true smoothly migrates to event_type_key=true without losing rows.
    mig_db = db.with_name("mig_progress.duckdb")
    with duckdb.connect(str(mig_db)) as mcon:
        seed_snapshot(mcon)
        mcon.execute(get_table_ddl("dividend_events_history"))
        legacy_k = hashlib.sha256(b'["S00","2025-12-31","2026-02-01","2026-01-05",null]').hexdigest()
        mcon.execute("INSERT INTO dividend_events_history SELECT *, NULL, ? FROM dividend_events", [legacy_k])
        mcon.execute("CREATE SCHEMA IF NOT EXISTS meta")
        mcon.execute("CREATE TABLE meta.dividend_snapshot_backfill (version_key VARCHAR PRIMARY KEY)")
        mcon.execute("INSERT INTO meta.dividend_snapshot_backfill VALUES (?)", [legacy_k])
        mcon.execute("CREATE TABLE meta.dividend_plan_migration AS SELECT false AS legacy_history_gap, true AS progress_key")
    load(mig_db, dict(EVENT, bonus_type="特别分红", bonus_amount_rmb=9.0, source_record_id=601))
    with duckdb.connect(str(mig_db), read_only=True) as mcon:
        assert query(mcon, "SELECT event_type_key FROM meta.dividend_plan_migration") == [(True,)]
        assert sorted(query(mcon, "SELECT bonus_type, bonus_amount_rmb FROM dividend_events_history")) == [
            ("cash", 1.0), ("特别分红", 9.0),
        ]


@pytest.mark.parametrize("future_ex", ["2026-02-01", "2026-02-15"])
def test_nere3478_future_ex_cannot_rewrite_paid_event(db, conn, future_ex):
    """Gate 1 R1 P0-1: unmasked future a_ex_dividend_date must not overwrite a prior closed payout."""
    paid = dict(EVENT, board_plan_pub_date=None)
    future = dict(
        paid, board_plan_pub_date=T1, implementation_pub_date=T2,
        a_ex_dividend_date=future_ex, bonus_amount_rmb=3, source_record_id=101,
    )
    load(db, paid, future)
    frame = read(conn, T1 + timedelta(days=1)).frame
    assert sorted(frame.bonus_amount_rmb.tolist()) == [1.0, 3.0]


def test_nere3478_same_day_implementations_keep_distinct_anchors(db, conn):
    """Gate 1 R1 P0-2: same-day undated implementations with distinct board anchors stay separate."""
    a = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=None, a_ex_dividend_date=None)
    b = dict(a, board_plan_pub_date=T1, bonus_amount_rmb=2, source_record_id=101)
    load(
        db, a, b,
        dict(a, implementation_pub_date=T2, bonus_amount_rmb=10, source_record_id=102),
        dict(b, implementation_pub_date=T2, bonus_amount_rmb=20, source_record_id=103),
    )
    frame = read(conn, T2 + timedelta(days=1)).frame
    assert sorted(frame.bonus_amount_rmb.tolist()) == [10.0, 20.0]


def test_nere3478_closed_event_supplemental_ex_date_and_anchor_cancellation(db, conn):
    """Gate 1 R1 P0-3: closed event absorbs supplemental ex-date without double-counting and anchor-only cancellation."""
    row = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=T1, a_ex_dividend_date=None)
    load(db, row, dict(row, a_ex_dividend_date="2026-02-01", source_record_id=101))
    assert read(conn, T2).frame.bonus_amount_rmb.tolist() == [1.0]

    db2 = db.with_name("cancel_anchor.duckdb")
    paid = dict(EVENT, board_plan_pub_date=T0)
    plan = dict(
        paid, board_plan_pub_date=T1, implementation_pub_date=None,
        a_ex_dividend_date=None, bonus_amount_rmb=3, source_record_id=101,
    )
    cancel = dict(
        paid, implementation_pub_date=None, a_ex_dividend_date=None,
        bonus_cancel_pub_date=T2, bonus_amount_rmb=0, source_record_id=102,
    )
    load(db2, paid, plan, cancel)
    with duckdb.connect(str(db2), read_only=True) as con2:
        frame = read(con2, T2 + timedelta(days=1)).frame
        assert frame.loc[frame.bonus_cancel_pub_date.isna(), "bonus_amount_rmb"].tolist() == [3.0]


def test_nere3478_missing_anchor_is_not_a_match_with_multiple_open_plans(db, conn):
    """Gate 1 R1 P0-4: multiple open plans with no shared anchor flag ambiguous_event_link."""
    base = dict(
        EVENT, board_plan_pub_date=None, shareholders_plan_pub_date=None,
        implementation_pub_date=None, a_ex_dividend_date=None,
    )
    a = dict(base, shareholders_plan_pub_date=T0)
    b = dict(base, board_plan_pub_date=T1, bonus_amount_rmb=2, source_record_id=101)
    impl = dict(
        base, board_plan_pub_date=T2, implementation_pub_date=T2,
        a_ex_dividend_date="2026-02-01", bonus_amount_rmb=3, source_record_id=102,
    )
    load(db, a, b, impl)
    assert read(conn, T2 + timedelta(days=1)).history_coverage == "ambiguous_event_link"


def test_nere3501_standalone_board_plus_combined_impl_and_cancel_no_double_count(db, conn):
    """CB-1 (Codex B1 / Gemini B1, I1): standalone board plan + combined impl/cancel stay in one slot."""
    p = dict(
        stock_code="000002.XSHE", report_date="2023-12-31", bonus_type="年度分红",
        board_plan_pub_date="2024-03-20", bonus_ratio_rmb=1.0, bonus_amount_rmb=1.0,
    )
    i = dict(
        p, shareholders_plan_pub_date="2024-04-10", implementation_pub_date="2024-05-15",
        a_ex_dividend_date="2024-05-22", bonus_cancel_pub_date=None,
        bonus_ratio_rmb=3.0, bonus_amount_rmb=3.0,
    )
    c = dict(i, bonus_cancel_pub_date="2024-05-25", bonus_ratio_rmb=0.0, bonus_amount_rmb=0.0)

    load(db, p)
    prefix_before_sh = read(conn, date(2024, 4, 10)).frame
    assert prefix_before_sh.bonus_amount_rmb.tolist() == [1.0]

    load(db, i, c)
    # I1 prefix invariance before 2024-04-10 shareholders disclosure becomes visible.
    pd.testing.assert_frame_equal(read(conn, date(2024, 4, 10)).frame, prefix_before_sh, check_exact=True)
    # After 2024-04-10 combined shareholders stage, still 1 row (no orphan slot / 2x count).
    mid = read(conn, date(2024, 4, 15)).frame
    assert len(mid) == 1 and mid.bonus_amount_rmb.tolist() == [3.0]
    assert read(conn, date(2024, 5, 16)).frame.bonus_amount_rmb.tolist() == [3.0]
    assert read(conn, date(2024, 5, 26)).frame.bonus_amount_rmb.tolist() == [0.0]

    # Gemini B1 equal-amount variant: prefix and full DB agree on 1 row / 3.0 at 2024-04-15 & 2024-05-16.
    db2 = db.with_name("cb1_equal.duckdb")
    p_eq = dict(p, bonus_ratio_rmb=3.0, bonus_amount_rmb=30000.0)
    i_eq = dict(i, bonus_ratio_rmb=3.0, bonus_amount_rmb=30000.0)
    load(db2, p_eq)
    with duckdb.connect(str(db2)) as con2:
        pref_mid = read(con2, date(2024, 4, 15)).frame
        assert len(pref_mid) == 1 and float(pref_mid.bonus_ratio_rmb.sum()) == 3.0
        load(db2, i_eq)
        before_cancel = {asof: read(con2, asof).frame for asof in (date(2024, 4, 15), date(2024, 5, 16))}
        for asof, df in before_cancel.items():
            assert len(df) == 1 and float(df.bonus_ratio_rmb.sum()) == 3.0
            assert float(df.bonus_amount_rmb.sum()) == 30000.0
        c_eq = dict(
            i_eq, bonus_cancel_pub_date="2024-05-25",
            bonus_ratio_rmb=0.0, bonus_amount_rmb=0.0, source_record_id=102,
        )
        load(db2, c_eq)
        for asof, prev in before_cancel.items():
            pd.testing.assert_frame_equal(read(con2, asof).frame, prev, check_exact=True)
        assert read(con2, date(2024, 5, 26)).frame.bonus_amount_rmb.tolist() == [0.0]


@pytest.mark.parametrize(
    "plans,impls,asof,expected",
    [
        pytest.param(
            [("2024-03-20", 1.0, 1), ("2024-03-21", 2.0, 2)],
            [("2024-03-20", "2024-05-15", "2024-05-22", 3.0, 3),
             ("2024-03-21", "2024-05-15", "2024-05-22", 4.0, 4)],
            date(2024, 5, 17),
            [3.0, 4.0],
            id="codex-b2-same-impl-and-ex",
        ),
        pytest.param(
            [("2024-03-01", 1.0, 1), ("2024-04-01", 3.0, 2)],
            [("2024-03-01", "2024-05-01", "2024-06-03", 1.0, 3),
             ("2024-04-01", "2024-05-02", "2024-06-03", 3.0, 4)],
            date(2024, 5, 3),
            [1.0, 3.0],
            id="opus-b1-sequential-impl-same-ex",
        ),
    ],
)
def test_nere3501_same_ex_date_respects_distinct_board_anchors(db, conn, plans, impls, asof, expected):
    """CB-2 (Codex B2 / Opus B1): same ex-date implementations match their own board anchor without overwriting."""
    base = dict(
        stock_code="SYNTH.XSHE", report_date="2023-12-31", bonus_type="年度分红",
        implementation_pub_date=None, a_ex_dividend_date=None,
    )
    rows = [
        dict(base, board_plan_pub_date=b, bonus_amount_rmb=amt, source_record_id=sid)
        for b, amt, sid in plans
    ] + [
        dict(base, board_plan_pub_date=b, implementation_pub_date=imp,
             a_ex_dividend_date=ex, bonus_amount_rmb=amt, source_record_id=sid)
        for b, imp, ex, amt, sid in impls
    ]
    load(db, *rows)
    res = read(conn, asof)
    assert res.history_coverage == "recorded_versions"
    assert res.frame.sort_values("board_plan_pub_date").bonus_amount_rmb.tolist() == expected


def test_nere3501_future_undisclosed_ex_date_cannot_merge_visible_plans(db):
    """CB-3 (Opus B2, I1): mutating an undisclosed future ex-date must not alter past proposal slots."""
    frames = []
    for day in (3, 4):
        case_db = db.with_name(f"cb3_d{day}.duckdb")
        rows = [
            dict(
                stock_code="SYNTH.XSHE", report_date="2023-12-31",
                board_plan_pub_date="2024-03-01", implementation_pub_date="2024-05-01",
                a_ex_dividend_date="2024-06-03", bonus_amount_rmb=1.0,
            ),
            dict(
                stock_code="SYNTH.XSHE", report_date="2023-12-31",
                board_plan_pub_date="2024-04-01", implementation_pub_date="2024-05-02",
                a_ex_dividend_date=f"2024-06-0{day}", bonus_amount_rmb=3.0,
            ),
        ]
        load(case_db, *rows)
        with duckdb.connect(str(case_db), read_only=True) as con:
            res = read(con, date(2024, 4, 2))
            assert sorted(res.frame.bonus_amount_rmb.tolist()) == [1.0, 3.0]
            frames.append(res.frame)
    pd.testing.assert_frame_equal(frames[0], frames[1], check_exact=True)


@pytest.mark.parametrize("case", ["sh_only_standalone", "sh_only_combined"])
def test_nere3501_proposal_branch_flags_multi_open_ambiguity(db, conn, case):
    """Gemini NB-1: undated proposal branch must propagate multi-open-plan ambiguity fail-visibly."""
    base = dict(
        EVENT, board_plan_pub_date=None, shareholders_plan_pub_date=None,
        implementation_pub_date=None, a_ex_dividend_date=None, bonus_type=None,
    )
    r1 = dict(base, board_plan_pub_date=date(2024, 3, 10), bonus_amount_rmb=1.0, source_record_id=701)
    r2 = dict(base, board_plan_pub_date=date(2024, 3, 20), bonus_amount_rmb=2.0, source_record_id=702)
    if case == "sh_only_standalone":
        r3 = dict(base, shareholders_plan_pub_date=date(2024, 4, 10), bonus_amount_rmb=2.0, source_record_id=703)
    else:
        r3 = dict(
            base, shareholders_plan_pub_date=date(2024, 4, 10), implementation_pub_date=date(2024, 5, 15),
            a_ex_dividend_date="2024-05-22", bonus_amount_rmb=2.0, source_record_id=713,
        )
    before_asof, after_asof = date(2024, 3, 21), date(2024, 4, 11)

    load(db, r1, r2)
    before = read(conn, before_asof)
    assert before.history_coverage == "recorded_versions"
    load(db, r3)
    pd.testing.assert_frame_equal(read(conn, before_asof).frame, before.frame, check_exact=True)
    after = read(conn, after_asof)
    assert after.history_coverage == "ambiguous_event_link"


def test_nere3501_same_board_future_ex_does_not_change_history(db):
    """Gate 1 R1 P0 #1 (Option A / I1): same-board combined rows stay invariant to undisclosed future ex-date."""
    p = dict(
        EVENT, report_date="2023-12-31", bonus_type="年度分红",
        board_plan_pub_date="2024-03-01", implementation_pub_date="2024-05-01",
        a_ex_dividend_date="2024-06-03", bonus_amount_rmb=1.0,
    )
    frames = []
    for day in (3, 4):
        case_db = db.with_name(f"future_ex_{day}.duckdb")
        q = dict(
            p, implementation_pub_date="2024-05-02", source_record_id=101,
            a_ex_dividend_date=f"2024-06-0{day}", bonus_amount_rmb=3.0,
        )
        load(case_db, p, q)
        with duckdb.connect(str(case_db), read_only=True) as conn:
            res = read(conn, date(2024, 4, 2))
            assert res.frame.bonus_amount_rmb.tolist() == [1.0]
            frames.append(res.frame)
    pd.testing.assert_frame_equal(frames[0], frames[1], check_exact=True)


@pytest.mark.parametrize("impl_ex", [None, "2024-05-22"], ids=["undated-impl", "dated-impl"])
def test_nere3501_same_day_implementation_closes_proposal(db, conn, impl_ex):
    """Gate 1 R1 P0 #2: same-day shareholders proposal is closed by same-day unanchored implementation."""
    p = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=None,
        shareholders_plan_pub_date="2024-04-10", implementation_pub_date=None,
        a_ex_dividend_date=None, bonus_amount_rmb=1.0,
    )
    i = dict(
        p, shareholders_plan_pub_date=None, implementation_pub_date="2024-04-10",
        a_ex_dividend_date=impl_ex, bonus_amount_rmb=3.0, source_record_id=101,
    )
    load(db, p, i)
    assert read(conn, date(2024, 4, 11)).frame.bonus_amount_rmb.tolist() == [3.0]


def test_nere3501_shareholder_stage_matches_prefix_at_april_15(db, conn):
    """Gate 1 R1 P1 #1 (I1): board+shareholders prefix at 04-15 is frame-equal after future impl/cancel."""
    p = dict(
        EVENT, report_date="2023-12-31", bonus_type="年度分红",
        board_plan_pub_date="2024-03-20", shareholders_plan_pub_date=None,
        implementation_pub_date=None, a_ex_dividend_date=None,
    )
    sh = dict(p, shareholders_plan_pub_date="2024-04-10", bonus_amount_rmb=3.0, source_record_id=101)
    impl = dict(sh, implementation_pub_date="2024-05-15", a_ex_dividend_date="2024-05-22", source_record_id=102)
    cancel = dict(impl, bonus_cancel_pub_date="2024-05-25", bonus_amount_rmb=0.0, source_record_id=103)
    load(db, p, sh)
    cutoff = date(2024, 4, 15)
    before = read(conn, cutoff)
    assert before.frame.bonus_amount_rmb.tolist() == [3.0]
    load(db, impl, cancel)
    after = read(conn, cutoff)
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)
    assert before.history_coverage == after.history_coverage


@pytest.mark.parametrize(
    "cancel_first,cancel_second",
    [(False, True), (True, True), (True, False)],
    ids=["second-cancelled", "both-cancelled", "first-cancelled"],
)
def test_nere3501_later_cancellation_does_not_hide_same_day_implementation(
    db, conn, cancel_first, cancel_second,
):
    """Gate 1 R2 P0, NERE-3517 & NERE-3536 (I1): future cancellation must not alter append-only prefix or hide same-day impl."""
    first = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=T2, bonus_amount_rmb=10)
    second = dict(first, a_ex_dividend_date="2026-02-15", bonus_amount_rmb=15, source_record_id=101)
    load(db, first, second)
    before_t1 = read(conn, T1).frame
    cutoff = T2 + timedelta(days=1)
    assert sorted(read(conn, cutoff).frame.bonus_amount_rmb) == [10, 15]

    cancel_day = T2 + timedelta(days=2)
    full_db = db.with_name(f"with_later_cancellation_{cancel_first}_{cancel_second}.duckdb")
    row1 = dict(first, bonus_cancel_pub_date=cancel_day) if cancel_first else first
    row2 = dict(second, bonus_cancel_pub_date=cancel_day) if cancel_second else second
    load(full_db, row1, row2)
    with duckdb.connect(str(full_db), read_only=True) as full:
        after_t1 = read(full, T1).frame
        if (cancel_first, cancel_second) == (False, True):
            # Non-append-only overwrite without uncancelled second: uncancelled first wins at T1.
            assert after_t1.bonus_amount_rmb.tolist() == [10.0]
        else:
            pd.testing.assert_frame_equal(before_t1, after_t1, check_exact=True)
        visible = read(full, cutoff).frame
        assert sorted(visible.bonus_amount_rmb) == [10, 15]
        assert visible.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1), date(2026, 2, 15)]
        after_cancel = read(full, cancel_day + timedelta(days=1)).frame
        assert after_cancel.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1), date(2026, 2, 15)]
        assert after_cancel.bonus_cancel_pub_date.notna().tolist() == [cancel_first, cancel_second]

    # Strict append-only history DB preserving uncancelled originals: T1 prefix matches exactly for all 3 cases.
    cancels = [row for row, flag in ((row1, cancel_first), (row2, cancel_second)) if flag]
    load(db, *cancels)
    pd.testing.assert_frame_equal(before_t1, read(conn, T1).frame, check_exact=True)
    visible_app = read(conn, cutoff).frame
    assert sorted(visible_app.bonus_amount_rmb) == [10, 15]
    assert visible_app.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1), date(2026, 2, 15)]
    after_cancel_app = read(conn, cancel_day + timedelta(days=1)).frame
    assert after_cancel_app.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1), date(2026, 2, 15)]
    assert after_cancel_app.bonus_cancel_pub_date.notna().tolist() == [cancel_first, cancel_second]


def test_nere3501_cancel_clock_preserves_previously_disclosed_proposal_ex_date(db, conn):
    """Gate 1 R3 P0 (I1): future cancel clock must not mask an ex-date already disclosed on an impl-less proposal."""
    proposal = dict(EVENT, board_plan_pub_date=T0, implementation_pub_date=None)
    load(db, proposal)
    before = read(conn, T1).frame.a_ex_dividend_date.dt.date.tolist()
    assert before == [date(2026, 2, 1)]
    full_db = db.with_name("same_proposal_with_later_cancel.duckdb")
    load(full_db, dict(proposal, bonus_cancel_pub_date=T2))
    with duckdb.connect(str(full_db), read_only=True) as full:
        after = read(full, T1).frame.a_ex_dividend_date.dt.date.tolist()
        assert after == before
        cancelled = read(full, T2 + timedelta(days=1)).frame
        assert cancelled.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1)]
        assert cancelled.bonus_cancel_pub_date.dt.date.tolist() == [T2]


def test_nere3517_future_cancel_keeps_standalone_board_winner(db, conn):
    """Gate 1 R1 P0 #1 (I1) & NERE-3524 P0-2: append-only standalone board winner stays invariant to future cancel."""
    first = dict(
        EVENT, board_plan_pub_date=T0, implementation_pub_date=None,
        a_ex_dividend_date=None, bonus_amount_rmb=10.0,
    )
    second = dict(first, source_record_id=101, bonus_amount_rmb=15.0)
    load(db, first, second)
    before = read(conn, T1).frame
    assert before.bonus_amount_rmb.tolist() == [15.0]

    # Separate DB without standalone second (non-append-only overwrite): standalone first wins at T1 over future-cancel row.
    full_db = db.with_name("later_cancel.duckdb")
    load(full_db, first, dict(second, bonus_cancel_pub_date=T2))
    with duckdb.connect(str(full_db), read_only=True) as full:
        after = read(full, T1).frame
        assert after.bonus_amount_rmb.tolist() == [10.0]
        assert after.source_record_id.tolist() == [100]
        cancelled = read(full, T2 + timedelta(days=1)).frame
        assert cancelled.bonus_cancel_pub_date.dt.date.tolist() == [T2]

    # Append-only history DB preserving standalone second: full frame (incl. provenance) matches exactly.
    load(db, dict(second, bonus_cancel_pub_date=T2))
    pd.testing.assert_frame_equal(before, read(conn, T1).frame, check_exact=True)


def test_nere3517_future_cancel_keeps_disclosed_zero_payout(db, conn):
    """Gate 1 R1 P0 #2 (I1): disclosed zero-payout board proposal stays visible before future cancel."""
    proposal = dict(
        EVENT, board_plan_pub_date=T0, implementation_pub_date=T2,
        bonus_amount_rmb=0.0,
    )
    load(db, proposal)
    before = read(conn, T1).frame
    assert before.bonus_amount_rmb.tolist() == [0.0]
    full_db = db.with_name("later_cancel_zero.duckdb")
    load(full_db, dict(proposal, bonus_cancel_pub_date=T2))
    with duckdb.connect(str(full_db), read_only=True) as full:
        pd.testing.assert_frame_equal(before, read(full, T1).frame, check_exact=True)


def _create_empty_quality_aux_tables(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS dividend_quality_financial_events (
        statement_type VARCHAR, stock_code VARCHAR, pub_date DATE, start_date DATE, end_date DATE,
        net_profit DOUBLE, net_operate_cash_flow DOUBLE, total_liability DOUBLE, total_assets DOUBLE)""")
    conn.execute("CREATE TABLE IF NOT EXISTS valuation_daily(stock_code VARCHAR, date DATE, market_cap DOUBLE)")
    conn.execute("CREATE TABLE IF NOT EXISTS industry_membership(stock_code VARCHAR, date DATE, sw_l1_name VARCHAR)")


@pytest.mark.parametrize("direction", ["null_to_named", "named_to_null"])
@pytest.mark.parametrize("outcome", ["impl", "cancel"])
@pytest.mark.parametrize("carry_board", [True, False], ids=["anchored", "unanchored"])
def test_nere3524_bidirectional_bonus_type_wildcard_and_quality_history(
    db, conn, direction, outcome, carry_board,
):
    """Spec-First SF-A1 & SF-A2 (I1): NULL <-> named bonus_type merges without double-count or leaked cancellation."""
    from utils.jq_ashare_local.aux_features import (
        AShareAuxFeatures,
        _disclosed_dividends,
        _read_dividend_quality_history,
    )

    prop_type, next_type = (None, "年度分红") if direction == "null_to_named" else ("年度分红", None)
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=None,
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    proposal = dict(
        base, bonus_type=prop_type, board_plan_pub_date=date(2024, 3, 15),
        bonus_amount_rmb=10000.0, bonus_ratio_rmb=1.0, source_record_id=100,
    )
    load(db, proposal)
    asof_plan = date(2024, 3, 20)
    before = read(conn, asof_plan)
    assert before.history_coverage == "recorded_versions"
    assert before.frame.bonus_amount_rmb.tolist() == [10000.0]

    board_anchor = date(2024, 3, 15) if carry_board else None
    if outcome == "impl":
        followup = dict(
            base, bonus_type=next_type, board_plan_pub_date=board_anchor,
            implementation_pub_date=date(2024, 5, 10), a_ex_dividend_date="2024-05-20",
            bonus_amount_rmb=10000.0, bonus_ratio_rmb=1.0, source_record_id=101,
        )
    else:
        followup = dict(
            base, bonus_type=next_type, board_plan_pub_date=board_anchor,
            bonus_cancel_pub_date=date(2024, 4, 10),
            bonus_amount_rmb=0.0, bonus_ratio_rmb=0.0, source_record_id=101,
        )
    load(db, followup)

    after_plan = read(conn, asof_plan)
    assert after_plan.history_coverage == "recorded_versions"
    pd.testing.assert_frame_equal(before.frame, after_plan.frame, check_exact=True)

    grid = pd.DataFrame({
        "instrument_id": ["S00"],
        "session_id": [asof_plan.isoformat()],
        "timestamp_utc": pd.to_datetime([asof_plan], utc=True),
    })
    aux_plan = AShareAuxFeatures(conn, None).read_aux_features(grid, features=["dividend_events.bonus_ratio_rmb"])
    assert aux_plan["dividend_events.bonus_ratio_rmb"].tolist() == [1.0]

    if outcome == "impl":
        after_impl = read(conn, date(2024, 6, 1))
        assert after_impl.history_coverage == "recorded_versions"
        assert after_impl.frame.bonus_amount_rmb.tolist() == [10000.0]
        _create_empty_quality_aux_tables(conn)
        hist = _read_dividend_quality_history(conn, ["S00"], date(2024, 3, 1), date(2024, 6, 2))
        divs = hist["dividends"]
        if direction == "named_to_null":
            assert _disclosed_dividends(divs, pd.Timestamp("2024-03-20")).bonus_amount_rmb.tolist() == [10000.0]
            assert _disclosed_dividends(divs, pd.Timestamp("2024-06-01")).bonus_amount_rmb.tolist() == [10000.0]
            # Later untyped cancellation still closes the inherited annual dividend in quality history.
            load(db, dict(
                followup, bonus_cancel_pub_date=date(2024, 6, 10),
                bonus_amount_rmb=0.0, bonus_ratio_rmb=0.0, source_record_id=102,
            ))
            hist_cancelled = _read_dividend_quality_history(conn, ["S00"], date(2024, 3, 1), date(2024, 6, 20))
            divs_c = hist_cancelled["dividends"]
            assert _disclosed_dividends(divs_c, pd.Timestamp("2024-06-01")).bonus_amount_rmb.tolist() == [10000.0]
            assert _disclosed_dividends(divs_c, pd.Timestamp("2024-06-15")).empty
        else:
            # I1: future named impl must not retroactively classify the earlier untyped proposal.
            assert _disclosed_dividends(divs, pd.Timestamp("2024-03-20")).empty
            assert _disclosed_dividends(divs, pd.Timestamp("2024-06-01")).bonus_amount_rmb.tolist() == [10000.0]
    else:
        after_cancel = read(conn, date(2024, 4, 15))
        assert after_cancel.history_coverage == "recorded_versions"
        assert len(after_cancel.frame) == 1
        assert after_cancel.frame.bonus_cancel_pub_date.dt.date.tolist() == [date(2024, 4, 10)]
        if direction == "named_to_null":
            _create_empty_quality_aux_tables(conn)
            hist = _read_dividend_quality_history(conn, ["S00"], date(2024, 3, 1), date(2024, 5, 1))
            divs = hist["dividends"]
            assert _disclosed_dividends(divs, pd.Timestamp("2024-03-20")).bonus_amount_rmb.tolist() == [10000.0]
            assert _disclosed_dividends(divs, pd.Timestamp("2024-04-15")).empty


@pytest.mark.parametrize("raw_type", ["2023年度分红", "  2023 年度分红\u3000", "２０２３ 年度分红"])
def test_nere3524_canonical_bonus_type_normalization_and_named_isolation(db, conn, raw_type):
    """Spec-First SF-A3: leading 4-digit year + whitespace/fullwidth normalization and same-day named isolation."""
    from utils.jq_ashare_local.aux_features import _disclosed_dividends, _read_dividend_quality_history
    from utils.jq_ashare_local.dividend_history import canonical_bonus_type

    assert canonical_bonus_type(raw_type) == "年度分红"
    assert canonical_bonus_type(None) is None
    assert canonical_bonus_type(" \u3000 ") is None
    assert canonical_bonus_type("2023") == "2023"

    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=None,
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    prop = dict(
        base, bonus_type=raw_type, board_plan_pub_date=date(2024, 3, 15),
        bonus_amount_rmb=10000.0, bonus_ratio_rmb=1.0, source_record_id=100,
    )
    impl = dict(
        base, bonus_type="年度分红", board_plan_pub_date=date(2024, 3, 15),
        implementation_pub_date=date(2024, 5, 10), a_ex_dividend_date="2024-05-20",
        bonus_amount_rmb=10000.0, bonus_ratio_rmb=1.0, source_record_id=101,
    )
    load(db, prop)
    before = read(conn, date(2024, 3, 20))
    load(db, impl)
    after_plan = read(conn, date(2024, 3, 20))
    assert after_plan.history_coverage == "recorded_versions"
    pd.testing.assert_frame_equal(before.frame, after_plan.frame, check_exact=True)
    after_impl = read(conn, date(2024, 6, 1))
    assert after_impl.history_coverage == "recorded_versions"
    assert after_impl.frame.bonus_amount_rmb.tolist() == [10000.0]

    _create_empty_quality_aux_tables(conn)
    hist = _read_dividend_quality_history(conn, ["S00"], date(2024, 3, 1), date(2024, 6, 1))
    assert _disclosed_dividends(hist["dividends"], pd.Timestamp("2024-03-20")).bonus_amount_rmb.tolist() == [10000.0]
    assert _disclosed_dividends(hist["dividends"], pd.Timestamp("2024-06-01")).bonus_amount_rmb.tolist() == [10000.0]

    # Standalone named proposal must not suppress a combined proposal of a different named bonus_type on the same day.
    iso_db = db.with_name("named_qualify_iso.duckdb")
    interim = dict(
        base, bonus_type="中期分红", board_plan_pub_date=date(2024, 3, 15),
        bonus_amount_rmb=5000.0, bonus_ratio_rmb=0.5, source_record_id=200,
    )
    annual = dict(
        base, bonus_type="年度分红", board_plan_pub_date=date(2024, 3, 15),
        implementation_pub_date=date(2024, 5, 10), a_ex_dividend_date="2024-05-20",
        bonus_amount_rmb=10000.0, bonus_ratio_rmb=1.0, source_record_id=201,
    )
    load(iso_db, interim, annual)
    with duckdb.connect(str(iso_db), read_only=True) as icon:
        assert sorted(read(icon, date(2024, 3, 20)).frame.bonus_amount_rmb.tolist()) == [5000.0, 10000.0]
        assert sorted(read(icon, date(2024, 6, 1)).frame.bonus_amount_rmb.tolist()) == [5000.0, 10000.0]


@pytest.mark.parametrize("case", [
    "two_named_open_null_impl",
    "two_named_open_null_cancel",
    "null_open_two_named_same_day_anchored",
    "null_open_two_named_same_day_unanchored",
])
def test_nere3524_ambiguous_wildcard_linking_fails_visibly(db, conn, case):
    """Spec-First SF-A4: competing wildcard/named links must flag ambiguous_event_link instead of mis-binding."""
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=None,
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    if case.startswith("two_named_open"):
        p1 = dict(base, bonus_type="中期分红", board_plan_pub_date=date(2024, 3, 10), bonus_amount_rmb=10000.0, source_record_id=100)
        p2 = dict(base, bonus_type="年度分红", board_plan_pub_date=date(2024, 3, 15), bonus_amount_rmb=20000.0, source_record_id=101)
        load(db, p1, p2)
        before = read(conn, date(2024, 3, 20))
        assert before.history_coverage == "recorded_versions"
        if case.endswith("impl"):
            event = dict(
                base, bonus_type=None, implementation_pub_date=date(2024, 5, 10),
                a_ex_dividend_date="2024-05-20", bonus_amount_rmb=20000.0, source_record_id=102,
            )
            asof_after = date(2024, 5, 11)
        else:
            event = dict(
                base, bonus_type=None, bonus_cancel_pub_date=date(2024, 4, 10),
                bonus_amount_rmb=0.0, source_record_id=102,
            )
            asof_after = date(2024, 4, 11)
        load(db, event)
        pd.testing.assert_frame_equal(before.frame, read(conn, date(2024, 3, 20)).frame, check_exact=True)
        after = read(conn, asof_after)
        assert after.history_coverage == "ambiguous_event_link"
    else:
        anchored = case.endswith("_anchored")
        prop = dict(base, bonus_type=None, board_plan_pub_date=date(2024, 3, 15), bonus_amount_rmb=10000.0, source_record_id=100)
        load(db, prop)
        before = read(conn, date(2024, 3, 20))
        assert before.history_coverage == "recorded_versions"
        board_anchor = date(2024, 3, 15) if anchored else None
        impl_a = dict(
            base, bonus_type="中期分红", board_plan_pub_date=board_anchor,
            implementation_pub_date=date(2024, 5, 10), a_ex_dividend_date="2024-05-20",
            bonus_amount_rmb=10000.0, source_record_id=101,
        )
        impl_b = dict(
            base, bonus_type="年度分红", board_plan_pub_date=board_anchor,
            implementation_pub_date=date(2024, 5, 10), a_ex_dividend_date="2024-05-25",
            bonus_amount_rmb=20000.0, source_record_id=102,
        )
        load(db, impl_a, impl_b)
        pd.testing.assert_frame_equal(before.frame, read(conn, date(2024, 3, 20)).frame, check_exact=True)
        after = read(conn, date(2024, 5, 11))
        assert after.history_coverage == "ambiguous_event_link"
        assert sorted(after.frame.bonus_amount_rmb.tolist()) == [10000.0, 20000.0]


@pytest.mark.parametrize("types", [
    pytest.param(("年度分红", "年度分红"), id="same-bonus-type-sql"),
    pytest.param((None, "年度分红"), id="null-to-named-tie-key"),
])
def test_nere3524_future_nonzero_cancel_prefix_invariance(db, conn, types):
    """Spec-First SF-A5 (P0-2, I1): appending a future non-zero cancel must not overwrite prior proposal prefix."""
    prop_type, cancel_type = types
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 10),
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        a_ex_dividend_date=None,
    )
    proposal = dict(
        base, bonus_type=prop_type, bonus_cancel_pub_date=None,
        bonus_ratio_rmb=2.0, bonus_amount_rmb=20000.0,
        board_plan_bonusnote="原方案", source_record_id=10,
    )
    load(db, proposal)
    cutoff = date(2024, 3, 15)
    before = read(conn, cutoff)
    assert before.history_coverage == "recorded_versions"
    assert before.frame.bonus_ratio_rmb.tolist() == [2.0]
    assert before.frame.bonus_amount_rmb.tolist() == [20000.0]
    assert before.frame.board_plan_bonusnote.tolist() == ["原方案"]
    assert before.frame.source_record_id.tolist() == [10]

    cancel = dict(
        base, bonus_type=cancel_type, bonus_cancel_pub_date=date(2024, 4, 1),
        bonus_ratio_rmb=1.0, bonus_amount_rmb=10000.0,
        board_plan_bonusnote="取消原方案", source_record_id=20,
    )
    load(db, cancel)
    after = read(conn, cutoff)
    assert after.history_coverage == "recorded_versions"
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)
    after_cancel = read(conn, date(2024, 4, 2)).frame
    assert after_cancel.bonus_cancel_pub_date.dt.date.tolist() == [date(2024, 4, 1)]
    assert after_cancel.source_record_id.tolist() == [20]


@pytest.mark.parametrize("prop_types,cancel_types", [
    pytest.param((None,), ("年度分红", "中期分红"), id="null-prop-two-named-cancels"),
    pytest.param(("年度分红", "中期分红"), (None,), id="two-named-props-null-cancel"),
])
def test_nere3524_future_cancels_cannot_change_dividend_prefix(db, conn, prop_types, cancel_types):
    """Gate 1 R1 P0 #1 (I1): future cancel rows carrying old proposal dates must not trigger early ambiguity."""
    plan = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 10),
        implementation_pub_date=None, a_ex_dividend_date=None,
        bonus_ratio_rmb=2.0, bonus_amount_rmb=20000.0,
    )
    load(db, *(dict(plan, bonus_type=t, source_record_id=10 + i) for i, t in enumerate(prop_types)))
    cutoff = date(2024, 3, 15)
    before = read(conn, cutoff)
    load(db, *(
        dict(
            plan, bonus_type=t, source_record_id=20 + i,
            bonus_cancel_pub_date=date(2024, 4, 1 + i),
            bonus_ratio_rmb=1.0, bonus_amount_rmb=10000.0,
        )
        for i, t in enumerate(cancel_types)
    ))
    after = read(conn, cutoff)
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)
    assert after.history_coverage == before.history_coverage == "recorded_versions"


@pytest.mark.parametrize(
    "later_stage,types,explicit_event_id,cancel_drops_later",
    [
        pytest.param("impl", ("年度分红", "年度分红"), None, False, id="board-impl-same-type"),
        pytest.param("shareholders", ("年度分红", "年度分红"), None, False, id="board-sh-same-type"),
        pytest.param("impl", (None, "年度分红"), None, False, id="board-impl-null-to-named"),
        pytest.param("impl", (None, "年度分红"), "E1", False, id="board-impl-explicit-event-id"),
        pytest.param("impl", ("年度分红", "年度分红"), None, True, id="c1-combined-vs-c2-future-cancel"),
    ],
)
def test_nere3536_future_nonzero_cancel_combined_stage_i1(
    db, conn, later_stage, types, explicit_event_id, cancel_drops_later,
):
    """CB-1 Gemini [B1] (I1): combined-stage proposals stay prefix-invariant under future non-zero cancel."""
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 1),
        shareholders_plan_pub_date=date(2024, 3, 20) if later_stage == "shareholders" else None,
        implementation_pub_date=date(2024, 3, 20) if later_stage == "impl" else None,
        a_ex_dividend_date=date(2024, 3, 25) if later_stage == "impl" else None,
    )
    r1 = dict(
        base, bonus_type=types[0], bonus_cancel_pub_date=None,
        bonus_amount_rmb=20000.0, board_plan_bonusnote="原方案", source_record_id=10,
    )
    r2 = dict(
        base, bonus_type=types[1], bonus_cancel_pub_date=date(2024, 4, 1),
        bonus_amount_rmb=10000.0, board_plan_bonusnote="取消原方案", source_record_id=20,
    )
    if cancel_drops_later:
        r2["implementation_pub_date"] = None
        r2["shareholders_plan_pub_date"] = None
        r2["a_ex_dividend_date"] = None
    load(db, r1)
    if explicit_event_id is not None:
        conn.execute("ALTER TABLE dividend_events_history ADD COLUMN event_id VARCHAR")
        conn.execute("UPDATE dividend_events_history SET event_id = ?", [explicit_event_id])
    cutoff = date(2024, 3, 15)
    before = read(conn, cutoff)
    assert before.frame.bonus_amount_rmb.tolist() == [20000.0]

    load(db, r2)
    if explicit_event_id is not None:
        conn.execute(
            "UPDATE dividend_events_history SET event_id = ? WHERE source_record_id = 20",
            [explicit_event_id],
        )
    after = read(conn, cutoff)
    assert after.history_coverage == before.history_coverage
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)

    after_cancel = read(conn, date(2024, 4, 2)).frame
    assert after_cancel.bonus_cancel_pub_date.dt.date.tolist() == [date(2024, 4, 1)]
    assert after_cancel.bonus_amount_rmb.tolist() == [10000.0]


@pytest.mark.parametrize("cancel_source_id", [20, 5], ids=["higher-src", "lower-src"])
def test_nere3536_future_null_cancel_keeps_two_named_combined_plans(db, conn, cancel_source_id):
    """CB-1 Codex [B1] (I1): future NULL cancel must not erase same-day dual named combined plans."""
    from utils.jq_ashare_local.aux_features import AShareAuxFeatures

    a = dict(
        EVENT, board_plan_pub_date=T0, implementation_pub_date=T2,
        a_ex_dividend_date="2026-02-01", bonus_type="年度分红",
        bonus_amount_rmb=20.0, bonus_ratio_rmb=2.0, source_record_id=10,
    )
    b = dict(
        a, bonus_type="中期分红", a_ex_dividend_date="2026-02-15",
        bonus_amount_rmb=30.0, bonus_ratio_rmb=3.0, source_record_id=11,
    )
    load(db, a, b)
    before = read(conn, T1)
    assert before.history_coverage == "combined_stage_gap"
    assert sorted(before.frame.bonus_amount_rmb.tolist()) == [20.0, 30.0]

    grid = pd.DataFrame({
        "instrument_id": ["S00"],
        "session_id": [T1.isoformat()],
        "timestamp_utc": pd.to_datetime([T1], utc=True),
    })
    aux = AShareAuxFeatures(conn, None)
    feature = "dividend_events.bonus_ratio_rmb"
    assert sorted(aux.read_aux_features(grid, features=[feature])[feature].tolist()) == [2.0, 3.0]

    cancel_day = T2 + timedelta(days=3)
    c = dict(
        a, bonus_type=None, bonus_cancel_pub_date=cancel_day,
        bonus_amount_rmb=10.0, bonus_ratio_rmb=1.0, source_record_id=cancel_source_id,
    )
    load(db, c)

    after = read(conn, T1)
    assert after.history_coverage == before.history_coverage
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)
    assert sorted(aux.read_aux_features(grid, features=[feature])[feature].tolist()) == [2.0, 3.0]

    # Before cancel pub date (after impl pub date), both named implementations remain intact and uncancelled.
    at_impl = read(conn, T2 + timedelta(days=1))
    assert at_impl.history_coverage == "combined_stage_gap"
    assert sorted(at_impl.frame.bonus_amount_rmb.tolist()) == [20.0, 30.0]
    assert at_impl.frame.bonus_cancel_pub_date.isna().all()

    # After cancel pub date, the NULL cancellation closes the matching 2026-02-01 event while 2026-02-15 stays active.
    after_cancel = read(conn, cancel_day + timedelta(days=1))
    assert after_cancel.history_coverage == "combined_stage_gap"
    cancelled = after_cancel.frame.sort_values("a_ex_dividend_date")
    assert cancelled.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1), date(2026, 2, 15)]
    assert cancelled.bonus_cancel_pub_date.notna().tolist() == [True, False]
    assert cancelled.bonus_amount_rmb.tolist() == [10.0, 30.0]


def test_nere3536_future_null_cancel_missing_board_preserves_shareholder_prefix(db, conn):
    """Gate 1 R1 P0 #1 (I1): future NULL cancel missing board anchor must not erase dual named shareholder plans."""
    sh = T0 + timedelta(days=2)
    a = dict(
        EVENT, board_plan_pub_date=T0, shareholders_plan_pub_date=sh,
        implementation_pub_date=T2, bonus_type="年度分红",
        bonus_amount_rmb=20.0, source_record_id=10,
    )
    b = dict(
        a, bonus_type="中期分红", bonus_amount_rmb=30.0,
        a_ex_dividend_date="2026-02-15", source_record_id=11,
    )
    load(db, a, b)
    before = read(conn, T1)
    assert sorted(before.frame.bonus_amount_rmb.tolist()) == [20.0, 30.0]

    cancel_day = T2 + timedelta(days=3)
    load(db, dict(
        a, board_plan_pub_date=None, bonus_type=None,
        bonus_cancel_pub_date=cancel_day, bonus_amount_rmb=10.0, source_record_id=20,
    ))
    after = read(conn, T1)
    assert after.history_coverage == before.history_coverage == "combined_stage_gap"
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)

    # Before cancel disclosure (after impl), both distinct ex-date implementations stay active.
    at_impl = read(conn, T2 + timedelta(days=1))
    assert at_impl.history_coverage == "combined_stage_gap"
    assert sorted(at_impl.frame.bonus_amount_rmb.tolist()) == [20.0, 30.0]
    assert at_impl.frame.bonus_cancel_pub_date.isna().all()

    # After cancel disclosure, 2026-02-01 is cancelled while 2026-02-15 stays active.
    after_cancel = read(conn, cancel_day + timedelta(days=1))
    assert after_cancel.history_coverage == "combined_stage_gap"
    cancelled = after_cancel.frame.sort_values("a_ex_dividend_date")
    assert cancelled.a_ex_dividend_date.dt.date.tolist() == [date(2026, 2, 1), date(2026, 2, 15)]
    assert cancelled.bonus_cancel_pub_date.notna().tolist() == [True, False]
    assert cancelled.bonus_amount_rmb.tolist() == [10.0, 30.0]


@pytest.mark.parametrize("use_event_id", [True, False], ids=["explicit-event-id", "bucket-slot"])
def test_nere3536_later_cancel_preserves_future_cancel_only_fallback(db, conn, use_event_id):
    """Gate 1 R1 P0 #2 (I1): cross-type fallback keeps earlier future cancel over later higher-src cancel."""
    a = dict(
        EVENT, board_plan_pub_date=T0, implementation_pub_date=T2,
        bonus_type="年度分红", bonus_amount_rmb=20.0, source_record_id=10,
        bonus_cancel_pub_date=T2 + timedelta(days=3),
    )
    load(db, a)
    if use_event_id:
        conn.execute("ALTER TABLE dividend_events_history ADD COLUMN event_id VARCHAR DEFAULT 'E1'")
    before = read(conn, T1)
    assert before.frame.bonus_amount_rmb.tolist() == [20.0]

    load(db, dict(
        a, bonus_type=None, bonus_amount_rmb=10.0, source_record_id=20,
        bonus_cancel_pub_date=T2 + timedelta(days=5),
    ))
    if use_event_id:
        conn.execute("UPDATE dividend_events_history SET event_id = 'E1' WHERE source_record_id = 20")
    after = read(conn, T1)
    assert after.history_coverage == before.history_coverage
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)


def test_nere3547_canonical_bonus_type_python_duckdb_parity(db, conn):
    """Spec-First CE-10c & Leader SSOT ruling: full Unicode NFKC/whitespace parity across SQL and Python."""
    from utils.jq_ashare_local.dividend_history import (
        canonical_bonus_type,
        dividend_timeline,
    )

    cases = [
        (None, None),
        ("", None),
        ("   \u3000\t\n ", None),
        ("2023", "2023"),
        (" ２０２３ ", "2023"),
        ("2023年", "2023年"),
        ("2023年度分红", "年度分红"),
        ("2023年年度分红", "年度分红"),
        ("  2023 年 年度分红\u3000", "年度分红"),
        ("2023年年报分红", "年度分红"),
        ("2023年报", "年度分红"),
        ("年度权益分派", "年度分红"),
        ("年报利润分配", "年度分红"),
        ("全年派息", "年度分红"),
        ("年度现金派息", "年度分红"),
        ("年度分红派息", "年度分红"),
        ("全年红利分配", "年度分红"),
        ("中期分红", "中期分红"),
        ("半年度权益分派", "中期分红"),
        ("2024年中报利润分配", "中期分红"),
        ("半年报现金分红", "中期分红"),
        ("一季度分红", "一季度分红"),
        ("第一季度权益分派", "一季度分红"),
        ("一季报利润分配", "一季度分红"),
        ("1季度派息", "一季度分红"),
        ("2024年Q1现金分红", "一季度分红"),
        ("Ｑ１分红", "一季度分红"),
        ("Q①分红", "一季度分红"),
        ("Ｑ¹分红", "一季度分红"),
        ("Ⓠ①分红", "一季度分红"),
        ("⼀季度分红", "一季度分红"),
        ("\u20282023年年度分红", "年度分红"),
        ("\u20292023年年度分红", "年度分红"),
        ("年度权益分派", "年度分红"),
        ("²⁰²³年年度分红", "年度分红"),
        ("𝟐𝟎𝟐𝟑年年度分红", "年度分红"),
        ("Q③分红", "三季度分红"),
        ("\u2003\u202f现金分红\u205f", None),
        ("＇cash＇", "'cash'"),
        ("㍻", "平成"),
        ("⑩", "10"),
        ("ﬃ", "ffi"),
        ("三季度分红", "三季度分红"),
        ("第三季度权益分派", "三季度分红"),
        ("三季报分配", "三季度分红"),
        ("3季度现金分红", "三季度分红"),
        ("Q3", "三季度分红"),
        ("特别分红", "特别分红"),
        ("特别权益分派", "特别分红"),
        ("特别派息", "特别分红"),
        ("2024年特别现金派息", "特别分红"),
        ("分红", None),
        ("现金分红", None),
        ("派息", None),
        ("现金派息", None),
        ("权益分派", None),
        ("利润分配", None),
        ("分红派息", None),
        ("现金分配", None),
        ("红利分配", None),
        ("2023年现金分红", None),
        ("2023年 分红", None),
        ("cash", "cash"),
        ("stock", "stock"),
        ("custom_unknown_label", "custom_unknown_label"),
        ("2023年2024年度分红", "2024年度分红"),
    ]
    rows = []
    expected_by_stock = {}
    for idx, (raw, expected) in enumerate(cases):
        assert canonical_bonus_type(raw) == expected, f"Python mismatch for {raw!r}"
        code = f"S{idx:03d}"
        rows.append(dict(EVENT, stock_code=code, bonus_type=raw, source_record_id=1000 + idx))
        expected_by_stock[code] = (raw, expected)
    load(db, *rows)

    res = read(conn, T1)
    assert len(res.frame) == len(cases)
    assert res.history_coverage == "recorded_versions"
    for row_idx, rec in res.frame.iterrows():
        raw_exp, canon_exp = expected_by_stock[rec["stock_code"]]
        actual_raw = None if pd.isna(rec["bonus_type"]) else rec["bonus_type"]
        actual_canon = None if pd.isna(res.resolved_bonus_types.iloc[row_idx]) else res.resolved_bonus_types.iloc[row_idx]
        expected_stored = None if raw_exp is None or raw_exp == "" else raw_exp
        assert actual_raw == expected_stored
        assert actual_canon == canon_exp

    # End-to-end multi-character NFKC slot merging ('㍻' -> '平成') with strict I1 prefix invariance.
    nfkc_db = db.with_name("nfkc_multi_char_merge.duckdb")
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 1),
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    prop = dict(base, bonus_type="㍻", bonus_amount_rmb=100.0, source_record_id=10)
    impl = dict(
        base, bonus_type="平成", implementation_pub_date=date(2024, 4, 1),
        a_ex_dividend_date="2024-04-20", bonus_amount_rmb=100.0, source_record_id=11,
    )
    load(nfkc_db, prop)
    with duckdb.connect(str(nfkc_db), read_only=True) as ro:
        before = read(ro, date(2024, 3, 10))
        assert before.history_coverage == "recorded_versions"
        assert before.frame.bonus_type.tolist() == ["㍻"]
        assert before.resolved_bonus_types.tolist() == ["平成"]
    load(nfkc_db, impl)
    with duckdb.connect(str(nfkc_db), read_only=True) as ro:
        after_plan = read(ro, date(2024, 3, 10))
        pd.testing.assert_frame_equal(before.frame, after_plan.frame, check_exact=True)
        after_impl = read(ro, date(2024, 4, 25))
        assert after_impl.history_coverage == "recorded_versions"
        assert len(after_impl.frame) == 1
        assert after_impl.frame.bonus_type.tolist() == ["平成"]
        assert after_impl.resolved_bonus_types.tolist() == ["平成"]
        # Read-only empty stock filter returns empty cleanly with zero state mutation.
        empty_ro = dividend_timeline(ro, date(2024, 4, 25), stocks=[])
        assert empty_ro.frame.empty

    # Read-only degenerate boundaries: all-None canonical map ('现金分红'), all-NULL bonus_type, and empty table.
    for tag, deg_rows in [
        ("all-generic-none", [dict(base, bonus_type="现金分红", bonus_amount_rmb=10.0, source_record_id=20)]),
        ("all-null-type", [dict(base, bonus_type=None, bonus_amount_rmb=10.0, source_record_id=21)]),
    ]:
        deg_db = db.with_name(f"ro_{tag}.duckdb")
        load(deg_db, *deg_rows)
        with duckdb.connect(str(deg_db), read_only=True) as ro:
            deg_res = read(ro, date(2024, 3, 10))
            assert deg_res.history_coverage == "recorded_versions"
            assert deg_res.frame.bonus_amount_rmb.tolist() == [10.0]
            assert deg_res.resolved_bonus_types.isna().all()
    empty_db = db.with_name("ro_empty.duckdb")
    with duckdb.connect(str(empty_db)) as wcon:
        wcon.execute(get_table_ddl("dividend_events_history"))
    with duckdb.connect(str(empty_db), read_only=True) as ro:
        assert read(ro, date(2024, 3, 10)).frame.empty


@pytest.mark.parametrize("proposal_type", ["2023年年度分红", "现金分红", None], ids=["annual-synonym", "generic-wildcard", "null-proposal"])
def test_nere3547_synonym_lifecycle_causal_resolved_types_and_multi_period_isolation(db, conn, proposal_type):
    """Spec-First CE-10a & CE-10b (I1, I4): synonym folding, causal resolved_bonus_types, and 3-slot isolation."""
    from utils.jq_ashare_local.aux_features import _disclosed_dividends, _read_dividend_quality_history

    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=None,
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    prop = dict(
        base, bonus_type=proposal_type, board_plan_pub_date=date(2024, 3, 15),
        bonus_amount_rmb=10000.0, bonus_ratio_rmb=1.0, source_record_id=100,
    )
    impl = dict(
        base, bonus_type="年度权益分派", board_plan_pub_date=date(2024, 3, 15),
        implementation_pub_date=date(2024, 5, 10), a_ex_dividend_date="2024-05-20",
        bonus_amount_rmb=10000.0, bonus_ratio_rmb=1.0, source_record_id=101,
    )
    cancel = dict(
        impl, bonus_type="现金分红", bonus_cancel_pub_date=date(2024, 6, 10),
        bonus_amount_rmb=0.0, bonus_ratio_rmb=0.0, source_record_id=102,
    )
    load(db, prop)
    before = read(conn, date(2024, 3, 20))
    assert before.history_coverage == "recorded_versions"
    load(db, impl, cancel)

    # I1 prefix invariance at proposal cutoff: future named impl never retroactively labels untyped/generic proposal.
    after_plan = read(conn, date(2024, 3, 20))
    pd.testing.assert_frame_equal(before.frame, after_plan.frame, check_exact=True)
    expected_plan_resolved = "年度分红" if proposal_type == "2023年年度分红" else None
    assert after_plan.resolved_bonus_types.tolist() == [expected_plan_resolved]

    # After impl, before cancel: single slot, raw bonus_type preserved, resolved_bonus_types == '年度分红'.
    after_impl = read(conn, date(2024, 5, 25))
    assert after_impl.history_coverage == "recorded_versions"
    assert len(after_impl.frame) == 1
    assert after_impl.frame.bonus_type.tolist() == ["年度权益分派"]
    assert after_impl.resolved_bonus_types.tolist() == ["年度分红"]
    assert after_impl.frame.bonus_amount_rmb.tolist() == [10000.0]

    _create_empty_quality_aux_tables(conn)
    hist = _read_dividend_quality_history(conn, ["S00"], date(2024, 3, 1), date(2024, 6, 20))
    divs = hist["dividends"]
    if expected_plan_resolved is None:
        assert _disclosed_dividends(divs, pd.Timestamp("2024-03-20")).empty
    else:
        assert _disclosed_dividends(divs, pd.Timestamp("2024-03-20")).bonus_amount_rmb.tolist() == [10000.0]
    assert _disclosed_dividends(divs, pd.Timestamp("2024-05-25")).bonus_amount_rmb.tolist() == [10000.0]
    assert _disclosed_dividends(divs, pd.Timestamp("2024-06-15")).empty

    # CE-10b: same-day interim + annual + special synonyms keep 3 independent slots.
    if proposal_type == "2023年年度分红":
        iso_db = db.with_name("three_period_slots.duckdb")
        load(
            iso_db,
            dict(base, bonus_type="半年度权益分派", board_plan_pub_date=date(2024, 3, 15), bonus_amount_rmb=50.0, source_record_id=201),
            dict(base, bonus_type="年度权益分派", board_plan_pub_date=date(2024, 3, 15), bonus_amount_rmb=100.0, source_record_id=202),
            dict(base, bonus_type="特别派息", board_plan_pub_date=date(2024, 3, 15), bonus_amount_rmb=30.0, source_record_id=203),
        )
        with duckdb.connect(str(iso_db), read_only=True) as icon:
            res = read(icon, date(2024, 3, 20))
            assert res.history_coverage == "recorded_versions"
            assert sorted(res.resolved_bonus_types.tolist()) == ["中期分红", "年度分红", "特别分红"]
            assert sorted(res.frame.bonus_type.tolist()) == ["半年度权益分派", "年度权益分派", "特别派息"]
            assert sorted(res.frame.bonus_amount_rmb.tolist()) == [30.0, 50.0, 100.0]


@pytest.mark.parametrize(
    "cancel_type,carry_board,expect_ambig",
    [
        pytest.param("中期分红", True, False, id="named-anchored-cancel"),
        pytest.param("中期分红", False, False, id="named-unanchored-cancel"),
        pytest.param(None, True, True, id="null-cancel-ambiguous"),
    ],
)
def test_nere3547_same_day_null_and_named_proposals_isolate_and_exact_cancel(
    db, conn, cancel_type, carry_board, expect_ambig,
):
    """Spec-First CE-11a (11-A): same-day standalone NULL + named proposals stay separate; exact named cancel spares NULL."""
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 1),
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    v1 = dict(base, bonus_type=None, bonus_amount_rmb=100.0, source_record_id=101)
    v2 = dict(base, bonus_type="中期分红", bonus_amount_rmb=50.0, source_record_id=102)
    load(db, v1, v2)
    before = read(conn, date(2024, 3, 10))
    assert before.history_coverage == "recorded_versions"
    assert sorted(before.frame.bonus_amount_rmb.tolist()) == [50.0, 100.0]

    v2_cancel = dict(
        base, bonus_type=cancel_type,
        board_plan_pub_date=date(2024, 3, 1) if carry_board else None,
        bonus_cancel_pub_date=date(2024, 5, 1), bonus_amount_rmb=0.0, source_record_id=103,
    )
    load(db, v2_cancel)
    after_plan = read(conn, date(2024, 3, 10))
    assert after_plan.history_coverage == "recorded_versions"
    pd.testing.assert_frame_equal(before.frame, after_plan.frame, check_exact=True)

    after_cancel = read(conn, date(2024, 5, 10))
    if expect_ambig:
        assert after_cancel.history_coverage == "ambiguous_event_link"
    else:
        assert after_cancel.history_coverage == "recorded_versions"
        active = after_cancel.frame.loc[after_cancel.frame.bonus_cancel_pub_date.isna()]
        cancelled = after_cancel.frame.loc[after_cancel.frame.bonus_cancel_pub_date.notna()]
        assert active.bonus_amount_rmb.tolist() == [100.0]
        assert len(cancelled) == 1
        assert cancelled.bonus_type.tolist() == ["中期分红"]
        assert cancelled.bonus_cancel_pub_date.dt.date.tolist() == [date(2024, 5, 1)]


def test_nere3547_qualify_t4_future_null_shareholders_prefix_invariance(db, conn):
    """Spec-First CE-11b (11-B / T4 · I1): appending future NULL shareholders row preserves dual named board prefix."""
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 1),
        shareholders_plan_pub_date=None, bonus_cancel_pub_date=None,
    )
    v2_comb = dict(
        base, bonus_type="中期分红", implementation_pub_date=date(2024, 4, 1),
        a_ex_dividend_date="2024-04-15", bonus_amount_rmb=50.0, source_record_id=101,
    )
    v3_comb = dict(
        base, bonus_type="年度分红", implementation_pub_date=date(2024, 4, 2),
        a_ex_dividend_date="2024-04-20", bonus_amount_rmb=200.0, source_record_id=102,
    )
    load(db, v2_comb, v3_comb)
    before = read(conn, date(2024, 3, 10))
    assert sorted(before.frame.bonus_amount_rmb.tolist()) == [50.0, 200.0]

    v1_sh = dict(
        base, bonus_type=None, shareholders_plan_pub_date=date(2024, 3, 20),
        implementation_pub_date=None, a_ex_dividend_date=None,
        bonus_amount_rmb=100.0, source_record_id=103,
    )
    load(db, v1_sh)
    after = read(conn, date(2024, 3, 10))
    assert after.history_coverage == before.history_coverage
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)
    assert read(conn, date(2024, 3, 21)).history_coverage == "ambiguous_event_link"


def test_nere3547_cross_day_null_hijack_and_ex_dated_null_impl_protection(db, conn):
    """Spec-First CE-11c (11-C) & CE-11d (11-D): causal hijack detection and ex-dated NULL impl protection."""
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 1),
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    # CE-11c: cross-day NULL slot hijacked by v2_c('中期分红') then contested by v3_c('年度分红').
    v1 = dict(base, bonus_type=None, bonus_amount_rmb=100.0, source_record_id=101)
    v2_c = dict(
        base, bonus_type="中期分红", implementation_pub_date=date(2024, 4, 1),
        a_ex_dividend_date="2024-04-15", bonus_amount_rmb=50.0, source_record_id=102,
    )
    v3_c = dict(
        base, bonus_type="年度分红", implementation_pub_date=date(2024, 4, 2),
        a_ex_dividend_date="2024-04-20", bonus_amount_rmb=200.0, source_record_id=103,
    )
    load(db, v1)
    before_11c = read(conn, date(2024, 3, 10))
    assert before_11c.history_coverage == "recorded_versions"
    assert before_11c.frame.bonus_amount_rmb.tolist() == [100.0]

    load(db, v2_c, v3_c)
    after_0310 = read(conn, date(2024, 3, 10))
    assert after_0310.history_coverage == "recorded_versions"
    pd.testing.assert_frame_equal(before_11c.frame, after_0310.frame, check_exact=True)
    assert read(conn, date(2024, 4, 2)).history_coverage == "recorded_versions"
    assert read(conn, date(2024, 4, 3)).history_coverage == "ambiguous_event_link"

    # CE-11d: undated named cancel must not silently cancel an already implemented ex-dated NULL slot.
    db_11d = db.with_name("ce_11d.duckdb")
    v1_impl = dict(
        base, bonus_type=None, implementation_pub_date=date(2024, 4, 5),
        a_ex_dividend_date="2024-04-20", bonus_amount_rmb=100.0, source_record_id=202,
    )
    v2_can = dict(
        base, bonus_type="中期分红", bonus_cancel_pub_date=date(2024, 5, 1),
        a_ex_dividend_date=None, bonus_amount_rmb=50.0, source_record_id=203,
    )
    load(db_11d, v1, v1_impl)
    with duckdb.connect(str(db_11d), read_only=True) as con_d:
        before_11d = read(con_d, date(2024, 4, 10))
        assert before_11d.history_coverage == "recorded_versions"
        assert before_11d.frame.bonus_amount_rmb.tolist() == [100.0]
    load(db_11d, v2_can)
    with duckdb.connect(str(db_11d), read_only=True) as con_d:
        after_0410 = read(con_d, date(2024, 4, 10))
        assert after_0410.history_coverage == "recorded_versions"
        pd.testing.assert_frame_equal(before_11d.frame, after_0410.frame, check_exact=True)
        after_0510 = read(con_d, date(2024, 5, 10))
        assert after_0510.history_coverage == "ambiguous_event_link"
        active = after_0510.frame.loc[after_0510.frame.bonus_cancel_pub_date.isna()]
        assert active.bonus_amount_rmb.tolist() == [100.0]
        assert active.a_ex_dividend_date.dt.date.tolist() == [date(2024, 4, 20)]

    # Single-event combined NULL shareholders + later named impl stays prefix-invariant with no double-count.
    db_comb = db.with_name("combined_null_to_named_i1.duckdb")
    sh_null = dict(
        base, bonus_type=None, shareholders_plan_pub_date=date(2024, 3, 20),
        bonus_amount_rmb=100.0, source_record_id=301,
    )
    impl_named = dict(
        sh_null, bonus_type="年度分红", implementation_pub_date=date(2024, 4, 1),
        a_ex_dividend_date="2024-04-15", source_record_id=302,
    )
    load(db_comb, sh_null)
    with duckdb.connect(str(db_comb), read_only=True) as con_c:
        pre_c = read(con_c, date(2024, 3, 10))
    load(db_comb, impl_named)
    with duckdb.connect(str(db_comb), read_only=True) as con_c:
        post_c = read(con_c, date(2024, 3, 10))
        pd.testing.assert_frame_equal(pre_c.frame, post_c.frame, check_exact=True)
        at_impl = read(con_c, date(2024, 4, 5))
        assert at_impl.history_coverage == "combined_stage_gap"
        assert at_impl.frame.bonus_amount_rmb.tolist() == [100.0]


@pytest.mark.parametrize("cancel_type", ["年度分红", "现金分红"])
def test_nere3547_ex_dated_cancel_spares_other_open_plan(db, conn, cancel_type):
    """Gate 1 R1 P0 (#10/#11): ex-dated cancel matches implemented closed slot instead of wildcard open plan."""
    from utils.jq_ashare_local.aux_features import _disclosed_dividends, _read_dividend_quality_history

    base = dict(
        EVENT, report_date="2023-12-31",
        board_plan_pub_date=date(2024, 3, 1),
        implementation_pub_date=None, a_ex_dividend_date=None,
    )
    annual = dict(base, bonus_type="年度分红", bonus_amount_rmb=50.0, bonus_ratio_rmb=0.5, source_record_id=101)
    impl = dict(
        annual, bonus_type="年度权益分派", source_record_id=102,
        implementation_pub_date=date(2024, 4, 1), a_ex_dividend_date="2024-04-20",
    )
    load(db, dict(base, bonus_type=None, bonus_amount_rmb=100.0, bonus_ratio_rmb=1.0), annual, impl)
    before = read(conn, date(2024, 4, 25))
    assert sorted(before.frame.bonus_amount_rmb) == [50.0, 100.0]

    load(db, dict(
        impl, bonus_type=cancel_type, bonus_amount_rmb=0.0, bonus_ratio_rmb=0.0,
        bonus_cancel_pub_date=date(2024, 5, 1), source_record_id=103,
    ))
    pd.testing.assert_frame_equal(before.frame, read(conn, date(2024, 4, 25)).frame, check_exact=True)
    result = read(conn, date(2024, 5, 10))
    assert result.history_coverage == "recorded_versions"
    active = result.frame.bonus_cancel_pub_date.isna()
    assert result.frame.loc[active, "bonus_amount_rmb"].tolist() == [100.0]
    assert result.resolved_bonus_types.loc[~active].tolist() == ["年度分红"]

    _create_empty_quality_aux_tables(conn)
    hist = _read_dividend_quality_history(conn, ["S00"], date(2024, 3, 1), date(2024, 5, 15))
    assert _disclosed_dividends(hist["dividends"], pd.Timestamp("2024-04-25")).bonus_amount_rmb.tolist() == [50.0]
    assert _disclosed_dividends(hist["dividends"], pd.Timestamp("2024-05-10")).empty

    # Undated generic cancel on the same board anchor remains ambiguous instead of silently cancelling open NULL plan.
    if cancel_type == "现金分红":
        amb_db = db.with_name("undated_generic_cancel_ambig.duckdb")
        load(
            amb_db,
            dict(base, bonus_type=None, bonus_amount_rmb=100.0),
            annual,
            impl,
            dict(base, bonus_type="现金分红", bonus_amount_rmb=0.0, bonus_cancel_pub_date=date(2024, 5, 1), source_record_id=104),
        )
        with duckdb.connect(str(amb_db), read_only=True) as acon:
            assert read(acon, date(2024, 5, 10)).history_coverage == "ambiguous_event_link"


@pytest.mark.parametrize(
    "trigger_marker",
    ["stages AS (", "FROM dividend_events_history"],
    ids=["reviewer-stages-hook", "snapshot-select-hook"],
)
def test_nere3547_bonus_type_bucketing_uses_one_snapshot_and_active_tx(db, conn, trigger_marker):
    """Gate 1 R3 P0 & Leader ruling: single atomic MVCC snapshot survives concurrent import and active caller tx."""
    base = dict(
        EVENT, report_date="2023-12-31",
        board_plan_pub_date=date(2024, 3, 1),
        implementation_pub_date=None, a_ex_dividend_date=None,
    )
    load(db, dict(base, bonus_type=None, bonus_amount_rmb=100.0, source_record_id=101))

    class Observer:
        appended = False

        def execute(self, sql, *params):
            if trigger_marker in sql and not self.appended:
                self.appended = True
                load(db, dict(base, bonus_type="中期分红", bonus_amount_rmb=50.0, source_record_id=102))
            return conn.execute(sql, *params)

    result = read(Observer(), date(2024, 3, 10))
    assert result.history_coverage == "recorded_versions"
    assert sorted(result.frame.bonus_amount_rmb) in ([100.0], [50.0, 100.0])
    if trigger_marker == "FROM dividend_events_history":
        assert sorted(result.frame.bonus_amount_rmb) == [50.0, 100.0]

    # Active caller transaction compatibility: uncommitted inserts are visible and transaction commits cleanly.
    if trigger_marker == "stages AS (":
        tx_db = db.with_name("active_caller_tx.duckdb")
        load(tx_db, dict(base, bonus_type=None, bonus_amount_rmb=100.0, source_record_id=201))
        with duckdb.connect(str(tx_db)) as tx_conn:
            tx_conn.execute("BEGIN TRANSACTION")
            tx_conn.execute(
                """
                INSERT INTO dividend_events_history (
                    stock_code, report_date, board_plan_pub_date, bonus_type,
                    bonus_amount_rmb, source_record_id, version_key
                ) VALUES
                    ('S00', DATE '2023-12-31', DATE '2024-03-01', '㍻', 30.0, 202, 'tx_vk_1'),
                    ('S00', DATE '2023-12-31', DATE '2024-03-01', '中期分红', 50.0, 203, 'tx_vk_2')
                """
            )
            tx_res = read(tx_conn, date(2024, 3, 10))
            assert tx_res.history_coverage == "recorded_versions"
            assert sorted(tx_res.frame.bonus_amount_rmb.tolist()) == [30.0, 50.0, 100.0]
            assert sorted(v for v in tx_res.resolved_bonus_types.tolist() if v is not None) == ["中期分红", "平成"]
            tx_conn.execute("COMMIT")
            post_commit = read(tx_conn, date(2024, 3, 10))
            assert sorted(post_commit.frame.bonus_amount_rmb.tolist()) == [30.0, 50.0, 100.0]


def test_generic_cancel_links_unique_implemented_annual(tmp_path):
    """CB-6 (Opus B2): undated generic cancel links unique strong-anchor implemented annual dividend."""
    db = tmp_path / "dividend.duckdb"
    board = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 1),
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None, bonus_type="年度分红",
        bonus_amount_rmb=100.0, source_record_id=1,
    )
    implemented = dict(
        board, bonus_type="年度权益分派", implementation_pub_date=date(2024, 4, 1),
        a_ex_dividend_date="2024-04-20", source_record_id=2,
    )
    cancel = dict(
        board, bonus_type="现金分红", bonus_cancel_pub_date=date(2024, 5, 1),
        bonus_amount_rmb=0.0, source_record_id=3,
    )
    load(db, board, implemented, cancel)
    with duckdb.connect(str(db), read_only=True) as conn:
        result = read(conn, date(2024, 5, 10))
    assert result.history_coverage == "recorded_versions"
    assert result.frame.bonus_cancel_pub_date.notna().tolist() == [True]


@pytest.mark.parametrize(
    "anchor_kind,carry_impl_date",
    [
        pytest.param("board", False, id="board-anchor"),
        pytest.param("board", True, id="board-anchor-with-impl-date"),
        pytest.param("shareholders", False, id="shareholders-anchor"),
    ],
)
def test_nere3556_generic_cancel_unique_implemented_i1_and_aux_features(db, conn, anchor_kind, carry_impl_date):
    """CB-6 (I1, I4): undated generic cancel preserves prefixes and removes annual dividend from aux_features."""
    from utils.jq_ashare_local.aux_features import (
        AShareAuxFeatures,
        _disclosed_dividends,
        _read_dividend_quality_history,
    )

    anchor = (
        dict(board_plan_pub_date=date(2024, 3, 1), shareholders_plan_pub_date=None)
        if anchor_kind == "board"
        else dict(board_plan_pub_date=None, shareholders_plan_pub_date=date(2024, 3, 1))
    )
    proposal = dict(
        EVENT, report_date="2023-12-31", **anchor,
        implementation_pub_date=None, bonus_cancel_pub_date=None, a_ex_dividend_date=None,
        bonus_type="年度分红", bonus_amount_rmb=100.0, bonus_ratio_rmb=1.0, source_record_id=1,
    )
    implemented = dict(
        proposal, bonus_type="年度权益分派", implementation_pub_date=date(2024, 4, 1),
        a_ex_dividend_date="2024-04-20", source_record_id=2,
    )
    unrelated_open = dict(
        EVENT, report_date="2023-12-31",
        board_plan_pub_date=date(2024, 3, 10), shareholders_plan_pub_date=None,
        implementation_pub_date=None, bonus_cancel_pub_date=None, a_ex_dividend_date=None,
        bonus_type="中期分红", bonus_amount_rmb=40.0, bonus_ratio_rmb=0.4, source_record_id=9,
    )
    cancel = dict(
        proposal,
        implementation_pub_date=implemented["implementation_pub_date"] if carry_impl_date else None,
        bonus_type="现金分红", bonus_cancel_pub_date=date(2024, 5, 1),
        bonus_amount_rmb=0.0, bonus_ratio_rmb=0.0, source_record_id=3,
    )

    load(db, proposal, unrelated_open)
    pre_plan = read(conn, date(2024, 3, 20))
    load(db, implemented)
    pd.testing.assert_frame_equal(pre_plan.frame, read(conn, date(2024, 3, 20)).frame, check_exact=True)
    pre_impl = read(conn, date(2024, 4, 25))
    assert pre_impl.history_coverage == "recorded_versions"

    load(db, cancel)
    pd.testing.assert_frame_equal(pre_plan.frame, read(conn, date(2024, 3, 20)).frame, check_exact=True)
    pd.testing.assert_frame_equal(pre_impl.frame, read(conn, date(2024, 4, 25)).frame, check_exact=True)

    after_cancel = read(conn, date(2024, 5, 10))
    assert after_cancel.history_coverage == "recorded_versions"
    active = after_cancel.frame.bonus_cancel_pub_date.isna()
    assert after_cancel.frame.loc[active, "bonus_amount_rmb"].tolist() == [40.0]
    assert after_cancel.frame.loc[~active, "bonus_cancel_pub_date"].dt.date.tolist() == [date(2024, 5, 1)]
    assert after_cancel.resolved_bonus_types.loc[~active].tolist() == ["年度分红"]

    _create_empty_quality_aux_tables(conn)
    hist = _read_dividend_quality_history(conn, ["S00"], date(2024, 3, 1), date(2024, 5, 15))
    divs = hist["dividends"]
    assert _disclosed_dividends(divs, pd.Timestamp("2024-04-25")).bonus_amount_rmb.tolist() == [100.0]
    assert _disclosed_dividends(divs, pd.Timestamp("2024-05-10")).empty

    grid = pd.DataFrame({
        "instrument_id": ["S00", "S00"],
        "session_id": ["2024-04-25", "2024-05-10"],
        "timestamp_utc": pd.to_datetime(["2024-04-25", "2024-05-10"], utc=True),
    })
    aux_df = AShareAuxFeatures(conn, None).read_aux_features(grid, features=["dividend_events.bonus_ratio_rmb"])
    assert aux_df.loc[aux_df["session_id"] == "2024-04-25", "dividend_events.bonus_ratio_rmb"].tolist() == [1.0]
    assert aux_df.loc[aux_df["session_id"] == "2024-05-10", "dividend_events.bonus_ratio_rmb"].isna().all()


@pytest.mark.parametrize(
    "control_case",
    [
        "dual_named_closed",
        "closed_plus_competing_open",
        "closed_plus_competing_open_with_impl_date",
        "ce11d_null_closed_named_cancel",
    ],
)
def test_nere3556_ambiguous_and_null_slot_controls(db, conn, control_case):
    """CB-6 controls & Gate 1 R1 P1 (I1): competing same-anchor slots and #11-D NULL slots stay fail-visible."""
    base = dict(
        EVENT, report_date="2023-12-31", board_plan_pub_date=date(2024, 3, 1),
        shareholders_plan_pub_date=None, implementation_pub_date=None,
        bonus_cancel_pub_date=None, a_ex_dividend_date=None,
    )
    if control_case == "dual_named_closed":
        initial = [
            dict(base, bonus_type="年度分红", bonus_amount_rmb=100.0, source_record_id=1),
            dict(base, bonus_type="年度权益分派", implementation_pub_date=date(2024, 4, 1),
                 a_ex_dividend_date="2024-04-20", bonus_amount_rmb=100.0, source_record_id=2),
            dict(base, bonus_type="中期分红", bonus_amount_rmb=50.0, source_record_id=3),
            dict(base, bonus_type="中期分红", implementation_pub_date=date(2024, 4, 2),
                 a_ex_dividend_date="2024-04-25", bonus_amount_rmb=50.0, source_record_id=4),
        ]
        cancel = dict(base, bonus_type="现金分红", bonus_cancel_pub_date=date(2024, 5, 1),
                      bonus_amount_rmb=0.0, source_record_id=5)
        expected_active = [50.0, 100.0]
    elif control_case in ("closed_plus_competing_open", "closed_plus_competing_open_with_impl_date"):
        initial = [
            dict(base, bonus_type="年度分红", bonus_amount_rmb=100.0, source_record_id=1),
            dict(base, bonus_type="年度权益分派", implementation_pub_date=date(2024, 4, 1),
                 a_ex_dividend_date="2024-04-20", bonus_amount_rmb=100.0, source_record_id=2),
            dict(base, bonus_type="中期分红", bonus_amount_rmb=50.0, source_record_id=3),
        ]
        cancel = dict(
            base,
            implementation_pub_date=(
                date(2024, 4, 1) if control_case == "closed_plus_competing_open_with_impl_date" else None
            ),
            bonus_type="现金分红", bonus_cancel_pub_date=date(2024, 5, 1),
            bonus_amount_rmb=0.0, source_record_id=5,
        )
        expected_active = [50.0, 100.0]
    else:
        initial = [
            dict(base, bonus_type=None, bonus_amount_rmb=100.0, source_record_id=1),
            dict(base, bonus_type=None, implementation_pub_date=date(2024, 4, 5),
                 a_ex_dividend_date="2024-04-20", bonus_amount_rmb=100.0, source_record_id=2),
        ]
        cancel = dict(base, bonus_type="年度分红", bonus_cancel_pub_date=date(2024, 5, 1),
                      bonus_amount_rmb=0.0, source_record_id=3)
        expected_active = [100.0]

    load(db, *initial)
    before = read(conn, date(2024, 4, 25))
    assert before.history_coverage == "recorded_versions"

    load(db, cancel)
    after_prefix = read(conn, date(2024, 4, 25))
    assert after_prefix.history_coverage == "recorded_versions"
    pd.testing.assert_frame_equal(before.frame, after_prefix.frame, check_exact=True)

    after_cancel = read(conn, date(2024, 5, 10))
    assert after_cancel.history_coverage == "ambiguous_event_link"
    active = after_cancel.frame.loc[after_cancel.frame.bonus_cancel_pub_date.isna()]
    assert sorted(active.bonus_amount_rmb.tolist()) == expected_active


@pytest.mark.parametrize("field,bad", [
    ("bonus_amount_rmb", "NaN"), ("bonus_ratio_rmb", "inf"), ("transfer_ratio", "-inf"),
    ("implementation_pub_date", "-inf"), ("a_ex_dividend_date", "inf"),
    ("bonus_cancel_pub_date", "infinity"), ("report_date", "-infinity"),
    ("a_registration_date", "+Inf"), ("source_record_id", "NaN"),
])
def test_nonfinite_dividend_batch_preserves_history(db, conn, field, bad):
    load(db, EVENT)
    generation = query(conn, "SELECT generation FROM meta.cache_revision")
    with pytest.raises(ValueError, match="non-finite"):
        load(db, REVISION, dict(EVENT, stock_code="B", **{field: bad}))
    assert query(conn, "SELECT source_record_id, transfer_ratio FROM dividend_events_history") == [(100, None)]
    assert query(conn, "SELECT bonus_amount_rmb, a_registration_date FROM dividend_events") == [(1.0, None)]
    assert query(conn, "SELECT generation FROM meta.cache_revision") == generation


def test_dividend_replay_preserves_announcement_prefix(db, conn):
    paid = dict(EVENT, source_record_id=101, bonus_amount_rmb=1.5)
    cancelled = dict(EVENT, bonus_cancel_pub_date=T2, source_record_id=99, bonus_amount_rmb=0.0)
    load(db, paid)
    assert read(conn, T0).frame.empty
    prefix = {day: read(conn, day).frame for day in (T0 + timedelta(days=1), T1, T2)}
    for batch in [(cancelled,), (cancelled, paid)]:
        load(db, *batch)
        assert query(conn, "SELECT count(*) FROM dividend_events_history") == [(2,)]
        assert query(conn, "SELECT bonus_amount_rmb, bonus_cancel_pub_date FROM dividend_events") == [(0.0, T2)]
        for day, expected in prefix.items():
            assert expected.bonus_amount_rmb.tolist() == [1.5]
            pd.testing.assert_frame_equal(read(conn, day).frame, expected, check_exact=True)
        assert read(conn, T2 + timedelta(days=1)).frame.bonus_amount_rmb.tolist() == [0.0]


@pytest.mark.parametrize(
    ("second_row_overrides", "expected_snapshot", "expected_asof_after_t2"),
    [
        pytest.param(
            {"implementation_pub_date": None, "bonus_cancel_pub_date": T2, "bonus_amount_rmb": 0.0, "source_record_id": 99},
            (0.0, None, T2),
            0.0,
            id="standalone-cancel-t2-after-impl-t0",
        ),
        pytest.param(
            {"implementation_pub_date": T0, "bonus_cancel_pub_date": T2, "bonus_amount_rmb": 0.0, "source_record_id": 50},
            (0.0, T0, T2),
            0.0,
            id="combined-cancel-t2-low-source-id-after-impl-t0",
        ),
        pytest.param(
            {"implementation_pub_date": T2, "bonus_cancel_pub_date": T2, "bonus_amount_rmb": 0.0, "source_record_id": 50},
            (0.0, T2, T2),
            0.0,
            id="same-day-tie-cancel-beats-impl",
        ),
        pytest.param(
            {"board_plan_pub_date": T2, "shareholders_plan_pub_date": T2, "implementation_pub_date": None, "bonus_cancel_pub_date": None, "bonus_amount_rmb": 2.0, "source_record_id": 50},
            (1.5, T2, None),
            1.5,
            id="same-day-tie-impl-beats-shareholders",
        ),
    ],
)
def test_nere3881_dividend_snapshot_latest_clock_and_cancel_reimpl_parity(
    db, conn, second_row_overrides, expected_snapshot, expected_asof_after_t2,
):
    first = dict(EVENT, source_record_id=101, bonus_amount_rmb=1.5)
    if second_row_overrides.get("implementation_pub_date") == T2 or second_row_overrides.get("shareholders_plan_pub_date") == T2:
        first = dict(first, implementation_pub_date=T2)
    load(db, first)
    prefix_before = read(conn, T1).frame
    second = dict(EVENT, **second_row_overrides)
    load(db, second)
    # I1: historical prefix before T2 is unchanged.
    pd.testing.assert_frame_equal(read(conn, T1).frame, prefix_before, check_exact=True)
    snap = query(conn, "SELECT bonus_amount_rmb, implementation_pub_date, bonus_cancel_pub_date FROM dividend_events")
    assert snap == [expected_snapshot]
    assert read(conn, T2 + timedelta(days=1)).frame.bonus_amount_rmb.tolist() == [expected_asof_after_t2]


def test_nere3881_dividend_reimplementation_after_cancel_and_blank_stock_code_trim(db, conn):
    # Cancel at T0 then re-implement at T2 -> snapshot reflects re-implementation at T2.
    cancelled_first = dict(
        EVENT, stock_code="S01", implementation_pub_date=None, bonus_cancel_pub_date=T0,
        bonus_amount_rmb=0.0, source_record_id=100,
    )
    reimpl = dict(
        EVENT, stock_code="S01", implementation_pub_date=T2, bonus_cancel_pub_date=None,
        bonus_amount_rmb=2.5, source_record_id=101,
    )
    # Blank/whitespace stock codes must be rejected; padded stock_code must trim without splitting keys.
    blank_rows = [
        dict(EVENT, stock_code="", source_record_id=201),
        dict(EVENT, stock_code="   ", source_record_id=202),
        dict(EVENT, stock_code="\t \n", source_record_id=203),
        dict(EVENT, stock_code=" S02 ", bonus_amount_rmb=3.0, source_record_id=204),
        dict(EVENT, stock_code="S02", bonus_amount_rmb=3.0, source_record_id=205),
    ]
    load(db, cancelled_first, *blank_rows)
    prefix_s01 = read(conn, T1).frame.query("stock_code == 'S01'").reset_index(drop=True)
    assert prefix_s01.bonus_amount_rmb.tolist() == [0.0]

    load(db, reimpl)
    # I1 prefix invariance for S01 before T2.
    pd.testing.assert_frame_equal(
        read(conn, T1).frame.query("stock_code == 'S01'").reset_index(drop=True),
        prefix_s01,
        check_exact=True,
    )
    assert query(
        conn,
        "SELECT stock_code, bonus_amount_rmb, implementation_pub_date, bonus_cancel_pub_date "
        "FROM dividend_events ORDER BY stock_code",
    ) == [
        ("S01", 2.5, T2, None),
        ("S02", 3.0, T0, None),
    ]
    assert query(conn, "SELECT DISTINCT stock_code FROM dividend_events_history ORDER BY 1") == [("S01",), ("S02",)]
    assert query(conn, "SELECT count(*) FROM dividend_events_history WHERE stock_code = 'S02'") == [(1,)]
    assert query(conn, "SELECT source_record_id FROM dividend_events_history WHERE stock_code = 'S02'") == [(205,)]


def test_nere3881_r1_upgrade_refreshes_untouched_dividend_snapshot(db, conn):
    """Gate 1 R1 P1-1: upgrading legacy DB atomically refreshes untouched snapshots from history."""
    seed_snapshot(conn)
    conn.execute(get_table_ddl("dividend_events_history"))
    conn.execute(
        "INSERT INTO dividend_events_history BY NAME "
        f"SELECT *, 100 AS source_record_id, {loader._VERSION_KEY} AS version_key "
        "FROM dividend_events"
    )
    conn.execute(
        "INSERT INTO dividend_events_history BY NAME "
        f"SELECT *, 99 AS source_record_id, {loader._VERSION_KEY} AS version_key "
        "FROM (SELECT * REPLACE (NULL::DATE AS implementation_pub_date, "
        "?::DATE AS bonus_cancel_pub_date, 0.0 AS bonus_amount_rmb) FROM dividend_events)",
        [T2],
    )
    load(db, dict(EVENT, stock_code="S99"))
    assert query(
        conn,
        "SELECT bonus_amount_rmb, bonus_cancel_pub_date FROM dividend_events WHERE stock_code = 'S00'",
    ) == [(0.0, T2)]
    assert query(conn, "SELECT snapshot_clock_v2 FROM meta.dividend_plan_migration") == [(True,)]
    assert read(conn, T1).frame.query("stock_code == 'S00'").bonus_amount_rmb.tolist() == [1.0]
    assert read(conn, T2 + timedelta(days=1)).frame.query("stock_code == 'S00'").bonus_amount_rmb.tolist() == [0.0]


@pytest.mark.parametrize("path", ["legacy-snapshot", "legacy-history-with-id", "legacy-history-backfill"])
def test_nere3881_r1_replay_padded_code_from_legacy_store(db, conn, path):
    """Gate 1 R1 P1-2: legacy padded stock_code normalizes cleanly across snapshot backfill and history migration."""
    seed_snapshot(conn)
    conn.execute("UPDATE dividend_events SET stock_code = ' S00 '")
    if path != "legacy-snapshot":
        conn.execute(get_table_ddl("dividend_events_history"))
        src_sql = "100::BIGINT" if path == "legacy-history-with-id" else "NULL::BIGINT"
        conn.execute(
            "INSERT INTO dividend_events_history BY NAME "
            f"SELECT *, {src_sql} AS source_record_id, {loader._VERSION_KEY} AS version_key "
            "FROM dividend_events"
        )
        conn.execute("CREATE SCHEMA IF NOT EXISTS meta")
        conn.execute("CREATE TABLE meta.dividend_snapshot_backfill (version_key VARCHAR PRIMARY KEY)")
        if path == "legacy-history-backfill":
            conn.execute("INSERT INTO meta.dividend_snapshot_backfill SELECT version_key FROM dividend_events_history")
        conn.execute(
            "CREATE TABLE meta.dividend_plan_migration AS "
            "SELECT false AS legacy_history_gap, true AS progress_key, true AS event_type_key"
        )
    load(db, dict(EVENT, stock_code=" S00 "))
    assert query(conn, "SELECT stock_code FROM dividend_events") == [("S00",)]
    assert query(conn, "SELECT stock_code, source_record_id FROM dividend_events_history") == [("S00", 100)]
    assert read(conn, T1).frame.stock_code.tolist() == ["S00"]


@pytest.mark.parametrize("with_history", [False, True], ids=["snapshot-only", "with-history"])
def test_nere3881_r1_padded_code_normalization_conflict_rolls_back(db, conn, with_history):
    """Gate 1 R1 P1-2: conflicting payloads colliding after stock_code trim raise ValueError and roll back."""
    seed_snapshot(conn)
    conn.execute("""
        INSERT INTO dividend_events (stock_code, company_name, report_date, a_ex_dividend_date,
                                     bonus_type, implementation_pub_date, bonus_amount_rmb)
        VALUES (' S00 ', 'Example', '2025-12-31', '2026-02-01', 'cash', '2026-01-05', 2)
    """)
    if with_history:
        conn.execute(get_table_ddl("dividend_events_history"))
        conn.execute(
            "INSERT INTO dividend_events_history BY NAME "
            f"SELECT *, 100 AS source_record_id, {loader._VERSION_KEY} AS version_key FROM dividend_events"
        )
    with pytest.raises(ValueError, match="version_key"):
        load(db, dict(EVENT, stock_code="S99"))
    assert sorted(query(conn, "SELECT stock_code, bonus_amount_rmb FROM dividend_events")) == [
        (" S00 ", 2.0), ("S00", 1.0),
    ]


@pytest.mark.parametrize(
    ("low_stage", "high_stage", "high_col"),
    [
        pytest.param(
            {"board_plan_pub_date": T2, "shareholders_plan_pub_date": None, "implementation_pub_date": None, "source_record_id": 101},
            {"board_plan_pub_date": None, "shareholders_plan_pub_date": T2, "implementation_pub_date": None, "source_record_id": 99},
            "shareholders_plan_pub_date",
            id="shareholders-beats-board-despite-lower-source-id",
        ),
        pytest.param(
            {"board_plan_pub_date": None, "shareholders_plan_pub_date": T2, "implementation_pub_date": None, "source_record_id": 101},
            {"board_plan_pub_date": None, "shareholders_plan_pub_date": None, "implementation_pub_date": T2, "source_record_id": 99},
            "implementation_pub_date",
            id="impl-beats-shareholders-despite-lower-source-id",
        ),
    ],
)
def test_nere3881_r1_snapshot_and_pit_agree_on_same_day_stage_priority(db, conn, low_stage, high_stage, high_col):
    """Gate 1 R1 P1-3: snapshot and PIT reader agree on same-day stage priority regardless of source_record_id."""
    row_low = dict(EVENT, **low_stage)
    row_high = dict(EVENT, **high_stage)
    load(db, row_low, row_high)
    assert query(conn, f"SELECT {high_col} FROM dividend_events") == [(T2,)]
    assert read(conn, T2).frame.empty
    visible = read(conn, T2 + timedelta(days=1)).frame
    assert visible[high_col].dt.date.tolist() == [T2]
