from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path
import sys

import duckdb
import pytest


_LOADER_PATH = (
    Path(__file__).resolve().parents[1]
    / "data_pipeline/loaders/portfolio_data_to_duckdb.py"
)
_SPEC = importlib.util.spec_from_file_location("portfolio_data_to_duckdb", _LOADER_PATH)
assert _SPEC and _SPEC.loader
_LOADER = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _LOADER
_SPEC.loader.exec_module(_LOADER)
DATASETS = _LOADER.DATASETS
import_dataset = _LOADER.import_dataset


def _write_csv(directory: Path, filename: str, content: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(content, encoding="utf-8")
    return directory


def test_reference_tables_import_idempotently(tmp_path) -> None:
    samples = {
        "security_master": (
            "security_master.csv",
            "stock_code,display_name,name,start_date,end_date,security_type\n"
            "000001.XSHE,平安银行,PAYH,1991-04-03,2200-01-01,stock\n",
        ),
        "historical_st": (
            "historical_st_2024.csv",
            "stock_code,date,is_st\n000001.XSHE,2024-01-02,false\n",
        ),
        "shareholder_top10": (
            "shareholder_top10_2024.csv",
            "stock_code,pub_date,end_date,report_type,holder_scope,holder_rank,shareholder_name,"
            "shareholder_class_id,share_number,share_ratio\n"
            "000001.XSHE,2024-04-01,2024-03-31,3,total,1,示例股东,9,1000,10.0\n",
        ),
        "dividend_quality_financials": (
            "financial_events_2024.csv",
            "statement_type,source_record_id,stock_code,pub_date,start_date,end_date,report_date,report_type,source_id,net_profit,net_operate_cash_flow,total_liability,total_assets,operating_revenue,total_operating_revenue,operating_profit,total_profit,income_net_profit\n"
            "income,1,000001.XSHE,2024-04-01,2024-01-01,2024-03-31,2024-03-31,0,source-1,100,1,1,1,200,200,20,18,16\n"
            "cashflow,2,000001.XSHE,2024-04-01,2024-01-01,2024-03-31,2024-03-31,0,source-2,1,90,1,1,1,1,1,1,1\n",
        ),
    }
    conn = duckdb.connect(str(tmp_path / "test.duckdb"))
    try:
        for name, (filename, content) in samples.items():
            source = _write_csv(tmp_path / name, filename, content)
            import_dataset(conn, DATASETS[name], source, replace=False)
            import_dataset(conn, DATASETS[name], source, replace=False)

        assert conn.execute("SELECT COUNT(*) FROM security_master").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM historical_st_daily").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM shareholder_top10_events").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM dividend_quality_financial_events").fetchone()[0] == 2
    finally:
        conn.close()


_PLEDGE_HEADER = (
    "stock_code,pub_date,pledgor,pledgee,pledge_item,pledge_nature,pledge_number,"
    "pledge_total_ratio,start_date,end_date,unpledged_date,unpledged_number,is_buy_back\n"
)


@pytest.mark.parametrize("reverse_order", [False, True], ids=["forward", "reverse"])
def test_shares_pledge_same_batch_conflict_raises_and_rolls_back_nere3771(
    tmp_path: Path, reverse_order: bool
) -> None:
    """C1 (P1-5): Same-batch conflicting natural keys raise ValueError regardless of row order."""
    row_a = "000001.XSHE,2024-01-02,HolderA,BankA,item,nature,100.0,0.1,2024-01-02,2025-01-05,,,Y\n"
    row_b = "000001.XSHE,2024-01-02,HolderA,BankA,item,nature,100.0,0.1,2024-01-02,2025-01-08,,,N\n"
    rows = [row_b, row_a] if reverse_order else [row_a, row_b]
    src = _write_csv(tmp_path / "pledge_conflict", "shares_pledge_2024.csv", _PLEDGE_HEADER + "".join(rows))

    conn = duckdb.connect(str(tmp_path / "pledge.duckdb"))
    try:
        with pytest.raises(ValueError, match="shares_pledge.*conflicting"):
            import_dataset(conn, DATASETS["shares_pledge"], src, replace=False)
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if "shares_pledge_events" in tables:
            assert conn.execute("SELECT COUNT(*) FROM shares_pledge_events").fetchone()[0] == 0
    finally:
        conn.close()


def test_shares_pledge_cross_batch_conflict_and_exact_dedup_nere3771(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C1 (P1-5): Cross-batch conflict fails closed; identical duplicates dedup cleanly including staging."""
    from utils.data_store import migrate_table

    row_a = "000001.XSHE,2024-01-02,HolderA,BankA,item,nature,100.0,0.1,2024-01-02,2025-01-05,,,Y\n"
    row_conflict = "000001.XSHE,2024-01-02,HolderA,BankA,item,nature,100.0,0.1,2024-01-02,2025-01-08,,,N\n"
    row_new = "000002.XSHE,2024-01-05,HolderB,BankB,item,nature,200.0,0.2,2024-01-05,2025-01-05,,,N\n"

    dup_src = _write_csv(tmp_path / "dup", "shares_pledge_2024.csv", _PLEDGE_HEADER + row_a + row_a)
    conflict_src = _write_csv(tmp_path / "cross_conflict", "shares_pledge_2024.csv", _PLEDGE_HEADER + row_conflict)

    conn = duckdb.connect(str(tmp_path / "pledge_cross.duckdb"))
    try:
        import_dataset(conn, DATASETS["shares_pledge"], dup_src, replace=False)
        assert conn.execute(
            "SELECT stock_code, end_date, is_buy_back FROM shares_pledge_events"
        ).fetchall() == [("000001.XSHE", dt.date(2025, 1, 5), "Y")]

        # Identical replay is idempotent.
        import_dataset(conn, DATASETS["shares_pledge"], dup_src, replace=False)
        assert conn.execute("SELECT COUNT(*) FROM shares_pledge_events").fetchone()[0] == 1

        # Cross-batch conflict fails closed and preserves existing row.
        with pytest.raises(ValueError, match="shares_pledge.*conflicting"):
            import_dataset(conn, DATASETS["shares_pledge"], conflict_src, replace=False)
        assert conn.execute(
            "SELECT stock_code, end_date, is_buy_back FROM shares_pledge_events"
        ).fetchall() == [("000001.XSHE", dt.date(2025, 1, 5), "Y")]
    finally:
        conn.close()

    # QUANT_INPUT_BATCH_STAGING=1 regression: seeded parent identical repeat succeeds, conflict fails.
    seed_src_db = tmp_path / "seed_src.duckdb"
    parent_db = tmp_path / "parent.duckdb"
    with duckdb.connect(str(seed_src_db)) as sconn:
        import_dataset(sconn, DATASETS["shares_pledge"], dup_src, replace=False)
    parent_ref = migrate_table(seed_src_db, parent_db, "shares_pledge_events", role="input", execute=True)["ref"]

    monkeypatch.setenv("QUANT_INPUT_BATCH_STAGING", "1")
    monkeypatch.setenv(
        "QUANT_INPUT_PARENT_BINDINGS",
        json.dumps({"input_db": str(parent_db), "inputs": {"shares_pledge_events": parent_ref}}),
    )

    ok_stage_src = _write_csv(tmp_path / "stage_ok", "shares_pledge_2024.csv", _PLEDGE_HEADER + row_a + row_new)
    with duckdb.connect(str(tmp_path / "stage_ok.duckdb")) as conn:
        import_dataset(conn, DATASETS["shares_pledge"], ok_stage_src, replace=False)
        assert conn.execute(
            "SELECT stock_code FROM shares_pledge_events ORDER BY stock_code"
        ).fetchall() == [("000001.XSHE",), ("000002.XSHE",)]

    with duckdb.connect(str(tmp_path / "stage_bad.duckdb")) as conn:
        with pytest.raises(ValueError, match="shares_pledge.*conflicting"):
            import_dataset(conn, DATASETS["shares_pledge"], conflict_src, replace=False)


_AUDIT_HEADER = (
    "id,code,pub_date,end_date,report_type,accounting_firm,accountant,opinion_type_id,opinion_type\n"
)


def _seed_price_dates(conn: duckdb.DuckDBPyConnection, dates: list[str]) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS price_data_daily (stock_code VARCHAR, date DATE)")
    for d in dates:
        conn.execute("INSERT INTO price_data_daily VALUES ('000001.XSHE', CAST(? AS DATE))", [d])


def test_audit_opinion_tail_fail_closed_backfill_and_prefix_invariance_nere3771(
    tmp_path: Path,
) -> None:
    """C2 (P1-6, I1/I2): Tail pub_date fails closed; backfill & declarative calendar preserve prefix."""
    csv_all = _AUDIT_HEADER + (
        "1,000001.XSHE,2024-01-03,2023-12-31,0,FirmA,AccA,1,unqualified\n"
        "2,000001.XSHE,2024-01-04,2023-12-31,0,FirmA,AccA,1,unqualified\n"
        "3,000001.XSHE,2024-01-05,2023-12-31,0,FirmA,AccA,2,qualified\n"
    )
    csv_prefix = _AUDIT_HEADER + "1,000001.XSHE,2024-01-03,2023-12-31,0,FirmA,AccA,1,unqualified\n"
    src_all = _write_csv(tmp_path / "audit_all", "audit_opinion_events_2024.csv", csv_all)
    src_prefix = _write_csv(tmp_path / "audit_prefix", "audit_opinion_events_2024.csv", csv_prefix)

    # (1) Only price_data_daily up to 2024-01-04 -> tail rows (01-04, 01-05) fail closed with 0 writes.
    with duckdb.connect(str(tmp_path / "audit_price.duckdb")) as conn:
        _seed_price_dates(conn, ["2024-01-02", "2024-01-03", "2024-01-04"])
        with pytest.raises(ValueError, match=r"2 row\(s\).*2024-01-05.*main\.price_data_daily.*2024-01-04"):
            import_dataset(conn, DATASETS["audit_opinion_events"], src_all, replace=False)
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if "audit_opinion_events" in tables:
            assert conn.execute("SELECT COUNT(*) FROM audit_opinion_events").fetchone()[0] == 0

        # Seed valid prefix row on 2024-01-04 baseline and snapshot prefix (I1).
        import_dataset(conn, DATASETS["audit_opinion_events"], src_prefix, replace=False)
        prefix_before = conn.execute(
            "SELECT source_record_id, pub_date, activation_date, opinion_type "
            "FROM audit_opinion_events WHERE activation_date <= DATE '2024-01-04' ORDER BY 1"
        ).fetchall()
        assert prefix_before == [(1, dt.date(2024, 1, 3), dt.date(2024, 1, 4), "unqualified")]

        # (2) Backfill price_data_daily to 2024-01-08 (skipping holiday 01-05 & weekend 01-06/07) and replay.
        _seed_price_dates(conn, ["2024-01-08"])
        import_dataset(conn, DATASETS["audit_opinion_events"], src_all, replace=False)
        assert conn.execute(
            "SELECT source_record_id, pub_date, activation_date FROM audit_opinion_events ORDER BY 1"
        ).fetchall() == [
            (1, dt.date(2024, 1, 3), dt.date(2024, 1, 4)),
            (2, dt.date(2024, 1, 4), dt.date(2024, 1, 8)),
            (3, dt.date(2024, 1, 5), dt.date(2024, 1, 8)),
        ]
        # (4) I1 prefix invariance: historical rows with activation_date <= 2024-01-04 are unchanged.
        prefix_after = conn.execute(
            "SELECT source_record_id, pub_date, activation_date, opinion_type "
            "FROM audit_opinion_events WHERE activation_date <= DATE '2024-01-04' ORDER BY 1"
        ).fetchall()
        assert prefix_after == prefix_before

    # (3) Declarative ref_trading_calendar takes priority over shorter price_data_daily (skipping closed days).
    with duckdb.connect(str(tmp_path / "audit_ref_cal.duckdb")) as conn:
        _seed_price_dates(conn, ["2024-01-02", "2024-01-03", "2024-01-04"])
        conn.execute(
            "CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)"
        )
        conn.executemany(
            "INSERT INTO main.ref_trading_calendar VALUES ('XSHG', CAST(? AS DATE), ?)",
            [
                ("2024-01-02", True),
                ("2024-01-03", True),
                ("2024-01-04", True),
                ("2024-01-05", False),
                ("2024-01-06", False),
                ("2024-01-07", False),
                ("2024-01-08", True),
            ],
        )
        import_dataset(conn, DATASETS["audit_opinion_events"], src_all, replace=False)
        assert conn.execute(
            "SELECT source_record_id, pub_date, activation_date FROM audit_opinion_events ORDER BY 1"
        ).fetchall() == [
            (1, dt.date(2024, 1, 3), dt.date(2024, 1, 4)),
            (2, dt.date(2024, 1, 4), dt.date(2024, 1, 8)),
            (3, dt.date(2024, 1, 5), dt.date(2024, 1, 8)),
        ]

    # Secondary calendar priority: main.trading_calendar (configured A-share calendar_id, dense dates)
    # beats shorter price_data_daily and ignores non-CN calendar_ids.
    from utils.session_calendar import VERIFIED_XSHG

    with duckdb.connect(str(tmp_path / "audit_cal.duckdb")) as conn:
        _seed_price_dates(conn, ["2024-01-02", "2024-01-03", "2024-01-04"])
        conn.execute("CREATE TABLE main.trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN)")
        conn.executemany(
            "INSERT INTO main.trading_calendar VALUES (?, CAST(? AS DATE), ?)",
            [
                (VERIFIED_XSHG, "2024-01-02", True),
                (VERIFIED_XSHG, "2024-01-03", True),
                (VERIFIED_XSHG, "2024-01-04", True),
                (VERIFIED_XSHG, "2024-01-05", False),
                (VERIFIED_XSHG, "2024-01-06", False),
                (VERIFIED_XSHG, "2024-01-07", False),
                (VERIFIED_XSHG, "2024-01-08", True),
                ("24/7", "2024-01-05", True),
                ("24/7", "2024-01-06", True),
            ],
        )
        import_dataset(conn, DATASETS["audit_opinion_events"], src_all, replace=False)
        assert conn.execute(
            "SELECT source_record_id, activation_date FROM audit_opinion_events ORDER BY 1"
        ).fetchall() == [
            (1, dt.date(2024, 1, 4)),
            (2, dt.date(2024, 1, 8)),
            (3, dt.date(2024, 1, 8)),
        ]


@pytest.mark.parametrize(
    "calendar_mode",
    ["ref_with_other_market", "ref_missing_is_open", "legacy_missing_is_open", "mixed_case_prices"],
)
def test_audit_opinion_uses_cn_equity_open_sessions_nere3771(
    tmp_path: Path, calendar_mode: str
) -> None:
    """R1 P1-1 (I2): Audit opinion activation filters by CN equity calendar_id and requires is_open."""
    src = _write_csv(
        tmp_path,
        "audit_opinion_events_2024.csv",
        _AUDIT_HEADER + "1,000001.XSHE,2024-01-05,2023-12-31,0,Firm,Acc,1,unqualified\n",
    )
    with duckdb.connect() as conn:
        if calendar_mode == "mixed_case_prices":
            conn.execute("CREATE TABLE Price_Data_Daily (DATE DATE)")
            conn.execute("INSERT INTO Price_Data_Daily VALUES ('2024-01-08')")
        else:
            _seed_price_dates(conn, ["2024-01-08"])
        if calendar_mode == "ref_with_other_market":
            conn.execute(
                "CREATE TABLE ref_trading_calendar (calendar_id VARCHAR, "
                "trade_date DATE, is_open BOOLEAN, PRIMARY KEY (calendar_id, trade_date))"
            )
            conn.execute(
                "INSERT INTO ref_trading_calendar VALUES "
                "('XSHG','2024-01-05',true), ('XSHG','2024-01-06',false), "
                "('XSHG','2024-01-07',false), ('XSHG','2024-01-08',true), "
                "('24/7','2024-01-06',true)"
            )
        elif calendar_mode == "ref_missing_is_open":
            conn.execute("CREATE TABLE ref_trading_calendar (trade_date DATE)")
            conn.execute("INSERT INTO ref_trading_calendar VALUES ('2024-01-06'), ('2024-01-08')")
        elif calendar_mode == "legacy_missing_is_open":
            conn.execute("CREATE TABLE trading_calendar (date DATE)")
            conn.execute("INSERT INTO trading_calendar VALUES ('2024-01-06'), ('2024-01-08')")

        import_dataset(conn, DATASETS["audit_opinion_events"], src, replace=False)
        assert conn.execute("SELECT activation_date FROM audit_opinion_events").fetchall() == [
            (dt.date(2024, 1, 8),)
        ]


@pytest.mark.parametrize(
    "calendar_rows",
    [
        [("XSHG", "2024-01-10", True)],
        [("XSHG", "2024-01-05", True), ("XSHG", "2024-01-08", True)],
    ],
    ids=["late_calendar_start", "missing_intermediate_closed_days"],
)
def test_audit_opinion_replay_preserves_prefix_with_incomplete_calendar_nere3771(
    tmp_path: Path, calendar_rows: list[tuple[str, str, bool]]
) -> None:
    """R1 P1-2 (I1/I2): Incomplete/late calendar fails closed on replay and preserves historical prefix."""
    src = _write_csv(
        tmp_path,
        "audit_opinion_events_2024.csv",
        _AUDIT_HEADER + "1,000001.XSHE,2024-01-05,2023-12-31,0,Firm,Acc,1,unqualified\n",
    )
    spec = DATASETS["audit_opinion_events"]
    with duckdb.connect() as conn:
        _seed_price_dates(conn, ["2024-01-08", "2024-01-10"])
        import_dataset(conn, spec, src, replace=False)
        conn.execute(
            "CREATE TABLE ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)"
        )
        conn.executemany(
            "INSERT INTO ref_trading_calendar VALUES (?, CAST(? AS DATE), ?)",
            calendar_rows,
        )
        with pytest.raises(ValueError, match="unresolved activation_date"):
            import_dataset(conn, spec, src, replace=False)
        assert conn.execute(
            "SELECT source_record_id, activation_date FROM audit_opinion_events "
            "WHERE activation_date <= DATE '2024-01-08'"
        ).fetchall() == [(1, dt.date(2024, 1, 8))]


@pytest.mark.parametrize(
    "dataset_name,filename,header,row_a,row_b,value_col,expected_a,expected_b",
    [
        (
            "audit_opinion_events",
            "audit_opinion_events_2024.csv",
            _AUDIT_HEADER,
            "1,000001.XSHE,2024-01-03,2023-12-31,0,FirmA,AccA,1,unqualified\n",
            "1,000001.XSHE,2024-01-03,2023-12-31,0,FirmA,AccA,2,qualified\n",
            "opinion_type",
            "unqualified",
            "qualified",
        ),
        (
            "index_price",
            "index_price_daily.csv",
            "index_code,date,index_name,open,close,high,low,volume,money\n",
            "000300.XSHG,2024-01-02,CSI300,1.0,1.0,1.0,1.0,10.0,10.0\n",
            "000300.XSHG,2024-01-02,CSI300,1.0,2.0,1.0,1.0,10.0,10.0\n",
            "close",
            1.0,
            2.0,
        ),
        (
            "earnings_forecast",
            "earnings_forecast_2024.csv",
            "stock_code,pub_date,report_date,forecast_type,forecast_abstract,forecast_content,profit_min,profit_max,profit_last,change_min,change_max\n",
            "000001.XSHE,2024-01-03,2023-12-31,1,abs,cnt,1.0,2.0,1.0,0.1,0.2\n",
            "000001.XSHE,2024-01-03,2023-12-31,1,abs,cnt,2.0,2.0,1.0,0.1,0.2\n",
            "profit_min",
            1.0,
            2.0,
        ),
        (
            "historical_st",
            "historical_st_2024.csv",
            "stock_code,date,is_st\n",
            "000001.XSHE,2024-01-02,true\n",
            "000001.XSHE,2024-01-02,false\n",
            "is_st",
            True,
            False,
        ),
    ],
    ids=["audit_opinion_events", "index_price", "earnings_forecast", "historical_st"],
)
@pytest.mark.parametrize("reverse_order", [False, True], ids=["forward", "reverse"])
def test_pk_tables_same_batch_conflict_dedup_and_cross_batch_upsert_nere3771(
    tmp_path: Path,
    dataset_name: str,
    filename: str,
    header: str,
    row_a: str,
    row_b: str,
    value_col: str,
    expected_a: object,
    expected_b: object,
    reverse_order: bool,
) -> None:
    """C3 (H1): PK tables reject same-batch conflicts in either order, dedup identical rows, and allow cross-batch upsert."""
    spec = DATASETS[dataset_name]
    conflict_rows = [row_b, row_a] if reverse_order else [row_a, row_b]
    conflict_src = _write_csv(tmp_path / "conflict", filename, header + "".join(conflict_rows))
    dup_src = _write_csv(tmp_path / "dup", filename, header + row_a + row_a)
    update_src = _write_csv(tmp_path / "update", filename, header + row_b)

    with duckdb.connect(str(tmp_path / f"{dataset_name}.duckdb")) as conn:
        if dataset_name == "audit_opinion_events":
            _seed_price_dates(conn, ["2024-01-02", "2024-01-03", "2024-01-04"])

        with pytest.raises(ValueError, match="conflicting"):
            import_dataset(conn, spec, conflict_src, replace=False)
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if spec.table in tables:
            assert conn.execute(f"SELECT COUNT(*) FROM {spec.table}").fetchone()[0] == 0

        # Identical duplicate rows in the same batch deduplicate cleanly to 1 row.
        import_dataset(conn, spec, dup_src, replace=False)
        assert conn.execute(f"SELECT {value_col} FROM {spec.table}").fetchall() == [(expected_a,)]

        # replace=True rollback: same-batch conflict leaves existing row intact.
        with pytest.raises(ValueError, match="conflicting"):
            import_dataset(conn, spec, conflict_src, replace=True)
        assert conn.execute(f"SELECT {value_col} FROM {spec.table}").fetchall() == [(expected_a,)]

        # Cross-batch replace=False updates existing PK cleanly.
        import_dataset(conn, spec, update_src, replace=False)
        assert conn.execute(f"SELECT {value_col} FROM {spec.table}").fetchall() == [(expected_b,)]


@pytest.mark.parametrize("bad_value", ["invalid", "2"], ids=["invalid_str", "invalid_int"])
def test_historical_st_rejects_invalid_boolean_and_accepts_valid_nere3771(
    tmp_path: Path, bad_value: str
) -> None:
    """C4 (H2): historical_st rejects non-empty invalid is_st text; valid booleans and empty values work."""
    bad_src = _write_csv(
        tmp_path / "bad_st",
        "historical_st_2024.csv",
        f"stock_code,date,is_st\n000001.XSHE,2024-01-02,{bad_value}\n",
    )
    ok_src = _write_csv(
        tmp_path / "ok_st",
        "historical_st_2024.csv",
        "stock_code,date,is_st\n"
        "000001.XSHE,2024-01-02,true\n"
        "000002.XSHE,2024-01-02,false\n"
        "000003.XSHE,2024-01-02,\n",
    )

    with duckdb.connect(str(tmp_path / "st.duckdb")) as conn:
        import_dataset(conn, DATASETS["historical_st"], ok_src, replace=False)
        before = conn.execute(
            "SELECT stock_code, is_st FROM historical_st_daily ORDER BY stock_code"
        ).fetchall()
        assert before == [
            ("000001.XSHE", True),
            ("000002.XSHE", False),
            ("000003.XSHE", None),
        ]

        with pytest.raises(ValueError, match="historical_st.*invalid"):
            import_dataset(conn, DATASETS["historical_st"], bad_src, replace=False)
        after = conn.execute(
            "SELECT stock_code, is_st FROM historical_st_daily ORDER BY stock_code"
        ).fetchall()
        assert after == before


@pytest.mark.parametrize("table,day,flag", [
    ("ref_trading_calendar", "TRADE_DATE", "IS_OPEN"),
    ("ref_trading_calendar", "trade_date", "is_open"),
    ("Trading_Calendar", "DaTe", "Is_Open"),
])
def test_audit_calendar_identifier_case_nere3779(
    tmp_path: Path, table: str, day: str, flag: str,
) -> None:
    src = _write_csv(
        tmp_path, "audit_opinion_events_2024.csv",
        _AUDIT_HEADER + "1,A,2024-01-05,2023-12-31,0,Firm,Acc,1,unqualified\n",
    )
    with duckdb.connect() as conn:
        conn.execute(
            f"CREATE TABLE {table} (CALENDAR_ID VARCHAR, {day} DATE, {flag} BOOLEAN, "
            f"PRIMARY KEY (CALENDAR_ID, {day}))"
        )
        conn.execute(
            f"INSERT INTO {table} VALUES "
            "('XSHG','2024-01-05',true), ('XSHG','2024-01-06',false), "
            "('XSHG','2024-01-07',false), ('XSHG','2024-01-08',true), "
            "('24/7','2024-01-06',true)"
        )
        import_dataset(conn, DATASETS["audit_opinion_events"], src, replace=False)
        assert conn.execute("SELECT activation_date FROM audit_opinion_events").fetchall() == [
            (dt.date(2024, 1, 8),)
        ]


def test_audit_conflicting_open_flags_roll_back_nere3779(tmp_path: Path) -> None:
    src = _write_csv(
        tmp_path, "audit_opinion_events_2024.csv",
        _AUDIT_HEADER + "1,A,2024-01-05,2023-12-31,0,Firm,Acc,1,unqualified\n",
    )
    with duckdb.connect() as conn:
        conn.execute("CREATE TABLE ref_trading_calendar (trade_date DATE, is_open BOOLEAN)")
        conn.execute(
            "INSERT INTO ref_trading_calendar VALUES "
            "('2024-01-06',false), ('2024-01-07',false), ('2024-01-08',true)"
        )
        spec = DATASETS["audit_opinion_events"]
        import_dataset(conn, spec, src, replace=False)
        conn.execute("INSERT INTO ref_trading_calendar VALUES ('2024-01-06',true)")
        with pytest.raises(ValueError, match="conflicting.*is_open"):
            import_dataset(conn, spec, src, replace=True)
        assert conn.execute("SELECT activation_date FROM audit_opinion_events").fetchall() == [
            (dt.date(2024, 1, 8),)
        ]


@pytest.mark.parametrize("dataset,filename,header,row", [
    ("security_master", "security_master.csv",
     "stock_code,display_name,name,start_date,end_date,security_type\n",
     "A,Original,Stock,2024-01-02,2200-01-01,stock\n"),
    ("audit_opinion_events", "audit_opinion_events_2024.csv", _AUDIT_HEADER,
     "1,A,2024-01-05,2023-12-31,0,Original,Acc,1,unqualified\n"),
], ids=["security_master", "audit_opinion_events"])
def test_pk_staging_preserves_target_defaults_nere3779(
    tmp_path: Path, dataset: str, filename: str, header: str, row: str,
) -> None:
    spec = DATASETS[dataset]
    with duckdb.connect() as conn:
        if dataset == "audit_opinion_events":
            _seed_price_dates(conn, ["2024-01-08"])
        conn.execute(spec.create_sql.rsplit(")", 1)[0] + ", lineage VARCHAR NOT NULL DEFAULT 'legacy')")
        src = _write_csv(tmp_path, filename, header + row)
        import_dataset(conn, spec, src, replace=False)
        assert conn.execute(f"SELECT lineage FROM {spec.table}").fetchall() == [("legacy",)]
        _write_csv(tmp_path, filename, header + row + row.replace("Original", "Other"))
        with pytest.raises(ValueError, match="conflicting"):
            import_dataset(conn, spec, src, replace=False)
