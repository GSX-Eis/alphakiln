"""Offline ingestion contracts, with synthetic files and disposable databases."""
import ast
import json
from pathlib import Path

import duckdb
import pytest

from data_pipeline.loaders.factor_data_to_duckdb import DuckDBFactorImporter
from data_pipeline.loaders.import_index_constituents_duckdb import DuckDBIndexConstituentsImporter
from data_pipeline.loaders.import_raw_financial_statements_duckdb import import_statement
from data_pipeline.loaders.portfolio_data_to_duckdb import DATASETS, import_dataset
from utils.factor_base import FactorBase


_CLOUD_RUNTIME_FILENAMES = frozenset({"jq_factor_adapter.py", "factor_base.py"})
_LAZY_REMOTE_EXTRACTOR_RELPATHS = frozenset({
    "data_pipeline/extractors/jq_gapfill_tier1.py",
    "data_pipeline/extractors/jq_gapfill_tier2.py",
    "data_pipeline/extractors/jq_gapfill_tier3_corp.py",
    "data_pipeline/extractors/jq_gapfill_tier3_holders.py",
    "data_pipeline/extractors/jq_gapfill_tier4.py",
    "data_pipeline/extractors/jq_gapfill_tier4_macro.py",
    "data_pipeline/extractors/jq_gapfill_factors.py",
})
_CLOUD_JQ_ROOTS = frozenset({"jqdata", "jqfactor"})


def _imported_module_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.ImportFrom):
        return [node.module] if node.module else []
    if isinstance(node, ast.Import):
        return [item.name for item in node.names]
    return []


def _find_non_function_jq_imports(tree: ast.AST) -> list[tuple[int, str]]:
    """Return ``(lineno, module)`` for ``jqdata``/``jqfactor`` imports outside function scopes."""
    hits: list[tuple[int, str]] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        for mod in _imported_module_names(node):
            if mod.split(".")[0] in _CLOUD_JQ_ROOTS:
                hits.append((getattr(node, "lineno", 0), mod))
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return hits


def _assert_online_imports_stay_in_cloud_runtime(root: Path, *, require_all_extractors: bool = True) -> None:
    if require_all_extractors:
        missing = sorted(rel for rel in _LAZY_REMOTE_EXTRACTOR_RELPATHS if not (root / rel).is_file())
        assert not missing, f"Whitelisted remote extractors missing: {missing}"
    for name in ("utils", "data_pipeline", "factor_synthesis"):
        pkg_dir = root / name
        if not pkg_dir.exists():
            continue
        for path in pkg_dir.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if source.isascii() and "jqdata" not in source and "jqfactor" not in source:
                continue
            tree = ast.parse(source, filename=str(path))
            rel = path.relative_to(root).as_posix()
            for node in ast.walk(tree):
                modules = _imported_module_names(node)
                assert not any(m.split(".")[0] == "jqdatasdk" for m in modules), (
                    f"Forbidden jqdatasdk import in {rel}:{getattr(node, 'lineno', 0)}"
                )
                if path.name not in _CLOUD_RUNTIME_FILENAMES and rel not in _LAZY_REMOTE_EXTRACTOR_RELPATHS:
                    assert not any(m.split(".")[0] in _CLOUD_JQ_ROOTS for m in modules), (
                        f"Forbidden cloud import in {rel}:{getattr(node, 'lineno', 0)}: {modules}"
                    )
            if rel in _LAZY_REMOTE_EXTRACTOR_RELPATHS:
                top_hits = _find_non_function_jq_imports(tree)
                assert not top_hits, (
                    f"Remote extractor {rel} must not import jqdata/jqfactor outside function scopes: {top_hits}"
                )


def test_online_imports_stay_in_cloud_runtime(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    _assert_online_imports_stay_in_cloud_runtime(root)
    monkeypatch.setenv("JQ_RUNNING", "1")
    assert FactorBase._is_cloud_environment(None) is True


@pytest.mark.parametrize(
    ("source", "should_fail"),
    [
        ("import jqdata\n", True),
        ("from jqdata import query\n", True),
        ("import jqfactor\n", True),
        ("from jqfactor import get_factor_values\n", True),
        ("try:\n    import jqdata\nexcept ImportError:\n    pass\n", True),
        ("if True:\n    from jqdata.apis import get_trade_days\n", True),
        ("class _E:\n    import jqdata\n", True),
        ("def _f():\n    import jqdata\n", False),
        ("class _E:\n    def _m(self):\n        from jqfactor import get_factor_values\n", False),
        ("async def _af():\n    import jqdata.exceptions\n", False),
    ],
)
def test_remote_extractor_top_level_jq_import_guard(
    tmp_path: Path, source: str, should_fail: bool
) -> None:
    """NERE-3749: whitelisted remote extractors must reject module/class-level jqdata/jqfactor imports."""
    target = tmp_path / "data_pipeline" / "extractors" / "jq_gapfill_tier1.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    if should_fail:
        with pytest.raises(AssertionError, match="outside function scopes"):
            _assert_online_imports_stay_in_cloud_runtime(tmp_path, require_all_extractors=False)
    else:
        _assert_online_imports_stay_in_cloud_runtime(tmp_path, require_all_extractors=False)


def test_remote_extractor_still_forbids_jqdatasdk(tmp_path: Path) -> None:
    """NERE-3749: jqdatasdk remains strictly forbidden even inside functions of whitelisted extractors."""
    target = tmp_path / "data_pipeline" / "extractors" / "jq_gapfill_factors.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("def _f():\n    import jqdatasdk\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="jqdatasdk"):
        _assert_online_imports_stay_in_cloud_runtime(tmp_path, require_all_extractors=False)


def test_index_import_upserts_and_bad_replace_rolls_back(tmp_path):
    source = tmp_path / "index's.csv"
    source.write_text("date,stock_code,index_code\n2027-01-04,DEMO001,INDEX001\n")
    importer = DuckDBIndexConstituentsImporter(str(tmp_path / "index.duckdb"))
    try:
        importer.import_csv(str(source))
        importer.import_csv(str(source))
        assert importer.conn.execute("select count(*) from index_constituents").fetchone()[0] == 1
        before = importer.conn.execute("select * from index_constituents").fetchall()
        source.write_text("wrong_column\ninvalid\n")
        with pytest.raises(duckdb.Error):
            importer.import_csv(str(source), replace=True)
        assert importer.conn.execute("select * from index_constituents").fetchall() == before
    finally:
        importer.close()


def test_factor_import_upserts_and_invalid_file_rolls_back(tmp_path):
    source = tmp_path / "factor's"
    source.mkdir()
    csv = source / "DEMO001.csv"
    csv.write_text("date,signal\n2027-01-04,1.5\n")
    importer = DuckDBFactorImporter(str(tmp_path / "factors.duckdb"))
    try:
        importer.import_csv_files(str(source))
        csv.write_text("date,signal\n2027-01-04,2.5\n")
        importer.import_csv_files(str(source))
        assert importer.conn.execute("select stock_code,signal from factor_data").fetchall() == [("DEMO001", 2.5)]
        before = importer.conn.execute("select * from factor_data").fetchall()
        csv.write_text("wrong_column\ninvalid\n")
        with pytest.raises(ValueError, match="DEMO001.csv missing date"):
            importer.import_csv_files(str(source))
        assert importer.conn.execute("select * from factor_data").fetchall() == before
    finally:
        importer.close()


def test_portfolio_import_upserts_and_replace_is_atomic(tmp_path):
    source = tmp_path / "local's"
    source.mkdir()
    csv = source / "security_master.csv"
    csv.write_text("stock_code,display_name,name,start_date,end_date,security_type\nDEMO001,Demo,Demo,2027-01-04,2099-01-01,stock\n")
    with duckdb.connect() as conn:
        import_dataset(conn, DATASETS["security_master"], source, False)
        import_dataset(conn, DATASETS["security_master"], source, False)
        before = conn.execute("select * from security_master").fetchall()
        assert len(before) == 1
        csv.write_text("wrong_column\ninvalid\n")
        with pytest.raises(duckdb.Error):
            import_dataset(conn, DATASETS["security_master"], source, True)
        assert conn.execute("select * from security_master").fetchall() == before


def test_raw_financial_import_has_no_private_date_window(tmp_path):
    (tmp_path / "income").mkdir()
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"income": {"columns": ["id", "code", "pub_date", "end_date", "revenue"]}}))
    csv = tmp_path / "income/raw_income_statement_2027.csv"
    csv.write_text("id,code,pub_date,end_date,revenue\n1,DEMO001,2010-01-04,2009-12-31,10\n2,DEMO001,2027-01-04,2026-12-31,20\n")
    with duckdb.connect() as conn:
        import_statement(conn, "income", tmp_path, schema)
        import_statement(conn, "income", tmp_path, schema)
        assert conn.execute("select id,revenue from raw_income_statement_events order by id").fetchall() == [(1, 10.0), (2, 20.0)]


def test_factor_column_names_are_quoted(tmp_path):
    import csv
    source = tmp_path / "inputs"
    source.mkdir()
    with (source / "DEMO001.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", 'quoted"signal'])
        writer.writerow(["2027-01-04", "2.5"])
    importer = DuckDBFactorImporter(str(tmp_path / "quoted.duckdb"))
    try:
        importer.import_csv_files(str(source))
        assert importer.conn.execute('SELECT "quoted""signal" FROM factor_data').fetchall() == [(2.5,)]
    finally:
        importer.close()


def test_price_resume_and_failed_batch_preserve_existing_data(tmp_path):
    from data_pipeline.loaders.price_data_to_duckdb import DuckDBPriceImporter
    source = tmp_path / "daily"
    source.mkdir()
    (source / "DEMO001.csv").write_text(
        "date,open,close,high,low,volume,money,paused,high_limit,low_limit,pre_close,factor\n"
        "2027-01-04,10,10,11,9,100,1000,0,11,9,10,1\n"
    )
    importer = DuckDBPriceImporter(str(tmp_path / "prices.duckdb"))
    try:
        importer.connect()
        importer.init_tables()
        assert importer.import_directory("daily", str(source), "price_data_daily")[2] == 1
        assert importer.import_directory("daily", str(source), "price_data_daily")[2] == 0
        before = importer.conn.execute("select * from price_data_daily").fetchall()
        (source / "DEMO002.csv").write_text("date,close\n2027-01-04,wrong\n")
        with pytest.raises(ValueError, match="DEMO002.csv missing"):
            importer.import_directory("daily", str(source), "price_data_daily")
        assert importer.conn.execute("select * from price_data_daily").fetchall() == before
        assert importer.conn.execute("select count(*) from import_progress").fetchone()[0] == 1
    finally:
        importer.close()


@pytest.mark.parametrize("dataset,header,row,field,bad,nullable", [
    ("holder_num", "stock_code,end_date,pub_date,share_holders,a_share_holders,b_share_holders,h_share_holders",
     "A,2024-03-31,,100,0,,", "share_holders", "NaN", "pub_date"),
    ("locked_shares", "stock_code,date,num,rate1,rate2",
     "A,2024-04-01,10,0,", "date", "-inf", "rate2"),
    ("locked_shares", "stock_code,date,num,rate1,rate2",
     "A,2024-04-01,10,0,", "rate2", "inf", "rate2"),
    ("shares_pledge", "stock_code,pub_date,pledgor,pledgee,pledge_item,pledge_nature,pledge_number,"
     "pledge_total_ratio,start_date,end_date,unpledged_date,unpledged_number,is_buy_back",
     "A,2024-04-01,H,B,i,n,100,0.1,2024-04-01,2025-01-08,,,N", "pledge_total_ratio", "-Inf", "unpledged_date"),
    ("shareholder_top10", "stock_code,pub_date,end_date,report_type,holder_scope,holder_rank,shareholder_name,"
     "shareholder_class_id,share_number,share_ratio",
     "A,2024-04-01,2024-03-31,3,total,1,Demo,9,1000,", "share_number", "Inf", "share_ratio"),
], ids=["holder", "trade-date", "sparse-rate", "pledge", "top10"])
def test_nonfinite_portfolio_replace_is_atomic(tmp_path, dataset, header, row, field, bad, nullable):
    spec = DATASETS[dataset]
    csv = tmp_path / spec.csv_glob.replace("*", "2024")
    csv.write_text(f"{header}\n{row}\n")
    with duckdb.connect() as conn:
        import_dataset(conn, spec, tmp_path, False)
        generation = conn.execute("SELECT generation FROM meta.cache_revision").fetchone()
        invalid = row.split(",")
        invalid[0] = "C"
        invalid[header.split(",").index(field)] = bad
        csv.write_text(f"{header}\nB{row[1:]}\n{','.join(invalid)}\n")
        with pytest.raises(ValueError, match="non-finite"):
            import_dataset(conn, spec, tmp_path, True)
        assert conn.execute(f"SELECT stock_code, {nullable} FROM {spec.table}").fetchall() == [("A", None)]
        assert conn.execute("SELECT generation FROM meta.cache_revision").fetchone() == generation


@pytest.mark.parametrize("unused", ["unused", "lineage"])
def test_locked_shares_ignores_unused_csv_column(tmp_path, unused):
    csv = tmp_path / "locked_shares_2024.csv"
    csv.write_text(f"stock_code,date,num,rate1,rate2,{unused}\n"
                   + "A,2024-01-08,10,0,,1\n" * 25000
                   + "B,2024-01-08,10,0,,note\n")
    with duckdb.connect() as conn:
        if unused == "lineage":
            conn.execute(DATASETS["locked_shares"].create_sql)
            conn.execute("ALTER TABLE locked_shares_events ADD COLUMN lineage BIGINT DEFAULT 7")
        import_dataset(conn, DATASETS["locked_shares"], tmp_path, False)
        assert conn.execute(
            "SELECT stock_code, rate2 FROM locked_shares_events ORDER BY 1"
        ).fetchall() == [("A", None), ("B", None)]
