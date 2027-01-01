"""Unit and Spec-First corpus tests for ``tools/factor_audit/`` (NERE-3304)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from slots.cn_equity_bars.native_schema import (
    CORE_TABLES,
    EOD_SNAPSHOT_FIELDS,
    OPEN_VISIBLE_FIELDS,
    TIER1_TABLES,
)
from tools.factor_audit import (
    ANALYZER_VERSION,
    CAPABILITY_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    load_capability,
    scan_directory,
    scan_file,
)
from tools.factor_audit.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "examples" / "cn_equity_bars"
DATASETS_YAML = ROOT / "config" / "markets" / "cn_equity_bars_v1" / "slots" / "datasets.yaml"


# ---------------------------------------------------------------------------
# Capability manifest alignment & isolation guards
# ---------------------------------------------------------------------------
def test_capability_manifest_aligns_with_cn_equity_bars_schema_and_datasets() -> None:
    cap = load_capability()
    assert cap.schema_version == CAPABILITY_SCHEMA_VERSION
    assert cap.provider == "cn_equity_bars"
    assert len(cap.capability_hash) == 64

    expected_main = {f"main.{t}" for t in (*CORE_TABLES, *TIER1_TABLES)}
    assert expected_main.issubset(set(cap.tables))
    assert "delist_date" in cap.tables["main.ref_security_master"]
    assert "delist_date" not in cap.pool_fields
    assert ((OPEN_VISIBLE_FIELDS | EOD_SNAPSHOT_FIELDS) - {"delist_date"}).issubset(cap.pool_fields)

    ds_raw = yaml.safe_load(DATASETS_YAML.read_text(encoding="utf-8"))
    for prefix in ds_raw["prefix_rules"]:
        assert prefix.rstrip(".") in cap.reserved_namespaces
    for name, spec in ds_raw["datasets"].items():
        if spec.get("aux_read"):
            assert spec["table"] in cap.aux_datasets
            assert f"main.{spec['table']}" in cap.tables


def test_capability_hash_is_deterministic_and_sensitive_to_changes(tmp_path: Path) -> None:
    cap1 = load_capability()
    cap2 = load_capability()
    assert cap1.capability_hash == cap2.capability_hash

    raw = yaml.safe_load((ROOT / "tools" / "factor_audit" / "native_capability.yaml").read_text(encoding="utf-8"))
    raw["tables"]["flow.equity_money_flow_1d"] = ["instrument_id", "trade_date", "net_amount_main"]
    custom_yaml = tmp_path / "custom_cap.yaml"
    custom_yaml.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    cap_ext = load_capability(custom_yaml)
    assert cap_ext.capability_hash != cap1.capability_hash
    assert cap_ext.has_field("flow.equity_money_flow_1d", "net_amount_main")


def test_engine_packages_never_import_factor_audit() -> None:
    """NERE-3304 isolation redline: core engine packages must not reverse-import tools.factor_audit."""
    engine_dirs = (
        ROOT / "tools" / "agent_harness",
        ROOT / "utils",
        ROOT / "slots",
        ROOT / "factor_synthesis",
        ROOT / "backtest_and_analysis",
    )
    violations: list[str] = []
    for base in engine_dirs:
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if "factor_audit" not in text:
                continue
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if "factor_audit" in a.name:
                            violations.append(f"{path.relative_to(ROOT)}:{node.lineno}:{a.name}")
                elif isinstance(node, ast.ImportFrom) and node.module and "factor_audit" in node.module:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.module}")
    assert violations == []


# ---------------------------------------------------------------------------
# Spec-First #1: 3 public synthetic example factors -> all native
# ---------------------------------------------------------------------------
def test_spec1_examples_cn_equity_bars_all_native() -> None:
    manifest = scan_directory(EXAMPLES_DIR, profile_hash="abc123")
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["analyzer_version"] == ANALYZER_VERSION
    assert manifest["provider"] == "cn_equity_bars"
    assert manifest["profile_hash"] == "abc123"
    assert manifest["summary"] == {"total": 3, "native": 3, "blocked": 0, "skipped": 1}

    by_id = {f["factor_id"]: f for f in manifest["factors"]}
    assert set(by_id) == {"daily_momentum", "intraday_5m_to_daily", "valuation_fundamental_ttm"}
    for rec in by_id.values():
        assert rec["verdict"] == "native"
        assert rec["reason"] == ""
        assert rec["missing_tables"] == []
        assert rec["missing_fields"] == {}
        assert rec["evidence"] == []
        assert rec["capability_hash"] == manifest["capability_hash"]
        assert len(rec["source_sha256"]) == 64


# ---------------------------------------------------------------------------
# Spec-First #2, #3, #4 + pool_dependency + missing_impl + legacy + syntax
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("case_id", "source", "expected_prefix", "expected_tables", "expected_fields"),
    [
        (
            "spec2_missing_flow_table_aux",
            """
from utils.factor_base import FactorBase

class MoneyFlowFactor(FactorBase):
    DATA_FREQUENCY = '1d'
    OUTPUT_FREQUENCY = '1d'
    AUX_FEATURES = ('flow.equity_money_flow_1d.net_amount_main',)

    def calculate_factor(self, data):
        return data['flow.equity_money_flow_1d.net_amount_main']
""",
            "[missing_data]",
            ["flow.equity_money_flow_1d"],
            {},
        ),
        (
            "spec2_missing_legacy_sql_and_fetch",
            """
from utils.factor_base import FactorBase

class LegacySqlFactor(FactorBase):
    def calculate_factor(self, data):
        _ = self._fetch_raw_data(['close'], table_name='price_data_daily')
        return self.db_connection.execute('SELECT alpha FROM factor_data').fetchdf()
""",
            "[missing_data]",
            ["main.factor_data", "main.price_data_daily"],
            {},
        ),
        (
            "spec3_missing_column_on_existing_table_aux",
            """
from utils.factor_base import FactorBase

class BadValuationColumnFactor(FactorBase):
    DATA_FREQUENCY = '1d'
    OUTPUT_FREQUENCY = '1d'
    AUX_FEATURES = ('equity_valuation_1d.nonexistent_metric',)

    def calculate_factor(self, data):
        return data['equity_valuation_1d.nonexistent_metric']
""",
            "[missing_data]",
            [],
            {"main.equity_valuation_1d": ["nonexistent_metric"]},
        ),
        (
            "spec3_missing_column_in_static_sql_where",
            """
from utils.factor_base import FactorBase

class BadSqlColumnFactor(FactorBase):
    def calculate_factor(self, data):
        sql = "SELECT market_cap FROM main.equity_valuation_1d WHERE imaginary_flag > 0"
        return self.db_connection.execute(sql).fetchdf()
""",
            "[missing_data]",
            [],
            {"main.equity_valuation_1d": ["imaginary_flag"]},
        ),
        (
            "spec4_dynamic_fstring_sql",
            """
from utils.factor_base import FactorBase

class DynamicSqlFactor(FactorBase):
    def calculate_factor(self, data):
        col = 'close'
        tbl = 'main.market_bars_1d'
        q = f"SELECT {col} FROM {tbl}"
        return self.db_connection.execute(q).fetchdf()
""",
            "[dynamic_unresolved]",
            [],
            {},
        ),
        (
            "spec4_dynamic_concat_table_name",
            """
from utils.factor_base import FactorBase

class DynamicTableFactor(FactorBase):
    def calculate_factor(self, data):
        suffix = '1d'
        return self._fetch_raw_data(['close'], table_name='market_bars_' + suffix)
""",
            "[dynamic_unresolved]",
            [],
            {},
        ),
        (
            "pool_dependency_unsupported_filter_field",
            """
from utils.dynamic_stock_pool import StockFilter
from utils.factor_base import FactorBase

class BadPoolFactor(FactorBase):
    DATA_FREQUENCY = '1d'
    OUTPUT_FREQUENCY = '1d'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, stock_filters=[StockFilter('analyst_rating', '>', 3)], **kwargs)

    def calculate_factor(self, data):
        return data
""",
            "[pool_dependency]",
            [],
            {"universe": ["analyst_rating"]},
        ),
        (
            "missing_impl_bar_output_frequency",
            """
from utils.factor_base import FactorBase

class IntradayBarOutputFactor(FactorBase):
    DATA_FREQUENCY = '5min'
    OUTPUT_FREQUENCY = '5min'

    def calculate_factor(self, data):
        return data
""",
            "[missing_impl]",
            [],
            {},
        ),
        (
            "syntax_error_fail_closed",
            "class BrokenFactor(FactorBase):\n    def calculate_factor(self, data\n        return data\n",
            "[dynamic_unresolved]",
            [],
            {},
        ),
    ],
)
def test_frozen_corpus_blocked_verdicts(
    tmp_path: Path,
    case_id: str,
    source: str,
    expected_prefix: str,
    expected_tables: list[str],
    expected_fields: dict[str, list[str]],
) -> None:
    target = tmp_path / f"{case_id}.py"
    target.write_text(source, encoding="utf-8")

    rec, skip_reason = scan_file(target, root_dir=tmp_path)
    assert skip_reason is None
    assert rec is not None
    assert rec["verdict"] == "blocked"
    assert rec["reason"].startswith(expected_prefix), rec["reason"]
    assert "\n" not in rec["reason"] and "\r" not in rec["reason"]
    assert len(rec["reason"]) <= 200
    assert rec["missing_tables"] == expected_tables
    assert rec["missing_fields"] == expected_fields
    assert rec["evidence"] and all(e["path"] == f"{case_id}.py" and e["line"] >= 1 for e in rec["evidence"])


def test_spec4_dynamic_sql_reports_exact_line_number(tmp_path: Path) -> None:
    target = tmp_path / "dyn_line.py"
    target.write_text(
        "from utils.factor_base import FactorBase\n"
        "\n"
        "class DynFactor(FactorBase):\n"
        "    def calculate_factor(self, data):\n"
        "        q = f'SELECT {col} FROM {tbl}'\n"
        "        return self.db_connection.execute(q).fetchdf()\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(target, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    lines = {e["line"] for e in rec["evidence"]}
    assert 5 in lines and 6 in lines


# ---------------------------------------------------------------------------
# Spec-First #5: Zero code execution guarantee & non-factor handling
# ---------------------------------------------------------------------------
def test_spec5_never_executes_scanned_code_and_skips_non_factors(tmp_path: Path) -> None:
    bomb_factor = tmp_path / "bomb_factor.py"
    bomb_factor.write_text(
        "raise RuntimeError('must_not_execute')\n"
        "\n"
        "from utils.factor_base import FactorBase\n"
        "class SafeStaticFactor(FactorBase):\n"
        "    DATA_FREQUENCY = '1d'\n"
        "    OUTPUT_FREQUENCY = '1d'\n"
        "    def calculate_factor(self, data):\n"
        "        return data\n",
        encoding="utf-8",
    )
    non_factor_bomb = tmp_path / "helper_bomb.py"
    non_factor_bomb.write_text("raise RuntimeError('must_not_execute_helper')\nX = 1\n", encoding="utf-8")

    manifest = scan_directory(tmp_path)
    assert manifest["summary"] == {"total": 1, "native": 1, "blocked": 0, "skipped": 1}
    assert manifest["factors"][0]["factor_id"] == "bomb_factor"
    assert manifest["factors"][0]["verdict"] == "native"
    assert manifest["skipped_files"] == [{"path": "helper_bomb.py", "reason": "no_factor_class"}]


# ---------------------------------------------------------------------------
# Spec-First #6: Byte-level determinism & CLI invocation
# ---------------------------------------------------------------------------
def test_spec6_cli_determinism_and_custom_capability(tmp_path: Path) -> None:
    out1 = tmp_path / "m1.json"
    out2 = tmp_path / "m2.json"
    assert cli_main(["scan", "--input-dir", str(EXAMPLES_DIR), "--output", str(out1)]) == 0
    assert cli_main(["scan", "--input-dir", str(EXAMPLES_DIR), "--output", str(out2)]) == 0

    raw1, raw2 = out1.read_bytes(), out2.read_bytes()
    assert raw1 == raw2
    payload = json.loads(raw1.decode("utf-8"))
    assert payload["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert payload["summary"]["native"] == 3

    # Verify ``python -m tools.factor_audit scan ...`` subprocess entrypoint works cleanly.
    out3 = tmp_path / "m3.json"
    proc = subprocess.run(
        [sys.executable, "-m", "tools.factor_audit", "scan", "--input-dir", str(EXAMPLES_DIR), "--output", str(out3)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out3.read_bytes() == raw1

    # Custom capability unblocking flow.equity_money_flow_1d switches verdict from blocked -> native.
    fdir = tmp_path / "factors"
    fdir.mkdir()
    (fdir / "mf.py").write_text(
        "from utils.factor_base import FactorBase\n"
        "class MF(FactorBase):\n"
        "    AUX_FEATURES = ('flow.equity_money_flow_1d.net_amount_main',)\n"
        "    def calculate_factor(self, data):\n"
        "        return data\n",
        encoding="utf-8",
    )
    cap_raw = yaml.safe_load((ROOT / "tools" / "factor_audit" / "native_capability.yaml").read_text(encoding="utf-8"))
    cap_raw["tables"]["flow.equity_money_flow_1d"] = ["instrument_id", "trade_date", "net_amount_main"]
    cap_raw["aux_datasets"].append("flow.equity_money_flow_1d")
    cap_file = tmp_path / "cap_ext.yaml"
    cap_file.write_text(yaml.safe_dump(cap_raw, sort_keys=False), encoding="utf-8")

    out_ext = tmp_path / "m_ext.json"
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(out_ext), "--capability", str(cap_file)]) == 0
    ext_manifest = json.loads(out_ext.read_text(encoding="utf-8"))
    assert ext_manifest["factors"][0]["verdict"] == "native"
    assert ext_manifest["capability_hash"] != payload["capability_hash"]

    assert cli_main(["scan", "--input-dir", str(tmp_path / "missing_dir"), "--output", str(tmp_path / "err.json")]) == 2


def test_sql_cte_join_and_init_passthrough_edge_cases(tmp_path: Path) -> None:
    valid_cte = tmp_path / "valid_cte.py"
    valid_cte.write_text(
        "from utils.factor_base import FactorBase\n"
        "class ValidCteFactor(FactorBase):\n"
        "    DATA_FREQUENCY = '1d'\n"
        "    OUTPUT_FREQUENCY = '1d'\n"
        "    def __init__(self, *args, data_frequency='1d', **kwargs):\n"
        "        super().__init__(*args, data_frequency=data_frequency, **kwargs)\n"
        "    def calculate_factor(self, data):\n"
        "        sql = 'WITH base AS (SELECT instrument_id, close AS c FROM main.market_bars_1d) SELECT c FROM base'\n"
        "        return self.db_connection.execute(sql).fetchdf()\n",
        encoding="utf-8",
    )
    rec_ok, _ = scan_file(valid_cte, root_dir=tmp_path)
    assert rec_ok is not None and rec_ok["verdict"] == "native"

    bad_join = tmp_path / "bad_join.py"
    bad_join.write_text(
        "from utils.factor_base import FactorBase\n"
        "class BadJoinFactor(FactorBase):\n"
        "    def calculate_factor(self, data):\n"
        "        sql = 'SELECT b.close, v.ghost_metric FROM main.market_bars_1d b JOIN main.equity_valuation_1d v ON b.instrument_id = v.instrument_id'\n"
        "        return self.db_connection.execute(sql).fetchdf()\n",
        encoding="utf-8",
    )
    rec_join, _ = scan_file(bad_join, root_dir=tmp_path)
    assert rec_join is not None and rec_join["verdict"] == "blocked"
    assert rec_join["reason"].startswith("[missing_data]")
    assert rec_join["missing_fields"] == {"main.equity_valuation_1d": ["ghost_metric"]}

    dyn_sub = tmp_path / "dyn_sub.py"
    dyn_sub.write_text(
        "from utils.factor_base import FactorBase\n"
        "class DynSubFactor(FactorBase):\n"
        "    def calculate_factor(self, data):\n"
        "        fld = 'market_cap'\n"
        "        return data[f'equity_valuation_1d.{fld}']\n",
        encoding="utf-8",
    )
    rec_dyn, _ = scan_file(dyn_sub, root_dir=tmp_path)
    assert rec_dyn is not None and rec_dyn["verdict"] == "blocked"
    assert rec_dyn["reason"].startswith("[dynamic_unresolved]")

    arith_ok = tmp_path / "arith_ok.py"
    arith_ok.write_text(
        "from utils.factor_base import FactorBase\n"
        "class ArithMaskFactor(FactorBase):\n"
        "    DATA_FREQUENCY = '1d'\n"
        "    OUTPUT_FREQUENCY = '1d'\n"
        "    def calculate_factor(self, data):\n"
        "        mask = (data['close'] > 0) + (data['volume'] > 0)\n"
        "        return data[mask]\n",
        encoding="utf-8",
    )
    rec_arith, _ = scan_file(arith_ok, root_dir=tmp_path)
    assert rec_arith is not None and rec_arith["verdict"] == "native"


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 regressions (Reviewer minimal snippets folded verbatim)
# ---------------------------------------------------------------------------
def test_factor_audit_imports_on_supported_python() -> None:
    """R1 P0-1: CLI imports cleanly and has zero Python 3.11-incompatible f-string constructs."""
    for py_path in sorted((ROOT / "tools" / "factor_audit").glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path), feature_version=(3, 11))
        for node in ast.walk(tree):
            if isinstance(node, ast.FormattedValue):
                seg = ast.get_source_segment(src, node.value) or ""
                assert "\\" not in seg, f"Python 3.11 forbids backslash in f-string expr: {py_path}:{node.lineno}: {seg}"
                assert not any(isinstance(sub, ast.JoinedStr) for sub in ast.walk(node.value)), (
                    f"Avoid nested f-string for Python 3.11 compat: {py_path}:{node.lineno}: {seg}"
                )
    result = subprocess.run(
        [sys.executable, "-m", "tools.factor_audit", "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("body", "line"), [
    (
        "q = 'SELECT close FROM main.market_bars_1d'\n"
        "        q = data.attrs['sql']\n"
        "        return self.db_connection.execute(q).fetchdf()",
        5,
    ),
    ("return data[self.metric]", 3),
    ("return data.get(f'equity_valuation_1d.{self.metric}')", 3),
])
def test_unresolved_dependency_blocks(tmp_path: Path, body: str, line: int) -> None:
    """R1 P0-2: unresolved SQL rebinding and dynamic data[]/data.get() fail closed with line evidence."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n"
        "    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p)
    assert rec is not None and rec["verdict"] == "blocked"
    assert rec["reason"].startswith("[dynamic_unresolved]")
    assert any(e["path"] == p.name and e["line"] == line for e in rec["evidence"])


def test_invalid_pit_binding_does_not_abort_manifest(tmp_path: Path) -> None:
    """R1 P0-3: malformed PIT_FINANCIAL_TABLES name binding fails closed without crashing scan_directory."""
    (tmp_path / "bad.py").write_text(
        "TABLES = ['fundamental_income_events']\n"
        "class Sample(FactorBase):\n    PIT_FINANCIAL_TABLES = TABLES\n",
        encoding="utf-8",
    )
    (record,) = scan_directory(tmp_path)["factors"]
    assert record["verdict"] == "blocked"
    assert record["reason"].startswith("[dynamic_unresolved]")
    assert record["evidence"][0]["line"] == 3


@pytest.mark.parametrize(("sql", "prefix", "table", "fields"), [
    (
        "SELECT close FROM main.market_bars_1d JOIN flow.equity_money_flow_1d"
        " USING (instrument_id)",
        "[missing_data]",
        ["flow.equity_money_flow_1d"],
        {},
    ),
    (
        'SELECT v."ghost_metric" FROM main.equity_valuation_1d v',
        "[missing_data]",
        [],
        {"main.equity_valuation_1d": ["ghost_metric"]},
    ),
    (
        "SELECT ghost_metric FROM main.market_bars_1d b JOIN main.equity_valuation_1d v"
        " USING (instrument_id)",
        "[dynamic_unresolved]",
        [],
        {},
    ),
    ("SELECT close px FROM main.market_bars_1d", "", [], {}),
    ("SELECT a.close, b.x FROM market_bars_1d a, secret_missing_table b",
     "[missing_data]", ["main.secret_missing_table"], {}),
    ("SELECT close FROM market_bars_1d, secret_missing_table",
     "[missing_data]", ["main.secret_missing_table"], {}),
    ("SELECT close FROM market_bars_1d, other.secret_missing_table",
     "[missing_data]", ["other.secret_missing_table"], {}),
    ("SELECT (SELECT close FROM market_bars_1d LIMIT 1) AS ref_c, fake_outer_col FROM equity_valuation_1d",
     "[missing_data]", [], {"main.equity_valuation_1d": ["fake_outer_col"]}),
    ("SELECT (SELECT bad FROM secret_missing_table LIMIT 1), pe_ratio FROM equity_valuation_1d",
     "[missing_data]", ["main.secret_missing_table"], {}),
    ("SELECT (SELECT bad FROM market_bars_1d LIMIT 1), pe_ratio FROM equity_valuation_1d",
     "[missing_data]", [], {"main.market_bars_1d": ["bad"]}),
    ("SELECT coalesce((SELECT close FROM market_bars_1d LIMIT 1), 0), fake_outer_col FROM equity_valuation_1d",
     "[missing_data]", [], {"main.equity_valuation_1d": ["fake_outer_col"]}),
    ("SELECT (SELECT close FROM market_bars_1d", "[dynamic_unresolved]", [], {}),
    ("SELECT a.close, b.pe_ratio FROM market_bars_1d a, equity_valuation_1d b WHERE a.instrument_id = b.instrument_id",
     "", [], {}),
    ("WITH c1 AS (SELECT close FROM market_bars_1d), c2 AS (SELECT close FROM c1) SELECT close FROM c2",
     "", [], {}),
    ("SELECT (SELECT close FROM market_bars_1d LIMIT 1) AS ref_c, pe_ratio FROM equity_valuation_1d",
     "", [], {}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT close FROM cte LIMIT 1) AS ref_c, pe_ratio FROM equity_valuation_1d",
     "", [], {}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT cte.bad FROM cte LIMIT 1) AS ref_c, pe_ratio FROM equity_valuation_1d",
     "[missing_data]", [], {"main.market_bars_1d": ["bad"]}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT volume FROM cte LIMIT 1) AS ref_c, pe_ratio FROM equity_valuation_1d",
     "[missing_data]", [], {"cte": ["volume"]}),
    ("WITH cte AS (SELECT b.close AS px FROM market_bars_1d b) "
     "SELECT (SELECT c.px FROM cte c LIMIT 1), pe_ratio FROM equity_valuation_1d",
     "", [], {}),
    ("WITH cte AS (SELECT close AS px FROM market_bars_1d) "
     "SELECT (SELECT c.close FROM cte c LIMIT 1), pe_ratio FROM equity_valuation_1d",
     "[missing_data]", [], {"cte": ["close"]}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT close FROM secret_missing_table LIMIT 1) AS ref_c, pe_ratio FROM equity_valuation_1d",
     "[missing_data]", ["main.secret_missing_table"], {}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT bad FROM market_bars_1d LIMIT 1), pe_ratio FROM equity_valuation_1d",
     "[missing_data]", [], {"main.market_bars_1d": ["bad"]}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT close FROM cte LIMIT 1), v.fake_outer_col FROM equity_valuation_1d v",
     "[missing_data]", [], {"main.equity_valuation_1d": ["fake_outer_col"]}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT bad FROM cte LIMIT 1), pe_ratio FROM equity_valuation_1d",
     "[missing_data]", [], {"main.market_bars_1d": ["bad"]}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT close FROM cte LIMIT 1), fake_outer_col FROM equity_valuation_1d",
     "[missing_data]", [], {"main.equity_valuation_1d": ["fake_outer_col"]}),
    ("WITH cte AS (SELECT close FROM market_bars_1d) "
     "SELECT (SELECT close FROM main.cte LIMIT 1), pe_ratio FROM equity_valuation_1d",
     "[missing_data]", ["main.cte"], {}),
])
def test_sql_dependencies(tmp_path: Path, sql: str, prefix: str, table: list[str], fields: dict[str, list[str]]) -> None:
    """R1 P1-1: SQL JOIN table, quoted qualified col, ambiguous multi-table bare col, and implicit alias."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        return self.db_connection.execute({sql!r}).fetchdf()\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if prefix else "native")
    assert rec["reason"].startswith(prefix) if prefix else rec["reason"] == ""
    assert rec["missing_tables"] == table
    assert rec["missing_fields"] == fields


@pytest.mark.parametrize("body", [
    "return build_native_daily_wide_panel(self, data, fields=['ghost_metric'])",
    "return data['ghost_metric']",
    "frame = data\n        return frame['equity_valuation_1d.ghost_metric']",
])
def test_missing_native_panel_fields(tmp_path: Path, body: str) -> None:
    """R1 P1-2: fields= kwarg, bare input bar columns, and simple frame=data aliases are checked."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p)
    assert rec is not None and rec["verdict"] == "blocked"
    assert rec["reason"].startswith("[missing_data]")
    assert any("ghost_metric" in fields for fields in rec["missing_fields"].values())


def test_derived_panel_column_assignment_is_native(tmp_path: Path) -> None:
    """R1 P1-2 companion: factor-derived column written onto data is not flagged as missing input."""
    p = tmp_path / "derived.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        "        frame = data\n        frame['derived_col'] = frame['close'] * 2.0\n"
        "        return frame['derived_col']\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p)
    assert rec is not None and rec["verdict"] == "native"


@pytest.mark.parametrize("body", [
    "return UniverseDefinition((), 50, 'analyst_rating')",
    (
        "filters = [{'field': 'analyst_rating', 'operator': '>', 'value': 3}]\n"
        "        return self.slot.universe.resolve_period_pools("
        "self.start_date, self.end_date, filters=filters)"
    ),
])
def test_pool_field_forms(tmp_path: Path, body: str) -> None:
    """R1 P1-3: positional sort_by on UniverseDefinition and variable-bound dict filters are checked."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p)
    assert rec is not None and rec["verdict"] == "blocked"
    assert rec["reason"].startswith("[pool_dependency]")
    assert rec["missing_fields"] == {"universe": ["analyst_rating"]}


@pytest.mark.parametrize("output", ["", "    OUTPUT_FREQUENCY = None\n"])
def test_implicit_bar_output_is_blocked(tmp_path: Path, output: str) -> None:
    """R1 P1-4: 5min input without explicit supported OUTPUT_FREQUENCY falls back to 5min and blocks."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    DATA_FREQUENCY = '5min'\n"
        f"{output}    def calculate_factor(self, data):\n"
        "        return data\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p)
    assert rec is not None and rec["verdict"] == "blocked"
    assert rec["reason"].startswith("[missing_impl]")


@pytest.mark.parametrize(("name", "verdict"), [
    ("equity_valuation_1d.market_cap", "native"),
    ("main.equity_valuation_1d.market_cap", "blocked"),
])
def test_aux_dataset_name_matches_slot_contract(tmp_path: Path, name: str, verdict: str) -> None:
    """R1 P1-5: aux dataset names match datasets.yaml runtime contract while keeping schema-qualified table evidence."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n"
        f"    AUX_FEATURES = ({name!r},)\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p)
    assert rec is not None and rec["verdict"] == verdict
    if verdict == "blocked":
        assert rec["missing_tables"] == ["main.equity_valuation_1d"]


# ---------------------------------------------------------------------------
# Gate 2 CB-1 & CB-8 regressions (NERE-3350 Spec-First)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("body", "expect_missing_col"), [
    ("return build_factor_daily_wide_panel(self, data, ['close', 'turnover_ratio'])", True),
    ("return calculate_observed_panel(data, _kernel, ('close', 'turnover_ratio'), 3)", True),
    ("return build_factor_daily_wide_panel(self, data, ['close'])", False),
])
def test_g2_cb1_legacy_panel_helpers_blocked(tmp_path: Path, body: str, expect_missing_col: bool) -> None:
    """CB-1.1 (Gemini B1): legacy wide-panel helpers block with missing_impl and audit fields."""
    p = tmp_path / "legacy_panel.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    assert any(e["category"] == "missing_impl" and e["line"] == 3 and e["path"] == p.name for e in rec["evidence"])
    if expect_missing_col:
        assert "turnover_ratio" in rec["missing_fields"].get("main.market_bars_1d", [])
        assert any(e["category"] == "missing_data" and e["line"] == 3 for e in rec["evidence"])
    else:
        assert rec["reason"].startswith("[missing_impl]")


@pytest.mark.parametrize(("expr", "expected_prefix", "expected_col"), [
    ("data.loc[:, 'unknown_metric']", "[missing_data]", "unknown_metric"),
    ("data.loc[:, ['close', 'unknown_metric']]", "[missing_data]", "unknown_metric"),
    ("data.copy().loc[:, 'unknown_metric']", "[missing_data]", "unknown_metric"),
    ("data.at[0, 'unknown_metric']", "[missing_data]", "unknown_metric"),
    ("data.loc[:, self.column]", "[dynamic_unresolved]", None),
    ("data.iloc[:, 3]", "[dynamic_unresolved]", None),
    ("db.execute('SELECT unknown_metric * 1.0 FROM market_bars_1d')", "[missing_data]", "unknown_metric"),
    ("db.execute('SELECT 1.0 * unknown_metric FROM market_bars_1d')", "[missing_data]", "unknown_metric"),
    ("db.execute('SELECT b.close + unknown_metric FROM market_bars_1d b')", "[missing_data]", "unknown_metric"),
])
def test_g2_cb1_loc_iloc_and_decimal_sql_blocked(
    tmp_path: Path, expr: str, expected_prefix: str, expected_col: str | None,
) -> None:
    """CB-1.2 & CB-1.3 (Codex B4 + Gemini B1): .loc/.iloc column refs and SQL decimal expressions."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        return {expr}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    assert rec["reason"].startswith(expected_prefix), rec["reason"]
    assert any(e["path"] == p.name and e["line"] == 3 for e in rec["evidence"])
    if expected_col is not None:
        assert expected_col in rec["missing_fields"].get("main.market_bars_1d", [])


@pytest.mark.parametrize("body", [
    "return data.loc[data['close'] > 0]",
    "return data.loc[:, 'close']",
    "return data.loc[:, ['close', 'volume']]",
    "data.loc[:, 'derived_col'] = data['close'] * 2.0\n        return data.loc[:, 'derived_col']",
    "return data.iloc[-1]",
    "return data.iloc[0, :]",
    "return db.execute('SELECT close * 1.0 FROM market_bars_1d').fetchdf()",
    "return self.slot.read_aux_features(data, **{'features': ['equity_valuation_1d.market_cap']})",
])
def test_g2_cb1_valid_loc_sql_and_static_kwargs_remain_native(tmp_path: Path, body: str) -> None:
    """Positive controls ensuring CB-1 fixes introduce zero false positives on valid native patterns."""
    p = tmp_path / "valid_sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "native", rec


@pytest.mark.parametrize(("body", "expected_line", "expected_prefix"), [
    (
        "return self.slot.read_aux_features(data, **{'features': ['equity_valuation_1d.synthetic_missing']})",
        3,
        "[missing_data]",
    ),
    (
        "return self.slot.read_aux_features(data, **extra_kwargs)",
        3,
        "[dynamic_unresolved]",
    ),
    (
        "return self.slot.read_aux_features(*extra_args)",
        3,
        "[dynamic_unresolved]",
    ),
    (
        "opts = {'features': ['equity_valuation_1d.market_cap']}\n"
        "        opts['features'] = ['equity_valuation_1d.synthetic_missing']\n"
        "        return self.slot.read_aux_features(data, **opts)",
        5,
        "[dynamic_unresolved]",
    ),
    (
        "return self.db_connection.execute(**{'query': 'SELECT ghost FROM market_bars_1d'})",
        3,
        "[missing_data]",
    ),
    (
        "return self.db_connection.execute(**extra_sql_kw)",
        3,
        "[dynamic_unresolved]",
    ),
])
def test_g2_cb1_unpacked_kwargs_and_args_cannot_hide_dependencies(
    tmp_path: Path, body: str, expected_line: int, expected_prefix: str,
) -> None:
    """CB-1.4 (Opus B2): static dict/tuple unpacking is audited; unresolved *args/**kwargs fail closed."""
    p = tmp_path / "unpack_sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    assert rec["reason"].startswith(expected_prefix), rec["reason"]
    assert any(e["path"] == p.name and e["line"] == expected_line for e in rec["evidence"])


@pytest.mark.parametrize("body", [
    "return StockFilter('delist_date', '>', '2026-01-01')",
    "return UniverseDefinition((), 50, 'delist_date')",
    "return self.slot.universe.resolve_period_pools(self.start_date, self.end_date, sort_by='delist_date')",
])
def test_g2_cb1_delist_date_forbidden_for_pool_filter_and_sort(tmp_path: Path, body: str) -> None:
    """CB-3 capability sync: delist_date is excluded from pool_fields to prevent I1 look-ahead."""
    p = tmp_path / "delist_pool.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    assert rec["reason"].startswith("[pool_dependency]")
    assert rec["missing_fields"] == {"universe": ["delist_date"]}


def test_g2_cb8_cli_write_protection_and_mount_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CB-8 (Opus B3): CLI rejects protected/DB/input/capability/dropped-mount outputs with zero residue."""
    fdir = tmp_path / "factors"
    fdir.mkdir()
    (fdir / "ok.py").write_text(
        "from utils.factor_base import FactorBase\n"
        "class Ok(FactorBase):\n"
        "    DATA_FREQUENCY = '1d'\n"
        "    OUTPUT_FREQUENCY = '1d'\n"
        "    def calculate_factor(self, data):\n"
        "        return data['close']\n",
        encoding="utf-8",
    )
    cap_src = (ROOT / "tools" / "factor_audit" / "native_capability.yaml").read_text(encoding="utf-8")
    cap_file = tmp_path / "cap.yaml"
    cap_file.write_text(cap_src, encoding="utf-8")

    # 1. --output inside --input-dir (nested subdir must not be created)
    in_subdir = fdir / "nested_out"
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(in_subdir / "m.json")]) == 2
    assert not in_subdir.exists()

    # 2. --output targeting --capability (file must remain unchanged)
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(cap_file), "--capability", str(cap_file)]) == 2
    assert cap_file.read_text(encoding="utf-8") == cap_src

    # 3. --output with .duckdb / sidecar suffix (parent subdir must not be created)
    db_dir = tmp_path / "db_out_dir"
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(db_dir / "bad.duckdb")]) == 2
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(db_dir / "bad.duckdb.wal")]) == 2
    assert not db_dir.exists()

    # 4. --output under QUANT_PROTECTED_ROOTS (parent subdir must not be created)
    prot_root = tmp_path / "protected_root"
    prot_root.mkdir()
    monkeypatch.setenv("QUANT_PROTECTED_ROOTS", str(prot_root))
    prot_sub = prot_root / "new_sub"
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(prot_sub / "m.json")]) == 2
    assert not prot_sub.exists()
    monkeypatch.delenv("QUANT_PROTECTED_ROOTS")

    # 5. Dropped --mount-root fails closed with zero residue
    mount_dir = tmp_path / "ext_vol"
    mount_dir.mkdir()
    dropped_sub = mount_dir / "dropped_sub"
    monkeypatch.setattr("os.path.ismount", lambda p: False)
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(dropped_sub / "m.json"), "--mount-root", str(mount_dir)]) == 2
    assert not dropped_sub.exists()

    # 6. Active --mount-root succeeds atomically
    mount_res = mount_dir.resolve()
    monkeypatch.setattr("os.path.ismount", lambda p: Path(p).resolve() == mount_res)
    active_out = mount_dir / "active_sub" / "manifest.json"
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(active_out), "--mount-root", str(mount_dir)]) == 0
    assert json.loads(active_out.read_text(encoding="utf-8"))["summary"]["native"] == 1

    # 7. TOCTOU mount drop during write fails closed and leaves zero temp/target residue
    toctou_out = mount_dir / "toctou_sub" / "manifest.json"
    calls = {"n": 0}

    def _drop_after_precheck(p: object) -> bool:
        calls["n"] += 1
        # Allow pre-scan validation & capture_mount_root; drop mount when write_bytes_anchored runs.
        return Path(str(p)).resolve() == mount_res and calls["n"] <= 2

    monkeypatch.setattr("os.path.ismount", _drop_after_precheck)
    assert cli_main(["scan", "--input-dir", str(fdir), "--output", str(toctou_out), "--mount-root", str(mount_dir)]) == 2
    assert not toctou_out.exists()
    assert not (mount_dir / "toctou_sub").exists()


# ---------------------------------------------------------------------------
# Gate 1 R1 P1 regressions (NERE-3350 Reviewer minimal snippets folded verbatim)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("body", "line"), [
    ("data.loc[:, 'unknown_metric'] = data.loc[:, 'unknown_metric'].fillna(0)", 3),
    ("data.loc[:, 'unknown_metric'] += 1", 3),
    ("key = (slice(None), 'unknown_metric')\n        return data.loc[key]", 4),
    ("data['unknown_metric'] = data['unknown_metric'].fillna(0)", 3),
    ("data['unknown_metric'] += 1", 3),
])
def test_loc_checks_input_column_before_write_or_tuple_selection(tmp_path: Path, body: str, line: int) -> None:
    """Gate 1 R1 P1-1: RHS read before LHS write, augmented assignment, and tuple-bound .loc selector."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    assert "unknown_metric" in rec["missing_fields"]["main.market_bars_1d"]
    assert any(
        e["category"] == "missing_data" and e["path"] == p.name and e["line"] == line
        for e in rec["evidence"]
    )


def test_decimal_sql_checks_source_column_with_same_alias(tmp_path: Path) -> None:
    """Gate 1 R1 P1-2: same-name SELECT output alias must not hide missing source column."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        "        return db.execute('SELECT unknown_metric * 1.0 "
        "AS unknown_metric FROM market_bars_1d')\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    assert "unknown_metric" in rec["missing_fields"]["main.market_bars_1d"]
    assert any(
        e["category"] == "missing_data" and e["path"] == p.name and e["line"] == 3
        for e in rec["evidence"]
    )


def test_sql_can_reuse_an_earlier_projection_alias(tmp_path: Path) -> None:
    """Gate 1 R2 P1: later SELECT projection items may reference an earlier alias in the same SELECT."""
    import duckdb

    sql = "SELECT close * 1.0 AS px, px + 1 AS adjusted FROM market_bars_1d"
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE market_bars_1d AS SELECT 2 AS close")
        assert db.execute(sql).fetchall() == [(2, 3)]
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        f"        return self.db_connection.execute({sql!r})\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "native", rec


@pytest.mark.parametrize(("mutation_line", "call_line"), [
    ("opts['features'].append('equity_valuation_1d.synthetic_missing')", 5),
    ("opts['features'][0] = 'equity_valuation_1d.synthetic_missing'", 5),
    ("feats = opts['features']\n        feats.append('equity_valuation_1d.synthetic_missing')", 6),
])
def test_unpacked_aux_kwargs_with_nested_list_mutation_blocked(
    tmp_path: Path, mutation_line: str, call_line: int,
) -> None:
    """Gate 1 R1 P1-3: in-place mutation of nested list/dict values invalidates static **kwargs."""
    p = tmp_path / "sample.py"
    p.write_text(
        "class Sample(FactorBase):\n    def calculate_factor(self, data):\n"
        "        opts = {'features': ['equity_valuation_1d.market_cap']}\n"
        f"        {mutation_line}\n"
        "        return self.slot.read_aux_features(data, **opts)\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "blocked"
    assert any(
        e["category"] == "dynamic_unresolved" and e["path"] == p.name and e["line"] == call_line
        for e in rec["evidence"]
    )


@pytest.mark.parametrize("body, prefix", [
    ("SqlHelper.load(self.connection)", "[missing_data]"),
    ("SqlHelper().load(self.connection)", "[missing_data]"),
    ("h = SqlHelper(); h.load(self.connection)", "[missing_data]"),
    ("SqlHelper.valid(self.connection)", ""),
    ("getattr(self.connection, 'description', None)", ""),
    ("fn = getattr(self.connection, 'execute'); fn('SELECT * FROM fake_secret_table')", "[dynamic_unresolved]"),
    ("getattr(self.connection, 'execute')('SELECT 1')", "[dynamic_unresolved]"),
    ("getattr(self.connection, dyn_method)", "[dynamic_unresolved]"),
    ("getattr(self.db_connection, 'sql')", "[dynamic_unresolved]"),
    ("getattr(db, '_fetch_raw_data')", "[dynamic_unresolved]"),
    ("getattr(conn, '_fetch_raw_data_duckdb')", "[dynamic_unresolved]"),
    ("getattr(connection, 'read_pit_financial_events')", "[dynamic_unresolved]"),
    ("alias = self.connection; getattr(alias, 'read_aux_features')", "[dynamic_unresolved]"),
    ("getattr(self, 'window', 20); getattr(cfg, 'name', 'x')", ""),
])
def test_frozen_calls(tmp_path, body, prefix):
    path = tmp_path / "factor.py"
    path.write_text(f"""
class SqlHelper:
    @staticmethod
    def load(conn):
        conn.execute("SELECT * FROM fake_secret_table")
    @classmethod
    def valid(cls, conn):
        if conn is None:
            return SqlHelper.valid(cls.default_connection)
        conn.execute("SELECT close FROM market_bars_1d")

class Sample(FactorBase):
    def calculate_factor(self, data):
        {body}
""", encoding="utf-8")
    rec, _ = scan_file(path)
    assert rec["verdict"] == ("blocked" if prefix else "native")
    assert rec["reason"].startswith(prefix)
    assert rec["missing_tables"] == (["main.fake_secret_table"] if prefix == "[missing_data]" else [])


@pytest.mark.parametrize("module, bad", [
    ("", True), (".base_mod", True), ("factors.pkg.base_mod", True),
    ("", False), (".base_mod", False), ("factors.pkg.base_mod", False),
    (None, False),
])
def test_frozen_subclass(tmp_path, module, bad):
    pkg = tmp_path / "factors" / "pkg"
    pkg.mkdir(parents=True)
    base = "raise RuntimeError('never import')\nclass BaseFactor(FactorBase): pass\n"
    path = pkg / "child.py"
    if module is None:
        path.write_text("class Ordinary: pass\n", encoding="utf-8")
        assert scan_file(path, root_dir=tmp_path) == (None, "no_factor_class")
        return
    if module:
        (pkg / "base_mod.py").write_text(base, encoding="utf-8")
        base = f"from {module} import BaseFactor\n"
    feature = "nonexistent_aux.bad_field" if bad else "equity_valuation_1d.pe_ratio"
    path.write_text(base + f"class Child(BaseFactor): AUX_FEATURES = [{feature!r}]\n", encoding="utf-8")
    rec, _ = scan_file(path, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if bad else "native")
    assert rec["missing_tables"] == (["main.nonexistent_aux"] if bad else [])
    if bad:
        assert rec["reason"].startswith("[missing_data]")


@pytest.mark.parametrize("sql, fields", [
    pytest.param("WITH market_bars_1d AS (SELECT 1 AS only_col) SELECT close FROM market_bars_1d",
                 {"market_bars_1d": ["close"]}, id="FC1"),
    pytest.param("WITH market_bars_1d AS (SELECT nonexistent_col FROM market_bars_1d) "
                 "SELECT nonexistent_col FROM market_bars_1d",
                 {"main.market_bars_1d": ["nonexistent_col"]}, id="FC2"),
    pytest.param("WITH tmp_cte AS (SELECT 1 AS only_col) SELECT nonexistent_col FROM tmp_cte",
                 {"tmp_cte": ["nonexistent_col"]}, id="FC3"),
    pytest.param("WITH ok_cte AS (SELECT date, code, close FROM price_data_daily) "
                 "SELECT date, code, close FROM ok_cte", {}, id="FC4"),
    ("WITH market_bars_1d AS (SELECT close AS px FROM market_bars_1d) SELECT px FROM market_bars_1d", {}),
    ("WITH a AS (SELECT close FROM market_bars_1d), b AS (SELECT close FROM a) SELECT volume FROM b",
     {"b": ["volume"]}),
    ("WITH a AS (SELECT instrument_id, close FROM market_bars_1d) "
     "SELECT a.volume FROM a JOIN equity_valuation_1d USING (instrument_id)",
     {"a": ["volume"]}),
    ("WITH a AS (SELECT * FROM market_bars_1d) SELECT close FROM a", {}),
])
def test_frozen_cte_scope(tmp_path, sql, fields):
    path = tmp_path / "factor.py"
    path.write_text(f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n", encoding="utf-8")
    cap = load_capability()
    if "price_data_daily" in sql:
        assert scan_file(path, cap)[0]["missing_tables"] == ["main.price_data_daily"]
        raw = yaml.safe_load((ROOT / "tools/factor_audit/native_capability.yaml").read_text(encoding="utf-8"))
        raw["tables"]["main.price_data_daily"] = ["date", "code", "close"]
        custom = tmp_path / "cap.yaml"
        custom.write_text(yaml.safe_dump(raw), encoding="utf-8")
        cap = load_capability(custom)
    rec, _ = scan_file(path, cap)
    assert rec["verdict"] == ("blocked" if fields else "native")
    assert rec["missing_tables"] == []
    assert rec["missing_fields"] == fields


@pytest.mark.parametrize("imports, call, reason", [
    ("from helper_mod import run_bad_sql", "run_bad_sql(self.conn)", "missing_data"),
    ("from helper_mod import Reader", "Reader().wrapped(self.conn)", "missing_data"),
    ("from helper_mod import pure", "pure(2)", ""),
    ("from helper_mod import Reader as R", "R.load(self.conn)", "missing_data"),
    ("import helper_mod as h", "h.run_bad_sql(self.conn)", "missing_data"),
    ("from unavailable import query", "query(self.conn)", "dynamic_unresolved"),
    ("from helper_mod import unknown", "unknown(self.conn)", "dynamic_unresolved"),
    ("from helper_mod import get_bad_sql", "self.conn.execute(get_bad_sql())", "dynamic_unresolved"),
    ("from helper_mod import BAD_SQL", "self.conn.execute(BAD_SQL)", "dynamic_unresolved"),
])
def test_frozen_imported_helper_fc5_fc8(tmp_path, imports, call, reason):
    (tmp_path / "helper_mod.py").write_text("""
raise RuntimeError("never import")
BAD_SQL = "SELECT secret_col FROM secret_table"
def run_bad_sql(conn): return conn.execute(BAD_SQL)
def pure(x): return x * 2
def get_bad_sql(): return BAD_SQL
class Reader:
    def wrapped(self, conn): return self.load(conn)
    @staticmethod
    def load(conn): return conn.execute("SELECT secret_col FROM secret_table")
""", encoding="utf-8")
    (tmp_path / "factor.py").write_text(
        f"{imports}\nclass F(FactorBase):\n    def calculate_factor(self, data): return {call}\n", encoding="utf-8")
    manifest = scan_directory(tmp_path)
    rec, = manifest["factors"]
    assert rec["verdict"] == ("blocked" if reason else "native")
    assert rec["reason"].startswith(f"[{reason}]") if reason else rec["reason"] == ""
    if reason == "missing_data":
        assert rec["missing_tables"] == ["main.secret_table"]
        assert rec["evidence"][0]["path"] == "helper_mod.py"


@pytest.mark.parametrize("body", [
    "def load(self): return self.conn.execute('SELECT secret_col FROM secret_table')",
    "AUX_FEATURES = ['secret_table.secret_col']",
])
def test_frozen_inherited_findings_fc6(tmp_path, body):
    (tmp_path / "base_mod.py").write_text(
        f"class SharedBaseFactor(FactorBase):\n    {body}\nclass Other(FactorBase): AUX_FEATURES = ['other.x']\n",
        encoding="utf-8")
    (tmp_path / "child_factor.py").write_text(
        "from base_mod import SharedBaseFactor\nclass ChildFactor(SharedBaseFactor): pass\n", encoding="utf-8")
    base, child = scan_directory(tmp_path)["factors"]
    assert base["verdict"] == child["verdict"] == "blocked"
    assert child["relative_path"] == "child_factor.py"
    assert child["missing_tables"] == ["main.secret_table"]
    assert child["evidence"][0]["path"] == "base_mod.py"


@pytest.mark.parametrize("frequency", ["1d", "5min"])
def test_inherited_panel_frequency_fc6(tmp_path, frequency):
    (tmp_path / "base_mod.py").write_text(
        f"class Shared(FactorBase):\n    DATA_FREQUENCY = {frequency!r}\n    OUTPUT_FREQUENCY = '1d'\n"
        "    def calculate_factor(self, data): return data['absent']\n", encoding="utf-8")
    child = tmp_path / "child.py"
    child.write_text("from base_mod import Shared\nclass Child(Shared): pass\n", encoding="utf-8")
    rec, _ = scan_file(child)
    assert rec["missing_fields"] == {f"main.market_bars_{frequency}": ["absent"]}


@pytest.mark.parametrize("source", [
    "read_parquet('demo.parquet')", "read_csv('a.csv')", "read_csv_auto('a.csv')",
    "read_json('a.json')", "main.READ_JSON_AUTO ('a.json')", "range(3)",
])
def test_frozen_table_function_fc7(tmp_path, source):
    path = tmp_path / "factor.py"
    sql = f"SELECT * FROM {source}" if source == "range(3)" else f"SELECT close FROM {source}"
    path.write_text(f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n", encoding="utf-8")
    rec, _ = scan_file(path)
    assert rec["missing_tables"] == []
    if source == "range(3)":
        assert rec["verdict"] == "native"
    else:
        assert rec["verdict"] == "blocked"
        assert "external_file_io" in rec["reason"]


@pytest.mark.parametrize("imports, call, reason", [
    ("import pandas as pd", "pd.read_sql_query('SELECT close FROM market_bars_1d', self.conn)", ""),
    ("from pandas import read_sql_query", "read_sql_query(sql='SELECT close FROM market_bars_1d', con=self.conn)", ""),
    ("import pandas as pd", "pd.read_sql('SELECT absent FROM market_bars_1d', self.conn)", "missing_data"),
    ("import pandas as pd", "pd.read_sql_query(self.query, self.conn)", "dynamic_unresolved"),
    ("from unknown import read_sql_query", "read_sql_query('SELECT close FROM market_bars_1d', self.conn)", "dynamic_unresolved"),
])
def test_pandas_native_sql_stays_native(tmp_path, imports, call, reason):
    path = tmp_path / "factor.py"
    path.write_text(
        f"{imports}\nclass F(FactorBase):\n    def load(self):\n        return {call}\n", encoding="utf-8",
    )
    rec, _ = scan_file(path)
    assert rec["verdict"] == ("blocked" if reason else "native"), rec
    if reason:
        assert rec["reason"].startswith(f"[{reason}]")


@pytest.mark.parametrize("prefix, source, qualifier, column, reason", [
    ("", "market_bars_1d", "b", "close", ""),
    ("", "market_bars_1d", "v", "close", "missing_data"),
    ("", "market_bars_1d", "unknown", "close", "dynamic_unresolved"),
    ("prices AS (SELECT instrument_id, close AS px FROM market_bars_1d), ", "prices", "b", "px", ""),
    ("prices AS (SELECT instrument_id, close AS px FROM market_bars_1d), ", "prices", "b", "close", "missing_data"),
])
def test_cte_join_expands_qualified_star(tmp_path, prefix, source, qualifier, column, reason):
    sql = (
        f"WITH {prefix}bars AS (SELECT {qualifier}.* FROM {source} b "
        "JOIN equity_valuation_1d v ON b.instrument_id = v.instrument_id) "
        f"SELECT {column} FROM bars"
    )
    path = tmp_path / "factor.py"
    path.write_text(
        f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(path)
    assert rec["verdict"] == ("blocked" if reason else "native"), rec
    if reason:
        assert rec["reason"].startswith(f"[{reason}]")


@pytest.mark.parametrize("column,verdict", [
    ("MyAlias", "native"), ("MYALIAS", "native"), ("UnknownAlias", "blocked"),
    ("INSTRUMENT_ID", "blocked"),
])
def test_cte_join_mixed_case_alias(tmp_path, column, verdict):
    sql = ("WITH c AS (SELECT close AS MyAlias, instrument_id FROM market_bars_1d) "
           f"SELECT {column} FROM c JOIN market_bars_1d p ON c.instrument_id = p.instrument_id")
    path = tmp_path / "factor.py"
    path.write_text(f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n", encoding="utf-8")
    rec, _ = scan_file(path, load_capability(), root_dir=tmp_path)
    assert rec["verdict"] == verdict, rec


# ---------------------------------------------------------------------------
# NERE-3479: Nested WITH lexical scope stack & pandas.read_sql_table governance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("sql", "expected_prefix", "expected_tables", "expected_fields"),
    [
        pytest.param(
            "WITH t AS (SELECT close FROM market_bars_1d), "
            "u AS (WITH t AS (SELECT 1 AS x) SELECT x FROM t) "
            "SELECT x FROM u",
            "", [], {},
            id="nere3479_fc1_nested_shadow_native",
        ),
        pytest.param(
            "WITH t AS (SELECT close FROM market_bars_1d), "
            "u AS (WITH t AS (SELECT 1 AS x) SELECT x FROM t) "
            "SELECT t.close, u.x FROM t JOIN u ON 1=1",
            "", [], {},
            id="nere3479_fc2_pop_restores_outer_cte",
        ),
        pytest.param(
            "WITH t AS (SELECT close FROM market_bars_1d), "
            "u AS (WITH t AS (SELECT 1 AS x) SELECT close FROM t) "
            "SELECT close FROM u",
            "[missing_data]", [], {"t": ["close"]},
            id="nere3479_fc3_inner_shadow_missing_col_blocked",
        ),
        pytest.param(
            "WITH u AS (WITH inner_cte AS (SELECT close FROM market_bars_1d) SELECT close FROM inner_cte) "
            "SELECT close FROM inner_cte",
            "[missing_data]", ["main.inner_cte"], {},
            id="nere3479_fc4_outer_cannot_see_inner_cte",
        ),
        pytest.param(
            "SELECT x FROM (WITH s AS (SELECT close AS x FROM market_bars_1d) SELECT x FROM s) sub",
            "", [], {},
            id="nere3479_fc5_derived_table_with_native",
        ),
        pytest.param(
            "SELECT x FROM (WITH s AS (SELECT missing_col AS x FROM market_bars_1d) SELECT x FROM s) sub",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_col"]},
            id="nere3479_fc5_derived_table_with_missing_col_blocked",
        ),
        pytest.param(
            "SELECT y FROM (WITH s AS (SELECT close AS x FROM market_bars_1d) SELECT x FROM s) sub",
            "[missing_data]", [], {"__subq_0": ["y"]},
            id="nere3479_derived_table_outer_missing_col_blocked",
        ),
        pytest.param(
            "WITH a AS (SELECT close FROM market_bars_1d), "
            "b AS (WITH a AS (WITH a AS (SELECT 1 AS z) SELECT z FROM a) SELECT z FROM a) "
            "SELECT a.close, b.z FROM a JOIN b ON 1=1",
            "", [], {},
            id="nere3479_three_level_nested_shadow_restores_outer",
        ),
        pytest.param(
            "WITH t AS (SELECT close FROM market_bars_1d) "
            "SELECT (WITH t AS (SELECT 1 AS x) SELECT x FROM t) AS y, close FROM t",
            "", [], {},
            id="nere3479_scalar_subquery_nested_with_isolated",
        ),
        pytest.param(
            "WITH t AS (SELECT close FROM market_bars_1d) "
            "SELECT (WITH t AS (SELECT 1 AS x) SELECT close FROM t) AS y, pe_ratio FROM equity_valuation_1d",
            "[missing_data]", [], {"t": ["close"]},
            id="nere3479_scalar_subquery_nested_with_shadow_blocks_missing",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d "
            "WHERE instrument_id IN (WITH s AS (SELECT instrument_id FROM equity_valuation_1d) SELECT instrument_id FROM s)",
            "", [], {},
            id="nere3479_where_in_nested_with_native",
        ),
        pytest.param(
            "SELECT b.close, d.x FROM market_bars_1d b "
            "JOIN (WITH s AS (SELECT instrument_id, pe_ratio AS x FROM equity_valuation_1d) "
            "SELECT instrument_id, x FROM s) d ON b.instrument_id = d.instrument_id",
            "", [], {},
            id="nere3479_join_derived_table_with_native",
        ),
        pytest.param(
            "WITH u AS (WITH t AS (SELECT 1 AS x) SELECT x FROM t",
            "[dynamic_unresolved]", [], {},
            id="nere3479_unclosed_nested_with_fail_closed",
        ),
        pytest.param(
            "SELECT * FROM (SELECT 1) sub",
            "[dynamic_unresolved]", [], {},
            id="nere3479_unresolved_derived_projection_fail_closed",
        ),
        pytest.param(
            "WITH a AS (SELECT close FROM market_bars_1d) SELECT close FROM a; SELECT close FROM a",
            "[missing_data]", ["main.a"], {},
            id="nere3479_semicolon_resets_cte_scope",
        ),
        pytest.param(
            "WITH t AS (SELECT close FROM market_bars_1d), t AS (SELECT 1 AS x) SELECT x FROM t",
            "[dynamic_unresolved]", [], {},
            id="nere3479_duplicate_cte_same_with_fail_closed",
        ),
        pytest.param(
            "SELECT b.close FROM market_bars_1d b WHERE EXISTS "
            "(SELECT 1 FROM equity_valuation_1d v WHERE v.instrument_id = b.missing_col)",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_col"]},
            id="nere3479_r1_p1_1_correlated_where_checks_outer_column",
        ),
        pytest.param(
            "SELECT b.close FROM market_bars_1d b WHERE EXISTS "
            "(SELECT 1 FROM equity_valuation_1d v WHERE v.instrument_id = b.instrument_id)",
            "", [], {},
            id="nere3479_r1_p1_1_correlated_where_valid_outer_column",
        ),
        pytest.param(
            "SELECT b.close FROM market_bars_1d b WHERE EXISTS "
            "(SELECT 1 FROM equity_valuation_1d b WHERE b.pe_ratio > 0)",
            "", [], {},
            id="nere3479_r1_p1_1_correlated_inner_alias_shadows_outer",
        ),
        pytest.param(
            "SELECT b.close FROM market_bars_1d b WHERE EXISTS "
            "(SELECT 1 FROM equity_valuation_1d b WHERE b.missing_col > 0)",
            "[missing_data]", [], {"main.equity_valuation_1d": ["missing_col"]},
            id="nere3479_r1_p1_1_correlated_inner_alias_missing_col",
        ),
        pytest.param(
            "SELECT (SELECT v.pe_ratio FROM equity_valuation_1d v WHERE v.instrument_id = b.missing_col LIMIT 1) "
            "FROM market_bars_1d b",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_col"]},
            id="nere3479_r1_p1_1_correlated_scalar_select_checks_outer_column",
        ),
        pytest.param(
            "WITH __subq_0 AS (SELECT close FROM market_bars_1d) "
            "SELECT t.close, d.x FROM __subq_0 t JOIN (SELECT 1 AS x) d ON 1=1",
            "", [], {},
            id="nere3479_r1_p1_2_derived_table_preserves_user_cte",
        ),
        pytest.param(
            "SELECT b.close FROM market_bars_1d b JOIN equity_valuation_1d v "
            "ON b.instrument_id = v.instrument_id, nonexistent_table n",
            "[missing_data]", ["main.nonexistent_table"], {},
            id="nere3479_r1_p1_3_comma_after_join_on_checks_next_table",
        ),
        pytest.param(
            "SELECT b.close, d.x FROM market_bars_1d b JOIN equity_valuation_1d v "
            "ON b.instrument_id = v.instrument_id, (SELECT 1 AS x) d",
            "", [], {},
            id="nere3479_r1_p1_3_comma_after_join_on_allows_derived_table",
        ),
        pytest.param(
            "SELECT a.close FROM market_bars_1d a "
            "JOIN market_bars_1d b ON a.instrument_id = b.instrument_id "
            "WHERE EXISTS (SELECT 1 FROM equity_valuation_1d v WHERE close > 0)",
            "[dynamic_unresolved]", [], {},
            id="nere3479_r2_p1_correlated_bare_col_ambiguous_outer_self_join",
        ),
        pytest.param(
            "SELECT a.close FROM market_bars_1d a "
            "JOIN market_bars_1d b ON a.instrument_id = b.instrument_id "
            "WHERE EXISTS (SELECT 1 FROM equity_valuation_1d v WHERE a.close > 0)",
            "", [], {},
            id="nere3479_r2_p1_correlated_qualified_col_outer_self_join_native",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d UNION ALL SELECT close FROM market_bars_1d",
            "", [], {},
            id="nere3479_r3_p1_union_all_same_table_bare_col_native",
        ),
        pytest.param(
            "SELECT instrument_id FROM market_bars_1d a JOIN market_bars_1d b USING (instrument_id)",
            "", [], {},
            id="nere3479_r3_p1_self_join_using_bare_col_native",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d a JOIN market_bars_1d b USING (instrument_id)",
            "[dynamic_unresolved]", [], {},
            id="nere3479_r3_p1_self_join_using_non_using_bare_col_ambiguous",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d UNION ALL SELECT missing_col FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_col"]},
            id="nere3479_r3_p1_union_all_branch_missing_col_blocked",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d UNION ALL ",
            "[dynamic_unresolved]", [], {},
            id="nere3479_r3_p1_dangling_union_all_fail_closed",
        ),
    ],
)
def test_nested_with_lexical_scope_and_duckdb_parity(
    tmp_path: Path,
    sql: str,
    expected_prefix: str,
    expected_tables: list[str],
    expected_fields: dict[str, list[str]],
) -> None:
    """NERE-3479 I5 parity: nested WITH & derived table lexical scoping matches DuckDB execution."""
    import duckdb

    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE market_bars_1d AS SELECT '000001.XSHE' AS instrument_id, 10.0 AS close")
        db.execute("CREATE TABLE equity_valuation_1d AS SELECT '000001.XSHE' AS instrument_id, 15.0 AS pe_ratio")
        if not expected_prefix:
            assert db.execute(sql).fetchall() is not None
        elif expected_prefix == "[missing_data]":
            with pytest.raises(duckdb.Error):
                db.execute(sql).fetchall()
        elif "WHERE close > 0" in sql or "SELECT close FROM market_bars_1d a JOIN market_bars_1d b USING" in sql:
            with pytest.raises(duckdb.BinderException, match="(?i)ambiguous"):
                db.execute(sql).fetchall()

    p = tmp_path / "nested_with_factor.py"
    p.write_text(
        f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""
    assert rec["missing_tables"] == expected_tables
    assert rec["missing_fields"] == expected_fields


@pytest.mark.parametrize(
    ("imports", "call", "expected_prefix"),
    [
        pytest.param(
            "import pandas as pd",
            "pd.read_sql_table('market_bars_1d', self.conn)",
            "[missing_impl]",
            id="nere3479_fc6_pd_read_sql_table_existing",
        ),
        pytest.param(
            "import pandas as pd",
            "pd.read_sql_table('nonexistent_table', self.conn)",
            "[missing_impl]",
            id="nere3479_fc6_pd_read_sql_table_nonexistent",
        ),
        pytest.param(
            "from pandas import read_sql_table",
            "read_sql_table('market_bars_1d', self.conn)",
            "[missing_impl]",
            id="nere3479_fc6_from_pandas_import",
        ),
        pytest.param(
            "from pandas import read_sql_table as load_tbl",
            "load_tbl('nonexistent_table', con=self.conn)",
            "[missing_impl]",
            id="nere3479_fc6_aliased_import",
        ),
        pytest.param(
            "import pandas.io.sql",
            "pandas.io.sql.read_sql_table('market_bars_1d', self.conn)",
            "[missing_impl]",
            id="nere3479_fc6_pandas_io_sql_qualified",
        ),
        pytest.param(
            "from unknown import read_sql_table",
            "read_sql_table('market_bars_1d', self.conn)",
            "[dynamic_unresolved]",
            id="nere3479_fc6_unknown_module_read_sql_table_unresolved",
        ),
    ],
)
def test_pandas_read_sql_table_explicit_missing_impl(
    tmp_path: Path, imports: str, call: str, expected_prefix: str,
) -> None:
    """NERE-3479 FC6: pandas.read_sql_table is explicitly rejected as missing_impl with zero false negatives."""
    p = tmp_path / "read_sql_table_factor.py"
    p.write_text(
        f"{imports}\nclass F(FactorBase):\n    def load(self):\n        return {call}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == "blocked", rec
    assert rec["reason"].startswith(expected_prefix), rec["reason"]
    assert rec["missing_tables"] == []
    assert rec["missing_fields"] == {}
    if expected_prefix == "[missing_impl]":
        assert "pandas.read_sql_table" in rec["reason"]
        assert not any(e["category"] == "dynamic_unresolved" for e in rec["evidence"])


def test_pandas_read_sql_table_runtime_parity_on_native_duckdb() -> None:
    """NERE-3479 I5 parity: native DuckDB connection rejects pandas.read_sql_table at runtime."""
    import duckdb
    import pandas as pd

    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE market_bars_1d AS SELECT '000001.XSHE' AS instrument_id, 10.0 AS close")
        with pytest.raises(NotImplementedError):
            pd.read_sql_table("market_bars_1d", db)


# ---------------------------------------------------------------------------
# NERE-3523: P0-3 (uncovered statements & callable aliases) + P1-6 (SQL syntax boundaries)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("source", "expected_prefix", "expected_tables"),
    [
        pytest.param(
            'import pandas as pd\nclass F(FactorBase):\n'
            '    def load(self): return pd.read_sql("secret_unapproved_table", self.db_connection)\n',
            "[missing_impl]", [], id="sf_b1_read_sql_bare_table_imported",
        ),
        pytest.param(
            'import pandas as pd\nclass F(FactorBase):\n'
            '    def load(self): return pd.read_sql("main.foo", self.db_connection)\n',
            "[missing_impl]", [], id="sf_b1_read_sql_schema_bare_table",
        ),
        pytest.param(
            'from pandas import read_sql as load_df\nclass F(FactorBase):\n'
            '    def load(self): return load_df("secret_unapproved_table", self.db_connection)\n',
            "[missing_impl]", [], id="sf_b1_read_sql_aliased_import_bare_table",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): return pd.read_sql("secret_unapproved_table", self.db_connection)\n',
            "[missing_impl]", [], id="sf_b1_read_sql_unimported_pd_bare_table",
        ),
        pytest.param(
            'import pandas as pd\nclass F(FactorBase):\n'
            '    def load(self): return pd.read_sql("SELECT close FROM market_bars_1d", self.db_connection)\n',
            "", [], id="sf_b1_read_sql_valid_select_native",
        ),
        pytest.param(
            'import pandas as pd\nclass F(FactorBase):\n'
            '    def load(self): fn = pd.read_sql_table; return fn("secret", self.conn)\n',
            "[missing_impl]", [], id="sf_b4_alias_read_sql_table",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): fn = self.conn.execute; return fn("SELECT * FROM secret")\n',
            "[missing_data]", ["main.secret"], id="sf_b4_alias_conn_execute_secret",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): fn = self.db_connection.execute; return fn("SELECT close FROM market_bars_1d")\n',
            "", [], id="sf_b4_alias_conn_execute_native",
        ),
        pytest.param(
            'import pandas as pd\nclass F(FactorBase):\n'
            '    def load(self): fn = pd.read_sql; return fn("SELECT * FROM secret", self.conn)\n',
            "[missing_data]", ["main.secret"], id="sf_b4_alias_read_sql_secret",
        ),
        pytest.param(
            'import pandas as pd\nclass F(FactorBase):\n'
            '    def load(self): fn = pd.read_sql; return fn("secret_unapproved_table", self.conn)\n',
            "[missing_impl]", [], id="sf_b4_alias_read_sql_bare_table",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): return d["q"](self.conn)\n',
            "[dynamic_unresolved]", [], id="sf_b4_subscript_call_with_conn",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): d = {"q": self.conn.execute}; return d["q"]("SELECT * FROM secret")\n',
            "[dynamic_unresolved]", [], id="sf_b4_dict_conn_attr_call",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): a, b = fn1, fn2; return a(self.conn)\n',
            "[dynamic_unresolved]", [], id="sf_b4_tuple_unpack_with_conn",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): a, b = self.conn.execute, other; return a("SELECT * FROM secret")\n',
            "[dynamic_unresolved]", [], id="sf_b4_tuple_unpack_conn_attr",
        ),
        pytest.param(
            'import pandas as pd\nRUN = pd.read_sql_table\nclass F(FactorBase):\n'
            '    def load(self): return RUN("secret", self.db_connection)\n',
            "[dynamic_unresolved]", [], id="sf_b4_module_level_alias_fail_closed",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): return self.db_connection.table("secret")\n',
            "[dynamic_unresolved]", [], id="sf_b4_unknown_conn_method_fail_closed",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self, flag):\n'
            '        fn = self.conn.execute\n'
            '        if flag:\n'
            '            fn = unknown_fn\n'
            '        return fn("SELECT close FROM market_bars_1d")\n',
            "[dynamic_unresolved]", [], id="sf_b4_branch_reassigned_conn_alias_fail_closed",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): return getattr(self.connection, "table")("secret")\n',
            "[dynamic_unresolved]", [], id="r1_p0_getattr_conn_table_fail_closed",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): fn = getattr(self.connection, "query"); return fn("SELECT 1")\n',
            "[dynamic_unresolved]", [], id="r1_p0_getattr_conn_query_fail_closed",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): return getattr(self.connection, "read_parquet")("a.parquet")\n',
            "[dynamic_unresolved]", [], id="r1_p0_getattr_conn_read_parquet_fail_closed",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self): return getattr(self.connection, "description", None)\n',
            "", [], id="r1_p0_getattr_conn_description_safe",
        ),
        # NERE-3533 CB-3: container / unpacked / conditional self.conn tracking + valid direct alias
        pytest.param(
            'from other_pkg import helper\nclass F(FactorBase):\n'
            '    def load(self):\n'
            '        bag = [self.conn]\n'
            '        return helper("SELECT * FROM secret", bag[0])\n',
            "[dynamic_unresolved]", [], id="nere3533_cb3_list_container_imported_helper",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self):\n'
            '        bag = [self.conn]\n'
            '        return funcs[0]("SELECT * FROM secret", bag[0])\n',
            "[dynamic_unresolved]", [], id="nere3533_cb3_list_container_subscript_callable",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self):\n'
            '        c, _ = self.conn, 1\n'
            '        return c.table("secret")\n',
            "[dynamic_unresolved]", [], id="nere3533_cb3_tuple_unpack_conn_method",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self):\n'
            '        d = {"c": self.conn}\n'
            '        return d["c"].table("secret")\n',
            "[dynamic_unresolved]", [], id="nere3533_cb3_dict_container_conn_method",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self, flag=True):\n'
            '        c = self.conn if flag else None\n'
            '        return c.table("secret")\n',
            "[dynamic_unresolved]", [], id="nere3533_cb3_ifexp_conn_method",
        ),
        pytest.param(
            'from other_pkg import helper\nclass F(FactorBase):\n'
            '    def load(self):\n'
            '        bag = [self.conn]\n'
            '        kw = {"con": bag[0]}\n'
            '        return helper("SELECT * FROM secret", **kw)\n',
            "[dynamic_unresolved]", [], id="nere3533_cb3_imported_helper_unpacked_kwargs_container_conn",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self):\n'
            '        d = {}\n'
            '        d["c"] = self.conn\n'
            '        return d["c"].table("secret")\n',
            "[dynamic_unresolved]", [], id="nere3533_cb3_mutated_dict_subscript_conn",
        ),
        pytest.param(
            'class F(FactorBase):\n'
            '    def load(self):\n'
            '        c = self.conn\n'
            '        return c.execute("SELECT close FROM market_bars_1d")\n',
            "", [], id="nere3533_cb3_direct_conn_alias_execute_native",
        ),
    ],
)
def test_nere3523_read_sql_and_callable_alias_governance(
    tmp_path: Path, source: str, expected_prefix: str, expected_tables: list[str],
) -> None:
    """NERE-3523 SF-B1 & SF-B4: bare-table read_sql, callable alias tracking, and fail-closed fallback."""
    p = tmp_path / "alias_factor.py"
    p.write_text(source, encoding="utf-8")
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""
    assert rec["missing_tables"] == expected_tables
    if expected_prefix == "[missing_impl]":
        assert "pandas.read_sql_table" in rec["reason"]
        assert not any(e["category"] == "dynamic_unresolved" for e in rec["evidence"])


@pytest.mark.parametrize(
    ("sql", "expected_prefix", "expected_tables", "expected_fields", "duckdb_mode"),
    [
        # SF-B2: TABLE [schema.]rel (unapproved table exists in DuckDB but is absent from capability manifest)
        pytest.param(
            "TABLE secret_unapproved_table",
            "[missing_data]", ["main.secret_unapproved_table"], {}, "ok_nonempty",
            id="sf_b2_table_unapproved_blocked",
        ),
        pytest.param(
            "TABLE market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="sf_b2_table_registered_native",
        ),
        pytest.param(
            "TABLE main.market_bars_1d LIMIT 5",
            "", [], {}, "ok_nonempty",
            id="sf_b2_table_qualified_limit_native",
        ),
        # SF-B3: Unsupported non-SELECT/WITH/TABLE/VALUES statements (legal in DuckDB, fail-closed in scanner)
        pytest.param("DESCRIBE market_bars_1d", "[dynamic_unresolved]", [], {}, "ok_nonempty", id="sf_b3_describe"),
        pytest.param("SUMMARIZE market_bars_1d", "[dynamic_unresolved]", [], {}, "ok_nonempty", id="sf_b3_summarize"),
        pytest.param("SHOW TABLES", "[dynamic_unresolved]", [], {}, "ok_nonempty", id="sf_b3_show_tables"),
        pytest.param("PRAGMA version", "[dynamic_unresolved]", [], {}, "ok_nonempty", id="sf_b3_pragma"),
        pytest.param("COPY market_bars_1d TO '{output}'", "[dynamic_unresolved]", [], {}, "ok_nonempty", id="sf_b3_copy"),
        pytest.param("ATTACH '{attach_db}'", "[dynamic_unresolved]", [], {}, "ok", id="sf_b3_attach"),
        pytest.param("EXPORT DATABASE '{export_dir}'", "[dynamic_unresolved]", [], {}, "ok", id="sf_b3_export"),
        pytest.param("secret_unapproved_table", "[dynamic_unresolved]", [], {}, "err", id="sf_b3_bare_ident"),
        # SF-B5 + R1 P1-1: Unknown qualifier vs struct_col.field vs schema-qualified function + FROM (VALUES ...)
        pytest.param(
            "SELECT ghost_alias.bad_col FROM market_bars_1d m",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="sf_b5_unknown_qualifier_blocked",
        ),
        pytest.param(
            "SELECT main.abs(close) FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="r1_p1_1_qualified_function_native",
        ),
        pytest.param(
            'SELECT main."abs"(close) FROM market_bars_1d',
            "", [], {}, "ok_nonempty",
            id="r1_p1_1_quoted_qualified_function_native",
        ),
        pytest.param(
            "SELECT main.abs(bad_col) FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["bad_col"]}, "binder_err",
            id="r1_p1_1_qualified_function_missing_arg_blocked",
        ),
        pytest.param(
            "WITH s AS (SELECT {'field': 1} AS struct_col) SELECT struct_col.field FROM s",
            "", [], {}, "ok_nonempty",
            id="sf_b5_struct_col_field_native",
        ),
        pytest.param(
            "SELECT bad_col FROM (VALUES (1, 2)) AS t(c1, c2)",
            "[missing_data]", [], {"__subq_0": ["bad_col"]}, "binder_err",
            id="sf_b5_values_bad_col_blocked",
        ),
        pytest.param(
            "SELECT c1, c2 FROM (VALUES (1, 2), (3, 4)) AS t(c1, c2)",
            "", [], {}, "ok_nonempty",
            id="sf_b5_values_valid_cols_native",
        ),
        # SF-B6: Top-level ORDER BY / LIMIT / OFFSET on UNION / INTERSECT / EXCEPT
        pytest.param(
            "SELECT close AS v FROM market_bars_1d UNION ALL SELECT open FROM market_bars_1d ORDER BY v LIMIT 10",
            "", [], {}, "ok_nonempty",
            id="sf_b6_union_order_by_first_alias_native",
        ),
        pytest.param(
            "SELECT close AS v FROM market_bars_1d UNION ALL SELECT open FROM market_bars_1d ORDER BY 1 DESC LIMIT 10",
            "", [], {}, "ok_nonempty",
            id="sf_b6_union_order_by_position_native",
        ),
        pytest.param(
            "SELECT close AS v FROM market_bars_1d UNION ALL SELECT open FROM market_bars_1d ORDER BY 2 DESC LIMIT 10",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="sf_b6_union_order_by_oob_position_blocked",
        ),
        pytest.param(
            "SELECT close AS v FROM market_bars_1d UNION ALL SELECT open FROM market_bars_1d ORDER BY volume LIMIT 10",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="sf_b6_union_order_by_hidden_col_blocked",
        ),
        pytest.param(
            "SELECT close AS v FROM market_bars_1d INTERSECT SELECT open FROM market_bars_1d ORDER BY v LIMIT 10",
            "", [], {}, "ok",
            id="sf_b6_intersect_order_by_v_native",
        ),
        pytest.param(
            "SELECT close AS v FROM market_bars_1d EXCEPT SELECT open FROM market_bars_1d ORDER BY volume LIMIT 10",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="sf_b6_except_order_by_volume_blocked",
        ),
        # SF-B7 + R1 P1-2: Derived table column alias list AS t(a, b) + order preservation through star expansion
        pytest.param(
            "SELECT a, b FROM (SELECT close, open FROM market_bars_1d) AS t(a, b)",
            "", [], {}, "ok_nonempty",
            id="sf_b7_derived_col_aliases_native",
        ),
        pytest.param(
            "SELECT a, b FROM (SELECT close, open FROM market_bars_1d) t(a, b)",
            "", [], {}, "ok_nonempty",
            id="sf_b7_derived_col_aliases_no_as_native",
        ),
        pytest.param(
            "SELECT close FROM (SELECT s.* FROM (SELECT open, close FROM market_bars_1d) AS s) AS t(a)",
            "", [], {}, "ok_nonempty",
            id="r1_p1_2_derived_star_order_partial_alias_native",
        ),
        pytest.param(
            "SELECT open FROM (SELECT s.* FROM (SELECT open, close FROM market_bars_1d) AS s) AS t(a)",
            "[missing_data]", [], {"__subq_1": ["open"]}, "binder_err",
            id="r1_p1_2_derived_star_order_renamed_col_blocked",
        ),
        pytest.param(
            "SELECT close FROM (SELECT close, open FROM market_bars_1d) AS t(a, b)",
            "[missing_data]", [], {"__subq_0": ["close"]}, "binder_err",
            id="sf_b7_derived_old_col_blocked_no_phys_origin",
        ),
        pytest.param(
            "SELECT bad_col FROM (SELECT close, open FROM market_bars_1d) AS t(a, b)",
            "[missing_data]", [], {"__subq_0": ["bad_col"]}, "binder_err",
            id="sf_b7_derived_missing_col_no_phys_origin",
        ),
        pytest.param(
            "SELECT a, b, c FROM (SELECT close, open FROM market_bars_1d) AS t(a, b, c)",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="sf_b7_derived_too_many_aliases_blocked",
        ),
        # SF-B8: NATURAL JOIN vs JOIN ON / CROSS JOIN
        pytest.param(
            "SELECT close FROM market_bars_1d a NATURAL JOIN market_bars_1d b",
            "", [], {}, "ok_nonempty",
            id="sf_b8_natural_join_native",
        ),
        pytest.param(
            "SELECT instrument_id, close FROM market_bars_1d a NATURAL LEFT JOIN equity_valuation_1d v",
            "", [], {}, "ok_nonempty",
            id="sf_b8_natural_left_join_native",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d a JOIN market_bars_1d b ON a.instrument_id = b.instrument_id",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="sf_b8_join_on_ambiguous_blocked",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d a CROSS JOIN market_bars_1d b",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="sf_b8_cross_join_ambiguous_blocked",
        ),
        # NERE-3533 CB-2: 3-part & 4-part schema.table.col qualified chains
        pytest.param(
            "SELECT main.market_bars_1d.bad_col FROM main.market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["bad_col"]}, "binder_err",
            id="nere3533_cb2_three_part_missing_col_blocked",
        ),
        pytest.param(
            "SELECT main.market_bars_1d.close FROM main.market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3533_cb2_three_part_valid_col_native",
        ),
        pytest.param(
            "SELECT main.market_bars_1d.bad_struct.field FROM main.market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["bad_struct"]}, "binder_err",
            id="nere3533_cb2_four_part_missing_struct_col_blocked",
        ),
        pytest.param(
            "SELECT main.market_bars_1d.bad_col FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["bad_col"]}, "binder_err",
            id="nere3533_cb2_three_part_unqualified_from_missing_col_blocked",
        ),
        pytest.param(
            "SELECT MAIN.MARKET_BARS_1D.close FROM main.market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3533_r1_p1_1_three_part_upper_case_qualifier_native",
        ),
        pytest.param(
            "SELECT MAIN.MARKET_BARS_1D.bad_col FROM main.market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["bad_col"]}, "binder_err",
            id="nere3533_r1_p1_1_three_part_upper_case_missing_col_blocked",
        ),
        # NERE-3533 CB-4: derived table partial column aliases with unordered SELECT * & unnamed exprs
        pytest.param(
            "SELECT t.close FROM (SELECT * FROM market_bars_1d) AS t(a)",
            "", [], {}, "ok_nonempty",
            id="nere3533_cb4_partial_alias_unordered_star_keeps_close_native",
        ),
        pytest.param(
            "SELECT t.a, t.close FROM (SELECT 1, close FROM market_bars_1d) AS t(a)",
            "", [], {}, "ok_nonempty",
            id="nere3533_cb4_partial_alias_unnamed_first_expr_keeps_close_native",
        ),
        pytest.param(
            "SELECT t.a, t.bad_col FROM (SELECT 1, close FROM market_bars_1d) AS t(a)",
            "[missing_data]", [], {"__subq_0": ["bad_col"]}, "binder_err",
            id="nere3533_cb4_partial_alias_unnamed_first_expr_blocks_bad_col",
        ),
        pytest.param(
            "SELECT t.a, t.b, t.c FROM (SELECT 1, close FROM market_bars_1d) AS t(a, b, c)",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="nere3533_cb4_unnamed_expr_too_many_aliases_blocked",
        ),
        pytest.param(
            "SELECT t.close FROM (SELECT close, open FROM market_bars_1d) AS t(a)",
            "[missing_data]", [], {"__subq_0": ["close"]}, "binder_err",
            id="nere3533_cb4_ordered_partial_alias_still_blocks_renamed_first_col",
        ),
        pytest.param(
            "SELECT close + 1 FROM market_bars_1d UNION ALL SELECT open FROM market_bars_1d ORDER BY 99",
            "[dynamic_unresolved]", [], {}, "binder_err",
            id="nere3533_cb4_set_op_unnamed_order_by_oob_position_blocked",
        ),
    ],
)
def test_nere3523_sql_syntax_boundaries_and_duckdb_parity(
    tmp_path: Path,
    sql: str,
    expected_prefix: str,
    expected_tables: list[str],
    expected_fields: dict[str, list[str]],
    duckdb_mode: str,
) -> None:
    """NERE-3523 SF-B2, SF-B3, SF-B5..SF-B8: SQL syntax boundaries verified with DuckDB execution parity."""
    import duckdb

    sql = (
        sql.replace("{output}", (tmp_path / "out.parquet").as_posix().replace("'", "''"))
        .replace("{attach_db}", (tmp_path / "other.duckdb").as_posix().replace("'", "''"))
        .replace("{export_dir}", (tmp_path / "export_dir").as_posix().replace("'", "''"))
    )
    with duckdb.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE market_bars_1d AS "
            "SELECT '000001.XSHE' AS instrument_id, 10.0 AS close, 9.0 AS open, 100.0 AS volume"
        )
        db.execute("CREATE TABLE equity_valuation_1d AS SELECT '000001.XSHE' AS instrument_id, 15.0 AS pe_ratio")
        db.execute("CREATE TABLE secret_unapproved_table AS SELECT 7 AS sample")
        if duckdb_mode == "ok_nonempty":
            assert db.execute(sql).fetchall()
        elif duckdb_mode == "ok":
            assert db.execute(sql).fetchall() is not None
        elif duckdb_mode == "binder_err":
            with pytest.raises(duckdb.BinderException):
                db.execute(sql).fetchall()
        else:
            with pytest.raises(duckdb.Error):
                db.execute(sql).fetchall()

    p = tmp_path / "sql_boundary_factor.py"
    p.write_text(
        f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""
    assert rec["missing_tables"] == expected_tables
    assert rec["missing_fields"] == expected_fields
    if "AS t(" in sql and expected_prefix:
        assert "main.market_bars_1d" not in rec["missing_fields"]


@pytest.mark.parametrize("op", ["UNION ALL", "INTERSECT", "EXCEPT"])
@pytest.mark.parametrize("order_col", ["volume", "missing_col"])
def test_nere3523_set_op_branch_order_parity(tmp_path: Path, op: str, order_col: str) -> None:
    """NERE-3523 SF-B6 / R1 P1-4: parenthesized branch ORDER BY stays scoped per branch across all set ops."""
    import duckdb

    sql = (
        f"(SELECT close FROM market_bars_1d ORDER BY {order_col} LIMIT 1) "
        f"{op} (SELECT open FROM market_bars_1d ORDER BY volume LIMIT 1)"
    )
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE market_bars_1d AS SELECT 10 AS close, 9 AS open, 100 AS volume")
        if order_col == "missing_col":
            with pytest.raises(duckdb.BinderException):
                db.execute(sql)
        else:
            expected_rows = [(10,), (9,)] if op == "UNION ALL" else ([] if op == "INTERSECT" else [(10,)])
            assert db.execute(sql).fetchall() == expected_rows

    p = tmp_path / "set_op_branch_order.py"
    p.write_text(
        f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None
    if order_col == "missing_col":
        assert rec["verdict"] == "blocked"
        assert rec["missing_fields"] == {"main.market_bars_1d": ["missing_col"]}
    else:
        assert rec["verdict"] == "native", rec


@pytest.mark.parametrize(
    ("sql", "expected_prefix", "expected_rows"),
    [
        pytest.param(
            "SELECT u.z FROM (SELECT * FROM (SELECT * FROM market_bars_1d) AS t(a)) AS u(x,y,z)",
            "[dynamic_unresolved]", None,
            id="nere3533_r1_p1_2_nested_star_partial_alias_preserves_width",
        ),
        pytest.param(
            "SELECT u.marker FROM (SELECT * FROM (SELECT 1 AS marker, * FROM market_bars_1d) AS s) AS u(a)",
            "[missing_data]", None,
            id="nere3533_r1_p1_2_nested_star_preserves_leading_position",
        ),
        pytest.param(
            "SELECT u.a FROM (SELECT * FROM (SELECT * FROM market_bars_1d) AS t(a)) AS u(x)",
            "[missing_data]", None,
            id="nere3533_r1_p1_2_nested_star_renames_prior_alias_position",
        ),
        pytest.param(
            "SELECT u.a, u.close FROM (SELECT * FROM (SELECT 1 AS marker, * FROM market_bars_1d) AS s) AS u(a)",
            "", [(1, 10.0)],
            id="nere3533_r1_p1_2_nested_star_renamed_leading_keeps_star_cols_native",
        ),
    ],
)
def test_nere3533_nested_star_projection_shape_parity(
    tmp_path: Path, sql: str, expected_prefix: str, expected_rows: list[tuple[object, ...]] | None,
) -> None:
    """NERE-3533 R1 P1-2: nested SELECT * preserves exact width, known positions, and candidate columns."""
    from dataclasses import replace
    import duckdb

    cap = replace(load_capability(), tables={"main.market_bars_1d": frozenset({"instrument_id", "close"})})
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE market_bars_1d AS SELECT 'sample' AS instrument_id, 10.0 AS close")
        if expected_rows is None:
            with pytest.raises(duckdb.BinderException):
                db.execute(sql)
        else:
            assert db.execute(sql).fetchall() == expected_rows

    factor = tmp_path / "nested_star_factor.py"
    factor.write_text(
        f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(factor, cap, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""


@pytest.mark.parametrize(
    ("source", "expected_rows", "expected_prefix"),
    [
        pytest.param(
            "from other_pkg import helper\nclass F(FactorBase):\n    def load(self):\n"
            "        bag = [self.conn]\n        return helper('SELECT * FROM secret', bag[0])\n",
            [(42,)], "[dynamic_unresolved]",
            id="nere3533_cb3_parity_bag_helper",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        bag = [self.conn]\n        return funcs[0]('SELECT * FROM secret', bag[0])\n",
            [(42,)], "[dynamic_unresolved]",
            id="nere3533_cb3_parity_bag_funcs",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        c, _ = self.conn, 1\n        return c.table('secret').fetchall()\n",
            [(42,)], "[dynamic_unresolved]",
            id="nere3533_cb3_parity_tuple_unpack",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        d = {'c': self.conn}\n        return d['c'].table('secret').fetchall()\n",
            [(42,)], "[dynamic_unresolved]",
            id="nere3533_cb3_parity_dict_container",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self, flag=True):\n"
            "        c = self.conn if flag else None\n        return c.table('secret').fetchall()\n",
            [(42,)], "[dynamic_unresolved]",
            id="nere3533_cb3_parity_ifexp",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        c = self.conn\n        return c.execute('SELECT close FROM market_bars_1d').fetchall()\n",
            [(10.0,)], "",
            id="nere3533_cb3_parity_direct_alias_native",
        ),
    ],
)
def test_nere3533_cb3_connection_tracking_duckdb_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    expected_rows: list[tuple[object, ...]],
    expected_prefix: str,
) -> None:
    """NERE-3533 R1 P1-3: CB-3 bypass paths and direct alias control verified against real DuckDB :memory:."""
    import types
    import duckdb

    def _run_sql(sql: str, con: duckdb.DuckDBPyConnection) -> list[tuple[object, ...]]:
        return con.execute(sql).fetchall()

    monkeypatch.setitem(sys.modules, "other_pkg", types.SimpleNamespace(helper=_run_sql))
    factor = tmp_path / "cb3_parity_factor.py"
    factor.write_text(source, encoding="utf-8")

    ns: dict[str, object] = {"FactorBase": object, "funcs": [_run_sql]}
    exec(source, ns)
    instance = ns["F"]()  # type: ignore[operator]
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE market_bars_1d AS SELECT 10.0 AS close")
        db.execute("CREATE TABLE secret AS SELECT 42 AS val")
        instance.conn = db
        assert instance.load() == expected_rows

    rec, _ = scan_file(factor, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""


# ---------------------------------------------------------------------------
# NERE-3548: #12 AST connection-tracking bypass closure & #15 DuckDB SQL fidelity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("source", "expected_prefix", "expected_tables"),
    [
        # #12 bypasses: BoolOp, NamedExpr, short-circuit taint preservation, comps, BinOp/AugAssign, attrs, Match, closures, getattr
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        c = None or self.conn\n        return c.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_boolop_alias",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        return (None or self.conn).table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_boolop_inline_call",
        ),
        pytest.param(
            "from other_pkg import helper\nclass F(FactorBase):\n    def load(self, flag=True):\n"
            "        return helper('SELECT * FROM secret', flag and self.conn)\n",
            "[dynamic_unresolved]", [], id="nere3548_12_boolop_helper_arg",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        if (c := self.conn):\n            return c.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_walrus_if_table",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        return (c := self.conn).table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_walrus_inline_table",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        with (c := self.conn):\n            c.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_walrus_with_table",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        c = self.conn\n        _ = False and (c := 1)\n        return c.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_shortcircuit_walrus_preserves_taint",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        return [c.table('secret') for c in [self.conn]]\n",
            "[dynamic_unresolved]", [], id="nere3548_12_listcomp_iter_taint",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        _ = [w := c for c in [self.conn]]\n        return w.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_listcomp_pep572_walrus_leak",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        bag = [None] + [self.conn]\n        return bag[1].table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_binop_list_concat",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        bag = []\n        bag += [self.conn]\n        return bag[0].table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_augassign_list",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        d = {}\n        d |= {'c': self.conn}\n        return d['c'].table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_augassign_dict_union",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        self._c = self.conn\n        return self._c.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_self_attr_alias",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self, obj):\n"
            "        obj.c = self.conn\n        return obj.c.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_obj_attr_alias",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        match self.conn:\n            case c:\n                return c.table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_match_as_capture",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        match [self.conn]:\n            case [*rest]:\n                return rest[0].table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_match_star_capture",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        match {'c': self.conn}:\n            case {**rest}:\n                return rest['c'].table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_match_mapping_rest",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        def inner():\n            c2 = self.conn\n            return c2.table('secret')\n"
            "        return inner()\n",
            "[dynamic_unresolved]", [], id="nere3548_12_nested_closure",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        fn = lambda c=self.conn: c.table('secret')\n        return fn()\n",
            "[dynamic_unresolved]", [], id="nere3548_12_lambda_default_conn",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        return getattr(self, 'conn').table('secret')\n",
            "[dynamic_unresolved]", [], id="nere3548_12_getattr_self_conn_table",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        if (c := self.conn):\n            return c.execute('SELECT * FROM secret')\n",
            "[missing_data]", ["main.secret"], id="nere3548_12_walrus_if_execute_missing_data",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        return (c := self.conn).execute('SELECT * FROM secret')\n",
            "[missing_data]", ["main.secret"], id="nere3548_12_walrus_inline_execute_missing_data",
        ),
        # #12 positive controls: must remain native
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        if (c := self.conn):\n            return c.execute('SELECT close FROM market_bars_1d')\n",
            "", [], id="nere3548_12_pos_walrus_if_native",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        return (c := self.conn).execute('SELECT close FROM market_bars_1d')\n",
            "", [], id="nere3548_12_pos_walrus_inline_native",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        res = self.conn.execute('SELECT close FROM market_bars_1d')\n        return res.fetchdf()\n",
            "", [], id="nere3548_12_pos_execute_result_fetchdf_native",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        flag = self.conn is not None\n        return helper(flag)\n",
            "", [], id="nere3548_12_pos_compare_is_not_none_native",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        self._c = self.conn\n        return getattr(self, 'window', 20)\n",
            "", [], id="nere3548_12_pos_getattr_window_and_self_attr_isolation_native",
        ),
        # Gate 1 R1 P1-2: lexical shadowing in lambda parameters and comprehension targets
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        c = self.conn\n        fn = lambda c: c + 1\n        return fn(1)\n",
            "", [], id="lambda_parameter_shadows_outer_name",
        ),
        pytest.param(
            "class F(FactorBase):\n    def load(self):\n"
            "        c = self.conn\n        values = [c + 1 for c in [1]]\n"
            "        return sum(values)\n",
            "", [], id="comprehension_target_shadows_outer_name",
        ),
    ],
)
def test_nere3548_ast_connection_tracking_hardening(
    tmp_path: Path, source: str, expected_prefix: str, expected_tables: list[str],
) -> None:
    """NERE-3548 #12: AST connection-tracking bypasses fail closed while safe native patterns stay native."""
    p = tmp_path / "conn_track_factor.py"
    p.write_text(source, encoding="utf-8")
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""
    assert rec["missing_tables"] == expected_tables


@pytest.mark.parametrize(
    ("sql", "expected_prefix", "expected_tables", "expected_fields", "duckdb_mode"),
    [
        # #15a: Depth-0 clause splitting, QUALIFY, and SELECT DISTINCT ON (...)
        pytest.param(
            "SELECT close FROM market_bars_1d QUALIFY row_number() OVER (ORDER BY close) = 1 AND missing_x > 0",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_x"]}, "binder_err",
            id="nere3548_15a_qualify_missing_col_blocked",
        ),
        pytest.param(
            "SELECT close, row_number() OVER (ORDER BY close) AS rn FROM market_bars_1d QUALIFY rn = 1",
            "", [], {}, "ok_nonempty",
            id="nere3548_15a_qualify_select_alias_native",
        ),
        pytest.param(
            "SELECT DISTINCT ON (instrument_id) instrument_id, close FROM market_bars_1d ORDER BY instrument_id, close DESC",
            "", [], {}, "ok_nonempty",
            id="nere3548_15a_select_distinct_on_native",
        ),
        pytest.param(
            "SELECT DISTINCT ON (missing_key) instrument_id, close FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_key"]}, "binder_err",
            id="nere3548_15a_select_distinct_on_missing_col_blocked",
        ),
        # #15b: 3-part catalog.schema.table & 4-part catalog.schema.table.col
        pytest.param(
            "SELECT close FROM memory.main.market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15b_three_part_from_native",
        ),
        pytest.param(
            "SELECT memory.main.market_bars_1d.close FROM memory.main.market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15b_four_part_col_native",
        ),
        pytest.param(
            "TABLE memory.main.market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15b_table_stmt_three_part_native",
        ),
        pytest.param(
            "SELECT memory.main.market_bars_1d.missing_x FROM memory.main.market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_x"]}, "binder_err",
            id="nere3548_15b_four_part_missing_col_blocked",
        ),
        pytest.param(
            "SELECT close FROM memory.main.secret_table",
            "[missing_data]", ["main.secret_table"], {}, "ok_nonempty",
            id="nere3548_15b_three_part_secret_table_blocked",
        ),
        pytest.param(
            "WITH c AS (SELECT market_bars_1d.* FROM memory.main.market_bars_1d) SELECT close FROM c",
            "", [], {}, "ok_nonempty",
            id="nere3548_15b_qual_star_from_three_part_cte_native",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d GROUP BY missing_grp",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_grp"]}, "binder_err",
            id="nere3548_15a_group_by_missing_col_blocked",
        ),
        # #15c: SELECT * EXCLUDE (...) / REPLACE (...)
        pytest.param(
            "SELECT * EXCLUDE volume FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15c_star_exclude_bare_native",
        ),
        pytest.param(
            "SELECT * EXCLUDE (volume, open) REPLACE (close * 2 AS close) FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15c_star_exclude_replace_native",
        ),
        pytest.param(
            "WITH c AS (SELECT * EXCLUDE (volume) FROM market_bars_1d) SELECT close FROM c",
            "", [], {}, "ok_nonempty",
            id="nere3548_15c_cte_star_exclude_keeps_close_native",
        ),
        pytest.param(
            "WITH c AS (SELECT * EXCLUDE (volume) FROM market_bars_1d) SELECT volume FROM c",
            "[missing_data]", [], {"c": ["volume"]}, "binder_err",
            id="nere3548_15c_cte_star_exclude_drops_volume_blocked",
        ),
        pytest.param(
            "SELECT * EXCLUDE (missing_x) FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_x"]}, "binder_err",
            id="nere3548_15c_star_exclude_missing_col_blocked",
        ),
        pytest.param(
            "SELECT * REPLACE (missing_x * 2 AS close) FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_x"]}, "binder_err",
            id="nere3548_15c_star_replace_expr_missing_col_blocked",
        ),
        pytest.param(
            "SELECT * REPLACE (close * 2 AS missing_x) FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_x"]}, "binder_err",
            id="nere3548_15c_star_replace_target_missing_col_blocked",
        ),
        pytest.param(
            "SELECT * EXCLUDE (close) REPLACE (1 AS close) FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["close"]}, "err",
            id="nere3548_15c_star_replace_excluded_col_blocked",
        ),
        pytest.param(
            "SELECT * REPLACE (close * 2 AS close) EXCLUDE (volume) FROM market_bars_1d",
            "[dynamic_unresolved]", [], {}, "err",
            id="nere3548_15c_star_replace_before_exclude_fail_closed",
        ),
        # #15d: Named WINDOW w AS (...) + inheritance + window frame keywords
        pytest.param(
            "SELECT sum(close) OVER w FROM market_bars_1d WINDOW w AS (PARTITION BY instrument_id ORDER BY close)",
            "", [], {}, "ok_nonempty",
            id="nere3548_15d_named_window_native",
        ),
        pytest.param(
            "SELECT sum(close) OVER w2 FROM market_bars_1d "
            "WINDOW w1 AS (PARTITION BY instrument_id), w2 AS (w1 ORDER BY close ROWS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE TIES)",
            "", [], {}, "ok_nonempty",
            id="nere3548_15d_named_window_inherit_and_frame_kw_native",
        ),
        pytest.param(
            "SELECT sum(close) OVER w FROM market_bars_1d WINDOW w AS (PARTITION BY missing_part)",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_part"]}, "binder_err",
            id="nere3548_15d_named_window_missing_part_blocked",
        ),
        pytest.param(
            "SELECT sum(close) OVER w_missing FROM market_bars_1d WINDOW w AS (PARTITION BY instrument_id)",
            "[missing_data]", [], {"main.market_bars_1d": ["w_missing"]}, "err",
            id="nere3548_15d_undeclared_over_window_blocked",
        ),
        pytest.param(
            "SELECT w + sum(close) OVER w FROM market_bars_1d WINDOW w AS (PARTITION BY instrument_id)",
            "[missing_data]", [], {"main.market_bars_1d": ["w"]}, "binder_err",
            id="nere3548_15d_bare_window_name_as_col_blocked",
        ),
        pytest.param(
            "SELECT sum(close) OVER w FROM market_bars_1d WINDOW w (PARTITION BY instrument_id)",
            "[dynamic_unresolved]", [], {}, "err",
            id="nere3548_15d_malformed_window_fail_closed",
        ),
        # #15e: DuckDB list lambdas (arrow & LAMBDA keyword) vs JSON ->
        pytest.param(
            "SELECT list_transform([1, 2], x -> x + close) FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15e_lambda_single_param_native",
        ),
        pytest.param(
            "SELECT list_transform([1, 2], (x, i) -> x + i + close) FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15e_lambda_multi_param_native",
        ),
        pytest.param(
            "SELECT list_transform([[1, 2]], xs -> list_transform(xs, x -> x + close)) FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15e_lambda_nested_native",
        ),
        pytest.param(
            "SELECT close FROM market_bars_1d WHERE list_bool_or(list_transform([1, 2], x -> x > close))",
            "", [], {}, "ok",
            id="nere3548_15e_lambda_in_where_native",
        ),
        pytest.param(
            "SELECT list_transform([1, 2], lambda x: x + close) FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15e_lambda_keyword_syntax_native",
        ),
        pytest.param(
            "SELECT list_transform([{'a': 1}], x -> x.a + close) FROM market_bars_1d",
            "", [], {}, "ok_nonempty",
            id="nere3548_15e_lambda_struct_param_field_native",
        ),
        pytest.param(
            "SELECT list_transform([1, 2], x -> x + missing_y) FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_y"]}, "binder_err",
            id="nere3548_15e_lambda_missing_free_var_blocked",
        ),
        pytest.param(
            "SELECT list_transform([1, 2], x -> x + close) + x FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["x"]}, "binder_err",
            id="nere3548_15e_lambda_param_out_of_scope_blocked",
        ),
        pytest.param(
            "SELECT list_transform([1, 2], x -> b.x + x) FROM market_bars_1d b",
            "[missing_data]", [], {"main.market_bars_1d": ["x"]}, "binder_err",
            id="nere3548_15e_lambda_qualified_table_col_not_shadowed_blocked",
        ),
        pytest.param(
            "SELECT length(missing_col -> 'a') FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_col"]}, "binder_err",
            id="nere3548_15e_non_lambda_json_arrow_checked_blocked",
        ),
        pytest.param(
            "SELECT list_transform(missing_col -> 'a', x -> x + close) FROM market_bars_1d",
            "[missing_data]", [], {"main.market_bars_1d": ["missing_col"]}, "binder_err",
            id="nere3548_15e_lambda_first_arg_json_arrow_not_erased_blocked",
        ),
        # Gate 1 R1 P1-3, P1-4, P1-5: qualified/quoted EXCLUDE, JOIN CTE star projection, quoted WINDOW/lambda params, dotted ws
        pytest.param(
            "SELECT * EXCLUDE (a.volume) FROM market_bars_1d a",
            "", [], {}, "ok_nonempty", id="exclude_qualified_column",
        ),
        pytest.param(
            'WITH c AS (SELECT close, volume AS "date" FROM market_bars_1d) '
            'SELECT * EXCLUDE ("date") FROM c',
            "", [], {}, "ok_nonempty", id="exclude_quoted_column",
        ),
        pytest.param(
            "WITH c AS (SELECT * EXCLUDE (volume) FROM market_bars_1d "
            "JOIN (SELECT 10 AS close, 2 AS measure) r USING (close)) "
            "SELECT close, measure FROM c",
            "", [], {}, "ok_nonempty", id="cte_exclude_after_using_join",
        ),
        pytest.param(
            'SELECT sum(close) OVER "order" FROM market_bars_1d '
            'WINDOW "order" AS (ORDER BY close)',
            "", [], {}, "ok_nonempty", id="named_window_quoted_identifier",
        ),
        pytest.param(
            'SELECT list_transform([1, 2], lambda "order": "order" + close) '
            'FROM market_bars_1d',
            "", [], {}, "ok_nonempty", id="lambda_quoted_parameter",
        ),
        pytest.param(
            "SELECT list_transform([{'a': 1}], x -> x . a + close) FROM market_bars_1d",
            "", [], {}, "ok_nonempty", id="lambda_field_with_dot_whitespace",
        ),
    ],
)
def test_nere3548_duckdb_sql_fidelity_and_parity(
    tmp_path: Path,
    sql: str,
    expected_prefix: str,
    expected_tables: list[str],
    expected_fields: dict[str, list[str]],
    duckdb_mode: str,
) -> None:
    """NERE-3548 #15: QUALIFY, 3-part tables, * EXCLUDE/REPLACE, WINDOW w, and list lambdas with DuckDB parity."""
    import duckdb

    with duckdb.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE market_bars_1d AS "
            "SELECT '000001.XSHE' AS instrument_id, 10.0 AS close, 9.0 AS open, 100.0 AS volume"
        )
        db.execute("CREATE TABLE secret_table AS SELECT 1 AS close")
        if duckdb_mode == "ok_nonempty":
            assert db.execute(sql).fetchall()
        elif duckdb_mode == "ok":
            assert db.execute(sql).fetchall() is not None
        elif duckdb_mode == "binder_err":
            with pytest.raises(duckdb.BinderException):
                db.execute(sql).fetchall()
        else:
            with pytest.raises(duckdb.Error):
                db.execute(sql).fetchall()

    p = tmp_path / "sql_fidelity_factor.py"
    p.write_text(
        f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(p, root_dir=tmp_path)
    assert rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""
    assert rec["missing_tables"] == expected_tables
    assert rec["missing_fields"] == expected_fields


def test_nere3548_star_exclude_derived_alias_width_parity(tmp_path: Path) -> None:
    """NERE-3548 #15c: SELECT * EXCLUDE accurately narrows derived-table projection width for AS t(a, b)."""
    from dataclasses import replace
    import duckdb

    cap = replace(load_capability(), tables={"main.market_bars_1d": frozenset({"instrument_id", "close", "volume"})})
    ok_sql = "SELECT a, b FROM (SELECT * EXCLUDE (volume) FROM market_bars_1d) AS t(a, b)"
    oob_sql = "SELECT a, b, c FROM (SELECT * EXCLUDE (volume) FROM market_bars_1d) AS t(a, b, c)"
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE market_bars_1d AS SELECT '000001.XSHE' AS instrument_id, 10.0 AS close, 100.0 AS volume")
        assert db.execute(ok_sql).fetchall() == [("000001.XSHE", 10.0)]
        with pytest.raises(duckdb.BinderException):
            db.execute(oob_sql).fetchall()

    for name, sql, expect_blocked in (("ok.py", ok_sql, False), ("oob.py", oob_sql, True)):
        p = tmp_path / name
        p.write_text(f"class F(FactorBase):\n    def load(self): return self.conn.execute({sql!r})\n", encoding="utf-8")
        rec, _ = scan_file(p, cap, root_dir=tmp_path)
        assert rec is not None
        if expect_blocked:
            assert rec["verdict"] == "blocked" and rec["reason"].startswith("[dynamic_unresolved]"), rec
        else:
            assert rec["verdict"] == "native", rec


def test_nested_function_reads_computed_panel_column(tmp_path: Path) -> None:
    """Gate 1 R1 P1-1: nested closure inherits visible outer assigned panel columns while keeping inner writes isolated."""
    path = tmp_path / "factor.py"
    path.write_text(
        'class F(FactorBase):\n'
        '    def calculate_factor(self, data):\n'
        '        data["signal"] = data["close"] * 2\n'
        '        def extract():\n'
        '            return data["signal"]\n'
        '        return extract()\n',
        encoding="utf-8",
    )
    rec, _ = scan_file(path, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == "native", rec


# ---------------------------------------------------------------------------
# NERE-3557: Gate 2 CB-2 (closure write-back & late binding), CB-3 (catalog), CB-4 (self-join EXCLUDE)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("body", "expected_prefix"),
    [
        # CB-2 bypasses: outer mutable container, nonlocal, late-bound def/lambda, multi-hop
        pytest.param(
            'box = {}\n'
            '        def stash():\n'
            '            box["c"] = self.db_connection\n'
            '        stash()\n'
            '        box["c"].table("secret_table")',
            "[dynamic_unresolved]",
            id="nere3557_cb2_nested_def_outer_container_write",
        ),
        pytest.param(
            'c = None\n'
            '        def stash():\n'
            '            nonlocal c\n'
            '            c = self.db_connection\n'
            '        stash()\n'
            '        c.table("secret_table")',
            "[dynamic_unresolved]",
            id="nere3557_cb2_nested_def_nonlocal_write",
        ),
        pytest.param(
            'def helper():\n'
            '            return c.table("secret_table")\n'
            '        c = self.db_connection\n'
            '        helper()',
            "[dynamic_unresolved]",
            id="nere3557_cb2_late_bound_def_closure",
        ),
        pytest.param(
            'fn = lambda: c.table("secret_table")\n'
            '        c = self.db_connection\n'
            '        fn()',
            "[dynamic_unresolved]",
            id="nere3557_cb2_late_bound_lambda_closure",
        ),
        pytest.param(
            'def get_c():\n'
            '            return c\n'
            '        c = self.db_connection\n'
            '        get_c().table("secret_table")',
            "[dynamic_unresolved]",
            id="nere3557_cb2_late_bound_def_returns_conn",
        ),
        pytest.param(
            'fn = lambda: c\n'
            '        c = self.db_connection\n'
            '        fn().table("secret_table")',
            "[dynamic_unresolved]",
            id="nere3557_cb2_late_bound_lambda_returns_conn",
        ),
        pytest.param(
            'def stash():\n'
            '            box["c"] = self.db_connection\n'
            '        box = {}\n'
            '        stash()\n'
            '        box["c"].table("secret_table")',
            "[dynamic_unresolved]",
            id="nere3557_cb2_outer_box_reset_before_stash_call",
        ),
        pytest.param(
            'box = {}\n'
            '        def use_box():\n'
            '            return box["c"].table("secret_table")\n'
            '        def stash():\n'
            '            box["c"] = c\n'
            '        c = self.db_connection\n'
            '        stash()\n'
            '        use_box()',
            "[dynamic_unresolved]",
            id="nere3557_cb2_two_hop_late_bound_closures",
        ),
        pytest.param(
            'c = None\n'
            '        def mid():\n'
            '            def inner():\n'
            '                nonlocal c\n'
            '                c = self.db_connection\n'
            '            inner()\n'
            '        mid()\n'
            '        c.table("secret_table")',
            "[dynamic_unresolved]",
            id="nere3557_cb2_two_level_nested_nonlocal",
        ),
        pytest.param(
            'def helper():\n'
            '            return self._c.table("secret_table")\n'
            '        self._c = self.db_connection\n'
            '        helper()',
            "[dynamic_unresolved]",
            id="nere3557_cb2_late_bound_self_attr",
        ),
        # CB-2 positive controls: legitimate closures & lexical shadowing stay native
        pytest.param(
            'def helper():\n'
            '            return c.execute("SELECT close FROM market_bars_1d")\n'
            '        c = self.db_connection\n'
            '        helper()',
            "",
            id="nere3557_cb2_pos_late_bound_def_valid_sql_native",
        ),
        pytest.param(
            'fn = lambda: c.execute("SELECT close FROM market_bars_1d")\n'
            '        c = self.db_connection\n'
            '        fn()',
            "",
            id="nere3557_cb2_pos_late_bound_lambda_valid_sql_native",
        ),
        pytest.param(
            'def benign():\n'
            '            return x + 1\n'
            '        x = 2\n'
            '        benign()',
            "",
            id="nere3557_cb2_pos_benign_late_bound_var_native",
        ),
        pytest.param(
            'def benign():\n'
            '            return getattr(self, "window", 20)\n'
            '        c = self.db_connection\n'
            '        benign()',
            "",
            id="nere3557_cb2_pos_benign_self_window_native",
        ),
        pytest.param(
            'box = {"k": 1}\n'
            '        def inner():\n'
            '            box = {}\n'
            '            box["c"] = self.db_connection\n'
            '            return 1\n'
            '        inner()\n'
            '        _ = len(box)',
            "",
            id="nere3557_cb2_pos_local_shadow_container_no_leak_native",
        ),
        pytest.param(
            'c = None\n'
            '        def init():\n'
            '            nonlocal c\n'
            '            c = self.db_connection\n'
            '        init()\n'
            '        c.execute("SELECT close FROM market_bars_1d")',
            "",
            id="nere3557_cb2_pos_nonlocal_valid_sql_native",
        ),
        # Gate 1 R1 P1-1: nonlocal static tuple unpacking preserves direct connection type
        pytest.param(
            'c = None\n'
            '        def load():\n'
            '            nonlocal c\n'
            '            c, marker = (self.db_connection, 1)\n'
            '        load()\n'
            '        c.execute("SELECT close FROM market_bars_1d")',
            "",
            id="nere3557_r1_p1_1_nonlocal_unpacked_conn_valid_sql_native",
        ),
        pytest.param(
            'c = None\n'
            '        def load():\n'
            '            nonlocal c\n'
            '            c, marker = (self.db_connection, 1)\n'
            '        load()\n'
            '        c.table("secret_table")',
            "[dynamic_unresolved]",
            id="nere3557_r1_p1_1_nonlocal_unpacked_conn_table_blocked",
        ),
        pytest.param(
            'c = None\n'
            '        def load():\n'
            '            nonlocal c\n'
            '            c, marker = (self.db_connection, 1)\n'
            '        load()\n'
            '        c.execute("SELECT * FROM secret_table")',
            "[missing_data]",
            id="nere3557_r1_p1_1_nonlocal_unpacked_conn_missing_table_blocked",
        ),
    ],
)
def test_nere3557_cb2_closure_taint_and_late_binding(
    tmp_path: Path, body: str, expected_prefix: str,
) -> None:
    """NERE-3557 CB-2: nested closure outer/nonlocal writes and late binding fail closed without false positives."""
    p = tmp_path / "closure_factor.py"
    p.write_text(
        "from factors.base_factor import FactorBase\n"
        "class F(FactorBase):\n"
        f"    def calculate_factor(self, data):\n        {body}\n"
        "        return data['close']\n",
        encoding="utf-8",
    )
    rec, skip = scan_file(p, load_capability(), root_dir=tmp_path)
    assert skip is None and rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""


@pytest.mark.parametrize(
    ("sql", "expected_prefix", "expected_tables", "expected_fields", "duckdb_ok"),
    [
        # CB-3: unknown/external catalog rejected fail-closed; memory/temp allowed
        pytest.param(
            "SELECT close FROM secret_catalog.main.market_bars_1d",
            "[missing_data]", ["secret_catalog.main.market_bars_1d"], {}, False,
            id="nere3557_cb3_from_secret_catalog_rejected",
        ),
        pytest.param(
            "TABLE secret_catalog.main.market_bars_1d",
            "[missing_data]", ["secret_catalog.main.market_bars_1d"], {}, False,
            id="nere3557_cb3_table_stmt_secret_catalog_rejected",
        ),
        pytest.param(
            "SELECT close FROM private_ext.main.market_bars_1d",
            "[missing_data]", ["private_ext.main.market_bars_1d"], {}, False,
            id="nere3557_cb3_from_private_ext_catalog_rejected",
        ),
        pytest.param(
            "SELECT secret_catalog.main.market_bars_1d.close FROM market_bars_1d",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_cb3_four_part_unknown_catalog_col_rejected",
        ),
        pytest.param(
            "SELECT secret_catalog.main.market_bars_1d.* FROM market_bars_1d",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_cb3_star_unknown_catalog_qualifier_rejected",
        ),
        pytest.param(
            "SELECT * EXCLUDE (secret_catalog.main.market_bars_1d.volume) FROM market_bars_1d",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_cb3_exclude_unknown_catalog_qualifier_rejected",
        ),
        pytest.param(
            "SELECT close FROM memory.main.market_bars_1d",
            "", [], {}, True,
            id="nere3557_cb3_from_memory_catalog_native",
        ),
        pytest.param(
            "SELECT close FROM MEMORY.main.market_bars_1d",
            "", [], {}, True,
            id="nere3557_cb3_from_memory_catalog_uppercase_native",
        ),
        pytest.param(
            "TABLE memory.main.market_bars_1d",
            "", [], {}, True,
            id="nere3557_cb3_table_stmt_memory_catalog_native",
        ),
        pytest.param(
            "SELECT market_bars_1d.* FROM memory.main.market_bars_1d",
            "", [], {}, True,
            id="nere3557_cb3_star_from_memory_catalog_native",
        ),
        pytest.param(
            "SELECT close FROM temp.main.market_bars_1d",
            "", [], {}, True,
            id="nere3557_cb3_from_temp_catalog_native",
        ),
        # CB-4: self-join qualified EXCLUDE preserves other alias columns
        pytest.param(
            "SELECT volume FROM (SELECT * EXCLUDE (t.volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id "
            "AND t.timestamp_utc = u.timestamp_utc) s",
            "", [], {}, True,
            id="nere3557_cb4_self_join_exclude_t_volume_keeps_u_volume_native",
        ),
        pytest.param(
            "SELECT volume FROM (SELECT * EXCLUDE (t.volume, u.volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id) s",
            "[missing_data]", [], {"__subq_0": ["volume"]}, False,
            id="nere3557_cb4_self_join_exclude_both_volumes_missing_data",
        ),
        pytest.param(
            "SELECT volume FROM (SELECT t.* EXCLUDE (t.volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id) s",
            "[missing_data]", [], {"__subq_0": ["volume"]}, False,
            id="nere3557_cb4_self_join_t_star_exclude_t_volume_missing_data",
        ),
        pytest.param(
            "SELECT t.volume FROM (SELECT * EXCLUDE (t.volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id) s",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_cb4_self_join_outer_select_t_volume_blocked",
        ),
        pytest.param(
            "SELECT volume FROM (SELECT * EXCLUDE (volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id) s",
            "[missing_data]", [], {"__subq_0": ["volume"]}, False,
            id="nere3557_cb4_self_join_unqualified_exclude_drops_both",
        ),
        pytest.param(
            "SELECT volume FROM (SELECT t.* EXCLUDE (u.volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id) s",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_cb4_self_join_t_star_exclude_other_alias_rejected",
        ),
        pytest.param(
            "SELECT volume FROM (SELECT * EXCLUDE (t.volume) REPLACE (1 AS volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id) s",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_cb4_self_join_exclude_t_replace_same_col_rejected",
        ),
        pytest.param(
            "SELECT volume FROM (SELECT * EXCLUDE (t.volume, u.volume) REPLACE (1 AS volume) FROM market_bars_1d t "
            "JOIN market_bars_1d u ON t.instrument_id = u.instrument_id) s",
            "[dynamic_unresolved]", [], {"__subq_0": ["volume"]}, False,
            id="nere3557_cb4_self_join_exclude_both_replace_volume_rejected",
        ),
        # Gate 1 R1 P1-2: supported table-function alias qualified star stays native while unknown qualifiers stay rejected
        pytest.param(
            "SELECT r.* FROM range(2) AS r",
            "", [], {}, True,
            id="nere3557_r1_p1_2_range_alias_star_native",
        ),
        pytest.param(
            "SELECT u.* FROM unnest([1, 2]) AS u",
            "", [], {}, True,
            id="nere3557_r1_p1_2_unnest_alias_star_native",
        ),
        pytest.param(
            "SELECT range.* FROM range(2)",
            "", [], {}, True,
            id="nere3557_r1_p1_2_range_unaliased_star_native",
        ),
        pytest.param(
            "SELECT ghost.* FROM range(2) AS r",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_r1_p1_2_range_unknown_alias_star_rejected",
        ),
        pytest.param(
            "SELECT r.* FROM secret_catalog.main.range(2) AS r",
            "[dynamic_unresolved]", [], {}, False,
            id="nere3557_r1_p1_2_unknown_catalog_table_func_star_rejected",
        ),
    ],
)
def test_nere3557_cb3_cb4_catalog_and_self_join_exclude_duckdb_parity(
    tmp_path: Path,
    sql: str,
    expected_prefix: str,
    expected_tables: list[str],
    expected_fields: dict[str, list[str]],
    duckdb_ok: bool,
) -> None:
    """NERE-3557 CB-3 & CB-4: catalog guard and self-join qualified EXCLUDE match DuckDB :memory:."""
    import duckdb

    with duckdb.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE market_bars_1d AS "
            "SELECT '000001.XSHE' AS instrument_id, TIMESTAMP '2026-01-05 00:00:00' AS timestamp_utc, "
            "10.0 AS close, 9.0 AS open, 100.0 AS volume"
        )
        db.execute("CREATE TEMP TABLE market_bars_1d AS SELECT * FROM memory.main.market_bars_1d")
        if duckdb_ok:
            assert db.execute(sql).fetchall()
        else:
            with pytest.raises(duckdb.Error):
                db.execute(sql).fetchall()

    p = tmp_path / "catalog_exclude_factor.py"
    p.write_text(
        "from factors.base_factor import FactorBase\n"
        "class F(FactorBase):\n"
        f"    def calculate_factor(self, data):\n        self.db_connection.execute({sql!r})\n"
        "        return data['close']\n",
        encoding="utf-8",
    )
    rec, skip = scan_file(p, load_capability(), root_dir=tmp_path)
    assert skip is None and rec is not None
    assert rec["verdict"] == ("blocked" if expected_prefix else "native"), rec
    assert rec["reason"].startswith(expected_prefix) if expected_prefix else rec["reason"] == ""
    assert rec["missing_tables"] == expected_tables
    assert rec["missing_fields"] == expected_fields


# NERE-3834: compare the same declared data across managed and external sources.
_NATIVE_SQL = "SELECT close FROM market_bars_1d"


@pytest.mark.parametrize(("imports", "body"), [
    pytest.param("import duckdb", """duckdb.sql("SELECT * FROM 'ext.parquet'")""", id="C1-file"),
    pytest.param("from duckdb import sql", f"sql({_NATIVE_SQL!r})", id="C1-import"),
    pytest.param("import duckdb as db", f"db.sql({_NATIVE_SQL!r})", id="C1-shadow"),
    pytest.param("import duckdb as ddb", f"con = ddb.connect('ext.db'); con.execute({_NATIVE_SQL!r})", id="C2-alias"),
    pytest.param("from duckdb import connect", f"with connect('ext.db') as con: con.sql({_NATIVE_SQL!r})", id="C2-with"),
    *[pytest.param("import duckdb", f"duckdb.{api}('example')", id=f"C3-{api}")
      for api in ("read_parquet", "read_csv", "read_json", "from_parquet", "query")],
    *[pytest.param("import pandas as pd", f"pd.read_{fmt}('example')", id=f"C4-{fmt}")
      for fmt in ("parquet", "csv", "pickle", "json", "feather", "excel", "hdf", "table")],
    pytest.param("", "pd.read_csv('a.csv')", id="C4-implicit"),
    pytest.param("import io as helper", "import pandas as helper; helper.read_csv('a.csv')", id="C4-local-import"),
    pytest.param("from pandas import read_csv as read", "read('a.csv')", id="C4-import"),
    pytest.param("import pandas", f"pandas.read_sql({_NATIVE_SQL!r}, 'sqlite:///ext.db')", id="C4-sql"),
    pytest.param("import pyarrow.parquet", "pyarrow.parquet.read_table('ext.parquet')", id="C5-parquet"),
    pytest.param("import pyarrow.dataset as ds", "ds.dataset('example')", id="C5-dataset"),
    pytest.param("from pyarrow import csv", "csv.read_csv('a.csv')", id="C5-csv"),
    pytest.param("import polars as pl", "pl.read_parquet('ext.parquet')", id="C5-polars"),
    pytest.param("import polars", "polars.scan_csv('a.csv')", id="C5-scan"),
    pytest.param("import sqlite3", "sqlite3.connect('ext.db')", id="C6-sqlite"),
    pytest.param("from sqlalchemy import create_engine", "create_engine(url)", id="C6-engine"),
    *[pytest.param("import numpy as np", f"np.{api}('example')", id=f"C6-{api}")
      for api in ("load", "loadtxt", "genfromtxt")],
    pytest.param("", "open('a.csv')", id="C6-open"),
    *[pytest.param("from pathlib import Path", f"Path('a.csv').{api}()", id=f"C6-{api}-path")
      for api in ("read_text", "read_bytes", "open")],
    pytest.param("import pathlib as p", "file = p.Path('a.csv'); file.read_text()", id="C6-assigned"),
])
def test_external_data_source(tmp_path: Path, imports: str, body: str) -> None:
    path = tmp_path / "factor.py"
    path.write_text(f"{imports}\nclass F(FactorBase):\n    def load(self):\n        {body}\n", encoding="utf-8")
    rec, _ = scan_file(path)
    assert rec and rec["verdict"] == "blocked", rec
    assert "external_data_source" in rec["reason"], rec
    assert any(e["line"] == 4 and "external_data_source" in e["detail"] for e in rec["evidence"])


@pytest.mark.parametrize("body", [
    f"unknown_conn.execute({_NATIVE_SQL!r})",
    f"unknown_conn.query({_NATIVE_SQL!r})",
    f"run = unknown_conn.query; run({_NATIVE_SQL!r})",
    f"from unknown import conn as other; other.query({_NATIVE_SQL!r})",
    f"conn = factory(); conn.sql({_NATIVE_SQL!r})",
    f"self.conn = factory(); self.conn.execute({_NATIVE_SQL!r})",
    f"pd.read_sql_query(sql={_NATIVE_SQL!r}, con=unknown_conn)",
])
def test_unknown_data_source_requires_review(tmp_path: Path, body: str) -> None:
    path = tmp_path / "factor.py"
    path.write_text(
        f"import importlib, pandas as pd\nclass F(FactorBase):\n    def load(self): {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(path)
    assert rec and rec["verdict"] == "blocked"
    assert rec["reason"].startswith("[dynamic_unresolved]") and "data source" in rec["reason"]


@pytest.mark.parametrize("body", [
    pytest.param("return self.slot.read_aux_features(data, ['equity_valuation_1d.market_cap'])", id="P1-aux"),
    pytest.param("return data['close']", id="P1-bar"),
    pytest.param(f"return self.db_connection.execute({_NATIVE_SQL!r})", id="P2-attr"),
    pytest.param(f"return conn.sql({_NATIVE_SQL!r})", id="P2-param"),
    pytest.param(f"return self.conn.query({_NATIVE_SQL!r})", id="P2-query"),
    pytest.param(f"return pd.read_sql({_NATIVE_SQL!r}, con=self.conn)", id="P2-pandas"),
    pytest.param("return pd.DataFrame({'x': [np.mean([1, 2])]})", id="P3-memory"),
    pytest.param("return data.query('close > 0')", id="P3-dataframe-query"),
    pytest.param("return pd.DataFrame({'x': [1]}).query('x > 0')", id="P3-memory-query"),
    pytest.param("return io.StringIO('abc')", id="P3-io"),
    pytest.param("helper.read_csv(); box.open()", id="P3-custom"),
])
def test_managed_data_source(tmp_path: Path, body: str) -> None:
    path = tmp_path / "factor.py"
    path.write_text(
        "import io, numpy as np, pandas as pd\nclass F(FactorBase):\n"
        f"    def calculate_factor(self, data, conn): {body}\n", encoding="utf-8",
    )
    rec, _ = scan_file(path)
    assert rec and (rec["verdict"], rec["reason"], rec["evidence"]) == ("native", "", [])


def test_module_data_source(tmp_path: Path) -> None:
    path = tmp_path / "factor.py"
    path.write_text(
        "import duckdb as db\nrows = db.query('SELECT close FROM market_bars_1d')\n"
        "class F(FactorBase):\n    def load(self): return rows\n", encoding="utf-8",
    )
    rec, _ = scan_file(path)
    assert rec and rec["verdict"] == "blocked" and "external_data_source" in rec["reason"]
    assert rec["evidence"][0]["line"] == 2


def test_data_source_capability_parity(tmp_path: Path) -> None:
    """I5: only the injected connection inherits the manifest's table mappings."""
    cap = load_capability()
    path = tmp_path / "factor.py"
    for table, fields in cap.tables.items():
        sql = f'SELECT "{min(fields)}" FROM {table}'
        for receiver, expected in (("self.conn", "native"), ("duckdb", "blocked")):
            path.write_text(
                "import duckdb\nclass F(FactorBase):\n"
                f"    def load(self): return {receiver}.sql({sql!r})\n", encoding="utf-8",
            )
            rec, _ = scan_file(path, cap)
            assert rec and rec["verdict"] == expected, (table, receiver, rec)
            assert rec["capability_hash"] == cap.capability_hash


def test_data_source_connection_names_are_manifest_bound(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "tools/factor_audit/native_capability.yaml").read_text(encoding="utf-8"))
    raw["managed_connections"] = ["injected"]
    manifest = tmp_path / "cap.yaml"
    manifest.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cap = load_capability(manifest)
    assert cap.capability_hash != load_capability().capability_hash
    path = tmp_path / "factor.py"
    for receiver, verdict in (("self.injected", "native"), ("self.conn", "blocked")):
        path.write_text(
            f"class F(FactorBase):\n    def load(self): return {receiver}.execute({_NATIVE_SQL!r})\n",
            encoding="utf-8",
        )
        rec, _ = scan_file(path, cap)
        assert rec and rec["verdict"] == verdict, rec


@pytest.mark.parametrize("method", ["read_csv", "open"])
def test_memory_method_shadows_import(tmp_path: Path, method: str) -> None:
    path = tmp_path / "factor.py"
    path.write_text(
        f"import {'pandas' if method == 'read_csv' else 'io'} as helper\n"
        "from utils.factor_base import FactorBase\n"
        "class MemoryReader:\n"
        f"    def {method}(self): return 1\n"
        f"def memory_read(helper): return helper.{method}()\n"
        "class F(FactorBase):\n"
        "    def calculate_factor(self, data):\n"
        "        return memory_read(MemoryReader())\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(path)
    assert rec and (rec["verdict"], rec["reason"]) == ("native", "")


@pytest.mark.parametrize(("value", "expected"), [
    ("factory()", "blocked"),
    ("conn", "native"),
])
@pytest.mark.parametrize("init_first", [True, False])
def test_instance_connection_origin(tmp_path: Path, value: str, expected: str, init_first: bool) -> None:
    path = tmp_path / "factor.py"
    init = f"    def __init__(self, conn): self.db_connection = {value}\n"
    read = f"    def calculate_factor(self, data): return self.db_connection.execute({_NATIVE_SQL!r})\n"
    path.write_text("class F(FactorBase):\n" + (init + read if init_first else read + init), encoding="utf-8")
    rec, _ = scan_file(path)
    assert rec and rec["verdict"] == expected, rec
    if expected == "blocked":
        assert rec["reason"].startswith("[dynamic_unresolved]")
        assert rec["evidence"][0]["line"] == (3 if init_first else 2)


# ---------------------------------------------------------------------------
# NERE-3885 (#16 / #17, D6=A): flow-sensitive origin tracking, reflection & I/O
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("source", "expected_verdict", "expected_substr"),
    [
        # #16: post-call rebinding, dead branch, branch merge, comprehension & closure isolation
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        df = pd.read_csv('a.csv')\n"
            "        pd = df\n"
            "        return pd\n",
            "blocked", "external_data_source", id="nere3885_post_call_rebind_implicit_pd",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        df = pd.read_csv('a.csv')\n"
            "        pd = df\n"
            "        return pd\n",
            "blocked", "external_data_source", id="nere3885_post_call_rebind_explicit_pd",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        if False:\n"
            "            pd = None\n"
            "        return pd.read_csv('a.csv')\n",
            "blocked", "external_data_source", id="nere3885_dead_branch_rebind_explicit_pd",
        ),
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        if False:\n"
            "            pd = None\n"
            "        return pd.read_csv('a.csv')\n",
            "blocked", "external_data_source", id="nere3885_dead_branch_rebind_implicit_pd",
        ),
        pytest.param(
            "from duckdb import sql as q\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        r = q('SELECT 1')\n"
            "        q = r\n"
            "        return q\n",
            "blocked", "external_data_source", id="nere3885_duckdb_sql_alias_post_rebind_module",
        ),
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        from duckdb import sql as q\n"
            "        r = q('SELECT 1')\n"
            "        q = r\n"
            "        return q\n",
            "blocked", "external_data_source", id="nere3885_duckdb_sql_alias_post_rebind_local",
        ),
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data, flag=False):\n"
            "        if flag:\n"
            "            import duckdb as d\n"
            "        else:\n"
            "            d = data\n"
            "        return d.sql('SELECT 1')\n",
            "blocked", "external_data_source", id="nere3885_branch_merged_local_import",
        ),
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data, flag=False):\n"
            "        if flag:\n"
            "            c = self.conn\n"
            "        else:\n"
            "            c = factory()\n"
            f"        return c.execute({_NATIVE_SQL!r})\n",
            "blocked", "[dynamic_unresolved]", id="nere3885_branch_merged_conn_loses_trust",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        xs = [pd.mean() for pd in [data['close']]]\n"
            "        return pd.read_csv('a.csv')\n",
            "blocked", "external_data_source", id="nere3885_comp_scope_restores_outer_import",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        f = pd.read_csv\n"
            "        pd = data\n"
            "        return f('a.csv')\n",
            "blocked", "external_data_source", id="nere3885_alias_retains_origin_after_rebind",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        for m in [pd]:\n"
            "            m.read_csv('a.csv')\n"
            "        return data['close']\n",
            "blocked", "external_data_source", id="nere3885_for_iter_propagates_module_origin",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        for pd in []:\n"
            "            pass\n"
            "        return pd.read_csv('a.csv')\n",
            "blocked", "external_data_source", id="nere3885_dead_for_loop_preserves_outer_import",
        ),
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        def helper():\n"
            "            return mod.read_csv('a.csv')\n"
            "        import pandas as mod\n"
            "        return helper()\n",
            "blocked", "external_data_source", id="nere3885_late_bound_closure_local_import",
        ),
        pytest.param(
            "try:\n"
            "    import duckdb\n"
            "except ImportError:\n"
            "    duckdb = None\n"
            "class F(FactorBase):\n"
            "    def load(self):\n"
            "        return duckdb.sql('SELECT 1')\n",
            "blocked", "external_data_source", id="nere3885_module_try_except_import",
        ),
        # #16 zero false positives: parameter shadowing, local rebind, comprehension & safe merge
        pytest.param(
            "import pandas as pd\n"
            "def compute(pd):\n"
            "    return pd.mean()\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        return compute(data['close'])\n",
            "native", "", id="nere3885_pos_param_shadows_pd_native",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        pd = data\n"
            "        return pd['close'].rolling(5).mean()\n",
            "native", "", id="nere3885_pos_local_rebind_df_native",
        ),
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        from duckdb import sql as q\n"
            "        q = data\n"
            "        return q['close'].mean()\n",
            "native", "", id="nere3885_pos_rebind_after_import_native",
        ),
        pytest.param(
            "import pandas as pd\n"
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data):\n"
            "        xs = [pd.mean() for pd in [data['close']]]\n"
            "        fn = lambda pd: pd.mean()\n"
            "        return fn(data['close']) + xs[0]\n",
            "native", "", id="nere3885_pos_comp_and_lambda_shadow_native",
        ),
        pytest.param(
            "class F(FactorBase):\n"
            "    def calculate_factor(self, data, flag=False):\n"
            "        if flag:\n"
            "            c = self.conn\n"
            "        else:\n"
            "            c = self.db_connection\n"
            f"        return c.execute({_NATIVE_SQL!r})\n",
            "native", "", id="nere3885_pos_both_branches_managed_conn_native",
        ),
    ],
)
def test_nere3885_flow_sensitive_origin_tracking(
    tmp_path: Path, source: str, expected_verdict: str, expected_substr: str,
) -> None:
    """NERE-3885 #16: flow-sensitive scope origins block rebind/dead-branch bypasses without shadowing FPs."""
    path = tmp_path / "flow_factor.py"
    path.write_text(source, encoding="utf-8")
    rec, _ = scan_file(path, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == expected_verdict, rec
    if expected_substr:
        assert expected_substr in rec["reason"], rec
    else:
        assert rec["reason"] == "" and rec["evidence"] == []


@pytest.mark.parametrize(
    ("imports", "body", "expected_verdict", "expected_substr"),
    [
        # #17: dynamic reflection & module dict lookups
        pytest.param("import duckdb", "getattr(duckdb, 'read_csv')('a.csv')", "blocked", "external_data_source", id="nere3885_getattr_duckdb_read_csv"),
        pytest.param("import duckdb", "getattr(duckdb, 'sql')('SELECT 1')", "blocked", "external_data_source", id="nere3885_getattr_duckdb_sql"),
        pytest.param("import duckdb", "fn = getattr(duckdb, 'read_' + 'csv'); fn('a.csv')", "blocked", "external_data_source", id="nere3885_getattr_duckdb_const_concat"),
        pytest.param("import duckdb", "getattr(duckdb, dyn_attr)('a.csv')", "blocked", "[dynamic_unresolved]", id="nere3885_getattr_duckdb_dynamic_attr"),
        pytest.param("import pandas as pd", "fn = getattr(pd, dyn_attr); fn('a.csv')", "blocked", "[dynamic_unresolved]", id="nere3885_getattr_pd_dynamic_attr"),
        pytest.param("import builtins", "builtins.__dict__['open']('a.csv')", "blocked", "external_data_source", id="nere3885_builtins_dict_open"),
        pytest.param("", "builtins.__dict__['open']('a.csv')", "blocked", "external_data_source", id="nere3885_builtins_dict_open_implicit"),
        pytest.param("import builtins", "builtins.__dict__.get('open')('a.csv')", "blocked", "external_data_source", id="nere3885_builtins_dict_get_open"),
        pytest.param("import builtins", "builtins.__dict__[dyn_attr]('a.csv')", "blocked", "[dynamic_unresolved]", id="nere3885_builtins_dict_dynamic_key"),
        pytest.param("import duckdb", "vars(duckdb)['sql']('SELECT 1')", "blocked", "external_data_source", id="nere3885_vars_duckdb_sql"),
        pytest.param("import importlib", "importlib.import_module('urllib.request').urlopen('https://example.com')", "blocked", "external_data_source: urllib.request.urlopen", id="nere3885_importlib_urlopen"),
        pytest.param("import importlib", "importlib.import_module(dyn_attr).read()", "blocked", "[dynamic_unresolved]", id="nere3885_importlib_dynamic_mod"),
        # #17: expanded external file/DB/network I/O readers
        pytest.param("import pyarrow.feather", "pyarrow.feather.read_feather('a.feather')", "blocked", "external_data_source", id="nere3885_pyarrow_feather_dotted"),
        pytest.param("from pyarrow.feather import read_feather", "read_feather('a.feather')", "blocked", "external_data_source", id="nere3885_pyarrow_feather_from"),
        pytest.param("import io", "io.FileIO('a.bin')", "blocked", "external_data_source", id="nere3885_io_fileio"),
        pytest.param("import h5py", "h5py.File('a.h5')", "blocked", "external_data_source", id="nere3885_h5py_file"),
        pytest.param("import scipy.io", "scipy.io.loadmat('a.mat')", "blocked", "external_data_source", id="nere3885_scipy_io_loadmat"),
        pytest.param("import dask.dataframe as dd", "dd.read_parquet('a.parquet')", "blocked", "external_data_source", id="nere3885_dask_read_parquet"),
        pytest.param("import dask.dataframe", "dask.dataframe.read_csv('a.csv')", "blocked", "external_data_source", id="nere3885_dask_read_csv_dotted"),
        pytest.param("import urllib.request", "urllib.request.urlopen('https://example.com')", "blocked", "external_data_source", id="nere3885_urllib_urlopen"),
        pytest.param("import requests", "requests.get('https://example.com')", "blocked", "external_data_source", id="nere3885_requests_get"),
        pytest.param("import requests", "s = requests.Session(); s.post('https://example.com')", "blocked", "external_data_source", id="nere3885_requests_session"),
        pytest.param("import http.client", "http.client.HTTPSConnection('example.com')", "blocked", "external_data_source", id="nere3885_http_client"),
        pytest.param("import socket", "socket.create_connection(('example.com', 80))", "blocked", "external_data_source", id="nere3885_socket_create_connection"),
        # #17 zero false positives (D6=A): normal object getattr & in-memory helpers stay native
        pytest.param("", "w = getattr(cfg, 'window', 20); return data['close'].rolling(w).mean()", "native", "", id="nere3885_pos_getattr_cfg_const_native"),
        pytest.param("", "w = getattr(cfg, dyn_attr, 20); return data['close'].rolling(w).mean()", "native", "", id="nere3885_pos_getattr_cfg_dyn_native"),
        pytest.param("import pandas as pd", "return getattr(pd, 'DataFrame')({'x': [1]}).query('x > 0')", "native", "", id="nere3885_pos_getattr_pd_dataframe_native"),
        pytest.param("import io", "return io.BytesIO(b'abc')", "native", "", id="nere3885_pos_io_bytesio_native"),
    ],
)
def test_nere3885_reflection_and_external_io(
    tmp_path: Path, imports: str, body: str, expected_verdict: str, expected_substr: str,
) -> None:
    """NERE-3885 #17 (D6=A): classify static reflection & expanded I/O while keeping object getattr native."""
    path = tmp_path / "io_factor.py"
    path.write_text(
        f"{imports}\nclass F(FactorBase):\n"
        f"    def calculate_factor(self, data, cfg=None, dyn_attr='x'):\n        {body}\n",
        encoding="utf-8",
    )
    rec, _ = scan_file(path, root_dir=tmp_path)
    assert rec is not None and rec["verdict"] == expected_verdict, rec
    if expected_substr:
        assert expected_substr in rec["reason"], rec
    else:
        assert rec["reason"] == "" and rec["evidence"] == []


@pytest.mark.parametrize("imports,body,reason", [
    ("", "panel = data.loc[:, ['close']]\nreturn panel.query('close > 0')", ""),
    ("", "panel = data\nif False:\n    import duckdb as panel\nreturn panel.query('close > 0')", ""),
    ("import duckdb", "panel = duckdb\nselect = lambda: panel.query('close > 0')\n"
     "panel = data\nreturn select()", ""),
    ("import duckdb", "panel = duckdb\ndef select():\n    return panel.query('close > 0')\n"
     "panel = data\nresult = select()\nreturn result", ""),
    ("import duckdb", "panel = data\ndef select():\n    return panel.query('close > 0')\n"
     "result = select()\npanel = duckdb\nreturn result", ""),
    ("import duckdb", "panel = data\ndef select():\n    return panel.query('close > 0')\n"
     "panel = duckdb\nreturn select()", "duckdb.query"),
    ("import duckdb", "panel = duckdb\ndef select(panel=panel):\n    return panel.query('close > 0')\n"
     "panel = data\nreturn select()", "duckdb.query"),
    ("import pandas as pd", "for value in (1,):\n    reader = pd.read_csv\nelse:\n"
     "    return reader('example.csv')", "pandas.read_csv"),
    ("import pandas as pd", "try:\n    reader = pd.read_csv\n    raise ValueError\nexcept ValueError:\n"
     "    return reader('example.csv')", "pandas.read_csv"),
    ("import pandas as pd\nshared = pd", "return shared.read_csv('example.csv')", "pandas.read_csv"),
    ("import pandas as pd\nfor value in (1,):\n    reader = pd.read_csv\nelse:\n    shared = reader",
     "return shared('example.csv')", "pandas.read_csv"),
    ("import pandas as pd\ntry:\n    reader = pd.read_csv\n    risky()\n    reader = None\n"
     "except ValueError:\n    shared = reader", "return shared('example.csv')", "pandas.read_csv"),
    ("import io, h5py", "read = io.FileIO if flag else h5py.File\nreturn read('example.bin')",
     "h5py.File; external_data_source: io.FileIO"),
    ("import importlib, io", "read = importlib.import_module('math').sqrt if flag else io.FileIO\n"
     "return read('example.bin')", "io.FileIO"),
    ("import importlib", "return importlib.import_module('io').FileIO('example.bin')", "io.FileIO"),
    ("import importlib", "return importlib.import_module(name).FileIO('example.bin')", "[dynamic_unresolved]"),
    ("import importlib", "return importlib.import_module('pandas').read_csv('a.csv')", "pandas.read_csv"),
    ("", "lib = __import__('numpy'); lib.load('values.npy')", "numpy.load"),
])
def test_nere3885_call_origin(tmp_path, imports, body, reason):
    from textwrap import indent

    path = tmp_path / "factor.py"
    path.write_text(
        f"{imports}\nclass F(FactorBase):\n    def calculate_factor(self, data, flag=False, name=None):\n"
        + indent(body, "        ") + "\n", encoding="utf-8",
    )
    rec, _ = scan_file(path, root_dir=tmp_path)
    if not reason:
        assert (rec["verdict"], rec["reason"], rec["evidence"]) == ("native", "", [])
    else:
        prefix = reason if reason.startswith("[") else f"[missing_impl] external_data_source: {reason}"
        assert rec["verdict"] == "blocked" and rec["reason"].startswith(prefix), rec
