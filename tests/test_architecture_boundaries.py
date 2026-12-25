"""<1s static AST & file architecture boundary guards (/ Phase 3-3A-1)."""
from __future__ import annotations

import ast
from collections import defaultdict
from functools import cache
import importlib.util
import os
from pathlib import Path
import re
import warnings

import pytest

ROOT = Path(__file__).resolve().parents[1]

CORE_PACKAGES: tuple[str, ...] = (
    "utils",
    "slots",
    "data_pipeline",
    "backtest_and_analysis",
    "factor_mining",
    "factor_synthesis",
    "targets",
    "tools",
)
FROZEN_DIRS: tuple[str, ...] = ()
LOW_PACKAGES: frozenset[str] = frozenset({"utils", "slots", "data_pipeline"})
HIGH_PACKAGES: frozenset[str] = frozenset(
    {"backtest_and_analysis", "factor_mining", "factor_synthesis", "targets", "tools", "scripts"}
)

# Guard 1 zero-SCC baseline: top-level package graph is strictly acyclic.
KNOWN_LEGACY_PKG_SCCS: tuple[frozenset[str], ...] = ()

# Guard 2 shrink-only historical exceptions: exact (source_rel, imported_module) pairs.
# Cleared to empty; do NOT add new entries.
LOW_TO_HIGH_WHITELIST: frozenset[tuple[str, str]] = frozenset()

# Dynamic import controlled whitelist: cleared to empty; do NOT add new entries.
DYNAMIC_IMPORT_REASONS: dict[tuple[str, str, str, str, str], tuple[int, str]] = {}
DYNAMIC_IMPORT_WHITELIST: frozenset[tuple[str, str, str, str, str, int]] = frozenset()

# Guard 4 shrink-only ratchet for bare `duckdb.connect(` calls (file -> max count).
DUCKDB_CONNECT_RATCHET: dict[str, int] = {
    "backtest_and_analysis/bar_evaluation/query.py": 1,
    "tools/demo_cli.py": 2,
    "utils/data_store.py": 1,
    "utils/database_copy.py": 2,
    "utils/duckdb_adapter.py": 1,
    "utils/input_consolidation.py": 1,
    "utils/input_store.py": 2,
    "utils/market_factor/reader.py": 2,
}

# Guard 4 shrink-only ratchet for `local-user-path` and `local-volume-path` literals in legacy `scripts/`.
SCRIPTS_HARDCODED_PATH_RATCHET: dict[str, int] = {}

# Guard 6 shrink-only ratchet for broad except handlers (bare `except:`, `Exception`, `BaseException`).
BROAD_EXCEPT_RATCHET: dict[str, int] = {
    "backtest_and_analysis/analysis_runner/batch_workers.py": 19,
    "backtest_and_analysis/analysis_runner/cache_and_persistence.py": 7,
    "backtest_and_analysis/analysis_runner/daily_evaluation.py": 1,
    "backtest_and_analysis/analysis_runner/factor_execution.py": 5,
    "backtest_and_analysis/bar_evaluation/ingest.py": 2,
    "backtest_and_analysis/bar_evaluation/validation.py": 2,
    "backtest_and_analysis/evaluation/causal_gate.py": 5,
    "backtest_and_analysis/evaluation/gates/schema.py": 1,
    "backtest_and_analysis/factor_loader.py": 4,
    "backtest_and_analysis/forward_returns_calculator.py": 2,
    "backtest_and_analysis/price_fetcher.py": 1,
    "backtest_and_analysis/time_series/artifacts.py": 1,
    "data_pipeline/loaders/check_data_integrity.py": 9,
    "data_pipeline/loaders/factor_data_to_duckdb.py": 7,
    "data_pipeline/loaders/import_index_constituents_duckdb.py": 4,
    "data_pipeline/loaders/import_price_backfill_duckdb.py": 1,
    "data_pipeline/loaders/import_price_factor_refresh_duckdb.py": 1,
    "data_pipeline/loaders/import_raw_financial_statements_duckdb.py": 1,
    "data_pipeline/loaders/price_data_to_duckdb.py": 7,
    "factor_mining/symbolic/config.py": 11,
    "factor_mining/symbolic/data_loader.py": 1,
    "factor_mining/symbolic/dso_gp.py": 2,
    "factor_mining/symbolic/elite_pool.py": 3,
    "factor_mining/symbolic/ensemble.py": 1,
    "factor_mining/symbolic/expression.py": 1,
    "factor_mining/symbolic/feature_space.py": 1,
    "factor_mining/symbolic/pipeline.py": 3,
    "factor_mining/symbolic/preflight.py": 2,
    "factor_mining/symbolic/quanta_alpha.py": 1,
    "factor_mining/symbolic/reranker/ensemble.py": 5,
    "factor_mining/symbolic/reranker/gates.py": 4,
    "factor_mining/symbolic/reranker/metrics.py": 1,
    "factor_mining/symbolic/reranker/pipeline.py": 5,
    "factor_mining/symbolic/search_dso.py": 3,
    "factor_mining/symbolic/search_random.py": 3,
    "factor_mining/symbolic/validator.py": 3,
    "factor_synthesis/composite_factor_base.py": 4,
    "factor_synthesis/core/factor_data_loader.py": 11,
    "factor_synthesis/core/factor_ops.py": 2,
    "factor_synthesis/core/feature_preprocessor.py": 3,
    "factor_synthesis/core/pool_manager.py": 3,
    "factor_synthesis/core/result_persistence.py": 1,
    "factor_synthesis/diagnostics/__init__.py": 2,
    "factor_synthesis/diagnostics/multicollinearity_checker.py": 3,
    "factor_synthesis/factor_composer.py": 1,
    "factor_synthesis/orchestration/backtest_bridge.py": 8,
    "factor_synthesis/orchestration/bundle_emitter.py": 4,
    "factor_synthesis/orchestration/rolling_runner.py": 10,
    "factor_synthesis/orchestration/synthesizer.py": 16,
    "factor_synthesis/pipeline/dynamic_blend.py": 2,
    "factor_synthesis/pipeline/lasso_method.py": 5,
    "factor_synthesis/pipeline/lightgbm_method.py": 8,
    "factor_synthesis/pipeline/pca_method.py": 1,
    "factor_synthesis/pipeline/preprocessing.py": 2,
    "factor_synthesis/pipeline/size_conditional_method.py": 3,
    "factor_synthesis/pipeline/weighted_sum_method.py": 1,
    "factor_synthesis/preselection/barra_grouped_strategy.py": 2,
    "factor_synthesis/preselection/base.py": 1,
    "factor_synthesis/preselection/dcor_cv_strategy.py": 5,
    "factor_synthesis/preselection/dcor_strategy.py": 1,
    "factor_synthesis/preselection/distribution_analyzer.py": 2,
    "factor_synthesis/preselection/hierarchical_clustering_strategy.py": 8,
    "factor_synthesis/preselection/ic_ir_strategy.py": 1,
    "factor_synthesis/preselection/mi_strategy.py": 2,
    "factor_synthesis/preselection/stability_selection_strategy.py": 6,
    "factor_synthesis/preselection/volatility_regime_strategy.py": 2,
    "factor_synthesis/qlib_adapter/qlib_lgb_model.py": 7,
    "factor_synthesis/qlib_adapter/qlib_linear_model.py": 3,
    "factor_synthesis/qlib_adapter/quantile_elasticnet.py": 1,
    "factor_synthesis/strategy_bundle.py": 1,
    "factor_synthesis/vectorbt_adapter/backtest_runner.py": 8,
    "factor_synthesis/vectorbt_adapter/equity_runner/artifacts.py": 12,
    "factor_synthesis/vectorbt_adapter/equity_runner/risk_overlay.py": 1,
    "factor_synthesis/vectorbt_adapter/equity_runner/target_weights.py": 11,
    "factor_synthesis/vectorbt_adapter/equity_runner/vectorized_scoring.py": 2,
    "factor_synthesis/vectorbt_adapter/factor_loader.py": 2,
    "factor_synthesis/vectorbt_adapter/futures/bar_prefetch.py": 6,
    "factor_synthesis/vectorbt_adapter/futures/types.py": 14,
    "factor_synthesis/vectorbt_adapter/futures_execution.py": 1,
    "factor_synthesis/vectorbt_adapter/portfolio_policy.py": 4,
    "factor_synthesis/vectorbt_adapter/slot_provider.py": 37,
    "run_analysis_main.py": 5,
    "run_symbolic_factor_mining.py": 1,
    "slots/declarative/source.py": 4,
    "targets/_contracts/bundle_resolution.py": 1,
    "targets/jq_cloud/_build/assembler.py": 3,
    "targets/jq_cloud/_build/ast_dependency_analyzer.py": 4,
    "targets/jq_cloud/_build/compiler_pipeline.py": 16,
    "targets/jq_cloud/_build/import_inliner.py": 1,
    "targets/jq_cloud/_build/virtual_cloud_check.py": 1,
    "targets/jq_cloud/verifier.py": 1,
    "targets/signal_export/exporter.py": 3,
    "targets/signal_export/schema.py": 1,
    "tools/_mcp_worker.py": 1,
    "tools/agent_harness/_json_io.py": 1,
    "tools/agent_harness/handlers/analysis.py": 1,
    "tools/agent_harness/handlers/causal_gate.py": 1,
    "tools/agent_harness/handlers/deploy.py": 2,
    "tools/agent_harness/handlers/factor_compare.py": 1,
    "tools/agent_harness/handlers/gates.py": 3,
    "tools/agent_harness/handlers/monitor.py": 2,
    "tools/agent_harness/handlers/synthesis.py": 1,
    "tools/agent_harness/handlers/time_series.py": 3,
    "tools/agent_harness/metrics_parsers.py": 1,
    "tools/agent_harness/result_content.py": 5,
    "tools/agent_harness/runner.py": 4,
    "tools/agent_harness/time_series_analysis.py": 2,
    "tools/alignment/strategy_cycle.py": 2,
    "tools/backtest_backends/nautilus/runner.py": 1,
    "tools/benchmarks/minute_bar_scale_benchmark.py": 1,
    "tools/dashboard/data_adapter.py": 1,
    "tools/demo_cli.py": 1,
    "tools/remote/backend.py": 2,
    "tools/remote/bundle_import.py": 9,
    "tools/remote/manifest.py": 1,
    "tools/remote/snapshot_export.py": 10,
    "tools/remote/worker.py": 3,
    "utils/bars/external_adapter.py": 1,
    "utils/bars/source.py": 1,
    "utils/batch_shared_data.py": 8,
    "utils/contracts/execution_result.py": 1,
    "utils/data_revision.py": 2,
    "utils/data_store.py": 8,
    "utils/db_transactions.py": 1,
    "utils/duckdb_adapter.py": 1,
    "utils/duckdb_lock.py": 2,
    "utils/duckdb_results_writer.py": 14,
    "utils/dynamic_stock_pool.py": 3,
    "utils/execution_schedule.py": 1,
    "utils/factor_base.py": 2,
    "utils/factor_core/cache.py": 4,
    "utils/factor_core/slot_fast_path.py": 3,
    "utils/factor_runtime.py": 1,
    "utils/jq_factor_adapter.py": 30,
    "utils/local_outputs.py": 1,
    "utils/market_db/storage.py": 1,
    "utils/market_factor/validation.py": 1,
    "utils/market_factor/verifier.py": 1,
    "utils/pit_replay.py": 2,
}

RETIRED_ASSETS: tuple[str, ...] = (
    "utils/_storage_compat.py",
    "tools/agent_harness/_cli_compat.py",
    "utils/bar_evaluation",
    "utils/bar_evaluation_app.py",
    "utils/config_loader.py",
    "utils/legacy_cache_identity.json",
    "utils/legacy_cache_identity.py",
    "utils/bar_source.py",
    "utils/market_bar_reader.py",
    "scripts/alignment",
    "scripts/build",
    "scripts/build_jq_strategy.py",
    "factors/legacy",
    ".cursor",
    ".kiro",
    ".planning",
    "WORKFLOW.symphony.md",
    "agent-browser.json",
)

_MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_MD_REF_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*<?([^\s>]+)>?", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LOCAL_CMD_RE = re.compile(r"(?:^|[;&|]\s*|\s)(?:pytest(?!\.)\b|python3?\s+-m\s+(?:pytest|unittest)\b|--backend\s+local\b)")
_PROHIBITION_RE = re.compile(r"严禁|禁止|不得|never\b|do not\b|rather than\b", re.IGNORECASE)
_PROHIBITION_TOPIC_RE = re.compile(r"pytest|unittest|local|本机|test_runner", re.IGNORECASE)
_CLAUSE_SEP_RE = re.compile(r"[。！？!?;；]|(?:\.\s+)")
_INDENTED_LIST_RE = re.compile(r"^\s+(?:[-*+]|\d+\.)\s")
_CONNECT_HINT_RE = re.compile(r"\bconnect\b")
_IMPORT_WORD_RE = re.compile(r"\bimport\b")
_FROZEN_SET = frozenset(FROZEN_DIRS)


def _is_test_path(rel: str) -> bool:
    p = Path(rel)
    return "tests" in p.parts or p.name.startswith("test_") or p.name.endswith("_test.py") or p.name == "conftest.py"


_COMPOUND_WITH_ORELSE = (ast.If, ast.For, ast.AsyncFor, ast.While)
_COMPOUND_TRY = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
_COMPOUND_BODY_ONLY = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith, ast.ExceptHandler)


def _iter_import_nodes(tree: ast.Module):
    """Yield every Import/ImportFrom in statement suites (top-level and local scopes)."""
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, _COMPOUND_BODY_ONLY):
            stack.extend(node.body)
        elif isinstance(node, _COMPOUND_WITH_ORELSE):
            stack.extend(node.body)
            if node.orelse:
                stack.extend(node.orelse)
        elif isinstance(node, _COMPOUND_TRY):
            stack.extend(node.body)
            if node.handlers:
                stack.extend(node.handlers)
            if node.orelse:
                stack.extend(node.orelse)
            if node.finalbody:
                stack.extend(node.finalbody)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                stack.extend(case.body)


def _resolve_import_targets(src_rel: str, node: ast.Import | ast.ImportFrom) -> list[tuple[str, list[str]]]:
    """Return [(display_module, [candidate_module_paths...])] for an import AST node."""
    out: list[tuple[str, list[str]]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            out.append((alias.name, [alias.name]))
        return out

    if node.level > 0:
        pkg_parts = src_rel.split("/")[:-1]
        up = node.level - 1
        if up > len(pkg_parts):
            return out
        base = ".".join(pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts)
        mod = f"{base}.{node.module}" if (base and node.module) else (node.module or base)
    else:
        mod = node.module or ""
    if not mod:
        return out
    for alias in node.names:
        cands = [f"{mod}.{alias.name}", mod] if alias.name != "*" else [mod]
        out.append((mod, cands))
    return out


def _resolve_dynamic_arg(
    arg: ast.expr,
    const_strs: dict[str, str],
    const_dicts: dict[str, tuple[dict[object, str], list[str]]],
) -> list[str]:
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return [arg.value]
    if isinstance(arg, ast.JoinedStr):
        if all(isinstance(v, ast.Constant) and isinstance(v.value, str) for v in arg.values):
            return ["".join(v.value for v in arg.values)]  # type: ignore[misc]
        if arg.values and isinstance(arg.values[0], ast.Constant) and isinstance(arg.values[0].value, str):
            prefix = arg.values[0].value
            if prefix.startswith("."):
                return [prefix.rstrip(".") or prefix]
            if "." in prefix:
                lead = prefix.rstrip(".")
                return [lead] if lead else []
        return []
    if isinstance(arg, ast.Name) and arg.id in const_strs:
        return [const_strs[arg.id]]
    dict_name, key_expr, default_expr = None, None, None
    if isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name):
        dict_name, key_expr = arg.value.id, arg.slice
    elif (
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Attribute)
        and arg.func.attr == "get"
        and isinstance(arg.func.value, ast.Name)
    ):
        dict_name = arg.func.value.id
        key_expr = arg.args[0] if arg.args else None
        default_expr = arg.args[1] if len(arg.args) >= 2 else None
    if dict_name and dict_name in const_dicts:
        key_map, all_vals = const_dicts[dict_name]
        if isinstance(key_expr, ast.Constant) and key_expr.value in key_map:
            return [key_map[key_expr.value]]
        vals = list(dict.fromkeys(all_vals))
        if isinstance(default_expr, ast.Constant) and isinstance(default_expr.value, str):
            vals.append(default_expr.value)
        return vals
    return []


def _extract_dynamic_imports(tree: ast.Module) -> list[tuple[int, str, str, str, str]]:
    """Extract (lineno, scope, call_kind, module_target, arg_expr) from dynamic import calls."""
    importlib_aliases = {"importlib"}
    import_module_aliases = {"import_module"}
    for imp in _iter_import_nodes(tree):
        if isinstance(imp, ast.Import):
            for a in imp.names:
                if a.name == "importlib":
                    importlib_aliases.add(a.asname or "importlib")
        elif isinstance(imp, ast.ImportFrom) and imp.module == "importlib":
            for a in imp.names:
                if a.name == "import_module":
                    import_module_aliases.add(a.asname or "import_module")

    const_strs: dict[str, str] = {}
    const_dicts: dict[str, tuple[dict[object, str], list[str]]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            targets = [stmt.target.id]
            value = stmt.value
        else:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for name in targets:
                const_strs[name] = value.value
        elif isinstance(value, ast.Dict):
            key_map: dict[object, str] = {}
            all_vals: list[str] = []
            for k, v in zip(value.keys, value.values):
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    all_vals.append(v.value)
                    if isinstance(k, ast.Constant):
                        key_map[k.value] = v.value
            if all_vals:
                for name in targets:
                    const_dicts[name] = (key_map, all_vals)

    found: list[tuple[int, str, str, str, str]] = []

    def walk_scope(node: ast.AST, scope: str) -> None:
        if isinstance(node, ast.Call):
            fn = node.func
            call_kind: str | None = None
            if isinstance(fn, ast.Attribute) and fn.attr == "import_module" and isinstance(fn.value, ast.Name) and fn.value.id in importlib_aliases:
                call_kind = "importlib.import_module"
            elif isinstance(fn, ast.Name) and fn.id in import_module_aliases:
                call_kind = "import_module"
            elif (
                (isinstance(fn, ast.Name) and fn.id == "__import__")
                or (isinstance(fn, ast.Attribute) and fn.attr == "__import__" and isinstance(fn.value, ast.Name) and fn.value.id == "builtins")
            ):
                call_kind = "__import__"
            if call_kind is not None:
                arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
                pkg_arg = (
                    (node.args[1] if len(node.args) >= 2 else next((kw.value for kw in node.keywords if kw.arg == "package"), None))
                    if call_kind != "__import__"
                    else None
                )
                if arg is not None:
                    arg_expr = ast.unparse(arg)
                    pkg_vals = _resolve_dynamic_arg(pkg_arg, const_strs, const_dicts) if pkg_arg is not None else []
                    for target in _resolve_dynamic_arg(arg, const_strs, const_dicts):
                        if target.startswith("."):
                            for pkg_name in pkg_vals:
                                if pkg_name and not pkg_name.startswith("."):
                                    try:
                                        resolved = importlib.util.resolve_name(target, pkg_name)
                                    except (ImportError, ValueError):
                                        continue
                                    found.append((node.lineno, scope, call_kind, resolved, arg_expr))
                        elif target:
                            found.append((node.lineno, scope, call_kind, target, arg_expr))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            child_scope = node.name if scope == "<module>" else f"{scope}.{node.name}"
            for field, val in ast.iter_fields(node):
                target_scope = child_scope if field == "body" else scope
                for item in (val if isinstance(val, list) else [val]):
                    if isinstance(item, ast.AST):
                        walk_scope(item, target_scope)
            return
        for child in ast.iter_child_nodes(node):
            walk_scope(child, scope)

    walk_scope(tree, "<module>")
    return found


def _tarjan_sccs(nodes: set[str] | tuple[str, ...], edges: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in edges.get(v, ()):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return sccs


def _iter_active_py_files(root: Path, base_dir: Path, *, include_frozen: bool = False) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if not base_dir.is_dir():
        return out
    prefix_len = len(str(root).rstrip(os.sep)) + 1
    for dirpath, dirnames, filenames in os.walk(base_dir):
        rel_dir = dirpath[prefix_len:].replace(os.sep, "/")
        dirnames[:] = [
            d for d in dirnames
            if d not in {"tests", "__pycache__"} and (include_frozen or f"{rel_dir}/{d}" not in _FROZEN_SET)
        ]
        for fname in filenames:
            if fname.endswith(".py") and not fname.startswith("test_") and not fname.endswith("_test.py") and fname != "conftest.py":
                out.append((f"{rel_dir}/{fname}", Path(dirpath) / fname))
    return sorted(out)


def _extract_duckdb_and_paths(
    rel: str,
    text: str,
    tree: ast.Module | None,
) -> tuple[list[int], list[tuple[str, int, str]]]:
    has_duckdb = "duckdb" in text and bool(_CONNECT_HINT_RE.search(text))
    has_path = ("/" + "Users/") in text or ("/" + "Volumes/") in text
    if not has_duckdb and not has_path:
        return [], []
    if tree is None:
        tree = ast.parse(text, filename=rel)
    duckdb_aliases = {"duckdb"}
    connect_aliases: set[str] = set()
    lines: list[int] = []
    paths: list[tuple[str, int, str]] = []
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "duckdb":
                    duckdb_aliases.add(a.asname or "duckdb")
        elif isinstance(node, ast.ImportFrom) and node.module == "duckdb":
            for a in node.names:
                if a.name == "connect":
                    connect_aliases.add(a.asname or "connect")
    for node in nodes:
        if has_duckdb and isinstance(node, ast.Call):
            fn = node.func
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "connect"
                and isinstance(fn.value, ast.Name)
                and fn.value.id in duckdb_aliases
            ) or (isinstance(fn, ast.Name) and fn.id in connect_aliases):
                lines.append(node.lineno)
        elif has_path and isinstance(node, ast.Constant) and isinstance(node.value, str):
            if ("/" + "Users/") in node.value or ("/" + "Volumes/") in node.value:
                paths.append((rel, node.lineno, node.value[:80]))
    return lines, paths


_TOP_DEF_MARKERS = ("\ndef ", "\nasync def ", "\nclass ", "\n@")


def _parse_imports_prefix_cut(rel: str, text: str) -> ast.Module | None:
    """Conservatively slice trailing non-import definitions; fall back to full ast.parse on SyntaxError."""
    search_end = len(text)
    last_line_end = -1
    while True:
        pos = text.rfind("import", 0, search_end)
        if pos < 0:
            return None
        line_start = text.rfind("\n", 0, pos) + 1
        line_end = text.find("\n", pos)
        if line_end < 0:
            line_end = len(text)
        line = text[line_start:line_end]
        if not line.lstrip().startswith("#") and _IMPORT_WORD_RE.search(line):
            last_line_end = line_end
            break
        search_end = line_start
    cut = len(text)
    for marker in _TOP_DEF_MARKERS:
        m = text.find(marker, last_line_end)
        if 0 <= m and m + 1 < cut:
            cut = m + 1
    if cut < len(text):
        try:
            return ast.parse(text[:cut], filename=rel)
        except SyntaxError:
            pass
    return ast.parse(text, filename=rel)


def _dynamic_whitelist_budget(
    dynamic_whitelist: frozenset[tuple[str, str, str, str, str, int]],
) -> dict[tuple[str, str, str, str, str], int]:
    return {(rel, scope, call_kind, disp, arg_expr): cap for rel, scope, call_kind, disp, arg_expr, cap in dynamic_whitelist}


@cache
def _scan_core_imports(
    root: Path,
    packages: tuple[str, ...],
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, list[tuple[int, str, list[str]]]],
    dict[str, list[tuple[int, str, str, str, str]]],
    dict[str, list[int]],
    list[tuple[str, int, str]],
]:
    """Parse active production files under ``packages`` once and extract static/dynamic imports, duckdb.connect, and local paths."""
    file_to_pkg: dict[str, str] = {}
    mod_to_file: dict[str, str] = {}
    file_imports: dict[str, list[tuple[int, str, list[str]]]] = {}
    file_dynamic_imports: dict[str, list[tuple[int, str, str, str, str]]] = {}
    core_duckdb: dict[str, list[int]] = {}
    core_paths: list[tuple[str, int, str]] = []
    for pkg in packages:
        for rel, path in _iter_active_py_files(root, root / pkg):
            file_to_pkg[rel] = pkg
            mod = rel[:-len("/__init__.py")].replace("/", ".") if rel.endswith("/__init__.py") else rel[:-3].replace("/", ".")
            mod_to_file[mod] = rel
            text = path.read_text(encoding="utf-8")
            needs_guard4 = ("duckdb" in text and bool(_CONNECT_HINT_RE.search(text))) or ("/" + "Users/") in text or ("/" + "Volumes/") in text
            has_dyn_hint = "import_module" in text or "__import__" in text
            has_import_hint = "import" in text
            if not has_import_hint and not needs_guard4 and not has_dyn_hint:
                file_imports[rel] = []
                file_dynamic_imports[rel] = []
                continue
            tree = ast.parse(text, filename=rel) if (needs_guard4 or has_dyn_hint) else _parse_imports_prefix_cut(rel, text)
            imports: list[tuple[int, str, list[str]]] = []
            if tree is not None and has_import_hint:
                for node in _iter_import_nodes(tree):
                    for disp, cands in _resolve_import_targets(rel, node):
                        imports.append((node.lineno, disp, cands))
            file_imports[rel] = imports
            file_dynamic_imports[rel] = _extract_dynamic_imports(tree) if (tree is not None and has_dyn_hint) else []
            if needs_guard4:
                lines, paths = _extract_duckdb_and_paths(rel, text, tree)
                if lines:
                    core_duckdb[rel] = lines
                core_paths.extend(paths)
    return file_to_pkg, mod_to_file, file_imports, file_dynamic_imports, core_duckdb, core_paths


@cache
def find_import_boundary_violations(
    root: Path,
    packages: tuple[str, ...] = CORE_PACKAGES,
    whitelist: frozenset[tuple[str, str]] = LOW_TO_HIGH_WHITELIST,
    dynamic_whitelist: frozenset[tuple[str, str, str, str, str, int]] = DYNAMIC_IMPORT_WHITELIST,
) -> dict[str, list]:
    """Check Guards 1 and 2 (and Guard 3 on ``packages``) and return violations."""
    file_to_pkg, mod_to_file, file_imports, file_dynamic_imports, _, _ = _scan_core_imports(root, packages)
    pkg_set = set(packages)
    pkg_edges: dict[str, set[str]] = defaultdict(set)
    filtered_pkg_edges: dict[str, set[str]] = defaultdict(set)
    file_edges: dict[str, set[str]] = defaultdict(set)
    low_to_high: list[tuple[str, int, str]] = []
    to_scripts: list[tuple[str, int, str]] = []
    dyn_budget = _dynamic_whitelist_budget(dynamic_whitelist)
    observed_dynamic: dict[tuple[str, str, str, str, str], int] = defaultdict(int)

    def resolve_file(cands: list[str]) -> str | None:
        for cand in cands:
            parts = cand.split(".")
            for i in range(len(parts), 0, -1):
                match = mod_to_file.get(".".join(parts[:i]))
                if match:
                    return match
        return None

    def record(rel: str, pkg: str, lineno: int, mod: str, disp_mod: str, whitelisted: bool, tgt: str | None) -> None:
        top = mod.split(".")[0]
        if top in pkg_set and top != pkg:
            pkg_edges[pkg].add(top)
            if not whitelisted:
                filtered_pkg_edges[pkg].add(top)
        if tgt and tgt != rel:
            file_edges[rel].add(tgt)
        if pkg in LOW_PACKAGES and (top in HIGH_PACKAGES or (pkg == "utils" and top in {"slots", "data_pipeline"})):
            if not whitelisted:
                low_to_high.append((rel, lineno, mod))
        if pkg in {"targets", "factor_synthesis", "tools"} and top == "scripts" and not whitelisted:
            to_scripts.append((rel, lineno, disp_mod))

    for rel, pkg in file_to_pkg.items():
        for lineno, disp, cands in file_imports[rel]:
            effective_mod = disp
            if len(cands) == 2:
                sub = cands[0]
                if sub in mod_to_file or (
                    sub.startswith("scripts.")
                    and (
                        (root / f"{sub.replace('.', '/')}.py").is_file()
                        or (root / sub.replace(".", "/") / "__init__.py").is_file()
                    )
                ):
                    effective_mod = sub
            record(rel, pkg, lineno, effective_mod, disp, (rel, effective_mod) in whitelist, resolve_file(cands))

        for lineno, scope, call_kind, disp, arg_expr in file_dynamic_imports[rel]:
            key = (rel, scope, call_kind, disp, arg_expr)
            observed_dynamic[key] += 1
            is_whitelisted = observed_dynamic[key] <= dyn_budget.get(key, 0)
            record(rel, pkg, lineno, disp, disp, is_whitelisted, None if is_whitelisted else resolve_file([disp]))

    pkg_sccs = _tarjan_sccs(pkg_set, pkg_edges)
    filtered_pkg_sccs = _tarjan_sccs(pkg_set, filtered_pkg_edges)
    cross_pkg_file_sccs = [
        comp for comp in _tarjan_sccs(set(file_to_pkg), file_edges) if len({file_to_pkg[f] for f in comp}) > 1
    ]
    stale_dynamic_whitelist = sorted(
        (*key, cap) for key, cap in dyn_budget.items() if observed_dynamic.get(key, 0) < cap
    )
    return {
        "pkg_sccs": pkg_sccs,
        "filtered_pkg_sccs": filtered_pkg_sccs,
        "cross_pkg_file_sccs": cross_pkg_file_sccs,
        "low_to_high": sorted(low_to_high),
        "target_synth_to_scripts": sorted(to_scripts),
        "stale_dynamic_whitelist": stale_dynamic_whitelist,
    }


_SUBPROCESS_SCRIPTS_PATH_RE = re.compile(
    r"(?:^|[/\s\"'])scripts/[^\s\"']+\.(?:py|mjs|sh)\b"
)
_SUBPROCESS_SCRIPTS_MOD_RE = re.compile(
    r"(?:^|\s)-m\s+scripts(?:\.[A-Za-z0-9_]+)*\b"
)
_SUBPROCESS_CALL_ATTRS = frozenset({"run", "Popen", "call", "check_call", "check_output", "system", "popen", "create_subprocess_exec", "create_subprocess_shell"})


_PATH_CONSTRUCTOR_NAMES = frozenset({"Path", "PurePath", "PurePosixPath", "PureWindowsPath", "PosixPath", "WindowsPath"})


def _extract_path_parts(expr: ast.AST, str_bindings: dict[str, str]) -> list[str]:
    """Extract ordered string path segments from Path(...), joinpath(...), os.path.join(...), and `/` expressions."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.Name) and expr.id in str_bindings:
        return [str_bindings[expr.id]]
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        return _extract_path_parts(expr.left, str_bindings) + _extract_path_parts(expr.right, str_bindings)
    if isinstance(expr, ast.Call):
        fn = expr.func
        is_path_ctor = (
            (isinstance(fn, ast.Name) and fn.id in _PATH_CONSTRUCTOR_NAMES)
            or (isinstance(fn, ast.Attribute) and fn.attr in _PATH_CONSTRUCTOR_NAMES)
        )
        is_joinpath = isinstance(fn, ast.Attribute) and fn.attr == "joinpath"
        is_os_join = isinstance(fn, ast.Attribute) and fn.attr == "join"
        if is_path_ctor or is_os_join:
            parts: list[str] = []
            for arg in expr.args:
                parts.extend(_extract_path_parts(arg, str_bindings))
            return parts
        if is_joinpath:
            parts = _extract_path_parts(fn.value, str_bindings)
            for arg in expr.args:
                parts.extend(_extract_path_parts(arg, str_bindings))
            return parts
    return []


def _expr_scripts_refs(expr: ast.AST, str_bindings: dict[str, str]) -> list[str]:
    """Return any scripts/ file or `-m scripts.*` references contained in an AST expression."""
    refs: list[str] = []
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        val = expr.value
        if _SUBPROCESS_SCRIPTS_PATH_RE.search(val) or _SUBPROCESS_SCRIPTS_MOD_RE.search(val):
            refs.append(val)
    elif isinstance(expr, ast.Name) and expr.id in str_bindings:
        refs.append(str_bindings[expr.id])
    elif isinstance(expr, ast.JoinedStr):
        joined = "".join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else "{}"
            for part in expr.values
        )
        if _SUBPROCESS_SCRIPTS_PATH_RE.search(joined) or _SUBPROCESS_SCRIPTS_MOD_RE.search(joined):
            refs.append(joined)
    elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        joined = "/".join(_extract_path_parts(expr, str_bindings))
        if joined and _SUBPROCESS_SCRIPTS_PATH_RE.search(joined):
            refs.append(joined)
        else:
            refs.extend(_expr_scripts_refs(expr.left, str_bindings))
            refs.extend(_expr_scripts_refs(expr.right, str_bindings))
    elif isinstance(expr, ast.Call):
        joined = "/".join(_extract_path_parts(expr, str_bindings))
        if joined and _SUBPROCESS_SCRIPTS_PATH_RE.search(joined):
            refs.append(joined)
        for arg in expr.args:
            refs.extend(_expr_scripts_refs(arg, str_bindings))
        for kw in expr.keywords:
            refs.extend(_expr_scripts_refs(kw.value, str_bindings))
    elif isinstance(expr, (ast.List, ast.Tuple)):
        elts = expr.elts
        for idx, elt in enumerate(elts):
            if (
                isinstance(elt, ast.Constant)
                and elt.value == "-m"
                and idx + 1 < len(elts)
            ):
                nxt = elts[idx + 1]
                mod_text: str | None = None
                if isinstance(nxt, ast.Constant) and isinstance(nxt.value, str):
                    mod_text = nxt.value
                elif isinstance(nxt, ast.Name) and nxt.id in str_bindings:
                    mod_text = str_bindings[nxt.id]
                elif isinstance(nxt, ast.JoinedStr) and nxt.values and isinstance(nxt.values[0], ast.Constant) and isinstance(nxt.values[0].value, str):
                    mod_text = nxt.values[0].value
                if mod_text and (mod_text == "scripts" or mod_text.startswith("scripts.")):
                    refs.append(f"-m {mod_text}")
            refs.extend(_expr_scripts_refs(elt, str_bindings))
    return refs


def _extract_subprocess_scripts_edges(tree: ast.Module) -> list[tuple[int, str]]:
    """Extract (lineno, target) for subprocess/command invocations targeting scripts/ or `-m scripts.*`."""
    str_bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets = [node.target.id]
            value = node.value
        else:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str) and (
            value.value == "scripts" or value.value.startswith("scripts.")
            or _SUBPROCESS_SCRIPTS_PATH_RE.search(value.value)
            or _SUBPROCESS_SCRIPTS_MOD_RE.search(value.value)
        ):
            for name in targets:
                str_bindings[name] = value.value
        else:
            refs = _expr_scripts_refs(value, str_bindings)
            if refs:
                for name in targets:
                    str_bindings[name] = refs[0]

    edges: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            for ref in _expr_scripts_refs(node, str_bindings):
                edges.add((node.lineno, f"subprocess:{ref}"))
        elif isinstance(node, ast.Call):
            fn = node.func
            is_subproc = (
                (isinstance(fn, ast.Attribute) and fn.attr in _SUBPROCESS_CALL_ATTRS)
                or (isinstance(fn, ast.Name) and fn.id in _SUBPROCESS_CALL_ATTRS)
            )
            if is_subproc:
                for arg in node.args:
                    for ref in _expr_scripts_refs(arg, str_bindings):
                        edges.add((node.lineno, f"subprocess:{ref}"))
                for kw in node.keywords:
                    for ref in _expr_scripts_refs(kw.value, str_bindings):
                        edges.add((node.lineno, f"subprocess:{ref}"))
    return sorted(edges)


def find_scripts_import_violations(
    root: Path,
    dynamic_whitelist: frozenset[tuple[str, str, str, str, str, int]] = DYNAMIC_IMPORT_WHITELIST,
) -> list[tuple[str, int, str]]:
    """Check Guard 3: targets/, factor_synthesis/, and tools/ have zero static/dynamic/subprocess edges to scripts/."""
    violations: list[tuple[str, int, str]] = []
    dyn_budget = _dynamic_whitelist_budget(dynamic_whitelist)
    observed_dynamic: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    for pkg in ("targets", "factor_synthesis", "tools"):
        for rel, path in _iter_active_py_files(root, root / pkg, include_frozen=True):
            text = path.read_text(encoding="utf-8")
            if "scripts" not in text:
                continue
            tree = ast.parse(text, filename=rel)
            for node in _iter_import_nodes(tree):
                for disp, _ in _resolve_import_targets(rel, node):
                    if disp.split(".")[0] == "scripts":
                        violations.append((rel, node.lineno, disp))
            if "import_module" in text or "__import__" in text:
                for lineno, scope, call_kind, disp, arg_expr in _extract_dynamic_imports(tree):
                    if disp.split(".")[0] == "scripts":
                        key = (rel, scope, call_kind, disp, arg_expr)
                        observed_dynamic[key] += 1
                        if observed_dynamic[key] > dyn_budget.get(key, 0):
                            violations.append((rel, lineno, disp))
            for lineno, target in _extract_subprocess_scripts_edges(tree):
                violations.append((rel, lineno, target))
    return sorted(set(violations))


def _scan_duckdb_and_paths_in_files(files: list[tuple[str, Path]]) -> tuple[dict[str, list[int]], list[tuple[str, int, str]]]:
    duckdb_lines: dict[str, list[int]] = {}
    hardcoded_paths: list[tuple[str, int, str]] = []
    for rel, path in files:
        lines, paths = _extract_duckdb_and_paths(rel, path.read_text(encoding="utf-8", errors="ignore"), None)
        if lines:
            duckdb_lines[rel] = lines
        hardcoded_paths.extend(paths)
    return duckdb_lines, hardcoded_paths


def find_duckdb_and_path_violations(
    root: Path,
    duckdb_ratchet: dict[str, int] = DUCKDB_CONNECT_RATCHET,
    scripts_path_ratchet: dict[str, int] = SCRIPTS_HARDCODED_PATH_RATCHET,
) -> dict[str, list]:
    """Check Guard 4 on core production dirs, root entry scripts, and ``scripts/``."""
    _, _, _, _, core_duckdb, core_paths = _scan_core_imports(root, CORE_PACKAGES)
    extra_files: list[tuple[str, Path]] = [
        (p.name, p) for p in sorted(root.glob("*.py")) if not _is_test_path(p.name)
    ]
    extra_files.extend(_iter_active_py_files(root, root / "factors"))

    extra_duckdb, extra_paths = _scan_duckdb_and_paths_in_files(extra_files)
    duckdb_lines = {**core_duckdb, **extra_duckdb}
    prod_paths = [*core_paths, *extra_paths]
    duckdb_violations: list[str] = []
    for rel, lines in sorted(duckdb_lines.items()):
        cap = duckdb_ratchet.get(rel, 0)
        if len(lines) > cap:
            duckdb_violations.append(f"{rel}:{lines} count={len(lines)} > cap={cap}")
    for rel, cap in sorted(duckdb_ratchet.items()):
        actual = len(duckdb_lines.get(rel, ()))
        if actual < cap:
            warnings.warn(f"Tighten DUCKDB_CONNECT_RATCHET for {rel}: {cap} -> {actual}", stacklevel=2)

    script_files = _iter_active_py_files(root, root / "scripts", include_frozen=True)
    script_path_violations: list[str] = []
    for rel, path in script_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        raw_count = text.count(("/" + "Users/")) + text.count(("/" + "Volumes/"))
        cap = scripts_path_ratchet.get(rel, 0)
        if raw_count <= cap:
            continue
        _, paths = _extract_duckdb_and_paths(rel, text, None)
        if len(paths) > cap:
            lines = [ln for _, ln, _ in paths]
            script_path_violations.append(f"{rel}:{lines} count={len(lines)} > cap={cap}")
    return {
        "duckdb_violations": duckdb_violations,
        "prod_hardcoded_paths": [f"{r}:{ln} ({v})" for r, ln, v in prod_paths],
        "script_hardcoded_paths": script_path_violations,
    }


_BROAD_EXCEPT_NAMES = frozenset({"Exception", "BaseException"})
_STMT_BODY_ONLY = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith)


def _is_broad_except_type(expr: ast.expr | None) -> bool:
    if expr is None:
        return True
    if isinstance(expr, ast.Name):
        return expr.id in _BROAD_EXCEPT_NAMES
    if isinstance(expr, ast.Attribute):
        return expr.attr in _BROAD_EXCEPT_NAMES and isinstance(expr.value, ast.Name) and expr.value.id == "builtins"
    if isinstance(expr, ast.Tuple):
        return any(_is_broad_except_type(elt) for elt in expr.elts)
    return False


def _iter_except_handlers(tree: ast.Module):
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, _COMPOUND_TRY):
            stack.extend(node.body)
            for handler in node.handlers:
                yield handler
                stack.extend(handler.body)
            if node.orelse:
                stack.extend(node.orelse)
            if node.finalbody:
                stack.extend(node.finalbody)
        elif isinstance(node, _STMT_BODY_ONLY):
            stack.extend(node.body)
        elif isinstance(node, _COMPOUND_WITH_ORELSE):
            stack.extend(node.body)
            if node.orelse:
                stack.extend(node.orelse)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                stack.extend(case.body)


def _extract_broad_except_lines(rel: str, text: str) -> list[int]:
    if "except" not in text:
        return []
    tree = ast.parse(text, filename=rel)
    return sorted(node.lineno for node in _iter_except_handlers(tree) if _is_broad_except_type(node.type))


def find_broad_except_violations(
    root: Path,
    packages: tuple[str, ...] = CORE_PACKAGES,
    broad_ratchet: dict[str, int] = BROAD_EXCEPT_RATCHET,
) -> list[str]:
    """Check Guard 6 shrink-only broad except ratchet on core packages and root non-test scripts."""
    files: list[tuple[str, Path]] = []
    for pkg in packages:
        files.extend(_iter_active_py_files(root, root / pkg))
    files.extend((p.name, p) for p in sorted(root.glob("*.py")) if not _is_test_path(p.name))

    broad_lines: dict[str, list[int]] = {}
    for rel, path in files:
        lines = _extract_broad_except_lines(rel, path.read_text(encoding="utf-8", errors="ignore"))
        if lines:
            broad_lines[rel] = lines

    violations: list[str] = []
    for rel, lines in sorted(broad_lines.items()):
        cap = broad_ratchet.get(rel, 0)
        if len(lines) > cap:
            violations.append(f"{rel}:{lines} count={len(lines)} > cap={cap}")
    for rel, cap in sorted(broad_ratchet.items()):
        actual = len(broad_lines.get(rel, ()))
        if actual < cap:
            warnings.warn(f"Tighten BROAD_EXCEPT_RATCHET for {rel}: {cap} -> {actual}", stacklevel=2)
    return violations


def find_doc_violations(
    root: Path,
    link_docs: tuple[str, ...] = ("README.md", "README.zh-CN.md"),
    cmd_docs: tuple[str, ...] = (),
) -> dict[str, list[str]]:
    """Check Guard 5 doc broken links and local pytest / --backend local examples."""
    broken_links: list[str] = []
    for doc_rel in link_docs:
        doc_path = root / doc_rel
        text = doc_path.read_text(encoding="utf-8")
        targets = [*_MD_LINK_RE.findall(text), *_MD_REF_LINK_RE.findall(text)]
        for target in targets:
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_target = target.split("#", 1)[0].strip()
            if rel_target and not (doc_path.parent / rel_target).exists():
                broken_links.append(f"{doc_rel} -> {target}")

    local_pytest_cmds: list[str] = []
    for doc_rel in cmd_docs:
        in_fence = False
        prev_line = ""
        for lineno, line in enumerate((root / doc_rel).read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                prev_line = line
                continue
            is_indented_code = (
                not in_fence
                and bool(stripped)
                and line.startswith(("    ", "\t"))
                and not _INDENTED_LIST_RE.match(line)
            )
            if in_fence or is_indented_code:
                if _LOCAL_CMD_RE.search(line) and '"pytest":' not in line:
                    tag = "codeblock" if in_fence else "indented"
                    local_pytest_cmds.append(f"{doc_rel}:{lineno} [{tag}]: {stripped}")
            else:
                prev_stripped = prev_line.rstrip()
                prev_continued = bool(
                    prev_stripped
                    and prev_stripped.endswith(("或", "、", ",", "and", "or"))
                    and _PROHIBITION_RE.search(prev_stripped)
                    and _PROHIBITION_TOPIC_RE.search(prev_stripped)
                )
                for m in _INLINE_CODE_RE.finditer(line):
                    span = m.group(1)
                    if not _LOCAL_CMD_RE.search(span):
                        continue
                    left_seps = list(_CLAUSE_SEP_RE.finditer(line[: m.start()]))
                    sent_start = left_seps[-1].end() if left_seps else 0
                    right_sep = _CLAUSE_SEP_RE.search(line[m.end() :])
                    sent_end = m.end() + right_sep.start() if right_sep else len(line)
                    clause = line[sent_start:sent_end]
                    if (
                        (_PROHIBITION_RE.search(clause) and _PROHIBITION_TOPIC_RE.search(clause))
                        or (sent_start == 0 and prev_continued)
                        or ("--backend" not in span and "云端" in clause)
                    ):
                        continue
                    local_pytest_cmds.append(f"{doc_rel}:{lineno}: `{span}`")
            prev_line = line
    return {"broken_links": broken_links, "local_pytest_cmds": local_pytest_cmds}


def test_guard1_zero_package_and_cross_package_file_sccs() -> None:
    """Guard 1: zero cross-pkg file SCCs, zero filtered pkg SCCs, and zero raw top-level pkg SCCs."""
    assert KNOWN_LEGACY_PKG_SCCS == ()
    assert LOW_TO_HIGH_WHITELIST == frozenset()
    assert DYNAMIC_IMPORT_WHITELIST == frozenset()
    res = find_import_boundary_violations(ROOT)
    assert res["cross_pkg_file_sccs"] == [], f"Cross-package file SCCs detected: {res['cross_pkg_file_sccs']}"
    assert res["filtered_pkg_sccs"] == [], f"Filtered package-level SCCs detected: {res['filtered_pkg_sccs']}"
    assert res["pkg_sccs"] == [], f"Top-level package SCCs detected: {res['pkg_sccs']}"


def test_guard2_no_low_to_high_reverse_imports() -> None:
    """Guard 2: utils/slots/data_pipeline must not reverse-import higher packages."""
    res = find_import_boundary_violations(ROOT)
    assert res["low_to_high"] == [], f"Low-to-high reverse imports detected: {res['low_to_high']}"
    assert res["stale_dynamic_whitelist"] == [], (
        f"Obsolete DYNAMIC_IMPORT_WHITELIST entries disappeared from source; remove to tighten: {res['stale_dynamic_whitelist']}"
    )


def test_guard3_targets_and_factor_synthesis_never_import_scripts() -> None:
    """Guard 3: targets/, factor_synthesis/, and tools/ have 0 static/dynamic/subprocess edges to scripts/."""
    assert find_scripts_import_violations(ROOT) == []
    res = find_import_boundary_violations(ROOT)
    assert res["target_synth_to_scripts"] == [], f"targets/factor_synthesis/tools dynamic scripts/ edges: {res['target_synth_to_scripts']}"
    stale_scripts = [entry for entry in res["stale_dynamic_whitelist"] if entry[3].split(".")[0] == "scripts"]
    assert stale_scripts == [], f"Obsolete scripts DYNAMIC_IMPORT_WHITELIST entries: {stale_scripts}"


@pytest.mark.parametrize(
    ("case_id", "stmt", "expected_substr"),
    [
        (
            "path_ctor_div",
            'subprocess.run([sys.executable, Path("scripts") / "build_jq_strategy.py"])',
            "scripts/build_jq_strategy.py",
        ),
        (
            "path_ctor_multi_args",
            'subprocess.run([sys.executable, Path("scripts", "build_jq_strategy.py")])',
            "scripts/build_jq_strategy.py",
        ),
        (
            "path_joinpath",
            'subprocess.run([sys.executable, Path("scripts").joinpath("alignment", "alignment_cycle.py")])',
            "scripts/alignment/alignment_cycle.py",
        ),
        (
            "os_path_join",
            'subprocess.run([sys.executable, os.path.join("scripts", "build_jq_strategy.py")])',
            "scripts/build_jq_strategy.py",
        ),
    ],
)
def test_guard3_catches_path_constructor_scripts_edge(
    tmp_path: Path, case_id: str, stmt: str, expected_substr: str
) -> None:
    """NERE-3277 Gate 1 R1 P1-1: Guard 3 catches Path('scripts') / ..., Path('scripts', ...), joinpath, and os.path.join."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "runner.py").write_text(
        f"import os, subprocess, sys\nfrom pathlib import Path\n{stmt}\n",
        encoding="utf-8",
    )
    violations = find_scripts_import_violations(tmp_path)
    assert any(
        path == "tools/runner.py" and expected_substr in target
        for path, _, target in violations
    ), f"{case_id}: expected {expected_substr} in {violations}"


def test_guard3_catches_tools_static_dynamic_and_subprocess_scripts_edges(tmp_path: Path) -> None:
    """NERE-3277 Guard 3 regression: tools/ static, dynamic, and subprocess edges to scripts/ fail."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "tools" / "bad_runner.py").write_text(
        "import importlib\n"
        "import subprocess\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from scripts.alignment import alignment_cycle\n"
        "def run_all(root: Path):\n"
        "    importlib.import_module('scripts.build_jq_strategy')\n"
        "    script = root / 'scripts' / 'build_jq_strategy.py'\n"
        "    subprocess.run([sys.executable, str(script)])\n"
        "    subprocess.run([sys.executable, '-m', 'scripts.alignment.strategy_cycle'])\n"
        "    subprocess.run('python3 -m scripts.build_jq_strategy --help', shell=True)\n",
        encoding="utf-8",
    )
    violations = find_scripts_import_violations(tmp_path, dynamic_whitelist=frozenset())
    targets = {item[2] for item in violations}
    assert "scripts.alignment" in targets
    assert "scripts.build_jq_strategy" in targets
    assert any("build_jq_strategy.py" in t for t in targets)
    assert any("-m scripts.alignment.strategy_cycle" in t for t in targets)
    assert any("-m scripts.build_jq_strategy" in t for t in targets)


def test_guard4_duckdb_connect_ratchet_and_no_hardcoded_local_paths() -> None:
    """Guard 4: no new bare duckdb.connect( or local-user-path local-volume-path literals in production code."""
    res = find_duckdb_and_path_violations(ROOT)
    assert res["duckdb_violations"] == [], f"Bare duckdb.connect( violations: {res['duckdb_violations']}"
    assert res["prod_hardcoded_paths"] == [], f"Hardcoded local paths in prod: {res['prod_hardcoded_paths']}"
    assert res["script_hardcoded_paths"] == [], f"New hardcoded paths in scripts/: {res['script_hardcoded_paths']}"


def test_guard5_doc_links_local_pytest_redline_and_retired_assets() -> None:
    """Guard 5: 0 broken links, no local pytest examples, and retired assets stay deleted."""
    doc_res = find_doc_violations(ROOT)
    assert doc_res["broken_links"] == [], f"Broken Markdown links: {doc_res['broken_links']}"
    assert doc_res["local_pytest_cmds"] == [], f"Local pytest/--backend local examples: {doc_res['local_pytest_cmds']}"
    revived = [rel for rel in RETIRED_ASSETS if (ROOT / rel).exists()]
    assert revived == [], f"Retired legacy assets reappeared: {revived}"


def test_guard6_broad_except_ratchet() -> None:
    """Guard 6: broad except handlers in core packages and root entrypoints only shrink."""
    violations = find_broad_except_violations(ROOT)
    assert violations == [], f"Broad except ratchet violations: {violations}"


def test_3a1_ce1_catches_synthetic_cycle_and_deferred_reverse_import(tmp_path: Path) -> None:
    """3A1-CE1: synthetic 2-pkg cycle (incl. deferred local import) & utils->targets fail."""
    for pkg in ("utils", "slots", "targets", "scripts", "factor_synthesis"):
        (tmp_path / pkg).mkdir()
        (tmp_path / pkg / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "utils" / "x.py").write_text("import slots.y\ndef f():\n    from targets import z\n", encoding="utf-8")
    (tmp_path / "slots" / "y.py").write_text("def g():\n    from utils import x\n", encoding="utf-8")
    (tmp_path / "targets" / "z.py").write_text("def h():\n    import scripts.run\n", encoding="utf-8")
    (tmp_path / "scripts" / "run.py").write_text("", encoding="utf-8")

    res = find_import_boundary_violations(tmp_path, whitelist=frozenset())
    assert ["slots", "utils"] in res["pkg_sccs"]
    assert ["slots/y.py", "utils/x.py"] in res["cross_pkg_file_sccs"]
    assert ("utils/x.py", 3, "targets.z") in res["low_to_high"]
    assert ("targets/z.py", 2, "scripts.run") in res["target_synth_to_scripts"]
    assert ("targets/z.py", 2, "scripts.run") in find_scripts_import_violations(tmp_path)


def test_3a1_ce2_catches_new_duckdb_connect_and_hardcoded_paths(tmp_path: Path) -> None:
    """3A1-CE2: synthetic bare duckdb.connect( and local-volume-path local-user-path literals fail."""
    (tmp_path / "utils").mkdir()
    (tmp_path / "backtest_and_analysis").mkdir()
    (tmp_path / "utils" / "bad_db.py").write_text("import duckdb\nc = duckdb.connect('x.db')\n", encoding="utf-8")
    (tmp_path / "backtest_and_analysis" / "bad_path.py").write_text(
        f"P = {'/' + 'Volumes/example/x'!r}\nQ = {'/' + 'Users/alice/y'!r}\n", encoding="utf-8"
    )
    res = find_duckdb_and_path_violations(tmp_path, duckdb_ratchet={}, scripts_path_ratchet={})
    assert any("utils/bad_db.py:[2]" in item for item in res["duckdb_violations"])
    assert any("backtest_and_analysis/bad_path.py:1" in item for item in res["prod_hardcoded_paths"])
    assert any("backtest_and_analysis/bad_path.py:2" in item for item in res["prod_hardcoded_paths"])


def test_3a1_ce3_catches_broken_doc_links_and_local_pytest_commands(tmp_path: Path) -> None:
    """3A1-CE3: broken relative link & local pytest/--backend local commands fail; prohibition prose passes."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "ok.md").write_text("# OK\n", encoding="utf-8")
    (tmp_path / "docs" / "SYSTEM_INDEX.md").write_text(
        "[good](ok.md#top)\n[bad](missing.md)\n"
        "严禁本机运行 `pytest` 或 `--backend local`。\n"
        "```bash\npytest tests/\n```\n"
        "Run `python -m tools.test_runner --backend local`.\n",
        encoding="utf-8",
    )
    res = find_doc_violations(tmp_path, link_docs=("docs/SYSTEM_INDEX.md",), cmd_docs=("docs/SYSTEM_INDEX.md",))
    assert res["broken_links"] == ["docs/SYSTEM_INDEX.md -> missing.md"]
    assert any("pytest tests/" in item for item in res["local_pytest_cmds"])
    assert any("--backend local" in item for item in res["local_pytest_cmds"])
    assert not any("严禁" in item for item in res["local_pytest_cmds"])


def test_package_cycle_even_with_reverse_edge_exception(tmp_path: Path) -> None:
    """Blocker 1 regression: raw pkg_sccs reports package cycles independent of Guard 2 whitelist."""
    for name, content in {
        "utils/a.py": "import slots.b\n",
        "utils/d.py": "",
        "slots/c.py": "import utils.d\n",
        "slots/b.py": "",
    }.items():
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(content, encoding="utf-8")
    res = find_import_boundary_violations(tmp_path, whitelist=frozenset({("utils/a.py", "slots.b")}))
    assert res["cross_pkg_file_sccs"] == []
    assert res["pkg_sccs"] == [["slots", "utils"]]


def test_no_new_submodule_edge_under_existing_exception(tmp_path: Path) -> None:
    """Blocker 3 regression: whitelisting slots or slots.alpha must not exempt slots.beta or subpkg."""
    (tmp_path / "utils").mkdir()
    (tmp_path / "slots" / "subpkg").mkdir(parents=True)
    (tmp_path / "utils/x.py").write_text(
        "from slots import alpha\nfrom slots import beta\nfrom slots import subpkg\n", encoding="utf-8"
    )
    (tmp_path / "slots/alpha.py").write_text("", encoding="utf-8")
    (tmp_path / "slots/beta.py").write_text("", encoding="utf-8")
    (tmp_path / "slots/subpkg/__init__.py").write_text("", encoding="utf-8")
    res = find_import_boundary_violations(tmp_path, whitelist=frozenset({("utils/x.py", "slots.alpha")}))
    assert res["low_to_high"] == [("utils/x.py", 2, "slots.beta"), ("utils/x.py", 3, "slots.subpkg")]
    res_pkg = find_import_boundary_violations(tmp_path, whitelist=frozenset({("utils/x.py", "slots")}))
    assert res_pkg["low_to_high"] == [
        ("utils/x.py", 1, "slots.alpha"),
        ("utils/x.py", 2, "slots.beta"),
        ("utils/x.py", 3, "slots.subpkg"),
    ]


def test_prefix_cut_matches_full_ast_parse_on_deferred_multiline_and_triple_quotes() -> None:
    """Leader B2 regression: prefix-cut matches full AST on deferred, multiline, and triple-quote fallback."""
    samples = [
        (
            "deferred_and_multiline.py",
            "from utils.a import (\n    x,\n    y,\n)\n"
            "def f():\n    import slots.b\n    return 1\n"
            "@dec\ndef g():\n    return 2\n"
            "class C:\n    pass\n",
        ),
        (
            "triple_quote_fallback.py",
            "def f():\n    import utils.a\n    doc = '''hello\ndef fake():\n    pass\n'''\n"
            "def real_after():\n    return 1\n",
        ),
    ]
    for rel, text in samples:
        full_tree = ast.parse(text, filename=rel)
        cut_tree = _parse_imports_prefix_cut(rel, text)
        assert cut_tree is not None
        expected = [
            (node.lineno, disp, cands)
            for node in _iter_import_nodes(full_tree)
            for disp, cands in _resolve_import_targets(rel, node)
        ]
        actual = [
            (node.lineno, disp, cands)
            for node in _iter_import_nodes(cut_tree)
            for disp, cands in _resolve_import_targets(rel, node)
        ]
        assert actual == expected


def test_duckdb_direct_calls_in_alias_and_parameter_forms(tmp_path: Path) -> None:
    """Blocker 4 regression: alias `db.connect`, `(db.connect)(...)`, parameter `duckdb.connect`, and late-import BFS."""
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils/a.py").write_text('import duckdb as db\nc = db.connect("x.db")\nc2 = (db.connect)("x.db")\n', encoding="utf-8")
    (tmp_path / "utils/b.py").write_text('def open_store(duckdb):\n    return duckdb.connect("x.db")\n', encoding="utf-8")
    (tmp_path / "utils/c.py").write_text(
        'def open_late():\n    return conn_fn("x.db")\nfrom duckdb import connect as conn_fn\n',
        encoding="utf-8",
    )
    res = find_duckdb_and_path_violations(tmp_path, duckdb_ratchet={}, scripts_path_ratchet={})
    assert any("utils/a.py:[2, 3]" in v for v in res["duckdb_violations"])
    assert any("utils/b.py:[2]" in v for v in res["duckdb_violations"])
    assert any("utils/c.py:[2]" in v for v in res["duckdb_violations"])


def test_dynamic_imports_caught_by_guard2_and_guard3(tmp_path: Path) -> None:
    """CB-2 regression: dynamic imports (importlib/import_module/__import__/f-string/const dict) fail Guards 2 & 3."""
    for pkg in ("factor_synthesis", "utils", "slots", "backtest_and_analysis", "scripts"):
        (tmp_path / pkg).mkdir()
        (tmp_path / pkg / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "factor_synthesis" / "h.py").write_text(
        'import importlib\n'
        'from importlib import import_module as im\n'
        'def run(n):\n'
        '    importlib.import_module(f"scripts.{n}")\n'
        '    __import__("scripts.foo")\n'
        '    im("scripts.bar")\n',
        encoding="utf-8",
    )
    (tmp_path / "utils" / "b.py").write_text(
        'import importlib\n'
        'from importlib import import_module\n'
        'MODS = {"k": "slots.x"}\n'
        'def bridge(k):\n'
        '    importlib.import_module("backtest_and_analysis.ev")\n'
        '    importlib.import_module(MODS[k])\n'
        '    import_module("factor_mining.m")\n',
        encoding="utf-8",
    )

    assert find_scripts_import_violations(tmp_path, dynamic_whitelist=frozenset()) == [
        ("factor_synthesis/h.py", 4, "scripts"),
        ("factor_synthesis/h.py", 5, "scripts.foo"),
        ("factor_synthesis/h.py", 6, "scripts.bar"),
    ]
    res = find_import_boundary_violations(tmp_path, whitelist=frozenset(), dynamic_whitelist=frozenset())
    assert res["target_synth_to_scripts"] == [
        ("factor_synthesis/h.py", 4, "scripts"),
        ("factor_synthesis/h.py", 5, "scripts.foo"),
        ("factor_synthesis/h.py", 6, "scripts.bar"),
    ]
    assert res["low_to_high"] == [
        ("utils/b.py", 5, "backtest_and_analysis.ev"),
        ("utils/b.py", 6, "slots.x"),
        ("utils/b.py", 7, "factor_mining.m"),
    ]
    # Exact whitelist only exempts exact entry; obsolete whitelist entry is flagged as stale.
    scoped = find_import_boundary_violations(
        tmp_path,
        whitelist=frozenset(),
        dynamic_whitelist=frozenset({
            ("utils/b.py", "bridge", "importlib.import_module", "slots.x", "MODS[k]", 1),
            ("utils/b.py", "bridge", "importlib.import_module", "slots.retired", "MODS['retired']", 1),
        }),
    )
    assert scoped["low_to_high"] == [
        ("utils/b.py", 5, "backtest_and_analysis.ev"),
        ("utils/b.py", 7, "factor_mining.m"),
    ]
    assert scoped["stale_dynamic_whitelist"] == [
        ("utils/b.py", "bridge", "importlib.import_module", "slots.retired", "MODS['retired']", 1)
    ]






def test_dynamic_import_literal_relative_package(tmp_path: Path) -> None:
    """Blocker 2 regression: relative dynamic imports with literal package= resolve to top-level target."""
    sources = {
        "utils/b.py": 'from importlib import import_module\nimport_module(".ev", package="backtest_and_analysis")\n',
        "factor_synthesis/h.py": 'import importlib\nimportlib.import_module(".foo", "scripts")\n',
    }
    for rel, src in sources.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    res = find_import_boundary_violations(tmp_path, dynamic_whitelist=frozenset())
    expected = [("factor_synthesis/h.py", 2, "scripts.foo")]
    assert res["low_to_high"] == [("utils/b.py", 2, "backtest_and_analysis.ev")]
    assert res["target_synth_to_scripts"] == expected
    assert find_scripts_import_violations(tmp_path, frozenset()) == expected


def test_relative_dynamic_import_preserves_level(tmp_path: Path) -> None:
    """Blocker 2 round-2 regression: preserve dot count for relative f-strings across package levels."""
    path = tmp_path / "factor_synthesis/h.py"
    path.parent.mkdir()
    path.write_text(
        'import importlib\n'
        'leaf = "foo"\n'
        'importlib.import_module(f"..{leaf}", "scripts")\n',
        encoding="utf-8",
    )
    res = find_import_boundary_violations(tmp_path, dynamic_whitelist=frozenset())
    assert res["target_synth_to_scripts"] == []
    assert find_scripts_import_violations(tmp_path, frozenset()) == []

    sub_dir = tmp_path / "sub_case"
    sub_file = sub_dir / "factor_synthesis/h.py"
    sub_file.parent.mkdir(parents=True)
    sub_file.write_text(
        'import importlib\n'
        'leaf = "foo"\n'
        'importlib.import_module(f"..{leaf}", package="scripts.sub")\n',
        encoding="utf-8",
    )
    expected_sub = [("factor_synthesis/h.py", 3, "scripts")]
    assert find_import_boundary_violations(sub_dir, dynamic_whitelist=frozenset())["target_synth_to_scripts"] == expected_sub
    assert find_scripts_import_violations(sub_dir, frozenset()) == expected_sub


def test_reference_links_and_indented_commands(tmp_path: Path) -> None:
    """Blocker 5 regression: catch reference links, indented code blocks, and same-line/cross-line local commands."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/SYSTEM_INDEX.md").write_text(
        "[bad][ref]\n\n[ref]: missing.md\n\n"
        "    pytest tests/\n\n禁止写真实库。\n"
        "Run `python -m tools.test_runner --backend local`.\n"
        "禁止写真实库。运行 `pytest tests/extra.py`。\n",
        encoding="utf-8",
    )
    res = find_doc_violations(tmp_path, link_docs=("docs/SYSTEM_INDEX.md",), cmd_docs=("docs/SYSTEM_INDEX.md",))
    assert any("missing.md" in v for v in res["broken_links"])
    assert any("pytest tests/" in v for v in res["local_pytest_cmds"])
    assert any("--backend local" in v for v in res["local_pytest_cmds"])
    assert any("pytest tests/extra.py" in v for v in res["local_pytest_cmds"])


def test_broad_except_ratchet_catches_all_four_forms_and_over_cap(tmp_path: Path) -> None:
    """A-CE1: detect bare except, Exception, BaseException, builtins.*, and nested tuples above cap."""
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils/a.py").write_text(
        "def f():\n"
        "    try:\n        pass\n    except Exception:\n        pass\n"
        "    try:\n        pass\n    except BaseException:\n        pass\n"
        "    try:\n        pass\n    except:\n        pass\n"
        "    try:\n        pass\n    except (ValueError, Exception):\n        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "utils/b.py").write_text(
        "import builtins\n"
        "def g():\n"
        "    try:\n        pass\n    except builtins.Exception:\n        pass\n"
        "    try:\n        pass\n    except (KeyError, (ValueError, builtins.BaseException)):\n        pass\n",
        encoding="utf-8",
    )
    violations = find_broad_except_violations(
        tmp_path,
        broad_ratchet={"utils/a.py": 3, "utils/b.py": 1},
    )
    assert violations == [
        "utils/a.py:[4, 8, 12, 16] count=4 > cap=3",
        "utils/b.py:[5, 9] count=2 > cap=1",
    ]


@pytest.mark.parametrize(
    ("rel", "source", "expected_line"),
    [
        ("utils/new_mod.py", "try:\n    pass\nexcept Exception:\n    pass\n", 3),
        ("run_new.py", "try:\n    pass\nexcept Exception:\n    pass\n", 3),
        ("utils/sample.py", "try:\n    pass\n\fexcept Exception:\n    pass\n", 3),
    ],
    ids=["core_pkg", "root_entrypoint", "formfeed_leading_ws"],
)
def test_broad_except_ratchet_unregistered_defaults_to_zero(
    tmp_path: Path, rel: str, source: str, expected_line: int
) -> None:
    """A-CE2: unregistered core package file or root entrypoint defaults to cap=0 (incl. formfeed whitespace)."""
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    compile(source, str(p), "exec")
    p.write_text(source, encoding="utf-8")
    assert find_broad_except_violations(tmp_path, broad_ratchet={}) == [
        f"{rel}:[{expected_line}] count=1 > cap=0"
    ]


def test_broad_except_ratchet_warns_when_below_cap(tmp_path: Path) -> None:
    """A-CE3: fewer broad except handlers than cap passes with a Tighten warning."""
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils/shrunk.py").write_text("try:\n    pass\nexcept Exception:\n    pass\n", encoding="utf-8")
    with pytest.warns(UserWarning, match=r"Tighten BROAD_EXCEPT_RATCHET for utils/shrunk\.py: 2 -> 1"):
        violations = find_broad_except_violations(tmp_path, broad_ratchet={"utils/shrunk.py": 2})
    assert violations == []


def test_broad_except_ratchet_ignores_specific_exceptions(tmp_path: Path) -> None:
    """A-CE4: specific exception classes and tuples do not trigger broad except counts."""
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils/clean.py").write_text(
        "import duckdb\n"
        "def f():\n"
        "    try:\n        pass\n    except ValueError:\n        pass\n"
        "    try:\n        pass\n    except (KeyError, TypeError):\n        pass\n"
        "    try:\n        pass\n    except duckdb.BinderException:\n        pass\n",
        encoding="utf-8",
    )
    assert find_broad_except_violations(tmp_path, broad_ratchet={}) == []


def test_broad_except_ratchet_excludes_non_core_dirs(tmp_path: Path) -> None:
    """A-CE5: tests/, scripts/, factors/, and frozen subdirs are ignored."""
    for rel in (
        "tests/sample.py",
        "scripts/sample.py",
        "factors/sample.py",
        "utils/tests/helper.py",
        "utils/test_mod.py",
        "conftest.py",
        "test_root.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("try:\n    pass\nexcept:\n    pass\ntry:\n    pass\nexcept Exception:\n    pass\n", encoding="utf-8")
    assert find_broad_except_violations(tmp_path, broad_ratchet={}) == []


_IMPORTER_VERIFIER_MODULES = (
    "tools.backtest_backends.importer",
    "tools.backtest_backends._contract_specs",
    "tools.backtest_backends._checks_fills",
    "tools.backtest_backends._checks_ledger",
    "tools.backtest_backends._reconcile_i5",
)


def find_tools_boundary_violations(root: Path) -> dict[str, list]:
    """Check Guard 7: zero tools/ subpackage SCCs, zero backtest_backends->agent_harness, zero crypto_perp_native->importer."""
    subpkg_nodes: set[str] = set()
    subpkg_edges: dict[str, set[str]] = defaultdict(set)
    bb_to_ah: list[tuple[str, int, str]] = []
    cp_to_imp: list[tuple[str, int, str]] = []
    files = _iter_active_py_files(root, root / "tools")
    for rel, path in files:
        parts = rel.split("/")
        if len(parts) < 2:
            continue
        src_sp = f"tools/{parts[1][:-3] if len(parts) == 2 and parts[1].endswith('.py') else parts[1]}"
        subpkg_nodes.add(src_sp)
        text = path.read_text(encoding="utf-8")
        if "import" not in text and "import_module" not in text and "__import__" not in text:
            continue
        tree = ast.parse(text, filename=rel)
        entries: list[tuple[int, str]] = []
        for node in _iter_import_nodes(tree):
            for disp, cands in _resolve_import_targets(rel, node):
                mod = cands[0] if len(cands) == 2 and cands[0].startswith("tools.") else disp
                entries.append((node.lineno, mod))
        if "import_module" in text or "__import__" in text:
            for lineno, _scope, _kind, disp, _arg in _extract_dynamic_imports(tree):
                entries.append((lineno, disp))
        for lineno, mod in entries:
            if not mod.startswith("tools."):
                continue
            mparts = mod.split(".")
            if len(mparts) >= 2:
                tgt_sp = f"tools/{mparts[1]}"
                subpkg_nodes.add(tgt_sp)
                if tgt_sp != src_sp:
                    subpkg_edges[src_sp].add(tgt_sp)
            if rel.startswith("tools/backtest_backends/") and (mod == "tools.agent_harness" or mod.startswith("tools.agent_harness.")):
                bb_to_ah.append((rel, lineno, mod))
            if rel.startswith("tools/backtest_backends/crypto_perp_native/") and any(
                mod == target or mod.startswith(f"{target}.") for target in _IMPORTER_VERIFIER_MODULES
            ):
                cp_to_imp.append((rel, lineno, mod))
    return {
        "tools_subpkg_sccs": _tarjan_sccs(subpkg_nodes, subpkg_edges),
        "backtest_backends_to_agent_harness": sorted(set(bb_to_ah)),
        "crypto_perp_native_to_importer": sorted(set(cp_to_imp)),
    }


def test_guard7_tools_subpackage_sccs_and_backend_isolation() -> None:
    """Guard 7: zero tools/ subpackage SCCs, zero backtest_backends->agent_harness, zero crypto_perp_native->importer."""
    res = find_tools_boundary_violations(ROOT)
    assert res["tools_subpkg_sccs"] == [], f"tools/ subpackage SCCs detected: {res['tools_subpkg_sccs']}"
    assert res["backtest_backends_to_agent_harness"] == [], (
        f"Forbidden tools/backtest_backends -> tools/agent_harness imports: {res['backtest_backends_to_agent_harness']}"
    )
    assert res["crypto_perp_native_to_importer"] == [], (
        f"Forbidden crypto_perp_native -> importer imports: {res['crypto_perp_native_to_importer']}"
    )


def test_guard7_catches_tools_reverse_edges_and_engine_importer_coupling(tmp_path: Path) -> None:
    """NERE-3272 Spec-First #4: synthetic reverse edges under tools/ are intercepted by Guard 7."""
    files = {
        "tools/__init__.py": "",
        "tools/agent_harness/__init__.py": "",
        "tools/agent_harness/backtest.py": "from tools.backtest_backends import launcher\n",
        "tools/backtest_backends/__init__.py": "",
        "tools/backtest_backends/launcher.py": (
            "from tools.agent_harness.runner import run_cmd\n"
            "import importlib\n"
            "def f():\n"
            "    importlib.import_module('tools.agent_harness.cli')\n"
        ),
        "tools/backtest_backends/importer.py": "",
        "tools/backtest_backends/_contract_specs.py": "",
        "tools/backtest_backends/crypto_perp_native/__init__.py": "",
        "tools/backtest_backends/crypto_perp_native/engine.py": (
            "def run():\n"
            "    from tools.backtest_backends.importer import L2OrderbookStream\n"
            "    from tools.backtest_backends._contract_specs import ImportVerificationOptions\n"
        ),
    }
    for rel, src in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    res = find_tools_boundary_violations(tmp_path)
    assert ["tools/agent_harness", "tools/backtest_backends"] in res["tools_subpkg_sccs"]
    assert ("tools/backtest_backends/launcher.py", 1, "tools.agent_harness.runner.run_cmd") in res["backtest_backends_to_agent_harness"]
    assert ("tools/backtest_backends/launcher.py", 4, "tools.agent_harness.cli") in res["backtest_backends_to_agent_harness"]
    assert res["crypto_perp_native_to_importer"] == [
        ("tools/backtest_backends/crypto_perp_native/engine.py", 2, "tools.backtest_backends.importer.L2OrderbookStream"),
        ("tools/backtest_backends/crypto_perp_native/engine.py", 3, "tools.backtest_backends._contract_specs.ImportVerificationOptions"),
    ]
