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

# Guard 1 shrink-only baseline for raw unfiltered package-level SCCs (Phase 1-2 legacy utils edges).
KNOWN_LEGACY_PKG_SCCS: tuple[frozenset[str], ...] = (
    frozenset({"backtest_and_analysis", "data_pipeline", "slots", "utils"}),
)

# Guard 2 shrink-only historical exceptions: exact (source_rel, imported_module) pairs.
# Do NOT add new entries; remove entries as legacy reverse edges are eliminated.
LOW_TO_HIGH_WHITELIST: frozenset[tuple[str, str]] = frozenset({
    ("utils/bar_evaluation/__init__.py", "backtest_and_analysis.time_series.evaluator"),
    ("utils/bar_evaluation/grid_validation.py", "backtest_and_analysis.time_series.evaluator"),
    ("utils/bar_evaluation/grid_validation.py", "backtest_and_analysis.time_series.labels"),
    ("utils/bar_evaluation/inference_validation.py", "backtest_and_analysis.evaluation.calibration"),
    ("utils/bar_evaluation/inference_validation.py", "backtest_and_analysis.evaluation.types"),
    ("utils/bar_evaluation/interval_validation.py", "backtest_and_analysis.evaluation.calibration"),
    ("utils/bar_evaluation/interval_validation.py", "backtest_and_analysis.evaluation.cross_section"),
    ("utils/bar_evaluation/interval_validation.py", "backtest_and_analysis.evaluation.types"),
    ("utils/bar_evaluation/interval_validation.py", "backtest_and_analysis.time_series.inference"),
    ("utils/bar_evaluation/labels_validation.py", "backtest_and_analysis.evaluation.cross_section"),
    ("utils/bar_evaluation/labels_validation.py", "backtest_and_analysis.evaluation.kernels"),
    ("utils/bar_evaluation/labels_validation.py", "backtest_and_analysis.evaluation.time_series"),
    ("utils/bar_evaluation/labels_validation.py", "backtest_and_analysis.time_series.evaluator"),
    ("utils/bar_evaluation/labels_validation.py", "backtest_and_analysis.time_series.labels"),
    ("utils/bar_evaluation/schema.py", "backtest_and_analysis.time_series"),
    ("utils/bar_evaluation/validation.py", "backtest_and_analysis.time_series.evaluator"),
    ("utils/market_db/research.py", "slots"),
    ("utils/market_db/research.py", "slots.jq_ashare_local"),
})

# Dynamic import shrink-only controlled whitelist: (source_rel, scope, call_kind, target, arg_expr) -> (max_calls, purpose).
# Covers the 3 known runtime dynamic bridges (5 exact call sites); do NOT add new entries; remove as bridges retire.
DYNAMIC_IMPORT_REASONS: dict[tuple[str, str, str, str, str], tuple[int, str]] = {
    ("utils/factor_core/bar_bridge.py", "evaluate_bar_factor", "importlib.import_module", "backtest_and_analysis.time_series.evaluator", "'backtest_and_analysis.time_series.evaluator'"): (
        1,
        "utils -> backtest_and_analysis: lazy runtime registration bridge for evaluate_bar_factor",
    ),
    ("utils/slots/registry.py", "resolve_slot_runtime", "importlib.import_module", "slots.jq_ashare_local", "_BUILTIN_PROVIDER_MODULES[provider_kind]"): (
        1,
        "utils -> slots: lazy builtin provider registration for jq_ashare_local",
    ),
    ("utils/slots/registry.py", "resolve_panel_reader_class", "importlib.import_module", "slots.jq_ashare_local", "_BUILTIN_DOMAIN_MODULES[market_domain]"): (
        1,
        "utils -> slots: lazy builtin domain reader class registration for jq_ashare_local",
    ),
    ("utils/slots/registry.py", "resolve_panel_reader", "importlib.import_module", "slots.jq_ashare_local", "_BUILTIN_DOMAIN_MODULES[market_domain]"): (
        1,
        "utils -> slots: lazy builtin domain reader factory registration for jq_ashare_local",
    ),
}
DYNAMIC_IMPORT_WHITELIST: frozenset[tuple[str, str, str, str, str, int]] = frozenset(
    (*key, cap) for key, (cap, _) in DYNAMIC_IMPORT_REASONS.items()
)

# Guard 4 shrink-only ratchet for bare `duckdb.connect(` calls (file -> max count).
DUCKDB_CONNECT_RATCHET: dict[str, int] = {
    "tools/demo_cli.py": 2,
    "utils/bar_evaluation/query.py": 1,
    "utils/data_revision.py": 2,
    "utils/data_store.py": 13,
    "utils/database_copy.py": 2,
    "utils/duckdb_adapter.py": 1,
    "utils/duckdb_results_writer.py": 2,
    "utils/input_consolidation.py": 1,
    "utils/input_store.py": 2,
    "utils/market_db/storage.py": 2,
    "utils/market_factor/reader.py": 2,
}

# Guard 4 shrink-only ratchet for `local-user-path` and `local-volume-path` literals in legacy `scripts/`.
SCRIPTS_HARDCODED_PATH_RATCHET: dict[str, int] = {}

RETIRED_ASSETS: tuple[str, ...] = (
    "utils/_storage_compat.py",
    "tools/agent_harness/_cli_compat.py",
    "utils/legacy_cache_identity.json",
    "utils/legacy_cache_identity.py",
    "utils/bar_source.py",
    "utils/market_bar_reader.py",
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
        if pkg in {"targets", "factor_synthesis"} and top == "scripts" and not whitelisted:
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


def find_scripts_import_violations(
    root: Path,
    dynamic_whitelist: frozenset[tuple[str, str, str, str, str, int]] = DYNAMIC_IMPORT_WHITELIST,
) -> list[tuple[str, int, str]]:
    """Check Guard 3: targets/ and factor_synthesis/ (incl. legacy_regime_studies/) never import scripts/."""
    violations: list[tuple[str, int, str]] = []
    dyn_budget = _dynamic_whitelist_budget(dynamic_whitelist)
    observed_dynamic: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    for pkg in ("targets", "factor_synthesis"):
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
    return violations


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
    """Guard 1: zero cross-pkg file SCCs, zero filtered pkg SCCs, and shrink-only raw pkg SCC baseline."""
    res = find_import_boundary_violations(ROOT)
    assert res["cross_pkg_file_sccs"] == [], f"Cross-package file SCCs detected: {res['cross_pkg_file_sccs']}"
    assert res["filtered_pkg_sccs"] == [], f"Filtered package-level SCCs detected: {res['filtered_pkg_sccs']}"
    pkg_sccs = res["pkg_sccs"]
    assert len(pkg_sccs) <= len(KNOWN_LEGACY_PKG_SCCS), f"Unexpected package SCC count: {pkg_sccs}"
    for comp in pkg_sccs:
        comp_set = frozenset(comp)
        assert any(comp_set <= legacy for legacy in KNOWN_LEGACY_PKG_SCCS), f"Unexpected package-level SCC: {comp}"
    if not pkg_sccs or any(frozenset(comp) < KNOWN_LEGACY_PKG_SCCS[0] for comp in pkg_sccs):
        warnings.warn(f"Tighten KNOWN_LEGACY_PKG_SCCS: current raw pkg_sccs={pkg_sccs}", stacklevel=1)


def test_guard2_no_low_to_high_reverse_imports() -> None:
    """Guard 2: utils/slots/data_pipeline must not reverse-import higher packages."""
    res = find_import_boundary_violations(ROOT)
    assert res["low_to_high"] == [], f"Low-to-high reverse imports detected: {res['low_to_high']}"
    assert res["stale_dynamic_whitelist"] == [], (
        f"Obsolete DYNAMIC_IMPORT_WHITELIST entries disappeared from source; remove to tighten: {res['stale_dynamic_whitelist']}"
    )


def test_guard3_targets_and_factor_synthesis_never_import_scripts() -> None:
    """Guard 3: targets/ and factor_synthesis/ (incl. legacy_regime_studies/) have 0 scripts/ imports."""
    assert find_scripts_import_violations(ROOT) == []
    res = find_import_boundary_violations(ROOT)
    assert res["target_synth_to_scripts"] == [], f"targets/factor_synthesis dynamic scripts/ edges: {res['target_synth_to_scripts']}"
    stale_scripts = [entry for entry in res["stale_dynamic_whitelist"] if entry[3].split(".")[0] == "scripts"]
    assert stale_scripts == [], f"Obsolete scripts DYNAMIC_IMPORT_WHITELIST entries: {stale_scripts}"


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
