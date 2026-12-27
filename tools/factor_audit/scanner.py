"""Pure static read-only AST dependency scanner for AlphaKiln factor modules."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any

from .capability import CapabilityManifest, load_capability, normalize_frequency, qualify_table_name

MANIFEST_SCHEMA_VERSION, ANALYZER_VERSION, _MAX_REASON_LEN = "factor_audit_manifest.v1", "1.0.0", 200
_CATEGORY_PRIORITY: tuple[str, ...] = ("dynamic_unresolved", "missing_data", "pool_dependency", "missing_impl")
_SQL_CALLS = frozenset({"execute", "sql", "read_sql", "read_sql_query", "read_sql_table"})
_POOL_CTORS = frozenset({"StockFilter", "UniverseFilter"})
_LEGACY_PANEL_HELPERS = frozenset({"build_factor_daily_wide_panel", "calculate_observed_panel"})
_INDEXER_ATTRS = frozenset({"loc", "iloc", "at", "iat"})
_MUTATE_METHODS = frozenset({"update", "pop", "popitem", "setdefault", "clear", "append", "extend", "insert", "remove"})
_MASK_METHODS = frozenset({"isna", "notna", "isnull", "notnull", "isin", "between", "eq", "ne", "gt", "ge", "lt", "le", "astype", "any", "all"})
_QUOTE_CHARS = "\"'"
_SQL_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_SQL_STR_RE = re.compile(r"'(?:''|[^'])*'")
_SQL_HINT_RE = re.compile(r"\b(?:SELECT|JOIN)\b.*\bFROM\b|\bFROM\b.*\b(?:SELECT|JOIN)\b", re.IGNORECASE | re.DOTALL)
_CTE_RE = re.compile(r"(?:\bWITH\s+(?:RECURSIVE\s+)?|,)\s*\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s+AS\s*\(", re.IGNORECASE)
_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+(?!\()(?:\"?([A-Za-z_][A-Za-z0-9_]*)\"?\.)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?(?=\s+(?:AS\s+)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?)?", re.IGNORECASE)
_QUAL_COL_RE = re.compile(r'"?([A-Za-z_][A-Za-z0-9_]*)"?\."?([A-Za-z_][A-Za-z0-9_]*)"?')
_QUAL_STAR_RE = re.compile(r'"?[A-Za-z_][A-Za-z0-9_]*"?\.\*')
_SELECT_SLICE_RE = re.compile(r"\bSELECT\s+(.*?)\bFROM\b", re.IGNORECASE | re.DOTALL)
_EXPLICIT_ALIAS_RE = re.compile(r"\s+AS\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s*$", re.IGNORECASE)
_IMPLICIT_ALIAS_RE = re.compile(r"^(.+?)\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s*$")
_NON_ALIAS_END_RE = re.compile(r"(?:[+\-*/=<>!,(]|\|\||\b(?:DISTINCT|ALL|CASE|WHEN|THEN|ELSE|AND|OR|NOT|IS|IN|LIKE|ILIKE|BETWEEN|AS))$", re.IGNORECASE)
_CLAUSE_TAIL_RE = re.compile(r"\b(?:WHERE|GROUP\s+BY|HAVING|ORDER\s+BY)\b(.*?)(?:\b(?:LIMIT|OFFSET|UNION|EXCEPT|INTERSECT)\b|$)", re.IGNORECASE | re.DOTALL)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()")
_SQL_KW = frozenset(
    "SELECT FROM WHERE JOIN LEFT RIGHT INNER OUTER FULL CROSS ON USING GROUP ORDER BY HAVING LIMIT OFFSET UNION ALL "
    "DISTINCT AS AND OR NOT IN IS NULL TRUE FALSE CASE WHEN THEN ELSE END BETWEEN LIKE ILIKE ASC DESC NULLS FIRST "
    "LAST OVER PARTITION ROWS RANGE UNBOUNDED PRECEDING FOLLOWING CURRENT ROW FILTER SET VALUES INTO WITH RECURSIVE "
    "CAST COALESCE NULLIF COUNT SUM AVG MIN MAX ABS ROUND LOG LN EXP SQRT POWER LAG LEAD UNNEST TIMEZONE DATE DOUBLE "
    "FLOAT INT INTEGER BIGINT VARCHAR TEXT BOOLEAN TIMESTAMP TIMESTAMPTZ DECIMAL NUMERIC INTERVAL AT TIME ZONE QUALIFY "
    "WINDOW EXCEPT INTERSECT FETCH NEXT ONLY".split()
)


class _FilterFields(list):
    """Typed marker list of ``(field_or_none, lineno)`` extracted from pool filter specs."""


class _ConstDict(dict):
    """Statically resolved ``{str_key: ast.AST}`` mapping for ``**kwargs`` expansion."""


class _ConstArgs(tuple):
    """Statically resolved positional AST argument sequence for ``*args`` expansion."""


@dataclass(frozen=True)
class EvidenceItem:
    path: str
    line: int
    category: str
    detail: str
    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "line": self.line, "category": self.category, "detail": self.detail}


def _clean_line(text: str, max_len: int = _MAX_REASON_LEN) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s if len(s) <= max_len else s[: max_len - 3].rstrip() + "..."


def _const_str(expr: ast.AST | None, consts: dict[str, Any]) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name) and isinstance(consts.get(expr.id), str):
        return consts[expr.id]
    if isinstance(expr, ast.JoinedStr) and all(isinstance(v, ast.Constant) and isinstance(v.value, str) for v in expr.values):
        return "".join(v.value for v in expr.values)  # type: ignore[misc]
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        a, b = _const_str(expr.left, consts), _const_str(expr.right, consts)
        return (a + b) if (a is not None and b is not None) else None
    return None


def _dyn_str_frags(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.JoinedStr) and any(not isinstance(p, ast.Constant) for p in expr.values):
        return " ".join(v.value for v in expr.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "format":
        return _const_str(expr.func.value, {}) or ""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mod)) and _const_str(expr, {}) is None:
        stack, parts = [expr], []
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
                parts.append(cur.value)
            elif isinstance(cur, ast.JoinedStr):
                parts.extend(v.value for v in cur.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
            elif isinstance(cur, ast.BinOp) and isinstance(cur.op, (ast.Add, ast.Mod)):
                stack.extend((cur.right, cur.left))
        return " ".join(parts) if parts else None
    return None


def _is_mask_expr(expr: ast.AST, mask_vars: set[str]) -> bool:
    if isinstance(expr, (ast.Compare, ast.BoolOp)) or (isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.Invert, ast.Not))):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in mask_vars
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr in _MASK_METHODS:
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return True
    return isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult)) and (_is_mask_expr(expr.left, mask_vars) or _is_mask_expr(expr.right, mask_vars))


def _str_seq(expr: ast.AST | None, consts: dict[str, Any]) -> list[str] | None:
    if isinstance(expr, ast.Name):
        val = consts.get(expr.id)
        return list(val) if type(val) is list and all(isinstance(x, str) for x in val) else None
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        vals = [_const_str(e, consts) for e in expr.elts]
        return [v for v in vals if v is not None] if all(v is not None for v in vals) else None
    return None


def _pit_tables(expr: ast.AST | None, consts: dict[str, Any]) -> list[tuple[str, list[str]]] | None:
    if isinstance(expr, ast.Name):
        val = consts.get(expr.id)
        return list(val) if type(val) is list and all(isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str) and isinstance(p[1], list) and all(isinstance(f, str) for f in p[1]) for p in val) else None
    if not isinstance(expr, (ast.List, ast.Tuple)):
        return None
    pairs = [(_const_str(i.elts[0], consts), _str_seq(i.elts[1], consts)) for i in expr.elts if isinstance(i, (ast.List, ast.Tuple)) and len(i.elts) == 2]
    return [(t, f) for t, f in pairs if t is not None and f is not None] if len(pairs) == len(expr.elts) and all(t is not None and f is not None for t, f in pairs) else None


def _filter_fields(expr: ast.AST | None, consts: dict[str, Any]) -> _FilterFields | None:
    if isinstance(expr, ast.Name) and isinstance(consts.get(expr.id), _FilterFields):
        return consts[expr.id]
    if not isinstance(expr, (ast.List, ast.Tuple)):
        return None
    found = _FilterFields((_const_str(v, consts), it.lineno) for it in expr.elts if isinstance(it, ast.Dict) for k, v in zip(it.keys, it.values) if isinstance(k, ast.Constant) and k.value == "field")
    return found or None


def _const_dict(expr: ast.AST | None, consts: dict[str, Any]) -> _ConstDict | None:
    if isinstance(expr, ast.Name) and isinstance(consts.get(expr.id), _ConstDict):
        return _ConstDict(consts[expr.id])
    if not isinstance(expr, ast.Dict):
        return None
    out = _ConstDict()
    for k, v in zip(expr.keys, expr.values):
        if k is None:
            if (sub := _const_dict(v, consts)) is None:
                return None
            out.update(sub)
        elif (ks := _const_str(k, consts)) is not None:
            out[ks] = v
        else:
            return None
    return out


def _const_args(expr: ast.AST | None, consts: dict[str, Any]) -> _ConstArgs | None:
    if isinstance(expr, ast.Name):
        val = consts.get(expr.id)
        if isinstance(val, _ConstArgs):
            return val
        if type(val) is list and all(isinstance(x, str) for x in val):
            return _ConstArgs(ast.Constant(x) for x in val)
        return None
    if not isinstance(expr, (ast.List, ast.Tuple)):
        return None
    out: list[ast.AST] = []
    for item in expr.elts:
        if isinstance(item, ast.Starred):
            if (sub := _const_args(item.value, consts)) is None:
                return None
            out.extend(sub)
        else:
            out.append(item)
    return _ConstArgs(out)


def _root_name(expr: ast.AST) -> str | None:
    cur = expr
    while True:
        if isinstance(cur, ast.Name):
            return cur.id
        if isinstance(cur, ast.Subscript):
            cur = cur.value
        elif isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr in ("get", "setdefault"):
            cur = cur.func.value
        else:
            return None


def _find_mutated_names(stmts: list[ast.stmt]) -> set[str]:
    mutated: set[str] = set()
    alias_parents: dict[str, set[str]] = defaultdict(set)
    stack = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Assign):
            if isinstance(node.value, (ast.Subscript, ast.Call)) and (parent := _root_name(node.value)) is not None:
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id != parent:
                        alias_parents[t.id].add(parent)
            for t in node.targets:
                if isinstance(t, ast.Subscript) and (root := _root_name(t.value)) is not None:
                    mutated.add(root)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Subscript) and (root := _root_name(node.target.value)) is not None:
                mutated.add(root)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and (root := _root_name(t.value)) is not None:
                    mutated.add(root)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATE_METHODS:
            if (root := _root_name(node.func.value)) is not None:
                mutated.add(root)
        stack.extend(ast.iter_child_nodes(node))
    while True:
        added = {p for n in mutated for p in alias_parents.get(n, ()) if p not in mutated}
        if not added:
            break
        mutated.update(added)
    return mutated


def _resolve_call_args(
    call: ast.Call, consts: dict[str, Any], *, passthrough: frozenset[str] = frozenset(),
) -> tuple[list[ast.AST], dict[str, ast.AST], bool]:
    pos_args: list[ast.AST] = []
    kw: dict[str, ast.AST] = {}
    unresolved, pos_blocked = False, False
    for a in call.args:
        if isinstance(a, ast.Starred):
            if not pos_blocked and (expanded := _const_args(a.value, consts)) is not None:
                pos_args.extend(expanded)
            else:
                pos_blocked = True
                if not (isinstance(a.value, ast.Name) and a.value.id in passthrough):
                    unresolved = True
        elif not pos_blocked:
            pos_args.append(a)
    for k in call.keywords:
        if k.arg is not None:
            kw[k.arg] = k.value
        elif (mapping := _const_dict(k.value, consts)) is not None:
            kw.update(mapping)
        elif not (isinstance(k.value, ast.Name) and k.value.id in passthrough):
            unresolved = True
    return pos_args, kw, unresolved


def _is_dataframe_expr(expr: ast.AST, aliases: set[str], masks: set[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in aliases
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        return _is_dataframe_expr(expr.func.value, aliases, masks)
    if isinstance(expr, ast.Subscript):
        if isinstance(expr.value, ast.Attribute) and expr.value.attr in ("loc", "iloc"):
            return _is_dataframe_expr(expr.value.value, aliases, masks)
        if _is_dataframe_expr(expr.value, aliases, masks) and (isinstance(expr.slice, (ast.Slice, ast.List, ast.Tuple)) or _is_mask_expr(expr.slice, masks)):
            return True
    return False


def _is_full_slice(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Slice):
        return expr.lower is None and expr.upper is None and expr.step is None
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "slice" and not expr.keywords and 1 <= len(expr.args) <= 3:
        return all(isinstance(a, ast.Constant) and a.value is None for a in expr.args)
    return False


def _collect_tuple_bindings(stmts: list[ast.stmt], mutated: set[str]) -> tuple[dict[str, tuple[ast.AST, ...]], set[str]]:
    tuples: dict[str, tuple[ast.AST, ...]] = {}
    dyn_tuples: set[str] = set()
    seen: set[str] = set()
    stack = list(reversed(stmts))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Assign):
            targets, value = [t.id for t in node.targets if isinstance(t, ast.Name)], node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets, value = [node.target.id], node.value
        else:
            for sub in (*(getattr(node, a, None) for a in ("finalbody", "orelse", "body")), *(h.body for h in reversed(getattr(node, "handlers", ())))):
                if isinstance(sub, list):
                    stack.extend(reversed(sub))
            continue
        elts: tuple[ast.AST, ...] | None = None
        if isinstance(value, ast.Tuple) and len(value.elts) >= 2:
            elts = tuple(value.elts)
        elif isinstance(value, ast.Name) and value.id in tuples:
            elts = tuples[value.id]
        for n in targets:
            if n in mutated or elts is None or n in seen:
                if n in tuples or (isinstance(value, ast.Name) and value.id in dyn_tuples):
                    dyn_tuples.add(n)
                tuples.pop(n, None)
            elif n not in dyn_tuples:
                tuples[n] = elts
            seen.add(n)
    return tuples, dyn_tuples


def _extract_indexer_col_sel(
    slice_node: ast.AST, tuple_bindings: dict[str, tuple[ast.AST, ...]], dyn_tuples: set[str],
) -> tuple[ast.AST | None, bool]:
    if isinstance(slice_node, ast.Tuple) and len(slice_node.elts) >= 2:
        return slice_node.elts[1], False
    if isinstance(slice_node, ast.Name):
        if slice_node.id in tuple_bindings:
            return tuple_bindings[slice_node.id][1], False
        if slice_node.id in dyn_tuples:
            return None, True
    return None, False


_SQL_SCOPE_TOKEN = re.compile(
    r'"(?:""|[^"])*"|[(),;]|\b(?:SELECT|FROM|WHERE|GROUP|HAVING|ORDER|LIMIT|OFFSET|'
    r'QUALIFY|WINDOW|UNION|EXCEPT|INTERSECT|FETCH)\b', re.I,
)


def _sql_scopes(sql: str) -> list[tuple[str, str]] | None:
    """Separate scalar projections and retain their visible WITH definitions."""
    sql = _SQL_STR_RE.sub("''", _SQL_COMMENT_RE.sub(" ", sql))
    scopes: list[tuple[str, str]] = []
    projections: list[str] = []
    with_end = 0
    stack: list[tuple[list[str], str]] = []
    parts: list[str] = []
    clause = ""
    start = 0

    def finish_statement() -> None:
        if not projections or not with_end:
            scopes.extend((query, "") for query in projections)
            scopes.append(("".join(parts), ""))
            return
        prefix = "".join(parts[:with_end])
        ctes = {m[1].lower() for m in _CTE_RE.finditer(prefix)}

        def uses_cte(query: str) -> bool:
            return any(not schema and rel.lower() in ctes for schema, rel, _ in _TABLE_REF_RE.findall(query))

        # Audit the definitions once, independently of the scalar consumers.
        for query in projections:
            scopes.append((query, prefix if uses_cte(query) else ""))
        outer = "".join(parts[with_end:])
        if uses_cte(outer):
            outer = prefix + outer
        else:
            scopes.append((prefix, ""))
        scopes.append((outer, ""))

    for match in _SQL_SCOPE_TOKEN.finditer(sql):
        parts.append(sql[start:match.start()])
        start = match.end()
        token = match[0]
        if token == "(":
            stack.append((parts, clause))
            parts, clause = [], "SELECT" if clause == "SELECT" else ""
        elif token == ")":
            if not stack:
                return None
            inner = "".join(parts)
            parts, clause = stack.pop()
            if re.match(r"\s*SELECT\b", inner, re.I) and clause == "SELECT":
                if re.search(r"\b(?:SELECT|FROM)\s*$", inner, re.I):
                    return None
                projections.append(inner)
                parts.append(" NULL ")
            else:
                parts.extend(("(", inner, ")"))
        elif token == ";" and not stack:
            finish_statement()
            projections, parts, clause, with_end = [], [], "", 0
        elif token == ",":
            parts.append(" JOIN " if clause == "FROM" else token)
        else:
            if not stack and token.upper() == "SELECT" and not with_end and _CTE_RE.match("".join(parts).lstrip()):
                with_end = len(parts)
            if not token.startswith('"'):
                clause = token.upper()
            parts.append(token)
    if stack:
        return None
    parts.append(sql[start:])
    finish_statement()
    return scopes


def _select_item(item: str) -> tuple[str, str | None]:
    s = item.strip()
    if m := _EXPLICIT_ALIAS_RE.search(s):
        return s[:m.start()].strip(), m[1].lower()
    if (m := _IMPLICIT_ALIAS_RE.match(s)) and m[2].upper() not in _SQL_KW and not _NON_ALIAS_END_RE.search(m[1].strip()):
        return m[1].strip(), m[2].lower()
    return s, None


def _cte_output_columns(prefix: str, name: str) -> set[str] | None:
    """Resolve named outputs only. A wildcard still needs the source schema."""
    for cte in _CTE_RE.finditer(prefix):
        if cte[1].lower() != name.lower():
            continue
        projection = _SELECT_SLICE_RE.search(prefix, cte.end())
        if not projection:
            return None
        outputs = set()
        items = re.sub(r"^DISTINCT\s+", "", projection[1], flags=re.I)
        for item in re.split(r",(?![^()]*\))", items):
            expr, alias = _select_item(item)
            if alias:
                outputs.add(alias)
            elif expr == "*" or _QUAL_STAR_RE.fullmatch(expr):
                outputs.add("*")
            elif _QUAL_COL_RE.fullmatch(expr) or _IDENT_RE.fullmatch(expr.strip('"')):
                outputs.add(expr.rsplit(".", 1)[-1].strip('"').lower())
            else:
                return None
        return outputs
    return None


def _parse_static_sql(cleaned: str) -> tuple[list[str], dict[str, list[str]], list[str]]:
    ctes = {m.group(1).lower() for m in _CTE_RE.finditer(cleaned)}
    tables, alias_map, schema_pairs = [], {}, set()
    for schema, rel, alias in _TABLE_REF_RE.findall(cleaned):
        if (not schema and rel.lower() in ctes) or rel.upper() in _SQL_KW:
            continue
        qt = f"{schema}.{rel}" if schema else qualify_table_name(rel)
        if schema:
            schema_pairs.add((schema.lower(), rel.lower()))
        if qt not in tables:
            tables.append(qt)
        alias_map[rel.lower()] = qt
        if alias and alias.upper() not in _SQL_KW:
            alias_map[alias.lower()] = qt
    cols: dict[str, list[str]] = defaultdict(list)
    for pfx, col in _QUAL_COL_RE.findall(cleaned):
        if (pfx.lower(), col.lower()) not in schema_pairs and (tgt := alias_map.get(pfx.lower())) and col.upper() not in _SQL_KW and col not in cols[tgt]:
            cols[tgt].append(col)
    bare_cols, sel_aliases, prior_cte_aliases = [], set(), set()
    for clause in _SELECT_SLICE_RE.findall(cleaned):
        clause_aliases: set[str] = set()
        for item in re.split(r",(?![^()]*\))", clause):
            expr, item_alias = _select_item(item)
            stripped = _QUAL_COL_RE.sub(" ", _QUAL_STAR_RE.sub(" ", expr)).strip()
            if stripped and stripped != "*":
                bare_cols.extend(
                    t for t in _IDENT_RE.findall(stripped)
                    if t.upper() not in _SQL_KW
                    and t.lower() not in prior_cte_aliases
                    and t.lower() not in clause_aliases
                    and t.lower() not in alias_map
                    and t not in bare_cols
                )
            if item_alias is not None:
                clause_aliases.add(item_alias)
        sel_aliases.update(clause_aliases)
        if ctes:
            prior_cte_aliases.update(clause_aliases)
    for tail in _CLAUSE_TAIL_RE.findall(cleaned):
        bare_cols.extend(t for t in _IDENT_RE.findall(_QUAL_COL_RE.sub(" ", tail)) if t.upper() not in _SQL_KW and t.lower() not in sel_aliases and t.lower() not in alias_map and t not in bare_cols)
    if len(tables) == 1:
        cols[tables[0]].extend(c for c in bare_cols if c not in cols[tables[0]])
        return tables, dict(cols), []
    return tables, dict(cols), bare_cols


_METHOD = (ast.FunctionDef, ast.AsyncFunctionDef)
_DATA_METHODS = _SQL_CALLS | {
    "read_aux_features", "read_pit_financial_events", "_fetch_raw_data", "_fetch_raw_data_duckdb",
}


def _factor_classes(tree: ast.Module, path: Path, root: Path, visiting: set[Path]) -> list[ast.ClassDef]:
    """Resolve local bases and explicit from-imports without loading Python modules."""
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    bases = {b.id for cls in classes for b in cls.bases if isinstance(b, ast.Name)}
    names = {"FactorBase"}
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        needed = [a for a in node.names if (a.asname or a.name) in bases - names]
        if not needed or node.level > len(path.parents):
            continue
        parent = path.parents[node.level - 1] if node.level else root
        module = parent.joinpath(*node.module.split("."))
        source = module.with_suffix(".py")
        try:
            if not source.is_file():
                source = module / "__init__.py"
            source = source.resolve()
            if not source.is_relative_to(root) or source in visiting or not source.is_file():
                continue
            imported = ast.parse(source.read_bytes(), filename=source.name)
        except (OSError, SyntaxError, ValueError, RuntimeError):
            continue
        parents = _factor_classes(imported, source, root, visiting | {source})
        exported = {cls.name for cls in parents}
        names.update(a.asname or a.name for a in needed if a.name in exported)

    factors = set()
    while True:
        before = len(factors)
        for cls in classes:
            if any(isinstance(m, _METHOD) and m.name == "calculate_factor" for m in cls.body) or any(
                (isinstance(b, ast.Name) and b.id in names)
                or (isinstance(b, ast.Attribute) and b.attr == "FactorBase") for b in cls.bases
            ):
                factors.add(cls)
                names.add(cls.name)
        if len(factors) == before:
            return [cls for cls in classes if cls in factors]


def _is_connection(expr: ast.AST, aliases: set[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in aliases
    return (isinstance(expr, ast.Attribute) and expr.attr in {"connection", "db_connection", "db", "conn"}
            and isinstance(expr.value, ast.Name) and expr.value.id == "self")


class _FactorFileAuditor:
    """Collects static dependency violations for one parsed Python module."""

    def __init__(self, rel_path: str, capability: CapabilityManifest) -> None:
        self.rel_path, self.cap, self.class_has_out_freq, self.data_freq = rel_path, capability, False, "1d"
        self.missing_tables: set[str] = set()
        self.missing_fields: dict[str, set[str]] = defaultdict(set)
        self.evidence: list[EvidenceItem] = []
        self.categories: set[str] = set()
        self.impl_notes, self.dyn_notes, self.pool_missing = [], [], set()

    def _add(self, line: int, cat: str, detail: str) -> None:
        self.categories.add(cat)
        self.evidence.append(EvidenceItem(self.rel_path, max(1, int(line)), cat, detail))

    def _dyn(self, line: int, detail: str) -> None:
        self.dyn_notes.append(detail)
        self._add(line, "dynamic_unresolved", detail)

    def _check_table(self, table: str, field: str | None, line: int, *, require_aux: bool = False) -> None:
        raw_t = table.strip().strip(_QUOTE_CHARS)
        qt = qualify_table_name(raw_t)
        if qt not in self.cap.tables:
            self.missing_tables.add(qt)
            self._add(line, "missing_data", f"missing table {qt}")
        elif require_aux and self.cap.aux_datasets and raw_t not in self.cap.aux_datasets:
            self.missing_tables.add(qt)
            self._add(line, "missing_data", f"aux dataset {raw_t!r} not registered in slot manifest (table {qt})")
        elif field is not None and field not in self.cap.tables[qt]:
            self.missing_fields[qt].add(field)
            self._add(line, "missing_data", f"missing field {qt}.{field}")

    def _check_feature(self, feature: str, line: int, *, require_aux: bool = False) -> None:
        parts = feature.strip().split(".")
        if len(parts) in (2, 3):
            self._check_table(parts[0] if len(parts) == 2 else f"{parts[0]}.{parts[1]}", parts[-1], line, require_aux=require_aux)
        else:
            self.missing_fields["datasets.yaml"].add(feature)
            self._add(line, "missing_data", f"unqualified aux feature {feature!r}")

    def _check_panel_col(self, col: str, line: int, assigned_cols: set[str]) -> None:
        if "." in col:
            self._check_feature(col, line, require_aux=True)
        elif col not in self.cap.bar_columns and col not in assigned_cols:
            bar_tbl = f"main.market_bars_{self.data_freq}"
            self.missing_fields[bar_tbl if bar_tbl in self.cap.tables else "main.market_bars_1d"].add(col)
            self._add(line, "missing_data", f"missing bar column {col!r}")

    def _check_pool(self, field: str, line: int, *, for_sort: bool = False) -> None:
        if field not in self.cap.pool_fields or (for_sort and field == "index_code"):
            self.pool_missing.add(field)
            self.missing_fields["universe"].add(field)
            self._add(line, "pool_dependency", f"unsupported pool field {field!r}")

    def _check_freq(self, freq: str, line: int, *, is_output: bool) -> None:
        norm = normalize_frequency(freq)
        if norm not in (self.cap.supported_output_frequencies if is_output else self.cap.supported_data_frequencies):
            note = f"{'bar_frequency_output_registration_unsupported' if is_output else 'unsupported_data_frequency'}({norm})"
            self.impl_notes.append(note)
            self._add(line, "missing_impl", note)

    def _collect_bindings(self, stmts: list[ast.stmt], base_c: dict[str, Any], base_d: set[str], base_m: set[str] = frozenset()) -> tuple[dict[str, Any], set[str], set[str]]:
        mutated = _find_mutated_names(stmts)
        consts = {k: v for k, v in base_c.items() if k not in mutated}
        dyn, masks, seen, stack = set(base_d) | mutated, set(base_m) - mutated, set(), list(reversed(stmts))
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.Assign):
                targets, value = [t.id for t in node.targets if isinstance(t, ast.Name)], node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                targets, value = [node.target.id], node.value
            else:
                for sub in (*(getattr(node, a, None) for a in ("finalbody", "orelse", "body")), *(h.body for h in reversed(getattr(node, "handlers", ())))):
                    if isinstance(sub, list):
                        stack.extend(reversed(sub))
                continue
            if _is_mask_expr(value, masks):
                for n in targets:
                    if n not in mutated:
                        masks.add(n)
                        consts.pop(n, None)
                        dyn.discard(n)
                continue
            has_dyn_str = _dyn_str_frags(value) is not None
            resolved: Any = None if has_dyn_str else _const_str(value, consts)
            for fn in (_str_seq, _pit_tables, _filter_fields, _const_dict, _const_args):
                if resolved is None and not has_dyn_str:
                    resolved = fn(value, consts)
            for n in targets:
                if n in mutated or resolved is None or (n in seen and consts.get(n) != resolved):
                    dyn.add(n)
                    consts.pop(n, None)
                    masks.discard(n)
                elif n not in dyn:
                    consts[n] = resolved
                seen.add(n)
        return consts, dyn, masks

    def _resolve_arg(self, expr: ast.AST, consts: dict[str, Any], dyn: set[str], params: set[str], line: int, label: str, *, allow_param: bool = False) -> str | None:
        if (isinstance(expr, ast.Name) and expr.id in dyn) or _dyn_str_frags(expr) is not None:
            self._dyn(line, label)
            return None
        if (val := _const_str(expr, consts)) is not None:
            return val
        if not (allow_param and isinstance(expr, ast.Name) and expr.id in params):
            self._dyn(line, label)
        return None

    def _check_seq(self, expr: ast.AST, consts: dict[str, Any], line: int, label: str, on_item: Any) -> None:
        if (seq := _str_seq(expr, consts)) is None:
            self._dyn(line, label)
        else:
            for item in seq:
                on_item(item, line)

    def _audit_class_attrs(self, cls: ast.ClassDef, consts: dict[str, Any]) -> None:
        c_map, _, _ = self._collect_bindings(cls.body, consts, set())
        data_freq_decl: tuple[str, int] | None = None
        for s in cls.body:
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                attr, val, line = s.targets[0].id, s.value, s.lineno
            elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None:
                attr, val, line = s.target.id, s.value, s.lineno
            else:
                continue
            if attr in ("DATA_FREQUENCY", "OUTPUT_FREQUENCY") and not (attr == "OUTPUT_FREQUENCY" and isinstance(val, ast.Constant) and val.value is None):
                if (sv := _const_str(val, c_map)) is None:
                    self._dyn(line, f"non-constant {attr}")
                elif attr == "DATA_FREQUENCY":
                    data_freq_decl, self.data_freq = (sv, line), normalize_frequency(sv)
                    self._check_freq(sv, line, is_output=False)
                else:
                    self.class_has_out_freq = True
                    self._check_freq(sv, line, is_output=True)
            elif attr == "AUX_FEATURES":
                self._check_seq(val, c_map, line, "unresolved AUX_FEATURES", lambda f, ln: self._check_feature(f, ln, require_aux=True))
            elif attr == "PIT_FINANCIAL_TABLES":
                if (pit := _pit_tables(val, c_map)) is None:
                    self._dyn(line, "unresolved PIT_FINANCIAL_TABLES")
                else:
                    for tbl, fields in pit:
                        for fld in fields:
                            self._check_table(tbl, fld, line, require_aux=True)
        if data_freq_decl is not None and not self.class_has_out_freq:
            self._check_freq(data_freq_decl[0], data_freq_decl[1], is_output=True)

    def _check_cte_projection(self, query: str, prefix: str, line: int) -> bool:
        """Bind a single-source scalar query to its CTE's projected names."""
        refs = _TABLE_REF_RE.findall(query)
        if len(refs) != 1:
            return False
        name = refs[0][1]
        outputs = _cte_output_columns(prefix, name)
        if outputs is None:
            return False
        _, cols, _ = _parse_static_sql(query)
        missing = [col for col in cols.get(qualify_table_name(name), []) if col.lower() not in outputs]
        if not missing:
            return True
        sources, _, _ = _parse_static_sql(prefix)
        if "*" in outputs and len(sources) != 1:
            return False
        for col in missing:
            # Keep the existing source diagnostic for a field also missing there.
            if len(sources) == 1 and ("*" in outputs or not self.cap.has_field(sources[0], col)):
                self._check_table(sources[0], col, line)
            else:
                self.missing_fields[name].add(col)
                self._add(line, "missing_data", f"missing CTE output {name}.{col}")
        return True

    def _audit_call(
        self, call: ast.Call, consts: dict[str, Any], dyn: set[str], params: set[str],
        assigned_cols: set[str], passthrough: frozenset[str] = frozenset(),
    ) -> None:
        name = call.func.id if isinstance(call.func, ast.Name) else (call.func.attr if isinstance(call.func, ast.Attribute) else None)
        if name is None:
            return
        pt = passthrough if name == "__init__" else frozenset()
        pos_args, kw, unresolved_unpack = _resolve_call_args(call, consts, passthrough=pt)
        if name in _SQL_CALLS:
            if unresolved_unpack:
                self._dyn(call.lineno, f"unresolved unpacked args in {name}()")
            arg = pos_args[0] if pos_args else kw.get("query") or kw.get("sql")
            if arg is not None and (sql := self._resolve_arg(arg, consts, dyn, params, call.lineno, f"dynamic SQL expression in {name}()")) is not None:
                scopes = _sql_scopes(sql)
                if scopes is None:
                    self._dyn(call.lineno, "unresolved SQL subquery or parentheses")
                    return
                for scope, prefix in scopes:
                    if prefix and self._check_cte_projection(scope, prefix, call.lineno):
                        continue
                    tables, cols, bare = _parse_static_sql(prefix + scope)
                    for tbl in tables:
                        for col in (cols.get(tbl) or [None]) if tbl in self.cap.tables else [None]:
                            self._check_table(tbl, col, call.lineno)
                    if len(tables) > 1 and all(t in self.cap.tables for t in tables):
                        for col in bare:
                            if sum(1 for t in tables if col in self.cap.tables[t]) != 1:
                                self._dyn(call.lineno, f"ambiguous or unknown unqualified SQL column {col!r}")
        elif name in ("_fetch_raw_data", "_fetch_raw_data_duckdb"):
            if unresolved_unpack:
                self._dyn(call.lineno, f"unresolved unpacked args in {name}()")
            idx = 1 if name == "_fetch_raw_data_duckdb" else 3
            tbl_e = kw.get("table_name") or (pos_args[idx] if len(pos_args) > idx else None)
            tbl = "factor_data" if tbl_e is None else self._resolve_arg(tbl_e, consts, dyn, params, call.lineno, f"dynamic table_name in {name}()")
            f_e = pos_args[0] if pos_args else kw.get("fields")
            if tbl is not None:
                self._check_table(tbl, None, call.lineno) if f_e is None else self._check_seq(f_e, consts, call.lineno, f"unresolved fields in {name}()", lambda fld, ln: self._check_table(tbl, fld, ln))
        elif name == "read_aux_features":
            if unresolved_unpack:
                self._dyn(call.lineno, "unresolved unpacked args in read_aux_features()")
            fe = kw.get("features") or (pos_args[1] if len(pos_args) >= 2 else None)
            if fe is not None:
                self._check_seq(fe, consts, call.lineno, "unresolved features in read_aux_features()", lambda f, ln: self._check_feature(f, ln, require_aux=True))
            elif not unresolved_unpack:
                self._dyn(call.lineno, "unresolved features in read_aux_features()")
        elif name == "read_pit_financial_events":
            if unresolved_unpack:
                self._dyn(call.lineno, "unresolved unpacked args in read_pit_financial_events()")
            tbl_e = pos_args[0] if pos_args else kw.get("table")
            fld_e = pos_args[2] if len(pos_args) >= 3 else kw.get("fields")
            tbl = _const_str(tbl_e, consts)
            if tbl is None:
                if not unresolved_unpack:
                    self._dyn(call.lineno, "unresolved args in read_pit_financial_events()")
            elif fld_e is not None or not unresolved_unpack:
                self._check_seq(fld_e, consts, call.lineno, "unresolved args in read_pit_financial_events()", lambda f, ln: self._check_table(tbl, f, ln, require_aux=True))
        elif name in _POOL_CTORS:
            if unresolved_unpack:
                self._dyn(call.lineno, f"unresolved unpacked args in {name}()")
            if (fe := pos_args[0] if pos_args else kw.get("field")) is not None:
                if (fld := self._resolve_arg(fe, consts, dyn, params, call.lineno, f"unresolved pool field in {name}()")) is not None:
                    self._check_pool(fld, call.lineno)
        elif name in ("UniverseDefinition", "__init__", "resolve_period_pools"):
            if unresolved_unpack:
                self._dyn(call.lineno, f"unresolved unpacked args in {name}()")
            se = kw.get("sort_by") or (pos_args[2] if name == "UniverseDefinition" and len(pos_args) >= 3 else None)
            if se is not None and not (isinstance(se, ast.Constant) and se.value is None):
                if (fld := self._resolve_arg(se, consts, dyn, params, call.lineno, "unresolved sort_by in pool config", allow_param=True)) is not None:
                    self._check_pool(fld, call.lineno, for_sort=True)
            for fe in (*(kw.get(k) for k in ("stock_filters", "filters")), *(pos_args[:1] if name == "UniverseDefinition" else ())):
                if fe is not None and (ff := _filter_fields(fe, consts)) is not None:
                    for fld, ln in ff:
                        self._check_pool(fld, ln) if fld is not None else self._dyn(ln, "unresolved pool filter field")
            if name == "__init__":
                df_val, has_out = None, self.class_has_out_freq
                for k_name, is_out in (("data_frequency", False), ("output_frequency", True)):
                    if (fe := kw.get(k_name)) is not None and not (isinstance(fe, ast.Constant) and fe.value is None):
                        if (val := self._resolve_arg(fe, consts, dyn, params, call.lineno, f"unresolved {k_name} in __init__()", allow_param=True)) is not None:
                            self._check_freq(val, call.lineno, is_output=is_out)
                            df_val, has_out = (val, has_out) if not is_out else (df_val, True)
                if df_val is not None and not has_out:
                    self._check_freq(df_val, call.lineno, is_output=True)
                for tkw in ("fundamental_table", "price_table"):
                    if (te := kw.get(tkw)) is not None and (val := self._resolve_arg(te, consts, dyn, params, call.lineno, f"unresolved {tkw} in __init__()", allow_param=True)) is not None:
                        self._check_table(val, None, call.lineno)
        elif name == "build_native_daily_wide_panel" or name in _LEGACY_PANEL_HELPERS:
            if name in _LEGACY_PANEL_HELPERS:
                note = f"legacy_panel_helper_unsupported({name})"
                self.impl_notes.append(note)
                self._add(call.lineno, "missing_impl", note)
            if unresolved_unpack:
                self._dyn(call.lineno, f"unresolved unpacked args in {name}()")
            ce = kw.get("fields") or kw.get("columns") or (pos_args[2] if len(pos_args) >= 3 else None)
            if ce is not None:
                self._check_seq(ce, consts, call.lineno, f"unresolved fields in {name}()", lambda c, ln: self._check_panel_col(c, ln, assigned_cols))

    def _audit_indexer_col_sel(self, attr: str, col_sel: ast.AST, line: int, consts: dict[str, Any], assigned_cols: set[str]) -> None:
        if attr in ("iloc", "iat"):
            if not _is_full_slice(col_sel):
                self._dyn(line, f"positional/dynamic column reference on .{attr}[..., ...]")
            return
        if _is_full_slice(col_sel):
            return
        if isinstance(col_sel, ast.Slice):
            for bound in (col_sel.lower, col_sel.upper):
                if bound is not None:
                    if (col := _const_str(bound, consts)) is not None:
                        self._check_panel_col(col, line, assigned_cols)
                    else:
                        self._dyn(line, f"dynamic column slice on .{attr}[..., ...]")
            if col_sel.step is not None and not (isinstance(col_sel.step, ast.Constant) and isinstance(col_sel.step.value, int)):
                self._dyn(line, f"dynamic column slice step on .{attr}[..., ...]")
            return
        if isinstance(col_sel, ast.Call) and isinstance(col_sel.func, ast.Name) and col_sel.func.id == "slice" and not col_sel.keywords and 1 <= len(col_sel.args) <= 3:
            bounds = col_sel.args[:2] if len(col_sel.args) >= 2 else col_sel.args
            for bound in bounds:
                if not (isinstance(bound, ast.Constant) and bound.value is None):
                    if (col := _const_str(bound, consts)) is not None:
                        self._check_panel_col(col, line, assigned_cols)
                    else:
                        self._dyn(line, f"dynamic column slice on .{attr}[..., ...]")
            return
        if (key := _const_str(col_sel, consts)) is not None:
            self._check_panel_col(key, line, assigned_cols)
        elif (seq := _str_seq(col_sel, consts)) is not None:
            for col in seq:
                self._check_panel_col(col, line, assigned_cols)
        else:
            self._dyn(line, f"dynamic column reference on .{attr}[..., ...]")

    def _audit_body(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, base_c: dict[str, Any], base_d: set[str], base_m: set[str], data_aliases: set[str]) -> None:
        consts, params, pos = dict(base_c), {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}, [*fn.args.posonlyargs, *fn.args.args]
        passthrough = frozenset(a.arg for a in (fn.args.vararg, fn.args.kwarg) if a is not None)
        for arg, dflt in (*zip(pos[len(pos) - len(fn.args.defaults) :], fn.args.defaults), *zip(fn.args.kwonlyargs, fn.args.kw_defaults)):
            if dflt is not None and (val := _const_str(dflt, consts)) is not None:
                consts[arg.arg] = val
        mutated = _find_mutated_names(fn.body)
        consts, dyn, masks = self._collect_bindings(fn.body, consts, base_d, base_m)
        tuple_bindings, dyn_tuples = _collect_tuple_bindings(fn.body, mutated)
        aliases, assigned_cols, assigns = set(data_aliases), set(), [n for n in ast.walk(fn) if isinstance(n, ast.Assign)]
        while True:
            prev = len(aliases)
            for node in assigns:
                v = node.value
                if _is_dataframe_expr(v, aliases, masks) or (isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id in aliases):
                    aliases.update(t.id for t in node.targets if isinstance(t, ast.Name))
            if len(aliases) == prev:
                break

        def _audit_subscript_read(sub: ast.Subscript) -> None:
            if isinstance(sub.value, ast.Name) and sub.value.id in aliases and not (isinstance(sub.slice, ast.Slice) or _is_mask_expr(sub.slice, masks)):
                if (key := _const_str(sub.slice, consts)) is not None:
                    self._check_panel_col(key, sub.lineno, assigned_cols)
                elif (seq := _str_seq(sub.slice, consts)) is not None:
                    for col in seq:
                        self._check_panel_col(col, sub.lineno, assigned_cols)
                else:
                    self._dyn(sub.lineno, f"dynamic column reference on {sub.value.id}[...]")
            elif isinstance(sub.value, ast.Attribute) and sub.value.attr in _INDEXER_ATTRS and _is_dataframe_expr(sub.value.value, aliases, masks):
                col_sel, is_dyn_tuple = _extract_indexer_col_sel(sub.slice, tuple_bindings, dyn_tuples)
                if is_dyn_tuple:
                    self._dyn(sub.lineno, f"dynamic tuple selector on .{sub.value.attr}[...]")
                elif col_sel is not None:
                    self._audit_indexer_col_sel(sub.value.attr, col_sel, sub.lineno, consts, assigned_cols)

        def _register_assigned(target: ast.AST) -> None:
            if isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    _register_assigned(elt)
            elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in aliases and (ck := _const_str(target.slice, consts)) is not None:
                assigned_cols.add(ck)
            elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute) and target.value.attr in ("loc", "at") and _is_dataframe_expr(target.value.value, aliases, masks):
                cs, _ = _extract_indexer_col_sel(target.slice, tuple_bindings, dyn_tuples)
                if cs is not None:
                    if (ck := _const_str(cs, consts)) is not None:
                        assigned_cols.add(ck)
                    elif (seq := _str_seq(cs, consts)) is not None:
                        assigned_cols.update(seq)

        connections = {"conn", "connection", "db"}
        instances: dict[str, str] = {}

        def _track_binding(target: ast.AST, value: ast.AST) -> None:
            if not isinstance(target, ast.Name):
                return
            if _is_connection(value, connections):
                connections.add(target.id)
            else:
                connections.discard(target.id)
            instances.pop(target.id, None)
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                instances[target.id] = value.func.id

        def _audit_expr(root: ast.AST) -> None:
            for node in ast.walk(root):
                if (frags := _dyn_str_frags(node)) is not None and _SQL_HINT_RE.search(frags):
                    self._dyn(getattr(node, "lineno", 1), "dynamic SQL string construction")
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                    _audit_subscript_read(node)
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and isinstance(node.func.value, ast.Name) and node.func.value.id in aliases and node.args:
                        self._check_panel_col(key, node.lineno, assigned_cols) if (key := _const_str(node.args[0], consts)) is not None else self._dyn(node.lineno, f"dynamic column reference on {node.func.value.id}.get(...)")
                    func = node.func
                    if isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2:
                        if _is_connection(node.args[0], connections):
                            attr = _const_str(node.args[1], consts)
                            if attr is None or attr in _DATA_METHODS:
                                self._dyn(node.lineno, "indirect connection access via getattr")
                    if isinstance(func, ast.Attribute):
                        recv = func.value
                        if isinstance(recv, ast.Call):
                            recv = recv.func
                        if isinstance(recv, ast.Name):
                            key = (instances.get(recv.id, recv.id), func.attr)
                            if helper := self.helpers.pop(key, None):
                                self.pending.append(helper)
                    self._audit_call(node, consts, dyn, params, assigned_cols, passthrough)

        def _audit_stmts(stmts: list[ast.stmt]) -> None:
            nonlocal assigned_cols
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    _audit_expr(stmt.value)
                    for t in stmt.targets:
                        _audit_expr(t)
                        _track_binding(t, stmt.value)
                        _register_assigned(t)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        _audit_expr(stmt.value)
                    _audit_expr(stmt.target)
                    if stmt.value is not None:
                        _track_binding(stmt.target, stmt.value)
                        _register_assigned(stmt.target)
                elif isinstance(stmt, ast.AugAssign):
                    _audit_expr(stmt.value)
                    _audit_expr(stmt.target)
                    if isinstance(stmt.target, ast.Subscript):
                        _audit_subscript_read(stmt.target)
                elif isinstance(stmt, ast.If):
                    _audit_expr(stmt.test)
                    before = set(assigned_cols)
                    _audit_stmts(stmt.body)
                    after_body = set(assigned_cols)
                    assigned_cols = set(before)
                    _audit_stmts(stmt.orelse)
                    assigned_cols.update(after_body)
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _audit_expr(stmt.iter)
                    _audit_expr(stmt.target)
                    _audit_stmts(stmt.body)
                    _audit_stmts(stmt.orelse)
                elif isinstance(stmt, ast.While):
                    _audit_expr(stmt.test)
                    _audit_stmts(stmt.body)
                    _audit_stmts(stmt.orelse)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _audit_expr(item.context_expr)
                        if item.optional_vars is not None:
                            _audit_expr(item.optional_vars)
                    _audit_stmts(stmt.body)
                elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
                    _audit_stmts(stmt.body)
                    for h in stmt.handlers:
                        _audit_stmts(h.body)
                    _audit_stmts(stmt.orelse)
                    _audit_stmts(stmt.finalbody)
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    _audit_expr(stmt.subject)
                    for c in stmt.cases:
                        if c.guard is not None:
                            _audit_expr(c.guard)
                        _audit_stmts(c.body)
                else:
                    _audit_expr(stmt)

        _audit_stmts(fn.body)

    def audit_tree(self, tree: ast.Module, path: Path, root: Path) -> bool:
        classes = _factor_classes(tree, path, root, {path})
        if not classes:
            return False
        mc, md, mm = self._collect_bindings(tree.body, {}, set())
        local = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        counts = Counter(c.name for c in local)
        self.helpers = {}
        self.pending = []
        for cls in local:
            if cls in classes or counts[cls.name] != 1:
                continue
            methods = [m for m in cls.body if isinstance(m, _METHOD)]
            method_counts = Counter(m.name for m in methods)
            for method in methods:
                if method_counts[method.name] == 1:
                    self.helpers[cls.name, method.name] = (cls, method)
        for cls in classes:
            self.class_has_out_freq, self.data_freq = False, "1d"
            self._audit_class_attrs(cls, mc)
            cc, cd, cm = self._collect_bindings(cls.body, mc, md, mm)
            for item in cls.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._audit_body(item, cc, cd, cm, {item.args.args[1].arg} if item.name == "calculate_factor" and len(item.args.args) >= 2 else set())
        while self.pending:
            owner, method = self.pending.pop()
            cc, cd, cm = self._collect_bindings(owner.body, mc, md, mm)
            self._audit_body(method, cc, cd, cm, set())
        self.helpers.clear()
        for item in tree.body:
            if isinstance(item, _METHOD):
                self._audit_body(item, mc, md, mm, set())
        return True

    def build_result(self, factor_id: str, module_name: str, source_sha256: str) -> dict[str, Any]:
        ev = sorted({(e.path, e.line, e.category, e.detail): e for e in self.evidence}.values(), key=lambda e: (e.path, e.line, e.category, e.detail))
        mt, mf = sorted(self.missing_tables), {t: sorted(cs) for t, cs in sorted(self.missing_fields.items())}
        base = {"factor_id": factor_id, "module_name": module_name, "relative_path": self.rel_path, "source_sha256": source_sha256, "capability_hash": self.cap.capability_hash}
        if not self.categories:
            return {**base, "verdict": "native", "reason": "", "missing_tables": [], "missing_fields": {}, "evidence": []}
        primary = next(c for c in _CATEGORY_PRIORITY if c in self.categories)
        df = {k: v for k, v in mf.items() if k != "universe"}
        tbl_part = [f"tables={','.join(mt)}"] if mt else []
        fld_part = ["fields=" + ",".join(f"{t}.{c}" for t, cs in df.items() for c in cs)] if df else []
        bodies = {"dynamic_unresolved": "; ".join(dict.fromkeys(self.dyn_notes)) or "unresolved dynamic data dependency", "missing_data": "; ".join(tbl_part + fld_part) or "missing required dataset", "pool_dependency": "unsupported pool filter field(s): " + ",".join(sorted(self.pool_missing)), "missing_impl": "; ".join(dict.fromkeys(self.impl_notes)) or "unsupported native factor contract"}
        return {**base, "verdict": "blocked", "reason": _clean_line(f"[{primary}] {bodies[primary]}"), "missing_tables": mt, "missing_fields": mf, "evidence": [e.to_dict() for e in ev]}


def scan_file(file_path: str | Path, capability: CapabilityManifest | None = None, *, root_dir: str | Path | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """Statically audit one Python file without importing or executing it."""
    cap, path = capability or load_capability(), Path(file_path).resolve()
    base = Path(root_dir).resolve() if root_dir is not None else path.parent
    rel = path.relative_to(base).as_posix() if path.is_relative_to(base) else path.name
    mod, raw = rel[:-3].replace("/", ".") if rel.endswith(".py") else rel.replace("/", "."), path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        tree = ast.parse(raw.decode("utf-8"), filename=rel)
    except (UnicodeDecodeError, SyntaxError) as exc:
        line = exc.lineno if isinstance(exc, SyntaxError) and exc.lineno else 1
        detail = _clean_line(f"syntax_error: {exc.msg if isinstance(exc, SyntaxError) else exc}")
        return ({"factor_id": mod, "module_name": mod, "relative_path": rel, "source_sha256": sha, "capability_hash": cap.capability_hash, "verdict": "blocked", "reason": _clean_line(f"[dynamic_unresolved] {detail}"), "missing_tables": [], "missing_fields": {}, "evidence": [EvidenceItem(rel, line, "dynamic_unresolved", detail).to_dict()]}, None)
    auditor = _FactorFileAuditor(rel, cap)
    return (auditor.build_result(mod, mod, sha), None) if auditor.audit_tree(tree, path, base) else (None, "no_factor_class")


def scan_directory(input_dir: str | Path, capability: CapabilityManifest | None = None, *, profile_hash: str | None = None) -> dict[str, Any]:
    """Scan all Python factor modules under ``input_dir`` into a deterministic manifest dict."""
    cap, root = capability or load_capability(), Path(input_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"input_dir is not a directory: {input_dir}")
    factors, skipped = [], []
    for path in sorted(p for p in root.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts):
        rel = path.relative_to(root).as_posix()
        if path.name == "__init__.py":
            skipped.append({"path": rel, "reason": "package_init"})
            continue
        rec, reason = scan_file(path, cap, root_dir=root)
        if rec is not None:
            factors.append(rec)
        elif reason is not None:
            skipped.append({"path": rel, "reason": reason})
    native_cnt = sum(1 for f in factors if f["verdict"] == "native")
    return {"schema_version": MANIFEST_SCHEMA_VERSION, "analyzer_version": ANALYZER_VERSION, "provider": cap.provider, "capability_version": cap.schema_version, "capability_hash": cap.capability_hash, "profile_hash": profile_hash, "summary": {"total": len(factors), "native": native_cnt, "blocked": len(factors) - native_cnt, "skipped": len(skipped)}, "factors": factors, "skipped_files": skipped}
