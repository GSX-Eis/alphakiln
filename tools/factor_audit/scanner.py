"""Pure static read-only AST dependency scanner for AlphaKiln factor modules."""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any

from .capability import CapabilityManifest, load_capability, normalize_frequency, qualify_table_name

MANIFEST_SCHEMA_VERSION, ANALYZER_VERSION, _MAX_REASON_LEN = "factor_audit_manifest.v1", "1.1.0", 200
_CATEGORY_PRIORITY: tuple[str, ...] = ("dynamic_unresolved", "missing_data", "pool_dependency", "missing_impl")
_DEFAULT_CATALOGS = frozenset({"memory", "temp"})
_SUPPORTED_TABLE_FUNCS = frozenset({"range", "generate_series", "unnest"})
_SQL_CALLS = frozenset({"execute", "sql", "read_sql", "read_sql_query"})
_CONNECTION_SQL = {**{api: api for api in _SQL_CALLS}, "query": "sql"}
_SAFE_CONN_ATTRS = frozenset({"description"})
_PANDAS_SQL_DISPATCH: dict[str, str] = {
    "pandas.read_sql": "read_sql", "pandas.io.sql.read_sql": "read_sql",
    "pandas.read_sql_query": "read_sql_query", "pandas.io.sql.read_sql_query": "read_sql_query",
    "pandas.read_sql_table": "read_sql_table", "pandas.io.sql.read_sql_table": "read_sql_table",
}
# Standalone factor snippets can rely on pre-bound names. Explicit bindings win.
_IMPLICIT_IMPORTS = {
    "pd": "pandas", "np": "numpy", "pl": "polars", "Path": "pathlib.Path",
    "open": "builtins.open", "builtins": "builtins",
    "__import__": "builtins.__import__", "getattr": "builtins.getattr", "vars": "builtins.vars",
}
_EXTERNAL_INSTANCE_TYPES = frozenset({"pathlib.Path", "pathlib.PosixPath", "pathlib.WindowsPath"})
_CLASS_INSTANCE_ORIGINS = _EXTERNAL_INSTANCE_TYPES | frozenset({"pandas.DataFrame", "pandas.Series"})
_HTTP_VERBS = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "request"})


@dataclass(frozen=True)
class _Origin:
    kind: str  # unbound | local_value | dataframe | managed_conn | imported | module_dict | instance | external_source | dynamic_module
    ref: str = ""
    path: Path | None = None


_UNBOUND_ORIGIN = _Origin("unbound")
_LOCAL_ORIGIN = _Origin("local_value")
_DF_ORIGIN = _Origin("dataframe")
_MANAGED_ORIGIN = _Origin("managed_conn")
_UNSUPPORTED_READ_SQL_TABLE_NOTE = (
    "unsupported_api: pandas.read_sql_table requires SQLAlchemy and is unsupported on native DuckDB connections"
)
_BARE_TABLE_NAME_RE = re.compile(r'^\s*(?:(?:"?([A-Za-z_][A-Za-z0-9_]*)"?\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?\s*$')
_POOL_CTORS = frozenset({"StockFilter", "UniverseFilter"})
_LEGACY_PANEL_HELPERS = frozenset({"build_factor_daily_wide_panel", "calculate_observed_panel"})
_INDEXER_ATTRS = frozenset({"loc", "iloc", "at", "iat"})
_MUTATE_METHODS = frozenset({"update", "pop", "popitem", "setdefault", "clear", "append", "extend", "insert", "remove"})
_MASK_METHODS = frozenset({"isna", "notna", "isnull", "notnull", "isin", "between", "eq", "ne", "gt", "ge", "lt", "le", "astype", "any", "all"})
_QUOTE_CHARS = "\"'"
_SQL_COMMENT_OR_STR_RE = re.compile(r"'(?:''|[^'])*'|--[^\n]*|/\*.*?\*/", re.DOTALL)
_SQL_HINT_RE = re.compile(r"\b(?:SELECT|JOIN)\b.*\bFROM\b|\bFROM\b.*\b(?:SELECT|JOIN)\b", re.IGNORECASE | re.DOTALL)
_TABLE_REF_RE = re.compile(
    r'\b(?:FROM|JOIN)\s+(?:(?:"?([A-Za-z_]\w*)"?\.)?"?([A-Za-z_]\w*)"?\.)?"?([A-Za-z_]\w*)"?'
    r'(?:(\s*\()|(?=\s+(?:AS\s+)?"?([A-Za-z_]\w*)"?))?', re.I,
)
_FILE_FUNCTIONS = frozenset({
    "read_parquet", "parquet_scan", "read_csv", "read_csv_auto", "read_json", "read_json_auto",
    "read_ndjson", "read_ndjson_auto", "read_text", "read_blob", "glob",
})
_QUAL_COL_RE = re.compile(
    r'(?<![A-Za-z0-9_"])"?([A-Za-z_][A-Za-z0-9_]*)"?\."?([A-Za-z_][A-Za-z0-9_]*)"?(?![A-Za-z0-9_"])(?!\s*\()'
)
_QUAL_COL_CHAIN_RE = re.compile(
    r'(?<![A-Za-z0-9_"])"?[A-Za-z_][A-Za-z0-9_]*"?(?:\."?[A-Za-z_][A-Za-z0-9_]*"?)+(?![A-Za-z0-9_"])'
)
_OPEN_PAREN_RE = re.compile(r"\s*\(")
_QUAL_STAR_RE = re.compile(r'(?:"?[A-Za-z_][A-Za-z0-9_]*"?\.){1,3}\*')
_EXPLICIT_ALIAS_RE = re.compile(r"\s+AS\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s*$", re.IGNORECASE)
_IMPLICIT_ALIAS_RE = re.compile(r"^(.+?)\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s*$")
_NON_ALIAS_END_RE = re.compile(r"(?:[+\-*/=<>!,(]|\|\||\b(?:DISTINCT|ALL|CASE|WHEN|THEN|ELSE|AND|OR|NOT|IS|IN|LIKE|ILIKE|BETWEEN|AS|OVER))$", re.IGNORECASE)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()")
_SQL_KW = frozenset(
    "SELECT FROM WHERE JOIN LEFT RIGHT INNER OUTER FULL CROSS ON USING GROUP ORDER BY HAVING LIMIT OFFSET UNION ALL "
    "DISTINCT AS AND OR NOT IN IS NULL TRUE FALSE CASE WHEN THEN ELSE END BETWEEN LIKE ILIKE ASC DESC NULLS FIRST "
    "LAST OVER PARTITION ROWS RANGE GROUPS TIES NO OTHERS EXCLUDE RESPECT IGNORE UNBOUNDED PRECEDING FOLLOWING CURRENT "
    "ROW FILTER SET VALUES INTO WITH RECURSIVE CAST COALESCE NULLIF COUNT SUM AVG MIN MAX ABS ROUND LOG LN EXP SQRT "
    "POWER LAG LEAD UNNEST TIMEZONE DATE DOUBLE FLOAT INT INTEGER BIGINT VARCHAR TEXT BOOLEAN TIMESTAMP TIMESTAMPTZ "
    "DECIMAL NUMERIC INTERVAL AT TIME ZONE QUALIFY WINDOW EXCEPT INTERSECT FETCH NEXT ONLY EXISTS ANY SOME LATERAL "
    "NATURAL SEMI ANTI MATERIALIZED".split()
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


_SQL_PAREN_TOKEN = re.compile(r'"(?:""|[^"])*"|[()]')
_SQL_STMT_TOKEN = re.compile(r'"(?:""|[^"])*"|[();]')
_SQL_SET_OP_TOKEN = re.compile(
    r'"(?:""|[^"])*"|[()]|\b(?:UNION|INTERSECT|EXCEPT)(?:\s+(?:ALL|DISTINCT))?(?:\s+BY\s+NAME)?\b',
    re.I,
)
_SQL_USING_RE = re.compile(r"\bUSING\s*\(([^()]*)\)", re.I)
_SQL_WITH_HEAD_RE = re.compile(r"\s*WITH\b(?:\s+RECURSIVE\b)?", re.I)
_SQL_CTE_NAME_RE = re.compile(r'\s*"?([A-Za-z_][A-Za-z0-9_]*)"?')
_SQL_CTE_AS_RE = re.compile(r"\s*AS\b(?:\s+(?:NOT\s+)?MATERIALIZED\b)?\s*", re.I)
_SQL_SUBQUERY_START_RE = re.compile(r"\s*(?:SELECT|WITH|TABLE|VALUES)\b", re.I)
_SQL_TABLE_STMT_RE = re.compile(
    r'^\s*TABLE\s+(?:(?:"?([A-Za-z_][A-Za-z0-9_]*)"?\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?(?:\s+(.*))?$',
    re.I | re.S,
)
_SQL_TABLE_TAIL_RE = re.compile(r"^(?:ORDER\s+BY|LIMIT|OFFSET|FETCH)\b", re.I)
_SQL_VALUES_HEAD_RE = re.compile(r"^\s*VALUES\b", re.I)
_SQL_SELECT_HEAD_RE = re.compile(r"^\s*SELECT\b", re.I)
_SQL_SET_TAIL_TOKEN = re.compile(
    r'"(?:""|[^"])*"|[()]|\b(?:ORDER\s+BY|LIMIT|OFFSET|FETCH)\b',
    re.I,
)
_SQL_ORDER_DIR_RE = re.compile(r"(?:\s+(?:ASC|DESC))?(?:\s+NULLS\s+(?:FIRST|LAST))?\s*$", re.I)
_DERIVED_ALIAS_COLS_RE = re.compile(r'\s*(?:AS\s+)?"?([A-Za-z_][A-Za-z0-9_]*)"?\s*\(', re.I)
_NATURAL_JOIN_PREFIX_RE = re.compile(
    r"\bNATURAL(?:\s+(?:INNER|(?:LEFT|RIGHT|FULL)(?:\s+OUTER)?))?\s+$",
    re.I,
)
_SQL_MALFORMED_TAIL_RE = re.compile(r"\b(?:SELECT|FROM|WITH|JOIN)\s*$", re.I)
_SQL_SCOPE_TOKEN = re.compile(
    r'"(?:""|[^"])*"|[(),]|\b(?:SELECT|FROM|JOIN|ON|USING|WHERE|GROUP|HAVING|ORDER|LIMIT|OFFSET|'
    r'QUALIFY|WINDOW|UNION|EXCEPT|INTERSECT|FETCH)\b', re.I,
)
_BY_PREFIX_RE = re.compile(r"\s*BY\b", re.I)
_OVER_WIN_RE = re.compile(r'\bOVER\s+(?:"([A-Za-z_][A-Za-z0-9_]*)"|([A-Za-z_][A-Za-z0-9_]*))(?!\s*\()', re.I)
_OVER_WIN_INHERIT_RE = re.compile(r'\bOVER\s*\(\s*(?:"([A-Za-z_][A-Za-z0-9_]*)"|([A-Za-z_][A-Za-z0-9_]*))(?=\s|\))', re.I)
_STAR_HEAD_RE = re.compile(r'^(?:((?:"?[A-Za-z_][A-Za-z0-9_]*"?\.){1,3}))?\*(?:\s+(.*))?$', re.S)
_EXCLUDE_COL_RE = re.compile(r'(?:"[A-Za-z_][A-Za-z0-9_]*"|[A-Za-z_][A-Za-z0-9_]*)(?:\s*\.\s*(?:"[A-Za-z_][A-Za-z0-9_]*"|[A-Za-z_][A-Za-z0-9_]*)){0,3}')
_EXPLICIT_ALIAS_Q_RE = re.compile(r'\s+AS\s+(?:"([A-Za-z_][A-Za-z0-9_]*)"|([A-Za-z_][A-Za-z0-9_]*))\s*$', re.I)
_WINDOW_DEF_RE = re.compile(r'^(?:"([A-Za-z_][A-Za-z0-9_]*)"|([A-Za-z_][A-Za-z0-9_]*))\s+AS\s*\(', re.I)
_WINDOW_BASE_RE = re.compile(r'^(?:"([A-Za-z_][A-Za-z0-9_]*)"|([A-Za-z_][A-Za-z0-9_]*))(?=\s|$)')
_LAMBDA_FUNCTIONS = frozenset({
    "apply", "array_apply", "array_filter", "array_reduce", "array_transform",
    "filter", "list_apply", "list_filter", "list_reduce", "list_transform", "reduce",
})
_CALL_OPEN_RE = re.compile(r'"(?:""|[^"])*"|\b([A-Za-z_][A-Za-z0-9_]*)\s*\(')
_SQL_ARROW_TOKEN = re.compile(r'"(?:""|[^"])*"|[()]|->>?')
_LAMBDA_KW_RE = re.compile(r"^LAMBDA\s+([^:]+?)\s*:(?!:)(.+)$", re.I | re.S)
_LAMBDA_CHAIN_RE = re.compile(
    r'(?<![A-Za-z0-9_"])(?:"([A-Za-z_][A-Za-z0-9_]*)"|([A-Za-z_][A-Za-z0-9_]*))'
    r'(?:\s*\.\s*(?:"[A-Za-z_][A-Za-z0-9_]*"|[A-Za-z_][A-Za-z0-9_]*))*'
    r'(?![A-Za-z0-9_"])(?!\s*(?:\(|\.))'
)
_CTE_NON_IDENT_KW = _SQL_KW - {"DATE"}


def _find_matching_paren(text: str, open_idx: int) -> int | None:
    depth = 1
    for match in _SQL_PAREN_TOKEN.finditer(text, open_idx + 1):
        tok = match[0]
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth == 0:
                return match.start()
    return None


def _split_sql_statements(sql: str) -> list[str] | None:
    cleaned = _SQL_COMMENT_OR_STR_RE.sub(lambda m: "''" if m[0].startswith("'") else " ", sql)
    stmts: list[str] = []
    depth, start = 0, 0
    for match in _SQL_STMT_TOKEN.finditer(cleaned):
        tok = match[0]
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                return None
        elif tok == ";":
            if depth != 0:
                return None
            if stmt := cleaned[start:match.start()].strip():
                stmts.append(stmt)
            start = match.end()
    if depth != 0:
        return None
    if tail := cleaned[start:].strip():
        stmts.append(tail)
    return stmts


_SQL_COMMA_TOKEN = re.compile(r'"(?:""|[^"])*"|[(),]')


def _is_bare_table_name(sql: str) -> bool:
    m = _BARE_TABLE_NAME_RE.fullmatch(sql)
    return bool(m) and (m[1] is not None or m[2] is not None or m[3].upper() not in _SQL_KW)


def _split_top_level_commas(text: str) -> list[str] | None:
    parts, depth, start = [], 0, 0
    for match in _SQL_COMMA_TOKEN.finditer(text):
        tok = match[0]
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                return None
        elif tok == "," and depth == 0:
            parts.append(text[start:match.start()].strip())
            start = match.end()
    if depth != 0:
        return None
    parts.append(text[start:].strip())
    return parts


def _extract_inline_subqueries(text: str) -> tuple[str, list[str]] | None:
    parts, subqueries, pos, n = [], [], 0, len(text)
    while pos < n:
        m = _SQL_PAREN_TOKEN.search(text, pos)
        if m is None:
            parts.append(text[pos:])
            break
        parts.append(text[pos:m.start()])
        tok = m[0]
        if tok == "(":
            close_idx = _find_matching_paren(text, m.start())
            if close_idx is None:
                return None
            inner = text[m.start() + 1 : close_idx]
            inner_unwrapped = _unwrap_sql_parens(inner)
            if inner_unwrapped is None:
                return None
            if _SQL_SUBQUERY_START_RE.match(inner_unwrapped):
                subqueries.append(inner_unwrapped)
                parts.append(" (NULL) ")
            else:
                nested = _extract_inline_subqueries(inner)
                if nested is None:
                    return None
                parts.extend(("(", nested[0], ")"))
                subqueries.extend(nested[1])
            pos = close_idx + 1
        elif tok == ")":
            return None
        else:
            parts.append(tok)
            pos = m.end()
    return "".join(parts), subqueries


def _strip_set_op_tail(branch: str) -> tuple[str, str] | None:
    depth = 0
    for match in _SQL_SET_TAIL_TOKEN.finditer(branch):
        tok = match[0]
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                return None
        elif depth == 0 and not tok.startswith('"'):
            head = branch[:match.start()].strip()
            return (head, branch[match.start():].strip()) if head else None
    return (branch, "") if depth == 0 else None


def _split_sql_set_ops(query: str) -> list[str] | None:
    branches: list[str] = []
    depth, start = 0, 0
    for match in _SQL_SET_OP_TOKEN.finditer(query):
        tok = match[0]
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                return None
        elif depth == 0 and not tok.startswith('"'):
            branch = query[start:match.start()].strip()
            if not branch:
                return None
            branches.append(branch)
            start = match.end()
    if depth != 0:
        return None
    if not branches:
        return [query]
    tail = query[start:].strip()
    if not tail:
        return None
    branches.append(tail)
    return branches


def _extract_using_merges(flat_query: str) -> dict[str, int]:
    merges: dict[str, int] = defaultdict(int)
    for match in _SQL_USING_RE.finditer(flat_query):
        for raw in match[1].split(","):
            col = raw.strip().strip('"').lower()
            if col and _IDENT_RE.fullmatch(col):
                merges[col] += 1
    return dict(merges)


def _unwrap_sql_parens(text: str) -> str | None:
    s = text.strip()
    while s.startswith("("):
        end = _find_matching_paren(s, 0)
        if end is None:
            return None
        if end != len(s) - 1:
            break
        s = s[1:-1].strip()
    return s


def _extract_with_ctes(query: str) -> tuple[list[tuple[str, str, list[str] | None]], str] | None:
    head = _SQL_WITH_HEAD_RE.match(query)
    if not head:
        return [], query
    pos, n = head.end(), len(query)
    ctes: list[tuple[str, str, list[str] | None]] = []
    while True:
        name_m = _SQL_CTE_NAME_RE.match(query, pos)
        if not name_m:
            return None
        cte_name, pos = name_m[1].lower(), name_m.end()
        while pos < n and query[pos].isspace():
            pos += 1
        col_list: list[str] | None = None
        if pos < n and query[pos] == "(":
            end_cols = _find_matching_paren(query, pos)
            if end_cols is None:
                return None
            raw_cols = [c.strip().strip('"').lower() for c in query[pos + 1 : end_cols].split(",")]
            if not raw_cols or any(not _IDENT_RE.fullmatch(c) for c in raw_cols):
                return None
            col_list, pos = list(raw_cols), end_cols + 1
        as_m = _SQL_CTE_AS_RE.match(query, pos)
        if not as_m:
            return None
        pos = as_m.end()
        if pos >= n or query[pos] != "(":
            return None
        end_body = _find_matching_paren(query, pos)
        if end_body is None:
            return None
        body = query[pos + 1 : end_body].strip()
        if not body:
            return None
        ctes.append((cte_name, body, col_list))
        pos = end_body + 1
        while pos < n and query[pos].isspace():
            pos += 1
        if pos < n and query[pos] == ",":
            pos += 1
            continue
        tail = query[pos:].strip()
        return (ctes, tail) if tail else None


def _select_item(item: str) -> tuple[str, str | None]:
    s = item.strip()
    if m := _EXPLICIT_ALIAS_RE.search(s):
        return s[:m.start()].strip(), m[1].lower()
    if (m := _IMPLICIT_ALIAS_RE.match(s)) and m[2].upper() not in _SQL_KW and not _NON_ALIAS_END_RE.search(m[1].strip()):
        return m[1].strip(), m[2].lower()
    return s, None


@dataclass(frozen=True)
class _UnorderedSpan:
    """``width`` output columns in unknown order drawn from ``candidates``."""

    width: int
    candidates: frozenset[str]


@dataclass(frozen=True)
class _Projection:
    """Positional output columns; each slot is a named col, ``None`` (unnamed), or an unordered span."""

    slots: tuple[str | None | _UnorderedSpan, ...]

    @property
    def width(self) -> int:
        return sum(s.width if isinstance(s, _UnorderedSpan) else 1 for s in self.slots)

    @property
    def has_unnamed(self) -> bool:
        return any(s is None for s in self.slots)

    def known_columns(self) -> frozenset[str]:
        cols: set[str] = set()
        for s in self.slots:
            if isinstance(s, _UnorderedSpan):
                cols.update(s.candidates)
            elif s is not None:
                cols.add(s)
        return frozenset(cols)

    def apply_aliases(self, aliases: list[str]) -> tuple[_Projection, bool]:
        if len(aliases) > self.width:
            return _Projection(tuple(aliases)), True
        if len(aliases) == self.width:
            return _Projection(tuple(aliases)), False
        out_slots: list[str | None | _UnorderedSpan] = list(aliases)
        skip = len(aliases)
        for slot in self.slots:
            if isinstance(slot, _UnorderedSpan):
                if skip >= slot.width:
                    skip -= slot.width
                elif skip > 0:
                    # Partial alias into an unordered span reduces its remaining width while keeping candidates.
                    out_slots.append(_UnorderedSpan(slot.width - skip, slot.candidates))
                    skip = 0
                else:
                    out_slots.append(slot)
            elif skip > 0:
                skip -= 1
            else:
                out_slots.append(slot)
        return _Projection(tuple(out_slots)), False


def _source_fields(src: _Projection | list[str] | set[str] | frozenset[str]) -> frozenset[str]:
    return src.known_columns() if isinstance(src, _Projection) else frozenset(src)


def _split_select_clauses(flat_query: str) -> dict[str, list[str]]:
    clauses: dict[str, list[str]] = defaultdict(list)
    depth, cur_key, cur_start = 0, None, 0
    for match in _SQL_SCOPE_TOKEN.finditer(flat_query):
        tok = match[0]
        if tok in "()":
            depth += 1 if tok == "(" else -1
        elif depth == 0 and tok != "," and not tok.startswith('"'):
            upper = tok.upper()
            if upper in ("ON", "USING"):
                continue
            if upper in ("LIMIT", "OFFSET", "FETCH", "UNION", "EXCEPT", "INTERSECT"):
                if cur_key is not None:
                    clauses[cur_key].append(flat_query[cur_start:match.start()].strip()); cur_key = None
                break
            by_m = _BY_PREFIX_RE.match(flat_query, match.end()) if upper in ("GROUP", "ORDER") else None
            if upper in ("GROUP", "ORDER") and not by_m:
                continue
            if cur_key is not None:
                clauses[cur_key].append(flat_query[cur_start:match.start()].strip())
            cur_key, cur_start = upper, (by_m.end() if by_m else match.end())
    if cur_key is not None:
        clauses[cur_key].append(flat_query[cur_start:].strip())
    return clauses


def _strip_distinct_prefix(select_clause: str) -> tuple[str, str] | None:
    s = select_clause.strip()
    if not (m := re.match(r"^(?:ALL|DISTINCT)\b\s*", s, re.I)):
        return "", s
    rest = s[m.end():]
    if m[0].strip().upper() == "DISTINCT" and (m_on := re.match(r"^ON\s*\(", rest, re.I)):
        return None if (end := _find_matching_paren(rest, m_on.end() - 1)) is None else (rest[m_on.end():end].strip(), rest[end + 1:].strip())
    return "", rest


def _parse_exclude_col(raw: str) -> tuple[str | None, str] | None:
    parts = [p.strip() for p in raw.strip().split(".")]
    if not 1 <= len(parts) <= 4:
        return None
    idents: list[str] = []
    for p in parts:
        quoted = len(p) >= 2 and p[0] == '"' and p[-1] == '"'
        ident = p[1:-1] if quoted else p
        if not _IDENT_RE.fullmatch(ident) or (not quoted and ident.upper() in _CTE_NON_IDENT_KW):
            return None
        idents.append(ident)
    return (".".join(idents[:-1]) if len(idents) > 1 else None), idents[-1]


def _parse_star_modifiers(item: str) -> tuple[str | None, tuple[tuple[str | None, str], ...], tuple[tuple[str, str], ...], bool] | None:
    if not (m := _STAR_HEAD_RE.match(item.strip())):
        return None
    qual, tail = (m[1][:-1] if m[1] else None), (m[2] or "").strip()
    if not tail:
        return qual, (), (), True
    pos, n, excluded, replacements = 0, len(tail), [], []
    if m_ex := re.match(r"EXCLUDE\b\s*", tail, re.I):
        pos = m_ex.end()
        if pos < n and tail[pos] == "(":
            if (end := _find_matching_paren(tail, pos)) is None or not (raw := _split_top_level_commas(tail[pos + 1 : end])) or any(not c for c in raw):
                return qual, (), (), False
            raw_cols, pos = raw, end + 1
        elif m_col := _EXCLUDE_COL_RE.match(tail, pos):
            raw_cols, pos = [m_col[0]], m_col.end()
        else:
            return qual, (), (), False
        for rc in raw_cols:
            if (parsed := _parse_exclude_col(rc)) is None:
                return qual, (), (), False
            excluded.append(parsed)
        if len({(q.lower() if q else None, c.lower()) for q, c in excluded}) != len(excluded):
            return qual, (), (), False
        pos = n - len(tail[pos:].lstrip())
    if m_rep := re.match(r"REPLACE\b\s*", tail[pos:], re.I):
        pos += m_rep.end()
        if pos < n and tail[pos] == "(":
            if (end := _find_matching_paren(tail, pos)) is None:
                return qual, (), (), False
            entries, pos = _split_top_level_commas(tail[pos + 1 : end]), end + 1
        else:
            entries, pos = [tail[pos:].strip()], n
        if not entries or any(not e for e in entries):
            return qual, (), (), False
        for entry in entries:
            if not (m_as := _EXPLICIT_ALIAS_Q_RE.search(entry)) or not (ep := entry[:m_as.start()].strip()):
                return qual, (), (), False
            target_col = m_as[1] or m_as[2]
            if m_as[1] is None and target_col.upper() in _CTE_NON_IDENT_KW:
                return qual, (), (), False
            replacements.append((ep, target_col))
        if len({c.lower() for _, c in replacements}) != len(replacements):
            return qual, (), (), False
        pos = n - len(tail[pos:].lstrip())
    return (qual, tuple(excluded), tuple(replacements), True) if pos == n and (excluded or replacements) else (qual, (), (), False)


def _qualify_catalog_table(catalog: str, schema: str, rel: str, allowed_catalogs: frozenset[str]) -> str:
    return qualify_table_name(f"{schema}.{rel}") if catalog.lower() in allowed_catalogs else f"{catalog}.{schema}.{rel}"


def _match_table_instance(qual: str, inst: tuple[str, str, bool], allowed_catalogs: frozenset[str]) -> bool:
    inst_key, inst_tbl, has_alias = inst
    parts = [p.strip('"').lower() for p in qual.split(".")]
    if len(parts) == 1:
        return parts[0] == inst_key
    if has_alias:
        return False
    if len(parts) == 2:
        return qualify_table_name(f"{parts[0]}.{parts[1]}").lower() == inst_tbl.lower()
    if len(parts) == 3:
        return _qualify_catalog_table(parts[0], parts[1], parts[2], allowed_catalogs).lower() == inst_tbl.lower()
    return False


def _resolve_star_instance(
    qual: str | None, table_instances: list[tuple[str, str, bool]], allowed_catalogs: frozenset[str],
) -> tuple[str, str, bool] | None:
    if qual is None:
        return table_instances[0] if len(table_instances) == 1 else None
    matches = [inst for inst in table_instances if _match_table_instance(qual, inst, allowed_catalogs)]
    return matches[0] if len(matches) == 1 else None


def _project_star(
    qual: str | None,
    excluded: tuple[tuple[str | None, str], ...],
    sources: dict[str, _Projection | frozenset[str]],
    table_instances: list[tuple[str, str, bool]],
    allowed_catalogs: frozenset[str],
    join_merges: dict[str, int] | None = None,
) -> list[str | None | _UnorderedSpan] | None:
    def _proj_one(inst: tuple[str, str, bool]) -> list[str | None | _UnorderedSpan]:
        src_name = inst[1]
        ex = {ec.lower() for eq, ec in excluded if eq is None or _match_table_instance(eq, inst, allowed_catalogs)}
        cols = sources[src_name]
        if not isinstance(cols, _Projection):
            lowered = frozenset(c.lower() for c in cols) - ex
            return [_UnorderedSpan(len(lowered), lowered)] if lowered else []
        out: list[str | None | _UnorderedSpan] = []
        for s in cols.slots:
            if isinstance(s, _UnorderedSpan):
                if (w := s.width - len(s.candidates & ex)) > 0:
                    out.append(_UnorderedSpan(w, s.candidates - ex))
            elif s is None or s.lower() not in ex:
                out.append(s)
        return out

    if qual is not None:
        inst = _resolve_star_instance(qual, table_instances, allowed_catalogs)
        return None if inst is None or inst[1] not in sources else _proj_one(inst)
    if not table_instances or any(inst[1] not in sources for inst in table_instances):
        return None
    if len(table_instances) == 1:
        return _proj_one(table_instances[0])
    per_tbl = [_proj_one(inst) for inst in table_instances]
    all_slots = [s for slots in per_tbl for s in slots]
    unnamed = [None for s in all_slots if s is None]
    total_w = sum(s.width if isinstance(s, _UnorderedSpan) else 1 for s in all_slots if s is not None)
    for mcol, mcnt in (join_merges or {}).items():
        occ = sum(any(mcol in (s.candidates if isinstance(s, _UnorderedSpan) else ((s.lower(),) if s is not None else ())) for s in slots) for slots in per_tbl)
        if occ > 1:
            total_w -= min(mcnt, occ - 1)
    cands = frozenset(c for s in all_slots for c in (s.candidates if isinstance(s, _UnorderedSpan) else ((s.lower(),) if s is not None else ())))
    return [*unnamed, *([_UnorderedSpan(total_w, cands)] if total_w > 0 else [])]


def _parse_window_clauses(window_slices: list[str]) -> tuple[dict[str, str], bool]:
    raw_defs, seen, windows, bases = [], set(), {}, {}
    for w_slice in window_slices:
        if not (defs := _split_top_level_commas(w_slice)) or any(not d for d in defs):
            return {}, False
        for d in defs:
            if not (m := _WINDOW_DEF_RE.match(d)):
                return {}, False
            wn = (m[1] or m[2]).lower()
            if (m[1] is None and wn.upper() in _SQL_KW) or wn in seen or (end := _find_matching_paren(d, m.end() - 1)) is None or d[end + 1:].strip():
                return {}, False
            seen.add(wn); raw_defs.append((wn, d[m.end():end].strip()))
    for wn, body in raw_defs:
        if (mb := _WINDOW_BASE_RE.match(body)) and (mb[1] is not None or mb[2].upper() not in _SQL_KW):
            if (base := (mb[1] or mb[2]).lower()) not in seen or base == wn:
                return {}, False
            bases[wn], windows[wn] = base, body[mb.end():].strip()
        else:
            windows[wn] = body
    for wn in bases:
        cur, vis = wn, {wn}
        while (cur := bases.get(cur, "")) != "":
            if cur in vis:
                return {}, False
            vis.add(cur)
    return windows, True


def _strip_duckdb_lambdas(sql: str) -> str:
    if "->" not in sql and "lambda" not in sql.lower():
        return sql

    def _parse_params(raw: str) -> tuple[str, ...] | None:
        s = raw.strip()
        s = s[1:-1].strip() if s.startswith("(") and s.endswith(")") and _find_matching_paren(s, 0) == len(s) - 1 else s
        out: list[str] = []
        for raw_p in s.split(","):
            p = raw_p.strip()
            quoted = len(p) >= 2 and p[0] == '"' and p[-1] == '"'
            ident = p[1:-1] if quoted else p
            if not _IDENT_RE.fullmatch(ident) or (not quoted and ident.upper() in _SQL_KW):
                return None
            out.append(ident)
        return tuple(out) if out else None

    def _replace(body: str, params: tuple[str, ...]) -> str:
        pset = {p.lower() for p in params}
        return _LAMBDA_CHAIN_RE.sub(
            lambda m: "NULL" if (tok := (m[1] or m[2]).lower()) in pset and (m[1] is not None or tok.upper() not in _SQL_KW) else m[0],
            body,
        )

    def _strip_arg(arg: str, *, allow_arrow: bool) -> str:
        if not (s := _unwrap_sql_parens(arg)):
            return arg
        if (m := _LAMBDA_KW_RE.match(s)) and (params := _parse_params(m[1])):
            return f"({_replace(_strip_duckdb_lambdas(m[2].strip()), params)})"
        if allow_arrow:
            depth = 0
            for tm in _SQL_ARROW_TOKEN.finditer(s):
                if tm[0] in "()":
                    depth += 1 if tm[0] == "(" else -1
                elif tm[0] == "->" and depth == 0:
                    return f"({_replace(_strip_duckdb_lambdas(rhs), params)})" if (params := _parse_params(s[:tm.start()])) and (rhs := s[tm.end():].strip()) else _strip_duckdb_lambdas(arg)
        return _strip_duckdb_lambdas(arg)

    parts, pos, n = [], 0, len(sql)
    while pos < n:
        if (m := _CALL_OPEN_RE.search(sql, pos)) is None:
            parts.append(sql[pos:]); break
        parts.append(sql[pos:m.start()])
        if m[1] is None:
            parts.append(m[0]); pos = m.end(); continue
        open_idx = m.end() - 1
        if (close_idx := _find_matching_paren(sql, open_idx)) is None:
            parts.append(sql[m.start():]); break
        args = _split_top_level_commas(sql[open_idx + 1 : close_idx])
        is_lam = m[1].lower() in _LAMBDA_FUNCTIONS
        parts.append(sql[m.start() : close_idx + 1] if args is None else f"{sql[m.start() : open_idx + 1]}{', '.join(_strip_arg(a, allow_arrow=(is_lam and idx >= 1)) for idx, a in enumerate(args))})")
        pos = close_idx + 1
    return "".join(parts)


def _cte_output_columns(
    query: str, sources: dict[str, _Projection | frozenset[str]],
    table_instances: list[tuple[str, str, bool]], allowed_catalogs: frozenset[str],
    join_merges: dict[str, int] | None = None,
) -> _Projection | None:
    select_clauses = _split_select_clauses(query).get("SELECT")
    if not select_clauses or (stripped := _strip_distinct_prefix(select_clauses[0])) is None:
        return None
    split_items = _split_top_level_commas(stripped[1])
    if split_items is None:
        return None
    slots: list[str | None | _UnorderedSpan] = []
    for item in split_items:
        if not item.strip():
            return None
        if (star := _parse_star_modifiers(item)) is not None:
            if not star[3] or (projected := _project_star(star[0], star[1], sources, table_instances, allowed_catalogs, join_merges)) is None:
                return None
            slots.extend(projected)
            continue
        expr, alias = _select_item(item)
        if alias:
            slots.append(alias)
        elif expr.endswith(".*") or re.match(r'^(?:"?[A-Za-z_]\w*"?\.)*\*\s', expr):
            return None
        elif _QUAL_COL_CHAIN_RE.fullmatch(expr) or (
            _IDENT_RE.fullmatch(expr.strip('"')) and expr.strip('"').upper() not in _CTE_NON_IDENT_KW
        ):
            slots.append(expr.rsplit(".", 1)[-1].strip('"').lower())
        else:
            slots.append(None)
    return _Projection(tuple(slots))


_TABLE_FUNC_ALIAS_RE = re.compile(r'\s*(?:AS\s+)?"?([A-Za-z_][A-Za-z0-9_]*)"?', re.I)


def _parse_static_sql(
    cleaned: str, ctes: set[str], allowed_catalogs: frozenset[str] = _DEFAULT_CATALOGS,
) -> tuple[list[str], list[str], list[tuple[str, str, bool]], set[str], dict[str, list[str]], list[tuple[str, str]], list[str], list[str], dict[str, str], dict[str, str], list[tuple[int, int]], list[tuple[str | None, tuple[tuple[str | None, str], ...], tuple[tuple[str, str], ...], bool]], bool]:
    tables, table_refs, table_instances, table_func_aliases, alias_map, schema_pairs, catalog_triples, functions = [], [], [], set(), {}, set(), set(), []
    table_by_lower: dict[str, str] = {}
    natural_pairs: list[tuple[int, int]] = []
    prev_end, prev_ref_idx = 0, -1
    for match in _TABLE_REF_RE.finditer(cleaned):
        catalog, schema, rel, paren, alias = match.groups()
        if paren:
            if catalog and schema:
                catalog_triples.add((catalog.lower(), schema.lower(), rel.lower()))
            elif schema:
                schema_pairs.add((schema.lower(), rel.lower()))
            fn_name = rel.lower()
            if catalog and catalog.lower() not in allowed_catalogs:
                functions.append(f"{catalog}.{schema}.{rel}".lower())
            else:
                functions.append(fn_name)
                if fn_name in _SUPPORTED_TABLE_FUNCS and (close_idx := _find_matching_paren(cleaned, match.end() - 1)) is not None:
                    m_fa = _TABLE_FUNC_ALIAS_RE.match(cleaned, close_idx + 1)
                    if m_fa and m_fa[1].upper() not in _SQL_KW:
                        table_func_aliases.add(m_fa[1].lower())
                    else:
                        table_func_aliases.add(fn_name)
            prev_end, prev_ref_idx = match.end(), -1
            continue
        if rel.upper() in _SQL_KW and rel.lower() not in ctes:
            prev_end, prev_ref_idx = match.end(), -1
            continue
        # CTE names stay unqualified so main.t and a shadowing t cannot collide;
        # unknown/external catalogs stay fully qualified to fail closed.
        if catalog and schema:
            qt = _qualify_catalog_table(catalog, schema, rel, allowed_catalogs)
            catalog_triples.add((catalog.lower(), schema.lower(), rel.lower()))
            schema_pairs.add((schema.lower(), rel.lower()))
        elif not schema and rel.lower() in ctes:
            qt = rel.lower()
        else:
            qt = qualify_table_name(f"{schema}.{rel}" if schema else rel)
            if schema:
                schema_pairs.add((schema.lower(), rel.lower()))
        curr_idx = len(table_refs)
        if (
            prev_ref_idx >= 0
            and match.group(0).lstrip().upper().startswith("JOIN")
            and _NATURAL_JOIN_PREFIX_RE.search(cleaned[prev_end:match.start()])
        ):
            natural_pairs.append((prev_ref_idx, curr_idx))
        has_alias = bool(alias and alias.upper() not in _SQL_KW)
        table_refs.append(qt)
        table_instances.append((alias.lower() if has_alias else rel.lower(), qt, has_alias))
        if qt not in tables:
            tables.append(qt)
        table_by_lower.setdefault(qt.lower(), qt)
        alias_map[rel.lower()] = qt
        if has_alias:
            alias_map[alias.lower()] = qt
        prev_end, prev_ref_idx = match.end(), curr_idx
    cols: dict[str, list[str]] = defaultdict(list)
    ext_cols: list[tuple[str, str]] = []
    for match in _QUAL_COL_CHAIN_RE.finditer(cleaned):
        if _OPEN_PAREN_RE.match(cleaned, match.end()) or cleaned.startswith(".*", match.end()):
            continue
        parts = [p.strip('"') for p in match[0].split(".")]
        p0, p1 = parts[0], parts[1]
        if len(parts) == 2:
            if (p0.lower(), p1.lower()) in schema_pairs:
                continue
            if (tgt := alias_map.get(p0.lower())) is not None:
                if p1 not in cols[tgt]:
                    cols[tgt].append(p1)
            elif (p0.lower(), p1) not in ext_cols:
                ext_cols.append((p0.lower(), p1))
        else:
            p2 = parts[2]
            if len(parts) == 3 and (p0.lower(), p1.lower(), p2.lower()) in catalog_triples:
                continue
            sch_qt = table_by_lower.get(qualify_table_name(f"{p0}.{p1}").lower())
            cat_qt = (
                table_by_lower.get(_qualify_catalog_table(p0, p1, p2, allowed_catalogs).lower())
                if len(parts) >= 4
                else None
            )
            if len(parts) >= 4 and (p0.lower(), p1.lower(), p2.lower()) in catalog_triples and cat_qt is not None:
                tgt, col_name = cat_qt, parts[3]
            elif (p0.lower(), p1.lower()) in schema_pairs and sch_qt is not None:
                tgt, col_name = sch_qt, p2
            elif (tgt_a := alias_map.get(p0.lower())) is not None:
                tgt, col_name = tgt_a, p1
            elif sch_qt is not None:
                tgt, col_name = sch_qt, p2
            elif cat_qt is not None:
                tgt, col_name = cat_qt, parts[3]
            else:
                if (p0.lower(), p1) not in ext_cols:
                    ext_cols.append((p0.lower(), p1))
                continue
            if col_name not in cols[tgt]:
                cols[tgt].append(col_name)
    clauses = _split_select_clauses(cleaned)
    windows, win_ok = _parse_window_clauses(clauses.get("WINDOW", []))
    if not win_ok:
        return tables, table_refs, table_instances, table_func_aliases, dict(cols), ext_cols, [], functions, alias_map, table_by_lower, natural_pairs, [], False
    window_names, bare_cols, sel_aliases, star_items = frozenset(windows), [], set(), []

    def _collect_bare(text: str, excluded_names: set[str], *, allow_bare_date: bool = False) -> None:
        if window_names:
            text = _OVER_WIN_INHERIT_RE.sub(lambda m: "OVER (" if (m[1] or m[2]).lower() in window_names else m[0], _OVER_WIN_RE.sub(lambda m: "OVER " if (m[1] or m[2]).lower() in window_names else m[0], text))
        stripped = _QUAL_COL_CHAIN_RE.sub(" ", _QUAL_STAR_RE.sub(" ", text)).strip()
        if stripped and stripped != "*":
            bare_cols.extend(
                t for t in _IDENT_RE.findall(stripped)
                if (t.upper() not in _SQL_KW or (allow_bare_date and stripped.strip('"').upper() == "DATE"))
                and t.lower() not in excluded_names and t.lower() not in alias_map and t not in bare_cols
            )

    for sel_clause in clauses.get("SELECT", []):
        if (stripped_distinct := _strip_distinct_prefix(sel_clause)) is None:
            return tables, table_refs, table_instances, table_func_aliases, dict(cols), ext_cols, bare_cols, functions, alias_map, table_by_lower, natural_pairs, star_items, False
        clause_aliases: set[str] = set()
        if stripped_distinct[0]:
            _collect_bare(stripped_distinct[0], clause_aliases)
        for item in (_split_top_level_commas(stripped_distinct[1]) or []):
            if (star := _parse_star_modifiers(item)) is not None:
                star_items.append(star)
                if not star[3]:
                    return tables, table_refs, table_instances, table_func_aliases, dict(cols), ext_cols, bare_cols, functions, alias_map, table_by_lower, natural_pairs, star_items, False
                for rep_expr, _ in star[2]:
                    _collect_bare(rep_expr, clause_aliases)
                continue
            expr, item_alias = _select_item(item)
            _collect_bare(expr, clause_aliases, allow_bare_date=True)
            if item_alias is not None:
                clause_aliases.add(item_alias)
        sel_aliases.update(clause_aliases)
    for key in ("WHERE", "GROUP", "HAVING", "QUALIFY", "ORDER"):
        for tail in clauses.get(key, []):
            _collect_bare(tail, sel_aliases)
    for win_body in windows.values():
        _collect_bare(win_body, sel_aliases)
    return tables, table_refs, table_instances, table_func_aliases, dict(cols), ext_cols, bare_cols, functions, alias_map, table_by_lower, natural_pairs, star_items, True


_METHOD = (ast.FunctionDef, ast.AsyncFunctionDef)
_DATA_METHODS = _SQL_CALLS | {
    "read_aux_features", "read_pit_financial_events", "_fetch_raw_data", "_fetch_raw_data_duckdb",
}


class _LocalModules:
    """Resolve explicit imports inside the scan root without executing module code."""

    def __init__(self, tree: ast.Module, path: Path, root: Path) -> None:
        self.root = root
        self.trees = {path: tree}
        self.imports = {}
        self.bound_names: dict[Path, set[str]] = {}
        self.init_origins: dict[Path, tuple[dict[str, set[_Origin]], dict[str, tuple[Path, str]]]] = {}

    def module_names(self, path: Path) -> set[str]:
        if path not in self.bound_names:
            self.bound_names[path] = _collect_scope_info(self.trees[path].body, set())[0]
        return self.bound_names[path]

    def bindings(self, path: Path, body: list[ast.stmt]) -> dict[str, tuple[Path | None, str]]:
        bindings = {}
        for node in body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            level = getattr(node, "level", 0)
            if level > len(path.parents):
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                module = node.module if isinstance(node, ast.ImportFrom) else alias.name
                symbol = alias.name if isinstance(node, ast.ImportFrom) and module else ""
                key = alias.asname or alias.name
                external = ".".join(filter(None, (module, symbol)))
                bindings[key] = (None, "." * level + external)
                parents = [path.parents[level - 1]] if level else [self.root, path.parent]
                for parent in parents:
                    target = parent.joinpath(*(module or alias.name).split("."))
                    try:
                        source = target.with_suffix(".py")
                        if not source.is_file():
                            source = target / "__init__.py"
                        source = source.resolve()
                        if source.is_relative_to(self.root) and source.is_file():
                            bindings[key] = (source, symbol)
                            break
                    except (OSError, RuntimeError):
                        continue
        return bindings

    def import_stmt_origins(
        self, path: Path, stmt: ast.Import | ast.ImportFrom,
    ) -> tuple[dict[str, _Origin], dict[str, tuple[Path, str]]]:
        bound = self.bindings(path, [stmt])
        out: dict[str, _Origin] = {}
        dotted_local: dict[str, tuple[Path, str]] = {}
        for alias in stmt.names:
            if alias.name == "*":
                continue
            raw_key = alias.asname or alias.name
            src_path, sym = bound.get(raw_key, (None, ""))
            if isinstance(stmt, ast.Import) and not alias.asname and "." in alias.name:
                root = alias.name.partition(".")[0]
                out[root] = _Origin("imported", root)
                if src_path is not None:
                    dotted_local[alias.name] = (src_path, sym)
            else:
                out[raw_key] = _Origin("imported", sym, src_path)
        return out, dotted_local

    def module_imports(self, path: Path) -> dict[str, tuple[Path | None, str]]:
        if path not in self.imports:
            self.imports[path] = self.bindings(path, self.trees[path].body)
        return self.imports[path]

    def resolve_symbol(
        self, path: Path, name: str,
    ) -> tuple[Path | None, ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef | None]:
        if path not in self.trees:
            try:
                self.trees[path] = ast.parse(path.read_bytes(), filename=path.name)
            except (OSError, SyntaxError, ValueError):
                return path, None, None
        owner = None
        body = self.trees[path].body
        for part in name.split("."):
            if not part:
                continue
            matches = [n for n in body if isinstance(n, (*_METHOD, ast.ClassDef)) and n.name == part]
            if len(matches) != 1:
                return path, None, None
            node = matches[0]
            if isinstance(node, ast.ClassDef):
                owner, body = node, node.body
            else:
                return path, owner, node
        return path, owner, None

    def module_initial_origins(self, path: Path) -> tuple[dict[str, set[_Origin]], dict[str, tuple[Path, str]]]:
        """Flow-sensitively collect module-level symbol origins for methods/classes."""
        if path in self.init_origins:
            orig, dotted = self.init_origins[path]
            return {k: set(v) for k, v in orig.items()}, dict(dotted)
        env: dict[str, set[_Origin]] = {}
        dotted: dict[str, tuple[Path, str]] = {}

        def _snapshot():
            return {k: set(v) for k, v in env.items()}

        def _merge(states):
            _merge_origin_maps(env, states)

        def _br(blocks, *, handler_names=None) -> None:
            snap, states = _snapshot(), []
            for idx, blk in enumerate(blocks):
                env.clear(); env.update({k: set(v) for k, v in snap.items()})
                if handler_names and (hn := handler_names[idx]):
                    env[hn] = {_LOCAL_ORIGIN}
                _walk(blk); states.append(_snapshot())
            _merge(states)

        def _bind(target: ast.AST, rhs: set[_Origin]) -> None:
            # SQL dispatch aliases lack a validated connection at module scope.
            bound = {_LOCAL_ORIGIN if o.ref in _PANDAS_SQL_DISPATCH else o for o in rhs}
            for n in _iter_assigned_names(target):
                env[n] = set(bound) if isinstance(target, ast.Name) else {_LOCAL_ORIGIN}

        def _walk(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.Import, ast.ImportFrom)):
                    imp_o, imp_d = self.import_stmt_origins(path, st)
                    env.update({k: {o} for k, o in imp_o.items()}); dotted.update(imp_d)
                elif isinstance(st, (*_METHOD, ast.ClassDef)):
                    env[st.name] = {_LOCAL_ORIGIN}
                elif isinstance(st, ast.Assign) or (isinstance(st, ast.AnnAssign) and st.value is not None):
                    rhs = _eval_expr_origins(st.value, env, dotted, {}, self)
                    for t in (st.targets if isinstance(st, ast.Assign) else [st.target]):
                        _bind(t, rhs)
                elif isinstance(st, ast.Delete):
                    env.update({t.id: {_UNBOUND_ORIGIN} for t in st.targets if isinstance(t, ast.Name)})
                elif isinstance(st, ast.If):
                    _br(_if_branches(st))
                elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    snap = _snapshot()
                    if isinstance(st, (ast.For, ast.AsyncFor)):
                        _bind(st.target, _eval_expr_origins(st.iter, env, dotted, {}, self, iter_elems=True))
                    _walk(st.body)
                    end = _snapshot()
                    _merge([snap, end])
                    _walk(st.orelse)
                    _merge([end, _snapshot()])
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for it in st.items:
                        if it.optional_vars is not None:
                            _bind(it.optional_vars, _eval_expr_origins(it.context_expr, env, dotted, {}, self))
                    _walk(st.body)
                elif isinstance(st, ast.Try) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
                    _walk_try(st, _walk, _snapshot, _merge, _br)

        _walk(self.trees[path].body)
        self.init_origins[path] = ({k: set(v) for k, v in env.items()}, dict(dotted))
        return env, dotted

    @staticmethod
    def external_name(name: str, bindings: dict[str, tuple[Path | None, str]]) -> str:
        key, _, suffix = name.partition(".")
        while suffix and key not in bindings:
            part, _, suffix = suffix.partition(".")
            key += "." + part
        imported = bindings.get(key)
        if not imported or imported[0] is not None:
            return ""
        return ".".join(filter(None, (imported[1], suffix)))

    def resolve(
        self, path: Path, name: str, bindings: dict[str, tuple[Path | None, str]] | None = None,
    ) -> tuple[Path | None, ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef | None]:
        if bindings is None:
            bindings = self.module_imports(path)
        key, _, suffix = name.partition(".")
        while suffix and key not in bindings:
            part, _, suffix = suffix.partition(".")
            key += "." + part
        imported = bindings.get(key)
        if imported:
            path, symbol = imported
            if path is None:
                return None, None, None
            name = ".".join(filter(None, (symbol, suffix)))
        return self.resolve_symbol(path, name)

    def factor_classes(
        self, path: Path, cls: ast.ClassDef, visiting: set[ast.ClassDef],
    ) -> list[tuple[Path, ast.ClassDef]]:
        if cls in visiting:
            return []
        parents = []
        factor = any(isinstance(m, _METHOD) and m.name == "calculate_factor" for m in cls.body)
        for base in cls.bases:
            if not isinstance(base, (ast.Name, ast.Attribute)):
                continue
            name = ast.unparse(base)
            if name.split(".")[-1] == "FactorBase":
                factor = True
                continue
            source, parent, _ = self.resolve(path, name)
            if parent:
                parents.extend(self.factor_classes(source, parent, visiting | {cls}))
        return [*parents, (path, cls)] if factor or parents else []


@dataclass(frozen=True)
class _CallableBinding:
    target: str | None = None
    conn_attr: str | None = None
    method_attr: str | None = None


@dataclass
class _LocalClosure:
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
    name: str | None
    free_vars: frozenset[str]
    dflt_conn: frozenset[str]
    dflt_der: frozenset[str]
    dflt_origins: dict[str, frozenset[_Origin]]
    last_sig: tuple[Any, ...]
    outer_conn: set[str]
    outer_der: set[str]
    outer_origins: dict[str, set[_Origin]]
    returns_conn: bool = False


def _fn_params(args: ast.arguments) -> set[str]:
    return {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a}


def _collect_scope_info(body: list[ast.stmt], params: set[str]) -> tuple[set[str], set[str], frozenset[str]]:
    """Return ``(local_bound, nonlocals, free_vars)`` for a function body."""
    nonlocals, globals_, stores, loads = set(), set(), set(), set()

    def _walk_expr(node: ast.AST | None, shadowed: frozenset[str]) -> None:
        if node is None:
            return
        if isinstance(node, ast.Name):
            (stores.add(node.id) if isinstance(node.ctx, (ast.Store, ast.Del)) else (loads.add(node.id) if node.id not in shadowed else None))
            return
        if isinstance(node, ast.Lambda):
            for d in (*node.args.defaults, *node.args.kw_defaults):
                _walk_expr(d, shadowed)
            _walk_expr(node.body, shadowed | _fn_params(node.args))
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            sh = shadowed
            for idx, g in enumerate(node.generators):
                _walk_expr(g.iter, shadowed if idx == 0 else sh)
                sh = sh | frozenset(_iter_assigned_names(g.target))
                for cond in g.ifs:
                    _walk_expr(cond, sh)
            for sub in ((node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)):
                _walk_expr(sub, sh)
            return
        if isinstance(node, ast.NamedExpr):
            _walk_expr(node.value, shadowed); stores.add(node.target.id)
            return
        for child in ast.iter_child_nodes(node):
            _walk_expr(child, shadowed)

    def _walk_stmts(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.Nonlocal):
                nonlocals.update(st.names)
            elif isinstance(st, ast.Global):
                globals_.update(st.names)
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                stores.update(a.asname or a.name.split(".")[0] for a in st.names)
            elif isinstance(st, _METHOD):
                stores.add(st.name)
                for expr in (*st.decorator_list, *st.args.defaults, *st.args.kw_defaults):
                    _walk_expr(expr, frozenset())
                loads.update(_collect_scope_info(st.body, _fn_params(st.args))[2])
            elif isinstance(st, ast.ClassDef):
                stores.add(st.name)
                for expr in (*st.decorator_list, *st.bases, *(k.value for k in st.keywords)):
                    _walk_expr(expr, frozenset())
                loads.update(_collect_scope_info(st.body, set())[2])
            elif isinstance(st, ast.ExceptHandler):
                _walk_expr(st.type, frozenset())
                if st.name:
                    stores.add(st.name)
                _walk_stmts(st.body)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                _walk_expr(st.subject, frozenset())
                for c in st.cases:
                    stores.update(_iter_match_names(c.pattern)); _walk_expr(c.guard, frozenset()); _walk_stmts(c.body)
            elif isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
                for fname, val in ast.iter_fields(st):
                    if fname in ("body", "orelse", "finalbody", "handlers") and isinstance(val, list):
                        _walk_stmts(val)
                    elif isinstance(val, list):
                        for item in val:
                            if isinstance(item, ast.AST):
                                _walk_expr(item, frozenset())
                    elif isinstance(val, ast.AST):
                        _walk_expr(val, frozenset())
            else:
                _walk_expr(st, frozenset())

    _walk_stmts(body)
    local_bound = (params | stores) - nonlocals - globals_
    return local_bound, nonlocals, frozenset((loads - local_bound - globals_) | nonlocals)


_EXT_MOD_APIS: dict[str, frozenset[str]] = {
    "pyarrow": frozenset({"OSFile", "memory_map", "input_stream"}),
    "pyarrow.fs": frozenset({"LocalFileSystem", "S3FileSystem", "GcsFileSystem", "HadoopFileSystem", "FileSystem"}),
    "requests": _HTTP_VERBS | {"Session"}, "requests.api": _HTTP_VERBS, "requests.sessions": _HTTP_VERBS | {"Session"},
    "httpx": _HTTP_VERBS | {"stream", "Client", "AsyncClient"},
    "urllib.request": frozenset({"urlopen", "urlretrieve", "build_opener", "OpenerDirector"}),
    "http.client": frozenset({"HTTPConnection", "HTTPSConnection"}),
    "socket": frozenset({"socket", "create_connection", "create_server", "fromfd"}),
    "aiohttp": frozenset({"ClientSession", "request"}),
    "urllib3": frozenset({"request", "PoolManager", "HTTPConnectionPool", "HTTPSConnectionPool"}),
    "numpy": frozenset({"load", "loadtxt", "genfromtxt", "fromfile", "memmap"}),
    "io": frozenset({"open", "FileIO", "open_code"}),
    "os": frozenset({"open", "fdopen", "popen"}),
    "sqlite3": frozenset({"connect"}), "h5py": frozenset({"File"}), "builtins": frozenset({"open"}),
    "sqlalchemy": frozenset({"create_engine"}), "sqlalchemy.engine": frozenset({"create_engine"}),
}
_PA_IO_MODS = frozenset({"pyarrow.parquet", "pyarrow.csv", "pyarrow.dataset", "pyarrow.feather", "pyarrow.json", "pyarrow.orc", "pyarrow.ipc"})
_PA_IO_APIS = frozenset({"dataset", "parquet_dataset", "ParquetFile", "ParquetDataset", "ORCFile", "RecordBatchFileReader", "RecordBatchStreamReader"})
_SCIPY_IO_APIS = frozenset({"loadmat", "mmread", "readsav", "netcdf_file", "hb_read", "loadarff", "read", "FortranFile"})


def _external_reader(name: str) -> bool:
    """Match resolved library APIs, never a method name alone."""
    module, _, api = name.rpartition(".")
    if module == "duckdb":
        return api in {"connect", "execute", "sql", "query", "table", "query_df"} or (api.startswith(("read_", "from_")) and api not in {"from_df", "from_arrow"})
    if module == "duckdb.default_connection":
        return api in _CONNECTION_SQL or api == "table" or api.startswith(("read_", "from_"))
    if module == "pandas" or module.startswith("pandas.io."):
        return api.startswith("read_") or api in {"HDFStore", "ExcelFile"}
    if module == "polars" or module.startswith("polars.io."):
        return api.startswith(("read_", "scan_"))
    if module == "dask.dataframe" or module.startswith("dask.dataframe.io."):
        return api.startswith("read_")
    if module in _PA_IO_MODS:
        return api.startswith(("read_", "open_")) or api in _PA_IO_APIS
    if module == "scipy.io" or module.startswith("scipy.io."):
        return api in _SCIPY_IO_APIS
    if module in _EXTERNAL_INSTANCE_TYPES:
        return api in {"open", "read_text", "read_bytes"}
    return api in _EXT_MOD_APIS.get(module, ())


def _if_branches(node: ast.If | ast.IfExp) -> tuple:
    if isinstance(node.test, ast.Constant):
        return (node.body if node.test.value else node.orelse,)
    return node.body, node.orelse


def _walk_try(node, walk, snapshot, merge, branches):
    # A handler may see any completed prefix, but never an assignment in else.
    prefixes = [snapshot()]
    for statement in node.body:
        walk([statement])
        prefixes.append(snapshot())
    walk(node.orelse)
    if node.handlers:
        normal = snapshot()
        merge(prefixes)
        branches([h.body for h in node.handlers], handler_names=[h.name for h in node.handlers])
        merge([normal, snapshot()])
    walk(node.finalbody)


def _merge_origin_maps(dst: dict[str, set[_Origin]], states: list[dict[str, set[_Origin]]]) -> None:
    keys = set().union(*(s.keys() for s in states))
    dst.clear()
    for k in keys:
        default = _LOCAL_ORIGIN if "." in k else _UNBOUND_ORIGIN
        dst[k] = {o for s in states for o in (s.get(k) or (default,))}


def _attr_origin(o: _Origin, attr: str, dotted_local: dict[str, tuple[Path, str]]) -> _Origin:
    if attr in ("loc", "iloc") and (o.kind == "dataframe" or (o.kind == "instance" and o.ref == "pandas.DataFrame")):
        return _DF_ORIGIN
    if o.kind in ("imported", "instance"):
        if attr == "__dict__" and o.kind == "imported":
            return _Origin("module_dict", o.ref, o.path)
        nxt = f"{o.ref}.{attr}" if o.ref else attr
        if o.path is None and (loc := dotted_local.get(nxt)) is not None:
            return _Origin("imported", loc[1], loc[0])
        return _Origin("imported", nxt, o.path)
    if o.kind == "dynamic_module":
        return _Origin("dynamic_module", f"{o.ref}.{attr}" if o.ref else attr)
    return _Origin("external_source", o.ref) if o.kind == "external_source" else _LOCAL_ORIGIN


def _eval_expr_origins(
    expr: ast.AST, sym_origins: dict[str, set[_Origin]], dotted_local: dict[str, tuple[Path, str]],
    consts: dict[str, Any], modules: _LocalModules, connections: set[str] = frozenset(), *, iter_elems: bool = False,
) -> set[_Origin]:
    def rec(node: ast.AST) -> set[_Origin]:
        while isinstance(node, ast.NamedExpr):
            node = node.value
        if isinstance(node, ast.Name):
            out = {_MANAGED_ORIGIN} if node.id in connections else set()
            for o in sym_origins.get(node.id) or (_UNBOUND_ORIGIN,):
                if o.kind != "unbound":
                    out.add(o)
                elif node.id == "__builtins__":
                    out.update((_Origin("imported", "builtins"), _Origin("module_dict", "builtins")))
                else:
                    out.add(_Origin("imported", imp) if (imp := _IMPLICIT_IMPORTS.get(node.id)) else o)
            return out or {_LOCAL_ORIGIN}
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self" and (sa := sym_origins.get(f"self.{node.attr}")):
                return set(sa)
            return {_attr_origin(o, node.attr, dotted_local) for o in rec(node.value)} or {_LOCAL_ORIGIN}
        if isinstance(node, ast.Subscript):
            key_s = _const_str(node.slice, consts)
            return {
                (_Origin("imported", f"{o.ref}.{key_s}" if o.ref else key_s, o.path) if key_s is not None else _Origin("dynamic_module", o.ref))
                if o.kind == "module_dict" else (_DF_ORIGIN if o.kind == "dataframe" else _LOCAL_ORIGIN)
                for o in rec(node.value)
            } or {_LOCAL_ORIGIN}
        if isinstance(node, ast.IfExp):
            return set().union(*(rec(branch) for branch in _if_branches(node)))
        if isinstance(node, ast.BoolOp):
            return {o for v in node.values for o in rec(v)} or {_LOCAL_ORIGIN}
        if isinstance(node, ast.Call):
            func = node.func
            while isinstance(func, ast.NamedExpr):
                func = func.value
            if isinstance(func, ast.Attribute) and func.attr == "get":
                if mod_dicts := [o for o in rec(func.value) if o.kind == "module_dict"]:
                    key_s = _const_str(node.args[0], consts) if node.args else None
                    return {_Origin("imported", f"{o.ref}.{key_s}" if o.ref else key_s, o.path) if key_s is not None else _Origin("dynamic_module", o.ref) for o in mod_dicts}
            out = set()
            for o in rec(func):
                if o.kind == "imported" and o.path is None and o.ref == "builtins.getattr" and len(node.args) >= 2:
                    attr_s = _const_str(node.args[1], consts)
                    for bo in rec(node.args[0]):
                        out.add(_attr_origin(bo, attr_s, dotted_local) if attr_s is not None else (
                            _Origin("dynamic_module", bo.ref)
                            if (bo.kind in ("imported", "dynamic_module", "external_source") or (bo.kind == "instance" and bo.ref in _EXTERNAL_INSTANCE_TYPES))
                            else _LOCAL_ORIGIN
                        ))
                elif o.kind == "imported" and o.path is None and o.ref == "builtins.vars" and len(node.args) == 1:
                    out.update(_Origin("module_dict", bo.ref, bo.path) if bo.kind == "imported" else (_Origin("dynamic_module", bo.ref) if bo.kind == "dynamic_module" else _LOCAL_ORIGIN) for bo in rec(node.args[0]))
                elif o.kind == "imported" and o.path is None and o.ref in ("importlib.import_module", "builtins.__import__"):
                    pos_a, kw_a, unr = _resolve_call_args(node, consts)
                    arg0 = pos_a[0] if pos_a else kw_a.get("name")
                    module = None if unr else _const_str(arg0, consts)
                    out.add(_Origin("imported", module) if module else _Origin("dynamic_module"))
                elif o.kind == "imported" and o.path is None:
                    out.add(_Origin("external_source", o.ref) if _external_reader(o.ref) else (_Origin("instance", o.ref) if o.ref in _CLASS_INSTANCE_ORIGINS else _LOCAL_ORIGIN))
                elif o.kind == "imported" and o.path is not None:
                    _, owner, method = modules.resolve_symbol(o.path, o.ref)
                    out.add(_Origin("instance", o.ref, o.path) if (owner is not None and method is None) else _LOCAL_ORIGIN)
                else:
                    out.add(o if o.kind in ("dynamic_module", "external_source") else _LOCAL_ORIGIN)
            if isinstance(func, ast.Attribute) and out == {_LOCAL_ORIGIN}:
                recv_os = rec(func.value)
                if recv_os and all(ro.kind == "dataframe" or (ro.kind == "instance" and ro.ref in ("pandas.DataFrame", "pandas.Series")) for ro in recv_os):
                    return {_DF_ORIGIN}
            return out or {_LOCAL_ORIGIN}
        return {_LOCAL_ORIGIN}

    if iter_elems:
        return ({o for elt in expr.elts for o in rec(elt)} or {_LOCAL_ORIGIN}) if isinstance(expr, (ast.List, ast.Tuple, ast.Set)) else {_LOCAL_ORIGIN}
    return rec(expr)


def _is_connection(
    expr: ast.AST, aliases: set[str], self_conn_attrs: set[str] | frozenset[str] = frozenset(), consts: dict[str, Any] | None = None,
) -> bool:
    while isinstance(expr, ast.NamedExpr):
        expr = expr.value
    if isinstance(expr, ast.Name):
        return expr.id in aliases
    if isinstance(expr, ast.Attribute):
        return expr.attr in self_conn_attrs and isinstance(expr.value, ast.Name) and expr.value.id == "self"
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "getattr" and len(expr.args) >= 2 and isinstance(expr.args[0], ast.Name) and expr.args[0].id == "self":
        return (attr := _const_str(expr.args[1], consts or {})) is not None and attr in self_conn_attrs
    return False


def _contains_connection(
    expr: ast.AST, connections: set[str], conn_derived: set[str],
    self_conn_attrs: set[str] | frozenset[str] = frozenset(), self_conn_derived: set[str] | frozenset[str] = frozenset(),
    consts: dict[str, Any] | None = None,
) -> bool:
    def rec(node: ast.AST | None, shadowed: frozenset[str] = frozenset()) -> bool:
        if node is None:
            return False
        if isinstance(node, ast.Name):
            return node.id not in shadowed and (node.id in connections or node.id in conn_derived)
        if ("self" not in shadowed and _is_connection(node, connections - shadowed, self_conn_attrs, consts)) or (
            "self" not in shadowed and isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" and node.attr in self_conn_derived
        ):
            return True
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            return rec(node.value, shadowed)
        if isinstance(node, (ast.BoolOp, ast.List, ast.Tuple, ast.Set)):
            return any(rec(x, shadowed) for x in (node.values if isinstance(node, ast.BoolOp) else node.elts))
        if isinstance(node, (ast.IfExp, ast.BinOp)):
            return rec(node.body if isinstance(node, ast.IfExp) else node.left, shadowed) or rec(node.orelse if isinstance(node, ast.IfExp) else node.right, shadowed)
        if isinstance(node, ast.Dict):
            return any(rec(x, shadowed) for x in (*node.values, *node.keys))
        if isinstance(node, (ast.DictComp, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            cur_sh = shadowed
            for g in node.generators:
                if rec(g.iter, cur_sh):
                    return True
                cur_sh = cur_sh | frozenset(_iter_assigned_names(g.target))
            roots = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
            return any(rec(x, cur_sh) for x in roots)
        if isinstance(node, ast.Lambda):
            if any(rec(d, shadowed) for d in (*node.args.defaults, *node.args.kw_defaults)):
                return True
            lparams = frozenset(a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, node.args.vararg, node.args.kwarg) if a)
            return rec(node.body, shadowed | lparams)
        return False

    return rec(expr)


def _iter_assigned_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _iter_assigned_names(elt)]
    return _iter_assigned_names(target.value) if isinstance(target, ast.Starred) else []


def _iter_match_names(pattern: ast.AST) -> list[str]:
    names = [n for attr in ("name", "rest") if isinstance(n := getattr(pattern, attr, None), str)]
    if (sub := getattr(pattern, "pattern", None)) is not None:
        names.extend(_iter_match_names(sub))
    for attr in ("patterns", "kwd_patterns"):
        for sub in getattr(pattern, attr, ()):
            names.extend(_iter_match_names(sub))
    return names


class _FactorFileAuditor:
    """Collects static dependency violations for one parsed Python module."""

    def __init__(self, rel_path: str, capability: CapabilityManifest) -> None:
        self.rel_path, self.cap, self.class_has_out_freq, self.data_freq = rel_path, capability, False, "1d"
        self.allowed_catalogs: frozenset[str] = _DEFAULT_CATALOGS | frozenset(
            c.strip().lower() for c in getattr(capability, "catalogs", ()) if isinstance(c, str) and c.strip()
        )
        self.missing_tables: set[str] = set()
        self.missing_fields: dict[str, set[str]] = defaultdict(set)
        self.evidence: list[EvidenceItem] = []
        self.categories: set[str] = set()
        self.impl_notes, self.dyn_notes, self.pool_missing = [], [], set()
        self.unresolved_sql: dict[ast.Call, str] = {}
        self.rebound_connections: dict[ast.ClassDef, set[str]] = defaultdict(set)

    def _external_source(self, line: int, name: str) -> None:
        note = f"external_data_source: {name}"
        self.impl_notes.append(note)
        self._add(line, "missing_impl", note)

    def _add(self, line: int, cat: str, detail: str) -> None:
        self.categories.add(cat)
        self.evidence.append(EvidenceItem(self.source_path, max(1, int(line)), cat, detail))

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

    def _unsupported_read_sql_table(self, line: int) -> None:
        self.impl_notes.append(_UNSUPPORTED_READ_SQL_TABLE_NOTE)
        self._add(line, "missing_impl", _UNSUPPORTED_READ_SQL_TABLE_NOTE)

    def _check_source_col(
        self, tgt: str, col: str, tgt_fields: _Projection | list[str] | set[str] | frozenset[str], tgt_origin: str | None, line: int,
    ) -> None:
        if tgt in self.cap.tables:
            self._check_table(tgt, col, line)
        elif col.lower() not in _source_fields(tgt_fields):
            if tgt_origin is not None and not self.cap.has_field(tgt_origin, col):
                self._check_table(tgt_origin, col, line)
            else:
                self.missing_fields[tgt].add(col)
                self._add(line, "missing_data", f"missing CTE output {tgt}.{col}")

    def _audit_expr_idents(self, expr: str, allowed_lower: set[str], outer_bindings: dict[str, Any], line: int, label: str) -> None:
        for pfx, col in _QUAL_COL_RE.findall(expr):
            if pfx.lower() in allowed_lower:
                continue
            if (binding := outer_bindings.get(pfx.lower())) is not None:
                if binding[1] is not None:
                    self._check_source_col(binding[0], col, binding[1], binding[2], line)
            else:
                self._dyn(line, f"unknown {label} qualifier {pfx!r} in {pfx}.{col}")
        for tok in _IDENT_RE.findall(_QUAL_COL_CHAIN_RE.sub(" ", expr)):
            if tok.upper() not in _SQL_KW and tok.lower() not in allowed_lower:
                self._dyn(line, f"unknown {label} column {tok!r}")

    def _validate_set_op_tail(
        self, set_tail: str, first_outputs: _Projection | None, line: int,
        ctes: dict[str, _Projection], origins: dict[str, str], subq_counter: list[int],
        outer_bindings: dict[str, Any], outer_scopes: tuple[tuple[list[set[str]], dict[str, int]], ...],
    ) -> bool:
        extracted = _extract_inline_subqueries(set_tail)
        if extracted is None:
            return False
        flat_tail, subqs = extracted[0].strip(), extracted[1]
        if any(not self._audit_sql_block(s, line, ctes, origins, subq_counter, outer_bindings, outer_scopes)[2] for s in subqs):
            return False
        m_order = re.match(r"^ORDER\s+BY\b", flat_tail, re.I)
        if not m_order:
            return True
        stripped_order = _strip_set_op_tail(flat_tail[m_order.end():].strip())
        if stripped_order is None or not stripped_order[0]:
            return False
        items = _split_top_level_commas(stripped_order[0])
        if not items or any(not it for it in items):
            return False
        first_lower = set(first_outputs.known_columns()) if first_outputs is not None else None
        for item in items:
            expr = _SQL_ORDER_DIR_RE.sub("", item).strip()
            if not expr:
                return False
            if re.fullmatch(r"\d+", expr):
                if (idx_pos := int(expr)) < 1 or (first_outputs is not None and idx_pos > first_outputs.width):
                    self._dyn(line, f"set-operation ORDER BY position {idx_pos} out of range")
            elif first_lower is None:
                self._dyn(line, "unresolved set-operation ORDER BY")
            else:
                self._audit_expr_idents(expr, first_lower, outer_bindings, line, "set-operation ORDER BY")
        return True

    def _audit_values_block(
        self, main_query: str, line: int,
        ctes: dict[str, _Projection], origins: dict[str, str], subq_counter: list[int],
        outer_bindings: dict[str, Any], outer_scopes: tuple[tuple[list[set[str]], dict[str, int]], ...],
        *, need_outputs: bool,
    ) -> tuple[_Projection | None, str | None, bool]:
        stripped = _strip_set_op_tail(main_query)
        if stripped is None or not (rest := _SQL_VALUES_HEAD_RE.sub("", stripped[0], count=1).strip()):
            return None, None, False
        rows = _split_top_level_commas(rest)
        if not rows or any(not (r.startswith("(") and _find_matching_paren(r, 0) == len(r) - 1) for r in rows):
            return None, None, False
        outer_cols = {f for scope_schemas, _ in outer_scopes for fields in scope_schemas for f in fields}
        width: int | None = None
        for row in rows:
            if (extracted := _extract_inline_subqueries(row[1:-1])) is None:
                return None, None, False
            elts = _split_top_level_commas(extracted[0])
            if not elts or any(not e for e in elts) or (width is not None and len(elts) != width):
                return None, None, False
            width = len(elts)
            if any(not self._audit_sql_block(s, line, ctes, origins, subq_counter, outer_bindings, outer_scopes)[2] for s in extracted[1]):
                return None, None, False
            for elt in elts:
                self._audit_expr_idents(elt, outer_cols, outer_bindings, line, "VALUES")
        val_outputs = _Projection(tuple(f"col{i}" for i in range(width or 0)))
        if stripped[1] and not self._validate_set_op_tail(
            stripped[1], val_outputs, line, ctes, origins, subq_counter, outer_bindings, outer_scopes,
        ):
            return None, None, False
        return (val_outputs if need_outputs else None), None, True

    def _audit_sql_block(
        self,
        query: str,
        line: int,
        parent_ctes: dict[str, _Projection],
        parent_origins: dict[str, str],
        subq_counter: list[int],
        outer_bindings: dict[str, tuple[str, _Projection | frozenset[str] | None, str | None]] | None = None,
        outer_scopes: tuple[tuple[list[set[str]], dict[str, int]], ...] = (),
        *,
        need_outputs: bool = False,
    ) -> tuple[_Projection | None, str | None, bool]:
        outer_bindings = outer_bindings or {}
        unwrapped = _unwrap_sql_parens(query)
        if unwrapped is None or not unwrapped:
            return None, None, False
        extracted = _extract_with_ctes(unwrapped)
        if extracted is None:
            return None, None, False
        cte_defs, main_query = extracted
        if _SQL_MALFORMED_TAIL_RE.search(main_query):
            return None, None, False

        ctes, origins, seen_in_with = dict(parent_ctes), dict(parent_origins), set()
        for cte_name, cte_body, explicit_cols in cte_defs:
            if cte_name in seen_in_with:
                return None, None, False
            seen_in_with.add(cte_name)
            cte_out, cte_origin, ok = self._audit_sql_block(
                cte_body, line, ctes, origins, subq_counter,
                outer_bindings, outer_scopes, need_outputs=True,
            )
            if not ok:
                return None, None, False
            if explicit_cols is not None:
                if cte_out is not None:
                    proj, too_many = cte_out.apply_aliases(explicit_cols)
                    if too_many:
                        self._dyn(line, f"too many CTE column aliases for {cte_name!r}")
                    ctes[cte_name] = proj
                else:
                    ctes[cte_name] = _Projection(tuple(explicit_cols))
            else:
                if cte_out is None or cte_out.has_unnamed:
                    self._dyn(line, f"unresolved CTE projection {cte_name}")
                    ctes[cte_name] = _Projection(())
                else:
                    ctes[cte_name] = cte_out
            if cte_origin is not None and explicit_cols is None:
                origins[cte_name] = cte_origin
            else:
                origins.pop(cte_name, None)

        branches = _split_sql_set_ops(main_query)
        if branches is None:
            return None, None, False
        if len(branches) > 1:
            stripped_last = _strip_set_op_tail(branches[-1])
            if stripped_last is None:
                return None, None, False
            branches[-1], set_tail = stripped_last
            has_tail_order = bool(re.match(r"^ORDER\s+BY\b", set_tail, re.I))
            first_outputs: _Projection | None = None
            branch_origins: set[str | None] = set()
            for idx, branch in enumerate(branches):
                b_out, b_origin, ok = self._audit_sql_block(
                    branch, line, ctes, origins, subq_counter,
                    outer_bindings, outer_scopes,
                    need_outputs=((need_outputs or has_tail_order) and idx == 0),
                )
                if not ok:
                    return None, None, False
                if idx == 0:
                    first_outputs = b_out
                branch_origins.add(b_origin)
            if set_tail and not self._validate_set_op_tail(
                set_tail, first_outputs, line, ctes, origins, subq_counter, outer_bindings, outer_scopes,
            ):
                return None, None, False
            origin = next(iter(branch_origins)) if len(branch_origins) == 1 else None
            return (first_outputs if need_outputs else None), origin, True

        if re.match(r"^\s*TABLE\b", main_query, re.I):
            m_tbl = _SQL_TABLE_STMT_RE.match(main_query)
            if not m_tbl:
                return None, None, False
            catalog, schema, rel, rest = m_tbl[1], m_tbl[2], m_tbl[3], (m_tbl[4] or "").strip()
            if catalog is None and schema is None and rel.upper() in _SQL_KW and rel.lower() not in ctes:
                return None, None, False
            if rest and not _SQL_TABLE_TAIL_RE.match(rest):
                return None, None, False
            table_ref = ".".join(p for p in (catalog, schema, rel) if p)
            main_query = f"SELECT * FROM {table_ref}" + (f" {rest}" if rest else "")
        elif _SQL_VALUES_HEAD_RE.match(main_query):
            return self._audit_values_block(
                main_query, line, ctes, origins, subq_counter, outer_bindings, outer_scopes, need_outputs=need_outputs,
            )
        elif not _SQL_SELECT_HEAD_RE.match(main_query):
            return None, None, False

        reserved = set(ctes) | set(outer_bindings) | {m.lower() for m in _IDENT_RE.findall(main_query)}
        deferred_subqueries: list[str] = []

        def _rewrite_body(fragment: str, *, allow_from_subq: bool) -> str | None:
            parts: list[str] = []
            clause, pos, n = "", 0, len(fragment)
            while pos < n:
                match = _SQL_SCOPE_TOKEN.search(fragment, pos)
                if match is None:
                    parts.append(fragment[pos:])
                    break
                parts.append(fragment[pos:match.start()])
                tok, pos = match[0], match.end()
                if tok == "(":
                    close_idx = _find_matching_paren(fragment, match.start())
                    if close_idx is None:
                        return None
                    inner = fragment[match.start() + 1 : close_idx]
                    pos = close_idx + 1
                    inner_unwrapped = _unwrap_sql_parens(inner)
                    if inner_unwrapped is None:
                        return None
                    if _SQL_SUBQUERY_START_RE.match(inner_unwrapped):
                        if allow_from_subq and clause == "FROM":
                            m_alias = _DERIVED_ALIAS_COLS_RE.match(fragment, pos)
                            explicit_derived: tuple[str, list[str], int] | None = None
                            if m_alias and m_alias[1].upper() not in _SQL_KW:
                                open_col = m_alias.end() - 1
                                close_col = _find_matching_paren(fragment, open_col)
                                if close_col is None:
                                    return None
                                raw_cols = [c.strip().strip('"').lower() for c in fragment[open_col + 1 : close_col].split(",")]
                                if not raw_cols or any(not _IDENT_RE.fullmatch(c) for c in raw_cols):
                                    return None
                                explicit_derived = (m_alias[1], raw_cols, close_col + 1)
                            sub_out, sub_origin, ok = self._audit_sql_block(
                                inner_unwrapped, line, ctes, origins, subq_counter,
                                outer_bindings, outer_scopes, need_outputs=True,
                            )
                            if not ok:
                                return None
                            while (synth := f"__subq_{subq_counter[0]}") in reserved or f"main.{synth}" in self.cap.tables:
                                subq_counter[0] += 1
                            subq_counter[0] += 1
                            reserved.add(synth)
                            if explicit_derived is not None:
                                alias_name, raw_cols, next_pos = explicit_derived
                                if sub_out is not None:
                                    proj, too_many = sub_out.apply_aliases(raw_cols)
                                    if too_many:
                                        self._dyn(line, f"too many derived table column aliases for {alias_name!r}")
                                    ctes[synth] = proj
                                else:
                                    ctes[synth] = _Projection(tuple(raw_cols))
                                origins.pop(synth, None)
                                parts.append(f" {synth} AS {alias_name} ")
                                pos = next_pos
                            else:
                                if sub_out is None or sub_out.has_unnamed:
                                    self._dyn(line, "unresolved SQL derived table projection")
                                    ctes[synth] = _Projection(())
                                else:
                                    ctes[synth] = sub_out
                                if sub_origin is not None:
                                    origins[synth] = sub_origin
                                parts.append(f" {synth} ")
                        else:
                            # Defer non-derived subqueries so correlated outer aliases resolve after FROM.
                            deferred_subqueries.append(inner_unwrapped)
                            parts.append(" (NULL) ")
                    else:
                        rewritten_inner = _rewrite_body(inner, allow_from_subq=False)
                        if rewritten_inner is None:
                            return None
                        parts.extend(("(", rewritten_inner, ")"))
                elif tok == ")":
                    return None
                elif tok == ",":
                    if allow_from_subq and clause in ("FROM", "ON", "USING"):
                        parts.append(" JOIN ")
                        clause = "FROM"
                    else:
                        parts.append(tok)
                else:
                    if not tok.startswith('"'):
                        upper = tok.upper()
                        if upper in ("FROM", "JOIN"):
                            clause = "FROM"
                        elif not (upper == "ON" and clause == "SELECT"):
                            clause = upper
                    parts.append(tok)
            return "".join(parts)

        flat_query = _rewrite_body(main_query, allow_from_subq=True)
        if flat_query is None:
            return None, None, False
        flat_query = _strip_duckdb_lambdas(flat_query)

        tables, table_refs, table_instances, table_func_aliases, cols, ext_cols, bare, functions, aliases, table_by_lower, natural_pairs, star_items, parse_ok = _parse_static_sql(
            flat_query, set(ctes), self.allowed_catalogs,
        )
        if not parse_ok:
            return None, None, False
        for fn in functions:
            if fn in _FILE_FUNCTIONS:
                self._dyn(line, f"external_file_io: {fn}()")
            elif fn not in _SUPPORTED_TABLE_FUNCS:
                self._dyn(line, f"unresolved SQL table function {fn}()")

        def _resolve_in_outer(col_lower: str) -> int:
            for scope_schemas, scope_using in outer_scopes:
                raw_hits = sum(col_lower in fields for fields in scope_schemas)
                if raw_hits:
                    return 1 if (raw_hits - scope_using.get(col_lower, 0)) == 1 else 2
            return 0

        join_merges = _extract_using_merges(flat_query)
        sources: dict[str, _Projection | frozenset[str]] = {}
        for table in tables:
            if table in ctes:
                sources[table] = ctes[table]
                for col in cols.get(table, []):
                    self._check_source_col(table, col, ctes[table], origins.get(table), line)
            elif table in self.cap.tables:
                sources[table] = self.cap.tables[table]
                for col in cols.get(table, []):
                    self._check_table(table, col, line)
            else:
                self._check_table(table, None, line)
        for qual, excluded, replacements, star_ok in star_items:
            if not star_ok:
                return None, None, False
            if qual is None and not (excluded or replacements):
                continue
            inst = _resolve_star_instance(qual, table_instances, self.allowed_catalogs) if qual is not None else (table_instances[0] if len(table_instances) == 1 else None)
            if inst is not None and inst[1] in sources:
                tgt = inst[1]
                if not (excluded or replacements):
                    continue
                ex_lower: set[str] = set()
                for eq, ex_col in excluded:
                    if eq is not None:
                        ex_inst = _resolve_star_instance(eq, table_instances, self.allowed_catalogs)
                        if ex_inst is None or ex_inst != inst:
                            self._dyn(line, f"unknown EXCLUDE qualifier {eq!r}")
                            continue
                    self._check_source_col(tgt, ex_col, sources[tgt], origins.get(tgt), line)
                    ex_lower.add(ex_col.lower())
                for _, rc in replacements:
                    if rc.lower() in ex_lower:
                        self.missing_fields[tgt].add(rc); self._add(line, "missing_data", f"replaced column {tgt}.{rc} was excluded")
                    else:
                        self._check_source_col(tgt, rc, sources[tgt], origins.get(tgt), line)
            elif qual is not None:
                if not (
                    (inst is not None and inst[1] in tables)
                    or (not (excluded or replacements) and "." not in qual and qual.strip('"').lower() in table_func_aliases)
                ):
                    self._dyn(line, f"unknown star qualifier {qual!r}")
            elif len(table_instances) > 1 and len(sources) == len(tables):
                all_fields = {f.lower() for src in sources.values() for f in _source_fields(src)}
                for eq, col in excluded:
                    if eq is not None:
                        ex_inst = _resolve_star_instance(eq, table_instances, self.allowed_catalogs)
                        if ex_inst is None or ex_inst[1] not in sources:
                            self._dyn(line, f"unknown EXCLUDE qualifier {eq!r}")
                        else:
                            self._check_source_col(ex_inst[1], col, sources[ex_inst[1]], origins.get(ex_inst[1]), line)
                    elif col.lower() not in all_fields:
                        self._dyn(line, f"unknown column {col!r} in EXCLUDE")
                if replacements:
                    ex_names = {ec.lower() for _, ec in excluded}
                    for _, col in replacements:
                        if col.lower() not in all_fields or col.lower() in ex_names:
                            self._dyn(line, f"unknown column {col!r} in REPLACE")
            elif not table_instances:
                return None, None, False
        for left_idx, right_idx in natural_pairs:
            left_tbl, right_tbl = table_refs[left_idx], table_refs[right_idx]
            if left_tbl in sources and right_tbl in sources:
                for shared_col in {f.lower() for f in _source_fields(sources[left_tbl])} & {f.lower() for f in _source_fields(sources[right_tbl])}:
                    join_merges[shared_col] = join_merges.get(shared_col, 0) + 1
        known_scope_cols = {f.lower() for src in sources.values() for f in _source_fields(src)} | {
            f for scope_schemas, _ in outer_scopes for fields in scope_schemas for f in fields
        }
        for pfx, col in ext_cols:
            if (binding := outer_bindings.get(pfx)) is not None:
                if binding[1] is not None:
                    self._check_source_col(binding[0], col, binding[1], binding[2], line)
            elif pfx not in known_scope_cols:
                self._dyn(line, f"unknown SQL qualifier {pfx!r} in {pfx}.{col}")
        if len(table_refs) == 1 and tables[0] in sources:
            tgt = tables[0]
            tgt_fields_lower = {field.lower() for field in _source_fields(sources[tgt])}
            for col in bare:
                if col.lower() in tgt_fields_lower:
                    continue
                outer_hit = _resolve_in_outer(col.lower())
                if outer_hit == 2:
                    self._dyn(line, f"ambiguous or unknown unqualified SQL column {col!r}")
                elif outer_hit == 0:
                    self._check_source_col(tgt, col, sources[tgt], origins.get(tgt), line)
        elif len(table_refs) > 1 and len(sources) == len(tables):
            schemas = [{field.lower() for field in _source_fields(sources[t])} for t in table_refs]
            for col in bare:
                col_lower = col.lower()
                raw_hits = sum(col_lower in fields for fields in schemas)
                inner_hits = raw_hits - join_merges.get(col_lower, 0)
                if inner_hits != 1 and not (raw_hits == 0 and _resolve_in_outer(col_lower) == 1):
                    self._dyn(line, f"ambiguous or unknown unqualified SQL column {col!r}")

        if deferred_subqueries:
            current_bindings = {
                alias_name: (tgt, sources.get(tgt), origins.get(tgt))
                for alias_name, tgt in aliases.items()
            }
            child_bindings = {**outer_bindings, **current_bindings}
            current_scope = [{field.lower() for field in _source_fields(sources[t])} for t in table_refs if t in sources]
            child_scopes = ((current_scope, dict(join_merges)), *outer_scopes) if current_scope else outer_scopes
            for sub_sql in deferred_subqueries:
                _, _, ok = self._audit_sql_block(
                    sub_sql, line, ctes, origins, subq_counter,
                    child_bindings, child_scopes, need_outputs=False,
                )
                if not ok:
                    return None, None, False

        outputs = _cte_output_columns(flat_query, sources, table_instances, self.allowed_catalogs, join_merges) if need_outputs else None
        origin = tables[0] if len(table_refs) == 1 and tables[0] in self.cap.tables else None
        return outputs, origin, True

    def _audit_sql(self, sql: str, line: int) -> None:
        stmts = _split_sql_statements(sql)
        if not stmts:
            self._dyn(line, "unsupported or unresolved SQL statement")
            return
        subq_counter = [0]
        for stmt in stmts:
            _, _, ok = self._audit_sql_block(stmt, line, {}, {}, subq_counter, need_outputs=False)
            if not ok:
                self._dyn(line, "unsupported or unresolved SQL statement")
                return

    def _audit_call(
        self, call: ast.Call, consts: dict[str, Any], dyn: set[str], params: set[str],
        assigned_cols: set[str], passthrough: frozenset[str] = frozenset(),
        *, name_override: str | None = None,
    ) -> None:
        name = name_override or (call.func.id if isinstance(call.func, ast.Name) else (call.func.attr if isinstance(call.func, ast.Attribute) else None))
        if name is None:
            return
        pt = passthrough if name == "__init__" else frozenset()
        pos_args, kw, unresolved_unpack = _resolve_call_args(call, consts, passthrough=pt)
        if name in _SQL_CALLS:
            if unresolved_unpack:
                self._dyn(call.lineno, f"unresolved unpacked args in {name}()")
            arg = pos_args[0] if pos_args else kw.get("query") or kw.get("sql")
            if arg is not None and (sql := self._resolve_arg(arg, consts, dyn, params, call.lineno, f"dynamic SQL expression in {name}()")) is not None:
                if name == "read_sql" and _is_bare_table_name(sql):
                    self._unsupported_read_sql_table(call.lineno)
                else:
                    self._audit_sql(sql, call.lineno)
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

    def _audit_body(
        self, fn: ast.FunctionDef | ast.AsyncFunctionDef, base_c: dict[str, Any], base_d: set[str], base_m: set[str], data_aliases: set[str],
        *, init_state: tuple[
            set[str], dict[str, str], dict[str, _CallableBinding], set[str], set[str], set[str],
            dict[str, set[_Origin]], dict[str, tuple[Path, str]],
        ] | None = None,
        init_assigned: set[str] | frozenset[str] = frozenset(),
    ) -> tuple[bool, set[str], set[str], set[str], set[str], dict[str, set[_Origin]]]:
        consts, params, pos = dict(base_c), {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}, [*fn.args.posonlyargs, *fn.args.args]
        passthrough = frozenset(a.arg for a in (fn.args.vararg, fn.args.kwarg) if a is not None)
        local_bound, nonlocals, _ = _collect_scope_info(fn.body, params | set(passthrough))
        outer_conn_writes: set[str] = set()
        outer_der_writes: set[str] = set()
        outer_origin_writes: dict[str, set[_Origin]] = defaultdict(set)
        local_closures: list[_LocalClosure] = []
        closure_by_node: dict[int, _LocalClosure] = {}
        named_closures: dict[str, _LocalClosure] = {}
        in_converge = False
        # Only defer non-escaping closures. Other references may invoke a callback
        # outside the visible frame and still require conservative convergence.
        direct = set()
        stack = list(fn.body)
        while stack:
            child = stack.pop()
            if isinstance(child, (*_METHOD, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                direct.add(child.func)
            stack.extend(ast.iter_child_nodes(child))
        call_only = {n.id for n in direct} - {
            n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n not in direct
        }
        for arg, dflt in (*zip(pos[len(pos) - len(fn.args.defaults) :], fn.args.defaults), *zip(fn.args.kwonlyargs, fn.args.kw_defaults)):
            if dflt is not None and (val := _const_str(dflt, consts)) is not None:
                consts[arg.arg] = val
        mutated = _find_mutated_names(fn.body)
        consts, dyn, masks = self._collect_bindings(fn.body, consts, base_d, base_m)
        tuple_bindings, dyn_tuples = _collect_tuple_bindings(fn.body, mutated)
        aliases, assigned_cols, assigns = set(data_aliases), set(init_assigned), [n for n in ast.walk(fn) if isinstance(n, ast.Assign)]
        deferred_lambdas = {
            n.value for n in assigns if isinstance(n.value, ast.Lambda) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id in call_only
        }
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

        # Framework names may be injected into the namespace or passed explicitly.
        # A real import or assignment takes precedence over the injected default.
        module_names = self.modules.module_names(self.path)
        injected = set(self.cap.managed_connections) - module_names - local_bound
        if init_state is not None:
            connections, instances, callables, conn_derived, self_conn_attrs, self_conn_derived = (
                set(init_state[0]), dict(init_state[1]), dict(init_state[2]), set(init_state[3]), set(init_state[4]), set(init_state[5]),
            )
            sym_origins, dotted_local = {k: set(v) for k, v in init_state[6].items()}, dict(init_state[7])
        else:
            connections = injected | (params & self.cap.managed_connections)
            instances = {"self": self.owner.name, "cls": self.owner.name} if self.owner else {}
            callables, conn_derived, self_conn_derived = {}, set(), set()
            self_conn_attrs = set(self.cap.managed_connections) - self.rebound_connections.get(self.owner, set())
            sym_origins, dotted_local = ({}, {}) if (fn.name == "<scope>" and self.owner is None) else self.modules.module_initial_origins(self.path)
            for p in params | set(passthrough):
                sym_origins[p] = {_DF_ORIGIN} if p in data_aliases else ({_MANAGED_ORIGIN} if p in connections else {_LOCAL_ORIGIN})
        returns_conn = False
        _sets = (connections, conn_derived, self_conn_attrs, self_conn_derived)

        def _snap():
            return (*(set(s) for s in _sets), dict(instances), dict(callables), {k: set(v) for k, v in sym_origins.items()})

        def _restore(st):
            for dst, src in zip(_sets, st[:4]):
                dst.clear(); dst.update(src)
            instances.clear(); instances.update(st[4]); callables.clear(); callables.update(st[5])
            sym_origins.clear(); sym_origins.update({k: set(v) for k, v in st[6].items()})

        def _merge(states):
            for idx, (safe_s, der_s) in enumerate(((connections, conn_derived), (self_conn_attrs, self_conn_derived))):
                all_s = set().union(*(s[idx * 2] for s in states))
                keep = set(states[0][idx * 2]).intersection(*(s[idx * 2] for s in states[1:]))
                safe_s.clear(); safe_s.update(keep)
                der_s.clear(); der_s.update(*(s[idx * 2 + 1] for s in states), all_s - keep)
            instances.clear(); instances.update({k: v for k, v in states[0][4].items() if all(s[4].get(k) == v for s in states[1:])})
            callables.clear(); callables.update({k: v for k, v in states[0][5].items() if all(s[5].get(k) == v for s in states[1:])})
            _merge_origin_maps(sym_origins, [s[6] for s in states])

        static_consts = {k: v for k, v in consts.items() if k not in params}

        def _eval_origins(expr: ast.AST, *, iter_elems: bool = False) -> set[_Origin]:
            return _eval_expr_origins(expr, sym_origins, dotted_local, static_consts, self.modules, connections, iter_elems=iter_elems)

        def _run_branches(blocks, *, isolate_assigned: bool = False, handler_names: list[str | None] | None = None) -> None:
            nonlocal assigned_cols
            snap, before_assigned = _snap(), set(assigned_cols)
            merged_assigned, states = set(before_assigned), []
            for idx, blk in enumerate(blocks):
                if isolate_assigned:
                    assigned_cols = set(before_assigned)
                _restore(snap)
                if handler_names and (hn := handler_names[idx]):
                    connections.discard(hn); conn_derived.discard(hn); instances.pop(hn, None); callables.pop(hn, None); named_closures.pop(hn, None)
                    sym_origins[hn] = {_LOCAL_ORIGIN}
                _audit_stmts(blk); merged_assigned.update(assigned_cols); states.append(_snap())
            if isolate_assigned:
                assigned_cols = merged_assigned
            _merge(states)

        def _is_conn(expr: ast.AST) -> bool:
            return _is_connection(expr, connections, self_conn_attrs, consts)

        def _has_conn(expr: ast.AST) -> bool:
            return _contains_connection(expr, connections, conn_derived, self_conn_attrs, self_conn_derived, consts)

        def _set_conn_derived(name: str, flag: bool) -> None:
            conn_derived.add(name) if flag else conn_derived.discard(name)

        def _mark_outer_conn(name: str) -> None:
            if name in nonlocals:
                outer_conn_writes.add(name)

        def _mark_outer_der(name: str) -> None:
            if name != "self" and (name in nonlocals or name not in local_bound):
                outer_der_writes.add(name)

        def _mark_outer_origin(name: str, origs: set[_Origin]) -> None:
            if name in nonlocals:
                outer_origin_writes[name].update(origs)

        def _apply_outer_writes(child_oc: set[str], child_od: set[str], child_oo: dict[str, set[_Origin]] | None = None) -> None:
            for n in child_oc:
                connections.add(n); callables.pop(n, None); sym_origins[n] = {_MANAGED_ORIGIN}
                if n in nonlocals or n not in local_bound:
                    outer_conn_writes.add(n)
            for n in child_od:
                conn_derived.add(n); callables.pop(n, None)
                if n in nonlocals or n not in local_bound:
                    outer_der_writes.add(n)
            for n, origs in (child_oo or {}).items():
                if origs:
                    sym_origins[n] = (sym_origins.get(n) or set()) | set(origs)
                    if n in nonlocals:
                        outer_origin_writes[n].update(origs)

        def _apply_import(stmt: ast.Import | ast.ImportFrom) -> None:
            imp_o, imp_d = self.modules.import_stmt_origins(self.path, stmt)
            dotted_local.update(imp_d)
            for k, o in imp_o.items():
                connections.discard(k); conn_derived.discard(k)
                instances.pop(k, None); callables.pop(k, None); named_closures.pop(k, None)
                sym_origins[k] = {o}
                _mark_outer_origin(k, {o})

        def _closure_sig(free_vars: frozenset[str]) -> tuple[Any, ...]:
            return (
                frozenset(connections & free_vars),
                frozenset(conn_derived & free_vars),
                frozenset(self_conn_attrs) if "self" in free_vars else frozenset(),
                frozenset(self_conn_derived) if "self" in free_vars else frozenset(),
                frozenset((k, frozenset(v)) for k, v in sym_origins.items() if k in free_vars or ("self" in free_vars and k.startswith("self."))),
            )

        def _taint_target(target: ast.AST) -> None:
            if isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
                for elt in (target.elts if isinstance(target, (ast.Tuple, ast.List)) else (target.value,)):
                    _taint_target(elt)
                return
            cur = target
            while isinstance(cur, (ast.Subscript, ast.Attribute, ast.Call)):
                if isinstance(cur, ast.Attribute) and isinstance(cur.value, ast.Name) and cur.value.id == "self":
                    self_conn_derived.add(cur.attr); return
                if isinstance(cur, ast.Call):
                    if not (isinstance(cur.func, ast.Attribute) and cur.func.attr in ("get", "setdefault")):
                        return
                    cur = cur.func.value
                else:
                    cur = cur.value
            if isinstance(cur, ast.Name) and cur.id != "self":
                conn_derived.add(cur.id); callables.pop(cur.id, None); _mark_outer_der(cur.id)

        def _track_binding(target: ast.AST, value: ast.AST, *, value_origins: set[_Origin] | None = None) -> None:
            val_os = set(value_origins) if value_origins is not None else _eval_origins(value)
            if isinstance(target, ast.Subscript):
                if _has_conn(value):
                    _taint_target(target)
                return
            if isinstance(target, ast.Attribute):
                if isinstance(target.value, ast.Name) and target.value.id == "self":
                    if _is_conn(value):
                        self_conn_attrs.add(target.attr); self_conn_derived.discard(target.attr)
                        sym_origins[f"self.{target.attr}"] = {_MANAGED_ORIGIN}
                    else:
                        self_conn_attrs.discard(target.attr)
                        if self.owner and target.attr in self.cap.managed_connections:
                            self.rebound_connections[self.owner].add(target.attr)
                        self_conn_derived.add(target.attr) if _has_conn(value) else self_conn_derived.discard(target.attr)
                        sym_origins[f"self.{target.attr}"] = set(val_os)
                elif _has_conn(value):
                    _taint_target(target)
                return
            if not isinstance(target, ast.Name):
                if (
                    isinstance(target, (ast.Tuple, ast.List))
                    and isinstance(value, (ast.Tuple, ast.List))
                    and len(target.elts) == len(value.elts)
                    and not any(isinstance(x, ast.Starred) for x in (*target.elts, *value.elts))
                ):
                    evaluated = [(st, _is_conn(sv), _has_conn(sv), _eval_origins(sv), sv) for st, sv in zip(target.elts, value.elts)]
                    for sub_t, sub_is_conn, sub_has_conn, sub_os, sub_v in evaluated:
                        if isinstance(sub_t, ast.Name):
                            n = sub_t.id
                            instances.pop(n, None); callables.pop(n, None); named_closures.pop(n, None)
                            if sub_is_conn:
                                connections.add(n); conn_derived.discard(n); sym_origins[n] = {_MANAGED_ORIGIN}
                                _mark_outer_conn(n)
                            else:
                                connections.discard(n); _set_conn_derived(n, sub_has_conn)
                                sym_origins[n] = set(sub_os); _mark_outer_origin(n, sub_os)
                                if sub_has_conn:
                                    _mark_outer_der(n)
                        elif isinstance(sub_t, (ast.Tuple, ast.List)):
                            _track_binding(sub_t, sub_v, value_origins=sub_os)
                        elif isinstance(sub_t, ast.Attribute) and isinstance(sub_t.value, ast.Name) and sub_t.value.id == "self":
                            _track_binding(sub_t, sub_v, value_origins=sub_os)
                        elif sub_has_conn:
                            _taint_target(sub_t)
                    return
                has_conn = _has_conn(value)
                target_os = set(val_os) if value_origins is not None else {_LOCAL_ORIGIN}
                for n in _iter_assigned_names(target):
                    connections.discard(n); instances.pop(n, None); callables.pop(n, None); named_closures.pop(n, None)
                    sym_origins[n] = set(target_os); _mark_outer_origin(n, target_os)
                    _set_conn_derived(n, has_conn)
                    if has_conn:
                        _mark_outer_der(n)
                if has_conn:
                    _taint_target(target)
                return
            name = target.id
            if isinstance(value, ast.Lambda) and (lam_cl := closure_by_node.get(id(value))) is not None:
                lam_cl.name = name
                named_closures[name] = lam_cl
            elif isinstance(value, ast.Name) and (ref_cl := named_closures.get(value.id)) is not None:
                named_closures[name] = ref_cl
            else:
                named_closures.pop(name, None)
            is_conn = _is_conn(value)
            connections.add(name) if is_conn else connections.discard(name)
            sym_origins[name] = {_MANAGED_ORIGIN} if is_conn else set(val_os)
            _mark_outer_origin(name, sym_origins[name])
            instances.pop(name, None)
            if isinstance(value, ast.Call) and isinstance(value.func, (ast.Name, ast.Attribute)):
                instances[name] = ast.unparse(value.func)
            if is_conn:
                callables.pop(name, None); conn_derived.discard(name); _mark_outer_conn(name)
                return
            if name in mutated:
                callables.pop(name, None)
                if _has_conn(value):
                    conn_derived.add(name); _mark_outer_der(name)
                return
            if isinstance(value, ast.Attribute) and _is_conn(value.value):
                callables[name] = _CallableBinding(conn_attr=value.attr); conn_derived.add(name); _mark_outer_der(name)
            elif isinstance(value, ast.Name) and value.id in callables:
                callables[name] = callables[value.id]; _set_conn_derived(name, value.id in conn_derived)
                if value.id in conn_derived:
                    _mark_outer_der(name)
            elif isinstance(value, ast.Name) and value.id not in connections and value.id not in aliases and value.id not in conn_derived:
                callables[name] = _CallableBinding(target=value.id); conn_derived.discard(name)
            elif isinstance(value, ast.Attribute) and isinstance(value.value, (ast.Name, ast.Attribute)) and not _has_conn(value.value):
                key = ast.unparse(value.value)
                callables[name] = _CallableBinding(target=f"{instances.get(key, key)}.{value.attr}", method_attr=value.attr)
                conn_derived.discard(name)
            else:
                callables.pop(name, None)
                has_c = _has_conn(value)
                _set_conn_derived(name, has_c)
                if has_c:
                    _mark_outer_der(name)

        def _call_has_conn(call_node: ast.Call) -> bool:
            pos_a, kw_a, _ = _resolve_call_args(call_node, consts)
            all_args = (*call_node.args, *(k.value for k in call_node.keywords), *pos_a, *kw_a.values())
            return any(_has_conn(a) for a in all_args)

        def _restore_names(saved: dict[str, tuple[bool, bool, str | None, _CallableBinding | None, set[_Origin] | None]]) -> None:
            for n, (in_c, in_d, inst, cb, origs) in saved.items():
                connections.add(n) if in_c else connections.discard(n)
                _set_conn_derived(n, in_d)
                instances.__setitem__(n, inst) if inst is not None else instances.pop(n, None)
                callables.__setitem__(n, cb) if cb is not None else callables.pop(n, None)
                sym_origins.__setitem__(n, set(origs)) if origs is not None else sym_origins.pop(n, None)

        def _default_arg_state(args: ast.arguments) -> tuple[frozenset[str], frozenset[str], dict[str, frozenset[_Origin]]]:
            apos = [*args.posonlyargs, *args.args]
            d_conn, d_der, d_orig = set(), set(), {}
            for arg, dflt in (*zip(apos[len(apos) - len(args.defaults) :], args.defaults), *zip(args.kwonlyargs, args.kw_defaults)):
                if dflt is not None:
                    if _is_conn(dflt):
                        d_conn.add(arg.arg)
                    elif _has_conn(dflt):
                        d_der.add(arg.arg)
                    d_orig[arg.arg] = frozenset(_eval_origins(dflt))
            return frozenset(d_conn), frozenset(d_der), d_orig

        def _audit_lambda_body(
            node: ast.Lambda, dflt_conn: frozenset[str], dflt_der: frozenset[str], dflt_origins: dict[str, frozenset[_Origin]],
        ) -> bool:
            lparams = _fn_params(node.args)
            saved = {
                n: (n in connections, n in conn_derived, instances.get(n), callables.get(n), set(sym_origins[n]) if n in sym_origins else None)
                for n in lparams
            }
            saved_nc = {n: named_closures.get(n) for n in lparams}
            for n in lparams:
                connections.discard(n); conn_derived.discard(n); instances.pop(n, None); callables.pop(n, None); named_closures.pop(n, None)
                sym_origins[n] = set(dflt_origins[n]) if n in dflt_origins else {_LOCAL_ORIGIN}
            connections.update(dflt_conn); conn_derived.update(dflt_der)
            _audit_expr(node.body)
            ret = _has_conn(node.body)
            _restore_names(saved)
            for n, prev_cl in saved_nc.items():
                named_closures.__setitem__(n, prev_cl) if prev_cl is not None else named_closures.pop(n, None)
            return ret

        def _audit_def_closure(cl: _LocalClosure) -> None:
            stmt = cl.node
            assert isinstance(stmt, _METHOD)
            iparams = _fn_params(stmt.args)
            child_sym = {k: set(v) for k, v in sym_origins.items() if k not in iparams}
            for p in iparams:
                child_sym[p] = set(cl.dflt_origins[p]) if p in cl.dflt_origins else {_LOCAL_ORIGIN}
            child_ret, child_sa, child_sd, child_oc, child_od, child_oo = self._audit_body(
                stmt, consts, dyn, masks, aliases - iparams,
                init_state=(
                    (connections - iparams) | cl.dflt_conn,
                    {k: v for k, v in instances.items() if k not in iparams},
                    {k: v for k, v in callables.items() if k not in iparams},
                    (conn_derived - iparams) | cl.dflt_der, set(self_conn_attrs), set(self_conn_derived),
                    child_sym, dict(dotted_local),
                ),
                init_assigned=set(assigned_cols),
            )
            self_conn_attrs.update(child_sa); self_conn_derived.update(child_sd)
            cl.outer_conn.update(child_oc); cl.outer_der.update(child_od)
            for k, v in child_oo.items():
                cl.outer_origins[k].update(v)
            cl.returns_conn = cl.returns_conn or child_ret
            _apply_outer_writes(child_oc, child_od, child_oo)
            if cl.name is not None and named_closures.get(cl.name) is cl and cl.returns_conn:
                conn_derived.add(cl.name); callables.pop(cl.name, None); _mark_outer_der(cl.name)

        def _converge_closures(called: _LocalClosure | None = None) -> None:
            nonlocal in_converge
            if in_converge or not local_closures:
                return
            in_converge = True
            try:
                for _ in range(len(local_closures) + 2):
                    changed = False
                    for cl in list(local_closures):
                        if cl.name in call_only and cl is not called and (called is not None or cl.last_sig):
                            continue
                        if (sig := _closure_sig(cl.free_vars)) == cl.last_sig:
                            continue
                        cl.last_sig, changed = sig, True
                        if isinstance(cl.node, ast.Lambda):
                            cl.returns_conn = cl.returns_conn or _audit_lambda_body(cl.node, cl.dflt_conn, cl.dflt_der, cl.dflt_origins)
                            if cl.name is not None and named_closures.get(cl.name) is cl and cl.returns_conn:
                                conn_derived.add(cl.name); callables.pop(cl.name, None); _mark_outer_der(cl.name)
                        else:
                            _audit_def_closure(cl)
                    if not changed:
                        break
            finally:
                in_converge = False

        def _audit_expr(root: ast.AST) -> None:
            def _walk(node: ast.AST, *, conditional: bool = False) -> None:
                if (frags := _dyn_str_frags(node)) is not None and _SQL_HINT_RE.search(frags):
                    self._dyn(getattr(node, "lineno", 1), "dynamic SQL string construction")
                if isinstance(node, ast.NamedExpr):
                    _walk(node.value, conditional=conditional)
                    if conditional:
                        snap = _snap(); _track_binding(node.target, node.value); _merge([snap, _snap()])
                    else:
                        _track_binding(node.target, node.value)
                    return
                if isinstance(node, ast.BoolOp):
                    for idx, val in enumerate(node.values):
                        _walk(val, conditional=conditional or idx > 0)
                    return
                if isinstance(node, ast.IfExp):
                    _walk(node.test, conditional=conditional)
                    if len(branches := _if_branches(node)) == 1:
                        _walk(branches[0], conditional=conditional)
                        return
                    snap = _snap(); _walk(node.body, conditional=conditional); s_body = _snap()
                    _restore(snap); _walk(node.orelse, conditional=conditional); s_else = _snap()
                    _merge([snap, s_body, s_else] if conditional else [s_body, s_else])
                    return
                if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                    saved = {
                        n: (n in connections, n in conn_derived, instances.get(n), callables.get(n), set(sym_origins[n]) if n in sym_origins else None)
                        for g in node.generators for n in _iter_assigned_names(g.target)
                    }
                    for idx, g in enumerate(node.generators):
                        _walk(g.iter, conditional=conditional or idx > 0)
                        elem_os = _eval_origins(g.iter, iter_elems=True)
                        _walk(g.target, conditional=True); _track_binding(g.target, g.iter, value_origins=elem_os)
                        for cond in g.ifs:
                            _walk(cond, conditional=True)
                    for sub in ((node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)):
                        _walk(sub, conditional=True)
                    _restore_names(saved)
                    return
                if isinstance(node, ast.Lambda):
                    for d in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                        _walk(d, conditional=conditional)
                    d_conn, d_der, d_orig = _default_arg_state(node.args)
                    free_v = _collect_scope_info([ast.Return(value=node.body)], _fn_params(node.args))[2]
                    if node in deferred_lambdas:
                        sig, ret = (), False
                    else:
                        sig, ret = _closure_sig(free_v), _audit_lambda_body(node, d_conn, d_der, d_orig)
                    if (existing := closure_by_node.get(id(node))) is None:
                        cl = _LocalClosure(node, None, free_v, d_conn, d_der, d_orig, sig, set(), set(), defaultdict(set), ret)
                        closure_by_node[id(node)] = cl; local_closures.append(cl)
                    else:
                        existing.last_sig, existing.returns_conn = sig, existing.returns_conn or ret
                    return
                if isinstance(node, ast.Subscript):
                    _walk(node.value, conditional=conditional); _walk(node.slice, conditional=conditional)
                    if isinstance(node.ctx, ast.Load):
                        if (mod_dicts := [o for o in _eval_origins(node.value) if o.kind == "module_dict"]) and _const_str(node.slice, static_consts) is None:
                            self._dyn(node.lineno, f"unresolved dynamic symbol lookup on {mod_dicts[0].ref or 'module'}.__dict__")
                        _audit_subscript_read(node)
                    return
                if isinstance(node, ast.Call):
                    _walk(node.func, conditional=conditional)
                    for a in (*node.args, *(k.value for k in node.keywords)):
                        _walk(a, conditional=conditional)
                    func = node.func
                    while isinstance(func, ast.NamedExpr):
                        func = func.value
                    if isinstance(func, ast.Name) and (called_cl := named_closures.get(func.id)) is not None:
                        _converge_closures(called_cl)
                        _apply_outer_writes(called_cl.outer_conn, called_cl.outer_der, called_cl.outer_origins)
                        if called_cl.returns_conn:
                            conn_derived.add(func.id); callables.pop(func.id, None)
                    if isinstance(func, ast.Attribute) and func.attr == "get" and isinstance(func.value, ast.Name) and func.value.id in aliases and node.args:
                        self._check_panel_col(key, node.lineno, assigned_cols) if (key := _const_str(node.args[0], consts)) is not None else self._dyn(node.lineno, f"dynamic column reference on {func.value.id}.get(...)")
                    callee_origins = _eval_origins(func)
                    handled, eff_name, b_attr, target = False, None, None, None

                    # Record every proven reader before any special dispatch can return.
                    readers = sorted({o.ref for o in callee_origins if o.kind == "imported" and o.path is None
                                      and o.ref not in _PANDAS_SQL_DISPATCH and _external_reader(o.ref)})
                    for reader in readers:
                        self._external_source(node.lineno, reader)
                    if len(readers) == len(callee_origins):
                        return

                    # 1. Reflection & dynamic module/dict lookup boundaries
                    if any(o.kind == "imported" and o.path is None and o.ref == "builtins.getattr" for o in callee_origins):
                        if len(node.args) >= 2 and _is_conn(node.args[0]):
                            handled = _const_str(node.args[1], static_consts) in _SAFE_CONN_ATTRS
                        elif len(node.args) >= 2:
                            sensitive = [
                                o for o in _eval_origins(node.args[0])
                                if o.kind in ("imported", "dynamic_module", "external_source") or (o.kind == "instance" and o.ref in _EXTERNAL_INSTANCE_TYPES)
                            ]
                            if sensitive and _const_str(node.args[1], static_consts) is None:
                                self._dyn(node.lineno, f"unresolved dynamic attribute access on {sensitive[0].ref or 'module'}"); return
                            handled = not (_call_has_conn(node) or _has_conn(func))
                    elif isinstance(func, ast.Attribute) and func.attr == "get" and any(o.kind == "module_dict" for o in _eval_origins(func.value)):
                        if not node.args or _const_str(node.args[0], static_consts) is None:
                            self._dyn(node.lineno, "unresolved dynamic symbol lookup on module __dict__")
                        return
                    elif any(o.kind == "imported" and o.path is None and o.ref in ("importlib.import_module", "builtins.__import__") for o in callee_origins):
                        pos_a, kw_a, unr = _resolve_call_args(node, static_consts)
                        arg0 = pos_a[0] if pos_a else kw_a.get("name")
                        if unr or arg0 is None or _const_str(arg0, static_consts) is None:
                            self._dyn(node.lineno, "unresolved data source from dynamic import")
                        handled = True
                    if any(o.kind == "dynamic_module" for o in callee_origins):
                        self._dyn(node.lineno, "unresolved data source from dynamic import")
                    if isinstance(func, ast.Attribute) and _is_conn(func.value):
                        eff_name = _CONNECTION_SQL.get(func.attr)
                        handled = eff_name is not None
                    elif isinstance(func, ast.Name) and func.id in callables:
                        b = callables[func.id]
                        if b.conn_attr is not None:
                            eff_name = _CONNECTION_SQL.get(b.conn_attr)
                            handled = eff_name is not None
                        else:
                            target, b_attr = b.target, b.method_attr
                    elif isinstance(func, ast.Name):
                        target = func.id
                    elif isinstance(func, ast.Attribute):
                        recv = func.value.func if isinstance(func.value, ast.Call) else func.value
                        if isinstance(recv, (ast.Name, ast.Attribute)):
                            key = ast.unparse(recv)
                            target = f"{instances.get(key, key)}.{func.attr}"

                    # 2. Flow-sensitive imported / external / local-module origins
                    if not handled:
                        ext_reported = False
                        for o in sorted(callee_origins, key=lambda x: (x.kind, x.ref, str(x.path or ""))):
                            if o.kind == "imported" and o.path is not None:
                                source, owner, method = self.modules.resolve_symbol(o.path, o.ref)
                                if owner and not method:
                                    method = next((m for m in owner.body if isinstance(m, _METHOD) and m.name == "__init__"), None)
                                if method:
                                    self.pending.append((source, owner, method)); handled = True
                                elif source is not None and source != self.path and not owner:
                                    self._dyn(node.lineno, f"unresolved local helper {target or o.ref}()"); handled = True
                            elif o.kind == "imported" and o.path is None:
                                external, origin, attr = o.ref, *o.ref.rpartition(".")[0::2]
                                api = _PANDAS_SQL_DISPATCH.get(external)
                                if api == "read_sql_table":
                                    self._unsupported_read_sql_table(node.lineno); return
                                if api:
                                    args, kw, _ = _resolve_call_args(node, consts)
                                    con = args[1] if len(args) > 1 else kw.get("con")
                                    if con is None or not _is_conn(con):
                                        self._external_source(node.lineno, f"pandas.{api}") if isinstance(con, ast.Constant) and isinstance(con.value, str) else self._dyn(node.lineno, f"unresolved data source for pandas.{api}")
                                        return
                                    eff_name, handled = api, True
                                elif external in readers:
                                    handled = True
                                elif attr == "query" and origin in {"pandas.DataFrame", "pandas.Series"}:
                                    handled = True
                                elif attr in _CONNECTION_SQL:
                                    self._dyn(node.lineno, f"unresolved data source for {target or external}()"); return
                                elif _call_has_conn(node):
                                    self._dyn(node.lineno, f"unresolved imported helper {target or external}()"); return
                            elif o.kind == "external_source":
                                ext_reported = True
                        if ext_reported and not handled:
                            return

                    # 3. Known DataFrame .query() and same-file local symbol resolution
                    if not handled and isinstance(func, ast.Attribute) and func.attr == "query":
                        recv_os = _eval_origins(func.value)
                        if recv_os and all(ro.kind == "dataframe" or (ro.kind == "instance" and ro.ref in ("pandas.DataFrame", "pandas.Series")) for ro in recv_os):
                            return

                    if target and not handled:
                        source, owner, method = self.modules.resolve_symbol(self.path, target)
                        if owner and not method:
                            method = next((m for m in owner.body if isinstance(m, _METHOD) and m.name == "__init__"), None)
                        if method:
                            self.pending.append((source, owner, method)); handled = True

                    if not handled:
                        if b_attr in _DATA_METHODS - _SQL_CALLS:
                            eff_name, handled = b_attr, True
                        elif isinstance(func, ast.Attribute) and func.attr in ((_DATA_METHODS - _SQL_CALLS) | {"__init__"}):
                            handled = True

                    if eff_name in _SQL_CALLS:
                        self.unresolved_sql.pop(node, None)
                    elif not handled and (b_attr in _CONNECTION_SQL or isinstance(func, ast.Attribute) and func.attr in _CONNECTION_SQL):
                        # A later closure pass can resolve a captured connection alias.
                        self.unresolved_sql[node] = self.source_path
                        return
                    if not handled and (_call_has_conn(node) or _has_conn(func)):
                        self._dyn(node.lineno, f"unresolved callable with connection access: {target or ast.unparse(func)}")
                        return
                    self._audit_call(node, consts, dyn, params, assigned_cols, passthrough, name_override=eff_name)
                    return
                for child in ast.iter_child_nodes(node):
                    _walk(child, conditional=conditional)

            _walk(root, conditional=False)

        def _audit_stmts(stmts: list[ast.stmt]) -> None:
            nonlocal returns_conn
            for stmt in stmts:
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    _apply_import(stmt)
                elif isinstance(stmt, ast.Delete):
                    for t in stmt.targets:
                        _audit_expr(t)
                        if isinstance(t, ast.Name):
                            connections.discard(t.id); conn_derived.discard(t.id)
                            instances.pop(t.id, None); callables.pop(t.id, None); named_closures.pop(t.id, None)
                            sym_origins[t.id] = {_UNBOUND_ORIGIN}
                elif isinstance(stmt, ast.Assign):
                    _audit_expr(stmt.value)
                    rhs_os = _eval_origins(stmt.value)
                    for t in stmt.targets:
                        _audit_expr(t)
                        _track_binding(t, stmt.value, value_origins=rhs_os)
                        _register_assigned(t)
                elif isinstance(stmt, ast.AnnAssign):
                    rhs_os = None
                    if stmt.value is not None:
                        _audit_expr(stmt.value)
                        rhs_os = _eval_origins(stmt.value)
                    _audit_expr(stmt.target)
                    if stmt.value is not None:
                        _track_binding(stmt.target, stmt.value, value_origins=rhs_os)
                        _register_assigned(stmt.target)
                elif isinstance(stmt, ast.AugAssign):
                    _audit_expr(stmt.value)
                    _audit_expr(stmt.target)
                    if isinstance(stmt.target, ast.Subscript):
                        _audit_subscript_read(stmt.target)
                    if _has_conn(stmt.value):
                        _taint_target(stmt.target)
                elif isinstance(stmt, ast.If):
                    _audit_expr(stmt.test)
                    _run_branches(_if_branches(stmt), isolate_assigned=True)
                elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    _audit_expr(stmt.test if isinstance(stmt, ast.While) else stmt.iter)
                    pre = _snap()
                    if not isinstance(stmt, ast.While):
                        elem_os = _eval_origins(stmt.iter, iter_elems=True)
                        _audit_expr(stmt.target)
                        _track_binding(stmt.target, stmt.iter, value_origins=elem_os)
                    _audit_stmts(stmt.body)
                    end = _snap()
                    _merge([pre, end])
                    _audit_stmts(stmt.orelse)
                    _merge([end, _snap()])
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _audit_expr(item.context_expr)
                        if item.optional_vars is not None:
                            _audit_expr(item.optional_vars)
                            _track_binding(item.optional_vars, item.context_expr)
                    _audit_stmts(stmt.body)
                elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
                    _walk_try(stmt, _audit_stmts, _snap, _merge, _run_branches)
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    _audit_expr(stmt.subject)
                    snap, subj_has_conn, subj_os = _snap(), _has_conn(stmt.subject), _eval_origins(stmt.subject)
                    states = [snap]
                    for c in stmt.cases:
                        _restore(snap)
                        if hasattr(ast, "MatchAs") and isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None and c.pattern.name is not None:
                            _track_binding(ast.Name(id=c.pattern.name, ctx=ast.Store()), stmt.subject, value_origins=subj_os)
                        else:
                            for mn in _iter_match_names(c.pattern):
                                connections.discard(mn); instances.pop(mn, None); callables.pop(mn, None); named_closures.pop(mn, None)
                                sym_origins[mn] = {_LOCAL_ORIGIN}
                                _set_conn_derived(mn, subj_has_conn)
                                if subj_has_conn:
                                    _mark_outer_der(mn)
                        if c.guard is not None:
                            _audit_expr(c.guard)
                        _audit_stmts(c.body)
                        states.append(_snap())
                    _merge(states)
                elif isinstance(stmt, _METHOD):
                    for expr in (*stmt.decorator_list, *stmt.args.defaults, *(d for d in stmt.args.kw_defaults if d is not None)):
                        _audit_expr(expr)
                    d_conn, d_der, d_orig = _default_arg_state(stmt.args)
                    free_v = _collect_scope_info(stmt.body, _fn_params(stmt.args))[2]
                    connections.discard(stmt.name); instances.pop(stmt.name, None); callables.pop(stmt.name, None); conn_derived.discard(stmt.name)
                    sym_origins[stmt.name] = {_LOCAL_ORIGIN}
                    cl = _LocalClosure(stmt, stmt.name, free_v, d_conn, d_der, d_orig, _closure_sig(free_v), set(), set(), defaultdict(set))
                    closure_by_node[id(stmt)] = cl; local_closures.append(cl); named_closures[stmt.name] = cl
                    if stmt.name in call_only and not stmt.decorator_list:
                        cl.last_sig = ()
                    else:
                        _audit_def_closure(cl)
                elif isinstance(stmt, ast.Return):
                    if stmt.value is not None:
                        _audit_expr(stmt.value)
                        returns_conn = returns_conn or _has_conn(stmt.value)
                else:
                    _audit_expr(stmt)

        _audit_stmts(fn.body)
        _converge_closures()
        return returns_conn, self_conn_attrs, self_conn_derived, outer_conn_writes, outer_der_writes, dict(outer_origin_writes)

    def audit_tree(self, tree: ast.Module, path: Path, root: Path) -> bool:
        self.modules = _LocalModules(tree, path, root)
        classes = {}
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef):
                for source, factor in self.modules.factor_classes(path, cls, set()):
                    classes[factor] = source
        if not classes:
            return False
        self.pending = [(path, None, fn) for fn in tree.body if isinstance(fn, _METHOD)]
        contexts = {}
        frequencies = {}

        def context(source, owner=None):
            module = self.modules.trees[source]
            if module not in contexts:
                contexts[module] = self._collect_bindings(module.body, {}, set())
            if owner and owner not in contexts:
                contexts[owner] = self._collect_bindings(owner.body, *contexts[module])
            return contexts[owner or module]

        for cls, source in classes.items():
            self.source_path = self.rel_path if source == path else source.relative_to(root).as_posix()
            self.class_has_out_freq, self.data_freq = False, "1d"
            self._audit_class_attrs(cls, context(source)[0])
            frequencies[cls] = self.class_has_out_freq, self.data_freq
            self.pending.extend((source, cls, fn) for fn in cls.body if isinstance(fn, _METHOD))
        # Audit executable module and class statements with the same binding rules as methods.
        for source, owner in [(path, None), *((src, cls) for cls, src in classes.items())]:
            scope = owner or self.modules.trees[source]
            body = [st for st in scope.body if not isinstance(st, (*_METHOD, ast.ClassDef))]
            if any(isinstance(n, ast.Call) for st in body for n in ast.walk(st)):
                block = ast.FunctionDef(
                    name="<scope>", body=body, decorator_list=[],
                    args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
                )
                self.pending.append((source, owner, block))
        seen = set()
        while self.pending:
            self.path, owner, fn = self.pending.pop()
            if fn in seen:
                continue
            seen.add(fn)
            self.source_path = self.rel_path if self.path == path else self.path.relative_to(root).as_posix()
            self.owner = owner
            self.class_has_out_freq, self.data_freq = frequencies.get(owner, (False, "1d"))
            panel = owner in classes and fn.name == "calculate_factor" and len(fn.args.args) >= 2
            previous = len(self.rebound_connections.get(owner, ()))
            self._audit_body(fn, *context(self.path, owner), {fn.args.args[1].arg} if panel else set())
            if owner and len(self.rebound_connections[owner]) > previous:
                # Revisit consumers regardless of definition order. Each pass revokes a new name.
                for method in owner.body:
                    if method in seen and method is not fn:
                        seen.remove(method)
                        self.pending.append((self.path, owner, method))
        for call, source_path in self.unresolved_sql.items():
            self.source_path = source_path
            self._dyn(call.lineno, "unresolved SQL data source")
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
