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

MANIFEST_SCHEMA_VERSION, ANALYZER_VERSION, _MAX_REASON_LEN = "factor_audit_manifest.v1", "1.0.0", 200
_CATEGORY_PRIORITY: tuple[str, ...] = ("dynamic_unresolved", "missing_data", "pool_dependency", "missing_impl")
_SQL_CALLS = frozenset({"execute", "sql", "read_sql", "read_sql_query", "read_sql_table"})
_POOL_CTORS = frozenset({"StockFilter", "UniverseFilter"})
_SQL_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_SQL_STR_RE = re.compile(r"'(?:''|[^'])*'")
_SQL_HINT_RE = re.compile(r"\b(?:SELECT|JOIN)\b.*\bFROM\b|\bFROM\b.*\b(?:SELECT|JOIN)\b", re.IGNORECASE | re.DOTALL)
_CTE_RE = re.compile(r"(?:\bWITH\s+(?:RECURSIVE\s+)?|,)\s*\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s+AS\s*\(", re.IGNORECASE)
_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+(?!\()(?:\"?([A-Za-z_][A-Za-z0-9_]*)\"?\.)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?", re.IGNORECASE)
_QUAL_COL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")
_SELECT_SLICE_RE = re.compile(r"\bSELECT\s+(.*?)\bFROM\b", re.IGNORECASE | re.DOTALL)
_SELECT_ALIAS_RE = re.compile(r"\bAS\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?", re.IGNORECASE)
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


def _str_seq(expr: ast.AST | None, consts: dict[str, Any]) -> list[str] | None:
    if isinstance(expr, ast.Name) and isinstance(consts.get(expr.id), list):
        return list(consts[expr.id])
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        vals = [_const_str(e, consts) for e in expr.elts]
        return [v for v in vals if v is not None] if all(v is not None for v in vals) else None
    return None


def _pit_tables(expr: ast.AST | None, consts: dict[str, Any]) -> list[tuple[str, list[str]]] | None:
    if isinstance(expr, ast.Name) and isinstance(consts.get(expr.id), list):
        return list(consts[expr.id])
    if not isinstance(expr, (ast.List, ast.Tuple)):
        return None
    pairs = [(_const_str(i.elts[0], consts), _str_seq(i.elts[1], consts)) for i in expr.elts if isinstance(i, (ast.List, ast.Tuple)) and len(i.elts) == 2]
    return [(t, f) for t, f in pairs if t is not None and f is not None] if len(pairs) == len(expr.elts) and all(t is not None and f is not None for t, f in pairs) else None


def _parse_static_sql(sql: str) -> tuple[list[str], dict[str, list[str]]]:
    cleaned = _SQL_STR_RE.sub("''", _SQL_COMMENT_RE.sub(" ", sql))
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
    if len(tables) == 1:
        sole, sel_aliases = tables[0], {a.lower() for a in _SELECT_ALIAS_RE.findall(cleaned)}
        for clause in _SELECT_SLICE_RE.findall(cleaned):
            for item in re.split(r",(?![^()]*\))", clause):
                expr = re.split(r"\bAS\b", item.strip(), maxsplit=1, flags=re.IGNORECASE)[0].strip()
                if expr and expr != "*" and not expr.endswith(".*") and "." not in expr:
                    cols[sole].extend(t for t in _IDENT_RE.findall(expr) if t.upper() not in _SQL_KW and t.lower() not in sel_aliases and t not in cols[sole])
        for tail in _CLAUSE_TAIL_RE.findall(cleaned):
            cols[sole].extend(t for t in _IDENT_RE.findall(_QUAL_COL_RE.sub(" ", tail)) if t.upper() not in _SQL_KW and t.lower() not in sel_aliases and t.lower() not in alias_map and t not in cols[sole])
    return tables, dict(cols)


class _FactorFileAuditor:
    """Collects static dependency violations for one parsed Python module."""

    def __init__(self, rel_path: str, capability: CapabilityManifest) -> None:
        self.rel_path, self.cap = rel_path, capability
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
        qt = qualify_table_name(table)
        if qt not in self.cap.tables or (require_aux and self.cap.aux_datasets and qt not in self.cap.aux_datasets):
            self.missing_tables.add(qt)
            self._add(line, "missing_data", f"missing table {qt}")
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

    def _collect_bindings(self, stmts: list[ast.stmt], base_c: dict[str, Any], base_d: set[str]) -> tuple[dict[str, Any], set[str]]:
        consts, dyn, seen, stack = dict(base_c), set(base_d), set(), list(reversed(stmts))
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
            if _dyn_str_frags(value) is not None:
                for n in targets:
                    dyn.add(n)
                    consts.pop(n, None)
                continue
            resolved: Any = _const_str(value, consts)
            if resolved is None:
                resolved = _str_seq(value, consts)
            if resolved is None:
                resolved = _pit_tables(value, consts)
            if resolved is not None:
                for n in targets:
                    if n in seen and consts.get(n) != resolved:
                        dyn.add(n)
                        consts.pop(n, None)
                    elif n not in dyn:
                        consts[n] = resolved
                    seen.add(n)
        return consts, dyn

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
        c_map, _ = self._collect_bindings(cls.body, consts, set())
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
                else:
                    self._check_freq(sv, line, is_output=(attr == "OUTPUT_FREQUENCY"))
            elif attr == "AUX_FEATURES":
                self._check_seq(val, c_map, line, "unresolved AUX_FEATURES", lambda f, ln: self._check_feature(f, ln, require_aux=True))
            elif attr == "PIT_FINANCIAL_TABLES":
                if (pit := _pit_tables(val, c_map)) is None:
                    self._dyn(line, "unresolved PIT_FINANCIAL_TABLES")
                else:
                    for tbl, fields in pit:
                        for fld in fields:
                            self._check_table(tbl, fld, line, require_aux=True)

    def _audit_call(self, call: ast.Call, consts: dict[str, Any], dyn: set[str], params: set[str]) -> None:
        name = call.func.id if isinstance(call.func, ast.Name) else (call.func.attr if isinstance(call.func, ast.Attribute) else None)
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        if name in _SQL_CALLS:
            arg = call.args[0] if call.args else kw.get("query") or kw.get("sql")
            if arg is not None and (sql := self._resolve_arg(arg, consts, dyn, params, call.lineno, f"dynamic SQL expression in {name}()")) is not None:
                tables, cols = _parse_static_sql(sql)
                for tbl in tables:
                    for col in (cols.get(tbl) or [None]) if tbl in self.cap.tables else [None]:
                        self._check_table(tbl, col, call.lineno)
        elif name in ("_fetch_raw_data", "_fetch_raw_data_duckdb"):
            idx = 1 if name == "_fetch_raw_data_duckdb" else 3
            tbl_e = kw.get("table_name") or (call.args[idx] if len(call.args) > idx else None)
            tbl = "factor_data" if tbl_e is None else self._resolve_arg(tbl_e, consts, dyn, params, call.lineno, f"dynamic table_name in {name}()")
            f_e = call.args[0] if call.args else kw.get("fields")
            if tbl is not None:
                if f_e is None:
                    self._check_table(tbl, None, call.lineno)
                else:
                    self._check_seq(f_e, consts, call.lineno, f"unresolved fields in {name}()", lambda fld, ln: self._check_table(tbl, fld, ln))
        elif name == "read_aux_features" and (fe := kw.get("features") or (call.args[1] if len(call.args) >= 2 else None)) is not None:
            self._check_seq(fe, consts, call.lineno, "unresolved features in read_aux_features()", lambda f, ln: self._check_feature(f, ln, require_aux=True))
        elif name == "read_pit_financial_events":
            tbl = _const_str(call.args[0] if call.args else kw.get("table"), consts)
            if tbl is None:
                self._dyn(call.lineno, "unresolved args in read_pit_financial_events()")
            else:
                self._check_seq(call.args[2] if len(call.args) >= 3 else kw.get("fields"), consts, call.lineno, "unresolved args in read_pit_financial_events()", lambda f, ln: self._check_table(tbl, f, ln, require_aux=True))
        elif name in _POOL_CTORS and (fe := call.args[0] if call.args else kw.get("field")) is not None:
            if (fld := self._resolve_arg(fe, consts, dyn, params, call.lineno, f"unresolved pool field in {name}()")) is not None:
                self._check_pool(fld, call.lineno)
        elif name in ("UniverseDefinition", "__init__", "resolve_period_pools"):
            if (se := kw.get("sort_by")) is not None and not (isinstance(se, ast.Constant) and se.value is None):
                if (fld := self._resolve_arg(se, consts, dyn, params, call.lineno, "unresolved sort_by in pool config", allow_param=True)) is not None:
                    self._check_pool(fld, call.lineno, for_sort=True)
            for item in (e for fkw in ("stock_filters", "filters") if isinstance(fe := kw.get(fkw), (ast.List, ast.Tuple)) for e in fe.elts if isinstance(e, ast.Dict)):
                for k, v in zip(item.keys, item.values):
                    if isinstance(k, ast.Constant) and k.value == "field" and (fld := self._resolve_arg(v, consts, dyn, params, item.lineno, "unresolved pool filter field")) is not None:
                        self._check_pool(fld, item.lineno)
            if name == "__init__":
                for k_name, is_out in (("data_frequency", False), ("output_frequency", True)):
                    if (fe := kw.get(k_name)) is not None and not (isinstance(fe, ast.Constant) and fe.value is None):
                        if (val := self._resolve_arg(fe, consts, dyn, params, call.lineno, f"unresolved {k_name} in __init__()", allow_param=True)) is not None:
                            self._check_freq(val, call.lineno, is_output=is_out)
                for tkw in ("fundamental_table", "price_table"):
                    if (te := kw.get(tkw)) is not None and (val := self._resolve_arg(te, consts, dyn, params, call.lineno, f"unresolved {tkw} in __init__()", allow_param=True)) is not None:
                        self._check_table(val, None, call.lineno)
        elif name == "build_native_daily_wide_panel" and (ce := call.args[2] if len(call.args) >= 3 else kw.get("columns")) is not None:
            self._check_seq(ce, consts, call.lineno, "unresolved columns in build_native_daily_wide_panel()", self._check_bar_or_feature)

    def _check_bar_or_feature(self, col: str, line: int) -> None:
        if "." in col:
            self._check_feature(col, line, require_aux=True)
        elif col not in self.cap.bar_columns:
            self.missing_fields["main.market_bars_1d"].add(col)
            self._add(line, "missing_data", f"missing bar column {col!r}")

    def _audit_body(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, base_c: dict[str, Any], base_d: set[str], data_aliases: set[str]) -> None:
        consts, params, pos = dict(base_c), {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}, [*fn.args.posonlyargs, *fn.args.args]
        for arg, dflt in (*zip(pos[len(pos) - len(fn.args.defaults) :], fn.args.defaults), *zip(fn.args.kwonlyargs, fn.args.kw_defaults)):
            if dflt is not None and (val := _const_str(dflt, consts)) is not None:
                consts[arg.arg] = val
        consts, dyn, aliases = *self._collect_bindings(fn.body, consts, base_d), set(data_aliases)
        for s in fn.body:
            if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) and isinstance(s.value.func.value, ast.Name) and s.value.func.value.id in aliases:
                aliases.update(t.id for t in s.targets if isinstance(t, ast.Name))
        for node in ast.walk(fn):
            if (frags := _dyn_str_frags(node)) is not None and _SQL_HINT_RE.search(frags):
                self._dyn(getattr(node, "lineno", 1), "dynamic SQL string construction")
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                if _dyn_str_frags(node.slice) is not None or (isinstance(node.slice, ast.Name) and node.slice.id in dyn):
                    self._dyn(node.lineno, f"dynamic column reference on {node.value.id}[...]")
                elif (key := _const_str(node.slice, consts)) is not None and "." in key:
                    self._check_feature(key, node.lineno, require_aux=True)
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and isinstance(node.func.value, ast.Name) and node.func.value.id in aliases and node.args and (key := _const_str(node.args[0], consts)) is not None and "." in key:
                    self._check_feature(key, node.lineno, require_aux=True)
                self._audit_call(node, consts, dyn, params)

    def audit_tree(self, tree: ast.Module) -> bool:
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and (any((isinstance(b, ast.Name) and b.id == "FactorBase") or (isinstance(b, ast.Attribute) and b.attr == "FactorBase") for b in n.bases) or any(isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == "calculate_factor" for m in n.body))]
        if not classes:
            return False
        mc, md = self._collect_bindings(tree.body, {}, set())
        for cls in classes:
            self._audit_class_attrs(cls, mc)
            cc, cd = self._collect_bindings(cls.body, mc, md)
            for item in cls.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._audit_body(item, cc, cd, {item.args.args[1].arg} if item.name == "calculate_factor" and len(item.args.args) >= 2 else set())
        for item in tree.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._audit_body(item, mc, md, set())
        return True

    def build_result(self, factor_id: str, module_name: str, source_sha256: str) -> dict[str, Any]:
        ev = sorted({(e.path, e.line, e.category, e.detail): e for e in self.evidence}.values(), key=lambda e: (e.path, e.line, e.category, e.detail))
        mt, mf = sorted(self.missing_tables), {t: sorted(cs) for t, cs in sorted(self.missing_fields.items())}
        base = {"factor_id": factor_id, "module_name": module_name, "relative_path": self.rel_path, "source_sha256": source_sha256, "capability_hash": self.cap.capability_hash}
        if not self.categories:
            return {**base, "verdict": "native", "reason": "", "missing_tables": [], "missing_fields": {}, "evidence": []}
        primary = next(c for c in _CATEGORY_PRIORITY if c in self.categories)
        df = {k: v for k, v in mf.items() if k != "universe"}
        bodies = {
            "dynamic_unresolved": "; ".join(dict.fromkeys(self.dyn_notes)) or "unresolved dynamic data dependency",
            "missing_data": "; ".join(([f"tables={','.join(mt)}"] if mt else []) + ([f"fields={','.join(f'{t}.{c}' for t, cs in df.items() for c in cs)}"] if df else [])) or "missing required dataset",
            "pool_dependency": "unsupported pool filter field(s): " + ",".join(sorted(self.pool_missing)),
            "missing_impl": "; ".join(dict.fromkeys(self.impl_notes)) or "unsupported native factor contract",
        }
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
    return (auditor.build_result(mod, mod, sha), None) if auditor.audit_tree(tree) else (None, "no_factor_class")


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
