"""Unified AST import plan, conflict validator, and inliner for JoinQuant cloud builds."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from targets.jq_cloud._build.ast_rewriter import (
    _collect_global_written_bindings,
    _collect_module_named_exprs,
    _iter_arg_outer_exprs,
    _walk_block_bindings,
    extract_target_names,
)
from targets.jq_cloud._build.py36_compat import legacy_typing_shim_binding
from utils.numba_compat import normalize_numba_imports

_NUMBA_MODULES = frozenset({"numba", "jq_adapter", "utils.jq_adapter", "utils.numba_compat"})
_IGNORED_META = frozenset({"__all__", "__doc__", "__author__", "__version__"})
_RESERVED_RUNTIME = (
    "FactorBase", "FactorContract", "JQFactorAdapter", "conditional_jit", "apply_pit_adjustment", "normalize_price_money",
    "initialize", "before_trading_start", "handle_data", "after_trading_end", "PIT_MODE",
    "CLOUD_API_MAPPING", "FACTOR_DEPENDENCIES", "FACTOR_REQUIREMENTS", "FACTOR_REQUIRED_WINDOWS", "FACTOR_RUNTIME_HINTS",
    "STRATEGY_BUNDLE_METADATA", "compute_factor_batch", "compute_bundle_factors", "compute_bundle_signal",
    "set_external_get_price", "set_external_get_valuation", "set_external_get_factor_values",
)
_RESERVED_BINDINGS: Dict[str, Tuple[str, str, str]] = {
    **{n: ("reserved", n, n) for n in _RESERVED_RUNTIME},
    **{n: ("runtime_numba", "numba", n) for n in ("IS_JOINQUANT", "prange")},
    **{k: ("import", v, "") for k, v in (("pd", "pandas"), ("np", "numpy"), ("math", "math"), ("sys", "sys"), ("types", "types"))},
    **{n: ("import_from", "datetime", n) for n in ("date", "datetime", "timedelta")},
}
_CF_NODES = tuple(c for c in (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.If, ast.While, ast.Try, getattr(ast, "TryStar", None), getattr(ast, "Match", None)) if c)
_COMPOUND_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, *_CF_NODES)
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_MATCH_BINDING = tuple(c for c in (getattr(ast, "MatchAs", None), getattr(ast, "MatchStar", None)) if c)
_MATCH_MAPPING = getattr(ast, "MatchMapping", None)
_BindingRecord = NamedTuple("_BindingRecord", [("local_name", str), ("origin", Tuple[str, str, str]), ("source_module", str), ("lineno", int), ("is_import", bool)])


@dataclass
class _ModuleUnit:
    source_label: str
    module_name: Optional[str] = None
    is_package: bool = False
    rel_path: Optional[Path] = None
    abs_key: Optional[str] = None
    tree: ast.Module = field(default_factory=lambda: ast.Module(body=[], type_ignores=[]))
    factor_module_imports: Dict[int, Set[Tuple[str, ...]]] = field(default_factory=dict)
    factor_symbol_aliases: Dict[int, List[Tuple[str, str, str]]] = field(default_factory=dict)


def _is_project_mod(mod: str) -> bool:
    return mod in {"factors", "utils"} or mod.startswith(("factors.", "utils."))

def _iter_dfs(node: ast.AST) -> Iterator[ast.AST]:
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _iter_dfs(child)

def _strip_main_guards(tree: ast.Module) -> ast.Module:
    def _is_main(t: ast.expr) -> bool:
        return isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq) and any(
            isinstance(a, ast.Name) and a.id == "__name__" and isinstance(b, ast.Constant) and b.value == "__main__"
            for a, b in ((t.left, t.comparators[0]), (t.comparators[0], t.left))
        )
    tree.body = [sub for s in tree.body for sub in (s.orelse if isinstance(s, ast.If) and _is_main(s.test) else (s,))]
    return tree

def _reject_wildcard_imports(tree: ast.Module, label: str) -> None:
    for node in _iter_dfs(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            raise ValueError(f"factor_dependency_wildcard_import_unsupported: {label}:{node.lineno}: from {'.' * node.level}{node.module or ''} import *")

def _resolve_relative_module(node: ast.ImportFrom, current_mod: Optional[str], is_pkg: bool, label: str) -> Optional[str]:
    if node.level == 0:
        return node.module or ""
    if current_mod is None:
        return None
    pkg_parts = current_mod.split(".") if is_pkg else current_mod.split(".")[:-1]
    if node.level - 1 > len(pkg_parts):
        raise ValueError(f"factor_dependency_invalid_relative_import: {label}:{node.lineno}: level {node.level} escapes {current_mod}")
    return ".".join([*pkg_parts[: len(pkg_parts) - (node.level - 1)], *(node.module.split(".") if node.module else [])])

def _iter_scope_nodes(stmts: List[ast.AST]) -> Iterator[ast.AST]:
    """Yield AST nodes within the current lexical scope without entering nested def/class/lambda."""
    stack: List[ast.AST] = list(reversed(stmts))
    while stack:
        cur = stack.pop()
        yield cur
        if not isinstance(cur, _SCOPE_NODES):
            stack.extend(reversed(list(ast.iter_child_nodes(cur))))


def _iter_immediate_exec_nodes(root: ast.AST) -> Iterator[ast.AST]:
    """Yield AST nodes evaluated immediately when *root* runs, including ClassDef bodies but skipping deferred def/lambda bodies."""
    stack: List[ast.AST] = [root]
    while stack:
        cur = stack.pop()
        yield cur
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if cur.returns is not None:
                stack.append(cur.returns)
            stack.extend(_iter_arg_outer_exprs(cur.args))
            stack.extend(reversed(cur.decorator_list))
        elif isinstance(cur, ast.Lambda):
            stack.extend(_iter_arg_outer_exprs(cur.args))
        else:
            stack.extend(reversed(list(ast.iter_child_nodes(cur))))

def _extract_scope_aliases(stmts: List[ast.AST], factor_mod_imports: Dict[int, Set[Tuple[str, ...]]]) -> Tuple[Set[str], Set[Tuple[str, ...]], Set[Tuple[str, ...]], Set[str]]:
    cls_aliases, contract_pfx, factor_pfx, alias_roots = set(), set(), set(), set()
    for node in _iter_scope_nodes(stmts):
        if id(node) in factor_mod_imports:
            factor_pfx.update(factor_mod_imports[id(node)])
            alias_roots.update(p[0] for p in factor_mod_imports[id(node)])
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module in {"utils.contracts", "utils"}:
                want, tail = ("factor_contract", ()) if node.module == "utils.contracts" else ("contracts", ("factor_contract",))
                for a in node.names:
                    if a.name == want:
                        contract_pfx.add((a.asname or a.name,) + tail)
                        alias_roots.add(a.asname or a.name)
            elif node.module == "utils.contracts.factor_contract":
                for a in node.names:
                    if a.name == "FactorContract" and a.asname and a.asname != "FactorContract":
                        cls_aliases.add(a.asname)
                        alias_roots.add(a.asname)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name in {"utils.contracts.factor_contract", "utils.contracts"}:
                    tail = () if a.name.endswith("factor_contract") else ("factor_contract",)
                    pfx = ((a.asname,) + tail) if a.asname else ("utils", "contracts", "factor_contract")
                    contract_pfx.add(pfx)
                    alias_roots.add(pfx[0])
    return cls_aliases, contract_pfx, factor_pfx, alias_roots

def _retained_import_names(node: ast.Import | ast.ImportFrom, factor_sym_aliases: Optional[Dict[int, List[Tuple[str, str, str]]]]) -> Set[str]:
    if isinstance(node, ast.Import):
        return {a.asname or a.name.split(".")[0] for a in node.names if a.name == "numba" or not _is_project_mod(a.name)}
    if factor_sym_aliases and id(node) in factor_sym_aliases:
        return {loc for loc, _, _ in factor_sym_aliases[id(node)]}
    if node.level == 0 and (node.module in _NUMBA_MODULES or not _is_project_mod(node.module or "")):
        return {a.asname or a.name for a in node.names if a.name != "*"}
    return set()

def _scope_bindings(
    stmts: List[ast.AST],
    exclude_alias_roots: Set[str] = frozenset(),
    *,
    retained_imports_only: bool = False,
    factor_sym_aliases: Optional[Dict[int, List[Tuple[str, str, str]]]] = None,
) -> Tuple[Set[str], Set[str]]:
    bound, globals_ = set(), set()
    for cur in _iter_scope_nodes(stmts):
        if isinstance(cur, ast.Global):
            globals_.update(cur.names)
        elif isinstance(cur, ast.Nonlocal):
            bound.update(cur.names)
        elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(cur.name)
        elif isinstance(cur, (ast.Assign, ast.Delete)):
            for t in cur.targets:
                bound.update(extract_target_names(t, include_dunder=True))
        elif isinstance(cur, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor)):
            bound.update(extract_target_names(cur.target, include_dunder=True))
        elif isinstance(cur, (ast.With, ast.AsyncWith)):
            for it in cur.items:
                if it.optional_vars is not None:
                    bound.update(extract_target_names(it.optional_vars, include_dunder=True))
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            bound.add(cur.name)
        elif isinstance(cur, (ast.Import, ast.ImportFrom)):
            names = (
                _retained_import_names(cur, factor_sym_aliases)
                if retained_imports_only
                else {a.asname or (a.name.split(".")[0] if isinstance(cur, ast.Import) else a.name) for a in cur.names if a.name != "*"}
            )
            bound.update(names - exclude_alias_roots)
        elif _MATCH_BINDING and isinstance(cur, _MATCH_BINDING) and cur.name:
            bound.add(cur.name)
        elif _MATCH_MAPPING and isinstance(cur, _MATCH_MAPPING) and cur.rest:
            bound.add(cur.rest)
    return bound, globals_


def _collect_used_names(trees: List[ast.Module]) -> Set[str]:
    names: Set[str] = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
    return names


@dataclass
class _AliasState:
    shadowed: Set[str] = field(default_factory=set)
    c_cls: Set[str] = field(default_factory=set)
    c_pfx: Set[Tuple[str, ...]] = field(default_factory=set)
    f_pfx: Set[Tuple[str, ...]] = field(default_factory=set)
    ambiguous: Set[str] = field(default_factory=set)

    def copy(self) -> "_AliasState":
        return _AliasState(set(self.shadowed), set(self.c_cls), set(self.c_pfx), set(self.f_pfx), set(self.ambiguous))

    def assign_from(self, other: "_AliasState") -> None:
        self.shadowed, self.c_cls, self.c_pfx, self.f_pfx, self.ambiguous = (
            set(other.shadowed), set(other.c_cls), set(other.c_pfx), set(other.f_pfx), set(other.ambiguous)
        )

    def _clear(self, roots: Set[str]) -> None:
        self.c_cls -= roots; self.ambiguous -= roots
        self.c_pfx = {p for p in self.c_pfx if p[0] not in roots}
        self.f_pfx = {p for p in self.f_pfx if p[0] not in roots}

    def bind_normal(self, names: Set[str]) -> None:
        if names:
            self._clear(names); self.shadowed.update(names)

    def bind_aliases(self, c_cls: Set[str], c_pfx: Set[Tuple[str, ...]], f_pfx: Set[Tuple[str, ...]], roots: Set[str]) -> None:
        if roots:
            self._clear({r for r in roots if not any(len(p) > 1 and p[0] == r for p in (c_pfx | f_pfx))})
            self.shadowed -= roots; self.ambiguous -= roots
            self.c_cls.update(c_cls); self.c_pfx.update(c_pfx); self.f_pfx.update(f_pfx)

    def mark_ambiguous(self, roots: Set[str]) -> None:
        if roots:
            self._clear(roots); self.shadowed -= roots; self.ambiguous.update(roots)

    def alias_roots(self) -> Set[str]:
        return self.c_cls | self.ambiguous | {p[0] for p in self.c_pfx} | {p[0] for p in self.f_pfx}


def _join_alias_states(states: List[_AliasState]) -> _AliasState:
    if len(states) == 1:
        return states[0].copy()
    out = _AliasState(shadowed=set().union(*(s.shadowed for s in states)))
    for root in set().union(*(s.alias_roots() for s in states)):
        sigs = [
            None if root in s.ambiguous else (
                root in s.shadowed, root in s.c_cls,
                frozenset(p for p in s.c_pfx if p[0] == root), frozenset(p for p in s.f_pfx if p[0] == root),
            )
            for s in states
        ]
        if sigs[0] is not None and all(sig == sigs[0] for sig in sigs[1:]):
            if not sigs[0][0]: out.shadowed.discard(root)
            if sigs[0][1]: out.c_cls.add(root)
            out.c_pfx.update(sigs[0][2]); out.f_pfx.update(sigs[0][3])
        else:
            out.shadowed.discard(root); out.ambiguous.add(root)
    return out


def _suite_terminates(stmts: List[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Break, ast.Continue))


def _rewrite_aliases_in_tree(
    tree: ast.Module,
    factor_mod_imports: Dict[int, Set[Tuple[str, ...]]],
    label: str,
    used_names: Set[str],
    factor_sym_aliases: Optional[Dict[int, List[Tuple[str, str, str]]]] = None,
) -> ast.Module:
    """Scope- and flow-aware rewrite of stripped FactorContract and factor-module aliases with hygienic refs."""
    hygienic_refs: Dict[str, str] = {}
    try_types = tuple(c for c in (ast.Try, getattr(ast, "TryStar", None)) if c)

    def _ref(target: str, node: ast.AST, shadowed: frozenset[str]) -> ast.Name:
        if target not in shadowed:
            return ast.copy_location(ast.Name(id=target, ctx=ast.Load()), node)
        if target not in hygienic_refs:
            cand, idx = f"_ak_ref_{target}", 1
            while cand in used_names:
                cand, idx = f"_ak_ref_{target}_{idx}", idx + 1
            used_names.add(cand)
            hygienic_refs[target] = cand
        return ast.copy_location(ast.Name(id=hygienic_refs[target], ctx=ast.Load()), node)

    def _dirty_roots(stmts: List[ast.stmt], state: _AliasState, extra_bound: Set[str] = frozenset()) -> Set[str]:
        s_cls, s_cpfx, s_fpfx, s_roots = _extract_scope_aliases(stmts, factor_mod_imports)
        s_bound = _scope_bindings(stmts, exclude_alias_roots=s_roots, retained_imports_only=True, factor_sym_aliases=factor_sym_aliases)[0] | extra_bound
        return (s_bound & state.alias_roots()) | {
            r for r in s_roots if r in state.ambiguous or r in state.shadowed
            or (r in s_cls) != (r in state.c_cls)
            or {p for p in s_cpfx if p[0] == r} != {p for p in state.c_pfx if p[0] == r}
            or {p for p in s_fpfx if p[0] == r} != {p for p in state.f_pfx if p[0] == r}
        }

    def _rw_suite(
        stmts: List[ast.stmt], state: _AliasState, non_class_state: _AliasState, cap_shadowed: frozenset[str],
        *, in_class: bool, rewrite: bool = True,
    ) -> List[ast.stmt]:
        out: List[ast.stmt] = []
        for stmt in stmts:
            nc = non_class_state if in_class else state
            if isinstance(stmt, ast.If):
                if rewrite: stmt.test = _rw(stmt.test, state, nc, cap_shadowed)
                const = stmt.test.value if isinstance(stmt.test, ast.Constant) and isinstance(stmt.test.value, bool) else None
                b_st, e_st = state.copy(), state.copy()
                b_body = _rw_suite(stmt.body, b_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                e_body = _rw_suite(stmt.orelse, e_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                if rewrite: stmt.body, stmt.orelse = b_body, e_body
                if const is not None:
                    state.assign_from(b_st if const else e_st)
                elif live := [st for blk, st in ((stmt.body, b_st), (stmt.orelse, e_st)) if not _suite_terminates(blk)]:
                    state.assign_from(_join_alias_states(live))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if rewrite: item.context_expr = _rw(item.context_expr, state, nc, cap_shadowed)
                    if item.optional_vars is not None:
                        if rewrite: item.optional_vars = _rw(item.optional_vars, state, nc, cap_shadowed)
                        state.bind_normal(set(extract_target_names(item.optional_vars, include_dunder=True)))
                w_body = _rw_suite(stmt.body, state, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                if rewrite: stmt.body = w_body
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                tgt = set(extract_target_names(stmt.target, include_dunder=True)) if isinstance(stmt, (ast.For, ast.AsyncFor)) else set()
                if rewrite and isinstance(stmt, (ast.For, ast.AsyncFor)):
                    stmt.iter = _rw(stmt.iter, state, nc, cap_shadowed)
                loop_st = state.copy(); loop_st.mark_ambiguous(_dirty_roots(stmt.body, state, tgt))
                lnc = non_class_state if in_class else loop_st
                if isinstance(stmt, ast.While):
                    if rewrite: stmt.test = _rw(stmt.test, loop_st, lnc, cap_shadowed)
                else:
                    if rewrite: stmt.target = _rw(stmt.target, loop_st, lnc, cap_shadowed)
                    loop_st.bind_normal(tgt)
                l_body = _rw_suite(stmt.body, loop_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                if rewrite: stmt.body = l_body
                after = _join_alias_states([state, loop_st])
                if stmt.orelse:
                    e_st = after.copy()
                    l_else = _rw_suite(stmt.orelse, e_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                    if rewrite: stmt.orelse = l_else
                    after = _join_alias_states([after, e_st])
                state.assign_from(after)
            elif isinstance(stmt, try_types):
                h_base = state.copy(); h_base.mark_ambiguous(_dirty_roots(stmt.body, state))
                b_st = state.copy()
                t_body = _rw_suite(stmt.body, b_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                if rewrite: stmt.body = t_body
                e_st = b_st.copy()
                t_else = _rw_suite(stmt.orelse, e_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                if rewrite: stmt.orelse = t_else
                live = [] if (_suite_terminates(stmt.body) or _suite_terminates(stmt.orelse)) else [e_st]
                for h in stmt.handlers:
                    if rewrite and h.type is not None:
                        h.type = _rw(h.type, h_base, non_class_state if in_class else h_base, cap_shadowed)
                    h_st = h_base.copy()
                    if h.name: h_st.bind_normal({h.name})
                    h_body = _rw_suite(h.body, h_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                    if rewrite: h.body = h_body
                    if not _suite_terminates(h.body): live.append(h_st)
                post = _join_alias_states(live) if live else h_base
                if stmt.finalbody:
                    if rewrite:
                        try_stmts = [*stmt.body, *stmt.orelse, *(s for h in stmt.handlers for s in h.body)]
                        h_names = {h.name for h in stmt.handlers if h.name}
                        f_base = state.copy(); f_base.mark_ambiguous(_dirty_roots(try_stmts, state, h_names))
                        f_state = _join_alias_states([*live, f_base]) if live else f_base
                        stmt.finalbody = _rw_suite(stmt.finalbody, f_state, non_class_state, cap_shadowed, in_class=in_class, rewrite=True)
                    _rw_suite(stmt.finalbody, post, non_class_state, cap_shadowed, in_class=in_class, rewrite=False)
                state.assign_from(post)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                if rewrite: stmt.subject = _rw(stmt.subject, state, nc, cap_shadowed)
                live, irrefutable = [], False
                for case in stmt.cases:
                    c_st = state.copy()
                    c_st.bind_normal({nm for p in ast.walk(case.pattern) if (nm := (p.name if _MATCH_BINDING and isinstance(p, _MATCH_BINDING) else (p.rest if _MATCH_MAPPING and isinstance(p, _MATCH_MAPPING) else None)))})
                    if rewrite and case.guard is not None:
                        case.guard = _rw(case.guard, c_st, non_class_state if in_class else c_st, cap_shadowed)
                    c_body = _rw_suite(case.body, c_st, non_class_state, cap_shadowed, in_class=in_class, rewrite=rewrite)
                    if rewrite: case.body = c_body
                    if not _suite_terminates(case.body): live.append(c_st)
                    irrefutable |= case.guard is None and isinstance(case.pattern, getattr(ast, "MatchAs", ())) and case.pattern.pattern is None
                if not irrefutable: live.append(state.copy())
                if live: state.assign_from(_join_alias_states(live))
            else:
                if rewrite: stmt = _rw(stmt, state, nc, cap_shadowed)
                s_cls, s_cpfx, s_fpfx, s_roots = _extract_scope_aliases([stmt], factor_mod_imports)
                state.bind_aliases(s_cls, s_cpfx, s_fpfx, s_roots)
                state.bind_normal(_scope_bindings([stmt], exclude_alias_roots=s_roots, retained_imports_only=True, factor_sym_aliases=factor_sym_aliases)[0])
            out.append(stmt)
        return out

    def _rw(node: ast.AST, state: _AliasState, non_class_state: _AliasState, cap_shadowed: frozenset[str]):
        ref_shadowed = cap_shadowed | state.shadowed
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                if node.id in state.ambiguous:
                    raise ValueError(f"factor_dependency_module_ref_unsupported: {label}:{node.lineno}: {node.id}")
                if node.id not in state.shadowed:
                    if node.id in state.c_cls:
                        return _ref("FactorContract", node, ref_shadowed)
                    if (node.id,) in state.f_pfx:
                        raise ValueError(f"factor_dependency_module_ref_unsupported: {label}:{node.lineno}: {node.id}")
            return node
        if isinstance(node, ast.Attribute):
            parts, cur = [], node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            chain = tuple(reversed((*parts, cur.id))) if isinstance(cur, ast.Name) else None
            if chain:
                if chain[0] in state.ambiguous:
                    raise ValueError(f"factor_dependency_module_ref_unsupported: {label}:{node.lineno}: {'.'.join(chain)}")
                if chain[0] not in state.shadowed:
                    if chain[-1] == "FactorContract" and chain[:-1] in state.c_pfx and isinstance(node.ctx, ast.Load):
                        return _ref("FactorContract", node, ref_shadowed)
                    if chain[:-1] in state.f_pfx and isinstance(node.ctx, ast.Load):
                        return _ref(chain[-1], node, ref_shadowed)
                    if chain[:-1] in state.f_pfx or chain in state.f_pfx:
                        raise ValueError(f"factor_dependency_module_ref_unsupported: {label}:{node.lineno}: {'.'.join(chain)}")
        if isinstance(node, ast.Module):
            direct_imports = [s for s in node.body if isinstance(s, (ast.Import, ast.ImportFrom))]
            m_cls, m_cpfx, m_fpfx, _ = _extract_scope_aliases(direct_imports, factor_mod_imports)
            mod_state = _AliasState(c_cls=set(m_cls), c_pfx=set(m_cpfx), f_pfx=set(m_fpfx))
            node.body = _rw_suite(node.body, mod_state, mod_state, frozenset(), in_class=False)
            return node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            all_args = [*getattr(node.args, "posonlyargs", ()), *node.args.args, *node.args.kwonlyargs, *([node.args.vararg] if node.args.vararg else ()), *([node.args.kwarg] if node.args.kwarg else ())]
            for a in all_args:
                if a.annotation is not None:
                    a.annotation = _rw(a.annotation, state, non_class_state, cap_shadowed)
            node.args.defaults = [_rw(d, state, non_class_state, cap_shadowed) for d in node.args.defaults]
            node.args.kw_defaults = [_rw(d, state, non_class_state, cap_shadowed) if d is not None else None for d in node.args.kw_defaults]
            params = {a.arg for a in all_args}
            if isinstance(node, ast.Lambda):
                lam_state = non_class_state.copy()
                lam_state.bind_normal(params)
                node.body = _rw(node.body, lam_state, lam_state, cap_shadowed | params)
            else:
                node.decorator_list = [_rw(d, state, non_class_state, cap_shadowed) for d in node.decorator_list]
                node.returns = _rw(node.returns, state, non_class_state, cap_shadowed) if node.returns is not None else None
                bound, globals_ = _scope_bindings(node.body)
                local_vars = (bound | params) - globals_
                fn_state = non_class_state.copy()
                fn_state.bind_normal(local_vars)
                fn_cap = (cap_shadowed - globals_) | local_vars
                node.body = _rw_suite(node.body, fn_state, fn_state, fn_cap, in_class=False)
            return node
        if isinstance(node, ast.ClassDef):
            node.decorator_list = [_rw(d, state, non_class_state, cap_shadowed) for d in node.decorator_list]
            node.bases = [_rw(b, state, non_class_state, cap_shadowed) for b in node.bases]
            for kw in node.keywords:
                kw.value = _rw(kw.value, state, non_class_state, cap_shadowed)
            cls_state = state.copy()
            node.body = _rw_suite(node.body, cls_state, non_class_state, cap_shadowed, in_class=True)
            return node
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and node.generators:
            node.generators[0].iter = _rw(node.generators[0].iter, state, non_class_state, cap_shadowed)
            comp_locals = {n for g in node.generators for n in extract_target_names(g.target, include_dunder=True)}
            comp_state = non_class_state.copy()
            comp_state.bind_normal(comp_locals)
            comp_cap = cap_shadowed | comp_locals
            for i, g in enumerate(node.generators):
                g.target = _rw(g.target, comp_state, comp_state, comp_cap)
                g.ifs = [_rw(c, comp_state, comp_state, comp_cap) for c in g.ifs]
                if i > 0:
                    g.iter = _rw(g.iter, comp_state, comp_state, comp_cap)
            if isinstance(node, ast.DictComp):
                node.key = _rw(node.key, comp_state, comp_state, comp_cap)
                node.value = _rw(node.value, comp_state, comp_state, comp_cap)
            else:
                node.elt = _rw(node.elt, comp_state, comp_state, comp_cap)
            return node
        if factor_sym_aliases and id(node) in factor_sym_aliases:
            if ref_shadowed:
                factor_sym_aliases[id(node)] = [
                    (loc, _ref(real, node, ref_shadowed).id, mod) for loc, real, mod in factor_sym_aliases[id(node)]
                ]
            return node
        for fname, val in ast.iter_fields(node):
            if isinstance(val, list):
                setattr(node, fname, [_rw(x, state, non_class_state, cap_shadowed) if isinstance(x, ast.AST) else x for x in val])
            elif isinstance(val, ast.AST):
                setattr(node, fname, _rw(val, state, non_class_state, cap_shadowed))
        return node

    empty = _AliasState()
    _rw(tree, empty, empty, frozenset())
    if hygienic_refs:
        insert_at = 0
        while insert_at < len(tree.body) and (
            (isinstance(tree.body[insert_at], ast.ImportFrom) and tree.body[insert_at].module == "__future__")
            or (insert_at == 0 and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str))
        ):
            insert_at += 1
        ref_stmts = [ast.Assign(targets=[ast.Name(id=hyg, ctx=ast.Store())], value=ast.Name(id=tgt, ctx=ast.Load())) for tgt, hyg in hygienic_refs.items()]
        tree.body[insert_at:insert_at] = ref_stmts
    ast.fix_missing_locations(tree)
    return tree


def _normalize_factor_contract_imports(
    tree: ast.Module,
    *,
    factor_module_imports: Optional[Dict[int, Set[Tuple[str, ...]]]] = None,
    factor_symbol_aliases: Optional[Dict[int, List[Tuple[str, str, str]]]] = None,
    source_label: str = "<module>",
    used_names: Optional[Set[str]] = None,
) -> ast.Module:
    """Scope-aware rewrite of stripped FactorContract and inlined factor-module aliases."""
    f_imports = factor_module_imports or {}
    has_contract = any(
        (isinstance(n, ast.ImportFrom) and n.level == 0 and n.module in {"utils", "utils.contracts", "utils.contracts.factor_contract"})
        or (isinstance(n, ast.Import) and any(a.name in {"utils.contracts", "utils.contracts.factor_contract"} for a in n.names))
        for n in ast.walk(tree)
    )
    if not (has_contract or f_imports or factor_symbol_aliases):
        return tree
    names = used_names if used_names is not None else _collect_used_names([tree])
    return _rewrite_aliases_in_tree(tree, f_imports, source_label, names, factor_symbol_aliases)


def _collect_dependencies(unit: _ModuleUnit, repo_root: Path, *, included_paths: Set[str], allowed_paths: Optional[Set[str]], visiting: Set[str], collected: Dict[str, _ModuleUnit], ordered: List[_ModuleUnit]) -> None:
    def _locate(mod: str) -> Optional[Tuple[Path, Path, bool]]:
        parts = mod.split(".")
        return next(((r, repo_root / r, p) for r, p in ((Path(*parts).with_suffix(".py"), False), (Path(*parts, "__init__.py"), True)) if (repo_root / r).is_file()), None)

    def _enqueue(dep_mod: str, rel: Path, abs_path: Path, is_pkg: bool) -> None:
        key = str(abs_path.resolve())
        if allowed_paths is not None and key not in allowed_paths:
            raise ValueError(f"factor_dependency_not_explicit: {dep_mod}")
        if key in visiting:
            raise ValueError(f"factor_dependency_cycle: {rel.as_posix()}")
        if key in included_paths or key in collected:
            return
        visiting.add(key)
        try:
            dep_tree = _strip_main_guards(ast.parse(abs_path.read_text(encoding="utf-8")))
            _reject_wildcard_imports(dep_tree, rel.as_posix())
            dep_unit = _ModuleUnit(rel.as_posix(), dep_mod, is_pkg, rel, key, dep_tree)
            _collect_dependencies(dep_unit, repo_root, included_paths=included_paths, allowed_paths=allowed_paths, visiting=visiting, collected=collected, ordered=ordered)
            collected[key] = dep_unit
            ordered.append(dep_unit)
        except (OSError, SyntaxError, ValueError) as exc:
            if str(exc).startswith(("factor_dependency_wildcard_import_unsupported:", "factor_dependency_binding_conflict:", "factor_dependency_cycle:")):
                raise
            raise ValueError(f"factor_dependency_inline_failed: {rel}: {exc}") from exc
        finally:
            visiting.discard(key)

    def _walk_collect(node: ast.AST, in_nested: bool) -> None:
        if isinstance(node, ast.Import):
            for a in (a for a in node.names if a.name == "factors" or a.name.startswith("factors.")):
                if not (loc := _locate(a.name)):
                    raise FileNotFoundError(f"factor_dependency_missing: {repo_root / Path(*a.name.split('.')).with_suffix('.py')}")
                _enqueue(a.name, *loc)
                unit.factor_module_imports.setdefault(id(node), set()).add((a.asname,) if a.asname else tuple(a.name.split(".")))
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_relative_module(node, unit.module_name, unit.is_package, unit.source_label)
            if not resolved or not (resolved == "factors" or resolved.startswith("factors.")):
                return
            direct_rel, pkg_rel = Path(*resolved.split(".")).with_suffix(".py"), Path(*resolved.split("."), "__init__.py")
            if (repo_root / direct_rel).is_file():
                _enqueue(resolved, direct_rel, repo_root / direct_rel, False)
                if aliases := [(a.asname or a.name, a.name, resolved) for a in node.names if in_nested or (a.asname and a.asname != a.name)]:
                    unit.factor_symbol_aliases[id(node)] = aliases
            else:
                pkg_aliases, need_pkg = [], False
                for a in node.names:
                    if sub_loc := _locate(f"{resolved}.{a.name}"):
                        _enqueue(f"{resolved}.{a.name}", *sub_loc)
                        unit.factor_module_imports.setdefault(id(node), set()).add((a.asname or a.name,))
                    elif (repo_root / pkg_rel).is_file():
                        need_pkg = True
                        if in_nested or (a.asname and a.asname != a.name):
                            pkg_aliases.append((a.asname or a.name, a.name, resolved))
                    else:
                        raise FileNotFoundError(f"factor_dependency_missing: {repo_root / direct_rel}")
                if need_pkg:
                    _enqueue(resolved, pkg_rel, repo_root / pkg_rel, True)
                    if pkg_aliases:
                        unit.factor_symbol_aliases[id(node)] = pkg_aliases
            return
        child_nested = in_nested or isinstance(node, _SCOPE_NODES)
        for child in ast.iter_child_nodes(node):
            _walk_collect(child, child_nested)

    _walk_collect(unit.tree, False)


def _iter_import_records(node: ast.Import | ast.ImportFrom, unit: _ModuleUnit) -> Iterator[_BindingRecord]:
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.name == "numba":
                yield _BindingRecord(a.asname or "numba", ("runtime_numba", "numba", "numba"), unit.source_label, node.lineno, True)
            elif not _is_project_mod(a.name):
                local = a.asname or a.name.split(".")[0]
                yield _BindingRecord(local, ("import", a.name if a.asname else local, ""), unit.source_label, node.lineno, True)
    elif node.level == 0 and node.module in _NUMBA_MODULES:
        yield from (_BindingRecord(a.asname or a.name, ("runtime_numba", "numba", a.name), unit.source_label, node.lineno, True) for a in node.names)
    elif id(node) in unit.factor_symbol_aliases:
        yield from (_BindingRecord(loc, ("factors_alias", mod, real), unit.source_label, node.lineno, True) for loc, real, mod in unit.factor_symbol_aliases[id(node)] if loc != real)
    elif node.level == 0 and not _is_project_mod(node.module or ""):
        yield from (_BindingRecord(a.asname or a.name, ("import_from", node.module or "", a.name), unit.source_label, node.lineno, True) for a in node.names if a.name != "*")


def _extract_module_bindings(unit: _ModuleUnit) -> Dict[str, _BindingRecord]:
    top_imports, top_defs, assigns = {}, {}, {}
    cf_imports: Dict[str, List[_BindingRecord]] = {}

    def _rec(name: str, line: int, *, named_def: bool = False) -> None:
        if name not in _IGNORED_META:
            (top_defs if named_def else assigns).setdefault(name, _BindingRecord(name, ("definition", unit.source_label, name), unit.source_label, line, False))

    def _register_import_record(rec: _BindingRecord, *, in_cf: bool) -> None:
        if (res := _RESERVED_BINDINGS.get(rec.local_name)) is not None and rec.origin != res:
            raise ValueError(f"factor_dependency_binding_conflict: {rec.local_name} ({rec.source_module}:{rec.lineno} vs <bundle_reserved>:0)")
        if in_cf:
            cf_imports.setdefault(rec.local_name, []).append(rec)
        elif (prev := top_imports.get(rec.local_name)) is not None and prev.origin != rec.origin:
            raise ValueError(f"factor_dependency_binding_conflict: {rec.local_name} ({prev.source_module}:{prev.lineno} vs {rec.source_module}:{rec.lineno})")
        else:
            top_imports.setdefault(rec.local_name, rec)

    def _record_import(node: ast.Import | ast.ImportFrom, *, in_cf: bool, only_names: Optional[Set[str]] = None) -> None:
        for rec in _iter_import_records(node, unit):
            if only_names is not None and rec.local_name not in only_names:
                continue
            _register_import_record(rec, in_cf=in_cf)

    def _walk_nested_global_imports(scope_node: ast.AST) -> None:
        stack = [scope_node]
        while stack:
            cur_scope = stack.pop()
            declared: Set[str] = set()
            scope_imports: List[ast.Import | ast.ImportFrom] = []
            for item in _iter_scope_nodes(getattr(cur_scope, "body", [])):
                if isinstance(item, ast.Global):
                    declared.update(item.names)
                elif isinstance(item, (ast.Import, ast.ImportFrom)):
                    scope_imports.append(item)
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    stack.append(item)
            if declared:
                for imp in scope_imports:
                    _record_import(imp, in_cf=True, only_names=declared)

    def _walk(stmts: List[ast.stmt], *, in_cf: bool) -> None:
        for node in stmts:
            line = getattr(node, "lineno", 1)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                _record_import(node, in_cf=in_cf)
            elif not in_cf and (shim := legacy_typing_shim_binding(node)) is not None:
                _register_import_record(_BindingRecord(shim[0], ("import_from", "typing", shim[1]), unit.source_label, line, True), in_cf=False)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _rec(node.name, line, named_def=not in_cf)
                _walk_nested_global_imports(node)
                for n in _collect_module_named_exprs(node):
                    _rec(n, line)
            elif isinstance(node, _CF_NODES):
                hdr = [node.target] if isinstance(node, (ast.For, ast.AsyncFor)) else ([it.optional_vars for it in node.items if it.optional_vars] if isinstance(node, (ast.With, ast.AsyncWith)) else [])
                for n in (n for t in hdr for n in extract_target_names(t, include_dunder=True)):
                    _rec(n, line)
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.ExceptHandler):
                        if child.name:
                            _rec(child.name, child.lineno)
                        _walk(child.body, in_cf=True)
                    elif hasattr(ast, "match_case") and isinstance(child, ast.match_case):
                        for pat in ast.walk(child.pattern):
                            if nm := (pat.name if _MATCH_BINDING and isinstance(pat, _MATCH_BINDING) else (pat.rest if _MATCH_MAPPING and isinstance(pat, _MATCH_MAPPING) else None)):
                                _rec(nm, getattr(pat, "lineno", line))
                        _walk(child.body, in_cf=True)
                    elif isinstance(child, ast.stmt):
                        _walk([child], in_cf=True)
                    else:
                        for n in _collect_module_named_exprs(child):
                            _rec(n, getattr(child, "lineno", line))
            else:
                if not (isinstance(node, ast.AnnAssign) and node.value is None):
                    _walk_block_bindings([node], on_binding=lambda n, ln=line: _rec(n, ln), on_delete=lambda _: None, on_def=lambda n, ln=line: _rec(n, ln))
                for n in _collect_module_named_exprs(node):
                    _rec(n, line)

    _walk(unit.tree.body, in_cf=False)
    for gname in sorted(_collect_global_written_bindings(unit.tree, None, include_imports=False)):
        _rec(gname, next((getattr(n, "lineno", 1) for n in ast.walk(unit.tree) if isinstance(n, ast.Global) and gname in n.names), 1))
    for name, imp in top_imports.items():
        if name in top_defs:
            raise ValueError(f"factor_dependency_binding_conflict: {name} ({imp.source_module}:{imp.lineno} vs {top_defs[name].source_module}:{top_defs[name].lineno})")

    def _resolve_cf(name: str) -> _BindingRecord:
        recs = ([top_imports[name]] if name in top_imports else []) + cf_imports[name]
        return recs[0] if len({r.origin for r in recs}) == 1 else _BindingRecord(name, ("definition", unit.source_label, name), unit.source_label, recs[0].lineno, False)

    return {
        name: (rec if (rec := top_defs.get(name) or assigns.get(name)) is not None else (_resolve_cf(name) if name in cf_imports else top_imports[name]))
        for name in sorted(set(top_imports) | set(top_defs) | set(assigns) | set(cf_imports))
    }


def _dependency_module_bindings(source: str) -> Set[str]:
    """Collect module-level bindings, including retained imports and aliases."""
    return set(_extract_module_bindings(_ModuleUnit("<module>", tree=_strip_main_guards(ast.parse(source)))).keys())


def _clean_module_imports(
    unit: _ModuleUnit,
    *,
    active_by_name: Optional[Dict[str, Set[Tuple[object, ...]]]],
    global_written: Set[str],
    hoist_future: bool,
    future_feats: List[str],
) -> ast.Module:
    """Strip project/relative imports, expand numba/factor aliases, and deduplicate only live top-level imports."""
    def _emit_once(local: str, action: Tuple[object, ...], depth: int) -> bool:
        if depth != 0 or active_by_name is None:
            return True
        bucket = active_by_name.setdefault(local, set())
        return action not in bucket and (bucket.add(action) or True)

    def _invalidate_stmt(stmt: ast.stmt) -> None:
        if active_by_name is None or isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return
        mutated: Set[str] = set()
        _walk_block_bindings([stmt], on_binding=mutated.add, on_delete=mutated.add, on_def=mutated.add)
        imm_nodes = list(_iter_immediate_exec_nodes(stmt))
        if any(isinstance(n, ast.Name) and n.id in {"globals", "exec"} for n in imm_nodes):
            active_by_name.clear()
            return
        if global_written and (
            not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            or bool(stmt.decorator_list)
            or any(isinstance(n, ast.Call) for n in imm_nodes)
        ):
            mutated.update(global_written)
        for name in mutated:
            active_by_name.pop(name, None)

    def _clean_stmt(node: ast.stmt, depth: int) -> List[ast.stmt]:
        if isinstance(node, ast.Import):
            out, kept = [], []
            for a in node.names:
                if a.name == "numba" and _emit_once(a.asname or "numba", ("runtime_numba", a.asname or "numba", "numba"), depth):
                    out.extend(normalize_numba_imports(ast.unparse(ast.Import(names=[a])), inline=True).body)
                elif a.name != "numba" and not _is_project_mod(a.name):
                    local = a.asname or a.name.split(".")[0]
                    if _emit_once(local, ("import", a.name, a.asname if a.asname and a.asname != a.name else None), depth):
                        kept.append(a)
            return out + ([ast.copy_location(ast.Import(names=kept), node)] if kept else [])
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == "__future__" and hoist_future:
                future_feats.extend(f for a in node.names if (f := f"{a.name} as {a.asname}" if a.asname else a.name) not in future_feats)
                return []
            if node.level == 0 and node.module in _NUMBA_MODULES:
                return [s for a in node.names for conv in (normalize_numba_imports(ast.unparse(ast.ImportFrom(module=node.module, names=[a], level=0)), inline=True).body,) if _emit_once(a.asname or a.name, ("runtime_numba", a.asname or a.name, a.name), depth) for s in conv]
            if id(node) in unit.factor_symbol_aliases:
                return [ast.copy_location(ast.Assign(targets=[ast.Name(id=loc, ctx=ast.Store())], value=ast.Name(id=real, ctx=ast.Load())), node) for loc, real, _ in unit.factor_symbol_aliases[id(node)] if _emit_once(loc, ("factors_alias", loc, real), depth)]
            if node.level > 0 or _is_project_mod(node.module or ""):
                return []
            kept = [a for a in node.names if _emit_once(a.asname or a.name, ("import_from", node.module or "", a.name, a.asname if a.asname and a.asname != a.name else None), depth)]
            return [ast.copy_location(ast.ImportFrom(module=node.module, names=kept, level=0), node)] if kept else []
        if isinstance(node, _COMPOUND_NODES):
            for attr in ("body", "orelse", "finalbody"):
                if isinstance(suite := getattr(node, attr, None), list) and suite:
                    setattr(node, attr, _clean_suite(suite, depth + 1, allow_empty=False))
            for item in (*(getattr(node, "handlers", ()) or ()), *(getattr(node, "cases", ()) or ())):
                item.body = _clean_suite(item.body, depth + 1, allow_empty=False)
        return [node]

    def _clean_suite(stmts: List[ast.stmt], depth: int, *, allow_empty: bool) -> List[ast.stmt]:
        out: List[ast.stmt] = []
        for s in stmts:
            out.extend(_clean_stmt(s, depth))
            if depth == 0:
                _invalidate_stmt(s)
        return [ast.Pass()] if (not out and stmts and not allow_empty) else out

    unit.tree.body = _clean_suite(unit.tree.body, 0, allow_empty=True)
    ast.fix_missing_locations(unit.tree)
    return unit.tree


def strip_package_imports(text: str) -> str:
    """Remove project and relative imports via AST while preserving retained external imports."""
    tree = ast.parse(text)
    _reject_wildcard_imports(tree, "<module>")
    tree = _normalize_factor_contract_imports(tree, source_label="<module>")
    return ast.unparse(_clean_module_imports(_ModuleUnit("<module>", tree=tree), active_by_name=None, global_written=set(), hoist_future=False, future_feats=[]))


def _validate_unit_bindings(units: List[_ModuleUnit], *, check_non_import_collisions: bool = True) -> None:
    registry: Dict[str, _BindingRecord] = {}
    for unit in units:
        for name, rec in _extract_module_bindings(unit).items():
            if (prev := registry.get(name)) is None:
                registry[name] = rec
            elif prev.is_import and rec.is_import:
                if prev.origin != rec.origin:
                    raise ValueError(
                        f"factor_dependency_binding_conflict: {name} "
                        f"({prev.source_module}:{prev.lineno} vs {rec.source_module}:{rec.lineno})"
                    )
            elif check_non_import_collisions or prev.is_import or rec.is_import:
                raise ValueError(
                    f"factor_dependency_binding_conflict: {name} "
                    f"({prev.source_module}:{prev.lineno} vs {rec.source_module}:{rec.lineno})"
                )


def validate_cross_factor_bindings(blocks: List[Tuple[str, str]]) -> None:
    """Validate that multiple prepared factor blocks have no conflicting top-level import bindings."""
    if len(blocks) < 2:
        return
    units = [
        _ModuleUnit(source_label, tree=_strip_main_guards(ast.parse(source_code)))
        for source_label, source_code in blocks
    ]
    _validate_unit_bindings(units, check_non_import_collisions=False)


def inline_factors_imports(original: str, repo_root: Path, included_paths: Set[str], allowed_paths: Optional[Set[str]] = None, *, _bindings=None) -> str:
    """Build a unified AST import plan, validate binding conflicts, and inline ``factors.*`` modules."""
    root_unit = _ModuleUnit("<root>", tree=_strip_main_guards(ast.parse(original)))
    _reject_wildcard_imports(root_unit.tree, "<root>")
    ordered_deps: List[_ModuleUnit] = []
    _collect_dependencies(root_unit, repo_root, included_paths=included_paths, allowed_paths=allowed_paths, visiting=set(), collected={}, ordered=ordered_deps)
    units: List[_ModuleUnit] = [*ordered_deps, root_unit]

    _validate_unit_bindings(units, check_non_import_collisions=True)

    used_names = _collect_used_names([u.tree for u in units])
    global_written = {n for u in units for n in _collect_global_written_bindings(u.tree, None)}
    future_feats: List[str] = []
    active_by_name: Dict[str, Set[Tuple[object, ...]]] = {}
    chunks: List[str] = []
    for unit in units:
        unit.tree = _normalize_factor_contract_imports(
            unit.tree,
            factor_module_imports=unit.factor_module_imports,
            factor_symbol_aliases=unit.factor_symbol_aliases,
            source_label=unit.source_label,
            used_names=used_names,
        )
        rendered = ast.unparse(_clean_module_imports(unit, active_by_name=active_by_name, global_written=global_written, hoist_future=True, future_feats=future_feats))
        if unit.rel_path is not None and unit.abs_key is not None:
            chunks.extend([f"# [inlined] {unit.rel_path.as_posix()}", *([rendered] if rendered else [])])
        elif rendered:
            chunks.append(rendered)
    included_paths.update(u.abs_key for u in ordered_deps if u.abs_key is not None)
    return "\n".join([*([f"from __future__ import {', '.join(future_feats)}"] if future_feats else []), *chunks]).strip()
