"""Unified AST import plan, conflict validator, and inliner for JoinQuant cloud builds."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from targets.jq_cloud._build.ast_rewriter import _collect_global_written_bindings, _collect_module_named_exprs, _walk_block_bindings, extract_target_names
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


def _rewrite_aliases_in_tree(
    tree: ast.Module,
    factor_mod_imports: Dict[int, Set[Tuple[str, ...]]],
    label: str,
    used_names: Set[str],
    factor_sym_aliases: Optional[Dict[int, List[Tuple[str, str, str]]]] = None,
) -> ast.Module:
    """Scope-aware rewrite of stripped FactorContract and factor-module aliases with capture-free hygienic refs."""
    hygienic_refs: Dict[str, str] = {}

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

    def _rw(node: ast.AST, enc: frozenset[str], cls_s: frozenset[str], mod_s: frozenset[str],
            c_cls: frozenset[str], c_pfx: frozenset[Tuple[str, ...]], f_pfx: frozenset[Tuple[str, ...]]):
        shadowed = enc | cls_s | mod_s
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id not in shadowed:
                if node.id in c_cls:
                    return _ref("FactorContract", node, shadowed)
                if (node.id,) in f_pfx:
                    raise ValueError(f"factor_dependency_module_ref_unsupported: {label}:{node.lineno}: {node.id}")
            return node
        if isinstance(node, ast.Attribute):
            parts, cur = [], node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            chain = tuple(reversed((*parts, cur.id))) if isinstance(cur, ast.Name) else None
            if chain and chain[0] not in shadowed:
                if chain[-1] == "FactorContract" and chain[:-1] in c_pfx and isinstance(node.ctx, ast.Load):
                    return _ref("FactorContract", node, shadowed)
                if chain[:-1] in f_pfx and isinstance(node.ctx, ast.Load):
                    return _ref(chain[-1], node, shadowed)
                if chain[:-1] in f_pfx or chain in f_pfx:
                    raise ValueError(f"factor_dependency_module_ref_unsupported: {label}:{node.lineno}: {'.'.join(chain)}")
        if isinstance(node, ast.Module):
            m_cls, m_cpfx, m_fpfx, _ = _extract_scope_aliases(node.body, factor_mod_imports)
            seen: Set[str] = set()
            for i, s in enumerate(node.body):
                node.body[i] = _rw(s, enc, cls_s, frozenset(seen), frozenset(m_cls), frozenset(m_cpfx), frozenset(m_fpfx))
                _, _, _, s_roots = _extract_scope_aliases([s], factor_mod_imports)
                seen -= s_roots
                seen.update(_scope_bindings([s], exclude_alias_roots=s_roots, retained_imports_only=True, factor_sym_aliases=factor_sym_aliases)[0])
            return node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            all_args = [*getattr(node.args, "posonlyargs", ()), *node.args.args, *node.args.kwonlyargs, *([node.args.vararg] if node.args.vararg else ()), *([node.args.kwarg] if node.args.kwarg else ())]
            for a in all_args:
                if a.annotation is not None:
                    a.annotation = _rw(a.annotation, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx)
            node.args.defaults = [_rw(d, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx) for d in node.args.defaults]
            node.args.kw_defaults = [_rw(d, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx) if d is not None else None for d in node.args.kw_defaults]
            params = {a.arg for a in all_args}
            if isinstance(node, ast.Lambda):
                node.body = _rw(node.body, enc | params, frozenset(), mod_s, c_cls, c_pfx, f_pfx)
            else:
                node.decorator_list = [_rw(d, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx) for d in node.decorator_list]
                node.returns = _rw(node.returns, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx) if node.returns is not None else None
                l_cls, l_cpfx, l_fpfx, l_roots = _extract_scope_aliases(node.body, factor_mod_imports)
                bound, globals_ = _scope_bindings(node.body, exclude_alias_roots=l_roots)
                inner_enc = (enc - globals_ - l_roots) | ((bound | params) - globals_)
                # If a local alias import in this function overrides an enclosing parameter/name, unshadow after binding.
                inner_enc = inner_enc - (l_roots - params - bound)
                node.body = [
                    _rw(s, inner_enc, frozenset(), mod_s - l_roots, c_cls | l_cls, c_pfx | l_cpfx, f_pfx | l_fpfx)
                    for s in node.body
                ]
            return node
        if isinstance(node, ast.ClassDef):
            node.decorator_list, node.bases = [_rw(d, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx) for d in node.decorator_list], [_rw(b, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx) for b in node.bases]
            for kw in node.keywords:
                kw.value = _rw(kw.value, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx)
            active_cls, active_cpfx, active_fpfx = set(c_cls), set(c_pfx), set(f_pfx)
            seen_cls: Set[str] = set()
            for i, s in enumerate(node.body):
                node.body[i] = _rw(s, enc, frozenset(seen_cls), mod_s, frozenset(active_cls), frozenset(active_cpfx), frozenset(active_fpfx))
                s_cls, s_cpfx, s_fpfx, s_roots = _extract_scope_aliases([s], factor_mod_imports)
                active_cls |= s_cls
                active_cpfx |= s_cpfx
                active_fpfx |= s_fpfx
                seen_cls -= s_roots
                seen_cls.update(_scope_bindings([s], exclude_alias_roots=s_roots, retained_imports_only=True, factor_sym_aliases=factor_sym_aliases)[0])
            return node
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and node.generators:
            node.generators[0].iter = _rw(node.generators[0].iter, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx)
            inner = enc | {n for g in node.generators for n in extract_target_names(g.target, include_dunder=True)}
            for i, g in enumerate(node.generators):
                g.target, g.ifs = _rw(g.target, inner, frozenset(), mod_s, c_cls, c_pfx, f_pfx), [_rw(c, inner, frozenset(), mod_s, c_cls, c_pfx, f_pfx) for c in g.ifs]
                if i > 0:
                    g.iter = _rw(g.iter, inner, frozenset(), mod_s, c_cls, c_pfx, f_pfx)
            if isinstance(node, ast.DictComp):
                node.key, node.value = _rw(node.key, inner, frozenset(), mod_s, c_cls, c_pfx, f_pfx), _rw(node.value, inner, frozenset(), mod_s, c_cls, c_pfx, f_pfx)
            else:
                node.elt = _rw(node.elt, inner, frozenset(), mod_s, c_cls, c_pfx, f_pfx)
            return node
        if factor_sym_aliases and id(node) in factor_sym_aliases and shadowed:
            factor_sym_aliases[id(node)] = [
                (loc, _ref(real, node, shadowed).id, mod) for loc, real, mod in factor_sym_aliases[id(node)]
            ]
            return node
        for fname, val in ast.iter_fields(node):
            if isinstance(val, list):
                setattr(node, fname, [_rw(x, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx) if isinstance(x, ast.AST) else x for x in val])
            elif isinstance(val, ast.AST):
                setattr(node, fname, _rw(val, enc, cls_s, mod_s, c_cls, c_pfx, f_pfx))
        return node

    _rw(tree, frozenset(), frozenset(), frozenset(), frozenset(), frozenset(), frozenset())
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

    def _record_import(node: ast.Import | ast.ImportFrom, *, in_cf: bool, only_names: Optional[Set[str]] = None) -> None:
        for rec in _iter_import_records(node, unit):
            if only_names is not None and rec.local_name not in only_names:
                continue
            if (res := _RESERVED_BINDINGS.get(rec.local_name)) is not None and rec.origin != res:
                raise ValueError(f"factor_dependency_binding_conflict: {rec.local_name} ({rec.source_module}:{rec.lineno} vs <bundle_reserved>:0)")
            if in_cf:
                cf_imports.setdefault(rec.local_name, []).append(rec)
            elif (prev := top_imports.get(rec.local_name)) is not None and prev.origin != rec.origin:
                raise ValueError(f"factor_dependency_binding_conflict: {rec.local_name} ({prev.source_module}:{prev.lineno} vs {rec.source_module}:{rec.lineno})")
            else:
                top_imports.setdefault(rec.local_name, rec)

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
    for gname in sorted(_collect_global_written_bindings(unit.tree, None)):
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
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if global_written:
                mutated.update(global_written)
            if any(isinstance(n, ast.Name) and n.id == "globals" for n in _iter_scope_nodes([stmt])):
                active_by_name.clear()
                return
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


def inline_factors_imports(original: str, repo_root: Path, included_paths: Set[str], allowed_paths: Optional[Set[str]] = None, *, _bindings=None) -> str:
    """Build a unified AST import plan, validate binding conflicts, and inline ``factors.*`` modules."""
    root_unit = _ModuleUnit("<root>", tree=_strip_main_guards(ast.parse(original)))
    _reject_wildcard_imports(root_unit.tree, "<root>")
    ordered_deps: List[_ModuleUnit] = []
    _collect_dependencies(root_unit, repo_root, included_paths=included_paths, allowed_paths=allowed_paths, visiting=set(), collected={}, ordered=ordered_deps)
    units: List[_ModuleUnit] = [*ordered_deps, root_unit]

    registry: Dict[str, _BindingRecord] = {}
    for unit in units:
        for name, rec in _extract_module_bindings(unit).items():
            if (prev := registry.get(name)) is None:
                registry[name] = rec
            elif not (prev.is_import and rec.is_import and prev.origin == rec.origin):
                raise ValueError(f"factor_dependency_binding_conflict: {name} ({prev.source_module}:{prev.lineno} vs {rec.source_module}:{rec.lineno})")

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
