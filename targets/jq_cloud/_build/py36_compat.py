"""AST-based Python 3.6 and legacy pandas compatibility rewriter for JoinQuant builds."""
from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

_PEP585_BUILTINS = {"list": "List", "dict": "Dict", "set": "Set", "tuple": "Tuple"}
_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_SPECIAL_FORMS = frozenset({"Literal", "Annotated"})
_DEFAULT_TYPING_ALIAS = "_jq_py36_typing"
_BUILTIN_NAMES = frozenset(dir(builtins))
_BUNDLE_RUNTIME_GLOBALS = frozenset({
    "FactorBase", "FactorContract", "JQFactorAdapter", "conditional_jit", "prange",
    "apply_pit_adjustment", "normalize_price_money", "pd", "np", "math", "sys", "types", "date", "datetime", "timedelta",
})
_MATCH_BINDING_TYPES = tuple(t for t in (getattr(ast, "MatchAs", None), getattr(ast, "MatchStar", None), getattr(ast, "MatchMapping", None)) if t)

@dataclass
class _ScopeFrame:
    bound: Set[str] = field(default_factory=set)
    symbols: Dict[str, str] = field(default_factory=dict)
    typing_modules: Set[str] = field(default_factory=set)
    is_class: bool = False
    available_now: Set[str] = field(default_factory=set)
    defined_later: Set[str] = field(default_factory=set)

    def merge(self, b: Set[str], ts: Dict[str, str], tm: Set[str]) -> None:
        for name in b:
            if name not in ts:
                self.symbols.pop(name, None)
            if name not in tm:
                self.typing_modules.discard(name)
        self.bound.update(b); self.symbols.update(ts); self.typing_modules.update(tm)

    def copy(self) -> "_ScopeFrame":
        return _ScopeFrame(set(self.bound), dict(self.symbols), set(self.typing_modules), self.is_class, set(self.available_now), set(self.defined_later))

    def assign_from(self, other: "_ScopeFrame") -> None:
        self.bound, self.symbols, self.typing_modules = set(other.bound), dict(other.symbols), set(other.typing_modules)
        self.available_now, self.defined_later = set(other.available_now), set(other.defined_later)


def annotation_fields(tree: ast.AST) -> Iterator[Tuple[ast.AST, str]]:
    """Yield ``(node, field_name)`` pairs for all AST annotation slots."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
            yield node, "annotation"
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            yield node, "returns"

def has_future_annotations(tree: ast.AST) -> Optional[int]:
    """Return the line number of ``from __future__ import ... annotations`` if present."""
    if isinstance(tree, ast.Module):
        for s in tree.body:
            if isinstance(s, ast.ImportFrom) and s.level == 0 and s.module == "__future__" and any(a.name == "annotations" for a in s.names):
                return s.lineno
    return None

def _is_tc_guard(test: ast.expr, tm: Set[str]) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name) and (test.value.id in tm or test.value.id in _TYPING_MODULES)
    )


def _eval_static_condition(test: ast.expr, tm: Set[str], *, include_tc: bool = False) -> Optional[bool]:
    """Evaluate compile-time constant conditions (``True``/``False``/``TYPE_CHECKING`` and boolean ops)."""
    if _is_tc_guard(test, tm):
        return True if include_tc else False
    if isinstance(test, ast.Constant) and isinstance(test.value, (bool, int, float, str, bytes, type(None))):
        return bool(test.value)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _eval_static_condition(test.operand, tm, include_tc=include_tc)
        return None if inner is None else (not inner)
    if isinstance(test, ast.BoolOp):
        vals = [_eval_static_condition(v, tm, include_tc=include_tc) for v in test.values]
        if isinstance(test.op, ast.And):
            return False if any(v is False for v in vals) else (True if all(v is True for v in vals) else None)
        if isinstance(test.op, ast.Or):
            return True if any(v is True for v in vals) else (False if all(v is False for v in vals) else None)
    return None


def _has_bitor(expr: ast.expr) -> bool:
    return any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr) for n in ast.walk(expr))


def _join_scope_frames(branch_frames: List[_ScopeFrame], outer_view: _ScopeFrame) -> _ScopeFrame:
    """Join branch scope frames, marking value/special-form vs type conflicts as ``ambiguous``."""
    if len(branch_frames) == 1:
        return branch_frames[0].copy()
    out = _ScopeFrame(
        bound=set().union(*(f.bound for f in branch_frames)),
        is_class=branch_frames[0].is_class,
        available_now=set().union(*(f.available_now for f in branch_frames)),
        defined_later=set.intersection(*(f.defined_later for f in branch_frames)),
    )
    all_names = set().union(*(f.symbols.keys() for f in branch_frames), *(f.typing_modules for f in branch_frames))
    for name in all_names:
        kinds = [
            f.symbols[name] if name in f.symbols else (None if name in f.bound else outer_view.symbols.get(name))
            for f in branch_frames
        ]
        uniq = set(kinds)
        if len(uniq) == 1:
            k = next(iter(uniq))
            if k is not None:
                out.symbols[name] = k
                if k in _TYPING_MODULES:
                    out.typing_modules.add(name)
        elif uniq <= _TYPING_MODULES:
            out.typing_modules.add(name)
            out.symbols[name] = "typing_extensions"
        elif uniq & ({"Literal", "Annotated", "value", "ambiguous"} | _TYPING_MODULES):
            out.symbols[name] = "ambiguous"
        elif "type" in uniq:
            out.symbols[name] = "type"
    return out


def legacy_typing_shim_binding(stmt: ast.stmt) -> Optional[Tuple[str, str]]:
    """Return ``(local_name, form_name)`` if *stmt* is ``_legacy_typing_imports``'s ``try/except`` shim."""
    if not isinstance(stmt, ast.Try):
        return None
    t_body = [s for s in stmt.body if not isinstance(s, ast.Pass)]
    if not (len(t_body) == 1 and isinstance(t_body[0], ast.ImportFrom)
            and t_body[0].level == 0 and t_body[0].module == "typing" and len(t_body[0].names) == 1
            and t_body[0].names[0].name in _SPECIAL_FORMS and len(stmt.handlers) == 1
            and isinstance(stmt.handlers[0].type, ast.Name) and stmt.handlers[0].type.id == "ImportError"
            and all(isinstance(s, ast.Pass) for s in stmt.orelse)
            and all(isinstance(s, ast.Pass) for s in stmt.finalbody)):
        return None
    alias = t_body[0].names[0]
    local = alias.asname or alias.name
    h_body = [s for s in stmt.handlers[0].body if not isinstance(s, ast.Pass)]
    if (len(h_body) == 2 and isinstance(h_body[0], ast.ClassDef) and h_body[0].name == local
            and isinstance(h_body[1], ast.Assign) and len(h_body[1].targets) == 1
            and isinstance(h_body[1].targets[0], ast.Name) and h_body[1].targets[0].id == local):
        return local, alias.name
    return None


def _collect_bindings(stmts: Iterable[ast.stmt], tm_hint: Optional[Set[str]] = None, *, include_tc: bool = False, visible: Optional[_ScopeFrame] = None) -> Tuple[Set[str], Dict[str, str], Set[str]]:
    frame, hint = _ScopeFrame(), set(tm_hint or ())

    def _add(name: str) -> None:
        frame.bound.add(name); frame.symbols.pop(name, None); frame.typing_modules.discard(name)

    def binding(name: str) -> Optional[str]:
        if name in frame.bound or visible is None:
            return frame.symbols.get(name)
        return visible.symbols.get(name)

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _add(node.name)
            if isinstance(node, ast.ClassDef):
                frame.symbols[node.name] = "type"
            return
        if isinstance(node, (ast.Lambda, ast.comprehension)) or (isinstance(node, ast.AnnAssign) and node.value is None):
            return
        if isinstance(node, ast.If):
            cond = _eval_static_condition(node.test, hint | frame.typing_modules, include_tc=include_tc)
            if cond is True:
                for child in node.body:
                    _walk(child)
                return
            if cond is False:
                for child in node.orelse:
                    _walk(child)
                return
        if isinstance(node, ast.Try) and (shim := legacy_typing_shim_binding(node)) is not None:
            _add(shim[0]); frame.symbols[shim[0]] = shim[1]
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            for a in node.names:
                if a.name != "*":
                    local = a.asname or (a.name.split(".")[0] if isinstance(node, ast.Import) else a.name)
                    _add(local)
                    if isinstance(node, ast.Import) and a.name in _TYPING_MODULES and (a.asname or "." not in a.name):
                        frame.typing_modules.add(local)
                        frame.symbols[local] = a.name
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and mod in _TYPING_MODULES:
                        frame.symbols[local] = a.name if a.name in _SPECIAL_FORMS else "type"
            return
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            kind = binding(value.id) if isinstance(value, ast.Name) else None
            if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
                if binding(value.value.id) in _TYPING_MODULES:
                    kind = value.attr if value.attr in _SPECIAL_FORMS else "type"
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                _walk(target)
                if isinstance(target, ast.Name) and kind:
                    frame.symbols[target.id] = kind
                    if kind in _TYPING_MODULES:
                        frame.typing_modules.add(target.id)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            _add(node.id)
            frame.symbols[node.id] = "value"
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            _add(node.name.id)
            return
        elif isinstance(node, (ast.ExceptHandler, *_MATCH_BINDING_TYPES)) and isinstance(name := getattr(node, "name", None) or getattr(node, "rest", None), str):
            _add(name)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for stmt in stmts:
        _walk(stmt)
    return frame.bound, frame.symbols, frame.typing_modules


def _resolve_scope(frames: List[_ScopeFrame]) -> _ScopeFrame:
    view = _ScopeFrame(available_now=set(_BUILTIN_NAMES) | set(_BUNDLE_RUNTIME_GLOBALS))
    for idx, frame in enumerate(frames):
        if not (frame.is_class and idx != len(frames) - 1):
            view.merge(frame.bound, frame.symbols, frame.typing_modules)
            view.available_now.update(frame.available_now); view.defined_later.update(frame.defined_later)
    view.defined_later -= view.available_now
    return view

def _special_form_kind(expr: ast.expr, view: _ScopeFrame) -> Optional[str]:
    if isinstance(expr, ast.Name):
        return view.symbols.get(expr.id) or (expr.id if expr.id in _SPECIAL_FORMS and expr.id not in view.bound else None)
    if isinstance(expr, ast.Attribute) and expr.attr in _SPECIAL_FORMS and isinstance(expr.value, ast.Name):
        if expr.value.id in view.typing_modules or (expr.value.id in _TYPING_MODULES and expr.value.id not in view.bound):
            return expr.attr
        if view.symbols.get(expr.value.id) == "ambiguous":
            return "ambiguous"
    return None


def _iter_type_subexpressions(expr: ast.expr, view: _ScopeFrame) -> Iterator[ast.expr]:
    yield expr
    if isinstance(expr, ast.Subscript):
        kind = _special_form_kind(expr.value, view)
        if kind in {"Literal", "value", "ambiguous"}:
            return
        if kind == "Annotated":
            first = expr.slice.elts[0] if isinstance(expr.slice, ast.Tuple) and expr.slice.elts else (None if isinstance(expr.slice, ast.Tuple) else expr.slice)
            if first is not None:
                yield from _iter_type_subexpressions(first, view)
            return
    for child in ast.iter_child_nodes(expr):
        if isinstance(child, ast.expr):
            yield from _iter_type_subexpressions(child, view)

def _walk_scoped_annotations(tree: ast.AST, callback: Callable[[ast.AST, str, _ScopeFrame], None]) -> None:
    frames: List[_ScopeFrame] = []
    try_types = tuple(c for c in (ast.Try, getattr(ast, "TryStar", None)) if c)

    def _apply_bindings(stmts_in: List[ast.stmt], target_frame: _ScopeFrame, *, seq_shadow: bool) -> None:
        outer = _resolve_scope(frames)
        b, ts, tm = _collect_bindings(stmts_in, outer.typing_modules, visible=outer)
        if seq_shadow:
            target_frame.merge(b, ts, tm)
        target_frame.available_now.update(b)
        target_frame.defined_later.difference_update(b)

    def _visit_branch(stmts: List[ast.stmt], branch_frame: _ScopeFrame, *, seq_shadow: bool, emit: bool = True) -> _ScopeFrame:
        saved = frames[-1]
        frames[-1] = branch_frame
        try:
            _visit(stmts, branch_frame, seq_shadow=seq_shadow, emit=emit)
        finally:
            frames[-1] = saved
        return branch_frame

    def _visit(stmts: List[ast.stmt], frame: _ScopeFrame, *, seq_shadow: bool, emit: bool = True) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.AnnAssign) and stmt.annotation is not None:
                if emit:
                    callback(stmt, "annotation", _resolve_scope(frames))
                _apply_bindings([stmt], frame, seq_shadow=seq_shadow)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if emit:
                    outer = _resolve_scope(frames)
                    all_args = [*getattr(stmt.args, "posonlyargs", ()), *stmt.args.args, *stmt.args.kwonlyargs, *(a for a in (stmt.args.vararg, stmt.args.kwarg) if a)]
                    for arg in all_args:
                        if arg.annotation is not None:
                            callback(arg, "annotation", outer)
                    if stmt.returns is not None:
                        callback(stmt, "returns", outer)
                    params = {a.arg for a in all_args}
                    fn_b = _collect_bindings(stmt.body)[0]
                    frames.append(_ScopeFrame(fn_b | params, {p: "value" for p in params}, set(), False, set(params), set(fn_b)))
                    _visit(stmt.body, frames[-1], seq_shadow=True, emit=True)
                    frames.pop()
                _apply_bindings([stmt], frame, seq_shadow=seq_shadow)
            elif isinstance(stmt, ast.ClassDef):
                if emit:
                    frames.append(_ScopeFrame(is_class=True, defined_later=_collect_bindings(stmt.body)[0]))
                    _visit(stmt.body, frames[-1], seq_shadow=True, emit=True)
                    frames.pop()
                _apply_bindings([stmt], frame, seq_shadow=seq_shadow)
            elif isinstance(stmt, ast.If):
                cond = _eval_static_condition(stmt.test, _resolve_scope(frames).typing_modules)
                if cond is not None:
                    _visit(stmt.body if cond else stmt.orelse, frame, seq_shadow=seq_shadow, emit=emit)
                else:
                    b_f = _visit_branch(stmt.body, frame.copy(), seq_shadow=seq_shadow, emit=emit)
                    e_f = _visit_branch(stmt.orelse, frame.copy(), seq_shadow=seq_shadow, emit=emit)
                    frame.assign_from(_join_scope_frames([b_f, e_f], _resolve_scope(frames[:-1])))
            elif isinstance(stmt, try_types):
                if (shim := legacy_typing_shim_binding(stmt)) is not None:
                    frame.merge({shim[0]}, {shim[0]: shim[1]}, set())
                    frame.available_now.add(shim[0]); frame.defined_later.discard(shim[0])
                    continue
                outer_view = _resolve_scope(frames[:-1])
                compound_cf = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, *try_types, *(c for c in (getattr(ast, "Match", None),) if c))
                t_frame, exc_states, fell_through = frame.copy(), [], True
                for sub in stmt.body:
                    avail = outer_view.available_now | t_frame.available_now
                    infallible = isinstance(sub, ast.Pass) or (
                        isinstance(sub, ast.Assign) and all(isinstance(t, ast.Name) for t in sub.targets)
                        and (isinstance(sub.value, ast.Constant) or (isinstance(sub.value, ast.Name) and sub.value.id in avail))
                    )
                    if not infallible:
                        exc_states.append(t_frame.copy())
                    _visit_branch([sub], t_frame, seq_shadow=seq_shadow, emit=emit)
                    if isinstance(sub, compound_cf):
                        exc_states.append(t_frame.copy())
                    if isinstance(sub, ast.Raise):
                        fell_through = False
                        break
                branches = []
                if fell_through:
                    if stmt.orelse:
                        _visit_branch(stmt.orelse, t_frame, seq_shadow=seq_shadow, emit=emit)
                    branches.append(t_frame)
                exc_entry = _join_scope_frames(exc_states, outer_view) if exc_states else None
                for h in stmt.handlers:
                    hf = (exc_entry if exc_entry is not None else frame).copy()
                    if h.name:
                        hf.merge({h.name}, {h.name: "value"}, set()); hf.available_now.add(h.name); hf.defined_later.discard(h.name)
                    _visit_branch(h.body, hf, seq_shadow=seq_shadow, emit=emit)
                    if exc_entry is not None:
                        branches.append(hf)
                post_frame = _join_scope_frames(branches, outer_view) if branches else (exc_entry.copy() if exc_entry is not None else frame.copy())
                if stmt.finalbody:
                    if emit:
                        f_inputs = [*branches, *([exc_entry] if exc_entry is not None else [])]
                        f_frame = _join_scope_frames(f_inputs, outer_view) if f_inputs else post_frame.copy()
                        _visit_branch(stmt.finalbody, f_frame, seq_shadow=seq_shadow, emit=True)
                    _visit_branch(stmt.finalbody, post_frame, seq_shadow=seq_shadow, emit=False)
                frame.assign_from(post_frame)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                bf = frame.copy()
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _apply_bindings([ast.Assign(targets=[stmt.target], value=ast.Constant(value=None))], bf, seq_shadow=seq_shadow)
                _visit_branch(stmt.body, bf, seq_shadow=seq_shadow, emit=emit)
                branches = [frame.copy(), bf] + ([_visit_branch(stmt.orelse, frame.copy(), seq_shadow=seq_shadow, emit=emit)] if stmt.orelse else [])
                frame.assign_from(_join_scope_frames(branches, _resolve_scope(frames[:-1])))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _apply_bindings([ast.Assign(targets=[it.optional_vars], value=ast.Constant(value=None)) for it in stmt.items if it.optional_vars is not None], frame, seq_shadow=seq_shadow)
                _visit(stmt.body, frame, seq_shadow=seq_shadow, emit=emit)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                branches = [frame.copy()]
                for case in stmt.cases:
                    cf = frame.copy(); _apply_bindings([case], cf, seq_shadow=seq_shadow)
                    branches.append(_visit_branch(case.body, cf, seq_shadow=seq_shadow, emit=emit))
                frame.assign_from(_join_scope_frames(branches, _resolve_scope(frames[:-1])))
            else:
                _apply_bindings([stmt], frame, seq_shadow=seq_shadow)

    if isinstance(tree, ast.Module):
        frames.append(_ScopeFrame(defined_later=_collect_bindings(tree.body)[0]))
        _visit(tree.body, frames[-1], seq_shadow=True)
        frames.pop()
    else:
        empty = _resolve_scope([])
        for node, field_name in annotation_fields(tree):
            callback(node, field_name, empty)

def iter_pep604_union_nodes(tree: ast.AST) -> Iterator[ast.BinOp]:
    """Yield PEP 604 ``BitOr`` nodes in type positions (preserving Literal & Annotated metadata)."""
    found: List[ast.BinOp] = []
    _walk_scoped_annotations(tree, lambda o, f, v: found.extend(p for p in _iter_type_subexpressions(getattr(o, f), v) if isinstance(p, ast.BinOp) and isinstance(p.op, ast.BitOr)))
    yield from found


def iter_ambiguous_annotation_issues(tree: ast.AST) -> List[str]:
    """Return source-located diagnostics for conditional alias ambiguity in ``|`` annotation subscripts."""
    issues: List[str] = []

    def _check_ann(owner: ast.AST, field_name: str, view: _ScopeFrame) -> None:
        for sub in _iter_type_subexpressions(getattr(owner, field_name), view):
            if (
                isinstance(sub, ast.Subscript)
                and _special_form_kind(sub.value, view) == "ambiguous"
                and _has_bitor(sub.slice)
            ):
                issues.append(
                    f"line {sub.lineno}: ambiguous annotation alias '{ast.unparse(sub.value)}' "
                    "across conditional branches cannot be safely lowered with '|'"
                )

    _walk_scoped_annotations(tree, _check_ann)
    return list(dict.fromkeys(issues))


def source_names(tree: ast.Module) -> Set[str]:
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.alias):
            names.add(n.asname or n.name.split(".")[0])
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            names.update(n.names)
        elif isinstance(ident := getattr(n, "arg", None) or getattr(n, "name", None), str):
            names.add(ident)
    return names


def _allocate_typing_alias(tree: ast.Module, reserved_names: Iterable[str]) -> str:
    used = source_names(tree).union(reserved_names)
    cand, suffix = _DEFAULT_TYPING_ALIAS, 1
    while any(name in used for name in (cand, cand + "_Literal", cand + "_Annotated")):
        cand, suffix = f"{_DEFAULT_TYPING_ALIAS}_{suffix}", suffix + 1
    return cand


def _flatten_bitor(node: ast.BinOp) -> List[ast.expr]:
    l = _flatten_bitor(node.left) if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.BitOr) else [node.left]
    r = _flatten_bitor(node.right) if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.BitOr) else [node.right]
    return l + r


def _rewrite_annotations_in_tree(tree: ast.Module, *, rewrite_pep585: bool, rewrite_pep604: bool, handle_deferred: bool, reserved_names: Iterable[str] = ()) -> Tuple[bool, List[str]]:
    alias = _allocate_typing_alias(tree, reserved_names)
    qualified = {}
    tc_only = ((_collect_bindings(tree.body, include_tc=True)[0] - _collect_bindings(tree.body, include_tc=False)[0]) - _BUILTIN_NAMES - _BUNDLE_RUNTIME_GLOBALS) if handle_deferred else set()
    changed, used_typing, diagnostics = False, False, []

    def _visit_annotation(owner: ast.AST, field_name: str, view: _ScopeFrame) -> None:
        def _tx(expr: ast.expr, *, non_bare: bool = False) -> ast.expr:
            nonlocal changed, used_typing
            if isinstance(expr, ast.Subscript):
                kind = _special_form_kind(expr.value, view)
                if (kind in _SPECIAL_FORMS and isinstance(expr.value, ast.Attribute)
                        and view.symbols.get(expr.value.value.id) == "typing"
                        and rewrite_pep585 and rewrite_pep604):
                    _tx(expr.value, non_bare=True)
                    qualified[kind] = f"{alias}_{kind}"
                    expr.value = ast.copy_location(ast.Name(id=qualified[kind], ctx=ast.Load()), expr.value)
                    changed = True
                if handle_deferred and kind in {"Literal", "Annotated", "value"}:
                    values = expr.slice.elts[1:] if kind == "Annotated" and isinstance(expr.slice, ast.Tuple) else [expr.slice]
                    for value in values:
                        for ref in ast.walk(value):
                            if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load):
                                _tx(ref, non_bare=True)
                if kind == "ambiguous":
                    expr.value = _tx(expr.value, non_bare=True)
                    if rewrite_pep604 and _has_bitor(expr.slice):
                        diagnostics.append(
                            f"line {expr.lineno}: ambiguous annotation alias '{ast.unparse(expr.value)}' "
                            "across conditional branches cannot be safely lowered with '|'"
                        )
                    return expr
                if kind in {"Literal", "value"}:
                    expr.value = _tx(expr.value, non_bare=True)
                    return expr
                if kind == "Annotated":
                    expr.value = _tx(expr.value, non_bare=True)
                    if isinstance(expr.slice, ast.Tuple) and expr.slice.elts:
                        expr.slice.elts[0] = _tx(expr.slice.elts[0])
                    elif not isinstance(expr.slice, ast.Tuple):
                        expr.slice = _tx(expr.slice)
                    return expr
                if rewrite_pep585 and isinstance(expr.value, ast.Name) and expr.value.id in _PEP585_BUILTINS and expr.value.id not in view.bound:
                    expr.value = ast.copy_location(ast.Attribute(value=ast.Name(id=alias, ctx=ast.Load()), attr=_PEP585_BUILTINS[expr.value.id], ctx=ast.Load()), expr.value)
                    changed = used_typing = True
                else:
                    expr.value = _tx(expr.value, non_bare=True)
                expr.slice = _tx(expr.slice)
                return expr
            if rewrite_pep604 and isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                parts = [_tx(p) for p in _flatten_bitor(expr)]
                changed = used_typing = True
                return ast.copy_location(ast.Subscript(value=ast.Attribute(value=ast.Name(id=alias, ctx=ast.Load()), attr="Union", ctx=ast.Load()), slice=ast.Tuple(elts=parts, ctx=ast.Load()), ctx=ast.Load()), expr)
            if isinstance(expr, ast.Name):
                if handle_deferred and expr.id not in qualified.values() and expr.id not in view.available_now:
                    if expr.id in tc_only:
                        diagnostics.append(f"line {expr.lineno}: deferred annotation references TYPE_CHECKING-only symbol '{expr.id}' unavailable in Python 3.6")
                    elif expr.id in view.defined_later and not non_bare:
                        changed = True
                        return ast.copy_location(ast.Constant(value=expr.id), expr)
                    else:
                        msg = "deferred forward reference '{}' in complex annotation cannot be lowered unambiguously for Python 3.6" if expr.id in view.defined_later else "deferred annotation references unresolved symbol '{}' without 'from __future__ import annotations'"
                        diagnostics.append(f"line {expr.lineno}: " + msg.format(expr.id))
                return expr
            strict_child = isinstance(expr, (ast.Attribute, ast.BinOp, ast.UnaryOp))
            for fname, val in ast.iter_fields(expr):
                cnb = strict_child or (isinstance(expr, ast.Call) and fname == "func")
                if isinstance(val, ast.expr):
                    setattr(expr, fname, _tx(val, non_bare=cnb))
                elif isinstance(val, list):
                    for i, item in enumerate(val):
                        if isinstance(item, ast.expr):
                            val[i] = _tx(item, non_bare=cnb)
                        elif isinstance(item, ast.keyword):
                            item.value = _tx(item.value)
            return expr
        setattr(owner, field_name, _tx(getattr(owner, field_name)))

    _walk_scoped_annotations(tree, _visit_annotation)
    if used_typing or qualified:
        idx = 1 if ast.get_docstring(tree) is not None else 0
        while idx < len(tree.body) and isinstance(tree.body[idx], ast.ImportFrom) and tree.body[idx].level == 0 and tree.body[idx].module == "__future__":
            idx += 1
        if used_typing:
            tree.body.insert(idx, ast.Import(names=[ast.alias(name="typing", asname=alias)]))
        for kind in sorted(qualified):
            item = ast.alias(name=kind, asname=qualified[kind])
            tree.body.insert(idx, ast.ImportFrom(module="typing", names=[item], level=0))
    return changed, diagnostics


def _rewrite_pandas_compat_tree(tree: ast.AST, *, rewrite_sort: bool, rewrite_numpy: bool) -> bool:
    changed = False

    class _PandasTransformer(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            nonlocal changed
            self.generic_visit(node)
            if rewrite_sort and isinstance(node.func, ast.Attribute) and node.func.attr in {
                "sort_values", "sort_index", "sort", "argsort",
            }:
                for kw in node.keywords:
                    if kw.arg == "kind" and isinstance(kw.value, ast.Constant) and type(kw.value.value) is str and kw.value.value == "stable":
                        kw.value, changed = ast.copy_location(ast.Constant(value="mergesort"), kw.value), True
            if not (rewrite_numpy and isinstance(node.func, ast.Attribute) and node.func.attr == "to_numpy"):
                return node
            if any(isinstance(a, ast.Starred) for a in node.args) or len(node.args) > 2 or any(kw.arg not in {"dtype", "copy"} for kw in node.keywords):
                return node
            params = dict(zip(("dtype", "copy"), node.args))
            if any(kw.arg in params or kw.arg is None for kw in node.keywords):
                return node
            changed = True
            if not node.args and not node.keywords:
                return ast.copy_location(ast.Attribute(value=node.func.value, attr="values", ctx=ast.Load()), node)
            # Bind the receiver and arguments once in source order before reading values.
            convert = ast.parse(
                "lambda obj, dtype=None, copy=False: obj.values.astype(dtype, copy=copy) "
                "if dtype is not None else (obj.values.copy() if copy else obj.values)",
                mode="eval",
            ).body
            node.args.insert(0, node.func.value)
            node.func = convert
            return node

    _PandasTransformer().visit(tree)
    return changed


def _collect_ast_py36_issues(tree: ast.AST, *, include_annotations: bool = True) -> List[str]:
    issues = [f"line {ln}: 'from __future__ import annotations' requires Python 3.7+"] if (ln := has_future_annotations(tree)) is not None else []
    rules = (
        (getattr(ast, "Match", None), "match/case syntax is not supported in Python 3.6"),
        (ast.NamedExpr, "walrus operator ':=' is not supported in Python 3.6"),
        (getattr(ast, "TypeAlias", None), "PEP 695 type alias 'type ... = ...' is not supported in Python 3.6"),
        (getattr(ast, "TryStar", None), "exception groups 'except*' are not supported in Python 3.6"),
    )
    for n in ast.walk(tree):
        issues.extend(f"line {n.lineno}: {msg}" for cls, msg in rules if cls is not None and isinstance(n, cls))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and getattr(n.args, "posonlyargs", None):
            issues.append(f"line {n.lineno}: positional-only parameters '/' are not supported in Python 3.6")
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and getattr(n, "type_params", None):
            issues.append(f"line {n.lineno}: PEP 695 type parameters are not supported in Python 3.6")
    if include_annotations:
        _walk_scoped_annotations(tree, lambda o, f, v: issues.extend(
            f"line {p.lineno}: PEP 585 generic '{p.value.id}[...]' requires Python 3.9+"
            for p in _iter_type_subexpressions(getattr(o, f), v)
            if isinstance(p, ast.Subscript) and isinstance(p.value, ast.Name) and p.value.id in _PEP585_BUILTINS and p.value.id not in v.bound
        ))
        issues.extend(f"line {p.lineno}: PEP 604 union '|' in annotation requires Python 3.10+" for p in iter_pep604_union_nodes(tree))
        issues.extend(iter_ambiguous_annotation_issues(tree))
    return list(dict.fromkeys(issues))


def _rewrite_source(source_code: str, fn: Callable[[ast.Module], bool]) -> str:
    tree = ast.parse(source_code)
    return ast.unparse(ast.fix_missing_locations(tree)) if fn(tree) else source_code

def rewrite_pep585_generics(source_code: str) -> str:
    return _rewrite_source(source_code, lambda t: _rewrite_annotations_in_tree(t, rewrite_pep585=True, rewrite_pep604=False, handle_deferred=False)[0])

def rewrite_pep604_union(source_code: str) -> str:
    return source_code if "|" not in source_code else _rewrite_source(source_code, lambda t: _rewrite_annotations_in_tree(t, rewrite_pep585=False, rewrite_pep604=True, handle_deferred=False)[0])

def rewrite_sort_kind_stable(source_code: str) -> str:
    return _rewrite_source(source_code, lambda t: _rewrite_pandas_compat_tree(t, rewrite_sort=True, rewrite_numpy=False))

def rewrite_to_numpy(source_code: str) -> str:
    return _rewrite_source(source_code, lambda t: _rewrite_pandas_compat_tree(t, rewrite_sort=False, rewrite_numpy=True))

def detect_unsupported_syntax(source_code: str) -> List[str]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return [f"line {exc.lineno}: syntax error: {exc.msg}"]
    issues = _collect_ast_py36_issues(tree, include_annotations=True)
    try:
        ast.parse(source_code, feature_version=(3, 6))
    except SyntaxError as exc:
        if not any(item.startswith(f"line {exc.lineno}:") for item in issues):
            issues.append(f"line {exc.lineno}: Python 3.6 syntax error: {exc.msg}")
    return issues

def _legacy_typing_imports(tree: ast.Module) -> bool:
    """Fallback only for missing forms, without changing the shared typing module."""
    changed = False

    class Imports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            nonlocal changed
            if node.module != "typing" or node.level or not any(a.name in _SPECIAL_FORMS for a in node.names):
                return node
            changed = True
            result = []
            for item in node.names:
                if item.name not in _SPECIAL_FORMS:
                    result.append(ast.ImportFrom(module="typing", names=[item], level=0))
                    continue
                name = item.asname or item.name
                result.extend(ast.parse(f"""
try:
    from typing import {item.name} as {name}
except ImportError:
    class {name}:
        def __getitem__(self, args):
            import types
            from builtins import dict, tuple, type
            args = args if isinstance(args, tuple) else (args,)
            if {item.name == 'Annotated'}:
                return type('Annotated', (), dict(__origin__=args[0], __metadata__=args[1:], __args__=args[:1]))
            if hasattr(types, 'GenericAlias'):
                return types.GenericAlias(self, args)
            return type('Literal', (), dict(__origin__=self, __args__=args))
    {name} = {name}()
""").body)
            return result

    Imports().visit(tree)
    return changed


def apply_py36_fixes(source_code: str, *, reserved_names: Iterable[str] = ()) -> Tuple[str, List[str]]:
    """Apply AST-based Python 3.6 & legacy pandas lowering and return ``(code, diagnostics)``."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return source_code, [f"line {exc.lineno}: syntax error: {exc.msg}"]
    syntax_issues = [m for m in _collect_ast_py36_issues(tree, include_annotations=False) if "'from __future__ import annotations'" not in m]
    had_future, new_body = False, []
    for s in tree.body:
        if isinstance(s, ast.ImportFrom) and s.level == 0 and s.module == "__future__" and any(a.name == "annotations" for a in s.names):
            had_future = True
            s.names = [a for a in s.names if a.name != "annotations"]
            if s.names:
                new_body.append(s)
        else:
            new_body.append(s)
    if had_future:
        tree.body = new_body
    ann_changed, deferred_issues = _rewrite_annotations_in_tree(tree, rewrite_pep585=True, rewrite_pep604=True, handle_deferred=had_future, reserved_names=reserved_names)
    pandas_changed = _rewrite_pandas_compat_tree(tree, rewrite_sort=True, rewrite_numpy=True)
    imports_changed = _legacy_typing_imports(tree)
    text = ast.unparse(ast.fix_missing_locations(tree)) if (imports_changed or had_future or ann_changed or pandas_changed) else source_code
    issues = list(dict.fromkeys([*deferred_issues, *syntax_issues]))
    try:
        ast.parse(text, feature_version=(3, 6))
    except SyntaxError as exc:
        if not issues:
            issues.append(f"line {exc.lineno}: Python 3.6 syntax error: {exc.msg}")
    return text, issues
