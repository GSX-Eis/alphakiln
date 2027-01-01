from __future__ import annotations

import ast
from dataclasses import dataclass
import symtable
from typing import Callable, Collection, Iterator

_CONTROL_FLOW_NODES: tuple[type[ast.AST], ...] = (
    ast.If, ast.Try, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith,
    *((ast.Match,) if hasattr(ast, "Match") else ()),
    *((ast.TryStar,) if hasattr(ast, "TryStar") else ()),
)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def extract_target_names(node: ast.AST, *, include_dunder: bool = False) -> Iterator[str]:
    """Yield bare variable names bound or deleted by an assignment/delete target.

    Recursively unpacks ``Tuple``, ``List``, and ``Starred`` targets while
    ignoring attribute and subscript targets (which mutate existing objects
    rather than introducing new bindings).
    """
    if isinstance(node, ast.Name):
        if include_dunder or not _is_dunder(node.id):
            yield node.id
    elif isinstance(node, ast.Starred):
        yield from extract_target_names(node.value, include_dunder=include_dunder)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            yield from extract_target_names(item, include_dunder=include_dunder)


def _iter_arg_outer_exprs(arguments: ast.arguments) -> Iterator[ast.AST]:
    all_args = [*getattr(arguments, "posonlyargs", ()), *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg is not None:
        all_args.append(arguments.vararg)
    if arguments.kwarg is not None:
        all_args.append(arguments.kwarg)
    for argument in all_args:
        if argument.annotation is not None:
            yield argument.annotation
    yield from arguments.defaults
    for default in arguments.kw_defaults:
        if default is not None:
            yield default


def _collect_module_named_exprs(node: ast.AST) -> Iterator[str]:
    """Yield target names of ``NamedExpr`` evaluated in module scope."""
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.NamedExpr):
            yield from extract_target_names(cur.target)
            stack.append(cur.value)
        elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend(cur.decorator_list)
            stack.extend(_iter_arg_outer_exprs(cur.args))
            if cur.returns is not None:
                stack.append(cur.returns)
        elif isinstance(cur, ast.ClassDef):
            stack.extend(cur.decorator_list)
            stack.extend(cur.bases)
            stack.extend(kw.value for kw in cur.keywords)
        elif isinstance(cur, ast.Lambda):
            stack.extend(_iter_arg_outer_exprs(cur.args))
        else:
            stack.extend(ast.iter_child_nodes(cur))


def _collect_global_written_bindings(
    tree: ast.Module,
    root_scope: symtable.SymbolTable | None,
    *,
    include_imports: bool = True,
) -> set[str]:
    """Collect module names written only via ``global`` declarations in nested scopes."""
    top = root_scope or symtable.symtable(ast.unparse(tree), "<factor>", "exec")
    written: set[str] = set()
    stack = list(top.get_children())
    while stack:
        scope = stack.pop()
        for symbol in scope.get_symbols():
            name = symbol.get_name()
            if (
                symbol.is_declared_global()
                and (symbol.is_assigned() or (include_imports and symbol.is_imported()))
                and not _is_dunder(name)
            ):
                written.add(name)
        stack.extend(scope.get_children())
    return written


@dataclass(frozen=True)
class ModuleSymbolTable:
    """Unified top-level symbol classification for a factor module."""

    public_classes: frozenset[str]
    isolated_symbols: frozenset[str]
    imported_bindings: frozenset[str]
    isolated_classes: frozenset[str] = frozenset()


def _collect_factor_base_classes(tree: ast.Module) -> set[str]:
    """Identify top-level classes inheriting (directly or transitively) from FactorBase."""
    base_names = {"FactorBase"} | {
        alias.asname or alias.name
        for node in tree.body if isinstance(node, ast.ImportFrom)
        for alias in node.names if alias.name == "FactorBase"
    }
    top_classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    public: set[str] = set()
    changed = True
    while changed:
        changed = False
        for cls in top_classes:
            if cls.name not in public and any(
                (isinstance(b, ast.Name) and (b.id in base_names or b.id in public))
                or (isinstance(b, ast.Attribute) and b.attr == "FactorBase")
                for b in cls.bases
            ):
                public.add(cls.name)
                changed = True
    return public


def collect_module_symbol_table(
    tree: ast.Module,
    *,
    preserved_classes: Collection[str] = (),
    root_scope: symtable.SymbolTable | None = None,
) -> ModuleSymbolTable:
    """Build the unified top-level symbol table for *tree*."""
    preserved = frozenset(preserved_classes) | _collect_factor_base_classes(tree)
    public_classes: set[str] = set()
    isolated: set[str] = set()
    isolated_classes: set[str] = set()
    imported: set[str] = set()
    deleted: set[str] = set()

    for sub_node in tree.body:
        if isinstance(sub_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            isolated.add(sub_node.name)
        elif isinstance(sub_node, ast.ClassDef):
            if sub_node.name in preserved:
                public_classes.add(sub_node.name)
            else:
                isolated.add(sub_node.name)
                isolated_classes.add(sub_node.name)
        elif isinstance(sub_node, ast.Assign):
            for target in sub_node.targets:
                isolated.update(extract_target_names(target))
        elif isinstance(sub_node, (ast.AnnAssign, ast.AugAssign)):
            isolated.update(extract_target_names(sub_node.target))
        elif isinstance(sub_node, ast.Delete):
            for target in sub_node.targets:
                deleted.update(extract_target_names(target))
        elif isinstance(sub_node, ast.Import):
            for alias in sub_node.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(sub_node, ast.ImportFrom):
            for alias in sub_node.names:
                if alias.name != "*":
                    imported.add(alias.asname or alias.name)

        if not isinstance(sub_node, _CONTROL_FLOW_NODES):
            isolated.update(_collect_module_named_exprs(sub_node))

    isolated.update(deleted & imported)
    isolated.update(_collect_global_written_bindings(tree, root_scope))
    isolated.difference_update(public_classes)
    isolated_classes.difference_update(public_classes)

    return ModuleSymbolTable(
        public_classes=frozenset(public_classes),
        isolated_symbols=frozenset(isolated),
        imported_bindings=frozenset(imported),
        isolated_classes=frozenset(isolated_classes),
    )


def _walk_block_bindings(
    roots: Collection[ast.AST],
    *,
    on_binding: Callable[[str], None],
    on_delete: Callable[[str], None],
    on_def: Callable[[str], None],
) -> None:
    """Inspect bindings and deletes in a statement block without entering nested bodies."""
    stack: list[ast.AST] = list(roots)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            on_def(cur.name)
            stack.extend(cur.decorator_list)
            stack.extend(_iter_arg_outer_exprs(cur.args))
            if cur.returns is not None:
                stack.append(cur.returns)
            continue
        if isinstance(cur, ast.ClassDef):
            on_def(cur.name)
            stack.extend(cur.decorator_list)
            stack.extend(cur.bases)
            stack.extend(kw.value for kw in cur.keywords)
            continue
        if isinstance(cur, ast.Lambda):
            stack.extend(_iter_arg_outer_exprs(cur.args))
            continue
        if isinstance(cur, ast.Assign):
            for target in cur.targets:
                for name in extract_target_names(target):
                    on_binding(name)
        elif isinstance(cur, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor)):
            for name in extract_target_names(cur.target):
                on_binding(name)
        elif isinstance(cur, ast.Delete):
            for target in cur.targets:
                for name in extract_target_names(target):
                    on_delete(name)
        elif isinstance(cur, (ast.With, ast.AsyncWith)):
            for item in cur.items:
                if item.optional_vars is not None:
                    for name in extract_target_names(item.optional_vars):
                        on_binding(name)
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            on_binding(cur.name)
        elif isinstance(cur, ast.Import):
            for alias in cur.names:
                on_binding(alias.asname or alias.name.split(".")[0])
        elif isinstance(cur, ast.ImportFrom):
            for alias in cur.names:
                on_binding(alias.asname or alias.name)
        elif hasattr(ast, "MatchAs") and isinstance(cur, (ast.MatchAs, ast.MatchStar)) and cur.name:
            on_binding(cur.name)
        elif hasattr(ast, "MatchMapping") and isinstance(cur, ast.MatchMapping) and cur.rest:
            on_binding(cur.rest)
        stack.extend(ast.iter_child_nodes(cur))


class ASTPrefixer(ast.NodeTransformer):
    """
    Traverses a Python AST to add a unique prefix to top-level symbols and
    their corresponding references within the same AST.

    This prevents name collisions when multiple factor files containing helper
    functions, internal helper classes, or generated constants with identical
    names are bundled into a single script.
    """
    def __init__(
        self,
        prefix: str,
        source_code: str | None = None,
        *,
        preserved_classes: Collection[str] | None = None,
        reserved_names: Collection[str] | None = None,
    ):
        if not prefix or not prefix.isidentifier():
            raise ValueError("Prefix must be a valid Python identifier.")
        self.prefix = prefix
        self._preserved_classes: frozenset[str] = (
            frozenset({prefix}) if preserved_classes is None else frozenset(preserved_classes)
        )
        self._reserved_names: frozenset[str] = frozenset(reserved_names or ())
        self.symbol_table = ModuleSymbolTable(frozenset(), frozenset(), frozenset())
        self._top_level_symbols: set[str] = set()
        self._rename_map: dict[str, str] = {}
        self._scope_stack: list[symtable.SymbolTable] = []
        self._consumed_child_indices: list[set[int]] = []
        self._original_scope_names: dict[int, str] = {}
        self._comprehension_locals: list[set[str]] = []
        if source_code is not None:
            self._scope_stack.append(symtable.symtable(source_code, "<factor>", "exec"))
            self._consumed_child_indices.append(set())

    def _prefixed(self, name: str) -> str:
        return self._rename_map.get(name, f"{self.prefix}_{name}")

    def _build_rename_map(self, tree: ast.Module) -> dict[str, str]:
        used = set(self._reserved_names) | set(self.symbol_table.public_classes) | (
            self.symbol_table.imported_bindings - self._top_level_symbols
        )
        for node in ast.walk(tree):
            ident = node.id if isinstance(node, ast.Name) else (
                node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else None
            )
            if ident is not None and ident not in self._top_level_symbols:
                used.add(ident)
        rename_map: dict[str, str] = {}
        for name in sorted(self._top_level_symbols):
            base = f"_ak_cls_{self.prefix}_{name}" if name in self.symbol_table.isolated_classes else f"{self.prefix}_{name}"
            candidate, suffix = base, 1
            while candidate in used:
                candidate, suffix = f"{base}_{suffix}", suffix + 1
            used.add(candidate)
            rename_map[name] = candidate
        return rename_map

    @staticmethod
    def _target_names(node: ast.AST) -> Iterator[str]:
        """Yield module names bound or deleted by an assignment/delete target."""
        return extract_target_names(node)

    def _scope_name(self, node: ast.AST) -> str | None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return self._original_scope_names.get(id(node), node.name)
        if isinstance(node, ast.Lambda):
            return "lambda"
        if isinstance(node, ast.ListComp):
            return "listcomp"
        if isinstance(node, ast.SetComp):
            return "setcomp"
        if isinstance(node, ast.DictComp):
            return "dictcomp"
        if isinstance(node, ast.GeneratorExp):
            return "genexpr"
        return None

    def _child_scope_entry(self, node: ast.AST) -> tuple[int, symtable.SymbolTable] | None:
        if not self._scope_stack:
            return None
        expected_type = "class" if isinstance(node, ast.ClassDef) else "function"
        expected_name = self._scope_name(node)
        consumed = self._consumed_child_indices[-1]
        for idx, child in enumerate(self._scope_stack[-1].get_children()):
            if (
                idx not in consumed
                and child.get_type() == expected_type
                and child.get_lineno() == node.lineno
                and child.get_name() == expected_name
            ):
                return idx, child
        return None

    def _child_scope(self, node: ast.AST):
        entry = self._child_scope_entry(node)
        return entry[1] if entry is not None else None

    def _push_scope(self, node: ast.AST):
        entry = self._child_scope_entry(node)
        if self._scope_stack and entry is None:
            raise ValueError(
                "unable to determine lexical scope for namespace isolation at "
                f"line {getattr(node, 'lineno', '?')}"
            )
        if entry is not None:
            idx, child_scope = entry
            self._consumed_child_indices[-1].add(idx)
            self._scope_stack.append(child_scope)
            self._consumed_child_indices.append(set())
            return child_scope
        return None

    def _pop_scope(self, child_scope) -> None:
        if child_scope is not None:
            self._scope_stack.pop()
            self._consumed_child_indices.pop()

    def _visit_arguments_in_outer_scope(self, arguments: ast.arguments) -> None:
        """Visit defaults/annotations where Python evaluates them: outer scope."""
        all_args = [*getattr(arguments, "posonlyargs", []), *arguments.args, *arguments.kwonlyargs]
        if arguments.vararg is not None:
            all_args.append(arguments.vararg)
        if arguments.kwarg is not None:
            all_args.append(arguments.kwarg)
        for argument in all_args:
            if argument.annotation is not None:
                argument.annotation = self.visit(argument.annotation)
        arguments.defaults = [self.visit(default) for default in arguments.defaults]
        arguments.kw_defaults = [
            self.visit(default) if default is not None else None
            for default in arguments.kw_defaults
        ]

    def _visit_function_definition(self, node):
        # Decorators, annotations, and default values are evaluated before the
        # function enters its lexical scope. Visiting them under that scope
        # would corrupt ``def f(offset=offset)`` when ``offset`` is a module
        # binding that gets prefixed.
        node.decorator_list = [self.visit(decorator) for decorator in node.decorator_list]
        self._visit_arguments_in_outer_scope(node.args)
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        if self._should_rename_name(node.name, ast.Store()):
            self._original_scope_names[id(node)] = node.name
            node.name = self._prefixed(node.name)
        child_scope = self._push_scope(node)
        try:
            node.body = [self.visit(statement) for statement in node.body]
        finally:
            self._pop_scope(child_scope)
        return node

    def _visit_lambda(self, node: ast.Lambda) -> ast.Lambda:
        self._visit_arguments_in_outer_scope(node.args)
        child_scope = self._push_scope(node)
        try:
            node.body = self.visit(node.body)
        finally:
            self._pop_scope(child_scope)
        return node

    def _visit_comprehension_scope(self, node):
        # The first iterable is evaluated by the outer scope. Every target,
        # filter, and subsequent iterable belongs to the comprehension scope.
        if not node.generators:
            return node
        first = node.generators[0]
        first.iter = self.visit(first.iter)
        # Python 3.12+ inlines list/set/dict comprehensions in the symbol table,
        # while their iteration variables still have an isolated lexical scope.
        inlined = (not isinstance(node, ast.GeneratorExp)
                   and self._scope_stack and self._child_scope(node) is None)
        child_scope = None if inlined else self._push_scope(node)
        self._comprehension_locals.append({
            name for generator in node.generators
            for name in extract_target_names(generator.target, include_dunder=True)
        })
        try:
            first.target = self.visit(first.target)
            first.ifs = [self.visit(condition) for condition in first.ifs]
            for generator in node.generators[1:]:
                generator.target = self.visit(generator.target)
                generator.iter = self.visit(generator.iter)
                generator.ifs = [self.visit(condition) for condition in generator.ifs]
            if isinstance(node, ast.DictComp):
                node.key = self.visit(node.key)
                node.value = self.visit(node.value)
            else:
                node.elt = self.visit(node.elt)
        finally:
            self._comprehension_locals.pop()
            self._pop_scope(child_scope)
        return node

    def _should_rename_name(self, name: str, ctx: ast.expr_context) -> bool:
        if name not in self._top_level_symbols:
            return False
        if any(name in names for names in self._comprehension_locals):
            return False
        if not self._scope_stack:
            return True
        scope = self._scope_stack[-1]
        scope_type = scope.get_type()
        if scope_type == "module":
            return True
        try:
            symbol = scope.lookup(name)
        except KeyError:
            return isinstance(ctx, ast.Load)
        if symbol.is_declared_global():
            return True
        if isinstance(ctx, ast.Load):
            if scope_type == "class":
                # _unsupported_class_binding already rejected class attributes
                # shadowing isolated symbols; ignore Python 3.12's inlined
                # comprehension is_local() leakage in class scopes.
                return not symbol.is_free()
            return not (symbol.is_local() or symbol.is_free())
        return False

    def _unsupported_control_flow_binding(self, node: ast.AST) -> tuple[str, str] | None:
        """Find unsupported bindings or unisolated deletes in module control flow."""
        names: set[str] = set()
        isolated = self._top_level_symbols

        def on_delete(name: str) -> None:
            if name not in isolated:
                names.add(name)

        _walk_block_bindings([node], on_binding=names.add, on_delete=on_delete, on_def=names.add)
        if names:
            return type(node).__name__, sorted(names)[0]
        return None

    def _unsupported_class_binding(
        self,
        node: ast.ClassDef,
        class_scope: symtable.SymbolTable | None,
    ) -> str | None:
        """Reject class attributes that shadow a renamed module binding.

        Class-body lookup is execution-order dependent: both ``offset =
        offset`` and ``value = offset; offset = 20`` can read the module
        binding before the class attribute exists.  A symbol table alone does
        not preserve that distinction, so reject the ambiguous construct.
        """
        conflicts: set[str] = set()
        isolated = self._top_level_symbols

        def _is_declared_global(name: str) -> bool:
            if class_scope is None:
                return False
            try:
                return class_scope.lookup(name).is_declared_global()
            except KeyError:
                return False

        def _is_referenced(name: str) -> bool:
            if class_scope is None:
                return True
            try:
                return class_scope.lookup(name).is_referenced()
            except KeyError:
                return False

        def record(name: str) -> None:
            if name in isolated and not _is_declared_global(name):
                conflicts.add(name)

        def record_def(name: str) -> None:
            if _is_referenced(name):
                record(name)

        _walk_block_bindings(node.body, on_binding=record, on_delete=record, on_def=record_def)
        return sorted(conflicts)[0] if conflicts else None

    def visit_Module(self, node: ast.Module) -> ast.Module:
        """
        Build the unified top-level symbol table, enforce control-flow
        isolation boundaries, allocate collision-free isolated names, and
        rewrite all symbol definitions/imports/references/stores/deletes.
        """
        root_scope = self._scope_stack[0] if self._scope_stack else None
        self.symbol_table = collect_module_symbol_table(
            node, preserved_classes=self._preserved_classes, root_scope=root_scope,
        )
        self._top_level_symbols = set(self.symbol_table.isolated_symbols)
        self._rename_map = self._build_rename_map(node)
        for sub_node in node.body:
            if isinstance(sub_node, _CONTROL_FLOW_NODES):
                unsupported = self._unsupported_control_flow_binding(sub_node)
                if unsupported is not None:
                    kind, name = unsupported
                    raise ValueError(f"unsupported_module_binding_in_control_flow: {name} ({kind})")
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._visit_function_definition(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._visit_function_definition(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.decorator_list = [self.visit(decorator) for decorator in node.decorator_list]
        node.bases = [self.visit(base) for base in node.bases]
        for keyword in node.keywords:
            keyword.value = self.visit(keyword.value)
        if self._should_rename_name(node.name, ast.Store()):
            self._original_scope_names[id(node)] = node.name
            node.name = self._prefixed(node.name)
        child_scope = self._push_scope(node)
        try:
            unsupported = self._unsupported_class_binding(node, child_scope)
            if unsupported is not None:
                raise ValueError(
                    f"unsupported_class_binding_for_namespace_isolation: {unsupported}"
                )
            node.body = [self.visit(statement) for statement in node.body]
        finally:
            self._pop_scope(child_scope)
        return node

    def visit_Import(self, node: ast.Import) -> ast.Import:
        for alias in node.names:
            local_name = alias.asname or alias.name.split(".")[0]
            if self._should_rename_name(local_name, ast.Store()):
                if alias.asname is None and "." in alias.name:
                    raise ValueError(f"unsupported_dotted_import_rebinding: {local_name}")
                alias.asname = self._prefixed(local_name)
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        for alias in node.names:
            if alias.name == "*":
                continue
            local_name = alias.asname or alias.name
            if self._should_rename_name(local_name, ast.Store()):
                alias.asname = self._prefixed(local_name)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
        if node.name and self._should_rename_name(node.name, ast.Store()):
            node.name = self._prefixed(node.name)
        return self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        return self._visit_lambda(node)

    def visit_ListComp(self, node: ast.ListComp) -> ast.ListComp:
        return self._visit_comprehension_scope(node)

    def visit_SetComp(self, node: ast.SetComp) -> ast.SetComp:
        return self._visit_comprehension_scope(node)

    def visit_DictComp(self, node: ast.DictComp) -> ast.DictComp:
        return self._visit_comprehension_scope(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.GeneratorExp:
        return self._visit_comprehension_scope(node)

    def visit_Global(self, node: ast.Global) -> ast.Global:
        node.names = [
            self._prefixed(name) if name in self._top_level_symbols else name
            for name in node.names
        ]
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if self._should_rename_name(node.id, node.ctx):
            node.id = self._prefixed(node.id)
        return node

def rename_top_level_functions(
    source_code: str,
    prefix: str,
    *,
    preserved_classes: Collection[str] | None = None,
    reserved_names: Collection[str] | None = None,
) -> str:
    """
    Parses Python source code, renames top-level functions, internal helper
    classes, and module bindings along with their references/stores/deletes
    using *prefix*, and returns the modified source.

    Args:
        source_code: The Python source code to transform.
        prefix: The unique prefix to add to isolated module symbols.
        preserved_classes: Top-level class names to leave unprefixed as public
            entry classes. Defaults to ``{prefix}`` plus ``FactorBase``
            subclasses.
        reserved_names: Additional names that isolated symbols must not collide
            with.

    Returns:
        The transformed Python source code.
    """
    if not prefix:
        return source_code
        
    tree = ast.parse(source_code)
    transformer = ASTPrefixer(
        prefix,
        source_code,
        preserved_classes=preserved_classes,
        reserved_names=reserved_names,
    )
    transformed_tree = transformer.visit(tree)
    ast.fix_missing_locations(transformed_tree)
    # The unparse function was added in Python 3.9. Generated source is
    # normalized for the cloud's Python version by the caller afterwards.
    return ast.unparse(transformed_tree)
