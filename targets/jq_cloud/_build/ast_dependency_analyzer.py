import ast
from typing import Any, Set, Dict, Optional


def parse_python_to_ast(source_code: str) -> ast.AST:
    """Parse Python source to AST and return the root node."""
    return ast.parse(source_code)


def _string_literal(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def extract_required_fields_decl(cls_node: ast.ClassDef, tree: Optional[ast.AST] = None) -> Set[str]:
    """Extract REQUIRED_FIELDS set from class body (Assign/AnnAssign, fail-closed on non-literals)."""
    _, cls_own, _ = _build_class_bindings(tree, cls_node)
    label = f"REQUIRED_FIELDS on {cls_node.name}"
    binding = _lookup_binding(cls_own, 'REQUIRED_FIELDS', label=label)
    if binding is None:
        return set()
    resolved, res_env = _resolve_binding(*binding, label=label)
    if isinstance(resolved, ast.Constant) and resolved.value is None:
        return set()
    if isinstance(resolved, (ast.Set, ast.List, ast.Tuple)):
        return set(_validate_ast_name_seq(resolved, res_env, label=label) or ())
    if isinstance(resolved, ast.Dict):
        fields: Set[str] = set()
        for key in resolved.keys:
            if key is None:
                raise ValueError(f"{label} cannot use dict unpacking")
            val = _eval_static_literal(key, res_env, label=label)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{label} keys must be non-empty strings, got {val!r}")
            fields.add(val)
        return fields
    raise ValueError(f"{label} must be a static literal list, tuple, set, dict, or None")


def _string_sequence(value: ast.AST, env: Optional[Dict[str, Any]] = None) -> Set[str]:
    values: Set[str] = set()
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        for item in value.elts:
            node = _resolve_binding(item, env)[0] if env is not None else item
            literal = _string_literal(node)
            if literal is not None:
                values.add(literal)
    return values


def _literal_value(value: ast.AST) -> Any:
    try:
        return ast.literal_eval(value)
    except Exception:
        return None


_AMBIGUOUS = object()
_CONTROL_FLOW_NODES = (
    ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith,
    *((ast.Match,) if hasattr(ast, 'Match') else ()),
    *((ast.TryStar,) if hasattr(ast, 'TryStar') else ()),
)
_NESTED_SCOPE_NODES = (
    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)


def _contains_node(root: ast.AST, target: ast.AST) -> bool:
    return any(sub is target for sub in ast.walk(root))


def _assigned_names_in_control_flow(node: ast.AST) -> Set[str]:
    names: Set[str] = set()
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(cur.name)
            continue
        if isinstance(cur, _NESTED_SCOPE_NODES):
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            names.add(cur.id)
        elif isinstance(cur, ast.Subscript) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            if isinstance(cur.value, ast.Name):
                names.add(cur.value.id)
        elif isinstance(cur, (ast.Import, ast.ImportFrom)):
            for alias in cur.names:
                names.add(alias.asname or alias.name.split('.')[0])
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            names.add(cur.name)
        elif hasattr(ast, 'MatchAs') and isinstance(cur, (ast.MatchAs, ast.MatchStar)) and cur.name:
            names.add(cur.name)
        elif hasattr(ast, 'MatchMapping') and isinstance(cur, ast.MatchMapping) and cur.rest:
            names.add(cur.rest)
        stack.extend(ast.iter_child_nodes(cur))
    return names


def _collect_scope_bindings(
    stmts: list[ast.stmt],
    base_env: Dict[str, Any],
    *,
    stop_at: Optional[ast.AST] = None,
    record_own: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    env = dict(base_env)

    def _bind(name: str, val: Any) -> None:
        env[name] = val
        if record_own is not None:
            record_own[name] = val

    def _delete(name: str) -> None:
        env.pop(name, None)
        if record_own is not None:
            record_own.pop(name, None)

    for stmt in stmts:
        if stop_at is not None and (stmt is stop_at or _contains_node(stmt, stop_at)):
            break
        if isinstance(stmt, ast.Assign):
            snap = dict(env)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    _bind(target.id, (stmt.value, snap))
                elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    _bind(target.value.id, _AMBIGUOUS)
                else:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            _bind(sub.id, _AMBIGUOUS)
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                _bind(stmt.target.id, (stmt.value, dict(env)))
            elif isinstance(stmt.target, ast.Subscript) and isinstance(stmt.target.value, ast.Name) and stmt.value is not None:
                _bind(stmt.target.value.id, _AMBIGUOUS)
        elif isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                _bind(stmt.target.id, _AMBIGUOUS)
            elif isinstance(stmt.target, ast.Subscript) and isinstance(stmt.target.value, ast.Name):
                _bind(stmt.target.value.id, _AMBIGUOUS)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    _delete(target.id)
                elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    _bind(target.value.id, _AMBIGUOUS)
        elif isinstance(stmt, _CONTROL_FLOW_NODES):
            for name in _assigned_names_in_control_flow(stmt):
                _bind(name, _AMBIGUOUS)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _delete(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                _delete(alias.asname or alias.name.split('.')[0])
    return env


def _build_class_bindings(
    tree: Optional[ast.AST], cls_node: ast.ClassDef
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    mod_env = (
        _collect_scope_bindings(list(getattr(tree, 'body', [])), {}, stop_at=cls_node)
        if tree is not None
        else {}
    )
    cls_own: Dict[str, Any] = {}
    cls_scope = _collect_scope_bindings(list(cls_node.body), mod_env, record_own=cls_own)
    return mod_env, cls_own, cls_scope


def _lookup_binding(
    env: Dict[str, Any], name: str, *, label: str
) -> Optional[tuple[ast.AST, Dict[str, Any]]]:
    if name not in env:
        return None
    bound = env[name]
    if bound is _AMBIGUOUS:
        raise ValueError(f"{label} is bound in control flow")
    return bound


def _lookup_class_or_module(
    cls_own: Dict[str, Any], mod_env: Dict[str, Any], name: str, *, label: str
) -> Optional[tuple[ast.AST, Dict[str, Any]]]:
    if name in cls_own:
        return _lookup_binding(cls_own, name, label=label)
    return _lookup_binding(mod_env, name, label=label)


def _resolve_binding(
    value: ast.AST, env: Dict[str, Any], *, label: str = "expression"
) -> tuple[ast.AST, Dict[str, Any]]:
    seen: Set[tuple[int, str]] = set()
    cur, cur_env = value, env
    while isinstance(cur, ast.Name) and cur.id in cur_env:
        key = (id(cur_env), cur.id)
        if key in seen:
            raise ValueError(f"{label} has cyclic binding for {cur.id!r}")
        seen.add(key)
        bound = cur_env[cur.id]
        if bound is _AMBIGUOUS:
            raise ValueError(f"{label} references control-flow-bound name {cur.id!r}")
        cur, cur_env = bound
    return cur, cur_env


_CONTRACT_FIELD_ORDER = ('lookback_sessions', 'price_scale_invariant', 'required_fields', 'required_tables')
_ALLOWED_CONTRACT_KEYS = frozenset(_CONTRACT_FIELD_ORDER)
_BARS_PER_SESSION = {'daily': 1, '1m': 240, '5m': 48, '15m': 16, '30m': 8, '60m': 4}
_FETCH_TABLE_FREQUENCIES = {'price_data_daily': 'daily', 'price_data_5m': '5m', 'price_data_1m': '1m'}


_SEQ_CONSTRUCTORS = {ast.Tuple: tuple, ast.List: list, ast.Set: set}


def _eval_static_literal(node: ast.AST, module_assigns: Dict[str, Any], *, label: str) -> Any:
    resolved, res_env = _resolve_binding(node, module_assigns, label=label)
    ctor = _SEQ_CONSTRUCTORS.get(type(resolved))
    if ctor is not None:
        if any(isinstance(elt, ast.Starred) for elt in resolved.elts):
            raise ValueError(f"{label} must be a static literal")
        return ctor(_eval_static_literal(elt, res_env, label=label) for elt in resolved.elts)
    if isinstance(resolved, ast.Dict):
        out: Dict[Any, Any] = {}
        for k_node, v_node in zip(resolved.keys, resolved.values):
            if k_node is None:
                raise ValueError(f"{label} must be a static literal")
            try:
                out[_eval_static_literal(k_node, res_env, label=label)] = _eval_static_literal(v_node, res_env, label=label)
            except TypeError as exc:
                raise ValueError(f"{label} must be a static literal") from exc
        return out
    try:
        return ast.literal_eval(resolved)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as exc:
        raise ValueError(f"{label} must be a static literal") from exc


def _validate_ast_int(value: Any, *, label: str, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{label} must be a {'non-negative' if allow_zero else 'positive'} integer, got {value!r}")
    return int(value)


def _validate_ast_name_seq(node: ast.AST, module_assigns: Dict[str, Any], *, label: str) -> Optional[tuple[str, ...]]:
    resolved, module_assigns = _resolve_binding(node, module_assigns, label=label)
    if isinstance(resolved, ast.Constant) and resolved.value is None:
        return None
    if not isinstance(resolved, (ast.List, ast.Tuple, ast.Set)):
        raise ValueError(f"{label} must be a list, tuple, set of nonempty strings, or None")
    if any(isinstance(elt, ast.Starred) for elt in resolved.elts):
        raise ValueError(f"{label} cannot use starred unpacking")
    items = []
    for elt in resolved.elts:
        val = _eval_static_literal(elt, module_assigns, label=label)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{label} entries must be nonempty strings, got {val!r}")
        items.append(val)
    return tuple(dict.fromkeys(items))


def _parse_factor_contract_expr(
    node: ast.AST, module_assigns: Dict[str, Any], *, class_name: str, contract_names: Set[str] = frozenset({'FactorContract'})
) -> Dict[str, Any]:
    resolved, module_assigns = _resolve_binding(node, module_assigns, label=f"FACTOR_CONTRACT on {class_name}")
    if isinstance(resolved, ast.Constant) and resolved.value is None:
        return {'lookback_sessions': None, 'required_fields': None}
    raw_nodes: Dict[str, ast.AST] = {}
    if isinstance(resolved, ast.Dict):
        for key_node, val_node in zip(resolved.keys, resolved.values):
            if key_node is None:
                raise ValueError(f"FACTOR_CONTRACT on {class_name} cannot use dict unpacking")
            key = _eval_static_literal(key_node, module_assigns, label=f"FACTOR_CONTRACT key on {class_name}")
            if not isinstance(key, str) or key not in _ALLOWED_CONTRACT_KEYS or key in raw_nodes:
                raise ValueError(f"Invalid or duplicate FactorContract key {key!r} on {class_name}")
            raw_nodes[key] = val_node
    elif isinstance(resolved, ast.Call) and (
        (isinstance(resolved.func, ast.Name) and resolved.func.id in contract_names)
        or (isinstance(resolved.func, ast.Attribute) and resolved.func.attr == 'FactorContract')
    ):
        if any(isinstance(arg, ast.Starred) for arg in resolved.args) or any(kw.arg is None for kw in resolved.keywords):
            raise ValueError(f"FACTOR_CONTRACT on {class_name} cannot use *args or **kwargs")
        if len(resolved.args) > len(_CONTRACT_FIELD_ORDER):
            raise ValueError(f"FACTOR_CONTRACT on {class_name} received too many positional arguments")
        for key, arg in zip(_CONTRACT_FIELD_ORDER, resolved.args):
            raw_nodes[key] = arg
        for kw in resolved.keywords:
            if kw.arg not in _ALLOWED_CONTRACT_KEYS or kw.arg in raw_nodes:
                raise ValueError(f"Invalid or duplicate FactorContract argument {kw.arg!r} on {class_name}")
            raw_nodes[kw.arg] = kw.value
    else:
        raise ValueError(f"FACTOR_CONTRACT on {class_name} must be a dict literal, FactorContract(...) call, or None")

    lookback_sessions: Optional[int] = None
    if 'lookback_sessions' in raw_nodes:
        raw_lb = _eval_static_literal(raw_nodes['lookback_sessions'], module_assigns, label=f"FACTOR_CONTRACT.lookback_sessions on {class_name}")
        if raw_lb is not None:
            lookback_sessions = _validate_ast_int(raw_lb, label=f"FACTOR_CONTRACT.lookback_sessions on {class_name}")
    if 'price_scale_invariant' in raw_nodes:
        raw_psi = _eval_static_literal(raw_nodes['price_scale_invariant'], module_assigns, label=f"FACTOR_CONTRACT.price_scale_invariant on {class_name}")
        if raw_psi is not None and not isinstance(raw_psi, bool):
            raise ValueError(f"FACTOR_CONTRACT.price_scale_invariant on {class_name} must be bool or None, got {raw_psi!r}")
    required_fields = (
        _validate_ast_name_seq(raw_nodes['required_fields'], module_assigns, label=f"FACTOR_CONTRACT.required_fields on {class_name}")
        if 'required_fields' in raw_nodes else None
    )
    if 'required_tables' in raw_nodes:
        _validate_ast_name_seq(raw_nodes['required_tables'], module_assigns, label=f"FACTOR_CONTRACT.required_tables on {class_name}")
    return {'lookback_sessions': lookback_sessions, 'required_fields': required_fields}


def extract_factor_contract_decl(tree: ast.AST, cls_node: ast.ClassDef) -> Dict[str, Any]:
    """Extract FACTOR_CONTRACT, pit_window, and WARMUP_SESSIONS via pure AST (fail-closed)."""
    _, cls_own, _ = _build_class_bindings(tree, cls_node)
    contract_names = {'FactorContract'}
    for n in getattr(tree, 'body', []):
        if n is cls_node or _contains_node(n, cls_node):
            break
        if isinstance(n, ast.ImportFrom) and n.module == 'utils.contracts.factor_contract':
            for a in n.names:
                if a.name == 'FactorContract' and a.asname:
                    contract_names.add(a.asname)
    fc_binding = _lookup_binding(cls_own, 'FACTOR_CONTRACT', label=f"FACTOR_CONTRACT on {cls_node.name}")
    contract = (
        _parse_factor_contract_expr(*fc_binding, class_name=cls_node.name, contract_names=contract_names)
        if fc_binding is not None
        else {'lookback_sessions': None, 'required_fields': None}
    )
    pit_window: Optional[int] = None
    pit_binding = _lookup_binding(cls_own, 'pit_window', label=f"pit_window on {cls_node.name}")
    if pit_binding is not None:
        raw_pit = _eval_static_literal(*pit_binding, label=f"pit_window on {cls_node.name}")
        if raw_pit is not None:
            pit_window = _validate_ast_int(raw_pit, label=f"pit_window on {cls_node.name}")
    if contract['lookback_sessions'] is not None and pit_window is not None and contract['lookback_sessions'] != pit_window:
        raise ValueError(f"Conflicting lookback_sessions ({contract['lookback_sessions']}) and pit_window ({pit_window}) on {cls_node.name}")
    if contract['lookback_sessions'] is None and pit_window is not None:
        contract['lookback_sessions'] = pit_window
    warmup_sessions: Optional[int] = None
    warmup_binding = _lookup_binding(cls_own, 'WARMUP_SESSIONS', label=f"WARMUP_SESSIONS on {cls_node.name}")
    if warmup_binding is not None:
        raw_warmup = _eval_static_literal(*warmup_binding, label=f"WARMUP_SESSIONS on {cls_node.name}")
        warmup_sessions = _validate_ast_int(raw_warmup, label=f"WARMUP_SESSIONS on {cls_node.name}", allow_zero=True)
    return {'lookback_sessions': contract['lookback_sessions'], 'required_fields': contract['required_fields'], 'warmup_sessions': warmup_sessions}


def _extract_fetch_table_frequency(cls_node: ast.ClassDef, env: Dict[str, Any]) -> Optional[str]:
    counts: Dict[str, int] = {}
    for sub in ast.walk(cls_node):
        if not isinstance(sub, ast.Call):
            continue
        fn_name = sub.func.attr if isinstance(sub.func, ast.Attribute) else (sub.func.id if isinstance(sub.func, ast.Name) else None)
        if fn_name != '_fetch_raw_data':
            continue
        table_node = next((kw.value for kw in sub.keywords if kw.arg == 'table_name'), sub.args[3] if len(sub.args) >= 4 else None)
        if table_node is None:
            continue
        try:
            resolved_table, _ = _resolve_binding(table_node, env, label=f"table_name on {cls_node.name}")
        except ValueError:
            continue
        freq = _FETCH_TABLE_FREQUENCIES.get(_string_literal(resolved_table) or '')
        if freq:
            counts[freq] = counts.get(freq, 0) + 1
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0] if counts else None


def _dict_literal_has_items(value: ast.AST, env: Dict[str, Any]) -> bool:
    try:
        resolved = _eval_static_literal(value, env, label="dict literal")
    except ValueError:
        return False
    return isinstance(resolved, dict) and bool(resolved)


def _expression_code_literal(mod_env: Dict[str, Any], cls_own: Dict[str, Any], class_name: str) -> Optional[str]:
    binding = _lookup_class_or_module(cls_own, mod_env, 'EXPRESSION_CODE', label=f"EXPRESSION_CODE on {class_name}")
    if binding is not None:
        try:
            literal = _eval_static_literal(*binding, label=f"EXPRESSION_CODE on {class_name}")
        except ValueError:
            return None
        if isinstance(literal, str):
            return literal
    return None


def _window_from_expression_code(expression_code: str) -> Optional[int]:
    try:
        parsed = ast.parse(expression_code, mode='eval')
    except Exception:
        return None
    # Same lag/rolling recurrence as symbolic/compiler._required_history_periods.
    # Keep this builder independent of the optional mining package.
    lag = ['delay', 'delta', 'pct_change', 'rsi', 'ts_pctchange']
    rolling = ['bb_lower', 'bb_middle', 'bb_upper', 'count', 'decay_linear', 'decaylinear', 'ema', 'highday', 'lowday', 'macd', 'percentile', 'prod', 'regbeta', 'regresi', 'sequence', 'sma', 'sum_if', 'sumif', 'ts_argmax', 'ts_argmin', 'ts_autocorr', 'ts_beta', 'ts_corr', 'ts_cov', 'ts_covariance', 'ts_cumsum', 'ts_cv', 'ts_iqr', 'ts_kurt', 'ts_mad', 'ts_max', 'ts_mean', 'ts_median', 'ts_min', 'ts_product', 'ts_quantile', 'ts_rank', 'ts_residual', 'ts_skew', 'ts_slope', 'ts_std', 'ts_sum', 'ts_var', 'ts_zscore', 'wma']
    known = ['abs', 'add', 'bb_lower', 'bb_middle', 'bb_upper', 'clip', 'count', 'cs_demean', 'cs_kurt', 'cs_max', 'cs_mean', 'cs_median', 'cs_min', 'cs_quantile', 'cs_rank', 'cs_scale', 'cs_scale_to', 'cs_skew', 'cs_std', 'cs_zscore', 'decay_linear', 'decaylinear', 'delay', 'delta', 'div', 'element_max', 'element_min', 'ema', 'eq', 'exp', 'filter', 'floor', 'ge', 'gt', 'highday', 'inv', 'le', 'log', 'logical_and', 'logical_or', 'lowday', 'lt', 'macd', 'mul', 'ne', 'neg', 'neutralize_size', 'neutralize_styles', 'pct_change', 'percentile', 'pow', 'power', 'prod', 'regbeta', 'regresi', 'rsi', 'sequence', 'sign', 'sma', 'sqrt', 'sub', 'sum_if', 'sumif', 'ts_argmax', 'ts_argmin', 'ts_autocorr', 'ts_beta', 'ts_corr', 'ts_cov', 'ts_covariance', 'ts_cumsum', 'ts_cv', 'ts_iqr', 'ts_kurt', 'ts_mad', 'ts_max', 'ts_mean', 'ts_median', 'ts_min', 'ts_pctchange', 'ts_product', 'ts_quantile', 'ts_rank', 'ts_residual', 'ts_skew', 'ts_slope', 'ts_std', 'ts_sum', 'ts_var', 'ts_zscore', 'where', 'winsorize', 'wma']

    def history(node):
        if isinstance(node, ast.Name):
            return 1
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return 0
        if isinstance(node, ast.Subscript):
            return 1
        if isinstance(node, ast.UnaryOp):
            return history(node.operand)
        if isinstance(node, ast.BinOp):
            return max(history(node.left), history(node.right))
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError('unsupported expression')
        name = node.func.id
        if name not in known or node.keywords:
            raise ValueError('unsupported operator')
        if name in lag or name in rolling:
            positions = {'macd': (1, 2), 'sum_if': (1,), 'sumif': (1,),
                         'ts_quantile': (1,), 'sma': (1,)}.get(name, (len(node.args) - 1,))
            if not node.args or any(i >= len(node.args) for i in positions):
                raise ValueError('missing window')
            windows = [node.args[i] for i in positions]
            if any(not isinstance(w, ast.Constant) or type(w.value) is not int or w.value <= 0
                   for w in windows):
                raise ValueError('unsupported window')
            child = max((history(arg) for i, arg in enumerate(node.args) if i not in positions), default=1)
            return child + max(w.value for w in windows) - (name in rolling)
        return max((history(arg) for arg in node.args), default=1)

    try:
        return max(1, history(parsed.body))
    except ValueError:
        # Unsupported legacy syntax keeps its existing inference contract.
        windows = []
        for node in ast.walk(parsed):
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', None)
                if not name or not str(name).startswith('ts_') or not node.args:
                    continue
                try:
                    window = int(float(_literal_value(node.args[-1])))
                except Exception:
                    continue
                if window > 0:
                    windows.append(window)
        return max(windows) if windows else None

def _validate_explicit_freq(val: Any, *, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a supported frequency string, got {val!r}")
    freq = _normalize_freq(val)
    if freq is None:
        raise ValueError(f"Unsupported {label} {val!r}")
    return freq


def _lookup_metadata_key(
    mod_env: Dict[str, Any], cls_own: Dict[str, Any], class_name: str, key: str
) -> Optional[tuple[ast.AST, Dict[str, Any]]]:
    label = f"SYMBOLIC_FACTOR_METADATA on {class_name}"
    binding = _lookup_class_or_module(cls_own, mod_env, 'SYMBOLIC_FACTOR_METADATA', label=label)
    if binding is None:
        return None
    meta_node, meta_env = _resolve_binding(*binding, label=label)
    if isinstance(meta_node, ast.Constant) and meta_node.value is None:
        return None
    if not isinstance(meta_node, ast.Dict):
        raise ValueError(f"{label} must be a static dict literal")
    found: Optional[tuple[ast.AST, Dict[str, Any]]] = None
    for k_node, v_node in zip(meta_node.keys, meta_node.values):
        if k_node is None:
            raise ValueError(f"{label} cannot use dict unpacking")
        key_val = _eval_static_literal(k_node, meta_env, label=label)
        if key_val == key:
            found = (v_node, meta_env)
    return found


def extract_symbolic_declared_fields(tree: ast.AST, cls_node: ast.ClassDef) -> Set[str]:
    """Extract raw generated symbolic data fields from PRICE_FIELDS/FACTOR_DATA_FIELDS."""
    fields: Set[str] = set()
    mod_env, cls_own, _ = _build_class_bindings(tree, cls_node)
    for name in ('PRICE_FIELDS', 'FACTOR_DATA_FIELDS'):
        label = f"{name} on {cls_node.name}"
        binding = _lookup_class_or_module(cls_own, mod_env, name, label=label)
        if binding is not None:
            val_node, val_env = _resolve_binding(*binding, label=label)
            fields.update(_string_sequence(val_node, val_env))
    return fields


def _eval_setdefault_freq(
    arg: ast.AST, cls_node: ast.ClassDef, mod_env: Dict[str, Any], cls_own: Dict[str, Any], cls_scope: Dict[str, Any]
) -> str:
    label = f"setdefault('data_frequency', ...) on {cls_node.name}"
    if (
        isinstance(arg, ast.Attribute)
        and isinstance(arg.value, ast.Name)
        and arg.value.id in ('self', 'cls', cls_node.name)
        and arg.attr in ('DATA_FREQUENCY', 'FREQUENCY')
    ):
        binding = _lookup_class_or_module(cls_own, mod_env, arg.attr, label=label)
        if binding is None:
            raise ValueError(f"{label} references undeclared {arg.attr}")
        literal = _eval_static_literal(*binding, label=label)
    else:
        literal = _eval_static_literal(arg, cls_scope, label=label)
    return _validate_explicit_freq(literal, label=label)


def extract_symbolic_frequency(tree: ast.AST, cls_node: ast.ClassDef) -> Optional[str]:
    mod_env, cls_own, cls_scope = _build_class_bindings(tree, cls_node)
    chosen: Optional[str] = None
    for name in ('DATA_FREQUENCY', 'FREQUENCY'):
        label = f"{name} on {cls_node.name}"
        binding = _lookup_class_or_module(cls_own, mod_env, name, label=label)
        if binding is not None:
            freq = _validate_explicit_freq(_eval_static_literal(*binding, label=label), label=label)
            chosen = chosen or freq
    meta_freq = _lookup_metadata_key(mod_env, cls_own, cls_node.name, 'data_frequency')
    if meta_freq is not None:
        label = f"SYMBOLIC_FACTOR_METADATA['data_frequency'] on {cls_node.name}"
        freq = _validate_explicit_freq(_eval_static_literal(*meta_freq, label=label), label=label)
        chosen = chosen or freq
    for sub in ast.walk(cls_node):
        if not isinstance(sub, ast.Call) or not isinstance(sub.func, ast.Attribute):
            continue
        if sub.func.attr != 'setdefault' or len(sub.args) < 2:
            continue
        if _string_literal(sub.args[0]) != 'data_frequency':
            continue
        freq = _eval_setdefault_freq(sub.args[1], cls_node, mod_env, cls_own, cls_scope)
        chosen = chosen or freq
    if chosen is not None:
        return chosen
    intraday_specs = _lookup_class_or_module(cls_own, mod_env, 'INTRADAY_SPECS', label=f"INTRADAY_SPECS on {cls_node.name}")
    if intraday_specs is not None and _dict_literal_has_items(*intraday_specs):
        return '5m'
    daily_features = _lookup_class_or_module(cls_own, mod_env, 'DAILY_FEATURES', label=f"DAILY_FEATURES on {cls_node.name}")
    factor_features = _lookup_class_or_module(cls_own, mod_env, 'FACTOR_FEATURES', label=f"FACTOR_FEATURES on {cls_node.name}")
    if daily_features is not None or factor_features is not None:
        return 'daily'
    return None


def extract_symbolic_required_window(
    tree: ast.AST, cls_node: ast.ClassDef, *, freq: Optional[str] = None, allow_expression_fallback: bool = True
) -> Optional[int]:
    mod_env, cls_own, _ = _build_class_bindings(tree, cls_node)
    req_binding = _lookup_class_or_module(
        cls_own, mod_env, 'REQUIRED_HISTORY_WINDOW', label=f"REQUIRED_HISTORY_WINDOW on {cls_node.name}"
    )
    if req_binding is not None:
        literal = _eval_static_literal(*req_binding, label=f"REQUIRED_HISTORY_WINDOW on {cls_node.name}")
        return _validate_ast_int(literal, label=f"REQUIRED_HISTORY_WINDOW on {cls_node.name}")
    meta_window = _lookup_metadata_key(mod_env, cls_own, cls_node.name, 'required_history_window')
    if meta_window is not None:
        label = f"SYMBOLIC_FACTOR_METADATA.required_history_window on {cls_node.name}"
        literal = _eval_static_literal(*meta_window, label=label)
        if literal is not None:
            return _validate_ast_int(literal, label=label)
    if not allow_expression_fallback:
        return None
    expression_code = _expression_code_literal(mod_env, cls_own, cls_node.name)
    if expression_code:
        window = _window_from_expression_code(expression_code)
        if window and window > 0:
            resolved_freq = freq or extract_symbolic_frequency(tree, cls_node)
            return window * _BARS_PER_SESSION.get(resolved_freq or 'daily', 48) if resolved_freq and resolved_freq != 'daily' else window
    return None


def extract_factor_frequency(tree: ast.AST, cls_node: ast.ClassDef, *, contract: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Infer factor data frequency with deterministic precedence and FactorBase daily default."""
    mod_env, cls_own, cls_scope = _build_class_bindings(tree, cls_node)
    freq = extract_symbolic_frequency(tree, cls_node) or extract_frequency_hints(cls_node) or _extract_fetch_table_frequency(cls_node, cls_scope)
    if freq:
        return freq
    resolved_contract = contract if contract is not None else extract_factor_contract_decl(tree, cls_node)
    if (
        resolved_contract.get('lookback_sessions') is not None
        or (resolved_contract.get('warmup_sessions') or 0) > 0
        or 'REQUIRED_HISTORY_WINDOW' in cls_own
        or 'REQUIRED_HISTORY_WINDOW' in mod_env
        or _lookup_metadata_key(mod_env, cls_own, cls_node.name, 'required_history_window') is not None
    ):
        return 'daily'
    return None


def extract_factor_required_window(
    tree: ast.AST, cls_node: ast.ClassDef, *, freq: Optional[str] = None, contract: Optional[Dict[str, Any]] = None
) -> Optional[int]:
    """Compute unified required history window in the factor's native unit (days or bars)."""
    resolved_contract = contract if contract is not None else extract_factor_contract_decl(tree, cls_node)
    resolved_freq = freq or extract_factor_frequency(tree, cls_node, contract=resolved_contract)
    windows: list[int] = []
    bars_per_session = _BARS_PER_SESSION.get(resolved_freq or 'daily')
    for key in ('lookback_sessions', 'warmup_sessions'):
        val = resolved_contract.get(key)
        if val is not None and int(val) > 0:
            if bars_per_session is None:
                raise ValueError(f"Unsupported frequency {resolved_freq!r} for {key} on {cls_node.name}")
            windows.append(int(val) * bars_per_session)
    sym_window = extract_symbolic_required_window(
        tree, cls_node, freq=resolved_freq, allow_expression_fallback=False
    )
    if sym_window is not None:
        windows.append(sym_window)
    return max(windows) if windows else None


def extract_fields_from_calculate_factor(cls_node: ast.ClassDef) -> Set[str]:
    """Infer field names from calculate_factor method body by scanning for string-key access patterns."""
    fields: Set[str] = set()
    calc_node: Optional[ast.FunctionDef] = None
    for node in cls_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'calculate_factor':
            calc_node = node
            break
    if calc_node is None:
        return fields

    for sub in ast.walk(calc_node):
        # df['open'] or df["close"]
        if isinstance(sub, ast.Subscript):
            key = sub.slice
            if isinstance(key, ast.Index):
                key = key.value
            literal = _string_literal(key)
            if literal is not None:
                fields.add(literal)

        # df.get('volume')
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr == 'get' and len(sub.args) >= 1:
                arg0 = sub.args[0]
                literal = _string_literal(arg0)
                if literal is not None:
                    fields.add(literal)

        # .loc[:, ['open','high']]
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in ('loc', 'iloc') and len(sub.args) >= 2:
                cols_arg = sub.args[1]
                if isinstance(cols_arg, (ast.List, ast.Tuple)):
                    for elt in cols_arg.elts:
                        literal = _string_literal(elt)
                        if literal is not None:
                            fields.add(literal)

    # Only add literal selections from the unchanged input parameter.  Keep the
    # existing scalar inference contract; do not infer aliases or derived columns.
    args = calc_node.args.posonlyargs + calc_node.args.args
    if len(args) < 2:
        return fields
    input_name = args[1].arg
    nodes = list(ast.walk(calc_node))
    if any(isinstance(n, ast.Name) and n.id == input_name
           and isinstance(n.ctx, (ast.Store, ast.Del)) for n in nodes):
        return fields
    if sum(isinstance(n, ast.arg) and n.arg == input_name for n in nodes) != 1:
        return fields
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
           and n.name == input_name for n in nodes):
        return fields
    for n in nodes:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            if any((alias.asname or alias.name.split('.')[0]) == input_name for alias in n.names):
                return fields
        if isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name == input_name:
            return fields
        if isinstance(n, ast.MatchMapping) and n.rest == input_name:
            return fields
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del)):
            if isinstance(n.value, ast.Name) and n.value.id == input_name:
                return fields
        if isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load):
            if (isinstance(n.value, ast.Attribute) and n.value.attr != 'loc'
                    and isinstance(n.value.value, ast.Name) and n.value.value.id == input_name):
                return fields  # Positional/other indexers can also create derived columns.
    # Mutation calls can create or rename columns without a subscript Store.
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and isinstance(n.func.value, ast.Name) and n.func.value.id == input_name
           and n.func.attr in {'insert', 'update', 'pop', 'rename', 'drop', 'eval'}
           for n in nodes):
        return fields
    selected = set()
    written = set()
    for n in nodes:
        if not isinstance(n, ast.Subscript):
            continue
        owner, key = n.value, n.slice
        if isinstance(owner, ast.Attribute) and owner.attr == 'loc':
            owner = owner.value
            if not isinstance(key, ast.Tuple) or len(key.elts) != 2:
                continue
            key = key.elts[1]
        if not isinstance(owner, ast.Name) or owner.id != input_name:
            continue
        if isinstance(key, (ast.List, ast.Tuple)):
            names = [_string_literal(item) for item in key.elts]
        else:
            names = [_string_literal(key)]
        if any(name is None for name in names):
            if not isinstance(n.ctx, ast.Load):
                return fields  # Unknown write target can shadow any input column.
            continue
        if isinstance(n.ctx, ast.Load):
            selected.update(names)
        else:
            written.update(names)
    return fields | (selected - written)


def extract_fields_from_fetch_calls(cls_node: ast.ClassDef) -> Set[str]:
    """Capture fields from calls like self._fetch_* (fields=[...]) or _get_raw_data(fields=[...]).
    Only collects literal lists/tuples of string constants.
    """
    fields: Set[str] = set()
    for sub in ast.walk(cls_node):
        if isinstance(sub, ast.Call):
            # Match any call that has a keyword 'fields'
            for kw in sub.keywords or []:
                if kw.arg != 'fields':
                    continue
                val = kw.value
                seq = None
                if isinstance(val, (ast.List, ast.Tuple)):
                    seq = val.elts
                # Support simple Name assignment is complex; skip for Phase 1
                if not seq:
                    continue
                for elt in seq:
                    literal = _string_literal(elt)
                    if literal is not None:
                        fields.add(literal)
            # Additionally, capture positional list/tuple of fields for common raw-data fetch helpers
            # e.g., self._fetch_raw_data(["MAC120", "low"]) without keyword
            try:
                fn_name = None
                if isinstance(sub.func, ast.Attribute):
                    fn_name = sub.func.attr
                elif isinstance(sub.func, ast.Name):
                    fn_name = sub.func.id
                # Heuristic: treat functions containing 'fetch' or 'raw_data' as data fetchers
                if fn_name and any(tok in fn_name.lower() for tok in ('fetch', 'raw_data')):
                    if getattr(sub, 'args', None):
                        first_arg = sub.args[0]
                        if isinstance(first_arg, (ast.List, ast.Tuple)):
                            for elt in first_arg.elts:
                                literal = _string_literal(elt)
                                if literal is not None:
                                    fields.add(literal)
            except Exception:
                # Best-effort; ignore analyzer failures
                pass
    return fields


def merge_dependency_sources(declared: Set[str], inferred: Set[str]) -> Set[str]:
    return set(sorted(set(declared) | set(inferred)))


def extract_frequency_hints(cls_node: ast.ClassDef) -> Optional[str]:
    """Try to infer data frequency for a factor class.
    Priority:
      1) Class attribute DATA_FREQUENCY/FREQUENCY
      2) Calls with keyword 'frequency' having a string literal (e.g., '5m', '1m', '60m', 'daily')
    Returns a normalized frequency or None.
    """
    # 1) Class attribute
    for node in cls_node.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('DATA_FREQUENCY', 'FREQUENCY'):
                    val = node.value
                    literal = _string_literal(val)
                    if literal is not None:
                        return _normalize_freq(literal)

    # 2) Keyword 'frequency' / 'data_frequency' in calls
    counts: Dict[str, int] = {}
    for sub in ast.walk(cls_node):
        if isinstance(sub, ast.Call):
            for kw in sub.keywords or []:
                if kw.arg in ('frequency', 'data_frequency'):
                    v = kw.value
                    literal = _string_literal(v)
                    if literal is not None:
                        f = _normalize_freq(literal)
                        if f:
                            counts[f] = counts.get(f, 0) + 1
    if counts:
        # return the most frequent
        return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0]
    return None


def _normalize_freq(val: str) -> Optional[str]:
    if not val:
        return None
    s = str(val).strip().lower()
    aliases = {
        'd': 'daily', '1d': 'daily', 'day': 'daily', 'daily': 'daily',
        '1m': '1m', '1min': '1m', 'min': '1m',
        '5m': '5m', '5min': '5m',
        '15m': '15m', '15min': '15m',
        '30m': '30m', '30min': '30m',
        '60m': '60m', '60min': '60m', '1h': '60m', 'hour': '60m', '1hour': '60m'
    }
    return aliases.get(s, s if s in {'1m','5m','15m','30m','60m','daily'} else None)
