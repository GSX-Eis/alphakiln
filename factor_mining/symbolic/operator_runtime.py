"""Shared symbolic DSL runtime used by mining and generated factors."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Callable
from typing import Any

import pandas as pd

from . import _runtime_ops

# Single source of truth mapping each symbolic operator to (source_expr, direct_binder).
# Every binder takes (features, dates, codes, in_pool) and returns a callable whose
# signature matches the generated lambda parameters.
def _bind_direct(fn: Callable[..., Any], params: tuple[str, ...]) -> Callable[..., Callable[..., Any]]:
    if params == ("a",):
        return lambda _f, _d, _c, _p, _fn=fn: lambda a: _fn(a)
    if params == ("a", "b"):
        return lambda _f, _d, _c, _p, _fn=fn: lambda a, b: _fn(a, b)
    if params == ("a", "limit"):
        return lambda _f, _d, _c, _p, _fn=fn: lambda a, limit: _fn(a, limit)
    if params == ("c", "a", "b"):
        return lambda _f, _d, _c, _p, _fn=fn: lambda c, a, b: _fn(c, a, b)
    if params == ("a", "c"):
        return lambda _f, _d, _c, _p, _fn=fn: lambda a, c: _fn(a, c)
    raise ValueError(f"Unsupported direct params: {params}")


def _bind_cs(fn: Callable[..., Any], params: tuple[str, ...]) -> Callable[..., Callable[..., Any]]:
    if params == ("a",):
        return lambda _f, dates, _c, in_pool, _fn=fn: lambda a: _fn(a, dates, in_pool=in_pool)
    if params == ("a", "target"):
        return lambda _f, dates, _c, in_pool, _fn=fn: lambda a, target: _fn(a, target, dates, in_pool=in_pool)
    raise ValueError(f"Unsupported cs params: {params}")


def _bind_ts(fn: Callable[..., Any], params: tuple[str, ...]) -> Callable[..., Callable[..., Any]]:
    if params == ("a", "w"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda a, w: _fn(a, w, codes)
    if params == ("a", "b", "w"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda a, b, w: _fn(a, b, w, codes)
    if params == ("a", "w", "q"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda a, w, q: _fn(a, w, q, codes)
    if params == ("a", "q", "w"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda a, q, w: _fn(a, q, w, codes)
    if params == ("a", "w", "m"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda a, w, m: _fn(a, w, m, codes)
    if params == ("w",):
        return lambda _f, _d, codes, _p, _fn=fn: lambda w: _fn(w, codes)
    if params == ("a", "short", "long"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda a, short, long: _fn(a, short, long, codes)
    if params == ("c", "w"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda c, w: _fn(c, w, codes)
    if params == ("a", "w", "c"):
        return lambda _f, _d, codes, _p, _fn=fn: lambda a, w, c: _fn(a, w, c, codes)
    raise ValueError(f"Unsupported ts params: {params}")


def _bind_neutralize(fn: Callable[..., Any]) -> Callable[..., Callable[..., Any]]:
    return lambda features, dates, _c, in_pool, _fn=fn: lambda a: _fn(a, features, dates, in_pool=in_pool)


def _spec_direct(op: str, fn_name: str, params: tuple[str, ...]) -> tuple[str, str, Callable[..., Callable[..., Any]]]:
    args = ", ".join(params)
    return (op, f"lambda {args}: {fn_name}({args})", _bind_direct(getattr(_runtime_ops, fn_name), params))


def _spec_cs(op: str, fn_name: str, params: tuple[str, ...]) -> tuple[str, str, Callable[..., Callable[..., Any]]]:
    args = ", ".join(params)
    return (op, f"lambda {args}: {fn_name}({args}, dates, in_pool=in_pool)", _bind_cs(getattr(_runtime_ops, fn_name), params))


def _spec_ts(op: str, fn_name: str, params: tuple[str, ...]) -> tuple[str, str, Callable[..., Callable[..., Any]]]:
    args = ", ".join(params)
    return (op, f"lambda {args}: {fn_name}({args}, codes)", _bind_ts(getattr(_runtime_ops, fn_name), params))


def _spec_neut(op: str, fn_name: str) -> tuple[str, str, Callable[..., Callable[..., Any]]]:
    return (op, f"lambda a: {fn_name}(a, features, dates, in_pool=in_pool)", _bind_neutralize(getattr(_runtime_ops, fn_name)))


_OPERATOR_REGISTRY_ENTRIES: tuple[tuple[str, str, Callable[..., Callable[..., Any]]], ...] = (
    ("add", "lambda a, b: a + b", lambda _f, _d, _c, _p: lambda a, b: a + b),
    ("sub", "lambda a, b: a - b", lambda _f, _d, _c, _p: lambda a, b: a - b),
    ("mul", "lambda a, b: a * b", lambda _f, _d, _c, _p: lambda a, b: a * b),
    _spec_direct("div", "safe_div", ("a", "b")),
    _spec_direct("neg", "neg", ("a",)),
    (
        "abs",
        "lambda a: a.abs() if isinstance(a, pd.Series) else abs(a)",
        lambda _f, _d, _c, _p: lambda a: a.abs() if isinstance(a, pd.Series) else abs(a),
    ),
    _spec_direct("log", "log", ("a",)),
    _spec_direct("sqrt", "sqrt", ("a",)),
    _spec_direct("sign", "sign", ("a",)),
    _spec_direct("exp", "exp", ("a",)),
    _spec_direct("floor", "floor", ("a",)),
    _spec_direct("inv", "inv", ("a",)),
    _spec_direct("element_max", "element_max", ("a", "b")),
    _spec_direct("element_min", "element_min", ("a", "b")),
    _spec_direct("power", "power", ("a", "b")),
    _spec_direct("pow", "pow", ("a", "b")),
    _spec_direct("clip", "clip", ("a", "limit")),
    (
        "winsorize",
        "lambda a, limit: winsorize(a, limit, dates) if in_pool is None else _winsorize_in_pool(a, limit, dates, in_pool)",
        lambda _f, dates, _c, in_pool: (
            lambda a, limit: (
                _runtime_ops.winsorize(a, limit, dates)
                if in_pool is None
                else _runtime_ops._winsorize_in_pool(a, limit, dates, in_pool)
            )
        ),
    ),
    *(_spec_cs(op, op, ("a",)) for op in (
        "cs_rank", "cs_zscore", "cs_demean", "cs_scale", "cs_quantile",
        "cs_mean", "cs_std", "cs_skew", "cs_kurt", "cs_max", "cs_min", "cs_median",
    )),
    _spec_cs("cs_scale_to", "cs_scale_to", ("a", "target")),
    *(_spec_ts(op, op, ("a", "w")) for op in (
        "delay", "delta", "pct_change", "ts_pctchange", "ts_mean", "ts_median",
        "ts_sum", "ts_cumsum", "ts_product", "prod", "ts_std", "ts_var",
    )),
    _spec_ts("ts_quantile", "ts_quantile", ("a", "w", "q")),
    _spec_ts("percentile", "percentile", ("a", "q", "w")),
    *(_spec_ts(op, op, ("a", "w")) for op in (
        "ts_mad", "ts_min", "ts_max", "ts_argmin", "ts_argmax", "highday", "lowday",
        "ts_rank", "ts_zscore", "ts_iqr", "ts_cv", "ts_skew", "ts_kurt",
        "ts_autocorr", "ts_slope", "decay_linear", "decaylinear", "ema", "wma",
    )),
    _spec_ts("sma", "sma", ("a", "w", "m")),
    *(_spec_ts(op, op, ("a", "b", "w")) for op in (
        "ts_corr", "ts_cov", "ts_covariance", "ts_beta", "ts_residual",
    )),
    _spec_ts("sequence", "sequence", ("w",)),
    _spec_ts("regbeta", "regbeta", ("a", "b", "w")),
    _spec_ts("regresi", "regresi", ("a", "b", "w")),
    _spec_ts("rsi", "rsi", ("a", "w")),
    _spec_ts("macd", "macd", ("a", "short", "long")),
    _spec_ts("bb_middle", "bb_middle", ("a", "w")),
    _spec_ts("bb_upper", "bb_upper", ("a", "w")),
    _spec_ts("bb_lower", "bb_lower", ("a", "w")),
    *(_spec_direct(op, op, ("a", "b")) for op in (
        "gt", "ge", "lt", "le", "eq", "ne", "logical_and", "logical_or",
    )),
    _spec_direct("where", "where", ("c", "a", "b")),
    _spec_direct("filter", "filter", ("a", "c")),
    _spec_ts("count", "count", ("c", "w")),
    _spec_ts("sum_if", "sum_if", ("a", "w", "c")),
    _spec_ts("sumif", "sumif", ("a", "w", "c")),
    _spec_neut("neutralize_size", "neutralize_size"),
    _spec_neut("neutralize_styles", "neutralize_styles"),
)

_RUNTIME_OPERATOR_BINDINGS: dict[str, str] = {
    name: source_expr for name, source_expr, _ in _OPERATOR_REGISTRY_ENTRIES
}
_RUNTIME_OPERATOR_FACTORIES: dict[str, Callable[..., Callable[..., Any]]] = {
    name: factory for name, _, factory in _OPERATOR_REGISTRY_ENTRIES
}

_RUNTIME_OPS_SOURCE = inspect.getsource(_runtime_ops)
_RUNTIME_OPS_TREE = ast.parse(_RUNTIME_OPS_SOURCE)
_RUNTIME_OPS_FUNCTIONS: dict[str, ast.FunctionDef] = {
    node.name: node
    for node in _RUNTIME_OPS_TREE.body
    if isinstance(node, ast.FunctionDef)
}
_RUNTIME_OPS_ORDER: tuple[str, ...] = tuple(_RUNTIME_OPS_FUNCTIONS)


def _referenced_module_functions(fn_node: ast.FunctionDef) -> set[str]:
    local_names = {arg.arg for arg in fn_node.args.args + fn_node.args.kwonlyargs}
    if fn_node.args.vararg is not None:
        local_names.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg is not None:
        local_names.add(fn_node.args.kwarg.arg)
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            local_names.add(sub.id)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not fn_node:
            local_names.add(sub.name)
    return {
        sub.id
        for sub in ast.walk(fn_node)
        if isinstance(sub, ast.Name)
        and isinstance(sub.ctx, ast.Load)
        and sub.id in _RUNTIME_OPS_FUNCTIONS
        and sub.id not in local_names
    }


def _extract_source_closure(seed_functions: set[str]) -> str:
    required = set(seed_functions)
    pending = list(required)
    while pending:
        function_name = pending.pop()
        for ref_name in _referenced_module_functions(_RUNTIME_OPS_FUNCTIONS[function_name]):
            if ref_name not in required:
                required.add(ref_name)
                pending.append(ref_name)
    blocks = [
        inspect.getsource(getattr(_runtime_ops, name)).rstrip()
        for name in _RUNTIME_OPS_ORDER
        if name in required
    ]
    return "\n\n".join(blocks)


def runtime_source_for_operators(operator_names: set[str]) -> str:
    """Return the runtime helper dependency closure for one expression."""
    unknown = set(operator_names) - set(_RUNTIME_OPERATOR_BINDINGS)
    if unknown:
        raise ValueError(f"Unknown symbolic runtime operators: {sorted(unknown)}")

    seed: set[str] = set()
    for operator in operator_names:
        binding = ast.parse(_RUNTIME_OPERATOR_BINDINGS[operator], mode="eval")
        seed.update(
            node.id
            for node in ast.walk(binding)
            if isinstance(node, ast.Name) and node.id in _RUNTIME_OPS_FUNCTIONS
        )
    return _extract_source_closure(seed)


def _build_runtime_namespace_source(operator_names) -> str:
    bindings = "\n".join(
        f"            {name!r}: {_RUNTIME_OPERATOR_BINDINGS[name]},"
        for name in operator_names
    )
    return f"""def runtime_namespace(features, dates, codes, in_pool=None):
    namespace = globals().copy()
    namespace.update(
        {{
            "features": features,
            "dates": dates,
            "codes": codes,
            "in_pool": in_pool,
{bindings}
            "__builtins__": {{}},
        }}
    )
    return namespace"""


def runtime_namespace_source_for_operators(operator_names: set[str]) -> str:
    """Return a namespace factory containing only operators used by one expression."""
    unknown = set(operator_names) - set(_RUNTIME_OPERATOR_BINDINGS)
    if unknown:
        raise ValueError(f"Unknown symbolic runtime operators: {sorted(unknown)}")
    return _build_runtime_namespace_source(sorted(operator_names))


RUNTIME_SOURCE = (
    "import numpy as np\nimport pandas as pd\n\n\n"
    + runtime_source_for_operators(set(_RUNTIME_OPERATOR_BINDINGS))
)
INTRADAY_AGGREGATION_SOURCE = _extract_source_closure({"_aggregate_intraday_feature_series"})
RUNTIME_NAMESPACE_SOURCE = _build_runtime_namespace_source(_RUNTIME_OPERATOR_BINDINGS)

_PUBLIC_RUNTIME_GLOBALS: dict[str, Any] = {
    name: value
    for name, value in vars(_runtime_ops).items()
    if not name.startswith("__")
}

aggregate_intraday_feature_series = _runtime_ops._aggregate_intraday_feature_series


def runtime_namespace(features: dict, dates, codes, in_pool=None) -> dict:
    namespace = _PUBLIC_RUNTIME_GLOBALS.copy()
    namespace.update(
        {
            "features": features,
            "dates": dates,
            "codes": codes,
            "in_pool": in_pool,
            **{
                name: factory(features, dates, codes, in_pool)
                for name, factory in _RUNTIME_OPERATOR_FACTORIES.items()
            },
            "__builtins__": {},
        }
    )
    return namespace
