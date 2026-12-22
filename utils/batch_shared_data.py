"""Single-batch in-memory read-only sharing for panels, pricing, and forward returns."""
from __future__ import annotations

import ast
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import textwrap
import threading
from typing import Any, Callable
import weakref

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from utils.contracts.factor_contract import resolve_factor_contract
from utils.data_revision import _resolve_table_identity, _table_exists_fq, connection_revision, format_exposure_revision, neutralization_revision
from utils.duckdb_adapter import _parse_date_range
from utils.file_lock import fetcher_lock
from utils.pit import normalize_price_money
from utils.time_axis import Frequency

logger = logging.getLogger(__name__)
DEFAULT_SHARED_PANEL_MAX_MB = 2048.0
DEFAULT_SHARED_5M_PANEL_MAX_MB = 512.0
COMMON_DAILY_PRICE_FIELDS = ("open", "high", "low", "close", "volume", "money", "pre_close", "avg", "high_limit", "low_limit", "paused", "factor")
_AST_MODULE_BINDINGS_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _estimate_panel_bytes(start_ts: pd.Timestamp, end_ts: pd.Timestamp, n_stocks: int, n_cols: int) -> int:
    n_bdays = max(1, len(pd.bdate_range(start_ts, end_ts))) if start_ts <= end_ts else 1
    return 132 + n_bdays * max(1, int(n_stocks)) * (max(1, int(n_cols)) * 8 + 72)


def _requires_exact_range_cache(factor: Any, adapter: Any, feed: Any) -> bool:
    policy = getattr(adapter, "source_policy", None) if adapter is not None else (getattr(factor, "source_policy", None) or getattr(feed, "source_policy", None))
    return policy == "duckdb_then_parquet_on_empty"


def _parquet_partition_files(adapter: Any, dataset: Any, start_ts: pd.Timestamp | None = None, end_ts: pd.Timestamp | None = None) -> list[Path] | None:
    if adapter is None or getattr(adapter, "parquet_dir", None) is None or dataset is None:
        return None
    pq_path = Path(adapter.parquet_dir) / dataset.parquet_subdir
    if not pq_path.is_dir():
        return []
    if start_ts is not None and end_ts is not None and start_ts <= end_ts:
        target_ym = {(p.year, p.month) for p in pd.period_range(start_ts, end_ts, freq="M")}
        target_years = {y for y, _ in target_ym}
        matched: list[Path] = []
        covered = True
        for ydir in pq_path.iterdir():
            if not ydir.is_dir():
                if ydir.suffix == ".parquet":
                    covered = False
                    break
                continue
            ym = re.fullmatch(r"year=(\d+)", ydir.name)
            if ym is None:
                covered = False
                break
            year = int(ym.group(1))
            if year not in target_years:
                continue
            for mdir in ydir.iterdir():
                if not mdir.is_dir():
                    if mdir.suffix == ".parquet":
                        covered = False
                        break
                    continue
                mm = re.fullmatch(r"month=(\d+)", mdir.name)
                if mm is None:
                    covered = False
                    break
                if (year, int(mm.group(1))) in target_ym:
                    matched.extend(mdir.rglob("*.parquet"))
            if not covered:
                break
        if covered:
            return sorted(matched)
    return sorted(pq_path.rglob("*.parquet"))


def _parquet_common_columns(adapter: Any, dataset: Any, start_ts: pd.Timestamp | None = None, end_ts: pd.Timestamp | None = None) -> set[str]:
    files = _parquet_partition_files(adapter, dataset, start_ts, end_ts)
    if not files or len(files) > 256:
        return set()
    try:
        common = {field.name: field.type for field in pq.read_schema(files[0])}
        for path in files[1:]:
            schema_types = {field.name: field.type for field in pq.read_schema(path)}
            common = {name: typ for name, typ in common.items() if schema_types.get(name) == typ}
            if not common:
                break
        return set(common)
    except Exception:
        return set()


def _expandable_source_columns(conn: Any, dataset: Any, adapter: Any, panel_reader_cls: Any, start_ts: pd.Timestamp | None = None, end_ts: pd.Timestamp | None = None) -> set[str]:
    if panel_reader_cls is None or (conn is None and (adapter is None or getattr(adapter, "parquet_dir", None) is None)):
        return set()
    cols = set(panel_reader_cls._source_columns(conn, dataset.table, adapter=adapter, dataset=dataset))
    if adapter is not None and getattr(adapter, "parquet_dir", None) is not None:
        cols &= _parquet_common_columns(adapter, dataset, start_ts, end_ts)
    return cols


_FIXED_8B_TYPES = frozenset({"FLOAT", "FLOAT4", "REAL", "DOUBLE", "FLOAT8", "HUGEINT", "DATE", "TIMESTAMP", "DATETIME", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS", "TIMESTAMP_US", "TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE", "INTERVAL"})
_FIXED_10B_TYPES = frozenset({"BOOLEAN", "BOOL", "TINYINT", "INT1", "SMALLINT", "INT2", "SHORT", "INTEGER", "INT4", "INT", "SIGNED", "BIGINT", "INT8", "LONG", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT"})
_STRING_SCALAR_TYPES = frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR"})


def _col_kind_width(col_type: str | None) -> int | None:
    if not col_type:
        return None
    t = col_type.strip().upper()
    if t in _FIXED_8B_TYPES or re.fullmatch(r"(?:DECIMAL|NUMERIC|DEC)\(\s*\d+\s*,\s*\d+\s*\)", t):
        return 8
    if t in _FIXED_10B_TYPES:
        return 10
    if t in _STRING_SCALAR_TYPES:
        return 0
    return None


def _preflight_actual_bytes(conn: Any, adapter: Any, dataset: Any, start_ts: pd.Timestamp, end_ts: pd.Timestamp, stocks: Sequence[str], cols: Sequence[str]) -> int | None:
    from utils.data_store import quote, table_name as quote_table
    if conn is None or not stocks or start_ts > end_ts:
        return None
    stocks_list, date_col, stock_col = list(stocks), quote(dataset.date_column), quote(dataset.stock_column)
    proj_cols = list(dict.fromkeys([dataset.date_column, dataset.stock_column, *cols]))
    use_pq, pq_glob = False, ""
    try:
        if adapter is None:
            src_expr, where_sql = quote_table(dataset.table), f"CAST({date_col} AS TIMESTAMP) >= ? AND CAST({date_col} AS TIMESTAMP) < ? AND {stock_col} = ANY(?)"
            where_params: list[Any] = [start_ts.to_pydatetime(), (end_ts + pd.Timedelta(days=1)).to_pydatetime(), stocks_list]
            desc_sql, desc_params = f"DESCRIBE {src_expr}", []
        else:
            start_iso, end_excl_iso = start_ts.date().isoformat(), (end_ts + pd.Timedelta(days=1)).date().isoformat()
            where_sql = f"{date_col} >= ? AND {date_col} < ? AND {stock_col} = ANY(?)"
            where_params = [start_iso, end_excl_iso, stocks_list]
            use_pq = getattr(adapter, "duckdb_path", None) is None
            if not use_pq:
                src_expr = quote_table(dataset.table)
                duck_cnt = int(conn.execute(f"SELECT COUNT(*) FROM {src_expr} WHERE {where_sql}", where_params).fetchone()[0])
                if duck_cnt == 0 and getattr(adapter, "parquet_dir", None) is not None:
                    use_pq = True
                elif duck_cnt == 0:
                    return 132
            if use_pq:
                if getattr(adapter, "parquet_dir", None) is None:
                    return None
                pq_path = Path(adapter.parquet_dir) / dataset.parquet_subdir
                if not pq_path.is_dir():
                    return None
                year_months = [(p.year, p.month) for p in pd.period_range(start_ts, end_ts, freq="M")]
                partition_filter = " OR ".join("(year = ? AND month = ?)" for _ in year_months)
                pq_glob = str(pq_path / "**" / "*.parquet")
                src_expr = "read_parquet(?, hive_partitioning=true)"
                where_sql = f"({partition_filter}) AND {where_sql}"
                where_params = [pq_glob, *(v for pair in year_months for v in pair), *where_params]
                proj_sql = ", ".join(quote(c) for c in proj_cols)
                desc_sql, desc_params = f"DESCRIBE SELECT {proj_sql} FROM {src_expr}", [pq_glob]
            else:
                desc_sql, desc_params = f"DESCRIBE {src_expr}", []
        col_types = {str(r[0]): str(r[1]) for r in conn.execute(desc_sql, desc_params).fetchall()}
        fixed_per_row, fixed_cols, var_cols = 0, [], []
        for c in proj_cols:
            if (w := _col_kind_width(col_types.get(c))) is None:
                return None
            if w == 0: var_cols.append(c)
            else: fixed_per_row += w; fixed_cols.append(c)
        var_exprs = [f"COALESCE(SUM(CASE WHEN strlen({q}) = length({q}) THEN strlen({q}) + 64 ELSE COALESCE(length({q}), 0) * 4 + COALESCE(strlen({q}), 0) + 96 END), 0)" for q in (quote(c) for c in var_cols)]
        check_exprs = [f"COUNT({quote(c)})" for c in fixed_cols] if use_pq else []
        agg_exprs = [*var_exprs, *check_exprs]
        agg_sql = f"SELECT COUNT(*){(', ' + ', '.join(agg_exprs)) if agg_exprs else ''} FROM {src_expr} WHERE {where_sql}"
        row = conn.execute(agg_sql, where_params).fetchone()
        return 132 + int(row[0]) * fixed_per_row + sum(int(row[i + 1]) for i in range(len(var_cols)))
    except Exception:
        return None


def _resolve_catalog_entry(panel_reader_cls: Any, config: Any, freq_str: str, adapter: Any = None, fallback_conn: Any = None) -> Any:
    catalog_cls = getattr(panel_reader_cls, "catalog_cls", None)
    if catalog_cls is None:
        return None
    conn_hint = fallback_conn
    if adapter is not None and getattr(adapter, "parquet_dir", None) is None:
        try: conn_hint = adapter._get_connection()
        except Exception: conn_hint = None
    elif adapter is not None:
        conn_hint = None
    cfg_dict = config.as_dict()
    try:
        if conn_hint is not None:
            try: return catalog_cls(conn_hint, config=cfg_dict).resolve(freq_str, "*")
            except TypeError: pass
        return catalog_cls(config=cfg_dict).resolve(freq_str, "*")
    except LookupError:
        return None


def _resolve_query_dates(start_date: Any, end_date: Any, *, use_adapter_parser: bool) -> tuple[pd.Timestamp, pd.Timestamp, bool]:
    if use_adapter_parser:
        start_dt, end_dt = _parse_date_range(start_date, end_date)
        return pd.Timestamp(start_dt), pd.Timestamp(end_dt), False
    s_raw, e_raw = pd.Timestamp(start_date), pd.Timestamp(end_date)
    bypass = bool(pd.isna(s_raw) or pd.isna(e_raw) or s_raw.tzinfo is not None or e_raw.tzinfo is not None or s_raw != s_raw.normalize() or e_raw != e_raw.normalize())
    return s_raw, e_raw, bypass


def _eval_ast_literal(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"):
        return env.get(f"self.{node.attr}", env.get(node.attr))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        vals = [_eval_ast_literal(elt, env) for elt in node.elts]
        return tuple(v for v in vals if v is not None)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ("list", "tuple", "set") and len(node.args) == 1 and not node.keywords:
            return _eval_ast_literal(node.args[0], env)
        if node.func.id == "getattr" and len(node.args) >= 3 and isinstance(node.args[1], ast.Constant) and node.args[1].value == "fundamental_table":
            return _eval_ast_literal(node.args[2], env)
    return None


def _flatten_str_values(val: Any) -> tuple[str, ...]:
    if isinstance(val, str):
        return (val,) if val else ()
    if isinstance(val, (tuple, list, set)):
        out: list[str] = []
        for item in val:
            out.extend(_flatten_str_values(item))
        return tuple(out)
    return ()


def _record_ast_bindings(stmts: Sequence[ast.stmt], env: dict[str, Any], *, class_scope: bool = False) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            val = _eval_ast_literal(stmt.value, env)
            if val is not None:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = val
                        if class_scope:
                            env[f"self.{tgt.id}"] = val
                    elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in ("self", "cls"):
                        env[f"self.{tgt.attr}"] = val
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            val = _eval_ast_literal(stmt.value, env)
            if val is not None and isinstance(stmt.target, ast.Name):
                env[stmt.target.id] = val
                if class_scope:
                    env[f"self.{stmt.target.id}"] = val


def _module_ast_bindings(src_file: str | None) -> dict[str, Any]:
    if not src_file:
        return {}
    path = Path(src_file)
    try:
        st = path.stat()
    except OSError:
        return {}
    cache_key = (str(path), st.st_mtime_ns, st.st_size)
    if (cached := _AST_MODULE_BINDINGS_CACHE.get(cache_key)) is not None:
        return cached
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, SyntaxError):
        return {}
    env: dict[str, Any] = {}
    _record_ast_bindings(tree.body, env)
    if len(_AST_MODULE_BINDINGS_CACHE) > 1024:
        _AST_MODULE_BINDINGS_CACHE.clear()
    _AST_MODULE_BINDINGS_CACHE[cache_key] = env
    return env


def _bind_for_loop(stmt: ast.For, env: dict[str, Any]) -> None:
    iter_val = _eval_ast_literal(stmt.iter, env)
    if not isinstance(iter_val, tuple) or not iter_val:
        return
    if isinstance(stmt.target, ast.Name):
        strs = _flatten_str_values(iter_val)
        if strs:
            env[stmt.target.id] = strs
    elif isinstance(stmt.target, ast.Tuple):
        for idx, tgt in enumerate(stmt.target.elts):
            if isinstance(tgt, ast.Name):
                items = [el[idx] for el in iter_val if isinstance(el, tuple) and idx < len(el)]
                strs = _flatten_str_values(items)
                if strs:
                    env[tgt.id] = strs


def _is_factor_data_fetch_call(call: ast.Call, env: Mapping[str, Any], default_fundamental_table: str) -> tuple[bool, ast.AST | None]:
    func = call.func
    attr = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
    if attr not in ("_fetch_raw_data", "_fetch_raw_data_duckdb", "fetch_factor_data"):
        return False, None
    fields_node = next((kw.value for kw in call.keywords if kw.arg == "fields"), None)
    if fields_node is None and attr != "fetch_factor_data" and call.args:
        fields_node = call.args[0]
    if fields_node is None:
        return False, None
    if attr == "fetch_factor_data":
        return True, fields_node
    tbl_node = next((kw.value for kw in call.keywords if kw.arg == "table_name"), None)
    if tbl_node is None:
        pos_idx = 3 if attr == "_fetch_raw_data" else 1
        tbl_node = call.args[pos_idx] if len(call.args) > pos_idx else None
    if tbl_node is None:
        return True, fields_node
    tbl_val = _eval_ast_literal(tbl_node, env)
    if isinstance(tbl_val, str):
        return tbl_val in ("factor_data", default_fundamental_table), fields_node
    if isinstance(tbl_val, tuple):
        return any(v in ("factor_data", default_fundamental_table) for v in tbl_val), fields_node
    if isinstance(tbl_node, ast.Name) and tbl_node.id in ("fundamental_table", "factor_table"):
        return True, fields_node
    if isinstance(tbl_node, ast.Attribute) and tbl_node.attr in ("fundamental_table", "factor_table"):
        return True, fields_node
    return False, None


def _live_class_bindings(base: type) -> dict[str, Any]:
    env: dict[str, Any] = {}
    for k, v in vars(base).items():
        if k.startswith("__"):
            continue
        if isinstance(v, str) or (isinstance(v, (tuple, list)) and all(isinstance(x, (str, tuple, list)) for x in v)):
            val = tuple(v) if isinstance(v, list) else v
            env[k] = val
            env[f"self.{k}"] = val
    return env


def _scan_method_ast(member: ast.FunctionDef | ast.AsyncFunctionDef, cls_env: Mapping[str, Any], default_fundamental_table: str, out: list[str]) -> None:
    local_env = dict(cls_env)
    for node in ast.walk(member):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            _record_ast_bindings([node], local_env)
        elif isinstance(node, ast.For):
            _bind_for_loop(node, local_env)
    for node in ast.walk(member):
        if isinstance(node, ast.Call):
            ok, fields_node = _is_factor_data_fetch_call(node, local_env, default_fundamental_table)
            if ok and fields_node is not None:
                out.extend(_flatten_str_values(_eval_ast_literal(fields_node, local_env)))


def _extract_ast_factor_data_fields(item: Any, *, default_fundamental_table: str = "factor_data") -> tuple[str, ...]:
    """Read-only static AST scan extracting literal factor_data field requests from a factor class."""
    cls = item if isinstance(item, type) else type(item)
    extracted: list[str] = []
    for base in cls.__mro__:
        if base is object or base.__name__ == "FactorBase":
            break
        cls_def = None
        src_file = None
        try:
            src_file = inspect.getsourcefile(base)
            lines, _ = inspect.getsourcelines(base)
            cls_tree = ast.parse(textwrap.dedent("".join(lines)))
            cls_def = next((n for n in cls_tree.body if isinstance(n, ast.ClassDef) and n.name == base.__name__), None)
        except Exception:
            cls_def = None
        if cls_def is not None:
            cls_env = dict(_module_ast_bindings(src_file))
            _record_ast_bindings(cls_def.body, cls_env, class_scope=True)
            for member in cls_def.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_method_ast(member, cls_env, default_fundamental_table, extracted)
            continue
        cls_env = _live_class_bindings(base)
        for member_obj in vars(base).values():
            fn = member_obj.__func__ if isinstance(member_obj, (classmethod, staticmethod)) else member_obj
            if not inspect.isfunction(fn):
                continue
            try:
                fn_lines, _ = inspect.getsourcelines(fn)
                fn_tree = ast.parse(textwrap.dedent("".join(fn_lines)))
            except Exception:
                continue
            fn_env = {**_module_ast_bindings(inspect.getsourcefile(fn)), **cls_env}
            for stmt in fn_tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_method_ast(stmt, fn_env, default_fundamental_table, extracted)
    return tuple(dict.fromkeys(extracted))


def get_batch_shared_context(factor: Any = None) -> "BatchSharedDataContext | None":
    """Return the batch shared context bound to ``factor``, if any."""
    return getattr(factor, "_batch_shared_data", None) if factor is not None else None


def _clone_attr(value: Any) -> Any:
    if isinstance(value, Mapping): return {k: _clone_attr(v) for k, v in value.items()}
    return [_clone_attr(v) for v in value] if isinstance(value, list) else ({_clone_attr(v) for v in value} if isinstance(value, set) else value)


def _apply_money_norm(df: pd.DataFrame, money_freq: str, keep_paused: bool) -> pd.DataFrame:
    out = normalize_price_money(df, source="local", frequency=money_freq)
    return out.drop(columns="paused") if (not keep_paused and "paused" in out.columns) else out


def _freeze_pa_array(arr: Any) -> None:
    pa_arr = getattr(arr, "_pa_array", None)
    if pa_arr is None: return
    chunks = pa_arr.chunks if isinstance(pa_arr, pa.ChunkedArray) else [pa_arr]
    if all(not b.is_mutable for ch in chunks for b in ch.buffers() if b is not None): return
    frozen = [pa.Array.from_buffers(ch.type, len(ch), [None if b is None else pa.py_buffer(memoryview(b).toreadonly()) for b in ch.buffers()], null_count=ch.null_count, offset=ch.offset) for ch in chunks]
    arr._pa_array = pa.chunked_array(frozen, type=pa_arr.type) if isinstance(pa_arr, pa.ChunkedArray) else frozen[0]


def _freeze_array_buffers(vals: Any) -> None:
    if getattr(getattr(vals, "dtype", None), "kind", None) == "O": return
    if isinstance(vals, pd.arrays.ArrowExtensionArray):
        _freeze_pa_array(vals); return
    for target in (getattr(vals, "_ndarray", None), getattr(vals, "_data", None), getattr(vals, "_mask", None), getattr(vals, "_codes", None), vals):
        if target is not None and hasattr(target, "flags"):
            try: target.flags.writeable = False
            except (AttributeError, ValueError): pass


def _freeze_index_buffers(idx: pd.Index) -> None:
    if isinstance(idx, pd.RangeIndex): return
    if isinstance(idx, pd.MultiIndex):
        for lvl in idx.levels: _freeze_array_buffers(lvl._values)
        for code_arr in idx.codes: _freeze_array_buffers(code_arr)
    else:
        _freeze_array_buffers(idx._values)


def _isolate_index(idx: pd.Index) -> pd.Index:
    if isinstance(idx, pd.RangeIndex): return idx.copy(deep=False)
    if isinstance(idx, pd.MultiIndex):
        new_levels = []
        for lvl in idx.levels:
            if getattr(lvl.dtype, "kind", None) == "O": new_levels.append(lvl.copy(deep=True))
            else: _freeze_index_buffers(lvl); new_levels.append(lvl.copy(deep=False))
        for code_arr in idx.codes: _freeze_array_buffers(code_arr)
        return pd.MultiIndex(levels=new_levels, codes=idx.codes, names=list(idx.names), copy=False, verify_integrity=False)
    if getattr(idx.dtype, "kind", None) == "O": return idx.copy(deep=True)
    _freeze_index_buffers(idx); return idx.copy(deep=False)


def freeze_pandas_buffers(obj: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Mark numeric/datetime/mask/index buffers read-only (skip object arrays so Cython ops work)."""
    if (mgr := getattr(obj, "_mgr", None)) is not None:
        for blk in mgr.blocks:
            if getattr(blk.dtype, "kind", None) != "O": _freeze_array_buffers(blk.values)
    if hasattr(obj, "index"): _freeze_index_buffers(obj.index)
    if isinstance(obj, pd.DataFrame): _freeze_index_buffers(obj.columns)
    return obj


def _arrow_ipc_write(df: pd.DataFrame, path: Path, *, preserve_index: bool = False) -> None:
    """Write a DataFrame to an uncompressed Arrow IPC file suitable for read-only mmap."""
    saved_attrs = df.attrs
    df.attrs = {}
    try:
        table = pa.Table.from_pandas(df, preserve_index=preserve_index)
    finally:
        df.attrs = saved_attrs
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def _arrow_ipc_read(path: Path, *, arrow_strings: bool = False) -> pd.DataFrame:
    """Memory-map an Arrow IPC file read-only into pandas with split blocks (zero-copy, writeable=False)."""
    mm = pa.memory_map(str(path), "r")
    try:
        table = ipc.open_file(mm).read_all()
    finally:
        mm.close()
    kw = (
        {"types_mapper": lambda dt: pd.ArrowDtype(dt) if (pa.types.is_string(dt) or pa.types.is_large_string(dt)) else None}
        if arrow_strings else {}
    )
    df = table.to_pandas(split_blocks=True, **kw)
    freeze_pandas_buffers(df)
    return df


def _ro_view(obj: pd.DataFrame | pd.Series, cols: Sequence[str] | None = None, attrs: Mapping[str, Any] | None = None, overrides: Mapping[str, Any] | None = None):
    ix = _isolate_index(obj.index)
    def _share_values(vals: Any) -> Any:
        if isinstance(vals, pd.arrays.ArrowExtensionArray):
            # Fresh wrapper shares immutable Arrow buffers while isolating view-level reassignment.
            return pd.arrays.ArrowExtensionArray(vals._pa_array)
        return vals.copy() if getattr(vals.dtype, "kind", None) == "O" else vals
    if isinstance(obj, pd.Series):
        view = pd.Series(_share_values(obj._values), index=ix, name=obj.name, copy=False)
    else:
        col_list, ovr = (list(obj.columns) if cols is None else cols), (overrides or {})
        view = pd.DataFrame({c: (ovr[c] if c in ovr else _share_values(obj[c]._values)) for c in col_list}, index=ix, copy=False)
        view.columns = _isolate_index(view.columns)
    freeze_pandas_buffers(view)
    view.attrs = _clone_attr(dict(attrs if attrs is not None else getattr(obj, "attrs", {}) or {}))
    return view


def _series_nbytes(series: pd.Series) -> int:
    return 0 if series.empty else int(series.memory_usage(index=True, deep=True))


def _frame_nbytes(df: pd.DataFrame) -> int:
    if df.empty and len(df.index) == 0 and len(df.columns) == 0:
        return 0
    return int(df.memory_usage(index=True, deep=True).sum())


def _pricing_schema_signature(pricing: pd.Series) -> tuple[Any, ...]:
    idx = pricing.index
    dtypes = (
        tuple(str(level.dtype) for level in idx.levels)
        if isinstance(idx, pd.MultiIndex)
        else (str(idx.dtype),)
    )
    return (tuple(idx.names), dtypes, str(pricing.dtype))


def _pricing_snapshot_token(pricing: pd.Series) -> str:
    if not isinstance(pricing, pd.Series):
        return f"nonseries:{type(pricing).__module__}.{type(pricing).__qualname__}:{id(pricing)}"
    idx_names, idx_dtypes, price_dtype = _pricing_schema_signature(pricing)
    sig = hashlib.sha256(
        json.dumps(
            {
                "index_names": list(idx_names),
                "index_dtypes": list(idx_dtypes),
                "price_dtype": price_dtype,
            },
            sort_keys=True,
            default=repr,
        ).encode("utf-8")
    )
    try:
        sig.update(pd.util.hash_pandas_object(pricing, index=True).values.tobytes())
        if pd.api.types.is_object_dtype(pricing.dtype):
            # pandas may hash object floats and their string representations identically.
            value_types = pricing.map(lambda value: f"{type(value).__module__}.{type(value).__qualname__}")
            sig.update(pd.util.hash_pandas_object(value_types, index=False).values.tobytes())
    except TypeError:
        return f"unhashable:{id(pricing)}:{len(pricing)}"
    return sig.hexdigest()


def _pricing_date_bounds(pricing: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if not isinstance(pricing, pd.Series) or pricing.empty or not isinstance(pricing.index, pd.MultiIndex) or pricing.index.nlevels != 2:
        return None
    names = list(pricing.index.names)
    if names in (["asset", "date"], [None, None]):
        date_lvl = 1
    elif names == ["date", "asset"]:
        date_lvl = 0
    else:
        return None
    dates = pd.to_datetime(pricing.index.get_level_values(date_lvl), errors="coerce")
    if dates.isna().any() or dates.tz is not None or not dates.equals(dates.normalize()):
        return None
    return pd.Timestamp(dates.min()), pd.Timestamp(dates.max())


def _slice_pricing_for_stocks(pricing: pd.Series, req_stocks: frozenset[str]) -> pd.Series:
    if pricing.empty or not isinstance(pricing.index, pd.MultiIndex):
        return pricing
    asset_lvl = "asset" if "asset" in (pricing.index.names or ()) else 0
    assets = pricing.index.get_level_values(asset_lvl)
    if set(assets.unique()) <= req_stocks:
        return pricing
    saved_attrs = dict(getattr(pricing, "attrs", {}) or {})
    sub = pricing.loc[assets.isin(req_stocks)]
    sub.attrs = saved_attrs
    return sub


def _source_identity(factor: Any, adapter: Any, feed: Any, config: Any) -> tuple[Any, ...]:
    from utils.data_store import digest
    db_raw = adapter.duckdb_path if adapter is not None else (getattr(feed, "path", None) or getattr(factor, "duckdb_path", None))
    pq_raw = adapter.parquet_dir if adapter is not None else getattr(factor, "parquet_dir", None)
    bindings = digest((getattr(adapter, "data_bindings", None) if adapter is not None else (getattr(feed, "bindings", None) or getattr(factor, "data_bindings", None))) or {})
    policy = getattr(adapter, "source_policy", None) if adapter is not None else getattr(factor, "source_policy", None)
    db_path, pq_dir = (str(Path(db_raw).resolve()) if db_raw else None), (str(Path(pq_raw).resolve()) if pq_raw else None)
    cfg_digest = digest(config.as_dict()) if hasattr(config, "as_dict") else repr(config)
    if db_path is None and pq_dir is None:
        return ("conn", id(getattr(factor, "db_connection", None) or getattr(feed, "connection", None)), bindings, policy, cfg_digest)
    return ("path", db_path, pq_dir, bindings, policy, cfg_digest)


@dataclass(frozen=True)
class NeutralizationExposureSnapshot:
    """Immutable batch snapshot of daily neutralization exposures and tradability."""
    market_cap_wide: pd.DataFrame; industry_wide: pd.DataFrame; tradable_rows: pd.MultiIndex
    exposure_revision: str; start_date: str; end_date: str

def _empty_tradable_index() -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([pd.DatetimeIndex([], name="date"), pd.Index([], dtype=object, name="stock_code")])

def _normalize_tradable_index(idx: pd.MultiIndex | None) -> pd.MultiIndex:
    if idx is None or len(idx) == 0: return _empty_tradable_index()
    dates = pd.DatetimeIndex(pd.to_datetime(idx.get_level_values(0))).normalize().as_unit("ns")
    return pd.MultiIndex.from_arrays([dates, pd.Index(idx.get_level_values(1), dtype=object)], names=["date", "stock_code"]).sort_values()

def _exposure_nbytes(snap: NeutralizationExposureSnapshot) -> int:
    return _frame_nbytes(snap.market_cap_wide) + _frame_nbytes(snap.industry_wide) + (0 if len(snap.tradable_rows) == 0 else int(snap.tradable_rows.memory_usage(deep=True)))

def _fq_table(ident: tuple[str, str, str]) -> str:
    from utils.data_store import quote
    return f"{quote(ident[0])}.{quote(ident[1])}.{quote(ident[2])}"

def _table_columns_ci_fq(cur: Any, ident: tuple[str, str, str]) -> set[str]:
    cat, sch, tbl = ident
    if not _table_exists_fq(cur, cat, sch, tbl): return set()
    return {str(row[0]).lower() for row in cur.execute(f"DESCRIBE {_fq_table(ident)}").fetchall()}

def _catalog_bindings(catalogs: Sequence[Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(r[1]), str(Path(r[2]).resolve())) for r in catalogs if len(r) >= 3 and r[2]))


def _catalog_oids(handle: Any) -> tuple[tuple[str, str, int], ...]:
    rows = handle.execute("SELECT database_oid, database_name, path FROM duckdb_databases() WHERE NOT internal").fetchall()
    return tuple(sorted((str(name), "" if not path else str(Path(path).resolve()), int(oid)) for oid, name, path in rows))

def _exposure_db_key(conn: Any, db_path: str | Path | None, catalogs: Sequence[Any]) -> Any:
    bindings = _catalog_bindings(catalogs)
    if db_path is not None:
        resolved = str(Path(db_path).resolve())
        return (resolved, bindings) if bindings else resolved
    return bindings if bindings else ("conn", id(conn))

@contextmanager
def _isolated_read_cursor(conn: Any, cur_db: str, cur_schema: str, search_path: str):
    """Open an isolated read-only MVCC snapshot cursor without touching caller transactions."""
    from utils.data_store import quote
    with conn.cursor() as cur:
        if cur.execute("SELECT current_database(), current_schema()").fetchone() != (cur_db, cur_schema):
            cur.execute(f"USE {quote(cur_db)}.{quote(cur_schema)}")
        if search_path:
            cur.execute("SET search_path = ?", [search_path])
        cur.execute("BEGIN TRANSACTION READ ONLY")
        try:
            yield cur
        finally:
            cur.execute("ROLLBACK")

def _exposure_file_stamp(conn: Any, catalogs: Sequence[Any]) -> tuple[Any, ...] | None:
    try: mode = conn.execute("SELECT current_setting('access_mode')").fetchone()
    except duckdb.Error: return None
    if not mode or str(mode[0]).lower() != "read_only": return None
    bindings = _catalog_bindings(catalogs)
    if not bindings: return None
    file_stamps: dict[str, Any] = {}
    stamps: list[Any] = []
    for alias, p in bindings:
        if p not in file_stamps:
            try:
                st = os.stat(p); wp = p + ".wal"; wst = os.stat(wp) if os.path.exists(wp) else None
                with open(p, "rb") as fh: hdr = hashlib.sha256(fh.read(12288)).digest()
                file_stamps[p] = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, hdr, (wst.st_size, wst.st_mtime_ns) if wst else None)
            except OSError: return None
        stamps.append((alias, p, *file_stamps[p]))
    return tuple(stamps)

def _exposure_rev_digest(rev_raw: Any, role_idents: tuple[tuple[str, str, str], ...], cur_db: str, cur_schema: str) -> str:
    default_idents = (
        (cur_db, cur_schema, "factor_data"),
        (cur_db, cur_schema, "price_data"),
        (cur_db, cur_schema, "industry_membership"),
    )
    return format_exposure_revision(rev_raw if role_idents == default_idents else (role_idents, rev_raw))

_EXPOSURE_REBOUND = object()
_INDUSTRY_ARROW_DTYPE = pd.ArrowDtype(pa.string())

def _slice_exposure_snapshot(snap: NeutralizationExposureSnapshot, *, start_ts: pd.Timestamp, end_ts: pd.Timestamp, start_date: str, end_date: str, req_stocks: frozenset[str] | None) -> NeutralizationExposureSnapshot:
    cap = snap.market_cap_wide
    if len(cap.index) == 0:
        cap_view = _ro_view(cap)
    else:
        cap_mask = (cap.index >= start_ts) & (cap.index <= end_ts)
        all_cap = req_stocks is None or set(cap.columns) <= req_stocks
        cap_view = _ro_view(cap) if (bool(cap_mask.all()) and all_cap) else _ro_view(cap.loc[cap_mask], cols=(None if all_cap else [c for c in cap.columns if c in req_stocks]))
    ind = snap.industry_wide
    if len(ind.index) == 0:
        ind_view = _ro_view(ind)
    else:
        prior = ind.index[ind.index < start_ts]
        in_win = (ind.index >= start_ts) & (ind.index <= end_ts)
        ind_mask = ((ind.index == prior[-1]) | in_win) if len(prior) else in_win
        all_ind = req_stocks is None or set(ind.columns) <= req_stocks
        ind_view = _ro_view(ind) if (bool(ind_mask.all()) and all_ind) else _ro_view(ind.loc[ind_mask], cols=(None if all_ind else [c for c in ind.columns if c in req_stocks]))
    trad = snap.tradable_rows
    if len(trad):
        t_mask = (trad.get_level_values(0) >= start_ts) & (trad.get_level_values(0) <= end_ts)
        if req_stocks is not None: t_mask = t_mask & trad.get_level_values(1).isin(req_stocks)
        trad_view = _isolate_index(trad if bool(np.asarray(t_mask).all()) else trad[t_mask])
    else:
        trad_view = _empty_tradable_index()
    return NeutralizationExposureSnapshot(cap_view, ind_view, trad_view, snap.exposure_revision, start_date, end_date)


@dataclass
class _CachedPanelEntry:
    key: tuple[Any, ...]; scope: tuple[Any, ...]; start_ts: pd.Timestamp; end_ts: pd.Timestamp; stocks: frozenset[str]
    frame: pd.DataFrame; size_bytes: int; intraday: bool; profile: Any = None; missing_optional: set[str] = field(default_factory=set)
    money_norm_checked: bool = False; money_norm_needed: bool = False; normalized_money_arr: Any = None; money_placeholder_mask: np.ndarray | None = None
    projection_revision: Any = None


class BatchSharedDataContext:
    """In-memory batch data sharing with unified LRU budget (2048 MiB default, 512 MiB 5m cap)."""

    def __init__(self, *, max_panel_memory_mb: float = DEFAULT_SHARED_PANEL_MAX_MB, max_shared_memory_mb: float | None = None, max_5m_panel_memory_mb: float | None = None, preload_common_daily: bool = True, planned_factor_count: int = 1, price_fetcher: Any = None, price_fetcher_factory: Callable[[], Any] | None = None, use_batch_shared_returns: bool = True) -> None:
        raw_max_mb = max_panel_memory_mb if max_shared_memory_mb is None else max_shared_memory_mb
        self.max_panel_memory_mb = max(0.0, float(raw_max_mb))
        cap_5m = DEFAULT_SHARED_5M_PANEL_MAX_MB if max_5m_panel_memory_mb is None else float(max_5m_panel_memory_mb)
        self.max_5m_panel_memory_mb = max(0.0, min(self.max_panel_memory_mb, cap_5m))
        self.preload_common_daily, self.planned_factor_count = bool(preload_common_daily), max(1, int(planned_factor_count))
        self._price_fetcher, self._owns_price_fetcher, self._price_fetcher_factory = price_fetcher, False, price_fetcher_factory
        self.use_batch_shared_returns, self._lock, self._closed = bool(use_batch_shared_returns), threading.RLock(), False
        self._panels: OrderedDict[tuple[Any, ...], _CachedPanelEntry] = OrderedDict()
        self._panel_bytes = self._intraday_bytes = self._pricing_bytes = self._forward_returns_bytes = self._exposure_bytes = 0
        self._inflight: dict[tuple[Any, ...], threading.Event] = {}
        self._pricing_cache: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        self._pricing_sizes: dict[tuple[Any, ...], int] = {}
        self._forward_returns_cache: OrderedDict[tuple[Any, ...], pd.DataFrame] = OrderedDict()
        self._forward_returns_sizes: dict[tuple[Any, ...], int] = {}
        self._exposure_cache: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        self._exposure_sizes: dict[tuple[Any, ...], int] = {}
        self._exposure_revisions: dict[tuple[Any, ...], tuple[tuple[Any, ...], str]] = {}
        self._verified_pricing_views: dict[int, tuple[weakref.ref, weakref.ref, tuple[Any, ...], tuple[Any, ...]]] = {}
        self._planned_fields: dict[str, set[str]] = {}
        self._oversized_aux_tables: set[str] = set()
        self._stats = {
            "panel_hits": 0, "panel_misses": 0, "panel_evictions": 0, "panel_oversized_skips": 0,
            "pricing_hits": 0, "pricing_misses": 0, "pricing_oversized_skips": 0,
            "forward_returns_hits": 0, "forward_returns_misses": 0, "forward_returns_oversized_skips": 0,
            "exposure_hits": 0, "exposure_misses": 0, "exposure_oversized_skips": 0,
            "shared_evictions": 0, "peak_panel_bytes": 0, "peak_shared_bytes": 0,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, factors_or_classes: Iterable[Any] = (), price_fetcher: Any = None, price_fetcher_factory: Callable[[], Any] | None = None) -> "BatchSharedDataContext | None":
        if config.get("batch_shared_data", True) is False: return None
        items, max_5m = list(factors_or_classes), config.get("shared_5m_panel_max_mb")
        shared_mb = config.get("shared_memory_max_mb", config.get("max_shared_memory_mb", config.get("shared_panel_max_mb", DEFAULT_SHARED_PANEL_MAX_MB)))
        ctx = cls(max_panel_memory_mb=float(shared_mb), max_5m_panel_memory_mb=(None if max_5m is None else float(max_5m)), preload_common_daily=bool(config.get("shared_panel_preload_common", True)), planned_factor_count=max(1, len(items)), price_fetcher=price_fetcher, price_fetcher_factory=price_fetcher_factory, use_batch_shared_returns=bool(config.get("use_batch_shared_returns", True)))
        if items:
            ctx.register_factor_contracts(
                items,
                default_price_table=str(config.get("price_table", "price_data")),
                default_fundamental_table=str(config.get("fundamental_table", "factor_data")),
            )
        return ctx

    def register_factor_contracts(
        self,
        factors_or_classes: Iterable[Any],
        *,
        default_price_table: str = "price_data",
        default_fundamental_table: str = "factor_data",
    ) -> None:
        items = list(factors_or_classes)
        with self._lock:
            self.planned_factor_count = max(self.planned_factor_count, len(items))
            for item in items:
                try:
                    contract = resolve_factor_contract(item)
                except Exception:
                    contract = None
                if contract is not None and contract.required_fields:
                    for tbl in (contract.required_tables or (default_price_table,)):
                        self._planned_fields.setdefault(tbl, set()).update(contract.required_fields)
                    if contract.required_tables is None:
                        self._planned_fields.setdefault("__bar_default__", set()).update(contract.required_fields)
                target_fund_table = str(getattr(item, "fundamental_table", None) or default_fundamental_table or "factor_data")
                ast_fields = _extract_ast_factor_data_fields(item, default_fundamental_table=target_fund_table)
                if ast_fields:
                    self._planned_fields.setdefault(target_fund_table, set()).update(ast_fields)
    def _planned_fields_for(self, *table_names: str, is_bar_feed: bool) -> list[str]:
        with self._lock:
            fields = [f for tbl in table_names for f in sorted(self._planned_fields.get(tbl, ()))]
            if is_bar_feed: fields.extend(sorted(self._planned_fields.get("__bar_default__", ())))
        return list(dict.fromkeys(fields))
    def planned_aux_tables(self, *, price_table: str = "price_data") -> list[str]:
        with self._lock:
            return sorted(tbl for tbl, flds in self._planned_fields.items() if flds and tbl != "__bar_default__" and tbl != price_table and not tbl.startswith("price_data"))
    @staticmethod
    def _probe_aux_target(probe: Any, table_name: str) -> tuple[Any, Any, Any, Any] | None:
        feed = getattr(getattr(getattr(probe, "slot", None), "aux_features", None), "feed", None)
        if feed is None:
            return None
        adapter = getattr(probe, "_duckdb_adapter", None) or getattr(feed, "adapter", None)
        config = adapter.data_config if adapter is not None else probe._get_local_data_config()
        dataset = config.dataset(config.factor_table if table_name == "factor_data" else table_name)
        conn = adapter._get_connection() if adapter is not None else (getattr(probe, "db_connection", None) or getattr(feed, "connection", None))
        return feed, adapter, dataset, conn

    def available_aux_fields(self, probe: Any, table_name: str, panel_reader_cls: Any = None) -> list[str]:
        target = self._probe_aux_target(probe, table_name)
        if target is None: return []
        _, adapter, dataset, conn = target
        if panel_reader_cls is None:
            from utils.slots import resolve_slot_runtime
            panel_reader_cls = resolve_slot_runtime("jq_ashare_local").panel_reader_cls
        avail_src = _expandable_source_columns(conn, dataset, adapter, panel_reader_cls)
        if not avail_src: return []
        excluded = {"date", "code", "stock_code", dataset.date_column, dataset.stock_column}
        return [f for f in self._planned_fields_for(table_name, dataset.table, is_bar_feed=False) if f not in excluded and f in avail_src]

    def _panel_budget_bytes(self) -> int:
        return int(max(0.0, float(self.max_panel_memory_mb)) * 1024 * 1024)

    def _fits_preflight_budget(self, conn: Any, adapter: Any, dataset: Any, start_ts: pd.Timestamp, end_ts: pd.Timestamp, stocks: Sequence[str], cols: Sequence[str], *, budget_bytes: int) -> bool:
        if budget_bytes <= 0 or not stocks: return False
        est_bytes = _estimate_panel_bytes(start_ts, end_ts, len(stocks), len(cols))
        if est_bytes > budget_bytes: return False
        actual_bytes = _preflight_actual_bytes(conn, adapter, dataset, start_ts, end_ts, stocks, cols)
        return actual_bytes is not None and max(est_bytes, actual_bytes) <= budget_bytes

    def preflight_preload_budget(self, probe: Any, table_name: str, *, start_date: Any, end_date: Any, cols: Sequence[str], is_bar_feed: bool) -> bool:
        stocks = getattr(probe, "all_stocks", None) or ()
        if self._closed or self.max_panel_memory_mb <= 0.0 or not stocks or not start_date or not end_date: return False
        if not is_bar_feed:
            target = self._probe_aux_target(probe, table_name)
            if target is None: return False
            _, adapter, dataset, conn = target
            with self._lock:
                if dataset.table in self._oversized_aux_tables: return False
            start_ts, end_ts, bypass = _resolve_query_dates(str(start_date), str(end_date), use_adapter_parser=(adapter is not None))
            if bypass: return False
            with fetcher_lock(conn):
                return self._fits_preflight_budget(conn, adapter, dataset, start_ts, end_ts, stocks, list(cols), budget_bytes=self._panel_budget_bytes())
        feed = getattr(getattr(probe, "slot", None), "bar_feed", None)
        if feed is None: return False
        adapter = getattr(probe, "_duckdb_adapter", None) or getattr(feed, "adapter", None)
        config = adapter.data_config if adapter is not None else probe._get_local_data_config()
        freq_str = getattr(probe, "data_frequency", "daily"); parsed = Frequency.parse(freq_str)
        if not parsed.is_valid: return False
        intraday = parsed.kind != "session"
        from utils.slots import resolve_slot_runtime
        panel_reader_cls = resolve_slot_runtime("jq_ashare_local").panel_reader_cls
        catalog_entry = _resolve_catalog_entry(panel_reader_cls, config, freq_str, adapter=adapter, fallback_conn=(getattr(probe, "db_connection", None) or getattr(feed, "connection", None)))
        dataset = config.dataset(catalog_entry.table_name if catalog_entry is not None else parsed.table_name)
        conn = adapter._get_connection() if adapter is not None else (getattr(probe, "db_connection", None) or getattr(feed, "connection", None))
        use_adapter_parser = adapter is not None and catalog_entry is not None and catalog_entry.timestamp_semantics != "UTC_bar_start" and isinstance(start_date, str) and isinstance(end_date, str)
        start_ts, end_ts, bypass = _resolve_query_dates(start_date, end_date, use_adapter_parser=use_adapter_parser)
        if bypass: return False
        excluded = {dataset.date_column, dataset.stock_column, "date", "stock_code", "code"}
        base = [c for c in cols if c not in excluded]
        if getattr(probe, "pit_enabled", False) and (pit_col := getattr(probe, "pit_factor_column", "factor")) not in base:
            base.append(pit_col)
        avail_src = _expandable_source_columns(conn, dataset, adapter, panel_reader_cls, start_ts, end_ts)
        extra = [pf for pf in self._planned_fields_for(table_name, dataset.table, is_bar_feed=True) if pf not in excluded and pf not in base and pf in avail_src]
        if not intraday and self.preload_common_daily and self.planned_factor_count > 1 and self.max_panel_memory_mb >= 64.0 and avail_src and catalog_entry is not None and catalog_entry.timestamp_semantics != "UTC_bar_start":
            extra.extend(cf for cf in COMMON_DAILY_PRICE_FIELDS if cf in avail_src and cf not in base and cf not in extra)
        check_cols = [*base, *extra]
        if "money" in check_cols and "paused" not in check_cols and (not avail_src or "paused" in avail_src):
            check_cols.append("paused")
        limit = int((self.max_5m_panel_memory_mb if intraday else self.max_panel_memory_mb) * 1024 * 1024)
        with fetcher_lock(conn):
            return self._fits_preflight_budget(conn, adapter, dataset, start_ts, end_ts, stocks, check_cols, budget_bytes=limit)

    def mark_aux_oversized(self, probe: Any, table_name: str) -> None:
        try:
            target = self._probe_aux_target(probe, table_name)
            if target is not None:
                dataset_table = target[2].table
            else:
                adapter = getattr(probe, "_duckdb_adapter", None)
                config = adapter.data_config if adapter is not None else probe._get_local_data_config()
                dataset_table = config.dataset(config.factor_table if table_name == "factor_data" else table_name).table
        except Exception:
            dataset_table = table_name
        with self._lock:
            self._oversized_aux_tables.add(dataset_table)
    def _total_shared_bytes(self) -> int:
        return self._panel_bytes + self._pricing_bytes + self._forward_returns_bytes + self._exposure_bytes
    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return {
                **self._stats,
                "cached_panels": len(self._panels), "current_panel_bytes": self._panel_bytes, "current_intraday_bytes": self._intraday_bytes,
                "cached_pricing": len(self._pricing_cache), "current_pricing_bytes": self._pricing_bytes,
                "cached_forward_returns": len(self._forward_returns_cache), "current_forward_returns_bytes": self._forward_returns_bytes,
                "cached_exposures": len(self._exposure_cache), "current_exposure_bytes": self._exposure_bytes,
                "current_shared_bytes": self._total_shared_bytes(),
            }
    def close(self) -> None:
        with self._lock:
            self._closed = True; self._panels.clear(); self._pricing_cache.clear(); self._pricing_sizes.clear()
            self._forward_returns_cache.clear(); self._forward_returns_sizes.clear()
            self._exposure_cache.clear(); self._exposure_sizes.clear(); self._exposure_revisions.clear()
            self._verified_pricing_views.clear()
            self._panel_bytes = self._intraday_bytes = self._pricing_bytes = self._forward_returns_bytes = self._exposure_bytes = 0
            fetcher, self._price_fetcher, self._owns_price_fetcher = (self._price_fetcher if self._owns_price_fetcher else None), None, False
        if fetcher is not None and hasattr(fetcher, "close"):
            try: fetcher.close()
            except Exception: logger.warning("Failed to close shared PriceFetcher", exc_info=True)
    def get_price_fetcher(self, *, duckdb_path: str | None = None, price_table: str | None = None, parquet_dir: str | None = None, data_config_path: str | None = None, price_fetcher: Any = None) -> Any:
        del duckdb_path, price_table, parquet_dir, data_config_path
        if price_fetcher is not None: return price_fetcher
        with self._lock:
            if self._price_fetcher is not None: return self._price_fetcher
            if self._price_fetcher_factory is not None:
                self._price_fetcher, self._owns_price_fetcher = self._price_fetcher_factory(), True; return self._price_fetcher
        raise ValueError("price_fetcher or price_fetcher_factory is required")
    def _single_flight(self, inflight_key: tuple[Any, ...], lookup_fn: Callable[[], Any], load_fn: Callable[[], Any]) -> Any:
        while True:
            with self._lock:
                if (hit := lookup_fn()) is not None: return hit
                if (event := self._inflight.get(inflight_key)) is None: event = self._inflight[inflight_key] = threading.Event(); break
            event.wait()
        try: return load_fn()
        finally:
            with self._lock:
                if self._inflight.get(inflight_key) is event: self._inflight.pop(inflight_key, None)
                event.set()
    def _evict_for_bytes_locked(self, needed: int, intraday: bool, keep_key: Any = None, *, allow_exposure_eviction: bool = False) -> tuple[bool, int, int]:
        total_limit = int(self.max_panel_memory_mb * 1024 * 1024); kind_limit = int(self.max_5m_panel_memory_mb * 1024 * 1024) if intraday else total_limit
        if not allow_exposure_eviction and self._exposure_bytes + needed > total_limit:
            return False, total_limit, kind_limit
        def _fits() -> bool:
            return self._total_shared_bytes() + needed <= total_limit and (not intraday or self._intraday_bytes + needed <= kind_limit)
        for k in list(self._panels.keys()):
            if _fits(): return True, total_limit, kind_limit
            if k == keep_key: continue
            ev = self._panels.pop(k); self._panel_bytes -= ev.size_bytes
            if ev.intraday: self._intraday_bytes -= ev.size_bytes
            self._stats["panel_evictions"] += 1; self._stats["shared_evictions"] += 1
        if self._total_shared_bytes() + needed > total_limit:
            for k in list(self._forward_returns_cache.keys()):
                if _fits(): break
                self._forward_returns_cache.pop(k); self._forward_returns_bytes -= self._forward_returns_sizes.pop(k, 0); self._stats["shared_evictions"] += 1
        if self._total_shared_bytes() + needed > total_limit:
            for k in list(self._pricing_cache.keys()):
                if _fits(): break
                self._pricing_cache.pop(k); self._pricing_bytes -= self._pricing_sizes.pop(k, 0); self._stats["shared_evictions"] += 1
        if allow_exposure_eviction and self._total_shared_bytes() + needed > total_limit:
            for k in list(self._exposure_cache.keys()):
                if _fits(): break
                self._exposure_cache.pop(k); self._exposure_bytes -= self._exposure_sizes.pop(k, 0); self._stats["shared_evictions"] += 1
        return _fits(), total_limit, kind_limit
    def _store_entry_locked(self, entry: _CachedPanelEntry) -> bool:
        total_limit = int(self.max_panel_memory_mb * 1024 * 1024); kind_limit = int(self.max_5m_panel_memory_mb * 1024 * 1024) if entry.intraday else total_limit
        if entry.size_bytes > kind_limit or entry.size_bytes > total_limit: self._stats["panel_oversized_skips"] += 1; return False
        for k in [k for k, v in self._panels.items() if v.scope == entry.scope and v.start_ts == entry.start_ts and v.end_ts == entry.end_ts and v.stocks == entry.stocks and set(v.frame.columns) <= set(entry.frame.columns)]:
            old = self._panels.pop(k); self._panel_bytes -= old.size_bytes
            if old.intraday: self._intraday_bytes -= old.size_bytes
        ok, _, _ = self._evict_for_bytes_locked(entry.size_bytes, entry.intraday)
        if not ok: self._stats["panel_oversized_skips"] += 1; return False
        freeze_pandas_buffers(entry.frame); self._panels[entry.key] = entry; self._panel_bytes += entry.size_bytes
        if entry.intraday: self._intraday_bytes += entry.size_bytes
        self._stats["peak_panel_bytes"] = max(self._stats["peak_panel_bytes"], self._panel_bytes)
        self._stats["peak_shared_bytes"] = max(self._stats["peak_shared_bytes"], self._total_shared_bytes()); return True
    def _store_pricing_locked(self, key: tuple[Any, ...], item: tuple[Any, ...], size_bytes: int) -> bool:
        total_limit = int(self.max_panel_memory_mb * 1024 * 1024)
        if self._closed or self.max_panel_memory_mb <= 0.0 or size_bytes > total_limit:
            self._stats["pricing_oversized_skips"] += 1; return False
        if key in self._pricing_cache:
            self._pricing_cache.pop(key); self._pricing_bytes -= self._pricing_sizes.pop(key, 0)
        ok, _, _ = self._evict_for_bytes_locked(size_bytes, False)
        if not ok: self._stats["pricing_oversized_skips"] += 1; return False
        self._pricing_cache[key] = item; self._pricing_sizes[key] = size_bytes; self._pricing_bytes += size_bytes
        self._stats["peak_shared_bytes"] = max(self._stats["peak_shared_bytes"], self._total_shared_bytes()); return True
    def _store_forward_returns_locked(self, key: tuple[Any, ...], fwd: pd.DataFrame, size_bytes: int) -> bool:
        total_limit = int(self.max_panel_memory_mb * 1024 * 1024)
        if self._closed or self.max_panel_memory_mb <= 0.0 or size_bytes > total_limit:
            self._stats["forward_returns_oversized_skips"] += 1; return False
        if key in self._forward_returns_cache:
            self._forward_returns_cache.pop(key); self._forward_returns_bytes -= self._forward_returns_sizes.pop(key, 0)
        ok, _, _ = self._evict_for_bytes_locked(size_bytes, False)
        if not ok: self._stats["forward_returns_oversized_skips"] += 1; return False
        self._forward_returns_cache[key] = fwd; self._forward_returns_sizes[key] = size_bytes; self._forward_returns_bytes += size_bytes
        self._stats["peak_shared_bytes"] = max(self._stats["peak_shared_bytes"], self._total_shared_bytes()); return True

    def _store_exposure_locked(self, key: tuple[Any, ...], item: tuple[Any, ...], size_bytes: int) -> bool:
        total_limit = int(self.max_panel_memory_mb * 1024 * 1024)
        if self._closed or self.max_panel_memory_mb <= 0.0 or size_bytes > total_limit:
            self._stats["exposure_oversized_skips"] += 1; return False
        if key in self._exposure_cache:
            self._exposure_cache.pop(key); self._exposure_bytes -= self._exposure_sizes.pop(key, 0)
        ok, _, _ = self._evict_for_bytes_locked(size_bytes, False, allow_exposure_eviction=True)
        if not ok:
            self._stats["exposure_oversized_skips"] += 1; return False
        self._exposure_cache[key] = item; self._exposure_sizes[key] = size_bytes; self._exposure_bytes += size_bytes
        self._stats["peak_shared_bytes"] = max(self._stats["peak_shared_bytes"], self._total_shared_bytes()); return True

    def get_or_load_neutralization_exposures(self, conn: Any, *, start_date: str, end_date: str, stocks: Sequence[str] | None = None, db_path: str | Path | None = None, fundamental_table: str = "factor_data", price_table: str = "price_data", industry_table: str = "industry_membership", data_config_path: str | None = None) -> NeutralizationExposureSnapshot:
        """Load log market cap, sw_l1_code snapshots, and tradable_rows once per batch revision."""
        from utils.dynamic_stock_pool import DynamicStockPoolManager
        start_ts, end_ts = pd.Timestamp(start_date).normalize().as_unit("ns"), pd.Timestamp(end_date).normalize().as_unit("ns")
        if pd.isna(start_ts) or pd.isna(end_ts) or start_ts > end_ts:
            raise ValueError(f"Invalid exposure date range: {start_date!r}..{end_date!r}")
        req_stocks = None if stocks is None else frozenset(stocks)
        req_stocks_key = None if req_stocks is None else tuple(sorted(req_stocks))
        role_tables = (fundamental_table, price_table, industry_table)
        for _attempt in range(8):
            with fetcher_lock(conn):
                catalogs = conn.execute("PRAGMA database_list").fetchall()
                cur_db, cur_schema, search_path = conn.execute("SELECT current_database(), current_schema(), current_setting('search_path')").fetchone()
                cur_db, cur_schema, search_path = str(cur_db), str(cur_schema), str(search_path or "")
                pre_bindings = _catalog_bindings(catalogs)
                pre_oids = _catalog_oids(conn)
                role_idents = tuple(_resolve_table_identity(t, cur_db, cur_schema) for t in role_tables)
                fund_ident, price_ident, ind_ident = role_idents
                fund_fq, price_fq, ind_fq = _fq_table(fund_ident), _fq_table(price_ident), _fq_table(ind_ident)
                rev_idents = tuple(dict.fromkeys(role_idents))
                db_key = _exposure_db_key(conn, db_path, catalogs)
                memo_key = (db_key, cur_db, cur_schema, search_path, role_idents)
                ro_stamp = _exposure_file_stamp(conn, catalogs)
                with self._lock:
                    cached_rev = self._exposure_revisions.get(memo_key) if ro_stamp is not None else None
                if ro_stamp is not None and cached_rev is not None and cached_rev[0] == ro_stamp:
                    exposure_rev: str | None = cached_rev[1]
                elif ro_stamp is not None:
                    exposure_rev = None
                else:
                    with _isolated_read_cursor(conn, cur_db, cur_schema, search_path) as cur:
                        if _catalog_oids(cur) != pre_oids:
                            continue
                        exposure_rev = _exposure_rev_digest(neutralization_revision(cur, tables=rev_idents), role_idents, cur_db, cur_schema)
                        if _catalog_oids(cur) != pre_oids:
                            continue
            if ro_stamp is not None:
                inflight_key: tuple[Any, ...] = ("exposure_ro", memo_key, ro_stamp, start_ts, end_ts, req_stocks_key)
            else:
                inflight_key = ("exposure", (*memo_key, exposure_rev), start_ts, end_ts, req_stocks_key)
            def _lookup() -> NeutralizationExposureSnapshot | None:
                rev = exposure_rev
                if rev is None and ro_stamp is not None:
                    cached = self._exposure_revisions.get(memo_key)
                    if cached is not None and cached[0] == ro_stamp:
                        rev = cached[1]
                if rev is None: return None
                target_scope = (*memo_key, rev)
                for ekey, (c_scope, c_start, c_end, c_stocks, snap) in reversed(list(self._exposure_cache.items())):
                    if c_scope == target_scope and c_start <= start_ts and c_end >= end_ts and (c_stocks is None or (req_stocks is not None and req_stocks <= c_stocks)):
                        self._exposure_cache.move_to_end(ekey); self._stats["exposure_hits"] += 1
                        return _slice_exposure_snapshot(snap, start_ts=start_ts, end_ts=end_ts, start_date=start_date, end_date=end_date, req_stocks=req_stocks)
                return None
            def _miss() -> Any:
                stock_list = None if req_stocks is None else sorted(req_stocks)
                stock_sql = " AND stock_code = ANY(?)" if stock_list is not None else ""
                stock_arg = [stock_list] if stock_list is not None else []
                with fetcher_lock(conn):
                    now_catalogs = conn.execute("PRAGMA database_list").fetchall()
                    now_db, now_schema, now_search_path = conn.execute("SELECT current_database(), current_schema(), current_setting('search_path')").fetchone()
                    now_db, now_schema, now_search_path = str(now_db), str(now_schema), str(now_search_path or "")
                    if (_catalog_bindings(now_catalogs), _catalog_oids(conn), now_db, now_schema, now_search_path) != (pre_bindings, pre_oids, cur_db, cur_schema, search_path):
                        return _EXPOSURE_REBOUND
                    if ro_stamp is not None and _exposure_file_stamp(conn, now_catalogs) != ro_stamp:
                        return _EXPOSURE_REBOUND
                    with _isolated_read_cursor(conn, cur_db, cur_schema, search_path) as cur:
                        if _catalog_oids(cur) != pre_oids:
                            return _EXPOSURE_REBOUND
                        verified_rev = _exposure_rev_digest(neutralization_revision(cur, tables=rev_idents), role_idents, cur_db, cur_schema)
                        if "natural_log_of_market_cap" in _table_columns_ci_fq(cur, fund_ident) and (stock_list is None or stock_list):
                            cap_df = cur.execute(
                                f"SELECT CAST(date AS DATE) AS date, stock_code, CAST(natural_log_of_market_cap AS DOUBLE) AS natural_log_of_market_cap "
                                f"FROM {fund_fq} WHERE CAST(date AS DATE) BETWEEN ?::DATE AND ?::DATE{stock_sql}",
                                [start_date, end_date, *stock_arg],
                            ).fetchdf()
                        else:
                            cap_df = pd.DataFrame(columns=["date", "stock_code", "natural_log_of_market_cap"])
                        snapshot_days: list[Any] = []
                        ind_df = pd.DataFrame(columns=["date", "stock_code", "sw_l1_code"])
                        if "sw_l1_code" in _table_columns_ci_fq(cur, ind_ident):
                            snapshot_days = [r[0] for r in cur.execute(
                                f"SELECT DISTINCT CAST(date AS DATE) AS d FROM {ind_fq} WHERE CAST(date AS DATE) <= ?::DATE "
                                f"AND CAST(date AS DATE) >= COALESCE((SELECT max(CAST(date AS DATE)) FROM {ind_fq} WHERE CAST(date AS DATE) < ?::DATE), ?::DATE) ORDER BY d",
                                [end_date, start_date, start_date],
                            ).fetchall()]
                            if snapshot_days and (stock_list is None or stock_list):
                                ind_df = cur.execute(
                                    f"SELECT CAST(date AS DATE) AS date, stock_code, sw_l1_code FROM {ind_fq} "
                                    f"WHERE CAST(date AS DATE) = ANY(?::DATE[]){stock_sql}", [snapshot_days, *stock_arg],
                                ).fetchdf()
                        tradable = _empty_tradable_index() if (stock_list is not None and not stock_list) else _normalize_tradable_index(
                            DynamicStockPoolManager(db_connection=cur, fundamental_table=fund_fq, price_table=price_fq, data_config_path=data_config_path)
                            .tradable_rows(start_date, end_date, stock_list)
                        )
                        if _catalog_oids(cur) != pre_oids:
                            return _EXPOSURE_REBOUND
                        if ro_stamp is not None and _exposure_file_stamp(cur, cur.execute("PRAGMA database_list").fetchall()) != ro_stamp:
                            return _EXPOSURE_REBOUND
                with self._lock: self._stats["exposure_misses"] += 1
                if cap_df.empty:
                    cap_wide = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), dtype=float)
                else:
                    cap_df["date"] = pd.DatetimeIndex(pd.to_datetime(cap_df["date"])).normalize().as_unit("ns")
                    cap_wide = cap_df.drop_duplicates(["date", "stock_code"], keep="last").pivot(index="date", columns="stock_code", values="natural_log_of_market_cap").sort_index().astype(float)
                    cap_wide.index.name = "date"
                if snapshot_days:
                    snap_idx = pd.DatetimeIndex(pd.to_datetime(snapshot_days), name="date").normalize().as_unit("ns").sort_values()
                    if ind_df.empty:
                        ind_wide = pd.DataFrame(index=snap_idx, dtype=_INDUSTRY_ARROW_DTYPE)
                    else:
                        ind_df["date"] = pd.DatetimeIndex(pd.to_datetime(ind_df["date"])).normalize().as_unit("ns")
                        ind_wide = ind_df.drop_duplicates(["date", "stock_code"], keep="last").pivot(index="date", columns="stock_code", values="sw_l1_code").reindex(index=snap_idx).astype(_INDUSTRY_ARROW_DTYPE)
                        ind_wide.index.name = "date"
                else:
                    ind_wide = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), dtype=_INDUSTRY_ARROW_DTYPE)
                freeze_pandas_buffers(cap_wide); freeze_pandas_buffers(ind_wide); _freeze_index_buffers(tradable)
                snap = NeutralizationExposureSnapshot(cap_wide, ind_wide, tradable, verified_rev, start_date, end_date)
                v_scope = (*memo_key, verified_rev)
                v_key = ("exposure", v_scope, start_ts, end_ts, req_stocks_key)
                with self._lock:
                    stored = self._store_exposure_locked(v_key, (v_scope, start_ts, end_ts, req_stocks, snap), _exposure_nbytes(snap))
                    if stored and ro_stamp is not None:
                        self._exposure_revisions[memo_key] = (ro_stamp, verified_rev)
                return _slice_exposure_snapshot(snap, start_ts=start_ts, end_ts=end_ts, start_date=start_date, end_date=end_date, req_stocks=req_stocks)
            result = self._single_flight(inflight_key, _lookup, _miss)
            if result is not _EXPOSURE_REBOUND:
                return result
        raise RuntimeError("Catalog bindings changed repeatedly while loading neutralization exposures")

    def _slice_cached_panel(self, entry: _CachedPanelEntry, *, start_ts: pd.Timestamp, end_ts: pd.Timestamp, req_stocks: frozenset[str], cols: list[str], norm_money: bool = False, money_freq: str = "daily", keep_paused: bool = True) -> pd.DataFrame:
        frame, base_attrs = entry.frame, _clone_attr(dict(getattr(entry.frame, "attrs", {}) or {}))
        need_fallback = bool(norm_money and entry.normalized_money_arr is None and entry.money_norm_needed and "money" in cols and "paused" in frame.columns)
        has_cached_norm = bool(norm_money and entry.money_norm_needed and entry.normalized_money_arr is not None and "money" in cols)
        if entry.start_ts == start_ts and entry.end_ts == end_ts and entry.stocks == req_stocks:
            if not need_fallback:
                return _ro_view(frame, ["date", "code", *cols], base_attrs, overrides=({"money": entry.normalized_money_arr} if has_cached_norm else None))
            out = _apply_money_norm(frame[["date", "code", *([*cols, "paused"] if "paused" not in cols else cols)]], money_freq, keep_paused)
            out.attrs = base_attrs; return freeze_pandas_buffers(out)
        mask = np.ones(len(frame), dtype=bool)
        if entry.start_ts != start_ts or entry.end_ts != end_ts:
            dates = pd.to_datetime(frame["date"]); mask &= (dates >= start_ts).to_numpy() & (dates < (end_ts + pd.Timedelta(days=1))).to_numpy()
        if entry.stocks != req_stocks: mask &= frame["code"].isin(req_stocks).to_numpy()
        sliced = frame.loc[mask, ["date", "code", *([*cols, "paused"] if (need_fallback and "paused" not in cols) else cols)]].reset_index(drop=True)
        if has_cached_norm and entry.money_placeholder_mask is not None and bool(entry.money_placeholder_mask[mask].any()):
            sliced["money"] = entry.normalized_money_arr[mask]
        elif need_fallback: sliced = _apply_money_norm(sliced, money_freq, keep_paused)
        freeze_pandas_buffers(sliced)
        if any(k.startswith("raw_coverage") for k in base_attrs):
            from utils.pit_replay import _clip_coverage_attrs
            base_attrs = _clip_coverage_attrs(base_attrs, sliced, end_ts)
        sliced.attrs = base_attrs; return sliced
    def _run_panel_with_cache(self, scope: tuple[Any, ...], start_ts: pd.Timestamp, end_ts: pd.Timestamp, req_stocks: frozenset[str], req_cols: list[str], opt_cols: list[str], feed: Any, direct_fn: Callable[[], pd.DataFrame], load_fn: Callable[[], _CachedPanelEntry], select_cols_fn: Callable[[_CachedPanelEntry], list[str]], post_hit_fn: Callable[[_CachedPanelEntry], None] | None = None, *, norm_money: bool = False, money_freq: str = "daily", keep_paused: bool = True, exact_range_only: bool = False) -> pd.DataFrame:
        req_col_set = set(req_cols)
        def _lookup() -> pd.DataFrame | None:
            for key in reversed(list(self._panels.keys())):
                entry = self._panels[key]
                bounds_ok = (entry.start_ts == start_ts and entry.end_ts == end_ts and req_stocks == entry.stocks) if exact_range_only else (entry.start_ts <= start_ts and entry.end_ts >= end_ts and req_stocks <= entry.stocks)
                if entry.scope == scope and (feed.profile is None or entry.profile is None or entry.profile == feed.profile) and bounds_ok and req_col_set <= set(entry.frame.columns):
                    if [o for o in opt_cols if o not in entry.frame.columns and o not in entry.missing_optional]: continue
                    self._panels.move_to_end(key); (feed._bind_profile(entry.profile) if (feed.profile is None and entry.profile is not None) else None); self._stats["panel_hits"] += 1
                    if post_hit_fn is not None: post_hit_fn(entry)
                    return self._slice_cached_panel(entry, start_ts=start_ts, end_ts=end_ts, req_stocks=req_stocks, cols=select_cols_fn(entry), norm_money=norm_money, money_freq=money_freq, keep_paused=keep_paused)
                if entry.scope == scope and feed.profile is not None and entry.profile is not None and feed.profile != entry.profile: return direct_fn()
            return None
        def _miss() -> pd.DataFrame:
            with self._lock: self._stats["panel_misses"] += 1
            new_entry = load_fn()
            with self._lock:
                stored = self._store_entry_locked(new_entry)
                if not stored and new_entry.scope and new_entry.scope[0] == "aux":
                    self._oversized_aux_tables.add(new_entry.scope[2])
            if stored:
                if post_hit_fn is not None: post_hit_fn(new_entry)
                return self._slice_cached_panel(new_entry, start_ts=start_ts, end_ts=end_ts, req_stocks=req_stocks, cols=select_cols_fn(new_entry), norm_money=norm_money, money_freq=money_freq, keep_paused=keep_paused)
            cols = select_cols_fn(new_entry); sel = [*cols, "paused"] if (norm_money and "money" in cols and "paused" in new_entry.frame.columns and "paused" not in cols) else cols
            out = new_entry.frame[["date", "code", *sel]].copy(deep=False)
            if norm_money and "money" in out.columns and "paused" in out.columns: out = _apply_money_norm(out, money_freq, keep_paused)
            out.attrs = _clone_attr(dict(getattr(new_entry.frame, "attrs", {}) or {})); return out
        return self._single_flight(("panel", scope, start_ts, end_ts, tuple(sorted(req_stocks))), _lookup, _miss)
    def _can_cache_panel(
        self,
        factor: Any,
        additional_condition: str,
        date_field: str,
        code_field: str,
        stocks: Sequence[str],
        *,
        start_ts: pd.Timestamp | None = None,
        end_ts: pd.Timestamp | None = None,
    ) -> bool:
        if self._closed or self.max_panel_memory_mb <= 0.0 or additional_condition or date_field != "date" or code_field != "stock_code" or not stocks:
            return False
        s_ts = start_ts if start_ts is not None else pd.Timestamp(factor.start_date)
        e_ts = end_ts if end_ts is not None else pd.Timestamp(factor.end_date)
        return not (pd.isna(s_ts) or pd.isna(e_ts) or s_ts > e_ts)

    def read_bar_factor_panel(self, feed: Any, factor: Any, fields: Sequence[str], selected: list[str], optional: tuple[str, ...], adapter: Any, config: Any, date_field: str, code_field: str, table_name: str, additional_condition: str, check_profile: Any, panel_reader_cls: Any) -> pd.DataFrame:
        """Read or slice a read-only bar/price panel preserving Slot & PIT semantics."""
        freq_str = getattr(factor, "data_frequency", "daily"); parsed = Frequency.parse(freq_str); intraday = parsed.is_valid and parsed.kind != "session"
        money_freq = "daily" if (parsed.is_valid and parsed.kind == "session") else "1m" if (parsed.is_valid and parsed.minutes == 1) else "5m"
        def _direct_read() -> pd.DataFrame:
            frame = panel_reader_cls.read_panel(factor.all_stocks, freq_str, factor.start_date, factor.end_date, list(selected), config=config, connection=factor.db_connection or feed.connection, adapter=adapter, date_field=date_field, code_field=code_field, additional_condition=additional_condition, market_db_profile=feed.profile, check_profile=check_profile, optional_fields=optional)
            return _apply_money_norm(frame, money_freq, "paused" in fields) if "money" in selected else frame
        stocks = getattr(factor, "all_stocks", None) or []
        if not parsed.is_valid or additional_condition or date_field != "date" or code_field != "stock_code":
            return _direct_read()
        catalog_entry = _resolve_catalog_entry(panel_reader_cls, config, freq_str, adapter=adapter, fallback_conn=(factor.db_connection or feed.connection))
        use_adapter_parser = adapter is not None and not additional_condition and date_field == "date" and code_field == "stock_code" and catalog_entry is not None and catalog_entry.timestamp_semantics != "UTC_bar_start"
        start_ts, end_ts, bypass = _resolve_query_dates(factor.start_date, factor.end_date, use_adapter_parser=use_adapter_parser)
        if bypass or not self._can_cache_panel(factor, additional_condition, date_field, code_field, stocks, start_ts=start_ts, end_ts=end_ts):
            return _direct_read()
        from utils.data_access_config import Dataset
        dataset = config.dataset(catalog_entry.table_name if catalog_entry is not None else parsed.table_name)
        excluded = {dataset.date_column, dataset.stock_column, "date", "stock_code", "code"}
        norm_selected = list(Dataset(dataset.table, dataset.date_column, dataset.stock_column).fields(list(dict.fromkeys(f for f in selected if f not in excluded))))
        norm_optional = [f for f in dict.fromkeys(optional) if f not in excluded and f not in norm_selected]
        want_money_norm = "money" in norm_selected
        req_stocks = frozenset(stocks)
        scope = ("bar", _source_identity(factor, adapter, feed, config), dataset.table, parsed.canonical, getattr(feed, "view", "ETH"))
        exact_range_only = _requires_exact_range_cache(factor, adapter, feed)
        can_extend = not intraday and catalog_entry is not None and catalog_entry.timestamp_semantics != "UTC_bar_start"

        def _read(required: list[str], optional_cols: Sequence[str]) -> pd.DataFrame:
            return panel_reader_cls.read_panel(
                stocks, freq_str, factor.start_date, factor.end_date, required,
                config=config, connection=factor.db_connection or feed.connection, adapter=adapter,
                date_field=date_field, code_field=code_field, additional_condition=additional_condition,
                market_db_profile=feed.profile, check_profile=check_profile, optional_fields=tuple(optional_cols),
            )

        def _ensure_money_normalized(entry: _CachedPanelEntry) -> None:
            if not want_money_norm or entry.money_norm_checked: return
            with self._lock:
                if entry.money_norm_checked: return
                if "money" not in entry.frame.columns or "paused" not in entry.frame.columns: entry.money_norm_checked = True; return
                sub = entry.frame[["money", "paused"]]; norm_sub = normalize_price_money(sub, source="local", frequency=money_freq); entry.money_norm_checked = True
                if norm_sub is sub: entry.money_norm_needed = False; return
                entry.money_norm_needed = True
                ph_mask = (sub["paused"].eq(1) & sub["money"].eq(0)).to_numpy(dtype=bool, na_value=False); ph_mask.flags.writeable = False
                col_arr = norm_sub["money"].array
                if isinstance(col_arr, pd.arrays.NumpyExtensionArray):
                    norm_arr = np.array(norm_sub["money"].to_numpy(), copy=True); _freeze_array_buffers(norm_arr); arr_bytes = int(norm_arr.nbytes)
                else:
                    norm_arr = col_arr.copy(); _freeze_array_buffers(norm_arr); arr_bytes = int(norm_sub["money"].memory_usage(index=False, deep=True))
                extra = arr_bytes + int(ph_mask.nbytes)
                ok, total_limit, kind_limit = self._evict_for_bytes_locked(extra, entry.intraday, keep_key=entry.key)
                if ok and self._panels.get(entry.key) is entry and entry.size_bytes + extra <= min(total_limit, kind_limit):
                    entry.normalized_money_arr, entry.money_placeholder_mask = norm_arr, ph_mask
                    entry.size_bytes += extra; self._panel_bytes += extra
                    if entry.intraday: self._intraday_bytes += extra
                    self._stats["peak_panel_bytes"] = max(self._stats["peak_panel_bytes"], self._panel_bytes)
                    self._stats["peak_shared_bytes"] = max(self._stats["peak_shared_bytes"], self._total_shared_bytes())
        def _select_cols(entry: _CachedPanelEntry) -> list[str]:
            cols = [*norm_selected, *(o for o in norm_optional if o in entry.frame.columns and o not in norm_selected)]
            return [c for c in cols if c != "paused"] if (want_money_norm and "paused" not in fields) else cols
        def _load() -> _CachedPanelEntry:
            conn = adapter._get_connection() if adapter is not None else (factor.db_connection or feed.connection)
            column_sources: dict[str, _CachedPanelEntry] = {}
            with self._lock:
                candidates = tuple(reversed(self._panels.values())) if can_extend else ()
            with fetcher_lock(conn):
                raw_avail = panel_reader_cls._source_columns(conn, dataset.table, adapter=adapter, dataset=dataset) if (conn is not None or (adapter is not None and adapter.parquet_dir is not None)) else set()
                avail_src = _expandable_source_columns(conn, dataset, adapter, panel_reader_cls, start_ts, end_ts)
                fetch_cols = list(dict.fromkeys([*norm_selected, *norm_optional]))
                bad_bar_req = bool(raw_avail) and not set(norm_selected) <= raw_avail
                extra_bar_cols = [] if bad_bar_req else [pf for pf in self._planned_fields_for(table_name, dataset.table, is_bar_feed=True) if pf not in excluded and pf not in fetch_cols and pf in avail_src]
                if not bad_bar_req and not intraday and self.preload_common_daily and self.planned_factor_count > 1 and self.max_panel_memory_mb >= 64.0 and avail_src and (catalog_entry is None or catalog_entry.timestamp_semantics != "UTC_bar_start"):
                    extra_bar_cols.extend(cf for cf in COMMON_DAILY_PRICE_FIELDS if cf in avail_src and cf not in fetch_cols and cf not in extra_bar_cols)
                if extra_bar_cols:
                    kind_limit = int((self.max_5m_panel_memory_mb if intraday else self.max_panel_memory_mb) * 1024 * 1024)
                    if not self._fits_preflight_budget(conn, adapter, dataset, start_ts, end_ts, stocks, [*fetch_cols, *extra_bar_cols], budget_bytes=kind_limit):
                        extra_bar_cols = []
                fetch_cols.extend(extra_bar_cols)
                added_paused = False
                if "money" in fetch_cols and "paused" not in fetch_cols:
                    if "money" in norm_selected and (not raw_avail or "paused" in raw_avail):
                        fetch_cols.append("paused")
                        added_paused = True
                    elif "money" not in norm_selected and "paused" in avail_src:
                        fetch_cols.append("paused")
                        added_paused = True
                req_fetch = [c for c in fetch_cols if c not in norm_optional]
                opt_fetch = [c for c in fetch_cols if c in norm_optional]
                revision = None
                if can_extend and not bad_bar_req:
                    read_revision = adapter.cache_revision if adapter is not None else lambda: connection_revision(conn)
                    revision = read_revision()
                    if revision is not None:
                        if candidates and check_profile is not None and feed.profile is None:
                            check_profile(conn)
                        for cached in candidates:
                            if (cached.scope == scope and cached.projection_revision == revision
                                    and cached.start_ts == start_ts and cached.end_ts == end_ts
                                    and cached.stocks == req_stocks and cached.profile == feed.profile):
                                for col in cached.frame.columns.drop(["date", "code"]):
                                    column_sources.setdefault(col, cached)
                used = {id(column_sources[c]): column_sources[c] for c in fetch_cols if c in column_sources}
                try:
                    if used:
                        reference_entry = next(iter(used.values()))
                        reference = reference_entry.frame
                        keys = ["date", "code"]
                        row_keys = reference[keys]

                        def aligned(frame: pd.DataFrame) -> bool:
                            return (frame.attrs.keys() <= {"_sorted_by_code_date"}
                                    and frame.attrs == reference.attrs and frame[keys].equals(row_keys))

                        if row_keys.duplicated().any() or any(
                            cached.profile != feed.profile or not aligned(cached.frame) for cached in used.values()
                        ):
                            used.clear()
                        else:
                            known_missing = set().union(*(cached.missing_optional for cached in used.values()))
                            required = [c for c in req_fetch if c not in column_sources]
                            optional_cols = [c for c in opt_fetch if c not in column_sources and c not in known_missing]
                            delta = _read(required, optional_cols) if required or optional_cols else None
                            if read_revision() != revision:
                                revision = None
                            if (revision is None or reference_entry.profile != feed.profile
                                    or (delta is not None and not aligned(delta))):
                                used.clear()
                            else:
                                values = {c: reference[c] for c in keys}
                                values.update({c: cached.frame[c] for c, cached in column_sources.items() if id(cached) in used})
                                if delta is not None:
                                    values.update({c: delta[c] for c in delta.columns if c not in keys})
                                raw_df = pd.DataFrame(values, index=reference.index, copy=False)
                                raw_df.attrs = reference.attrs.copy()
                    if not used:
                        raw_df = _read(req_fetch, opt_fetch)
                except (duckdb.BinderException, duckdb.InvalidInputException, duckdb.ConversionException):
                    if not used and not extra_bar_cols and not added_paused:
                        raise
                    used.clear()
                    opt_fetch = list(norm_optional)
                    raw_df = _read(norm_selected, opt_fetch)
            columns = set(raw_df.columns)
            missing_optional = set(opt_fetch).union(*(cached.missing_optional for cached in used.values()))
            entry = _CachedPanelEntry(
                (scope, start_ts, end_ts, tuple(sorted(req_stocks)), tuple(sorted(columns))),
                scope, start_ts, end_ts, req_stocks, raw_df, _frame_nbytes(raw_df), intraday,
                feed.profile, missing_optional - columns, projection_revision=revision,
            )
            money_source = column_sources.get("money")
            if money_source is not None and id(money_source) in used and column_sources.get("paused") is money_source:
                with self._lock:
                    entry.money_norm_checked = money_source.money_norm_checked
                    entry.money_norm_needed = money_source.money_norm_needed
                    entry.normalized_money_arr = money_source.normalized_money_arr
                    entry.money_placeholder_mask = money_source.money_placeholder_mask
                    entry.size_bytes += money_source.size_bytes - _frame_nbytes(money_source.frame)
            return entry
        return self._run_panel_with_cache(scope, start_ts, end_ts, req_stocks, norm_selected, norm_optional, feed, _direct_read, _load, _select_cols, _ensure_money_normalized, norm_money=want_money_norm, money_freq=money_freq, keep_paused=("paused" in fields), exact_range_only=exact_range_only)

    def read_aux_factor_panel(self, aux: Any, factor: Any, fields: Sequence[str], date_field: str, code_field: str, table_name: str, additional_condition: str, *, optional_fields: Sequence[str] = (), fallback_reader: Callable[..., pd.DataFrame], panel_reader_cls: Any = None) -> pd.DataFrame:
        """Read or slice a read-only auxiliary/factor_data panel."""
        del optional_fields; adapter, stocks = factor._duckdb_adapter or aux.feed.adapter, getattr(factor, "all_stocks", None) or []
        def _direct_aux() -> pd.DataFrame:
            if adapter is not None and adapter.duckdb_path and stocks: aux.feed._check_input_profile(adapter._get_connection())
            if adapter is not None and date_field == "date" and code_field == "stock_code" and not additional_condition:
                args = dict(stocks=stocks, start_date=factor.start_date, end_date=factor.end_date, fields=list(fields))
                return adapter.fetch_factor_data(**args) if table_name == "factor_data" else adapter.fetch_table_data(table_name=table_name, **args)
            return fallback_reader(factor, adapter._get_connection() if adapter is not None else factor.db_connection or aux.feed.connection, adapter.data_config if adapter is not None else factor._get_local_data_config(), fields, date_field, code_field, table_name, additional_condition)
        if not isinstance(fields, (list, tuple)) or additional_condition or date_field != "date" or code_field != "stock_code":
            return _direct_aux()
        use_adapter_parser = adapter is not None and not additional_condition and date_field == "date" and code_field == "stock_code"
        start_ts, end_ts, bypass = _resolve_query_dates(factor.start_date, factor.end_date, use_adapter_parser=use_adapter_parser)
        if bypass or not self._can_cache_panel(factor, additional_condition, date_field, code_field, stocks, start_ts=start_ts, end_ts=end_ts):
            return _direct_aux()
        config = adapter.data_config if adapter is not None else factor._get_local_data_config()
        dataset = config.dataset(config.factor_table if table_name == "factor_data" else table_name); norm_fields = list(dataset.fields(list(fields)))
        req_stocks = frozenset(stocks)
        scope = ("aux", _source_identity(factor, adapter, aux.feed, config), dataset.table)
        def _load() -> _CachedPanelEntry:
            conn = adapter._get_connection() if adapter is not None else (factor.db_connection or aux.feed.connection)
            with fetcher_lock(conn):
                avail_src = _expandable_source_columns(conn, dataset, adapter, panel_reader_cls, start_ts, end_ts)
                with self._lock:
                    skip_expand = dataset.table in self._oversized_aux_tables or (bool(avail_src) and not set(norm_fields) <= avail_src)
                extra_cols = [] if skip_expand else [pf for pf in self._planned_fields_for(table_name, dataset.table, is_bar_feed=False) if pf not in norm_fields and pf not in ("date", "code", dataset.date_column, dataset.stock_column) and pf in avail_src]
                if extra_cols and not self._fits_preflight_budget(conn, adapter, dataset, start_ts, end_ts, stocks, list(norm_fields) + extra_cols, budget_bytes=self._panel_budget_bytes()):
                    with self._lock:
                        self._oversized_aux_tables.add(dataset.table)
                    extra_cols = []
                def _fetch_aux(cols: list[str]) -> pd.DataFrame:
                    if adapter is not None and adapter.duckdb_path and stocks: aux.feed._check_input_profile(adapter._get_connection())
                    if adapter is not None:
                        return adapter.fetch_factor_data(stocks=stocks, start_date=factor.start_date, end_date=factor.end_date, fields=cols) if table_name == "factor_data" else adapter.fetch_table_data(table_name=table_name, stocks=stocks, start_date=factor.start_date, end_date=factor.end_date, fields=cols)
                    return fallback_reader(factor, conn, config, cols, date_field, code_field, table_name, additional_condition)
                fetch_cols = list(norm_fields) + extra_cols
                try:
                    raw_df = _fetch_aux(fetch_cols)
                except (duckdb.BinderException, duckdb.InvalidInputException, duckdb.ConversionException, KeyError):
                    if not extra_cols or (avail_src and not set(norm_fields) <= avail_src):
                        raise
                    raw_df = _fetch_aux(list(norm_fields))
            sz = 0 if raw_df.empty else int(raw_df.memory_usage(deep=True).sum())
            return _CachedPanelEntry((scope, start_ts, end_ts, tuple(sorted(req_stocks)), tuple(sorted(raw_df.columns))), scope, start_ts, end_ts, req_stocks, raw_df, sz, False, aux.feed.profile)
        return self._run_panel_with_cache(scope, start_ts, end_ts, req_stocks, norm_fields, [], aux.feed, _direct_aux, _load, lambda _e: norm_fields, exact_range_only=_requires_exact_range_cache(factor, adapter, aux.feed))

    def _register_verified_pricing_view(
        self, view: pd.Series, scope_key: tuple[Any, ...], snap_token: str, eff_q_start: pd.Timestamp, eff_q_end: pd.Timestamp,
    ) -> pd.Series:
        arr = getattr(view, "_values", None)
        if isinstance(arr, np.ndarray) and arr.dtype.kind != "O" and not arr.flags.writeable:
            vid = id(view)
            def _cleanup(ref: weakref.ref, view_id: int = vid) -> None:
                with self._lock:
                    cur = self._verified_pricing_views.get(view_id)
                    if cur is not None and cur[0] is ref:
                        self._verified_pricing_views.pop(view_id, None)
            arr_sig = (int(arr.__array_interface__["data"][0]), arr.shape, str(arr.dtype))
            identity = ("verified", scope_key, snap_token, eff_q_start, eff_q_end)
            try:
                vref = weakref.ref(view, _cleanup)
                iref = weakref.ref(view.index)
            except TypeError:
                return view
            with self._lock:
                self._verified_pricing_views[vid] = (vref, iref, arr_sig, identity)
        return view

    def _forward_returns_source_key(self, pricing: pd.Series) -> tuple[Any, ...]:
        attrs = getattr(pricing, "attrs", {}) or {}
        cal = attrs.get("trading_calendar")
        cal_sig = getattr(cal, "fingerprint", None) or getattr(cal, "calendar_id", None) or (repr(cal) if cal is not None else None)
        prof = attrs.get("execution_profile")
        prof_sig = repr(prof) if prof is not None else None
        scale_sig = (attrs.get("price_adjusted"), attrs.get("price_adjustment_mode"), attrs.get("price_scale"))
        schema_sig = _pricing_schema_signature(pricing) if isinstance(pricing, pd.Series) else (type(pricing).__qualname__,)
        px_sig: tuple[Any, ...] | None = None
        with self._lock:
            rec = self._verified_pricing_views.get(id(pricing))
        if rec is not None:
            vref, iref, arr_sig, identity = rec
            arr = getattr(pricing, "_values", None)
            if (
                vref() is pricing
                and iref() is pricing.index
                and isinstance(arr, np.ndarray)
                and arr.dtype.kind != "O"
                and not arr.flags.writeable
                and (int(arr.__array_interface__["data"][0]), arr.shape, str(arr.dtype)) == arr_sig
            ):
                px_sig = identity
        if px_sig is None:
            px_sig = ("series", _pricing_snapshot_token(pricing))
        return (px_sig, schema_sig, cal_sig, prof_sig, scale_sig)

    def get_or_fetch_pricing(self, code_list: Sequence[str], start_date: str, end_date: str, *, future_periods: int = 20, duckdb_path: str | None = None, price_table: str | None = None, parquet_dir: str | None = None, data_config_path: str | None = None, price_fetcher: Any = None) -> pd.Series:
        """Fetch evaluation pricing once per batch and slice read-only views for subsets."""
        req_stocks, start_ts, end_ts = frozenset(code_list), pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
        scope_key = (str(Path(duckdb_path).resolve()) if duckdb_path else None, price_table, str(Path(parquet_dir).resolve()) if parquet_dir else None, str(Path(data_config_path).resolve()) if data_config_path else None)
        inflight_key = ("pricing", scope_key, tuple(sorted(req_stocks)), start_date, end_date, int(future_periods))
        def _lookup() -> pd.Series | None:
            for pkey, (c_scope, c_stocks, c_s, c_e, c_qstart, c_qend, c_fut, c_snap, series) in list(self._pricing_cache.items()):
                if c_scope == scope_key and req_stocks <= c_stocks and c_s <= start_ts and c_e >= end_ts and c_fut >= int(future_periods):
                    attrs = dict(getattr(series, "attrs", {}) or {})
                    cal = attrs.get("trading_calendar")
                    if cal is None and c_fut != int(future_periods):
                        continue
                    self._pricing_cache.move_to_end(pkey)
                    self._stats["pricing_hits"] += 1
                    if series.empty or (req_stocks == c_stocks and c_s == start_ts and c_e == end_ts and c_fut == int(future_periods)):
                        return self._register_verified_pricing_view(_ro_view(series, attrs=attrs), c_scope, c_snap, c_qstart, c_qend)
                    if cal is not None:
                        q_start = pd.Timestamp(cal.validate_coverage(start_date, end_date)[0]).normalize()
                        fut_sessions = cal.next_sessions(end_date, int(future_periods))
                        q_end = pd.Timestamp(fut_sessions[-1]).normalize() if len(fut_sessions) else end_ts
                    else:
                        q_start, q_end = start_ts, end_ts
                    sub = series.loc[series.index.get_level_values(0).isin(req_stocks) & (pd.to_datetime(series.index.get_level_values(1)).normalize() >= q_start) & (pd.to_datetime(series.index.get_level_values(1)).normalize() <= q_end)]
                    if sub.empty: raise ValueError("No price data found for the specified parameters")
                    return self._register_verified_pricing_view(_ro_view(sub, attrs=attrs), c_scope, c_snap, q_start, q_end)
            return None
        def _miss() -> pd.Series:
            with self._lock: self._stats["pricing_misses"] += 1
            fetcher = self.get_price_fetcher(duckdb_path=duckdb_path, price_table=price_table, parquet_dir=parquet_dir, data_config_path=data_config_path, price_fetcher=price_fetcher)
            with fetcher_lock(fetcher): pricing = fetcher.fetch(list(code_list), start_date, end_date, future_periods=int(future_periods))
            freeze_pandas_buffers(pricing); cal = getattr(pricing, "attrs", {}).get("trading_calendar"); future = cal.next_sessions(end_date, int(future_periods)) if cal is not None else []
            attrs = dict(getattr(pricing, "attrs", {}) or {})
            q_start = pd.Timestamp(cal.validate_coverage(start_date, end_date)[0]).normalize() if cal is not None else start_ts
            q_end = (pd.Timestamp(future[-1]).normalize() if len(future) else end_ts) if cal is not None else end_ts
            snap_token = _pricing_snapshot_token(pricing)
            entry_tuple = (scope_key, req_stocks, start_ts, end_ts, q_start, q_end, int(future_periods), snap_token, pricing)
            sz = _series_nbytes(pricing)
            with self._lock: self._store_pricing_locked(inflight_key, entry_tuple, sz)
            return self._register_verified_pricing_view(_ro_view(pricing, attrs=attrs), scope_key, snap_token, q_start, q_end)
        return self._single_flight(inflight_key, _lookup, _miss)
    def get_or_compute_forward_returns(self, pricing: pd.Series, code_list: Sequence[str], start_date: str, end_date: str, periods: tuple[int, ...], *, execution_lag: int = 1, pool_name: str = "static", source_signature: str = "", cache_dir: str | None = None, calculator_factory: Callable[..., Any] | None = None) -> pd.DataFrame:
        """Compute or load forward returns once per batch pricing/calendar/horizon key and return a read-only view."""
        del pool_name
        req_stocks, norm_periods = frozenset(code_list), tuple(int(p) for p in periods)
        source_key = self._forward_returns_source_key(pricing)
        key = (source_key, tuple(sorted(req_stocks)), start_date, end_date, norm_periods, int(execution_lag))
        def _lookup() -> pd.DataFrame | None:
            if (cached := self._forward_returns_cache.get(key)) is not None:
                self._forward_returns_cache.move_to_end(key)
                self._stats["forward_returns_hits"] += 1; return _ro_view(cached)
            start_ts, end_ts = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
            req_bounds: tuple[pd.Timestamp, pd.Timestamp] | None = None
            req_bounds_checked = False
            for c_key, c_df in list(self._forward_returns_cache.items()):
                if c_key[0] == source_key and req_stocks <= frozenset(c_key[1]) and c_key[4:] == key[4:]:
                    if not (c_key[2:4] == (start_date, end_date) or (pd.Timestamp(c_key[2]).normalize() == start_ts and pd.Timestamp(c_key[3]).normalize() == end_ts)):
                        continue
                    if c_df.empty:
                        continue
                    if not req_bounds_checked:
                        req_bounds = _pricing_date_bounds(_slice_pricing_for_stocks(pricing, req_stocks))
                        req_bounds_checked = True
                    if req_bounds is None:
                        continue
                    req_min, req_max = req_bounds
                    c_dates = pd.to_datetime(c_df.index.get_level_values("date")).normalize()
                    if req_stocks == frozenset(c_key[1]) and c_dates.min() >= req_min and c_dates.max() <= req_max:
                        self._forward_returns_cache.move_to_end(c_key)
                        self._stats["forward_returns_hits"] += 1
                        return _ro_view(c_df)
                    mask = c_df.index.get_level_values("asset").isin(req_stocks)
                    if c_dates.min() < req_min or c_dates.max() > req_max:
                        mask &= (c_dates >= req_min) & (c_dates <= req_max)
                    sliced = c_df.loc[mask]
                    if sliced.empty:
                        continue
                    self._forward_returns_cache.move_to_end(c_key)
                    self._stats["forward_returns_hits"] += 1
                    return _ro_view(sliced, attrs=getattr(c_df, "attrs", {}) or {})
            return None
        def _miss() -> pd.DataFrame:
            with self._lock: self._stats["forward_returns_misses"] += 1
            if calculator_factory is None:
                raise ValueError("calculator_factory is required to compute forward returns")
            req_pricing = _slice_pricing_for_stocks(pricing, req_stocks)
            calc = calculator_factory(cache_dir=cache_dir)
            fwd = calc.calculate_or_load_forward_returns(req_pricing, list(code_list), start_date, end_date, tuple(periods), execution_lag=int(execution_lag), source_signature=source_signature) if cache_dir else calc.calculate_forward_returns(req_pricing, tuple(periods), execution_lag=int(execution_lag))
            if not fwd.empty and isinstance(fwd.index, pd.MultiIndex):
                fwd_asset_lvl = "asset" if "asset" in (fwd.index.names or ()) else 1
                fwd_assets = fwd.index.get_level_values(fwd_asset_lvl)
                if not set(fwd_assets.unique()) <= req_stocks:
                    saved_attrs = dict(getattr(fwd, "attrs", {}) or {})
                    fwd = fwd.loc[fwd_assets.isin(req_stocks)]
                    fwd.attrs = saved_attrs
            if cache_dir and fwd.empty:
                fwd = calc.calculate_forward_returns(req_pricing, tuple(periods), execution_lag=int(execution_lag))
            freeze_pandas_buffers(fwd)
            sz = _frame_nbytes(fwd)
            with self._lock: self._store_forward_returns_locked(key, fwd, sz)
            return _ro_view(fwd)
        return self._single_flight(("returns", *key), _lookup, _miss)

    def export_to_ipc(self, directory: str | Path) -> dict[str, Any]:
        """Export cached panels, pricing, and forward returns to uncompressed Arrow IPC files for spawn mmap."""
        out_dir = Path(directory).expanduser().resolve(); out_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            panels_meta, pricing_meta, fwd_meta = [], [], []
            for idx, entry in enumerate(self._panels.values()):
                panel_path = out_dir / f"panel_{idx}.arrow"; _arrow_ipc_write(entry.frame, panel_path)
                norm_path_str, norm_is_numpy = None, False
                if entry.money_norm_checked and entry.money_norm_needed and entry.normalized_money_arr is not None and entry.money_placeholder_mask is not None:
                    norm_path = out_dir / f"panel_{idx}_norm.arrow"; norm_is_numpy = isinstance(entry.normalized_money_arr, np.ndarray)
                    _arrow_ipc_write(pd.DataFrame({"m": entry.normalized_money_arr, "p": entry.money_placeholder_mask}), norm_path); norm_path_str = str(norm_path)
                prof_dict = entry.profile.as_dict() if hasattr(entry.profile, "as_dict") else entry.profile
                panels_meta.append((
                    str(panel_path), norm_path_str, norm_is_numpy, entry.key, entry.scope, entry.start_ts, entry.end_ts,
                    entry.stocks, entry.size_bytes, entry.intraday, prof_dict, set(entry.missing_optional),
                    entry.money_norm_checked, entry.money_norm_needed, _clone_attr(dict(getattr(entry.frame, "attrs", {}) or {})),
                ))
            for idx, (pkey, (c_scope, c_stocks, c_s, c_e, c_qstart, c_qend, c_fut, c_snap, series)) in enumerate(self._pricing_cache.items()):
                pr_path = str(out_dir / f"pricing_{idx}.arrow")
                _arrow_ipc_write(series.to_frame("__val__"), Path(pr_path), preserve_index=True)
                pricing_meta.append((
                    pkey, pr_path, c_scope, c_stocks, c_s, c_e, c_qstart, c_qend, c_fut, c_snap,
                    series.name, _clone_attr(dict(getattr(series, "attrs", {}) or {})),
                ))
            for idx, (fkey, fwd) in enumerate(self._forward_returns_cache.items()):
                fwd_path = str(out_dir / f"fwd_{idx}.arrow")
                _arrow_ipc_write(fwd, Path(fwd_path), preserve_index=True)
                fwd_meta.append((fkey, fwd_path, _clone_attr(dict(getattr(fwd, "attrs", {}) or {}))))
            exp_meta = []
            for idx, (ekey, (c_scope, c_start, c_end, c_stocks, snap)) in enumerate(self._exposure_cache.items()):
                cap_path = str(out_dir / f"exposure_{idx}_cap.arrow")
                ind_path = str(out_dir / f"exposure_{idx}_ind.arrow")
                trad_path = str(out_dir / f"exposure_{idx}_trad.arrow")
                _arrow_ipc_write(snap.market_cap_wide, Path(cap_path), preserve_index=True)
                _arrow_ipc_write(snap.industry_wide, Path(ind_path), preserve_index=True)
                _arrow_ipc_write(pd.DataFrame(index=snap.tradable_rows), Path(trad_path), preserve_index=True)
                exp_meta.append((
                    ekey, c_scope, c_start, c_end, c_stocks,
                    cap_path, ind_path, trad_path,
                    snap.exposure_revision, snap.start_date, snap.end_date,
                ))
            return {
                "cfg": (self.max_panel_memory_mb, self.max_5m_panel_memory_mb, self.preload_common_daily, self.planned_factor_count, self.use_batch_shared_returns),
                "planned_fields": {k: set(v) for k, v in self._planned_fields.items()},
                "oversized_aux_tables": sorted(self._oversized_aux_tables),
                "panels": panels_meta, "pricing": pricing_meta, "forward_returns": fwd_meta,
                "exposures": exp_meta,
                "exposure_revisions": dict(self._exposure_revisions),
            }

    @classmethod
    def from_ipc(cls, manifest: Mapping[str, Any], *, price_fetcher_factory: Callable[[], Any] | None = None) -> "BatchSharedDataContext":
        """Reconstruct a worker-local BatchSharedDataContext backed by read-only Arrow IPC mmaps."""
        from utils.market_db.profile import MarketDbProfile
        max_mb, max_5m, preload, planned_n, shared_ret = manifest["cfg"]
        ctx = cls(max_panel_memory_mb=max_mb, max_5m_panel_memory_mb=max_5m, preload_common_daily=preload, planned_factor_count=planned_n, price_fetcher_factory=price_fetcher_factory, use_batch_shared_returns=shared_ret)
        ctx._planned_fields = {k: set(v) for k, v in manifest.get("planned_fields", {}).items()}
        ctx._oversized_aux_tables = set(manifest.get("oversized_aux_tables", ()))
        for p_path, n_path, n_is_np, key, scope, s_ts, e_ts, stocks, sz, intraday, prof_d, miss_opt, mn_chk, mn_need, attrs in manifest.get("panels", ()):
            frame = _arrow_ipc_read(Path(p_path)); frame.attrs = _clone_attr(attrs)
            norm_arr, ph_mask = None, None
            if n_path is not None:
                ndf = _arrow_ipc_read(Path(n_path))
                norm_arr = ndf["m"].to_numpy(copy=False) if n_is_np else ndf["m"].array; _freeze_array_buffers(norm_arr)
                ph_mask = ndf["p"].to_numpy(dtype=bool, copy=False); _freeze_array_buffers(ph_mask)
            profile = MarketDbProfile.from_mapping(prof_d, require_hash=True) if isinstance(prof_d, Mapping) else prof_d
            entry = _CachedPanelEntry(key, scope, s_ts, e_ts, stocks, frame, int(sz), bool(intraday), profile, set(miss_opt), bool(mn_chk), bool(mn_need), norm_arr, ph_mask)
            ctx._panels[entry.key] = entry; ctx._panel_bytes += entry.size_bytes
            if entry.intraday: ctx._intraday_bytes += entry.size_bytes
        ctx._stats["peak_panel_bytes"] = ctx._panel_bytes
        for pkey, pr_path, c_scope, c_stocks, c_s, c_e, c_qstart, c_qend, c_fut, c_snap, s_name, attrs in manifest.get("pricing", ()):
            series = freeze_pandas_buffers(_arrow_ipc_read(Path(pr_path))["__val__"].rename(s_name))
            series.attrs = _clone_attr(attrs); ctx._pricing_cache[pkey] = (c_scope, c_stocks, c_s, c_e, c_qstart, c_qend, c_fut, c_snap, series)
            psz = _series_nbytes(series); ctx._pricing_sizes[pkey] = psz; ctx._pricing_bytes += psz
        for fkey, fwd_path, attrs in manifest.get("forward_returns", ()):
            fwd = freeze_pandas_buffers(_arrow_ipc_read(Path(fwd_path)))
            fwd.attrs = _clone_attr(attrs); ctx._forward_returns_cache[fkey] = fwd
            fsz = _frame_nbytes(fwd); ctx._forward_returns_sizes[fkey] = fsz; ctx._forward_returns_bytes += fsz
        for ekey, c_scope, c_start, c_end, c_stocks, cap_path, ind_path, trad_path, exp_rev, s_date, e_date in manifest.get("exposures", ()):
            cap_wide = freeze_pandas_buffers(_arrow_ipc_read(Path(cap_path)))
            ind_wide = freeze_pandas_buffers(_arrow_ipc_read(Path(ind_path), arrow_strings=True))
            trad_df = _arrow_ipc_read(Path(trad_path))
            trad_idx = _normalize_tradable_index(trad_df.index if isinstance(trad_df.index, pd.MultiIndex) else None)
            _freeze_index_buffers(trad_idx)
            snap = NeutralizationExposureSnapshot(cap_wide, ind_wide, trad_idx, exp_rev, s_date, e_date)
            ctx._exposure_cache[ekey] = (c_scope, c_start, c_end, c_stocks, snap)
            esz = _exposure_nbytes(snap); ctx._exposure_sizes[ekey] = esz; ctx._exposure_bytes += esz
        ctx._exposure_revisions.update(manifest.get("exposure_revisions", {}))
        ctx._stats["peak_shared_bytes"] = ctx._total_shared_bytes()
        return ctx
