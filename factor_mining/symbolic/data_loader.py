"""Data loading and panel construction for symbolic factor mining."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from utils.data_revision import database_revision
from utils.data_store import binding_contract, resolve_connection_binding

try:
    import duckdb
    from utils.duckdb_results_writer import connect_read_only_with_retry as _connect_data_read_only
except ImportError:  # pragma: no cover - environment dependent
    duckdb = None

from backtest_and_analysis.evaluation.labels import (
    ForwardReturnsValidationError,
    label_daily_returns,
    validate_daily_horizons,
)
from utils.dynamic_stock_pool import (
    DynamicStockPoolManager,
    date_level_pool_mask_for_long_df,
)
from utils.pit import (
    ADJUSTABLE_PRICE_FIELDS,
    MONEY_NORMALIZATION_VERSION,
    apply_pit_adjustment,
    normalize_price_money,
)
from utils.price_adjustment import (
    PriceScale,
    PriceScaleError,
    adjust_prices_by_factor,
    resolve_price_scale,
    tag_price_scale,
)
from utils.trading_calendar import TradingCalendar, load_trading_calendar

from .config import AnalysisContext
from .expression import (
    ExpressionNode,
    evaluate_expression,
    evaluate_expression_cached,
    referenced_features,
)
from .feature_space import (
    SUPPORTED_INTRADAY_AGGREGATORS,
    FeatureSpace,
    FeatureSpec,
    build_feature_space,
    build_intraday_aggregator_specs,
)
from .operator_runtime import aggregate_intraday_feature_series


# New derived caches only; retain historical caches under their original identities.
_PIT_CACHE_SEMANTICS = f"{MONEY_NORMALIZATION_VERSION}-causal-pit-v5"
_INTRADAY_5M_QUERY_SEMANTICS = "5m-end-date-half-open-v1"
_INTRADAY_AGGREGATION_SEMANTICS = "intraday-agg-float64-nan-v2"
_LABEL_TARGET_COL_RE = re.compile(r"^label__ret_\d+_(\d+)$")
_RERANK_LABEL_COL_RE = re.compile(r"^rerank_label__ret_(\d+)_(\d+)$")
_CAUSAL_PREFIX_ATTR = "_causal_prefix_panel"

# Symbolic mining evaluates expressions across one pre-built training panel, so
# it cannot hold per-target-date f_T anchors simultaneously and explicitly uses
# batch FORWARD_FACTOR (valid strictly for I7 scale-invariant expressions).
SYMBOLIC_PIT_BATCH_SCALE = PriceScale.FORWARD_FACTOR
_ALLOWED_SYMBOLIC_PIT_MODES = frozenset({"forward_factor", "factor_multiplied"})
_REJECTED_TRUE_PIT_MODES = frozenset({"backward_pit", "pit_factor_end"})
_ALLOWED_DISABLED_PIT_MODES = frozenset({"raw", "unadjusted"})


class SymbolicPITDriftError(ValueError):
    """Raised when a symbolic expression drifts under I7 scaling or true-PIT replay."""


def resolve_symbolic_pit_scale(context: AnalysisContext | Any) -> PriceScale:
    """Resolve and validate the explicit PriceScale for symbolic bulk panel loading.

    Symbolic mining evaluates on a single pre-built panel, so enabled PIT is
    strictly ``PriceScale.FORWARD_FACTOR`` and fails closed on ``backward_pit``
    or unknown ``pit_adjustment.mode`` declarations.
    """
    raw_config = getattr(context, "raw_config", None) or {}
    if not isinstance(raw_config, Mapping):
        raise ValueError("context.raw_config must be a mapping")
    raw_pit = raw_config.get("pit_adjustment")
    if raw_pit is None:
        pit: Mapping[str, Any] = {}
    elif isinstance(raw_pit, Mapping):
        pit = raw_pit
    else:
        raise ValueError("pit_adjustment must be a mapping")

    enabled = pit.get("enabled", True)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError(f"pit_adjustment.enabled must be a boolean, got {enabled!r}")
    enabled = bool(enabled)

    raw_mode = pit.get("mode")
    if raw_mode is not None:
        if isinstance(raw_mode, Enum):
            raw_mode = raw_mode.value
        if not isinstance(raw_mode, str):
            raise ValueError(f"pit_adjustment.mode must be a string, got {raw_mode!r}")
        mode = raw_mode.strip().lower()
        if enabled:
            if mode in _REJECTED_TRUE_PIT_MODES:
                raise ValueError(
                    "Symbolic bulk panel loading only supports batch PriceScale.FORWARD_FACTOR "
                    f"('forward_factor'), not true-PIT pit_adjustment.mode={raw_mode!r}; "
                    "enforce I7 scale invariance or evaluate compiled FactorBase factors"
                )
            if mode not in _ALLOWED_SYMBOLIC_PIT_MODES:
                raise ValueError(
                    f"Unsupported symbolic pit_adjustment.mode={raw_mode!r}; expected 'forward_factor'"
                )
            return PriceScale.FORWARD_FACTOR
        if mode not in _ALLOWED_DISABLED_PIT_MODES:
            raise ValueError(
                f"Conflicting pit_adjustment.enabled=False with pit_adjustment.mode={raw_mode!r}"
            )
        return PriceScale.RAW

    return PriceScale.FORWARD_FACTOR if enabled else PriceScale.RAW


# Connections inherit the shared data-store memory/thread budget. Redirect
# temporary spill to the configured volume without overriding that budget.
_DUCKDB_TEMP_DIR = os.environ.get(
    "QUANTATION_DUCKDB_TEMP_DIR",
    os.path.join(tempfile.gettempdir(), "quantation_duckdb_tmp"),
)


def _configure_duckdb_spill(conn) -> None:
    """Configure the temporary spill directory for an initialized connection."""
    if _DUCKDB_TEMP_DIR:
        try:
            Path(_DUCKDB_TEMP_DIR).mkdir(parents=True, exist_ok=True)
            conn.execute(f"SET temp_directory='{_DUCKDB_TEMP_DIR}'")
        except Exception:
            pass


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _input_duckdb_path(context: AnalysisContext) -> str:
    path = context.runtime_config.get("duckdb_path") or binding_contract().get("input_db")
    if not path:
        raise ValueError("duckdb_path is required; SQLite is no longer supported")
    if duckdb is None:
        raise RuntimeError("duckdb is required for symbolic mining")
    return str(path)


_UNSET = object()


def _resolve_db_cache_identity(
    db_path: str | Path | None,
    snapshot_hash: str | None = None,
    bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve fail-closed cache identity for a DuckDB or snapshot source.

    When ``db_path`` is non-empty, validates it against ``bindings`` via
    :func:`utils.data_store.resolve_connection_binding` before any filesystem or
    database metadata inspection so ``ValueError`` / ``PermissionError`` never
    fall through or hit stale cache entries. Requires at least one trusted
    version signal: a non-empty ``snapshot_hash`` or a readable regular file
    whose stat and ``meta.cache_revision`` can be inspected. Existing
    unreadable or corrupt DuckDB files fail closed (``None``), while corrupted
    ``meta.cache_revision`` propagates ``RuntimeError``.
    """
    has_snapshot = isinstance(snapshot_hash, str) and bool(snapshot_hash.strip())

    raw_db = (
        str(os.fspath(db_path)) if isinstance(db_path, (str, os.PathLike)) else ""
    )
    file_identity: dict[str, Any] | None = None
    authorized_db: str | Path | None = None
    if raw_db:
        resolved_bindings = dict(
            binding_contract() if bindings is None else bindings
        )
        # Validate frozen data bindings before stat/database_revision/cache hit;
        # PermissionError and ValueError must propagate rather than falling back to None.
        authorized_db, _selected_bindings = resolve_connection_binding(
            raw_db, resolved_bindings
        )
        duckdb_errors = (duckdb.Error,) if duckdb is not None else ()
        try:
            candidate = Path(authorized_db).expanduser().resolve()
        except PermissionError:
            raise
        except (OSError, RuntimeError):
            return None
        try:
            if candidate.is_file():
                if not os.access(candidate, os.R_OK):
                    return None
                stat = candidate.stat()
                revisions = database_revision(candidate)
                cache_revisions = [
                    [name, generation]
                    for name, _catalog_path, generation in revisions
                    if generation
                ]
                file_identity = {
                    "path": str(candidate),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "cache_revision": cache_revisions,
                }
        except PermissionError:
            raise
        except (OSError, *duckdb_errors):
            return None

    if not has_snapshot and file_identity is None:
        return None

    identity: dict[str, Any] = {}
    if has_snapshot:
        identity["data_snapshot_hash"] = snapshot_hash
    if file_identity is not None:
        identity["file"] = file_identity
    elif raw_db:
        identity["db_path"] = str(authorized_db)
    return identity


def _market_db_cache_identity(
    context: AnalysisContext,
    bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    resolved_bindings = dict(binding_contract() if bindings is None else bindings)
    db_path = context.runtime_config.get("duckdb_path") or resolved_bindings.get(
        "input_db"
    )
    if not db_path and resolved_bindings.get("input_backend") == "parquet_snapshot":
        db_path = resolved_bindings.get("snapshot_root")
    return _resolve_db_cache_identity(
        db_path,
        context.runtime_config.get("data_snapshot_hash"),
        bindings=resolved_bindings,
    )


def _panel_cache_path(
    config: dict,
    context: AnalysisContext,
    stocks: List[str],
    anchor_factor_names: List[str],
    *,
    anchor_db_path: str | None = None,
    drop_missing_labels: bool = False,
    calendar_fingerprint: str = "",
    dynamic_pools: dict[str, list[str]] | None = None,
) -> Path | None:
    pit_scale = resolve_symbolic_pit_scale(context)
    cache_dir = context.runtime_config.get("cache_dir")
    if not cache_dir:
        return None
    bindings = dict(binding_contract())
    source_identity = _market_db_cache_identity(context, bindings)
    if source_identity is None:
        return None
    anchor_identity: dict[str, Any] | None = None
    if anchor_factor_names:
        anchor_identity = _resolve_db_cache_identity(
            anchor_db_path,
            context.runtime_config.get("anchor_data_snapshot_hash"),
            bindings=bindings,
        )
        if anchor_identity is None:
            return None
    pool_snapshot_path = Path(
        str(context.runtime_config.get("pool_snapshot_path") or "")
    ).expanduser()
    pool_snapshot_stat = (
        pool_snapshot_path.stat() if pool_snapshot_path.is_file() else None
    )
    resolved_pools = (
        dynamic_pools
        if dynamic_pools is not None
        else _resolve_dynamic_pools(context)
    )
    dynamic_pools_sha256 = (
        hashlib.sha256(
            json.dumps(resolved_pools, ensure_ascii=False, sort_keys=True).encode(
                "utf-8"
            )
        ).hexdigest()
        if resolved_pools
        else ""
    )
    primary_targets = _normalize_targets(_label_targets(config))
    rerank_targets = _rerank_targets(config)
    raw_config = getattr(context, "raw_config", None) or {}
    payload = {
        "pit_cache_semantics": _PIT_CACHE_SEMANTICS,
        "pit_price_scale": pit_scale.value,
        "pit_adjustment": raw_config.get("pit_adjustment", {}),
        "intraday_5m_query_semantics": _INTRADAY_5M_QUERY_SEMANTICS,
        "intraday_aggregation_semantics": _INTRADAY_AGGREGATION_SEMANTICS,
        "calendar_fingerprint": str(calendar_fingerprint or ""),
        "data_bindings": bindings,
        "source": source_identity,
        "anchor_source": anchor_identity,
        "drop_missing_labels": drop_missing_labels,
        "analysis_config": context.config_path,
        "analysis_period": {
            "start_date": context.runtime_config.get("start_date"),
            "end_date": context.runtime_config.get("end_date"),
        },
        "features": config.get("features", {}),
        "label": config.get("label", {}),
        "primary_targets": primary_targets,
        "rerank_targets": rerank_targets,
        "post_rerank_periods": list(_post_rerank_periods(config)),
        "objective": config.get("objective", {}),
        "search_windows": config.get("search", {}).get("windows", []),
        "stocks": list(stocks),
        "anchor_factor_names": list(anchor_factor_names),
        "pool_configs": _json_safe(getattr(context, "pool_configs", {}) or {}),
        "dynamic_pools_sha256": dynamic_pools_sha256,
        "pool_snapshot": {
            "path": str(pool_snapshot_path),
            "size": pool_snapshot_stat.st_size if pool_snapshot_stat else 0,
            "mtime_ns": pool_snapshot_stat.st_mtime_ns if pool_snapshot_stat else 0,
        },
    }
    digest = hashlib.sha1(
        json.dumps(_json_safe(payload), ensure_ascii=False, sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    return Path(cache_dir) / f"symbolic_panel_{digest}.parquet"


def _anchor_panel_cache_path(
    cache_dir: str | None,
    anchor_db_path: str | None,
    anchor_factor_names: List[str],
    stocks: List[str],
    start_date: str,
    end_date: str,
    *,
    anchor_data_snapshot_hash: str | None = None,
    bindings: Mapping[str, Any] | None = None,
) -> Path | None:
    """Cache key for the anchor wide-panel.

    Deliberately excludes the per-run feature/objective/search config that busts
    ``_panel_cache_path`` -- the anchor panel depends on the anchor DB identity,
    anchor set, window and universe, and fails closed when no trusted DB
    identity is available.
    """
    if not cache_dir:
        return None
    resolved_bindings = dict(binding_contract() if bindings is None else bindings)
    anchor_identity = _resolve_db_cache_identity(
        anchor_db_path,
        anchor_data_snapshot_hash,
        bindings=resolved_bindings,
    )
    if anchor_identity is None:
        return None
    payload = {
        "anchor_db": str(anchor_db_path or ""),
        "anchor_source": anchor_identity,
        "data_bindings": resolved_bindings,
        "anchors": sorted(str(name) for name in anchor_factor_names),
        "start_date": str(start_date),
        "end_date": str(end_date),
        "universe": sorted(str(code) for code in stocks),
    }
    digest = hashlib.sha1(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return Path(cache_dir) / f"anchor_panel_{digest}.parquet"


def _intraday_feature_cache_path(
    context: AnalysisContext,
    spec: FeatureSpec,
    stocks: List[str],
    *,
    source_identity: dict[str, Any] | None | object = _UNSET,
    bindings: Mapping[str, Any] | None = None,
) -> Path | None:
    pit_scale = resolve_symbolic_pit_scale(context)
    cache_dir = context.runtime_config.get(
        "intraday_cache_dir"
    ) or context.runtime_config.get("cache_dir")
    if not cache_dir:
        return None
    resolved_bindings = dict(binding_contract() if bindings is None else bindings)
    resolved_source = (
        _market_db_cache_identity(context, resolved_bindings)
        if source_identity is _UNSET
        else source_identity
    )
    if resolved_source is None:
        return None
    raw_config = getattr(context, "raw_config", None) or {}
    payload = {
        "pit_cache_semantics": _PIT_CACHE_SEMANTICS,
        "pit_price_scale": pit_scale.value,
        "intraday_5m_query_semantics": _INTRADAY_5M_QUERY_SEMANTICS,
        "intraday_aggregation_semantics": _INTRADAY_AGGREGATION_SEMANTICS,
        "data_bindings": resolved_bindings,
        "source": resolved_source,
        "table": "price_data_5m",
        "start_date": context.runtime_config.get("start_date"),
        "end_date": context.runtime_config.get("end_date"),
        "stocks": sorted(str(code) for code in stocks),
        "pit_adjustment": raw_config.get("pit_adjustment", {}),
        "spec": {
            "name": spec.name,
            "source": spec.source,
            "field": spec.field,
            "frequency": spec.frequency,
            "aggregator": spec.aggregator,
            "dependencies": list(spec.dependencies),
        },
    }
    digest = hashlib.sha1(
        json.dumps(_json_safe(payload), ensure_ascii=False, sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    return Path(cache_dir) / "intraday_features" / f"{spec.name}_{digest}.parquet"


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sql_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _stock_filter(codes: Iterable[str]) -> str:
    values = "', '".join(str(code) for code in codes)
    return f"('{values}')"


def _table_columns(context: AnalysisContext, table: str) -> set[str]:
    conn = _connect_data_read_only(_input_duckdb_path(context))
    try:
        escaped_table = table.replace("'", "''")
        rows = conn.execute(f"PRAGMA table_info('{escaped_table}')").fetchall()
    finally:
        conn.close()
    return {str(row[1]) for row in rows}


def _resolve_dynamic_pools(context: AnalysisContext) -> dict[str, list[str]]:
    raw_path = str(context.runtime_config.get("pool_snapshot_path") or "").strip()
    if raw_path:
        return _pool_snapshot(context)
    config = context.runtime_config
    if config.get("code_list"):
        return {}
    pool_configs = getattr(context, "pool_configs", None) or {}
    if not pool_configs:
        return {}

    manager = DynamicStockPoolManager(
        None,
        fundamental_table=config.get("fundamental_table", "factor_data"),
        price_table=config.get("price_table", "price_data_daily"),
        db_backend="duckdb",
        duckdb_path=_input_duckdb_path(context),
        parquet_dir=config.get("parquet_dir"),
        use_duckdb_cache=config.get("use_duckdb_cache", True),
        duckdb_cache_size_mb=config.get("duckdb_cache_size_mb", 2000),
    )
    try:
        first_pool = next(iter(pool_configs.values()))
        pools = manager.get_stock_pools_for_period(
            config["start_date"],
            config["end_date"],
            first_pool.get("filters", []),
            first_pool.get("max_stocks"),
            first_pool.get("sort_by"),
            first_pool.get("ascending", False),
            rebalance_period_months=first_pool.get("rebalance_period_months", 1),
            rebalance_schedule=first_pool.get("rebalance_schedule", "quarterly"),
        )
    finally:
        connection = getattr(manager, "_duckdb_conn", None)
        if connection is not None:
            connection.close()
        adapter = getattr(manager, "_duckdb_adapter", None)
        if adapter is not None:
            adapter.close()
    return {
        str(period): [str(code) for code in (pool_stocks or [])]
        for period, pool_stocks in (pools or {}).items()
    }


def resolve_universe(analysis_context: AnalysisContext) -> List[str]:
    config = analysis_context.runtime_config
    dynamic_pools = _resolve_dynamic_pools(analysis_context)
    if dynamic_pools:
        stocks = sorted({code for codes in dynamic_pools.values() for code in codes})
        if stocks:
            return stocks
    if config.get("code_list"):
        return list(config["code_list"])

    raise ValueError("Unable to resolve mining universe from analysis config")


def _pool_snapshot(context: AnalysisContext) -> dict[str, list[str]]:
    raw_path = str(context.runtime_config.get("pool_snapshot_path") or "").strip()
    if not raw_path:
        return {}
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"pool_snapshot_path does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in pool_snapshot_path {path}: {exc}") from exc
    pools = payload.get("pools") if isinstance(payload, dict) else None
    if not isinstance(pools, dict):
        raise ValueError(f"pool_snapshot_path {path} missing valid 'pools' mapping")
    pool_configs = getattr(context, "pool_configs", None) or {}
    pool_name = next(iter(pool_configs), "")
    selected = pools.get(pool_name) if pool_name else None
    if not pool_name or not isinstance(selected, dict):
        raise ValueError(
            f"pool_snapshot_path {path} does not contain mapping for pool {pool_name!r}"
        )
    if any(not isinstance(codes, list) for codes in selected.values()):
        raise ValueError(
            f"pool_snapshot_path {path} has non-list period members for pool {pool_name!r}"
        )
    resolved = {
        str(period): [str(code) for code in codes]
        for period, codes in selected.items()
    }
    if not resolved:
        raise ValueError(
            f"pool_snapshot_path {path} has empty period mapping for pool {pool_name!r}"
        )
    return resolved


def _query_table(
    context: AnalysisContext, table: str, fields: List[str], stocks: List[str]
) -> pd.DataFrame:
    config = context.runtime_config
    available_columns = _table_columns(context, table)
    price_frequency = ('5m' if table == 'price_data_5m' else 'daily'
                       if table in {config.get('price_table', 'price_data_daily'), 'price_data_daily'} else None)
    helper_paused = (price_frequency is not None and 'money' in fields
                     and 'paused' not in fields and 'paused' in available_columns)
    if helper_paused:
        fields = [*fields, 'paused']
    selected = ["date", "stock_code"] + [
        field
        for field in fields
        if field not in {"date", "stock_code", "code"} and field in available_columns
    ]
    if "date" not in available_columns or "stock_code" not in available_columns:
        raise ValueError(f"Table {table} must contain date and stock_code columns")
    selected_sql = ", ".join(_quote(field) for field in selected)
    # price_data_5m.date is TIMESTAMP; use half-open [start, end + 1d) so full end_date bars load.
    end_date = str(config["end_date"])
    if price_frequency == "5m":
        end_next_day = (
            pd.Timestamp(end_date).normalize() + pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d")
        end_predicate = f"date < '{end_next_day}'"
    else:
        end_predicate = f"date <= '{end_date}'"
    sql = f"""
        SELECT {selected_sql}
        FROM {table}
        WHERE date >= '{config["start_date"]}'
          AND {end_predicate}
          AND stock_code IN {_stock_filter(stocks)}
        ORDER BY date, stock_code
    """

    conn = _connect_data_read_only(_input_duckdb_path(context))
    try:
        _configure_duckdb_spill(conn)
        df = conn.execute(sql).df()
    finally:
        conn.close()

    if df.empty:
        return df
    df = df.rename(columns={"stock_code": "code"})
    df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["date", "code"])
    if price_frequency is not None:
        df = normalize_price_money(df, source='local', frequency=price_frequency)
    return df.drop(columns='paused') if helper_paused else df


def load_daily_price_panel(
    context: AnalysisContext, fields: List[str], stocks: List[str]
) -> pd.DataFrame:
    pit_scale = resolve_symbolic_pit_scale(context)
    pit_enabled = pit_scale is PriceScale.FORWARD_FACTOR
    table = context.runtime_config.get("price_table", "price_data_daily")
    if table == "price_data":
        table = "price_data_daily"
    pit = (getattr(context, "raw_config", None) or {}).get("pit_adjustment") or {}
    factor_column = str(pit.get("factor_column", "factor"))
    query_fields = list(fields)
    if pit_enabled and factor_column not in query_fields:
        query_fields.append(factor_column)
    df = _query_table(context, table, query_fields, stocks)
    if not df.empty and pit_enabled:
        df = adjust_prices_by_factor(df, factor_column, require_factor=True)
    rename = {field: f"daily_{field}" for field in fields if field in df.columns}
    result = df.rename(columns=rename)
    tag_price_scale(result, pit_scale)
    return result


def load_factor_data_panel(
    context: AnalysisContext, fields: List[str], stocks: List[str]
) -> pd.DataFrame:
    if not fields:
        return pd.DataFrame()
    table = context.runtime_config.get(
        "factor_table", context.runtime_config.get("fundamental_table", "factor_data")
    )
    df = _query_table(context, table, fields, stocks)
    if df.empty:
        return df
    rename = {field: f"fd_{field}" for field in fields if field in df.columns}
    return df.rename(columns=rename)


def load_intraday_5m_panel(
    context: AnalysisContext, fields: List[str], stocks: List[str]
) -> pd.DataFrame:
    pit_scale = resolve_symbolic_pit_scale(context)
    pit_enabled = pit_scale is PriceScale.FORWARD_FACTOR
    if not fields:
        empty = pd.DataFrame()
        tag_price_scale(empty, pit_scale)
        return empty
    pit = (getattr(context, "raw_config", None) or {}).get("pit_adjustment") or {}
    factor_column = str(pit.get("factor_column", "factor"))
    query_fields = list(fields)
    if pit_enabled and factor_column not in query_fields:
        query_fields.append(factor_column)
    panel = _query_table(context, "price_data_5m", query_fields, stocks)
    if not panel.empty and pit_enabled:
        panel = adjust_prices_by_factor(panel, factor_column, require_factor=True)
    tag_price_scale(panel, pit_scale)
    return panel


def load_anchor_factor_panel(
    anchor_db_path: str,
    anchor_factor_names: List[str],
    stocks: List[str],
    start_date: str,
    end_date: str,
    *,
    cache_dir: str | None = None,
    anchor_data_snapshot_hash: str | None = None,
) -> pd.DataFrame:
    """Load mainline-anchor factor values into a wide ``anchor__*`` panel.

    The pivot is pushed into DuckDB (one ``MAX(CASE WHEN factor_name = ...)``
    column per anchor, grouped by ``(date, stock_code)``) so the wide panel is
    materialised directly -- no tens-of-millions-row tall transfer and no
    single-threaded pandas pivot.  Anchors absent over this window yield no
    column (per-date residualization uses whichever anchors are present,
    matching the marginal gate).

    When ``cache_dir`` is set and ``anchor_db_path`` resolves to a trusted
    identity, the result is cached as parquet keyed by the anchor DB identity,
    anchor set, window and universe (see :func:`_anchor_panel_cache_path`).
    DuckDB connection / query failures propagate.
    """
    if not anchor_factor_names:
        return pd.DataFrame()
    bindings = dict(binding_contract())
    cache_path = _anchor_panel_cache_path(
        cache_dir,
        anchor_db_path,
        anchor_factor_names,
        stocks,
        start_date,
        end_date,
        anchor_data_snapshot_hash=anchor_data_snapshot_hash,
        bindings=bindings,
    )
    if cache_path is not None and cache_path.exists():
        return pd.read_parquet(cache_path)
    if duckdb is None:
        raise RuntimeError("duckdb is required to load anchor factor values")
    case_columns = ",\n        ".join(
        f"MAX(CASE WHEN factor_name = {_sql_literal(name)} THEN factor_value END) "
        f"AS {_quote('anchor__' + name)}"
        for name in anchor_factor_names
    )
    names_in = ", ".join(_sql_literal(name) for name in anchor_factor_names)
    sql = f"""
        SELECT date, stock_code AS code,
        {case_columns}
        FROM factor_values
        WHERE factor_name IN ({names_in})
          AND date >= {_sql_literal(start_date)}
          AND date <= {_sql_literal(end_date)}
          AND stock_code IN {_stock_filter(stocks)}
          AND factor_value IS NOT NULL
        GROUP BY date, stock_code
    """
    conn = _connect_data_read_only(str(anchor_db_path))
    try:
        _configure_duckdb_spill(conn)
        wide = conn.execute(sql).df()
    finally:
        conn.close()
    if wide.empty:
        return wide
    wide["date"] = pd.to_datetime(wide["date"], format="mixed", errors="coerce")
    wide = wide.dropna(subset=["date", "code"])
    wide = wide.dropna(axis=1, how="all")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        wide.to_parquet(cache_path, index=False)
    return wide


def aggregate_5m_to_daily_features(
    df: pd.DataFrame, specs: Dict[str, FeatureSpec]
) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    if work.duplicated(subset=["date", "code"]).any():
        raise ValueError("Intraday panel contains duplicate (date, code) rows")
    work["trading_date"] = work["date"].dt.normalize()
    selected = [
        spec
        for spec in specs.values()
        if spec.source == "price_5m" and spec.field in work.columns
    ]
    numeric_cols = {
        col
        for spec in selected
        for col in (spec.field, *tuple(spec.dependencies))
        if col in work.columns
    } | {col for col in ("open", "high", "low", "close", "volume", "money") if col in work.columns}
    for col in sorted(numeric_cols):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)
    grouped = work.groupby(["trading_date", "code"], sort=True)
    simple = {
        spec.name: pd.NamedAgg(column=spec.field, aggfunc=str(spec.aggregator))
        for spec in selected
        if spec.aggregator
        in {"first", "last", "max", "min", "median", "mean", "std"}
    }
    pieces = [grouped.agg(**simple)] if simple else []

    range_specs = [spec for spec in selected if spec.aggregator == "range"]
    if range_specs:
        fields = sorted({spec.field for spec in range_specs})
        extrema = grouped[fields].agg(["min", "max"])
        pieces.append(
            pd.DataFrame(
                {
                    spec.name: extrema[(spec.field, "max")]
                    - extrema[(spec.field, "min")]
                    for spec in range_specs
                }
            )
        )

    batched = set(simple) | {spec.name for spec in range_specs}
    for spec in selected:
        if spec.name in batched:
            continue
        series = aggregate_intraday_feature_series(work, grouped, spec)
        if series is None:
            continue
        pieces.append(series.rename(spec.name))

    if not pieces:
        return pd.DataFrame()

    result = pd.concat(pieces, axis=1).reset_index()
    return result.rename(columns={"trading_date": "date"})


def _load_cached_intraday_feature_panel(
    context: AnalysisContext,
    specs: Dict[str, FeatureSpec],
    stocks: List[str],
) -> pd.DataFrame:
    if not specs:
        return pd.DataFrame()

    panels: list[pd.DataFrame] = []
    missing: dict[str, FeatureSpec] = {}
    paths: dict[str, Path | None] = {}
    bindings = dict(binding_contract())
    source_identity = _market_db_cache_identity(context, bindings)
    for name, spec in specs.items():
        path = _intraday_feature_cache_path(
            context,
            spec,
            stocks,
            source_identity=source_identity,
            bindings=bindings,
        )
        paths[name] = path
        if path is None or not path.exists():
            missing[name] = spec
            continue
        cached = pd.read_parquet(path)
        if {"date", "code", name} <= set(cached.columns):
            panels.append(cached[["date", "code", name]])
        else:
            missing[name] = spec

    if missing:
        fields = sorted(
            {
                field
                for spec in missing.values()
                for field in (spec.field, *tuple(spec.dependencies))
            }
        )
        chunk_size = int(
            context.runtime_config.get("five_minute_stock_chunk_size", 0) or 0
        )
        # Preserve each stock's complete history/PIT endpoint. Only the daily
        # summaries survive between batches; publish full-universe caches only
        # after every batch has succeeded. Nonpositive sizes keep legacy loading.
        query_stocks = list(dict.fromkeys(stocks))
        batch_size = chunk_size if chunk_size > 0 else max(len(query_stocks), 1)
        daily_parts: list[pd.DataFrame] = []
        for offset in range(0, len(query_stocks), batch_size):
            raw = load_intraday_5m_panel(
                context, fields, query_stocks[offset : offset + batch_size]
            )
            daily = aggregate_5m_to_daily_features(raw, missing)
            del raw
            if not daily.empty:
                daily_parts.append(daily)
            del daily
        realized = (
            pd.concat(daily_parts, ignore_index=True)
            .sort_values(["date", "code"])
            .reset_index(drop=True)
            if daily_parts
            else pd.DataFrame()
        )
        for name in missing:
            if name not in realized:
                continue
            panel = realized[["date", "code", name]]
            panels.append(panel)
            path = paths[name]
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.parquet")
                panel.to_parquet(temporary, index=False)
                temporary.replace(path)

    if not panels:
        return pd.DataFrame()
    return _merge_panels(panels)


def _resolve_trading_calendar(
    panel: pd.DataFrame | None = None,
    context: AnalysisContext | None = None,
    *,
    calendar: TradingCalendar | None = None,
) -> TradingCalendar:
    """Resolve the authoritative trading calendar without inferring from observations."""
    if calendar is not None:
        return calendar
    attrs = getattr(panel, "attrs", None) if panel is not None else None
    if isinstance(attrs, dict) and attrs.get("trading_calendar") is not None:
        return attrs["trading_calendar"]
    if context is not None:
        explicit = context.runtime_config.get("trading_calendar")
        if explicit is not None:
            return explicit
        db_path = context.runtime_config.get("duckdb_path") or binding_contract().get("input_db")
        if db_path:
            conn = _connect_data_read_only(str(db_path))
            try:
                return load_trading_calendar(conn)
            finally:
                conn.close()
    else:
        bound_db = binding_contract().get("input_db")
        if bound_db:
            conn = _connect_data_read_only(str(bound_db))
            try:
                return load_trading_calendar(conn)
            finally:
                conn.close()
    raise ValueError(
        "TradingCalendar is required for symbolic labeling and splitting; "
        "supply calendar=, context with duckdb_path/trading_calendar, or QUANT_DATA_BINDINGS"
    )


def _label_single_lag(
    pricing: pd.Series,
    calendar: TradingCalendar,
    execution_lag: int,
    periods: tuple[int, ...],
) -> dict[int, pd.Series]:
    try:
        labeled = label_daily_returns(pricing, calendar, execution_lag, periods).returns
        return {period: labeled[f"{period}D"] for period in periods}
    except ForwardReturnsValidationError as exc:
        if "未能计算出任何前瞻收益率" not in str(exc):
            raise
        if len(periods) == 1:
            return {periods[0]: pd.Series(dtype=float)}
        results: dict[int, pd.Series] = {}
        for period in periods:
            results.update(_label_single_lag(pricing, calendar, execution_lag, (period,)))
        return results


def _require_positive_int(raw: object, field: str, *, min_value: int = 1) -> int:
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"{field} must be an integer >= {min_value}")
    value = int(raw)
    if value < min_value:
        raise ValueError(f"{field} must be >= {min_value}, got {value}")
    return value


def calculate_forward_return(
    panel: pd.DataFrame,
    horizon: int,
    *,
    calendar: TradingCalendar | None = None,
    start: int = 2,
) -> pd.DataFrame:
    validated_start = _require_positive_int(start, "start")
    (validated_horizon,) = validate_daily_horizons((horizon,), validated_start - 1)
    end = validated_start + validated_horizon - 1
    labeled, label_columns = calculate_forward_returns(
        panel,
        {
            "label": {
                "targets": [
                    {
                        "name": f"ret_{validated_start}_{end}",
                        "start": validated_start,
                        "end": end,
                    }
                ]
            }
        },
        calendar=calendar,
    )
    return labeled.drop(columns=label_columns)


def _label_targets(config: dict) -> list[dict]:
    label_cfg = config.get("label", {})
    if label_cfg is None:
        label_cfg = {}
    if not isinstance(label_cfg, dict):
        raise ValueError("label config must be a mapping")
    raw_horizon = label_cfg["target_period"] if "target_period" in label_cfg else 5
    horizon = _require_positive_int(raw_horizon, "label.target_period")
    targets = label_cfg.get("targets", [])
    if targets:
        if not isinstance(targets, (list, tuple)):
            raise ValueError("label.targets must be a list")
        return _normalize_targets(list(targets))
    return [{"name": f"ret_2_{horizon + 1}", "start": 2, "end": horizon + 1}]


def _post_rerank_periods(config: dict) -> tuple[int, ...]:
    rerank = config.get("post_rerank", {})
    if not isinstance(rerank, dict) or not rerank.get("enabled", False):
        return ()
    raw = rerank.get("periods", [1, 5, 10])
    if not isinstance(raw, (list, tuple)):
        return ()
    periods: list[int] = []
    for item in raw:
        try:
            value = int(item)
        except (TypeError, ValueError):
            continue
        if value > 0 and value not in periods:
            periods.append(value)
    return tuple(periods)


def _normalize_targets(targets: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    seen_specs: dict[str, tuple[int, int]] = {}
    for target in targets:
        if not isinstance(target, dict):
            raise ValueError("label.targets entries must be mappings")
        start = _require_positive_int(
            target["start"] if "start" in target else 2,
            "label.targets.start",
        )
        end = _require_positive_int(
            target["end"] if "end" in target else start,
            "label.targets.end",
            min_value=start,
        )
        name = str(target.get("name") or f"ret_{start}_{end}")
        if name in seen_specs and seen_specs[name] != (start, end):
            raise ValueError(f"Conflicting duplicate label target name {name!r}")
        seen_specs[name] = (start, end)
        normalized.append({"name": name, "start": start, "end": end})
    return normalized


def _rerank_targets(config: dict) -> list[dict]:
    return [
        {
            "name": f"ret_2_{int(period) + 1}",
            "column": f"rerank_label__ret_2_{int(period) + 1}",
            "start": 2,
            "end": int(period) + 1,
        }
        for period in _post_rerank_periods(config)
    ]


def max_label_horizon(config: dict) -> int:
    primary_targets = _normalize_targets(_label_targets(config))
    rerank_targets = _rerank_targets(config)
    return max(target["end"] for target in (*primary_targets, *rerank_targets))


def _compute_authoritative_label_series(
    work: pd.DataFrame,
    config: dict,
    resolved_calendar: TradingCalendar,
    *,
    include_rerank: bool = False,
) -> tuple[
    list[dict],
    list[str],
    list[str],
    list[tuple[int, int]],
    dict[tuple[int, int], pd.Series],
    int,
]:
    primary_targets = _normalize_targets(_label_targets(config))
    rerank_targets = _rerank_targets(config) if include_rerank else []
    primary_columns = [f"label__{target['name']}" for target in primary_targets]
    rerank_columns = [target["column"] for target in rerank_targets]
    all_columns = [*primary_columns, *rerank_columns]
    all_specs = [*primary_targets, *rerank_targets]
    max_horizon = max(target["end"] for target in all_specs)

    periods_by_lag: dict[int, list[int]] = {}
    target_keys: list[tuple[int, int]] = []
    for target in all_specs:
        start = target["start"]
        end = target["end"]
        execution_lag = start - 1
        period = end - execution_lag
        target_keys.append((execution_lag, period))
        periods_by_lag.setdefault(execution_lag, [])
        if period not in periods_by_lag[execution_lag]:
            periods_by_lag[execution_lag].append(period)

    labeled_series: dict[tuple[int, int], pd.Series] = {}
    if work.empty:
        return primary_targets, primary_columns, all_columns, target_keys, labeled_series, max_horizon

    pricing = pd.Series(
        work["daily_close"].to_numpy(),
        index=pd.MultiIndex.from_arrays([work["date"], work["code"]], names=["date", "asset"]),
        name="close",
    )
    if pricing.dropna().empty:
        for key in set(target_keys):
            labeled_series[key] = pd.Series(dtype=float)
    else:
        for execution_lag, periods in periods_by_lag.items():
            for period, series in _label_single_lag(
                pricing, resolved_calendar, execution_lag, tuple(periods)
            ).items():
                labeled_series[(execution_lag, period)] = series

    return primary_targets, primary_columns, all_columns, target_keys, labeled_series, max_horizon


def calculate_forward_returns(
    panel: pd.DataFrame,
    config: dict,
    *,
    calendar: TradingCalendar | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    if "daily_close" not in panel.columns:
        raise ValueError("daily_close is required to calculate forward returns")

    work = panel.sort_values(["code", "date"]).reset_index(drop=True)
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    work = work.dropna(subset=["date", "code"]).reset_index(drop=True)
    resolved_calendar = _resolve_trading_calendar(work, calendar=calendar)
    (
        primary_targets,
        primary_columns,
        _,
        target_keys,
        labeled_series,
        _,
    ) = _compute_authoritative_label_series(
        work, config, resolved_calendar, include_rerank=False
    )
    primary_max_horizon = max(target["end"] for target in primary_targets)

    if work.empty:
        for column in primary_columns:
            work[column] = pd.Series(dtype=float)
        work["label"] = pd.Series(dtype=float)
        work.attrs["trading_calendar"] = resolved_calendar
        work.attrs["label_targets"] = primary_targets
        work.attrs["label_max_horizon"] = primary_max_horizon
        return work, primary_columns

    row_keys = pd.MultiIndex.from_arrays([work["date"], work["code"]], names=["date", "asset"])
    for column, key in zip(primary_columns, target_keys):
        work[column] = labeled_series[key].reindex(row_keys).to_numpy(dtype=float)

    if len(primary_columns) == 1:
        work["label"] = work[primary_columns[0]]
    else:
        work["label"] = work[primary_columns].mean(axis=1, skipna=True)
    work.attrs["trading_calendar"] = resolved_calendar
    work.attrs["label_targets"] = primary_targets
    work.attrs["label_max_horizon"] = primary_max_horizon
    return work, primary_columns


def _authoritative_label_table(
    daily: pd.DataFrame,
    config: dict,
    resolved_calendar: TradingCalendar,
) -> tuple[pd.DataFrame, list[str], list[dict], int]:
    work = daily.sort_values(["code", "date"]).copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    work = work.dropna(subset=["date", "code"])
    (
        primary_targets,
        primary_columns,
        all_columns,
        target_keys,
        labeled_series,
        max_horizon,
    ) = _compute_authoritative_label_series(
        work, config, resolved_calendar, include_rerank=True
    )

    non_empty = {
        column: labeled_series[key]
        for column, key in zip(all_columns, target_keys)
        if not labeled_series.get(key, pd.Series(dtype=float)).empty
    }
    if non_empty:
        label_table = pd.DataFrame(non_empty)
        for column in all_columns:
            if column not in label_table.columns:
                label_table[column] = np.nan
        label_table = label_table[all_columns]
        label_table.index.names = ["date", "code"]
        label_df = label_table.reset_index()
        label_df["date"] = pd.to_datetime(label_df["date"], errors="coerce").dt.normalize()
    else:
        label_df = pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "code": pd.Series(dtype=object),
                **{column: pd.Series(dtype=float) for column in all_columns},
            }
        )

    for column in all_columns:
        label_df[column] = pd.to_numeric(label_df[column], errors="coerce").astype(float)
    label_df["label"] = (
        label_df[primary_columns[0]]
        if len(primary_columns) == 1
        else label_df[primary_columns].mean(axis=1, skipna=True)
    )
    return label_df, all_columns, primary_targets, max_horizon


def _merge_panels(panels: List[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [panel for panel in panels if panel is not None and not panel.empty]
    if not non_empty:
        raise ValueError("No feature panels were loaded")
    merged = non_empty[0]
    for panel in non_empty[1:]:
        merged = merged.merge(panel, on=["date", "code"], how="outer")
    return merged


def build_training_panel(
    config: dict,
    context: AnalysisContext,
    *,
    anchor_factor_names: List[str] | None = None,
    anchor_db_path: str | None = None,
    drop_missing_labels: bool = False,
    calendar: TradingCalendar | None = None,
) -> pd.DataFrame:
    pit_scale = resolve_symbolic_pit_scale(context)
    feature_config = config.get("features", {})
    feature_space = build_feature_space(config)
    dynamic_pools = _resolve_dynamic_pools(context)
    if dynamic_pools:
        stocks = sorted({code for codes in dynamic_pools.values() for code in codes})
        if not stocks:
            raise ValueError("Unable to resolve mining universe from analysis config")
    elif context.runtime_config.get("code_list"):
        stocks = list(context.runtime_config["code_list"])
    else:
        raise ValueError("Unable to resolve mining universe from analysis config")
    anchors = list(anchor_factor_names or [])
    expected_anchor_columns = {f"anchor__{name}" for name in anchors}
    primary_targets = _normalize_targets(_label_targets(config))
    expected_label_columns = {
        *(f"label__{target['name']}" for target in primary_targets),
        *(target["column"] for target in _rerank_targets(config)),
    }
    resolved_calendar = _resolve_trading_calendar(context=context, calendar=calendar)
    cache_path = _panel_cache_path(
        config,
        context,
        stocks,
        anchors,
        anchor_db_path=anchor_db_path,
        drop_missing_labels=drop_missing_labels,
        calendar_fingerprint=resolved_calendar.fingerprint,
        dynamic_pools=dynamic_pools,
    )
    if cache_path is not None and cache_path.exists():
        from utils.parquet_cache import read_parquet_frame

        cached, cached_extra = read_parquet_frame(cache_path)
        cached_cal_fp = cached_extra.get("trading_calendar_fingerprint")
        cached_scale = resolve_price_scale(cached) if isinstance(cached, pd.DataFrame) else None
        if (
            isinstance(cached, pd.DataFrame)
            and not cached.empty
            and {"in_pool", "label_valid"} <= set(cached.columns)
            and expected_anchor_columns <= set(cached.columns)
            and expected_label_columns <= set(cached.columns)
            and cached_cal_fp == resolved_calendar.fingerprint
            and (cached_scale is None or cached_scale is pit_scale)
        ):
            cached.attrs["trading_calendar"] = resolved_calendar
            if cached_scale is None:
                tag_price_scale(cached, pit_scale)
            return cached

    daily_fields = sorted(set(feature_config.get("daily_price_fields", [])) | {"close"})
    daily = load_daily_price_panel(context, daily_fields, stocks)
    if daily.empty or "daily_close" not in daily.columns:
        raise ValueError("daily_close is required to calculate forward returns")
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    daily = daily.dropna(subset=["date", "code"])
    if not daily.empty:
        # Validate calendar coverage across the observed range before dropping in-coverage holidays/weekends.
        sessions = (
            pd.DatetimeIndex(
                resolved_calendar.sessions(daily["date"].min(), daily["date"].max())
            )
            .normalize()
            .unique()
            .sort_values()
        )
        daily = daily[daily["date"].isin(sessions)].copy()
    if daily.empty:
        raise ValueError("No daily price observations fall within the resolved trading calendar")
    label_df, label_columns, primary_targets, max_horizon = _authoritative_label_table(
        daily, config, resolved_calendar
    )

    intraday_specs = {
        name: spec
        for name, spec in feature_space.features.items()
        if spec.source == "price_5m"
    }
    factor_fields = sorted(
        {
            spec.field
            for spec in feature_space.features.values()
            if spec.source == "factor_data"
        }
    )
    factor_data = load_factor_data_panel(context, factor_fields, stocks)
    intraday = _load_cached_intraday_feature_panel(context, intraday_specs, stocks)
    if factor_data is not None and not factor_data.empty and "date" in factor_data.columns:
        factor_data = factor_data.assign(
            date=pd.to_datetime(factor_data["date"], errors="coerce").dt.normalize()
        )
    if intraday is not None and not intraday.empty and "date" in intraday.columns:
        intraday = intraday.assign(
            date=pd.to_datetime(intraday["date"], errors="coerce").dt.normalize()
        )

    panel = _merge_panels([daily, factor_data, intraday])
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
    panel = panel.dropna(subset=["date", "code"])
    panel = panel.merge(label_df, on=["date", "code"], how="left")

    feature_names = list(feature_space.features)
    available = [name for name in feature_names if name in panel.columns]
    if not available:
        raise ValueError(
            "No configured symbolic features were available in the loaded panel"
        )

    anchor_columns: List[str] = []
    if anchors and anchor_db_path:
        anchor_panel = load_anchor_factor_panel(
            anchor_db_path,
            anchors,
            stocks,
            str(context.runtime_config["start_date"]),
            str(context.runtime_config["end_date"]),
            cache_dir=context.runtime_config.get("cache_dir"),
            anchor_data_snapshot_hash=context.runtime_config.get(
                "anchor_data_snapshot_hash"
            ),
        )
        if not anchor_panel.empty:
            anchor_panel["date"] = pd.to_datetime(
                anchor_panel["date"], errors="coerce"
            ).dt.normalize()
            anchor_panel = anchor_panel.dropna(subset=["date", "code"])
            panel = panel.merge(anchor_panel, on=["date", "code"], how="left")
            anchor_columns = [
                column for column in panel.columns if str(column).startswith("anchor__")
            ]

    missing_anchor_columns = sorted(expected_anchor_columns - set(anchor_columns))
    if missing_anchor_columns:
        raise ValueError(
            "missing requested anchor columns: " + ", ".join(missing_anchor_columns)
        )

    # Align to continuous trading calendar sessions x universe codes starting at each
    # stock's first observed session (causal prefix-invariant; keeps suspensions as NaN
    # without backfilling pre-listing placeholder rows for future-appearing stocks).
    sessions = pd.DatetimeIndex(resolved_calendar.sessions()).normalize().unique().sort_values()
    panel = panel[panel["date"].isin(sessions)].copy()
    if panel.empty:
        raise ValueError("No panel observations fall within the resolved trading calendar")
    panel["code"] = panel["code"].astype(str)
    if panel.duplicated(subset=["date", "code"]).any():
        raise ValueError("Panel contains duplicate (date, code) rows before calendar alignment")
    first_obs_by_code = panel.groupby("code")["date"].min()
    target_sessions = sessions[
        (sessions >= panel["date"].min()) & (sessions <= panel["date"].max())
    ]
    panel_codes = sorted(first_obs_by_code.index)
    full_index = pd.MultiIndex.from_product(
        [target_sessions, panel_codes],
        names=["date", "code"],
    )
    first_obs_per_row = full_index.get_level_values("code").map(first_obs_by_code)
    full_index = full_index[full_index.get_level_values("date") >= first_obs_per_row]
    panel = panel.set_index(["date", "code"]).reindex(full_index).reset_index()

    panel = panel[
        ["date", "code", "label"] + label_columns + available + anchor_columns
    ].replace([np.inf, -np.inf], np.nan)
    if dynamic_pools:
        panel["in_pool"] = date_level_pool_mask_for_long_df(
            panel["date"], panel["code"], dynamic_pools
        )
    else:
        panel["in_pool"] = True
    panel["in_pool"] = panel["in_pool"].astype(bool)
    label_values = pd.to_numeric(panel["label"], errors="coerce").to_numpy(dtype=float)
    panel["label_valid"] = np.isfinite(label_values)
    panel = panel[
        ["date", "code", "label", "in_pool", "label_valid"]
        + label_columns
        + available
        + anchor_columns
    ]
    if drop_missing_labels:
        panel = panel.dropna(subset=["label"])
    panel = panel.sort_values(["date", "code"]).reset_index(drop=True)
    panel.attrs["trading_calendar"] = resolved_calendar
    panel.attrs["label_targets"] = primary_targets
    panel.attrs["label_max_horizon"] = max_horizon
    tag_price_scale(panel, pit_scale)
    if cache_path is not None:
        from utils.parquet_cache import write_parquet_frame

        serializable_attrs = {k: v for k, v in panel.attrs.items() if k != "trading_calendar"}
        write_parquet_frame(
            panel,
            cache_path,
            attrs_override=serializable_attrs,
            extra_meta={"trading_calendar_fingerprint": resolved_calendar.fingerprint},
        )
    return panel


def _resolve_split_calendar(
    panel: pd.DataFrame,
    calendar: TradingCalendar | None,
) -> TradingCalendar:
    attrs = getattr(panel, "attrs", None)
    panel_calendar = attrs.get("trading_calendar") if isinstance(attrs, dict) else None
    if calendar is not None and panel_calendar is not None:
        if getattr(calendar, "fingerprint", None) != getattr(panel_calendar, "fingerprint", None):
            raise ValueError(
                "Split calendar does not match the trading calendar used to label panel"
            )
        return panel_calendar
    active = calendar if calendar is not None else panel_calendar
    if active is not None:
        return active
    return _resolve_trading_calendar(panel, calendar=None)


def _required_label_horizon(panel: pd.DataFrame) -> int:
    required = 0
    attrs = getattr(panel, "attrs", None)
    if isinstance(attrs, dict):
        raw_max = attrs.get("label_max_horizon")
        if isinstance(raw_max, (int, np.integer)) and not isinstance(raw_max, bool):
            required = max(required, int(raw_max))
        raw_targets = attrs.get("label_targets")
        if isinstance(raw_targets, list):
            for item in raw_targets:
                if not isinstance(item, dict) or "end" not in item:
                    continue
                col = f"label__{item.get('name', '')}"
                if col not in panel.columns or panel[col].notna().any():
                    required = max(required, int(item["end"]))
    for col in panel.columns:
        match = _LABEL_TARGET_COL_RE.match(str(col)) or _RERANK_LABEL_COL_RE.match(str(col))
        if match and match.lastindex is not None and panel[col].notna().any():
            required = max(required, int(match.group(match.lastindex)))
    return required


def _copy_label_attrs(target: pd.DataFrame, source: pd.DataFrame, active_calendar: TradingCalendar) -> None:
    target.attrs["trading_calendar"] = active_calendar
    attrs = getattr(source, "attrs", None)
    if isinstance(attrs, dict):
        if "label_targets" in attrs:
            target.attrs["label_targets"] = attrs["label_targets"]
        if "label_max_horizon" in attrs:
            target.attrs["label_max_horizon"] = attrs["label_max_horizon"]


def _causal_prefix_sort_columns(frame: pd.DataFrame) -> list[str]:
    return ["date", "code"] if "code" in frame.columns else ["date"]


def attach_causal_prefix(
    target: pd.DataFrame,
    history: pd.DataFrame | None,
    *,
    existing_prefix: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach strictly causal (< target_min) warmup rows to ``target.attrs``."""
    if target.empty or "date" not in target.columns:
        target.attrs.pop(_CAUSAL_PREFIX_ATTR, None)
        return target
    target_dates = pd.to_datetime(target["date"], errors="coerce").dt.normalize().dropna()
    if target_dates.empty:
        target.attrs.pop(_CAUSAL_PREFIX_ATTR, None)
        return target
    target_min = target_dates.min()

    history_part = pd.DataFrame()
    if history is not None and not history.empty and "date" in history.columns:
        history_dates = pd.to_datetime(history["date"], errors="coerce").dt.normalize()
        history_part = history.loc[history_dates < target_min].copy()

    existing_part = pd.DataFrame()
    if existing_prefix is not None and not existing_prefix.empty and "date" in existing_prefix.columns:
        existing_dates = pd.to_datetime(existing_prefix["date"], errors="coerce").dt.normalize()
        upper_bound = target_min
        if not history_part.empty:
            hist_min = pd.to_datetime(history_part["date"], errors="coerce").dt.normalize().min()
            if pd.notna(hist_min):
                upper_bound = min(target_min, hist_min)
        existing_part = existing_prefix.loc[existing_dates < upper_bound].copy()

    parts = [part for part in (existing_part, history_part) if not part.empty]
    if not parts:
        target.attrs.pop(_CAUSAL_PREFIX_ATTR, None)
        return target

    prefix = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    prefix = prefix.sort_values(_causal_prefix_sort_columns(prefix), kind="mergesort").reset_index(drop=True)
    if "label_valid" in prefix.columns:
        prefix["label_valid"] = False
    prefix.attrs = {}
    target.attrs[_CAUSAL_PREFIX_ATTR] = prefix
    return target


def _causal_eval_frame(
    panel: pd.DataFrame,
    frame_cache: dict | None = None,
) -> tuple[pd.DataFrame, int, np.ndarray | None]:
    prefix = getattr(panel, "attrs", {}).get(_CAUSAL_PREFIX_ATTR)
    if (
        not isinstance(prefix, pd.DataFrame)
        or prefix.empty
        or panel.empty
        or "date" not in panel.columns
        or "date" not in prefix.columns
    ):
        return panel, 0, None

    cache_key = (id(panel), int(len(panel)), id(prefix), int(len(prefix)))
    if frame_cache is not None and cache_key in frame_cache:
        return frame_cache[cache_key]

    target_dates = pd.to_datetime(panel["date"], errors="coerce").dt.normalize().dropna()
    if target_dates.empty:
        return panel, 0, None
    target_min = target_dates.min()
    prefix_dates = pd.to_datetime(prefix["date"], errors="coerce").dt.normalize()
    warmup = prefix.loc[prefix_dates < target_min]
    if warmup.empty:
        return panel, 0, None

    eval_cols = [
        col
        for col in panel.columns
        if col not in {"label", "label_valid"}
        and not str(col).startswith(("label__", "rerank_label__"))
    ]
    raw_target = panel.reset_index(drop=True)
    sort_cols = _causal_prefix_sort_columns(raw_target)
    sorted_target = raw_target.sort_values(sort_cols, kind="mergesort")
    perm = sorted_target.index.to_numpy()
    inv_perm: np.ndarray | None = None
    if not np.array_equal(perm, np.arange(len(perm))):
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(len(perm))

    warmup_sorted = warmup.sort_values(_causal_prefix_sort_columns(warmup), kind="mergesort")
    warmup_cols = {}
    for col in eval_cols:
        if col in warmup_sorted.columns:
            warmup_cols[col] = warmup_sorted[col].to_numpy()
        else:
            dtype = sorted_target[col].dtype
            fill_dtype = float if np.issubdtype(dtype, np.number) else object
            warmup_cols[col] = np.full(len(warmup_sorted), np.nan, dtype=fill_dtype)
    warmup_frame = pd.DataFrame(warmup_cols)
    target_frame = sorted_target[eval_cols].reset_index(drop=True)
    eval_frame = pd.concat([warmup_frame, target_frame], ignore_index=True)
    entry = (eval_frame, int(len(warmup_frame)), inv_perm)
    if frame_cache is not None:
        frame_cache[cache_key] = entry
    return entry


def evaluate_panel_expression(
    expr,
    panel: pd.DataFrame,
    *,
    cache: dict | None = None,
    frame_cache: dict | None = None,
    evaluator=None,
    cached_evaluator=None,
) -> pd.Series:
    """Evaluate ``expr`` on ``panel`` with strictly causal warmup prefix when present."""
    eval_frame, n_prefix, inv_perm = _causal_eval_frame(panel, frame_cache=frame_cache)
    if cache is None:
        result = (evaluator or evaluate_expression)(expr, eval_frame)
    else:
        result = (cached_evaluator or evaluate_expression_cached)(expr, eval_frame, cache)
    if n_prefix == 0:
        return result
    tail = result.iloc[n_prefix:].to_numpy()
    if inv_perm is not None:
        tail = tail[inv_perm]
    return pd.Series(tail, index=panel.index, dtype=result.dtype)


def _embargo_exit_date(
    day: pd.Timestamp,
    embargo_days: int,
    sessions: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    if embargo_days <= 0:
        return day
    if sessions.empty:
        return None
    if day in sessions:
        target_index = int(sessions.get_loc(day)) + int(embargo_days)
    else:
        pos = int(sessions.searchsorted(day, side="right")) - 1
        target_index = (int(embargo_days) - 1) if pos < 0 else (pos + int(embargo_days))
    if target_index >= len(sessions):
        return None
    return pd.Timestamp(sessions[target_index]).normalize()


def _max_allowed_embargo_date(
    dates: list[pd.Timestamp],
    boundary: pd.Timestamp,
    embargo_days: int,
    sessions: pd.DatetimeIndex,
    error_message: str,
) -> pd.Timestamp:
    allowed = [
        date
        for date in dates
        if date < boundary
        and (exit_date := _embargo_exit_date(date, embargo_days, sessions)) is not None
        and exit_date < boundary
    ]
    if not allowed:
        raise ValueError(error_message)
    return max(allowed)


def _scoring_mask(frame: pd.DataFrame) -> pd.Series | None:
    if ("label_valid" not in frame.columns) and ("in_pool" not in frame.columns):
        return None
    in_pool = (
        frame["in_pool"].fillna(False).astype(bool)
        if "in_pool" in frame.columns
        else pd.Series(True, index=frame.index, dtype=bool)
    )
    label_valid = (
        frame["label_valid"].fillna(False).astype(bool)
        if "label_valid" in frame.columns
        else pd.Series(True, index=frame.index, dtype=bool)
    )
    return in_pool & label_valid


def _has_scoring_rows(frame: pd.DataFrame) -> bool:
    if frame.empty:
        return False
    mask = _scoring_mask(frame)
    return True if mask is None else bool(mask.any())


def split_train_valid_with_metadata(
    panel: pd.DataFrame,
    train_ratio: float,
    embargo_days: int = 0,
    train_end_date: str | None = None,
    valid_start_date: str | None = None,
    *,
    calendar: TradingCalendar | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    date_values = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
    unique_dates = sorted(date_values.dropna().unique())
    unique_dates = [pd.Timestamp(date).normalize() for date in unique_dates]
    if len(unique_dates) < 2:
        raise ValueError("Need at least two dates for train/validation split")

    scoring_mask = _scoring_mask(panel)
    if scoring_mask is not None:
        split_dates = sorted(date_values[scoring_mask].dropna().unique())
        split_dates = [pd.Timestamp(date).normalize() for date in split_dates]
        if len(split_dates) < 2:
            raise ValueError("Need at least two valid scoring dates for train/validation split")
    else:
        split_dates = unique_dates

    active_calendar = _resolve_split_calendar(panel, calendar)
    sessions = active_calendar.sessions()
    required_horizon = _required_label_horizon(panel)
    if required_horizon > 0 and int(embargo_days) < required_horizon:
        raise ValueError(
            f"embargo_days ({int(embargo_days)}) must be >= max label horizon ({required_horizon})"
        )
    embargo = max(0, int(embargo_days), required_horizon)

    explicit_train_end = (
        pd.Timestamp(train_end_date).normalize() if train_end_date else None
    )
    explicit_valid_start = (
        pd.Timestamp(valid_start_date).normalize() if valid_start_date else None
    )

    if explicit_train_end is not None:
        requested_train_end = explicit_train_end
    else:
        split_idx = max(
            1, min(len(split_dates) - 1, int(len(split_dates) * train_ratio))
        )
        requested_train_end = split_dates[split_idx - 1]

    train_end_auto_adjusted = False
    dropped_train_dates = 0
    if explicit_valid_start is not None:
        valid_start = explicit_valid_start
        valid_start_index = sum(date < valid_start for date in split_dates)
        if valid_start_index >= len(split_dates):
            raise ValueError(
                "Explicit valid_start_date produced an empty validation partition"
            )
        max_allowed_train_end = _max_allowed_embargo_date(
            split_dates,
            valid_start,
            embargo,
            sessions,
            "Not enough pre-validation dates to satisfy embargo_days",
        )
        effective_train_end = min(requested_train_end, max_allowed_train_end)
        if effective_train_end < requested_train_end:
            train_end_auto_adjusted = True
            dropped_train_dates = sum(
                max_allowed_train_end < date <= requested_train_end
                for date in split_dates
            )
    else:
        effective_train_end = requested_train_end
        exit_date = _embargo_exit_date(effective_train_end, embargo, sessions)
        if exit_date is None:
            raise ValueError(
                "Not enough post-embargo dates to produce a non-empty validation partition"
            )
        post_embargo_dates = [date for date in split_dates if date > exit_date]
        if not post_embargo_dates:
            raise ValueError(
                "Not enough post-embargo dates to produce a non-empty validation partition"
            )
        valid_start = post_embargo_dates[0]

    train = panel[date_values <= effective_train_end].copy()
    if train.empty or (
        scoring_mask is not None and not bool(scoring_mask[date_values <= effective_train_end].any())
    ):
        raise ValueError("Train/validation split produced an empty training partition")
    split_date = max(
        pd.to_datetime(train["date"], errors="coerce").dt.normalize().dropna().unique()
    )
    split_date = pd.Timestamp(split_date).normalize()
    split_idx = max(1, sum(date <= split_date for date in split_dates))

    valid = panel[date_values >= valid_start].copy()
    if valid.empty or (
        scoring_mask is not None and not bool(scoring_mask[date_values >= valid_start].any())
    ):
        raise ValueError("Train/validation split produced an empty validation partition")
    _copy_label_attrs(train, panel, active_calendar)
    _copy_label_attrs(valid, panel, active_calendar)
    attach_causal_prefix(valid, panel)

    split_index = max(0, sum(date <= split_date for date in split_dates) - 1)
    valid_start_index = sum(
        date < pd.Timestamp(valid_start).normalize() for date in split_dates
    )
    metadata = {
        "split_date": pd.Timestamp(split_date).strftime("%Y-%m-%d"),
        "valid_start": pd.Timestamp(valid_start).strftime("%Y-%m-%d"),
        "train_ratio": float(train_ratio),
        "embargo_days": int(embargo_days),
        "required_embargo_days": int(required_horizon),
        "split_index": int(split_index),
        "valid_start_index": int(valid_start_index),
        "n_dates": int(len(split_dates)),
        "requested_train_end_date": pd.Timestamp(requested_train_end).strftime(
            "%Y-%m-%d"
        ),
        "effective_train_end_date": pd.Timestamp(effective_train_end).strftime(
            "%Y-%m-%d"
        ),
        "train_end_auto_adjusted": bool(train_end_auto_adjusted),
        "dropped_train_dates": int(dropped_train_dates),
        "train_end_date_explicit": pd.Timestamp(explicit_train_end).strftime("%Y-%m-%d")
        if explicit_train_end is not None
        else "",
        "valid_start_date_explicit": pd.Timestamp(explicit_valid_start).strftime(
            "%Y-%m-%d"
        )
        if explicit_valid_start is not None
        else "",
    }
    return train, valid, metadata


def split_train_valid(
    panel: pd.DataFrame,
    train_ratio: float,
    embargo_days: int = 0,
    train_end_date: str | None = None,
    valid_start_date: str | None = None,
    *,
    calendar: TradingCalendar | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, valid, _ = split_train_valid_with_metadata(
        panel,
        train_ratio,
        embargo_days=embargo_days,
        train_end_date=train_end_date,
        valid_start_date=valid_start_date,
        calendar=calendar,
    )
    return train, valid


def split_train_valid_holdout_with_metadata(
    panel: pd.DataFrame,
    train_ratio: float,
    embargo_days: int = 0,
    train_end_date: str | None = None,
    valid_start_date: str | None = None,
    valid_end_date: str | None = None,
    holdout_start_date: str | None = None,
    holdout_embargo_days: int = 0,
    *,
    calendar: TradingCalendar | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Three-way ``train`` / ``valid`` / ``holdout`` split.

    ``valid`` is bounded to ``[valid_start, valid_end]`` and the ``holdout``
    partition (``date >= holdout_start``) is carved out so it never enters the
    search. When neither ``valid_end_date`` nor ``holdout_start_date`` is
    provided, the holdout partition is empty and ``valid`` matches the legacy
    two-way :func:`split_train_valid_with_metadata` behaviour.

    ``holdout_embargo_days`` mirrors the train->valid ``embargo_days`` semantics
    at the valid->holdout boundary: that many trading dates are kept strictly
    between the last valid date and ``holdout_start`` by trimming the valid
    TAIL (the holdout window stays as configured). Without it, the forward
    return labels of the last valid dates (up to the max label horizon) overlap
    the first holdout returns, so selection on valid would peek at the gate
    window.
    """
    train, valid_full, metadata = split_train_valid_with_metadata(
        panel,
        train_ratio,
        embargo_days=embargo_days,
        train_end_date=train_end_date,
        valid_start_date=valid_start_date,
        calendar=calendar,
    )
    valid_dates = pd.to_datetime(valid_full["date"], errors="coerce").dt.normalize()
    explicit_valid_end = (
        pd.Timestamp(valid_end_date).normalize() if valid_end_date else None
    )
    explicit_holdout_start = (
        pd.Timestamp(holdout_start_date).normalize() if holdout_start_date else None
    )

    if explicit_valid_end is not None:
        valid = valid_full[valid_dates <= explicit_valid_end].copy()
    elif explicit_holdout_start is not None:
        valid = valid_full[valid_dates < explicit_holdout_start].copy()
    else:
        valid = valid_full.copy()
    if not _has_scoring_rows(valid):
        raise ValueError(
            "valid_end_date/holdout_start_date produced an empty validation partition"
        )

    holdout_embargo_dropped_valid_dates = 0
    holdout_embargo_valid_end = ""
    active_calendar = _resolve_split_calendar(panel, calendar)
    required_horizon = _required_label_horizon(panel)
    if explicit_holdout_start is not None and required_horizon > 0 and int(holdout_embargo_days) < required_horizon:
        raise ValueError(
            f"holdout_embargo_days ({int(holdout_embargo_days)}) must be >= max label horizon ({required_horizon})"
        )
    if explicit_holdout_start is not None and int(holdout_embargo_days) > 0:
        all_dates = [
            pd.Timestamp(date).normalize()
            for date in sorted(
                pd.to_datetime(panel["date"], errors="coerce")
                .dt.normalize()
                .dropna()
                .unique()
            )
        ]
        sessions = active_calendar.sessions()
        max_valid_end = _max_allowed_embargo_date(
            all_dates,
            explicit_holdout_start,
            int(holdout_embargo_days),
            sessions,
            "Not enough pre-holdout dates to satisfy holdout_embargo_days",
        )
        holdout_embargo_valid_end = max_valid_end.strftime("%Y-%m-%d")
        valid_only_dates = pd.to_datetime(valid["date"], errors="coerce").dt.normalize()
        holdout_embargo_dropped_valid_dates = int(
            valid_only_dates[valid_only_dates > max_valid_end].nunique()
        )
        if holdout_embargo_dropped_valid_dates > 0:
            valid = valid[valid_only_dates <= max_valid_end].copy()
        if not _has_scoring_rows(valid):
            raise ValueError(
                "holdout_embargo_days trimmed the validation partition to empty"
            )

    if explicit_holdout_start is not None:
        holdout = valid_full[valid_dates >= explicit_holdout_start].copy()
        if not _has_scoring_rows(holdout):
            raise ValueError(
                "holdout_start_date produced an empty holdout partition"
            )
    else:
        holdout = valid_full.iloc[0:0].copy()
    _copy_label_attrs(train, panel, active_calendar)
    _copy_label_attrs(valid, panel, active_calendar)
    attach_causal_prefix(valid, panel)
    _copy_label_attrs(holdout, panel, active_calendar)
    attach_causal_prefix(holdout, panel)

    holdout_dates = (
        pd.to_datetime(holdout["date"], errors="coerce").dt.normalize()
        if not holdout.empty
        else None
    )
    valid_only_dates = pd.to_datetime(valid["date"], errors="coerce").dt.normalize()
    metadata = {
        **metadata,
        "valid_end": explicit_valid_end.strftime("%Y-%m-%d")
        if explicit_valid_end is not None
        else "",
        "holdout_start": explicit_holdout_start.strftime("%Y-%m-%d")
        if explicit_holdout_start is not None
        else "",
        "valid_end_date_explicit": explicit_valid_end.strftime("%Y-%m-%d")
        if explicit_valid_end is not None
        else "",
        "holdout_start_date_explicit": explicit_holdout_start.strftime("%Y-%m-%d")
        if explicit_holdout_start is not None
        else "",
        "valid_rows": int(len(valid)),
        "valid_dates": int(valid_only_dates.nunique()),
        "holdout_rows": int(len(holdout)),
        "holdout_dates": int(holdout_dates.nunique())
        if holdout_dates is not None
        else 0,
        "holdout_embargo_days": int(holdout_embargo_days),
        "holdout_embargo_valid_end": holdout_embargo_valid_end,
        "holdout_embargo_dropped_valid_dates": int(holdout_embargo_dropped_valid_dates),
    }
    return train, valid, holdout, metadata


def select_sampled_dates(dates: Iterable, sampling: str) -> list[pd.Timestamp]:
    """Reduce a date axis to a coarser rebalance cadence.

    ``sampling`` accepts ``none`` (keep every date), ``monthly`` / ``weekly``
    (the last available trading day of each calendar month / ISO week), or
    ``every_n_days:N`` (every Nth distinct sorted date). Unknown values fall back
    to ``none``.

    Sampling only thins the training/search cross-sections to curb overfitting
    to daily noise; the holdout/evaluation panel is never sampled. Forward-return
    labels are precomputed per row from the full daily series before any
    sampling, so retaining month-end rows preserves the true forward horizon and
    yields near non-overlapping 10-day returns.
    """
    normalized = sorted(
        pd.to_datetime(pd.Series(list(dates)), errors="coerce")
        .dropna()
        .dt.normalize()
        .unique()
    )
    if not normalized:
        return []
    normalized = [pd.Timestamp(value) for value in normalized]
    mode = str(sampling or "none").strip().lower()
    if mode in {"", "none", "daily", "all"}:
        return normalized
    if mode.startswith("every_n_days:"):
        try:
            step = max(1, int(mode.split(":", 1)[1]))
        except ValueError:
            return normalized
        return normalized[::step]
    if mode == "monthly":
        keys = [(ts.year, ts.month) for ts in normalized]
    elif mode == "weekly":
        iso = [ts.isocalendar() for ts in normalized]
        keys = [(item[0], item[1]) for item in iso]
    else:
        return normalized
    # ``normalized`` is ascending, so the last write per bucket is its last day.
    last_by_key: Dict[tuple, pd.Timestamp] = {}
    for key, ts in zip(keys, normalized):
        last_by_key[key] = ts
    return sorted(last_by_key.values())


def downsample_panel_dates(
    panel: pd.DataFrame, sampling: str
) -> tuple[pd.DataFrame, dict]:
    """Filter ``panel`` rows down to the sampled rebalance dates.

    Returns the (possibly unchanged) panel plus telemetry describing the cadence
    and the date/row reduction. A no-op for ``none``/missing ``date`` column.
    """
    mode = str(sampling or "none").strip().lower()
    has_date = "date" in panel.columns
    base_dates = int(panel["date"].nunique()) if has_date else 0
    if not has_date or panel.empty or mode in {"", "none", "daily", "all"}:
        return panel, {
            "sampling": mode or "none",
            "applied": False,
            "dates_before": base_dates,
            "dates_after": base_dates,
            "rows_before": int(len(panel)),
            "rows_after": int(len(panel)),
        }
    dates = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
    keep = set(select_sampled_dates(dates.dropna().unique(), mode))
    filtered = panel[dates.isin(keep)].copy()
    return filtered, {
        "sampling": mode,
        "applied": True,
        "dates_before": base_dates,
        "dates_after": int(filtered["date"].nunique()) if not filtered.empty else 0,
        "rows_before": int(len(panel)),
        "rows_after": int(len(filtered)),
    }


def _normalize_raw_guardrail_frame(
    raw_panel: pd.DataFrame, *, map_daily_aliases: bool = True
) -> pd.DataFrame:
    current_scale = resolve_price_scale(raw_panel)
    if current_scale is not None and current_scale.is_adjusted:
        raise PriceScaleError(
            f"verify_symbolic_pit_scale_invariance requires RAW unadjusted input, got {current_scale.value!r}"
        )
    if raw_panel.empty:
        raise ValueError("raw_panel must not be empty")
    work = raw_panel.copy()
    work.attrs = {}
    if "code" not in work.columns:
        if "stock_code" in work.columns:
            work = work.rename(columns={"stock_code": "code"})
        else:
            raise ValueError("raw_panel must contain 'date' and 'code' (or 'stock_code') columns")
    if "date" not in work.columns:
        raise ValueError("raw_panel must contain 'date' and 'code' (or 'stock_code') columns")
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date", "code"]).copy()
    if work.empty:
        raise ValueError("raw_panel has no valid (date, code) rows")
    work["code"] = work["code"].astype(str)
    if map_daily_aliases:
        for field in (*ADJUSTABLE_PRICE_FIELDS, "volume", "money"):
            daily_col = f"daily_{field}"
            if daily_col in work.columns and field not in work.columns:
                work[field] = work[daily_col]
    return work.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def _to_symbolic_eval_frame(
    frame: pd.DataFrame,
    *,
    intraday_features: pd.DataFrame | None = None,
    strip_columns: Sequence[str] = (),
) -> pd.DataFrame:
    eval_df = frame.copy()
    for field in (*ADJUSTABLE_PRICE_FIELDS, "volume", "money"):
        if field in eval_df.columns:
            eval_df[f"daily_{field}"] = eval_df[field]
    drop_pre = [col for col in strip_columns if col in eval_df.columns]
    if drop_pre:
        eval_df = eval_df.drop(columns=drop_pre)
    if intraday_features is not None and not intraday_features.empty:
        eval_df["date"] = pd.to_datetime(eval_df["date"], errors="coerce").dt.normalize()
        intra = intraday_features.copy()
        intra["date"] = pd.to_datetime(intra["date"], errors="coerce").dt.normalize()
        drop_cols = [col for col in intra.columns if col not in {"date", "code"} and col in eval_df.columns]
        if drop_cols:
            eval_df = eval_df.drop(columns=drop_cols)
        eval_df = eval_df.merge(intra, on=["date", "code"], how="left")
    return eval_df


def _scale_raw_guardrail_frame(
    frame: pd.DataFrame, resolved_scales: Mapping[str, float]
) -> pd.DataFrame:
    scaled = frame.copy()
    scale_vec = scaled["code"].map(resolved_scales).to_numpy(dtype=float)
    for field in ADJUSTABLE_PRICE_FIELDS:
        if field in scaled.columns:
            scaled[field] = scaled[field].astype(float) * scale_vec
    if "volume" in scaled.columns:
        scaled["volume"] = scaled["volume"].astype(float) / scale_vec
    return scaled


def _compare_guardrail_series(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[bool, float, bool]:
    ref_nan = np.isnan(reference)
    cand_nan = np.isnan(candidate)
    nan_mismatch = bool(not np.array_equal(ref_nan, cand_nan))
    both_finite = np.isfinite(reference) & np.isfinite(candidate)
    if nan_mismatch or not np.array_equal(np.isfinite(reference), np.isfinite(candidate)):
        return False, float("inf"), True
    if not both_finite.any():
        return True, 0.0, False
    abs_diff = np.abs(reference[both_finite] - candidate[both_finite])
    max_abs_diff = float(np.max(abs_diff))
    matched = bool(np.allclose(candidate[both_finite], reference[both_finite], rtol=rtol, atol=atol))
    return matched, max_abs_diff, False


def _validate_guardrail_feature_coverage(
    expr: ExpressionNode,
    work: pd.DataFrame,
    raw_5m_panel: pd.DataFrame | None,
    intraday_specs: Mapping[str, FeatureSpec] | None,
) -> dict[str, FeatureSpec]:
    """Fail closed on any referenced feature not freshly transformed/re-aggregated by the guardrail."""
    refs = referenced_features(expr)
    known_daily = {f"daily_{f}" for f in (*ADJUSTABLE_PRICE_FIELDS, "volume", "money")}
    verified: set[str] = set()
    requested_intraday: dict[str, FeatureSpec] = {}
    spec_map = intraday_specs or {}
    for name in sorted(refs):
        if name in known_daily:
            raw_field = name.removeprefix("daily_")
            if raw_field in work.columns or name in work.columns:
                verified.add(name)
        elif name in (*ADJUSTABLE_PRICE_FIELDS, "volume", "money") and name in work.columns:
            verified.add(name)
        elif name.startswith("fd_") and name in work.columns:
            verified.add(name)
        elif (
            raw_5m_panel is not None
            and name in spec_map
            and spec_map[name].source == "price_5m"
        ):
            verified.add(name)
            requested_intraday[name] = spec_map[name]
    unverified = sorted(refs - verified)
    if unverified:
        raise ValueError(
            "Cannot verify symbolic PIT invariance for unverified or unsupported features "
            f"(pre-aggregated derived/intraday columns require raw_5m_panel + intraday_specs): {unverified}"
        )
    return requested_intraday


def _aggregate_and_verify_5m(
    frame_5m: pd.DataFrame, requested_intraday: Mapping[str, FeatureSpec]
) -> pd.DataFrame:
    agg = aggregate_5m_to_daily_features(frame_5m, dict(requested_intraday))
    missing = [name for name in requested_intraday if agg.empty or name not in agg.columns]
    if missing:
        raise ValueError(
            f"5m intraday aggregation did not produce required features: {missing}"
        )
    return agg


def verify_symbolic_pit_scale_invariance(
    expr: ExpressionNode,
    raw_panel: pd.DataFrame,
    *,
    stock_scales: Mapping[str, float] | None = None,
    factor_column: str = "factor",
    pit_enabled: bool = True,
    raw_5m_panel: pd.DataFrame | None = None,
    intraday_specs: Mapping[str, FeatureSpec] | None = None,
    atol: float = 1e-9,
    rtol: float = 1e-9,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Verify I7 scale invariance and per-date true-PIT (BACKWARD_PIT) parity for ``expr``.

    Symbolic batch evaluation scales raw bars with ``adjust_prices_by_factor``
    (``PriceScale.FORWARD_FACTOR``). That batch panel matches per-target-date
    ``apply_pit_adjustment`` (``PriceScale.BACKWARD_PIT``) and resists
    download-date base drift across stocks iff ``expr`` is invariant under
    per-stock positive scaling ``(price * c_i, volume / c_i, money unchanged)``.
    Referenced ``price_5m`` features must be re-aggregated from ``raw_5m_panel``
    and ``intraday_specs``; pre-aggregated derived columns without raw inputs
    are rejected fail-closed.
    """
    from numbers import Real

    work = _normalize_raw_guardrail_frame(raw_panel)
    requested_intraday = _validate_guardrail_feature_coverage(
        expr, work, raw_5m_panel, intraday_specs
    )
    work_5m: pd.DataFrame | None = None
    if requested_intraday:
        assert raw_5m_panel is not None
        work_5m = _normalize_raw_guardrail_frame(raw_5m_panel, map_daily_aliases=False)
        missing_5m_codes = sorted(set(work_5m["code"].unique()) - set(work["code"].unique()))
        if missing_5m_codes:
            raise ValueError(f"raw_5m_panel contains codes absent from raw_panel: {missing_5m_codes}")
        required_5m_cols = {
            col
            for spec in requested_intraday.values()
            for col in (spec.field, *tuple(spec.dependencies))
        }
        if pit_enabled:
            required_5m_cols.add(factor_column)
        missing_5m_cols = sorted(required_5m_cols - set(work_5m.columns))
        if missing_5m_cols:
            raise ValueError(
                f"raw_5m_panel missing required columns/dependencies for intraday features: {missing_5m_cols}"
            )

    codes = sorted(work["code"].unique())
    if stock_scales is None:
        rng = np.random.default_rng(1839)
        resolved_scales = {
            code: float(rng.uniform(0.15, 0.75) if idx % 2 == 0 else rng.uniform(1.5, 6.5))
            for idx, code in enumerate(codes)
        }
    else:
        missing_codes = [code for code in codes if code not in stock_scales]
        if missing_codes:
            raise ValueError(f"stock_scales missing codes: {missing_codes}")
        resolved_scales = {}
        for code in codes:
            scale = stock_scales[code]
            if (
                not isinstance(scale, Real)
                or isinstance(scale, (bool, np.bool_))
                or not np.isfinite(float(scale))
                or float(scale) <= 0
            ):
                raise ValueError(f"stock_scales[{code!r}] must be a finite positive real number, got {scale!r}")
            resolved_scales[code] = float(scale)

    scaled_raw = _scale_raw_guardrail_frame(work, resolved_scales)
    batch_panel = adjust_prices_by_factor(work, factor_column, require_factor=True) if pit_enabled else work.copy()
    scaled_panel = (
        adjust_prices_by_factor(scaled_raw, factor_column, require_factor=True)
        if pit_enabled
        else scaled_raw.copy()
    )

    batch_intraday: pd.DataFrame | None = None
    scaled_intraday: pd.DataFrame | None = None
    if work_5m is not None:
        scaled_5m = _scale_raw_guardrail_frame(work_5m, resolved_scales)
        batch_5m = (
            adjust_prices_by_factor(work_5m, factor_column, require_factor=True)
            if pit_enabled
            else work_5m.copy()
        )
        scaled_5m_adj = (
            adjust_prices_by_factor(scaled_5m, factor_column, require_factor=True)
            if pit_enabled
            else scaled_5m.copy()
        )
        batch_intraday = _aggregate_and_verify_5m(batch_5m, requested_intraday)
        scaled_intraday = _aggregate_and_verify_5m(scaled_5m_adj, requested_intraday)

    strip_cols = tuple(requested_intraday)
    batch_eval = _to_symbolic_eval_frame(
        batch_panel, intraday_features=batch_intraday, strip_columns=strip_cols
    )
    scaled_eval = _to_symbolic_eval_frame(
        scaled_panel, intraday_features=scaled_intraday, strip_columns=strip_cols
    )

    base_out = evaluate_expression(expr, batch_eval).to_numpy(dtype=float)
    scaled_out = evaluate_expression(expr, scaled_eval).to_numpy(dtype=float)
    if not np.isfinite(base_out).any():
        raise ValueError(f"Expression {expr.to_string()!r} produced no finite values on panel")

    # Independent per-target-date T true-PIT reference using apply_pit_adjustment (BACKWARD_PIT).
    true_pit_parts: list[pd.Series] = []
    work_5m_days = work_5m["date"].dt.normalize() if work_5m is not None else None
    for day in sorted(work["date"].dt.normalize().unique()):
        causal_slice = work.loc[work["date"].dt.normalize() <= day].copy()
        causal_slice.attrs = {}
        adjusted_slice = (
            apply_pit_adjustment(causal_slice, factor_column=factor_column)
            if pit_enabled
            else causal_slice
        )
        slice_intraday: pd.DataFrame | None = None
        if work_5m is not None and work_5m_days is not None:
            causal_5m = work_5m.loc[work_5m_days <= day].copy()
            causal_5m.attrs = {}
            adjusted_5m = (
                apply_pit_adjustment(causal_5m, factor_column=factor_column)
                if pit_enabled
                else causal_5m
            )
            if not adjusted_5m.empty:
                slice_intraday = _aggregate_and_verify_5m(adjusted_5m, requested_intraday)
        slice_eval = _to_symbolic_eval_frame(
            adjusted_slice, intraday_features=slice_intraday, strip_columns=strip_cols
        )
        slice_out = evaluate_expression(expr, slice_eval)
        day_mask = pd.to_datetime(slice_eval["date"]).dt.normalize() == day
        day_series = pd.Series(
            slice_out.loc[day_mask].to_numpy(dtype=float),
            index=pd.MultiIndex.from_arrays(
                [pd.to_datetime(slice_eval.loc[day_mask, "date"]).dt.normalize(), slice_eval.loc[day_mask, "code"]],
                names=["date", "code"],
            ),
        )
        true_pit_parts.append(day_series)
    batch_keys = pd.MultiIndex.from_arrays(
        [pd.to_datetime(batch_eval["date"]).dt.normalize(), batch_eval["code"]],
        names=["date", "code"],
    )
    true_pit_out = (
        pd.concat(true_pit_parts).reindex(batch_keys).to_numpy(dtype=float)
        if true_pit_parts
        else np.full(len(batch_eval), np.nan, dtype=float)
    )

    scale_invariant, scale_max_abs_diff, scale_nan_mismatch = _compare_guardrail_series(
        base_out, scaled_out, atol=atol, rtol=rtol
    )
    true_pit_parity, true_pit_max_abs_diff, true_pit_nan_mismatch = _compare_guardrail_series(
        base_out, true_pit_out, atol=atol, rtol=rtol
    )
    passed = bool(scale_invariant and true_pit_parity)
    report: dict[str, Any] = {
        "expression": expr.to_string(),
        "pit_scale": PriceScale.FORWARD_FACTOR.value if pit_enabled else PriceScale.RAW.value,
        "passed": passed,
        "scale_invariant": scale_invariant,
        "scale_max_abs_diff": scale_max_abs_diff,
        "scale_nan_mismatch": scale_nan_mismatch,
        "true_pit_parity": true_pit_parity,
        "true_pit_max_abs_diff": true_pit_max_abs_diff,
        "true_pit_nan_mismatch": true_pit_nan_mismatch,
    }
    if not passed and raise_on_failure:
        raise SymbolicPITDriftError(
            f"Symbolic expression {expr.to_string()!r} is not I7-invariant under bulk FORWARD_FACTOR "
            f"(scale_invariant={scale_invariant}, scale_max_abs_diff={scale_max_abs_diff:.6g}, "
            f"true_pit_parity={true_pit_parity}, true_pit_max_abs_diff={true_pit_max_abs_diff:.6g})"
        )
    return report


def _expr_window_budget(node: ExpressionNode) -> int:
    total = int(float(node.value)) if node.kind == "window" else 0
    return total + sum(_expr_window_budget(child) for child in node.children)


def _synthetic_guardrail_panels(
    expr: ExpressionNode,
    feature_space: FeatureSpace | None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, FeatureSpec] | None]:
    """Build deterministic multi-stock split-jumping RAW panels sized for ``expr``."""
    n_days = min(260, max(10, _expr_window_budget(expr) + 6))
    split_idx = n_days // 2
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    refs = referenced_features(expr)
    fd_cols = sorted(name for name in refs if name.startswith("fd_"))

    daily_rows = []
    for i, day in enumerate(dates):
        f_a = 1.0 if i < split_idx else 2.0
        c_a = (20.0 + 0.7 * i + 0.3 * ((i % 3) - 1)) / f_a
        o_a = c_a * (0.992 + 0.004 * (i % 2))
        h_a = max(o_a, c_a) * 1.015
        l_a = min(o_a, c_a) * 0.985
        v_a = (1000.0 + 25.0 * i + 10.0 * (i % 4)) * f_a
        row_a: dict[str, Any] = {
            "date": day,
            "code": "A",
            "open": o_a,
            "high": h_a,
            "low": l_a,
            "close": c_a,
            "pre_close": c_a * 0.99,
            "avg": (o_a + h_a + l_a + c_a) / 4.0,
            "high_limit": c_a * 1.1,
            "low_limit": c_a * 0.9,
            "volume": v_a,
            "money": c_a * v_a,
            "factor": f_a,
        }
        c_b = 15.0 + 0.4 * ((-1) ** i) + 0.2 * i
        o_b = c_b * (1.005 - 0.003 * (i % 3))
        h_b = max(o_b, c_b) * 1.012
        l_b = min(o_b, c_b) * 0.988
        v_b = 1500.0 + 30.0 * i + 15.0 * (i % 5)
        row_b: dict[str, Any] = {
            "date": day,
            "code": "B",
            "open": o_b,
            "high": h_b,
            "low": l_b,
            "close": c_b,
            "pre_close": c_b * 1.005,
            "avg": (o_b + h_b + l_b + c_b) / 4.0,
            "high_limit": c_b * 1.1,
            "low_limit": c_b * 0.9,
            "volume": v_b,
            "money": c_b * v_b,
            "factor": 1.5,
        }
        for col_idx, fd_col in enumerate(fd_cols):
            row_a[fd_col] = 10.0 + 0.1 * i + col_idx
            row_b[fd_col] = 20.0 - 0.05 * i + col_idx
        daily_rows.extend((row_a, row_b))
    raw_daily = pd.DataFrame(daily_rows)

    raw_5m: pd.DataFrame | None = None
    intraday_specs: dict[str, FeatureSpec] | None = None
    if any(name.startswith("intraday_") for name in refs):
        if feature_space is not None:
            intraday_specs = {
                name: spec
                for name, spec in feature_space.features.items()
                if spec.source == "price_5m" and name in refs
            }
        else:
            all_specs = build_intraday_aggregator_specs(
                ["open", "high", "low", "close", "volume", "money", "factor"],
                SUPPORTED_INTRADAY_AGGREGATORS,
            )
            intraday_specs = {spec.name: spec for spec in all_specs if spec.name in refs}
        bars_5m = []
        for row in daily_rows:
            day_str = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            for hhmm, p_mult, v_mult in (("09:35", 0.985, 0.45), ("14:55", 1.015, 0.55)):
                c = float(row["close"]) * p_mult
                v = float(row["volume"]) * v_mult
                bars_5m.append(
                    {
                        "date": pd.Timestamp(f"{day_str} {hhmm}"),
                        "code": row["code"],
                        "open": c * 0.998,
                        "high": c * 1.004,
                        "low": c * 0.996,
                        "close": c,
                        "volume": v,
                        "money": c * v,
                        "factor": float(row["factor"]),
                    }
                )
        raw_5m = pd.DataFrame(bars_5m)
    return raw_daily, raw_5m, intraday_specs


_DIM_EPS = 1e-12
_SCALE_ONE_FIELDS = frozenset(
    (*ADJUSTABLE_PRICE_FIELDS, *(f"daily_{f}" for f in ADJUSTABLE_PRICE_FIELDS))
)
_INTRADAY_SCALE_FREE_AGGS = frozenset((
    "realized_vol", "high_low_range", "close_open_gap",
    "money_imbalance", "money_concentration",
))
_INTRADAY_LINEAR_AGGS = frozenset((
    "first", "last", "max", "min", "median", "mean", "std", "sum",
    "range", "morning_mean", "afternoon_mean", "last_n_mean",
))
_PRESERVE_MULT_OPS = frozenset((
    "neg", "abs", "delay", "delta", "ts_mean", "ts_median", "ts_sum", "ts_cumsum",
    "ts_std", "ts_mad", "ts_min", "ts_max", "ts_iqr", "ts_slope",
    "decay_linear", "decaylinear", "ema", "wma", "sma",
    "bb_middle", "bb_upper", "bb_lower", "macd", "ts_quantile", "percentile",
))
_SCALE_CANCEL_OPS = frozenset((
    "pct_change", "ts_pctchange", "ts_rank", "ts_zscore", "ts_cv",
    "ts_argmin", "ts_argmax", "highday", "lowday", "rsi", "sign",
))
_ZERO_DIM_ONLY_OPS = frozenset((
    "cs_rank", "cs_zscore", "cs_demean", "cs_scale", "cs_quantile",
    "cs_mean", "cs_std", "cs_skew", "cs_kurt", "cs_max", "cs_min",
    "cs_median", "cs_scale_to", "neutralize_size", "neutralize_styles",
    "clip", "winsorize", "floor", "log", "exp", "ts_skew", "ts_kurt", "ts_autocorr",
))
_CMP_OPS = frozenset(("gt", "ge", "lt", "le", "eq", "ne"))


def _same_dim(a: tuple[str, float] | None, b: tuple[str, float] | None, kind: str = "mult") -> bool:
    return a is not None and b is not None and a[0] == kind and b[0] == kind and abs(a[1] - b[1]) <= _DIM_EPS


def check_symbolic_expression_scale_invariance(
    expr: ExpressionNode,
    feature_space: FeatureSpace | None = None,
) -> dict[str, Any]:
    """Conservatively prove I7 scale invariance via AST dimensional homogeneity.

    Unrecognized features, non-homogeneous operators (e.g., ``clip``/``winsorize``
    /``floor`` or ``cs_*`` on nonzero-dimension inputs), or ambiguous comparisons
    return ``proven=False`` fail-closed.
    """
    default_specs: dict[str, FeatureSpec] | None = None

    def _feature_dim(name: str) -> tuple[str, float] | None:
        nonlocal default_specs
        if name in _SCALE_ONE_FIELDS:
            return ("mult", 1.0)
        if name in {"volume", "daily_volume"}:
            return ("mult", -1.0)
        if name in {"money", "daily_money"} or name.startswith("fd_"):
            return ("mult", 0.0)
        if name.startswith("intraday_"):
            spec = feature_space.features.get(name) if feature_space is not None else None
            if spec is None:
                if default_specs is None:
                    default_specs = {
                        s.name: s
                        for s in build_intraday_aggregator_specs(
                            ["open", "high", "low", "close", "volume", "money"],
                            SUPPORTED_INTRADAY_AGGREGATORS,
                        )
                    }
                spec = default_specs.get(name)
            if spec is None or spec.source != "price_5m":
                return None
            if spec.aggregator in _INTRADAY_SCALE_FREE_AGGS:
                return ("mult", 0.0)
            if spec.aggregator in _INTRADAY_LINEAR_AGGS:
                if spec.field in ADJUSTABLE_PRICE_FIELDS:
                    return ("mult", 1.0)
                if spec.field == "volume":
                    return ("mult", -1.0)
                if spec.field == "money":
                    return ("mult", 0.0)
            return None
        return None

    def _infer(node: ExpressionNode) -> tuple[str, float] | None:
        if node.kind == "constant":
            return ("mult", 0.0)
        if node.kind == "feature":
            return _feature_dim(str(node.value))
        if node.kind != "operator":
            return None
        op = str(node.value)
        ch = node.children
        dims = [_infer(c) if c.kind != "window" else None for c in ch]
        expr_dims = [d for c, d in zip(ch, dims) if c.kind != "window"]
        d0 = dims[0] if dims else None
        d1 = dims[1] if len(dims) > 1 else None
        if op in _PRESERVE_MULT_OPS:
            return d0 if d0 is not None and d0[0] == "mult" else None
        if op in _SCALE_CANCEL_OPS:
            return ("mult", 0.0) if d0 is not None and d0[0] == "mult" else None
        if op == "ts_corr":
            return ("mult", 0.0) if (d0 and d0[0] == "mult" and d1 and d1[0] == "mult") else None
        if op in {"add", "sub", "element_max", "element_min"}:
            return d0 if _same_dim(d0, d1, "mult") else None
        if op == "mul":
            return ("mult", d0[1] + d1[1]) if (d0 and d0[0] == "mult" and d1 and d1[0] == "mult") else None
        if op == "div":
            return ("mult", d0[1] - d1[1]) if (d0 and d0[0] == "mult" and d1 and d1[0] == "mult") else None
        if op == "inv":
            return ("mult", -d0[1]) if d0 and d0[0] == "mult" else None
        if op == "sqrt":
            return ("mult", 0.5 * d0[1]) if d0 and d0[0] == "mult" else None
        if op == "ts_var":
            return ("mult", 2.0 * d0[1]) if d0 and d0[0] == "mult" else None
        if op in {"ts_cov", "ts_covariance"}:
            return ("mult", d0[1] + d1[1]) if (d0 and d0[0] == "mult" and d1 and d1[0] == "mult") else None
        if op in {"ts_beta", "regbeta", "ts_residual", "regresi"}:
            return d0 if (d0 and d0[0] == "mult" and _same_dim(d1, ("mult", 0.0), "mult")) else None
        if op in {"power", "pow"} and len(ch) == 2 and d0 and d0[0] == "mult" and ch[1].kind == "constant":
            return ("mult", d0[1] * float(ch[1].value))
        if op in {"ts_product", "prod"} and len(ch) == 2 and d0 and d0[0] == "mult":
            if abs(d0[1]) <= _DIM_EPS:
                return ("mult", 0.0)
            return ("mult", d0[1] * int(float(ch[1].value))) if ch[1].kind == "window" else None
        if op in _ZERO_DIM_ONLY_OPS:
            return ("mult", 0.0) if expr_dims and all(_same_dim(d, ("mult", 0.0), "mult") for d in expr_dims) else None
        if op in _CMP_OPS:
            return ("mult", 0.0) if _same_dim(d0, d1, "mult") else None
        if op in {"logical_and", "logical_or", "count"}:
            return ("mult", 0.0) if expr_dims and all(_same_dim(d, ("mult", 0.0), "mult") for d in expr_dims) else None
        if op == "where" and len(dims) == 3:
            return d1 if (_same_dim(d0, ("mult", 0.0), "mult") and _same_dim(d1, dims[2], "mult")) else None
        if op == "filter" and len(dims) == 2:
            return d0 if (d0 and d0[0] == "mult" and _same_dim(d1, ("mult", 0.0), "mult")) else None
        if op in {"sum_if", "sumif"} and len(dims) == 3:
            return d0 if (d0 and d0[0] == "mult" and _same_dim(dims[2], ("mult", 0.0), "mult")) else None
        if op == "sequence":
            return ("mult", 0.0)
        return None

    dim = _infer(expr)
    proven = _same_dim(dim, ("mult", 0.0), "mult")
    return {
        "expression": expr.to_string(),
        "proven": proven,
        "scale_dim": [dim[0], dim[1]] if dim is not None else None,
        "reason": (
            "static_proven"
            if proven
            else ("unknown_or_non_invariant_operator" if dim is None else f"non_zero_scale_dim:{dim[0]}:{dim[1]:g}")
        ),
    }


def verify_symbolic_candidate_pit_guardrail(
    expr: ExpressionNode,
    feature_space: FeatureSpace | None = None,
    *,
    context: AnalysisContext | Any = None,
    config: Mapping[str, Any] | None = None,
    panel: pd.DataFrame | None = None,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Enforce the I7 + I5 PIT guardrail at symbolic candidate promotion boundaries.

    Resolves ``pit_adjustment`` independently from ``context`` / ``config``
    (defaulting to ``FORWARD_FACTOR`` when omitted), rejects any conflicting or
    unverified ``PriceScale`` panel tag fail-closed, and requires both static
    AST dimensional proof and dynamic multi-path numerical verification.
    """
    from types import SimpleNamespace

    ctx_raw = getattr(context, "raw_config", None) if context is not None else None
    if context is not None and ctx_raw is not None and not isinstance(ctx_raw, Mapping):
        raise ValueError("context.raw_config must be a mapping")
    ctx_scale = (
        resolve_symbolic_pit_scale(context)
        if isinstance(ctx_raw, Mapping) and ctx_raw.get("pit_adjustment") is not None
        else None
    )
    cfg_scale = (
        resolve_symbolic_pit_scale(SimpleNamespace(raw_config={"pit_adjustment": config["pit_adjustment"]}))
        if isinstance(config, Mapping) and config.get("pit_adjustment") is not None
        else None
    )
    if ctx_scale is not None and cfg_scale is not None and ctx_scale is not cfg_scale:
        raise ValueError(
            f"Conflicting pit_adjustment scale between context ({ctx_scale.value!r}) and config ({cfg_scale.value!r})"
        )
    resolved_config_scale = ctx_scale or cfg_scale or PriceScale.FORWARD_FACTOR

    panel_scale = resolve_price_scale(panel) if panel is not None else None
    if panel_scale is PriceScale.BACKWARD_PIT:
        raise PriceScaleError(
            "Symbolic candidate promotion does not support raw BACKWARD_PIT panel declarations"
        )
    if panel_scale is not None and panel_scale is not resolved_config_scale:
        raise PriceScaleError(
            f"Panel price_scale ({panel_scale.value!r}) conflicts with resolved symbolic pit_adjustment scale ({resolved_config_scale.value!r})"
        )
    if resolved_config_scale is PriceScale.RAW:
        return {
            "expression": expr.to_string(),
            "pit_scale": PriceScale.RAW.value,
            "passed": True,
            "scale_invariant": True,
            "true_pit_parity": True,
            "reason": "pit_disabled_raw",
        }

    static_report = check_symbolic_expression_scale_invariance(expr, feature_space=feature_space)
    raw_daily, raw_5m, intraday_specs = _synthetic_guardrail_panels(expr, feature_space)
    report = verify_symbolic_pit_scale_invariance(
        expr,
        raw_daily,
        stock_scales={"A": 0.37, "B": 4.15},
        pit_enabled=True,
        raw_5m_panel=raw_5m,
        intraday_specs=intraday_specs,
        raise_on_failure=False,
    )
    passed = bool(static_report["proven"] and report["passed"])
    report["static_proof"] = static_report
    report["passed"] = passed
    if not static_report["proven"]:
        report["reason"] = static_report["reason"]
    if not passed and raise_on_failure:
        raise SymbolicPITDriftError(
            f"Symbolic expression {expr.to_string()!r} is not I7-invariant "
            f"(static_proven={static_report['proven']}, reason={static_report['reason']!r}, "
            f"scale_invariant={report['scale_invariant']}, true_pit_parity={report['true_pit_parity']})"
        )
    return report
