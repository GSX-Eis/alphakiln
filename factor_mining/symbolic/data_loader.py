"""Data loading and panel construction for symbolic factor mining."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from utils.data_store import binding_contract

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
from utils.pit import MONEY_NORMALIZATION_VERSION, normalize_price_money
from utils.price_adjustment import adjust_prices_by_factor
from utils.trading_calendar import TradingCalendar, load_trading_calendar

from .config import AnalysisContext
from .expression import evaluate_expression, evaluate_expression_cached
from .feature_space import FeatureSpec, build_feature_space
from .operator_runtime import aggregate_intraday_feature_series


# New derived caches only; retain historical caches under their original identities.
_PIT_CACHE_SEMANTICS = f"{MONEY_NORMALIZATION_VERSION}-causal-pit-v4"
_INTRADAY_5M_QUERY_SEMANTICS = "5m-end-date-half-open-v1"
_LABEL_TARGET_COL_RE = re.compile(r"^label__ret_\d+_(\d+)$")
_RERANK_LABEL_COL_RE = re.compile(r"^rerank_label__ret_(\d+)_(\d+)$")
_CAUSAL_PREFIX_ATTR = "_causal_prefix_panel"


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


def _panel_cache_path(
    config: dict,
    context: AnalysisContext,
    stocks: List[str],
    anchor_factor_names: List[str],
    *,
    drop_missing_labels: bool = False,
    calendar_fingerprint: str = "",
    dynamic_pools: dict[str, list[str]] | None = None,
) -> Path | None:
    cache_dir = context.runtime_config.get("cache_dir")
    if not cache_dir:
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
    payload = {
        "pit_cache_semantics": _PIT_CACHE_SEMANTICS,
        "intraday_5m_query_semantics": _INTRADAY_5M_QUERY_SEMANTICS,
        "calendar_fingerprint": str(calendar_fingerprint or ""),
        "data_bindings": binding_contract(),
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
    return Path(cache_dir) / f"symbolic_panel_{digest}.pkl"


def _anchor_panel_cache_path(
    cache_dir: str | None,
    anchor_db_path: str,
    anchor_factor_names: List[str],
    stocks: List[str],
    start_date: str,
    end_date: str,
) -> Path | None:
    """Cache key for the anchor wide-panel.

    Deliberately excludes the per-run feature/objective/search config that busts
    ``_panel_cache_path`` -- the anchor panel only depends on the anchor set, the
    window and the universe, so this key hits for every run in a batch after the
    first one builds it.
    """
    if not cache_dir:
        return None
    payload = {
        "anchor_db": str(anchor_db_path),
        "data_bindings": binding_contract(),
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
) -> Path | None:
    cache_dir = context.runtime_config.get(
        "intraday_cache_dir"
    ) or context.runtime_config.get("cache_dir")
    if not cache_dir:
        return None
    database = Path(str(context.runtime_config.get("duckdb_path") or "")).expanduser()
    stat = database.stat() if database.is_file() else None
    source_identity = str(context.runtime_config.get("data_snapshot_hash") or "")
    if not source_identity:
        source_identity = json.dumps(
            {
                "path": str(database),
                "size": stat.st_size if stat else 0,
                "mtime_ns": stat.st_mtime_ns if stat else 0,
                "duckdb_path": context.runtime_config.get("duckdb_path"),
            },
            sort_keys=True,
        )
    payload = {
        "pit_cache_semantics": _PIT_CACHE_SEMANTICS,
        "intraday_5m_query_semantics": _INTRADAY_5M_QUERY_SEMANTICS,
        "data_bindings": binding_contract(),
        "source": source_identity,
        "table": "price_data_5m",
        "start_date": context.runtime_config.get("start_date"),
        "end_date": context.runtime_config.get("end_date"),
        "stocks": sorted(str(code) for code in stocks),
        "pit_adjustment": context.raw_config.get("pit_adjustment", {}),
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
    table = context.runtime_config.get("price_table", "price_data_daily")
    if table == "price_data":
        table = "price_data_daily"
    pit = context.raw_config.get("pit_adjustment", {})
    factor_column = str(pit.get("factor_column", "factor"))
    query_fields = list(fields)
    if pit.get("enabled", True) and factor_column not in query_fields:
        query_fields.append(factor_column)
    df = _query_table(context, table, query_fields, stocks)
    if df.empty:
        return df
    if pit.get("enabled", True):
        df = adjust_prices_by_factor(df, factor_column, require_factor=True)
    rename = {field: f"daily_{field}" for field in fields if field in df.columns}
    return df.rename(columns=rename)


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
    if not fields:
        return pd.DataFrame()
    pit = context.raw_config.get("pit_adjustment", {})
    factor_column = str(pit.get("factor_column", "factor"))
    query_fields = list(fields)
    if pit.get("enabled", True) and factor_column not in query_fields:
        query_fields.append(factor_column)
    panel = _query_table(context, "price_data_5m", query_fields, stocks)
    return (
        adjust_prices_by_factor(panel, factor_column, require_factor=True)
        if pit.get("enabled", True)
        else panel
    )


def load_anchor_factor_panel(
    anchor_db_path: str,
    anchor_factor_names: List[str],
    stocks: List[str],
    start_date: str,
    end_date: str,
    *,
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """Load mainline-anchor factor values into a wide ``anchor__*`` panel.

    The pivot is pushed into DuckDB (one ``MAX(CASE WHEN factor_name = ...)``
    column per anchor, grouped by ``(date, stock_code)``) so the wide panel is
    materialised directly -- no tens-of-millions-row tall transfer and no
    single-threaded pandas pivot.  Anchors absent over this window yield no
    column (per-date residualization uses whichever anchors are present,
    matching the marginal gate).

    When ``cache_dir`` is set the result is cached as parquet keyed only by the
    anchor set, window and universe (see :func:`_anchor_panel_cache_path`), so
    every run in a batch after the first reads it back in seconds.  DuckDB
    connection / query failures propagate.
    """
    if not anchor_factor_names:
        return pd.DataFrame()
    cache_path = _anchor_panel_cache_path(
        cache_dir, anchor_db_path, anchor_factor_names, stocks, start_date, end_date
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
    work["trading_date"] = work["date"].dt.normalize()
    grouped = work.groupby(["trading_date", "code"], sort=True)

    selected = [
        spec
        for spec in specs.values()
        if spec.source == "price_5m" and spec.field in work.columns
    ]
    simple = {
        spec.name: pd.NamedAgg(column=spec.field, aggfunc=str(spec.aggregator))
        for spec in selected
        if spec.aggregator
        in {"first", "last", "max", "min", "median", "mean", "std", "sum"}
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
    for name, spec in specs.items():
        path = _intraday_feature_cache_path(context, spec, stocks)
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
        drop_missing_labels=drop_missing_labels,
        calendar_fingerprint=resolved_calendar.fingerprint,
        dynamic_pools=dynamic_pools,
    )
    if cache_path is not None and cache_path.exists():
        cached = pd.read_pickle(cache_path)
        cached_attrs = getattr(cached, "attrs", None)
        cached_cal = (
            cached_attrs.get("trading_calendar")
            if isinstance(cached_attrs, dict)
            else None
        )
        if (
            isinstance(cached, pd.DataFrame)
            and not cached.empty
            and {"in_pool", "label_valid"} <= set(cached.columns)
            and expected_anchor_columns <= set(cached.columns)
            and expected_label_columns <= set(cached.columns)
            and getattr(cached_cal, "fingerprint", None) == resolved_calendar.fingerprint
        ):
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
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_pickle(cache_path)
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
