"""Public read-only helpers for dashboard consumers, separate from legacy exports."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import duckdb

from .query import (
    _decode_table_rows as decode_table_rows,
    _frequency_matches as frequency_matches,
    _legacy_factor_id as resolve_legacy_factor_id,
    _open_read_only as open_read_only,
    _query_runs_on_conn as query_runs_on_connection,
)
from .schema import (
    _BASE_TABLES as BAR_EVALUATION_BASE_TABLES,
    _CROSS_SECTION_TABLE_COLUMNS,
    _CS_JSON_COLUMNS,
    _IC_JSON_COLUMNS,
    _IC_TABLE_COLUMNS,
    _PORTFOLIO_JSON_COLUMNS,
    _PORTFOLIO_TABLE,
    _PORTFOLIO_TABLE_COLUMNS,
    _QUANTILE_TABLE_COLUMNS,
    _SPLIT_JSON_COLUMNS,
    _SPLIT_TABLE,
    _SPLIT_TABLE_COLUMNS,
    _catalog_columns,
    _portfolio_select_sql,
)


__all__ = [
    "BAR_EVALUATION_BASE_TABLES",
    "decode_table_rows",
    "fetch_grouped_evaluation_tables",
    "fetch_portfolio_metrics_for_run",
    "frequency_matches",
    "open_read_only",
    "query_runs_on_connection",
    "resolve_legacy_factor_id",
]


def fetch_portfolio_metrics_for_run(
    conn: duckdb.DuckDBPyConnection,
    identity_hash: str,
    *,
    table_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Read-only per-run fetch of `bar_evaluation_portfolio_metrics` rows."""
    existing = table_names if table_names is not None else {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    if _PORTFOLIO_TABLE not in existing or not identity_hash:
        return []
    p_select = _portfolio_select_sql(_catalog_columns(conn).get(_PORTFOLIO_TABLE, {}))
    rows = conn.execute(
        f"SELECT {p_select} FROM {_PORTFOLIO_TABLE} "
        "WHERE identity_hash = ? ORDER BY row_index",
        [identity_hash],
    ).fetchall()
    return decode_table_rows(_PORTFOLIO_TABLE_COLUMNS, rows, json_cols=_PORTFOLIO_JSON_COLUMNS)


def fetch_grouped_evaluation_tables(
    conn: duckdb.DuckDBPyConnection,
    identity_hashes: Sequence[str],
    *,
    table_names: set[str] | None = None,
    include_portfolio_metrics: bool = True,
) -> dict[str, Any]:
    """Read-only fetch of child `bar_evaluation_*` rows grouped by `identity_hash`."""
    hashes = list(identity_hashes)
    existing = table_names if table_names is not None else {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    has_split_table = _SPLIT_TABLE in existing
    has_portfolio_table = _PORTFOLIO_TABLE in existing
    if not hashes:
        return {
            "has_split_table": has_split_table,
            "has_portfolio_table": has_portfolio_table,
            "portfolio_metrics_loaded": include_portfolio_metrics,
            "splits": {},
            "portfolio_metrics": {},
            "ic": {},
            "quantiles": {},
            "cross_sections": {},
        }

    def _grouped(table: str, cols: tuple[str, ...], *, select_sql: str | None = None, **decode_kw: Any) -> dict[str, list[dict[str, Any]]]:
        rows = conn.execute(
            f"SELECT {select_sql or ', '.join(cols)} FROM {table} WHERE identity_hash IN (SELECT unnest(?)) ORDER BY identity_hash, row_index",
            [hashes],
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in decode_table_rows(cols, rows, **decode_kw):
            grouped.setdefault(item["identity_hash"], []).append(item)
        return grouped

    p_select = (
        _portfolio_select_sql(_catalog_columns(conn).get(_PORTFOLIO_TABLE, {}))
        if include_portfolio_metrics and has_portfolio_table
        else None
    )
    return {
        "has_split_table": has_split_table,
        "has_portfolio_table": has_portfolio_table,
        "portfolio_metrics_loaded": include_portfolio_metrics,
        "splits": _grouped(_SPLIT_TABLE, _SPLIT_TABLE_COLUMNS, json_cols=_SPLIT_JSON_COLUMNS) if has_split_table else {},
        "portfolio_metrics": (
            _grouped(_PORTFOLIO_TABLE, _PORTFOLIO_TABLE_COLUMNS, select_sql=p_select, json_cols=_PORTFOLIO_JSON_COLUMNS)
            if include_portfolio_metrics and has_portfolio_table else {}
        ),
        "ic": _grouped("bar_evaluation_ic", _IC_TABLE_COLUMNS, json_cols=_IC_JSON_COLUMNS),
        "quantiles": _grouped("bar_evaluation_quantiles", _QUANTILE_TABLE_COLUMNS),
        "cross_sections": _grouped(
            "bar_evaluation_cross_sections",
            _CROSS_SECTION_TABLE_COLUMNS,
            json_cols=_CS_JSON_COLUMNS,
            ts_cols=frozenset({"signal_timestamp"}),
        ),
    }
