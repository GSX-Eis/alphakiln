"""Exclusive, atomic and idempotent DuckDB evaluation ingest."""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import duckdb

from utils.duckdb_lock import acquire_exclusive_write_conn

from .normalization import _canonical_compare_token, _check_data_identity, _format_utc_iso
from .schema import (
    _CROSS_SECTION_TABLE_COLUMNS,
    _CS_BOOL_COLUMNS,
    _CS_FLOAT_COLUMNS,
    _CS_INT_COLUMNS,
    _CS_JSON_COLUMNS,
    _IC_BOOL_COLUMNS,
    _IC_FLOAT_COLUMNS,
    _IC_INT_COLUMNS,
    _IC_JSON_COLUMNS,
    _IC_TABLE_COLUMNS,
    _PORTFOLIO_BOOL_COLUMNS,
    _PORTFOLIO_COLUMN_TYPES,
    _PORTFOLIO_COMPAT_OPTIONAL_COLUMNS,
    _PORTFOLIO_FLOAT_COLUMNS,
    _PORTFOLIO_INT_COLUMNS,
    _PORTFOLIO_JSON_COLUMNS,
    _PORTFOLIO_TABLE,
    _PORTFOLIO_TABLE_COLUMNS,
    _QUANTILE_BOOL_COLUMNS,
    _QUANTILE_FLOAT_COLUMNS,
    _QUANTILE_INT_COLUMNS,
    _QUANTILE_TABLE_COLUMNS,
    _RUN_ALL_COLUMNS,
    _RUN_ARTIFACT_HASH_COLUMNS,
    _RUN_BOOL_COLUMNS,
    _RUN_JSON_COLUMNS,
    _RUN_OPTIONAL_COLUMN_TYPES,
    _RUN_SEMANTIC_COLUMNS,
    _RUN_SLOT_COLUMN_TYPES,
    _SPLIT_BOOL_COLUMNS,
    _SPLIT_FLOAT_COLUMNS,
    _SPLIT_INT_COLUMNS,
    _SPLIT_JSON_COLUMNS,
    _SPLIT_TABLE,
    _SPLIT_TABLE_COLUMNS,
    VALID_NEUTRALIZATION_MODES,
    BarEvaluationConflictError,
    BarEvaluationIngestReceipt,
    BarEvaluationIntegrityError,
    BarEvaluationPreconditionError,
    _catalog_columns,
    _column_kind,
    _create_portfolio_table,
    _create_split_table,
    _create_tables,
    _require_write_schema,
)
from .validation import (
    _published_artifact_sha256,
    _resolve_artifact_paths,
    _validate_and_prepare_payload,
    _validate_db_target_path,
)


def _compare_table_rows(
    identity_hash: str,
    table_name: str,
    columns: tuple[str, ...],
    existing_rows: list[tuple[Any, ...]],
    incoming_rows: list[tuple[Any, ...]],
    *,
    int_cols: frozenset[str],
    float_cols: frozenset[str],
    bool_cols: frozenset[str],
    json_cols: frozenset[str],
    legacy_null_compatible_cols: frozenset[str] = frozenset(),
) -> None:
    if len(existing_rows) != len(incoming_rows):
        raise BarEvaluationConflictError(
            identity_hash,
            f"Conflict for identity_hash={identity_hash} in {table_name}: "
            f"existing {len(existing_rows)} rows != incoming {len(incoming_rows)} rows",
        )
    kinds = [_column_kind(col, int_cols, float_cols, bool_cols, json_cols) for col in columns]
    for row_idx, (old_row, new_row) in enumerate(zip(existing_rows, incoming_rows)):
        for col_idx, (col, kind) in enumerate(zip(columns, kinds)):
            if col in legacy_null_compatible_cols and old_row[col_idx] is None and new_row[col_idx] is not None:
                continue
            if _canonical_compare_token(old_row[col_idx], kind=kind) != _canonical_compare_token(new_row[col_idx], kind=kind):
                raise BarEvaluationConflictError(
                    identity_hash,
                    f"Conflict for identity_hash={identity_hash} in {table_name} "
                    f"row={row_idx} column={col}: existing={old_row[col_idx]!r} != incoming={new_row[col_idx]!r}",
                )


def _verify_existing_run_matches(
    conn: duckdb.DuckDBPyConnection,
    run_record: dict[str, Any],
    ic_tuples: list[tuple[Any, ...]],
    q_tuples: list[tuple[Any, ...]],
    cs_tuples: list[tuple[Any, ...]],
    split_tuples: list[tuple[Any, ...]],
    portfolio_tuples: list[tuple[Any, ...]],
    *,
    portfolio_columns: tuple[str, ...] = _PORTFOLIO_TABLE_COLUMNS,
) -> None:
    identity_hash = run_record["identity_hash"]
    run_cols_sql = ", ".join(_RUN_SEMANTIC_COLUMNS)
    existing_run = conn.execute(
        f"SELECT {run_cols_sql} FROM bar_evaluation_runs WHERE identity_hash=?",
        [identity_hash],
    ).fetchone()
    assert existing_run is not None

    for idx, col in enumerate(_RUN_SEMANTIC_COLUMNS):
        kind = _column_kind(col, frozenset(), frozenset(), _RUN_BOOL_COLUMNS, _RUN_JSON_COLUMNS)
        if _canonical_compare_token(existing_run[idx], kind=kind) != _canonical_compare_token(run_record[col], kind=kind):
            raise BarEvaluationConflictError(
                identity_hash,
                f"Conflict for identity_hash={identity_hash} in bar_evaluation_runs "
                f"column={col}: existing={existing_run[idx]!r} != incoming={run_record[col]!r}",
            )

    existing_ic = conn.execute(
        f"SELECT {', '.join(_IC_TABLE_COLUMNS)} FROM bar_evaluation_ic "
        "WHERE identity_hash=? ORDER BY row_index",
        [identity_hash],
    ).fetchall()
    _compare_table_rows(
        identity_hash,
        "bar_evaluation_ic",
        _IC_TABLE_COLUMNS,
        existing_ic,
        ic_tuples,
        int_cols=_IC_INT_COLUMNS,
        float_cols=_IC_FLOAT_COLUMNS,
        bool_cols=_IC_BOOL_COLUMNS,
        json_cols=_IC_JSON_COLUMNS,
    )

    existing_q = conn.execute(
        f"SELECT {', '.join(_QUANTILE_TABLE_COLUMNS)} FROM bar_evaluation_quantiles "
        "WHERE identity_hash=? ORDER BY row_index",
        [identity_hash],
    ).fetchall()
    _compare_table_rows(
        identity_hash,
        "bar_evaluation_quantiles",
        _QUANTILE_TABLE_COLUMNS,
        existing_q,
        q_tuples,
        int_cols=_QUANTILE_INT_COLUMNS,
        float_cols=_QUANTILE_FLOAT_COLUMNS,
        bool_cols=_QUANTILE_BOOL_COLUMNS,
        json_cols=frozenset(),
    )

    existing_cs = conn.execute(
        f"SELECT {', '.join(_CROSS_SECTION_TABLE_COLUMNS)} FROM bar_evaluation_cross_sections "
        "WHERE identity_hash=? ORDER BY row_index",
        [identity_hash],
    ).fetchall()
    _compare_table_rows(
        identity_hash,
        "bar_evaluation_cross_sections",
        _CROSS_SECTION_TABLE_COLUMNS,
        existing_cs,
        cs_tuples,
        int_cols=_CS_INT_COLUMNS,
        float_cols=_CS_FLOAT_COLUMNS,
        bool_cols=_CS_BOOL_COLUMNS,
        json_cols=_CS_JSON_COLUMNS,
    )
    existing_splits = conn.execute(
        f"SELECT {', '.join(_SPLIT_TABLE_COLUMNS)} FROM {_SPLIT_TABLE} "
        "WHERE identity_hash=? ORDER BY row_index",
        [identity_hash],
    ).fetchall()
    _compare_table_rows(
        identity_hash, _SPLIT_TABLE, _SPLIT_TABLE_COLUMNS, existing_splits, split_tuples,
        int_cols=_SPLIT_INT_COLUMNS, float_cols=_SPLIT_FLOAT_COLUMNS,
        bool_cols=_SPLIT_BOOL_COLUMNS, json_cols=_SPLIT_JSON_COLUMNS,
    )
    hash_cols_sql = ", ".join(_RUN_ARTIFACT_HASH_COLUMNS)
    existing_hashes = conn.execute(
        f"SELECT {hash_cols_sql} FROM bar_evaluation_runs WHERE identity_hash=?",
        [identity_hash],
    ).fetchone()
    assert existing_hashes is not None
    artifact_hashes_match = all(
        _canonical_compare_token(existing_hashes[idx], kind="str")
        == _canonical_compare_token(run_record[col], kind="str")
        for idx, col in enumerate(_RUN_ARTIFACT_HASH_COLUMNS)
    )

    col_indices = tuple(_PORTFOLIO_TABLE_COLUMNS.index(col) for col in portfolio_columns)
    projected_portfolio = (
        portfolio_tuples
        if portfolio_columns == _PORTFOLIO_TABLE_COLUMNS
        else [tuple(row[idx] for idx in col_indices) for row in portfolio_tuples]
    )
    existing_portfolio = conn.execute(
        f"SELECT {', '.join(portfolio_columns)} FROM {_PORTFOLIO_TABLE} "
        "WHERE identity_hash=? ORDER BY row_index",
        [identity_hash],
    ).fetchall()
    _compare_table_rows(
        identity_hash, _PORTFOLIO_TABLE, portfolio_columns, existing_portfolio, projected_portfolio,
        int_cols=_PORTFOLIO_INT_COLUMNS, float_cols=_PORTFOLIO_FLOAT_COLUMNS,
        bool_cols=_PORTFOLIO_BOOL_COLUMNS, json_cols=_PORTFOLIO_JSON_COLUMNS,
        legacy_null_compatible_cols=_PORTFOLIO_COMPAT_OPTIONAL_COLUMNS if artifact_hashes_match else frozenset(),
    )

    for idx, col in enumerate(_RUN_ARTIFACT_HASH_COLUMNS):
        if _canonical_compare_token(existing_hashes[idx], kind="str") != _canonical_compare_token(run_record[col], kind="str"):
            raise BarEvaluationConflictError(
                identity_hash,
                f"Conflict for identity_hash={identity_hash} in bar_evaluation_runs "
                f"column={col}: existing={existing_hashes[idx]!r} != incoming={run_record[col]!r}",
            )


def _insert_run_row(conn: duckdb.DuckDBPyConnection, run_record: dict[str, Any], *, include_neutralization: bool = True) -> None:
    cols = _RUN_ALL_COLUMNS if include_neutralization else tuple(c for c in _RUN_ALL_COLUMNS if c != "neutralization_mode")
    placeholders = ", ".join("?" for _ in cols)
    conn.execute(
        f"INSERT INTO bar_evaluation_runs ({', '.join(cols)}) VALUES ({placeholders})",
        [run_record[col] for col in cols],
    )


def _insert_ic_rows(conn: duckdb.DuckDBPyConnection, rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    placeholders = ", ".join("?" for _ in _IC_TABLE_COLUMNS)
    conn.executemany(
        f"INSERT INTO bar_evaluation_ic ({', '.join(_IC_TABLE_COLUMNS)}) VALUES ({placeholders})",
        rows,
    )


def _insert_quantile_rows(conn: duckdb.DuckDBPyConnection, rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    placeholders = ", ".join("?" for _ in _QUANTILE_TABLE_COLUMNS)
    conn.executemany(
        f"INSERT INTO bar_evaluation_quantiles ({', '.join(_QUANTILE_TABLE_COLUMNS)}) VALUES ({placeholders})",
        rows,
    )


def _insert_cross_section_rows(conn: duckdb.DuckDBPyConnection, rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    placeholders = ", ".join("?" for _ in _CROSS_SECTION_TABLE_COLUMNS)
    conn.executemany(
        f"INSERT INTO bar_evaluation_cross_sections ({', '.join(_CROSS_SECTION_TABLE_COLUMNS)}) VALUES ({placeholders})",
        rows,
    )


def _insert_split_rows(conn: duckdb.DuckDBPyConnection, rows: list[tuple[Any, ...]]) -> None:
    if rows:
        placeholders = ", ".join("?" for _ in _SPLIT_TABLE_COLUMNS)
        conn.executemany(
            f"INSERT INTO {_SPLIT_TABLE} ({', '.join(_SPLIT_TABLE_COLUMNS)}) VALUES ({placeholders})",
            rows,
        )


def _insert_portfolio_rows(
    conn: duckdb.DuckDBPyConnection,
    rows: list[tuple[Any, ...]],
    *,
    columns: tuple[str, ...] = _PORTFOLIO_TABLE_COLUMNS,
) -> None:
    if rows:
        col_indices = tuple(_PORTFOLIO_TABLE_COLUMNS.index(col) for col in columns)
        projected = rows if columns == _PORTFOLIO_TABLE_COLUMNS else [tuple(r[i] for i in col_indices) for r in rows]
        placeholders = ", ".join("?" for _ in columns)
        conn.executemany(
            f"INSERT INTO {_PORTFOLIO_TABLE} ({', '.join(columns)}) VALUES ({placeholders})",
            projected,
        )


@contextmanager
def _write_transaction(
    db_path: Path, retry_interval_sec: float = 0.2,
    *,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
) -> Iterator[duckdb.DuckDBPyConnection]:
    lock_kwargs: dict[str, Any] = {"retry_interval_sec": retry_interval_sec}
    if mount_root is not None:
        lock_kwargs["mount_root"] = mount_root
    if expected_mount_id is not None:
        lock_kwargs["expected_mount_id"] = expected_mount_id
    if protected:
        lock_kwargs["protected"] = protected
    with acquire_exclusive_write_conn(db_path, **lock_kwargs) as session:
        conn = session.conn
        active = conn.execute("SELECT current_database()").fetchone()[0]
        if not any(name == active and filename and Path(filename).resolve() == db_path
                   for _, name, filename in conn.execute("PRAGMA database_list").fetchall()):
            raise BarEvaluationPreconditionError(
                f"results_db connection must use the requested persistent DuckDB file: {db_path}")
        if os.name != "nt":
            # Re-check under the write lock. Callers already validate before entering,
            # but keep the header/SQLite checks here for POSIX. On Windows DuckDB holds
            # the database file with an exclusive share mode, so probing the same path
            # after connecting fails with PermissionError.
            _validate_db_target_path(db_path)
        conn.execute("BEGIN TRANSACTION")
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise


def migrate_bar_evaluation_db(db_path: str | Path) -> None:
    """Explicitly upgrade an existing store while preserving its historical rows."""
    resolved_db = _validate_db_target_path(db_path)
    if not resolved_db.is_file():
        raise BarEvaluationPreconditionError(f"results_db does not exist: {resolved_db}")
    with _write_transaction(resolved_db) as conn:
        catalog = _catalog_columns(conn)
        _require_write_schema(conn, catalog, legacy_only=True)
        for column, kind in _RUN_OPTIONAL_COLUMN_TYPES.items():
            conn.execute(f"ALTER TABLE bar_evaluation_runs ADD COLUMN IF NOT EXISTS {column} {kind}")
        for column in _RUN_SLOT_COLUMN_TYPES.keys() - catalog["bar_evaluation_runs"].keys():
            # A pre-migration package could already have carried the value in its provenance JSON.
            field = f"$.{column}"
            rows = conn.execute("""
                SELECT identity_hash, json_extract_string(try_cast(data_identity AS JSON), ?)
                FROM bar_evaluation_runs WHERE json_type(try_cast(data_identity AS JSON), ?) = 'VARCHAR'
            """, [field, field]).fetchall()
            for identity_hash, value in rows:
                try:
                    _check_data_identity({column: value})
                except BarEvaluationIntegrityError:
                    continue
                conn.execute(f"UPDATE bar_evaluation_runs SET {column} = ? WHERE identity_hash = ?",
                             [value, identity_hash])
        if "neutralization_mode" not in catalog["bar_evaluation_runs"]:
            rows = conn.execute("""
                SELECT identity_hash, json_extract_string(try_cast(data_identity AS JSON), '$.neutralization.mode')
                FROM bar_evaluation_runs
            """).fetchall()
            for identity_hash, value in rows:
                mode = value if value in VALID_NEUTRALIZATION_MODES else "raw"
                conn.execute("UPDATE bar_evaluation_runs SET neutralization_mode = ? WHERE identity_hash = ?",
                             [mode, identity_hash])
        _create_split_table(conn)
        _create_portfolio_table(conn)
        for column in _PORTFOLIO_COMPAT_OPTIONAL_COLUMNS:
            conn.execute(
                f"ALTER TABLE {_PORTFOLIO_TABLE} ADD COLUMN IF NOT EXISTS {column} {_PORTFOLIO_COLUMN_TYPES[column]}"
            )
        _require_write_schema(conn, _catalog_columns(conn))


def ingest_evaluation(
    db_path: str | Path,
    evaluation_dir: str | Path | None = None,
    *,
    artifacts: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    expected_hashes: Mapping[str, str] | None = None,
    run_id: str | None = None,
    retry_interval_sec: float = 0.2,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
) -> BarEvaluationIngestReceipt:
    """Verify published evaluation artifacts and atomically ingest into DuckDB.

    Idempotent on identical `identity_hash` content (`status='noop'`).
    All four Harness SHA256 digests are required via artifacts or expected_hashes.
    Raises `BarEvaluationConflictError` (a `ValueError` subclass) on conflicting
    content for an existing `identity_hash` without modifying any table.
    """
    resolved_db = _validate_db_target_path(db_path)
    paths, hashes = _resolve_artifact_paths(evaluation_dir, artifacts, expected_hashes)
    run_record, ic_tuples, q_tuples, cs_tuples, split_tuples, portfolio_tuples = _validate_and_prepare_payload(
        paths, hashes, run_id
    )

    identity_hash = run_record["identity_hash"]
    tx_kwargs: dict[str, Any] = {}
    if mount_root is not None:
        tx_kwargs["mount_root"] = mount_root
    if expected_mount_id is not None:
        tx_kwargs["expected_mount_id"] = expected_mount_id
    if protected:
        tx_kwargs["protected"] = protected
    with _write_transaction(resolved_db, retry_interval_sec, **tx_kwargs) as conn:
        # Reject a concurrent retry replacing files while we parsed them or waited for the lock.
        for key, path in paths.items():
            if not path.is_file() or _published_artifact_sha256(path) != hashes[key]:
                raise BarEvaluationIntegrityError(f"Published artifact changed during ingestion: {path}")
        catalog = _catalog_columns(conn)
        if not catalog:
            _create_tables(conn)
            catalog = _catalog_columns(conn)
        _require_write_schema(conn, catalog, require_portfolio=False)
        if _PORTFOLIO_TABLE not in catalog:
            _create_portfolio_table(conn)
            catalog = _catalog_columns(conn)
        _require_write_schema(conn, catalog)
        has_neu_col = "neutralization_mode" in catalog["bar_evaluation_runs"]
        if not has_neu_col and run_record["neutralization_mode"] != "raw":
            raise BarEvaluationPreconditionError(
                "bar_evaluation_runs missing neutralization_mode column; "
                "upgrade explicitly with migrate_bar_evaluation_db(db_path)"
            )
        existing = conn.execute(
            "SELECT ingested_at_utc FROM bar_evaluation_runs WHERE identity_hash=?",
            [identity_hash],
        ).fetchone()
        pm_cols_present = catalog[_PORTFOLIO_TABLE]
        missing_pm_opt = [col for col in _PORTFOLIO_COMPAT_OPTIONAL_COLUMNS if col not in pm_cols_present]
        if existing is None and missing_pm_opt:
            needs_opt = any(
                row[_PORTFOLIO_TABLE_COLUMNS.index(col)] is not None
                for col in missing_pm_opt
                for row in portfolio_tuples
            )
            if needs_opt:
                for col in missing_pm_opt:
                    conn.execute(
                        f"ALTER TABLE {_PORTFOLIO_TABLE} ADD COLUMN IF NOT EXISTS {col} {_PORTFOLIO_COLUMN_TYPES[col]}"
                    )
                catalog = _catalog_columns(conn)
                pm_cols_present = catalog[_PORTFOLIO_TABLE]
        active_pm_cols = tuple(col for col in _PORTFOLIO_TABLE_COLUMNS if col in pm_cols_present)
        if existing is not None:
            _verify_existing_run_matches(
                conn, run_record, ic_tuples, q_tuples, cs_tuples, split_tuples, portfolio_tuples,
                portfolio_columns=active_pm_cols,
            )
            status, ingested_at = "noop", existing[0]
        else:
            _insert_run_row(conn, run_record, include_neutralization=has_neu_col)
            _insert_ic_rows(conn, ic_tuples)
            _insert_quantile_rows(conn, q_tuples)
            _insert_cross_section_rows(conn, cs_tuples)
            _insert_split_rows(conn, split_tuples)
            _insert_portfolio_rows(conn, portfolio_tuples, columns=active_pm_cols)
            status, ingested_at = "inserted", run_record["ingested_at_utc"]

    return BarEvaluationIngestReceipt(
        db_path=resolved_db,
        identity_hash=identity_hash,
        status=status,
        analysis_mode=run_record["analysis_mode"],
        ic_rows=len(ic_tuples),
        quantile_rows=len(q_tuples),
        cross_section_rows=len(cs_tuples),
        ingested_at_utc=_format_utc_iso(ingested_at) or "",
        split_rows=len(split_tuples),
        portfolio_rows=len(portfolio_tuples),
    )
