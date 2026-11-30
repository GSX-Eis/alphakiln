"""Environment and relative path defaults for data_pipeline loaders."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_EMPTY_BINDINGS = ("", "{}", "null")


def resolve_data_root() -> Path:
    """Resolve base data root from QUANTATION_DATA_ROOT or repo ./data."""
    configured = os.environ.get("QUANTATION_DATA_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser()
    return PROJECT_ROOT / "data"


def resolve_source_path(subpath: str) -> Path:
    """Resolve a dataset source directory or file relative to data root."""
    return resolve_data_root() / subpath


def resolve_input_duckdb_path(
    default_filename: str = "factor_database_rebuild_2016_2025.duckdb",
) -> str:
    """Resolve DuckDB path from QUANT_DATA_BINDINGS, env var, or relative default."""
    raw_bindings = os.environ.get("QUANT_DATA_BINDINGS", "").strip()
    if raw_bindings not in _EMPTY_BINDINGS:
        from utils.data_store import binding_contract

        bound = binding_contract().get("input_db")
        if bound:
            return str(bound)
    env_path = os.environ.get("QUANTATION_INPUT_DUCKDB_PATH", "").strip()
    if env_path:
        return str(Path(env_path).expanduser())
    return str(resolve_data_root() / "duckdb" / default_filename)


def resolve_loader_write_db_path(
    default_filename: str = "factor_database_rebuild_2016_2025.duckdb",
) -> str:
    """Resolve offline/staging loader write path without reading QUANT_DATA_BINDINGS."""
    for env_var in ("QUANTATION_LOADER_DB_PATH", "QUANTATION_INPUT_DUCKDB_PATH"):
        env_path = os.environ.get(env_var, "").strip()
        if env_path:
            return str(Path(env_path).expanduser())
    return str(resolve_data_root() / "duckdb" / default_filename)


def guard_loader_write_target(
    db_path: str | Path,
    *,
    conn: Any = None,
) -> None:
    """Fail closed if a direct loader targets a bound frozen store or versioned store."""
    if os.environ.get("QUANT_INPUT_BATCH_STAGING") == "1":
        return

    raw_bindings = os.environ.get("QUANT_DATA_BINDINGS", "").strip()
    if raw_bindings not in _EMPTY_BINDINGS:
        from utils.data_store import binding_contract

        contract = binding_contract()
        target = Path(db_path).expanduser().resolve()
        bound_paths = {
            Path(contract[key]).expanduser().resolve()
            for key in ("input_db", "output_db")
            if contract.get(key)
        }
        if target in bound_paths:
            raise ValueError(
                "Refusing direct loader write to bound frozen store; use the harness staging publisher"
            )

    if conn is not None and conn.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_catalog = current_database() "
        "AND table_schema = 'meta' AND table_name = 'datasets'"
    ).fetchone()[0]:
        raise ValueError("Versioned stores require the harness staging publisher")


@contextmanager
def guarded_write_session(db_path: str | Path) -> Iterator[Any]:
    """Acquire an exclusive loader write connection after target safety checks."""
    from utils.duckdb_results_writer import acquire_exclusive_write_conn

    guard_loader_write_target(db_path)
    with acquire_exclusive_write_conn(db_path) as session:
        guard_loader_write_target(db_path, conn=session.conn)
        yield session
