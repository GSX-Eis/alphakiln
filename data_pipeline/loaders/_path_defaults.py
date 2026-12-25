"""Environment and relative path defaults for data_pipeline loaders."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
import tempfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_EMPTY_BINDINGS = ("", "{}", "null")
DEFAULT_LOADER_MEMORY_LIMIT = "4GB"
_MEMORY_LIMIT_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)$", re.IGNORECASE)


def resolve_loader_memory_limit(
    memory_limit: str | None = None,
    *,
    default: str = DEFAULT_LOADER_MEMORY_LIMIT,
) -> str:
    """Resolve and validate DuckDB memory_limit from CLI arg, env, or default."""
    raw = (
        memory_limit
        if memory_limit is not None
        else os.environ.get("ALPHAKILN_DUCKDB_MEMORY_LIMIT")
        or os.environ.get("QUANT_DATA_STORE_MEMORY_LIMIT")
        or default
    )
    limit = str(raw).strip()
    if not _MEMORY_LIMIT_RE.fullmatch(limit):
        raise ValueError(f"Invalid DuckDB memory_limit: {raw!r}")
    return limit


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
    from utils.duckdb_lock import acquire_exclusive_write_conn

    guard_loader_write_target(db_path)
    with acquire_exclusive_write_conn(db_path) as session:
        guard_loader_write_target(db_path, conn=session.conn)
        yield session


def validate_controlled_output_path(
    out_path: str | Path,
    *,
    suffixes: tuple[str, ...] = (".json",),
    scanned_roots: Sequence[Path] = (),
    protected_paths: Sequence[Path] = (),
    inventory_paths: Sequence[Path] = (),
    allow_tempdir: bool = False,
    allow_dir: bool = False,
    fail_if_exists: bool = False,
) -> Path:
    """Validate controlled output file/dir under ./reports or ./work (plus optional tempdir), blocking symlinks, hardlinks, overwrites, and collisions."""
    raw = Path(out_path).expanduser()
    if raw.is_symlink() or any(p.is_symlink() for p in raw.parents if p not in {Path("/"), Path("/var"), Path("/tmp"), Path("/etc")}):
        raise ValueError(f"Refusing symlink output path: {out_path}")
    if allow_dir:
        if os.path.lexists(raw) and not raw.is_dir():
            raise ValueError(f"Output directory path exists and is not a directory: {out_path}")
    elif raw.suffix.lower() not in suffixes:
        raise ValueError(f"Output path must end with {suffixes}: {out_path}")
    resolved_parent = raw.parent.resolve(strict=False)
    resolved_out = (raw.resolve(strict=False) if allow_dir else resolved_parent / raw.name)
    cwd = Path.cwd().resolve(strict=False)
    if (cwd / "state") in (resolved_out, *resolved_out.parents):
        raise ValueError(f"Output path inside protected state/ is not allowed: {out_path}")
    bases = [cwd / "reports", cwd / "work"] + ([Path(tempfile.gettempdir()).resolve(strict=False)] if allow_tempdir else [])
    check_node = resolved_out if allow_dir else resolved_parent
    if not any(check_node == base or base in check_node.parents for base in bases):
        raise ValueError(f"Output path outside allowed directories (reports/, work/): {out_path}")
    if os.path.lexists(resolved_out):
        if fail_if_exists:
            raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")
        if not allow_dir and os.stat(resolved_out).st_nlink > 1:
            raise ValueError(f"Refusing hardlinked output file (nlink > 1): {out_path}")
    for label, paths in (("protected path", protected_paths), ("scanned root", scanned_roots), ("scanned asset", inventory_paths)):
        for p in paths:
            p_res = Path(p).expanduser().resolve(strict=False)
            same_inode = os.path.lexists(resolved_out) and os.path.lexists(p_res) and os.path.samefile(resolved_out, p_res)
            if resolved_out == p_res or p_res in resolved_out.parents or same_inode:
                raise ValueError(f"Output path not allowed: collides with or inside {label}: {out_path}")
    return resolved_out
