"""Import generations for disposable caches, independent of research versions.

Writers advance the generation in the data transaction. Readers never create
metadata, commit a borrowed connection, or move a frozen input binding.
"""
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any
import hashlib
import json
import os
import pickle
import uuid

from utils import file_lock


if TYPE_CHECKING:
    import pandas as pd


def frame_digest(frame: "pd.DataFrame") -> str:
    """Hash the snapshot bytes without building a second copy of the frame."""
    digest = hashlib.sha256()

    class _HashWriter:
        def write(self, data: bytes) -> int:
            digest.update(data)
            return len(data)

    try:
        pickle.dump(frame, _HashWriter(), protocol=4)
    except pickle.PicklingError as exc:
        raise TypeError(f"Frame cannot be serialized for digest: {exc}") from exc
    return digest.hexdigest()


@dataclass(frozen=True)
class FactorFrameDigest:
    """A DataFrame dependency captured before the factor can mutate its inputs."""

    sha256: str


def normalize_factor_inputs(inputs: dict[str, Any]) -> dict[str, list[Any]]:
    """Serialize declared parameters and DataFrame dependencies into panel metadata."""
    import pandas as pd

    if not isinstance(inputs, dict) or any(not isinstance(key, str) for key in inputs):
        raise TypeError("_get_cache_inputs must return a dictionary with string keys")
    declared = {}
    for key, value in inputs.items():
        if isinstance(value, pd.DataFrame):
            declared[key] = ["dataframe", frame_digest(value)]
        else:
            normalized = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
            if normalized != value:
                raise TypeError(f"Cache input {key} must use JSON values without coercion")
            declared[key] = ["json", normalized]
    return declared


def capture_factor_inputs(factor) -> dict[str, list[Any]] | None:
    # An inherited hook might omit parameters added by the concrete factor.
    if "_get_cache_inputs" not in vars(type(factor)):
        return None
    inputs = factor._get_cache_inputs()
    if inputs is None:
        return None
    try:
        return normalize_factor_inputs(inputs)
    except (TypeError, ValueError, OSError, pickle.PicklingError) as exc:
        factor.logger.warning("Cannot capture factor inputs: %s", exc)
        return None


def factor_input_fingerprint(factor, frame: "pd.DataFrame") -> dict[str, Any]:
    return {"factor_input_sha256": frame_digest(frame), "declared_params": capture_factor_inputs(factor)}


def carry_factor_inputs(values: "pd.DataFrame", declared: dict | None) -> "pd.DataFrame":
    values.attrs["factor_input_fingerprint"] = {"declared_params": declared}
    return values


def window_factor_input_fingerprint(windows: list["pd.DataFrame"]) -> dict:
    declared = [window.attrs.get("factor_input_fingerprint", {}).get("declared_params") for window in windows]
    if not declared:
        return {}
    if all(snapshot == declared[0] for snapshot in declared):
        return {"declared_params": declared[0]}
    return {"declared_params_by_window": declared}


def advance_revision(conn):
    """Call inside the writer's transaction, immediately before COMMIT."""
    conn.execute('CREATE SCHEMA IF NOT EXISTS meta')
    conn.execute('CREATE TABLE IF NOT EXISTS meta.cache_revision '
                 '(singleton BOOLEAN PRIMARY KEY CHECK(singleton), generation VARCHAR NOT NULL)')
    generation = uuid.uuid4().hex
    conn.execute('INSERT OR REPLACE INTO meta.cache_revision VALUES (TRUE, ?)', [generation])
    return generation


def connection_revision(conn):
    """Read generations from all attached catalogs, including bound inputs."""
    from utils.data_store import quote
    catalogs = conn.execute('PRAGMA database_list').fetchall()
    registered = {r[0] for r in conn.execute(
        "SELECT database_name FROM duckdb_tables() "
        "WHERE schema_name='meta' AND table_name='cache_revision'").fetchall()}
    result = []
    for _, name, path in catalogs:
        generation = None
        if name in registered:
            rows = conn.execute(f'SELECT generation FROM {quote(name)}.meta.cache_revision').fetchall()
            if len(rows) != 1 or not isinstance(rows[0][0], str) or not rows[0][0]:
                raise RuntimeError(f'Invalid cache revision in {name}')
            generation = rows[0][0]
        result.append((name, path, generation))
    return tuple(result)


def database_revision(path):
    """Read a file's committed generation without writing or applying bindings."""
    from utils.data_store import check_side_channel_db_guard, open_readonly_duckdb

    check_side_channel_db_guard()
    with open_readonly_duckdb(path) as conn:
        return [list(row) for row in connection_revision(conn)]


def _split_sql_identifier(table_name: str) -> list[str]:
    """Split a possibly double-quoted DuckDB table identifier without breaking dotted names."""
    parts: list[str] = []
    text = str(table_name).strip()
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            raise ValueError(f"Invalid table identifier: {table_name!r}")
        if text[i] == '"':
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                if text[i] == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        buf.append('"')
                        i += 2
                    else:
                        i += 1
                        closed = True
                        break
                else:
                    buf.append(text[i])
                    i += 1
            if not closed:
                raise ValueError(f"Invalid table identifier: {table_name!r}")
            part = "".join(buf)
            while i < n and text[i].isspace():
                i += 1
            if i < n:
                if text[i] != "." or i + 1 >= n:
                    raise ValueError(f"Invalid table identifier: {table_name!r}")
                i += 1
        else:
            start = i
            while i < n and text[i] != ".":
                if text[i] == '"':
                    raise ValueError(f"Invalid table identifier: {table_name!r}")
                i += 1
            part = text[start:i].strip()
            if i < n:
                if i + 1 >= n:
                    raise ValueError(f"Invalid table identifier: {table_name!r}")
                i += 1
        if not part:
            raise ValueError(f"Invalid table identifier: {table_name!r}")
        parts.append(part)
    return parts


def _resolve_table_identity(table_name: str | tuple[str, str, str], default_db: str, default_schema: str) -> tuple[str, str, str]:
    if isinstance(table_name, tuple):
        if len(table_name) != 3 or any(not isinstance(p, str) or not p for p in table_name):
            raise ValueError(f"Invalid table identifier: {table_name!r}")
        return table_name
    parts = _split_sql_identifier(table_name)
    if len(parts) == 1: return (default_db, default_schema, parts[0])
    if len(parts) == 2: return (default_db, parts[0], parts[1])
    if len(parts) == 3: return (parts[0], parts[1], parts[2])
    raise ValueError(f"Invalid table identifier: {table_name!r}")


def _table_exists_fq(conn: Any, cat: str, sch: str, tbl: str) -> bool:
    row = conn.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE lower(table_catalog) = lower(?) AND lower(table_schema) = lower(?) AND lower(table_name) = lower(?)",
        [cat, sch, tbl],
    ).fetchone()
    return bool(row and row[0] > 0)


def neutralization_revision(conn: Any, config: Mapping[str, Any] | None = None, *, tables: Sequence[str | tuple[str, str, str]] | None = None) -> Any:
    """Return import generations or row-level fingerprints for neutralization exposure tables."""
    from utils.data_store import quote
    cur_db, cur_schema = conn.execute("SELECT current_database(), current_schema()").fetchone()
    revision = connection_revision(conn)
    if all(generation is not None for _, _, generation in revision):
        return ((cur_db, cur_schema), revision)
    # Old databases may predate import generations. Fingerprint the bound tables.
    if tables is not None:
        bound_tables: list[str | tuple[str, str, str]] = list(dict.fromkeys(
            t if isinstance(t, tuple) else str(t) for t in tables if t
        ))
    else:
        cfg = config or {}
        bound_tables = [t for opt, t in (("industry", "industry_membership"), ("market_cap", "factor_data")) if cfg.get(opt, True)]
    # An XOR alone can cancel a bulk update with the same field change on many dates.
    stamps = []
    seen: set[tuple[str, str, str]] = set()
    for table in bound_tables:
        ident = _resolve_table_identity(table, str(cur_db), str(cur_schema))
        if ident in seen:
            continue
        seen.add(ident)
        cat, sch, tbl = ident
        if _table_exists_fq(conn, cat, sch, tbl):
            fq_sql = f"{quote(cat)}.{quote(sch)}.{quote(tbl)}"
            stamps.append((ident, conn.execute(
                f"SELECT count(*), sum(md5_number_lower(to_json(t))::HUGEINT), "
                f"sum(md5_number_upper(to_json(t))::HUGEINT) FROM {fq_sql} t"
            ).fetchone()))
    return ((cur_db, cur_schema), revision), stamps


def format_exposure_revision(revision: Any) -> str:
    """Hash a neutralization revision tuple into a stable SHA-256 hex digest."""
    payload = json.dumps(revision, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def exposure_revision_digest(conn: Any, config: Mapping[str, Any] | None = None, *, tables: Sequence[str] | None = None) -> str:
    """Return a stable SHA-256 hex digest covering bound exposure/tradability tables."""
    return format_exposure_revision(neutralization_revision(conn, config, tables=tables))


_PARQUET_MARKER = '.cache-revision.json'


def parquet_revision(directory):
    """Unmanaged Parquet is readable but cannot reuse application caches."""
    marker = Path(directory) / _PARQUET_MARKER
    if not marker.exists():
        return None
    payload = json.loads(marker.read_text())
    if (payload.get('state') != 'ready' or not payload.get('generation')
            or ('version' in payload and
                (payload['version'] != 2 or payload.get('pending_datasets') != []))):
        raise RuntimeError(f'Parquet export is incomplete: {directory}; rerun the export')
    return payload['generation']


@contextmanager
def parquet_publication(directory, dataset):
    """Block cached/partial reads while an exporter changes a directory.

    Dataset is its relative output subdirectory. Failed datasets stay pending
    until their own successful export. Legacy pending requires manual recovery.
    """
    if (not isinstance(dataset, str) or not dataset or Path(dataset).is_absolute()
            or dataset != Path(dataset).as_posix() or '..' in Path(dataset).parts
            or dataset == '.'):
        raise ValueError('Parquet dataset must be a relative output subdirectory')
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with (
        (root / '.cache-revision.lock').open('a') as lock,
        file_lock.locked(lock, file_lock.LOCK_EX | file_lock.LOCK_NB),
    ):
        marker = root / _PARQUET_MARKER
        pending = set()
        if marker.exists():
            payload = json.loads(marker.read_text())
            if 'version' not in payload:
                if payload.get('state') != 'ready' or not payload.get('generation'):
                    raise RuntimeError(f'Parquet export is incomplete: {directory}; legacy pending requires manual recovery')
            else:
                entries = payload.get('pending_datasets')
                if (payload['version'] != 2 or not isinstance(entries, list)
                        or any(not isinstance(name, str) or not name or name == '.'
                               or Path(name).is_absolute() or '..' in Path(name).parts
                               or name != Path(name).as_posix() for name in entries)
                        or payload.get('state') != ('pending' if entries else 'ready')
                        or not payload.get('generation')):
                    raise RuntimeError(f'Parquet export is incomplete: {directory}; invalid publication marker')
                pending.update(entries)
        def mark(state):
            generation = uuid.uuid4().hex
            temporary = root / f'.cache-revision-{generation}.tmp'
            temporary.write_text(json.dumps({'version': 2, 'state': state,
                                            'generation': generation,
                                            'pending_datasets': sorted(pending)}))
            os.replace(temporary, marker)
        pending.add(dataset)
        mark('pending')
        yield
        pending.remove(dataset)
        mark('pending' if pending else 'ready')


def published_parquet(function=None, *, dataset=None):
    """Use a fixed dataset, or the price exporter's table_name argument."""
    if function is None:
        from functools import partial
        return partial(published_parquet, dataset=dataset)
    @wraps(function)
    def wrapped(owner, *args, **kwargs):
        if not owner.export_parquet:
            return function(owner, *args, **kwargs)
        selected = dataset if dataset is not None else (args[0] if args else kwargs['table_name'])
        with parquet_publication(owner.parquet_dir, selected):
            return function(owner, *args, **kwargs)
    return wrapped


def reset_parquet_dataset(output_path):
    """Remove prior derived partitions while the root publication is pending.

    These exporters copy the complete database table. Leaving a partition that
    disappeared from the table would expose old rows under the new generation.
    The DuckDB source remains authoritative and a failed export can be rerun.
    """
    for path in Path(output_path).rglob('*.parquet'):
        path.unlink()


def revision_cached(function):
    """Validate before a hit and reject a source change during a calculation.

    Owners supply cache_revision() and clear_cache(). None means unversioned
    Parquet: clear both before and after this call, without changing its result.
    """
    @wraps(function)
    def wrapped(owner, *args, **kwargs):
        try:
            before = owner.cache_revision()
        except Exception:
            owner.clear_cache()
            raise
        if before is None or (hasattr(owner, '_cache_revision') and before != owner._cache_revision):
            owner.clear_cache()
        owner._cache_revision = before
        try:
            result = function(owner, *args, **kwargs)
            if owner.cache_revision() != before:
                raise RuntimeError('Input data changed during calculation; retry with fixed inputs')
            return result
        except BaseException:
            owner.clear_cache()
            raise
        finally:
            if before is None:
                owner.clear_cache()
    return wrapped


def main(argv=None):
    """Explicit invalidation after maintenance outside the supported importers."""
    import argparse
    from utils.db_transactions import import_transaction
    from utils.duckdb_lock import acquire_exclusive_write_conn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.database.is_file():
        parser.error('database must be an existing file')
    with acquire_exclusive_write_conn(args.database) as session:
        with import_transaction(session.conn):
            pass
        print(json.dumps({'database': str(args.database.resolve()),
                          'cache_revision': connection_revision(session.conn)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
