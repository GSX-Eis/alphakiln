"""Versioned DuckDB data references and atomic publication.

This module belongs to the execution repository. The harness invokes its JSON
CLI through the wrapper boundary; neither repository imports the other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb

HASH_ENGINE_VERSION = "1.5.3"
_SQLITE_MAGIC = b"SQLite format 3\x00"


def _reject_sqlite_file(path: str | Path) -> None:
    """Fail before DuckDB can inspect a legacy SQLite file by extension."""
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        return
    try:
        with candidate.open("rb") as handle:
            header = handle.read(len(_SQLITE_MAGIC))
    except FileNotFoundError:
        return
    if header == _SQLITE_MAGIC:
        raise ValueError(
            "SQLite database files are unsupported; export this source to DuckDB or Parquet first"
        )


def _check_hash_engine():
    if duckdb.__version__ != HASH_ENGINE_VERSION:
        raise RuntimeError(
            f"Versioned data requires DuckDB {HASH_ENGINE_VERSION}; installed {duckdb.__version__}. "
            "Install the pinned requirements before reading audits or publishing."
        )


_OPEN_CONN_LOCK = threading.RLock()
_OPEN_CONN_PINS: weakref.WeakKeyDictionary[
    Any, tuple[Path, Path, tuple[int, int, int, int, int]]
] = weakref.WeakKeyDictionary()
_RO_PIN_TAINTED = "alphakiln_ro_pin:tainted"


def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _ro_pin_tag(sig: tuple[int, int, int, int, int]) -> str:
    return f"alphakiln_ro_pin:{sig[0]}:{sig[1]}:{sig[2]}:{sig[3]}:{sig[4]}"


def _open_duckdb(*args, **kwargs):
    """Single internal DuckDB connection helper to satisfy DUCKDB_CONNECT_RATCHET."""
    alias_path = kwargs.pop("_alias_path", None)
    raw_db = args[0] if args else kwargs.get("database")
    text = str(raw_db).strip() if isinstance(raw_db, (str, Path)) else ""
    is_disk_ro = bool(kwargs.get("read_only", False)) is True and bool(text) and text != ":memory:"
    lock_ctx = _OPEN_CONN_LOCK if is_disk_ro else nullcontext()
    with lock_ctx:
        raw_path = (
            Path(alias_path).expanduser()
            if alias_path is not None
            else (Path(text).expanduser() if is_disk_ro else None)
        )
        open_target = Path(text).expanduser() if is_disk_ro else None
        pre_pin: tuple[Path, Path, tuple[int, int, int, int, int]] | None = None
        if is_disk_ro and raw_path is not None and open_target is not None:
            try:
                before_res = raw_path.resolve(strict=True)
                if open_target.resolve(strict=True) == before_res:
                    st = before_res.stat()
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        pre_pin = (raw_path, before_res, _stat_sig(st))
            except OSError:
                pre_pin = None

        conn = duckdb.connect(*args, **kwargs)
        if not is_disk_ro or not isinstance(conn, duckdb.DuckDBPyConnection):
            return conn

        post_ok = False
        if pre_pin is not None and raw_path is not None and open_target is not None:
            _, before_res, before_sig = pre_pin
            try:
                after_res = raw_path.resolve(strict=True)
                if after_res == before_res and open_target.resolve(strict=True) == after_res:
                    after_st = after_res.stat()
                    post_ok = (
                        stat.S_ISREG(after_st.st_mode)
                        and after_st.st_size > 0
                        and _stat_sig(after_st) == before_sig
                    )
            except OSError:
                post_ok = False

        try:
            with trusted_framework_db_read():
                row = conn.execute("SELECT current_setting('user')").fetchone()
                existing = "" if (not row or row[0] is None) else str(row[0])
                if post_ok and pre_pin is not None:
                    expected_tag = _ro_pin_tag(pre_pin[2])
                    if existing == "":
                        conn.execute("SET GLOBAL user = ?", [expected_tag])
                        _OPEN_CONN_PINS[conn] = pre_pin
                    elif existing == expected_tag:
                        _OPEN_CONN_PINS[conn] = pre_pin
                elif existing == "":
                    conn.execute("SET GLOBAL user = ?", [_RO_PIN_TAINTED])
        except (duckdb.Error, TypeError, ValueError, OSError):
            pass
    return conn


def get_opened_duckdb_pin(conn: Any) -> tuple[Path, Path, tuple[int, int, int, int, int]] | None:
    """Return (raw_path, resolved_path, stat_sig) atomically pinned when _open_duckdb opened conn read-only."""
    raw = unwrap_guarded_connection(conn)
    with _OPEN_CONN_LOCK:
        try:
            return _OPEN_CONN_PINS.get(raw)
        except TypeError:
            return None


@contextmanager
def open_readonly_duckdb(path: str | Path = ":memory:") -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a read-only DuckDB file or in-memory connection and close it on exit."""
    target = str(path)
    conn = _open_duckdb(target) if target == ":memory:" else _open_duckdb(target, read_only=True)
    try:
        yield conn
    finally:
        conn.close()


class SideChannelDbReadError(RuntimeError):
    """Raised when causal verification detects an unguarded DuckDB read."""


@dataclass
class _SideChannelDbGuardState:
    tripped: bool = False
    trusted_depth: int = 0
    calendar_depth: int = 0
    forbidden_depth: int = 0


_SIDE_CHANNEL_DB_GUARD: ContextVar[_SideChannelDbGuardState | None] = ContextVar(
    "_side_channel_db_guard", default=None
)
_SIDE_CHANNEL_GUARD_LOCK = threading.RLock()
_SIDE_CHANNEL_GUARD_ACTIVE = 0
_SIDE_CHANNEL_GUARD_ORIG_CONNECT: Any = None
_SIDE_CHANNEL_CONN_PROXY_REFS: dict[tuple[int, str], list[Any]] = {}
_PROXY_WRAP_TYPES: tuple[type, ...] = (duckdb.DuckDBPyConnection, duckdb.DuckDBPyRelation)


class _GuardedConnectionProxy:
    """Enforce side-channel DB read checks at attribute and call time on guarded connections."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def __enter__(self) -> _GuardedConnectionProxy:
        check_side_channel_db_guard()
        self._conn.__enter__()
        return self

    def __exit__(self, *args: Any) -> Any:
        return self._conn.__exit__(*args)

    def __getattr__(self, name: str) -> Any:
        if name == "close":
            return getattr(self._conn, name)
        check_side_channel_db_guard()
        attr = getattr(self._conn, name)
        if callable(attr):
            def _guarded_call(*args: Any, **kwargs: Any) -> Any:
                check_side_channel_db_guard()
                res = attr(*args, **kwargs)
                return _GuardedConnectionProxy(res) if isinstance(res, _PROXY_WRAP_TYPES) else res
            return _guarded_call
        return _GuardedConnectionProxy(attr) if isinstance(attr, _PROXY_WRAP_TYPES) else attr


def unwrap_guarded_connection(obj: Any) -> Any:
    """Unwrap nested `_GuardedConnectionProxy` instances for internal setter storage."""
    while isinstance(obj, _GuardedConnectionProxy):
        obj = obj._conn
    return obj


def is_duckdb_connection(obj: Any) -> bool:
    """Return True for a raw DuckDB connection or a proxy wrapping one."""
    return isinstance(unwrap_guarded_connection(obj), duckdb.DuckDBPyConnection)


def guard_connection_proxy(conn: Any) -> Any:
    """Return a guarded proxy for *conn* while a side-channel DB guard is active."""
    if conn is None or _SIDE_CHANNEL_DB_GUARD.get() is None or isinstance(conn, _GuardedConnectionProxy):
        return conn
    return _GuardedConnectionProxy(conn)


def _wrap_factor_conn_attrs(factor: Any) -> list[tuple[tuple[int, str], list[Any]]]:
    swapped: list[tuple[tuple[int, str], list[Any]]] = []
    if factor is None:
        return swapped
    targets: list[tuple[Any, tuple[str, ...] | None]] = [(factor, None)]
    if (slot := getattr(factor, "slot", None)) is not None:
        targets.extend((comp, ("connection",)) for n in ("bar_feed", "aux_features") if (comp := getattr(slot, n, None)) is not None)
    seen: set[tuple[int, str]] = set()
    with _SIDE_CHANNEL_GUARD_LOCK:
        for obj, keys in targets:
            inst_dict = getattr(obj, "__dict__", None)
            if not isinstance(inst_dict, dict):
                continue
            for k in (keys if keys is not None else tuple(inst_dict.keys())):
                key = (id(obj), k)
                if key in seen:
                    continue
                val, entry = inst_dict.get(k), _SIDE_CHANNEL_CONN_PROXY_REFS.get(key)
                if entry is not None and val is entry[2]:
                    entry[3] += 1
                    seen.add(key)
                    swapped.append((key, entry))
                elif isinstance(val, duckdb.DuckDBPyConnection):
                    proxy = _GuardedConnectionProxy(val)
                    entry = [obj, val, proxy, 1]
                    _SIDE_CHANNEL_CONN_PROXY_REFS[key] = entry
                    inst_dict[k] = proxy
                    seen.add(key)
                    swapped.append((key, entry))
    return swapped


def _restore_factor_conn_attrs(swapped: list[tuple[tuple[int, str], list[Any]]]) -> None:
    if not swapped:
        return
    with _SIDE_CHANNEL_GUARD_LOCK:
        for key, entry in reversed(swapped):
            entry[3] -= 1
            if entry[3] <= 0:
                if _SIDE_CHANNEL_CONN_PROXY_REFS.get(key) is entry:
                    _SIDE_CHANNEL_CONN_PROXY_REFS.pop(key, None)
                obj, orig, proxy, _ = entry
                inst_dict = getattr(obj, "__dict__", None)
                if isinstance(inst_dict, dict) and inst_dict.get(key[1]) is proxy:
                    inst_dict[key[1]] = orig


def check_side_channel_db_guard() -> None:
    """Reject DuckDB connections/reads outside trusted framework scopes during causal verification."""
    state = _SIDE_CHANNEL_DB_GUARD.get()
    if state is None or state.calendar_depth > 0: return
    if state.forbidden_depth > 0 or state.trusted_depth <= 0:
        state.tripped = True
        raise SideChannelDbReadError("unverifiable_side_channel_db_read")


@contextmanager
def _trusted_calendar_db_read() -> Iterator[None]:
    """Allow framework calendar-table-only reads inside compiled factor calculation."""
    if (state := _SIDE_CHANNEL_DB_GUARD.get()) is None:
        yield; return
    state.calendar_depth += 1
    try: yield
    finally: state.calendar_depth -= 1


@contextmanager
def trusted_framework_db_read() -> Iterator[None]:
    """Mark a framework-owned standard data-read scope (rejected inside forbidden_factor_db_read)."""
    if (state := _SIDE_CHANNEL_DB_GUARD.get()) is None:
        yield; return
    if state.calendar_depth <= 0 and state.forbidden_depth > 0:
        state.tripped = True
        raise SideChannelDbReadError("unverifiable_side_channel_db_read")
    state.trusted_depth += 1
    try: yield
    finally: state.trusted_depth -= 1


@contextmanager
def forbidden_factor_db_read(factor: Any = None) -> Iterator[None]:
    """Disallow all DuckDB I/O (including pre-held connections) during factor computation/cache hooks."""
    if (state := _SIDE_CHANNEL_DB_GUARD.get()) is None:
        yield; return
    swapped = _wrap_factor_conn_attrs(factor)
    state.forbidden_depth += 1
    try: yield
    finally:
        state.forbidden_depth -= 1
        _restore_factor_conn_attrs(swapped)
        if state.tripped: raise SideChannelDbReadError("unverifiable_side_channel_db_read")


def _guarded_duckdb_connect(*args, **kwargs):
    check_side_channel_db_guard()
    with _SIDE_CHANNEL_GUARD_LOCK:
        orig = _SIDE_CHANNEL_GUARD_ORIG_CONNECT
        if orig is None:
            orig = duckdb.connect
    return orig(*args, **kwargs)


_guarded_duckdb_connect._is_side_channel_guard = True  # type: ignore[attr-defined]


@contextmanager
def side_channel_db_guard() -> Iterator[_SideChannelDbGuardState]:
    """Activate thread-safe refcounted sticky side-channel DuckDB guard for causal verification."""
    global _SIDE_CHANNEL_GUARD_ACTIVE, _SIDE_CHANNEL_GUARD_ORIG_CONNECT
    state = _SideChannelDbGuardState()
    token = _SIDE_CHANNEL_DB_GUARD.set(state)
    with _SIDE_CHANNEL_GUARD_LOCK:
        if _SIDE_CHANNEL_GUARD_ACTIVE == 0:
            _SIDE_CHANNEL_GUARD_ORIG_CONNECT = duckdb.connect
            duckdb.connect = _guarded_duckdb_connect
        _SIDE_CHANNEL_GUARD_ACTIVE += 1
    try:
        yield state
    finally:
        with _SIDE_CHANNEL_GUARD_LOCK:
            _SIDE_CHANNEL_GUARD_ACTIVE -= 1
            if _SIDE_CHANNEL_GUARD_ACTIVE == 0:
                if duckdb.connect is _guarded_duckdb_connect and _SIDE_CHANNEL_GUARD_ORIG_CONNECT is not None:
                    duckdb.connect = _SIDE_CHANNEL_GUARD_ORIG_CONNECT
                _SIDE_CHANNEL_GUARD_ORIG_CONNECT = None
        _SIDE_CHANNEL_DB_GUARD.reset(token)


def _is_remote_strict() -> bool:
    return os.environ.get("QUANT_REMOTE_STRICT", "").strip().lower() in {"1", "true", "yes", "on"}


def _capture_staging_path() -> Path | None:
    raw = os.environ.get("QUANT_OUTPUT_CAPTURE", "").strip()
    if not raw:
        return None
    if "\x00" in raw:
        raise ValueError("QUANT_OUTPUT_CAPTURE cannot contain NUL bytes")
    raw_path = Path(raw).expanduser()
    if raw_path.is_symlink() or raw_path.parent.is_symlink():
        exc = PermissionError if _is_remote_strict() else ValueError
        raise exc(f"QUANT_OUTPUT_CAPTURE path or parent cannot be a symlink: {raw!r}")
    path = raw_path.resolve()
    _reject_sqlite_file(path)
    return path


def quote(name: str) -> str:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return '"' + name.replace('"', '""') + '"'


def table_name(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"Invalid table name: {name!r}")
    parts = name.split(".")
    if len(parts) == 1:
        parts.insert(0, "main")
    if len(parts) != 2:
        raise ValueError("Table must be schema.table")
    return ".".join(quote(part) for part in parts)


def canonical(value: Any) -> str:
    checked = set()

    def check_keys(item):
        if not isinstance(item, (dict, list, tuple)) or id(item) in checked:
            return
        # Leave circular-reference rejection to json.dumps, as before.
        checked.add(id(item))
        if isinstance(item, dict):
            for key in item:
                if not isinstance(key, str):
                    raise TypeError("Canonical JSON requires string dictionary keys")
            children = item.values()
        else:
            children = item
        for child in children:
            check_keys(child)

    check_keys(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class DataRef:
    role: str
    table: str
    version: str

    def __post_init__(self):
        if (self.role not in {"input", "output"}
                or not isinstance(self.version, str) or not self.version.strip()):
            raise ValueError("A data reference needs a role and an exact version")
        table_name(self.table)


def _catalog(conn) -> None:
    conn.execute("CREATE SCHEMA IF NOT EXISTS meta")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS meta.store (singleton BOOLEAN PRIMARY KEY CHECK(singleton), role VARCHAR NOT NULL)"
    )
    conn.execute("""CREATE TABLE IF NOT EXISTS meta.artifacts (
        artifact_id VARCHAR PRIMARY KEY, target_table VARCHAR NOT NULL,
        schema_json VARCHAR NOT NULL, row_count BIGINT NOT NULL,
        content_hash VARCHAR NOT NULL, metadata_json VARCHAR NOT NULL,
        original_file VARCHAR, access_class VARCHAR NOT NULL,
        published_at TIMESTAMPTZ DEFAULT current_timestamp
    )""")
    # DuckDB 1.5.3 can rewrite values on repeated ADD COLUMN IF NOT EXISTS with DEFAULT.
    if "storage_table" not in {row[0] for row in conn.execute("DESCRIBE meta.artifacts").fetchall()}:
        conn.execute("ALTER TABLE meta.artifacts ADD COLUMN storage_table VARCHAR")
    conn.execute("""CREATE TABLE IF NOT EXISTS meta.documents (
        artifact_id VARCHAR PRIMARY KEY, document JSON NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS meta.datasets (
        dataset_id VARCHAR PRIMARY KEY, target_table VARCHAR NOT NULL,
        physical_table VARCHAR NOT NULL, source VARCHAR NOT NULL,
        version VARCHAR NOT NULL, audit_json VARCHAR NOT NULL,
        imported_at TIMESTAMPTZ DEFAULT current_timestamp,
        UNIQUE(target_table, source, version)
    )""")
    if "follow_head" not in {row[0] for row in conn.execute("DESCRIBE meta.datasets").fetchall()}:
        conn.execute("ALTER TABLE meta.datasets ADD COLUMN follow_head BOOLEAN DEFAULT true")
    if "source_table" not in {row[0] for row in conn.execute("DESCRIBE meta.datasets").fetchall()}:
        conn.execute("ALTER TABLE meta.datasets ADD COLUMN source_table VARCHAR")


def _set_role(conn, role: str) -> None:
    row = conn.execute("SELECT role FROM meta.store").fetchone()
    if row and row[0] != role:
        raise ValueError(f"Cannot publish {role} data in a {row[0]} store")
    conn.execute("INSERT INTO meta.store (singleton,role) VALUES (true, ?) ON CONFLICT DO NOTHING", [role])


def _configure_resources(conn):
    """Apply the same resource budget to readers and writers."""
    conn.execute("SET memory_limit=?", [os.environ.get("QUANT_DATA_STORE_MEMORY_LIMIT", "3GB")])
    conn.execute("SET threads=?", [int(os.environ.get("QUANT_DATA_STORE_THREADS", "2"))])


def _authorize_store_access(
    path: str | Path, *, bindings: dict | None = None, allow_staging: bool = True, role_hint: str | None = None
) -> tuple[str | Path, dict]:
    """Validate direct file reads/writes under QUANT_REMOTE_STRICT and snapshot bindings."""
    contract = binding_contract(bindings)
    staging = _capture_staging_path()
    resolved = str(Path(path).expanduser().resolve())
    if allow_staging and staging is not None and resolved == str(staging):
        return path, contract
    if _is_remote_strict():
        bound_path, selected = resolve_connection_binding(path, contract)
        if role_hint == "output":
            out_db = selected.get("output_db")
            if not out_db or str(Path(out_db).expanduser().resolve()) != resolved:
                raise PermissionError(f"QUANT_REMOTE_STRICT=1 requires bound output_db for write access: {resolved}")
        return bound_path, selected
    if contract.get("input_backend") == "parquet_snapshot":
        return resolve_connection_binding(path, contract)
    return path, contract


@contextmanager
def _write_store_impl(path: str | Path, *, session=None, capture_active: bool = False) -> Iterator[Any]:
    _check_hash_engine()
    # Reuse the existing cross-process writer lock. All shared writes use it.
    from utils.duckdb_lock import acquire_exclusive_write_conn

    path = Path(path).expanduser().resolve()
    _reject_sqlite_file(path)
    with acquire_exclusive_write_conn(path) if session is None else nullcontext(session) as session:
        if session.lock_path != Path(f"{path}.write.lock"):
            raise ValueError("Write session belongs to another database")
        conn = session.conn
        _configure_resources(conn)
        conn.execute("BEGIN TRANSACTION")
        try:
            _catalog(conn)
            if capture_active and os.environ.get("QUANT_OUTPUT_CONTEXT", "").strip():
                ctx_json = canonical(output_context())
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS meta.capture_context "
                    "(singleton BOOLEAN PRIMARY KEY CHECK(singleton), context_json VARCHAR NOT NULL)"
                )
                existing = conn.execute("SELECT context_json FROM meta.capture_context").fetchone()
                if existing and existing[0] != ctx_json:
                    raise ValueError("Staging capture store already holds a conflicting output_context")
                conn.execute(
                    "INSERT INTO meta.capture_context (singleton, context_json) VALUES (TRUE, ?) ON CONFLICT DO NOTHING",
                    [ctx_json],
                )
            yield conn
            from utils.data_revision import advance_revision
            advance_revision(conn)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise


@contextmanager
def write_store(path: str | Path, *, session=None) -> Iterator[Any]:
    staging = _capture_staging_path()
    if _is_remote_strict():
        _authorize_store_access(path, allow_staging=True, role_hint="output")
    target = staging if staging is not None else path
    with _write_store_impl(target, session=session, capture_active=staging is not None) as conn:
        yield conn


def describe(conn, relation: str) -> list[list[str]]:
    return [[str(row[0]), str(row[1])] for row in conn.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()]


def audit_relation(conn, relation: str) -> dict:
    """Order-independent, duplicate-sensitive content check, including every value.

    DuckDB hash is engine-version dependent, so the engine version is part of
    the identity. Source and destination are checked by the same engine.
    TIMESTAMPTZ bounds use UTC, preserving the original UTC string format
    without changing the caller's session timezone or existing catalog hashes.
    Republishing a legacy non-UTC audit can produce a different identity;
    existing exact references remain catalog keys and are not rewritten.
    """
    _check_hash_engine()
    schema = describe(conn, relation)
    columns = ", ".join(quote(name) for name, _ in schema)
    null_sql = ", ".join(f"count(*) - count({quote(name)})" for name, _ in schema)
    row = conn.execute(
        f"SELECT count(*), coalesce(sum(hash({columns})::HUGEINT), 0), "
        f"coalesce(bit_xor(hash({columns})), 0), {null_sql} FROM {relation}"
    ).fetchone()
    dates = {}
    for name, dtype in schema:
        if dtype.startswith(("DATE", "TIMESTAMP")) or name in {"date", "asof", "effective_date", "observed_through"}:
            # DuckDB 1.5.3 can fail while optimizing MIN/MAX on an empty filtered version.
            # The aggregate above already established emptiness; its date bounds are NULL.
            bounds = [f"{operation}({quote(name)})" for operation in ("min", "max")]
            if dtype == "TIMESTAMP WITH TIME ZONE":
                # Append the original UTC offset only to finite timestamps;
                # NULL and +/-infinity retain their existing representation.
                bounds = [
                    f"CASE WHEN isfinite({bound}) THEN "
                    f"CAST({bound} AT TIME ZONE 'UTC' AS VARCHAR) || '+00' "
                    f"ELSE CAST({bound} AS VARCHAR) END"
                    for bound in bounds
                ]
            else:
                bounds = [f"CAST({bound} AS VARCHAR)" for bound in bounds]
            low, high = conn.execute(
                f"SELECT {', '.join(bounds)} FROM {relation}"
            ).fetchone() if row[0] else (None, None)
            dates[name] = [str(low) if low is not None else None, str(high) if high is not None else None]
    return {
        "schema": schema,
        "rows": row[0],
        "sum_hash": str(row[1]),
        "xor_hash": str(row[2]),
        "nulls": dict(zip((x[0] for x in schema), row[3:], strict=True)),
        "dates": dates,
        "duckdb_version": duckdb.__version__,
    }


def _exists(conn, table: str) -> bool:
    schema, name = (table if "." in table else "main." + table).split(".")
    return bool(
        conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_catalog=current_database() "
            "AND table_schema=? AND table_name=?",
            [schema, name],
        ).fetchone()[0]
    )


def publish_relation(
    conn, relation: str, target: str, *, metadata: dict, original_file: str = "", access_class: str = "feature"
) -> DataRef:
    """Publish on the caller's transaction. Never mutate a published version."""
    _set_role(conn, "output")
    target = target if "." in target else "main." + target
    target_sql = table_name(target)
    if access_class not in {"feature", "label", "evaluation", "document", "attachment"}:
        raise ValueError("Unknown artifact access class")
    if not metadata or not any(metadata.get(key) for key in ("run_id", "legacy_source", "build_id")):
        raise ValueError("Publication requires run_id, build_id or explicit legacy_source provenance")
    if target.startswith("regime.") and target.split(".")[1] in {"targets", "observations", "predictions"}:
        access_class = "label"
    elif target.startswith(("backtest.", "alignment.")) or target in {
        "graph.evaluation_rows", "graph.daily_ic", "graph.research_daily"
    }:
        access_class = "evaluation"
    audit = audit_relation(conn, relation)
    keys = {
        "main.factor_values": ["date", "stock_code", "factor_name"],
        "main.neutralized_factor_values": ["date", "stock_code", "factor_name", "pool_id"],
        "main.factor_analysis_results": ["factor_name", "date", "code"],
        "main.monthly_pool_results": ["factor_name", "pool_type", "year_month", "period_days"],
    }.get(target)
    if keys and not metadata.get("legacy_source"):
        grouped = ", ".join(quote(key) for key in keys)
        if conn.execute(f"SELECT 1 FROM {relation} GROUP BY {grouped} HAVING count(*)>1 LIMIT 1").fetchone():
            raise ValueError(f"Duplicate logical keys within artifact for {target}")
    if any(name == "_artifact_id" for name, _ in audit["schema"]):
        raise ValueError("_artifact_id is reserved")
    content_hash = digest(audit)
    identity = {"table": target, "content_hash": content_hash, "metadata": metadata, "access_class": access_class}
    artifact_id = digest(identity)
    existing = conn.execute("SELECT target_table FROM meta.artifacts WHERE artifact_id=?", [artifact_id]).fetchone()
    if existing:
        return DataRef("output", target, artifact_id)
    conn.execute(f"CREATE SCHEMA IF NOT EXISTS {quote(target.split('.')[0])}")
    storage = target
    expected_schema = [["_artifact_id", "VARCHAR"], *audit["schema"]]
    if _exists(conn, target) and describe(conn, target_sql) != expected_schema:
        if not metadata.get("schema_version"):
            raise ValueError(f"Schema mismatch for {target}; an explicit schema_version is required")
        # Different declared schemas have separate physical tables; never coerce a union.
        storage = target + "__schema_" + digest(audit["schema"])[:16]
    storage_sql = table_name(storage)
    if _exists(conn, storage):
        if describe(conn, storage_sql) != expected_schema:
            raise ValueError("Schema identity collision")
    else:
        conn.execute(f"CREATE TABLE {storage_sql} AS SELECT ''::VARCHAR AS _artifact_id, * FROM {relation} LIMIT 0")
    conn.execute(f"INSERT INTO {storage_sql} SELECT ?, * FROM {relation}", [artifact_id])
    conn.execute(
        "INSERT INTO meta.artifacts (artifact_id,target_table,schema_json,row_count,content_hash,metadata_json,original_file,access_class,storage_table) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        [
            artifact_id,
            target,
            canonical(audit["schema"]),
            audit["rows"],
            content_hash,
            canonical(metadata),
            original_file,
            access_class,
            storage,
        ],
    )
    return DataRef("output", target, artifact_id)


def publish_artifact(
    path: str | Path,
    target: str,
    *,
    frame=None,
    file: str | Path | None = None,
    metadata: dict,
    access_class: str = "feature",
    _session=None,
) -> DataRef:
    if (frame is None) == (file is None):
        raise ValueError("Supply exactly one frame or frozen file")
    if file is not None:
        file = freeze_artifact_file(path, file)
    with write_store(path, session=_session) as conn:
        if file is not None:
            if file.suffix == ".parquet":
                conn.register("_publication", conn.from_parquet(str(file)))
            elif file.suffix == ".csv":
                conn.register("_publication", conn.read_csv(str(file), header=True))
            else:
                raise ValueError("Tabular publication supports Parquet and CSV")
        else:
            conn.register("_publication", frame)
        try:
            return publish_relation(
                conn,
                "_publication",
                target,
                metadata=metadata,
                original_file=str(file or ""),
                access_class=access_class,
            )
        finally:
            conn.unregister("_publication")


def publish_attachment(path: str | Path, file: str | Path, *, metadata: dict, _session=None) -> DataRef:
    """Register opaque immutable files without manufacturing numerical table rows."""
    source = freeze_artifact_file(path, file)
    content = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            content.update(chunk)
    content_hash = content.hexdigest()
    artifact_id = digest({"file_hash": content_hash, "metadata": metadata, "kind": "attachment"})
    with write_store(path, session=_session) as conn:
        _set_role(conn, "output")
        conn.execute(
            "INSERT INTO meta.artifacts (artifact_id,target_table,schema_json,row_count,content_hash,metadata_json,original_file,access_class) "
            "VALUES (?, 'meta.artifacts', '[]', 0, ?, ?, ?, 'attachment') ON CONFLICT DO NOTHING",
            [artifact_id, content_hash, canonical(metadata), str(source)],
        )
    return DataRef("output", "meta.artifacts", artifact_id)


def publish_document(path: str | Path, document: Any, *, metadata: dict, original_file: str = "", _session=None) -> DataRef:
    if original_file:
        original_file = str(freeze_artifact_file(path, original_file))
        if json.dumps(json.loads(Path(original_file).read_text()), sort_keys=True) != json.dumps(document, sort_keys=True):
            raise ValueError("Document differs from its frozen file")
    try:
        body = canonical(document)
    except ValueError:
        if not metadata.get("legacy_source") or not original_file:
            raise
        # Preserve non-standard historical JSON verbatim; never replace NaN/Inf with guessed values.
        raw = Path(original_file).read_text(encoding="utf-8")
        body = canonical({"legacy_json_text": raw})
        metadata = {**metadata, "document_encoding": "legacy-json-text.v1"}
    content_hash = hashlib.sha256(body.encode()).hexdigest()
    artifact_id = digest({"table": "meta.documents", "content_hash": content_hash, "metadata": metadata})
    with write_store(path, session=_session) as conn:
        _set_role(conn, "output")
        conn.execute(
            "INSERT INTO meta.artifacts (artifact_id,target_table,schema_json,row_count,content_hash,metadata_json,original_file,access_class,storage_table) "
            "VALUES (?, 'meta.documents', ?, 1, ?, ?, ?, 'document', 'meta.documents') ON CONFLICT DO NOTHING",
            [artifact_id, canonical([["document", "JSON"]]), content_hash, canonical(metadata), original_file],
        )
        conn.execute(
            "INSERT INTO meta.documents VALUES (?, CAST(? AS JSON)) ON CONFLICT DO NOTHING", [artifact_id, body]
        )
    return DataRef("output", "meta.documents", artifact_id)


def read_document(path: str | Path, ref: DataRef) -> Any:
    path, _ = _authorize_store_access(path)
    _reject_sqlite_file(path)
    with _open_duckdb(str(path), read_only=True) as conn:
        artifact = resolve_artifact(conn, ref)
        if artifact["access_class"] != "document":
            raise TypeError("Expected a document artifact")
        row = conn.execute("SELECT document FROM meta.documents WHERE artifact_id=?", [ref.version]).fetchone()
        if row is None:
            raise ValueError("Document body is missing for the published artifact")
        value = json.loads(row[0])
        metadata = json.loads(artifact["metadata_json"])
        return (
            json.loads(value["legacy_json_text"])
            if metadata.get("document_encoding") == "legacy-json-text.v1"
            else value
        )


def resolve_artifact(conn, ref: DataRef, *, allow_labels: bool = False) -> dict:
    if ref.role != "output":
        raise ValueError("Expected an output reference")
    row = conn.execute(
        "SELECT target_table,schema_json,row_count,content_hash,metadata_json,original_file,access_class,coalesce(storage_table,target_table) "
        "FROM meta.artifacts WHERE artifact_id=?",
        [ref.version],
    ).fetchone()
    if row is None or row[0] != (ref.table if "." in ref.table else "main." + ref.table):
        raise ValueError("Published artifact reference does not exist")
    if row[6] in {"label", "evaluation"} and not allow_labels:
        raise PermissionError("Labels and evaluations require the protocol-authorized evaluation context")
    return dict(
        zip(
            (
                "table",
                "schema_json",
                "row_count",
                "content_hash",
                "metadata_json",
                "original_file",
                "access_class",
                "storage_table",
            ),
            row,
            strict=True,
        )
    )


def read_reference(
    path: str | Path,
    ref: DataRef,
    *,
    fields: list[str] | None = None,
    stocks: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    date_column: str = "date",
    stock_column: str = "stock_code",
    as_of: str | None = None,
    known_at_column: str = "known_at",
    allow_labels: bool = False,
):
    path, contract = _authorize_store_access(path)
    _reject_sqlite_file(path)
    use_snapshot_input = (
        ref.role == "input"
        and contract.get("input_backend") == "parquet_snapshot"
        and _is_snapshot_input_path(path, contract)
    )
    conn_ctx = _connect_parquet_snapshot_input(contract, allow_labels=allow_labels) if use_snapshot_input else _open_duckdb(str(path), read_only=True)
    with conn_ctx as conn:
        params = []
        predicates = []
        if ref.role == "output":
            artifact = resolve_artifact(conn, ref, allow_labels=allow_labels)
            if artifact["access_class"] in {"attachment", "document"}:
                raise TypeError("This artifact is not a numerical table")
            relation = table_name(artifact["storage_table"])
            predicates.append("_artifact_id = ?")
            params.append(ref.version)
            projection = ", ".join(quote(x) for x in fields) if fields is not None else "* EXCLUDE (_artifact_id)"
        else:
            rows = conn.execute(
                "SELECT DISTINCT physical_table FROM meta.datasets WHERE target_table=? AND version=?",
                [ref.table if "." in ref.table else "main." + ref.table, ref.version],
            ).fetchall()
            if len(rows) != 1:
                raise ValueError("Input version missing or ambiguous")
            relation = table_name(rows[0][0])
            projection = ", ".join(quote(x) for x in fields) if fields is not None else "*"
        for bound, operator in ((start, ">="), (end, "<=")):
            if bound is not None:
                predicates.append(f"{quote(date_column)} {operator} ?")
                params.append(bound)
        if stocks is not None:
            predicates.append(f"{quote(stock_column)} IN (SELECT unnest(?))")
            params.append(stocks)
        if as_of is not None:
            predicates.append(f"{quote(known_at_column)} <= ?")
            params.append(as_of)
        where = " WHERE " + " AND ".join(predicates) if predicates else ""
        return conn.execute(f"SELECT {projection} FROM {relation}{where}", params).fetchdf()


def _existing_input(conn, target, version, follow_head, source):
    policies = {row[0] for row in conn.execute(
        "SELECT DISTINCT follow_head FROM meta.datasets WHERE target_table=? AND source=?", [target, str(source)]
    ).fetchall()}
    if policies and policies != {follow_head}:
        raise ValueError("Input source follow_head policy is immutable")
    if not follow_head and conn.execute(
        "SELECT 1 FROM meta.datasets WHERE target_table=? AND source=? AND version<>?", [target, str(source), version]
    ).fetchone():
        raise ValueError("Frozen input source changed its content version")
    rows = conn.execute("SELECT DISTINCT physical_table FROM meta.datasets WHERE target_table=? AND version=?",
                        [target, version]).fetchall()
    if len(rows) > 1:
        raise ValueError("Input content version has ambiguous physical tables")
    return rows[0][0] if rows else None


def _register_input(conn, source_id, target, physical, source, version, audit, follow_head, source_table):
    existing = conn.execute("SELECT target_table FROM meta.datasets WHERE dataset_id=?", [source_id]).fetchone()
    if existing and existing[0] != target:
        raise ValueError("Input dataset is already registered with a different target")
    conn.execute(
        "INSERT INTO meta.datasets (dataset_id,target_table,physical_table,source,version,audit_json,follow_head,source_table) "
        "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
        [source_id, target, physical, str(source), version, canonical(audit), follow_head,
         source_table if "." in source_table else "main." + source_table],
    )


def _migrate_indexed_table(source: Path, destination: Path, table: str, target: str, *, follow_head=True) -> dict:
    """Copy stable source row-id ranges in atomic batches, retaining source constraints.

    Range reads avoid a global primary-key sort. Source file identity and copy
    policy bind the checkpoints; completed ranges survive interruption. Only a
    fully checked table enters the input catalog.
    """
    if Path(str(source) + ".wal").exists():
        raise ValueError("Chunked migration requires a checkpointed source without WAL")
    stat = source.stat()
    source_state = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
    with _open_duckdb(str(source), read_only=True) as reader:
        reader.execute("SET threads=1")
        reader.execute("SET memory_limit='3GB'")
        relation = table_name(table)
        audit = audit_relation(reader, relation)
        if any(name.lower() == "rowid" for name, _ in audit["schema"]):
            raise ValueError("Chunked migration requires an unshadowed DuckDB rowid")
        version = digest(audit)
        source_id = digest({"source": str(source), "table": table, "version": version})
        schema, name = (table if "." in table else "main." + table).split(".")
        create_sql = reader.execute(
            "SELECT sql FROM duckdb_tables() WHERE schema_name=? AND table_name=?", [schema, name]
        ).fetchone()[0]
        with write_store(destination) as conn:
            _set_role(conn, "input")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS meta.migration_chunks (migration_id VARCHAR, chunk_id VARCHAR, "
                "PRIMARY KEY(migration_id,chunk_id))"
            )
            existing = _existing_input(conn, target, version, follow_head, source)
            if existing:
                if audit_relation(conn, table_name(existing)) != audit:
                    raise ValueError("Previously migrated input changed")
                _register_input(conn, source_id, target, existing, source, version, audit, follow_head, table)
                return {"ok": True, "ref": asdict(DataRef("input", target, version)),
                        "physical_table": existing, "audit": audit, "follow_head": follow_head}
            physical = target if not _exists(conn, target) else "version_" + version[:16] + "." + name
            if _exists(conn, physical):
                raise ValueError("Unregistered destination appeared; refusing to overwrite")
            target_schema, target_name = physical.split(".")
            staging = target_schema + ".__migrate_rows_" + source_id[:24]
            checkpoint = "source:" + digest({"state": source_state, "follow_head": follow_head, "physical": physical})
            completed = {row[0] for row in conn.execute(
                "SELECT chunk_id FROM meta.migration_chunks WHERE migration_id=?", [source_id]
            ).fetchall()}
            if completed and checkpoint not in completed:
                raise ValueError("Migration source snapshot or copy policy changed; cannot reuse row-id checkpoints")
            if completed and not _exists(conn, staging):
                raise ValueError("Migration staging table is missing for existing checkpoints")
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {quote(target_schema)}")
            if not _exists(conn, staging):
                conn.execute(f"CREATE TABLE {table_name(staging)} " + create_sql[create_sql.index("(") :])
            conn.execute("INSERT INTO meta.migration_chunks VALUES (?,?) ON CONFLICT DO NOTHING", [source_id, checkpoint])
        maximum = reader.execute(f"SELECT max(rowid) FROM {relation}").fetchone()[0]
        for lower in range(0, int(maximum) + 1 if maximum is not None else 0, 500_000):
            upper = lower + 500_000
            chunk = f"rows:{lower}:{upper}"
            if chunk in completed:
                continue
            batch = reader.execute(f"SELECT * FROM {relation} WHERE rowid >= ? AND rowid < ?",
                                   [lower, upper]).fetch_arrow_table()
            with write_store(destination) as conn:
                if conn.execute("SELECT 1 FROM meta.migration_chunks WHERE migration_id=? AND chunk_id=?",
                                [source_id, chunk]).fetchone():
                    continue
                conn.register("_chunk_source", batch)
                conn.execute(f"INSERT INTO {table_name(staging)} SELECT * FROM _chunk_source")
                conn.execute("INSERT INTO meta.migration_chunks VALUES (?,?)", [source_id, chunk])
        stat = source.stat()
        if [stat.st_size, stat.st_mtime_ns, stat.st_ino] != source_state or Path(str(source) + ".wal").exists():
            raise ValueError("Migration source changed during range copying")
        with write_store(destination) as conn:
            copied = audit_relation(conn, table_name(staging))
            if copied != audit:
                raise ValueError(f"Chunked migration verification failed for {table}")
            if _exists(conn, physical):
                raise ValueError("Destination appeared during staged migration; refusing to overwrite")
            conn.execute(f"ALTER TABLE {table_name(staging)} RENAME TO {quote(target_name)}")
            _register_input(conn, source_id, target, physical, source, version, audit, follow_head, table)
        return {"ok": True, "ref": asdict(DataRef("input", target, version)), "physical_table": physical,
                "audit": audit, "copy_mode": "rowid_chunks", "follow_head": follow_head}



def parquet_file_snapshot(source: str | Path) -> dict[str, str]:
    """Content identity of an explicitly migrated Parquet file or partition directory."""
    source = Path(source).resolve(strict=True)
    files = sorted(path for path in source.rglob("*.parquet") if not path.name.startswith("._")) if source.is_dir() else [source]
    if not files or any(path.suffix != ".parquet" for path in files):
        raise ValueError("Parquet migration requires a nonempty Parquet source")
    snapshot = {}
    for file in files:
        with file.open("rb") as handle:
            snapshot[str(file)] = hashlib.file_digest(handle, "sha256").hexdigest()
    return snapshot

def migrate_table(
    source: str | Path,
    destination: str | Path,
    table: str,
    *,
    role: str,
    target: str | None = None,
    execute: bool = False,
    chunked: bool = False,
    verify_existing: bool = False,
    follow_head: bool = True,
    source_format: str = "duckdb",
    metadata: dict | None = None,
) -> dict:
    source = Path(source).resolve(strict=True)
    _reject_sqlite_file(source)
    destination = Path(destination).resolve()
    if source == destination:
        raise ValueError("Migration source and destination must differ")
    target = target or table
    target = target if "." in target else "main." + target
    source_table = table_name(table)
    table_name(target)
    if role not in {"input", "output"}:
        raise ValueError("Unknown database role")
    if not isinstance(follow_head, bool) or (role != "input" and not follow_head):
        raise ValueError("follow_head must be boolean and only applies to input sources")
    if verify_existing and (role != "input" or chunked):
        raise ValueError("Existing-table verification requires an unchunked input migration")
    if source_format == "sqlite":
        raise ValueError(
            "SQLite snapshots are unsupported; export the source to DuckDB or Parquet before publishing"
        )
    if source_format not in {"duckdb", "parquet"}:
        raise ValueError("Unknown migration source format")
    metadata = {} if metadata is None else metadata
    if not isinstance(metadata, dict) or (metadata and role != "output"):
        raise ValueError("Migration metadata is only for output artifacts")
    if {"legacy_source", "legacy_table", "legacy_format", "legacy_files"} & metadata.keys():
        raise ValueError("Migration source provenance cannot be overridden")
    aliases = metadata.get("legacy_source_aliases", [])
    if not isinstance(aliases, list) or any(not isinstance(p, str) or not Path(p).is_absolute() for p in aliases):
        raise ValueError("Legacy source aliases must be absolute paths")
    if source_format == "parquet":
        if role != "output" or chunked or verify_existing:
            raise ValueError("Parquet migration requires an output artifact")
        factor_name = metadata.get("legacy_factor_name")
        if factor_name is not None and (target != "main.factor_values" or not isinstance(factor_name, str) or not factor_name):
            raise ValueError("Parquet factor identity requires a factor_values table and a nonempty name")
        snapshot = parquet_file_snapshot(source)
        from pyarrow.parquet import read_schema

        schema = read_schema(next(iter(snapshot)))
        if any(not read_schema(file).equals(schema, check_metadata=False) for file in snapshot):
            raise ValueError("Parquet partitions have different schemas; declare separate artifact versions")
        if not execute:
            with _open_duckdb() as reader:
                reader.read_parquet(list(snapshot), hive_partitioning=False).create_view("_legacy_parquet")
                return {"source": str(source), "destination": str(destination), "table": table,
                        "target": target, "role": role, "schema": describe(reader, "_legacy_parquet"),
                        "files": len(snapshot), "execute": False, "source_format": source_format}
        frozen = []
        for file, checksum in snapshot.items():
            owned = freeze_artifact_file(destination, file)
            if owned.parent.name != checksum:
                raise ValueError("Parquet source changed while freezing")
            frozen.append({"source": file, "sha256": checksum, "file": str(owned)})
        if parquet_file_snapshot(source) != snapshot:
            raise ValueError("Parquet partition set changed while freezing")
        with write_store(destination) as conn:
            conn.register("_legacy_parquet", conn.read_parquet([item["file"] for item in frozen], hive_partitioning=False))
            try:
                audit = audit_relation(conn, "_legacy_parquet")
                if metadata.get("legacy_factor_name") and conn.execute(
                    "SELECT count(*) FROM _legacy_parquet WHERE factor_name IS DISTINCT FROM ?", [metadata["legacy_factor_name"]]
                ).fetchone()[0]:
                    raise ValueError("Parquet factor name differs from its declared identity")
                ref = publish_relation(conn, "_legacy_parquet", target,
                    metadata={"schema_version": "legacy-parquet-v1", **metadata, "legacy_source": str(source),
                              "legacy_table": table, "legacy_format": "parquet", "legacy_files": frozen},
                    access_class="evaluation" if target.endswith(("analysis_results", "monthly_pool_results")) else "feature")
            finally:
                conn.unregister("_legacy_parquet")
        return {"ok": True, "ref": asdict(ref), "audit": audit, "files": len(frozen), "source_format": source_format}
    if chunked and role != "input":
        raise ValueError("Chunked primary-key migration is for input tables")
    if not execute:
        with _open_duckdb(str(source), read_only=True) as conn:
            return {
                "source": str(source),
                "destination": str(destination),
                "table": table,
                "target": target,
                "role": role,
                "schema": describe(conn, source_table),
                "execute": False,
                "follow_head": follow_head,
            }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if chunked:
        return _migrate_indexed_table(source, destination, table, target, follow_head=follow_head)
    audit = None
    if verify_existing:
        # Keep large source/destination indexes out of the same DuckDB instance.
        # The physical clone already exists; verification requires no ATTACH/INSERT.
        with _open_duckdb(str(source), read_only=True) as reader:
            reader.execute("SET memory_limit='3GB'")
            reader.execute("SET threads=1")
            audit = audit_relation(reader, source_table)
    with write_store(destination) as conn:
        _set_role(conn, role)
        if audit is None:
            conn.execute("ATTACH '" + str(source).replace("'", "''") + "' AS migration_source (READ_ONLY)")
            relation = "migration_source." + source_table
            audit = audit_relation(conn, relation)
        if role == "output":
            ref = publish_relation(
                conn,
                relation,
                target,
                metadata={**metadata, "legacy_source": str(source), "legacy_table": table},
                original_file=str(source),
                access_class="evaluation"
                if target.endswith(("analysis_results", "monthly_pool_results"))
                else "feature",
            )
            return {"ok": True, "ref": asdict(ref), "audit": audit}
        version = digest(audit)
        source_id = digest({"source": str(source), "table": table, "version": version})
        old = _existing_input(conn, target, version, follow_head, source)
        physical = old or target
        if verify_existing and not _exists(conn, physical):
            raise ValueError(f"Expected cloned table is missing: {physical}")
        copied = None
        if not old and _exists(conn, physical):
            current = audit_relation(conn, table_name(physical))
            if current == audit:
                copied = current
            if current != audit:
                if verify_existing:
                    raise ValueError(f"Cloned table differs from the frozen source: {physical}")
                physical = "source_" + digest(str(source))[:16] + "." + target.split(".")[1]
                if _exists(conn, physical) and audit_relation(conn, table_name(physical)) != audit:
                    physical = "version_" + version[:16] + "." + target.split(".")[1]
        if not _exists(conn, physical):
            schema, name = physical.split(".")
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {quote(schema)}")
            source_schema, source_name = (table if "." in table else "main." + table).split(".")
            create_sql = conn.execute(
                "SELECT sql FROM duckdb_tables() WHERE database_name='migration_source' AND schema_name=? AND table_name=?",
                [source_schema, source_name],
            ).fetchone()[0]
            conn.execute(f"CREATE TABLE {table_name(physical)} " + create_sql[create_sql.index("(") :])
            conn.execute(f"INSERT INTO {table_name(physical)} SELECT * FROM {relation}")
        copied = copied or audit_relation(conn, table_name(physical))
        if copied != audit:
            raise ValueError(f"Migration verification failed for {table}")
        _register_input(conn, source_id, target, physical, source, version, audit, follow_head, table)
        return {
            "ok": True,
            "ref": asdict(DataRef("input", target, version)),
            "physical_table": physical,
            "audit": audit,
            "follow_head": follow_head,
        }


def environment_json(name: str, default="{}"):
    import os

    raw = os.environ.get(name, default)
    if raw.startswith("@sha256:"):
        _, expected, path = raw.split(":", 2)
        content = Path(path).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Environment transport checksum mismatch: {name}")
        return json.loads(content)
    return json.loads(raw)


def binding_contract(explicit: dict | None = None, *, include_market_dbs: bool = False) -> dict:
    """Read frozen bindings, with an opt-in for resolving market database IDs."""
    contract = validate_binding_contract(explicit if explicit is not None else environment_json("QUANT_DATA_BINDINGS"))
    return contract if include_market_dbs else _frozen_binding_fields(contract)


def _frozen_binding_fields(contract: dict) -> dict:
    if "market_dbs" in contract:
        return {key: value for key, value in contract.items() if key != "market_dbs"}
    return contract


def environment_value(payload: dict, directory: Path) -> str:
    from utils.local_outputs import write_json

    raw = json.dumps(payload, sort_keys=True)
    if len(raw.encode()) <= 32768:
        return raw
    path = directory.resolve() / f"data-transport-{hashlib.sha256(raw.encode()).hexdigest()}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, payload)
    content = path.read_bytes()
    if json.loads(content) != payload:
        raise ValueError("Existing data transport differs from its content identity")
    return f"@sha256:{hashlib.sha256(content).hexdigest()}:{path}"


_SNAPSHOT_ROOT_VARIABLE = "quant_snapshot_root"


def _resolve_snapshot_root(contract: dict) -> Path:
    """Validate and resolve snapshot_root for parquet_snapshot backend."""
    raw = contract.get("snapshot_root")
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw or ".." in Path(raw).parts:
        raise ValueError(f"Invalid or missing snapshot_root: {raw!r}")
    expanded = Path(raw).expanduser()
    if expanded.is_symlink():
        raise ValueError(f"snapshot_root cannot be a symlink: {raw!r}")
    resolved = expanded.resolve()
    if not resolved.is_dir():
        raise ValueError(f"snapshot_root does not exist or is not a directory: {raw!r}")
    return resolved


def _safe_snapshot_child(root: Path, relpath: str, *, allow_dir: bool = False) -> Path:
    """Resolve a relative POSIX path inside snapshot_root, rejecting traversal and symlinks."""
    if (
        not isinstance(relpath, str) or not relpath.strip() or "\x00" in relpath
        or "\\" in relpath or relpath.startswith("/") or (len(relpath) >= 2 and relpath[1] == ":")
    ):
        raise ValueError(f"Invalid snapshot relative path: {relpath!r}")
    parts = relpath.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Snapshot path contains traversal segments: {relpath!r}")
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Snapshot path cannot traverse symlinks: {relpath!r}")
    resolved = cur.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Snapshot path escapes snapshot_root: {relpath!r}")
    if not (resolved.is_dir() if allow_dir else resolved.is_file()):
        raise ValueError(f"Snapshot {'directory' if allow_dir else 'file'} missing: {relpath!r}")
    return resolved


def _is_snapshot_input_path(path: str | Path, contract: dict) -> bool:
    if contract.get("input_backend") != "parquet_snapshot":
        return False
    requested = str(Path(path).expanduser().resolve())
    if contract.get("output_db") and requested == str(Path(contract["output_db"]).expanduser().resolve()):
        if not contract.get("input_db") or requested != str(Path(contract["input_db"]).expanduser().resolve()):
            return False
    if contract.get("input_db"):
        return requested == str(Path(contract["input_db"]).expanduser().resolve())
    return requested == str(_resolve_snapshot_root(contract))


def validate_binding_contract(contract):
    """Reject retired path identities before reading or reusing frozen work."""
    if not isinstance(contract, dict):
        raise ValueError("Data bindings must be an object")
    if contract.get("sources"):
        raise ValueError(
            "Retired data binding sources are not supported; migrate the configuration "
            "to input_db/output_db and explicit table/version references"
        )
    if (backend := contract.get("input_backend")) is not None:
        if backend not in {"duckdb", "parquet_snapshot"}:
            raise ValueError(f"Unsupported input_backend: {backend!r}")
        if backend == "parquet_snapshot":
            _resolve_snapshot_root(contract)
    if "market_dbs" in contract:
        from utils.market_db.errors import MARKET_DB_PROFILE_INVALID, MarketDbProfileError
        from utils.market_db.profile import is_market_db_id

        market_dbs = contract["market_dbs"]
        if not isinstance(market_dbs, dict) or any(
            not is_market_db_id(db_id) or not isinstance(path, str) or not path.strip() or "\x00" in path
            for db_id, path in market_dbs.items()
        ):
            raise MarketDbProfileError(MARKET_DB_PROFILE_INVALID, "market_dbs must map valid db_ids to nonempty local paths")
    if "label_inputs" in contract and not isinstance(contract["label_inputs"], dict):
        raise ValueError("label_inputs must be an object")
    return contract


def resolve_connection_binding(path, contract, *, allow_labels=False):
    """Resolve only the physical stores declared by an explicit version binding."""
    contract = _frozen_binding_fields(validate_binding_contract(contract))
    strict = _is_remote_strict()
    if not contract:
        if strict:
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 forbids unbound database access: {path}; configure QUANT_DATA_BINDINGS")
        return path, contract
    requested = str(Path(path).expanduser().resolve())
    role = next((r for r in ("input", "output")
                 if contract.get(r + "_db") and str(Path(contract[r + "_db"]).expanduser().resolve()) == requested), None)
    if role is None and contract.get("input_backend") == "parquet_snapshot" and not contract.get("input_db"):
        if str(_resolve_snapshot_root(contract)) == requested:
            role = "input"
    if role is None:
        if strict:
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects unbound database path: {requested}; declare it in QUANT_DATA_BINDINGS")
        raise ValueError(
            f"Database path has no frozen binding: {requested}; "
            "migrate the configuration to input_db/output_db and explicit table/version references"
        )
    selected = contract
    if role == "output" and allow_labels:
        selected = {**selected, "outputs": {**selected.get("outputs", {}), **selected.get("evaluations", {})}}
    return contract[role + "_db"] if contract.get(role + "_db") else contract["snapshot_root"], selected


def database_exists(path, *, bindings=None) -> bool:
    """Check the declared physical store without accepting retired path aliases."""
    destination, selected = resolve_connection_binding(path, binding_contract(bindings))
    if _is_snapshot_input_path(destination, selected):
        return _resolve_snapshot_root(selected).is_dir()
    return Path(destination).expanduser().is_file()


def bound_source_path(*candidates):
    """Find a declared physical store among config-relative path candidates."""
    contract = binding_contract()
    strict = _is_remote_strict()
    known = {
        str(Path(p).expanduser().resolve())
        for p in (contract.get("input_db"), contract.get("output_db"))
        if p
    }
    if contract.get("input_backend") == "parquet_snapshot" and not contract.get("input_db"):
        known.add(str(_resolve_snapshot_root(contract)))
    if strict and (not contract or not known):
        raise PermissionError(
            "QUANT_REMOTE_STRICT=1 forbids unbound source lookup without QUANT_DATA_BINDINGS"
        )
    matched = next((p for p in candidates if str(Path(p).expanduser().resolve()) in known), None)
    if strict and matched is None:
        raise PermissionError(
            "QUANT_REMOTE_STRICT=1 rejected unbound candidate path fallback; "
            "candidate paths are not in QUANT_DATA_BINDINGS"
        )
    return matched


def _view_name(conn, alias: str) -> str:
    name = table_name(alias)
    schema = alias.split(".")[0] if "." in alias else "main"
    if schema in {"bound_input", "bound_output", "bound_store"}:
        raise ValueError("Binding alias conflicts with a reserved database name")
    if schema != "main":
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {quote(schema)}")
    return name


def _validate_output_selection_group(
    items: list[dict], resolve_fn, *, allow_extra_keys: bool = False
) -> list[tuple[DataRef, dict, list[str] | None]]:
    """Shared validation for DuckDB and Parquet snapshot output factor/schema selections."""
    if not items:
        raise ValueError("An output binding cannot be empty")
    selected, claimed, shape = [], set(), None
    for item in items:
        raw_ref = item.get("ref", item)
        ref = _extract_input_ref(raw_ref) if allow_extra_keys else DataRef(**raw_ref)
        artifact = resolve_fn(ref, item)
        if artifact["access_class"] in {"document", "attachment"}:
            raise ValueError("Documents and attachments are not numerical table bindings")
        names = item.get("factor_names") if "ref" in item else None
        if names is not None:
            if not isinstance(names, list) or not names or any(not isinstance(x, str) or not x for x in names):
                raise ValueError("factor_names must be a nonempty list of names")
            if len(set(names)) != len(names) or claimed.intersection(names):
                raise ValueError("A factor cannot select multiple artifact versions in one binding")
            if "factor_name" not in {column[0] for column in json.loads(artifact["schema_json"])}:
                raise ValueError("Artifact has no factor_name column")
            claimed.update(names)
        elif len(items) > 1:
            raise ValueError("Multiple artifact versions require explicit disjoint factor_names")
        current = (artifact["table"], artifact["schema_json"])
        if shape is not None and shape != current:
            raise ValueError("A binding cannot implicitly combine different tables or schemas")
        shape = current
        selected.append((ref, artifact, names))
    return selected


def _output_selections(conn, raw, *, allow_labels: bool):
    """One alias may combine disjoint, explicitly named factors from frozen versions."""
    items = raw if isinstance(raw, list) else [raw]
    return [
        (ref, artifact["storage_table"], names)
        for ref, artifact, names in _validate_output_selection_group(
            items, lambda ref, _: resolve_artifact(conn, ref, allow_labels=allow_labels)
        )
    ]


def resolve_database_config(config: dict, *, bindings: dict | None = None) -> dict:
    """Resolve legacy path aliases once at the execution entry point."""
    from copy import deepcopy

    contract = binding_contract(bindings)
    if not contract or (
        contract.get("input_backend") == "parquet_snapshot"
        and not contract.get("input_db")
        and not contract.get("inputs")
    ):
        return config
    if not contract.get("input_db") or not contract.get("output_db"):
        raise ValueError("A data binding contract requires input_db and output_db")
    resolved = deepcopy(config)
    database = resolved.setdefault("database", {})
    if any(name in database for name in ("price_db", "factor_db", "local_db", "all_a_db")):
        for name, role in (
            ("price_db", "input"),
            ("all_a_db", "input"),
            ("factor_db", "output"),
            ("local_db", "output"),
        ):
            if name in database and not (name == "local_db" and database[name].get("isolated")):
                database[name]["duckdb_path"] = contract[role + "_db"]
    else:
        database["duckdb_path"] = contract["input_db"]
        database["db_backend"] = "duckdb"
    if "results_database" in resolved:
        resolved["results_database"].update(duckdb_path=contract["output_db"], db_backend="duckdb")
    resolved["data_bindings"] = contract
    return resolved


def input_catalog_name(source):
    """Persistent input views bind their catalog explicitly, including when attached."""
    columns = source.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema='meta' AND table_name='store'"
    ).fetchall()
    if ("catalog_name",) in columns:
        row = source.execute("SELECT catalog_name FROM meta.store").fetchone()
        if row and row[0]:
            return row[0]
    return source.execute("SELECT current_database()").fetchone()[0]


def read_frozen_attachment(path, content_hash, *, bindings=None):
    """Resolve the exact recorded file content after a working source has changed."""
    contract = binding_contract(bindings)
    strict = _is_remote_strict()
    staging = _capture_staging_path()
    allowed_roots: list[Path] = []
    stores: list[Path] = []
    if contract.get("output_db"):
        out_p = Path(contract["output_db"]).expanduser().resolve()
        allowed_roots.append(out_p.parent / "artifacts")
        if out_p.is_file():
            stores.append(out_p)
    if staging is not None:
        allowed_roots.append(staging.parent / "artifacts")
        if staging.is_file():
            stores.append(staging)
    if strict and not allowed_roots:
        raise PermissionError("QUANT_REMOTE_STRICT=1 requires bound output_db or QUANT_OUTPUT_CAPTURE to read attachments")
    req = Path(path).expanduser()
    if req.is_file():
        res_req = req.resolve()
        if not strict or any(res_req.is_relative_to(r) for r in allowed_roots):
            body = res_req.read_bytes()
            if hashlib.sha256(body).hexdigest() == content_hash:
                return body
    for db_p in stores:
        _reject_sqlite_file(db_p)
        with _open_duckdb(str(db_p), read_only=True) as conn:
            rows = conn.execute(
                "SELECT DISTINCT original_file FROM meta.artifacts WHERE access_class='attachment' AND content_hash=?",
                [content_hash],
            ).fetchall()
        for (frozen,) in rows:
            if not frozen:
                continue
            cand = Path(frozen)
            if not cand.is_file():
                relocated = db_p.parent / "artifacts" / content_hash / cand.name
                if relocated.is_file():
                    cand = relocated
            if cand.is_file():
                res_cand = cand.resolve()
                if not strict or any(res_cand.is_relative_to(r) for r in allowed_roots):
                    body = res_cand.read_bytes()
                    if hashlib.sha256(body).hexdigest() == content_hash:
                        return body
    if strict and req.is_file():
        raise PermissionError(f"QUANT_REMOTE_STRICT=1 forbids reading unbound attachment path: {path}")
    raise ValueError(f"Frozen attachment with the recorded hash is unavailable: {path}")


_FROZEN_INPUT_PATH_VARIABLE = "quant_frozen_input_path"


def _sql_parquet_read(files: list[Path]) -> str:
    literals = ", ".join("'" + str(f).replace("'", "''") + "'" for f in files)
    return f"read_parquet([{literals}], hive_partitioning=false)"


def _load_snapshot_manifest(snapshot_root: Path) -> dict:
    manifest_file = snapshot_root / "manifest.json"
    if not manifest_file.exists() and not manifest_file.is_symlink():
        return {}
    _safe_snapshot_child(snapshot_root, "manifest.json")
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Snapshot manifest.json must be a JSON object")
    for entry in data.get("files", []):
        if isinstance(entry, dict) and "relpath" in entry:
            _safe_snapshot_child(snapshot_root, entry["relpath"])
    return data


def _extract_input_ref(raw: dict) -> DataRef:
    if not isinstance(raw, dict):
        raise ValueError("Input binding must be a mapping")
    return DataRef(**{k: raw[k] for k in ("role", "table", "version") if k in raw})


def _resolve_snapshot_entry_files(snapshot_root: Path, obj: dict) -> list[Path] | None:
    if isinstance(obj.get("files"), list) and obj["files"]:
        return [_safe_snapshot_child(snapshot_root, str(p)) for p in obj["files"]]
    rel = obj.get("relpath") or obj.get("parquet_path")
    if not isinstance(rel, str) or not rel.strip():
        return None
    if (snapshot_root / rel).is_dir():
        directory = _safe_snapshot_child(snapshot_root, rel, allow_dir=True)
        files = sorted(p for p in directory.rglob("*.parquet") if not p.name.startswith("._") and not p.is_symlink())
        for f in files:
            if not f.resolve(strict=False).is_relative_to(snapshot_root):
                raise ValueError(f"Snapshot file escapes snapshot_root: {f}")
        if files:
            return files
    return [_safe_snapshot_child(snapshot_root, rel)]


def _validate_snapshot_partition_role(
    role: str, *, expected_role: str, allow_labels: bool,
) -> None:
    if expected_role == "input":
        if role == "label":
            if not allow_labels:
                raise PermissionError("Snapshot label partitions require allow_labels=True")
            return
        if role == "output":
            raise ValueError("Output tables require exact artifact bindings through connect_output")
        if role not in {"data", "input", "static"}:
            raise ValueError(f"Unsupported snapshot partition role {role!r} for input binding")
        return
    if role == "label" and not allow_labels:
        raise PermissionError("Labels and evaluations require the protocol-authorized evaluation context")
    if role not in {"output", "data", "label"}:
        raise ValueError(f"Unsupported snapshot partition role {role!r} for output binding")


def _validate_manifest_file_roles(
    snapshot_root: Path, manifest: dict, files: list[Path], names: list[str], *,
    ref: DataRef, alias: str, raw_binding: dict, explicit_roles: set[str] | None = None,
    expected_role: str, allow_labels: bool, required_role: str | None = None,
) -> None:
    resolved_set = {f.resolve(strict=False) for f in files}
    name_set = set(names)
    matched_roles: set[str] = set(explicit_roles or ())
    if "partition_role" in raw_binding:
        matched_roles.add(str(raw_binding["partition_role"]))
    tables_map = manifest.get("tables") if isinstance(manifest.get("tables"), dict) else {}
    for t_key, t_entry in tables_map.items():
        if not isinstance(t_entry, dict):
            continue
        entry_files = _resolve_snapshot_entry_files(snapshot_root, t_entry) or []
        entry_resolved = {f.resolve(strict=False) for f in entry_files}
        overlaps = bool(resolved_set & entry_resolved)
        name_hit = t_key in name_set or t_entry.get("table") in name_set
        if overlaps or (name_hit and ("version" not in t_entry or t_entry["version"] == ref.version)):
            if "role" in t_entry:
                matched_roles.add(str(t_entry["role"]))
    for f_entry in manifest.get("files", []):
        if not isinstance(f_entry, dict):
            continue
        entry_files = _resolve_snapshot_entry_files(snapshot_root, f_entry) or []
        entry_resolved = {f.resolve(strict=False) for f in entry_files}
        overlaps = bool(resolved_set & entry_resolved)
        name_hit = f_entry.get("table") in name_set and ("version" not in f_entry or f_entry["version"] == ref.version)
        if overlaps or name_hit:
            if "role" in f_entry:
                matched_roles.add(str(f_entry["role"]))
    if not matched_roles:
        matched_roles = {"data"}
    for role in sorted(matched_roles):
        _validate_snapshot_partition_role(role, expected_role=expected_role, allow_labels=allow_labels)
    if len(matched_roles) > 1:
        raise ValueError(f"Conflicting snapshot partition roles for {alias}: {sorted(matched_roles)}")
    if required_role is not None and matched_roles != {required_role}:
        raise PermissionError(
            f"Snapshot label override for {alias!r} requires partition role {required_role!r}, got {sorted(matched_roles)}"
        )


def _resolve_snapshot_table_files(
    snapshot_root: Path, manifest: dict, alias: str, ref: DataRef, raw_binding: dict,
    *, expected_role: str = "input", allow_labels: bool = False, required_role: str | None = None,
) -> list[Path]:
    target = ref.table if "." in ref.table else "main." + ref.table
    schema, bare = target.split(".", 1)
    names = [target, *([bare] if schema == "main" else [])] if required_role is not None else [alias, target, *([bare] if schema == "main" else [])]
    if "partition_role" in raw_binding:
        _validate_snapshot_partition_role(str(raw_binding["partition_role"]), expected_role=expected_role, allow_labels=allow_labels)
    if direct := _resolve_snapshot_entry_files(snapshot_root, raw_binding):
        _validate_manifest_file_roles(
            snapshot_root, manifest, direct, names, ref=ref, alias=alias, raw_binding=raw_binding,
            expected_role=expected_role, allow_labels=allow_labels, required_role=required_role,
        )
        return direct
    tables_map = manifest.get("tables") if isinstance(manifest.get("tables"), dict) else {}
    for key in names:
        if isinstance(entry := tables_map.get(key), dict):
            entry_roles = {str(entry["role"])} if "role" in entry else set()
            if "version" in entry and entry["version"] != ref.version:
                raise ValueError(f"Input version missing or ambiguous: {ref}")
            if found := _resolve_snapshot_entry_files(snapshot_root, entry):
                _validate_manifest_file_roles(
                    snapshot_root, manifest, found, names, ref=ref, alias=alias, raw_binding=raw_binding,
                    explicit_roles=entry_roles, expected_role=expected_role, allow_labels=allow_labels,
                    required_role=required_role,
                )
                return found
    name_set, matched, entry_roles, mismatch = set(names), [], set(), False
    for entry in manifest.get("files", []):
        if isinstance(entry, dict) and entry.get("table") in name_set:
            if "version" in entry and entry["version"] != ref.version:
                mismatch = True
                continue
            if "role" in entry:
                entry_roles.add(str(entry["role"]))
            if found := _resolve_snapshot_entry_files(snapshot_root, entry):
                matched.extend(found)
    if matched:
        deduped = list(dict.fromkeys(matched))
        _validate_manifest_file_roles(
            snapshot_root, manifest, deduped, names, ref=ref, alias=alias, raw_binding=raw_binding,
            explicit_roles=entry_roles, expected_role=expected_role, allow_labels=allow_labels,
            required_role=required_role,
        )
        return deduped
    if entry_roles:
        for role in sorted(entry_roles):
            _validate_snapshot_partition_role(role, expected_role=expected_role, allow_labels=allow_labels)
    if mismatch:
        raise ValueError(f"Input version missing or ambiguous: {ref}")
    # Versioned directory/file lookup only; never fall back to scanning an unversioned table dir.
    versioned = [f"{schema}/{bare}/{ref.version}", f"tables/{target}/{ref.version}"]
    if schema == "main":
        versioned.extend([f"{bare}/{ref.version}", f"tables/{bare}/{ref.version}"])
    for rel in [*[f"{v}.parquet" for v in versioned], *versioned]:
        cand = snapshot_root / rel
        if (cand.exists() or cand.is_symlink()) and (found := _resolve_snapshot_entry_files(snapshot_root, {"relpath": rel})):
            _validate_manifest_file_roles(
                snapshot_root, manifest, found, names, ref=ref, alias=alias, raw_binding=raw_binding,
                expected_role=expected_role, allow_labels=allow_labels, required_role=required_role,
            )
            return found
    raise ValueError(f"Input version missing or ambiguous: {ref}")


_PIT_META_TABLES = (
    ("input_batches", "(batch_id VARCHAR, target_table VARCHAR, metadata_json VARCHAR, source_audit_json VARCHAR, result_json VARCHAR, PRIMARY KEY(batch_id, target_table))",
     ("batch_id", "target_table", "metadata_json", "source_audit_json", "result_json")),
    ("input_heads", "(target_table VARCHAR PRIMARY KEY, version VARCHAR NOT NULL)", ("target_table", "version")),
    ("input_keys", "(target_table VARCHAR PRIMARY KEY, columns_json VARCHAR NOT NULL)", ("target_table", "columns_json")),
)


def _snapshot_meta_files(snapshot_root: Path, manifest: dict) -> dict[str, Path]:
    meta_files = {
        e["table"]: _safe_snapshot_child(snapshot_root, e["relpath"])
        for e in manifest.get("files", [])
        if isinstance(e, dict) and isinstance(e.get("table"), str) and e["table"].startswith("meta.")
    }
    if (meta_dir := snapshot_root / "meta").is_dir() and not meta_dir.is_symlink():
        for pq in sorted(meta_dir.glob("*.parquet")):
            if not pq.name.startswith("._"):
                meta_files.setdefault(f"meta.{pq.stem}", _safe_snapshot_child(snapshot_root, f"meta/{pq.name}"))
    return meta_files


def _populate_snapshot_metadata(
    conn, snapshot_root: Path, manifest: dict, refs: dict, bound_entries: list[tuple[str, DataRef, list[Path]]], meta_files: dict[str, Path],
    *, label_override_aliases: frozenset[str] = frozenset(),
) -> None:
    _catalog(conn)
    _set_role(conn, "input")
    conn.execute("ALTER TABLE meta.store ADD COLUMN IF NOT EXISTS catalog_name VARCHAR")
    conn.execute("UPDATE meta.store SET catalog_name='memory'")
    has_datasets_pq = "meta.datasets" in meta_files
    if has_datasets_pq:
        conn.execute(f"INSERT INTO meta.datasets SELECT * FROM {_sql_parquet_read([meta_files['meta.datasets']])} ON CONFLICT DO NOTHING")
    for alias, ref, files in bound_entries:
        target = ref.table if "." in ref.table else "main." + ref.table
        alias_fq = alias if "." in alias else "main." + alias
        rows = conn.execute("SELECT DISTINCT physical_table FROM meta.datasets WHERE target_table=? AND version=?", [target, ref.version]).fetchall()
        if has_datasets_pq and len(rows) != 1 and not (not rows and alias in label_override_aliases):
            raise ValueError(f"Input version missing or ambiguous: {ref}")
        if not rows:
            tables_map = manifest.get("tables", {})
            audit_meta = tables_map.get(alias, {}).get("audit") or tables_map.get(target, {}).get("audit") or tables_map.get(target.split(".", 1)[-1], {}).get("audit") or {}
            _register_input(conn, digest({"snapshot_root": str(snapshot_root), "alias": alias, "target": target, "version": ref.version}),
                            target, alias_fq, str(files[0].relative_to(snapshot_root).as_posix()), ref.version, audit_meta, True, target)
        else:
            for (phys,) in rows:
                if phys and phys != alias_fq and not _exists(conn, phys):
                    conn.execute(f"CREATE VIEW IF NOT EXISTS {_view_name(conn, phys)} AS SELECT * FROM {_view_name(conn, alias)}")
    generation = manifest.get("content_sha256") or manifest.get("snapshot_id") or digest({"snapshot_root": str(snapshot_root), "inputs": refs})
    conn.execute("CREATE TABLE IF NOT EXISTS meta.cache_revision (singleton BOOLEAN PRIMARY KEY CHECK(singleton), generation VARCHAR NOT NULL)")
    conn.execute("INSERT OR REPLACE INTO meta.cache_revision VALUES (TRUE, ?)", [generation])
    for tbl_name, pq_path in meta_files.items():
        if tbl_name not in {"meta.datasets", "meta.store", "meta.cache_revision", "meta.artifacts"}:
            dest = "main.market_db_profile" if tbl_name == "meta.market_db_profile" else tbl_name
            conn.execute(f"CREATE TABLE IF NOT EXISTS {table_name(dest)} AS SELECT * FROM {_sql_parquet_read([pq_path])}")
    if (snapshot_root / "market_db_profile.parquet").is_file() or (snapshot_root / "market_db_profile.parquet").is_symlink():
        prof = _safe_snapshot_child(snapshot_root, "market_db_profile.parquet")
        if not _exists(conn, "main.market_db_profile"):
            conn.execute(f"CREATE TABLE main.market_db_profile AS SELECT * FROM {_sql_parquet_read([prof])}")
    if isinstance(pit := manifest.get("pit_metadata"), dict) and pit:
        conn.execute("CREATE TABLE IF NOT EXISTS meta.pit_metadata (key VARCHAR PRIMARY KEY, value_json VARCHAR NOT NULL)")
        conn.executemany("INSERT OR REPLACE INTO meta.pit_metadata VALUES (?, ?)", [(str(k), canonical(v)) for k, v in pit.items()])
        for key, cols_ddl, cols in _PIT_META_TABLES:
            if isinstance(items := pit.get(key), list) and not _exists(conn, f"meta.{key}"):
                conn.execute(f"CREATE TABLE IF NOT EXISTS meta.{key} {cols_ddl}")
                ph = ", ".join("?" for _ in cols)
                for row in items:
                    if isinstance(row, dict) and all(c in row for c in cols):
                        conn.execute(f"INSERT INTO meta.{key} VALUES ({ph}) ON CONFLICT DO NOTHING",
                                     [canonical(row[c]) if isinstance(row[c], (dict, list)) else row[c] for c in cols])


def _connect_parquet_snapshot_input(contract: dict, *, allow_labels: bool = False):
    snapshot_root, refs = _resolve_snapshot_root(contract), contract.get("inputs", {})
    if not refs:
        raise ValueError("Bound input reads require exact table versions")
    manifest = _load_snapshot_manifest(snapshot_root)
    meta_files = _snapshot_meta_files(snapshot_root, manifest)
    label_overrides = contract.get("label_inputs") or {} if allow_labels else {}
    bound_entries, label_override_aliases = [], set()
    for alias, orig_raw in refs.items():
        bare = alias.split(".", 1)[1] if "." in alias else alias
        fq = alias if "." in alias else f"main.{alias}"
        lbl_raw = label_overrides.get(alias) or label_overrides.get(fq) or label_overrides.get(bare)
        eff_raw = lbl_raw if lbl_raw is not None else orig_raw
        req_role = "label" if lbl_raw is not None else None
        if lbl_raw is not None:
            label_override_aliases.add(alias)
        ref = _extract_input_ref(eff_raw)
        if ref.role != "input":
            raise ValueError("Input connection cannot bind output artifacts")
        bound_entries.append((
            alias, ref,
            _resolve_snapshot_table_files(
                snapshot_root, manifest, alias, ref, eff_raw,
                expected_role="input", allow_labels=allow_labels, required_role=req_role,
            ),
        ))
    conn = _open_duckdb()
    try:
        _configure_resources(conn)
        if "meta.store" in meta_files:
            roles = [r[0] for r in conn.execute(f"SELECT role FROM {_sql_parquet_read([meta_files['meta.store']])}").fetchall()]
            if "output" in roles:
                raise ValueError("Output tables require exact artifact bindings through connect_output")
        for alias, _, files in bound_entries:
            kind = "TABLE" if alias in {"market_db_profile", "main.market_db_profile"} else "VIEW"
            conn.execute(f"CREATE {kind} {_view_name(conn, alias)} AS SELECT * FROM {_sql_parquet_read(files)}")
        _populate_snapshot_metadata(
            conn, snapshot_root, manifest, refs, bound_entries, meta_files,
            label_override_aliases=frozenset(label_override_aliases),
        )
        conn.execute(f"SET VARIABLE {_SNAPSHOT_ROOT_VARIABLE} = ?", [str(snapshot_root)])
        return conn
    except BaseException:
        conn.close()
        raise


def _effective_access_class(target: str, declared: str | None = None) -> str:
    if declared is not None and declared not in {"feature", "label", "evaluation", "document", "attachment"}:
        raise ValueError("Unknown artifact access class")
    if target.startswith("regime.") and target.split(".")[1] in {"targets", "observations", "predictions"}:
        required = "label"
    elif target.startswith(("backtest.", "alignment.")) or target in {"graph.evaluation_rows", "graph.daily_ic", "graph.research_daily"}:
        required = "evaluation"
    else:
        required = declared or "feature"
    if declared is not None and declared != required and required in {"label", "evaluation"}:
        raise ValueError(f"Conflicting access_class {declared!r} for restricted table {target}")
    return required


def _connect_parquet_snapshot_output(contract: dict, *, allow_labels: bool = False):
    snapshot_root, refs = _resolve_snapshot_root(contract), contract.get("outputs", {})
    if not refs:
        raise ValueError("Versioned output reads require exact artifact references")
    manifest = _load_snapshot_manifest(snapshot_root)
    meta_files = _snapshot_meta_files(snapshot_root, manifest)
    tables_meta = manifest.get("tables") if isinstance(manifest.get("tables"), dict) else {}
    conn = _open_duckdb()
    try:
        _configure_resources(conn)
        catalog: dict[str, dict] | None = None
        if "meta.artifacts" in meta_files:
            rows = conn.execute(
                f"SELECT artifact_id, target_table, schema_json, access_class FROM {_sql_parquet_read([meta_files['meta.artifacts']])}"
            ).fetchall()
            catalog = {aid: {"table": tbl, "schema_json": sjson, "access_class": ac} for aid, tbl, sjson, ac in rows}

        def resolve_snapshot_item(alias: str, ref: DataRef, item: dict) -> dict:
            if ref.role != "output":
                raise ValueError("Expected an output reference")
            target = ref.table if "." in ref.table else "main." + ref.table
            files = _resolve_snapshot_table_files(snapshot_root, manifest, alias, ref, item if isinstance(item, dict) else {}, expected_role="output", allow_labels=allow_labels)
            cols = describe(conn, _sql_parquet_read(files))
            has_aid = any(name == "_artifact_id" for name, _ in cols)
            pq_schema = canonical([[n, t] for n, t in cols if n != "_artifact_id"])
            if catalog is not None:
                art = catalog.get(ref.version)
                if art is None or art["table"] != target:
                    raise ValueError("Published artifact reference does not exist")
                expected_schema = canonical(json.loads(art["schema_json"]))
                if pq_schema != expected_schema:
                    raise ValueError(
                        f"Snapshot parquet schema mismatch for {target} ({ref.version}): "
                        f"actual {pq_schema} != catalog {expected_schema}"
                    )
                access_class = _effective_access_class(target, art["access_class"])
                schema_json = expected_schema
            else:
                meta_entry = tables_meta.get(alias) or tables_meta.get(target) or {}
                declared_tbl = meta_entry.get("table") if isinstance(meta_entry, dict) else None
                if declared_tbl and (declared_tbl if "." in declared_tbl else "main." + declared_tbl) != target:
                    raise ValueError(f"Snapshot manifest table mismatch for {alias}: {declared_tbl} != {target}")
                declared_ac = meta_entry.get("access_class") if isinstance(meta_entry, dict) else None
                access_class = _effective_access_class(target, declared_ac)
                schema_json = pq_schema
            if access_class in {"label", "evaluation"} and not allow_labels:
                raise PermissionError("Labels and evaluations require the protocol-authorized evaluation context")
            return {"table": target, "schema_json": schema_json, "access_class": access_class, "files": files, "has_artifact_id": has_aid}

        for alias, raw in refs.items():
            items = raw if isinstance(raw, list) else [raw]
            selected = _validate_output_selection_group(
                items, lambda ref, item, _a=alias: resolve_snapshot_item(_a, ref, item), allow_extra_keys=True
            )
            queries = []
            for ref, info, names in selected:
                proj = "* EXCLUDE (_artifact_id)" if info["has_artifact_id"] else "*"
                conds = [f"_artifact_id='{ref.version.replace(chr(39), chr(39)*2)}'"] if info["has_artifact_id"] else []
                if names is not None:
                    vals = ",".join("'" + n.replace("'", "''") + "'" for n in names)
                    conds.append(f"factor_name IN ({vals})")
                where = (" WHERE " + " AND ".join(conds)) if conds else ""
                queries.append(f"SELECT {proj} FROM {_sql_parquet_read(info['files'])}{where}")
            conn.execute(f"CREATE VIEW {_view_name(conn, alias)} AS " + " UNION ALL ".join(queries))
        return conn
    except BaseException:
        conn.close()
        raise


def connect_input(path: str | Path, *, bindings: dict | None = None, allow_labels: bool = False):
    """Legacy explicit paths replay unchanged; bound inputs expose exact versions."""
    check_side_channel_db_guard()
    contract = binding_contract(bindings)
    path, contract = resolve_connection_binding(path, contract, allow_labels=allow_labels)
    if contract.get("input_backend") == "parquet_snapshot":
        if contract.get("output_db") and Path(path).expanduser().resolve() == Path(contract["output_db"]).expanduser().resolve():
            if not contract.get("input_db") or Path(path).expanduser().resolve() != Path(contract["input_db"]).expanduser().resolve():
                raise ValueError("Output tables require exact artifact bindings through connect_output")
        return _connect_parquet_snapshot_input(contract, allow_labels=allow_labels)
    _reject_sqlite_file(path)
    source = _open_duckdb(str(path), read_only=True)
    try:
        _configure_resources(source)
        has_role = source.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='store'"
        ).fetchone()[0]
        if has_role and source.execute("SELECT role FROM meta.store").fetchone() == ("output",):
            raise ValueError("Output tables require exact artifact bindings through connect_output")
        if not contract.get("input_db") or Path(path).resolve() != Path(contract["input_db"]).resolve():
            if _is_remote_strict():
                raise PermissionError("QUANT_REMOTE_STRICT=1 requires an explicit input_db binding")
            return source
        refs = contract.get("inputs", {})
        if not refs:
            raise ValueError("Bound input reads require exact table versions")
        catalog = input_catalog_name(source)
        physical = {}
        for alias, raw in refs.items():
            ref = DataRef(**raw)
            if ref.role != "input":
                raise ValueError("Input connection cannot bind output artifacts")
            rows = source.execute(
                "SELECT DISTINCT physical_table FROM meta.datasets WHERE target_table=? AND version=?",
                [ref.table if "." in ref.table else "main." + ref.table, ref.version],
            ).fetchall()
            if len(rows) != 1:
                raise ValueError(f"Input version missing or ambiguous: {ref}")
            physical[alias] = rows[0][0]
    except BaseException:
        source.close()
        raise
    source.close()
    conn = _open_duckdb()
    try:
        _configure_resources(conn)
        physical_path = str(Path(path).resolve())
        literal = "'" + physical_path.replace("'", "''") + "'"
        conn.execute(f"ATTACH {literal} AS {quote(catalog)} (READ_ONLY)")
        for alias, table in physical.items():
            conn.execute(f"CREATE VIEW {_view_name(conn, alias)} AS SELECT * FROM {quote(catalog)}.{table_name(table)}")
        conn.execute(f"SET VARIABLE {_FROZEN_INPUT_PATH_VARIABLE} = ?", [physical_path])
        return conn
    except BaseException:
        conn.close()
        raise


def connect_output(path: str | Path, *, bindings: dict | None = None, allow_labels: bool = False):
    """Expose only explicitly frozen artifacts, with their original column shape."""
    check_side_channel_db_guard()
    contract = binding_contract(bindings)
    path, contract = resolve_connection_binding(path, contract, allow_labels=allow_labels)
    if (
        contract.get("input_backend") == "parquet_snapshot"
        and not Path(path).expanduser().is_file()
        and contract.get("outputs")
    ):
        return _connect_parquet_snapshot_output(contract, allow_labels=allow_labels)
    _reject_sqlite_file(path)
    source = _open_duckdb(str(path), read_only=True)
    try:
        _configure_resources(source)
        has_catalog = bool(
            source.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='artifacts'"
            ).fetchone()[0]
        )
        if not has_catalog:
            if _is_remote_strict() and (
                not contract.get("output_db")
                or Path(path).resolve() != Path(contract["output_db"]).resolve()
            ):
                raise PermissionError("QUANT_REMOTE_STRICT=1 requires an explicit output_db binding")
            return source
        if not contract.get("output_db") or Path(path).resolve() != Path(contract["output_db"]).resolve():
            raise ValueError("Versioned output reads require an explicit output_db binding")
        refs = contract.get("outputs", {})
        if not refs:
            raise ValueError("Versioned output reads require exact artifact references")
        selections = {
            alias: _output_selections(source, raw, allow_labels=allow_labels)
            for alias, raw in refs.items()
        }
    except BaseException:
        source.close()
        raise
    source.close()
    conn = _open_duckdb()
    try:
        _configure_resources(conn)
        literal_path = "'" + str(Path(path).resolve()).replace("'", "''") + "'"
        conn.execute(f"ATTACH {literal_path} AS bound_output (READ_ONLY)")
        for alias, parts in selections.items():
            queries = []
            for ref, physical, names in parts:
                literal = "'" + ref.version.replace("'", "''") + "'"
                sql = f"SELECT * EXCLUDE (_artifact_id) FROM bound_output.{table_name(physical)} WHERE _artifact_id={literal}"
                if names is not None:
                    values = ",".join("'" + name.replace("'", "''") + "'" for name in names)
                    sql += f" AND factor_name IN ({values})"
                queries.append(sql)
            conn.execute(f"CREATE VIEW {_view_name(conn, alias)} AS " + " UNION ALL ".join(queries))
        return conn
    except BaseException:
        conn.close()
        raise


def bind_input_source(connection, source, tables, namespace, *, bindings=None, allow_labels: bool = False):
    """Add source-specific aliases to an existing bound input connection."""
    path, selected = resolve_connection_binding(source, binding_contract(bindings), allow_labels=allow_labels)
    if selected.get("input_backend") == "parquet_snapshot" and _is_snapshot_input_path(path, selected):
        snapshot_root = _resolve_snapshot_root(selected)
        active_root = connection.execute(f"SELECT getvariable('{_SNAPSHOT_ROOT_VARIABLE}')").fetchone()[0]
        if active_root != str(snapshot_root):
            raise ValueError("Frozen input database is not attached exactly once")
        manifest = _load_snapshot_manifest(snapshot_root)
        snapshot_selections: list[tuple[str, list[Path]]] = []
        for table in tables:
            raw = selected.get("inputs", {}).get(table)
            if raw is None:
                raise ValueError(f"Source table is not bound: {table}")
            ref = _extract_input_ref(raw)
            if ref.role != "input":
                raise ValueError("Source aliases cannot expose output artifacts")
            files = _resolve_snapshot_table_files(
                snapshot_root, manifest, table, ref, raw, expected_role="input", allow_labels=allow_labels,
            )
            snapshot_selections.append((table, files))
        for table, files in snapshot_selections:
            alias = _view_name(connection, namespace + "." + table)
            connection.execute(f"CREATE OR REPLACE VIEW {alias} AS SELECT * FROM {_sql_parquet_read(files)}")
        return
    if not selected or not selected.get("input_db") or Path(path).resolve() != Path(selected["input_db"]).resolve():
        raise ValueError("Source aliases require a frozen input binding")
    catalogs = [name for _, name, file in connection.execute("PRAGMA database_list").fetchall()
                if file and Path(file).resolve() == Path(path).resolve()]
    if len(catalogs) != 1:
        raise ValueError("Frozen input database is not attached exactly once")
    catalog = quote(catalogs[0])
    selections = []
    for table in tables:
        raw = selected.get("inputs", {}).get(table)
        if raw is None:
            raise ValueError(f"Source table is not bound: {table}")
        ref = DataRef(**raw)
        if ref.role != "input":
            raise ValueError("Source aliases cannot expose output artifacts")
        rows = connection.execute(
            f"SELECT DISTINCT physical_table FROM {catalog}.meta.datasets WHERE target_table=? AND version=?",
            [ref.table if "." in ref.table else "main." + ref.table, ref.version],
        ).fetchall()
        if len(rows) != 1:
            raise ValueError(f"Input version missing or ambiguous: {ref}")
        selections.append((table, rows[0][0]))
    for table, physical in selections:
        alias = _view_name(connection, namespace + "." + table)
        connection.execute(f"CREATE OR REPLACE VIEW {alias} AS SELECT * FROM {catalog}.{table_name(physical)}")


def connect_read_only(path: str | Path, *, bindings: dict | None = None, allow_labels: bool = False):
    check_side_channel_db_guard()
    contract = binding_contract(bindings)
    path, contract = resolve_connection_binding(path, contract, allow_labels=allow_labels)
    if contract.get("output_db") and Path(path).resolve() == Path(contract["output_db"]).resolve():
        return connect_output(path, bindings=contract, allow_labels=allow_labels)
    return connect_input(path, bindings=contract, allow_labels=allow_labels)


def output_context(explicit: dict | None = None) -> dict:

    context = explicit if explicit is not None else environment_json("QUANT_OUTPUT_CONTEXT")
    if context and not context.get("legacy_source"):
        required = {"pool_id", "source_hash", "config_hash", "input_versions", "created_at"}
        if (not (context.get("run_id") or context.get("build_id"))
                or not required.issubset(context) or any(context[key] is None for key in required)):
            raise ValueError("Output context must freeze run/build, pool, source, config, inputs and created_at")
    return context


def _collect_strict_roots(raw_roots: list[str | Path], *, label: str) -> list[Path]:
    resolved: list[Path] = []
    for raw in raw_roots:
        if not isinstance(raw, (str, Path)) or not str(raw).strip() or "\x00" in str(raw):
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 invalid {label} root: {raw!r}")
        p = Path(raw).expanduser()
        if p.is_symlink():
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink {label} root: {raw!r}")
        resolved.append(p.resolve(strict=False))
    return resolved


def _assert_under_authorized_root(raw_target: Path, resolved_target: Path, roots: list[Path], *, label: str) -> None:
    if raw_target.is_symlink():
        raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink {label}: {raw_target}")
    for root in roots:
        if resolved_target.is_relative_to(root):
            cur = root
            for part in resolved_target.relative_to(root).parts:
                cur = cur / part
                if cur.is_symlink():
                    raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink traversal in {label}: {cur}")
            return
    raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects unauthorized {label}: {raw_target}")


def _authorize_strict_source_file(file: str | Path, *, staging: Path | None = None, contract: dict | None = None) -> None:
    contract = binding_contract() if contract is None else contract
    raw_roots: list[str | Path] = []
    if out_dir := os.environ.get("QUANT_REMOTE_OUTPUT_DIR", "").strip():
        raw_roots.append(out_dir)
    if raw_cap_env := os.environ.get("QUANT_OUTPUT_CAPTURE", "").strip():
        raw_cap = Path(raw_cap_env).expanduser()
        if raw_cap.is_symlink() or raw_cap.parent.is_symlink():
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink QUANT_OUTPUT_CAPTURE: {raw_cap_env!r}")
        raw_roots.append(raw_cap.parent)
    elif staging is not None:
        if staging.is_symlink() or staging.parent.is_symlink():
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink staging root: {staging}")
        raw_roots.append(staging.parent)
    if raw_out_val := contract.get("output_db"):
        if not isinstance(raw_out_val, (str, Path)) or not str(raw_out_val).strip() or "\x00" in str(raw_out_val):
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 invalid output_db root: {raw_out_val!r}")
        raw_out = Path(raw_out_val).expanduser()
        if raw_out.is_symlink() or raw_out.parent.is_symlink():
            raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink output_db root: {raw_out_val!r}")
        raw_roots.append(raw_out.parent / "artifacts")
    if isinstance(extra := contract.get("artifact_roots"), (list, tuple)):
        raw_roots.extend(extra)
    roots = _collect_strict_roots(raw_roots, label="artifact")
    if not roots:
        raise PermissionError("QUANT_REMOTE_STRICT=1 requires an authorized artifact root")
    raw_src = Path(file).expanduser()
    if raw_src.is_symlink():
        raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink artifact source: {file}")
    _assert_under_authorized_root(raw_src, raw_src.resolve(strict=True), roots, label="artifact source")


def _authorize_strict_staging_db(raw_staging: Path) -> None:
    staging_env = _capture_staging_path()
    resolved = raw_staging.resolve(strict=True)
    if staging_env is not None and resolved == staging_env:
        return
    contract = binding_contract()
    raw_roots: list[str | Path] = []
    if out_dir := os.environ.get("QUANT_REMOTE_OUTPUT_DIR", "").strip():
        raw_roots.append(out_dir)
    for key in ("staging_roots", "artifact_roots"):
        if isinstance(extra := contract.get(key), (list, tuple)):
            raw_roots.extend(extra)
    roots = _collect_strict_roots(raw_roots, label="staging")
    _assert_under_authorized_root(raw_staging, resolved, roots, label="staging_db")


def authorize_remote_input_file(
    file: str | Path, *, bindings: dict | None = None, label: str = "input file"
) -> Path:
    """Reject unbound or symlinked file reads when QUANT_REMOTE_STRICT=1 is active."""
    raw = Path(file).expanduser()
    if not _is_remote_strict():
        return raw.resolve()
    contract = binding_contract(bindings)
    raw_roots: list[str | Path] = []
    if contract.get("input_backend") == "parquet_snapshot":
        raw_roots.append(_resolve_snapshot_root(contract))
    for env_name in ("QUANT_EXECUTION_DIR", "QUANT_REMOTE_OUTPUT_DIR"):
        if val := os.environ.get(env_name, "").strip():
            raw_roots.append(val)
    if isinstance(extra := contract.get("input_roots"), (list, tuple)):
        raw_roots.extend(extra)
    cwd = Path.cwd().resolve()
    for rel in ("tools/_remote_inputs", "config", "slots", "factors"):
        cand = cwd / rel
        if cand.is_dir() and not cand.is_symlink():
            raw_roots.append(cand)
    roots = _collect_strict_roots(raw_roots, label=label)
    if not roots:
        raise PermissionError(f"QUANT_REMOTE_STRICT=1 requires an authorized root for {label}: {file}")
    if raw.is_symlink():
        raise PermissionError(f"QUANT_REMOTE_STRICT=1 rejects symlink {label}: {file}")
    _assert_under_authorized_root(raw, raw.resolve(strict=False), roots, label=label)
    return raw.resolve(strict=True)


def _freeze_artifact_file_impl(
    path: str | Path,
    file: str | Path,
    *,
    expected_sha256: str | None = None,
    bypass_capture: bool = False,
) -> Path:
    """Keep a verified immutable copy beside the output store, reusable after interruption."""
    import shutil

    staging = None if bypass_capture else _capture_staging_path()
    if not bypass_capture and _is_remote_strict():
        _, contract = _authorize_store_access(path, allow_staging=True, role_hint="output")
        _authorize_strict_source_file(file, staging=staging, contract=contract)
    target_store = staging if staging is not None else path
    source = Path(file).resolve(strict=True)
    content = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            content.update(chunk)
    actual_sha256 = content.hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError("Frozen import file does not match the declared checksum")
    frozen = Path(target_store).resolve().parent / "artifacts" / actual_sha256 / source.name
    if frozen.parent.parent.is_symlink() or frozen.parent.is_symlink():
        raise ValueError("Frozen artifact directory cannot be a symlink")
    if source.parent.parent == frozen.parent.parent:
        if source.parent.name != actual_sha256:
            raise ValueError("Frozen artifact content changed")
        return source
    if frozen.is_symlink():
        raise ValueError("Frozen artifact cannot be a symlink")
    existed_root = frozen.parent.parent.exists()
    existed_parent = frozen.parent.exists()
    frozen.parent.mkdir(parents=True, exist_ok=True)
    import os
    import tempfile
    # Publish a fully verified file without replacing an existing immutable object.
    try:
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=frozen.parent) as staging_dir:
            temporary = Path(staging_dir) / source.name
            shutil.copyfile(source, temporary)
            with temporary.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != actual_sha256:
                    raise ValueError("Source changed during artifact publication")
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            from utils.local_outputs import output_lock
            # ponytail: one publication lock per artifact root; shard by hash if throughput requires it.
            # Rename also supports external filesystems without hard-link support.
            with output_lock(frozen.parent.parent, metadata=True):
                if frozen.is_symlink():
                    raise ValueError("Frozen artifact cannot be a symlink")
                if frozen.exists():
                    with frozen.open("rb") as handle:
                        if hashlib.file_digest(handle, "sha256").hexdigest() != actual_sha256:
                            raise ValueError("Frozen artifact content collision")
                else:
                    os.replace(temporary, frozen)
    except BaseException:
        if not existed_parent:
            try:
                frozen.parent.rmdir()
            except OSError:
                pass
        if not existed_root:
            try:
                frozen.parent.parent.rmdir()
            except OSError:
                pass
        raise
    return frozen


def freeze_artifact_file(
    path: str | Path,
    file: str | Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Keep a verified immutable copy beside the output store, reusable after interruption."""
    return _freeze_artifact_file_impl(path, file, expected_sha256=expected_sha256, bypass_capture=False)


def publish_outputs(files: dict[str, str | Path], *, metadata: dict | None = None, bindings: dict | None = None) -> dict:
    """Publish a completed producer's files, retaining immutable replay copies."""
    contract = binding_contract(bindings)
    if contract.get("publish_outputs") is False:
        return {}
    staging = _capture_staging_path()
    output_target = contract.get("output_db") or (str(staging) if staging is not None else None)
    if not output_target:
        return {}
    context = output_context(metadata)
    if not context:
        raise ValueError("Configured output publication requires frozen provenance")
    refs = {}
    for target, raw in files.items():
        if _is_remote_strict():
            _authorize_strict_source_file(raw, staging=staging, contract=contract)
        source = Path(raw).resolve(strict=True)
        frozen = freeze_artifact_file(output_target, source)
        provenance = {**context, "original_source": str(source)}
        if target == "meta.artifacts" or target.startswith("meta.artifacts."):
            ref = publish_attachment(output_target, frozen, metadata=provenance)
        elif source.suffix == ".json":
            ref = publish_document(
                output_target, json.loads(frozen.read_text()), metadata=provenance, original_file=str(frozen)
            )
        elif source.suffix not in {".parquet", ".csv"}:
            ref = publish_attachment(output_target, frozen, metadata=provenance)
        else:
            ref = publish_artifact(output_target, target, file=frozen, metadata=provenance)
        refs[target] = asdict(ref)
    return refs


def _verify_captured_context(conn, artifacts: list[tuple], expected_context: dict | None) -> None:
    if expected_context is None:
        return
    if not isinstance(expected_context, dict):
        raise ValueError("expected_context must be a dict or None")
    if not expected_context:
        return
    has_ctx = _exists(conn, "meta.capture_context")
    if has_ctx:
        row = conn.execute("SELECT context_json FROM meta.capture_context").fetchone()
        captured = json.loads(row[0]) if row else {}
        if row is None or any(k not in captured or captured[k] != v for k, v in expected_context.items()):
            raise ValueError("Captured output_context does not match expected_context")
    for row in artifacts:
        meta = json.loads(row[5])
        if any(k not in meta or meta[k] != v for k, v in expected_context.items()):
            raise ValueError(f"Captured artifact {row[0]} metadata does not match expected_context")
    if not has_ctx and not artifacts:
        raise ValueError("Staging store contains no provenance to verify expected_context")


def _resolve_staged_artifact_file(staging_art_root: Path, orig_file: str, *, expected_hash: str | None = None) -> Path:
    if not isinstance(orig_file, str) or not orig_file.strip() or "\x00" in orig_file:
        raise ValueError("Captured artifact original_file must be a valid path")
    orig_p = Path(orig_file)
    hash_dir, fname = orig_p.parent.name, orig_p.name
    if len(hash_dir) != 64 or any(c not in "0123456789abcdef" for c in hash_dir) or not fname or fname in {".", ".."}:
        raise ValueError(f"Captured artifact path must reside under content-addressed artifacts/<sha256>/<name>: {orig_file!r}")
    if expected_hash is not None and hash_dir != expected_hash:
        raise ValueError(f"Captured artifact directory hash mismatch: {hash_dir} != {expected_hash}")
    if staging_art_root.is_symlink() or (staging_art_root / hash_dir).is_symlink():
        raise ValueError("Staging artifact directory cannot be a symlink")
    cand = staging_art_root / hash_dir / fname
    if cand.is_symlink() or not cand.is_file() or not cand.resolve(strict=False).is_relative_to(staging_art_root):
        raise ValueError(f"Captured artifact file missing or escapes staging artifacts: {cand}")
    with cand.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != hash_dir or (expected_hash is not None and actual != expected_hash):
        raise ValueError(f"Captured artifact file checksum mismatch: {cand}")
    return cand


def replay_captured_outputs(
    staging_db: str | Path,
    target_output_db: str | Path,
    *,
    expected_context: dict | None = None,
) -> dict:
    """Idempotently replay captured staging tables, artifacts, and documents into target_output_db."""
    _check_hash_engine()
    if expected_context is not None and not isinstance(expected_context, dict):
        raise ValueError("expected_context must be a dict or None")
    raw_staging = Path(staging_db).expanduser()
    if raw_staging.is_symlink() or raw_staging.parent.is_symlink():
        raise ValueError(f"Staging database or parent directory cannot be a symlink: {staging_db!r}")
    if _is_remote_strict():
        _authorize_store_access(target_output_db, allow_staging=False, role_hint="output")
        _authorize_strict_staging_db(raw_staging)
    staging_path = raw_staging.resolve(strict=True)
    _reject_sqlite_file(staging_path)
    target_path = Path(target_output_db).expanduser().resolve()
    _reject_sqlite_file(target_path)
    if staging_path == target_path:
        raise ValueError("Staging and target output databases must differ")

    raw_art_root = staging_path.parent / "artifacts"
    if raw_art_root.is_symlink():
        raise ValueError(f"Staging artifacts directory cannot be a symlink: {raw_art_root}")
    staging_art_root = raw_art_root.resolve()
    staged_files: dict[str, Path] = {}
    cols = "artifact_id, target_table, schema_json, row_count, content_hash, metadata_json, original_file, access_class, coalesce(storage_table, target_table)"
    with _open_duckdb(str(staging_path), read_only=True) as src:
        _configure_resources(src)
        if _exists(src, "meta.store") and (r := src.execute("SELECT role FROM meta.store").fetchone()) and r[0] != "output":
            raise ValueError(f"Cannot replay captured store with role {r[0]!r}")
        artifacts = src.execute(f"SELECT {cols} FROM meta.artifacts ORDER BY published_at, artifact_id").fetchall() if _exists(src, "meta.artifacts") else []
        _verify_captured_context(src, artifacts, expected_context)
        documents = dict(src.execute("SELECT artifact_id, document FROM meta.documents").fetchall()) if _exists(src, "meta.documents") else {}
        artifact_tables = set()
        for aid, target_tbl, schema_json, row_count, content_hash, metadata_json, orig_file, access_class, storage_tbl in artifacts:
            meta_obj = json.loads(metadata_json)
            if access_class == "attachment":
                staged_files[aid] = _resolve_staged_artifact_file(staging_art_root, orig_file, expected_hash=content_hash)
                if digest({"file_hash": content_hash, "metadata": meta_obj, "kind": "attachment"}) != aid:
                    raise ValueError(f"Captured attachment artifact_id mismatch: {aid}")
            elif access_class == "document":
                if aid not in documents:
                    raise ValueError(f"Captured document body missing for {aid}")
                actual_hash = hashlib.sha256(canonical(json.loads(documents[aid])).encode()).hexdigest()
                if actual_hash != content_hash or digest({"table": "meta.documents", "content_hash": actual_hash, "metadata": meta_obj}) != aid:
                    raise ValueError(f"Captured document content identity mismatch: {aid}")
                if orig_file:
                    staged_files[aid] = _resolve_staged_artifact_file(staging_art_root, orig_file)
            else:
                _effective_access_class(target_tbl, access_class)
                sfq = storage_tbl if "." in storage_tbl else "main." + storage_tbl
                artifact_tables.add(sfq)
                if not _exists(src, sfq) or describe(src, table_name(sfq)) != [["_artifact_id", "VARCHAR"], *json.loads(schema_json)]:
                    raise ValueError(f"Captured storage table/schema invalid for {aid}")
                aid_lit = "'" + aid.replace("'", "''") + "'"
                src.execute(f"CREATE OR REPLACE TEMP VIEW _replay_verify AS SELECT * EXCLUDE (_artifact_id) FROM {table_name(sfq)} WHERE _artifact_id={aid_lit}")
                actual_audit = audit_relation(src, "_replay_verify")
                actual_hash = digest(actual_audit)
                if actual_audit["rows"] != row_count or actual_hash != content_hash:
                    raise ValueError(f"Captured table content checksum/row mismatch for {aid}")
                if digest({"table": target_tbl, "content_hash": actual_hash, "metadata": meta_obj, "access_class": access_class}) != aid:
                    raise ValueError(f"Captured tabular artifact_id mismatch: {aid}")
                if orig_file:
                    staged_files[aid] = _resolve_staged_artifact_file(staging_art_root, orig_file)
        raw_tables = src.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_catalog=current_database() AND table_type='BASE TABLE' AND table_schema <> 'meta' ORDER BY 1, 2"
        ).fetchall()
        standalone_tables = [(f"{s}.{t}", audit_relation(src, table_name(f"{s}.{t}"))) for s, t in raw_tables if f"{s}.{t}" not in artifact_tables]

    target_art_root = target_path.parent / "artifacts"
    replayed_artifacts, skipped_artifacts, replayed_tables = [], [], []
    with _write_store_impl(target_path, capture_active=False) as dst:
        _set_role(dst, "output")
        dst.execute("ATTACH '" + str(staging_path).replace("'", "''") + "' AS _replay_staging (READ_ONLY)")
        existing_map = {row[0]: row[1:] for row in dst.execute(f"SELECT {cols} FROM meta.artifacts").fetchall()}
        for aid, target_tbl, schema_json, row_count, content_hash, metadata_json, _, access_class, storage_tbl in artifacts:
            if aid in existing_map:
                ex_target, _, ex_rows, ex_hash, ex_meta, ex_orig, ex_access, ex_storage = existing_map[aid]
                if (ex_target, ex_rows, ex_hash, ex_meta, ex_access) != (target_tbl, row_count, content_hash, metadata_json, access_class):
                    raise ValueError(f"Artifact identity collision during replay: {aid}")
                if access_class == "attachment" and (not ex_orig or not Path(ex_orig).is_file() or not Path(ex_orig).resolve().is_relative_to(target_art_root)):
                    raise ValueError(f"Existing target missing custodial attachment file for {aid}")
                if access_class == "document" and not dst.execute("SELECT 1 FROM meta.documents WHERE artifact_id=?", [aid]).fetchone():
                    raise ValueError(f"Existing target missing document body for {aid}")
                if access_class not in {"document", "attachment"} and dst.execute(
                    f"SELECT count(*) FROM {table_name(ex_storage)} WHERE _artifact_id=?", [aid]
                ).fetchone()[0] != row_count:
                    raise ValueError(f"Existing target row count mismatch for {aid}")
                skipped_artifacts.append(aid)
                continue
            dest_orig = ""
            if aid in staged_files:
                dest_orig = str(_freeze_artifact_file_impl(
                    target_path, staged_files[aid], expected_sha256=content_hash if access_class == "attachment" else None, bypass_capture=True
                ))
            dest_storage = None
            if access_class == "document":
                dest_storage = "meta.documents"
                dst.execute("INSERT INTO meta.documents VALUES (?, CAST(? AS JSON)) ON CONFLICT DO NOTHING", [aid, documents[aid]])
            elif access_class != "attachment":
                parsed_schema = json.loads(schema_json)
                expected_schema = [["_artifact_id", "VARCHAR"], *parsed_schema]
                dest_storage = target_tbl
                if _exists(dst, dest_storage) and describe(dst, table_name(dest_storage)) != expected_schema:
                    if not json.loads(metadata_json).get("schema_version"):
                        raise ValueError(f"Schema mismatch for {target_tbl}; an explicit schema_version is required")
                    dest_storage = target_tbl + "__schema_" + digest(parsed_schema)[:16]
                dest_sql, src_sql = table_name(dest_storage), "_replay_staging." + table_name(storage_tbl)
                dst.execute(f"CREATE SCHEMA IF NOT EXISTS {quote(dest_storage.split('.')[0])}")
                if _exists(dst, dest_storage):
                    if describe(dst, dest_sql) != expected_schema:
                        raise ValueError("Schema identity collision")
                else:
                    dst.execute(f"CREATE TABLE {dest_sql} AS SELECT * FROM {src_sql} LIMIT 0")
                dst.execute(f"INSERT INTO {dest_sql} SELECT * FROM {src_sql} WHERE _artifact_id=?", [aid])
            dst.execute(
                "INSERT INTO meta.artifacts (artifact_id,target_table,schema_json,row_count,content_hash,metadata_json,original_file,access_class,storage_table) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                [aid, target_tbl, schema_json, row_count, content_hash, metadata_json, dest_orig, access_class, dest_storage],
            )
            replayed_artifacts.append(aid)
        for fq, expected_audit in standalone_tables:
            fq_sql = table_name(fq)
            if not _exists(dst, fq):
                dst.execute(f"CREATE SCHEMA IF NOT EXISTS {quote(fq.split('.', 1)[0])}")
                dst.execute(f"CREATE TABLE {fq_sql} AS SELECT * FROM _replay_staging.{fq_sql}")
                replayed_tables.append(fq)
            elif audit_relation(dst, fq_sql) != expected_audit:
                raise ValueError(f"Standalone table conflict during replay: {fq}")
    return {
        "ok": True, "staging_db": str(staging_path), "target_output_db": str(target_path),
        "replayed_artifacts": replayed_artifacts, "skipped_artifacts": skipped_artifacts,
        "replayed_tables": replayed_tables, "total_artifacts": len(artifacts),
        "artifact_ids": [row[0] for row in artifacts],
    }


def migrate_tables(tables: list[dict], *, execute: bool = False, checkpoint: str | None = None) -> dict:
    """One wrapper process, independent per-table transactions and durable receipts."""
    results = []

    def save():
        result = {"ok": len(results) == len(tables), "execute": execute, "results": results,
                  "manifest_hash": digest(tables)}
        if checkpoint:
            path = Path(checkpoint)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(canonical(result) + "\n")
            temporary.replace(path)
        return result

    save()  # A failed invocation must not leave an earlier success receipt in place.
    for entry in tables:
        request = {**entry, "execute": execute}
        action = request.pop("action", "migrate")
        if action == "clone":
            from utils.database_copy import clone_database

            result = clone_database(**request)
        elif action == "migrate":
            result = migrate_table(**request)
        elif action == "adopt_files":
            result = adopt_artifact_files(**request)
        else:
            raise ValueError(f"Unsupported migration action: {action}")
        if result.get("ok") is False:
            raise ValueError(f"Migration failed for {entry['source']}")
        results.append({"source": entry["source"], "table": entry.get("table", "<database>"), **result})
        save()
    return save()


def adopt_artifact_files(source: str | Path, artifact_ids: list[str], *, execute: bool = False) -> dict:
    """Move file custody without changing published identities or deleting source files."""
    if not artifact_ids or len(set(artifact_ids)) != len(artifact_ids):
        raise ValueError("Supply distinct published artifact IDs")
    source, _ = _authorize_store_access(source, allow_staging=True, role_hint=("output" if execute else None))
    _reject_sqlite_file(source)
    columns = "artifact_id,original_file,access_class,content_hash,row_count,metadata_json"
    with _open_duckdb(str(source), read_only=True) as conn:
        catalog = {row[0]: row for row in conn.execute(f"SELECT {columns} FROM meta.artifacts").fetchall()}
    if set(artifact_ids) - catalog.keys():
        raise ValueError("Unknown published artifact ID")
    results = []
    with _open_duckdb() as conn:
        for artifact in artifact_ids:
            _, original, kind, expected, count, metadata = catalog[artifact]
            file = Path(original).resolve(strict=True)
            if not original or not file.is_file():
                raise ValueError("Artifact original_file must identify a regular file")
            if kind not in {"document", "attachment"} and file.suffix not in {".parquet", ".csv"}:
                raise ValueError("Only frozen files can be adopted; database sources use table migration")
            if not execute:
                results.append({"artifact_id": artifact, "original_file": str(file), "bytes": file.stat().st_size})
                continue
            frozen = freeze_artifact_file(source, file)
            if kind == "document":
                raw = frozen.read_text(encoding="utf-8")
                value = ({"legacy_json_text": raw} if json.loads(metadata).get("document_encoding") == "legacy-json-text.v1"
                         else json.loads(raw))
                actual, rows = digest(value), 1
            elif kind == "attachment":
                with frozen.open("rb") as handle:
                    actual = hashlib.file_digest(handle, "sha256").hexdigest()
                rows = 0
            else:
                relation = conn.from_parquet(str(frozen)) if frozen.suffix == ".parquet" else conn.read_csv(str(frozen), header=True)
                relation.create_view("_custody")
                audit = audit_relation(conn, "_custody")
                actual, rows = digest(audit), audit["rows"]
            if actual != expected or rows != count:
                raise ValueError(f"Frozen file differs from published artifact: {artifact}")
            results.append({"artifact_id": artifact, "original_file": original, "frozen_file": str(frozen), "content_hash": actual})
    if execute:
        with write_store(source) as conn:
            _set_role(conn, "output")
            current = {row[0]: row for row in conn.execute(f"SELECT {columns} FROM meta.artifacts").fetchall()}
            if any(current.get(artifact) != catalog[artifact] for artifact in artifact_ids):
                raise ValueError("Artifact catalog changed during file adoption; retry against the current catalog")
            conn.executemany("UPDATE meta.artifacts SET original_file=? WHERE artifact_id=?",
                             [(row["frozen_file"], row["artifact_id"]) for row in results])
    return {"ok": True, "execute": execute, "artifacts": len(results), "files": results}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, help="JSON request file from the harness")
    parser.add_argument("--response", required=True)
    args = parser.parse_args(argv)
    Path(args.response).unlink(missing_ok=True)
    _check_hash_engine()
    request = json.loads(Path(args.request).read_text())
    action = request.pop("action")
    if action == "clone":
        from utils.database_copy import clone_database

        result = clone_database(**request)
    elif action == "migrate":
        result = migrate_table(**request)
    elif action == "migrate_batch":
        result = migrate_tables(**request)
    elif action == "merge_input":
        from utils.input_consolidation import merge_input_tables
        result = merge_input_tables(**request)
    elif action == "publish_input":
        from utils.input_store import publish_input_batch

        result = publish_input_batch(**request)
    elif action == "publish_price_factors":
        from utils.input_store import publish_price_factors

        result = publish_price_factors(**request)
    elif action == "publish":
        result = asdict(publish_artifact(**request))
    elif action == "publish_files":
        result = {"ok": True, "refs": publish_outputs(**request)}
    elif action == "publish_batch":
        from contextlib import ExitStack
        from utils.duckdb_lock import acquire_exclusive_write_conn

        if _is_remote_strict():
            _authorize_store_access(request["path"], allow_staging=True, role_hint="output")
        staging = _capture_staging_path()
        batch_path = str(staging) if staging is not None else request["path"]
        _reject_sqlite_file(batch_path)
        target_path = Path(batch_path).expanduser().resolve()
        target_existed = target_path.exists()
        checkpoint_path = Path(request["checkpoint"]) if request.get("checkpoint") else None
        results = []
        session = None
        published_any = False

        def save_checkpoint():
            if checkpoint_path is not None:
                checkpoint_path.write_text(canonical(results) + "\n")

        def run_item_step(file_ref: str, step):
            try:
                return True, step()
            except (ValueError, OSError, duckdb.Error) as exc:
                if "corrupt database file" in str(exc).lower() or "no space left" in str(exc).lower():
                    raise  # Storage failures stop the batch; do not keep writing a damaged store.
                results.append({"file": file_ref, "ok": False, "error": str(exc)})
                if session is not None:
                    save_checkpoint()
                return False, None

        with ExitStack() as stack:
            try:
                # Existing resolved target stores must open before any item progress or frozen copy is written.
                if target_existed:
                    session = stack.enter_context(acquire_exclusive_write_conn(batch_path))

                for item in request["items"]:
                    source = Path(item["file"])
                    file_ref = str(item["file"])
                    if not source.is_file():
                        results.append({"file": str(source), "ok": False, "error": "frozen artifact missing"})
                        if session is not None:
                            save_checkpoint()
                        continue
                    is_attachment = item.get("table") == "meta.artifacts"
                    is_json_document = not is_attachment and source.suffix == ".json"
                    has_sha256 = "sha256" in item
                    expected_sha256 = item["sha256"] if has_sha256 else None

                    def validate_item():
                        document = None
                        if is_json_document:
                            raw_bytes = source.read_bytes()
                            if has_sha256 and hashlib.sha256(raw_bytes).hexdigest() != expected_sha256:
                                raise ValueError("Frozen import file does not match the declared checksum")
                            document = json.loads(raw_bytes.decode("utf-8"))
                            if not item["metadata"].get("legacy_source"):
                                canonical(document)
                        elif has_sha256:
                            with source.open("rb") as handle:
                                actual_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
                            if actual_sha256 != expected_sha256:
                                raise ValueError("Frozen import file does not match the declared checksum")
                        return document

                    ok, document = run_item_step(file_ref, validate_item)
                    if not ok:
                        continue
                    if session is None:
                        # Defer opening non-existent stores until an item is ready, and before any permanent freeze/checkpoint.
                        session = stack.enter_context(acquire_exclusive_write_conn(batch_path))
                        if results:
                            save_checkpoint()

                    def freeze_item():
                        if not has_sha256:
                            return source
                        frozen_source = freeze_artifact_file(
                            batch_path, source, expected_sha256=expected_sha256
                        )
                        if frozen_source.parent.name != expected_sha256:
                            raise ValueError("Frozen import file does not match the declared checksum")
                        return frozen_source

                    ok, frozen_source = run_item_step(file_ref, freeze_item)
                    if not ok:
                        continue

                    def publish_item():
                        if is_attachment:
                            return publish_attachment(
                                batch_path, frozen_source, metadata=item["metadata"], _session=session
                            )
                        if is_json_document:
                            return publish_document(
                                batch_path,
                                document,
                                metadata=item["metadata"],
                                original_file=str(frozen_source),
                                _session=session,
                            )
                        return publish_artifact(
                            batch_path,
                            item["table"],
                            file=frozen_source,
                            metadata=item["metadata"],
                            access_class=item.get("access_class", "feature"),
                            _session=session,
                        )

                    ok, ref = run_item_step(file_ref, publish_item)
                    if ok:
                        published_any = True
                        results.append({"file": file_ref, "ok": True, "ref": asdict(ref)})
                        save_checkpoint()
            finally:
                if session is not None and not published_any:
                    session.discard_new_store()

        if session is None:
            save_checkpoint()
        result = {"ok": all(item["ok"] for item in results), "results": results}
    elif action == "document":
        result = asdict(publish_document(**request))
    elif action == "export":
        output = Path(request.pop("destination"))
        request["ref"] = DataRef(**request["ref"])
        frame = read_reference(**request)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(output, index=False)
        result = {"ok": True, "rows": len(frame), "path": str(output)}
    else:
        parser.error(f"Unknown data store action: {action}")
    Path(args.response).write_text(canonical(result) + "\n")
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
