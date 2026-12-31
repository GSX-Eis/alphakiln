"""Multi-schema idempotent DuckDB ingestion kernel and calendar upgrader for CN equity gapfill."""
from __future__ import annotations

import argparse, hashlib, json, re, uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from data_pipeline.loaders._path_defaults import resolve_loader_memory_limit
from data_pipeline.loaders.cn_equity_gapfill_specs import (
    DatasetTableSpec, assert_writable_target, ensure_all_table_specs_registered, get_table_spec,
)
from utils.bars.catalog import identifier
from utils.db_transactions import import_transaction
from utils.duckdb_lock import acquire_exclusive_write_conn

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CALENDAR_QUALIFIED = "main.ref_trading_calendar"
_FACTOR_QUALIFIED = "alt.equity_jq_factor_data_1d"
CALENDAR_CONTRACT_START_DATE = date(2005, 1, 1)


@dataclass(frozen=True)
class ChunkInput:
    """One verified Parquet chunk ready for atomic DuckDB ingestion."""

    chunk_id: str
    parquet_path: Path
    sha256: str
    expected_rows: int | None = None
    repair_input_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError(f"chunk_id must be a non-empty string: {self.chunk_id!r}")
        norm_sha = str(self.sha256).strip().lower()
        if not _SHA256_RE.fullmatch(norm_sha):
            raise ValueError(f"sha256 must be a 64-char hex digest: {self.sha256!r}")
        if self.expected_rows is not None and (isinstance(self.expected_rows, bool) or self.expected_rows < 0):
            raise ValueError(f"expected_rows must be a non-negative int: {self.expected_rows!r}")
        object.__setattr__(self, "chunk_id", self.chunk_id.strip())
        object.__setattr__(self, "parquet_path", Path(self.parquet_path))
        object.__setattr__(self, "sha256", norm_sha)


@dataclass(frozen=True)
class LoadReport:
    """Summary counters emitted after loading a batch of chunks."""

    dataset: str
    target_table: str
    inserted_rows: int
    loaded_chunks: int
    skipped_chunks: int
    total_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path) -> str:
    """Stream-hash a local file with SHA-256."""
    if not path.is_file():
        raise FileNotFoundError(f"Chunk Parquet file does not exist: {path}")
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _table_columns(conn: duckdb.DuckDBPyConnection, schema: str, table: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_catalog = current_database() AND table_schema = ? AND table_name = ? ORDER BY ordinal_position",
        [schema, table],
    ).fetchall()
    return {str(name): str(dtype) for name, dtype in rows}


def _ensure_meta_tables(conn: duckdb.DuckDBPyConnection) -> set[str]:
    conn.execute("CREATE SCHEMA IF NOT EXISTS meta")
    cols = _table_columns(conn, "meta", "imported_chunks")
    if not cols:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meta.imported_chunks ("
            "dataset VARCHAR NOT NULL, chunk_id VARCHAR NOT NULL, sha256 VARCHAR NOT NULL, "
            "row_count BIGINT NOT NULL, repair_input_sha256 VARCHAR, PRIMARY KEY (dataset, chunk_id))"
        )
        cols = _table_columns(conn, "meta", "imported_chunks")
    if missing := {"dataset", "chunk_id", "sha256", "row_count"} - set(cols):
        raise ValueError(f"Existing meta.imported_chunks missing required columns: {sorted(missing)}")
    if not _table_columns(conn, "meta", "dataset_meta"):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meta.dataset_meta ("
            "dataset VARCHAR PRIMARY KEY, schema_name VARCHAR NOT NULL, table_name VARCHAR NOT NULL, "
            "row_count BIGINT NOT NULL, chunk_count BIGINT NOT NULL, updated_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
    return set(cols)


def _lookup_chunk_sha(conn: duckdb.DuckDBPyConnection, dataset: str, chunk_id: str) -> str | None:
    if not _table_columns(conn, "meta", "imported_chunks"):
        return None
    row = conn.execute("SELECT sha256 FROM meta.imported_chunks WHERE dataset = ? AND chunk_id = ?", [dataset, chunk_id]).fetchone()
    return None if row is None else str(row[0]).strip().lower()


def _assert_dataset_target_binding(conn: duckdb.DuckDBPyConnection, spec: DatasetTableSpec) -> None:
    meta_cols = set(_table_columns(conn, "meta", "dataset_meta"))
    if {"dataset", "schema_name", "table_name"} <= meta_cols:
        row = conn.execute(
            "SELECT schema_name, table_name FROM meta.dataset_meta WHERE dataset = ?", [spec.dataset]
        ).fetchone()
        if row is not None:
            recorded = f"{str(row[0]).strip().lower()}.{str(row[1]).strip().lower()}"
            if recorded != spec.qualified_name:
                raise ValueError(
                    f"Dataset target drift for {spec.dataset!r}: recorded={recorded!r}, requested={spec.qualified_name!r}"
                )
    elif {"key", "value"} <= meta_cols:
        row = conn.execute(
            "SELECT value FROM meta.dataset_meta WHERE key = ?", [f"gapfill:{spec.dataset}"]
        ).fetchone()
        if row is not None and row[0] is not None:
            try:
                parsed = json.loads(str(row[0]))
            except (json.JSONDecodeError, TypeError):
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("table"), str):
                recorded = parsed["table"].strip().lower()
                if recorded != spec.qualified_name:
                    raise ValueError(
                        f"Dataset target drift for {spec.dataset!r}: recorded={recorded!r}, requested={spec.qualified_name!r}"
                    )


def _assert_skip_target_exists(conn: duckdb.DuckDBPyConnection, spec: DatasetTableSpec, chunk_id: str) -> None:
    if not _table_columns(conn, spec.schema, spec.table):
        raise ValueError(
            f"Dataset {spec.dataset!r} has recorded chunk {chunk_id!r}, "
            f"but target table {spec.qualified_name!r} does not exist"
        )


def _assert_existing_calendar_start_boundary(
    conn: duckdb.DuckDBPyConnection, spec: DatasetTableSpec, expected_start_date: date | None
) -> None:
    if expected_start_date is None or spec.qualified_name != _CALENDAR_QUALIFIED:
        return
    rows = conn.execute(
        f'SELECT CAST("calendar_id" AS VARCHAR), MIN(CAST("trade_date" AS DATE)) '
        f"FROM {spec.sql_table} GROUP BY 1 ORDER BY 1"
    ).fetchall()
    if not rows:
        raise ValueError("I2 calendar violation (existing): calendar is empty")
    for cal_id, min_raw in rows:
        lo = _to_date(min_raw)
        if lo is None or lo > expected_start_date:
            raise ValueError(
                f"I2 calendar start boundary violation (existing) for {str(cal_id)!r}: "
                f"min trade_date {lo} > expected_start_date {expected_start_date}"
            )


def _record_chunk_and_meta(
    conn: duckdb.DuckDBPyConnection, spec: DatasetTableSpec, chunk: ChunkInput, row_count: int, imported_cols: set[str]
) -> int:
    has_repair = "repair_input_sha256" in imported_cols
    cols = ("dataset", "chunk_id", "sha256", "row_count", *(("repair_input_sha256",) if has_repair else ()))
    vals = [spec.dataset, chunk.chunk_id, chunk.sha256, int(row_count), *((chunk.repair_input_sha256,) if has_repair else ())]
    conn.execute(f"INSERT INTO meta.imported_chunks ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", vals)
    total_rows = int(conn.execute(f"SELECT count(*) FROM {spec.sql_table}").fetchone()[0])
    chunk_count = int(conn.execute("SELECT count(*) FROM meta.imported_chunks WHERE dataset = ?", [spec.dataset]).fetchone()[0])
    meta_cols = set(_table_columns(conn, "meta", "dataset_meta"))
    if {"dataset", "schema_name", "table_name", "row_count", "chunk_count"} <= meta_cols:
        conn.execute(
            "INSERT OR REPLACE INTO meta.dataset_meta (dataset, schema_name, table_name, row_count, chunk_count) VALUES (?, ?, ?, ?, ?)",
            [spec.dataset, spec.schema, spec.table, total_rows, chunk_count],
        )
    elif {"key", "value"} <= meta_cols:
        payload = json.dumps({"dataset": spec.dataset, "table": spec.qualified_name, "row_count": total_rows, "chunk_count": chunk_count}, sort_keys=True)
        conn.execute("INSERT OR REPLACE INTO meta.dataset_meta (key, value) VALUES (?, ?)", [f"gapfill:{spec.dataset}", payload])
    return total_rows


def _to_date(val: Any) -> date | None:
    if val is None or pd.isna(val):
        return None
    return val.date() if isinstance(val, datetime) else (val if isinstance(val, date) else pd.Timestamp(val).date())


def _open_neighbors(dates: list[date], opens: list[bool]) -> tuple[list[date | None], list[date | None]]:
    prev_exp: list[date | None] = []
    last_open: date | None = None
    for td, opn in zip(dates, opens, strict=True):
        prev_exp.append(last_open)
        if opn:
            last_open = td
    next_exp: list[date | None] = [None] * len(dates)
    next_open: date | None = None
    for idx in range(len(dates) - 1, -1, -1):
        next_exp[idx] = next_open
        if opens[idx]:
            next_open = dates[idx]
    return prev_exp, next_exp


def _validate_calendar_rows(
    rows: list[tuple[str, date, bool, date | None, date | None, str]],
    *,
    label: str,
    require_open: bool = True,
    expected_start_date: date | None = None,
) -> None:
    if not rows:
        raise ValueError(f"I2 calendar violation ({label}): calendar is empty")
    by_cal: dict[str, list[tuple[date, bool, date | None, date | None]]] = {}
    for cal_id, td, is_open, prev_td, next_td, _ in rows:
        by_cal.setdefault(cal_id, []).append((td, is_open, prev_td, next_td))
    for cal_id, items in sorted(by_cal.items()):
        items.sort(key=lambda x: x[0])
        dates = [x[0] for x in items]
        if len(set(dates)) != len(dates):
            raise ValueError(f"I2 calendar violation ({label}): duplicate trade_date for {cal_id!r}")
        lo, hi = dates[0], dates[-1]
        if expected_start_date is not None and lo > expected_start_date:
            raise ValueError(
                f"I2 calendar start boundary violation ({label}) for {cal_id!r}: "
                f"min trade_date {lo} > expected_start_date {expected_start_date}"
            )
        expected = (hi - lo).days + 1
        if len(dates) != expected:
            present = set(dates)
            missing = next(lo + timedelta(days=i) for i in range(expected) if (lo + timedelta(days=i)) not in present)
            raise ValueError(f"I2 calendar gap ({label}) for {cal_id!r}: missing {missing} in {lo}..{hi}")
        opens = [x[1] for x in items]
        if require_open and not any(opens):
            raise ValueError(f"I2 calendar violation ({label}) for {cal_id!r}: no open trading days")
        prev_exp, next_exp = _open_neighbors(dates, opens)
        for (td, _, prev_td, next_td), ep, en in zip(items, prev_exp, next_exp, strict=True):
            if (prev_td is not None and not (prev_td < td)) or (next_td is not None and not (td < next_td)):
                raise ValueError(f"I2 calendar order violation ({label}) on {td}: prev={prev_td}, next={next_td}")
            if (ep is not None and prev_td != ep) or (en is not None and next_td != en):
                raise ValueError(f"I2 calendar neighbor mismatch ({label}) on {td}: got ({prev_td}, {next_td}), expected ({ep}, {en})")


def _stage_and_insert_calendar(
    conn: duckdb.DuckDBPyConnection,
    spec: DatasetTableSpec,
    chunk: ChunkInput,
    *,
    expected_start_date: date | None = None,
) -> tuple[int, int]:
    raw_in = conn.execute(
        'SELECT CAST("calendar_id" AS VARCHAR), CAST("trade_date" AS DATE), CAST("is_open" AS BOOLEAN), '
        'CAST("prev_trade_date" AS DATE), CAST("next_trade_date" AS DATE), CAST("source" AS VARCHAR) FROM read_parquet(?)',
        [str(chunk.parquet_path)],
    ).fetchall()
    if chunk.expected_rows is not None and len(raw_in) != chunk.expected_rows:
        raise ValueError(f"Row count mismatch for {chunk.chunk_id}: expected {chunk.expected_rows}, got {len(raw_in)}")
    in_rows: list[tuple[str, date, bool, date | None, date | None, str]] = []
    for cal_id, td, is_open, prev_td, next_td, src in raw_in:
        if cal_id is None or td is None or is_open is None or src is None:
            raise ValueError(f"NULL values in non-null column for {spec.qualified_name}")
        in_rows.append((str(cal_id), _to_date(td), bool(is_open), _to_date(prev_td), _to_date(next_td), str(src)))  # type: ignore[arg-type]
    _validate_calendar_rows(in_rows, label="incoming", require_open=False)

    merged: dict[tuple[str, date], tuple[bool, date | None, date | None, str]] = {
        (c, td): (opn, p, n, s) for c, td, opn, p, n, s in in_rows
    }
    existing_cols = _table_columns(conn, spec.schema, spec.table)
    seen_existing: set[tuple[str, date]] = set()
    if existing_cols:
        if missing_base := {"calendar_id", "trade_date", "is_open"} - set(existing_cols):
            raise ValueError(f"Existing {spec.qualified_name} missing base columns: {sorted(missing_base)}")
        prev_e = 'CAST("prev_trade_date" AS DATE)' if "prev_trade_date" in existing_cols else "CAST(NULL AS DATE)"
        next_e = 'CAST("next_trade_date" AS DATE)' if "next_trade_date" in existing_cols else "CAST(NULL AS DATE)"
        src_e = 'CAST("source" AS VARCHAR)' if "source" in existing_cols else "'legacy'"
        # Python maps DuckDB infinities to finite date extrema on fetch.
        if conn.execute(
            f'SELECT 1 FROM {spec.sql_table} WHERE NOT isfinite(CAST("trade_date" AS DATE)) '
            f"OR NOT isfinite({prev_e}) OR NOT isfinite({next_e}) LIMIT 1"
        ).fetchone():
            raise ValueError(f"I2 calendar violation (existing): non-finite date in {spec.qualified_name}")
        for cal_id, td_raw, is_open, prev_td, next_td, src in conn.execute(
            f'SELECT CAST("calendar_id" AS VARCHAR), CAST("trade_date" AS DATE), CAST("is_open" AS BOOLEAN), {prev_e}, {next_e}, {src_e} FROM {spec.sql_table}'
        ).fetchall():
            td = _to_date(td_raw)
            if cal_id is None or td is None or is_open is None:
                raise ValueError(f"I2 calendar violation (existing): invalid row ({cal_id!r}, {td_raw!r}, {is_open!r})")
            key, old_open = (str(cal_id), td), bool(is_open)
            if key in seen_existing:
                raise ValueError(f"I2 calendar violation (existing): duplicate key {key}")
            seen_existing.add(key)
            if key in merged:
                if merged[key][0] != old_open:
                    raise ValueError(f"I2 calendar overlap conflict on {key}: existing={old_open} != incoming={merged[key][0]}")
            else:
                merged[key] = (old_open, _to_date(prev_td), _to_date(next_td), str(src or "legacy"))

    rebuilt: list[tuple[str, date, bool, date | None, date | None, str]] = []
    by_cal: dict[str, list[tuple[date, bool, date | None, date | None, str]]] = {}
    for (cal_id, td), (opn, p, n, s) in merged.items():
        by_cal.setdefault(cal_id, []).append((td, opn, p, n, s))
    for cal_id, items in sorted(by_cal.items()):
        items.sort(key=lambda x: x[0])
        prev_exp, next_exp = _open_neighbors([x[0] for x in items], [x[1] for x in items])
        for (td, opn, p, n, s), ep, en in zip(items, prev_exp, next_exp, strict=True):
            rebuilt.append((cal_id, td, opn, ep if ep is not None else p, en if en is not None else n, s))
    _validate_calendar_rows(rebuilt, label="merged", require_open=True, expected_start_date=expected_start_date)

    stage_name = f"_ref_trading_calendar_stage_{uuid.uuid4().hex}"
    while _table_columns(conn, spec.schema, stage_name):
        stage_name = f"_ref_trading_calendar_stage_{uuid.uuid4().hex}"
    stage_sql = f"{identifier(spec.schema)}.{identifier(stage_name)}"
    conn.execute(spec.create_table_sql(table_override=stage_name))
    merged_df = pd.DataFrame(rebuilt, columns=[c for c, _ in spec.columns])
    conn.register("_gapfill_cal_df", merged_df)
    try:
        conn.execute(
            f"INSERT INTO {stage_sql} (calendar_id, trade_date, is_open, prev_trade_date, next_trade_date, source) "
            'SELECT CAST("calendar_id" AS VARCHAR), CAST("trade_date" AS DATE), CAST("is_open" AS BOOLEAN), '
            'CAST("prev_trade_date" AS DATE), CAST("next_trade_date" AS DATE), CAST("source" AS VARCHAR) '
            "FROM _gapfill_cal_df ORDER BY calendar_id, trade_date"
        )
    finally:
        conn.unregister("_gapfill_cal_df")
    if existing_cols:
        conn.execute(f"DROP TABLE {spec.sql_table}")
    conn.execute(f"ALTER TABLE {stage_sql} RENAME TO {identifier(spec.table)}")
    new_rows = len(merged) - len(seen_existing)
    return new_rows, len(in_rows)


def _validated_chunk_projection(
    conn: duckdb.DuckDBPyConnection, spec: DatasetTableSpec, chunk: ChunkInput,
) -> str:
    parquet = conn.read_parquet(str(chunk.parquet_path))
    types = dict(zip(parquet.columns, map(str, parquet.types), strict=True))
    if missing := [c for c in spec.required_columns if c not in types]:
        raise ValueError(f"Missing required columns for {spec.qualified_name}: {missing}")

    expressions = []
    checks = {}
    finite_types = ("DATE", "TIMESTAMP", "DOUBLE", "FLOAT", "REAL")
    for col, dtype in spec.columns:
        src = identifier(col) if col in types else "NULL"
        target = dtype.strip().upper()
        value = f"CAST({src} AS {dtype})"
        if spec.qualified_name == _FACTOR_QUALIFIED and target == "DOUBLE":
            value = f"NULLIF({value}, 'NaN'::DOUBLE)"
        expressions.append(f"{value} AS {identifier(col)}")

        # Check the projected clock/float, but never cast NaN to TRUE or an integer first.
        if target.startswith(finite_types):
            checks[col] = value
        elif types.get(col, "").startswith(finite_types):
            checks[col] = src
        elif types.get(col) == "VARCHAR" and target not in {"VARCHAR", "TEXT"}:
            checks[col] = f"TRY_CAST({src} AS DOUBLE)"

    if checks:
        aggregates = ", ".join(f"bool_or(NOT isfinite({expr}))" for expr in checks.values())
        flags = conn.execute(f"SELECT {aggregates} FROM read_parquet(?)", [str(chunk.parquet_path)]).fetchone()
        invalid = [col for col, flag in zip(checks, flags, strict=True) if flag]
        if invalid:
            raise ValueError(f"Invalid non-finite values in {spec.qualified_name} chunk {chunk.chunk_id!r}: {invalid}")
    return f"SELECT {', '.join(expressions)} FROM read_parquet(?)"


def _stage_and_insert_standard(
    conn: duckdb.DuckDBPyConnection, spec: DatasetTableSpec, chunk: ChunkInput, projection: str
) -> tuple[int, int]:
    cte_sql, path_arg = f"WITH staged AS ({projection})", [str(chunk.parquet_path)]
    row_count = int(conn.execute(f"{cte_sql} SELECT count(*) FROM staged", path_arg).fetchone()[0])
    if chunk.expected_rows is not None and row_count != chunk.expected_rows:
        raise ValueError(f"Row count mismatch for {chunk.chunk_id}: expected {chunk.expected_rows}, got {row_count}")
    if spec.pit_clock_column is not None and int(conn.execute(f"{cte_sql} SELECT count(*) FROM staged WHERE {identifier(spec.pit_clock_column)} IS NULL", path_arg).fetchone()[0]) > 0:
        raise ValueError(f"I1 PIT violation in {spec.qualified_name}: NULL {spec.pit_clock_column!r}")
    for col in spec.effective_not_null_columns:
        if int(conn.execute(f"{cte_sql} SELECT count(*) FROM staged WHERE {identifier(col)} IS NULL", path_arg).fetchone()[0]) > 0:
            raise ValueError(f"NULL values in non-null column {col!r} for {spec.qualified_name}")
    pk_sql = ", ".join(identifier(c) for c in spec.primary_key)
    if (dup := conn.execute(f"{cte_sql} SELECT {pk_sql}, count(*) FROM staged GROUP BY {pk_sql} HAVING count(*) > 1 LIMIT 1", path_arg).fetchone()) is not None:
        raise ValueError(f"Duplicate primary key in chunk {chunk.chunk_id!r} for {spec.qualified_name}: {dup[:-1]!r}")
    conn.execute(f"CREATE SCHEMA IF NOT EXISTS {identifier(spec.schema)}")
    conn.execute(spec.create_table_sql())
    join_cond = " AND ".join(f"t.{identifier(c)} = s.{identifier(c)}" for c in spec.primary_key)
    if conn.execute(f"{cte_sql} SELECT 1 FROM staged s WHERE EXISTS (SELECT 1 FROM {spec.sql_table} t WHERE {join_cond}) LIMIT 1", path_arg).fetchone() is not None:
        raise ValueError(f"Primary key collision with existing rows in {spec.qualified_name} for chunk {chunk.chunk_id!r}")
    col_list = ", ".join(identifier(c) for c, _ in spec.columns)
    order_by = ", ".join(identifier(c) for c in spec.sort_keys)
    conn.execute(f"{cte_sql} INSERT INTO {spec.sql_table} ({col_list}) SELECT {col_list} FROM staged ORDER BY {order_by}", path_arg)
    return row_count, row_count


def load_chunks(
    conn: duckdb.DuckDBPyConnection,
    spec_or_dataset: DatasetTableSpec | str,
    chunks: Sequence[ChunkInput],
    *,
    expected_start_date: date | None = None,
) -> LoadReport:
    """Atomically and idempotently ingest verified Parquet chunks into Option-A DuckDB tables."""
    if expected_start_date is not None:
        if isinstance(expected_start_date, datetime):
            expected_start_date = expected_start_date.date()
        elif not isinstance(expected_start_date, date):
            raise ValueError(f"expected_start_date must be a datetime.date or None: {expected_start_date!r}")
    spec = get_table_spec(spec_or_dataset) if isinstance(spec_or_dataset, str) else spec_or_dataset
    assert_writable_target(spec.schema, spec.table)
    _assert_dataset_target_binding(conn, spec)

    inserted_rows = loaded_chunks = skipped_chunks = 0
    total_rows = int(conn.execute(f"SELECT count(*) FROM {spec.sql_table}").fetchone()[0]) if _table_columns(conn, spec.schema, spec.table) else 0
    # Reject non-finite inputs across the batch before any per-chunk commit.
    pending: list[tuple[ChunkInput, str]] = []
    for chunk in chunks:
        actual_sha = compute_file_sha256(chunk.parquet_path)
        if actual_sha != chunk.sha256:
            raise ValueError(f"Parquet SHA-256 mismatch for {chunk.chunk_id!r}: manifest={chunk.sha256}, actual={actual_sha}")
        if (existing_sha := _lookup_chunk_sha(conn, spec.dataset, chunk.chunk_id)) is not None:
            if existing_sha == actual_sha:
                _assert_skip_target_exists(conn, spec, chunk.chunk_id)
                _assert_existing_calendar_start_boundary(conn, spec, expected_start_date)
                skipped_chunks += 1
                continue
            raise ValueError(f"Chunk SHA-256 drift for ({spec.dataset!r}, {chunk.chunk_id!r})")
        projection = _validated_chunk_projection(conn, spec, chunk)
        pending.append((chunk, projection))

    for chunk, projection in pending:
        with import_transaction(conn):
            imported_cols = _ensure_meta_tables(conn)
            _assert_dataset_target_binding(conn, spec)
            if (txn_sha := _lookup_chunk_sha(conn, spec.dataset, chunk.chunk_id)) is not None:
                if txn_sha == chunk.sha256:
                    _assert_skip_target_exists(conn, spec, chunk.chunk_id)
                    _assert_existing_calendar_start_boundary(conn, spec, expected_start_date)
                    skipped_chunks += 1
                    total_rows = int(conn.execute(f"SELECT count(*) FROM {spec.sql_table}").fetchone()[0])
                    continue
                raise ValueError(f"Chunk SHA-256 drift for ({spec.dataset!r}, {chunk.chunk_id!r})")
            added, chunk_rows = (
                _stage_and_insert_calendar(conn, spec, chunk, expected_start_date=expected_start_date)
                if spec.qualified_name == _CALENDAR_QUALIFIED
                else _stage_and_insert_standard(conn, spec, chunk, projection)
            )
            total_rows = _record_chunk_and_meta(conn, spec, chunk, chunk_rows, imported_cols)
        inserted_rows += added
        loaded_chunks += 1
    return LoadReport(spec.dataset, spec.qualified_name, inserted_rows, loaded_chunks, skipped_chunks, total_rows)


def upgrade_trading_calendar(
    conn: duckdb.DuckDBPyConnection,
    chunk: ChunkInput,
    *,
    expected_start_date: date | None = CALENDAR_CONTRACT_START_DATE,
) -> LoadReport:
    """Losslessly upgrade ``main.ref_trading_calendar`` from 3 columns to 6 columns with I2 checks."""
    return load_chunks(conn, get_table_spec("ref_trading_calendar"), [chunk], expected_start_date=expected_start_date)


def load_gapfill_duckdb(
    db_path: str | Path, spec_or_dataset: DatasetTableSpec | str, chunks: Sequence[ChunkInput], *, memory_limit: str | None = None
) -> LoadReport:
    """Acquire the exclusive DuckDB write lock and ingest gapfill chunks."""
    if isinstance(spec_or_dataset, str):
        ensure_all_table_specs_registered()
        spec = get_table_spec(spec_or_dataset)
    else:
        spec = spec_or_dataset
    resolved_limit = resolve_loader_memory_limit(memory_limit)
    with acquire_exclusive_write_conn(db_path) as session:
        session.conn.execute("SET memory_limit = ?", [resolved_limit])
        return load_chunks(session.conn, spec, chunks)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point ``load-gapfill-duckdb``."""
    parser = argparse.ArgumentParser(prog="load-gapfill-duckdb")
    parser.add_argument("--db", required=True)
    parser.add_argument("--dataset", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest")
    group.add_argument("--parquet")
    parser.add_argument("--chunk-id", default=None)
    parser.add_argument("--sha256", default=None)
    parser.add_argument("--expected-rows", type=int, default=None)
    parser.add_argument("--memory-limit", default=None)
    args = parser.parse_args(argv)
    if args.manifest:
        mpath = Path(args.manifest)
        payload = json.loads(mpath.read_text(encoding="utf-8"))
        items = payload["chunks"] if isinstance(payload, dict) and "chunks" in payload else payload
        if not isinstance(items, list):
            raise ValueError("Manifest JSON must be a list or {'chunks': [...]}")
        chunks = [
            ChunkInput(i["chunk_id"], Path(i["parquet_path"]) if Path(i["parquet_path"]).is_absolute() else mpath.parent / i["parquet_path"], i["sha256"], i.get("expected_rows"), i.get("repair_input_sha256"))
            for i in items
        ]
    else:
        if not args.chunk_id or not args.sha256:
            parser.error("--parquet requires both --chunk-id and --sha256")
        chunks = [ChunkInput(args.chunk_id, Path(args.parquet), args.sha256, args.expected_rows)]
    print(json.dumps(load_gapfill_duckdb(args.db, args.dataset, chunks, memory_limit=args.memory_limit).to_dict(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
