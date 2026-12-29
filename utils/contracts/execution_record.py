"""Unified backtest execution record contract (execution_record.v2).

Distinct from ``utils/contracts/execution_result.py`` (``execution_result.v1``):
``execution_result.v1`` is the subprocess invocation envelope; ``execution_record.v2``
is the directory-based backtest execution record (``record.json`` + 5 Parquet tables
``fills``, ``daily_positions``, ``equity``, ``costs``, ``cashflows``) using native
PyArrow types so isolated external backends can write directly without importing
repository code. ``execution_record.v1`` is retired and rejected fail-closed.

Unit convention: ``fills.qty`` and ``daily_positions.qty`` share the same unit
(contracts/lots for futures, shares for equities). ``fills.multiplier`` stores the
positive contract multiplier (``1.0`` for equities; contract multiplier for futures)
so notional turnover and mark-to-market equity can be recomputed from the record.

Threat model: ``write_execution_record`` serves trusted in-process callers writing
to Harness-owned execution directories. The parent directory is resolved once
(``record_dir.parent.resolve()``) and the full record is staged in an exclusive
temp directory inside that parent and published with a single ``os.rename``.
External backend outputs are validated on the read path, where
``_resolve_table_path`` rejects symlinks and escapes outside the record directory.
Concurrent same-host swaps of the parent directory during write are out of scope.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
import hashlib, json, math, os, re, shutil, tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "execution_record.v2"
RETIRED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"execution_record.v1"})
RECORD_METADATA_FILENAME = "record.json"
IMPORT_VERDICT_FILENAME = "import_verdict.json"
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_SIDES = frozenset({"buy", "sell", "BUY", "SELL"})
FILL_KINDS: frozenset[str] = frozenset({
    "regular", "liquidation_close", "liquidation_open", "expiry_settlement",
})
CASHFLOW_KINDS: frozenset[str] = frozenset({
    "funding", "dividend", "borrow_fee", "gas", "liquidation", "insurance_fund", "interest", "other",
})
ISOLATED_LIQUIDATION_ACCOUNTING_V1 = "isolated_insurance_cap_v1"
ISOLATED_INSURANCE_SHORTFALL_EPS: float = 1e-12
LIQUIDATION_ACCOUNTING_MODES: frozenset[str] = frozenset({
    ISOLATED_LIQUIDATION_ACCOUNTING_V1,
})
_TS_UTC = pa.timestamp("ns", tz="UTC")
_REQ_SHAS = ("bundle_hash", "signal_file_sha256", "snapshot_manifest_sha256", "backend_config_sha256")
_OPT_SHAS = ("strategy_source_sha256", "strategy_params_sha256")


class ExecutionRecordError(ValueError):
    """Domain error raised on fail-closed execution_record.v2 validation failure."""


class RetiredExecutionRecordError(ExecutionRecordError):
    """Raised when encountering retired execution_record.v1 or v2 records missing cashflows."""


class BackendId(str, Enum):
    """Canonical backtest backend identifiers."""
    VECTORBT_NATIVE = "vectorbt_native"
    NAUTILUS = "nautilus"
    VNPY = "vnpy"
    CRYPTO_PERP_NATIVE = "crypto_perp_native"


TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "fills": pa.schema([
        pa.field("fill_id", pa.string(), False), pa.field("timestamp_utc", _TS_UTC, False),
        pa.field("instrument_id", pa.string(), False), pa.field("side", pa.string(), False),
        pa.field("qty", pa.float64(), False), pa.field("price", pa.float64(), False),
        pa.field("multiplier", pa.float64(), False), pa.field("fee", pa.float64(), False),
        pa.field("leg_id", pa.string(), True), pa.field("spread_group_id", pa.string(), True),
        pa.field("fill_kind", pa.string(), True),
    ]),
    "daily_positions": pa.schema([
        pa.field("session_date", pa.string(), False), pa.field("instrument_id", pa.string(), False),
        pa.field("qty", pa.float64(), False),
    ]),
    "equity": pa.schema([
        pa.field("timestamp_utc", _TS_UTC, False), pa.field("session_date", pa.string(), False),
        pa.field("equity", pa.float64(), False), pa.field("pnl", pa.float64(), False),
    ]),
    "costs": pa.schema([
        pa.field("session_date", pa.string(), False), pa.field("commission", pa.float64(), False),
        pa.field("slippage", pa.float64(), False), pa.field("other", pa.float64(), False),
    ]),
    "cashflows": pa.schema([
        pa.field("cashflow_id", pa.string(), False), pa.field("timestamp_utc", _TS_UTC, False),
        pa.field("session_date", pa.string(), False), pa.field("instrument_id", pa.string(), True),
        pa.field("venue", pa.string(), True), pa.field("kind", pa.string(), False),
        pa.field("amount", pa.float64(), False), pa.field("currency", pa.string(), False),
        pa.field("fx_rate_to_base", pa.float64(), False),
    ]),
}
TABLE_NAMES: tuple[str, ...] = tuple(TABLE_SCHEMAS)


def empty_cashflows_table() -> pa.Table:
    """Return a schema-valid empty ``cashflows`` PyArrow table."""
    schema = TABLE_SCHEMAS["cashflows"]
    return pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)


@dataclass(frozen=True)
class ExecutionRecordMetadata:
    schema_version: str
    bundle_hash: str
    signal_file_sha256: str
    snapshot_manifest_sha256: str
    backend_id: BackendId
    backend_version: str
    backend_config_sha256: str
    tables: dict[str, dict[str, str]]
    strategy_source_sha256: str | None = None
    strategy_params_sha256: str | None = None
    periods_per_year: float | None = None
    calendar_id: str | None = None
    liquidation_accounting: str | None = None


@dataclass(frozen=True)
class ExecutionRecord:
    metadata: ExecutionRecordMetadata
    fills: pa.Table
    daily_positions: pa.Table
    equity: pa.Table
    costs: pa.Table
    cashflows: pa.Table


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_sha256(value: Any, field: str, *, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ExecutionRecordError(f"{field}: expected 64-char lowercase hex sha256, got {value!r}")
    return value


def _check_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExecutionRecordError(f"{field}: must be a non-empty string")
    return value


def _resolve_table_path(record_dir: Path, filename: Any, table_name: str) -> Path:
    if not isinstance(filename, str) or not filename.strip() or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ExecutionRecordError(f"tables.{table_name}.file: invalid relative filename {filename!r}")
    candidate = record_dir / filename
    if candidate.is_symlink() or not candidate.resolve().is_relative_to(record_dir.resolve()) or not candidate.resolve().is_file():
        if table_name == "cashflows" and not candidate.is_symlink() and not candidate.exists():
            raise RetiredExecutionRecordError(
                f"tables.cashflows.file: missing ({filename!r}); regenerate/upgrade artifact to {SCHEMA_VERSION}"
            )
        raise ExecutionRecordError(f"tables.{table_name}.file: missing, symlink, or outside record dir ({filename!r})")
    return candidate.resolve()


def _to_raw_table(data: pa.Table | pd.DataFrame | Mapping[str, Sequence[Any]], name: str) -> pa.Table:
    if isinstance(data, pa.Table):
        return data
    if isinstance(data, pd.DataFrame):
        dups = data.columns[data.columns.duplicated()]
        if len(dups):
            raise ExecutionRecordError(f"{name}.{dups[0]}: duplicate column name")
        return pa.Table.from_pandas(data, preserve_index=False)
    if isinstance(data, Mapping):
        return pa.table(data)
    raise ExecutionRecordError(f"{name}: expected pyarrow.Table, DataFrame, or column mapping")


def _coerce_table(raw: pa.Table, name: str) -> pa.Table:
    schema = TABLE_SCHEMAS[name]
    cols: list[pa.Array] = []
    for f in schema:
        col = raw[f.name]
        if pa.types.is_timestamp(f.type) and (not pa.types.is_timestamp(col.type) or col.type.tz is None):
            raise ExecutionRecordError(f"{name}.{f.name}: expected UTC timestamp column, got {col.type}")
        try:
            cols.append(col.cast(f.type))
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, ValueError) as exc:
            raise ExecutionRecordError(f"{name}.{f.name}: incompatible column type {col.type} ({exc})") from exc
    return pa.Table.from_arrays(cols, schema=schema)


def _validate_dates(col: pa.ChunkedArray, table_name: str) -> list[str]:
    values = col.to_pylist()
    for val in values:
        if not isinstance(val, str) or not _DATE_RE.fullmatch(val):
            raise ExecutionRecordError(f"{table_name}.session_date: invalid YYYY-MM-DD value {val!r}")
        try:
            date.fromisoformat(val)
        except ValueError as exc:
            raise ExecutionRecordError(f"{table_name}.session_date: invalid calendar date {val!r}") from exc
    if any(a > b for a, b in zip(values, values[1:])):
        raise ExecutionRecordError(f"{table_name}.session_date: non-monotonic order")
    return values


def _validate_ts(col: pa.ChunkedArray, table_name: str) -> np.ndarray:
    ts_ns = col.cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
    if len(ts_ns) > 1 and bool(np.any(ts_ns[:-1] > ts_ns[1:])):
        raise ExecutionRecordError(f"{table_name}.timestamp_utc: non-monotonic order")
    return ts_ns


def _check_nonempty(col: pa.ChunkedArray, label: str) -> list[str]:
    vals = col.to_pylist()
    if any(not s.strip() for s in vals):
        raise ExecutionRecordError(f"{label}: must not contain empty strings")
    return vals


def _validate_table(table: pa.Table, name: str) -> pa.Table:
    seen: set[str] = set()
    for col_name in table.column_names:
        if col_name in seen:
            raise ExecutionRecordError(f"{name}.{col_name}: duplicate column name")
        seen.add(col_name)
    schema = TABLE_SCHEMAS[name]
    if name == "fills" and "fill_kind" not in table.column_names:
        table = table.append_column("fill_kind", pa.nulls(table.num_rows, type=pa.string()))
    if missing := [f"{name}.{f.name}" for f in schema if f.name not in table.column_names]:
        raise ExecutionRecordError(f"{name}: missing required column(s): {missing}")
    for f in schema:
        col = table[f.name]
        if not f.nullable and col.null_count > 0:
            raise ExecutionRecordError(f"{name}.{f.name}: contains {col.null_count} null value(s)")
        if pa.types.is_string(f.type) and not (
            pa.types.is_string(col.type)
            or pa.types.is_large_string(col.type)
            or (f.nullable and pa.types.is_null(col.type))
        ):
            raise ExecutionRecordError(f"{name}.{f.name}: expected string column, got {col.type}")
        if pa.types.is_floating(f.type) and not (pa.types.is_floating(col.type) or pa.types.is_integer(col.type)):
            raise ExecutionRecordError(f"{name}.{f.name}: expected numeric column, got {col.type}")
        if pa.types.is_timestamp(f.type) and (not pa.types.is_timestamp(col.type) or col.type.tz is None):
            raise ExecutionRecordError(f"{name}.{f.name}: expected UTC timestamp column, got {col.type}")
    canonical = _coerce_table(table, name)
    for f in schema:
        if pa.types.is_floating(f.type):
            arr = canonical[f.name].to_numpy(zero_copy_only=False)
            if len(arr) and not bool(np.all(np.isfinite(arr))):
                raise ExecutionRecordError(f"{name}.{f.name}: contains non-finite value (NaN or Inf)")
    if name == "fills":
        fids = _check_nonempty(canonical["fill_id"], "fills.fill_id")
        if len(set(fids)) != len(fids):
            raise ExecutionRecordError("fills.fill_id: duplicate primary key")
        _validate_ts(canonical["timestamp_utc"], name)
        _check_nonempty(canonical["instrument_id"], "fills.instrument_id")
        if bad := [s for s in canonical["side"].to_pylist() if s not in _VALID_SIDES]:
            raise ExecutionRecordError(f"fills.side: invalid side value {bad[0]!r}")
        mult = canonical["multiplier"].to_numpy(zero_copy_only=False)
        if len(mult) and bool(np.any(mult <= 0.0)):
            raise ExecutionRecordError("fills.multiplier: must be strictly > 0")
        if bad_fk := [k for k in canonical["fill_kind"].to_pylist() if k is not None and k not in FILL_KINDS]:
            raise ExecutionRecordError(f"fills.fill_kind: invalid fill_kind {bad_fk[0]!r}")
    elif name == "daily_positions":
        dates, insts = _validate_dates(canonical["session_date"], name), _check_nonempty(canonical["instrument_id"], "daily_positions.instrument_id")
        if len(set(zip(dates, insts))) != len(dates):
            raise ExecutionRecordError("daily_positions.(session_date, instrument_id): duplicate primary key")
    elif name == "equity":
        ts_ns = _validate_ts(canonical["timestamp_utc"], name)
        if len(ts_ns) > 1 and bool(np.any(ts_ns[:-1] == ts_ns[1:])):
            raise ExecutionRecordError("equity.timestamp_utc: duplicate primary key")
        _validate_dates(canonical["session_date"], name)
    elif name == "costs":
        dates = _validate_dates(canonical["session_date"], name)
        if len(set(dates)) != len(dates):
            raise ExecutionRecordError("costs.session_date: duplicate primary key")
    elif name == "cashflows":
        cids = _check_nonempty(canonical["cashflow_id"], "cashflows.cashflow_id")
        if len(set(cids)) != len(cids):
            raise ExecutionRecordError("cashflows.cashflow_id: duplicate primary key")
        _validate_ts(canonical["timestamp_utc"], name)
        _validate_dates(canonical["session_date"], name)
        for col_name in ("instrument_id", "venue"):
            if any(v is not None and not v.strip() for v in canonical[col_name].to_pylist()):
                raise ExecutionRecordError(f"cashflows.{col_name}: must not contain empty strings")
        if bad_k := [k for k in canonical["kind"].to_pylist() if k not in CASHFLOW_KINDS]:
            raise ExecutionRecordError(f"cashflows.kind: invalid kind {bad_k[0]!r}")
        _check_nonempty(canonical["currency"], "cashflows.currency")
        fx = canonical["fx_rate_to_base"].to_numpy(zero_copy_only=False)
        if len(fx) and bool(np.any(fx <= 0.0)):
            raise ExecutionRecordError("cashflows.fx_rate_to_base: must be strictly > 0")
    return canonical


def _check_opt_pos_float(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ExecutionRecordError(f"{field}: must be a finite number > 0, got {value!r}")
    return float(value)


def _parse_metadata(raw: Any) -> ExecutionRecordMetadata:
    if not isinstance(raw, Mapping):
        raise ExecutionRecordError("record.json: root must be a JSON object")
    raw_ver = raw.get("schema_version")
    if raw_ver in RETIRED_SCHEMA_VERSIONS:
        raise RetiredExecutionRecordError(
            f"schema_version: {raw_ver} is retired; regenerate/upgrade artifact to {SCHEMA_VERSION}"
        )
    if raw_ver != SCHEMA_VERSION:
        raise ExecutionRecordError(f"schema_version: expected {SCHEMA_VERSION!r}, got {raw_ver!r}")
    req = {k: _check_sha256(raw.get(k), k, required=True) for k in _REQ_SHAS}
    opt = {k: _check_sha256(raw.get(k), k, required=False) for k in _OPT_SHAS}
    ppy = _check_opt_pos_float(raw.get("periods_per_year"), "periods_per_year")
    cal_id = _check_str(raw["calendar_id"], "calendar_id") if raw.get("calendar_id") is not None else None
    raw_liq_acct = raw.get("liquidation_accounting")
    if raw_liq_acct is None:
        liq_acct = None
    else:
        liq_acct = _check_str(raw_liq_acct, "liquidation_accounting")
        if liq_acct not in LIQUIDATION_ACCOUNTING_MODES:
            raise ExecutionRecordError(
                f"liquidation_accounting: unsupported mode {liq_acct!r}; expected one of {sorted(LIQUIDATION_ACCOUNTING_MODES)}"
            )
    try:
        backend_id = BackendId(raw.get("backend_id"))
    except ValueError as exc:
        raise ExecutionRecordError(f"backend_id: invalid backend identifier {raw.get('backend_id')!r}") from exc
    backend_version = _check_str(raw.get("backend_version"), "backend_version")
    raw_tables = raw.get("tables")
    if not isinstance(raw_tables, Mapping):
        raise ExecutionRecordError("tables: must be a mapping")
    tables: dict[str, dict[str, str]] = {}
    for name in TABLE_NAMES:
        entry = raw_tables.get(name)
        if not isinstance(entry, Mapping):
            if name == "cashflows":
                raise RetiredExecutionRecordError(
                    f"tables.cashflows: missing table descriptor; regenerate/upgrade artifact to {SCHEMA_VERSION}"
                )
            raise ExecutionRecordError(f"tables.{name}: missing table descriptor")
        fname = _check_str(entry.get("file"), f"tables.{name}.file")
        sha = _check_sha256(entry.get("sha256"), f"tables.{name}.sha256", required=True)
        assert sha is not None
        tables[name] = {"file": fname, "sha256": sha}
    return ExecutionRecordMetadata(
        SCHEMA_VERSION, req["bundle_hash"] or "", req["signal_file_sha256"] or "",
        req["snapshot_manifest_sha256"] or "", backend_id, backend_version,
        req["backend_config_sha256"] or "", tables, opt["strategy_source_sha256"], opt["strategy_params_sha256"],
        ppy, cal_id, liq_acct,
    )


def _read_and_validate(path: str | Path) -> ExecutionRecord:
    record_dir = Path(path)
    meta_path = record_dir / RECORD_METADATA_FILENAME
    if not record_dir.is_dir() or not meta_path.is_file() or meta_path.is_symlink():
        raise ExecutionRecordError(f"record.json: missing or invalid execution record directory ({record_dir})")
    try:
        metadata = _parse_metadata(json.loads(meta_path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExecutionRecordError(f"record.json: failed to parse JSON ({exc})") from exc
    loaded: dict[str, pa.Table] = {}
    for name in TABLE_NAMES:
        entry = metadata.tables[name]
        table_path = _resolve_table_path(record_dir, entry["file"], name)
        if (actual := _file_sha256(table_path)) != entry["sha256"]:
            raise ExecutionRecordError(f"tables.{name}.sha256: mismatch (expected {entry['sha256']}, got {actual})")
        try:
            loaded[name] = _validate_table(pq.read_table(table_path), name)
        except (OSError, pa.ArrowInvalid, pa.ArrowException) as exc:
            raise ExecutionRecordError(f"{name}: failed to read parquet ({exc})") from exc
    return ExecutionRecord(
        metadata, loaded["fills"], loaded["daily_positions"], loaded["equity"], loaded["costs"], loaded["cashflows"],
    )


def validate_execution_record(path: str | Path) -> ExecutionRecordMetadata:
    """Validate an ``execution_record.v2`` directory fail-closed and return its metadata."""
    return _read_and_validate(path).metadata


def read_execution_record(path: str | Path) -> ExecutionRecord:
    """Validate and load an ``execution_record.v2`` directory into memory."""
    return _read_and_validate(path)


load_execution_record = read_execution_record


def write_execution_record(
    path: str | Path, *,
    fills: pa.Table | pd.DataFrame | Mapping[str, Sequence[Any]],
    daily_positions: pa.Table | pd.DataFrame | Mapping[str, Sequence[Any]],
    equity: pa.Table | pd.DataFrame | Mapping[str, Sequence[Any]],
    costs: pa.Table | pd.DataFrame | Mapping[str, Sequence[Any]],
    cashflows: pa.Table | pd.DataFrame | Mapping[str, Sequence[Any]] | None = None,
    bundle_hash: str, signal_file_sha256: str, snapshot_manifest_sha256: str,
    backend_id: BackendId | str, backend_version: str, backend_config_sha256: str,
    strategy_source_sha256: str | None = None, strategy_params_sha256: str | None = None,
    periods_per_year: float | None = None, calendar_id: str | None = None,
    liquidation_accounting: str | None = None,
) -> Path:
    """Validate and write an ``execution_record.v2`` directory (``record.json`` + 5 Parquet tables)."""
    cf_input = empty_cashflows_table() if cashflows is None else cashflows
    validated = {
        name: _validate_table(_to_raw_table(tbl, name), name)
        for name, tbl in (
            ("fills", fills), ("daily_positions", daily_positions),
            ("equity", equity), ("costs", costs), ("cashflows", cf_input),
        )
    }
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "bundle_hash": bundle_hash,
        "signal_file_sha256": signal_file_sha256, "snapshot_manifest_sha256": snapshot_manifest_sha256,
        "backend_id": backend_id.value if isinstance(backend_id, BackendId) else backend_id,
        "backend_version": backend_version, "backend_config_sha256": backend_config_sha256,
        "tables": {name: {"file": f"{name}.parquet", "sha256": "0" * 64} for name in TABLE_NAMES},
    }
    for k, v in (
        ("strategy_source_sha256", strategy_source_sha256),
        ("strategy_params_sha256", strategy_params_sha256),
        ("periods_per_year", periods_per_year),
        ("calendar_id", calendar_id),
        ("liquidation_accounting", liquidation_accounting),
    ):
        if v is not None:
            payload[k] = v
    _parse_metadata(payload)

    record_dir = Path(path)
    if not record_dir.name or record_dir.name in (".", ".."):
        raise ExecutionRecordError(f"record_dir: invalid target directory name ({record_dir})")
    parent = record_dir.parent.resolve()
    target_path = parent / record_dir.name
    if os.path.lexists(target_path):
        raise ExecutionRecordError(f"record_dir: target already exists ({target_path}); refusing overwrite")

    parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".exec_record_tmp_", dir=parent))
    try:
        for name, table in validated.items():
            out_path = staging_dir / f"{name}.parquet"
            pq.write_table(table, out_path)
            payload["tables"][name] = {"file": f"{name}.parquet", "sha256": _file_sha256(out_path)}
        (staging_dir / RECORD_METADATA_FILENAME).write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
        os.rename(staging_dir, target_path)
    except (OSError, pa.ArrowException, ValueError, RuntimeError):
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return target_path
