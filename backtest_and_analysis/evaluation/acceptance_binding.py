"""Read-only acceptance checks for isolated native bar materializations."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import re
import struct
import sys
import threading
from collections import OrderedDict
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from utils.data_store import quote
from utils.market_db.errors import MarketDbProfileError
from utils.market_db.storage import read_market_db_profile
from utils.market_factor.schema import TABLE_COLUMNS, canonical_float_bits
from utils.session_calendar import SessionCalendar, overrides_cache_key
from utils.time_axis.frequency import Frequency

SNAPSHOT_MODE_FULL = "full_sha256"
SNAPSHOT_MODE_FROZEN_READONLY = "frozen_readonly_profile"
VALID_SNAPSHOT_MODES = (SNAPSHOT_MODE_FULL, SNAPSHOT_MODE_FROZEN_READONLY)

_FULL_HASH_CHUNK_BYTES = _SAMPLED_HEAD_BYTES = _SAMPLED_TAIL_BYTES = 1024 * 1024
_SAMPLED_INTERIOR_COUNT = 14
_SAMPLED_INTERIOR_BLOCK_BYTES = 256 * 1024
_SAMPLED_BLOCKS_DOMAIN_PREFIX = b"alphakiln.db_sampled_blocks.v1\0"
_FULL_VERIFICATION_SCOPE = "full_file_byte_digest"
_FROZEN_VERIFICATION_SCOPE = "readonly_fd_metadata_profile_table_summaries_and_sampled_blocks"
_TABLE_SUMMARY_DATE_COLUMNS = ("trade_date", "timestamp_utc", "session_date", "report_date", "pub_date", "date")
_PROFILE_META_TABLES = frozenset({"market_db_profile", "market_db_profile_history"})
_META_DATASET_COLUMNS = ("dataset_id", "target_table", "physical_table", "version", "source", "follow_head", "source_table")
_STAT_FIELDS = ("db_size", "db_mtime_ns", "db_device", "db_inode")
_FROZEN_ONLY_FIELDS = (
    "db_id", "db_profile_hash", "db_data_version", "db_sampled_blocks_sha256", "db_sampled_bytes",
    "db_table_summaries", "db_table_summaries_sha256", "db_snapshot_fingerprint_sha256", "db_snapshot_attestation",
)
_FROZEN_SNAPSHOT_FIELDS = ("db_snapshot_mode", *_STAT_FIELDS, *_FROZEN_ONLY_FIELDS)
_FROZEN_FINGERPRINT_KEYS = (
    "db_snapshot_mode", "db_id", "db_profile_hash", "db_data_version", *_STAT_FIELDS,
    "db_sampled_blocks_sha256", "db_sampled_bytes", "db_table_summaries_sha256",
)
_SHA256_RE = re.compile("[0-9a-f]{64}")
_FROZEN_METADATA_CACHE_MAXSIZE = 32
_FROZEN_METADATA_CACHE_LOCK = threading.Lock()
_FROZEN_METADATA_CACHE: OrderedDict[
    tuple[int, int, int, int, int, str, str, int],
    tuple[str, dict[str, dict[str, Any]], str],
] = OrderedDict()


def normalize_snapshot_mode(value: str | None) -> str:
    """Validate an explicit database snapshot mode, defaulting None to full_sha256."""
    if value is None:
        return SNAPSHOT_MODE_FULL
    if isinstance(value, str) and value in VALID_SNAPSHOT_MODES:
        return value
    raise ValueError("Invalid acceptance evidence: db_snapshot_mode")


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _require(condition, field):
    if not condition:
        raise ValueError(f"Invalid acceptance evidence: {field}")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _string(value):
    if pd.isna(value):
        return struct.pack("<i", -1)
    data = value.encode("utf-8")
    return struct.pack("<I", len(data)) + data


def compute_canonical_data_sha256(store, *, factor_id, factor_identity_hash, expected_grid, batch_ids=None):
    """Hash a frozen two-column UTC grid and verified store, independent of physical layout."""
    _require(store.verify_store()["ok"] is True, "verify_store")
    query = dict(factor_id=factor_id, factor_identity_hash=factor_identity_hash)
    identities = store.list_identities(**query)
    _require(len(identities) == 1, "identity")
    identity = identities.drop(columns=["created_at", "batch_id", "shard_name"], errors="ignore")
    stable = identity.astype(object).where(identity.notna(), None).iloc[0].to_dict()
    stable["identity_payload_json"] = json.loads(stable["identity_payload_json"])
    metadata_bytes = _json(stable)
    digest = hashlib.sha256(struct.pack("<I", len(metadata_bytes)) + metadata_bytes)
    frame = store.read_factor_values(**query).loc[:, list(TABLE_COLUMNS)]
    if batch_ids is not None:
        batches = set(batch_ids)
        _require(batches and batches <= set(frame.batch_id), "batch_ids")
        frame = frame[frame.batch_id.isin(batches)]
    keys = ["instrument_id", "timestamp_utc"]
    grid = expected_grid[keys].copy()
    _require(len(grid) and not grid.isna().any().any() and not grid.duplicated().any(), "expected_grid")
    _require(isinstance(grid.timestamp_utc.dtype, pd.DatetimeTZDtype), "UTC grid")
    grid["timestamp_utc"] = grid.timestamp_utc.dt.tz_convert("UTC").dt.as_unit("ns")
    rows = grid.merge(frame, how="left", on=keys, validate="1:1", indicator=True).sort_values(keys)
    present = rows["_merge"].eq("both").to_numpy()
    _require(present.sum() == len(frame), "unexpected store keys")
    values = rows.factor_value.to_numpy(dtype=float, na_value=np.nan)
    _require(not np.isinf(values).any(), "infinite factor value")
    bits = canonical_float_bits(values)
    fields = [c for c in TABLE_COLUMNS if c not in (*keys, "factor_value", "created_at", "batch_id")]
    for i, row in enumerate(rows[keys + fields].itertuples(index=False, name=None)):
        instrument, timestamp, *metadata = row
        state = 0 if not present[i] else (1 if np.isnan(values[i]) else 2)
        digest.update(_string(instrument))
        digest.update(struct.pack("<qB", timestamp.value, state))
        if state:
            digest.update(b"".join(map(_string, metadata)))
            digest.update(struct.pack("<Q", bits[i]))
    return digest.hexdigest()


def raw_hashes(store, receipt):
    """Capture write-time byte digests separately from logical equivalence."""
    files = [store.identities_path, store.batches_path]
    for part in receipt["shards_written"]:
        path = (store.parquet_root / part).resolve()
        _require(path.is_relative_to(store.parquet_root), "shard path")
        files.append(path)
    return {str(p.relative_to(store.root)): _file(p) for p in files} | {"receipt": _sha(_json(receipt))}


def _cache(paths):
    _require(isinstance(paths, list) and paths, "effective_cache_paths")
    for item in paths:
        _require(isinstance(item, dict) and set(item) == {"name", "path", "cache_enabled", "cache_hit"}
                 and _text(item["name"]) and type(item["cache_enabled"]) is bool
                 and (item["path"] is None and not item["cache_enabled"] or _text(item["path"]))
                 and item["cache_hit"] is False, "cache miss")


def _materialization_paths(evidence):
    paths = evidence.get("effective_cache_paths")
    _cache(paths)
    directories = {item["name"]: item["path"] for item in paths}
    expected = {"factor_value", "panel", "shared", "causal_gate", "quant_cache", "forward_returns"}
    _require(directories.keys() == expected and len(paths) == len(expected), "incomplete cache paths")
    _require(_text(directories["quant_cache"]), "quant cache")
    root = Path(directories["quant_cache"])
    _require(root.is_absolute() and directories["forward_returns"] == str((root / "forward_returns").resolve())
             and directories["panel"] == directories["causal_gate"] == str((root / "factor_values").resolve()),
             "configured cache directories")
    return paths


def _materialized(*, store, evidence, expected_grid):
    _materialization_paths(evidence)
    r = evidence["receipt"]
    _require(evidence["factor_identity_hash"] == r["factor_identity_hash"], "factor_identity_hash")
    _require(type(r["inserted"]) is int and r["inserted"] > 0 and type(r["skipped"]) is int
             and r["skipped"] == 0 and r["shards_written"], "write receipt")
    _require(evidence["store_was_empty"] is True and
             Path(evidence["factor_values_store"]).resolve() == store.root, "store root")
    _require(raw_hashes(store, r) == evidence["raw_sha256"], "raw_sha256")
    batch = json.loads(store.batches_path.read_bytes())
    for field in ("batch_id", "factor_id", "factor_identity_hash", "frequency", "session_view", "created_at"):
        _require(batch[field] == r[field], field)
    _require(batch["row_count"] == r["inserted"] and
             [s["part_path"] for s in batch["shards"]] == r["shards_written"], "shards")
    _require(len(store.list_identities()) == 1, "isolated identity")
    return compute_canonical_data_sha256(
        store, factor_id=r["factor_id"], factor_identity_hash=r["factor_identity_hash"],
        expected_grid=expected_grid, batch_ids=[r["batch_id"]],
    )


def _members(ids):
    _require(isinstance(ids, list) and ids and all(map(_text, ids)), "period pools")
    return sorted(set(ids))


def _pool_map(pools):
    _require(isinstance(pools, dict) and pools and all(map(_text, pools)), "period pools")
    normalized = {}
    for key, ids in pools.items():
        _require(isinstance(ids, list) and all(map(_text, ids)), "period pools")
        normalized[key] = sorted(set(ids))
    _require(any(normalized.values()), "period pools")
    return normalized


def _launch_paths(run):
    evidence = run["evidence"]
    paths = _materialization_paths(evidence)
    roots = {run["store"].root.resolve()}
    for path in [item["path"] for item in paths] + [evidence.get("output_root")]:
        if path is not None:
            _require(_text(path) and Path(path).is_absolute(), "launch path")
            roots.add(Path(path).resolve())
    return roots


def _cold_config(run):
    config_bytes, raw = run.get("config_bytes"), run.get("execution_result_bytes")
    _require(isinstance(config_bytes, bytes) and isinstance(raw, bytes), "cold launch artifacts")
    evidence = run["evidence"]
    # The orchestrator adds launch metadata after the worker emits its analysis item.
    item = evidence.copy()
    for key in ("execution_id", "config_sha256", "output_root", "execution", "dependency_closure_sha256",
                "closure_hashes", "commit_sha", "analysis_mode"):
        item.pop(key, None)
    result = _execution_artifact(raw, config_bytes, item)
    _require(result.get("execution_id") == evidence["execution_id"], "execution_id")
    _require(result["config_sha256"] == evidence["config_sha256"], "config_sha256")
    config = json.loads(config_bytes)
    _require(isinstance(config, dict), "config")
    period, outputs = config.get("analysis_period"), config.get("results_database")
    _require(isinstance(period, dict) and all(period.get(k) == evidence[k] for k in ("start_date", "end_date")),
             "config window")
    _require(isinstance(outputs, dict) and _text(outputs.get("factor_values_store"))
             and Path(outputs["factor_values_store"]).resolve() == run["store"].root, "config store")
    # Only per-launch write locations may differ. Keep all input paths and settings.
    for key in ("factor_values_store", "duckdb_path", "parquet_dir"):
        outputs.pop(key, None)
    return _sha(_json(config))


def verify_dual_cold_start(cold_run_1, cold_run_2):
    """Compare independently sampled launches before re-reading the stores.

    Supply config_bytes and execution_result_bytes alongside each store.
    Enrich evidence with its raw config digest, dependency closure digest,
    execution settings, launch ID and output_root when supplied.
    """
    a, b = cold_run_1["evidence"], cold_run_2["evidence"]
    modes = []
    for evidence in (a, b):
        modes.append(_validate_snapshot_evidence(evidence))
        for field in ("factor_source_sha256", "dependency_closure_sha256", "config_sha256"):
            digest = evidence.get(field)
            _require(_text(digest) and _is_sha256_hex(digest), field)
        _require(isinstance(evidence.get("execution"), dict) and evidence["execution"], "execution")
        _require(_text(evidence.get("execution_id")), "execution_id")
    mode_a, mode_b = modes
    _require(mode_a == mode_b, "db_snapshot_mode")
    _require(a["execution_id"] != b["execution_id"], "independent execution_id")
    _require((a.get("output_root") is None) == (b.get("output_root") is None), "output_root")
    first, second = _launch_paths(cold_run_1), _launch_paths(cold_run_2)
    _require(all(not x.is_relative_to(y) and not y.is_relative_to(x)
                 for x in first for y in second), "independent roots and cache paths")
    _require(a["receipt"] != b["receipt"] and
             a["raw_sha256"].get("batches.jsonl") != b["raw_sha256"].get("batches.jsonl"),
             "independent write receipts")
    for field in ("factor_source_sha256", "dependency_closure_sha256",
                  "provider", "slot_id", "slot_config_hash", "calendar_id", "calendar_hash", "profile_hash",
                  "adjustment_policy", "frequency", "output_frequency", "start_date", "end_date", "execution"):
        _require(a.get(field) is not None and _json(a[field]) == _json(b.get(field)), field)
    if mode_a == SNAPSHOT_MODE_FULL:
        _require(a.get("db_snapshot_sha256") is not None and a["db_snapshot_sha256"] == b.get("db_snapshot_sha256"),
                 "db_snapshot_sha256")
        for field in ("db_size", "db_mtime_ns", "db_device", "db_inode"):
            _require(_json(a.get(field)) == _json(b.get(field)), field)
    else:
        for field in _FROZEN_SNAPSHOT_FIELDS:
            _require(a.get(field) is not None and _json(a[field]) == _json(b.get(field)), field)
        _require(a["db_profile_hash"] == a["profile_hash"] and b["db_profile_hash"] == b["profile_hash"],
                 "db_profile_hash")
    for field in ("commit_sha", "closure_hashes", "analysis_mode"):
        _require(_json(a.get(field)) == _json(b.get(field)), field)
    _require(_pool_map(a.get("period_pools_map_mat")) == _pool_map(b.get("period_pools_map_mat")), "period pools")
    _require(_cold_config(cold_run_1) == _cold_config(cold_run_2), "frozen config")

    def read(run):
        return _materialized(store=run["store"], evidence=run["evidence"], expected_grid=run["expected_grid"])

    left = read(cold_run_1)
    _require(left == read(cold_run_2), "canonical_data_sha256")
    return left


def factor_source_sha256(factor_cls) -> str | None:
    """Check the source on disk against the bytes compiled by FactorLoader."""
    module = sys.modules.get(factor_cls.__module__)
    path = getattr(module, "__file__", None)
    if not path:
        try:
            path = inspect.getsourcefile(factor_cls)
        except (TypeError, OSError):
            return None
    if not path or not Path(path).is_file():
        return None
    digest = _file(Path(path))
    if hasattr(module, "__factor_source_sha256__"):
        _require(module.__factor_source_sha256__ == digest and
                 any(obj is factor_cls for obj in vars(module).values()), "factor source changed after load")
    return digest


def capture_inputs(connection, *, commit_sha, closure, execution, snapshot_mode: str = SNAPSHOT_MODE_FULL):
    """Sample the active DuckDB file and the independently resolved dependency closure.

    Call in each stage with the opened connection, observed revision, a mapping
    of stable dependency names to files and resolved common execution settings.
    """
    mode = normalize_snapshot_mode(snapshot_mode)
    _require(closure and execution, "closure and execution")
    _require(re.fullmatch("[0-9a-f]{40}", commit_sha), "commit_sha")
    hashes = {name: _file(Path(file)) for name, file in closure.items()}
    return dict(commit_sha=commit_sha, closure_hashes=hashes, dependency_closure_sha256=_sha(_json(hashes)),
                execution=json.loads(_json(execution))) | database_snapshot(connection, snapshot_mode=mode)


def _current_database(connection):
    return connection.execute(
        "SELECT database_name, path, readonly FROM duckdb_databases() WHERE database_name=current_database()"
    ).fetchone()


def try_database_snapshot(connection, *, snapshot_mode: str = SNAPSHOT_MODE_FULL) -> dict[str, Any] | None:
    """Ordinary execution may proceed without a verifiable physical snapshot in default full_sha256 mode."""
    mode = normalize_snapshot_mode(snapshot_mode)
    if mode == SNAPSHOT_MODE_FROZEN_READONLY:
        _require(connection is not None, "opened read-only database")
        return database_snapshot(connection, snapshot_mode=mode)
    if connection is None or not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        return None
    _, path, readonly = _current_database(connection)
    return database_snapshot(connection, snapshot_mode=mode) if path and readonly else None


def _open_readonly_database_fd(connection) -> tuple[str, Path, os.stat_result, int]:
    catalog, path, readonly = _current_database(connection)
    _require(path and readonly, "opened read-only database")
    database = Path(path).resolve(strict=True)
    before = database.stat()
    _require(before.st_size > 0 and before.st_mtime_ns > 0 and before.st_ctime_ns >= 0, "snapshot")
    directory = Path("/dev/fd")
    _require(directory.is_dir() and hasattr(os, "pread"), "open database descriptor unavailable")
    matches = []
    for entry in directory.iterdir():
        if not entry.name.isdecimal():
            continue
        fd = int(entry.name)
        try:
            info = os.fstat(fd)
        except OSError:
            continue  # The descriptor used to enumerate the directory may already be closed.
        if os.path.samestat(info, before):
            matches.append(fd)
        elif not info.st_nlink and Path("/proc/self/fd").is_dir():
            _require(os.readlink(entry) != f"{database} (deleted)", "replaced database")
    _require(len(matches) == 1, "ambiguous or replaced database descriptor")
    fd, = matches
    return catalog, database, before, fd


def _verify_unchanged_database_fd(
    fd: int, database: Path, before: os.stat_result, *, expected_size: int | None = None
) -> None:
    size = before.st_size if expected_size is None else expected_size
    for after in (os.fstat(fd), database.stat()):
        _require(
            os.path.samestat(before, after)
            and size == before.st_size == after.st_size
            and before.st_mtime_ns == after.st_mtime_ns
            and before.st_ctime_ns == after.st_ctime_ns,
            "snapshot changed",
        )


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    buf = bytearray()
    while len(buf) < length:
        block = os.pread(fd, length - len(buf), offset + len(buf))
        _require(bool(block), "snapshot changed")
        buf.extend(block)
    _require(len(buf) == length, "snapshot changed")
    return bytes(buf)


def _sampled_block_ranges(size: int) -> list[tuple[int, int]]:
    head, tail = _SAMPLED_HEAD_BYTES, _SAMPLED_TAIL_BYTES
    count, block_len = _SAMPLED_INTERIOR_COUNT, _SAMPLED_INTERIOR_BLOCK_BYTES
    _require(size > 0 and head > 0 and tail > 0 and count > 0 and block_len > 0, "snapshot sampling bounds")
    if size <= head + tail:
        return [(off, min(_FULL_HASH_CHUNK_BYTES, size - off)) for off in range(0, size, _FULL_HASH_CHUNK_BYTES)]
    span = size - head - tail
    if span <= count * block_len:
        mid = [(off, min(block_len, size - tail - off)) for off in range(head, size - tail, block_len)]
    elif count == 1:
        mid = [(head + (span - block_len) // 2, block_len)]
    else:
        mid = [(head + (i * (span - block_len)) // (count - 1), block_len) for i in range(count)]
    return [(0, head), *mid, (size - tail, tail)]


def _sampled_blocks_digest(fd: int, before: os.stat_result) -> tuple[str, int]:
    digest = hashlib.sha256(_SAMPLED_BLOCKS_DOMAIN_PREFIX)
    digest.update(struct.pack("<QQQ", before.st_size, before.st_mtime_ns, before.st_ctime_ns))
    sampled_bytes = 0
    for offset, length in _sampled_block_ranges(before.st_size):
        block = _pread_exact(fd, length, offset)
        digest.update(struct.pack("<QQ", offset, len(block)) + block)
        sampled_bytes += len(block)
    return digest.hexdigest(), sampled_bytes


def _scalar_value(value: Any, *, preserve_scalar: bool = False) -> Any:
    if value is None or (preserve_scalar and isinstance(value, (bool, int))):
        return value
    if isinstance(value, datetime):
        return (value.astimezone(timezone.utc) if value.tzinfo is not None else value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    return text if preserve_scalar else (text or None)


def _frozen_attestation(*, sampled_bytes: int, total_bytes: int, table_count: int) -> dict[str, Any]:
    return {
        "snapshot_mode": SNAPSHOT_MODE_FROZEN_READONLY,
        "verification_scope": _FROZEN_VERIFICATION_SCOPE,
        "covers_full_file_bytes": False,
        "sampled_bytes": sampled_bytes,
        "total_bytes": total_bytes,
        "table_count_verified": table_count,
    }


def _frozen_snapshot_fingerprint(mapping: dict[str, Any]) -> str:
    return _sha(_json({key: mapping[key] for key in _FROZEN_FINGERPRINT_KEYS}))


def _collect_frozen_metadata(connection, catalog: str, profile: Any) -> tuple[str, dict[str, dict[str, Any]], str]:
    try:
        rows = connection.execute(
            "SELECT c.table_schema, c.table_name, c.column_name "
            "FROM information_schema.columns c JOIN information_schema.tables t "
            "ON c.table_catalog=t.table_catalog AND c.table_schema=t.table_schema AND c.table_name=t.table_name "
            "WHERE c.table_catalog=? AND c.table_schema IN ('main','meta') AND t.table_type='BASE TABLE' "
            "ORDER BY c.table_schema, c.table_name, c.ordinal_position",
            [catalog],
        ).fetchall()
    except duckdb.Error as exc:
        raise ValueError(f"Invalid acceptance evidence: snapshot metadata ({exc})") from exc

    main_tables: dict[str, list[str]] = {}
    meta_tables: dict[str, dict[str, str]] = {}
    for schema, table, col in rows:
        if schema == "main":
            if table.lower() not in _PROFILE_META_TABLES:
                main_tables.setdefault(table, []).append(col)
        else:
            meta_tables.setdefault(table.lower(), {})[col.lower()] = col
    _require(bool(main_tables), "frozen_readonly_profile base tables")

    cat_sql = quote(catalog)
    table_summaries: dict[str, dict[str, Any]] = {}
    version_payload: dict[str, Any] = {
        "db_id": profile.db_id, "profile_hash": profile.profile_hash,
        "calendar_coverage": profile.calendar_coverage, "created_at_utc": profile.created_at_utc,
    }
    try:
        for table in sorted(main_tables):
            col_map = {c.lower(): c for c in main_tables[table]}
            date_col = next((col_map[c] for c in _TABLE_SUMMARY_DATE_COLUMNS if c in col_map), None)
            if date_col is not None:
                c_val, lo, hi = connection.execute(
                    f"SELECT COUNT(*), MIN({quote(date_col)}), MAX({quote(date_col)}) "
                    f"FROM {cat_sql}.main.{quote(table)}"
                ).fetchone()
                table_summaries[table] = dict(row_count=int(c_val), date_column=date_col,
                                              min_date=_scalar_value(lo), max_date=_scalar_value(hi))
            else:
                (c_val,) = connection.execute(f"SELECT COUNT(*) FROM {cat_sql}.main.{quote(table)}").fetchone()
                table_summaries[table] = dict(row_count=int(c_val), date_column=None, min_date=None, max_date=None)

        for meta_name, req_cols, all_required in (
            ("cache_revision", ("generation",), True),
            ("input_heads", ("target_table", "version"), True),
            ("datasets", _META_DATASET_COLUMNS, False),
        ):
            col_map = meta_tables.get(meta_name)
            if not col_map:
                continue
            picked = [col_map[c] for c in req_cols if c in col_map]
            if (all_required and len(picked) != len(req_cols)) or not picked:
                continue
            cols_sql = ", ".join(quote(c) for c in picked)
            m_rows = connection.execute(
                f"SELECT {cols_sql} FROM {cat_sql}.meta.{quote(meta_name)} ORDER BY {cols_sql}"
            ).fetchall()
            version_payload[meta_name] = [
                _scalar_value(r[0], preserve_scalar=True) if len(picked) == 1
                else [_scalar_value(v, preserve_scalar=True) for v in r]
                for r in m_rows
            ]
    except duckdb.Error as exc:
        raise ValueError(f"Invalid acceptance evidence: snapshot metadata ({exc})") from exc

    data_version = f"profile:{profile.db_id}:{profile.calendar_coverage}:{_sha(_json(version_payload))[:16]}"
    return data_version, table_summaries, _sha(_json(table_summaries))


def database_snapshot(connection, *, snapshot_mode: str = SNAPSHOT_MODE_FULL):
    """Capture a verifiable read-only DuckDB snapshot in full_sha256 or frozen_readonly_profile mode."""
    mode = normalize_snapshot_mode(snapshot_mode)
    catalog, database, before, fd = _open_readonly_database_fd(connection)
    if mode == SNAPSHOT_MODE_FULL:
        digest = hashlib.sha256()
        offset = 0
        while block := os.pread(fd, _FULL_HASH_CHUNK_BYTES, offset):
            digest.update(block)
            offset += len(block)
        _verify_unchanged_database_fd(fd, database, before, expected_size=offset)
        return dict(db_snapshot_sha256=digest.hexdigest(), db_size=offset, db_mtime_ns=before.st_mtime_ns,
                    db_device=before.st_dev, db_inode=before.st_ino)

    try:
        profile, source = read_market_db_profile(connection, write=False)
    except (MarketDbProfileError, duckdb.Error) as exc:
        raise ValueError(f"Invalid acceptance evidence: market_db_profile ({exc})") from exc
    _require(source == "table", "embedded market_db_profile")
    sampled_blocks_sha256, sampled_bytes = _sampled_blocks_digest(fd, before)
    cache_key = (
        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
        before.st_ctime_ns, profile.profile_hash, sampled_blocks_sha256, sampled_bytes,
    )
    cached = None
    with _FROZEN_METADATA_CACHE_LOCK:
        entry = _FROZEN_METADATA_CACHE.get(cache_key)
        if entry is not None:
            _FROZEN_METADATA_CACHE.move_to_end(cache_key)
            cached = (entry[0], copy.deepcopy(entry[1]), entry[2])
    if cached is not None:
        _verify_unchanged_database_fd(fd, database, before)
        data_version, table_summaries, table_summaries_sha256 = cached
    else:
        data_version, table_summaries, table_summaries_sha256 = _collect_frozen_metadata(connection, catalog, profile)
        _verify_unchanged_database_fd(fd, database, before)
        with _FROZEN_METADATA_CACHE_LOCK:
            _FROZEN_METADATA_CACHE[cache_key] = (
                data_version, copy.deepcopy(table_summaries), table_summaries_sha256,
            )
            _FROZEN_METADATA_CACHE.move_to_end(cache_key)
            while len(_FROZEN_METADATA_CACHE) > _FROZEN_METADATA_CACHE_MAXSIZE:
                _FROZEN_METADATA_CACHE.popitem(last=False)
    snapshot: dict[str, Any] = dict(
        db_snapshot_mode=SNAPSHOT_MODE_FROZEN_READONLY, db_id=profile.db_id, db_profile_hash=profile.profile_hash,
        db_data_version=data_version, db_size=before.st_size, db_mtime_ns=before.st_mtime_ns,
        db_device=before.st_dev, db_inode=before.st_ino, db_sampled_blocks_sha256=sampled_blocks_sha256,
        db_sampled_bytes=sampled_bytes, db_table_summaries=table_summaries,
        db_table_summaries_sha256=table_summaries_sha256,
        db_snapshot_attestation=_frozen_attestation(
            sampled_bytes=sampled_bytes, total_bytes=before.st_size, table_count=len(table_summaries),
        ),
    )
    snapshot["db_snapshot_fingerprint_sha256"] = _frozen_snapshot_fingerprint(snapshot)
    return snapshot


def effective_input_metrics(run_id, snapshot, pools, start_date, end_date) -> dict[str, Any]:
    """Bind wrapper metrics to observed inputs without changing the dated acceptance evidence."""
    if not isinstance(snapshot, dict):
        return {}
    if "db_snapshot_mode" in snapshot and snapshot["db_snapshot_mode"] != SNAPSHOT_MODE_FULL:
        return {}
    digest = snapshot.get("db_snapshot_sha256")
    if not _is_sha256_hex(digest):
        return {}
    if not isinstance(pools, dict) or not pools or not all(map(_text, pools)):
        return {}
    if not all(isinstance(ids, list) and all(map(_text, ids)) for ids in pools.values()):
        return {}
    normalized = {period: sorted(set(ids)) for period, ids in pools.items()}
    instruments = sorted({code for ids in normalized.values() for code in ids})
    if not instruments:
        return {}
    if not _text(start_date) or not _text(end_date):
        return {}
    normalized = _pool_coverage(normalized, start_date, end_date)
    return {"effective_inputs": dict(
        run_id=run_id, snapshot_sha256=digest,
        period_pools_sha256=_sha(_json(normalized)), instruments_sha256=_sha(_json(instruments)),
    )}


def _validate_snapshot_evidence(mapping) -> str:
    _require(isinstance(mapping, dict), "gate snapshot")
    if "db_snapshot_mode" in mapping:
        raw_mode = mapping["db_snapshot_mode"]
        _require(isinstance(raw_mode, str) and raw_mode in VALID_SNAPSHOT_MODES, "db_snapshot_mode")
        mode = raw_mode
    else:
        mode = SNAPSHOT_MODE_FULL
    if mode == SNAPSHOT_MODE_FULL:
        _require(_is_sha256_hex(mapping.get("db_snapshot_sha256")), "db_snapshot_sha256")
        _require(not any(key in mapping for key in _FROZEN_ONLY_FIELDS), "mixed snapshot fields")
        return mode

    _require("db_snapshot_sha256" not in mapping, "db_snapshot_sha256 forbidden in frozen_readonly_profile")
    _require(_text(mapping.get("db_id")), "db_id")
    _require(_is_sha256_hex(mapping.get("db_profile_hash")), "db_profile_hash")
    _require(_text(mapping.get("db_data_version")), "db_data_version")
    for field in ("db_sampled_blocks_sha256", "db_table_summaries_sha256", "db_snapshot_fingerprint_sha256"):
        _require(_is_sha256_hex(mapping.get(field)), field)
    for field in ("db_size", "db_mtime_ns", "db_device", "db_inode", "db_sampled_bytes"):
        _require(type(mapping.get(field)) is int and mapping[field] >= 0, field)
    _require(mapping["db_size"] > 0 and mapping["db_mtime_ns"] > 0, "snapshot")
    _require(0 < mapping["db_sampled_bytes"] <= mapping["db_size"], "db_sampled_bytes")

    summaries = mapping.get("db_table_summaries")
    _require(isinstance(summaries, dict) and bool(summaries), "db_table_summaries")
    for table, summary in summaries.items():
        _require(
            _text(table)
            and table.lower() not in _PROFILE_META_TABLES
            and isinstance(summary, dict)
            and set(summary.keys()) == {"row_count", "date_column", "min_date", "max_date"}
            and type(summary["row_count"]) is int
            and summary["row_count"] >= 0
            and (summary["date_column"] is None or _text(summary["date_column"]))
            and (summary["min_date"] is None or _text(summary["min_date"]))
            and (summary["max_date"] is None or _text(summary["max_date"]))
            and (summary["min_date"] is None) == (summary["max_date"] is None),
            "db_table_summaries",
        )
        if summary["date_column"] is None or summary["row_count"] == 0:
            _require(summary["min_date"] is None and summary["max_date"] is None, "db_table_summaries")
    _require(_sha(_json(summaries)) == mapping["db_table_summaries_sha256"], "db_table_summaries_sha256")

    attestation = mapping.get("db_snapshot_attestation")
    expected_attestation = _frozen_attestation(
        sampled_bytes=mapping["db_sampled_bytes"], total_bytes=mapping["db_size"], table_count=len(summaries),
    )
    _require(isinstance(attestation, dict) and attestation.get("covers_full_file_bytes") is False
             and _json(attestation) == _json(expected_attestation), "db_snapshot_attestation")
    _require(_frozen_snapshot_fingerprint(mapping) == mapping["db_snapshot_fingerprint_sha256"],
             "db_snapshot_fingerprint_sha256")
    return mode


_GATE_PARAMETERS = {"seed", "n_truncations", "n_pit_samples", "analysis_mode", "on_failure", "use_cache"}


def read_archived_causal_report(raw: bytes, *, trusted_sha256: str) -> dict:
    """Read a pinned six-parameter archive for inspection only, without issuing a binding."""
    _require(_sha(raw) == trusted_sha256, "archive digest")
    payload = json.loads(raw)
    metrics = payload.get("metrics") if isinstance(payload, dict) else None
    _require(isinstance(metrics, dict) and isinstance(metrics.get("gate_parameters"), dict)
             and metrics["gate_parameters"].keys() == _GATE_PARAMETERS
             and isinstance(metrics.get("causal_gate"), dict), "archived causal report")
    return payload


@lru_cache(maxsize=4)
def _native_calendar(calendar_id, start, end, sessions, overrides_key):
    return SessionCalendar.from_verified_sessions(
        sessions, start, end, calendar_id=calendar_id, overrides_path=overrides_key[0],
    )


def _check_gate_window(metrics, mat, report):
    from .causal_gate import CAUSAL_GATE_SCHEMA_VERSION, _GateWindow, _plan_gate_windows, _validate_gate_window_evidence

    _require(report.get("schema_version") == CAUSAL_GATE_SCHEMA_VERSION, "gate window schema")
    _validate_gate_window_evidence(report, required=True)
    warmup = report.get("gate_warmup_sessions")
    _require(type(warmup) is int and warmup >= 0, "gate window warmup")
    start, end = _day(metrics.get("start_date")), _day(metrics.get("end_date"))
    _require((start, end) == (mat.get("start_date"), mat.get("end_date"))
             and report["effective_gate_end_date"] == end and start <= report["effective_gate_start_date"],
             "gate window bounds")
    schedule = report.get("gate_calendar")
    _require(isinstance(schedule, dict) and isinstance(schedule.get("sessions"), list)
             and _text(metrics.get("calendar_id")) and metrics["calendar_id"] == mat.get("calendar_id"),
             "gate window calendar")
    try:
        calendar = _native_calendar(metrics["calendar_id"], _day(schedule.get("start")), _day(schedule.get("end")),
                                    tuple(_day(day) for day in schedule["sessions"]), overrides_cache_key())
        sessions = calendar.sessions(start, end)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid gate window calendar") from exc
    _require(len(sessions) and metrics.get("calendar_hash") == mat.get("calendar_hash") == calendar.calendar_hash,
             "gate window calendar hash")
    full = _GateWindow("full", start, end, warmup=warmup)
    plans = _plan_gate_windows(full, report["gate_window_years"], sessions)
    plan = next((w for w in plans if w.years == report["effective_gate_window_years"]), None)
    if report["gate_window_expansion_reason"] == "unresolved_calendar_or_warmup":
        _require(report["effective_gate_window_years"] == "full", "gate window fallback")
        plan = full
    _require(plan is not None and plan.start == report["effective_gate_start_date"], "gate window plan")
    target = pd.Timestamp(plan.target or start)
    for kind in ("truncation", "pit"):
        rows = report.get(f"effective_{kind}_comparisons")
        _require(isinstance(rows, list), "gate window comparisons")
        for row in rows:
            _require(isinstance(row, dict), "gate window comparison")
            if row.get("completed") is not True:
                continue
            cutoff = row.get("cutoff")
            _require(_text(cutoff), "gate window cutoff")
            try:
                stamp = pd.Timestamp(datetime.fromisoformat(cutoff))
                if stamp.tzinfo is not None:
                    stamp = stamp.tz_convert(calendar.timezone).tz_localize(None)
                day = stamp.normalize()
            except (ValueError, OverflowError) as exc:
                raise ValueError("Invalid gate window cutoff") from exc
            _require(day >= target and day in sessions, "gate window cutoff")


def _check_gate_provenance(metrics, expected, mat, mat_inputs, gate_inputs) -> str:
    from .causal_gate import DEFAULT_CAUSAL_GATE_WINDOW_YEARS, _normalize_gate_years

    params = metrics.get("gate_parameters")
    report = metrics["causal_gate"]
    fields = _GATE_PARAMETERS.copy()
    window = "causal_gate_window_years"
    if isinstance(expected, dict) and window in expected:
        fields.add(window)
        error = "gate parameters: causal_gate_window_years"
        _require(isinstance(params, dict) and params.get(window) is not None
                 and expected[window] is not None and report.get("gate_window_years") is not None, error)
        years = _normalize_gate_years(expected[window])
        _require(years == _normalize_gate_years(report["gate_window_years"]), error)
        expected = {**expected, window: years}
        params = {**params, window: _normalize_gate_years(params[window])}
    elif "gate_window_years" in report:
        _require(report["gate_window_years"] is not None
                 and _normalize_gate_years(report["gate_window_years"]) == DEFAULT_CAUSAL_GATE_WINDOW_YEARS,
                 "gate parameters: causal_gate_window_years")
    _check_gate_window(metrics, mat, report)
    _require(isinstance(params, dict) and params.keys() == fields and _json(params) == _json(expected)
             and params["analysis_mode"] == "cross_sectional" and params["on_failure"] == "reject"
             and params["use_cache"] is False and report.get("use_cache") is False
             and type(params["seed"]) is int and type(report.get("seed")) is int and params["seed"] == report["seed"]
             and type(params["n_truncations"]) is int and params["n_truncations"] >= 5
             and type(params["n_pit_samples"]) is int and params["n_pit_samples"] >= 3, "gate parameters")
    snapshot = metrics.get("db_snapshot")
    mode = _validate_snapshot_evidence(snapshot)
    for source in (mat, mat_inputs, gate_inputs):
        _require(_validate_snapshot_evidence(source) == mode, "stage inputs db_snapshot_mode")
    if mode == SNAPSHOT_MODE_FULL:
        for field in ("db_size", "db_mtime_ns", "db_device", "db_inode"):
            _require(type(snapshot.get(field)) is int and snapshot[field] >= 0, field)
        _require(snapshot["db_size"] > 0 and snapshot["db_mtime_ns"] > 0, "snapshot")
        for source in (mat, mat_inputs, gate_inputs):
            for key in ("db_snapshot_sha256", "db_size", "db_mtime_ns", "db_device", "db_inode"):
                _require(type(source.get(key)) is type(snapshot[key]) and source[key] == snapshot[key],
                         "stage inputs " + key)
        return mode

    for source in (mat, mat_inputs, gate_inputs):
        for key in _FROZEN_SNAPSHOT_FIELDS:
            _require(_json(source.get(key)) == _json(snapshot[key]), "stage inputs " + key)
    _require(
        snapshot["db_profile_hash"] == mat.get("profile_hash") == metrics.get("profile_hash"),
        "db_profile_hash",
    )
    if metrics.get("db_id") is not None:
        _require(snapshot["db_id"] == metrics["db_id"], "db_id")
    return mode


def _execution_artifact(raw, config_bytes, evidence):
    result = json.loads(raw)
    _require(isinstance(result, dict) and result.get("schema_version") == "execution_result.v1"
             and result.get("command") == "single-factor-analysis"
             and isinstance(result.get("execution"), dict) and result["execution"].get("status") == "succeeded",
             "materialization execution")
    _require(result.get("config_sha256") == _sha(config_bytes), "config_sha256")
    _require(isinstance(result.get("metrics"), dict) and _json(result["metrics"].get("analysis_items")) == _json([evidence])
             and evidence["mode"] == "materialize_only" and evidence["status"] == "succeeded",
             "materialization evidence")
    return result


def _comparisons(report, kind, minimum):
    candidates = report["truncation_cutoffs" if kind == "truncation" else "pit_sample_cutoffs"]
    _require(isinstance(candidates, list), "cutoffs")
    entries = report[f"effective_{kind}_comparisons"]
    completed = set()
    for item in entries:
        cutoff = item["cutoff"]
        _require(_text(cutoff) and cutoff in candidates, "cutoff")
        if item["completed"] is True:
            count = item["valid_finite_count"]
            _require(type(count) is int and count > 0 and item["skipped_reason"] is None, "finite count")
            completed.add(cutoff)
        else:
            _require(item["completed"] is False and _text(item["skipped_reason"]), "skipped comparison")
    _require(len(completed) >= minimum, kind)


def _gate(report, policy, scale_exception, raw_approval, raw_invariants):
    _require(report["status"] == "passed" and report["causal_passed"] is True and report["ok"] is True
             and report["resolved_mode"] in {"vectorized", "incremental", "pit_replay"}, "causal gate")
    _require(report["cache_hit"] is False and report["adjustment_policy"] == policy, "gate policy/cache")
    paths = report.get("effective_cache_paths")
    _cache(paths)
    directories = {item["name"]: item["path"] for item in paths}
    _require(len(paths) == 2 and directories.keys() == {"causal_gate", "factor"}, "gate cache paths")
    _require(report["use_cache"] is False and not any(item["cache_enabled"] for item in paths), "gate cache state")
    # The Harness invokes the gate without a directory override.
    directory = report.get("resolved_cache_dir")
    _require("resolved_cache_dir" in report and directories["causal_gate"] == directories["factor"] == directory
             and (directory is None or Path(directory).is_absolute()), "resolved cache")
    checks = set(report["checks_performed"])
    _require("random_time_truncation" in checks and not any(
        "skipped" in c or "unverifiable_" in c or "side_channel_db_read_guard" in c for c in checks
    ), "checks_performed")
    _comparisons(report, "truncation", 5)
    if policy == "none":
        _require(_text(raw_approval) and report["pit_sample_cutoffs"] == []
                 and report["effective_pit_comparisons"] == [] and "future_factor_probe" in checks, "P-RAW")
        _require(isinstance(raw_invariants, dict) and all(
            raw_invariants.get(key) is True for key in ("I1", "I2", "I4")
        ), "P-RAW invariants")
        return
    _require(policy == "dynamic_pit", "P-PIT")
    _comparisons(report, "pit", 3)
    # Native dynamic anchors use interior global-scale comparisons instead of slot replay.
    _require({"future_factor_probe", "bfill_nan_probe"} <= checks
             and checks & {"global_factor_scale_probe", "pit_replay_sample_comparison"}
             and checks & {"price_scale_invariant_probe", "global_factor_scale_probe"}, "PIT checks")
    scale = report["price_scale_invariant"]
    _require(scale is True or (scale is False and _text(scale_exception)), "price_scale_invariant")


def _day(value):
    _require(_text(value) and re.fullmatch(r"[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}", value), "date")
    return date(*map(int, value.split("-"))).isoformat()


def _pool_coverage(pools, start_date, end_date):
    """Collapse a dated schedule only when the same members cover the entire window."""
    start, end = _day(start_date), _day(end_date)
    _require(start <= end, "period pools")
    window = f"{start}..{end}"
    if pools.keys() == {f"{start_date}..{end_date}"}:
        return {window: next(iter(pools.values()))}
    if min(pools) == start and all(
        start <= key <= end and key == _day(key) and ids == pools[start] for key, ids in pools.items()
    ):
        return {window: pools[start]}
    return pools


def _gate_pools(metrics, materialized, resolved):
    """Verify period pools against gate evidence (per-period exact for dynamic, full-window for static)."""
    start, end = metrics["start_date"], metrics["end_date"]
    pools = _pool_map(materialized)
    _require(pools == _pool_map(resolved), "period pools")
    if "period_pools_map_gate" in metrics:
        from utils.factor_core.legacy_storage import _parse_stock_pool_intervals

        gate = _pool_map(metrics["period_pools_map_gate"])
        intervals = _parse_stock_pool_intervals(gate)
        end_ts = pd.Timestamp(_day(end))
        _require(all(start_ts <= end_ts for start_ts, _, _ in intervals), "period pools")
        gate_union = sorted({code for ids in gate.values() for code in ids})
        _require(_members(metrics.get("instruments")) == gate_union, "period pools")
        _require(gate == pools, "period pools")
        return gate, _pool_coverage(gate, start, end)
    gate = _pool_coverage({f"{start}..{end}": _members(metrics["instruments"])}, start, end)
    _require(_pool_coverage(pools, start, end) == gate, "period pools")
    return gate, gate


def _checked_inputs(inputs, observed):
    execution = inputs.get("execution")
    _require(isinstance(execution, dict) and "analysis_mode" in execution, "analysis_mode")
    checked = execution.copy()
    for field in execution.keys() & observed.keys():
        value, actual = execution[field], observed[field]
        if field in ("frequency", "output_frequency"):
            value = Frequency.parse(value).canonical
        elif field in ("start_date", "end_date"):
            value, actual = _day(value), _day(actual)
        _require(_json(value) == _json(actual), field)
        checked[field] = observed[field]
    return inputs | {"execution": checked}


def build_acceptance_binding_record(*, materialization, mat_inputs, gate_inputs, resolved_pools,
                                    config_bytes, execution_result_bytes, step1_report_bytes, causal_report_bytes, gate_parameters,
                                    semantic_card_scale_exception_id=None, semantic_card_raw_approval_id=None,
                                    raw_invariants=None):
    """Bind observed stage inputs to a single-factor Harness JSON and verified store."""
    mat = materialization["evidence"]
    _validate_snapshot_evidence(mat)
    payload = json.loads(causal_report_bytes)
    _require(payload["ok"] is True and payload["exit_code"] == 0
             and payload["command"]["name"] == "verify-factor-causality"
             and payload["command"]["mode"] == "local", "causal execution")
    metrics = payload["metrics"]
    report = metrics["causal_gate"]
    _require(metrics["causal_gates"] == [report], "single gate")
    snapshot_mode = _check_gate_provenance(metrics, gate_parameters, mat, mat_inputs, gate_inputs)
    canonical = _materialized(**materialization)
    identity = materialization["store"].list_identities().iloc[0]
    _require(metrics.get("code_version") == identity.code_version == mat_inputs.get("commit_sha")
             and re.fullmatch("[0-9a-f]{40}", identity.code_version), "stage inputs code version")
    hashes = mat_inputs.get("closure_hashes")
    _require(isinstance(hashes, dict) and hashes and all(
        _text(name) and isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
        for name, value in hashes.items()
    ) and mat_inputs.get("dependency_closure_sha256") == _sha(_json(hashes)), "dependency closure")
    _require(mat.get("factor_source_sha256") == metrics.get("factor_source_sha256")
             and mat.get("factor_source_sha256") in hashes.values(), "factor source")
    fields = ("provider", "slot_id", "slot_config_hash", "calendar_id", "calendar_hash", "profile_hash",
              "frequency", "output_frequency", "start_date", "end_date")
    for field in fields:
        _require(_text(mat[field]) and mat[field] == metrics[field], field)
    for field in ("slot_id", "slot_config_hash", "profile_hash", "frequency", "output_frequency", "adjustment_policy"):
        _require(mat[field] == identity[field], field)
    calendar = json.loads(identity.identity_payload_json)["calendar_hash"]
    hashes = set(calendar.values()) if isinstance(calendar, dict) else {calendar}
    _require(hashes == {mat["calendar_hash"]}, "calendar_hash")
    _require(mat["provider"] == "cn_equity_bars" and identity.analysis_mode == "cross_sectional"
             and identity.factor_class == report["factor_class"], "factor")
    gate_pools, coverage_pools = _gate_pools(metrics, mat["period_pools_map_mat"], resolved_pools)
    period_pools_digest = _sha(_json(coverage_pools))
    effective_inputs = metrics.get("effective_inputs")
    if effective_inputs is not None:
        _require(
            snapshot_mode == SNAPSHOT_MODE_FULL
            and isinstance(effective_inputs, dict)
            and effective_inputs.get("snapshot_sha256") == metrics["db_snapshot"]["db_snapshot_sha256"]
            and effective_inputs.get("period_pools_sha256") == period_pools_digest
            and effective_inputs.get("instruments_sha256") == _sha(_json(_members(metrics["instruments"]))),
            "period pools",
        )
    if raw_invariants is None:
        raw_invariants = report.get("invariants")
    elif "invariants" in report:
        _require(_json(raw_invariants) == _json(report["invariants"]), "P-RAW invariants")
    _gate(report, identity.adjustment_policy, semantic_card_scale_exception_id, semantic_card_raw_approval_id,
          raw_invariants)
    config = json.loads(config_bytes)
    _require(all(config["analysis_period"][k] == mat[k] for k in ("start_date", "end_date")), "config window")
    if "db_snapshot_mode" in config or (
        isinstance(config.get("analysis_settings"), dict) and "db_snapshot_mode" in config["analysis_settings"]
    ):
        from utils.config.analysis import resolve_optional_db_snapshot_mode

        _require(resolve_optional_db_snapshot_mode(config) == snapshot_mode, "config db_snapshot_mode")
    _require(step1_report_bytes and Path(config["results_database"]["factor_values_store"]).resolve()
             == materialization["store"].root, "config store")
    _execution_artifact(execution_result_bytes, config_bytes, mat)
    observed = {field: mat[field] for field in fields} | dict(
        factor_id=identity.factor_id, factor_class=identity.factor_class, adjustment_policy=identity.adjustment_policy,
        period_pools_sha256=period_pools_digest,
    )
    resolved = observed | gate_parameters
    common = _checked_inputs(mat_inputs, resolved)
    _require(_json(common) == _json(_checked_inputs(gate_inputs, resolved)), "stage inputs")
    common.update(observed)
    snapshot_attestation = (
        {
            "snapshot_mode": SNAPSHOT_MODE_FULL,
            "verification_scope": _FULL_VERIFICATION_SCOPE,
            "covers_full_file_bytes": True,
        }
        if snapshot_mode == SNAPSHOT_MODE_FULL
        else metrics["db_snapshot"]["db_snapshot_attestation"]
    )
    return json.loads(_json(dict(
        common=common, materialization=mat, snapshot_attestation=snapshot_attestation,
        execution_result_sha256=_sha(execution_result_bytes),
        config_sha256=_sha(config_bytes),
        step1_report_sha256=_sha(step1_report_bytes), gate=report, gate_parameters=gate_parameters,
        period_pools_map_gate=gate_pools, causal_report_sha256=_sha(causal_report_bytes),
        semantic_card_scale_exception_id=semantic_card_scale_exception_id,
        semantic_card_raw_approval_id=semantic_card_raw_approval_id, raw_invariants=raw_invariants,
        canonical_data_sha256=canonical,
    )))


def verify_acceptance_binding_record(record, **observations):
    """Rebuild from independently re-sampled artifacts and reject any substitution."""
    _require(_json(record) == _json(build_acceptance_binding_record(**observations)), "binding record")
    return True
