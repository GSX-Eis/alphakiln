"""DuckDB query plans, views and lock-free reads of committed shards."""
from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.contracts.bar_contracts import _utc
from utils.market_db.identity import market_db_identity
from utils.time_axis import Frequency

from .ledger import (
    _identity_filters,
    _matches_filters,
    _read_jsonl_cached,
)
from .schema import (
    IDENTITY_COLUMNS,
    TABLE_COLUMNS,
    VALID_VIEWS,
    VIEW_COLUMNS,
    FactorReadPlan,
    _EPOCH_NS_COLUMNS,
    _require_nonempty_str,
    _shard_ownership_fields,
    _validate_session_date_str,
    validate_factor_id,
    validate_sha256_hex,
)

PUBLISH_MANIFEST_SCHEMA_VERSION = "market_factor_publish_manifest.v1"


def _validate_view_name(view_name: str) -> str:
    if not isinstance(view_name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", view_name):
        raise ValueError(f"Invalid SQL view name: {view_name!r}")
    return view_name


def _coerce_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        value = value.to_dict()
    elif is_dataclass(value) and not isinstance(value, type):
        value = {f: getattr(value, f) for f in value.__dataclass_fields__}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _normalize_approved_entry(factor_id: str, raw: Any, *, require_manifest_fields: bool = False) -> dict[str, Any]:
    fid = validate_factor_id(factor_id)
    entry = _coerce_mapping(raw, f"approved entry for {fid!r}")
    if entry.get("factor_id") is not None and validate_factor_id(entry["factor_id"]) != fid:
        raise ValueError(f"Approved entry factor_id {entry['factor_id']!r} does not match key {fid!r}")
    raw_batches = entry.get("approved_batch_ids")
    if isinstance(raw_batches, (str, bytes)) or not isinstance(raw_batches, Sequence) or not raw_batches:
        raise ValueError(f"approved_batch_ids for {fid!r} must be a non-empty sequence of batch IDs")
    batch_ids = tuple(_require_nonempty_str(b, f"approved_batch_ids[{fid!r}]") for b in raw_batches)
    if len(set(batch_ids)) != len(batch_ids):
        raise ValueError(f"Duplicate batch_id in approved_batch_ids for {fid!r}")
    revision_id = _require_nonempty_str(entry.get("revision_id"), f"revision_id[{fid!r}]")
    fhash = validate_sha256_hex(entry.get("factor_identity_hash"), f"factor_identity_hash[{fid!r}]")
    raw_root, raw_receipt = entry.get("store_root"), entry.get("receipt_sha256")
    if require_manifest_fields and (entry.get("factor_id") is None or raw_root is None or raw_receipt is None):
        raise ValueError(f"factor_id, store_root, and receipt_sha256 for {fid!r} are required in publish manifest")
    store_root = (
        str(Path(str(raw_root) if isinstance(raw_root, Path) else _require_nonempty_str(raw_root, f"store_root[{fid!r}]")).expanduser().resolve())
        if raw_root is not None else None
    )
    receipt = validate_sha256_hex(raw_receipt, f"receipt_sha256[{fid!r}]") if raw_receipt is not None else None
    return {"factor_id": fid, "store_root": store_root, "approved_batch_ids": batch_ids,
            "revision_id": revision_id, "factor_identity_hash": fhash, "receipt_sha256": receipt}


def _parse_manifest_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != PUBLISH_MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported publish manifest schema_version: {payload.get('schema_version')!r}")
    approved_raw, raw_lkg = payload.get("approved_batches_by_id"), payload.get("last_known_good_approved_set")
    if not isinstance(approved_raw, Mapping) or "last_known_good_approved_set" not in payload or (raw_lkg is not None and not isinstance(raw_lkg, Mapping)):
        raise ValueError("Invalid publish manifest structure")
    norm = lambda m: {validate_factor_id(k): _normalize_approved_entry(k, v, require_manifest_fields=True) for k, v in m.items()}
    return {"schema_version": PUBLISH_MANIFEST_SCHEMA_VERSION, "approved_batches_by_id": norm(approved_raw), "last_known_good_approved_set": None if raw_lkg is None else norm(raw_lkg)}


def _resolve_approved_whitelist(approved_manifest: Any, approved_batches_by_id: Mapping[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    if approved_manifest is not None and approved_batches_by_id is not None:
        raise ValueError("Pass at most one of approved_manifest or approved_batches_by_id")
    if approved_manifest is not None:
        raw = approved_manifest
        if isinstance(raw, (str, Path)):
            path = Path(raw).expanduser().resolve()
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Failed to load publish manifest {path}: {exc}") from exc
        return _parse_manifest_mapping(_coerce_mapping(raw, "publish manifest"))["approved_batches_by_id"]
    if approved_batches_by_id is not None:
        return {validate_factor_id(k): _normalize_approved_entry(k, v) for k, v in _coerce_mapping(approved_batches_by_id, "approved_batches_by_id").items()}
    return None


def _load_revision_bindings(store_root: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows, corrupt, _ = _read_jsonl_cached(store_root / "revision_bindings.jsonl")
    if corrupt:
        raise ValueError(f"Corrupt revision_bindings ledger entries in {store_root}: {corrupt}")
    bindings: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("factor_id") or ""), str(row.get("batch_id") or ""), str(row.get("factor_identity_hash") or ""))
        rev = _require_nonempty_str(row.get("revision_id"), "revision_binding.revision_id")
        prev = bindings.get(key)
        if prev is not None and (prev.get("revision_id") != rev or prev.get("shard_paths") != row.get("shard_paths")):
            raise ValueError(f"Conflicting revision bindings in {store_root} for {key}")
        bindings[key] = row
    return bindings


def _select_approved_shards(
    parquet_root: Path, identities: dict[str, dict[str, Any]], committed_batches: list[dict[str, Any]],
    whitelist: Mapping[str, Mapping[str, Any]], *, store_root: Path | None = None,
) -> list[dict[str, Any]]:
    resolved_root = (store_root if store_root is not None else parquet_root.parent).expanduser().resolve()
    resolved_pq = parquet_root.expanduser().resolve()
    bindings = _load_revision_bindings(resolved_root)
    by_fid_bid: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for batch in committed_batches:
        by_fid_bid.setdefault((str(batch.get("factor_id") or ""), str(batch.get("batch_id") or "")), []).append(batch)
    selected_batches: list[dict[str, Any]] = []
    for fid, entry in sorted(whitelist.items()):
        if entry["store_root"] is not None and Path(entry["store_root"]).expanduser().resolve() != resolved_root:
            raise ValueError(f"Approved entry for {fid!r} targets store_root={entry['store_root']}, expected {resolved_root}")
        fhash = str(entry["factor_identity_hash"])
        if str(identities.get(fhash, {}).get("factor_id")) != fid:
            raise ValueError(f"Approved factor_identity_hash {fhash} for factor_id={fid!r} is missing or mismatched in {resolved_root}")
        for bid in entry["approved_batch_ids"]:
            candidates = by_fid_bid.get((fid, bid))
            if not candidates:
                raise ValueError(f"Approved batch_id {bid!r} for factor_id={fid!r} is missing or uncommitted in {resolved_root}")
            matched = [b for b in candidates if str(b.get("factor_identity_hash")) == fhash]
            if not matched:
                raise ValueError(f"Approved batch_id {bid!r} for factor_id={fid!r} has factor_identity_hash mismatch (expected {fhash})")
            if len(matched) != 1:
                raise ValueError(
                    f"Approved batch_id {bid!r} for factor_id={fid!r} is ambiguous: found {len(matched)} committed batch records"
                )
            batch = matched[0]
            binding = bindings.get((fid, bid, fhash))
            inline_rev = batch.get("revision_id")
            bound_rev = binding.get("revision_id") if binding is not None else None
            if inline_rev is not None and bound_rev is not None and str(inline_rev) != str(bound_rev):
                raise ValueError(f"Conflicting revision_id bindings for factor_id={fid!r} batch_id={bid!r}")
            verified_rev = str(inline_rev) if inline_rev is not None else (str(bound_rev) if bound_rev is not None else None)
            if verified_rev is None:
                raise ValueError(
                    f"Approved batch_id {bid!r} for factor_id={fid!r} has no verified revision_id binding in {resolved_root}"
                )
            if verified_rev != entry["revision_id"]:
                raise ValueError(
                    f"Approved batch_id {bid!r} for factor_id={fid!r} has revision_id mismatch: "
                    f"expected {entry['revision_id']!r}, found {verified_rev!r}"
                )
            bshards = batch.get("shards")
            if not isinstance(bshards, list) or not bshards or any(
                not isinstance(s.get("part_path"), str)
                or not (resolved_pq / s["part_path"]).resolve().is_relative_to(resolved_pq)
                or not (resolved_pq / s["part_path"]).is_file()
                for s in bshards
            ):
                raise ValueError(f"Approved batch_id {bid!r} for factor_id={fid!r} has missing committed shard files")
            if binding is not None and binding.get("shard_paths") is not None:
                if list(binding["shard_paths"]) != [str(s["part_path"]) for s in bshards]:
                    raise ValueError(f"Approved batch_id {bid!r} for factor_id={fid!r} shard set differs from bound revision")
            selected_batches.append(batch)
    selected = _committed_shards(identities, selected_batches)
    if any(shard["batch_id"] is None for shard in selected):
        raise ValueError("Whitelist filtering requires v2 committed batches with explicit batch_id ownership")
    return selected


def list_identities(
    identities_path: Path,
    factor_id: str | None = None,
    frequency: str | None = None,
    *,
    slot_id: str | None = None,
    factor_identity_hash: str | None = None,
) -> pd.DataFrame:
    """List registered factor_value_identities from the append-only ledger (lock-free)."""
    filters = _identity_filters(factor_id, frequency, slot_id, factor_identity_hash)
    records, corrupt, _ = _read_jsonl_cached(identities_path)
    if corrupt:
        raise ValueError(f"Corrupt identity ledger entries: {corrupt}")
    df = pd.DataFrame.from_records(
        [record for record in records if _matches_filters(record, filters)],
        columns=list(IDENTITY_COLUMNS),
    )
    df["created_at"] = pd.to_datetime(df["created_at"], format="ISO8601", utc=True)
    return df.sort_values(["created_at", "factor_id", "factor_identity_hash"]).reset_index(drop=True)


def _committed_shards(
    identities: dict[str, dict[str, Any]], committed_batches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for batch in committed_batches:
        fhash = str(batch["factor_identity_hash"])
        schema_version = identities.get(fhash, {}).get("source_schema_version")
        expected = _shard_ownership_fields(fhash, batch.get("batch_id"), schema_version)
        committed_batch_id = _require_nonempty_str(expected["batch_id"], "batch_id") if "batch_id" in expected else None
        for shard in batch.get("shards", []):
            items.append(
                {
                    "factor_id": str(batch["factor_id"]),
                    "factor_identity_hash": fhash,
                    "batch_id": committed_batch_id,
                    "frequency": str(batch["frequency"]),
                    "session_view": str(batch["session_view"]),
                    "year_month": str(shard["year_month"]),
                    "part_path": str(shard["part_path"]),
                    "sessions": set(shard.get("sessions", {}).keys()),
                    "row_count": int(shard["row_count"]),
                    "has_epoch_ns": shard.get("has_epoch_ns", False),
                }
            )
    return items


def _utc_bound_ns(bound: pd.Timestamp) -> int:
    # Keep datetime bounds outside the storage range comparable to stored keys.
    if bound < pd.Timestamp.min.tz_localize("UTC"):
        return pd.Timestamp.min.value
    if bound > pd.Timestamp.max.tz_localize("UTC"):
        return pd.Timestamp.max.value
    return bound.value


def _quote_sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _legacy_timestamp_rows(path: Path) -> Iterator[str]:
    """Extract only rows whose original Parquet timestamps require correction."""
    sql_path = _quote_sql_string(path)
    start = 0
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(columns=list(_EPOCH_NS_COLUMNS)):
            timestamps, created = (
                batch[name].cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64()).to_numpy()
                for name in _EPOCH_NS_COLUMNS
            )
            for i in np.flatnonzero((timestamps % 1000 != 0) | (created % 1000 != 0)):
                yield f"({sql_path}, {start + i}, {timestamps[i]}, {created[i]})"
            start += batch.num_rows


def _scan_sql(parquet_root: Path, shards: Sequence[dict[str, Any]], paths_sql: str) -> str:
    """Expose integer epoch columns uniformly across new and historical shards."""
    legacy = [shard for shard in shards if not shard["has_epoch_ns"]]
    has_epoch = len(legacy) < len(shards)
    corrections = ", ".join(
        row for shard in legacy for row in _legacy_timestamp_rows(parquet_root / shard["part_path"])
    )
    options = (
        "hive_partitioning=true, filename=true, "
        "hive_types={'factor_id': 'VARCHAR', 'frequency': 'VARCHAR', 'year_month': 'VARCHAR'}"
    )
    if legacy and has_epoch:
        options += ", union_by_name=true"
    join = ""
    if shards:
        entries = []
        for shard in shards:
            path = _quote_sql_string(parquet_root / shard["part_path"])
            fhash = _quote_sql_string(shard["factor_identity_hash"])
            batch_id = "CAST(NULL AS VARCHAR)" if shard["batch_id"] is None else _quote_sql_string(shard["batch_id"])
            entries.append(f"({path}, {fhash}, {batch_id})")
        join = (
            f" INNER JOIN (VALUES {', '.join(entries)}) AS committed(path, identity_hash, batch_id)"
            " ON raw.filename = committed.path AND raw.factor_identity_hash = committed.identity_hash"
            " AND (committed.batch_id IS NULL OR raw.batch_id = committed.batch_id)"
        )
    if corrections:
        options += ", file_row_number=true"
        join += (
            f" LEFT JOIN (VALUES {corrections}) AS exact(path, row_no, _timestamp_utc_ns, _created_at_ns)"
            " ON raw.filename = exact.path AND raw.file_row_number = exact.row_no"
        )

    columns = [f"raw.{col}" for col in VIEW_COLUMNS if col not in _EPOCH_NS_COLUMNS]
    for name, epoch_col in _EPOCH_NS_COLUMNS.items():
        expr = f"raw.{epoch_col}" if has_epoch else f"epoch_ns(raw.{name})"
        if legacy and has_epoch:
            expr = f"coalesce({expr}, epoch_ns(raw.{name}))"
        if corrections:
            expr = f"coalesce(exact.{epoch_col}, {expr})"
        columns.append(f"{expr} AS {epoch_col}")
    return f"SELECT {', '.join(columns)} FROM read_parquet({paths_sql}, {options}) AS raw{join}"


def _projection(columns: Sequence[str]) -> str:
    return ", ".join(
        f"make_timestamp_ns({_EPOCH_NS_COLUMNS[col]}) AS {col}" if col in _EPOCH_NS_COLUMNS else col
        for col in columns
    )


def plan_read(
    parquet_root: Path,
    load_committed_state: Callable[[], tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]],
    *,
    factor_id: str | Sequence[str] | None = None,
    factor_identity_hash: str | Sequence[str] | None = None,
    frequency: str | Sequence[str] | None = None,
    slot_id: str | None = None,
    session_view: str | None = None,
    instruments: Sequence[str] | None = None,
    start_utc: dt.datetime | pd.Timestamp | str | None = None,
    end_utc: dt.datetime | pd.Timestamp | str | None = None,
    session_start: str | None = None,
    session_end: str | None = None,
    store_root: Path | None = None,
    approved_manifest: Any = None,
    approved_batches_by_id: Mapping[str, Any] | None = None,
) -> FactorReadPlan:
    """Resolve target partitions and committed Parquet shard paths from the ledger."""
    whitelist = _resolve_approved_whitelist(approved_manifest, approved_batches_by_id)
    req_fids: list[str] | None = None
    if factor_id is not None:
        raw_fids = [factor_id] if isinstance(factor_id, str) else list(factor_id)
        req_fids = [validate_factor_id(item) for item in raw_fids]

    req_hashes: list[str] | None = None
    if factor_identity_hash is not None:
        raw_hashes = [factor_identity_hash] if isinstance(factor_identity_hash, str) else list(factor_identity_hash)
        req_hashes = [validate_sha256_hex(item, "factor_identity_hash") for item in raw_hashes]

    req_freqs: list[str] | None = None
    if frequency is not None:
        raw_freqs = [frequency] if isinstance(frequency, str) else list(frequency)
        req_freqs = []
        for item in raw_freqs:
            parsed = Frequency.parse(item)
            if not parsed.is_valid or parsed.canonical is None:
                raise ValueError(f"Invalid frequency: {item!r}")
            req_freqs.append(parsed.canonical)

    if session_view is not None and session_view not in VALID_VIEWS:
        raise ValueError(f"Invalid session_view: {session_view!r}")
    if slot_id is not None:
        _require_nonempty_str(slot_id, "slot_id")

    req_instruments: list[str] | None = None
    if instruments is not None:
        if isinstance(instruments, str):
            req_instruments = [_require_nonempty_str(instruments, "instrument")]
        else:
            req_instruments = [_require_nonempty_str(item, "instrument") for item in instruments]

    parsed_start: pd.Timestamp | None = None
    if start_utc is not None:
        parsed_start = pd.Timestamp(start_utc)
        _utc(parsed_start, "start_utc")
    parsed_end: pd.Timestamp | None = None
    if end_utc is not None:
        parsed_end = pd.Timestamp(end_utc)
        _utc(parsed_end, "end_utc")
    if parsed_start is not None and parsed_end is not None and parsed_start > parsed_end:
        raise ValueError("start_utc must not follow end_utc")

    if session_start is not None:
        _validate_session_date_str(session_start, "session_start")
    if session_end is not None:
        _validate_session_date_str(session_end, "session_end")
    if session_start is not None and session_end is not None and session_start > session_end:
        raise ValueError("session_start must not follow session_end")

    identities, batches = load_committed_state()
    shards = (
        _select_approved_shards(parquet_root, identities, batches, whitelist, store_root=store_root)
        if whitelist is not None else _committed_shards(identities, batches)
    )

    # Resolve partition values from ledger when factor_identity_hash is specified.
    resolved_fids: list[str] = list(req_fids) if req_fids is not None else []
    resolved_freqs: list[str] = list(req_freqs) if req_freqs is not None else []
    if req_hashes is not None:
        inferred_fids: list[str] = []
        inferred_freqs: list[str] = []
        for h in req_hashes:
            rec = identities.get(h)
            if rec is not None:
                inferred_fids.append(str(rec["factor_id"]))
                inferred_freqs.append(str(rec.get("output_frequency") or rec["frequency"]))
        if req_fids is None:
            resolved_fids = sorted(set(inferred_fids))
        if req_freqs is None:
            resolved_freqs = sorted(set(inferred_freqs))

    selected: list[dict[str, Any]] = []
    for item in shards:
        if resolved_fids and item["factor_id"] not in resolved_fids:
            continue
        if req_fids is not None and item["factor_id"] not in req_fids:
            continue
        if resolved_freqs and item["frequency"] not in resolved_freqs:
            continue
        if req_freqs is not None and item["frequency"] not in req_freqs:
            continue
        if req_hashes is not None and item["factor_identity_hash"] not in req_hashes:
            continue
        if slot_id is not None and identities.get(item["factor_identity_hash"], {}).get("slot_id") != slot_id:
            continue
        if session_view is not None and item["session_view"] != session_view:
            continue
        if session_start is not None and not any(s >= session_start for s in item["sessions"]):
            continue
        if session_end is not None and not any(s <= session_end for s in item["sessions"]):
            continue
        selected.append(item)

    if req_hashes is not None and not selected:
        # Unknown identity or disjoint filter -> zero shards scanned.
        selected = []

    shard_paths = tuple(parquet_root / item["part_path"] for item in selected)
    resolved_ym = tuple(sorted({item["year_month"] for item in selected})) if selected else None
    final_fids = tuple(sorted(set(resolved_fids or [item["factor_id"] for item in selected])))
    final_freqs = tuple(sorted(set(resolved_freqs or [item["frequency"] for item in selected])))

    where_clauses: list[str] = []
    params: list[Any] = []
    if final_fids:
        placeholders = ", ".join("?" for _ in final_fids)
        where_clauses.append(f"factor_id IN ({placeholders})")
        params.extend(final_fids)
    if final_freqs:
        placeholders = ", ".join("?" for _ in final_freqs)
        where_clauses.append(f"frequency IN ({placeholders})")
        params.extend(final_freqs)
    if resolved_ym and (session_start is not None or session_end is not None):
        placeholders = ", ".join("?" for _ in resolved_ym)
        where_clauses.append(f"year_month IN ({placeholders})")
        params.extend(resolved_ym)
    if req_hashes is not None:
        placeholders = ", ".join("?" for _ in req_hashes)
        where_clauses.append(f"factor_identity_hash IN ({placeholders})")
        params.extend(req_hashes)
    if session_view is not None:
        where_clauses.append("session_view = ?")
        params.append(session_view)
    if req_instruments is not None:
        if not req_instruments:
            where_clauses.append("1 = 0")
        else:
            placeholders = ", ".join("?" for _ in req_instruments)
            where_clauses.append(f"instrument_id IN ({placeholders})")
            params.extend(req_instruments)
    if parsed_start is not None:
        where_clauses.append("_timestamp_utc_ns >= ?")
        params.append(_utc_bound_ns(parsed_start))
    if parsed_end is not None:
        where_clauses.append("_timestamp_utc_ns <= ?")
        params.append(_utc_bound_ns(parsed_end))
    if session_start is not None:
        where_clauses.append("session_id >= ?")
        params.append(session_start)
    if session_end is not None:
        where_clauses.append("session_id <= ?")
        params.append(session_end)

    where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    scan = _scan_sql(parquet_root, selected, "?")
    sql = (
        f"SELECT {_projection(TABLE_COLUMNS)} FROM ({scan})"
        f"{where_sql} ORDER BY factor_id, factor_identity_hash, instrument_id, _timestamp_utc_ns"
    )
    return FactorReadPlan(
        resolved_factor_ids=final_fids,
        resolved_frequencies=final_freqs,
        resolved_year_months=resolved_ym,
        shard_paths=shard_paths,
        sql=sql,
        params=tuple(params),
        market_databases={
            identity_hash: identity for identity_hash in sorted({item["factor_identity_hash"] for item in selected})
            if (identity := market_db_identity(identities.get(identity_hash)))
        },
    )


def _view_branch_sql(parquet_root: Path, shards: Sequence[dict[str, Any]]) -> str:
    paths_sql = ", ".join(_quote_sql_string(parquet_root / item["part_path"]) for item in shards)
    return f"SELECT {_projection(VIEW_COLUMNS)} FROM ({_scan_sql(parquet_root, shards, f'[{paths_sql}]')})"


def view_sql(
    parquet_root: Path,
    committed_shards: Callable[[], list[dict[str, Any]]],
    view_name: str,
    *,
    load_committed_state: Callable[[], tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]] | None = None,
    store_root: Path | None = None,
    approved_manifest: Any = None,
    approved_batches_by_id: Mapping[str, Any] | None = None,
) -> str:
    """Build CREATE OR REPLACE VIEW SQL bound strictly to committed shards."""
    _validate_view_name(view_name)
    whitelist = _resolve_approved_whitelist(approved_manifest, approved_batches_by_id)
    if whitelist is not None:
        if load_committed_state is None:
            raise ValueError("load_committed_state is required when whitelist filtering is enabled in view_sql")
        identities, batches = load_committed_state()
        shards = _select_approved_shards(parquet_root, identities, batches, whitelist, store_root=store_root)
    else:
        shards = committed_shards()
    if not shards:
        return (
            f'CREATE OR REPLACE VIEW "{view_name}" AS '
            "SELECT CAST(NULL AS VARCHAR) AS factor_id, "
            "CAST(NULL AS VARCHAR) AS factor_identity_hash, "
            "CAST(NULL AS VARCHAR) AS frequency, "
            "CAST(NULL AS VARCHAR) AS session_view, "
            "CAST(NULL AS VARCHAR) AS instrument_id, "
            "CAST(NULL AS TIMESTAMP_NS) AS timestamp_utc, "
            "CAST(NULL AS VARCHAR) AS session_id, "
            "CAST(NULL AS DOUBLE) AS factor_value, "
            "CAST(NULL AS VARCHAR) AS source_build_id, "
            "CAST(NULL AS VARCHAR) AS calendar_hash, "
            "CAST(NULL AS VARCHAR) AS code_version, "
            "CAST(NULL AS TIMESTAMP_NS) AS created_at, "
            "CAST(NULL AS VARCHAR) AS batch_id, "
            "CAST(NULL AS VARCHAR) AS year_month "
            "WHERE 1 = 0"
        )
    return f'CREATE OR REPLACE VIEW "{view_name}" AS {_view_branch_sql(parquet_root, shards)}'


def create_view(
    connection: duckdb.DuckDBPyConnection,
    view_name: str,
    view_sql: Callable[[str], str],
) -> None:
    """Create or refresh a DuckDB view over committed shards only."""
    connection.execute("SET TimeZone = 'UTC'")
    connection.execute(view_sql(view_name))


def explain_read(plan: FactorReadPlan) -> str:
    """Return DuckDB EXPLAIN output for a planned read query."""
    if not plan.shard_paths:
        return "EMPTY_PLAN (0 committed shards matched)"
    with duckdb.connect(":memory:") as con:
        con.execute("SET TimeZone = 'UTC'")
        rows = con.execute(f"EXPLAIN {plan.sql}", [[str(p) for p in plan.shard_paths], *plan.params]).fetchall()
    return "\n".join(str(row[-1]) for row in rows)


@contextmanager
def _duckdb_session(connection: duckdb.DuckDBPyConnection | None) -> Iterator[duckdb.DuckDBPyConnection]:
    if connection is not None:
        connection.execute("SET TimeZone = 'UTC'")
        yield connection
    else:
        with duckdb.connect(":memory:") as own_con:
            own_con.execute("SET TimeZone = 'UTC'")
            yield own_con


def _query_view_summary(
    view_ddl: str, view_name: str, *, connection: duckdb.DuckDBPyConnection | None = None,
    target_sql: str | None = None, execute_ddl: bool = True,
) -> dict[str, Any]:
    _validate_view_name(view_name)
    view_ref = target_sql if target_sql is not None else f'"{view_name}"'
    with _duckdb_session(connection) as con:
        if execute_ddl:
            con.execute(view_ddl)
        rows = con.execute(f"SELECT factor_id, factor_identity_hash, batch_id, COUNT(*) FROM {view_ref} GROUP BY 1, 2, 3 ORDER BY 1, 2, 3").fetchall()
    by_factor: dict[str, int] = {}
    by_triple: dict[tuple[str, str, str], int] = {}
    for fid, fhash, bid, count in rows:
        cnt = int(count)
        by_factor[str(fid)] = by_factor.get(str(fid), 0) + cnt
        by_triple[(str(fid), str(fhash), str(bid))] = cnt
    return {"total_rows": sum(by_triple.values()), "by_factor": by_factor, "by_triple": by_triple}


def read_factor_values(
    plan: FactorReadPlan, connection: duckdb.DuckDBPyConnection | None,
) -> pd.DataFrame:
    """Read committed factor values via DuckDB read_parquet (lock-free)."""
    if not plan.shard_paths:
        empty = pd.DataFrame(columns=list(TABLE_COLUMNS))
        empty["timestamp_utc"] = pd.to_datetime(empty["timestamp_utc"], utc=True)
        empty["created_at"] = pd.to_datetime(empty["created_at"], utc=True)
        empty["factor_value"] = empty["factor_value"].astype(np.float64)
        return empty

    file_list = [str(p) for p in plan.shard_paths]
    with _duckdb_session(connection) as con:
        frame = con.execute(plan.sql, [file_list, *plan.params]).fetchdf()

    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True).dt.as_unit("ns")
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True).dt.as_unit("ns")
    frame["factor_value"] = frame["factor_value"].astype(np.float64)
    result = frame.loc[:, list(TABLE_COLUMNS)].reset_index(drop=True)
    sources = [plan.market_databases[key] for key in frame.factor_identity_hash.unique() if key in plan.market_databases]
    if sources:
        result.attrs["market_databases"] = sources
    return result
