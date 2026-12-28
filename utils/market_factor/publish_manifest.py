"""Immutable publish manifest management, multi-root reads, rollback, and removal."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import duckdb
import pandas as pd

from . import ledger, reader
from .reader import PUBLISH_MANIFEST_SCHEMA_VERSION
from .schema import FactorReadPlan, TABLE_COLUMNS, validate_factor_id
from .whitelist import _manifest_lock, _read_manifest_json_file

DEFAULT_APPROVED_VIEW_NAME = "market_factor_values"


@dataclass(frozen=True)
class PublishedFactorEntry:
    """Immutable binding of one approved factor to its store root and committed batches."""

    factor_id: str
    store_root: str
    approved_batch_ids: tuple[str, ...]
    revision_id: str
    factor_identity_hash: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        raw = {f: getattr(self, f) for f in self.__dataclass_fields__}
        for key, val in reader._normalize_approved_entry(self.factor_id, raw, require_manifest_fields=True).items():
            object.__setattr__(self, key, val)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, factor_id: str | None = None) -> PublishedFactorEntry:
        mapping = reader._coerce_mapping(data, "PublishedFactorEntry")
        fid = factor_id if factor_id is not None else mapping.get("factor_id")
        return cls(**reader._normalize_approved_entry(fid, mapping, require_manifest_fields=True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id, "store_root": self.store_root,
            "approved_batch_ids": list(self.approved_batch_ids), "revision_id": self.revision_id,
            "factor_identity_hash": self.factor_identity_hash, "receipt_sha256": self.receipt_sha256,
        }


def _freeze_entries(entries: Mapping[str, PublishedFactorEntry | Mapping[str, Any]]) -> Mapping[str, PublishedFactorEntry]:
    if not isinstance(entries, Mapping):
        raise ValueError(f"Approved entries must be a mapping, got {type(entries).__name__}")
    out: dict[str, PublishedFactorEntry] = {}
    for raw_fid in sorted(entries):
        fid = validate_factor_id(raw_fid)
        raw = entries[raw_fid]
        entry = raw if isinstance(raw, PublishedFactorEntry) else PublishedFactorEntry.from_mapping(raw, factor_id=fid)
        if entry.factor_id != fid:
            raise ValueError(f"Entry factor_id {entry.factor_id!r} does not match key {fid!r}")
        out[fid] = entry
    return MappingProxyType(out)


@dataclass(frozen=True)
class PublishManifest:
    """Immutable JSON publish manifest with approved set and last_known_good snapshot."""

    approved_batches_by_id: Mapping[str, PublishedFactorEntry]
    last_known_good_approved_set: Mapping[str, PublishedFactorEntry] | None = None
    schema_version: str = PUBLISH_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PUBLISH_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported publish manifest schema_version: {self.schema_version!r}")
        object.__setattr__(self, "approved_batches_by_id", _freeze_entries(self.approved_batches_by_id))
        if self.last_known_good_approved_set is not None:
            object.__setattr__(self, "last_known_good_approved_set", _freeze_entries(self.last_known_good_approved_set))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> PublishManifest:
        parsed = reader._parse_manifest_mapping(reader._coerce_mapping(data, "PublishManifest"))
        to_map = lambda m: {fid: PublishedFactorEntry(**item) for fid, item in m.items()}
        lkg = parsed["last_known_good_approved_set"]
        return cls(to_map(parsed["approved_batches_by_id"]), None if lkg is None else to_map(lkg), parsed["schema_version"])

    def to_dict(self) -> dict[str, Any]:
        dump = lambda m: {fid: e.to_dict() for fid, e in sorted(m.items())}
        return {
            "schema_version": self.schema_version,
            "approved_batches_by_id": dump(self.approved_batches_by_id),
            "last_known_good_approved_set": None if self.last_known_good_approved_set is None else dump(self.last_known_good_approved_set),
        }

    def canonical_bytes(self) -> bytes:
        return (json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def _load_publish_manifest_unlocked(manifest_path: str | Path) -> PublishManifest:
    return PublishManifest.from_mapping(_read_manifest_json_file(manifest_path, locked=False))


def load_publish_manifest(manifest_path: str | Path) -> PublishManifest:
    """Load and validate an immutable publish manifest JSON file under shared publish lock (fail-closed)."""
    return PublishManifest.from_mapping(_read_manifest_json_file(manifest_path, locked=True))


def _coerce_manifest(manifest: str | Path | PublishManifest | Mapping[str, Any]) -> PublishManifest:
    if isinstance(manifest, PublishManifest):
        return manifest
    return load_publish_manifest(manifest) if isinstance(manifest, (str, Path)) else PublishManifest.from_mapping(manifest)


def _atomic_write_bytes(manifest_path: Path, payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    tmp_path = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    replaced = False
    try:
        with tmp_path.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, manifest_path)
        replaced = True
    finally:
        if not replaced:
            tmp_path.unlink(missing_ok=True)
    return digest


def _atomic_write_manifest(manifest_path: Path, manifest: PublishManifest) -> str:
    return _atomic_write_bytes(manifest_path, manifest.canonical_bytes())


def _store_paths(store_root: str) -> tuple[Path, Path, Path, Path]:
    root = Path(store_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Approved store_root does not exist: {root}")
    return root, root / "parquet_data", root / "identities.jsonl", root / "batches.jsonl"


def _resolve_qualified_view(connection: duckdb.DuckDBPyConnection, view_name: str) -> str:
    reader._validate_view_name(view_name)
    q = lambda ident: '"' + str(ident).replace('"', '""') + '"'
    catalog, schema = connection.execute("SELECT current_catalog(), current_schema()").fetchone()
    return f"{q(catalog)}.{q(schema)}.{q(view_name)}"


def _build_approved_view_sql(
    manifest: PublishManifest, view_name: str, *, target_sql: str | None = None,
) -> tuple[str, dict[tuple[str, str, str], int]]:
    reader._validate_view_name(view_name)
    view_ref = target_sql if target_sql is not None else f'"{view_name}"'
    if not manifest.approved_batches_by_id:
        empty_ddl = reader.view_sql(Path("."), lambda: [], view_name)
        if target_sql is not None:
            empty_ddl = empty_ddl.replace(f'CREATE OR REPLACE VIEW "{view_name}" AS ', f"CREATE OR REPLACE VIEW {view_ref} AS ", 1)
        return empty_ddl, {}
    branches, expected = [], {}
    for fid, entry in sorted(manifest.approved_batches_by_id.items()):
        root, parquet_root, id_path, b_path = _store_paths(entry.store_root)
        identities, batches = ledger._load_committed_state(id_path, b_path)
        shards = reader._select_approved_shards(parquet_root, identities, batches, {fid: entry.to_dict()}, store_root=root)
        branches.append(reader._view_branch_sql(parquet_root, shards))
        for shard in shards:
            key = (shard["factor_id"], shard["factor_identity_hash"], str(shard["batch_id"]))
            expected[key] = expected.get(key, 0) + int(shard["row_count"])
    return f"CREATE OR REPLACE VIEW {view_ref} AS " + " UNION ALL ".join(branches), expected


def approved_view_sql(
    manifest: str | Path | PublishManifest | Mapping[str, Any], view_name: str = DEFAULT_APPROVED_VIEW_NAME,
) -> str:
    """Build CREATE OR REPLACE VIEW SQL aggregating approved batches across physical store roots."""
    return _build_approved_view_sql(_coerce_manifest(manifest), view_name)[0]


def create_approved_view(
    connection: duckdb.DuckDBPyConnection,
    manifest: str | Path | PublishManifest | Mapping[str, Any],
    view_name: str = DEFAULT_APPROVED_VIEW_NAME,
) -> None:
    """Create or refresh a DuckDB view aggregating approved batches across physical store roots."""
    reader._validate_view_name(view_name)

    def _apply(resolved: PublishManifest) -> None:
        qualified = _resolve_qualified_view(connection, view_name)
        ddl, _ = _build_approved_view_sql(resolved, view_name, target_sql=qualified)
        connection.execute("SET TimeZone = 'UTC'")
        connection.execute(ddl)

    if isinstance(manifest, (str, Path)):
        path = Path(manifest).expanduser().resolve()
        if not path.parent.is_dir() or (not path.exists() and not path.with_name(f".{path.name}.lock").exists()):
            raise ValueError(f"Failed to load publish manifest {path}: {os.strerror(errno.ENOENT)}")
        with _manifest_lock(path):
            _apply(_load_publish_manifest_unlocked(path))
    else:
        _apply(_coerce_manifest(manifest))


def read_approved_values(
    manifest: str | Path | PublishManifest | Mapping[str, Any],
    *, factor_id: str | Sequence[str] | None = None, connection: duckdb.DuckDBPyConnection | None = None, **filters: Any,
) -> pd.DataFrame:
    """Read approved factor values across one or more physical store roots (fail-closed; path reads share publish lock)."""
    disallowed = set(filters) & {"approved_manifest", "approved_batches_by_id", "store_root"}
    if disallowed:
        raise ValueError(f"Unsupported filter arguments for read_approved_values: {sorted(disallowed)}")
    resolved = _coerce_manifest(manifest)
    if not resolved.approved_batches_by_id:
        empty_plan = reader.plan_read(Path("."), lambda: ({}, []), factor_id=factor_id, **filters)
        return reader.read_factor_values(empty_plan, None)
    req_fids = (
        {validate_factor_id(item) for item in ([factor_id] if isinstance(factor_id, str) else list(factor_id))}
        if factor_id is not None else None
    )
    frames, market_dbs, seen_mdbs = [], [], set()
    for fid, entry in sorted(resolved.approved_batches_by_id.items()):
        root, parquet_root, id_path, b_path = _store_paths(entry.store_root)
        plan = reader.plan_read(
            parquet_root, lambda ip=id_path, bp=b_path: ledger._load_committed_state(ip, bp),
            store_root=root, factor_id=factor_id, approved_batches_by_id={fid: entry.to_dict()}, **filters,
        )
        if req_fids is not None and fid not in req_fids:
            continue
        frame = reader.read_factor_values(plan, connection)
        if not frame.empty:
            frames.append(frame)
            for mdb in frame.attrs.get("market_databases", ()):
                key = json.dumps(mdb, sort_keys=True)
                if key not in seen_mdbs:
                    seen_mdbs.add(key)
                    market_dbs.append(mdb)
    if not frames:
        return reader.read_factor_values(FactorReadPlan((), (), None, (), "", ()), None)
    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["factor_id", "factor_identity_hash", "instrument_id", "timestamp_utc"], kind="mergesort")
        .loc[:, list(TABLE_COLUMNS)].reset_index(drop=True)
    )
    if market_dbs:
        combined.attrs["market_databases"] = market_dbs
    return combined


def _collect_deprecated(prev: Mapping[str, PublishedFactorEntry], cur: Mapping[str, PublishedFactorEntry]) -> list[dict[str, str]]:
    keep = {(e.factor_id, e.factor_identity_hash, bid) for e in cur.values() for bid in e.approved_batch_ids}
    return [
        {"factor_id": e.factor_id, "batch_id": bid, "factor_identity_hash": e.factor_identity_hash, "revision_id": e.revision_id}
        for _, e in sorted(prev.items()) for bid in e.approved_batch_ids
        if (e.factor_id, e.factor_identity_hash, bid) not in keep
    ]


def _verify_dual_paths(
    manifest: PublishManifest, *, view_name: str,
    deprecated_batches: Sequence[Mapping[str, str]] = (), removed_factor_ids: Sequence[str] = (),
    connection: duckdb.DuckDBPyConnection | None = None,
    target_sql: str | None = None, execute_ddl: bool = True,
) -> dict[str, Any]:
    view_ddl, expected = _build_approved_view_sql(manifest, view_name, target_sql=target_sql)
    view_sum = reader._query_view_summary(view_ddl, view_name, connection=connection, target_sql=target_sql, execute_ddl=execute_ddl)
    read_df = read_approved_values(manifest, connection=connection)
    read_by_factor: dict[str, int] = {}
    read_by_triple: dict[tuple[str, str, str], int] = {}
    if not read_df.empty:
        for (fid, fhash, bid), cnt in read_df.groupby(["factor_id", "factor_identity_hash", "batch_id"]).size().items():
            read_by_factor[str(fid)] = read_by_factor.get(str(fid), 0) + int(cnt)
            read_by_triple[(str(fid), str(fhash), str(bid))] = int(cnt)
    if view_sum["by_triple"] != expected or read_by_triple != expected:
        raise ValueError(f"Dual-path publish verification mismatch: expected={expected}, view={view_sum['by_triple']}, read={read_by_triple}")
    dep_keys = {(item["factor_id"], item["factor_identity_hash"], item["batch_id"]) for item in deprecated_batches}
    rem_set = set(removed_factor_ids)
    view_dep = sum(c for k, c in view_sum["by_triple"].items() if k in dep_keys or k[0] in rem_set)
    read_dep = sum(c for k, c in read_by_triple.items() if k in dep_keys or k[0] in rem_set)
    if view_dep != 0 or read_dep != 0:
        raise ValueError(f"Deprecated or removed batches remain visible: view={view_dep}, read={read_dep}")
    return {
        "ok": True, "view_name": view_name, "view_row_count": view_sum["total_rows"],
        "read_row_count": int(len(read_df)), "view_factor_counts": view_sum["by_factor"],
        "read_factor_counts": read_by_factor, "view_deprecated_rows": view_dep, "read_deprecated_rows": read_dep,
    }


def _commit_change(
    path: Path, candidate: PublishManifest, *, target_view: str, deprecated: Sequence[Mapping[str, str]],
    removed_fids: Sequence[str] = (), duckdb_conn: duckdb.DuckDBPyConnection | None = None,
    write_manifest: bool = True, **extra: Any,
) -> dict[str, Any]:
    verification = _verify_dual_paths(candidate, view_name=target_view, deprecated_batches=deprecated, removed_factor_ids=removed_fids)
    if duckdb_conn is None:
        sha = _atomic_write_manifest(path, candidate) if write_manifest else hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        qualified_view = _resolve_qualified_view(duckdb_conn, target_view)
        qualified_ddl, _ = _build_approved_view_sql(candidate, target_view, target_sql=qualified_view)
        prior_bytes = path.read_bytes() if path.is_file() else None
        duckdb_conn.execute("SET TimeZone = 'UTC'")
        duckdb_conn.begin()
        manifest_written, committed = False, False
        try:
            duckdb_conn.execute(qualified_ddl)
            verification = _verify_dual_paths(
                candidate, view_name=target_view, deprecated_batches=deprecated, removed_factor_ids=removed_fids,
                connection=duckdb_conn, target_sql=qualified_view, execute_ddl=False,
            )
            if write_manifest or prior_bytes is None:
                sha = _atomic_write_manifest(path, candidate)
                manifest_written = True
            else:
                sha = hashlib.sha256(prior_bytes).hexdigest()
            duckdb_conn.commit()
            committed = True
        finally:
            if not committed:
                try:
                    duckdb_conn.rollback()
                except duckdb.TransactionException:
                    pass
                finally:
                    if manifest_written:
                        if prior_bytes is None:
                            path.unlink(missing_ok=True)
                        else:
                            _atomic_write_bytes(path, prior_bytes)
    payload = candidate.to_dict()
    return {
        "manifest_path": str(path), "manifest_sha256": sha, "deprecated_batches": list(deprecated),
        "approved_batches_by_id": payload["approved_batches_by_id"],
        "last_known_good_approved_set": payload["last_known_good_approved_set"],
        "verification": verification, **extra,
    }


def _normalize_entries(
    entries: Sequence[PublishedFactorEntry | Mapping[str, Any]] | Mapping[str, PublishedFactorEntry | Mapping[str, Any]],
) -> dict[str, PublishedFactorEntry]:
    if isinstance(entries, Mapping):
        if not entries:
            raise ValueError("apply_approved_publish requires at least one entry")
        return dict(_freeze_entries(entries))
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence) or not entries:
        raise ValueError("apply_approved_publish requires a non-empty sequence or mapping of entries")
    out: dict[str, PublishedFactorEntry] = {}
    for raw in entries:
        entry = raw if isinstance(raw, PublishedFactorEntry) else PublishedFactorEntry.from_mapping(raw)
        if entry.factor_id in out:
            raise ValueError(f"Duplicate factor_id in publish entries: {entry.factor_id!r}")
        out[entry.factor_id] = entry
    return out


def apply_approved_publish(
    manifest_path: str | Path,
    entries: Sequence[PublishedFactorEntry | Mapping[str, Any]] | Mapping[str, PublishedFactorEntry | Mapping[str, Any]],
    *, duckdb_conn: duckdb.DuckDBPyConnection | None = None, view_name: str | None = None,
) -> dict[str, Any]:
    """Atomically publish approved factor entries, snapshot last_known_good, and refresh/verify view."""
    path = Path(manifest_path).expanduser().resolve()
    target_view = DEFAULT_APPROVED_VIEW_NAME if view_name is None else reader._validate_view_name(view_name)
    incoming = _normalize_entries(entries)
    with _manifest_lock(path):
        existed = path.is_file()
        current = _load_publish_manifest_unlocked(path) if existed else None
        prev = dict(current.approved_batches_by_id) if current is not None else {}
        nxt = dict(prev) | incoming
        changed = (not existed) or (nxt != prev)
        next_lkg = None if not existed else (prev if changed else (current.last_known_good_approved_set if current is not None else None))
        candidate = PublishManifest(nxt, next_lkg)
        return _commit_change(
            path, candidate, target_view=target_view, deprecated=_collect_deprecated(prev, nxt),
            duckdb_conn=duckdb_conn, write_manifest=changed, changed=changed,
        )


def rollback_to_last_known_good(
    manifest_path: str | Path, *, duckdb_conn: duckdb.DuckDBPyConnection | None = None, view_name: str | None = None,
) -> dict[str, Any]:
    """Atomically roll back publish manifest to last_known_good_approved_set and verify dual paths."""
    path = Path(manifest_path).expanduser().resolve()
    target_view = DEFAULT_APPROVED_VIEW_NAME if view_name is None else reader._validate_view_name(view_name)
    with _manifest_lock(path):
        current = _load_publish_manifest_unlocked(path)
        if current.last_known_good_approved_set is None:
            raise ValueError("No last_known_good_approved_set available for rollback; use remove_published_factor for first-publish removal")
        restored = dict(current.last_known_good_approved_set)
        removed_fids = sorted(set(current.approved_batches_by_id) - set(restored))
        candidate = PublishManifest(restored, None)
        return _commit_change(
            path, candidate, target_view=target_view, deprecated=_collect_deprecated(current.approved_batches_by_id, restored),
            removed_fids=removed_fids, duckdb_conn=duckdb_conn,
            restored_factor_ids=sorted(restored), removed_factor_ids=removed_fids,
        )


def remove_published_factor(
    manifest_path: str | Path, factor_id: str, *, duckdb_conn: duckdb.DuckDBPyConnection | None = None, view_name: str | None = None,
) -> dict[str, Any]:
    """Remove a published factor from the manifest, refresh view, and verify strictly 0 rows on both paths."""
    path = Path(manifest_path).expanduser().resolve()
    fid = validate_factor_id(factor_id)
    target_view = DEFAULT_APPROVED_VIEW_NAME if view_name is None else reader._validate_view_name(view_name)
    with _manifest_lock(path):
        current = _load_publish_manifest_unlocked(path)
        if fid not in current.approved_batches_by_id:
            raise ValueError(f"factor_id {fid!r} is not present in publish manifest {path}")
        removed_entry = current.approved_batches_by_id[fid]
        remaining = {k: v for k, v in current.approved_batches_by_id.items() if k != fid}
        lkg = current.last_known_good_approved_set
        if lkg is None:
            next_lkg = None
        else:
            stripped = {k: v for k, v in lkg.items() if k != fid}
            next_lkg = None if (not stripped or stripped == remaining) else stripped
        candidate = PublishManifest(remaining, next_lkg)
        return _commit_change(
            path, candidate, target_view=target_view, deprecated=_collect_deprecated({fid: removed_entry}, remaining),
            removed_fids=(fid,), duckdb_conn=duckdb_conn,
            removed_factor_id=fid, removed_entry=removed_entry.to_dict(),
        )
