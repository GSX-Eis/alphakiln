"""Approved publish-manifest whitelist parsing, revision bindings, and shard selection."""
from __future__ import annotations

import errno
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

from utils import file_lock

from .ledger import _read_jsonl_cached
from .schema import (
    _require_nonempty_str,
    _shard_ownership_fields,
    validate_factor_id,
    validate_sha256_hex,
)

PUBLISH_MANIFEST_SCHEMA_VERSION = "market_factor_publish_manifest.v1"


@contextmanager
def _manifest_lock(manifest_path: Path, *, shared: bool = False) -> Iterator[None]:
    if not shared:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest_path.with_name(f".{manifest_path.name}.lock")
    mode = file_lock.LOCK_SH if shared else file_lock.LOCK_EX
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    except OSError as exc:
        if not shared or exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        if lock_path.exists():
            fd = os.open(str(lock_path), os.O_RDONLY)
        else:
            yield
            return
    try:
        with file_lock.locked(fd, mode):
            yield
    finally:
        os.close(fd)


def _read_manifest_json_file(manifest_path: str | Path, *, locked: bool = True) -> Any:
    path = Path(manifest_path).expanduser().resolve()
    try:
        if not locked:
            raw_text = path.read_text(encoding="utf-8")
        elif not path.exists() and not path.with_name(f".{path.name}.lock").exists():
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
        else:
            with _manifest_lock(path, shared=True):
                raw_text = path.read_text(encoding="utf-8")
        return json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to load publish manifest {path}: {exc}") from exc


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
    batch_ids = tuple(sorted(batch_ids))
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
        raw = _read_manifest_json_file(approved_manifest, locked=True) if isinstance(approved_manifest, (str, Path)) else approved_manifest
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
