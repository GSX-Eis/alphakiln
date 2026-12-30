"""Parquet shard publication, conflict detection and rollback."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.slots import CalendarSlot

from ._streaming_writer import (
    _build_month_table as _build_month_table,
    _deduplicate_against_committed,
    _reindex_batch as _reindex_batch,
    _resolve_mapped as _resolve_mapped,
)
from .identity import (
    _validate_identity_record,
)
from .ledger import (
    _append_jsonl_line,
    _read_jsonl_cached,
    _trim_unterminated_trailing_line,
)
from .schema import (
    DEFAULT_ROW_GROUP_SIZE,
    _require_nonempty_str,
    FactorWriteReceipt,
    validate_factor_id,
    validate_sha256_hex,
)
from .validation import (
    _is_strictly_sorted_inst_ts as _is_strictly_sorted_inst_ts,
    _prepare_batch,
    _validate_and_prepare_batch as _validate_and_prepare_batch,
    _validate_calendars_for_batch as _validate_calendars_for_batch,
    _validate_session_calendar_pairs as _validate_session_calendar_pairs,
    _validate_text_series as _validate_text_series,
)


def append_compact_factor_values(
    values: pd.DataFrame | dict[str, Any], *, meta: Mapping[str, Any], values_owned: bool = False, **kwargs: Any,
) -> FactorWriteReceipt:
    """Validate and stream-write 4 varying columns + compact metadata without 13-col expansion."""
    return append_factor_values(values, _compact_meta=meta, _values_owned=values_owned, **kwargs)


def append_factor_values(
    df: pd.DataFrame | dict[str, Any],
    *,
    root: Path,
    parquet_root: Path,
    identities_path: Path,
    batches_path: Path,
    write_lock: Callable[[], AbstractContextManager[None]],
    load_committed_state: Callable[[], tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]],
    identity_record: Mapping[str, Any] | None = None,
    calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
    strict_source_build_id: bool = False,
    write_owner: str | None = None,
    revision_id: str | None = None,
    _compact_meta: Mapping[str, Any] | None = None,
    _values_owned: bool = False,
) -> FactorWriteReceipt:
    """Validate and idempotently append a single-identity batch; never updates or deletes."""
    validated_rev = _require_nonempty_str(revision_id, "revision_id") if revision_id is not None else None
    clean = _prepare_batch(df, calendar=calendar, compact_meta=_compact_meta, values_owned=_values_owned)
    if isinstance(df, dict):
        df.clear()
    if clean.empty:
        if identity_record is None:
            raise ValueError("Empty batch requires identity_record or at least one row")
        validated_rec = _validate_identity_record(identity_record, for_write=True)
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        return FactorWriteReceipt(
            batch_id=uuid.uuid4().hex,
            factor_id=validated_rec["factor_id"],
            factor_identity_hash=validated_rec["factor_identity_hash"],
            frequency=validated_rec["output_frequency"],
            session_view=str(validated_rec["session_view"]),
            inserted=0,
            skipped=0,
            shards_written=(),
            created_at=now_iso,
        )

    fid, fhash, freq, view, batch_id = (
        clean.factor_id, clean.factor_identity_hash, clean.frequency, clean.session_view, clean.batch_id,
    )
    incoming_sessions = set(clean.sid_uniques.tolist())

    validated_id_rec: dict[str, Any] | None = None
    if identity_record is not None:
        validated_id_rec = _validate_identity_record(
            identity_record,
            expected_hash=fhash,
            expected_factor_id=fid,
            expected_frequency=freq,
            expected_session_view=view,
            for_write=True,
        )

    inc_ts_ns_arr = clean.timestamp_utc.asi8
    inc_min_ns = int(inc_ts_ns_arr.min())
    inc_max_ns = int(inc_ts_ns_arr.max())

    with write_lock():
        _trim_unterminated_trailing_line(identities_path)
        _trim_unterminated_trailing_line(batches_path)
        identities, committed_batches = load_committed_state()
        existing_id_rec = identities.get(fhash)
        if existing_id_rec is None and validated_id_rec is None:
            raise ValueError(
                f"factor_identity_hash {fhash} is not registered in {identities_path.name}; "
                "a verifiable identity_record is required"
            )
        registered = validated_id_rec
        if existing_id_rec is not None:
            registered = _validate_identity_record(
                existing_id_rec, expected_hash=fhash, expected_factor_id=fid,
                expected_frequency=freq, expected_session_view=view, for_write=True,
            )
        assert registered is not None
        payload = json.loads(registered["identity_payload_json"])
        expected_calendars = payload["calendar_hash"]
        ch = clean.calendar_hash
        if isinstance(ch, (str, dict)):
            for inst in clean.inst_uniques:
                expected = expected_calendars.get(inst) if isinstance(expected_calendars, dict) else expected_calendars
                if (ch if isinstance(ch, str) else ch[inst]) != expected:
                    raise ValueError(f"calendar_hash for {inst!r} does not match the factor identity")
        else:
            for inst, cal_hash in pd.DataFrame({"instrument_id": clean.instrument_id, "calendar_hash": ch}, copy=False).drop_duplicates().itertuples(index=False):
                expected = expected_calendars.get(inst) if isinstance(expected_calendars, dict) else expected_calendars
                if cal_hash != expected:
                    raise ValueError(f"calendar_hash for {inst!r} does not match the factor identity")
        if (clean.code_version != registered["code_version"]) if isinstance(clean.code_version, str) else not bool((clean.code_version == registered["code_version"]).all()):
            raise ValueError("code_version does not match the factor identity")

        to_write, skipped = _deduplicate_against_committed(
            clean,
            parquet_root=parquet_root,
            committed_batches=committed_batches,
            registered=registered,
            inc_min_ns=inc_min_ns,
            inc_max_ns=inc_max_ns,
            incoming_sessions=incoming_sessions,
            strict_source_build_id=strict_source_build_id,
        )

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        if to_write.empty:
            return FactorWriteReceipt(
                batch_id=batch_id,
                factor_id=fid,
                factor_identity_hash=fhash,
                frequency=freq,
                session_view=view,
                inserted=0,
                skipped=skipped,
                shards_written=(),
                created_at=now_iso,
            )

        del clean
        if not to_write.strictly_sorted:
            sort_idx = np.lexsort((to_write.timestamp_utc.asi8, to_write.instrument_id))
            to_write = _reindex_batch(to_write, sort_idx, strictly_sorted=True)
            del sort_idx

        owner_prefix = _owner_tag(write_owner) if isinstance(write_owner, str) and write_owner.strip() else "anon"
        staging_dir = root / f".staging-{batch_id}-{uuid.uuid4().hex[:8]}"
        init_dir = root / f".init-staging-{owner_prefix}-{batch_id}-{uuid.uuid4().hex[:8]}"
        shards_meta: list[dict[str, Any]] = []
        shards_written: list[str] = []
        replaced_dest_files: list[Path] = []
        committed = False
        total_rows = int(len(to_write))
        try:
            init_dir.mkdir(parents=True, exist_ok=True)
            with (init_dir / ".writer_meta.json").open("w", encoding="utf-8") as mf:
                mf.write(json.dumps({"batch_id": batch_id, "factor_id": fid, "write_owner": write_owner, "pid": os.getpid()}, sort_keys=True))
                mf.flush()
                os.fsync(mf.fileno())
            os.rename(init_dir, staging_dir)
            sid_ym = [str(s)[:7] for s in to_write.sid_uniques]
            unique_yms = sorted(set(sid_ym))
            ym_to_id = {ym: idx for idx, ym in enumerate(unique_yms)}
            row_ym_id = np.array([ym_to_id[ym] for ym in sid_ym], dtype=np.int32)[to_write.sid_codes]
            counts = np.bincount(row_ym_id, minlength=len(unique_yms))
            order = np.argsort(row_ym_id, kind="stable")
            del row_ym_id
            to_write_ts_ns, to_write_sids = to_write.timestamp_utc.asi8, to_write.session_id
            cursor = 0
            for ym_idx, ym in enumerate(unique_yms):
                cnt = int(counts[ym_idx])
                if cnt == 0:
                    continue
                row_idx = order[cursor : cursor + cnt]
                cursor += cnt
                part_dir_rel = Path(f"factor_id={fid}") / f"frequency={freq}" / f"year_month={ym}"
                part_name = f"part-{fhash[:12]}-{batch_id}-{uuid.uuid4().hex[:6]}.parquet"
                staged_file = staging_dir / f"{ym}_{part_name}"
                dest_dir = parquet_root / part_dir_rel
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_file = dest_dir / part_name
                if dest_file.exists():
                    raise FileExistsError(f"Refusing to overwrite existing Parquet shard: {dest_file}")

                table: pa.Table | None = None
                try:
                    table = _build_month_table(
                        to_write, row_idx, use_arrow_repeat=_compact_meta is not None, pa_mod=pa,
                    )
                    pq.write_table(
                        table,
                        str(staged_file),
                        compression="zstd",
                        row_group_size=DEFAULT_ROW_GROUP_SIZE,
                    )
                finally:
                    table = None
                    pa.default_memory_pool().release_unused()

                os.replace(staged_file, dest_file)
                replaced_dest_files.append(dest_file)
                rel_path = str(part_dir_rel / part_name)
                uniq_sids, sid_counts = np.unique(to_write_sids[row_idx], return_counts=True)
                sess_counts = {str(k): int(v) for k, v in zip(uniq_sids, sid_counts)}
                part_ts_ns = to_write_ts_ns[row_idx]
                shards_meta.append(
                    {
                        "year_month": str(ym),
                        "part_path": rel_path,
                        "row_count": int(len(row_idx)),
                        "has_epoch_ns": True,
                        "sessions": sess_counts,
                        "min_timestamp_ns": int(part_ts_ns.min()),
                        "max_timestamp_ns": int(part_ts_ns.max()),
                    }
                )
                shards_written.append(rel_path)

            if fhash not in identities:
                assert validated_id_rec is not None
                _append_jsonl_line(identities_path, validated_id_rec)

            batch_rec = {
                "record_type": "batch",
                "status": "committed",
                "batch_id": batch_id,
                "factor_id": fid,
                "factor_identity_hash": fhash,
                "slot_id": registered["slot_id"],
                "frequency": freq,
                "session_view": view,
                "row_count": total_rows,
                "created_at": now_iso,
                "shards": shards_meta,
            }
            if validated_rev is not None:
                batch_rec["revision_id"] = validated_rev
            _append_jsonl_line(batches_path, batch_rec)
            committed = True
        finally:
            if not committed:
                for dest_file in replaced_dest_files:
                    try:
                        if dest_file.exists():
                            dest_file.unlink()
                    except OSError:
                        pass
            for tmp_dir in (init_dir, staging_dir):
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        return FactorWriteReceipt(
            batch_id=batch_id,
            factor_id=fid,
            factor_identity_hash=fhash,
            frequency=freq,
            session_view=view,
            inserted=total_rows,
            skipped=skipped,
            shards_written=tuple(shards_written),
            created_at=now_iso,
        )


def _owner_tag(write_owner: str) -> str:
    return hashlib.sha256(write_owner.encode("utf-8")).hexdigest()[:12]


def _cleanup_uncommitted_owned_locked(root: Path, parquet_root: Path, committed_batches: list[dict[str, Any]], write_owner: str) -> int:
    """Under writer lock, remove only uncommitted shards and staging dirs explicitly owned by ``write_owner``."""
    committed_pairs = {(str(b.get("factor_id") or ""), str(b.get("batch_id") or "")) for b in committed_batches if b.get("status") == "committed" and b.get("batch_id")}
    committed_paths = {str(s["part_path"]) for b in committed_batches if b.get("status") == "committed" for s in (b.get("shards") or ())}
    init_prefix = f".init-staging-{_owner_tag(write_owner)}-"
    removed = 0
    for entry in (root.iterdir() if root.is_dir() else ()):
        if entry.is_dir() and entry.name.startswith(init_prefix):
            if any(child.name != ".writer_meta.json" or not child.is_file() for child in entry.iterdir()):
                continue
            meta_path = entry / ".writer_meta.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    meta = None
                if isinstance(meta, dict):
                    owner_val = meta.get("write_owner")
                    if isinstance(owner_val, str) and owner_val.strip() and owner_val != write_owner:
                        continue
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
            continue
        if not (entry.is_dir() and entry.name.startswith(".staging-")):
            continue
        meta_path = entry / ".writer_meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict) or meta.get("write_owner") != write_owner:
            continue
        bid, fid, pid = meta.get("batch_id"), meta.get("factor_id"), meta.get("pid")
        if (
            not isinstance(bid, str) or not bid.strip() or any(tok in bid for tok in ("/", "\\", "..", "*", "?"))
            or not isinstance(fid, str) or not fid.strip() or any(tok in fid for tok in ("/", "\\", ".."))
            or not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0)
            or not entry.name.startswith(f".staging-{bid}-")
        ):
            continue
        if (fid, bid) not in committed_pairs and parquet_root.is_dir():
            froot = parquet_root / f"factor_id={fid}"
            if froot.is_dir():
                for path in froot.rglob(f"part-*-{bid}-*.parquet"):
                    if str(path.relative_to(parquet_root)) not in committed_paths:
                        path.unlink(missing_ok=True); removed += 1
        shutil.rmtree(entry, ignore_errors=True); removed += 1
    return removed


def bind_batch_revision(
    *,
    root: Path,
    parquet_root: Path,
    identities_path: Path,
    batches_path: Path,
    revision_bindings_path: Path,
    write_lock: Callable[[], AbstractContextManager[None]],
    load_committed_state: Callable[[], tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]],
    factor_id: str,
    batch_id: str,
    factor_identity_hash: str,
    revision_id: str,
) -> dict[str, Any]:
    """Idempotently bind a unique committed batch to a trusted revision_id without rewriting shards."""
    fid = validate_factor_id(factor_id)
    bid = _require_nonempty_str(batch_id, "batch_id")
    fhash = validate_sha256_hex(factor_identity_hash, "factor_identity_hash")
    rev = _require_nonempty_str(revision_id, "revision_id")
    resolved_pq = parquet_root.expanduser().resolve()
    with write_lock():
        _trim_unterminated_trailing_line(revision_bindings_path)
        identities, committed_batches = load_committed_state()
        if str(identities.get(fhash, {}).get("factor_id")) != fid:
            raise ValueError(f"factor_identity_hash {fhash} for factor_id={fid!r} is missing or mismatched")
        matched = [
            b for b in committed_batches
            if str(b.get("factor_id") or "") == fid
            and str(b.get("batch_id") or "") == bid
            and str(b.get("factor_identity_hash") or "") == fhash
        ]
        if len(matched) != 1:
            raise ValueError(
                f"Cannot bind revision_id for ({fid!r}, {bid!r}): expected 1 committed batch, found {len(matched)}"
            )
        batch = matched[0]
        if batch.get("revision_id") is not None and str(batch["revision_id"]) != rev:
            raise ValueError(f"Committed batch ({fid!r}, {bid!r}) already has revision_id={batch['revision_id']!r}")
        bshards = batch.get("shards")
        if not isinstance(bshards, list) or not bshards:
            raise ValueError(f"Committed batch ({fid!r}, {bid!r}) has no shards")
        shard_paths = [str(s["part_path"]) for s in bshards]
        for rel in shard_paths:
            if not (resolved_pq / rel).resolve().is_relative_to(resolved_pq) or not (resolved_pq / rel).is_file():
                raise ValueError(f"Committed shard file missing for ({fid!r}, {bid!r}): {rel!r}")
        existing_rows, corrupt, _ = _read_jsonl_cached(revision_bindings_path)
        if corrupt:
            raise ValueError(f"Corrupt revision_bindings ledger entries: {corrupt}")
        for row in existing_rows:
            if (row.get("factor_id"), row.get("batch_id"), row.get("factor_identity_hash")) == (fid, bid, fhash):
                if row.get("revision_id") == rev and list(row.get("shard_paths") or []) == shard_paths:
                    return dict(row)
                raise ValueError(f"Conflicting revision binding already exists for ({fid!r}, {bid!r})")
        record = {
            "record_type": "revision_binding",
            "factor_id": fid,
            "batch_id": bid,
            "factor_identity_hash": fhash,
            "revision_id": rev,
            "shard_paths": shard_paths,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        _append_jsonl_line(revision_bindings_path, record)
        return record


def recover_uncommitted(
    *, root: Path, parquet_root: Path, identities_path: Path, batches_path: Path,
    write_lock: Callable[[], AbstractContextManager[None]],
    load_committed_state: Callable[[], tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]],
    write_owner: str,
) -> int:
    """Acquire writer lock and clean only uncommitted shards and staging dirs belonging to ``write_owner``."""
    if not isinstance(write_owner, str) or not write_owner.strip():
        raise ValueError("recover_uncommitted requires a non-empty write_owner")
    if not root.exists():
        return 0
    with write_lock():
        _trim_unterminated_trailing_line(identities_path)
        _trim_unterminated_trailing_line(batches_path)
        _, committed_batches = load_committed_state()
        return _cleanup_uncommitted_owned_locked(root, parquet_root, committed_batches, write_owner)
