"""Append-only JSONL ledgers and their POSIX writer lock."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from utils import file_lock
from utils.time_axis import Frequency

from .schema import (
    _canonical_json,
    _require_nonempty_str,
    validate_factor_id,
    validate_sha256_hex,
)

_FULL_HASH_THRESHOLD = 4 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024
_CACHE_MAX_ENTRIES = 16


@dataclass
class _JsonlCacheEntry:
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int
    parsed_offset: int
    parsed_lines: int
    prefix_digest: bytes
    file_digest: bytes | None
    records: list[dict[str, Any]]
    trailing_incomplete: list[dict[str, Any]]


_CACHE_LOCK = threading.Lock()
_JSONL_CACHE: OrderedDict[str, _JsonlCacheEntry] = OrderedDict()
_PATH_LOCKS: weakref.WeakValueDictionary[str, threading.Lock] = weakref.WeakValueDictionary()


def _get_path_lock(key: str) -> threading.Lock:
    with _CACHE_LOCK:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def _identity_filters(
    factor_id: str | None,
    frequency: str | None,
    slot_id: str | None,
    factor_identity_hash: str | None,
) -> dict[str, str]:
    filters = {}
    if factor_id is not None:
        filters["factor_id"] = validate_factor_id(factor_id)
    if frequency is not None:
        parsed = Frequency.parse(frequency)
        if parsed.canonical is None:
            raise ValueError(f"Invalid frequency: {frequency!r}")
        filters["frequency"] = parsed.canonical
    if slot_id is not None:
        filters["slot_id"] = _require_nonempty_str(slot_id, "slot_id")
    if factor_identity_hash is not None:
        filters["factor_identity_hash"] = validate_sha256_hex(factor_identity_hash, "factor_identity_hash")
    return filters


def _matches_filters(record: Mapping[str, Any], filters: Mapping[str, str]) -> bool:
    output_fields = {"frequency": record.get("output_frequency") or record.get("frequency")}
    return all(output_fields.get(field, record.get(field)) == value for field, value in filters.items())


def _trim_unterminated_trailing_line(path: Path) -> None:
    """Under writer lock, trim an uncommitted unterminated trailing line before appending."""
    if not path.is_file():
        return
    fd = os.open(str(path), os.O_RDWR)
    try:
        size = os.lseek(fd, 0, os.SEEK_END)
        if size <= 0:
            return
        os.lseek(fd, size - 1, os.SEEK_SET)
        if os.read(fd, 1) == b"\n":
            return
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, size)
        last_nl = raw.rfind(b"\n")
        trim_to = 0 if last_nl == -1 else last_nl + 1
        os.ftruncate(fd, trim_to)
        os.fsync(fd)
    finally:
        os.close(fd)


def _append_jsonl_line(path: Path, record: Mapping[str, Any]) -> None:
    _trim_unterminated_trailing_line(path)
    line = (_canonical_json(dict(record)) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = 0
        while written < len(line):
            n = os.write(fd, line[written:])
            if n <= 0:
                raise OSError(f"Short write appending to {path}")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)


def _parse_jsonl_bytes(
    path: Path, raw: bytes, *, start_line: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Parse newline-terminated JSONL records, tracking parsed byte offset and line count."""
    records: list[dict[str, Any]] = []
    corrupt: list[dict[str, Any]] = []
    trailing_incomplete: list[dict[str, Any]] = []
    pos = 0
    line_no = start_line
    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        line_no += 1
        if nl == -1:
            trailing_incomplete.append({"file": str(path), "line": line_no, "reason": "unterminated_line"})
            line_no -= 1
            break
        raw_line = raw[pos : nl + 1]
        pos = nl + 1
        text = raw_line.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict):
                corrupt.append({"file": str(path), "line": line_no, "reason": "non_object_json"})
                continue
            records.append(obj)
        except json.JSONDecodeError as exc:
            corrupt.append({"file": str(path), "line": line_no, "reason": f"json_error: {exc}"})
    return records, corrupt, trailing_incomplete, pos, line_no


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read complete JSONL records without writer lock; separate mid-file corrupt vs trailing partial lines."""
    if not path.is_file():
        return [], [], []
    records, corrupt, trailing_incomplete, _, _ = _parse_jsonl_bytes(path, path.read_bytes())
    return records, corrupt, trailing_incomplete


def _blake2b_digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _stream_prefix_and_tail(path: str, prefix_len: int) -> tuple[bytes, bytes]:
    hasher = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as fh:
        remaining = prefix_len
        while remaining > 0:
            chunk = fh.read(min(_HASH_CHUNK_BYTES, remaining))
            if not chunk:
                return b"", b""
            hasher.update(chunk)
            remaining -= len(chunk)
        return hasher.digest(), fh.read()


def _update_cache_from_parse(
    key: str, path: Path, st: os.stat_result, raw: bytes, *,
    prefix_base: bytes | None = None, file_digest: bytes | None, base_entry: _JsonlCacheEntry | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    start_line = base_entry.parsed_lines if base_entry is not None else 0
    recs, corrupt, trailing, delta_off, line_count = _parse_jsonl_bytes(path, raw, start_line=start_line)
    all_recs = (base_entry.records + recs) if base_entry is not None else recs
    if corrupt:
        with _CACHE_LOCK:
            _JSONL_CACHE.pop(key, None)
        return all_recs, corrupt, trailing
    base_off = base_entry.parsed_offset if base_entry is not None else 0
    new_offset = base_off + delta_off
    if prefix_base is not None:
        prefix_digest = _blake2b_digest(prefix_base + raw[:delta_off])
    elif delta_off == 0 and base_entry is not None:
        prefix_digest = base_entry.prefix_digest
    elif base_entry is None:
        prefix_digest = _blake2b_digest(raw[:new_offset])
    else:
        prefix_digest, _ = _stream_prefix_and_tail(key, new_offset)
    entry = _JsonlCacheEntry(
        ino=st.st_ino, size=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns,
        parsed_offset=new_offset, parsed_lines=line_count, prefix_digest=prefix_digest,
        file_digest=file_digest, records=all_recs, trailing_incomplete=trailing,
    )
    with _CACHE_LOCK:
        _JSONL_CACHE[key] = entry
        _JSONL_CACHE.move_to_end(key)
        while len(_JSONL_CACHE) > _CACHE_MAX_ENTRIES:
            _JSONL_CACHE.popitem(last=False)
    return list(all_recs), [], list(trailing)


def _read_jsonl_cached(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Prefix-verified incremental JSONL cache safe across same-size overwrites and concurrent appends.

    Files <= 4 MiB verify full-content blake2b digests so same-size or same-tick overwrites never serve
    stale records. Files > 4 MiB fast-hit on unchanged stat and, only on strict append growth
    (st_size > parsed_offset, same st_ino), verify blake2b([0:parsed_offset]) before parsing delta.
    """
    key = str(path.resolve())
    with _get_path_lock(key):
        try:
            st = os.stat(key)
            if not stat.S_ISREG(st.st_mode):
                raise FileNotFoundError
        except FileNotFoundError:
            with _CACHE_LOCK:
                _JSONL_CACHE.pop(key, None)
            return [], [], []

        with _CACHE_LOCK:
            entry = _JSONL_CACHE.get(key)
            if entry is not None:
                _JSONL_CACHE.move_to_end(key)

        if st.st_size <= _FULL_HASH_THRESHOLD:
            raw = Path(key).read_bytes()
            full_digest = _blake2b_digest(raw)
            if entry is not None and entry.file_digest == full_digest:
                return list(entry.records), [], list(entry.trailing_incomplete)
            if entry is not None and entry.parsed_offset > 0 and len(raw) > entry.parsed_offset and _blake2b_digest(raw[: entry.parsed_offset]) == entry.prefix_digest:
                return _update_cache_from_parse(
                    key, path, st, raw[entry.parsed_offset :], prefix_base=raw[: entry.parsed_offset],
                    file_digest=full_digest, base_entry=entry,
                )
            return _update_cache_from_parse(key, path, st, raw, file_digest=full_digest)

        if entry is not None and (entry.ino, entry.size, entry.mtime_ns, entry.ctime_ns) == (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns):
            return list(entry.records), [], list(entry.trailing_incomplete)
        if entry is not None and entry.ino == st.st_ino and entry.parsed_offset > 0 and st.st_size > entry.parsed_offset:
            prefix_digest, delta = _stream_prefix_and_tail(key, entry.parsed_offset)
            if prefix_digest == entry.prefix_digest:
                return _update_cache_from_parse(key, path, st, delta, file_digest=None, base_entry=entry)
        return _update_cache_from_parse(key, path, st, Path(key).read_bytes(), file_digest=None)


_LOCK_STATE = threading.local()


@contextmanager
def _write_lock(root: Path, parquet_root: Path, lock_path: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True); parquet_root.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve())
    held: dict[str, int] = getattr(_LOCK_STATE, "held", None) or {}
    _LOCK_STATE.held = held
    if depth := held.get(key, 0):
        held[key] = depth + 1
        try: yield
        finally: held[key] = depth
        return
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        with file_lock.locked(fd, file_lock.LOCK_EX):
            held[key] = 1
            try: yield
            finally: held.pop(key, None)
    finally:
        os.close(fd)


def _load_committed_state(identities_path: Path, batches_path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    # Writers register an identity before committing its first batch.
    batches_list, batch_corrupt, _ = _read_jsonl_cached(batches_path)
    identities_list, id_corrupt, _ = _read_jsonl_cached(identities_path)
    if id_corrupt or batch_corrupt:
        raise ValueError(f"Corrupt ledger entries detected: {id_corrupt + batch_corrupt}")
    identities = {str(rec["factor_identity_hash"]): rec for rec in identities_list}
    committed_batches = [rec for rec in batches_list if rec.get("status") == "committed"]
    return identities, committed_batches
