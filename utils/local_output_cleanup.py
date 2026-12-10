"""Standard-library GC for explicitly owned scratch/cache; never infer disposability from names."""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils import file_lock
from utils.local_outputs import (
    KINDS,
    MARKER,
    VERSION,
    _rmtree_ignore_enoent,
    json_compatible,
    output_directory,
    output_lock,
    output_root,
    read_output_marker,
    write_json,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


@contextmanager
def _exclusive_file_lock(path: Path, *, wait_seconds: float | None = None) -> Iterator[None]:
    """Serialize cleanup mutations without following symlinks in state/."""
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError(f"cleanup lock path cannot be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | nofollow, 0o600)
    try:
        if wait_seconds is None:
            with file_lock.locked(fd, file_lock.LOCK_EX):
                yield
            return
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                file_lock.flock(fd, file_lock.LOCK_EX | file_lock.LOCK_NB)
                break
            except BlockingIOError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BlockingIOError(exc.errno, f"audit lock contended: {path}") from exc
                time.sleep(min(0.1, remaining))
        try:
            yield
        finally:
            file_lock.flock(fd, file_lock.LOCK_UN)
    finally:
        os.close(fd)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError(f"cleanup log path cannot be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_compatible(payload), ensure_ascii=False, allow_nan=False) + "\n")


def _size(path: Path) -> tuple[int, int]:
    """Return logical and unshared allocated bytes while skipping symlinks."""
    if path.is_symlink():
        return 0, 0
    resolved_base = path.resolve()
    logical = allocated = 0
    seen: set[tuple[int, int]] = set()
    items = [path] if path.is_file() else path.rglob("*")
    for item in items:
        if item.is_symlink() or not item.is_file():
            continue
        if not item.resolve().is_relative_to(resolved_base):
            continue
        info = item.stat()
        logical += info.st_size
        identity = (info.st_dev, info.st_ino)
        if identity not in seen and info.st_nlink == 1:
            allocated += getattr(info, "st_blocks", 0) * 512
            seen.add(identity)
    return logical, allocated


def _cleanup_cache_files(
    path: Path, task_root: Path, row: dict[str, Any], result: dict[str, Any],
    *, days: float | None, max_bytes: int | None, execute: bool, audit_wait_seconds: float | None = None,
) -> None:
    resolved_path = path.resolve()
    cutoff = time.time() - days * 86400 if days is not None else float("-inf")
    lease_last_used = read_output_marker(path, "cache").get("last_used")
    if not _is_finite_number(lease_last_used):
        raise ValueError("missing or invalid cache use timestamp")
    files: list[dict[str, Any]] = []
    candidates: list[tuple[bool, float, str, int, int]] = []
    for item in sorted(path.rglob("*")):
        if item.is_symlink() or not item.is_file() or item.name == MARKER or item.suffix == ".lock":
            continue
        if not item.resolve().is_relative_to(resolved_path):
            continue
        logical, allocated = _size(item)
        info = item.stat()
        last_used = max(info.st_atime, info.st_mtime)
        # shortcut: purpose-level age on noatime; per-file hit receipts if cold retention matters.
        keep_by_age = days != 0 and max(last_used, lease_last_used) > cutoff
        candidates.append((keep_by_age, last_used, str(item), logical, allocated))
    remaining = sum(item[3] for item in candidates)
    for keep_by_age, _, name, logical, allocated in sorted(candidates):
        if not keep_by_age or (max_bytes is not None and remaining > max_bytes):
            files.append({"path": name, "bytes": logical, "unshared_allocated_bytes": allocated, "removed": False})
            remaining -= logical
    row.update(
        reason="expired_or_over_budget_cache_files" if files else "within_retention",
        remaining_bytes=remaining, max_bytes=max_bytes, selected=bool(files), files=files,
        bytes=sum(item["bytes"] for item in files),
        unshared_allocated_bytes=sum(item["unshared_allocated_bytes"] for item in files),
    )
    result["selected_count"] += len(files)
    result["selected_bytes"] += row["bytes"]
    if not execute or not files:
        return
    try:
        with _exclusive_file_lock(task_root / "state" / "cleanup.lock", wait_seconds=audit_wait_seconds):
            entry = {
                "action": "cleanup_cache_files", "timestamp": _utc_now(), "path": str(path),
                "file_days": days, "max_bytes": max_bytes,
                "files": [item["path"] for item in files], "bytes": row["bytes"],
            }
            log_path = task_root / "state" / "cleanup_log.jsonl"
            _append_jsonl(log_path, {**entry, "status": "started"})
            for file in files:
                try:
                    target = Path(file["path"])
                    if target.is_symlink() or not target.resolve().is_relative_to(resolved_path):
                        raise ValueError(f"refusing to unlink path outside cache root: {target}")
                    target.unlink()
                    file["removed"] = True
                    result["removed_count"] += 1
                    result["removed_bytes"] += file["bytes"]
                except (OSError, ValueError) as exc:
                    result["errors"].append({"path": file["path"], "error": str(exc)})
            row["removed"] = all(item["removed"] for item in files)
            _append_jsonl(log_path, {**entry, "status": "completed" if row["removed"] else "failed"})
    except (OSError, ValueError) as exc:
        row["reason"] = "audit_lock_contended" if isinstance(exc, BlockingIOError) else "execution_error"
        row["removed"] = False
        result["errors"].append({"path": str(path), "error": str(exc)})


def cleanup_local_outputs(
    task_root: str | Path, *, scope: str = "local", execute: bool = False,
    completed_hours: float = 24, failed_days: float = 7, cache_days: float = 30,
    cache_purpose: str | None = None, cache_file_days: float | None = None,
    cache_max_bytes: int | None = None, wait_seconds: float = 0, audit_wait_seconds: float | None = None,
) -> dict[str, Any]:
    """Preview or execute GC for owned tmp/cache outputs under ``task_root``."""
    if scope not in {*KINDS, "local"}:
        raise ValueError("unsupported local cleanup scope")
    if (cache_purpose is not None or cache_file_days is not None or cache_max_bytes is not None) and scope != "cache":
        raise ValueError("cache selection requires --scope cache")
    if (cache_file_days is not None or cache_max_bytes is not None) and not cache_purpose:
        raise ValueError("cache file retention requires --cache-purpose")
    if cache_max_bytes is not None and (type(cache_max_bytes) is not int or cache_max_bytes < 0):
        raise ValueError("cache byte limit must be a nonnegative integer")
    resolved_root = output_root(task_root)
    if resolved_root.exists() and not resolved_root.is_dir():
        raise ValueError(f"output root is not a directory: {resolved_root}")
    if cache_purpose is not None:
        if not cache_purpose:
            raise ValueError("--cache-purpose cannot be empty")
        output_directory(resolved_root, "cache", cache_purpose, create=False)
    for age in (
        completed_hours, failed_days, cache_days, wait_seconds,
        *([] if cache_file_days is None else [cache_file_days]),
        *([] if audit_wait_seconds is None else [audit_wait_seconds]),
    ):
        if not _is_finite_number(age) or age < 0:
            raise ValueError("retention ages must be finite and nonnegative")

    result: dict[str, Any] = {
        "scope": scope, "dry_run": not execute, "selected_count": 0, "removed_count": 0,
        "selected_bytes": 0, "removed_bytes": 0, "errors": [], "entries": [],
    }
    for kind in KINDS if scope == "local" else [scope]:
        root = output_directory(resolved_root, KINDS[kind], create=False)
        if not root.exists():
            continue
        # Preview never creates locks or changes ownership markers.
        with output_lock(root, exclusive=True, create=False, wait_seconds=wait_seconds) as fd:
            if fd is None:
                result["entries"].append({"path": str(root), "reason": "active_or_unmanaged_root", "selected": False})
                continue
            for path in ([root / cache_purpose] if cache_purpose else sorted(root.iterdir())):
                if path.name in {".gc.lock", ".metadata.lock"}:
                    continue
                row: dict[str, Any] = {"path": str(path), "selected": False, "removed": False}
                result["entries"].append(row)
                if path.is_symlink() or not path.is_dir():
                    row["reason"] = "unmanaged_or_symlink"
                    continue
                entry_lease = ExitStack()
                try:
                    marker = read_output_marker(path, kind)
                    if marker["schema_version"] == VERSION and not (marker.get("cleanup") and not (path / ".gc.lock").exists()):
                        entry_fd = entry_lease.enter_context(output_lock(path, exclusive=True, create=False, wait_seconds=wait_seconds))
                        if entry_fd is None:
                            row["reason"] = "active_or_missing_entry_lease"
                            continue
                    if cache_file_days is not None or cache_max_bytes is not None:
                        if marker.get("cleanup"):
                            row["reason"] = "incomplete_directory_cleanup"
                            continue
                        _cleanup_cache_files(
                            path, resolved_root, row, result, days=cache_file_days,
                            max_bytes=cache_max_bytes, execute=execute, audit_wait_seconds=audit_wait_seconds,
                        )
                        continue
                    if kind == "temporary" and marker["state"] == "running":
                        row["reason"] = "incomplete_operation"
                        continue
                    timestamp = marker.get("last_used" if kind == "cache" else "finished_at")
                    if not _is_finite_number(timestamp):
                        raise ValueError("missing or invalid completion/use timestamp")
                    days = cache_days if kind == "cache" else failed_days if marker["state"] == "failed" else completed_hours / 24
                    if not marker.get("cleanup") and time.time() - timestamp < days * 86400:
                        row["reason"] = "within_retention"
                        continue
                    logical, allocated = _size(path)
                    row.update(selected=True, reason="expired_managed_output", bytes=logical, unshared_allocated_bytes=allocated)
                    result["selected_count"] += 1
                    result["selected_bytes"] += logical
                    if execute:
                        try:
                            # Writers share the same category lease; freeze intent before removal.
                            with _exclusive_file_lock(resolved_root / "state" / "cleanup.lock", wait_seconds=audit_wait_seconds):
                                if not marker.get("cleanup"):
                                    marker["cleanup"] = {"id": uuid.uuid4().hex, "bytes_before": logical}
                                    write_json(path / MARKER, marker)
                                entry = {
                                    "action": "cleanup_local_output", "timestamp": _utc_now(),
                                    "path": str(path), "kind": kind, "ownership": marker, "bytes": logical,
                                }
                                log_path = resolved_root / "state" / "cleanup_log.jsonl"
                                _append_jsonl(log_path, {**entry, "status": "started"})
                                try:
                                    # Retain ownership until payload removal finishes, so a partial
                                    # failure remains identifiable and cannot be reused as a cache.
                                    for child in path.iterdir():
                                        if child.name not in {MARKER, ".gc.lock", ".metadata.lock"}:
                                            if child.is_symlink() or not child.is_dir():
                                                child.unlink()
                                            else:
                                                _rmtree_ignore_enoent(child)
                                    # Close entry lease before unlinking .gc.lock (Windows forbids deleting
                                    # open files) while the root exclusive lock keeps all new producers out.
                                    entry_lease.close()
                                    (path / ".metadata.lock").unlink(missing_ok=True)
                                    (path / ".gc.lock").unlink(missing_ok=True)
                                    (path / MARKER).unlink()
                                    try:
                                        path.rmdir()
                                    except OSError:
                                        if path.is_dir() and not path.is_symlink() and not (path / MARKER).exists():
                                            try:
                                                write_json(path / MARKER, marker)
                                            except OSError:
                                                pass
                                        raise
                                except OSError as exc:
                                    try:
                                        _append_jsonl(log_path, {**entry, "status": "failed", "error": str(exc)})
                                    except (OSError, ValueError):
                                        pass
                                    raise
                                _append_jsonl(log_path, {**entry, "status": "completed"})
                            row["removed"] = True
                            result["removed_count"] += 1
                            result["removed_bytes"] += logical
                        except (OSError, ValueError) as exc:
                            row["reason"] = "audit_lock_contended" if isinstance(exc, BlockingIOError) else "execution_error"
                            result["errors"].append({"path": str(path), "error": str(exc)})
                except (ValueError, json.JSONDecodeError) as exc:
                    row["reason"] = str(exc)
                except OSError as exc:
                    row["reason"] = "io_error"
                    result["errors"].append({"path": str(path), "error": str(exc)})
                finally:
                    entry_lease.close()
    return result
