"""DuckDB file-lock waiting and cross-process serialization primitives."""

from __future__ import annotations

import logging, math, re, subprocess, threading, time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from utils import file_lock
from utils.data_store import _open_duckdb, check_side_channel_db_guard

logger = logging.getLogger(__name__)
DUCKDB_LOCK_WAIT_INTERVAL_SEC = 30
_POSTPROCESS_LOCKS_GUARD = threading.Lock()
_POSTPROCESS_LOCKS: dict[Path, threading.Lock] = {}
_WAIT_CONFIG: ContextVar[tuple[float, float, str] | None] = ContextVar("duckdb_wait_config", default=None)
_T = TypeVar("_T")


def _validate_duration(seconds: float | None, *, name: str, allow_none: bool, allow_zero: bool) -> None:
    if seconds is None:
        if not allow_none:
            raise ValueError(f"{name} must be a finite positive number")
        return
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or (seconds < 0 if allow_zero else seconds <= 0):
        raise ValueError(f"{name} must be a finite {'non-negative' if allow_zero else 'positive'} number" + (" or None" if allow_none else ""))


def current_wait_budget() -> tuple[float, float, str] | None:
    """Return the active scoped ``(timeout_sec, interval_sec, run_id)`` budget, if any."""
    return _WAIT_CONFIG.get()


def _resolve_wait_budget(timeout_sec: float | None, interval_sec: float | None, run_id: str) -> tuple[float | None, float, str]:
    _validate_duration(timeout_sec, name="timeout_sec", allow_none=True, allow_zero=True)
    if interval_sec is not None:
        _validate_duration(interval_sec, name="interval_sec", allow_none=False, allow_zero=False)
    if (scoped := _WAIT_CONFIG.get()) is not None:
        timeout_sec = scoped[0] if timeout_sec is None else timeout_sec
        interval_sec = scoped[1] if interval_sec is None else interval_sec
        run_id = run_id or scoped[2]
    return timeout_sec, DUCKDB_LOCK_WAIT_INTERVAL_SEC if interval_sec is None else interval_sec, run_id


@dataclass(frozen=True)
class DuckDBWaitBudget:
    """Lightweight wait-budget configuration for DuckDB lock contention."""
    timeout_sec: float | None = None
    interval_sec: float = DUCKDB_LOCK_WAIT_INTERVAL_SEC

    def __post_init__(self) -> None:
        _validate_duration(self.timeout_sec, name="timeout_sec", allow_none=True, allow_zero=True)
        _validate_duration(self.interval_sec, name="interval_sec", allow_none=False, allow_zero=False)


@dataclass(frozen=True)
class DuckDBWaitStats:
    """Summary metrics from waiting on a DuckDB file lock."""
    attempts: int = 0
    elapsed_sec: float = 0.0
    last_holder: str = ""

    def to_metrics(self) -> dict[str, Any]:
        return {"db_wait_attempts": self.attempts, "db_wait_elapsed_sec": self.elapsed_sec, "db_wait_last_holder": self.last_holder}


class DuckDBLockTimeout(TimeoutError):
    """Raised when a DuckDB lock wait exceeds its configured timeout budget."""
    code = "duckdb_lock_timeout"

    def __init__(self, *, db_path: Path, access_mode: str, stage: str, run_id: str, max_wait_seconds: float, stats: DuckDBWaitStats) -> None:
        self.db_path, self.access_mode, self.stage, self.run_id = db_path, access_mode, stage, run_id
        self.max_wait_seconds, self.stats = max_wait_seconds, stats
        super().__init__(
            f"DuckDB {access_mode} lock wait expired after {stats.elapsed_sec:g}s (budget {max_wait_seconds:g}s, "
            f"{stats.attempts} conflicts, holder {stats.last_holder or 'unknown'}): {db_path} (stage={stage}, run_id={run_id})"
        )


@contextmanager
def duckdb_wait_budget(
    timeout_sec: float | DuckDBWaitBudget | None = None, *, interval_sec: float = DUCKDB_LOCK_WAIT_INTERVAL_SEC, run_id: str = "",
) -> Iterator[None]:
    """Scope an opt-in DuckDB lock wait budget across nested read/write helpers."""
    if isinstance(timeout_sec, DuckDBWaitBudget):
        effective_timeout, effective_interval = timeout_sec.timeout_sec, timeout_sec.interval_sec
    else:
        _validate_duration(timeout_sec, name="timeout_sec", allow_none=True, allow_zero=True)
        _validate_duration(interval_sec, name="interval_sec", allow_none=False, allow_zero=False)
        effective_timeout, effective_interval = timeout_sec, interval_sec
    if effective_timeout is None:
        yield
        return
    token = _WAIT_CONFIG.set((effective_timeout, effective_interval, run_id))
    try:
        yield
    finally:
        _WAIT_CONFIG.reset(token)


@contextmanager
def duckdb_postprocess_lock(db_path: Path | None) -> Iterator[None]:
    """Serialize post-analysis DuckDB access across threads and processes."""
    if db_path is None or db_path.suffix != ".duckdb":
        yield
        return
    resolved = db_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with _POSTPROCESS_LOCKS_GUARD:
        thread_lock = _POSTPROCESS_LOCKS.setdefault(resolved, threading.Lock())
    with thread_lock, Path(f"{resolved}.write.lock").open("a+", encoding="utf-8") as lock_file, file_lock.locked(lock_file, file_lock.LOCK_EX):
        yield


def _probe_duckdb_connection(db_path: Path, access_mode: str) -> None:
    if access_mode not in {"read", "write"}:
        raise ValueError(f"Unsupported DuckDB access mode: {access_mode}")
    conn = _open_duckdb(str(db_path), read_only=(access_mode == "read"))
    conn.close()


def _is_duckdb_lock_conflict(exc: Exception) -> bool:
    return "Could not set lock on file" in str(exc) or "Conflicting lock is held" in str(exc)


def _holder_from_lock_error(message: str) -> str:
    match = re.search(r"held in ([^\r\n]+?) \(PID (\d+)\) by user (\S+?)(?=\.(?:\s|$)|\s|$)", message)
    return f"pid={match.group(2)} process={match.group(1)} user={match.group(3)}" if match else ""


def _holder_from_lsof(db_path: Path) -> str:
    try:
        proc = subprocess.run(["lsof", "-F", "pcu", str(db_path)], capture_output=True, text=True, timeout=5)
    except Exception:
        return ""
    if proc.returncode != 0 or not proc.stdout.strip():
        return ""
    fields: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if line:
            fields[line[0]] = line[1:].strip()
            if line[0] == "u" and fields.get("p"):
                return " ".join(p for p in (f"pid={fields['p']}", f"process={fields['c']}" if fields.get("c") else "", f"user={fields['u']}" if fields.get("u") else "") if p)
    return ""


def _describe_duckdb_lock_holder(db_path: Path, message: str = "") -> str:
    return _holder_from_lock_error(message) or _holder_from_lsof(db_path)


def _retry_on_duckdb_lock(
    path: Path, *, access_mode: str, stage: str, run_id: str, timeout_sec: float | None,
    interval_sec: float | None, attempt_fn: Callable[[], _T],
) -> tuple[_T, DuckDBWaitStats]:
    timeout_sec, effective_interval, run_id = _resolve_wait_budget(timeout_sec, interval_sec, run_id)
    attempts, last_holder, started = 0, "", time.monotonic()
    deadline = None if timeout_sec is None else started + timeout_sec
    while True:
        try:
            value = attempt_fn()
        except Exception as exc:
            if not _is_duckdb_lock_conflict(exc):
                raise
            attempts += 1
            wait_interval = effective_interval
            if deadline is None:
                last_holder = _describe_duckdb_lock_holder(path, str(exc)) or last_holder
            else:
                # Avoid an external lsof call that could exceed a short explicit budget.
                last_holder = _holder_from_lock_error(str(exc)) or last_holder
                now = time.monotonic()
                elapsed, remaining = now - started, deadline - now
                if remaining <= 0:
                    raise DuckDBLockTimeout(
                        db_path=path, access_mode=access_mode, stage=stage, run_id=run_id,
                        max_wait_seconds=timeout_sec, stats=DuckDBWaitStats(attempts, round(elapsed, 3), last_holder),
                    ) from exc
                wait_interval = min(wait_interval, remaining)
            logger.warning("duckdb still locked; waiting: stage=%s run_id=%s access=%s db_path=%s holder=%s retry_in=%ss",
                           stage, run_id, access_mode, path, last_holder or "unknown", wait_interval)
            time.sleep(wait_interval)
            continue
        elapsed_sec = round(time.monotonic() - started, 3)
        if attempts:
            logger.info("duckdb lock released: stage=%s run_id=%s access=%s db_path=%s attempts=%d waited=%.1fs last_holder=%s",
                        stage, run_id, access_mode, path, attempts, elapsed_sec, last_holder or "unknown")
        return value, DuckDBWaitStats(attempts=attempts, elapsed_sec=elapsed_sec, last_holder=last_holder)


def wait_for_duckdb_lock_release(
    db_path: Path | str, *, access_mode: str, stage: str = "wait", run_id: str = "",
    timeout_sec: float | None = None, interval_sec: float | None = None,
) -> DuckDBWaitStats:
    """Retry DuckDB lock conflicts until release or optional monotonic deadline."""
    path = Path(db_path)
    logger.info("duckdb lock check starting: stage=%s run_id=%s access=%s db_path=%s", stage, run_id, access_mode, path)
    _, stats = _retry_on_duckdb_lock(
        path, access_mode=access_mode, stage=stage, run_id=run_id, timeout_sec=timeout_sec, interval_sec=interval_sec,
        attempt_fn=lambda: _probe_duckdb_connection(path, access_mode),
    )
    return stats


def connect_read_only_when_unlocked(
    db_path: str | Path, *, timeout_sec: float | None = None, interval_sec: float | None = None,
    stage: str = "catalog-bindings", run_id: str = "",
):
    """Open a read-only connection under one end-to-end lock-wait deadline."""
    check_side_channel_db_guard()
    path = Path(db_path)
    conn, _ = _retry_on_duckdb_lock(
        path, access_mode="read", stage=stage, run_id=run_id, timeout_sec=timeout_sec, interval_sec=interval_sec,
        attempt_fn=lambda: _open_duckdb(str(path), read_only=True),
    )
    return conn


def wait_for_writable_db(
    db_path: Path | str, *, timeout_sec: float | None = None, interval_sec: float | None = None,
    stage: str = "data-import", run_id: str = "",
) -> DuckDBWaitStats:
    """Block until ``db_path`` accepts a write connection or the timeout expires."""
    if interval_sec is not None:
        _validate_duration(interval_sec, name="interval_sec", allow_none=False, allow_zero=False)
    return wait_for_duckdb_lock_release(Path(db_path), access_mode="write", stage=stage, run_id=run_id, timeout_sec=timeout_sec, interval_sec=interval_sec)