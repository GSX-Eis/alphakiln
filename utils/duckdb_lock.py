"""DuckDB file-lock waiting and cross-process serialization primitives."""

from __future__ import annotations

import logging, math, re, subprocess, threading, time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TypeVar, Union

from utils import file_lock
from utils.data_store import _open_duckdb, _reject_sqlite_file, check_side_channel_db_guard

logger = logging.getLogger(__name__)
DUCKDB_LOCK_WAIT_INTERVAL_SEC = 30
DEFAULT_READ_LOCK_TIMEOUT_SEC = 300.0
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


@dataclass(frozen=True)
class DuckDBWriteSession:
    conn: Any
    retry_count: int
    wait_seconds: float
    lock_path: Path
    last_error: str = ""
    _discard_callback: Optional[Callable[[], None]] = field(default=None, repr=False, compare=False)

    def discard_new_store(self) -> None:
        """Mark an unpopulated store created by this session for pre-unlock removal."""
        if self._discard_callback is not None:
            self._discard_callback()


@contextmanager
def acquire_exclusive_write_conn(
    duckdb_path: Union[str, Path],
    retry_interval_sec: float = 1,
    *,
    pre_open_check: Optional[Callable[[Path], None]] = None,
    mount_root: Optional[Union[str, Path]] = None,
    expected_mount_id: Optional[tuple[int, int]] = None,
    protected: Sequence[Path] = (),
) -> Iterator[DuckDBWriteSession]:
    """Acquire an inter-process write lock and an exclusive DuckDB write connection."""
    db_path = Path(duckdb_path).expanduser().resolve()
    _reject_sqlite_file(db_path)
    if mount_root is not None:
        from utils.protected_paths import ensure_anchored_dir, verify_mount_root

        ensure_anchored_dir(
            db_path.parent, protected=protected, label="results_db_parent",
            mount_root=mount_root, expected_mount_id=expected_mount_id, for_parent=True,
        )
        verify_mount_root(mount_root, expected_id=expected_mount_id, label="results_db")
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{db_path}.write.lock")
    started = time.monotonic()
    retry_count = 0
    conn = None
    budget = current_wait_budget()
    budget_timeout = budget[0] if budget is not None else None
    wait_interval = min(retry_interval_sec, budget[1]) if budget is not None else retry_interval_sec
    budget_run_id = budget[2] if budget is not None else ""
    deadline = None if budget_timeout is None else started + budget_timeout

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        flock_acquired = False
        while True:
            try:
                file_lock.flock(lock_file.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
                flock_acquired = True
                break
            except BlockingIOError as exc:
                retry_count += 1
                if deadline is None:
                    time.sleep(wait_interval)
                else:
                    now = time.monotonic()
                    remaining = deadline - now
                    if remaining <= 0:
                        raise DuckDBLockTimeout(
                            db_path=db_path, access_mode="write", stage="write-lock", run_id=budget_run_id,
                            max_wait_seconds=budget_timeout, stats=DuckDBWaitStats(retry_count, round(now - started, 3), ""),
                        ) from exc
                    time.sleep(min(wait_interval, remaining))

        created_db = False
        discard_new_store = False
        yielded = False

        def mark_discard_new_store() -> None:
            nonlocal discard_new_store
            discard_new_store = True

        try:
            _reject_sqlite_file(db_path)
            if mount_root is not None:
                verify_mount_root(mount_root, expected_id=expected_mount_id, label="results_db")
            if pre_open_check is not None:
                pre_open_check(db_path)
            created_db = not db_path.exists()
            remaining_timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            def _attempt_open_write_conn() -> Any:
                if mount_root is not None:
                    verify_mount_root(mount_root, expected_id=expected_mount_id, label="results_db")
                return _open_duckdb(str(db_path), read_only=False)

            conn, connect_stats = _retry_on_duckdb_lock(
                db_path, access_mode="write", stage="write-connect", run_id=budget_run_id,
                timeout_sec=remaining_timeout, interval_sec=wait_interval,
                attempt_fn=_attempt_open_write_conn,
            )
            retry_count += connect_stats.attempts
            conn.execute("SET memory_limit='3GB'")
            conn.execute("SET threads=2")
            yielded = True
            yield DuckDBWriteSession(
                conn=conn,
                retry_count=retry_count,
                wait_seconds=round(time.monotonic() - started, 3),
                lock_path=lock_path,
                last_error=connect_stats.last_holder,
                _discard_callback=mark_discard_new_store,
            )
        finally:
            try:
                if conn is not None:
                    conn.close()
                if created_db and (discard_new_store or not yielded):
                    db_path.unlink(missing_ok=True)
                    Path(f"{db_path}.wal").unlink(missing_ok=True)
            finally:
                if flock_acquired:
                    file_lock.flock(lock_file.fileno(), file_lock.LOCK_UN)
