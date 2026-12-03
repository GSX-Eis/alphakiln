"""Finite-state machine and atomic single-file JSON ledger for remote jobs."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from tools.remote.contracts import LedgerTransitionError, RemoteJobStatus, SCHEMA_VERSION
from tools.remote.manifest import atomic_write_json


class RemoteJobState(str, Enum):
    """Allowed lifecycle states for a remote execution job."""

    PACKED = "packed"
    SUBMITTED = "submitted"
    RUNNING = "running"
    COLLECTED = "collected"
    IMPORTED = "imported"
    FAILED = "failed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


ALLOWED_STATE_TRANSITIONS: dict[RemoteJobState, frozenset[RemoteJobState]] = {
    RemoteJobState.PACKED: frozenset({RemoteJobState.SUBMITTED, RemoteJobState.FAILED, RemoteJobState.CANCELLED}),
    RemoteJobState.SUBMITTED: frozenset({RemoteJobState.RUNNING, RemoteJobState.COLLECTED, RemoteJobState.FAILED, RemoteJobState.EXPIRED, RemoteJobState.CANCELLED}),
    RemoteJobState.RUNNING: frozenset({RemoteJobState.COLLECTED, RemoteJobState.FAILED, RemoteJobState.EXPIRED, RemoteJobState.CANCELLED}),
    RemoteJobState.COLLECTED: frozenset({RemoteJobState.IMPORTED, RemoteJobState.FAILED, RemoteJobState.CANCELLED}),
    RemoteJobState.IMPORTED: frozenset(),
    RemoteJobState.FAILED: frozenset(),
    RemoteJobState.EXPIRED: frozenset({RemoteJobState.SUBMITTED, RemoteJobState.FAILED, RemoteJobState.CANCELLED}),
    RemoteJobState.CANCELLED: frozenset(),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_state(value: RemoteJobState | str) -> RemoteJobState:
    if isinstance(value, RemoteJobState):
        return value
    try:
        return RemoteJobState(value)
    except ValueError as exc:
        raise LedgerTransitionError(f"Unknown RemoteJobState: {value!r}") from exc


@dataclass(frozen=True)
class LedgerEntry:
    """Persisted record for one remote job in RemoteJobLedger."""

    job_id: str
    state: RemoteJobState
    executor: str
    created_at: str
    updated_at: str
    command: str = ""
    source_hash: str = ""
    snapshot_id: str | None = None
    worker_id: str | None = None
    lease_expires_at: str | None = None
    error: str | None = None
    bundle_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    history: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["state"] = self.state.value
        d["history"] = list(self.history)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerEntry:
        return cls(
            job_id=str(data["job_id"]), state=_coerce_state(data["state"]), executor=str(data["executor"]),
            created_at=str(data["created_at"]), updated_at=str(data["updated_at"]),
            command=str(data.get("command", "")), source_hash=str(data.get("source_hash", "")),
            snapshot_id=data.get("snapshot_id"), worker_id=data.get("worker_id"),
            lease_expires_at=data.get("lease_expires_at"), error=data.get("error"), bundle_id=data.get("bundle_id"),
            metadata=dict(data.get("metadata", {})), history=tuple(data.get("history", ())),
        )

    def to_status(self) -> RemoteJobStatus:
        return RemoteJobStatus(
            job_id=self.job_id, state=self.state.value, executor=self.executor, updated_at=self.updated_at,
            worker_id=self.worker_id, lease_expires_at=self.lease_expires_at, error=self.error,
            bundle_id=self.bundle_id, metadata=dict(self.metadata), schema_version=SCHEMA_VERSION,
        )


class RemoteJobLedger:
    """Single-file atomic JSON ledger enforcing RemoteJobState transitions."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if fcntl is None:
            yield
            return
        with self.path.with_suffix(f"{self.path.suffix}.lock").open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _load_unlocked(self) -> dict[str, LedgerEntry]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LedgerTransitionError(f"Failed to read ledger {self.path}: {exc}") from exc
        jobs = raw.get("jobs")
        if not isinstance(jobs, dict):
            raise LedgerTransitionError(f"Invalid ledger format in {self.path}: missing 'jobs' object")
        return {job_id: LedgerEntry.from_dict(payload) for job_id, payload in jobs.items()}

    def _save_unlocked(self, jobs: dict[str, LedgerEntry]) -> None:
        atomic_write_json(self.path, {"schema_version": SCHEMA_VERSION, "jobs": {k: jobs[k].to_dict() for k in sorted(jobs)}})

    def register(
        self, job_id: str, *, executor: str, command: str = "", source_hash: str = "",
        snapshot_id: str | None = None, worker_id: str | None = None, lease_expires_at: str | None = None,
        metadata: dict[str, Any] | None = None, initial_state: RemoteJobState | str = RemoteJobState.PACKED,
    ) -> LedgerEntry:
        """Register a new job in the ledger and persist atomically."""
        if not isinstance(job_id, str) or not job_id.strip():
            raise LedgerTransitionError("job_id must be a non-empty string")
        state = _coerce_state(initial_state)
        now = _utc_now_iso()
        with self._locked():
            jobs = self._load_unlocked()
            if job_id in jobs:
                raise LedgerTransitionError(f"Job already registered in ledger: {job_id!r}")
            entry = LedgerEntry(
                job_id=job_id, state=state, executor=executor, created_at=now, updated_at=now,
                command=command, source_hash=source_hash, snapshot_id=snapshot_id, worker_id=worker_id,
                lease_expires_at=lease_expires_at, metadata=dict(metadata or {}),
                history=({"from": None, "to": state.value, "at": now},),
            )
            jobs[job_id] = entry
            self._save_unlocked(jobs)
            return entry

    def transition(
        self, job_id: str, new_state: RemoteJobState | str, *, worker_id: str | None = None,
        lease_expires_at: str | None = None, error: str | None = None, bundle_id: str | None = None,
        metadata_updates: dict[str, Any] | None = None,
    ) -> LedgerEntry:
        """Validate and apply a legal RemoteJobState transition, leaving disk untouched on failure."""
        target = _coerce_state(new_state)
        with self._locked():
            jobs = self._load_unlocked()
            current = jobs.get(job_id)
            if current is None:
                raise LedgerTransitionError(f"Unknown job_id in ledger: {job_id!r}")
            if target not in ALLOWED_STATE_TRANSITIONS[current.state]:
                raise LedgerTransitionError(f"Illegal state transition for {job_id!r}: {current.state.value} -> {target.value}")
            now = _utc_now_iso()
            merged_meta = dict(current.metadata)
            if metadata_updates:
                merged_meta.update(metadata_updates)
            requeued = current.state is RemoteJobState.EXPIRED and target is RemoteJobState.SUBMITTED
            next_worker = worker_id if (requeued or worker_id is not None) else current.worker_id
            next_lease = lease_expires_at if (requeued or lease_expires_at is not None) else current.lease_expires_at
            next_error = error if (requeued or error is not None) else current.error
            hist_event: dict[str, Any] = {"from": current.state.value, "to": target.value, "at": now}
            if requeued:
                hist_event["cleared_attempt"] = {
                    "worker_id": current.worker_id, "lease_expires_at": current.lease_expires_at, "error": current.error,
                }
            updated = LedgerEntry(
                job_id=current.job_id, state=target, executor=current.executor, created_at=current.created_at,
                updated_at=now, command=current.command, source_hash=current.source_hash, snapshot_id=current.snapshot_id,
                worker_id=next_worker, lease_expires_at=next_lease, error=next_error,
                bundle_id=bundle_id if bundle_id is not None else current.bundle_id,
                metadata=merged_meta, history=(*current.history, hist_event),
            )
            jobs[job_id] = updated
            self._save_unlocked(jobs)
            return updated

    def get(self, job_id: str) -> LedgerEntry | None:
        """Return the LedgerEntry for job_id, or None if not registered."""
        if not self.path.exists():
            return None
        with self._locked():
            return self._load_unlocked().get(job_id)

    def list_jobs(self, *, state: RemoteJobState | str | None = None, executor: str | None = None) -> list[LedgerEntry]:
        """List ledger entries optionally filtered by state and/or executor."""
        target_state = _coerce_state(state) if state is not None else None
        if not self.path.exists():
            return []
        with self._locked():
            entries = list(self._load_unlocked().values())
        if target_state is not None:
            entries = [e for e in entries if e.state == target_state]
        if executor is not None:
            entries = [e for e in entries if e.executor == executor]
        return sorted(entries, key=lambda e: (e.created_at, e.job_id))
