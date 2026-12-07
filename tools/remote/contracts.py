"""Frozen data contracts and protocol interfaces for remote Colab execution."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence, TypeVar, runtime_checkable

SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({SCHEMA_VERSION})
VALID_EXECUTORS: frozenset[str] = frozenset({"local", "colab"})
VALID_SNAPSHOT_MODES: frozenset[str] = frozenset({"general", "private_bindings"})
VALID_JOB_STATES: frozenset[str] = frozenset({
    "packed", "submitted", "running", "collected", "imported", "failed", "expired", "cancelled",
})
DATE_WINDOW_KEYS: tuple[str, str, str] = ("start", "feature_end", "label_end")
_T = TypeVar("_T")


class RemoteExecutionError(ValueError):
    """Base error for remote execution contract, security, and ledger violations."""

class RemoteDisabledError(RemoteExecutionError):
    """Raised when remote execution is disabled by environment or configuration."""

    code: str = "remote_execution_disabled"

class ContractValidationError(RemoteExecutionError):
    """Raised when a contract payload fails schema, type, or integrity checks."""

class SecurityAuditError(RemoteExecutionError):
    """Raised when a path or tree violates the remote source/snapshot allowlist."""

class PathMappingError(RemoteExecutionError):
    """Raised when path normalization or placeholder mapping fails safety checks."""

class LedgerTransitionError(RemoteExecutionError):
    """Raised when a remote job ledger operation or state transition is invalid."""

class BundleVerificationError(RemoteExecutionError):
    """Raised when a remote result bundle fails integrity or boundary checks."""


def validate_relative_path(relpath: str, *, error_cls: type[ValueError] = PathMappingError) -> str:
    """Validate and normalize a relative POSIX path, rejecting traversal or NUL bytes."""
    if not isinstance(relpath, str) or not relpath or not relpath.strip():
        raise error_cls("Relative path must be a non-empty string")
    if "\x00" in relpath:
        raise error_cls("Path contains NUL byte")
    if "\\" in relpath or relpath.startswith("/") or (len(relpath) >= 2 and relpath[1] == ":"):
        raise error_cls(f"Path must be relative POSIX without drive or leading slash: {relpath!r}")
    parts = relpath.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise error_cls(f"Path contains empty or traversal segments: {relpath!r}")
    return "/".join(parts)


def _req_map(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{name} must be a mapping, got {type(value).__name__}")
    return value

def _req_keys(data: Mapping[str, Any], keys: Sequence[str], model: str) -> Mapping[str, Any]:
    if missing := [k for k in keys if k not in data]:
        raise ContractValidationError(f"{model} missing required fields: {', '.join(missing)}")
    return data

def _req_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{field_name} must be a non-empty string")
    return value

def _opt_str(value: Any, field_name: str) -> str | None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ContractValidationError(f"{field_name} must be None or a non-empty string")
    return value

def _req_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{field_name} must be a bool, got {type(value).__name__}")
    return value


def _req_str_seq(value: Any, field_name: str, *, non_empty_items: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ContractValidationError(f"{field_name} must be a list or tuple, got {type(value).__name__}")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or (non_empty_items and not item.strip()):
            raise ContractValidationError(f"{field_name}[{idx}] must be a {'non-empty ' if non_empty_items else ''}str")
        out.append(item)
    return tuple(out)


def _norm_json_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError(f"{path} contains non-finite float")
        return value
    if isinstance(value, (list, tuple)):
        return [_norm_json_value(v, f"{path}[]") for v in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ContractValidationError(f"{path} keys must be str, got {type(k).__name__}")
            out[k] = _norm_json_value(v, f"{path}.{k}")
        return out
    raise ContractValidationError(f"{path} contains non-JSON type: {type(value).__name__}")


def _norm_json_map(value: Any, name: str) -> dict[str, Any]:
    return _norm_json_value(_req_map(value, name), name)


def _val_enum(value: Any, allowed: frozenset[str], field_name: str) -> str:
    s = _req_str(value, field_name)
    if s not in allowed:
        raise ContractValidationError(f"Invalid {field_name}: {s!r}")
    return s


def _val_window(window: Any) -> dict[str, str]:
    m = _req_keys(_req_map(window, "date_window"), DATE_WINDOW_KEYS, "date_window")
    if extra := sorted(set(m) - set(DATE_WINDOW_KEYS)):
        raise ContractValidationError(f"date_window contains unknown fields: {', '.join(extra)}")
    out: dict[str, str] = {}
    parsed: dict[str, date] = {}
    for key in DATE_WINDOW_KEYS:
        val = _req_str(m[key], f"date_window.{key}")
        try:
            parsed[key] = date.fromisoformat(val)
        except ValueError as exc:
            raise ContractValidationError(f"date_window.{key} must be ISO YYYY-MM-DD: {val!r}") from exc
        out[key] = val
    if not (parsed["start"] <= parsed["feature_end"] <= parsed["label_end"]):
        raise ContractValidationError(f"date_window ordering invalid: {out!r}")
    return out


def _coerce_entries(raw: Any, field_name: str) -> tuple[SnapshotFileEntry, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ContractValidationError(f"{field_name} must be a list or tuple")
    return tuple(x if isinstance(x, SnapshotFileEntry) else SnapshotFileEntry.from_dict(x) for x in raw)


def _coerce_opt_model(value: Any, cls: type[_T], field_name: str) -> _T | None:
    if value is None or isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls.from_dict(value)  # type: ignore[attr-defined]
    raise ContractValidationError(f"{field_name} must be {cls.__name__}, mapping, or None")


def _normalize_json(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_normalize_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize_json(v) for k, v in value.items()}
    return value


class _ContractModel:
    """Shared strict JSON serialization helper for frozen contract dataclasses."""

    _REQ: tuple[str, ...] = ()
    _OPT: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _normalize_json(asdict(self))

    @classmethod
    def from_dict(cls: type[_T], data: Mapping[str, Any]) -> _T:
        m = _req_keys(_req_map(data, cls.__name__), cls._REQ, cls.__name__)  # type: ignore[attr-defined]
        allowed = set(cls._REQ) | set(cls._OPT)  # type: ignore[attr-defined]
        if extra := sorted(set(m) - allowed):
            raise ContractValidationError(f"{cls.__name__} contains unknown fields: {', '.join(extra)}")
        kwargs = {k: m[k] for k in cls._REQ}  # type: ignore[attr-defined]
        for k in cls._OPT:  # type: ignore[attr-defined]
            if k in m:
                kwargs[k] = m[k]
        return cls(**kwargs)


@dataclass(frozen=True)
class SnapshotFileEntry(_ContractModel):
    """Content-addressed file entry inside a snapshot manifest or result bundle."""

    _REQ = ("relpath", "sha256", "size_bytes")
    _OPT = ("role", "table")
    relpath: str
    sha256: str
    size_bytes: int
    role: str = "data"
    table: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "relpath", validate_relative_path(self.relpath, error_cls=ContractValidationError))
        _req_str(self.sha256, "sha256")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ContractValidationError(f"size_bytes must be a non-negative int: {self.size_bytes!r}")
        _req_str(self.role, "role")
        _opt_str(self.table, "table")


@dataclass(frozen=True)
class JobSpec(_ContractModel):
    """Immutable remote job specification shared by CLI, packer, worker, and backend."""

    _REQ = ("job_id", "command", "argv", "executor", "source_hash", "binding_hash", "profile_hash", "output_context", "date_window", "created_at", "schema_version")
    _OPT = ("snapshot_id",)
    job_id: str
    command: str
    argv: tuple[str, ...]
    executor: str
    source_hash: str
    binding_hash: str | None
    profile_hash: str | None
    output_context: dict[str, Any]
    date_window: dict[str, str]
    created_at: str
    schema_version: str = SCHEMA_VERSION
    snapshot_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("job_id", "command", "source_hash", "created_at"):
            _req_str(getattr(self, name), name)
        object.__setattr__(self, "argv", _req_str_seq(self.argv, "argv"))
        _val_enum(self.executor, VALID_EXECUTORS, "executor")
        _opt_str(self.binding_hash, "binding_hash")
        _opt_str(self.profile_hash, "profile_hash")
        object.__setattr__(self, "output_context", _norm_json_map(self.output_context, "output_context"))
        object.__setattr__(self, "date_window", _val_window(self.date_window))
        _val_enum(self.schema_version, SUPPORTED_SCHEMA_VERSIONS, "schema_version")
        _opt_str(self.snapshot_id, "snapshot_id")


@dataclass(frozen=True)
class SnapshotManifest(_ContractModel):
    """Content-addressed Parquet snapshot manifest for general or private bindings mode."""

    _REQ = ("mode", "snapshot_id", "content_sha256", "files", "tables", "market_db_profile_hash", "binding_hash", "date_window", "pit_metadata", "schema_version")
    _OPT = ("created_at",)
    mode: Literal["general", "private_bindings"]
    snapshot_id: str
    content_sha256: str
    files: tuple[SnapshotFileEntry, ...]
    tables: dict[str, Any]
    market_db_profile_hash: str | None
    binding_hash: str | None
    date_window: dict[str, str]
    pit_metadata: dict[str, Any]
    schema_version: str = SCHEMA_VERSION
    created_at: str | None = None

    def __post_init__(self) -> None:
        _val_enum(self.mode, VALID_SNAPSHOT_MODES, "mode")
        _req_str(self.snapshot_id, "snapshot_id")
        _req_str(self.content_sha256, "content_sha256")
        object.__setattr__(self, "files", _coerce_entries(self.files, "files"))
        object.__setattr__(self, "tables", _norm_json_map(self.tables, "tables"))
        _opt_str(self.market_db_profile_hash, "market_db_profile_hash")
        _opt_str(self.binding_hash, "binding_hash")
        object.__setattr__(self, "date_window", _val_window(self.date_window))
        object.__setattr__(self, "pit_metadata", _norm_json_map(self.pit_metadata, "pit_metadata"))
        _val_enum(self.schema_version, SUPPORTED_SCHEMA_VERSIONS, "schema_version")
        _opt_str(self.created_at, "created_at")


@dataclass(frozen=True)
class ResultBundle(_ContractModel):
    """Verified remote execution result bundle returned from worker to local importer."""

    _REQ = ("bundle_id", "job_id", "bundle_sha256", "source_hash", "binding_hash", "profile_hash", "output_context", "date_window", "staging_db_relpath", "artifacts", "runtime_metadata", "schema_version")
    _OPT = ("created_at",)
    bundle_id: str
    job_id: str
    bundle_sha256: str
    source_hash: str
    binding_hash: str | None
    profile_hash: str | None
    output_context: dict[str, Any]
    date_window: dict[str, str]
    staging_db_relpath: str | None
    artifacts: tuple[SnapshotFileEntry, ...]
    runtime_metadata: dict[str, Any]
    schema_version: str = SCHEMA_VERSION
    created_at: str | None = None

    def __post_init__(self) -> None:
        for name in ("bundle_id", "job_id", "bundle_sha256", "source_hash"):
            _req_str(getattr(self, name), name)
        _opt_str(self.binding_hash, "binding_hash")
        _opt_str(self.profile_hash, "profile_hash")
        object.__setattr__(self, "output_context", _norm_json_map(self.output_context, "output_context"))
        object.__setattr__(self, "date_window", _val_window(self.date_window))
        entries = _coerce_entries(self.artifacts, "artifacts")
        object.__setattr__(self, "artifacts", entries)
        if self.staging_db_relpath is not None:
            norm_db = validate_relative_path(self.staging_db_relpath, error_cls=ContractValidationError)
            object.__setattr__(self, "staging_db_relpath", norm_db)
            if not any(entry.relpath == norm_db for entry in entries):
                raise ContractValidationError(f"staging_db_relpath {norm_db!r} must be listed in ResultBundle.artifacts")
        object.__setattr__(self, "runtime_metadata", _norm_json_map(self.runtime_metadata, "runtime_metadata"))
        _val_enum(self.schema_version, SUPPORTED_SCHEMA_VERSIONS, "schema_version")
        _opt_str(self.created_at, "created_at")


@dataclass(frozen=True)
class BundleVerificationResult(_ContractModel):
    """Outcome of verifying a ResultBundle against hashes, context, and date window."""

    _REQ = ("ok", "bundle_id", "job_id", "bundle_sha256", "schema_version")
    _OPT = ("errors", "warnings", "verified_at")
    ok: bool
    bundle_id: str
    job_id: str
    bundle_sha256: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    verified_at: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _req_bool(self.ok, "ok")
        for name in ("bundle_id", "job_id", "bundle_sha256"):
            val = getattr(self, name)
            if self.ok:
                _req_str(val, name)
            elif not isinstance(val, str):
                raise ContractValidationError(f"{name} must be a str")
        object.__setattr__(self, "errors", _req_str_seq(self.errors, "errors"))
        object.__setattr__(self, "warnings", _req_str_seq(self.warnings, "warnings"))
        _opt_str(self.verified_at, "verified_at")
        _val_enum(self.schema_version, SUPPORTED_SCHEMA_VERSIONS, "schema_version")


@dataclass(frozen=True)
class RemoteJobStatus(_ContractModel):
    """Current lifecycle status of a remote execution job."""

    _REQ = ("job_id", "state", "executor", "updated_at", "schema_version")
    _OPT = ("worker_id", "lease_expires_at", "error", "bundle_id", "metadata")
    job_id: str
    state: str
    executor: str
    updated_at: str
    worker_id: str | None = None
    lease_expires_at: str | None = None
    error: str | None = None
    bundle_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _req_str(self.job_id, "job_id")
        _val_enum(self.state, VALID_JOB_STATES, "state")
        _val_enum(self.executor, VALID_EXECUTORS, "executor")
        _req_str(self.updated_at, "updated_at")
        for opt in ("worker_id", "lease_expires_at", "error", "bundle_id"):
            _opt_str(getattr(self, opt), opt)
        object.__setattr__(self, "metadata", _norm_json_map(self.metadata, "metadata"))
        _val_enum(self.schema_version, SUPPORTED_SCHEMA_VERSIONS, "schema_version")


@dataclass(frozen=True)
class BackendSubmission(_ContractModel):
    """Result returned by ExecutionBackend.submit (including dry-run plans)."""

    _REQ = ("job_id", "executor", "state", "schema_version")
    _OPT = ("remote_job_dir", "dry_run", "audit_summary", "snapshot_manifest", "created_at")
    job_id: str
    executor: str
    state: str
    remote_job_dir: str | None = None
    dry_run: bool = False
    audit_summary: dict[str, Any] = field(default_factory=dict)
    snapshot_manifest: SnapshotManifest | None = None
    created_at: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _req_str(self.job_id, "job_id")
        _val_enum(self.executor, VALID_EXECUTORS, "executor")
        _val_enum(self.state, VALID_JOB_STATES, "state")
        _opt_str(self.remote_job_dir, "remote_job_dir")
        _req_bool(self.dry_run, "dry_run")
        object.__setattr__(self, "audit_summary", _norm_json_map(self.audit_summary, "audit_summary"))
        object.__setattr__(self, "snapshot_manifest", _coerce_opt_model(self.snapshot_manifest, SnapshotManifest, "snapshot_manifest"))
        _opt_str(self.created_at, "created_at")
        _val_enum(self.schema_version, SUPPORTED_SCHEMA_VERSIONS, "schema_version")


@dataclass(frozen=True)
class ExecutionResult(_ContractModel):
    """Unified execution outcome returned by LocalBackend and ColabDriveBackend."""

    _REQ = ("ok", "job_id", "executor", "state", "schema_version")
    _OPT = ("payload", "artifacts", "bundle", "already_imported", "error")
    ok: bool
    job_id: str
    executor: str
    state: str
    payload: dict[str, Any] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    bundle: ResultBundle | None = None
    already_imported: bool = False
    error: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _req_bool(self.ok, "ok")
        _req_str(self.job_id, "job_id")
        _val_enum(self.executor, VALID_EXECUTORS, "executor")
        _val_enum(self.state, VALID_JOB_STATES, "state")
        object.__setattr__(self, "payload", _norm_json_map(self.payload, "payload"))
        object.__setattr__(self, "artifacts", _req_str_seq(self.artifacts, "artifacts", non_empty_items=True))
        object.__setattr__(self, "bundle", _coerce_opt_model(self.bundle, ResultBundle, "bundle"))
        _req_bool(self.already_imported, "already_imported")
        _opt_str(self.error, "error")
        _val_enum(self.schema_version, SUPPORTED_SCHEMA_VERSIONS, "schema_version")


@runtime_checkable
class ExecutionBackend(Protocol):
    """Protocol implemented by LocalBackend and ColabDriveBackend."""

    def submit(self, spec: JobSpec, *, dry_run: bool = False, **kwargs: Any) -> BackendSubmission: ...
    def poll(self, job_id: str, *, wait_sec: float = 0.0, poll_interval_sec: float = 1.0) -> RemoteJobStatus: ...
    def status(self, job_id: str) -> RemoteJobStatus: ...
    def collect(self, job_id: str, target_dir: Path, **kwargs: Any) -> ExecutionResult: ...
    def cancel(self, job_id: str) -> RemoteJobStatus: ...
    def run(self, spec: JobSpec, *, target_dir: Path | None = None, wait_sec: float | None = None, dry_run: bool = False, **kwargs: Any) -> ExecutionResult: ...

@runtime_checkable
class SnapshotExporter(Protocol):
    """Protocol for exporting date-windowed Parquet snapshots."""

    def export_snapshot(self, output_dir: Path, *, date_window: Mapping[str, str], **kwargs: Any) -> SnapshotManifest: ...

@runtime_checkable
class BundleImporter(Protocol):
    """Protocol for verifying and idempotently importing remote result bundles."""

    def verify_bundle(
        self, bundle_dir: Path, *, expected_job: JobSpec | None = None, expected_source_hash: str | None = None,
        expected_binding_hash: str | None = None, expected_profile_hash: str | None = None,
        expected_output_context: Mapping[str, Any] | None = None, max_feature_end: str | None = None,
    ) -> BundleVerificationResult: ...
    def import_bundle(self, bundle_dir: Path, target_dir: Path, **kwargs: Any) -> dict[str, Any]: ...

@runtime_checkable
class JobPacker(Protocol):
    """Protocol for allowlist-audited source archiving and job bundle packing."""

    def pack_job(self, spec: JobSpec, source_root: Path, output_dir: Path, *, dry_run: bool = False, **kwargs: Any) -> dict[str, Any]: ...
