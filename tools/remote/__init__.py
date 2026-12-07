"""Public Wave 0 + Wave 1 contracts, snapshot/bundle, packer/worker, and backend APIs for tools.remote."""
from __future__ import annotations

from tools.remote.backend import (
    ALPHAKILN_CONFIG_ENV_VAR, ColabDriveBackend, LocalBackend, REMOTE_DIR_ENV_VARS, REMOTE_DISABLE_ENV_VAR,
    ensure_remote_enabled, get_backend, remote_disable_reason, resolve_remote_dir,
)
from tools.remote.bundle_import import RemoteBundleImporter, import_bundle, verify_bundle
from tools.remote.contracts import (
    BackendSubmission, BundleImporter, BundleVerificationError, BundleVerificationResult,
    ContractValidationError, ExecutionBackend, ExecutionResult, JobPacker, JobSpec, LedgerTransitionError,
    PathMappingError, RemoteDisabledError, RemoteExecutionError, RemoteJobStatus, ResultBundle, SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS, SecurityAuditError, SnapshotExporter, SnapshotFileEntry, SnapshotManifest, validate_relative_path,
)
from tools.remote.ledger import ALLOWED_STATE_TRANSITIONS, LedgerEntry, RemoteJobLedger, RemoteJobState
from tools.remote.manifest import (
    SourceAuditReport, SourceRejection, atomic_write_bytes, atomic_write_json, atomic_write_text,
    audit_source_tree, canonical_json_bytes, canonical_json_sha256, classify_source_path, compute_bundle_sha256,
    compute_manifest_content_sha256, is_allowed_source_path, read_result_bundle, read_snapshot_manifest,
    sha256_file, write_result_bundle, write_snapshot_manifest,
)
from tools.remote.pack import AllowlistJobPacker, pack_job, pack_source_archive, resolve_runtime_include_paths
from tools.remote.path_mapper import DEFAULT_PATH_FLAGS, PLACEHOLDER_OUTPUT, PLACEHOLDER_SNAPSHOT, PLACEHOLDER_WORKSPACE, RemotePathMapper
from tools.remote.snapshot_export import ParquetSnapshotExporter, export_snapshot
from tools.remote.worker import ClaimHandle, claim_pending_job, claim_pending_job_with_handle, run_claimed_job, run_remote_job

__all__ = [
    "ALLOWED_STATE_TRANSITIONS", "ALPHAKILN_CONFIG_ENV_VAR", "AllowlistJobPacker", "BackendSubmission", "BundleImporter", "BundleVerificationError", "BundleVerificationResult",
    "ClaimHandle", "ColabDriveBackend", "ContractValidationError", "DEFAULT_PATH_FLAGS", "ExecutionBackend", "ExecutionResult", "JobPacker",
    "JobSpec", "LedgerEntry", "LedgerTransitionError", "LocalBackend", "PLACEHOLDER_OUTPUT", "PLACEHOLDER_SNAPSHOT", "PLACEHOLDER_WORKSPACE",
    "ParquetSnapshotExporter", "PathMappingError", "REMOTE_DIR_ENV_VARS", "REMOTE_DISABLE_ENV_VAR", "RemoteBundleImporter", "RemoteDisabledError", "RemoteExecutionError", "RemoteJobLedger",
    "RemoteJobState", "RemoteJobStatus", "RemotePathMapper", "ResultBundle", "SCHEMA_VERSION", "SUPPORTED_SCHEMA_VERSIONS",
    "SecurityAuditError", "SnapshotExporter", "SnapshotFileEntry", "SnapshotManifest", "SourceAuditReport", "SourceRejection",
    "atomic_write_bytes", "atomic_write_json", "atomic_write_text", "audit_source_tree", "canonical_json_bytes", "canonical_json_sha256",
    "claim_pending_job", "claim_pending_job_with_handle", "classify_source_path", "compute_bundle_sha256", "compute_manifest_content_sha256",
    "ensure_remote_enabled", "export_snapshot", "get_backend", "import_bundle", "is_allowed_source_path", "pack_job", "pack_source_archive", "read_result_bundle",
    "read_snapshot_manifest", "remote_disable_reason", "resolve_remote_dir", "resolve_runtime_include_paths", "run_claimed_job", "run_remote_job", "sha256_file",
    "validate_relative_path", "verify_bundle", "write_result_bundle", "write_snapshot_manifest",
]
