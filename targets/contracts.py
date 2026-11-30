"""Output-layer deployment target contracts, manifest verification, and safe bundle loading."""
from __future__ import annotations

from targets._contracts.alignment import AlignmentCheckItem, AlignmentReport, DeployTarget
from targets._contracts.bundle_resolution import (
    StrategyBundleSource, resolve_verified_bundle, resolve_verified_bundle_with_dir,
)
from targets._contracts.compatibility import CompatibilityIssue, CompatibilityReport
from targets._contracts.manifest import (
    DeployArtifactEntry, DeployArtifactManifest,
    compute_deploy_manifest_hash, verify_deploy_manifest, write_deploy_manifest,
)
from targets._contracts.normalization import (
    DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION, DEPLOY_MANIFEST_FILENAME,
    TARGET_ALIGNMENT_MISMATCH, TARGET_ARTIFACT_INTEGRITY_FAILED,
    TARGET_AUX_FEATURE_UNSUPPORTED, TARGET_BUNDLE_INVALID,
    TARGET_EXECUTION_CONTRACT_UNSUPPORTED, TARGET_SIGNAL_SOURCE_MISSING,
    TARGET_SLOT_INCOMPATIBLE, DeployTargetError,
    resolve_contained_file, resolve_path_checked, utc_now_iso, validate_utc_iso_timestamp,
)

__all__ = [
    "AlignmentCheckItem", "AlignmentReport", "CompatibilityIssue", "CompatibilityReport",
    "DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION", "DEPLOY_MANIFEST_FILENAME",
    "DeployArtifactEntry", "DeployArtifactManifest", "DeployTarget", "DeployTargetError",
    "StrategyBundleSource", "TARGET_ALIGNMENT_MISMATCH", "TARGET_ARTIFACT_INTEGRITY_FAILED",
    "TARGET_AUX_FEATURE_UNSUPPORTED", "TARGET_BUNDLE_INVALID",
    "TARGET_EXECUTION_CONTRACT_UNSUPPORTED", "TARGET_SIGNAL_SOURCE_MISSING",
    "TARGET_SLOT_INCOMPATIBLE", "compute_deploy_manifest_hash",
    "resolve_contained_file", "resolve_path_checked", "resolve_verified_bundle",
    "resolve_verified_bundle_with_dir", "utc_now_iso", "validate_utc_iso_timestamp",
    "verify_deploy_manifest", "write_deploy_manifest",
]
