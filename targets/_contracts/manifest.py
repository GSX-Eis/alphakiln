"""Deployment artifact manifest types, atomic writing, and fail-closed verification."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from factor_synthesis.strategy_bundle import sha256_file
from targets._contracts.normalization import (
    DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION, DEPLOY_MANIFEST_FILENAME,
    TARGET_ARTIFACT_INTEGRITY_FAILED, DeployTargetError,
    _normalize_json_value, _reject_json_constant, _require_nonempty_str,
    _unfreeze_json_value, _validate_rel_posix_path, _validate_sha256_hex,
    resolve_contained_file, resolve_path_checked, validate_utc_iso_timestamp,
)
from utils.time_axis import Frequency


def compute_deploy_manifest_hash(payload_without_hash: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a DeployArtifactManifest payload without manifest_hash."""
    clean = {k: v for k, v in payload_without_hash.items() if k != "manifest_hash"}
    canonical = json.dumps(
        _unfreeze_json_value(clean),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DeployArtifactEntry:
    """Content-addressed relative artifact entry inside a deployment output directory."""

    path: str
    sha256: str
    artifact_type: str
    size_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "path",
            _validate_rel_posix_path(
                self.path, "artifact.path", code=TARGET_ARTIFACT_INTEGRITY_FAILED
            ),
        )
        object.__setattr__(
            self,
            "sha256",
            _validate_sha256_hex(
                self.sha256, "artifact.sha256", code=TARGET_ARTIFACT_INTEGRITY_FAILED
            ),
        )
        object.__setattr__(
            self,
            "artifact_type",
            _require_nonempty_str(
                self.artifact_type,
                "artifact.artifact_type",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ),
        )
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise DeployTargetError(
                "artifact.size_bytes must be a non-negative integer",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "artifact_type": self.artifact_type,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> DeployArtifactEntry:
        if not isinstance(raw, Mapping):
            raise DeployTargetError(
                "artifact entry must be a mapping",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        expected = {"path", "sha256", "artifact_type", "size_bytes"}
        missing = expected - set(raw)
        if missing:
            raise DeployTargetError(
                f"artifact entry missing required fields: {sorted(missing)}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        extra = set(raw) - expected
        if extra:
            raise DeployTargetError(
                f"artifact entry contains unknown fields: {sorted(extra)}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        return cls(
            path=raw["path"],
            sha256=raw["sha256"],
            artifact_type=raw["artifact_type"],
            size_bytes=raw["size_bytes"],
        )


@dataclass(frozen=True)
class DeployArtifactManifest:
    """Immutable versioned manifest binding exported target files to a StrategyBundle."""

    target_id: str
    strategy_id: str
    bundle_hash: str
    slot_id: str
    frequency: str
    created_at_utc: str
    artifacts: tuple[DeployArtifactEntry, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION
    manifest_hash: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION:
            raise DeployTargetError(
                f"Unsupported DeployArtifactManifest schema_version: {self.schema_version!r}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        for field_name in ("target_id", "strategy_id", "slot_id"):
            object.__setattr__(
                self,
                field_name,
                _require_nonempty_str(
                    getattr(self, field_name),
                    field_name,
                    code=TARGET_ARTIFACT_INTEGRITY_FAILED,
                ),
            )
        object.__setattr__(
            self,
            "bundle_hash",
            _validate_sha256_hex(
                self.bundle_hash, "bundle_hash", code=TARGET_ARTIFACT_INTEGRITY_FAILED
            ),
        )
        parsed_freq = Frequency.parse(
            _require_nonempty_str(
                self.frequency, "frequency", code=TARGET_ARTIFACT_INTEGRITY_FAILED
            )
        )
        if not parsed_freq.is_valid or parsed_freq.canonical is None:
            raise DeployTargetError(
                f"Invalid frequency: {self.frequency!r}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        object.__setattr__(self, "frequency", parsed_freq.canonical)
        object.__setattr__(
            self,
            "created_at_utc",
            validate_utc_iso_timestamp(self.created_at_utc, "created_at_utc"),
        )

        if isinstance(self.artifacts, (str, bytes)) or not isinstance(
            self.artifacts, Sequence
        ):
            raise DeployTargetError(
                "artifacts must be a sequence of DeployArtifactEntry",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        norm_artifacts = tuple(
            item
            if isinstance(item, DeployArtifactEntry)
            else DeployArtifactEntry.from_mapping(item)
            for item in self.artifacts
        )
        seen_paths: set[str] = set()
        for entry in norm_artifacts:
            if entry.path == DEPLOY_MANIFEST_FILENAME:
                raise DeployTargetError(
                    f"artifacts must not list {DEPLOY_MANIFEST_FILENAME!r}",
                    code=TARGET_ARTIFACT_INTEGRITY_FAILED,
                )
            if entry.path in seen_paths:
                raise DeployTargetError(
                    f"DeployArtifactManifest contains duplicate artifact path: {entry.path!r}",
                    code=TARGET_ARTIFACT_INTEGRITY_FAILED,
                )
            seen_paths.add(entry.path)
        object.__setattr__(self, "artifacts", norm_artifacts)

        if not isinstance(self.metadata, Mapping):
            raise DeployTargetError(
                "metadata must be a mapping",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        object.__setattr__(
            self,
            "metadata",
            _normalize_json_value(
                self.metadata,
                field_name="metadata",
                freeze=True,
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ),
        )

        expected_hash = compute_deploy_manifest_hash(self._payload_without_hash())
        if not self.manifest_hash:
            object.__setattr__(self, "manifest_hash", expected_hash)
        else:
            supplied = _validate_sha256_hex(
                self.manifest_hash,
                "manifest_hash",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
            if supplied != expected_hash:
                raise DeployTargetError(
                    f"manifest_hash mismatch: expected {expected_hash}, got {supplied}",
                    code=TARGET_ARTIFACT_INTEGRITY_FAILED,
                )
            object.__setattr__(self, "manifest_hash", supplied)

    def _payload_without_hash(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target_id": self.target_id,
            "strategy_id": self.strategy_id,
            "bundle_hash": self.bundle_hash,
            "slot_id": self.slot_id,
            "frequency": self.frequency,
            "created_at_utc": self.created_at_utc,
            "artifacts": [entry.to_dict() for entry in self.artifacts],
            "metadata": _unfreeze_json_value(self.metadata),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_without_hash()
        payload["manifest_hash"] = self.manifest_hash
        return payload

    def to_json(self) -> str:
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> DeployArtifactManifest:
        if not isinstance(raw, Mapping):
            raise DeployTargetError(
                "DeployArtifactManifest must be a JSON object",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        expected = {
            "schema_version",
            "target_id",
            "strategy_id",
            "bundle_hash",
            "slot_id",
            "frequency",
            "created_at_utc",
            "artifacts",
            "metadata",
            "manifest_hash",
        }
        missing = expected - set(raw)
        if missing:
            raise DeployTargetError(
                f"DeployArtifactManifest missing required fields: {sorted(missing)}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        extra = set(raw) - expected
        if extra:
            raise DeployTargetError(
                f"DeployArtifactManifest contains unknown fields: {sorted(extra)}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        if raw["schema_version"] != DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION:
            raise DeployTargetError(
                f"Unsupported DeployArtifactManifest schema_version: {raw['schema_version']!r}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        _validate_sha256_hex(
            raw["manifest_hash"],
            "manifest_hash",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
        artifacts_raw = raw["artifacts"]
        if isinstance(artifacts_raw, (str, bytes)) or not isinstance(
            artifacts_raw, Sequence
        ):
            raise DeployTargetError(
                "DeployArtifactManifest artifacts must be a sequence",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        return cls(
            schema_version=raw["schema_version"],
            target_id=raw["target_id"],
            strategy_id=raw["strategy_id"],
            bundle_hash=raw["bundle_hash"],
            slot_id=raw["slot_id"],
            frequency=raw["frequency"],
            created_at_utc=raw["created_at_utc"],
            artifacts=tuple(
                DeployArtifactEntry.from_mapping(item) for item in artifacts_raw
            ),
            metadata=raw["metadata"],
            manifest_hash=raw["manifest_hash"],
        )

    @classmethod
    def from_json(cls, content: str) -> DeployArtifactManifest:
        if not isinstance(content, str) or not content.strip():
            raise DeployTargetError(
                "DeployArtifactManifest JSON must be a nonempty string",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        try:
            payload = json.loads(content, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise DeployTargetError(
                f"Failed to parse DeployArtifactManifest JSON: {exc}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ) from exc
        return cls.from_mapping(payload)


def _check_manifest_symlink_containment(manifest_path: Path, root: Path) -> None:
    if manifest_path.is_symlink():
        resolved_manifest = resolve_path_checked(
            manifest_path,
            label=DEPLOY_MANIFEST_FILENAME,
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
        if not resolved_manifest.is_relative_to(root):
            raise DeployTargetError(
                "deploy_manifest.json symlink escapes output directory",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )


def _verify_manifest_entries_on_disk(manifest: DeployArtifactManifest, root: Path) -> None:
    for entry in manifest.artifacts:
        resolved = resolve_contained_file(root, entry.path, f"artifacts[{entry.path!r}]")
        actual_sha = sha256_file(resolved)
        if actual_sha != entry.sha256:
            raise DeployTargetError(
                f"artifacts[{entry.path!r}] sha256 mismatch: expected {entry.sha256}, got {actual_sha}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        actual_size = resolved.stat().st_size
        if actual_size != entry.size_bytes:
            raise DeployTargetError(
                f"artifacts[{entry.path!r}] size mismatch: expected {entry.size_bytes}, got {actual_size}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )


def write_deploy_manifest(
    manifest: DeployArtifactManifest,
    output_dir: str | Path,
) -> Path:
    """Verify artifact files on disk and atomically write deploy_manifest.json."""
    if not isinstance(manifest, DeployArtifactManifest):
        raise DeployTargetError(
            "manifest must be a DeployArtifactManifest instance",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    root = resolve_path_checked(
        Path(output_dir).expanduser(),
        label="output_dir",
        code=TARGET_ARTIFACT_INTEGRITY_FAILED,
    )
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / DEPLOY_MANIFEST_FILENAME
    _check_manifest_symlink_containment(manifest_path, root)
    _verify_manifest_entries_on_disk(manifest, root)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{DEPLOY_MANIFEST_FILENAME}.",
        suffix=".tmp",
        dir=root,
    )
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(manifest.to_json())
        temporary.replace(manifest_path)
    finally:
        temporary.unlink(missing_ok=True)

    verify_deploy_manifest(manifest_path)
    return manifest_path


def verify_deploy_manifest(
    artifact: DeployArtifactManifest | str | Path,
    *,
    output_dir: str | Path | None = None,
) -> DeployArtifactManifest:
    """Fail-closed verification of DeployArtifactManifest schema, hash, containment, and SHA-256s."""
    if isinstance(artifact, (str, Path)):
        candidate = Path(artifact).expanduser()
        if not candidate.exists():
            raise DeployTargetError(
                f"Deploy artifact path does not exist: {candidate}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        if candidate.is_dir():
            root = resolve_path_checked(
                candidate,
                label="artifact output directory",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
            manifest_path = root / DEPLOY_MANIFEST_FILENAME
        else:
            manifest_path = candidate
            root = resolve_path_checked(
                manifest_path.parent,
                label="artifact parent directory",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        _check_manifest_symlink_containment(manifest_path, root)
        if output_dir is not None:
            expected_root = resolve_path_checked(
                Path(output_dir).expanduser(),
                label="output_dir",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
            if expected_root != root:
                raise DeployTargetError(
                    "output_dir does not match manifest parent directory",
                    code=TARGET_ARTIFACT_INTEGRITY_FAILED,
                )
        if not manifest_path.is_file():
            raise DeployTargetError(
                f"Deploy manifest missing: {manifest_path}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        try:
            content = manifest_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise DeployTargetError(
                f"Failed to read deploy manifest: {exc}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ) from exc
        manifest = DeployArtifactManifest.from_json(content)
    elif isinstance(artifact, DeployArtifactManifest):
        expected_hash = compute_deploy_manifest_hash(artifact._payload_without_hash())
        if artifact.manifest_hash != expected_hash:
            raise DeployTargetError(
                f"manifest_hash mismatch: expected {expected_hash}, got {artifact.manifest_hash}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        base_dir = output_dir if output_dir is not None else getattr(artifact, "_base_dir", None)
        if base_dir is None:
            raise DeployTargetError(
                "output_dir is required to verify DeployArtifactManifest artifacts on disk",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        root = resolve_path_checked(
            Path(base_dir).expanduser(),
            label="output_dir",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
        if not root.is_dir():
            raise DeployTargetError(
                f"Deploy output directory does not exist: {root}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        manifest_path = root / DEPLOY_MANIFEST_FILENAME
        _check_manifest_symlink_containment(manifest_path, root)
        if not manifest_path.is_file():
            raise DeployTargetError(
                f"Deploy manifest missing on disk: {manifest_path}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        try:
            disk_manifest = DeployArtifactManifest.from_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError) as exc:
            raise DeployTargetError(
                f"Failed to read deploy manifest on disk: {exc}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            ) from exc
        if disk_manifest.manifest_hash != artifact.manifest_hash:
            raise DeployTargetError(
                "On-disk deploy_manifest.json does not match supplied DeployArtifactManifest",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
        manifest = artifact
    else:
        raise DeployTargetError(
            "artifact must be a DeployArtifactManifest or filesystem path",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )

    _verify_manifest_entries_on_disk(manifest, root)
    object.__setattr__(manifest, "_base_dir", root)
    return manifest
