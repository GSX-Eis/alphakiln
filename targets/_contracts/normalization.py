"""Error types, error codes, JSON normalization, and path containment helpers."""
from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import pandas as pd

DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION = "deploy_artifact_manifest.v1"
DEPLOY_MANIFEST_FILENAME = "deploy_manifest.json"

TARGET_BUNDLE_INVALID = "TARGET_BUNDLE_INVALID"
TARGET_SLOT_INCOMPATIBLE = "TARGET_SLOT_INCOMPATIBLE"
TARGET_AUX_FEATURE_UNSUPPORTED = "TARGET_AUX_FEATURE_UNSUPPORTED"
TARGET_EXECUTION_CONTRACT_UNSUPPORTED = "TARGET_EXECUTION_CONTRACT_UNSUPPORTED"
TARGET_SIGNAL_SOURCE_MISSING = "TARGET_SIGNAL_SOURCE_MISSING"
TARGET_ARTIFACT_INTEGRITY_FAILED = "TARGET_ARTIFACT_INTEGRITY_FAILED"
TARGET_ALIGNMENT_MISMATCH = "TARGET_ALIGNMENT_MISMATCH"

_HEX_CHARS = frozenset("0123456789abcdef")


class DeployTargetError(ValueError):
    """Raised when a StrategyBundle or deployment artifact violates DeployTarget contracts."""

    def __init__(self, message: str, *, code: str = TARGET_BUNDLE_INVALID) -> None:
        if not isinstance(code, str) or not code.strip() or code != code.strip():
            raise ValueError("DeployTargetError code must be a nonempty string")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("DeployTargetError message must be a nonempty string")
        self.code = code
        formatted = message if message.startswith(f"[{code}]") else f"[{code}] {message}"
        super().__init__(formatted)


def _reject_json_constant(token: str) -> Any:
    raise DeployTargetError(
        f"Non-standard JSON constant {token!r} is not permitted in deployment artifacts",
        code=TARGET_ARTIFACT_INTEGRITY_FAILED,
    )


def _require_nonempty_str(
    value: Any,
    field_name: str,
    *,
    code: str = TARGET_BUNDLE_INVALID,
) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise DeployTargetError(
            f"{field_name} must be a nonempty string without surrounding whitespace",
            code=code,
        )
    return value


def _validate_sha256_hex(
    value: Any,
    field_name: str,
    *,
    code: str = TARGET_ARTIFACT_INTEGRITY_FAILED,
) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in _HEX_CHARS for c in value):
        raise DeployTargetError(
            f"{field_name} must be a 64-character lowercase SHA-256 hex digest",
            code=code,
        )
    return value


def _validate_rel_posix_path(
    value: Any,
    field_name: str,
    *,
    code: str = TARGET_ARTIFACT_INTEGRITY_FAILED,
) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DeployTargetError(
            f"{field_name} must be a nonempty relative POSIX path",
            code=code,
        )
    if "\x00" in value or "\\" in value:
        raise DeployTargetError(
            f"{field_name} contains forbidden path characters: {value!r}",
            code=code,
        )
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
        raise DeployTargetError(
            f"{field_name} must not escape output directory: {value!r}",
            code=code,
        )
    normalized = pure.as_posix()
    if normalized in ("", ".") or normalized != value:
        raise DeployTargetError(
            f"{field_name} must be a canonical relative POSIX path: {value!r}",
            code=code,
        )
    return normalized


def _normalize_json_value(
    value: Any,
    *,
    field_name: str,
    freeze: bool,
    code: str = TARGET_BUNDLE_INVALID,
    ancestors: frozenset[int] = frozenset(),
) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise DeployTargetError(
                f"{field_name} contains non-finite float value",
                code=code,
            )
        return 0.0 if value == 0.0 else value
    if hasattr(value, "item") and not isinstance(value, (bytes, bytearray)):
        return _normalize_json_value(
            value.item(),
            field_name=field_name,
            freeze=freeze,
            code=code,
            ancestors=ancestors,
        )
    if id(value) in ancestors:
        raise DeployTargetError(
            f"{field_name} contains cyclic structure",
            code=code,
        )
    ancestors = ancestors | {id(value)}
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise DeployTargetError(
                    f"{field_name} mapping keys must be strings",
                    code=code,
                )
            out[key] = _normalize_json_value(
                item,
                field_name=f"{field_name}.{key}",
                freeze=freeze,
                code=code,
                ancestors=ancestors,
            )
        return MappingProxyType(out) if freeze else out
    if isinstance(value, (list, tuple)):
        items = [
            _normalize_json_value(
                item,
                field_name=f"{field_name}[{idx}]",
                freeze=freeze,
                code=code,
                ancestors=ancestors,
            )
            for idx, item in enumerate(value)
        ]
        return tuple(items) if freeze else items
    raise DeployTargetError(
        f"{field_name} contains unsupported JSON type {type(value).__name__}",
        code=code,
    )


def _unfreeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _unfreeze_json_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze_json_value(item) for item in value]
    return value


def validate_utc_iso_timestamp(value: Any, field_name: str) -> str:
    """Validate that a string represents an explicit UTC ISO-8601 timestamp."""
    raw = _require_nonempty_str(value, field_name, code=TARGET_ARTIFACT_INTEGRITY_FAILED)
    try:
        ts = pd.Timestamp(raw)
    except (ValueError, TypeError) as exc:
        raise DeployTargetError(
            f"{field_name} must be a valid UTC ISO-8601 timestamp: {raw!r}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        ) from exc
    if pd.isna(ts) or ts.tzinfo is None:
        raise DeployTargetError(
            f"{field_name} must include an explicit UTC timezone: {raw!r}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    utc_offset = ts.utcoffset()
    if utc_offset is None or utc_offset.total_seconds() != 0:
        raise DeployTargetError(
            f"{field_name} must be in UTC (offset 0), got {raw!r}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    return raw


def resolve_path_checked(
    path: Path,
    *,
    label: str,
    code: str = TARGET_ARTIFACT_INTEGRITY_FAILED,
) -> Path:
    """Resolve a filesystem path, converting OSError and symlink-loop errors to DeployTargetError."""
    # Python 3.13 Path.resolve(strict=False) stops silently on ELOOP; strict=True always raises on loops.
    try:
        return path.resolve(strict=True)
    except FileNotFoundError:
        pass
    except (OSError, RuntimeError) as exc:
        raise DeployTargetError(
            f"Failed to resolve {label} ({path}): {exc}",
            code=code,
        ) from exc
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise DeployTargetError(
            f"Failed to resolve {label} ({path}): {exc}",
            code=code,
        ) from exc


def resolve_contained_file(
    root_dir: Path,
    rel_path: str,
    field_name: str,
) -> Path:
    """Resolve a relative POSIX path inside root_dir, rejecting symlinks or paths that escape."""
    clean_rel = _validate_rel_posix_path(
        rel_path, field_name, code=TARGET_ARTIFACT_INTEGRITY_FAILED
    )
    root_resolved = resolve_path_checked(
        root_dir, label="output directory", code=TARGET_ARTIFACT_INTEGRITY_FAILED
    )
    candidate = root_dir / clean_rel
    if candidate.is_symlink():
        resolved = resolve_path_checked(
            candidate, label=field_name, code=TARGET_ARTIFACT_INTEGRITY_FAILED
        )
        if not resolved.is_relative_to(root_resolved):
            raise DeployTargetError(
                f"{field_name} symlink escapes output directory: {clean_rel!r}",
                code=TARGET_ARTIFACT_INTEGRITY_FAILED,
            )
    else:
        resolved = resolve_path_checked(
            candidate, label=field_name, code=TARGET_ARTIFACT_INTEGRITY_FAILED
        )
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise DeployTargetError(
            f"{field_name} resolves outside output directory: {clean_rel!r}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    if not resolved.is_file():
        raise DeployTargetError(
            f"{field_name} missing referenced file: {clean_rel!r}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )
    return resolved


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted in canonical ISO-8601 Z notation."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
