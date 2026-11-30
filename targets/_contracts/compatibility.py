"""Immutable preflight compatibility diagnostics and reports."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from targets._contracts.normalization import (
    TARGET_BUNDLE_INVALID, DeployTargetError, _require_nonempty_str, _validate_sha256_hex,
)


@dataclass(frozen=True)
class CompatibilityIssue:
    """Immutable compatibility diagnostic raised during DeployTarget preflight."""

    code: str
    message: str
    field: str | None = None
    severity: Literal["error", "warning"] = "error"

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", _require_nonempty_str(self.code, "issue.code"))
        object.__setattr__(
            self, "message", _require_nonempty_str(self.message, "issue.message")
        )
        if self.field is not None:
            object.__setattr__(
                self, "field", _require_nonempty_str(self.field, "issue.field")
            )
        if self.severity not in ("error", "warning"):
            raise DeployTargetError(
                f"issue.severity must be 'error' or 'warning', got {self.severity!r}",
                code=TARGET_BUNDLE_INVALID,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "field": self.field,
            "severity": self.severity,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> CompatibilityIssue:
        if not isinstance(raw, Mapping):
            raise DeployTargetError("CompatibilityIssue entry must be a mapping")
        missing = {"code", "message"} - set(raw)
        if missing:
            raise DeployTargetError(
                f"CompatibilityIssue missing required fields: {sorted(missing)}"
            )
        extra = set(raw) - {"code", "message", "field", "severity"}
        if extra:
            raise DeployTargetError(
                f"CompatibilityIssue contains unknown fields: {sorted(extra)}"
            )
        return cls(
            code=raw["code"],
            message=raw["message"],
            field=raw.get("field"),
            severity=raw.get("severity", "error"),
        )


@dataclass(frozen=True)
class CompatibilityReport:
    """Immutable preflight compatibility report for a StrategyBundle against a DeployTarget."""

    target_id: str
    compatible: bool
    bundle_hash: str
    slot_id: str
    issues: tuple[CompatibilityIssue, ...] = ()
    warnings: tuple[CompatibilityIssue | str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "target_id", _require_nonempty_str(self.target_id, "target_id")
        )
        if type(self.compatible) is not bool:
            raise DeployTargetError("compatible must be a boolean")
        if self.bundle_hash == "" and not self.compatible:
            object.__setattr__(self, "bundle_hash", "")
        else:
            object.__setattr__(
                self,
                "bundle_hash",
                _validate_sha256_hex(
                    self.bundle_hash, "bundle_hash", code=TARGET_BUNDLE_INVALID
                ),
            )
        if self.slot_id == "" and not self.compatible:
            object.__setattr__(self, "slot_id", "")
        else:
            object.__setattr__(
                self, "slot_id", _require_nonempty_str(self.slot_id, "slot_id")
            )

        if isinstance(self.issues, (str, bytes)) or not isinstance(self.issues, Sequence):
            raise DeployTargetError("issues must be a sequence of CompatibilityIssue")
        norm_issues = tuple(
            item
            if isinstance(item, CompatibilityIssue)
            else CompatibilityIssue.from_mapping(item)
            for item in self.issues
        )
        object.__setattr__(self, "issues", norm_issues)

        if isinstance(self.warnings, (str, bytes)) or not isinstance(
            self.warnings, Sequence
        ):
            raise DeployTargetError("warnings must be a sequence")
        norm_warnings: list[CompatibilityIssue | str] = []
        for idx, item in enumerate(self.warnings):
            if isinstance(item, str):
                norm_warnings.append(
                    _require_nonempty_str(item, f"warnings[{idx}]")
                )
            elif isinstance(item, CompatibilityIssue):
                if item.severity != "warning":
                    raise DeployTargetError(
                        f"warnings[{idx}] CompatibilityIssue must have severity='warning'"
                    )
                norm_warnings.append(item)
            elif isinstance(item, Mapping):
                parsed = CompatibilityIssue.from_mapping(item)
                if parsed.severity != "warning":
                    raise DeployTargetError(
                        f"warnings[{idx}] CompatibilityIssue must have severity='warning'"
                    )
                norm_warnings.append(parsed)
            else:
                raise DeployTargetError(
                    f"warnings[{idx}] must be a string or CompatibilityIssue"
                )
        object.__setattr__(self, "warnings", tuple(norm_warnings))

        if self.compatible and any(item.severity == "error" for item in norm_issues):
            raise DeployTargetError(
                "compatible=True cannot carry error-severity issues"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "compatible": self.compatible,
            "bundle_hash": self.bundle_hash,
            "slot_id": self.slot_id,
            "issues": [item.to_dict() for item in self.issues],
            "warnings": [
                item.to_dict() if isinstance(item, CompatibilityIssue) else item
                for item in self.warnings
            ],
        }
