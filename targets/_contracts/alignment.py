"""Alignment report contracts and DeployTarget protocol."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from factor_synthesis.strategy_bundle import StrategyBundle
from targets._contracts.bundle_resolution import StrategyBundleSource
from targets._contracts.compatibility import CompatibilityReport
from targets._contracts.manifest import DeployArtifactManifest
from targets._contracts.normalization import (
    TARGET_BUNDLE_INVALID, DeployTargetError, _normalize_json_value,
    _require_nonempty_str, _unfreeze_json_value, _validate_sha256_hex,
)


@dataclass(frozen=True)
class AlignmentCheckItem:
    """Single immutable alignment check outcome."""

    name: str
    passed: bool
    reason: str = ""
    code: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_nonempty_str(self.name, "check.name"))
        if type(self.passed) is not bool:
            raise DeployTargetError("check.passed must be a boolean")
        if not isinstance(self.reason, str):
            raise DeployTargetError("check.reason must be a string")
        if not isinstance(self.code, str):
            raise DeployTargetError("check.code must be a string")
        if self.code and self.code != self.code.strip():
            raise DeployTargetError("check.code must not contain surrounding whitespace")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "reason": self.reason,
            "code": self.code,
        }


@dataclass(frozen=True)
class AlignmentReport:
    """Immutable alignment verification report returned by DeployTarget.verify_alignment."""

    target_id: str
    passed: bool
    bundle_hash: str
    checks: tuple[AlignmentCheckItem, ...] = ()
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)
    max_abs_diff: float | None = None
    error_code: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "target_id", _require_nonempty_str(self.target_id, "target_id")
        )
        if type(self.passed) is not bool:
            raise DeployTargetError("passed must be a boolean")
        if self.bundle_hash == "" and not self.passed:
            object.__setattr__(self, "bundle_hash", "")
        else:
            object.__setattr__(
                self,
                "bundle_hash",
                _validate_sha256_hex(self.bundle_hash, "bundle_hash", code=TARGET_BUNDLE_INVALID),
            )
        if isinstance(self.checks, (str, bytes)) or not isinstance(self.checks, Sequence):
            raise DeployTargetError("checks must be a sequence of AlignmentCheckItem")
        norm_checks = tuple(
            item
            if isinstance(item, AlignmentCheckItem)
            else AlignmentCheckItem(**item)
            for item in self.checks
        )
        object.__setattr__(self, "checks", norm_checks)

        if isinstance(self.warnings, (str, bytes)) or not isinstance(
            self.warnings, Sequence
        ):
            raise DeployTargetError("warnings must be a sequence of strings")
        norm_warnings = tuple(
            _require_nonempty_str(item, f"warnings[{idx}]")
            for idx, item in enumerate(self.warnings)
        )
        object.__setattr__(self, "warnings", norm_warnings)

        if not isinstance(self.metrics, Mapping):
            raise DeployTargetError("metrics must be a mapping")
        object.__setattr__(
            self,
            "metrics",
            _normalize_json_value(
                self.metrics, field_name="metrics", freeze=True, code=TARGET_BUNDLE_INVALID
            ),
        )

        if self.max_abs_diff is not None:
            val = self.max_abs_diff
            if type(val) is bool or not isinstance(val, (int, float)):
                raise DeployTargetError(
                    "max_abs_diff must be None or a finite non-negative float"
                )
            try:
                num = float(val)
            except OverflowError as exc:
                raise DeployTargetError(
                    "max_abs_diff must be None or a finite non-negative float"
                ) from exc
            if not math.isfinite(num) or num < 0.0:
                raise DeployTargetError(
                    "max_abs_diff must be None or a finite non-negative float"
                )
            object.__setattr__(self, "max_abs_diff", 0.0 if num == 0.0 else num)

        if not isinstance(self.error_code, str):
            raise DeployTargetError("error_code must be a string")
        if self.error_code and self.error_code != self.error_code.strip():
            raise DeployTargetError("error_code must not have surrounding whitespace")
        if self.passed:
            if self.error_code:
                raise DeployTargetError("passed=True cannot carry a non-empty error_code")
            if any(not item.passed for item in norm_checks):
                raise DeployTargetError("passed=True cannot contain failing check items")

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "passed": self.passed,
            "bundle_hash": self.bundle_hash,
            "checks": [item.to_dict() for item in self.checks],
            "warnings": list(self.warnings),
            "metrics": _unfreeze_json_value(self.metrics),
            "max_abs_diff": self.max_abs_diff,
            "error_code": self.error_code,
        }


@runtime_checkable
class DeployTarget(Protocol):
    """Protocol implemented by all Stage 6 deployment output targets."""

    @property
    def target_id(self) -> str: ...

    def check_compatibility(
        self, bundle: StrategyBundle | StrategyBundleSource | str | Path, **kwargs: Any
    ) -> CompatibilityReport: ...

    def export(
        self,
        bundle: StrategyBundle | StrategyBundleSource | str | Path,
        output_dir: str | Path,
        **kwargs: Any,
    ) -> DeployArtifactManifest: ...

    def verify_alignment(
        self,
        bundle: StrategyBundle | StrategyBundleSource | str | Path,
        artifact: DeployArtifactManifest | str | Path,
        **kwargs: Any,
    ) -> AlignmentReport: ...
