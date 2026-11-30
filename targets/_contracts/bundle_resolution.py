"""Stateless fail-closed StrategyBundle verification and directory resolution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from factor_synthesis.strategy_bundle import (
    StrategyBundle, StrategyBundleError, compute_bundle_hash, verify_strategy_bundle,
)
from targets._contracts.normalization import TARGET_BUNDLE_INVALID, DeployTargetError, resolve_path_checked


def _verify_bundle_directory(bundle_dir: Path) -> StrategyBundle:
    try:
        return verify_strategy_bundle(bundle_dir)
    # Path.resolve() can raise RuntimeError for symlink loops in Python 3.12.
    except (StrategyBundleError, OSError, RuntimeError) as exc:
        raise DeployTargetError(
            f"StrategyBundle verification failed: {exc}",
            code=TARGET_BUNDLE_INVALID,
        ) from exc


@dataclass(frozen=True)
class StrategyBundleSource:
    """Explicit, stateless locator pairing a StrategyBundle directory with an optional StrategyBundle."""

    bundle_dir: Path
    bundle: StrategyBundle | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bundle_dir, (str, Path)):
            raise DeployTargetError(
                "StrategyBundleSource.bundle_dir must be a filesystem path",
                code=TARGET_BUNDLE_INVALID,
            )
        object.__setattr__(
            self,
            "bundle_dir",
            resolve_path_checked(
                Path(self.bundle_dir).expanduser(),
                label="StrategyBundleSource.bundle_dir",
                code=TARGET_BUNDLE_INVALID,
            ),
        )
        if self.bundle is not None and not isinstance(self.bundle, StrategyBundle):
            raise DeployTargetError(
                "StrategyBundleSource.bundle must be a StrategyBundle or None",
                code=TARGET_BUNDLE_INVALID,
            )

    @classmethod
    def from_dir(cls, bundle_dir: str | Path) -> StrategyBundleSource:
        """Verify bundle_dir via S5 gate and construct an explicit StrategyBundleSource."""
        resolved = resolve_path_checked(
            Path(bundle_dir).expanduser(),
            label="bundle_dir",
            code=TARGET_BUNDLE_INVALID,
        )
        return cls(bundle_dir=resolved, bundle=_verify_bundle_directory(resolved))


def resolve_verified_bundle_with_dir(
    bundle: StrategyBundle | StrategyBundleSource | str | Path | None = None,
    *,
    bundle_dir: str | Path | None = None,
    require_verified_source: bool = True,
) -> tuple[StrategyBundle, Path | None]:
    """Load and verify a StrategyBundle fail-closed, returning (bundle, verified_bundle_dir).

    When ``require_verified_source=True`` (default for export/alignment), a ``bundle_dir``
    or an explicit ``StrategyBundleSource`` must supply the directory, and reading always
    re-runs the S5 ``verify_strategy_bundle()`` gate without implicit global state.
    """
    effective_dir = bundle_dir
    effective_bundle: StrategyBundle | None = None
    if isinstance(bundle, StrategyBundleSource):
        if effective_dir is not None:
            resolved_effective_dir = resolve_path_checked(
                Path(effective_dir).expanduser(),
                label="bundle_dir",
                code=TARGET_BUNDLE_INVALID,
            )
            if resolved_effective_dir != bundle.bundle_dir:
                raise DeployTargetError(
                    "Conflicting StrategyBundleSource.bundle_dir and bundle_dir provided",
                    code=TARGET_BUNDLE_INVALID,
                )
        effective_dir = bundle.bundle_dir
        effective_bundle = bundle.bundle
    elif isinstance(bundle, (str, Path)):
        if effective_dir is not None:
            resolved_effective_dir = resolve_path_checked(
                Path(effective_dir).expanduser(),
                label="bundle_dir",
                code=TARGET_BUNDLE_INVALID,
            )
            resolved_bundle_path = resolve_path_checked(
                Path(bundle).expanduser(),
                label="bundle path",
                code=TARGET_BUNDLE_INVALID,
            )
            if resolved_effective_dir != resolved_bundle_path:
                raise DeployTargetError(
                    "Conflicting bundle path and bundle_dir provided",
                    code=TARGET_BUNDLE_INVALID,
                )
        effective_dir = bundle
    elif bundle is not None:
        if not isinstance(bundle, StrategyBundle):
            raise DeployTargetError(
                "bundle must be a StrategyBundle, StrategyBundleSource, or bundle_dir path",
                code=TARGET_BUNDLE_INVALID,
            )
        effective_bundle = bundle

    if effective_dir is not None:
        resolved_dir = resolve_path_checked(
            Path(effective_dir).expanduser(),
            label="bundle_dir",
            code=TARGET_BUNDLE_INVALID,
        )
        verified = _verify_bundle_directory(resolved_dir)
        if effective_bundle is not None:
            if (
                effective_bundle.bundle_hash != verified.bundle_hash
                or effective_bundle.to_dict() != verified.to_dict()
            ):
                raise DeployTargetError(
                    "Supplied StrategyBundle does not match verified bundle_dir manifest",
                    code=TARGET_BUNDLE_INVALID,
                )
        return verified, resolved_dir

    if effective_bundle is None:
        raise DeployTargetError(
            "Either bundle or bundle_dir must be provided",
            code=TARGET_BUNDLE_INVALID,
        )

    if require_verified_source:
        raise DeployTargetError(
            "Unverified in-memory StrategyBundle cannot bypass verify_strategy_bundle gate; "
            "supply bundle_dir or an explicit StrategyBundleSource",
            code=TARGET_BUNDLE_INVALID,
        )

    try:
        recomputed = compute_bundle_hash(effective_bundle._manifest_payload_without_hash())
    except Exception as exc:
        raise DeployTargetError(
            f"Invalid StrategyBundle payload: {exc}",
            code=TARGET_BUNDLE_INVALID,
        ) from exc
    if recomputed != effective_bundle.bundle_hash:
        raise DeployTargetError(
            "StrategyBundle bundle_hash verification failed",
            code=TARGET_BUNDLE_INVALID,
        )
    return effective_bundle, None


def resolve_verified_bundle(
    bundle: StrategyBundle | StrategyBundleSource | str | Path | None = None,
    *,
    bundle_dir: str | Path | None = None,
    require_verified_source: bool = True,
) -> StrategyBundle:
    """Load and verify a StrategyBundle fail-closed."""
    verified, _ = resolve_verified_bundle_with_dir(
        bundle,
        bundle_dir=bundle_dir,
        require_verified_source=require_verified_source,
    )
    return verified
