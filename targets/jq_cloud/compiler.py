"""Build an offline JoinQuant candidate, probe and content-addressed manifest."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from factor_synthesis.strategy_bundle import StrategyBundle, sha256_file
from utils.protected_paths import (
    capture_mount_root, check_raw_parent_symlinks, cleanup_flat_dir_by_ids, cleanup_owned_tree_at,
    collect_protected_readonly_paths, ensure_dir_identity_path, mkdir_temp_at, open_anchored_dir,
    supports_anchored_dir_fd, validate_output_path, verify_mount_root, write_file_at, write_file_exclusive_path,
)
from targets.jq_cloud._build.assembler import compose_bundle_entry_block
from targets.jq_cloud._build.compiler_pipeline import (
    build_dependency_map,
    compile_single_file_strategy,
    lift_minimal_factor_base,
    select_and_prepare_factors,
)
from targets.jq_cloud._build.probe import render_bundle_probe
from targets.jq_cloud._build.virtual_cloud_check import inspect_candidate_source
from targets._contracts.bundle_resolution import resolve_verified_bundle_with_dir
from targets._contracts.manifest import (
    DeployArtifactEntry,
    DeployArtifactManifest,
    verify_deploy_manifest,
)
from targets._contracts.normalization import (
    DEPLOY_MANIFEST_FILENAME,
    TARGET_ARTIFACT_INTEGRITY_FAILED,
    TARGET_BUNDLE_INVALID,
    DeployTargetError,
    resolve_path_checked,
    utc_now_iso,
)
from targets.jq_cloud.compatibility import (
    BARS_PER_DAY,
    REPO_ROOT,
    TARGET_ID,
    BundleInput,
    FactorFiles,
    collect_compilation_inputs,
)

STRATEGY_FILENAME = "jq_strategy_candidate.py"
DUMPER_FILENAME = "cloud_factor_dumper.py"
REQUIREMENTS_FILENAME = "factor_requirements_slice.json"
ARTIFACT_TYPES = {
    STRATEGY_FILENAME: "jq_strategy_candidate",
    DUMPER_FILENAME: "cloud_factor_dumper",
    REQUIREMENTS_FILENAME: "factor_requirements_slice",
}
RUNTIME_DIR = REPO_ROOT / "targets/jq_cloud/_runtime"
RUNTIME_NAMES = ("factor_base.py.txt", "jq_factor_adapter.py.txt")


def frozen_runtime_hashes() -> dict[str, str]:
    return {name: sha256_file(RUNTIME_DIR / name) for name in RUNTIME_NAMES}


def bundle_binding(bundle: StrategyBundle) -> dict[str, str]:
    return {
        "bundle_hash": bundle.bundle_hash,
        "slot_id": bundle.slot_id,
        "strategy_id": bundle.strategy_id,
        "synthesis_method": bundle.synthesis_method,
    }


def _requirement_slice(
    bundle: StrategyBundle,
    specs: dict[str, dict[str, Any]],
    factor_plans: dict[str, tuple[str, dict[str, Any], list[str]]],
) -> dict[str, Any]:
    sliced: dict[str, Any] = {}
    for factor in bundle.factors:
        spec = specs[factor.factor_id]
        name = spec["class_name"]
        freq, entry, fields = factor_plans[factor.factor_id]
        plan = dict(entry.get("requirements", {}).get(freq, {}))
        if "min_bars" not in plan:
            days = plan.get("min_days")
            if days is not None:
                if type(days) is not int or days <= 0:
                    raise ValueError(f"{factor.factor_id}: min_days must be a positive integer")
                plan["min_bars"] = days * BARS_PER_DAY[freq]
            else:
                plan["min_bars"] = spec.get("required_window")
        slack = plan.get("slack_ratio", 0)
        if (not fields or type(plan["min_bars"]) is not int or plan["min_bars"] <= 0
            or type(slack) not in (int, float) or not 0 <= slack < float("inf")):
            raise ValueError(f"{factor.factor_id}: requires explicit input fields and a positive lookback window")
        if freq == "daily":
            plan.setdefault("min_days", plan["min_bars"])
        plan["fields"] = fields
        runtime = entry.get("runtime", {})
        window = runtime.get("window", plan["min_bars"])
        if type(window) is not int or window <= 0:
            raise ValueError(f"{factor.factor_id}: invalid runtime.window")
        factor_plan = dict(entry, requirements={freq: plan})
        if bundle.frequency != "1d":
            factor_plan["runtime"] = dict(runtime, output_date="bar")
        if sliced.setdefault(name, factor_plan) != factor_plan:
            raise ValueError(f"{name}: different requirement plans for the same factor class")
    return sliced


def export_bundle(
    source: BundleInput,
    output_dir: str | Path,
    *,
    bundle_dir: str | Path | None = None,
    factor_files: FactorFiles | None = None,
    requirements_path: str | Path | None = None,
    cloud_mapping_path: str | Path | None = None,
    generate_dumper: bool = True,
    created_at_utc: str | None = None,
    mount_root: str | Path | None = None,
) -> DeployArtifactManifest:
    bundle, verified_dir = resolve_verified_bundle_with_dir(source, bundle_dir=bundle_dir)
    assert verified_dir is not None
    issues, inputs = collect_compilation_inputs(
        bundle, verified_dir, factor_files=factor_files,
        cloud_mapping_path=cloud_mapping_path,
        requirements_path=requirements_path,
    )
    if issues:
        issue = issues[0]
        raise DeployTargetError(issue.message, code=issue.code)
    assert inputs is not None

    factor_paths = tuple(factor_files.values()) if isinstance(factor_files, Mapping) else tuple(factor_files or ())
    extra_readonly = (verified_dir, RUNTIME_DIR, requirements_path, cloud_mapping_path, *factor_paths)
    try:
        protected = collect_protected_readonly_paths(
            repo_root=REPO_ROOT, extra_readonly=extra_readonly, include_env=True, include_env_bindings=True,
        )
        root = validate_output_path(
            output_dir, label="output_dir", protected=protected, expect_dir=True, mount_root=mount_root,
        )
        mount_info = capture_mount_root(root, mount_root=mount_root, label="output_dir")
        eff_mount_root, eff_mount_id = mount_info if mount_info is not None else (None, None)
    except ValueError as exc:
        raise DeployTargetError(
            f"Output directory overlaps a protected input or invalid root: {exc}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        ) from exc
    root = resolve_path_checked(
        root, label="output_dir", code=TARGET_ARTIFACT_INTEGRITY_FAILED,
    )
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise DeployTargetError(
            f"JoinQuant export requires an empty output directory: {root}",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )

    try:
        specs = inputs.specs
        requirements = _requirement_slice(bundle, specs, inputs.factor_plans)
        classes = {spec["class_name"]: spec for spec in specs.values()}
        prepared = select_and_prepare_factors(list(classes.values()), list(classes))
        runtime_hashes = frozen_runtime_hashes()
        metadata = {
            **bundle_binding(bundle),
            "frequency": bundle.frequency,
            "models": inputs.models,
            "preprocessing_params": bundle.to_dict()["preprocessing_params"],
            "selection": bundle.to_dict()["rebalance_config"],
            "factor_classes": {fid: spec["class_name"] for fid, spec in specs.items()},
        }
        candidate = compile_single_file_strategy(
            {
                "factor_base_code": lift_minimal_factor_base(),
                "factor_blocks": [item["code"] for item in prepared],
                "dependencies": build_dependency_map(prepared, requirements),
                "cloud_mapping": inputs.mapping,
            },
            prepared,
            requirements,
            entry_block=compose_bundle_entry_block(metadata),
            keep_logs=True,
        )
        for check in inspect_candidate_source(candidate, STRATEGY_FILENAME):
            if not check["passed"]:
                raise ValueError(check["reason"])
        if runtime_hashes != frozen_runtime_hashes():
            raise ValueError("Frozen runtime sources changed during compilation")
    except (ValueError, TypeError, KeyError, AttributeError, OSError, SyntaxError, RuntimeError) as exc:
        if isinstance(exc, DeployTargetError):
            raise
        raise DeployTargetError(f"JoinQuant compilation failed: {exc}", code=TARGET_BUNDLE_INVALID) from exc

    payloads = {
        STRATEGY_FILENAME: candidate,
        REQUIREMENTS_FILENAME: json.dumps({"version": "2", "factors": requirements}, indent=2) + "\n",
    }
    if generate_dumper:
        payloads[DUMPER_FILENAME] = render_bundle_probe(candidate)

    # Stage files beside the destination and publish via pinned parent dir_fd.
    encoded = {fn: c.encode("utf-8") for fn, c in payloads.items()}
    entries = [DeployArtifactEntry(fn, hashlib.sha256(d).hexdigest(), ARTIFACT_TYPES[fn], len(d)) for fn, d in encoded.items()]
    manifest = DeployArtifactManifest(
        target_id=TARGET_ID, strategy_id=bundle.strategy_id, bundle_hash=bundle.bundle_hash,
        slot_id=bundle.slot_id, frequency=bundle.frequency,
        created_at_utc=utc_now_iso() if created_at_utc is None else created_at_utc,
        artifacts=tuple(entries),
        metadata={"auto_deploy_blocked": True, "human_approval_required": True, "frozen_cloud_runtime_hashes": runtime_hashes},
    )
    encoded[DEPLOY_MANIFEST_FILENAME] = manifest.to_json().encode("utf-8")
    try:
        if supports_anchored_dir_fd():
            with open_anchored_dir(
                root.parent, protected=protected, label="output_dir_parent",
                mount_root=eff_mount_root, expected_mount_id=eff_mount_id, create=True, for_parent=True,
            ) as (parent_fd, _, _):
                if eff_mount_root is not None:
                    verify_mount_root(eff_mount_root, expected_id=eff_mount_id, label="output_dir")
                stage_name, stage_fd, stage_id = mkdir_temp_at(parent_fd, ".jq-cloud-", label="jq_cloud_stage")
                published = False
                try:
                    for filename, data in encoded.items():
                        is_manifest = filename == DEPLOY_MANIFEST_FILENAME
                        write_file_at(stage_fd, filename, data, mode=0o600 if is_manifest else 0o644, exact_mode=is_manifest, label=filename)
                    sst = os.stat(stage_name, dir_fd=parent_fd, follow_symlinks=False)
                    if (sst.st_dev, sst.st_ino) != stage_id:
                        raise ValueError(f"jq_cloud_stage directory identity drifted before publish: {stage_name!r}")
                    if eff_mount_root is not None:
                        verify_mount_root(eff_mount_root, expected_id=eff_mount_id, label="output_dir")
                    os.rename(stage_name, root.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                    published = True
                finally:
                    try:
                        if not published:
                            cleanup_owned_tree_at(parent_fd, stage_name, allowed_relpaths=frozenset(encoded), protected=protected, label="jq_cloud_stage", child_fd=stage_fd, expected_id=stage_id)
                    finally:
                        os.close(stage_fd)
        else:
            check_raw_parent_symlinks(root, label="output_dir")
            ensure_dir_identity_path(
                root.parent, protected=protected, label="output_dir_parent",
                mount_root=eff_mount_root, expected_mount_id=eff_mount_id, create=True, for_parent=True,
            )
            if eff_mount_root is not None:
                verify_mount_root(eff_mount_root, expected_id=eff_mount_id, label="output_dir")
            stage_path = Path(tempfile.mkdtemp(prefix=".jq-cloud-", dir=root.parent))
            sst = os.lstat(stage_path)
            if not stat.S_ISDIR(sst.st_mode):
                raise ValueError(f"jq_cloud_stage is not a directory: {stage_path}")
            stage_id, owned_file_ids, published = (sst.st_dev, sst.st_ino), {}, False
            try:
                for filename, data in encoded.items():
                    is_manifest = filename == DEPLOY_MANIFEST_FILENAME
                    owned_file_ids[filename] = write_file_exclusive_path(
                        stage_path / filename, data, mode=0o600 if is_manifest else 0o644, exact_mode=is_manifest,
                    )
                if eff_mount_root is not None:
                    verify_mount_root(eff_mount_root, expected_id=eff_mount_id, label="output_dir")
                if root.is_symlink():
                    raise ValueError(f"output_dir must not be a symlink: {root}")
                os.replace(stage_path, root)
                published = True
            finally:
                if not published:
                    cleanup_flat_dir_by_ids(stage_path, expected_dir_id=stage_id, owned_reg_ids=owned_file_ids)
    except (OSError, ValueError) as exc:
        raise DeployTargetError(
            f"Cannot publish JoinQuant artifacts: {exc}", code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        ) from exc
    return verify_deploy_manifest(root)
