"""Harness orchestration validators and compatibility re-exports for execution_result.v1."""

from __future__ import annotations

import json
from pathlib import Path

from utils.contracts.execution_result import (
    CAUSAL_GATE_SCHEMA_VERSION,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_TOP_K,
    GATE_VERDICT_SCHEMA_VERSION,
    SCHEMA_VERSION,
    _HEX_CHARS,
    _is_sha256_hex,
    _json_values,
    _selection_pct_matches,
    _selection_top_k_matches,
    _validate_trial_selection_fields,
    _verified_pca_window_components,
    build_backtest_trial_id,
    config_sha256,
    default_evaluation_config_paths,
    execution_result,
    expected_backtest_trials,
    expected_synthesis_items,
    resolve_backtest_candidates,
    resolve_candidate_selection,
    snapshot_config_sha256,
    validate_causal_gate_evidence,
    validate_execution_result_payload,
    validate_gate_verdict,
)


def read_execution_result(path, *, command, run_id, execution_id, source_sha256):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "schema_version": SCHEMA_VERSION, "command": command, "run_id": run_id,
        "execution_id": execution_id, "config_sha256": source_sha256,
    }
    validate_execution_result_payload(
        payload, expected_identity=expected, require_identity=False
    )
    exec_dir = Path(path).resolve().parent
    verified_bundles_by_dir = {}
    verified_bundles_by_trial_id = {}
    for artifact in payload["artifacts"]:
        if (
            not isinstance(artifact, dict)
            or not isinstance(artifact.get("path"), str)
            or not artifact["path"].strip()
        ):
            raise ValueError("execution artifact missing or hash-mismatched")
        artifact_path = Path(artifact["path"]).resolve()
        if (
            not artifact_path.is_relative_to(exec_dir)
            or artifact_path == exec_dir
            or not artifact_path.is_file()
            or config_sha256(artifact_path) != artifact.get("sha256")
        ):
            raise ValueError("execution artifact missing or hash-mismatched")
        if artifact.get("artifact_type") == "strategy_bundle":
            from factor_synthesis.strategy_bundle import verify_strategy_bundle

            raw_bundle_dir = artifact.get("bundle_dir")
            if not isinstance(raw_bundle_dir, str) or not raw_bundle_dir.strip():
                raise ValueError("strategy_bundle artifact missing bundle_dir")
            bundle_dir = Path(raw_bundle_dir).resolve()
            if not bundle_dir.is_relative_to(exec_dir) or bundle_dir == exec_dir:
                raise ValueError("strategy_bundle directory escapes execution directory")
            verified = verify_strategy_bundle(bundle_dir)
            if verified.bundle_hash != artifact.get("bundle_hash"):
                raise ValueError("strategy_bundle bundle_hash mismatch")
            if artifact.get("schema_version") != verified.schema_version:
                raise ValueError("strategy_bundle schema_version mismatch")
            inner_manifest = (bundle_dir / "manifest.json").resolve()
            if config_sha256(artifact_path) != config_sha256(inner_manifest):
                raise ValueError("strategy_bundle registered manifest differs from verified manifest")
            embedded_exec = json.loads(
                (bundle_dir / verified.execution_result_ref).read_text(encoding="utf-8")
            )
            if any(
                embedded_exec.get(k) != payload.get(k)
                for k in ("schema_version", "command", "run_id", "execution_id", "config_sha256")
            ):
                raise ValueError("strategy_bundle embedded execution_result identity mismatch")
            if str(bundle_dir) in verified_bundles_by_dir:
                raise ValueError("duplicate strategy_bundle artifact for bundle_dir")
            rebal = verified.rebalance_config
            manifest_trial_id = str(rebal.get("trial_id") or "").strip()
            manifest_synthesis_name = str(rebal.get("synthesis_name") or "").strip()
            manifest_selection_mode = str(rebal.get("selection_mode") or "").strip()
            has_manifest_top_pct = "top_pct" in rebal
            manifest_top_pct = rebal.get("top_pct")
            has_manifest_top_k = "top_k" in rebal
            manifest_top_k = rebal.get("top_k")
            if artifact.get("trial_id") is not None:
                art_trial_id = str(artifact.get("trial_id") or "").strip()
                if not art_trial_id or art_trial_id != manifest_trial_id:
                    raise ValueError(
                        "strategy_bundle artifact trial_id mismatch with manifest rebalance_config.trial_id"
                    )
            if artifact.get("synthesis_name") is not None:
                art_sname = str(artifact.get("synthesis_name") or "").strip()
                if not art_sname or art_sname != manifest_synthesis_name:
                    raise ValueError(
                        "strategy_bundle artifact synthesis_name mismatch with manifest rebalance_config.synthesis_name"
                    )
            if artifact.get("selection_mode") is not None:
                art_mode = str(artifact.get("selection_mode") or "").strip()
                if not art_mode or art_mode != manifest_selection_mode:
                    raise ValueError(
                        "strategy_bundle artifact selection_mode mismatch with manifest rebalance_config.selection_mode"
                    )
            if "top_pct" in artifact:
                if has_manifest_top_pct:
                    if not _selection_pct_matches(artifact.get("top_pct"), manifest_top_pct):
                        raise ValueError(
                            "strategy_bundle artifact top_pct mismatch with manifest rebalance_config.top_pct"
                        )
                elif artifact.get("top_pct") is not None:
                    raise ValueError(
                        "strategy_bundle artifact top_pct mismatch with manifest rebalance_config.top_pct"
                    )
            if "top_k" in artifact:
                if has_manifest_top_k:
                    if not _selection_top_k_matches(artifact.get("top_k"), manifest_top_k):
                        raise ValueError(
                            "strategy_bundle artifact top_k mismatch with manifest rebalance_config.top_k"
                        )
                elif artifact.get("top_k") is not None:
                    raise ValueError(
                        "strategy_bundle artifact top_k mismatch with manifest rebalance_config.top_k"
                    )
            if manifest_trial_id:
                if manifest_trial_id in verified_bundles_by_trial_id:
                    raise ValueError(
                        f"duplicate strategy_bundle artifact for trial_id {manifest_trial_id!r}"
                    )
                verified_bundles_by_trial_id[manifest_trial_id] = str(bundle_dir)
            verified_bundles_by_dir[str(bundle_dir)] = {
                "bundle_dir": str(bundle_dir),
                "manifest_path": str(artifact_path),
                "manifest_sha256": config_sha256(artifact_path),
                "bundle_hash": verified.bundle_hash,
                "schema_version": verified.schema_version,
                "trial_id": manifest_trial_id,
                "synthesis_name": manifest_synthesis_name,
                "selection_mode": manifest_selection_mode,
                "has_top_pct": has_manifest_top_pct,
                "top_pct": manifest_top_pct,
                "has_top_k": has_manifest_top_k,
                "top_k": manifest_top_k,
                "strategy_id": verified.strategy_id,
            }

    if payload["execution"]["status"] == "succeeded":
        expected_bundles = []
        has_list = (
            "strategy_bundles" in payload["metrics"]
            and payload["metrics"]["strategy_bundles"] is not None
        )
        raw_bundles = []
        if has_list:
            raw_bundles = payload["metrics"]["strategy_bundles"]
            if not isinstance(raw_bundles, list) or not raw_bundles:
                raise ValueError("strategy_bundles metric must be a non-empty list")
            expected_bundles.extend(raw_bundles)
        primary_sb = None
        if (
            "strategy_bundle" in payload["metrics"]
            and payload["metrics"]["strategy_bundle"] is not None
        ):
            primary_sb = payload["metrics"]["strategy_bundle"]
            if not isinstance(primary_sb, dict):
                raise ValueError("strategy_bundle metric must be a mapping")
            expected_bundles.append(primary_sb)

        for sb in expected_bundles:
            if (
                not isinstance(sb, dict)
                or not isinstance(sb.get("bundle_dir"), str)
                or not sb["bundle_dir"].strip()
                or not isinstance(sb.get("manifest_path"), str)
                or not sb["manifest_path"].strip()
                or not isinstance(sb.get("bundle_hash"), str)
                or not sb["bundle_hash"].strip()
            ):
                raise ValueError("strategy_bundle metric entry is incomplete")
            bdir = str(Path(str(sb["bundle_dir"])).resolve())
            mpath = Path(str(sb["manifest_path"])).resolve()
            if not mpath.is_relative_to(exec_dir) or not mpath.is_file():
                raise ValueError("strategy_bundle metric manifest_path missing or escapes execution directory")
            reg = verified_bundles_by_dir.get(bdir)
            if reg is None or reg["bundle_hash"] != sb["bundle_hash"]:
                raise ValueError("strategy_bundle metric does not match verified artifact")
            if str(mpath) != reg["manifest_path"] or config_sha256(mpath) != reg["manifest_sha256"]:
                raise ValueError("strategy_bundle metric manifest_path does not match verified artifact")
            if sb.get("schema_version") is not None and sb.get("schema_version") != reg["schema_version"]:
                raise ValueError("strategy_bundle metric schema_version mismatch")
            sb_trial_id = str(sb.get("trial_id") or "").strip()
            if sb.get("trial_id") is not None and not sb_trial_id:
                raise ValueError("strategy_bundle metric has empty trial_id")
            if (sb_trial_id or reg["trial_id"]) and sb_trial_id != reg["trial_id"]:
                raise ValueError(
                    "strategy_bundle metric trial_id does not match verified manifest rebalance_config.trial_id"
                )
            sb_sname = str(sb.get("synthesis_name") or "").strip()
            if sb.get("synthesis_name") is not None and not sb_sname:
                raise ValueError("strategy_bundle metric has empty synthesis_name")
            if (sb_sname or reg["synthesis_name"]) and sb_sname != reg["synthesis_name"]:
                raise ValueError(
                    "strategy_bundle metric synthesis_name does not match verified manifest"
                )
            if "selection_mode" in sb and sb.get("selection_mode") is not None:
                sb_mode = sb.get("selection_mode")
                if not isinstance(sb_mode, str) or not sb_mode.strip():
                    raise ValueError("strategy_bundle metric has empty selection_mode")
                if sb_mode.strip() != reg["selection_mode"]:
                    raise ValueError(
                        "strategy_bundle metric selection_mode does not match verified manifest"
                    )
            elif reg["selection_mode"]:
                raise ValueError(
                    "strategy_bundle metric missing selection_mode present in verified manifest"
                )
            if "top_pct" in sb:
                if reg["has_top_pct"]:
                    if not _selection_pct_matches(sb.get("top_pct"), reg["top_pct"]):
                        raise ValueError(
                            "strategy_bundle metric top_pct does not match verified manifest"
                        )
                elif sb.get("top_pct") is not None:
                    raise ValueError(
                        "strategy_bundle metric top_pct does not match verified manifest"
                    )
            elif reg["has_top_pct"] and reg["top_pct"] is not None:
                raise ValueError(
                    "strategy_bundle metric missing top_pct present in verified manifest"
                )
            if "top_k" in sb:
                if reg["has_top_k"]:
                    if not _selection_top_k_matches(sb.get("top_k"), reg["top_k"]):
                        raise ValueError(
                            "strategy_bundle metric top_k does not match verified manifest"
                        )
                elif sb.get("top_k") is not None:
                    raise ValueError(
                        "strategy_bundle metric top_k does not match verified manifest"
                    )
            elif reg["has_top_k"] and reg["top_k"] is not None and reg["selection_mode"] == "top_k":
                raise ValueError(
                    "strategy_bundle metric missing top_k present in verified manifest"
                )

        if has_list:
            seen_list_dirs = set()
            seen_list_trials = set()
            for sb in raw_bundles:
                bdir = str(Path(str(sb["bundle_dir"])).resolve())
                if bdir in seen_list_dirs:
                    raise ValueError(f"duplicate bundle_dir in strategy_bundles: {bdir!r}")
                seen_list_dirs.add(bdir)
                sb_trial_id = str(sb.get("trial_id") or "").strip()
                if sb_trial_id:
                    if sb_trial_id in seen_list_trials:
                        raise ValueError(f"duplicate trial_id in strategy_bundles: {sb_trial_id!r}")
                    seen_list_trials.add(sb_trial_id)
            if len(seen_list_dirs) != len(verified_bundles_by_dir):
                raise ValueError("strategy_bundles list does not match registered strategy_bundle artifacts")

        if has_list and primary_sb is not None:
            def _bundle_descriptor_key(sb):
                raw_pct = sb.get("top_pct")
                norm_pct = None if raw_pct is None else float(raw_pct)
                return (
                    str(Path(str(sb["bundle_dir"])).resolve()),
                    str(Path(str(sb["manifest_path"])).resolve()),
                    str(sb["bundle_hash"]),
                    str(sb.get("trial_id") or "").strip(),
                    str(sb.get("synthesis_name") or "").strip(),
                    str(sb.get("selection_mode") or "").strip(),
                    norm_pct,
                    sb.get("top_k"),
                )

            listed_keys = {_bundle_descriptor_key(sb) for sb in raw_bundles}
            primary_key = _bundle_descriptor_key(primary_sb)
            if primary_key not in listed_keys:
                raise ValueError(
                    "primary strategy_bundle metric does not match strategy_bundles candidate list"
                )
    return payload
