"""Producer/consumer contract for one research subprocess invocation."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import json
import math
import numbers
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

SCHEMA_VERSION = "execution_result.v1"
CAUSAL_GATE_SCHEMA_VERSION = "causal_fast_path_gate.v2"
GATE_VERDICT_SCHEMA_VERSION = "gate_verdict.v1"
DEFAULT_TOP_K = 5
_GATE_VERDICT_STATUSES = frozenset({"passed", "rejected", "redundant", "watch", "evidence_blocked", "uncalibrated"})


def resolve_candidate_selection(*, top_pct=None, top_k=None, default_top_k=DEFAULT_TOP_K):
    """Resolve canonical (selection_mode, top_pct, top_k) with priority top_k > top_pct > default_top_k."""
    if top_k is not None:
        return "top_k", None, top_k
    if top_pct is not None:
        return "top_pct", top_pct, None
    return "top_k", None, default_top_k


def resolve_backtest_candidates(top_k_cfg, *, default_top_k=DEFAULT_TOP_K):
    """Resolve candidate selection tuples before expansion using fixed-count priority."""
    cfg = top_k_cfg if isinstance(top_k_cfg, Mapping) else {}
    top_k_raw = cfg.get("top_k")
    if top_k_raw is not None:
        return [
            resolve_candidate_selection(
                top_pct=None, top_k=top_k_raw, default_top_k=default_top_k
            )
        ]
    top_pct_raw = cfg.get("top_pct", None)
    if top_pct_raw is None:
        return [
            resolve_candidate_selection(
                top_pct=None, top_k=None, default_top_k=default_top_k
            )
        ]
    if isinstance(top_pct_raw, list):
        return [
            resolve_candidate_selection(
                top_pct=pct, top_k=None, default_top_k=default_top_k
            )
            for pct in top_pct_raw
        ]
    return [
        resolve_candidate_selection(
            top_pct=top_pct_raw, top_k=None, default_top_k=default_top_k
        )
    ]


def config_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def _json_values(value):
    if isinstance(value, dict):
        return {str(key): _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_values(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return _json_values(value.item())
    return value


_HEX_CHARS = frozenset("0123456789abcdef")


def build_backtest_trial_id(
    *,
    config_path=None,
    factor_name,
    selection_mode,
    top_pct,
    top_k,
    synthesis_name=None,
):
    """Build deterministic backtest trial_id shared by Synthesizer and Harness."""
    _ = config_path  # Kept in signature for caller compatibility; identity depends on config fields.
    payload = {
        "factor_name": factor_name,
        "selection_mode": selection_mode,
        "top_pct": top_pct,
        "top_k": top_k,
    }
    if synthesis_name:
        payload["synthesis_name"] = synthesis_name
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    selector = top_pct if selection_mode == "top_pct" else top_k
    raw = f"{factor_name}_{selection_mode}_{selector}_{digest}"
    safe = "".join(
        ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in raw
    )
    return safe.strip("._") or f"trial_{digest}"


DEFAULT_PCA_COMPONENTS = 3


def _verified_pca_window_components(
    metrics: Mapping | None,
    synthesis_name: str,
    *,
    max_components: int,
    configured_factors: set[str] | None = None,
) -> int | None:
    """Return effective PCA component count verified by fitted window evidence, or None."""
    evidence_map = metrics.get("model_evidence") if isinstance(metrics, Mapping) else None
    ev = evidence_map.get(synthesis_name) if isinstance(evidence_map, Mapping) else None
    if not isinstance(ev, Mapping) or ev.get("method") != "pca":
        return None
    windows = ev.get("windows")
    if not isinstance(windows, list) or not windows:
        return None
    window_counts: list[int] = []
    for win in windows:
        sel = win.get("selection") if isinstance(win, Mapping) else None
        if not isinstance(sel, Mapping):
            return None
        win_n, feats = sel.get("n_components"), sel.get("feature_names")
        if (
            type(win_n) is not int or not (1 <= win_n <= max_components)
            or not isinstance(feats, (list, tuple)) or not feats
            or any(not isinstance(f, str) or not f for f in feats)
            or len(set(feats)) != len(feats)
            or (configured_factors is not None and not set(feats).issubset(configured_factors))
            or win_n != min(max_components, len(feats))
        ):
            return None
        window_counts.append(win_n)
    return max(window_counts)


def expected_synthesis_items(config_payload: Mapping, *, metrics: Mapping | None = None) -> dict[tuple[str, str], str]:
    """Map each configured (method name, output factor name) to its algorithm."""
    methods = config_payload.get("synthesis_methods") or {}
    if not isinstance(methods, Mapping):
        raise ValueError("synthesis_methods must be a mapping")
    prefix = str(config_payload.get("output_settings", {}).get("composite_factor_prefix") or "").strip()
    factor_groups = config_payload.get("factor_groups")
    expected = {}
    for name, settings in methods.items():
        if not isinstance(settings, Mapping):
            raise ValueError(f"invalid synthesis configuration for {name!r}")
        method = str(settings.get("method") or "lasso").strip().lower()
        base = f"{prefix}_{name}" if prefix else name
        if method == "pca":
            count = settings["n_components"] if settings.get("n_components") is not None else DEFAULT_PCA_COMPONENTS
            if type(count) is not int or count < 1:
                raise ValueError(f"invalid PCA component count for {name!r}")
            configured_factors = None
            group_name = settings.get("factor_group")
            if isinstance(factor_groups, Mapping) and isinstance(group_name, str) and isinstance(factor_groups.get(group_name), Mapping):
                factors = factor_groups[group_name].get("factors")
                if isinstance(factors, (list, tuple)) and len(factors) > 0:
                    configured_factors = {str(f) for f in factors}
                    count = min(count, len(factors))
            evidence_count = _verified_pca_window_components(
                metrics, name, max_components=count, configured_factors=configured_factors,
            )
            if evidence_count is not None:
                count = evidence_count
            for index in range(1, count + 1):
                expected[name, f"{base}_PC{index}"] = method
        else:
            expected[name, base] = method
    return expected


def expected_backtest_trials(config_payload, *, config_path=None, metrics=None):
    """Return expected VectorBT backtest candidates for a synthesis config."""
    if not isinstance(config_payload, Mapping):
        return []
    top_k_cfg = (
        config_payload.get("performance_evaluation", {}).get("top_k_strategy", {})
    )
    if not isinstance(top_k_cfg, Mapping) or not top_k_cfg.get("enabled", False):
        return []

    candidates = resolve_backtest_candidates(top_k_cfg)
    return [
        {
            "synthesis_name": name,
            "method": method,
            "factor_name": factor_name,
            "selection_mode": mode,
            "top_pct": pct,
            "top_k": top_k,
            "trial_id": build_backtest_trial_id(
                config_path=config_path,
                factor_name=factor_name,
                selection_mode=mode,
                top_pct=pct,
                top_k=top_k,
                synthesis_name=name,
            ),
        }
        for (name, factor_name), method in expected_synthesis_items(config_payload, metrics=metrics).items()
        for mode, pct, top_k in candidates
    ]


def _selection_pct_matches(actual, expected) -> bool:
    if expected is None:
        return actual is None
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        return False
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    actual_f = float(actual)
    expected_f = float(expected)
    return (
        math.isfinite(actual_f)
        and math.isfinite(expected_f)
        and actual_f == expected_f
    )


def _selection_top_k_matches(actual, expected) -> bool:
    if expected is None:
        return actual is None
    if isinstance(expected, bool) or not isinstance(expected, int):
        return False
    if isinstance(actual, bool) or not isinstance(actual, int):
        return False
    return actual == expected


def _validate_trial_selection_fields(
    mapping,
    *,
    expected,
    context,
    require_fields=True,
    check_synthesis_name=True,
):
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{context} must be a mapping")
    if check_synthesis_name and (
        require_fields
        or "synthesis_name" in mapping
        or mapping.get("synthesis_name") is not None
    ):
        sname = mapping.get("synthesis_name")
        if (
            not isinstance(sname, str)
            or not sname.strip()
            or sname.strip() != expected["synthesis_name"]
        ):
            raise ValueError(
                f"{context} synthesis_name mismatch: expected {expected['synthesis_name']!r}, got {sname!r}"
            )
    if (
        require_fields
        or "selection_mode" in mapping
        or mapping.get("selection_mode") is not None
    ):
        mode = mapping.get("selection_mode")
        if (
            not isinstance(mode, str)
            or not mode.strip()
            or mode.strip() != expected["selection_mode"]
        ):
            raise ValueError(
                f"{context} selection_mode mismatch: expected {expected['selection_mode']!r}, got {mode!r}"
            )
    if require_fields or "top_pct" in mapping:
        if "top_pct" not in mapping or not _selection_pct_matches(
            mapping.get("top_pct"), expected["top_pct"]
        ):
            raise ValueError(
                f"{context} top_pct mismatch: expected {expected['top_pct']!r}, got {mapping.get('top_pct')!r}"
            )
    if require_fields or "top_k" in mapping:
        if "top_k" not in mapping or not _selection_top_k_matches(
            mapping.get("top_k"), expected["top_k"]
        ):
            raise ValueError(
                f"{context} top_k mismatch: expected {expected['top_k']!r}, got {mapping.get('top_k')!r}"
            )


def _is_sha256_hex(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_CHARS for ch in value)
    )


def validate_causal_gate_evidence(evidence: Mapping[str, Any]) -> None:
    """Validate structured causal gate evidence embedded in execution_result metadata."""
    # Mirrored pure schema check so keeps tools/agent_harness/causal_gate.py untouched.
    if not isinstance(evidence, Mapping):
        raise ValueError("causal_gate evidence must be a mapping")
    required = {
        "schema_version",
        "ok",
        "causal_passed",
        "status",
        "fast_path_requested",
        "fast_path_allowed",
        "resolved_mode",
        "truncation_cutoffs",
        "pit_sample_cutoffs",
        "max_abs_diff",
        "nan_mismatch_count",
        "failure_reason",
    }
    missing = sorted(required - set(evidence.keys()))
    if missing:
        raise ValueError(f"causal_gate evidence missing required fields: {missing}")
    if evidence.get("schema_version") != CAUSAL_GATE_SCHEMA_VERSION:
        raise ValueError("causal_gate schema_version mismatch")
    if not isinstance(evidence.get("ok"), bool):
        raise ValueError("causal_gate ok must be a boolean")
    causal_passed_val = evidence.get("causal_passed")
    if causal_passed_val is not None and not isinstance(causal_passed_val, bool):
        raise ValueError("causal_gate causal_passed must be a boolean or None")
    if evidence.get("status") in ("passed", "failed_rejected", "failed_fallback") and not isinstance(
        causal_passed_val, bool
    ):
        raise ValueError("causal_gate causal_passed must be a boolean when verification ran")
    for list_key in ("truncation_cutoffs", "pit_sample_cutoffs"):
        if not isinstance(evidence.get(list_key), list):
            raise ValueError(f"causal_gate {list_key} must be a list")
    if "price_scale_invariant" in evidence:
        psi = evidence.get("price_scale_invariant")
        if psi is not None and not isinstance(psi, bool):
            raise ValueError("causal_gate price_scale_invariant must be a boolean or None")
    if type(evidence.get("nan_mismatch_count")) is not int or evidence["nan_mismatch_count"] < 0:
        raise ValueError("causal_gate nan_mismatch_count must be a non-negative integer")


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _assert_finite_json_numbers(value: Any, context: str) -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, numbers.Real):
        if not _is_finite_real(value):
            raise ValueError(f"{context} must not contain NaN or Infinity")
        return
    if isinstance(value, complex):
        raise ValueError(f"{context} must not contain complex numbers")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite_json_numbers(item, f"{context}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_finite_json_numbers(item, f"{context}[{idx}]")


def validate_gate_verdict(verdict: Mapping[str, Any]) -> None:
    """Validate structured gate_verdict.v1 payload without importing evaluation modules."""
    if not isinstance(verdict, Mapping):
        raise ValueError("gate_verdict must be a mapping")
    required = {
        "schema_version",
        "gate",
        "protocol_version",
        "status",
        "reason",
        "checks",
        "statistics",
        "thresholds_applied",
        "calibration_status",
        "is_significance_test",
        "request_sha256",
    }
    missing = sorted(required - set(verdict.keys()))
    if missing:
        raise ValueError(f"gate_verdict missing required fields: {missing}")
    if verdict.get("schema_version") != GATE_VERDICT_SCHEMA_VERSION:
        raise ValueError("gate_verdict schema_version mismatch")
    for str_key in ("gate", "protocol_version", "reason", "calibration_status"):
        val = verdict.get(str_key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"gate_verdict {str_key} must be a non-empty string")
    status = verdict.get("status")
    if not isinstance(status, str) or status not in _GATE_VERDICT_STATUSES:
        raise ValueError(f"gate_verdict invalid status: {status!r}")
    if not isinstance(verdict.get("is_significance_test"), bool):
        raise ValueError("gate_verdict is_significance_test must be a boolean")
    if verdict.get("request_sha256") is not None and not _is_sha256_hex(verdict.get("request_sha256")):
        raise ValueError("gate_verdict request_sha256 must be a 64-char lowercase hex sha256 or None")

    checks = verdict.get("checks")
    if not isinstance(checks, Mapping) or not checks:
        raise ValueError("gate_verdict checks must be a non-empty mapping")
    for check_name, entry in checks.items():
        if not isinstance(check_name, str) or not check_name.strip():
            raise ValueError("gate_verdict check name must be a non-empty string")
        if not isinstance(entry, Mapping):
            raise ValueError(f"gate_verdict check {check_name!r} must be a mapping")
        check_required = {"passed", "status", "statistic", "threshold", "operator", "reason", "conventions", "details"}
        check_missing = sorted(check_required - set(entry.keys()))
        if check_missing:
            raise ValueError(f"gate_verdict check {check_name!r} missing required fields: {check_missing}")
        if not isinstance(entry.get("passed"), bool):
            raise ValueError(f"gate_verdict check {check_name!r} passed must be a boolean")
        check_status = entry.get("status")
        if not isinstance(check_status, str) or check_status not in _GATE_VERDICT_STATUSES:
            raise ValueError(f"gate_verdict check {check_name!r} has invalid status: {check_status!r}")
        stat = entry.get("statistic")
        if stat is not None and not _is_finite_real(stat):
            raise ValueError(f"gate_verdict check {check_name!r} statistic must be finite or None")
        if not _is_finite_real(entry.get("threshold")):
            raise ValueError(f"gate_verdict check {check_name!r} threshold must be a finite number")
        for ckey in ("operator", "reason"):
            cval = entry.get(ckey)
            if not isinstance(cval, str) or not cval.strip():
                raise ValueError(f"gate_verdict check {check_name!r} {ckey} must be a non-empty string")
        for map_key in ("conventions", "details"):
            if not isinstance(entry.get(map_key), Mapping):
                raise ValueError(f"gate_verdict check {check_name!r} {map_key} must be a mapping")

    if not isinstance(verdict.get("statistics"), Mapping):
        raise ValueError("gate_verdict statistics must be a mapping")
    thresholds = verdict.get("thresholds_applied")
    if not isinstance(thresholds, Mapping):
        raise ValueError("gate_verdict thresholds_applied must be a mapping")
    for thr_key, thr_val in thresholds.items():
        if not isinstance(thr_key, str) or not thr_key.strip():
            raise ValueError(f"gate_verdict thresholds_applied[{thr_key!r}] key must be a non-empty string")
        if thr_key == "min_valid_cross_sections":
            if isinstance(thr_val, bool) or not isinstance(thr_val, int) or thr_val < 1:
                raise ValueError(
                    "gate_verdict thresholds_applied['min_valid_cross_sections'] must be a positive integer (>= 1)"
                )
        elif not _is_finite_real(thr_val):
            raise ValueError(f"gate_verdict thresholds_applied[{thr_key!r}] must be a finite number")

    evidence = verdict.get("evidence")
    if evidence is not None:
        if (
            not isinstance(evidence, Mapping)
            or not isinstance(evidence.get("path"), str)
            or not evidence["path"].strip()
            or not _is_sha256_hex(evidence.get("sha256"))
        ):
            raise ValueError("gate_verdict evidence must contain non-empty path and 64-char sha256")
    _assert_finite_json_numbers(verdict, "gate_verdict")


def validate_execution_result_payload(
    payload,
    *,
    expected_identity=None,
    require_succeeded=False,
    require_identity=True,
):
    """Validate execution_result.v1 schema, run identity, and execution counters."""
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("execution result identity mismatch")
    if require_identity:
        for key in ("command", "run_id", "execution_id"):
            val = payload.get(key)
            if not isinstance(val, str) or not val.strip() or val != val.strip():
                raise ValueError(f"execution result identity mismatch: invalid {key}")
        if not _is_sha256_hex(payload.get("config_sha256")):
            raise ValueError("execution result identity mismatch: invalid config_sha256")
    if expected_identity is not None and any(
        payload.get(k) != v for k, v in expected_identity.items()
    ):
        raise ValueError("execution result identity mismatch")
    execution = payload.get("execution", {})
    if (
        not isinstance(execution, dict)
        or any(
            type(execution.get(k)) is not int or execution[k] < 0
            for k in ("expected", "completed", "failed")
        )
        or not isinstance(execution.get("errors"), list)
        or execution.get("status") not in ("succeeded", "failed")
        or not isinstance(payload.get("metrics"), dict)
        or not isinstance(payload.get("artifacts"), list)
        or execution["completed"] + execution["failed"] > execution["expected"]
    ):
        raise ValueError("invalid execution result shape")
    if require_succeeded and execution["status"] != "succeeded":
        raise ValueError("execution result status is not succeeded")
    if execution["status"] == "succeeded" and (
        execution["expected"] < 1
        or execution["expected"] != execution["completed"]
        or execution["failed"]
        or execution["errors"]
    ):
        raise ValueError("execution result claims success with incomplete work")
    causal_gate = payload["metrics"].get("causal_gate")
    if causal_gate is not None:
        validate_causal_gate_evidence(causal_gate)
    gate_verdict = payload.get("gate_verdict")
    if gate_verdict is not None:
        validate_gate_verdict(gate_verdict)
    return payload


@contextmanager
def execution_result(path, *, command, run_id, execution_id, config_path):
    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "run_id": run_id,
        "execution_id": execution_id,
        "config_sha256": config_sha256(config_path),
        "execution": {"expected": 0, "completed": 0, "failed": 0, "errors": []},
        "metrics": {},
        "artifacts": [],
    }
    try:
        yield payload
        execution = payload["execution"]
        if (execution["expected"] < 1 or execution["completed"] != execution["expected"]
                or execution["failed"] or execution["errors"]):
            raise RuntimeError("execution incomplete")
        if config_sha256(config_path) != payload["config_sha256"]:
            raise RuntimeError("config changed during execution")
        execution["status"] = "succeeded"
    except BaseException as exc:
        payload["execution"]["status"] = "failed"
        payload["execution"]["errors"].append({"item": command, "error": str(exc)})
        raise
    finally:
        if path:
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            exec_dir = destination.resolve().parent
            # Snapshot only values produced in this invocation; never read shared old files.
            for name, value in (
                ("benchmark_reports", payload["metrics"].get("benchmark_reports")),
                ("algorithm_model_evidence", payload["metrics"].get("model_evidence")),
            ):
                if value:
                    artifact = destination.parent / f"{name}.json"
                    if name == "algorithm_model_evidence":
                        value = {"version": "1.0", "syntheses": value}
                    artifact.write_text(json.dumps(_json_values(value), ensure_ascii=False,
                                                   allow_nan=False, default=str), encoding="utf-8")
                    payload["artifacts"].append({"artifact_type": name, "path": str(artifact.resolve()),
                                                 "sha256": config_sha256(artifact)})
            bundle_candidates = []
            if "strategy_bundles" in payload["metrics"] and payload["metrics"]["strategy_bundles"] is not None:
                raw_bundles = payload["metrics"]["strategy_bundles"]
                if not isinstance(raw_bundles, list) or not raw_bundles:
                    raise ValueError("strategy_bundles metric must be a non-empty list")
                bundle_candidates.extend(raw_bundles)
            if "strategy_bundle" in payload["metrics"] and payload["metrics"]["strategy_bundle"] is not None:
                primary_bundle = payload["metrics"]["strategy_bundle"]
                if not isinstance(primary_bundle, dict):
                    raise ValueError("strategy_bundle metric must be a mapping")
                bundle_candidates.append(primary_bundle)
            if payload["execution"].get("status") == "succeeded":
                seen_bundle_dirs = {}
                for sb in bundle_candidates:
                    if not (
                        isinstance(sb, dict)
                        and isinstance(sb.get("manifest_path"), str)
                        and sb["manifest_path"].strip()
                        and isinstance(sb.get("bundle_hash"), str)
                        and sb["bundle_hash"].strip()
                        and isinstance(sb.get("bundle_dir"), str)
                        and sb["bundle_dir"].strip()
                    ):
                        raise ValueError("strategy_bundle descriptor missing manifest_path, bundle_dir, or bundle_hash")
                    manifest_path = Path(str(sb["manifest_path"])).resolve()
                    bundle_dir = Path(str(sb["bundle_dir"])).resolve()
                    if not manifest_path.is_relative_to(exec_dir) or not manifest_path.is_file():
                        raise ValueError("strategy_bundle manifest must reside inside execution directory")
                    if not bundle_dir.is_relative_to(exec_dir) or bundle_dir == exec_dir or not bundle_dir.is_dir():
                        raise ValueError("strategy_bundle directory must reside inside execution directory")
                    key = str(bundle_dir)
                    pct_key = (
                        float(sb.get("top_pct"))
                        if isinstance(sb.get("top_pct"), (int, float))
                        and not isinstance(sb.get("top_pct"), bool)
                        and math.isfinite(float(sb.get("top_pct")))
                        else repr(sb.get("top_pct"))
                    )
                    descriptor_key = (
                        str(manifest_path),
                        str(sb["bundle_hash"]),
                        str(sb.get("synthesis_name") or "").strip(),
                        str(sb.get("trial_id") or "").strip(),
                        str(sb.get("selection_mode") or "").strip(),
                        pct_key,
                        repr(sb.get("top_k")),
                    )
                    if key in seen_bundle_dirs:
                        if seen_bundle_dirs[key] != descriptor_key:
                            raise ValueError("conflicting strategy_bundle descriptors for same bundle_dir")
                        continue
                    seen_bundle_dirs[key] = descriptor_key
                    entry = {
                        "artifact_type": "strategy_bundle",
                        "path": str(manifest_path),
                        "sha256": config_sha256(manifest_path),
                        "bundle_dir": key,
                        "bundle_hash": str(sb["bundle_hash"]),
                        "schema_version": str(sb.get("schema_version", "strategy_bundle.v1")),
                    }
                    if sb.get("strategy_id"):
                        entry["strategy_id"] = str(sb["strategy_id"])
                    if sb.get("trial_id"):
                        entry["trial_id"] = str(sb["trial_id"])
                    if sb.get("synthesis_name"):
                        entry["synthesis_name"] = str(sb["synthesis_name"])
                    if sb.get("selection_mode"):
                        entry["selection_mode"] = str(sb["selection_mode"])
                    if "top_pct" in sb:
                        entry["top_pct"] = sb["top_pct"]
                    if "top_k" in sb:
                        entry["top_k"] = sb["top_k"]
                    payload["artifacts"].append(entry)
            encoded = json.dumps(_json_values(payload), ensure_ascii=False, indent=2,
                                 allow_nan=False, default=str) + "\n"
            staged = NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent,
                prefix=".execution-result-", suffix=".tmp", delete=False,
            )
            temporary = Path(staged.name)
            try:
                with staged:
                    staged.write(encoded)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
