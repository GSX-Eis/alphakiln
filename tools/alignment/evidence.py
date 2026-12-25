"""Content-bound alignment evidence; no independent run registry."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from utils.config.loader import (
    ConfigError,
    _MAX_EXTENDS_DEPTH,
    _StrictSafeLoader,
    _deep_merge,
    _ensure_within_root,
    _format_yaml_error,
    _resolve_extend_ref,
)


def resolve_skill_scripts(
    skill_name: str,
    *,
    repo_root: Path | None = None,
    env_var: str | None = None,
) -> Path | None:
    """Resolve an alignment skill scripts directory from env override or `.agents/skills`."""
    explicit = os.environ.get(env_var) if env_var else None
    if explicit:
        candidate = Path(explicit).expanduser()
        return candidate if candidate.is_dir() else None
    base = Path.cwd() if repo_root is None else Path(repo_root)
    candidate = base / ".agents" / "skills" / skill_name / "scripts"
    return candidate if candidate.is_dir() else None


def load_skill_download_file(skill_name: str, *, env_var: str):
    """Import `download_file` from a configured skill scripts directory with clean errors."""
    if "extract_and_download" not in sys.modules:
        helpers = resolve_skill_scripts(skill_name, env_var=env_var)
        if helpers is not None and str(helpers) not in sys.path:
            sys.path.insert(0, str(helpers))
    try:
        from extract_and_download import download_file
    except ImportError as exc:
        raise RuntimeError(
            f"extract_and_download unavailable; provide .agents/skills/{skill_name}/scripts "
            f"or set {env_var}"
        ) from exc
    return download_file


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_hashes(paths) -> dict[str, str]:
    return {str(p.resolve()): digest(p) for p in sorted(set(paths)) if p.is_file()}


def intact(records: dict[str, str]) -> bool:
    return bool(records) and all(
        Path(p).is_file() and digest(Path(p)) == h for p, h in records.items()
    )


def _parse_strict_yaml_bytes(raw_bytes: bytes) -> dict[str, Any]:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"failed to read YAML file ({type(exc).__name__})") from exc
    try:
        data = yaml.load(text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(_format_yaml_error(exc)) from exc
    except (ValueError, TypeError, OverflowError, LookupError, RecursionError) as exc:
        raise ConfigError(f"invalid YAML scalar value ({type(exc).__name__})") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"YAML root must be a mapping, got {type(data).__name__}")
    return data


def _resolve_path_strict(path: str | Path, label: str) -> Path:
    try:
        return Path(path).resolve()
    except RuntimeError as exc:
        raise ConfigError(f"failed to resolve {label} ({type(exc).__name__})") from exc


def resolve_yaml_snapshot(
    path: str | Path,
    *,
    config_root: str | Path | None = None,
    max_depth: int = _MAX_EXTENDS_DEPTH,
) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """Read each YAML file once, hashing the exact bytes used to resolve ``extends``."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ConfigError(f"max_depth must be a non-negative int, got {max_depth!r}")
    file_path = _resolve_path_strict(path, "config path")
    root_dir = _resolve_path_strict(config_root, "config_root") if config_root is not None else file_path.parent
    _ensure_within_root(file_path, root_dir, "config path")
    raw_cache: dict[Path, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    deps: list[str] = []

    def visit(cur_path: Path, active: tuple[Path, ...], depth: int) -> dict[str, Any]:
        if depth > max_depth:
            raise ConfigError(f"extends depth exceeds max_depth={max_depth} at {cur_path}")
        if cur_path in active:
            raise ConfigError(f"cyclic extends detected: {' -> '.join(str(p) for p in (*active, cur_path))}")
        key = str(cur_path)
        if cur_path not in raw_cache:
            try:
                raw_bytes = cur_path.read_bytes()
            except OSError as exc:
                raise ConfigError(f"failed to read YAML file ({type(exc).__name__})") from exc
            hashes[key] = hashlib.sha256(raw_bytes).hexdigest()
            raw_cache[cur_path] = _parse_strict_yaml_bytes(raw_bytes)
        deps.append(key)
        current = copy.deepcopy(raw_cache[cur_path])
        if "extends" not in current:
            return current
        raw_extends = current.pop("extends")
        if isinstance(raw_extends, str):
            refs = [raw_extends]
        elif isinstance(raw_extends, list):
            refs = raw_extends
        else:
            raise ConfigError(f"extends must be str or list[str] in {cur_path}, got {type(raw_extends).__name__}")
        merged: dict[str, Any] = {}
        for ref in refs:
            try:
                parent = _resolve_extend_ref(ref, cur_path.parent, root_dir)
            except RuntimeError as exc:
                raise ConfigError(f"failed to resolve extends path ({type(exc).__name__})") from exc
            merged = _deep_merge(merged, visit(parent, (*active, cur_path), depth + 1))
        return _deep_merge(merged, current)

    return visit(file_path, (), 0), deps, hashes


def _config_inputs_intact(manifest: dict) -> bool:
    if "config_inputs" not in manifest:
        return True
    config_inputs = manifest["config_inputs"]
    if not isinstance(config_inputs, dict) or not config_inputs:
        return False
    sources = manifest["sources"]
    for entry in config_inputs.values():
        if not isinstance(entry, dict):
            return False
        entry_path = Path(entry["path"])
        config_root = _resolve_path_strict(entry["config_root"], "config_root")
        expected_deps = entry["deps"]
        if (
            not isinstance(expected_deps, list)
            or not expected_deps
            or not all(isinstance(dep, str) for dep in expected_deps)
        ):
            return False
        resolved_entry = _resolve_path_strict(entry_path, "config path")
        if resolved_entry.suffix.lower() in (".yaml", ".yml"):
            _, current_deps, current_hashes = resolve_yaml_snapshot(
                resolved_entry, config_root=config_root
            )
            if current_deps != expected_deps:
                return False
            if any(sources.get(dep) != h for dep, h in current_hashes.items()):
                return False
        elif expected_deps != [str(resolved_entry)] or str(resolved_entry) not in sources:
            return False
    return True


def intact_inputs(manifest: dict) -> bool:
    """Reject changed or removed source/data inputs before publishing a verdict."""
    try:
        if not intact(manifest["sources"]):
            return False
        if not _config_inputs_intact(manifest):
            return False
        versions = dict(manifest.get("data_versions", {}))
        strategy = manifest.get("strategy_data_version")
        if strategy:
            versions[strategy["path"]] = strategy
        for raw_path, expected in versions.items():
            actual = Path(raw_path).stat()
            if (actual.st_size, actual.st_mtime_ns) != (
                expected["size"],
                expected["mtime_ns"],
            ):
                return False
        return True
    except (OSError, KeyError, TypeError, ValueError):
        return False


class AlignmentSourceMissingError(ValueError):
    """ValueError carrying exact missing source paths."""

    def __init__(self, missing_paths: list[str] | tuple[str, ...]) -> None:
        self.missing_paths = tuple(missing_paths)
        super().__init__("alignment_source_missing: " + ",".join(self.missing_paths))


def input_manifest(
    repo: Path,
    factor: Path,
    factor_class: str,
    extra_paths=(),
    *,
    requirements_path: Path | None = None,
) -> dict:
    paths = {factor, *map(Path, extra_paths)}
    missing = [str(p) for p in paths if not p.is_file()]
    if requirements_path is not None and not Path(requirements_path).expanduser().is_file():
        missing.append(str(Path(requirements_path).expanduser()))
    if missing:
        raise AlignmentSourceMissingError(missing)
    paths.update(repo.glob("requirements*.txt"))
    paths.update(
        p
        for p in (repo / "pyproject.toml", repo / "uv.lock", repo / "environment.yml")
        if p.is_file()
    )
    # ponytail: conservative shared-source invalidation; use exact imports if hashing becomes material.
    pkg_root = Path(__file__).resolve().parents[2]
    roots = (repo,) if repo.resolve() == pkg_root else (repo, pkg_root)
    for base_root in roots:
        for directory in (
            "utils",
            "targets/jq_cloud",
            "targets/jq_cloud/_build",
            "tools/alignment",
            "factor_synthesis/core",
            "backtest_and_analysis",
            "factor_synthesis/vectorbt_adapter",
            "tools/agent_harness",
        ):
            paths.update((base_root / directory).glob("*.py"))
    for base_root in roots:
        for rel_cfg in (
            "config/targets/jq_cloud/api_mapping.yaml",
            "config/small_mkt_config.json",
        ):
            cfg_candidate = base_root / rel_cfg
            if cfg_candidate.is_file():
                paths.add(cfg_candidate)
    skill_dir = resolve_skill_scripts(
        "quantation-alignment",
        repo_root=repo,
        env_var="QUANTATION_ALIGNMENT_SCRIPTS",
    )
    if skill_dir is not None:
        paths.update(skill_dir.glob("*.py"))
        paths.update(skill_dir.glob("*.sh"))
    pending = [path for path in paths if path.suffix == ".py" and path.is_file()]
    seen = set()
    while pending:
        current = pending.pop().resolve()
        if current in seen:
            continue
        seen.add(current)
        paths.add(current)
        for node in ast.walk(ast.parse(current.read_bytes())):
            modules = []
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = node.module or ""
                modules = [prefix] + [prefix + "." + a.name for a in node.names]
                if node.level:
                    root = current.parent
                    for _ in range(node.level - 1):
                        root = root.parent
                else:
                    root = repo
            else:
                continue
            if isinstance(node, ast.Import):
                root = repo
            for module in modules:
                candidate = root.joinpath(*module.strip(".").split(".")).with_suffix(
                    ".py"
                )
                if not candidate.is_file():
                    candidate = (
                        root.joinpath(*module.strip(".").split(".")) / "__init__.py"
                    )
                if candidate.is_file():
                    pending.append(candidate)
    config_path = repo / "config/small_mkt_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    data = {}
    for section in ("database",):
        value = config.get(section, {}).get("duckdb_path")
        if value:
            path = Path(value)
            if not path.is_absolute():
                path = repo / path
            if path.is_file():
                stat = path.stat()
                data[str(path.resolve())] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
    sources = file_hashes(paths)
    config_inputs: dict[str, dict[str, Any]] = {}
    if requirements_path is not None:
        raw_req = Path(requirements_path).expanduser()
        resolved_req = _resolve_path_strict(raw_req, "requirements path")
        if resolved_req.suffix.lower() in (".yaml", ".yml"):
            from utils.config.schemas.factors import _infer_requirements_config_root

            req_root = _infer_requirements_config_root(raw_req, resolved_req, None)
            _, req_deps, req_hashes = resolve_yaml_snapshot(resolved_req, config_root=req_root)
            sources.update(req_hashes)
            config_inputs["requirements"] = {
                "path": str(resolved_req),
                "config_root": str(req_root),
                "deps": req_deps,
            }
        else:
            sources[str(resolved_req)] = digest(resolved_req)
            config_inputs["requirements"] = {
                "path": str(resolved_req),
                "config_root": str(resolved_req.parent),
                "deps": [str(resolved_req)],
            }
    payload = {
        "schema_version": 2,
        "factor_class": factor_class,
        "sources": sources,
        "analysis_period": config.get("analysis_period", {}),
        "pool_config": config.get(
            "dynamic_pools",
            config.get("stock_pool", config.get("dynamic_stock_pool", {})),
        ),
        "data_versions": data,
    }
    if config_inputs:
        payload["config_inputs"] = config_inputs
    payload["fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    return payload


def layer_results(stages: list[dict]) -> dict:
    layers = {
        name: {"status": "NOT_VERIFIED"}
        for name in ("inputs", "factor", "signal", "execution")
    }
    version_failure = next(
        (s for s in stages if s["name"] == "input_version" and not s["ok"]), None
    )
    if version_failure:
        layers["inputs"] = {"status": "FAIL", "reason": version_failure["reason"]}
    comparison = next((s for s in stages if s["name"] == "compare"), None)
    if comparison:
        layers["factor"] = {
            "status": "PASS" if comparison["ok"] else "FAIL",
            "reason": comparison.get("reason", ""),
            "metrics": comparison.get("metrics", {}),
        }
    return layers


def archive_previous(output: Path, fingerprint: str) -> None:
    """Move superseded working data once; never duplicate large retry directories."""
    from datetime import datetime, timezone

    manifest = output / "alignment_manifest.json"
    if not manifest.is_file():
        return
    try:
        old = json.loads(manifest.read_text()).get("fingerprint")
    except (ValueError, OSError):
        old = None
    if old == fingerprint:
        return
    destination = (
        output / "history" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    )
    destination.mkdir(parents=True)
    retained = {}
    # Move the manifest last: an interrupted archival still exposes its old
    # revision, and a retry cannot mistake mixed files for the new revision.
    for source in sorted(output.iterdir(), key=lambda path: path.name == "alignment_manifest.json"):
        if source.name == "history" or source.name.startswith("."):
            continue
        target = destination / source.name
        source.replace(target)
        retained[str(source)] = str(target)
    (destination / "retained_paths.json").write_text(
        json.dumps(retained, indent=2) + "\n"
    )
