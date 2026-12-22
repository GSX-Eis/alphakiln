"""Strict YAML loading, declarative ``extends`` resolution, and canonical hashing."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
from typing import Any, Generic, TypeVar

from pydantic import BaseModel
import yaml
from yaml.constructor import ConstructorError

T = TypeVar("T", bound=BaseModel)

_TIMESTAMP_TAG = "tag:yaml.org,2002:timestamp"
_SCI_FLOAT_RE = re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9][0-9_]*)[eE][-+]?[0-9]+\Z")
_SURROGATE_PAIR_RE = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")
_MAX_EXTENDS_DEPTH = 8


class ConfigError(ValueError):
    """Raised when a YAML configuration violates strict loading or resolution rules."""

    def __init__(self, message: str, *, path: Path | None = None) -> None:
        super().__init__(message)
        self.path = path


class _StrictSafeLoader(yaml.SafeLoader):
    """SafeLoader rejecting duplicate keys, non-finite floats, and implicit timestamps."""


_StrictSafeLoader.yaml_implicit_resolvers = {
    ch: [(tag, regex) for tag, regex in resolvers if tag != _TIMESTAMP_TAG]
    for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_StrictSafeLoader.yaml_constructors = yaml.SafeLoader.yaml_constructors.copy()


_SAFE_CONSTRUCTOR_MESSAGES: frozenset[str] = frozenset({
    "duplicate key",
    "unhashable key",
    "non-finite float value is not allowed",
    "explicit timestamp tags are not allowed",
})


def _format_yaml_error(exc: yaml.YAMLError) -> str:
    """Format YAML errors with position metadata only, never echoing raw source lines."""
    if isinstance(exc, ConstructorError) and exc.problem in _SAFE_CONSTRUCTOR_MESSAGES:
        detail = exc.problem
    else:
        detail = f"invalid YAML ({type(exc).__name__})"
    mark = getattr(exc, "problem_mark", None)
    if mark is not None:
        return f"{detail} at line {mark.line + 1}, column {mark.column + 1}"
    return detail


def _reject_timestamp(loader: _StrictSafeLoader, node: yaml.Node) -> Any:
    raise ConstructorError(None, None, "explicit timestamp tags are not allowed", node.start_mark)


def _construct_finite_float(loader: _StrictSafeLoader, node: yaml.ScalarNode) -> float:
    value = yaml.SafeLoader.construct_yaml_float(loader, node)
    if not math.isfinite(value):
        raise ConstructorError(None, None, "non-finite float value is not allowed", node.start_mark)
    return value


def _decode_surrogate_pair(match: re.Match[str]) -> str:
    pair = match.group(0)
    return chr(0x10000 + ((ord(pair[0]) - 0xD800) << 10) + (ord(pair[1]) - 0xDC00))


def _construct_strict_str(loader: _StrictSafeLoader, node: yaml.ScalarNode) -> str:
    value = yaml.SafeLoader.construct_yaml_str(loader, node)
    # PyYAML decodes each \uXXXX independently instead of combining JSON UTF-16 surrogate pairs.
    if node.style == '"' and _SURROGATE_PAIR_RE.search(value):
        return _SURROGATE_PAIR_RE.sub(_decode_surrogate_pair, value)
    return value


def _construct_strict_mapping(loader: _StrictSafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    # Inspect raw pairs before flattening so duplicate keys (incl. `<<`) fail fast.
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            exists = key in mapping
        except TypeError as exc:
            raise ConstructorError("while constructing a mapping", node.start_mark, "unhashable key", key_node.start_mark) from exc
        if exists:
            raise ConstructorError("while constructing a mapping", node.start_mark, "duplicate key", key_node.start_mark)
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_implicit_resolver("tag:yaml.org,2002:float", _SCI_FLOAT_RE, list("+-0123456789."))
_StrictSafeLoader.add_constructor(_TIMESTAMP_TAG, _reject_timestamp)
_StrictSafeLoader.add_constructor("tag:yaml.org,2002:float", _construct_finite_float)
_StrictSafeLoader.add_constructor("tag:yaml.org,2002:str", _construct_strict_str)
_StrictSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_strict_mapping)


@dataclass(frozen=True)
class LoadedConfig(Generic[T]):
    """Validated config paired with its resolved dictionary and canonical SHA-256."""

    path: Path
    data: T
    raw: dict[str, Any]
    sha256: str


def _ensure_within_root(target: Path, root_dir: Path, label: str) -> None:
    if not target.is_relative_to(root_dir):
        raise ConfigError(f"{label} escapes config_root")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_extend_ref(ref: str, current_dir: Path, root_dir: Path, *, path_auditor: Callable[[Path, str], Path] | None = None) -> Path:
    if not isinstance(ref, str) or not ref.strip():
        raise ConfigError("extends entry must be a non-empty string")
    if "\x00" in ref:
        raise ConfigError("extends entry contains NUL byte")
    if Path(ref).is_absolute() or PureWindowsPath(ref).is_absolute() or ref.startswith(("/", "\\")):
        raise ConfigError("extends entry must be a relative path")
    for base in (current_dir, root_dir):
        cand = base / ref
        if path_auditor is not None:
            if cand.exists() or cand.is_symlink():
                target = path_auditor(cand, "extends target")
                _ensure_within_root(target, root_dir, "extends target")
                return target
            continue
        target = cand.resolve()
        _ensure_within_root(target, root_dir, "extends target")
        if target.is_file():
            return target
    raise ConfigError("extends target not found")


def load_yaml_text(text: str) -> dict[str, Any]:
    """Parse strict YAML text and require a top-level mapping."""
    try:
        data = yaml.load(text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(_format_yaml_error(exc)) from None
    except (ValueError, TypeError, OverflowError, LookupError, RecursionError) as exc:
        raise ConfigError(f"invalid YAML scalar value ({type(exc).__name__})") from None
    if not isinstance(data, dict):
        raise ConfigError(f"YAML root must be a mapping, got {type(data).__name__}")
    return data


def _read_yaml_bytes(file_path: Path) -> bytes:
    try:
        return file_path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"failed to read YAML file ({type(exc).__name__})", path=file_path) from exc


def load_yaml_raw(path: str | Path) -> dict[str, Any]:
    """Load a single YAML file strictly and require a top-level mapping."""
    file_path = Path(path)
    try:
        text = _read_yaml_bytes(file_path).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"failed to read YAML file ({type(exc).__name__})", path=file_path) from exc
    return load_yaml_text(text)


def _resolve_yaml_trace(
    path: str | Path,
    *,
    config_root: str | Path | None = None,
    max_depth: int = _MAX_EXTENDS_DEPTH,
    path_auditor: Callable[[Path, str], Path] | None = None,
    leaf_parsed: Mapping[str, Any] | None = None,
    leaf_bytes: bytes | None = None,
) -> tuple[dict[str, Any], dict[Path, str], tuple[tuple[Path, Path, str, Path], ...]]:
    """Resolve YAML ``extends`` reading each unique file once, returning data, digests, and edge trace."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ConfigError(f"max_depth must be a non-negative int, got {max_depth!r}")
    raw_path = Path(path)
    file_path = path_auditor(raw_path, "config path") if path_auditor is not None else raw_path.resolve()
    root_dir = Path(config_root).resolve() if config_root is not None else file_path.parent
    _ensure_within_root(file_path, root_dir, "config path")
    raw_cache: dict[Path, dict[str, Any]] = {}
    sources: dict[Path, str] = {}
    edges: list[tuple[Path, Path, str, Path]] = []
    if leaf_parsed is not None:
        raw_cache[file_path] = copy.deepcopy(dict(leaf_parsed))
        if leaf_bytes is not None:
            sources[file_path] = hashlib.sha256(leaf_bytes).hexdigest()

    def visit(cur_path: Path, active: tuple[Path, ...], depth: int) -> dict[str, Any]:
        if depth > max_depth:
            raise ConfigError(f"extends depth exceeds max_depth={max_depth} at {cur_path}")
        if cur_path in active:
            raise ConfigError(f"cyclic extends detected: {' -> '.join(str(p) for p in (*active, cur_path))}")
        if cur_path not in raw_cache:
            raw_bytes = _read_yaml_bytes(cur_path)
            sources[cur_path] = hashlib.sha256(raw_bytes).hexdigest()
            try:
                raw_cache[cur_path] = load_yaml_text(raw_bytes.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise ConfigError(f"failed to read YAML file ({type(exc).__name__})", path=cur_path) from exc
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
            parent = _resolve_extend_ref(ref, cur_path.parent, root_dir, path_auditor=path_auditor)
            edges.append((cur_path.parent, root_dir, ref, parent))
            merged = _deep_merge(merged, visit(parent, (*active, cur_path), depth + 1))
        return _deep_merge(merged, current)

    return visit(file_path, (), 0), sources, tuple(dict.fromkeys(edges))


def resolve_yaml_from_parsed(
    path: str | Path,
    parsed: Mapping[str, Any],
    *,
    raw_bytes: bytes | None = None,
    config_root: str | Path | None = None,
    max_depth: int = _MAX_EXTENDS_DEPTH,
) -> dict[str, Any]:
    """Resolve YAML ``extends`` from an already-parsed leaf mapping using one shared read cache."""
    if not isinstance(parsed, Mapping):
        raise ConfigError(f"YAML root must be a mapping, got {type(parsed).__name__}")
    data, _, _ = _resolve_yaml_trace(
        path, config_root=config_root, max_depth=max_depth,
        leaf_parsed=parsed, leaf_bytes=raw_bytes,
    )
    return data


def resolve_yaml_with_sources(
    path: str | Path,
    *,
    config_root: str | Path | None = None,
    max_depth: int = _MAX_EXTENDS_DEPTH,
    path_auditor: Callable[[Path, str], Path] | None = None,
) -> tuple[dict[str, Any], dict[Path, str]]:
    """Resolve a YAML mapping with ``extends`` and return ``(data, {source_path: raw_sha256})``."""
    data, sources, _ = _resolve_yaml_trace(path, config_root=config_root, max_depth=max_depth, path_auditor=path_auditor)
    return data, sources


def resolve_yaml_dict(
    path: str | Path,
    *,
    config_root: str | Path | None = None,
    max_depth: int = _MAX_EXTENDS_DEPTH,
    path_auditor: Callable[[Path, str], Path] | None = None,
) -> dict[str, Any]:
    """Load a YAML mapping and recursively resolve declarative ``extends`` chains."""
    data, _ = resolve_yaml_with_sources(path, config_root=config_root, max_depth=max_depth, path_auditor=path_auditor)
    return data


def canonical_hash(payload: Mapping[str, Any]) -> str:
    """Return deterministic 64-char lowercase SHA-256 of a canonical JSON mapping."""
    if not isinstance(payload, Mapping):
        raise ConfigError(f"canonical_hash expects a mapping, got {type(payload).__name__}")
    try:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ConfigError(f"payload is not canonical JSON serializable ({type(exc).__name__})") from None
    return hashlib.sha256(encoded).hexdigest()


def load_config(path: str | Path, schema: type[T], *, config_root: str | Path | None = None, max_depth: int = _MAX_EXTENDS_DEPTH) -> LoadedConfig[T]:
    """Resolve a YAML config, validate against ``schema``, and attach its canonical SHA-256."""
    resolved_path = Path(path).resolve()
    resolved = resolve_yaml_dict(resolved_path, config_root=config_root, max_depth=max_depth)
    return LoadedConfig(path=resolved_path, data=schema.model_validate(resolved), raw=resolved, sha256=canonical_hash(resolved))
