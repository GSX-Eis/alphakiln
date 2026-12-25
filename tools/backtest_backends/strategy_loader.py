"""Shared whitelisted external/built-in strategy loader and security policy."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import errno, hashlib, importlib.machinery, importlib.util, json, keyword, os, stat, sys
from pathlib import Path, PurePosixPath
from typing import Any

from tools.backtest_backends.registry import BacktestBackendError
from utils.protected_paths import check_raw_parent_symlinks, is_forbidden_exact_root

OPERATOR_STRATEGY_ROOTS_ENV = "ALPHAKILN_STRATEGY_ROOTS"
REDACTED_STRATEGY_PARAMS = "<redacted:strategy_params>"

_EXTERNAL_STRATEGIES_DISABLED: ContextVar[bool] = ContextVar("_EXTERNAL_STRATEGIES_DISABLED", default=False)
_PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF: bool = False


def lock_external_strategies_disabled() -> None:
    """Permanently disable external strategy loading for the lifetime of this process."""
    global _PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF
    _PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF = True


@contextmanager
def disable_external_strategy_loading() -> Iterator[None]:
    """Hard-disable external strategy loading for low-trust entrypoints (e.g. MCP worker)."""
    token = _EXTERNAL_STRATEGIES_DISABLED.set(True)
    try:
        yield
    finally:
        _EXTERNAL_STRATEGIES_DISABLED.reset(token)


def external_strategy_loading_allowed() -> bool:
    """Return True iff external strategy loading is allowed in the current execution context."""
    return not _PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF and not _EXTERNAL_STRATEGIES_DISABLED.get()


@dataclass(frozen=True)
class ResolvedStrategy:
    strategy_ref: str
    class_name: str
    source_path: Path
    source_sha256: str
    params_path: Path | None = None
    params_sha256: str | None = None
    source_bytes: bytes = field(default=b"", repr=False, compare=False)
    params_bytes: bytes | None = field(default=None, repr=False, compare=False)
    is_external: bool = False


def _bad_ident(name: str) -> bool:
    return not name or not name.isascii() or not name.isidentifier() or keyword.iskeyword(name)


def _is_windows_drive_py(text: str) -> bool:
    return len(text) >= 4 and text[0].isalpha() and text[1] == ":" and text[2] in ("/", "\\") and text.endswith(".py")


def redact_strategy_ref(raw: Any) -> str:
    """Return a public-safe strategy_ref string with no host directory paths."""
    text = str(raw)
    if "/" not in text and "\\" not in text and not text.startswith("~"):
        return text
    left, sep, right = text.rpartition(":")
    if sep and right and not _is_windows_drive_py(text):
        stem = PurePosixPath(left.replace("\\", "/")).name or "<redacted>"
        return f"<redacted>/{stem}:{right}"
    return "<redacted:strategy_ref>"


def _expand_checked(raw: Any, label: str) -> Path:
    if not isinstance(raw, (str, os.PathLike)):
        raise BacktestBackendError(f"Invalid {label} path")
    text = os.fspath(raw)
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise BacktestBackendError(f"Invalid {label} path")
    try:
        return Path(text).expanduser()
    except (OSError, RuntimeError) as exc:
        raise BacktestBackendError(f"Invalid {label} path: {exc}") from exc


def _check_parent_symlinks(abs_raw: Path, *, label: str) -> None:
    try:
        check_raw_parent_symlinks(abs_raw, label=label)
    except ValueError as exc:
        raise BacktestBackendError(f"{label} symlink not allowed") from exc


def _validate_strategy_root(raw: Any, *, label: str) -> Path:
    expanded = _expand_checked(raw, label)
    if ".." in expanded.parts:
        raise BacktestBackendError(f"{label} must not contain '..'")
    abs_raw = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    if is_forbidden_exact_root(abs_raw):
        raise BacktestBackendError(f"{label} must not target filesystem or volume root")
    _check_parent_symlinks(abs_raw, label=label)
    try:
        resolved = abs_raw.resolve()
    except (OSError, RuntimeError) as exc:
        raise BacktestBackendError(f"{label} cannot be resolved safely: {exc}") from exc
    if is_forbidden_exact_root(resolved):
        raise BacktestBackendError(f"{label} must not target filesystem or volume root")
    if resolved.is_symlink() or not resolved.is_dir():
        raise BacktestBackendError(f"{label} must be an existing non-symlink directory")
    return resolved


def parse_operator_strategy_roots(env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Parse and validate operator-authorized external strategy roots from ALPHAKILN_STRATEGY_ROOTS."""
    raw_val = (os.environ if env is None else env).get(OPERATOR_STRATEGY_ROOTS_ENV, "")
    if not raw_val or not raw_val.strip():
        return ()
    return tuple(dict.fromkeys(
        _validate_strategy_root(entry.strip(), label=OPERATOR_STRATEGY_ROOTS_ENV)
        for entry in raw_val.split(os.pathsep) if entry.strip()
    ))


def resolve_allowed_strategy_roots(
    config_roots: Any = None, *, allow_external: bool = True, env: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Compute effective external strategy roots (operator env authorizes; task config may only narrow)."""
    external_enabled = allow_external and external_strategy_loading_allowed()
    if config_roots is None:
        return parse_operator_strategy_roots(env=env) if external_enabled else ()
    if isinstance(config_roots, (str, bytes, bytearray)) or not isinstance(config_roots, Sequence):
        raise BacktestBackendError("backtest.allowed_strategy_roots must be a list of directory paths")
    if len(config_roots) == 0:
        return ()
    if not external_enabled:
        raise BacktestBackendError(
            "External strategy loading is disabled in this entrypoint; backtest.allowed_strategy_roots is not permitted"
        )
    operator_roots = parse_operator_strategy_roots(env=env)
    if not operator_roots:
        raise BacktestBackendError(
            f"backtest.allowed_strategy_roots cannot expand permissions without {OPERATOR_STRATEGY_ROOTS_ENV}"
        )
    narrowed: list[Path] = []
    for item in config_roots:
        cfg_root = _validate_strategy_root(item, label="backtest.allowed_strategy_roots")
        if not any(cfg_root == op or cfg_root.is_relative_to(op) for op in operator_roots):
            raise BacktestBackendError(
                f"backtest.allowed_strategy_roots entry is outside operator-authorized {OPERATOR_STRATEGY_ROOTS_ENV}"
            )
        narrowed.append(cfg_root)
    return tuple(dict.fromkeys(narrowed))


def _read_regular_file_bytes(path: Path, *, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise BacktestBackendError(f"{label} symlink not allowed: {path.name}") from exc
        raise BacktestBackendError(f"{label} cannot be opened safely: {path.name}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise BacktestBackendError(f"{label} must be a regular file: {path.name}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _split_strategy_ref(strategy_ref: Any) -> tuple[str, str]:
    redacted = redact_strategy_ref(strategy_ref)
    if not isinstance(strategy_ref, str) or not strategy_ref or "\x00" in strategy_ref:
        raise BacktestBackendError(f"Invalid strategy_ref {redacted!r}; expected '<module>:<Class>'")
    left, sep, cls_name = strategy_ref.rpartition(":")
    if not sep or not left or not cls_name or (":" in left and not _is_windows_drive_py(left)):
        raise BacktestBackendError(f"Invalid strategy_ref {redacted!r}; expected '<module>:<Class>'")
    if _bad_ident(cls_name):
        raise BacktestBackendError(f"Invalid strategy_ref identifier: {redacted!r}")
    return left, cls_name


def _logical_strategy_ref(resolved: Path, matched_root: Path, cls_name: str) -> str:
    rel = resolved.relative_to(matched_root)
    stem_parts = (*rel.parts[:-1], rel.stem)
    return f"{'.'.join(stem_parts)}:{cls_name}" if all(not _bad_ident(p) for p in stem_parts) else f"{rel.as_posix()}:{cls_name}"


def _walk_checked_relative(root: Path, rel_parts: Sequence[str], *, label: str) -> Path | None:
    cur = root
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise BacktestBackendError(f"{label} symlink not allowed: {part}")
    resolved = cur.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise BacktestBackendError(f"{label} escapes strategies directory")
    return resolved if resolved.is_file() else None


def _resolve_relative_parts(
    builtin_res: Path, ext_roots: Sequence[Path], rel_parts: Sequence[str], *, external_enabled: bool, ref_display: str,
) -> tuple[Path, Path, bool]:
    if (cand := _walk_checked_relative(builtin_res, rel_parts, label="strategy_ref")) is not None:
        return cand, builtin_res, False
    matches = [(c, r) for r in ext_roots if (c := _walk_checked_relative(r, rel_parts, label="strategy_ref")) is not None]
    if len(matches) > 1:
        raise BacktestBackendError(f"Ambiguous strategy_ref matched multiple allowed strategy roots: {ref_display!r}")
    if len(matches) == 1:
        return matches[0][0], matches[0][1], True
    suffix = " (external strategy loading is disabled)" if not external_enabled else ""
    raise BacktestBackendError(f"strategy_ref module not found inside strategies directory{suffix}: {ref_display!r}")


def _resolve_params(strategy_params: Any) -> tuple[Path | None, str | None, bytes | None]:
    if strategy_params is None or not str(strategy_params).strip():
        return None, None, None
    expanded = _expand_checked(strategy_params, "strategy_params")
    if ".." in expanded.parts:
        raise BacktestBackendError("strategy_params must not contain '..'")
    abs_raw = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    _check_parent_symlinks(abs_raw, label="strategy_params")
    if abs_raw.is_symlink() or not abs_raw.is_file():
        raise BacktestBackendError(f"strategy_params must be an existing non-symlink file: {abs_raw.name}")
    resolved = abs_raw.resolve()
    raw_bytes = _read_regular_file_bytes(resolved, label="strategy_params")
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON root must be an object")
        json.dumps(parsed, allow_nan=False)
    except (UnicodeDecodeError, ValueError) as exc:
        raise BacktestBackendError(f"strategy_params invalid JSON: {exc}") from exc
    return resolved, hashlib.sha256(raw_bytes).hexdigest(), raw_bytes


def resolve_strategy(
    strategy_ref: Any, strategy_params: Any = None, *, builtin_dir: Path, builtin_pkg_prefix: str = "",
    allowed_strategy_roots: Any = None, allow_external: bool = True, env: Mapping[str, str] | None = None,
) -> ResolvedStrategy:
    """Resolve, authorize, and hash a built-in or whitelisted external strategy and optional params."""
    target_raw, cls_name = _split_strategy_ref(strategy_ref)
    ref_display = redact_strategy_ref(strategy_ref)
    external_enabled = allow_external and external_strategy_loading_allowed()
    ext_roots = resolve_allowed_strategy_roots(allowed_strategy_roots, allow_external=allow_external, env=env)
    builtin_res = _validate_strategy_root(builtin_dir, label="Strategies directory")

    if target_raw.endswith(".py"):
        expanded = _expand_checked(target_raw, "strategy_ref")
        if ".." in expanded.parts:
            raise BacktestBackendError(f"strategy_ref module escapes strategies directory: {ref_display!r}")
        if expanded.is_absolute():
            _check_parent_symlinks(expanded, label="strategy_ref")
            resolved = expanded.resolve(strict=False)
            if resolved.is_relative_to(builtin_res):
                matched_root, is_external = builtin_res, False
            else:
                matching = [r for r in ext_roots if resolved.is_relative_to(r)]
                if not matching:
                    msg = (
                        "External strategy loading is disabled in this entrypoint" if not external_enabled
                        else f"strategy_ref module escapes strategies directory (outside allowed strategy roots): {ref_display!r}"
                    )
                    raise BacktestBackendError(msg)
                matched_root, is_external = max(matching, key=lambda r: len(r.parts)), True
            if not resolved.is_file():
                raise BacktestBackendError(f"strategy_ref module not found inside strategies directory: {ref_display!r}")
            matched_path = resolved
        else:
            matched_path, matched_root, is_external = _resolve_relative_parts(
                builtin_res, ext_roots, expanded.parts, external_enabled=external_enabled, ref_display=ref_display,
            )
    else:
        builtin_only = bool(builtin_pkg_prefix and target_raw.startswith(builtin_pkg_prefix))
        mod_raw = target_raw[len(builtin_pkg_prefix) :] if builtin_only else target_raw
        if not mod_raw or "/" in mod_raw or "\\" in mod_raw or ".." in mod_raw:
            raise BacktestBackendError(f"strategy_ref module escapes strategies directory: {ref_display!r}")
        parts = mod_raw.split(".")
        if any(_bad_ident(p) for p in parts):
            raise BacktestBackendError(f"Invalid strategy_ref identifier: {ref_display!r}")
        matched_path, matched_root, is_external = _resolve_relative_parts(
            builtin_res, () if builtin_only else ext_roots, (*parts[:-1], f"{parts[-1]}.py"),
            external_enabled=external_enabled, ref_display=ref_display,
        )

    src_bytes = _read_regular_file_bytes(matched_path, label="strategy_ref")
    params_path, params_sha, params_bytes = _resolve_params(strategy_params)
    return ResolvedStrategy(
        strategy_ref=_logical_strategy_ref(matched_path, matched_root, cls_name),
        class_name=cls_name,
        source_path=matched_path,
        source_sha256=hashlib.sha256(src_bytes).hexdigest(),
        params_path=params_path,
        params_sha256=params_sha,
        source_bytes=src_bytes,
        params_bytes=params_bytes,
        is_external=is_external,
    )


def candidate_strategy_source_path(
    strategy_ref: Any, *, builtin_dir: Path, builtin_pkg_prefix: str = "", allowed_strategy_roots: Any = None,
) -> Path | None:
    """Best-effort read-only source path lookup for pre-validation output-protection registration."""
    try:
        return resolve_strategy(
            strategy_ref, None, builtin_dir=builtin_dir, builtin_pkg_prefix=builtin_pkg_prefix,
            allowed_strategy_roots=allowed_strategy_roots,
        ).source_path
    except (BacktestBackendError, ValueError, OSError):
        pass
    if isinstance(strategy_ref, str) and strategy_ref and "\x00" not in strategy_ref:
        left, sep, _ = strategy_ref.rpartition(":")
        if sep and left.endswith(".py"):
            try:
                cand = Path(left).expanduser()
                if ".." not in cand.parts and (cand.exists() or cand.is_symlink()):
                    return cand.resolve()
            except (OSError, RuntimeError):
                return None
    return None


def _verify_bytes_sha256(data: bytes, recorded: str | None, expected: str | None, label: str) -> str:
    actual = hashlib.sha256(data).hexdigest()
    for target in (recorded, expected):
        if target is not None and actual != target:
            raise BacktestBackendError(f"{label} mismatch: expected {target!r}, got {actual!r}")
    return actual


class _VerifiedBytesLoader(importlib.machinery.SourceFileLoader):
    """Execute only the pre-validated source bytes without re-reading disk or stale bytecode."""

    def __init__(self, fullname: str, path: str, source_bytes: bytes) -> None:
        super().__init__(fullname, path)
        self._source_bytes = source_bytes

    def get_data(self, path: str) -> bytes:
        return self._source_bytes

    def get_code(self, fullname: str) -> Any:
        return compile(self._source_bytes, self.path, "exec", dont_inherit=True)


def load_strategy_class(
    resolved: ResolvedStrategy, *, expected_sha256: str | None = None, base_class: type | None = None,
) -> type:
    """Load the strategy class strictly from verified bytes via importlib.util.spec_from_file_location."""
    actual_sha = _verify_bytes_sha256(
        resolved.source_bytes, resolved.source_sha256, expected_sha256, "strategy_source_sha256"
    )
    mod_name = f"_alphakiln_strategy_{actual_sha[:16]}"
    logical_path = resolved.source_path.name if resolved.is_external else str(resolved.source_path)
    spec = importlib.util.spec_from_file_location(
        mod_name, logical_path, loader=_VerifiedBytesLoader(mod_name, logical_path, resolved.source_bytes)
    )
    if spec is None or spec.loader is None:
        raise BacktestBackendError(f"Unable to construct module spec for strategy {resolved.strategy_ref!r}")
    module = importlib.util.module_from_spec(spec)
    prev_mod, succeeded = sys.modules.get(mod_name), False
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
        succeeded = True
    finally:
        if not succeeded:
            if prev_mod is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev_mod
    cls = getattr(module, resolved.class_name, None)
    if not isinstance(cls, type):
        raise BacktestBackendError(f"Strategy class {resolved.class_name!r} not found in {resolved.strategy_ref!r}")
    if base_class is not None and not issubclass(cls, base_class):
        raise BacktestBackendError(f"Strategy class {resolved.class_name!r} must inherit from {base_class.__name__}")
    return cls


def load_strategy_params(resolved: ResolvedStrategy, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Decode verified strategy_params bytes, ensuring exact SHA-256 identity."""
    if resolved.params_bytes is None:
        if expected_sha256 is not None or resolved.params_sha256 is not None:
            raise BacktestBackendError("strategy_params_sha256 provided without verified strategy_params bytes")
        return {}
    _verify_bytes_sha256(resolved.params_bytes, resolved.params_sha256, expected_sha256, "strategy_params_sha256")
    parsed = json.loads(resolved.params_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise BacktestBackendError("strategy_params JSON root must be an object")
    return parsed
