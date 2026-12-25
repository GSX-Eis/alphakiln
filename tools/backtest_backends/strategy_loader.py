"""Shared whitelisted external/built-in strategy loader and security policy."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import errno, hashlib, importlib.machinery, importlib.util, json, keyword, os, stat, sys
from pathlib import Path, PurePosixPath
from typing import Any

from tools.backtest_backends.registry import BacktestBackendError
from utils.protected_paths import is_forbidden_exact_root, is_link_stat, pin_directory_path, supports_anchored_dir_fd

OPERATOR_STRATEGY_ROOTS_ENV = "ALPHAKILN_STRATEGY_ROOTS"
REDACTED_STRATEGY_PARAMS = "<redacted:strategy_params>"
REDACTED_STRATEGY_PATH = "<redacted:strategy_path>"
_DARWIN_SYSTEM_ALIASES: frozenset[str] = frozenset({"var", "tmp", "etc"})

_EXTERNAL_STRATEGIES_DISABLED: ContextVar[bool] = ContextVar("_EXTERNAL_STRATEGIES_DISABLED", default=False)
_PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF: bool = False


def lock_external_strategies_disabled() -> None:
    """Permanently disable external strategy loading for the lifetime of this process."""
    global _PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF
    _PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF = True


@contextmanager
def disable_external_strategy_loading() -> Iterator[None]:
    """Hard-disable external strategy loading for low-trust entrypoints (e.g. MCP worker)."""
    tok = _EXTERNAL_STRATEGIES_DISABLED.set(True)
    try:
        yield
    finally:
        _EXTERNAL_STRATEGIES_DISABLED.reset(tok)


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
        return f"<redacted>/{PurePosixPath(left.replace(chr(92), '/')).name or '<redacted>'}:{right}"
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


def _normalize_raw_path(raw: Any, *, label: str, forbid_exact_root: bool = True) -> Path:
    """Pure lexical normalization with static macOS system-alias mapping (zero Path.resolve)."""
    expanded = _expand_checked(raw, label)
    if ".." in expanded.parts:
        raise BacktestBackendError(f"{label} must not contain '..'")
    joined = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    if ".." in joined.parts or not joined.anchor:
        raise BacktestBackendError(f"{label} must not contain '..'")
    clean_parts = tuple(p for p in joined.parts[1:] if p and p != ".")
    lex_path = Path(joined.anchor, *clean_parts)
    if forbid_exact_root and is_forbidden_exact_root(lex_path):
        raise BacktestBackendError(f"{label} must not target filesystem or volume root")
    if (
        sys.platform == "darwin"
        and lex_path.anchor == "/"
        and clean_parts
        and clean_parts[0] in _DARWIN_SYSTEM_ALIASES
    ):
        lex_path = Path("/", "private", *clean_parts)
        if forbid_exact_root and is_forbidden_exact_root(lex_path):
            raise BacktestBackendError(f"{label} must not target filesystem or volume root")
    return lex_path


def _fstat_id(fd: int) -> tuple[int, int]:
    st = os.fstat(fd)
    return (st.st_dev, st.st_ino)


def _is_symlink_at(dir_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _walk_dir_fd(base_fd: int, parts: Sequence[str], *, label: str) -> int:
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cur_fd, ok = os.dup(base_fd), False
    try:
        for part in parts:
            try:
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP or (exc.errno == errno.ENOTDIR and _is_symlink_at(cur_fd, part)):
                    raise BacktestBackendError(f"{label} symlink not allowed: {part}") from exc
                raise BacktestBackendError(f"{label} must be an existing non-symlink directory") from exc
            os.close(cur_fd)
            cur_fd = next_fd
        ok = True
        return cur_fd
    finally:
        if not ok:
            os.close(cur_fd)


def _lstat_dir_id(path: Path, *, label: str) -> tuple[int, int]:
    try: st = os.lstat(path)
    except OSError as exc: raise BacktestBackendError(f"{label} must be an existing non-symlink directory") from exc
    if is_link_stat(st): raise BacktestBackendError(f"{label} symlink not allowed: {path.name}")
    if not stat.S_ISDIR(st.st_mode): raise BacktestBackendError(f"{label} must be an existing non-symlink directory")
    return (st.st_dev, st.st_ino)


def _verify_dir_path_no_symlinks(norm: Path, *, label: str, start_path: Path | None = None) -> tuple[int, int]:
    """Walk *norm* lexically with ``os.lstat``, rejecting symlinks/reparse junctions without ``Path.resolve()``."""
    if start_path is None:
        cur = Path(norm.anchor)
        try: ast = os.lstat(cur)
        except OSError as exc: raise BacktestBackendError(f"{label} cannot inspect filesystem anchor: {exc}") from exc
        if stat.S_ISLNK(ast.st_mode) or not stat.S_ISDIR(ast.st_mode):
            raise BacktestBackendError(f"{label} filesystem anchor is not a directory")
        cur_id, parts = (ast.st_dev, ast.st_ino), norm.parts[1:]
    else:
        cur, cur_id, parts = start_path, _lstat_dir_id(start_path, label=label), norm.relative_to(start_path).parts
    for part in parts:
        cur = cur / part
        cur_id = _lstat_dir_id(cur, label=label)
    return cur_id


@contextmanager
def _open_anchored_dir_fd(raw: Any, *, label: str, forbid_exact_root: bool = True) -> Iterator[tuple[int, Path, tuple[int, int]]]:
    """Normalize lexically and open a directory via ``dir_fd`` on POSIX or pinned handle otherwise."""
    norm = _normalize_raw_path(raw, label=label, forbid_exact_root=forbid_exact_root)
    if not supports_anchored_dir_fd():
        did = _verify_dir_path_no_symlinks(norm, label=label)
        try:
            with pin_directory_path(norm, did, label=label):
                yield -1, norm, did
        except (OSError, ValueError) as exc:
            raise BacktestBackendError(str(exc)) from exc
        return
    anchor_fd: int | None = None
    final_fd: int | None = None
    try:
        try:
            anchor_fd = os.open(norm.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as exc:
            raise BacktestBackendError(f"{label} cannot open filesystem anchor: {exc}") from exc
        final_fd = _walk_dir_fd(anchor_fd, norm.parts[1:], label=label)
        yield final_fd, norm, _fstat_id(final_fd)
    finally:
        if final_fd is not None:
            os.close(final_fd)
        if anchor_fd is not None:
            os.close(anchor_fd)


@contextmanager
def _open_allowed_root_fds(
    config_roots: Any = None, *, allow_external: bool = True, env: Mapping[str, str] | None = None,
) -> Iterator[tuple[tuple[int, Path, tuple[int, int]], ...]]:
    """Hold open dir_fd + identity for each effective external strategy root (narrowed roots walked from op_fd)."""
    external_enabled = allow_external and external_strategy_loading_allowed()
    if config_roots is not None:
        if isinstance(config_roots, (str, bytes, bytearray)) or not isinstance(config_roots, Sequence):
            raise BacktestBackendError("backtest.allowed_strategy_roots must be a list of directory paths")
        if len(config_roots) == 0:
            yield ()
            return
        if not external_enabled:
            raise BacktestBackendError(
                "External strategy loading is disabled in this entrypoint; backtest.allowed_strategy_roots is not permitted"
            )
    elif not external_enabled:
        yield ()
        return

    raw_env = (os.environ if env is None else env).get(OPERATOR_STRATEGY_ROOTS_ENV, "")
    op_entries = [e.strip() for e in raw_env.split(os.pathsep) if e.strip()] if raw_env else []
    if not op_entries:
        if config_roots is not None:
            raise BacktestBackendError(f"backtest.allowed_strategy_roots cannot expand permissions without {OPERATOR_STRATEGY_ROOTS_ENV}")
        yield ()
        return

    with ExitStack() as stack:
        op_opened: list[tuple[int, Path, tuple[int, int]]] = []
        seen_op: set[tuple[int, int]] = set()
        for entry in op_entries:
            fd, res, did = stack.enter_context(_open_anchored_dir_fd(entry, label=OPERATOR_STRATEGY_ROOTS_ENV))
            if did not in seen_op:
                seen_op.add(did)
                op_opened.append((fd, res, did))
        if config_roots is None:
            yield tuple(op_opened)
            return
        narrowed: list[tuple[int, Path, tuple[int, int]]] = []
        seen_cfg: set[tuple[int, int]] = set()
        for item in config_roots:
            cfg_norm = _normalize_raw_path(item, label="backtest.allowed_strategy_roots")
            parent_op = next((op for op in op_opened if cfg_norm == op[1] or cfg_norm.is_relative_to(op[1])), None)
            if parent_op is None:
                raise BacktestBackendError(f"backtest.allowed_strategy_roots entry is outside operator-authorized {OPERATOR_STRATEGY_ROOTS_ENV}")
            op_fd, op_norm, op_id = parent_op
            if op_fd >= 0:
                if _fstat_id(op_fd) != op_id:
                    raise BacktestBackendError("Operator strategy root identity drifted during narrowing")
                sub_fd = _walk_dir_fd(op_fd, cfg_norm.relative_to(op_norm).parts, label="backtest.allowed_strategy_roots")
                stack.callback(os.close, sub_fd)
                sub_id = _fstat_id(sub_fd)
                if _fstat_id(op_fd) != op_id:
                    raise BacktestBackendError("Operator strategy root identity drifted after narrowing")
            else:
                if _lstat_dir_id(op_norm, label=OPERATOR_STRATEGY_ROOTS_ENV) != op_id:
                    raise BacktestBackendError("Operator strategy root identity drifted during narrowing")
                sub_fd = -1
                sub_id = _verify_dir_path_no_symlinks(cfg_norm, label="backtest.allowed_strategy_roots", start_path=op_norm)
                try:
                    stack.enter_context(pin_directory_path(cfg_norm, sub_id, label="backtest.allowed_strategy_roots"))
                except (OSError, ValueError) as exc:
                    raise BacktestBackendError(str(exc)) from exc
                if _lstat_dir_id(op_norm, label=OPERATOR_STRATEGY_ROOTS_ENV) != op_id:
                    raise BacktestBackendError("Operator strategy root identity drifted after narrowing")
            if sub_id not in seen_cfg:
                seen_cfg.add(sub_id)
                narrowed.append((sub_fd, cfg_norm, sub_id))
        yield tuple(narrowed)


def parse_operator_strategy_roots(env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Parse and validate operator-authorized external strategy roots from ALPHAKILN_STRATEGY_ROOTS."""
    with _open_allowed_root_fds(None, allow_external=True, env=env) as opened:
        return tuple(item[1] for item in opened)


def resolve_allowed_strategy_roots(
    config_roots: Any = None, *, allow_external: bool = True, env: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Compute effective external strategy roots (operator env authorizes; task config may only narrow)."""
    with _open_allowed_root_fds(config_roots, allow_external=allow_external, env=env) as opened:
        return tuple(item[1] for item in opened)


def _open_and_read_from_path(
    root_path: Path, root_id: tuple[int, int], rel_parts: Sequence[str], *, label: str, missing_ok: bool,
) -> bytes | None:
    """Non-``dir_fd`` counterpart: pin root + every intermediate dir, read bytes with O_BINARY, re-verify full chain."""
    if not rel_parts or _lstat_dir_id(root_path, label=label) != root_id:
        raise BacktestBackendError(f"{label} root directory identity verification failed")
    leaf_fd = -1
    try:
        with ExitStack() as stack:
            _, verify_root = stack.enter_context(pin_directory_path(root_path, root_id, label=label))
            dir_verifiers = [verify_root]
            cur = root_path
            for part in rel_parts[:-1]:
                cur = cur / part
                try: st = os.lstat(cur)
                except OSError as exc:
                    if missing_ok and exc.errno in (errno.ENOENT, errno.ENOTDIR): return None
                    raise BacktestBackendError(f"{label} cannot traverse directory safely: {part}") from exc
                if is_link_stat(st): raise BacktestBackendError(f"{label} symlink not allowed: {part}")
                if not stat.S_ISDIR(st.st_mode):
                    if missing_ok: return None
                    raise BacktestBackendError(f"{label} cannot traverse directory safely: {part}")
                _, vfn = stack.enter_context(pin_directory_path(cur, (st.st_dev, st.st_ino), label=f"{label}:{part}"))
                dir_verifiers.append(vfn)
            leaf, leaf_path = rel_parts[-1], cur / rel_parts[-1]
            try: pre = os.lstat(leaf_path)
            except OSError as exc:
                if missing_ok and exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR): return None
                raise BacktestBackendError(f"{label} must be an existing non-symlink file: {leaf}") from exc
            if is_link_stat(pre): raise BacktestBackendError(f"{label} symlink not allowed: {leaf}")
            if not stat.S_ISREG(pre.st_mode):
                if missing_ok: return None
                raise BacktestBackendError(f"{label} must be a regular file: {leaf}")
            pre_id = (pre.st_dev, pre.st_ino)
            try: leaf_fd = os.open(leaf_path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
            except OSError as exc:
                if missing_ok and exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR): return None
                raise BacktestBackendError(f"{label} must be an existing non-symlink file: {leaf}") from exc
            lst = os.fstat(leaf_fd)
            if not stat.S_ISREG(lst.st_mode) or (lst.st_dev, lst.st_ino) != pre_id:
                raise BacktestBackendError(f"{label} file or root identity drifted during open")
            with os.fdopen(leaf_fd, "rb") as fh:
                leaf_fd = -1
                data = fh.read()
            for vfn in dir_verifiers: vfn()
            post = os.lstat(leaf_path)
            if is_link_stat(post) or not stat.S_ISREG(post.st_mode) or (post.st_dev, post.st_ino) != pre_id:
                raise BacktestBackendError(f"{label} file or root identity drifted during open")
            return data
    except (OSError, ValueError) as exc:
        raise BacktestBackendError(f"{label} file or directory identity drifted during open: {exc}") from exc
    finally:
        if leaf_fd >= 0: os.close(leaf_fd)


def _open_and_read_from_dir_fd(
    root_fd: int, root_id: tuple[int, int], rel_parts: Sequence[str], *, label: str, missing_ok: bool,
    root_path: Path | None = None,
) -> bytes | None:
    """Walk rel_parts strictly from an already-verified root (``dir_fd`` on POSIX, lstat-verified path otherwise)."""
    if root_fd < 0:
        if root_path is None:
            raise BacktestBackendError(f"{label} root directory identity verification failed")
        return _open_and_read_from_path(root_path, root_id, rel_parts, label=label, missing_ok=missing_ok)
    if not rel_parts or _fstat_id(root_fd) != root_id:
        raise BacktestBackendError(f"{label} root directory identity verification failed")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    leaf_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    cur_fd, leaf_fd = os.dup(root_fd), -1
    try:
        for part in rel_parts[:-1]:
            try:
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP or (exc.errno == errno.ENOTDIR and _is_symlink_at(cur_fd, part)):
                    raise BacktestBackendError(f"{label} symlink not allowed: {part}") from exc
                if missing_ok and exc.errno in (errno.ENOENT, errno.ENOTDIR):
                    return None
                raise BacktestBackendError(f"{label} cannot traverse directory safely: {part}") from exc
            os.close(cur_fd)
            cur_fd = next_fd
        leaf = rel_parts[-1]
        try:
            leaf_fd = os.open(leaf, leaf_flags, dir_fd=cur_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise BacktestBackendError(f"{label} symlink not allowed: {leaf}") from exc
            if missing_ok and exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR):
                return None
            raise BacktestBackendError(f"{label} must be an existing non-symlink file: {leaf}") from exc
        lst = os.fstat(leaf_fd)
        if not stat.S_ISREG(lst.st_mode):
            if missing_ok:
                return None
            raise BacktestBackendError(f"{label} must be a regular file: {leaf}")
        pst = os.stat(leaf, dir_fd=cur_fd, follow_symlinks=False)
        if (pst.st_dev, pst.st_ino) != (lst.st_dev, lst.st_ino) or _fstat_id(root_fd) != root_id:
            raise BacktestBackendError(f"{label} file or root identity drifted during open")
        with os.fdopen(leaf_fd, "rb") as fh:
            leaf_fd = -1
            return fh.read()
    finally:
        if leaf_fd >= 0:
            os.close(leaf_fd)
        os.close(cur_fd)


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


def _resolve_relative_from_fds(
    builtin_entry: tuple[int, Path, tuple[int, int]], ext_entries: Sequence[tuple[int, Path, tuple[int, int]]],
    rel_parts: Sequence[str], *, external_enabled: bool, ref_display: str,
) -> tuple[Path, Path, bytes, bool]:
    b_fd, b_res, b_id = builtin_entry
    if (b_data := _open_and_read_from_dir_fd(b_fd, b_id, rel_parts, label="strategy_ref", missing_ok=True, root_path=b_res)) is not None:
        return b_res.joinpath(*rel_parts), b_res, b_data, False
    matches = [
        (e_res.joinpath(*rel_parts), e_res, e_data)
        for e_fd, e_res, e_id in ext_entries
        if (e_data := _open_and_read_from_dir_fd(e_fd, e_id, rel_parts, label="strategy_ref", missing_ok=True, root_path=e_res)) is not None
    ]
    if len(matches) > 1:
        raise BacktestBackendError(f"Ambiguous strategy_ref matched multiple allowed strategy roots: {ref_display!r}")
    if len(matches) == 1:
        return matches[0][0], matches[0][1], matches[0][2], True
    suffix = " (external strategy loading is disabled)" if not external_enabled else ""
    raise BacktestBackendError(f"strategy_ref module not found inside strategies directory{suffix}: {ref_display!r}")


def _resolve_params(strategy_params: Any) -> tuple[Path | None, str | None, bytes | None]:
    if strategy_params is None or not str(strategy_params).strip():
        return None, None, None
    norm = _normalize_raw_path(strategy_params, label="strategy_params", forbid_exact_root=False)
    if not norm.name or norm.name in (".", ".."):
        raise BacktestBackendError("Invalid strategy_params path")
    with _open_anchored_dir_fd(norm.parent, label="strategy_params", forbid_exact_root=False) as (p_fd, p_norm, p_id):
        raw_bytes = _open_and_read_from_dir_fd(p_fd, p_id, (norm.name,), label="strategy_params", missing_ok=False, root_path=p_norm)
        assert raw_bytes is not None
        final_path = p_norm / norm.name
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON root must be an object")
        json.dumps(parsed, allow_nan=False)
    except (UnicodeDecodeError, ValueError) as exc:
        raise BacktestBackendError(f"strategy_params invalid JSON: {exc}") from exc
    return final_path, hashlib.sha256(raw_bytes).hexdigest(), raw_bytes


def resolve_strategy(
    strategy_ref: Any, strategy_params: Any = None, *, builtin_dir: Path, builtin_pkg_prefix: str = "",
    allowed_strategy_roots: Any = None, allow_external: bool = True, env: Mapping[str, str] | None = None,
) -> ResolvedStrategy:
    """Resolve, authorize, and hash a built-in or whitelisted external strategy via anchored dir_fd."""
    target_raw, cls_name = _split_strategy_ref(strategy_ref)
    ref_display, external_enabled = redact_strategy_ref(strategy_ref), allow_external and external_strategy_loading_allowed()

    with ExitStack() as stack:
        ext_entries = stack.enter_context(_open_allowed_root_fds(allowed_strategy_roots, allow_external=allow_external, env=env))
        builtin_entry = stack.enter_context(_open_anchored_dir_fd(builtin_dir, label="Strategies directory"))
        _, builtin_res, _ = builtin_entry

        if target_raw.endswith(".py"):
            expanded = _expand_checked(target_raw, "strategy_ref")
            if ".." in expanded.parts:
                raise BacktestBackendError(f"strategy_ref module escapes strategies directory: {ref_display!r}")
            if expanded.is_absolute():
                norm = _normalize_raw_path(expanded, label="strategy_ref", forbid_exact_root=False)
                if norm.is_relative_to(builtin_res):
                    matched_entry, is_external = builtin_entry, False
                else:
                    matching = [e for e in ext_entries if norm.is_relative_to(e[1])]
                    if not matching:
                        msg = (
                            "External strategy loading is disabled in this entrypoint" if not external_enabled
                            else f"strategy_ref module escapes strategies directory (outside allowed strategy roots): {ref_display!r}"
                        )
                        raise BacktestBackendError(msg)
                    matched_entry, is_external = max(matching, key=lambda e: len(e[1].parts)), True
                m_fd, matched_root, m_id = matched_entry
                rel_parts = norm.relative_to(matched_root).parts
                src_bytes = _open_and_read_from_dir_fd(m_fd, m_id, rel_parts, label="strategy_ref", missing_ok=True, root_path=matched_root) if rel_parts else None
                if src_bytes is None:
                    raise BacktestBackendError(f"strategy_ref module not found inside strategies directory: {ref_display!r}")
                matched_path = matched_root.joinpath(*rel_parts)
            else:
                matched_path, matched_root, src_bytes, is_external = _resolve_relative_from_fds(
                    builtin_entry, ext_entries, expanded.parts, external_enabled=external_enabled, ref_display=ref_display,
                )
        else:
            builtin_only = bool(builtin_pkg_prefix and target_raw.startswith(builtin_pkg_prefix))
            mod_raw = target_raw[len(builtin_pkg_prefix) :] if builtin_only else target_raw
            if not mod_raw or "/" in mod_raw or "\\" in mod_raw or ".." in mod_raw:
                raise BacktestBackendError(f"strategy_ref module escapes strategies directory: {ref_display!r}")
            parts = mod_raw.split(".")
            if any(_bad_ident(p) for p in parts):
                raise BacktestBackendError(f"Invalid strategy_ref identifier: {ref_display!r}")
            matched_path, matched_root, src_bytes, is_external = _resolve_relative_from_fds(
                builtin_entry, () if builtin_only else ext_entries, (*parts[:-1], f"{parts[-1]}.py"),
                external_enabled=external_enabled, ref_display=ref_display,
            )

    params_path, params_sha, params_bytes = _resolve_params(strategy_params)
    return ResolvedStrategy(
        strategy_ref=_logical_strategy_ref(matched_path, matched_root, cls_name), class_name=cls_name,
        source_path=matched_path, source_sha256=hashlib.sha256(src_bytes).hexdigest(),
        params_path=params_path, params_sha256=params_sha, source_bytes=src_bytes, params_bytes=params_bytes,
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
    actual_sha = _verify_bytes_sha256(resolved.source_bytes, resolved.source_sha256, expected_sha256, "strategy_source_sha256")
    mod_name = f"_alphakiln_strategy_{actual_sha[:16]}"
    logical_path = resolved.source_path.name if resolved.is_external else str(resolved.source_path)
    spec = importlib.util.spec_from_file_location(mod_name, logical_path, loader=_VerifiedBytesLoader(mod_name, logical_path, resolved.source_bytes))
    if spec is None or spec.loader is None:
        raise BacktestBackendError(f"Unable to construct module spec for strategy {resolved.strategy_ref!r}")
    module = importlib.util.module_from_spec(spec)
    prev_mod, ok = sys.modules.get(mod_name), False
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
        ok = True
    finally:
        if not ok:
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
