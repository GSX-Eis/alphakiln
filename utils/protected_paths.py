"""Precise output-path protection shared across Harness, targets, and MCP."""
from __future__ import annotations

import errno, hashlib, json, os, secrets, stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from utils.market_db.storage import market_db_sidecar_path

DEFAULT_PROTECTED_REPO_RELPATHS: tuple[str, ...] = (
    "state", "targets/jq_cloud/_runtime", "factors", "backtest_and_analysis/evaluation/calibration_data",
)
PROTECTED_ROOT_ENV_VARS: tuple[str, ...] = ("QUANT_PROTECTED_READONLY_ROOTS", "QUANT_PROTECTED_ROOTS")
DB_SIDECAR_SUFFIXES: tuple[str, ...] = (".wal", ".shm", ".tmp", ".journal")
DB_FILE_SUFFIXES: frozenset[str] = frozenset({".duckdb", ".db", ".sqlite", ".sqlite3", *DB_SIDECAR_SUFFIXES})
_BINDING_SUB_KEYS = ("source", "path", "db", "db_path", "database", "duckdb_path", "input_db", "output_db")
_OS_SYMLINK_PARENTS: frozenset[str] = frozenset({"/var", "/tmp", "/etc"})
_HAS_DIR_FD = hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW")


def is_forbidden_exact_root(path: Path) -> bool:
    """Return True iff *path* directly targets filesystem root or an external volume mount root."""
    norm = Path(os.path.normpath(str(path)))
    parts = norm.parts
    return bool(parts) and (
        (len(parts) == 1 and parts[0] == norm.anchor)
        or (parts[0] == "/" and len(parts) in (2, 3) and parts[1] == "Volumes")
    )


def is_forbidden_volume_or_fs_root(raw_path: Path, resolved_path: Path | None = None) -> bool:
    return is_forbidden_exact_root(raw_path) or (resolved_path is not None and is_forbidden_exact_root(resolved_path))


def _has_db_suffix(path: Path) -> bool:
    return any(s.lower() in DB_FILE_SUFFIXES for s in path.suffixes)


def _expand_user_checked(raw: str | Path, label: str) -> Path:
    text = str(raw).strip()
    if not text or "\x00" in text:
        raise ValueError(f"{label} must be a non-empty path without NUL: {raw!r}")
    try:
        return Path(text).expanduser()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} cannot expand path {raw!r}: {exc}") from exc


def expand_db_sidecar_paths(raw: str | Path) -> tuple[Path, ...]:
    """Return canonical DB path plus profile sidecar and WAL/SHM/TMP/journal sidecars."""
    base = _expand_user_checked(raw, "Protected database path")
    resolved = base.resolve()
    out: list[Path] = [resolved, market_db_sidecar_path(resolved)]
    for ext in DB_SIDECAR_SUFFIXES:
        out.append(Path(f"{resolved}{ext}"))
        if base.name not in ("", ".", ".."):
            out.append((base.parent / f"{base.name}{ext}").resolve())
    return tuple(dict.fromkeys(out))


def load_env_data_bindings() -> tuple[Mapping[str, Any], tuple[Path, ...]]:
    """Fail-closed reader for ``QUANT_DATA_BINDINGS`` (JSON object, ``@sha256:``, or JSON file)."""
    raw = os.environ.get("QUANT_DATA_BINDINGS", "").strip()
    if not raw:
        return {}, ()
    extra_files: list[Path] = []
    try:
        if raw.startswith("@sha256:"):
            parts = raw.split(":", 2)
            if len(parts) != 3 or not parts[2] or "\x00" in parts[2]:
                raise ValueError("malformed @sha256 binding transport")
            fp = _expand_user_checked(parts[2], "QUANT_DATA_BINDINGS")
            content = fp.read_bytes()
            if hashlib.sha256(content).hexdigest() != parts[1]:
                raise ValueError("binding transport sha256 mismatch")
            extra_files.append(fp.resolve())
            parsed = json.loads(content.decode("utf-8"))
        else:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                if "\x00" in raw or raw.startswith(("{", "[")):
                    raise
                fp = _expand_user_checked(raw, "QUANT_DATA_BINDINGS")
                if not fp.is_file():
                    raise ValueError("QUANT_DATA_BINDINGS must be a JSON object or existing JSON file")
                extra_files.append(fp.resolve())
                parsed = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid QUANT_DATA_BINDINGS: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError("QUANT_DATA_BINDINGS must decode to a JSON object")
    return parsed, tuple(extra_files)


def extract_binding_protected_paths(
    contract: Mapping[str, Any], *, repo_root: Path | None = None, include_outputs: bool = False,
) -> tuple[Path, ...]:
    """Extract read-only bound DB, sidecar, and snapshot paths from a binding contract."""
    out: list[Path] = []

    def _add(raw: Any, label: str, sidecars: bool) -> None:
        if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
            raise ValueError(f"QUANT_DATA_BINDINGS.{label} must be a non-empty path string")
        cand = _expand_user_checked(raw, f"QUANT_DATA_BINDINGS.{label}")
        for base in ([cand] if cand.is_absolute() or repo_root is None else [cand, repo_root / cand]):
            out.extend(expand_db_sidecar_paths(base) if sidecars else (base.resolve(),))

    top = (("input_db", True), ("output_db", True), ("snapshot_root", False)) if include_outputs else (("input_db", True), ("snapshot_root", False))
    for key, sidecars in top:
        if (val := contract.get(key)) is not None:
            _add(val, key, sidecars)
    if (mdbs := contract.get("market_dbs")) is not None:
        if not isinstance(mdbs, Mapping):
            raise ValueError("QUANT_DATA_BINDINGS.market_dbs must be a mapping")
        for db_id, db_path in mdbs.items():
            _add(db_path, f"market_dbs.{db_id}", True)
    for sec in (("inputs", "outputs", "evaluations", "label_inputs") if include_outputs else ("inputs", "label_inputs")):
        if (section := contract.get(sec)) is None:
            continue
        if not isinstance(section, Mapping):
            raise ValueError(f"QUANT_DATA_BINDINGS.{sec} must be a mapping")
        for entry in section.values():
            if isinstance(entry, str) and entry.strip() and _has_db_suffix(Path(entry.strip())):
                _add(entry, sec, True)
            elif isinstance(entry, Mapping):
                for sub in _BINDING_SUB_KEYS:
                    if (sub_val := entry.get(sub)) is not None:
                        _add(sub_val, f"{sec}.{sub}", True)
    return tuple(dict.fromkeys(out))


def collect_protected_readonly_paths(
    *, repo_root: Path | None = None, repo_relpaths: Sequence[str] = DEFAULT_PROTECTED_REPO_RELPATHS,
    data_bindings: Mapping[str, Any] | None = None, extra_readonly: Sequence[str | Path | None] = (),
    include_env: bool = True, include_env_bindings: bool = False, include_binding_outputs: bool = False,
) -> tuple[Path, ...]:
    """Collect read-only subtree/source paths (never includes filesystem or volume roots)."""
    protected: list[Path] = [(repo_root / rel).resolve() for rel in repo_relpaths] if repo_root is not None else []

    def _add(raw: str | Path, label: str) -> None:
        p = _expand_user_checked(raw, label)
        rp = p.resolve()
        protected.extend(expand_db_sidecar_paths(p) if (_has_db_suffix(p) or _has_db_suffix(rp)) else (rp,))

    if include_env:
        for env_name in PROTECTED_ROOT_ENV_VARS:
            for entry in os.environ.get(env_name, "").split(os.pathsep):
                if entry.strip():
                    _add(entry, env_name)
    effective = data_bindings
    if effective is None and include_env_bindings:
        effective, binding_files = load_env_data_bindings()
        protected.extend(binding_files)
    if isinstance(effective, Mapping) and effective:
        protected.extend(extract_binding_protected_paths(effective, repo_root=repo_root, include_outputs=include_binding_outputs))
    for item in extra_readonly:
        if item is not None and str(item).strip():
            _add(item, "Protected input path")
    return tuple(dict.fromkeys(protected))


def _stat_id(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return None
        raise
    return (st.st_dev, st.st_ino)


def paths_overlap(target: Path, protected: Path) -> bool:
    """Bidirectional containment + file-identity overlap check (fail-closed on stat/resolve errors)."""
    try:
        t_res, p_res = target.resolve(), protected.resolve()
        if t_res == p_res or t_res.is_relative_to(p_res) or p_res.is_relative_to(t_res):
            return True
        t_id, p_id = _stat_id(t_res), _stat_id(p_res)
        t_ids = {pid for p in (t_res, *t_res.parents) if (pid := _stat_id(p)) is not None}
        p_ids = {pid for p in (p_res, *p_res.parents) if (pid := _stat_id(p)) is not None}
    except (OSError, RuntimeError, ValueError):
        return True
    return (p_id is not None and p_id in t_ids) or (t_id is not None and t_id in p_ids)


def check_raw_parent_symlinks(abs_raw: Path, *, label: str) -> None:
    """Reject symlinks on *abs_raw* or any non-OS parent component (fail-closed on lstat errors)."""
    for anc in (abs_raw, *abs_raw.parents):
        if str(anc) in _OS_SYMLINK_PARENTS:
            continue
        try:
            st = os.lstat(anc)
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                continue
            raise ValueError(f"{label} cannot verify symlink safety for {anc}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"{label} must not traverse a symlink: {anc}")


def validate_output_path(
    raw_path: str | Path, *, label: str = "output_path", protected: Sequence[Path] = (),
    must_be_under: Path | None = None, expect_dir: bool | None = True,
) -> Path:
    """Validate an output path using raw symlink inspection, exact root bans, and overlap checks."""
    expanded = _expand_user_checked(raw_path, label)
    if ".." in expanded.parts:
        raise ValueError(f"{label} must not contain '..' or NUL: {raw_path}")
    abs_raw = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    if is_forbidden_exact_root(abs_raw):
        raise ValueError(f"{label} must not target filesystem or volume root: {abs_raw}")
    check_raw_parent_symlinks(abs_raw, label=label)
    try:
        resolved = abs_raw.resolve()
        if is_forbidden_exact_root(resolved):
            raise ValueError(f"{label} must not target filesystem or volume root: {resolved}")
        if must_be_under is not None and not resolved.is_relative_to(must_be_under.resolve()):
            raise ValueError(f"{label} must stay inside {must_be_under.resolve()}: {resolved}")
        for parent in resolved.parents:
            if parent.exists() and not parent.is_dir():
                raise ValueError(f"{label} parent must be a directory: {parent}")
        if expect_dir is not None and resolved.exists() and (not resolved.is_dir() if expect_dir else resolved.is_dir()):
            raise ValueError(f"{label} must be a {'directory' if expect_dir else 'file'}: {resolved}")
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} cannot be validated safely: {exc}") from exc
    for prot in protected:
        if paths_overlap(resolved, prot):
            raise ValueError(f"{label} overlaps protected read-only path ({prot}): {resolved}")
    return resolved


def _open_pinned_dir(path: str | Path, expected: os.stat_result, label: str, *, dir_fd: int | None = None) -> int:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
    if (os.fstat(fd).st_dev, os.fstat(fd).st_ino) != (expected.st_dev, expected.st_ino):
        os.close(fd)
        raise ValueError(f"{label} directory drifted before operation: {path}")
    return fd


def safe_cleanup_owned_dir(
    target_dir: Path, *, controlled_root: Path, protected: Sequence[Path],
    allowed_filenames: frozenset[str], label: str = "cleanup_dir",
) -> None:
    """Remove an owned flat artifact directory anchored under *controlled_root* (fail-closed)."""
    root_res = validate_output_path(controlled_root, label=f"{label}_root", protected=protected, expect_dir=True)
    target_res = validate_output_path(target_dir, label=label, protected=protected, must_be_under=root_res, expect_dir=True)
    if target_res == root_res:
        raise ValueError(f"{label} must be a strict subdirectory of {root_res}")
    try:
        t_st = os.lstat(target_res)
        protected_ids = {pid for prot in protected if (pid := _stat_id(prot.resolve())) is not None}
    except FileNotFoundError:
        return
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} cannot be inspected for cleanup: {exc}") from exc
    if not stat.S_ISDIR(t_st.st_mode) or (t_st.st_dev, t_st.st_ino) in protected_ids:
        raise ValueError(f"{label} is not a safe removable directory: {target_res}")

    def _verify(name: str, est: os.stat_result) -> None:
        owned = name in allowed_filenames or (name.startswith(".") and name.endswith(".tmp"))
        if not owned or not stat.S_ISREG(est.st_mode) or (est.st_dev, est.st_ino) in protected_ids:
            raise ValueError(f"{label} contains unowned or unsafe entry {name!r}; refusing cleanup")

    parent_fd, child_fd = None, None
    try:
        if _HAS_DIR_FD:
            parent_fd = _open_pinned_dir(target_res.parent, os.lstat(target_res.parent), label)
            child_fd = _open_pinned_dir(target_res.name, t_st, label, dir_fd=parent_fd)
            entries = sorted(os.listdir(child_fd))
            for name in entries:
                _verify(name, os.stat(name, dir_fd=child_fd, follow_symlinks=False))
            for name in entries:
                os.unlink(name, dir_fd=child_fd)
            os.close(child_fd); child_fd = None
            os.rmdir(target_res.name, dir_fd=parent_fd)
        else:
            entries = sorted(os.listdir(target_res))
            for name in entries:
                _verify(name, os.lstat(target_res / name))
            for name in entries:
                (target_res / name).unlink()
            target_res.rmdir()
    except OSError as exc:
        raise ValueError(f"{label} cleanup failed safely: {exc}") from exc
    finally:
        for fd in (child_fd, parent_fd):
            if fd is not None:
                os.close(fd)


def write_bytes_anchored(
    raw_target: str | Path, data: bytes, *, protected: Sequence[Path],
    label: str = "output_file", must_be_under: Path | None = None,
) -> Path:
    """Atomically write *data* anchored to the nearest existing ancestor directory (fail-closed)."""
    resolved = validate_output_path(raw_target, label=label, protected=protected, must_be_under=must_be_under, expect_dir=False)
    if not _HAS_DIR_FD:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_name(f".{resolved.name}.{secrets.token_hex(6)}.tmp")
        try:
            tmp.write_bytes(data); tmp.replace(resolved)
        finally:
            tmp.unlink(missing_ok=True)
        return resolved
    ancestor = next((p for p in resolved.parents if p.exists()), None)
    if ancestor is None or not ancestor.is_dir():
        raise ValueError(f"{label} parent directory is unavailable: {resolved.parent}")
    dir_flags, cur_fd, tmp_fd, tmp_created, renamed = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, None, None, False, False
    tmp_name = f".{resolved.stem}-{os.getpid()}-{secrets.token_hex(6)}.tmp"
    try:
        cur_fd = _open_pinned_dir(ancestor, os.lstat(ancestor), label)
        for part in resolved.parent.relative_to(ancestor).parts:
            try: os.mkdir(part, 0o755, dir_fd=cur_fd)
            except FileExistsError: pass
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd); os.close(cur_fd); cur_fd = next_fd
        try:
            if not stat.S_ISREG(os.stat(resolved.name, dir_fd=cur_fd, follow_symlinks=False).st_mode):
                raise ValueError(f"{label} leaf is not a regular file: {resolved}")
        except FileNotFoundError:
            pass
        tmp_fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=cur_fd); tmp_created = True
        view, written = memoryview(data), 0
        while written < len(data):
            written += os.write(tmp_fd, view[written:])
        os.close(tmp_fd); tmp_fd = None
        os.rename(tmp_name, resolved.name, src_dir_fd=cur_fd, dst_dir_fd=cur_fd); renamed = True
    except OSError as exc:
        raise ValueError(f"{label} anchored write failed: {exc}") from exc
    finally:
        if tmp_fd is not None: os.close(tmp_fd)
        if tmp_created and not renamed and cur_fd is not None:
            try: os.unlink(tmp_name, dir_fd=cur_fd)
            except OSError: pass
        if cur_fd is not None: os.close(cur_fd)
    return resolved
