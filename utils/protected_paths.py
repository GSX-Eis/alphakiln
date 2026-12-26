"""Precise output-path protection shared across Harness, targets, and MCP."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
import errno, hashlib, hmac, json, os, secrets, stat
from pathlib import Path, PurePosixPath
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
_WIN_LINK_REPARSE_TAGS: frozenset[int] = frozenset(
    tag for name in ("IO_REPARSE_TAG_SYMLINK", "IO_REPARSE_TAG_MOUNT_POINT")
    if (tag := getattr(stat, name, 0))
)


def is_link_stat(st: os.stat_result) -> bool:
    """Return True if *st* is a symlink or Windows directory junction/mount reparse point."""
    return stat.S_ISLNK(st.st_mode) or (
        bool(_WIN_LINK_REPARSE_TAGS) and getattr(st, "st_reparse_tag", 0) in _WIN_LINK_REPARSE_TAGS
    )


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


def external_volume_mount_root(path: Path) -> Path | None:
    """Return the volume mount root when *path* targets a strict subdirectory under a macOS volume mount."""
    norm = Path(os.path.normpath(str(path)))
    parts = norm.parts
    if len(parts) > 3 and parts[0] == "/" and parts[1] == "Volumes":
        return Path("/", "Volumes", parts[2])
    return None


def _is_posix_non_volume_root(path: Path) -> bool:
    norm = Path(os.path.normpath(str(path)))
    parts = norm.parts
    return norm.anchor == "/" and (len(parts) <= 1 or (len(parts) == 2 and parts[1] == "Volumes"))


def _assert_mount_active(mount_path: Path, *, label: str) -> None:
    ismount_fn = getattr(os.path, "ismount", None)
    if not callable(ismount_fn):
        raise ValueError(f"{label} mount detection unavailable (os.path.ismount missing)")
    try:
        mounted = ismount_fn(mount_path)
    except (OSError, NotImplementedError, RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(f"{label} mount status unavailable for {mount_path}: {exc}") from exc
    if mounted is not True:
        raise ValueError(f"{label} external mount root is not mounted: {mount_path}")


def _assert_mount_dir_stat(st: os.stat_result, path: Path, *, label: str) -> None:
    anchor = Path(path.anchor) if path.anchor else None
    is_link = stat.S_ISLNK(st.st_mode) if (anchor is not None and path == anchor) else is_link_stat(st)
    if is_link or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} external mount root is a symlink or not a directory: {path}")


def verify_mount_root(
    mount_root: str | Path, *, expected_id: tuple[int, int] | None = None, label: str = "mount_root",
) -> tuple[Path, tuple[int, int]]:
    """Fail-closed check that *mount_root* exists, is actively mounted, and matches *expected_id*."""
    expanded = _expand_user_checked(mount_root, f"{label} mount_root")
    if ".." in expanded.parts:
        raise ValueError(f"{label} mount_root must not contain '..' or NUL: {mount_root}")
    abs_mount = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    if _is_posix_non_volume_root(abs_mount):
        raise ValueError(f"{label} mount_root must target a concrete external mount root: {abs_mount}")
    check_raw_parent_symlinks(abs_mount, label=f"{label} mount_root")
    try:
        raw_st = os.lstat(abs_mount)
    except OSError as exc:
        raise ValueError(f"{label} external mount root is missing or inaccessible: {abs_mount} ({exc})") from exc
    _assert_mount_dir_stat(raw_st, abs_mount, label=label)
    try:
        resolved = abs_mount.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} external mount root cannot be resolved: {exc}") from exc
    if _is_posix_non_volume_root(resolved):
        raise ValueError(f"{label} mount_root must target a concrete external mount root: {resolved}")
    _assert_mount_active(resolved, label=label)
    try:
        res_st = os.lstat(resolved)
    except OSError as exc:
        raise ValueError(f"{label} external mount root disappeared during verification: {resolved} ({exc})") from exc
    _assert_mount_dir_stat(res_st, resolved, label=label)
    mount_id = (res_st.st_dev, res_st.st_ino)
    if (raw_st.st_dev, raw_st.st_ino) != mount_id or (expected_id is not None and mount_id != expected_id):
        raise ValueError(f"{label} external mount root identity drifted: {resolved}")
    return resolved, mount_id


def _resolve_effective_mount(
    resolved: Path, *, mount_root: str | Path | None,
    expected_mount_id: tuple[int, int] | None, label: str, allow_equal: bool = False,
) -> tuple[Path, tuple[int, int]] | None:
    if expected_mount_id is not None and mount_root is None:
        raise ValueError(f"{label} expected_mount_id requires mount_root")
    eff_root: str | Path | None = mount_root if mount_root is not None else external_volume_mount_root(resolved)
    if eff_root is None:
        return None
    mount_res, mount_id = verify_mount_root(eff_root, expected_id=expected_mount_id, label=label)
    if not resolved.is_relative_to(mount_res) or (not allow_equal and resolved == mount_res):
        raise ValueError(f"{label} must target a strict path inside external mount root {mount_res}: {resolved}")
    return mount_res, mount_id


def capture_mount_root(
    raw_path: str | Path, *, mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None, label: str = "output_path",
    allow_equal: bool = False,
) -> tuple[Path, tuple[int, int]] | None:
    """Resolve and verify the effective external mount root for *raw_path*, returning ``(mount_res, mount_id)``."""
    expanded = _expand_user_checked(raw_path, label)
    abs_raw = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    try:
        resolved = abs_raw.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} cannot be resolved safely: {exc}") from exc
    return _resolve_effective_mount(
        resolved, mount_root=mount_root, expected_mount_id=expected_mount_id,
        label=label, allow_equal=allow_equal,
    )


def _reverify_open_mount_fd(
    mount_fd: int, mount_res: Path, expected_mount_id: tuple[int, int], *, label: str,
) -> None:
    _assert_mount_active(mount_res, label=label)
    try:
        mst = os.fstat(mount_fd)
    except OSError as exc:
        raise ValueError(f"{label} external mount root handle became invalid: {mount_res} ({exc})") from exc
    if not stat.S_ISDIR(mst.st_mode) or (mst.st_dev, mst.st_ino) != expected_mount_id:
        raise ValueError(f"{label} external mount root identity drifted: {mount_res}")
    try:
        assert_lstat_id(mount_res, expected_mount_id, is_dir=True, label=f"{label} mount_root")
    except OSError as exc:
        raise ValueError(f"{label} external mount root disappeared: {mount_res} ({exc})") from exc


def _has_db_suffix(path: Path) -> bool:
    return any(s.lower() in DB_FILE_SUFFIXES for s in path.suffixes)


def _expand_user_checked(raw: str | Path, label: str) -> Path:
    text = os.fspath(raw) if isinstance(raw, os.PathLike) else str(raw)
    if not text.strip() or "\x00" in text:
        raise ValueError(f"{label} must be a non-empty path without NUL: {raw!r}")
    try:
        return Path(text).expanduser()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} cannot expand path {raw!r}: {exc}") from exc


def raw_output_root(raw: str | Path | None, *, default_root: Path) -> Path:
    """Return raw (un-resolved) output root preserving symlinks and exact path characters."""
    if raw is not None and str(raw).strip():
        return _expand_user_checked(raw, "--output-root")
    configured = os.environ.get("ALPHAKILN_OUTPUTS_DIR")
    if configured is not None and configured.strip():
        return _expand_user_checked(configured, "ALPHAKILN_OUTPUTS_DIR") / "agent_harness"
    return default_root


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
    raw = os.environ.get("QUANT_DATA_BINDINGS", "")
    if not raw.strip():
        return {}, ()
    stripped, lead = raw.strip(), raw.lstrip()
    extra_files: list[Path] = []
    try:
        if lead.startswith("@sha256:"):
            parts = lead.split(":", 2)
            if len(parts) != 3 or not parts[2].strip() or "\x00" in parts[2]:
                raise ValueError("malformed @sha256 binding transport")
            fp = _expand_user_checked(parts[2], "QUANT_DATA_BINDINGS")
            content = fp.read_bytes()
            if hashlib.sha256(content).hexdigest() != parts[1]:
                raise ValueError("binding transport sha256 mismatch")
            extra_files.append(fp.resolve())
            parsed = json.loads(content.decode("utf-8"))
        else:
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                if "\x00" in raw or stripped.startswith(("{", "[")):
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
            if isinstance(entry, str) and entry.strip() and _has_db_suffix(Path(entry)):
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


def _protected_stat_ids(protected: Sequence[Path], label: str) -> set[tuple[int, int]]:
    try:
        return {pid for prot in protected if (pid := _stat_id(prot.resolve())) is not None}
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} cannot verify protected identities: {exc}") from exc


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
    """Reject symlinks/junctions on *abs_raw* or any non-OS parent component (fail-closed on lstat errors)."""
    anchor = Path(abs_raw.anchor) if abs_raw.anchor else None
    for anc in (abs_raw, *abs_raw.parents):
        if str(anc) in _OS_SYMLINK_PARENTS:
            continue
        try:
            st = os.lstat(anc)
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                continue
            raise ValueError(f"{label} cannot verify symlink safety for {anc}: {exc}") from exc
        if (stat.S_ISLNK(st.st_mode) if (anchor is not None and anc == anchor) else is_link_stat(st)):
            raise ValueError(f"{label} must not traverse a symlink: {anc}")


def _validate_output_path_base(
    raw_path: str | Path, *, label: str, protected: Sequence[Path],
    must_be_under: Path | None, expect_dir: bool | None,
) -> Path:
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


def validate_output_path(
    raw_path: str | Path, *, label: str = "output_path", protected: Sequence[Path] = (),
    must_be_under: Path | None = None, expect_dir: bool | None = True,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
) -> Path:
    """Validate an output path using raw symlink inspection, exact root bans, overlap, and mount checks."""
    resolved = _validate_output_path_base(
        raw_path, label=label, protected=protected, must_be_under=must_be_under, expect_dir=expect_dir,
    )
    _resolve_effective_mount(
        resolved, mount_root=mount_root, expected_mount_id=expected_mount_id, label=label, allow_equal=False,
    )
    return resolved


def _validate_anchored_dir_target(
    raw_dir: str | Path, *, protected: Sequence[Path], label: str,
    must_be_under: Path | None, expected_under_id: tuple[int, int] | None,
    mount_root: str | Path | None, expected_mount_id: tuple[int, int] | None, for_parent: bool,
) -> tuple[Path, tuple[Path, tuple[int, int]] | None]:
    if expected_under_id is not None and must_be_under is None:
        raise ValueError(f"{label} expected_under_id requires must_be_under")
    if for_parent:
        expanded = _expand_user_checked(raw_dir, label)
        if ".." in expanded.parts:
            raise ValueError(f"{label} must not contain '..' or NUL: {raw_dir}")
        abs_raw = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
        check_raw_parent_symlinks(abs_raw, label=label)
        try:
            resolved = abs_raw.resolve()
            if must_be_under is not None and not resolved.is_relative_to(must_be_under.resolve()):
                raise ValueError(f"{label} must stay inside {must_be_under.resolve()}: {resolved}")
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"{label} cannot be validated safely: {exc}") from exc
        for prot in protected:
            if resolved.is_relative_to(prot.resolve()):
                raise ValueError(f"{label} overlaps protected read-only path ({prot}): {resolved}")
    else:
        resolved = _validate_output_path_base(
            raw_dir, label=label, protected=protected, must_be_under=must_be_under, expect_dir=True,
        )
    mount_info = _resolve_effective_mount(
        resolved, mount_root=mount_root, expected_mount_id=expected_mount_id, label=label, allow_equal=for_parent,
    )
    return resolved, mount_info


def _open_regular_path(path: Path, *, protected_ids: set[tuple[int, int]], label: str) -> tuple[int, tuple[int, int], os.stat_result]:
    pre = os.lstat(path)
    pre_id = (pre.st_dev, pre.st_ino)
    if is_link_stat(pre) or not stat.S_ISREG(pre.st_mode) or pre_id in protected_ids:
        raise ValueError(f"{label} is not a safe regular file: {path.name!r}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != pre_id or pre_id in protected_ids:
            raise ValueError(f"{label} changed or is not a safe regular file: {path.name!r}")
        return fd, pre_id, fst
    except (OSError, ValueError):
        os.close(fd); raise


def assert_lstat_id(
    path: Path, expected: tuple[int, int] | None = None, *, is_dir: bool, label: str,
    protected_ids: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset(),
) -> tuple[int, int]:
    """Verify *path* via ``os.lstat`` is a non-link dir/file matching *expected* and not in *protected_ids*."""
    st = os.lstat(path)
    cur_id = (st.st_dev, st.st_ino)
    ok_type = stat.S_ISDIR(st.st_mode) if is_dir else stat.S_ISREG(st.st_mode)
    if is_link_stat(st) or not ok_type or cur_id in protected_ids or (expected is not None and cur_id != expected):
        raise ValueError(f"{label} identity invalid or drifted: {path.name!r}")
    return cur_id


def ensure_dir_identity_path(
    raw_dir: str | Path, *, protected: Sequence[Path] = (), label: str = "output_dir",
    must_be_under: Path | None = None, expected_under_id: tuple[int, int] | None = None,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
    create: bool = False, for_parent: bool = False,
) -> tuple[Path, tuple[int, int]]:
    """Non-``dir_fd`` counterpart of :func:`open_anchored_dir`: walk components with lstat and identity checks."""
    resolved, mount_info = _validate_anchored_dir_target(
        raw_dir, protected=protected, label=label,
        must_be_under=must_be_under, expected_under_id=expected_under_id,
        mount_root=mount_root, expected_mount_id=expected_mount_id, for_parent=for_parent,
    )
    protected_ids = _protected_stat_ids(protected, label)
    must_res = must_be_under.resolve() if must_be_under is not None else None
    must_parts = must_res.parts if must_res is not None else None
    must_id = expected_under_id if expected_under_id is not None else (_stat_id(must_res) if must_res is not None else None)
    mount_res, mount_id = mount_info if mount_info is not None else (None, None)
    mount_parts = mount_res.parts if mount_res is not None else None
    created_dirs: list[tuple[Path, tuple[int, int]]] = []
    opened_ok = False
    try:
        with ExitStack() as stack:
            verify_mount: Callable[[], None] | None = None
            cur = Path(resolved.anchor)
            ast = os.lstat(cur)
            if stat.S_ISLNK(ast.st_mode) or not stat.S_ISDIR(ast.st_mode):
                raise ValueError(f"{label} filesystem anchor is not a directory: {cur}")
            cur_id, walked, matched, mount_matched = (ast.st_dev, ast.st_ino), (resolved.anchor,), False, False
            if must_parts == walked:
                if must_id is not None and cur_id != must_id: raise ValueError(f"{label} base directory identity drifted: {must_res}")
                matched = True
            if mount_parts == walked and mount_res is not None and mount_id is not None:
                if cur_id != mount_id: raise ValueError(f"{label} external mount root identity drifted: {mount_res}")
                _assert_mount_active(mount_res, label=label)
                _, verify_mount = stack.enter_context(pin_directory_path(mount_res, mount_id, label=f"{label} mount_root"))
                mount_matched = True
            for part in resolved.parts[1:]:
                cur, walked = cur / part, (*walked, part)
                created_here = False
                try: st = os.lstat(cur)
                except FileNotFoundError:
                    if not create or (expected_under_id is not None and not matched) or (mount_parts is not None and not mount_matched):
                        raise
                    if mount_res is not None and mount_id is not None:
                        _assert_mount_active(mount_res, label=label)
                        if verify_mount is not None: verify_mount()
                        if cur_id[0] != mount_id[0]:
                            raise ValueError(f"{label} parent directory drifted off external mount root: {mount_res}")
                    try:
                        os.mkdir(cur, 0o755)
                        created_here = True
                    except FileExistsError:
                        pass
                    st = os.lstat(cur)
                if is_link_stat(st) or not stat.S_ISDIR(st.st_mode):
                    raise ValueError(f"{label} component is a symlink or not a directory: {cur}")
                cur_id = (st.st_dev, st.st_ino)
                if created_here:
                    created_dirs.append((cur, cur_id))
                if cur_id in protected_ids: raise ValueError(f"{label} traversed protected directory identity: {cur}")
                if must_parts == walked:
                    if must_id is not None and cur_id != must_id: raise ValueError(f"{label} base directory identity drifted: {must_res}")
                    matched = True
                if mount_parts == walked and mount_res is not None and mount_id is not None:
                    if cur_id != mount_id: raise ValueError(f"{label} external mount root identity drifted: {mount_res}")
                    _assert_mount_active(mount_res, label=label)
                    _, verify_mount = stack.enter_context(pin_directory_path(mount_res, mount_id, label=f"{label} mount_root"))
                    mount_matched = True
            if must_parts is not None and not matched:
                raise ValueError(f"{label} did not stay anchored under {must_res}: {resolved}")
            if mount_res is not None and mount_id is not None:
                if not mount_matched or verify_mount is None:
                    raise ValueError(f"{label} did not stay anchored under external mount root {mount_res}: {resolved}")
                _assert_mount_active(mount_res, label=label)
                verify_mount()
                if cur_id[0] != mount_id[0]:
                    raise ValueError(f"{label} target directory drifted off external mount root: {mount_res}")
            opened_ok = True
            return resolved, cur_id
    except OSError as exc:
        raise ValueError(f"{label} anchored directory open failed: {exc}") from exc
    finally:
        if not opened_ok:
            for dpath, expected_id in reversed(created_dirs):
                try:
                    assert_lstat_id(dpath, expected_id, is_dir=True, label=label, protected_ids=protected_ids)
                    os.rmdir(dpath)
                except (OSError, ValueError):
                    pass


def _win32_pin_dir(
    path: Path, expected: tuple[int, int] | None, *, label: str,
    protected_ids: frozenset[tuple[int, int]] | set[tuple[int, int]],
) -> tuple[tuple[int, int], Callable[[], None], Callable[[], None]]:
    """Pin *path* via Win32 CreateFileW(FILE_LIST_DIRECTORY, no FILE_SHARE_DELETE) + msvcrt/os.fstat full-width ID."""
    import ctypes
    from ctypes import wintypes as wt
    import msvcrt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes, k32.CreateFileW.restype = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE], wt.HANDLE
    k32.CloseHandle.argtypes, k32.CloseHandle.restype = [wt.HANDLE], wt.BOOL
    # FILE_LIST_DIRECTORY|FILE_READ_ATTRIBUTES|SYNCHRONIZE (0x00100081), share READ|WRITE (no FILE_SHARE_DELETE),
    # OPEN_EXISTING (3), FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT (0x02200000).
    handle = k32.CreateFileW(str(path), 0x00100081, 0x00000003, None, 3, 0x02200000, None)
    if handle in (None, 0, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_last_error(), f"CreateFileW failed for {path}")
    try:
        fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except OSError:
        k32.CloseHandle(handle); raise

    def _read_hid() -> tuple[int, int]:
        fst = os.fstat(fd)
        if not stat.S_ISDIR(fst.st_mode): raise ValueError(f"{label} handle is not a directory: {path.name!r}")
        if path.parent != path and is_link_stat(fst): raise ValueError(f"{label} symlink not allowed: {path.name!r}")
        return (fst.st_dev, fst.st_ino)

    try:
        hid = _read_hid()
        if hid in protected_ids or (expected is not None and hid != expected):
            raise ValueError(f"{label} identity invalid or drifted: {path.name!r}")
        assert_lstat_id(path, hid, is_dir=True, label=label, protected_ids=protected_ids)
    except (OSError, ValueError):
        os.close(fd); raise

    def _verify() -> None:
        if _read_hid() != hid: raise ValueError(f"{label} pinned handle identity drifted: {path.name!r}")
        assert_lstat_id(path, hid, is_dir=True, label=label, protected_ids=protected_ids)

    return hid, _verify, lambda: os.close(fd)


@contextmanager
def pin_directory_path(
    path: Path, expected: tuple[int, int] | None = None, *, label: str = "dir",
    protected_ids: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset(),
) -> Iterator[tuple[tuple[int, int], Callable[[], None]]]:
    """Pin an existing directory handle (Win32 no-share-delete on Windows, open-fd identity check otherwise)."""
    if os.name == "nt":
        hid, verify_fn, close_fn = _win32_pin_dir(path, expected, label=label, protected_ids=protected_ids)
        try: yield hid, verify_fn
        finally: close_fn()
        return
    pre_id = assert_lstat_id(path, expected, is_dir=True, label=label, protected_ids=protected_ids)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        fst = os.fstat(fd)
        if not stat.S_ISDIR(fst.st_mode) or (fst.st_dev, fst.st_ino) != pre_id:
            raise ValueError(f"{label} directory identity drifted during open: {path.name!r}")

        def _verify() -> None:
            st = os.fstat(fd)
            if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != pre_id:
                raise ValueError(f"{label} pinned directory identity drifted: {path.name!r}")
            assert_lstat_id(path, pre_id, is_dir=True, label=label, protected_ids=protected_ids)

        yield pre_id, _verify
    finally: os.close(fd)


def copy_regular_file_exclusive_path(
    src_path: Path, dst_path: Path, *, mode: int = 0o644, protected: Sequence[Path] = (), label: str = "file",
) -> tuple[int, int]:
    """Stream-copy *src_path* to new *dst_path* in 1 MiB chunks with O_BINARY|O_EXCL and pre/post identity checks."""
    protected_ids, r_fd, w_fd, dst_id, done = _protected_stat_ids(protected, label), None, None, None, False
    try:
        r_fd, src_id, _ = _open_regular_path(src_path, protected_ids=protected_ids, label=label)
        w_fd = os.open(dst_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), stat.S_IMODE(mode))
        wst = os.fstat(w_fd); dst_id = (wst.st_dev, wst.st_ino)
        while chunk := os.read(r_fd, 1 << 20):
            view, written = memoryview(chunk), 0
            while written < len(chunk): written += os.write(w_fd, view[written:])
        assert_lstat_id(src_path, src_id, is_dir=False, label=label, protected_ids=protected_ids)
        assert_lstat_id(dst_path, dst_id, is_dir=False, label=label, protected_ids=protected_ids)
        done = True
        return dst_id
    except OSError as exc: raise ValueError(f"{label} safe copy failed: {exc}") from exc
    finally:
        if r_fd is not None: os.close(r_fd)
        if w_fd is not None: os.close(w_fd)
        if not done and dst_id is not None:
            try: assert_lstat_id(dst_path, dst_id, is_dir=False, label=label); os.unlink(dst_path)
            except (OSError, ValueError): pass


def read_regular_file_path_with_id(path: Path, *, protected: Sequence[Path] = (), label: str = "file") -> tuple[bytes, tuple[int, int]]:
    """Read regular *path* with ``O_BINARY`` and pre/fstat/post checks; return ``(bytes, (st_dev, st_ino))``."""
    protected_ids, fd = _protected_stat_ids(protected, label), None
    try:
        fd, pre_id, _ = _open_regular_path(path, protected_ids=protected_ids, label=label)
        chunks: list[bytes] = []
        while chunk := os.read(fd, 1 << 20): chunks.append(chunk)
        assert_lstat_id(path, pre_id, is_dir=False, label=label, protected_ids=protected_ids)
        return b"".join(chunks), pre_id
    except OSError as exc: raise ValueError(f"{label} safe read failed: {exc}") from exc
    finally:
        if fd is not None: os.close(fd)


def read_regular_file_path(path: Path, *, protected: Sequence[Path] = (), label: str = "file") -> bytes:
    """Non-``dir_fd`` regular-file reader with ``O_BINARY`` and pre/fstat/post identity checks."""
    return read_regular_file_path_with_id(path, protected=protected, label=label)[0]


def verify_file_digest_path(
    root: Path, relpath: str, *, expected_size: int, expected_sha256: str, protected: Sequence[Path] = (), label: str = "file",
) -> tuple[int, int]:
    """Non-``dir_fd`` counterpart of :func:`verify_file_digest_at`; return verified ``(st_dev, st_ino)``."""
    p = PurePosixPath(relpath)
    if p.is_absolute() or not p.parts or ".." in p.parts or "." in p.parts or "\\" in relpath or "\x00" in relpath:
        raise ValueError(f"{label} invalid relative path: {relpath!r}")
    protected_ids, fd = _protected_stat_ids(protected, label), None
    try:
        with ExitStack() as stack:
            cur, verifiers = root, []
            for seg in p.parts[:-1]:
                _check_entry_name(seg, label); cur = cur / seg
                verifiers.append(stack.enter_context(pin_directory_path(cur, label=f"{label} parent", protected_ids=protected_ids))[1])
            _check_entry_name(p.parts[-1], label)
            leaf = cur / p.parts[-1]
            fd, pre_id, fst = _open_regular_path(leaf, protected_ids=protected_ids, label=label)
            if fst.st_size != expected_size:
                raise ValueError(f"{label} size mismatch for {relpath!r}: expected {expected_size}, got {fst.st_size}")
            digest, total = hashlib.sha256(), 0
            while chunk := os.read(fd, 1 << 20): digest.update(chunk); total += len(chunk)
            for vfn in verifiers: vfn()
            assert_lstat_id(leaf, pre_id, is_dir=False, label=label, protected_ids=protected_ids)
            if total != expected_size or not hmac.compare_digest(digest.hexdigest(), expected_sha256):
                raise ValueError(f"{label} digest/size mismatch for {relpath!r}")
            return pre_id
    except OSError as exc: raise ValueError(f"{label} verification failed for {relpath!r}: {exc}") from exc
    finally:
        if fd is not None: os.close(fd)


@contextmanager
def open_anchored_dir(
    raw_dir: str | Path, *, protected: Sequence[Path] = (), label: str = "output_dir",
    must_be_under: Path | None = None, expected_under_id: tuple[int, int] | None = None,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
    create: bool = False, for_parent: bool = False,
) -> Iterator[tuple[int, Path, tuple[int, int]]]:
    """Validate *raw_dir* and walk from filesystem anchor with ``O_DIRECTORY|O_NOFOLLOW`` (fail-closed)."""
    require_anchored_io(label)
    resolved, mount_info = _validate_anchored_dir_target(
        raw_dir, protected=protected, label=label,
        must_be_under=must_be_under, expected_under_id=expected_under_id,
        mount_root=mount_root, expected_mount_id=expected_mount_id, for_parent=for_parent,
    )
    protected_ids = _protected_stat_ids(protected, label)
    must_under_res = must_be_under.resolve() if must_be_under is not None else None
    must_under_parts = must_under_res.parts if must_under_res is not None else None
    must_under_id = expected_under_id if expected_under_id is not None else (_stat_id(must_under_res) if must_under_res is not None else None)
    mount_res, mount_id = mount_info if mount_info is not None else (None, None)
    mount_parts = mount_res.parts if mount_res is not None else None
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cur_fd: int | None = None
    mount_fd: int | None = None
    created_dirs: list[tuple[int, str, tuple[int, int]]] = []
    opened_ok = False
    try:
        cur_fd = os.open(resolved.anchor, dir_flags)
        walked_parts: tuple[str, ...] = (resolved.anchor,)
        anchor_matched = False
        mount_matched = False
        if must_under_parts == walked_parts:
            ast = os.fstat(cur_fd)
            if must_under_id is not None and (ast.st_dev, ast.st_ino) != must_under_id:
                raise ValueError(f"{label} base directory identity drifted: {must_under_res}")
            anchor_matched = True
        if mount_parts == walked_parts and mount_res is not None and mount_id is not None:
            ast = os.fstat(cur_fd)
            if (ast.st_dev, ast.st_ino) != mount_id:
                raise ValueError(f"{label} external mount root identity drifted: {mount_res}")
            mount_fd = os.dup(cur_fd)
            _reverify_open_mount_fd(mount_fd, mount_res, mount_id, label=label)
            mount_matched = True
        for part in resolved.parts[1:]:
            created_here = False
            try:
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if (
                    not create
                    or (expected_under_id is not None and not anchor_matched)
                    or (mount_parts is not None and not mount_matched)
                ):
                    raise
                if mount_fd is not None and mount_res is not None and mount_id is not None:
                    _reverify_open_mount_fd(mount_fd, mount_res, mount_id, label=label)
                    if os.fstat(cur_fd).st_dev != mount_id[0]:
                        raise ValueError(f"{label} parent directory drifted off external mount root: {mount_res}")
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                    created_here = True
                except FileExistsError:
                    pass
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            try:
                st = os.fstat(next_fd)
                cur_id = (st.st_dev, st.st_ino)
                if created_here:
                    created_dirs.append((os.dup(cur_fd), part, cur_id))
            except OSError:
                os.close(next_fd)
                raise
            os.close(cur_fd)
            cur_fd = next_fd
            walked_parts = (*walked_parts, part)
            if cur_id in protected_ids:
                raise ValueError(f"{label} traversed protected directory identity: {Path(*walked_parts)}")
            if must_under_parts == walked_parts:
                if must_under_id is not None and cur_id != must_under_id:
                    raise ValueError(f"{label} base directory identity drifted: {must_under_res}")
                anchor_matched = True
            if mount_parts == walked_parts and mount_res is not None and mount_id is not None:
                if cur_id != mount_id:
                    raise ValueError(f"{label} external mount root identity drifted: {mount_res}")
                mount_fd = os.dup(cur_fd)
                _reverify_open_mount_fd(mount_fd, mount_res, mount_id, label=label)
                mount_matched = True
        if must_under_parts is not None and not anchor_matched:
            raise ValueError(f"{label} did not stay anchored under {must_under_res}: {resolved}")
        st = os.fstat(cur_fd)
        if mount_res is not None and mount_id is not None:
            if not mount_matched or mount_fd is None:
                raise ValueError(f"{label} did not stay anchored under external mount root {mount_res}: {resolved}")
            _reverify_open_mount_fd(mount_fd, mount_res, mount_id, label=label)
            if st.st_dev != mount_id[0]:
                raise ValueError(f"{label} target directory drifted off external mount root: {mount_res}")
        for pfd, _, _ in created_dirs:
            os.close(pfd)
        created_dirs.clear()
        opened_ok = True
        yield cur_fd, resolved, (st.st_dev, st.st_ino)
    except OSError as exc:
        raise ValueError(f"{label} anchored directory open failed: {exc}") from exc
    finally:
        if cur_fd is not None:
            os.close(cur_fd)
        if mount_fd is not None:
            os.close(mount_fd)
        if not opened_ok:
            for pfd, name, expected_id in reversed(created_dirs):
                try:
                    lst = os.stat(name, dir_fd=pfd, follow_symlinks=False)
                    if stat.S_ISDIR(lst.st_mode) and (lst.st_dev, lst.st_ino) == expected_id and expected_id not in protected_ids:
                        os.rmdir(name, dir_fd=pfd)
                except OSError:
                    pass
        for pfd, _, _ in created_dirs:
            os.close(pfd)


def ensure_anchored_dir(
    raw_dir: str | Path, *, protected: Sequence[Path] = (), label: str = "output_dir",
    must_be_under: Path | None = None, expected_under_id: tuple[int, int] | None = None,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
    for_parent: bool = False,
) -> tuple[Path, tuple[int, int]]:
    """Create/open *raw_dir* via anchored I/O (``dir_fd`` on POSIX, pinned identity walk otherwise)."""
    if supports_anchored_dir_fd():
        with open_anchored_dir(
            raw_dir, protected=protected, label=label,
            must_be_under=must_be_under, expected_under_id=expected_under_id,
            mount_root=mount_root, expected_mount_id=expected_mount_id,
            create=True, for_parent=for_parent,
        ) as (_, resolved, dir_id):
            return resolved, dir_id
    return ensure_dir_identity_path(
        raw_dir, protected=protected, label=label,
        must_be_under=must_be_under, expected_under_id=expected_under_id,
        mount_root=mount_root, expected_mount_id=expected_mount_id,
        create=True, for_parent=for_parent,
    )


def supports_anchored_dir_fd() -> bool:
    """Return True when OS directory-descriptor primitives (``O_DIRECTORY|O_NOFOLLOW``) are available."""
    return bool(_HAS_DIR_FD and hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"))


def require_anchored_io(label: str = "output_path") -> None:
    """Fail closed when OS directory-descriptor primitives (``O_DIRECTORY|O_NOFOLLOW``) are unavailable."""
    if not supports_anchored_dir_fd():
        raise ValueError(f"{label} requires directory-descriptor anchored I/O (O_DIRECTORY/O_NOFOLLOW unavailable)")


def _check_entry_name(name: str, label: str) -> None:
    if not name or name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError(f"{label} invalid single path component: {name!r}")


def _open_regular_at(dir_fd: int, name: str, *, protected_ids: set[tuple[int, int]], label: str) -> tuple[int, os.stat_result]:
    _check_entry_name(name, label)
    pre = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    pre_id = (pre.st_dev, pre.st_ino)
    if not stat.S_ISREG(pre.st_mode) or pre_id in protected_ids:
        raise ValueError(f"{label} is not a safe regular file: {name!r}")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != pre_id or (st.st_dev, st.st_ino) in protected_ids:
            raise ValueError(f"{label} changed or is not a safe regular file: {name!r}")
        return fd, st
    except (OSError, ValueError):
        os.close(fd); raise


def read_file_at(dir_fd: int, name: str, *, protected: Sequence[Path] = (), label: str = "file") -> bytes:
    """Read a regular non-symlink file inside *dir_fd* without FIFO blocking or protected-inode reads."""
    require_anchored_io(label)
    protected_ids, fd = _protected_stat_ids(protected, label), None
    try:
        fd, _ = _open_regular_at(dir_fd, name, protected_ids=protected_ids, label=label)
        chunks: list[bytes] = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise ValueError(f"{label} anchored read failed: {exc}") from exc
    finally:
        if fd is not None: os.close(fd)


def verify_file_digest_at(
    root_fd: int, relpath: str, *, expected_size: int, expected_sha256: str,
    protected: Sequence[Path] = (), label: str = "file",
) -> None:
    """Walk *relpath* under *root_fd* via ``O_DIRECTORY|O_NOFOLLOW`` and verify size and SHA-256."""
    require_anchored_io(label)
    p = PurePosixPath(relpath)
    if p.is_absolute() or not p.parts or ".." in p.parts or "." in p.parts or "\\" in relpath or "\x00" in relpath:
        raise ValueError(f"{label} invalid relative path: {relpath!r}")
    protected_ids, dir_flags = _protected_stat_ids(protected, label), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    dir_fds, file_fd = [root_fd], None
    try:
        for seg in p.parts[:-1]:
            _check_entry_name(seg, label)
            dir_fds.append(os.open(seg, dir_flags, dir_fd=dir_fds[-1]))
            dst = os.fstat(dir_fds[-1])
            if (dst.st_dev, dst.st_ino) in protected_ids:
                raise ValueError(f"{label} parent matches protected identity: {relpath!r}")
        file_fd, st = _open_regular_at(dir_fds[-1], p.parts[-1], protected_ids=protected_ids, label=label)
        if st.st_size != expected_size:
            raise ValueError(f"{label} size mismatch for {relpath!r}: expected {expected_size}, got {st.st_size}")
        digest, total = hashlib.sha256(), 0
        while chunk := os.read(file_fd, 1 << 20):
            digest.update(chunk); total += len(chunk)
        if total != expected_size or not hmac.compare_digest(digest.hexdigest(), expected_sha256):
            raise ValueError(f"{label} digest/size mismatch for {relpath!r}")
    except OSError as exc:
        raise ValueError(f"{label} anchored verification failed for {relpath!r}: {exc}") from exc
    finally:
        for fd in (file_fd, *reversed(dir_fds[1:])):
            if fd is not None: os.close(fd)


def write_file_at(
    dir_fd: int, name: str, data: bytes, *, mode: int = 0o600, exact_mode: bool = False, label: str = "file",
) -> tuple[int, int]:
    """Create and write a new regular file inside *dir_fd* with ``O_EXCL|O_NOFOLLOW``; return ``(st_dev, st_ino)``."""
    require_anchored_io(label)
    _check_entry_name(name, label)
    target_mode, fd, created_id, created, done = stat.S_IMODE(mode), None, None, False, False
    try:
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, target_mode, dir_fd=dir_fd)
        created = True
        fst = os.fstat(fd)
        created_id = (fst.st_dev, fst.st_ino)
        view, written = memoryview(data), 0
        while written < len(data):
            written += os.write(fd, view[written:])
        if exact_mode:
            os.fchmod(fd, target_mode)
        done = True
        return created_id
    except OSError as exc:
        raise ValueError(f"{label} anchored write failed: {exc}") from exc
    finally:
        cleanup_err: str | None = None
        try:
            if created and not done:
                if created_id is None:
                    cleanup_err = f"created file identity unavailable; left {name!r} untouched"
                else:
                    try:
                        lst = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                        if stat.S_ISREG(lst.st_mode) and (lst.st_dev, lst.st_ino) == created_id:
                            os.unlink(name, dir_fd=dir_fd)
                        else:
                            cleanup_err = f"created file identity drifted before cleanup; left {name!r} untouched"
                    except FileNotFoundError:
                        pass
                    except OSError as cexc:
                        cleanup_err = f"failed to unlink {name!r}: {cexc}"
        finally:
            if fd is not None: os.close(fd)
        if cleanup_err is not None:
            raise ValueError(f"{label} anchored write cleanup failed: {cleanup_err}")


def write_file_exclusive_path(path: Path, data: bytes, *, mode: int = 0o600, exact_mode: bool = False) -> tuple[int, int]:
    """Create and write *data* in binary mode with ``O_EXCL`` (for non-``dir_fd`` platforms); return ``(st_dev, st_ino)``."""
    target_mode, flags = stat.S_IMODE(mode), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    wfd, file_id, done = os.open(path, flags, target_mode), None, False
    try:
        fst = os.fstat(wfd); file_id = (fst.st_dev, fst.st_ino)
        view, written = memoryview(data), 0
        while written < len(data): written += os.write(wfd, view[written:])
        if exact_mode and hasattr(os, "fchmod"): os.fchmod(wfd, target_mode)
        done = True
    finally:
        os.close(wfd)
        if not done and file_id is not None:
            try:
                lst = os.lstat(path)
                if stat.S_ISREG(lst.st_mode) and (lst.st_dev, lst.st_ino) == file_id: os.unlink(path)
            except OSError: pass
    return file_id


def cleanup_flat_dir_by_ids(
    dir_path: Path, *, expected_dir_id: tuple[int, int],
    owned_reg_ids: Mapping[str, tuple[int, int]], owned_sym_ids: Mapping[str, tuple[int, int]] = (),
) -> bool:
    """Remove a flat temp directory only if directory and every entry match creation-time ``(st_dev, st_ino)``."""
    sym_map = dict(owned_sym_ids)

    def _matches(entry: Path) -> bool:
        est = os.lstat(entry); eid = (est.st_dev, est.st_ino)
        if entry.name in owned_reg_ids: return stat.S_ISREG(est.st_mode) and eid == owned_reg_ids[entry.name]
        if entry.name in sym_map: return stat.S_ISLNK(est.st_mode) and eid == sym_map[entry.name]
        return False

    try:
        dst = os.lstat(dir_path)
        if not stat.S_ISDIR(dst.st_mode) or (dst.st_dev, dst.st_ino) != expected_dir_id: return False
        entries = list(dir_path.iterdir())
        if not all(_matches(e) for e in entries): return False
        for entry in entries:
            if not _matches(entry): return False
            os.unlink(entry)
        pst = os.lstat(dir_path)
        if not stat.S_ISDIR(pst.st_mode) or (pst.st_dev, pst.st_ino) != expected_dir_id: return False
        os.rmdir(dir_path)
        return True
    except OSError:
        return False


def mkdir_temp_at(
    parent_fd: int, prefix: str, *, mode: int = 0o700, label: str = "temp_dir",
) -> tuple[str, int, tuple[int, int]]:
    """Create a unique subdirectory under *parent_fd* and return ``(name, child_fd, (st_dev, st_ino))``."""
    require_anchored_io(label)
    if "/" in prefix or "\\" in prefix or "\x00" in prefix:
        raise ValueError(f"{label} prefix must not contain path separators or NUL: {prefix!r}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    for _ in range(64):
        name = f"{prefix}{secrets.token_hex(6)}"
        try: os.mkdir(name, mode, dir_fd=parent_fd)
        except FileExistsError: continue
        except OSError as exc: raise ValueError(f"{label} anchored mkdir failed: {exc}") from exc
        child_fd: int | None = None
        try:
            child_fd = os.open(name, dir_flags, dir_fd=parent_fd)
            st = os.fstat(child_fd)
            return name, child_fd, (st.st_dev, st.st_ino)
        except OSError as exc:
            if child_fd is not None: os.close(child_fd)
            raise ValueError(f"{label} anchored dir open failed (identity unverified; left {name!r} untouched): {exc}") from exc
    raise ValueError(f"{label} could not allocate unique directory under parent_fd")


def _parse_allowed_relpaths(allowed_relpaths: frozenset[str], label: str) -> tuple[set[str], set[str]]:
    norm_files, allowed_dirs = set(), set()
    for rel in allowed_relpaths:
        p = PurePosixPath(rel)
        if p.is_absolute() or ".." in p.parts or "." in p.parts or not p.parts:
            raise ValueError(f"{label} invalid allowed relative path: {rel!r}")
        norm_files.add(p.as_posix())
        allowed_dirs.update(anc.as_posix() for anc in p.parents if anc.as_posix() not in ("", "."))
    return norm_files, allowed_dirs


def _walk_owned_dir_fd(
    cur_fd: int, prefix: str, *, norm_files: set[str], allowed_dirs: set[str],
    protected_ids: set[tuple[int, int]], label: str, delete: bool,
) -> None:
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    for name in sorted(os.listdir(cur_fd)):
        rel = f"{prefix}/{name}" if prefix else name
        est = os.stat(name, dir_fd=cur_fd, follow_symlinks=False)
        entry_id = (est.st_dev, est.st_ino)
        if entry_id in protected_ids:
            raise ValueError(f"{label} entry {rel!r} matches a protected identity; refusing cleanup")
        if stat.S_ISREG(est.st_mode):
            if rel not in norm_files:
                raise ValueError(f"{label} contains unowned or unsafe entry {rel!r}; refusing cleanup")
            if delete: os.unlink(name, dir_fd=cur_fd)
        elif stat.S_ISDIR(est.st_mode):
            if rel not in allowed_dirs:
                raise ValueError(f"{label} contains unowned or unsafe directory {rel!r}; refusing cleanup")
            sub_fd = os.open(name, dir_flags, dir_fd=cur_fd)
            try:
                sst = os.fstat(sub_fd)
                sub_id = (sst.st_dev, sst.st_ino)
                if sub_id != entry_id or sub_id in protected_ids:
                    raise ValueError(f"{label} subdirectory {rel!r} drifted or matches protected identity")
                _walk_owned_dir_fd(sub_fd, rel, norm_files=norm_files, allowed_dirs=allowed_dirs, protected_ids=protected_ids, label=label, delete=delete)
                if delete:
                    pst = os.stat(name, dir_fd=cur_fd, follow_symlinks=False)
                    if not stat.S_ISDIR(pst.st_mode) or (pst.st_dev, pst.st_ino) != sub_id or sub_id in protected_ids:
                        raise ValueError(f"{label} subdirectory {rel!r} drifted before rmdir")
                    os.rmdir(name, dir_fd=cur_fd)
            finally: os.close(sub_fd)
        else:
            raise ValueError(f"{label} contains unowned or unsafe entry {rel!r}; refusing cleanup")


def _owned_tree_op(
    parent_fd: int, name: str, *, allowed_relpaths: frozenset[str], protected: Sequence[Path], label: str,
    delete: bool, child_fd: int | None = None, expected_id: tuple[int, int] | None = None,
) -> bool:
    require_anchored_io(label)
    _check_entry_name(name, label)
    protected_ids, (norm_files, allowed_dirs) = _protected_stat_ids(protected, label), _parse_allowed_relpaths(allowed_relpaths, label)
    opened_here, cur_fd = child_fd is None, child_fd
    try:
        if cur_fd is None:
            try: cur_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
            except FileNotFoundError: return False
        st = os.fstat(cur_fd)
        child_id = (st.st_dev, st.st_ino)
        if not stat.S_ISDIR(st.st_mode) or child_id in protected_ids or (expected_id is not None and child_id != expected_id):
            raise ValueError(f"{label} directory identity invalid or drifted: {name!r}")

        def _assert_parent_entry() -> None:
            pst = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            pid = (pst.st_dev, pst.st_ino)
            if not stat.S_ISDIR(pst.st_mode) or pid != child_id or (expected_id is not None and pid != expected_id) or pid in protected_ids:
                raise ValueError(f"{label} directory entry identity drifted before rmdir: {name!r}")

        if delete: _assert_parent_entry()
        _walk_owned_dir_fd(cur_fd, "", norm_files=norm_files, allowed_dirs=allowed_dirs, protected_ids=protected_ids, label=label, delete=False)
        if delete:
            _walk_owned_dir_fd(cur_fd, "", norm_files=norm_files, allowed_dirs=allowed_dirs, protected_ids=protected_ids, label=label, delete=True)
            _assert_parent_entry()
            os.rmdir(name, dir_fd=parent_fd)
        return True
    except OSError as exc:
        raise ValueError(f"{label} {'cleanup' if delete else 'verification'} failed safely: {exc}") from exc
    finally:
        if opened_here and cur_fd is not None: os.close(cur_fd)


def verify_owned_tree_at(
    parent_fd: int, name: str, *, allowed_relpaths: frozenset[str], protected: Sequence[Path] = (),
    label: str = "cleanup_dir", child_fd: int | None = None, expected_id: tuple[int, int] | None = None,
) -> bool:
    """Verify *name* under *parent_fd* is an owned non-symlink tree matching *allowed_relpaths*; return False if absent."""
    return _owned_tree_op(parent_fd, name, allowed_relpaths=allowed_relpaths, protected=protected, label=label, delete=False, child_fd=child_fd, expected_id=expected_id)


def cleanup_owned_tree_at(
    parent_fd: int, name: str, *, allowed_relpaths: frozenset[str], protected: Sequence[Path] = (),
    label: str = "cleanup_dir", child_fd: int | None = None, expected_id: tuple[int, int] | None = None,
) -> None:
    """Verify and remove an owned directory tree *name* under *parent_fd* via ``dir_fd`` (fail-closed)."""
    _owned_tree_op(parent_fd, name, allowed_relpaths=allowed_relpaths, protected=protected, label=label, delete=True, child_fd=child_fd, expected_id=expected_id)


def _owned_tree_op_path(
    target_dir: Path, *, allowed_relpaths: frozenset[str], protected: Sequence[Path], label: str,
    delete: bool, expected_id: tuple[int, int] | None = None,
    expected_parent_id: tuple[int, int] | None = None,
    expected_file_ids: Mapping[str, tuple[int, int]] | None = None,
) -> bool:
    """Non-``dir_fd`` owned tree verification & pinned bottom-up removal (enforcing carried file identities)."""
    protected_ids, (norm_files, allowed_dirs) = _protected_stat_ids(protected, label), _parse_allowed_relpaths(allowed_relpaths, label)
    try:
        with pin_directory_path(target_dir.parent, expected_parent_id, label=f"{label}_parent", protected_ids=protected_ids) as (_, verify_parent):
            try: root_id = assert_lstat_id(target_dir, expected_id, is_dir=True, label=label, protected_ids=protected_ids)
            except FileNotFoundError: return False
            file_ids: list[tuple[Path, str, tuple[int, int]]] = []
            dir_ids: list[tuple[Path, tuple[int, int]]] = []
            with pin_directory_path(target_dir, root_id, label=label, protected_ids=protected_ids) as (_, verify_root):
                dir_pins: dict[Path, tuple[Callable[[], None], ExitStack]] = {}
                try:
                    def _collect(cur_dir: Path, prefix: str) -> None:
                        for name in sorted(os.listdir(cur_dir)):
                            rel, entry = (f"{prefix}/{name}" if prefix else name), cur_dir / name
                            est = os.lstat(entry)
                            eid = (est.st_dev, est.st_ino)
                            if eid in protected_ids:
                                raise ValueError(f"{label} entry {rel!r} matches a protected identity; refusing cleanup")
                            if not is_link_stat(est) and stat.S_ISREG(est.st_mode) and rel in norm_files:
                                if expected_file_ids is not None and expected_file_ids.get(rel) != eid:
                                    raise ValueError(f"{label} entry {rel!r} identity drifted from verified digest; refusing cleanup")
                                file_ids.append((entry, rel, eid))
                            elif not is_link_stat(est) and stat.S_ISDIR(est.st_mode) and rel in allowed_dirs:
                                sub_stack = ExitStack()
                                try:
                                    _, vfn = sub_stack.enter_context(pin_directory_path(entry, eid, label=f"{label}:{rel}", protected_ids=protected_ids))
                                except (OSError, ValueError):
                                    sub_stack.close(); raise
                                dir_pins[entry] = (vfn, sub_stack)
                                dir_ids.append((entry, eid)); _collect(entry, rel)
                            else:
                                raise ValueError(f"{label} contains unowned or unsafe entry {rel!r}; refusing cleanup")

                    _collect(target_dir, "")
                    verify_root(); verify_parent()
                    if delete:
                        def _verify_dir(d: Path) -> None:
                            if d == target_dir: verify_root()
                            else: dir_pins[d][0]()

                        for fp, _, fid in file_ids:
                            verify_parent(); verify_root(); _verify_dir(fp.parent)
                            assert_lstat_id(fp, fid, is_dir=False, label=label, protected_ids=protected_ids)
                            os.unlink(fp)
                        for dp, did in reversed(dir_ids):
                            _, sub_stack = dir_pins.pop(dp)
                            sub_stack.close()
                            verify_parent(); verify_root(); _verify_dir(dp.parent)
                            assert_lstat_id(dp, did, is_dir=True, label=label, protected_ids=protected_ids)
                            os.rmdir(dp)
                finally:
                    for dp, _ in reversed(dir_ids):
                        if (pin := dir_pins.pop(dp, None)) is not None:
                            pin[1].close()
            if delete:
                verify_parent()
                assert_lstat_id(target_dir, root_id, is_dir=True, label=label, protected_ids=protected_ids)
                os.rmdir(target_dir)
        return True
    except OSError as exc:
        raise ValueError(f"{label} {'cleanup' if delete else 'verification'} failed safely: {exc}") from exc


def verify_owned_tree_path(
    target_dir: Path, *, allowed_relpaths: frozenset[str], protected: Sequence[Path] = (),
    label: str = "cleanup_dir", expected_id: tuple[int, int] | None = None,
    expected_parent_id: tuple[int, int] | None = None,
    expected_file_ids: Mapping[str, tuple[int, int]] | None = None,
) -> bool:
    """Non-``dir_fd`` counterpart of :func:`verify_owned_tree_at`."""
    return _owned_tree_op_path(
        target_dir, allowed_relpaths=allowed_relpaths, protected=protected, label=label, delete=False,
        expected_id=expected_id, expected_parent_id=expected_parent_id, expected_file_ids=expected_file_ids,
    )


def cleanup_owned_tree_path(
    target_dir: Path, *, allowed_relpaths: frozenset[str], protected: Sequence[Path] = (),
    label: str = "cleanup_dir", expected_id: tuple[int, int] | None = None,
    expected_parent_id: tuple[int, int] | None = None,
    expected_file_ids: Mapping[str, tuple[int, int]] | None = None,
) -> None:
    """Non-``dir_fd`` counterpart of :func:`cleanup_owned_tree_at`."""
    _owned_tree_op_path(
        target_dir, allowed_relpaths=allowed_relpaths, protected=protected, label=label, delete=True,
        expected_id=expected_id, expected_parent_id=expected_parent_id, expected_file_ids=expected_file_ids,
    )


def safe_cleanup_owned_dir(
    target_dir: Path, *, controlled_root: Path, protected: Sequence[Path],
    allowed_filenames: frozenset[str], label: str = "cleanup_dir",
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
) -> None:
    """Remove an owned flat artifact directory anchored under *controlled_root* (``dir_fd`` on POSIX, pinned fallback otherwise)."""
    root_res = validate_output_path(
        controlled_root, label=f"{label}_root", protected=protected, expect_dir=True,
        mount_root=mount_root, expected_mount_id=expected_mount_id,
    )
    target_res = validate_output_path(
        target_dir, label=label, protected=protected, must_be_under=root_res, expect_dir=True,
        mount_root=mount_root, expected_mount_id=expected_mount_id,
    )
    if target_res == root_res: raise ValueError(f"{label} must be a strict subdirectory of {root_res}")
    if not os.path.lexists(target_res): return
    if supports_anchored_dir_fd():
        with open_anchored_dir(
            target_res.parent, protected=protected, label=f"{label}_parent", must_be_under=root_res,
            mount_root=mount_root, expected_mount_id=expected_mount_id, create=False, for_parent=True,
        ) as (parent_fd, _, _):
            cleanup_owned_tree_at(parent_fd, target_res.name, allowed_relpaths=allowed_filenames, protected=protected, label=label)
        return
    _, parent_id = ensure_dir_identity_path(
        target_res.parent, protected=protected, label=f"{label}_parent", must_be_under=root_res,
        mount_root=mount_root, expected_mount_id=expected_mount_id, create=False, for_parent=True,
    )
    cleanup_owned_tree_path(target_res, allowed_relpaths=allowed_filenames, protected=protected, label=label, expected_parent_id=parent_id)


_UNSET_FILE_ID: Any = object()


def _write_bytes_no_dir_fd(
    raw_target: str | Path, data: bytes, *, protected: Sequence[Path],
    label: str, must_be_under: Path | None, expected_under_id: tuple[int, int] | None,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
    expected_file_id: Any = _UNSET_FILE_ID,
) -> tuple[Path, tuple[int, int], tuple[int, int]]:
    if expected_under_id is not None and must_be_under is None:
        raise ValueError(f"{label} expected_under_id requires must_be_under")
    resolved = _validate_output_path_base(
        raw_target, label=label, protected=protected, must_be_under=must_be_under, expect_dir=False,
    )
    mount_info = _resolve_effective_mount(
        resolved, mount_root=mount_root, expected_mount_id=expected_mount_id, label=label, allow_equal=False,
    )
    mount_res, mount_id = mount_info if mount_info is not None else (None, None)
    protected_ids, must_res = _protected_stat_ids(protected, label), (must_be_under.resolve() if must_be_under is not None else None)
    parent_res, parent_id = ensure_dir_identity_path(
        resolved.parent, protected=protected, label=f"{label}_parent",
        must_be_under=must_be_under, expected_under_id=expected_under_id,
        mount_root=mount_res, expected_mount_id=mount_id, create=True, for_parent=True,
    )
    target_path, tmp_path = parent_res / resolved.name, parent_res / f".{resolved.stem}-{os.getpid()}-{secrets.token_hex(6)}.tmp"

    def _check_leaf() -> None:
        try:
            cur_leaf_id: tuple[int, int] | None = assert_lstat_id(target_path, is_dir=False, label=f"{label} leaf", protected_ids=protected_ids)
        except FileNotFoundError:
            cur_leaf_id = None
        if expected_file_id is not _UNSET_FILE_ID and cur_leaf_id != expected_file_id:
            raise ValueError(f"{label} leaf identity drifted: {resolved}")

    with ExitStack() as stack:
        verify_base: Callable[[], None] | None = None
        if must_res is not None and must_res != parent_res:
            _, verify_base = stack.enter_context(pin_directory_path(must_res, expected_under_id, label=f"{label} base directory", protected_ids=protected_ids))
        verify_mount: Callable[[], None] | None = None
        if mount_res is not None and mount_id is not None and mount_res != parent_res:
            _, verify_mount = stack.enter_context(pin_directory_path(mount_res, mount_id, label=f"{label} mount_root"))
        _, verify_parent = stack.enter_context(pin_directory_path(parent_res, parent_id, label=f"{label} parent", protected_ids=protected_ids))
        try:
            _check_leaf()
            tmp_id = write_file_exclusive_path(tmp_path, data, mode=0o600)
        except OSError as exc:
            raise ValueError(f"{label} anchored write failed: {exc}") from exc
        try:
            verify_parent()
            if verify_base is not None: verify_base()
            if mount_res is not None:
                _assert_mount_active(mount_res, label=label)
                if verify_mount is not None: verify_mount()
            assert_lstat_id(tmp_path, tmp_id, is_dir=False, label=f"{label} staged temp file")
            _check_leaf()
            os.replace(tmp_path, target_path)
            verify_parent()
            assert_lstat_id(target_path, tmp_id, is_dir=False, label=label, protected_ids=protected_ids)
        except (OSError, ValueError) as exc:
            note = ""
            try:
                verify_parent()
                assert_lstat_id(tmp_path, tmp_id, is_dir=False, label=label)
                os.unlink(tmp_path)
            except FileNotFoundError: pass
            except ValueError: note = f"; staged file {tmp_path.name!r} identity drifted and was left untouched"
            except OSError as uexc: note = f"; cleanup unlink failed: {uexc}"
            if isinstance(exc, ValueError) and not note: raise
            raise ValueError(f"{label} anchored write failed: {exc}{note}") from exc
    return target_path, parent_id, tmp_id


def write_bytes_anchored_with_ids(
    raw_target: str | Path, data: bytes, *, protected: Sequence[Path],
    label: str = "output_file", must_be_under: Path | None = None,
    expected_under_id: tuple[int, int] | None = None,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
    expected_file_id: Any = _UNSET_FILE_ID,
) -> tuple[Path, tuple[int, int], tuple[int, int]]:
    """Atomically write *data* via anchored I/O and return ``(resolved_path, parent_id, committed_file_id)``."""
    if not supports_anchored_dir_fd():
        return _write_bytes_no_dir_fd(
            raw_target, data, protected=protected, label=label,
            must_be_under=must_be_under, expected_under_id=expected_under_id,
            mount_root=mount_root, expected_mount_id=expected_mount_id,
            expected_file_id=expected_file_id,
        )
    if expected_under_id is not None and must_be_under is None:
        raise ValueError(f"{label} expected_under_id requires must_be_under")
    resolved = _validate_output_path_base(
        raw_target, label=label, protected=protected, must_be_under=must_be_under, expect_dir=False,
    )
    mount_info = _resolve_effective_mount(
        resolved, mount_root=mount_root, expected_mount_id=expected_mount_id, label=label, allow_equal=False,
    )
    mount_res, mount_id = mount_info if mount_info is not None else (None, None)
    protected_ids = _protected_stat_ids(protected, label)
    tmp_name = f".{resolved.stem}-{os.getpid()}-{secrets.token_hex(6)}.tmp"
    with open_anchored_dir(
        resolved.parent, protected=protected, label=f"{label}_parent",
        must_be_under=must_be_under, expected_under_id=expected_under_id,
        mount_root=mount_res, expected_mount_id=mount_id, create=True, for_parent=True,
    ) as (cur_fd, _, parent_id):
        def _check_leaf_at() -> None:
            try:
                lst = os.stat(resolved.name, dir_fd=cur_fd, follow_symlinks=False)
                cur_leaf_id: tuple[int, int] | None = (lst.st_dev, lst.st_ino)
                if not stat.S_ISREG(lst.st_mode) or cur_leaf_id in protected_ids:
                    raise ValueError(f"{label} leaf is unsafe or matches protected file: {resolved}")
            except FileNotFoundError:
                cur_leaf_id = None
            except OSError as exc:
                raise ValueError(f"{label} anchored write failed: {exc}") from exc
            if expected_file_id is not _UNSET_FILE_ID and cur_leaf_id != expected_file_id:
                raise ValueError(f"{label} leaf identity drifted: {resolved}")

        _check_leaf_at()
        tmp_id = write_file_at(cur_fd, tmp_name, data, mode=0o600, label=label)
        try:
            if mount_res is not None and mount_id is not None:
                verify_mount_root(mount_res, expected_id=mount_id, label=label)
            tst = os.stat(tmp_name, dir_fd=cur_fd, follow_symlinks=False)
            if not stat.S_ISREG(tst.st_mode) or (tst.st_dev, tst.st_ino) != tmp_id:
                raise ValueError(f"{label} staged temp file drifted before rename; left {tmp_name!r} untouched")
            _check_leaf_at()
            os.rename(tmp_name, resolved.name, src_dir_fd=cur_fd, dst_dir_fd=cur_fd)
        except (OSError, ValueError) as exc:
            cleanup_note = ""
            try:
                cst = os.stat(tmp_name, dir_fd=cur_fd, follow_symlinks=False)
                if stat.S_ISREG(cst.st_mode) and (cst.st_dev, cst.st_ino) == tmp_id:
                    os.unlink(tmp_name, dir_fd=cur_fd)
                else:
                    cleanup_note = f"; staged file {tmp_name!r} identity drifted and was left untouched"
            except FileNotFoundError:
                pass
            except OSError as uexc:
                cleanup_note = f"; cleanup unlink failed: {uexc}"
            if isinstance(exc, ValueError) and not cleanup_note:
                raise
            raise ValueError(f"{label} anchored write failed: {exc}{cleanup_note}") from exc
    return resolved, parent_id, tmp_id


def write_bytes_anchored(
    raw_target: str | Path, data: bytes, *, protected: Sequence[Path],
    label: str = "output_file", must_be_under: Path | None = None,
    expected_under_id: tuple[int, int] | None = None,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
    expected_file_id: Any = _UNSET_FILE_ID,
) -> Path:
    """Atomically write *data* anchored via ``dir_fd`` on POSIX or identity-checked atomic replace otherwise."""
    return write_bytes_anchored_with_ids(
        raw_target, data, protected=protected, label=label,
        must_be_under=must_be_under, expected_under_id=expected_under_id,
        mount_root=mount_root, expected_mount_id=expected_mount_id,
        expected_file_id=expected_file_id,
    )[0]
