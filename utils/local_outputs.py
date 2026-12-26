"""Owned local outputs: durable work/reports, disposable scratch, leased caches."""

from __future__ import annotations

import errno
import json
import math
import os
import re
import shutil
import stat
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from numbers import Integral, Real
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from utils import file_lock


def _default_protected_paths(*, include_env_bindings: bool = True) -> tuple[Path, ...]:
    from utils.protected_paths import collect_protected_readonly_paths

    checkout = Path(__file__).resolve().parents[1]
    has_repo = any((checkout / rel).exists() for rel in ("targets/jq_cloud/_runtime", "backtest_and_analysis"))
    return collect_protected_readonly_paths(
        repo_root=checkout if has_repo else None,
        include_env=True,
        include_env_bindings=include_env_bindings,
    )


def check_output_directory(
    path: Path, *, overwrite: bool, protected: Sequence[Path] | None = None,
) -> Path:
    from utils.protected_paths import validate_output_path

    raw = Path(path).expanduser()
    if raw.is_symlink() or (raw.exists() and not raw.is_dir()):
        raise ValueError(f"Output must be a directory, not a file or symlink: {raw}")
    eff_protected = _default_protected_paths() if protected is None else protected
    resolved = validate_output_path(raw, label="output_dir", protected=eff_protected, expect_dir=True)
    if resolved.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {resolved}; pass --overwrite or choose a new directory")
    ancestor = next(parent for parent in (resolved, *resolved.parents) if parent.exists())
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError(f"Output directory is not writable: {resolved}")
    return resolved


def new_run_directory(root: Path) -> Path:
    """Reserve a distinct directory without a check-then-create race."""
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix="run-", dir=root.resolve()))


def _verify_regular_lock_file(fd: int, lock_path: Path, *, check_lstat: bool) -> None:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("invalid lock file")
    if check_lstat:
        lst = os.lstat(lock_path)
        if stat.S_ISLNK(lst.st_mode) or (
            st.st_ino and (lst.st_dev, lst.st_ino) != (st.st_dev, st.st_ino)
        ):
            raise ValueError("invalid lock file")


@contextmanager
def reserve_output_directory(
    target: Path, *, overwrite: bool, protected: Sequence[Path] | None = None,
) -> Iterator[None]:
    """Reserve an explicit output and serialize cooperating writers."""
    from utils.protected_paths import is_link_stat, validate_output_path

    raw_target = Path(target).expanduser()
    if raw_target.is_symlink() or (raw_target.exists() and not raw_target.is_dir()):
        raise ValueError(f"Output directory must be a directory, not a file or symlink: {raw_target}")
    eff_protected = _default_protected_paths() if protected is None else protected
    target = validate_output_path(raw_target, label="output_dir", protected=eff_protected, expect_dir=True)
    try:
        target.mkdir(parents=True, exist_ok=overwrite)
    except FileExistsError as exc:
        if target.is_dir() and not target.is_symlink():
            raise FileExistsError(f"Output already exists: {target}; pass --overwrite or choose a new directory") from exc
        raise ValueError(f"Output directory must be a directory, not a file or symlink: {target}") from exc
    if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
        fd = os.open(target, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            file_lock.flock(fd, file_lock.LOCK_EX)
            yield
        finally:
            os.close(fd)
        return
    if target.is_symlink() or not target.is_dir():
        raise ValueError(f"Output directory must be a directory, not a file or symlink: {target}")
    lock_path = target / ".reserve.lock"
    try:
        if is_link_stat(os.lstat(lock_path)):
            raise ValueError(f"Invalid reserve lock file: {lock_path}")
    except FileNotFoundError:
        pass
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        _verify_regular_lock_file(fd, lock_path, check_lstat=True)
        with file_lock.locked(fd, file_lock.LOCK_EX):
            yield
    finally:
        os.close(fd)


def _check_demo_dest_stat(st: os.stat_result, dest: Path, protected_ids: set[tuple[int, int]]) -> None:
    from utils.protected_paths import is_link_stat

    if is_link_stat(st):
        raise ValueError(f"Cannot replace symlinked output file: {dest}")
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(f"Cannot replace output file with an existing directory: {dest}")
    if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) in protected_ids:
        raise ValueError(f"Cannot replace protected or non-regular output file: {dest}")


def _collect_stage_regular_fd(dir_fd: int, prefix: str, protected_ids: set[tuple[int, int]]) -> list[str]:
    out: list[str] = []
    for name in sorted(os.listdir(dir_fd)):
        rel = f"{prefix}/{name}" if prefix else name
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        if (st.st_dev, st.st_ino) in protected_ids:
            raise ValueError(f"demo_stage entry {rel!r} matches a protected identity")
        if stat.S_ISREG(st.st_mode):
            out.append(rel)
        elif stat.S_ISDIR(st.st_mode):
            sub_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
            try: out.extend(_collect_stage_regular_fd(sub_fd, rel, protected_ids))
            finally: os.close(sub_fd)
        else:
            raise ValueError(f"demo_stage contains unsafe entry {rel!r}")
    return out


def _collect_stage_regular_path(cur_dir: Path, prefix: str, protected_ids: set[tuple[int, int]]) -> dict[str, tuple[int, int]]:
    from utils.protected_paths import is_link_stat

    out: dict[str, tuple[int, int]] = {}
    for name in sorted(os.listdir(cur_dir)):
        rel, entry = (f"{prefix}/{name}" if prefix else name), cur_dir / name
        st = os.lstat(entry)
        eid = (st.st_dev, st.st_ino)
        if is_link_stat(st) or eid in protected_ids:
            raise ValueError(f"demo_stage entry {rel!r} is unsafe or matches a protected identity")
        if stat.S_ISREG(st.st_mode):
            out[rel] = eid
        elif stat.S_ISDIR(st.st_mode):
            out.update(_collect_stage_regular_path(entry, rel, protected_ids))
        else:
            raise ValueError(f"demo_stage contains unsafe entry {rel!r}")
    return out


@contextmanager
def stage_demo_output(target: Path, *, overwrite: bool) -> Iterator[Path]:
    """Replace only generated files anchored to pre-verified directory identity and publish the completion marker last."""
    from utils.protected_paths import (
        assert_lstat_id, cleanup_owned_tree_at, cleanup_owned_tree_path, ensure_dir_identity_path,
        mkdir_temp_at, open_anchored_dir, pin_directory_path, supports_anchored_dir_fd, validate_output_path,
    )

    eff_protected = _default_protected_paths()
    protected_ids: set[tuple[int, int]] = set()
    for prot in eff_protected:
        try: pst = os.stat(prot); protected_ids.add((pst.st_dev, pst.st_ino))
        except FileNotFoundError: pass
    resolved = validate_output_path(target, label="output_dir", protected=eff_protected, expect_dir=True)
    summary = "summary.json"
    with reserve_output_directory(resolved, overwrite=overwrite, protected=eff_protected):
        if supports_anchored_dir_fd():
            with open_anchored_dir(resolved, protected=eff_protected, label="output_dir", create=False) as (root_fd, resolved_root, root_id):
                stage_name, stage_fd, stage_id = mkdir_temp_at(root_fd, ".demo-", label="demo_stage")
                staged = resolved_root / stage_name
                try:
                    yield staged
                    if (os.fstat(root_fd).st_dev, os.fstat(root_fd).st_ino) != root_id or (os.fstat(stage_fd).st_dev, os.fstat(stage_fd).st_ino) != stage_id:
                        raise ValueError(f"demo publish directory identity drifted: {resolved_root}")
                    entries = sorted(os.listdir(stage_fd))
                    if summary not in entries:
                        raise RuntimeError("Demo did not produce a summary")
                    publish_names = [n for n in entries if n not in (summary, ".reserve.lock")] + [summary]
                    for name in publish_names:
                        sst = os.stat(name, dir_fd=stage_fd, follow_symlinks=False)
                        if not stat.S_ISREG(sst.st_mode) or (sst.st_dev, sst.st_ino) in protected_ids:
                            raise RuntimeError("Demo did not produce a summary") if name == summary else ValueError(f"Staged demo output is not a safe regular file: {staged / name}")
                        try: _check_demo_dest_stat(os.stat(name, dir_fd=root_fd, follow_symlinks=False), resolved_root / name, protected_ids)
                        except FileNotFoundError: pass
                    try: os.unlink(summary, dir_fd=root_fd)
                    except FileNotFoundError: pass
                    for name in publish_names:
                        os.replace(name, name, src_dir_fd=stage_fd, dst_dir_fd=root_fd)
                finally:
                    try:
                        remaining = _collect_stage_regular_fd(stage_fd, "", protected_ids)
                        cleanup_owned_tree_at(root_fd, stage_name, allowed_relpaths=frozenset(remaining), protected=eff_protected, label="demo_stage", child_fd=stage_fd, expected_id=stage_id)
                    except ValueError: pass
                    finally: os.close(stage_fd)
            return

        resolved_root, root_id = ensure_dir_identity_path(resolved, protected=eff_protected, label="output_dir", create=False)
        with pin_directory_path(resolved_root, root_id, label="output_dir", protected_ids=protected_ids) as (_, verify_root):
            staged = Path(mkdtemp(prefix=".demo-", dir=resolved_root))
            verify_root()
            stage_id = assert_lstat_id(staged, is_dir=True, label="demo_stage", protected_ids=protected_ids)
            stage_pin = ExitStack()
            try:
                _, verify_stage = stage_pin.enter_context(pin_directory_path(staged, stage_id, label="demo_stage", protected_ids=protected_ids))
                yield staged
                verify_root(); verify_stage()
                entries = sorted(os.listdir(staged))
                if summary not in entries:
                    raise RuntimeError("Demo did not produce a summary")
                publish_names = [n for n in entries if n not in (summary, ".reserve.lock")] + [summary]
                staged_ids: dict[str, tuple[int, int]] = {}
                for name in publish_names:
                    try: staged_ids[name] = assert_lstat_id(staged / name, is_dir=False, label=f"demo_stage/{name}", protected_ids=protected_ids)
                    except ValueError:
                        if name == summary: raise RuntimeError("Demo did not produce a summary") from None
                        raise
                    try: _check_demo_dest_stat(os.lstat(resolved_root / name), resolved_root / name, protected_ids)
                    except FileNotFoundError: pass
                verify_root(); verify_stage()
                try:
                    assert_lstat_id(resolved_root / summary, is_dir=False, label=summary, protected_ids=protected_ids)
                    os.unlink(resolved_root / summary)
                except FileNotFoundError: pass
                for name in publish_names:
                    verify_root(); verify_stage()
                    assert_lstat_id(staged / name, staged_ids[name], is_dir=False, label=name, protected_ids=protected_ids)
                    os.replace(staged / name, resolved_root / name)
            finally:
                try: verify_root(); rem_ids: dict[str, tuple[int, int]] | None = _collect_stage_regular_path(staged, "", protected_ids)
                except (OSError, ValueError): rem_ids = None
                stage_pin.close()
                if rem_ids is not None:
                    try:
                        verify_root()
                        cleanup_owned_tree_path(staged, allowed_relpaths=frozenset(rem_ids), protected=eff_protected, label="demo_stage", expected_id=stage_id, expected_parent_id=root_id, expected_file_ids=rem_ids)
                    except (OSError, ValueError): pass


def json_compatible(payload: Any) -> Any:
    """Recursively encode non-finite numeric evidence as explicit JSON nulls."""
    if isinstance(payload, bool) or payload is None or isinstance(payload, str):
        return payload
    if isinstance(payload, Integral):
        return int(payload)
    if isinstance(payload, Real):
        value = float(payload)
        return value if math.isfinite(value) else None
    if isinstance(payload, Mapping):
        return {key: json_compatible(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [json_compatible(value) for value in payload]
    return payload


def write_json(
    path: str | Path,
    payload: Any,
    *,
    protected: Sequence[Path] | None = None,
    must_be_under: Path | None = None,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
) -> None:
    """Atomically persist strict JSON via anchored I/O while leaving in-memory research values untouched."""
    from utils.protected_paths import write_bytes_anchored

    encoded = (
        json.dumps(
            json_compatible(payload),
            ensure_ascii=False,
            indent=2,
            default=str,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    eff_protected = _default_protected_paths() if protected is None else protected
    target_path = Path(path)
    write_bytes_anchored(
        target_path,
        encoded,
        protected=eff_protected,
        label=target_path.name or "output_json",
        must_be_under=must_be_under,
        mount_root=mount_root,
        expected_mount_id=expected_mount_id,
    )


MARKER = ".managed-output.json"
VERSION = "local_output.v2"
KINDS = {"temporary": "tmp", "cache": "cache"}


def output_root(task_root: str | Path | None = None) -> Path:
    """Explicit caller root, then runner binding, then workspace or checkout."""
    explicit = task_root or os.environ.get("ALPHAKILN_ROOT")
    if explicit:
        return Path(explicit).resolve()
    checkout = Path(__file__).resolve().parents[1].resolve()
    cwd = Path.cwd().resolve()
    if (
        any(part in ("site-packages", "dist-packages") for part in checkout.parts)
        or not cwd.is_relative_to(checkout)
    ):
        return cwd
    return checkout


def output_directory(
    task_root: Path, category: str, name: str = "", *, create: bool = True
) -> Path:
    if category not in {"work", "reports", "tmp", "cache"}:
        raise ValueError(f"unsupported output category: {category}")
    if name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", name):
        raise ValueError(
            "output identity must be 1–160 letters, digits, dots, underscores or hyphens"
        )
    root = output_root(task_root)
    path = root
    for part in (category, *([name] if name else [])):
        path /= part
        if path.is_symlink():
            raise ValueError(f"output directory cannot be a symlink: {path}")
        if path.exists() and not path.is_dir():
            raise ValueError(f"output directory is not a directory: {path}")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def output_lock(
    root: Path,
    *,
    exclusive: bool = False,
    create: bool = True,
    metadata: bool = False,
    wait_seconds: float = 0,
) -> Iterator[int | None]:
    # Category locks protect legacy users and directory creation/removal;
    # v2 producers hold an inherited entry lock during computation.
    lock_path = root / (".metadata.lock" if metadata else ".gc.lock")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow and (root.is_symlink() or lock_path.is_symlink()):
        raise ValueError("invalid output lease file")
    flags = os.O_RDWR | nofollow | (os.O_CREAT if create else 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except FileNotFoundError:
        yield None
        return
    try:
        _verify_regular_lock_file(fd, lock_path, check_lstat=not nofollow)
        mode = file_lock.LOCK_EX if exclusive or metadata else file_lock.LOCK_SH
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                file_lock.flock(fd, mode | (file_lock.LOCK_NB if exclusive and not metadata else 0))
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    yield None
                    return
                time.sleep(min(0.1, remaining))
        # Closing, rather than LOCK_UN, keeps an inherited child lease alive on POSIX.
        # shortcut: on Windows, synchronous parents hold the lock while children re-acquire
        # their own shared lock in process_output_environment (see file_lock.subprocess_lease_kwargs).
        yield fd
    finally:
        os.close(fd)


def read_output_marker(path: Path, kind: str) -> dict:
    marker = path / MARKER
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("unmanaged")
    value = json.loads(marker.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_version") not in {"local_output.v1", VERSION}
        or value.get("kind") != kind
        or value.get("identity") != path.name
        or value.get("state") not in {"running", "completed", "failed"}
        or value.get("disposable") is not True
    ):
        raise ValueError("invalid ownership marker")
    cleanup = value.get("cleanup")
    if cleanup is not None and (
        not isinstance(cleanup, dict)
        or not isinstance(cleanup.get("id"), str)
        or not re.fullmatch(r"[0-9a-f]{32}", cleanup["id"])
        or type(cleanup.get("bytes_before")) is not int
        or cleanup["bytes_before"] < 0
    ):
        raise ValueError("invalid cleanup marker")
    return value


def _rmtree_ignore_enoent(path: Path) -> None:
    """Remove a disposable directory tree while tolerating ENOENT races (e.g., exFAT ._* files)."""
    def _on_error(_func, _target, exc):
        if isinstance(exc, FileNotFoundError) or getattr(exc, "errno", None) == errno.ENOENT:
            return
        raise exc

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_error)
    else:
        shutil.rmtree(path, onerror=lambda func, target, exc_info: _on_error(func, target, exc_info[1]))


@contextmanager
def managed_output(
    task_root: str | Path | None, purpose: str, *, kind: str = "temporary"
) -> Iterator[tuple[Path, int]]:
    """Lease scratch/cache bytes, never frozen inputs or resumable research state.

    Subprocess owners must pass the returned fd in pass_fds. Crashed/incomplete
    temporary operations remain uncollectable until their outcome is known.
    """
    if kind not in KINDS:
        raise ValueError("only temporary and cache outputs can be managed")
    task_root = output_root(task_root)
    root = output_directory(task_root, KINDS[kind])
    identity = f"{purpose}-{uuid.uuid4().hex[:12]}" if kind == "temporary" else purpose
    path = output_directory(task_root, KINDS[kind], identity, create=False)
    # Upgrade only when legacy readers are idle; old collectors reject v2.
    with output_lock(root, exclusive=True) as upgrade_fd:
        if upgrade_fd is not None and path.exists():
            previous = read_output_marker(path, kind)
            if previous["schema_version"] != VERSION and not previous.get("cleanup"):
                previous["schema_version"] = VERSION
                write_json(path / MARKER, previous)
    with ExitStack() as leases:
        category = ExitStack()
        leases.callback(category.close)
        fd = category.enter_context(output_lock(root))
        with output_lock(root, metadata=True):
            if path.exists():
                previous = read_output_marker(path, kind)
                if previous.get("cleanup"):
                    raise ValueError(
                        "output cleanup is incomplete; resume outputs-gc before reuse"
                    )
            else:
                previous = {}
            path.mkdir(exist_ok=True)
            now = time.time()
            marker = {
                "schema_version": previous.get("schema_version", VERSION),
                "identity": identity,
                "kind": kind,
                "purpose": purpose,
                "disposable": True,
                "created_at": previous.get("created_at", now),
                "last_used": now,
                "state": "running" if kind == "temporary" else "completed",
            }
            if marker["schema_version"] == VERSION:
                fd = leases.enter_context(output_lock(path))
            write_json(path / MARKER, marker)
        if fd is None:
            raise RuntimeError("could not acquire output lease")
        entry_root = path if marker["schema_version"] == VERSION else root
        if entry_root == path:
            category.close()
        try:
            yield path, fd
        except BaseException:
            with output_lock(entry_root, metadata=True):
                marker.update(
                    state="failed", finished_at=time.time(), last_used=time.time()
                )
                write_json(path / MARKER, marker)
            raise
        else:
            with output_lock(entry_root, metadata=True):
                marker.update(
                    state="completed", finished_at=time.time(), last_used=time.time()
                )
                write_json(path / MARKER, marker)
    if kind == "temporary":
        with output_lock(root, exclusive=True) as fd:
            if fd is not None and (path.is_symlink() or path.exists()):
                if path.is_symlink():
                    raise ValueError("temporary output changed into a symlink")
                read_output_marker(path, kind)
                with output_lock(path, exclusive=True) as entry_fd:
                    removable = entry_fd is not None
                # Close entry_fd before rmtree (Windows forbids deleting open files) while root lock blocks re-entry.
                if removable:
                    _rmtree_ignore_enoent(path)


@contextmanager
def cache_lease(path):
    """Protect existing managed caches even when a library is called directly."""
    if path:
        current = Path(path).expanduser().resolve()
        for candidate in (current, *current.parents):
            if candidate.parent.name == "cache" and (candidate / MARKER).exists():
                with managed_output(
                    candidate.parent.parent, candidate.name, kind="cache"
                ):
                    yield
                return
    # Explicit legacy caches remain unmanaged until their owner is established.
    yield
