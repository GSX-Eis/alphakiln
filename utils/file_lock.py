"""Cross-platform advisory file locking (POSIX fcntl.flock / Windows LockFileEx & msvcrt.locking)."""

from __future__ import annotations

import errno
import os
import threading
import time
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms (e.g. Windows)
    _fcntl = None

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - non-Windows platforms
    _msvcrt = None

LOCK_SH = _fcntl.LOCK_SH if _fcntl is not None else 1
LOCK_EX = _fcntl.LOCK_EX if _fcntl is not None else 2
LOCK_NB = _fcntl.LOCK_NB if _fcntl is not None else 4
LOCK_UN = _fcntl.LOCK_UN if _fcntl is not None else 8

_LOCK_CONTENTION_ERRNOS = frozenset((
    errno.EACCES, errno.EDEADLK, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
))


def _resolve_fd(target: int | Any) -> int:
    if hasattr(target, "fileno"):
        return int(target.fileno())
    if isinstance(target, int) and not isinstance(target, bool):
        return target
    raise TypeError(f"argument must be an int, or have a fileno() method, not {type(target).__name__}")


def _win32_lock_available() -> bool:
    return os.name == "nt" and getattr(_msvcrt, "__name__", None) == "msvcrt"


def _win32_flock(fd: int, operation: int) -> None:  # pragma: no cover - Windows-only Win32 API
    import ctypes
    from ctypes import wintypes

    class _OverlappedOffset(ctypes.Structure):
        _fields_ = [("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD)]

    class _OverlappedUnion(ctypes.Union):
        _fields_ = [("DUMMYSTRUCTNAME", _OverlappedOffset), ("Pointer", ctypes.c_void_p)]

    class _Overlapped(ctypes.Structure):
        _anonymous_ = ("DUMMYUNIONNAME",)
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("DUMMYUNIONNAME", _OverlappedUnion),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    dw = wintypes.DWORD
    kernel32.LockFileEx.argtypes = [wintypes.HANDLE, dw, dw, dw, dw, ctypes.POINTER(_Overlapped)]
    kernel32.UnlockFileEx.argtypes = [wintypes.HANDLE, dw, dw, dw, ctypes.POINTER(_Overlapped)]
    kernel32.LockFileEx.restype = wintypes.BOOL
    kernel32.UnlockFileEx.restype = wintypes.BOOL

    handle = wintypes.HANDLE(_msvcrt.get_osfhandle(fd))
    overlapped = _Overlapped()
    if operation & LOCK_UN:
        if not kernel32.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(overlapped)):
            raise ctypes.WinError(ctypes.get_last_error())
        return
    if not (operation & (LOCK_EX | LOCK_SH)):
        raise ValueError(f"Unsupported lock operation: {operation!r}")
    flags = 0
    if operation & LOCK_EX:
        flags |= 0x00000002  # LOCKFILE_EXCLUSIVE_LOCK
    if operation & LOCK_NB:
        flags |= 0x00000001  # LOCKFILE_FAIL_IMMEDIATELY
    if not kernel32.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
        err = ctypes.get_last_error()
        win_exc = ctypes.WinError(err)
        if (operation & LOCK_NB) and err in (33, 32):  # ERROR_LOCK_VIOLATION / ERROR_SHARING_VIOLATION
            raise BlockingIOError(errno.EACCES, str(win_exc)) from win_exc
        raise win_exc


def _msvcrt_flock(fd: int, operation: int) -> None:
    assert _msvcrt is not None
    if operation & LOCK_UN:
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
        finally:
            os.lseek(fd, pos, os.SEEK_SET)
        return

    if not (operation & (LOCK_EX | LOCK_SH)):
        raise ValueError(f"Unsupported lock operation: {operation!r}")

    # shortcut: msvcrt only provides exclusive byte-range locks; LOCK_SH upgrades to exclusive on mock/legacy msvcrt.
    nonblocking = bool(operation & LOCK_NB)
    mode = _msvcrt.LK_NBLCK if nonblocking else _msvcrt.LK_LOCK
    pos = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        # Windows allows locking [0, 1) even on 0-byte files; lock before any write to avoid pre-lock race.
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                _msvcrt.locking(fd, mode, 1)
                break
            except OSError as exc:
                is_contention = (
                    isinstance(exc, PermissionError) or exc.errno in _LOCK_CONTENTION_ERRNOS
                )
                if nonblocking:
                    if is_contention:
                        raise BlockingIOError(exc.errno, exc.strerror) from exc
                    raise
                if not is_contention:
                    raise
                time.sleep(0.05)
    finally:
        os.lseek(fd, pos, os.SEEK_SET)


def flock(target: int | Any, operation: int) -> None:
    """Acquire or release an advisory file lock on a descriptor or file object."""
    if _fcntl is not None:
        _fcntl.flock(target, operation)
        return
    if _win32_lock_available():  # pragma: no cover - real Windows only
        _win32_flock(_resolve_fd(target), operation)
        return
    if _msvcrt is not None:
        _msvcrt_flock(_resolve_fd(target), operation)
        return
    raise RuntimeError(
        "No supported file locking backend available (neither fcntl nor msvcrt)"
    )


@contextmanager
def locked(target: int | Any, operation: int) -> Iterator[None]:
    """Acquire an advisory lock and guarantee explicit unlock on exit."""
    flock(target, operation)
    try:
        yield
    finally:
        flock(target, LOCK_UN)


def subprocess_lease_kwargs(leases: Sequence[int]) -> dict[str, Any]:
    """Return Popen/run kwargs for output lease propagation across POSIX and Windows.

    # shortcut: Win32 LockFileEx locks belong to the locking process and do not transfer
    # via handle inheritance. Synchronous execution_environment callers keep parent
    # shared locks held while children acquire shared locks in process_output_environment;
    # orphaned children before binding lack POSIX fd-inheritance protection on Windows.
    """
    if os.name == "nt":
        return {}
    return {"pass_fds": tuple(leases)}


_LOCKS_GUARD, _FETCHER_LOCKS, _FALLBACK_LOCK = threading.Lock(), weakref.WeakKeyDictionary(), threading.RLock()


def fetcher_lock(target: Any) -> Any:
    """Return a reentrant lock serializing DuckDB operations on a shared fetcher or connection."""
    if target is None:
        return nullcontext()
    with _LOCKS_GUARD:
        if (lock := _FETCHER_LOCKS.get(target)) is None:
            try:
                lock = _FETCHER_LOCKS[target] = threading.RLock()
            except TypeError:
                return _FALLBACK_LOCK
        return lock
