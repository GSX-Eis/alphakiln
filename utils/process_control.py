"""Shared subprocess environment allowlist and process-group termination utilities."""
from __future__ import annotations

import os
import signal
import time

SAFE_HOST_ENV_KEYS: frozenset[str] = frozenset({
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "USER", "LOGNAME",
    "VIRTUAL_ENV", "CONDA_PREFIX", "SYSTEMROOT", "COMSPEC", "PATHEXT", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
})


def kill_process_group(pgid: int) -> None:
    """Terminate an entire process group by PGID (SIGTERM then SIGKILL)."""
    kill_fn = os.killpg if hasattr(os, "killpg") else os.kill
    try:
        kill_fn(pgid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass
    time.sleep(0.5)
    sig_kill = getattr(signal, "SIGKILL", signal.SIGTERM)
    try:
        kill_fn(pgid, sig_kill)
    except (OSError, ProcessLookupError):
        pass


__all__ = ["SAFE_HOST_ENV_KEYS", "kill_process_group"]
