"""Placeholder adapter for vn.py (fail-closed; no vn.py dependency)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tools.backtest_backends.registry import BackendNotImplementedError
from utils.contracts.execution_record import BackendId

_MSG = "vnpy backtest backend is not implemented in Phase 1; refusing fallback (see docs/BACKTEST_BACKENDS.md)"


class VnpyBackendStub:
    """Reserved vn.py adapter placeholder that always fails closed."""
    backend_id: BackendId = BackendId.VNPY
    implemented: bool = False

    def lockfile_path(self) -> Path: raise BackendNotImplementedError(_MSG)
    def runner_source_path(self) -> Path: raise BackendNotImplementedError(_MSG)
    def prepare_job(self, job_dir: Path, run_spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> None:
        raise BackendNotImplementedError(_MSG)
    def build_command(self, env_dir: Path, job_dir: Path) -> Sequence[str]: raise BackendNotImplementedError(_MSG)
