"""In-process deterministic USDT-margined linear perpetual backtest backend."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from utils.contracts.execution_record import BackendId


class CryptoPerpNativeBackendAdapter:
    """In-process adapter registered under ``BackendId.CRYPTO_PERP_NATIVE``."""
    backend_id, implemented, in_process = BackendId.CRYPTO_PERP_NATIVE, True, True
    def lockfile_path(self) -> Path: return Path(__file__).resolve().parents[3] / "pyproject.toml"
    def runner_source_path(self) -> Path: return Path(__file__).resolve().parent / "engine.py"
    def prepare_job(self, job_dir: Path, run_spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> None: del job_dir, run_spec, inputs
    def build_command(self, env_dir: Path, job_dir: Path) -> Sequence[str]:
        from tools.backtest_backends.registry import BacktestBackendError
        raise BacktestBackendError("crypto_perp_native runs in-process and does not use an isolated subprocess")


from tools.backtest_backends.crypto_perp_native.engine import (  # noqa: E402
    CryptoPerpConfig, CryptoPerpRunResult, ENGINE_VERSION, run_crypto_perp_backtest,
)
__all__ = ["CryptoPerpConfig", "CryptoPerpNativeBackendAdapter", "CryptoPerpRunResult", "ENGINE_VERSION", "run_crypto_perp_backtest"]
