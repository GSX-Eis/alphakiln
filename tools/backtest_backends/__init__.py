"""External backtest backend framework: registry, managed envs, and subprocess launcher."""
from __future__ import annotations

from tools.backtest_backends.env import (
    ENV_ROOT_ENV_VAR, EnvCheckResult, check_env, env_dir_for, lease_env, repair_command_for, sha256_file, sync_env,
)
from tools.backtest_backends.importer import (
    ExecutionLossSummary, ExecutionRecordImportResult, ImportCheckId, ImportCheckItem,
    ImportVerificationOptions, LOSS_DEVIATIONS_FILENAME, LOSS_REPORT_FILENAME, LOSS_REPORT_SCHEMA_VERSION,
    VerificationPolicy, import_execution_record,
)
from tools.backtest_backends.launcher import (
    EXIT_CONFIG_ERROR, EXIT_RUNTIME_ERROR, EXIT_SUCCESS, FailureReason, LaunchResult,
    build_subprocess_env, compute_adapter_run_key, compute_run_key, launch_backend,
)
from tools.backtest_backends.registry import (
    BACKEND_REGISTRY, BacktestBackendAdapter, BacktestBackendError,
    BackendEnvironmentError, BackendNotImplementedError, BackendNotRegisteredError,
    InProcessBackendAdapter, SubprocessBackendAdapter, compute_runner_source_sha256, get_backend,
)
from tools.backtest_backends.snapshot import (
    BacktestSnapshotResult, SnapshotExportError, compute_stable_snapshot_sha256,
    export_backtest_snapshot, read_backtest_snapshot_manifest, select_contract_grid_bars,
)
from tools.backtest_backends.vnpy import VnpyBackendStub
