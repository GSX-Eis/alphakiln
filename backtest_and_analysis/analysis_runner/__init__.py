"""Modular execution helpers extracted from ``run_analysis_main``."""
from __future__ import annotations

import logging
import sys
from typing import Any

logger = logging.getLogger("run_analysis_main")


def _active_facade() -> Any:
    for mod_name in ("run_analysis_main", "__main__", "__mp_main__"):
        mod = sys.modules.get(mod_name)
        if mod is not None and "_publish_daily_bar_evaluation" in mod.__dict__:
            return mod
    return sys.modules.get("run_analysis_main")


def facade_attr(name: str, default: Any) -> Any:
    """Resolve ``name`` from the active ``run_analysis_main`` facade when loaded."""
    facade = _active_facade()
    if facade is not None and name in facade.__dict__:
        return facade.__dict__[name]
    return default


def active_logger() -> logging.Logger:
    """Return the active facade logger so CLI runs preserve ``__main__``/``__mp_main__`` naming."""
    return facade_attr("logger", logger)


from .batch_workers import (  # noqa: E402
    _MAX_PRELOAD_WARMUP_DAYS,
    _WORKER_STATE,
    _WORKER_THREAD_VARS,
    _SchemeBOnlyWriter,
    _cleanup_worker,
    _execute_batch_tasks,
    _init_worker,
    _memory_info_mb,
    _precalculate_dynamic_pools,
    _preload_probe_panels,
    _preload_shared_context_for_batch,
    _resolve_dynamic_factor_start,
    _run_worker_task,
    _safe_preload_start_dates,
    _validate_materialize_pool_contract,
    _worker_thread_env,
    parse_dynamic_pool_config,
    resolve_max_workers,
)
from .cache_and_persistence import (  # noqa: E402
    DUCKDB_AVAILABLE,
    FACTOR_VALUES_BINDING_SCHEMA_VERSION,
    POOL_SNAPSHOT_CONTRACT,
    _ISO_DATE_RE,
    _close_factor_duckdb_handles,
    _compact_combined_results,
    _extract_factor_values_binding_record,
    _factor_data_start_date,
    _jsonable,
    _load_factor_value_cache,
    _load_pool_snapshot,
    _normalize_iso_date,
    _persist_analysis_outputs,
    _persist_duckdb_metrics,
    _persist_materialized_factor_values,
    _pool_snapshot_fingerprint,
    _resolve_factor_source_sha256,
    _save_pool_snapshot,
    _sha256_file,
    _validate_factor_values_bindings,
    _write_factor_values_bindings,
    log_pool_statistics,
    wait_for_db_connection,
    wait_for_result_db_write_slot,
)
from .daily_evaluation import (  # noqa: E402
    _DEFAULT_ALPHALENS_RUNNER,
    _should_skip_batch_return_precompute,
    _align_daily_factor_and_pricing,
    _attach_trading_calendar_attr,
    _build_daily_evaluation_panel,
    _compute_mining_only_ic,
    _default_daily_execution_profile,
    _evaluate_daily_with_engine,
    _fetch_batch_pricing,
    _fetcher_kwargs,
    _format_cross_section_results,
    _init_batch_context,
    _label_daily_returns_with_labeler,
    _merge_evaluation_results,
    _minimal_evaluation_results,
    _normalize_dt_frame,
    _normalize_forward_returns_df,
    _prepare_daily_clean_factor,
    _pricing_series_to_wide,
    _record_analysis_statistics,
    _required_future_sessions,
    _resolve_batch_forward_returns,
    _resolve_eval_params,
    _run_causal_gate_for_factor,
    _summarize_numeric_frame,
    _use_legacy_alphalens_adapter,
)
from .factor_execution import (  # noqa: E402
    _compute_and_filter_dynamic_factor,
    _evaluate_and_persist_dynamic_factor,
    _extract_pool_stock_filters,
    _fetch_and_validate_dynamic_pricing,
    _instantiate_dynamic_factor,
    _parse_dynamic_factor_setup,
    _run_dynamic_mining_only_branch,
    _validate_dynamic_factor_coverage,
    analyze_factor_dynamic,
    analyze_factor_static,
)

__all__ = [
    "DUCKDB_AVAILABLE",
    "FACTOR_VALUES_BINDING_SCHEMA_VERSION",
    "POOL_SNAPSHOT_CONTRACT",
    "_DEFAULT_ALPHALENS_RUNNER",
    "_ISO_DATE_RE",
    "_MAX_PRELOAD_WARMUP_DAYS",
    "_SchemeBOnlyWriter",
    "_WORKER_STATE",
    "_WORKER_THREAD_VARS",
    "_align_daily_factor_and_pricing",
    "_attach_trading_calendar_attr",
    "_build_daily_evaluation_panel",
    "_cleanup_worker",
    "_close_factor_duckdb_handles",
    "_compact_combined_results",
    "_compute_and_filter_dynamic_factor",
    "_compute_mining_only_ic",
    "_default_daily_execution_profile",
    "_evaluate_and_persist_dynamic_factor",
    "_evaluate_daily_with_engine",
    "_execute_batch_tasks",
    "_extract_factor_values_binding_record",
    "_extract_pool_stock_filters",
    "_factor_data_start_date",
    "_fetch_and_validate_dynamic_pricing",
    "_fetch_batch_pricing",
    "_fetcher_kwargs",
    "_format_cross_section_results",
    "_init_batch_context",
    "_init_worker",
    "_instantiate_dynamic_factor",
    "_jsonable",
    "_label_daily_returns_with_labeler",
    "_load_factor_value_cache",
    "_load_pool_snapshot",
    "_memory_info_mb",
    "_merge_evaluation_results",
    "_minimal_evaluation_results",
    "_normalize_dt_frame",
    "_normalize_forward_returns_df",
    "_normalize_iso_date",
    "_parse_dynamic_factor_setup",
    "_persist_analysis_outputs",
    "_persist_duckdb_metrics",
    "_persist_materialized_factor_values",
    "_pool_snapshot_fingerprint",
    "_precalculate_dynamic_pools",
    "_preload_probe_panels",
    "_preload_shared_context_for_batch",
    "_prepare_daily_clean_factor",
    "_pricing_series_to_wide",
    "_record_analysis_statistics",
    "_required_future_sessions",
    "_resolve_batch_forward_returns",
    "_resolve_dynamic_factor_start",
    "_resolve_eval_params",
    "_resolve_factor_source_sha256",
    "_run_causal_gate_for_factor",
    "_run_dynamic_mining_only_branch",
    "_run_worker_task",
    "_safe_preload_start_dates",
    "_save_pool_snapshot",
    "_sha256_file",
    "_summarize_numeric_frame",
    "_use_legacy_alphalens_adapter",
    "_validate_dynamic_factor_coverage",
    "_validate_factor_values_bindings",
    "_validate_materialize_pool_contract",
    "_worker_thread_env",
    "_write_factor_values_bindings",
    "active_logger",
    "analyze_factor_dynamic",
    "analyze_factor_static",
    "facade_attr",
    "log_pool_statistics",
    "logger",
    "parse_dynamic_pool_config",
    "resolve_max_workers",
    "wait_for_db_connection",
    "wait_for_result_db_write_slot",
]
