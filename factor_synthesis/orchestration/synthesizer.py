"""FactorSynthesizer orchestration core and model-evidence diagnostic helpers."""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager, suppress
from dataclasses import asdict, replace
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backtest_and_analysis.alphalens_runner import (
    InsufficientCrossSectionAssets,
    MaxLossExceededError,
)
from backtest_and_analysis.evaluation import (
    EvaluationEngine,
    evaluate_interval_usability,
)
from backtest_and_analysis.evaluation.cross_section import bartlett_hac
from backtest_and_analysis.evaluation.labels import (
    resolve_daily_calendar,
    validate_daily_horizons,
)
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.types import interval_usability_payload
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from backtest_and_analysis.result_writer import ResultWriter
from utils.market_db.guards import require_single_market_db
from factor_synthesis.core import (
    LABEL_MODE_NEXT_REBALANCE_CLOSE,
    LABEL_MODE_NEXT_REBALANCE_OPEN,
    apply_feature_preprocessing as core_apply_feature_preprocessing,
    apply_dynamic_stock_pool_filter as core_apply_dynamic_stock_pool_filter,
    apply_skip_months as core_apply_skip_months,
    calculate_forward_returns as core_calculate_forward_returns,
    calculate_scheduled_price_returns as core_calculate_scheduled_price_returns,
    check_table_exists,
    compute_dynamic_pools_for_topk as core_compute_dynamic_pools_for_topk,
    compute_predict_period_dynamic_pools as core_compute_predict_period_dynamic_pools,
    cross_sectional_standardize,
    describe_skip_rules as core_describe_skip_rules,
    get_all_pool_stocks as core_get_all_pool_stocks,
    get_complete_price_data as core_get_complete_price_data,
    get_open_price_data as core_get_open_price_data,
    get_pricing_data as core_get_pricing_data,
    initialize_local_tables,
    load_factor_data as core_load_factor_data,
    load_market_cap_data as core_load_market_cap_data,
    parse_skip_rules as core_parse_skip_rules,
    process_raw_factor_df as core_process_raw_factor_df,
    resolve_label_definition as core_resolve_label_definition,
    skip_mask as core_skip_mask,
)
from factor_synthesis.factor_reader import PreloadedFactorPanelCache
from factor_synthesis.core.feature_preprocessor import restore_pandas_attrs, strip_pandas_attrs
from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError
from factor_synthesis.research_split import apply_research_split
from factor_synthesis.vectorbt_adapter import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
from factor_synthesis.vectorbt_adapter.utils import (
    compute_rebalance_dates, parse_rebalance_freq, weekly_bar_rebalance_dates,
)
from utils.time_axis import Frequency
from utils.config import load_pit_config
from utils.duckdb_results_writer import connect_read_only_with_retry
from utils.market_db.identity import slot_market_db_identity

from . import backtest_bridge as _backtest_bridge
from . import bundle_emitter as _bundle_emitter
from . import rolling_runner as _rolling_runner
from .rebalance_plan import (
    LabelSchedule, UnifiedRebalancePlanError, build_rebalance_plan,
)
from .backtest_bridge import (
    build_backtest_signature as _build_backtest_signature,
    merge_replay_scores_into_parent_cache as _merge_replay_scores_into_parent_cache,
    pure_blend_fallback_factor as _pure_blend_fallback_factor,
    safe_float as _safe_float,
)
from .bundle_emitter import (
    build_lasso_bundle_model as _build_lasso_bundle_model,
    build_lasso_selection_record as _build_lasso_selection_record,
    build_lightgbm_bundle_payload as _build_lightgbm_bundle_payload,
    collect_lasso_model_artifacts as _collect_lasso_model_artifacts,
    collect_lightgbm_index_models as _collect_lightgbm_index_models,
    finite_float as _finite_float,
    lasso_bundle_blend_ratio as _lasso_bundle_blend_ratio,
    materialize_parent_baseline_contract as _materialize_parent_baseline_contract,
)

try:
    from backtest_and_analysis.monthly_pool_result_writer import MonthlyPoolResultWriter

    MONTHLY_WRITER_AVAILABLE = True
except ImportError:
    MONTHLY_WRITER_AVAILABLE = False

GLOBAL_RANDOM_SEED = 42
_REPO_ROOT = Path(__file__).resolve().parents[2]

_LAZY_PIPELINE_IMPORTS: Dict[str, tuple[str, str]] = {
    "run_lasso_synthesis": ("factor_synthesis.pipeline.lasso_method", "run_lasso_synthesis"),
    "run_lightgbm_synthesis": ("factor_synthesis.pipeline.lightgbm_method", "run_lightgbm_synthesis"),
    "run_pca_synthesis": ("factor_synthesis.pipeline.pca_method", "run_pca_synthesis"),
    "run_size_conditional_synthesis": (
        "factor_synthesis.pipeline.size_conditional_method",
        "run_size_conditional_synthesis",
    ),
    "run_weighted_sum_synthesis": (
        "factor_synthesis.pipeline.weighted_sum_method",
        "run_weighted_sum_synthesis",
    ),
    "write_size_conditional_diagnostics": (
        "factor_synthesis.pipeline.size_conditional_method",
        "write_size_conditional_diagnostics",
    ),
    "InsufficientSurvivingFactorsError": (
        "factor_synthesis.pipeline.lasso_method",
        "InsufficientSurvivingFactorsError",
    ),
    "load_or_build_size_conditional_snapshot": (
        "factor_synthesis.pipeline.size_conditional_method",
        "load_or_build_size_conditional_snapshot",
    ),
    "prepare_size_conditional_panel": (
        "factor_synthesis.pipeline.size_conditional_method",
        "prepare_size_conditional_panel",
    ),
    "size_conditional_snapshot_identity": (
        "factor_synthesis.pipeline.size_conditional_method",
        "size_conditional_snapshot_identity",
    ),
}


def _resolve_pipeline_symbol(name: str) -> Any:
    """Resolve a lazily imported pipeline symbol."""
    module_name, attr_name = _LAZY_PIPELINE_IMPORTS[name]
    return getattr(importlib.import_module(module_name), attr_name)


from .rolling_runner import (
    _bounded_prediction_window,
    _build_algorithm_model_evidence,
    _lasso_outer_fold_diagnostics,
    _lightgbm_synthesis_diagnostics,
    _max_or_none,
    _mean_or_none,
    _model_attributions,
    _number_summary,
    _sha256_file,
    _write_algorithm_model_evidence,
)


def validate_regime_placeholders(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Fail closed for enabled regime consumers that are not implemented yet."""
    methods = config.get("synthesis_methods")
    enabled_methods = [
        str(name)
        for name, method in (methods.items() if isinstance(methods, Mapping) else [])
        if isinstance(method, Mapping)
        and isinstance(method.get("regime_conditioning"), Mapping)
        and method["regime_conditioning"].get("enabled") is True
    ]
    top_k = (config.get("performance_evaluation") or {}).get("top_k_strategy") or {}
    risk = top_k.get("risk_overlay") or {}
    risk_conditioning = risk.get("regime_conditioning") or {}
    risk_enabled = (
        isinstance(risk_conditioning, Mapping)
        and risk_conditioning.get("enabled") is True
    )
    context = config.get("regime_context") or {}
    context_enabled = isinstance(context, Mapping) and context.get("enabled") is True

    if enabled_methods:
        raise ValueError(
            "synthesis regime_conditioning is not implemented: "
            + ", ".join(enabled_methods)
        )
    if risk_enabled:
        raise ValueError("risk overlay regime_conditioning is not implemented")
    if context_enabled:
        raise ValueError(
            "regime_context.enabled requires an enabled regime_conditioning consumer"
        )
    return config


def _pricing_series_to_wide(pricing: pd.Series) -> pd.DataFrame:
    """Convert a two-level (asset, date) or (date, asset) pricing Series to a wide DataFrame."""
    if pricing.empty:
        return pd.DataFrame()
    names = list(pricing.index.names)
    if "date" in names:
        date_level = names.index("date")
    elif "asset" in names:
        date_level = 1 - names.index("asset")
    else:
        try:
            pd.to_datetime(pricing.index.get_level_values(0)[:1], errors="raise")
            date_level = 0
        except Exception:
            date_level = 1
    asset_level = 1 - date_level
    dates = pd.to_datetime(pricing.index.get_level_values(date_level), errors="raise")
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)
    canonical = pd.Series(
        pricing.to_numpy(),
        index=pd.MultiIndex.from_arrays(
            [dates, pricing.index.get_level_values(asset_level)],
            names=["date", "asset"],
        ),
        name=pricing.name,
    )
    if canonical.index.has_duplicates:
        dup = canonical.index[canonical.index.duplicated()].unique()[:3].tolist()
        raise ValueError(f"Duplicate daily close keys in pricing: {dup}")
    return canonical.unstack(level="asset").sort_index()


def _normalize_forward_returns_df(
    forward_returns: pd.DataFrame, pricing: pd.Series, slot_arg: Any = None
) -> pd.DataFrame:
    """Normalize forward returns to decimal, tz-naive (date, asset) MultiIndex format."""
    if not isinstance(forward_returns, pd.DataFrame):
        raise TypeError("forward_returns must be a DataFrame")
    normalized = forward_returns.copy()
    if not normalized.empty:
        if not isinstance(normalized.index, pd.MultiIndex) or normalized.index.nlevels != 2:
            raise ValueError("forward_returns must have a two-level date/asset index")
        dates = pd.to_datetime(normalized.index.get_level_values(0), errors="raise")
        if getattr(dates, "tz", None) is not None:
            dates = dates.tz_localize(None)
        normalized.index = pd.MultiIndex.from_arrays(
            [dates, normalized.index.get_level_values(1)],
            names=["date", "asset"],
        )
        if normalized.index.has_duplicates:
            dup = normalized.index[normalized.index.duplicated()].unique()[:3].tolist()
            raise ValueError(f"Duplicate daily return keys in forward_returns: {dup}")
    rename_cols = {
        col: f"{int(col)}D"
        for col in normalized.columns
        if isinstance(col, (int, np.integer))
        and not isinstance(col, (bool, np.bool_))
        and f"{int(col)}D" not in normalized.columns
    }
    if rename_cols:
        normalized = normalized.rename(columns=rename_cols)
    unit = normalized.attrs.get("return_unit")
    if unit is None:
        profile = (
            getattr(getattr(slot_arg, "microstructure", None), "execution_profile", None)
            if slot_arg is not None
            else (
                pricing.attrs.get("execution_profile")
                if isinstance(pricing, (pd.Series, pd.DataFrame))
                else None
            )
        )
        unit = getattr(profile, "return_unit", None) or getattr(profile, "unit", None)
    if unit == "percent":
        num_cols = [c for c in normalized.columns if pd.api.types.is_numeric_dtype(normalized[c])]
        if num_cols:
            normalized[num_cols] = normalized[num_cols] / 100.0
        normalized.attrs = {**normalized.attrs, "return_unit": "decimal"}
    return normalized


def _attach_trading_calendar_attr(ic_df: pd.DataFrame, trading_calendar: Any) -> None:
    if trading_calendar is None:
        return
    from utils.session_calendar import SessionCalendar, TradingCalendar

    if not isinstance(trading_calendar, TradingCalendar) and isinstance(
        trading_calendar, SessionCalendar
    ):
        trading_calendar = TradingCalendar.from_calendar(trading_calendar)
    ic_df.attrs["trading_calendar"] = trading_calendar


def _minimal_daily_evaluation_results(
    periods: tuple[int, ...],
    *,
    trading_calendar: Any = None,
    datetimes: Optional[pd.DatetimeIndex] = None,
) -> Dict[str, pd.DataFrame]:
    unique_periods = tuple(dict.fromkeys(int(p) for p in periods))
    period_labels = [f"{p}D" for p in unique_periods]
    if datetimes is None:
        idx = pd.DatetimeIndex([], name="date")
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(datetimes), name="date")
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        idx = idx.unique().sort_values()
    ic_df = pd.DataFrame(
        {label: np.full(len(idx), np.nan, dtype=float) for label in period_labels},
        index=idx,
    )
    ic_df.attrs["hac_inference"] = {
        f"{p}D": interval_usability_payload(
            evaluate_interval_usability(
                bartlett_hac(
                    ic_df[f"{p}D"].to_numpy(dtype=float),
                    lag="auto",
                    min_lag=max(p - 1, 0),
                    calibration_scenario="cross_sectional_daily",
                ),
                point_estimate=np.nan,
            )
        )
        for p in unique_periods
    }
    _attach_trading_calendar_attr(ic_df, trading_calendar)
    ir_df = pd.DataFrame({"ir": [np.nan] * len(period_labels)}, index=period_labels)
    ir_df.index.name = "period"
    return {
        "ic": ic_df,
        "ir": ir_df,
        "quantile_returns": pd.DataFrame(),
        "std_err": pd.DataFrame(),
    }


class FactorSynthesizer:
    """因子合成器主类"""

    def _repo_root(self) -> Path:
        return _REPO_ROOT

    def _runtime_dep(self, name: str, default: Any) -> Any:
        return globals().get(name, default)

    def _resolve_pipeline_symbol(self, name: str) -> Any:
        override = self._runtime_dep(name, None)
        if override is not None:
            return override
        return _resolve_pipeline_symbol(name)

    def __init__(
        self,
        config_path: str,
        *,
        return_series_output_dir: str = "",
        run_id: str = "",
        slot_config: str = "",
        slot_id: str = "",
        factor_values_store: str = "",
        frequency: str = "",
        market_db: str | None = None,
        emit_target_positions: bool = False,
    ):
        """初始化因子合成器"""
        self.config_path = config_path
        self.return_series_output_dir = (
            str(Path(return_series_output_dir).expanduser().resolve())
            if return_series_output_dir
            else ""
        )
        self.run_id = run_id
        self._cli_slot_config = str(slot_config or "").strip()
        self._cli_slot_id = str(slot_id or "").strip()
        self._cli_factor_values_store = str(factor_values_store or "").strip()
        self._cli_frequency = str(frequency or "").strip()
        self._market_db = market_db
        self.emit_target_positions = bool(emit_target_positions)
        self._slot: Any = None
        self._active_synthesis_name: Optional[str] = None
        self._bundle_syntheses: Dict[str, Dict[str, Any]] = {}
        self._bundle_backtests: List[Dict[str, Any]] = []
        self._last_bundle_synthesis: Optional[Dict[str, Any]] = None
        self._last_bundle_backtest: Optional[Dict[str, Any]] = None
        self._run_factor_panel_cache: Optional[PreloadedFactorPanelCache] = None
        from utils.output_paths import bind_output_defaults, execution_directory
        from utils.protected_paths import capture_mount_root, ensure_anchored_dir, is_forbidden_volume_or_fs_root

        self.execution_dir = execution_directory()
        self.config = bind_output_defaults(self._load_config(), directory=self.execution_dir)
        if self._market_db is not None:
            from utils.market_db.research import check_synthesis_market_outputs, resolve_research_market_db

            self._output_mount_info = check_synthesis_market_outputs(
                resolve_research_market_db(self._market_db), self.config, self.execution_dir, self.return_series_output_dir,
            )
        else:
            if is_forbidden_volume_or_fs_root(self.execution_dir, self.execution_dir.resolve()):
                raise ValueError(f"execution_dir must not target filesystem or volume root: {self.execution_dir}")
            self._output_mount_info = capture_mount_root(self.execution_dir, label="execution_dir")
        from utils.local_outputs import _default_protected_paths, write_json
        mount_root, mount_id = self._output_mount_info if self._output_mount_info is not None else (None, None)
        ensure_anchored_dir(
            self.execution_dir, protected=_default_protected_paths(), label="execution_dir",
            mount_root=mount_root, expected_mount_id=mount_id, for_parent=True,
        )
        write_json(self.execution_dir / "resolved_output_paths.json", {
            "schema_version": "execution_outputs.v1",
            "source_config": str(Path(config_path).resolve()),
            "source_config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
            "output_settings": self.config["output_settings"],
            "cache_settings": self.config["cache_settings"],
        }, mount_root=mount_root, expected_mount_id=mount_id)
        self.logger = self._setup_logger()
        self._init_slot_and_store()
        _backtest_bridge.validate_backtest_options(self.config, self.frequency)

        # 读取后端配置 (DuckDB 与/或 MarketSlot)
        db_config = self.config.get("database", {})
        self.db_backend = "duckdb"

        factor_duckdb_path = db_config.get("factor_db", {}).get("duckdb_path")
        price_duckdb_path = db_config.get("price_db", {}).get("duckdb_path") or self.config.get("slot_db")
        local_duckdb_path = db_config.get("local_db", {}).get("duckdb_path")

        from slots import is_native_slot_provider

        if self._market_db is not None:
            from slots.research import open_research_slot
            from utils.market_db.research import synthesis_market_db_paths

            self._declared_market_db, _ = synthesis_market_db_paths(self.config)
            with open_research_slot(
                self._market_db, self._slot_config_obj, self._slot_base_dir, declared_db=self._declared_market_db,
            ) as (market_slot, source):
                self._market_db_identity = slot_market_db_identity(market_slot)
                if is_native_slot_provider(self._slot_provider_name):
                    price_duckdb_path = str(source)
                else:
                    self._slot = market_slot
                    price_duckdb_path = None

        missing_paths = []
        if not factor_duckdb_path and self.factor_values_store is None and not self.config.get("data_bindings"):
            missing_paths.append("factor_db.duckdb_path")
        if not price_duckdb_path and is_native_slot_provider(self._slot_provider_name):
            missing_paths.append("price_db.duckdb_path")
        if not local_duckdb_path and not self._slot_is_explicit:
            missing_paths.append("local_db.duckdb_path")
        if missing_paths:
            raise ValueError(f"DuckDB 路径配置不完整，缺少: {', '.join(missing_paths)}")

        self.factor_duckdb_path = (
            str(Path(factor_duckdb_path).expanduser().resolve())
            if factor_duckdb_path
            else None
        )
        self.price_duckdb_path = (
            str(Path(price_duckdb_path).expanduser().resolve())
            if price_duckdb_path
            else None
        )
        self.local_duckdb_path = (
            str(Path(local_duckdb_path).expanduser().resolve())
            if local_duckdb_path
            else None
        )

        # 初始化结果写入器（可选，仅在配置 local_db 时写入 DuckDB）
        if self.local_duckdb_path is not None:
            writer_cls = self._runtime_dep("ResultWriter", ResultWriter)
            self.result_writer = writer_cls(
                db_conn_str=self.local_duckdb_path,
                output_table=db_config["local_db"].get("results_table", "factor_analysis_results"),
                db_backend=self.db_backend,
                duckdb_path=self.local_duckdb_path,
                parquet_dir=self.config.get("cache_settings", {}).get("parquet_dir"),
            )
            self.logger.info(
                "[REPAIR_DEBUG] ResultWriter initialized for local DuckDB path: %s",
                self.local_duckdb_path,
            )

            # 使用结果写入器的排他写会话初始化本地表，避免在同一进程中持有两个写连接
            with self.result_writer.duckdb_write_session() as write_session:
                initialize_local_tables(write_session.conn, self.db_backend, self.logger)
        else:
            self.result_writer = None

        # 同库(reader=read_only)在写入前必须全部释放，否则 DuckDB 会拒绝打开写连接。
        # factor/local 改为短生命周期 reader；price 保持 lazy reader，如与 local 同库则写前统一关闭。
        self._conn_paths = {
            name: path
            for name, path in (
                ("local_conn", self.local_duckdb_path),
                ("factor_conn", self.factor_duckdb_path),
                ("price_conn", self.price_duckdb_path),
            )
            if path is not None
        }
        self.local_conn = None
        self.factor_conn = None
        self.price_conn = None
        self.label_price_conn = None
        self._label_slot = None
        self.logger.info(
            "MarketSlot & storage: slot_id=%s frequency=%s factor_store=%s price_db=%s",
            self._slot_id,
            self.frequency,
            self.factor_values_store or self.factor_duckdb_path,
            self.price_duckdb_path,
        )
        self._vectorbt_result_summaries: List[dict] = []

        # 获取表名配置
        self.factor_table = db_config.get("factor_table", "factor_values")
        self.price_table = db_config.get("price_table", "price_data")
        self.fundamental_table = db_config.get(
            "fundamental_table", "factor_data"
        )  # Used as fallback for price

        # 自动解析正确的价格表 (仅 legacy/jq_ashare_local 且存在 price_db 时)
        if self.price_duckdb_path is not None and self._slot_provider_name == "jq_ashare_local":
            self.price_table = self._resolve_price_table()

        self.logger.info(
            f"使用表名配置: Factor={self.factor_table}, Price={self.price_table}, Fundamental={self.fundamental_table}"
        )

        # 解析日历过滤配置（跳过指定月份）
        cal_cfg = self.config.get("calendar_filters", {})
        if not isinstance(cal_cfg, dict):
            cal_cfg = {}

        # 规则支持整月 (1-12) 与 "MM-DD:MM-DD" 日期窗口混用，见 core/calendar_skip.py
        self.skip_months = core_parse_skip_rules(cal_cfg.get("skip_months"))
        self.skip_months_training = bool(cal_cfg.get("apply_to_training", True))
        self.skip_months_evaluation = bool(cal_cfg.get("apply_to_evaluation", True))
        self.skip_months_backtest = bool(cal_cfg.get("apply_to_backtest", True))

        if self.skip_months:
            self.logger.info(
                f"配置skip_months: {core_describe_skip_rules(self.skip_months)} "
                f"(training={self.skip_months_training}, "
                f"evaluation={self.skip_months_evaluation}, "
                f"backtest={self.skip_months_backtest})"
            )
        else:
            self.logger.info("未配置skip_months，使用全月份数据进行训练与评估")

        # ==========================================================================
        # PIT (Point-In-Time) 动态复权配置
        # 使用 factor_end 方式自动复权，无需额外 adjuster 实例
        # ==========================================================================
        self.pit_config = load_pit_config(self.config)

        if self.pit_config.get("enabled", True):
            self.logger.info(f"[PIT] 动态复权已启用 (factor_end 方式)")
        else:
            self.logger.info("[PIT] 动态复权未启用（使用原始价格）")

        self.logger.info("因子合成器初始化完成 - 多数据库连接建立")

    def _build_backtest_trial_id(
        self,
        *,
        factor_name: str,
        selection_mode: str,
        top_pct: Any,
        top_k: Any,
        synthesis_name: Optional[str] = None,
    ) -> str:
        from utils.contracts.execution_result import build_backtest_trial_id

        return build_backtest_trial_id(
            config_path=getattr(self, "config_path", None),
            factor_name=factor_name,
            selection_mode=selection_mode,
            top_pct=top_pct,
            top_k=top_k,
            synthesis_name=synthesis_name,
        )

    def _open_read_conn(self, duckdb_path: str, label: str, *, allow_labels: bool = False):
        """Open a read-only DuckDB connection."""
        connect_fn = self._runtime_dep("connect_read_only_with_retry", connect_read_only_with_retry)
        conn = connect_fn(duckdb_path, allow_labels=True) if allow_labels else connect_fn(duckdb_path)
        self.logger.debug(f"打开 {label}: {duckdb_path} (read_only)")
        return conn

    @contextmanager
    def _temporary_read_conn(self, duckdb_path: str, label: str):
        """Open a short-lived read-only DuckDB connection and close it immediately after use."""
        conn = self._open_read_conn(duckdb_path, label)
        try:
            yield conn
        finally:
            with suppress(Exception):
                conn.close()
            self.logger.debug(f"关闭 {label}: {duckdb_path}")

    def _init_slot_and_store(self) -> None:
        from slots.jq_ashare_local import daily_slot_config
        from utils.slots import SlotConfig, load_slot_config, resolve_slot_declaration_path

        config_dir = Path(self.config_path).expanduser().resolve().parent
        raw_slot = (
            getattr(self, "_cli_slot_config", None)
            or self.config.get("slot_config")
            or self.config.get("slot")
        )
        requested_slot_id = getattr(self, "_cli_slot_id", None) or self.config.get("slot_id")
        store_raw = getattr(self, "_cli_factor_values_store", None) or self.config.get("factor_values_store")
        self.factor_values_store = (
            str(Path(store_raw).expanduser().resolve())
            if store_raw
            else None
        )
        self.factor_identities = dict(self.config.get("factor_identities") or {})
        self._slot_base_dir = Path(
            self.config.get("slot_base_dir") or config_dir
        ).expanduser().resolve()
        self._slot_spec_raw = raw_slot

        if isinstance(raw_slot, str) and raw_slot != "jq_ashare_local":
            slot_path = resolve_slot_declaration_path(
                raw_slot,
                config_path=Path(self.config_path),
                repo_root=self._repo_root(),
                package_root=self._repo_root(),
            )
            self._slot_config_obj = load_slot_config(slot_path)
            self._slot_base_dir = slot_path.parent
            self._slot_is_explicit = True
        elif isinstance(raw_slot, Mapping):
            self._slot_config_obj = SlotConfig.from_mapping(dict(raw_slot))
            self._slot_is_explicit = True
        elif raw_slot == "jq_ashare_local":
            self._slot_config_obj = daily_slot_config()
            self._slot_is_explicit = True
        elif requested_slot_id in (None, "", "jq_ashare_local"):
            self._slot_config_obj = daily_slot_config()
            self._slot_is_explicit = False
        else:
            raise ValueError(
                f"Supply slot_config for non-default slot_id {requested_slot_id!r}"
            )

        if requested_slot_id and requested_slot_id != self._slot_config_obj.slot_id:
            raise ValueError(
                f"slot_id {requested_slot_id!r} disagrees with SlotConfig "
                f"{self._slot_config_obj.slot_id!r}"
            )
        self._slot_id = self._slot_config_obj.slot_id
        self._slot_provider_name = self._slot_config_obj.bar_feed.provider
        if getattr(self, "_market_db", None) is not None:
            self._slot_is_explicit = True

        raw_freq = (
            getattr(self, "_cli_frequency", None)
            or self.config.get("frequency")
            or self._slot_config_obj.bar_feed.options.get("frequency")
            or "1d"
        )
        parsed_freq = Frequency.parse(str(raw_freq))
        if not parsed_freq.is_valid or parsed_freq.canonical is None:
            raise ValueError(f"Invalid frequency: {raw_freq!r}")
        self.frequency = parsed_freq.canonical

    def _has_snapshot_label_inputs(self) -> bool:
        from utils.data_store import binding_contract

        contract = binding_contract()
        return bool(contract.get("input_backend") == "parquet_snapshot" and contract.get("label_inputs"))

    def _build_slot_for_conn(self, get_conn_fn):
        if getattr(self, "_market_db", None) is not None:
            from slots.research import open_research_slot

            with open_research_slot(
                self._market_db, self._slot_config_obj, self._slot_base_dir,
                declared_db=self._declared_market_db, connection=get_conn_fn(),
            ) as (slot, _):
                if slot_market_db_identity(slot) != self._market_db_identity:
                    raise ValueError("Market database identity changed since synthesis initialization")
                return slot
        if not getattr(self, "_slot_is_explicit", False):
            conn = get_conn_fn()
            if conn is None:
                return None
            from slots.jq_ashare_local import build_jq_ashare_local
            from utils.market_db.validation import (
                calendar_key, market_db_calendar_bounds, require_market_db_profile,
                validate_market_db_provider,
            )
            from utils.session_calendar import SessionCalendar, load_trading_calendar

            profile = require_market_db_profile(conn)
            validate_market_db_provider(profile, "jq_ashare_local", domain="cn_equity")
            verified = load_trading_calendar(conn)
            market_db_calendar_bounds(profile, verified.start, verified.end)
            verified_cal = SessionCalendar.from_verified_sessions(
                verified.sessions(),
                verified.start,
                verified.end,
                calendar_id=verified.calendar_id,
                template_calendar=calendar_key(profile.calendar_id, market_domain=profile.market_domain),
            )
            built = build_jq_ashare_local(
                conn,
                start=verified.start.strftime("%Y-%m-%d"),
                end=verified.end.strftime("%Y-%m-%d"),
                calendar=verified_cal,
            )
            return replace(built, slot_config_hash=self._slot_config_obj.slot_config_hash)
        if (
            self._slot_provider_name == "jq_ashare_local"
            and self._slot_spec_raw in (None, "", "jq_ashare_local")
        ):
            conn = get_conn_fn()
            if conn is None:
                return None
            from slots.jq_ashare_local import build_jq_ashare_local

            # Preserve legacy has_explicit_fees=False default 30bps fee behavior.
            built = build_jq_ashare_local(conn)
            return replace(built, slot_config_hash=self._slot_config_obj.slot_config_hash)

        from slots import build_slot_from_config, is_native_slot_provider

        native = is_native_slot_provider(self._slot_provider_name)
        conn = get_conn_fn() if native else None
        return build_slot_from_config(
            self._slot_config_obj,
            connection=conn,
            base_dir=self._slot_base_dir,
        )

    def _get_slot(self):
        if getattr(self, "_slot", None) is not None:
            return self._slot
        self._slot = self._build_slot_for_conn(self._get_price_conn)
        return self._slot

    def _get_label_slot(self):
        if not self._has_snapshot_label_inputs():
            return self._get_slot()
        if getattr(self, "_label_slot", None) is not None:
            return self._label_slot
        self._label_slot = self._build_slot_for_conn(self._get_label_price_conn)
        return self._label_slot

    def _use_slot_feeds(self) -> bool:
        if getattr(self, "_slot_is_explicit", False):
            return True
        return bool(
            getattr(self, "_slot_id", None) == "jq_ashare_local"
            and getattr(self, "price_table", "price_data_daily") == "price_data_daily"
            and getattr(self, "fundamental_table", "factor_data") == "factor_data"
        )

    def _effective_pit_enabled(self) -> Optional[bool]:
        if "pit_adjustment" in self.config:
            return bool(self.pit_config.get("enabled", True))
        if self._use_slot_feeds():
            return None
        return self.pit_config.get("enabled", True)

    def _get_price_conn(self):
        """Get or lazily create the price reader connection."""
        if getattr(self, "price_duckdb_path", None) is None:
            return None
        if self.price_conn is None:
            self.price_conn = self._open_read_conn(self.price_duckdb_path, "price_conn")
        return self.price_conn

    def _get_label_price_conn(self):
        """Get or lazily create the label-authorized price reader when snapshot label_inputs exist."""
        if not self._has_snapshot_label_inputs():
            return self._get_price_conn()
        if getattr(self, "price_duckdb_path", None) is None:
            return None
        if getattr(self, "label_price_conn", None) is None:
            self.label_price_conn = self._open_read_conn(self.price_duckdb_path, "label_price_conn", allow_labels=True)
        return self.label_price_conn

    def _close_conn_attr(self, attr_name: str) -> bool:
        """Close a managed connection attribute if it is currently open."""
        conn = getattr(self, attr_name, None)
        if attr_name == "price_conn":
            self._slot = None
        elif attr_name == "label_price_conn":
            self._label_slot = None
        if conn is None:
            return False
        try:
            conn.close()
        except Exception as exc:
            self.logger.debug(f"关闭 {attr_name} 失败: {exc}")
        setattr(self, attr_name, None)
        return True

    def _release_result_db_readers(self):
        """Release any open readers that point at the result DuckDB before acquiring a write session."""
        released = []
        for attr_name in ("local_conn", "factor_conn", "price_conn", "label_price_conn"):
            path_key = "price_conn" if attr_name == "label_price_conn" else attr_name
            if self._conn_paths.get(path_key) != self.local_duckdb_path:
                continue
            if self._close_conn_attr(attr_name):
                released.append(attr_name)
        if released:
            self.logger.info(f"写入前释放同库 reader: {', '.join(released)}")

    def _resolve_price_table(self) -> str:
        """解析正确的价格表名（检查是否存在）"""
        configured_table = self.price_table
        price_conn = self._get_price_conn()

        # 检查配置的表是否存在
        if check_table_exists(price_conn, configured_table, self.db_backend):
            return configured_table

        # 检查备选表
        alternatives = ["price_data_daily", "price_data_5m", "price_data"]
        for alt in alternatives:
            if alt == configured_table:
                continue
            if check_table_exists(price_conn, alt, self.db_backend):
                self.logger.warning(
                    f"配置的价格表 '{configured_table}' 不存在，自动切换到 '{alt}'"
                )
                return alt

        self.logger.warning(
            f"未找到有效的价格表 (尝试了: {configured_table}, {alternatives})，将保持使用配置值 '{configured_table}'"
        )
        return configured_table

    def _check_table_exists(self, conn, table_name):
        """检查表是否存在 - 代理到核心模块"""
        return check_table_exists(conn, table_name, self.db_backend)

    def _load_config(self) -> dict:
        """加载并验证配置文件（支持 .yaml/.yml + extends 及旧版/运行态 .json）"""
        from utils.config.schemas.synthesis import SynthesisPresetConfig, load_synthesis_config_dict

        cfg_path = Path(self.config_path).resolve()
        repo_cfg_root = (self._repo_root() / "config").resolve()
        config_root = repo_cfg_root if cfg_path.is_relative_to(repo_cfg_root) else None
        config = load_synthesis_config_dict(cfg_path, config_root=config_root, schema=SynthesisPresetConfig)
        from utils.data_store import resolve_database_config
        if getattr(self, "_market_db", None) is None:
            self._market_db = config.get("market_db")
        config = resolve_database_config(config)
        validate_regime_placeholders(config)

        has_market_slot = bool(
            self._market_db is not None
            or getattr(self, "_cli_slot_config", None)
            or getattr(self, "_cli_factor_values_store", None)
            or config.get("slot_config")
            or config.get("slot")
            or config.get("factor_values_store")
        )
        if has_market_slot:
            config.setdefault("database", {})
            config.setdefault("logging", {"level": "INFO"})
            config.setdefault(
                "rolling_window",
                {
                    "train_window_days": 30,
                    "predict_window_days": 5,
                    "step_size_days": 5,
                    "min_train_samples": 10,
                },
            )

        # 基本配置验证
        required_keys = [
            "factor_groups",
            "synthesis_methods",
            "analysis_period",
        ]
        if not has_market_slot:
            required_keys.insert(0, "database")
        for key in required_keys:
            if key not in config:
                raise ValueError(f"配置文件缺少必需的键: {key}")

        # 验证因子组中的因子是否为非空列表
        for group_name, group_config in config["factor_groups"].items():
            if (
                not isinstance(group_config.get("factors", []), list)
                or not group_config["factors"]
            ):
                raise ValueError(f"因子组 {group_name} 的因子列表为空或格式错误")

        # 验证合成方法配置
        for method_name, method_config in config["synthesis_methods"].items():
            if "factor_group" not in method_config:
                raise ValueError(f"合成方法 {method_name} 缺少factor_group配置")
            if method_config["factor_group"] not in config["factor_groups"]:
                raise ValueError(
                    f"合成方法 {method_name} 引用了不存在的因子组: {method_config['factor_group']}"
                )

        return apply_research_split(config)

    def _apply_dynamic_stock_pool_filter(
        self,
        df: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """按配置可选地应用动态股票池过滤 - 代理到核心模块"""
        return self._runtime_dep("core_apply_dynamic_stock_pool_filter", core_apply_dynamic_stock_pool_filter)(
            df=df,
            price_conn=self._get_price_conn(),
            config=self.config,
            fundamental_table=self.fundamental_table,
            price_table=self.price_table,
            db_backend=self.db_backend,
            start_date=start_date,
            end_date=end_date,
            custom_logger=self.logger,
        )

    def _get_all_pool_stocks(self, start_date: str, end_date: str) -> Optional[set]:
        """预计算动态股票池中所有股票的并集 - 代理到核心模块"""
        return self._runtime_dep("core_get_all_pool_stocks", core_get_all_pool_stocks)(
            price_conn=self._get_price_conn(),
            config=self.config,
            fundamental_table=self.fundamental_table,
            price_table=self.price_table,
            db_backend=self.db_backend,
            start_date=start_date,
            end_date=end_date,
            custom_logger=self.logger,
        )

    def _apply_skip_months(self, obj):
        """按配置跳过指定月份的数据 - 代理到核心模块"""
        return self._runtime_dep("core_apply_skip_months", core_apply_skip_months)(
            obj=obj,
            skip_months=getattr(self, "skip_months", None),
            custom_logger=self.logger,
        )

    def _setup_logger(self) -> logging.Logger:
        """设置日志"""
        logger = logging.getLogger("FactorSynthesizer")
        logger.setLevel(getattr(logging, self.config["logging"]["level"]))

        if not logger.handlers:
            handler = logging.StreamHandler()
            log_format = self.config["logging"].get(
                "format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            formatter = logging.Formatter(log_format)
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def _initialize_local_tables(self):
        """初始化本地数据库表结构 - 代理到核心模块"""
        with self.result_writer.duckdb_write_session() as write_session:
            initialize_local_tables(write_session.conn, self.db_backend, self.logger)

    def load_factor_data(
        self,
        factor_names: List[str],
        start_date: str,
        end_date: str,
        stock_filter: Optional[set] = None,
        neutralization_config: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """从数据库或 Scheme B 存储加载因子数据 - 代理到核心模块"""
        slot_arg = self._get_slot() if self._use_slot_feeds() else None
        extra_kwargs: Dict[str, Any] = {}
        if slot_arg is not None or getattr(self, "factor_values_store", None) is not None:
            extra_kwargs = {
                "slot": slot_arg,
                "slot_id": getattr(self, "_slot_id", None),
                "frequency": getattr(self, "frequency", "1d"),
                "factor_values_store": getattr(self, "factor_values_store", None),
                "factor_identities": getattr(self, "factor_identities", None),
            }
        load_fn = self._runtime_dep("core_load_factor_data", core_load_factor_data)
        config = self.config
        plan = getattr(self, "_active_rebalance_plan", None)
        if plan is not None:
            cache = dict(config.get("cache_settings", {}))
            cache["cache_dir"] = str(Path(cache.get("cache_dir", "./cache/factor_data")) / plan.cache_namespace)
            config = dict(config, cache_settings=cache)
        panel_cache = getattr(self, "_run_factor_panel_cache", None)
        if panel_cache is not None:
            with suppress(TypeError, ValueError):
                params = inspect.signature(load_fn).parameters
                if "panel_cache" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    extra_kwargs["panel_cache"] = panel_cache
        factor_db = getattr(self, "factor_duckdb_path", None)
        if factor_db is None:
            return load_fn(
                factor_conn=None,
                factor_table=self.factor_table,
                factor_names=factor_names,
                start_date=start_date,
                end_date=end_date,
                stock_filter=stock_filter,
                config=config,
                price_conn=self._get_price_conn(),
                price_table=self.price_table,
                neutralization_config=neutralization_config,
                custom_logger=self.logger,
                factor_database_path=None,
                **extra_kwargs,
            )
        with self._temporary_read_conn(factor_db, "factor_conn") as factor_conn:
            return load_fn(
                factor_conn=factor_conn,
                factor_table=self.factor_table,
                factor_names=factor_names,
                start_date=start_date,
                end_date=end_date,
                stock_filter=stock_filter,
                config=config,
                price_conn=self._get_price_conn(),
                price_table=self.price_table,
                neutralization_config=neutralization_config,
                custom_logger=self.logger,
                factor_database_path=factor_db,
                **extra_kwargs,
            )

    def _process_raw_factor_df(
        self, df: pd.DataFrame, factor_names: List[str], start_date: str, end_date: str
    ) -> pd.DataFrame:
        """处理原始因子DataFrame - 代理到核心模块"""
        return self._runtime_dep("core_process_raw_factor_df", core_process_raw_factor_df)(
            df=df,
            factor_names=factor_names,
            start_date=start_date,
            end_date=end_date,
            config=self.config,
            price_conn=self._get_price_conn(),
            price_table=self.price_table,
            custom_logger=self.logger,
        )


    def _prepare_unified_rebalance_plan(self, start_date, end_date, holding_period, slot):
        from factor_synthesis.core.pool_manager import PoolQuerySpec
        from utils.stock_pool_schedule import generate_rebalance_dates, load_pool_policy, resolve_schedule

        pool = PoolQuerySpec.from_config(self.config)
        spec = resolve_schedule(
            load_pool_policy(), pool.schedule,
            legacy=pool.rebalance_schedule, months=pool.rebalance_period_months,
        )
        query_window = spec["boundary"] == "query_window"
        if query_window and (spec["unit"] != "week" or spec["session"] <= 0):
            raise UnifiedRebalancePlanError(
                "Unified rebalance plan does not support boundary=query_window "
                f"with unit={spec['unit']} session={spec['session']}. "
                "Truncating the window re-runs scheduling and violates prefix consistency. "
                "Remove rebalance_plan to use legacy mode, or set boundary: complete_period."
            )
        provider = SlotDataProvider(slot=slot, frequency="1d")
        try:
            calendar = provider.resolve_calendar(self._get_price_conn(), self.price_duckdb_path)
            sessions = calendar.sessions(start_date, end_date)
        finally:
            provider.close()
        pool_start, pool_end = start_date, end_date
        if query_window:
            week_start = pd.Timestamp(start_date).to_period("W-SUN").start_time
            final_week = pd.Timestamp(end_date).to_period("W-SUN")
            week_end = final_week.end_time.normalize()
            pool_start = week_start if calendar.start <= week_start else week_start + pd.Timedelta(weeks=1)
            covered_end = min(week_end, calendar.end)
            if covered_end < week_end:
                known = calendar.sessions(max(calendar.start, final_week.start_time), covered_end)
                if not 0 < spec["session"] <= len(known):
                    covered_end = final_week.start_time - pd.Timedelta(days=1)
            if covered_end < pool_start:
                raise UnifiedRebalancePlanError("Unified rebalance plan has no eligible dynamic-pool sessions")
            dates = generate_rebalance_dates(calendar, pool_start, covered_end, spec)
            dates = dates[dates <= pd.Timestamp(end_date)]
            if dates.empty:
                raise UnifiedRebalancePlanError("Unified rebalance plan has no eligible dynamic-pool sessions")
            # Only the calendar looks ahead to establish the week; membership is PIT.
            pool_end = dates[-1]
        pools = self._compute_dynamic_pools_for_topk(
            pd.Timestamp(pool_start).date().isoformat(), pd.Timestamp(pool_end).date().isoformat(),
        )
        candidates = pd.DatetimeIndex(pd.to_datetime(list(pools))).intersection(sessions).sort_values()
        if candidates.empty:
            raise UnifiedRebalancePlanError("Unified rebalance plan has no eligible dynamic-pool sessions")
        self._active_rebalance_plan = build_rebalance_plan(
            candidates, anchor=candidates[0], holding_period=holding_period,
        )
        self._active_rebalance_pools = pools

    def _label_rebalance_dates(self, factor_df: pd.DataFrame) -> List[pd.Timestamp]:
        """Resolve planned label dates within the factor panel's window."""
        factor_dates = pd.DatetimeIndex(factor_df.index.get_level_values("date"))
        dates = factor_dates.normalize()
        top_k_cfg = self.config.get("performance_evaluation", {}).get("top_k_strategy", {})
        kind = Frequency.parse(getattr(self, "frequency", "1d")).kind
        intraday = kind == "intraday"
        frequency = parse_rebalance_freq(top_k_cfg.get("rebalance_freq"), intraday=intraday)
        plan = getattr(self, "_active_rebalance_plan", None)
        if plan is not None:
            if factor_dates.tz is not None or not factor_dates.equals(dates):
                raise UnifiedRebalancePlanError("Unified rebalance plan requires timezone-naive daily factor dates")
            return plan.between(dates.min(), dates.max())
        if "rebalance_plan" in top_k_cfg:
            raise UnifiedRebalancePlanError("Unified rebalance plan requires a prepared rolling synthesis")
        # UTC daily bars can close on a different date from their session label.
        if intraday or (kind == "session" and factor_dates.tz is not None):
            if factor_dates.tz is None:
                raise ValueError("Intraday label dates must be timezone-aware")
            if factor_dates.empty:
                return []
            slot = self._get_label_slot()
            provider = SlotDataProvider(slot=slot, frequency=self.frequency)
            # Missing factor rows mask samples, never the execution bars between them.
            window = pd.DatetimeIndex([factor_dates.min(), factor_dates.max()]).tz_convert("UTC")
            grid = provider.intraday_grid(slot.calendar, window)
            bars = pd.DatetimeIndex(grid.timestamp_utc)
            bars = bars[(bars >= window[0]) & (bars <= window[1])]
            if bars.empty:
                return []
            plugin = _backtest_bridge._resolve_strategy_plugin_rebalance_dates(top_k_cfg)
            if plugin is not None:
                if not plugin:
                    return []
                if next(iter(plugin)).tzinfo is not None:
                    return bars.intersection(plugin).tolist()
                return provider.session_open_bars(slot.calendar, bars, sorted(plugin))
            step = max(1, int(top_k_cfg.get("holding_period", 5)))
            if self.config.get("stock_pool", {}).get("use_dynamic_pools"):
                pools = self._compute_dynamic_pools_for_topk(
                    str(grid.session_id.iloc[0]), str(grid.session_id.iloc[-1]),
                )
                if pools:
                    return list(pd.DatetimeIndex(provider.resolve_pool_rebalance_dates(bars, pools))[::step])
            if frequency == "bar":
                return bars[::step].tolist()
            return provider.intraday_rebalance_dates(
                slot.calendar, bars, frequency, int(top_k_cfg.get("nth_trading_day", 3)),
            )

        start_date = dates.min().strftime("%Y-%m-%d")
        end_date = dates.max().strftime("%Y-%m-%d")
        dynamic_pools = self._compute_dynamic_pools_for_topk(start_date, end_date)
        holding_period = max(1, int(top_k_cfg.get("holding_period", 1)))
        if dynamic_pools:
            schedule = sorted(pd.to_datetime(list(dynamic_pools.keys())))
            selected = [
                pd.Timestamp(date)
                for index, date in enumerate(schedule)
                if index % holding_period == 0
            ]
            if (
                hasattr(self, "_execution_metrics")
                and top_k_cfg.get("enabled", False)
                and getattr(self, "frequency", "1d") == "1d"
                and factor_dates.tz is None
                and factor_dates.equals(dates)
            ):
                self._label_rebalance_observation = LabelSchedule(
                    dates.min(), dates.max(), pd.DatetimeIndex(schedule),
                    pd.DatetimeIndex(selected), holding_period,
                )
            return selected

        nth = int(top_k_cfg.get("nth_trading_day", 3))
        slot = self._get_label_slot()
        if kind == "week":
            return weekly_bar_rebalance_dates(
                factor_dates.unique().sort_values(), frequency, nth, getattr(slot, "calendar", None),
                view=getattr(getattr(slot, "bar_feed", None), "view", "ETH") or "ETH",
            )
        if slot is not None:
            calendar = slot.calendar
        elif (conn := self._get_label_price_conn()) is not None:
            from utils.trading_calendar import load_trading_calendar

            calendar = load_trading_calendar(conn)
        else:
            # Standalone panels have no coverage beyond their observed dates.
            calendar = dates.unique().sort_values()
        schedule = compute_rebalance_dates(
            calendar,
            start_date=dates.min().to_pydatetime(),
            end_date=dates.max().to_pydatetime(),
            rebalance_freq=frequency,
            nth_trading_day=nth,
        )
        return [pd.Timestamp(date) for date in schedule]

    def _label_entry_exit_dates(
        self,
        rebalance_dates: List[pd.Timestamp],
        price_dates: pd.Index,
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """Resolve production holding events, including skip-window liquidation."""
        schedule = pd.DatetimeIndex(pd.to_datetime(rebalance_dates))
        if schedule.tz is None:
            schedule = schedule.normalize()
        schedule = schedule.drop_duplicates().sort_values()
        if len(schedule) < 2:
            return []

        price_calendar = pd.DatetimeIndex(pd.to_datetime(price_dates))
        if price_calendar.tz is None:
            price_calendar = price_calendar.normalize()
        price_calendar = price_calendar.drop_duplicates().sort_values()
        apply_skip = bool(getattr(self, "skip_months_backtest", True))
        skip_rules = getattr(self, "skip_months", None) if apply_skip else None
        skip_dates = price_calendar
        entry_dates = schedule
        if skip_rules and schedule.tz is not None:
            slot = self._get_label_slot()
            provider = SlotDataProvider(slot=slot, frequency=self.frequency)
            grid = provider.intraday_grid(slot.calendar, price_calendar.union(schedule))
            sessions = grid.set_index("timestamp_utc").session_id
            skip_dates = sessions.loc[price_calendar]
            entry_dates = sessions.loc[schedule]
        in_skip = core_skip_mask(skip_dates, skip_rules)
        skipped_entries = core_skip_mask(entry_dates, skip_rules)
        previous_in_skip = np.concatenate(([False], in_skip[:-1]))
        forced_exits = price_calendar[in_skip & ~previous_in_skip]

        pairs: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        for entry, next_rebalance, skipped in zip(schedule[:-1], schedule[1:], skipped_entries):
            if skipped:
                continue
            later_forced = forced_exits[forced_exits > entry]
            exit_date = pd.Timestamp(next_rebalance)
            if len(later_forced) and later_forced[0] < exit_date:
                exit_date = pd.Timestamp(later_forced[0])
            pairs.append((pd.Timestamp(entry), exit_date))
        return pairs

    def calculate_forward_returns(
        self, factor_df: pd.DataFrame, period: int = 5
    ) -> pd.Series:
        """Calculate the configured supervised label; legacy mode is the default."""
        _backtest_bridge.validate_backtest_options(self.config, getattr(self, "frequency", "1d"))
        label_contract = self._runtime_dep("core_resolve_label_definition", core_resolve_label_definition)(
            self.config.get("label_definition")
        )
        label_mode = label_contract["mode"]
        if label_mode in {
            LABEL_MODE_NEXT_REBALANCE_OPEN,
            LABEL_MODE_NEXT_REBALANCE_CLOSE,
        }:
            rebalance_dates = self._label_rebalance_dates(factor_df)
            plan = getattr(self, "_active_rebalance_plan", None)
            if len(rebalance_dates) < 2:
                if plan is not None:
                    return pd.Series(dtype=float, name="forward_return", index=factor_df.index[:0])
                raise ValueError(
                    f"{label_mode} label could not resolve two rebalance dates"
                )
            stocks = list(factor_df.index.get_level_values("stock_code").unique())
            if label_mode == LABEL_MODE_NEXT_REBALANCE_OPEN:
                prices = self._get_open_price_data(
                    stocks, rebalance_dates[0], rebalance_dates[-1], for_label=True
                )
            elif rebalance_dates[0].tzinfo is not None:
                prices = core_get_complete_price_data(
                    self._get_label_price_conn(), self.price_table, stocks,
                    rebalance_dates[0], rebalance_dates[-1], custom_logger=self.logger,
                    pit_enabled=self._effective_pit_enabled(), slot=self._get_label_slot(),
                    frequency=self.frequency,
                )
            else:
                prices, _ = self._get_complete_price_data_for_vectorbt(
                    stocks,
                    rebalance_dates[0].strftime("%Y-%m-%d"),
                    rebalance_dates[-1].strftime("%Y-%m-%d"),
                )
            if prices is None or prices.empty:
                raise ValueError(f"{label_mode} label could not load prices")
            entry_exit_dates = self._label_entry_exit_dates(
                rebalance_dates, prices.index
            )
            if not entry_exit_dates:
                if plan is not None:
                    return pd.Series(dtype=float, name="forward_return", index=factor_df.index[:0])
                raise ValueError(
                    f"{label_mode} label could not resolve entry/exit events"
                )
            result = self._runtime_dep("core_calculate_scheduled_price_returns", core_calculate_scheduled_price_returns)(
                factor_df=factor_df,
                price_df=prices,
                entry_exit_dates=entry_exit_dates,
                custom_logger=self.logger,
                concrete_instrument_df=prices.attrs.get("concrete_instrument_id"),
            )
            if label_mode == LABEL_MODE_NEXT_REBALANCE_CLOSE and rebalance_dates[0].tzinfo is not None:
                from factor_synthesis.core.pool_manager import synthesis_bar_schedule

                # A close fill is keyed by bar open, but training must wait for the close.
                schedule = synthesis_bar_schedule(self._get_label_slot(), self.frequency)
                result.attrs["label_exit_dates"] = {
                    entry.isoformat(): schedule.available_at(exit_).isoformat()
                    for entry, exit_ in entry_exit_dates
                }
            result.attrs["label_definition"] = label_contract
            if plan is not None:
                result.attrs["rebalance_plan"] = plan.identity()
            return result
        return self._runtime_dep("core_calculate_forward_returns", core_calculate_forward_returns)(
            factor_df=factor_df,
            price_conn=self._get_price_conn(),
            price_table=self.price_table,
            fundamental_table=self.fundamental_table,
            period=period,
            custom_logger=self.logger,
            pit_enabled=self._effective_pit_enabled(),
            slot=self._get_slot() if self._use_slot_feeds() else None,
            frequency=getattr(self, "frequency", "1d"),
        )


    def _apply_cross_sectional_standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """对索引为(date, stock_code)的特征做逐日横截面标准化 - 代理到核心模块"""
        return cross_sectional_standardize(df)

    def _load_market_cap_data(
        self, start_date: str, end_date: str, stock_filter: Optional[set] = None,
        *, trading_calendar,
    ) -> pd.Series:
        """加载市值数据用于中性化 - 代理到核心模块"""
        return self._runtime_dep("core_load_market_cap_data", core_load_market_cap_data)(
            price_conn=self._get_price_conn(),
            fundamental_table=self.fundamental_table,
            start_date=start_date,
            end_date=end_date,
            stock_filter=stock_filter,
            custom_logger=self.logger,
            trading_calendar=trading_calendar,
            slot=self._get_slot() if self._use_slot_feeds() else None,
            frequency=getattr(self, "frequency", "1d"),
        )


    def _apply_feature_preprocessing(
        self, df: pd.DataFrame, preprocess_cfg: Dict[str, str]
    ) -> pd.DataFrame:
        """根据配置对特征逐因子进行按日截面预处理 - 代理到核心模块"""
        return self._runtime_dep("core_apply_feature_preprocessing", core_apply_feature_preprocessing)(
            df=df,
            preprocess_cfg=preprocess_cfg,
            custom_logger=self.logger,
        )

    def _log_composite_factor_quality(
        self, composite_series: pd.Series, factor_name: str
    ) -> Tuple[pd.Index, List[Any]]:
        """Log date/universe coverage and summary statistics for a composite factor."""
        dates = composite_series.index.get_level_values("date").unique()
        stocks = list(composite_series.index.get_level_values("stock_code").unique())

        self.logger.info(
            f"因子时间范围: {dates.min()} 到 {dates.max()} ({len(dates)}天)"
        )
        self.logger.info(f"因子股票数量: {len(stocks)}")

        factor_stats = composite_series.describe()
        self.logger.info(f"因子统计信息:\n{factor_stats}")

        factor_std = composite_series.std()
        factor_var = composite_series.var()
        unique_values = composite_series.nunique()

        self.logger.info(
            f"因子变异性检查: std={factor_std:.6f}, var={factor_var:.6f}, 唯一值数量={unique_values}"
        )

        if factor_std < 1e-10:
            self.logger.warning(
                f"因子 {factor_name} 标准差极小 ({factor_std:.2e})，可能是常数因子，IC计算会失败"
            )

        if unique_values < 5:
            self.logger.warning(
                f"因子 {factor_name} 唯一值过少 ({unique_values})，可能影响IC计算精度"
            )
        return dates, stocks

    def _prepare_rectangular_composite_matrix(
        self, factor_df: pd.DataFrame, factor_name: str
    ) -> pd.DataFrame:
        """Compute rectangular NaN diagnostics and globally forward-fill factor matrix."""
        total_cells = factor_df.shape[0] * factor_df.shape[1]
        nan_count = factor_df.isna().sum().sum()
        nan_ratio = nan_count / total_cells if total_cells > 0 else 0
        self.logger.info(
            f"因子数据质量: {factor_df.shape[0]}日 × {factor_df.shape[1]}股 = {total_cells}个数据点"
        )
        self.logger.info(f"NaN数量: {nan_count} ({nan_ratio:.2%})")
        if nan_ratio > 0.5:
            self.logger.warning(
                f"因子 {factor_name} NaN比例过高: {nan_ratio:.2%}"
            )
        factor_df_filled = factor_df.ffill()
        nan_after_fill = factor_df_filled.isna().sum().sum()
        self.logger.info(f"前向填充后NaN数量: {nan_after_fill}")
        return factor_df_filled

    def _apply_dynamic_pool_composite_mask(
        self,
        plain_composite: pd.Series,
        factor_df: pd.DataFrame,
        factor_name: str,
        *,
        ffill_within_membership: bool,
    ) -> pd.DataFrame:
        """Apply dynamic-pool membership masking with optional in-pool forward fill."""
        try:
            membership_series = pd.Series(
                1, index=plain_composite.dropna().index
            )
            membership_df = membership_series.unstack("stock_code")
            membership_df = (
                membership_df.reindex_like(factor_df).fillna(0).astype(bool)
            )

            active_cells = int(membership_df.sum().sum())
            nonmissing_cells = int(
                (membership_df & factor_df.notna()).sum().sum()
            )
            nan_count_dynamic = active_cells - nonmissing_cells
            nan_ratio_dynamic = (
                (nan_count_dynamic / active_cells) if active_cells > 0 else 0.0
            )

            self.logger.info(
                f"动态池内数据质量: 活跃单元={active_cells}, NaN={nan_count_dynamic} ({nan_ratio_dynamic:.2%})"
            )

            # 仅当动态池内 NaN 比例很高时告警
            if nan_ratio_dynamic > 0.5:
                self.logger.warning(
                    f"因子 {factor_name} 动态池内NaN比例偏高: {nan_ratio_dynamic:.2%}"
                )

            # 仅在池内进行前向填充（可选）
            if ffill_within_membership:
                tmp_ffill = factor_df.ffill()
                factor_df_filled = tmp_ffill.where(membership_df)
            else:
                # 不进行跨池填充，池外保持NaN
                factor_df_filled = factor_df.where(membership_df)

            nan_after_fill = int(factor_df_filled.isna().sum().sum())
            self.logger.info(f"应用动态池掩码后NaN数量: {nan_after_fill}")

            # 日度覆盖率日志
            try:
                daily_active = membership_df.sum(axis=1)
                daily_available = (membership_df & factor_df.notna()).sum(
                    axis=1
                )
                valid_days = daily_active > 0
                if valid_days.any():
                    coverage_ratio = (
                        daily_available[valid_days] / daily_active[valid_days]
                    ).astype(float)
                    cov_mean = float(coverage_ratio.mean())
                    cov_p10 = float(coverage_ratio.quantile(0.10))
                    cov_p90 = float(coverage_ratio.quantile(0.90))
                    self.logger.info(
                        f"日度覆盖率（池内）: 平均={cov_mean:.2%}, P10={cov_p10:.2%}, P90={cov_p90:.2%}"
                    )
            except Exception as e:
                self.logger.debug(f"日度覆盖率统计失败: {e}")
            return factor_df_filled
        except Exception as e:
            self.logger.warning(f"动态池NaN统计失败，回退到矩形统计: {e}")
            return self._prepare_rectangular_composite_matrix(factor_df, factor_name)

    def _prepare_composite_factor_matrix(
        self,
        composite_series: pd.Series,
        factor_name: str,
        pe_cfg: Mapping[str, Any],
    ) -> pd.DataFrame:
        """Unstack composite Series, apply dynamic/rectangular fill, and preserve attrs."""
        orig_composite_attrs = dict(getattr(composite_series, "attrs", {}) or {})
        plain_composite = strip_pandas_attrs(composite_series)
        factor_df = plain_composite.unstack(level="stock_code")

        use_dynamic_nan = bool(pe_cfg.get("use_dynamic_pool_nan_metrics", True))
        ffill_within_membership = bool(pe_cfg.get("ffill_within_membership", False))

        if use_dynamic_nan:
            factor_df_filled = self._apply_dynamic_pool_composite_mask(
                plain_composite,
                factor_df,
                factor_name,
                ffill_within_membership=ffill_within_membership,
            )
        else:
            factor_df_filled = self._prepare_rectangular_composite_matrix(
                factor_df, factor_name
            )
        return restore_pandas_attrs(factor_df_filled, orig_composite_attrs)

    def _fetch_and_log_composite_pricing_alignment(
        self,
        factor_df_filled: pd.DataFrame,
        stocks: List[Any],
        dates: pd.Index,
        factor_name: str,
        *,
        effective_run_alphalens: bool,
        resolved_execution_lag: int,
    ) -> pd.Series:
        """Load pricing series and log date/asset alignment coverage."""
        pricing = self._get_pricing_data(
            stocks,
            dates,
            future_periods=(None if effective_run_alphalens else 0),
            execution_lag=resolved_execution_lag,
        )

        if pricing.empty:
            raise RuntimeError(f"missing pricing: {factor_name}")

        self.logger.info(f"价格数据记录数: {len(pricing)}")

        factor_dates = set(factor_df_filled.index)
        price_dates = set(pricing.index.get_level_values("date"))
        price_assets = set(pricing.index.get_level_values("asset"))
        common_dates = factor_dates & price_dates
        common_assets = set(stocks) & price_assets

        self.logger.info("数据对齐检查:")
        self.logger.info(
            f"  因子日期数: {len(factor_dates)}, 价格日期数: {len(price_dates)}, 共同日期数: {len(common_dates)}"
        )
        self.logger.info(
            f"  因子股票数: {len(stocks)}, 价格股票数: {len(price_assets)}, 共同股票数: {len(common_assets)}"
        )

        date_alignment_ratio = (
            len(common_dates) / len(factor_dates) if len(factor_dates) > 0 else 0
        )
        asset_alignment_ratio = (
            len(common_assets) / len(stocks) if len(stocks) > 0 else 0
        )

        self.logger.info(
            f"  日期对齐率: {date_alignment_ratio:.2%}, 股票对齐率: {asset_alignment_ratio:.2%}"
        )

        if date_alignment_ratio < 0.5:
            self.logger.warning(
                f"因子和价格数据日期对齐率低: {date_alignment_ratio:.2%}"
            )

        if asset_alignment_ratio < 0.8:
            self.logger.warning(
                f"因子和价格数据股票对齐率低: {asset_alignment_ratio:.2%}"
            )
        return pricing

    def _record_skipped_alphalens_diagnostic(
        self,
        composite_series: pd.Series,
        factor_name: str,
        stocks: List[Any],
        pe_cfg: Mapping[str, Any],
        *,
        run_alphalens: bool,
        synthesis_name: Optional[str],
        reuse_evidence: Optional[Dict[str, str]],
    ) -> None:
        """Log and record diagnostics/artifacts when alphalens evaluation is skipped."""
        self.logger.info(
            f"[REUSE] 跳过 alphalens/IC 分析 (复用回放或非日频/单标的模式): {factor_name}"
        )
        if not hasattr(self, "_execution_metrics"):
            return

        if bool(pe_cfg.get("skip_alphalens_analysis", False)):
            skip_reason = "skip_alphalens_analysis"
        elif getattr(self, "frequency", "1d") != "1d":
            skip_reason = "non_daily_frequency"
        elif getattr(self, "result_writer", None) is None:
            skip_reason = "no_local_db"
        elif not bool(run_alphalens):
            skip_reason = "synthesis_reuse"
        else:
            skip_reason = "single_instrument"

        resolved_sname = self._resolve_active_synthesis_name(factor_name, synthesis_name)
        diagnostic = {
            "synthesis_name": resolved_sname,
            "factor_name": factor_name,
            "status": "succeeded",
            "evaluation_mode": "composite_only",
            "skip_reason": skip_reason,
            "frequency": getattr(self, "frequency", "1d"),
            "stock_count": len(stocks),
            "finite_score_count": int(
                np.isfinite(composite_series.to_numpy(dtype=float)).sum()
            ),
        }
        if skip_reason == "synthesis_reuse" and reuse_evidence:
            diagnostic.update(reuse_evidence)
        if skip_reason == "single_instrument":
            diagnostic["instruments"] = [str(item) for item in stocks]
            exec_artifacts = getattr(self, "_execution_artifacts", None)
            exec_dir = getattr(self, "execution_dir", None)
            if exec_artifacts is not None and exec_dir is not None:
                safe_name = "".join(
                    ch if ch.isalnum() or ch in {"-", "_"} else "_"
                    for ch in f"{resolved_sname}_{factor_name}"
                ).strip("_") or "composite"
                from utils.local_outputs import _default_protected_paths
                from utils.protected_paths import ensure_anchored_dir, is_forbidden_volume_or_fs_root, write_bytes_anchored

                scores_path = Path(exec_dir) / f"composite_scores_{safe_name}.csv"
                mount_info = getattr(self, "_output_mount_info", None)
                m_root, m_id = mount_info if mount_info is not None else (None, None)
                prot = _default_protected_paths()
                if is_forbidden_volume_or_fs_root(scores_path.parent, scores_path.parent.resolve()):
                    raise ValueError(f"execution_dir must not target filesystem or volume root: {scores_path.parent}")
                ensure_anchored_dir(
                    scores_path.parent, protected=prot, label="execution_dir",
                    mount_root=m_root, expected_mount_id=m_id, for_parent=True,
                )
                csv_bytes = composite_series.rename("composite_value").to_frame().to_csv().encode("utf-8")
                write_bytes_anchored(
                    scores_path, csv_bytes, protected=prot, label=scores_path.name,
                    mount_root=m_root, expected_mount_id=m_id,
                )
                exec_artifacts.append({
                    "artifact_type": "composite_scores",
                    "synthesis_name": resolved_sname,
                    "factor_name": factor_name,
                    "path": str(scores_path.resolve()),
                    "sha256": hashlib.sha256(scores_path.read_bytes()).hexdigest(),
                })
        self._execution_metrics["synthesis_diagnostics"].append(diagnostic)

    def _run_and_persist_composite_alphalens(
        self,
        factor_df_filled: pd.DataFrame,
        pricing: pd.Series,
        factor_name: str,
        resolved_execution_lag: int,
    ) -> None:
        """Execute alphalens evaluation for composite factor and persist IC/IR results."""
        if self.config.get("performance_evaluation", {}).get(
            "allow_high_data_loss", True
        ):
            # 动态池分析通常会产生大量的数据丢失（非池内股票），因此需要提高max_loss
            results = self._run_alphalens_analysis(
                factor_df_filled,
                pricing,
                factor_name,
                max_loss=0.99,
                execution_lag=resolved_execution_lag,
            )
        else:
            results = self._run_alphalens_analysis(
                factor_df_filled,
                pricing,
                factor_name,
                execution_lag=resolved_execution_lag,
            )

        if results is not None and isinstance(results, dict) and results:
            if self._save_analysis_results(factor_name, results):
                self.logger.info(
                    f"合成因子 {factor_name} 分析完成，已保存IC/IR结果"
                )
            else:
                raise RuntimeError(f"analysis persistence failed: {factor_name}")
        else:
            raise RuntimeError(f"analysis returned no results: {factor_name}")

    def direct_analyze_composite_factor(
        self,
        composite_series: pd.Series,
        factor_name: str,
        run_alphalens: bool = True,
        *,
        synthesis_name: Optional[str] = None,
        execution_lag: Optional[int] = None,
        reuse_evidence: Optional[Dict[str, str]] = None,
        pit_replay_panel: Optional[pd.DataFrame] = None,
    ):
        """直接分析合成因子而不保存到数据库 - 内存模式

        Args:
            run_alphalens: 是否运行 alphalens/IC 分析。在 synthesis_reuse 复用回放模式下，
                IC 结果与基线一致且与 overlay 无关，可置 False 以跳过冗余计算与落库。
        """
        if composite_series.empty:
            raise RuntimeError(f"empty composite factor: {factor_name}")

        # 可选：评估阶段按月份跳过部分数据（例如策略在1、4月不交易）
        if getattr(self, "skip_months_evaluation", False) and getattr(
            self, "skip_months", None
        ):
            composite_series = self._apply_skip_months(composite_series)
            if composite_series.empty:
                raise RuntimeError(f"empty composite after calendar filter: {factor_name}")

        self.logger.info(
            f"开始直接分析合成因子: {factor_name}，数据点: {len(composite_series)}"
        )

        try:
            dates, stocks = self._log_composite_factor_quality(
                composite_series, factor_name
            )
            pe_cfg = (
                self.config.get("performance_evaluation", {})
                if isinstance(self.config.get("performance_evaluation", {}), dict)
                else {}
            )
            factor_df_filled = self._prepare_composite_factor_matrix(
                composite_series, factor_name, pe_cfg
            )
            effective_run_alphalens = (
                bool(run_alphalens)
                and not bool(pe_cfg.get("skip_alphalens_analysis", False))
                and getattr(self, "frequency", "1d") == "1d"
                and len(stocks) >= 2
                and getattr(self, "result_writer", None) is not None
            )
            resolved_execution_lag = self._resolve_evaluation_execution_lag(
                execution_lag
            )
            pricing = self._fetch_and_log_composite_pricing_alignment(
                factor_df_filled,
                stocks,
                dates,
                factor_name,
                effective_run_alphalens=effective_run_alphalens,
                resolved_execution_lag=resolved_execution_lag,
            )

            # Top-K 策略模拟 (Qlib 回测已移除)
            pe_config = self.config.get("performance_evaluation", {})
            top_k_cfg = pe_config.get("top_k_strategy", {})
            if top_k_cfg.get("enabled", False):
                self._run_vectorbt_backtest(
                    factor_df_filled,
                    factor_name,
                    pricing,
                    synthesis_name=synthesis_name or getattr(self, "_active_synthesis_name", None),
                    **({"pit_replay_panel": pit_replay_panel} if pit_replay_panel is not None else {}),
                )

            if not effective_run_alphalens:
                self._record_skipped_alphalens_diagnostic(
                    composite_series,
                    factor_name,
                    stocks,
                    pe_cfg,
                    run_alphalens=run_alphalens,
                    synthesis_name=synthesis_name,
                    reuse_evidence=reuse_evidence,
                )
                return

            self._run_and_persist_composite_alphalens(
                factor_df_filled,
                pricing,
                factor_name,
                resolved_execution_lag,
            )
        except Exception as e:
            self.logger.error(f"直接分析合成因子 {factor_name} 失败: {e}")
            import traceback

            traceback.print_exc()
            raise

    def _resolve_active_synthesis_name(
        self, factor_name: str, synthesis_name: Optional[str] = None
    ) -> Optional[str]:
        synthesis_methods = self.config.get("synthesis_methods", {})
        if not synthesis_methods:
            return None
        if synthesis_name:
            if synthesis_name not in synthesis_methods:
                raise ValueError(
                    f"Unknown synthesis_name {synthesis_name!r}; expected one of {list(synthesis_methods)}"
                )
            return synthesis_name
        active = getattr(self, "_active_synthesis_name", None)
        if active and active in synthesis_methods:
            return active
        prefix = str(
            self.config.get("output_settings", {}).get("composite_factor_prefix") or ""
        )
        matched = [
            name
            for name in synthesis_methods
            if factor_name == name
            or (prefix and factor_name == f"{prefix}_{name}")
        ]
        if len(matched) == 1:
            return matched[0]
        if len(synthesis_methods) == 1:
            return next(iter(synthesis_methods))
        raise ValueError(
            f"Cannot resolve synthesis_name for {factor_name!r} among {list(synthesis_methods)}"
        )

    def _run_vectorbt_backtest(self, factor_df: pd.DataFrame, factor_name: str, pricing: pd.Series, *, synthesis_name: Optional[str] = None, pit_replay_panel: Optional[pd.DataFrame] = None) -> None:
        _backtest_bridge.run_vectorbt_backtest(self, factor_df, factor_name, pricing, synthesis_name=synthesis_name, runner_cls=self._runtime_dep("VectorBTBacktestRunner", VectorBTBacktestRunner), pit_replay_panel=pit_replay_panel)

    _wide_factor_panel = staticmethod(_backtest_bridge.wide_factor_panel)

    def _run_p2_benchmark_suite(self, **kwargs) -> Dict[str, Any]:
        return _backtest_bridge.run_p2_benchmark_suite(self, **kwargs)

    def _write_p2_benchmark_report(self, report: Dict[str, Any]) -> Optional[str]:
        return _backtest_bridge.write_p2_benchmark_report(self, report)

    def _compute_predict_period_dynamic_pools(
        self, train_end, predict_window_days: int, method_name: str = "synthesis"
    ) -> Optional[Dict[str, set]]:
        """计算预测期的动态股票池 - 代理到核心模块"""
        return self._runtime_dep("core_compute_predict_period_dynamic_pools", core_compute_predict_period_dynamic_pools)(
            price_conn=self._get_price_conn(),
            config=self.config,
            fundamental_table=self.fundamental_table,
            price_table=self.price_table,
            db_backend=self.db_backend,
            train_end=train_end,
            predict_window_days=predict_window_days,
            method_name=method_name,
            custom_logger=self.logger,
        )

    def _compute_dynamic_pools_for_topk(self, start_date: str, end_date: str) -> dict:
        """为Top-K策略评估计算动态股票池 - 代理到核心模块"""
        return self._runtime_dep("core_compute_dynamic_pools_for_topk", core_compute_dynamic_pools_for_topk)(
            price_conn=self._get_price_conn(),
            config=self.config,
            fundamental_table=self.fundamental_table,
            price_table=self.price_table,
            db_backend=self.db_backend,
            start_date=start_date,
            end_date=end_date,
            custom_logger=self.logger,
        )

    def _get_pricing_data(
        self,
        stocks: list,
        dates: pd.Index,
        *,
        future_periods: Optional[int] = None,
        execution_lag: Optional[int] = None,
    ) -> pd.Series:
        """获取价格数据用于alphalens分析 - 代理到核心模块"""
        if future_periods is not None:
            resolved_future = future_periods
        else:
            cfg = getattr(self, "config", None)
            pe_cfg = (
                cfg.get("performance_evaluation", {})
                if isinstance(cfg, Mapping)
                and isinstance(cfg.get("performance_evaluation", {}), Mapping)
                else {}
            )
            ic_periods = tuple(pe_cfg.get("ic_periods") or (1, 5, 10))
            resolved_lag = self._resolve_evaluation_execution_lag(execution_lag)
            resolved_future = max(ic_periods) + resolved_lag
        use_label = resolved_future > 0
        return self._runtime_dep("core_get_pricing_data", core_get_pricing_data)(
            price_conn=(self._get_label_price_conn() if use_label else self._get_price_conn()),
            price_table=self.price_table,
            stocks=stocks,
            dates=dates,
            skip_months=getattr(self, "skip_months", None),
            skip_months_evaluation=getattr(self, "skip_months_evaluation", False),
            custom_logger=self.logger,
            pit_enabled=self._effective_pit_enabled(),
            future_periods=resolved_future,
            slot=(self._get_label_slot() if use_label else self._get_slot()) if self._use_slot_feeds() else None,
            frequency=getattr(self, "frequency", "1d"),
        )

    def _get_open_price_data(
        self, stocks: list, start_date, end_date, *, for_label: bool = False
    ) -> Optional[pd.DataFrame]:
        """获取开盘价数据用于VectorBT回测 - 代理到核心模块"""
        return self._runtime_dep("core_get_open_price_data", core_get_open_price_data)(
            price_conn=(self._get_label_price_conn() if for_label else self._get_price_conn()),
            price_table=self.price_table,
            stocks=stocks,
            start_date=start_date,
            end_date=end_date,
            custom_logger=self.logger,
            pit_enabled=self._effective_pit_enabled(),
            for_label=for_label,
            slot=(self._get_label_slot() if for_label else self._get_slot()) if self._use_slot_feeds() else None,
            frequency=getattr(self, "frequency", "1d"),
        )

    def _get_complete_price_data_for_vectorbt(self, stocks: list, start_date: str, end_date: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        return _backtest_bridge.get_complete_price_data_for_vectorbt(self, stocks, start_date, end_date)

    def _resolve_active_slot(self, pricing: Any = None):
        explicit = getattr(self, "market_slot", None)
        slot_arg = explicit
        if slot_arg is None and hasattr(self, "_use_slot_feeds") and self._use_slot_feeds():
            slot_arg = self._get_slot()
        if slot_arg is None:
            return None
        # Preserve jq_ashare_local's forward-return pkl cache unless roll metadata is present.
        if (
            getattr(slot_arg, "slot_id", None) == "jq_ashare_local"
            and not (isinstance(pricing, pd.Series) and "concrete_instrument_id" in pricing.attrs)
        ):
            return None
        return slot_arg

    def _resolve_evaluation_execution_lag(
        self, execution_lag: Optional[int] = None
    ) -> int:
        """Resolve execution_lag for already trade-date-aligned composite panels.

        Composite factor panels produced by FactorSynthesizer are already shifted
        by the loader so row T carries T-1 features and match
        ExecutionConvention.CLOSE_TO_CLOSE training labels (close[T+h]/close[T]-1).
        Evaluation defaults to execution_lag=0 unless explicitly overridden or
        required by the active slot's execution_profile.min_entry_offset_bars.
        """
        if execution_lag is None:
            cfg = getattr(self, "config", None)
            pe_cfg = cfg.get("performance_evaluation", {}) if isinstance(cfg, Mapping) else {}
            raw_lag = pe_cfg.get("execution_lag") if isinstance(pe_cfg, Mapping) else None
            if raw_lag is None:
                slot_arg = self._resolve_active_slot()
                min_lag = (
                    int(slot_arg.microstructure.execution_profile.min_entry_offset_bars)
                    if slot_arg is not None
                    and getattr(getattr(slot_arg, "microstructure", None), "execution_profile", None) is not None
                    else 0
                )
                resolved = max(0, min_lag)
            else:
                resolved = raw_lag
        else:
            resolved = execution_lag
        if (
            isinstance(resolved, (bool, np.bool_))
            or not isinstance(resolved, (int, np.integer))
            or int(resolved) < 0
        ):
            raise ValueError("execution_lag must be a non-negative integer")
        return int(resolved)

    def _validate_alphalens_max_loss(
        self, input_count: int, retained_count: int, max_loss: float
    ) -> None:
        """Raise MaxLossExceededError when retained-sample loss exceeds max_loss."""
        loss = (input_count - retained_count) / input_count if input_count else 0.0
        if loss > max_loss:
            raise MaxLossExceededError(
                f"max_loss exceeded: loss={loss:.6g}, max_loss={max_loss:.6g}, "
                f"retained={retained_count}/{input_count}"
            )

    def _build_minimal_alphalens_result(
        self,
        *,
        input_count: int,
        max_loss: float,
        unique_periods: Tuple[int, ...],
        resolved_calendar: Any,
        retained_count: int = 0,
        datetimes: Optional[pd.DatetimeIndex] = None,
    ) -> dict:
        """Validate max_loss on empty/degenerate evaluation and return minimal structure."""
        self._validate_alphalens_max_loss(input_count, retained_count, max_loss)
        return _minimal_daily_evaluation_results(
            unique_periods, trading_calendar=resolved_calendar, datetimes=datetimes
        )

    def _validate_and_resolve_alphalens_inputs(
        self,
        factor_df: pd.DataFrame,
        pricing: pd.Series,
        max_loss: float,
        execution_lag: Optional[int],
    ) -> Tuple[
        int,
        Mapping[str, Any],
        Mapping[str, Any],
        int,
        Tuple[int, ...],
        Any,
        Any,
    ]:
        """Validate parameters/inputs and resolve horizons, slot, and trading calendar."""
        resolved_lag = self._resolve_evaluation_execution_lag(execution_lag)
        cfg = getattr(self, "config", None)
        cfg_map = cfg if isinstance(cfg, Mapping) else {}
        pe_cfg = (
            cfg_map.get("performance_evaluation", {})
            if isinstance(cfg_map.get("performance_evaluation", {}), Mapping)
            else {}
        )
        n_quantiles = pe_cfg.get("quantiles", 10)
        periods = tuple(pe_cfg.get("ic_periods") or (1, 5, 10))

        unique_periods = tuple(dict.fromkeys(validate_daily_horizons(periods, resolved_lag)))
        if (
            isinstance(max_loss, (bool, np.bool_))
            or not isinstance(max_loss, Real)
            or not np.isfinite(max_loss)
            or not 0 <= max_loss <= 1
        ):
            raise ValueError("max_loss must be a finite number in [0, 1]")
        if (
            isinstance(n_quantiles, (bool, np.bool_))
            or not isinstance(n_quantiles, (int, np.integer))
            or int(n_quantiles) < 2
        ):
            raise ValueError("n_quantiles must be an integer >= 2")
        n_quantiles = int(n_quantiles)
        if not isinstance(factor_df, pd.DataFrame):
            raise TypeError("factor_df must be a DataFrame")
        if not isinstance(pricing, pd.Series):
            raise TypeError("pricing must be a Series")
        require_single_market_db(factor_df, pricing)
        if not factor_df.empty:
            if isinstance(factor_df.index, pd.MultiIndex):
                raise ValueError("factor_df must have a one-dimensional date index")
            pd.to_datetime(factor_df.index, errors="raise")
            factor_df.to_numpy(dtype=float, na_value=np.nan)
        if not pricing.empty and (
            not isinstance(pricing.index, pd.MultiIndex) or pricing.index.nlevels != 2
        ):
            raise ValueError("pricing must have a two-level asset/date index")

        slot_arg = self._resolve_active_slot(pricing)
        resolved_calendar = (
            pricing.attrs.get("trading_calendar")
            if isinstance(pricing, pd.Series)
            else None
        )
        if resolved_calendar is None and slot_arg is not None:
            resolved_calendar = getattr(slot_arg, "calendar", None)
        if not pricing.empty:
            resolved_calendar = resolve_daily_calendar(pricing, resolved_calendar)
            date_level = "date" if "date" in pricing.index.names else -1
            pricing_dates = pd.to_datetime(pricing.index.get_level_values(date_level))
            if getattr(pricing_dates, "tz", None) is not None:
                pricing_dates = pricing_dates.tz_localize(None)
            resolved_calendar.validate_coverage(pricing_dates.min(), pricing_dates.max())
        if not factor_df.empty and len(factor_df.columns.unique()) < 2:
            raise InsufficientCrossSectionAssets()

        return (
            resolved_lag,
            cfg_map,
            pe_cfg,
            n_quantiles,
            unique_periods,
            slot_arg,
            resolved_calendar,
        )

    def _align_alphalens_factor_and_prices(
        self,
        factor_df: pd.DataFrame,
        pricing: pd.Series,
        resolved_calendar: Any,
        *,
        input_count: int,
        max_loss: float,
        unique_periods: Tuple[int, ...],
    ) -> Tuple[
        Optional[dict],
        Optional[Tuple[pd.Series, pd.DataFrame, pd.DatetimeIndex, pd.Timestamp]],
    ]:
        """Align factor dates with pricing wide panel and extract finite stacked observations."""
        if factor_df.empty or input_count == 0 or pricing.empty:
            return (
                self._build_minimal_alphalens_result(
                    input_count=input_count,
                    max_loss=max_loss,
                    unique_periods=unique_periods,
                    resolved_calendar=resolved_calendar,
                ),
                None,
            )

        prices_df = _pricing_series_to_wide(pricing)
        if prices_df.empty:
            return (
                self._build_minimal_alphalens_result(
                    input_count=input_count,
                    max_loss=max_loss,
                    unique_periods=unique_periods,
                    resolved_calendar=resolved_calendar,
                ),
                None,
            )

        factor_idx = pd.to_datetime(factor_df.index, errors="raise")
        if getattr(factor_idx, "tz", None) is not None:
            factor_idx = factor_idx.tz_localize(None)
        factor_aligned = factor_df.copy()
        factor_aligned.index = factor_idx
        factor_aligned = factor_aligned[
            ~factor_aligned.index.duplicated(keep="last")
        ].sort_index()
        common_dates = factor_aligned.index.intersection(prices_df.index)
        if common_dates.empty:
            raise ValueError("No overlapping dates after business day alignment")
        signal_start, signal_end = common_dates.min(), common_dates.max()
        cal_sessions = pd.DatetimeIndex(
            resolved_calendar.sessions(signal_start, signal_end), name="date"
        )
        if getattr(cal_sessions, "tz", None) is not None:
            cal_sessions = cal_sessions.tz_localize(None)
        factor_fixed = factor_aligned.loc[common_dates].dropna(how="all")
        if factor_fixed.empty:
            return (
                self._build_minimal_alphalens_result(
                    input_count=input_count,
                    max_loss=max_loss,
                    unique_periods=unique_periods,
                    resolved_calendar=resolved_calendar,
                    datetimes=cal_sessions,
                ),
                None,
            )
        prices_fixed = prices_df.loc[prices_df.index >= signal_start]

        factor_stack = factor_fixed.stack()
        factor_vals = factor_stack.to_numpy(dtype=float, na_value=np.nan)
        factor_valid = factor_stack.loc[np.isfinite(factor_vals)].astype(float)
        factor_valid.index.names = ["date", "asset"]
        if factor_valid.empty:
            return (
                self._build_minimal_alphalens_result(
                    input_count=input_count,
                    max_loss=max_loss,
                    unique_periods=unique_periods,
                    resolved_calendar=resolved_calendar,
                    datetimes=cal_sessions,
                ),
                None,
            )
        return None, (factor_valid, prices_fixed, cal_sessions, signal_end)

    def _compute_aligned_alphalens_returns(
        self,
        factor_df: pd.DataFrame,
        factor_valid: pd.Series,
        pricing: pd.Series,
        prices_fixed: pd.DataFrame,
        *,
        cfg_map: Mapping[str, Any],
        pe_cfg: Mapping[str, Any],
        resolved_calendar: Any,
        slot_arg: Any,
        unique_periods: Tuple[int, ...],
        resolved_lag: int,
        cal_sessions: pd.DatetimeIndex,
        signal_end: pd.Timestamp,
        input_count: int,
        max_loss: float,
    ) -> Tuple[
        Optional[dict],
        Optional[Tuple[pd.Series, pd.DataFrame, List[str], pd.DatetimeIndex]],
    ]:
        """Compute/load forward returns and slice factor/returns to evaluable sessions."""
        calc_cls = self._runtime_dep("ForwardReturnsCalculator", ForwardReturnsCalculator)
        if cfg_map.get("use_precomputed_returns", False):
            cache_dir = pe_cfg.get(
                "forward_returns_cache_dir",
                cfg_map.get("forward_returns_cache_dir", "./cache"),
            )
            returns_calculator = calc_cls(
                cache_dir=cache_dir, trading_calendar=resolved_calendar, slot=slot_arg
            )
            factor_dates = pd.to_datetime(factor_df.index)
            end_dt = factor_dates.max()
            if slot_arg is not None:
                date_level = "date" if "date" in pricing.index.names else -1
                pricing_dates = pd.to_datetime(pricing.index.get_level_values(date_level))
                if not pricing_dates.empty:
                    end_dt = max(end_dt, pricing_dates.max())
            forward_returns = returns_calculator.calculate_or_load_forward_returns(
                pricing,
                list(factor_df.columns),
                factor_dates.min().strftime("%Y-%m-%d"),
                end_dt.strftime("%Y-%m-%d"),
                unique_periods,
                execution_lag=resolved_lag,
            )
        else:
            label_pricing = pricing
            if slot_arg is None:
                label_pricing = prices_fixed.stack().dropna()
                label_pricing.index.names = ["date", "asset"]
                label_pricing.attrs = dict(pricing.attrs)
                if (
                    resolved_calendar is not None
                    and "trading_calendar" not in label_pricing.attrs
                ):
                    label_pricing.attrs["trading_calendar"] = resolved_calendar
            forward_returns = calc_cls(
                trading_calendar=resolved_calendar, slot=slot_arg,
            ).calculate_forward_returns(
                label_pricing, periods=unique_periods, execution_lag=resolved_lag
            )

        normalized_returns = _normalize_forward_returns_df(forward_returns, pricing, slot_arg)
        columns = [
            f"{int(p)}D"
            for p in unique_periods
            if f"{int(p)}D" in normalized_returns.columns
        ]
        if not columns:
            return (
                self._build_minimal_alphalens_result(
                    input_count=input_count,
                    max_loss=max_loss,
                    unique_periods=unique_periods,
                    resolved_calendar=resolved_calendar,
                    datetimes=cal_sessions[:0],
                ),
                None,
            )

        aligned_returns = normalized_returns[columns].reindex(factor_valid.index)
        has_valid_return = np.isfinite(
            aligned_returns.to_numpy(dtype=float, na_value=np.nan)
        ).any(axis=1)
        factor_assets = normalized_returns.index.get_level_values(1).isin(factor_df.columns)
        has_label = factor_assets & np.isfinite(
            normalized_returns[columns].to_numpy(dtype=float, na_value=np.nan)
        ).any(axis=1)
        if not has_label.any() or not has_valid_return.any():
            return (
                self._build_minimal_alphalens_result(
                    input_count=input_count,
                    max_loss=max_loss,
                    unique_periods=unique_periods,
                    resolved_calendar=resolved_calendar,
                    datetimes=cal_sessions[:0],
                ),
                None,
            )

        evaluable_end = min(
            signal_end, normalized_returns.index.get_level_values(0)[has_label].max()
        )
        signal_grid = cal_sessions[cal_sessions <= evaluable_end]
        eval_factor = factor_valid.loc[
            factor_valid.index.get_level_values(0).isin(signal_grid)
        ]
        if eval_factor.empty:
            return (
                self._build_minimal_alphalens_result(
                    input_count=input_count,
                    max_loss=max_loss,
                    unique_periods=unique_periods,
                    resolved_calendar=resolved_calendar,
                    datetimes=signal_grid,
                ),
                None,
            )
        eval_returns = aligned_returns.loc[eval_factor.index]
        return None, (eval_factor, eval_returns, columns, signal_grid)

    def _evaluate_alphalens_panel(
        self,
        eval_factor: pd.Series,
        eval_returns: pd.DataFrame,
        columns: List[str],
        signal_grid: pd.DatetimeIndex,
        *,
        n_quantiles: int,
        input_count: int,
        max_loss: float,
    ) -> Tuple[EvaluationPanel, Any, np.ndarray]:
        """Run EvaluationEngine on aligned factor/returns and enforce max_loss."""
        long_df = pd.DataFrame(
            {
                "factor": eval_factor.to_numpy(dtype=float, na_value=np.nan),
                **{
                    col: eval_returns[col].to_numpy(dtype=float, na_value=np.nan)
                    for col in columns
                },
            },
            index=eval_factor.index,
        )
        panel = EvaluationPanel.from_long(long_df, datetimes=signal_grid)
        engine_cls = self._runtime_dep("EvaluationEngine", EvaluationEngine)
        statistics = (
            engine_cls("cross_sectional", "daily")
            .evaluate(
                panel,
                n_quantiles=n_quantiles,
                return_mode="cross_section_excess",
                bucket_standard_errors=True,
                resolve_calibration=True,
            )
            .splits["full"]
            .statistics
        )

        any_valid_return = np.logical_or.reduce([panel.valid[col] for col in columns])
        valid_labels = np.where(any_valid_return, statistics.quantiles.labels, 0)
        retained_count = int(np.count_nonzero(valid_labels > 0))
        self._validate_alphalens_max_loss(input_count, retained_count, max_loss)
        return panel, statistics, valid_labels

    def _assemble_alphalens_result_dict(
        self,
        panel: EvaluationPanel,
        statistics: Any,
        valid_labels: np.ndarray,
        columns: List[str],
        resolved_calendar: Any,
    ) -> dict:
        """Assemble ic, ir, quantile_returns, and std_err DataFrames from statistics."""
        ic_data = pd.DataFrame(
            {col: statistics.horizons[col].ic.values for col in columns},
            index=panel.datetimes,
        )
        ic_data.attrs["hac_inference"] = {
            col: (
                interval_usability_payload(statistics.horizons[col].interval_usability)
                if statistics.horizons[col].interval_usability is not None
                else asdict(
                    evaluate_interval_usability(
                        statistics.horizons[col].hac,
                        point_estimate=statistics.horizons[col].ic_summary.mean,
                    )
                )
            )
            for col in columns
        }
        _attach_trading_calendar_attr(ic_data, resolved_calendar)

        ir_df = pd.DataFrame(
            {"ir": [float(statistics.horizons[col].ic_summary.icir) for col in columns]},
            index=columns,
        )
        ir_df.index.name = "period"

        n_buckets = statistics.turnover.shape[1]
        present = np.zeros((len(panel.datetimes), n_buckets + 1), dtype=bool)
        rows, cols = np.nonzero(valid_labels)
        present[rows, valid_labels[rows, cols]] = True
        bucket, date_idx = np.nonzero(present.T)
        q_index = pd.MultiIndex.from_arrays(
            [bucket, panel.datetimes.take(date_idx)],
            names=["factor_quantile", "date"],
        )
        quantile_returns = pd.DataFrame(
            {
                col: statistics.horizons[col].bucket_returns[date_idx, bucket - 1]
                for col in columns
            },
            index=q_index,
        )
        std_err = pd.DataFrame(
            {
                col: statistics.horizons[col].bucket_standard_errors[date_idx, bucket - 1]
                for col in columns
            },
            index=q_index,
        )
        return {
            "ic": ic_data,
            "ir": ir_df,
            "quantile_returns": quantile_returns,
            "std_err": std_err,
        }

    def _run_alphalens_analysis(
        self,
        factor_df: pd.DataFrame,
        pricing: pd.Series,
        factor_name: str,
        max_loss: float = 0.35,
        *,
        execution_lag: Optional[int] = None,
    ) -> dict:
        """Evaluate the daily composite directly via EvaluationEngine and ForwardReturnsCalculator."""
        (
            resolved_lag,
            cfg_map,
            pe_cfg,
            n_quantiles,
            unique_periods,
            slot_arg,
            resolved_calendar,
        ) = self._validate_and_resolve_alphalens_inputs(
            factor_df, pricing, max_loss, execution_lag
        )

        input_count = (
            int(np.isfinite(factor_df.to_numpy(dtype=float, na_value=np.nan)).sum())
            if not factor_df.empty
            else 0
        )

        minimal_result, aligned = self._align_alphalens_factor_and_prices(
            factor_df,
            pricing,
            resolved_calendar,
            input_count=input_count,
            max_loss=max_loss,
            unique_periods=unique_periods,
        )
        if minimal_result is not None:
            return minimal_result
        factor_valid, prices_fixed, cal_sessions, signal_end = aligned

        minimal_result, eval_inputs = self._compute_aligned_alphalens_returns(
            factor_df,
            factor_valid,
            pricing,
            prices_fixed,
            cfg_map=cfg_map,
            pe_cfg=pe_cfg,
            resolved_calendar=resolved_calendar,
            slot_arg=slot_arg,
            unique_periods=unique_periods,
            resolved_lag=resolved_lag,
            cal_sessions=cal_sessions,
            signal_end=signal_end,
            input_count=input_count,
            max_loss=max_loss,
        )
        if minimal_result is not None:
            return minimal_result
        eval_factor, eval_returns, columns, signal_grid = eval_inputs

        panel, statistics, valid_labels = self._evaluate_alphalens_panel(
            eval_factor,
            eval_returns,
            columns,
            signal_grid,
            n_quantiles=n_quantiles,
            input_count=input_count,
            max_loss=max_loss,
        )
        return self._assemble_alphalens_result_dict(
            panel, statistics, valid_labels, columns, resolved_calendar
        )

    def _safe_extract_scalar_value(self, data, metric_name: str) -> float:
        """
        安全地从pandas对象中提取标量值

        Args:
            data: 可能是DataFrame、Series或标量的数据
            metric_name: 指标名称，用于日志

        Returns:
            提取的标量值，如果无法提取则返回NaN
        """
        try:
            # 如果已经是标量
            if np.isscalar(data) or isinstance(data, (int, float)):
                return float(data) if not pd.isna(data) else np.nan

            # 如果是DataFrame
            if isinstance(data, pd.DataFrame):
                # 对于IR DataFrame，取'ir'列的第一个值
                if "ir" in data.columns:
                    ir_series = data["ir"]
                    if not ir_series.empty:
                        return (
                            float(ir_series.iloc[0])
                            if not pd.isna(ir_series.iloc[0])
                            else np.nan
                        )

                # 对于IC DataFrame，计算均值
                if data.shape[1] > 0:
                    mean_val = data.mean().mean()  # 先对每列求均值，再对所有列求均值
                    return float(mean_val) if not pd.isna(mean_val) else np.nan

            # 如果是Series
            elif isinstance(data, pd.Series):
                if not data.empty:
                    # 对于IC Series，计算均值
                    if metric_name.lower() == "ic":
                        mean_val = data.mean()
                        return float(mean_val) if not pd.isna(mean_val) else np.nan
                    # 对于其他Series，取第一个值
                    else:
                        return (
                            float(data.iloc[0]) if not pd.isna(data.iloc[0]) else np.nan
                        )

            self.logger.warning(f"无法从 {type(data)} 类型中提取 {metric_name} 标量值")
            return np.nan

        except Exception as e:
            self.logger.warning(f"提取 {metric_name} 标量值时出错: {e}")
            return np.nan

    def _clear_existing_results(self, factor_name: str):
        """清空指定因子的所有历史结果（确保全量覆盖）"""
        try:
            table_name = self.config["database"]["local_db"]["results_table"]
            self.logger.info(
                f"正在清空因子 {factor_name} 的所有历史分析结果 (表: {table_name})..."
            )

            self.logger.info(
                "[REPAIR_DEBUG] Clearing existing results through ResultWriter write session for %s",
                factor_name,
            )
            with self.result_writer.duckdb_write_session() as session:
                result = session.conn.execute(
                    f"DELETE FROM {table_name} WHERE factor_name = ?",
                    [factor_name],
                )
                # DuckDB 不直接返回 rowcount，使用 fetchone 或估计值
                rows = 0
                try:
                    # 尝试获取变更行数（DuckDB 某些版本支持）
                    rows = result.fetchone()[0] if result else 0
                except (TypeError, IndexError, AttributeError):
                    rows = -1  # 无法获取

            self.logger.info(f"已删除 {rows} 条历史记录 (全量清除)")

        except Exception as e:
            self.logger.error(f"清空历史结果失败: {e}")

    def _save_analysis_results(self, factor_name: str, results: dict) -> bool:
        """保存IC/IR分析结果到数据库"""
        try:
            # 详细的结果结构分析
            self.logger.info(f"=== 因子 {factor_name} 分析结果详情 ===")
            self.logger.info(f"结果字段: {list(results.keys())}")

            for key, value in results.items():
                if hasattr(value, "shape"):
                    self.logger.info(
                        f"  {key}: {type(value).__name__} 形状={value.shape}"
                    )
                else:
                    self.logger.info(f"  {key}: {type(value).__name__}")

            self._release_result_db_readers()

            # 1. 首先全量清除旧数据 (用户要求)
            self._clear_existing_results(factor_name)

            # 2. 保存新结果到数据库
            with self.result_writer.duckdb_write_session() as session:
                self.result_writer.write(factor_name, results, duckdb_conn=session.conn)
            self.logger.info(f"✅ 因子 {factor_name} 结果已成功写入数据库")

            # 写入月度池级别结果
            if self._runtime_dep("MONTHLY_WRITER_AVAILABLE", MONTHLY_WRITER_AVAILABLE):
                try:
                    monthly_writer = self._runtime_dep("MonthlyPoolResultWriter", MonthlyPoolResultWriter)(
                        self.local_duckdb_path,
                        "monthly_pool_results",
                        duckdb_path=self.local_duckdb_path,
                    )

                    # 从结果数据中推断股票数量
                    stock_count = 0
                    ic_data = results.get("ic")
                    if ic_data is not None and hasattr(ic_data, "shape"):
                        # 从IC数据推断股票数量（每日IC计算的股票数量）
                        stock_count = ic_data.shape[0] if ic_data.shape[0] > 0 else 0

                    # 准备月度写入器需要的数据格式
                    monthly_results = {
                        "ic": results.get("ic"),
                        "quantile_returns": results.get(
                            "quantile_returns", pd.DataFrame()
                        ),
                        "pool_type": "synthesis",  # 标识为合成因子
                        "factor_statistics": {"stock_count": stock_count},
                    }

                    monthly_writer.write(factor_name, monthly_results)
                    self.logger.info(
                        f"✅ 因子 {factor_name} 的月度池级别结果已写入数据库"
                    )

                except Exception as e:
                    self.logger.error(f"❌ 写入月度池级别结果失败: {e}")
                    # 不抛出异常，避免整个流程中断

            # 详细的IC分析
            if "ic" in results:
                ic_data = results["ic"]
                self._analyze_and_log_ic_data(factor_name, ic_data)
            else:
                self.logger.warning(f"⚠️ 因子 {factor_name} 缺少IC数据")

            # 详细的IR分析
            if "ir" in results:
                ir_data = results["ir"]
                self._analyze_and_log_ir_data(factor_name, ir_data)
            else:
                self.logger.warning(f"⚠️ 因子 {factor_name} 缺少IR数据")

            # 分位数收益分析
            if "quantile_returns" in results and not results["quantile_returns"].empty:
                qr_data = results["quantile_returns"]
                self._analyze_and_log_quantile_returns(factor_name, qr_data)
            else:
                self.logger.warning(f"⚠️ 因子 {factor_name} 缺少分位数收益数据")

            overall_ic_debug = (
                self._safe_extract_scalar_value(results.get("ic"), "ic")
                if "ic" in results
                else None
            )
            overall_ir_debug = (
                self._safe_extract_scalar_value(results.get("ir"), "ir")
                if "ir" in results
                else None
            )
            latest_backtest = None
            if getattr(self, "_vectorbt_result_summaries", None):
                for item in reversed(self._vectorbt_result_summaries):
                    if (
                        isinstance(item, dict)
                        and item.get("factor_name") == factor_name
                        and "error" not in item
                    ):
                        latest_backtest = item
                        break
            quality_debug = {
                "factor_name": factor_name,
                "has_ic": "ic" in results and results.get("ic") is not None,
                "has_ir": "ir" in results and results.get("ir") is not None,
                "has_quantile_returns": "quantile_returns" in results
                and results.get("quantile_returns") is not None,
                "backtest_summary_present": latest_backtest is not None,
            }
            if overall_ic_debug is not None and not pd.isna(overall_ic_debug):
                quality_debug["overall_ic"] = float(overall_ic_debug)
            if overall_ir_debug is not None and not pd.isna(overall_ir_debug):
                quality_debug["overall_ir"] = float(overall_ir_debug)
            if latest_backtest is not None:
                quality_debug["backtest_summary"] = {
                    key: latest_backtest.get(key)
                    for key in (
                        "selection_mode",
                        "top_pct",
                        "top_k",
                        "annual_return",
                        "sharpe_ratio",
                        "calmar_ratio",
                        "sortino_ratio",
                        "total_return",
                        "max_drawdown",
                        "trade_count",
                    )
                }
            self.logger.info(
                "[REPAIR_DEBUG] quality_metrics_snapshot=%s",
                json.dumps(quality_debug, ensure_ascii=False, sort_keys=True),
            )

            if hasattr(self, "_execution_metrics"):
                summary = {
                    "factor_name": factor_name,
                    "synthesis_name": getattr(self, "_active_synthesis_name", None),
                    "status": "succeeded",
                    "periods": {},
                    "ir_periods": {},
                }
                for key in ("overall_ic", "overall_ir"):
                    if key in quality_debug:
                        summary[key] = quality_debug[key]
                ic = results.get("ic")
                if isinstance(ic, pd.DataFrame):
                    for period in ic.columns:
                        values = ic[period].dropna()
                        if not values.empty:
                            summary["periods"][str(period)] = {
                                "mean_ic": float(values.mean()), "std_ic": float(values.std()),
                                "min_ic": float(values.min()), "max_ic": float(values.max()),
                                "positive_ratio": float((values > 0).mean()), "sample_count": len(values),
                            }
                ir = results.get("ir")
                if isinstance(ir, pd.DataFrame) and "ir" in ir:
                    summary["ir_periods"] = {str(k): float(v) for k, v in ir["ir"].dropna().items()}
                self._execution_metrics["ic_summaries"].append(summary)
            self.logger.info(f"=== 因子 {factor_name} 分析完成 ===")
            return True

        except Exception as e:
            self.logger.error(f"❌ 保存分析结果失败: {e}")
            import traceback

            self.logger.error(f"详细错误信息: {traceback.format_exc()}")
            # 不抛出异常，避免整个流程中断
            return False

    def _analyze_and_log_ic_data(self, factor_name: str, ic_data):
        """详细分析和记录IC数据"""
        try:
            if isinstance(ic_data, pd.DataFrame):
                # 多期间IC分析
                self.logger.info(f"📊 {factor_name} IC数据分析:")
                for period in ic_data.columns:
                    period_ic = ic_data[period].dropna()
                    if not period_ic.empty:
                        ic_mean = period_ic.mean()
                        ic_std = period_ic.std()
                        ic_min = period_ic.min()
                        ic_max = period_ic.max()
                        positive_ratio = (period_ic > 0).mean()

                        self.logger.info(
                            f"  {period}: 均值={ic_mean:.4f}, 标准差={ic_std:.4f}, 范围=[{ic_min:.4f}, {ic_max:.4f}], 正值占比={positive_ratio:.2%}, 样本数={len(period_ic)}"
                        )

                        if abs(ic_mean) > 0.02:
                            self.logger.info(f"  ✅ {period} IC表现良好 (|IC| > 0.02)")
                        elif abs(ic_mean) > 0.01:
                            self.logger.info(f"  🔶 {period} IC表现一般 (|IC| > 0.01)")
                        else:
                            self.logger.warning(
                                f"  ⚠️ {period} IC表现较弱 (|IC| ≤ 0.01)"
                            )
                    else:
                        self.logger.warning(f"  ❌ {period}: 无有效IC数据")

                # 总体IC评估
                overall_ic = self._safe_extract_scalar_value(ic_data, "ic")
                if not pd.isna(overall_ic):
                    self.logger.info(f"🎯 {factor_name} 整体IC: {overall_ic:.4f}")
                else:
                    self.logger.warning(f"⚠️ {factor_name} 整体IC: 无法计算")

            else:
                # 单一IC值
                ic_scalar = self._safe_extract_scalar_value(ic_data, "ic")
                if not pd.isna(ic_scalar):
                    self.logger.info(f"🎯 {factor_name} IC: {ic_scalar:.4f}")
                else:
                    self.logger.warning(f"⚠️ {factor_name} IC: 无法计算")

        except Exception as e:
            self.logger.error(f"IC数据分析失败: {e}")

    def _analyze_and_log_ir_data(self, factor_name: str, ir_data):
        """详细分析和记录IR数据"""
        try:
            if isinstance(ir_data, pd.DataFrame):
                # 多期间IR分析
                self.logger.info(f"📈 {factor_name} IR数据分析:")
                for index, row in ir_data.iterrows():
                    if "ir" in ir_data.columns:
                        ir_value = row["ir"]
                        if not pd.isna(ir_value):
                            self.logger.info(f"  {index}: IR={ir_value:.4f}")

                            if abs(ir_value) > 0.5:
                                self.logger.info(
                                    f"  ✅ {index} IR表现优秀 (|IR| > 0.5)"
                                )
                            elif abs(ir_value) > 0.2:
                                self.logger.info(
                                    f"  🔶 {index} IR表现良好 (|IR| > 0.2)"
                                )
                            else:
                                self.logger.warning(
                                    f"  ⚠️ {index} IR表现一般 (|IR| ≤ 0.2)"
                                )
                        else:
                            self.logger.warning(f"  ❌ {index}: IR为NaN")

                # 总体IR评估
                overall_ir = self._safe_extract_scalar_value(ir_data, "ir")
                if not pd.isna(overall_ir):
                    self.logger.info(f"🎯 {factor_name} 整体IR: {overall_ir:.4f}")
                else:
                    self.logger.warning(f"⚠️ {factor_name} 整体IR: 无法计算")

            else:
                # 单一IR值
                ir_scalar = self._safe_extract_scalar_value(ir_data, "ir")
                if not pd.isna(ir_scalar):
                    self.logger.info(f"🎯 {factor_name} IR: {ir_scalar:.4f}")
                else:
                    self.logger.warning(f"⚠️ {factor_name} IR: 无法计算")

        except Exception as e:
            self.logger.error(f"IR数据分析失败: {e}")

    def _analyze_and_log_quantile_returns(self, factor_name: str, qr_data):
        """详细分析和记录分位数收益数据"""
        try:
            self.logger.info(f"📋 {factor_name} 分位数收益分析:")
            self.logger.info(f"  数据形状: {qr_data.shape}")

            if hasattr(qr_data.columns, "levels"):
                # MultiIndex columns
                periods = qr_data.columns.get_level_values(0).unique()
                for period in periods:
                    period_data = qr_data[period]
                    if not period_data.empty:
                        mean_returns = period_data.mean()
                        self.logger.info(
                            f"  {period} 平均收益: {mean_returns.to_dict()}"
                        )

                        # 检查单调性
                        if len(mean_returns) > 1:
                            is_monotonic = (
                                mean_returns.is_monotonic_increasing
                                or mean_returns.is_monotonic_decreasing
                            )
                            if is_monotonic:
                                self.logger.info(f"  ✅ {period} 收益具有单调性")
                            else:
                                self.logger.warning(f"  ⚠️ {period} 收益缺乏单调性")

        except Exception as e:
            self.logger.error(f"分位数收益分析失败: {e}")

    def _composite_cache_path(
        self, synthesis_name: str, base_dir: str | None = None
    ) -> Path:
        """Path of the cached composite factor parquet (synthesis-reuse replay)."""
        output_dir = base_dir or self.config.get("output_settings", {}).get(
            "weights_output_dir", "./results"
        )
        plan = getattr(self, "_active_rebalance_plan", None)
        suffix = f"_{plan.cache_namespace}" if plan is not None else ""
        return Path(output_dir) / f"composite_cache_{synthesis_name}{suffix}.parquet"

    def _save_composite_cache(self, synthesis_name: str, composite: pd.Series) -> None:
        """Persist the synthesized composite factor so overlay replays can skip the Lasso fit."""
        try:
            path = self._composite_cache_path(synthesis_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = composite.rename("composite_value").to_frame()
            frame.to_parquet(path)
            self.logger.info(f"[REUSE] 已缓存合成因子: {path} (rows={len(frame)})")
        except Exception as e:
            self.logger.warning(f"[REUSE] 合成因子缓存失败: {e}")

    def _maybe_reuse_synthesis(
        self, synthesis_name: str, synthesis_config: dict, method: str
    ) -> bool:
        """If synthesis_reuse is enabled and prior artifacts exist, skip the (expensive)
        rolling Lasso fit and replay the backtest from the cached bundle + composite.

        Returns True when the reuse path handled the synthesis (caller should return early).
        """
        reuse_cfg = self.config.get("synthesis_reuse", {})
        if not isinstance(reuse_cfg, dict) or not reuse_cfg.get("enabled", False):
            return False
        if method != "lasso":
            self.logger.warning(
                f"[REUSE] synthesis_reuse 仅支持 lasso，当前 method={method}，回退到完整合成"
            )
            return False
        output_dir = self.config.get("output_settings", {}).get(
            "weights_output_dir", "./results"
        )
        source_dir = Path(reuse_cfg.get("source_dir") or output_dir)
        bundle_path = source_dir / f"lasso_model_bundle_{synthesis_name}.json"
        cache_path = self._composite_cache_path(
            synthesis_name, base_dir=str(source_dir)
        )
        if not bundle_path.exists() or not cache_path.exists():
            self.logger.warning(
                f"[REUSE] 缺少可复用产物 (bundle={bundle_path.exists()}, cache={cache_path.exists()})，"
                f"回退到完整合成 (source_dir={source_dir})"
            )
            return False
        try:
            # The backtest path loads the bundle from this run's weights_output_dir, so make
            # sure it is present there (no-op when source_dir == weights_output_dir).
            dest_dir = Path(output_dir)
            model_artifact_files, bundle_models = _collect_lasso_model_artifacts(
                synthesis_name,
                dest_dir=dest_dir,
                source_dir=source_dir,
            )
            dest_bundle = dest_dir / f"lasso_model_bundle_{synthesis_name}.json"

            frame = pd.read_parquet(cache_path)
            composite = frame.iloc[:, 0]
            composite.name = None
            try:
                pool_start = self.config["analysis_period"]["start_date"]
                pool_end = self.config["analysis_period"]["end_date"]
                dynamic_pools = self._compute_dynamic_pools_for_topk(
                    pool_start, pool_end
                )
                if dynamic_pools:
                    pool_index = pd.MultiIndex.from_tuples(
                        [
                            (pd.to_datetime(date), stock)
                            for date, stocks in dynamic_pools.items()
                            for stock in (stocks or [])
                        ],
                        names=["date", "stock_code"],
                    )
                    expanded_index = composite.index.union(pool_index)
                    added = len(expanded_index) - len(composite.index)
                    if added > 0:
                        composite = composite.reindex(expanded_index)
                        self.logger.info(
                            f"[REUSE] 扩展复用cache universe: +{added} 个动态池索引点，"
                            f"stocks={len(expanded_index.get_level_values('stock_code').unique())}"
                        )
            except Exception as e:
                self.logger.warning(
                    f"[REUSE] 扩展动态池universe失败，继续使用原cache: {e}"
                )

            factor_group = synthesis_config.get("factor_group")
            training_factor_names = list(
                self.config.get("factor_groups", {})
                .get(factor_group, {})
                .get("factors", [])
            )
            reused_df = composite.to_frame("composite_value")
            reused_inputs = self._resolve_reuse_market_factor_inputs(
                training_factor_names=training_factor_names,
                synthesis_config=synthesis_config,
                bundle_models=bundle_models,
                composite=composite,
                cache_path=cache_path,
            )
            if reused_inputs:
                reused_df.attrs["market_factor_inputs"] = reused_inputs
            self._record_bundle_synthesis(
                synthesis_name=synthesis_name,
                method=method,
                synthesis_config=synthesis_config,
                training_factor_names=training_factor_names,
                factor_df=reused_df,
                model_artifact_files=model_artifact_files,
                model_infos=list(bundle_models),
            )

            composite_name = f"{self.config['output_settings']['composite_factor_prefix']}_{synthesis_name}"
            self.logger.info(
                f"[REUSE] 复用已有合成 (跳过 Lasso 训练): bundle={dest_bundle}, "
                f"cache={cache_path}, rows={len(composite)}"
            )
            self.direct_analyze_composite_factor(
                composite,
                composite_name,
                run_alphalens=False,
                synthesis_name=synthesis_name,
                reuse_evidence={
                    "reuse_bundle_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
                    "reuse_cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
                },
            )
            return True
        except (FileNotFoundError, FileExistsError, ValueError):
            raise
        except Exception as e:
            self.logger.error(f"[REUSE] 复用合成失败，回退到完整合成: {e}")
            import traceback

            traceback.print_exc()
            return False

    def rolling_window_synthesis(self, synthesis_name: str, synthesis_config: dict):
        """
        滚动窗口因子合成

        Args:
            synthesis_name: 合成方法名称
            synthesis_config: 合成配置
        """
        prev_active = getattr(self, "_active_synthesis_name", None)
        prev_label_schedule = getattr(self, "_label_rebalance_observation", None)
        prev_rebalance_plan = getattr(self, "_active_rebalance_plan", None)
        prev_rebalance_pools = getattr(self, "_active_rebalance_pools", None)
        prev_panel_cache = getattr(self, "_run_factor_panel_cache", None)
        self._active_rebalance_plan = None
        self._active_rebalance_pools = None
        self._active_synthesis_name = synthesis_name
        self._label_rebalance_observation = None
        top = self.config.get("performance_evaluation", {}).get("top_k_strategy", {})
        owns_panel_cache = prev_panel_cache is None or top.get("rebalance_plan") == "unified"
        if owns_panel_cache:
            self._run_factor_panel_cache = PreloadedFactorPanelCache()
        try:
            return self._rolling_window_synthesis_impl(
                synthesis_name, synthesis_config
            )
        finally:
            self._active_synthesis_name = prev_active
            self._label_rebalance_observation = prev_label_schedule
            self._active_rebalance_plan = prev_rebalance_plan
            self._active_rebalance_pools = prev_rebalance_pools
            if owns_panel_cache:
                if getattr(self, "_run_factor_panel_cache", None) is not None:
                    self._run_factor_panel_cache.clear()
                self._run_factor_panel_cache = prev_panel_cache

    def _rolling_window_synthesis_impl(
        self, synthesis_name: str, synthesis_config: dict
    ):
        return _rolling_runner.run_rolling_window_synthesis(
            self, synthesis_name, synthesis_config
        )

    def _expected_backtest_trials(self, synthesis_name: str, synthesis_config: Mapping[str, Any]) -> List[Dict[str, Any]]:
        return _backtest_bridge.expected_backtest_trials_for_synthesizer(self, synthesis_name, synthesis_config)

    def _validate_synthesis_backtest_outcomes(self, *args, **kwargs) -> None:
        _backtest_bridge.validate_synthesis_backtest_outcomes(self, *args, **kwargs)

    def _with_run_panel_cache(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            self._run_factor_panel_cache = PreloadedFactorPanelCache(max_entries=1)
            try:
                return fn(self, *args, **kwargs)
            finally:
                self._clear_run_factor_panel_cache()
        return wrapper

    @_with_run_panel_cache
    def run_synthesis(self, *, execution=None, metrics=None):
        """运行所有配置的因子合成"""
        self.logger.info("开始因子合成任务")

        from utils.contracts.execution_result import expected_synthesis_items

        synthesis_methods = self.config["synthesis_methods"]
        expected_items = expected_synthesis_items(self.config)
        execution = execution if execution is not None else {}
        execution.update(expected=len(expected_items), completed=0, failed=0, errors=[])
        self._execution_metrics = metrics if metrics is not None else {}
        if not hasattr(self, "_execution_artifacts"):
            self._execution_artifacts = None
        if getattr(self, "_market_db_identity", None):
            self._execution_metrics["market_db"] = self._market_db_identity
        self._vectorbt_result_summaries = []
        self._bundle_syntheses = {}
        self._bundle_backtests = []
        self._last_bundle_synthesis = None
        self._last_bundle_backtest = None
        self._p2_benchmark_done = False
        self._model_evidence = {}
        self._execution_metrics.update(
            ic_summaries=[], synthesis_diagnostics=[], benchmark_reports=[],
            backtest_runs=self._vectorbt_result_summaries, model_evidence=self._model_evidence,
        )
        if not synthesis_methods:
            raise RuntimeError("no synthesis methods configured")
        failures = []

        for synthesis_name, synthesis_config in synthesis_methods.items():
            expected_count = sum(name == synthesis_name for name, _ in expected_items)
            summary_count = len(self._execution_metrics["ic_summaries"])
            diagnostic_count = len(self._execution_metrics["synthesis_diagnostics"])
            try:
                self.logger.info(f"执行合成方法: {synthesis_name}")
                summary_start = len(getattr(self, "_vectorbt_result_summaries", []))
                self.rolling_window_synthesis(synthesis_name, synthesis_config)
                new_summaries = getattr(self, "_vectorbt_result_summaries", [])[summary_start:]
                self._validate_synthesis_backtest_outcomes(
                    synthesis_name,
                    synthesis_config,
                    new_summaries,
                    bundle_backtests=getattr(self, "_bundle_backtests", None),
                )
                if synthesis_config.get("method") == "pca":
                    resolved_items = expected_synthesis_items(
                        self.config, metrics=self._execution_metrics
                    )
                    resolved_count = sum(
                        name == synthesis_name for name, _ in resolved_items
                    )
                    if resolved_count != expected_count:
                        execution["expected"] += resolved_count - expected_count
                        expected_count = resolved_count
                    produced = len(self._execution_metrics["ic_summaries"]) - summary_count
                    produced += sum(
                        row.get("evaluation_mode") == "composite_only"
                        for row in self._execution_metrics["synthesis_diagnostics"][diagnostic_count:]
                    )
                    if produced != expected_count:
                        raise RuntimeError(f"PCA output count mismatch: {produced} != {expected_count}")
                execution["completed"] += expected_count

            except Exception as e:
                self.logger.error(f"合成方法 {synthesis_name} 执行失败: {e}")
                failures.append(e)
                execution["failed"] += expected_count
                execution["errors"].append({"item": synthesis_name, "error": str(e)})
                if isinstance(e, LabelIsolationError) or synthesis_config.get("method") == "size_conditional_elasticnet":
                    raise
                continue

        if failures:
            raise failures[0]

        self._run_local_reranker_profile()
        if getattr(self, "_vectorbt_result_summaries", None):
            self.logger.info(
                "VECTORBT_RESULT_SUMMARIES: %s",
                json.dumps(
                    self._vectorbt_result_summaries, ensure_ascii=False, default=str
                ),
            )
            self.logger.info("所有因子合成任务完成")
        self._emit_strategy_bundle(execution=execution, metrics=self._execution_metrics)

    def _clear_run_factor_panel_cache(self) -> None:
        cache = getattr(self, "_run_factor_panel_cache", None)
        if cache is not None:
            with suppress(Exception):
                cache.clear()
            self._run_factor_panel_cache = None

    _extract_portfolio_returns = staticmethod(_backtest_bridge.extract_portfolio_returns)
    _compute_execution_bars_fingerprint = staticmethod(_bundle_emitter.compute_execution_bars_fingerprint)

    def _resolve_reuse_market_factor_inputs(
        self,
        *,
        training_factor_names: Sequence[str],
        synthesis_config: Mapping[str, Any],
        bundle_models: Sequence[Mapping[str, Any]],
        composite: pd.Series,
        cache_path: Path,
    ) -> Dict[str, Any]:
        from factor_synthesis.factor_reader import market_factor_inputs, plan_market_factor_values
        from utils.market_factor import MarketFactorValueStore

        factor_names: List[str] = list(training_factor_names)
        for name in (synthesis_config.get("blend_weights") or {}):
            if name not in factor_names:
                factor_names.append(str(name))
        for m in bundle_models:
            if not isinstance(m, Mapping):
                continue
            for name in m.get("feature_names") or ():
                if name not in factor_names:
                    factor_names.append(str(name))
            for name in (m.get("blend_weights") or {}):
                if name not in factor_names:
                    factor_names.append(str(name))

        slot = self._get_slot() if self._use_slot_feeds() else None
        slot_id = slot.slot_id if slot is not None else getattr(self, "_slot_id", "jq_ashare_local")
        freq = getattr(self, "frequency", "1d")
        store = None
        store_root = getattr(self, "factor_values_store", None)
        if store_root:
            store = MarketFactorValueStore(store_root)
        elif getattr(self, "factor_duckdb_path", None):
            candidate = MarketFactorValueStore.beside_results_database(self.factor_duckdb_path)
            if candidate.identities_path.is_file():
                store = candidate
        if store is not None and factor_names:
            period = self.config.get("analysis_period", {})
            start_date = str(period.get("start_date") or "")
            end_date = str(period.get("end_date") or "")
            if start_date and end_date:
                selected, plan = plan_market_factor_values(
                    store,
                    factor_names,
                    getattr(self, "factor_identities", None) or {},
                    start_date,
                    end_date,
                    None,
                    slot_id=slot_id,
                    frequency=freq,
                    slot=self._get_slot() if getattr(self, "_market_db", None) is not None else None,
                )
                if plan is not None:
                    return market_factor_inputs(selected, plan, slot_id, freq)
        return {
            "identities": {},
            "shard_paths": [str(cache_path.resolve())] if cache_path.is_file() else [],
            "factors": [],
        }

    def _write_size_conditional_model_bundle(self, **kwargs) -> Optional[Path]:
        return _bundle_emitter.write_size_conditional_model_bundle(**kwargs)

    def _resolve_effective_execution_profile(self, *, runner: Any, slot: Any) -> Dict[str, Any]:
        return _bundle_emitter.resolve_effective_execution_profile(runner=runner, slot=slot)

    def _resolve_universe_filter_snapshot(self, top_k_cfg: Mapping[str, Any], *, runner: Any = None, slot: Any = None) -> Dict[str, Any]:
        return _bundle_emitter.resolve_universe_filter_snapshot(self, top_k_cfg, runner=runner, slot=slot)

    def _record_bundle_synthesis(self, **kwargs) -> None:
        _bundle_emitter.record_bundle_synthesis(self, default_random_seed=self._runtime_dep("GLOBAL_RANDOM_SEED", GLOBAL_RANDOM_SEED), **kwargs)

    _collect_effective_factor_names = staticmethod(_bundle_emitter.collect_effective_factor_names)

    def _emit_strategy_bundle(
        self, *, execution: Mapping[str, Any], metrics: Dict[str, Any]
    ) -> None:
        strip_keys = ("target_positions_path", "target_positions_error")
        bundle_metrics = dict(metrics)
        if isinstance(runs := metrics.get("backtest_runs"), list):
            bundle_metrics["backtest_runs"] = [
                {k: v for k, v in row.items() if k not in strip_keys}
                if isinstance(row, Mapping)
                else row
                for row in runs
            ]
        _bundle_emitter.emit_strategy_bundle(
            self, execution=execution, metrics=bundle_metrics
        )
        for key in ("strategy_bundle", "strategy_bundles"):
            if key in bundle_metrics:
                metrics[key] = bundle_metrics[key]

    def _run_local_reranker_profile(self) -> None:
        top_k = self.config.get("performance_evaluation", {}).get(
            "top_k_strategy", {}
        )
        profile = str(top_k.get("local_reranker_profile") or "").strip().lower()
        if not profile:
            return
        if profile != "en_top30_binary_lambdarank_v1":
            raise ValueError(f"unsupported local_reranker_profile: {profile}")

        methods = self.config.get("synthesis_methods", {})
        if len(methods) != 1:
            raise ValueError(f"{profile} requires exactly one synthesis method")
        method_name, method = next(iter(methods.items()))
        if (
            method.get("method") != "lasso"
            or method.get("model_type") != "elasticnet"
            or int(top_k.get("top_k") or 0) != 10
        ):
            raise ValueError(
                f"{profile} requires one ElasticNet synthesis method and top_k=10"
            )

        execution_dir = Path(
            self.config.get("output_settings", {}).get("diagnostics_output_dir", "")
        ).expanduser()
        run_dir = execution_dir.parent
        script = Path(
            top_k.get("local_reranker_script")
            or os.environ.get("ALPHAKILN_LOCAL_RERANKER_SCRIPT")
            or (self._repo_root() / ".local_extensions" / "diagnose_en_lambdarank_rerank.py")
        ).expanduser()
        output_dir = execution_dir / "local_reranker" / profile
        command = [
            sys.executable,
            str(script),
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(output_dir),
            "--candidate-k",
            "30",
            "--top-k",
            "10",
            "--min-train-groups",
            "52",
            "--lookback-groups",
            "104",
            "--lambdarank-weight",
            "0.1",
            "--label-type",
            "binary",
            "--rank-feature-universe",
            "full",
            "--ranker-type",
            "lambdarank",
        ]
        completed = self._runtime_dep("subprocess", subprocess).run(
            command,
            cwd=self._repo_root(),
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                f"{profile} failed: {(completed.stderr or completed.stdout)[-2000:]}"
            )

        result = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        harness_summary = result["harness_summary"]
        harness_summary.update(
            factor_name=f"{method_name}__{profile}",
            trial_id=f"{method_name}__{profile}",
            selection_mode="top_k",
            top_k=10,
            top_pct=None,
            local_reranker_profile=profile,
        )
        self._vectorbt_result_summaries.append(harness_summary)
        if hasattr(self, "_execution_metrics"):
            self._execution_metrics["synthesis_diagnostics"].append({
                "method": profile, "artifact_path": str(output_dir / "summary.json"),
                "prediction_start": result["design"]["prediction_start"],
            })
        self.logger.info(
            "ALGORITHM_SYNTHESIS_DIAGNOSTICS: %s",
            json.dumps(
                {
                    "method": profile,
                    "artifact_path": str(output_dir / "summary.json"),
                    "prediction_start": result["design"]["prediction_start"],
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        )

    def __del__(self):
        """清理资源"""
        cache = getattr(self, "_run_factor_panel_cache", None)
        if cache is not None:
            with suppress(Exception):
                cache.clear()
            self._run_factor_panel_cache = None
        for attr_name in ("factor_conn", "price_conn", "label_price_conn", "local_conn"):
            with suppress(Exception):
                self._close_conn_attr(attr_name)


