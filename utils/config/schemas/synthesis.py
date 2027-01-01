"""Pydantic v2 schemas and loader helper for ``config/synthesis/`` YAML configs."""
from __future__ import annotations

import json
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_serializer, model_validator

from utils.causal_gate_window import GateWindowYears
from utils.config.loader import resolve_yaml_dict
from utils.config.registry import ConfigBaseModel, SchemaRule

SynthesisMethodName = Literal["lasso", "lightgbm", "pca", "weighted_sum", "size_conditional_elasticnet"]
LinearModelType = Literal["lasso", "elasticnet", "ridge", "quantile_elasticnet"]
PreprocessMode = Literal["zscore", "rank_zscore", "raw_zscore", "winsorize_zscore", "binning", "none"]
FilterOperator = Literal["==", "!=", "<", "<=", ">", ">=", "between", "in", "not_in", "starts_with", "not_starts_with"]


class _StrictSynthesisModel(ConfigBaseModel):
    """Domain base enforcing strict types identically across Lint and runtime validation."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _DbRef(_StrictSynthesisModel):
    duckdb_path: str | None = None
    factor_values_table: str | None = None
    results_table: str | None = None
    price_table: str | None = None
    factor_data_table: str | None = None

class SynthesisDatabaseConfig(_StrictSynthesisModel):
    db_backend: Literal["duckdb"] = "duckdb"
    factor_db: _DbRef = Field(default_factory=_DbRef)
    price_db: _DbRef = Field(default_factory=_DbRef)
    local_db: _DbRef = Field(default_factory=_DbRef)
    price_table: str | None = None

class AnalysisPeriodConfig(_StrictSynthesisModel):
    start_date: str
    end_date: str
    description: str | None = None

class RollingWindowConfig(_StrictSynthesisModel):
    train_window_days: int = Field(gt=0)
    predict_window_days: int = Field(gt=0)
    step_size_days: int = Field(gt=0)
    min_train_samples: int = Field(gt=0)

def _check_json_filter_value(value: Any) -> Any:
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is list:
        return [_check_json_filter_value(item) for item in value]
    raise ValueError(f"filter value must be finite JSON scalar or list, got {type(value).__name__}")


class PoolFilterRule(_StrictSynthesisModel):
    field: str
    operator: FilterOperator
    value: Any
    description: str | None = None
    _validate_value = field_validator("value")(classmethod(lambda cls, v: _check_json_filter_value(v)))

class StockPoolConfig(_StrictSynthesisModel):
    use_dynamic_pools: bool = True
    description: str | None = None
    fundamental_table: str = "factor_data"
    rebalance_period_months: int = Field(default=1, gt=0)
    rebalance_schedule: str = "weekly"
    include_basic_filters: bool = False
    filters: list[PoolFilterRule] = Field(default_factory=list)
    max_stocks: int | None = Field(default=None, gt=0)

class CalendarFiltersConfig(_StrictSynthesisModel):
    skip_months: list[int] = Field(default_factory=list)
    apply_to_training: bool = True
    apply_to_evaluation: bool = True
    apply_to_backtest: bool | None = None


class DataQualityConfig(_StrictSynthesisModel):
    max_factor_missing_rate: float = Field(ge=0, le=1)
    log_removed_factors: bool = True
class DistributionPrefilterConfig(_StrictSynthesisModel):
    enabled: bool = False
    skew_normal_threshold: float = Field(gt=0)
    kurtosis_normal_threshold: float = Field(gt=0)
    skew_event_threshold: float = Field(gt=0)
    kurtosis_event_threshold: float = Field(gt=0)
    binning_n_bins: int = Field(gt=1)
    winsorize_percentile: float = Field(ge=0, lt=0.5)
    min_samples_per_date: int = Field(gt=0)
class MulticollinearityDiagnosticsConfig(_StrictSynthesisModel):
    enabled: bool = False
    jaccard_threshold: float = Field(ge=0, le=1)
    vif_threshold: float = Field(gt=0)
    condition_number_threshold: float = Field(gt=0)
    weight_cv_threshold: float = Field(gt=0)
    save_detailed_report: bool = True
    max_samples_for_vif: int = Field(gt=0)
class _SampleWeightConfig(_StrictSynthesisModel):
    top_pct: float = Field(ge=0, le=1)
    bottom_pct: float = Field(ge=0, le=1)
    top_weight: float = Field(gt=0)
    mid_weight: float = Field(gt=0)
    bottom_weight: float = Field(gt=0)
    cross_sectional: bool = True
    combine_with_time_decay: bool = True

    @model_validator(mode="after")
    def _validate_quantile_bounds(self) -> _SampleWeightConfig:
        if self.top_pct + self.bottom_pct > 1.0:
            raise ValueError(
                f"top_pct + bottom_pct must be <= 1.0, got {self.top_pct} + {self.bottom_pct}"
            )
        return self
class _DynamicBlendConfig(_StrictSynthesisModel):
    enabled: bool = False
    base_ratio: float = Field(default=0.5, ge=0, le=1)
    max_delta: float = Field(default=0.3, ge=0, le=1)
    bias: float = 0.0
    lookback_window: int = Field(default=60, gt=0)
    use_icir: bool = False
    correlation_aware: bool = False
    smoothing_scale: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    shrinkage: float = Field(default=0.5, ge=0, le=1)
    topk_ic_pct: float = Field(default=0.0, ge=0, lt=1)
    min_samples: int = Field(default=20, gt=0)
class _CrossGroupCorrelationFilterConfig(_StrictSynthesisModel):
    enabled: bool = False
    max_correlation: float = Field(ge=0, le=1)
class _BarraPreselectionConfig(_StrictSynthesisModel):
    enabled: bool = False
    config_path: str
    group_overrides: dict[str, bool] = Field(default_factory=dict)
    cross_group_correlation_filter: _CrossGroupCorrelationFilterConfig | None = None
class _HierarchicalClusteringConfig(_StrictSynthesisModel):
    enabled: bool = False
    n_clusters: int = Field(gt=0)
    linkage_method: str
    correlation_method: str
    distance_threshold: float = Field(gt=0)
    selection_metric: str
    min_metric_threshold: float = Field(ge=0)
    fallback_top_n: int = Field(gt=0)
class _NeutralizationConfig(_StrictSynthesisModel):
    enabled: bool = False
    skip_factors: list[str] = Field(default_factory=list)
class _AlignmentStagesConfig(_StrictSynthesisModel):
    stage2_enabled: bool = False
    stage3_enabled: bool = False
    stage4_enabled: bool = False

class FactorGroupConfig(_StrictSynthesisModel):
    description: str | None = None
    factors: list[str] = Field(min_length=1)

PreSelectionStrategyName = Literal[
    "ic_ir",
    "dcor",
    "dcor_cv",
    "mi",
    "volatility_bucket_consensus",
]
PreSelectionCVMetric = Literal[
    "mean_ic",
    "ir",
    "composite_ic",
    "mean_dcor",
    "composite_dcor",
]
PreSelectionVolatilityProxy = Literal[
    "label_dispersion",
    "absolute_label",
    "squared_label",
]

PRESELECTION_COMMON_KEYS: frozenset[str] = frozenset({
    "enabled",
    "strategy",
    "fallback_top_n",
    "metrics",
})

PRESELECTION_METRICS: dict[str, set[str]] = {
    "ic_ir": {"min_abs_ic", "min_abs_ir", "min_abs_t_stat", "max_correlation"},
    "dcor": {"min_abs_dcor", "max_correlation"},
    "dcor_cv": {"max_correlation"},
    "mi": {"min_mi", "max_correlation"},
    "volatility_bucket_consensus": {"min_abs_ic", "min_regimes", "consensus_sign", "max_correlation"},
}

PRESELECTION_STRATEGY_EXTRA_KEYS: dict[str, frozenset[str]] = {
    "ic_ir": frozenset(),
    "dcor": frozenset({"parallel"}),
    "dcor_cv": frozenset({
        "parallel",
        "threshold_search_space",
        "cv_folds",
        "cv_metric",
        "cv_val_ratio",
        "cv_initial_train_ratio",
        "cv_holdout_ratio",
        "min_abs_metric",
    }),
    "mi": frozenset(),
    "volatility_bucket_consensus": frozenset({
        "volatility_proxy",
        "regime_quantiles",
        "min_bucket_samples",
        "min_bucket_dates",
    }),
}

_PRESELECTION_ALL_EXTRA_KEYS: frozenset[str] = frozenset().union(
    *PRESELECTION_STRATEGY_EXTRA_KEYS.values()
)


def validate_preselection_metrics(strategy: str, metrics: dict[str, Any]) -> None:
    """Validate merged preset metrics and direct strategy inputs against the same keys."""
    if not isinstance(strategy, str) or strategy not in PRESELECTION_METRICS:
        raise ValueError(
            f"Unknown pre_selection strategy: {strategy!r}; "
            f"expected one of {sorted(PRESELECTION_METRICS)}"
        )
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a mapping")
    allowed = PRESELECTION_METRICS[strategy]
    unknown = metrics.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {strategy} metrics: {sorted(unknown)}")
    for key, value in metrics.items():
        if key == "consensus_sign":
            if not isinstance(value, str):
                raise ValueError("metrics.consensus_sign must be a string")
        elif key == "max_correlation" and strategy == "volatility_bucket_consensus" and value is None:
            # This strategy explicitly supports disabling the cap with null.
            continue
        elif isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"metrics.{key} must be a finite number")


class _PreSelectionParallelConfig(_StrictSynthesisModel):
    enabled: bool = True
    n_jobs: int = -1

    @field_validator("n_jobs")
    @classmethod
    def _validate_n_jobs(cls, value: int) -> int:
        if value == 0:
            raise ValueError("parallel.n_jobs must be a nonzero integer")
        return value


class _PreSelectionConfig(_StrictSynthesisModel):
    enabled: bool = False
    strategy: PreSelectionStrategyName = "ic_ir"
    fallback_top_n: int = Field(default=3, ge=0)
    metrics: dict[str, float | str | None] = Field(default_factory=dict)
    # Strategy-specific top-level fields gated per strategy via PRESELECTION_STRATEGY_EXTRA_KEYS.
    parallel: bool | _PreSelectionParallelConfig | None = None
    threshold_search_space: list[float] | None = Field(default=None, min_length=1)
    cv_folds: int | None = Field(default=None, gt=0)
    cv_metric: PreSelectionCVMetric | None = None
    cv_val_ratio: float | None = Field(default=None, gt=0, lt=1, allow_inf_nan=False)
    cv_initial_train_ratio: float | None = Field(default=None, gt=0, lt=1, allow_inf_nan=False)
    cv_holdout_ratio: float | None = Field(default=None, ge=0, lt=1, allow_inf_nan=False)
    min_abs_metric: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    volatility_proxy: PreSelectionVolatilityProxy | None = None
    regime_quantiles: list[float] | None = Field(default=None, min_length=1)
    min_bucket_samples: int | None = Field(default=None, gt=0)
    min_bucket_dates: int | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _reject_top_level_max_correlation(cls, data: Any) -> Any:
        if isinstance(data, dict) and "max_correlation" in data:
            raise ValueError("Place max_correlation under metrics")
        return data

    @field_validator("threshold_search_space")
    @classmethod
    def _validate_threshold_search_space(cls, value: list[float] | None) -> list[float] | None:
        if value is not None:
            for item in value:
                if not math.isfinite(item) or item < 0:
                    raise ValueError("threshold_search_space entries must be finite and >= 0")
        return value

    @field_validator("regime_quantiles")
    @classmethod
    def _validate_regime_quantiles(cls, value: list[float] | None) -> list[float] | None:
        if value is not None:
            for item in value:
                if not math.isfinite(item) or not (0.0 < item < 1.0):
                    raise ValueError("regime_quantiles entries must be finite and strictly in (0, 1)")
        return value

    @model_validator(mode="after")
    def _validate_metrics(self) -> _PreSelectionConfig:
        validate_preselection_metrics(self.strategy, self.metrics)
        allowed_extra = PRESELECTION_STRATEGY_EXTRA_KEYS[self.strategy]
        provided_extra = self.model_fields_set - PRESELECTION_COMMON_KEYS
        disallowed = provided_extra - allowed_extra
        if disallowed:
            raise ValueError(f"Unknown {self.strategy} configuration keys: {sorted(disallowed)}")
        null_extras = sorted(key for key in provided_extra if getattr(self, key) is None)
        if null_extras:
            raise ValueError(f"{self.strategy} configuration keys must not be null: {null_extras}")
        return self

    @model_serializer(mode="wrap")
    def _serialize_strategy_fields(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        for key in _PRESELECTION_ALL_EXTRA_KEYS:
            if key not in self.model_fields_set:
                data.pop(key, None)
        return data


_CV_METRICS = ("ic", "r2", "top_k", "topk_return", "sharpe", "topk_sharpe",
               "deflated_sharpe", "net_topk_dsr", "mse", "gt_score")


def resolve_cv_options(config: dict[str, Any]) -> tuple[int, str]:
    """Resolve selection width independently of the execution strategy's top_k."""
    method = config.get("method") or str(config.get("model_type", "")).lower()
    if method == "lightgbm" and "param_search_metric" in config:
        raise ValueError("Use lgb_param_search_metric instead of param_search_metric for LightGBM")
    if method in ("lasso", "ridge", "elasticnet", "quantile_elasticnet", "size_conditional_elasticnet"):
        for key in ("lgb_param_search_top_k", "lgb_param_search_metric"):
            if key in config:
                raise ValueError(f"{key} is not supported by linear models")
    mode = config.get("cv_weight_mode", "fixed_k")
    if not isinstance(mode, str) or mode not in ("fixed_k", "score_weighted"):
        raise ValueError("cv_weight_mode must be fixed_k or score_weighted")
    width = None
    for key in ("top_k_size", "lgb_param_search_top_k"):
        if key not in config:
            continue
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        if width is not None and width != value:
            raise ValueError("top_k_size and lgb_param_search_top_k must agree")
        width = int(value)
    return (10 if width is None else width), mode


def validate_synthesis_options(config: dict[str, Any]) -> None:
    """Check shared training options without applying strict YAML to runtime-only keys."""
    resolve_cv_options(config)
    if "lasso_backend" in config:
        raise ValueError("Remove unsupported lasso_backend")
    for key, choices in (
        ("lgb_search_strategy", ("adaptive_grid",)),
        ("monotone_constraints_method", ("config",)),
        ("param_search_metric", (*_CV_METRICS, "pinball_score")),
        ("lgb_param_search_metric", (*_CV_METRICS, "rmse")),
        ("sample_weight_method", (None, "none", "return_magnitude", "quantile", "softmax", "asymmetric_linear")),
        ("label_type", ("raw", "rank_pct", "binning", "topk_vs_rest")),
    ):
        if key in config and config[key] not in choices:
            raise ValueError(f"Unsupported value for {key}")
    top_m = config.get("rerank_top_m", 10)
    if isinstance(top_m, bool) or not isinstance(top_m, Integral) or top_m < 1:
        raise ValueError("param_search_metric rerank_top_m must be a positive integer")
    if "alpha_grid" in config:
        raise ValueError("Unsupported alpha_grid, use lasso_alpha_range instead")
    truncate = config.get("eval_truncate_bottom_pct", 0)
    if isinstance(truncate, bool) or not isinstance(truncate, Real) or not 0 <= truncate < 1:
        raise ValueError("param_search_metric requires 0 <= eval_truncate_bottom_pct < 1")
    if config.get("method") != "lightgbm":
        model = str(config.get("model_type", "lasso")).lower()
        default = "pinball_score" if model == "quantile_elasticnet" else "mse"
        metric = config.get("param_search_metric", default)
        if metric == "pinball_score" and model != "quantile_elasticnet":
            raise ValueError("param_search_metric=pinball_score requires quantile_elasticnet")
        if config.get("quantile_tau", 0.8) is None:
            raise ValueError("quantile_tau cannot be null")
        native_metric = metric == default or (model == "ridge" and metric == "r2")
        if not config.get("lasso_use_cv", True) and (not native_metric or truncate):
            raise ValueError("lasso_use_cv=False requires a native param_search_metric without truncation")
        stability = config.get("support_stability", {})
        if stability.get("enabled"):
            if not config.get("lasso_use_cv", True) and stability.get("nested_complementary_pairs"):
                raise ValueError("nested_complementary_pairs requires lasso_use_cv=True")
            if truncate or "param_search_metric" in config or "rerank_top_m" in config:
                raise ValueError("support_stability owns selection and conflicts with param_search_metric or reranking")
        if metric == "gt_score" and not truncate:
            raise ValueError("param_search_metric=gt_score requires eval_truncate_bottom_pct > 0")
        # Custom objectives truncate directly across the full grid, without a shortlist.
        if truncate and metric in ("gt_score", "mse", "r2", "pinball_score") and model not in (
            "lasso", "elasticnet",
        ):
            raise ValueError("Truncated param_search_metric reranking requires lasso or elasticnet")
    key = "lasso_n_jobs" if "lasso_n_jobs" in config else "cv_n_jobs"
    jobs = config.get(key, 1)
    if isinstance(jobs, bool) or not isinstance(jobs, Integral) or jobs == 0:
        raise ValueError(f"{key} must be a nonzero integer")


class SynthesisMethodConfig(_StrictSynthesisModel):
    method: SynthesisMethodName
    description: str | None = None
    factor_group: str
    model_type: LinearModelType | None = None
    lasso_use_cv: bool = True
    alpha: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    quantile_tau: float = Field(default=0.8, gt=0, lt=1)
    lasso_n_jobs: int = 1
    random_state: int | None = None
    lasso_cv_folds: int | None = Field(default=None, gt=1)
    pre_selection: _PreSelectionConfig | None = None
    lasso_alpha_range: list[float] | None = None
    l1_ratio_range: list[float] | None = None
    n_alphas: int | None = Field(default=None, gt=0)
    lasso_max_iter: int | None = Field(default=None, gt=0)
    param_search_metric: str | None = None
    eval_truncate_bottom_pct: float | None = Field(default=None, ge=0, lt=1)
    rerank_top_m: int | None = Field(default=None, gt=0)
    top_k_size: int | None = Field(default=None, gt=0)
    cv_weight_mode: str = "fixed_k"
    lgb_n_estimators: int | None = Field(default=None, gt=0)
    lgb_learning_rate: float | None = Field(default=None, gt=0)
    lgb_lr_grid: list[float] | None = None
    lgb_max_depth: int | None = None
    lgb_max_depth_grid: list[int] | None = None
    lgb_num_leaves: int | None = Field(default=None, gt=1)
    lgb_num_leaves_grid: list[int] | None = None
    lgb_feature_fraction: float | None = Field(default=None, gt=0, le=1)
    lgb_bagging_fraction: float | None = Field(default=None, gt=0, le=1)
    lgb_bagging_freq: int | None = Field(default=None, ge=0)
    lgb_min_child_samples: int | None = Field(default=None, gt=0)
    lgb_min_child_samples_grid: list[int] | None = None
    lgb_reg_alpha: float | None = Field(default=None, ge=0)
    lgb_reg_lambda: float | None = Field(default=None, ge=0)
    lgb_early_stopping_rounds: int | None = Field(default=None, gt=0)
    lgb_validation_fraction: float | None = Field(default=None, gt=0, lt=1)
    lgb_enable_param_search: bool | None = None
    lgb_search_n_candidates: int | None = Field(default=None, gt=0)
    lgb_search_cv_folds: int | None = Field(default=None, gt=1)
    lgb_max_overfitting_gap: float | None = Field(default=None, ge=0)
    lgb_search_strategy: str | None = None
    lgb_param_search_metric: str | None = None
    lgb_param_search_top_k: int | None = Field(default=None, gt=0)
    objective: str | None = None
    metric: str | None = None
    lgb_custom_objective: str | None = None
    ndcg_eval_at: list[int] | None = None
    label_type: str | None = None
    label_top_k: int | None = Field(default=None, gt=0)
    sample_weight_decay: float | None = Field(default=None, gt=0, le=1)
    sample_weight_half_life: int | None = Field(default=None, gt=0)
    sample_weight_method: str | None = None
    sample_weight_config: _SampleWeightConfig | None = None
    target_period: int | None = Field(default=None, gt=0)
    target_cs_rank: bool | None = None
    target_cs_standardize: bool | None = None
    target_cs_demean: bool | None = None
    standardization_method: str | None = None
    standardize: bool | None = None
    postprocess_cs_standardize: bool | None = None
    blend_with_original_ratio: float | None = Field(default=None, ge=0, le=1)
    blend_weights: dict[str, float] | None = None
    dynamic_blend: _DynamicBlendConfig | None = None
    barra_preselection: _BarraPreselectionConfig | None = None
    hierarchical_clustering: _HierarchicalClusteringConfig | None = None
    neutralization: _NeutralizationConfig | None = None
    linear_tree: bool | None = None
    monotone_constraints_method: str | None = None
    monotone_constraints: dict[str, int] | None = None
    preprocess: dict[str, PreprocessMode] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _validate_options(cls, data: Any) -> Any:
        if isinstance(data, dict):
            validate_synthesis_options(data)
        return data


class _TopKStrategyConfig(_StrictSynthesisModel):
    enabled: bool = True
    top_k: int | None = Field(default=None, gt=0)
    top_pct: list[float] | None = None
    holding_period: int = Field(default=5, gt=0)
    cost_rate: float = Field(default=0.0, ge=0)


class PerformanceEvaluationConfig(_StrictSynthesisModel):
    ic_periods: list[int] = Field(min_length=1)
    quantiles: int = Field(default=10, gt=1)
    min_periods_for_ic: int = Field(default=20, gt=0)
    use_dynamic_pool_nan_metrics: bool = True
    ffill_within_membership: bool = False
    benchmark_factors: list[str] = Field(default_factory=list)
    top_k_strategy: _TopKStrategyConfig = Field(default_factory=_TopKStrategyConfig)


class OutputSettingsConfig(_StrictSynthesisModel):
    composite_factor_prefix: str = "COMPOSITE"
    save_diagnostics: bool = True
    save_performance_metrics: bool = True
    save_alignment_data: bool | None = None
    alignment_stages: _AlignmentStagesConfig | None = None
    model_output_dir: str | None = None
    weights_output_dir: str | None = None
    create_visualization: bool = True


class LoggingConfig(_StrictSynthesisModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


class _AnalysisDatabaseConfig(_StrictSynthesisModel):
    db_backend: Literal["duckdb"] = "duckdb"
    duckdb_path: str | None = None
    parquet_dir: str | None = None
    price_table: str
    factor_table: str
    fundamental_table: str
    use_duckdb_cache: bool = True
    duckdb_cache_size_mb: int = Field(default=2000, gt=0)

class _AnalysisSettingsConfig(_StrictSynthesisModel):
    factor_dir: str
    causal_gate_window_years: GateWindowYears = None
    cache_dir: str | None = None
    code_list: list[str] = Field(default_factory=list)
    n_quantiles: int = Field(default=5, gt=1)
    max_workers: int = Field(default=1, gt=0)
    only_daily_factors: bool | None = None
    use_precomputed_returns: bool = False
    neutralization_modes: list[str] | None = None

class _DynamicPoolConfig(_StrictSynthesisModel):
    description: str | None = None
    enabled: bool = True
    filters: list[PoolFilterRule] = Field(default_factory=list)
    max_stocks: int | None = Field(default=None, gt=0)
    rebalance_period_months: int = Field(default=1, gt=0)
    rebalance_schedule: str = "weekly"

class _ResultsDatabaseConfig(_StrictSynthesisModel):
    db_backend: Literal["duckdb"] = "duckdb"
    duckdb_path: str | None = None
    parquet_dir: str | None = None
    export_parquet: bool = True
    output_table: str
    monthly_output_table: str

class SynthesisPipelineConfig(_StrictSynthesisModel):
    """Schema for ``config/synthesis/pipelines/*.yaml`` materialization configs."""
    causal_gate_window_years: GateWindowYears = None
    database: _AnalysisDatabaseConfig
    analysis_period: AnalysisPeriodConfig
    analysis_settings: _AnalysisSettingsConfig
    dynamic_pools: dict[str, _DynamicPoolConfig] = Field(min_length=1)
    results_database: _ResultsDatabaseConfig

class SynthesisBenchmarkBaseConfig(_StrictSynthesisModel):
    """Shared CSI500 benchmark base without ``synthesis_methods`` (avoids dict-merge leakage)."""
    database: SynthesisDatabaseConfig
    data_quality: DataQualityConfig | None = None
    distribution_prefilter: DistributionPrefilterConfig | None = None
    analysis_period: AnalysisPeriodConfig
    rolling_window: RollingWindowConfig
    stock_pool: StockPoolConfig
    calendar_filters: CalendarFiltersConfig = Field(default_factory=CalendarFiltersConfig)
    factor_groups: dict[str, FactorGroupConfig] = Field(min_length=1)
    multicollinearity_diagnostics: MulticollinearityDiagnosticsConfig | None = None
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class SynthesisPresetConfig(SynthesisBenchmarkBaseConfig):
    """Schema for ``config/synthesis/presets/*.yaml`` and runnable benchmarks."""

    synthesis_methods: dict[str, SynthesisMethodConfig] = Field(min_length=1)
    performance_evaluation: PerformanceEvaluationConfig
    output_settings: OutputSettingsConfig = Field(default_factory=OutputSettingsConfig)

    @model_validator(mode="after")
    def _validate_method_groups(self) -> SynthesisPresetConfig:
        missing = [f"{n}->{c.factor_group}" for n, c in self.synthesis_methods.items() if c.factor_group not in self.factor_groups]
        if missing:
            raise ValueError(f"synthesis_methods reference unknown factor_groups: {', '.join(missing)}")
        return self


SYNTHESIS_SCHEMA_RULES: tuple[SchemaRule, ...] = (
    SchemaRule(pattern="synthesis/presets/*.yaml", schema=SynthesisPresetConfig, domain="synthesis", description="Reusable factor synthesis model presets"),
    SchemaRule(pattern="synthesis/pipelines/*.yaml", schema=SynthesisPipelineConfig, domain="synthesis", description="Single-factor materialization pipelines"),
    SchemaRule(pattern="synthesis/pipelines/benchmarks/csi500_base.yaml", schema=SynthesisBenchmarkBaseConfig, domain="synthesis", description="Shared CSI500 benchmark base"),
    SchemaRule(pattern="synthesis/pipelines/benchmarks/csi500_elasticnet.yaml", schema=SynthesisPresetConfig, domain="synthesis", description="CSI500 ElasticNet (E6) benchmark synthesis config"),
    SchemaRule(pattern="synthesis/pipelines/benchmarks/csi500_lightgbm.yaml", schema=SynthesisPresetConfig, domain="synthesis", description="CSI500 LightGBM benchmark synthesis config"),
    SchemaRule(pattern="synthesis/pipelines/benchmarks/dividend_lowvol_lightgbm.yaml", schema=SynthesisPresetConfig, domain="synthesis", description="Dividend low-vol LightGBM benchmark synthesis config"),
)


def load_synthesis_config_dict(
    path: str | Path,
    *,
    config_root: str | Path | None = None,
    schema: type[ConfigBaseModel] | None = None,
) -> dict[str, Any]:
    """Load a synthesis config from ``.yaml``/``.yml`` (with ``extends``) or legacy ``.json``."""
    cfg_path = Path(path).resolve()
    if cfg_path.suffix.lower() in {".yaml", ".yml"}:
        data = resolve_yaml_dict(cfg_path, config_root=config_root)
        if schema is not None:
            schema.model_validate(data, strict=True)
        return data
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Synthesis config root must be a mapping, got {type(data).__name__}")
    methods = data.get("synthesis_methods")
    if schema is SynthesisMethodConfig:
        methods = {"default": data}
    if isinstance(methods, dict):
        for method in methods.values():
            if not isinstance(method, dict):
                continue
            validate_synthesis_options(method)
            if "cv_n_jobs" in method:
                method.setdefault("lasso_n_jobs", method["cv_n_jobs"])
    return data


def check_synthesis_links(config_root: Path) -> list[LintIssue]:
    """Verify ``barra_preselection.config_path`` links in ``config/synthesis/`` YAMLs."""
    from pathlib import PureWindowsPath
    from pydantic import ValidationError
    from utils.config import ConfigError, LintIssue
    from utils.config.schemas.factors import BarraGroupsConfig

    root = Path(config_root).resolve()
    repo_root = root.parent
    syn_dir = root / "synthesis"
    issues: list[LintIssue] = []
    if not syn_dir.is_dir():
        return issues
    for path in sorted(syn_dir.rglob("*.yaml")):
        rel = path.relative_to(root).as_posix()
        try:
            data = resolve_yaml_dict(path, config_root=root)
        except ConfigError:
            continue
        methods = data.get("synthesis_methods")
        if not isinstance(methods, dict):
            continue
        for method in methods.values():
            barra = method.get("barra_preselection") if isinstance(method, dict) else None
            ref = barra.get("config_path") if isinstance(barra, dict) else None
            if not isinstance(ref, str):
                continue
            if not ref.strip() or "\x00" in ref or Path(ref).is_absolute() or PureWindowsPath(ref).is_absolute() or ref.startswith(("/", "\\")):
                issues.append(LintIssue(rel, "BROKEN_LINK", f"invalid barra_preselection.config_path: {ref!r}"))
                continue
            target = (repo_root / ref).resolve()
            if not target.is_relative_to(repo_root) or not target.is_file():
                issues.append(LintIssue(rel, "BROKEN_LINK", f"missing or escaping barra_preselection.config_path: {ref!r}"))
                continue
            if target.suffix != ".yaml":
                issues.append(LintIssue(rel, "BROKEN_LINK", f"barra_preselection.config_path must be a .yaml file: {ref!r}"))
                continue
            try:
                BarraGroupsConfig.model_validate(resolve_yaml_dict(target, config_root=target.parent))
            except (ConfigError, ValidationError):
                issues.append(LintIssue(rel, "BROKEN_LINK", f"invalid BarraGroupsConfig target for barra_preselection.config_path: {ref!r}"))
    return issues


__all__ = [
    "SYNTHESIS_SCHEMA_RULES",
    "SynthesisBenchmarkBaseConfig",
    "SynthesisPipelineConfig",
    "SynthesisPresetConfig",
    "check_synthesis_links",
    "load_synthesis_config_dict",
]
