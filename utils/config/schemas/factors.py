"""Pydantic v2 schemas and registry rules for ``config/factors/``."""
from __future__ import annotations

import copy
from datetime import date
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import Field, StrictBool, StrictFloat, StrictInt, field_validator, model_validator

from utils.config.loader import ConfigError, _read_yaml_bytes, _resolve_extend_ref, _resolve_yaml_trace
from utils.config.registry import ConfigBaseModel, SchemaRule

_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_StrictNum = StrictInt | StrictFloat


def _reject_null(value: object) -> object:
    if value is None:
        raise ValueError("explicit null is not allowed")
    return value


def _check_calendar_date(value: str | None) -> str | None:
    if value is not None:
        if not _ISO_DATE_RE.fullmatch(value):
            raise ValueError("date must use YYYY-MM-DD format")
        date.fromisoformat(value)
    return value


def _check_yaml_calendar_date(value: object) -> str | date:
    _reject_null(value)
    if type(value) is date:
        return value
    if isinstance(value, str):
        return _check_calendar_date(value)  # type: ignore[return-value]
    raise ValueError("date must use YYYY-MM-DD format")


class _ParallelCfg(ConfigBaseModel):
    enabled: StrictBool; n_jobs: StrictInt; backend: str


class _BarraStrategyCfg(ConfigBaseModel):
    method: str | None = None; base_metric: str | None = None
    n_bootstrap: StrictInt | None = Field(default=None, gt=0)
    subsample_ratio: float | None = Field(default=None, gt=0, le=1)
    selection_threshold: float | None = Field(default=None, ge=0, le=1)
    selection_mode: str | None = None
    per_sample_top_pct: float | None = Field(default=None, gt=0, le=1)
    per_sample_top_k: StrictInt | None = Field(default=None, gt=0)
    per_sample_metric_threshold: float | None = Field(default=None, ge=0)
    min_abs_metric: float | None = Field(default=None, ge=0)
    max_correlation: float | None = Field(default=None, gt=0, le=1)
    min_abs_ic: float | None = Field(default=None, ge=0)
    min_abs_ir: float | None = Field(default=None, ge=0)
    top_n_per_group: StrictInt | None = Field(default=None, gt=0)
    fallback_top_n: StrictInt | None = Field(default=None, gt=0)
    random_seed: StrictInt | None = None; parallel: _ParallelCfg | None = None
    comment: str | None = Field(default=None, alias="_comment")


class _BarraSubgroupCfg(ConfigBaseModel):
    description: str; factors: list[str]


class _BarraGroupCfg(ConfigBaseModel):
    enabled: StrictBool; description: str; economic_rationale: str
    strategy: _BarraStrategyCfg | None = None
    subgroups: dict[str, _BarraSubgroupCfg] | None = None; factors: list[str]


class _CrossGroupCorrFilter(ConfigBaseModel):
    enabled: StrictBool; max_correlation: float = Field(gt=0, le=1); description: str


class _CrossGroupSettings(ConfigBaseModel):
    final_correlation_filter: _CrossGroupCorrFilter
    min_total_factors: StrictInt = Field(gt=0); max_total_factors: StrictInt = Field(gt=0)


class BarraGroupsConfig(ConfigBaseModel):
    version: str; description: str; created_at: str; factor_suffix: str
    default_strategy: _BarraStrategyCfg; groups: dict[str, _BarraGroupCfg]
    cross_group_settings: _CrossGroupSettings


class _FrequencyRequirement(ConfigBaseModel):
    min_bars: StrictInt | None = Field(default=None, gt=0)
    min_days: StrictInt | None = Field(default=None, gt=0)
    slack_ratio: StrictInt | StrictFloat = Field(ge=0.0, allow_inf_nan=False)
    fields: list[str] | None = None; start_date: str | None = None; end_date: str | None = None

    @field_validator("fields")
    @classmethod
    def _check_fields(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("fields entries must be non-empty strings")
        return value


class _FactorRuntimeCfg(ConfigBaseModel):
    pit_enabled: StrictBool | None = None; computation_pool: str | None = None
    output_schedule: str | None = None; output_date: str | None = None
    pool_filter: str | None = None; window: StrictInt | None = Field(default=None, gt=0)
    pool_date: str | None = None; history_calendar_days: StrictInt | None = Field(default=None, gt=0)


class _AnalysisPeriodCfg(ConfigBaseModel):
    start_date: str; end_date: str


class FactorRequirementEntry(ConfigBaseModel):
    requirements: dict[Literal["daily", "5m", "fundamental"], _FrequencyRequirement] = Field(min_length=1)
    runtime: _FactorRuntimeCfg | None = None; analysis_period: _AnalysisPeriodCfg | None = None

    @model_validator(mode="after")
    def _check_freq_units(self) -> FactorRequirementEntry:
        for freq, req in self.requirements.items():
            ok = (req.min_bars is not None and req.min_days is None) if freq == "5m" else (req.min_days is not None and req.min_bars is None)
            if not ok:
                raise ValueError(f"{freq} requirement must specify {'min_bars' if freq == '5m' else 'min_days'} only")
        return self


class FactorRequirementsFile(ConfigBaseModel):
    version: str; factors: dict[str, FactorRequirementEntry] = Field(min_length=1)


def _infer_requirements_config_root(
    raw_path: Path,
    resolved_path: Path,
    config_root: str | Path | None,
) -> Path:
    if config_root is not None:
        return Path(config_root).resolve()
    lexical = Path(os.path.abspath(raw_path.expanduser()))
    for parent in lexical.parents:
        if parent.name == "config":
            candidate = parent.resolve()
            return candidate if resolved_path.is_relative_to(candidate) else resolved_path.parent
    for parent in resolved_path.parents:
        if parent.name == "config":
            return parent
    return resolved_path.parent


def load_factor_requirements_payload(
    path: str | Path,
    *,
    config_root: str | Path | None = None,
) -> tuple[dict[str, Any], tuple[Path, ...]]:
    """Load, expand ``extends``, and validate a factor requirements YAML with its source chain."""
    raw_path = Path(path).expanduser()
    resolved_path = raw_path.resolve()
    root = _infer_requirements_config_root(raw_path, resolved_path, config_root)
    payload, source_hashes, _ = _resolve_yaml_trace(resolved_path, config_root=root)
    FactorRequirementsFile.model_validate(payload)
    return copy.deepcopy(payload), tuple(source_hashes)


def _requirements_cache_valid(
    entry_path: Path,
    cache: tuple | None,
) -> bool:
    if cache is None or len(cache) != 2 or not isinstance(cache[0], tuple) or len(cache[0]) != 3:
        return False
    cached_entry, source_hashes, edges = cache[0]
    if cached_entry != entry_path:
        return False
    try:
        for cur_dir, root_dir, ref, expected in edges:
            if _resolve_extend_ref(ref, cur_dir, root_dir) != expected:
                return False
        for src, expected_sha in source_hashes:
            if hashlib.sha256(_read_yaml_bytes(src)).hexdigest() != expected_sha:
                return False
    except ConfigError:
        return False
    return True


def _load_cached_factor_requirements(
    factor_base_file: str,
    cache: tuple | None,
    *,
    copy_result: bool = True,
) -> tuple[dict[str, Any], tuple | None]:
    """Load and cache factor requirements bound to exact bytes SHA-256 and extends resolution edges."""
    p = Path(factor_base_file).resolve().parent.parent / "config" / "factors" / "requirements.yaml"
    if not p.is_file():
        return {}, cache
    rp = p.resolve()
    if _requirements_cache_valid(rp, cache):
        factors = cache[1]
        return (copy.deepcopy(factors) if copy_result else factors), cache
    root = _infer_requirements_config_root(p, rp, None)
    payload, source_hashes, edges = _resolve_yaml_trace(rp, config_root=root)
    FactorRequirementsFile.model_validate(payload)
    factors = payload["factors"]
    new_cache = ((rp, tuple(source_hashes.items()), edges), factors)
    return (copy.deepcopy(factors) if copy_result else factors), new_cache


class _LabelTarget(ConfigBaseModel):
    name: str; start: StrictInt = Field(gt=0); end: StrictInt = Field(gt=0)


class _DsoLabelCfg(ConfigBaseModel):
    targets: list[_LabelTarget]; primary: str; horizon_std_penalty: float = Field(ge=0); method: str
    target_period: StrictInt = Field(default=5, gt=0)


class _DsoPriorsCfg(ConfigBaseModel):
    max_depth: StrictInt = Field(gt=0); max_complexity: StrictInt = Field(gt=0)
    max_rolling_depth: StrictInt = Field(gt=0); max_binary_rolling_ops: StrictInt = Field(gt=0)
    max_window: StrictInt = Field(gt=0); forbid_repeated_unary: StrictBool; min_feature_refs: StrictInt = Field(gt=0)
    requires_binary_op: StrictBool = False


class _DsoOptimizeCfg(ConfigBaseModel):
    enabled: StrictBool = False; maxiter: StrictInt = Field(default=20, gt=0); max_constants: StrictInt = Field(default=4, gt=0)
    min_value: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    max_value: _StrictNum | None = Field(default=None, allow_inf_nan=False)

    @field_validator("min_value", "max_value", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)

    @model_validator(mode="after")
    def _check_bounds(self) -> _DsoOptimizeCfg:
        if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
            raise ValueError("min_value must be <= max_value")
        return self


class _DsoConstantsCfg(ConfigBaseModel):
    enabled: StrictBool; values: list[float]; optimize: _DsoOptimizeCfg


class _DsoGpMeldCfg(ConfigBaseModel):
    enabled: StrictBool = False
    every_epochs: StrictInt | None = Field(default=None, gt=0)
    population_size: StrictInt | None = Field(default=None, gt=0)
    generations: StrictInt | None = Field(default=None, gt=0)
    inject_top_k: StrictInt | None = Field(default=None, gt=0)
    crossover_rate: _StrictNum | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    mutation_rate: _StrictNum | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @field_validator("every_epochs", "population_size", "generations", "inject_top_k", "crossover_rate", "mutation_rate", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)


class _DsoCanonicalizeCfg(ConfigBaseModel):
    enabled: StrictBool = True


class _DsoWarmStartCfg(ConfigBaseModel):
    enabled: StrictBool = False; pool_path: str | None = None
    max_seeds: StrictInt | None = Field(default=None, ge=0)
    collect_top_k: StrictInt | None = Field(default=None, ge=0)
    max_pool_size: StrictInt | None = Field(default=None, gt=0)


class _DsoSearchCfg(ConfigBaseModel):
    backend: Literal["random_v0", "dso_pytorch"]; dsl: str; optimizer: Literal["risk_pg", "ppo"]
    seed: StrictInt; max_length: StrictInt = Field(gt=0); batch_size: StrictInt = Field(gt=0)
    epochs: StrictInt = Field(gt=0); epsilon: _StrictNum = Field(gt=0, le=1, allow_inf_nan=False)
    learning_rate: _StrictNum = Field(gt=0, allow_inf_nan=False)
    entropy_weight: _StrictNum = Field(ge=0, allow_inf_nan=False); hall_top_k: StrictInt = Field(gt=0); device: str
    show_progress: StrictBool; train_ratio: _StrictNum = Field(gt=0, lt=1, allow_inf_nan=False); windows: list[StrictInt]
    priors: _DsoPriorsCfg; constants: _DsoConstantsCfg; gp_meld: _DsoGpMeldCfg | None = None
    embedding_dim: StrictInt = Field(default=64, gt=0); hidden_dim: StrictInt = Field(default=128, gt=0)
    num_layers: StrictInt = Field(default=1, gt=0)
    grad_clip: _StrictNum = Field(default=5.0, gt=0, allow_inf_nan=False)
    enable_full_dsl: StrictBool = False
    train_end_date: str | None = None; valid_start_date: str | None = None
    valid_end_date: str | None = None; holdout_start_date: str | None = None
    embargo_days: StrictInt | None = Field(default=None, ge=0)
    holdout_embargo_days: StrictInt | None = Field(default=None, ge=0)
    train_date_sampling: str | None = None
    warm_start: _DsoWarmStartCfg | None = None; canonicalize: _DsoCanonicalizeCfg | None = None
    ppo_clip: _StrictNum | None = Field(default=None, gt=0, allow_inf_nan=False)
    ppo_epochs: StrictInt | None = Field(default=None, gt=0)
    ppo_minibatch_size: StrictInt | None = Field(default=None, gt=0)
    n_candidates: StrictInt | None = Field(default=None, gt=0)
    max_depth: StrictInt | None = Field(default=None, gt=0)
    max_complexity: StrictInt | None = Field(default=None, gt=0)
    requires_binary_op: StrictBool | None = None

    @field_validator("train_end_date", "valid_start_date", "valid_end_date", "holdout_start_date")
    @classmethod
    def _check_iso_date(cls, value: str | None) -> str | None:
        return _check_calendar_date(value)

    @field_validator("gp_meld", "embargo_days", "holdout_embargo_days", "train_date_sampling", "canonicalize", "ppo_clip", "ppo_epochs", "ppo_minibatch_size", "n_candidates", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)

    @model_validator(mode="after")
    def _check_backend_nulls(self) -> _DsoSearchCfg:
        if self.backend == "random_v0" and "max_depth" in self.model_fields_set and self.max_depth is None:
            raise ValueError("max_depth must not be null when backend is random_v0")
        return self


class _DsoFeaturesCfg(ConfigBaseModel):
    daily_price_fields: list[str]; intraday_5m_fields: list[str]; intraday_aggregators: list[str]
    factor_data_fields: list[str]; enable_style_neutralization: StrictBool
    exclude_size: StrictBool = False


class _DsoReturnProxyCfg(ConfigBaseModel):
    enabled: StrictBool = False
    quantiles: StrictInt | None = Field(default=None, gt=0)
    min_group_size: StrictInt | None = Field(default=None, gt=0)
    weight: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    mean_weight: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    ir_weight: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    win_rate_weight: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    mode: Literal["top_excess", "long_short"] | None = None
    monotonicity_weight: _StrictNum | None = Field(default=None, allow_inf_nan=False)

    @field_validator("quantiles", "min_group_size", "weight", "mean_weight", "ir_weight", "win_rate_weight", "monotonicity_weight", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)


class _DsoRobustnessCfg(ConfigBaseModel):
    enabled: StrictBool = False
    gap_weight: _StrictNum | None = Field(default=None, ge=0, allow_inf_nan=False)
    sharpness_weight: _StrictNum | None = Field(default=None, ge=0, allow_inf_nan=False)
    perturb_sigma: _StrictNum | None = Field(default=None, ge=0, allow_inf_nan=False)
    n_perturb: StrictInt | None = Field(default=None, gt=0)
    perturb_seed: StrictInt | None = None

    @field_validator("gap_weight", "sharpness_weight", "perturb_sigma", "n_perturb", "perturb_seed", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)


class _DsoObjectiveCfg(ConfigBaseModel):
    primary: str; complexity_penalty: _StrictNum = Field(ge=0, allow_inf_nan=False)
    auto_negate_negative_ic: StrictBool = False
    auto_negate_threshold: _StrictNum = Field(default=0.0, allow_inf_nan=False)
    return_proxy: _DsoReturnProxyCfg | None = None
    min_prediction_coverage: _StrictNum | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    coverage_penalty_weight: _StrictNum | None = Field(default=None, ge=0, allow_inf_nan=False)
    min_n_dates: StrictInt | None = Field(default=None, gt=0)
    n_dates_penalty_weight: _StrictNum | None = Field(default=None, ge=0, allow_inf_nan=False)
    min_positive_ratio: _StrictNum | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    positive_ratio_penalty_weight: _StrictNum | None = Field(default=None, ge=0, allow_inf_nan=False)
    min_sign_consistency: _StrictNum | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    sign_consistency_penalty_weight: _StrictNum | None = Field(default=None, ge=0, allow_inf_nan=False)
    robustness: _DsoRobustnessCfg | None = None

    @field_validator("return_proxy", "robustness", "coverage_penalty_weight", "n_dates_penalty_weight", "positive_ratio_penalty_weight", "sign_consistency_penalty_weight", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)


class _DsoPortfolioGateCfg(ConfigBaseModel):
    enabled: StrictBool = False; mode: Literal["hard"] = "hard"
    reference_factors: list[str] = Field(default_factory=list)
    max_abs_factor_corr: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    min_marginal_sharpe_delta: _StrictNum | None = Field(default=None, allow_inf_nan=False)

    @field_validator("max_abs_factor_corr", "min_marginal_sharpe_delta", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)

    @model_validator(mode="after")
    def _check_references(self) -> _DsoPortfolioGateCfg:
        if self.enabled and (not self.reference_factors or any(not item.strip() for item in self.reference_factors)):
            raise ValueError("reference_factors must contain non-empty names when enabled")
        return self


class _DsoSmokeAnalysisCfg(ConfigBaseModel):
    enabled: StrictBool = True; start: str | None = None; start_date: str | None = None
    end: str | None = None; end_date: str | None = None
    days: StrictInt | None = Field(default=None, gt=0); max_workers: StrictInt | None = Field(default=None, gt=0)
    export_parquet: StrictBool = False; output_table: str | None = None; monthly_output_table: str | None = None

    @field_validator("start", "start_date", "end", "end_date")
    @classmethod
    def _check_iso_date(cls, value: str | None) -> str | None:
        return _check_calendar_date(value)

    @field_validator("start", "start_date", "days", "max_workers", "output_table", "monthly_output_table", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)

    @model_validator(mode="after")
    def _check_end_alias_conflict(self) -> _DsoSmokeAnalysisCfg:
        if "end_date" in self.model_fields_set and self.end_date is None and self.end is not None:
            raise ValueError("end_date must not be null when end is set")
        return self


class _DsoDiversifyElitesCfg(ConfigBaseModel):
    enabled: StrictBool = False; elite_count: StrictInt = Field(default=3, gt=0)
    max_variants_per_elite: StrictInt = Field(default=16, ge=0)


class _DsoEnsembleCfg(ConfigBaseModel):
    enabled: StrictBool = False; max_factors: StrictInt = Field(default=4, gt=0)
    consider_cap_factor: StrictInt = Field(default=4, gt=0)
    max_abs_corr: _StrictNum = Field(default=0.7, ge=0, le=1, allow_inf_nan=False)
    min_member_ic: _StrictNum = Field(default=0.01, allow_inf_nan=False)
    one_per_family: StrictBool = True; min_members: StrictInt = Field(default=2, gt=0)
    diversify_elites: _DsoDiversifyElitesCfg | None = None

    @field_validator("diversify_elites", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)


class _DsoPboCfg(ConfigBaseModel):
    enabled: StrictBool = False; blocks: StrictInt = Field(default=10, gt=0)
    embargo_days: StrictInt = Field(default=20, ge=0); min_candidates: StrictInt = Field(default=4, gt=0)
    threshold: _StrictNum = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    mode: str = Field(default="observe", min_length=1)


class _DsoSeededQdCfg(ConfigBaseModel):
    max_seed_variants: StrictInt = Field(default=50, ge=0)


class _DsoPostRerankCfg(ConfigBaseModel):
    enabled: StrictBool = False; required: StrictBool = False; top_k: StrictInt = Field(default=10, gt=0)
    periods: list[StrictInt] = Field(default_factory=lambda: [1, 5, 10], min_length=1)
    analysis_timeout_sec: StrictInt | None = Field(default=None, gt=0)
    validation_start: str | None = None; validation_end: str | None = None
    holdout_confirm_start: str | None = None; holdout_confirm_end: str | None = None
    holdout_confirm_looks: StrictInt = Field(default=1, gt=0)
    min_rank_ic_mean: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    min_top_quantile_excess_return: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    min_top_quantile_excess_t: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    min_valid_rank_ic_t: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    min_rank_ic_t: _StrictNum | None = Field(default=None, allow_inf_nan=False)
    constant_optimization: Literal["none", "disabled", "top_k_constants_only"] = "none"
    gate_period: StrictInt | None = Field(default=None, gt=0)
    multiplicity_correction: Literal["off", "deflated", "fixed_t"] = "off"
    multiplicity_mode: str = Field(default="observe", min_length=1)
    tstat_method: Literal["newey_west", "simple"] = "newey_west"
    max_full_analysis_attempts: StrictInt = Field(default=3, gt=0)
    quantiles: StrictInt | None = Field(default=None, ge=2)
    turnover_quantiles: StrictInt | None = Field(default=None, ge=2)
    min_group_size: StrictInt | None = Field(default=None, gt=0)
    portfolio_gate: _DsoPortfolioGateCfg | None = None
    smoke_analysis: _DsoSmokeAnalysisCfg | None = None
    ensemble: _DsoEnsembleCfg | None = None
    pbo: _DsoPboCfg | None = None
    seeded_qd: _DsoSeededQdCfg | None = None

    @field_validator("periods")
    @classmethod
    def _check_periods(cls, value: list[int]) -> list[int]:
        if any(p <= 0 for p in value) or len(set(value)) != len(value):
            raise ValueError("periods must be unique positive integers")
        return value

    @field_validator("validation_start", "validation_end", "holdout_confirm_start", "holdout_confirm_end")
    @classmethod
    def _check_iso_date(cls, value: str | None) -> str | None:
        return _check_calendar_date(value)

    @field_validator(
        "analysis_timeout_sec", "validation_start", "validation_end", "holdout_confirm_start", "holdout_confirm_end",
        "min_rank_ic_mean", "min_top_quantile_excess_return", "min_top_quantile_excess_t",
        "min_valid_rank_ic_t", "min_rank_ic_t", "gate_period", "multiplicity_correction", "multiplicity_mode",
        "tstat_method", "max_full_analysis_attempts", "quantiles", "turnover_quantiles", "min_group_size",
        "portfolio_gate", "smoke_analysis", mode="before",
    )
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)


class _DsoOutputCfg(ConfigBaseModel):
    factor_dir: str; run_dir: str


class _DsoValidationCfg(ConfigBaseModel):
    run_analysis: StrictBool
    analysis_timeout_sec: StrictInt | None = Field(default=None, gt=0)

    @field_validator("analysis_timeout_sec", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)


class DsoMiningTemplateConfig(ConfigBaseModel):
    analysis_config: str | None; label: _DsoLabelCfg; search: _DsoSearchCfg
    features: _DsoFeaturesCfg; objective: _DsoObjectiveCfg; output: _DsoOutputCfg; validation: _DsoValidationCfg
    post_rerank: _DsoPostRerankCfg | None = None
    max_research_date: str | date | None = None

    @field_validator("post_rerank", mode="before")
    @classmethod
    def _no_null(cls, value: object) -> object:
        return _reject_null(value)

    @field_validator("max_research_date", mode="before")
    @classmethod
    def _check_max_research_date(cls, value: object) -> str | date:
        return _check_yaml_calendar_date(value)


class _PysrDatabaseCfg(ConfigBaseModel):
    factor_table: str; price_table: str; duckdb_path: str | None


class _PysrDataSettingsCfg(ConfigBaseModel):
    start_date: str; end_date: str; target_period: str; available_targets: list[str]
    min_data_points: StrictInt = Field(gt=0); max_data_points: StrictInt = Field(gt=0)


class _PysrFeatureSelectionCfg(ConfigBaseModel):
    num_features: StrictInt = Field(gt=0); blacklist: list[str]


class _PysrTemporalSubsamplingCfg(ConfigBaseModel):
    enabled: StrictBool; target_samples: StrictInt = Field(gt=0); overlap_ratio: float = Field(ge=0, lt=1)


class _PysrNumericalStabilityCfg(ConfigBaseModel):
    protected_division_threshold: float = Field(gt=0); protected_log_threshold: float = Field(gt=0)
    protected_sqrt_handle_negative: StrictBool; sigmoid_overflow_protection: StrictBool
    max_expression_depth_evaluation: StrictInt = Field(gt=0)
    nan_replacement_value: float; inf_replacement_value: float; zero_variance_threshold: float = Field(gt=0)


class _PysrFunctionSetCfg(ConfigBaseModel):
    time_window: StrictInt = Field(gt=0); basic_functions: dict[str, StrictBool]
    time_series_functions: dict[str, StrictBool]


class _PysrConfigBody(ConfigBaseModel):
    populations: StrictInt = Field(gt=0); procs: StrictInt = Field(gt=0)
    population_size: StrictInt = Field(gt=0); niterations: StrictInt = Field(gt=0)
    ncycles_per_iteration: StrictInt = Field(gt=0); maxsize: StrictInt = Field(gt=0)
    maxdepth: StrictInt = Field(gt=0); timeout_in_seconds: StrictInt = Field(gt=0)
    early_stop_condition: str; complexity_of_constants: StrictInt = Field(gt=0)
    select_k_features: StrictInt = Field(gt=0); parsimony: float = Field(ge=0); weight_randomize: float = Field(ge=0)
    warm_start: StrictBool; precision: Literal[32, 64]; turbo: StrictBool; progress: StrictBool
    random_state: StrictInt; batching: StrictBool; batch_size: StrictInt = Field(gt=0)
    temporal_subsampling: _PysrTemporalSubsamplingCfg
    numerical_stability: _PysrNumericalStabilityCfg; function_set: _PysrFunctionSetCfg


class _PysrFitnessCfg(ConfigBaseModel):
    function: str; greater_is_better: StrictBool; threshold: float


class _PysrTrainingCfg(ConfigBaseModel):
    class _Std(ConfigBaseModel):
        cross_sectional: StrictBool; time_series: StrictBool

    class _Winsor(ConfigBaseModel):
        enabled: StrictBool; lower_percentile: float = Field(ge=0, le=100)
        upper_percentile: float = Field(ge=0, le=100); apply_to_features: StrictBool; apply_to_target: StrictBool

    class _Split(ConfigBaseModel):
        enabled: StrictBool; method: str; train_ratio: float = Field(gt=0, lt=1); test_validation_threshold: float

    max_fail_count: StrictInt = Field(gt=0); total_iterations: StrictInt = Field(gt=0)
    data_standardization: StrictBool; standardization: _Std; remove_outliers: StrictBool
    outlier_threshold: float = Field(gt=0); winsorization: _Winsor; train_test_split: _Split


class _PysrOutputCfg(ConfigBaseModel):
    factor_file_template: str; output_directory: str; save_intermediate_results: StrictBool; results_file: str


class PysrMiningTemplateConfig(ConfigBaseModel):
    database: _PysrDatabaseCfg; data_settings: _PysrDataSettingsCfg; feature_selection: _PysrFeatureSelectionCfg
    pysr_config: _PysrConfigBody; fitness: _PysrFitnessCfg; training: _PysrTrainingCfg; output: _PysrOutputCfg
    max_research_date: str | date | None = None

    @field_validator("max_research_date", mode="before")
    @classmethod
    def _check_max_research_date(cls, value: object) -> str | date:
        return _check_yaml_calendar_date(value)


FACTORS_SCHEMA_RULES: tuple[SchemaRule, ...] = (
    SchemaRule("factors/barra_groups.yaml", BarraGroupsConfig, "factors", "Unified Barra style factor grouping"),
    SchemaRule("factors/requirements.yaml", FactorRequirementsFile, "factors", "Factor window and field requirements"),
    SchemaRule("factors/mining/dso_default.yaml", DsoMiningTemplateConfig, "factors", "DSO symbolic mining template"),
    SchemaRule("factors/mining/pysr_default.yaml", PysrMiningTemplateConfig, "factors", "PySR symbolic mining template"),
)

__all__ = [
    "BarraGroupsConfig", "DsoMiningTemplateConfig", "FACTORS_SCHEMA_RULES",
    "FactorRequirementEntry", "FactorRequirementsFile", "PysrMiningTemplateConfig",
    "load_factor_requirements_payload",
]
