"""Pydantic v2 schemas and cross-file link checker for ``config/targets/``."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, StrictBool, StrictFloat, StrictInt, StrictStr, ValidationError, field_validator, model_validator

from utils.config import ConfigBaseModel, ConfigError, LintIssue, SchemaRule, resolve_yaml_dict


def _require_native_number(value: object) -> object:
    if type(value) not in (int, float):
        raise ValueError("value must be a native int or float")
    return value


_StrictFiniteFloat = Annotated[StrictFloat, BeforeValidator(_require_native_number), Field(allow_inf_nan=False)]


def _non_empty(value: str) -> str:
    if not value.strip():
        raise ValueError("value must be a non-empty string")
    return value


class CloudMoneyFlowSpec(ConfigBaseModel):
    field: str = Field(min_length=1)
    rolling_days: StrictInt | None = Field(default=None, gt=0)
    min_periods: StrictInt | None = Field(default=None, gt=0)
    _check_field = field_validator("field")(_non_empty)

    @model_validator(mode="after")
    def _check_window(self) -> CloudMoneyFlowSpec:
        if self.rolling_days is not None:
            if self.min_periods is None:
                raise ValueError("min_periods is required when rolling_days is set")
            if self.min_periods > self.rolling_days:
                raise ValueError("min_periods must not exceed rolling_days")
        return self


class FieldContractLocal(ConfigBaseModel):
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)
    rolling_days: StrictInt | None = Field(default=None, gt=0)
    min_periods: StrictInt | None = Field(default=None, gt=0)
    _check_non_empty = field_validator("table", "column")(_non_empty)


class FieldContractCloud(ConfigBaseModel):
    api: str = Field(min_length=1)
    field: str = Field(min_length=1)
    rolling_days: StrictInt | None = Field(default=None, gt=0)
    min_periods: StrictInt | None = Field(default=None, gt=0)
    _check_non_empty = field_validator("api", "field")(_non_empty)


class FieldContractEntry(ConfigBaseModel):
    local: FieldContractLocal
    cloud: FieldContractCloud
    frequency: tuple[str, ...] = Field(min_length=1)
    available_at: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    adjustment: str = Field(min_length=1)
    missing: str = Field(min_length=1)


class CloudApiMappingConfig(ConfigBaseModel):
    schema_version: Literal[2]
    get_price: tuple[str, ...]
    get_valuation: dict[str, str]
    get_factor_values: tuple[str, ...]
    get_money_flow: dict[str, CloudMoneyFlowSpec]
    field_contracts: dict[str, FieldContractEntry]


class AlignmentStrategyConfig(ConfigBaseModel):
    strategy: str = Field(min_length=1)
    frequency: Literal["day", "minute"]
    source: str = Field(min_length=1)
    models: dict[str, str]
    local_config: str = Field(min_length=1)
    database: str | None = None
    start: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    end: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    factor_suffix: str | None = None
    factors: dict[str, str] = Field(min_length=1)


class AlignmentStockPoolFilter(ConfigBaseModel):
    field: str = Field(min_length=1)
    operator: str = Field(min_length=1)
    value: StrictBool | StrictInt | _StrictFiniteFloat | StrictStr


class AlignmentStockPoolConfig(ConfigBaseModel):
    kind: str | None = None
    use_dynamic_pools: StrictBool | None = None
    description: str | None = None
    fundamental_table: str | None = None
    rebalance_period_months: StrictInt | None = None
    rebalance_schedule: str | None = None
    include_basic_filters: StrictBool | None = None
    filters: tuple[AlignmentStockPoolFilter, ...] | None = None
    max_stocks: StrictInt | None = None


class AlignmentCalendarFilters(ConfigBaseModel):
    skip_months: tuple[StrictInt | str, ...] = ()
    apply_to_training: StrictBool | None = None
    apply_to_evaluation: StrictBool | None = None
    apply_to_backtest: StrictBool | None = None


class AlignmentTopKStrategy(ConfigBaseModel):
    top_pct: _StrictFiniteFloat | None = Field(default=None, gt=0.0, le=1.0)
    top_k: StrictInt | None = Field(default=None, gt=0)
    cost_rate: _StrictFiniteFloat = Field(ge=0.0)
    slippage: _StrictFiniteFloat = Field(ge=0.0)
    holding_period: StrictInt = Field(gt=0)
    nth_trading_day: StrictInt = Field(gt=0)
    enable_tday_filter: StrictBool
    pretrade_fixed_targets: StrictBool | None = None
    strict_max_actual_holdings: StrictBool | None = None
    all_equal_weight: StrictBool | None = None
    init_cash: _StrictFiniteFloat = Field(gt=0.0)


class AlignmentLocalConfig(ConfigBaseModel):
    stock_pool: AlignmentStockPoolConfig
    calendar_filters: AlignmentCalendarFilters
    top_k_strategy: AlignmentTopKStrategy


class SignalExportSchemaVersions(ConfigBaseModel):
    v1: str = Field(min_length=1)
    v2: str = Field(min_length=1)


class SignalExportDefaultsConfig(ConfigBaseModel):
    schema_version: Literal[1]
    target_id: Literal["signal_export"]
    schema_versions: SignalExportSchemaVersions
    formats: tuple[Literal["parquet", "jsonl"], ...] = Field(min_length=1)
    valid_formats: tuple[Literal["parquet", "jsonl"], ...] = Field(min_length=1)
    reference_weight_atol: _StrictFiniteFloat = Field(default=1e-12, ge=0.0)
    reference_weight_rtol: _StrictFiniteFloat = Field(ge=0.0)
    require_reference: StrictBool

    @field_validator("reference_weight_rtol")
    @classmethod
    def _check_rtol(cls, value: float) -> float:
        if value != 0.0:
            raise ValueError("only reference_weight_rtol=0.0 is currently supported")
        return value

    @model_validator(mode="after")
    def _check_formats(self) -> SignalExportDefaultsConfig:
        if len(set(self.valid_formats)) != len(self.valid_formats):
            raise ValueError("valid_formats must not contain duplicates")
        if len(set(self.formats)) != len(self.formats):
            raise ValueError("formats must not contain duplicates")
        if invalid := [fmt for fmt in self.formats if fmt not in self.valid_formats]:
            raise ValueError(f"formats must be subset of valid_formats, got {invalid}")
        return self


TARGETS_SCHEMA_RULES: tuple[SchemaRule, ...] = (
    SchemaRule("targets/jq_cloud/api_mapping.yaml", CloudApiMappingConfig, "targets", "Cloud API mapping and field contracts."),
    SchemaRule("targets/jq_cloud/alignment/lasso.yaml", AlignmentStrategyConfig, "targets", "Lasso alignment manifest."),
    SchemaRule("targets/jq_cloud/alignment/wind_micro_w11.yaml", AlignmentStrategyConfig, "targets", "Wind Micro W11 alignment manifest."),
    SchemaRule("targets/jq_cloud/alignment/*_local.yaml", AlignmentLocalConfig, "targets", "Alignment local replay parameters."),
    SchemaRule("targets/signal_export/defaults.yaml", SignalExportDefaultsConfig, "targets", "Signal export contract defaults."),
)


def _check_rel_file(issues: list[LintIssue], source_rel: str, ref: object, repo_root: Path) -> Path | None:
    if not isinstance(ref, str) or not ref.strip() or "\x00" in ref:
        issues.append(LintIssue(source_rel, "BROKEN_LINK", f"invalid linked path: {ref!r}"))
        return None
    if Path(ref).is_absolute() or PureWindowsPath(ref).is_absolute() or ref.startswith(("/", "\\")):
        issues.append(LintIssue(source_rel, "BROKEN_LINK", f"linked path must be relative: {ref!r}"))
        return None
    target = (repo_root / ref).resolve()
    if not target.is_relative_to(repo_root) or not target.is_file():
        issues.append(LintIssue(source_rel, "BROKEN_LINK", f"missing or escaping linked file: {ref!r}"))
        return None
    return target


def check_target_links(config_root: Path) -> list[LintIssue]:
    """Verify relative file links in alignment YAMLs and ``runtime/harness.yaml``."""
    root = Path(config_root).resolve()
    repo_root = root.parent
    issues: list[LintIssue] = []

    align_dir = root / "targets" / "jq_cloud" / "alignment"
    if align_dir.is_dir():
        for path in sorted(align_dir.glob("*.yaml")):
            if path.stem.endswith("_local"):
                continue
            rel = path.relative_to(root).as_posix()
            try:
                data = resolve_yaml_dict(path, config_root=root)
            except ConfigError:
                continue
            if "local_config" in data:
                local_ref = data["local_config"]
                target = _check_rel_file(issues, rel, local_ref, repo_root)
                if target is not None:
                    if target.suffix.lower() not in (".yaml", ".yml"):
                        issues.append(LintIssue(rel, "BROKEN_LINK", f"local_config must be a .yaml file: {local_ref!r}"))
                    else:
                        target_root = root if target.is_relative_to(root) else target.parent
                        try:
                            AlignmentLocalConfig.model_validate(resolve_yaml_dict(target, config_root=target_root))
                        except (ConfigError, ValidationError):
                            issues.append(LintIssue(rel, "BROKEN_LINK", f"invalid AlignmentLocalConfig target for local_config: {local_ref!r}"))
            if isinstance(factors := data.get("factors"), Mapping):
                for factor_ref in factors.values():
                    _check_rel_file(issues, rel, factor_ref, repo_root)

    harness_path = root / "runtime" / "harness.yaml"
    if harness_path.is_file():
        rel = harness_path.relative_to(root).as_posix()
        try:
            remote_files = resolve_yaml_dict(harness_path, config_root=root).get("remote_config_files")
        except ConfigError:
            remote_files = None
        if isinstance(remote_files, list):
            for remote_ref in remote_files:
                _check_rel_file(issues, rel, remote_ref, repo_root)
    return issues
