"""Pydantic v2 schemas and registry rules for ``config/evaluation/``."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictFloat, StrictInt

from utils.causal_gate_window import GateWindowYears
from utils.config.registry import ConfigBaseModel, SchemaRule

_StrictFiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]


class _EvaluationRelativePaths(ConfigBaseModel):
    factor_dir: str
    cache_dir: str
    results_duckdb_path: str
    results_parquet_dir: str


class EvaluationDefaultsConfig(ConfigBaseModel):
    causal_gate_window_years: GateWindowYears = None
    start_date: str
    end_date: str
    code_list: list[str]
    n_quantiles: StrictInt = Field(gt=0)
    max_workers: StrictInt = Field(gt=0)
    db_backend: Literal["duckdb"]
    parquet_dir: str | None
    use_duckdb_cache: StrictBool
    duckdb_cache_size_mb: StrictInt = Field(gt=0)
    price_table: str
    output_table: str
    results_db_backend: Literal["duckdb"]
    results_export_parquet: StrictBool
    results_output_table: str
    results_monthly_output_table: str
    relative_paths: _EvaluationRelativePaths


class _GateProvenanceCfg(ConfigBaseModel):
    source_type: str
    ref: str
    sha256: str | None = None


class _GateCheckCfg(ConfigBaseModel):
    id: str
    metric: str
    operator: Literal[">", ">=", "<", "<=", "between", "alpha"]
    threshold: _StrictFiniteFloat | list[_StrictFiniteFloat] | None
    provenance: _GateProvenanceCfg | None
    mode: Literal["block", "advisory"]
    segment: Literal["is", "train", "full", "window", "oos"]
    horizon: StrictInt = Field(ge=1)
    description: str


class GateProfileConfig(ConfigBaseModel):
    schema_version: Literal["gate_profile.v1"]
    profile_name: str
    description: str
    checks: list[_GateCheckCfg] = Field(min_length=1)


EVALUATION_SCHEMA_RULES: tuple[SchemaRule, ...] = (
    SchemaRule("evaluation/defaults.yaml", EvaluationDefaultsConfig, "evaluation", "Default evaluation settings"),
    SchemaRule(
        "evaluation/gates/*.yaml",
        GateProfileConfig,
        "evaluation",
        "Named evaluation gate profile",
        resolve_from_file_dir=True,
    ),
)

__all__ = [
    "EVALUATION_SCHEMA_RULES",
    "EvaluationDefaultsConfig",
    "GateProfileConfig",
]
