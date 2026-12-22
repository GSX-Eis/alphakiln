"""Pydantic v2 schemas for ``config/runtime/``."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, StrictBool, field_validator

from utils.config import ConfigBaseModel, SchemaRule


class HarnessRuntimeConfig(ConfigBaseModel):
    schema_version: Literal[1]
    remote_config_files: tuple[str, ...] = Field(min_length=1)
    default_executor: Literal["local", "colab"]
    default_wait: StrictBool

    @field_validator("remote_config_files")
    @classmethod
    def _check_remote_files(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item.strip() for item in values):
            raise ValueError("remote_config_files entries must be non-empty strings")
        if len(set(values)) != len(values):
            raise ValueError("remote_config_files must not contain duplicates")
        return values


class LocalOverrideConfig(ConfigBaseModel):
    schema_version: Literal[1]
    database_path: str = Field(min_length=1)
    results_database_path: str | None = None
    notes: str | None = None


RUNTIME_SCHEMA_RULES: tuple[SchemaRule, ...] = (
    SchemaRule("runtime/harness.yaml", HarnessRuntimeConfig, "runtime", "Agent Harness remote sync list and defaults."),
    SchemaRule("runtime/local.example.yaml", LocalOverrideConfig, "runtime", "Example local path override template."),
    SchemaRule("runtime/local.yaml", LocalOverrideConfig, "runtime", "Gitignored local runtime override."),
)
