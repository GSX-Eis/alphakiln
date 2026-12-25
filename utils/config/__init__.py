"""Unified strict YAML configuration kernel, schema registry, and lint engine."""
from __future__ import annotations

from .analysis import (
    create_pool_configs_from_json,
    json_to_stock_filters,
    load_and_parse_config,
    load_pit_config,
    parse_analysis_config_dict,
)
from .lint import DEFAULT_ALLOWED_DOMAINS, LintIssue, lint_config_tree
from .loader import (
    ConfigError,
    LoadedConfig,
    canonical_hash,
    load_config,
    load_yaml_raw,
    resolve_yaml_dict,
    resolve_yaml_with_sources,
)
from .registry import ConfigBaseModel, SchemaRegistry, SchemaRule

__all__ = [
    "ConfigBaseModel",
    "ConfigError",
    "DEFAULT_ALLOWED_DOMAINS",
    "LintIssue",
    "LoadedConfig",
    "SchemaRegistry",
    "SchemaRule",
    "canonical_hash",
    "create_pool_configs_from_json",
    "json_to_stock_filters",
    "lint_config_tree",
    "load_and_parse_config",
    "load_config",
    "load_pit_config",
    "load_yaml_raw",
    "parse_analysis_config_dict",
    "resolve_yaml_dict",
    "resolve_yaml_with_sources",
]
