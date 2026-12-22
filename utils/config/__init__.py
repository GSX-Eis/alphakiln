"""Unified strict YAML configuration kernel, schema registry, and lint engine."""
from __future__ import annotations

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
    "lint_config_tree",
    "load_config",
    "load_yaml_raw",
    "resolve_yaml_dict",
    "resolve_yaml_with_sources",
]
