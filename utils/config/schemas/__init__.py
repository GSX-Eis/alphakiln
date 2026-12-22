"""Explicit static aggregation of all 6 domain config schemas and link checkers."""
from __future__ import annotations

from utils.config.lint import LinkChecker
from utils.config.registry import SchemaRule

from .evaluation import EVALUATION_SCHEMA_RULES
from .factors import FACTORS_SCHEMA_RULES
from .markets import MARKET_SCHEMA_RULES, check_market_links
from .runtime import RUNTIME_SCHEMA_RULES
from .synthesis import SYNTHESIS_SCHEMA_RULES, check_synthesis_links
from .targets import TARGETS_SCHEMA_RULES, check_target_links

ALL_SCHEMA_RULES: tuple[SchemaRule, ...] = (
    *MARKET_SCHEMA_RULES,
    *FACTORS_SCHEMA_RULES,
    *EVALUATION_SCHEMA_RULES,
    *SYNTHESIS_SCHEMA_RULES,
    *TARGETS_SCHEMA_RULES,
    *RUNTIME_SCHEMA_RULES,
)

ALL_LINK_CHECKERS: tuple[LinkChecker, ...] = (
    check_market_links,
    check_target_links,
    check_synthesis_links,
)

__all__ = [
    "ALL_LINK_CHECKERS",
    "ALL_SCHEMA_RULES",
    "EVALUATION_SCHEMA_RULES",
    "FACTORS_SCHEMA_RULES",
    "MARKET_SCHEMA_RULES",
    "RUNTIME_SCHEMA_RULES",
    "SYNTHESIS_SCHEMA_RULES",
    "TARGETS_SCHEMA_RULES",
    "check_market_links",
    "check_synthesis_links",
    "check_target_links",
]
