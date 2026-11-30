"""Thin compatibility re-export wrapper for targets.jq_cloud._build.ast_rewriter."""

from targets.jq_cloud._build.ast_rewriter import (
    ASTPrefixer,
    rename_top_level_functions,
)

__all__ = ["ASTPrefixer", "rename_top_level_functions"]
