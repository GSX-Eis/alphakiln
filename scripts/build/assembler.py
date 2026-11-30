"""Thin compatibility re-export wrapper for targets.jq_cloud._build.assembler."""

from datetime import datetime

from targets.jq_cloud._build.assembler import (
    __jq_fetch_price_data,
    __jq_patched_fetch_raw_data,
    _patch_factor_base,
    _patch_subclasses,
    compose_adapter_block,
    compose_bundle_entry_block,
    compose_dependencies_block,
    compose_imports_block,
    compose_mapping_block,
    compose_runtime_shims_block,
    compose_strategy_entry_block,
    header_banner,
)

__all__ = [
    "datetime",
    "header_banner",
    "compose_imports_block",
    "compose_dependencies_block",
    "compose_mapping_block",
    "compose_adapter_block",
    "compose_runtime_shims_block",
    "compose_strategy_entry_block",
    "compose_bundle_entry_block",
]
