"""Thin compatibility re-export wrapper for targets.jq_cloud._build.import_inliner."""

from targets.jq_cloud._build.import_inliner import (
    _dependency_module_bindings,
    _read_text,
    _remove_main_blocks,
    _resolve_factors_imports,
    inline_factors_imports,
    strip_package_imports,
)

__all__ = ["inline_factors_imports", "strip_package_imports"]
