#!/usr/bin/env python3
"""Thin CLI entrypoint and compatibility re-export shell for targets.jq_cloud._build.compiler_pipeline."""
# ruff: noqa: E402

import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from targets.jq_cloud._build.compiler_pipeline import (  # noqa: E402
    PUBLIC_RELEASE,
    build_dependency_map,
    build_jq_strategy_main,
    build_required_windows_map,
    compile_single_file_strategy,
    compute_required_window,
    discover_factor_files,
    ensure_nonempty_blocks,
    ensure_py36_compatibility,
    extract_factor_specs,
    group_factors_by_config_frequency,
    inject_factor_required_windows,
    inject_missing_passes,
    lift_minimal_factor_base,
    load_cloud_api_mapping,
    load_factor_requirements,
    neutralize_numba_decorators,
    normalize_indexers_in_fstring_expressions,
    normalize_legacy_symbolic_constants,
    parse_cli_args,
    read_source,
    render_single_file_strategy,
    resolve_explicit_factor_files,
    select_and_prepare_factors,
    strip_prints_and_logger_calls,
    strip_test_helpers,
    validate_cloud_api_mapping,
    validate_no_external_imports,
    write_output_file,
)

__all__ = [
    "PUBLIC_RELEASE",
    "build_dependency_map",
    "build_jq_strategy_main",
    "build_required_windows_map",
    "compile_single_file_strategy",
    "compute_required_window",
    "discover_factor_files",
    "ensure_nonempty_blocks",
    "ensure_py36_compatibility",
    "extract_factor_specs",
    "group_factors_by_config_frequency",
    "inject_factor_required_windows",
    "inject_missing_passes",
    "lift_minimal_factor_base",
    "load_cloud_api_mapping",
    "load_factor_requirements",
    "neutralize_numba_decorators",
    "normalize_indexers_in_fstring_expressions",
    "normalize_legacy_symbolic_constants",
    "parse_cli_args",
    "read_source",
    "render_single_file_strategy",
    "resolve_explicit_factor_files",
    "select_and_prepare_factors",
    "strip_prints_and_logger_calls",
    "strip_test_helpers",
    "validate_cloud_api_mapping",
    "validate_no_external_imports",
    "write_output_file",
]


if __name__ == "__main__":
    sys.exit(build_jq_strategy_main(sys.argv[1:]))
