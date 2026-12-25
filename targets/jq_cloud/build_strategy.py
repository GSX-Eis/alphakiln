"""Public CLI entrypoint for offline JoinQuant single-file strategy compilation."""
from __future__ import annotations

import sys
from typing import Sequence

from targets.jq_cloud._build.compiler_pipeline import (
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline JoinQuant strategy compiler CLI."""
    return build_jq_strategy_main(list(sys.argv[1:] if argv is None else argv))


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
    "main",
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
    raise SystemExit(main())
