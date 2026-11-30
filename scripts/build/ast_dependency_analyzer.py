"""Thin compatibility re-export wrapper for targets.jq_cloud._build.ast_dependency_analyzer."""

from targets.jq_cloud._build.ast_dependency_analyzer import (
    _class_assignments,
    _dict_literal_has_items,
    _expression_code_literal,
    _literal_value,
    _module_assignments,
    _normalize_freq,
    _resolve_name,
    _string_literal,
    _string_sequence,
    _window_from_expression_code,
    extract_fields_from_calculate_factor,
    extract_fields_from_fetch_calls,
    extract_frequency_hints,
    extract_required_fields_decl,
    extract_symbolic_declared_fields,
    extract_symbolic_frequency,
    extract_symbolic_required_window,
    merge_dependency_sources,
    parse_python_to_ast,
)

__all__ = [
    "parse_python_to_ast",
    "extract_required_fields_decl",
    "extract_symbolic_declared_fields",
    "extract_symbolic_frequency",
    "extract_symbolic_required_window",
    "extract_fields_from_calculate_factor",
    "extract_fields_from_fetch_calls",
    "merge_dependency_sources",
    "extract_frequency_hints",
]
