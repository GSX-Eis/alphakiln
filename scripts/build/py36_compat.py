"""Thin compatibility re-export wrapper for targets.jq_cloud._build.py36_compat."""

from targets.jq_cloud._build.py36_compat import (
    apply_py36_fixes,
    detect_unsupported_syntax,
    rewrite_pep585_generics,
    rewrite_pep604_union,
    rewrite_sort_kind_stable,
    rewrite_to_numpy,
)

__all__ = [
    "rewrite_pep585_generics",
    "rewrite_pep604_union",
    "detect_unsupported_syntax",
    "rewrite_sort_kind_stable",
    "rewrite_to_numpy",
    "apply_py36_fixes",
]
