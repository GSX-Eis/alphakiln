"""Thin compatibility re-export wrapper for targets.jq_cloud._build.numba_compat."""

from targets.jq_cloud._build.numba_compat import (
    gen_conditional_jit_snippet,
    replace_decorators_with_conditional_jit,
)

__all__ = ["gen_conditional_jit_snippet", "replace_decorators_with_conditional_jit"]
