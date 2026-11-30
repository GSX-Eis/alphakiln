"""Post-search validation reranking for symbolic mining."""
# ruff: noqa: F401

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd

from utils.data_store import binding_contract, resolve_connection_binding, table_name

from ..artifacts import write_json
from ..compiler import compile_factor_file
from ..config import AnalysisContext
from ..data_loader import (
    _CAUSAL_PREFIX_ATTR,
    _configure_duckdb_spill,
    _require_positive_int,
    attach_causal_prefix,
    evaluate_panel_expression,
)
from ..ensemble import (
    EnsembleMember,
    build_ensemble_expression,
    select_ensemble_members,
)
from ..expression import (
    deserialize_expression,
    evaluate_expression,
    evaluate_expression_cached,
    expression_complexity,
    expression_hash,
    iter_constants,
    referenced_features,
    replace_constants,
    serialize_expression,
)
from ..feature_space import FeatureSpace
from ..objective import (
    ResidualizationContext,
    ScoringContext,
    _bucket_labels,
    _coerce_bool_mask,
    _long_short_from_arrays,
    anchor_matrix_from_panel,
    panel_scoring_mask,
    prepare_score,
    rank_ic_by_date,
    residualize_by_date,
    score_expression,
)
from ..search_base import SearchCandidate, SearchResult
from ..search_random import _label_data, score_candidate
from ..validator import import_smoke_check, run_analysis_smoke
from .ensemble import (
    QDArchiveItem,
    _add_qd_candidate,
    _append_variant,
    _candidate_windows,
    _complexity_band,
    _ensemble_ic_key,
    _ensure_member_valid_metrics,
    _feature_family,
    _feature_node,
    _generate_seed_variants,
    _maybe_add_ensemble_candidate,
    _maybe_diversify_elites,
    _op_node,
    _prediction_has_cross_sectional_dispersion,
    _qd_bucket_key,
    _replace_feature,
    _seed_substitution_features,
    _transform_class,
    _window_band,
    _window_node,
    _window_values,
)
from .gates import (
    _best_lightweight_miss,
    _evaluate_candidate_lightweight,
    _evaluate_gate,
    _evaluate_portfolio_gate,
    _evaluate_reference_correlation_gate,
    _quality_gate_failure_reason,
)
from .metrics import (
    _EULER_MASCHERONI,
    _compute_factor_correlation_metrics,
    _compute_marginal_sharpe_metrics,
    _compute_turnover_metrics,
    _connect_data_read_only,
    _deflated_t_hurdle,
    _evaluate_expression_for_rerank,
    _expression_eval_cache,
    _factor_values_from_prediction,
    _fetch_duckdb_df,
    _format_metric,
    _ic_tstat,
    _lightweight_scoring_context,
    _long_short_by_date,
    _metric_float,
    _monthly_long_short_metrics,
    _parse_int_bound,
    _period_label_frame,
    _period_label_from_panel,
    _period_list_sql,
    _placeholders,
    _pool_residualized_ic,
    _query_factor_values,
    _query_monthly_long_short,
    _query_validation_metrics,
    _quote_identifier,
    _register_originals,
    _residualization_context_for_panel,
    _resolve_effective_trials,
    _results_duckdb_path,
    _selected_period_rank_ic,
    _selected_period_tstat,
    _sharpe,
    _stable_hash_payload,
    _task_manager_ast_hash,
    _top_quantile_excess_by_date,
    _top_quantile_excess_from_arrays,
    _validation_month_window,
    _validation_panel_for_lightweight,
    duckdb,
)
from .pbo import (
    _compute_pbo_summary,
    _estimate_pbo,
    _evaluate_holdout_confirm,
)
from .pipeline import (
    PostRerankResult,
    _candidate_factor_path,
    _candidate_payload,
    _load_novelty_context,
    _optimize_constants_for_train,
    _row_sort_key,
    _validation_window,
    _write_smoke_analysis_config,
    materialize_selected_factor,
    post_rerank_enabled,
    run_post_rerank,
)

__all__ = [
    "AnalysisContext",
    "Any",
    "Dict",
    "EnsembleMember",
    "FeatureSpace",
    "Iterable",
    "NormalDist",
    "Path",
    "PostRerankResult",
    "QDArchiveItem",
    "ResidualizationContext",
    "ScoringContext",
    "SearchCandidate",
    "SearchResult",
    "anchor_matrix_from_panel",
    "attach_causal_prefix",
    "binding_contract",
    "build_ensemble_expression",
    "combinations",
    "compile_factor_file",
    "dataclass",
    "deserialize_expression",
    "duckdb",
    "evaluate_expression",
    "evaluate_expression_cached",
    "evaluate_panel_expression",
    "expression_complexity",
    "expression_hash",
    "hashlib",
    "import_smoke_check",
    "iter_constants",
    "json",
    "math",
    "materialize_selected_factor",
    "np",
    "panel_scoring_mask",
    "pd",
    "post_rerank_enabled",
    "prepare_score",
    "rank_ic_by_date",
    "referenced_features",
    "replace_constants",
    "residualize_by_date",
    "resolve_connection_binding",
    "run_analysis_smoke",
    "run_post_rerank",
    "score_candidate",
    "score_expression",
    "select_ensemble_members",
    "serialize_expression",
    "shutil",
    "table_name",
    "time",
    "write_json",
]

_register_originals({
    name: value
    for name, value in list(globals().items())
    if not name.startswith("__") and name != "_register_originals"
})
