"""Main post-rerank orchestration, constant optimization, and factor materialization."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from ..artifacts import write_json
from ..compiler import compile_factor_file
from ..config import AnalysisContext
from ..data_loader import verify_symbolic_candidate_pit_guardrail
from ..expression import (
    expression_hash,
    iter_constants,
    replace_constants,
    serialize_expression,
)
from ..feature_space import FeatureSpace
from ..objective import (
    anchor_matrix_from_panel,
    panel_scoring_mask,
    panel_signal_mask,
    score_expression,
)
from ..search_base import SearchCandidate, SearchResult
from ..search_random import _label_data, score_candidate
from ..validator import import_smoke_check, run_analysis_smoke
from . import ensemble as _ensemble
from . import gates as _gates
from . import metrics as _metrics
from . import pbo as _pbo
from .ensemble import QDArchiveItem
from .metrics import _reranker_attr, _task_manager_ast_hash


@dataclass(frozen=True)
class PostRerankResult:
    selected_candidate: SearchCandidate
    selected_factor_path: Path | None
    dual_gate_passed: bool
    summary: Dict[str, Any]


def _load_novelty_context(path: str | Path | None) -> Dict[str, Any]:
    if not path:
        raise ValueError("symbolic post-rerank requires --novelty-context")
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"novelty context not found: {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"novelty context is invalid JSON: {target}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"novelty context must be a JSON object: {target}")
    hashes = payload.get("existing_expression_hashes")
    if not isinstance(hashes, list):
        raise ValueError("novelty context requires existing_expression_hashes[]")
    return {
        **payload,
        "loaded": True,
        "path": str(target.resolve()),
        "existing_expression_hashes": {
            str(item).strip() for item in hashes if str(item).strip()
        },
    }


def post_rerank_enabled(config: dict) -> bool:
    return bool(config.get("post_rerank", {}).get("enabled", False))


def _validation_window(config: dict) -> tuple[str, str]:
    rerank_config = config.get("post_rerank", {})
    start = str(rerank_config.get("validation_start", "2024-01-01"))
    end = str(rerank_config.get("validation_end", "2024-12-31"))
    return start, end


def _candidate_factor_path(factor_dir: Path, run_id: str, rank: int) -> Path:
    return factor_dir / f"symbolic_mined_factor_{run_id}_rerank_{rank:02d}.py"


def _write_smoke_analysis_config(
    analysis_config_path: str,
    run_root: Path,
    rerank_config: dict,
) -> tuple[str, dict]:
    smoke_config = rerank_config.get("smoke_analysis", {})
    if smoke_config.get("enabled") is False:
        return analysis_config_path, {
            "enabled": False,
            "config_path": str(analysis_config_path),
        }

    source_path = Path(analysis_config_path)
    try:
        raw = json.loads(source_path.read_text(encoding="utf-8"))
    except Exception:
        return analysis_config_path, {
            "enabled": False,
            "config_path": str(analysis_config_path),
            "reason": "analysis_config_not_json",
        }

    validation_start = pd.Timestamp(
        str(rerank_config.get("validation_start", "2024-01-01"))
    ).normalize()
    validation_end = pd.Timestamp(
        str(rerank_config.get("validation_end", validation_start))
    ).normalize()
    smoke_start = pd.Timestamp(
        str(smoke_config.get("start_date", smoke_config.get("start", validation_start)))
    ).normalize()
    if smoke_config.get("end_date") or smoke_config.get("end"):
        smoke_end = pd.Timestamp(
            str(smoke_config.get("end_date", smoke_config.get("end")))
        ).normalize()
    else:
        smoke_days = max(10, int(smoke_config.get("days", 90)))
        smoke_end = min(validation_end, smoke_start + pd.Timedelta(days=smoke_days - 1))
    if smoke_end < smoke_start:
        smoke_end = smoke_start

    raw.setdefault("analysis_period", {})
    raw["analysis_period"]["start_date"] = smoke_start.strftime("%Y-%m-%d")
    raw["analysis_period"]["end_date"] = smoke_end.strftime("%Y-%m-%d")

    raw.setdefault("analysis_settings", {})
    raw["analysis_settings"]["cache_dir"] = str(
        (run_root / "analysis_smoke_cache").resolve()
    )
    raw["analysis_settings"]["max_workers"] = int(smoke_config.get("max_workers", 1))

    duckdb_path = run_root / "analysis_smoke_results.duckdb"
    raw.setdefault("results_database", {})
    raw["results_database"]["db_backend"] = "duckdb"
    raw["results_database"]["duckdb_path"] = str(duckdb_path.resolve())
    raw["results_database"]["parquet_dir"] = str(
        (run_root / "analysis_smoke_parquet").resolve()
    )
    raw["results_database"]["export_parquet"] = bool(
        smoke_config.get("export_parquet", False)
    )
    raw["results_database"]["output_table"] = str(
        smoke_config.get("output_table", "factor_analysis_results")
    )
    raw["results_database"]["monthly_output_table"] = str(
        smoke_config.get("monthly_output_table", "monthly_pool_results")
    )

    target = run_root / "post_rerank_smoke_analysis_config.json"
    _reranker_attr("write_json", write_json)(target, raw)
    return str(target), {
        "enabled": True,
        "config_path": str(target.resolve()),
        "source_config_path": str(source_path.resolve()),
        "start_date": smoke_start.strftime("%Y-%m-%d"),
        "end_date": smoke_end.strftime("%Y-%m-%d"),
        "results_backend": "duckdb",
        "results_db": str(duckdb_path.resolve()),
        "export_parquet": bool(raw["results_database"]["export_parquet"]),
    }


def _optimize_constants_for_train(
    candidate: SearchCandidate,
    train_panel: pd.DataFrame,
    valid_panel: pd.DataFrame,
    config: dict,
) -> tuple[SearchCandidate, Dict[str, Any]]:
    values = list(iter_constants(candidate.expression))
    info: Dict[str, Any] = {
        "attempted": False,
        "optimized": False,
        "reason": "",
        "constant_count": int(len(values)),
        "train_rows": int(len(train_panel)),
        "train_start": pd.Timestamp(train_panel["date"].min()).strftime("%Y-%m-%d")
        if not train_panel.empty
        else "",
        "train_end": pd.Timestamp(train_panel["date"].max()).strftime("%Y-%m-%d")
        if not train_panel.empty
        else "",
    }
    mode = str(config.get("post_rerank", {}).get("constant_optimization", "none"))
    if mode != "top_k_constants_only":
        info["reason"] = "disabled"
        return candidate, info
    if not values:
        info["reason"] = "no_constants"
        return candidate, info

    optimize_config = config.get("search", {}).get("constants", {}).get("optimize", {})
    max_constants = int(optimize_config.get("max_constants", 4))
    if len(values) > max_constants:
        info["reason"] = "too_many_constants"
        return candidate, info

    try:
        from scipy.optimize import minimize
    except Exception:
        info["reason"] = "scipy_unavailable"
        return candidate, info

    info["attempted"] = True
    original_values = np.asarray(values, dtype=float)
    best_values = original_values.copy()
    best_score = -math.inf
    train_anchors = anchor_matrix_from_panel(train_panel)
    train_signal_mask = panel_signal_mask(train_panel)
    train_label_mask = panel_scoring_mask(train_panel)

    def train_score(raw_values: np.ndarray) -> float:
        nonlocal best_score, best_values
        try:
            expr = replace_constants(
                candidate.expression, [float(value) for value in raw_values]
            )
            pred = _reranker_attr("_evaluate_expression_for_rerank", _metrics._evaluate_expression_for_rerank)(expr, train_panel, config)
            metrics = _reranker_attr("score_expression", score_expression)(
                pred,
                _label_data(train_panel),
                train_panel["date"],
                expr,
                config,
                anchors=train_anchors,
                signal_mask=train_signal_mask,
                label_mask=train_label_mask,
            )
            score = float(metrics.get("score", -math.inf))
        except Exception:
            return -math.inf
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_values = np.asarray(raw_values, dtype=float)
        return score if np.isfinite(score) else -math.inf

    train_score(original_values)
    bounds = None
    if "min_value" in optimize_config and "max_value" in optimize_config:
        bounds = [
            (float(optimize_config["min_value"]), float(optimize_config["max_value"]))
            for _ in range(len(original_values))
        ]

    try:
        minimize(
            lambda raw_values: -train_score(np.asarray(raw_values, dtype=float)),
            original_values,
            method="Powell",
            bounds=bounds,
            options={"maxiter": int(optimize_config.get("maxiter", 20)), "disp": False},
        )
    except Exception as exc:
        info["reason"] = f"minimize_failed: {exc}"
        return candidate, info

    if not np.isfinite(best_score):
        info["reason"] = "no_finite_train_score"
        return candidate, info

    optimized_expr = replace_constants(
        candidate.expression, [float(value) for value in best_values]
    )
    optimized_candidate = _reranker_attr("score_candidate", score_candidate)(
        optimized_expr, train_panel, valid_panel, config
    )
    if optimized_candidate is None:
        info["reason"] = "optimized_score_failed"
        return candidate, info

    info.update(
        {
            "optimized": optimized_expr.to_string() != candidate.expression.to_string(),
            "reason": "ok",
            "original_values": [float(value) for value in original_values],
            "optimized_values": [float(value) for value in best_values],
            "train_score": float(best_score),
        }
    )
    return optimized_candidate, info


def _candidate_payload(candidate: SearchCandidate) -> Dict[str, Any]:
    return {
        "expression": candidate.expression.to_string(),
        "expression_ast": serialize_expression(candidate.expression),
        "expression_hash": expression_hash(candidate.expression),
        "score": float(candidate.score),
        "complexity": int(candidate.complexity),
        "train_metrics": candidate.train_metrics,
        "valid_metrics": candidate.valid_metrics,
    }


def _row_sort_key(
    candidate: SearchCandidate, lightweight: Dict[str, Any]
) -> tuple[float, float, float, float]:
    sort_values = lightweight["sort_values"]
    return (
        float(sort_values[0]),
        float(sort_values[1]),
        float(sort_values[2]),
        float(-candidate.complexity),
    )


def run_post_rerank(
    search_result: SearchResult,
    train_panel: pd.DataFrame,
    valid_panel: pd.DataFrame,
    feature_space: FeatureSpace,
    mining_config: dict,
    analysis_context: AnalysisContext,
    analysis_config_path: str,
    run_root: Path,
    factor_dir: Path,
    run_id: str,
    novelty_context_path: str | Path,
    holdout_panel: pd.DataFrame | None = None,
) -> PostRerankResult:
    rerank_config = mining_config.get("post_rerank", {})
    # Selection/confirmation split: ALL supervised selection activity (dual
    # gate, top-K ordering, QD elites, seed/elite variants, ensemble, PBO) runs
    # on the SELECTION window -- the search valid panel filtered by
    # ``validation_start/end`` (e.g. 2024). The holdout panel (e.g. 2025) is
    # consumed exactly once, AFTER selection, to confirm the single selected
    # candidate (the ``holdout_confirm`` block); no other code path may touch
    # it. This reverses the legacy design where every candidate's gate ran on
    # the holdout and each run burnt campaign-level multiplicity.
    selection_panel = valid_panel
    # In-sample (train-window) metrics for decay diagnostics. Dropping the
    # validation window makes the lightweight evaluator score the whole train
    # panel instead of the selection window.
    is_rerank_config = {
        key: value
        for key, value in rerank_config.items()
        if key not in {"validation_start", "validation_end"}
    }
    # Window-unfiltered config: used for the train-window pass and the
    # holdout-confirm pass (each scores the entire panel it is given).
    valid_rerank_config = dict(is_rerank_config)
    novelty_context = _reranker_attr("_load_novelty_context", _load_novelty_context)(novelty_context_path)
    existing_expression_hashes = set(novelty_context["existing_expression_hashes"])
    top_k = max(1, int(rerank_config.get("top_k", 10)))
    seeded_qd_config = rerank_config.get("seeded_qd", {})
    if not isinstance(seeded_qd_config, dict):
        seeded_qd_config = {}
    max_seed_variants = max(
        0,
        int(
            novelty_context.get(
                "max_seed_variants",
                seeded_qd_config.get("max_seed_variants", 50),
            )
        ),
    )
    timeout_sec = int(
        rerank_config.get(
            "analysis_timeout_sec",
            mining_config.get("validation", {}).get("analysis_timeout_sec", 600),
        )
    )
    max_full_analysis_attempts = max(
        1, int(rerank_config.get("max_full_analysis_attempts", 3))
    )
    smoke_analysis_config_path, smoke_analysis = _reranker_attr("_write_smoke_analysis_config", _write_smoke_analysis_config)(
        analysis_config_path,
        run_root,
        rerank_config,
    )
    candidates = list(search_result.hall_of_fame[:top_k])
    validation_start, validation_end = _validation_window(mining_config)
    candidate_rows: list[Dict[str, Any]] = []
    selected_row: Dict[str, Any] | None = None
    selected_candidate: SearchCandidate | None = None
    selected_factor_path: Path | None = None
    qd_archive: dict[str, QDArchiveItem] = {}
    seed_count = 0
    seed_variant_generated_count = 0
    seed_variant_scored_count = 0
    seed_variant_lightweight_pass_count = 0
    seed_variant_duplicate_skipped_count = 0
    best_seed_variant_score: float | None = None
    best_seed_variant_rank: int | None = None
    next_variant_rank = top_k + 1

    def build_row(
        rank: int,
        candidate: SearchCandidate,
        optimization_info: Dict[str, Any],
        *,
        source: str,
        duplicate_seed: bool,
        seed_rank: int | None = None,
        seed_expression: str = "",
        seed_expression_hash: str = "",
        variant_operator: str = "",
    ) -> tuple[Dict[str, Any], bool, tuple[float, float, float, float]]:
        factor_path = _candidate_factor_path(factor_dir, run_id, rank)
        eval_lightweight = _reranker_attr("_evaluate_candidate_lightweight", _gates._evaluate_candidate_lightweight)
        lightweight = eval_lightweight(
            candidate, selection_panel, rerank_config
        )
        portfolio_gate = dict(lightweight["portfolio_gate"])
        # Only spend extra passes on candidates that could be selected (those
        # that clear the selection primary gate): the decay diagnostics only
        # consume the selected candidate's IS metrics, and the
        # reference-correlation gate (a real DB lookup) is wasted on candidates
        # the primary gate already rejected.
        is_period_metrics: Dict[str, Any] = {}
        # Per-candidate selection-window metrics, stored under the legacy
        # ``valid_period_metrics`` key so the harness alternate-candidate
        # materialization path (which has no panels) can read the *selected*
        # candidate's selection-window IC. With selection running on the valid
        # panel these are the primary lightweight metrics themselves.
        valid_period_metrics: Dict[str, Any] = {}
        if lightweight.get("ok") and lightweight.get("primary_passed"):
            is_lightweight = eval_lightweight(
                candidate, train_panel, is_rerank_config
            )
            if is_lightweight.get("ok"):
                is_period_metrics = is_lightweight["period_metrics"]
            valid_period_metrics = lightweight["period_metrics"]
            portfolio_config = rerank_config.get("portfolio_gate", {}) or {}
            if portfolio_config.get("enabled") and portfolio_config.get(
                "reference_factors"
            ):
                portfolio_gate = _reranker_attr("_evaluate_reference_correlation_gate", _gates._evaluate_reference_correlation_gate)(
                    candidate, selection_panel, analysis_context, rerank_config
                )
        sort_key = _row_sort_key(candidate, lightweight)
        passed = bool(
            lightweight["primary_passed"] and portfolio_gate.get("passed", True)
        )
        task_manager_expression_hash = _task_manager_ast_hash(candidate.expression)
        qd_bucket_key = _reranker_attr("_qd_bucket_key", _ensemble._qd_bucket_key)(candidate.expression, feature_space)
        row = {
            "rank": int(rank),
            "source": source,
            "factor_name": factor_path.stem,
            "factor_file": "",
            "planned_factor_file": str(factor_path.resolve()),
            "candidate": {
                **_candidate_payload(candidate),
                "task_manager_expression_hash": task_manager_expression_hash,
            },
            "expression_hash": task_manager_expression_hash,
            "task_manager_expression_hash": task_manager_expression_hash,
            "duplicate_seed": bool(duplicate_seed),
            "seed_rank": int(seed_rank) if seed_rank is not None else None,
            "seed_expression": seed_expression,
            "seed_expression_hash": seed_expression_hash,
            "variant_operator": variant_operator,
            "qd_bucket_key": qd_bucket_key,
            "qd_gate_passed": False,
            "constant_optimization": optimization_info,
            "analysis": {
                "ok": None,
                "skipped": True,
                "reason": "deferred_until_lightweight_selected",
            },
            "validation_start": validation_start,
            "validation_end": validation_end,
            "metric_source": "lightweight",
            "lightweight": {
                "ok": bool(lightweight["ok"]),
                "duration_sec": float(lightweight["duration_sec"]),
                "evaluate_duration_sec": float(lightweight["evaluate_duration_sec"]),
            },
            "lightweight_period_metrics": lightweight["period_metrics"],
            "period_metrics": lightweight["period_metrics"],
            "is_period_metrics": is_period_metrics,
            "valid_period_metrics": valid_period_metrics,
            "primary_gate_passed": bool(lightweight["primary_passed"]),
            "lightweight_primary_gate_passed": bool(lightweight["primary_passed"]),
            "portfolio_gate": portfolio_gate,
            "portfolio_gate_passed": bool(portfolio_gate.get("passed", True)),
            "turnover_metrics": lightweight["turnover_metrics"],
            "dual_gate_passed": bool(passed),
            "best_gate_period": lightweight["best_period"],
            "warnings": list(lightweight["warnings"]),
            "selection_sort_key": [
                float(sort_key[0]),
                float(sort_key[1]),
                float(sort_key[2]),
                float(sort_key[3]),
            ],
        }
        if duplicate_seed:
            row["excluded_from_full_analysis_reason"] = "exact_duplicate_seed"
        return row, passed, sort_key

    for rank, original_candidate in enumerate(candidates, start=1):
        candidate, optimization_info = _reranker_attr("_optimize_constants_for_train", _optimize_constants_for_train)(
            original_candidate,
            train_panel,
            valid_panel,
            mining_config,
        )
        task_manager_expression_hash = _task_manager_ast_hash(candidate.expression)
        duplicate_seed = task_manager_expression_hash in existing_expression_hashes
        row, passed, sort_key = build_row(
            rank,
            candidate,
            optimization_info,
            source="search_hall",
            duplicate_seed=duplicate_seed,
        )
        candidate_rows.append(row)

        if duplicate_seed:
            seed_count += 1
            variants = _reranker_attr("_generate_seed_variants", _ensemble._generate_seed_variants)(
                candidate.expression,
                feature_space,
                mining_config,
                max_variants=max_seed_variants,
            )
            seed_variant_generated_count += len(variants)
            for variant_expr, variant_operator in variants:
                variant_hash = _task_manager_ast_hash(variant_expr)
                if (
                    variant_hash in existing_expression_hashes
                    or variant_hash == task_manager_expression_hash
                ):
                    seed_variant_duplicate_skipped_count += 1
                    continue
                scored = _reranker_attr("score_candidate", score_candidate)(
                    variant_expr, train_panel, valid_panel, mining_config
                )
                if scored is None:
                    continue
                seed_variant_scored_count += 1
                variant_rank = next_variant_rank
                next_variant_rank += 1
                variant_row, variant_passed, variant_sort_key = build_row(
                    variant_rank,
                    scored,
                    {"attempted": False, "optimized": False, "reason": "seed_variant"},
                    source="seed_variant",
                    duplicate_seed=False,
                    seed_rank=rank,
                    seed_expression=candidate.expression.to_string(),
                    seed_expression_hash=task_manager_expression_hash,
                    variant_operator=variant_operator,
                )
                candidate_rows.append(variant_row)
                if variant_passed:
                    seed_variant_lightweight_pass_count += 1
                    if (
                        best_seed_variant_score is None
                        or scored.score > best_seed_variant_score
                    ):
                        best_seed_variant_score = float(scored.score)
                        best_seed_variant_rank = int(variant_rank)
                    _reranker_attr("_add_qd_candidate", _ensemble._add_qd_candidate)(
                        qd_archive,
                        str(variant_row["qd_bucket_key"]),
                        (variant_sort_key, variant_row, scored, int(variant_rank)),
                    )
            continue

        if passed:
            _reranker_attr("_add_qd_candidate", _ensemble._add_qd_candidate)(
                qd_archive,
                str(row["qd_bucket_key"]),
                (sort_key, row, candidate, int(rank)),
            )

    # Lever 3: revive seeded-QD diversity for the size-excluded regime by spinning
    # variants around the run's own top elites (not just exact rediscoveries),
    # enriching the pool the ensemble builder draws members from. No-op unless
    # post_rerank.ensemble.diversify_elites.enabled is set.
    elite_diversify_summary = _reranker_attr("_maybe_diversify_elites", _ensemble._maybe_diversify_elites)(
        candidate_rows=candidate_rows,
        qd_archive=qd_archive,
        train_panel=train_panel,
        valid_panel=valid_panel,
        valid_rerank_config=valid_rerank_config,
        feature_space=feature_space,
        mining_config=mining_config,
        rerank_config=rerank_config,
        build_row=build_row,
        existing_expression_hashes=existing_expression_hashes,
        start_rank=next_variant_rank,
    )
    next_variant_rank = int(elite_diversify_summary["next_rank"])

    _reranker_attr("_maybe_add_ensemble_candidate", _ensemble._maybe_add_ensemble_candidate)(
        candidate_rows=candidate_rows,
        qd_archive=qd_archive,
        oos_panel=selection_panel,
        valid_panel=valid_panel,
        valid_rerank_config=valid_rerank_config,
        rerank_config=rerank_config,
        feature_space=feature_space,
        build_row=build_row,
        ensemble_rank=next_variant_rank,
    )

    qd_ranks = {int(item[3]) for item in qd_archive.values()}
    for row in candidate_rows:
        rank = int(row.get("rank") or 0)
        qd_gate_passed = rank in qd_ranks and not bool(row.get("duplicate_seed", False))
        row["qd_gate_passed"] = bool(qd_gate_passed)
        if (
            row.get("dual_gate_passed")
            and not qd_gate_passed
            and not row.get("duplicate_seed")
        ):
            row["excluded_from_full_analysis_reason"] = "qd_bucket_not_elite"

    lightweight_passes = sorted(
        qd_archive.values(), key=lambda item: item[0], reverse=True
    )
    periods_list = [int(period) for period in rerank_config.get("periods", [1, 5, 10])]
    pbo_pool_candidates = [
        (int(rank), candidate)
        for _, row, candidate, rank in lightweight_passes
        if bool(row.get("lightweight_primary_gate_passed"))
        and bool((row.get("portfolio_gate") or {}).get("passed", True))
        and not bool(row.get("duplicate_seed", False))
    ]
    pbo_best_period = (
        lightweight_passes[0][1].get("best_gate_period") if lightweight_passes else None
    )
    pbo_summary = _reranker_attr("_compute_pbo_summary", _pbo._compute_pbo_summary)(
        pbo_pool_candidates=pbo_pool_candidates,
        train_panel=train_panel,
        selection_panel=selection_panel,
        rerank_config=rerank_config,
        is_rerank_config=is_rerank_config,
        selected_best_period=pbo_best_period,
        periods_list=periods_list,
    )
    full_analysis_attempts = 0
    for _, row, candidate, rank in lightweight_passes[:max_full_analysis_attempts]:
        pit_guardrail = verify_symbolic_candidate_pit_guardrail(
            candidate.expression,
            feature_space,
            context=analysis_context,
            config=mining_config,
            panel=valid_panel,
            raise_on_failure=False,
        )
        row["pit_guardrail"] = pit_guardrail
        if not pit_guardrail.get("passed", False):
            warnings = list(row.get("warnings", []))
            warnings.append("pit_scale_invariance_failed")
            row["warnings"] = warnings
            row["full_analysis_attempted"] = False
            row["framework_smoke_passed"] = False
            row["dual_gate_passed"] = False
            row["analysis"] = {
                "ok": False,
                "skipped": True,
                "reason": "pit_scale_invariance_failed",
            }
            continue

        full_analysis_attempts += 1
        factor_path = _candidate_factor_path(factor_dir, run_id, rank)
        row["analysis"] = {"ok": False, "skipped": True, "reason": "not_started"}
        row["full_analysis_attempted"] = True
        _reranker_attr("compile_factor_file", compile_factor_file)(candidate, mining_config, feature_space, factor_path)
        import_result = _reranker_attr("import_smoke_check", import_smoke_check)(factor_path)
        factor_name = (
            import_result["classes"][0]
            if import_result.get("ok") and import_result.get("classes")
            else factor_path.stem
        )
        row["factor_name"] = factor_name
        row["factor_file"] = str(factor_path.resolve())
        row["import"] = import_result
        warnings = list(row.get("warnings", []))

        if import_result.get("ok"):
            analysis_result = _reranker_attr("run_analysis_smoke", run_analysis_smoke)(
                factor_path, smoke_analysis_config_path, timeout_sec=timeout_sec
            )
        else:
            analysis_result = {
                "ok": False,
                "exit_code": None,
                "command": [],
                "stdout_tail": "",
                "stderr_tail": "import smoke failed",
            }
            warnings.append("candidate import failed")
        row["analysis"] = analysis_result
        row["analysis_smoke"] = smoke_analysis
        row["framework_smoke_passed"] = bool(analysis_result.get("ok"))
        if not analysis_result.get("ok"):
            warnings.append("candidate analysis failed")

        row["warnings"] = warnings
        passed = bool(
            analysis_result.get("ok")
            and row.get("lightweight_primary_gate_passed", False)
            and row.get("portfolio_gate", {}).get("passed", True)
        )
        row["dual_gate_passed"] = bool(passed)
        if passed:
            selected_row = row
            selected_candidate = candidate
            selected_factor_path = factor_path
            break

    dual_gate_passed = selected_candidate is not None
    if selected_candidate is None:
        selected_candidate = search_result.best
    selected_pit_guardrail = (
        selected_row["pit_guardrail"]
        if selected_row is not None and "pit_guardrail" in selected_row
        else verify_symbolic_candidate_pit_guardrail(
            selected_candidate.expression,
            feature_space,
            context=analysis_context,
            config=mining_config,
            panel=valid_panel,
            raise_on_failure=False,
        )
    )

    def output_order(
        row: Dict[str, Any],
    ) -> tuple[int, float, float, float, float, int]:
        rank = int(row.get("rank") or 0)
        sort_key = (
            row.get("selection_sort_key")
            if isinstance(row.get("selection_sort_key"), list)
            else []
        )
        values = (
            [float(value) for value in sort_key[:4]]
            if len(sort_key) >= 4
            else [-1.0e18] * 4
        )
        if bool(row.get("qd_gate_passed")):
            group = 0
        elif bool(row.get("duplicate_seed")):
            group = 1
        else:
            group = 2
        return (group, -values[0], -values[1], -values[2], -values[3], rank)

    candidate_rows = sorted(candidate_rows, key=output_order)
    quality_gate_failure_reason = (
        ""
        if dual_gate_passed
        else _reranker_attr("_quality_gate_failure_reason", _gates._quality_gate_failure_reason)(
            candidate_rows=candidate_rows,
            qd_bucket_count=len(qd_archive),
            seed_variant_lightweight_pass_count=seed_variant_lightweight_pass_count,
            rerank_config=rerank_config,
        )
    )

    # --- Selection-window metrics of the selected candidate ---
    selected_selection_metrics = (selected_row or {}).get(
        "lightweight_period_metrics"
    ) or {}
    selected_best_period = (selected_row or {}).get("best_gate_period")

    # --- Selection-window metrics for the config-search objective ---
    # The outer Optuna loop must optimise a window the holdout never gates, so
    # the *selected* candidate's selection-window metrics are surfaced under
    # the legacy ``selected_valid_*`` keys. With selection running on the valid
    # panel these come straight from the selected row; the fallback evaluation
    # covers the dual-gate-fail path (``selected_row`` is None and
    # ``selected_candidate`` is ``search_result.best``).
    # ``selected_valid_rank_ic_reason`` is always set so a None value is
    # explainable rather than silent.
    selected_valid_rank_ic: float | None = None
    selected_valid_rank_ic_t: float | None = None
    selected_valid_rank_ic_reason = ""
    valid_best_period = selected_best_period
    if valid_best_period is None:
        gate_period = rerank_config.get("gate_period")
        valid_best_period = (
            int(gate_period)
            if gate_period is not None
            else (periods_list[0] if periods_list else None)
        )
    selected_valid_metrics: dict[str, Any] = dict(selected_selection_metrics)
    if not selected_valid_metrics:
        if selected_candidate is None:
            selected_valid_rank_ic_reason = "no_selected_candidate"
        elif selection_panel is None or selection_panel.empty:
            selected_valid_rank_ic_reason = "valid_panel_empty"
        else:
            valid_lightweight = _reranker_attr("_evaluate_candidate_lightweight", _gates._evaluate_candidate_lightweight)(
                selected_candidate, selection_panel, rerank_config
            )
            if valid_lightweight.get("ok"):
                selected_valid_metrics = valid_lightweight["period_metrics"]
                selected_selection_metrics = selected_valid_metrics
            else:
                selected_valid_rank_ic_reason = str(
                    valid_lightweight.get("fail_reason") or "valid_lightweight_failed"
                )
    if selected_valid_metrics:
        selected_valid_rank_ic = _reranker_attr("_selected_period_rank_ic", _metrics._selected_period_rank_ic)(
            selected_valid_metrics, valid_best_period
        )
        selected_valid_rank_ic_t = _reranker_attr("_selected_period_tstat", _metrics._selected_period_tstat)(
            selected_valid_metrics, valid_best_period
        )
        if selected_valid_rank_ic is None:
            selected_valid_rank_ic_reason = "valid_rank_ic_unavailable_for_period"

    # --- Holdout single-look confirmation + deflated-t multiplicity ---
    # The holdout is consumed exactly once, here, for the dual-gate survivor.
    # The deflated-t hurdle prices the campaign's cumulative number of such
    # confirmation looks (injected by the orchestrator), NOT per-run expression
    # breadth -- selection breadth is absorbed by the selection window.
    holdout_confirm = _reranker_attr("_evaluate_holdout_confirm", _pbo._evaluate_holdout_confirm)(
        selected_candidate,
        holdout_panel,
        rerank_config,
        dual_gate_passed=dual_gate_passed,
        gate_period=int(valid_best_period) if valid_best_period is not None else None,
    )
    selected_oos_rank_ic_t = _reranker_attr("_selected_period_tstat", _metrics._selected_period_tstat)(
        holdout_confirm.get("period_metrics") or {}, holdout_confirm.get("period")
    )
    multiplicity_correction = str(rerank_config.get("multiplicity_correction", "off"))
    min_rank_ic_t = float(rerank_config.get("min_rank_ic_t", 0.0))
    n_trials = _reranker_attr("_resolve_effective_trials", _metrics._resolve_effective_trials)(rerank_config)
    holdout_confirm["looks"] = int(n_trials)
    if multiplicity_correction == "deflated":
        hurdle_t = _reranker_attr("_deflated_t_hurdle", _metrics._deflated_t_hurdle)(n_trials)
    elif multiplicity_correction == "fixed_t":
        hurdle_t = min_rank_ic_t
    else:
        hurdle_t = None
    ic_significance_would_block = bool(
        hurdle_t is not None
        and selected_oos_rank_ic_t is not None
        and selected_oos_rank_ic_t < hurdle_t
    )
    multiplicity_summary = {
        "correction": multiplicity_correction,
        "mode": str(rerank_config.get("multiplicity_mode", "observe")),
        "tstat_method": str(rerank_config.get("tstat_method", "newey_west")),
        "min_rank_ic_t": min_rank_ic_t,
        "effective_trials": int(n_trials),
        "trials_source": "holdout_confirm_looks",
        "selected_rank_ic_t": selected_oos_rank_ic_t,
        "hurdle_t": hurdle_t,
        "would_block": ic_significance_would_block,
        "available": bool(hurdle_t is not None and selected_oos_rank_ic_t is not None),
    }

    summary = {
        "enabled": True,
        "novelty_context": {
            "loaded": True,
            "path": str(novelty_context.get("path") or ""),
            "existing_expression_hash_count": int(len(existing_expression_hashes)),
            "hash_type": str(
                novelty_context.get("hash_type") or "task_manager_ast_hash"
            ),
        },
        "seeded_qd_enabled": True,
        "max_seed_variants": int(max_seed_variants),
        "seed_count": int(seed_count),
        "seed_variant_generated_count": int(seed_variant_generated_count),
        "seed_variant_scored_count": int(seed_variant_scored_count),
        "seed_variant_lightweight_pass_count": int(seed_variant_lightweight_pass_count),
        "seed_variant_duplicate_skipped_count": int(
            seed_variant_duplicate_skipped_count
        ),
        "diversify_elites_enabled": bool(
            (rerank_config.get("ensemble", {}) or {})
            .get("diversify_elites", {})
            .get("enabled", False)
        ),
        "elite_variant_generated_count": int(elite_diversify_summary["generated"]),
        "elite_variant_scored_count": int(elite_diversify_summary["scored"]),
        "elite_variant_passed_count": int(elite_diversify_summary["passed"]),
        "qd_bucket_count": int(len(qd_archive)),
        "best_seed_variant_score": best_seed_variant_score,
        "best_seed_variant_rank": best_seed_variant_rank,
        "top_k": int(top_k),
        "required": bool(rerank_config.get("required", False)),
        "validation_start": validation_start,
        "validation_end": validation_end,
        "periods": [int(period) for period in rerank_config.get("periods", [1, 5, 10])],
        "thresholds": {
            "min_rank_ic_mean": float(rerank_config.get("min_rank_ic_mean", 0.08)),
            "min_valid_rank_ic_t": float(rerank_config.get("min_valid_rank_ic_t", 0.0)),
            "min_top_quantile_excess_return": float(
                rerank_config.get("min_top_quantile_excess_return", 0.0)
            ),
            "min_top_quantile_excess_t": float(
                rerank_config.get("min_top_quantile_excess_t", 0.0)
            ),
        },
        "lightweight_enabled": True,
        "analysis_smoke": smoke_analysis,
        "full_analysis_attempts": int(full_analysis_attempts),
        "max_full_analysis_attempts": int(max_full_analysis_attempts),
        "dual_gate_passed": bool(dual_gate_passed),
        "selected_reason": "dual_gate_best_validation_candidate"
        if dual_gate_passed
        else "fallback_search_best_no_dual_gate_pass",
        "quality_gate_failure_reason": quality_gate_failure_reason,
        "selected_rank": selected_row["rank"] if selected_row else None,
        "selected_factor_file": str(selected_factor_path.resolve())
        if selected_factor_path
        else "",
        "selected_from_seed_variant": bool(
            selected_row and selected_row.get("source") == "seed_variant"
        ),
        "selected_candidate": _candidate_payload(selected_candidate),
        "pit_guardrail": selected_pit_guardrail,
        "search_best": _candidate_payload(search_result.best),
        "candidates": candidate_rows,
        "selected_is_period_metrics": (selected_row or {}).get("is_period_metrics")
        or {},
        # Selection-window (e.g. 2024) metrics of the selected candidate: the
        # denominator side of the selection->confirm decay gate.
        "selected_selection_period_metrics": selected_selection_metrics,
        # Holdout-confirm (e.g. 2025) metrics: single-look confirmation of the
        # selected candidate; the numerator side of the decay gate and the
        # source of the deflated-t significance check.
        "selected_oos_period_metrics": holdout_confirm.get("period_metrics") or {},
        "selected_best_period": (selected_row or {}).get("best_gate_period"),
        "selected_portfolio_gate": (selected_row or {}).get("portfolio_gate") or {},
        "selected_oos_rank_ic_t": selected_oos_rank_ic_t,
        "selected_valid_rank_ic": selected_valid_rank_ic,
        "selected_valid_rank_ic_t": selected_valid_rank_ic_t,
        "selected_valid_rank_ic_reason": selected_valid_rank_ic_reason,
        "multiplicity": multiplicity_summary,
        "pbo": pbo_summary,
        "holdout_confirm": holdout_confirm,
        "holdout_evaluated": bool(holdout_confirm.get("evaluated", False)),
    }
    _reranker_attr("write_json", write_json)(run_root / "rerank_summary.json", summary)
    return PostRerankResult(
        selected_candidate=selected_candidate,
        selected_factor_path=selected_factor_path,
        dual_gate_passed=dual_gate_passed,
        summary=summary,
    )


def materialize_selected_factor(
    selected_factor_path: Path | None,
    selected_candidate: SearchCandidate,
    mining_config: dict,
    feature_space: FeatureSpace,
    factor_path: Path,
    generated_copy_path: Path,
) -> None:
    if selected_factor_path is not None and selected_factor_path.exists():
        shutil.copyfile(selected_factor_path, factor_path)
    else:
        _reranker_attr("compile_factor_file", compile_factor_file)(
            selected_candidate, mining_config, feature_space, factor_path
        )
    shutil.copyfile(factor_path, generated_copy_path)
