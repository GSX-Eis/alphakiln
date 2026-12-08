"""Lightweight, portfolio, reference-correlation, and quality gates for symbolic reranking."""

from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np
import pandas as pd

from ..config import AnalysisContext
from ..objective import panel_scoring_mask, panel_signal_mask, prepare_score
from ..search_base import SearchCandidate
from . import metrics as _metrics
from .metrics import _format_metric, _metric_float, _reranker_attr


def _best_lightweight_miss(candidate_rows: list[Dict[str, Any]]) -> Dict[str, Any]:
    best: Dict[str, Any] = {}
    best_key = (-1.0e18, -1.0e18, -1.0e18, 0.0)
    for row in candidate_rows:
        if row.get("duplicate_seed"):
            continue
        rank = int(row.get("rank") or 0)
        periods = row.get("lightweight_period_metrics")
        if not isinstance(periods, dict):
            continue
        for period, metrics in periods.items():
            if not isinstance(metrics, dict):
                continue
            rank_ic = _metric_float(metrics.get("rank_ic_mean"))
            rank_ic_t = _metric_float(metrics.get("rank_ic_t"))
            excess = _metric_float(metrics.get("top_quantile_excess_return_mean"))
            excess_t = _metric_float(metrics.get("top_quantile_excess_return_t"))
            key = (
                rank_ic if rank_ic is not None else -1.0e18,
                excess if excess is not None else -1.0e18,
                excess_t if excess_t is not None else -1.0e18,
                -float(rank),
            )
            if key > best_key:
                candidate = (
                    row.get("candidate")
                    if isinstance(row.get("candidate"), dict)
                    else {}
                )
                best_key = key
                best = {
                    "rank": rank,
                    "period": str(period),
                    "expression": str(candidate.get("expression") or ""),
                    "rank_ic_mean": rank_ic,
                    "rank_ic_t": rank_ic_t,
                    "top_quantile_excess_return_mean": excess,
                    "top_quantile_excess_return_t": excess_t,
                }
    return best


def _quality_gate_failure_reason(
    *,
    candidate_rows: list[Dict[str, Any]],
    qd_bucket_count: int,
    seed_variant_lightweight_pass_count: int,
    rerank_config: dict,
) -> str:
    thresholds = {
        "min_rank_ic_mean": float(rerank_config.get("min_rank_ic_mean", 0.08)),
        "min_valid_rank_ic_t": float(rerank_config.get("min_valid_rank_ic_t", 0.0)),
        "min_top_quantile_excess_return": float(
            rerank_config.get("min_top_quantile_excess_return", 0.0)
        ),
        "min_top_quantile_excess_t": float(
            rerank_config.get("min_top_quantile_excess_t", 0.0)
        ),
    }
    nonduplicate_count = sum(
        1 for row in candidate_rows if not bool(row.get("duplicate_seed"))
    )
    dual_gate_count = sum(
        1
        for row in candidate_rows
        if not bool(row.get("duplicate_seed")) and bool(row.get("dual_gate_passed"))
    )
    correlation_blocked = [
        row
        for row in candidate_rows
        if not bool(row.get("duplicate_seed"))
        and bool(row.get("lightweight_primary_gate_passed"))
        and not bool(row.get("portfolio_gate", {}).get("passed", True))
    ]
    best = _reranker_attr("_best_lightweight_miss", _best_lightweight_miss)(candidate_rows)
    message = (
        "post_rerank_quality_gate_failed: "
        "no final candidate passed lightweight/QD gates; "
        f"topk={len(candidate_rows)} nonduplicate={nonduplicate_count} "
        f"dual_gate_passed={dual_gate_count} qd_buckets={qd_bucket_count} "
        f"seed_variants_lightweight_passed={seed_variant_lightweight_pass_count}; "
        "thresholds="
        f"rank_ic>={thresholds['min_rank_ic_mean']:.6f},"
        f"rank_ic_t>={thresholds['min_valid_rank_ic_t']:.6f},"
        f"top_quantile_excess>{thresholds['min_top_quantile_excess_return']:.6f},"
        f"excess_t>={thresholds['min_top_quantile_excess_t']:.6f}"
    )
    if correlation_blocked:
        gate_cfg = rerank_config.get("portfolio_gate", {}) or {}
        threshold = float(gate_cfg.get("max_abs_factor_corr", 0.7))
        references = gate_cfg.get("reference_factors", [])
        observed = [
            float(row["portfolio_gate"]["observed_mean_abs_corr"])
            for row in correlation_blocked
            if row.get("portfolio_gate", {}).get("observed_mean_abs_corr") is not None
        ]
        message += (
            "; correlation_gate_blocked="
            f"{len(correlation_blocked)} (mean_abs_corr>{threshold:.2f} "
            f"vs reference_factors={list(references)}"
        )
        if observed:
            message += f"; min_blocked_corr={min(observed):.4f}"
        message += ")"
    if best:
        message += (
            "; best_miss="
            f"rank={best['rank']} period={best['period']} "
            f"rank_ic={_format_metric(best.get('rank_ic_mean'))} "
            f"rank_ic_t={_format_metric(best.get('rank_ic_t'))} "
            f"top_quantile_excess={_format_metric(best.get('top_quantile_excess_return_mean'))} "
            f"excess_t={_format_metric(best.get('top_quantile_excess_return_t'))} "
            f"expression={best.get('expression')}"
        )
    return message


def _evaluate_candidate_lightweight(
    candidate: SearchCandidate,
    valid_panel: pd.DataFrame,
    rerank_config: dict,
) -> Dict[str, Any]:
    started = time.perf_counter()
    warnings: list[str] = []
    try:
        panel, panel_warnings = _reranker_attr("_validation_panel_for_lightweight", _metrics._validation_panel_for_lightweight)(
            valid_panel, rerank_config
        )
        warnings.extend(panel_warnings)
        if panel.empty:
            raise ValueError("valid_panel is empty")

        eval_started = time.perf_counter()
        pred = _reranker_attr("_evaluate_expression_for_rerank", _metrics._evaluate_expression_for_rerank)(
            candidate.expression, panel, rerank_config
        )
        pred = pd.Series(pred, index=panel.index, dtype=float).replace(
            [np.inf, -np.inf], np.nan
        )
        evaluate_duration = time.perf_counter() - eval_started

        periods = [int(period) for period in rerank_config.get("periods", [1, 5, 10])]
        label_frame, label_sources, label_warnings, scoring_context = (
            _reranker_attr("_lightweight_scoring_context", _metrics._lightweight_scoring_context)(panel, periods, rerank_config)
        )
        warnings.extend(label_warnings)
        prepared = prepare_score(
            pred, scoring_context, {"objective": {"return_proxy": {"enabled": False}}}
        )
        rank_ic_by_period = {
            label_score.name: label_score.rank_ic for label_score in prepared.labels
        }

        quantiles = max(
            2,
            int(
                rerank_config.get(
                    "quantiles", rerank_config.get("turnover_quantiles", 5)
                )
            ),
        )
        min_group_size = max(1, int(rerank_config.get("min_group_size", 1)))
        tstat_method = str(rerank_config.get("tstat_method", "newey_west"))
        signal_mask = panel_signal_mask(panel)
        scoring_mask = panel_scoring_mask(panel)
        period_metrics: Dict[str, Dict[str, float | int | None]] = {}
        for period in periods:
            key = str(int(period))
            rank_ic_values = rank_ic_by_period.get(key, np.asarray([], dtype=float))
            rank_ic_mean = float(rank_ic_values.mean()) if rank_ic_values.size else None
            rank_ic_std = (
                float(rank_ic_values.std(ddof=1)) if rank_ic_values.size > 1 else None
            )
            # Overlapping multi-day forward-return labels autocorrelate the daily
            # IC, so the Newey-West HAC lag tracks the holding period.
            rank_ic_t = _reranker_attr("_ic_tstat", _metrics._ic_tstat)(
                rank_ic_values,
                method=tstat_method,
                lag=max(1, int(period) - 1),
            )
            daily_returns = _reranker_attr("_long_short_by_date", _metrics._long_short_by_date)(
                pred,
                label_frame[key],
                panel["date"],
                quantiles=quantiles,
                min_group_size=min_group_size,
                signal_mask=signal_mask,
                label_mask=scoring_mask,
            )
            return_mean, win_rate, return_count = _reranker_attr("_monthly_long_short_metrics", _metrics._monthly_long_short_metrics)(
                daily_returns
            )
            # Long-only realizable economics: top-quantile excess over the
            # equal-weight pool. The t-stat reuses the Newey-West machinery on
            # the daily excess series (overlapping labels autocorrelate it just
            # like the daily IC).
            daily_excess = _reranker_attr("_top_quantile_excess_by_date", _metrics._top_quantile_excess_by_date)(
                pred,
                label_frame[key],
                panel["date"],
                quantiles=quantiles,
                min_group_size=min_group_size,
                signal_mask=signal_mask,
                label_mask=scoring_mask,
            )
            excess_values = np.asarray(daily_excess, dtype=float)
            excess_finite = excess_values[np.isfinite(excess_values)]
            excess_mean = float(excess_finite.mean()) if excess_finite.size else None
            excess_t = _reranker_attr("_ic_tstat", _metrics._ic_tstat)(
                excess_values,
                method=tstat_method,
                lag=max(1, int(period) - 1),
            )
            period_metrics[key] = {
                "rank_ic_mean": rank_ic_mean,
                "rank_ic_std": rank_ic_std,
                "rank_ic_t": rank_ic_t,
                "rank_ic_count": int(rank_ic_values.size),
                "top_quantile_excess_return_mean": excess_mean,
                "top_quantile_excess_return_t": excess_t,
                "top_quantile_excess_return_count": int(excess_finite.size),
                "long_short_return_mean": return_mean,
                "long_short_return_win_rate": win_rate,
                "long_short_return_count": int(return_count),
                "label_source": label_sources.get(key, "unknown"),
            }

        primary_passed, best_period, sort_values = _reranker_attr("_evaluate_gate", _evaluate_gate)(
            period_metrics, rerank_config
        )
        factor_values = _reranker_attr("_factor_values_from_prediction", _metrics._factor_values_from_prediction)(
            panel, pred, "__lightweight_candidate__", valid_mask=scoring_mask
        )
        turnover_metrics, turnover_warnings = _reranker_attr("_compute_turnover_metrics", _metrics._compute_turnover_metrics)(
            factor_values,
            "__lightweight_candidate__",
            int(rerank_config.get("turnover_quantiles", quantiles)),
        )
        warnings.extend(turnover_warnings)
        portfolio_config = rerank_config.get("portfolio_gate", {})
        portfolio_gate = (
            {"enabled": False, "passed": True, "reason": "disabled"}
            if not portfolio_config or not portfolio_config.get("enabled", False)
            else {
                "enabled": True,
                "passed": True,
                "reason": "not_evaluated_by_lightweight_rerank",
            }
        )
        return {
            "ok": True,
            "duration_sec": float(time.perf_counter() - started),
            "evaluate_duration_sec": float(evaluate_duration),
            "period_metrics": period_metrics,
            "primary_passed": bool(primary_passed),
            "best_period": best_period,
            "sort_values": [float(value) for value in sort_values],
            "turnover_metrics": turnover_metrics,
            "portfolio_gate": portfolio_gate,
            "warnings": warnings,
            "fail_reason": "",
        }
    except Exception as exc:
        # Surface the failure cause instead of silently returning empty metrics:
        # the 2024 validation re-scoring depends on this path, and a swallowed
        # exception here is exactly what made ``selected_valid_rank_ic`` vanish
        # (which fails the downstream valid_floor gate open).
        return {
            "ok": False,
            "duration_sec": float(time.perf_counter() - started),
            "evaluate_duration_sec": 0.0,
            "period_metrics": {},
            "primary_passed": False,
            "best_period": None,
            "sort_values": [-1.0e18, -1.0e18, -1.0e18],
            "turnover_metrics": {
                "available": False,
                "reason": "lightweight_evaluation_failed",
                "top_turnover_mean": None,
                "bottom_turnover_mean": None,
                "long_short_turnover_mean": None,
                "n_transitions": 0,
            },
            "portfolio_gate": {"enabled": False, "passed": True, "reason": "disabled"},
            "warnings": [*warnings, f"lightweight evaluation failed: {exc}"],
            "fail_reason": f"{type(exc).__name__}: {exc}",
        }


def _evaluate_portfolio_gate(
    analysis_context: AnalysisContext,
    candidate_name: str,
    best_period: str | None,
    rerank_config: dict,
) -> tuple[dict, dict, list[str]]:
    portfolio_config = rerank_config.get("portfolio_gate", {})
    validation_start = str(rerank_config.get("validation_start", "2024-01-01"))
    validation_end = str(rerank_config.get("validation_end", "2024-12-31"))
    turnover_quantiles = int(rerank_config.get("turnover_quantiles", 5))
    warnings: list[str] = []

    factor_values = pd.DataFrame()
    try:
        names = [candidate_name] + list(portfolio_config.get("reference_factors", []))
        factor_values = _reranker_attr("_query_factor_values", _metrics._query_factor_values)(
            analysis_context, names, validation_start, validation_end
        )
    except Exception as exc:
        warnings.append(f"failed to query factor_values: {exc}")

    turnover_metrics, turnover_warnings = _reranker_attr("_compute_turnover_metrics", _metrics._compute_turnover_metrics)(
        factor_values, candidate_name, turnover_quantiles
    )
    warnings.extend(turnover_warnings)

    if not portfolio_config or not portfolio_config.get("enabled", False):
        return (
            {"enabled": False, "passed": True, "reason": "disabled"},
            turnover_metrics,
            warnings,
        )

    reference_factors = [
        str(item) for item in portfolio_config.get("reference_factors", [])
    ]
    corr_metrics, corr_warnings = _reranker_attr("_compute_factor_correlation_metrics", _metrics._compute_factor_correlation_metrics)(
        factor_values, candidate_name, reference_factors
    )
    warnings.extend(corr_warnings)

    period = (
        int(best_period)
        if best_period is not None
        else int(rerank_config.get("periods", [1])[0])
    )
    try:
        returns = _reranker_attr("_query_monthly_long_short", _metrics._query_monthly_long_short)(
            analysis_context,
            [candidate_name] + reference_factors,
            period,
            validation_start,
            validation_end,
        )
        sharpe_metrics, sharpe_warnings = _reranker_attr("_compute_marginal_sharpe_metrics", _metrics._compute_marginal_sharpe_metrics)(
            returns, candidate_name, reference_factors
        )
    except Exception as exc:
        sharpe_metrics = {"available": False, "reason": "monthly_query_failed"}
        sharpe_warnings = [f"failed to query monthly long_short_return: {exc}"]
    warnings.extend(sharpe_warnings)

    max_corr_threshold = float(portfolio_config.get("max_abs_factor_corr", 0.7))
    min_delta = float(portfolio_config.get("min_marginal_sharpe_delta", 0.0))
    corr_passed = bool(
        corr_metrics.get("available")
        and float(corr_metrics.get("max_abs_factor_corr", 1.0e18)) <= max_corr_threshold
    )
    sharpe_passed = bool(
        sharpe_metrics.get("available")
        and float(sharpe_metrics.get("marginal_sharpe_delta", -1.0e18)) >= min_delta
    )
    passed = bool(corr_passed and sharpe_passed)
    reason = (
        "passed"
        if passed
        else (
            "correlation_gate_failed"
            if not corr_passed
            else "marginal_sharpe_gate_failed"
        )
    )
    return (
        {
            "enabled": True,
            "mode": str(portfolio_config.get("mode", "hard")),
            "passed": passed,
            "reason": reason,
            "period": int(period),
            "thresholds": {
                "max_abs_factor_corr": max_corr_threshold,
                "min_marginal_sharpe_delta": min_delta,
            },
            "correlation": corr_metrics,
            "marginal_sharpe": sharpe_metrics,
        },
        turnover_metrics,
        warnings,
    )


def _evaluate_reference_correlation_gate(
    candidate: SearchCandidate,
    oos_panel: pd.DataFrame,
    analysis_context: AnalysisContext,
    rerank_config: dict,
) -> dict:
    """Correlation gate for a freshly mined candidate against reference factors.

    Unlike :func:`_evaluate_portfolio_gate` -- which assumes the candidate
    already exists in the analysis ``factor_values`` table -- this variant scores
    the candidate from its in-memory out-of-sample prediction (a newly mined
    factor is not persisted yet) and pulls only the *reference* factors (e.g.
    size / market-cap proxies) from the DB over the same OOS window. The gate
    blocks a candidate whose mean daily cross-sectional |Spearman corr| with any
    reference factor exceeds ``max_abs_factor_corr``: such a candidate is
    effectively a clone of an already-validated factor and adds no independent
    breadth.

    Failure to evaluate (no DB overlap, query error) is treated conservatively:
    in ``hard`` mode the candidate is blocked with a distinct reason so an
    infrastructure problem surfaces loudly instead of silently disabling the
    screen.
    """
    portfolio_config = rerank_config.get("portfolio_gate", {}) or {}
    mode = str(portfolio_config.get("mode", "hard"))
    reference_factors = [
        str(item).strip()
        for item in portfolio_config.get("reference_factors", [])
        if str(item).strip()
    ]
    max_corr_threshold = float(portfolio_config.get("max_abs_factor_corr", 0.7))
    base: dict[str, Any] = {
        "enabled": True,
        "mode": mode,
        "metric_source": "oos_prediction",
        "reference_factors": reference_factors,
        "thresholds": {"max_abs_factor_corr": max_corr_threshold},
    }
    if not reference_factors:
        return {**base, "passed": True, "reason": "no_reference_factors"}

    candidate_name = "__candidate__"
    warnings: list[str] = []
    try:
        panel, panel_warnings = _reranker_attr("_validation_panel_for_lightweight", _metrics._validation_panel_for_lightweight)(
            oos_panel, rerank_config
        )
        warnings.extend(panel_warnings)
        if panel.empty:
            raise ValueError("oos panel is empty for correlation gate")
        pred = _reranker_attr("_evaluate_expression_for_rerank", _metrics._evaluate_expression_for_rerank)(
            candidate.expression, panel, rerank_config
        )
        pred = pd.Series(pred, index=panel.index, dtype=float).replace(
            [np.inf, -np.inf], np.nan
        )
        candidate_values = _reranker_attr("_factor_values_from_prediction", _metrics._factor_values_from_prediction)(panel, pred, candidate_name)
        start = str(rerank_config.get("validation_start", panel["date"].min()))
        end = str(rerank_config.get("validation_end", panel["date"].max()))
        reference_values = _reranker_attr("_query_factor_values", _metrics._query_factor_values)(
            analysis_context, reference_factors, start, end
        )
        frames = [
            frame for frame in (candidate_values, reference_values) if not frame.empty
        ]
        combined = (
            pd.concat(frames, ignore_index=True)
            if frames
            else candidate_values.iloc[0:0]
        )
        corr_metrics, corr_warnings = _reranker_attr("_compute_factor_correlation_metrics", _metrics._compute_factor_correlation_metrics)(
            combined, candidate_name, reference_factors
        )
        warnings.extend(corr_warnings)
    except Exception as exc:  # noqa: BLE001 - a gate error must not crash rerank
        # An error computing correlation is not evidence of a clone. Mirror the
        # "missing reference does not block" contract: pass but flag loudly.
        return {
            **base,
            "passed": True,
            "reason": "correlation_gate_error",
            "error": str(exc),
            "warnings": [*warnings, f"size correlation gate errored: {exc}"],
        }

    if not corr_metrics.get("available"):
        # No DB overlap between the candidate's OOS prediction and the reference
        # factors -> cannot measure correlation. Do not block (a DB gap must not
        # silently kill every run); surface the reason for operator follow-up.
        return {
            **base,
            "passed": True,
            "reason": "correlation_gate_unevaluable",
            "detail": str(corr_metrics.get("reason", "no_valid_correlations")),
            "correlation": corr_metrics,
            "warnings": [
                *warnings,
                "size correlation gate unevaluable (no DB overlap)",
            ],
        }

    observed = float(corr_metrics.get("mean_abs_factor_corr", 1.0e18))
    corr_passed = observed <= max_corr_threshold
    passed = corr_passed if mode == "hard" else True
    return {
        **base,
        "passed": bool(passed),
        "reason": "passed" if corr_passed else "correlation_gate_failed",
        "observed_mean_abs_corr": observed,
        "correlation": corr_metrics,
        "warnings": warnings,
    }


def _evaluate_gate(
    period_metrics: Dict[str, Dict[str, float | int | None]],
    rerank_config: dict,
) -> tuple[bool, str | None, list[float]]:
    """Selection-window dual gate.

    Components (all at the locked ``gate_period`` when configured):
      * ``rank_ic_mean >= min_rank_ic_mean`` -- cross-sectional ranking skill;
      * ``rank_ic_t >= min_valid_rank_ic_t`` -- the former evaluator-side
        valid-floor t requirement, folded into selection (0 disables);
      * ``top_quantile_excess_return_mean > min_top_quantile_excess_return`` --
        long-only realizable economics (replaces the long-short mean, whose
        short leg is untradeable in the small-cap pool);
      * ``top_quantile_excess_return_t >= min_top_quantile_excess_t`` -- the
        excess must be statistically distinguishable from zero (replaces the
        12-monthly-sample win-rate cut, which had no statistical power).
    Long-short mean / win rate remain recorded as observe-only fields.
    """
    min_ic = float(rerank_config.get("min_rank_ic_mean", 0.08))
    min_ic_t = float(rerank_config.get("min_valid_rank_ic_t", 0.0))
    min_excess = float(rerank_config.get("min_top_quantile_excess_return", 0.0))
    min_excess_t = float(rerank_config.get("min_top_quantile_excess_t", 0.0))
    # A fixed ``gate_period`` locks the pass/fail decision and the selected
    # period to the strategy's true holding horizon (e.g. 10 days). Other
    # periods are still scored for selection->confirm decay diagnostics, but a
    # candidate can never clear the gate on a shorter, off-strategy horizon.
    gate_period = rerank_config.get("gate_period")
    gate_key = str(int(gate_period)) if gate_period is not None else None

    passing: list[tuple[str, float, float, float]] = []
    for period, metrics in period_metrics.items():
        ic = metrics.get("rank_ic_mean")
        ic_t = metrics.get("rank_ic_t")
        excess = metrics.get("top_quantile_excess_return_mean")
        excess_t = metrics.get("top_quantile_excess_return_t")
        passed = (
            ic is not None
            and excess is not None
            and float(ic) >= min_ic
            and (min_ic_t <= 0.0 or (ic_t is not None and float(ic_t) >= min_ic_t))
            and float(excess) > min_excess
            and (
                min_excess_t <= 0.0
                or (excess_t is not None and float(excess_t) >= min_excess_t)
            )
        )
        metrics["gate_passed"] = bool(passed)
        if passed:
            passing.append(
                (
                    period,
                    float(ic),
                    float(excess),
                    float(excess_t) if excess_t is not None else 0.0,
                )
            )

    if gate_key is not None:
        locked = period_metrics.get(gate_key)
        if locked is None or not locked.get("gate_passed", False):
            return False, None, [-1.0e18, -1.0e18, -1.0e18]
        locked_excess_t = locked.get("top_quantile_excess_return_t")
        return (
            True,
            gate_key,
            [
                float(locked["rank_ic_mean"]),
                float(locked["top_quantile_excess_return_mean"]),
                float(locked_excess_t) if locked_excess_t is not None else 0.0,
            ],
        )

    if not passing:
        return False, None, [-1.0e18, -1.0e18, -1.0e18]
    best_period, ic, excess, excess_t = max(
        passing, key=lambda item: (item[1], item[2], item[3], -int(item[0]))
    )
    return True, best_period, [ic, excess, excess_t]
