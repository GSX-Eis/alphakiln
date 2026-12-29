"""CSCV probability of backtest overfitting (PBO) and holdout confirmation."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from ..data_loader import _CAUSAL_PREFIX_ATTR, attach_causal_prefix
from ..search_base import SearchCandidate
from . import gates as _gates
from . import metrics as _metrics
from .metrics import _metric_float, _reranker_attr


def _estimate_pbo(
    ic_by_candidate: dict[int, pd.Series],
    *,
    n_blocks: int,
    embargo: int,
    min_candidates: int,
    sign_by_candidate: dict[int, float] | None = None,
) -> dict:
    """Probability of Backtest Overfitting via Combinatorially-Symmetric CV.

    Builds a (dates x candidates) residualized-IC matrix, splits the dates into
    ``n_blocks`` contiguous time blocks, and for every balanced split of blocks
    into in-sample / out-of-sample halves picks the IS-best candidate and reads
    off its OOS relative rank ``w``. ``PBO`` is the fraction of splits whose
    logit ``ln(w/(1-w)) <= 0`` -- i.e. the IS winner lands below the OOS median,
    the signature of an overfit selection (Bailey/Borwein/Lopez de Prado/Zhu).

    A neighbor-aware embargo trims ``embargo`` rows from any OOS block edge
    adjacent to an IS block, preventing leakage through the overlapping
    multi-day return labels. Candidate series are sign-aligned (a consistently
    negative-IC factor is deployed negated) so the ranking compares factor
    quality, not sign. The deployment orientation must be fixed BEFORE the
    window the matrix spans: pass ``sign_by_candidate`` (sign of each
    candidate's selection-window IC, keyed like ``ic_by_candidate``). Columns
    without a usable provided sign fall back to the legacy full-window mean
    sign -- a mild peek that slightly understates PBO -- and are counted in
    ``sign_fallback_count``. Returns ``available=False`` with a ``reason`` when
    there are too few candidates or dates to form the splits.
    """
    result: dict[str, Any] = {
        "available": False,
        "value": None,
        "n_blocks": int(n_blocks),
        "embargo": int(embargo),
        "n_candidates": int(len(ic_by_candidate)),
        "n_combos": 0,
        "reason": "",
    }
    usable = {
        rank: series
        for rank, series in ic_by_candidate.items()
        if isinstance(series, pd.Series) and not series.empty
    }
    if len(usable) < int(min_candidates):
        result["reason"] = "insufficient_candidates"
        result["n_candidates"] = int(len(usable))
        return result

    matrix = pd.DataFrame(usable).sort_index().dropna(how="any")
    n_dates = int(matrix.shape[0])
    n_candidates = int(matrix.shape[1])
    result["n_candidates"] = n_candidates
    if n_candidates < int(min_candidates):
        result["reason"] = "insufficient_overlapping_candidates"
        return result

    # CSCV requires an even number of blocks to split into equal halves.
    s_blocks = int(n_blocks)
    if s_blocks % 2 == 1:
        s_blocks -= 1
    if s_blocks < 2:
        result["reason"] = "too_few_blocks"
        return result
    if n_dates < s_blocks * 2:
        result["reason"] = "insufficient_dates"
        return result

    values = matrix.to_numpy(dtype=float)
    # Sign-align each candidate so IS/OOS ranking reflects quality, not sign.
    # Preferred source: the caller-provided selection-window orientation (fixed
    # before this matrix's window). Fallback: full-window mean (legacy, peeks).
    fallback_signs = np.where(np.nanmean(values, axis=0) < 0.0, -1.0, 1.0)
    sign_fallback_count = 0
    if sign_by_candidate:
        resolved_signs = np.empty(n_candidates, dtype=float)
        for idx, column_rank in enumerate(matrix.columns):
            provided = sign_by_candidate.get(column_rank)
            if (
                provided is not None
                and np.isfinite(provided)
                and float(provided) != 0.0
            ):
                resolved_signs[idx] = 1.0 if float(provided) > 0.0 else -1.0
            else:
                resolved_signs[idx] = float(fallback_signs[idx])
                sign_fallback_count += 1
        signs = resolved_signs
    else:
        signs = fallback_signs
        sign_fallback_count = n_candidates
    result["sign_source"] = (
        "pre_window" if sign_by_candidate else "full_window_fallback"
    )
    result["sign_fallback_count"] = int(sign_fallback_count)
    values = values * signs

    block_positions = [
        np.asarray(part, dtype=np.int64)
        for part in np.array_split(np.arange(n_dates), s_blocks)
    ]
    embargo_rows = max(0, int(embargo))
    half = s_blocks // 2
    logits: list[float] = []
    for is_blocks in combinations(range(s_blocks), half):
        is_set = set(is_blocks)
        is_rows = np.concatenate([block_positions[i] for i in is_set])
        oos_rows_parts: list[np.ndarray] = []
        for j in range(s_blocks):
            if j in is_set:
                continue
            rows = block_positions[j]
            if embargo_rows and rows.size:
                start = embargo_rows if (j - 1) in is_set else 0
                stop = (
                    max(start, rows.size - embargo_rows)
                    if (j + 1) in is_set
                    else rows.size
                )
                rows = rows[start:stop]
            if rows.size:
                oos_rows_parts.append(rows)
        if not oos_rows_parts:
            continue
        oos_rows = np.concatenate(oos_rows_parts)
        is_perf = np.nanmean(values[is_rows, :], axis=0)
        oos_perf = np.nanmean(values[oos_rows, :], axis=0)
        if not np.any(np.isfinite(is_perf)) or not np.any(np.isfinite(oos_perf)):
            continue
        best = int(np.nanargmax(is_perf))
        ranks = pd.Series(oos_perf).rank(method="average").to_numpy()
        relative_rank = float(ranks[best] / (n_candidates + 1))
        relative_rank = min(max(relative_rank, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(relative_rank / (1.0 - relative_rank)))

    if not logits:
        result["reason"] = "no_valid_splits"
        return result
    logit_array = np.asarray(logits, dtype=float)
    result.update(
        {
            "available": True,
            "value": float(np.mean(logit_array <= 0.0)),
            "n_combos": int(logit_array.size),
            "blocks_used": int(s_blocks),
            "n_dates": n_dates,
            "reason": "ok",
        }
    )
    return result


def _compute_pbo_summary(
    *,
    pbo_pool_candidates: list[tuple[int, SearchCandidate]],
    train_panel: pd.DataFrame,
    selection_panel: pd.DataFrame,
    rerank_config: dict,
    is_rerank_config: dict,
    selected_best_period: Any,
    periods_list: list[int],
) -> dict[str, Any]:
    pbo_config = rerank_config.get("pbo", {}) or {}
    pbo_summary: dict[str, Any] = {"enabled": bool(pbo_config.get("enabled", False))}
    if not pbo_config.get("enabled", False):
        pbo_summary.update({"available": False, "value": None, "reason": "disabled"})
        return pbo_summary

    pbo_period = (
        int(selected_best_period)
        if selected_best_period is not None
        else (periods_list[0] if periods_list else 1)
    )
    ic_by_candidate: dict[int, pd.Series] = {}
    sign_by_candidate: dict[int, float] = {}
    for pool_rank, pool_candidate in pbo_pool_candidates:
        pool_ic_fn = _reranker_attr("_pool_residualized_ic", _metrics._pool_residualized_ic)
        series = pool_ic_fn(
            pool_candidate, selection_panel, rerank_config, pbo_period
        )
        if series is None:
            continue
        ic_by_candidate[pool_rank] = series
        train_series = pool_ic_fn(
            pool_candidate, train_panel, is_rerank_config, pbo_period
        )
        if train_series is not None and not train_series.empty:
            train_mean = float(train_series.mean())
            if np.isfinite(train_mean) and train_mean != 0.0:
                sign_by_candidate[pool_rank] = 1.0 if train_mean > 0.0 else -1.0
    pbo_result = _reranker_attr("_estimate_pbo", _estimate_pbo)(
        ic_by_candidate,
        n_blocks=int(pbo_config.get("blocks", 10)),
        embargo=int(pbo_config.get("embargo_days", 20)),
        min_candidates=int(pbo_config.get("min_candidates", 4)),
        sign_by_candidate=sign_by_candidate,
    )
    pbo_threshold = float(pbo_config.get("threshold", 0.5))
    pbo_value = pbo_result.get("value")
    pbo_summary.update(
        {
            "mode": str(pbo_config.get("mode", "observe")),
            "period": int(pbo_period),
            "threshold": pbo_threshold,
            "pool_size": int(len(pbo_pool_candidates)),
            "pool_source": "lightweight_qd_survivors",
            "would_block": bool(
                pbo_value is not None and float(pbo_value) > pbo_threshold
            ),
            **pbo_result,
        }
    )
    return pbo_summary


def _evaluate_holdout_confirm(
    candidate: SearchCandidate | None,
    holdout_panel: pd.DataFrame | None,
    rerank_config: dict,
    *,
    dual_gate_passed: bool,
    gate_period: int | None,
) -> dict[str, Any]:
    """Single-look confirmation of the selected candidate on the holdout panel.

    This is the ONLY code path allowed to consume the holdout window. It runs
    once per selection, only for a dual-gate-passing survivor, and its output
    feeds the ic-significance (deflated-t) and selection->confirm decay gates
    downstream. Runs that fail the selection gate never look at the holdout,
    so they do not burn campaign multiplicity.
    """
    base: dict[str, Any] = {
        "evaluated": False,
        "reason": "",
        "period": int(gate_period) if gate_period is not None else None,
        "rank_ic_mean": None,
        "rank_ic_t": None,
        "top_quantile_excess_return_mean": None,
        "top_quantile_excess_return_t": None,
        "period_metrics": {},
        "window": {},
        "confirms_this_run": 0,
    }
    if not dual_gate_passed or candidate is None:
        base["reason"] = "dual_gate_failed_no_holdout_look"
        return base
    if holdout_panel is None or holdout_panel.empty:
        base["reason"] = "holdout_panel_empty"
        return base
    # Bound the confirmation look to the configured confirm window (e.g. 2025)
    # so data beyond it (e.g. 2026+) stays pristine for independent audits.
    confirm_start = str(rerank_config.get("holdout_confirm_start") or "").strip()
    confirm_end = str(rerank_config.get("holdout_confirm_end") or "").strip()
    if (confirm_start or confirm_end) and "date" in holdout_panel.columns:
        panel_dates = pd.to_datetime(holdout_panel["date"], errors="coerce")
        mask = panel_dates.notna()
        if confirm_start:
            mask &= panel_dates >= pd.Timestamp(confirm_start)
        if confirm_end:
            mask &= panel_dates <= pd.Timestamp(confirm_end)
        source_holdout = holdout_panel
        holdout_panel = holdout_panel.loc[mask].copy()
        if not holdout_panel.empty:
            attach_causal_prefix(
                holdout_panel,
                source_holdout,
                existing_prefix=getattr(source_holdout, "attrs", {}).get(
                    _CAUSAL_PREFIX_ATTR
                ),
            )
    if holdout_panel.empty:
        base["reason"] = "holdout_confirm_window_empty"
        return base
    confirm_config = {
        key: value
        for key, value in rerank_config.items()
        if key not in {"validation_start", "validation_end"}
    }
    lightweight = _reranker_attr("_evaluate_candidate_lightweight", _gates._evaluate_candidate_lightweight)(
        candidate, holdout_panel, confirm_config
    )
    if not lightweight.get("ok"):
        base["reason"] = str(
            lightweight.get("fail_reason") or "holdout_lightweight_failed"
        )
        return base
    period_metrics = lightweight["period_metrics"]
    period_key = str(int(gate_period)) if gate_period is not None else None
    if period_key is None and period_metrics:
        period_key = next(iter(period_metrics))
    entry = period_metrics.get(period_key) if period_key is not None else None
    entry = entry if isinstance(entry, dict) else {}
    dates = pd.to_datetime(holdout_panel["date"], errors="coerce").dropna()
    return {
        **base,
        "evaluated": True,
        "reason": "",
        "period": int(period_key) if period_key is not None else None,
        "rank_ic_mean": _metric_float(entry.get("rank_ic_mean")),
        "rank_ic_t": _metric_float(entry.get("rank_ic_t")),
        "top_quantile_excess_return_mean": _metric_float(
            entry.get("top_quantile_excess_return_mean")
        ),
        "top_quantile_excess_return_t": _metric_float(
            entry.get("top_quantile_excess_return_t")
        ),
        "period_metrics": period_metrics,
        "window": {
            "start": str(dates.min().date()) if not dates.empty else "",
            "end": str(dates.max().date()) if not dates.empty else "",
        },
        "confirms_this_run": 1,
    }
