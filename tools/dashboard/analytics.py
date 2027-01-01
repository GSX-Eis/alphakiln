"""Deterministic pure NumPy/SciPy statistical geometry kernel for the dashboard."""
from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr

from backtest_and_analysis.evaluation.daily_spearman import (
    DEFAULT_MIN_COMMON_ENTITIES as DEFAULT_MIN_COMMON_ENTITIES,
    DEFAULT_MIN_VALID_PERIODS as DEFAULT_MIN_VALID_PERIODS,
    DailyCrossSectionalSpearmanAccumulator as DailyCrossSectionalSpearmanAccumulator,
    _rank_average as _rank_average,
    _unit_rank_vector as _unit_rank_vector,
    compute_daily_cross_sectional_spearman as compute_daily_cross_sectional_spearman,
)
from backtest_and_analysis.bar_evaluation.normalization import _json_safe as _repo_json_safe
from utils.contracts.bar_contracts import EXCLUSION_PRIORITY

_EXCLUSION_ORDER = tuple(reason.value for reason in EXCLUSION_PRIORITY)
_EXCLUSION_RANK = {name: idx for idx, name in enumerate(_EXCLUSION_ORDER)}
_SUMMARY_COUNT_KEYS = frozenset({
    "total_count", "valid_count", "excluded_count", "total_excluded", "total_valid", "total", "valid", "excluded",
})


def json_safe(value: Any) -> Any:
    """Recursively convert numpy/pandas/non-finite values into strict JSON-safe primitives."""
    if isinstance(value, (np.ndarray, set, list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    return _repo_json_safe(value)


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _parse_utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def compute_spearman_matrix(panel: np.ndarray, *, min_overlap: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise Spearman correlation matrix invariant to positive factor scaling (I7)."""
    arr = np.asarray(panel, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D panel matrix, got ndim={arr.ndim}")
    n = arr.shape[1]
    corr, overlaps = np.full((n, n), np.nan, dtype=np.float64), np.zeros((n, n), dtype=np.int64)
    finite = np.isfinite(arr)
    for i in range(n):
        overlaps[i, i], corr[i, i] = int(finite[:, i].sum()), 1.0
        for j in range(i + 1, n):
            mask = finite[:, i] & finite[:, j]
            overlaps[i, j] = overlaps[j, i] = (n_common := int(mask.sum()))
            if n_common >= min_overlap:
                rx, ry = rankdata(arr[mask, i]), rankdata(arr[mask, j])
                dx, dy = rx - rx.mean(), ry - ry.mean()
                if (denom := math.sqrt(float(np.dot(dx, dx)) * float(np.dot(dy, dy)))) > 0.0:
                    corr[i, j] = corr[j, i] = float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))
    return corr, overlaps


def prune_incomplete_correlation_matrix(
    corr_matrix: np.ndarray,
    factor_ids: Sequence[str],
    overlaps: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Iteratively prune factors with the most missing off-diagonal pairs until finite or < 2 remain."""
    n = len(factor_ids)
    disp_labels = [str(lbl) for lbl in (labels if labels is not None else factor_ids)]
    if len(disp_labels) != n:
        raise ValueError(f"labels length ({len(disp_labels)}) != factor_ids length ({n})")
    arr = np.asarray(corr_matrix, dtype=np.float64)
    if n < 2 or arr.shape != (n, n):
        kept = list(range(n)) if arr.shape == (n, n) else []
        return {"kept_indices": kept, "excluded_indices": [], "excluded_factors": []}
    ov = np.asarray(overlaps, dtype=np.int64) if overlaps is not None else np.zeros((n, n), dtype=np.int64)
    if ov.shape != (n, n):
        raise ValueError(f"overlaps shape {ov.shape} != {(n, n)}")

    active = list(range(n))
    excluded_indices: list[int] = []
    excluded_factors: list[dict[str, Any]] = []
    while len(active) >= 2:
        sub = arr[np.ix_(active, active)]
        finite = np.isfinite(sub)
        if np.all(finite):
            break
        worst_pos = 0
        worst_key: tuple[int, int, str, int] | None = None
        worst_missing = 0
        for pos, orig_idx in enumerate(active):
            missing_off = sum(
                1 for other_pos in range(len(active))
                if other_pos != pos and not (finite[pos, other_pos] and finite[other_pos, pos])
            )
            diag_invalid = 0 if finite[pos, pos] else 1
            total_overlap = sum(int(ov[orig_idx, active[other_pos]]) for other_pos in range(len(active)) if other_pos != pos)
            key = (missing_off + diag_invalid, -total_overlap, str(factor_ids[orig_idx]), orig_idx)
            if worst_key is None or key > worst_key:
                worst_key = key
                worst_pos = pos
                worst_missing = missing_off
        dropped_idx = active.pop(worst_pos)
        excluded_indices.append(dropped_idx)
        excluded_factors.append({
            "id": str(factor_ids[dropped_idx]),
            "display_name": disp_labels[dropped_idx],
            "reason": "insufficient_pairwise_overlap",
            "missing_pairs": int(worst_missing),
        })
    return {
        "kept_indices": active,
        "excluded_indices": excluded_indices,
        "excluded_factors": excluded_factors,
    }


def compute_hierarchical_clustering(
    corr_matrix: np.ndarray,
    labels: Sequence[str],
    *,
    factor_ids: Sequence[str] | None = None,
    overlaps: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute average-linkage hierarchical clustering on the finite pruned subset."""
    n, arr = len(labels), np.asarray(corr_matrix, dtype=np.float64)
    if n <= 1 or arr.shape != (n, n):
        return {
            "leaves": list(range(n)), "ivl": [str(lbl) for lbl in labels],
            "icoord": [], "dcoord": [], "cluster_ids": [1 if n == 1 else None] * n,
            "kept_indices": list(range(n)) if arr.shape == (n, n) else [], "excluded_factors": [],
        }
    pruned = prune_incomplete_correlation_matrix(arr, factor_ids or [str(lbl) for lbl in labels], overlaps=overlaps, labels=labels)
    kept, excluded = pruned["kept_indices"], pruned["excluded_indices"]
    if len(kept) <= 1:
        return {
            "leaves": list(range(n)), "ivl": [str(lbl) for lbl in labels],
            "icoord": [], "dcoord": [], "cluster_ids": [None] * n,
            "kept_indices": kept, "excluded_factors": pruned["excluded_factors"],
        }
    sub = arr[np.ix_(kept, kept)]
    mat = np.clip(0.5 * (sub + sub.T), -1.0, 1.0)
    np.fill_diagonal(mat, 1.0)
    dist = np.clip(1.0 - mat, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    dend = dendrogram(Z, labels=[str(labels[i]) for i in kept], no_plot=True)
    sub_cids = [int(c) for c in fcluster(Z, t=min(3, len(kept)), criterion="maxclust")]
    cluster_ids: list[int | None] = [None] * n
    for pos, orig_idx in enumerate(kept):
        cluster_ids[orig_idx] = sub_cids[pos]
    leaves = [kept[int(i)] for i in dend["leaves"]] + list(excluded)
    return {
        "leaves": leaves, "ivl": list(dend["ivl"]),
        "icoord": json_safe(dend["icoord"]), "dcoord": json_safe(dend["dcoord"]),
        "cluster_ids": cluster_ids, "kept_indices": kept, "excluded_factors": pruned["excluded_factors"],
    }


def compute_pca_2d(
    corr_matrix: np.ndarray,
    factor_ids: Sequence[str],
    *,
    basis_mode: str,
    cluster_ids: Sequence[int | None] | None = None,
    overlaps: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic sign-canonicalized 2D PCA coordinates with partial-overlap pruning."""
    n, arr = len(factor_ids), np.asarray(corr_matrix, dtype=np.float64)
    pruned = (
        prune_incomplete_correlation_matrix(arr, factor_ids, overlaps=overlaps, labels=labels)
        if n >= 2 and arr.shape == (n, n)
        else {"kept_indices": [], "excluded_indices": [], "excluded_factors": []}
    )
    kept, excluded_factors = pruned["kept_indices"], pruned["excluded_factors"]
    if n < 2 or basis_mode in ("insufficient", "single_factor_degraded") or arr.shape != (n, n) or len(kept) < 2:
        pts = [{"x": None, "y": None, "cluster_id": None} for _ in range(n)]
        return json_safe(pts), json_safe({
            "explained_variance_ratio": [1.0 if n == 1 else 0.0, 0.0],
            "basis_mode": "insufficient",
            "clusters": [],
            "excluded_factors": excluded_factors,
            "included_count": 0,
        })
    sub = arr[np.ix_(kept, kept)]
    mat = 0.5 * (sub + sub.T)
    np.fill_diagonal(mat, 1.0)
    evals, evecs = np.linalg.eigh(mat)
    order = np.argsort(evals)[::-1]
    evals, evecs = np.maximum(evals[order], 0.0), evecs[:, order]
    for k in range(2):  # Canonicalize eigenvector signs to prevent SVD/eigh sign flips.
        if evecs[int(np.argmax(np.abs(evecs[:, k]))), k] < 0.0:
            evecs[:, k] = -evecs[:, k]
    total_var = float(evals.sum())
    evr = [float(evals[k] / total_var) if total_var > 0.0 else 0.0 for k in (0, 1)]
    xs, ys = evecs[:, 0] * math.sqrt(float(evals[0])), evecs[:, 1] * math.sqrt(float(evals[1]))
    raw_cids = list(cluster_ids) if cluster_ids is not None and len(cluster_ids) == n else [1] * n
    kept_cids = [int(raw_cids[i]) if raw_cids[i] is not None else 1 for i in kept]
    groups: dict[int, list[int]] = {}
    for pos, cid in enumerate(kept_cids):
        groups.setdefault(cid, []).append(pos)
    clusters_meta = [
        {
            "id": cid, "label": f"Cluster {cid}",
            "cx": float(np.mean(xs[ix])), "cy": float(np.mean(ys[ix])),
            "rx": max(float(np.std(xs[ix])) * 1.6, 0.15), "ry": max(float(np.std(ys[ix])) * 1.6, 0.15),
            "member_ids": [factor_ids[kept[pos]] for pos in ix],
        }
        for cid, ix in sorted(groups.items())
    ]
    pts: list[dict[str, Any]] = [{"x": None, "y": None, "cluster_id": None} for _ in range(n)]
    for pos, orig_idx in enumerate(kept):
        pts[orig_idx] = {"x": float(xs[pos]), "y": float(ys[pos]), "cluster_id": kept_cids[pos]}
    return json_safe(pts), json_safe({
        "explained_variance_ratio": evr,
        "basis_mode": basis_mode,
        "clusters": clusters_meta,
        "excluded_factors": excluded_factors,
        "included_count": len(kept),
    })


def compute_ic_series_metrics(
    timestamps: Sequence[str], raw_ic: Sequence[float | None], *,
    rolling_window: int = 20, brush_start: str | None = None, brush_end: str | None = None,
) -> dict[str, Any]:
    """Compute strictly causal trailing Rolling/Cumulative IC and closed-interval Brush stats (I1)."""
    if len(timestamps) != len(raw_ic):
        raise ValueError(f"timestamps length ({len(timestamps)}) != raw_ic length ({len(raw_ic)})")
    if type(rolling_window) is not int or rolling_window < 2:
        raise ValueError(f"rolling_window must be an integer >= 2, got {rolling_window!r}")
    clean = [float(v) if (v is not None and math.isfinite(float(v))) else None for v in raw_ic]
    rolling, cumulative, running_sum = [], [], 0.0
    for idx, val in enumerate(clean):
        if val is None:
            rolling.append(None)
            cumulative.append(None)
        else:
            running_sum += val
            cumulative.append(running_sum)
            win = [v for v in clean[max(0, idx - rolling_window + 1) : idx + 1] if v is not None]
            rolling.append(float(sum(win) / len(win)))
    parsed = [_parse_utc(t) for t in timestamps]
    b_start, b_end = (_parse_utc(brush_start) if brush_start else None), (_parse_utc(brush_end) if brush_end else None)
    sel = [i for i, ts in enumerate(parsed) if (b_start is None or ts >= b_start) and (b_end is None or ts <= b_end)]
    brush_summary = None
    if parsed:
        arr = np.asarray([clean[i] for i in sel if clean[i] is not None], dtype=np.float64)
        vn = int(arr.size)
        m, s = (float(arr.mean()) if vn else None), (float(arr.std(ddof=1)) if vn >= 2 else None)
        brush_summary = {
            "is_brushed": b_start is not None or b_end is not None,
            "start_utc": timestamps[sel[0]] if sel else brush_start, "end_utc": timestamps[sel[-1]] if sel else brush_end,
            "count": len(sel), "valid_count": vn, "mean_ic": m, "std_ic": s,
            "icir": (m / s) if (m is not None and s is not None and s > 0.0) else None,
            "positive_ratio": float((arr > 0.0).mean()) if vn else None, "cumulative_ic_delta": float(arr.sum()) if vn else None,
        }
    return json_safe({"rolling_window": rolling_window, "timestamps": list(timestamps), "raw_ic": clean, "rolling_ic": rolling, "cumulative_ic": cumulative, "brush_summary": brush_summary})


_QUANTILE_COUNT_KEYS = ("sample_count", "total_sample_count", "cross_section_count")
_SAMPLE_COUNT_KEYS = ("sample_count", "total_sample_count")


def _nonneg_int(value: Any) -> int | None:
    num = _finite_float(value)
    return max(0, int(num)) if num is not None else None


def _first_nonneg_int(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> int:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            parsed = _nonneg_int(mapping[key])
            if parsed is not None:
                return parsed
    return 0


def _has_quantile_count_field(
    row: Mapping[str, Any],
    *,
    keys: tuple[str, ...] = _QUANTILE_COUNT_KEYS,
) -> bool:
    return any(key in row for key in keys)


def _quantile_row_sample_count(
    row: Mapping[str, Any],
    *,
    keys: tuple[str, ...] = _QUANTILE_COUNT_KEYS,
) -> int | None:
    for key in keys:
        if key in row:
            val = _finite_float(row[key])
            if val is None or val < 0.0:
                return None
            return int(val)
    return None


def _aggregate_quantile_metric(grp: Sequence[Mapping[str, Any]], key: str) -> float | None:
    eligible: list[tuple[float, int | None]] = []
    for x in grp:
        v = _finite_float(x.get(key))
        if v is None:
            continue
        if _has_quantile_count_field(x):
            count = _quantile_row_sample_count(x)
            if count is None or count <= 0:
                continue
            eligible.append((v, count))
        else:
            eligible.append((v, None))
    if not eligible:
        return None
    positive = [(v, count) for v, count in eligible if count is not None]
    if positive:
        if len(positive) == 1:
            return float(positive[0][0])
        total_w = math.fsum(count for _, count in positive)
        return float(math.fsum(count * v for v, count in positive) / total_w)
    if len(eligible) == 1:
        return float(eligible[0][0])
    return float(np.mean([v for v, _ in eligible]))


def _dedupe_quantile_group(grp: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    scoped_summaries = [
        r for r in grp
        if r.get("instrument_id") in (None, "__ALL__") and r.get("scope") in ("overall", "multi_instrument_summary")
    ]
    if scoped_summaries:
        overall = [r for r in scoped_summaries if r.get("scope") == "overall"]
        return overall if overall else scoped_summaries
    has_per_inst = any(
        isinstance(r.get("instrument_id"), str) and bool(r["instrument_id"].strip()) and r["instrument_id"] != "__ALL__"
        for r in grp
    )
    id_summaries = [
        r for r in grp
        if r.get("instrument_id") in (None, "__ALL__") and r.get("scope") != "per_instrument"
    ]
    if has_per_inst and id_summaries:
        null_summaries = [r for r in id_summaries if r.get("instrument_id") is None]
        return null_summaries if null_summaries else id_summaries
    if any(r.get("instrument_id") is None for r in id_summaries) and any(r.get("instrument_id") == "__ALL__" for r in id_summaries):
        return [r for r in id_summaries if r.get("instrument_id") is None]
    return list(grp)


def compute_quantile_diagnostics(
    quantile_rows: Sequence[Mapping[str, Any]], *, positive_ic_ratio: float | None = None, headline_ic: float | None = None,
    return_unit: str = "percent", paired_spread: float | None = None, direction_accuracy: float | None = None,
) -> dict[str, Any]:
    """Compute sorted quantile buckets, paired/fallback spread, monotonicity, and conditional hit rate."""
    del headline_ic  # Never fabricate overall hit_rate from single-bucket positive_ratio.
    by_q: dict[int, list[Mapping[str, Any]]] = {}
    for r in quantile_rows:
        by_q.setdefault(int(r["quantile"]), []).append(r)
    rows: list[dict[str, Any]] = []
    for q, raw_g in sorted(by_q.items()):
        g = _dedupe_quantile_group(raw_g)
        sample_count = sum(
            cnt
            for x in g
            if _finite_float(x.get("mean_return_pct")) is not None
            and (cnt := _quantile_row_sample_count(x, keys=_SAMPLE_COUNT_KEYS)) is not None
            and cnt > 0
        )
        mean_ret = _aggregate_quantile_metric(g, "mean_return_pct")
        med_ret = _aggregate_quantile_metric(g, "median_return_pct") if len(g) == 1 else None
        pos_ratio = _aggregate_quantile_metric(g, "positive_ratio")
        rows.append({
            "quantile": q, "mean_return_pct": mean_ret, "median_return_pct": med_ret,
            "positive_ratio": pos_ratio, "sample_count": sample_count,
            "quantile_status": g[0].get("quantile_status"),
        })
    valid = [(r["quantile"], r["mean_return_pct"]) for r in rows if r["mean_return_pct"] is not None]
    if (ps := _finite_float(paired_spread)) is not None:
        spread, spread_method = ps, "paired_spread"
    elif len(rows) >= 2 and rows[0]["mean_return_pct"] is not None and rows[-1]["mean_return_pct"] is not None:
        spread, spread_method = float(rows[-1]["mean_return_pct"] - rows[0]["mean_return_pct"]), "bucket_mean_diff_fallback"
    else:
        spread, spread_method = None, "unavailable"
    mono = float(stat) if len(valid) >= 2 and len({v[1] for v in valid}) > 1 and math.isfinite(stat := spearmanr([v[0] for v in valid], [v[1] for v in valid]).statistic) else None
    if (da_val := _finite_float(direction_accuracy)) is not None:
        hit, hit_rate_basis = da_val, "conditional_direction_accuracy"
    elif (pir := _finite_float(positive_ic_ratio)) is not None:
        hit, hit_rate_basis = pir, "positive_ic_ratio_fallback"
    else:
        hit, hit_rate_basis = None, "unavailable"
    return json_safe({"rows": rows, "return_unit": return_unit, "spread_top_minus_bottom": spread, "spread_method": spread_method,
                      "monotonicity_spearman": mono, "hit_rate": hit, "hit_rate_basis": hit_rate_basis})


def _row_has_exclusion_counts(row: Mapping[str, Any]) -> bool:
    return (
        _finite_float(row.get("total_count")) is not None
        or _finite_float(row.get("valid_count")) is not None
        or _finite_float(row.get("excluded_count")) is not None
        or (isinstance(row.get("exclusion_counts"), Mapping) and bool(row.get("exclusion_counts")))
    )


def select_exclusion_ic_rows(ic_rows: Sequence[Mapping[str, Any]] | None) -> list[Mapping[str, Any]]:
    """Select deduplicated IC rows carrying exclusion counts per (frequency, horizon_bars), or []."""
    grouped: dict[tuple[Any, Any], list[Mapping[str, Any]]] = {}
    for r in ic_rows or ():
        if _row_has_exclusion_counts(r):
            grouped.setdefault((r.get("frequency"), r.get("horizon_bars")), []).append(r)
    selected: list[Mapping[str, Any]] = []
    for grp in grouped.values():
        overall = [r for r in grp if r.get("scope") == "overall"]
        if overall:
            selected.extend(overall)
        else:
            multi = [r for r in grp if r.get("scope") == "multi_instrument_summary"]
            selected.extend(multi if multi else grp)
    return selected


def compute_exclusion_breakdown(exclusion_summary: Mapping[str, Any] | None, ic_rows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Compute exclusion counts and priority-ordered percentage breakdown without double counting."""
    summary = dict(exclusion_summary or {})
    rows = select_exclusion_ic_rows(ic_rows)
    reasons: dict[str, int] = {}
    if rows:
        total = sum(_nonneg_int(r.get("total_count")) or 0 for r in rows)
        valid = sum(_nonneg_int(r.get("valid_count")) or 0 for r in rows)
        excluded = sum(_nonneg_int(r.get("excluded_count")) or 0 for r in rows)
        for src in (r.get("exclusion_counts") or {} for r in rows):
            if isinstance(src, Mapping):
                for k, v in src.items():
                    if str(k) not in _SUMMARY_COUNT_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool):
                        if (cnt := _nonneg_int(v)) is not None:
                            reasons[str(k)] = reasons.get(str(k), 0) + cnt
    else:
        total = _first_nonneg_int(summary, ("total_count", "total"))
        valid = _first_nonneg_int(summary, ("valid_count", "total_valid", "valid"))
        excluded = _first_nonneg_int(summary, ("excluded_count", "total_excluded", "excluded"))
        reasons = {
            str(k): cnt
            for k, v in summary.items()
            if str(k) not in _SUMMARY_COUNT_KEYS
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and (cnt := _nonneg_int(v)) is not None
        }
    excluded = excluded or sum(reasons.values())
    denom = total or (valid + excluded)
    order_key = lambda kv: (0, _EXCLUSION_RANK[kv[0]], kv[0]) if kv[0] in _EXCLUSION_RANK else (1, -kv[1], kv[0])
    breakdown = [{"reason": r, "count": c, "pct": (float(c) / float(denom) * 100.0) if denom > 0 else 0.0}
                 for r, c in sorted(reasons.items(), key=order_key) if c > 0]
    return json_safe({"summary": summary, "total_count": denom, "valid_count": valid,
                      "excluded_count": excluded, "breakdown": breakdown})


def compute_funnel_kpis(factors: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Compute anti-overfitting gate funnel counts strictly honoring calibration, usability, and method."""
    cal_pass = cal_sig = holm_sig = desc_only = cal_fail = 0
    for item in factors:
        status = item.get("calibration_status")
        if status == "calibrated_pass":
            cal_pass += 1
            if item.get("significance_interpretation_usable") is True and item.get("significant") is True:
                cal_sig += 1
                if item.get("multiple_testing_method") == "holm":
                    holm_sig += 1
        elif status == "calibrated_fail":
            cal_fail += 1
        else:
            desc_only += 1
    return {"total": len(factors), "calibrated_pass": cal_pass, "calibrated_significant": cal_sig,
            "holm_significant": holm_sig, "descriptive_only": desc_only, "calibrated_fail": cal_fail}


def compute_oos_retention(train_ic: float | None, oos_ic: float | None) -> float | None:
    """Compute OOS IC retention ratio when train IC is non-zero and finite."""
    if train_ic is None or oos_ic is None:
        return None
    t_val, o_val = float(train_ic), float(oos_ic)
    return (o_val / t_val) if (math.isfinite(t_val) and math.isfinite(o_val) and abs(t_val) > 1e-12) else None
