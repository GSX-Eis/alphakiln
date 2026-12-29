#!/usr/bin/env python3
"""
Multi-level comparison of JQ cloud vs local VectorBT backtest results.

Compares at 5 levels:
  Level 1: Stock Pool - pool composition overlap per rebalance date
  Level 2: Factor Values - raw factor value correlation (ALIGN_STAGE2 / FULL_RANK)
  Level 3: Preprocessed Values - zscore/rank_zscore correlation (ALIGN_STAGE3)
  Level 4: Composite Scores - final synthesis score correlation (ALIGN_STAGE4 / FINAL_SCORE)
  Level 5: Trading Decisions - target stock overlap, buy/sell agreement

Usage:
    python compare_backtest_alignment.py \
        --jq results/jq_parsed.json \
        --local results/local_parsed.json \
        --output results/backtest_alignment_report.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import stats

if __package__:
    from ._evidence import evaluate_paired_spearman
else:
    try:
        from tools.alignment._evidence import evaluate_paired_spearman
    except ImportError:
        from _evidence import evaluate_paired_spearman


def _jaccard(set_a: set, set_b: set) -> float:
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def _overlap_pct(set_a: set, set_b: set) -> float:
    """Overlap percentage: |intersection| / max(|a|, |b|)."""
    if not set_a and not set_b:
        return 1.0
    denom = max(len(set_a), len(set_b))
    if denom == 0:
        return 1.0
    return len(set_a & set_b) / denom


def _spearman(x_dict: dict[str, float], y_dict: dict[str, float]) -> Optional[float]:
    """Compute Spearman rank correlation between two dicts keyed by stock."""
    common = sorted(set(x_dict.keys()) & set(y_dict.keys()))
    pairs: list[tuple[float, float]] = []
    for k in common:
        xv = x_dict[k]
        yv = y_dict[k]
        if xv is None or yv is None:
            continue
        xf = float(xv)
        yf = float(yv)
        if np.isfinite(xf) and np.isfinite(yf):
            pairs.append((xf, yf))
    if len(pairs) < 3:
        return None
    x_vals = np.array([p[0] for p in pairs], dtype=float)
    y_vals = np.array([p[1] for p in pairs], dtype=float)
    if np.ptp(x_vals) == 0.0 or np.ptp(y_vals) == 0.0:
        return None
    rho, _ = stats.spearmanr(x_vals, y_vals)
    if not np.isfinite(rho):
        return None
    return float(rho)


def _max_abs_diff(
    x_dict: dict[str, float], y_dict: dict[str, float]
) -> Optional[float]:
    """Max absolute difference between common keys with finite values."""
    common = set(x_dict.keys()) & set(y_dict.keys())
    diffs: list[float] = []
    for k in common:
        xv = x_dict[k]
        yv = y_dict[k]
        if xv is None or yv is None:
            continue
        xf = float(xv)
        yf = float(yv)
        if np.isfinite(xf) and np.isfinite(yf):
            diff = abs(xf - yf)
            if np.isfinite(diff):
                diffs.append(diff)
    if not diffs:
        return None
    return float(max(diffs))


_SPEARMAN_TOL = 1e-12


def _spearman_status(rho: Optional[float]) -> str:
    """Classify Spearman correlation while tolerating ULP rounding at inclusive bounds."""
    if rho is None:
        return "NO_DATA"
    if rho >= 0.99 - _SPEARMAN_TOL:
        return "PASS"
    if rho >= 0.95 - _SPEARMAN_TOL:
        return "WARN"
    return "FAIL"


def _finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    fv = float(val)
    return fv if np.isfinite(fv) else None


def _evaluate_factor_cross_section(
    x_dict: dict[str, float], y_dict: dict[str, float]
) -> tuple[Optional[float], bool]:
    """Evaluate one factor cross-section: aligned, no-data, or degenerate mismatch."""
    x_has_finite = any(_finite_float(v) is not None for v in x_dict.values())
    y_has_finite = any(_finite_float(v) is not None for v in y_dict.values())
    if not x_has_finite and not y_has_finite:
        return None, False
    if x_has_finite != y_has_finite:
        return None, True

    common_keys = sorted(set(x_dict.keys()) & set(y_dict.keys()))
    pairs: list[tuple[float, float]] = []
    for k in common_keys:
        xf = _finite_float(x_dict[k])
        yf = _finite_float(y_dict[k])
        if xf is not None and yf is not None:
            pairs.append((xf, yf))

    if len(pairs) < 2:
        return None, False

    x_vals = np.array([p[0] for p in pairs], dtype=float)
    y_vals = np.array([p[1] for p in pairs], dtype=float)
    if len(pairs) < 3:
        if bool(np.all(np.abs(x_vals - y_vals) < 1e-6)):
            return 1.0, False
        if bool(np.ptp(x_vals) == 0.0 or np.ptp(y_vals) == 0.0):
            return None, True
        return None, False
    return evaluate_paired_spearman(x_vals, y_vals, atol=1e-6, round_decimals=None)


def _compare_factor_stage(
    jq_stage: dict[str, dict[str, float]],
    local_stage: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compare L2 raw or L3 preprocessed factor cross-sections symmetrically."""
    jq_keys = set(jq_stage.keys())
    local_keys = set(local_stage.keys())
    common_factors = sorted(jq_keys & local_keys)
    jq_only_factors = sorted(jq_keys - local_keys)
    local_only_factors = sorted(local_keys - jq_keys)

    per_factor: dict[str, dict[str, Any]] = {}
    valid_rhos: list[float] = []
    degenerate_factors: list[str] = []
    for fname in common_factors:
        rho, is_degenerate = _evaluate_factor_cross_section(
            jq_stage[fname], local_stage[fname]
        )
        if is_degenerate:
            degenerate_factors.append(fname)
        elif rho is not None:
            valid_rhos.append(rho)
        mad = _max_abs_diff(jq_stage[fname], local_stage[fname])
        n_common = len(set(jq_stage[fname].keys()) & set(local_stage[fname].keys()))
        per_factor[fname] = {
            "spearman": round(rho, 6) if rho is not None else None,
            "max_abs_diff": round(mad, 8) if mad is not None else None,
            "n_common_stocks": n_common,
            "degenerate_mismatch": is_degenerate,
            "status": "degenerate_mismatch" if is_degenerate else _spearman_status(rho),
        }

    avg_rho = float(np.mean(valid_rhos)) if valid_rhos else None
    status = (
        "FAIL"
        if (jq_only_factors or local_only_factors or degenerate_factors)
        else _spearman_status(avg_rho)
    )
    return {
        "n_common_factors": len(common_factors),
        "jq_factors": sorted(jq_keys),
        "local_factors": sorted(local_keys),
        "jq_only_factors": jq_only_factors,
        "local_only_factors": local_only_factors,
        "degenerate_factors": degenerate_factors,
        "per_factor": per_factor,
        "avg_spearman": round(avg_rho, 6) if avg_rho is not None else None,
        "status": status,
    }


def _select_top_k(
    scores: dict[str, float], ranks: dict[str, Any], k: int = 10
) -> set[str]:
    """Deterministically select top-k stocks by explicit rank asc, else score desc + code asc."""
    if k <= 0:
        return set()
    valid_ranks: dict[str, float] = {}
    for code, rank in ranks.items():
        if rank is None:
            continue
        rf = float(rank)
        if np.isfinite(rf):
            valid_ranks[code] = rf
    valid_scores: dict[str, float] = {}
    for code, score in scores.items():
        if score is None:
            continue
        sf = float(score)
        if np.isfinite(sf):
            valid_scores[code] = sf

    if valid_ranks:
        ordered = sorted(
            valid_ranks.keys(),
            key=lambda code: (
                valid_ranks[code],
                -valid_scores[code] if code in valid_scores else float("inf"),
                code,
            ),
        )
        if len(ordered) < k:
            unranked = [code for code in valid_scores if code not in valid_ranks]
            ordered.extend(sorted(unranked, key=lambda code: (-valid_scores[code], code)))
        return set(ordered[:k])

    ordered = sorted(valid_scores.keys(), key=lambda code: (-valid_scores[code], code))
    return set(ordered[:k])


def compare_date(jq_data: dict, local_data: dict, date: str) -> dict[str, Any]:
    """Compare a single rebalance date across all levels."""
    result: dict[str, Any] = {"date": date, "levels": {}}

    # Level 1: Stock Pool
    jq_pool = set(jq_data.get("pool", {}).get("stocks", []))
    local_pool = set(local_data.get("pool", {}).get("stocks", []))
    pool_overlap_pct = _overlap_pct(jq_pool, local_pool)
    pool_result = {
        "jq_size": len(jq_pool),
        "local_size": len(local_pool),
        "overlap": len(jq_pool & local_pool),
        "overlap_pct": round(pool_overlap_pct, 4),
        "jaccard": round(_jaccard(jq_pool, local_pool), 4),
        "jq_only": sorted(jq_pool - local_pool)[:10],
        "local_only": sorted(local_pool - jq_pool)[:10],
    }
    pool_result["status"] = (
        "PASS"
        if pool_overlap_pct >= 0.95
        else ("WARN" if pool_overlap_pct >= 0.80 else "FAIL")
    )
    result["levels"]["L1_pool"] = pool_result

    # Level 2: Raw Factor Values (stage2_raw)
    result["levels"]["L2_raw_factors"] = _compare_factor_stage(
        jq_data.get("stage2_raw", {}),
        local_data.get("stage2_raw", {}),
    )

    # Level 3: Preprocessed Values (stage3_zscore)
    result["levels"]["L3_preprocessed"] = _compare_factor_stage(
        jq_data.get("stage3_zscore", {}),
        local_data.get("stage3_zscore", {}),
    )

    # Level 4: Composite Scores (stage4_composite)
    jq_scores = {s: v["score"] for s, v in jq_data.get("stage4_composite", {}).items()}
    local_scores = {
        s: v["score"] for s, v in local_data.get("stage4_composite", {}).items()
    }
    # Also try top10_final if stage4 is sparse
    if not jq_scores and jq_data.get("top10_final"):
        jq_scores = {s: v for s, v in jq_data["top10_final"]}
    if not local_scores and local_data.get("top10_final"):
        local_scores = {s: v for s, v in local_data["top10_final"]}

    composite_rho = _spearman(jq_scores, local_scores)
    composite_mad = _max_abs_diff(jq_scores, local_scores)
    n_common_scored = len(set(jq_scores.keys()) & set(local_scores.keys()))

    # Rank match: compare explicit rank values from stage4_composite
    jq_ranks_raw = {
        s: v["rank"]
        for s, v in jq_data.get("stage4_composite", {}).items()
        if isinstance(v, dict) and "rank" in v
    }
    local_ranks_raw = {
        s: v["rank"]
        for s, v in local_data.get("stage4_composite", {}).items()
        if isinstance(v, dict) and "rank" in v
    }

    # Top-10 overlap (explicit rank asc, falling back to score desc + code asc)
    jq_top10 = _select_top_k(jq_scores, jq_ranks_raw, k=10)
    local_top10 = _select_top_k(local_scores, local_ranks_raw, k=10)
    top10_overlap = len(jq_top10 & local_top10)

    common_ranked = set(jq_ranks_raw.keys()) & set(local_ranks_raw.keys())
    rank_match_count = sum(
        1 for s in common_ranked if jq_ranks_raw[s] == local_ranks_raw[s]
    )
    rank_match_pct = (
        round(rank_match_count / len(common_ranked), 4) if common_ranked else None
    )

    # Dynamic top-K overlap based on target_count
    jq_target_count = jq_data.get("rebalance", {}).get("target_count", 0)
    local_target_count = local_data.get("rebalance", {}).get("target_count", 0)
    top_k = max(jq_target_count, local_target_count, 1)
    jq_top_k = _select_top_k(jq_scores, jq_ranks_raw, k=top_k)
    local_top_k = _select_top_k(local_scores, local_ranks_raw, k=top_k)
    top_k_overlap = len(jq_top_k & local_top_k)
    top_k_overlap_pct = round(top_k_overlap / top_k, 4) if top_k > 0 else None

    composite_result = {
        "jq_n_scored": len(jq_scores),
        "local_n_scored": len(local_scores),
        "n_common": n_common_scored,
        "spearman": round(composite_rho, 6) if composite_rho is not None else None,
        "max_abs_diff": round(composite_mad, 8) if composite_mad is not None else None,
        "top10_overlap": top10_overlap,
        "top10_overlap_pct": round(_overlap_pct(jq_top10, local_top10), 2)
        if jq_top10 or local_top10
        else None,
        "rank_match_pct": rank_match_pct,
        "n_common_ranked": len(common_ranked),
        "top_k": top_k,
        "top_k_overlap": top_k_overlap,
        "top_k_overlap_pct": top_k_overlap_pct,
    }
    composite_result["status"] = _spearman_status(composite_rho)
    result["levels"]["L4_composite"] = composite_result

    # Level 5: Trading Decisions - target holdings overlap + buy/sell agreement
    jq_target = set(jq_data.get("rebalance", {}).get("top3", []))
    jq_buys = set(jq_data.get("trades", {}).get("buy", []))
    jq_sells = set(jq_data.get("trades", {}).get("sell", []))
    jq_holds = set(jq_data.get("trades", {}).get("hold", []))
    local_target = set(local_data.get("rebalance", {}).get("top3", []))
    local_buys = set(local_data.get("trades", {}).get("buy", []))
    local_sells = set(local_data.get("trades", {}).get("sell", []))
    local_holds = set(local_data.get("trades", {}).get("hold", []))

    # Full target holdings: buys + holds = all stocks held after rebalance
    jq_all_holdings = jq_buys | jq_holds if (jq_buys or jq_holds) else jq_target
    local_all_holdings = (
        local_buys | local_holds if (local_buys or local_holds) else local_target
    )

    # Target overlap
    target_overlap = len(jq_target & local_target)
    target_denom = max(len(jq_target), len(local_target))
    target_overlap_pct = (
        target_overlap / target_denom if target_denom > 0 else None
    )

    # Holdings overlap (buys + holds)
    holdings_overlap = len(jq_all_holdings & local_all_holdings)
    holdings_denom = max(len(jq_all_holdings), len(local_all_holdings))
    holdings_overlap_pct = (
        holdings_overlap / holdings_denom if holdings_denom > 0 else None
    )

    # Buy/sell agreement
    buy_overlap = len(jq_buys & local_buys)
    sell_overlap = len(jq_sells & local_sells)

    trade_result = {
        "jq_target_count": jq_data.get("rebalance", {}).get("target_count", 0),
        "local_target_count": local_data.get("rebalance", {}).get("target_count", 0),
        "target_overlap": target_overlap,
        "target_overlap_pct": round(target_overlap_pct, 4)
        if target_overlap_pct is not None
        else None,
        "target_jq_only": sorted(jq_target - local_target)[:10],
        "target_local_only": sorted(local_target - jq_target)[:10],
        "jq_holdings": len(jq_all_holdings),
        "local_holdings": len(local_all_holdings),
        "holdings_overlap": holdings_overlap,
        "holdings_overlap_pct": round(holdings_overlap_pct, 4)
        if holdings_overlap_pct is not None
        else None,
        "holdings_jq_only": sorted(jq_all_holdings - local_all_holdings)[:10],
        "holdings_local_only": sorted(local_all_holdings - jq_all_holdings)[:10],
        "jq_buys": len(jq_buys),
        "local_buys": len(local_buys),
        "buy_overlap": buy_overlap,
        "jq_sells": len(jq_sells),
        "local_sells": len(local_sells),
        "sell_overlap": sell_overlap,
    }
    # Status: based on holdings overlap (most actionable metric)
    if holdings_overlap_pct is not None:
        trade_result["status"] = (
            "PASS"
            if holdings_overlap_pct >= 1.0
            else ("WARN" if holdings_overlap_pct >= 0.80 else "FAIL")
        )
    elif target_overlap_pct is not None:
        trade_result["status"] = (
            "PASS"
            if target_overlap_pct >= 1.0
            else ("WARN" if target_overlap_pct >= 0.80 else "FAIL")
        )
    else:
        trade_result["status"] = "NO_DATA"
    result["levels"]["L5_trades"] = trade_result

    # Weights comparison
    jq_weights = jq_data.get("weights", {})
    local_weights = local_data.get("weights", {})
    if jq_weights and local_weights:
        common_w = set(jq_weights.keys()) & set(local_weights.keys())
        weight_diffs = {f: abs(jq_weights[f] - local_weights[f]) for f in common_w}
        max_w_diff = max(weight_diffs.values()) if weight_diffs else 0
        result["weights"] = {
            "n_common": len(common_w),
            "jq_only": sorted(set(jq_weights.keys()) - set(local_weights.keys())),
            "local_only": sorted(set(local_weights.keys()) - set(jq_weights.keys())),
            "max_weight_diff": round(max_w_diff, 8),
            "weights_match": max_w_diff < 1e-6,
        }

    return result


def compare_all(jq_data: dict, local_data: dict) -> dict[str, Any]:
    """Compare all common rebalance dates."""
    jq_dates = set(jq_data.keys())
    local_dates = set(local_data.keys())
    common_dates = sorted(jq_dates & local_dates)

    report = {
        "summary": {
            "jq_dates": len(jq_dates),
            "local_dates": len(local_dates),
            "common_dates": len(common_dates),
            "jq_only_dates": sorted(jq_dates - local_dates)[:10],
            "local_only_dates": sorted(local_dates - jq_dates)[:10],
        },
        "per_date": {},
        "aggregate": {},
    }

    level_statuses: dict[str, list[str]] = {
        "L1_pool": [],
        "L2_raw_factors": [],
        "L3_preprocessed": [],
        "L4_composite": [],
        "L5_trades": [],
    }

    for date in common_dates:
        date_result = compare_date(jq_data[date], local_data[date], date)
        report["per_date"][date] = date_result
        for level_name, level_data in date_result["levels"].items():
            if "status" in level_data:
                level_statuses[level_name].append(level_data["status"])

    # Aggregate
    for level_name, statuses in level_statuses.items():
        if not statuses:
            report["aggregate"][level_name] = "NO_DATA"
            continue
        fail_count = statuses.count("FAIL")
        warn_count = statuses.count("WARN")
        pass_count = statuses.count("PASS")
        no_data_count = statuses.count("NO_DATA")
        total = len(statuses)
        if fail_count > 0:
            overall = "FAIL"
        elif warn_count > 0:
            overall = "WARN"
        elif pass_count > 0:
            overall = "PASS"
        else:
            overall = "NO_DATA"
        report["aggregate"][level_name] = {
            "PASS": pass_count,
            "WARN": warn_count,
            "FAIL": fail_count,
            "NO_DATA": no_data_count,
            "total": total,
            "overall": overall,
        }

    return report


def print_report(report: dict):
    """Print formatted comparison report."""
    s = report["summary"]
    print(f"\n{'=' * 70}")
    print(f"  Backtest Alignment Report")
    print(f"{'=' * 70}")
    print(
        f"  JQ dates: {s['jq_dates']}  |  Local dates: {s['local_dates']}  |  Common: {s['common_dates']}"
    )

    if s["jq_only_dates"]:
        print(f"  JQ-only dates: {', '.join(s['jq_only_dates'][:5])}")
    if s["local_only_dates"]:
        print(f"  Local-only dates: {', '.join(s['local_only_dates'][:5])}")

    print(f"\n{'─' * 70}")
    print(f"  Aggregate Results")
    print(f"{'─' * 70}")

    level_labels = {
        "L1_pool": "L1 Stock Pool",
        "L2_raw_factors": "L2 Raw Factors",
        "L3_preprocessed": "L3 Preprocessed",
        "L4_composite": "L4 Composite Score",
        "L5_trades": "L5 Trades",
    }

    for level_key, label in level_labels.items():
        agg = report["aggregate"].get(level_key, "NO_DATA")
        if isinstance(agg, dict):
            icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(agg["overall"], "❓")
            print(
                f"  {icon} {label}: {agg['overall']} "
                f"(P={agg['PASS']} W={agg['WARN']} F={agg['FAIL']} / {agg['total']})"
            )
        else:
            print(f"  ❓ {label}: {agg}")

    # Per-date details for FAIL/WARN dates
    print(f"\n{'─' * 70}")
    print(f"  Date Details (FAIL/WARN only)")
    print(f"{'─' * 70}")

    shown = 0
    for date, date_result in sorted(report["per_date"].items()):
        has_issue = any(
            level.get("status") in ("FAIL", "WARN")
            for level in date_result["levels"].values()
        )
        if not has_issue:
            continue
        shown += 1
        if shown > 10:
            print(f"  ... (more dates with issues)")
            break

        print(f"\n  📅 {date}")
        for level_key, level_data in date_result["levels"].items():
            status = level_data.get("status", "?")
            if status in ("FAIL", "WARN"):
                icon = "❌" if status == "FAIL" else "⚠️"
                detail = ""
                if "spearman" in level_data and level_data["spearman"] is not None:
                    detail += f" Spearman={level_data['spearman']:.4f}"
                if "overlap_pct" in level_data:
                    detail += f" Overlap={level_data['overlap_pct']:.2%}"
                if (
                    "max_abs_diff" in level_data
                    and level_data["max_abs_diff"] is not None
                ):
                    detail += f" MaxDiff={level_data['max_abs_diff']:.6f}"
                if level_data.get("top10_overlap_pct") is not None:
                    detail += f" Top10={level_data['top10_overlap']} ({level_data['top10_overlap_pct']:.2%})"
                if (
                    "rank_match_pct" in level_data
                    and level_data["rank_match_pct"] is not None
                ):
                    detail += f" RankMatch={level_data['rank_match_pct']:.2%}"
                if (
                    "top_k_overlap_pct" in level_data
                    and level_data["top_k_overlap_pct"] is not None
                ):
                    detail += (
                        f" TopK={level_data['top_k_overlap']}/{level_data['top_k']}"
                    )
                if (
                    "holdings_overlap_pct" in level_data
                    and level_data["holdings_overlap_pct"] is not None
                ):
                    detail += f" Holdings={level_data['holdings_overlap']}/{level_data['jq_holdings']}"
                if level_data.get("degenerate_factors"):
                    detail += f" Degenerate={','.join(level_data['degenerate_factors'][:5])}"
                if level_data.get("jq_only_factors"):
                    detail += f" JQOnly={','.join(level_data['jq_only_factors'][:5])}"
                if level_data.get("local_only_factors"):
                    detail += f" LocalOnly={','.join(level_data['local_only_factors'][:5])}"
                if (
                    "target_overlap_pct" in level_data
                    and level_data["target_overlap_pct"] is not None
                ):
                    detail += f" Target={level_data['target_overlap_pct']:.2%}"
                print(
                    f"    {icon} {level_labels.get(level_key, level_key)}: {status}{detail}"
                )

    if shown == 0:
        has_no_data = any(
            agg == "NO_DATA"
            or (isinstance(agg, dict) and agg.get("NO_DATA", 0) > 0)
            for agg in report["aggregate"].values()
        )
        if report["per_date"] and not has_no_data:
            print("  ✅ All dates PASS across all levels")
        else:
            print("  ℹ️ No FAIL/WARN dates (some or all levels have NO_DATA)")


def main():
    parser = argparse.ArgumentParser(
        description="Compare JQ vs local backtest alignment"
    )
    parser.add_argument(
        "--jq", required=True, help="JQ parsed JSON (from parse_jq_backtest_log.py)"
    )
    parser.add_argument(
        "--local",
        required=True,
        help="Local parsed JSON (from parse_local_backtest_log.py)",
    )
    parser.add_argument(
        "--output",
        default="results/backtest_alignment_report.json",
        help="Output report path",
    )
    args = parser.parse_args()

    jq_data = json.loads(Path(args.jq).read_text(encoding="utf-8"))
    local_data = json.loads(Path(args.local).read_text(encoding="utf-8"))

    report = compare_all(jq_data, local_data)
    print_report(report)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nFull report saved to {out_path}")


if __name__ == "__main__":
    main()
