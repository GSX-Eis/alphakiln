#!/usr/bin/env python3
"""Compare cloud values with a frozen CSV or an exact output artifact binding.

Run via module entrypoint, for example:
    python -m tools.alignment.compare_factors --factor F \
        --cloud-csv cloud.csv --local-csv frozen_local.csv
    python -m tools.alignment.compare_factors --factor F \
        --cloud-csv cloud.csv --data-bindings bindings.json --local-factor F_pool
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

if __package__:
    from ._evidence import evaluate_paired_spearman
else:
    try:
        from tools.alignment._evidence import evaluate_paired_spearman
    except ImportError:
        from _evidence import evaluate_paired_spearman


def _worst_date_sort_key(item: Dict) -> tuple[int, float, float, str]:
    """Order worst dates with degenerate mismatches first, then lowest Spearman, then largest abs diff."""
    rho = item.get("spearman", float("nan"))
    rho_finite = isinstance(rho, (int, float)) and bool(np.isfinite(rho))
    is_degenerate = bool(item.get("degenerate_mismatch")) or not rho_finite
    mad = item.get("max_abs_diff", 0.0)
    mad_sort = (
        -float(mad)
        if isinstance(mad, (int, float)) and bool(np.isfinite(mad))
        else float("-inf")
    )
    return (
        0 if is_degenerate else 1,
        float("-inf") if is_degenerate else float(rho),
        mad_sort,
        str(item.get("date", "")),
    )


def load_cloud_data(csv_path: str, factor_name: str) -> pd.DataFrame:
    """Load cloud factor data from CSV dump."""
    df = pd.read_csv(csv_path, on_bad_lines="error")
    factor_df = df[df["factor"] == factor_name].copy()
    if factor_df.empty:
        available = sorted(df["factor"].unique().tolist())
        print(f"[ERROR] Factor '{factor_name}' not found in cloud CSV.")
        print(f"  Available: {available}")
    return factor_df


def load_local_data(db_path: str | None, factor_name: str, *, bindings=None,
                    local_factor_name: str | None = None) -> pd.DataFrame:
    """Read only the frozen output version; never guess a shared result version."""
    from utils.data_store import binding_contract, connect_output

    contract = binding_contract(bindings)
    output = contract.get("output_db")
    if not output or not contract.get("outputs", {}).get("factor_values"):
        raise ValueError("Supply frozen data bindings with output_db and outputs.factor_values, or --local-csv")
    if db_path and Path(db_path).resolve() != Path(output).resolve():
        raise ValueError("--db must match the frozen output_db binding")
    names = [local_factor_name] if local_factor_name else [
        factor_name + suffix for suffix in ("_small_cap_percentile_10", "_small_cap_9_rules", "")
    ]
    with connect_output(output, bindings=contract) as conn:
        found = conn.execute(
            "SELECT DISTINCT factor_name FROM factor_values WHERE factor_name IN ("
            + ",".join("?" for _ in names) + ")", names,
        ).fetchall()
        if len(found) > 1:
            raise ValueError("Multiple pool factors match; specify --local-factor with the exact name")
        name = found[0][0] if found else names[0]
        frame = conn.execute(
            "SELECT CAST(date AS DATE)::VARCHAR AS date, stock_code AS code, factor_value AS value "
            "FROM factor_values WHERE factor_name = ? ORDER BY date, stock_code", [name],
        ).fetchdf()
    if frame.duplicated(["date", "code"]).any():
        raise ValueError("Bound factor contains duplicate date/code rows")
    return frame


def compare_single_factor(
    cloud_df: pd.DataFrame,
    local_df: pd.DataFrame,
    factor_name: str,
) -> Dict:
    """Compare cloud vs local for a single factor."""
    result = {
        "factor": factor_name,
        "cloud_rows": len(cloud_df),
        "local_rows": len(local_df),
        "status": "UNKNOWN",
        "daily_stats": [],
        "summary": {},
    }

    if cloud_df.empty or local_df.empty:
        result["status"] = "NO_DATA"
        return result

    cloud_df = cloud_df.copy()
    local_df = local_df.copy()
    for frame in (cloud_df, local_df):
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        if frame.duplicated(["date", "code"]).any():
            result["status"] = "INVALID_DATA"
            return result
    cloud_dates_set = set(cloud_df["date"].unique())
    paired_outer = cloud_df[["date", "code", "value"]].merge(
        local_df[["date", "code", "value"]],
        on=["date", "code"],
        how="outer",
        indicator=True,
        suffixes=("_cloud", "_local"),
    )
    in_cloud_dates = paired_outer["date"].isin(cloud_dates_set)
    result["local_extra_dates_rows"] = int((~in_cloud_dates).sum())
    paired = paired_outer.loc[in_cloud_dates]
    result["local_extra_rows_in_cloud_dates"] = int(
        paired["_merge"].eq("right_only").sum()
    )
    coverage = paired["_merge"].eq("both")
    missingness = paired.value_cloud.isna() == paired.value_local.isna()
    numerical = np.isclose(
        paired.value_cloud.to_numpy(dtype=float),
        paired.value_local.to_numpy(dtype=float),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )
    result["coverage_match"] = bool(len(paired) and coverage.all())
    result["missingness_match"] = bool(
        len(paired) and coverage.all() and missingness.all()
    )
    result["numerical_match"] = bool(len(paired) and coverage.all() and numerical.all())
    extra_local_rows = paired.loc[paired["_merge"].eq("right_only")].sort_values(
        ["date", "code"], kind="mergesort"
    )
    differences = paired.loc[~(coverage & missingness & numerical)].sort_values(
        ["date", "code"], kind="mergesort"
    )
    if not extra_local_rows.empty:
        first = extra_local_rows.iloc[0]
        result["first_difference"] = {
            "date": str(first.date),
            "code": str(first.code),
            "stage": "factor",
            "reason": "extra_local_row",
        }
    elif not differences.empty:
        first = differences.iloc[0]
        if first["_merge"] == "left_only":
            reason = "missing_row"
        elif pd.isna(first.value_cloud) != pd.isna(first.value_local):
            reason = "missing_value"
        else:
            reason = "numerical_mismatch"
        result["first_difference"] = {
            "date": str(first.date),
            "code": str(first.code),
            "stage": "factor",
            "reason": reason,
        }
    both_paired = paired.loc[paired["_merge"].eq("both")]
    one_sided_nan_dates: dict[str, pd.DataFrame] = {}
    for date, pgroup in both_paired.groupby("date"):
        n_cloud_valid = int(pgroup["value_cloud"].notna().sum())
        n_local_valid = int(pgroup["value_local"].notna().sum())
        if (n_cloud_valid == 0) != (n_local_valid == 0):
            one_sided_nan_dates[str(date)] = pgroup
    result["tolerance"] = {"rtol": 1e-6, "atol": 1e-6}
    valid_cloud = cloud_df.dropna(subset=["value"])
    valid_local = local_df.dropna(subset=["value"])
    result["cloud_valid_rows"] = len(valid_cloud)
    result["local_valid_rows"] = len(valid_local)

    # Merge on date + code
    merged = pd.merge(
        valid_cloud[["date", "code", "value"]],
        valid_local[["date", "code", "value"]],
        on=["date", "code"],
        how="inner",
        suffixes=("_cloud", "_local"),
    )

    result["merged_rows"] = len(merged)

    # Only non-null factor observations belong in the overlap gate.  The cloud
    # dump also contains NaN placeholder rows for every stock in the pool.
    cloud_dates = pd.to_datetime(valid_cloud["date"], errors="coerce")
    local_dates = pd.to_datetime(valid_local["date"], errors="coerce")
    lmin, lmax = local_dates.min(), local_dates.max()
    if pd.notna(lmin) and pd.notna(lmax):
        in_range = (cloud_dates >= lmin) & (cloud_dates <= lmax)
        result["cloud_rows_in_local_range"] = int(in_range.sum())
        result["local_date_min"] = str(lmin.date())
        result["local_date_max"] = str(lmax.date())
    else:
        result["cloud_rows_in_local_range"] = int(len(valid_cloud))
        result["local_date_min"] = None
        result["local_date_max"] = None
    _civ = result["cloud_rows_in_local_range"]
    result["stock_pool_overlap"] = (
        (len(merged) / _civ) if _civ else (0.0 if one_sided_nan_dates else None)
    )

    if merged.empty and not one_sided_nan_dates:
        result["status"] = "NO_OVERLAP"
        return result

    # Per-date statistics
    daily_stats = []
    for date, group in merged.groupby("date"):
        group = group.dropna(subset=["value_cloud", "value_local"])
        cv = group["value_cloud"].to_numpy(dtype=float)
        lv = group["value_local"].to_numpy(dtype=float)

        if len(group) < 5:
            finite_mask = np.isfinite(cv) & np.isfinite(lv)
            cv = cv[finite_mask]
            lv = lv[finite_mask]
            if len(cv) < 2:
                continue

        # Rank on the stated 1e-6 alignment precision while keeping abs_diff
        # unrounded as a diagnostic indicator.
        spearman, degenerate_mismatch = evaluate_paired_spearman(
            cv, lv, atol=1e-6, round_decimals=6
        )
        if len(group) < 5 and not degenerate_mismatch:
            continue

        abs_diff = np.abs(cv - lv)

        daily_stats.append(
            {
                "date": date,
                "n_stocks": len(cv),
                "spearman": round(spearman, 6) if spearman is not None else float("nan"),
                "degenerate_mismatch": degenerate_mismatch,
                "mean_abs_diff": round(float(np.mean(abs_diff)), 8),
                "max_abs_diff": round(float(np.max(abs_diff)), 8),
                "exact_match_1e6": round(float((abs_diff < 1e-6).mean()), 4),
                "exact_match_1e4": round(float((abs_diff < 1e-4).mean()), 4),
            }
        )

    for date, pgroup in sorted(one_sided_nan_dates.items()):
        daily_stats.append(
            {
                "date": date,
                "n_stocks": int(len(pgroup)),
                "spearman": float("nan"),
                "degenerate_mismatch": True,
                "mean_abs_diff": float("nan"),
                "max_abs_diff": float("nan"),
                "exact_match_1e6": 0.0,
                "exact_match_1e4": 0.0,
            }
        )
    daily_stats.sort(key=lambda item: str(item["date"]))
    result["daily_stats"] = daily_stats

    if not daily_stats:
        result["status"] = "INSUFFICIENT_DATA"
        return result

    worst = min(daily_stats, key=_worst_date_sort_key)
    worst_date = str(worst["date"])
    worst_rows = merged[merged["date"].astype(str) == worst_date].copy()
    if not worst_rows.empty:
        if len(worst_rows) < 5:
            worst_rows = worst_rows[
                np.isfinite(worst_rows["value_cloud"])
                & np.isfinite(worst_rows["value_local"])
            ].copy()
        worst_rows["abs_diff"] = np.abs(
            worst_rows["value_cloud"] - worst_rows["value_local"]
        )
        largest = worst_rows.nlargest(10, "abs_diff")
        largest_diffs = [
            {
                "code": str(row.code),
                "cloud": float(row.value_cloud),
                "local": float(row.value_local),
                "abs_diff": float(row.abs_diff),
            }
            for row in largest.itertuples()
        ]
    else:
        fallback = (
            both_paired[both_paired["date"].astype(str) == worst_date]
            .sort_values("code", kind="mergesort")
            .head(10)
        )
        largest_diffs = [
            {
                "code": str(row.code),
                "cloud": float(row.value_cloud) if pd.notna(row.value_cloud) else None,
                "local": float(row.value_local) if pd.notna(row.value_local) else None,
                "abs_diff": None,
            }
            for row in fallback.itertuples()
        ]
    result["worst_date_diagnosis"] = {
        **worst,
        "date": worst_date,
        "largest_stock_differences": largest_diffs,
    }

    # Summary
    df_stats = pd.DataFrame(daily_stats)
    degenerate_mask = df_stats["degenerate_mismatch"].astype(bool)
    n_degenerate = int(degenerate_mask.sum())
    if n_degenerate > 0:
        avg_spearman = float("nan")
        min_spearman = float("nan")
        median_spearman = float("nan")
    else:
        avg_spearman = float(df_stats["spearman"].mean())
        min_spearman = float(df_stats["spearman"].min())
        median_spearman = float(df_stats["spearman"].median())
    avg_mad = float(df_stats["mean_abs_diff"].mean())
    max_mad = float(df_stats["max_abs_diff"].max())
    result["summary"] = {
        "avg_spearman": round(avg_spearman, 6) if np.isfinite(avg_spearman) else float("nan"),
        "min_spearman": round(min_spearman, 6) if np.isfinite(min_spearman) else float("nan"),
        "median_spearman": round(median_spearman, 6) if np.isfinite(median_spearman) else float("nan"),
        "avg_mean_abs_diff": round(avg_mad, 8) if np.isfinite(avg_mad) else float("nan"),
        "max_max_abs_diff": round(max_mad, 8) if np.isfinite(max_mad) else float("nan"),
        "n_dates": len(daily_stats),
        "n_dates_degenerate_mismatch": n_degenerate,
        "n_dates_spearman_lt_099": int(
            (degenerate_mask | (df_stats["spearman"] < 0.99)).sum()
        ),
        "n_dates_spearman_lt_095": int(
            (degenerate_mask | (df_stats["spearman"] < 0.95)).sum()
        ),
    }

    # Determine status
    if (
        n_degenerate == 0
        and np.isfinite(avg_spearman)
        and np.isfinite(min_spearman)
        and avg_spearman > 0.99
        and min_spearman > 0.95
        and result["coverage_match"]
        and result["numerical_match"]
        and result["missingness_match"]
    ):
        result["status"] = "PASS"
    elif (
        n_degenerate == 0
        and np.isfinite(min_spearman)
        and result["coverage_match"]
        and result["numerical_match"]
        and result["missingness_match"]
        and min_spearman >= 0.90
    ):
        result["status"] = "WARN"
    else:
        result["status"] = "FAIL"

    return result


def generate_report(results: List[Dict], output_dir: str) -> str:
    """Generate markdown comparison report."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Factor Alignment Comparison Report",
        "",
        f"> Generated: {now}",
        "",
        "## Summary",
        "",
        "| Factor | Status | Avg Spearman | Min Spearman | Overlap (in-range) | Dates |",
        "|--------|--------|-------------|-------------|--------------------|-------|",
    ]

    for r in results:
        s = r.get("summary", {})
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(r["status"], "❓")
        ov = r.get("stock_pool_overlap")
        ov_str = f"{ov:.4f}" if isinstance(ov, (int, float)) else "N/A"
        lines.append(
            f"| `{r['factor']}` | {icon} {r['status']} | "
            f"{s.get('avg_spearman', 'N/A')} | {s.get('min_spearman', 'N/A')} | "
            f"{ov_str} | {s.get('n_dates', 0)} |"
        )

    # Per-factor details
    for r in results:
        if not r.get("daily_stats"):
            continue

        lines.extend(
            [
                "",
                "---",
                "",
                f"## {r['factor']} ({r['status']})",
                "",
            ]
        )

        # Worst dates (degenerate mismatches first, then lowest Spearman)
        worst = sorted(r["daily_stats"], key=_worst_date_sort_key)[:10]

        lines.extend(
            [
                "### Worst Dates (by Spearman)",
                "",
                "| Date | Stocks | Spearman | Mean Diff | Max Diff |",
                "|------|--------|----------|-----------|----------|",
            ]
        )
        for row in worst:
            rho = row["spearman"]
            rho_str = (
                f"{rho:.4f}"
                if isinstance(rho, (int, float)) and np.isfinite(rho)
                else "NaN (degenerate)"
            )
            mean_diff = row["mean_abs_diff"]
            max_diff = row["max_abs_diff"]
            mean_str = (
                f"{mean_diff:.2e}"
                if isinstance(mean_diff, (int, float)) and np.isfinite(mean_diff)
                else "NaN"
            )
            max_str = (
                f"{max_diff:.2e}"
                if isinstance(max_diff, (int, float)) and np.isfinite(max_diff)
                else "NaN"
            )
            lines.append(
                f"| {row['date']} | {row['n_stocks']} | {rho_str} | "
                f"{mean_str} | {max_str} |"
            )

    # Decision tree
    lines.extend(
        [
            "",
            "---",
            "",
            "## Next Steps",
            "",
            "```",
            "IF status == PASS (numeric, missingness, rank and coverage gates):",
            "    → Retain evidence; independent input, strategy and publication gates still apply",
            "",
            "IF status == WARN (min Spearman 0.90~0.95):",
            "    → Check floating point precision (Numba JIT vs Python)",
            "    → Check NaN handling differences",
            "    → May be acceptable if Top-N overlap is high",
            "",
            "IF status == FAIL (min Spearman < 0.90):",
            "    → Run find_max_diff.py to identify worst date",
            "    → Add debug logs (see references/log_templates.md)",
            "    → Re-run Phase 2-4 with debug logs",
            "    → Compare logs to find root cause",
            "```",
        ]
    )

    report_path = output_path / "alignment_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Report: {report_path}")

    # Save JSON
    json_path = output_path / "alignment_results.json"
    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"[OK] JSON: {json_path}")

    return str(report_path)


def main():
    parser = argparse.ArgumentParser(description="Compare cloud vs local factor values")
    parser.add_argument(
        "--factor", required=True, help="Factor name(s), comma-separated"
    )
    parser.add_argument("--cloud-csv", required=True, help="Cloud factor dump CSV path")
    parser.add_argument(
        "--db", help="Optional output path; must match frozen bindings"
    )
    parser.add_argument(
        "--output", default="outputs/alignment/report/", help="Output dir"
    )

    parser.add_argument(
        "--local-csv", help="Frozen local computation output with date,code,value columns"
    )
    parser.add_argument("--data-bindings", help="Harness frozen data bindings JSON")
    parser.add_argument("--local-factor", help="Exact local factor name including pool suffix")
    args = parser.parse_args()
    if args.local_csv and (args.db or args.data_bindings or args.local_factor):
        parser.error("--local-csv cannot be combined with database selection options")
    bindings = json.loads(Path(args.data_bindings).read_text()) if args.data_bindings else None
    factor_names = [f.strip() for f in args.factor.split(",")]
    if (args.local_csv or args.local_factor) and len(factor_names) != 1:
        parser.error("--local-csv / --local-factor requires one factor")

    all_results = []
    for factor_name in factor_names:
        print(f"\n{'=' * 60}")
        print(f"Comparing: {factor_name}")
        print(f"{'=' * 60}")

        cloud_df = load_cloud_data(args.cloud_csv, factor_name)
        local_df = (
            pd.read_csv(args.local_csv)
            if args.local_csv
            else load_local_data(args.db, factor_name, bindings=bindings, local_factor_name=args.local_factor)
        )
        Path(args.output).mkdir(parents=True, exist_ok=True)
        local_df.to_csv(
            Path(args.output) / (factor_name + "_local_snapshot.csv"), index=False
        )
        result = compare_single_factor(cloud_df, local_df, factor_name)
        all_results.append(result)

        # Print summary
        s = result.get("summary", {})
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(result["status"], "❓")
        print(f"\n  {icon} {result['status']}")
        if s:
            print(f"  Avg Spearman: {s.get('avg_spearman', 'N/A')}")
            print(f"  Min Spearman: {s.get('min_spearman', 'N/A')}")
            print(f"  Dates < 0.99: {s.get('n_dates_spearman_lt_099', 0)}")

    report_path = generate_report(all_results, args.output)

    print(f"\n{'=' * 60}")
    print("OVERALL RESULT")
    print(f"{'=' * 60}")
    for r in all_results:
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(r["status"], "❓")
        print(f"  {r['factor']}: {icon} {r['status']}")
    print(f"\nReport: {report_path}")
    return 0 if all(r["status"] == "PASS" for r in all_results) else 4


if __name__ == "__main__":
    raise SystemExit(main())
