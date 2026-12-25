"""End-to-end deterministic NQ 1min full-report example (ETH & RTH + DuckDB readback)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backtest_and_analysis.bar_evaluation import (
    BAR_EVALUATION_TABLES,
    get_bar_evaluation_filter_options,
    query_bar_evaluation_detail,
    query_bar_evaluation_runs,
    summarize_bar_evaluation_db,
)
from utils.session_calendar import SessionCalendar

FACTOR_FILE = Path(__file__).resolve().parent / "full_report_factor.py"
START_DATE = "2026-12-01"
END_DATE = "2026-12-04"
SPLIT_CONFIG = {"train_end": "2026-12-02T22:00:00Z", "oos_start": "2026-12-02T23:00:00Z"}
HORIZONS = [1, 5, 15]
MISSING_HHMM = ("04:05", "15:02")
REQUIRED_DIAG_COLS = frozenset({
    "split", "split_purged_count", "bootstrap_method_version", "bootstrap_p_value",
    "bootstrap_p_value_reason", "direction_accuracy", "direction_up_baseline", "direction_lift",
    "return_p5", "return_p25", "return_p50", "return_p75", "return_p95",
    "return_mean_le_p5", "return_mean_le_p25", "return_mean_ge_p75", "return_mean_ge_p95",
})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_synthetic_nq_bars(output_csv: Path, *, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic multi-session 1m NQZ26 ETH bars with explicit gaps."""
    cal = SessionCalendar("CMEGlobex_Equity", START_DATE, END_DATE, rth_reference_calendar="NYSE")
    grid = cal.bar_grid("1m", START_DATE, END_DATE, view="ETH")
    n = len(grid)
    rng = np.random.default_rng(seed)

    # Persistent AR(1) latent drift + bar noise gives finite, non-degenerate positive IC.
    drift = np.zeros(n, dtype=float)
    drift_shock = rng.normal(0.0, 0.00018, size=n)
    bar_noise = rng.normal(0.0, 0.00045, size=n)
    open_jitter = rng.normal(0.0, 0.00006, size=n)
    for idx in range(1, n):
        drift[idx] = 0.90 * drift[idx - 1] + drift_shock[idx]

    opens, closes = np.empty(n, dtype=float), np.empty(n, dtype=float)
    prev_close = 20000.0
    for idx in range(n):
        bar_open = prev_close * (1.0 + open_jitter[idx]) if idx else prev_close
        bar_ret = drift[idx - 1] + bar_noise[idx] if idx else bar_noise[0]
        opens[idx] = round(bar_open, 2)
        closes[idx] = round(bar_open * (1.0 + bar_ret), 2)
        prev_close = closes[idx]

    highs = np.round(np.maximum(opens, closes) + np.abs(rng.normal(1.0, 1.2, size=n)), 2)
    lows = np.round(np.minimum(opens, closes) - np.abs(rng.normal(1.0, 1.2, size=n)), 2)
    bars = pd.DataFrame({
        "timestamp": grid["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": "NQZ26",
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": rng.integers(150, 1400, size=n, dtype=np.int64),
    })
    bars = bars.loc[~grid["timestamp_utc"].dt.strftime("%H:%M").isin(MISSING_HHMM)].reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(output_csv, index=False)
    return bars


def _write_slot_and_eval_configs(
    config_dir: Path, *, view: str, seed: int, n_boot: int, min_valid_replicates: int,
) -> Path:
    suffix = view.lower()
    example_dir = FACTOR_FILE.parent
    slot_cfg = yaml.safe_load((example_dir / f"slot_{suffix}.yaml").read_text(encoding="utf-8"))
    slot_cfg["slot_id"] = f"nq_intraday_full_{suffix}"
    slot_cfg["calendar"]["options"].update(start=START_DATE, end=END_DATE)
    slot_cfg["bar_feed"]["options"].update(
        paths=["../data/bars.csv"], source="synthetic_nq_full", data_version="nq-full-report-v1",
    )
    slot_path = config_dir / f"slot_{suffix}.yaml"
    slot_path.write_text(yaml.safe_dump(slot_cfg, sort_keys=False), encoding="utf-8")

    eval_cfg = json.loads((example_dir / f"eval_{suffix}.json").read_text(encoding="utf-8"))
    eval_cfg.update({
        "slot_config": str(slot_path),
        "factor_file": str(FACTOR_FILE),
        "factor_class": "NqMultiTimeframeMomentumFactor",
        "factor_id": "nq_mtf_momentum",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "horizons": HORIZONS,
        "min_ic_samples": 10,
        "split": SPLIT_CONFIG,
        "standardization": "zscore",
        "bootstrap": {
            "block_length": "auto", "n_boot": n_boot,
            "min_valid_replicates": min_valid_replicates, "seed": seed, "p_value": True,
        },
        "calibration_scenario": "positive_effect",
        "trial_selection": {"method": "holm"},
    })
    eval_path = config_dir / f"eval_{suffix}.json"
    eval_path.write_text(json.dumps(eval_cfg, indent=2) + "\n", encoding="utf-8")
    return eval_path


def _run_cli(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "tools.agent_harness.cli", *args],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=180, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CLI {' '.join(args)} failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}")
    payload = json.loads(proc.stdout)
    if not payload.get("ok"):
        raise RuntimeError(f"CLI {' '.join(args)} returned not ok: {payload}")
    return payload


_DIRECTION_FIELDS = ("hits", "denominator", "up_count", "accuracy", "up_baseline", "lift", "reason")
_RETURN_FIELDS = (
    "n_samples", "mean", "standard_error", "p5", "p25", "p50", "p75", "p95",
    "mean_le_p5", "mean_le_p25", "mean_ge_p75", "mean_ge_p95", "reason",
)


def _assert_csv_json_parity(
    context: str,
    row: dict[str, str],
    entry: dict[str, Any],
    checks: tuple[tuple[str, str, tuple[str, ...]], ...],
) -> None:
    for csv_prefix, json_key, fields in checks:
        section = entry[json_key]
        for field in fields:
            col = f"{csv_prefix}_{field}"
            if col not in row:
                raise AssertionError(f"{context}: missing CSV column {col}")
            expected = section[field]
            raw = row[col]
            if expected is None:
                if raw != "":
                    raise AssertionError(f"{context}: {col}={raw!r}, expected empty for null")
                continue
            if isinstance(expected, str):
                if raw != expected:
                    raise AssertionError(f"{context}: {col}={raw!r} != {expected!r}")
                continue
            try:
                matches = raw != "" and math.isclose(
                    float(raw), float(expected), rel_tol=1e-9, abs_tol=1e-12
                )
            except ValueError as exc:
                raise AssertionError(f"{context}: invalid numeric value {col}={raw!r}") from exc
            if not matches:
                raise AssertionError(f"{context}: {col}={raw!r} != {expected}")


def _verify_diagnostics_csv_parity(
    view: str, diag_report: dict[str, Any], diag_rows: list[dict[str, str]],
) -> None:
    """Verify diagnostics_report.csv matches summary.json across all 6 split*horizon pairs."""
    expected_pairs = {(s, h) for s in ("train", "oos") for h in HORIZONS}
    json_pairs = [(h["split"], h["horizon_bars"]) for h in diag_report["horizons"]]
    if len(json_pairs) != len(expected_pairs) or set(json_pairs) != expected_pairs:
        raise AssertionError(f"{view}: diagnostics JSON split/horizon pairs incomplete or duplicated: {json_pairs}")
    csv_pairs = {(r["split"], int(r["horizon_bars"])) for r in diag_rows}
    if csv_pairs != expected_pairs:
        raise AssertionError(f"{view}: diagnostics CSV split/horizon pairs mismatch: {csv_pairs}")
    overall_checks = (
        ("ic", "ic", ("spearman_ic",)),
        ("bootstrap", "bootstrap", ("lower", "upper")),
        ("direction", "direction", _DIRECTION_FIELDS),
        ("return", "return_distribution", _RETURN_FIELDS),
    )
    bucket_checks = (
        ("direction", "direction", _DIRECTION_FIELDS),
        ("return", "return_distribution", _RETURN_FIELDS),
    )
    for h_entry in diag_report["horizons"]:
        split_name, horizon = h_entry["split"], h_entry["horizon_bars"]
        ctx = f"{view}/{split_name}/h={horizon}"
        scoped = [r for r in diag_rows if r["split"] == split_name and int(r["horizon_bars"]) == horizon]
        overall_list = [r for r in scoped if r["scope"] == "overall"]
        if len(overall_list) != 1:
            raise AssertionError(f"{ctx}: expected 1 overall row")
        row = overall_list[0]
        if int(row["split_purged_count"]) != h_entry["split_purged_count"]:
            raise AssertionError(f"{ctx}: split_purged_count mismatch")
        _assert_csv_json_parity(ctx, row, h_entry, overall_checks)
        boot = h_entry["bootstrap"]
        if (
            row["bootstrap_method_version"] != boot["method_version"]
            or row["bootstrap_p_value"] != ""
            or row["bootstrap_p_value_reason"] != (boot["p_value_reason"] or "")
        ):
            raise AssertionError(f"{ctx}: bootstrap metadata mismatch")
        bucket_rows = [r for r in scoped if r["scope"] == "bucket"]
        expected_buckets = {str(k): v for k, v in h_entry["buckets"].items()}
        buckets_by_idx = {str(r["index"]): r for r in bucket_rows}
        if len(bucket_rows) != len(expected_buckets) or set(buckets_by_idx) != set(expected_buckets):
            raise AssertionError(
                f"{ctx}: bucket index mismatch: {sorted(buckets_by_idx)} != {sorted(expected_buckets)}"
            )
        for bucket_idx, bucket_entry in expected_buckets.items():
            _assert_csv_json_parity(f"{ctx}/b={bucket_idx}", buckets_by_idx[bucket_idx], bucket_entry, bucket_checks)
        phases = {int(r["index"]): r for r in scoped if r["scope"] == "offset"}
        if sorted(phases) != list(range(horizon)):
            raise AssertionError(f"{ctx}: missing offset phase rows")
        for phase, ic in h_entry["non_overlapping_ic"].items():
            if not math.isclose(float(phases[int(phase)]["ic_spearman_ic"]), ic["spearman_ic"], rel_tol=1e-9, abs_tol=1e-12):
                raise AssertionError(f"{ctx}/p={phase}: offset IC mismatch")


def _verify_view_payload(
    view: str, payload: dict[str, Any], view_dir: Path, *, min_valid_replicates: int,
) -> dict[str, Any]:
    gate = payload["metrics"].get("causal_gate")
    if not isinstance(gate, dict) or gate.get("status") != "passed":
        raise AssertionError(f"{view}: causal_gate did not pass: {gate}")

    expected_artifacts = {
        "per_bar_labels": view_dir / "per_bar_labels.csv",
        "ic_by_horizon": view_dir / "ic_by_horizon.csv",
        "quantile_stats": view_dir / "quantile_stats.csv",
        "evaluation_summary": view_dir / "summary.json",
        "diagnostics_report_csv": view_dir / "diagnostics_report.csv",
        "diagnostics_report_markdown": view_dir / "diagnostics_report.md",
    }
    recorded = {item["artifact_type"]: item for item in payload["artifacts"]}
    artifacts_out: dict[str, dict[str, Any]] = {}
    for kind, path in expected_artifacts.items():
        if not path.is_file():
            raise AssertionError(f"{view}: missing artifact {path}")
        digest = _sha256(path)
        if recorded.get(kind, {}).get("sha256") != digest:
            raise AssertionError(f"{view}: SHA-256 mismatch for {kind}")
        artifacts_out[kind] = {"path": str(path), "sha256": digest, "verified": True}

    summary = json.loads(expected_artifacts["evaluation_summary"].read_text(encoding="utf-8"))
    if summary.get("result_schema_version") != "bar_evaluation.v2":
        raise AssertionError(f"{view}: unexpected schema {summary.get('result_schema_version')}")
    if summary.get("return_unit") != "decimal":
        raise AssertionError(f"{view}: expected summary return_unit='decimal', got {summary.get('return_unit')}")
    if summary.get("trial_ledger") is None or not summary.get("interval_usability"):
        raise AssertionError(f"{view}: missing trial_ledger or interval_usability")

    splits = summary.get("splits", {})
    train_fit, oos_fit = splits.get("train", {}).get("fit_identity"), splits.get("oos", {}).get("fit_identity")
    if not train_fit or train_fit != oos_fit:
        raise AssertionError(f"{view}: train/oos fit_identity mismatch")

    diag_report = summary.get("diagnostics_report")
    if not isinstance(diag_report, dict) or diag_report.get("schema") != "time_series_diagnostics.v2":
        raise AssertionError(f"{view}: missing time_series_diagnostics.v2 report")
    if diag_report.get("return_unit") != "decimal":
        raise AssertionError(
            f"{view}: expected diagnostics_report return_unit='decimal', got {diag_report.get('return_unit')!r}"
        )
    diag_md = expected_artifacts["diagnostics_report_markdown"].read_text(encoding="utf-8")
    if not diag_md.strip():
        raise AssertionError(f"{view}: diagnostics_report.md is empty")
    if "Returns are in decimal." not in diag_md:
        raise AssertionError(f"{view}: diagnostics_report.md missing 'Returns are in decimal.'")
    with expected_artifacts["diagnostics_report_csv"].open(newline="", encoding="utf-8") as stream:
        diag_rows = list(csv.DictReader(stream))
    if not diag_rows or not REQUIRED_DIAG_COLS <= set(diag_rows[0]):
        raise AssertionError(f"{view}: diagnostics_report.csv missing expected columns")
    _verify_diagnostics_csv_parity(view, diag_report, diag_rows)

    split_metrics: dict[str, Any] = {}
    for split_name in ("train", "oos"):
        split_obj = splits[split_name]
        if split_obj.get("quantile_scheme") != "fitted_on_train":
            raise AssertionError(f"{view}/{split_name}: expected fitted_on_train")
        by_h = {row["horizon_bars"]: row for row in split_obj["horizons"]}
        split_metrics[split_name] = {}
        for h in HORIZONS:
            row = by_h[h]
            ic_val, n_obs = row["ic"]["spearman_ic"], row["ic"]["sample_count"]
            boot, usability = row["bootstrap"], row["interval_usability"]
            if n_obs < 512 or not math.isfinite(ic_val) or abs(ic_val) >= 1.0:
                raise AssertionError(f"{view}/{split_name}/h={h}: invalid IC={ic_val}, n={n_obs}")
            if boot.get("method_version") != "ts_boot_adaptive_v3_p" or boot.get("reason") is not None:
                raise AssertionError(f"{view}/{split_name}/h={h}: invalid bootstrap {boot}")
            if not (math.isfinite(boot["lower"]) and math.isfinite(boot["upper"]) and boot["lower"] < boot["upper"]):
                raise AssertionError(f"{view}/{split_name}/h={h}: invalid CI bounds {boot}")
            if boot.get("valid_replicates", 0) < min_valid_replicates:
                raise AssertionError(f"{view}/{split_name}/h={h}: valid_replicates={boot.get('valid_replicates')}")
            if boot.get("p_value") is not None or boot.get("p_value_reason") not in (
                "insufficient_replicates_for_pvalue", "outside_pvalue_calibration_domain",
            ):
                raise AssertionError(f"{view}/{split_name}/h={h}: unexpected p_value state {boot}")
            if not usability.get("descriptive_stats_usable"):
                raise AssertionError(f"{view}/{split_name}/h={h}: descriptive_stats_usable is False")
            if [int(k) for k in row["non_overlapping_ic"]] != list(range(h)):
                raise AssertionError(f"{view}/{split_name}/h={h}: missing non-overlapping phases")
            split_metrics[split_name][str(h)] = {
                "sample_count": n_obs,
                "spearman_ic": round(float(ic_val), 6),
                "bootstrap_ci": [round(float(boot["lower"]), 6), round(float(boot["upper"]), 6)],
                "p_value": boot["p_value"],
                "p_value_reason": boot["p_value_reason"],
                "split_purged_count": row["split_purged_count"],
                "direction_accuracy": round(float(row["direction"]["accuracy"]), 6),
            }

    return {
        "output_dir": str(view_dir),
        "identity_hash": payload["metrics"]["result_identity"]["identity_hash"],
        "causal_gate_status": gate["status"],
        "summary_return_unit": summary["return_unit"],
        "diagnostics_return_unit": diag_report["return_unit"],
        "fit_identity_sha256": train_fit["1min"]["NQZ26"]["sha256"],
        "fit_identity_consistent": True,
        "artifacts": artifacts_out,
        "splits": split_metrics,
    }


def _ensure_empty_output_dir(output_dir: Path) -> Path:
    raw_out = output_dir.expanduser()
    if raw_out.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {raw_out}")
    resolved_out = raw_out.resolve()
    if resolved_out.exists():
        if not resolved_out.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {resolved_out}")
        if any(resolved_out.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {resolved_out}. Choose a new or empty directory."
            )
    return resolved_out


def run_full_report(
    output_dir: Path,
    *,
    seed: int = 42,
    n_boot: int = 399,
    min_valid_replicates: int = 360,
    run_dry_readback: bool = True,
) -> dict[str, Any]:
    """Run ETH & RTH NQ 1m full-report evaluations and verify all artifacts + DuckDB."""
    resolved_out = _ensure_empty_output_dir(output_dir)
    config_dir = resolved_out / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    bars_df = generate_synthetic_nq_bars(resolved_out / "data" / "bars.csv", seed=seed)

    results_db = resolved_out / "evaluations.duckdb"
    harness_root = resolved_out / ".harness"
    view_summaries: dict[str, Any] = {}
    for view in ("ETH", "RTH"):
        eval_cfg = _write_slot_and_eval_configs(
            config_dir, view=view, seed=seed, n_boot=n_boot, min_valid_replicates=min_valid_replicates,
        )
        view_dir = resolved_out / view.lower()
        payload = _run_cli([
            "time-series-analysis", "--config", str(eval_cfg),
            "--output-dir", str(view_dir),
            "--output-root", str(harness_root / view.lower()),
            "--diagnostics-report", "--results-db", str(results_db),
        ])
        view_summaries[view] = _verify_view_payload(
            view, payload, view_dir, min_valid_replicates=min_valid_replicates,
        )

    expected_hashes = {info["identity_hash"] for info in view_summaries.values()}
    db_summary = summarize_bar_evaluation_db(results_db)
    if not db_summary["all_tables_exist"] or db_summary["run_count"] != 2:
        raise AssertionError(f"Unexpected DuckDB summary: {db_summary}")
    if run_dry_readback:
        _run_cli([
            "read-bar-evaluations", "--results-db", str(results_db),
            "--output-root", str(harness_root), "--dry-run",
        ])
    read_metrics = _run_cli([
        "read-bar-evaluations", "--results-db", str(results_db), "--output-root", str(harness_root),
    ])["metrics"]
    cli_hashes = {r["identity_hash"] for r in read_metrics.get("runs", [])}
    if read_metrics.get("run_count") != 2 or cli_hashes != expected_hashes:
        raise AssertionError(f"CLI readback identity_hash mismatch: {cli_hashes} != {expected_hashes}")

    filters = get_bar_evaluation_filter_options(results_db)
    stored_runs = query_bar_evaluation_runs(results_db, factor_name="nq_mtf_momentum")
    store_hashes = {r["identity_hash"] for r in stored_runs}
    if store_hashes != expected_hashes or any(
        len(query_bar_evaluation_detail(results_db, h)["split_metrics"]) != 6 for h in store_hashes
    ):
        raise AssertionError(f"Store identity_hash/split_metrics mismatch: {store_hashes}")

    return {
        "ok": True,
        "output_dir": str(resolved_out),
        "generated_bar_rows": len(bars_df),
        "results_db": {
            "path": str(results_db),
            "tables": list(BAR_EVALUATION_TABLES),
            "all_tables_exist": db_summary["all_tables_exist"],
            "run_count": db_summary["run_count"],
            "filter_options": filters,
            "cli_readback_run_count": read_metrics["run_count"],
            "verified_identity_hashes": sorted(expected_hashes),
        },
        "views": view_summaries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the deterministic NQ 1m full-report ETH/RTH example.")
    parser.add_argument("--output-dir", required=True, help="Output directory for synthetic data and all reports")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--n-boot", type=int, default=399, help="Adaptive bootstrap replicate count")
    parser.add_argument("--min-valid-replicates", type=int, default=360, help="Min valid bootstrap replicates")
    args = parser.parse_args(argv)
    summary = run_full_report(
        Path(args.output_dir), seed=args.seed, n_boot=args.n_boot, min_valid_replicates=args.min_valid_replicates,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
