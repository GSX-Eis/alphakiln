"""Shared DuckDB fixture helpers for dashboard tests."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import duckdb

from backtest_and_analysis.bar_evaluation import schema as be_schema
from utils.contracts.bar_contracts import sha256_file


def create_bar_evaluation_tables(conn: duckdb.DuckDBPyConnection) -> None:
    """Create standard `bar_evaluation_*` tables on an open DuckDB connection."""
    be_schema._create_tables(conn)


def _json_arg(val: Any, default_json: str) -> str:
    if val is None:
        return default_json
    if isinstance(val, str):
        return val
    return json.dumps(dict(val) if isinstance(val, Mapping) else list(val))


def insert_run_row(
    conn: duckdb.DuckDBPyConnection, *, identity_hash: str, factor_id: str | None = None, slot_id: str | None = None,
    analysis_mode: str = "cross_sectional", frequency: str = "5min", calendar_id: str = "XNYS", config_hash: str = "cfg",
    data_identity: Mapping[str, Any] | str | None = None, result_schema_version: str = "bar_evaluation.v2",
    exclusion_summary: Mapping[str, Any] | str | None = None, artifacts: Mapping[str, tuple[str, str]] | None = None,
    has_split: bool = True, split_config: Mapping[str, Any] | str | None = None,
    trial_ledger: Mapping[str, Any] | str | None = None, calibration_summary: Sequence[Any] | str | None = None,
) -> None:
    """Insert a `bar_evaluation_runs` row with sensible defaults."""
    arts = artifacts or {k: (ch, "0") for k, ch in (("summary", "a"), ("per_bar_labels", "b"), ("ic_by_horizon", "c"), ("quantile_stats", "d"))}
    conn.execute(
        "INSERT INTO bar_evaluation_runs (identity_hash, analysis_mode, frequency, calendar_id, calendar_hash, config_hash, "
        "input_file_hashes, data_identity, code_version, result_schema_version, exclusion_summary, summary_path, summary_sha256, "
        "per_bar_labels_path, per_bar_labels_sha256, ic_by_horizon_path, ic_by_horizon_sha256, quantile_stats_path, quantile_stats_sha256, "
        "ingested_at_utc, has_split, split_config_json, trial_ledger_json, calibration_summary_json, factor_id, slot_id) "
        "VALUES (?, ?, ?, ?, 'ch', ?, '{}', ?, 'v1', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, now(), ?, ?, ?, ?, ?, ?)",
        [identity_hash, analysis_mode, frequency, calendar_id, config_hash, _json_arg(data_identity, "{}"),
         result_schema_version, _json_arg(exclusion_summary, "{}"), *arts["summary"], *arts["per_bar_labels"],
         *arts["ic_by_horizon"], *arts["quantile_stats"], has_split, _json_arg(split_config, "{}"),
         _json_arg(trial_ledger, "{}"), _json_arg(calibration_summary, "[]"), factor_id, slot_id],
    )


def insert_split_metrics(conn: duckdb.DuckDBPyConnection, rows: Sequence[Mapping[str, Any]]) -> None:
    """Insert rows into `bar_evaluation_split_metrics` from dict specs."""
    conn.executemany(
        "INSERT INTO bar_evaluation_split_metrics (identity_hash, row_index, split, frequency, instrument_id, horizon_bars, "
        "split_purged_count, ic, n_observations, interval_method, interval_lower, interval_upper, calibration_status, "
        "descriptive_stats_usable, significance_interpretation_usable, p_value, adjusted_p_value, inference_adjusted_p_value, "
        "significant, metrics_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r["identity_hash"], r["row_index"], r["split"], r.get("frequency", "5min"), r.get("instrument_id"),
          r.get("horizon_bars", 1), r.get("split_purged_count", 0), r.get("ic", 0.1), r.get("n_observations", 100),
          r.get("interval_method", "hac"), r.get("interval_lower"), r.get("interval_upper"),
          r.get("calibration_status", "uncalibrated"), r.get("descriptive_stats_usable", True),
          r.get("significance_interpretation_usable", False), r.get("p_value"), r.get("adjusted_p_value"),
          r.get("inference_adjusted_p_value"), r.get("significant"), _json_arg(r.get("metrics_json"), "{}"))
         for r in rows],
    )


def insert_ic_rows(conn: duckdb.DuckDBPyConnection, rows: Sequence[Mapping[str, Any]]) -> None:
    """Insert rows into `bar_evaluation_ic` from dict specs."""
    conn.executemany(
        "INSERT INTO bar_evaluation_ic (identity_hash, row_index, analysis_mode, scope, instrument_id, frequency, horizon_bars, "
        "total_count, valid_count, excluded_count, exclusion_counts, spearman_ic, non_overlapping_ic, mean_spearman_ic, "
        "mean_ic, std_ic, icir, positive_ic_ratio) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r["identity_hash"], r["row_index"], r.get("analysis_mode", "cross_sectional"), r.get("scope", "overall"),
          r.get("instrument_id"), r.get("frequency", "5min"), r.get("horizon_bars", 1), r.get("total_count", 100),
          r.get("valid_count", 100), r.get("excluded_count", 0), _json_arg(r.get("exclusion_counts"), "{}"),
          r.get("spearman_ic"), r.get("non_overlapping_ic"), r.get("mean_spearman_ic"),
          r.get("mean_ic"), r.get("std_ic"), r.get("icir"), r.get("positive_ic_ratio"))
         for r in rows],
    )


def insert_quantile_rows(conn: duckdb.DuckDBPyConnection, rows: Sequence[Mapping[str, Any]]) -> None:
    """Insert rows into `bar_evaluation_quantiles` from dict specs."""
    conn.executemany(
        "INSERT INTO bar_evaluation_quantiles (identity_hash, row_index, analysis_mode, instrument_id, frequency, "
        "horizon_bars, quantile, sample_count, mean_return_pct, positive_ratio, quantile_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r["identity_hash"], r["row_index"], r.get("analysis_mode", "cross_sectional"), r.get("instrument_id"),
          r.get("frequency", "5min"), r.get("horizon_bars", 1), r["quantile"], r.get("sample_count", 20),
          r.get("mean_return_pct", 0.0), r.get("positive_ratio", 0.5), r.get("quantile_status", "ok"))
         for r in rows],
    )


def insert_cross_section_rows(
    conn: duckdb.DuckDBPyConnection, *, identity_hash: str, values: Sequence[float | None], frequency: str = "5min",
    horizon_bars: int = 1, start_ts: dt.datetime | None = None, step_minutes: int = 5,
    total_count: int = 10, valid_count: int = 9, excluded_count: int = 1,
) -> None:
    """Insert sequential `bar_evaluation_cross_sections` rows."""
    base = start_ts or dt.datetime(2026, 12, 1, 14, 30, tzinfo=dt.timezone.utc)
    conn.executemany(
        "INSERT INTO bar_evaluation_cross_sections (identity_hash, row_index, frequency, horizon_bars, signal_timestamp, "
        "total_count, valid_count, excluded_count, spearman_ic, cs_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ok')",
        [(identity_hash, idx, frequency, horizon_bars, base + dt.timedelta(minutes=step_minutes * idx),
          total_count, valid_count, excluded_count, val) for idx, val in enumerate(values)],
    )


def seed_v2_run(
    conn: duckdb.DuckDBPyConnection, tmp_root: Path, *, identity_hash: str, factor_id: str, slot_id: str,
    cal_status: str, sig_usable: bool, significant: bool, train_ic: float, oos_ic: float, purged: int = 3,
    n_cs: int = 15, null_cs_at_4: bool = False, include_split_buckets: bool = False,
    sources: Sequence[str] | None = None, exclusion_count: int = 4, ledger_extra: Mapping[str, Any] | None = None,
) -> None:
    """Seed a full `bar_evaluation.v2` factor run with artifacts, splits, IC, quantiles, and cross sections."""
    arts = {name: (str(p := tmp_root / f"{identity_hash}_{name}.dat"), (p.write_text(body, encoding="utf-8"), sha256_file(p))[1])
            for name, body in (("summary", '{"ok":true}'), ("per_bar_labels", "a,b\n1,2\n"), ("ic_by_horizon", "h\n1\n"), ("quantile_stats", "q\n1\n"))}
    if cal_status == "calibrated_pass":
        Path(arts["per_bar_labels"][0]).write_text("tampered", encoding="utf-8")
        Path(arts["ic_by_horizon"][0]).unlink()
    ledger = {"method": "holm", "alpha": 0.05, "best": [factor_id, 1],
              "candidates": [{"factor_id": factor_id, "horizon": 1, "statistic": train_ic, "p_value": 0.01,
                              "adjusted_p_value": 0.02, "inference_adjusted_p_value": 0.02, "significant": significant}],
              **(ledger_extra or {})}
    data_id: dict[str, Any] = {"db_id": "test_db", **({"sources": list(sources)} if sources is not None else {})}
    insert_run_row(conn, identity_hash=identity_hash, factor_id=factor_id, slot_id=slot_id, data_identity=data_id,
                   exclusion_summary={"nan_factor": exclusion_count, "total_excluded": exclusion_count}, artifacts=arts,
                   split_config={"train": {"train_end": "2026-12-01T15:00:00Z", "oos_start": "2026-12-01T15:05:00Z"}}, trial_ledger=ledger)
    m_split = ({"buckets": {str(q): {"mean": (q - 3) * 0.1, "n_times": 20} for q in range(1, 6)},
                "direction_by_bucket": {str(q): {"up_count": int(round(20 * (0.4 + 0.08 * q))), "denominator": 20} for q in range(1, 6)}}
               if include_split_buckets else {})
    insert_split_metrics(conn, [
        {"identity_hash": identity_hash, "row_index": idx, "split": sp, "split_purged_count": pc, "ic": icv,
         "interval_lower": icv - 0.03, "interval_upper": icv + 0.03, "calibration_status": cal_status,
         "significance_interpretation_usable": sig_usable, "p_value": 0.01, "adjusted_p_value": 0.02,
         "inference_adjusted_p_value": 0.02, "significant": sg, "metrics_json": m_split}
        for idx, (sp, icv, pc, sg) in enumerate((("train", train_ic, purged, significant), ("oos", oos_ic, 0, None)))
    ])
    insert_ic_rows(conn, [{"identity_hash": identity_hash, "row_index": idx, "horizon_bars": h, "total_count": 120,
                           "valid_count": 108, "excluded_count": 12, "exclusion_counts": {"nan_factor": 12},
                           "mean_ic": train_ic / h, "std_ic": 0.05, "icir": (train_ic / h) / 0.05, "positive_ic_ratio": 0.65}
                          for idx, h in enumerate((1, 5))])
    insert_quantile_rows(conn, [{"identity_hash": identity_hash, "row_index": q - 1, "quantile": q,
                                 "mean_return_pct": (q - 3) * 0.1, "positive_ratio": 0.4 + 0.08 * q} for q in range(1, 6)])
    insert_cross_section_rows(conn, identity_hash=identity_hash,
                              values=[None if (null_cs_at_4 and t == 4) else float(train_ic + 0.01 * math.sin(t + len(factor_id))) for t in range(n_cs)])


def create_daily_legacy_results(
    conn: duckdb.DuckDBPyConnection,
    rows: Sequence[tuple[str, dt.date, str | None, int, int | None, float | None, float | None, float | None]],
) -> None:
    """Create `factor_analysis_results` and insert daily legacy rows."""
    conn.execute("CREATE TABLE factor_analysis_results (factor_name VARCHAR, date DATE, code VARCHAR, period INTEGER, quantile INTEGER, ic DOUBLE, ir DOUBLE, return DOUBLE)")
    conn.executemany("INSERT INTO factor_analysis_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)


def create_factor_values(conn: duckdb.DuckDBPyConnection, rows: Sequence[tuple[dt.date | str, str, str, float]]) -> None:
    """Create `factor_values` and insert factor panel rows."""
    conn.execute("CREATE TABLE factor_values (date DATE, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE)")
    conn.executemany("INSERT INTO factor_values VALUES (?, ?, ?, ?)", rows)
