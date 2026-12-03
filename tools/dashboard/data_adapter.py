"""Unified read-only DuckDB adapter for the AlphaKiln dashboard."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np
import pandas as pd

from utils.bar_evaluation import BarEvaluationPreconditionError
from utils.bar_evaluation.readonly_facade import (
    BAR_EVALUATION_BASE_TABLES,
    fetch_grouped_evaluation_tables,
    frequency_matches,
    open_read_only,
    query_runs_on_connection,
    resolve_legacy_factor_id,
)
from utils.contracts.bar_contracts import sha256_file
from utils.market_factor.store import MarketFactorValueStore

from . import analytics as da

_SOURCE_BUILD_KEYS = ("db_id", "profile_hash", "market_domain", "slot_data_fingerprint",
                      "build_id", "build_ids", "roll_build_ids", "sources", "data_versions", "continuous_futures")
_ARTIFACT_FIELDS = ("summary", "per_bar_labels", "ic_by_horizon", "quantile_stats")
_SNAPSHOT_CACHE_MAXSIZE = 12
_SNAPSHOT_CACHE_LOCK = threading.Lock()
_SNAPSHOT_CACHE: OrderedDict[tuple[Path, int, int], dict[str, Any]] = OrderedDict()


def _table_set(conn: Any) -> set[str]:
    return {row[0] for row in conn.execute("SHOW TABLES").fetchall()}


def _clean_filter(filters: Mapping[str, Any] | None, key: str) -> str | None:
    text = str(val).strip() if isinstance((val := (filters or {}).get(key)), str) else ""
    return None if not text or text.lower() == "all" else text


def _resolve_factor_id(run: Mapping[str, Any]) -> tuple[str | None, str]:
    data_id = run.get("data_identity") if isinstance(run.get("data_identity"), Mapping) else {}
    fid = run.get("factor_id") or data_id.get("factor_id")
    if not (isinstance(fid, str) and fid.strip()):
        ledger = run.get("trial_ledger_json")
        fid = resolve_legacy_factor_id(
            json.dumps(ledger) if ledger is not None else None,
            str(run.get("summary_path") or ""), str(run.get("summary_sha256") or ""),
        )
    resolved = str(fid).strip() if isinstance(fid, str) and fid.strip() else None
    display = str(run.get("display_name") or resolved or run.get("run_id") or str(run["identity_hash"])[:12])
    return resolved, display


def _ic_point(row: Mapping[str, Any] | None) -> float | None:
    return next((val for k in ("mean_ic", "spearman_ic", "mean_spearman_ic", "median_ic", "median_spearman_ic")
                 if row and (val := da._finite_float(row.get(k))) is not None), None)


def _finite_series(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    return vals[np.isfinite(vals)]


def _first_finite(mapping: Mapping[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(mapping, Mapping):
        return None
    for k in keys:
        if (val := da._finite_float(mapping.get(k))) is not None:
            return val
    return None


def _extract_non_overlapping_ic(
    container: Any, *, value_keys: tuple[str, ...] = ("spearman_ic", "mean", "mean_ic"),
) -> float | None:
    if (scalar := da._finite_float(container)) is not None:
        return scalar
    if not isinstance(container, Mapping) or not container:
        return None
    for phase_key in (0, "0"):
        if phase_key in container:
            entry = container[phase_key]
            return _first_finite(entry, *value_keys) if isinstance(entry, Mapping) else da._finite_float(entry)
    for k in sorted(container, key=lambda x: (0, int(x)) if str(x).lstrip("-").isdigit() else (1, str(x))):
        entry = container[k]
        val = _first_finite(entry, *value_keys) if isinstance(entry, Mapping) else da._finite_float(entry)
        if val is not None:
            return val
    return None


def _extract_non_overlapping_summary_ic(summary_obj: Any) -> float | None:
    if (scalar := da._finite_float(summary_obj)) is not None:
        return scalar
    if not isinstance(summary_obj, Mapping) or not summary_obj:
        return None
    if (direct := _first_finite(summary_obj, "mean", "mean_ic", "spearman_ic")) is not None:
        return direct
    return _extract_non_overlapping_ic(summary_obj, value_keys=("mean", "spearman_ic", "mean_ic"))


def _extract_split_spread_and_direction(metrics: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    if not isinstance(metrics, Mapping):
        return None, None
    spread_blk, dir_blk = metrics.get("spread"), metrics.get("direction")
    paired_spread = da._finite_float(spread_blk.get("mean")) if isinstance(spread_blk, Mapping) else None
    dir_acc = da._finite_float(dir_blk.get("accuracy")) if isinstance(dir_blk, Mapping) else None
    return paired_spread, dir_acc


def _match_freq(rows: Sequence[Mapping[str, Any]], freq: str | None) -> list[dict[str, Any]]:
    return [dict(r) for r in rows if freq is None or r.get("frequency") is None or frequency_matches([str(r["frequency"])], freq)]


def _load_daily_legacy(conn: Any, tables: set[str]) -> dict[str, Any]:
    """Normalize `factor_analysis_results` / `factor_monthly_results` into run-like dicts."""
    df = pd.DataFrame()
    if "factor_analysis_results" in tables:
        cols = {row[1] for row in conn.execute("PRAGMA table_info('factor_analysis_results')").fetchall()}
        if {"factor_name", "ic"} <= cols:
            ex = lambda c, fb: c if c in cols else fb
            df = pd.DataFrame(conn.execute(f"SELECT factor_name, CAST({ex('date', 'NULL')} AS VARCHAR), CAST({ex('period', '1')} AS BIGINT), CAST({ex('quantile', 'NULL')} AS BIGINT), ic, CAST({ex('ir', 'NULL')} AS DOUBLE), CAST({ex('return', 'NULL')} AS DOUBLE) FROM factor_analysis_results WHERE factor_name IS NOT NULL").fetchall(), columns=["factor_name", "ts", "horizon", "quantile", "ic", "ir", "ret"])
        elif "ic" in cols:
            df = pd.DataFrame([("daily_factor", None, 1, None, r[0], None, None) for r in conn.execute("SELECT ic FROM factor_analysis_results").fetchall()], columns=["factor_name", "ts", "horizon", "quantile", "ic", "ir", "ret"])
    if df.empty and "factor_monthly_results" in tables:
        df = pd.DataFrame(conn.execute("SELECT factor_name, year_month || '-01', period_days, NULL, monthly_ic, monthly_ir, NULL FROM factor_monthly_results WHERE factor_name IS NOT NULL ORDER BY factor_name, year_month").fetchall(), columns=["factor_name", "ts", "horizon", "quantile", "ic", "ir", "ret"])
    runs, ic_by_h, q_by_h, cs_by_h = [], {}, {}, {}
    for fname, grp in (df.groupby("factor_name", sort=True) if not df.empty else ()):
        fid = f"daily:{fname}"
        runs.append({"identity_hash": fid, "factor_id": str(fname), "display_name": str(fname), "analysis_mode": "cross_sectional", "frequency": "1d", "frequencies": ["1d"], "calendar_id": "daily", "slot_id": None, "return_unit": "decimal", "data_source": "daily_legacy", "has_split": False, "exclusion_summary": {}, "trial_ledger_json": None, "split_config_json": None, "calibration_summary_json": None})
        ic_rows, q_rows, cs_rows = [], [], []
        for horizon, pgrp in grp.groupby("horizon", sort=True):
            h = int(horizon) if pd.notna(horizon) else 1
            ic_df = pgrp[pgrp["quantile"].isna()] if pgrp["quantile"].isna().any() else pgrp
            q_df = pgrp[pgrp["quantile"].notna()]
            ics, irs = _finite_series(ic_df["ic"]), _finite_series(ic_df["ir"])
            mean_ic, std_ic = (float(ics.mean()) if not ics.empty else None), (float(ics.std(ddof=1)) if len(ics) >= 2 else None)
            icir = float(irs.mean()) if not irs.empty else (mean_ic / std_ic if (mean_ic is not None and std_ic and std_ic > 0) else None)
            ic_rows.append({"identity_hash": fid, "horizon_bars": h, "scope": "overall", "instrument_id": None, "frequency": "1d", "mean_ic": mean_ic, "std_ic": std_ic, "icir": icir, "positive_ic_ratio": float((ics > 0).mean()) if not ics.empty else None, "total_count": int(len(ic_df)), "valid_count": int(len(ics)), "excluded_count": int(len(ic_df) - len(ics)), "exclusion_counts": {}})
            for qnum, qgrp in (q_df.groupby("quantile", sort=True) if (not q_df.empty and q_df["ret"].notna().any()) else ()):
                rets = _finite_series(qgrp["ret"])
                q_rows.append({"horizon_bars": h, "frequency": "1d", "quantile": int(qnum), "sample_count": int(len(rets)), "mean_return_pct": float(rets.mean()) if not rets.empty else None, "median_return_pct": float(rets.median()) if not rets.empty else None, "positive_ratio": float((rets > 0).mean()) if not rets.empty else None, "quantile_status": "ok"})
            for dt_str, tgrp in (ic_df.dropna(subset=["ts"]).groupby("ts", sort=True) if ic_df["ts"].notna().any() else ()):
                t_ics = _finite_series(tgrp["ic"])
                cs_rows.append({"horizon_bars": h, "frequency": "1d", "signal_timestamp": da.json_safe(pd.Timestamp(str(dt_str))), "spearman_ic": float(t_ics.mean()) if not t_ics.empty else None})
        ic_by_h[fid], q_by_h[fid], cs_by_h[fid] = ic_rows, q_rows, cs_rows
    return {"mode": "daily_legacy" if runs else "empty", "runs": runs, "splits": {}, "ic": ic_by_h, "quantiles": q_by_h, "cross_sections": cs_by_h, "tables": tables}


def _clear_snapshot_cache() -> None:
    """Clear the bounded in-process DuckDB snapshot cache (intended for tests)."""
    with _SNAPSHOT_CACHE_LOCK:
        _SNAPSHOT_CACHE.clear()


def _load_snapshot_uncached(db_path: str | Path) -> dict[str, Any]:
    with open_read_only(db_path) as conn:
        resolved, tables = Path(db_path).expanduser().resolve(), _table_set(conn)
        if set(BAR_EVALUATION_BASE_TABLES) <= tables and (runs := query_runs_on_connection(conn)):
            hashes = [r["identity_hash"] for r in runs]
            grouped = fetch_grouped_evaluation_tables(conn, hashes, table_names=tables)
            mode = "bar_evaluation_v2" if grouped["has_split_table"] and any(r.get("result_schema_version") == "bar_evaluation.v2" for r in runs) else "bar_evaluation_v1"
            for r in runs:
                r["data_source"] = mode
            return {
                "db_path": resolved, "mode": mode, "runs": runs, "splits": grouped["splits"], "tables": tables,
                "ic": grouped["ic"], "quantiles": grouped["quantiles"], "cross_sections": grouped["cross_sections"],
            }
        snap = _load_daily_legacy(conn, tables) if ("factor_analysis_results" in tables or "factor_monthly_results" in tables) else {"mode": "empty", "runs": [], "splits": {}, "ic": {}, "quantiles": {}, "cross_sections": {}, "tables": tables}
        return {**snap, "db_path": resolved}


def _load_snapshot(db_path: str | Path) -> dict[str, Any]:
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    resolved = Path(db_path).expanduser().resolve()
    try:
        st = resolved.stat()
    except OSError:
        return _load_snapshot_uncached(resolved)
    if not resolved.is_file():
        return _load_snapshot_uncached(resolved)
    cache_key = (resolved, st.st_mtime_ns, st.st_size)
    with _SNAPSHOT_CACHE_LOCK:
        if (cached := _SNAPSHOT_CACHE.get(cache_key)) is not None:
            _SNAPSHOT_CACHE.move_to_end(cache_key)
            return cached
    snap = _load_snapshot_uncached(resolved)
    with _SNAPSHOT_CACHE_LOCK:
        for stale_key in [k for k in _SNAPSHOT_CACHE if k[0] == resolved and k != cache_key]:
            del _SNAPSHOT_CACHE[stale_key]
        _SNAPSHOT_CACHE[cache_key] = snap
        _SNAPSHOT_CACHE.move_to_end(cache_key)
        while len(_SNAPSHOT_CACHE) > _SNAPSHOT_CACHE_MAXSIZE:
            _SNAPSHOT_CACHE.popitem(last=False)
    return snap


def _pick_ic_row(ic_rows: Sequence[Mapping[str, Any]], horizon: int, instrument_id: str | None = None) -> Mapping[str, Any] | None:
    for_h = [r for r in ic_rows if int(r["horizon_bars"]) == horizon]
    if instrument_id is not None:
        return next((r for r in for_h if r.get("instrument_id") == instrument_id), None)
    return next((r for r in for_h if r.get("scope") in ("multi_instrument_summary", "overall") or r.get("instrument_id") is None), for_h[0] if for_h else None)


def _split_slice_stats(
    run: Mapping[str, Any], split_rows: Sequence[Mapping[str, Any]], split_name: str, horizon: int,
    ic_rows: Sequence[Mapping[str, Any]], *, freq_used: str | None = None, instrument_id: str | None = None,
) -> dict[str, Any]:
    ic_row = _pick_ic_row(ic_rows, horizon, instrument_id)
    rows = [r for r in split_rows if r["split"] == split_name and int(r["horizon_bars"]) == horizon
            and (instrument_id is None or r.get("instrument_id") is None or r.get("instrument_id") == instrument_id)]
    if not rows:
        if split_name != "full":
            return {"rank_ic": None, "icir": None, "std_ic": None, "non_overlapping_ic": None,
                    "interval_method": None, "interval_lower": None, "interval_upper": None, "p_value": None,
                    "adjusted_p_value": None, "inference_adjusted_p_value": None, "significant": None,
                    "calibration_status": "uncalibrated", "descriptive_stats_usable": False,
                    "significance_interpretation_usable": False, "split_purged_count": 0,
                    "n_observations": None, "coverage_pct": None, "metrics": {}}
        tot = (ic_row["total_count"] if ic_row.get("total_count") is not None else ic_row.get("total_cross_sections")) if ic_row else None
        val = (ic_row["valid_count"] if ic_row.get("valid_count") is not None else ic_row.get("valid_cross_sections")) if ic_row else None
        cov = (float(val or 0) / float(tot) * 100.0) if (tot is not None and float(tot) > 0) else None
        return {"rank_ic": _ic_point(ic_row), "icir": ic_row.get("icir") if ic_row else None, "std_ic": ic_row.get("std_ic") if ic_row else None,
                "non_overlapping_ic": _first_finite(ic_row, "non_overlapping_ic", "mean_non_overlapping_ic"),
                "interval_method": None, "interval_lower": None, "interval_upper": None, "p_value": None, "adjusted_p_value": None,
                "inference_adjusted_p_value": None, "significant": None, "calibration_status": "uncalibrated",
                "descriptive_stats_usable": True, "significance_interpretation_usable": False,
                "split_purged_count": 0, "n_observations": val, "coverage_pct": cov, "metrics": {}}
    if len(rows) > 1:
        sc = (run.get("split_config_json") or {}).get(split_name) or {}
        summaries = [s for s in (sc.get("instrument_ic_summaries") or []) if int(s.get("horizon_bars", -1)) == horizon
                     and (freq_used is None or frequency_matches([str(s.get("frequency", freq_used))], freq_used))]
        inst_sum = summaries[0] if summaries else {}
        ic_sum = inst_sum.get("ic_summary") if isinstance(inst_sum.get("ic_summary"), Mapping) else {}
        valid_ics = [float(r["ic"]) for r in rows if r.get("ic") is not None and np.isfinite(float(r["ic"]))]
        rank_ic = ic_sum.get("mean") if ic_sum else (float(np.mean(valid_ics)) if valid_ics else None)
        p_val = inst_sum.get("p_value")
        statuses = {r.get("calibration_status") for r in rows}
        cal_status = "calibrated_fail" if "calibrated_fail" in statuses else ("calibrated_pass" if statuses == {"calibrated_pass"} else "uncalibrated")
        sig_usable = (p_val is not None) and all(bool(r.get("significance_interpretation_usable")) for r in rows)
        sig = all(bool(r.get("significant")) for r in rows) if (sig_usable and all(r.get("significant") is not None for r in rows)) else None
        tot, val = (ic_row.get("total_count"), ic_row.get("valid_count")) if ic_row else (None, None)
        cov = (float(val or 0) / float(tot) * 100.0) if (split_name == "full" and tot is not None and float(tot) > 0) else None
        non_ov = _extract_non_overlapping_summary_ic(inst_sum.get("non_overlapping_ic_summary"))
        if non_ov is None and split_name == "full":
            non_ov = _first_finite(ic_row, "non_overlapping_ic", "mean_non_overlapping_ic")
        return {"rank_ic": rank_ic, "icir": ic_sum.get("icir"), "std_ic": ic_sum.get("sample_std"),
                "non_overlapping_ic": non_ov,
                "interval_method": "multi_instrument_summary", "interval_lower": None, "interval_upper": None,
                "p_value": p_val, "adjusted_p_value": None, "inference_adjusted_p_value": None, "significant": sig,
                "calibration_status": cal_status, "descriptive_stats_usable": any(bool(r.get("descriptive_stats_usable")) for r in rows),
                "significance_interpretation_usable": sig_usable, "split_purged_count": sum(int(r.get("split_purged_count") or 0) for r in rows),
                "n_observations": ic_sum["n_valid"] if ic_sum.get("n_valid") is not None else sum(int(r.get("n_observations") or 0) for r in rows), "coverage_pct": cov, "metrics": {}}
    sr = rows[0]
    metrics = sr.get("metrics_json") if isinstance(sr.get("metrics_json"), Mapping) else {}
    ic_blk = metrics.get("ic") if isinstance(metrics.get("ic"), Mapping) else {}
    iv_blk = metrics.get("hac") if isinstance(metrics.get("hac"), Mapping) else (metrics.get("bootstrap") if isinstance(metrics.get("bootstrap"), Mapping) else {})
    grid_size = iv_blk.get("grid_size")
    tot = (ic_row["total_count"] if ic_row.get("total_count") is not None else ic_row.get("total_cross_sections")) if ic_row else None
    val = (ic_row["valid_count"] if ic_row.get("valid_count") is not None else ic_row.get("valid_cross_sections")) if ic_row else None
    if grid_size and float(grid_size) > 0 and sr.get("n_observations") is not None:
        cov = float(sr["n_observations"]) / float(grid_size) * 100.0
    elif split_name == "full" and tot is not None and float(tot) > 0:
        cov = float(val or 0) / float(tot) * 100.0
    else:
        cov = None
    icir = ic_blk.get("icir") if "icir" in ic_blk else (ic_row.get("icir") if split_name == "full" and ic_row else None)
    std_ic = ic_blk.get("sample_std") if "sample_std" in ic_blk else (ic_row.get("std_ic") if split_name == "full" and ic_row else None)
    non_ov = _extract_non_overlapping_ic(metrics.get("non_overlapping_ic"))
    if non_ov is None and split_name == "full":
        non_ov = _first_finite(ic_row, "non_overlapping_ic", "mean_non_overlapping_ic")
    return {"rank_ic": sr.get("ic"), "icir": icir, "std_ic": std_ic, "non_overlapping_ic": non_ov,
            "interval_method": sr.get("interval_method"), "interval_lower": sr.get("interval_lower"), "interval_upper": sr.get("interval_upper"),
            "p_value": sr.get("p_value"), "adjusted_p_value": sr.get("adjusted_p_value"), "inference_adjusted_p_value": sr.get("inference_adjusted_p_value"),
            "significant": bool(sr["significant"]) if sr.get("significant") is not None else None,
            "calibration_status": sr.get("calibration_status", "uncalibrated"),
            "descriptive_stats_usable": bool(sr.get("descriptive_stats_usable", True)),
            "significance_interpretation_usable": bool(sr.get("significance_interpretation_usable", False)),
            "split_purged_count": int(sr.get("split_purged_count") or 0), "n_observations": sr.get("n_observations"),
            "coverage_pct": cov, "metrics": dict(metrics)}


def _select_horizon(run: Mapping[str, Any], f_splits: Sequence[Mapping[str, Any]], f_ic: Sequence[Mapping[str, Any]], split_used: str, requested_horizon: int | None) -> int | None:
    ledger = run.get("trial_ledger_json")
    best = ledger.get("best") if isinstance(ledger, Mapping) else None
    best_h = int(best[-1]) if isinstance(best, list) and len(best) >= 2 and isinstance(best[-1], int) and not isinstance(best[-1], bool) else None
    avail_h = sorted({int(r["horizon_bars"]) for r in f_splits if r["split"] == split_used}) if f_splits else sorted({int(r["horizon_bars"]) for r in f_ic})
    if requested_horizon is not None:
        h = int(requested_horizon)
        return h if (not avail_h or h in avail_h) else -1
    if not avail_h:
        return best_h
    if best_h is not None and best_h in avail_h:
        return best_h
    train_rows = [r for r in f_splits if r["split"] == "train" and r.get("ic") is not None]
    if train_rows:
        by_h: dict[int, list[float]] = {}
        for r in train_rows:
            by_h.setdefault(int(r["horizon_bars"]), []).append(abs(float(r["ic"])))
        return max((h for h in avail_h if h in by_h), key=lambda h: float(np.mean(by_h[h])), default=avail_h[0])
    return avail_h[0]


def _select_quantile_rows(
    split_stats: Mapping[str, Any], f_q: Sequence[Mapping[str, Any]], split_used: str, horizon: int | None, instrument_id: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if split_used != "full":
        split_q = _split_quantiles_from_metrics(split_stats.get("metrics") or {})
        return (split_q, f"split:{split_used}") if split_q else ([], f"split:{split_used}:unavailable")
    q_rows = [dict(r) for r in f_q if horizon is None or int(r["horizon_bars"]) == int(horizon)]
    if instrument_id is None and any(r.get("instrument_id") is None for r in q_rows):
        q_rows = [r for r in q_rows if r.get("instrument_id") is None]
    return q_rows, "split:full"


def _summarize_run(
    run: Mapping[str, Any], snap: Mapping[str, Any], *, requested_split: str | None = None,
    requested_frequency: str | None = None, requested_horizon: int | None = None, requested_instrument: str | None = None,
) -> dict[str, Any] | None:
    hid = run["identity_hash"]
    split_rows, ic_rows, q_rows, cs_rows = snap["splits"].get(hid, []), snap["ic"].get(hid, []), snap["quantiles"].get(hid, []), snap["cross_sections"].get(hid, [])
    avail_freqs = list(run.get("frequencies") or ([run["frequency"]] if run.get("frequency") else []))
    if requested_frequency is not None:
        freq_used = next((f for f in avail_freqs if frequency_matches([f], requested_frequency)), None)
        if freq_used is None:
            return None
    else:
        freq_used = avail_freqs[0] if avail_freqs else None
    f_splits, f_ic, f_q, f_cs = _match_freq(split_rows, freq_used), _match_freq(ic_rows, freq_used), _match_freq(q_rows, freq_used), _match_freq(cs_rows, freq_used)
    if requested_instrument is not None:
        if f_splits and any(r.get("instrument_id") is not None for r in f_splits) and not any(r.get("instrument_id") == requested_instrument for r in f_splits):
            return None
        f_ic = [r for r in f_ic if r.get("instrument_id") == requested_instrument]
        f_q = [r for r in f_q if r.get("instrument_id") == requested_instrument]
    avail_splits = list(dict.fromkeys(r["split"] for r in f_splits))
    if f_splits:
        if requested_split is not None and requested_split not in avail_splits:
            return None
        split_used = requested_split or ("train" if "train" in avail_splits else ("oos" if "oos" in avail_splits else avail_splits[0]))
    elif requested_split is not None and requested_split != "full":
        return None
    else:
        split_used = "full"
    horizon = _select_horizon(run, f_splits, f_ic, split_used, requested_horizon)
    if horizon == -1:
        return None
    stats = _split_slice_stats(run, f_splits, split_used, int(horizon), f_ic, freq_used=freq_used, instrument_id=requested_instrument) if horizon is not None else {}
    train_ic = _split_slice_stats(run, f_splits, "train", int(horizon), f_ic, freq_used=freq_used, instrument_id=requested_instrument).get("rank_ic") if (f_splits and horizon is not None and "train" in avail_splits) else None
    oos_ic = _split_slice_stats(run, f_splits, "oos", int(horizon), f_ic, freq_used=freq_used, instrument_id=requested_instrument).get("rank_ic") if (f_splits and horizon is not None and "oos" in avail_splits) else None
    purged = int(stats.get("split_purged_count") or 0)
    if purged == 0 and f_splits and horizon is not None and "train" in avail_splits and split_used == "oos":
        purged = int(_split_slice_stats(run, f_splits, "train", int(horizon), f_ic, freq_used=freq_used, instrument_id=requested_instrument).get("split_purged_count") or 0)
    cs_for_h = sorted([r for r in f_cs if horizon is None or int(r["horizon_bars"]) == int(horizon)], key=lambda r: da._parse_utc(str(r["signal_timestamp"])))
    had_cs, sparkline_scope = bool(cs_for_h), "full_sample"
    raw_spark = [r.get("spearman_ic") for r in cs_for_h] if had_cs else [_ic_point(r) for r in sorted(f_ic, key=lambda x: int(x["horizon_bars"]))]
    sparkline = [raw_spark[int(i)] for i in np.linspace(0, len(raw_spark) - 1, num=24, dtype=int)] if len(raw_spark) > 24 else list(raw_spark)
    q_rows_used, q_scope = _select_quantile_rows(stats, f_q, split_used, horizon, requested_instrument)
    return_unit = str(run.get("return_unit") or "percent")
    sel_ic = _pick_ic_row(f_ic, int(horizon), requested_instrument) if horizon is not None else None
    paired_spread, direction_accuracy = _extract_split_spread_and_direction(stats.get("metrics"))
    quick_diag = da.compute_quantile_diagnostics(
        q_rows_used,
        positive_ic_ratio=da._finite_float(sel_ic.get("positive_ic_ratio")) if (split_used == "full" and sel_ic) else None,
        return_unit=return_unit, paired_spread=paired_spread, direction_accuracy=direction_accuracy,
    )
    ledger = run.get("trial_ledger_json")
    raw_method = ledger.get("method") if isinstance(ledger, Mapping) else None
    mt_method = str(raw_method).strip() if isinstance(raw_method, str) and raw_method.strip() else None
    fid, display = _resolve_factor_id(run)
    return {
        "id": hid, "factor_id": fid, "display_name": display, "slot_id": run.get("slot_id"),
        "calendar_id": run.get("calendar_id"), "frequency": freq_used, "return_unit": return_unit,
        "analysis_mode": run.get("analysis_mode"), "split_used": split_used, "horizon_bars": horizon,
        "multiple_testing_method": mt_method,
        "rank_ic": stats.get("rank_ic"), "icir": stats.get("icir"), "interval_method": stats.get("interval_method"),
        "interval_lower": stats.get("interval_lower"), "interval_upper": stats.get("interval_upper"),
        "p_value": stats.get("p_value"), "adjusted_p_value": stats.get("adjusted_p_value"),
        "inference_adjusted_p_value": stats.get("inference_adjusted_p_value"), "significant": stats.get("significant"),
        "calibration_status": stats.get("calibration_status", "uncalibrated"),
        "descriptive_stats_usable": bool(stats.get("descriptive_stats_usable", True)),
        "significance_interpretation_usable": bool(stats.get("significance_interpretation_usable", False)),
        "oos_retention": da.compute_oos_retention(train_ic, oos_ic), "split_purged_count": purged,
        "coverage_pct": stats.get("coverage_pct"), "sparkline": sparkline, "sparkline_scope": sparkline_scope,
        "quick_quantiles": [{"quantile": r["quantile"], "mean_return_pct": r["mean_return_pct"], "positive_ratio": r["positive_ratio"]} for r in quick_diag["rows"]],
        "quick_quantile_scope": q_scope, "quick_quantile_spread": quick_diag["spread_top_minus_bottom"],
        "quick_spread_method": quick_diag["spread_method"], "quick_hit_rate": quick_diag["hit_rate"],
        "quick_hit_rate_basis": quick_diag["hit_rate_basis"], "data_source": run.get("data_source", snap["mode"]),
    }


def _bind_scheme_b_hashes(
    factors: Sequence[Mapping[str, Any]], runs_by_id: Mapping[str, Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    bound: dict[str, str] = {}
    for f in factors:
        if not (fid := f.get("factor_id")):
            continue
        run = runs_by_id.get(f["id"], {})
        data_id = run.get("data_identity") if isinstance(run.get("data_identity"), Mapping) else {}
        exp_hash = data_id.get("factor_identity_hash")
        cands = [c for c in candidates if str(c.get("factor_id")) == str(fid)
                 and (not c.get("frequency") or not f.get("frequency") or frequency_matches([str(f["frequency"])], str(c["frequency"])))]
        if exp_hash:
            cands = [c for c in cands if str(c.get("factor_identity_hash")) == str(exp_hash)]
        else:
            for rk, ck in (("slot_config_hash", "slot_config_hash"), ("slot_id", "slot_id"), ("view", "session_view")):
                if (rv := run.get(rk)) and any(c.get(ck) for c in cands):
                    cands = [c for c in cands if c.get(ck) == rv]
        hashes = {str(c["factor_identity_hash"]) for c in cands if c.get("factor_identity_hash")}
        if len(hashes) == 1:
            bound[str(f["id"])] = next(iter(hashes))
    return bound


def _load_factor_values_matrix(snap: Mapping[str, Any], factors: Sequence[Mapping[str, Any]]) -> np.ndarray | None:
    resolved = [f for f in factors if f.get("factor_id")]
    if len(resolved) < 2:
        return None
    db_path, tables = snap["db_path"], snap["tables"]
    runs_by_id = {r["identity_hash"]: r for r in snap["runs"]}
    store = MarketFactorValueStore.beside_results_database(db_path)
    has_sidecar = store.identities_path.is_file()
    bound: dict[str, str] = {}
    df = pd.DataFrame()
    use_hash_col = False
    try:
        with open_read_only(db_path) as conn:
            if "market_factor_values" in tables or has_sidecar:
                use_hash_col = True
                if has_sidecar:
                    id_df = store.list_identities()
                    cands = id_df.to_dict("records") if not id_df.empty else []
                else:
                    cols = {r[1] for r in conn.execute("PRAGMA table_info('market_factor_values')").fetchall()}
                    slot_sql = ", slot_id" if "slot_id" in cols else ", NULL AS slot_id"
                    sch_sql = ", slot_config_hash" if "slot_config_hash" in cols else ", NULL AS slot_config_hash"
                    sv_sql = ", session_view" if "session_view" in cols else ", NULL AS session_view"
                    cands = [{"factor_identity_hash": r[0], "factor_id": r[1], "frequency": r[2], "slot_id": r[3], "slot_config_hash": r[4], "session_view": r[5]}
                             for r in conn.execute(f"SELECT DISTINCT factor_identity_hash, factor_id, frequency{slot_sql}{sch_sql}{sv_sql} FROM market_factor_values WHERE factor_id IN (SELECT unnest(?))", [[str(f["factor_id"]) for f in resolved]]).fetchall()]
                bound = _bind_scheme_b_hashes(resolved, runs_by_id, cands)
                if len(unique_hashes := list(dict.fromkeys(bound.values()))) < 2:
                    return None
                if "market_factor_values" in tables:
                    df = pd.DataFrame(conn.execute("SELECT CAST(timestamp_utc AS VARCHAR) || '|' || instrument_id, factor_identity_hash, factor_value FROM market_factor_values WHERE factor_identity_hash IN (SELECT unnest(?))", [unique_hashes]).fetchall(), columns=["obs_key", "target_key", "factor_value"])
                else:
                    raw = store.read_factor_values(factor_identity_hash=unique_hashes, connection=conn)
                    if not raw.empty:
                        df = pd.DataFrame({"obs_key": raw["timestamp_utc"].astype(str) + "|" + raw["instrument_id"].astype(str),
                                           "target_key": raw["factor_identity_hash"].astype(str), "factor_value": pd.to_numeric(raw["factor_value"], errors="coerce")})
            elif "factor_values" in tables:
                cols = {row[1] for row in conn.execute("PRAGMA table_info('factor_values')").fetchall()}
                spec = ("date", "stock_code", "factor_name") if {"date", "stock_code", "factor_name", "factor_value"} <= cols else (("timestamp_utc", "instrument_id", "factor_id") if {"timestamp_utc", "instrument_id", "factor_id", "factor_value"} <= cols else None)
                fids = [str(f["factor_id"]) for f in resolved]
                is_daily = lambda f, r: (f.get("data_source") == "daily_legacy" or r.get("data_source") == "daily_legacy"
                                         or (bool(freq := f.get("frequency")) and (str(freq).strip().lower() in ("1d", "d", "daily") or frequency_matches([str(freq)], "1d"))))
                slots = {s for f in resolved if (s := f.get("slot_id") or runs_by_id.get(f["id"], {}).get("slot_id"))}
                no_multi_slot_bar = len(slots) <= 1 and not (len(slots) == 1 and any(f.get("data_source") != "daily_legacy" and runs_by_id.get(f["id"], {}).get("data_source") != "daily_legacy" for f in resolved))
                can_bind_legacy = (
                    spec is not None and len(resolved) == len(factors) and len(unique_fids := list(dict.fromkeys(fids))) == len(resolved)
                    and all(is_daily(f, runs_by_id.get(f["id"], {})) for f in resolved) and no_multi_slot_bar
                )
                if spec == ("timestamp_utc", "instrument_id", "factor_id") and "frequency" in cols and len(unique_fids := list(dict.fromkeys(fids))) == len(resolved) == len(factors):
                    freq_ok = all(f.get("frequency") for f in resolved)
                    can_bind_legacy = freq_ok and len({str(f["frequency"]) for f in resolved}) == 1 and len(slots) <= 1
                if can_bind_legacy:
                    bound = {str(f["id"]): str(f["factor_id"]) for f in resolved}
                    where_extra = f" AND frequency = ?" if (spec[2] == "factor_id" and "frequency" in cols) else ""
                    params = [unique_fids, str(resolved[0]["frequency"])] if where_extra else [unique_fids]
                    df = pd.DataFrame(conn.execute(f"SELECT CAST({spec[0]} AS VARCHAR) || '|' || {spec[1]}, {spec[2]}, factor_value FROM factor_values WHERE {spec[2]} IN (SELECT unnest(?)){where_extra}", params).fetchall(), columns=["obs_key", "target_key", "factor_value"])
    except Exception:
        return None
    if df.empty or len(bound) < 2:
        return None
    try:
        piv = df.pivot(index="obs_key", columns="target_key", values="factor_value")
    except ValueError:
        return None
    cols_arr = [piv[k].to_numpy(dtype=np.float64) if (k := bound.get(str(f["id"]))) in piv.columns else np.full(len(piv), np.nan) for f in factors]
    return np.column_stack(cols_arr) if not use_hash_col or len(bound) >= 2 else None


def _cs_points(snap: Mapping[str, Any], fid: str, horizon: int | None, frequency: str | None = None) -> dict[str, float]:
    return {str(r["signal_timestamp"]): float(r["spearman_ic"]) for r in _match_freq(snap["cross_sections"].get(fid, []), frequency)
            if (horizon is None or int(r["horizon_bars"]) == int(horizon)) and r.get("spearman_ic") is not None}


def _compute_correlation_core(snap: Mapping[str, Any], factors: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n, fids, labels = len(factors), [str(f["id"]) for f in factors], [str(f["display_name"]) for f in factors]
    if n < 2:
        reason = "Empty factor universe; no correlation matrix available." if n == 0 else "Single factor; pairwise correlation requires at least 2 factors."
        return {"mode": "single_factor_degraded", "degraded_reason": reason, "corr_matrix": np.ones((n, n)), "overlaps": np.zeros((n, n), dtype=np.int64), "factor_ids": fids, "labels": labels}
    off_diag = ~np.eye(n, dtype=bool)
    if (panel := _load_factor_values_matrix(snap, factors)) is not None:
        corr, overlaps = da.compute_spearman_matrix(panel, min_overlap=3)
        if np.any(np.isfinite(corr[off_diag])):
            return {"mode": "factor_values_spearman", "degraded_reason": None, "corr_matrix": corr, "overlaps": overlaps, "factor_ids": fids, "labels": labels}
    series_map = {f["id"]: pts for f in factors if (pts := _cs_points(snap, f["id"], f.get("horizon_bars"), f.get("frequency")))}
    if len(series_map) >= 2:
        all_ts = sorted({ts for pts in series_map.values() for ts in pts})
        corr, overlaps = da.compute_spearman_matrix(np.array([[series_map.get(f["id"], {}).get(ts, np.nan) for f in factors] for ts in all_ts], dtype=np.float64), min_overlap=3)
        if np.any(np.isfinite(corr[off_diag])):
            return {"mode": "cross_section_ic_spearman", "degraded_reason": "No multi-factor value panel with identity binding; using cross-section IC Spearman correlation.",
                    "corr_matrix": corr, "overlaps": overlaps, "factor_ids": fids, "labels": labels}
    all_horizons = sorted({int(r["horizon_bars"]) for f in factors for r in _match_freq(snap["ic"].get(f["id"], []), f.get("frequency"))})
    if len(all_horizons) >= 3:
        by_fid = [{h: _ic_point(_pick_ic_row(_match_freq(snap["ic"].get(f["id"], []), f.get("frequency")), h)) for h in all_horizons} for f in factors]
        prof = np.array([[m[h] if m.get(h) is not None else np.nan for m in by_fid] for h in all_horizons], dtype=np.float64)
        corr, overlaps = da.compute_spearman_matrix(prof, min_overlap=3)
        if np.any(np.isfinite(corr[off_diag])):
            return {"mode": "horizon_profile_fallback", "degraded_reason": "Insufficient overlapping factor values or cross-section IC series; using horizon IC profile fallback.",
                    "corr_matrix": corr, "overlaps": overlaps, "factor_ids": fids, "labels": labels}
    empty_corr = np.full((n, n), np.nan, dtype=np.float64)
    np.fill_diagonal(empty_corr, 1.0)
    return {"mode": "insufficient", "degraded_reason": "Insufficient overlapping factor values, cross-section IC series, or common horizons; correlation matrix degraded to insufficient.",
            "corr_matrix": empty_corr, "overlaps": np.zeros((n, n), dtype=np.int64), "factor_ids": fids, "labels": labels}


def _reorder_correlation(core: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    clust = da.compute_hierarchical_clustering(core["corr_matrix"], core["labels"])
    leaves, corr, overlaps = clust["leaves"], core["corr_matrix"], core["overlaps"]
    return {
        "mode": core["mode"], "degraded_reason": core["degraded_reason"],
        "factor_ids": [core["factor_ids"][i] for i in leaves], "labels": [core["labels"][i] for i in leaves],
        "matrix": [[corr[i, j] for j in leaves] for i in leaves], "overlap_counts": [[int(overlaps[i, j]) for j in leaves] for i in leaves],
        "dendrogram": {"icoord": clust["icoord"], "dcoord": clust["dcoord"], "ivl": clust["ivl"], "leaves": leaves},
    }, clust


def _filter_runs(snap: Mapping[str, Any], filters: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    slot_f, freq_f, mode_f = _clean_filter(filters, "slot_id"), _clean_filter(filters, "frequency"), _clean_filter(filters, "analysis_mode")
    cal_f, split_f, cal_stat_f, search_f = _clean_filter(filters, "calendar_id"), _clean_filter(filters, "split"), _clean_filter(filters, "calibration_status"), _clean_filter(filters, "search")
    out = []
    for run in snap["runs"]:
        if (slot_f and run.get("slot_id") != slot_f) or (mode_f and run.get("analysis_mode") != mode_f) or (cal_f and run.get("calendar_id") != cal_f):
            continue
        if (item := _summarize_run(run, snap, requested_split=split_f, requested_frequency=freq_f)) is None or (cal_stat_f and item["calibration_status"] != cal_stat_f):
            continue
        if search_f and search_f.lower() not in " ".join(str(item.get(k) or "") for k in ("id", "factor_id", "display_name", "slot_id", "calendar_id")).lower():
            continue
        out.append(item)
    return out


def _build_ic_decay(
    snap: Mapping[str, Any], run: Mapping[str, Any], split_used: str, *, frequency: str | None = None, instrument_id: str | None = None,
) -> list[dict[str, Any]]:
    hid = run["identity_hash"]
    f_splits = _match_freq(snap["splits"].get(hid, []), frequency)
    f_ic = _match_freq(snap["ic"].get(hid, []), frequency)
    horizons = sorted({int(r["horizon_bars"]) for r in f_splits if r["split"] == split_used} | ({int(r["horizon_bars"]) for r in f_ic} if not f_splits or split_used == "full" else set()))
    out = []
    for h in horizons:
        st = _split_slice_stats(run, f_splits, split_used, h, f_ic, freq_used=frequency, instrument_id=instrument_id)
        out.append({
            "horizon_bars": h, "rank_ic": st["rank_ic"], "non_overlapping_ic": st["non_overlapping_ic"],
            "icir": st["icir"], "std_ic": st["std_ic"], "interval_method": st["interval_method"],
            "interval_lower": st["interval_lower"], "interval_upper": st["interval_upper"], "p_value": st["p_value"],
            "adjusted_p_value": st["adjusted_p_value"], "inference_adjusted_p_value": st["inference_adjusted_p_value"],
            "significance_interpretation_usable": st["significance_interpretation_usable"], "significant": st["significant"],
            "calibration_status": st["calibration_status"], "n_observations": st["n_observations"],
        })
    return out


def _resolve_factor_runs(snap: Mapping[str, Any], refs: Sequence[str]) -> list[dict[str, Any]]:
    by_hash, by_fid = {r["identity_hash"]: r for r in snap["runs"]}, {}
    for r in snap["runs"]:
        if (fid := _resolve_factor_id(r)[0]) is not None:
            by_fid.setdefault(fid, r)
    out = []
    for ref in refs:
        if (run := by_hash.get(ref) or by_fid.get(ref)) is None:
            raise LookupError(f"Unknown factor reference: {ref!r}")
        out.append(run)
    return out


def inspect_database_capabilities(db_path: str | Path) -> dict[str, Any]:
    """Read-only inspection of available tables and run count in a DuckDB file."""
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    resolved = Path(db_path).expanduser().resolve()
    if not resolved.exists():
        return {"db_exists": False, "tables": {"bar_evaluation": False, "daily_legacy": False, "factor_values": False}, "run_count": 0}
    with open_read_only(resolved) as conn:
        tables = _table_set(conn)
        run_count = int(conn.execute("SELECT COUNT(*) FROM bar_evaluation_runs").fetchone()[0]) if "bar_evaluation_runs" in tables else 0
    return {
        "db_exists": True, "run_count": run_count,
        "tables": {"bar_evaluation": set(BAR_EVALUATION_BASE_TABLES) <= tables, "daily_legacy": "factor_analysis_results" in tables or "factor_monthly_results" in tables,
                   "factor_values": "factor_values" in tables or "market_factor_values" in tables or MarketFactorValueStore.beside_results_database(resolved).identities_path.is_file()},
    }


def build_factor_space_payload(db_path: str | Path, filters: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build Factor Space main view payload with KPI funnel, 2D PCA, and factor summaries."""
    snap = _load_snapshot(db_path)
    all_runs = snap["runs"]
    context_options = {
        "slot_ids": sorted({r["slot_id"] for r in all_runs if r.get("slot_id")}),
        "frequencies": sorted({f for r in all_runs for f in (r.get("frequencies") or []) if f}),
        "analysis_modes": sorted({r["analysis_mode"] for r in all_runs if r.get("analysis_mode")}),
        "calendar_ids": sorted({r["calendar_id"] for r in all_runs if r.get("calendar_id")}),
        "splits": sorted({r["split"] for rows in snap["splits"].values() for r in rows} or (["full"] if all_runs else [])),
        "calibration_statuses": sorted({r["calibration_status"] for rows in snap["splits"].values() for r in rows} or (["uncalibrated"] if all_runs else [])),
        "data_source_mode": snap["mode"],
    }
    factors = _filter_runs(snap, filters)
    funnel, core = da.compute_funnel_kpis(factors), _compute_correlation_core(snap, factors)
    clust = da.compute_hierarchical_clustering(core["corr_matrix"], core["labels"])
    pca_pts, pca_meta = da.compute_pca_2d(core["corr_matrix"], [f["id"] for f in factors], basis_mode=core["mode"], cluster_ids=clust["cluster_ids"])
    for idx, item in enumerate(factors):
        item["pca"] = pca_pts[idx]
    offset, limit = int((filters or {}).get("offset") or 0), (filters or {}).get("limit")
    if offset < 0 or (limit is not None and int(limit) < 1):
        raise BarEvaluationPreconditionError("Invalid pagination offset/limit")
    return da.json_safe({"context_options": context_options, "funnel": funnel,
                         "factors": factors[offset : offset + int(limit)] if limit is not None else factors[offset:], "pca_meta": pca_meta})


def build_correlation_payload(
    db_path: str | Path, filters: Mapping[str, Any] | None = None, *, ids: Sequence[str] | None = None, max_factors: int = 20
) -> dict[str, Any]:
    """Build hierarchical-clustered pairwise correlation matrix and dendrogram payload."""
    if type(max_factors) is not int or not (1 <= max_factors <= 100):
        raise ValueError(f"max_factors must be an integer in [1, 100], got {max_factors!r}")
    snap = _load_snapshot(db_path)
    factors = _filter_runs(snap, filters)
    if ids is not None:
        wanted = set(ids)
        factors = [f for f in factors if f["id"] in wanted or f.get("factor_id") in wanted]
    total_candidates = len(factors)
    truncated = total_candidates > max_factors
    truncation_note = (
        f"Showing {max_factors} of {total_candidates} candidate factors (truncated by max_factors={max_factors})."
        if truncated
        else None
    )
    payload, _ = _reorder_correlation(_compute_correlation_core(snap, factors[:max_factors]))
    payload.update({
        "truncated": truncated,
        "total_candidates": total_candidates,
        "max_factors": max_factors,
        "truncation_note": truncation_note,
    })
    return da.json_safe(payload)


def build_compare_payload(db_path: str | Path, ids: Sequence[str], *, split: str | None = None, frequency: str | None = None) -> dict[str, Any]:
    """Compare up to 5 factors with IC horizon decay, pairwise correlation, and equal-weight IC."""
    if not ids or len(ids) > 5:
        raise ValueError(f"compare requires 1 to 5 factor ids, got {len(ids)}")
    snap = _load_snapshot(db_path)
    summaries = []
    for run in _resolve_factor_runs(snap, ids):
        if (item := _summarize_run(run, snap, requested_split=split, requested_frequency=frequency)) is None:
            raise LookupError(f"Factor {run['identity_hash']!r} has no metrics for split={split!r}, frequency={frequency!r}")
        item["ic_decay"] = _build_ic_decay(snap, run, item["split_used"], frequency=item["frequency"])
        summaries.append(item)
    pairwise, _ = _reorder_correlation(_compute_correlation_core(snap, summaries))
    ew_summary = None
    if len(summaries) >= 2:
        ts_maps = [_cs_points(snap, item["id"], item.get("horizon_bars"), item.get("frequency")) for item in summaries]
        common_ts = sorted(set.intersection(*(set(m) for m in ts_maps))) if all(ts_maps) else []
        if len(common_ts) >= 3:
            ew_vals = np.array([np.mean([m[t] for m in ts_maps]) for t in common_ts], dtype=np.float64)
            mean_ic, std_ic = float(ew_vals.mean()), float(ew_vals.std(ddof=1))
            ew_summary = {"n_factors": len(summaries), "n_observations": len(common_ts), "mean_ic": mean_ic, "std_ic": std_ic,
                          "icir": (mean_ic / std_ic) if std_ic > 0.0 else None, "positive_ratio": float((ew_vals > 0.0).mean()), "basis": "cross_section_ic_equal_weight", "series_scope": "full_sample"}
    return da.json_safe({"factors": summaries, "pairwise_correlation": pairwise, "equal_weight_summary": ew_summary})


def _split_quantiles_from_metrics(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    buckets = metrics.get("buckets")
    if not isinstance(buckets, Mapping) or not buckets:
        return []
    dirs = metrics.get("direction_by_bucket") if isinstance(metrics.get("direction_by_bucket"), Mapping) else {}
    rows = []
    for qk in sorted(buckets, key=lambda x: int(x)):
        b = buckets[qk] if isinstance(buckets[qk], Mapping) else {}
        rd = b.get("return_distribution") if isinstance(b.get("return_distribution"), Mapping) else b
        db = dirs.get(str(qk)) if isinstance(dirs.get(str(qk)), Mapping) else (b.get("direction") if isinstance(b.get("direction"), Mapping) else {})
        denom = db.get("denominator")
        rows.append({"quantile": int(qk), "mean_return_pct": rd.get("mean"), "median_return_pct": rd.get("median"),
                     "positive_ratio": (float(db["up_count"]) / float(denom)) if denom and float(denom) > 0 and db.get("up_count") is not None else None,
                     "sample_count": rd.get("n_times") or rd.get("count") or 0, "quantile_status": "ok" if rd.get("reason") is None else rd.get("reason")})
    return rows


def _resolve_exclusion_scope(
    ic_rows: Sequence[Mapping[str, Any]],
    *,
    used_horizon_slice: bool,
    freq_used: str | None,
    selected_h: int | None,
    instrument_id: str | None,
) -> str:
    if not ic_rows:
        return "full_run"
    rows = list(ic_rows)
    if any(r.get("scope") in ("multi_instrument_summary", "overall") for r in rows):
        rows = [r for r in rows if r.get("scope") in ("multi_instrument_summary", "overall")]
    freq_part = freq_used or next((str(r["frequency"]) for r in rows if r.get("frequency")), None)
    if used_horizon_slice and selected_h is not None:
        h_part = f"H={int(selected_h)}"
    else:
        hs = sorted({int(r["horizon_bars"]) for r in rows if r.get("horizon_bars") is not None})
        h_part = f"H={hs[0]}" if len(hs) == 1 else "all_horizons"
    if instrument_id is not None:
        inst_part = instrument_id
    else:
        scopes = {r.get("scope") for r in rows if r.get("scope")}
        insts = sorted({str(r["instrument_id"]) for r in rows if r.get("instrument_id") and r.get("instrument_id") != "__ALL__"})
        if "multi_instrument_summary" in scopes or len(insts) > 1:
            inst_part = "all_instruments"
        elif len(insts) == 1:
            inst_part = insts[0]
        else:
            inst_part = "overall"
    return " / ".join(p for p in (freq_part, h_part, inst_part) if p) or "full_run"


def build_tearsheet_payload(
    db_path: str | Path, factor_ref: str, *, split: str | None = None, horizon_bars: int | None = None,
    frequency: str | None = None, instrument_id: str | None = None, brush_start: str | None = None, brush_end: str | None = None, rolling_window: int = 20,
) -> dict[str, Any]:
    """Build single-factor Institutional Tear Sheet payload with causal IC series & Brush stats."""
    if type(rolling_window) is not int or rolling_window < 2:
        raise ValueError(f"rolling_window must be an integer >= 2, got {rolling_window!r}")
    snap = _load_snapshot(db_path)
    run, = _resolve_factor_runs(snap, [factor_ref])
    hid = run["identity_hash"]
    if (summary := _summarize_run(run, snap, requested_split=split, requested_frequency=frequency, requested_horizon=horizon_bars, requested_instrument=instrument_id)) is None:
        raise LookupError(f"Factor {factor_ref!r} has no metrics for split={split!r}, horizon={horizon_bars!r}, frequency={frequency!r}")
    selected_h, freq_used, split_used = summary["horizon_bars"], summary["frequency"], summary["split_used"]
    f_splits, f_ic, f_q, f_cs = (_match_freq(snap[k].get(hid, []), freq_used) for k in ("splits", "ic", "quantiles", "cross_sections"))
    if instrument_id is not None:
        if any(r.get("instrument_id") is not None for r in f_splits):
            f_splits = [r for r in f_splits if r.get("instrument_id") == instrument_id]
        f_ic = [r for r in f_ic if r.get("instrument_id") == instrument_id]
        f_q = [r for r in f_q if r.get("instrument_id") == instrument_id]
    ic_for_h = [r for r in f_ic if selected_h is None or int(r["horizon_bars"]) == selected_h]
    split_stats = _split_slice_stats(run, f_splits, split_used, int(selected_h), f_ic, freq_used=freq_used, instrument_id=instrument_id) if selected_h is not None else {"metrics": {}}
    q_rows_used, q_scope = _select_quantile_rows(split_stats, f_q, split_used, selected_h, instrument_id)
    cs_for_h = sorted([r for r in f_cs if selected_h is None or int(r["horizon_bars"]) == selected_h], key=lambda r: str(r["signal_timestamp"]))
    ic_series = da.compute_ic_series_metrics([str(r["signal_timestamp"]) for r in cs_for_h], [r.get("spearman_ic") for r in cs_for_h],
                                             rolling_window=rolling_window, brush_start=brush_start, brush_end=brush_end)
    sc_cfg = run.get("split_config_json") if isinstance(run.get("split_config_json"), Mapping) else {}
    train_meta = (sc_cfg.get("train") if isinstance(sc_cfg.get("train"), Mapping) else None) or (sc_cfg.get("full") if isinstance(sc_cfg.get("full"), Mapping) else None) or {}
    oos_meta = sc_cfg.get("oos") if isinstance(sc_cfg.get("oos"), Mapping) else {}
    ic_series.update({"rolling_window": rolling_window, "series_scope": "full_sample", "train_end_utc": train_meta.get("train_end"), "oos_start_utc": train_meta.get("oos_start") or oos_meta.get("oos_start"), "split_purged_count": summary["split_purged_count"]})
    sel_ic = _pick_ic_row(ic_for_h, int(selected_h), instrument_id) if selected_h is not None else (ic_for_h[0] if ic_for_h else None)
    paired_spread, direction_accuracy = _extract_split_spread_and_direction(split_stats.get("metrics"))
    q_diag = da.compute_quantile_diagnostics(
        q_rows_used,
        positive_ic_ratio=da._finite_float(sel_ic.get("positive_ic_ratio")) if (split_used == "full" and sel_ic) else None,
        headline_ic=summary["rank_ic"], return_unit=summary["return_unit"],
        paired_spread=paired_spread, direction_accuracy=direction_accuracy,
    )
    q_diag["quantile_scope"] = q_scope
    splits_out = []
    for row in f_splits:
        m = row.get("metrics_json") if isinstance(row.get("metrics_json"), Mapping) else {}
        splits_out.append({
            **row,
            "window_start_utc": row.get("window_start_utc") if row.get("window_start_utc") is not None else m.get("grid_start_utc"),
            "window_end_utc": row.get("window_end_utc") if row.get("window_end_utc") is not None else m.get("grid_end_utc"),
        })
    scoped_ic_h, scoped_ic_all = da.select_exclusion_ic_rows(ic_for_h), da.select_exclusion_ic_rows(f_ic)
    excl_source = scoped_ic_h or scoped_ic_all
    exclusion_scope = _resolve_exclusion_scope(
        excl_source,
        used_horizon_slice=bool(scoped_ic_h),
        freq_used=freq_used,
        selected_h=selected_h,
        instrument_id=instrument_id,
    )
    return da.json_safe({
        "header": {**{k: summary[k] for k in ("id", "factor_id", "display_name", "analysis_mode", "frequency", "return_unit", "calendar_id", "slot_id", "split_used", "data_source", "multiple_testing_method")},
                   "instrument_id": instrument_id, "horizon_bars": selected_h, "code_version": run.get("code_version"), "ingested_at_utc": run.get("ingested_at_utc"),
                   "kpis": {k: summary[k] for k in ("rank_ic", "icir", "interval_method", "interval_lower", "interval_upper", "p_value", "adjusted_p_value", "inference_adjusted_p_value", "significant", "oos_retention", "split_purged_count", "coverage_pct", "calibration_status", "descriptive_stats_usable", "significance_interpretation_usable")}},
        "ic_horizon_decay": _build_ic_decay(snap, run, split_used, frequency=freq_used, instrument_id=instrument_id),
        "quantiles": q_diag, "ic_series": ic_series, "splits": splits_out,
        "exclusions": {**da.compute_exclusion_breakdown(run.get("exclusion_summary"), excl_source), "exclusion_scope": exclusion_scope},
        "trial_ledger": run.get("trial_ledger_json"),
    })


def build_provenance_payload(db_path: str | Path, identity_hash: str) -> dict[str, Any]:
    """Build run provenance payload with read-only local artifact SHA-256 verification."""
    if not isinstance(identity_hash, str) or not identity_hash.strip():
        raise BarEvaluationPreconditionError("identity_hash must be a nonempty string")
    with open_read_only(db_path) as conn:
        if not (set(BAR_EVALUATION_BASE_TABLES) <= _table_set(conn)) or not (runs := query_runs_on_connection(conn, identity_hash=identity_hash)):
            raise LookupError(f"Unknown identity_hash: {identity_hash!r}")
    run, data_id = runs[0], (runs[0].get("data_identity") or {})
    artifacts = {
        name: {"path": (p := run.get(f"{name}_path")), "expected_sha256": (exp := run.get(f"{name}_sha256")),
               "actual_sha256": (act := sha256_file(Path(p)) if p and Path(p).is_file() else None), "status": "missing" if act is None else ("verified" if act == exp else "mismatch")}
        for name in _ARTIFACT_FIELDS
    }
    id_keys = ("identity_hash", "analysis_mode", "frequency", "view", "boundary_policy", "bucket_strategy", "calendar_id", "calendar_hash", "slot_id", "slot_config_hash", "config_hash", "code_version", "code_version_source", "result_schema_version", "has_split", "run_id", "ingested_at_utc")
    return da.json_safe({
        "identity": {**{k: run.get(k) for k in id_keys}, "factor_id": _resolve_factor_id(run)[0], "return_unit": run.get("return_unit", "percent")},
        "data_identity": data_id, "source_and_build": {k: data_id[k] for k in _SOURCE_BUILD_KEYS if k in data_id and data_id[k] is not None},
        "input_file_hashes": run.get("input_file_hashes"), "exclusion_summary": run.get("exclusion_summary"),
        "split_config": run.get("split_config_json"), "calibration_summary": run.get("calibration_summary_json"), "artifacts": artifacts, "raw_json": run,
    })
