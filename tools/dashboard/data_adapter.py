"""Unified read-only DuckDB adapter for the AlphaKiln dashboard."""
from __future__ import annotations

import bisect
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import threading
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from backtest_and_analysis.bar_evaluation import BarEvaluationPreconditionError
from backtest_and_analysis.bar_evaluation.readonly_facade import (
    BAR_EVALUATION_BASE_TABLES,
    fetch_grouped_evaluation_tables,
    fetch_portfolio_metrics_for_run,
    frequency_matches,
    open_read_only,
    query_runs_on_connection,
    resolve_legacy_factor_id,
)
from backtest_and_analysis.bar_evaluation.schema import _PORTFOLIO_TABLE, VALID_NEUTRALIZATION_MODES
from utils.contracts.bar_contracts import sha256_file
from utils.local_outputs import managed_output
from utils.market_factor.store import MarketFactorValueStore

from . import analytics as da
from . import pool_resolver as pr

_SOURCE_BUILD_KEYS = ("db_id", "profile_hash", "market_domain", "slot_data_fingerprint",
                      "build_id", "build_ids", "roll_build_ids", "sources", "data_versions", "continuous_futures")
_ARTIFACT_FIELDS = ("summary", "per_bar_labels", "ic_by_horizon", "quantile_stats")
_SNAPSHOT_CACHE_MAXSIZE = 12
_DAILY_AGG_CACHE_MAXSIZE = 24
_PAGE_DETAILS_CACHE_MAXSIZE = 32
_TEARSHEET_CACHE_MAXSIZE = 32
_CORR_CACHE_MAXSIZE = 32
_CORR_ARROW_BATCH_SIZE = 131_072
_DASHBOARD_DB_MEMORY_LIMIT = "256MB"
_DASHBOARD_DB_THREADS = 2
_DB_ACCESS_SEMAPHORE = threading.Semaphore(1)
_SNAPSHOT_CACHE_LOCK = threading.Lock()
_CORR_CACHE_LOCK = threading.Lock()
_SNAPSHOT_CACHE: OrderedDict[tuple[Path, int, int], dict[str, Any]] = OrderedDict()
_POOL_CATALOG_CACHE: OrderedDict[tuple[Path, int, int], dict[str, Any]] = OrderedDict()
_DAILY_AGG_CACHE: OrderedDict[tuple[Path, int, int, str], list[dict[str, Any]]] = OrderedDict()
_DAILY_PAGE_CACHE: OrderedDict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any], dict[str, bool]]] = OrderedDict()
_TEARSHEET_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_CORR_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_CORR_INFLIGHT: dict[tuple[Any, ...], "_InFlightSlot"] = {}


@contextmanager
def _open_dashboard_db(db_path: str | Path) -> Iterator[Any]:
    """Open a bounded-concurrency, memory-capped short-lived read-only DuckDB connection."""
    with _DB_ACCESS_SEMAPHORE, managed_output(None, "dashboard-duckdb-spill") as (spill_dir, _lease_fd):
        with open_read_only(db_path) as conn:
            conn.execute(f"SET memory_limit='{_DASHBOARD_DB_MEMORY_LIMIT}'")
            conn.execute(f"SET threads={_DASHBOARD_DB_THREADS}")
            conn.execute("SET temp_directory=?", [str(spill_dir)])
            yield conn
_CORR_FILTER_KEYS = ("slot_id", "frequency", "analysis_mode", "split", "calibration_status", "calendar_id", "search")


class _InFlightSlot:
    __slots__ = ("event", "result", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: BaseException | None = None

_VALID_SORT_BY = frozenset({
    "display_name", "rank_ic", "icir", "oos_retention", "coverage_pct",
    "inf_adj_p", "calibration_status", "quick_hit_rate", "quick_quantile_spread",
})
_CAL_SORT_RANK = {"calibrated_pass": 3, "uncalibrated": 2, "calibrated_fail": 1}
_DEFERRED_PCA_POINT = {"x": None, "y": None, "cluster_id": None}
_DEFERRED_PCA_META = {
    "basis_mode": "deferred",
    "explained_variance_ratio": [0.0, 0.0],
    "clusters": [],
    "excluded_factors": [],
}


_IC_HIST_BIN_WIDTH = 0.01
_IC_HIST_EDGES = (-0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05)


class DashboardValidationError(ValueError):
    """Validation error carrying a structured API error_code."""

    def __init__(self, message: str, error_code: str = "validation_error", *, status_code: int = 422) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code


class DashboardLookupError(LookupError):
    """Lookup error carrying a structured API error_code."""

    def __init__(self, message: str, error_code: str = "not_found") -> None:
        super().__init__(message)
        self.error_code = error_code


def _table_set(conn: Any) -> set[str]:
    return {row[0] for row in conn.execute("SHOW TABLES").fetchall()}


def _clean_filter(filters: Mapping[str, Any] | None, key: str) -> str | None:
    text = str(val).strip() if isinstance((val := (filters or {}).get(key)), str) else ""
    return None if not text or text.lower() == "all" else text


def _bool_filter(filters: Mapping[str, Any] | None, key: str) -> bool:
    val = (filters or {}).get(key)
    if isinstance(val, bool):
        return val
    return isinstance(val, str) and val.strip().lower() in ("1", "true", "yes")


def _parse_rank_ic_bound(filters: Mapping[str, Any] | None, key: str) -> float | None:
    raw = (filters or {}).get(key)
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise DashboardValidationError(f"{key} must be a finite number, got {raw!r}", "invalid_rank_ic_range", status_code=400)
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise DashboardValidationError(f"{key} must be a finite number, got {raw!r}", "invalid_rank_ic_range", status_code=400) from exc
    if not math.isfinite(val):
        raise DashboardValidationError(f"{key} must be a finite number, got {raw!r}", "invalid_rank_ic_range", status_code=400)
    return val


def _parse_rank_ic_bounds(filters: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    lo = _parse_rank_ic_bound(filters, "rank_ic_min")
    hi = _parse_rank_ic_bound(filters, "rank_ic_max")
    if lo is not None and hi is not None and lo >= hi:
        raise DashboardValidationError(
            f"rank_ic_min ({lo}) must be strictly less than rank_ic_max ({hi})",
            "invalid_rank_ic_range",
            status_code=400,
        )
    return lo, hi


def _matches_rank_ic_range(item: Mapping[str, Any], rank_ic_min: float | None, rank_ic_max: float | None) -> bool:
    if rank_ic_min is None and rank_ic_max is None:
        return True
    val = da._finite_float(item.get("rank_ic"))
    if val is None:
        return False
    if rank_ic_min is not None and val < rank_ic_min:
        return False
    if rank_ic_max is not None and val >= rank_ic_max:
        return False
    return True


def _is_anomaly(item: Mapping[str, Any]) -> bool:
    return item.get("calibration_status") != "calibrated_pass" or da._finite_float(item.get("rank_ic")) is None


def _matches_search(item: Mapping[str, Any], search_f: str | None) -> bool:
    if not search_f:
        return True
    return search_f.lower() in " ".join(str(item.get(k) or "") for k in ("id", "factor_id", "display_name", "slot_id", "calendar_id")).lower()


def _matches_holm(item: Mapping[str, Any]) -> bool:
    return item.get("calibration_status") == "calibrated_pass" and item.get("significance_interpretation_usable") is True and item.get("significant") is True


def _build_ic_histogram(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = [0] * (len(_IC_HIST_EDGES) + 1)
    missing_count = 0
    for item in items:
        val = da._finite_float(item.get("rank_ic"))
        if val is None:
            missing_count += 1
        else:
            counts[bisect.bisect_right(_IC_HIST_EDGES, val)] += 1
    bins = [
        {
            "lo": None if idx == 0 else _IC_HIST_EDGES[idx - 1],
            "hi": None if idx == len(_IC_HIST_EDGES) else _IC_HIST_EDGES[idx],
            "count": count,
        }
        for idx, count in enumerate(counts)
    ]
    return {"bin_width": _IC_HIST_BIN_WIDTH, "bins": bins, "missing_count": missing_count}


def _count_facet_values(items: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        if (val := item.get(key)) is not None and str(val):
            s = str(val)
            counts[s] = counts.get(s, 0) + 1
    return dict(sorted(counts.items()))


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


def _lru_get(cache: OrderedDict[Any, Any], key: Any) -> Any | None:
    with _SNAPSHOT_CACHE_LOCK:
        if (val := cache.get(key)) is not None:
            cache.move_to_end(key)
        return val


def _lru_put(
    cache: OrderedDict[Any, Any], key: Any, val: Any, maxsize: int,
    match_prefix: Any = None, stat_sig: tuple[int, int] | None = None,
) -> None:
    with _SNAPSHOT_CACHE_LOCK:
        for stale in [
            k for k in cache
            if k != key and (k[0] == match_prefix if match_prefix is not None else False)
            and (stat_sig is None or (k[1], k[2]) != stat_sig)
        ]:
            del cache[stale]
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > maxsize:
            cache.popitem(last=False)


def _stat_cache_key(resolved: Path) -> tuple[Path, int, int] | None:
    try:
        st = resolved.stat()
    except OSError:
        return None
    return (resolved, st.st_mtime_ns, st.st_size) if resolved.is_file() else None


def _file_stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size) if path.is_file() else None


def _sidecar_version_key(resolved: Path) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    store = MarketFactorValueStore.beside_results_database(resolved)
    return (_file_stat_sig(store.identities_path), _file_stat_sig(store.batches_path))


def _build_daily_legacy_payload_from_df(df: pd.DataFrame, tables: set[str]) -> dict[str, Any]:
    runs, ic_by_h, q_by_h, cs_by_h = [], {}, {}, {}
    ts_iso_cache: dict[str, Any] = {}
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
            if ic_df["ts"].notna().any():
                ts_valid = ic_df.loc[ic_df["ts"].notna(), ["ts"]].copy()
                ic_num = pd.to_numeric(ic_df.loc[ts_valid.index, "ic"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
                ic_num[~np.isfinite(ic_num)] = np.nan
                ts_valid["_ic"] = ic_num
                for dt_key, mean_val in ts_valid.groupby("ts", sort=True)["_ic"].mean().items():
                    dt_str = str(dt_key)
                    if dt_str not in ts_iso_cache:
                        ts_iso_cache[dt_str] = da.json_safe(pd.Timestamp(dt_str))
                    cs_rows.append({"horizon_bars": h, "frequency": "1d", "signal_timestamp": ts_iso_cache[dt_str], "spearman_ic": float(mean_val) if pd.notna(mean_val) else None})
        ic_by_h[fid], q_by_h[fid], cs_by_h[fid] = ic_rows, q_rows, cs_rows
    return {"mode": "daily_legacy" if runs else "empty", "runs": runs, "splits": {}, "portfolio_metrics": {}, "ic": ic_by_h, "quantiles": q_by_h, "cross_sections": cs_by_h, "tables": tables}


def _load_daily_legacy_for_factors(conn: Any, tables: set[str], factor_names: Sequence[str]) -> dict[str, Any]:
    """Query `factor_analysis_results` / `factor_monthly_results` strictly for target factors."""
    targets, df = list(dict.fromkeys(str(f) for f in factor_names if f)), pd.DataFrame()
    col_names = ["factor_name", "ts", "horizon", "quantile", "ic", "ir", "ret"]
    if targets and "factor_analysis_results" in tables:
        cols = {row[1] for row in conn.execute("PRAGMA table_info('factor_analysis_results')").fetchall()}
        if {"factor_name", "ic"} <= cols:
            ex = lambda c, fb: c if c in cols else fb
            df = pd.DataFrame(conn.execute(
                f"SELECT factor_name, CAST({ex('date', 'NULL')} AS VARCHAR), CAST({ex('period', '1')} AS BIGINT), CAST({ex('quantile', 'NULL')} AS BIGINT), "
                f"ic, CAST({ex('ir', 'NULL')} AS DOUBLE), CAST({ex('return', 'NULL')} AS DOUBLE) FROM factor_analysis_results WHERE factor_name IN (SELECT unnest(?))", [targets],
            ).fetchall(), columns=col_names)
        elif "ic" in cols and "daily_factor" in targets:
            df = pd.DataFrame([("daily_factor", None, 1, None, r[0], None, None) for r in conn.execute("SELECT ic FROM factor_analysis_results").fetchall()], columns=col_names)
    if targets and df.empty and "factor_monthly_results" in tables:
        df = pd.DataFrame(conn.execute(
            "SELECT factor_name, year_month || '-01', period_days, NULL, monthly_ic, monthly_ir, NULL "
            "FROM factor_monthly_results WHERE factor_name IN (SELECT unnest(?)) ORDER BY factor_name, year_month", [targets],
        ).fetchall(), columns=col_names)
    return _build_daily_legacy_payload_from_df(df, tables)


def _clear_snapshot_cache() -> None:
    """Clear bounded in-process DuckDB caches (intended for tests)."""
    with _SNAPSHOT_CACHE_LOCK:
        _SNAPSHOT_CACHE.clear()
        _POOL_CATALOG_CACHE.clear()
        _DAILY_AGG_CACHE.clear()
        _DAILY_PAGE_CACHE.clear()
        _TEARSHEET_CACHE.clear()
    with _CORR_CACHE_LOCK:
        _CORR_CACHE.clear()


def _build_bar_eval_snapshot(
    resolved: Path,
    tables: set[str],
    runs: list[dict[str, Any]],
    grouped: Mapping[str, Any],
    *,
    all_runs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    mode_runs = all_runs if all_runs is not None else runs
    mode = "bar_evaluation_v2" if grouped["has_split_table"] and any(r.get("result_schema_version") == "bar_evaluation.v2" for r in mode_runs) else "bar_evaluation_v1"
    for r in runs:
        r["data_source"] = mode
    return {
        "db_path": resolved, "mode": mode, "runs": runs, "splits": grouped["splits"],
        "portfolio_metrics": grouped.get("portfolio_metrics", {}),
        "portfolio_metrics_loaded": bool(grouped.get("portfolio_metrics_loaded", True)),
        "tables": tables,
        "ic": grouped["ic"], "quantiles": grouped["quantiles"], "cross_sections": grouped["cross_sections"],
    }


def _get_cached_snapshot(resolved: Path) -> dict[str, Any] | None:
    if (cache_key := _stat_cache_key(resolved)) is None:
        return None
    with _SNAPSHOT_CACHE_LOCK:
        if (cached := _SNAPSHOT_CACHE.get(cache_key)) is not None:
            _SNAPSHOT_CACHE.move_to_end(cache_key)
        return cached


def _load_snapshot_uncached(db_path: str | Path) -> dict[str, Any]:
    with _open_dashboard_db(db_path) as conn:
        resolved, tables = Path(db_path).expanduser().resolve(), _table_set(conn)
        if set(BAR_EVALUATION_BASE_TABLES) <= tables and (runs := query_runs_on_connection(conn)):
            hashes = [r["identity_hash"] for r in runs]
            grouped = fetch_grouped_evaluation_tables(conn, hashes, table_names=tables, include_portfolio_metrics=False)
            return _build_bar_eval_snapshot(resolved, tables, runs, grouped)
        mode = "daily_legacy" if ("factor_analysis_results" in tables or "factor_monthly_results" in tables) else "empty"
        return {"db_path": resolved, "mode": mode, "runs": [], "splits": {}, "portfolio_metrics": {}, "portfolio_metrics_loaded": True, "ic": {}, "quantiles": {}, "cross_sections": {}, "tables": tables}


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


def _duckdb_epoch_ns_expr(col_expr: str, col_type: str) -> str:
    upper = col_type.upper()
    if "DATE" in upper and "TIMESTAMP" not in upper:
        return f"epoch_ns(CAST({col_expr} AS TIMESTAMP))"
    if any(tok in upper for tok in ("CHAR", "TEXT", "STR")):
        return f"epoch_ns(CAST({col_expr} AS TIMESTAMPTZ))"
    return f"epoch_ns({col_expr})"


def _flush_carryover_cross_section(
    carry_e: list[pa.Array],
    carry_f: list[np.ndarray],
    carry_v: list[np.ndarray],
    acc: da.DailyCrossSectionalSpearmanAccumulator,
) -> None:
    e_cat = pa.concat_arrays(carry_e) if len(carry_e) > 1 else carry_e[0]
    e_codes = pc.dictionary_encode(e_cat).indices.to_numpy(zero_copy_only=False)
    f_arr = np.concatenate(carry_f) if len(carry_f) > 1 else carry_f[0]
    v_arr = np.concatenate(carry_v) if len(carry_v) > 1 else carry_v[0]
    acc.add_indexed_cross_section(e_codes, f_arr, v_arr)


def _stream_arrow_into_accumulator(
    conn: Any,
    sql: str,
    params: Sequence[Any],
    acc: da.DailyCrossSectionalSpearmanAccumulator,
) -> None:
    """Stream (t_ns, entity, factor_idx, value) ordered by t_ns via DuckDB Arrow reader."""
    conn.execute("SET TimeZone = 'UTC'")
    conn.execute("SET preserve_insertion_order=false")
    reader = conn.execute(sql, list(params)).to_arrow_reader(batch_size=_CORR_ARROW_BATCH_SIZE)
    carry_t: int | None = None
    carry_e: list[pa.Array] = []
    carry_f: list[np.ndarray] = []
    carry_v: list[np.ndarray] = []
    for batch in reader:
        if batch.num_rows == 0:
            continue
        t_col = batch.column(0)
        t_np = (
            t_col.to_numpy(zero_copy_only=False)
            if pa.types.is_int64(t_col.type)
            else t_col.cast(pa.timestamp("ns")).cast(pa.int64()).to_numpy(zero_copy_only=False)
        )
        e_col = batch.column(1)
        f_np = batch.column(2).to_numpy(zero_copy_only=False)
        v_np = batch.column(3).to_numpy(zero_copy_only=False)
        splits = np.flatnonzero(t_np[1:] != t_np[:-1]) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(t_np)]))
        e_codes_all = (
            pc.dictionary_encode(e_col).indices.to_numpy(zero_copy_only=False)
            if len(starts) > 1
            else None
        )
        for idx, (s, e) in enumerate(zip(starts, ends)):
            cur_t = int(t_np[s])
            is_last = idx == len(starts) - 1
            if carry_t is not None and cur_t != carry_t:
                _flush_carryover_cross_section(carry_e, carry_f, carry_v, acc)
                carry_t = None
                carry_e, carry_f, carry_v = [], [], []
            if is_last:
                carry_t = cur_t
                carry_e.append(e_col.slice(s, e - s))
                carry_f.append(f_np[s:e])
                carry_v.append(v_np[s:e])
            elif carry_t is not None and cur_t == carry_t:
                carry_e.append(e_col.slice(s, e - s))
                carry_f.append(f_np[s:e])
                carry_v.append(v_np[s:e])
                _flush_carryover_cross_section(carry_e, carry_f, carry_v, acc)
                carry_t = None
                carry_e, carry_f, carry_v = [], [], []
            else:
                assert e_codes_all is not None
                acc.add_indexed_cross_section(e_codes_all[s:e], f_np[s:e], v_np[s:e])
    if carry_t is not None:
        _flush_carryover_cross_section(carry_e, carry_f, carry_v, acc)


def _build_streaming_corr_sql(
    *,
    source_sql: str,
    time_col: str,
    time_expr: str,
    entity_col: str,
    factor_col: str,
    has_created_at: bool,
    n_targets: int,
    extra_where: str = "",
) -> str:
    vals_sql = ", ".join(f"(?, {i})" for i in range(n_targets))
    if not has_created_at:
        return (
            f"WITH fm(fkey, fidx) AS (VALUES {vals_sql}) "
            f"SELECT {time_expr} AS t, CAST(fv.{entity_col} AS VARCHAR) AS e, CAST(fm.fidx AS SMALLINT) AS f, MAX(fv.factor_value) AS v "
            f"FROM {source_sql} AS fv INNER JOIN fm ON fv.{factor_col} = fm.fkey "
            f"WHERE fv.factor_value IS NOT NULL AND isfinite(fv.factor_value) "
            f"AND fv.{time_col} IS NOT NULL AND fv.{entity_col} IS NOT NULL{extra_where} "
            "GROUP BY 1, 2, 3 ORDER BY 1"
        )
    return (
        f"WITH fm(fkey, fidx) AS (VALUES {vals_sql}), "
        "dedup AS ("
        f"SELECT {time_expr} AS t, CAST(fv.{entity_col} AS VARCHAR) AS e, CAST(fm.fidx AS SMALLINT) AS f, fv.created_at AS c, MAX(fv.factor_value) AS v "
        f"FROM {source_sql} AS fv INNER JOIN fm ON fv.{factor_col} = fm.fkey "
        "WHERE fv.factor_value IS NOT NULL AND isfinite(fv.factor_value) "
        f"AND fv.{time_col} IS NOT NULL AND fv.{entity_col} IS NOT NULL{extra_where} "
        "GROUP BY 1, 2, 3, 4"
        ") "
        "SELECT dedup.t AS t, dedup.e AS e, dedup.f AS f, "
        "COALESCE(arg_max(dedup.v, dedup.c), MAX(dedup.v)) AS v "
        "FROM dedup GROUP BY dedup.t, dedup.e, dedup.f ORDER BY dedup.t"
    )


def _compute_daily_factor_values_correlation(
    snap: Mapping[str, Any],
    factors: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Stream stored factor values into daily cross-sectional Spearman with single-methodology exclusion."""
    resolved = [f for f in factors if f.get("factor_id")]
    if len(resolved) < 2:
        return None, "Fewer than 2 candidate factors have resolved factor identifiers; using cross-section IC Spearman correlation."
    db_path, tables = snap["db_path"], snap["tables"]
    runs_by_id = {r["identity_hash"]: r for r in snap["runs"]}
    store = MarketFactorValueStore.beside_results_database(db_path)
    has_sidecar = store.identities_path.is_file()
    bound: dict[str, str] = {}
    unique_targets: list[str] = []
    acc: da.DailyCrossSectionalSpearmanAccumulator | None = None
    try:
        with _open_dashboard_db(db_path) as conn:
            if "market_factor_values" in tables or has_sidecar:
                if has_sidecar:
                    id_df = store.list_identities()
                    cands = id_df.to_dict("records") if not id_df.empty else []
                else:
                    cols = {r[1] for r in conn.execute("PRAGMA table_info('market_factor_values')").fetchall()}
                    opt = lambda col: f", {col}" if col in cols else f", NULL AS {col}"
                    cands = [
                        {"factor_identity_hash": r[0], "factor_id": r[1], "frequency": r[2], "slot_id": r[3], "slot_config_hash": r[4], "session_view": r[5]}
                        for r in conn.execute(
                            f"SELECT DISTINCT factor_identity_hash, factor_id, frequency{opt('slot_id')}{opt('slot_config_hash')}{opt('session_view')} "
                            "FROM market_factor_values WHERE factor_id IN (SELECT unnest(?))",
                            [[str(f["factor_id"]) for f in resolved]],
                        ).fetchall()
                    ]
                bound = _bind_scheme_b_hashes(resolved, runs_by_id, cands)
                unique_targets = list(dict.fromkeys(bound.values()))
                if len(bound) < 2:
                    return None, "Fewer than 2 candidate factors have stored factor values; using cross-section IC Spearman correlation."
                if "market_factor_values" in tables:
                    info = conn.execute("PRAGMA table_info('market_factor_values')").fetchall()
                    cols, col_types = {r[1] for r in info}, {r[1]: str(r[2]) for r in info}
                    sql = _build_streaming_corr_sql(
                        source_sql="market_factor_values", time_col="timestamp_utc",
                        time_expr=_duckdb_epoch_ns_expr("fv.timestamp_utc", col_types.get("timestamp_utc", "TIMESTAMP")),
                        entity_col="instrument_id", factor_col="factor_identity_hash",
                        has_created_at="created_at" in cols, n_targets=len(unique_targets),
                    )
                    params: list[Any] = list(unique_targets)
                else:
                    plan = store.plan_read(factor_identity_hash=unique_targets)
                    if not plan.shard_paths:
                        return None, "Fewer than 2 candidate factors have stored factor values; using cross-section IC Spearman correlation."
                    sql = _build_streaming_corr_sql(
                        source_sql=f"({plan.sql})", time_col="timestamp_utc",
                        time_expr="epoch_ns(fv.timestamp_utc)", entity_col="instrument_id",
                        factor_col="factor_identity_hash", has_created_at=True, n_targets=len(unique_targets),
                    )
                    params = [*unique_targets, [str(p) for p in plan.shard_paths], *plan.params]
            elif "factor_values" in tables:
                info = conn.execute("PRAGMA table_info('factor_values')").fetchall()
                cols, col_types = {row[1] for row in info}, {row[1]: str(row[2]) for row in info}
                spec = (
                    ("date", "stock_code", "factor_name")
                    if {"date", "stock_code", "factor_name", "factor_value"} <= cols
                    else (("timestamp_utc", "instrument_id", "factor_id") if {"timestamp_utc", "instrument_id", "factor_id", "factor_value"} <= cols else None)
                )
                fids_res = [str(f["factor_id"]) for f in resolved]
                is_daily = lambda f, r: (
                    f.get("data_source") == "daily_legacy" or r.get("data_source") == "daily_legacy"
                    or (bool(freq := f.get("frequency")) and (str(freq).strip().lower() in ("1d", "d", "daily") or frequency_matches([str(freq)], "1d")))
                )
                slots = {s for f in resolved if (s := f.get("slot_id") or runs_by_id.get(f["id"], {}).get("slot_id"))}
                no_multi_slot_bar = len(slots) <= 1 and not (
                    len(slots) == 1 and any(f.get("data_source") != "daily_legacy" and runs_by_id.get(f["id"], {}).get("data_source") != "daily_legacy" for f in resolved)
                )
                unique_fids = list(dict.fromkeys(fids_res))
                can_bind = (
                    spec is not None and len(unique_fids) == len(resolved)
                    and all(is_daily(f, runs_by_id.get(f["id"], {})) for f in factors) and no_multi_slot_bar
                )
                if spec == ("timestamp_utc", "instrument_id", "factor_id") and "frequency" in cols and len(unique_fids) == len(resolved):
                    can_bind = all(f.get("frequency") for f in resolved) and len({str(f["frequency"]) for f in resolved}) == 1 and len(slots) <= 1
                if not can_bind:
                    return None, "No multi-factor value panel with identity binding; using cross-section IC Spearman correlation."
                bound = {str(f["id"]): str(f["factor_id"]) for f in resolved}
                unique_targets = unique_fids
                time_col, entity_col, factor_col = spec
                extra_where = " AND fv.frequency = ?" if (factor_col == "factor_id" and "frequency" in cols) else ""
                sql = _build_streaming_corr_sql(
                    source_sql="factor_values", time_col=time_col,
                    time_expr=_duckdb_epoch_ns_expr(f"fv.{time_col}", col_types.get(time_col, "DATE")),
                    entity_col=entity_col, factor_col=factor_col,
                    has_created_at="created_at" in cols, n_targets=len(unique_targets), extra_where=extra_where,
                )
                params = [*unique_targets, str(resolved[0]["frequency"])] if extra_where else list(unique_targets)
            else:
                return None, "No multi-factor value panel with identity binding; using cross-section IC Spearman correlation."
            acc = da.DailyCrossSectionalSpearmanAccumulator(len(unique_targets))
            _stream_arrow_into_accumulator(conn, sql, params, acc)
    except (duckdb.Error, pa.ArrowException, OSError, KeyError, TypeError, ValueError, BarEvaluationPreconditionError):
        return None, "Factor value panel read exceeded memory/query budget; using cross-section IC Spearman correlation."

    assert acc is not None
    target_corr, target_overlaps = acc.finalize()
    obs_counts = acc.observed_counts
    target_idx = {key: pos for pos, key in enumerate(unique_targets)}
    all_fids = [str(f["id"]) for f in factors]
    all_labels = [str(f["display_name"]) for f in factors]
    missing_pairs_total = len(factors) - 1

    missing_excluded: list[dict[str, Any]] = []
    stored_orig: list[int] = []
    stored_tidx: list[int] = []
    for idx, f in enumerate(factors):
        fid = str(f["id"])
        tkey = bound.get(fid)
        t_pos = target_idx.get(tkey) if tkey is not None else None
        if t_pos is None or int(obs_counts[t_pos]) <= 0:
            missing_excluded.append({
                "id": fid,
                "display_name": all_labels[idx],
                "reason": "missing_factor_values",
                "missing_pairs": missing_pairs_total,
            })
        else:
            stored_orig.append(idx)
            stored_tidx.append(t_pos)

    if len(stored_orig) < 2:
        return None, "Fewer than 2 candidate factors have stored factor values; using cross-section IC Spearman correlation."

    sub_corr = target_corr[np.ix_(stored_tidx, stored_tidx)]
    sub_overlaps = target_overlaps[np.ix_(stored_tidx, stored_tidx)]
    nonconst_diag = acc.nonconst_diag_periods
    for a, ta in enumerate(stored_tidx):
        for b in range(a + 1, len(stored_tidx)):
            if stored_tidx[b] == ta:
                n_valid = int(nonconst_diag[ta])
                sub_overlaps[a, b] = sub_overlaps[b, a] = n_valid
                sub_corr[a, b] = sub_corr[b, a] = 1.0 if n_valid >= acc.min_valid_periods else np.nan
    sub_fids = [all_fids[i] for i in stored_orig]
    sub_labels = [all_labels[i] for i in stored_orig]
    pruned = da.prune_incomplete_correlation_matrix(sub_corr, sub_fids, overlaps=sub_overlaps, labels=sub_labels)
    kept_sub = pruned["kept_indices"]
    if len(kept_sub) < 2:
        return None, (
            f"Insufficient daily cross-section overlap (>= {da.DEFAULT_MIN_VALID_PERIODS} periods "
            f"with >= {da.DEFAULT_MIN_COMMON_ENTITIES} common entities) among stored factor values; "
            "using cross-section IC Spearman correlation."
        )

    kept_orig = [stored_orig[k] for k in kept_sub]
    return {
        "mode": "daily_cross_sectional_spearman",
        "degraded_reason": None,
        "corr_matrix": sub_corr[np.ix_(kept_sub, kept_sub)],
        "overlaps": sub_overlaps[np.ix_(kept_sub, kept_sub)],
        "factor_ids": [all_fids[i] for i in kept_orig],
        "labels": [all_labels[i] for i in kept_orig],
        "excluded_factors": missing_excluded + list(pruned["excluded_factors"]),
        "methodology": {
            "min_common_entities": da.DEFAULT_MIN_COMMON_ENTITIES,
            "min_valid_periods": da.DEFAULT_MIN_VALID_PERIODS,
            "aggregation": "equal_weight_mean_daily_spearman",
        },
    }, ""


def _cs_points(snap: Mapping[str, Any], fid: str, horizon: int | None, frequency: str | None = None) -> dict[str, float]:
    return {str(r["signal_timestamp"]): float(r["spearman_ic"]) for r in _match_freq(snap["cross_sections"].get(fid, []), frequency)
            if (horizon is None or int(r["horizon_bars"]) == int(horizon)) and r.get("spearman_ic") is not None}


def _compute_correlation_core(snap: Mapping[str, Any], factors: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n, fids, labels = len(factors), [str(f["id"]) for f in factors], [str(f["display_name"]) for f in factors]
    if n < 2:
        reason = "Empty factor universe; no correlation matrix available." if n == 0 else "Single factor; pairwise correlation requires at least 2 factors."
        return {"mode": "single_factor_degraded", "degraded_reason": reason, "corr_matrix": np.ones((n, n)), "overlaps": np.zeros((n, n), dtype=np.int64), "factor_ids": fids, "labels": labels, "excluded_factors": [], "methodology": None}
    off_diag = ~np.eye(n, dtype=bool)
    daily_core, fallback_reason = _compute_daily_factor_values_correlation(snap, factors)
    if daily_core is not None:
        return daily_core
    series_map = {f["id"]: pts for f in factors if (pts := _cs_points(snap, f["id"], f.get("horizon_bars"), f.get("frequency")))}
    if len(series_map) >= 2:
        all_ts = sorted({ts for pts in series_map.values() for ts in pts})
        corr, overlaps = da.compute_spearman_matrix(np.array([[series_map.get(f["id"], {}).get(ts, np.nan) for f in factors] for ts in all_ts], dtype=np.float64), min_overlap=3)
        if np.any(np.isfinite(corr[off_diag])):
            return {"mode": "cross_section_ic_spearman", "degraded_reason": fallback_reason,
                    "corr_matrix": corr, "overlaps": overlaps, "factor_ids": fids, "labels": labels, "excluded_factors": [], "methodology": None}
    all_horizons = sorted({int(r["horizon_bars"]) for f in factors for r in _match_freq(snap["ic"].get(f["id"], []), f.get("frequency"))})
    if len(all_horizons) >= 3:
        by_fid = [{h: _ic_point(_pick_ic_row(_match_freq(snap["ic"].get(f["id"], []), f.get("frequency")), h)) for h in all_horizons} for f in factors]
        prof = np.array([[m[h] if m.get(h) is not None else np.nan for m in by_fid] for h in all_horizons], dtype=np.float64)
        corr, overlaps = da.compute_spearman_matrix(prof, min_overlap=3)
        if np.any(np.isfinite(corr[off_diag])):
            return {"mode": "horizon_profile_fallback", "degraded_reason": "Insufficient overlapping factor values or cross-section IC series; using horizon IC profile fallback.",
                    "corr_matrix": corr, "overlaps": overlaps, "factor_ids": fids, "labels": labels, "excluded_factors": [], "methodology": None}
    empty_corr = np.full((n, n), np.nan, dtype=np.float64)
    np.fill_diagonal(empty_corr, 1.0)
    return {"mode": "insufficient", "degraded_reason": "Insufficient overlapping factor values, cross-section IC series, or common horizons; correlation matrix degraded to insufficient.",
            "corr_matrix": empty_corr, "overlaps": np.zeros((n, n), dtype=np.int64), "factor_ids": fids, "labels": labels, "excluded_factors": [], "methodology": None}


def _reorder_correlation(core: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    clust = da.compute_hierarchical_clustering(
        core["corr_matrix"], core["labels"], factor_ids=core["factor_ids"], overlaps=core["overlaps"],
    )
    leaves, corr, overlaps = clust["leaves"], core["corr_matrix"], core["overlaps"]
    return {
        "mode": core["mode"], "degraded_reason": core["degraded_reason"],
        "factor_ids": [core["factor_ids"][i] for i in leaves], "labels": [core["labels"][i] for i in leaves],
        "matrix": [[corr[i, j] for j in leaves] for i in leaves], "overlap_counts": [[int(overlaps[i, j]) for j in leaves] for i in leaves],
        "cluster_ids": [clust["cluster_ids"][i] for i in leaves],
        "excluded_factors": list(core.get("excluded_factors") or clust.get("excluded_factors") or []),
        "methodology": core.get("methodology"),
        "dendrogram": {"icoord": clust["icoord"], "dcoord": clust["dcoord"], "ivl": clust["ivl"], "leaves": leaves},
    }, clust


def _filter_runs(snap: Mapping[str, Any], filters: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    slot_f, freq_f, mode_f = _clean_filter(filters, "slot_id"), _clean_filter(filters, "frequency"), _clean_filter(filters, "analysis_mode")
    cal_f, split_f, cal_stat_f, search_f = _clean_filter(filters, "calendar_id"), _clean_filter(filters, "split"), _clean_filter(filters, "calibration_status"), _clean_filter(filters, "search")
    holm_f, anomaly_f = _bool_filter(filters, "holm_only"), _bool_filter(filters, "anomaly_only")
    ic_min, ic_max = _parse_rank_ic_bounds(filters)
    out = []
    for run in snap["runs"]:
        if (slot_f and run.get("slot_id") != slot_f) or (mode_f and run.get("analysis_mode") != mode_f) or (cal_f and run.get("calendar_id") != cal_f):
            continue
        if (item := _summarize_run(run, snap, requested_split=split_f, requested_frequency=freq_f)) is None or (cal_stat_f and item["calibration_status"] != cal_stat_f):
            continue
        if holm_f and not _matches_holm(item):
            continue
        if anomaly_f and not _is_anomaly(item):
            continue
        if not _matches_rank_ic_range(item, ic_min, ic_max):
            continue
        if not _matches_search(item, search_f):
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
    with _open_dashboard_db(resolved) as conn:
        tables = _table_set(conn)
        run_count = int(conn.execute("SELECT COUNT(*) FROM bar_evaluation_runs").fetchone()[0]) if "bar_evaluation_runs" in tables else 0
    return {
        "db_exists": True, "run_count": run_count,
        "tables": {"bar_evaluation": set(BAR_EVALUATION_BASE_TABLES) <= tables, "daily_legacy": "factor_analysis_results" in tables or "factor_monthly_results" in tables,
                   "factor_values": "factor_values" in tables or "market_factor_values" in tables or MarketFactorValueStore.beside_results_database(resolved).identities_path.is_file()},
    }


def _sort_pool_entries(counts: Mapping[str, int]) -> list[dict[str, Any]]:
    return [
        {"id": pid, "label": pr.pool_label(pid), "factor_count": cnt, "is_synthesis_group": pid == pr.SYNTHESIS_BENCHMARK_POOL_ID}
        for pid, cnt in sorted(counts.items(), key=lambda kv: (1 if kv[0] == pr.SYNTHESIS_BENCHMARK_POOL_ID else 0, -kv[1], kv[0]))
    ]


def _build_daily_pool_catalog_on_conn(conn: Any, tables: set[str], *, known_pools: Iterable[str] | None = None) -> dict[str, Any]:
    names, source_table, cols = [], None, set()
    if "factor_analysis_results" in tables:
        cols = {r[1] for r in conn.execute("PRAGMA table_info('factor_analysis_results')").fetchall()}
        if {"factor_name", "ic"} <= cols:
            names = [str(r[0]) for r in conn.execute("SELECT DISTINCT factor_name FROM factor_analysis_results WHERE factor_name IS NOT NULL").fetchall()]
            source_table = "factor_analysis_results" if names else None
        elif "ic" in cols and conn.execute("SELECT 1 FROM factor_analysis_results LIMIT 1").fetchone() is not None:
            names, source_table = ["daily_factor"], "factor_analysis_results_ic_only"
    if not names and "factor_monthly_results" in tables:
        cols = {r[1] for r in conn.execute("PRAGMA table_info('factor_monthly_results')").fetchall()}
        names = [str(r[0]) for r in conn.execute("SELECT DISTINCT factor_name FROM factor_monthly_results WHERE factor_name IS NOT NULL").fetchall()]
        source_table = "factor_monthly_results" if names else None
    if not names:
        return {"mode": "empty", "source_table": None, "cols": set(), "pools": [], "pool_to_factors": {}, "factor_to_pool": {}, "total_factors": 0, "tables": tables}
    discovered = pr.discover_known_pools(conn, tables=tables, known_pools=known_pools)
    pool_to_factors, factor_to_pool = {}, {}
    for fname in sorted(names):
        pid, disp = pr.resolve_factor_pool(fname, discovered)
        pool_to_factors.setdefault(pid, []).append(fname)
        factor_to_pool[fname] = (pid, pr.pool_label(pid), disp)
    return {"mode": "daily_legacy", "source_table": source_table, "cols": cols, "tables": tables,
            "pools": _sort_pool_entries({k: len(v) for k, v in pool_to_factors.items()}),
            "pool_to_factors": pool_to_factors, "factor_to_pool": factor_to_pool, "total_factors": len(names)}


def _get_daily_pool_catalog(db_path: str | Path, *, known_pools: Iterable[str] | None = None) -> dict[str, Any] | None:
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    resolved = Path(db_path).expanduser().resolve()
    before_key = _stat_cache_key(resolved) if known_pools is None else None
    if before_key is not None and (cached := _lru_get(_POOL_CATALOG_CACHE, before_key)) is not None:
        return cached
    with _open_dashboard_db(resolved) as conn:
        tables = _table_set(conn)
        if set(BAR_EVALUATION_BASE_TABLES) <= tables and conn.execute("SELECT 1 FROM bar_evaluation_runs LIMIT 1").fetchone() is not None:
            return None
        cat = _build_daily_pool_catalog_on_conn(conn, tables, known_pools=known_pools)
    stable_key = before_key if (before_key is not None and before_key == _stat_cache_key(resolved)) else None
    cat["stat_key"] = stable_key
    if stable_key is not None:
        _lru_put(_POOL_CATALOG_CACHE, stable_key, cat, _SNAPSHOT_CACHE_MAXSIZE, match_prefix=resolved)
    return cat


def _daily_meta_matches(filters: Mapping[str, Any] | None, *, ignore: str | None = None) -> bool:
    if ignore != "calibration_status" and _bool_filter(filters, "holm_only"):
        return False
    slot_f, freq_f, mode_f, cal_f, split_f, cal_stat_f = (_clean_filter(filters, k) for k in ("slot_id", "frequency", "analysis_mode", "calendar_id", "split", "calibration_status"))
    return (
        slot_f is None
        and (ignore == "frequency" or freq_f is None or frequency_matches(["1d"], freq_f))
        and (ignore == "analysis_mode" or mode_f is None or mode_f == "cross_sectional")
        and (cal_f is None or cal_f == "daily")
        and (split_f is None or split_f == "full")
        and (ignore == "calibration_status" or cal_stat_f is None or cal_stat_f == "uncalibrated")
    )


def _normalize_neutralization_param(neutralization: str | None) -> str | None:
    if neutralization is None:
        return None
    if not isinstance(neutralization, str):
        raise DashboardValidationError(
            f"Unsupported neutralization mode: {neutralization!r}; expected one of {VALID_NEUTRALIZATION_MODES}",
            "invalid_neutralization",
            status_code=400,
        )
    mode = neutralization.strip().lower()
    if mode not in VALID_NEUTRALIZATION_MODES:
        raise DashboardValidationError(
            f"Unsupported neutralization mode: {neutralization!r}; expected one of {VALID_NEUTRALIZATION_MODES}",
            "invalid_neutralization",
            status_code=400,
        )
    return mode


def _run_neutralization_mode(run: Mapping[str, Any]) -> str:
    raw_mode = run.get("neutralization_mode")
    if isinstance(raw_mode, str) and (m := raw_mode.strip().lower()) in VALID_NEUTRALIZATION_MODES and m != "raw":
        return m
    data_id = run.get("data_identity")
    neut = data_id.get("neutralization") if isinstance(data_id, Mapping) else None
    meta_mode = neut.get("mode") if isinstance(neut, Mapping) else None
    if isinstance(meta_mode, str) and (m := meta_mode.strip().lower()) in VALID_NEUTRALIZATION_MODES:
        return m
    return "raw"


def _is_better_dedup_candidate(cand: Mapping[str, Any], cur: Mapping[str, Any]) -> bool:
    cand_raw = _run_neutralization_mode(cand) == "raw"
    cur_raw = _run_neutralization_mode(cur) == "raw"
    if cand_raw != cur_raw:
        return cand_raw
    return (str(cand.get("ingested_at_utc") or ""), str(cand.get("identity_hash") or "")) > (
        str(cur.get("ingested_at_utc") or ""), str(cur.get("identity_hash") or "")
    )


def _dedup_factor_pool_key(
    run: Mapping[str, Any],
    by_hid: Mapping[str, tuple[str, str, str]],
) -> tuple[Any, ...]:
    hid = str(run["identity_hash"])
    fid = _resolve_factor_id(run)[0]
    pid = by_hid[hid][0]
    return (fid, pid) if fid is not None else ("__hash__", hid, pid)


_STRICT_NEUTRALIZATION_KEYS = ("exposure_revision", "sample_scope")
_RESIDUAL_NEUTRALIZATION_KEYS = (
    "winsorize_method",
    "winsorize_percentile",
    "mad_n",
    "min_group",
    "industry_missing",
    "min_stocks",
)
_SPLIT_CONFIG_WINDOW_KEYS = ("train_end", "oos_start", "quantile_scheme")
_SPLIT_RESULT_ONLY_KEYS = frozenset(
    {"turnover", "split_purged_count", "fit_identity", "instrument_ic_summaries", "horizons"}
)


def _canon_json(val: Any) -> str:
    return json.dumps(val, sort_keys=True, separators=(",", ":"))


def _split_config_window_signature(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return raw
    if not isinstance(raw, Mapping):
        return raw
    return {
        str(split_name): (
            {k: entry.get(k) for k in _SPLIT_CONFIG_WINDOW_KEYS}
            if isinstance(entry, Mapping)
            else entry
        )
        for split_name, entry in raw.items()
        if str(split_name) not in _SPLIT_RESULT_ONLY_KEYS
    }


def _base_config_fingerprint(run: Mapping[str, Any]) -> tuple[str, Any]:
    summary_path, expected = run.get("summary_path"), run.get("summary_sha256")
    if isinstance(summary_path, str) and summary_path.strip() and (path := Path(summary_path)).is_file():
        try:
            raw = path.read_bytes()
            if isinstance(expected, str) and len(expected) == 64 and all(c in "0123456789abcdef" for c in expected.lower()):
                if hashlib.sha256(raw).hexdigest() != expected.lower():
                    return ("summary_mismatch", run.get("identity_hash"))
            doc = json.loads(raw)
            if isinstance(doc, Mapping) and isinstance((cfg := doc.get("config")), Mapping):
                base = {k: v for k, v in cfg.items() if k != "neutralization"}
                return ("base_config", hashlib.sha256(_canon_json(base).encode("utf-8")).hexdigest())
        except (OSError, ValueError, TypeError):
            pass
    return ("persisted_only", None)


def _run_prefilter_key(run: Mapping[str, Any], by_hid: Mapping[str, tuple[str, str, str]]) -> tuple[Any, ...]:
    hid = str(run["identity_hash"])
    return (_resolve_factor_id(run)[0], by_hid[hid][0], run.get("slot_id"), run.get("frequency"), run.get("analysis_mode"), run.get("calendar_id"))


def _runs_are_attribution_compatible(
    base_run: Mapping[str, Any],
    cand_run: Mapping[str, Any],
    by_hid: Mapping[str, tuple[str, str, str]],
) -> bool:
    if _run_prefilter_key(base_run, by_hid) != _run_prefilter_key(cand_run, by_hid):
        return False
    if _resolve_factor_id(base_run)[0] is None:
        return str(base_run["identity_hash"]) == str(cand_run["identity_hash"])
    b_did = base_run.get("data_identity") if isinstance(base_run.get("data_identity"), Mapping) else {}
    c_did = cand_run.get("data_identity") if isinstance(cand_run.get("data_identity"), Mapping) else {}
    b_grp = b_did.get("attribution_group_hash")
    c_grp = c_did.get("attribution_group_hash")
    b_grp_s = b_grp.strip() if isinstance(b_grp, str) and b_grp.strip() else None
    c_grp_s = c_grp.strip() if isinstance(c_grp, str) and c_grp.strip() else None
    if b_grp_s is not None or c_grp_s is not None:
        return b_grp_s is not None and b_grp_s == c_grp_s
    b_fp, c_fp = _base_config_fingerprint(base_run), _base_config_fingerprint(cand_run)
    if b_fp[0] == "summary_mismatch" or c_fp[0] == "summary_mismatch":
        return False
    if b_fp[0] == "base_config" and c_fp[0] == "base_config" and b_fp != c_fp:
        return False
    b_in = base_run.get("input_file_hashes") if isinstance(base_run.get("input_file_hashes"), Mapping) else {}
    c_in = cand_run.get("input_file_hashes") if isinstance(cand_run.get("input_file_hashes"), Mapping) else {}
    for b_val, c_val in (
        (base_run.get("slot_config_hash"), cand_run.get("slot_config_hash")),
        (base_run.get("view"), cand_run.get("view")),
        (base_run.get("boundary_policy"), cand_run.get("boundary_policy")),
        (base_run.get("bucket_strategy"), cand_run.get("bucket_strategy")),
        (base_run.get("calendar_hash"), cand_run.get("calendar_hash")),
        (b_did.get("factor_identity_hash"), c_did.get("factor_identity_hash")),
        (b_in.get("execution_bars_sha256"), c_in.get("execution_bars_sha256")),
        (bool(base_run.get("has_split")), bool(cand_run.get("has_split"))),
        (
            _canon_json(_split_config_window_signature(base_run.get("split_config_json"))),
            _canon_json(_split_config_window_signature(cand_run.get("split_config_json"))),
        ),
    ):
        if b_val != c_val:
            return False
    b_raw = b_did.get("raw_factor_values_sha256")
    c_raw = c_did.get("raw_factor_values_sha256")
    b_raw_s = b_raw.strip() if isinstance(b_raw, str) and b_raw.strip() else None
    c_raw_s = c_raw.strip() if isinstance(c_raw, str) and c_raw.strip() else None
    if b_raw_s != c_raw_s:
        return False
    b_neut = b_did.get("neutralization") if isinstance(b_did.get("neutralization"), Mapping) else {}
    c_neut = c_did.get("neutralization") if isinstance(c_did.get("neutralization"), Mapping) else {}
    for k in _STRICT_NEUTRALIZATION_KEYS:
        if _canon_json(b_neut.get(k)) != _canon_json(c_neut.get(k)):
            return False
    both_residual = _run_neutralization_mode(base_run) != "raw" and _run_neutralization_mode(cand_run) != "raw"
    for k in _RESIDUAL_NEUTRALIZATION_KEYS:
        bv, cv = b_neut.get(k), c_neut.get(k)
        if not both_residual and (bv is None or cv is None):
            continue
        if _canon_json(bv) != _canon_json(cv):
            return False
    return True


def _dedupe_runs_by_factor_pool(
    runs: Sequence[Mapping[str, Any]],
    by_hid: Mapping[str, tuple[str, str, str]],
) -> list[dict[str, Any]]:
    chosen: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for run in runs:
        key = _dedup_factor_pool_key(run, by_hid)
        if key not in chosen:
            chosen[key] = dict(run)
            order.append(key)
        elif _is_better_dedup_candidate(run, chosen[key]):
            chosen[key] = dict(run)
    return [chosen[k] for k in order]


def _dedupe_summarized_items(
    items: Sequence[dict[str, Any]],
    runs_by_id: Mapping[str, Mapping[str, Any]],
    by_hid: Mapping[str, tuple[str, str, str]],
) -> list[dict[str, Any]]:
    chosen: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for item in items:
        run = runs_by_id[str(item["id"])]
        key = _dedup_factor_pool_key(run, by_hid)
        if key not in chosen:
            chosen[key] = item
            order.append(key)
        elif _is_better_dedup_candidate(run, runs_by_id[str(chosen[key]["id"])]):
            chosen[key] = item
    return [chosen[k] for k in order]


def _bar_eval_pools(runs: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str, str]]]:
    counts: dict[str, int] = {}
    by_hid: dict[str, tuple[str, str, str]] = {}
    seen: set[tuple[Any, ...]] = set()
    for r in runs:
        fid, disp = _resolve_factor_id(r)
        pid, plabel, clean_disp = pr.resolve_bar_evaluation_pool(r, fid, disp)
        hid = str(r["identity_hash"])
        by_hid[hid] = (pid, plabel, clean_disp)
        key = _dedup_factor_pool_key(r, by_hid)
        if key not in seen:
            seen.add(key)
            counts[pid] = counts.get(pid, 0) + 1
    return _sort_pool_entries(counts), by_hid


def _exact_pool(filters: Mapping[str, Any] | None) -> str | None:
    raw = (filters or {}).get("pool")
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _resolve_pool_selection(pools: Sequence[Mapping[str, Any]], requested_pool: str | None) -> tuple[str | None, str | None]:
    if (clean := requested_pool.strip() if isinstance(requested_pool, str) and requested_pool.strip() else None) is not None:
        for p in pools:
            if p["id"] == clean:
                return str(p["id"]), str(p["label"])
        raise DashboardLookupError(f"Unknown pool: {clean!r}", "unknown_pool")
    if not pools:
        return None, None
    if len(pools) == 1:
        return str(pools[0]["id"]), str(pools[0]["label"])
    raise DashboardValidationError("pool parameter is required when database has multiple pools", "pool_required")


def _sort_factor_items(items: Sequence[Mapping[str, Any]], sort_by: str, sort_dir: str) -> list[dict[str, Any]]:
    reverse = sort_dir == "desc"
    if sort_by == "display_name":
        return sorted((dict(x) for x in items), key=lambda x: (str(x.get("display_name") or "").lower(), str(x.get("id") or "")), reverse=reverse)
    def _key(x: Mapping[str, Any]) -> tuple[int, float, str]:
        if sort_by == "calibration_status":
            val: float | int | None = _CAL_SORT_RANK.get(str(x.get("calibration_status") or ""))
        elif sort_by == "inf_adj_p":
            val = da._finite_float(x.get("inference_adjusted_p_value")) if x.get("significance_interpretation_usable") is True else None
        else:
            val = da._finite_float(x.get(sort_by))
        return (1, 0.0, str(x.get("id") or "")) if val is None else (0, -float(val) if reverse else float(val), str(x.get("id") or ""))
    return sorted((dict(x) for x in items), key=_key)


def _validate_space_query_params(filters: Mapping[str, Any] | None) -> tuple[str | None, str, str, int, int]:
    f = filters or {}
    req_pool = f.get("pool") if isinstance(f.get("pool"), str) else None
    sort_by = str(f.get("sort_by") or "rank_ic").strip()
    sort_dir = str(f.get("sort_dir") or "desc").strip().lower()
    limit = 50 if f.get("limit") is None else f.get("limit")
    offset = 0 if f.get("offset") is None else f.get("offset")
    if sort_by not in _VALID_SORT_BY:
        raise DashboardValidationError(f"Unsupported sort_by: {sort_by!r}", "invalid_sort_by")
    if sort_dir not in ("asc", "desc"):
        raise DashboardValidationError(f"Unsupported sort_dir: {sort_dir!r}", "invalid_sort_dir")
    if type(limit) is not int or not (1 <= limit <= 500) or type(offset) is not int or offset < 0:
        raise DashboardValidationError(f"Invalid pagination limit={limit!r}, offset={offset!r}", "invalid_pagination")
    return req_pool, sort_by, sort_dir, limit, offset


def build_pools_payload(db_path: str | Path, *, known_pools: Iterable[str] | None = None) -> dict[str, Any]:
    """List available pools and factor counts without scanning `factor_analysis_results` rows."""
    if (cat := _get_daily_pool_catalog(db_path, known_pools=known_pools)) is not None:
        return da.json_safe({"pools": cat["pools"], "data_source_mode": cat["mode"], "total_factors": cat["total_factors"]})
    with _open_dashboard_db(Path(db_path).expanduser().resolve()) as conn:
        tables = _table_set(conn)
        runs = query_runs_on_connection(conn)
        mode = "bar_evaluation_v2" if "bar_evaluation_split_metrics" in tables and any(r.get("result_schema_version") == "bar_evaluation.v2" for r in runs) else "bar_evaluation_v1"
        pools, _ = _bar_eval_pools(runs)
        return da.json_safe({"pools": pools, "data_source_mode": mode, "total_factors": sum(p["factor_count"] for p in pools)})


def _agg_metrics_sql(ic_col: str, ir_col: str, q_cond: str | None = None) -> str:
    flt = lambda extra="": f"FILTER (WHERE {' AND '.join(p for p in (q_cond, extra) if p)})" if (q_cond or extra) else ""
    fin_ic, fin_ir = f"{ic_col} IS NOT NULL AND isfinite({ic_col})", f"{ir_col} IS NOT NULL AND isfinite({ir_col})"
    return (
        f"COUNT(*) {flt()}, COUNT(*) {flt(fin_ic)}, AVG({ic_col}) {flt(fin_ic)}, STDDEV_SAMP({ic_col}) {flt(fin_ic)}, "
        f"COUNT({ir_col}) {flt(fin_ir)}, AVG({ir_col}) {flt(fin_ir)}, "
        f"AVG(CASE WHEN {ic_col} > 0 THEN 1.0 ELSE 0.0 END) {flt(fin_ic)}"
    )


_DAILY_ITEM_DEFAULTS = {
    "slot_id": None, "calendar_id": "daily", "frequency": "1d", "return_unit": "decimal",
    "analysis_mode": "cross_sectional", "split_used": "full", "multiple_testing_method": None,
    "interval_method": None, "interval_lower": None, "interval_upper": None, "p_value": None,
    "adjusted_p_value": None, "inference_adjusted_p_value": None, "significant": None,
    "calibration_status": "uncalibrated", "descriptive_stats_usable": True, "significance_interpretation_usable": False,
    "oos_retention": None, "split_purged_count": 0, "sparkline_scope": "full_sample",
    "quick_quantile_scope": "split:full", "quick_quantile_spread": None, "quick_spread_method": "unavailable", "data_source": "daily_legacy",
}


def _query_daily_pool_aggregates(resolved: Path, cat: Mapping[str, Any], pool_id: str, *, use_cache: bool = True) -> list[dict[str, Any]]:
    cat_key = cat.get("stat_key")
    cur_key = _stat_cache_key(resolved) if use_cache else None
    cache_key = (cat_key + (pool_id,)) if (use_cache and cat_key is not None and cur_key == cat_key) else None
    if cache_key is not None and (cached := _lru_get(_DAILY_AGG_CACHE, cache_key)) is not None:
        return [dict(row) for row in cached]
    if not (fnames := cat["pool_to_factors"].get(pool_id, [])):
        return []
    cols, source_table = cat["cols"], cat["source_table"]
    with _open_dashboard_db(resolved) as conn:
        if source_table == "factor_analysis_results":
            p_ex = "CAST(period AS BIGINT)" if "period" in cols else "1::BIGINT"
            q_ex = "CAST(quantile AS BIGINT)" if "quantile" in cols else "NULL::BIGINT"
            ir_ex = "CAST(ir AS DOUBLE)" if "ir" in cols else "NULL::DOUBLE"
            sql, params = (f"SELECT factor_name, {p_ex} AS horizon, COUNT(*) FILTER (WHERE {q_ex} IS NULL) > 0, {_agg_metrics_sql('ic', ir_ex, f'{q_ex} IS NULL')}, {_agg_metrics_sql('ic', ir_ex)} FROM factor_analysis_results WHERE factor_name IN (SELECT unnest(?)) GROUP BY factor_name, horizon ORDER BY factor_name, horizon NULLS LAST", [fnames])
        elif source_table == "factor_analysis_results_ic_only":
            sql, params = (f"SELECT 'daily_factor', 1::BIGINT, TRUE, {_agg_metrics_sql('ic', 'NULL::DOUBLE')}, {_agg_metrics_sql('ic', 'NULL::DOUBLE')} FROM factor_analysis_results", [])
        else:
            sql, params = (f"SELECT factor_name, CAST(period_days AS BIGINT) AS horizon, TRUE, {_agg_metrics_sql('monthly_ic', 'monthly_ir')}, {_agg_metrics_sql('monthly_ic', 'monthly_ir')} FROM factor_monthly_results WHERE factor_name IN (SELECT unnest(?)) GROUP BY factor_name, horizon ORDER BY factor_name, horizon NULLS LAST", [fnames])
        agg_rows = conn.execute(sql, params).fetchall()
    by_fname: dict[str, list[dict[str, Any]]] = {}
    for r in agg_rows:
        if r[1] is None:
            continue
        has_nq, s = bool(r[2]), (r[3:10] if r[2] else r[10:17])
        tot, val, mean_ic, std_ic, ir_cnt, ir_mean, pos_ratio = int(s[0]), int(s[1]), da._finite_float(s[2]), da._finite_float(s[3]), int(s[4]), da._finite_float(s[5]), da._finite_float(s[6])
        icir = ir_mean if ir_cnt > 0 else (mean_ic / std_ic if (mean_ic is not None and std_ic and std_ic > 0) else None)
        by_fname.setdefault(str(r[0]), []).append({"horizon": int(r[1]), "has_null_q": has_nq, "mean_ic": mean_ic, "icir": icir,
                                                  "positive_ic_ratio": pos_ratio, "coverage_pct": (float(val) / float(tot) * 100.0) if tot > 0 else None})
    plabel, items = pr.pool_label(pool_id), []
    for fname in fnames:
        h_rows = by_fname.get(fname)
        sel = h_rows[0] if h_rows else {"horizon": None, "has_null_q": True, "mean_ic": None, "icir": None, "positive_ic_ratio": None, "coverage_pct": None}
        pos_r, (_, _, disp) = sel["positive_ic_ratio"], cat["factor_to_pool"][fname]
        items.append({
            **_DAILY_ITEM_DEFAULTS, "pca": dict(_DEFERRED_PCA_POINT), "sparkline": [], "quick_quantiles": [],
            "id": f"daily:{fname}", "factor_id": fname, "display_name": disp, "pool": pool_id, "pool_label": plabel,
            "horizon_bars": sel["horizon"], "rank_ic": sel["mean_ic"], "icir": sel["icir"], "coverage_pct": sel["coverage_pct"],
            "quick_hit_rate": pos_r, "quick_hit_rate_basis": "positive_ic_ratio_fallback" if pos_r is not None else "unavailable",
            "_has_null_q": sel["has_null_q"], "_positive_ic_ratio": pos_r, "_horizon_ics": [h["mean_ic"] for h in (h_rows or ())],
        })
    if cache_key is not None and _stat_cache_key(resolved) == cat_key:
        _lru_put(_DAILY_AGG_CACHE, cache_key, [dict(x) for x in items], _DAILY_AGG_CACHE_MAXSIZE)
    return items


def _query_daily_quantile_rows(conn: Any, cols: set[str], fnames: Sequence[str], horizons: Sequence[int]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, bool]]:
    p_ex = "CAST(r.period AS BIGINT)" if "period" in cols else "1::BIGINT"
    fin_r = "r.return IS NOT NULL AND isfinite(r.return)"
    q_map, q_has_ret = {}, {}
    for fn, qnum, cnt, mean_r, med_r, pos_r, any_ret in conn.execute(
        f"SELECT r.factor_name, CAST(r.quantile AS BIGINT) AS q, COUNT(r.return) FILTER (WHERE {fin_r}), "
        f"AVG(r.return) FILTER (WHERE {fin_r}), MEDIAN(r.return) FILTER (WHERE {fin_r}), "
        f"AVG(CASE WHEN r.return > 0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE {fin_r}), "
        f"COUNT(*) FILTER (WHERE r.return IS NOT NULL AND NOT isnan(CAST(r.return AS DOUBLE))) > 0 "
        f"FROM factor_analysis_results r JOIN (SELECT unnest(?) AS fn, unnest(?) AS h) p ON r.factor_name = p.fn AND {p_ex} = p.h "
        "WHERE r.quantile IS NOT NULL GROUP BY r.factor_name, q ORDER BY r.factor_name, q", [list(fnames), list(horizons)],
    ).fetchall():
        key = str(fn)
        q_has_ret[key] = q_has_ret.get(key, False) or bool(any_ret)
        q_map.setdefault(key, []).append({"quantile": int(qnum), "sample_count": int(cnt), "mean_return_pct": da._finite_float(mean_r),
                                           "median_return_pct": da._finite_float(med_r), "positive_ratio": da._finite_float(pos_r), "quantile_status": "ok"})
    return q_map, q_has_ret


def _attach_daily_quantile_spread_for_sort(resolved: Path, cat: Mapping[str, Any], items: Sequence[dict[str, Any]]) -> None:
    targets = [x for x in items if x["horizon_bars"] is not None]
    if not targets or cat["source_table"] != "factor_analysis_results" or not ({"quantile", "return"} <= cat["cols"]):
        return
    p_ex = "CAST(r.period AS BIGINT)" if "period" in cat["cols"] else "1::BIGINT"
    with _open_dashboard_db(resolved) as conn:
        rows = conn.execute(
            f"WITH qm AS (SELECT r.factor_name, CAST(r.quantile AS BIGINT) AS q, "
            f"AVG(r.return) FILTER (WHERE r.return IS NOT NULL AND isfinite(r.return)) AS mr, "
            f"COUNT(*) FILTER (WHERE r.return IS NOT NULL AND NOT isnan(CAST(r.return AS DOUBLE))) > 0 AS any_ret "
            f"FROM factor_analysis_results r JOIN (SELECT unnest(?) AS fn, unnest(?) AS h) p ON r.factor_name = p.fn AND {p_ex} = p.h "
            f"WHERE r.quantile IS NOT NULL GROUP BY r.factor_name, q) "
            f"SELECT factor_name, CASE WHEN COUNT(*) >= 2 AND BOOL_OR(any_ret) AND FIRST(mr ORDER BY q ASC) IS NOT NULL "
            f"AND FIRST(mr ORDER BY q DESC) IS NOT NULL THEN FIRST(mr ORDER BY q DESC) - FIRST(mr ORDER BY q ASC) ELSE NULL END "
            f"FROM qm GROUP BY factor_name",
            [[x["factor_id"] for x in targets], [int(x["horizon_bars"]) for x in targets]],
        ).fetchall()
    spreads = {str(fn): da._finite_float(sp) for fn, sp in rows}
    for item in targets:
        if (sp := spreads.get(item["factor_id"])) is not None:
            item["quick_quantile_spread"] = sp


def _enrich_daily_page_details(resolved: Path, cat: Mapping[str, Any], page_items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not page_items:
        return []
    source_table, cols = cat["source_table"], cat["cols"]
    valid = [x for x in page_items if x["horizon_bars"] is not None]
    fnames, horizons, null_flags = [str(x["factor_id"]) for x in valid], [int(x["horizon_bars"]) for x in valid], [bool(x["_has_null_q"]) for x in valid]
    spark_map, q_map, q_has_ret = {}, {}, {}
    if valid:
        before_key = _stat_cache_key(resolved)
        cat_key = cat.get("stat_key")
        can_cache = before_key is not None and (cat_key is None or before_key == cat_key)
        cache_key = (before_key[0], before_key[1], before_key[2], source_table, tuple(sorted(cols)), tuple(zip(fnames, horizons, null_flags))) if can_cache else None
        if cache_key is not None and (cached := _lru_get(_DAILY_PAGE_CACHE, cache_key)) is not None:
            spark_map, q_map, q_has_ret = copy.deepcopy(cached)
        else:
            p_ex = "CAST(r.period AS BIGINT)" if "period" in cols else "1::BIGINT"
            with _open_dashboard_db(resolved) as conn:
                if source_table == "factor_analysis_results" and "date" in cols:
                    q_ex = "CAST(r.quantile AS BIGINT)" if "quantile" in cols else "NULL::BIGINT"
                    for fn, _dt, mic in conn.execute(
                        f"SELECT r.factor_name, CAST(r.date AS VARCHAR) AS dt, AVG(r.ic) FILTER (WHERE r.ic IS NOT NULL AND isfinite(r.ic)) "
                        f"FROM factor_analysis_results r JOIN (SELECT unnest(?) AS fn, unnest(?) AS h, unnest(?) AS nq) p ON r.factor_name = p.fn AND {p_ex} = p.h "
                        f"WHERE r.date IS NOT NULL AND (NOT p.nq OR {q_ex} IS NULL) GROUP BY r.factor_name, dt ORDER BY r.factor_name, dt", [fnames, horizons, null_flags],
                    ).fetchall():
                        spark_map.setdefault(str(fn), []).append(da._finite_float(mic))
                elif source_table == "factor_monthly_results":
                    for fn, _dt, mic in conn.execute(
                        "SELECT r.factor_name, r.year_month || '-01' AS dt, AVG(r.monthly_ic) FILTER (WHERE r.monthly_ic IS NOT NULL AND isfinite(r.monthly_ic)) "
                        "FROM factor_monthly_results r JOIN (SELECT unnest(?) AS fn, unnest(?) AS h) p ON r.factor_name = p.fn AND CAST(r.period_days AS BIGINT) = p.h "
                        "WHERE r.year_month IS NOT NULL GROUP BY r.factor_name, dt ORDER BY r.factor_name, dt", [fnames, horizons],
                    ).fetchall():
                        spark_map.setdefault(str(fn), []).append(da._finite_float(mic))
                if source_table == "factor_analysis_results" and {"quantile", "return"} <= cols:
                    q_map, q_has_ret = _query_daily_quantile_rows(conn, cols, fnames, horizons)
            if cache_key is not None and _stat_cache_key(resolved) == before_key:
                _lru_put(
                    _DAILY_PAGE_CACHE, cache_key, copy.deepcopy((spark_map, q_map, q_has_ret)),
                    _PAGE_DETAILS_CACHE_MAXSIZE, match_prefix=resolved, stat_sig=(before_key[1], before_key[2]),
                )
    out = []
    for raw_item in page_items:
        item, fn = {k: v for k, v in raw_item.items() if not k.startswith("_")}, str(raw_item["factor_id"])
        raw_spark = spark_map.get(fn) or list(raw_item.get("_horizon_ics") or ())
        item["sparkline"] = [raw_spark[int(i)] for i in np.linspace(0, len(raw_spark) - 1, num=24, dtype=int)] if len(raw_spark) > 24 else list(raw_spark)
        qd = da.compute_quantile_diagnostics(q_map.get(fn, []) if q_has_ret.get(fn) else [], positive_ic_ratio=raw_item.get("_positive_ic_ratio"), return_unit="decimal")
        item.update({"quick_quantiles": [{"quantile": r["quantile"], "mean_return_pct": r["mean_return_pct"], "positive_ratio": r["positive_ratio"]} for r in qd["rows"]],
                     "quick_quantile_spread": qd["spread_top_minus_bottom"], "quick_spread_method": qd["spread_method"], "quick_hit_rate": qd["hit_rate"], "quick_hit_rate_basis": qd["hit_rate_basis"]})
        out.append(item)
    return out


def _select_bar_eval_pool_runs(
    all_runs: Sequence[Mapping[str, Any]],
    req_pool: str | None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str, str]], str | None, str | None, int]:
    pools, by_hid = _bar_eval_pools(all_runs)
    pool_id, plabel = _resolve_pool_selection(pools, req_pool)
    pool_runs = [dict(r) for r in all_runs if by_hid[str(r["identity_hash"])][0] == pool_id] if pool_id is not None else []
    return pool_runs, by_hid, pool_id, plabel, len(pools)


def _load_bar_eval_pool_snapshot(
    db_path: str | Path,
    req_pool: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, tuple[str, str, str]], str | None, str | None]:
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    resolved = Path(db_path).expanduser().resolve()
    if (cached := _get_cached_snapshot(resolved)) is not None:
        pool_runs, by_hid, pool_id, plabel, _ = _select_bar_eval_pool_runs(cached["runs"], req_pool)
        return cached, pool_runs, by_hid, pool_id, plabel
    with _open_dashboard_db(resolved) as conn:
        tables = _table_set(conn)
        all_runs = query_runs_on_connection(conn) if set(BAR_EVALUATION_BASE_TABLES) <= tables else []
        pool_runs, by_hid, pool_id, plabel, pool_count = _select_bar_eval_pool_runs(all_runs, req_pool)
        if pool_count > 1:
            pool_hashes = [str(r["identity_hash"]) for r in pool_runs]
            grouped = fetch_grouped_evaluation_tables(conn, pool_hashes, table_names=tables, include_portfolio_metrics=False)
            return _build_bar_eval_snapshot(resolved, tables, pool_runs, grouped, all_runs=all_runs), pool_runs, by_hid, pool_id, plabel
    snap = _load_snapshot(db_path)
    pool_runs, by_hid, pool_id, plabel, _ = _select_bar_eval_pool_runs(snap["runs"], req_pool)
    return snap, pool_runs, by_hid, pool_id, plabel


def _compute_bar_eval_space_views(
    snap: Mapping[str, Any],
    pool_runs: Sequence[Mapping[str, Any]],
    filters: Mapping[str, Any] | None,
    ic_min: float | None,
    ic_max: float | None,
    *,
    by_hid: Mapping[str, tuple[str, str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, Any]]:
    slot_f, freq_f, mode_f = _clean_filter(filters, "slot_id"), _clean_filter(filters, "frequency"), _clean_filter(filters, "analysis_mode")
    cal_f, split_f, cal_stat_f, search_f = _clean_filter(filters, "calendar_id"), _clean_filter(filters, "split"), _clean_filter(filters, "calibration_status"), _clean_filter(filters, "search")
    holm_f, anomaly_f = _bool_filter(filters, "holm_only"), _bool_filter(filters, "anomaly_only")

    base_runs = [
        run for run in pool_runs
        if (not slot_f or run.get("slot_id") == slot_f) and (not cal_f or run.get("calendar_id") == cal_f)
    ]
    runs_by_id = {str(r["identity_hash"]): r for r in base_runs}
    unfiltered_holm: list[dict[str, Any]] = []
    for run in base_runs:
        if (item := _summarize_run(run, snap, requested_split=split_f, requested_frequency=freq_f)) is None:
            continue
        if anomaly_f and not _is_anomaly(item):
            continue
        if not _matches_search(item, search_f):
            continue
        unfiltered_holm.append(item)
    if by_hid is not None:
        unfiltered_holm = _dedupe_summarized_items(unfiltered_holm, runs_by_id, by_hid)
    summarized = [item for item in unfiltered_holm if not holm_f or _matches_holm(item)]

    ranged = [item for item in summarized if _matches_rank_ic_range(item, ic_min, ic_max)]
    mode_facet_items = [item for item in ranged if not cal_stat_f or item["calibration_status"] == cal_stat_f]
    # Picking a calibration_status in the sidebar clears holm_only, so this facet's counts ignore it (G2-B2).
    cal_facet_items = [
        item for item in unfiltered_holm
        if _matches_rank_ic_range(item, ic_min, ic_max) and (not mode_f or item["analysis_mode"] == mode_f)
    ]
    ic_hist_items = [
        item for item in summarized
        if (not mode_f or item["analysis_mode"] == mode_f) and (not cal_stat_f or item["calibration_status"] == cal_stat_f)
    ]
    factors = [item for item in ic_hist_items if _matches_rank_ic_range(item, ic_min, ic_max)]

    freq_options = sorted({
        str(f) for r in pool_runs
        for f in (r.get("frequencies") or ([r["frequency"]] if r.get("frequency") else []))
        if f is not None and str(f)
    })
    freq_counts: dict[str, int] = {}
    cached_freq_counts: list[tuple[str, int]] = []
    for f_opt in freq_options:
        if (equiv := next((cnt for prev, cnt in cached_freq_counts if frequency_matches([prev], f_opt)), None)) is not None:
            cnt = equiv
        else:
            cnt = 0
            seen_fp_freq: list[dict[str, Any]] = []
            for run in base_runs:
                if mode_f and run.get("analysis_mode") != mode_f:
                    continue
                if (item := _summarize_run(run, snap, requested_split=split_f, requested_frequency=f_opt)) is None:
                    continue
                if cal_stat_f and item["calibration_status"] != cal_stat_f:
                    continue
                if holm_f and not _matches_holm(item):
                    continue
                if anomaly_f and not _is_anomaly(item):
                    continue
                if not _matches_rank_ic_range(item, ic_min, ic_max):
                    continue
                if not _matches_search(item, search_f):
                    continue
                if by_hid is not None:
                    seen_fp_freq.append(item)
                else:
                    cnt += 1
            if by_hid is not None:
                cnt = len(_dedupe_summarized_items(seen_fp_freq, runs_by_id, by_hid))
            cached_freq_counts.append((f_opt, cnt))
        if cnt > 0:
            freq_counts[f_opt] = cnt

    facets = {
        "analysis_mode": _count_facet_values(mode_facet_items, "analysis_mode"),
        "calibration_status": _count_facet_values(cal_facet_items, "calibration_status"),
        "frequency": freq_counts,
    }
    return factors, facets, _build_ic_histogram(ic_hist_items)


def build_factor_space_payload(db_path: str | Path, filters: Mapping[str, Any] | None = None, *, known_pools: Iterable[str] | None = None) -> dict[str, Any]:
    """Build Factor Space main view payload with pool scoping, KPI funnel, facets, IC histogram, and server-side pagination."""
    req_pool, sort_by, sort_dir, limit, offset = _validate_space_query_params(filters)
    ic_min, ic_max = _parse_rank_ic_bounds(filters)
    cat = _get_daily_pool_catalog(db_path, known_pools=known_pools)
    if cat is not None:
        resolved = Path(db_path).expanduser().resolve()
        if known_pools is None and cat.get("stat_key") is not None and _stat_cache_key(resolved) != cat.get("stat_key"):
            cat = _get_daily_pool_catalog(db_path, known_pools=known_pools) or cat
        pool_id, plabel = _resolve_pool_selection(cat["pools"], req_pool)
        m = cat["mode"] == "daily_legacy"
        context_options = {"slot_ids": [], "frequencies": ["1d"] if m else [], "analysis_modes": ["cross_sectional"] if m else [],
                           "calendar_ids": ["daily"] if m else [], "splits": ["full"] if m else [],
                           "calibration_statuses": ["uncalibrated"] if m else [], "data_source_mode": cat["mode"]}
        if pool_id is None:
            empty_facets = {"analysis_mode": {}, "calibration_status": {}, "frequency": {}}
            return da.json_safe({"pool": None, "pool_label": None, "context_options": context_options, "funnel": da.compute_funnel_kpis([]),
                                 "factors": [], "total_count": 0, "limit": limit, "offset": offset, "sort_by": sort_by, "sort_dir": sort_dir,
                                 "pca_meta": dict(_DEFERRED_PCA_META), "facets": empty_facets, "ic_histogram": _build_ic_histogram([])})
        exact_match = _daily_meta_matches(filters)
        mode_match = _daily_meta_matches(filters, ignore="analysis_mode")
        cal_match = _daily_meta_matches(filters, ignore="calibration_status")
        freq_match = _daily_meta_matches(filters, ignore="frequency")
        if exact_match or mode_match or cal_match or freq_match:
            common_items = _query_daily_pool_aggregates(resolved, cat, pool_id, use_cache=known_pools is None)
            if (search_f := _clean_filter(filters, "search")):
                common_items = [x for x in common_items if _matches_search(x, search_f)]
            if _bool_filter(filters, "anomaly_only"):
                common_items = [x for x in common_items if _is_anomaly(x)]
        else:
            common_items = []
        ic_hist_items = common_items if exact_match else []
        ranged_common = [x for x in common_items if _matches_rank_ic_range(x, ic_min, ic_max)]
        items = ranged_common if exact_match else []
        facets = {
            "analysis_mode": {"cross_sectional": len(ranged_common)} if (ranged_common and mode_match) else {},
            "calibration_status": {"uncalibrated": len(ranged_common)} if (ranged_common and cal_match) else {},
            "frequency": {"1d": len(ranged_common)} if (ranged_common and freq_match) else {},
        }
        ic_histogram = _build_ic_histogram(ic_hist_items)
        funnel = da.compute_funnel_kpis(items)
        if sort_by == "quick_quantile_spread":
            _attach_daily_quantile_spread_for_sort(resolved, cat, items)
        page_items = _enrich_daily_page_details(resolved, cat, _sort_factor_items(items, sort_by, sort_dir)[offset : offset + limit])
    else:
        snap, pool_runs, by_hid, pool_id, plabel = _load_bar_eval_pool_snapshot(db_path, req_pool)
        context_options = {
            "slot_ids": sorted({r["slot_id"] for r in pool_runs if r.get("slot_id")}),
            "frequencies": sorted({f for r in pool_runs for f in (r.get("frequencies") or []) if f}),
            "analysis_modes": sorted({r["analysis_mode"] for r in pool_runs if r.get("analysis_mode")}),
            "calendar_ids": sorted({r["calendar_id"] for r in pool_runs if r.get("calendar_id")}),
            "splits": sorted({row["split"] for r in pool_runs for row in snap["splits"].get(r["identity_hash"], [])} or (["full"] if pool_runs else [])),
            "calibration_statuses": sorted({row["calibration_status"] for r in pool_runs for row in snap["splits"].get(r["identity_hash"], [])} or (["uncalibrated"] if pool_runs else [])),
            "data_source_mode": snap["mode"],
        }
        factors, facets, ic_histogram = _compute_bar_eval_space_views(snap, pool_runs, filters, ic_min, ic_max, by_hid=by_hid)
        for item in factors:
            item["pool"], item["pool_label"], item["display_name"] = by_hid[str(item["id"])]
            item["pca"] = dict(_DEFERRED_PCA_POINT)
        funnel = da.compute_funnel_kpis(factors)
        page_items = _sort_factor_items(factors, sort_by, sort_dir)[offset : offset + limit]
    return da.json_safe({"pool": pool_id, "pool_label": plabel, "context_options": context_options, "funnel": funnel, "factors": page_items,
                         "total_count": funnel["total"], "limit": limit, "offset": offset, "sort_by": sort_by, "sort_dir": sort_dir,
                         "pca_meta": dict(_DEFERRED_PCA_META), "facets": facets, "ic_histogram": ic_histogram})


def _resolve_daily_factor_names(cat: Mapping[str, Any], refs: Sequence[str], *, pool: str | None = None) -> tuple[list[str], dict[str, tuple[str, str, str]]]:
    f_to_p: Mapping[str, tuple[str, str, str]] = cat["factor_to_pool"]
    req_pool = pool.strip() if isinstance(pool, str) and pool.strip() else None
    resolved_names: list[str] = []
    meta_by_name: dict[str, tuple[str, str, str]] = {}
    for ref in refs:
        cand = ref[len("daily:") :] if ref.startswith("daily:") else ref
        fname = cand if cand in f_to_p else (ref if ref in f_to_p else None)
        if fname is None:
            raise DashboardLookupError(f"Unknown factor reference: {ref!r}", "unknown_factor")
        f_pool, f_label, f_disp = f_to_p[fname]
        if req_pool is not None and f_pool != req_pool:
            raise DashboardValidationError(f"Factor {ref!r} belongs to pool {f_pool!r}, not {req_pool!r}", "pool_mismatch")
        resolved_names.append(fname)
        meta_by_name[fname] = (f_pool, f_label, f_disp)
    if len({v[0] for v in meta_by_name.values()}) > 1:
        raise DashboardValidationError("Cannot compare factors across different pools", "pool_mismatch")
    return resolved_names, meta_by_name


def _corr_rank_key(item: Mapping[str, Any]) -> tuple[int, float, str, str]:
    ic = da._finite_float(item.get("rank_ic"))
    fid = str(item.get("factor_id") or "")
    rid = str(item.get("id") or "")
    return (1, 0.0, fid, rid) if ic is None else (0, -abs(ic), fid, rid)


def _corr_cache_key(
    stat_key: tuple[Path, int, int],
    sidecar_key: tuple[tuple[int, int] | None, tuple[int, int] | None],
    filters: Mapping[str, Any] | None,
    ids: Sequence[str] | None,
    max_factors: int,
    known_pools: tuple[str, ...] | None,
) -> tuple[Any, ...]:
    req_pool = _exact_pool(filters)
    ic_min, ic_max = _parse_rank_ic_bounds(filters)
    norm_filters = tuple((k, _clean_filter(filters, k)) for k in _CORR_FILTER_KEYS) + (
        ("holm_only", _bool_filter(filters, "holm_only")),
        ("anomaly_only", _bool_filter(filters, "anomaly_only")),
        ("rank_ic_min", ic_min),
        ("rank_ic_max", ic_max),
    )
    ids_key = tuple(sorted(dict.fromkeys(str(x) for x in ids))) if ids is not None else None
    pools_key = tuple(sorted(str(p) for p in known_pools)) if known_pools is not None else None
    return (stat_key[0], stat_key[1], stat_key[2], req_pool, norm_filters, ids_key, max_factors, pools_key, sidecar_key)


def _build_correlation_uncached(
    resolved: Path, filters: Mapping[str, Any] | None = None, *, ids: Sequence[str] | None = None, max_factors: int = 20,
    known_pools: Iterable[str] | None = None,
) -> dict[str, Any]:
    cat, req_pool = _get_daily_pool_catalog(resolved, known_pools=known_pools), _exact_pool(filters)
    if cat is not None:
        pool_id, plabel = _resolve_pool_selection(cat["pools"], req_pool)
        if cat["mode"] == "empty" or pool_id is None or not _daily_meta_matches(filters):
            factors, total_candidates = [], 0
            snap = {"db_path": resolved, "mode": cat["mode"], "runs": [], "splits": {}, "ic": {}, "quantiles": {}, "cross_sections": {}, "tables": cat["tables"]}
        else:
            agg_items = _query_daily_pool_aggregates(resolved, cat, pool_id, use_cache=known_pools is None)
            ic_min, ic_max = _parse_rank_ic_bounds(filters)
            if ids is not None:
                wanted = set(ids)
                agg_items = [x for x in agg_items if x["id"] in wanted or x["factor_id"] in wanted]
            if (search_f := _clean_filter(filters, "search")):
                agg_items = [x for x in agg_items if _matches_search(x, search_f)]
            if _bool_filter(filters, "anomaly_only"):
                agg_items = [x for x in agg_items if _is_anomaly(x)]
            agg_items = [x for x in agg_items if _matches_rank_ic_range(x, ic_min, ic_max)]
            filtered_ic_by_fid = {str(x["factor_id"]): x["rank_ic"] for x in agg_items} if (ic_min is not None or ic_max is not None) else None
            total_candidates = len(agg_items)
            selected_names = [str(x["factor_id"]) for x in sorted(agg_items, key=_corr_rank_key)[:max_factors]]
            if selected_names:
                with _open_dashboard_db(resolved) as conn:
                    snap = {**_load_daily_legacy_for_factors(conn, cat["tables"], selected_names), "db_path": resolved}
            else:
                snap = {"db_path": resolved, "mode": cat["mode"], "runs": [], "splits": {}, "ic": {}, "quantiles": {}, "cross_sections": {}, "tables": cat["tables"]}
            factors = _filter_runs(snap, {k: v for k, v in (filters or {}).items() if k not in ("pool", "search", "rank_ic_min", "rank_ic_max", "anomaly_only")})
            for item in factors:
                item["pool"], item["pool_label"], item["display_name"] = cat["factor_to_pool"][item["factor_id"]]
                if filtered_ic_by_fid is not None and str(item["factor_id"]) in filtered_ic_by_fid:
                    item["rank_ic"] = filtered_ic_by_fid[str(item["factor_id"])]
    else:
        snap, pool_runs, by_hid, pool_id, plabel = _load_bar_eval_pool_snapshot(resolved, req_pool)
        runs_by_id = {str(r["identity_hash"]): r for r in pool_runs}
        factors = _filter_runs({**snap, "runs": pool_runs}, filters)
        factors = _dedupe_summarized_items(factors, runs_by_id, by_hid)
        for item in factors:
            item["pool"], item["pool_label"], item["display_name"] = by_hid[str(item["id"])]
        if ids is not None:
            wanted = set(ids)
            factors = [f for f in factors if f["id"] in wanted or f.get("factor_id") in wanted]
        total_candidates = len(factors)
        factors = sorted(factors, key=_corr_rank_key)[:max_factors]

    truncated = total_candidates > max_factors
    if ids is not None:
        selection_basis = "explicit_ids_top_abs_rank_ic" if truncated else "explicit_ids"
        truncation_note = f"Top {max_factors} of {total_candidates} selected factors by |Rank IC| (max_factors={max_factors})." if truncated else None
    else:
        selection_basis = "top_abs_rank_ic" if truncated else "all_filtered"
        truncation_note = f"Top {max_factors} of {total_candidates} candidate factors by |Rank IC| (max_factors={max_factors})." if truncated else None

    core = _compute_correlation_core(snap, factors)
    payload, clust = _reorder_correlation(core)
    leaves = clust["leaves"]
    reordered_corr = core["corr_matrix"][np.ix_(leaves, leaves)] if leaves else core["corr_matrix"]
    reordered_overlaps = core["overlaps"][np.ix_(leaves, leaves)] if leaves else core["overlaps"]
    reordered_cids = payload["cluster_ids"]
    pts, pca_meta = da.compute_pca_2d(
        reordered_corr, payload["factor_ids"], basis_mode=core["mode"],
        cluster_ids=reordered_cids, overlaps=reordered_overlaps, labels=payload["labels"],
    )
    if core.get("excluded_factors"):
        existing_ex = {str(item["id"]) for item in core["excluded_factors"]}
        pca_meta["excluded_factors"] = list(core["excluded_factors"]) + [
            item for item in pca_meta.get("excluded_factors", []) if str(item["id"]) not in existing_ex
        ]
    payload["excluded_factors"] = list(pca_meta.get("excluded_factors", []))
    pca_meta["selection_basis"] = selection_basis
    meta_by_fid = {str(f["id"]): f for f in factors}
    factor_meta = {
        fid: {
            "display_name": (m := meta_by_fid.get(fid, {})).get("display_name", lbl),
            "calibration_status": m.get("calibration_status"),
            "rank_ic": m.get("rank_ic"),
            "icir": m.get("icir"),
            "coverage_pct": m.get("coverage_pct"),
            "analysis_mode": m.get("analysis_mode"),
            "factor_id": m.get("factor_id"),
        }
        for fid, lbl in zip(payload["factor_ids"], payload["labels"])
    }
    pca_points = {fid: pt for fid, pt in zip(payload["factor_ids"], pts)}
    for ex in payload["excluded_factors"]:
        pca_points.setdefault(str(ex["id"]), {"x": None, "y": None, "cluster_id": None})
    payload.update({
        "pool": pool_id,
        "pool_label": plabel,
        "pca_points": pca_points,
        "factor_meta": factor_meta,
        "pca_meta": pca_meta,
        "selection_basis": selection_basis,
        "truncated": truncated,
        "total_candidates": total_candidates,
        "max_factors": max_factors,
        "truncation_note": truncation_note,
    })
    return da.json_safe(payload)


def build_correlation_payload(
    db_path: str | Path, filters: Mapping[str, Any] | None = None, *, ids: Sequence[str] | None = None, max_factors: int = 20,
    known_pools: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build pool-scoped correlation, clustering, and 2D PCA payload with LRU cache and single-flight."""
    if type(max_factors) is not int or not (1 <= max_factors <= 100):
        raise ValueError(f"max_factors must be an integer in [1, 100], got {max_factors!r}")
    _parse_rank_ic_bounds(filters)
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    frozen_pools = tuple(known_pools) if known_pools is not None else None
    frozen_ids = tuple(ids) if ids is not None else None
    resolved = Path(db_path).expanduser().resolve()
    before_stat = _stat_cache_key(resolved)
    if before_stat is None:
        return _build_correlation_uncached(resolved, filters, ids=frozen_ids, max_factors=max_factors, known_pools=frozen_pools)

    before_sidecar = _sidecar_version_key(resolved)
    cache_key = _corr_cache_key(before_stat, before_sidecar, filters, frozen_ids, max_factors, frozen_pools)
    with _CORR_CACHE_LOCK:
        if (cached := _CORR_CACHE.get(cache_key)) is not None:
            _CORR_CACHE.move_to_end(cache_key)
            return copy.deepcopy(cached)
        if (existing := _CORR_INFLIGHT.get(cache_key)) is not None:
            slot, is_leader = existing, False
        else:
            slot, is_leader = _InFlightSlot(), True
            _CORR_INFLIGHT[cache_key] = slot

    if not is_leader:
        slot.event.wait()
        if slot.error is not None:
            raise slot.error
        assert slot.result is not None
        return copy.deepcopy(slot.result)

    try:
        result = _build_correlation_uncached(resolved, filters, ids=frozen_ids, max_factors=max_factors, known_pools=frozen_pools)
        after_stat, after_sidecar = _stat_cache_key(resolved), _sidecar_version_key(resolved)
        with _CORR_CACHE_LOCK:
            if _CORR_INFLIGHT.get(cache_key) is slot:
                del _CORR_INFLIGHT[cache_key]
            if after_stat == before_stat and after_sidecar == before_sidecar:
                for stale in [k for k in _CORR_CACHE if k[0] == resolved and (k[1], k[2], k[8]) != (before_stat[1], before_stat[2], before_sidecar)]:
                    del _CORR_CACHE[stale]
                _CORR_CACHE[cache_key] = result
                _CORR_CACHE.move_to_end(cache_key)
                while len(_CORR_CACHE) > _CORR_CACHE_MAXSIZE:
                    _CORR_CACHE.popitem(last=False)
            slot.result = result
            slot.event.set()
        return copy.deepcopy(result)
    except BaseException as exc:
        with _CORR_CACHE_LOCK:
            if _CORR_INFLIGHT.get(cache_key) is slot:
                del _CORR_INFLIGHT[cache_key]
            slot.error = exc
            slot.event.set()
        raise


def _resolve_bar_eval_runs(
    all_runs: Sequence[Mapping[str, Any]],
    by_hid: Mapping[str, tuple[str, str, str]],
    refs: Sequence[str],
    *,
    pool: str | None = None,
) -> list[dict[str, Any]]:
    by_hash = {str(r["identity_hash"]): dict(r) for r in all_runs}
    all_by_fid: dict[str, dict[str, Any]] = {}
    scoped_by_fid: dict[str, dict[str, Any]] = {}
    for r in all_runs:
        if (fid := _resolve_factor_id(r)[0]) is not None:
            if fid not in all_by_fid or _is_better_dedup_candidate(r, all_by_fid[fid]):
                all_by_fid[fid] = dict(r)
            if pool is not None and by_hid[str(r["identity_hash"])][0] == pool:
                if fid not in scoped_by_fid or _is_better_dedup_candidate(r, scoped_by_fid[fid]):
                    scoped_by_fid[fid] = dict(r)
    out: list[dict[str, Any]] = []
    for ref in refs:
        if (run := by_hash.get(ref)) is not None:
            if pool is not None and (fp := by_hid[str(run["identity_hash"])][0]) != pool:
                raise DashboardValidationError(f"Factor {run['identity_hash']!r} belongs to pool {fp!r}, not {pool!r}", "pool_mismatch")
            out.append(run)
            continue
        if pool is not None:
            if (run := scoped_by_fid.get(ref)) is not None:
                out.append(run)
                continue
            if (other := all_by_fid.get(ref)) is not None:
                fp = by_hid[str(other["identity_hash"])][0]
                raise DashboardValidationError(f"Factor {ref!r} belongs to pool {fp!r}, not {pool!r}", "pool_mismatch")
            raise DashboardLookupError(f"Unknown factor reference: {ref!r}", "unknown_factor")
        if (run := all_by_fid.get(ref)) is None:
            raise DashboardLookupError(f"Unknown factor reference: {ref!r}", "unknown_factor")
        out.append(run)
    return out


def _load_scoped_runs(
    db_path: str | Path, refs: Sequence[str], *, pool: str | None = None, known_pools: Iterable[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, tuple[str, str, str]]]:
    req_pool = pool.strip() if isinstance(pool, str) and pool.strip() else None
    if (cat := _get_daily_pool_catalog(db_path, known_pools=known_pools)) is not None:
        if cat["mode"] == "empty":
            raise DashboardLookupError(f"Unknown factor reference: {refs[0]!r}", "unknown_factor")
        target_names, meta_by_name = _resolve_daily_factor_names(cat, refs, pool=req_pool)
        resolved = Path(db_path).expanduser().resolve()
        with _open_dashboard_db(resolved) as conn:
            snap = {**_load_daily_legacy_for_factors(conn, cat["tables"], target_names), "db_path": resolved}
        target_runs = _resolve_factor_runs(snap, [f"daily:{fn}" for fn in target_names])
        return snap, target_runs, {str(r["identity_hash"]): meta_by_name[str(r["factor_id"])] for r in target_runs}
    resolved = Path(db_path).expanduser().resolve()
    if (cached := _get_cached_snapshot(resolved)) is not None:
        _, by_hid = _bar_eval_pools(cached["runs"])
        target_runs = _resolve_bar_eval_runs(cached["runs"], by_hid, refs, pool=req_pool)
        if len({by_hid[str(r["identity_hash"])][0] for r in target_runs}) > 1:
            raise DashboardValidationError("Cannot compare factors across different pools", "pool_mismatch")
        return cached, target_runs, by_hid
    with _open_dashboard_db(resolved) as conn:
        tables = _table_set(conn)
        all_runs = query_runs_on_connection(conn) if set(BAR_EVALUATION_BASE_TABLES) <= tables else []
        _, by_hid = _bar_eval_pools(all_runs)
        target_runs = _resolve_bar_eval_runs(all_runs, by_hid, refs, pool=req_pool)
        if len({by_hid[str(r["identity_hash"])][0] for r in target_runs}) > 1:
            raise DashboardValidationError("Cannot compare factors across different pools", "pool_mismatch")
        target_hashes = list(dict.fromkeys(str(r["identity_hash"]) for r in target_runs))
        grouped = fetch_grouped_evaluation_tables(conn, target_hashes, table_names=tables, include_portfolio_metrics=False)
        snap = _build_bar_eval_snapshot(resolved, tables, target_runs, grouped, all_runs=all_runs)
        return snap, target_runs, by_hid


def build_compare_payload(
    db_path: str | Path, ids: Sequence[str], *, split: str | None = None, frequency: str | None = None,
    pool: str | None = None, known_pools: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compare up to 5 factors with IC horizon decay, pairwise correlation, and equal-weight IC."""
    if not ids or len(ids) > 5:
        raise ValueError(f"compare requires 1 to 5 factor ids, got {len(ids)}")
    req_pool = pool.strip() if isinstance(pool, str) and pool.strip() else None
    if _get_daily_pool_catalog(db_path, known_pools=known_pools) is not None:
        snap, target_runs, by_hid = _load_scoped_runs(db_path, ids, pool=pool, known_pools=known_pools)
    else:
        resolved, ref_ids = Path(db_path).expanduser().resolve(), set(ids)
        def _pick_effective_pool(all_runs: Sequence[Mapping[str, Any]], by_h: Mapping[str, tuple[str, str, str]]) -> tuple[str, list[dict[str, Any]]]:
            init = _resolve_bar_eval_runs(all_runs, by_h, ids, pool=req_pool)
            pools = {by_h[str(r["identity_hash"])][0] for r in init}
            if len(pools) > 1:
                raise DashboardValidationError("Cannot compare factors across different pools", "pool_mismatch")
            return req_pool or next(iter(pools)), init
        if (cached := _get_cached_snapshot(resolved)) is not None:
            all_runs = cached["runs"]
            _, by_hid = _bar_eval_pools(all_runs)
            effective_pool, _ = _pick_effective_pool(all_runs, by_hid)
            snap = cached
        else:
            with _open_dashboard_db(resolved) as conn:
                tables = _table_set(conn)
                all_runs = query_runs_on_connection(conn) if set(BAR_EVALUATION_BASE_TABLES) <= tables else []
                _, by_hid = _bar_eval_pools(all_runs)
                effective_pool, initial = _pick_effective_pool(all_runs, by_hid)
                wanted_fids = {_resolve_factor_id(r)[0] for r in initial if _resolve_factor_id(r)[0] is not None}
                cand_runs = [
                    r for r in all_runs
                    if by_hid[str(r["identity_hash"])][0] == effective_pool
                    and (str(r["identity_hash"]) in ref_ids or _resolve_factor_id(r)[0] in wanted_fids)
                ]
                grouped = fetch_grouped_evaluation_tables(conn, list(dict.fromkeys(str(r["identity_hash"]) for r in cand_runs)), table_names=tables, include_portfolio_metrics=False)
                snap = _build_bar_eval_snapshot(resolved, tables, cand_runs, grouped, all_runs=all_runs)
        by_hash = {str(r["identity_hash"]): r for r in snap["runs"]}
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for ref in ids:
            expanded = [by_hash[ref]] if ref in by_hash else [
                r for r in snap["runs"]
                if by_hid[str(r["identity_hash"])][0] == effective_pool and _resolve_factor_id(r)[0] == ref
            ]
            for cand in expanded:
                groups.setdefault(_dedup_factor_pool_key(cand, by_hid), []).append(dict(cand))
        target_runs = []
        for g_runs in groups.values():
            valid = [r for r in g_runs if _summarize_run(r, snap, requested_split=split, requested_frequency=frequency) is not None]
            if not valid:
                raise LookupError(f"Factor {g_runs[0]['identity_hash']!r} has no metrics for split={split!r}, frequency={frequency!r}")
            target_runs.append(_dedupe_runs_by_factor_pool(valid, by_hid)[0])
        if len({by_hid[str(r["identity_hash"])][0] for r in target_runs}) > 1:
            raise DashboardValidationError("Cannot compare factors across different pools", "pool_mismatch")
    summaries = []
    for run in target_runs:
        if (item := _summarize_run(run, snap, requested_split=split, requested_frequency=frequency)) is None:
            raise LookupError(f"Factor {run['identity_hash']!r} has no metrics for split={split!r}, frequency={frequency!r}")
        item["pool"], item["pool_label"], item["display_name"] = by_hid[str(run["identity_hash"])]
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


def _tearsheet_cache_key(
    stat_key: tuple[Path, int, int],
    factor_ref: str,
    split: str | None,
    horizon_bars: int | None,
    frequency: str | None,
    instrument_id: str | None,
    brush_start: str | None,
    brush_end: str | None,
    rolling_window: int,
    pool: str | None,
    known_pools: tuple[str, ...] | None,
    neutralization: str | None = None,
) -> tuple[Any, ...]:
    req_pool = pool.strip() if isinstance(pool, str) and pool.strip() else None
    pools_key = tuple(sorted(str(p) for p in known_pools)) if known_pools is not None else None
    return (
        stat_key[0], stat_key[1], stat_key[2],
        str(factor_ref), split, horizon_bars, frequency, instrument_id,
        brush_start, brush_end, rolling_window, req_pool, pools_key, neutralization,
    )


def _build_portfolio_metrics_payload(
    snap: Mapping[str, Any],
    run: Mapping[str, Any],
    *,
    split_used: str,
    freq_used: str | None,
    instrument_id: str | None,
    portfolio_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    hid = str(run["identity_hash"])
    source_rows = portfolio_rows if portfolio_rows is not None else (snap.get("portfolio_metrics") or {}).get(hid, ())
    rows = _match_freq(source_rows, freq_used)
    target_scope = (
        "cross_sectional"
        if run.get("analysis_mode") == "cross_sectional"
        else ("per_instrument" if instrument_id is not None else "multi_instrument_summary")
    )
    row = next(
        (
            r for r in rows
            if r.get("split") == split_used
            and r.get("scope") == target_scope
            and (r.get("instrument_id") == instrument_id if target_scope == "per_instrument" else r.get("instrument_id") is None)
        ),
        None,
    )
    if row is None:
        return None
    yearly, series = row.get("yearly_json"), row.get("count_series_json")
    return {
        "available": True,
        "scope": row.get("scope"),
        "status": row.get("status"),
        "book": row.get("book"),
        "capital_base": row.get("capital_base"),
        "n_days": row.get("n_days"),
        "n_periods": row.get("n_periods"),
        "sharpe": row.get("sharpe"),
        "returns": row.get("returns"),
        "drawdown": row.get("drawdown"),
        "turnover": row.get("turnover"),
        "margin_bps": row.get("margin_bps"),
        "fitness": row.get("fitness"),
        "yearly": list(yearly) if isinstance(yearly, list) else [],
        "long_short_count": {
            "long_mean": row.get("long_count_mean"),
            "long_median": row.get("long_count_median"),
            "long_min": row.get("long_count_min"),
            "short_mean": row.get("short_count_mean"),
            "short_median": row.get("short_count_median"),
            "short_min": row.get("short_count_min"),
            "n_periods": row.get("n_periods"),
        },
        "long_short_series": dict(series) if isinstance(series, Mapping) else None,
    }


def _load_tearsheet_variants(
    db_path: str | Path,
    factor_ref: str,
    *,
    requested_mode: str | None,
    pool: str | None = None,
    known_pools: Iterable[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]], str, dict[str, tuple[str, str, str]]]:
    req_pool = pool.strip() if isinstance(pool, str) and pool.strip() else None
    if (cat := _get_daily_pool_catalog(db_path, known_pools=known_pools)) is not None:
        if requested_mode is not None and requested_mode != "raw":
            raise DashboardLookupError(f"Neutralization mode {requested_mode!r} is not available for factor {factor_ref!r}", "neutralization_not_found")
        snap, (run,), by_hid = _load_scoped_runs(db_path, [factor_ref], pool=pool, known_pools=known_pools)
        return snap, run, {"raw": [run]}, "raw", by_hid
    def _siblings_for(all_runs: Sequence[Mapping[str, Any]], base_run: Mapping[str, Any], by_h: Mapping[str, tuple[str, str, str]]) -> list[dict[str, Any]]:
        if _resolve_factor_id(base_run)[0] is None:
            return [dict(base_run)]
        base_hid = str(base_run["identity_hash"])
        return [dict(r) for r in all_runs if str(r["identity_hash"]) == base_hid or _runs_are_attribution_compatible(base_run, r, by_h)]
    resolved = Path(db_path).expanduser().resolve()
    if (cached := _get_cached_snapshot(resolved)) is not None:
        all_runs = cached["runs"]
        _, by_hid = _bar_eval_pools(all_runs)
        (base_run,) = _resolve_bar_eval_runs(all_runs, by_hid, [factor_ref], pool=req_pool)
        siblings, snap = _siblings_for(all_runs, base_run, by_hid), cached
    else:
        with _open_dashboard_db(resolved) as conn:
            tables = _table_set(conn)
            all_runs = query_runs_on_connection(conn) if set(BAR_EVALUATION_BASE_TABLES) <= tables else []
            _, by_hid = _bar_eval_pools(all_runs)
            (base_run,) = _resolve_bar_eval_runs(all_runs, by_hid, [factor_ref], pool=req_pool)
            siblings = _siblings_for(all_runs, base_run, by_hid)
            grouped = fetch_grouped_evaluation_tables(conn, list(dict.fromkeys(str(r["identity_hash"]) for r in siblings)), table_names=tables, include_portfolio_metrics=False)
            snap = _build_bar_eval_snapshot(resolved, tables, siblings, grouped, all_runs=all_runs)
    variants_by_mode: dict[str, list[dict[str, Any]]] = {}
    for sib in siblings:
        variants_by_mode.setdefault(_run_neutralization_mode(sib), []).append(sib)
    for mode_runs in variants_by_mode.values():
        mode_runs.sort(key=lambda r: (str(r.get("ingested_at_utc") or ""), str(r.get("identity_hash") or "")), reverse=True)
    return snap, base_run, variants_by_mode, _run_neutralization_mode(base_run), by_hid


def _cs_timestamps_for_slice(
    snap: Mapping[str, Any], identity_hash: str, freq_used: str | None, selected_h: int | None,
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    v_cs_h = sorted(
        [r for r in _match_freq(snap["cross_sections"].get(identity_hash, []), freq_used) if selected_h is None or int(r["horizon_bars"]) == int(selected_h)],
        key=lambda r: str(r["signal_timestamp"]),
    )
    return v_cs_h, tuple(str(r["signal_timestamp"]) for r in v_cs_h)


def _match_variant_family(
    snap: Mapping[str, Any], variants_by_mode: Mapping[str, Sequence[Mapping[str, Any]]],
    anchor_run: Mapping[str, Any], anchor_mode: str, anchor_summary: dict[str, Any],
    split_used: str, freq_used: str | None, selected_h: int | None, instrument_id: str | None,
    by_hid: Mapping[str, tuple[str, str, str]],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, dict[str, Any]]]:
    _, anchor_ts = _cs_timestamps_for_slice(snap, str(anchor_run["identity_hash"]), freq_used, selected_h)
    matched: dict[str, Mapping[str, Any]] = {anchor_mode: anchor_run}
    summaries: dict[str, dict[str, Any]] = {anchor_mode: anchor_summary}
    for mode in VALID_NEUTRALIZATION_MODES:
        if mode != anchor_mode:
            for cand in (variants_by_mode.get(mode) or ()):
                if _cs_timestamps_for_slice(snap, str(cand["identity_hash"]), freq_used, selected_h)[1] != anchor_ts:
                    continue
                if (cand_sum := _summarize_run(cand, snap, requested_split=split_used, requested_frequency=freq_used, requested_horizon=selected_h, requested_instrument=instrument_id)) is not None:
                    matched[mode], summaries[mode] = cand, cand_sum
                    break
    selected = list(matched.values())
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            if not _runs_are_attribution_compatible(selected[i], selected[j], by_hid):
                return {anchor_mode: anchor_run}, {anchor_mode: anchor_summary}
    return matched, summaries


def _build_neutralization_extras(
    snap: Mapping[str, Any], matched: Mapping[str, Mapping[str, Any]],
    summaries: Mapping[str, Mapping[str, Any]], *,
    freq_used: str | None, selected_h: int | None, rolling_window: int,
) -> tuple[list[str], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    available = [m for m in VALID_NEUTRALIZATION_MODES if m in matched]
    cum_ic_series: dict[str, dict[str, Any]] = {}
    for mode in available:
        v_cs_h, _ = _cs_timestamps_for_slice(snap, str(matched[mode]["identity_hash"]), freq_used, selected_h)
        v_ic_series = da.compute_ic_series_metrics([str(r["signal_timestamp"]) for r in v_cs_h], [r.get("spearman_ic") for r in v_cs_h], rolling_window=rolling_window)
        cum_ic_series[mode] = {"timestamps": v_ic_series["timestamps"], "cumulative_ic": v_ic_series["cumulative_ic"]}
    raw_ic = da._finite_float(summaries["raw"].get("rank_ic")) if "raw" in summaries else None
    strip: list[dict[str, Any]] = []
    for mode in VALID_NEUTRALIZATION_MODES:
        if mode not in matched:
            strip.append({"mode": mode, "available": False, "identity_hash": None, "rank_ic": None, "icir": None, "retention_vs_raw": None, "spread_top_minus_bottom": None, "calibration_status": None})
            continue
        v_sum = summaries[mode]
        v_ic = da._finite_float(v_sum.get("rank_ic"))
        strip.append({
            "mode": mode, "available": True, "identity_hash": str(matched[mode]["identity_hash"]), "rank_ic": v_ic,
            "icir": da._finite_float(v_sum.get("icir")),
            "retention_vs_raw": da._finite_float(v_ic / raw_ic) if (raw_ic is not None and raw_ic != 0.0 and v_ic is not None) else None,
            "spread_top_minus_bottom": da._finite_float(v_sum.get("quick_quantile_spread")),
            "calibration_status": v_sum.get("calibration_status"),
        })
    return available, strip, cum_ic_series


def _build_tearsheet_uncached(
    db_path: str | Path, factor_ref: str, *, split: str | None = None, horizon_bars: int | None = None,
    frequency: str | None = None, instrument_id: str | None = None, brush_start: str | None = None, brush_end: str | None = None, rolling_window: int = 20,
    pool: str | None = None, known_pools: Iterable[str] | None = None, neutralization: str | None = None,
) -> dict[str, Any]:
    snap, anchor_run, variants_by_mode, anchor_mode, by_hid = _load_tearsheet_variants(
        db_path, factor_ref, requested_mode=neutralization, pool=pool, known_pools=known_pools,
    )
    if (anchor_summary := _summarize_run(anchor_run, snap, requested_split=split, requested_frequency=frequency, requested_horizon=horizon_bars, requested_instrument=instrument_id)) is None:
        raise LookupError(f"Factor {factor_ref!r} has no metrics for split={split!r}, horizon={horizon_bars!r}, frequency={frequency!r}")
    selected_h, freq_used, split_used = anchor_summary["horizon_bars"], anchor_summary["frequency"], anchor_summary["split_used"]
    matched_family, matched_summaries = _match_variant_family(
        snap, variants_by_mode, anchor_run, anchor_mode, anchor_summary,
        split_used, freq_used, selected_h, instrument_id, by_hid,
    )
    if neutralization is None:
        active_mode, run, summary = anchor_mode, anchor_run, anchor_summary
    elif (cand := matched_family.get(neutralization)) is None:
        raise DashboardLookupError(f"Neutralization mode {neutralization!r} is not available for factor {factor_ref!r}", "neutralization_not_found")
    else:
        active_mode, run, summary = neutralization, dict(cand), dict(matched_summaries[neutralization])
    summary["pool"], summary["pool_label"], summary["display_name"] = by_hid[str(run["identity_hash"])]
    hid = run["identity_hash"]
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
    portfolio_rows: Sequence[Mapping[str, Any]] | None = None
    if snap.get("mode") in ("bar_evaluation_v1", "bar_evaluation_v2") and not snap.get("portfolio_metrics_loaded", True):
        if _PORTFOLIO_TABLE in snap.get("tables", ()):
            with _open_dashboard_db(Path(db_path).expanduser().resolve()) as conn:
                portfolio_rows = fetch_portfolio_metrics_for_run(conn, str(hid), table_names=snap["tables"])
        else:
            portfolio_rows = ()
    available_neutralizations, variant_summary_strip, variant_cum_ic_series = _build_neutralization_extras(
        snap, matched_family, matched_summaries, freq_used=freq_used, selected_h=selected_h, rolling_window=rolling_window,
    )
    return da.json_safe({
        "header": {**{k: summary[k] for k in ("id", "factor_id", "display_name", "pool", "pool_label", "analysis_mode", "frequency", "return_unit", "calendar_id", "slot_id", "split_used", "data_source", "multiple_testing_method")},
                   "neutralization_mode": active_mode,
                   "instrument_id": instrument_id, "horizon_bars": selected_h, "code_version": run.get("code_version"), "ingested_at_utc": run.get("ingested_at_utc"),
                   "kpis": {k: summary[k] for k in ("rank_ic", "icir", "interval_method", "interval_lower", "interval_upper", "p_value", "adjusted_p_value", "inference_adjusted_p_value", "significant", "oos_retention", "split_purged_count", "coverage_pct", "calibration_status", "descriptive_stats_usable", "significance_interpretation_usable")}},
        "neutralization_mode": active_mode,
        "available_neutralizations": available_neutralizations,
        "variant_summary_strip": variant_summary_strip,
        "variant_cum_ic_series": variant_cum_ic_series,
        "ic_horizon_decay": _build_ic_decay(snap, run, split_used, frequency=freq_used, instrument_id=instrument_id),
        "quantiles": q_diag, "ic_series": ic_series, "splits": splits_out,
        "exclusions": {**da.compute_exclusion_breakdown(run.get("exclusion_summary"), excl_source), "exclusion_scope": exclusion_scope},
        "trial_ledger": run.get("trial_ledger_json"),
        "portfolio_metrics": _build_portfolio_metrics_payload(
            snap, run, split_used=split_used, freq_used=freq_used, instrument_id=instrument_id,
            portfolio_rows=portfolio_rows,
        ),
    })


def build_tearsheet_payload(
    db_path: str | Path, factor_ref: str, *, split: str | None = None, horizon_bars: int | None = None,
    frequency: str | None = None, instrument_id: str | None = None, brush_start: str | None = None, brush_end: str | None = None, rolling_window: int = 20,
    pool: str | None = None, known_pools: Iterable[str] | None = None, neutralization: str | None = None,
) -> dict[str, Any]:
    """Build single-factor Institutional Tear Sheet payload with causal IC series & Brush stats."""
    if type(rolling_window) is not int or rolling_window < 2:
        raise ValueError(f"rolling_window must be an integer >= 2, got {rolling_window!r}")
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    norm_neut = _normalize_neutralization_param(neutralization)
    frozen_pools = tuple(known_pools) if known_pools is not None else None
    resolved = Path(db_path).expanduser().resolve()
    before_stat = _stat_cache_key(resolved)
    if before_stat is None:
        return _build_tearsheet_uncached(
            resolved, factor_ref, split=split, horizon_bars=horizon_bars, frequency=frequency,
            instrument_id=instrument_id, brush_start=brush_start, brush_end=brush_end,
            rolling_window=rolling_window, pool=pool, known_pools=frozen_pools, neutralization=norm_neut,
        )
    cache_key = _tearsheet_cache_key(
        before_stat, factor_ref, split, horizon_bars, frequency, instrument_id,
        brush_start, brush_end, rolling_window, pool, frozen_pools, norm_neut,
    )
    if (cached := _lru_get(_TEARSHEET_CACHE, cache_key)) is not None:
        return copy.deepcopy(cached)
    result = _build_tearsheet_uncached(
        resolved, factor_ref, split=split, horizon_bars=horizon_bars, frequency=frequency,
        instrument_id=instrument_id, brush_start=brush_start, brush_end=brush_end,
        rolling_window=rolling_window, pool=pool, known_pools=frozen_pools, neutralization=norm_neut,
    )
    if _stat_cache_key(resolved) == before_stat:
        _lru_put(
            _TEARSHEET_CACHE, cache_key, result, _TEARSHEET_CACHE_MAXSIZE,
            match_prefix=resolved, stat_sig=(before_stat[1], before_stat[2]),
        )
    return copy.deepcopy(result)


def build_provenance_payload(db_path: str | Path, identity_hash: str) -> dict[str, Any]:
    """Build run provenance payload with read-only local artifact SHA-256 verification."""
    if not isinstance(identity_hash, str) or not identity_hash.strip():
        raise BarEvaluationPreconditionError("identity_hash must be a nonempty string")
    with _open_dashboard_db(db_path) as conn:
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
