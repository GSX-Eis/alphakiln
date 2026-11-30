"""Statistical metrics, DuckDB queries, and panel scoring helpers for symbolic reranking."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd

try:
    import duckdb
    from utils.data_store import connect_read_only as _connect_data_read_only
except ImportError:  # pragma: no cover - environment dependent
    duckdb = None
    _connect_data_read_only = None

from utils.data_store import binding_contract, resolve_connection_binding, table_name

from ..config import AnalysisContext
from ..data_loader import (
    _CAUSAL_PREFIX_ATTR,
    _configure_duckdb_spill,
    _require_positive_int,
    attach_causal_prefix,
    evaluate_panel_expression,
)
from ..expression import (
    evaluate_expression,
    evaluate_expression_cached,
    serialize_expression,
)
from ..objective import (
    ResidualizationContext,
    ScoringContext,
    _bucket_labels,
    _coerce_bool_mask,
    _long_short_from_arrays,
    anchor_matrix_from_panel,
    panel_scoring_mask,
    rank_ic_by_date,
    residualize_by_date,
)
from ..search_base import SearchCandidate

_MISSING = object()
_ORIG_ATTRS: dict[str, Any] = {}


def _register_originals(mapping: dict[str, Any]) -> None:
    _ORIG_ATTRS.update(mapping)


def _reranker_attr(name: str, local_value: Any) -> Any:
    """Resolve package-level monkeypatches without introducing import cycles."""
    pkg = sys.modules.get(__package__ or "")
    if pkg is not None:
        orig = _ORIG_ATTRS.get(name, _MISSING)
        pkg_val = getattr(pkg, name, _MISSING)
        if pkg_val is not _MISSING and pkg_val is not orig:
            return pkg_val
    return local_value


def _stable_hash_payload(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _task_manager_ast_hash(expr) -> str:
    return _stable_hash_payload({"ast": serialize_expression(expr)})


def _metric_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_metric(value: Any) -> str:
    numeric = _metric_float(value)
    return "none" if numeric is None else f"{numeric:.6f}"


def _expression_eval_cache(config: dict) -> dict | None:
    if bool(config.get("_disable_expression_cache", False)):
        return None
    return config.setdefault("_expression_eval_cache", {})


def _evaluate_expression_for_rerank(
    expr: Any, panel: pd.DataFrame, config: dict
) -> pd.Series:
    cache = _expression_eval_cache(config)
    frame_cache = (
        None
        if cache is None or not isinstance(config, dict)
        else config.setdefault("_causal_eval_frames", {})
    )
    return _reranker_attr("evaluate_panel_expression", evaluate_panel_expression)(
        expr,
        panel,
        cache=cache,
        frame_cache=frame_cache,
        evaluator=_reranker_attr("evaluate_expression", evaluate_expression),
        cached_evaluator=_reranker_attr("evaluate_expression_cached", evaluate_expression_cached),
    )


_EULER_MASCHERONI = 0.5772156649015329


def _ic_tstat(
    ic_values: Any,
    *,
    method: str = "newey_west",
    lag: int = 0,
) -> float | None:
    """t-statistic of a daily rank-IC series.

    ``simple`` uses the iid standard error ``std/sqrt(n)`` (= IR * sqrt(n)).
    ``newey_west`` uses a Bartlett-kernel HAC long-run variance up to ``lag``
    lags, which corrects the autocorrelation induced by overlapping multi-day
    forward-return labels (a 5/10/20-day label makes consecutive daily ICs
    positively autocorrelated, so the naive t over-states significance).

    Returns ``None`` when the series is too short (< 3 finite points) or has no
    dispersion.
    """
    arr = np.asarray(ic_values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 3:
        return None
    mean = float(arr.mean())
    # Dispersion floor on the IC scale (correlations in [-1, 1]); anything below
    # is numerically constant (e.g. float noise from a degenerate series).
    if float(arr.std(ddof=1)) <= 1e-12:
        return None
    if str(method) == "simple":
        se = float(arr.std(ddof=1)) / math.sqrt(n)
    else:
        demeaned = arr - mean
        gamma0 = float(np.dot(demeaned, demeaned) / n)
        max_lag = min(max(0, int(lag)), n - 1)
        lrv = gamma0
        for k in range(1, max_lag + 1):
            weight = 1.0 - k / (max_lag + 1)
            cov = float(np.dot(demeaned[k:], demeaned[:-k]) / n)
            lrv += 2.0 * weight * cov
        if lrv <= 1e-24:
            return None
        se = math.sqrt(lrv / n)
    if se <= 1e-15:
        return None
    value = mean / se
    return float(value) if np.isfinite(value) else None


def _deflated_t_hurdle(n_trials: int) -> float | None:
    """Selection-aware t hurdle = expected maximum of ``n_trials`` iid N(0,1).

    This is the multiple-testing threshold from the Deflated Sharpe Ratio
    (Bailey & Lopez de Prado): with ``N`` independent search trials the most
    extreme t-stat is expected to reach this level by luck alone, so a genuine
    factor's t must exceed it. ``None`` when ``N < 2`` (no correction possible).
    """
    n = int(n_trials)
    if n < 2:
        return None
    normal = NormalDist()
    z1 = normal.inv_cdf(1.0 - 1.0 / n)
    z2 = normal.inv_cdf(1.0 - 1.0 / (n * math.e))
    hurdle = (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2
    return float(hurdle) if np.isfinite(hurdle) else None


def _selected_period_tstat(oos_metrics: Any, best_period: Any) -> float | None:
    """IC t-stat of the selected candidate at its gate period.

    Prefers the dual-gate ``best_period`` (the period the selection used) and
    falls back to the period with the strongest OOS rank-IC mean -- matching how
    the decay gate picks a like-for-like period downstream.
    """
    if not isinstance(oos_metrics, dict) or not oos_metrics:
        return None
    if best_period is not None:
        entry = oos_metrics.get(str(best_period))
        if isinstance(entry, dict):
            value = _metric_float(entry.get("rank_ic_t"))
            if value is not None:
                return value
    best_key: str | None = None
    best_val: float | None = None
    for key, entry in oos_metrics.items():
        if not isinstance(entry, dict):
            continue
        value = _metric_float(entry.get("rank_ic_mean"))
        if value is not None and (best_val is None or value > best_val):
            best_val = value
            best_key = str(key)
    if best_key is None:
        return None
    entry = oos_metrics.get(best_key)
    return _metric_float(entry.get("rank_ic_t")) if isinstance(entry, dict) else None


def _selected_period_rank_ic(oos_metrics: Any, best_period: Any) -> float | None:
    """Rank-IC mean of the selected candidate at its gate period.

    Mirrors :func:`_selected_period_tstat` but returns the mean rank-IC, so a
    selection-window metric (e.g. the 2024 validation IC fed to the config
    search) is read at the same period as its t-stat.
    """
    if not isinstance(oos_metrics, dict) or not oos_metrics:
        return None
    if best_period is not None:
        entry = oos_metrics.get(str(best_period))
        if isinstance(entry, dict):
            value = _metric_float(entry.get("rank_ic_mean"))
            if value is not None:
                return value
    best_key: str | None = None
    best_val: float | None = None
    for key, entry in oos_metrics.items():
        if not isinstance(entry, dict):
            continue
        value = _metric_float(entry.get("rank_ic_mean"))
        if value is not None and (best_val is None or value > best_val):
            best_val = value
            best_key = str(key)
    if best_key is None:
        return None
    entry = oos_metrics.get(best_key)
    return _metric_float(entry.get("rank_ic_mean")) if isinstance(entry, dict) else None


def _resolve_effective_trials(rerank_config: dict) -> int:
    """Number of independent holdout looks ``N`` for the deflated t hurdle.

    Selection (dual gate / top-K / QD / ensemble / PBO) happens entirely on the
    selection window, so per-run expression breadth no longer consumes holdout
    multiplicity. The only thing the deflated-t hurdle must price is how many
    times the campaign has *confirmed* a survivor on the holdout: the
    orchestrator injects ``holdout_confirm_looks`` (= historical confirm count
    + 1 for this run's own look). Standalone runs without injection default to
    1 (a single look needs no max-of-N correction).
    """
    return max(1, int(rerank_config.get("holdout_confirm_looks", 1) or 1))


def _validation_month_window(start: str, end: str) -> tuple[str, str]:
    return pd.Timestamp(start).strftime("%Y-%m"), pd.Timestamp(end).strftime("%Y-%m")


def _quote_identifier(name: str) -> str:
    return table_name(name)


def _period_list_sql(periods: Iterable[int]) -> str:
    values = sorted({int(period) for period in periods})
    if not values:
        raise ValueError("post_rerank.periods must not be empty")
    return ", ".join(str(value) for value in values)


def _fetch_duckdb_df(path: str, sql: str, params: list[Any], *, table: str, allow_labels=False) -> pd.DataFrame:
    if _reranker_attr("duckdb", duckdb) is None:
        raise RuntimeError("duckdb is not available")
    contract = _reranker_attr("binding_contract", binding_contract)()
    if contract:
        destination, selected = _reranker_attr("resolve_connection_binding", resolve_connection_binding)(path, contract, allow_labels=allow_labels)
        if not contract.get("output_db") or Path(destination).resolve() != Path(contract["output_db"]).resolve():
            raise ValueError("Reranker requires an output database binding")
        if table.removeprefix("main.") not in {name.removeprefix("main.") for name in selected.get("outputs", {})}:
            raise ValueError(f"Reranker output table has no frozen version: {table}")
    conn = _reranker_attr("_connect_data_read_only", _connect_data_read_only)(path, allow_labels=allow_labels)
    try:
        _configure_duckdb_spill(conn)
        return conn.execute(sql, params).df()
    finally:
        conn.close()


def _results_duckdb_path(runtime: dict) -> str:
    backend = str(runtime.get("results_db_backend", "auto") or "auto").lower()
    if backend == "sqlite":
        raise ValueError("SQLite results backend is no longer supported; configure results_duckdb_path")
    if backend not in {"auto", "duckdb"}:
        raise ValueError("results_db_backend must be 'duckdb' or 'auto'")
    path = runtime.get("results_duckdb_path") or _reranker_attr("binding_contract", binding_contract)().get("output_db")
    if not path:
        raise ValueError("results_duckdb_path is required for post-rerank")
    return str(path)


def _placeholders(count: int) -> str:
    return ", ".join("?" for _ in range(count))


def _query_validation_metrics(
    analysis_context: AnalysisContext,
    factor_name: str,
    rerank_config: dict,
) -> tuple[Dict[str, Dict[str, float | int | None]], list[str]]:
    runtime = analysis_context.runtime_config
    periods = [int(period) for period in rerank_config.get("periods", [1, 5, 10])]
    period_sql = _period_list_sql(periods)
    validation_start = str(rerank_config.get("validation_start", "2024-01-01"))
    validation_end = str(rerank_config.get("validation_end", "2024-12-31"))
    month_start, month_end = _validation_month_window(validation_start, validation_end)
    factor_table = _quote_identifier(
        runtime.get("results_output_table", "factor_analysis_results")
    )
    monthly_table = _quote_identifier(
        runtime.get("results_monthly_output_table", "monthly_pool_results")
    )
    warnings: list[str] = []

    duckdb_path = _reranker_attr("_results_duckdb_path", _results_duckdb_path)(runtime)
    factor_sql = f"""
            SELECT CAST(period AS INTEGER) AS period,
                   AVG(CAST(ic AS DOUBLE)) AS rank_ic_mean,
                   COUNT(ic) AS rank_ic_count
            FROM {factor_table}
            WHERE factor_name = ?
              AND CAST(date AS DATE) >= CAST(? AS DATE)
              AND CAST(date AS DATE) <= CAST(? AS DATE)
              AND CAST(period AS INTEGER) IN ({period_sql})
            GROUP BY CAST(period AS INTEGER)
    """
    monthly_sql = f"""
            SELECT CAST(period_days AS INTEGER) AS period,
                   AVG(CAST(long_short_return AS DOUBLE)) AS long_short_return_mean,
                   AVG(
                       CASE
                           WHEN long_short_return IS NULL THEN NULL
                           WHEN CAST(long_short_return AS DOUBLE) > 0 THEN 1.0
                           ELSE 0.0
                       END
                   ) AS long_short_return_win_rate,
                   COUNT(long_short_return) AS long_short_return_count
            FROM {monthly_table}
            WHERE factor_name = ?
              AND SUBSTR(CAST(year_month AS VARCHAR), 1, 7) >= ?
              AND SUBSTR(CAST(year_month AS VARCHAR), 1, 7) <= ?
              AND CAST(period_days AS INTEGER) IN ({period_sql})
            GROUP BY CAST(period_days AS INTEGER)
    """
    factor_df = _reranker_attr("_fetch_duckdb_df", _fetch_duckdb_df)(
        duckdb_path,
        factor_sql,
        [factor_name, validation_start, validation_end],
        table=runtime.get("results_output_table", "factor_analysis_results"),
        allow_labels=True,
    )
    monthly_df = _reranker_attr("_fetch_duckdb_df", _fetch_duckdb_df)(
        duckdb_path,
        monthly_sql,
        [factor_name, month_start, month_end],
        table=runtime.get("results_monthly_output_table", "monthly_pool_results"),
        allow_labels=True,
    )

    metrics: Dict[str, Dict[str, float | int | None]] = {
        str(period): {
            "rank_ic_mean": None,
            "rank_ic_count": 0,
            "long_short_return_mean": None,
            "long_short_return_win_rate": None,
            "long_short_return_count": 0,
        }
        for period in periods
    }
    for _, row in factor_df.iterrows():
        key = str(int(row["period"]))
        if key not in metrics:
            continue
        metrics[key]["rank_ic_mean"] = (
            float(row["rank_ic_mean"]) if pd.notna(row["rank_ic_mean"]) else None
        )
        metrics[key]["rank_ic_count"] = (
            int(row["rank_ic_count"]) if pd.notna(row["rank_ic_count"]) else 0
        )
    for _, row in monthly_df.iterrows():
        key = str(int(row["period"]))
        if key not in metrics:
            continue
        metrics[key]["long_short_return_mean"] = (
            float(row["long_short_return_mean"])
            if pd.notna(row["long_short_return_mean"])
            else None
        )
        metrics[key]["long_short_return_win_rate"] = (
            float(row["long_short_return_win_rate"])
            if pd.notna(row["long_short_return_win_rate"])
            else None
        )
        metrics[key]["long_short_return_count"] = (
            int(row["long_short_return_count"])
            if pd.notna(row["long_short_return_count"])
            else 0
        )
    if factor_df.empty:
        warnings.append(f"no factor_analysis_results rows found for {factor_name}")
    if monthly_df.empty:
        warnings.append(f"no monthly_pool_results rows found for {factor_name}")
    return metrics, warnings


def _query_factor_values(
    analysis_context: AnalysisContext,
    factor_names: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    if not factor_names:
        return pd.DataFrame(columns=["date", "code", "factor_name", "factor_value"])
    runtime = analysis_context.runtime_config
    values_table = _quote_identifier(
        runtime.get("factor_values_table", "factor_values")
    )
    params: list[Any] = list(factor_names) + [start, end]
    sql = f"""
        SELECT CAST(date AS DATE) AS date,
               CAST(stock_code AS VARCHAR) AS code,
               CAST(factor_name AS VARCHAR) AS factor_name,
               CAST(factor_value AS DOUBLE) AS factor_value
        FROM {values_table}
        WHERE factor_name IN ({_placeholders(len(factor_names))})
          AND CAST(date AS DATE) >= CAST(? AS DATE)
          AND CAST(date AS DATE) <= CAST(? AS DATE)
    """
    fetch_df = _reranker_attr("_fetch_duckdb_df", _fetch_duckdb_df)
    results_path = _reranker_attr("_results_duckdb_path", _results_duckdb_path)
    df = fetch_df(
        results_path(runtime),
        sql,
        params,
        table=runtime.get("factor_values_table", "factor_values"),
    )
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    return df.dropna(subset=["date", "code", "factor_name", "factor_value"])


def _query_monthly_long_short(
    analysis_context: AnalysisContext,
    factor_names: list[str],
    period: int,
    start: str,
    end: str,
) -> pd.DataFrame:
    if not factor_names:
        return pd.DataFrame(columns=["factor_name", "year_month", "long_short_return"])
    runtime = analysis_context.runtime_config
    monthly_table = _quote_identifier(
        runtime.get("results_monthly_output_table", "monthly_pool_results")
    )
    month_start, month_end = _validation_month_window(start, end)
    params: list[Any] = list(factor_names) + [month_start, month_end, int(period)]
    sql = f"""
        SELECT CAST(factor_name AS VARCHAR) AS factor_name,
               SUBSTR(CAST(year_month AS VARCHAR), 1, 7) AS year_month,
               CAST(long_short_return AS DOUBLE) AS long_short_return
        FROM {monthly_table}
        WHERE factor_name IN ({_placeholders(len(factor_names))})
          AND SUBSTR(CAST(year_month AS VARCHAR), 1, 7) >= ?
          AND SUBSTR(CAST(year_month AS VARCHAR), 1, 7) <= ?
          AND CAST(period_days AS INTEGER) = ?
    """
    fetch_df = _reranker_attr("_fetch_duckdb_df", _fetch_duckdb_df)
    results_path = _reranker_attr("_results_duckdb_path", _results_duckdb_path)
    df = fetch_df(
        results_path(runtime),
        sql,
        params,
        table=runtime.get("results_monthly_output_table", "monthly_pool_results"),
        allow_labels=True,
    )
    return df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["factor_name", "year_month", "long_short_return"]
    )


def _compute_factor_correlation_metrics(
    values: pd.DataFrame, candidate_name: str, reference_factors: list[str]
) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    if values.empty:
        return {
            "available": False,
            "passed": False,
            "reason": "missing_factor_values",
        }, ["factor_values query returned no rows"]
    present = set(values["factor_name"].astype(str))
    missing = sorted(set(reference_factors) - present)
    if candidate_name not in present:
        warnings.append(f"candidate factor_values missing for {candidate_name}")
    if missing:
        warnings.append(f"reference factor_values missing for: {missing}")
    if candidate_name not in present or missing:
        return {
            "available": False,
            "missing_reference_factors": missing,
            "passed": False,
            "reason": "missing_factor_values",
        }, warnings

    pivot = values.pivot_table(
        index=["date", "code"],
        columns="factor_name",
        values="factor_value",
        aggfunc="last",
    )
    rows = []
    for ref in reference_factors:
        pair = pivot[[candidate_name, ref]].replace([np.inf, -np.inf], np.nan).dropna()
        if pair.empty:
            warnings.append(
                f"no overlapping factor_values for {candidate_name} and {ref}"
            )
            continue
        by_date = []
        for date, group in pair.groupby(level=0):
            if (
                len(group) < 3
                or group[candidate_name].nunique(dropna=True) < 2
                or group[ref].nunique(dropna=True) < 2
            ):
                continue
            corr = group[candidate_name].corr(group[ref], method="spearman")
            if np.isfinite(corr):
                by_date.append(float(corr))
        if by_date:
            arr = np.asarray(by_date, dtype=float)
            rows.append(
                {
                    "reference_factor": ref,
                    "mean_corr": float(arr.mean()),
                    "mean_abs_corr": float(np.abs(arr).mean()),
                    "max_abs_corr": float(np.abs(arr).max()),
                    "n_dates": int(len(arr)),
                }
            )
        else:
            warnings.append(f"no valid daily cross-sectional correlations for {ref}")

    if not rows:
        return {
            "available": False,
            "passed": False,
            "reason": "no_valid_correlations",
        }, warnings
    max_abs = max(row["max_abs_corr"] for row in rows)
    mean_abs = float(np.mean([row["mean_abs_corr"] for row in rows]))
    return {
        "available": True,
        "reference_count": int(len(reference_factors)),
        "max_abs_factor_corr": float(max_abs),
        "mean_abs_factor_corr": mean_abs,
        "by_reference": rows,
    }, warnings


def _sharpe(series: pd.Series) -> float:
    clean = pd.Series(series, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return 0.0
    std = float(clean.std(ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(clean.mean() / std)


def _compute_marginal_sharpe_metrics(
    returns: pd.DataFrame,
    candidate_name: str,
    reference_factors: list[str],
) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    if returns.empty:
        return {"available": False, "reason": "missing_monthly_returns"}, [
            "monthly long_short_return query returned no rows"
        ]
    pivot = returns.pivot_table(
        index="year_month",
        columns="factor_name",
        values="long_short_return",
        aggfunc="mean",
    )
    missing = sorted(set(reference_factors) - set(pivot.columns))
    if candidate_name not in pivot.columns:
        warnings.append(
            f"candidate monthly long_short_return missing for {candidate_name}"
        )
    if missing:
        warnings.append(f"reference monthly long_short_return missing for: {missing}")
    if candidate_name not in pivot.columns or missing:
        return {
            "available": False,
            "missing_reference_factors": missing,
            "reason": "missing_monthly_returns",
        }, warnings

    reference_frame = pivot[reference_factors].dropna(how="all")
    candidate = pivot[candidate_name]
    baseline = reference_frame.mean(axis=1, skipna=True)
    aligned = pd.DataFrame({"baseline": baseline, "candidate": candidate}).dropna()
    if aligned.empty:
        return {"available": False, "reason": "no_overlapping_monthly_returns"}, [
            "no overlapping monthly returns for marginal Sharpe"
        ]

    reference_count = len(reference_factors)
    combined = (aligned["baseline"] * reference_count + aligned["candidate"]) / float(
        reference_count + 1
    )
    baseline_sharpe = _sharpe(aligned["baseline"])
    combined_sharpe = _sharpe(combined)
    return {
        "available": True,
        "baseline_sharpe": float(baseline_sharpe),
        "combined_sharpe": float(combined_sharpe),
        "marginal_sharpe_delta": float(combined_sharpe - baseline_sharpe),
        "n_months": int(len(aligned)),
    }, warnings


def _compute_turnover_metrics(
    values: pd.DataFrame, candidate_name: str, quantiles: int = 5
) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    candidate = (
        values[values["factor_name"] == candidate_name].copy()
        if not values.empty
        else pd.DataFrame()
    )
    if candidate.empty:
        return {
            "available": False,
            "reason": "missing_candidate_factor_values",
            "top_turnover_mean": None,
            "bottom_turnover_mean": None,
            "long_short_turnover_mean": None,
            "n_transitions": 0,
        }, [f"candidate factor_values missing for turnover: {candidate_name}"]

    quantiles = max(2, int(quantiles))
    top_sets = []
    bottom_sets = []
    for date, group in candidate.groupby("date", sort=True):
        work = group.dropna(subset=["factor_value"])
        if len(work) < quantiles or work["factor_value"].nunique(dropna=True) < 2:
            continue
        ranks = work["factor_value"].rank(method="first", pct=True)
        top_sets.append(
            (date, set(work.loc[ranks > 1.0 - 1.0 / quantiles, "code"].astype(str)))
        )
        bottom_sets.append(
            (date, set(work.loc[ranks <= 1.0 / quantiles, "code"].astype(str)))
        )

    def average_turnover(
        sets: list[tuple[pd.Timestamp, set[str]]],
    ) -> tuple[float | None, int]:
        values_out = []
        for (_, previous), (_, current) in zip(sets, sets[1:]):
            if not previous:
                continue
            values_out.append(1.0 - len(previous & current) / float(len(previous)))
        if not values_out:
            return None, 0
        return float(np.mean(values_out)), len(values_out)

    top_turnover, top_n = average_turnover(top_sets)
    bottom_turnover, bottom_n = average_turnover(bottom_sets)
    values_for_mean = [
        value for value in (top_turnover, bottom_turnover) if value is not None
    ]
    return {
        "available": bool(values_for_mean),
        "quantiles": int(quantiles),
        "top_turnover_mean": top_turnover,
        "bottom_turnover_mean": bottom_turnover,
        "long_short_turnover_mean": float(np.mean(values_for_mean))
        if values_for_mean
        else None,
        "n_transitions": int(max(top_n, bottom_n)),
    }, warnings


def _validation_panel_for_lightweight(
    valid_panel: pd.DataFrame, rerank_config: dict
) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    cache_key = (
        id(valid_panel),
        int(len(valid_panel)),
        str(rerank_config.get("validation_start", "")),
        str(rerank_config.get("validation_end", "")),
    )
    panel_cache = None
    if not bool(rerank_config.get("_disable_panel_cache", False)):
        panel_cache = rerank_config.setdefault("_validation_panel_cache", {})
        cached = panel_cache.get(cache_key)
        if cached is not None:
            panel, cached_warnings = cached
            return panel, list(cached_warnings)

    if valid_panel.empty or "date" not in valid_panel.columns:
        result = valid_panel.copy()
        if panel_cache is not None:
            panel_cache[cache_key] = (result, tuple(warnings))
        return result, warnings

    source_attrs = dict(getattr(valid_panel, "attrs", {}) or {})
    work = valid_panel.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    work = work.dropna(subset=["date"])
    validation_start = pd.Timestamp(
        str(rerank_config.get("validation_start", work["date"].min()))
    ).normalize()
    validation_end = pd.Timestamp(
        str(rerank_config.get("validation_end", work["date"].max()))
    ).normalize()
    filtered = work[
        (work["date"] >= validation_start) & (work["date"] <= validation_end)
    ]
    if filtered.empty and not work.empty:
        warnings.append(
            "validation window has no rows in valid_panel; using provided valid_panel"
        )
        filtered = work
    result = filtered.sort_values(
        ["date", "code"] if "code" in filtered.columns else ["date"]
    ).reset_index(drop=True)
    if source_attrs:
        result.attrs.update(source_attrs)
    attach_causal_prefix(
        result,
        work,
        existing_prefix=source_attrs.get(_CAUSAL_PREFIX_ATTR),
    )
    if panel_cache is not None:
        panel_cache[cache_key] = (result, tuple(warnings))
    return result, warnings


def _parse_int_bound(raw: object) -> int | None:
    if isinstance(raw, (bool, np.bool_)):
        return None
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    if isinstance(raw, (float, np.floating)):
        if np.isfinite(raw) and float(raw).is_integer():
            return int(raw)
        return None
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None


def _period_label_from_panel(
    panel: pd.DataFrame, period: int, *, start: int = 2
) -> tuple[pd.Series, str]:
    expected_start = _require_positive_int(start, "start")
    target_period = _require_positive_int(period, "period")
    expected_end = expected_start + target_period - 1
    rerank_column = f"rerank_label__ret_{expected_start}_{expected_end}"
    if rerank_column in panel.columns:
        return pd.Series(panel[rerank_column], index=panel.index, dtype=float), rerank_column

    exact_names = [f"label__ret_{expected_start}_{expected_end}"]
    if expected_start == 1:
        exact_names.extend([f"label__ret_{target_period}", f"label__{target_period}D"])
    attrs = getattr(panel, "attrs", None)
    label_targets = attrs.get("label_targets") if isinstance(attrs, dict) else None
    if isinstance(label_targets, list):
        matched_targets: list[dict] = []
        conflicting_columns: set[str] = set()
        for target in label_targets:
            if not isinstance(target, dict):
                continue
            target_name = str(target.get("name") or "").strip()
            target_start = _parse_int_bound(target.get("start"))
            target_end = _parse_int_bound(target.get("end"))
            if target_start is None or target_end is None:
                if target_name:
                    conflicting_columns.add(f"label__{target_name}")
                continue
            if target_start == expected_start and target_end == expected_end:
                matched_targets.append(target)
            elif target_name:
                conflicting_columns.add(f"label__{target_name}")
        for target in matched_targets:
            target_name = str(target.get("name") or "").strip()
            if target_name:
                column = f"label__{target_name}"
                if column in panel.columns and column not in conflicting_columns:
                    return pd.Series(panel[column], index=panel.index, dtype=float), column
        for name in exact_names:
            if name in panel.columns and name not in conflicting_columns:
                return pd.Series(panel[name], index=panel.index, dtype=float), name
        if (
            len(label_targets) == 1
            and len(matched_targets) == 1
            and "label" in panel.columns
        ):
            return pd.Series(panel["label"], index=panel.index, dtype=float), "label"
        return pd.Series(np.nan, index=panel.index, dtype=float), "missing"

    for name in exact_names:
        if name in panel.columns:
            return pd.Series(panel[name], index=panel.index, dtype=float), name

    return pd.Series(np.nan, index=panel.index, dtype=float), "missing"


def _period_label_frame(
    panel: pd.DataFrame, periods: list[int], *, start: int = 2
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    labels: dict[str, pd.Series] = {}
    sources: dict[str, str] = {}
    warnings: list[str] = []
    for period in periods:
        label, source = _period_label_from_panel(panel, period, start=start)
        key = str(int(period))
        labels[key] = label.reset_index(drop=True)
        sources[key] = source
        if source == "missing":
            warnings.append(f"no label data available for period {period}")
        elif source == "label":
            warnings.append(f"using generic label column for period {period}")
    return pd.DataFrame(labels), sources, warnings


def _lightweight_scoring_context(
    panel: pd.DataFrame, periods: list[int], rerank_config: dict
) -> tuple[pd.DataFrame, dict[str, str], list[str], ScoringContext]:
    cache_key = (id(panel), int(len(panel)), tuple(int(period) for period in periods))
    context_cache = None
    if not bool(rerank_config.get("_disable_scoring_context_cache", False)):
        context_cache = rerank_config.setdefault(
            "_lightweight_scoring_context_cache", {}
        )
        cached = context_cache.get(cache_key)
        if cached is not None:
            label_frame, label_sources, label_warnings, scoring_context = cached
            return (
                label_frame,
                dict(label_sources),
                list(label_warnings),
                scoring_context,
            )

    label_frame, label_sources, label_warnings = _period_label_frame(panel, periods)
    scoring_context = ScoringContext(
        panel["date"],
        label_frame,
        anchors=anchor_matrix_from_panel(panel),
        valid_mask=panel_scoring_mask(panel),
    )
    if context_cache is not None:
        context_cache[cache_key] = (
            label_frame,
            dict(label_sources),
            tuple(label_warnings),
            scoring_context,
        )
    return label_frame, label_sources, label_warnings, scoring_context


def _residualization_context_for_panel(
    panel: pd.DataFrame, anchors: np.ndarray, rerank_config: dict
) -> ResidualizationContext | None:
    if bool(rerank_config.get("_disable_residualization_context_cache", False)):
        return None
    cache_key = (id(panel), int(len(panel)), tuple(int(item) for item in anchors.shape))
    context_cache = rerank_config.setdefault("_residualization_context_cache", {})
    context = context_cache.get(cache_key)
    if context is None:
        context = ResidualizationContext(
            panel["date"], anchors, valid_mask=panel_scoring_mask(panel)
        )
        context_cache[cache_key] = context
    return context


def _long_short_by_date(
    pred: pd.Series,
    label: pd.Series,
    dates: pd.Series,
    *,
    quantiles: int,
    min_group_size: int,
    valid_mask: pd.Series | np.ndarray | None = None,
) -> pd.Series:
    pred_values = np.asarray(pred, dtype=float)
    label_values = np.asarray(label, dtype=float)
    mask_values = _coerce_bool_mask(valid_mask, len(pred_values))
    date_values = pd.to_datetime(dates, errors="coerce").to_numpy()
    values: dict[pd.Timestamp, float] = {}
    grouped_positions = pd.Series(np.arange(len(pred_values))).groupby(
        date_values, sort=False
    )
    for date, positions_series in grouped_positions:
        if pd.isna(date):
            continue
        positions = np.asarray(positions_series, dtype=np.int64)
        mask = (
            mask_values[positions]
            & np.isfinite(pred_values[positions])
            & np.isfinite(label_values[positions])
        )
        if int(mask.sum()) < 1:
            continue
        value = _long_short_from_arrays(
            pred_values[positions][mask],
            label_values[positions][mask],
            quantiles=quantiles,
            min_group_size=min_group_size,
        )
        if value is not None:
            values[pd.Timestamp(date)] = value
    return pd.Series(values, dtype=float)


def _top_quantile_excess_from_arrays(
    pred_values: np.ndarray,
    label_values: np.ndarray,
    *,
    quantiles: int,
    min_group_size: int,
) -> float | None:
    """Long-only excess return of the top prediction quantile for one date.

    ``mean(label | top quantile) - mean(label | all stocks)``: the realizable
    economics of a long-only weekly rotation in a no-short small-cap pool,
    where the long-short spread's bottom leg cannot actually be traded.
    """
    if pred_values.size < quantiles * min_group_size or np.unique(pred_values).size < 2:
        return None
    order = np.argsort(pred_values, kind="mergesort")
    buckets = _bucket_labels(pred_values.size, quantiles)
    top = label_values[order][buckets == int(buckets.max())]
    if top.size < min_group_size:
        return None
    value = float(top.mean() - label_values.mean())
    return value if np.isfinite(value) else None


def _top_quantile_excess_by_date(
    pred: pd.Series,
    label: pd.Series,
    dates: pd.Series,
    *,
    quantiles: int,
    min_group_size: int,
    valid_mask: pd.Series | np.ndarray | None = None,
) -> pd.Series:
    pred_values = np.asarray(pred, dtype=float)
    label_values = np.asarray(label, dtype=float)
    mask_values = _coerce_bool_mask(valid_mask, len(pred_values))
    date_values = pd.to_datetime(dates, errors="coerce").to_numpy()
    values: dict[pd.Timestamp, float] = {}
    grouped_positions = pd.Series(np.arange(len(pred_values))).groupby(
        date_values, sort=False
    )
    for date, positions_series in grouped_positions:
        if pd.isna(date):
            continue
        positions = np.asarray(positions_series, dtype=np.int64)
        mask = (
            mask_values[positions]
            & np.isfinite(pred_values[positions])
            & np.isfinite(label_values[positions])
        )
        if int(mask.sum()) < 1:
            continue
        value = _top_quantile_excess_from_arrays(
            pred_values[positions][mask],
            label_values[positions][mask],
            quantiles=quantiles,
            min_group_size=min_group_size,
        )
        if value is not None:
            values[pd.Timestamp(date)] = value
    return pd.Series(values, dtype=float)


def _monthly_long_short_metrics(
    daily_returns: pd.Series,
) -> tuple[float | None, float | None, int]:
    clean = (
        pd.Series(daily_returns, dtype=float)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if clean.empty:
        return None, None, 0
    monthly = clean.groupby(clean.index.to_period("M")).mean()
    monthly = monthly.replace([np.inf, -np.inf], np.nan).dropna()
    if monthly.empty:
        return None, None, 0
    return float(monthly.mean()), float((monthly > 0).mean()), int(len(monthly))


def _factor_values_from_prediction(
    panel: pd.DataFrame,
    pred: pd.Series,
    factor_name: str,
    *,
    valid_mask: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    if not {"date", "code"}.issubset(panel.columns):
        return pd.DataFrame(columns=["date", "code", "factor_name", "factor_value"])
    factor_values = np.asarray(pred, dtype=float)
    mask = (
        _coerce_bool_mask(panel["in_pool"], len(panel))
        if "in_pool" in panel.columns
        else np.ones(len(panel), dtype=bool)
    )
    if valid_mask is not None:
        mask = mask & _coerce_bool_mask(valid_mask, len(panel))
    factor_values = np.where(mask, factor_values, np.nan)
    return (
        pd.DataFrame(
            {
                "date": pd.to_datetime(panel["date"], errors="coerce").dt.normalize(),
                "code": panel["code"].astype(str).to_numpy(),
                "factor_name": factor_name,
                "factor_value": factor_values,
            }
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["date", "code", "factor_value"])
    )


def _pool_residualized_ic(
    candidate: SearchCandidate,
    oos_panel: pd.DataFrame,
    rerank_config: dict,
    period: int,
) -> pd.Series | None:
    """Date-indexed residualized daily rank IC for one candidate over the OOS window.

    Residualizes the candidate's OOS prediction against the panel anchors (size +
    mainline) per date -- the same incremental signal the marginal-aware search
    optimizes -- then computes the daily cross-sectional Spearman IC against the
    ``period`` forward-return label. Returning a date-indexed series lets the
    whole candidate pool share a common time axis for CSCV/PBO. ``None`` when the
    panel is empty, lacks the label, or yields no valid daily IC.
    """
    if oos_panel is None or oos_panel.empty or "date" not in oos_panel.columns:
        return None
    try:
        panel, _ = _reranker_attr("_validation_panel_for_lightweight", _validation_panel_for_lightweight)(oos_panel, rerank_config)
        if panel.empty:
            return None
        pred = _reranker_attr("_evaluate_expression_for_rerank", _evaluate_expression_for_rerank)(
            candidate.expression, panel, rerank_config
        )
        pred = pd.Series(pred, index=panel.index, dtype=float).replace(
            [np.inf, -np.inf], np.nan
        )
        label, source = _reranker_attr("_period_label_from_panel", _period_label_from_panel)(panel, int(period))
        if source == "missing":
            return None
        scoring_mask = panel_scoring_mask(panel)
        anchors = anchor_matrix_from_panel(panel)
        if anchors is not None:
            residual_context = _reranker_attr("_residualization_context_for_panel", _residualization_context_for_panel)(
                panel, anchors, rerank_config
            )
            if residual_context is not None:
                pred = residual_context.residualize(pred, index=pred.index)
            else:
                pred = residualize_by_date(
                    pred, panel["date"], anchors, valid_mask=scoring_mask
                )
        ic = rank_ic_by_date(pred, label, panel["date"], valid_mask=scoring_mask)
    except Exception:
        return None
    if ic is None or ic.empty:
        return None
    return ic.sort_index()
